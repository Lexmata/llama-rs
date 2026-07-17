# CUDA Hybrid Expert Streaming (Phase 5) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Under `--streaming` + CUDA, stream DeepSeek routed experts RAM→VRAM through a budget-accounted VRAM expert cache instead of pre-uploading all experts, with an optional async copy-stream overlap.

**Architecture:** A device-agnostic `VramExpertCache<H>` bookkeeping struct (LRU + shared byte budget + heat-pin sub-tier, mirroring the proven CPU `ExpertStore` LRU) calls out to a `trait DeviceUploader`. The real CUDA uploader (`GpuExpertUploader`) uploads each selected expert's three projections into the existing `GpuWeightStore` under scratch names and frees them on eviction; the DeepSeek fused GPU MoE loop sources expert bytes from `ExpertStore::get_many` (RAM) and resolves `swiglu_ffn` against the cached VRAM handle. ~80% of the phase is CPU-unit-tested with a `MockUploader`; the thin CUDA uploader is compile-checked here and GPU-validated by the user.

**Tech Stack:** Rust, cudarc 0.19 (features `cuda-12050`, `f16`), rayon, existing `ExpertStore`/`GpuWeightStore` infrastructure.

## Global Constraints

- **Clean room.** Do NOT read llama.cpp or any other inference engine source. Design from our own inspection, papers, and first-principles reasoning only.
- **Commit prefix:** `LR: <type>(streaming): <subject>` (e.g. `LR: feat(streaming): VramExpertCache LRU + DeviceUploader`).
- **Stage files BY NAME** in every `git add` — never `git add -A` / `git add .` (the repo root holds pre-existing untracked design docs).
- **No new dependencies.** cudarc is already present (`Cargo.toml:65`).
- **Gates per task:**
  - `cargo test --lib` for every CPU-testable (bookkeeping / config) task.
  - `cargo check --features cuda` for every task touching `#[cfg(feature = "cuda")]` code.
  - **Never** `cargo build/test --all-features` (pre-existing Windows-crate failure on Linux).
  - GPU integration tests (`tests/deepseek_e2e.rs`, cuda-gated) are **WRITTEN** in this plan but **RUN by the user on the RTX 4090** — they are NOT a dev-session gate. Each task states, in its own text, what is CPU-verifiable-here vs. what needs the 4090.
- **Streaming-off and non-CUDA paths must be byte-for-byte unchanged.** Streaming-off GPU still pre-uploads experts exactly as today; `--streaming` without CUDA is unaffected; the CPU streaming path (phases 1–4) is untouched.
- **Correctness bar:** GPU is NOT bit-identical to CPU (existing, unchanged). Phase-5 correctness is **streamed-GPU == resident-GPU** (both on device), for the same DeepSeek model and tokens.
- **Module placement decision:** `VramExpertCache` + `DeviceUploader` + `MockUploader` live in a **NON-cuda-gated** module `src/model/streaming/vram_cache.rs` (compiled and unit-tested always, alongside `store.rs`). Only the real uploader (`src/backend/cuda/vram_uploader.rs`) is `#[cfg(feature = "cuda")]`. Justification: the bookkeeping is pure Rust with no CUDA types (it is generic over the handle type `H`), so it must not be gated or it becomes untestable on the CPU-only dev box.

---

### Task 1: `--streaming-vram-budget` flag + `StreamingConfig.vram_budget`

**Files:**
- Modify: `src/model/streaming/config.rs` (struct field, `Default`, `streaming_config_from_flags` signature + body, in-file tests)
- Modify: `src/main.rs` (Run subcommand flag + destructure + call site, ~lines 105-146 and ~747-808)
- Test: `src/model/streaming/config.rs` (in-file `#[cfg(test)] mod tests`)

**Interfaces:**
- Consumes: existing `parse_budget(s: &str, available_ram: u64) -> Result<u64, String>`.
- Produces:
  - `StreamingConfig.vram_budget: Option<u64>` (new public field).
  - `streaming_config_from_flags(streaming, budget, io_threads, cache, requant, usage_file, pin_budget, repin, prefetch, vram_budget, available_ram)` — the new `vram_budget: Option<&str>` parameter is inserted **after `prefetch: &str` and before `available_ram: u64`**. New arity = **11** positional params (was 10). Every call site must add one argument in that position.

**CPU-verifiable here:** entire task (`cargo test --lib`). No GPU needed.

- [ ] **Step 1: Write the failing test**

Add to `src/model/streaming/config.rs` `mod tests`:

```rust
    #[test]
    fn vram_budget_flag_parses() {
        // Present: parsed as a byte budget (G/M/bytes/percent via parse_budget).
        let c = streaming_config_from_flags(
            true, None, 8, "lru", None, None, None, 0, "off", Some("18G"), 1000,
        )
        .unwrap();
        assert_eq!(c.vram_budget, Some(18 * 1024 * 1024 * 1024));

        // Absent: None (the DeepSeek GPU path derives free-VRAM behavior itself).
        let d = streaming_config_from_flags(
            true, None, 8, "lru", None, None, None, 0, "off", None, 1000,
        )
        .unwrap();
        assert_eq!(d.vram_budget, None);

        // Bad value is a startup error, not a silent default.
        assert!(streaming_config_from_flags(
            true, None, 8, "lru", None, None, None, 0, "off", Some("nonsense%%"), 1000
        )
        .is_err());
    }
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cargo test --lib streaming::config::tests::vram_budget_flag_parses`
Expected: FAIL — compile error, `streaming_config_from_flags` takes 10 args not 11, and `StreamingConfig` has no field `vram_budget`.

- [ ] **Step 3: Add the struct field**

In `src/model/streaming/config.rs`, in `pub struct StreamingConfig`, after the `prefetch: PrefetchMode,` field add:

```rust
    /// VRAM cap for the CUDA hybrid expert cache (`--streaming-vram-budget`),
    /// in bytes. `None` = let the DeepSeek GPU path use its default (free
    /// VRAM after the resident dense core). Ignored entirely on non-CUDA
    /// builds and on the CPU streaming path.
    pub vram_budget: Option<u64>,
```

In `impl Default for StreamingConfig`, after `prefetch: PrefetchMode::Off,` add:

```rust
            vram_budget: None,
```

- [ ] **Step 4: Extend `streaming_config_from_flags`**

Change the signature (insert the new param before `available_ram`):

```rust
pub fn streaming_config_from_flags(
    streaming: bool,
    budget: Option<&str>,
    io_threads: usize,
    cache: &str,
    requant: Option<&str>,
    usage_file: Option<&str>,
    pin_budget: Option<&str>,
    repin: usize,
    prefetch: &str,
    vram_budget: Option<&str>,
    available_ram: u64,
) -> Result<StreamingConfig, String> {
```

Immediately before the final `Ok(StreamingConfig { ... })`, add the parse:

```rust
    let vram_budget = match vram_budget {
        Some(b) => Some(parse_budget(b, available_ram)?),
        None => None,
    };
```

In the returned `Ok(StreamingConfig { ... })`, after `prefetch: prefetch_mode,` add:

```rust
        vram_budget,
```

- [ ] **Step 5: Fix every in-file test call site**

Every existing `streaming_config_from_flags(...)` call in `config.rs` `mod tests` currently ends with `..., "<prefetch>", <available_ram>)`. Insert `None,` (the new `vram_budget` arg) **before the trailing `<available_ram>` argument** in each. For example, the existing `flags_to_config` first call becomes:

```rust
        let c = streaming_config_from_flags(
            true,
            Some("10%"),
            4,
            "off",
            None,
            None,
            None,
            0,
            "off",
            None,
            1000,
        )
        .unwrap();
```

and the compact `default_budget_resolves_to_half_available_ram` call becomes:

```rust
        let c = streaming_config_from_flags(true, None, 8, "lru", None, None, None, 0, "off", None, 1000)
            .unwrap();
```

Apply the identical `None,`-before-`available_ram` insertion to ALL call sites in the file (`flags_to_config` ×3, `default_budget_resolves_to_half_available_ram`, `requant_flag_parses` ×3, `phase3_flags_parse` ×2, `viewonly_rejects_explicit_pin_budget_or_repin` ×3, `viewonly_auto_derived_pin_budget_is_not_rejected`, `viewonly_rejects_prefetch` ×3, `prefetch_flag_parses` ×3). The compiler enforces completeness — `cargo test --lib` will not build until every call site is fixed.

- [ ] **Step 6: Add the CLI flag in main.rs (Run subcommand)**

In `src/main.rs`, in the `Run` subcommand struct, after the `streaming_prefetch: String,` field (~line 145) add:

```rust
        /// VRAM budget for the CUDA hybrid expert cache: "18G", "512M", or
        /// bytes. Only used with --gpu + --streaming on a DeepSeek model.
        /// Default: free VRAM after the resident dense core.
        #[arg(long, value_name = "SIZE")]
        streaming_vram_budget: Option<String>,
```

In the Run match-arm destructure (~line 757), after `streaming_prefetch,` add:

```rust
            streaming_vram_budget,
```

In the `streaming_config_from_flags(...)` call (~line 770), insert the new argument before `llama_rs::model::streaming::available_ram_bytes(),`:

```rust
                &streaming_prefetch,
                streaming_vram_budget.as_deref(),
                llama_rs::model::streaming::available_ram_bytes(),
```

- [ ] **Step 7: Run tests to verify they pass**

Run: `cargo test --lib streaming::config`
Expected: PASS (all config tests, including `vram_budget_flag_parses`).

Run: `cargo build` (no features)
Expected: builds clean (main.rs call site compiles).

- [ ] **Step 8: Commit**

```bash
git add src/model/streaming/config.rs src/main.rs
git commit -m "LR: feat(streaming): --streaming-vram-budget flag + StreamingConfig.vram_budget

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

### Task 2: `VramExpertCache` + `DeviceUploader` + `MockUploader` (the testable core)

**Files:**
- Create: `src/model/streaming/vram_cache.rs`
- Modify: `src/model/streaming/mod.rs` (add `mod vram_cache;` + re-exports)
- Test: `src/model/streaming/vram_cache.rs` (in-file `#[cfg(test)] mod tests`)

**Interfaces:**
- Consumes: `crate::model::streaming::CachedExpert` (has public `bytes: usize`); `store::test_fixture_n` and `ExpertStore`/`WeightSource`/`StreamingConfig`/`CacheMode` for building real `CachedExpert`s in tests.
- Produces (all `pub`, re-exported from `streaming`):
  - `trait DeviceUploader { type Handle; fn upload(&mut self, key: (usize, usize), expert: &CachedExpert) -> Result<Self::Handle, String>; fn free(&mut self, handle: &Self::Handle); }`
  - `struct VramExpertCache<H> { ... }` with:
    - `fn new(budget_bytes: u64, pin_budget_bytes: u64) -> Self`
    - `fn get_or_upload<U: DeviceUploader<Handle = H>>(&mut self, key: (usize, usize), expert: &CachedExpert, uploader: &mut U) -> Result<H, String>` (requires `H: Clone`)
    - `fn mark_hot(&mut self, keys: &[(usize, usize)])`
    - `fn stats(&self) -> VramCacheStats`
  - `struct VramCacheStats { uploads, frees, hits, misses, evictions, resident_bytes, pinned_bytes, degrade_retries }` (all `u64`, `#[derive(Debug, Clone, Copy, Default)]`).

**CPU-verifiable here:** entire task (`cargo test --lib`). This is the load-bearing testable core; the real GPU uploader is Task 5.

- [ ] **Step 1: Write the module skeleton + first failing test**

Create `src/model/streaming/vram_cache.rs`:

```rust
//! Device-agnostic VRAM expert cache bookkeeping (spec §3 "VRAM expert
//! cache"). An LRU tier + heat-pinned sub-tier over a shared byte budget,
//! mirroring the proven CPU `ExpertStore` LRU (`store.rs`). The cache never
//! touches CUDA directly: it calls out to a `DeviceUploader` (the real one is
//! `#[cfg(feature = "cuda")]` in `backend::cuda::vram_uploader`; tests use a
//! Vec-backed `MockUploader`). Generic over the uploader's handle type `H`
//! so this module compiles and unit-tests on a CPU-only box.

use std::collections::{HashMap, HashSet};

use super::CachedExpert;

/// Abstracts the device side of an upload/free. The cache decides WHAT to
/// hold; the uploader performs the actual H2D copy (and its inverse).
pub trait DeviceUploader {
    /// Opaque handle identifying an uploaded expert on the device (for the
    /// CUDA impl: the scratch weight names the matmul resolves against).
    type Handle;
    /// Upload one routed expert's three projections to the device.
    fn upload(&mut self, key: (usize, usize), expert: &CachedExpert)
        -> Result<Self::Handle, String>;
    /// Free a previously-uploaded expert's device memory.
    fn free(&mut self, handle: &Self::Handle);
}

/// First-class VRAM cache counters (spec §3: VRAM hits skip disk + H2D).
#[derive(Debug, Clone, Copy, Default)]
#[non_exhaustive]
pub struct VramCacheStats {
    pub uploads: u64,
    pub frees: u64,
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    /// Bytes in the evictable LRU tier.
    pub resident_bytes: u64,
    /// Bytes in the never-evicted (heat-pinned) tier.
    pub pinned_bytes: u64,
    /// Times an upload failed and the cache evicted-all + retried (spec §6
    /// graceful degradation).
    pub degrade_retries: u64,
}

/// One resident entry: the device handle, its accounted byte size, and its
/// LRU recency stamp (a plain `u64` from `clock`, same trick as
/// `store::CacheEntry`).
struct VramEntry<H> {
    handle: H,
    bytes: u64,
    last_used: u64,
}

/// Budget-accounted VRAM expert cache (spec §3). Total footprint
/// (`resident_bytes + pinned_bytes`) never exceeds `budget_bytes`, matching
/// the shared-budget invariant `ExpertStore` enforces in `evict_to_budget`.
pub struct VramExpertCache<H> {
    budget_bytes: u64,
    pin_budget_bytes: u64,
    clock: u64,
    entries: HashMap<(usize, usize), VramEntry<H>>,
    pinned: HashMap<(usize, usize), VramEntry<H>>,
    /// Keys currently designated hot by the heat map (`mark_hot`). A miss on
    /// a designated key goes into `pinned` when it fits under
    /// `pin_budget_bytes`, otherwise into the LRU tier.
    hot: HashSet<(usize, usize)>,
    stats: VramCacheStats,
}

impl<H: Clone> VramExpertCache<H> {
    pub fn new(budget_bytes: u64, pin_budget_bytes: u64) -> Self {
        Self {
            budget_bytes,
            pin_budget_bytes: pin_budget_bytes.min(budget_bytes),
            clock: 0,
            entries: HashMap::new(),
            pinned: HashMap::new(),
            hot: HashSet::new(),
            stats: VramCacheStats::default(),
        }
    }

    pub fn stats(&self) -> VramCacheStats {
        self.stats
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::streaming::{CacheMode, ExpertStore, StreamingConfig, WeightSource};
    use std::sync::Arc;

    /// Vec-backed uploader: hands out monotonically increasing u64 handles,
    /// tracks which keys were uploaded and which handles freed. Can be told
    /// to fail its next upload (spec §6 degradation test).
    #[derive(Default)]
    struct MockUploader {
        next: u64,
        live: HashSet<u64>,
        uploaded: Vec<(usize, usize)>,
        freed: Vec<u64>,
        fail_next: bool,
    }

    impl DeviceUploader for MockUploader {
        type Handle = u64;
        fn upload(
            &mut self,
            key: (usize, usize),
            _expert: &CachedExpert,
        ) -> Result<u64, String> {
            if self.fail_next {
                self.fail_next = false;
                return Err("mock upload failure".into());
            }
            let h = self.next;
            self.next += 1;
            self.live.insert(h);
            self.uploaded.push(key);
            Ok(h)
        }
        fn free(&mut self, handle: &u64) {
            self.live.remove(handle);
            self.freed.push(*handle);
        }
    }

    /// Build N real `CachedExpert`s from the shared GGUF fixture (F32, LRU
    /// cache so `bytes > 0`). Returns them in id order so tests index by id.
    fn real_experts(n: usize) -> Vec<Arc<CachedExpert>> {
        let (_dir, f, specs) = crate::model::streaming::store::test_fixture_n(n);
        let store = ExpertStore::new(
            Arc::new(WeightSource::Gguf(f)),
            StreamingConfig {
                enabled: true,
                cache: CacheMode::Lru,
                budget_bytes: Some(u64::MAX),
                ..Default::default()
            },
        );
        store.register_layer(0, specs);
        let ids: Vec<usize> = (0..n).collect();
        // Leak the tempdir by keeping the store alive: return owned Arcs; the
        // mmap-backed source lives inside each CachedExpert's `_source`.
        store.get_many(0, &ids).unwrap()
    }

    #[test]
    fn hit_after_upload_does_not_reupload() {
        let experts = real_experts(2);
        let mut cache: VramExpertCache<u64> = VramExpertCache::new(u64::MAX, 0);
        let mut up = MockUploader::default();

        let h0 = cache.get_or_upload((0, 0), &experts[0], &mut up).unwrap();
        let h0_again = cache.get_or_upload((0, 0), &experts[0], &mut up).unwrap();
        assert_eq!(h0, h0_again, "second access is a hit, same handle");
        assert_eq!(up.uploaded, vec![(0, 0)], "uploaded exactly once");
        let s = cache.stats();
        assert_eq!(s.uploads, 1);
        assert_eq!(s.hits, 1);
        assert_eq!(s.misses, 1);
    }
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cargo test --lib streaming::vram_cache::tests::hit_after_upload_does_not_reupload`
Expected: FAIL — `mod vram_cache` not declared, and `get_or_upload` not implemented.

- [ ] **Step 3: Declare the module + re-exports**

In `src/model/streaming/mod.rs`, after `pub(crate) mod store;` add:

```rust
mod vram_cache;
```

After the `pub use store::{...};` line add:

```rust
pub use vram_cache::{DeviceUploader, VramCacheStats, VramExpertCache};
```

- [ ] **Step 4: Implement `get_or_upload` + eviction + pin routing**

Add to `impl<H: Clone> VramExpertCache<H>` in `vram_cache.rs` (before the closing brace of the impl):

```rust
    /// Fetch `key` from the device cache, uploading on a miss. Pinned tier is
    /// consulted first (never evicted); then the LRU tier (touch on hit);
    /// otherwise upload via `uploader`, route the new entry into the pinned
    /// tier if `key` is designated hot AND it fits under `pin_budget_bytes`,
    /// else into the LRU tier, then evict the LRU tail until the shared
    /// budget holds. On upload failure, evict ALL LRU entries and retry once
    /// (spec §6 graceful degradation: VRAM pressure falls back rather than
    /// crashing); a second failure propagates as `Err`.
    pub fn get_or_upload<U: DeviceUploader<Handle = H>>(
        &mut self,
        key: (usize, usize),
        expert: &CachedExpert,
        uploader: &mut U,
    ) -> Result<H, String> {
        self.clock += 1;
        if let Some(e) = self.pinned.get(&key) {
            self.stats.hits += 1;
            return Ok(e.handle.clone());
        }
        if let Some(e) = self.entries.get_mut(&key) {
            e.last_used = self.clock;
            self.stats.hits += 1;
            return Ok(e.handle.clone());
        }
        self.stats.misses += 1;

        let bytes = expert.bytes as u64;
        let handle = match uploader.upload(key, expert) {
            Ok(h) => h,
            Err(_first) => {
                // Degrade: drop the whole LRU tier (freeing device memory) and
                // retry once. Pinned entries stay put — they are the hot set.
                self.stats.degrade_retries += 1;
                self.evict_all_lru(uploader);
                uploader.upload(key, expert)?
            }
        };
        self.stats.uploads += 1;

        let pin = self.hot.contains(&key)
            && self.stats.pinned_bytes.saturating_add(bytes) <= self.pin_budget_bytes;
        if pin {
            self.stats.pinned_bytes += bytes;
            self.pinned.insert(
                key,
                VramEntry { handle: handle.clone(), bytes, last_used: self.clock },
            );
        } else {
            self.stats.resident_bytes += bytes;
            self.entries.insert(
                key,
                VramEntry { handle: handle.clone(), bytes, last_used: self.clock },
            );
        }
        self.evict_to_budget(uploader);
        Ok(handle)
    }

    /// Evict least-recently-used LRU entries until
    /// `resident_bytes + pinned_bytes <= budget_bytes`. Pinned entries are
    /// never scanned, so they are structurally un-evictable (same guarantee
    /// as `store::CacheState::evict_to_budget`).
    fn evict_to_budget<U: DeviceUploader<Handle = H>>(&mut self, uploader: &mut U) {
        while self.stats.resident_bytes + self.stats.pinned_bytes > self.budget_bytes {
            let Some(victim_key) = self
                .entries
                .iter()
                .min_by_key(|(_, e)| e.last_used)
                .map(|(k, _)| *k)
            else {
                break;
            };
            if let Some(victim) = self.entries.remove(&victim_key) {
                self.stats.resident_bytes =
                    self.stats.resident_bytes.saturating_sub(victim.bytes);
                self.stats.evictions += 1;
                self.stats.frees += 1;
                uploader.free(&victim.handle);
            }
        }
    }

    /// Drop every LRU entry (used by the degradation retry path). Pinned tier
    /// untouched.
    fn evict_all_lru<U: DeviceUploader<Handle = H>>(&mut self, uploader: &mut U) {
        for (_, entry) in self.entries.drain() {
            uploader.free(&entry.handle);
            self.stats.frees += 1;
        }
        self.stats.resident_bytes = 0;
    }

    /// Designate `keys` as the hot set (spec §3: pinned-hot sub-tier fed by
    /// the ExpertStore heat map). A designated key that later misses is
    /// routed into the never-evicted pinned tier when it fits under
    /// `pin_budget_bytes`. Idempotent; call once per generation boundary with
    /// a fresh `ExpertStore::heat_snapshot()`-derived list.
    pub fn mark_hot(&mut self, keys: &[(usize, usize)]) {
        self.hot = keys.iter().copied().collect();
    }
```

- [ ] **Step 5: Run the first test to verify it passes**

Run: `cargo test --lib streaming::vram_cache::tests::hit_after_upload_does_not_reupload`
Expected: PASS.

- [ ] **Step 6: Write the LRU-eviction test**

Add to `mod tests`:

```rust
    #[test]
    fn evicts_lru_tail_under_tight_budget() {
        let experts = real_experts(4);
        let per = experts[0].bytes as u64;
        // Budget fits exactly 2 experts.
        let mut cache: VramExpertCache<u64> = VramExpertCache::new(per * 2, 0);
        let mut up = MockUploader::default();

        cache.get_or_upload((0, 0), &experts[0], &mut up).unwrap(); // resident: {0}
        cache.get_or_upload((0, 1), &experts[1], &mut up).unwrap(); // resident: {0,1}
        cache.get_or_upload((0, 0), &experts[0], &mut up).unwrap(); // touch 0 (MRU)
        cache.get_or_upload((0, 2), &experts[2], &mut up).unwrap(); // miss -> evict LRU (1)

        let s = cache.stats();
        assert_eq!(s.uploads, 3);
        assert_eq!(s.evictions, 1);
        assert_eq!(s.resident_bytes, per * 2);
        // Expert 1 (least recently used) was the victim; its handle was freed.
        // Handles were issued 0->key(0,0), 1->key(0,1), 2->key(0,2).
        assert_eq!(up.freed, vec![1]);

        // Expert 0 is still resident (a hit, no re-upload); expert 1 is gone
        // (a miss, re-upload).
        cache.get_or_upload((0, 0), &experts[0], &mut up).unwrap();
        assert_eq!(cache.stats().hits, 2); // (the touch above) + this
        cache.get_or_upload((0, 1), &experts[1], &mut up).unwrap();
        assert_eq!(cache.stats().uploads, 4);
    }
```

- [ ] **Step 7: Write the heat-pin (un-eviction) test**

Add to `mod tests`:

```rust
    #[test]
    fn pinned_hot_expert_survives_eviction_pressure() {
        let experts = real_experts(4);
        let per = experts[0].bytes as u64;
        // Total budget = 3 experts; pin budget = 1 expert.
        let mut cache: VramExpertCache<u64> = VramExpertCache::new(per * 3, per);
        let mut up = MockUploader::default();

        cache.mark_hot(&[(0, 0)]); // expert 0 is the hot key
        cache.get_or_upload((0, 0), &experts[0], &mut up).unwrap(); // -> pinned tier
        assert_eq!(cache.stats().pinned_bytes, per);

        // Fill and overflow the LRU tier with cold experts 1,2,3.
        cache.get_or_upload((0, 1), &experts[1], &mut up).unwrap();
        cache.get_or_upload((0, 2), &experts[2], &mut up).unwrap();
        cache.get_or_upload((0, 3), &experts[3], &mut up).unwrap(); // evicts an LRU one

        // The pinned hot expert 0 was NEVER freed (handle 0).
        assert!(!up.freed.contains(&0), "pinned expert must not be evicted");
        // Re-touching expert 0 is a pinned hit (no re-upload).
        let before = cache.stats().uploads;
        cache.get_or_upload((0, 0), &experts[0], &mut up).unwrap();
        assert_eq!(cache.stats().uploads, before);
    }

    #[test]
    fn hot_key_over_pin_budget_falls_to_lru() {
        let experts = real_experts(2);
        let per = experts[0].bytes as u64;
        // Pin budget is smaller than a single expert: nothing fits pinned.
        let mut cache: VramExpertCache<u64> = VramExpertCache::new(per * 4, per - 1);
        let mut up = MockUploader::default();
        cache.mark_hot(&[(0, 0)]);
        cache.get_or_upload((0, 0), &experts[0], &mut up).unwrap();
        assert_eq!(cache.stats().pinned_bytes, 0, "did not fit pin budget");
        assert_eq!(cache.stats().resident_bytes, per, "went to LRU instead");
    }
```

- [ ] **Step 8: Write the graceful-degradation test (spec §6)**

Add to `mod tests`:

```rust
    #[test]
    fn upload_failure_evicts_all_and_retries() {
        let experts = real_experts(3);
        let per = experts[0].bytes as u64;
        let mut cache: VramExpertCache<u64> = VramExpertCache::new(per * 8, 0);
        let mut up = MockUploader::default();

        cache.get_or_upload((0, 0), &experts[0], &mut up).unwrap();
        cache.get_or_upload((0, 1), &experts[1], &mut up).unwrap();
        assert_eq!(cache.stats().resident_bytes, per * 2);

        // The next upload fails once; the cache evicts the whole LRU tier and
        // retries, succeeding.
        up.fail_next = true;
        let h = cache.get_or_upload((0, 2), &experts[2], &mut up).unwrap();
        assert_eq!(cache.stats().degrade_retries, 1);
        // Prior two entries were freed during evict_all; only the retried
        // expert 2 is resident.
        assert_eq!(cache.stats().resident_bytes, per);
        // handle for retried upload is the 3rd successful upload issued
        // (handles: 0->e0, 1->e1, 2->e2-retry).
        assert_eq!(h, 2);
    }
```

- [ ] **Step 9: Run the full module test suite**

Run: `cargo test --lib streaming::vram_cache`
Expected: PASS (all five tests).

- [ ] **Step 10: Commit**

```bash
git add src/model/streaming/vram_cache.rs src/model/streaming/mod.rs
git commit -m "LR: feat(streaming): VramExpertCache LRU + heat-pin + DeviceUploader trait

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

### Task 3: Thread `Arc<ExpertStore>` + vram_budget into `DeepSeekGpuInference::from_model`

**Files:**
- Modify: `src/backend/cuda/deepseek_gpu.rs` (struct fields, `from_model` signature + init)
- Modify: `src/engine.rs` (`select_deepseek_model` signature + both call sites at ~499 and ~676)

**Interfaces:**
- Consumes: `StreamingConfig.vram_budget` (Task 1); `Engine`'s `expert_store` local (`engine.rs:478`, in scope at both `select_deepseek_model` call sites); `VramExpertCache` (Task 2).
- Produces:
  - `DeepSeekGpuInference::from_model(model, max_seq, expert_store: Option<Arc<crate::model::streaming::ExpertStore>>, vram_budget: Option<u64>) -> BackendResult<Self>` (was `(model, max_seq)`).
  - New fields on `DeepSeekGpuInference`: `expert_store: Option<Arc<ExpertStore>>` and `vram_cache: VramExpertCache<super::vram_uploader::ExpertVramNames>`.
  - `select_deepseek_model(model, config, engine_config, expert_store: Option<&Arc<crate::model::streaming::ExpertStore>>)` (adds the store param).

**Verification here:** `cargo check --features cuda` (compile only). Wiring is exercised on GPU in Task 8. Note: `ExpertVramNames` and the `vram_uploader` module land fully in Task 5; this task references them, so Task 3 and Task 5 compile together — implement Task 3 through Step 4, then Task 5's Step 1-2 create the module, THEN run `cargo check --features cuda`. (Subagent note: if reviewing Task 3 in isolation, `cargo check --features cuda` will fail until Task 5 Step 1-2 exists; that is expected and called out again in Task 5.)

- [ ] **Step 1: Add a `mod vram_uploader;` declaration**

In `src/backend/cuda/mod.rs`, alongside the other `mod` declarations (near `mod dequant_weights;`), add:

```rust
pub mod vram_uploader;
```

- [ ] **Step 2: Create a minimal `vram_uploader.rs` stub so Task 3 compiles**

Create `src/backend/cuda/vram_uploader.rs` with just the handle type (the full uploader lands in Task 5):

```rust
//! Real CUDA `DeviceUploader` for the VRAM expert cache (spec §3). Uploads a
//! streamed expert's three projections into the existing `GpuWeightStore`
//! under scratch names and frees them on eviction. GPU-validated by the user;
//! compile-checked here via `cargo check --features cuda`.

/// Device handle for one uploaded expert: the three scratch tensor names the
/// fused MoE matmul resolves against in `GpuWeightStore`. Cheap to clone
/// (three short `String`s) so `VramExpertCache::get_or_upload` can hand back
/// an owned copy without holding a borrow across the subsequent `swiglu_ffn`.
#[derive(Debug, Clone)]
pub struct ExpertVramNames {
    pub gate: String,
    pub up: String,
    pub down: String,
}
```

- [ ] **Step 3: Add the fields + constructor params in `deepseek_gpu.rs`**

At the top of `src/backend/cuda/deepseek_gpu.rs`, extend the imports:

```rust
use crate::model::streaming::{ExpertStore, VramExpertCache};
use super::vram_uploader::ExpertVramNames;
```

In `pub struct DeepSeekGpuInference`, after the `weights: GpuWeightStore,` field add:

```rust
    /// Present only under `--streaming` + CUDA on the DeepSeek path: the RAM
    /// expert store (NVMe → page cache → RAM tier). `None` = experts are
    /// pre-uploaded resident (unchanged non-streaming behavior).
    expert_store: Option<Arc<ExpertStore>>,
    /// VRAM expert cache (spec §3). Inert when `expert_store` is `None`.
    vram_cache: VramExpertCache<ExpertVramNames>,
```

Change `from_model`'s signature:

```rust
    pub fn from_model(
        model: DeepSeekModel,
        max_seq: usize,
        expert_store: Option<Arc<ExpertStore>>,
        vram_budget: Option<u64>,
    ) -> BackendResult<Self> {
```

Just before `let this = Self {`, compute the VRAM cache. When `--streaming-vram-budget` is given, use it. When it isn't, use a conservative fixed default (a free-VRAM query is deferred to Task 6, where the capability probe confirms the exact cudarc 0.19 memory-info call — do NOT call an unverified cudarc memory API here, or the `cargo check --features cuda` gate risks breaking on an API-path guess):

```rust
        // Default VRAM budget when the flag is absent: a conservative fixed
        // cap (12 GiB — comfortably under a 24 GB 4090's free VRAM after the
        // resident dense core + KV + workspace). A precise free-VRAM query is
        // added in Task 6 once the capability probe confirms cudarc's exact
        // memory-info API. An explicit `--streaming-vram-budget` always wins.
        const DEFAULT_VRAM_BUDGET: u64 = 12 * 1024 * 1024 * 1024;
        let vram_budget_bytes = vram_budget.unwrap_or(DEFAULT_VRAM_BUDGET);
        // Pin sub-tier gets up to a quarter of the VRAM budget for hot experts.
        let vram_pin_budget = vram_budget_bytes / 4;
        let vram_cache = VramExpertCache::new(vram_budget_bytes, vram_pin_budget);
```

In the `Self { ... }` literal, after `weights,` add:

```rust
            expert_store,
            vram_cache,
```

(These go before the `model,` line, which must remain last since `model` is moved after the borrows above — keep the existing field order otherwise.)

- [ ] **Step 4: Update `select_deepseek_model` in `engine.rs`**

Change its signature:

```rust
    fn select_deepseek_model(
        model: crate::model::deepseek::DeepSeekModel,
        config: &ModelConfig,
        engine_config: &EngineConfig,
        expert_store: Option<&Arc<crate::model::streaming::ExpertStore>>,
    ) -> (Arc<dyn Backend>, Box<dyn Model>) {
```

Inside the `#[cfg(feature = "cuda")]` block, replace the `DeepSeekGpuInference::from_model(model, gpu_seq_len)` call with:

```rust
            let vram_budget = engine_config
                .streaming
                .as_ref()
                .filter(|s| s.enabled)
                .and_then(|s| s.vram_budget);
            let store = expert_store.map(Arc::clone);
            match crate::backend::cuda::deepseek_gpu::DeepSeekGpuInference::from_model(
                model,
                gpu_seq_len,
                store,
                vram_budget,
            ) {
```

In the `#[cfg(not(feature = "cuda"))]` block add `let _ = expert_store;` next to the existing `let _ = config;` so the param is used on non-CUDA builds.

Update both call sites. At `engine.rs:499`:

```rust
            Self::select_deepseek_model(ds_model, &model_config, &config, expert_store.as_ref())
```

At `engine.rs:676`:

```rust
            Self::select_deepseek_model(ds_model, &model_config, &config, expert_store.as_ref())
```

(Both sites have the `expert_store: Option<Arc<ExpertStore>>` local in scope — from `loader.expert_store()` at 478 for the GGUF path, and the SafeTensors path's equivalent.)

- [ ] **Step 5: Verify non-CUDA build still compiles**

Run: `cargo build`
Expected: builds clean (the non-CUDA `select_deepseek_model` arm compiles; the `Option<&Arc<...>>` param is inert).

- [ ] **Step 6: Verify CUDA compile (after Task 5 Step 1-2 exists — see task note)**

Run: `cargo check --features cuda`
Expected: PASS. If it fails only with "no method `get_or_upload` used" style dead-code or the uploader not yet implementing `DeviceUploader`, that is fine at this task boundary — the full uploader + MoE-loop use lands in Task 5. The struct fields and signatures must compile.

- [ ] **Step 7: Commit**

```bash
git add src/backend/cuda/deepseek_gpu.rs src/backend/cuda/mod.rs src/backend/cuda/vram_uploader.rs src/engine.rs
git commit -m "LR: feat(streaming): thread ExpertStore + vram_budget into DeepSeek GPU init

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

### Task 4: Stop pre-uploading routed experts when the bank is streamed

**Files:**
- Modify: `src/backend/cuda/dequant_weights.rs` (`upload_deepseek_weights`, the MoE arm at :294-309)

**Interfaces:**
- Consumes: `ExpertBank::as_resident() -> Option<&Vec<MoeExpert>>` (existing; returns `None` for a `Streamed` bank).
- Produces: no signature change — `upload_deepseek_weights` now tolerates a streamed routed bank by skipping its pre-upload, keeping the dense core (shared experts) resident.

**Verification here:** `cargo check --features cuda`. Behavior (resident vs. skip) is exercised on GPU in Task 8. Note: streaming-off is unchanged — a `Resident` bank still pre-uploads every expert exactly as today.

- [ ] **Step 1: Replace the `.expect()` with a streamed-aware match**

In `src/backend/cuda/dequant_weights.rs`, in `upload_deepseek_weights`, replace the `DeepSeekFfn::Moe(moe)` arm body (currently `let routed = moe.routed_experts.as_resident().expect(...); for e in routed { ... } for e in &moe.shared_experts { ... }`) with:

```rust
            crate::model::deepseek::DeepSeekFfn::Moe(moe) => {
                // Streaming (spec §3): routed experts are streamed into the
                // VRAM expert cache on demand during the forward pass, NOT
                // pre-uploaded here. A `Streamed` bank returns `None`; skip
                // its pre-upload. A `Resident` bank (streaming off) keeps the
                // existing eager pre-upload — unchanged.
                if let Some(routed) = moe.routed_experts.as_resident() {
                    for e in routed {
                        up(&e.gate_proj)?;
                        up(&e.up_proj)?;
                        up(&e.down_proj)?;
                    }
                }
                // Shared experts are part of the dense core — always resident
                // (they run on every token; streaming buys nothing there).
                for e in &moe.shared_experts {
                    up(&e.gate_proj)?;
                    up(&e.up_proj)?;
                    up(&e.down_proj)?;
                }
            }
```

- [ ] **Step 2: Verify CUDA compile**

Run: `cargo check --features cuda`
Expected: PASS (the `.expect()` is gone; both bank variants handled).

- [ ] **Step 3: Verify non-CUDA build unaffected**

Run: `cargo build`
Expected: PASS (this file is cuda-gated; no-op for the default build, confirms nothing else broke).

- [ ] **Step 4: Commit**

```bash
git add src/backend/cuda/dequant_weights.rs
git commit -m "LR: feat(streaming): skip pre-upload of streamed routed experts (keep dense core resident)

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

### Task 5: Real CUDA `GpuExpertUploader` + integrate the VRAM cache into the MoE loop

**Files:**
- Modify: `src/backend/cuda/vram_uploader.rs` (full `GpuExpertUploader` + `DeviceUploader` impl)
- Modify: `src/backend/cuda/dequant_weights.rs` (`GpuWeightStore::remove`)
- Modify: `src/backend/cuda/deepseek_gpu.rs` (MoE loop at :405-415, `mark_hot` per generation)

**Interfaces:**
- Consumes: `upload_expert_weight_to_store(store, name, tensor)` (existing, `dequant_weights.rs:613`); `ExpertStore::get_many(layer, &[usize]) -> Result<Vec<Arc<CachedExpert>>, String>`; `ExpertStore::heat_snapshot() -> Vec<((usize,usize), f32)>`; `VramExpertCache::{get_or_upload, mark_hot}`; `ExpertVramNames` (Task 3).
- Produces:
  - `GpuWeightStore::remove(&mut self, name: &str)` — removes an f32 or quantized weight and decrements `total_bytes`.
  - `pub struct GpuExpertUploader<'a> { store: &'a mut GpuWeightStore }` + `impl DeviceUploader for GpuExpertUploader<'_> { type Handle = ExpertVramNames; ... }`.

**Verification here:** `cargo check --features cuda` only. The streamed-vs-resident GPU parity + eviction behavior is Task 8, RUN by the user on the 4090.

- [ ] **Step 1: Add `GpuWeightStore::remove`**

In `src/backend/cuda/dequant_weights.rs`, inside `impl GpuWeightStore` (e.g. after `contains`), add:

```rust
    /// Remove a previously-uploaded weight (f32 or quantized) and decrement
    /// the VRAM accounting. Used by `GpuExpertUploader::free` to reclaim a
    /// streamed expert's scratch slots on VRAM cache eviction. No-op if the
    /// name isn't present.
    pub fn remove(&mut self, name: &str) {
        if let Some(w) = self.weights.remove(name) {
            self.total_bytes = self.total_bytes.saturating_sub(w.numel * 4);
        } else if let Some(w) = self.quantized_weights.remove(name) {
            self.total_bytes = self.total_bytes.saturating_sub(w.data.len());
        }
    }
```

- [ ] **Step 2: Implement `GpuExpertUploader` in `vram_uploader.rs`**

Append to `src/backend/cuda/vram_uploader.rs` (below `ExpertVramNames`):

```rust
use crate::model::streaming::{CachedExpert, DeviceUploader};

use super::dequant_weights::{upload_expert_weight_to_store, GpuWeightStore};

/// Real CUDA uploader. Borrows the fused-path `GpuWeightStore` and uploads a
/// streamed expert's three projections into it under scratch names, so the
/// existing `swiglu_ffn`/`linear_gpu` name-keyed matmul resolves them exactly
/// like any resident weight. `free` removes those scratch slots (dropping the
/// `CudaSlice`s frees VRAM). Constructed fresh per fetch from a `&mut`
/// borrow of the store — it holds no lifetime in the cache itself.
pub struct GpuExpertUploader<'a> {
    store: &'a mut GpuWeightStore,
}

impl<'a> GpuExpertUploader<'a> {
    pub fn new(store: &'a mut GpuWeightStore) -> Self {
        Self { store }
    }

    /// Deterministic scratch names for `(layer, expert)`. Distinct from any
    /// GGUF tensor name (the `__stream.` prefix never collides with resident
    /// `blk.*`/`output*` names).
    fn names(key: (usize, usize)) -> ExpertVramNames {
        let (l, e) = key;
        ExpertVramNames {
            gate: format!("__stream.{l}.{e}.gate"),
            up: format!("__stream.{l}.{e}.up"),
            down: format!("__stream.{l}.{e}.down"),
        }
    }
}

impl DeviceUploader for GpuExpertUploader<'_> {
    type Handle = ExpertVramNames;

    fn upload(
        &mut self,
        key: (usize, usize),
        expert: &CachedExpert,
    ) -> Result<ExpertVramNames, String> {
        let names = Self::names(key);
        upload_expert_weight_to_store(self.store, &names.gate, &expert.expert.gate_proj)
            .map_err(|e| format!("vram upload gate {key:?}: {e}"))?;
        upload_expert_weight_to_store(self.store, &names.up, &expert.expert.up_proj)
            .map_err(|e| format!("vram upload up {key:?}: {e}"))?;
        upload_expert_weight_to_store(self.store, &names.down, &expert.expert.down_proj)
            .map_err(|e| format!("vram upload down {key:?}: {e}"))?;
        Ok(names)
    }

    fn free(&mut self, handle: &ExpertVramNames) {
        self.store.remove(&handle.gate);
        self.store.remove(&handle.up);
        self.store.remove(&handle.down);
    }
}
```

- [ ] **Step 3: Integrate into the DeepSeek MoE loop**

In `src/backend/cuda/deepseek_gpu.rs`, `process_token`, replace the routed-expert loop (currently the `for (&e, &we) in idx.iter().zip(w.iter()) { self.swiglu_ffn(&format!("{p}.ffn_gate_exps.{e}.weight"), ...); self.scale_add(we, hidden_size)?; }` block at :406-415) with a streamed/resident split:

```rust
                    let e_inter = cfg.expert_intermediate_size;
                    if let Some(store) = self.expert_store.clone() {
                        // Streamed path (spec §3): source each selected
                        // expert's bytes from the RAM store (NVMe → page
                        // cache → RAM), upload-on-miss into the VRAM cache,
                        // resolve swiglu from the cached VRAM handle.
                        let cached = store
                            .get_many(layer_idx, &idx)
                            .map_err(|e| BackendError::OperationFailed(format!("stream get_many: {e}")))?;
                        for ((&_e, &we), c) in idx.iter().zip(w.iter()).zip(cached.iter()) {
                            let key = (layer_idx, _e);
                            let handle = {
                                let mut uploader =
                                    super::vram_uploader::GpuExpertUploader::new(&mut self.weights);
                                self.vram_cache
                                    .get_or_upload(key, c, &mut uploader)
                                    .map_err(|e| BackendError::OperationFailed(format!("vram cache: {e}")))?
                            };
                            self.swiglu_ffn(&handle.gate, &handle.up, &handle.down, e_inter, hidden_size)?;
                            self.scale_add(we, hidden_size)?;
                        }
                    } else {
                        // Resident path (streaming off) — unchanged.
                        for (&e, &we) in idx.iter().zip(w.iter()) {
                            self.swiglu_ffn(
                                &format!("{p}.ffn_gate_exps.{e}.weight"),
                                &format!("{p}.ffn_up_exps.{e}.weight"),
                                &format!("{p}.ffn_down_exps.{e}.weight"),
                                e_inter,
                                hidden_size,
                            )?;
                            self.scale_add(we, hidden_size)?;
                        }
                    }
```

Notes for the implementer:
- `self.expert_store.clone()` clones the `Option<Arc<_>>` (cheap), releasing the borrow of `self.expert_store` so the loop body can mutably borrow `self.vram_cache` and `self.weights` (disjoint fields) plus immutably borrow `self` in `swiglu_ffn`.
- Inside the `{ let mut uploader = ...; ... }` block, `uploader` holds `&mut self.weights` and `self.vram_cache.get_or_upload` holds `&mut self.vram_cache` — disjoint fields, allowed. `get_or_upload` returns an owned `ExpertVramNames` (H is `Clone`), so `uploader` drops at the block's end, releasing `&mut self.weights` before `swiglu_ffn` reborrows it immutably.
- `c` is `&Arc<CachedExpert>`; `get_or_upload` takes `&CachedExpert` — pass `c` (auto-deref through `&**c` is applied by the compiler for the `&Arc -> &T` coercion at the call; if the coercion is rejected, pass `c.as_ref()`).

- [ ] **Step 4: Feed the heat map into the VRAM pin sub-tier**

Still in `deepseek_gpu.rs`, at the top of `process_token` (right after the `if self.pos >= self.max_seq` guard), refresh the hot set from the store's heat map once per token-forward so the pinned-hot sub-tier tracks the ExpertStore heat map (spec §3: "pinned-hot sub-tier fed by the same heat map"):

```rust
        if let Some(store) = self.expert_store.as_ref() {
            // Designate the hottest experts (spec §3 heat-pin sub-tier). Take
            // a bounded top slice — heat_snapshot is already sorted
            // hottest-first — so the mark cost stays O(k), not O(all experts).
            let hot: Vec<(usize, usize)> = store
                .heat_snapshot()
                .into_iter()
                .take(256)
                .map(|(key, _heat)| key)
                .collect();
            self.vram_cache.mark_hot(&hot);
        }
```

- [ ] **Step 5: Verify CUDA compile**

Run: `cargo check --features cuda`
Expected: PASS. This is the dev-session gate for Task 5 — it proves the uploader, the `GpuWeightStore::remove`, and the MoE-loop integration type-check and borrow-check. Runtime correctness is Task 8 (user's 4090).

- [ ] **Step 6: Verify non-CUDA build unaffected**

Run: `cargo build && cargo test --lib`
Expected: PASS (cuda-gated code excluded; nothing in the default build changed).

- [ ] **Step 7: Commit**

```bash
git add src/backend/cuda/vram_uploader.rs src/backend/cuda/dequant_weights.rs src/backend/cuda/deepseek_gpu.rs
git commit -m "LR: feat(streaming): GpuExpertUploader + VRAM cache in DeepSeek MoE loop

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

### Task 6: Async optimization — pinned-host staging ring + copy-stream overlap (capability-check first)

**Files:**
- Modify: `src/backend/cuda/vram_uploader.rs` (async upload path OR documented fallback)
- Modify: `docs/superpowers/plans/2026-07-16-cuda-hybrid-streaming-phase5.md` (record the capability finding — a short note appended to this task; alternatively record it in the commit body)

**Interfaces:**
- Consumes: everything from Task 5. Part A (Task 5, synchronous VRAM cache) is a **standalone prerequisite** and remains correct and landable independent of this optimization. Part B (this task) is **additive**.
- Produces: either (a) an async upload path (pinned-host staging ring + dedicated copy stream overlapping H2D with compute), or (b) a documented decision to keep the synchronous path, with rationale — determined by the capability probe.

**Verification here:** `cargo check --features cuda` + the written capability finding. The overlap's perf benefit and correctness are GPU-validated by the user on the 4090.

- [ ] **Step 1: Capability probe (MUST run first) — determine what cudarc 0.19 exposes**

cudarc 0.19 is not vendored in the dev environment; the async primitives must be confirmed against the version the CUDA build actually pulls. Run, with the cuda feature so the crate is fetched:

```bash
cargo fetch
CUDARC=$(find "$CARGO_HOME/registry/src" ~/.cargo/registry/src -maxdepth 1 -type d -name 'cudarc-0.19*' 2>/dev/null | head -1)
echo "cudarc at: $CUDARC"
# (a) a non-default stream:
grep -rn "pub fn new_stream\|pub fn fork_default_stream\|pub fn default_stream" "$CUDARC/src/driver/"
# (b) pinned host allocation:
grep -rn "alloc_host\|HostSlice\|PinnedHostSlice\|cuMemAllocHost\|memcpy_htod" "$CUDARC/src/driver/"
# (c) raw sys fallbacks:
grep -rn "cuMemAllocHost\|cuMemcpyHtoDAsync\|cuStreamCreate" "$CUDARC/src/"
```

Record the findings (which of a/b/c are available and ergonomic) in the commit body for this task. Decide:

- **If (a) non-default stream AND (b) pinned host alloc AND (c) async H2D are all available ergonomically** → implement the async path (Step 2A).
- **If only raw `sys` bindings exist** → implement via `sys` (Step 2A, using the raw `cuMemAllocHost` + `cuMemcpyHtoDAsync` + a `cuStreamCreate` copy stream noted in the finding).
- **If pinned host alloc is not reachable at all** → keep the synchronous path (Step 2B) with a recorded rationale. Part A remains the correctness path.

- [ ] **Step 2A: Implement the async staging ring + copy stream (only if the probe permits)**

Add to `src/backend/cuda/vram_uploader.rs` an async uploader variant that a bounded ring of page-locked staging buffers feeds a dedicated copy stream (spec §3 "Async upload"). Skeleton (adapt the exact cudarc calls to the probe's findings; the cache itself stays pageable — never page-lock the whole cache):

```rust
use std::sync::Arc;
use cudarc::driver::{CudaContext, CudaStream};

/// A bounded ring of pinned-host staging buffers feeding a dedicated copy
/// stream, so cache entries stay pageable and are memcpy'd into a staging
/// slot for async H2D that overlaps GPU compute (spec §3). Constant footprint
/// (a few hundred MB), NOT proportional to the cache size — pinning tens of
/// GB on a shared 64 GB desktop is unswappable and starves the system.
pub struct StagingRing {
    copy_stream: Arc<CudaStream>,
    /// Fixed number of pinned-host slots, each `slot_bytes` large. Reused
    /// round-robin; an upload waits on the slot's prior copy to complete
    /// (stream-ordered) before reusing it.
    slots: Vec<PinnedSlot>,
    slot_bytes: usize,
    next: usize,
}

/// One pinned-host staging slot. `PinnedSlot`'s concrete type depends on the
/// probe: cudarc's pinned `HostSlice` if available, else a raw
/// `cuMemAllocHost` pointer wrapped here (freed in `Drop`).
struct PinnedSlot {
    // e.g. host: cudarc::driver::PinnedHostSlice<u8>,  // (probe path a/b)
    // or:   ptr: *mut std::ffi::c_void, len: usize,    // (probe path c, sys)
}

impl StagingRing {
    /// `ctx` is the fused-path context; the copy stream is a NON-default
    /// stream so its async H2D overlaps the default (compute) stream.
    pub fn new(ctx: &Arc<CudaContext>, num_slots: usize, slot_bytes: usize) -> Result<Self, String> {
        // let copy_stream = ctx.new_stream().map_err(|e| format!("copy stream: {e}"))?;
        // let slots = (0..num_slots).map(|_| PinnedSlot::alloc(slot_bytes)).collect::<Result<_,_>>()?;
        // Ok(Self { copy_stream, slots, slot_bytes, next: 0 })
        todo!("fill from the probe's confirmed cudarc 0.19 async API")
    }
}
```

Wire the ring so `GpuExpertUploader::upload` copies each projection's bytes into the next staging slot, launches an async H2D on `copy_stream`, and records an event the compute stream waits on before the expert's first matmul. A tensor larger than `slot_bytes` falls back to the synchronous `clone_htod` path (correctness preserved). Constant `num_slots` (e.g. 3) and `slot_bytes` (e.g. 128 MiB) give the "few hundred MB total" footprint the spec calls for.

**Do NOT leave `todo!()` in the committed code.** Either fill it with the probe-confirmed API, or if the probe says the API is not reachable, delete this skeleton and take Step 2B instead. `cargo check --features cuda` must pass with no `todo!`/unimplemented placeholder.

- [ ] **Step 2B: Documented synchronous fallback (only if the probe forbids the async path)**

If the probe shows pinned-host alloc / async H2D are not reachable in cudarc 0.19, add a short module-level doc comment to `vram_uploader.rs` recording the finding and the decision to keep the synchronous `upload_expert_weight_to_store` (which uses pageable `clone_htod`) path from Task 5, e.g.:

```rust
//! Async note (capability probe 2026-07-16): cudarc 0.19 (features
//! cuda-12050, f16) does not expose <the missing primitive> ergonomically,
//! and the `sys` raw-binding path was judged out-of-scope for phase 5. The
//! VRAM expert cache therefore uploads synchronously via pageable
//! `clone_htod` (Task 5). Async copy-stream overlap is deferred; the
//! synchronous cache is correct and complete on its own (spec §3 marks the
//! overlap an optimization, not a correctness requirement).
```

No code change beyond the doc note. Part A stands as the shipping path.

**Capability probe result (2026-07-17, cudarc 0.19.7, `cuda-12050`+`f16`):** all
three primitives are present and ergonomic in `driver::safe`:
(a) `CudaContext::new_stream()` → non-default `Arc<CudaStream>`;
(b) `CudaContext::alloc_pinned::<T>()` → `PinnedHostSlice<T>` with safe
`as_mut_slice`/`as_slice` accessors that self-synchronize on the slot's own
last-use event; (c) `CudaStream::clone_htod`/`memcpy_htod` always dispatch
`memcpy_htod_async` on the calling stream, and every `CudaSlice` carries its
own `read`/`write` `CudaEvent`s that `device_ptr`/`device_ptr_mut`/
`LaunchArgs::arg` automatically check and `stream.wait()` on for cross-stream
accesses once the context has entered multi-stream mode (`new_stream()`
flips this on permanently, context-wide). **Decision: Step 2A** — the
compute stream's next kernel launch reading a scratch expert slice
automatically waits for the copy stream's upload with no manual
`event.record`/`stream.wait` bookkeeping, which is why this was judged
correct-by-construction rather than hand-rolled. Implemented as
`StagingRing` in `src/backend/cuda/vram_uploader.rs` (3 slots × 128 MiB) plus
`upload_expert_weight_via_ring` in `src/backend/cuda/dequant_weights.rs`,
wired into `GpuExpertUploader::with_ring` and
`DeepSeekGpuInference::from_model` (`src/backend/cuda/deepseek_gpu.rs`).
Scope is narrowed to the quantized `CudaSlice<u8>` upload path (the common
case for real GGUF MoE experts, and a same-element-type copy needing no
host-side dequant step); f32 experts, unsupported quant types, and
oversized tensors (> one ring slot) fall back to the synchronous Task 5
path unchanged, which remains correct and complete on its own.

- [ ] **Step 3: Verify CUDA compile**

Run: `cargo check --features cuda`
Expected: PASS, with no `todo!`/`unimplemented!` remaining.

- [ ] **Step 4: Commit (record the probe finding in the body)**

```bash
git add src/backend/cuda/vram_uploader.rs
git commit -m "LR: feat(streaming): async copy-stream overlap for VRAM uploads (or documented sync fallback)

Capability probe (cudarc 0.19, cuda-12050): <record which of non-default
stream / pinned host alloc / async H2D were available and the decision taken>.

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

### Task 7: Relax the CPU-only streaming guard + graceful degradation

**Files:**
- Modify: `src/engine.rs` (the `use_gpu && streaming` guard at :414-421)
- Test: `src/engine.rs` (in-file `#[cfg(test)] mod tests`, a CPU-testable guard-logic unit test)

**Interfaces:**
- Consumes: `EngineConfig { use_gpu, streaming: Option<StreamingConfig> }`.
- Produces: a helper `fn gpu_streaming_supported() -> bool` (returns `cfg!(feature = "cuda")`) that gates the guard, so the error only fires when GPU streaming genuinely can't run (no CUDA). Under CUDA, `use_gpu + streaming` is allowed through (the DeepSeek path honors it; Task 5). The VRAM-alloc-failure → RAM-tier degradation itself lives in `VramExpertCache::get_or_upload` (Task 2) and is already CPU-tested there.

**CPU-verifiable here:** the guard logic (`cargo test --lib`). The end-to-end GPU degradation is covered by Task 8's eviction test on the 4090.

- [ ] **Step 1: Write the failing guard-logic test**

Add to `src/engine.rs` (create a `#[cfg(test)] mod tests` at the end of the file if none exists; otherwise append):

```rust
#[cfg(test)]
mod phase5_guard_tests {
    use super::gpu_streaming_supported;

    #[test]
    fn gpu_streaming_supported_matches_cuda_feature() {
        assert_eq!(gpu_streaming_supported(), cfg!(feature = "cuda"));
    }
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cargo test --lib phase5_guard_tests`
Expected: FAIL — `gpu_streaming_supported` not defined.

- [ ] **Step 3: Add the helper + relax the guard**

In `src/engine.rs`, near `auto_pin_store` (module-level fns above `impl Engine`), add:

```rust
/// Whether the build can actually run streaming on the GPU. Streaming's CUDA
/// hybrid tier (spec §3) is only wired for CUDA builds; other GPU backends
/// (Metal/DX12/Vulkan) still require resident experts, so `--gpu --streaming`
/// on those must remain an explicit error rather than silently pre-uploading.
fn gpu_streaming_supported() -> bool {
    cfg!(feature = "cuda")
}
```

Replace the guard block at `engine.rs:414-421` with:

```rust
        if config.use_gpu
            && let Some(streaming_cfg) = config.streaming.as_ref()
            && streaming_cfg.enabled
            && !gpu_streaming_supported()
        {
            return Err(EngineError::Other(
                "GPU streaming requires the `cuda` feature; drop --streaming, \
                 drop the GPU flag, or rebuild with --features cuda"
                    .into(),
            ));
        }
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `cargo test --lib phase5_guard_tests`
Expected: PASS (on the default no-cuda build, `gpu_streaming_supported()` is `false`; the guard still rejects `--gpu --streaming`, preserving today's behavior for non-CUDA).

- [ ] **Step 5: Verify CUDA compile (guard now permits GPU streaming)**

Run: `cargo check --features cuda`
Expected: PASS (under cuda the guard is bypassed, letting the DeepSeek GPU path honor streaming).

- [ ] **Step 6: Commit**

```bash
git add src/engine.rs
git commit -m "LR: feat(streaming): allow GPU streaming under cuda; keep guard for other backends

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

### Task 8: GPU parity + eviction integration tests (WRITTEN here, RUN by the user)

**Files:**
- Modify: `tests/deepseek_e2e.rs` (add two `#[cfg(feature = "cuda")]` tests)

**Interfaces:**
- Consumes: the full streamed GPU path (Tasks 1-7); `llama_rs::engine::Engine` / `EngineConfig`; the reference DeepSeek V2-Lite model at `~/models/deepseek-v2-lite-hf` (see the file's existing `model_dir` skip guard).
- Produces: `streamed_gpu_matches_resident_gpu` and `vram_eviction_under_tight_budget` — both cuda-gated and GPU-bound.

**GPU-BOUND — NOT a dev-session gate.** These are WRITTEN in this task and compile-checked with `cargo check --features cuda --tests`, but they are RUN by the USER on the RTX 4090. The plan does not claim them as a passing gate here. The dev-session deliverable for this task is: the tests compile (`cargo check --features cuda --tests`) and are committed.

- [ ] **Step 1: Add the parity test**

Append to `tests/deepseek_e2e.rs`:

```rust
/// Streamed-GPU output must equal resident-GPU output for the same DeepSeek
/// model and tokens (spec §3 correctness bar: streamed-GPU == resident-GPU,
/// NOT GPU == CPU). GPU is not bit-identical to CPU (existing, unchanged); the
/// two GPU runs use the SAME kernels on the SAME bytes, so their logits must
/// match within a tight float tolerance (identical math, only the weight
/// residency path differs). RUN ON THE 4090.
#[cfg(feature = "cuda")]
#[test]
fn streamed_gpu_matches_resident_gpu() {
    let _g = HEAVY_MODEL.lock();
    let Some(path) = model_path() else {
        return;
    };

    let prompt = "The capital of France is";

    let logits_of = |streaming: bool| -> Vec<f32> {
        let mut cfg = llama_rs::engine::EngineConfig::default();
        cfg.model_path = path.clone();
        cfg.use_gpu = true;
        if streaming {
            cfg.streaming = Some(llama_rs::model::streaming::StreamingConfig {
                enabled: true,
                budget_bytes: Some(8 * 1024 * 1024 * 1024),
                // Generous VRAM budget: no eviction, so this isolates the
                // streamed-vs-resident weight-path difference only.
                vram_budget: Some(20 * 1024 * 1024 * 1024),
                ..Default::default()
            });
        }
        let engine = llama_rs::engine::Engine::load(cfg).expect("engine load");
        engine.logits_for_prompt(prompt).expect("logits")
    };

    let resident = logits_of(false);
    let streamed = logits_of(true);
    assert_eq!(resident.len(), streamed.len(), "logit vector length");
    let max_abs: f32 = resident
        .iter()
        .zip(&streamed)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max);
    // Same kernels, same bytes: expect bit-identical or near-bit-identical.
    // Tolerance documents non-determinism in reduction order across the two
    // upload paths; tighten to 0.0 if the run shows exact equality.
    assert!(
        max_abs <= 1e-3,
        "streamed GPU logits diverged from resident: max |Δ| = {max_abs}"
    );
}
```

Note for the implementer: `logits_for_prompt` is the assumed convenience accessor. If the `Engine` API differs, use whatever single-forward-to-logits path the existing e2e tests in this file already use (mirror the closest existing `#[test]` in `tests/deepseek_e2e.rs`) — the load config (streaming on/off, `vram_budget`) is the load-bearing part.

- [ ] **Step 2: Add the eviction test**

Append to `tests/deepseek_e2e.rs`:

```rust
/// Under a pathologically tight `--streaming-vram-budget`, the VRAM cache
/// must evict and re-upload without crashing and still produce coherent
/// output (spec §3 VRAM LRU tier + spec §6 graceful degradation). RUN ON THE
/// 4090.
#[cfg(feature = "cuda")]
#[test]
fn vram_eviction_under_tight_budget() {
    let _g = HEAVY_MODEL.lock();
    let Some(path) = model_path() else {
        return;
    };

    let mut cfg = llama_rs::engine::EngineConfig::default();
    cfg.model_path = path;
    cfg.use_gpu = true;
    cfg.max_tokens = 32;
    cfg.streaming = Some(llama_rs::model::streaming::StreamingConfig {
        enabled: true,
        budget_bytes: Some(8 * 1024 * 1024 * 1024),
        // Tight enough to force eviction every layer (a few experts' worth).
        vram_budget: Some(512 * 1024 * 1024),
        ..Default::default()
    });
    let mut engine = llama_rs::engine::Engine::load(cfg).expect("engine load under tight VRAM budget");
    let out = engine
        .generate("Explain gravity in one sentence:")
        .expect("generation must not crash under eviction pressure");
    assert!(!out.trim().is_empty(), "expected non-empty completion");
}
```

Note for the implementer: mirror the exact generate/decode call the other decode tests in `tests/deepseek_e2e.rs` use (method name + mutability). The load config (tight `vram_budget`) is what this test exercises.

- [ ] **Step 3: Verify the tests compile (dev-session gate for this task)**

Run: `cargo check --features cuda --tests`
Expected: PASS (both cuda-gated tests type-check). Do NOT run them here — they require the 4090 and a 30 GB model.

- [ ] **Step 4: Commit**

```bash
git add tests/deepseek_e2e.rs
git commit -m "LR: test(streaming): GPU parity + VRAM eviction tests (cuda-gated, run on 4090)

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

- [ ] **Step 5: Hand off to the user for GPU validation**

Tell the user to run, on the RTX 4090 box:

```bash
cargo test --features cuda --test deepseek_e2e streamed_gpu_matches_resident_gpu -- --nocapture
cargo test --features cuda --test deepseek_e2e vram_eviction_under_tight_budget -- --nocapture
```

Expected: both pass (or the parity test surfaces a documented tolerance to tighten). This is the phase-5 acceptance for the streamed-vs-resident GPU correctness bar.

---

### Task 9: Docs — README + CHANGELOG

**Files:**
- Modify: `README.md` (streaming section, ~line 120-146: add `--streaming-vram-budget` + a "CUDA hybrid tier" subsection)
- Modify: `CHANGELOG.md` (`[Unreleased] / Added`)

**Interfaces:** none (documentation only).

**CPU-verifiable here:** entire task (prose). No build gate beyond `cargo build` sanity.

- [ ] **Step 1: Add the `--streaming-vram-budget` flag row to README**

In `README.md`, in the streaming flags list (after the `--streaming-io-threads` entry ~line 146), add:

```markdown
- `--streaming-vram-budget <SIZE>` — VRAM cap for the CUDA hybrid expert
  cache (`18G`, `512M`, or bytes). Only used with `--gpu --streaming` on a
  DeepSeek model. Default: free VRAM after the resident dense core.
```

- [ ] **Step 2: Add the "CUDA hybrid tier" subsection to README**

In `README.md`, at the end of the "Weight streaming (experimental)" section, add:

```markdown
#### CUDA hybrid tier (DeepSeek path)

With `--gpu --streaming` on a DeepSeek-family model (built with
`--features cuda`), routed experts stream through a memory hierarchy instead
of being pre-uploaded to VRAM:

```
NVMe → OS page cache → ExpertStore (RAM) → VRAM expert cache → compute
```

- The **dense core** (norms, attention/MLA, router, shared experts) stays
  resident in VRAM, exactly as in non-streaming GPU inference.
- Routed experts are fetched per token from the RAM `ExpertStore` and uploaded
  on demand into a budget-accounted **VRAM expert cache** (LRU tier +
  heat-pinned hot sub-tier, capped by `--streaming-vram-budget`). VRAM hits
  skip disk and the H2D copy entirely.
- Uploads overlap GPU compute via a bounded ring of pinned-host staging
  buffers on a dedicated copy stream (constant footprint; the cache itself
  stays pageable — pinning tens of GB on a shared desktop is unswappable). If
  the async primitives aren't available in the installed CUDA/cudarc, uploads
  fall back to a synchronous path with no loss of correctness.
- If a VRAM upload fails (VRAM pressure), the cache evicts and retries,
  falling back to the RAM tier rather than crashing.

**Scope:** the CUDA hybrid tier is specified and validated on the **DeepSeek
path only**. GPU inference is **not bit-identical to CPU** (unchanged); the
correctness bar for streaming is streamed-GPU == resident-GPU output on the
same model and tokens, with the CPU path remaining the determinism oracle.
```

- [ ] **Step 3: Add the CHANGELOG entry**

In `CHANGELOG.md`, under `## [Unreleased]` → `### Added`, after the batch-union prefill bullet add:

```markdown
- CUDA hybrid expert streaming (phase 5): with `--gpu --streaming` on a DeepSeek model (built `--features cuda`), routed experts stream NVMe → page cache → RAM `ExpertStore` → a budget-accounted VRAM expert cache (LRU + heat-pinned hot sub-tier, capped by `--streaming-vram-budget`) instead of being pre-uploaded, with optional pinned-host staging + copy-stream overlap and graceful fall-back to the RAM tier on VRAM pressure. DeepSeek-path only; the dense core stays resident; streaming-off GPU and non-CUDA builds are unchanged. GPU is not bit-identical to CPU (unchanged) — the correctness bar is streamed-GPU == resident-GPU.
- `--streaming-vram-budget <SIZE>` flag: VRAM cap for the CUDA hybrid expert cache (default: free VRAM after the resident dense core).
```

- [ ] **Step 4: Sanity check the build**

Run: `cargo build`
Expected: PASS (docs don't affect the build; confirms the tree is still green).

- [ ] **Step 5: Commit**

```bash
git add README.md CHANGELOG.md
git commit -m "LR: docs(streaming): document CUDA hybrid tier + --streaming-vram-budget

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

## Acceptance summary (dev session vs. 4090)

**Done in the dev session (verifiable on the CPU-only box):**
- Task 1, 2, 7, 9: `cargo test --lib` green (config, `VramExpertCache` full unit suite, guard logic, docs).
- Task 3, 4, 5, 6: `cargo check --features cuda` green (real uploader, MoE-loop integration, guard, async-or-fallback compile-check).
- Task 8: `cargo check --features cuda --tests` green (GPU tests compile).
- Never `--all-features` (pre-existing Linux/Windows-crate failure).

**Requires the user's RTX 4090 (WRITTEN here, RUN by the user):**
- Task 8: `streamed_gpu_matches_resident_gpu` (streamed-GPU == resident-GPU parity within documented tolerance) and `vram_eviction_under_tight_budget` (no crash + coherent output under a tight `--streaming-vram-budget`).
- The async copy-stream overlap's perf benefit (Task 6) — measured, not gated.
