# Learning Cache (Phase 3) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The streaming expert cache learns which experts are hot — recording
per-(layer, expert) routing heat, persisting it across runs in a usage file,
auto-pinning the hottest experts into a never-evicted tier at load, and
optionally re-pinning live at generation boundaries — so warm-start decode
stops paying disk latency for the experts the model actually uses.

**Architecture:** Spec §2 of
`docs/superpowers/specs/2026-07-13-expert-weight-streaming-design.md`.
All state lives on the existing `CacheState` under the existing `cache`
mutex (heat table + pinned map); `get_many` consults pinned before the LRU
and bumps heat on every routed access (every call is committed-token
routing — verified: no speculative callers exist). Persistence is a small
versioned binary file with a structural fingerprint (layer count +
per-layer expert counts — no model hash exists in-tree). The
generation-boundary hook (`on_generation_end`: decay → repin → save) is
caller-side: the CLI's existing stats block, the MTP early-return path, and
chat's per-turn drain.

**Tech Stack:** Rust 2024, existing crates only (no new dependencies).

## Global Constraints

- Streaming stays opt-in; all phase-3 behavior additionally gates on its own
  flags. With pinning/usage disabled, `get_many` behavior and outputs are
  identical to phase 2 (existing oracle suites are the regression net).
- Bit-identity oracle extends to the pinned tier: output with pinning ON
  must equal resident output byte-for-byte (pinned entries are ordinary
  `materialize_owned`/`materialize_view` products).
- Pinned entries are NEVER evicted by `evict_to_budget`; pinned bytes are
  accounted separately (`StoreStats.pinned_bytes`) against the pin budget,
  not the LRU budget.
- Repin and usage-file persistence are ADVISORY (spec §6): failures warn
  and never fail a generation. Corrupt/mismatched usage file → start cold
  with a warning.
- Every new lock site uses the poison-recovery convention
  `.unwrap_or_else(|p| p.into_inner())`.
- Heat updates happen only in `get_many` (committed routing); decay factor
  is a named constant `HEAT_DECAY: f32 = 0.9` applied once per
  `on_generation_end`.
- Usage-file writes are atomic (write `<path>.tmp`, then rename).
- Clean room: no llama.cpp/colibri source.
- Commit prefix `LR: <type>(streaming): <subject>`; stage files BY NAME
  (never `git add -A`); never `--all-features` (pre-existing Windows-crate
  failure). Gates per task: `cargo test --lib` (+ named suites); final:
  `cargo test --test streaming_bit_identity`, `--test streaming_safetensors`,
  `cargo check --features cuda`.

## File Structure

- Modify: `src/model/streaming/store.rs` — heat table + pinned tier on
  `CacheState`; `StoreStats` additions; `pin_experts`/`auto_pin`/
  `on_generation_end`/`heat_snapshot` on `ExpertStore`
- Create: `src/model/streaming/usage.rs` — usage-file format (save/load,
  fingerprint, checksum)
- Modify: `src/model/streaming/config.rs` — `usage_file`, `pin_budget`,
  `repin` fields + flags fn
- Modify: `src/model/streaming/mod.rs` — module + re-exports
- Modify: `src/engine.rs` — auto-pin call after build; usage-file default
  derivation from `EngineConfig.model_path`
- Modify: `src/main.rs` — three flags; `on_generation_end` hook sites
  (run_inference stats block, MTP path, run_chat per-turn)
- Test: unit tests inline; integration in `tests/streaming_learning.rs`
- Docs: `README.md`, `CHANGELOG.md`

---

### Task 1: Heat table — record, snapshot, decay

**Files:**
- Modify: `src/model/streaming/store.rs` (`CacheState` at :165-175, `StoreStats` at :135-142, `get_many` count sites at :351-355 / :386-388 / :455-474)

**Interfaces:**
- Consumes: existing `CacheState`/`get_many` flow (survey-verified line refs above)
- Produces:
  - `CacheState.heats: HashMap<(usize, usize), f32>` (bumped +1.0 per routed expert access, in BOTH ViewOnly and LRU branches, hits and misses alike)
  - `pub(crate) const HEAT_DECAY: f32 = 0.9;`
  - `ExpertStore::heat_snapshot(&self) -> Vec<((usize, usize), f32)>` (under the cache lock; sorted hottest-first)
  - `ExpertStore::decay_heats(&self)` (multiply all by `HEAT_DECAY`; prune entries below `1e-3` to bound the map)

- [ ] **Step 1: Write the failing test** (store.rs test module; fixtures `test_fixture_n(4)` at :606)

```rust
#[test]
fn heats_record_per_routed_access_and_decay() {
    let (_dir, f, specs) = test_fixture_n(4);
    let store = ExpertStore::new(
        Arc::new(WeightSource::Gguf(f)),
        StreamingConfig { enabled: true, cache: CacheMode::Lru,
            budget_bytes: Some(1 << 20), ..Default::default() },
    );
    store.register_layer(0, specs);

    store.get_many(0, &[0, 1]).unwrap(); // both +1.0
    store.get_many(0, &[0]).unwrap();    // expert 0 → 2.0 (hit still counts)
    let heats: std::collections::HashMap<_, _> =
        store.heat_snapshot().into_iter().collect();
    assert_eq!(heats[&(0, 0)], 2.0);
    assert_eq!(heats[&(0, 1)], 1.0);
    // Hottest-first ordering
    assert_eq!(store.heat_snapshot()[0].0, (0, 0));

    store.decay_heats();
    let heats: std::collections::HashMap<_, _> =
        store.heat_snapshot().into_iter().collect();
    assert!((heats[&(0, 0)] - 1.8).abs() < 1e-6);
}

#[test]
fn heats_record_in_view_only_mode_too() {
    let (_dir, f, specs) = test_fixture_n(2);
    let store = ExpertStore::new(
        Arc::new(WeightSource::Gguf(f)),
        StreamingConfig { enabled: true, cache: CacheMode::ViewOnly,
            ..Default::default() },
    );
    store.register_layer(0, specs);
    store.get_many(0, &[1]).unwrap();
    assert_eq!(store.heat_snapshot()[0], ((0, 1), 1.0));
}
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cargo test --lib streaming::store::tests::heats`
Expected: FAIL — `heat_snapshot`/`decay_heats` not found.

- [ ] **Step 3: Implement** per the interface block. Heat bumps go exactly
where hits/misses are counted today (ViewOnly loop :351-355; LRU classify
hit :386-388; LRU insert-as-miss and race-hit sites :447/:455-474 — one
bump per requested id per call, mirroring the existing hit+miss counting
so `sum(heats) == hits + misses` holds before any decay). Add that
invariant as a `debug_assert!` where cheap or as a test assertion.

- [ ] **Step 4: Run tests**

Run: `cargo test --lib streaming::store`
Expected: PASS (all existing + 2 new; stress test still green)

- [ ] **Step 5: Commit**

```bash
git add src/model/streaming/store.rs
git commit -m "LR: feat(streaming): per-expert routing heat table with decay"
```

---

### Task 2: Pinned tier

**Files:**
- Modify: `src/model/streaming/store.rs` (`CacheState`, `evict_to_budget` at :209, `get_many_lru` classify loop at :377-393, `StoreStats`)

**Interfaces:**
- Consumes: Task 1; `materialize_owned` (:503) / `materialize_view` (:561)
- Produces:
  - `CacheState.pinned: HashMap<(usize, usize), Arc<CachedExpert>>` — consulted FIRST in the classify loop (a pinned hit counts as `hits += 1` and `pin_hits += 1`, bumps heat, and does NOT touch the LRU); `evict_to_budget` untouched (separate map = structurally never evicted)
  - `StoreStats` gains `pub pinned_bytes: u64` and `pub pin_hits: u64`
  - `ExpertStore::pin_experts(&self, keys: &[(usize, usize)], budget: u64) -> Result<u64, String>` — materializes (owned; requant applies as in normal misses) and pins in the given order until `budget` bytes are consumed or keys are exhausted; skips already-pinned; returns pinned bytes; specs resolved through `layers`; unknown keys → skipped with a warn (advisory)
  - `ExpertStore::unpin(&self, key: (usize, usize)) -> bool` (internal use by repin; removed entry just drops — it will stream on next use)
  - ViewOnly mode: `pin_experts` returns `Err("pinning requires the LRU cache")` (views own nothing; consistent with the requant restriction pattern in `validate_budget`)

- [ ] **Step 1: Write the failing tests**

```rust
#[test]
fn pinned_experts_never_evict_and_count_pin_hits() {
    let (_dir, f, specs) = test_fixture_n(4);
    let per_expert: usize = specs[0].gate.len + specs[0].up.len + specs[0].down.len;
    let store = ExpertStore::new(
        Arc::new(WeightSource::Gguf(f)),
        StreamingConfig { enabled: true, cache: CacheMode::Lru,
            budget_bytes: Some(per_expert as u64), // LRU fits exactly 1
            ..Default::default() },
    );
    store.register_layer(0, specs);

    let pinned = store.pin_experts(&[(0, 3)], (2 * per_expert) as u64).unwrap();
    assert_eq!(pinned, per_expert as u64);
    assert_eq!(store.stats().pinned_bytes, per_expert as u64);

    // Thrash the LRU with other experts; expert 3 must stay served from
    // the pinned tier (pin_hits) and never be evicted or re-fetched.
    for _ in 0..4 {
        store.get_many(0, &[0]).unwrap();
        store.get_many(0, &[1]).unwrap();
        store.get_many(0, &[3]).unwrap();
    }
    let s = store.stats();
    assert_eq!(s.pin_hits, 4);
    // Expert 3 was fetched exactly once (during pin), never as an LRU miss:
    // misses = pin-materialize is NOT a miss; only experts 0/1 missed.
    assert_eq!(s.pinned_bytes, per_expert as u64);

    // Data correctness from the pinned tier (fixture value convention).
    let got = store.get_many(0, &[3]).unwrap();
    assert_eq!(got[0].expert.gate_proj.as_f32().unwrap()[0], 3000.0);
}

#[test]
fn pin_respects_budget_and_order() {
    let (_dir, f, specs) = test_fixture_n(4);
    let per_expert: usize = specs[0].gate.len + specs[0].up.len + specs[0].down.len;
    let store = ExpertStore::new(
        Arc::new(WeightSource::Gguf(f)),
        StreamingConfig { enabled: true, cache: CacheMode::Lru,
            budget_bytes: Some(1 << 20), ..Default::default() },
    );
    store.register_layer(0, specs);
    // Budget for 2; ask for 3 in priority order → first 2 pinned.
    let pinned = store
        .pin_experts(&[(0, 2), (0, 0), (0, 1)], (2 * per_expert) as u64)
        .unwrap();
    assert_eq!(pinned, (2 * per_expert) as u64);
    store.get_many(0, &[2, 0, 1]).unwrap();
    assert_eq!(store.stats().pin_hits, 2); // 2 and 0 pinned; 1 missed
}
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cargo test --lib streaming::store::tests::pin`
Expected: FAIL — `pin_experts` not found.

- [ ] **Step 3: Implement.** Note the pin-materialize path reuses
`materialize_owned` (requant applies; `CachedExpert.bytes` = post-requant
size counts against the pin budget) but must NOT increment `misses`/
`bytes_read`-as-miss — add a distinct accounting path (or parameterize):
pin fetches add to `bytes_read` (real disk I/O) but not `misses`. Document
on `StoreStats`.

- [ ] **Step 4: Run tests** — all store tests including
`get_many_parallel_stress_holds_invariants` (:956) and
`lru_bit_identical_to_view_mode` must stay green.

Run: `cargo test --lib streaming::store`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/model/streaming/store.rs
git commit -m "LR: feat(streaming): never-evicted pinned expert tier"
```

---

### Task 3: Usage-file format

**Files:**
- Create: `src/model/streaming/usage.rs`
- Modify: `src/model/streaming/mod.rs` (add `mod usage;` + re-export `UsageFile`)

**Interfaces:**
- Consumes: nothing from store (pure serialization module)
- Produces:

```rust
/// On-disk routing-heat persistence (spec §2). Little-endian binary:
/// magic "LRSU" | version u32 (=1) | fingerprint | entry count u64 |
/// entries [(layer u32, expert u32, heat f32)...] | crc32 u32 (of all
/// preceding bytes). Fingerprint = layer count u32 + per-layer
/// (layer_idx u32, expert_count u32) sorted by layer — a weak structural
/// identity check (no model hash exists in-tree; spec §6: any mismatch
/// or corruption → start cold).
pub struct UsageFile {
    pub fingerprint: Vec<(u32, u32)>, // (layer_idx, expert_count), sorted
    pub heats: Vec<(u32, u32, f32)>,  // (layer, expert, heat)
}

impl UsageFile {
    pub fn save(&self, path: &Path) -> Result<(), String>;   // atomic: .tmp + rename
    pub fn load(path: &Path, expected_fingerprint: &[(u32, u32)]) -> Option<UsageFile>;
    // load returns None (never errors, never panics) on: missing file, bad
    // magic/version, checksum mismatch, fingerprint mismatch, truncation.
}
```

CRC32: implement the standard table-driven CRC-32 (IEEE) inline (~20
lines; no new dependency — check first whether the repo already has one:
`grep -ri "crc32\|crc-32" src/` and reuse if so).

- [ ] **Step 1: Write the failing tests** (usage.rs test module)

```rust
#[test]
fn usage_file_round_trips() {
    let dir = tempfile::TempDir::new().unwrap();
    let path = dir.path().join("m.llrs-usage");
    let fp = vec![(0u32, 4u32), (1, 4)];
    let uf = UsageFile {
        fingerprint: fp.clone(),
        heats: vec![(0, 3, 7.5), (1, 0, 2.25)],
    };
    uf.save(&path).unwrap();
    let loaded = UsageFile::load(&path, &fp).unwrap();
    assert_eq!(loaded.heats, uf.heats);
}

#[test]
fn usage_file_rejects_corruption_and_mismatch() {
    let dir = tempfile::TempDir::new().unwrap();
    let path = dir.path().join("m.llrs-usage");
    let fp = vec![(0u32, 4u32)];
    UsageFile { fingerprint: fp.clone(), heats: vec![(0, 1, 1.0)] }
        .save(&path).unwrap();

    // Fingerprint mismatch (different expert count) → None
    assert!(UsageFile::load(&path, &[(0, 8)]).is_none());
    // Flip a byte → checksum fails → None
    let mut bytes = std::fs::read(&path).unwrap();
    let mid = bytes.len() / 2;
    bytes[mid] ^= 0xFF;
    std::fs::write(&path, &bytes).unwrap();
    assert!(UsageFile::load(&path, &fp).is_none());
    // Truncation → None, no panic
    std::fs::write(&path, &bytes[..bytes.len() - 3]).unwrap();
    assert!(UsageFile::load(&path, &fp).is_none());
    // Missing file → None
    assert!(UsageFile::load(&dir.path().join("nope"), &fp).is_none());
}
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cargo test --lib streaming::usage`
Expected: FAIL — module missing.

- [ ] **Step 3: Implement** per the format doc above. All reads
bounds-checked (`get(..)`/`try_into` — no slicing panics on truncated
input; this file is user-controlled input, phase-1 audit standard applies).

- [ ] **Step 4: Run tests** → PASS.

- [ ] **Step 5: Commit**

```bash
git add src/model/streaming/usage.rs src/model/streaming/mod.rs
git commit -m "LR: feat(streaming): usage-file persistence format"
```

---

### Task 4: Config + CLI flags

**Files:**
- Modify: `src/model/streaming/config.rs` (`StreamingConfig` :24-37, `Default` :39-49, `streaming_config_from_flags` :56-63 + its tests)
- Modify: `src/main.rs` (flags at :104-123 region; config build at :742-750; usage-file default derivation near :1211 where `model_path` is known)

**Interfaces:**
- Produces:
  - `StreamingConfig` gains: `pub usage_file: Option<std::path::PathBuf>` (None = persistence disabled), `pub pin_budget: Option<u64>` (None = auto-derive at engine level; `Some(0)` = pinning disabled), `pub repin: usize` (0 = off)
  - `streaming_config_from_flags(streaming, budget, io_threads, cache, requant, usage_file: Option<&str>, pin_budget: Option<&str>, repin: usize, available_ram) -> Result<StreamingConfig, String>` — `usage_file`: `Some("off")` → None, `Some(path)` → Some(path), `None` → None *at this level* (the CLI derives the default from model_path AFTER calling this fn, since this fn doesn't know the model path); `pin_budget` parsed via `parse_budget`; update ALL existing callers/tests (pass `None, None, 0`)
  - CLI flags on `run`: `--streaming-usage-file <PATH|off>` (help: default `<model>.llrs-usage` next to the model), `--streaming-pin-budget <SIZE>` (help: default = streaming budget minus working-set headroom when a usage file exists), `--streaming-repin <N>` (default 0)
  - main.rs after `streaming_config_from_flags`: if streaming enabled and `usage_file.is_none()` and the flag wasn't `"off"`, set `cfg.usage_file = Some(PathBuf::from(format!("{model_path_stem}.llrs-usage")))` (derive stem from the resolved model path; for directory models (SafeTensors dirs) place the file INSIDE the dir as `llrs-usage`)

- [ ] **Step 1: Write the failing tests** (config.rs test module)

```rust
#[test]
fn phase3_flags_parse() {
    let c = streaming_config_from_flags(
        true, None, 8, "lru", None,
        Some("/tmp/x.usage"), Some("1G"), 4, 1000,
    ).unwrap();
    assert_eq!(c.usage_file, Some(std::path::PathBuf::from("/tmp/x.usage")));
    assert_eq!(c.pin_budget, Some(1 << 30));
    assert_eq!(c.repin, 4);

    let off = streaming_config_from_flags(
        true, None, 8, "lru", None, Some("off"), None, 0, 1000,
    ).unwrap();
    assert_eq!(off.usage_file, None);
    assert_eq!(off.pin_budget, None);
}
```

- [ ] **Step 2: Run to verify FAIL** (`cargo test --lib streaming::config`)

- [ ] **Step 3: Implement** (including updating existing
`flags_to_config`/`requant_flag_parses` tests and the main.rs call site +
derivation; check `tests/streaming_cli.rs` still passes).

- [ ] **Step 4: Run** `cargo test --lib && cargo test --test streaming_cli && cargo build --features cli` → PASS.

- [ ] **Step 5: Commit**

```bash
git add src/model/streaming/config.rs src/main.rs
git commit -m "LR: feat(streaming): usage-file, pin-budget, and repin flags"
```

---

### Task 5: Auto-pin at load

**Files:**
- Modify: `src/model/streaming/store.rs` (`ExpertStore::auto_pin`)
- Modify: `src/engine.rs` (call site after model build, both GGUF :461 and SafeTensors :632 store paths; the call goes where the store is `Some` and layers are registered — right after the existing build+validate sequence in `Engine::load`)

**Interfaces:**
- Produces:
  - `ExpertStore::fingerprint(&self) -> Vec<(u32, u32)>` — from the `layers` map (sorted by layer)
  - `ExpertStore::auto_pin(&self) -> Result<u64, String>` — the orchestration: if `config.usage_file` is Some, `UsageFile::load(path, &self.fingerprint())`; if None → cold start (return Ok(0), warn only if the file EXISTED but failed to load — distinguish missing from corrupt for the message); else seed `CacheState.heats` from the loaded heats, compute the effective pin budget: `config.pin_budget` or auto-derive `budget_bytes.saturating_sub(floor)` where `floor` is `validate_budget`'s working-set floor (extract the floor computation into a shared private fn), then `pin_experts` hottest-first (heat > 0 only). Advisory: any internal error → warn + Ok(bytes_so_far). ViewOnly or pin budget 0 → Ok(0), no-op.
  - Engine: after the existing build path completes and `expert_store()` is Some, call `store.auto_pin()` — log the returned bytes at info level via the existing eprintln convention (`eprintln!("Streaming: auto-pinned {} bytes from usage file", n)` only when n > 0)

- [ ] **Step 1: Write the failing test** (store.rs tests)

```rust
#[test]
fn auto_pin_seeds_from_usage_file_hottest_first() {
    let dir = tempfile::TempDir::new().unwrap();
    let usage_path = dir.path().join("m.llrs-usage");
    let (_fdir, f, specs) = test_fixture_n(4);
    let per_expert: usize = specs[0].gate.len + specs[0].up.len + specs[0].down.len;

    let store = ExpertStore::new(
        Arc::new(WeightSource::Gguf(f)),
        StreamingConfig {
            enabled: true, cache: CacheMode::Lru,
            budget_bytes: Some(1 << 20),
            usage_file: Some(usage_path.clone()),
            pin_budget: Some((2 * per_expert) as u64), // room for 2
            ..Default::default()
        },
    );
    store.register_layer(0, specs);

    // Usage file says experts 2 (hot) and 0 (warm) matter; 1/3 cold.
    UsageFile {
        fingerprint: store.fingerprint(),
        heats: vec![(0, 2, 9.0), (0, 0, 5.0), (0, 1, 0.1)],
    }.save(&usage_path).unwrap();

    let pinned = store.auto_pin().unwrap();
    assert_eq!(pinned, (2 * per_expert) as u64);
    store.get_many(0, &[2, 0, 1]).unwrap();
    let s = store.stats();
    assert_eq!(s.pin_hits, 2); // 2 and 0 from pinned tier
    // Seeded heats survive (2 now 10.0 after the +1 access bump).
    let heats: std::collections::HashMap<_, _> =
        store.heat_snapshot().into_iter().collect();
    assert!((heats[&(0, 2)] - 10.0).abs() < 1e-6);
}

#[test]
fn auto_pin_cold_starts_on_missing_or_mismatched_file() {
    let (_fdir, f, specs) = test_fixture_n(2);
    let dir = tempfile::TempDir::new().unwrap();
    let store = ExpertStore::new(
        Arc::new(WeightSource::Gguf(f)),
        StreamingConfig {
            enabled: true, cache: CacheMode::Lru,
            budget_bytes: Some(1 << 20),
            usage_file: Some(dir.path().join("absent.llrs-usage")),
            pin_budget: Some(1 << 20),
            ..Default::default()
        },
    );
    store.register_layer(0, specs);
    assert_eq!(store.auto_pin().unwrap(), 0);
    assert_eq!(store.stats().pinned_bytes, 0);
}
```

- [ ] **Step 2: Run to verify FAIL**, **Step 3: Implement** (incl. the
engine call sites — assert via the integration test in Task 7 that the
engine path actually triggers it), **Step 4:** `cargo test --lib` PASS.

- [ ] **Step 5: Commit**

```bash
git add src/model/streaming/store.rs src/engine.rs
git commit -m "LR: feat(streaming): auto-pin hottest experts from usage file at load"
```

---

### Task 6: Generation-boundary hook — decay, repin, persist

**Files:**
- Modify: `src/model/streaming/store.rs` (`on_generation_end`, repin internals)
- Modify: `src/main.rs` (three hook sites: the stats block at :1242-1247; the MTP early-return path around :1223-1227 — hook BEFORE the return; run_chat per-turn after the stream drain at :1336-1341)

**Interfaces:**
- Produces:
  - `ExpertStore::on_generation_end(&self)` — in order: (1) live repin if `config.repin > 0` (see below); (2) `decay_heats()`; (3) if `usage_file` is Some, snapshot heats + fingerprint and `UsageFile::save` (warn on failure, never propagate). Cheap when everything is off (one lock, no-ops).
  - Repin (spec §2 semantics): find the hottest NON-pinned expert and the coldest pinned expert; if `hottest_unpinned.heat >= 1.25 * coldest_pinned.heat`, unpin the cold one and pin the hot one (materialize; if pinning fails, warn and stop); repeat at most `config.repin` times per call. All under one coherent view of heats/pins (single lock acquisition for the decision list; materialize outside the lock like get_many does — decide, drop lock, fetch, re-lock, install, verifying the decision is still valid or skipping).
  - `StoreStats.repin_swaps: u64` counter.
- Repin ordering note (spec): repin runs BEFORE decay so this generation's
  heat is compared at full weight. Hysteresis constant
  `REPIN_HYSTERESIS: f32 = 1.25` named at module level.

- [ ] **Step 1: Write the failing test**

```rust
#[test]
fn repin_swaps_hotter_streamed_for_coldest_pinned_with_hysteresis() {
    let dir = tempfile::TempDir::new().unwrap();
    let (_fdir, f, specs) = test_fixture_n(4);
    let per_expert: usize = specs[0].gate.len + specs[0].up.len + specs[0].down.len;
    let store = ExpertStore::new(
        Arc::new(WeightSource::Gguf(f)),
        StreamingConfig {
            enabled: true, cache: CacheMode::Lru,
            budget_bytes: Some(1 << 20),
            usage_file: Some(dir.path().join("u.llrs-usage")),
            pin_budget: Some(per_expert as u64), // exactly 1 pinned slot
            repin: 4,
            ..Default::default()
        },
    );
    store.register_layer(0, specs);
    store.pin_experts(&[(0, 0)], per_expert as u64).unwrap();

    // Make expert 3 much hotter than pinned expert 0.
    for _ in 0..10 { store.get_many(0, &[3]).unwrap(); }
    store.get_many(0, &[0]).unwrap(); // pinned heat = 1.0 (pin itself isn't an access)

    store.on_generation_end();
    let s = store.stats();
    assert_eq!(s.repin_swaps, 1);
    // Expert 3 now pinned: fetching it is a pin hit, not a miss.
    let before = store.stats().pin_hits;
    store.get_many(0, &[3]).unwrap();
    assert_eq!(store.stats().pin_hits, before + 1);
    // Usage file was written.
    assert!(dir.path().join("u.llrs-usage").exists());

    // Hysteresis: near-equal heats do NOT swap.
    store.get_many(0, &[1]).unwrap(); // heat 1 ≈ pinned 3's decayed heat? make explicit:
    // (construct explicitly: after decay, 3's heat is high; 1's heat 1.0 → no swap)
    let swaps = store.stats().repin_swaps;
    store.on_generation_end();
    assert_eq!(store.stats().repin_swaps, swaps);
}
```

(Tighten the hysteresis leg while implementing so the asserted values are
exact — derive expected heats by hand and comment the arithmetic.)

- [ ] **Step 2: Run to verify FAIL**, **Step 3: Implement** (store first,
then the three main.rs hook sites — each is one line:
`if let Some(store) = engine.expert_store() { store.on_generation_end(); }`
placed: (a) inside the existing stats block; (b) before the MTP path's
return; (c) in run_chat after each stream drain).

- [ ] **Step 4: Run** `cargo test --lib && cargo build --features cli` → PASS.

- [ ] **Step 5: Commit**

```bash
git add src/model/streaming/store.rs src/main.rs
git commit -m "LR: feat(streaming): generation-boundary decay, live repin, usage persist"
```

---

### Task 7: Warm-start integration oracle

**Files:**
- Create: `tests/streaming_learning.rs`
- Modify: `tests/common/mod.rs` only if a helper tweak is needed (prefer reuse)

**Interfaces:**
- Consumes: `write_tiny_moe_gguf()` (:40), `greedy_tokens_bytes_from_model` (:674), `floor_budget()`, the loader `set_streaming` + `expert_store()` pattern from `tests/streaming_bit_identity.rs:49-70`

- [ ] **Step 1: Write the tests** (oracle-style — expected to pass; failures are real bugs)

```rust
//! Phase-3 oracle: a second run warm-starts from the usage file the first
//! run wrote, pins the hottest experts, serves them without misses, and
//! produces byte-identical output.

mod common;

use llama_rs::model::streaming::{CacheMode, StreamingConfig};

#[test]
fn warm_start_pins_hot_experts_and_stays_bit_identical() {
    let (dir, path) = common::write_tiny_moe_gguf();
    let _keep = &dir;
    let usage = dir.path().join("model.llrs-usage");

    let run = |cfg: Option<StreamingConfig>| -> (Vec<u8>, llama_rs::model::streaming::StoreStats) {
        // mirror streaming_bit_identity.rs: loader, set_streaming, grab store,
        // build, decode 8 greedy tokens, call store.on_generation_end(),
        // return (bytes, stats)
        common::greedy_run_with_store(&path, cfg, &[1, 2, 3], 8)
    };

    let resident = run(None).0;

    // Run 1: cold, records + persists heats.
    let cold_cfg = StreamingConfig {
        enabled: true, cache: CacheMode::Lru,
        budget_bytes: Some(common::floor_budget()),
        usage_file: Some(usage.clone()),
        pin_budget: Some(0), // no pinning yet — pure recording
        ..Default::default()
    };
    let (cold_out, cold_stats) = run(Some(cold_cfg));
    assert_eq!(resident, cold_out);
    assert!(usage.exists(), "run 1 must persist the usage file");
    assert!(cold_stats.misses > 0);

    // Run 2: warm — auto-pin from the file with a generous pin budget.
    let warm_cfg = StreamingConfig {
        enabled: true, cache: CacheMode::Lru,
        budget_bytes: Some(common::floor_budget()),
        usage_file: Some(usage.clone()),
        pin_budget: Some(1 << 20),
        repin: 0,
        ..Default::default()
    };
    let (warm_out, warm_stats) = run(Some(warm_cfg));
    assert_eq!(resident, warm_out, "pinned tier must stay bit-identical");
    assert!(warm_stats.pinned_bytes > 0, "auto-pin must engage");
    assert!(warm_stats.pin_hits > 0, "decode must be served from pins");
    assert!(
        warm_stats.misses < cold_stats.misses,
        "warm start must miss less than cold ({} vs {})",
        warm_stats.misses, cold_stats.misses
    );
}
```

`common::greedy_run_with_store` is a small new helper generalizing the
engagement-test pattern (loader → set_streaming → store handle → build →
`greedy_tokens_bytes_from_model` → `store.on_generation_end()` → return
bytes + stats). Add a SafeTensors twin of the whole test using
`write_tiny_qwen3_moe_safetensors()` + the safetensors loader pattern
(auto-pin must work for both formats — it's format-agnostic at store
level, but the test proves the engine/loader wiring).

- [ ] **Step 2: Run** `cargo test --test streaming_learning` — make it
pass (product fixes if needed, never weakened assertions).

- [ ] **Step 3: Full gates**

Run: `cargo test --lib && cargo test --test streaming_bit_identity && cargo test --test streaming_safetensors && cargo check --features cuda`
Expected: all green (existing oracles unaffected).

- [ ] **Step 4: Commit**

```bash
git add tests/streaming_learning.rs tests/common/mod.rs
git commit -m "LR: test(streaming): warm-start learning-cache oracle"
```

---

### Task 8: Docs + changelog

**Files:**
- Modify: `README.md` (streaming section: learning cache paragraph + three flag rows; note the usage file is per-model, safe to delete anytime, and auto-invalidates on model change)
- Modify: `CHANGELOG.md` (`[Unreleased]` → Added: learning cache — routing-heat tracking, `<model>.llrs-usage` persistence, `--streaming-pin-budget` auto-pinning, `--streaming-repin` live adaptation)

- [ ] **Step 1: Write the docs** (tight, matching the existing section's tone)
- [ ] **Step 2: Final verification**: `cargo test` (full) + `cargo build --features cli`
- [ ] **Step 3: Commit**

```bash
git add README.md CHANGELOG.md
git commit -m "LR: docs(streaming): learning cache documentation"
```

---

## Verification checklist (end of phase 3)

- [ ] Both phase-2 oracles unchanged and green; new warm-start oracle green (GGUF + SafeTensors)
- [ ] Stress test green (pinned tier under concurrency)
- [ ] With `usage_file: None` and `pin_budget: Some(0)`/`repin: 0`, all stats and outputs identical to phase 2
- [ ] Manual (optional, real model): two consecutive `llama-rs run <model> --streaming ...` invocations — second run's stats line shows `pinned_bytes > 0`, `pin_hits > 0`, fewer misses
- [ ] Do NOT merge/PR without user sign-off

## Out of scope (later phases)

Async prefetch/batch-union (phase 4), CUDA hybrid + VRAM pin tier (phase 5),
MTP-aware heat exclusion (phase 7 — currently moot: no speculative
`get_many` callers exist, verified), KV persistence (phase 9).

## Risks

- **Pin-materialize vs budget interaction**: pinned bytes intentionally
  do NOT count against `budget_bytes`; total RAM = LRU budget + pin
  budget. The auto-derived pin budget (`budget - floor`) keeps the sum
  within the user's stated budget; an explicit `--streaming-pin-budget`
  is additive and documented as such in Task 8.
- **Chat-mode hook**: run_chat's per-turn boundary writes the usage file
  every turn — cheap (small file, atomic rename) but if profiling shows
  it matters, batching to every-N-turns is a follow-up, not this phase.
- **Heat map growth**: bounded by layers × experts (≤ ~50k entries at
  671B scale, ~1 MB); decay pruning keeps dead entries out.
