//! Device-agnostic VRAM expert cache bookkeeping (spec §3 "VRAM expert
//! cache"). An LRU tier + heat-pinned sub-tier over a shared byte budget,
//! mirroring the proven CPU `ExpertStore` LRU (`store.rs`). The cache never
//! touches CUDA directly: it calls out to a `DeviceUploader` (the real one is
//! `#[cfg(feature = "cuda")]` in `backend::cuda::vram_uploader`; tests use a
//! Vec-backed `MockUploader`). Generic over the uploader's handle type `H`
//! so this module compiles and unit-tests on a CPU-only box.

use std::collections::{BTreeMap, HashMap, HashSet};

use crate::model::moe::MoeExpert;

/// Bytes an expert's three projections occupy once uploaded.
pub fn expert_device_bytes(expert: &MoeExpert) -> u64 {
    (expert.gate_proj.data().len() + expert.up_proj.data().len() + expert.down_proj.data().len())
        as u64
}

/// Abstracts the device side of an upload/free. The cache decides WHAT to
/// hold; the uploader performs the actual H2D copy (and its inverse).
pub trait DeviceUploader {
    /// Opaque handle identifying an uploaded expert on the device (for the
    /// CUDA impl: the scratch weight names the matmul resolves against).
    type Handle;
    /// Upload one routed expert's three projections to the device. The
    /// expert may come from the streaming store (`CachedExpert::expert`) or
    /// from a resident bank.
    fn upload(&mut self, key: (usize, usize), expert: &MoeExpert) -> Result<Self::Handle, String>;

    /// Bytes `expert` will occupy on the device once uploaded — what the
    /// cache budgets against. Defaults to the projections' host bytes; an
    /// uploader that changes the representation (e.g. dequantizes a dtype it
    /// has no kernel for to f32) must report the real size.
    fn device_bytes(&self, expert: &MoeExpert) -> u64 {
        expert_device_bytes(expert)
    }

    /// Reject an expert this uploader can never upload (wrong dtype, …)
    /// BEFORE the cache treats an upload failure as memory pressure and
    /// evicts its whole LRU tier to retry. Defaults to accepting everything.
    fn validate(&self, _expert: &MoeExpert) -> Result<(), String> {
        Ok(())
    }

    /// Called after the cache freed memory to make room (the degrade
    /// retry): wait until those frees have taken effect, so the retry can
    /// reuse the memory. Defaults to nothing (frees are immediate).
    fn settle(&mut self) {}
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

/// How a [`VramExpertCache`]'s budget is chosen.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BudgetPolicy {
    /// Given by the caller (`--streaming-vram-budget`, a test): kept as is.
    Explicit,
    /// Derived from free device memory by [`derived_expert_budget`] and
    /// re-derived by [`VramExpertCache::rederive_budget`]. The pinned
    /// sub-tier gets `budget / pin_divisor` (`0` = no pinned tier).
    Derived { cap: u64, pin_divisor: u64 },
}

#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
/// Headroom left free for per-token allocations when a budget is derived.
const DERIVED_BUDGET_HEADROOM: u64 = 1 << 30;

/// The default expert-cache budget: three quarters of the device memory
/// the cache may use — what is free plus what the cache itself already
/// holds (`cached`) — after [`DERIVED_BUDGET_HEADROOM`], capped at `cap`.
///
/// Counting the cache's own bytes as available makes this a fixed point: a
/// cache that filled up to the budget re-derives the same budget (with
/// nothing else changing), instead of creeping up toward all of free VRAM
/// as `cached + ¾·free` would.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub fn derived_expert_budget(free: u64, cached: u64, cap: u64) -> u64 {
    cap.min(
        free.saturating_add(cached)
            .saturating_sub(DERIVED_BUDGET_HEADROOM)
            / 4
            * 3,
    )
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
///
/// Only reachable outside this module's own tests via the CUDA backend (see
/// `mod.rs`'s `#[cfg(feature = "cuda")]` re-export), so a non-CUDA, non-test
/// build has no external caller — `allow(dead_code)` below is expected, not
/// a smell.
#[allow(dead_code)]
pub struct VramExpertCache<H> {
    budget_bytes: u64,
    pin_budget_bytes: u64,
    clock: u64,
    entries: HashMap<(usize, usize), VramEntry<H>>,
    /// Recency index over `entries`: `last_used -> key`, ordered oldest
    /// first, so the LRU victim is the first key (O(log n) per eviction
    /// instead of a full scan). Stamps come from `clock`, which every
    /// `lookup`/`get_or_upload` bumps before touching or inserting at most
    /// one entry, so they are unique and this map mirrors `entries` exactly.
    lru: BTreeMap<u64, (usize, usize)>,
    pinned: HashMap<(usize, usize), VramEntry<H>>,
    /// Keys currently designated hot by the heat map (`mark_hot`). A miss on
    /// a designated key goes into `pinned` when it fits under
    /// `pin_budget_bytes`, otherwise into the LRU tier.
    hot: HashSet<(usize, usize)>,
    stats: VramCacheStats,
    policy: BudgetPolicy,
    /// `Some((budget, pin_budget))` while [`Self::release`] holds the cache
    /// at a zero budget: the budgets to go back to on [`Self::restore`].
    released: Option<(u64, u64)>,
}

#[allow(dead_code)]
impl<H: Clone> VramExpertCache<H> {
    pub fn new(budget_bytes: u64, pin_budget_bytes: u64) -> Self {
        Self {
            budget_bytes,
            pin_budget_bytes: pin_budget_bytes.min(budget_bytes),
            clock: 0,
            entries: HashMap::new(),
            lru: BTreeMap::new(),
            pinned: HashMap::new(),
            hot: HashSet::new(),
            stats: VramCacheStats::default(),
            policy: BudgetPolicy::Explicit,
            released: None,
        }
    }

    /// A cache whose budget is derived from `free` device memory (see
    /// [`derived_expert_budget`]) and re-derived on
    /// [`Self::rederive_budget`]. `free == None` (the device could not
    /// report it) starts at 0, which degrades to keeping only the expert in
    /// use.
    pub fn new_derived(free: Option<u64>, cap: u64, pin_divisor: u64) -> Self {
        let budget = free.map_or(0, |f| derived_expert_budget(f, 0, cap));
        let pin = budget.checked_div(pin_divisor).unwrap_or(0);
        let mut cache = Self::new(budget, pin);
        cache.policy = BudgetPolicy::Derived { cap, pin_divisor };
        cache
    }

    /// How the budget is chosen.
    pub fn policy(&self) -> BudgetPolicy {
        self.policy
    }

    /// Re-derive a [`BudgetPolicy::Derived`] budget from the device memory
    /// free right now (`free`), counting what the cache holds as its own.
    /// No-op for an explicit budget, while [`Self::release`]d, or when the
    /// device could not report free memory (`None`). A lower budget takes
    /// effect at the next upload, which evicts down to it.
    pub fn rederive_budget(&mut self, free: Option<u64>) {
        let (BudgetPolicy::Derived { cap, pin_divisor }, None, Some(free)) =
            (self.policy, self.released, free)
        else {
            return;
        };
        let cached = self.stats.resident_bytes + self.stats.pinned_bytes;
        let budget = derived_expert_budget(free, cached, cap);
        let pin = budget.checked_div(pin_divisor).unwrap_or(0);
        self.set_budgets(budget, pin);
    }

    /// Give back the LRU tier and hold the cache at a zero budget — so it
    /// keeps only the expert in use, and does not refill while something
    /// else needs the memory — until [`Self::restore`]. The pinned tier is
    /// kept. Repeated calls keep the budgets from before the first.
    pub fn release<U: DeviceUploader<Handle = H>>(&mut self, uploader: &mut U) {
        self.evict_all_lru(uploader);
        if self.released.is_none() {
            self.released = Some((self.budget_bytes, self.pin_budget_bytes));
        }
        self.budget_bytes = 0;
        self.pin_budget_bytes = 0;
    }

    /// Undo [`Self::release`]: go back to the budgets from before it (the
    /// caller re-derives a derived one afterwards). No-op if not released.
    pub fn restore(&mut self) {
        if let Some((budget, pin)) = self.released.take() {
            self.set_budgets(budget, pin);
        }
    }

    /// Whether [`Self::release`] currently holds the cache at zero.
    pub fn is_released(&self) -> bool {
        self.released.is_some()
    }

    /// Set the budget and make it [`BudgetPolicy::Explicit`] (never
    /// re-derived). While released, it becomes the budget to restore.
    pub fn set_explicit_budget(&mut self, budget_bytes: u64) {
        self.policy = BudgetPolicy::Explicit;
        match self.released.as_mut() {
            Some((budget, pin)) => {
                *budget = budget_bytes;
                *pin = (*pin).min(budget_bytes);
            }
            None => {
                self.set_budget(budget_bytes);
            }
        }
    }

    /// Current byte budget.
    pub fn budget(&self) -> u64 {
        self.budget_bytes
    }

    pub fn stats(&self) -> VramCacheStats {
        self.stats
    }

    /// The device handle for `key` if it is already resident (pinned tier
    /// first, then the LRU tier, which is touched), counting a hit; `None`
    /// on a miss, counting nothing — the caller then fetches the expert's
    /// bytes and calls [`Self::get_or_upload`], which counts the miss.
    ///
    /// This is what lets a VRAM-resident expert skip the RAM store (and,
    /// when the store has evicted it, the disk) entirely. Use the handle
    /// before the next `get_or_upload`, whose eviction may free it.
    pub fn lookup(&mut self, key: (usize, usize)) -> Option<H> {
        self.clock += 1;
        if let Some(e) = self.pinned.get(&key) {
            self.stats.hits += 1;
            return Some(e.handle.clone());
        }
        let e = self.entries.get_mut(&key)?;
        self.lru.remove(&e.last_used);
        e.last_used = self.clock;
        self.lru.insert(self.clock, key);
        self.stats.hits += 1;
        Some(e.handle.clone())
    }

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
        expert: &MoeExpert,
        uploader: &mut U,
    ) -> Result<H, String> {
        self.clock += 1;
        if let Some(e) = self.pinned.get(&key) {
            self.stats.hits += 1;
            return Ok(e.handle.clone());
        }
        if let Some(e) = self.entries.get_mut(&key) {
            self.lru.remove(&e.last_used);
            e.last_used = self.clock;
            self.lru.insert(self.clock, key);
            self.stats.hits += 1;
            return Ok(e.handle.clone());
        }
        self.stats.misses += 1;

        // A deterministic refusal must not look like VRAM pressure: the
        // degrade path below would flush the whole warm LRU tier for an
        // upload that can never succeed.
        uploader.validate(expert)?;
        // Counted from what the upload really allocates, which also covers a
        // resident expert or a zero-copy view (`CachedExpert::bytes` == 0).
        let bytes = uploader.device_bytes(expert);
        let handle = match uploader.upload(key, expert) {
            Ok(h) => h,
            Err(_first) => {
                // Degrade: drop the whole LRU tier (freeing device memory) and
                // retry once. Pinned entries stay put — they are the hot set.
                self.stats.degrade_retries += 1;
                self.evict_all_lru(uploader);
                uploader.settle();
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
                VramEntry {
                    handle: handle.clone(),
                    bytes,
                    last_used: self.clock,
                },
            );
        } else {
            self.stats.resident_bytes += bytes;
            self.lru.insert(self.clock, key);
            self.entries.insert(
                key,
                VramEntry {
                    handle: handle.clone(),
                    bytes,
                    last_used: self.clock,
                },
            );
        }
        self.evict_to_budget(uploader, Some(key));
        Ok(handle)
    }

    /// Evict least-recently-used LRU entries until
    /// `resident_bytes + pinned_bytes <= budget_bytes`. Pinned entries are
    /// never scanned, so they are structurally un-evictable (same guarantee
    /// as `store::CacheState::evict_to_budget`).
    ///
    /// `protect` is the key just inserted by the current `get_or_upload` call:
    /// it is never chosen as a victim, so the fresh upload is always returned
    /// resident. Without this, an expert whose `bytes > budget_bytes` would be
    /// its own sole LRU victim — freed immediately, leaving `get_or_upload` to
    /// return a handle pointing at freed device memory (a dangling handle that
    /// fails the caller's `swiglu_ffn` lookup every token). The consequence is
    /// that a single oversized expert temporarily exceeds `budget_bytes` for
    /// the duration of its own use — which is correct, you must hold it
    /// resident to compute with it. The next call's `evict_to_budget` (with a
    /// different `protect`) can evict it normally once it is no longer the
    /// just-inserted entry.
    fn evict_to_budget<U: DeviceUploader<Handle = H>>(
        &mut self,
        uploader: &mut U,
        protect: Option<(usize, usize)>,
    ) {
        while self.stats.resident_bytes + self.stats.pinned_bytes > self.budget_bytes {
            // The oldest stamp not belonging to `protect`: at most the first
            // two index entries are ever visited.
            let Some((&stamp, &victim_key)) = self.lru.iter().find(|(_, k)| Some(**k) != protect)
            else {
                break;
            };
            self.lru.remove(&stamp);
            if let Some(victim) = self.entries.remove(&victim_key) {
                self.stats.resident_bytes = self.stats.resident_bytes.saturating_sub(victim.bytes);
                self.stats.evictions += 1;
                self.stats.frees += 1;
                uploader.free(&victim.handle);
            }
        }
        self.debug_check_lru();
    }

    /// Debug-build invariant: the recency index and `entries` describe the
    /// same set, each key under its entry's own `last_used` stamp.
    fn debug_check_lru(&self) {
        debug_assert_eq!(
            self.lru.len(),
            self.entries.len(),
            "VRAM cache recency index out of sync with entries"
        );
        debug_assert!(
            self.lru
                .iter()
                .all(|(stamp, key)| self.entries.get(key).is_some_and(|e| e.last_used == *stamp)),
            "VRAM cache recency index disagrees with an entry's last_used"
        );
    }

    /// Drop every LRU entry, freeing their device memory. Pinned tier
    /// untouched. Used by the upload degradation retry, and by an engine
    /// that needs VRAM back for an allocation of its own (e.g. a new
    /// sequence's KV cache) before failing it.
    pub fn evict_all_lru<U: DeviceUploader<Handle = H>>(&mut self, uploader: &mut U) {
        for (_, entry) in self.entries.drain() {
            uploader.free(&entry.handle);
            self.stats.frees += 1;
            // A drained LRU entry is an eviction too; keep `evictions` in step
            // with `frees` (matching `evict_to_budget`, which bumps both).
            self.stats.evictions += 1;
        }
        self.lru.clear();
        self.stats.resident_bytes = 0;
        self.debug_check_lru();
    }

    /// Change the byte budget. Takes effect at the next upload, which evicts
    /// down to it. (Used to exercise eviction on tiny test models.)
    pub fn set_budget(&mut self, budget_bytes: u64) {
        self.budget_bytes = budget_bytes;
        self.pin_budget_bytes = self.pin_budget_bytes.min(budget_bytes);
    }

    /// Change both budgets at once (the pinned sub-tier is clamped to the
    /// total, as in [`Self::new`]). Unlike [`Self::set_budget`], this can
    /// raise the pin budget again, so re-sizing to a smaller budget and
    /// later back up does not leave hot-expert pinning permanently reduced.
    pub fn set_budgets(&mut self, budget_bytes: u64, pin_budget_bytes: u64) {
        self.budget_bytes = budget_bytes;
        self.pin_budget_bytes = pin_budget_bytes.min(budget_bytes);
    }

    /// Current pinned sub-tier budget.
    pub fn pin_budget(&self) -> u64 {
        self.pin_budget_bytes
    }

    /// Designate `keys` as the hot set (spec §3: pinned-hot sub-tier fed by
    /// the ExpertStore heat map). A designated key that later misses is
    /// routed into the never-evicted pinned tier when it fits under
    /// `pin_budget_bytes`. Idempotent; call once per generation boundary with
    /// a fresh `ExpertStore::heat_snapshot()`-derived list.
    ///
    /// Sticky-pin semantics: this call *replaces* `self.hot` wholesale, so it
    /// only changes which keys route to the pinned tier on a FUTURE miss.
    /// It does NOT retroactively demote any key already resident in
    /// `self.pinned` — an entry pinned by an earlier `mark_hot` call stays
    /// pinned (and therefore un-evictable) for the process lifetime even
    /// after it drops out of the hot set here. A key that leaves the hot set
    /// and later misses again (e.g. after an explicit evict) is routed to
    /// the LRU tier, since it is no longer in `self.hot` — but an
    /// already-pinned key is never demoted back to LRU by this function. A
    /// future wave may add explicit demotion for cold pinned entries.
    pub fn mark_hot(&mut self, keys: &[(usize, usize)]) {
        self.hot = keys.iter().copied().collect();
    }
}

/// Device-agnostic seam for "upload one named projection" / "remove a
/// previously-uploaded named projection", so the gate→up→down transactional
/// rollback sequencing in [`upload_projections_transactional`] can be
/// unit-tested on the CPU with a mock. The real CUDA sink
/// (`backend::cuda::vram_uploader::GpuExpertUploader`) can't be driven to
/// fail on one specific projection deterministically, so this trait is the
/// only way to exercise the rollback logic without a GPU.
///
/// Generic over the payload type `P` (the real sink's `P` is `crate::tensor::
/// Tensor`; the CPU mock test uses a payload-free `()`), so this module keeps
/// zero dependency on any backend-specific tensor or handle type.
#[allow(dead_code)]
pub trait ProjectionSink<P: ?Sized> {
    /// Upload `name` with `payload`. `Err` means nothing was left resident
    /// under `name`.
    fn put(&mut self, name: &str, payload: &P) -> Result<(), String>;
    /// Remove a previously-`put` name. `upload_projections_transactional`
    /// only ever calls this for names it knows `put` already succeeded on,
    /// but implementations should still make it a no-op on an unknown name
    /// (mirrors `GpuWeightStore::remove`) so it stays safe to call generally.
    fn remove(&mut self, name: &str);
}

/// Upload `gate`/`up`/`down` (each a `(name, payload)` pair) via `sink`, in
/// that order. On any failure, removes (via `sink.remove`) whatever
/// projections this call already `put` before returning `Err`, so the sink
/// is left exactly as it was before the call — the transactional guarantee
/// `GpuExpertUploader`'s `DeviceUploader::upload` documents (no
/// partially-uploaded expert left resident+untracked, no `total_bytes` drift
/// on retry).
#[allow(dead_code)]
pub fn upload_projections_transactional<S: ProjectionSink<P>, P: ?Sized>(
    sink: &mut S,
    gate: (&str, &P),
    up: (&str, &P),
    down: (&str, &P),
) -> Result<(), String> {
    if let Err(e) = sink.put(gate.0, gate.1) {
        return Err(format!("gate: {e}"));
    }
    if let Err(e) = sink.put(up.0, up.1) {
        sink.remove(gate.0);
        return Err(format!("up: {e}"));
    }
    if let Err(e) = sink.put(down.0, down.1) {
        sink.remove(gate.0);
        sink.remove(up.0);
        return Err(format!("down: {e}"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::streaming::{
        CacheMode, CachedExpert, ExpertStore, StreamingConfig, WeightSource,
    };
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
        fn upload(&mut self, key: (usize, usize), _expert: &MoeExpert) -> Result<u64, String> {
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

    /// Wraps `MockUploader` with an inflated device size and a refusal
    /// switch, to pin how the cache uses `device_bytes` and `validate`.
    #[derive(Default)]
    struct SizedUploader {
        inner: MockUploader,
        scale: u64,
        refuse: bool,
    }

    impl DeviceUploader for SizedUploader {
        type Handle = u64;
        fn upload(&mut self, key: (usize, usize), e: &MoeExpert) -> Result<u64, String> {
            self.inner.upload(key, e)
        }
        fn device_bytes(&self, e: &MoeExpert) -> u64 {
            expert_device_bytes(e) * self.scale
        }
        fn validate(&self, _e: &MoeExpert) -> Result<(), String> {
            if self.refuse {
                Err("never uploadable".into())
            } else {
                Ok(())
            }
        }
        fn free(&mut self, h: &u64) {
            self.inner.free(h)
        }
    }

    /// The budget is charged with the uploader's real device size (an f32
    /// expansion of a dtype without a GPU kernel), not the host bytes.
    #[test]
    fn budget_is_charged_with_the_uploaders_device_bytes() {
        let ex = real_experts(3);
        let host = ex[0].bytes as u64;
        // Room for 2 experts at host size, but only 1 at 4x device size.
        let mut cache: VramExpertCache<u64> = VramExpertCache::new(2 * host, 0);
        let mut up = SizedUploader {
            scale: 4,
            ..Default::default()
        };
        cache.get_or_upload((0, 0), &ex[0].expert, &mut up).unwrap();
        cache.get_or_upload((0, 1), &ex[1].expert, &mut up).unwrap();
        let s = cache.stats();
        assert_eq!(
            s.evictions, 1,
            "the 4x-sized second expert must evict the first"
        );
        assert_eq!(s.resident_bytes, 4 * host);
    }

    const GIB: u64 = 1 << 30;

    /// The derived budget is ¾ of (free + already cached − 1 GiB), capped —
    /// and a cache filled to it re-derives the same figure, so repeated
    /// re-derivation does not creep toward all of free memory.
    #[test]
    fn a_derived_budget_is_a_fixed_point_of_its_own_fill() {
        assert_eq!(derived_expert_budget(9 * GIB, 0, u64::MAX), 6 * GIB);
        assert_eq!(derived_expert_budget(9 * GIB, 0, 4 * GIB), 4 * GIB);
        assert_eq!(derived_expert_budget(GIB / 2, 0, u64::MAX), 0);
        // Fill to the budget (free shrinks by what was cached): unchanged.
        let b = derived_expert_budget(9 * GIB, 0, u64::MAX);
        assert_eq!(derived_expert_budget(9 * GIB - b, b, u64::MAX), b);
    }

    /// `rederive_budget` re-sizes a derived budget (pinned share included)
    /// from the memory free now plus what the cache holds, and leaves an
    /// explicit one, or an unreported free figure, alone.
    #[test]
    fn rederive_budget_follows_free_memory_only_for_a_derived_budget() {
        let ex = real_experts(1);
        let mut up = MockUploader::default();
        let mut c: VramExpertCache<u64> = VramExpertCache::new_derived(Some(5 * GIB), u64::MAX, 4);
        assert_eq!((c.budget(), c.pin_budget()), (3 * GIB, 3 * GIB / 4));
        c.get_or_upload((0, 0), &ex[0].expert, &mut up).unwrap();
        let held = c.stats().resident_bytes;
        // Another allocation took 4 GiB of what was free.
        c.rederive_budget(Some(GIB - held));
        assert_eq!(c.budget(), 0, "¾·(free + held − 1 GiB) = 0");
        c.rederive_budget(Some(9 * GIB - held));
        assert_eq!((c.budget(), c.pin_budget()), (6 * GIB, 6 * GIB / 4));
        c.rederive_budget(None);
        assert_eq!(c.budget(), 6 * GIB, "an unknown free figure keeps it");

        let mut e: VramExpertCache<u64> = VramExpertCache::new(123, 0);
        e.rederive_budget(Some(9 * GIB));
        assert_eq!(e.budget(), 123, "an explicit budget is kept");
        let mut d: VramExpertCache<u64> = VramExpertCache::new_derived(Some(9 * GIB), u64::MAX, 0);
        d.set_explicit_budget(77);
        d.rederive_budget(Some(9 * GIB));
        assert_eq!((d.budget(), d.policy()), (77, BudgetPolicy::Explicit));
        assert_eq!(
            VramExpertCache::<u64>::new_derived(None, u64::MAX, 4).budget(),
            0
        );
    }

    /// `release` frees the LRU tier and holds the budget at zero — it is
    /// not re-derived, so the cache keeps only the expert in use — until
    /// `restore` brings back the budgets from before it.
    #[test]
    fn a_released_cache_stays_empty_until_restored() {
        let ex = real_experts(2);
        let mut up = MockUploader::default();
        let mut c: VramExpertCache<u64> = VramExpertCache::new_derived(Some(9 * GIB), u64::MAX, 4);
        c.get_or_upload((0, 0), &ex[0].expert, &mut up).unwrap();
        c.release(&mut up);
        assert!(c.is_released());
        assert_eq!(
            (c.stats().resident_bytes, c.budget(), c.pin_budget()),
            (0, 0, 0)
        );
        assert!(up.live.is_empty(), "the LRU tier was freed");
        c.rederive_budget(Some(9 * GIB));
        assert_eq!(c.budget(), 0, "a released cache is not re-derived");
        c.release(&mut up);
        // Still usable, holding only the expert just used.
        c.get_or_upload((0, 0), &ex[0].expert, &mut up).unwrap();
        c.get_or_upload((0, 1), &ex[1].expert, &mut up).unwrap();
        assert_eq!(up.live.len(), 1, "only the expert in use is kept");
        c.restore();
        assert!(!c.is_released());
        assert_eq!((c.budget(), c.pin_budget()), (6 * GIB, 6 * GIB / 4));
        c.restore();
        assert_eq!(c.budget(), 6 * GIB, "restoring twice is a no-op");
    }

    /// A deterministic refusal is returned as-is: it is not treated as VRAM
    /// pressure, so the warm LRU tier is not flushed to retry.
    #[test]
    fn a_validation_refusal_does_not_flush_the_cache() {
        let ex = real_experts(2);
        let mut cache: VramExpertCache<u64> = VramExpertCache::new(u64::MAX / 2, 0);
        let mut up = SizedUploader {
            scale: 1,
            ..Default::default()
        };
        cache.get_or_upload((0, 0), &ex[0].expert, &mut up).unwrap();
        up.refuse = true;
        let err = cache
            .get_or_upload((0, 1), &ex[1].expert, &mut up)
            .unwrap_err();
        assert!(err.contains("never uploadable"), "{err}");
        let s = cache.stats();
        assert_eq!(
            (s.degrade_retries, s.evictions, s.frees),
            (0, 0, 0),
            "{s:?}"
        );
        assert!(cache.lookup((0, 0)).is_some(), "the warm entry survived");
    }

    /// `lookup` returns resident handles (touching LRU recency) and counts
    /// only hits; a miss counts nothing until the follow-up `get_or_upload`.
    #[test]
    fn lookup_serves_resident_experts_and_leaves_misses_to_get_or_upload() {
        let ex = real_experts(3);
        let one = ex[0].bytes as u64;
        let mut cache: VramExpertCache<u64> = VramExpertCache::new(2 * one, 0);
        let mut up = MockUploader::default();
        assert_eq!(cache.lookup((0, 0)), None);
        assert_eq!(cache.stats().misses, 0, "lookup never counts a miss");
        let h0 = cache.get_or_upload((0, 0), &ex[0].expert, &mut up).unwrap();
        let _h1 = cache.get_or_upload((0, 1), &ex[1].expert, &mut up).unwrap();
        // Touch 0 through lookup, so 1 is now the LRU victim.
        assert_eq!(cache.lookup((0, 0)), Some(h0));
        cache.get_or_upload((0, 2), &ex[2].expert, &mut up).unwrap();
        assert!(cache.lookup((0, 0)).is_some(), "touched entry survived");
        assert_eq!(cache.lookup((0, 1)), None, "untouched entry was evicted");
        let s = cache.stats();
        assert_eq!((s.hits, s.misses, s.uploads), (2, 3, 3));
    }

    /// Eviction follows true LRU order after interleaved touches (through
    /// both `lookup` and `get_or_upload` hits), and the recency index stays
    /// in step with the entries across touches, evictions and a drain.
    #[test]
    fn eviction_order_is_lru_after_interleaved_touches() {
        let ex = real_experts(6);
        let one = ex[0].bytes as u64;
        let mut cache: VramExpertCache<u64> = VramExpertCache::new(4 * one, 0);
        let mut up = MockUploader::default();
        // Handles 0..4 -> keys (0,0)..(0,3); recency 0 < 1 < 2 < 3.
        for (i, e) in ex.iter().enumerate().take(4) {
            cache.get_or_upload((0, i), &e.expert, &mut up).unwrap();
        }
        // Touch 0 (lookup), 2 (hit), 1 (lookup): recency 3 < 0 < 2 < 1.
        assert!(cache.lookup((0, 0)).is_some());
        cache.get_or_upload((0, 2), &ex[2].expert, &mut up).unwrap();
        assert!(cache.lookup((0, 1)).is_some());
        cache.debug_check_lru();
        // Two fresh misses evict the two least recent: 3 then 0.
        cache.get_or_upload((0, 4), &ex[4].expert, &mut up).unwrap();
        cache.get_or_upload((0, 5), &ex[5].expert, &mut up).unwrap();
        assert_eq!(up.freed, vec![3, 0], "victims in LRU order");
        // Shrinking the budget evicts the rest oldest-first, sparing the
        // just-inserted key: 2, 1, 4, then 5.
        cache.set_budget(0);
        cache.get_or_upload((0, 3), &ex[3].expert, &mut up).unwrap();
        assert_eq!(up.freed, vec![3, 0, 2, 1, 4, 5]);
        assert_eq!(cache.lru.len(), 1);
        cache.debug_check_lru();
        cache.evict_all_lru(&mut up);
        assert!(cache.lru.is_empty() && cache.entries.is_empty());
        assert_eq!(cache.stats().evictions, 7);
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

        let h0 = cache
            .get_or_upload((0, 0), &experts[0].expert, &mut up)
            .unwrap();
        let h0_again = cache
            .get_or_upload((0, 0), &experts[0].expert, &mut up)
            .unwrap();
        assert_eq!(h0, h0_again, "second access is a hit, same handle");
        assert_eq!(up.uploaded, vec![(0, 0)], "uploaded exactly once");
        let s = cache.stats();
        assert_eq!(s.uploads, 1);
        assert_eq!(s.hits, 1);
        assert_eq!(s.misses, 1);
    }

    #[test]
    fn evicts_lru_tail_under_tight_budget() {
        let experts = real_experts(4);
        let per = experts[0].bytes as u64;
        // Budget fits exactly 2 experts.
        let mut cache: VramExpertCache<u64> = VramExpertCache::new(per * 2, 0);
        let mut up = MockUploader::default();

        cache
            .get_or_upload((0, 0), &experts[0].expert, &mut up)
            .unwrap(); // resident: {0}
        cache
            .get_or_upload((0, 1), &experts[1].expert, &mut up)
            .unwrap(); // resident: {0,1}
        cache
            .get_or_upload((0, 0), &experts[0].expert, &mut up)
            .unwrap(); // touch 0 (MRU)
        cache
            .get_or_upload((0, 2), &experts[2].expert, &mut up)
            .unwrap(); // miss -> evict LRU (1)

        let s = cache.stats();
        assert_eq!(s.uploads, 3);
        assert_eq!(s.evictions, 1);
        assert_eq!(s.resident_bytes, per * 2);
        // Expert 1 (least recently used) was the victim; its handle was freed.
        // Handles were issued 0->key(0,0), 1->key(0,1), 2->key(0,2).
        assert_eq!(up.freed, vec![1]);

        // Expert 0 is still resident (a hit, no re-upload); expert 1 is gone
        // (a miss, re-upload).
        cache
            .get_or_upload((0, 0), &experts[0].expert, &mut up)
            .unwrap();
        assert_eq!(cache.stats().hits, 2); // (the touch above) + this
        cache
            .get_or_upload((0, 1), &experts[1].expert, &mut up)
            .unwrap();
        assert_eq!(cache.stats().uploads, 4);
    }

    #[test]
    fn pinned_hot_expert_survives_eviction_pressure() {
        let experts = real_experts(4);
        let per = experts[0].bytes as u64;
        // Total budget = 3 experts; pin budget = 1 expert.
        let mut cache: VramExpertCache<u64> = VramExpertCache::new(per * 3, per);
        let mut up = MockUploader::default();

        cache.mark_hot(&[(0, 0)]); // expert 0 is the hot key
        cache
            .get_or_upload((0, 0), &experts[0].expert, &mut up)
            .unwrap(); // -> pinned tier
        assert_eq!(cache.stats().pinned_bytes, per);

        // Fill and overflow the LRU tier with cold experts 1,2,3.
        cache
            .get_or_upload((0, 1), &experts[1].expert, &mut up)
            .unwrap();
        cache
            .get_or_upload((0, 2), &experts[2].expert, &mut up)
            .unwrap();
        cache
            .get_or_upload((0, 3), &experts[3].expert, &mut up)
            .unwrap(); // evicts an LRU one

        // The pinned hot expert 0 was NEVER freed (handle 0).
        assert!(!up.freed.contains(&0), "pinned expert must not be evicted");
        // Re-touching expert 0 is a pinned hit (no re-upload).
        let before = cache.stats().uploads;
        cache
            .get_or_upload((0, 0), &experts[0].expert, &mut up)
            .unwrap();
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
        cache
            .get_or_upload((0, 0), &experts[0].expert, &mut up)
            .unwrap();
        assert_eq!(cache.stats().pinned_bytes, 0, "did not fit pin budget");
        assert_eq!(cache.stats().resident_bytes, per, "went to LRU instead");
    }

    #[test]
    fn oversized_expert_is_not_self_evicted() {
        // Finding 3: a single expert larger than the whole budget must NOT be
        // its own eviction victim. Pre-fix, `get_or_upload` inserted the entry,
        // `evict_to_budget` picked it as the sole LRU victim, freed it, then
        // returned a handle pointing at freed device memory (dangling).
        let experts = real_experts(1);
        let per = experts[0].bytes as u64;
        assert!(per > 1);
        // Budget is smaller than one expert.
        let mut cache: VramExpertCache<u64> = VramExpertCache::new(per - 1, 0);
        let mut up = MockUploader::default();

        let h = cache
            .get_or_upload((0, 0), &experts[0].expert, &mut up)
            .unwrap();
        // The just-uploaded expert must still be live (not freed): the returned
        // handle is usable, even though it temporarily exceeds `budget_bytes`.
        assert!(
            !up.freed.contains(&h),
            "the just-inserted oversized expert must not be self-evicted"
        );
        assert!(
            up.live.contains(&h),
            "returned handle must point at live memory"
        );
        assert_eq!(cache.stats().evictions, 0, "nothing else to evict");

        // It is a resident hit on the next access — same handle, no re-upload,
        // not a dangling re-fetch.
        let h_again = cache
            .get_or_upload((0, 0), &experts[0].expert, &mut up)
            .unwrap();
        assert_eq!(h, h_again, "same live handle on the second access");
        assert_eq!(
            cache.stats().uploads,
            1,
            "no re-upload of a resident expert"
        );
        assert_eq!(cache.stats().hits, 1);
    }

    #[test]
    fn mark_hot_replace_routes_future_miss_of_dropped_key_to_lru() {
        // Guards the replace-not-union semantics documented on `mark_hot`:
        // a key present in an EARLIER `mark_hot` call but absent from a
        // LATER one must route a fresh miss to the LRU tier, not pinned.
        let experts = real_experts(2);
        let per = experts[0].bytes as u64;
        let mut cache: VramExpertCache<u64> = VramExpertCache::new(per * 4, per * 2);
        let mut up = MockUploader::default();

        // First designation includes both keys as hot.
        cache.mark_hot(&[(0, 0), (0, 1)]);
        // Second designation DROPS (0, 1) from the hot set.
        cache.mark_hot(&[(0, 0)]);

        // A fresh miss on the now-cold key (0, 1) must NOT be pinned.
        cache
            .get_or_upload((0, 1), &experts[1].expert, &mut up)
            .unwrap();
        assert_eq!(
            cache.stats().pinned_bytes,
            0,
            "key dropped from hot set by the later mark_hot must route to LRU on miss"
        );
        assert_eq!(
            cache.stats().resident_bytes,
            per,
            "the now-cold key's upload must land in the evictable LRU tier"
        );

        // The still-hot key (0, 0) is pinned as expected on its own miss.
        cache
            .get_or_upload((0, 0), &experts[0].expert, &mut up)
            .unwrap();
        assert_eq!(
            cache.stats().pinned_bytes,
            per,
            "the key retained across both mark_hot calls still pins on miss"
        );
    }

    #[test]
    fn upload_failure_evicts_all_and_retries() {
        let experts = real_experts(3);
        let per = experts[0].bytes as u64;
        let mut cache: VramExpertCache<u64> = VramExpertCache::new(per * 8, 0);
        let mut up = MockUploader::default();

        cache
            .get_or_upload((0, 0), &experts[0].expert, &mut up)
            .unwrap();
        cache
            .get_or_upload((0, 1), &experts[1].expert, &mut up)
            .unwrap();
        assert_eq!(cache.stats().resident_bytes, per * 2);

        // The next upload fails once; the cache evicts the whole LRU tier and
        // retries, succeeding.
        up.fail_next = true;
        let h = cache
            .get_or_upload((0, 2), &experts[2].expert, &mut up)
            .unwrap();
        assert_eq!(cache.stats().degrade_retries, 1);
        // Prior two entries were freed during evict_all; only the retried
        // expert 2 is resident.
        assert_eq!(cache.stats().resident_bytes, per);
        // handle for retried upload is the 3rd successful upload issued
        // (handles: 0->e0, 1->e1, 2->e2-retry).
        assert_eq!(h, 2);
    }

    /// Mock `ProjectionSink`: tracks which names are currently "live" (put
    /// but not yet removed), and can be told to fail its Nth `put` call
    /// (1-indexed: 1 = gate, 2 = up, 3 = down, 0/other = never fails).
    #[derive(Default)]
    struct MockSink {
        live: HashSet<String>,
        put_calls: usize,
        fail_on_call: usize,
    }

    impl ProjectionSink<()> for MockSink {
        fn put(&mut self, name: &str, _payload: &()) -> Result<(), String> {
            self.put_calls += 1;
            if self.put_calls == self.fail_on_call {
                return Err(format!("injected failure on put #{}", self.put_calls));
            }
            self.live.insert(name.to_string());
            Ok(())
        }
        fn remove(&mut self, name: &str) {
            self.live.remove(name);
        }
    }

    #[test]
    fn transactional_upload_full_success_leaves_all_three_live() {
        let mut sink = MockSink::default();
        upload_projections_transactional(&mut sink, ("gate", &()), ("up", &()), ("down", &()))
            .unwrap();
        assert_eq!(
            sink.live,
            HashSet::from(["gate".to_string(), "up".to_string(), "down".to_string()]),
            "happy path: all three projections left resident"
        );
    }

    #[test]
    fn transactional_upload_gate_failure_leaves_nothing_live() {
        let mut sink = MockSink {
            fail_on_call: 1, // fail the gate put
            ..Default::default()
        };
        let err =
            upload_projections_transactional(&mut sink, ("gate", &()), ("up", &()), ("down", &()))
                .unwrap_err();
        assert!(
            err.contains("gate"),
            "error should identify the failing stage: {err}"
        );
        assert!(
            sink.live.is_empty(),
            "a gate-only failure must leave nothing live (nothing ever succeeded): {:?}",
            sink.live
        );
    }

    #[test]
    fn transactional_upload_up_failure_rolls_back_gate() {
        let mut sink = MockSink {
            fail_on_call: 2, // gate succeeds, up fails
            ..Default::default()
        };
        let err =
            upload_projections_transactional(&mut sink, ("gate", &()), ("up", &()), ("down", &()))
                .unwrap_err();
        assert!(
            err.contains("up"),
            "error should identify the failing stage: {err}"
        );
        assert!(
            !sink.live.contains("gate"),
            "an up-projection failure must roll back the already-uploaded gate: {:?}",
            sink.live
        );
        assert!(
            !sink.live.contains("up"),
            "the failed up-projection itself must not be left live: {:?}",
            sink.live
        );
        assert!(
            sink.live.is_empty(),
            "store must be left exactly as before the call"
        );
    }

    #[test]
    fn transactional_upload_down_failure_rolls_back_gate_and_up() {
        let mut sink = MockSink {
            fail_on_call: 3, // gate + up succeed, down fails
            ..Default::default()
        };
        let err =
            upload_projections_transactional(&mut sink, ("gate", &()), ("up", &()), ("down", &()))
                .unwrap_err();
        assert!(
            err.contains("down"),
            "error should identify the failing stage: {err}"
        );
        assert!(
            sink.live.is_empty(),
            "a down-projection failure must roll back both gate and up, \
             leaving the store exactly as before the call: {:?}",
            sink.live
        );
    }
}
