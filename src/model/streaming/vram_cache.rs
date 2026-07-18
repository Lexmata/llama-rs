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
            let Some(victim_key) = self
                .entries
                .iter()
                .filter(|(k, _)| Some(**k) != protect)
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
            // A drained LRU entry is an eviction too; keep `evictions` in step
            // with `frees` (matching `evict_to_budget`, which bumps both).
            self.stats.evictions += 1;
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

        let h = cache.get_or_upload((0, 0), &experts[0], &mut up).unwrap();
        // The just-uploaded expert must still be live (not freed): the returned
        // handle is usable, even though it temporarily exceeds `budget_bytes`.
        assert!(
            !up.freed.contains(&h),
            "the just-inserted oversized expert must not be self-evicted"
        );
        assert!(up.live.contains(&h), "returned handle must point at live memory");
        assert_eq!(cache.stats().evictions, 0, "nothing else to evict");

        // It is a resident hit on the next access — same handle, no re-upload,
        // not a dangling re-fetch.
        let h_again = cache.get_or_upload((0, 0), &experts[0], &mut up).unwrap();
        assert_eq!(h, h_again, "same live handle on the second access");
        assert_eq!(cache.stats().uploads, 1, "no re-upload of a resident expert");
        assert_eq!(cache.stats().hits, 1);
    }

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
}
