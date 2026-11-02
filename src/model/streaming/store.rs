//! ExpertStore: budget-accounted expert cache over a retained mmap (spec §1).

use std::collections::{HashMap, HashSet};
use std::panic::AssertUnwindSafe;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use rayon::prelude::*;

use crate::gguf::GgufFile;
use crate::model::moe::MoeExpert;
use crate::tensor::{DType, Tensor, TensorStorage};

use super::config::{CacheMode, PrefetchMode, RequantMode, StreamingConfig};
use super::prefetch::SubmitOutcome;
use super::spec::{ExpertSpec, TensorSpec};
use super::usage::UsageFile;
use super::{LoaderPool, PrefetchRequest, Priority};

/// Decay factor for expert routing heat over time (phase 3: learning cache).
pub(crate) const HEAT_DECAY: f32 = 0.9;

/// Live-repin hysteresis (spec §2): a non-pinned expert only displaces the
/// coldest pinned expert once its heat exceeds the pinned expert's heat by
/// this factor. Prevents thrashing swaps between two experts with nearly
/// equal heat.
pub(crate) const REPIN_HYSTERESIS: f32 = 1.25;

/// Set once the first tensor is skipped by `--streaming-requant` (dtype not
/// BF16/F16, or numel not 32-aligned) so the fallback warning prints at most
/// once per process rather than once per skipped tensor.
static REQUANT_FALLBACK_WARNED: AtomicBool = AtomicBool::new(false);

/// B2: fetch an `ExpertSpec`'s three projections ordered by `(shard,
/// offset)` rather than the fixed gate/up/down call order, then hand back
/// `(gate, up, down)` regardless of fetch order. Behavior-identical to
/// calling `fetch` in gate/up/down order — this only changes which
/// projection is read from disk first, which helps readahead on
/// checkpoints whose on-disk projection order has been reshuffled (e.g. a
/// resharded SafeTensors file where "up" happens to precede "gate" on
/// disk).
fn fetch_ordered<T>(
    spec: &ExpertSpec,
    mut fetch: impl FnMut(&TensorSpec) -> Result<T, String>,
) -> Result<(T, T, T), String> {
    let ts_at = |i: usize| -> &TensorSpec {
        match i {
            0 => &spec.gate,
            1 => &spec.up,
            _ => &spec.down,
        }
    };
    let mut order = [0usize, 1, 2];
    order.sort_by_key(|&i| {
        let ts = ts_at(i);
        (ts.shard, ts.offset)
    });

    let mut results: [Option<T>; 3] = [None, None, None];
    for i in order {
        results[i] = Some(fetch(ts_at(i))?);
    }
    let [a, b, c] = results;
    Ok((
        a.expect("every index visited exactly once"),
        b.expect("every index visited exactly once"),
        c.expect("every index visited exactly once"),
    ))
}

/// Hand position `i`'s expert to the caller per `ready` (see `Ready`).
fn deliver<'scope>(
    ready: &mut Ready<'scope>,
    serial_err: &mut Option<String>,
    cs: &rayon::Scope<'scope>,
    i: usize,
    entry: &Arc<CachedExpert>,
) {
    match ready {
        Ready::Nothing => {}
        Ready::Parallel(f) => {
            let f: OnReady<'scope> = *f;
            let entry = Arc::clone(entry);
            cs.spawn(move |_| f(i, &entry));
        }
        Ready::Serial(f) => {
            if serial_err.is_none() {
                // A panic is caught HERE, not at the fetch's outer boundary:
                // this runs inline in the receive loop, and unwinding out of
                // it would skip the bookkeeping for reads already landed
                // (leaving their in-flight markers behind forever). It is
                // reported like an `Err`, after the fetch completes.
                match catch_fetch_panic(|| f(i, entry)) {
                    Ok(Ok(())) => {}
                    Ok(Err(e)) | Err(e) => *serial_err = Some(e),
                }
            }
        }
    }
}

/// Hand every position of an already-complete fetch to the caller (no I/O
/// left to overlap).
fn deliver_all(out: &[Arc<CachedExpert>], ready: Ready<'_>) -> Result<(), String> {
    match ready {
        Ready::Nothing => Ok(()),
        Ready::Parallel(f) => {
            catch_fetch_panic(|| out.par_iter().enumerate().for_each(|(i, x)| f(i, x)))
        }
        // A panic is reported as an `Err` here too, as on the miss path
        // (`deliver`), so the contract does not depend on cache residency.
        Ready::Serial(f) => {
            catch_fetch_panic(|| out.iter().enumerate().try_for_each(|(i, x)| f(i, x)))
                .and_then(|r| r)
        }
    }
}

/// Run `f`, mapping a panic (from a fetch or a caller's `on_ready`) to an
/// `Err` naming its payload, so a panicking fetch degrades to an error
/// return instead of unwinding through the store.
fn catch_fetch_panic<T>(f: impl FnOnce() -> T) -> Result<T, String> {
    std::panic::catch_unwind(AssertUnwindSafe(f)).map_err(|e| {
        if let Some(s) = e.downcast_ref::<&str>() {
            format!("expert fetch panicked: {s}")
        } else if let Some(s) = e.downcast_ref::<String>() {
            format!("expert fetch panicked: {s}")
        } else {
            "expert fetch panicked".to_string()
        }
    })
}

/// The store's dedicated expert-read pool (see `ExpertStoreInner::io_pool`).
/// `None` if the OS refused even a one-thread pool; reads then run without a
/// dedicated pool (see [`select_io_pool`]).
fn build_io_pool(threads: usize, name: &'static str) -> Option<rayon::ThreadPool> {
    select_io_pool(threads, name, |n| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .thread_name(move |i| format!("{name}-{i}"))
            .build()
    })
}

/// Build a `threads`-worker pool with `build`, degrading instead of
/// panicking when the OS refuses the threads: warn and retry with a single
/// worker, and if that fails too, return `None` so the store's reads run
/// without a dedicated pool: whole, on the calling thread, with no rayon
/// work at all (slower — one positional read per projection, competing
/// with compute — but still correct, from any thread).
fn select_io_pool<P, E: std::fmt::Display>(
    threads: usize,
    name: &str,
    mut build: impl FnMut(usize) -> Result<P, E>,
) -> Option<P> {
    let err = match build(threads) {
        Ok(pool) => return Some(pool),
        Err(e) => e,
    };
    // Only a multi-thread request has a smaller pool left to try.
    let err = if threads > 1 {
        tracing::warn!(
            "streaming: could not spawn {threads} {name} I/O threads ({err}); \
             retrying with 1"
        );
        match build(1) {
            Ok(pool) => return Some(pool),
            Err(e) => e,
        }
    } else {
        err
    };
    tracing::warn!(
        "streaming: could not spawn a {name} I/O thread ({err}); \
         expert reads will run without a dedicated I/O pool"
    );
    None
}

/// Bookkeeping for a pin's read (see `ExpertStoreInner::read_for_pin`),
/// under the re-acquired cache lock, once the pin has decided whether it is
/// `installing` the expert (the caller installs it right after, under the
/// same lock).
///
/// An own read charges its `bytes_read` (it did the disk I/O, whether or not
/// the pin is then installed) and hands `entry` to every fetch waiting on
/// it. If the pin installs, the key simply leaves the in-flight map: a
/// waiter only re-examines the cache after the lock is released, by which
/// point the pin is in place. If the pin DECLINES (no room, already pinned,
/// heat changed) while a demand fetch is waiting, the expert is not resident
/// anywhere until that waiter re-locks and inserts it, so a `Landed` marker
/// is left — exactly as a demand owner's read leaves one — and the inserting
/// waiter retires it; a demand fetch classifying in that window takes the
/// marker's copy instead of reading the expert again. (With only pin
/// waiters, which may decline too, no marker is left: nobody would be sure
/// to retire it.)
///
/// A copy taken from someone else's read charges nothing — its owner does.
/// If it was a `Landed` copy and the pin installs it, the marker is retired
/// here (the key is now pinned, so it no longer needs one); a declining pin
/// leaves the marker to its owner or inserting waiter.
fn settle_pin_read(
    cache: &mut CacheState,
    claims: &mut InflightClaims<'_>,
    key: (usize, usize),
    entry: &Arc<CachedExpert>,
    own_read: bool,
    disk_bytes: u64,
    installing: bool,
) {
    if own_read {
        cache.stats.bytes_read += disk_bytes;
        let keep_landed = !installing
            && matches!(cache.inflight.get(&key),
                Some(Inflight::Reading(waiters)) if waiters.iter().any(|w| w.inserts));
        claims.resolve_locked_with(cache, key, &Ok(Arc::clone(entry)), keep_landed);
    } else if installing {
        retire_landed(cache, key, entry);
    }
}

/// The bytes `spec`'s expert will occupy once materialized (before any
/// requant, so an upper bound under `--streaming-requant`): what the pinned
/// tier is charged, as opposed to the on-disk length `bytes_read` counts.
fn spec_resident_bytes(spec: &ExpertSpec) -> u64 {
    spec.gate
        .resident_bytes()
        .saturating_add(spec.up.resident_bytes())
        .saturating_add(spec.down.resident_bytes()) as u64
}

/// Remove `key`'s `Landed` marker if it holds `entry` (a marker for another
/// copy, or a newer `Reading` claim, belongs to someone else). Called by
/// whoever makes `entry` resident, after which the marker is not needed.
fn retire_landed(cache: &mut CacheState, key: (usize, usize), entry: &Arc<CachedExpert>) {
    if matches!(cache.inflight.get(&key),
        Some(Inflight::Landed(e)) if Arc::ptr_eq(e, entry))
    {
        cache.inflight.remove(&key);
    }
}

/// Run `op` in an in-place scope of `pool`, handing it that scope to spawn
/// reads into. When the store has no dedicated I/O pool (see
/// [`select_io_pool`]) `op` gets `None` and must run its reads inline on
/// the calling thread, without rayon (see `materialize_owned_on`, which
/// then does not split a read into parallel pieces): spawning them onto the
/// GLOBAL rayon pool instead
/// could hang a `get_many*` called from a global worker, which then blocks
/// in a plain channel receive (no work stealing) while the reads it is
/// waiting for sit queued behind it — forever on a one-thread pool, or
/// whenever every worker is inside such a fetch.
fn io_scope<'scope, R>(
    pool: Option<&rayon::ThreadPool>,
    op: impl FnOnce(Option<&rayon::Scope<'scope>>) -> R,
) -> R {
    match pool {
        Some(pool) => pool.in_place_scope(|io| op(Some(io))),
        None => op(None),
    }
}

/// Requantize a BF16 or F16 byte buffer to Q8_0 block bytes. Returns `None`
/// if `raw`'s length isn't a whole number of Q8_0 blocks (32 elements * 2
/// bytes/element = 64 bytes) — the caller falls through to the raw-copy
/// fallback (with the existing once-warning) rather than the fetch
/// panicking or silently truncating a partial trailing block. In practice
/// `maybe_requant`'s own `numel % 32 == 0` gate (run before this is called)
/// already guarantees a well-formed `raw` satisfies this, so this check is
/// the byte-length restatement of that same invariant.
///
/// B1: widens and quantizes each 32-element block in one pass over a stack
/// buffer, rather than widening the entire tensor to a transient
/// `Vec<f32>` (numel * 4 bytes) and re-walking it — at V3-scale MoE tensor
/// sizes the old two-pass approach's peak transient allocation was ~470MB
/// larger than this fused version's.
fn requant_bf16_to_q8_0(raw: &[u8], is_f16: bool) -> Option<Vec<u8>> {
    use crate::tensor::quant::{BlockQ8_0, quantize_q8_0};

    const BLOCK_ELEMS: usize = 32;
    const BLOCK_BYTES: usize = BLOCK_ELEMS * 2; // BF16/F16 are 2 bytes/element

    if raw.is_empty() || !raw.len().is_multiple_of(BLOCK_BYTES) {
        return None;
    }

    let mut out = Vec::with_capacity((raw.len() / BLOCK_BYTES) * std::mem::size_of::<BlockQ8_0>());
    let mut block = [0f32; BLOCK_ELEMS];
    for chunk in raw.as_chunks::<BLOCK_BYTES>().0 {
        for (dst, c) in block.iter_mut().zip(chunk.as_chunks::<2>().0) {
            let bits = u16::from_le_bytes(*c);
            *dst = if is_f16 {
                half::f16::from_bits(bits).to_f32()
            } else {
                f32::from_bits((bits as u32) << 16)
            };
        }
        let q = quantize_q8_0(&block);
        out.extend_from_slice(bytemuck::bytes_of(&q));
    }
    Some(out)
}

/// Retained, mmap-backed weight file. Lives in an Arc for the model's
/// lifetime — the single lifetime change streaming makes (spec §1).
#[derive(Debug)]
pub enum WeightSource {
    Gguf(Arc<GgufFile>),
    SafeTensors(Arc<crate::safetensors::ShardedSafeTensors>),
}

impl WeightSource {
    pub fn bytes(&self, spec: &TensorSpec) -> Result<&[u8], String> {
        let slice = match self {
            Self::Gguf(f) => f.tensor_slice(spec.shard, spec.offset, spec.len),
            Self::SafeTensors(f) => f.tensor_slice(spec.shard, spec.offset, spec.len),
        };
        slice.ok_or_else(|| format!("tensor bytes out of range for {}", spec.name))
    }

    /// Bounds-checked slice by raw `(shard, offset, len)`, for a byte range
    /// that is not itself a `TensorSpec` — currently only an NVFP4
    /// weight's `_scale` companion, which is addressed by
    /// [`crate::model::streaming::Nvfp4Spec`] rather than by a spec of its
    /// own (it is not a tensor the model ever holds).
    ///
    /// `what` names the range for the error message; a bare offset would
    /// be unattributable in a fetch failure.
    pub fn raw_bytes(
        &self,
        shard: usize,
        offset: u64,
        len: usize,
        what: &str,
    ) -> Result<&[u8], String> {
        let slice = match self {
            Self::Gguf(f) => f.tensor_slice(shard, offset, len),
            Self::SafeTensors(f) => f.tensor_slice(shard, offset, len),
        };
        slice.ok_or_else(|| format!("bytes out of range for {what}"))
    }

    /// The tensor's bytes as an owned buffer, read positionally from the
    /// file rather than copied out of the mmap.
    ///
    /// This is the expert-streaming hot path. Page-fault-driven copies ran at
    /// 400-750 MB/s per node against drives measured at 6.7 GB/s; positional
    /// reads (split into parallel pieces, see `read_owned_split`) let the
    /// device serve the range as large requests. Only where the platform has
    /// no positional read is the mmap copied instead; an I/O error is
    /// returned as an error naming the tensor (see `owned_from_read`).
    pub fn read_owned(&self, spec: &TensorSpec) -> Result<Vec<u8>, String> {
        self.read_owned_split(spec, crate::io::PARALLEL_READ_PIECE)
    }

    /// [`Self::read_owned`] with an explicit split: the range is read as
    /// parallel `piece`-byte positional reads on the CURRENT rayon pool
    /// (`usize::MAX` = one read on the calling thread).
    pub fn read_owned_split(&self, spec: &TensorSpec, piece: usize) -> Result<Vec<u8>, String> {
        // Bounds first, through the mmap view, BEFORE allocating: a corrupt
        // spec length must come back as the named error `bytes` produces,
        // not as an aborting multi-exabyte allocation.
        let view = self.bytes(spec)?;
        // Read into uninitialized capacity: zero-filling a multi-MB buffer
        // that the read immediately overwrites was most of the CPU cost of
        // a page-cache-warm expert fetch.
        let read = match self {
            Self::Gguf(f) => f.read_tensor_vec(spec.shard, spec.offset, view.len(), piece),
            Self::SafeTensors(f) => f.read_tensor_vec(spec.shard, spec.offset, view.len(), piece),
        };
        owned_from_read(&spec.name, view, read)
    }
}

/// Decide what `read_owned` returns from a positional read's outcome.
///
/// `None` means the platform has no positional read; the mmap view is the
/// only path and is copied. `Some(Err)` is the kernel refusing to deliver
/// bytes it was asked for -- EIO, a truncated or replaced file -- and is an
/// error naming the tensor. Falling back to the mmap there would fault the
/// same bytes and take the process down with SIGBUS instead of returning
/// the error already in hand.
fn owned_from_read(
    name: &str,
    view: &[u8],
    read: Option<std::io::Result<Vec<u8>>>,
) -> Result<Vec<u8>, String> {
    match read {
        Some(Ok(buf)) => Ok(buf),
        None => Ok(view.to_vec()),
        Some(Err(e)) => Err(format!("positional read of {name} failed: {e}")),
    }
}

/// One routed expert, materialized and ready for `MoeExpert::forward`.
#[derive(Debug)]
pub struct CachedExpert {
    pub expert: MoeExpert,
    /// Accounted byte size (0 in ViewOnly mode — views own nothing).
    pub bytes: usize,
    /// Keeps the mmap alive while View-backed tensors reference it.
    _source: Arc<WeightSource>,
}

/// Snapshot of streaming cache counters (spec §1: stats are first-class —
/// the acceptance perf report reads these).
///
/// ViewOnly mode note: every ViewOnly access materializes a zero-copy view
/// directly from the mmap — there is no cache to hit, so ViewOnly counts
/// every access as a `miss` (and its bytes into `bytes_read`); `hits` stays
/// 0 for the lifetime of a ViewOnly store.
///
/// Pinned tier note: `pin_experts` materializes through the same owned
/// path as an LRU miss (requant applies) and its real disk I/O is counted
/// in `bytes_read`, but it is deliberately NOT counted in `misses` — a pin
/// is a caller-directed prefetch, not a demand-driven cache miss, so
/// `hits + misses` stays exactly equal to the number of `get_many`-driven
/// expert accesses (see `get_many_parallel_stress_holds_invariants`).
#[derive(Debug, Clone, Copy, Default)]
#[non_exhaustive]
pub struct StoreStats {
    pub hits: u64,
    pub misses: u64,
    /// On-disk bytes actually read (the spec's packed lengths, not the
    /// possibly requantized resident size), charged once to whoever did the
    /// read — a demand fetch, a pin or the prefetch pool — including a
    /// redundant read that lost the race to a copy made resident meanwhile
    /// and was discarded. A copy taken from another reader's read, or
    /// already resident, charges nothing.
    pub bytes_read: u64,
    pub evictions: u64,
    pub resident_bytes: u64,
    /// Bytes currently held in the never-evicted pinned tier
    /// (`CacheState.pinned`). Tracked separately from `resident_bytes`,
    /// which only accounts the evictable LRU `entries` map.
    pub pinned_bytes: u64,
    /// Subset of `hits` served from the pinned tier rather than the LRU
    /// `entries` map. A pinned hit still bumps `hits` and heat, but never
    /// touches LRU recency (there is no LRU entry to touch).
    pub pin_hits: u64,
    /// Number of live-repin installs performed by `on_generation_end`: either
    /// growing the pinned tier (pin a hot unpinned expert directly, when
    /// there's room under the pin-budget cap — finding 7) or swapping
    /// (unpin coldest-pinned, pin hottest-unpinned, once the tier is full).
    /// See `REPIN_HYSTERESIS`.
    pub repin_swaps: u64,
    /// Experts materialized by the background prefetch pool
    /// (`fetch_and_insert_speculative`). Like a pin, a speculative load does
    /// real disk I/O (counted in `bytes_read`) but is NOT a demand `miss` —
    /// it was never requested by `get_many`. `hits + misses` therefore stays
    /// exactly the count of `get_many`-driven expert accesses. A speculative
    /// read that loses the race to a copy made resident meanwhile is not a
    /// `prefetch_loads` (nothing was installed), though its disk I/O is
    /// still charged to `bytes_read`.
    pub prefetch_loads: u64,
    /// Subset of `hits`: a demand `get_many` that found a key the prefetch
    /// pool had already inserted (and not yet evicted). A prefetch hit still
    /// bumps the normal `hits` counter — this is the accounting overlay that
    /// says "that hit was seeded by prefetch", so it never changes
    /// `hits + misses`.
    pub prefetch_hits: u64,
    /// Speculative background loads (`fetch_and_insert_speculative`) whose
    /// `materialize_owned` FAILED. A speculative fetch is advisory — a bad
    /// expert that gets re-predicted every forward would otherwise spam the
    /// log unboundedly — so the failure is recorded here as a silent counter
    /// rather than an `eprintln!`. The DEMAND path's real errors stay the
    /// loud/surfaced path. Never counted in `misses` (nothing was demanded).
    pub prefetch_failures: u64,
    /// Prefetch jobs actually handed to the background pool by
    /// `ExpertStore::prefetch` (the seam both the Lookahead and Deferred
    /// callers in the forward loop go through). Bumped once per key that is
    /// neither resident (LRU or pinned) nor already in flight (in
    /// `CacheState::inflight`, whether still `Reading` or `Landed` awaiting
    /// insertion), and that the pool actually queues as a NEW job —
    /// `LoaderPool::submit` drops a duplicate of a job already queued or
    /// running (e.g. the same lookahead guess for a layer made on two
    /// consecutive tokens before a worker picked up the first), and that
    /// submission is not counted either; nor is a `Demand` resubmission
    /// that only upgrades a still-queued `Speculative` job of the same key
    /// (one job, counted once when first queued).
    ///
    /// The keys are filtered under the cache lock, then submitted with no
    /// lock held, so a key that turned resident in between is still counted
    /// (its job then skips it). The count is taken on the calling thread
    /// right after the hand-off, under a second short lock — so a
    /// concurrent `stats()` snapshot can briefly show a job already landed
    /// (`prefetch_loads`) or dropped (`prefetch_dropped`) before it shows
    /// here; compare them with `saturating_sub`.
    ///
    /// This is deliberately distinct from `prefetch_loads`: `prefetch_
    /// submitted` increments on the calling thread, before `prefetch`
    /// returns; `prefetch_loads` increments later, on a background pool
    /// thread, once `fetch_and_insert_speculative` actually finishes
    /// materializing that job. Submission is therefore deterministic once
    /// `prefetch` has returned; completion is scheduler-dependent (pool
    /// thread scheduling, disk I/O latency, epoch cancellation racing the
    /// job before it runs) and can legitimately still read 0 right after a
    /// submission that did happen. A test that wants to assert "prefetch
    /// engaged" should assert on this counter, not on `prefetch_loads`.
    pub prefetch_submitted: u64,
    /// Queued (not yet started) lookahead guesses dropped because the
    /// forward pass had moved past their layer (a demand fetch for a later
    /// layer started first; every `get_many*` entry point does this, see
    /// `ExpertStore::drop_queued_speculative`). An exact count of removals
    /// from the pool's queue — a duplicate `LoaderPool::submit` dedups was
    /// never queued, so it is never counted here.
    ///
    /// `prefetch_submitted.saturating_sub(prefetch_dropped)` is therefore an
    /// upper bound on the reads the pool attempted once `prefetch` calls
    /// have returned: requests the pool itself drops as stale after an epoch
    /// bump are not subtracted (pool-deduped submissions are in neither
    /// counter). A concurrent snapshot can briefly show a drop before its
    /// submission (see `prefetch_submitted`), hence `saturating_sub`.
    ///
    /// When several sequences share one store, a drop is triggered by any
    /// sequence's demand fetch and can remove guesses another sequence made
    /// for a layer it has not reached yet (see
    /// `ExpertStore::drop_queued_speculative`), so this also counts
    /// guesses cancelled across sequences.
    pub prefetch_dropped: u64,
    /// Subset of `hits`: demand accesses served by waiting on a read another
    /// fetch (the prefetch pool, a concurrent demand fetch, or a pin —
    /// `pin_experts` or live repin) already had in flight, instead of reading
    /// the bytes again. One per requested position, duplicates included. The
    /// read's owner accounts it, whichever of the two re-locks first: a
    /// demand owner counts the miss, the prefetch pool a `prefetch_loads`,
    /// and a pin neither (it charges only `bytes_read`; a pin is never a
    /// demand access). Such an access never promotes the expert into the
    /// protected cache segment — it is one disk read, not a repeat use.
    pub inflight_waits: u64,
}

/// A resident cache entry plus its recency stamp. The stamp is a plain
/// `u64` from `CacheState::clock`; the entry's segment keeps an append-only
/// recency queue of `(stamp, key)` (`CacheState::probation` /
/// `protected_order`), so `touch` and picking an eviction victim are both
/// O(1) amortized (an earlier linear victim scan ran under the cache lock on
/// every eviction).
///
/// Segmented LRU: an entry starts PROBATIONARY and becomes `protected` on
/// its second demand access. Eviction takes the least-recently-used
/// probationary entry first, so experts touched once (a routing one-off, a
/// mispredicted prefetch) cannot push out the ones routing keeps coming back
/// to. See `evict_to_budget`.
#[derive(Debug, Clone)]
struct CacheEntry {
    expert: Arc<CachedExpert>,
    last_used: u64,
    protected: bool,
}

impl CacheEntry {
    fn new(expert: Arc<CachedExpert>, stamp: u64) -> Self {
        Self {
            expert,
            last_used: stamp,
            protected: false,
        }
    }
}

/// Share of the evictable LRU budget (`budget - pinned_bytes`) the protected
/// segment may hold; beyond it the protected LRU entry is demoted back to
/// probation. 0.8 kept hit rates highest on skewed routing traces while still
/// letting a drifting hot set turn over (at 0.9 the probationary segment got
/// too small and a drifting trace collapsed below plain LRU).
const PROTECTED_FRACTION: f64 = 0.8;

/// Mutable LRU cache state, all mutated under a single `Mutex` (spec §1:
/// fetches happen outside the lock, only bookkeeping happens inside it).
///
/// Lock poisoning: every lock site in this file recovers via
/// `.unwrap_or_else(|p| p.into_inner())` instead of unwrapping the
/// `PoisonError`. A single panicking holder (e.g. a fetch panic that
/// escapes before the rayon `catch_unwind` boundary) must not permanently
/// wedge every subsequent `get_many`/`stats` call — degraded-but-usable
/// beats poisoned-forever for a cache.
#[derive(Debug, Default)]
struct CacheState {
    entries: HashMap<(usize, usize), CacheEntry>,
    /// Monotonically increasing recency counter; each touch stamps the
    /// entry with the post-increment value, so higher = more recent.
    clock: u64,
    /// Evicted-but-still-referenced entries awaiting reclaim: their bytes
    /// stay counted in `resident_bytes` until the last external Arc drops.
    evicted_pending: Vec<Arc<CachedExpert>>,
    stats: StoreStats,
    /// Per-expert routing heat: (layer_idx, expert_id) -> accumulated heat.
    /// Bumped +1.0 on every routed access (hits, misses, ViewOnly fetches).
    heats: HashMap<(usize, usize), f32>,
    /// Never-evicted pinned tier: a separate map from `entries` so
    /// `evict_to_budget` (which only scans `entries`) structurally can
    /// never touch a pinned expert. A key present here is never also
    /// present in `entries` — `ExpertStore::pin_experts` removes any
    /// existing LRU entry for a key when installing its pin (see that
    /// method's doc comment for the accounting-transfer rule).
    pinned: HashMap<(usize, usize), Arc<CachedExpert>>,
    /// Keys currently resident in `entries` that were installed by the
    /// background prefetch pool and not yet served by a demand `get_many`.
    /// `fetch_and_insert_speculative` adds a key on a fresh speculative
    /// insert; the demand hit-paths in `get_many_lru` remove it (and bump
    /// `prefetch_hits`) the first time they serve it. A key is dropped from
    /// this set silently when its entry is evicted (the set is advisory — a
    /// stale key that no longer maps to a live entry just never gets a hit
    /// counted, which is harmless; it's re-added if prefetched again).
    prefetched: HashSet<(usize, usize)>,
    /// Keys whose bytes are being read right now, by a demand `get_many`, a
    /// background prefetch or a pin (`pin_experts`, live repin), or that
    /// have been read but not yet inserted (see [`Inflight`]). A demand miss
    /// or a pin on such a key waits for (or takes) that read instead of
    /// issuing a second read of the same bytes, and a prefetch skips it. The
    /// owner of a read always publishes its outcome (see [`InflightClaims`]);
    /// a `Landed` marker is removed by whoever makes that copy resident (see
    /// [`retire_landed`]).
    inflight: HashMap<(usize, usize), Inflight>,
    /// Bytes of `entries` currently in the protected segment (a subset of
    /// `stats.resident_bytes`'s live entries).
    protected_bytes: u64,
    /// Recency queue of the probationary segment, oldest first:
    /// `(last_used stamp, key)`. Append-only with lazy deletion — an item is
    /// live only while it matches its entry's current stamp and segment (see
    /// `CacheState::push_recency`).
    probation: std::collections::VecDeque<(u64, (usize, usize))>,
    /// Recency queue of the protected segment, as `probation`.
    protected_order: std::collections::VecDeque<(u64, (usize, usize))>,
}

/// `ExpertStore::get_many_with`'s per-position callback.
type OnReady<'a> = &'a (dyn Fn(usize, &CachedExpert) + Sync);

/// `ExpertStore::get_many_each`'s per-position callback.
type OnReadySerial<'a> = &'a mut dyn FnMut(usize, &Arc<CachedExpert>) -> Result<(), String>;

/// What a fetch does with each requested position as its expert becomes
/// available (see `get_many_with` / `get_many_each`).
enum Ready<'a> {
    /// Nothing: plain `get_many`.
    Nothing,
    /// Fan out to the caller's current rayon pool (the global pool when
    /// called off-pool), concurrently with remaining reads.
    Parallel(OnReady<'a>),
    /// Run on the CALLING thread, in arrival order (hits first). The first
    /// error stops further calls; the fetch still completes its bookkeeping
    /// and then returns that error.
    Serial(OnReadySerial<'a>),
}

/// One expert read landing: `(key, outcome, awaited)`. `awaited` is true
/// when the read was owned by someone else (another demand fetch, the
/// prefetch pool or a pin) and this fetch only subscribed to it.
type Landed = ((usize, usize), Result<Arc<CachedExpert>, String>, bool);

/// One recency-queue item: `(last_used stamp, key)`.
type RecencyItem = (u64, (usize, usize));

/// A background loader pool's job: `(layer, expert)` to fetch speculatively.
type PrefetchJob = Box<dyn Fn(usize, usize) + Send + Sync + 'static>;

/// One fetch subscribed to another's in-flight read (see [`Inflight`]).
#[derive(Debug)]
struct Waiter {
    tx: std::sync::mpsc::Sender<Landed>,
    /// A demand fetch, which always inserts the expert (or finds it
    /// resident) when it re-locks — as opposed to a pin, which may decline.
    /// See [`settle_pin_read`].
    inserts: bool,
}

/// The state of one key in `CacheState::inflight`.
#[derive(Debug)]
enum Inflight {
    /// Being read; these fetches (demand fetches and pins) are waiting for
    /// the outcome.
    Reading(Vec<Waiter>),
    /// A read has landed and been handed to its waiters, but nobody has
    /// inserted the expert yet: a demand owner's read (it inserts when it
    /// re-locks), or a pin's read the pin declined while a demand fetch was
    /// waiting on it (that waiter inserts). Without this marker a fetch
    /// classifying in that window would find the key neither in flight nor
    /// resident and read it again. Whoever makes this copy resident retires
    /// the marker ([`retire_landed`]).
    Landed(Arc<CachedExpert>),
}

/// Hand `res` to everyone waiting on `key`'s read. With `keep_landed` (a
/// demand owner, which inserts only later, or a declining pin with a demand
/// waiter) a successful read leaves a `Landed` marker; otherwise — or on an
/// error — the key leaves the map.
fn publish_inflight(
    cache: &mut CacheState,
    key: (usize, usize),
    res: &Result<Arc<CachedExpert>, String>,
    keep_landed: bool,
) {
    if let Some(Inflight::Reading(waiters)) = cache.inflight.remove(&key) {
        for w in waiters {
            // A waiter that has gone away (its fetch errored out) no longer
            // needs the result.
            let _ = w.tx.send((key, res.clone(), true));
        }
    }
    if let (true, Ok(entry)) = (keep_landed, res) {
        cache
            .inflight
            .insert(key, Inflight::Landed(Arc::clone(entry)));
    }
}

/// The in-flight reads one fetch has claimed (inserted into
/// `CacheState::inflight`) and still owes an outcome for. Whatever is still
/// owed when this drops — an early error return, a panic — is published as
/// an error, so a waiter can never block on a read nobody will finish; a
/// waiter that receives that error re-reads the expert itself.
struct InflightClaims<'a> {
    cache: &'a Mutex<CacheState>,
    keys: Vec<(usize, usize)>,
}

impl<'a> InflightClaims<'a> {
    fn new(cache: &'a Mutex<CacheState>) -> Self {
        Self {
            cache,
            keys: Vec::new(),
        }
    }

    /// Publish `key`'s outcome, with the cache lock already held, for an
    /// owner that has ALREADY inserted the expert (the prefetch path): the
    /// key leaves the in-flight map.
    fn resolve_locked(
        &mut self,
        cache: &mut CacheState,
        key: (usize, usize),
        res: &Result<Arc<CachedExpert>, String>,
    ) {
        self.resolve_locked_with(cache, key, res, false);
    }

    /// [`Self::resolve_locked`], choosing whether a successful read leaves
    /// a `Landed` marker (see [`publish_inflight`]).
    fn resolve_locked_with(
        &mut self,
        cache: &mut CacheState,
        key: (usize, usize),
        res: &Result<Arc<CachedExpert>, String>,
        keep_landed: bool,
    ) {
        if let Some(pos) = self.keys.iter().position(|k| *k == key) {
            self.keys.swap_remove(pos);
            publish_inflight(cache, key, res, keep_landed);
        }
    }

    /// Publish `key`'s outcome, taking the cache lock, for a demand owner
    /// that inserts the expert later: a successful read leaves a `Landed`
    /// marker until then (the owner removes it at insertion).
    fn resolve(&mut self, key: (usize, usize), res: &Result<Arc<CachedExpert>, String>) {
        if let Some(pos) = self.keys.iter().position(|k| *k == key) {
            self.keys.swap_remove(pos);
            let mut cache = self.cache.lock().unwrap_or_else(|p| p.into_inner());
            publish_inflight(&mut cache, key, res, true);
        }
    }
}

impl Drop for InflightClaims<'_> {
    fn drop(&mut self) {
        if self.keys.is_empty() {
            return;
        }
        let abandoned: Result<Arc<CachedExpert>, String> =
            Err("expert read abandoned before completing".to_string());
        let mut cache = self.cache.lock().unwrap_or_else(|p| p.into_inner());
        for key in std::mem::take(&mut self.keys) {
            publish_inflight(&mut cache, key, &abandoned, false);
        }
    }
}

impl CacheState {
    /// Drain `evicted_pending` entries whose only remaining strong ref is
    /// ours (i.e. the last external holder dropped), decrementing
    /// `resident_bytes` for each. Must run before every `evict_to_budget`
    /// (stale `resident_bytes` would make eviction drop live entries that
    /// fit) and before stats are reported; every such site calls it.
    fn drain_reclaimed(&mut self) {
        self.evicted_pending.retain(|e| {
            if Arc::strong_count(e) == 1 {
                debug_assert!(
                    self.stats.resident_bytes >= e.bytes as u64,
                    "resident_bytes underflow: eviction/reclaim accounting bug"
                );
                self.stats.resident_bytes =
                    self.stats.resident_bytes.saturating_sub(e.bytes as u64);
                false
            } else {
                true
            }
        });
    }

    /// Insert a fresh (probationary, most-recently-used) entry for `key`,
    /// which the caller has checked is not resident.
    fn insert_entry(&mut self, key: (usize, usize), expert: Arc<CachedExpert>) {
        self.clock += 1;
        let stamp = self.clock;
        debug_assert!(
            !self.entries.contains_key(&key),
            "insert over a resident entry"
        );
        self.entries.insert(key, CacheEntry::new(expert, stamp));
        self.push_recency(false, stamp, key);
    }

    /// Append `(stamp, key)` at the most-recent end of a segment's recency
    /// queue. Stamps only grow, so each queue stays ordered oldest-first;
    /// superseded items are left behind and skipped lazily (`is_live`), and
    /// the queue is compacted once stale items outnumber live entries, which
    /// keeps every operation O(1) amortized.
    fn push_recency(&mut self, protected: bool, stamp: u64, key: (usize, usize)) {
        let limit = 2 * self.entries.len() + 64;
        let q = if protected {
            &mut self.protected_order
        } else {
            &mut self.probation
        };
        q.push_back((stamp, key));
        if q.len() > limit {
            let entries = &self.entries;
            q.retain(|&(st, k)| Self::is_live(entries, protected, st, k));
        }
    }

    /// Whether a recency-queue item still describes `key`'s entry (it is
    /// resident, in that segment, with that stamp).
    fn is_live(
        entries: &HashMap<(usize, usize), CacheEntry>,
        protected: bool,
        stamp: u64,
        key: (usize, usize),
    ) -> bool {
        entries
            .get(&key)
            .is_some_and(|e| e.last_used == stamp && e.protected == protected)
    }

    /// Pop a segment's least-recently-used live item, discarding stale ones.
    fn pop_lru(&mut self, protected: bool) -> Option<(u64, (usize, usize))> {
        let q = if protected {
            &mut self.protected_order
        } else {
            &mut self.probation
        };
        while let Some((stamp, key)) = q.pop_front() {
            if Self::is_live(&self.entries, protected, stamp, key) {
                return Some((stamp, key));
            }
        }
        None
    }

    /// Stamp `key`'s entry as most-recently-used: a field write plus an O(1)
    /// append to its segment's recency queue. `promote` marks a repeat
    /// demand access, which moves a probationary entry into the protected
    /// segment; the first demand use of a PREFETCHED entry is its first real
    /// access and does not promote.
    fn touch(&mut self, key: (usize, usize), promote: bool) {
        self.clock += 1;
        let stamp = self.clock;
        let Some(entry) = self.entries.get_mut(&key) else {
            return;
        };
        let was_protected = entry.protected;
        let now_protected = was_protected || promote;
        entry.last_used = stamp;
        entry.protected = now_protected;
        if now_protected && !was_protected {
            self.protected_bytes += entry.expert.bytes as u64;
        }
        self.push_recency(now_protected, stamp, key);
    }

    /// Remove `key`'s entry, keeping `protected_bytes` in step (its
    /// recency-queue item goes stale and is skipped later).
    fn remove_entry(&mut self, key: &(usize, usize)) -> Option<CacheEntry> {
        let e = self.entries.remove(key)?;
        if e.protected {
            self.protected_bytes = self.protected_bytes.saturating_sub(e.expert.bytes as u64);
        }
        Some(e)
    }

    /// Evict least-recently-used entries until total resident bytes —
    /// `resident_bytes` (evictable LRU tier) PLUS `pinned_bytes`
    /// (never-evicted tier) — is within `budget` (finding 1: a shared
    /// budget, not `resident_bytes` alone). Pinned entries are still never
    /// evicted; this only shrinks the LRU tier to make room, so the total
    /// footprint never exceeds the user's stated `--streaming-budget`.
    ///
    /// Segmented LRU (see `CacheEntry`): the victim is the least-recently-used
    /// PROBATIONARY entry, falling back to the oldest protected entry only
    /// when every resident entry is protected. Before choosing, the protected
    /// segment is held to `PROTECTED_FRACTION` of the LRU tier's share of
    /// the budget by demoting its own LRU entries to probation, so a hot set
    /// that has gone cold still ages out. Both choices pop the per-segment
    /// recency queues (`VecDeque`s with lazy deletion, O(1) amortized), and
    /// entries skipped because they are held are popped once per call, not
    /// once per victim — this runs under the cache lock.
    fn evict_to_budget(&mut self, budget: u64) {
        let lru_budget = budget.saturating_sub(self.stats.pinned_bytes);
        let protected_cap = (lru_budget as f64 * PROTECTED_FRACTION) as u64;
        // Held entries skipped so far, in the order they were popped
        // (oldest first). Kept out of the queues until the loop ends, so each
        // victim search does not walk them again.
        let mut held: Vec<(bool, RecencyItem)> = Vec::new();
        while self.stats.resident_bytes + self.stats.pinned_bytes > budget {
            while self.protected_bytes > protected_cap {
                // Textbook SLRU demotion: the protected segment's LRU entry
                // moves to the MOST-recent end of probation, a second chance
                // before it can be evicted.
                let Some((_, key)) = self.pop_lru(true) else {
                    break;
                };
                self.clock += 1;
                let stamp = self.clock;
                let entry = self
                    .entries
                    .get_mut(&key)
                    .expect("pop_lru only returns resident keys");
                entry.protected = false;
                entry.last_used = stamp;
                let b = entry.expert.bytes as u64;
                self.protected_bytes = self.protected_bytes.saturating_sub(b);
                self.push_recency(false, stamp, key);
            }
            // Victim: the least-recently-used entry nobody outside the cache
            // still holds — probationary first, then protected. A held entry
            // (e.g. one this very `get_many` just fetched and is about to
            // return) frees nothing when evicted, so evicting it only throws
            // away a hot expert and lets the loop run on into the rest of
            // the cache. Held entries are skipped and put back in place
            // below; if ONLY held entries remain, stop: the cache stays over
            // budget until their holders drop them, and the next access
            // evicts down (see `get_many_lru`).
            let victim = loop {
                let next = self
                    .pop_lru(false)
                    .map(|item| (false, item))
                    .or_else(|| self.pop_lru(true).map(|item| (true, item)));
                let Some((protected, (stamp, key))) = next else {
                    break None;
                };
                let in_use = self
                    .entries
                    .get(&key)
                    .is_some_and(|e| Arc::strong_count(&e.expert) > 1);
                if in_use {
                    held.push((protected, (stamp, key)));
                } else {
                    break Some(key);
                }
            };
            let Some(victim_key) = victim else {
                break;
            };
            if let Some(victim) = self.remove_entry(&victim_key) {
                // Keep `prefetched` a strict subset of `entries`: an evicted
                // prefetch entry that never got a demand hit is gone now, so
                // a later re-fetch of the same key isn't mis-counted.
                self.prefetched.remove(&victim_key);
                self.stats.evictions += 1;
                let victim = victim.expert;
                // Only unheld entries are chosen, but keep the reclaim path
                // for a holder that appeared since the check (none can while
                // the lock is held; this is belt and braces).
                if Arc::strong_count(&victim) == 1 {
                    debug_assert!(
                        self.stats.resident_bytes >= victim.bytes as u64,
                        "resident_bytes underflow: eviction/reclaim accounting bug"
                    );
                    self.stats.resident_bytes = self
                        .stats
                        .resident_bytes
                        .saturating_sub(victim.bytes as u64);
                } else {
                    self.evicted_pending.push(victim);
                }
            }
        }
        // Restore skipped items to the front of their queues, in their
        // original order (they were popped oldest-first).
        for (protected, item) in held.into_iter().rev() {
            if protected {
                self.protected_order.push_front(item);
            } else {
                self.probation.push_front(item);
            }
        }
        #[cfg(debug_assertions)]
        {
            let live = |protected: bool, q: &std::collections::VecDeque<(u64, (usize, usize))>| {
                q.iter()
                    .filter(|&&(st, k)| Self::is_live(&self.entries, protected, st, k))
                    .count()
            };
            debug_assert_eq!(
                self.entries.len(),
                live(false, &self.probation) + live(true, &self.protected_order),
                "every resident entry has exactly one live recency item"
            );
        }
    }

    /// Transfer `key`'s plain-LRU entry (if resident) out of `entries` and
    /// its accounting out of `resident_bytes`, mirroring an ordinary
    /// eviction's bookkeeping (still-referenced entries move to
    /// `evicted_pending` rather than being dropped outright). Shared by
    /// `pin_experts` and the repin grow/swap paths so a key is never
    /// simultaneously counted in both `entries`/`resident_bytes` and
    /// `pinned`/`pinned_bytes` (simplify: was duplicated inline in three
    /// places).
    ///
    /// `incoming` is the buffer about to be pinned. A pin that took another
    /// fetch's in-flight read (see `ExpertStoreInner::read_for_pin`) pins
    /// the very `Arc` that fetch inserted into `entries` — and the pinned
    /// tier then holds it forever, so it can never be reclaimed from
    /// `evicted_pending`. Its resident accounting is therefore transferred
    /// outright, wherever it sits (in `entries` or already evicted into
    /// `evicted_pending`), instead of waiting for a reclaim that would never
    /// come.
    fn take_lru_entry_for_pin(&mut self, key: (usize, usize), incoming: &Arc<CachedExpert>) {
        // The pinned tier wins; drop any prefetch marker so it stays a strict
        // subset of `entries`.
        self.prefetched.remove(&key);
        if let Some(pos) = self
            .evicted_pending
            .iter()
            .position(|e| Arc::ptr_eq(e, incoming))
        {
            let shared = self.evicted_pending.swap_remove(pos);
            self.stats.resident_bytes = self
                .stats
                .resident_bytes
                .saturating_sub(shared.bytes as u64);
        }
        if let Some(existing) = self.remove_entry(&key) {
            if Arc::strong_count(&existing.expert) == 1 || Arc::ptr_eq(&existing.expert, incoming) {
                debug_assert!(
                    self.stats.resident_bytes >= existing.expert.bytes as u64,
                    "resident_bytes underflow transferring an LRU entry to the pinned tier"
                );
                self.stats.resident_bytes = self
                    .stats
                    .resident_bytes
                    .saturating_sub(existing.expert.bytes as u64);
            } else {
                self.evicted_pending.push(existing.expert);
            }
        }
    }
}

/// The cache-owning core of an `ExpertStore`, held behind an `Arc` so the
/// background prefetch pool's worker closure can reach the cache/source/
/// layers/config via a `Weak<ExpertStoreInner>` back-reference WITHOUT a
/// reference cycle (Inner never points back at the pool). All the store's
/// real work lives here; `ExpertStore` is a thin owner that adds the pool
/// and delegates every public method through to this inner.
#[derive(Debug)]
struct ExpertStoreInner {
    source: Arc<WeightSource>,
    config: StreamingConfig,
    /// Per-layer expert specs, registered at load time. Wrapped in an `Arc`
    /// so `get_many` can clone the handle and drop `layers`'s lock before
    /// doing any fetch work — see the invariant note on `get_many`. `RwLock`
    /// rather than `Mutex`: registration is rare (load time), reads
    /// (`get_many`) are the hot, highly concurrent path.
    layers: RwLock<HashMap<usize, Arc<Vec<ExpertSpec>>>>,
    cache: Mutex<CacheState>,
    /// Finding 8: precomputed once at construction — whether anything in
    /// this store actually consumes routing heat (usage-file persistence,
    /// live repin, or an explicit non-zero pin budget). When `false`, the
    /// heat `HashMap` write on every `get_many` access is pure overhead a
    /// phase-2-equivalent config (streaming with the cache off learning
    /// features) never paid, so `get_many`/`get_many_lru` skip it entirely.
    learning_active: bool,
    /// Dedicated pool (`io_threads` workers) that every expert read runs on.
    ///
    /// Reads must not share the global rayon pool with expert compute: when
    /// the matmuls saturate it, a miss's `pread` is not even ISSUED until a
    /// worker frees up, which serializes I/O behind compute and defeats
    /// `get_many_with`'s overlap. On its own pool a read is issued at once
    /// and the device works while the cores compute. Its workers mostly sit
    /// in syscalls, so the extra threads do not compete for cores.
    ///
    /// `None` only if the OS refused to spawn even one I/O thread (see
    /// [`select_io_pool`]): reads then run whole on the calling thread, with
    /// no rayon work, instead of failing the store's construction.
    io_pool: Option<rayon::ThreadPool>,
    /// Separate split-read pool for background prefetch (present only when
    /// prefetch is enabled and its threads could be spawned). Speculative
    /// reads get the same per-read parallelism as demand reads, but can
    /// never occupy the pool a demand read is waiting on. Falls back to
    /// `io_pool` when absent.
    prefetch_io_pool: Option<rayon::ThreadPool>,
    /// Test-only: prefetch jobs the background pool has finished running
    /// (`fetch_and_insert_speculative` returned, whatever it decided), so a
    /// test can wait until a submitted job has definitely been processed.
    #[cfg(test)]
    prefetch_jobs_run: std::sync::atomic::AtomicU64,
}

/// Budget-accounted expert cache over a retained mmap (spec §1).
///
/// Structurally an `Arc<ExpertStoreInner>` (the cache core) plus an optional
/// background `LoaderPool`. The inner-Arc split (rather than a
/// `Weak<ExpertStore>` back-reference) is deliberate: `new` returns a
/// bare `Self` by value — there is no `Arc<ExpertStore>` for a self-Weak to
/// point at, and callers keep using the store by value — so the pool's
/// worker closure instead holds a `Weak<ExpertStoreInner>` (handed out by
/// `Arc::new_cyclic` while the inner is built), upgrading it per
/// fetch and no-oping if the store has been dropped. There is NO cycle
/// (Inner has no handle back to the pool), so the store and its mmaps free
/// cleanly once the pool is joined. The pool is joined automatically by
/// `LoaderPool`'s own `Drop` when this struct drops — no manual `Drop` impl
/// is needed, and drop order is safe because the closure only ever holds a
/// `Weak`.
pub struct ExpertStore {
    inner: Arc<ExpertStoreInner>,
    /// Present only when prefetch is enabled AND the LRU cache is in use
    /// (`ViewOnly` owns nothing to speculatively insert). `None` = fully
    /// inert, zero threads — phase-1..3 behavior.
    pool: Option<LoaderPool>,
}

impl std::fmt::Debug for ExpertStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ExpertStore")
            .field("inner", &self.inner)
            .field("prefetch_pool", &self.pool.is_some())
            .finish()
    }
}

impl ExpertStore {
    pub fn new(source: Arc<WeightSource>, config: StreamingConfig) -> Self {
        Self::with_loader_pool(source, config, LoaderPool::new::<PrefetchJob>)
    }

    /// [`Self::new`] with the background loader pool's construction supplied
    /// by the caller (`build_pool(n_workers, job)`), so a test can make it
    /// fail the way an OS refusing every worker thread does.
    fn with_loader_pool(
        source: Arc<WeightSource>,
        config: StreamingConfig,
        build_pool: impl FnOnce(usize, PrefetchJob) -> Option<LoaderPool>,
    ) -> Self {
        let learning_active = config.usage_file.is_some()
            || config.repin > 0
            || config.pin_budget.is_some_and(|b| b > 0);
        // Read the pool-gating config before `config` is moved into `inner`.
        let prefetch_enabled =
            config.prefetch != PrefetchMode::Off && config.cache == CacheMode::Lru;
        let config_io_threads = config.io_threads.max(1);
        let mut pool = None;
        // `new_cyclic` hands out the inner's `Weak` before the inner exists,
        // so the loader pool is built first and the split-read prefetch pool
        // only when it was: without loader workers nothing ever runs a
        // speculative read, and those threads would sit idle. The workers
        // only call into the store for submitted jobs, and none can be
        // submitted before construction finishes.
        let inner = Arc::new_cyclic(|weak: &std::sync::Weak<ExpertStoreInner>| {
            if prefetch_enabled {
                let weak = weak.clone();
                // `None` if the OS refused every worker thread: the store
                // then runs with prefetch off (`prefetch` is a no-op and
                // `prefetch_mode` reports `Off`) rather than failing
                // construction.
                pool = build_pool(
                    config_io_threads,
                    Box::new(move |layer, expert| {
                        if let Some(inner) = weak.upgrade() {
                            inner.fetch_and_insert_speculative(layer, expert);
                            #[cfg(test)]
                            inner.prefetch_jobs_run.fetch_add(1, Ordering::SeqCst);
                        }
                    }),
                );
            }
            ExpertStoreInner {
                source,
                config,
                layers: RwLock::new(HashMap::new()),
                cache: Mutex::new(CacheState::default()),
                learning_active,
                io_pool: build_io_pool(config_io_threads, "llrs-expert-io"),
                prefetch_io_pool: if pool.is_some() {
                    build_io_pool(config_io_threads, "llrs-prefetch-io")
                } else {
                    None
                },
                #[cfg(test)]
                prefetch_jobs_run: std::sync::atomic::AtomicU64::new(0),
            }
        });
        Self { inner, pool }
    }

    /// Queue background loads for `expert_ids` in `layer_idx` at `priority`.
    /// No-op if this store has no prefetch pool. Never bumps heat and never
    /// blocks — a demand `get_many` remains the correctness path. Keys that
    /// are already resident (LRU or pinned) or already in flight (being read
    /// by a demand fetch, another prefetch or a pin, or read and awaiting
    /// insertion) are skipped so a redundant submission doesn't re-read
    /// bytes off disk. This is the ONLY call site
    /// in the store that hands a job to the background pool, so it's also
    /// where `StoreStats::prefetch_submitted` is bumped — synchronously, on
    /// this calling thread, one increment per key actually submitted.
    pub fn prefetch(&self, layer_idx: usize, expert_ids: &[usize], priority: Priority) {
        let Some(pool) = self.pool.as_ref() else {
            return;
        };
        let epoch = pool.current_epoch();
        // Filter under the cache lock, but submit with it RELEASED:
        // `LoaderPool::submit` takes the pool lock and may scan the
        // speculative queue, and holding the cache mutex across that would
        // stall every demand fetch for the length of the batch. Nothing is
        // lost by the gap: a key that becomes resident or in flight after the
        // filter is still skipped, because the job re-checks residency and
        // in-flight state under the cache lock before claiming and reading
        // (`fetch_and_insert_speculative`). No lock is ever held while the
        // other is taken here, so this cannot invert with
        // `drop_queued_speculative` (pool lock, released, then cache lock).
        let candidates: Vec<usize> = {
            let cache = self.inner.cache.lock().unwrap_or_else(|p| p.into_inner());
            expert_ids
                .iter()
                .copied()
                .filter(|&e| {
                    let key = (layer_idx, e);
                    !(cache.entries.contains_key(&key)
                        || cache.pinned.contains_key(&key)
                        || cache.inflight.contains_key(&key))
                })
                .collect()
        };
        if candidates.is_empty() {
            return;
        }
        // This IS the submission point (finding CAI-34): count a job that just
        // crossed from this calling thread into the background pool's queue
        // here, synchronously, rather than when a pool worker lands it — see
        // the field doc on `prefetch_submitted`. A submission the pool drops
        // as a duplicate of a job already queued is not one, and neither is a
        // demand resubmission that merely upgrades a still-queued speculative
        // job of the same key (that job was already counted when it was first
        // queued).
        let mut queued = 0u64;
        for e in candidates {
            let outcome = pool.submit(PrefetchRequest {
                layer: layer_idx,
                expert: e,
                epoch,
                priority,
            });
            if outcome == SubmitOutcome::Queued {
                queued += 1;
            }
        }
        if queued > 0 {
            let mut cache = self.inner.cache.lock().unwrap_or_else(|p| p.into_inner());
            cache.stats.prefetch_submitted += queued;
        }
    }

    /// This store's configured background-prefetch strategy. The forward loop
    /// reads this to gate its (otherwise wasted) router peek: when `Off` there
    /// is no pool and `prefetch` is a no-op, so the peek is skipped entirely.
    pub(crate) fn prefetch_mode(&self) -> PrefetchMode {
        if self.pool.is_none() {
            return PrefetchMode::Off;
        }
        self.inner.config.prefetch
    }

    /// Advance the prefetch pool's epoch, cancelling last step's still-queued
    /// speculative loads (see `LoaderPool::bump_epoch`). No-op if there is no
    /// pool. Called at each generation/forward boundary by the forward loop,
    /// which discards the new epoch value — so this returns `()` rather than
    /// the epoch (`LoaderPool::bump_epoch` keeps its `-> u64` for its own
    /// unit tests).
    pub fn new_generation_epoch(&self) {
        if let Some(p) = self.pool.as_ref() {
            p.bump_epoch();
        }
    }

    // ---- thin delegating wrappers -------------------------------------
    // Every method reachable from outside this file forwards to the inner;
    // the ~30 in-file tests and all external callers therefore compile
    // against `ExpertStore` unchanged.

    pub fn register_layer(&self, layer_idx: usize, specs: Vec<ExpertSpec>) {
        self.inner.register_layer(layer_idx, specs)
    }

    pub fn stats(&self) -> StoreStats {
        self.inner.stats()
    }

    pub fn heat_snapshot(&self) -> Vec<((usize, usize), f32)> {
        self.inner.heat_snapshot()
    }

    pub fn decay_heats(&self) {
        self.inner.decay_heats()
    }

    pub fn on_generation_end(&self) {
        self.inner.on_generation_end()
    }

    pub fn validate_budget(&self, top_k: usize) -> Result<(), String> {
        self.inner.validate_budget(top_k)
    }

    pub fn fingerprint(&self) -> Vec<(u32, u32)> {
        self.inner.fingerprint()
    }

    pub fn auto_pin(&self) -> Result<u64, String> {
        self.inner.auto_pin()
    }

    pub fn pin_experts(&self, keys: &[(usize, usize)], budget: u64) -> Result<u64, String> {
        self.inner.pin_experts(keys, budget)
    }

    pub fn get_many(
        &self,
        layer_idx: usize,
        expert_ids: &[usize],
    ) -> Result<Vec<Arc<CachedExpert>>, String> {
        self.drop_queued_speculative(layer_idx);
        self.inner.get_many(layer_idx, expert_ids)
    }

    /// A demand fetch for `layer_idx` is starting: the forward pass is past
    /// every earlier layer for this step, so their still-queued lookahead
    /// guesses can no longer be used — drop them before they steal bandwidth
    /// from the layers still to come. Guesses for this layer and later ones
    /// are kept (a later chunk or token of this layer may need them), and
    /// in-flight guesses keep running: a demand fetch subscribes to those it
    /// needs instead of re-reading them.
    ///
    /// Cross-sequence effect: the pool's queue is per STORE, not per
    /// sequence, and a queued guess does not record who made it. When
    /// several sequences share this store (concurrent requests on one
    /// streamed model), one sequence's demand fetch for `layer_idx` also
    /// drops the queued guesses other sequences made for earlier layers they
    /// have not reached yet; those sequences then read the experts on
    /// demand. Only prefetch effectiveness is affected, never correctness
    /// (see `LoaderPool::drop_speculative_before_layer`).
    fn drop_queued_speculative(&self, layer_idx: usize) {
        if let Some(pool) = &self.pool {
            let dropped = pool.drop_speculative_before_layer(layer_idx);
            if dropped > 0 {
                let mut cache = self.inner.cache.lock().unwrap_or_else(|p| p.into_inner());
                cache.stats.prefetch_dropped += dropped as u64;
            }
        }
    }

    /// Like [`Self::get_many`], but the accesses do NOT accumulate routing
    /// heat (phase 7: MTP-aware heat exclusion). For SPECULATIVE fetches — the
    /// MTP draft block's experts — which are only ever proposed, never
    /// committed: counting a rejected draft's experts would bias the persisted
    /// usage profile (and thus auto-pinning/repin) toward experts the main
    /// model rejected. The fetch is otherwise identical — same cache hit/miss
    /// accounting, same warming of the LRU tier — so a draft still populates
    /// the cache for the committed pass that follows; only the heat write is
    /// suppressed.
    pub fn get_many_speculative(
        &self,
        layer_idx: usize,
        expert_ids: &[usize],
    ) -> Result<Vec<Arc<CachedExpert>>, String> {
        self.drop_queued_speculative(layer_idx);
        self.inner.get_many_speculative(layer_idx, expert_ids)
    }

    /// [`Self::get_many`] (or, with `speculative`, [`Self::get_many_speculative`])
    /// that also hands each requested position's expert to `on_ready` the
    /// moment it is available: cache hits immediately, misses as soon as their
    /// own read completes — while the remaining misses are still in flight.
    ///
    /// This is what lets a caller overlap expert COMPUTE with expert I/O
    /// instead of paying `fetch(all) + compute(all)`. `on_ready(position,
    /// expert)` is called exactly once per entry of `expert_ids` (duplicates
    /// included) before a successful return, possibly concurrently from rayon
    /// worker threads and in no particular order; callers that need a
    /// deterministic reduction must write into per-position slots and reduce
    /// afterwards. On `Err` it may have been called for any subset.
    ///
    /// Cache accounting (hits, misses, heat, insertion, eviction) is exactly
    /// that of the plain call.
    pub fn get_many_with(
        &self,
        layer_idx: usize,
        expert_ids: &[usize],
        speculative: bool,
        on_ready: &(dyn Fn(usize, &CachedExpert) + Sync),
    ) -> Result<Vec<Arc<CachedExpert>>, String> {
        self.drop_queued_speculative(layer_idx);
        self.inner.get_many_inner(
            layer_idx,
            expert_ids,
            !speculative,
            Ready::Parallel(on_ready),
        )
    }

    /// Record routed accesses to experts the caller served WITHOUT fetching
    /// them from this store — a VRAM-resident expert on the CUDA path. Bumps
    /// routing heat exactly like a `get_many` access would (so the learning
    /// features — usage file, repin, VRAM hot-pinning — keep seeing the
    /// experts routing uses most, which are precisely the ones that stay
    /// VRAM-resident), and nothing else: no hit/miss counts, no recency.
    /// `speculative` (MTP draft) accesses record nothing, as in
    /// [`Self::get_many_speculative`].
    pub fn record_routed(&self, layer_idx: usize, expert_ids: &[usize], speculative: bool) {
        if speculative || !self.inner.learning_active || expert_ids.is_empty() {
            return;
        }
        let mut cache = self.inner.cache.lock().unwrap_or_else(|p| p.into_inner());
        for &e in expert_ids {
            *cache.heats.entry((layer_idx, e)).or_insert(0.0) += 1.0;
        }
    }

    /// [`Self::get_many_with`] for a caller whose per-expert work must run
    /// on ITS OWN thread — e.g. uploading to a device through `&mut` state.
    ///
    /// The callback runs while this fetch still owns in-flight reads that
    /// other fetches may be waiting on, so it must not block on the GLOBAL
    /// rayon pool (`join`, `par_iter`, …) when called from a rayon worker:
    /// the worker could pick up a job that waits on one of those reads on
    /// the same stack. (The CUDA callers run on the forward thread and do
    /// plain host copies and device launches.)
    /// `on_ready(position, expert)` is called on the calling thread, exactly
    /// once per requested position, in arrival order: resident experts
    /// first (while the misses' reads are already in flight), then each
    /// missing expert as its read lands. The first `Err` it returns stops
    /// further calls and is returned once the fetch's bookkeeping is done.
    pub fn get_many_each(
        &self,
        layer_idx: usize,
        expert_ids: &[usize],
        speculative: bool,
        on_ready: OnReadySerial<'_>,
    ) -> Result<Vec<Arc<CachedExpert>>, String> {
        self.drop_queued_speculative(layer_idx);
        self.inner
            .get_many_inner(layer_idx, expert_ids, !speculative, Ready::Serial(on_ready))
    }

    /// Partition `ids` (the routed union for `layer_idx`) into groups whose
    /// combined on-disk expert bytes each fit within the streaming budget's
    /// CURRENT LRU headroom — `budget_bytes - pinned_bytes`, not `budget_bytes`
    /// — so no single `get_many` call can push the shared-budget invariant
    /// `resident_bytes + pinned_bytes <= budget_bytes` over (spec §2 — batched
    /// prefill must never materialize more than the working-set budget). Ids
    /// already in the pinned tier consume no headroom and are packed for free.
    /// When there is no budget (ViewOnly / unbounded), the whole union is one
    /// group. `ids` order is preserved; a lone expert larger than the headroom
    /// still gets its own group.
    pub(crate) fn chunk_union_by_budget(&self, layer_idx: usize, ids: &[usize]) -> Vec<Vec<usize>> {
        self.inner.chunk_union_by_budget(layer_idx, ids)
    }
}

impl ExpertStoreInner {
    fn register_layer(&self, layer_idx: usize, specs: Vec<ExpertSpec>) {
        self.layers
            .write()
            .unwrap_or_else(|p| p.into_inner())
            .insert(layer_idx, Arc::new(specs));
    }

    /// Snapshot of current cache counters (spec §1). Drains reclaimable
    /// evicted entries first so `resident_bytes` doesn't over-report bytes
    /// whose last external Arc has already dropped.
    pub fn stats(&self) -> StoreStats {
        let mut cache = self.cache.lock().unwrap_or_else(|p| p.into_inner());
        cache.drain_reclaimed();
        cache.stats
    }

    /// Snapshot of expert routing heat, sorted hottest-first. Heat accumulates
    /// +1.0 per routed access (hits, misses, ViewOnly fetches) and decays
    /// via `decay_heats()` (phase 3: learning cache).
    pub fn heat_snapshot(&self) -> Vec<((usize, usize), f32)> {
        let cache = self.cache.lock().unwrap_or_else(|p| p.into_inner());
        let mut heats: Vec<_> = cache.heats.iter().map(|(k, v)| (*k, *v)).collect();
        // Stable total order: heat descending, then (layer, expert) ascending
        // as a deterministic tie-break — otherwise HashMap iteration order
        // decides which expert wins a tie, which is nondeterministic across
        // runs (and even across identical inputs on different hash-seeded
        // processes).
        heats.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        heats
    }

    /// Multiply all expert heats by `HEAT_DECAY` and prune entries below `1e-3`.
    pub fn decay_heats(&self) {
        let mut cache = self.cache.lock().unwrap_or_else(|p| p.into_inner());
        for heat in cache.heats.values_mut() {
            *heat *= HEAT_DECAY;
        }
        cache.heats.retain(|_, heat| *heat >= 1e-3);
    }

    /// Generation-boundary hook (spec §2: learning cache). Runs, in order:
    /// (1) up to `config.repin` live-repin swaps (see `repin_one`), so this
    /// generation's heat is compared at full weight before decay; (2)
    /// `decay_heats()`; (3) if `config.usage_file` is set, a snapshot of the
    /// (post-decay) heats plus this store's fingerprint is written via
    /// `UsageFile::save`.
    ///
    /// Advisory throughout: a failed usage-file save is warned, never
    /// propagated — this hook must never abort the generation loop it's
    /// called from. Cheap when repin and the usage file are both off (one
    /// lock for decay, no-ops otherwise).
    pub fn on_generation_end(&self) {
        for _ in 0..self.config.repin {
            if !self.repin_one() {
                break;
            }
        }

        self.decay_heats();

        if let Some(path) = self.config.usage_file.as_ref() {
            let heats = self
                .heat_snapshot()
                .into_iter()
                .map(|((layer, expert), heat)| (layer as u32, expert as u32, heat))
                .collect();
            let usage = UsageFile {
                fingerprint: self.fingerprint(),
                heats,
            };
            if let Err(e) = usage.save(path) {
                tracing::warn!(
                    "streaming: failed to save usage file {}: {e}",
                    path.display()
                );
            }
        }
    }

    /// One live-repin attempt (spec §2, findings 2/5/7). Under a single lock
    /// acquisition, decide between two actions:
    ///
    /// - **Grow** (finding 7): if the pinned tier has room left under
    ///   `effective_pin_budget()` (the shared-budget cap — see that method),
    ///   pin the hottest non-pinned expert with heat > 0 directly, no swap
    ///   needed. This is what lets `--streaming-pin-budget 0`'s absence
    ///   (auto-derived cap) or an empty pinned tier ever get populated by
    ///   live repin alone, rather than only ever swapping within an
    ///   already-full tier.
    ///   Grow is chosen only when the hottest unpinned expert's estimated
    ///   resident size (from its spec) actually fits in the room left: with
    ///   the auto-derived cap the room is normally a fraction of one expert,
    ///   and choosing Grow there would fail every time and never swap.
    /// - **Swap**: once the hottest unpinned expert no longer fits in the
    ///   room left (the tier is full, or nearly so), fall back to the
    ///   original coldest-pinned ↔ hottest-unpinned swap, gated by
    ///   `REPIN_HYSTERESIS` (finding 5: the coldest-pinned heat is clamped to
    ///   at least the decay-prune floor `1e-3` so a fully-decayed pin — which
    ///   has no heat-map entry at all — doesn't make the hysteresis ratio
    ///   vacuously true) AND by the pin-budget cap (finding 2: the swap is
    ///   only installed if the resulting pinned tier — current bytes minus
    ///   the evicted cold expert plus the incoming hot expert — stays within
    ///   the cap; an oversized hot expert that wouldn't fit even after
    ///   evicting the cold one is skipped rather than unpinning anything).
    ///
    /// Returns whether an install (grow or swap) happened (`on_generation_end`
    /// uses this to stop early once nothing changes, since the decision
    /// can't newly succeed without a state change).
    ///
    /// Locking discipline mirrors `pin_experts`/`get_many`: the decision is
    /// made under one lock, the new pin is materialized OUTSIDE the lock
    /// (real disk I/O), then the store re-locks to re-verify and install.
    fn repin_one(&self) -> bool {
        let cap = self.effective_pin_budget();

        enum Decision {
            Grow((usize, usize)),
            Swap {
                hot_key: (usize, usize),
                cold_key: (usize, usize),
            },
        }

        let decision = {
            // Lock order: `layers` before `cache` (no path takes `layers`
            // while holding `cache`).
            let layers = self.layers.read().unwrap_or_else(|p| p.into_inner());
            let cache = self.cache.lock().unwrap_or_else(|p| p.into_inner());
            let hottest_unpinned = cache
                .heats
                .iter()
                .filter(|(k, h)| !cache.pinned.contains_key(k) && **h > 0.0)
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
                .map(|(&k, &h)| (k, h));

            let room = cap.saturating_sub(cache.stats.pinned_bytes);
            // Grow only if the hot expert would fit; otherwise (or if its
            // spec is unknown) a swap is the only way it can get in.
            let hot_fits = hottest_unpinned
                .and_then(|((layer, e), _)| layers.get(&layer).and_then(|s| s.get(e)))
                .is_some_and(|spec| spec_resident_bytes(spec) <= room);
            if room > 0 && hot_fits {
                hottest_unpinned.map(|(hot_key, _)| Decision::Grow(hot_key))
            } else {
                let coldest_pinned = cache
                    .pinned
                    .keys()
                    // Finding 5: clamp to the decay-prune floor (1e-3) so a
                    // fully-decayed pin (no heats entry at all) still gets a
                    // real, non-zero denominator in the hysteresis ratio
                    // below — it's still freely replaceable, but the 1.25x
                    // margin stays meaningful rather than vacuous.
                    .map(|&k| (k, cache.heats.get(&k).copied().unwrap_or(0.0).max(1e-3)))
                    .min_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
                match (hottest_unpinned, coldest_pinned) {
                    (Some((hot_key, hot_heat)), Some((cold_key, cold_heat)))
                        if hot_heat >= REPIN_HYSTERESIS * cold_heat =>
                    {
                        Some(Decision::Swap { hot_key, cold_key })
                    }
                    _ => None,
                }
            }
        };

        match decision {
            Some(Decision::Grow(hot_key)) => self.repin_grow(hot_key, cap),
            Some(Decision::Swap { hot_key, cold_key }) => self.repin_swap(hot_key, cold_key, cap),
            None => false,
        }
    }

    /// Read `key`'s expert for a pin (`pin_experts`, repin grow/swap),
    /// honouring residency and `CacheState::inflight` exactly as a demand
    /// miss does, so a pin and a concurrent demand fetch or prefetch never
    /// read the same bytes twice:
    /// - already resident (pinned, or in the LRU tier): take that copy —
    ///   nothing is read or charged (whoever read it already was). The
    ///   caller declines a pinned copy and transfers an LRU copy into the
    ///   pinned tier (`CacheState::take_lru_entry_for_pin` matches it by
    ///   pointer), so pinning a cached expert never re-reads it or holds
    ///   two copies of it;
    /// - read and awaiting insertion (`Landed`): take that copy;
    /// - being read (`Reading`): wait for that read and take its result
    ///   (if it fails or is abandoned, classify again — claiming and reading
    ///   it ourselves unless someone else got there first);
    /// - otherwise: claim it in `claims` (so a demand miss arriving
    ///   meanwhile waits on this read instead of re-reading) and read it.
    ///
    /// Returns the expert and whether THIS call read it. An own read stays
    /// claimed until the caller re-locks and calls [`settle_pin_read`]; a
    /// failed own read is published to any waiters before returning `Err`.
    fn read_for_pin<'a>(
        &'a self,
        key: (usize, usize),
        spec: &ExpertSpec,
        claims: &mut InflightClaims<'a>,
    ) -> Result<(Arc<CachedExpert>, bool), String> {
        loop {
            let rx = {
                let mut cache = self.cache.lock().unwrap_or_else(|p| p.into_inner());
                // Checked on every pass: the expert may be resident already
                // (a repin's hottest unpinned expert usually sits in the LRU
                // tier), or someone may have made it resident while we
                // waited on a read that then failed or was abandoned. Take
                // that copy rather than reading the same bytes again.
                // Pinned first (the caller then declines), then the LRU tier
                // (the caller transfers it into the pinned tier). Either way
                // nothing is charged: whoever read it already was.
                let resident = cache
                    .pinned
                    .get(&key)
                    .or_else(|| cache.entries.get(&key).map(|ce| &ce.expert))
                    .map(Arc::clone);
                if let Some(entry) = resident {
                    return Ok((entry, false));
                }
                match cache.inflight.get_mut(&key) {
                    Some(Inflight::Landed(entry)) => {
                        return Ok((Arc::clone(entry), false));
                    }
                    Some(Inflight::Reading(waiters)) => {
                        let (tx, rx) = std::sync::mpsc::channel();
                        waiters.push(Waiter { tx, inserts: false });
                        rx
                    }
                    None => {
                        cache.inflight.insert(key, Inflight::Reading(Vec::new()));
                        claims.keys.push(key);
                        break;
                    }
                }
            };
            // The owner always publishes an outcome (`InflightClaims`), so
            // this cannot block forever. Not holding any claim of our own
            // while waiting, we cannot be part of a wait cycle.
            if let Ok((_, Ok(entry), _)) = rx.recv() {
                return Ok((entry, false));
            }
        }
        // A panicking read is caught and returned as an error (on both the
        // scoped-thread and the direct read path), so the claim is resolved
        // with that error right here and its waiters see it.
        match catch_fetch_panic(|| self.materialize_owned(spec)).and_then(|r| r) {
            Ok(entry) => Ok((entry, true)),
            Err(err) => {
                claims.resolve(key, &Err(err.clone()));
                Err(err)
            }
        }
    }

    /// Finding 7: grow the pinned tier by pinning `hot_key` directly (no
    /// swap), used when `repin_one` finds room left under `cap`. Re-verifies
    /// both that `hot_key` is still unpinned and that it still fits in the
    /// (possibly-changed) remaining room, both before AND after the
    /// materialize — mirrors `pin_experts`' finding-3 pre-fetch size check
    /// (using the spec's on-disk lengths as a safe upper bound so we never
    /// read a huge tensor off disk only to discard it) and `repin_swap`'s
    /// re-verify-after-materialize discipline.
    fn repin_grow(&self, hot_key: (usize, usize), cap: u64) -> bool {
        let (layer_idx, e) = hot_key;
        let specs = {
            let layers = self.layers.read().unwrap_or_else(|p| p.into_inner());
            match layers.get(&layer_idx) {
                Some(s) => Arc::clone(s),
                None => return false,
            }
        };
        let Some(spec) = specs.get(e) else {
            return false;
        };
        // `bytes_read` is honest I/O accounting, so it stays the packed
        // on-disk size; the admission check below weighs the materialized
        // size, which is what the cache charges.
        let disk_bytes = spec
            .gate
            .len
            .saturating_add(spec.up.len)
            .saturating_add(spec.down.len) as u64;
        let resident_bytes = spec_resident_bytes(spec);

        {
            let cache = self.cache.lock().unwrap_or_else(|p| p.into_inner());
            if cache.pinned.contains_key(&hot_key) {
                return false;
            }
            let room = cap.saturating_sub(cache.stats.pinned_bytes);
            if resident_bytes > room {
                return false;
            }
        }

        let mut claims = InflightClaims::new(&self.cache);
        let (entry, own_read) = match self.read_for_pin(hot_key, spec, &mut claims) {
            Ok(read) => read,
            Err(err) => {
                tracing::warn!("streaming: repin: failed to materialize {hot_key:?}: {err}");
                return false;
            }
        };
        let entry_bytes = entry.bytes as u64;

        let mut cache = self.cache.lock().unwrap_or_else(|p| p.into_inner());
        let room = cap.saturating_sub(cache.stats.pinned_bytes);
        let installing = !cache.pinned.contains_key(&hot_key) && entry_bytes <= room;
        settle_pin_read(
            &mut cache,
            &mut claims,
            hot_key,
            &entry,
            own_read,
            disk_bytes,
            installing,
        );
        if !installing {
            return false;
        }
        cache.take_lru_entry_for_pin(hot_key, &entry);
        cache.stats.pinned_bytes += entry_bytes;
        cache.pinned.insert(hot_key, entry);
        cache.stats.repin_swaps += 1;
        if let Some(b) = self.config.budget_bytes {
            // Release reclaimable `evicted_pending` bytes first, as
            // `fetch_and_insert_speculative` does: a stale `resident_bytes`
            // would make the eviction drop live LRU entries needlessly.
            cache.drain_reclaimed();
            cache.evict_to_budget(b);
        }
        true
    }

    /// The original coldest-pinned ↔ hottest-unpinned swap, now additionally
    /// gated by the pin-budget cap (finding 2): the swap is only installed
    /// if the projected pinned-tier total after the swap (current bytes
    /// minus the evicted cold expert, plus the incoming hot expert) stays
    /// within `cap` — with varying expert sizes, a hot expert can be bigger
    /// than the cold one it's replacing, and installing it anyway would let
    /// `pinned_bytes` ratchet past the cap on every such repin over a long
    /// generation. If it doesn't fit, the swap is skipped entirely (the cold
    /// expert stays pinned — never unpin without installing a replacement).
    ///
    /// The fit is checked twice: BEFORE the read, with the spec's estimated
    /// resident size, so a hot expert that cannot fit is never read off disk
    /// only to be discarded; and again after it, with the materialized size,
    /// since the tier may have changed meanwhile.
    fn repin_swap(&self, hot_key: (usize, usize), cold_key: (usize, usize), cap: u64) -> bool {
        let (layer_idx, e) = hot_key;
        let specs = {
            let layers = self.layers.read().unwrap_or_else(|p| p.into_inner());
            match layers.get(&layer_idx) {
                Some(s) => Arc::clone(s),
                None => return false,
            }
        };
        let Some(spec) = specs.get(e) else {
            return false;
        };
        {
            let cache = self.cache.lock().unwrap_or_else(|p| p.into_inner());
            if !self.swap_still_holds(&cache, hot_key, cold_key, spec_resident_bytes(spec), cap) {
                return false;
            }
        }
        let mut claims = InflightClaims::new(&self.cache);
        let (entry, own_read) = match self.read_for_pin(hot_key, spec, &mut claims) {
            Ok(read) => read,
            Err(err) => {
                tracing::warn!("streaming: repin: failed to materialize {hot_key:?}: {err}");
                return false;
            }
        };
        let disk_bytes = spec
            .gate
            .len
            .saturating_add(spec.up.len)
            .saturating_add(spec.down.len) as u64;

        // Re-lock, re-verify the decision still holds, then install.
        let mut cache = self.cache.lock().unwrap_or_else(|p| p.into_inner());
        let installing = self.swap_still_holds(&cache, hot_key, cold_key, entry.bytes as u64, cap);
        settle_pin_read(
            &mut cache,
            &mut claims,
            hot_key,
            &entry,
            own_read,
            disk_bytes,
            installing,
        );
        if !installing {
            return false;
        }
        let entry_bytes = entry.bytes as u64;

        if let Some(cold_entry) = cache.pinned.remove(&cold_key) {
            let cold_bytes = cold_entry.bytes as u64;
            cache.stats.pinned_bytes = cache.stats.pinned_bytes.saturating_sub(cold_bytes);
            // A forward may still hold the unpinned expert. Its bytes stay
            // live until that holder drops it, so — exactly as an LRU
            // eviction of a held entry — it moves to `evicted_pending` and
            // its bytes into `resident_bytes`, from where the reclaim path
            // releases them once the last holder is gone.
            if Arc::strong_count(&cold_entry) > 1 {
                cache.stats.resident_bytes += cold_bytes;
                cache.evicted_pending.push(cold_entry);
            }
        }
        // Pinned tier wins: if `hot_key` happened to be resident as a plain
        // LRU entry, transfer its accounting the same way `pin_experts` does
        // rather than double-counting it between `resident_bytes` and
        // `pinned_bytes`.
        cache.take_lru_entry_for_pin(hot_key, &entry);
        cache.stats.pinned_bytes += entry_bytes;
        cache.pinned.insert(hot_key, entry);
        cache.stats.repin_swaps += 1;
        if let Some(b) = self.config.budget_bytes {
            // Release reclaimable `evicted_pending` bytes first, as
            // `fetch_and_insert_speculative` does: a stale `resident_bytes`
            // would make the eviction drop live LRU entries needlessly.
            cache.drain_reclaimed();
            cache.evict_to_budget(b);
        }
        true
    }

    /// `repin_swap`'s re-check under the re-acquired lock: `cold_key` is
    /// still pinned and `hot_key` is not, the hysteresis gate still passes,
    /// and the hot expert (`entry_bytes`) fits in `cap` once the cold one is
    /// unpinned (finding 2: with varying expert sizes a hot expert can be
    /// bigger than the cold one, and installing it anyway would ratchet
    /// `pinned_bytes` past the cap).
    fn swap_still_holds(
        &self,
        cache: &CacheState,
        hot_key: (usize, usize),
        cold_key: (usize, usize),
        entry_bytes: u64,
        cap: u64,
    ) -> bool {
        let Some(cold) = cache.pinned.get(&cold_key) else {
            return false;
        };
        if cache.pinned.contains_key(&hot_key) {
            return false;
        }
        let hot_heat = cache.heats.get(&hot_key).copied().unwrap_or(0.0);
        let cold_heat = cache.heats.get(&cold_key).copied().unwrap_or(0.0).max(1e-3);
        let threshold = REPIN_HYSTERESIS * cold_heat;
        if !matches!(
            hot_heat.partial_cmp(&threshold),
            Some(std::cmp::Ordering::Greater | std::cmp::Ordering::Equal)
        ) {
            return false;
        }
        let projected = cache
            .stats
            .pinned_bytes
            .saturating_sub(cold.bytes as u64)
            .saturating_add(entry_bytes);
        projected <= cap
    }

    /// See `ExpertStore::chunk_union_by_budget`.
    fn chunk_union_by_budget(&self, layer_idx: usize, ids: &[usize]) -> Vec<Vec<usize>> {
        if ids.is_empty() {
            return Vec::new();
        }
        let Some(budget_bytes) = self.config.budget_bytes else {
            return vec![ids.to_vec()];
        };

        // `budget_bytes` is a SHARED ceiling across BOTH tiers: `evict_to_budget`
        // enforces `resident_bytes + pinned_bytes <= budget_bytes`, and the pinned
        // tier may legitimately grow to `budget_bytes - working_set_floor(1)`
        // (`effective_pin_budget`, the default once a usage file exists). Packing
        // a chunk against the FULL budget would therefore let a caller that holds
        // every returned `Arc` alive (`forward_batch`) reach a peak live footprint
        // of `pinned_bytes + budget_bytes` ≈ 2× budget: the LRU inserts drive
        // `resident_bytes` to ~budget, `evict_to_budget` fires but every victim is
        // still externally referenced, so each lands in `evicted_pending` with
        // `resident_bytes` unchanged and nothing is actually reclaimed. Pack
        // against the LRU tier's HEADROOM instead — the pinned tier's bytes are
        // already spoken for.
        //
        // Locks: this snapshot is taken BEFORE the `layers` read guard below, and
        // `working_set_floor` takes `layers` itself — so no lock is ever nested
        // here (and never a re-entrant `layers` read, which can deadlock against a
        // pending writer). Call sites (`MoeLayer::forward_batch`,
        // `DeepSeekMoeLayer::forward_batch`, the deferred prefetch seam in
        // `Model::forward`) hold no store lock.
        let (_floor, max_expert) = self.working_set_floor(1);
        let (pinned_bytes, pinned_here) = {
            let cache = self.cache.lock().unwrap_or_else(|p| p.into_inner());
            let pinned_here: std::collections::HashSet<usize> = cache
                .pinned
                .keys()
                .filter(|(l, _)| *l == layer_idx)
                .map(|(_, e)| *e)
                .collect();
            (cache.stats.pinned_bytes, pinned_here)
        };
        // Never let the headroom fall below a single expert, or we'd emit empty
        // chunks and spin. A lone expert bigger than the headroom still gets its
        // own chunk (same as the pre-existing over-budget-expert behavior).
        let headroom = budget_bytes
            .saturating_sub(pinned_bytes)
            .max(max_expert as u64);

        let layers = self.layers.read().unwrap_or_else(|p| p.into_inner());
        let Some(specs) = layers.get(&layer_idx) else {
            return vec![ids.to_vec()];
        };
        let mut chunks: Vec<Vec<usize>> = Vec::new();
        let mut cur: Vec<usize> = Vec::new();
        let mut cur_bytes: u64 = 0;
        for &id in ids {
            // An already-pinned id costs ZERO LRU headroom: `get_many` returns the
            // pinned `Arc` straight out of the pinned tier without ever inserting
            // into `entries`. Counting its bytes would needlessly shrink chunks.
            let sz = if pinned_here.contains(&id) {
                0
            } else {
                specs
                    .get(id)
                    .map(|s| {
                        s.gate
                            .resident_bytes()
                            .saturating_add(s.up.resident_bytes())
                            .saturating_add(s.down.resident_bytes()) as u64
                    })
                    .unwrap_or(0)
            };
            if !cur.is_empty() && cur_bytes.saturating_add(sz) > headroom {
                chunks.push(std::mem::take(&mut cur));
                cur_bytes = 0;
            }
            cur.push(id);
            cur_bytes = cur_bytes.saturating_add(sz);
        }
        if !cur.is_empty() {
            chunks.push(cur);
        }
        chunks
    }

    /// Shared working-set floor computation (spec §6, extracted for reuse by
    /// `auto_pin`/`effective_pin_budget`/`validate_budget`): `top_k` ×
    /// largest registered expert × 2 headroom (headroom absorbs the
    /// in-flight-reference transient). Returns `(floor, largest_expert_bytes)`
    /// — callers that only need the floor use `.0`; `validate_budget`'s
    /// error message also needs the largest-expert size, so both are
    /// returned from the single scan rather than recomputed separately
    /// (simplify: was duplicated between the happy path and the error path).
    /// Floor is 0 if no layers are registered yet.
    fn working_set_floor(&self, top_k: usize) -> (u64, usize) {
        let layers = self.layers.read().unwrap_or_else(|p| p.into_inner());
        let max_expert = layers
            .values()
            .flat_map(|specs| specs.iter())
            .map(|s| s.gate.resident_bytes() + s.up.resident_bytes() + s.down.resident_bytes())
            .max()
            .unwrap_or(0);
        let floor = (top_k as u64)
            .saturating_mul(max_expert as u64)
            .saturating_mul(2);
        (floor, max_expert)
    }

    /// Cap on how much of the shared streaming budget the pinned tier may
    /// occupy (findings 1/2/3/7 — pinning is carved OUT of `budget_bytes`,
    /// never additive to it): an explicit `--streaming-pin-budget` is
    /// clamped to `budget_bytes - floor` (can't starve the LRU tier below
    /// its working-set floor); `None` (unset) auto-derives exactly that same
    /// `budget_bytes - floor` value. Returns 0 if there's no `budget_bytes`
    /// (ViewOnly / ungated LRU never reaches the pin paths anyway).
    fn effective_pin_budget(&self) -> u64 {
        let Some(budget_bytes) = self.config.budget_bytes else {
            return 0;
        };
        let floor = self.working_set_floor(1).0;
        let cap = budget_bytes.saturating_sub(floor);
        match self.config.pin_budget {
            Some(explicit) => explicit.min(cap),
            None => cap,
        }
    }

    /// Spec §6: fail fast at load if the budget can't hold the largest
    /// single-layer working set. Floor = top_k × largest expert × 2
    /// (headroom absorbs the in-flight-reference transient).
    /// Note: this check is a no-op if no layers are registered yet.
    pub fn validate_budget(&self, top_k: usize) -> Result<(), String> {
        if self.config.cache == CacheMode::ViewOnly {
            if self.config.requant.is_some() {
                return Err("requant requires the LRU cache (--streaming-cache lru)".to_string());
            }
            return Ok(());
        }
        let Some(budget) = self.config.budget_bytes else {
            return Err(
                "LRU cache requires a budget; use cache mode 'off' (ViewOnly) for unbounded \
                 zero-copy streaming"
                    .to_string(),
            );
        };
        let (floor, max_expert) = self.working_set_floor(top_k);
        if budget < floor {
            return Err(format!(
                "--streaming-budget {budget} is below the minimum working set: \
                 need at least {floor} bytes (top_k={top_k} × largest expert \
                 {max_expert} bytes × 2 headroom)"
            ));
        }
        Ok(())
    }

    /// Structural fingerprint of currently registered layers: sorted
    /// `(layer_idx, expert_count)` pairs. Must match exactly what a
    /// `UsageFile` was saved with — this is the value `UsageFile::load`
    /// validates its on-disk fingerprint against in `auto_pin`, so a usage
    /// file from a different model (or a differently-shaped MoE config)
    /// cold-starts instead of seeding garbage heats.
    pub fn fingerprint(&self) -> Vec<(u32, u32)> {
        let layers = self.layers.read().unwrap_or_else(|p| p.into_inner());
        let mut fp: Vec<(u32, u32)> = layers
            .iter()
            .map(|(&layer_idx, specs)| (layer_idx as u32, specs.len() as u32))
            .collect();
        fp.sort_by_key(|&(layer_idx, _)| layer_idx);
        fp
    }

    /// Load the configured usage file (if any) and pin the hottest experts
    /// it names into the never-evicted tier, before the first token is ever
    /// generated (spec §2: learning cache, auto-pin at load).
    ///
    /// Cold start (no `config.usage_file`, or the file doesn't exist yet) is
    /// silent — this is the expected first-run state, not a problem.
    /// A file that DOES exist but fails to load (corrupt, truncated, or a
    /// structural-fingerprint mismatch against this model) is distinguished
    /// from cold start with a warning, since that usually means a stale
    /// usage file from a different checkpoint/config is being ignored.
    ///
    /// Advisory throughout: `ViewOnly` mode or an effective pin budget of 0
    /// is a silent no-op for PINNING (`Ok(0)`, no bytes ever pinned since
    /// views own nothing) — but heat seeding below still runs in ViewOnly,
    /// since seeding is mode-independent and only pinning requires the LRU
    /// tier. This keeps a debug ViewOnly run additive to a learned profile
    /// (it extends the heats and its own `on_generation_end` save carries
    /// them forward) instead of clobbering a multi-run LRU-learned profile
    /// with single-run data. Any internal error while pinning (e.g. a
    /// corrupt on-disk expert spec) is warned and folded into `Ok(bytes
    /// pinned so far)` rather than propagated — a failed auto-pin must never
    /// abort model load.
    pub fn auto_pin(&self) -> Result<u64, String> {
        let Some(path) = self.config.usage_file.as_ref() else {
            return Ok(0);
        };

        let usage = match UsageFile::load(path, &self.fingerprint()) {
            Some(u) => u,
            None => {
                if path.exists() {
                    tracing::warn!(
                        "streaming: usage file {} exists but could not be loaded \
                         (corrupt, truncated, or doesn't match this model) — starting cold",
                        path.display()
                    );
                }
                // Missing file: cold start, silent.
                return Ok(0);
            }
        };

        // Seed heats from the loaded file (all entries, not just the ones
        // that end up pinned below) so decay/repin picks up where the prior
        // run left off. Mode-independent: even ViewOnly seeds heats so its
        // `on_generation_end` save extends rather than clobbers the profile.
        {
            let mut cache = self.cache.lock().unwrap_or_else(|p| p.into_inner());
            for &(layer, expert, heat) in &usage.heats {
                cache.heats.insert((layer as usize, expert as usize), heat);
            }
        }

        // Pinning requires the LRU tier — ViewOnly views own nothing to pin.
        if self.config.cache == CacheMode::ViewOnly {
            return Ok(0);
        }

        // Effective pin budget (findings 1/2/3/7): a CAP carved out of the
        // shared streaming budget, not an additive allocation. Explicit
        // config wins (clamped); otherwise auto-derived as `budget_bytes -
        // working_set_floor(1)` — the store has no way to know the model's
        // true top_k here, so it conservatively reserves for one live
        // expert rather than none.
        let pin_budget = self.effective_pin_budget();
        if pin_budget == 0 {
            return Ok(0);
        }

        // Hottest-first. (`UsageFile::load` already dropped non-finite and
        // non-positive heats, so no `h > 0.0` re-filter is needed here —
        // simplify: that was a redundant second guard.)
        let mut hot: Vec<(u32, u32, f32)> = usage.heats.clone();
        // Stable total order: heat descending, then (layer, expert) ascending
        // as a deterministic tie-break, so which expert pins at a partial
        // budget doesn't depend on `usage.heats`' (Vec, but originally
        // HashMap-iteration-derived) order.
        hot.sort_by(|a, b| {
            b.2.total_cmp(&a.2)
                .then_with(|| (a.0, a.1).cmp(&(b.0, b.1)))
        });

        // Pin one key at a time (rather than a single `pin_experts` call over
        // all keys) so a failure partway through still reports the bytes
        // pinned before it, per the advisory contract above.
        //
        // Finding 3(b): stop as soon as the current hottest expert can't be
        // pinned (budget exhausted, or its estimated size doesn't fit in the
        // remaining budget — `pin_experts` checks that BEFORE materializing
        // and returns `Ok(0)` without touching disk) rather than looping
        // through the entire remaining hot list calling `pin_experts` on
        // each (which used to re-materialize-and-discard every oversized
        // expert on a warm, mostly-full pin budget).
        let mut total_pinned = 0u64;
        for &(layer, expert, _) in &hot {
            let remaining = pin_budget.saturating_sub(total_pinned);
            if remaining == 0 {
                break;
            }
            let key = (layer as usize, expert as usize);
            // Finding 2: a crafted/duplicated usage file can list the same
            // (layer, expert) key twice. `pin_experts` returns `Ok(0)` for an
            // already-pinned duplicate for a reason unrelated to budget
            // exhaustion (it never even estimates disk_bytes for it) — that
            // must not be treated the same as "the next hottest expert
            // doesn't fit" and break the loop, which would under-pin every
            // hotter-but-not-yet-tried expert still queued behind it. Skip
            // duplicates and keep going; only a genuine non-fit breaks.
            {
                let cache = self.cache.lock().unwrap_or_else(|p| p.into_inner());
                if cache.pinned.contains_key(&key) {
                    continue;
                }
            }
            match self.pin_experts(&[key], remaining) {
                Ok(0) => break,
                Ok(bytes) => total_pinned += bytes,
                Err(e) => {
                    tracing::warn!("streaming: auto_pin: failed to pin expert {key:?}: {e}");
                    return Ok(total_pinned);
                }
            }
        }
        Ok(total_pinned)
    }

    /// Materialize and pin `keys` (in order) into the never-evicted pinned
    /// tier until `budget` bytes are consumed or `keys` is exhausted.
    /// Already-pinned keys are skipped (no re-materialize, no double
    /// counting). Unknown layers/expert ids are skipped with a warning
    /// (advisory — a bad pin request shouldn't abort the others). Returns
    /// the total bytes now pinned by this call.
    ///
    /// Follows `get_many`'s locking discipline: decide (is it already
    /// pinned? do we have budget left?) under the lock, materialize
    /// (`materialize_owned` — the same owned/requant path an LRU miss
    /// uses) OUTSIDE the lock, then re-lock to install. The read goes
    /// through the in-flight dedup (see `read_for_pin`): if another pin, a
    /// demand fetch or a prefetch is already reading the key, this call
    /// waits for that read and pins its buffer instead of reading again
    /// (and a demand fetch arriving during this call's own read waits on
    /// it). Under the re-lock the pin is re-checked — the key may have been
    /// pinned by a concurrent call (the winner is kept) or the tier filled
    /// past `effective_pin_budget()` by concurrent pins / repin — and
    /// declined if it no longer holds.
    ///
    /// Pinned-vs-LRU rule: if `key` is already resident as a plain LRU
    /// entry (cached before being pinned), installing its pin removes the
    /// LRU copy and transfers its resident-byte accounting into
    /// `pinned_bytes` — the pinned tier always wins and a key is never
    /// simultaneously in both `entries` and `pinned`.
    ///
    /// Accounting note (see `StoreStats` doc comment): a pin-time fetch
    /// counts its disk I/O in `bytes_read` (it really did read the bytes)
    /// but is NOT counted in `misses` — `misses` stays reserved for
    /// demand-driven `get_many` cache misses.
    ///
    /// ViewOnly mode: views own nothing to pin, so this always returns
    /// `Err` (mirrors the requant restriction in `validate_budget`).
    ///
    /// Finding 1 (public-API budget gap): `budget` is caller-supplied and,
    /// unlike `auto_pin`'s `remaining` (always threaded down from
    /// `effective_pin_budget()`), cannot be trusted to respect the shared
    /// streaming budget on its own. A library caller passing a `budget`
    /// larger than what the store can actually afford must not be able to
    /// push `pinned_bytes` past `effective_pin_budget()` (and therefore past
    /// `budget_bytes` — `evict_to_budget` only ever shrinks the LRU
    /// `entries` tier, it can never claw back from `pinned`). So this method
    /// clamps its own effective budget to
    /// `effective_pin_budget() - <bytes already pinned>` regardless of what
    /// `budget` says, making it self-safe no matter who calls it or what
    /// they pass. When `config.budget_bytes` is `None` there is no shared
    /// budget to protect, so the caller-supplied `budget` stands alone (this
    /// case is otherwise unreachable in practice: `validate_budget` rejects
    /// `Lru` mode without a `budget_bytes`).
    pub fn pin_experts(&self, keys: &[(usize, usize)], budget: u64) -> Result<u64, String> {
        if self.config.cache == CacheMode::ViewOnly {
            return Err("pinning requires the LRU cache".to_string());
        }

        // The tier's absolute cap, computed once up front (it takes the
        // `layers` lock, which is never nested inside the cache lock) and
        // re-checked under the re-lock below: a concurrent pin or repin grow
        // may fill the tier while this call's read is in flight.
        let pin_cap = self
            .config
            .budget_bytes
            .map(|_| self.effective_pin_budget());
        let budget = match pin_cap {
            Some(pin_cap) => {
                let already_pinned = {
                    let cache = self.cache.lock().unwrap_or_else(|p| p.into_inner());
                    cache.stats.pinned_bytes
                };
                budget.min(pin_cap.saturating_sub(already_pinned))
            }
            None => budget,
        };

        let mut total_pinned = 0u64;
        for &(layer_idx, e) in keys {
            let specs = {
                let layers = self.layers.read().unwrap_or_else(|p| p.into_inner());
                match layers.get(&layer_idx) {
                    Some(s) => Arc::clone(s),
                    None => {
                        tracing::warn!(
                            "pin_experts: no experts registered for layer \
                             {layer_idx}, skipping"
                        );
                        continue;
                    }
                }
            };
            let Some(spec) = specs.get(e) else {
                tracing::warn!(
                    "pin_experts: expert {e} out of range in layer {layer_idx}, \
                     skipping"
                );
                continue;
            };

            // Cheap pre-check: skip already-pinned keys without
            // materializing (avoids wasted I/O on the common re-pin path).
            {
                let cache = self.cache.lock().unwrap_or_else(|p| p.into_inner());
                if cache.pinned.contains_key(&(layer_idx, e)) {
                    continue;
                }
            }

            // Finding 3(a): estimate the expert's byte footprint from the
            // spec's on-disk lengths BEFORE materializing (a full gate+up+
            // down disk read + requant) and check it against the remaining
            // budget first. Under requant the post-quantization resident
            // size is smaller than this on-disk estimate, so using the
            // disk size here is a safe upper bound for the budget gate —
            // it never lets more bytes through than actually fit, it can
            // only be conservative. Skip (don't fetch) an expert that can't
            // possibly fit rather than reading hundreds of GB off disk only
            // to discard it.
            // Admission must weigh what the cache will HOLD, not what it
            // reads: an NVFP4 expert's payload is a quarter of the BF16
            // tensor it materializes into, and `entry.bytes` charged below
            // is the materialized size.
            let resident_bytes = spec
                .gate
                .resident_bytes()
                .saturating_add(spec.up.resident_bytes())
                .saturating_add(spec.down.resident_bytes()) as u64;
            let disk_bytes = spec
                .gate
                .len
                .saturating_add(spec.up.len)
                .saturating_add(spec.down.len) as u64;
            if total_pinned + resident_bytes > budget {
                continue;
            }

            let key = (layer_idx, e);
            let mut claims = InflightClaims::new(&self.cache);
            let (entry, own_read) = self.read_for_pin(key, spec, &mut claims)?;
            let entry_bytes = entry.bytes as u64;

            let mut cache = self.cache.lock().unwrap_or_else(|p| p.into_inner());
            // Decline if a concurrent pin installed this key meanwhile (keep
            // the winner), or if concurrent pins / a repin grow filled the
            // tier so this one no longer fits under the cap (or the caller's
            // `budget`).
            let fits_cap = pin_cap
                .is_none_or(|cap| cache.stats.pinned_bytes.saturating_add(entry_bytes) <= cap);
            let installing = !cache.pinned.contains_key(&key)
                && fits_cap
                && total_pinned.saturating_add(entry_bytes) <= budget;
            settle_pin_read(
                &mut cache,
                &mut claims,
                key,
                &entry,
                own_read,
                disk_bytes,
                installing,
            );
            if !installing {
                continue;
            }
            // Pinned tier wins: if this key is a plain LRU entry already,
            // transfer its resident-byte accounting so it's never double
            // counted between `resident_bytes` and `pinned_bytes`.
            cache.take_lru_entry_for_pin(key, &entry);
            cache.stats.pinned_bytes += entry_bytes;
            cache.pinned.insert(key, entry);
            total_pinned += entry_bytes;
            // Finding 1 (shared budget): pinning may have pushed
            // resident+pinned over budget_bytes; shrink the LRU tier to
            // compensate so the total never exceeds the user's stated
            // budget.
            if let Some(b) = self.config.budget_bytes {
                // Drain reclaimable `evicted_pending` bytes first so the
                // eviction measures against the live total, not a stale one.
                cache.drain_reclaimed();
                cache.evict_to_budget(b);
            }
        }
        Ok(total_pinned)
    }

    /// Fetch the requested experts, in request order (spec §1: the only
    /// API the forward pass uses).
    ///
    /// The `layers` lock is held only long enough to clone out this layer's
    /// `Arc<Vec<ExpertSpec>>` — it is never held across a fetch, so
    /// concurrent `get_many` calls (even for the same layer) don't
    /// serialize on it.
    pub fn get_many(
        &self,
        layer_idx: usize,
        expert_ids: &[usize],
    ) -> Result<Vec<Arc<CachedExpert>>, String> {
        self.get_many_inner(layer_idx, expert_ids, true, Ready::Nothing)
    }

    /// Speculative (MTP-draft) fetch: identical to [`Self::get_many`] but does
    /// not accumulate routing heat (phase 7). See the wrapper
    /// [`ExpertStore::get_many_speculative`] for the rationale.
    pub fn get_many_speculative(
        &self,
        layer_idx: usize,
        expert_ids: &[usize],
    ) -> Result<Vec<Arc<CachedExpert>>, String> {
        self.get_many_inner(layer_idx, expert_ids, false, Ready::Nothing)
    }

    /// `record_heat` is `false` for speculative (MTP-draft) fetches, which
    /// warm the cache but must not enter the learned usage profile (phase 7).
    ///
    /// POLARITY: this is the one place the flag inverts. Callers above the
    /// store thread a `speculative: bool` (true = draft = suppress heat);
    /// the two wrappers flip it here — `get_many` passes `record_heat = true`,
    /// `get_many_speculative` passes `false`, i.e. `record_heat == !speculative`.
    /// Keep the flip contained to these wrappers: do NOT rename this param to
    /// `speculative` or thread `speculative` down into `get_many_lru`, or the
    /// heat gate below silently inverts and every draft starts polluting the
    /// usage profile — the exact bug phase 7 exists to prevent.
    ///
    /// `on_ready`: see [`ExpertStore::get_many_with`].
    fn get_many_inner(
        &self,
        layer_idx: usize,
        expert_ids: &[usize],
        record_heat: bool,
        ready: Ready<'_>,
    ) -> Result<Vec<Arc<CachedExpert>>, String> {
        let specs = {
            let layers = self.layers.read().unwrap_or_else(|p| p.into_inner());
            layers
                .get(&layer_idx)
                .cloned()
                .ok_or_else(|| format!("no experts registered for layer {layer_idx}"))?
        };
        // Validate ids up front so we fail before doing any cache work.
        for &e in expert_ids {
            if specs.get(e).is_none() {
                return Err(format!("expert {e} out of range in layer {layer_idx}"));
            }
        }

        if self.config.cache == CacheMode::ViewOnly {
            // `pin_experts` errors out in ViewOnly mode (views own nothing;
            // there is no owned-buffer tier to pin into), so `pinned` is
            // always empty here in practice. Still consult it first, for
            // structural consistency with `get_many_lru` — if a pinned
            // entry were ever present it must win and count as a
            // (non-miss) hit rather than a re-materialized view.
            let materialized: Vec<Arc<CachedExpert>> = expert_ids
                .iter()
                .map(|&e| self.materialize_view(&specs[e]))
                .collect::<Result<_, _>>()?;
            let mut cache = self.cache.lock().unwrap_or_else(|p| p.into_inner());
            let mut out = Vec::with_capacity(expert_ids.len());
            for (&e, view) in expert_ids.iter().zip(materialized) {
                let key = (layer_idx, e);
                if let Some(pinned) = cache.pinned.get(&key).map(Arc::clone) {
                    cache.stats.hits += 1;
                    cache.stats.pin_hits += 1;
                    if self.learning_active && record_heat {
                        *cache.heats.entry(key).or_insert(0.0) += 1.0;
                    }
                    out.push(pinned);
                    continue;
                }
                // Every non-pinned ViewOnly access is a disk-backed (mmap)
                // fetch: there is no cache to hit, so each materialized
                // expert counts as a miss (see StoreStats doc comment).
                let spec = &specs[e];
                cache.stats.misses += 1;
                cache.stats.bytes_read += spec
                    .gate
                    .len
                    .saturating_add(spec.up.len)
                    .saturating_add(spec.down.len) as u64;
                if self.learning_active && record_heat {
                    *cache.heats.entry(key).or_insert(0.0) += 1.0;
                }
                out.push(view);
            }
            drop(cache);
            // Views are zero-copy, so there is no I/O to overlap; just hand
            // every position out.
            deliver_all(&out, ready)?;
            return Ok(out);
        }

        self.get_many_lru(layer_idx, &specs, expert_ids, record_heat, ready)
    }

    /// LRU cache path (1b): owned-buffer entries, budget-accounted, with
    /// bounded-parallel miss fetching (spec §1). `record_heat` is `false` for
    /// speculative (MTP-draft) fetches (phase 7).
    fn get_many_lru(
        &self,
        layer_idx: usize,
        specs: &[ExpertSpec],
        expert_ids: &[usize],
        record_heat: bool,
        ready: Ready<'_>,
    ) -> Result<Vec<Arc<CachedExpert>>, String> {
        // Look up what's already resident; collect misses (dedup'd for the
        // fetch, but results are assembled in full request order below,
        // including duplicates). Drain + classify share ONE lock guard —
        // there is no fetch work between them, so merging avoids an extra
        // lock/unlock round trip on every call.
        let mut results: Vec<Option<Arc<CachedExpert>>> = vec![None; expert_ids.len()];
        let mut miss_keys: Vec<(usize, usize)> = Vec::with_capacity(expert_ids.len());
        // Keys someone else is already reading; we subscribe instead of
        // reading them again.
        let mut awaited: Vec<(usize, usize)> = Vec::new();
        let mut claims = InflightClaims::new(&self.cache);
        // Created on the first miss/subscription only: an all-hit lookup
        // (the common case) never allocates a channel.
        let mut chan: Option<(
            std::sync::mpsc::Sender<Landed>,
            std::sync::mpsc::Receiver<Landed>,
        )> = None;
        {
            let mut cache = self.cache.lock().unwrap_or_else(|p| p.into_inner());
            // Drain any evicted-but-referenced entries whose last external
            // Arc has since dropped — reclaims are observable at the top of
            // each get_many call (implementation note).
            cache.drain_reclaimed();
            // Eviction skips entries callers still hold, so the cache can be
            // left over budget until they drop them; settle that now, before
            // this call's own results are held.
            if let Some(budget) = self.config.budget_bytes
                && cache.stats.resident_bytes + cache.stats.pinned_bytes > budget
            {
                cache.evict_to_budget(budget);
            }
            for (i, &e) in expert_ids.iter().enumerate() {
                let key = (layer_idx, e);
                if let Some(pinned) = cache.pinned.get(&key).map(Arc::clone) {
                    // Pinned tier wins and is consulted first: a pinned hit
                    // counts as an ordinary hit (plus `pin_hits`) and bumps
                    // heat, but — since pinned entries structurally never
                    // live in `entries` — never touches LRU recency.
                    cache.stats.hits += 1;
                    cache.stats.pin_hits += 1;
                    if self.learning_active && record_heat {
                        *cache.heats.entry(key).or_insert(0.0) += 1.0;
                    }
                    results[i] = Some(pinned);
                } else if let Some(entry) = cache.entries.get(&key).map(|ce| Arc::clone(&ce.expert))
                {
                    cache.stats.hits += 1;
                    // First demand access of a prefetched entry: overlay a
                    // prefetch_hit (still counts as an ordinary hit above).
                    let first_use_of_prefetch = cache.prefetched.remove(&key);
                    if first_use_of_prefetch {
                        cache.stats.prefetch_hits += 1;
                    }
                    // A duplicate id in this request is one recency access
                    // (as on the miss path): touch on its first position
                    // only, so a prefetched entry's first use cannot also
                    // promote it within the same call.
                    if !expert_ids[..i].contains(&e) {
                        cache.touch(key, !first_use_of_prefetch);
                    }
                    if self.learning_active && record_heat {
                        *cache.heats.entry(key).or_insert(0.0) += 1.0;
                    }
                    results[i] = Some(entry);
                } else if miss_keys.contains(&key) || awaited.contains(&key) {
                    // Duplicate id in this request: served by the one fetch,
                    // and counted (one access per position) when it lands.
                } else {
                    match cache.inflight.get_mut(&key) {
                        Some(Inflight::Reading(waiters)) => {
                            // Someone is reading it: wait for that read.
                            let tx = &chan.get_or_insert_with(std::sync::mpsc::channel).0;
                            waiters.push(Waiter {
                                tx: tx.clone(),
                                inserts: true,
                            });
                            awaited.push(key);
                        }
                        Some(Inflight::Landed(entry)) => {
                            // Read and handed out, not yet inserted: take
                            // that copy as a wait (no second read).
                            let entry = Arc::clone(entry);
                            let tx = &chan.get_or_insert_with(std::sync::mpsc::channel).0;
                            // Our own receiver is alive (we hold it), so
                            // this cannot fail.
                            let _ = tx.send((key, Ok(entry), true));
                            awaited.push(key);
                        }
                        None => {
                            cache.inflight.insert(key, Inflight::Reading(Vec::new()));
                            claims.keys.push(key);
                            miss_keys.push(key);
                        }
                    }
                }
            }
        }

        // Sort ascending by expert index for kernel readahead-friendly
        // sequential mmap access; assembly below is position-based (via
        // `expert_ids`), so this reordering doesn't affect output order.
        miss_keys.sort_unstable_by_key(|&(_, e)| e);

        // Fetch misses in parallel via rayon, bounded by io_threads, OUTSIDE
        // the lock. A panic inside any chunk (or inside `on_ready`) is mapped
        // to an `Err` by `catch_fetch_panic`, so a panicking fetch degrades to
        // an error return rather than poisoning the whole process (the cache
        // lock is unaffected since it's not held here).
        //
        // With `on_ready`, the already-resident positions are handed out on
        // one side of a `rayon::join` while the misses are read on the other,
        // and each miss is handed out the moment ITS read lands: the caller's
        // compute overlaps the remaining I/O.
        // `(key, outcome, awaited)`: `awaited` = someone else performed the
        // read and we subscribed to it (see `Landed`).
        type FetchResult = Landed;
        let positions_of = |e: usize| {
            expert_ids
                .iter()
                .enumerate()
                .filter(move |&(_, &id)| id == e)
                .map(|(i, _)| i)
        };
        if miss_keys.is_empty() && awaited.is_empty() {
            // Everything was resident: no I/O to overlap, so skip the I/O
            // scope / channel machinery entirely (it costs tens of
            // microseconds per call — a large share of an all-hit lookup).
            drop(claims);
            let results: Vec<Arc<CachedExpert>> = results
                .into_iter()
                .map(|r| r.expect("no misses and no awaited reads: every position resolved"))
                .collect();
            deliver_all(&results, ready)?;
            return Ok(results);
        }
        let mut ready = ready;
        let mut serial_err: Option<String> = None;
        let mut fetch_err: Option<String> = None;
        let (tx, rx) = chan.unwrap_or_else(std::sync::mpsc::channel);
        // Collected OUTSIDE the panic boundary: if a caller's `on_ready`
        // panics, the reads that already landed are still inserted and
        // accounted below before the panic is returned as an error.
        let mut fetched: Vec<FetchResult> = Vec::with_capacity(miss_keys.len() + awaited.len());
        let run = catch_fetch_panic(|| {
            let expected = miss_keys.len() + awaited.len();
            // Two in-place scopes, neither of which moves this body to
            // another thread: `cs` (the caller's current rayon pool — the
            // global pool when called off-pool) for parallel compute
            // callbacks, `io` (I/O pool) for the reads. The receive loop
            // runs here, on the calling thread, which is what lets a
            // `Ready::Serial` callback hold non-`Send` `&mut` state.
            // Without an I/O pool, reads are queued here and performed
            // inline by the receive loop below, one at a time, each one's
            // claim resolved as soon as it lands (see `io_scope`).
            let inline_reads = std::cell::RefCell::new(std::collections::VecDeque::new());
            rayon::in_place_scope(|cs| {
                io_scope(self.io_pool.as_ref(), |io| {
                    // One expert read; a panicking read is caught and
                    // returned as an error.
                    let read = |key: (usize, usize)| {
                        catch_fetch_panic(|| self.materialize_owned(&specs[key.1])).and_then(|r| r)
                    };
                    // Issue a read: on the I/O pool, where it ALWAYS sends
                    // exactly one message, which the counted receive loop
                    // relies on — or, with no pool, onto `inline_reads`,
                    // which the receive loop drains, yielding exactly one
                    // result per queued key.
                    let spawn_read = |key: (usize, usize)| match io {
                        Some(io) => {
                            let tx = tx.clone();
                            io.spawn(move |_| {
                                let res = read(key);
                                // The receiver lives until every expected
                                // message has arrived, so this cannot fail.
                                let _ = tx.send((key, res, false));
                            });
                        }
                        None => inline_reads.borrow_mut().push_back(key),
                    };
                    for &key in &miss_keys {
                        spawn_read(key);
                    }
                    // Resident experts are handed out at once, while the
                    // misses' reads are in flight.
                    for (i, r) in results.iter().enumerate() {
                        if let Some(entry) = r {
                            deliver(&mut ready, &mut serial_err, cs, i, entry);
                        }
                    }
                    let mut remaining = expected;
                    while remaining > 0 {
                        // Messages that already arrived first, then a
                        // pending inline read (no I/O pool), and only then a
                        // blocking receive — which therefore never waits on
                        // a read of our own that has not been performed.
                        // We hold a `tx` ourselves, so the channel never
                        // disconnects; every expected message is guaranteed
                        // by `spawn_read` and `InflightClaims`.
                        let arrived = rx.try_recv().ok();
                        let (key, res, was_awaited) = if let Some(msg) = arrived {
                            msg
                        } else {
                            let pending = inline_reads.borrow_mut().pop_front();
                            if let Some(key) = pending {
                                (key, read(key), false)
                            } else {
                                let Ok(msg) = rx.recv() else {
                                    break;
                                };
                                msg
                            }
                        };
                        remaining -= 1;
                        if was_awaited && res.is_err() {
                            // The read we subscribed to failed or was
                            // abandoned: read it ourselves — claiming it
                            // first, so a third fetch arriving meanwhile
                            // waits on our read instead of reading the same
                            // bytes again (or, if one already claimed it,
                            // wait on that read instead).
                            remaining += 1;
                            let mut cache = self.cache.lock().unwrap_or_else(|p| p.into_inner());
                            // Made resident meanwhile (a later fetch or
                            // prefetch read and inserted it, or a pin
                            // installed it)? Serve that copy as a read we
                            // waited on — no second read, so no
                            // `bytes_read`; the re-lock below counts it a hit
                            // (pinned or LRU) like any awaited copy.
                            let resident = cache
                                .pinned
                                .get(&key)
                                .or_else(|| cache.entries.get(&key).map(|ce| &ce.expert))
                                .map(Arc::clone);
                            if let Some(entry) = resident {
                                let _ = tx.send((key, Ok(entry), true));
                                continue;
                            }
                            match cache.inflight.get_mut(&key) {
                                Some(Inflight::Reading(waiters)) => waiters.push(Waiter {
                                    tx: tx.clone(),
                                    inserts: true,
                                }),
                                Some(Inflight::Landed(entry)) => {
                                    let _ = tx.send((key, Ok(Arc::clone(entry)), true));
                                }
                                None => {
                                    cache.inflight.insert(key, Inflight::Reading(Vec::new()));
                                    claims.keys.push(key);
                                    drop(cache);
                                    spawn_read(key);
                                }
                            }
                            continue;
                        }
                        if !was_awaited {
                            // Wake anyone who subscribed to OUR read now,
                            // not after this whole call finishes — two
                            // concurrent fetches each waiting on the other's
                            // key must not deadlock.
                            claims.resolve(key, &res);
                        }
                        // Record the read BEFORE handing it out, so the
                        // re-lock below accounts and inserts it whatever the
                        // callback does.
                        let landed = res.as_ref().ok().map(Arc::clone);
                        fetched.push((key, res, was_awaited));
                        if let Some(entry) = landed {
                            for i in positions_of(key.1) {
                                deliver(&mut ready, &mut serial_err, cs, i, &entry);
                            }
                        }
                    }
                });
            });
        });
        drop(claims);

        // Re-lock, insert fetched entries (first inserter wins on a race),
        // then evict down to budget.
        {
            let mut cache = self.cache.lock().unwrap_or_else(|p| p.into_inner());
            for (key, res, awaited) in fetched {
                // Every position of `key` in this request is served by this
                // one read (the classify loop folds duplicate ids into it),
                // and each position is an access, as on the hit path: the
                // read itself is one miss if WE did it — every other
                // position a hit, as if they had been requested one after
                // the other — and every position of a read we only waited on
                // is a hit (and an `inflight_waits`). `bytes_read` is charged
                // once per read, whatever the duplicates.
                let n = positions_of(key.1).count() as u64;
                // A failed read is returned only after every successful one
                // has been inserted AND the cache evicted back under budget;
                // returning straight out of this loop left the earlier
                // inserts over budget until the next call.
                let entry = match res {
                    Ok(entry) => entry,
                    Err(e) => {
                        // Still demand accesses that missed: keep
                        // `hits + misses` equal to the accesses made.
                        cache.stats.misses += n;
                        fetch_err.get_or_insert(e);
                        continue;
                    }
                };
                if awaited {
                    cache.stats.inflight_waits += n;
                }
                // Whatever branch below the result lands in, the key is
                // resident (pinned or in `entries`) once this iteration ends,
                // so a `Landed` marker for this very copy is retired — ours
                // (a demand owner's read) or the one a declining pin left for
                // us (see `settle_pin_read`). A marker for a different copy,
                // or a newer `Reading` claim, is someone else's.
                retire_landed(&mut cache, key, &entry);
                if !awaited {
                    // `bytes_read` accounts disk I/O, not resident footprint,
                    // and is charged to whoever performed the read — once,
                    // whichever branch below the result lands in. Under
                    // requant, `entry.bytes` is the post-quantization
                    // (smaller) cached size, but the fetch actually read the
                    // full on-disk (BF16/F16) tensor bytes, so use the spec's
                    // on-disk lengths; `resident_bytes`/eviction still track
                    // the (possibly quantized) `entry.bytes`.
                    let e = key.1;
                    let disk_bytes = specs[e]
                        .gate
                        .len
                        .saturating_add(specs[e].up.len)
                        .saturating_add(specs[e].down.len);
                    cache.stats.bytes_read += disk_bytes as u64;
                }
                // `(misses, hits)` for this key's `n` positions: one miss for
                // a read we did ourselves, the rest hits.
                let own_counts = (1, n - 1);
                if self.learning_active && record_heat {
                    *cache.heats.entry(key).or_insert(0.0) += n as f32;
                }
                let served = if let Some(pinned) = cache.pinned.get(&key).map(Arc::clone) {
                    // Raced with a concurrent `pin_experts` that installed
                    // this key into the pinned tier while our fetch was in
                    // flight: the pinned copy wins and our redundant copy is
                    // discarded (not stored, not double-accounted). If WE did
                    // the read it is still our miss (its `bytes_read` was
                    // charged above); a read we only waited on is a pinned
                    // hit, as is every duplicate position.
                    let (misses, hits) = if awaited { (0, n) } else { own_counts };
                    cache.stats.misses += misses;
                    cache.stats.hits += hits;
                    cache.stats.pin_hits += hits;
                    pinned
                } else if let Some(existing) =
                    cache.entries.get(&key).map(|ce| Arc::clone(&ce.expert))
                {
                    // Already resident. Three cases:
                    // - `own_read`: this IS the buffer we read, inserted by
                    //   a demand fetch that waited on our read and re-locked
                    //   first. We still did the disk read, so it is our
                    //   miss — attribution must not depend on which of the
                    //   two re-locks first.
                    // - `awaited`: someone else's read we waited on (they
                    //   inserted first, e.g. the prefetch pool) — a hit.
                    // - neither: we read our own copy, but a different copy of
                    //   the same expert got in first (a racing fetch or
                    //   prefetch read it independently, or a held copy came
                    //   back from `evicted_pending`). Our copy is dropped,
                    //   nothing double-accounted — and we still did a disk
                    //   read (charged above), so it is still our miss, as in
                    //   the pinned branch.
                    // Only the last may promote (the resident copy is being
                    // used again); the first two are one disk read of a cold
                    // expert. A prefetched entry's first demand use overlays
                    // a prefetch_hit, as in the classify loop.
                    let own_read = !awaited && Arc::ptr_eq(&existing, &entry);
                    let first_use_of_prefetch = !own_read && cache.prefetched.remove(&key);
                    let (misses, hits) = if awaited { (0, n) } else { own_counts };
                    cache.stats.misses += misses;
                    cache.stats.hits += hits;
                    if first_use_of_prefetch {
                        cache.stats.prefetch_hits += 1;
                    }
                    cache.touch(key, !first_use_of_prefetch && !awaited && !own_read);
                    existing
                } else {
                    // Not resident. Our own read is our miss; a read we only
                    // waited on is a hit (its owner counts the miss, or the
                    // prefetch pool its load), whichever of us inserts.
                    let (misses, hits) = if awaited { (0, n) } else { own_counts };
                    cache.stats.misses += misses;
                    cache.stats.hits += hits;
                    // An awaited read may hand us an `Arc` that already left
                    // the cache while held — unpinned by a repin swap, or
                    // moved out by a pin transfer — and so sits in
                    // `evicted_pending` with its bytes still counted
                    // (`evict_to_budget` never evicts a held entry).
                    // Re-inserting it transfers that accounting back instead
                    // of counting the same buffer twice — which would also
                    // keep its strong count above 1 forever and leak the
                    // bytes out of every future reclaim.
                    if let Some(pos) = cache
                        .evicted_pending
                        .iter()
                        .position(|p| Arc::ptr_eq(p, &entry))
                    {
                        cache.evicted_pending.swap_remove(pos);
                    } else {
                        cache.stats.resident_bytes += entry.bytes as u64;
                    }
                    cache.insert_entry(key, Arc::clone(&entry));
                    entry
                };
                for i in positions_of(key.1) {
                    results[i] = Some(Arc::clone(&served));
                }
            }
            if let Some(budget) = self.config.budget_bytes {
                // Holders may have dropped evicted buffers while this fetch
                // read from disk; reclaim them first, or their stale bytes
                // make eviction drop live entries that would have fit.
                cache.drain_reclaimed();
                cache.evict_to_budget(budget);
            }
        }
        // A panicking `on_ready` is reported only now, after every read
        // that landed was inserted and accounted.
        run?;
        if let Some(e) = fetch_err {
            return Err(e);
        }

        // A serial callback's error is returned only now, after the fetched
        // experts were accounted and inserted like any other fetch's.
        if let Some(e) = serial_err {
            return Err(e);
        }
        results
            .into_iter()
            .map(|r| {
                r.ok_or_else(|| {
                    "internal error: expert id did not resolve to a cache entry".to_string()
                })
            })
            .collect()
    }

    /// LRU (1b): owned buffer, copied out of the mmap once and cached.
    /// When `config.requant == Some(Q8_0)`, best-effort requantizes each
    /// BF16/F16 tensor whose element count is 32-aligned down to Q8_0 on the
    /// way into the cache (spec Task 7). Tensors that don't qualify (F32,
    /// already-quantized dtypes, or non-32-aligned numel) fall through to a
    /// raw copy — requant never fails a fetch.
    fn materialize_owned(&self, spec: &ExpertSpec) -> Result<Arc<CachedExpert>, String> {
        self.materialize_owned_on(spec, self.io_pool.as_ref())
    }

    /// One owned (copied-out, possibly dequantized/requantized) tensor,
    /// read in `piece`-byte parallel pieces (`usize::MAX`: whole, on this
    /// thread, no rayon).
    fn owned_tensor(&self, ts: &TensorSpec, piece: usize) -> Result<Tensor, String> {
        let bytes = self.source.read_owned_split(ts, piece)?;
        let bytes = self.dequantize_nvfp4(ts, bytes)?;
        let (data, dtype) = self.maybe_requant(ts, bytes);
        let mut t = Tensor::new(data, ts.shape.clone(), dtype)
            .map_err(|e| format!("owned tensor for {}: {e}", ts.name))?;
        t.set_name(ts.name.clone());
        Ok(t)
    }

    /// `materialize_owned`, choosing which pool the reads run on (each
    /// projection split into parallel pieces there). `get_many` and pin
    /// fetches use the demand `io_pool`; background prefetch passes
    /// `prefetch_io_pool`, so a speculative read never occupies a thread a
    /// demand read is waiting for.
    fn materialize_owned_on(
        &self,
        spec: &ExpertSpec,
        pool: Option<&rayon::ThreadPool>,
    ) -> Result<Arc<CachedExpert>, String> {
        // Without a pool, read each projection whole on this thread: a
        // split read is a rayon `par_chunks` job, and a `get_many` called
        // from a rayon worker that waits inside it can steal another task
        // that subscribes to a key this frame has claimed but not yet read —
        // a wait only this (now buried) frame could end.
        let piece = match pool {
            Some(_) => crate::io::PARALLEL_READ_PIECE,
            None => usize::MAX,
        };
        let mk = |ts: &TensorSpec| -> Result<Tensor, String> { self.owned_tensor(ts, piece) };
        // `install` is a no-op hop when already on the I/O pool, as from
        // `get_many_lru`; pin/repin callers arrive from elsewhere. From a
        // worker of ANOTHER rayon pool, `install` would have that worker run
        // other jobs of its own pool while it waits — and a pin read is made
        // while holding the key's in-flight claim, so a stolen `get_many`
        // of that key would wait forever on the frame beneath it. Such a
        // caller hands the `install` to a plain scoped thread instead, which
        // just blocks. If the OS refuses that thread, the read falls back to
        // whole projections on this thread (no rayon at all, exactly the
        // no-pool path below), which is safe with the claim held. Without a
        // pool (its threads could not be spawned) the read runs right here.
        let (gate_proj, up_proj, down_proj) = match pool {
            Some(pool)
                if rayon::current_thread_index().is_some()
                    && pool.current_thread_index().is_none() =>
            {
                std::thread::scope(|s| {
                    let spawned = std::thread::Builder::new()
                        .name("expert-pin-read".to_string())
                        .spawn_scoped(s, || pool.install(|| fetch_ordered(spec, mk)));
                    match spawned {
                        Ok(handle) => handle.join().map_err(|e| {
                            let msg = e
                                .downcast_ref::<&str>()
                                .copied()
                                .or_else(|| e.downcast_ref::<String>().map(String::as_str));
                            match msg {
                                Some(m) => format!("expert read thread panicked: {m}"),
                                None => "expert read thread panicked".to_string(),
                            }
                        })?,
                        Err(err) => {
                            tracing::warn!(
                                "streaming: could not spawn an expert read thread ({err}); \
                                 reading whole projections on the calling thread"
                            );
                            let whole = |ts: &TensorSpec| -> Result<Tensor, String> {
                                self.owned_tensor(ts, usize::MAX)
                            };
                            fetch_ordered(spec, whole)
                        }
                    }
                })?
            }
            Some(pool) => pool.install(|| fetch_ordered(spec, mk))?,
            None => fetch_ordered(spec, mk)?,
        };
        let bytes = gate_proj.data().len() + up_proj.data().len() + down_proj.data().len();
        Ok(Arc::new(CachedExpert {
            expert: MoeExpert {
                gate_proj,
                up_proj,
                down_proj,
                use_gelu: spec.use_gelu,
                swiglu_limit: spec.swiglu_limit,
            },
            bytes,
            _source: Arc::clone(&self.source),
        }))
    }

    /// Turn a packed NVFP4 payload into the BF16 bytes the spec's
    /// `dtype`/`shape` already promise; a pass-through for every other
    /// tensor.
    ///
    /// This runs BEFORE `maybe_requant`, which is the entire point of
    /// doing the dequantization here rather than refusing to stream NVFP4
    /// the way FP8 is refused: the bytes reaching `maybe_requant` are
    /// ordinary BF16 with a 32-aligned element count, so
    /// `--streaming-requant q8_0` applies to a streamed NVFP4 checkpoint
    /// exactly as it does to a BF16 one, and the cache holds Q8_0 rather
    /// than the 4x-larger BF16 expansion.
    ///
    /// The `_scale` companion is read from the mmap, not positionally: it
    /// is a few hundred KB against the payload's several MB, it is read on
    /// every refetch of the same expert so it stays hot in the page cache,
    /// and a second positional read would cost a syscall to save a page
    /// fault on bytes that are already resident.
    fn dequantize_nvfp4(&self, ts: &TensorSpec, packed: Vec<u8>) -> Result<Vec<u8>, String> {
        let Some(nvfp4) = ts.nvfp4.as_deref() else {
            return Ok(packed);
        };
        let scale_bytes = self.source.raw_bytes(
            nvfp4.scale_shard,
            nvfp4.scale_offset,
            nvfp4.scale_len,
            &format!("the NVFP4 block-scale companion of {}", ts.name),
        )?;
        crate::safetensors::nvfp4::dequantize_streamed(nvfp4, &ts.name, &packed, scale_bytes)
    }

    /// Best-effort requant dispatch for `materialize_owned`: returns the
    /// bytes to cache and the dtype to tag the tensor with. Raw copy (with
    /// the tensor's own dtype) unless requant is enabled, the tensor
    /// qualifies (BF16/F16, numel % 32 == 0, numel > 0), AND the decode
    /// actually succeeds (`requant_bf16_to_q8_0` can still return `None`
    /// for a byte length that doesn't match `numel`, e.g. odd-length data —
    /// that also falls through to the raw-copy warning path below).
    fn maybe_requant(&self, ts: &TensorSpec, bytes: Vec<u8>) -> (Vec<u8>, DType) {
        if self.config.requant == Some(RequantMode::Q8_0) {
            let numel: usize = ts.shape.iter().product();
            let is_f16 = ts.dtype == DType::F16;
            let is_bf16 = ts.dtype == DType::BF16;
            if (is_f16 || is_bf16)
                && numel > 0
                && numel.is_multiple_of(32)
                && let Some(q) = requant_bf16_to_q8_0(&bytes, is_f16)
            {
                return (q, DType::Q8_0);
            }
            if REQUANT_FALLBACK_WARNED
                .compare_exchange(false, true, Ordering::Relaxed, Ordering::Relaxed)
                .is_ok()
            {
                tracing::warn!(
                    "--streaming-requant q8_0 skipped tensor {} (dtype {:?}, \
                     numel {numel}); falling back to raw cache — requant only supports \
                     BF16/F16 tensors with a 32-aligned element count",
                    ts.name,
                    ts.dtype
                );
            }
        }
        (bytes, ts.dtype)
    }

    /// ViewOnly (1a): zero-copy tensors pointing into the mmap.
    fn materialize_view(&self, spec: &ExpertSpec) -> Result<Arc<CachedExpert>, String> {
        let mk = |ts: &TensorSpec| -> Result<Tensor, String> {
            if ts.nvfp4.is_some() {
                // Unreachable in practice: `SafeTensorsLoader::set_streaming`
                // upgrades ViewOnly to Lru for an NVFP4 checkpoint before
                // the store is built. Kept as an explicit refusal because
                // the alternative is a zero-copy "BF16" tensor pointing at
                // packed FP4 nibbles -- silently wrong output, not a crash.
                return Err(format!(
                    "cannot serve {} as a zero-copy view: NVFP4 payloads must be \
                     dequantized into an owned buffer (use --streaming-cache lru)",
                    ts.name
                ));
            }
            let bytes = self.source.bytes(ts)?;
            // SAFETY: `bytes` points into the mmap held by `self.source`;
            // CachedExpert carries an Arc to that source, so the view cannot
            // outlive the mapping.
            let storage = unsafe { TensorStorage::view(bytes.as_ptr(), bytes.len()) };
            let mut t = unsafe { Tensor::from_storage(storage, ts.shape.clone(), ts.dtype, 0) }
                .map_err(|e| format!("view tensor for {}: {e}", ts.name))?;
            t.set_name(ts.name.clone());
            Ok(t)
        };
        let (gate_proj, up_proj, down_proj) = fetch_ordered(spec, mk)?;
        Ok(Arc::new(CachedExpert {
            expert: MoeExpert {
                gate_proj,
                up_proj,
                down_proj,
                use_gelu: spec.use_gelu,
                swiglu_limit: spec.swiglu_limit,
            },
            bytes: 0,
            _source: Arc::clone(&self.source),
        }))
    }

    /// Background prefetch entry point (phase 4): materialize `(layer,
    /// expert)` and insert it into the LRU `entries` map WITHOUT recording a
    /// demand access. Called only from the loader pool's worker closure.
    ///
    /// Advisory throughout — never panics, never fails a generation:
    /// - an unregistered layer/expert (advisory request outran registration)
    ///   returns early;
    /// - a key already resident (LRU) or pinned returns early under the lock
    ///   (no double-fetch);
    /// - the materialize happens OUTSIDE the lock (real disk I/O), mirroring
    ///   `repin_grow`'s decision/materialize/re-verify discipline;
    /// - if the key is found resident at the re-lock, the freshly-
    ///   materialized Arc is dropped (waiters still get it) and only its disk
    ///   I/O is accounted: `bytes_read += disk_bytes`,
    ///   exactly as the demand path charges a redundant read it lost — the
    ///   bytes really were read — but no `prefetch_loads` (nothing was
    ///   installed) and no `resident_bytes`. This is a defensive guard: the
    ///   key's `Reading` claim is held throughout, so through the store's
    ///   own protocol nothing can make it resident meanwhile (a demand fetch
    ///   subscribes to the claim, a pin waits on it, another prefetch skips
    ///   it).
    ///
    /// On a fresh install: NO heat bump, NO `misses` bump (it was never a
    /// demand access); DO `prefetch_loads += 1`, `bytes_read += disk_bytes`
    /// (spec on-disk lengths, same as the demand path), `resident_bytes +=
    /// entry.bytes`, and add the key to `prefetched` so the first demand hit
    /// can count a `prefetch_hits`. The insert shares the SAME budget ceiling
    /// as demand entries and is immediately subject to `evict_to_budget`, so
    /// the shared-budget invariant `resident_bytes + pinned_bytes <=
    /// budget_bytes` still holds.
    fn fetch_and_insert_speculative(&self, layer_idx: usize, e: usize) {
        // Resolve the spec (advisory: bail if the layer/expert isn't
        // registered, e.g. a stale request that outran teardown).
        let specs = {
            let layers = self.layers.read().unwrap_or_else(|p| p.into_inner());
            match layers.get(&layer_idx) {
                Some(s) => Arc::clone(s),
                None => return,
            }
        };
        let Some(spec) = specs.get(e) else {
            return;
        };
        let key = (layer_idx, e);

        // Decision under the lock: skip if already resident or pinned so we
        // never double-fetch a key demand (or a prior prefetch) already
        // installed.
        //
        // A key already being read (by demand or another prefetch) is
        // skipped too; otherwise we claim it, so a demand miss that arrives
        // while this read is in flight waits for it instead of re-reading.
        //
        // A demand fetch waiting on this claim never queues behind the
        // demand pool's own work: speculative reads run on `prefetch_io_pool`
        // (whose `io_threads` workers match the loader pool's, so a claimed
        // read starts at once). They do share that pool's bandwidth with each
        // other — `read_vec_at_parallel` splits every read into pieces spread
        // over the same workers — so with several lookahead reads in flight,
        // a demand fetch waiting on one waits for its share of all of them.
        let mut claims = InflightClaims::new(&self.cache);
        {
            let mut cache = self.cache.lock().unwrap_or_else(|p| p.into_inner());
            if cache.entries.contains_key(&key)
                || cache.pinned.contains_key(&key)
                || cache.inflight.contains_key(&key)
            {
                return;
            }
            cache.inflight.insert(key, Inflight::Reading(Vec::new()));
            claims.keys.push(key);
        }

        // Materialize OUTSIDE the lock (real disk I/O + optional requant).
        let pool = self.prefetch_io_pool.as_ref().or(self.io_pool.as_ref());
        let entry = match self.materialize_owned_on(spec, pool) {
            Ok(entry) => entry,
            Err(err) => {
                // Speculative fetch is advisory: a bad expert re-predicted every
                // forward would spam the log unboundedly. Record the failure as
                // a silent counter instead (the DEMAND path keeps the loud,
                // surfaced error). Poison-recovered lock, held only for the bump.
                // Any demand fetch waiting on this read gets the error and
                // re-reads the expert itself.
                let mut cache = self.cache.lock().unwrap_or_else(|p| p.into_inner());
                cache.stats.prefetch_failures += 1;
                claims.resolve_locked(&mut cache, key, &Err(err));
                return;
            }
        };
        let disk_bytes = spec
            .gate
            .len
            .saturating_add(spec.up.len)
            .saturating_add(spec.down.len) as u64;

        // Re-lock, re-verify (a demand fetch or another prefetch may have
        // raced this key resident/pinned meanwhile), then install.
        let mut cache = self.cache.lock().unwrap_or_else(|p| p.into_inner());
        // `drain_reclaimed` is normally only run at the top of `get_many_lru`;
        // this path bypasses that, so without it `resident_bytes` can be
        // inflated by entries whose last external Arc already dropped, and
        // `evict_to_budget` below would over-evict against a stale budget
        // reading.
        cache.drain_reclaimed();
        if cache.entries.contains_key(&key) || cache.pinned.contains_key(&key) {
            // Defensive (our claim keeps the store's own paths from making
            // the key resident meanwhile): drop our redundant materialize;
            // waiters still get a valid copy. The disk read
            // happened, so it is charged to `bytes_read` (as the demand path
            // charges a redundant read), but nothing was installed, so it is
            // not a `prefetch_loads`.
            cache.stats.bytes_read += disk_bytes;
            claims.resolve_locked(&mut cache, key, &Ok(entry));
            return;
        }
        cache.stats.prefetch_loads += 1;
        cache.stats.bytes_read += disk_bytes;
        cache.stats.resident_bytes += entry.bytes as u64;
        cache.prefetched.insert(key);
        cache.insert_entry(key, Arc::clone(&entry));
        // Wake waiting demand fetches with the entry now in the cache (their
        // re-lock finds it resident and counts a prefetch hit).
        claims.resolve_locked(&mut cache, key, &Ok(entry));
        if let Some(budget) = self.config.budget_bytes {
            cache.evict_to_budget(budget);
        }
    }
}

/// Writes a GGUF holding fused gate/up/down expert tensors for ONE layer:
/// 2 experts, hidden=4, ffn=8, F32. Returns (dir, file, per-expert specs).
/// Shared by `store.rs` and `moe.rs` test modules (Task 5).
///
/// Per-expert f32 payload is deterministic: expert `e`'s values are
/// `(e * 1000 + i) as f32` for `i` in `0..hidden*ffn` — recompute inline if a
/// caller needs the raw data rather than specs.
#[cfg(test)]
pub(crate) fn test_fixture() -> (
    tempfile::TempDir,
    Arc<GgufFile>,
    Vec<super::spec::ExpertSpec>,
) {
    test_fixture_n(2)
}

/// Generalization of `test_fixture` allowing an arbitrary expert count, so
/// eviction tests (Task 6) can exercise more than 2 experts.
#[cfg(test)]
pub(crate) fn test_fixture_n(
    n_exp: usize,
) -> (
    tempfile::TempDir,
    Arc<GgufFile>,
    Vec<super::spec::ExpertSpec>,
) {
    test_fixture_sized(n_exp, 4, 8)
}

/// [`test_fixture_n`] with a chosen `hidden` × `ffn` projection shape (each
/// projection is `hidden * ffn` f32s), e.g. to make reads large enough to be
/// split into parallel pieces.
#[cfg(test)]
pub(crate) fn test_fixture_sized(
    n_exp: usize,
    hidden: usize,
    ffn: usize,
) -> (
    tempfile::TempDir,
    Arc<GgufFile>,
    Vec<super::spec::ExpertSpec>,
) {
    use crate::gguf::{GgmlType, GgufBuilder, TensorToWrite};

    let dir = tempfile::TempDir::new().unwrap();
    // Distinct recognizable values per expert.
    let expert_vals: Vec<Vec<f32>> = (0..n_exp)
        .map(|e| (0..hidden * ffn).map(|i| (e * 1000 + i) as f32).collect())
        .collect();
    let fused: Vec<f32> = expert_vals.concat();
    let fused_bytes: Vec<u8> = fused.iter().flat_map(|f| f.to_le_bytes()).collect();
    let down: Vec<f32> = fused.clone(); // reuse same payload, shape [ffn, hidden, n_exp]
    let down_bytes: Vec<u8> = down.iter().flat_map(|f| f.to_le_bytes()).collect();

    let mut b = GgufBuilder::new().version(3).architecture("llama");
    for name in ["blk.0.ffn_gate_exps.weight", "blk.0.ffn_up_exps.weight"] {
        b = b.tensor(TensorToWrite::new(
            name,
            vec![hidden as u64, ffn as u64, n_exp as u64],
            GgmlType::F32,
            fused_bytes.clone(),
        ));
    }
    b = b.tensor(TensorToWrite::new(
        "blk.0.ffn_down_exps.weight",
        vec![ffn as u64, hidden as u64, n_exp as u64],
        GgmlType::F32,
        down_bytes,
    ));
    b.write_to_file(dir.path().join("m.gguf")).unwrap();
    let f = Arc::new(GgufFile::open(dir.path().join("m.gguf")).unwrap());

    let gate = f.tensor_spec("blk.0.ffn_gate_exps.weight").unwrap();
    let up = f.tensor_spec("blk.0.ffn_up_exps.weight").unwrap();
    let down = f.tensor_spec("blk.0.ffn_down_exps.weight").unwrap();
    let specs = (0..n_exp)
        .map(|e| {
            super::spec::ExpertSpec::new(
                gate.expert_slice(e).unwrap(),
                up.expert_slice(e).unwrap(),
                down.expert_slice(e).unwrap(),
                false,
                0.0,
            )
        })
        .collect();

    (dir, f, specs)
}

/// Writes a SafeTensors fixture with 2 experts, each holding separate
/// (non-fused) gate/up/down BF16 tensors: gate/up on-disk shape `[4, 32]`
/// (128 elements, 32-aligned), down on-disk shape `[32, 4]` (also 128
/// elements). Used by the requant tests (Task 7), which need per-expert
/// tensors big enough to hold whole Q8_0 blocks.
#[cfg(test)]
pub(crate) fn safetensors_test_fixture() -> (
    tempfile::TempDir,
    Arc<crate::safetensors::ShardedSafeTensors>,
    Vec<super::spec::ExpertSpec>,
) {
    use crate::safetensors::SafeTensorsDtype;
    use crate::safetensors::reader::write_test_safetensors;

    let dir = tempfile::TempDir::new().unwrap();
    let n_exp = 2usize;

    let bf16_bytes = |seed: usize, numel: usize| -> Vec<u8> {
        (0..numel)
            .flat_map(|i| {
                let f = (seed * 1000 + i) as f32;
                let bits = (f.to_bits() >> 16) as u16; // truncate to BF16
                bits.to_le_bytes()
            })
            .collect()
    };

    let mut owned: Vec<(String, Vec<usize>, SafeTensorsDtype, Vec<u8>)> = Vec::new();
    for e in 0..n_exp {
        owned.push((
            format!("e{e}.gate"),
            vec![4, 32],
            SafeTensorsDtype::BF16,
            bf16_bytes(e, 128),
        ));
        owned.push((
            format!("e{e}.up"),
            vec![4, 32],
            SafeTensorsDtype::BF16,
            bf16_bytes(e, 128),
        ));
        owned.push((
            format!("e{e}.down"),
            vec![32, 4],
            SafeTensorsDtype::BF16,
            bf16_bytes(e, 128),
        ));
    }
    let refs: Vec<(&str, Vec<usize>, SafeTensorsDtype, Vec<u8>)> = owned
        .iter()
        .map(|(name, shape, dtype, data)| (name.as_str(), shape.clone(), *dtype, data.clone()))
        .collect();
    write_test_safetensors(dir.path(), &refs);

    let st = Arc::new(crate::safetensors::ShardedSafeTensors::open(dir.path()).unwrap());
    let specs = (0..n_exp)
        .map(|e| {
            super::spec::ExpertSpec::new(
                st.tensor_spec(&format!("e{e}.gate")).unwrap(),
                st.tensor_spec(&format!("e{e}.up")).unwrap(),
                st.tensor_spec(&format!("e{e}.down")).unwrap(),
                false,
                0.0,
            )
        })
        .collect();

    (dir, st, specs)
}

/// SafeTensors fixture whose experts are packed NVFP4 (`U8` E2M1 pairs plus
/// an F8_E4M3 `_scale` grid and an F32 `_scale_2`), built through the real
/// `nvfp4_tensor_spec` so the specs carry exactly the `Nvfp4Spec` the
/// loader would produce.
///
/// Every projection is `[out=4, in=16]`: one group of 16 per row, so the
/// packed payload is 32 bytes and the decoded BF16 tensor is 128 —
/// the 4x expansion the budget accounting has to charge for. Three
/// projections per expert make that 96 packed bytes against 384 resident.
#[cfg(test)]
pub(crate) fn nvfp4_test_fixture(
    n_exp: usize,
) -> (
    tempfile::TempDir,
    Arc<crate::safetensors::ShardedSafeTensors>,
    Vec<super::spec::ExpertSpec>,
) {
    use crate::safetensors::SafeTensorsDtype;
    use crate::safetensors::reader::write_test_safetensors;
    use crate::tensor::quant::fp8::FP8_E4M3_LUT;

    const ROWS: usize = 4;
    const COLS: usize = 16;
    const GROUP: usize = 16;

    let dir = tempfile::TempDir::new().unwrap();
    // A block scale of exactly 1.0 and a global scale of exactly 1.0 leave
    // the E2M1 code points untouched, so the decoded values are the LUT
    // entries themselves and a wrong nibble is visible as a wrong value.
    let scale_one = (0u8..=255)
        .find(|b| FP8_E4M3_LUT[*b as usize] == 1.0)
        .expect("E4M3 represents 1.0");

    let mut owned: Vec<(String, Vec<usize>, SafeTensorsDtype, Vec<u8>)> = Vec::new();
    for e in 0..n_exp {
        for proj in ["gate", "up", "down"] {
            let base = format!("e{e}.{proj}.weight");
            // Distinct per (expert, projection) so a mis-addressed fetch
            // returns visibly wrong values rather than a plausible copy.
            let tag = (e as u8).wrapping_mul(3) + proj.len() as u8;
            let packed: Vec<u8> = (0..ROWS * COLS / 2)
                .map(|i| ((i as u8).wrapping_add(tag)) & 0x77)
                .collect();
            owned.push((
                format!("{base}{}", crate::safetensors::nvfp4::BLOCK_SCALE_SUFFIX),
                vec![ROWS, COLS / GROUP],
                SafeTensorsDtype::F8E4M3,
                vec![scale_one; ROWS * COLS / GROUP],
            ));
            owned.push((
                format!("{base}{}", crate::safetensors::nvfp4::GLOBAL_SCALE_SUFFIX),
                vec![],
                SafeTensorsDtype::F32,
                1.0f32.to_le_bytes().to_vec(),
            ));
            owned.push((base, vec![ROWS, COLS / 2], SafeTensorsDtype::U8, packed));
        }
    }
    let refs: Vec<(&str, Vec<usize>, SafeTensorsDtype, Vec<u8>)> = owned
        .iter()
        .map(|(name, shape, dtype, data)| (name.as_str(), shape.clone(), *dtype, data.clone()))
        .collect();
    write_test_safetensors(dir.path(), &refs);

    let st = Arc::new(crate::safetensors::ShardedSafeTensors::open(dir.path()).unwrap());
    let spec_for = |name: &str| {
        crate::safetensors::nvfp4::nvfp4_tensor_spec(&st, name, GROUP)
            .expect("the fixture's companions are well formed")
            .expect("the fixture's weights are packed NVFP4")
    };
    let specs = (0..n_exp)
        .map(|e| {
            super::spec::ExpertSpec::new(
                spec_for(&format!("e{e}.gate.weight")),
                spec_for(&format!("e{e}.up.weight")),
                spec_for(&format!("e{e}.down.weight")),
                false,
                0.0,
            )
        })
        .collect();

    (dir, st, specs)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::streaming::{CacheMode, StreamingConfig};

    #[test]
    fn view_mode_returns_correct_expert_bytes() {
        let (_dir, f, specs) = test_fixture();
        let hidden = 4usize;
        let ffn = 8usize;
        let expert_vals: Vec<Vec<f32>> = (0..2)
            .map(|e| (0..hidden * ffn).map(|i| (e * 1000 + i) as f32).collect())
            .collect();
        let source = Arc::new(WeightSource::Gguf(f));
        let store = ExpertStore::new(
            source,
            StreamingConfig {
                enabled: true,
                cache: CacheMode::ViewOnly,
                ..Default::default()
            },
        );
        store.register_layer(0, specs);

        let got = store.get_many(0, &[1, 0]).unwrap();
        assert_eq!(got.len(), 2);
        // Order matches request order; bytes match the fixture's per-expert data.
        // The fixture reuses the same per-expert values for gate/up/down, so
        // all three projections should match `expert_vals` for their index.
        let e1_gate = got[0].expert.gate_proj.as_f32().unwrap();
        assert_eq!(e1_gate, expert_vals[1].as_slice());
        let e1_up = got[0].expert.up_proj.as_f32().unwrap();
        assert_eq!(e1_up, expert_vals[1].as_slice());
        let e1_down = got[0].expert.down_proj.as_f32().unwrap();
        assert_eq!(e1_down, expert_vals[1].as_slice());
        let e0_gate = got[1].expert.gate_proj.as_f32().unwrap();
        assert_eq!(e0_gate, expert_vals[0].as_slice());
        let e0_up = got[1].expert.up_proj.as_f32().unwrap();
        assert_eq!(e0_up, expert_vals[0].as_slice());
        let e0_down = got[1].expert.down_proj.as_f32().unwrap();
        assert_eq!(e0_down, expert_vals[0].as_slice());
        // Unknown layer / expert id -> Err, not panic.
        assert!(store.get_many(7, &[0]).is_err());
        assert!(store.get_many(0, &[5]).is_err());
    }

    #[test]
    fn lru_hits_misses_and_eviction() {
        let (_dir, f, specs) = test_fixture_n(4);
        let per_expert_bytes: usize = specs[0].gate.len + specs[0].up.len + specs[0].down.len;
        let source = Arc::new(WeightSource::Gguf(f));
        // Budget fits exactly 2 experts.
        let store = ExpertStore::new(
            source,
            StreamingConfig {
                enabled: true,
                cache: CacheMode::Lru,
                budget_bytes: Some((per_expert_bytes * 2) as u64),
                ..Default::default()
            },
        );
        store.register_layer(0, specs);

        let a = store.get_many(0, &[0, 1]).unwrap(); // 2 misses
        drop(a);
        let s = store.stats();
        assert_eq!(s.misses, 2);
        assert_eq!(s.resident_bytes, (per_expert_bytes * 2) as u64);

        let b = store.get_many(0, &[0]).unwrap(); // hit
        drop(b);
        assert_eq!(store.stats().hits, 1);

        let c = store.get_many(0, &[2]).unwrap(); // miss -> evicts LRU (expert 1)
        drop(c);
        let s = store.stats();
        assert_eq!(s.misses, 3);
        assert_eq!(s.evictions, 1);
        assert!(s.resident_bytes <= (per_expert_bytes * 2) as u64);

        let d = store.get_many(0, &[1]).unwrap(); // evicted -> miss again
        drop(d);
        assert_eq!(store.stats().misses, 4);
    }

    /// Segmented LRU: an expert accessed twice is protected, so a run of
    /// one-off experts evicts each other instead of the repeat-routed one —
    /// where plain LRU would have evicted it as the oldest entry.
    #[test]
    fn slru_keeps_a_repeat_routed_expert_through_a_run_of_one_offs() {
        let (_dir, f, specs) = test_fixture_n(6);
        let per_expert: usize = specs[0].gate.len + specs[0].up.len + specs[0].down.len;
        let store = ExpertStore::new(
            Arc::new(WeightSource::Gguf(f)),
            StreamingConfig {
                enabled: true,
                cache: CacheMode::Lru,
                // 3 experts: protected segment cap = 0.8 * 3 = 2.4 experts.
                budget_bytes: Some((per_expert * 3) as u64),
                ..Default::default()
            },
        );
        store.register_layer(0, specs);
        drop(store.get_many(0, &[0]).unwrap()); // miss: 0 probationary
        drop(store.get_many(0, &[0]).unwrap()); // hit: 0 protected
        for e in 1..6 {
            drop(store.get_many(0, &[e]).unwrap()); // one-offs churn probation
        }
        let before = store.stats();
        drop(store.get_many(0, &[0]).unwrap());
        let after = store.stats();
        assert_eq!(after.hits, before.hits + 1, "protected expert 0 survived");
        assert!(after.resident_bytes <= (per_expert * 3) as u64);
    }

    /// `get_many_with` hands every requested position (duplicates included)
    /// to `on_ready` exactly once, for hits and misses alike, and returns
    /// the same experts as `get_many`.
    #[test]
    fn get_many_with_calls_on_ready_once_per_position() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let (_dir, f, specs) = test_fixture_n(6);
        let store = ExpertStore::new(
            Arc::new(WeightSource::Gguf(f)),
            StreamingConfig {
                enabled: true,
                cache: CacheMode::Lru,
                budget_bytes: Some(1 << 20),
                ..Default::default()
            },
        );
        store.register_layer(0, specs);
        drop(store.get_many(0, &[1, 4]).unwrap()); // make 1 and 4 hits
        let ids = [4, 2, 1, 2, 5];
        let calls: Vec<AtomicUsize> = ids.iter().map(|_| AtomicUsize::new(0)).collect();
        let got = store
            .get_many_with(0, &ids, false, &|pos, c| {
                assert_eq!(
                    c.expert.gate_proj.as_f32().unwrap()[0],
                    (ids[pos] * 1000) as f32,
                    "position {pos} got the wrong expert"
                );
                calls[pos].fetch_add(1, Ordering::SeqCst);
            })
            .unwrap();
        for (pos, c) in calls.iter().enumerate() {
            assert_eq!(c.load(Ordering::SeqCst), 1, "position {pos}");
        }
        for (arc, &e) in got.iter().zip(ids.iter()) {
            assert_eq!(arc.expert.gate_proj.as_f32().unwrap()[0], (e * 1000) as f32);
        }
        // Accounting is that of `get_many`: 2 misses for the warm-up, then
        // hits for 4 and 1, one miss each for 2 and 5, and a hit for 2's
        // duplicate position (fetched once) — one access per position.
        let s = store.stats();
        assert_eq!((s.hits, s.misses), (3, 4));
        assert_eq!(s.hits + s.misses, 2 + ids.len() as u64);
    }

    /// `get_many_each` runs its callback on the CALLING thread, once per
    /// position, resident experts before missing ones; a callback error is
    /// returned after the fetched experts were cached as usual.
    #[test]
    fn get_many_each_is_serial_hits_first_and_propagates_errors() {
        let (_dir, f, specs) = test_fixture_n(6);
        let store = ExpertStore::new(
            Arc::new(WeightSource::Gguf(f)),
            StreamingConfig {
                enabled: true,
                cache: CacheMode::Lru,
                budget_bytes: Some(1 << 20),
                ..Default::default()
            },
        );
        store.register_layer(0, specs);
        drop(store.get_many(0, &[3]).unwrap()); // 3 resident
        let me = std::thread::current().id();
        let ids = [0, 3, 5, 0];
        let mut seen: Vec<usize> = Vec::new();
        let got = store
            .get_many_each(0, &ids, false, &mut |pos, c| {
                assert_eq!(std::thread::current().id(), me, "ran off the caller thread");
                assert_eq!(
                    c.expert.gate_proj.as_f32().unwrap()[0],
                    (ids[pos] * 1000) as f32
                );
                seen.push(pos);
                Ok(())
            })
            .unwrap();
        assert_eq!(got.len(), 4);
        assert_eq!(seen[0], 1, "the resident expert is delivered first");
        let mut sorted = seen.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, vec![0, 1, 2, 3], "each position exactly once");

        // An error stops further calls, is returned, and leaves the fetched
        // experts cached: the retry is all hits.
        let mut calls = 0;
        let err = store
            .get_many_each(0, &[1, 2, 4], false, &mut |_, _| {
                calls += 1;
                Err("upload failed".to_string())
            })
            .unwrap_err();
        assert_eq!(err, "upload failed");
        assert_eq!(calls, 1);
        let before = store.stats();
        drop(store.get_many(0, &[1, 2, 4]).unwrap());
        assert_eq!(store.stats().hits, before.hits + 3);
    }

    /// `record_routed` feeds heat like a routed `get_many` access (only when
    /// learning is active, never for speculative accesses) without touching
    /// hit/miss accounting.
    #[test]
    fn record_routed_bumps_heat_only() {
        let (_dir, f, specs) = test_fixture_n(4);
        let store = ExpertStore::new(
            Arc::new(WeightSource::Gguf(f)),
            StreamingConfig {
                enabled: true,
                cache: CacheMode::Lru,
                budget_bytes: Some(1 << 20),
                repin: 1, // learning active
                ..Default::default()
            },
        );
        store.register_layer(0, specs);
        store.record_routed(0, &[2, 2, 3], false);
        store.record_routed(0, &[1], true);
        let heat: HashMap<_, _> = store.heat_snapshot().into_iter().collect();
        assert_eq!(heat.get(&(0, 2)), Some(&2.0));
        assert_eq!(heat.get(&(0, 3)), Some(&1.0));
        assert_eq!(
            heat.get(&(0, 1)),
            None,
            "speculative access records nothing"
        );
        let s = store.stats();
        assert_eq!(s.hits + s.misses, 0);
    }

    /// A panic inside `on_ready` surfaces as an `Err`, never a hang.
    #[test]
    fn get_many_with_maps_a_callback_panic_to_err() {
        let (_dir, f, specs) = test_fixture_n(3);
        let store = ExpertStore::new(
            Arc::new(WeightSource::Gguf(f)),
            StreamingConfig {
                enabled: true,
                cache: CacheMode::Lru,
                budget_bytes: Some(1 << 20),
                ..Default::default()
            },
        );
        store.register_layer(0, specs);
        let err = store
            .get_many_with(0, &[0, 1, 2], false, &|_, _| panic!("boom"))
            .unwrap_err();
        assert!(err.contains("boom"), "{err}");
        // The store is still usable and nothing is left claimed in flight.
        assert_eq!(store.get_many(0, &[0, 1, 2]).unwrap().len(), 3);
    }

    /// A prefetch and a demand fetch racing for the same expert read its
    /// bytes from disk exactly once: whichever claims it first reads, the
    /// other waits on (demand) or skips (prefetch) the in-flight read.
    #[test]
    fn prefetch_and_demand_for_one_expert_read_it_once() {
        for _ in 0..50 {
            let (_dir, f, specs) = test_fixture_n(4);
            let per_expert = (specs[2].gate.len + specs[2].up.len + specs[2].down.len) as u64;
            let store = ExpertStore::new(
                Arc::new(WeightSource::Gguf(f)),
                StreamingConfig {
                    enabled: true,
                    cache: CacheMode::Lru,
                    budget_bytes: Some(1 << 20),
                    prefetch: crate::model::streaming::PrefetchMode::Lookahead,
                    ..Default::default()
                },
            );
            store.register_layer(0, specs);
            store.prefetch(0, &[2], crate::model::streaming::Priority::Speculative);
            let got = store.get_many(0, &[2]).unwrap();
            assert_eq!(got[0].expert.gate_proj.as_f32().unwrap()[0], 2000.0);
            // Wait (bounded) until the prefetch job has definitely been
            // processed — run to completion (read or skip) or dropped from
            // the queue — and no read is left in flight, so a prefetch that
            // re-read the expert after the demand fetch would be caught.
            let t0 = std::time::Instant::now();
            loop {
                let s = store.stats();
                let run = store.inner.prefetch_jobs_run.load(Ordering::SeqCst);
                let settled = run + s.prefetch_dropped == s.prefetch_submitted
                    && store.inner.cache.lock().unwrap().inflight.is_empty();
                if settled {
                    break;
                }
                assert!(
                    t0.elapsed() < std::time::Duration::from_secs(10),
                    "prefetch job never processed: run={run} {s:?}"
                );
                std::thread::yield_now();
            }
            let s = store.stats();
            assert_eq!(s.prefetch_submitted, 1, "{s:?}");
            assert_eq!(s.bytes_read, per_expert, "{s:?}");
            assert_eq!(s.hits + s.misses, 1);
        }
    }

    /// Concurrent demand fetches plus a busy speculative prefetch pool under
    /// heavy eviction pressure: no hangs, correct bytes, the hit/miss
    /// identity holds, and once nothing is held the cache is back within
    /// budget (every in-flight read was resolved and every evicted buffer
    /// reclaimed).
    #[test]
    fn concurrent_demand_and_prefetch_hold_invariants() {
        let (_dir, f, specs) = test_fixture_n(8);
        let per_expert: usize = specs[0].gate.len + specs[0].up.len + specs[0].down.len;
        let store = Arc::new(ExpertStore::new(
            Arc::new(WeightSource::Gguf(f)),
            StreamingConfig {
                enabled: true,
                cache: CacheMode::Lru,
                budget_bytes: Some((per_expert * 3) as u64),
                io_threads: 3,
                prefetch: crate::model::streaming::PrefetchMode::Lookahead,
                ..Default::default()
            },
        ));
        store.register_layer(0, specs);
        std::thread::scope(|s| {
            for t in 0..6 {
                let store = Arc::clone(&store);
                s.spawn(move || {
                    for i in 0..150 {
                        store.prefetch(
                            0,
                            &[(t + i + 1) % 8, (t * 3 + i) % 8],
                            crate::model::streaming::Priority::Speculative,
                        );
                        let ids = [(t + i) % 8, (t + i + 5) % 8];
                        let got = if i % 2 == 0 {
                            store.get_many(0, &ids).unwrap()
                        } else {
                            store.get_many_with(0, &ids, false, &|_, _| {}).unwrap()
                        };
                        for (arc, &e) in got.iter().zip(ids.iter()) {
                            assert_eq!(
                                arc.expert.gate_proj.as_f32().unwrap()[0],
                                (e * 1000) as f32
                            );
                        }
                    }
                });
            }
        });
        let s = store.stats();
        assert_eq!(s.hits + s.misses, 6 * 150 * 2);
        // Let the prefetch pool drain (bump the epoch to cancel stale work).
        store.new_generation_epoch();
        // In-flight prefetch reads are not cancelled by the epoch bump, and a
        // loader worker that popped a request just before the bump may claim
        // it only after any one check. So wait (bounded) for in-flight reads
        // to land rather than for a fixed time, and assert they all resolve
        // the same way: no read is ever left claimed for good.
        let inflight_settles = || {
            let t0 = std::time::Instant::now();
            loop {
                if store.inner.cache.lock().unwrap().inflight.is_empty() {
                    return true;
                }
                if t0.elapsed() >= std::time::Duration::from_secs(10) {
                    return false;
                }
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
        };
        inflight_settles();
        let _drain = store.get_many(0, &[0]).unwrap();
        let s = store.stats();
        assert!(s.resident_bytes <= (per_expert * 4) as u64, "{s:?}");
        assert!(inflight_settles(), "every in-flight read was resolved");
    }

    #[test]
    fn evicted_entry_stays_valid_while_referenced() {
        let (_dir, f, specs) = test_fixture_n(4);
        let per_expert_bytes: usize = specs[0].gate.len + specs[0].up.len + specs[0].down.len;
        let source = Arc::new(WeightSource::Gguf(f));
        let store = ExpertStore::new(
            source,
            StreamingConfig {
                enabled: true,
                cache: CacheMode::Lru,
                budget_bytes: Some(per_expert_bytes as u64), // fits exactly 1
                ..Default::default()
            },
        );
        store.register_layer(0, specs);

        let held = store.get_many(0, &[0]).unwrap();
        let _evictor = store.get_many(0, &[1]).unwrap(); // forces eviction of 0
        // Held Arc still reads valid data (spec §1 accounting semantics)...
        let gate = held[0].expert.gate_proj.as_f32().unwrap();
        assert_eq!(gate[0], 0.0); // expert 0's first fixture value
        // ...and its bytes remain accounted until dropped.
        assert!(store.stats().resident_bytes >= per_expert_bytes as u64);
        drop(held);
        let _touch = store.get_many(0, &[1]).unwrap(); // drains pending reclaim
        assert!(store.stats().resident_bytes <= (per_expert_bytes * 2) as u64);
    }

    #[test]
    fn lru_bit_identical_to_view_mode() {
        let (_dir, f, specs) = test_fixture_n(2);
        let mk = |mode| {
            let store = ExpertStore::new(
                Arc::new(WeightSource::Gguf(Arc::clone(&f))),
                StreamingConfig {
                    enabled: true,
                    cache: mode,
                    ..Default::default()
                },
            );
            store.register_layer(0, specs.clone());
            store
        };
        let view = mk(CacheMode::ViewOnly);
        let lru = mk(CacheMode::Lru);
        let a = view.get_many(0, &[0, 1]).unwrap();
        let b = lru.get_many(0, &[0, 1]).unwrap();
        for (x, y) in a.iter().zip(b.iter()) {
            assert_eq!(x.expert.gate_proj.data(), y.expert.gate_proj.data());
            assert_eq!(x.expert.up_proj.data(), y.expert.up_proj.data());
            assert_eq!(x.expert.down_proj.data(), y.expert.down_proj.data());
        }
    }

    #[test]
    fn budget_floor_rejects_tiny_budget() {
        let (_dir, f, specs) = test_fixture_n(2);
        let per_expert: usize = specs[0].gate.len + specs[0].up.len + specs[0].down.len;
        let mk = |budget: u64| {
            let store = ExpertStore::new(
                Arc::new(WeightSource::Gguf(Arc::clone(&f))),
                StreamingConfig {
                    enabled: true,
                    cache: CacheMode::Lru,
                    budget_bytes: Some(budget),
                    ..Default::default()
                },
            );
            store.register_layer(0, specs.clone());
            store
        };
        // top_k=2 -> floor = 2 * per_expert * 2.
        let err = mk(1024).validate_budget(2).unwrap_err();
        assert!(
            err.contains(&format!("{}", 2 * per_expert * 2)),
            "err was: {err}"
        );
        assert!(mk((2 * per_expert * 2) as u64).validate_budget(2).is_ok());
    }

    #[test]
    fn budget_floor_saturating_arithmetic_on_overflow() {
        // Regression test for floor overflow (Task 7): ensure saturating u64
        // arithmetic in validate_budget does not panic in debug and correctly
        // rejects when floor saturates.
        let (_dir, f, specs) = test_fixture_n(2);
        let store = ExpertStore::new(
            Arc::new(WeightSource::Gguf(f)),
            StreamingConfig {
                enabled: true,
                cache: CacheMode::Lru,
                budget_bytes: Some(1024 * 1024 * 1024), // 1 GB budget
                ..Default::default()
            },
        );
        store.register_layer(0, specs);
        // top_k=usize::MAX would overflow in usize arithmetic (top_k * max_expert * 2);
        // saturating u64 arithmetic should saturate and exceed the budget,
        // returning Err, never panic (would panic in debug with old wrapping code).
        assert!(store.validate_budget(usize::MAX).is_err());
    }

    #[test]
    fn lru_without_budget_is_rejected() {
        let (_dir, f, specs) = test_fixture_n(2);
        let store = ExpertStore::new(
            Arc::new(WeightSource::Gguf(f)),
            StreamingConfig {
                enabled: true,
                cache: CacheMode::Lru,
                budget_bytes: None,
                ..Default::default()
            },
        );
        store.register_layer(0, specs);
        let err = store.validate_budget(2).unwrap_err();
        assert!(err.contains("requires a budget"), "err was: {err}");
        assert!(
            err.contains("ViewOnly") || err.contains("'off'"),
            "err was: {err}"
        );
    }

    #[test]
    fn corrupt_spec_surfaces_err_not_panic() {
        for mode in [CacheMode::ViewOnly, CacheMode::Lru] {
            let (_dir, f, mut specs) = test_fixture();
            // Inflate gate.len far beyond what the mmap actually holds so
            // the bounds check in `WeightSource::bytes` fails.
            specs[0].gate.len = usize::MAX / 2;
            let gate_name = specs[0].gate.name.clone();
            let store = ExpertStore::new(
                Arc::new(WeightSource::Gguf(f)),
                StreamingConfig {
                    enabled: true,
                    cache: mode,
                    budget_bytes: Some(1 << 30),
                    ..Default::default()
                },
            );
            store.register_layer(0, specs);
            let err = store.get_many(0, &[0]).unwrap_err();
            assert!(
                err.contains(&gate_name),
                "mode {mode:?}: err {err} did not contain tensor name {gate_name}"
            );
        }
    }

    /// A failed read in a multi-expert fetch is returned only after the
    /// successful reads were inserted AND the cache evicted back under
    /// budget.
    #[test]
    fn a_failed_read_still_leaves_the_cache_within_budget() {
        let (_dir, f, mut specs) = test_fixture_n(4);
        let per_expert: usize = specs[1].gate.len + specs[1].up.len + specs[1].down.len;
        specs[3].gate.len = usize::MAX / 2; // expert 3's read fails
        let budget = per_expert as u64;
        let store = ExpertStore::new(
            Arc::new(WeightSource::Gguf(f)),
            StreamingConfig {
                enabled: true,
                cache: CacheMode::Lru,
                budget_bytes: Some(budget),
                ..Default::default()
            },
        );
        store.register_layer(0, specs);
        drop(store.get_many(0, &[0]).unwrap()); // fills the budget
        assert!(store.get_many(0, &[1, 3]).is_err());
        let s = store.stats();
        assert!(s.resident_bytes <= budget, "{s:?}");
    }

    /// Helpers for driving the in-flight protocol by hand: claim `key` as if
    /// some other fetch were reading it, and wait until `n` demand fetches
    /// have subscribed to it.
    fn claim_inflight(store: &ExpertStore, key: (usize, usize)) -> InflightClaims<'_> {
        let mut claims = InflightClaims::new(&store.inner.cache);
        store
            .inner
            .cache
            .lock()
            .unwrap()
            .inflight
            .insert(key, Inflight::Reading(Vec::new()));
        claims.keys.push(key);
        claims
    }

    fn wait_for_waiters(store: &ExpertStore, key: (usize, usize), n: usize) {
        let t0 = std::time::Instant::now();
        loop {
            let waiting =
                store.inner.cache.lock().unwrap().inflight.get(&key).map_or(
                    0,
                    |state| match state {
                        Inflight::Reading(waiters) => waiters.len(),
                        Inflight::Landed(_) => 0,
                    },
                );
            if waiting >= n {
                return;
            }
            assert!(t0.elapsed().as_secs() < 10, "no demand fetch subscribed");
            std::thread::yield_now();
        }
    }

    /// A demand fetch waiting on a read that its owner abandons (error
    /// return or panic: the claims guard drops unresolved) re-reads the
    /// expert itself and succeeds.
    #[test]
    fn a_waiter_rereads_when_the_owned_read_is_abandoned() {
        let (_dir, f, specs) = test_fixture_n(4);
        let store = ExpertStore::new(
            Arc::new(WeightSource::Gguf(f)),
            StreamingConfig {
                enabled: true,
                cache: CacheMode::Lru,
                budget_bytes: Some(1 << 20),
                ..Default::default()
            },
        );
        store.register_layer(0, specs);
        std::thread::scope(|sc| {
            // Inside the scope: a panic here drops (abandons) the claim
            // before the scope joins a fetch blocked on it, so a failing
            // assertion fails the test instead of hanging it.
            let claims = claim_inflight(&store, (0, 2));
            let waiter = sc.spawn(|| store.get_many(0, &[2]));
            wait_for_waiters(&store, (0, 2), 1);
            drop(claims); // abandon: publishes an error to the waiter
            let got = waiter.join().unwrap().unwrap();
            assert_eq!(got[0].expert.gate_proj.as_f32().unwrap()[0], 2000.0);
        });
        let s = store.stats();
        assert_eq!(s.misses, 1, "the re-read is an ordinary miss: {s:?}");
        assert!(s.bytes_read > 0);
        assert!(store.inner.cache.lock().unwrap().inflight.is_empty());
    }

    /// A waiter handed an `Arc` its owner already inserted AND evicted (so it
    /// sits in `evicted_pending`, bytes still counted) re-inserts it by
    /// transferring that accounting — counting it twice would pin its strong
    /// count above 1 and leak the bytes forever. It is an `inflight_waits`
    /// access, charges no `bytes_read` (the owner did the I/O) and is not
    /// promoted.
    #[test]
    fn an_awaited_evicted_arc_is_transferred_not_double_counted() {
        let (_dir, f, specs) = test_fixture_n(4);
        let per_expert: usize = specs[0].gate.len + specs[0].up.len + specs[0].down.len;
        let store = ExpertStore::new(
            Arc::new(WeightSource::Gguf(f)),
            StreamingConfig {
                enabled: true,
                cache: CacheMode::Lru,
                budget_bytes: Some(per_expert as u64),
                ..Default::default()
            },
        );
        store.register_layer(0, specs);
        // Hold expert 1 and move it out of the LRU tier while held, exactly
        // as an eviction or a pin transfer (`take_lru_entry_for_pin`) does:
        // it lands in evicted_pending with its bytes still counted.
        // (Ordinary eviction skips held entries, so it is set up directly.)
        let held = store.get_many(0, &[1]).unwrap().remove(0);
        drop(store.get_many(0, &[0]).unwrap());
        {
            let mut cache = store.inner.cache.lock().unwrap();
            let entry = cache.remove_entry(&(0, 1)).expect("expert 1 is resident");
            cache.evicted_pending.push(entry.expert);
            assert!(
                cache.evicted_pending.iter().any(|p| Arc::ptr_eq(p, &held)),
                "the held expert sits in evicted_pending"
            );
        }
        let bytes_read_before = store.stats().bytes_read;

        std::thread::scope(|sc| {
            // Inside the scope: a panic here drops (abandons) the claim
            // before the scope joins a fetch blocked on it, so a failing
            // assertion fails the test instead of hanging it.
            let mut claims = claim_inflight(&store, (0, 1));
            let waiter = sc.spawn(|| store.get_many(0, &[1]));
            wait_for_waiters(&store, (0, 1), 1);
            claims.resolve((0, 1), &Ok(Arc::clone(&held)));
            let got = waiter.join().unwrap().unwrap();
            assert!(Arc::ptr_eq(&got[0], &held));
        });
        // The simulated owner retires its `Landed` marker, as a real owner
        // does when it re-locks (the marker holds the expert, which would
        // otherwise keep it unevictable).
        store.inner.cache.lock().unwrap().inflight.remove(&(0, 1));
        let s = store.stats();
        assert_eq!(s.inflight_waits, 1);
        assert_eq!(s.bytes_read, bytes_read_before, "the waiter read nothing");
        {
            let cache = store.inner.cache.lock().unwrap();
            assert!(
                !cache.evicted_pending.iter().any(|p| Arc::ptr_eq(p, &held)),
                "transferred out of evicted_pending"
            );
            assert!(
                !cache.entries[&(0, 1)].protected,
                "a wait is not a repeat use"
            );
        }
        // Nothing held: every byte is reclaimable and the cache settles at
        // its budget.
        drop(held);
        drop(store.get_many(0, &[2]).unwrap());
        assert!(store.stats().resident_bytes <= per_expert as u64);
    }

    /// Two demand fetches racing for one cold expert: however they
    /// interleave (one waits on the other's read, or they run one after the
    /// other), the expert is read once and attributed once — one miss for
    /// the read, one hit for the other access — never two misses or a miss
    /// credited to the fetch that only waited. (Whether a given iteration
    /// overlaps is up to the scheduler; the overlap windows are pinned
    /// deterministically by `a_landed_but_uninserted_read_is_taken_not_reread`
    /// and `waiting_on_an_inserted_read_does_not_promote`.)
    #[test]
    fn racing_demand_fetches_read_once_and_attribute_one_miss() {
        for _ in 0..100 {
            let (_dir, f, specs) = test_fixture_n(2);
            let per_expert = (specs[1].gate.len + specs[1].up.len + specs[1].down.len) as u64;
            let store = ExpertStore::new(
                Arc::new(WeightSource::Gguf(f)),
                StreamingConfig {
                    enabled: true,
                    cache: CacheMode::Lru,
                    budget_bytes: Some(1 << 20),
                    ..Default::default()
                },
            );
            store.register_layer(0, specs);
            std::thread::scope(|sc| {
                let a = sc.spawn(|| store.get_many(0, &[1]).unwrap());
                let b = sc.spawn(|| store.get_many(0, &[1]).unwrap());
                let (a, b) = (a.join().unwrap(), b.join().unwrap());
                assert!(Arc::ptr_eq(&a[0], &b[0]), "both got the one cached copy");
            });
            let s = store.stats();
            assert_eq!(
                (s.misses, s.hits, s.bytes_read),
                (1, 1, per_expert),
                "{s:?}"
            );
        }
    }

    /// A serial `on_ready` that panics on a freshly read expert is reported
    /// as an `Err`, and the read is still recorded: no in-flight marker is
    /// left behind, the expert is cached, and `hits + misses` matches the
    /// accesses made.
    #[test]
    fn a_panicking_serial_callback_leaves_no_inflight_state() {
        let (_dir, f, specs) = test_fixture_n(3);
        let store = ExpertStore::new(
            Arc::new(WeightSource::Gguf(f)),
            StreamingConfig {
                enabled: true,
                cache: CacheMode::Lru,
                budget_bytes: Some(1 << 20),
                ..Default::default()
            },
        );
        store.register_layer(0, specs);
        let err = store
            .get_many_each(0, &[1, 2], false, &mut |_, _| panic!("serial boom"))
            .unwrap_err();
        assert!(err.contains("serial boom"), "{err}");
        assert!(
            store.inner.cache.lock().unwrap().inflight.is_empty(),
            "no marker may outlive the fetch"
        );
        let s = store.stats();
        assert_eq!((s.hits, s.misses), (0, 2), "{s:?}");
        let before = store.stats();
        drop(store.get_many(0, &[1, 2]).unwrap());
        assert_eq!(
            store.stats().hits,
            before.hits + 2,
            "both reads were cached"
        );
    }

    /// Deterministic cover for the window the racing test can only hit by
    /// chance: a demand owner's read has landed (published as `Landed`) but
    /// is not yet inserted. A fetch arriving then takes that copy as a wait
    /// — no second read, counted as a hit + `inflight_waits` — instead of
    /// reading the bytes again.
    #[test]
    fn a_landed_but_uninserted_read_is_taken_not_reread() {
        let (_dir, f, specs) = test_fixture_n(3);
        let store = ExpertStore::new(
            Arc::new(WeightSource::Gguf(f)),
            StreamingConfig {
                enabled: true,
                cache: CacheMode::Lru,
                budget_bytes: Some(1 << 20),
                ..Default::default()
            },
        );
        store.register_layer(0, specs.clone());
        let entry = store.inner.materialize_owned(&specs[2]).unwrap();
        let mut claims = claim_inflight(&store, (0, 2));
        // The owner's receive loop publishes as `Landed` (demand owner).
        claims.resolve((0, 2), &Ok(Arc::clone(&entry)));
        assert!(matches!(
            store.inner.cache.lock().unwrap().inflight.get(&(0, 2)),
            Some(Inflight::Landed(_))
        ));
        let got = store.get_many(0, &[2]).unwrap();
        assert!(Arc::ptr_eq(&got[0], &entry), "took the landed copy");
        let s = store.stats();
        assert_eq!(
            (s.hits, s.misses, s.inflight_waits, s.bytes_read),
            (1, 0, 1, 0),
            "{s:?}"
        );
    }

    /// Eviction never throws away what the current call is about to
    /// return: experts a `get_many` just fetched are still held by it, so
    /// evicting them would free nothing and only cascade into the rest of
    /// the cache. With a 4-expert budget, a protected hot set of 3 and a
    /// fetch of 4 new experts, the 3 old (unheld) entries are evicted and the
    /// 4 just fetched stay resident.
    #[test]
    fn eviction_spares_the_experts_the_current_fetch_holds() {
        let (_dir, f, specs) = test_fixture_n(8);
        let per_expert = (specs[0].gate.len + specs[0].up.len + specs[0].down.len) as u64;
        let store = ExpertStore::new(
            Arc::new(WeightSource::Gguf(f)),
            StreamingConfig {
                enabled: true,
                cache: CacheMode::Lru,
                budget_bytes: Some(4 * per_expert),
                ..Default::default()
            },
        );
        store.register_layer(0, specs);
        for _ in 0..2 {
            drop(store.get_many(0, &[0, 1, 2]).unwrap()); // 0-2 protected
        }
        let fresh = store.get_many(0, &[3, 4, 5, 6]).unwrap();
        let s = store.stats();
        assert_eq!(
            s.evictions, 3,
            "only the three unheld old entries go: {s:?}"
        );
        drop(fresh);
        let before = store.stats();
        drop(store.get_many(0, &[3, 4, 5, 6]).unwrap());
        let after = store.stats();
        assert_eq!(
            after.hits - before.hits,
            4,
            "the fetched experts stayed resident"
        );
        assert!(after.resident_bytes <= 4 * per_expert, "{after:?}");
    }

    /// When every candidate is held, eviction stops instead of discarding
    /// in-use experts; the next access after they are released brings the
    /// cache back within budget.
    #[test]
    fn an_all_held_cache_settles_within_budget_on_the_next_access() {
        let (_dir, f, specs) = test_fixture_n(6);
        let per_expert = (specs[0].gate.len + specs[0].up.len + specs[0].down.len) as u64;
        let store = ExpertStore::new(
            Arc::new(WeightSource::Gguf(f)),
            StreamingConfig {
                enabled: true,
                cache: CacheMode::Lru,
                budget_bytes: Some(2 * per_expert),
                ..Default::default()
            },
        );
        store.register_layer(0, specs);
        let held = store.get_many(0, &[0, 1, 2, 3]).unwrap(); // over budget, all held
        assert_eq!(store.stats().evictions, 0, "nothing unheld to evict");
        drop(held);
        drop(store.get_many(0, &[0]).unwrap());
        let s = store.stats();
        assert!(
            s.resident_bytes <= 2 * per_expert,
            "settled within budget: {s:?}"
        );
    }

    /// Waiting on another fetch's read of a cold expert is one disk read, not
    /// a repeat use: when the owner has already inserted the expert, the
    /// waiter counts an `inflight_waits` hit but does not promote it into the
    /// protected segment.
    #[test]
    fn waiting_on_an_inserted_read_does_not_promote() {
        let (_dir, f, specs) = test_fixture_n(4);
        let store = ExpertStore::new(
            Arc::new(WeightSource::Gguf(f)),
            StreamingConfig {
                enabled: true,
                cache: CacheMode::Lru,
                budget_bytes: Some(1 << 20),
                ..Default::default()
            },
        );
        store.register_layer(0, specs.clone());
        let entry = store.inner.materialize_owned(&specs[2]).unwrap();
        std::thread::scope(|sc| {
            // Inside the scope: a panic here drops (abandons) the claim
            // before the scope joins a fetch blocked on it, so a failing
            // assertion fails the test instead of hanging it.
            let mut claims = claim_inflight(&store, (0, 2));
            let waiter = sc.spawn(|| store.get_many(0, &[2]));
            wait_for_waiters(&store, (0, 2), 1);
            {
                // The owner inserts before publishing, as a prefetch does.
                let mut cache = store.inner.cache.lock().unwrap();
                cache.stats.resident_bytes += entry.bytes as u64;
                cache.insert_entry((0, 2), Arc::clone(&entry));
            }
            claims.resolve((0, 2), &Ok(Arc::clone(&entry)));
            waiter.join().unwrap().unwrap();
        });
        let s = store.stats();
        assert_eq!((s.hits, s.misses, s.inflight_waits), (1, 0, 1), "{s:?}");
        assert!(!store.inner.cache.lock().unwrap().entries[&(0, 2)].protected);
    }

    /// The pread outcome decides the bytes: a successful read is the buffer,
    /// no positional read at all is the view, and an I/O error is an error
    /// naming the tensor -- never a silent second read through the mmap.
    #[test]
    fn owned_bytes_follow_the_positional_read_outcome() {
        let view = [1u8, 2, 3];
        let buf = vec![9u8, 9, 9];
        assert_eq!(
            super::owned_from_read("w", &view, Some(Ok(buf.clone()))).unwrap(),
            buf
        );
        assert_eq!(
            super::owned_from_read("w", &view, None).unwrap(),
            view.to_vec()
        );
        let err = super::owned_from_read(
            "blk.0.ffn_gate_exps.weight",
            &view,
            Some(Err(std::io::Error::other("EIO"))),
        )
        .unwrap_err();
        assert!(
            err.contains("blk.0.ffn_gate_exps.weight") && err.contains("EIO"),
            "{err}"
        );
    }

    #[test]
    fn get_many_parallel_stress_holds_invariants() {
        let (_dir, f, specs) = test_fixture_n(8);
        let per_expert: usize = specs[0].gate.len + specs[0].up.len + specs[0].down.len;
        let store = Arc::new(ExpertStore::new(
            Arc::new(WeightSource::Gguf(f)),
            StreamingConfig {
                enabled: true,
                cache: CacheMode::Lru,
                budget_bytes: Some((per_expert * 3) as u64), // heavy eviction pressure
                io_threads: 4,
                ..Default::default()
            },
        ));
        store.register_layer(0, specs.clone());

        std::thread::scope(|s| {
            for t in 0..8 {
                let store = Arc::clone(&store);
                s.spawn(move || {
                    for i in 0..200 {
                        let ids = [(t + i) % 8, (t + i + 3) % 8];
                        let got = store.get_many(0, &ids).unwrap();
                        // Data correctness under contention: first value of
                        // expert e's gate is (e * 1000) per the fixture.
                        for (arc, &e) in got.iter().zip(ids.iter()) {
                            let v = arc.expert.gate_proj.as_f32().unwrap();
                            assert_eq!(v[0], (e * 1000) as f32);
                        }
                    }
                });
            }
        });

        let s = store.stats();
        assert_eq!(s.hits + s.misses, 8 * 200 * 2);
        // With nothing held, resident bytes must be back within budget.
        let _drain = store.get_many(0, &[0]).unwrap();
        assert!(store.stats().resident_bytes <= (per_expert * 4) as u64);
    }

    #[test]
    fn prefetch_populates_cache_without_heat_and_demand_gets_prefetch_hit() {
        let (_dir, f, specs) = test_fixture_n(4);
        let store = ExpertStore::new(
            Arc::new(WeightSource::Gguf(f)),
            StreamingConfig {
                enabled: true,
                cache: CacheMode::Lru,
                budget_bytes: Some(1 << 20),
                prefetch: crate::model::streaming::PrefetchMode::Deferred,
                ..Default::default()
            },
        );
        store.register_layer(0, specs);

        store.prefetch(0, &[2, 3], crate::model::streaming::Priority::Speculative);
        // Wait for the pool to land them (bounded spin; the pool is real threads).
        let mut waited = 0;
        while store.stats().prefetch_loads < 2 && waited < 2000 {
            std::thread::sleep(std::time::Duration::from_millis(1));
            waited += 1;
        }
        let s = store.stats();
        assert_eq!(s.prefetch_loads, 2);
        assert_eq!(s.misses, 0, "prefetch is not a demand miss");
        // Heat NOT bumped by prefetch (learning_active is false here anyway; assert heats empty).
        assert!(
            store.heat_snapshot().is_empty(),
            "prefetch must not record heat"
        );

        // Demand now hits the prefetched entries.
        let got = store.get_many(0, &[2, 3]).unwrap();
        assert_eq!(got.len(), 2);
        let s = store.stats();
        assert_eq!(s.prefetch_hits, 2);
        assert_eq!(s.misses, 0, "served from prefetch, no demand miss");
        // Data correct (fixture value convention: expert e gate[0] == e*1000).
        assert_eq!(got[0].expert.gate_proj.as_f32().unwrap()[0], 2000.0);
    }

    #[test]
    fn safetensors_source_resolves_bytes() {
        let dir = tempfile::TempDir::new().unwrap();
        let payload: Vec<u8> = (0..24).collect();
        crate::safetensors::reader::write_test_safetensors(
            dir.path(),
            &[(
                "w",
                vec![3, 4],
                crate::safetensors::SafeTensorsDtype::BF16,
                payload.clone(),
            )],
        );
        let st = Arc::new(crate::safetensors::ShardedSafeTensors::open(dir.path()).unwrap());
        let spec = st.tensor_spec("w").unwrap();
        let source = WeightSource::SafeTensors(Arc::clone(&st));
        assert_eq!(source.bytes(&spec).unwrap(), payload.as_slice());
        let mut bad = spec.clone();
        bad.len = usize::MAX;
        assert!(source.bytes(&bad).is_err());
    }

    #[test]
    fn requant_q8_0_quantizes_bf16_experts_into_cache() {
        let (_dir, st, specs) = safetensors_test_fixture();
        let store = ExpertStore::new(
            Arc::new(WeightSource::SafeTensors(st)),
            StreamingConfig {
                enabled: true,
                cache: CacheMode::Lru,
                budget_bytes: Some(1 << 20),
                requant: Some(RequantMode::Q8_0),
                ..Default::default()
            },
        );
        store.register_layer(0, specs);
        let got = store.get_many(0, &[0]).unwrap();
        assert_eq!(got[0].expert.gate_proj.dtype(), crate::tensor::DType::Q8_0);
        // Quantized cache entry is smaller than the BF16 original:
        // 128 elems BF16 = 256 bytes -> 4 blocks * 34 = 136 bytes per tensor.
        assert!(got[0].bytes < 3 * 256);
    }

    #[test]
    fn requant_with_viewonly_is_rejected() {
        let (_dir, st, specs) = safetensors_test_fixture();
        let store = ExpertStore::new(
            Arc::new(WeightSource::SafeTensors(st)),
            StreamingConfig {
                enabled: true,
                cache: CacheMode::ViewOnly,
                requant: Some(RequantMode::Q8_0),
                ..Default::default()
            },
        );
        store.register_layer(0, specs);
        assert!(store.validate_budget(2).unwrap_err().contains("requant"));
    }

    // --- B2: (shard, offset)-ordered projection fetch --------------------

    /// B2: `fetch_ordered` must fetch the three projections in ascending
    /// `(shard, offset)` order — not the fixed gate/up/down call order —
    /// while still returning `(gate, up, down)` correctly regardless of
    /// fetch order.
    #[test]
    fn fetch_ordered_visits_by_shard_then_offset_but_returns_gate_up_down() {
        let mk_spec = |shard: usize, offset: u64, name: &str| TensorSpec {
            shard,
            offset,
            len: 4,
            dtype: DType::F32,
            shape: vec![1],
            name: name.to_string(),
            nvfp4: None,
        };
        // Deliberately out of (shard, offset) order relative to gate/up/down:
        // up is shard 0 offset 0 (first on disk), down is shard 0 offset 4
        // (second), gate is shard 1 offset 0 (last).
        let spec = ExpertSpec::new(
            mk_spec(1, 0, "gate"),
            mk_spec(0, 0, "up"),
            mk_spec(0, 4, "down"),
            false,
            0.0,
        );

        let visit_order = std::cell::RefCell::new(Vec::new());
        let (gate, up, down) = fetch_ordered(&spec, |ts: &TensorSpec| {
            visit_order.borrow_mut().push(ts.name.clone());
            Ok(ts.name.clone())
        })
        .unwrap();

        assert_eq!(*visit_order.borrow(), vec!["up", "down", "gate"]);
        assert_eq!(
            (gate, up, down),
            ("gate".to_string(), "up".to_string(), "down".to_string())
        );
    }

    /// A speculative background load whose `materialize_owned` fails must bump
    /// `prefetch_failures` (the silent advisory counter that replaced the old
    /// unbounded `eprintln!`) and NOT touch `misses` — nothing was demanded.
    /// Calls `fetch_and_insert_speculative` directly on the inner (no async
    /// pool) so the failure is forced deterministically: the registered spec
    /// points its projections past the end of the mmap, so `source.bytes`
    /// returns `Err` and the materialize fails.
    #[test]
    fn prefetch_failures_increments_on_speculative_materialize_failure() {
        let (_dir, f, _specs) = test_fixture();
        let store = ExpertStore::new(
            Arc::new(WeightSource::Gguf(f)),
            StreamingConfig {
                enabled: true,
                cache: CacheMode::Lru,
                budget_bytes: Some(4096),
                ..Default::default()
            },
        );
        // A spec whose bytes lie far past the file end — materialize_owned
        // fails on the very first `source.bytes` call.
        let bad = |name: &str| TensorSpec {
            shard: 0,
            offset: u64::MAX / 2,
            len: 4,
            dtype: DType::F32,
            shape: vec![1],
            name: name.to_string(),
            nvfp4: None,
        };
        store.register_layer(
            0,
            vec![ExpertSpec::new(bad("g"), bad("u"), bad("d"), false, 0.0)],
        );

        assert_eq!(store.stats().prefetch_failures, 0);
        store.inner.fetch_and_insert_speculative(0, 0);
        let stats = store.stats();
        assert_eq!(
            stats.prefetch_failures, 1,
            "failed speculative load must bump prefetch_failures"
        );
        assert_eq!(
            stats.misses, 0,
            "a speculative failure is not a demand miss"
        );
        assert_eq!(stats.prefetch_loads, 0, "a failed load installs nothing");
    }

    // --- Fix 1(b) / B1: panic-free, fused BF16/F16 decode+quantize ------
    //
    // `widen_to_f32_panic_free` was deleted as part of B1 (fusing widen +
    // quantize into a single per-block pass over a stack buffer, replacing
    // the old widen-whole-tensor-then-requantize two-pass approach): it had
    // no remaining callers once `requant_bf16_to_q8_0` stopped delegating
    // to it. Its direct coverage (odd-length rejection, misaligned-slice
    // decode correctness) now targets `requant_bf16_to_q8_0` itself, since
    // that's the function actually doing the decode in the fused path.

    #[test]
    fn requant_bf16_to_q8_0_falls_through_on_odd_length() {
        // 3 bytes is not a whole number of Q8_0 blocks (64 bytes each) —
        // the old bytemuck::cast_slice-based path would panic here; the
        // fused decode must return None.
        let odd = [0x00u8, 0x00, 0x80];
        assert!(requant_bf16_to_q8_0(&odd, false).is_none());

        // Not block-aligned either (62 bytes = 31 elements, one short of a
        // full 32-element Q8_0 block).
        let short_of_block = vec![0u8; 62];
        assert!(requant_bf16_to_q8_0(&short_of_block, false).is_none());
    }

    #[test]
    fn requant_bf16_to_q8_0_decodes_misaligned_slice_without_panicking() {
        use crate::tensor::quant::{BlockQ8_0, dequantize_q8_0_blocks, quantize_q8_0};

        // 32 bf16-encoded integers (exactly one Q8_0 block), prefixed with
        // one pad byte so the tensor data starts at an odd offset within
        // the buffer — chunks_exact(2)/from_le_bytes has no alignment
        // requirement, unlike bytemuck::cast_slice::<u16>, which the fused
        // decode must not panic on.
        let original: Vec<f32> = (0..32).map(|i| i as f32).collect();
        let mut buf = vec![0xAAu8];
        for &f in &original {
            let bits = (f.to_bits() >> 16) as u16;
            buf.extend_from_slice(&bits.to_le_bytes());
        }
        let misaligned = &buf[1..65]; // 32 * 2 = 64 bytes, odd start offset

        let result = std::panic::catch_unwind(|| requant_bf16_to_q8_0(misaligned, false));
        assert!(
            result.is_ok(),
            "requant_bf16_to_q8_0 must not panic on misaligned input"
        );
        let out = result
            .unwrap()
            .expect("well-formed 64-byte input must decode");

        let blocks: &[BlockQ8_0] = bytemuck::cast_slice(&out);
        assert_eq!(blocks.len(), 1);
        let mut dequantized = vec![0f32; 32];
        dequantize_q8_0_blocks(blocks, &mut dequantized);

        // Must match quantizing the same values directly (same block
        // count/order, no corruption from the misaligned read).
        let arr: [f32; 32] = original.clone().try_into().unwrap();
        let expected = quantize_q8_0(&arr);
        assert_eq!(out, bytemuck::bytes_of(&expected));
        for (got, want) in dequantized.iter().zip(original.iter()) {
            assert!((got - want).abs() <= 1.0, "got {got}, want {want}");
        }
    }

    // Note: an end-to-end "odd-length expert falls back to raw copy" test
    // is not constructible with a valid on-disk fixture: `Tensor::new`
    // itself enforces `bytes.len() == numel * dtype_size`, and BF16's
    // element size (2) means `numel * 2` is always even for any real
    // tensor — the only way `raw.len()` is odd is a corrupt spec, which
    // (post Fix 1(a)/1(c)) can no longer arise from a real header, and
    // which would fail equally in the raw-copy path's own `Tensor::new`
    // call, not just requant. `requant_bf16_to_q8_0`'s panic-free behavior
    // is covered directly above instead, per the fix spec's fallback
    // instruction.

    // --- Fix 2: bytes_read counts disk bytes, not post-requant size -----

    #[test]
    fn requant_bytes_read_counts_disk_bytes_resident_counts_quantized() {
        let (_dir, st, specs) = safetensors_test_fixture();
        let disk_bytes: usize = specs[0].gate.len + specs[0].up.len + specs[0].down.len;
        let store = ExpertStore::new(
            Arc::new(WeightSource::SafeTensors(st)),
            StreamingConfig {
                enabled: true,
                cache: CacheMode::Lru,
                budget_bytes: Some(1 << 20),
                requant: Some(RequantMode::Q8_0),
                ..Default::default()
            },
        );
        store.register_layer(0, specs);
        let got = store.get_many(0, &[0]).unwrap();
        let quantized_bytes = got[0].bytes;
        // Sanity: requant actually shrank the cached size vs. disk size.
        assert!(quantized_bytes < disk_bytes);

        let s = store.stats();
        assert_eq!(s.bytes_read, disk_bytes as u64);
        assert_eq!(s.resident_bytes, quantized_bytes as u64);
    }

    // --- Fix 3: requant numerical round-trip oracle ----------------------

    #[test]
    fn requant_q8_0_roundtrip_matches_original_within_tolerance() {
        use crate::safetensors::SafeTensorsDtype;
        use crate::safetensors::reader::write_test_safetensors;
        use crate::tensor::quant::{BlockQ8_0, dequantize_q8_0_blocks};

        // 128 elements (4 Q8_0 blocks), each an integer 0..128 — bf16 can
        // represent every integer in this range exactly (8 significant
        // bits), so the "widened" value is bit-identical to the original,
        // isolating the test to Q8_0's own quantization error rather than
        // also having to account for bf16 truncation error.
        let numel = 128usize;
        let original: Vec<f32> = (0..numel).map(|i| i as f32).collect();
        let bf16_bytes: Vec<u8> = original
            .iter()
            .map(|&f| (f.to_bits() >> 16) as u16)
            .flat_map(|bits| bits.to_le_bytes())
            .collect();

        let dir = tempfile::TempDir::new().unwrap();
        write_test_safetensors(
            dir.path(),
            &[
                (
                    "e0.gate",
                    vec![4, 32],
                    SafeTensorsDtype::BF16,
                    bf16_bytes.clone(),
                ),
                (
                    "e0.up",
                    vec![4, 32],
                    SafeTensorsDtype::BF16,
                    bf16_bytes.clone(),
                ),
                (
                    "e0.down",
                    vec![32, 4],
                    SafeTensorsDtype::BF16,
                    bf16_bytes.clone(),
                ),
            ],
        );
        let st = Arc::new(crate::safetensors::ShardedSafeTensors::open(dir.path()).unwrap());
        let specs = vec![ExpertSpec::new(
            st.tensor_spec("e0.gate").unwrap(),
            st.tensor_spec("e0.up").unwrap(),
            st.tensor_spec("e0.down").unwrap(),
            false,
            0.0,
        )];

        let store = ExpertStore::new(
            Arc::new(WeightSource::SafeTensors(st)),
            StreamingConfig {
                enabled: true,
                cache: CacheMode::Lru,
                budget_bytes: Some(1 << 20),
                requant: Some(RequantMode::Q8_0),
                ..Default::default()
            },
        );
        store.register_layer(0, specs);
        let got = store.get_many(0, &[0]).unwrap();
        assert_eq!(got[0].expert.gate_proj.dtype(), crate::tensor::DType::Q8_0);

        let cached_bytes = got[0].expert.gate_proj.data();
        let blocks: &[BlockQ8_0] = bytemuck::cast_slice(cached_bytes);
        assert_eq!(blocks.len(), numel / 32);
        let mut dequantized = vec![0f32; numel];
        dequantize_q8_0_blocks(blocks, &mut dequantized);

        // Deterministic garbage would not pass this: assert each dequantized
        // value is within half a Q8_0 quantization step of the true
        // original (the same tolerance the format's own rounding admits),
        // not merely "some value came out."
        for block_idx in 0..blocks.len() {
            let block_vals = &original[block_idx * 32..(block_idx + 1) * 32];
            let amax = block_vals.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            let d = amax / 127.0;
            // Half a quantization step, plus a small epsilon for f16
            // rounding of the per-block scale factor itself.
            let tol = d / 2.0 + d * 0.01 + 1e-6;
            for i in 0..32 {
                let orig = block_vals[i];
                let deq = dequantized[block_idx * 32 + i];
                assert!(
                    (orig - deq).abs() <= tol,
                    "block {block_idx} idx {i}: orig={orig} deq={deq} tol={tol}"
                );
            }
        }
    }

    // --- Phase 3: Learning cache (per-expert routing heat) ----------------

    #[test]
    fn heats_record_per_routed_access_and_decay() {
        let (_dir, f, specs) = test_fixture_n(4);
        let store = ExpertStore::new(
            Arc::new(WeightSource::Gguf(f)),
            StreamingConfig {
                enabled: true,
                cache: CacheMode::Lru,
                budget_bytes: Some(1 << 20),
                // Finding 8: heat recording is gated on `learning_active`;
                // activate it (repin > 0) so this test's heat assertions
                // still exercise the hot path they're testing.
                repin: 1,
                ..Default::default()
            },
        );
        store.register_layer(0, specs);

        store.get_many(0, &[0, 1]).unwrap(); // both +1.0
        store.get_many(0, &[0]).unwrap(); // expert 0 → 2.0 (hit still counts)
        let heats: std::collections::HashMap<_, _> = store.heat_snapshot().into_iter().collect();
        assert_eq!(heats[&(0, 0)], 2.0);
        assert_eq!(heats[&(0, 1)], 1.0);
        // Hottest-first ordering
        assert_eq!(store.heat_snapshot()[0].0, (0, 0));

        store.decay_heats();
        let heats: std::collections::HashMap<_, _> = store.heat_snapshot().into_iter().collect();
        assert!((heats[&(0, 0)] - 1.8).abs() < 1e-6);
    }

    #[test]
    fn speculative_fetch_does_not_record_heat(/* phase 7: MTP-aware exclusion */) {
        let (_dir, f, specs) = test_fixture_n(4);
        let store = ExpertStore::new(
            Arc::new(WeightSource::Gguf(f)),
            StreamingConfig {
                enabled: true,
                cache: CacheMode::Lru,
                budget_bytes: Some(1 << 20),
                // Activate learning (repin > 0) so heat recording is on the
                // hot path — otherwise both variants trivially skip it and
                // the test proves nothing.
                repin: 1,
                ..Default::default()
            },
        );
        store.register_layer(0, specs);

        // A committed fetch bumps heat (the phase-3 contract, unchanged).
        store.get_many(0, &[0]).unwrap();
        // A speculative (MTP draft) fetch must NOT bump heat: a rejected
        // draft's experts were only proposed, never committed, so counting
        // them would bias the persisted usage profile toward experts the
        // main model rejected. It still FETCHES (warms the cache) — only the
        // heat write is suppressed.
        store.get_many_speculative(0, &[1]).unwrap();
        // And a speculative RE-fetch of a committed expert must leave that
        // expert's already-earned heat untouched, not add to it.
        store.get_many_speculative(0, &[0]).unwrap();

        let heats: std::collections::HashMap<_, _> = store.heat_snapshot().into_iter().collect();
        assert_eq!(
            heats.get(&(0, 0)).copied(),
            Some(1.0),
            "committed access earns heat 1.0; the later speculative re-fetch \
             of the same expert must not raise it to 2.0"
        );
        assert_eq!(
            heats.get(&(0, 1)).copied(),
            None,
            "an expert touched ONLY by a speculative fetch must have no heat \
             entry at all — it never entered the learned usage profile"
        );

        // The speculative fetches still warmed the cache: expert 1 is now
        // resident, so a subsequent committed fetch of it is a hit that DOES
        // earn heat (drafting warms; committing learns).
        store.get_many(0, &[1]).unwrap();
        let heats: std::collections::HashMap<_, _> = store.heat_snapshot().into_iter().collect();
        assert_eq!(
            heats.get(&(0, 1)).copied(),
            Some(1.0),
            "a committed fetch after a speculative warm-up must earn heat"
        );
    }

    #[test]
    fn speculative_fetch_does_not_record_heat_in_view_only_mode(/* phase 7 */) {
        // The ViewOnly path has its OWN two heat-bump sites (pinned-hit and
        // the always-a-miss non-pinned access), separate from the LRU path
        // the test above drives. Every non-pinned ViewOnly access is a
        // disk-backed miss that bumps heat, so a draft over a ViewOnly store
        // would add one heat point per draft-expert per token if the gate
        // were missing here — this pins that gate.
        let (_dir, f, specs) = test_fixture_n(2);
        let store = ExpertStore::new(
            Arc::new(WeightSource::Gguf(f)),
            StreamingConfig {
                enabled: true,
                cache: CacheMode::ViewOnly,
                // repin activates learning; it's inert in ViewOnly (no pinned
                // tier to grow/swap) so it doesn't change what's exercised.
                repin: 1,
                ..Default::default()
            },
        );
        store.register_layer(0, specs);

        store.get_many(0, &[0]).unwrap(); // committed miss → heat 1.0
        store.get_many_speculative(0, &[1]).unwrap(); // speculative miss → no heat
        let heats: std::collections::HashMap<_, _> = store.heat_snapshot().into_iter().collect();
        assert_eq!(
            heats.get(&(0, 0)).copied(),
            Some(1.0),
            "a committed ViewOnly access must earn heat"
        );
        assert_eq!(
            heats.get(&(0, 1)).copied(),
            None,
            "a speculative ViewOnly access must record no heat (its own \
             miss-path gate, distinct from the LRU path)"
        );
    }

    #[test]
    fn speculative_fetch_does_not_record_heat_on_pinned_tier(/* phase 7 */) {
        // The pinned-tier hit is a THIRD heat-bump site, distinct from the
        // LRU entry/miss sites. A draft that routes to a pinned (hot) expert
        // must not keep bumping its heat, or a hot expert would ride its own
        // draft traffic even higher and never age out.
        let (_dir, f, specs) = test_fixture_n(4);
        let store = ExpertStore::new(
            Arc::new(WeightSource::Gguf(f)),
            StreamingConfig {
                enabled: true,
                cache: CacheMode::Lru,
                budget_bytes: Some(1 << 20),
                repin: 1,
                ..Default::default()
            },
        );
        store.register_layer(0, specs);

        // Pin expert 0 so subsequent accesses take the pinned-hit branch.
        store.pin_experts(&[(0, 0)], 1 << 20).unwrap();

        // A committed pinned hit bumps heat.
        store.get_many(0, &[0]).unwrap();
        let after_committed = store
            .heat_snapshot()
            .into_iter()
            .collect::<std::collections::HashMap<_, _>>()
            .get(&(0, 0))
            .copied();
        assert_eq!(
            after_committed,
            Some(1.0),
            "a committed pinned hit must earn heat"
        );

        // A speculative pinned hit must NOT raise it.
        store.get_many_speculative(0, &[0]).unwrap();
        let after_speculative = store
            .heat_snapshot()
            .into_iter()
            .collect::<std::collections::HashMap<_, _>>()
            .get(&(0, 0))
            .copied();
        assert_eq!(
            after_speculative,
            Some(1.0),
            "a speculative pinned hit must leave the pinned expert's heat \
             unchanged (pinned-tier gate, distinct from the LRU path)"
        );
    }

    #[test]
    fn heats_record_in_view_only_mode_too() {
        let (_dir, f, specs) = test_fixture_n(2);
        let store = ExpertStore::new(
            Arc::new(WeightSource::Gguf(f)),
            StreamingConfig {
                enabled: true,
                cache: CacheMode::ViewOnly,
                // Finding 8: activate learning (repin > 0) so heat recording
                // isn't skipped. (repin is inert in ViewOnly — pin_experts
                // errors, and there's no pinned tier to grow/swap — so this
                // doesn't change what the test is exercising.)
                repin: 1,
                ..Default::default()
            },
        );
        store.register_layer(0, specs);
        store.get_many(0, &[1]).unwrap();
        assert_eq!(store.heat_snapshot()[0], ((0, 1), 1.0));
    }

    // --- Phase 3: never-evicted pinned tier -------------------------------

    #[test]
    fn pinned_experts_never_evict_and_count_pin_hits() {
        let (_dir, f, specs) = test_fixture_n(4);
        let per_expert: usize = specs[0].gate.len + specs[0].up.len + specs[0].down.len;
        let store = ExpertStore::new(
            Arc::new(WeightSource::Gguf(f)),
            StreamingConfig {
                enabled: true,
                cache: CacheMode::Lru,
                // Finding 1: `effective_pin_budget()` carves the top_k=1
                // working-set floor (2 * per_expert) out of `budget_bytes`
                // before any of it is available to pin, so the budget here
                // must cover the floor plus room for exactly one pinned
                // expert (3 * per_expert), not just one expert's worth.
                budget_bytes: Some((3 * per_expert) as u64),
                ..Default::default()
            },
        );
        store.register_layer(0, specs);

        let pinned = store
            .pin_experts(&[(0, 3)], (2 * per_expert) as u64)
            .unwrap();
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

    /// Finding 1: `pin_experts` is a public API and its `budget` argument
    /// must never be trusted on its own — the store must clamp itself to
    /// `effective_pin_budget()` (and therefore `budget_bytes`) regardless of
    /// what the caller passes. A budget far larger than what the shared
    /// streaming budget can actually afford to pin must not be able to push
    /// `pinned_bytes` past that cap.
    #[test]
    fn pin_experts_clamps_to_shared_budget_regardless_of_caller_argument() {
        let (_dir, f, specs) = test_fixture_n(4);
        let per_expert: usize = specs[0].gate.len + specs[0].up.len + specs[0].down.len;
        // Working-set floor (top_k=1) = 2 * per_expert; budget_bytes leaves
        // room for exactly one pinned expert on top of that floor.
        let budget_bytes = (3 * per_expert) as u64;
        let store = ExpertStore::new(
            Arc::new(WeightSource::Gguf(f)),
            StreamingConfig {
                enabled: true,
                cache: CacheMode::Lru,
                budget_bytes: Some(budget_bytes),
                ..Default::default()
            },
        );
        store.register_layer(0, specs);

        // Caller passes a `budget` far larger than the store can actually
        // afford (room for all 4 experts), and asks to pin all 4 keys.
        let huge_budget = (100 * per_expert) as u64;
        let pinned = store
            .pin_experts(&[(0, 0), (0, 1), (0, 2), (0, 3)], huge_budget)
            .unwrap();

        // Only what `effective_pin_budget()` allows (exactly 1 expert) may
        // actually get pinned, no matter what `budget` said.
        assert_eq!(pinned, per_expert as u64);
        let s = store.stats();
        assert_eq!(s.pinned_bytes, per_expert as u64);
        assert!(
            s.pinned_bytes <= budget_bytes,
            "pinned_bytes {} must not exceed budget_bytes {budget_bytes}",
            s.pinned_bytes
        );
        // Core phase-3 invariant: total resident never exceeds budget_bytes.
        assert!(
            s.resident_bytes + s.pinned_bytes <= budget_bytes,
            "resident {} + pinned {} must not exceed budget_bytes {budget_bytes}",
            s.resident_bytes,
            s.pinned_bytes
        );

        // A second call, still with a caller-supplied budget far larger than
        // what's available, must not push pinned_bytes any further — the
        // pin-budget cap is already exhausted.
        let pinned_again = store.pin_experts(&[(0, 1)], huge_budget).unwrap();
        assert_eq!(pinned_again, 0);
        let s = store.stats();
        assert_eq!(s.pinned_bytes, per_expert as u64);
        assert!(s.resident_bytes + s.pinned_bytes <= budget_bytes);
    }

    /// A pin that pushes resident+pinned over the shared budget first
    /// drains reclaimable `evicted_pending` entries: their bytes are still
    /// counted in `resident_bytes`, and evicting against that stale total
    /// would drop live LRU entries for no reason.
    #[test]
    fn pin_drains_reclaimed_before_evicting_to_budget() {
        let (_dir, f, specs) = test_fixture_n(4);
        let per_expert: usize = specs[0].gate.len + specs[0].up.len + specs[0].down.len;
        // Floor (top_k=1) = 2 experts, so the pin cap is exactly 1 expert.
        let budget_bytes = (3 * per_expert) as u64;
        let store = ExpertStore::new(
            Arc::new(WeightSource::Gguf(f)),
            StreamingConfig {
                enabled: true,
                cache: CacheMode::Lru,
                budget_bytes: Some(budget_bytes),
                ..Default::default()
            },
        );
        store.register_layer(0, specs);
        let held = store.get_many(0, &[1]).unwrap().remove(0);
        drop(store.get_many(0, &[2]).unwrap());
        drop(store.get_many(0, &[3]).unwrap());
        {
            // Move expert 1 out of the LRU tier while held (as an eviction of
            // a held entry does), then release the hold: it is reclaimable,
            // but its bytes are still counted until the next drain.
            let mut cache = store.inner.cache.lock().unwrap();
            let entry = cache.remove_entry(&(0, 1)).expect("expert 1 is resident");
            cache.evicted_pending.push(entry.expert);
        }
        drop(held);
        // Read the raw field: `stats()` itself drains.
        assert_eq!(
            store.inner.cache.lock().unwrap().stats.resident_bytes,
            budget_bytes
        );

        let pinned = store.pin_experts(&[(0, 0)], budget_bytes).unwrap();
        assert_eq!(pinned, per_expert as u64);
        let cache = store.inner.cache.lock().unwrap();
        assert!(cache.evicted_pending.is_empty(), "reclaimed by the pin");
        assert!(
            cache.entries.contains_key(&(0, 2)) && cache.entries.contains_key(&(0, 3)),
            "live LRU entries must survive: the live total fits the budget"
        );
        assert_eq!(
            cache.stats.resident_bytes + cache.stats.pinned_bytes,
            budget_bytes
        );
    }

    #[test]
    fn pin_respects_budget_and_order() {
        let (_dir, f, specs) = test_fixture_n(4);
        let per_expert: usize = specs[0].gate.len + specs[0].up.len + specs[0].down.len;
        let store = ExpertStore::new(
            Arc::new(WeightSource::Gguf(f)),
            StreamingConfig {
                enabled: true,
                cache: CacheMode::Lru,
                budget_bytes: Some(1 << 20),
                ..Default::default()
            },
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

    // --- Task 5: auto-pin at load -----------------------------------------

    #[test]
    fn auto_pin_seeds_from_usage_file_hottest_first() {
        let dir = tempfile::TempDir::new().unwrap();
        let usage_path = dir.path().join("m.llrs-usage");
        let (_fdir, f, specs) = test_fixture_n(4);
        let per_expert: usize = specs[0].gate.len + specs[0].up.len + specs[0].down.len;

        let store = ExpertStore::new(
            Arc::new(WeightSource::Gguf(f)),
            StreamingConfig {
                enabled: true,
                cache: CacheMode::Lru,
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
        }
        .save(&usage_path)
        .unwrap();

        let pinned = store.auto_pin().unwrap();
        assert_eq!(pinned, (2 * per_expert) as u64);
        store.get_many(0, &[2, 0, 1]).unwrap();
        let s = store.stats();
        assert_eq!(s.pin_hits, 2); // 2 and 0 from pinned tier
        // Seeded heats survive (2 now 10.0 after the +1 access bump).
        let heats: std::collections::HashMap<_, _> = store.heat_snapshot().into_iter().collect();
        assert!((heats[&(0, 2)] - 10.0).abs() < 1e-6);
    }

    #[test]
    fn auto_pin_cold_starts_on_missing_or_mismatched_file() {
        let (_fdir, f, specs) = test_fixture_n(2);
        let dir = tempfile::TempDir::new().unwrap();
        let store = ExpertStore::new(
            Arc::new(WeightSource::Gguf(f)),
            StreamingConfig {
                enabled: true,
                cache: CacheMode::Lru,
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

    #[test]
    fn auto_pin_seeds_heats_in_view_only_without_pinning() {
        // ViewOnly must not clobber a learned profile: a debug ViewOnly run
        // should still seed heats from the usage file (so its own
        // on_generation_end save extends the profile rather than starting
        // from a blank slate), while pinning stays a no-op since views own
        // nothing.
        let dir = tempfile::TempDir::new().unwrap();
        let usage_path = dir.path().join("m.llrs-usage");
        let (_fdir, f, specs) = test_fixture_n(4);

        let store = ExpertStore::new(
            Arc::new(WeightSource::Gguf(f)),
            StreamingConfig {
                enabled: true,
                cache: CacheMode::ViewOnly,
                usage_file: Some(usage_path.clone()),
                ..Default::default()
            },
        );
        store.register_layer(0, specs);

        UsageFile {
            fingerprint: store.fingerprint(),
            heats: vec![(0, 2, 9.0), (0, 0, 5.0)],
        }
        .save(&usage_path)
        .unwrap();

        let pinned = store.auto_pin().unwrap();
        assert_eq!(pinned, 0); // ViewOnly never pins
        assert_eq!(store.stats().pinned_bytes, 0);

        // But heats were seeded from the file.
        let heats: std::collections::HashMap<_, _> = store.heat_snapshot().into_iter().collect();
        assert!((heats[&(0, 2)] - 9.0).abs() < 1e-6);
        assert!((heats[&(0, 0)] - 5.0).abs() < 1e-6);
    }

    #[test]
    fn heat_snapshot_breaks_ties_deterministically_by_layer_expert() {
        let (_fdir, f, specs) = test_fixture_n(4);
        let store = ExpertStore::new(
            Arc::new(WeightSource::Gguf(f)),
            StreamingConfig {
                enabled: true,
                cache: CacheMode::Lru,
                budget_bytes: Some(1 << 20),
                // Finding 8: activate learning so heat recording isn't
                // skipped.
                repin: 1,
                ..Default::default()
            },
        );
        store.register_layer(0, specs);

        // Two experts with equal heat: (0,1) and (0,3) via equal-count access.
        store.get_many(0, &[3]).unwrap();
        store.get_many(0, &[1]).unwrap();
        store.get_many(0, &[2]).unwrap();

        let snapshot = store.heat_snapshot();
        // All three have heat 1.0 (single access each); tie-break must order
        // them by (layer, expert) ascending regardless of access order.
        let tied: Vec<_> = snapshot
            .iter()
            .filter(|&&(_, h)| (h - 1.0).abs() < 1e-6)
            .map(|&(k, _)| k)
            .collect();
        assert_eq!(tied, vec![(0, 1), (0, 2), (0, 3)]);
    }

    #[test]
    fn repin_swaps_hotter_streamed_for_coldest_pinned_with_hysteresis() {
        let dir = tempfile::TempDir::new().unwrap();
        let (_fdir, f, specs) = test_fixture_n(4);
        let per_expert: usize = specs[0].gate.len + specs[0].up.len + specs[0].down.len;
        let store = ExpertStore::new(
            Arc::new(WeightSource::Gguf(f)),
            StreamingConfig {
                enabled: true,
                cache: CacheMode::Lru,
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
        for _ in 0..10 {
            store.get_many(0, &[3]).unwrap();
        }
        // heat(0,3) = 10.0 (1 miss + 9 hits, each +1.0).
        store.get_many(0, &[0]).unwrap(); // pinned hit: heat(0,0) = 1.0 (pin itself isn't an access)

        store.on_generation_end();
        // Repin, one iteration at a time (config.repin = 4, loop breaks early
        // once a call makes no swap):
        //   iter 1: hottest unpinned = (0,3) heat=10.0; coldest pinned =
        //     (0,0) heat=1.0. 10.0 >= 1.25*1.0=1.25 -> swap. repin_swaps=1.
        //     Now pinned={(0,3)}, unpinned heats={(0,0): 1.0}.
        //   iter 2: hottest unpinned = (0,0) heat=1.0; coldest pinned =
        //     (0,3) heat=10.0. 1.0 >= 1.25*10.0=12.5 is false -> no swap,
        //     loop breaks. repin_swaps stays 1.
        // Then decay_heats(): heat(0,0) = 1.0*0.9 = 0.9, heat(0,3) = 10.0*0.9 = 9.0.
        let s = store.stats();
        assert_eq!(s.repin_swaps, 1);
        // Expert 3 now pinned: fetching it is a pin hit, not a miss.
        let before = store.stats().pin_hits;
        store.get_many(0, &[3]).unwrap();
        assert_eq!(store.stats().pin_hits, before + 1);
        // Usage file was written.
        assert!(dir.path().join("u.llrs-usage").exists());

        // Hysteresis: near-equal heats do NOT swap.
        // After the get_many above, heat(0,3) = 9.0 + 1.0 = 10.0 (pin hit).
        // heat(0,1) after this call = 1.0 (fresh LRU miss); heat(0,0) is
        // still 0.9 from the decay above (unreferenced since).
        store.get_many(0, &[1]).unwrap();
        // hottest unpinned = max(heat(0,0)=0.9, heat(0,1)=1.0) = 1.0.
        // coldest pinned = heat(0,3) = 10.0. 1.0 >= 1.25*10.0=12.5 is false,
        // so on_generation_end's repin makes no swap.
        let swaps = store.stats().repin_swaps;
        store.on_generation_end();
        assert_eq!(store.stats().repin_swaps, swaps);
    }

    // --- Finding 1: shared pinned+LRU budget ------------------------------

    #[test]
    fn shared_budget_never_exceeded_by_pinned_plus_resident() {
        let dir = tempfile::TempDir::new().unwrap();
        let usage_path = dir.path().join("m.llrs-usage");
        let (_fdir, f, specs) = test_fixture_n(8);
        let per_expert: usize = specs[0].gate.len + specs[0].up.len + specs[0].down.len;
        // Budget for exactly 3 experts total (pinned + LRU combined).
        let budget = (per_expert * 3) as u64;

        let store = ExpertStore::new(
            Arc::new(WeightSource::Gguf(f)),
            StreamingConfig {
                enabled: true,
                cache: CacheMode::Lru,
                budget_bytes: Some(budget),
                usage_file: Some(usage_path.clone()),
                // No explicit pin_budget: auto-derive (budget - floor(1)),
                // which — pre-fix — used to be ADDITIVE to `budget` (finding
                // 1's bug). All 8 experts listed hot so auto_pin has plenty
                // to try to pin.
                ..Default::default()
            },
        );
        store.register_layer(0, specs);

        UsageFile {
            fingerprint: store.fingerprint(),
            heats: (0..8u32).map(|e| (0u32, e, 8.0 - e as f32)).collect(),
        }
        .save(&usage_path)
        .unwrap();

        store.auto_pin().unwrap();
        assert!(
            store.stats().resident_bytes + store.stats().pinned_bytes <= budget,
            "resident {} + pinned {} exceeded budget {budget}",
            store.stats().resident_bytes,
            store.stats().pinned_bytes
        );
        assert!(
            store.stats().pinned_bytes > 0,
            "auto_pin should have pinned something"
        );

        // Thrash with get_many over every expert repeatedly; the shared
        // budget invariant must hold at every point, not just right after
        // auto_pin.
        for _ in 0..5 {
            for e in 0..8 {
                store.get_many(0, &[e]).unwrap();
                assert!(
                    store.stats().resident_bytes + store.stats().pinned_bytes <= budget,
                    "resident {} + pinned {} exceeded budget {budget} after accessing expert {e}",
                    store.stats().resident_bytes,
                    store.stats().pinned_bytes
                );
            }
        }
        // Pinned experts must still be served as pin_hits (never evicted,
        // never re-fetched as a miss).
        assert!(store.stats().pin_hits > 0);
    }

    // --- Finding 3: pin_experts/auto_pin check size BEFORE materializing --

    #[test]
    fn auto_pin_with_partial_budget_fetches_exactly_what_fits() {
        let dir = tempfile::TempDir::new().unwrap();
        let usage_path = dir.path().join("m.llrs-usage");
        let (_fdir, f, specs) = test_fixture_n(4);
        let per_expert: usize = specs[0].gate.len + specs[0].up.len + specs[0].down.len;

        let store = ExpertStore::new(
            Arc::new(WeightSource::Gguf(f)),
            StreamingConfig {
                enabled: true,
                cache: CacheMode::Lru,
                budget_bytes: Some(1 << 20),
                usage_file: Some(usage_path.clone()),
                pin_budget: Some((2 * per_expert) as u64), // room for exactly 2 of 4
                ..Default::default()
            },
        );
        store.register_layer(0, specs);

        // All 4 experts hot, hottest-first order 3,2,1,0.
        UsageFile {
            fingerprint: store.fingerprint(),
            heats: vec![(0, 3, 4.0), (0, 2, 3.0), (0, 1, 2.0), (0, 0, 1.0)],
        }
        .save(&usage_path)
        .unwrap();

        let before = store.stats().bytes_read;
        let pinned = store.auto_pin().unwrap();
        assert_eq!(pinned, (2 * per_expert) as u64);
        assert_eq!(store.stats().pinned_bytes, (2 * per_expert) as u64);
        // Finding 3(a): the two experts that didn't fit must never have been
        // materialized/read off disk at all — bytes_read only reflects the
        // 2 experts that were actually pinned, not 4.
        assert_eq!(store.stats().bytes_read - before, (2 * per_expert) as u64);
    }

    // --- Finding 7: repin can grow an empty pinned tier -------------------

    #[test]
    fn repin_grows_empty_pinned_tier_when_room_available() {
        let (_fdir, f, specs) = test_fixture_n(4);
        let per_expert: usize = specs[0].gate.len + specs[0].up.len + specs[0].down.len;
        let store = ExpertStore::new(
            Arc::new(WeightSource::Gguf(f)),
            StreamingConfig {
                enabled: true,
                cache: CacheMode::Lru,
                budget_bytes: Some(1 << 20),
                pin_budget: Some((2 * per_expert) as u64),
                repin: 8, // plenty of live-repin attempts per generation
                ..Default::default()
            },
        );
        store.register_layer(0, specs);
        assert_eq!(store.stats().pinned_bytes, 0);

        // Route heat onto experts 0 and 1 (no auto-pin / pin_budget=0 used
        // to pin nothing pre-flight — this must come purely from live
        // repin's grow path since the tier starts empty).
        store.get_many(0, &[0]).unwrap();
        store.get_many(0, &[1]).unwrap();
        store.get_many(0, &[0]).unwrap(); // 0 hotter than 1

        store.on_generation_end();

        assert!(
            store.stats().pinned_bytes > 0,
            "empty pinned tier + repin>0 + room under the pin budget must grow, not stay empty"
        );
        // Everything pinned must stay within the pin-budget cap.
        assert!(store.stats().pinned_bytes <= (2 * per_expert) as u64);

        // Confirm the grown expert(s) are actually served as pin hits now.
        let before = store.stats().pin_hits;
        store.get_many(0, &[0]).unwrap();
        assert!(store.stats().pin_hits > before || store.stats().pinned_bytes >= per_expert as u64);
    }

    /// C1 regression: `chunk_union_by_budget` must pack against the LRU tier's
    /// CURRENT headroom (`budget_bytes - pinned_bytes`), NOT the full budget.
    ///
    /// Because `MoeLayer::forward_batch` holds every chunk's `Arc` alive across
    /// the whole union and evictions of still-referenced entries don't reclaim
    /// `resident_bytes` (they land in `evicted_pending`), a chunker that packed
    /// against the full budget let peak live footprint reach `pinned_bytes +
    /// budget_bytes` ≈ 2× budget → OOM on DeepSeek V3. The invariant every
    /// returned chunk must satisfy is therefore: sum of its NON-pinned expert
    /// bytes ≤ `budget_bytes - pinned_bytes`.
    ///
    /// Discrimination (proves the test is non-vacuous vs the pre-fix chunker):
    /// per-expert = 384 B, budget = 6×384 = 2304 B, floor(top_k=1) = 2×384 =
    /// 768 B, so `effective_pin_budget` = 2304 − 768 = 4×384; pinning experts
    /// 0/1/2 sets `pinned_bytes` = 3×384 = 1152 B and headroom = 1152 B (3
    /// experts). Union = experts 0..12.
    ///   - PRE-FIX (packs against full 2304 B, counts pinned ids too):
    ///     chunks `[[0,1,2,3,4,5],[6,7,8,9,10,11]]`; chunk 1's non-pinned bytes
    ///     = 6×384 = 2304 B > 1152 B → INVARIANT VIOLATED.
    ///   - POST-FIX (packs against 1152 B headroom, pinned ids cost 0):
    ///     chunks `[[0,1,2,3,4,5],[6,7,8],[9,10,11]]`; every chunk's non-pinned
    ///     bytes = 3×384 = 1152 B ≤ 1152 B → invariant HOLDS. Chunk 0 carries 6
    ///     ids but only 1152 non-pinned bytes, proving pinned ids pack for free.
    #[test]
    fn chunk_union_packs_against_lru_headroom_not_full_budget() {
        let (_dir, f, specs) = test_fixture_n(12);
        let per_expert: u64 = (specs[0].gate.len + specs[0].up.len + specs[0].down.len) as u64;
        let budget_bytes = 6 * per_expert;
        let store = ExpertStore::new(
            Arc::new(WeightSource::Gguf(f)),
            StreamingConfig {
                enabled: true,
                cache: CacheMode::Lru,
                budget_bytes: Some(budget_bytes),
                ..Default::default()
            },
        );
        store.register_layer(0, specs);

        // Non-empty pinned tier: pin experts 0,1,2 (effective pin budget allows
        // 4). Pass a huge caller budget — the store clamps to what it can afford.
        let pinned_ids = [0usize, 1, 2];
        let keys: Vec<(usize, usize)> = pinned_ids.iter().map(|&e| (0, e)).collect();
        let pinned = store.pin_experts(&keys, 100 * per_expert).unwrap();
        assert_eq!(pinned, pinned_ids.len() as u64 * per_expert);
        let pinned_bytes = store.stats().pinned_bytes;
        assert_eq!(pinned_bytes, pinned_ids.len() as u64 * per_expert);
        let headroom = budget_bytes - pinned_bytes; // 1152

        // Union larger than the LRU headroom, INCLUDING the pinned ids.
        let union: Vec<usize> = (0..12).collect();
        let chunks = store.chunk_union_by_budget(0, &union);

        // The chunker must actually split (union >> headroom).
        assert!(
            chunks.len() >= 2,
            "union larger than headroom must chunk: {chunks:?}"
        );

        // Union integrity: order-preserving, every id exactly once.
        let flat: Vec<usize> = chunks.iter().flatten().copied().collect();
        assert_eq!(
            flat, union,
            "chunks must preserve union order with no drops/dupes"
        );

        // CORE INVARIANT: every chunk's non-pinned bytes fit the LRU headroom.
        let is_pinned = |id: &usize| pinned_ids.contains(id);
        for chunk in &chunks {
            let non_pinned_bytes: u64 =
                chunk.iter().filter(|id| !is_pinned(id)).count() as u64 * per_expert;
            assert!(
                non_pinned_bytes <= headroom,
                "chunk {chunk:?} non-pinned bytes {non_pinned_bytes} exceeds headroom \
                 {headroom} (budget {budget_bytes} - pinned {pinned_bytes})"
            );
        }

        // Pinned ids pack for free: some chunk carries more total bytes (id
        // count × per_expert) than the headroom, yet stays within the invariant
        // because its pinned ids cost nothing. (Pre-fix, pinned bytes counted,
        // so no chunk could exceed headroom in total id-bytes this way.)
        assert!(
            chunks
                .iter()
                .any(|c| c.len() as u64 * per_expert > headroom),
            "expected a chunk whose pinned ids let it exceed the headroom in \
             raw id-bytes: {chunks:?}"
        );
    }

    /// Packed bytes and resident bytes differ fourfold for NVFP4, and the
    /// floor is built from the resident figure. Budgeting on `len` would
    /// admit a budget that cannot hold one expert, and the store would
    /// then thrash a layer it promised to keep.
    #[test]
    fn nvfp4_working_set_floor_is_four_times_the_packed_sum() {
        let (_dir, st, specs) = super::nvfp4_test_fixture(2);
        let packed: usize = specs[0].gate.len + specs[0].up.len + specs[0].down.len;
        let resident: usize = specs[0].gate.resident_bytes()
            + specs[0].up.resident_bytes()
            + specs[0].down.resident_bytes();
        assert_eq!(
            resident,
            4 * packed,
            "BF16 out, two E2M1 values per byte in"
        );

        let source = Arc::new(WeightSource::SafeTensors(st));
        let mk = |budget: u64| {
            let store = ExpertStore::new(
                Arc::clone(&source),
                StreamingConfig {
                    enabled: true,
                    cache: CacheMode::Lru,
                    budget_bytes: Some(budget),
                    ..Default::default()
                },
            );
            store.register_layer(0, specs.clone());
            store
        };

        let floor = 2 * resident as u64; // top_k=1 x largest expert x 2 headroom.
        // The gap between the two accountings is exactly what this test
        // exists for: a budget in it is accepted iff the floor was built
        // from `len`.
        let packed_floor = 2 * packed as u64;
        let between = (packed_floor + floor) / 2;
        assert!(packed_floor < between && between < floor);
        let err = mk(between).validate_budget(1).unwrap_err();
        assert!(
            err.contains(&floor.to_string()),
            "the refusal must name the resident-bytes floor: {err}"
        );
        assert!(mk(floor).validate_budget(1).is_ok());
    }

    /// ...and the same figure has to drive eviction, or a budget sized for
    /// one expert quietly holds four packed ones and overruns memory by
    /// 4x at fetch time.
    #[test]
    fn nvfp4_eviction_counts_the_bf16_expansion() {
        let (_dir, st, specs) = super::nvfp4_test_fixture(2);
        let resident: usize = specs[0].gate.resident_bytes()
            + specs[0].up.resident_bytes()
            + specs[0].down.resident_bytes();
        let source = Arc::new(WeightSource::SafeTensors(st));
        // Exactly one BF16-expanded expert -- four packed ones.
        let store = ExpertStore::new(
            source,
            StreamingConfig {
                enabled: true,
                cache: CacheMode::Lru,
                budget_bytes: Some(resident as u64),
                ..Default::default()
            },
        );
        store.register_layer(0, specs);

        drop(store.get_many(0, &[0]).unwrap());
        assert_eq!(store.stats().evictions, 0, "the first expert fits exactly");
        assert_eq!(store.stats().resident_bytes, resident as u64);

        drop(store.get_many(0, &[1]).unwrap());
        let s = store.stats();
        assert_eq!(
            s.evictions, 1,
            "the second expert must displace the first; on packed accounting \
             this budget would have held four"
        );
        assert_eq!(s.resident_bytes, resident as u64);
    }

    /// The ViewOnly refusal in `materialize_view`. `set_streaming`
    /// upgrades ViewOnly to Lru before a store is ever built for an NVFP4
    /// checkpoint (`nvfp4_view_only_streaming_is_upgraded_to_lru` in
    /// `tests/safetensors_nvfp4.rs` is what makes that true), so this is
    /// the branch's only reachable caller -- and the alternative to
    /// refusing is a zero-copy "BF16" tensor pointing at packed nibbles.
    #[test]
    fn nvfp4_cannot_be_served_as_a_zero_copy_view() {
        let (_dir, st, specs) = super::nvfp4_test_fixture(1);
        let name = specs[0].gate.name.clone();
        let source = Arc::new(WeightSource::SafeTensors(st));
        let store = ExpertStore::new(
            source,
            StreamingConfig {
                enabled: true,
                cache: CacheMode::ViewOnly,
                ..Default::default()
            },
        );
        store.register_layer(0, specs);

        let err = store.get_many(0, &[0]).unwrap_err();
        assert!(
            err.contains(&name),
            "the refusal must name the tensor it could not view: {err}"
        );
        assert!(
            err.contains("--streaming-cache lru"),
            "the refusal must name the flag that fixes it: {err}"
        );
    }

    /// A companion whose recorded placement does not address real bytes is
    /// a corrupt spec, and the fetch that trips over it must say which
    /// tensor's companion it was: the offset alone is unattributable among
    /// tens of thousands of specs.
    #[test]
    fn a_corrupt_nvfp4_scale_placement_is_reported_by_name() {
        let (_dir, st, mut specs) = super::nvfp4_test_fixture(1);
        let name = specs[0].gate.name.clone();
        specs[0].gate.nvfp4.as_mut().unwrap().scale_offset = u64::MAX / 2;
        let source = Arc::new(WeightSource::SafeTensors(st));
        let store = ExpertStore::new(
            source,
            StreamingConfig {
                enabled: true,
                cache: CacheMode::Lru,
                budget_bytes: Some(1 << 20),
                ..Default::default()
            },
        );
        store.register_layer(0, specs);

        let err = store.get_many(0, &[0]).unwrap_err();
        assert!(
            err.contains(&name) && err.contains("block-scale companion"),
            "the failure must name the tensor and what the bad range was: {err}"
        );
    }

    fn lru_store(f: Arc<GgufFile>, budget: u64) -> ExpertStore {
        ExpertStore::new(
            Arc::new(WeightSource::Gguf(f)),
            StreamingConfig {
                enabled: true,
                cache: CacheMode::Lru,
                budget_bytes: Some(budget),
                ..Default::default()
            },
        )
    }

    /// The I/O pools degrade instead of panicking when the OS refuses
    /// threads: retry with one worker, and give up (no dedicated pool) only
    /// if that fails too.
    #[test]
    fn select_io_pool_retries_with_one_thread_then_falls_back_to_none() {
        let mut asked = Vec::new();
        let got = select_io_pool(4, "test", |n| {
            asked.push(n);
            Err::<(), _>("refused")
        });
        assert!(got.is_none());
        assert_eq!(asked, vec![4, 1]);

        let mut asked = Vec::new();
        let got = select_io_pool(4, "test", |n| {
            asked.push(n);
            if n == 1 { Ok(n) } else { Err("refused") }
        });
        assert_eq!(got, Some(1));
        assert_eq!(asked, vec![4, 1]);

        let mut asked = Vec::new();
        let got = select_io_pool(1, "test", |n| {
            asked.push(n);
            Err::<(), _>("refused")
        });
        assert!(got.is_none());
        assert_eq!(asked, vec![1], "a one-thread request is not retried");

        assert_eq!(select_io_pool(3, "test", Ok::<_, String>), Some(3));
    }

    /// A store whose I/O pool could not be spawned still serves demand
    /// fetches (with and without `on_ready`) and pins, reading on the
    /// global pool / calling thread instead.
    #[test]
    fn a_store_without_an_io_pool_still_reads() {
        let (_dir, f, specs) = test_fixture_n(4);
        let mut store = lru_store(f, 1 << 20);
        Arc::get_mut(&mut store.inner)
            .expect("no prefetch pool holds the inner")
            .io_pool = None;
        store.register_layer(0, specs);
        let got = store.get_many(0, &[0, 1]).unwrap();
        assert_eq!(got[1].expert.gate_proj.as_f32().unwrap()[0], 1000.0);
        let got = store.get_many_with(0, &[2, 1], false, &|_, _| {}).unwrap();
        assert_eq!(got[0].expert.gate_proj.as_f32().unwrap()[0], 2000.0);
        assert!(store.pin_experts(&[(0, 3)], u64::MAX).unwrap() > 0);
        let s = store.stats();
        assert_eq!((s.hits, s.misses), (1, 3), "{s:?}");
    }

    /// A pin of an expert someone else is reading waits for that read and
    /// pins the very buffer it produced — no second disk read — and moves
    /// that buffer's resident accounting into the pinned tier (it is the
    /// same `Arc` the owner inserted into the LRU tier).
    #[test]
    fn pin_waits_on_an_inflight_read_instead_of_rereading() {
        let (_dir, f, specs) = test_fixture_n(4);
        let per_expert = (specs[2].gate.len + specs[2].up.len + specs[2].down.len) as u64;
        let store = lru_store(f, 1 << 20);
        store.register_layer(0, specs.clone());
        let entry = store.inner.materialize_owned(&specs[2]).unwrap();
        std::thread::scope(|sc| {
            // Inside the scope: a panic here drops (abandons) the claim
            // before the scope joins a fetch blocked on it, so a failing
            // assertion fails the test instead of hanging it.
            let mut claims = claim_inflight(&store, (0, 2));
            let pinner = sc.spawn(|| store.pin_experts(&[(0, 2)], u64::MAX));
            wait_for_waiters(&store, (0, 2), 1);
            // Finish the read the way the prefetch owner does: account and
            // insert it, then publish.
            let mut cache = store.inner.cache.lock().unwrap();
            cache.stats.prefetch_loads += 1;
            cache.stats.bytes_read += per_expert;
            cache.stats.resident_bytes += entry.bytes as u64;
            cache.insert_entry((0, 2), Arc::clone(&entry));
            claims.resolve_locked(&mut cache, (0, 2), &Ok(Arc::clone(&entry)));
            drop(cache);
            assert_eq!(pinner.join().unwrap().unwrap(), entry.bytes as u64);
        });
        let cache = store.inner.cache.lock().unwrap();
        assert!(Arc::ptr_eq(&cache.pinned[&(0, 2)], &entry));
        assert!(!cache.entries.contains_key(&(0, 2)));
        assert!(cache.evicted_pending.is_empty());
        assert!(cache.inflight.is_empty());
        assert_eq!(cache.stats.bytes_read, per_expert, "read once");
        assert_eq!(cache.stats.resident_bytes, 0, "{:?}", cache.stats);
        assert_eq!(cache.stats.pinned_bytes, entry.bytes as u64);
    }

    /// A pin of an expert whose demand read has landed but is not yet
    /// inserted takes that copy (charging no `bytes_read`: the demand owner
    /// does), and the owner's later insertion finds the key pinned and keeps
    /// the pinned copy.
    #[test]
    fn pin_takes_a_landed_read_and_the_owner_defers_to_it() {
        let (_dir, f, specs) = test_fixture_n(4);
        let store = lru_store(f, 1 << 20);
        store.register_layer(0, specs.clone());
        let entry = store.inner.materialize_owned(&specs[2]).unwrap();
        let mut claims = claim_inflight(&store, (0, 2));
        claims.resolve((0, 2), &Ok(Arc::clone(&entry)));
        assert_eq!(
            store.pin_experts(&[(0, 2)], u64::MAX).unwrap(),
            entry.bytes as u64
        );
        {
            let cache = store.inner.cache.lock().unwrap();
            assert!(Arc::ptr_eq(&cache.pinned[&(0, 2)], &entry));
            assert_eq!(cache.stats.bytes_read, 0, "the owner charges the read");
            // Installing the `Landed` copy makes the key resident, so the
            // pin itself retires the marker (`settle_pin_read`); the owner's
            // later `retire_landed` then finds nothing to remove.
            assert!(
                !cache.inflight.contains_key(&(0, 2)),
                "the installing pin retired the marker"
            );
        }
        let got = store.get_many(0, &[2]).unwrap();
        assert!(Arc::ptr_eq(&got[0], &entry), "served from the pin");
        assert_eq!(store.stats().pin_hits, 1);
    }

    /// A demand fetch waiting on a read that fails, when another fetch made
    /// the expert resident meanwhile, takes that resident copy instead of
    /// reading it again: an awaited hit, no `bytes_read`.
    #[test]
    fn a_failed_shared_read_is_not_reread_once_the_expert_is_resident() {
        let (_dir, f, specs) = test_fixture_n(4);
        let store = lru_store(f, 1 << 20);
        store.register_layer(0, specs.clone());
        let entry = store.inner.materialize_owned(&specs[2]).unwrap();
        std::thread::scope(|sc| {
            // Inside the scope: a panic here drops (abandons) the claim
            // before the scope joins a fetch blocked on it, so a failing
            // assertion fails the test instead of hanging it.
            let mut claims = claim_inflight(&store, (0, 2));
            let demand = sc.spawn(|| store.get_many(0, &[2]));
            wait_for_waiters(&store, (0, 2), 1);
            // Another fetch inserts the expert, then the read the demand
            // waits on fails.
            let mut cache = store.inner.cache.lock().unwrap();
            cache.stats.resident_bytes += entry.bytes as u64;
            cache.insert_entry((0, 2), Arc::clone(&entry));
            claims.resolve_locked(&mut cache, (0, 2), &Err("read failed".to_string()));
            drop(cache);
            let got = demand.join().unwrap().unwrap();
            assert!(Arc::ptr_eq(&got[0], &entry), "served the resident copy");
        });
        let s = store.stats();
        assert_eq!(
            (s.hits, s.misses, s.inflight_waits, s.bytes_read),
            (1, 0, 1, 0),
            "{s:?}"
        );
        assert!(store.inner.cache.lock().unwrap().inflight.is_empty());
    }

    /// `read_for_pin`'s counterpart: a pin waiting on a read that fails,
    /// when the expert became resident meanwhile, pins that copy (moving
    /// its LRU accounting into the pinned tier) without a second read.
    #[test]
    fn a_pin_does_not_reread_a_failed_shared_read_once_resident() {
        let (_dir, f, specs) = test_fixture_n(4);
        let store = lru_store(f, 1 << 20);
        store.register_layer(0, specs.clone());
        let entry = store.inner.materialize_owned(&specs[2]).unwrap();
        std::thread::scope(|sc| {
            // Inside the scope: a panic here drops (abandons) the claim
            // before the scope joins a fetch blocked on it, so a failing
            // assertion fails the test instead of hanging it.
            let mut claims = claim_inflight(&store, (0, 2));
            let pinner = sc.spawn(|| store.pin_experts(&[(0, 2)], u64::MAX));
            wait_for_waiters(&store, (0, 2), 1);
            let mut cache = store.inner.cache.lock().unwrap();
            cache.stats.resident_bytes += entry.bytes as u64;
            cache.insert_entry((0, 2), Arc::clone(&entry));
            claims.resolve_locked(&mut cache, (0, 2), &Err("read failed".to_string()));
            drop(cache);
            assert_eq!(pinner.join().unwrap().unwrap(), entry.bytes as u64);
        });
        let cache = store.inner.cache.lock().unwrap();
        assert!(Arc::ptr_eq(&cache.pinned[&(0, 2)], &entry));
        assert!(!cache.entries.contains_key(&(0, 2)));
        assert!(cache.inflight.is_empty());
        assert_eq!(cache.stats.bytes_read, 0, "no second read");
        assert_eq!(cache.stats.resident_bytes, 0, "{:?}", cache.stats);
        assert_eq!(cache.stats.pinned_bytes, entry.bytes as u64);
    }

    /// A duplicate id in one request is one recency access: a prefetched
    /// entry's first demand use (here at two positions) does not promote
    /// it; a later request does.
    #[test]
    fn duplicate_ids_do_not_promote_a_prefetched_entry_within_one_request() {
        let (_dir, f, specs) = test_fixture_n(4);
        let store = lru_store(f, 1 << 20);
        store.register_layer(0, specs.clone());
        let entry = store.inner.materialize_owned(&specs[1]).unwrap();
        {
            let mut cache = store.inner.cache.lock().unwrap();
            cache.stats.resident_bytes += entry.bytes as u64;
            cache.insert_entry((0, 1), Arc::clone(&entry));
            cache.prefetched.insert((0, 1));
        }
        drop(store.get_many(0, &[1, 1]).unwrap());
        {
            let cache = store.inner.cache.lock().unwrap();
            assert!(!cache.entries[&(0, 1)].protected, "first use: probation");
            assert_eq!(cache.protected_bytes, 0);
            assert_eq!((cache.stats.hits, cache.stats.prefetch_hits), (2, 1));
        }
        drop(store.get_many(0, &[1]).unwrap());
        assert!(
            store.inner.cache.lock().unwrap().entries[&(0, 1)].protected,
            "a repeat request promotes"
        );
    }

    /// With prefetch configured but no loader worker spawnable, the store
    /// runs with prefetch off: no idle split-read prefetch pool, and
    /// `prefetch_mode` reports `Off` so the forward loop skips its peek.
    #[test]
    fn a_store_without_loader_workers_reports_prefetch_off() {
        use crate::model::streaming::PrefetchMode;
        let (_dir, f, specs) = test_fixture_n(4);
        let config = StreamingConfig {
            enabled: true,
            cache: CacheMode::Lru,
            budget_bytes: Some(1 << 20),
            io_threads: 2,
            prefetch: PrefetchMode::Lookahead,
            ..Default::default()
        };
        let store = ExpertStore::with_loader_pool(
            Arc::new(WeightSource::Gguf(Arc::clone(&f))),
            config.clone(),
            |n, job| LoaderPool::with_spawner(n, job, |_, _| Err(std::io::Error::other("refused"))),
        );
        assert!(store.pool.is_none());
        assert!(store.inner.prefetch_io_pool.is_none());
        assert_eq!(store.prefetch_mode(), PrefetchMode::Off);
        store.register_layer(0, specs);
        store.prefetch(0, &[1], Priority::Speculative);
        assert_eq!(store.stats().prefetch_submitted, 0);

        let store = ExpertStore::new(Arc::new(WeightSource::Gguf(f)), config);
        assert!(store.pool.is_some());
        assert!(store.inner.prefetch_io_pool.is_some());
        assert_eq!(store.prefetch_mode(), PrefetchMode::Lookahead);
    }

    /// A pin whose own read is awaited by a demand fetch hands that fetch
    /// the pinned buffer: the demand access is a pinned `inflight_waits`
    /// hit and the bytes are charged once, to the pin.
    #[test]
    fn a_demand_fetch_waits_on_a_pins_read() {
        let (_dir, f, specs) = test_fixture_n(4);
        let per_expert = (specs[2].gate.len + specs[2].up.len + specs[2].down.len) as u64;
        let store = lru_store(f, 1 << 20);
        store.register_layer(0, specs.clone());
        // Drive `read_for_pin`'s claim by hand so the demand fetch is
        // guaranteed to subscribe before the pin's read lands.
        std::thread::scope(|sc| {
            // Inside the scope: a panic here drops (abandons) the claim
            // before the scope joins a fetch blocked on it, so a failing
            // assertion fails the test instead of hanging it.
            let mut claims = InflightClaims::new(&store.inner.cache);
            // Claim first (the classify step), then let a demand subscribe.
            store
                .inner
                .cache
                .lock()
                .unwrap()
                .inflight
                .insert((0, 2), Inflight::Reading(Vec::new()));
            claims.keys.push((0, 2));
            let demand = sc.spawn(|| store.get_many(0, &[2]));
            wait_for_waiters(&store, (0, 2), 1);
            let entry = store.inner.materialize_owned(&specs[2]).unwrap();
            let mut cache = store.inner.cache.lock().unwrap();
            settle_pin_read(
                &mut cache,
                &mut claims,
                (0, 2),
                &entry,
                true,
                per_expert,
                true,
            );
            cache.take_lru_entry_for_pin((0, 2), &entry);
            cache.stats.pinned_bytes += entry.bytes as u64;
            cache.pinned.insert((0, 2), Arc::clone(&entry));
            drop(cache);
            let got = demand.join().unwrap().unwrap();
            assert!(Arc::ptr_eq(&got[0], &entry));
        });
        let s = store.stats();
        assert_eq!(
            (s.hits, s.misses, s.pin_hits, s.inflight_waits, s.bytes_read),
            (1, 0, 1, 1, per_expert),
            "{s:?}"
        );
        assert!(store.inner.cache.lock().unwrap().inflight.is_empty());
    }

    /// Pins (explicit and live repin grow/swap) racing demand fetches and
    /// prefetches under a budget tight enough to evict keep every
    /// invariant once the store settles: nothing left in flight or awaiting
    /// reclaim, every byte counter equal to the entries it accounts, no key
    /// in both tiers, no buffer held by anyone but the cache, the hit/miss
    /// identity, the pin cap, and the shared budget.
    #[test]
    fn concurrent_pins_and_demand_fetches_hold_invariants() {
        use crate::model::streaming::{PrefetchMode, Priority};
        const ITERS: usize = 60;
        const DEMAND_THREADS: usize = 4;
        for _ in 0..4 {
            let (_dir, f, specs) = test_fixture_n(8);
            let per_expert = (specs[0].gate.len + specs[0].up.len + specs[0].down.len) as u64;
            let budget = 5 * per_expert;
            let store = ExpertStore::new(
                Arc::new(WeightSource::Gguf(f)),
                StreamingConfig {
                    enabled: true,
                    cache: CacheMode::Lru,
                    budget_bytes: Some(budget),
                    io_threads: 2,
                    repin: 4,
                    prefetch: PrefetchMode::Lookahead,
                    ..Default::default()
                },
            );
            store.register_layer(0, specs);
            let cap = store.inner.effective_pin_budget();
            assert_eq!(cap, 3 * per_expert, "budget minus a one-expert floor");
            std::thread::scope(|sc| {
                for t in 0..DEMAND_THREADS {
                    let store = &store;
                    sc.spawn(move || {
                        for i in 0..ITERS {
                            let a = (t * 3 + i) % 8;
                            let b = (a + 1 + i % 3) % 8;
                            store.prefetch(0, &[(a + 2) % 8], Priority::Speculative);
                            let got = store.get_many(0, &[a, b]).unwrap();
                            for (x, e) in got.iter().zip([a, b]) {
                                assert_eq!(
                                    x.expert.gate_proj.as_f32().unwrap()[0],
                                    (e * 1000) as f32
                                );
                            }
                        }
                    });
                }
                let store = &store;
                sc.spawn(move || {
                    for i in 0..ITERS {
                        let keys = [(0, i % 8), (0, (i * 5 + 3) % 8)];
                        store.pin_experts(&keys, u64::MAX).unwrap();
                        store.on_generation_end();
                    }
                });
            });

            // Settle: no prefetch job queued or running, then nothing in
            // flight (with the pool idle and every caller joined, nothing new
            // can be claimed).
            let pool = store.pool.as_ref().expect("prefetch pool spawned");
            let t0 = std::time::Instant::now();
            while !(pool.is_idle() && store.inner.cache.lock().unwrap().inflight.is_empty()) {
                assert!(
                    t0.elapsed().as_secs() < 5,
                    "the store did not settle: a read was left in flight"
                );
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            store.new_generation_epoch();
            {
                let mut cache = store.inner.cache.lock().unwrap();
                cache.drain_reclaimed();
                assert!(
                    cache.evicted_pending.is_empty(),
                    "nothing outside the cache holds an expert, so all is reclaimed"
                );
                let entries: u64 = cache.entries.values().map(|e| e.expert.bytes as u64).sum();
                let protected: u64 = cache
                    .entries
                    .values()
                    .filter(|e| e.protected)
                    .map(|e| e.expert.bytes as u64)
                    .sum();
                let pinned: u64 = cache.pinned.values().map(|e| e.bytes as u64).sum();
                assert_eq!(cache.stats.resident_bytes, entries, "{:?}", cache.stats);
                assert_eq!(cache.stats.pinned_bytes, pinned, "{:?}", cache.stats);
                assert_eq!(cache.protected_bytes, protected);
                assert!(cache.stats.pinned_bytes <= cap, "{:?}", cache.stats);
                for k in cache.pinned.keys() {
                    assert!(!cache.entries.contains_key(k), "{k:?} in both tiers");
                }
                for (k, e) in &cache.entries {
                    assert_eq!(Arc::strong_count(&e.expert), 1, "{k:?} still held");
                }
                for (k, p) in &cache.pinned {
                    assert_eq!(Arc::strong_count(p), 1, "pinned {k:?} still held");
                }
                assert_eq!(
                    cache.stats.hits + cache.stats.misses,
                    (DEMAND_THREADS * ITERS * 2) as u64,
                    "{:?}",
                    cache.stats
                );
            }
            // Live repin, made deterministic: how much repin the racing
            // phase above did depends on scheduling (heat may not exist yet
            // at its first generation end, and a full tier's swap must pass
            // the hysteresis with near-uniform routing), so asserting it ran
            // there is flaky. Instead make one unpinned expert overwhelmingly
            // hot and require the next generation end to pin it — by a grow
            // if the tier has room, by a swap if it is full — and the
            // invariants to still hold afterwards.
            let hot = {
                let mut cache = store.inner.cache.lock().unwrap();
                let hot = (0..8)
                    .map(|e| (0, e))
                    .find(|k| !cache.pinned.contains_key(k))
                    .expect("the cap leaves experts unpinned");
                cache.heats.insert(hot, 1e9);
                hot
            };
            let swaps_before = store.stats().repin_swaps;
            store.on_generation_end();
            {
                let cache = store.inner.cache.lock().unwrap();
                assert!(cache.pinned.contains_key(&hot), "{:?}", cache.stats);
                assert!(
                    cache.stats.repin_swaps > swaps_before,
                    "live repin installed the hot expert: {:?}",
                    cache.stats
                );
                assert!(cache.stats.pinned_bytes <= cap, "{:?}", cache.stats);
                let pinned: u64 = cache.pinned.values().map(|e| e.bytes as u64).sum();
                assert_eq!(cache.stats.pinned_bytes, pinned, "{:?}", cache.stats);
                for k in cache.pinned.keys() {
                    assert!(!cache.entries.contains_key(k), "{k:?} in both tiers");
                }
            }
            drop(store.get_many(0, &[0, 1]).unwrap());
            let s = store.stats();
            assert!(s.resident_bytes + s.pinned_bytes <= budget, "{s:?}");
            assert!(
                s.evictions > 0,
                "the budget is tight enough to evict: {s:?}"
            );
        }
    }

    /// A request naming one expert several times counts one access per
    /// position on every path — a fresh read (one miss, the duplicates
    /// hits), resident hits, and a read it only waited on (all hits and
    /// `inflight_waits`) — and charges each read's bytes once.
    #[test]
    fn duplicate_ids_count_one_access_per_position() {
        let (_dir, f, specs) = test_fixture_n(4);
        let per_expert = (specs[0].gate.len + specs[0].up.len + specs[0].down.len) as u64;
        let store = lru_store(f, 1 << 20);
        store.register_layer(0, specs.clone());

        let got = store.get_many(0, &[1, 1, 1]).unwrap();
        assert!(got.iter().all(|x| Arc::ptr_eq(x, &got[0])));
        drop(got);
        let s = store.stats();
        assert_eq!(
            (s.misses, s.hits, s.bytes_read),
            (1, 2, per_expert),
            "{s:?}"
        );

        drop(store.get_many(0, &[1, 1]).unwrap());
        let s = store.stats();
        assert_eq!((s.misses, s.hits), (1, 4), "{s:?}");

        let entry = store.inner.materialize_owned(&specs[2]).unwrap();
        std::thread::scope(|sc| {
            // Inside the scope: a panic here drops (abandons) the claim
            // before the scope joins a fetch blocked on it, so a failing
            // assertion fails the test instead of hanging it.
            let mut claims = claim_inflight(&store, (0, 2));
            let waiter = sc.spawn(|| store.get_many(0, &[2, 0, 2]));
            wait_for_waiters(&store, (0, 2), 1);
            // A demand owner's publish: leaves a `Landed` marker, which the
            // waiter retires when it inserts the copy.
            claims.resolve((0, 2), &Ok(Arc::clone(&entry)));
            let got = waiter.join().unwrap().unwrap();
            assert!(Arc::ptr_eq(&got[0], &entry) && Arc::ptr_eq(&got[2], &entry));
            assert_eq!(got[1].expert.gate_proj.as_f32().unwrap()[0], 0.0);
        });
        let s = store.stats();
        assert_eq!(
            (s.misses, s.hits, s.inflight_waits, s.bytes_read),
            (2, 6, 2, 2 * per_expert),
            "{s:?}"
        );
        assert_eq!(s.hits + s.misses, 3 + 2 + 3);
        assert!(store.inner.cache.lock().unwrap().inflight.is_empty());
    }

    /// A pin that declines its own read while a demand fetch waits on it
    /// leaves a `Landed` marker (with no demand waiter it leaves nothing),
    /// so a demand fetch arriving before the waiter inserts takes that copy
    /// instead of reading the expert again; the waiter retires the marker.
    #[test]
    fn a_declining_pin_leaves_its_read_for_the_waiting_demand_fetch() {
        let (_dir, f, specs) = test_fixture_n(4);
        let per_expert = (specs[2].gate.len + specs[2].up.len + specs[2].down.len) as u64;
        let store = lru_store(f, 1 << 20);
        store.register_layer(0, specs.clone());
        let key = (0, 2);

        {
            let mut claims = claim_inflight(&store, key);
            let entry = store.inner.materialize_owned(&specs[2]).unwrap();
            let mut cache = store.inner.cache.lock().unwrap();
            settle_pin_read(
                &mut cache,
                &mut claims,
                key,
                &entry,
                true,
                per_expert,
                false,
            );
            assert!(cache.inflight.is_empty(), "no demand waiter: no marker");
        }

        let entry = store.inner.materialize_owned(&specs[2]).unwrap();
        std::thread::scope(|sc| {
            // Inside the scope: a panic here drops (abandons) the claim
            // before the scope joins a fetch blocked on it, so a failing
            // assertion fails the test instead of hanging it.
            let mut claims = claim_inflight(&store, key);
            let demand = sc.spawn(|| store.get_many(0, &[2]));
            wait_for_waiters(&store, key, 1);
            {
                let mut cache = store.inner.cache.lock().unwrap();
                settle_pin_read(
                    &mut cache,
                    &mut claims,
                    key,
                    &entry,
                    true,
                    per_expert,
                    false,
                );
                assert!(
                    matches!(cache.inflight.get(&key),
                        Some(Inflight::Landed(e)) if Arc::ptr_eq(e, &entry)),
                    "declined with a demand waiter: the copy stays findable"
                );
            }
            // Whether this lands before or after the waiter's insert, it is
            // served the pin's copy without a read of its own.
            let other = store.get_many(0, &[2]).unwrap();
            let got = demand.join().unwrap().unwrap();
            assert!(Arc::ptr_eq(&got[0], &entry));
            assert!(Arc::ptr_eq(&other[0], &entry));
        });
        let s = store.stats();
        assert_eq!(
            (s.misses, s.hits, s.bytes_read),
            (0, 2, 2 * per_expert),
            "both reads were the pins': {s:?}"
        );
        assert!((1..=2).contains(&s.inflight_waits), "{s:?}");
        assert_eq!(s.resident_bytes, entry.bytes as u64);
        let cache = store.inner.cache.lock().unwrap();
        assert!(cache.inflight.is_empty(), "the waiter retired the marker");
        assert!(Arc::ptr_eq(&cache.entries[&key].expert, &entry));
    }

    /// A pin re-checks the tier's cap after its read: a concurrent pin that
    /// filled the tier meanwhile makes it decline rather than push
    /// `pinned_bytes` past `effective_pin_budget()`.
    #[test]
    fn a_pin_rechecks_the_cap_after_its_read() {
        let (_dir, f, specs) = test_fixture_n(4);
        let per_expert = (specs[0].gate.len + specs[0].up.len + specs[0].down.len) as u64;
        let store = lru_store(f, 4 * per_expert);
        store.register_layer(0, specs.clone());
        let cap = store.inner.effective_pin_budget();
        assert_eq!(cap, 2 * per_expert);
        let entry = store.inner.materialize_owned(&specs[2]).unwrap();
        std::thread::scope(|sc| {
            // Inside the scope: a panic here drops (abandons) the claim
            // before the scope joins a fetch blocked on it, so a failing
            // assertion fails the test instead of hanging it.
            let mut claims = claim_inflight(&store, (0, 2));
            // Passes the up-front cap check, then waits on the read.
            let pinner = sc.spawn(|| store.pin_experts(&[(0, 2)], u64::MAX));
            wait_for_waiters(&store, (0, 2), 1);
            assert_eq!(store.pin_experts(&[(0, 0), (0, 1)], u64::MAX).unwrap(), cap);
            // Finish the read the way the prefetch owner does.
            let mut cache = store.inner.cache.lock().unwrap();
            cache.stats.prefetch_loads += 1;
            cache.stats.bytes_read += per_expert;
            cache.stats.resident_bytes += entry.bytes as u64;
            cache.insert_entry((0, 2), Arc::clone(&entry));
            claims.resolve_locked(&mut cache, (0, 2), &Ok(Arc::clone(&entry)));
            drop(cache);
            assert_eq!(pinner.join().unwrap().unwrap(), 0, "the tier is full");
        });
        let cache = store.inner.cache.lock().unwrap();
        assert_eq!(cache.stats.pinned_bytes, cap, "{:?}", cache.stats);
        assert!(!cache.pinned.contains_key(&(0, 2)));
        assert!(Arc::ptr_eq(&cache.entries[&(0, 2)].expert, &entry));
        assert!(cache.inflight.is_empty());
    }

    /// Pinning an expert that is already resident in the LRU tier — by
    /// `pin_experts`, a repin grow or a repin swap — takes the resident copy
    /// instead of reading it off disk again: `bytes_read` is unchanged, the
    /// very `Arc` the LRU tier held moves into the pinned tier, and its
    /// accounting moves from `resident_bytes` to `pinned_bytes`.
    #[test]
    fn pinning_an_lru_resident_expert_moves_it_without_a_reread() {
        let (_dir, f, specs) = test_fixture_n(4);
        let per_expert = (specs[0].gate.len + specs[0].up.len + specs[0].down.len) as u64;
        let store = ExpertStore::new(
            Arc::new(WeightSource::Gguf(f)),
            StreamingConfig {
                enabled: true,
                cache: CacheMode::Lru,
                budget_bytes: Some(1 << 20),
                pin_budget: Some(2 * per_expert),
                repin: 1,
                ..Default::default()
            },
        );
        store.register_layer(0, specs);

        // Checks that `key` moved from the LRU tier into the pinned tier as
        // `held` (the Arc the LRU tier served) with no disk read.
        let moved = |key: (usize, usize), held: &Arc<CachedExpert>, before: StoreStats| {
            let cache = store.inner.cache.lock().unwrap();
            let s = cache.stats;
            assert!(Arc::ptr_eq(&cache.pinned[&key], held), "{key:?}: same Arc");
            assert!(!cache.entries.contains_key(&key), "{key:?}: left the LRU");
            assert!(cache.evicted_pending.is_empty(), "{key:?}: {s:?}");
            assert!(cache.inflight.is_empty(), "{key:?}: {s:?}");
            assert_eq!(s.bytes_read, before.bytes_read, "{key:?}: no re-read");
            assert_eq!(
                (s.hits, s.misses),
                (before.hits, before.misses),
                "{key:?}: a pin is not an access"
            );
            assert_eq!(
                s.resident_bytes,
                before.resident_bytes - held.bytes as u64,
                "{key:?}: {s:?}"
            );
        };

        // `pin_experts` of a cached expert.
        let e0 = store.get_many(0, &[0]).unwrap().remove(0);
        let before = store.stats();
        assert_eq!(
            store.pin_experts(&[(0, 0)], u64::MAX).unwrap(),
            e0.bytes as u64
        );
        moved((0, 0), &e0, before);
        assert_eq!(store.stats().pinned_bytes, e0.bytes as u64);

        // Repin grow: room for one more pin; expert 1 is the hottest
        // unpinned expert and sits in the LRU tier.
        let e1 = store.get_many(0, &[1]).unwrap().remove(0);
        for _ in 0..3 {
            drop(store.get_many(0, &[1]).unwrap());
        }
        let before = store.stats();
        store.on_generation_end();
        assert_eq!(store.stats().repin_swaps, before.repin_swaps + 1, "grew");
        moved((0, 1), &e1, before);
        assert_eq!(store.stats().pinned_bytes, 2 * per_expert);

        // Repin swap: the tier is full; expert 2 (LRU-resident) is far
        // hotter than the coldest pin (expert 0) and replaces it.
        drop(e0);
        let e2 = store.get_many(0, &[2]).unwrap().remove(0);
        for _ in 0..20 {
            drop(store.get_many(0, &[2]).unwrap());
        }
        let before = store.stats();
        store.on_generation_end();
        assert_eq!(store.stats().repin_swaps, before.repin_swaps + 1, "swapped");
        moved((0, 2), &e2, before);
        let cache = store.inner.cache.lock().unwrap();
        assert!(!cache.pinned.contains_key(&(0, 0)), "the cold pin went");
        assert_eq!(cache.stats.pinned_bytes, 2 * per_expert);
    }

    /// A prefetch read that loses the race to a copy made resident while it
    /// was reading still did the disk I/O, so it charges `bytes_read` (as a
    /// demand fetch charges a redundant read it lost) but installs nothing:
    /// no `prefetch_loads`, no `resident_bytes`, and the resident copy stays.
    #[test]
    fn a_prefetch_read_that_loses_the_race_charges_its_bytes_read() {
        let (_dir, f, specs) = test_fixture_n(4);
        let per_expert = (specs[2].gate.len + specs[2].up.len + specs[2].down.len) as u64;
        let store = lru_store(f, 1 << 20);
        store.register_layer(0, specs.clone());
        let resident = store.inner.materialize_owned(&specs[2]).unwrap();
        // With prefetch off the speculative read runs on `io_pool`; occupy
        // every one of its workers so the read stalls after its claim until
        // the competing copy is in place.
        let pool = store.inner.io_pool.as_ref().expect("an I/O pool");
        let workers = pool.current_num_threads();
        let (started_tx, started_rx) = std::sync::mpsc::channel();
        let mut release_txs = Vec::with_capacity(workers);
        for _ in 0..workers {
            let started_tx = started_tx.clone();
            let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
            release_txs.push(release_tx);
            pool.spawn(move || {
                started_tx.send(()).unwrap();
                // Bounded so a failing test cannot wedge the pool forever.
                let _ = release_rx.recv_timeout(std::time::Duration::from_secs(10));
            });
        }
        std::thread::scope(|sc| {
            // Dropped on every exit from the scope, so a failing assertion
            // releases the pool (and the prefetch) instead of hanging.
            let release = release_txs;
            for _ in 0..workers {
                started_rx
                    .recv_timeout(std::time::Duration::from_secs(10))
                    .expect("every I/O worker is occupied");
            }
            let prefetch = sc.spawn(|| store.inner.fetch_and_insert_speculative(0, 2));
            let t0 = std::time::Instant::now();
            while !store
                .inner
                .cache
                .lock()
                .unwrap()
                .inflight
                .contains_key(&(0, 2))
            {
                assert!(t0.elapsed().as_secs() < 10, "the prefetch never claimed");
                std::thread::yield_now();
            }
            {
                let mut cache = store.inner.cache.lock().unwrap();
                cache.stats.resident_bytes += resident.bytes as u64;
                cache.insert_entry((0, 2), Arc::clone(&resident));
            }
            drop(release);
            prefetch.join().unwrap();
        });
        let cache = store.inner.cache.lock().unwrap();
        let s = cache.stats;
        assert_eq!(s.bytes_read, per_expert, "the lost read is charged: {s:?}");
        assert_eq!(s.prefetch_loads, 0, "nothing was installed: {s:?}");
        assert_eq!(s.resident_bytes, resident.bytes as u64, "{s:?}");
        assert!(Arc::ptr_eq(&cache.entries[&(0, 2)].expert, &resident));
        assert!(!cache.prefetched.contains(&(0, 2)));
        assert!(cache.inflight.is_empty());
    }

    /// A repin swap that unpins an expert a forward still holds keeps its
    /// bytes accounted — in `evicted_pending` / `resident_bytes`, as an LRU
    /// eviction of a held entry — until the holder drops it.
    #[test]
    fn a_repin_swap_keeps_a_held_cold_expert_accounted() {
        let (_dir, f, specs) = test_fixture_n(4);
        let per_expert = (specs[0].gate.len + specs[0].up.len + specs[0].down.len) as u64;
        let store = ExpertStore::new(
            Arc::new(WeightSource::Gguf(f)),
            StreamingConfig {
                enabled: true,
                cache: CacheMode::Lru,
                budget_bytes: Some(3 * per_expert),
                repin: 1,
                ..Default::default()
            },
        );
        store.register_layer(0, specs);
        assert_eq!(store.inner.effective_pin_budget(), per_expert);
        assert_eq!(store.pin_experts(&[(0, 0)], u64::MAX).unwrap(), per_expert);
        // A forward holds the pinned expert across the generation boundary.
        let held = store.get_many(0, &[0]).unwrap().remove(0);
        for _ in 0..4 {
            drop(store.get_many(0, &[1]).unwrap());
        }
        store.on_generation_end();
        {
            let cache = store.inner.cache.lock().unwrap();
            assert!(
                cache.pinned.contains_key(&(0, 1)),
                "the hot expert is pinned"
            );
            assert!(!cache.pinned.contains_key(&(0, 0)), "the cold one is not");
            assert!(cache.evicted_pending.iter().any(|e| Arc::ptr_eq(e, &held)));
            let entries: u64 = cache.entries.values().map(|e| e.expert.bytes as u64).sum();
            assert_eq!(
                cache.stats.resident_bytes,
                entries + held.bytes as u64,
                "{:?}",
                cache.stats
            );
            assert_eq!(cache.stats.pinned_bytes, per_expert);
        }
        drop(held);
        let s = store.stats();
        let cache = store.inner.cache.lock().unwrap();
        assert!(cache.evicted_pending.is_empty());
        let entries: u64 = cache.entries.values().map(|e| e.expert.bytes as u64).sum();
        assert_eq!(s.resident_bytes, entries, "{s:?}");
    }

    /// Finding (live repin stall): with the pinned tier nearly full — room
    /// left, but less than one expert — a hotter unpinned expert is SWAPPED
    /// in rather than the repin trying (and failing) to grow every time,
    /// while a hot expert that does fit in the room still grows the tier.
    #[test]
    fn repin_swaps_when_the_room_left_is_smaller_than_the_hot_expert() {
        let (_fdir, f, specs) = test_fixture_n(4);
        let per_expert = (specs[0].gate.len + specs[0].up.len + specs[0].down.len) as u64;
        let store = ExpertStore::new(
            Arc::new(WeightSource::Gguf(f)),
            StreamingConfig {
                enabled: true,
                cache: CacheMode::Lru,
                budget_bytes: Some(1 << 20),
                // cap = 2·S + S/2: two slots plus a fraction of a third.
                pin_budget: Some(2 * per_expert + per_expert / 2),
                repin: 4,
                ..Default::default()
            },
        );
        store.register_layer(0, specs);
        store.pin_experts(&[(0, 0)], u64::MAX).unwrap();

        // Room 1.5·S: the hot expert fits, so the tier grows.
        store.record_routed(0, &[3; 10], false);
        store.on_generation_end();
        {
            let cache = store.inner.cache.lock().unwrap();
            assert!(cache.pinned.contains_key(&(0, 0)));
            assert!(cache.pinned.contains_key(&(0, 3)), "grown into the room");
            assert_eq!(cache.stats.pinned_bytes, 2 * per_expert);
            assert_eq!(cache.stats.repin_swaps, 1);
        }

        // Room S/2 > 0, but less than one expert: growing can never
        // succeed, so the far hotter (0, 2) must replace the coldest pin
        // (0, 0) — which has no heat at all — instead.
        store.record_routed(0, &[2; 30], false);
        store.on_generation_end();
        let cache = store.inner.cache.lock().unwrap();
        assert!(cache.pinned.contains_key(&(0, 2)), "swapped in");
        assert!(cache.pinned.contains_key(&(0, 3)), "the hot pin stays");
        assert!(!cache.pinned.contains_key(&(0, 0)), "the cold pin is out");
        assert_eq!(cache.stats.pinned_bytes, 2 * per_expert);
        assert_eq!(cache.stats.repin_swaps, 2, "{:?}", cache.stats);
    }

    /// A repin swap whose hot expert cannot fit in the cap even after the
    /// cold one is unpinned is rejected BEFORE the hot expert is read:
    /// nothing is read off disk only to be discarded.
    #[test]
    fn repin_swap_does_not_read_a_hot_expert_too_large_to_fit() {
        let (_fdir, f, mut specs) = test_fixture_n(4);
        let per_expert = (specs[0].gate.len + specs[0].up.len + specs[0].down.len) as u64;
        // Expert 1's spec spans experts 1 and 2 of the fused tensors (real,
        // readable bytes): twice the size of every other expert.
        let big = &mut specs[1];
        for ts in [&mut big.gate, &mut big.up, &mut big.down] {
            ts.len *= 2;
            ts.shape[1] *= 2;
        }
        let store = ExpertStore::new(
            Arc::new(WeightSource::Gguf(f)),
            StreamingConfig {
                enabled: true,
                cache: CacheMode::Lru,
                budget_bytes: Some(1 << 20),
                pin_budget: Some(per_expert), // exactly one slot
                repin: 4,
                ..Default::default()
            },
        );
        store.register_layer(0, specs);
        store.pin_experts(&[(0, 0)], u64::MAX).unwrap();
        // Heat without a fetch, so the hot expert is not resident either.
        store.record_routed(0, &[1; 10], false);
        let before = store.stats();
        store.on_generation_end();
        let after = store.stats();
        assert_eq!(after.bytes_read, before.bytes_read, "{after:?}");
        assert_eq!(after.repin_swaps, 0);
        assert_eq!(after.pinned_bytes, per_expert);
        let cache = store.inner.cache.lock().unwrap();
        assert!(cache.pinned.contains_key(&(0, 0)), "the cold pin stays");
        assert!(cache.inflight.is_empty());
    }

    /// With no dedicated I/O pool, a `get_many*` called from a rayon worker
    /// — here the only worker of a one-thread pool — reads inline and
    /// completes, instead of queueing its reads behind itself and hanging.
    /// Run on a separate thread and joined with a timeout, so a regression
    /// fails the test rather than hanging it.
    #[test]
    fn a_store_without_an_io_pool_reads_from_inside_a_one_thread_rayon_pool() {
        let (_dir, f, specs) = test_fixture_n(4);
        let mut store = lru_store(f, 1 << 20);
        Arc::get_mut(&mut store.inner)
            .expect("no prefetch pool holds the inner")
            .io_pool = None;
        store.register_layer(0, specs);
        let (done_tx, done_rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(1)
                .build()
                .expect("a one-thread pool");
            let res = pool.install(|| {
                let got = store.get_many(0, &[0, 1, 2])?;
                let first = got[1].expert.gate_proj.as_f32().unwrap()[0];
                let with = store.get_many_with(0, &[3, 1], false, &|_, _| {})?;
                let second = with[0].expert.gate_proj.as_f32().unwrap()[0];
                Ok::<_, String>((first, second, store.stats()))
            });
            let _ = done_tx.send(res);
        });
        let (first, second, s) = done_rx
            .recv_timeout(std::time::Duration::from_secs(30))
            .expect("get_many from inside a one-thread rayon pool hung")
            .expect("the fetches succeed");
        assert_eq!(first, 1000.0);
        assert_eq!(second, 3000.0);
        assert_eq!((s.hits, s.misses), (1, 4), "{s:?}");
    }

    /// Without an I/O pool, concurrent `get_many`s from the workers of a
    /// multi-thread rayon pool, on experts large enough that a pooled read
    /// would be split into parallel pieces, all complete: the inline reads
    /// do no rayon work, so a worker waiting inside one cannot steal a task
    /// that waits on a key the frame beneath it has claimed.
    #[test]
    fn a_store_without_an_io_pool_serves_concurrent_rayon_workers_with_large_experts() {
        // 1024 × 2048 f32 = 8 MiB per projection: eight read pieces each,
        // plenty of split work for a waiting worker to steal around.
        let (hidden, ffn) = (1024usize, 2048usize);
        assert!(hidden * ffn * 4 > crate::io::PARALLEL_READ_PIECE);
        let (_dir, f, specs) = test_fixture_sized(4, hidden, ffn);
        let per_expert = (3 * hidden * ffn * 4) as u64;
        // Room for all four within a round; each round starts cold (below).
        let mut store = lru_store(f, 8 * per_expert);
        Arc::get_mut(&mut store.inner)
            .expect("no prefetch pool holds the inner")
            .io_pool = None;
        store.register_layer(0, specs);
        let (done_tx, done_rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(8)
                .build()
                .expect("an eight-thread pool");
            let res = pool.install(|| {
                use rayon::prelude::*;
                (0..60).try_for_each(|round| {
                    // Start every round cold, so its 256 concurrent fetches
                    // race to claim, read and wait on the same four keys.
                    {
                        let mut cache = store.inner.cache.lock().unwrap();
                        cache.evict_to_budget(0);
                        cache.drain_reclaimed();
                    }
                    let ids = [round % 4, (round + 1) % 4, (round + 2) % 4, (round + 3) % 4];
                    (0..256).into_par_iter().try_for_each(|_| {
                        let got = store.get_many(0, &ids)?;
                        for (id, g) in ids.iter().zip(&got) {
                            assert_eq!(g.expert.gate_proj.as_f32().unwrap()[0], (id * 1000) as f32);
                        }
                        Ok::<_, String>(())
                    })
                })
            });
            let _ = done_tx.send(res);
        });
        done_rx
            .recv_timeout(std::time::Duration::from_secs(60))
            .expect("concurrent get_many from rayon workers without an I/O pool hung")
            .expect("the fetches succeed");
    }

    /// A pin made from a worker of another rayon pool, while that pool also
    /// has a `get_many` of the same expert queued, completes: the pin's read
    /// does not let its waiting worker steal the fetch that would then wait
    /// on the pin's own claim.
    #[test]
    fn a_pin_from_a_rayon_worker_does_not_deadlock_with_a_fetch_of_its_key() {
        let (_dir, f, specs) = test_fixture_n(4);
        let store = Arc::new(lru_store(f, 1 << 20));
        store.register_layer(0, specs);
        let (done_tx, done_rx) = std::sync::mpsc::channel();
        let s2 = Arc::clone(&store);
        std::thread::spawn(move || {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(1)
                .build()
                .expect("a one-thread pool");
            let res = pool.install(|| {
                rayon::scope(|sc| {
                    sc.spawn(|_| {
                        s2.get_many(0, &[0]).expect("the fetch succeeds");
                    });
                    s2.pin_experts(&[(0, 0)], u64::MAX)
                })
            });
            let _ = done_tx.send(res);
        });
        let pinned = done_rx
            .recv_timeout(std::time::Duration::from_secs(30))
            .expect("pin_experts from a rayon worker deadlocked with a fetch of its key")
            .expect("the pin succeeds");
        assert!(pinned > 0, "the expert was pinned");
        assert!(store.inner.cache.lock().unwrap().inflight.is_empty());
    }

    /// A speculative prefetch then a demand prefetch of the same still-
    /// queued key is ONE job: the demand submission only upgrades it, so
    /// `prefetch_submitted` counts it once.
    #[test]
    fn a_prefetch_upgraded_to_demand_is_counted_once() {
        use std::sync::atomic::AtomicBool;
        let (_dir, f, specs) = test_fixture_n(4);
        let gate = Arc::new(AtomicBool::new(false));
        // Opens the gate on drop. Its guard is declared after the store, so
        // it drops first: an assertion failing before the gate is opened
        // still releases the held worker before the pool joins it.
        struct OpenOnDrop(Arc<AtomicBool>);
        impl Drop for OpenOnDrop {
            fn drop(&mut self) {
                self.0.store(true, Ordering::Release);
            }
        }
        let worker_gate = Arc::clone(&gate);
        let store = ExpertStore::with_loader_pool(
            Arc::new(WeightSource::Gguf(f)),
            StreamingConfig {
                enabled: true,
                cache: CacheMode::Lru,
                budget_bytes: Some(1 << 20),
                io_threads: 1,
                prefetch: crate::model::streaming::PrefetchMode::Lookahead,
                ..Default::default()
            },
            move |n, job| {
                LoaderPool::with_spawner(n, job, move |_, body| {
                    let g = Arc::clone(&worker_gate);
                    std::thread::Builder::new().spawn(move || {
                        // Hold the worker back so submissions stay queued;
                        // bounded so it can never wedge the pool's join.
                        let deadline =
                            std::time::Instant::now() + std::time::Duration::from_secs(30);
                        while !g.load(Ordering::Acquire) && std::time::Instant::now() < deadline {
                            std::thread::sleep(std::time::Duration::from_micros(50));
                        }
                        body();
                    })
                })
            },
        );
        let _open_gate = OpenOnDrop(Arc::clone(&gate));
        assert!(store.pool.is_some());
        store.register_layer(0, specs);
        store.prefetch(0, &[2], Priority::Speculative);
        store.prefetch(0, &[2], Priority::Demand);
        store.prefetch(0, &[2], Priority::Demand);
        assert_eq!(store.stats().prefetch_submitted, 1);
        gate.store(true, Ordering::Release);
        let t0 = std::time::Instant::now();
        while store.inner.prefetch_jobs_run.load(Ordering::SeqCst) < 1 {
            assert!(
                t0.elapsed() < std::time::Duration::from_secs(10),
                "the upgraded job never ran"
            );
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        assert_eq!(store.inner.prefetch_jobs_run.load(Ordering::SeqCst), 1);
        assert_eq!(store.stats().prefetch_submitted, 1);
    }
}
