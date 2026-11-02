//! Real CUDA `DeviceUploader` for the VRAM expert cache (spec §3). Uploads a
//! streamed expert's three projections into the existing `GpuWeightStore`
//! under scratch names and frees them on eviction. GPU-validated by the user;
//! compile-checked here via `cargo check --features cuda`.
//!
//! ## Async copy-stream overlap (Task 6 capability probe, 2026-07-17)
//!
//! cudarc 0.19.7 (features `cuda-12050`, `f16`) exposes all three primitives
//! the async path needs, ergonomically, in the safe `driver::safe` API:
//!
//! - (a) non-default stream: `CudaContext::new_stream()` →
//!   `Arc<CudaStream>` (`driver/safe/core.rs`).
//! - (b) pinned host allocation: `CudaContext::alloc_pinned::<T>()` →
//!   `PinnedHostSlice<T>`. Its safe `as_mut_slice`/`as_slice` accessors
//!   synchronize on the slot's own internal event, and its `HostSlice` impl
//!   properly `stream.wait()`s/records that event when the `PinnedHostSlice`
//!   itself is handed to a stream op — but `StagingRing::upload_bytes` (below)
//!   converts a slot to a plain `&[u8]` before calling `clone_htod`, which
//!   instead goes through cudarc's blanket `impl HostSlice for [T]` (a
//!   no-op `stream_synced_slice`). That path does **not** guard host-side
//!   slot reuse, so `StagingRing` carries its own explicit per-slot
//!   `CudaEvent` (`slot_events`) for that hazard — see the `StagingRing`
//!   doc comment.
//! - (c) async H2D + cross-stream sync: `CudaStream::memcpy_htod`/
//!   `clone_htod` always issue `memcpy_htod_async` under the hood on the
//!   calling stream, and — critically — every `CudaSlice` carries its own
//!   `read`/`write` `CudaEvent`s that `device_ptr`/`device_ptr_mut` and
//!   `LaunchArgs::arg` (the kernel-launch argument push used by this crate's
//!   `launch_cuda_kernel!` sites) automatically check and `stream.wait()` on
//!   whenever the slice is touched from a *different* stream than its last
//!   write, once the context has entered multi-stream mode
//!   (`CudaContext::new_stream()` flips this on for the whole context,
//!   permanently). This means the compute stream's next kernel launch that
//!   reads a scratch expert slice uploaded via the copy stream automatically
//!   waits for that upload to complete — no manual bookkeeping is needed for
//!   this *device-side* compute-vs-copy ordering; it is handled by cudarc
//!   itself. The *host-side* staging-slot reuse hazard in (b) above is a
//!   separate concern that cudarc does not cover for this call path, and is
//!   handled explicitly by `StagingRing::slot_events`.
//!
//! Decision: **Step 2A** (async staging ring), implemented below as
//! [`StagingRing`] and `upload_expert_weight_via_ring` (in
//! `dequant_weights.rs`). Scope is deliberately narrow: only the quantized
//! `CudaSlice<u8>` upload path (the common case for real GGUF MoE experts)
//! goes through the ring, since that's a same-`u8`-element-type copy with no
//! host-side dequantization step; f32 experts, unsupported quantization
//! types, and any tensor whose transposed byte size exceeds one ring slot
//! fall back to the synchronous `clone_htod` path from Task 5 unchanged.
//! That fallback is always correct on its own (spec §3 marks the overlap an
//! optimization, not a correctness requirement) — the ring is strictly
//! additive on top of it.

use std::ops::Deref;
use std::sync::Arc;

/// Device handle for one uploaded expert: the three scratch tensor names the
/// fused MoE matmul resolves against in `GpuWeightStore`, behind one `Arc`.
/// Every VRAM-cache hit (`VramExpertCache::lookup` / `get_or_upload`) hands
/// back an owned clone so no borrow is held across the subsequent
/// `swiglu_ffn`; sharing the names makes that clone a single reference-count
/// bump instead of three `String` allocations per hit. Derefs to
/// [`ExpertVramNameSet`], so `handle.gate` etc. read as before.
#[derive(Debug, Clone)]
pub struct ExpertVramNames(Arc<ExpertVramNameSet>);

/// The scratch tensor names of one uploaded expert (see [`ExpertVramNames`]).
#[derive(Debug)]
pub struct ExpertVramNameSet {
    pub gate: String,
    pub up: String,
    pub down: String,
}

impl Deref for ExpertVramNames {
    type Target = ExpertVramNameSet;

    fn deref(&self) -> &ExpertVramNameSet {
        &self.0
    }
}

use cudarc::driver::{CudaContext, CudaEvent, CudaSlice, CudaStream, PinnedHostSlice};

use crate::model::streaming::{DeviceUploader, ProjectionSink, upload_projections_transactional};

use super::dequant_weights::{
    GpuWeightStore, upload_expert_weight_to_store, upload_expert_weight_via_ring,
};

/// Device memory free right now, or `None` if the driver cannot say. What
/// the expert caches' derived budgets are sized from (see
/// `streaming::derived_expert_budget`).
pub(crate) fn free_device_memory(ctx: &CudaContext) -> Option<u64> {
    ctx.mem_get_info().ok().map(|(free, _)| free as u64)
}

/// A bounded ring of pinned-host staging buffers feeding a dedicated copy
/// stream, so cache entries stay pageable and are memcpy'd into a staging
/// slot for async H2D that overlaps GPU compute (spec §3). Constant footprint
/// (`num_slots * slot_bytes`, e.g. 3 × 128 MiB = 384 MiB), NOT proportional to
/// the cache size — pinning tens of GB on a shared 64 GB desktop is
/// unswappable and starves the system.
///
/// Slot reuse is round-robin. **This hazard is NOT handled by cudarc
/// automatically for this call path**: `upload_bytes` passes `&host_view[..]`
/// (a plain `&[u8]`) to `clone_htod`, which goes through cudarc's
/// `impl HostSlice for [T]`, whose `stream_synced_slice` returns
/// `SyncOnDrop::Sync(None)` — a no-op. `PinnedHostSlice`'s own internal
/// reuse-guard event is only recorded/synchronized by its `as_mut_slice`/
/// `as_slice` *when driven through its own record-on-copy helpers*, which
/// this ring does not use; as written the pinned slot's guard event is never
/// armed. So each slot's guard against reuse is instead an explicit
/// `CudaEvent` owned by this struct: recorded on the copy stream right after
/// each slot's async H2D is enqueued, and `synchronize()`'d (blocking the
/// host) immediately before that slot is next written. On a slot's first-ever
/// use its event is unrecorded, so `synchronize()` on it returns immediately.
pub struct StagingRing {
    copy_stream: Arc<CudaStream>,
    /// Fixed number of pinned-host slots, each `slot_bytes` large.
    slots: Vec<PinnedHostSlice<u8>>,
    /// One reuse-guard event per slot (`slot_events[i]` guards `slots[i]`).
    /// Recorded on `copy_stream` after slot `i`'s H2D is enqueued; must be
    /// `synchronize()`'d before slot `i`'s host buffer is next overwritten.
    slot_events: Vec<CudaEvent>,
    slot_bytes: usize,
    next: usize,
}

impl StagingRing {
    /// `ctx` is the fused-path context; the copy stream is a NON-default
    /// stream (`CudaContext::new_stream`) so its async H2D overlaps the
    /// default (compute) stream. Creating this stream also flips the
    /// context into multi-stream event-tracking mode for its whole
    /// lifetime, which is what makes the compute stream's later kernel
    /// launches automatically wait on this ring's uploads (see the module
    /// doc note above).
    pub fn new(
        ctx: &Arc<CudaContext>,
        num_slots: usize,
        slot_bytes: usize,
    ) -> Result<Self, String> {
        let copy_stream = ctx.new_stream().map_err(|e| format!("copy stream: {e}"))?;
        let mut slots = Vec::with_capacity(num_slots);
        let mut slot_events = Vec::with_capacity(num_slots);
        for _ in 0..num_slots {
            // Safety: the buffer is written in full (up to the copied byte
            // count) before any device read touches it — `upload_bytes`
            // never reads past what it wrote.
            let slot = unsafe { ctx.alloc_pinned::<u8>(slot_bytes) }
                .map_err(|e| format!("pinned host alloc ({slot_bytes} bytes): {e}"))?;
            slots.push(slot);
            // CU_EVENT_BLOCKING_SYNC so `synchronize()` actually blocks the
            // host thread (per cudarc's own doc on `CudaEvent::synchronize`,
            // an event created without this flag makes `synchronize()` a
            // no-op that does not wait for the recorded work).
            let event = ctx
                .new_event(Some(
                    cudarc::driver::sys::CUevent_flags::CU_EVENT_BLOCKING_SYNC,
                ))
                .map_err(|e| format!("staging-slot reuse event: {e}"))?;
            slot_events.push(event);
        }
        Ok(Self {
            copy_stream,
            slots,
            slot_events,
            slot_bytes,
            next: 0,
        })
    }

    /// Block until every upload enqueued on the copy stream has completed
    /// (and frees enqueued there have taken effect).
    pub fn synchronize(&self) -> Result<(), crate::backend::BackendError> {
        self.copy_stream.synchronize().map_err(|e| {
            crate::backend::BackendError::OperationFailed(format!("copy stream sync: {e}"))
        })
    }

    /// Max bytes a single `upload_bytes` call can stage. Tensors larger than
    /// this fall back to the synchronous path (`upload_expert_weight_via_ring`
    /// in `dequant_weights.rs`).
    pub fn slot_bytes(&self) -> usize {
        self.slot_bytes
    }

    /// Copies `bytes` (must fit in one slot) into the next pinned staging
    /// slot and launches an async H2D on the copy stream, returning the
    /// resulting device buffer. Round-robins across `slots`.
    ///
    /// Slot reuse is guarded explicitly (see the struct doc): before the
    /// host write, block on slot `idx`'s reuse event so we never overwrite a
    /// pinned buffer whose previous async H2D is still in flight; after
    /// enqueuing this call's H2D, record that same event on the copy stream
    /// so the *next* reuse of slot `idx` waits on it. `clone_htod` takes a
    /// plain `&[u8]`, which routes through cudarc's blanket `HostSlice`
    /// impl for slices — that impl's `stream_synced_slice` is a no-op, so
    /// `PinnedHostSlice`'s own internal event bookkeeping is never engaged
    /// on this path; hence the manual event below is load-bearing, not
    /// redundant. With `num_slots > 1` the synchronize below still overlaps
    /// with compute/copies on the other slots.
    pub fn upload_bytes(&mut self, bytes: &[u8]) -> Result<CudaSlice<u8>, String> {
        self.upload_with(bytes.len(), |dst| dst.copy_from_slice(bytes))
    }

    /// [`Self::upload_bytes`], but `fill` writes the `len` bytes straight
    /// into the pinned staging slot (it must write all of them), so a caller
    /// that has to reshape the bytes anyway — the quantized block transpose
    /// — does it in the same pass instead of into a temporary that is then
    /// copied here.
    pub fn upload_with(
        &mut self,
        len: usize,
        fill: impl FnOnce(&mut [u8]),
    ) -> Result<CudaSlice<u8>, String> {
        if len > self.slot_bytes {
            return Err(format!(
                "staging-ring upload: {} bytes exceeds ring slot size {}",
                len, self.slot_bytes
            ));
        }
        let idx = self.next;
        self.next = (self.next + 1) % self.slots.len();

        // Block the host until slot `idx`'s previous async H2D (if any) has
        // completed — unrecorded (first use) or already-complete events
        // return immediately.
        self.slot_events[idx]
            .synchronize()
            .map_err(|e| format!("staging-slot reuse sync (slot {idx}): {e}"))?;

        let slot = &mut self.slots[idx];
        {
            // `PinnedHostSlice::as_mut_slice` also synchronizes on the
            // slot's own internal event, but that event is never recorded
            // anywhere on this call path (we never hand the `PinnedHostSlice`
            // itself to `HostSlice`-consuming APIs), so it is permanently
            // unrecorded and this call is an unconditional no-op — the real
            // guard is `self.slot_events[idx].synchronize()` above.
            let host = slot
                .as_mut_slice()
                .map_err(|e| format!("pinned slot view (slot {idx}): {e}"))?;
            fill(&mut host[..len]);
        }
        let host_view = slot
            .as_slice()
            .map_err(|e| format!("pinned slot view (slot {idx}): {e}"))?;
        let device_slice = self
            .copy_stream
            .clone_htod(&host_view[..len])
            .map_err(|e| format!("async H2D (slot {idx}): {e}"))?;

        // Arm slot `idx`'s reuse guard: the next call that picks this slot
        // must wait for this H2D before overwriting the host buffer.
        self.slot_events[idx]
            .record(&self.copy_stream)
            .map_err(|e| format!("staging-slot event record (slot {idx}): {e}"))?;

        Ok(device_slice)
    }
}

/// Real CUDA uploader. Borrows the fused-path `GpuWeightStore` and uploads a
/// streamed expert's three projections into it under scratch names, so the
/// existing `swiglu_ffn`/`linear_gpu` name-keyed matmul resolves them exactly
/// like any resident weight. `free` removes those scratch slots (dropping the
/// `CudaSlice`s frees VRAM). Constructed fresh per fetch from a `&mut`
/// borrow of the store — it holds no lifetime in the cache itself.
///
/// When `ring` is `Some`, uploads are routed through
/// `upload_expert_weight_via_ring` (async staging ring, Task 6); when `None`,
/// uploads use the synchronous `upload_expert_weight_to_store` path (Task 5).
/// Both are correct; the ring is strictly an overlap optimization on top.
pub struct GpuExpertUploader<'a> {
    store: &'a mut GpuWeightStore,
    ring: Option<&'a mut StagingRing>,
}

impl<'a> GpuExpertUploader<'a> {
    pub fn new(store: &'a mut GpuWeightStore) -> Self {
        Self { store, ring: None }
    }

    /// Same as `new`, but routes uploads through the async staging ring
    /// (Task 6) when the tensor is ring-eligible; ineligible/oversized
    /// tensors still fall back to the synchronous path transparently.
    pub fn with_ring(store: &'a mut GpuWeightStore, ring: &'a mut StagingRing) -> Self {
        Self {
            store,
            ring: Some(ring),
        }
    }

    /// Deterministic scratch names for `(layer, expert)`. Distinct from any
    /// GGUF tensor name (the `__stream.` prefix never collides with resident
    /// `blk.*`/`output*` names).
    fn names(key: (usize, usize)) -> ExpertVramNames {
        let (l, e) = key;
        ExpertVramNames(Arc::new(ExpertVramNameSet {
            gate: format!("__stream.{l}.{e}.gate"),
            up: format!("__stream.{l}.{e}.up"),
            down: format!("__stream.{l}.{e}.down"),
        }))
    }

    fn upload_one(&mut self, name: &str, tensor: &crate::tensor::Tensor) -> Result<(), String> {
        match self.ring.as_deref_mut() {
            Some(ring) => upload_expert_weight_via_ring(self.store, ring, name, tensor)
                .map_err(|e| e.to_string()),
            None => {
                upload_expert_weight_to_store(self.store, name, tensor).map_err(|e| e.to_string())
            }
        }
    }
}

/// `GpuExpertUploader`'s `ProjectionSink` impl: `put` is exactly the old
/// `upload_one` (ring-or-synchronous upload of one tensor under one scratch
/// name); `remove` deletes the scratch slot from the store. This is the same
/// device-side behavior the pre-extraction inline code had — only the
/// gate→up→down rollback *sequencing* moved into the shared
/// `upload_projections_transactional` helper (unit-tested on the CPU in
/// `model::streaming::vram_cache`), not the upload/remove mechanics
/// themselves.
impl ProjectionSink<crate::tensor::Tensor> for GpuExpertUploader<'_> {
    fn put(&mut self, name: &str, tensor: &crate::tensor::Tensor) -> Result<(), String> {
        self.upload_one(name, tensor)
    }

    fn remove(&mut self, name: &str) {
        self.store.remove(name);
    }
}

impl DeviceUploader for GpuExpertUploader<'_> {
    type Handle = ExpertVramNames;

    /// Transactional: on any failure, removes whatever scratch slots this
    /// call already uploaded before returning `Err`, leaving the store
    /// exactly as it was before the call (no partially-uploaded expert left
    /// resident+untracked, no `total_bytes` drift on retry). The rollback
    /// *sequencing* is `upload_projections_transactional` (device-agnostic,
    /// CPU-unit-tested); this method only supplies the real names/tensors
    /// and re-wraps the error with the `(layer, expert)` key, matching the
    /// pre-extraction error text.
    fn upload(
        &mut self,
        key: (usize, usize),
        expert: &crate::model::moe::MoeExpert,
    ) -> Result<ExpertVramNames, String> {
        let names = Self::names(key);
        upload_projections_transactional(
            self,
            (&names.gate, &expert.gate_proj),
            (&names.up, &expert.up_proj),
            (&names.down, &expert.down_proj),
        )
        .map_err(|e| format!("vram upload {e} {key:?}"))?;
        Ok(names)
    }

    /// Refuse an expert with a projection no upload path can take (see
    /// `upload_supported`) before the cache mistakes the failure for VRAM
    /// pressure and flushes its LRU tier to retry.
    fn validate(&self, expert: &crate::model::moe::MoeExpert) -> Result<(), String> {
        use super::dequant_weights::upload_supported;
        for (what, t) in [
            ("gate", &expert.gate_proj),
            ("up", &expert.up_proj),
            ("down", &expert.down_proj),
        ] {
            if !upload_supported(t) {
                return Err(format!(
                    "expert {what} projection has dtype {:?}, which no GPU upload path supports",
                    t.dtype()
                ));
            }
        }
        Ok(())
    }

    /// What the upload really allocates: projections without a quantized
    /// kernel are stored as f32 on the device.
    fn device_bytes(&self, expert: &crate::model::moe::MoeExpert) -> u64 {
        use super::dequant_weights::uploaded_device_bytes;
        uploaded_device_bytes(&expert.gate_proj)
            + uploaded_device_bytes(&expert.up_proj)
            + uploaded_device_bytes(&expert.down_proj)
    }

    /// Device frees are stream-ordered — on the store's stream, and (for
    /// staging-ring uploads) the ring's copy stream — so wait for both
    /// before the degrade retry allocates again.
    fn settle(&mut self) {
        if let Some(ring) = self.ring.as_deref() {
            let _ = ring.synchronize();
        }
        let _ = self.store.stream().synchronize();
    }

    fn free(&mut self, handle: &ExpertVramNames) {
        self.store.remove(&handle.gate);
        self.store.remove(&handle.up);
        self.store.remove(&handle.down);
    }
}
