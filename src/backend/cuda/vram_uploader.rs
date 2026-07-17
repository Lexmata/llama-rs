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
//!   `PinnedHostSlice<T>`, with safe `as_mut_slice`/`as_slice` accessors that
//!   internally synchronize on the slot's own last-use event before handing
//!   out the reference (so slot reuse cannot race a still-in-flight copy).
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
//!   waits for that upload to complete — **no manual `event.record`/
//!   `stream.wait` bookkeeping is needed in this module**; it is handled by
//!   cudarc itself, which is the load-bearing reason this was judged
//!   correct-by-construction rather than hand-rolled.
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

use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaSlice, CudaStream, PinnedHostSlice};

use crate::model::streaming::{CachedExpert, DeviceUploader};

use super::dequant_weights::{
    upload_expert_weight_to_store, upload_expert_weight_via_ring, GpuWeightStore,
};

/// A bounded ring of pinned-host staging buffers feeding a dedicated copy
/// stream, so cache entries stay pageable and are memcpy'd into a staging
/// slot for async H2D that overlaps GPU compute (spec §3). Constant footprint
/// (`num_slots * slot_bytes`, e.g. 3 × 128 MiB = 384 MiB), NOT proportional to
/// the cache size — pinning tens of GB on a shared 64 GB desktop is
/// unswappable and starves the system.
///
/// Slot reuse is round-robin; `PinnedHostSlice::as_mut_slice` synchronizes on
/// the slot's own last-recorded event before returning a writable reference,
/// so a slot cannot be overwritten while its previous async H2D is still in
/// flight — this hazard is handled by cudarc's per-slice event, not by any
/// bookkeeping in this struct.
pub struct StagingRing {
    copy_stream: Arc<CudaStream>,
    /// Fixed number of pinned-host slots, each `slot_bytes` large.
    slots: Vec<PinnedHostSlice<u8>>,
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
    pub fn new(ctx: &Arc<CudaContext>, num_slots: usize, slot_bytes: usize) -> Result<Self, String> {
        let copy_stream = ctx.new_stream().map_err(|e| format!("copy stream: {e}"))?;
        let mut slots = Vec::with_capacity(num_slots);
        for _ in 0..num_slots {
            // Safety: the buffer is written in full (up to the copied byte
            // count) before any device read touches it — `upload_bytes`
            // never reads past what it wrote.
            let slot = unsafe { ctx.alloc_pinned::<u8>(slot_bytes) }
                .map_err(|e| format!("pinned host alloc ({slot_bytes} bytes): {e}"))?;
            slots.push(slot);
        }
        Ok(Self {
            copy_stream,
            slots,
            slot_bytes,
            next: 0,
        })
    }

    /// Max bytes a single `upload_bytes` call can stage. Tensors larger than
    /// this fall back to the synchronous path (`upload_expert_weight_via_ring`
    /// in `dequant_weights.rs`).
    pub fn slot_bytes(&self) -> usize {
        self.slot_bytes
    }

    /// The dedicated copy stream uploads run on, distinct from the compute
    /// (default) stream.
    pub fn copy_stream(&self) -> &Arc<CudaStream> {
        &self.copy_stream
    }

    /// Copies `bytes` (must fit in one slot) into the next pinned staging
    /// slot and launches an async H2D on the copy stream, returning the
    /// resulting device buffer. Round-robins across `slots`; blocks (via the
    /// slot's own blocking-sync event, inside `as_mut_slice`) only long
    /// enough to ensure the slot's *previous* copy has completed before this
    /// call overwrites it — with `num_slots > 1` this still overlaps with
    /// compute on the other slots.
    pub fn upload_bytes(&mut self, bytes: &[u8]) -> Result<CudaSlice<u8>, String> {
        if bytes.len() > self.slot_bytes {
            return Err(format!(
                "upload_bytes: {} bytes exceeds ring slot size {}",
                bytes.len(),
                self.slot_bytes
            ));
        }
        let idx = self.next;
        self.next = (self.next + 1) % self.slots.len();
        let slot = &mut self.slots[idx];
        {
            let host = slot
                .as_mut_slice()
                .map_err(|e| format!("pinned slot sync (slot {idx}): {e}"))?;
            host[..bytes.len()].copy_from_slice(bytes);
        }
        let host_view = slot
            .as_slice()
            .map_err(|e| format!("pinned slot view (slot {idx}): {e}"))?;
        self.copy_stream
            .clone_htod(&host_view[..bytes.len()])
            .map_err(|e| format!("async H2D (slot {idx}): {e}"))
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
        ExpertVramNames {
            gate: format!("__stream.{l}.{e}.gate"),
            up: format!("__stream.{l}.{e}.up"),
            down: format!("__stream.{l}.{e}.down"),
        }
    }

    fn upload_one(&mut self, name: &str, tensor: &crate::tensor::Tensor) -> Result<(), String> {
        match self.ring.as_deref_mut() {
            Some(ring) => upload_expert_weight_via_ring(self.store, ring, name, tensor)
                .map_err(|e| e.to_string()),
            None => upload_expert_weight_to_store(self.store, name, tensor).map_err(|e| e.to_string()),
        }
    }
}

impl DeviceUploader for GpuExpertUploader<'_> {
    type Handle = ExpertVramNames;

    /// Transactional: on any failure, removes whatever scratch slots this
    /// call already uploaded before returning `Err`, leaving the store
    /// exactly as it was before the call (no partially-uploaded expert left
    /// resident+untracked, no `total_bytes` drift on retry).
    fn upload(
        &mut self,
        key: (usize, usize),
        expert: &CachedExpert,
    ) -> Result<ExpertVramNames, String> {
        let names = Self::names(key);
        if let Err(e) = self.upload_one(&names.gate, &expert.expert.gate_proj) {
            return Err(format!("vram upload gate {key:?}: {e}"));
        }
        if let Err(e) = self.upload_one(&names.up, &expert.expert.up_proj) {
            self.store.remove(&names.gate);
            return Err(format!("vram upload up {key:?}: {e}"));
        }
        if let Err(e) = self.upload_one(&names.down, &expert.expert.down_proj) {
            self.store.remove(&names.gate);
            self.store.remove(&names.up);
            return Err(format!("vram upload down {key:?}: {e}"));
        }
        Ok(names)
    }

    fn free(&mut self, handle: &ExpertVramNames) {
        self.store.remove(&handle.gate);
        self.store.remove(&handle.up);
        self.store.remove(&handle.down);
    }
}
