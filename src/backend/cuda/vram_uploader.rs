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
