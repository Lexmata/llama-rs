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
        if let Err(e) = upload_expert_weight_to_store(self.store, &names.gate, &expert.expert.gate_proj)
        {
            return Err(format!("vram upload gate {key:?}: {e}"));
        }
        if let Err(e) = upload_expert_weight_to_store(self.store, &names.up, &expert.expert.up_proj) {
            self.store.remove(&names.gate);
            return Err(format!("vram upload up {key:?}: {e}"));
        }
        if let Err(e) = upload_expert_weight_to_store(self.store, &names.down, &expert.expert.down_proj)
        {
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
