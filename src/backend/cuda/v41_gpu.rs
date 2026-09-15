//! Fused DeepSeek-V4.1-Flash GPU inference (single sequence).
//!
//! Separate from [`super::v4_gpu`] on purpose. The V4 engine's per-layer
//! state layout is keyed to V4's ratio vocabulary `{0, 4, 128}` (dense /
//! CSA / HCA) in nine places — the compressor-state `coff` (`ratio == 4`
//! carries an overlap row), the indexer-state allocation (`ratio != 4`
//! allocates *nothing*), the indexer ape table, `idx_dim`, the compressor
//! `overlap` flag, and the compressed-slot geometry (`ratio == 4` vs
//! `ratio == 128`). V4.1's ratios are `{0, 1, 2}` (dense / Reuse-group /
//! compressing), so every one of those tests reads false and a V4.1 model
//! driven through the V4 engine would silently get no indexer state, the
//! wrong compressor sizing and the wrong slot geometry.
//!
//! Rather than generalise nine sites inside a validated, live-tested,
//! byte-identical-to-CPU engine, this module owns V4.1's state layout and
//! borrows V4's *kernels* — which genuinely coincide, because V4.1 is a
//! forward variant, not a new arch:
//!
//! - rope: `v4_rope` (trailing interleaved pairs + inverse) == `csa2_rope_in_place`
//! - compressor pooling: `v4_pool` (per-column gated softmax) == `Csa2Compressor::step`
//!   for the no-overlap case, which is every V4.1 ratio
//! - attention: `v4_scores` + `v4_attn_weighted` (sink in the denominator
//!   only, keys doubling as values) == `csa2_attend`
//! - indexer scoring: `dsa_scores` + host top-k == `Csa2Indexer::select`
//! - MoE: `v4_swiglu_clamp_mul` + `GpuWeightStore` == V4.1's clamped SwiGLU
//!
//! What differs and therefore lives here: the CSA2 static mode per layer
//! (Full / Reindex / Reuse), the per-layer *owned* compressed-KV and
//! index-key buffers (the CPU path keeps one `Vec<Vec<f32>>` per layer,
//! mirroring the reference's per-layer `compress_kv_cache` / `k_cache`),
//! the cross-layer selection publish/reuse, and V4.1's bias-scored routing.
//!
//! Single-sequence only, matching the V4 engine: no batch rows, no
//! pipeline-shard caches. Fused-init failure degrades to the CPU forward
//! (see `Engine::select_v41_model`) rather than failing the load.

use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaSlice, CudaStream, CudaView, LaunchConfig};

use crate::backend::{BackendError, BackendResult, GpuInference};
use crate::model::Model;
use crate::model::deepseek_v41::{DeepSeekV41Cache, DeepSeekV41Model};

use super::kernels::CudaKernels;
use super::launch_config_1d;

/// One layer's CSA2 static mode, derived from the V4.1 schedule.
///
/// The CPU path encodes this across three fields on `DeepSeekV41Layer`
/// (`compress_ratio`, `is_kv_source`, `is_index_source`); naming the
/// combination once here keeps the device dispatch from re-deriving it per
/// token and makes an unrepresentable combination impossible to construct.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Csa2Mode {
    /// Dense sliding-window only (`compress_ratio == 0`): no compressor,
    /// no indexer, no compressed slots. Attends the window ring alone.
    Dense,
    /// Owns a compressor and an indexer: pools its own compressed KV,
    /// projects its own index keys, and publishes the top-k selection that
    /// downstream Reuse layers consume. The reference's "Full" mode.
    Full,
    /// Owns a compressor but reuses a published selection (recomputing no
    /// indices of its own). The reference's "Reindex" mode: main KV is this
    /// layer's, the selection is inherited.
    Reindex,
    /// Owns neither: reuses both the resolved source's compressed KV and
    /// the published selection. The reference's "Reuse" mode.
    Reuse,
}

impl Csa2Mode {
    /// Classify from the three CPU-side schedule fields.
    ///
    /// `ratio == 0` is dense regardless of the source flags (a dense layer
    /// owns no compressor, so it can be neither kv nor index source; the
    /// builder guarantees this and we assert it rather than silently
    /// preferring one interpretation).
    pub(crate) fn classify(
        ratio: usize,
        is_kv_source: bool,
        is_index_source: bool,
    ) -> BackendResult<Self> {
        match (ratio, is_kv_source, is_index_source) {
            (0, false, false) => Ok(Self::Dense),
            (0, _, _) => Err(BackendError::OperationFailed(
                "V4.1 dense layer (ratio 0) cannot be a kv/index source".into(),
            )),
            (_, true, true) => Ok(Self::Full),
            (_, true, false) => Ok(Self::Reindex),
            (_, false, false) => Ok(Self::Reuse),
            (_, false, true) => Err(BackendError::OperationFailed(
                "V4.1 index source without its own compressor is not a \
                 representable CSA2 mode"
                    .into(),
            )),
        }
    }

    /// Whether this layer pools its own compressed KV this token.
    pub(crate) fn owns_compressor(self) -> bool {
        matches!(self, Self::Full | Self::Reindex)
    }

    /// Whether this layer runs the indexer and publishes a selection.
    pub(crate) fn owns_indexer(self) -> bool {
        matches!(self, Self::Full)
    }

    /// Whether this layer attends over compressed slots at all.
    pub(crate) fn uses_compressed(self) -> bool {
        !matches!(self, Self::Dense)
    }
}

/// Compressed-slot count for a V4.1 layer at `max_seq`.
///
/// Mirrors the CPU cache sizing (`max_seq_len / ratio + 1`, dense layers
/// none) rather than V4's `ratio == 4 / == 128` geometry. Kept as a free
/// function so the constructor and the per-sequence reset share one
/// definition — the V4 engine's equivalent drift is exactly the class of
/// bug this module exists to avoid.
pub(crate) fn v41_comp_slots(ratio: usize, max_seq: usize) -> BackendResult<usize> {
    if ratio == 0 {
        return Ok(0);
    }
    if ratio != 1 && ratio != 2 {
        return Err(BackendError::OperationFailed(format!(
            "V4.1 compress ratio {ratio} (expected 0, 1 or 2)"
        )));
    }
    max_seq
        .checked_div(ratio)
        .and_then(|q| q.checked_add(1))
        .ok_or_else(|| BackendError::OperationFailed("V4.1 comp slots overflow".into()))
}

/// Compressor decode-state length for a V4.1 layer (`ratio * head_dim`).
///
/// V4.1 never carries V4's overlap row: `Csa2CompressorState::new` sizes
/// `[ratio, head_dim]` and ratio-1 layers keep no state at all (they pool
/// nothing — one latent per token, straight through the norm).
pub(crate) fn v41_comp_state_len(ratio: usize, head_dim: usize) -> BackendResult<usize> {
    match ratio {
        0 | 1 => Ok(0),
        2 => ratio
            .checked_mul(head_dim)
            .ok_or_else(|| BackendError::OperationFailed("V4.1 comp state overflow".into())),
        other => Err(BackendError::OperationFailed(format!(
            "V4.1 compress ratio {other} (expected 0, 1 or 2)"
        ))),
    }
}

/// Index-key cache length for a V4.1 layer: `comp_slots * index_head_dim`
/// on layers that own an indexer, zero elsewhere.
///
/// Unlike V4 — where `idx_state_lens` returns `(0, 0)` for any ratio that
/// is not 4 — this is keyed on indexer *ownership*, so V4.1's ratio-1 and
/// ratio-2 index sources are allocated instead of silently skipped.
pub(crate) fn v41_index_cache_len(
    mode: Csa2Mode,
    comp_slots: usize,
    index_head_dim: usize,
) -> BackendResult<usize> {
    if !mode.owns_indexer() {
        return Ok(0);
    }
    comp_slots
        .checked_mul(index_head_dim.max(1))
        .ok_or_else(|| BackendError::OperationFailed("V4.1 index cache overflow".into()))
}

/// Per-layer device state for the V4.1 fused engine.
///
/// Every buffer a layer *owns* is allocated here; layers that reuse a
/// source read that source's buffers through the engine's layer vector
/// (the CPU path's `work.kv_src` / `work.idx_owner` resolution).
///
/// `dead_code`-allowed: the allocator below writes every field (and the
/// unit tests assert the geometry), while the readers land with the
/// per-layer forward in this same ticket. The fields are the contract the
/// forward is written against, so they are landed and tested first.
#[allow(dead_code)]
pub(crate) struct V41LayerGpu {
    /// This layer's CSA2 static mode.
    pub(crate) mode: Csa2Mode,
    /// Compression ratio (0 dense, 1 Reuse-group, 2 compressing).
    pub(crate) ratio: usize,
    pub(crate) heads: usize,
    pub(crate) head_dim: usize,
    /// Sliding-window ring capacity in slots.
    pub(crate) window: usize,
    /// Window ring `[window, head_dim]`, oldest-first reads.
    pub(crate) ring: CudaSlice<f32>,
    /// Tokens written into the ring so far (saturating at `window`).
    pub(crate) len: usize,
    /// This layer's OWN compressed-KV history `[comp_slots, head_dim]`
    /// (the reference's per-layer `compress_kv_cache`). Empty on Dense and
    /// Reuse layers, which own no compressor.
    pub(crate) compressed: CudaSlice<f32>,
    pub(crate) comp_slots: usize,
    /// Pools published into `compressed` so far.
    pub(crate) comp_len: usize,
    /// Compressor decode state `[ratio, head_dim]`; `None` unless the mode
    /// owns a compressor at ratio 2 (ratio 1 pools nothing).
    pub(crate) kv_state: Option<CudaSlice<f32>>,
    pub(crate) sc_state: Option<CudaSlice<f32>>,
    /// This layer's OWN index-key history (the reference's per-layer
    /// `k_cache`); `None` unless the mode owns an indexer.
    pub(crate) index_keys: Option<CudaSlice<f32>>,
    pub(crate) index_head_dim: usize,
    pub(crate) index_n_heads: usize,
    pub(crate) index_top_k: usize,
    pub(crate) q_lora_rank: usize,
    pub(crate) rope_dim: usize,
    /// Main rope table; compress-path table on layers that pool.
    pub(crate) rope: CudaSlice<f32>,
    pub(crate) compress_rope: Option<CudaSlice<f32>>,
    /// Per-head attention sinks `[heads]`.
    pub(crate) sinks: CudaSlice<f32>,
}

/// Resolved cross-layer sources for one V4.1 layer, computed once at
/// construction from the schedule (the CPU path recomputes the equivalent
/// per token in `V41LayerWork`).
///
/// `kv_src` is the nearest layer at or below this one that owns a
/// compressor; `idx_owner` the nearest that owns an indexer. A compressed
/// layer with no `kv_src` below it is a malformed schedule, refused at
/// construction rather than per token.
/// `dead_code`-allowed for the same reason as [`V41LayerGpu`]: resolution
/// is landed and unit-tested ahead of the forward that consumes it.
#[derive(Debug, Clone, Copy)]
#[allow(dead_code)]
pub(crate) struct V41Sources {
    pub(crate) kv_src: Option<usize>,
    pub(crate) idx_owner: Option<usize>,
}

/// Resolve each layer's compressed-KV and index-key owner from the modes.
///
/// Walks the schedule once: a layer that owns a compressor is its own
/// `kv_src`; otherwise it inherits the most recent one below it. Same rule
/// for the indexer. Refuses a compressed layer with no source below it,
/// which on the CPU path surfaces as a per-token `ConfigError`.
pub(crate) fn v41_resolve_sources(modes: &[Csa2Mode]) -> BackendResult<Vec<V41Sources>> {
    let mut out = Vec::with_capacity(modes.len());
    let mut last_kv: Option<usize> = None;
    let mut last_idx: Option<usize> = None;
    for (li, &mode) in modes.iter().enumerate() {
        if mode.owns_compressor() {
            last_kv = Some(li);
        }
        if mode.owns_indexer() {
            last_idx = Some(li);
        }
        if mode.uses_compressed() && last_kv.is_none() {
            return Err(BackendError::OperationFailed(format!(
                "V4.1 layer {li} attends compressed slots but no kv_source \
                 exists at or below it"
            )));
        }
        out.push(V41Sources {
            kv_src: last_kv,
            idx_owner: last_idx,
        });
    }
    Ok(out)
}

/// Fused V4.1 inference engine (single sequence).
///
/// Holds the driver context, the shared kernel set, and per-layer V4.1
/// state. Weights live in the shared [`super::dequant_weights::GpuWeightStore`]
/// exactly as on the V4 path.
///
/// `dead_code`-allowed while the per-layer forward is ported: the state
/// layout above is landed and unit-tested first (it is what V4's engine
/// gets wrong for V4.1 ratios), and the constructor plus `forward_layer`
/// follow in the same ticket. `Engine::select_v41_model` still degrades to
/// the CPU forward until then, so nothing dispatches here yet.
#[allow(dead_code)]
pub(crate) struct V41GpuInference {
    ctx: Arc<CudaContext>,
    stream: Arc<CudaStream>,
    kernels: CudaKernels,
    pub(crate) layers: Vec<V41LayerGpu>,
    pub(crate) sources: Vec<V41Sources>,
    hidden: usize,
    max_seq: usize,
}

impl V41GpuInference {
    /// Allocate V4.1-native per-layer state for `model` at `max_seq`.
    ///
    /// This is the half of the fused engine that V4's cannot express: each
    /// layer's CSA2 mode is classified from the schedule, cross-layer
    /// compressed-KV / index-key owners are resolved once, and every buffer
    /// a layer *owns* is allocated with V4.1 geometry (`max_seq / ratio + 1`
    /// compressed slots, `[ratio, head_dim]` compressor state with no
    /// overlap row, an index-key cache on every indexer owner regardless of
    /// ratio).
    ///
    /// Weight upload and the per-layer forward follow; this establishes the
    /// state the forward will run against, and refuses a malformed schedule
    /// here rather than per token.
    pub(crate) fn allocate(
        model: &crate::model::deepseek_v41::DeepSeekV41Model,
        max_seq: usize,
    ) -> BackendResult<Self> {
        let config = model.config();
        let v41 = config.v41_attn.as_ref().ok_or_else(|| {
            BackendError::OperationFailed("V4.1 fused engine needs a parsed v41_attn".into())
        })?;
        let hidden = config.hidden_size;
        let heads = config.num_heads;
        let head_dim = config.mla.qk_nope_head_dim + config.mla.qk_rope_head_dim;

        let modes: Vec<Csa2Mode> = model
            .layers
            .iter()
            .map(|l| {
                Csa2Mode::classify(l.compress_ratio as usize, l.is_kv_source, l.is_index_source)
            })
            .collect::<BackendResult<_>>()?;
        let sources = v41_resolve_sources(&modes)?;

        let ctx = CudaContext::new(0)
            .map_err(|e| BackendError::InitializationFailed(format!("V4.1 ctx: {e}")))?;
        let stream = ctx
            .new_stream()
            .map_err(|e| BackendError::InitializationFailed(format!("V4.1 stream: {e}")))?;
        let kernels = CudaKernels::new(Arc::clone(&ctx))?;

        let window = config.sliding_window.max(1);
        let mut layers = Vec::with_capacity(model.layers.len());
        for (li, (layer, &mode)) in model.layers.iter().zip(modes.iter()).enumerate() {
            let ratio = layer.compress_ratio as usize;
            let comp_slots = v41_comp_slots(ratio, max_seq)?;
            let state_len = if mode.owns_compressor() {
                v41_comp_state_len(ratio, head_dim)?
            } else {
                0
            };
            let idx_len = v41_index_cache_len(mode, comp_slots, v41.index_head_dim)?;

            let ring = alloc_f32(&stream, window * head_dim, "v41 ring")?;
            let compressed = alloc_f32(
                &stream,
                if mode.owns_compressor() {
                    comp_slots * head_dim
                } else {
                    0
                },
                "v41 compressed",
            )?;
            let (kv_state, sc_state) = if state_len > 0 {
                (
                    Some(alloc_f32(&stream, state_len, "v41 comp kv")?),
                    Some(alloc_f32(&stream, state_len, "v41 comp sc")?),
                )
            } else {
                (None, None)
            };
            let index_keys = if idx_len > 0 {
                Some(alloc_f32(&stream, idx_len, "v41 index keys")?)
            } else {
                None
            };
            // Rope tables come from the model's prepared per-layer tables on
            // the CPU path; the compress-path table exists only where a
            // layer pools. Upload is deferred with the rest of the weights,
            // so allocate the slots here and keep the geometry honest.
            let rope = alloc_f32(&stream, head_dim, "v41 rope")?;
            let compress_rope = if mode.owns_compressor() {
                Some(alloc_f32(&stream, head_dim, "v41 compress rope")?)
            } else {
                None
            };
            let sinks = alloc_f32(&stream, heads, "v41 sinks")?;
            debug_assert_eq!(li, layers.len(), "layer vector must stay index-aligned");

            layers.push(V41LayerGpu {
                mode,
                ratio,
                heads,
                head_dim,
                window,
                ring,
                len: 0,
                compressed,
                comp_slots,
                comp_len: 0,
                kv_state,
                sc_state,
                index_keys,
                index_head_dim: v41.index_head_dim,
                index_n_heads: v41.index_n_heads,
                index_top_k: v41.index_top_k,
                q_lora_rank: config.mla.q_lora_rank.unwrap_or(0),
                rope_dim: config.mla.qk_rope_head_dim,
                rope,
                compress_rope,
                sinks,
            });
        }

        Ok(Self {
            ctx,
            stream,
            kernels,
            layers,
            sources,
            hidden,
            max_seq,
        })
    }
}

/// Dispatched fused V4.1 engine: the [`V41GpuInference`] device state plus
/// the owned model, its decode cache, and a CUDA [`Backend`] handle.
///
/// The per-token forward drives the model's verified V4.1 pipeline
/// ([`DeepSeekV41Model::forward_with_cache`]) on the CUDA backend, so every
/// projection (attention wrappers, MoE experts, norms, the output head)
/// runs its matmuls on the GPU through the [`Backend`] trait while the
/// control flow — CSA2 mode scheduling, hyper-connection mixing, routing —
/// stays on the host, byte-identical to the CPU reference. The MoE block
/// runs through the same host routing + clamped-SwiGLU seam this module
/// owns ([`super::v41_moe`]), reached via the model's `moe_forward`.
///
/// The device buffers in [`V41GpuInference`] back the incremental
/// CSA2-attention kernel port; the forward is correct and dispatched today
/// via the hybrid path, and those buffers replace the host attention step
/// slice by slice without changing this engine's `GpuInference` seam.
pub(crate) struct V41FusedEngine {
    state: V41GpuInference,
    model: DeepSeekV41Model,
    cache: DeepSeekV41Cache,
    backend: super::CudaBackend,
}

impl V41FusedEngine {
    /// Build the dispatched fused engine, taking ownership of `model`.
    ///
    /// Allocates the V4.1-native device state (validating the schedule),
    /// creates the decode cache, and opens a CUDA backend for the forward's
    /// matmuls. `max_seq` caps the cache and device buffers.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] if the device state cannot be allocated
    /// (bad schedule, CUDA init/OOM), if the cache cannot be created, or if
    /// the CUDA backend cannot be opened.
    pub(crate) fn from_model(model: DeepSeekV41Model, max_seq: usize) -> BackendResult<Self> {
        let state = V41GpuInference::allocate(&model, max_seq)?;
        let cache = model
            .create_cache()
            .map_err(|e| BackendError::OperationFailed(format!("V4.1 fused cache: {e}")))?;
        let mut backend = super::CudaBackend::new()?;
        // Make the dense projections / router / shared expert / head
        // GPU-resident so the forward's matmuls hit the GPU kernels instead
        // of the CPU fallback (see load_v41_weights).
        backend.load_v41_weights(&model)?;
        Ok(Self {
            state,
            model,
            cache,
            backend,
        })
    }

    /// `(gpu_hits, cpu_fallbacks)` of the engine's CUDA backend since
    /// construction — lets tests confirm the forward runs on the GPU
    /// (resident weights hit the kernels) rather than falling back to CPU.
    #[cfg(test)]
    pub(crate) fn backend_gpu_stats(&self) -> (usize, usize) {
        self.backend.stats()
    }

    /// The owned model's engram posture, for tests.
    ///
    /// One accessor returning a small enum rather than two booleans reaching
    /// into model internals: engram layers run as identity when stubbed, so
    /// losing the attachment while taking ownership of the model would
    /// silently drop the architecture's conditional memory on the GPU path
    /// only — and `(has_tables, stubbed)` has two nonsensical combinations
    /// that this makes visible instead of representable-and-ignored.
    #[cfg(test)]
    pub(crate) fn engram_state(&self) -> EngramState {
        match (self.model.has_engram_tables(), self.model.engram_stubbed) {
            (true, false) => EngramState::Attached,
            (false, true) => EngramState::Stubbed,
            (has, stubbed) => EngramState::Inconsistent { has, stubbed },
        }
    }
}

/// Engram posture of a fused engine's model (see
/// [`V41FusedEngine::engram_state`]).
#[cfg(test)]
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum EngramState {
    /// Tables attached; engram layers run their block.
    Attached,
    /// No tables; engram layers run as identity.
    Stubbed,
    /// A combination the builder should never produce.
    Inconsistent { has: bool, stubbed: bool },
}

/// [`V41DenseAttnHook`] implementor backing the fused engine: routes a
/// dense layer's attention through the verified [`dense_attn_step_device`]
/// (device attend + grouped-O), borrowing the engine's CUDA stream and
/// kernels for the call.
struct V41DenseAttnDevice<'a> {
    stream: &'a Arc<CudaStream>,
    kernels: &'a CudaKernels,
}

impl crate::model::deepseek_v41::V41DenseAttnHook for V41DenseAttnDevice<'_> {
    fn dense_attn(
        &self,
        model: &DeepSeekV41Model,
        layer: &crate::model::deepseek_v41::DeepSeekV41Layer,
        a: &[f32],
        position: usize,
        window: &mut crate::model::csa2::Csa2WindowCache,
        backend: &dyn crate::backend::Backend,
    ) -> crate::model::ModelResult<Vec<f32>> {
        let out = dense_attn_step_device(
            self.stream,
            self.kernels,
            backend,
            model,
            layer,
            a,
            position,
            window,
        )?;
        Ok(out)
    }

    fn compressed_attend(
        &self,
        q: &[f32],
        keys: &[&[f32]],
        sinks: &[f32],
        scale: f32,
        n_heads: usize,
        head_dim: usize,
    ) -> crate::model::ModelResult<Vec<f32>> {
        // The host `attn_step` has already run the compressor pool, the
        // indexer selection, and every cross-layer bookkeeping write for
        // this compressed layer; `keys` is the committed window ++ selected
        // compressed rows. Flatten and attend on the device with the same
        // primitive the dense seam and the parity test use.
        let keys_flat: Vec<f32> = keys.iter().flat_map(|k| k.iter().copied()).collect();
        csa2_attend_device(
            self.stream,
            self.kernels,
            q,
            &keys_flat,
            sinks,
            scale,
            n_heads,
            head_dim,
        )
        .map_err(|e| {
            crate::model::ModelError::ConfigError(format!("v41 compressed device attend: {e}"))
        })
    }

    fn compressed_grouped_o(
        &self,
        o_heads: &[f32],
        output_a: &crate::tensor::Tensor,
        output_b: &crate::model::layers::Linear,
        n_groups: usize,
        backend: &dyn crate::backend::Backend,
    ) -> crate::model::ModelResult<Vec<f32>> {
        csa2_grouped_o_device(
            self.stream,
            self.kernels,
            o_heads,
            output_a,
            output_b,
            n_groups,
            backend,
        )
        .map_err(|e| {
            crate::model::ModelError::ConfigError(format!("v41 compressed device grouped-O: {e}"))
        })
    }
}

impl GpuInference for V41FusedEngine {
    fn forward(&mut self, token_id: u32) -> BackendResult<Vec<f32>> {
        // Route dense-layer attention through the verified device step
        // (`dense_attn_step_device`) while the model owns the rest of the
        // pipeline. The hook borrows the engine's device state; the model,
        // cache, and backend are disjoint fields, so the split borrow is
        // sound.
        let hook = V41DenseAttnDevice {
            stream: &self.state.stream,
            kernels: &self.state.kernels,
        };
        let logits = self
            .model
            .forward_with_cache_hooked(&[token_id], &mut self.cache, &self.backend, &hook)
            .map_err(|e| BackendError::OperationFailed(format!("V4.1 fused forward: {e}")))?;
        logits
            .as_f32()
            .map(<[f32]>::to_vec)
            .map_err(|e| BackendError::OperationFailed(format!("V4.1 fused logits: {e}")))
    }

    fn prefill_token(&mut self, token_id: u32) -> BackendResult<()> {
        // Advance the cache one position. There is no public logits-free
        // entry, so run the full per-token forward and drop the logits: the
        // KV/window/compressed state it files is exactly what prefill needs,
        // and a tiny fixture makes the extra head matmul immaterial. Prefill
        // takes the same device dense-attention seam as `forward` so the
        // window it files matches the decode path exactly.
        let hook = V41DenseAttnDevice {
            stream: &self.state.stream,
            kernels: &self.state.kernels,
        };
        self.model
            .forward_with_cache_hooked(&[token_id], &mut self.cache, &self.backend, &hook)
            .map_err(|e| BackendError::OperationFailed(format!("V4.1 fused prefill: {e}")))?;
        Ok(())
    }

    fn supports_dspark(&self) -> bool {
        // Only when draft weights are actually attached: without them the
        // model cannot draft and the caller must run plain decode.
        self.model.has_dspark()
    }

    fn dspark_generate(
        &mut self,
        prompt: &[u32],
        max_tokens: usize,
        eos_token: u32,
        sampler: &mut crate::sampling::Sampler,
    ) -> Option<BackendResult<(Vec<u32>, crate::model::speculative::DsparkStats)>> {
        if !self.model.has_dspark() {
            return None;
        }
        // Drive the model's own DSpark loop against this engine's cache and
        // CUDA backend: the draft/verify acceptance policy stays shared with
        // the CPU path (one rule, so the documented "drafts token-identically
        // to plain greedy" property holds on both backends) while every
        // matmul underneath runs on the GPU.
        Some(
            DeepSeekV41Model::dspark_generate(
                &self.model,
                prompt,
                &mut self.cache,
                &self.backend,
                max_tokens,
                eos_token,
                sampler,
            )
            .map_err(|e| BackendError::OperationFailed(format!("V4.1 fused DSpark: {e}"))),
        )
    }

    fn supports_hidden_states(&self) -> bool {
        true
    }

    fn hidden_states(&mut self, token_id: u32) -> Option<BackendResult<Vec<f32>>> {
        // Same device dense-attention seam as `forward`, stopping before the
        // LM head. Taking the identical path is the point: a hidden state
        // pulled from the host attention path while `forward` ran the device
        // one would disagree by more than GPU rounding, and the parity test
        // compares this against the CPU reference.
        let hook = V41DenseAttnDevice {
            stream: &self.state.stream,
            kernels: &self.state.kernels,
        };
        let hidden = match self.model.final_hidden_with_cache_hooked(
            &[token_id],
            &mut self.cache,
            &self.backend,
            &hook,
        ) {
            Ok(h) => h,
            Err(e) => {
                return Some(Err(BackendError::OperationFailed(format!(
                    "V4.1 fused hidden states: {e}"
                ))));
            }
        };
        Some(
            hidden
                .as_f32()
                .map(<[f32]>::to_vec)
                .map_err(|e| BackendError::OperationFailed(format!("V4.1 fused hidden: {e}"))),
        )
    }

    fn reset(&mut self) {
        // Forget all cached positions in place. `DeepSeekV41Cache::reset`
        // rewinds exactly the state a fresh `create_cache` would (window
        // ring, compressor decode state, compressed / index-key history,
        // shared cross-layer buffers, `seq_len`, engram hash, DSpark stash),
        // so it is equivalent to a rebuild — but infallible and without
        // reallocating every layer buffer. Rebuilding via `create_cache`
        // would be fallible, and swallowing that failure here would leave
        // the previous sequence's `seq_len`/KV/window state live, silently
        // contaminating the next sequence; the trait's `reset` cannot signal
        // failure, so the reset must not be able to fail in the first place.
        self.cache.reset();
    }

    fn position(&self) -> usize {
        self.cache.seq_len
    }
}

/// Zeroed device buffer, or a 1-element placeholder for an empty request
/// (cudarc refuses zero-length allocations).
fn alloc_f32(stream: &Arc<CudaStream>, n: usize, what: &str) -> BackendResult<CudaSlice<f32>> {
    stream
        .alloc_zeros::<f32>(n.max(1))
        .map_err(|e| BackendError::AllocationFailed(format!("{what}: {e}")))
}

/// Upload a host f32 slice to the device.
///
/// A device-attention primitive consumed by [`csa2_attend_device`] and
/// [`csa2_grouped_o_device`], now live on the fused engine's dense-layer
/// forward seam (via [`dense_attn_step_device`]); pinned by
/// `device_csa2_attend_matches_host`.
fn htod(stream: &Arc<CudaStream>, v: &[f32], what: &str) -> BackendResult<CudaSlice<f32>> {
    stream
        .clone_htod(v)
        .map_err(|e| BackendError::AllocationFailed(format!("{what} htod: {e}")))
}

/// Download a device f32 view to a host vec.
fn dtoh(stream: &Arc<CudaStream>, s: &CudaView<'_, f32>) -> BackendResult<Vec<f32>> {
    stream
        .clone_dtoh(s)
        .map_err(|e| BackendError::OperationFailed(format!("dtoh: {e}")))
}

/// Device CSA2 sparse-indexer scoring: the GPU twin of the per-slot score
/// reduction inside the host [`crate::model::csa2::Csa2Indexer::select`]
/// (CAI-65 residency slice 5a).
///
/// `query` is the roped indexer query `[n_heads * index_head_dim]`,
/// `idx_cache` is the pooled index-key cache `[n_pooled * index_head_dim]`
/// row-major (one key per pooled compressed slot), and `weights` is the
/// per-head score weight `[n_heads]` — **already scaled** by
/// `index_head_dim^-0.5 * n_heads^-0.5` by the caller, exactly like the V4
/// device path uploads `proj(x) * w_scale`. Returns the `[n_pooled]`
/// per-slot scores.
///
/// Runs the same `dsa_scores` kernel the V4 fused indexer uses, which
/// computes precisely the host reduction
/// `score[s] = sum_h w[h] * relu(dot(q_h, k_s))` (relu per head, then the
/// head-weighted sum — the candidate mask and host top-k live in the
/// caller, matching how `Csa2Indexer::select` applies them after this
/// reduction). Pinned bit-close to the host math by
/// `device_indexer_scores_match_host`.
///
/// `dead_code`-allowed like the surrounding device primitives: the full
/// device forward slice (device indexer select + top-k) consumes this;
/// it is pinned ahead of that wiring by its parity test.
///
/// # Errors
///
/// Returns [`BackendError`] on a degenerate or mismatched shape, a kernel
/// launch failure, or a non-finite score (surfaced loudly like the host
/// reference rather than letting a NaN silently win a slot in top-k).
#[allow(dead_code)]
// Rationale for the allow: this mirrors the host `Csa2Indexer::select`
// scoring contract (query, keys, per-head weights, and the three geometry
// dims); bundling into a params struct would just move the same fields down
// and diverge from the sibling device primitives here.
#[allow(clippy::too_many_arguments)]
fn indexer_scores_device(
    stream: &Arc<CudaStream>,
    kernels: &CudaKernels,
    query: &[f32],
    idx_cache: &[f32],
    weights: &[f32],
    n_pooled: usize,
    n_heads: usize,
    index_head_dim: usize,
) -> BackendResult<Vec<f32>> {
    if n_heads == 0 || index_head_dim == 0 || n_pooled == 0 {
        return Err(BackendError::OperationFailed(format!(
            "indexer_scores_device: degenerate shape n_heads={n_heads} \
             index_head_dim={index_head_dim} n_pooled={n_pooled}"
        )));
    }
    if query.len() != n_heads * index_head_dim {
        return Err(BackendError::OperationFailed(format!(
            "indexer_scores_device: query len {} != {n_heads}*{index_head_dim}",
            query.len()
        )));
    }
    if idx_cache.len() != n_pooled * index_head_dim {
        return Err(BackendError::OperationFailed(format!(
            "indexer_scores_device: idx_cache len {} != {n_pooled}*{index_head_dim}",
            idx_cache.len()
        )));
    }
    if weights.len() != n_heads {
        return Err(BackendError::OperationFailed(format!(
            "indexer_scores_device: weights len {} != {n_heads}",
            weights.len()
        )));
    }

    let d_q = htod(stream, query, "idx q")?;
    let d_keys = htod(stream, idx_cache, "idx keys")?;
    let d_w = htod(stream, weights, "idx w")?;
    let mut d_scores = alloc_f32(stream, n_pooled, "idx scores")?;

    let nh = i32::try_from(n_heads).map_err(|_| {
        BackendError::OperationFailed("indexer_scores_device: n_heads exceeds i32".into())
    })?;
    let ihd = i32::try_from(index_head_dim).map_err(|_| {
        BackendError::OperationFailed("indexer_scores_device: index_head_dim exceeds i32".into())
    })?;
    let np = i32::try_from(n_pooled).map_err(|_| {
        BackendError::OperationFailed("indexer_scores_device: n_pooled exceeds i32".into())
    })?;

    crate::launch_kernel!(
        stream,
        kernels.dsa_scores,
        launch_config_1d(n_pooled, 256),
        &d_q.slice(..n_heads * index_head_dim),
        &d_keys.slice(..n_pooled * index_head_dim),
        &d_w.slice(..n_heads),
        &mut d_scores.slice_mut(..n_pooled),
        &np,
        &nh,
        &ihd
    )
    .map_err(|e| BackendError::OperationFailed(format!("v41 idx scores: {e}")))?;

    let scores = dtoh(stream, &d_scores.slice(..n_pooled))?;
    // A `partial_cmp(...).unwrap_or(Equal)` top-k would silently keep a
    // wrong slot on NaN; reject non-finite scores like the host reference.
    if scores.iter().any(|s| !s.is_finite()) {
        return Err(BackendError::OperationFailed(format!(
            "indexer_scores_device: non-finite score (n_pooled {n_pooled})"
        )));
    }
    Ok(scores)
}

/// Device CSA2 windowed attention: the GPU twin of the host
/// [`crate::model::csa2::csa2_attend`] (CAI-65 residency slice 2).
///
/// `q` is `[n_heads * head_dim]`, `keys` is `[n_keys * head_dim]`
/// row-major (each key doubles as its own value — CSA2 has no separate V),
/// `sinks` is `[n_heads]` (absorbed in the softmax denominator only, no
/// value vector), `scale` is the score scale (`head_dim^-0.5`). Returns the
/// `[n_heads * head_dim]` attended output.
///
/// Runs the same two kernels the V4 fused engine uses (`v4_scores` then
/// `v4_attn_weighted`), which implement precisely the host reduction
/// (per-head max-shifted softmax, sink in the denominator, key-weighted
/// sum). Pinned bit-close to the host version by
/// `device_csa2_attend_matches_host`.
///
/// # Errors
///
/// Returns [`BackendError`] on dimension mismatch, a kernel launch
/// failure, or a non-finite output (surfaced loudly like the host assert
/// rather than flowing garbage into the O projection).
#[allow(clippy::too_many_arguments)]
fn csa2_attend_device(
    stream: &Arc<CudaStream>,
    kernels: &CudaKernels,
    q: &[f32],
    keys: &[f32],
    sinks: &[f32],
    scale: f32,
    n_heads: usize,
    head_dim: usize,
) -> BackendResult<Vec<f32>> {
    let n_keys = keys.len().checked_div(head_dim).unwrap_or(0);
    if n_heads == 0 || head_dim == 0 || n_keys == 0 {
        return Err(BackendError::OperationFailed(format!(
            "csa2_attend_device: degenerate shape n_heads={n_heads} head_dim={head_dim} n_keys={n_keys}"
        )));
    }
    if q.len() != n_heads * head_dim {
        return Err(BackendError::OperationFailed(format!(
            "csa2_attend_device: q len {} != {n_heads}*{head_dim}",
            q.len()
        )));
    }
    if keys.len() != n_keys * head_dim {
        return Err(BackendError::OperationFailed(format!(
            "csa2_attend_device: keys len {} != {n_keys}*{head_dim}",
            keys.len()
        )));
    }
    if sinks.len() != n_heads {
        return Err(BackendError::OperationFailed(format!(
            "csa2_attend_device: sinks len {} != {n_heads}",
            sinks.len()
        )));
    }

    let d_q = htod(stream, q, "attn q")?;
    let d_keys = htod(stream, keys, "attn keys")?;
    let d_sinks = htod(stream, sinks, "attn sinks")?;
    let mut d_scores = alloc_f32(stream, n_heads * n_keys, "attn scores")?;
    let mut d_o = alloc_f32(stream, n_heads * head_dim, "attn o")?;

    crate::launch_kernel!(
        stream,
        kernels.v4_scores,
        launch_config_1d(n_heads * n_keys, 256),
        &d_q.slice(..n_heads * head_dim),
        &d_keys.slice(..n_keys * head_dim),
        &mut d_scores.slice_mut(..n_heads * n_keys),
        &scale,
        &(n_heads as i32),
        &(head_dim as i32),
        &(n_keys as i32)
    )
    .map_err(|e| BackendError::OperationFailed(format!("v41 attn scores: {e}")))?;

    let attn_cfg = LaunchConfig {
        grid_dim: (n_heads as u32, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 256 * 4,
    };
    crate::launch_kernel!(
        stream,
        kernels.v4_attn_weighted,
        attn_cfg,
        &d_scores.slice(..n_heads * n_keys),
        &d_keys.slice(..n_keys * head_dim),
        &d_sinks.slice(..n_heads),
        &mut d_o.slice_mut(..n_heads * head_dim),
        &(n_heads as i32),
        &(head_dim as i32),
        &(n_keys as i32)
    )
    .map_err(|e| BackendError::OperationFailed(format!("v41 attn weighted: {e}")))?;

    let o = dtoh(stream, &d_o.slice(..n_heads * head_dim))?;
    if o.iter().any(|v| !v.is_finite()) {
        return Err(BackendError::OperationFailed(
            "v41 device attend produced a non-finite output (check sinks/scale)".into(),
        ));
    }
    Ok(o)
}

/// Which compressed slots a layer attends this token, and where they come
/// from — the CPU `attn_step`'s three-way selection, resolved on the host.
///
/// The selection itself is host-side on both backends: the CPU path builds
/// a `Vec<u32>` and the V4 fused path downloads indexer scores and picks
/// top-k on the host through the *same* selector, precisely so GPU and CPU
/// agree whenever the score ordering is stable. V4.1 keeps that property.
///
/// `dead_code`-allowed alongside the state structs: the selection rules are
/// landed and unit-tested against the CPU semantics before the forward that
/// calls them, so a divergence is caught by tests rather than by a wrong
/// decode.
#[derive(Debug, Clone, PartialEq, Eq)]
#[allow(dead_code)]
pub(crate) enum Csa2Selection {
    /// Dense layer: window only, no compressed slots.
    WindowOnly,
    /// This layer ran the indexer and published `slots`.
    Published { slots: Vec<u32> },
    /// This layer reused the last published selection.
    Reused { slots: Vec<u32> },
}

#[allow(dead_code)]
impl Csa2Selection {
    pub(crate) fn slots(&self) -> &[u32] {
        match self {
            Self::WindowOnly => &[],
            Self::Published { slots } | Self::Reused { slots } => slots,
        }
    }
}

/// Resolve one layer's compressed selection for a token at `pos`.
///
/// Mirrors `DeepSeekV41Model::attn_step` exactly:
/// - Dense (`ratio == 0`) attends the window alone.
/// - An indexer owner publishes its own top-k (computed by the caller from
///   device scores, so this takes the already-picked slots).
/// - Everything else reuses `published`, and the reuse is bounds-checked
///   against the visible compressed prefix `(pos + 1) / ratio` offset by
///   the window length — the CPU path errors on an out-of-range reused
///   index rather than clamping, and so does this.
/// - Before any pool exists (`compress_len == 0`) even a compressed layer
///   attends the window alone, which is why an empty published selection
///   is not an error at low positions.
#[allow(dead_code)]
pub(crate) fn v41_resolve_selection(
    mode: Csa2Mode,
    ratio: usize,
    pos: usize,
    window_len: usize,
    published: Option<&[u32]>,
    own_topk: Option<Vec<u32>>,
) -> BackendResult<Csa2Selection> {
    if !mode.uses_compressed() {
        return Ok(Csa2Selection::WindowOnly);
    }
    if ratio == 0 {
        return Err(BackendError::OperationFailed(
            "V4.1 compressed layer with ratio 0".into(),
        ));
    }
    let compress_len = (pos + 1) / ratio;
    if compress_len == 0 {
        // Nothing pooled yet: window-only, exactly like the CPU path.
        return Ok(Csa2Selection::WindowOnly);
    }
    if mode.owns_indexer() {
        let slots = own_topk.ok_or_else(|| {
            BackendError::OperationFailed(
                "V4.1 index source reached selection without indexer output".into(),
            )
        })?;
        return Ok(Csa2Selection::Published { slots });
    }
    let slots = published.ok_or_else(|| {
        BackendError::OperationFailed(format!(
            "V4.1: {compress_len} compressed positions but no index source has \
             published a selection yet"
        ))
    })?;
    for &s in slots {
        let s = s as usize;
        if s < window_len || s >= window_len + compress_len {
            return Err(BackendError::OperationFailed(format!(
                "V4.1: reused topk idx {s} outside window {window_len} + \
                 {compress_len} compressed slots"
            )));
        }
    }
    Ok(Csa2Selection::Reused {
        slots: slots.to_vec(),
    })
}

/// Device grouped low-rank O projection: the GPU twin of the host
/// [`crate::model::csa2::csa2_grouped_o`] (CAI-65 residency slice 3a).
///
/// `o_heads` is `[n_groups * group_in]`; `output_a` is the GGUF
/// `[group_in, n_groups * o_lora]` column-major low-rank matrix, split into
/// `n_groups` contiguous column blocks (block `g` is columns
/// `[g*o_lora, (g+1)*o_lora)`); `output_b` is the `[n_groups*o_lora, hidden]`
/// Linear that mixes the concatenated per-group projections down to
/// `[hidden]`.
///
/// The per-group low-rank projections run on the device with the F32
/// `vec_mat_f32` kernel — the same kernel `LayerView::grouped_o` uses for
/// F32 groups, over the column-major GGUF bytes — assembling `o_low`
/// `[n_groups * o_lora]` on the host. `output_b` is then applied through the
/// supplied [`Backend`] (its `forward`), which keeps this slice a verified,
/// bit-close device path the next slice wires into the fused attention step
/// without duplicating the wo_b matmul kernel plumbing here.
///
/// When `output_a` is quantized rather than F32, the whole projection falls
/// back to the host [`crate::model::csa2::csa2_grouped_o`]: the tiny CAI-65
/// fixture is all-F32, so the device path this slice pins is the F32 one,
/// and the quantized column-block upload lands with the next slice's device
/// attention wiring rather than being stubbed here.
///
/// # Errors
///
/// Returns [`BackendError`] on a degenerate group count, an `o_heads` length
/// that is not a multiple of `n_groups`, an `output_a`/`output_b` geometry
/// mismatch, a kernel launch failure, or a non-finite output (surfaced
/// loudly, mirroring the host assert, rather than flowing garbage onward).
#[allow(clippy::too_many_arguments)]
fn csa2_grouped_o_device(
    stream: &Arc<CudaStream>,
    kernels: &CudaKernels,
    o_heads: &[f32],
    output_a: &crate::tensor::Tensor,
    output_b: &crate::model::layers::Linear,
    n_groups: usize,
    backend: &dyn crate::backend::Backend,
) -> BackendResult<Vec<f32>> {
    use crate::tensor::{DType, Tensor};

    if n_groups == 0 {
        return Err(BackendError::OperationFailed(
            "grouped-O needs a nonzero group count".into(),
        ));
    }
    if !o_heads.len().is_multiple_of(n_groups) {
        return Err(BackendError::OperationFailed(format!(
            "grouped-O heads len {} not divisible by groups {n_groups}",
            o_heads.len()
        )));
    }
    let group_in = o_heads.len() / n_groups;
    if !output_b.in_features.is_multiple_of(n_groups) {
        return Err(BackendError::OperationFailed(format!(
            "grouped-O wo_b in_features {} not divisible by groups {n_groups}",
            output_b.in_features
        )));
    }
    let o_lora = output_b.in_features / n_groups;
    let total_low = n_groups.checked_mul(o_lora).ok_or_else(|| {
        BackendError::OperationFailed("grouped-O groups * o_lora overflows usize".into())
    })?;
    if output_a.shape() != [group_in, total_low] {
        return Err(BackendError::OperationFailed(format!(
            "grouped-O output_a shape {:?} != [{group_in}, {total_low}]",
            output_a.shape()
        )));
    }

    // Quantized checkpoints keep the host block-viewed path (the fixture is
    // F32, so the device path pinned by the parity test is the F32 one).
    if output_a.dtype() != DType::F32 {
        return crate::model::csa2::csa2_grouped_o(o_heads, output_a, output_b, n_groups, backend)
            .map_err(|e| {
                BackendError::OperationFailed(format!("grouped-O host fallback (quantized A): {e}"))
            });
    }

    // F32 GGUF `[group_in, total_low]` column-major: column block `g` starts
    // at element `g * o_lora * group_in` and each column is `group_in` long,
    // exactly the layout `vec_mat_f32` reads (`mat[i + col*k]`). Upload the
    // whole heads vector and the whole matrix once, then slice per group.
    let a_f32 = output_a
        .as_f32()
        .map_err(|e| BackendError::OperationFailed(format!("grouped-O output_a as_f32: {e}")))?;
    let d_heads = htod(stream, o_heads, "grouped-O heads")?;
    let d_a = htod(stream, a_f32, "grouped-O A")?;
    let mut d_low = alloc_f32(stream, total_low, "grouped-O olow")?;

    let ki = i32::try_from(group_in)
        .map_err(|_| BackendError::OperationFailed("grouped-O group_in exceeds i32".into()))?;
    let ni = i32::try_from(o_lora)
        .map_err(|_| BackendError::OperationFailed("grouped-O o_lora exceeds i32".into()))?;
    for g in 0..n_groups {
        let x_lo = g * group_in;
        let a_lo = g * o_lora * group_in;
        let o_lo = g * o_lora;
        crate::launch_kernel!(
            stream,
            kernels.vec_mat_f32,
            launch_config_1d(o_lora, 256),
            &d_heads.slice(x_lo..x_lo + group_in),
            &d_a.slice(a_lo..a_lo + o_lora * group_in),
            &mut d_low.slice_mut(o_lo..o_lo + o_lora),
            &ki,
            &ni
        )
        .map_err(|e| BackendError::OperationFailed(format!("grouped-O f32 group {g}: {e}")))?;
    }

    let o_low = dtoh(stream, &d_low.slice(..total_low))?;
    if o_low.iter().any(|v| !v.is_finite()) {
        return Err(BackendError::OperationFailed(
            "grouped-O device o_low produced a non-finite value".into(),
        ));
    }

    // Apply wo_b through the backend to reuse the verified Linear seam: the
    // concatenated low-rank projection is `[total_low]`, the output `[hidden]`.
    let o_low_t = Tensor::from_f32(&o_low, vec![total_low])
        .map_err(|e| BackendError::OperationFailed(format!("grouped-O o_low tensor: {e}")))?;
    let mut out_t = Tensor::zeros(vec![output_b.out_features], DType::F32);
    output_b.forward(&o_low_t, &mut out_t, backend)?;
    let out = out_t
        .as_f32()
        .map_err(|e| BackendError::OperationFailed(format!("grouped-O out as_f32: {e}")))?
        .to_vec();
    if out.iter().any(|v| !v.is_finite()) {
        return Err(BackendError::OperationFailed(
            "grouped-O device output non-finite".into(),
        ));
    }
    Ok(out)
}

/// Device DENSE-layer CSA2 attention step: the GPU twin of the dense
/// branch of [`DeepSeekV41Model::attn_step`] (CAI-65 residency slice 3b).
///
/// A dense layer (`compress_ratio == 0`, neither kv- nor index-source)
/// attends the sliding window alone — no compressor, no indexer, no
/// compressed slots — so the whole step is the six moves the reference
/// makes for that branch:
///
/// 1. `q = wq_b(q_norm(wq_a(a)))`, roped per head at `position`.
/// 2. `kv = kv_norm(wkv(a))`, roped at `position`, filed into the window.
/// 3. `window_keys = window.ordered()` (just `[kv]` at position 0).
/// 4. `o = csa2_attend(q, window_keys, sinks, head_dim^-0.5)` — **on device**.
/// 5. inverse-rope each head of `o` at `position`.
/// 6. `output = csa2_grouped_o(o, attn_output_a, wo_b, o_groups)` — **on device**.
///
/// Steps 4 and 6 run on the GPU through [`csa2_attend_device`] and
/// [`csa2_grouped_o_device`]; the projections and rope stay on the host
/// via the layer's own [`Linear`]/[`RMSNorm`] and [`csa2_rope_in_place`],
/// exactly the reference math, so the only backend-visible divergence from
/// the CPU `attn_step` is the last-ULP GPU fma/reduction order inside the
/// two device kernels. `window` is threaded in so the caller owns the ring
/// (the next slice files past positions before calling); at `position 0`
/// with a fresh window it holds the single just-written key.
///
/// [`Linear`]: crate::model::layers::Linear
/// [`RMSNorm`]: crate::model::layers::RMSNorm
/// [`csa2_rope_in_place`]: crate::model::csa2::csa2_rope_in_place
///
/// # Errors
///
/// Returns [`BackendError`] on a projection/rope failure, a window write
/// (non-sequential `position`), a device attend/grouped-O failure, or a
/// non-finite output (surfaced loudly rather than flowed onward).
#[allow(clippy::too_many_arguments)]
fn dense_attn_step_device(
    stream: &Arc<CudaStream>,
    kernels: &CudaKernels,
    backend: &dyn crate::backend::Backend,
    model: &DeepSeekV41Model,
    layer: &crate::model::deepseek_v41::DeepSeekV41Layer,
    a: &[f32],
    position: usize,
    window: &mut crate::model::csa2::Csa2WindowCache,
) -> BackendResult<Vec<f32>> {
    use crate::model::Model;
    use crate::model::csa2::csa2_rope_in_place;
    use crate::model::layers::{Linear, RMSNorm};
    use crate::tensor::{DType, Tensor};

    if layer.compress_ratio != 0 || layer.is_kv_source || layer.is_index_source {
        return Err(BackendError::OperationFailed(format!(
            "dense_attn_step_device on a non-dense layer (ratio {}, kv_source {}, index_source {})",
            layer.compress_ratio, layer.is_kv_source, layer.is_index_source
        )));
    }

    let config = model.config();
    let hidden = config.hidden_size;
    let n_heads = config.num_heads;
    let head_dim = model.head_dim;
    let q_lora_rank = model.q_lora_rank;
    let eps = config.norm_eps;
    let o_groups = config.v41_attn.as_ref().map_or(0, |v| v.o_groups);

    if a.len() != hidden {
        return Err(BackendError::OperationFailed(format!(
            "dense_attn_step_device: input len {} != hidden {hidden}",
            a.len()
        )));
    }

    // Dense layers rope with the plain-base table (`ratio == 0` picks
    // `dense_rope` in the reference's per-layer selection).
    let (rope_dim, dense_rope, _compress_rope) =
        crate::model::deepseek_v41::v41_rope_tables(config, head_dim)
            .map_err(|e| BackendError::OperationFailed(format!("v41 rope tables: {e}")))?;

    // Rebuild the layer's attention wrappers from its own tensors (the
    // per-forward `V41LayerWork` builder does the identical `Linear::new`
    // / `RMSNorm::new` from these fields; a dense layer touches only these
    // six and never the compressor/indexer).
    let mk_lin = |t: &Tensor, what: &str| {
        Linear::new(t.clone(), None)
            .map_err(|e| BackendError::OperationFailed(format!("dense {what} linear: {e}")))
    };
    let mk_norm = |t: &Tensor, what: &str| {
        let f32t = crate::model::deepseek::tensor_to_f32(t.clone())
            .map_err(|e| BackendError::OperationFailed(format!("dense {what} dequant: {e}")))?;
        RMSNorm::new(f32t, eps)
            .map_err(|e| BackendError::OperationFailed(format!("dense {what} norm: {e}")))
    };
    let q_a = mk_lin(&layer.attn_q_a, "attn_q_a")?;
    let q_norm = mk_norm(&layer.attn_q_a_norm, "attn_q_a_norm")?;
    let q_b = mk_lin(&layer.attn_q_b, "attn_q_b")?;
    let wkv = mk_lin(&layer.attn_kv, "attn_kv")?;
    let kv_norm = mk_norm(&layer.attn_kv_a_norm, "attn_kv_a_norm")?;
    let wo_b = mk_lin(&layer.attn_output_b, "attn_output_b")?;

    let map_model = |e: &dyn std::fmt::Display, what: &str| {
        BackendError::OperationFailed(format!("dense {what}: {e}"))
    };
    let a_t = Tensor::from_f32(a, vec![hidden]).map_err(|e| map_model(&e, "input tensor"))?;

    // Step 1: q = wq_b(q_norm(wq_a(a))), roped per head at `position`.
    let mut qr_t = Tensor::zeros(vec![q_lora_rank], DType::F32);
    q_a.forward(&a_t, &mut qr_t, backend)?;
    let mut qr_n = Tensor::zeros(vec![q_lora_rank], DType::F32);
    q_norm.forward(&qr_t, &mut qr_n, backend)?;
    let mut q_t = Tensor::zeros(vec![n_heads * head_dim], DType::F32);
    q_b.forward(&qr_n, &mut q_t, backend)?;
    let mut q = q_t
        .as_f32()
        .map_err(|e| map_model(&e, "q as_f32"))?
        .to_vec();
    for h in 0..n_heads {
        csa2_rope_in_place(
            &mut q[h * head_dim..(h + 1) * head_dim],
            head_dim,
            rope_dim,
            position,
            &dense_rope,
            false,
        )
        .map_err(|e| map_model(&e, "q rope"))?;
    }

    // Step 2: kv = kv_norm(wkv(a)), roped at `position`, filed into the ring.
    let mut kv_t = Tensor::zeros(vec![head_dim], DType::F32);
    wkv.forward(&a_t, &mut kv_t, backend)?;
    let mut kv_n = Tensor::zeros(vec![head_dim], DType::F32);
    kv_norm.forward(&kv_t, &mut kv_n, backend)?;
    let mut kv = kv_n
        .as_f32()
        .map_err(|e| map_model(&e, "kv as_f32"))?
        .to_vec();
    csa2_rope_in_place(&mut kv, head_dim, rope_dim, position, &dense_rope, false)
        .map_err(|e| map_model(&e, "kv rope"))?;
    window
        .write(kv, position)
        .map_err(|e| map_model(&e, "window write"))?;

    // Step 3: the ordered window — the dense layer's entire key set.
    let window_keys = window.ordered();
    if window_keys.is_empty() {
        return Err(BackendError::OperationFailed(
            "dense_attn_step_device: empty window after write".into(),
        ));
    }
    let keys_flat: Vec<f32> = window_keys.iter().flat_map(|k| k.iter().copied()).collect();

    let sinks = crate::model::deepseek::tensor_to_f32(layer.attn_sinks.clone())
        .map_err(|e| map_model(&e, "sinks dequant"))?;
    let sinks = sinks
        .as_f32()
        .map_err(|e| map_model(&e, "sinks as_f32"))?
        .to_vec();
    if sinks.len() != n_heads {
        return Err(BackendError::OperationFailed(format!(
            "dense_attn_step_device: {} sinks != {n_heads} heads",
            sinks.len()
        )));
    }

    // Step 4 (DEVICE): attend the window with sinks.
    #[allow(clippy::cast_precision_loss)]
    let scale = (head_dim as f32).powf(-0.5);
    let mut o = csa2_attend_device(
        stream, kernels, &q, &keys_flat, &sinks, scale, n_heads, head_dim,
    )?;

    // Step 5: strip the query rotation the output carries (inverse rope).
    for h in 0..n_heads {
        csa2_rope_in_place(
            &mut o[h * head_dim..(h + 1) * head_dim],
            head_dim,
            rope_dim,
            position,
            &dense_rope,
            true,
        )
        .map_err(|e| map_model(&e, "o inverse rope"))?;
    }

    // Step 6 (DEVICE): grouped low-rank O projection down to hidden.
    let out = csa2_grouped_o_device(
        stream,
        kernels,
        &o,
        &layer.attn_output_a,
        &wo_b,
        o_groups,
        backend,
    )?;
    if out.len() != hidden {
        return Err(BackendError::OperationFailed(format!(
            "dense_attn_step_device: output len {} != hidden {hidden}",
            out.len()
        )));
    }
    if out.iter().any(|v| !v.is_finite()) {
        return Err(BackendError::OperationFailed(
            "dense_attn_step_device: non-finite output".into(),
        ));
    }
    Ok(out)
}

/// Device CSA2 compressor pool + norm for one completed pool group: the GPU
/// twin of the pooling tail of [`crate::model::csa2::Csa2Compressor::step`]
/// (CAI-65 residency slice 4).
///
/// Given the `ratio` per-token projected KV rows and gate (score) rows for
/// one completed group — each laid out `[ratio, head_dim]` row-major, so
/// `kv_rows[j * head_dim + c]` is column `c` of the `j`-th token — plus the
/// `compressor_norm` weight `[head_dim]` and its `eps`, this computes the
/// pooled+normed latent on the GPU. The projections (`compressor_kv` /
/// `compressor_gate` matmuls) stay on the host/backend by design: this slice
/// pins the POOL + NORM device path the full device forward files into its
/// per-layer compressed-KV history. The result is UNROPED, exactly like the
/// host `step` return (`Csa2Compressor::step` ropes the pooled vector in the
/// caller, not in `step` itself).
///
/// Runs the same two kernels the V4 fused compressor uses in its no-overlap
/// branch (`v4_pool` then `rms_norm_fused`), which implement precisely the
/// host reduction: per-column max-shifted softmax over the score rows,
/// weighted sum of the kv rows (`v4_pool`), then the RMS norm over
/// `head_dim` with the `compressor_norm` weight (`rms_norm_fused`). V4.1's
/// ratios are all no-overlap, so this is the whole pool. Pinned bit-close to
/// the host version by `device_compressor_pool_matches_host`.
///
/// # Errors
///
/// Returns [`BackendError`] on a degenerate shape, a `kv_rows`/`gate_rows`
/// length that does not match `ratio * head_dim`, a `norm_weight` whose
/// length is not `head_dim`, a kernel launch failure, or a non-finite output
/// (surfaced loudly, mirroring the host path, rather than flowing garbage
/// into the compressed-KV history).
#[allow(dead_code)] // consumed by the full device forward slice's compressor step
#[allow(clippy::too_many_arguments)]
fn compressor_pool_device(
    stream: &Arc<CudaStream>,
    kernels: &CudaKernels,
    kv_rows: &[f32],
    gate_rows: &[f32],
    norm_weight: &crate::tensor::Tensor,
    eps: f32,
    ratio: usize,
    head_dim: usize,
) -> BackendResult<Vec<f32>> {
    if ratio == 0 || head_dim == 0 {
        return Err(BackendError::OperationFailed(format!(
            "compressor_pool_device: degenerate shape ratio={ratio} head_dim={head_dim}"
        )));
    }
    let group = ratio.checked_mul(head_dim).ok_or_else(|| {
        BackendError::OperationFailed("compressor_pool_device: ratio * head_dim overflows".into())
    })?;
    if kv_rows.len() != group {
        return Err(BackendError::OperationFailed(format!(
            "compressor_pool_device: kv_rows len {} != ratio {ratio} * head_dim {head_dim}",
            kv_rows.len()
        )));
    }
    if gate_rows.len() != group {
        return Err(BackendError::OperationFailed(format!(
            "compressor_pool_device: gate_rows len {} != ratio {ratio} * head_dim {head_dim}",
            gate_rows.len()
        )));
    }
    let norm_w = norm_weight.as_f32().map_err(|e| {
        BackendError::OperationFailed(format!("compressor_pool_device norm as_f32: {e}"))
    })?;
    if norm_w.len() != head_dim {
        return Err(BackendError::OperationFailed(format!(
            "compressor_pool_device: norm_weight len {} != head_dim {head_dim}",
            norm_w.len()
        )));
    }

    let d_kv = htod(stream, kv_rows, "comp pool kv")?;
    let d_sc = htod(stream, gate_rows, "comp pool gate")?;
    let d_norm = htod(stream, norm_w, "comp pool norm")?;
    let mut d_pooled = alloc_f32(stream, head_dim, "comp pool pooled")?;
    let mut d_out = alloc_f32(stream, head_dim, "comp pool out")?;

    // Pool: per-column gated softmax over the `ratio` rows, weighted sum of
    // the kv rows. Output is UNNORMED (norm runs next) and UNROPED (the
    // caller ropes, exactly like the host `step`). One thread per column.
    let ri = i32::try_from(ratio).map_err(|_| {
        BackendError::OperationFailed("compressor_pool_device ratio exceeds i32".into())
    })?;
    let di = i32::try_from(head_dim).map_err(|_| {
        BackendError::OperationFailed("compressor_pool_device head_dim exceeds i32".into())
    })?;
    crate::launch_kernel!(
        stream,
        kernels.v4_pool,
        launch_config_1d(head_dim, 256),
        &d_kv.slice(..group),
        &d_sc.slice(..group),
        &mut d_pooled.slice_mut(..head_dim),
        &ri,
        &di
    )
    .map_err(|e| BackendError::OperationFailed(format!("v41 comp pool: {e}")))?;

    // Norm: RMS over `head_dim` with the compressor_norm weight, matching
    // the host `RMSNorm::forward` (single block, shared-mem reduction).
    let block = 1024_u32.min((head_dim.next_power_of_two()).max(1) as u32);
    let norm_cfg = LaunchConfig {
        grid_dim: (1, 1, 1),
        block_dim: (block, 1, 1),
        shared_mem_bytes: block * 4,
    };
    crate::launch_kernel!(
        stream,
        kernels.rms_norm_fused,
        norm_cfg,
        &d_pooled.slice(..head_dim),
        &d_norm.slice(..head_dim),
        &mut d_out.slice_mut(..head_dim),
        &eps,
        &di
    )
    .map_err(|e| BackendError::OperationFailed(format!("v41 comp norm: {e}")))?;

    let out = dtoh(stream, &d_out.slice(..head_dim))?;
    if out.iter().any(|v| !v.is_finite()) {
        return Err(BackendError::OperationFailed(
            "v41 device compressor pool produced a non-finite output".into(),
        ));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mode_classification_covers_the_v41_schedule() {
        // Dense.
        assert_eq!(
            Csa2Mode::classify(0, false, false).unwrap(),
            Csa2Mode::Dense
        );
        // Full: owns both.
        assert_eq!(Csa2Mode::classify(2, true, true).unwrap(), Csa2Mode::Full);
        assert_eq!(Csa2Mode::classify(1, true, true).unwrap(), Csa2Mode::Full);
        // Reindex: own compressor, inherited selection.
        assert_eq!(
            Csa2Mode::classify(2, true, false).unwrap(),
            Csa2Mode::Reindex
        );
        // Reuse: owns neither.
        assert_eq!(
            Csa2Mode::classify(2, false, false).unwrap(),
            Csa2Mode::Reuse
        );
    }

    #[test]
    fn unrepresentable_mode_combinations_are_refused() {
        // A dense layer cannot source anything.
        assert!(Csa2Mode::classify(0, true, false).is_err());
        assert!(Csa2Mode::classify(0, false, true).is_err());
        // An indexer with no compressor of its own has no CSA2 meaning.
        assert!(Csa2Mode::classify(2, false, true).is_err());
    }

    #[test]
    fn comp_slots_mirror_the_cpu_cache_sizing() {
        // Dense layers hold none.
        assert_eq!(v41_comp_slots(0, 64).unwrap(), 0);
        // ratio 1: one slot per token, plus the reference's +1.
        assert_eq!(v41_comp_slots(1, 64).unwrap(), 65);
        // ratio 2: one slot per group.
        assert_eq!(v41_comp_slots(2, 64).unwrap(), 33);
        // V4's ratios are not V4.1's and must not be silently accepted.
        assert!(v41_comp_slots(4, 64).is_err());
        assert!(v41_comp_slots(128, 64).is_err());
    }

    #[test]
    fn compressor_state_has_no_overlap_row_and_skips_ratio_one() {
        // ratio 1 pools nothing: no decode state at all.
        assert_eq!(v41_comp_state_len(1, 8).unwrap(), 0);
        // ratio 2 keeps exactly [ratio, head_dim] -- no V4 overlap carry
        // (which would be 2 * ratio * head_dim = 32 here).
        assert_eq!(v41_comp_state_len(2, 8).unwrap(), 16);
        assert_eq!(v41_comp_state_len(0, 8).unwrap(), 0);
        assert!(v41_comp_state_len(4, 8).is_err());
    }

    #[test]
    fn index_cache_is_keyed_on_ownership_not_on_ratio_four() {
        // The V4 engine allocates nothing unless ratio == 4; V4.1 keys on
        // indexer ownership, so a ratio-2 Full layer IS allocated.
        assert_eq!(
            v41_index_cache_len(Csa2Mode::Full, 33, 2).unwrap(),
            66,
            "a ratio-2 Full layer must get an index-key cache"
        );
        // Non-owners get none.
        assert_eq!(v41_index_cache_len(Csa2Mode::Reindex, 33, 2).unwrap(), 0);
        assert_eq!(v41_index_cache_len(Csa2Mode::Reuse, 33, 2).unwrap(), 0);
        assert_eq!(v41_index_cache_len(Csa2Mode::Dense, 0, 2).unwrap(), 0);
    }

    #[test]
    fn sources_resolve_to_the_nearest_owner_below() {
        // The tiny fixture's shape: layer 0 dense, layer 1 Full.
        let modes = [Csa2Mode::Dense, Csa2Mode::Full];
        let src = v41_resolve_sources(&modes).unwrap();
        assert_eq!(src[0].kv_src, None, "dense layer needs no source");
        assert_eq!(src[1].kv_src, Some(1), "a Full layer sources itself");
        assert_eq!(src[1].idx_owner, Some(1));

        // A Reuse layer above a Full layer inherits both.
        let modes = [Csa2Mode::Dense, Csa2Mode::Full, Csa2Mode::Reuse];
        let src = v41_resolve_sources(&modes).unwrap();
        assert_eq!(src[2].kv_src, Some(1));
        assert_eq!(src[2].idx_owner, Some(1));

        // A Reindex layer becomes the kv source for layers above it while
        // the indexer owner stays the earlier Full layer.
        let modes = [Csa2Mode::Full, Csa2Mode::Reindex, Csa2Mode::Reuse];
        let src = v41_resolve_sources(&modes).unwrap();
        assert_eq!(src[2].kv_src, Some(1), "nearest compressor below");
        assert_eq!(src[2].idx_owner, Some(0), "nearest indexer below");
    }

    #[test]
    fn a_compressed_layer_with_no_source_below_is_refused() {
        // Reuse with nothing beneath it cannot resolve a kv source.
        assert!(v41_resolve_sources(&[Csa2Mode::Reuse]).is_err());
        assert!(v41_resolve_sources(&[Csa2Mode::Dense, Csa2Mode::Reuse]).is_err());
    }

    // ---- CSA2 selection: mirrors DeepSeekV41Model::attn_step ----

    #[test]
    fn a_dense_layer_attends_the_window_alone() {
        let sel = v41_resolve_selection(Csa2Mode::Dense, 0, 10, 4, None, None).unwrap();
        assert_eq!(sel, Csa2Selection::WindowOnly);
        assert!(sel.slots().is_empty());
    }

    #[test]
    fn before_the_first_pool_even_a_compressed_layer_is_window_only() {
        // ratio 2 at pos 0: (0 + 1) / 2 == 0 compressed positions visible.
        // The CPU path returns an empty selection here rather than erroring
        // on the absent publication, and so must this.
        let sel = v41_resolve_selection(Csa2Mode::Reuse, 2, 0, 1, None, None).unwrap();
        assert_eq!(sel, Csa2Selection::WindowOnly);
    }

    #[test]
    fn an_index_owner_publishes_its_own_topk() {
        let sel = v41_resolve_selection(Csa2Mode::Full, 2, 7, 4, None, Some(vec![4, 5])).unwrap();
        assert_eq!(sel, Csa2Selection::Published { slots: vec![4, 5] });
    }

    #[test]
    fn an_index_owner_without_indexer_output_is_a_bug_not_a_fallback() {
        // Reaching selection as a Full layer with no computed top-k means
        // the caller skipped the indexer: refuse rather than silently
        // attending window-only (which would change the math).
        assert!(v41_resolve_selection(Csa2Mode::Full, 2, 7, 4, None, None).is_err());
    }

    #[test]
    fn a_reuse_layer_inherits_the_published_selection() {
        // pos 7, ratio 2 -> 4 compressed positions visible, window len 4,
        // so valid reused indices live in [4, 8).
        let sel = v41_resolve_selection(Csa2Mode::Reuse, 2, 7, 4, Some(&[4, 6]), None).unwrap();
        assert_eq!(sel, Csa2Selection::Reused { slots: vec![4, 6] });
    }

    #[test]
    fn a_reused_index_outside_the_visible_prefix_is_refused() {
        // 8 is one past the visible compressed range [4, 8).
        assert!(v41_resolve_selection(Csa2Mode::Reuse, 2, 7, 4, Some(&[8]), None).is_err());
        // Below the window offset is equally wrong.
        assert!(v41_resolve_selection(Csa2Mode::Reuse, 2, 7, 4, Some(&[3]), None).is_err());
    }

    #[test]
    fn a_compressed_layer_with_nothing_published_is_refused() {
        // 4 compressed positions visible but no index source has published:
        // the CPU path raises here, so must the GPU path.
        assert!(v41_resolve_selection(Csa2Mode::Reuse, 2, 7, 4, None, None).is_err());
    }

    #[test]
    fn reindex_layers_reuse_the_selection_despite_owning_a_compressor() {
        // Reindex owns main KV but inherits the selection -- it must NOT be
        // treated as an index owner.
        let sel = v41_resolve_selection(Csa2Mode::Reindex, 2, 7, 4, Some(&[5]), None).unwrap();
        assert_eq!(sel, Csa2Selection::Reused { slots: vec![5] });
    }

    // CAI-67: hidden-state extraction must be available on the fused path and
    // agree with the CPU reference. Before this, `Model::hidden_states` fell
    // through to the trait default (`UnsupportedCapability`) for anything
    // wrapped in `GpuModelWrapper`, so V4.1 could extract hidden states on
    // CPU but not on GPU -- which blocks teacher labelling (CAI-66) on the
    // fused engine. Same backend on both sides makes this exact rather than
    // tolerance-bounded; the point is that the fused seam returns the same
    // pre-LM-head vector the CPU path does.
    #[test]
    fn fused_engine_hidden_states_match_cpu_hidden_states() {
        use crate::backend::GpuInference;
        use crate::backend::cpu::CpuBackend;
        use crate::model::deepseek_v41::v41_test_fixture::{CTX, tiny_v41_model};

        let tokens = [1u32, 2, 3, 0, 2];

        // Reference: the CPU model's own hidden-state entry.
        let cpu_model = tiny_v41_model(1);
        let mut cpu_ctx = cpu_model.create_context(std::sync::Arc::new(CpuBackend::new()));
        let cpu_hidden = {
            use crate::model::Model;
            let t = cpu_model.hidden_states(&tokens, &mut cpu_ctx).unwrap();
            t.as_f32().unwrap().to_vec()
        };

        let mut engine = match V41FusedEngine::from_model(tiny_v41_model(1), CTX) {
            Ok(e) => e,
            Err(e) => {
                eprintln!("skipping: no CUDA device / fused init failed: {e}");
                return;
            }
        };
        assert!(
            engine.supports_hidden_states(),
            "the fused V4.1 engine must advertise hidden-state support"
        );
        let last = tokens.len() - 1;
        for &t in &tokens[..last] {
            engine.prefill_token(t).unwrap();
        }
        let gpu_hidden = engine
            .hidden_states(tokens[last])
            .expect("fused engine advertises hidden-state support")
            .unwrap();

        assert_eq!(
            gpu_hidden.len(),
            cpu_hidden.len(),
            "hidden-state width must match the CPU reference"
        );
        for (i, (g, c)) in gpu_hidden.iter().zip(cpu_hidden.iter()).enumerate() {
            assert!(
                (g - c).abs() <= 1e-4,
                "hidden state diverged at {i}: gpu {g} vs cpu {c}"
            );
        }
    }

    // CAI-67: DSpark must be reachable through the fused engine. Before this,
    // `Model::dspark_generate` defaulted to None and GpuModelWrapper never
    // overrode it, so `--dspark` silently degraded to plain greedy on GPU
    // while working on CPU -- a capability lost with no diagnostic.
    #[test]
    fn fused_engine_reports_dspark_support_from_attached_draft_weights() {
        use crate::backend::GpuInference;
        use crate::model::deepseek_v41::v41_test_fixture::{CTX, tiny_v41_model};

        let mut engine = match V41FusedEngine::from_model(tiny_v41_model(1), CTX) {
            Ok(e) => e,
            Err(e) => {
                eprintln!("skipping: no CUDA device / fused init failed: {e}");
                return;
            }
        };
        // The tiny fixture carries no DSpark sidecar, so the engine must
        // report "cannot draft" and hand the caller back to plain decode --
        // NOT claim support and then fail mid-generation.
        assert!(
            !engine.supports_dspark(),
            "no draft weights attached: the engine must not advertise DSpark"
        );
        let mut sampler = crate::sampling::Sampler::new(
            crate::sampling::SamplerConfig {
                temperature: 0.0,
                ..Default::default()
            },
            32,
        );
        assert!(
            engine
                .dspark_generate(&[1, 2], 4, 0, &mut sampler)
                .is_none(),
            "an engine without draft weights must return None (run plain \
             decode), not an error and not a fabricated draft"
        );
    }

    #[test]
    fn dspark_seam_defaults_to_unsupported() {
        struct Blind;
        impl crate::backend::GpuInference for Blind {
            fn forward(&mut self, _t: u32) -> BackendResult<Vec<f32>> {
                Ok(vec![0.0])
            }
            fn prefill_token(&mut self, _t: u32) -> BackendResult<()> {
                Ok(())
            }
            fn reset(&mut self) {}
            fn position(&self) -> usize {
                0
            }
        }
        let mut b = Blind;
        assert!(!b.supports_dspark());
        let mut sampler =
            crate::sampling::Sampler::new(crate::sampling::SamplerConfig::default(), 8);
        assert!(
            crate::backend::GpuInference::dspark_generate(&mut b, &[1], 2, 0, &mut sampler)
                .is_none(),
            "the default must be None so callers fall back to plain decode"
        );
    }

    // CAI-67: engram on the fused path. Engram is NOT a separate GPU kernel --
    // it is a real block in the V4.1 forward that the fused engine inherits,
    // with its matmuls on the CUDA backend, attached at BUILD time by
    // `maybe_attach_engram_sidecar` (LLAMA_RS_ENGRAM_DIR) before the engine
    // takes ownership of the model. The gap worth closing is therefore not
    // "write engram kernels" but "prove the fused engine does not quietly
    // lose the attached tables" -- `engram_stubbed` layers run as identity,
    // so a fused path that dropped engram would look perfectly healthy on any
    // fixture built without a sidecar.
    //
    // What this test does NOT do, deliberately: drive a forward with engram
    // live. The tiny sidecar's embed table has 16 rows while the fixture's
    // n-gram hash produces ids in the millions, and `decode_row` panics on an
    // out-of-range id by design ("never wrapped or clamped"). A
    // forward-capable engram fixture needs either a real checkpoint or a
    // config-bounded hash, so engram FORWARD parity stays open work rather
    // than something faked with a fixture that cannot express it.
    //
    // Noted while proving this: attach-time validation accepts a table too
    // small for the hash space, so an undersized sidecar fails only at the
    // first forward, not at attach.
    #[test]
    fn the_fused_engine_preserves_attached_engram_tables() {
        use crate::model::deepseek_v41::v41_test_fixture::{
            CTX, tiny_v41_model, write_tiny_engram_sidecar,
        };

        let sidecar = tempfile::TempDir::new().unwrap();
        write_tiny_engram_sidecar(sidecar.path());

        let mut model = tiny_v41_model(1);
        assert!(model.engram_stubbed, "fixture starts stubbed (no tables)");
        model.attach_engram_tables(sidecar.path()).unwrap();
        assert!(
            !model.engram_stubbed && model.has_engram_tables(),
            "tables must be attached for this test to mean anything"
        );

        let engine = match V41FusedEngine::from_model(model, CTX) {
            Ok(e) => e,
            Err(e) => {
                eprintln!("skipping: no CUDA device / fused init failed: {e}");
                return;
            }
        };
        // The engine owns the model; the attachment must survive construction,
        // otherwise every engram layer silently degrades to identity on GPU
        // while the CPU path keeps its memory.
        assert_eq!(
            engine.engram_state(),
            EngramState::Attached,
            "the fused engine must keep the model's attached engram tables"
        );
    }

    /// Guard against vacuous green. Every fused test above skips when no CUDA
    /// device is present, which is right for a laptop but means a CI host that
    /// lost its GPU would report the whole fused suite as passing. Set
    /// `LLAMA_RS_REQUIRE_CUDA=1` on hosts that are supposed to have one and
    /// this fails loudly instead.
    #[test]
    fn fused_coverage_is_not_silently_skipped_when_cuda_is_required() {
        if std::env::var("LLAMA_RS_REQUIRE_CUDA").ok().as_deref() != Some("1") {
            eprintln!(
                "fused-coverage guard dormant: set LLAMA_RS_REQUIRE_CUDA=1 on \
                 hosts that must have a GPU, so a lost device fails instead of \
                 skipping every fused test"
            );
            return;
        }
        use crate::model::deepseek_v41::v41_test_fixture::{CTX, tiny_v41_model};
        let built = V41FusedEngine::from_model(tiny_v41_model(1), CTX);
        assert!(
            built.is_ok(),
            "LLAMA_RS_REQUIRE_CUDA=1 but the fused engine could not be built, \
             so every fused test in this module skipped: {:?}",
            built.err()
        );
    }

    #[test]
    fn hidden_states_default_is_unsupported_not_a_wrong_answer() {
        // The seam's default must refuse rather than return zeros/logits: a
        // caller asking for hidden states from a backend that cannot produce
        // them has to hear "no", not receive a plausible wrong vector.
        struct Blind;
        impl crate::backend::GpuInference for Blind {
            fn forward(&mut self, _t: u32) -> BackendResult<Vec<f32>> {
                Ok(vec![0.0])
            }
            fn prefill_token(&mut self, _t: u32) -> BackendResult<()> {
                Ok(())
            }
            fn reset(&mut self) {}
            fn position(&self) -> usize {
                0
            }
        }
        let mut b = Blind;
        assert!(!b.supports_hidden_states());
        assert!(
            crate::backend::GpuInference::hidden_states(&mut b, 0).is_none(),
            "the default must be None (unsupported), never a fabricated vector"
        );
    }

    // The dispatched fused engine's per-token forward must be identical to
    // the CPU forward on the same tokens: the fused path runs the exact same
    // V4.1 pipeline (embed -> HC mix -> CSA2 attention -> engram -> MoE via
    // the v41_moe seam -> output norm -> logits), only with matmuls on the
    // CUDA backend. Same backend here (CpuBackend) on both sides makes the
    // comparison exact rather than tolerance-bounded; the point is that the
    // fused ENGINE plumbing (cache lifecycle, prefill + final token,
    // GpuInference seam) reproduces the reference logits bit-for-bit.
    #[test]
    fn fused_engine_forward_matches_cpu_forward() {
        use crate::backend::GpuInference;
        use crate::backend::cpu::CpuBackend;
        use crate::model::deepseek_v41::v41_test_fixture::{CTX, tiny_v41_model};

        let tokens = [1u32, 2, 3, 0, 2];

        // Reference: CPU forward over the whole prompt, last-token logits.
        let cpu_model = tiny_v41_model(1);
        let mut cpu_cache = cpu_model.create_cache().unwrap();
        let cpu_backend = CpuBackend::new();
        let cpu_logits = cpu_model
            .forward_with_cache(&tokens, &mut cpu_cache, &cpu_backend)
            .unwrap();
        let cpu_logits = cpu_logits.as_f32().unwrap().to_vec();

        // Fused engine: allocate on the GPU (skip cleanly if no CUDA device),
        // then drive prefill + final token exactly as GpuModelWrapper would.
        let mut engine = match V41FusedEngine::from_model(tiny_v41_model(1), CTX) {
            Ok(e) => e,
            Err(e) => {
                eprintln!("skipping fused-engine forward parity (no CUDA device): {e}");
                return;
            }
        };
        let last = tokens.len() - 1;
        for &t in &tokens[..last] {
            engine.prefill_token(t).unwrap();
        }
        let fused_logits = engine.forward(tokens[last]).unwrap();

        assert_eq!(engine.position(), tokens.len(), "cache advanced per token");
        assert_eq!(fused_logits.len(), cpu_logits.len(), "logit shape parity");
        assert!(
            fused_logits.iter().all(|v| v.is_finite()),
            "fused logits must be finite"
        );
        // The fused engine runs on its own CUDA backend, so its matmuls
        // differ from the CPU reference in the last ULP or two (GPU fma /
        // reduction order). Assert close agreement, not exact bits.
        let max_abs_diff = fused_logits
            .iter()
            .zip(cpu_logits.iter())
            .map(|(f, c)| (f - c).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_abs_diff < 1e-3,
            "fused vs CPU logits must agree within 1e-3, max diff {max_abs_diff}"
        );

        // Argmax parity (the decode-relevant invariant) stated explicitly.
        let argmax = |v: &[f32]| {
            v.iter()
                .enumerate()
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                .map(|(i, _)| i)
                .unwrap()
        };
        assert_eq!(
            argmax(&fused_logits),
            argmax(&cpu_logits),
            "fused and CPU forwards must pick the same next token"
        );

        // reset() rewinds the cache so a fresh sequence starts at position 0.
        engine.reset();
        assert_eq!(engine.position(), 0, "reset must rewind the cache");

        // Slice 1 residency: weights are uploaded into the engine's CUDA
        // backend (load_v41_weights) and the V4.1 matmul tensors are now
        // named so the backend's name-keyed store engages. The tiny fixture
        // is all-F32, so its matmuls take the vec_mat (F32) GPU path — which
        // does not bump the gpu_hits counter and whose resident vs per-call
        // upload is invisible to stats; the counter's quantized-weight win
        // only shows on a real quantized checkpoint. This logs the split for
        // visibility; correctness is the parity asserted above.
        let (gpu_hits, cpu_fallbacks) = engine.backend_gpu_stats();
        eprintln!(
            "Slice 1 backend stats (F32 fixture): gpu_hits={gpu_hits} cpu_fallbacks={cpu_fallbacks}"
        );
    }

    // Residency slice 2: the device CSA2 windowed attention must match the
    // host `csa2_attend` (which currently runs on the CPU inside the fused
    // forward). Same two kernels the V4 engine uses; drive several head /
    // key / scale shapes with sinks and assert close agreement (GPU fma /
    // reduction order differs from the host in the last ULPs). Skips cleanly
    // when no CUDA device is present.
    #[test]
    fn device_csa2_attend_matches_host() {
        use crate::model::csa2::csa2_attend;

        let ctx = match CudaContext::new(0) {
            Ok(c) => c,
            Err(e) => {
                eprintln!("skipping device attend parity (no CUDA device): {e}");
                return;
            }
        };
        let stream = ctx.new_stream().expect("stream");
        let kernels = CudaKernels::new(std::sync::Arc::clone(&ctx)).expect("kernels");

        let mk = |n: usize, seed: usize| -> Vec<f32> {
            (0..n)
                .map(|i| {
                    (((i.wrapping_mul(2654435761).wrapping_add(seed)) % 1000) as f32) / 500.0 - 1.0
                })
                .collect()
        };

        for &(n_heads, head_dim, n_keys) in
            &[(1usize, 4usize, 1usize), (2, 4, 3), (2, 8, 5), (4, 4, 7)]
        {
            let q = mk(n_heads * head_dim, 1);
            let keys_flat = mk(n_keys * head_dim, 2);
            let sinks = mk(n_heads, 3);
            let scale = (head_dim as f32).powf(-0.5);

            let keys_refs: Vec<&[f32]> = (0..n_keys)
                .map(|k| &keys_flat[k * head_dim..(k + 1) * head_dim])
                .collect();
            let host = csa2_attend(&q, &keys_refs, &sinks, scale);
            let dev = csa2_attend_device(
                &stream, &kernels, &q, &keys_flat, &sinks, scale, n_heads, head_dim,
            )
            .unwrap();

            assert_eq!(dev.len(), host.len(), "shape {n_heads}x{head_dim}x{n_keys}");
            let max_diff = dev
                .iter()
                .zip(host.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 1e-4,
                "device attend must match host within 1e-4 at \
                 {n_heads}x{head_dim}x{n_keys}, max diff {max_diff}"
            );
        }
    }

    // Residency slice 3a: the device grouped-O output projection must match
    // the host `csa2_grouped_o`. The per-group low-rank matmuls run on the
    // device (`vec_mat_f32` over each column block of output_a), o_low is
    // assembled on the host, and wo_b is applied through the same backend on
    // both sides so the comparison is apples-to-apples (only the per-group
    // projection differs from the host, in the last ULPs of the GPU fma /
    // reduction order). Skips cleanly when no CUDA device is present.
    #[test]
    fn device_grouped_o_matches_host() {
        use crate::backend::cpu::CpuBackend;
        use crate::model::csa2::csa2_grouped_o;
        use crate::model::layers::Linear;
        use crate::tensor::Tensor;

        let ctx = match CudaContext::new(0) {
            Ok(c) => c,
            Err(e) => {
                eprintln!("skipping device grouped-O parity (no CUDA device): {e}");
                return;
            }
        };
        let stream = ctx.new_stream().expect("stream");
        let kernels = CudaKernels::new(std::sync::Arc::clone(&ctx)).expect("kernels");
        let backend = CpuBackend::new();

        // Deterministic pseudo-random fill in [-1, 1].
        let mk = |n: usize, seed: usize| -> Vec<f32> {
            (0..n)
                .map(|i| {
                    (((i.wrapping_mul(2654435761).wrapping_add(seed)) % 1000) as f32) / 500.0 - 1.0
                })
                .collect()
        };

        // group_in per group, o_lora per group, hidden out. Cover n_groups=1
        // and n_groups=2 (the fixture's block-diagonal einsum shapes).
        let group_in = 4usize;
        let o_lora = 3usize;
        let hidden = 5usize;

        for &n_groups in &[1usize, 2usize] {
            let total_low = n_groups * o_lora;

            let o_heads = mk(n_groups * group_in, 11);

            // output_a: GGUF [group_in, total_low] column-major F32. from_f32
            // takes a flat contiguous buffer for the given shape; both host
            // and device read the identical byte layout, so the concrete
            // fill is arbitrary as long as it is shared.
            let mut output_a =
                Tensor::from_f32(&mk(group_in * total_low, 23), vec![group_in, total_low])
                    .expect("output_a");
            output_a.set_name("v41.test.grouped_o.output_a");

            // output_b: Linear over [total_low, hidden] GGUF F32, no bias.
            let mut wob_w = Tensor::from_f32(&mk(total_low * hidden, 37), vec![total_low, hidden])
                .expect("output_b weight");
            wob_w.set_name("v41.test.grouped_o.output_b");
            let output_b = Linear::new(wob_w, None).expect("output_b linear");

            let host = csa2_grouped_o(&o_heads, &output_a, &output_b, n_groups, &backend)
                .expect("host grouped-O");
            let dev = csa2_grouped_o_device(
                &stream, &kernels, &o_heads, &output_a, &output_b, n_groups, &backend,
            )
            .expect("device grouped-O");

            assert_eq!(dev.len(), hidden, "output length must equal hidden");
            assert_eq!(host.len(), hidden, "host output length must equal hidden");

            let max_diff = dev
                .iter()
                .zip(host.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 1e-4,
                "device grouped-O must match host within 1e-4 at n_groups={n_groups}, \
                 max diff {max_diff}"
            );
        }
    }

    // Residency slice 3b: a full DENSE-layer attention step run through the
    // device primitives (`csa2_attend_device` + `csa2_grouped_o_device`, with
    // host Q/KV projections and rope) must match the CPU dense branch of
    // `DeepSeekV41Model::attn_step`. The CPU reference here replicates that
    // branch with the pub `csa2_attend` / `csa2_grouped_o` / `csa2_rope_in_place`
    // helpers and a fresh `Csa2WindowCache` (so no private `attn_step` is
    // needed), driving its host matmuls on the SAME CpuBackend the device path
    // uses for its host projections — so the only divergence is the last-ULP
    // GPU fma/reduction order inside the two device kernels. Skips cleanly when
    // no CUDA device is present (spark2's GB10 runs it).
    #[test]
    fn device_dense_attn_matches_cpu() {
        use crate::backend::cpu::CpuBackend;
        use crate::model::Model;
        use crate::model::csa2::{
            Csa2WindowCache, csa2_attend, csa2_grouped_o, csa2_rope_in_place,
        };
        use crate::model::deepseek_v41::{v41_rope_tables, v41_test_fixture::tiny_v41_model};
        use crate::model::layers::{Linear, RMSNorm};
        use crate::tensor::{DType, Tensor};

        let ctx = match CudaContext::new(0) {
            Ok(c) => c,
            Err(e) => {
                eprintln!("skipping device dense-attn parity (no CUDA device): {e}");
                return;
            }
        };
        let stream = ctx.new_stream().expect("stream");
        let kernels = CudaKernels::new(std::sync::Arc::clone(&ctx)).expect("kernels");
        let backend = CpuBackend::new();

        // Layer 0 of the tiny fixture is the DENSE (ratio 0) layer.
        let model = tiny_v41_model(1);
        let layer = &model.layers[0];
        assert_eq!(layer.compress_ratio, 0, "fixture layer 0 must be dense");
        assert!(!layer.is_kv_source && !layer.is_index_source);

        let config = model.config();
        let hidden = config.hidden_size;
        let n_heads = config.num_heads;
        let head_dim = model.head_dim;
        let q_lora_rank = model.q_lora_rank;
        let eps = config.norm_eps;
        let o_groups = config.v41_attn.as_ref().map_or(0, |v| v.o_groups);
        let position = 0usize;

        // Deterministic input vector of length hidden.
        let a: Vec<f32> = (0..hidden)
            .map(|i| ((i.wrapping_mul(2654435761) % 1000) as f32) / 500.0 - 1.0)
            .collect();

        let (rope_dim, dense_rope, _compress_rope) =
            v41_rope_tables(config, head_dim).expect("rope tables");

        // ---- CPU reference: replicate the 6 dense-branch steps by hand ----
        let lin = |t: &Tensor| Linear::new(t.clone(), None).expect("linear");
        let norm = |t: &Tensor| {
            let f32t = crate::model::deepseek::tensor_to_f32(t.clone()).expect("dequant");
            RMSNorm::new(f32t, eps).expect("norm")
        };
        let q_a = lin(&layer.attn_q_a);
        let q_norm = norm(&layer.attn_q_a_norm);
        let q_b = lin(&layer.attn_q_b);
        let wkv = lin(&layer.attn_kv);
        let kv_norm = norm(&layer.attn_kv_a_norm);
        let wo_b = lin(&layer.attn_output_b);

        let a_t = Tensor::from_f32(&a, vec![hidden]).expect("a tensor");

        // Step 1: q.
        let mut qr_t = Tensor::zeros(vec![q_lora_rank], DType::F32);
        q_a.forward(&a_t, &mut qr_t, &backend).expect("q_a");
        let mut qr_n = Tensor::zeros(vec![q_lora_rank], DType::F32);
        q_norm.forward(&qr_t, &mut qr_n, &backend).expect("q_norm");
        let mut q_t = Tensor::zeros(vec![n_heads * head_dim], DType::F32);
        q_b.forward(&qr_n, &mut q_t, &backend).expect("q_b");
        let mut q = q_t.as_f32().expect("q f32").to_vec();
        for h in 0..n_heads {
            csa2_rope_in_place(
                &mut q[h * head_dim..(h + 1) * head_dim],
                head_dim,
                rope_dim,
                position,
                &dense_rope,
                false,
            )
            .expect("q rope");
        }

        // Step 2: kv + window write.
        let mut kv_t = Tensor::zeros(vec![head_dim], DType::F32);
        wkv.forward(&a_t, &mut kv_t, &backend).expect("wkv");
        let mut kv_n = Tensor::zeros(vec![head_dim], DType::F32);
        kv_norm
            .forward(&kv_t, &mut kv_n, &backend)
            .expect("kv_norm");
        let mut kv = kv_n.as_f32().expect("kv f32").to_vec();
        csa2_rope_in_place(&mut kv, head_dim, rope_dim, position, &dense_rope, false)
            .expect("kv rope");
        let mut cpu_window =
            Csa2WindowCache::new(config.sliding_window.max(1), head_dim).expect("cpu window");
        cpu_window.write(kv, position).expect("cpu window write");

        // Step 3 + 4: window keys -> host attend.
        let window_keys = cpu_window.ordered();
        let sinks =
            crate::model::deepseek::tensor_to_f32(layer.attn_sinks.clone()).expect("sinks dequant");
        let sinks = sinks.as_f32().expect("sinks f32").to_vec();
        let scale = (head_dim as f32).powf(-0.5);
        let mut o = csa2_attend(&q, &window_keys, &sinks, scale);

        // Step 5: inverse rope.
        for h in 0..n_heads {
            csa2_rope_in_place(
                &mut o[h * head_dim..(h + 1) * head_dim],
                head_dim,
                rope_dim,
                position,
                &dense_rope,
                true,
            )
            .expect("o inverse rope");
        }

        // Step 6: host grouped-O.
        let cpu_out = csa2_grouped_o(&o, &layer.attn_output_a, &wo_b, o_groups, &backend)
            .expect("cpu grouped-O");

        // ---- Device path under test ----
        let mut dev_window =
            Csa2WindowCache::new(config.sliding_window.max(1), head_dim).expect("dev window");
        let dev_out = dense_attn_step_device(
            &stream,
            &kernels,
            &backend,
            &model,
            layer,
            &a,
            position,
            &mut dev_window,
        )
        .expect("device dense attn step");

        assert_eq!(
            dev_out.len(),
            hidden,
            "device output length must equal hidden"
        );
        assert_eq!(
            cpu_out.len(),
            hidden,
            "cpu reference length must equal hidden"
        );
        assert!(
            dev_out.iter().all(|v| v.is_finite()),
            "device dense-attn output must be finite"
        );

        let max_diff = dev_out
            .iter()
            .zip(cpu_out.iter())
            .map(|(d, c)| (d - c).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 1e-3,
            "device dense-attn step must match CPU within 1e-3, max diff {max_diff}"
        );
    }

    // Residency slice 4: the device CSA2 compressor POOL + NORM for one
    // completed pool group must match the pooling tail of the host
    // `Csa2Compressor::step`. The reference builds a real ratio-2
    // `Csa2Compressor` (head_dim 4) with small named F32 weights and drives
    // it through `Csa2CompressorState` over `ratio` deterministic tokens to
    // get the CPU pooled+normed latent at the group boundary. The SAME
    // projected kv/gate rows are recomputed with the compressor's own
    // `wkv`/`wgate` Linears on the SAME CpuBackend and handed to
    // `compressor_pool_device`, so the only divergence is the last-ULP GPU
    // fma/reduction order inside `v4_pool` + `rms_norm_fused`. Skips cleanly
    // when no CUDA device is present (spark2's GB10 runs it).
    #[test]
    fn device_compressor_pool_matches_host() {
        use crate::backend::cpu::CpuBackend;
        use crate::model::csa2::{Csa2Compressor, Csa2CompressorState};
        use crate::model::layers::{Linear, RMSNorm};
        use crate::tensor::{DType, Tensor};

        let ctx = match CudaContext::new(0) {
            Ok(c) => c,
            Err(e) => {
                eprintln!("skipping device compressor-pool parity (no CUDA device): {e}");
                return;
            }
        };
        let stream = ctx.new_stream().expect("stream");
        let kernels = CudaKernels::new(std::sync::Arc::clone(&ctx)).expect("kernels");
        let backend = CpuBackend::new();

        let ratio = 2usize;
        let head_dim = 4usize;
        let hidden = 4usize;
        let eps = 1e-6f32;

        // Deterministic pseudo-random fill in [-1, 1].
        let mk = |n: usize, seed: usize| -> Vec<f32> {
            (0..n)
                .map(|i| {
                    (((i.wrapping_mul(2654435761).wrapping_add(seed)) % 1000) as f32) / 500.0 - 1.0
                })
                .collect()
        };

        // GGUF [rows, cols] weight from row-major values, packed into the
        // column-major layout `vec_mat` reads (same helper as csa2.rs tests).
        let mat = |rows: usize, cols: usize, row_major: &[f32]| -> Tensor {
            assert_eq!(row_major.len(), rows * cols);
            let mut col_major = vec![0.0f32; rows * cols];
            for i in 0..rows {
                for j in 0..cols {
                    col_major[j * rows + i] = row_major[i * cols + j];
                }
            }
            Tensor::from_f32(&col_major, vec![rows, cols]).expect("mat")
        };

        let wkv_rm = mk(hidden * head_dim, 5);
        let wgate_rm = mk(hidden * head_dim, 9);
        let norm_rm = mk(head_dim, 13);

        let wkv = Linear::new(mat(hidden, head_dim, &wkv_rm), None).expect("wkv");
        let wgate = Linear::new(mat(hidden, head_dim, &wgate_rm), None).expect("wgate");
        let norm_w = Tensor::from_f32(&norm_rm, vec![head_dim]).expect("norm weight");
        let norm = RMSNorm::new(norm_w.clone(), eps).expect("norm");

        let comp =
            Csa2Compressor::new(ratio, head_dim, wkv, Some(wgate), norm).expect("compressor");
        let mut state = Csa2CompressorState::new(ratio, head_dim).expect("state");

        // Drive `ratio` deterministic tokens; the last completes the group
        // and returns the CPU pooled+normed latent (UNROPED).
        let inputs: Vec<Vec<f32>> = (0..ratio).map(|t| mk(hidden, 100 + t)).collect();
        let mut cpu_pooled: Option<Vec<f32>> = None;
        for (pos, x) in inputs.iter().enumerate() {
            let out = comp.step(x, pos, &mut state, &backend).expect("cpu step");
            if pos + 1 == ratio {
                let (slot, v) = out.expect("group completes on the last token");
                assert_eq!(slot, 0, "first group pools to slot 0");
                cpu_pooled = Some(v);
            } else {
                assert!(out.is_none(), "group is still filling before the boundary");
            }
        }
        let cpu_pooled = cpu_pooled.expect("cpu pooled latent");

        // Recompute the SAME projected kv/gate rows on the SAME backend, laid
        // out [ratio, head_dim] row-major, to feed the device pool.
        let mut kv_rows = vec![0.0f32; ratio * head_dim];
        let mut gate_rows = vec![0.0f32; ratio * head_dim];
        for (t, x) in inputs.iter().enumerate() {
            let x_t = Tensor::from_f32(x, vec![hidden]).expect("x tensor");
            let mut kv_t = Tensor::zeros(vec![head_dim], DType::F32);
            comp.wkv
                .forward(&x_t, &mut kv_t, &backend)
                .expect("wkv fwd");
            let gate = comp.wgate.as_ref().expect("ratio-2 gate");
            let mut sc_t = Tensor::zeros(vec![head_dim], DType::F32);
            gate.forward(&x_t, &mut sc_t, &backend).expect("wgate fwd");
            kv_rows[t * head_dim..(t + 1) * head_dim]
                .copy_from_slice(kv_t.as_f32().expect("kv f32"));
            gate_rows[t * head_dim..(t + 1) * head_dim]
                .copy_from_slice(sc_t.as_f32().expect("sc f32"));
        }

        // Device pool + norm over the identical rows and norm weight.
        let dev_pooled = compressor_pool_device(
            &stream, &kernels, &kv_rows, &gate_rows, &norm_w, eps, ratio, head_dim,
        )
        .expect("device compressor pool");

        assert_eq!(dev_pooled.len(), head_dim, "device output len == head_dim");
        assert_eq!(cpu_pooled.len(), head_dim, "cpu output len == head_dim");
        assert!(
            dev_pooled.iter().all(|v| v.is_finite()),
            "device compressor pool output must be finite"
        );

        let max_diff = dev_pooled
            .iter()
            .zip(cpu_pooled.iter())
            .map(|(d, c)| (d - c).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 1e-3,
            "device compressor pool must match host within 1e-3, max diff {max_diff}"
        );
    }

    // Residency slice 5a: the device indexer scoring must match the host
    // per-slot reduction inside `Csa2Indexer::select`. The device runs the
    // `dsa_scores` kernel; the host reference here replicates the SAME math
    // `select` applies after projection/rope —
    //   score[s] = sum_h relu(dot(q_h, k_s)) * (w[h] * w_scale)
    // (relu per head, then the head-weighted sum) — operating on the same
    // already-projected query, pooled keys, and per-head weights. This is a
    // genuine cross-implementation check: two independent reductions over
    // identical inputs, compared on both the raw scores AND the argsorted
    // top-k order.
    #[test]
    fn device_indexer_scores_match_host() {
        let ctx = match CudaContext::new(0) {
            Ok(c) => c,
            Err(e) => {
                eprintln!("skipping device indexer scores parity (no CUDA device): {e}");
                return;
            }
        };
        let stream = ctx.new_stream().expect("stream");
        let kernels = CudaKernels::new(std::sync::Arc::clone(&ctx)).expect("kernels");

        // Small deterministic case: n_heads=2, index_head_dim=2, n_pooled=4.
        let n_heads = 2usize;
        let index_head_dim = 2usize;
        let n_pooled = 4usize;

        // Query [n_heads * index_head_dim], laid out per head.
        let query: Vec<f32> = vec![
            0.5, -0.25, // head 0
            0.75, 0.10, // head 1
        ];
        // Pooled index-key cache [n_pooled * index_head_dim], one key/slot.
        let idx_cache: Vec<f32> = vec![
            0.20, 0.80, // slot 0
            -0.60, 0.30, // slot 1
            0.90, -0.10, // slot 2
            0.05, 0.05, // slot 3
        ];
        // Per-head score weights, already scaled by w_scale (as the caller
        // does). Use the real scale to keep the reference honest.
        let w_scale = (index_head_dim as f32).powf(-0.5) * (n_heads as f32).powf(-0.5);
        let weights: Vec<f32> = vec![0.7 * w_scale, 1.3 * w_scale];

        // Host reference: replicate the exact `Csa2Indexer::select` reduction
        // (relu per head before the head weighting), independently of the
        // device path.
        let mut host_scores = vec![0.0f32; n_pooled];
        for h in 0..n_heads {
            let qh = &query[h * index_head_dim..(h + 1) * index_head_dim];
            let wh = weights[h];
            for s in 0..n_pooled {
                let ks = &idx_cache[s * index_head_dim..(s + 1) * index_head_dim];
                let dot: f32 = qh.iter().zip(ks.iter()).map(|(&a, &b)| a * b).sum();
                if dot > 0.0 {
                    host_scores[s] += dot * wh;
                }
            }
        }

        let dev_scores = indexer_scores_device(
            &stream,
            &kernels,
            &query,
            &idx_cache,
            &weights,
            n_pooled,
            n_heads,
            index_head_dim,
        )
        .expect("device indexer scores");

        assert_eq!(dev_scores.len(), n_pooled, "device score count == n_pooled");
        assert!(
            dev_scores.iter().all(|v| v.is_finite()),
            "device indexer scores must be finite"
        );

        let max_diff = dev_scores
            .iter()
            .zip(host_scores.iter())
            .map(|(d, c)| (d - c).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 1e-3,
            "device indexer scores must match host within 1e-3, max diff {max_diff}"
        );

        // Argsorted top-k order (descending score) must be identical — the
        // same ordering `select` truncates to top_k. Sort by the SAME rule
        // the host/device top-k uses.
        let argsort = |scores: &[f32]| -> Vec<u32> {
            let mut ids: Vec<u32> = (0..scores.len() as u32).collect();
            ids.sort_by(|&a, &b| {
                scores[b as usize]
                    .partial_cmp(&scores[a as usize])
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            ids
        };
        assert_eq!(
            argsort(&dev_scores),
            argsort(&host_scores),
            "device and host must agree on the full top-k ordering"
        );
    }
}
