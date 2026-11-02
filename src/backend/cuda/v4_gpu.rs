//! Fused DeepSeek-V4 GPU inference (single sequence).
//!
//! Weights, KV/compressed caches, compressor states and scratch live on
//! the device; one token flows layer by layer. Matmuls, norms, rope,
//! pooling, attention and SwiGLU run as kernels; tiny control transfers
//! (routing logits are a host matmul, top-k picks, hash lookups, the
//! 4x4 Sinkhorn, HC sigmoids) run on the host over small downloaded
//! buffers. None of those exceeds tens of KB per token.
//!
//! Kernel map (each mirrors a CPU function exactly; residue the reference
//! keeps on the host stays on the host here too):
//! - matmuls: `vec_mat_q8_0`, `vec_mat_qmxfp4`, `vec_mat_f32`
//! - norms: `rms_norm_fused`, `qk_norm_per_head` with an uploaded ones
//!   vector for V4's parameter-free query norm (the Gemma-4 value-norm
//!   trick in `gpu_only.rs`)
//! - rope: `v4_rope` (trailing interleaved pairs + inverse, inv_freq table)
//! - compressor: `v4_pool` (per-column gated softmax), `v4_write_row`,
//!   `v4_gather_rows` (halves + key gathering)
//! - indexer: `dsa_scores` (exact V4 relu-weighted head sum), host top-k
//! - attention: `v4_scores` + `v4_attn_weighted` (sink in denominator only)
//! - MoE: `v4_swiglu_clamp_mul` (or `silu_f32`+`mul_f32` unclamped),
//!   `scaled_add_f32` accumulation
//! - HC: host `MhcBlock` math on downloaded streams (64KB per sub-block
//!   is negligible next to seconds/token); the final head reuses the
//!   tested host `MhcHead::forward`
//!
//! Borrowing discipline: op helpers are associated functions taking
//! explicit buffer refs (no `&self`), so device buffers and host tables
//! mix freely at call sites. Per-layer work goes through `LayerView`,
//! which bundles one shared layer borrow with the mutable scratch.
//!
//! Single-sequence only: no batch rows, no pipeline-shard caches, no MTP.
//! Streamed expert banks fetch per token (synchronous upload, no ring);
//! resident banks pre-upload like the V2/V3 path.

use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaSlice, CudaStream, CudaView, CudaViewMut, LaunchConfig};

use crate::backend::{BackendError, BackendResult, GpuInference};
use crate::model::Model;
use crate::model::mhc::{MhcBlock, MhcHead};
use crate::tensor::{DType, Tensor, TensorStorage};

use super::dequant_weights::{
    GpuWeightStore, transpose_quantized_bytes, upload_deepseek_v4_weights,
};
use super::kernels::CudaKernels;
use super::launch_config_1d;
use crate::model::moe::MoeExpert;
use crate::model::streaming::{DeviceUploader, VramExpertCache};

/// One grouped-O column block, uploaded separately: the transposed store
/// layout interleaves groups, but the kernel needs each group's
/// `[group_in, o_lora_rank]` columns contiguous (the same byte ranges the
/// CPU path slices out of GGUF order).
struct GroupWeight {
    data: CudaSlice<u8>,
    k: usize,
    n: usize,
    dtype: DType,
}

/// Per-layer device state: window ring, compressed region, both
/// compressor states, indexer cache, plus static tables.
struct V4LayerGpu {
    ratio: usize,
    heads: usize,
    head_dim: usize,
    window: usize,
    groups: Vec<GroupWeight>,
    o_lora_rank: usize,
    // Not used after the grouped-O refactor (groups carry `k` already), but
    // keep the field for potential future head-group math.
    #[allow(dead_code)]
    heads_per_group: usize,
    /// Full output_a bytes, host-side, iff F32 (tiny synthetic models;
    /// Q8 reads the uploaded slices). Grouped in heads-major order.
    /// `[ratio, wide]` row-major ape, transposed once at init.
    ape_t: Option<CudaSlice<f32>>,
    /// Indexer ape, same treatment (`[4, 2 * index_head_dim]`).
    idx_ape_t: Option<CudaSlice<f32>>,
    wide: usize,
    /// Main q/kv/output rope table (dense schedule).
    rope: CudaSlice<f32>,
    /// Compress-path rope table (compress theta + YaRN), absent on dense
    /// layers. Used by the compressor pooling and indexer query.
    compress_rope: Option<CudaSlice<f32>>,
    rope_dim: usize,
    /// Per-head sinks.
    sinks: CudaSlice<f32>,
    /// Window ring `[window, head_dim]` + tokens written.
    ring: CudaSlice<f32>,
    len: usize,
    /// Compressed region `[slots, head_dim]` + pools written.
    comp: CudaSlice<f32>,
    comp_slots: usize,
    comp_len: usize,
    /// Main compressor state (overlap `[2*ratio, wide]`, plain
    /// `[ratio, wide]`), absent on dense layers.
    kv_state: Option<CudaSlice<f32>>,
    sc_state: Option<CudaSlice<f32>>,
    /// Indexer cache `[slots, index_head_dim]` + own compressor state.
    idx_cache: Option<CudaSlice<f32>>,
    idx_kv: Option<CudaSlice<f32>>,
    idx_sc: Option<CudaSlice<f32>>,
    index_head_dim: usize,
    index_n_heads: usize,
    index_top_k: usize,
    q_lora_rank: usize,
    /// Host HC mixers (exact tested `MhcBlock` math runs on downloaded
    /// streams: 64KB per sub-block is negligible next to seconds/token).
    hc_attn: MhcBlock,
    hc_ffn: MhcBlock,
    /// Host MoE routing tables (router matmul + top-k are KB-scale).
    router: Vec<f32>,
    routing_bias: Option<Vec<f32>>,
    tid2eid: Option<Vec<i32>>,
    swiglu_routed: f32,
    swiglu_shared: f32,
}

/// Device scratch, reused across layers (sequential execution) and
/// tokens. Sized once for the worst case at init.
struct Scratch {
    streams: CudaSlice<f32>,
    h: CudaSlice<f32>,
    qlow: CudaSlice<f32>,
    qr: CudaSlice<f32>,
    q: CudaSlice<f32>,
    kv: CudaSlice<f32>,
    keys: CudaSlice<f32>,
    scores: CudaSlice<f32>,
    o: CudaSlice<f32>,
    olow: CudaSlice<f32>,
    krow: CudaSlice<f32>,
    srow: CudaSlice<f32>,
    pool_k: CudaSlice<f32>,
    pool_s: CudaSlice<f32>,
    pooled: CudaSlice<f32>,
    idx_q: CudaSlice<f32>,
    idx_scores: CudaSlice<f32>,
    inter: CudaSlice<f32>,
    eout: CudaSlice<f32>,
    act: CudaSlice<f32>,
    sw: CudaSlice<f32>,
    accum: CudaSlice<f32>,
    tmp: CudaSlice<f32>,
    fnorm: CudaSlice<f32>,
    zero: CudaSlice<f32>,
    logits: CudaSlice<f32>,
}

/// One streamed routed expert's projections resident on the device, in the
/// kernels' quantized layout: `(data, shape, dtype)` per projection.
///
/// Held through an `Arc` (the VRAM cache's handle type): an expert evicted
/// from [`VramExpertCache`] while the current token still has it queued for
/// compute keeps its device memory until that last reference drops. The
/// cache stops counting it at eviction, so until the token's queued experts
/// drain, live expert VRAM can exceed the budget by up to the experts one
/// layer step has queued — small next to the default budget's 1 GiB of
/// headroom.
struct V4DeviceExpert {
    gate: (CudaSlice<u8>, Vec<usize>, DType),
    up: (CudaSlice<u8>, Vec<usize>, DType),
    down: (CudaSlice<u8>, Vec<usize>, DType),
    swiglu_limit: f32,
}

type V4ExpertHandle = Arc<V4DeviceExpert>;

/// Host-side bookkeeping for the streamed routed experts, reused across
/// layers and tokens so the per-token expert dispatch allocates nothing
/// once warm. Every buffer is cleared before use; `moe_forward` takes it
/// out of the view with `std::mem::take` for the dispatch (the expert
/// computation borrows the view mutably) and puts it back afterwards.
#[derive(Default)]
struct RoutedScratch {
    /// Per selection position: the expert's device handle once available.
    pending: Vec<Option<V4ExpertHandle>>,
    /// Selection positions not resident in VRAM (fetched from the store).
    missing: Vec<usize>,
    /// Expert ids served straight from VRAM (their heat is recorded).
    vram_hits: Vec<usize>,
    /// Expert ids of `missing`, in the same order, for the store fetch.
    ids: Vec<usize>,
}

/// Uploads a streamed expert's three projections for the V4 VRAM cache.
struct V4ExpertUploader<'a> {
    stream: &'a Arc<CudaStream>,
}

impl DeviceUploader for V4ExpertUploader<'_> {
    type Handle = V4ExpertHandle;

    fn upload(&mut self, _key: (usize, usize), ex: &MoeExpert) -> Result<V4ExpertHandle, String> {
        let up = |t: &Tensor, what: &str| {
            LayerView::upload_temp_proj(self.stream, t, what).map_err(|e| e.to_string())
        };
        Ok(Arc::new(V4DeviceExpert {
            gate: up(&ex.gate_proj, "gate")?,
            up: up(&ex.up_proj, "up")?,
            down: up(&ex.down_proj, "down")?,
            swiglu_limit: ex.swiglu_limit,
        }))
    }

    /// Streamed V4 experts are MXFP4 by construction; anything else is a
    /// deterministic refusal, not VRAM pressure (see `DeviceUploader::validate`).
    fn validate(&self, ex: &MoeExpert) -> Result<(), String> {
        for (what, t) in [
            ("gate", &ex.gate_proj),
            ("up", &ex.up_proj),
            ("down", &ex.down_proj),
        ] {
            if t.dtype() != DType::MXFP4 {
                return Err(format!(
                    "V4 streamed expert proj {what} has unexpected dtype {:?} (expected MXFP4)",
                    t.dtype()
                ));
            }
        }
        Ok(())
    }

    /// Device memory is released when the last `Arc` drops (the cache's own
    /// reference is dropped right after this call).
    fn free(&mut self, _handle: &V4ExpertHandle) {}
}

/// Cap on the VRAM budget for streamed V4 experts when
/// `--streaming-vram-budget` is not given (the DeepSeek fused path's
/// default); below it the default is `streaming::derived_expert_budget` of
/// the VRAM actually free once the engine is built (see `from_v4_model`),
/// re-derived at every sequence start and on `restore_device_caches`.
const DEFAULT_V4_VRAM_BUDGET: u64 = 12 * 1024 * 1024 * 1024;

/// Fused V4 inference engine. See the module docs for the kernel map.
pub struct V4GpuInference {
    // CudaContext owns the driver context; `stream`/`kernels` borrow it.
    #[allow(dead_code)]
    ctx: Arc<CudaContext>,
    stream: Arc<CudaStream>,
    kernels: CudaKernels,
    weights: GpuWeightStore,
    ones: CudaSlice<f32>,
    layers: Vec<V4LayerGpu>,
    config: crate::model::ModelConfig,
    hidden: usize,
    hc_mult: usize,
    vocab: usize,
    max_seq: usize,
    pos: usize,
    /// Set when `reset_buffers` failed; surfaced by the next `run_token`
    /// so the true cause (e.g. OOM) isn't masked as a context-length error.
    reset_error: Option<String>,
    /// Test seam: the next `reset_buffers` fails as if VRAM were exhausted.
    fail_next_reset_alloc: bool,
    /// [`sequence_state_bytes`]: held back from free VRAM when the default
    /// expert budget is derived.
    reset_reserve: u64,
    expert_store: Option<Arc<crate::model::streaming::ExpertStore>>,
    /// Device-resident streamed experts (used only when streaming): a
    /// routed expert already here is applied straight from VRAM, without a
    /// RAM-store fetch or an upload. Before this cache every routed expert
    /// was uploaded afresh on every token.
    vram_cache: VramExpertCache<V4ExpertHandle>,
    token_embd: Vec<f32>,
    hc_head: MhcHead,
    scratch: Scratch,
    /// Reused host bookkeeping for the streamed routed experts.
    routed_scratch: RoutedScratch,
}

fn alloc_f32(stream: &Arc<CudaStream>, n: usize, what: &str) -> BackendResult<CudaSlice<f32>> {
    stream
        .alloc_zeros::<f32>(n.max(1))
        .map_err(|e| BackendError::AllocationFailed(format!("V4 {what}: {e}")))
}

/// Main compressor state length (`coff * ratio * wide`); 0 on dense layers.
/// Shared by init and `reset_buffers` so the layout lives in one place.
fn comp_state_len(ratio: usize, wide: usize) -> BackendResult<usize> {
    if ratio == 0 {
        return Ok(0);
    }
    let coff: usize = if ratio == 4 { 2 } else { 1 };
    coff.checked_mul(ratio)
        .and_then(|v| v.checked_mul(wide))
        .ok_or_else(|| BackendError::OperationFailed("V4 comp state len overflow".into()))
}

/// Bytes of one sequence's per-layer attention state — what `reset_buffers`
/// allocates (a second copy of, transiently) on every reset. The default
/// expert budget leaves this much on top of its headroom, so a full expert
/// cache cannot starve the next reset.
fn sequence_state_bytes(layers: &[V4LayerGpu]) -> BackendResult<u64> {
    let mut floats = 0usize;
    for layer in layers {
        let comp_n = comp_state_len(layer.ratio, layer.wide)?;
        let (idx_n, idx_cache_n) =
            idx_state_lens(layer.ratio, layer.index_head_dim, layer.comp_slots)?;
        // Every allocation is at least one float (`alloc_f32`'s `n.max(1)`).
        floats +=
            (layer.window * layer.head_dim).max(1) + (layer.comp_slots * layer.head_dim).max(1);
        if comp_n > 0 {
            floats += 2 * comp_n;
        }
        if idx_n > 0 {
            floats += idx_cache_n.max(1) + 2 * idx_n;
        }
    }
    Ok(floats as u64 * 4)
}

/// Indexer state lengths `(kv_row_elems, cache_row_elems)`; `(0, 0)` off CSA.
fn idx_state_lens(
    ratio: usize,
    idx_dim: usize,
    comp_slots: usize,
) -> BackendResult<(usize, usize)> {
    if ratio != 4 {
        return Ok((0, 0));
    }
    let iw = 2usize
        .checked_mul(idx_dim)
        .ok_or_else(|| BackendError::OperationFailed("V4 idx width overflow".into()))?;
    let n = 2usize
        .checked_mul(ratio)
        .and_then(|v| v.checked_mul(iw))
        .ok_or_else(|| BackendError::OperationFailed("V4 idx state overflow".into()))?;
    let cache = comp_slots
        .checked_mul(idx_dim.max(1))
        .ok_or_else(|| BackendError::OperationFailed("V4 idx cache overflow".into()))?;
    Ok((n, cache))
}

/// Borrow a layer's compressor state rows (main vs indexer). Lives as a
/// free function so callers keep disjoint access to the scratch buffers.
fn comp_states_mut(
    layer: &mut V4LayerGpu,
    idx_prefix: bool,
) -> BackendResult<(&mut CudaSlice<f32>, &mut CudaSlice<f32>)> {
    if idx_prefix {
        let kv = layer
            .idx_kv
            .as_mut()
            .ok_or_else(|| BackendError::OperationFailed("V4 idx state missing".into()))?;
        let sc = layer
            .idx_sc
            .as_mut()
            .ok_or_else(|| BackendError::OperationFailed("V4 idx state missing".into()))?;
        Ok((kv, sc))
    } else {
        let kv = layer
            .kv_state
            .as_mut()
            .ok_or_else(|| BackendError::OperationFailed("V4 comp state missing".into()))?;
        let sc = layer
            .sc_state
            .as_mut()
            .ok_or_else(|| BackendError::OperationFailed("V4 comp state missing".into()))?;
        Ok((kv, sc))
    }
}

fn comp_states_ref(
    layer: &V4LayerGpu,
    idx_prefix: bool,
) -> BackendResult<(&CudaSlice<f32>, &CudaSlice<f32>)> {
    if idx_prefix {
        let kv = layer
            .idx_kv
            .as_ref()
            .ok_or_else(|| BackendError::OperationFailed("V4 idx state missing".into()))?;
        let sc = layer
            .idx_sc
            .as_ref()
            .ok_or_else(|| BackendError::OperationFailed("V4 idx state missing".into()))?;
        Ok((kv, sc))
    } else {
        let kv = layer
            .kv_state
            .as_ref()
            .ok_or_else(|| BackendError::OperationFailed("V4 comp state missing".into()))?;
        let sc = layer
            .sc_state
            .as_ref()
            .ok_or_else(|| BackendError::OperationFailed("V4 comp state missing".into()))?;
        Ok((kv, sc))
    }
}

fn htod(stream: &Arc<CudaStream>, v: &[f32], what: &str) -> BackendResult<CudaSlice<f32>> {
    stream
        .clone_htod(v)
        .map_err(|e| BackendError::AllocationFailed(format!("V4 htod {what}: {e}")))
}

fn htod_i32(stream: &Arc<CudaStream>, v: &[i32], what: &str) -> BackendResult<CudaSlice<i32>> {
    stream
        .clone_htod(v)
        .map_err(|e| BackendError::AllocationFailed(format!("V4 htod {what}: {e}")))
}

fn dtoh(stream: &Arc<CudaStream>, s: &CudaView<'_, f32>) -> BackendResult<Vec<f32>> {
    stream
        .clone_dtoh(s)
        .map_err(|e| BackendError::OperationFailed(format!("V4 dtoh: {e}")))
}

impl V4GpuInference {
    /// Build from a loaded model: upload static weights, allocate caches.
    /// `expert_store` enables per-token streamed expert fetch (required
    /// when the model was built streaming); `None` means the resident
    /// bank was pre-uploaded by `upload_deepseek_v4_weights`.
    ///
    /// Refuses loudly (no silent fallback) when the checkpoint needs
    /// paths this engine does not implement: non-sqrtsoftplus scoring,
    /// grouped routing, or a layer with neither hash table nor bias.
    ///
    /// The streamed-expert VRAM cache gets the default budget (derived from
    /// free VRAM); [`Self::from_v4_model_with_vram_budget`] takes an
    /// explicit one.
    pub fn from_v4_model(
        model: &crate::model::deepseek_v4::DeepSeekV4Model,
        max_seq: usize,
        expert_store: Option<Arc<crate::model::streaming::ExpertStore>>,
    ) -> BackendResult<Self> {
        Self::from_v4_model_with_vram_budget(model, max_seq, expert_store, None)
    }

    /// [`Self::from_v4_model`] with the streamed-expert VRAM cache's budget
    /// given explicitly (`--streaming-vram-budget`); `None` = the default.
    pub fn from_v4_model_with_vram_budget(
        model: &crate::model::deepseek_v4::DeepSeekV4Model,
        max_seq: usize,
        expert_store: Option<Arc<crate::model::streaming::ExpertStore>>,
        vram_budget: Option<u64>,
    ) -> BackendResult<Self> {
        use crate::model::ScoringFunc;
        if model.config().deepseek_moe.scoring_func != ScoringFunc::SqrtSoftplus {
            return Err(BackendError::OperationFailed(
                "V4 fused engine needs sqrtsoftplus scoring".into(),
            ));
        }
        if model.config().deepseek_moe.n_group != 1 {
            return Err(BackendError::OperationFailed(
                "V4 fused engine needs ungrouped (n_group=1) routing".into(),
            ));
        }
        let ctx = CudaContext::new(0)
            .map_err(|e| BackendError::InitializationFailed(format!("V4 ctx: {e}")))?;
        let stream = ctx
            .new_stream()
            .map_err(|e| BackendError::InitializationFailed(format!("V4 stream: {e}")))?;
        let kernels = CudaKernels::new(Arc::clone(&ctx))?;
        let config = model.config().clone();
        let hidden = config.hidden_size;
        let heads = config.num_heads;
        let mult = config
            .mhc
            .as_ref()
            .ok_or_else(|| BackendError::OperationFailed("V4 needs mhc".into()))?
            .mult;
        let v4 = config
            .v4_attn
            .clone()
            .ok_or_else(|| BackendError::OperationFailed("V4 needs v4_attn".into()))?;
        let head_dim = config.mla.qk_nope_head_dim + config.mla.qk_rope_head_dim;
        let max_head_dim = head_dim.max(v4.index_head_dim).max(1);

        let weights = upload_deepseek_v4_weights(Arc::clone(&stream), model)?;
        let ones = htod(&stream, &vec![1.0f32; max_head_dim], "ones")?;

        let max_comp_slots = (0..config.num_layers)
            .map(|i| {
                let r = v4.compress_ratios[i] as usize;
                max_seq.checked_div(r).map_or(0, |q| q + 1)
            })
            .max()
            .unwrap_or(0);
        let max_keys = (config.sliding_window + max_comp_slots).max(1);
        let max_inter = config.expert_intermediate_size.max(1);

        let mut layers = Vec::with_capacity(config.num_layers);
        for (i, layer) in model.layers().iter().enumerate() {
            // Every layer needs a routing signal (hash table or bias);
            // `DeepSeekMoeLayer::new` enforced this at build, re-check
            // here so a hand-built model fails at init, not mid-decode.
            if layer.ffn.tid2eid.is_none() && layer.ffn.expert_routing_bias.is_none() {
                return Err(BackendError::OperationFailed(format!(
                    "V4 layer {i} has neither hash table nor routing bias"
                )));
            }
            layers.push(Self::upload_layer(
                &stream, layer, &config, &v4, i, head_dim, max_seq,
            )?);
        }

        let token_embd = model
            .token_embd_table()
            .map_err(|e| BackendError::OperationFailed(format!("V4 token_embd: {e}")))?
            .to_vec();
        let hc_head = model.hc_head().clone();

        // Overlap carry copies `ratio * wide` per compressor; size the
        // scratch for the widest ratio-4 layer so a crafted config cannot
        // panic on `eout.slice_mut(..carry)`.
        let max_carry = layers
            .iter()
            .filter(|l| l.ratio == 4)
            .map(|l| l.ratio * l.wide)
            .max()
            .unwrap_or(0);

        let scratch = Scratch {
            streams: alloc_f32(&stream, mult.max(1) * hidden.max(1), "streams")?,
            h: alloc_f32(&stream, hidden.max(1), "h")?,
            qlow: alloc_f32(&stream, config.mla.q_lora_rank.unwrap_or(0).max(1), "qlow")?,
            qr: alloc_f32(&stream, config.mla.q_lora_rank.unwrap_or(0).max(1), "qr")?,
            q: alloc_f32(&stream, heads.max(1) * max_head_dim, "q")?,
            kv: alloc_f32(&stream, max_head_dim, "kv")?,
            keys: alloc_f32(&stream, max_keys * head_dim.max(1), "keys")?,
            scores: alloc_f32(&stream, heads.max(1) * max_keys, "scores")?,
            o: alloc_f32(&stream, heads.max(1) * max_head_dim, "o")?,
            olow: alloc_f32(&stream, v4.o_groups.max(1) * v4.o_lora_rank.max(1), "olow")?,
            krow: alloc_f32(&stream, 2 * max_head_dim, "krow")?,
            srow: alloc_f32(&stream, 2 * max_head_dim, "srow")?,
            pool_k: alloc_f32(&stream, 256 * max_head_dim, "pool_k")?,
            pool_s: alloc_f32(&stream, 256 * max_head_dim, "pool_s")?,
            pooled: alloc_f32(&stream, max_head_dim, "pooled")?,
            idx_q: alloc_f32(
                &stream,
                v4.index_n_heads.max(1) * v4.index_head_dim.max(1),
                "idxq",
            )?,
            idx_scores: alloc_f32(&stream, max_comp_slots.max(1), "idxscores")?,
            inter: alloc_f32(&stream, max_inter, "inter")?,
            eout: alloc_f32(&stream, hidden.max(max_inter).max(max_carry).max(1), "eout")?,
            act: alloc_f32(&stream, max_inter, "act")?,
            sw: alloc_f32(&stream, max_inter, "sw")?,
            accum: alloc_f32(&stream, hidden.max(1), "accum")?,
            tmp: alloc_f32(&stream, hidden.max(v4.index_n_heads).max(1), "tmp")?,
            fnorm: alloc_f32(&stream, hidden.max(1), "fnorm")?,
            zero: alloc_f32(&stream, hidden.max(1), "zero")?,
            logits: alloc_f32(&stream, config.vocab_size.max(1), "logits")?,
        };

        // An explicit `--streaming-vram-budget` is taken as given. The
        // default is the DeepSeek path's 12 GiB, but never more than three
        // quarters of what is still free now that weights, caches and scratch
        // are allocated (less 1 GiB for per-token allocations) — a fixed
        // 12 GiB on a smaller card would starve the forward's own buffers.
        // No heat-pinned sub-tier: nothing feeds `mark_hot` on this path.
        // The derived budget also leaves room for one more sequence's
        // attention state, which every `reset` allocates before freeing the
        // old one.
        let reset_reserve = sequence_state_bytes(&layers)?;
        let vram_cache = match vram_budget {
            Some(budget) => VramExpertCache::new(budget, 0),
            None => VramExpertCache::new_derived(
                super::vram_uploader::free_device_memory(&ctx)
                    .map(|f| f.saturating_sub(reset_reserve)),
                DEFAULT_V4_VRAM_BUDGET,
                0,
            ),
        };

        Ok(Self {
            ctx,
            stream,
            kernels,
            weights,
            ones,
            layers,
            hidden,
            hc_mult: mult,
            vocab: config.vocab_size,
            max_seq,
            pos: 0,
            reset_error: None,
            fail_next_reset_alloc: false,
            reset_reserve,
            expert_store,
            vram_cache,
            token_embd,
            hc_head,
            scratch,
            routed_scratch: RoutedScratch::default(),
            config,
        })
    }

    /// Upload per-layer tables + allocate caches (see struct docs).
    fn upload_layer(
        stream: &Arc<CudaStream>,
        layer: &crate::model::deepseek_v4::DeepSeekV4Layer,
        config: &crate::model::ModelConfig,
        v4: &crate::model::V4AttnConfig,
        layer_idx: usize,
        head_dim: usize,
        max_seq: usize,
    ) -> BackendResult<V4LayerGpu> {
        let m = layer.mla.mla;
        let ratio = m.compress_ratio as usize;
        let heads = m.num_heads;
        let window = m.window_size;
        let heads_per_group = heads / m.o_groups;
        let group_in = heads_per_group * head_dim;

        // Grouped-O blocks from host GGUF-order bytes (same ranges the
        // CPU path slices); uploaded separately (store layout interleaves).
        let oa_bytes = layer.mla.output_a.data();
        let blk = layer.mla.output_a.dtype().block_size();
        let blkb = layer.mla.output_a.dtype().block_bytes();
        let col_bytes = (group_in / blk)
            .checked_mul(blkb)
            .ok_or_else(|| BackendError::OperationFailed("V4 group col_bytes overflow".into()))?;
        if layer.mla.output_a.dtype() != DType::Q8_0 && layer.mla.output_a.dtype() != DType::F32 {
            return Err(BackendError::OperationFailed(format!(
                "V4 grouped-O needs Q8_0/F32 output_a, got {:?}",
                layer.mla.output_a.dtype()
            )));
        }
        let mut groups = Vec::with_capacity(m.o_groups);
        let oa_dtype = layer.mla.output_a.dtype();
        for g in 0..m.o_groups {
            let byte_off = g
                .checked_mul(m.o_lora_rank)
                .and_then(|v| v.checked_mul(col_bytes))
                .ok_or_else(|| BackendError::OperationFailed("V4 group offset overflow".into()))?;
            let byte_len = m
                .o_lora_rank
                .checked_mul(col_bytes)
                .ok_or_else(|| BackendError::OperationFailed("V4 group len overflow".into()))?;
            let end = byte_off
                .checked_add(byte_len)
                .ok_or_else(|| BackendError::OperationFailed("V4 group range overflow".into()))?;
            if end > oa_bytes.len() {
                return Err(BackendError::OperationFailed(format!(
                    "V4 group {g} range exceeds output_a bytes"
                )));
            }
            // Q8_0 blocks must be block-transposed to the kernel layout;
            // F32 bytes are column-major GGUF already, exactly what
            // `vec_mat_f32` reads, so they upload as-is.
            let data = if oa_dtype == DType::Q8_0 {
                // SAFETY: the view borrows `output_a`'s bytes only for
                // the transpose; the owned `Vec` outlives it.
                let storage =
                    unsafe { TensorStorage::view(oa_bytes.as_ptr().add(byte_off), byte_len) };
                let group_t = unsafe {
                    Tensor::from_storage(storage, vec![group_in, m.o_lora_rank], oa_dtype, 0)
                }
                .map_err(BackendError::Tensor)?;
                let (transposed, _, _, _) =
                    transpose_quantized_bytes("v4 output_a group", &group_t)?;
                stream
                    .clone_htod(&transposed)
                    .map_err(|e| BackendError::AllocationFailed(format!("V4 group upload: {e}")))?
            } else {
                stream
                    .clone_htod(&oa_bytes[byte_off..end])
                    .map_err(|e| BackendError::AllocationFailed(format!("V4 group upload: {e}")))?
            };
            groups.push(GroupWeight {
                data,
                k: group_in,
                n: m.o_lora_rank,
                dtype: oa_dtype,
            });
        }

        // ape upload: the GGUF `[wide, ratio]` byte stream is already the
        // torch `[ratio, wide]` row-major stream (row j == GGUF column j),
        // so `ape[j * wide .. (j + 1) * wide]` reads torch row j with NO
        // transpose. Indexer ape likewise.
        fn upload_ape(
            stream: &Arc<CudaStream>,
            ape: &Tensor,
            wide: usize,
            ratio: usize,
            what: &str,
        ) -> BackendResult<CudaSlice<f32>> {
            let host = ape.as_f32().map_err(BackendError::Tensor)?;
            if host.len() != wide * ratio {
                return Err(BackendError::OperationFailed(format!(
                    "V4 {what} len {} != {wide}x{ratio}",
                    host.len()
                )));
            }
            htod(stream, host, what)
        }
        let (ape_t, idx_ape_t) = if ratio != 0 {
            let comp = layer.mla.compressor.as_ref().ok_or_else(|| {
                BackendError::OperationFailed("V4 compress layer lacks compressor".into())
            })?;
            let wide = comp.wide();
            let ape_t = upload_ape(stream, &comp.ape, wide, ratio, "ape_t")?;
            let idx_ape_t = if ratio == 4 {
                let idxr = layer.mla.indexer.as_ref().ok_or_else(|| {
                    BackendError::OperationFailed("V4 CSA layer lacks indexer".into())
                })?;
                let iw = idxr.compressor.wide();
                Some(upload_ape(
                    stream,
                    &idxr.compressor.ape,
                    iw,
                    ratio,
                    "idx_ape_t",
                )?)
            } else {
                None
            };
            (Some(ape_t), idx_ape_t)
        } else {
            (None, None)
        };

        let rope = htod(stream, &layer.mla.rope_inv_freq, "rope")?;
        let compress_rope = match layer.mla.compressor.as_ref() {
            Some(c) => Some(htod(stream, &c.rope_inv_freq, "compress rope")?),
            None => None,
        };
        let sinks = htod(stream, &layer.mla.sinks, "sinks")?;
        let comp_slots = max_seq.checked_div(ratio).map_or(0, |q| q + 1);
        let idx_dim = if ratio == 4 { v4.index_head_dim } else { 0 };
        // Score rows start at -inf (unwritten rows contribute nothing),
        // matching the reference init.
        let wide = layer.mla.compressor.as_ref().map(|c| c.wide()).unwrap_or(0);
        let comp_n = comp_state_len(ratio, wide)?;
        let (kv_state, sc_state) = if comp_n == 0 {
            (None, None)
        } else {
            let neg: Vec<f32> = vec![f32::NEG_INFINITY; comp_n];
            (
                Some(alloc_f32(stream, comp_n, "kv_state")?),
                Some(htod(stream, &neg, "sc_state")?),
            )
        };
        let (idx_n, idx_cache_n) = idx_state_lens(ratio, idx_dim, comp_slots)?;
        let (idx_cache, idx_kv, idx_sc) = if idx_n == 0 {
            (None, None, None)
        } else {
            let neg: Vec<f32> = vec![f32::NEG_INFINITY; idx_n];
            (
                Some(alloc_f32(stream, idx_cache_n, "idx_cache")?),
                Some(alloc_f32(stream, idx_n, "idx_kv")?),
                Some(htod(stream, &neg, "idx_sc")?),
            )
        };

        // MoE per-layer knobs + host routing tables (KB-scale).
        let swiglu_routed = config
            .swiglu_clamp
            .limit_for(layer_idx, crate::model::ExpertFamily::Routed);
        let swiglu_shared = config
            .swiglu_clamp
            .limit_for(layer_idx, crate::model::ExpertFamily::Shared);

        Ok(V4LayerGpu {
            ratio,
            heads,
            head_dim,
            window,
            groups,
            o_lora_rank: m.o_lora_rank,
            heads_per_group,
            ape_t,
            idx_ape_t,
            wide,
            rope,
            compress_rope,
            rope_dim: m.qk_rope_head_dim,
            sinks,
            ring: alloc_f32(stream, window * head_dim, "ring")?,
            len: 0,
            comp: alloc_f32(stream, comp_slots * head_dim, "comp")?,
            comp_slots,
            comp_len: 0,
            kv_state,
            sc_state,
            idx_cache,
            idx_kv,
            idx_sc,
            index_head_dim: idx_dim,
            index_n_heads: v4.index_n_heads,
            index_top_k: v4.index_top_k,
            q_lora_rank: config
                .mla
                .q_lora_rank
                .ok_or_else(|| BackendError::OperationFailed("V4 needs q_lora_rank".into()))?,
            hc_attn: layer.hc_attn.clone(),
            hc_ffn: layer.hc_ffn.clone(),
            router: layer
                .ffn
                .router_weight
                .as_f32()
                .map_err(BackendError::Tensor)?
                .to_vec(),
            routing_bias: layer
                .ffn
                .expert_routing_bias
                .as_ref()
                .map(|b| b.as_f32().map(|s| s.to_vec()).map_err(BackendError::Tensor))
                .transpose()?,
            tid2eid: layer
                .ffn
                .tid2eid
                .as_ref()
                .map(|t| t.as_i32().map(|s| s.to_vec()).map_err(BackendError::Tensor))
                .transpose()?,
            swiglu_routed,
            swiglu_shared,
        })
    }
}

/// Per-layer borrowed view: one shared layer borrow plus mutable scratch,
/// so op helpers compose without borrow conflicts. All helpers are
/// methods on the view (never on the engine), and every device arg is an
/// explicit slice.
struct LayerView<'a> {
    stream: &'a Arc<CudaStream>,
    vram: &'a mut VramExpertCache<V4ExpertHandle>,
    kernels: &'a CudaKernels,
    weights: &'a GpuWeightStore,
    layer: &'a mut V4LayerGpu,
    s: &'a mut Scratch,
    routed: &'a mut RoutedScratch,
    ones: &'a CudaSlice<f32>,
    norm_eps: f32,
    hidden: usize,
    num_experts: usize,
    top_k: usize,
    norm_topk: bool,
    route_scale: f32,
    vocab: usize,
    hc_mult: usize,
}

impl<'a> LayerView<'a> {
    /// y = x @ W for a named weight: quantized kernel or F32 path,
    /// mirroring `CudaBackend::vec_mat_q` branches. `k`/`n` are GGUF dims.
    #[allow(clippy::too_many_arguments)] // 8 args: weights/kernels/stream are disjoint buffers
    fn mat(
        weights: &GpuWeightStore,
        kernels: &CudaKernels,
        stream: &Arc<CudaStream>,
        name: &str,
        x: &CudaView<'_, f32>,
        out: &mut CudaViewMut<'_, f32>,
        k: usize,
        n: usize,
    ) -> BackendResult<()> {
        if let Some(qw) = weights.get_quantized(name) {
            if qw.shape.len() < 2 || qw.shape[0] != k || qw.shape[1] != n {
                return Err(BackendError::OperationFailed(format!(
                    "V4 weight {name} shape {:?} != [{k}, {n}]",
                    qw.shape
                )));
            }
            if !matches!(
                qw.dtype,
                DType::Q8_0 | DType::MXFP4 | DType::Q4K | DType::Q6K | DType::Q5K | DType::Q4_0
            ) {
                return Err(BackendError::OperationFailed(format!(
                    "V4 weight {name} has no GPU matmul kernel ({:?})",
                    qw.dtype
                )));
            }
            return Self::qmat_raw(
                kernels,
                stream,
                &qw.data.slice(..),
                qw.dtype,
                x,
                out,
                k,
                n,
                name,
            );
        }
        let gw = weights.get(name).ok_or_else(|| {
            BackendError::OperationFailed(format!("V4 weight {name} not uploaded"))
        })?;
        // The kernel dims come from config; the resident F32 buffer must
        // actually hold a [k, n] weight or `vec_mat_f32` reads past it.
        if gw.shape.len() < 2 || gw.shape[0] != k || gw.shape[1] != n {
            return Err(BackendError::OperationFailed(format!(
                "V4 weight {name} shape {:?} != [{k}, {n}]",
                gw.shape
            )));
        }
        crate::launch_kernel!(
            stream,
            kernels.vec_mat_f32,
            launch_config_1d(n, 256),
            x,
            &gw.data,
            out,
            &(k as i32),
            &(n as i32)
        )
        .map_err(|e| BackendError::OperationFailed(format!("V4 f32mat {name}: {e}")))
    }

    /// Quantized matmul over a raw device slice (already in transposed
    /// kernel layout): the shared core behind `mat`'s named branch and
    /// the streamed-expert temp path.
    #[allow(clippy::too_many_arguments)] // 9 args: data/dtype/x/out dims must stay separate
    fn qmat_raw(
        kernels: &CudaKernels,
        stream: &Arc<CudaStream>,
        data: &CudaView<'_, u8>,
        dtype: DType,
        x: &CudaView<'_, f32>,
        out: &mut CudaViewMut<'_, f32>,
        k: usize,
        n: usize,
        name: &str,
    ) -> BackendResult<()> {
        let config = launch_config_1d(n, 256);
        let launch = |func: &cudarc::driver::CudaFunction| {
            crate::launch_kernel!(stream, func, config, data, x, out, &(k as i32), &(n as i32))
                .map_err(|e| BackendError::OperationFailed(format!("V4 qmat {name}: {e}")))
        };
        match dtype {
            DType::Q8_0 => launch(&kernels.vec_mat_q8_0),
            DType::MXFP4 => launch(&kernels.vec_mat_qmxfp4),
            DType::Q4K => launch(&kernels.vec_mat_q4k),
            DType::Q6K => launch(&kernels.vec_mat_q6k),
            DType::Q5K => launch(&kernels.vec_mat_q5k),
            DType::Q4_0 => launch(&kernels.vec_mat_q4_0),
            other => Err(BackendError::OperationFailed(format!(
                "V4 weight {name} has no GPU matmul kernel ({other:?})"
            ))),
        }
    }

    /// RMS norm into `out` (fused kernel, device weight).
    fn rms(
        stream: &Arc<CudaStream>,
        kernels: &CudaKernels,
        x: &CudaView<'_, f32>,
        weight: &CudaView<'_, f32>,
        out: &mut CudaViewMut<'_, f32>,
        eps: f32,
        n: usize,
    ) -> BackendResult<()> {
        let block = 1024.min(n.next_power_of_two().max(1)) as u32;
        let config = LaunchConfig {
            grid_dim: (1, 1, 1),
            block_dim: (block, 1, 1),
            shared_mem_bytes: block * 4,
        };
        crate::launch_kernel!(
            stream,
            kernels.rms_norm_fused,
            config,
            x,
            weight,
            out,
            &eps,
            &(n as i32)
        )
        .map_err(|e| BackendError::OperationFailed(format!("V4 rms: {e}")))
    }

    /// Parameter-free per-head RMS norm (V4 query path, ones weight).
    fn q_norm(
        stream: &Arc<CudaStream>,
        kernels: &CudaKernels,
        q: &mut CudaViewMut<'_, f32>,
        ones: &CudaView<'_, f32>,
        eps: f32,
        heads: usize,
        hd: usize,
    ) -> BackendResult<()> {
        let config = LaunchConfig {
            grid_dim: (heads as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 256 * 4,
        };
        crate::launch_kernel!(
            stream,
            kernels.qk_norm_per_head,
            config,
            q,
            ones,
            &eps,
            &(heads as i32),
            &(hd as i32),
            &(hd as i32)
        )
        .map_err(|e| BackendError::OperationFailed(format!("V4 q_norm: {e}")))
    }

    /// In-place trailing-dim rope (forward or inverse) with a table.
    #[allow(clippy::too_many_arguments)] // 9 args: stream/kernels/data/rope table + geometry
    fn rope(
        stream: &Arc<CudaStream>,
        kernels: &CudaKernels,
        data: &mut CudaViewMut<'_, f32>,
        table: &CudaView<'_, f32>,
        rows: usize,
        head_dim: usize,
        rope_dim: usize,
        pos: usize,
        inverse: bool,
    ) -> BackendResult<()> {
        let total = rows * rope_dim / 2;
        let config = launch_config_1d(total.max(1), 256);
        let inv: i32 = if inverse { 1 } else { 0 };
        crate::launch_kernel!(
            stream,
            kernels.v4_rope,
            config,
            data,
            table,
            &(rows as i32),
            &(head_dim as i32),
            &(rope_dim as i32),
            &(pos as i32),
            &inv
        )
        .map_err(|e| BackendError::OperationFailed(format!("V4 rope: {e}")))
    }

    /// Device row copy (slots, carry blocks, accum init).
    fn write_row(
        stream: &Arc<CudaStream>,
        kernels: &CudaKernels,
        dst: &mut CudaViewMut<'_, f32>,
        src: &CudaView<'_, f32>,
        n: usize,
    ) -> BackendResult<()> {
        crate::launch_kernel!(
            stream,
            kernels.v4_write_row,
            launch_config_1d(n.max(1), 256),
            dst,
            src,
            &(n as i32)
        )
        .map_err(|e| BackendError::OperationFailed(format!("V4 write_row: {e}")))
    }

    /// Strided row-slice gather into a temp.
    #[allow(clippy::too_many_arguments)] // 8 args: src/idx/dst + stride/len geometry
    fn gather_rows(
        stream: &Arc<CudaStream>,
        kernels: &CudaKernels,
        src: &CudaView<'_, f32>,
        idx: &CudaView<'_, i32>,
        dst: &mut CudaViewMut<'_, f32>,
        off: usize,
        len: usize,
        stride: usize,
        n_idx: usize,
    ) -> BackendResult<()> {
        crate::launch_kernel!(
            stream,
            kernels.v4_gather_rows,
            launch_config_1d((n_idx * len).max(1), 256),
            src,
            idx,
            dst,
            &(off as i32),
            &(len as i32),
            &(stride as i32),
            &(n_idx as i32)
        )
        .map_err(|e| BackendError::OperationFailed(format!("V4 gather: {e}")))
    }

    /// out[i] = a[i] + b[i] (ape bias).
    fn add(
        stream: &Arc<CudaStream>,
        kernels: &CudaKernels,
        a: &CudaView<'_, f32>,
        b: &CudaView<'_, f32>,
        out: &mut CudaViewMut<'_, f32>,
        n: usize,
    ) -> BackendResult<()> {
        crate::launch_kernel!(
            stream,
            kernels.add_f32,
            launch_config_1d(n.max(1), 256),
            a,
            b,
            out,
            &(n as i32)
        )
        .map_err(|e| BackendError::OperationFailed(format!("V4 add: {e}")))
    }

    /// out += scale * x.
    fn scaled_add(
        stream: &Arc<CudaStream>,
        kernels: &CudaKernels,
        out: &mut CudaViewMut<'_, f32>,
        x: &CudaView<'_, f32>,
        scale: f32,
        n: usize,
    ) -> BackendResult<()> {
        crate::launch_kernel!(
            stream,
            kernels.scaled_add_f32,
            launch_config_1d(n.max(1), 256),
            out,
            x,
            &scale,
            &(n as i32)
        )
        .map_err(|e| BackendError::OperationFailed(format!("V4 scaled_add: {e}")))
    }

    /// Compressor decode step: project + ape-bias + state write, returning
    /// the pooled vector (normed, roped at its slot) on pool boundaries.
    /// Mirrors `Dsv4Compressor::step` (slots, overlap halves, rope at
    /// `start_pos + 1 - ratio`). Weights resolve by GGUF name.
    #[allow(clippy::too_many_arguments)] // 5 args: prefix + geometry resolved inside
    fn comp_step(
        &mut self,
        pfx: &str,
        idx_prefix: bool,
        start_pos: usize,
    ) -> BackendResult<Option<(usize, Vec<f32>)>> {
        let in_dim = self.hidden;
        // Resolve geometry + names from the layer (copied out first so no
        // borrow survives into the scratch calls below).
        let (ratio, wide, head_dim, rope_dim) = {
            let l = &self.layer;
            let w = if idx_prefix {
                l.idx_kv.as_ref().map(|_| l.index_head_dim * 2).unwrap_or(0)
            } else {
                l.wide
            };
            (l.ratio, w, l.head_dim, l.rope_dim)
        };
        // NOTE: the indexer compressor shares head_dim/rope_dim with the
        // main path except for its own width/head dim; resolve per prefix.
        let (ratio, wide, head_dim) = if idx_prefix {
            let l = &self.layer;
            (l.ratio, 2 * l.index_head_dim, l.index_head_dim)
        } else {
            (ratio, wide, head_dim)
        };
        let (wkv, wgate, norm) = if idx_prefix {
            (
                format!("{pfx}.indexer_compressor_kv.weight"),
                format!("{pfx}.indexer_compressor_gate.weight"),
                format!("{pfx}.indexer_compressor_norm.weight"),
            )
        } else {
            (
                format!("{pfx}.attn_compressor_kv.weight"),
                format!("{pfx}.attn_compressor_gate.weight"),
                format!("{pfx}.attn_compressor_norm.weight"),
            )
        };
        let overlap = ratio == 4;
        // Project into row scratch.
        Self::mat(
            self.weights,
            self.kernels,
            self.stream,
            &wkv,
            &self.s.h.slice(..in_dim),
            &mut self.s.krow.slice_mut(..wide),
            in_dim,
            wide,
        )?;
        Self::mat(
            self.weights,
            self.kernels,
            self.stream,
            &wgate,
            &self.s.h.slice(..in_dim),
            &mut self.s.srow.slice_mut(..wide),
            in_dim,
            wide,
        )?;
        // Scores carry ape[j] from birth.
        let j = start_pos % ratio;
        let ape = if idx_prefix {
            self.layer
                .idx_ape_t
                .as_ref()
                .ok_or_else(|| BackendError::OperationFailed("V4 idx ape missing".into()))?
        } else {
            self.layer
                .ape_t
                .as_ref()
                .ok_or_else(|| BackendError::OperationFailed("V4 ape missing".into()))?
        };
        Self::add(
            self.stream,
            self.kernels,
            &ape.slice(j * wide..(j + 1) * wide),
            &self.s.srow.slice(..wide),
            &mut self.s.eout.slice_mut(..wide),
            wide,
        )?;
        // State write (mutable layer state; disjoint from scratch).
        let slot = if overlap {
            ratio + start_pos % ratio
        } else {
            start_pos % ratio
        };
        {
            let (kv, sc) = comp_states_mut(self.layer, idx_prefix)?;
            Self::write_row(
                self.stream,
                self.kernels,
                &mut kv.slice_mut(slot * wide..(slot + 1) * wide),
                &self.s.krow.slice(..wide),
                wide,
            )?;
            Self::write_row(
                self.stream,
                self.kernels,
                &mut sc.slice_mut(slot * wide..(slot + 1) * wide),
                &self.s.eout.slice(..wide),
                wide,
            )?;
        }
        if !(start_pos + 1).is_multiple_of(ratio) {
            return Ok(None);
        }
        // Gather pool rows: overlap head first-halves + current second
        // halves into temp, or plain full rows straight from state.
        let d = head_dim;
        let n_rows: usize = if overlap {
            let (kv, sc) = comp_states_mut(self.layer, idx_prefix)?;
            // Head first-halves (rows 0..ratio) -> temp rows [0, ratio);
            // current second-halves (rows ratio..2*ratio) -> temp rows
            // [ratio, 2*ratio). Index lists uploaded per pool (tiny).
            for (half, base, row0) in [(0usize, 0usize, 0usize), (d, ratio * d, ratio)] {
                let idx: Vec<i32> = (row0..row0 + ratio).map(|r| r as i32).collect();
                let d_idx = htod_i32(self.stream, &idx, "pool idx")?;
                Self::gather_rows(
                    self.stream,
                    self.kernels,
                    &kv.slice(..),
                    &d_idx.slice(..),
                    &mut self.s.pool_k.slice_mut(base..base + ratio * d),
                    half,
                    d,
                    wide,
                    ratio,
                )?;
                Self::gather_rows(
                    self.stream,
                    self.kernels,
                    &sc.slice(..),
                    &d_idx.slice(..),
                    &mut self.s.pool_s.slice_mut(base..base + ratio * d),
                    half,
                    d,
                    wide,
                    ratio,
                )?;
            }
            // Carry this window's rows forward as the next overlap head
            // (scratch `eout` is free here: ape-add output was consumed by
            // the state write above and the pooled norm reuses it later).
            let carry = ratio * wide;
            self.stream
                .memcpy_dtod(
                    &kv.slice(carry..2 * carry),
                    &mut self.s.eout.slice_mut(..carry),
                )
                .map_err(|e| BackendError::OperationFailed(format!("V4 overlap carry: {e}")))?;
            self.stream
                .memcpy_dtod(&self.s.eout.slice(..carry), &mut kv.slice_mut(..carry))
                .map_err(|e| BackendError::OperationFailed(format!("V4 overlap carry: {e}")))?;
            self.stream
                .memcpy_dtod(
                    &sc.slice(carry..2 * carry),
                    &mut self.s.eout.slice_mut(..carry),
                )
                .map_err(|e| BackendError::OperationFailed(format!("V4 overlap carry: {e}")))?;
            self.stream
                .memcpy_dtod(&self.s.eout.slice(..carry), &mut sc.slice_mut(..carry))
                .map_err(|e| BackendError::OperationFailed(format!("V4 overlap carry: {e}")))?;
            2 * ratio
        } else {
            ratio
        };
        // Pool -> norm -> rope at slot position -> host copy.
        // Plain rows are contiguous in state: copy the window to temp.
        if !overlap {
            let (kv, sc) = comp_states_ref(self.layer, idx_prefix)?;
            Self::write_row(
                self.stream,
                self.kernels,
                &mut self.s.pool_k.slice_mut(..ratio * d),
                &kv.slice(..ratio * d),
                ratio * d,
            )?;
            Self::write_row(
                self.stream,
                self.kernels,
                &mut self.s.pool_s.slice_mut(..ratio * d),
                &sc.slice(..ratio * d),
                ratio * d,
            )?;
        }
        crate::launch_kernel!(
            self.stream,
            self.kernels.v4_pool,
            launch_config_1d(d, 256),
            &self.s.pool_k.slice(..n_rows * d),
            &self.s.pool_s.slice(..n_rows * d),
            &mut self.s.pooled.slice_mut(..d),
            &(n_rows as i32),
            &(d as i32)
        )
        .map_err(|e| BackendError::OperationFailed(format!("V4 pool: {e}")))?;
        let norm_w = self
            .weights
            .get(&norm)
            .ok_or_else(|| BackendError::OperationFailed(format!("V4 norm {norm} missing")))?;
        Self::rms(
            self.stream,
            self.kernels,
            &self.s.pooled.slice(..d),
            &norm_w.data.slice(..),
            &mut self.s.eout.slice_mut(..d),
            self.norm_eps,
            d,
        )?;
        let rope_t = self
            .layer
            .compress_rope
            .as_ref()
            .ok_or_else(|| BackendError::OperationFailed("V4 compress rope missing".into()))?;
        Self::rope(
            self.stream,
            self.kernels,
            &mut self.s.eout.slice_mut(..d),
            &rope_t.slice(..),
            1,
            d,
            rope_dim,
            start_pos + 1 - ratio,
            false,
        )?;
        let v = dtoh(self.stream, &self.s.eout.slice(..d))?;
        Ok(Some((start_pos / ratio, v)))
    }

    /// Indexer select on device + host top-k: query from saved qr,
    /// indexer compressor step, `dsa_scores` over pooled slots, top-k on
    /// the downloaded scores. Returns raw compressed-slot ids (the caller
    /// maps them into the attention key space, like the CPU path).
    /// Mirrors `Dsv4Indexer::select` (same relu/weight/top-k rule).
    fn indexer_select(&mut self, pfx: &str, pos: usize) -> BackendResult<Vec<u32>> {
        let (nh, ihd, top_k, q_lora, hidden) = (
            self.layer.index_n_heads,
            self.layer.index_head_dim,
            self.layer.index_top_k,
            self.layer.q_lora_rank,
            self.hidden,
        );
        // Query: wq_b(qr), roped at pos with the shared compress table.
        Self::mat(
            self.weights,
            self.kernels,
            self.stream,
            &format!("{pfx}.indexer.attn_q_b.weight"),
            &self.s.qr.slice(..q_lora),
            &mut self.s.idx_q.slice_mut(..nh * ihd),
            q_lora,
            nh * ihd,
        )?;
        // Compress-path rope table (compress theta + YaRN); the main
        // dense table is for q/kv/output only.
        let rope_t = self
            .layer
            .compress_rope
            .as_ref()
            .ok_or_else(|| BackendError::OperationFailed("V4 compress rope missing".into()))?;
        Self::rope(
            self.stream,
            self.kernels,
            &mut self.s.idx_q.slice_mut(..nh * ihd),
            &rope_t.slice(..),
            nh,
            ihd,
            self.layer.rope_dim,
            pos,
            false,
        )?;
        // Step the indexer's own compressor and file the pooled vector
        // into the indexer cache in slot order (mirrors
        // `Dsv4Indexer::select`). Dropping this write leaves `idx_cache`
        // zero-initialised and makes every `dsa_scores` result tie.
        if let Some((slot, v)) = self.comp_step(pfx, true, pos)? {
            let ihd = self.layer.index_head_dim;
            let rows = self.layer.comp_slots;
            if slot >= rows {
                return Err(BackendError::OperationFailed(format!(
                    "V4 indexer pooled slot {slot} exceeds cache rows {rows}"
                )));
            }
            let d_v = htod(self.stream, &v, "idx pooled")?;
            let cache = self
                .layer
                .idx_cache
                .as_mut()
                .ok_or_else(|| BackendError::OperationFailed("V4 idx cache missing".into()))?;
            self.stream
                .memcpy_dtod(
                    &d_v.slice(..ihd),
                    &mut cache.slice_mut(slot * ihd..(slot + 1) * ihd),
                )
                .map_err(|e| BackendError::OperationFailed(format!("V4 idx cache write: {e}")))?;
        }
        let n_pooled = (pos + 1) / 4;
        if n_pooled == 0 {
            return Ok(Vec::new());
        }
        // Per-head weights: proj(x) scaled by hd^-0.5 * n^-0.5.
        Self::mat(
            self.weights,
            self.kernels,
            self.stream,
            &format!("{pfx}.indexer.proj.weight"),
            &self.s.h.slice(..hidden),
            &mut self.s.tmp.slice_mut(..nh),
            hidden,
            nh,
        )?;
        let w_scale = (ihd as f32).powf(-0.5) * (nh as f32).powf(-0.5);
        let w_raw = dtoh(self.stream, &self.s.tmp.slice(..nh))?;
        let w: Vec<f32> = w_raw.iter().map(|v| v * w_scale).collect();
        let d_w = htod(self.stream, &w, "idx w")?;
        // Scores over pooled slots (indexer cache prefix is contiguous).
        let idx_cache = self
            .layer
            .idx_cache
            .as_ref()
            .ok_or_else(|| BackendError::OperationFailed("V4 idx cache missing".into()))?;
        crate::launch_kernel!(
            self.stream,
            self.kernels.dsa_scores,
            launch_config_1d(n_pooled, 256),
            &self.s.idx_q.slice(..nh * ihd),
            &idx_cache.slice(..n_pooled * ihd),
            &d_w,
            &mut self.s.idx_scores.slice_mut(..n_pooled),
            &(n_pooled as i32),
            &(nh as i32),
            &(ihd as i32)
        )
        .map_err(|e| BackendError::OperationFailed(format!("V4 idx scores: {e}")))?;
        let scores = dtoh(self.stream, &self.s.idx_scores.slice(..n_pooled))?;
        // `partial_cmp(...).unwrap_or(Equal)` would silently keep a wrong
        // slot on NaN; reject non-finite scores like the CPU reference.
        if scores.iter().any(|s| !s.is_finite()) {
            return Err(BackendError::OperationFailed(format!(
                "V4 indexer scores non-finite at position {pos} (pooled {n_pooled})"
            )));
        }
        // Host top-k (tiny).
        let k = top_k.min(n_pooled);
        let mut ids: Vec<u32> = (0..n_pooled as u32).collect();
        ids.sort_by(|&a, &b| {
            scores[b as usize]
                .partial_cmp(&scores[a as usize])
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        ids.truncate(k);
        Ok(ids)
    }

    /// HC read side on downloaded streams: coefficients via the layer's
    /// own tested `MhcBlock`, then mix into a host vector for upload.
    /// Returns `(mixed_input, coefficients)`; the caller uploads the
    /// input and keeps the coefficients for the write side.
    fn hc_read(
        block: &crate::model::mhc::MhcBlock,
        streams: &[f32],
    ) -> BackendResult<(Vec<f32>, crate::model::mhc::MhcCoefficients)> {
        let coeffs = block
            .coefficients(streams)
            .map_err(|e| BackendError::OperationFailed(format!("V4 hc coefficients: {e}")))?;
        let input = block
            .read(streams, &coeffs)
            .map_err(|e| BackendError::OperationFailed(format!("V4 hc read: {e}")))?;
        Ok((input, coeffs))
    }

    /// HC write side: mix the layer output back into fresh streams.
    fn hc_write(
        block: &crate::model::mhc::MhcBlock,
        streams: &[f32],
        layer_out: &[f32],
        coeffs: &crate::model::mhc::MhcCoefficients,
    ) -> BackendResult<Vec<f32>> {
        block
            .write(streams, layer_out, coeffs)
            .map_err(|e| BackendError::OperationFailed(format!("V4 hc write: {e}")))
    }

    /// One grouped-O group: out[0..o_lora] = group_heads @ A_g, where the
    /// heads slice and output slice are views into the shared buffers.
    /// Q8_0 groups run the quantized kernel over the block-transposed
    /// upload; F32 groups run `vec_mat_f32` over the column-major GGUF
    /// bytes uploaded at init. Heads-major layout keeps each group
    /// contiguous.
    fn grouped_o(&mut self, g: usize) -> BackendResult<()> {
        // Heads-major o: group g owns heads [g*hpg, (g+1)*hpg), i.e.
        // elements [g*group_in, (g+1)*group_in).
        let gw = &self.layer.groups[g];
        let (group_in, o_lora, dtype) = (gw.k, gw.n, gw.dtype);
        let x_lo = g * group_in;
        let o_lo = g * o_lora;
        let ki = group_in as i32;
        let ni = o_lora as i32;
        let config = launch_config_1d(o_lora, 256);
        match dtype {
            DType::Q8_0 => crate::launch_kernel!(
                self.stream,
                self.kernels.vec_mat_q8_0,
                config,
                &gw.data,
                &self.s.o.slice(x_lo..x_lo + group_in),
                &mut self.s.olow.slice_mut(o_lo..o_lo + o_lora),
                &ki,
                &ni
            )
            .map_err(|e| BackendError::OperationFailed(format!("V4 grouped_o: {e}"))),
            DType::F32 => crate::launch_kernel!(
                self.stream,
                self.kernels.vec_mat_f32,
                config,
                &self.s.o.slice(x_lo..x_lo + group_in),
                &gw.data,
                &mut self.s.olow.slice_mut(o_lo..o_lo + o_lora),
                &ki,
                &ni
            )
            .map_err(|e| BackendError::OperationFailed(format!("V4 grouped_o f32: {e}"))),
            other => Err(BackendError::OperationFailed(format!(
                "V4 grouped-O needs Q8_0/F32 blocks, got {other:?}"
            ))),
        }
    }

    /// MoE routing on the host: hash table or sqrtsoftplus + bias + top-k,
    /// weights gathered + normalized + scaled. Mirrors
    /// `DeepSeekMoeLayer::select_experts_inner` + `gather_weights`
    /// exactly (same order, same 1e-20 floor, same 20.0 softplus tail).
    /// `router` is `[n_exp, hidden]` row-major F32.
    #[allow(clippy::too_many_arguments)] // 9 args: router/bias/table + token/geometry
    fn route_host(
        x: &[f32],
        router: &[f32],
        n_exp: usize,
        top_k: usize,
        norm_topk: bool,
        bias: Option<&[f32]>,
        table: Option<&[i32]>,
        vocab: usize,
        token: u32,
        route_scale: f32,
    ) -> BackendResult<(Vec<usize>, Vec<f32>)> {
        let hidden = x.len();
        if router.len() != n_exp * hidden {
            return Err(BackendError::OperationFailed(format!(
                "V4 router len {} != {n_exp}x{hidden}",
                router.len()
            )));
        }
        let mut scores = Vec::with_capacity(n_exp);
        for e in 0..n_exp {
            let row = &router[e * hidden..(e + 1) * hidden];
            let logit: f32 = row.iter().zip(x.iter()).map(|(&w, &v)| w * v).sum();
            let sp = if logit > 20.0 {
                logit
            } else {
                (1.0 + logit.exp()).ln()
            };
            scores.push(sp.sqrt());
        }
        let topk_idx: Vec<usize> = if let Some(t) = table {
            if (token as usize) >= vocab {
                return Err(BackendError::OperationFailed(format!(
                    "V4 token {token} out of bounds for hash table (vocab {vocab})"
                )));
            }
            let base = token as usize * top_k;
            if base + top_k > t.len() {
                return Err(BackendError::OperationFailed(format!(
                    "V4 hash table too short for token {token}"
                )));
            }
            t[base..base + top_k]
                .iter()
                .map(|&e| {
                    if (e as usize) >= n_exp {
                        Err(BackendError::OperationFailed(format!(
                            "V4 hash table maps token {token} to invalid expert {e}"
                        )))
                    } else {
                        Ok(e as usize)
                    }
                })
                .collect::<BackendResult<Vec<usize>>>()?
        } else {
            let mut idx: Vec<(usize, f32)> = scores
                .iter()
                .cloned()
                .enumerate()
                .map(|(i, s)| {
                    let b = bias.map(|bb| bb[i]).unwrap_or(0.0);
                    (i, s + b)
                })
                .collect();
            idx.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            idx.into_iter().take(top_k).map(|(i, _)| i).collect()
        };
        let mut weights: Vec<f32> = topk_idx.iter().map(|&i| scores[i]).collect();
        if top_k > 1 && norm_topk {
            let denom: f32 = weights.iter().sum::<f32>() + 1e-20;
            for w in &mut weights {
                *w /= denom;
            }
            if route_scale != 1.0 {
                for w in &mut weights {
                    *w *= route_scale;
                }
            }
        } else {
            for w in &mut weights {
                *w *= route_scale;
            }
        }
        Ok((topk_idx, weights))
    }

    /// SwiGLU with optional V4 clamp: gate/up through `inter`/`eout`
    /// scratch into `out`. Unclamped composes the existing kernels.
    #[allow(clippy::too_many_arguments)] // 8 args: gate/up/out/act + limit
    fn swiglu(
        stream: &Arc<CudaStream>,
        kernels: &CudaKernels,
        gate_d: &CudaView<'_, f32>,
        up_d: &CudaView<'_, f32>,
        out_d: &mut CudaViewMut<'_, f32>,
        act_d: &mut CudaViewMut<'_, f32>,
        inter: usize,
        limit: f32,
    ) -> BackendResult<()> {
        if limit > 0.0 {
            crate::launch_kernel!(
                stream,
                kernels.v4_swiglu_clamp_mul,
                launch_config_1d(inter, 256),
                up_d,
                gate_d,
                out_d,
                &limit,
                &(inter as i32)
            )
            .map_err(|e| BackendError::OperationFailed(format!("V4 swiglu clamp: {e}")))
        } else {
            crate::launch_kernel!(
                stream,
                kernels.silu_f32,
                launch_config_1d(inter, 256),
                gate_d,
                &mut *act_d,
                &(inter as i32)
            )
            .map_err(|e| BackendError::OperationFailed(format!("V4 silu: {e}")))?;
            crate::launch_kernel!(
                stream,
                kernels.mul_f32,
                launch_config_1d(inter, 256),
                act_d,
                up_d,
                out_d,
                &(inter as i32)
            )
            .map_err(|e| BackendError::OperationFailed(format!("V4 swiglu mul: {e}")))
        }
    }

    /// Upload one streamed expert projection to a temp device slice.
    /// MXFP4 rides the quantized layout path; anything else is a loud
    /// error (streamed V4 experts are MXFP4 by construction).
    fn upload_temp_proj(
        stream: &Arc<CudaStream>,
        tensor: &Tensor,
        what: &str,
    ) -> BackendResult<(CudaSlice<u8>, Vec<usize>, DType)> {
        if tensor.dtype() == DType::MXFP4 {
            let (bytes, shape, dtype, _numel) =
                transpose_quantized_bytes(what, tensor).map_err(|e| {
                    BackendError::OperationFailed(format!("V4 temp transpose {what}: {e}"))
                })?;
            let data = stream
                .clone_htod(&bytes)
                .map_err(|e| BackendError::AllocationFailed(format!("V4 temp upload: {e}")))?;
            Ok((data, shape, dtype))
        } else {
            Err(BackendError::OperationFailed(format!(
                "V4 streamed expert proj {what} has unexpected dtype {:?} (expected MXFP4)",
                tensor.dtype()
            )))
        }
    }

    /// Compute, in selection order, every pending expert from `*next`
    /// onward that is available, stopping at the first gap.
    fn drain_ready_experts(
        &mut self,
        idx: &[usize],
        weights: &[f32],
        pending: &mut [Option<V4ExpertHandle>],
        next: &mut usize,
        hidden: usize,
        inter: usize,
    ) -> BackendResult<()> {
        while let Some(ex) = pending.get_mut(*next).and_then(Option::take) {
            self.streamed_routed_expert(idx[*next], weights[*next], &ex, hidden, inter)?;
            *next += 1;
        }
        Ok(())
    }

    /// One streamed routed expert `e` for the current token, already
    /// resident on the device (from the VRAM expert cache): run
    /// gate/up/SwiGLU/down and fold the result into `accum` with weight `w`.
    fn streamed_routed_expert(
        &mut self,
        e: usize,
        w: f32,
        ex: &V4DeviceExpert,
        hidden: usize,
        inter: usize,
    ) -> BackendResult<()> {
        let (g_data, g_shape, g_dt) = (&ex.gate.0, &ex.gate.1, ex.gate.2);
        let (u_data, u_shape, u_dt) = (&ex.up.0, &ex.up.1, ex.up.2);
        let (d_data, d_shape, d_dt) = (&ex.down.0, &ex.down.1, ex.down.2);
        let gk = g_shape[0];
        let gn = g_shape[1];
        // The kernels write `n` columns into scratch sized from
        // config; a checkpoint whose expert dims disagree would
        // overflow the device buffer, so validate first.
        for (what, shape, want_k, want_n) in [
            ("gate", g_shape, hidden, inter),
            ("up", u_shape, hidden, inter),
            ("down", d_shape, inter, hidden),
        ] {
            if shape.len() < 2 || shape[0] != want_k || shape[1] != want_n {
                return Err(BackendError::OperationFailed(format!(
                    "V4 streamed expert {e} {what} shape {shape:?} != [{want_k}, {want_n}]"
                )));
            }
        }
        LayerView::qmat_raw(
            self.kernels,
            self.stream,
            &g_data.slice(..),
            g_dt,
            &self.s.fnorm.slice(..hidden),
            &mut self.s.inter.slice_mut(..inter),
            gk,
            gn,
            "gate",
        )?;
        LayerView::qmat_raw(
            self.kernels,
            self.stream,
            &u_data.slice(..),
            u_dt,
            &self.s.fnorm.slice(..hidden),
            &mut self.s.eout.slice_mut(..inter),
            gk,
            gn,
            "up",
        )?;
        LayerView::swiglu(
            self.stream,
            self.kernels,
            &self.s.inter.slice(..inter),
            &self.s.eout.slice(..inter),
            &mut self.s.sw.slice_mut(..inter),
            &mut self.s.act.slice_mut(..inter),
            inter,
            ex.swiglu_limit,
        )?;
        LayerView::qmat_raw(
            self.kernels,
            self.stream,
            &d_data.slice(..),
            d_dt,
            &self.s.sw.slice(..inter),
            &mut self.s.tmp.slice_mut(..hidden),
            inter,
            hidden,
            "down",
        )?;
        LayerView::scaled_add(
            self.stream,
            self.kernels,
            &mut self.s.accum.slice_mut(..hidden),
            &self.s.tmp.slice(..hidden),
            w,
            hidden,
        )
    }

    /// MoE forward for one token: host routing, shared expert, routed
    /// experts (resident named weights or streamed fetch+upload temps),
    /// weighted accumulation. `f_host` is the downloaded normed input;
    /// `f_dev` is its device copy (expert matmuls read it). Returns the
    /// host output vector for the HC write side.
    fn moe_forward(
        &mut self,
        pfx: &str,
        token: u32,
        layer_idx: usize,
        f_host: &[f32],
        inter: usize,
        store: &Option<Arc<crate::model::streaming::ExpertStore>>,
    ) -> BackendResult<Vec<f32>> {
        let hidden = self.hidden;
        let n_exp = self.num_experts;
        let top_k = self.top_k;
        let norm_topk = self.norm_topk;
        let route_scale = self.route_scale;
        let vocab = self.vocab;
        let (idx, weights) = {
            let l = &self.layer;
            LayerView::route_host(
                f_host,
                &l.router,
                n_exp,
                top_k,
                norm_topk,
                l.routing_bias.as_deref(),
                l.tid2eid.as_deref(),
                vocab,
                token,
                route_scale,
            )?
        };
        // Zero the accumulator.
        LayerView::write_row(
            self.stream,
            self.kernels,
            &mut self.s.accum.slice_mut(..hidden),
            &self.s.zero.slice(..hidden),
            hidden,
        )?;
        // Shared expert (always resident, pre-uploaded).
        let slimit = self.layer.swiglu_shared;
        LayerView::mat(
            self.weights,
            self.kernels,
            self.stream,
            &format!("{pfx}.ffn_gate_shexp.weight"),
            &self.s.fnorm.slice(..hidden),
            &mut self.s.inter.slice_mut(..inter),
            hidden,
            inter,
        )?;
        LayerView::mat(
            self.weights,
            self.kernels,
            self.stream,
            &format!("{pfx}.ffn_up_shexp.weight"),
            &self.s.fnorm.slice(..hidden),
            &mut self.s.eout.slice_mut(..inter),
            hidden,
            inter,
        )?;
        LayerView::swiglu(
            self.stream,
            self.kernels,
            &self.s.inter.slice(..inter),
            &self.s.eout.slice(..inter),
            &mut self.s.sw.slice_mut(..inter),
            &mut self.s.act.slice_mut(..inter),
            inter,
            slimit,
        )?;
        LayerView::mat(
            self.weights,
            self.kernels,
            self.stream,
            &format!("{pfx}.ffn_down_shexp.weight"),
            &self.s.sw.slice(..inter),
            &mut self.s.tmp.slice_mut(..hidden),
            inter,
            hidden,
        )?;
        LayerView::write_row(
            self.stream,
            self.kernels,
            &mut self.s.accum.slice_mut(..hidden),
            &self.s.tmp.slice(..hidden),
            hidden,
        )?;
        // Routed experts.
        let rlimit = self.layer.swiglu_routed;
        match store {
            Some(store) => {
                // VRAM-resident experts first: no RAM-store fetch, no
                // upload (their routing heat is still recorded). The rest
                // are requested from the store at once, so their reads run
                // in parallel, and each is uploaded into the VRAM cache the
                // moment it lands. Every expert is computed as soon as it AND
                // every expert before it in selection order are available,
                // and folded into `accum` in selection order exactly as
                // before, so the sum is bit-identical; only the waiting
                // overlaps.
                // Reused scratch, put back once every expert is computed (an
                // error return just leaves a fresh empty one for next time).
                let mut scratch = std::mem::take(self.routed);
                let RoutedScratch {
                    pending,
                    missing,
                    vram_hits,
                    ids,
                } = &mut scratch;
                pending.clear();
                pending.resize(idx.len(), None);
                missing.clear();
                vram_hits.clear();
                for (pos, &e) in idx.iter().enumerate() {
                    match self.vram.lookup((layer_idx, e)) {
                        Some(h) => {
                            pending[pos] = Some(h);
                            vram_hits.push(e);
                        }
                        None => missing.push(pos),
                    }
                }
                store.record_routed(layer_idx, vram_hits, false);
                let mut next = 0usize;
                self.drain_ready_experts(&idx, &weights, pending, &mut next, hidden, inter)?;
                if !missing.is_empty() {
                    ids.clear();
                    ids.extend(missing.iter().map(|&p| idx[p]));
                    store
                        .get_many_each(layer_idx, ids, false, &mut |i, c| {
                            let pos = missing[i];
                            let mut uploader = V4ExpertUploader {
                                stream: self.stream,
                            };
                            let h = self
                                .vram
                                .get_or_upload((layer_idx, idx[pos]), &c.expert, &mut uploader)
                                .map_err(|e| format!("V4 vram cache: {e}"))?;
                            pending[pos] = Some(h);
                            self.drain_ready_experts(
                                &idx, &weights, pending, &mut next, hidden, inter,
                            )
                            .map_err(|e| e.to_string())
                        })
                        .map_err(|e| {
                            BackendError::OperationFailed(format!("V4 expert fetch: {e}"))
                        })?;
                }
                // Drop any handle left uncomputed (only on the error below),
                // so the scratch never keeps an evicted expert's VRAM alive.
                scratch.pending.clear();
                *self.routed = scratch;
                if next != idx.len() {
                    return Err(BackendError::OperationFailed(format!(
                        "V4 routed experts: computed {next} of {}",
                        idx.len()
                    )));
                }
            }
            None => {
                for (&e, &w) in idx.iter().zip(weights.iter()) {
                    let gn = format!("{pfx}.ffn_gate_exps.{e}.weight");
                    let un = format!("{pfx}.ffn_up_exps.{e}.weight");
                    let dn = format!("{pfx}.ffn_down_exps.{e}.weight");
                    LayerView::mat(
                        self.weights,
                        self.kernels,
                        self.stream,
                        &gn,
                        &self.s.fnorm.slice(..hidden),
                        &mut self.s.inter.slice_mut(..inter),
                        hidden,
                        inter,
                    )?;
                    LayerView::mat(
                        self.weights,
                        self.kernels,
                        self.stream,
                        &un,
                        &self.s.fnorm.slice(..hidden),
                        &mut self.s.eout.slice_mut(..inter),
                        hidden,
                        inter,
                    )?;
                    LayerView::swiglu(
                        self.stream,
                        self.kernels,
                        &self.s.inter.slice(..inter),
                        &self.s.eout.slice(..inter),
                        &mut self.s.sw.slice_mut(..inter),
                        &mut self.s.act.slice_mut(..inter),
                        inter,
                        rlimit,
                    )?;
                    LayerView::mat(
                        self.weights,
                        self.kernels,
                        self.stream,
                        &dn,
                        &self.s.sw.slice(..inter),
                        &mut self.s.tmp.slice_mut(..hidden),
                        inter,
                        hidden,
                    )?;
                    LayerView::scaled_add(
                        self.stream,
                        self.kernels,
                        &mut self.s.accum.slice_mut(..hidden),
                        &self.s.tmp.slice(..hidden),
                        w,
                        hidden,
                    )?;
                }
            }
        }
        dtoh(self.stream, &self.s.accum.slice(..hidden))
    }
}

impl V4GpuInference {
    /// One transformer layer for one token at `pos`: HC-mixed attention
    /// then HC-mixed MoE, streams staying resident except for the HC
    /// mix/unmix transfers (64KB per sub-block through tested host code).
    fn forward_layer(&mut self, li: usize, token: u32, pos: usize) -> BackendResult<()> {
        let pfx = format!("blk.{li}");
        let hidden = self.hidden;
        let eps = self.config.norm_eps;
        let inter = self.config.expert_intermediate_size;
        let store = self.expert_store.clone();
        let mut view = LayerView {
            stream: &self.stream,
            vram: &mut self.vram_cache,
            kernels: &self.kernels,
            weights: &self.weights,
            layer: &mut self.layers[li],
            s: &mut self.scratch,
            routed: &mut self.routed_scratch,
            ones: &self.ones,
            norm_eps: eps,
            hidden,
            num_experts: self.config.num_experts,
            top_k: self.config.num_experts_per_token,
            norm_topk: self.config.deepseek_moe.norm_topk_prob,
            route_scale: self.config.deepseek_moe.routed_scaling_factor,
            vocab: self.vocab,
            hc_mult: self.hc_mult,
        };
        // ---- Attention sub-block: download streams, host HC mix ----
        let streams_h = dtoh(view.stream, &view.s.streams.slice(..view.hc_mult * hidden))?;
        let (attn_in, attn_coeffs) = LayerView::hc_read(&view.layer.hc_attn, &streams_h)?;
        let d_in = htod(view.stream, &attn_in, "attn in")?;
        // norm -> Q/KV/O on device.
        let norm_w = view
            .weights
            .get(&format!("{pfx}.attn_norm.weight"))
            .ok_or_else(|| BackendError::OperationFailed(format!("{pfx}.attn_norm missing")))?;
        LayerView::rms(
            view.stream,
            view.kernels,
            &d_in.slice(..),
            &norm_w.data.slice(..),
            &mut view.s.h.slice_mut(..hidden),
            eps,
            hidden,
        )?;
        let (heads, hd, win, rope_dim, o_groups) = {
            let l = &*view.layer;
            (l.heads, l.head_dim, l.window, l.rope_dim, l.groups.len())
        };
        let q_lora = view.layer.q_lora_rank;
        // Q path.
        LayerView::mat(
            view.weights,
            view.kernels,
            view.stream,
            &format!("{pfx}.attn_q_a.weight"),
            &view.s.h.slice(..hidden),
            &mut view.s.qlow.slice_mut(..q_lora),
            hidden,
            q_lora,
        )?;
        {
            let nqw = view
                .weights
                .get(&format!("{pfx}.attn_q_a_norm.weight"))
                .ok_or_else(|| {
                    BackendError::OperationFailed(format!("{pfx}.attn_q_a_norm missing"))
                })?;
            LayerView::rms(
                view.stream,
                view.kernels,
                &view.s.qlow.slice(..q_lora),
                &nqw.data.slice(..),
                &mut view.s.qr.slice_mut(..q_lora),
                eps,
                q_lora,
            )?;
        }
        LayerView::mat(
            view.weights,
            view.kernels,
            view.stream,
            &format!("{pfx}.attn_q_b.weight"),
            &view.s.qr.slice(..q_lora),
            &mut view.s.q.slice_mut(..heads * hd),
            q_lora,
            heads * hd,
        )?;
        LayerView::q_norm(
            view.stream,
            view.kernels,
            &mut view.s.q.slice_mut(..heads * hd),
            &view.ones.slice(..),
            eps,
            heads,
            hd,
        )?;
        LayerView::rope(
            view.stream,
            view.kernels,
            &mut view.s.q.slice_mut(..heads * hd),
            &view.layer.rope.slice(..),
            heads,
            hd,
            rope_dim,
            pos,
            false,
        )?;
        // KV path (shared compressed vector).
        LayerView::mat(
            view.weights,
            view.kernels,
            view.stream,
            &format!("{pfx}.attn_kv.weight"),
            &view.s.h.slice(..hidden),
            &mut view.s.kv.slice_mut(..hd),
            hidden,
            hd,
        )?;
        {
            let nkw = view
                .weights
                .get(&format!("{pfx}.attn_kv_a_norm.weight"))
                .ok_or_else(|| {
                    BackendError::OperationFailed(format!("{pfx}.attn_kv_a_norm missing"))
                })?;
            LayerView::rms(
                view.stream,
                view.kernels,
                &view.s.kv.slice(..hd),
                &nkw.data.slice(..),
                &mut view.s.tmp.slice_mut(..hd),
                eps,
                hd,
            )?;
        }
        LayerView::rope(
            view.stream,
            view.kernels,
            &mut view.s.tmp.slice_mut(..hd),
            &view.layer.rope.slice(..),
            1,
            hd,
            rope_dim,
            pos,
            false,
        )?;
        // Ring write + validity bump.
        let slot = pos % win;
        LayerView::write_row(
            view.stream,
            view.kernels,
            &mut view.layer.ring.slice_mut(slot * hd..(slot + 1) * hd),
            &view.s.tmp.slice(..hd),
            hd,
        )?;
        view.layer.len += 1;
        // Compressor step (CSA/HCA layers): file pooled vectors.
        let ratio = view.layer.ratio;
        if ratio != 0
            && let Some((cslot, v)) = view.comp_step(&pfx, false, pos)?
        {
            if cslot != view.layer.comp_len {
                return Err(BackendError::OperationFailed(format!(
                    "V4 pooled slot {cslot} != comp_len {}",
                    view.layer.comp_len
                )));
            }
            let comp = &view.layer.comp;
            if cslot >= comp.len() / hd.max(1) && hd > 0 {
                return Err(BackendError::OperationFailed(format!(
                    "V4 pooled slot {cslot} exceeds comp rows"
                )));
            }
            let d_v = htod(view.stream, &v, "pooled")?;
            LayerView::write_row(
                view.stream,
                view.kernels,
                &mut view.layer.comp.slice_mut(cslot * hd..(cslot + 1) * hd),
                &d_v.slice(..hd),
                hd,
            )?;
            view.layer.comp_len += 1;
        }
        // Selection: window slots oldest->newest + compressed slots.
        let valid = view.layer.len.min(win);
        let newest = pos % win;
        let mut win_slots = Vec::with_capacity(valid);
        for i in 0..valid {
            win_slots.push((newest + win - valid + 1 + i) % win);
        }
        let comp_slots: Vec<usize> = if ratio == 4 {
            let sel = view.indexer_select(&pfx, pos)?;
            for s in &sel {
                if *s as usize >= view.layer.comp_len {
                    return Err(BackendError::OperationFailed(format!(
                        "V4 indexer selected slot {s} beyond pooled {}",
                        view.layer.comp_len
                    )));
                }
            }
            sel.into_iter().map(|s| s as usize).collect()
        } else if ratio == 128 {
            (0..view.layer.comp_len).collect()
        } else {
            Vec::new()
        };
        // Gather keys: window part + comp part (two contiguous writes).
        let w = win_slots.len();
        let c = comp_slots.len();
        let n_keys = w + c;
        let win_idx: Vec<i32> = win_slots.iter().map(|&s| s as i32).collect();
        let d_win_idx = htod_i32(view.stream, &win_idx, "win idx")?;
        LayerView::gather_rows(
            view.stream,
            view.kernels,
            &view.layer.ring.slice(..),
            &d_win_idx.slice(..),
            &mut view.s.keys.slice_mut(..w * hd),
            0,
            hd,
            hd,
            w,
        )?;
        if c > 0 {
            let comp_idx: Vec<i32> = comp_slots.iter().map(|&s| s as i32).collect();
            let d_comp_idx = htod_i32(view.stream, &comp_idx, "comp idx")?;
            LayerView::gather_rows(
                view.stream,
                view.kernels,
                &view.layer.comp.slice(..),
                &d_comp_idx.slice(..),
                &mut view.s.keys.slice_mut(w * hd..(w + c) * hd),
                0,
                hd,
                hd,
                c,
            )?;
        }
        // Scores + weighted softmax with sinks.
        crate::launch_kernel!(
            view.stream,
            view.kernels.v4_scores,
            launch_config_1d(heads * n_keys, 256),
            &view.s.q.slice(..heads * hd),
            &view.s.keys.slice(..n_keys * hd),
            &mut view.s.scores.slice_mut(..heads * n_keys),
            &((hd as f32).powf(-0.5)),
            &(heads as i32),
            &(hd as i32),
            &(n_keys as i32)
        )
        .map_err(|e| BackendError::OperationFailed(format!("V4 scores: {e}")))?;
        {
            let attn_cfg = LaunchConfig {
                grid_dim: (heads as u32, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 256 * 4,
            };
            crate::launch_kernel!(
                view.stream,
                view.kernels.v4_attn_weighted,
                attn_cfg,
                &view.s.scores.slice(..heads * n_keys),
                &view.s.keys.slice(..n_keys * hd),
                &view.layer.sinks,
                &mut view.s.o.slice_mut(..heads * hd),
                &(heads as i32),
                &(hd as i32),
                &(n_keys as i32)
            )
            .map_err(|e| BackendError::OperationFailed(format!("V4 attn: {e}")))?;
        }
        // Derotate + grouped-O + output projection.
        LayerView::rope(
            view.stream,
            view.kernels,
            &mut view.s.o.slice_mut(..heads * hd),
            &view.layer.rope.slice(..),
            heads,
            hd,
            rope_dim,
            pos,
            true,
        )?;
        for g in 0..o_groups {
            view.grouped_o(g)?;
        }
        LayerView::mat(
            view.weights,
            view.kernels,
            view.stream,
            &format!("{pfx}.attn_output_b.weight"),
            &view.s.olow.slice(..o_groups * view.layer.o_lora_rank),
            &mut view.s.tmp.slice_mut(..hidden),
            o_groups * view.layer.o_lora_rank,
            hidden,
        )?;
        let attn_out = dtoh(view.stream, &view.s.tmp.slice(..hidden))?;
        // HC write-back + stream upload.
        let streams_next =
            LayerView::hc_write(&view.layer.hc_attn, &streams_h, &attn_out, &attn_coeffs)?;
        view.stream
            .memcpy_htod(
                &streams_next,
                &mut view.s.streams.slice_mut(..hidden * view.hc_mult),
            )
            .map_err(|e| BackendError::OperationFailed(format!("V4 streams up: {e}")))?;
        // ---- FFN sub-block ----
        let (ffn_in, ffn_coeffs) = LayerView::hc_read(&view.layer.hc_ffn, &streams_next)?;
        let d_ffn = htod(view.stream, &ffn_in, "ffn in")?;
        {
            let norm_w = view
                .weights
                .get(&format!("{pfx}.ffn_norm.weight"))
                .ok_or_else(|| BackendError::OperationFailed(format!("{pfx}.ffn_norm missing")))?;
            LayerView::rms(
                view.stream,
                view.kernels,
                &d_ffn.slice(..),
                &norm_w.data.slice(..),
                &mut view.s.fnorm.slice_mut(..hidden),
                eps,
                hidden,
            )?;
        }
        let f_host = dtoh(view.stream, &view.s.fnorm.slice(..hidden))?;
        let moe_out = view.moe_forward(&pfx, token, li, &f_host, inter, &store)?;
        let streams_ffn =
            LayerView::hc_write(&view.layer.hc_ffn, &streams_next, &moe_out, &ffn_coeffs)?;
        view.stream
            .memcpy_htod(
                &streams_ffn,
                &mut view.s.streams.slice_mut(..hidden * view.hc_mult),
            )
            .map_err(|e| BackendError::OperationFailed(format!("V4 streams up: {e}")))?;
        Ok(())
    }

    /// Final head + norm + logits for the last token's streams.
    fn finish_logits(&mut self) -> BackendResult<Vec<f32>> {
        let hidden = self.hidden;
        let vocab = self.vocab;
        let eps = self.config.norm_eps;
        let streams = dtoh(&self.stream, &self.scratch.streams.slice(..))?;
        let head_vec = self
            .hc_head
            .forward(&streams)
            .map_err(|e| BackendError::OperationFailed(format!("V4 hc head: {e}")))?;
        let d_head = htod(&self.stream, &head_vec, "head")?;
        let norm_w = self
            .weights
            .get("output_norm.weight")
            .ok_or_else(|| BackendError::OperationFailed("V4 output_norm missing".into()))?;
        // Norm into tmp (hidden), then lm_head into logits.
        LayerView::rms(
            &self.stream,
            &self.kernels,
            &d_head.slice(..),
            &norm_w.data.slice(..),
            &mut self.scratch.tmp.slice_mut(..hidden),
            eps,
            hidden,
        )?;
        LayerView::mat(
            &self.weights,
            &self.kernels,
            &self.stream,
            "output.weight",
            &self.scratch.tmp.slice(..hidden),
            &mut self.scratch.logits.slice_mut(..vocab),
            hidden,
            vocab,
        )?;
        let logits = dtoh(&self.stream, &self.scratch.logits.slice(..vocab))?;
        // Match the CPU path's designated chokepoint: corrupt weights or a
        // bad kernel must fail here, not surface as non-finite sampling.
        if logits.iter().any(|v| !v.is_finite()) {
            return Err(BackendError::OperationFailed(
                "V4 logits non-finite (corrupt weights?)".into(),
            ));
        }
        self.pos += 1;
        Ok(logits)
    }

    /// Run one token through every layer at the current position, leaving
    /// the final streams resident. Embed + expand on the host (16KB).
    fn run_token(&mut self, token: u32) -> BackendResult<()> {
        if let Some(e) = &self.reset_error {
            return Err(BackendError::OperationFailed(e.clone()));
        }
        if self.pos >= self.max_seq {
            return Err(BackendError::OperationFailed(format!(
                "V4 context length exceeded (pos {} >= max {})",
                self.pos, self.max_seq
            )));
        }
        if (token as usize) >= self.vocab {
            return Err(BackendError::InvalidArgument(format!(
                "V4 token {token} >= vocab {}",
                self.vocab
            )));
        }
        let row = token as usize * self.hidden;
        let end = row.checked_add(self.hidden).ok_or_else(|| {
            BackendError::InvalidArgument(format!("V4 token {token} row offset overflow"))
        })?;
        if end > self.token_embd.len() {
            return Err(BackendError::InvalidArgument(format!(
                "V4 token {token} row {row}..{end} exceeds embedding table {}",
                self.token_embd.len()
            )));
        }
        let emb = &self.token_embd[row..end];
        let mut streams = Vec::with_capacity(self.hc_mult * self.hidden);
        for _ in 0..self.hc_mult {
            streams.extend_from_slice(emb);
        }
        self.stream
            .memcpy_htod(
                &streams,
                &mut self.scratch.streams.slice_mut(..streams.len()),
            )
            .map_err(|e| BackendError::OperationFailed(format!("V4 streams init: {e}")))?;
        let n_layers = self.layers.len();
        for li in 0..n_layers {
            self.forward_layer(li, token, self.pos)?;
        }
        Ok(())
    }

    /// Reset all dynamic state for a new sequence: re-allocate rings,
    /// compressed regions and compressor states (zero / -inf seeded),
    /// clear host counters. Two-phase (allocate everything, then swap)
    /// so an allocation failure cannot leave half-reset layers behind.
    fn reset_buffers(&mut self) -> BackendResult<()> {
        if std::mem::take(&mut self.fail_next_reset_alloc) {
            return Err(BackendError::AllocationFailed(
                "injected V4 reset allocation failure (test seam)".into(),
            ));
        }
        struct Fresh {
            ring: CudaSlice<f32>,
            comp: CudaSlice<f32>,
            kv_state: Option<CudaSlice<f32>>,
            sc_state: Option<CudaSlice<f32>>,
            idx_cache: Option<CudaSlice<f32>>,
            idx_kv: Option<CudaSlice<f32>>,
            idx_sc: Option<CudaSlice<f32>>,
        }
        let mut fresh = Vec::with_capacity(self.layers.len());
        for layer in self.layers.iter() {
            let win = layer.window;
            let hd = layer.head_dim;
            let ring = alloc_f32(&self.stream, win * hd, "ring")?;
            let comp = alloc_f32(&self.stream, layer.comp_slots * hd, "comp")?;
            let comp_n = comp_state_len(layer.ratio, layer.wide)?;
            let (kv_state, sc_state) = if comp_n == 0 {
                (None, None)
            } else {
                let neg: Vec<f32> = vec![f32::NEG_INFINITY; comp_n];
                (
                    Some(alloc_f32(&self.stream, comp_n, "kv_state")?),
                    Some(htod(&self.stream, &neg, "sc_state")?),
                )
            };
            let (idx_n, idx_cache_n) =
                idx_state_lens(layer.ratio, layer.index_head_dim, layer.comp_slots)?;
            let (idx_cache, idx_kv, idx_sc) = if idx_n == 0 {
                (None, None, None)
            } else {
                let neg: Vec<f32> = vec![f32::NEG_INFINITY; idx_n];
                (
                    Some(alloc_f32(&self.stream, idx_cache_n, "idx_cache")?),
                    Some(alloc_f32(&self.stream, idx_n, "idx_kv")?),
                    Some(htod(&self.stream, &neg, "idx_sc")?),
                )
            };
            fresh.push(Fresh {
                ring,
                comp,
                kv_state,
                sc_state,
                idx_cache,
                idx_kv,
                idx_sc,
            });
        }
        for (layer, f) in self.layers.iter_mut().zip(fresh) {
            layer.ring = f.ring;
            layer.comp = f.comp;
            layer.kv_state = f.kv_state;
            layer.sc_state = f.sc_state;
            layer.idx_cache = f.idx_cache;
            layer.idx_kv = f.idx_kv;
            layer.idx_sc = f.idx_sc;
            layer.len = 0;
            layer.comp_len = 0;
        }
        self.pos = 0;
        Ok(())
    }
}

impl V4GpuInference {
    /// Re-derive a default expert budget from the VRAM free now (counting
    /// what the cache holds as its own). A no-op without streaming, for an
    /// explicit budget, or while released.
    ///
    /// Waits for the stream first: frees are stream-ordered (the old state
    /// set a reset just dropped, experts evicted by the last token), and are
    /// not counted as free until they have run. One more sequence's state
    /// ([`sequence_state_bytes`]) is held back from the free figure.
    fn rederive_expert_vram_budget(&mut self) {
        if self.expert_store.is_none() {
            return;
        }
        if let Err(e) = self.stream.synchronize() {
            tracing::warn!("V4 sync before re-deriving the expert budget failed: {e}");
            return;
        }
        let free = super::vram_uploader::free_device_memory(&self.ctx)
            .map(|f| f.saturating_sub(self.reset_reserve));
        self.vram_cache.rederive_budget(free);
    }

    /// Test seam: the next reset's state allocation fails as if VRAM were
    /// exhausted, exercising `reset`'s evict-and-retry.
    #[doc(hidden)]
    pub fn fail_next_reset_alloc(&mut self) {
        self.fail_next_reset_alloc = true;
    }

    /// Current byte budget of the streamed-expert VRAM cache.
    #[doc(hidden)]
    pub fn expert_vram_budget(&self) -> u64 {
        self.vram_cache.budget()
    }
}

impl GpuInference for V4GpuInference {
    /// The streamed-expert VRAM cache's counters (`None` when not
    /// streaming: there is no cache traffic to report).
    fn vram_cache_stats(&self) -> Option<crate::model::streaming::VramCacheStats> {
        self.expert_store.as_ref().map(|_| self.vram_cache.stats())
    }

    fn restore_device_caches(&mut self) -> BackendResult<()> {
        self.vram_cache.restore();
        // Frees are stream-ordered, possibly on another engine's streams
        // (e.g. the model this one replaced): wait for every stream in the
        // context, so the free-memory figure the budget is derived from
        // counts them.
        self.stream
            .context()
            .synchronize()
            .map_err(|e| BackendError::OperationFailed(format!("context sync: {e}")))?;
        self.rederive_expert_vram_budget();
        Ok(())
    }

    fn release_device_caches(&mut self) -> BackendResult<u64> {
        let before = self.vram_cache.stats().resident_bytes;
        let mut uploader = V4ExpertUploader {
            stream: &self.stream,
        };
        self.vram_cache.release(&mut uploader);
        let freed = before.saturating_sub(self.vram_cache.stats().resident_bytes);
        self.stream
            .synchronize()
            .map_err(|e| BackendError::OperationFailed(format!("V4 sync: {e}")))?;
        Ok(freed)
    }

    fn forward(&mut self, token_id: u32) -> BackendResult<Vec<f32>> {
        self.run_token(token_id)?;
        self.finish_logits()
    }

    fn prefill_token(&mut self, token_id: u32) -> BackendResult<()> {
        self.run_token(token_id)?;
        self.pos += 1;
        Ok(())
    }

    fn reset(&mut self) {
        // Two-phase swap inside `reset_buffers` keeps layers consistent;
        // if re-allocation itself fails, record the real cause and poison
        // the position so the next token fails loudly instead of decoding
        // on stale caches (and without mislabeling it a context error).
        self.reset_error = None;
        let mut result = self.reset_buffers();
        // The VRAM expert cache may hold the memory the new state set needs
        // (it is allocated before the old one is freed). Give the cache's
        // LRU tier back — its experts re-upload on demand — and retry once
        // before poisoning the engine.
        if matches!(result, Err(BackendError::AllocationFailed(_))) && self.expert_store.is_some() {
            tracing::warn!("V4 reset could not allocate; evicting cached experts and retrying");
            let mut uploader = V4ExpertUploader {
                stream: &self.stream,
            };
            self.vram_cache.evict_all_lru(&mut uploader);
            result = self
                .stream
                .synchronize()
                .map_err(|e| BackendError::OperationFailed(format!("V4 sync: {e}")))
                .and_then(|()| self.reset_buffers());
        }
        if let Err(e) = result {
            tracing::error!("V4 reset failed: {e}; poisoning engine");
            self.reset_error = Some(format!("V4 reset failed: {e}"));
            self.pos = self.max_seq;
        }
        // A new sequence: size a default expert budget to the VRAM free now.
        self.rederive_expert_vram_budget();
    }

    fn position(&self) -> usize {
        self.pos
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::deepseek_v4::build_deepseek_v4_model;
    use crate::model::streaming::{CacheMode, StreamingConfig};
    use crate::model::{ModelLoader, ModelSource};

    struct Decoded {
        tokens: Vec<u32>,
        logits: Vec<Vec<f32>>,
        store: crate::model::streaming::StoreStats,
        vram: crate::model::streaming::VramCacheStats,
        heat: f32,
        engine: V4GpuInference,
    }

    /// Greedy-decode 8 tokens from token 1 on `engine` as it stands.
    fn greedy(engine: &mut V4GpuInference) -> (Vec<u32>, Vec<Vec<f32>>) {
        let (mut tokens, mut logits) = (Vec::new(), Vec::new());
        let mut next = 1u32;
        for _ in 0..8 {
            let l = engine.forward(next).unwrap();
            next = l
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0 as u32;
            tokens.push(next);
            logits.push(l);
        }
        (tokens, logits)
    }

    /// Greedy-decode the MXFP4-expert V4 fixture on the fused engine. `None` = no CUDA
    /// device (skip) unless `LLAMA_RS_REQUIRE_CUDA=1`.
    fn decode(path: &std::path::Path, streamed: bool, vram: Option<u64>) -> Option<Decoded> {
        let mut loader = ModelLoader::load(path).unwrap();
        if streamed {
            loader.set_streaming(StreamingConfig {
                enabled: true,
                cache: CacheMode::Lru,
                budget_bytes: Some(1 << 20),
                repin: 1, // record routing heat
                ..Default::default()
            });
        }
        let store = loader.expert_store();
        let model = build_deepseek_v4_model(&loader).unwrap();
        let mut engine =
            match V4GpuInference::from_v4_model_with_vram_budget(&model, 64, store.clone(), vram) {
                Ok(e) => e,
                Err(e) => {
                    assert!(
                        std::env::var("LLAMA_RS_REQUIRE_CUDA").ok().as_deref() != Some("1"),
                        "LLAMA_RS_REQUIRE_CUDA=1 but the V4 fused engine failed: {e}"
                    );
                    eprintln!("skipping: no usable CUDA device ({e})");
                    return None;
                }
            };
        let (tokens, logits) = greedy(&mut engine);
        Some(Decoded {
            tokens,
            logits,
            heat: store
                .as_ref()
                .map_or(0.0, |s| s.heat_snapshot().iter().map(|(_, h)| h).sum()),
            store: store.map(|s| s.stats()).unwrap_or_default(),
            vram: engine.vram_cache_stats().unwrap_or_default(),
            engine,
        })
    }

    fn max_rel_diff(a: &[Vec<f32>], b: &[Vec<f32>]) -> f32 {
        a.iter()
            .flatten()
            .zip(b.iter().flatten())
            .map(|(x, y)| (x - y).abs() / x.abs().max(y.abs()).max(1e-3))
            .fold(0.0f32, f32::max)
    }

    /// Streaming the routed experts on the fused V4 engine decodes exactly
    /// like the resident engine — with a roomy VRAM budget and with one
    /// that evicts on nearly every upload.
    #[test]
    fn streamed_v4_gpu_matches_resident() {
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("v4mx.gguf");
        crate::model::deepseek_v4::test_fixtures::write_tiny_v4_mxfp4_gguf(&path);
        let Some(resident) = decode(&path, false, None) else {
            return;
        };
        for vram in [64 << 20, 1] {
            let streamed = decode(&path, true, Some(vram)).unwrap();
            assert!(streamed.vram.uploads > 0, "streaming never engaged");
            if vram == 1 {
                assert!(
                    streamed.vram.evictions > 0,
                    "the 1-byte budget never evicted: {:?}",
                    streamed.vram
                );
            }
            assert_eq!(resident.tokens, streamed.tokens, "vram budget {vram}");
            let d = max_rel_diff(&resident.logits, &streamed.logits);
            assert!(d < 1e-4, "vram budget {vram}: logits differ by {d}");
        }
    }

    /// A routed expert already in VRAM is used from there: the RAM store is
    /// consulted exactly once per VRAM miss, and the decode reuses VRAM.
    #[test]
    fn v4_vram_resident_experts_skip_the_ram_store() {
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("v4mx.gguf");
        crate::model::deepseek_v4::test_fixtures::write_tiny_v4_mxfp4_gguf(&path);
        let Some(r) = decode(&path, true, Some(64 << 20)) else {
            return;
        };
        assert!(
            r.vram.hits > 0,
            "the decode never reused a VRAM expert: {:?}",
            r.vram
        );
        assert_eq!(
            r.store.hits + r.store.misses,
            r.vram.misses,
            "store {:?} vram {:?}",
            r.store,
            r.vram
        );
        // VRAM hits still feed routing heat (`record_routed`): heat counts
        // every routed access, not only the store-served misses.
        assert_eq!(r.heat, (r.vram.hits + r.vram.misses) as f32, "{:?}", r.vram);
    }

    /// `release_device_caches` frees the streamed-expert cache and holds it
    /// at a zero budget — a new sequence does not re-grow it — while decoding
    /// is unchanged; `restore_device_caches` re-derives the default budget.
    #[test]
    fn v4_release_and_restore_device_caches() {
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("v4mx.gguf");
        crate::model::deepseek_v4::test_fixtures::write_tiny_v4_mxfp4_gguf(&path);
        let Some(mut r) = decode(&path, true, None) else {
            return;
        };
        let engine = &mut r.engine;
        assert!(r.vram.resident_bytes > 0, "{:?}", r.vram);
        engine.release_device_caches().unwrap();
        assert_eq!(engine.vram_cache_stats().unwrap().resident_bytes, 0);
        engine.reset();
        assert_eq!(
            engine.expert_vram_budget(),
            0,
            "a new sequence kept it released"
        );
        let (tokens, _) = greedy(engine);
        assert_eq!(tokens, r.tokens, "decoding is unchanged while released");
        engine.restore_device_caches().unwrap();
        assert!(
            engine.expert_vram_budget() > 0,
            "restoring re-derived the default budget from free VRAM"
        );
    }

    /// A reset whose state allocation fails while the expert cache holds
    /// VRAM gives the cache's LRU tier back and retries, instead of
    /// poisoning the engine for good: the next sequence decodes as before.
    #[test]
    fn v4_reset_allocation_failure_evicts_experts_and_retries() {
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("v4mx.gguf");
        crate::model::deepseek_v4::test_fixtures::write_tiny_v4_mxfp4_gguf(&path);
        let Some(mut r) = decode(&path, true, Some(64 << 20)) else {
            return;
        };
        let engine = &mut r.engine;
        let before = engine.vram_cache_stats().unwrap();
        assert!(before.resident_bytes > 0, "{before:?}");
        engine.fail_next_reset_alloc();
        engine.reset();
        let after = engine.vram_cache_stats().unwrap();
        assert!(
            after.evictions > before.evictions,
            "nothing evicted: {after:?}"
        );
        assert_eq!(after.resident_bytes, 0, "the LRU tier was given back");
        assert_eq!(engine.position(), 0, "the engine was not poisoned");
        let (tokens, _) = greedy(engine);
        assert_eq!(tokens, r.tokens, "the next sequence decodes as before");
    }
}
