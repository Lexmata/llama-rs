//! DeepSeek-V4.1 scaffold: model, layers, cache, and builder.
//!
//! Plan 2 builds the CPU forward path in stages. This module owns the weight
//! inventory and shape validation; the math lands later:
//! - Task 3: CSA2 attention (compressor, indexer, shared runtime, grouped-O)
//!   built from the raw attention tensors stored on [`DeepSeekV41Layer`].
//! - Task 4: MoE routing + `ExpertExecutor` over the stored expert tensors.
//! - Task 5: hyper-connection blocks, `Model::forward`, engine dispatch.
//!
//! Tensor names are the `deepseek4` GGUF namespace (V4.1 reuses the arch
//! string), pinned against the real apetersson MixedQ2 inventory (1038
//! tensors): per layer `attn_norm`, `attn_q_a`, `attn_q_a_norm`, `attn_q_b`,
//! `attn_kv`, `attn_kv_a_norm`, `attn_sinks`, `attn_output_a`, `attn_output_b`,
//! `attn_compressor_{kv,gate,norm}` (kv_source layers only; `gate` only on
//! ratio-2 compressing layers), `indexer.attn_q_b`, `indexer.proj`
//! (index_source layers only), `indexer.attn_k`, `indexer.k_norm` (layers that
//! are both index- and kv-source), `ffn_norm`, `ffn_gate_inp`, `exp_probs_b`
//! (+`exp_probs_b_vl`), fused `ffn_{gate,up,down}_exps`, shared
//! `ffn_{gate,up,down}_shexp`, `hc_attn_{fn,base,scale}`,
//! `hc_ffn_{fn,base,scale}`; globals `token_embd`,
//! `output_norm`, `output`. There are no `output_hc_*`
//! tensors: the reference collapses the final streams with the last
//! `hc_pre` mix, then norm + head (Task 5).
//!
//! Two config gaps the builder closes from the checkpoint itself, because
//! the generic loader leaves them at their defaults on a V41 arch
//! (`Architecture::uses_mla` is false, and `parse_v4_mhc` only runs for
//! V4): the Q-LoRA rank is derived from `attn_q_a` and cross-checked
//! against `attn_q_b` / `indexer.attn_q_b`, and the hyper-connection
//! multiplier is solved from the `hc_*_base` length and cross-checked
//! against every layer's `hc_*_fn`.

use std::sync::{Arc, Once};

use crate::backend::Backend;
use crate::model::csa2::{
    Csa2Compressor, Csa2CompressorState, Csa2Indexer, Csa2IndexerConfig, Csa2WindowCache,
    SharedAttentionRuntime, csa2_attend, csa2_grouped_o, csa2_rope_in_place,
};
use crate::model::engram::{AttachedEngram, NgramHashState};
use crate::model::error::{ModelError, ModelResult};
use crate::model::layers::{Linear, RMSNorm};
use crate::model::moe::{ExpertBank, ExpertExecutor, MoeExpert};
use crate::model::rope_yarn::{YarnParams, build_yarn_inv_freq};
use crate::model::{Architecture, InferenceContext, Model, ModelConfig};
use crate::tensor::{DType, Tensor};

/// One V4.1 transformer block: raw weights now, math in Tasks 3-5.
///
/// `#[non_exhaustive]` so Tasks 3-5 can add built attention/MoE/mixer
/// fields without breaking downstream literals; every field below stays
/// `pub` with a stable name.
#[derive(Debug)]
#[non_exhaustive]
pub struct DeepSeekV41Layer {
    /// Input norm over the attention-mixed single stream.
    pub attn_norm: RMSNorm,
    /// Input norm over the FFN-mixed single stream.
    pub ffn_norm: RMSNorm,
    /// This layer's compress schedule entry (`0` dense, `1` Reuse-group,
    /// `2` compressing).
    pub compress_ratio: u32,
    /// Whether this layer owns a compressor (member of `kv_source`).
    pub is_kv_source: bool,
    /// Whether this layer owns an indexer (member of `index_source`).
    pub is_index_source: bool,
    /// Whether this layer takes engram memory (member of
    /// `engram_layer_ids`; identity until tables attach).
    pub is_engram: bool,
    /// Query LoRA down-projection, GGUF `[hidden, q_lora]`.
    pub attn_q_a: Tensor,
    /// Query LoRA up-projection, GGUF `[q_lora, heads * head_dim]`.
    pub attn_q_b: Tensor,
    /// Key/value projection, GGUF `[hidden, head_dim]`.
    pub attn_kv: Tensor,
    /// Per-head attention sinks, `[heads]`.
    pub attn_sinks: Tensor,
    /// Grouped-O down-projection, GGUF `[heads*head_dim/groups,
    /// groups*o_lora]`.
    pub attn_output_a: Tensor,
    /// Grouped-O up-projection, GGUF `[groups*o_lora, hidden]`.
    pub attn_output_b: Tensor,
    /// Query-norm scale, `[q_lora]`.
    pub attn_q_a_norm: Tensor,
    /// KV-norm scale, `[head_dim]`.
    pub attn_kv_a_norm: Tensor,
    /// Compressor KV projection, GGUF `[hidden, head_dim]` (`None` unless
    /// `is_kv_source`).
    pub compressor_kv: Option<Tensor>,
    /// Compressor gate projection, GGUF `[hidden, head_dim]` (`None`
    /// unless `is_kv_source` with ratio 2; ratio-1 Reuse sources pool
    /// without a gate).
    pub compressor_gate: Option<Tensor>,
    /// Compressor norm scale, `[head_dim]` (`None` unless `is_kv_source`).
    pub compressor_norm: Option<Tensor>,
    /// Indexer query projection, GGUF `[q_lora, index_heads*index_dim]`
    /// (`None` unless `is_index_source`).
    pub indexer_q_b: Option<Tensor>,
    /// Indexer score projection, GGUF `[hidden, index_heads]` (`None`
    /// unless `is_index_source`).
    pub indexer_proj: Option<Tensor>,
    /// Indexer key projection, GGUF `[head_dim, index_dim]` (`None` unless
    /// `is_index_source` and `is_kv_source`).
    pub indexer_k: Option<Tensor>,
    /// Indexer key-norm scale, `[index_dim]` (`None` unless
    /// `is_index_source` and `is_kv_source`).
    pub indexer_k_norm: Option<Tensor>,
    /// MoE router, GGUF `[hidden, n_experts]`.
    pub ffn_gate_inp: Tensor,
    /// Routing correction bias, `[n_experts]` (selects, never scales).
    pub exp_probs_b: Tensor,
    /// Image-span routing bias, `[n_experts]`; text-only inference ignores
    /// it (Task 4 wires the text bias; the VL bias stays stored).
    pub exp_probs_b_vl: Option<Tensor>,
    /// Fused routed gate projections, `[hidden, inter, n_experts]`
    /// (`None` when streaming — the bytes stay on disk and experts resolve
    /// through [`Self::expert_bank`] — or in an expert-parallel coordinator
    /// build, whose local range is sliced from GGUF bytes without ever
    /// materializing the fused tensors).
    pub ffn_gate_exps: Option<Tensor>,
    /// Fused routed up projections, `[hidden, inter, n_experts]` (`None`
    /// when streaming or in an expert-parallel coordinator build).
    pub ffn_up_exps: Option<Tensor>,
    /// Fused routed down projections, `[inter, hidden, n_experts]` (`None`
    /// when streaming or in an expert-parallel coordinator build).
    pub ffn_down_exps: Option<Tensor>,
    /// Routed-expert routing handle. `None` on the resident path (experts
    /// split on demand from the fused tensors above); `Some(Streamed)` when
    /// the builder registered per-expert specs with the source's
    /// `ExpertStore` instead of materializing the fused tensors. Shared
    /// expert + dense weights stay resident either way.
    pub expert_bank: Option<ExpertBank>,
    /// Shared-expert gate projection, GGUF `[hidden, inter]`.
    pub ffn_gate_shexp: Tensor,
    /// Shared-expert up projection, GGUF `[hidden, inter]`.
    pub ffn_up_shexp: Tensor,
    /// Shared-expert down projection, GGUF `[inter, hidden]`.
    pub ffn_down_shexp: Tensor,
    /// Attention hyper-connection projection, GGUF
    /// `[mult*hidden, (2+mult)*mult]`.
    pub hc_attn_fn: Tensor,
    /// Attention hyper-connection base, `[(2+mult)*mult]`.
    pub hc_attn_base: Tensor,
    /// Attention hyper-connection scale, `[3]`.
    pub hc_attn_scale: Tensor,
    /// FFN hyper-connection projection, GGUF `[mult*hidden, (2+mult)*mult]`.
    pub hc_ffn_fn: Tensor,
    /// FFN hyper-connection base, `[(2+mult)*mult]`.
    pub hc_ffn_base: Tensor,
    /// FFN hyper-connection scale, `[3]`.
    pub hc_ffn_scale: Tensor,
}

/// Per-sequence attention state: one [`DeepSeekV41LayerCache`] per layer.
///
/// `window_size` / `compress_slots` are the Task 2 sizing contract;
/// Task 5 threads the live buffers through the same entries: the window
/// ring, the compressor decode state, and — on kv_source layers — the
/// layer's OWN compressed-KV and index-key buffers.
///
/// The owned buffers (not one merged store) mirror the reference, where
/// every kv_source layer keeps its own `compress_kv_cache` / `k_cache`
/// and the shared runtime merely points at the most recent source's.
/// V4.1 sources compress at different ratios (2 on layers 2–19, 1 from
/// layer 20), so merged slots would mix token- and group-granularity keys
/// in one vector; per-source buffers keep every consumer on its own
/// source's scheme (the driver resolves which source each layer reads).
///
/// `#[non_exhaustive]` for the same future-extension reason as
/// [`DeepSeekV41Layer`]; all current fields stay `pub`.
#[derive(Debug)]
#[non_exhaustive]
pub struct DeepSeekV41LayerCache {
    /// Sliding-window ring slots (from `attention.sliding_window`).
    pub window_size: usize,
    /// Compressed-KV slots (`0` on dense layers, else
    /// `max_seq_len / ratio + 1`).
    pub compress_slots: usize,
    /// Sliding-window ring of post-RoPE KV vectors (oldest-first reads).
    pub window: Csa2WindowCache,
    /// Compressor decode state (`None` on dense layers, which own no
    /// compressor and never pool).
    pub compressor_state: Option<Csa2CompressorState>,
    /// This layer's OWN compressed-KV history (roped pooled vectors in
    /// slot order; only kv_source layers append — the reference's
    /// per-layer `compress_kv_cache`).
    pub compressed: Vec<Vec<f32>>,
    /// This layer's OWN index-key history (only kv_source layers that
    /// also own an indexer append — the reference's per-layer `k_cache`).
    pub index_keys: Vec<Vec<f32>>,
}

/// Per-sequence V4.1 cache: one entry per layer.
#[derive(Debug)]
#[non_exhaustive]
pub struct DeepSeekV41Cache {
    /// Per-layer caches (window ring + compressor + owned source buffers).
    pub layers: Vec<DeepSeekV41LayerCache>,
    /// Cross-layer shared runtime (selections + candidate mask + the
    /// last-writer compressed mirror; selections are overwritten in layer
    /// order exactly like the reference's pointer swaps).
    pub shared: SharedAttentionRuntime,
    /// Tokens written so far.
    pub seq_len: usize,
    /// Maximum tokens before [`ModelError::ContextLengthExceeded`].
    pub max_seq_len: usize,
    /// Sequence-independent prepared weights (dequanted routers, HC
    /// columns, embedding table), built lazily on the first forward and
    /// kept across `reset()` (which only forgets positions).
    pub(crate) prepared: Option<V41SeqPrep>,
    /// Engram n-gram hash history, sized to `max_seq_len`. Present once
    /// tables attach (lazily, on the first attached forward); `reset()`
    /// zeroes it alongside the positions.
    pub engram_hash: Option<NgramHashState>,
}

impl DeepSeekV41Cache {
    /// Forget all cached positions (start a new sequence). Prepared
    /// weights survive: they depend only on the checkpoint, not the
    /// sequence.
    pub fn reset(&mut self) {
        for layer in &mut self.layers {
            layer.window.reset();
            if let Some(state) = layer.compressor_state.as_mut() {
                state.kv_state.fill(0.0);
                state.score_state.fill(f32::NEG_INFINITY);
            }
            layer.compressed.clear();
            layer.index_keys.clear();
        }
        self.shared.reset();
        self.seq_len = 0;
        if let Some(hash) = self.engram_hash.as_mut() {
            hash.cache.fill(0);
        }
    }
}

/// DeepSeek-V4.1 model: embedding + blocks + final norm and head.
///
/// Hyper-connection blocks thread `hc_mult` residual streams per token;
/// attention uses the previous layer's FFN mix and the FFN uses the
/// current attention's mix (chained `pre_mix`, exactly like the reference
/// `Block.forward`). Engram layers run their block with the engram
/// transform once tables attach ([`Self::attach_engram_tables`]); until
/// then the transform is identity (see [`ENGRAM_FWD_WARNED`]).
#[derive(Debug)]
pub struct DeepSeekV41Model {
    config: ModelConfig,
    architecture: Architecture,
    /// All transformer blocks (for weight upload / inspection).
    pub layers: Vec<DeepSeekV41Layer>,
    /// Token embedding `[vocab, hidden]` (stored as loaded; Task 5
    /// converts for lookup).
    pub token_embd: Tensor,
    /// Final norm over the head-collapsed single stream.
    pub output_norm: RMSNorm,
    /// LM head (`output`).
    pub output_weight: Linear,
    /// Query LoRA rank, derived from `attn_q_a` (the generic loader leaves
    /// `config.mla` inactive on a V41 arch).
    pub q_lora_rank: usize,
    /// Per-head attention dim (`key_length == value_length`).
    pub head_dim: usize,
    /// Hyper-connection multiplier, solved from `hc_*_base`.
    pub hc_mult: usize,
    /// True while any layer takes engram memory AND no tables attached:
    /// those layers run as identity. Flips to false once
    /// [`Self::attach_engram_tables`] succeeds.
    pub engram_stubbed: bool,
    /// Attached engram state (streaming ST tables + per-layer blocks).
    /// `None` until [`Self::attach_engram_tables`] succeeds — the stock
    /// GGUF-only path, where engram layers run as identity.
    pub engram_attached: Option<AttachedEngram>,
    /// Plan-3 expert-parallel state (`None` on the stock single-node
    /// path). Set once at load by [`Self::enable_expert_parallel`].
    #[cfg(feature = "distributed")]
    expert_parallel: Option<V41ExpertParallel>,
}

impl Model for DeepSeekV41Model {
    fn forward(&self, tokens: &[u32], ctx: &mut InferenceContext) -> ModelResult<Tensor> {
        let backend = Arc::clone(&ctx.backend);
        let cache = ctx.v41_cache.as_mut().ok_or_else(|| {
            ModelError::ConfigError(
                "DeepSeekV41Model requires an InferenceContext with a V41 cache \
                 (create it via DeepSeekV41Model::create_context)"
                    .into(),
            )
        })?;
        let logits = self.forward_with_cache(tokens, cache, backend.as_ref())?;
        ctx.position = cache.seq_len;
        Ok(logits)
    }

    fn hidden_states(&self, tokens: &[u32], ctx: &mut InferenceContext) -> ModelResult<Tensor> {
        let backend = Arc::clone(&ctx.backend);
        let cache = ctx.v41_cache.as_mut().ok_or_else(|| {
            ModelError::ConfigError(
                "DeepSeekV41Model requires an InferenceContext with a V41 cache \
                 (create it via DeepSeekV41Model::create_context)"
                    .into(),
            )
        })?;
        let hidden = self.final_hidden_with_cache(tokens, cache, backend.as_ref())?;
        ctx.position = cache.seq_len;
        Ok(hidden)
    }

    fn config(&self) -> &ModelConfig {
        &self.config
    }

    fn architecture(&self) -> Architecture {
        self.architecture
    }

    fn create_context(&self, backend: Arc<dyn Backend>) -> InferenceContext {
        let mut ctx = InferenceContext::new(&self.config, backend);
        match self.create_cache() {
            Ok(cache) => ctx.v41_cache = Some(cache),
            // Unreachable for builder-validated models; degrade to a
            // cache-less context (forward errors loudly) rather than panic.
            Err(e) => tracing::warn!("DeepSeekV41Model::create_context: {e}"),
        }
        ctx
    }
}

impl DeepSeekV41Model {
    /// Per-layer caches sized from the (possibly capped) context length:
    /// `max_seq_len / ratio + 1` compressed slots (dense layers: none),
    /// plus live window rings and compressor decode states.
    pub fn create_cache(&self) -> ModelResult<DeepSeekV41Cache> {
        let max_seq = self.config.max_seq_len;
        let window_size = self.config.sliding_window;
        if window_size == 0 {
            return Err(ModelError::ConfigError(
                "V41 cache needs a nonzero sliding_window".into(),
            ));
        }
        let layers = self
            .layers
            .iter()
            .enumerate()
            .map(|(i, layer)| {
                let ratio = layer.compress_ratio as usize;
                // Dense layers keep no compressed region; the checked
                // division doubles as the zero guard.
                let slots = if ratio == 0 {
                    0
                } else {
                    max_seq.checked_div(ratio).unwrap_or(0) + 1
                };
                let window = Csa2WindowCache::new(window_size, self.head_dim)
                    .map_err(|e| ModelError::ConfigError(format!("V41 layer {i} window: {e}")))?;
                // Dense layers own no compressor (their `step` never runs);
                // ratio-1/2 layers get a fresh decode state.
                let compressor_state = if ratio == 0 {
                    None
                } else {
                    Some(Csa2CompressorState::new(ratio, self.head_dim).map_err(|e| {
                        ModelError::ConfigError(format!("V41 layer {i} compressor state: {e}"))
                    })?)
                };
                Ok(DeepSeekV41LayerCache {
                    window_size,
                    compress_slots: slots,
                    window,
                    compressor_state,
                    compressed: Vec::new(),
                    index_keys: Vec::new(),
                })
            })
            .collect::<ModelResult<Vec<_>>>()?;
        Ok(DeepSeekV41Cache {
            layers,
            shared: SharedAttentionRuntime::default(),
            seq_len: 0,
            max_seq_len: max_seq,
            prepared: None,
            engram_hash: None,
        })
    }

    /// Whether streaming engram tables are attached (engram layers run
    /// their [`EngramBlock`](crate::model::engram::EngramBlock) transform).
    pub fn has_engram_tables(&self) -> bool {
        self.engram_attached.is_some()
    }

    /// Attach engram tables from the ST sidecar at `dir`
    /// (`model.safetensors.index.json` + shards): resolves each engram
    /// layer's embed ranges and decodes its `wkv`/`q`/`k` weights, then
    /// flips [`Self::engram_stubbed`] off with an info log. The model
    /// must have engram layers; failures leave the model stubbed and
    /// return the cause (the build-time sidecar hook downgrades that to
    /// a warning instead).
    pub fn attach_engram_tables(&mut self, dir: &std::path::Path) -> ModelResult<()> {
        let ids = self
            .config
            .v41_attn
            .as_ref()
            .map(|v| v.engram_layer_ids.clone())
            .unwrap_or_default();
        if ids.is_empty() {
            return Err(ModelError::ConfigError(
                "V41 engram attach needs engram_layer_ids, found none".into(),
            ));
        }
        let attached = AttachedEngram::attach(
            dir,
            &ids,
            self.config.hidden_size,
            self.hc_mult,
            self.config.norm_eps,
            crate::model::engram::DEFAULT_ENGRAM_CACHE_ROWS,
        )
        .map_err(|e| {
            ModelError::ConfigError(format!(
                "V41 engram attach from {} failed: {e}",
                dir.display()
            ))
        })?;
        let blocks = attached.block_count();
        self.engram_attached = Some(attached);
        self.engram_stubbed = false;
        tracing::info!(
            "V41 engram tables attached from {} (layers {ids:?}, {blocks} blocks)",
            dir.display()
        );
        Ok(())
    }

    /// Engram ordinal (position in `engram_layer_ids`) for a global layer
    /// index, or `None` when the layer takes no engram memory.
    fn engram_ordinal(&self, layer_idx: usize) -> Option<usize> {
        self.config
            .v41_attn
            .as_ref()?
            .engram_layer_ids
            .iter()
            .position(|&id| id == u32::try_from(layer_idx).unwrap_or(u32::MAX))
    }
}

/// Build-time ST sidecar hook: when [`ENGRAM_DIR_ENV`](crate::model::engram::ENGRAM_DIR_ENV)
/// names a directory, attach tables now so the first forward already runs
/// them. Unset/empty means GGUF-only (stubbed warnings stand); an
/// unusable directory warns loudly and stays stubbed rather than failing
/// the load — the GGUF remains the primary artifact.
fn maybe_attach_engram_sidecar(model: &mut DeepSeekV41Model) {
    let dir = match std::env::var(crate::model::engram::ENGRAM_DIR_ENV) {
        Ok(dir) if !dir.is_empty() => dir,
        _ => return,
    };
    if model
        .config
        .v41_attn
        .as_ref()
        .is_none_or(|v| v.engram_layer_ids.is_empty())
    {
        return;
    }
    if let Err(e) = model.attach_engram_tables(std::path::Path::new(&dir)) {
        tracing::warn!("V41 engram sidecar {dir} unusable ({e}); layers run stubbed");
    }
}

// ---------------------------------------------------------------------------
// Task 4: V41 MoE routing + local expert execution.
// ---------------------------------------------------------------------------

/// V41 MoE knobs, pinned from the released checkpoint config
/// (`inference_config.json`: `score_func: sqrtsoftplus`,
/// `route_scale: 1.5`, `swiglu_limit: 10.0`, 384 routed / 6 activated / 1
/// shared) and the reference `Gate` / `Expert` / `MoE` (`Gate.forward` /
/// `Expert.forward` in `inference_model.py`).
///
/// The SHAPES (expert count, top-k, inter dim) are deliberately NOT pinned
/// here: they ride the loaded tensors/metadata path (`config.num_experts`
/// from `expert_count`, `config.num_experts_per_token` from
/// `expert_used_count`, fused shapes validated at build).
/// `config.deepseek_moe` stays at its default on a V41 arch (the loader's
/// non-MLA branch) and must not drive V41 routing.
//
// `v41_split_experts` and `moe_forward` stay test-only (the live path
// union-splits via `v41_split_one_expert` + `V41LayerWork`), hence their
// per-item `dead_code` allows below.
pub(crate) const V41_ROUTE_SCALE: f32 = 1.5;
pub(crate) const V41_SWIGLU_LIMIT: f32 = 10.0;
/// Training-time normalizer epsilon from the reference `Gate`
/// (`weights.sum(dim=-1) + 1e-20`) — deliberately NOT the model `norm_eps`.
const V41_ROUTE_NORM_EPS: f32 = 1e-20;
/// PyTorch switches `softplus` to its linear tail at `beta*x > 20`; mirror
/// that cutoff so large logits cannot overflow `exp` (same rule as
/// `deepseek_moe`'s private `score_logits`).
const V41_SOFTPLUS_LINEAR_THRESHOLD: f32 = 20.0;

/// Reference `Gate` scoring with the released `gate_temp = 1.0` (no
/// temperature division): `sqrt(softplus(logit))`.
pub(crate) fn v41_sqrtsoftplus(logit: f32) -> f32 {
    let softplus = if logit > V41_SOFTPLUS_LINEAR_THRESHOLD {
        logit
    } else {
        (1.0 + logit.exp()).ln()
    };
    softplus.sqrt()
}

/// V41 bias routing for one token: sqrtsoftplus scores → `+bias` pick →
/// gather raw scores → norm (`sum + 1e-20`, only when `top_k > 1`) →
/// `×1.5`. Reimplemented from `DeepSeekMoeLayer::select_experts_inner`
/// semantics but WITHOUT hash (the V41 GGUF carries no `tid2eid` table —
/// do NOT call the cuda-gated `route_host` in `v4_gpu.rs`) and with the
/// reference `Gate`'s plain top-k (no V3 group logic: the V41 reference
/// calls `(scores + bias).topk` directly over all experts).
///
/// `router` is the dequantized `ffn_gate_inp` in expert-major order
/// (expert `e`'s row is `router[e*hidden..(e+1)*hidden]`, matching the
/// GGUF `[hidden, n_experts]` flat layout); `bias` is `exp_probs_b`.
/// `exp_probs_b_vl` is deliberately NOT consulted: text-only inference
/// always routes with the text bias (the reference swaps in `bias_vl`
/// only under an image-span mask, which never fires here).
pub(crate) fn v41_route(
    x: &[f32],
    router: &[f32],
    bias: &[f32],
    top_k: usize,
) -> ModelResult<(Vec<usize>, Vec<f32>)> {
    let hidden = x.len();
    if hidden == 0 {
        return Err(ModelError::ConfigError(
            "v41_route: empty hidden state".into(),
        ));
    }
    if !router.len().is_multiple_of(hidden) {
        return Err(ModelError::ConfigError(format!(
            "v41_route: router len {} is not a multiple of hidden {hidden}",
            router.len()
        )));
    }
    let n_exp = router.len() / hidden;
    if bias.len() != n_exp {
        return Err(ModelError::ConfigError(format!(
            "v41_route: bias len {} != n_experts {n_exp}",
            bias.len()
        )));
    }
    if top_k == 0 || top_k > n_exp {
        return Err(ModelError::ConfigError(format!(
            "v41_route: top_k must be in [1, {n_exp}], got {top_k}"
        )));
    }
    // 1+2. Router logits r[e] = router[e] . x, then sqrtsoftplus scores
    // (independent per expert, not a distribution).
    let mut scores = Vec::with_capacity(n_exp);
    for e in 0..n_exp {
        let row = &router[e * hidden..(e + 1) * hidden];
        let logit: f32 = row.iter().zip(x.iter()).map(|(w, v)| w * v).sum();
        scores.push(v41_sqrtsoftplus(logit));
    }
    // 3b+4. The bias steers SELECTION only; plain top-k over scores+bias.
    let mut order: Vec<usize> = (0..n_exp).collect();
    order.sort_by(|&a, &b| {
        (scores[b] + bias[b])
            .partial_cmp(&(scores[a] + bias[a]))
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    order.truncate(top_k);
    // 5+6. Gather the RAW scores at the picked indices; normalize (top_k >
    // 1 only, exactly like the reference `if norm_topk_prob and topk > 1`),
    // then always scale by the route scale.
    let mut weights: Vec<f32> = order.iter().map(|&i| scores[i]).collect();
    if top_k > 1 {
        let denom: f32 = weights.iter().sum::<f32>() + V41_ROUTE_NORM_EPS;
        for w in &mut weights {
            *w /= denom;
        }
    }
    for w in &mut weights {
        *w *= V41_ROUTE_SCALE;
    }
    Ok((order, weights))
}

/// Split one layer's fused routed experts (`ffn_gate_exps` /
/// `ffn_up_exps` `[hidden, inter, n]`, `ffn_down_exps`
/// `[inter, hidden, n]`) into per-expert [`MoeExpert`]s carrying the
/// pinned [`V41_SWIGLU_LIMIT`]. Thin wrapper over
/// `deepseek::split_experts` (the same byte-exact chunking the V4 path
/// uses); every fused tensor's trailing axis must equal `n_exp` or the
/// split refuses loudly instead of mis-slicing.
///
/// On-demand by design (resident path): the layer keeps the fused tensors
/// resident (GGUF flat bytes are never reordered) and the forward
/// union-splits only the selected experts. Streamed layers never call this
/// — they resolve through the [`ExpertBank`] instead.
#[allow(dead_code)]
pub(crate) fn v41_split_experts(
    gate: &Tensor,
    up: &Tensor,
    down: &Tensor,
    n_exp: usize,
    name_prefix: &str,
) -> ModelResult<Vec<MoeExpert>> {
    for (t, name) in [(gate, "gate"), (up, "up"), (down, "down")] {
        if t.shape().last().copied() != Some(n_exp) {
            return Err(ModelError::ConfigError(format!(
                "v41 fused {name} tensor shape {:?} encodes a different expert count than {n_exp}",
                t.shape()
            )));
        }
    }
    let hidden = gate.shape().first().copied().unwrap_or(0);
    let gates = crate::model::deepseek::split_experts(
        gate,
        n_exp,
        hidden,
        &format!("{name_prefix}.ffn_gate_exps"),
    )?;
    let ups = crate::model::deepseek::split_experts(
        up,
        n_exp,
        hidden,
        &format!("{name_prefix}.ffn_up_exps"),
    )?;
    let inter = gates
        .first()
        .map(|t| t.shape()[1])
        .ok_or_else(|| ModelError::ConfigError("v41 MoE layer with 0 experts".into()))?;
    let downs = crate::model::deepseek::split_experts(
        down,
        n_exp,
        inter,
        &format!("{name_prefix}.ffn_down_exps"),
    )?;
    Ok(gates
        .into_iter()
        .zip(ups)
        .zip(downs)
        .map(|((g, u), d)| MoeExpert {
            gate_proj: g,
            up_proj: u,
            down_proj: d,
            use_gelu: false,
            swiglu_limit: V41_SWIGLU_LIMIT,
        })
        .collect())
}

/// Local [`ExpertExecutor`]: runs the selected routed experts plus the
/// always-on shared expert on the CPU backend (quantized weights go
/// through `Backend::vec_mat_q`, which covers IQ2_XXS/Q2_K/F32 via the
/// Task 1 dequant arm).
///
/// Holds borrows only — the layer owns the tensors. The extra `backend`
/// field (beyond the brief's two-field sketch) is load-bearing: the frozen
/// trait signature carries no backend, so the impl must bring its own to
/// run `MoeExpert::forward`. All experts stay local (the reference splits
/// them across ranks; `world_size == 1` here) — Plan 3's
/// `RemoteExpertExecutor` implements the same trait without touching
/// callers.
pub struct LocalExpertExecutor<'a> {
    pub experts: &'a [MoeExpert],
    pub shared: &'a MoeExpert,
    pub backend: &'a dyn Backend,
}

impl LocalExpertExecutor<'_> {
    /// Run one routed expert (unweighted) and return its output vector.
    fn expert_output(&self, id: usize, x: &Tensor) -> ModelResult<Vec<f32>> {
        let expert = self.experts.get(id).ok_or_else(|| {
            ModelError::ConfigError(format!(
                "run_experts: expert index {id} out of bounds ({} experts)",
                self.experts.len()
            ))
        })?;
        let y = expert
            .forward(x, self.backend)
            .map_err(ModelError::Backend)?;
        Ok(y.as_f32()?.to_vec())
    }

    /// Per-position UNWEIGHTED routed-expert outputs in `idx` order (no
    /// weights applied, no shared expert). The distributed coordinator
    /// (Plan 3 `ShardedExpertExecutor`) gathers these local raws alongside
    /// the remote raws and accumulates strictly in selection order with the
    /// shared add last — exactly the association order below — so a mixed
    /// local/remote selection is bit-identical to this all-local path.
    pub(crate) fn run_routed_raw(&self, x: &[f32], idx: &[usize]) -> ModelResult<Vec<Vec<f32>>> {
        let hidden = x.len();
        let x_t = Tensor::from_f32(x, vec![hidden])?;
        idx.iter().map(|&id| self.expert_output(id, &x_t)).collect()
    }

    /// Shared-expert output alone (no routing, no weights). Always runs on
    /// the coordinator by star design, so the term is identical by
    /// construction whether the selection is local, remote, or mixed.
    pub(crate) fn run_shared(&self, x: &[f32]) -> ModelResult<Vec<f32>> {
        let hidden = x.len();
        let x_t = Tensor::from_f32(x, vec![hidden])?;
        let s = self
            .shared
            .forward(&x_t, self.backend)
            .map_err(ModelError::Backend)?;
        Ok(s.as_f32()?.to_vec())
    }
}

impl ExpertExecutor for LocalExpertExecutor<'_> {
    /// Routed weighted sum in selection order, then the shared add —
    /// mirroring the reference `MoE.forward` (`y[idx] += expert(...)`
    /// over the owned experts; `y += shared(x)` unconditionally).
    fn run_experts(&self, x: &[f32], idx: &[usize], weights: &[f32]) -> ModelResult<Vec<f32>> {
        if idx.len() != weights.len() {
            return Err(ModelError::ConfigError(format!(
                "run_experts: {} indices but {} weights",
                idx.len(),
                weights.len()
            )));
        }
        let hidden = x.len();
        let mut out = vec![0.0f32; hidden];
        for (raw, &w) in self.run_routed_raw(x, idx)?.iter().zip(weights.iter()) {
            for (o, &e) in out.iter_mut().zip(raw.iter()) {
                *o += w * e;
            }
        }
        for (o, &e) in out.iter_mut().zip(self.run_shared(x)?.iter()) {
            *o += e;
        }
        Ok(out)
    }
}

/// Coordinator-side expert-parallel state (Plan 3 star).
///
/// The coordinator runs the full non-expert path plus its own expert range
/// locally; the remaining ranges live on expert workers (see
/// [`crate::distributed::expert`]). Set once at load via
/// [`DeepSeekV41Model::enable_expert_parallel`]; `moe_step` routes through
/// it whenever present, otherwise the stock local path runs unchanged.
///
/// The local experts are dense per layer (`local_experts[li][i]` serves
/// global id `local_range.start + i`) because
/// [`LocalExpertExecutor`] indexes by global id — which is why the local
/// range must start at 0 (enforced at enable time): with nonzero start the
/// dense vec could not serve the ids the sharded executor hands it.
#[cfg(feature = "distributed")]
#[derive(Debug)]
pub struct V41ExpertParallel {
    local_range: std::ops::Range<u32>,
    local_experts: Vec<Vec<MoeExpert>>,
    remotes: Vec<crate::distributed::expert::RemoteExpert>,
    timeout: std::time::Duration,
}

#[cfg(feature = "distributed")]
impl DeepSeekV41Model {
    /// Enable Plan-3 expert-parallel dispatch: slice the coordinator's
    /// `local_range` dense per layer straight from the GGUF's mmap bytes
    /// and route every MoE through the sharded executor from here on.
    ///
    /// The owned experts come from the single shared range-loading path
    /// (`crate::model::moe::load_owned_expert_range`, the same slicing the
    /// expert workers use): the fused tensors are never materialized — not
    /// even transiently. The model MUST therefore be built without resident
    /// fused experts (via
    /// [`build_deepseek_v41_model_for_expert_parallel`]); a model that
    /// still holds them is refused rather than split-and-dropped, because
    /// splitting from resident fused would peak the full MoE — the exact
    /// failure this exists to prevent. Load-time only — the forward path
    /// never mutates this state.
    pub fn enable_expert_parallel(
        &mut self,
        gguf: &crate::gguf::GgufFile,
        local_range: std::ops::Range<u32>,
        remotes: Vec<crate::distributed::expert::RemoteExpert>,
        timeout: std::time::Duration,
    ) -> ModelResult<()> {
        if self.expert_parallel.is_some() {
            return Err(ModelError::ConfigError(
                "expert-parallel already enabled on this model".into(),
            ));
        }
        if local_range.is_empty() {
            return Err(ModelError::ConfigError(format!(
                "local expert range {}..{} is empty; the coordinator must own \
                 at least one expert",
                local_range.start, local_range.end
            )));
        }
        if local_range.start != 0 {
            return Err(ModelError::ConfigError(format!(
                "local expert range {}..{} must start at 0 in Plan 3: the \
                 sharded executor indexes local experts by global id",
                local_range.start, local_range.end
            )));
        }
        let n_exp = self.config.num_experts;
        if local_range.end as usize > n_exp {
            return Err(ModelError::ConfigError(format!(
                "local expert range {}..{} runs past the model's {n_exp} experts",
                local_range.start, local_range.end
            )));
        }
        let hidden = self.config.hidden_size;
        let inter = self.config.expert_intermediate_size;
        let mut local_experts = Vec::with_capacity(self.layers.len());
        for (li, layer) in self.layers.iter().enumerate() {
            if layer.expert_bank.is_some() {
                return Err(ModelError::ConfigError(format!(
                    "blk.{li}: streaming expert bank + expert-parallel: Plan 3 \
                     needs resident local experts; drop --streaming"
                )));
            }
            if layer.ffn_gate_exps.is_some()
                || layer.ffn_up_exps.is_some()
                || layer.ffn_down_exps.is_some()
            {
                return Err(ModelError::ConfigError(format!(
                    "blk.{li}: resident fused expert tensors + expert-parallel: \
                     build the coordinator with \
                     build_deepseek_v41_model_for_expert_parallel so the fused \
                     tensors never materialize (splitting the local range out \
                     of resident fused would peak the full MoE)"
                )));
            }
            local_experts.push(
                crate::model::moe::load_owned_expert_range(
                    gguf,
                    li,
                    local_range.start,
                    local_range.end,
                    n_exp as u32,
                    hidden,
                    inter,
                    false,
                    V41_SWIGLU_LIMIT,
                )
                .map_err(ModelError::ConfigError)?,
            );
        }
        tracing::info!(
            "V41 expert-parallel on: local experts {}..{} dense across {} layers, {} remote worker(s) (fused tensors never resident)",
            local_range.start,
            local_range.end,
            local_experts.len(),
            remotes.len()
        );
        self.expert_parallel = Some(V41ExpertParallel {
            local_range,
            local_experts,
            remotes,
            timeout,
        });
        Ok(())
    }
}

impl DeepSeekV41Layer {
    /// Task 4 layer MoE wiring: route `x` through `ffn_gate_inp` +
    /// `exp_probs_b`, run the selected experts plus the shared expert,
    /// return the combined hidden vector.
    ///
    /// `top_k` rides the caller (Task 5 passes
    /// `config.num_experts_per_token` from the `expert_used_count`
    /// metadata — never a hardcoded 6). The router and bias are
    /// dequantized per call; resident experts split per call (cloned
    /// tensors) while streamed experts resolve through the layer's
    /// [`ExpertBank`] via `get_many` — both accumulate identically.
    /// `layer_idx` names the split experts
    /// (`blk.{i}.ffn_*_exps.{e}.weight`) so a future GPU weight store can
    /// dispatch them per layer.
    #[allow(dead_code)]
    pub(crate) fn moe_forward(
        &self,
        layer_idx: usize,
        x: &[f32],
        top_k: usize,
        backend: &dyn Backend,
    ) -> ModelResult<Vec<f32>> {
        let n_exp = self.exp_probs_b.numel();
        let hidden = x.len();
        let gate = crate::model::deepseek::tensor_to_f32(self.ffn_gate_inp.clone())?;
        if gate.shape() != [hidden, n_exp] {
            return Err(ModelError::TensorShapeMismatch {
                name: format!("blk.{layer_idx}.ffn_gate_inp"),
                expected: vec![hidden, n_exp],
                got: gate.shape().to_vec(),
            });
        }
        let bias = crate::model::deepseek::tensor_to_f32(self.exp_probs_b.clone())?;
        let (idx, weights) = v41_route(x, gate.as_f32()?, bias.as_f32()?, top_k)?;
        let prefix = format!("blk.{layer_idx}");
        let shared = MoeExpert {
            gate_proj: self.ffn_gate_shexp.clone(),
            up_proj: self.ffn_up_shexp.clone(),
            down_proj: self.ffn_down_shexp.clone(),
            use_gelu: false,
            swiglu_limit: V41_SWIGLU_LIMIT,
        };
        if let Some(bank) = self.expert_bank.as_ref() {
            let resolved = bank.resolve(&idx).map_err(ModelError::Backend)?;
            let x_t = Tensor::from_f32(x, vec![hidden])?;
            let mut out = vec![0.0f32; hidden];
            for (position, (&id, &w)) in idx.iter().zip(weights.iter()).enumerate() {
                let y = resolved
                    .expert(position, id)
                    .forward(&x_t, backend)
                    .map_err(ModelError::Backend)?;
                let y = y.as_f32()?;
                for (o, &e) in out.iter_mut().zip(y.iter()) {
                    *o += w * e;
                }
            }
            let s = shared.forward(&x_t, backend).map_err(ModelError::Backend)?;
            let s = s.as_f32()?;
            for (o, &e) in out.iter_mut().zip(s.iter()) {
                *o += e;
            }
            return Ok(out);
        }
        let (gate_t, up_t, down_t) = match (
            self.ffn_gate_exps.as_ref(),
            self.ffn_up_exps.as_ref(),
            self.ffn_down_exps.as_ref(),
        ) {
            (Some(g), Some(u), Some(d)) => (g, u, d),
            _ => {
                return Err(ModelError::ConfigError(format!(
                    "blk.{layer_idx}: resident MoE without fused expert tensors \
                     and without a streamed expert bank"
                )));
            }
        };
        let experts = v41_split_experts(gate_t, up_t, down_t, n_exp, &prefix)?;
        LocalExpertExecutor {
            experts: &experts,
            shared: &shared,
            backend,
        }
        .run_experts(x, &idx, &weights)
    }
}

// ---------------------------------------------------------------------------
// Task 5: V4.1 hyper-connections, Block forward, Model::forward.
// ---------------------------------------------------------------------------

/// Sinkhorn iterations for the V4.1 HC residual mixer, pinned from the
/// released `inference_config.json` (`hc_sinkhorn_iters: 20`). The GGUF
/// loader carries no V41 HC keys (unlike V4's `hyper_connection.*`), so
/// the checkpoint cannot override this — a future converter key would
/// replace the constant, never silently coexist with it.
pub(crate) const V41_HC_SINKHORN_ITERS: usize = 20;
/// Numerical floor for the V4.1 HC mixer (`hc_eps: 1e-6` in
/// `inference_config.json`). Added to `pre` and to every Sinkhorn
/// denominator, exactly like the reference `hc_split_sinkhorn` kernel.
pub(crate) const V41_HC_EPS: f32 = 1e-6;

/// Warn-once gate for the engram forward stub (distinct from the build
/// warning, which fires on every build because a `Once` there would hide a
/// second load with different engram ids: the build warns that the tables
/// are absent, this one warns that tokens are actually flowing through the
/// identity path — and this site runs per position, so it stays `Once`).
static ENGRAM_FWD_WARNED: Once = Once::new();

/// One token's V4.1 hyper-connection coefficients: the read weights, the
/// write weights, and the residual mixer (row-major `[mult, mult]`).
#[derive(Debug, Clone)]
pub struct V41HcCoefficients {
    /// Read weights, one per stream. In `[eps, 1 + eps]`.
    pub pre: Vec<f32>,
    /// Write weights, one per stream. In `[0, 2]`.
    pub post: Vec<f32>,
    /// Residual mixer, row-major `[mult, mult]`.
    pub comb: Vec<f32>,
}

/// V4.1 hyper-connection mixes for one token's residual streams.
///
/// Reference: `Block.hc_mixes` + `hc_split_sinkhorn` (the tilelang
/// kernel, not the V4 `sinkhorn_knopp` path in `mhc.rs` — the two differ,
/// pinned by `v41_hc_differs_from_v4_sinkhorn_path`):
/// - `mixes = hc_fn^T @ streams * rsqrt`, `rsqrt` over the flattened
///   stream with `norm_eps` inside the mean (the model's norm epsilon,
///   not `hc_eps`);
/// - `pre = sigmoid(mixes * scale[0] + base) + eps` (the `+eps` is V4.1-
///   only);
/// - `post = 2 * sigmoid(mixes * scale[1] + base)` (no eps);
/// - `comb`: row-softmax (`exp(x - rowmax) / rowsum + eps`), then column
///   normalization, then `iters - 1` further row/column rounds, every
///   denominator floored with `+eps`.
///
/// `streams` is `[mult * hidden]`, stream-major. `hc_fn` is the GGUF
/// `[mult * hidden, mix]` tensor (column-major: column `j` is contiguous
/// and dots directly against `streams`); `mix` must equal
/// `mult * (mult + 2)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn v41_hc_mixes(
    streams: &[f32],
    hc_fn: &Tensor,
    hc_base: &Tensor,
    hc_scale: &Tensor,
    mult: usize,
    hidden: usize,
    norm_eps: f32,
    sinkhorn_iters: usize,
    hc_eps: f32,
) -> ModelResult<V41HcCoefficients> {
    if mult == 0 || hidden == 0 {
        return Err(ModelError::ConfigError(format!(
            "v41 hc mixes need nonzero mult and hidden, got {mult} and {hidden}"
        )));
    }
    let flat = mult.checked_mul(hidden).ok_or_else(|| {
        ModelError::ConfigError("v41 hc mixes: mult * hidden overflows usize".into())
    })?;
    if streams.len() != flat {
        return Err(ModelError::ConfigError(format!(
            "v41 hc mixes expected {flat} stream elements ({mult} x {hidden}), got {}",
            streams.len()
        )));
    }
    let mix = mult
        .checked_add(2)
        .and_then(|m| m.checked_mul(mult))
        .ok_or_else(|| ModelError::ConfigError("v41 hc mixes: mix rows overflow".into()))?;
    if hc_fn.shape() != [flat, mix] {
        return Err(ModelError::TensorShapeMismatch {
            name: "hc_*_fn".into(),
            expected: vec![flat, mix],
            got: hc_fn.shape().to_vec(),
        });
    }
    if hc_base.numel() != mix {
        return Err(ModelError::TensorShapeMismatch {
            name: "hc_*_base".into(),
            expected: vec![mix],
            got: hc_base.shape().to_vec(),
        });
    }
    if hc_scale.numel() != 3 {
        return Err(ModelError::TensorShapeMismatch {
            name: "hc_*_scale".into(),
            expected: vec![3],
            got: hc_scale.shape().to_vec(),
        });
    }
    if sinkhorn_iters == 0 {
        return Err(ModelError::ConfigError(
            "v41 hc mixes needs at least one Sinkhorn iteration".into(),
        ));
    }
    let fn_f32 = crate::model::deepseek::tensor_to_f32(hc_fn.clone())?;
    let fn_data = fn_f32.as_f32()?;
    let base = hc_base.as_f32()?;
    let scale = hc_scale.as_f32()?;
    if fn_data.len() != flat * mix {
        return Err(ModelError::ConfigError(format!(
            "v41 hc mixes: dequantized hc_fn len {} != {flat} x {mix}",
            fn_data.len()
        )));
    }

    // F.linear(x, hc_fn): GGUF column-major `[flat, mix]` holds the same
    // bytes as PyTorch row-major `[mix, flat]`, so output row `j` is the
    // contiguous column `data[j * flat .. (j + 1) * flat]`.
    let sum_sq: f32 = streams.iter().map(|v| v * v).sum();
    let r = ((sum_sq / flat as f32) + norm_eps).sqrt();
    let inv_r = if r > 0.0 && r.is_finite() {
        1.0 / r
    } else {
        1.0
    };
    let mut scaled = Vec::with_capacity(mix);
    for (j, col) in fn_data.chunks_exact(flat).enumerate() {
        let dot: f32 = col.iter().zip(streams.iter()).map(|(w, x)| w * x).sum();
        let alpha = if j < mult {
            scale[0]
        } else if j < 2 * mult {
            scale[1]
        } else {
            scale[2]
        };
        scaled.push(dot * inv_r * alpha + base[j]);
    }

    let sigmoid = |x: f32| 1.0 / (1.0 + (-x).exp());
    let pre = scaled[..mult]
        .iter()
        .map(|v| sigmoid(*v) + hc_eps)
        .collect();
    let post = scaled[mult..2 * mult]
        .iter()
        .map(|v| 2.0 * sigmoid(*v))
        .collect();
    let mut comb = Vec::with_capacity(mult * mult);
    for j in 0..mult {
        for k in 0..mult {
            comb.push(scaled[2 * mult + j * mult + k]);
        }
    }
    // Row-softmax first (with the row-max shift for stability), then the
    // column normalization, then `iters - 1` row/column rounds — the
    // kernel's order, not mHC's exp-then-columns-first alternation.
    // Column sums are snapshotted before dividing: normalizing in place
    // would feed already-scaled entries back into the same column's sum.
    let mut col_sum = vec![0.0f32; mult];
    let norm_cols = |comb: &mut Vec<f32>, col_sum: &mut Vec<f32>, hc_eps: f32| {
        for k in 0..mult {
            let mut sum = 0.0f32;
            for i in 0..mult {
                sum += comb[i * mult + k];
            }
            col_sum[k] = sum;
        }
        for j in 0..mult {
            for k in 0..mult {
                comb[j * mult + k] /= col_sum[k] + hc_eps;
            }
        }
    };
    for j in 0..mult {
        let row = &mut comb[j * mult..(j + 1) * mult];
        let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let shift = if max.is_finite() { max } else { 0.0 };
        let mut sum = 0.0f32;
        for v in row.iter_mut() {
            *v = (*v - shift).exp();
            sum += *v;
        }
        let inv = 1.0 / sum;
        for v in row.iter_mut() {
            *v = *v * inv + hc_eps;
        }
    }
    norm_cols(&mut comb, &mut col_sum, hc_eps);
    for _ in 1..sinkhorn_iters {
        for j in 0..mult {
            let mut sum = 0.0f32;
            for k in 0..mult {
                sum += comb[j * mult + k];
            }
            let inv = 1.0 / (sum + hc_eps);
            for k in 0..mult {
                comb[j * mult + k] *= inv;
            }
        }
        norm_cols(&mut comb, &mut col_sum, hc_eps);
    }
    if comb.iter().any(|v| !v.is_finite()) {
        return Err(ModelError::ConfigError(
            "v41 hc mixes: non-finite mixer (diverged projection?)".into(),
        ));
    }

    Ok(V41HcCoefficients { pre, post, comb })
}

/// Collapse the streams into the sublayer input (`Block.hc_pre`):
/// `sum_i pre[i] * stream[i]`.
pub(crate) fn v41_hc_pre(
    streams: &[f32],
    pre: &[f32],
    mult: usize,
    hidden: usize,
) -> ModelResult<Vec<f32>> {
    if pre.len() != mult {
        return Err(ModelError::ConfigError(format!(
            "v41 hc_pre: {} weights != mult {mult}",
            pre.len()
        )));
    }
    if streams.len() != mult * hidden {
        return Err(ModelError::ConfigError(format!(
            "v41 hc_pre: {} stream elements != {mult} x {hidden}",
            streams.len()
        )));
    }
    let mut out = vec![0.0f32; hidden];
    for (i, &w) in pre.iter().enumerate() {
        if w == 0.0 {
            continue;
        }
        for (d, s) in out.iter_mut().zip(&streams[i * hidden..(i + 1) * hidden]) {
            *d += w * s;
        }
    }
    Ok(out)
}

/// Expand the sublayer output back onto the streams (`Block.hc_post`):
/// `stream[i] = post[i] * layer_out + sum_k comb[i,k] * residual[k]`.
pub(crate) fn v41_hc_post(
    residual: &[f32],
    layer_out: &[f32],
    post: &[f32],
    comb: &[f32],
    mult: usize,
    hidden: usize,
) -> ModelResult<Vec<f32>> {
    if post.len() != mult || comb.len() != mult * mult {
        return Err(ModelError::ConfigError(format!(
            "v41 hc_post: post {} / comb {} do not match mult {mult}",
            post.len(),
            comb.len()
        )));
    }
    if residual.len() != mult * hidden {
        return Err(ModelError::ConfigError(format!(
            "v41 hc_post: {} residual elements != {mult} x {hidden}",
            residual.len()
        )));
    }
    if layer_out.len() != hidden {
        return Err(ModelError::ConfigError(format!(
            "v41 hc_post: {} output elements != hidden {hidden}",
            layer_out.len()
        )));
    }
    let mut next = vec![0.0f32; mult * hidden];
    for i in 0..mult {
        let dst = &mut next[i * hidden..(i + 1) * hidden];
        for k in 0..mult {
            let w = comb[i * mult + k];
            if w == 0.0 {
                continue;
            }
            for (d, s) in dst.iter_mut().zip(&residual[k * hidden..(k + 1) * hidden]) {
                *d += w * s;
            }
        }
        let w = post[i];
        if w != 0.0 {
            for (d, o) in dst.iter_mut().zip(layer_out.iter()) {
                *d += w * o;
            }
        }
    }
    Ok(next)
}

/// RoPE tables for the forward: the trailing-`rope_dim` inv_freq for
/// dense layers (plain base frequency) and for compressing layers
/// (compress base + YaRN from the rope config), mirroring the V4
/// `dense_rope` / `compress_rope` split and the reference's per-layer
/// `freqs_cis` choice (`compress_rope_theta` + YaRN iff ratio > 0).
///
/// `rope_dim` is `rope_config.n_dims` (the checkpoint's rotated width —
/// 64 on the released model, not the full head dim); it must be even
/// and fit inside the head dim the caller rotates over.
pub(crate) fn v41_rope_tables(
    config: &ModelConfig,
    head_dim: usize,
) -> ModelResult<(usize, Vec<f32>, Vec<f32>)> {
    let v41 = config.v41_attn.as_ref().ok_or_else(|| {
        ModelError::MissingMetadata("deepseek4 compress schedule (v41_attn) is required".into())
    })?;
    let rope_dim = config.rope_config.n_dims;
    if rope_dim == 0 || rope_dim % 2 == 1 || rope_dim > head_dim {
        return Err(ModelError::ConfigError(format!(
            "V41 rope dim {rope_dim} must be nonzero, even, and <= head_dim {head_dim}"
        )));
    }
    let rc = &config.rope_config;
    let yarn = |freq_base: f32, factor: f32, orig: f32| YarnParams {
        freq_base,
        factor,
        original_max_position_embeddings: orig,
        beta_fast: rc.yarn_beta_fast,
        beta_slow: rc.yarn_beta_slow,
        mscale: 1.0,
        mscale_all_dim: 1.0,
    };
    let dense = build_yarn_inv_freq(rope_dim, &yarn(rc.freq_base, 1.0, 0.0));
    let compress = build_yarn_inv_freq(
        rope_dim,
        &yarn(
            v41.compress_rope_base,
            rc.freq_scale,
            rc.original_max_position_embeddings as f32,
        ),
    );
    Ok((rope_dim, dense, compress))
}

/// Sequence-independent prepared weights, built once per sequence on
/// the first forward and reused by every token: dequanted MoE routers +
/// HC columns + sinks + the embedding table.
///
/// Hoisting the router dequant (and every other weight transform) out of
/// the per-token path is a correctness-preserving move, not just speed:
/// `v41_route` reads expert-major rows, so the dequanted layout is part
/// of the contract. Experts themselves stay fused here and are split per
/// selected id on first use (see [`v41_split_one_expert`]): a full split
/// duplicates the whole MoE (~170 GB on the released checkpoint) and
/// would OOM before the first token.
#[derive(Debug)]
pub(crate) struct V41SeqPrep {
    /// F32 embedding table, GGUF `[hidden, vocab]` (column `t` is token
    /// `t`'s embedding).
    embed: Tensor,
    /// One entry per layer.
    layers: Vec<V41LayerPrep>,
}

/// Per-layer prepared weights (router + HC + sinks, all F32).
#[derive(Debug)]
pub(crate) struct V41LayerPrep {
    /// Dequanted `ffn_gate_inp`, expert-major rows (`[n_exp, hidden]`
    /// logical).
    router: Vec<f32>,
    /// Dequanted `exp_probs_b` (text bias; the VL bias never routes here).
    bias: Vec<f32>,
    /// Dequanted HC projection + base + scale, attention and FFN (kept
    /// as tensors so the mix kernel reads them zero-copy).
    hc_attn_fn: Tensor,
    hc_attn_base: Tensor,
    hc_attn_scale: Tensor,
    hc_ffn_fn: Tensor,
    hc_ffn_base: Tensor,
    hc_ffn_scale: Tensor,
    /// Dequanted per-head attention sinks.
    sinks: Tensor,
}

impl V41SeqPrep {
    /// Dequant/validate every sequence-independent weight once. Router
    /// and HC shapes are re-checked against the live config (not trusted
    /// from the build): a cracked file must fail here, not mis-route.
    fn prepare(model: &DeepSeekV41Model) -> ModelResult<Self> {
        let hidden = model.config.hidden_size;
        let n_exp = model.config.num_experts;
        let mult = model.hc_mult;
        let flat = mult.checked_mul(hidden).ok_or_else(|| {
            ModelError::ConfigError("V41 prep: mult * hidden overflows usize".into())
        })?;
        let mix = mult
            .checked_add(2)
            .and_then(|m| m.checked_mul(mult))
            .ok_or_else(|| ModelError::ConfigError("V41 prep: hc mix rows overflow".into()))?;
        let embed = crate::model::deepseek::tensor_to_f32(model.token_embd.clone())?;
        if embed.shape() != [hidden, model.config.vocab_size] {
            return Err(ModelError::TensorShapeMismatch {
                name: "token_embd".into(),
                expected: vec![hidden, model.config.vocab_size],
                got: embed.shape().to_vec(),
            });
        }
        let mut layers = Vec::with_capacity(model.layers.len());
        for (i, layer) in model.layers.iter().enumerate() {
            let p = format!("blk.{i}");
            let router = crate::model::deepseek::tensor_to_f32(layer.ffn_gate_inp.clone())?;
            if router.shape() != [hidden, n_exp] {
                return Err(ModelError::TensorShapeMismatch {
                    name: format!("{p}.ffn_gate_inp"),
                    expected: vec![hidden, n_exp],
                    got: router.shape().to_vec(),
                });
            }
            let bias = crate::model::deepseek::tensor_to_f32(layer.exp_probs_b.clone())?;
            if bias.numel() != n_exp {
                return Err(ModelError::TensorShapeMismatch {
                    name: format!("{p}.exp_probs_b"),
                    expected: vec![n_exp],
                    got: bias.shape().to_vec(),
                });
            }
            let load_hc = |kind: &str| -> ModelResult<(Tensor, Tensor, Tensor)> {
                let (f_t, b_t, s_t) = match kind {
                    "attn" => (&layer.hc_attn_fn, &layer.hc_attn_base, &layer.hc_attn_scale),
                    _ => (&layer.hc_ffn_fn, &layer.hc_ffn_base, &layer.hc_ffn_scale),
                };
                let f = crate::model::deepseek::tensor_to_f32(f_t.clone())?;
                if f.shape() != [flat, mix] {
                    return Err(ModelError::TensorShapeMismatch {
                        name: format!("{p}.hc_{kind}_fn"),
                        expected: vec![flat, mix],
                        got: f.shape().to_vec(),
                    });
                }
                // Base/scale must be F32 vectors (the mix kernel reads
                // them raw); a quantized base would dequant to the wrong
                // length semantics, so refuse by dtype, not by value.
                let b = b_t.as_f32().map_err(|_| {
                    ModelError::ConfigError(format!(
                        "{p}.hc_{kind}_base: expected F32, got {:?} \
                         (base/scale must be F32 vectors — the mix kernel reads them raw)",
                        b_t.dtype()
                    ))
                })?;
                if b.len() != mix {
                    return Err(ModelError::TensorShapeMismatch {
                        name: format!("{p}.hc_{kind}_base"),
                        expected: vec![mix],
                        got: b_t.shape().to_vec(),
                    });
                }
                let s = s_t.as_f32().map_err(|_| {
                    ModelError::ConfigError(format!(
                        "{p}.hc_{kind}_scale: expected F32, got {:?} \
                         (base/scale must be F32 vectors — the mix kernel reads them raw)",
                        s_t.dtype()
                    ))
                })?;
                if s.len() != 3 {
                    return Err(ModelError::TensorShapeMismatch {
                        name: format!("{p}.hc_{kind}_scale"),
                        expected: vec![3],
                        got: s_t.shape().to_vec(),
                    });
                }
                Ok((f, b_t.clone(), s_t.clone()))
            };
            let (hc_attn_fn, hc_attn_base, hc_attn_scale) = load_hc("attn")?;
            let (hc_ffn_fn, hc_ffn_base, hc_ffn_scale) = load_hc("ffn")?;
            let sinks = crate::model::deepseek::tensor_to_f32(layer.attn_sinks.clone())?;
            if sinks.numel() != model.config.num_heads {
                return Err(ModelError::TensorShapeMismatch {
                    name: format!("{p}.attn_sinks"),
                    expected: vec![model.config.num_heads],
                    got: sinks.shape().to_vec(),
                });
            }
            layers.push(V41LayerPrep {
                router: router.as_f32()?.to_vec(),
                bias: bias.as_f32()?.to_vec(),
                hc_attn_fn,
                hc_attn_base,
                hc_attn_scale,
                hc_ffn_fn,
                hc_ffn_base,
                hc_ffn_scale,
                sinks,
            });
        }
        Ok(Self { embed, layers })
    }
}

/// Split ONE expert out of the fused routed tensors — the same byte-exact
/// chunking [`v41_split_experts`] (and hence `deepseek::split_experts`)
/// uses, restricted to expert `e`.
///
/// The per-forward union path splits only the selected experts: a full
/// split copies the whole MoE per call, which is infeasible on the real
/// checkpoint (see [`V41SeqPrep`]). `Tensor::new` re-validates the sliced
/// shape, and `split_experts` re-validates the numel divisibility, so a
/// sliced chunk can no more mis-split than the batch path.
//
// `too_many_arguments` allowed: single call-site bundle (three fused
// tensors + their shared geometry + naming), mirroring the `csa2.rs`
// constructor bundles; folding would just move the same params down.
#[allow(clippy::too_many_arguments)]
pub(crate) fn v41_split_one_expert(
    gate: &Tensor,
    up: &Tensor,
    down: &Tensor,
    e: usize,
    n_exp: usize,
    hidden: usize,
    inter: usize,
    name_prefix: &str,
) -> ModelResult<MoeExpert> {
    if e >= n_exp {
        return Err(ModelError::ConfigError(format!(
            "v41 split expert {e} out of bounds ({n_exp} experts)"
        )));
    }
    let mut parts: Vec<(&str, Tensor)> = Vec::with_capacity(3);
    for (t, name, in_dim, out_dim) in [
        (gate, "gate", hidden, inter),
        (up, "up", hidden, inter),
        (down, "down", inter, hidden),
    ] {
        if t.shape().last().copied() != Some(n_exp) {
            return Err(ModelError::ConfigError(format!(
                "v41 fused {name} tensor shape {:?} encodes a different expert count than {n_exp}",
                t.shape()
            )));
        }
        let bytes = t.data();
        if !bytes.len().is_multiple_of(n_exp) {
            return Err(ModelError::ConfigError(format!(
                "v41 fused {name} bytes {} not divisible by {n_exp} experts",
                bytes.len()
            )));
        }
        let per = bytes.len() / n_exp;
        let chunk = bytes[e * per..(e + 1) * per].to_vec();
        let sliced = Tensor::new(chunk, vec![in_dim, out_dim, 1], t.dtype())?;
        let mut one = crate::model::deepseek::split_experts(
            &sliced,
            1,
            in_dim,
            &format!("{name_prefix}.ffn_{name}_exps"),
        )?;
        let mut proj = one.pop().ok_or_else(|| {
            ModelError::ConfigError(format!("v41 split produced no tensor for id {e}"))
        })?;
        // `split_experts` names the single slice `.0`; restore the batch
        // path's per-expert name so a future GPU weight store dispatches
        // single-split and batch-split experts identically.
        proj.set_name(format!("{name_prefix}.ffn_{name}_exps.{e}.weight"));
        parts.push((name, proj));
    }
    if parts.len() != 3 {
        return Err(ModelError::ConfigError(
            "v41 single split assembled the wrong projection count".into(),
        ));
    }
    let (_, down_t) = parts.pop().unwrap();
    let (_, up_t) = parts.pop().unwrap();
    let (_, gate_t) = parts.pop().unwrap();
    Ok(MoeExpert {
        gate_proj: gate_t,
        up_proj: up_t,
        down_proj: down_t,
        use_gelu: false,
        swiglu_limit: V41_SWIGLU_LIMIT,
    })
}

/// Per-forward, per-layer attention work: cheap Arc-cloned wrappers
/// around the layer's weights (built once per `forward_with_cache` call,
/// reused by every position — the attention half of the Task 4 hoist) +
/// the resolved source links + the union-split experts for this call.
///
/// Owns no cache state: windows, compressor states, and source buffers
/// live in [`DeepSeekV41LayerCache`]; selections live in the shared
/// runtime. Everything here is sequence-independent except the growing
/// expert union.
///
/// PERF TRACKING (Plan 3): the per-forward expert union re-splits every
/// selected expert on every `forward_with_cache` call, and prefill walks
/// positions one token at a time — both are Plan-3 work (cross-call
/// expert cache + batched prefill), not this struct's contract.
struct V41LayerWork {
    compressor: Option<Csa2Compressor>,
    indexer: Option<Csa2Indexer>,
    q_a: Linear,
    q_norm: RMSNorm,
    q_b: Linear,
    wkv: Linear,
    kv_norm: RMSNorm,
    wo_b: Linear,
    /// This layer's rope table (compress table iff ratio > 0).
    rope: Vec<f32>,
    /// Last kv_source layer `<=` this layer (whose `compressed` buffer
    /// this layer attends).
    kv_src: Option<usize>,
    /// Last index-key owner `<=` this layer (whose `index_keys` the
    /// indexer scores).
    idx_owner: Option<usize>,
    /// Union of experts selected so far this call, dense for
    /// [`LocalExpertExecutor`].
    union_ids: Vec<usize>,
    union_experts: Vec<MoeExpert>,
    /// Always-on shared expert.
    shared_exp: MoeExpert,
}

impl DeepSeekV41Model {
    /// Look up one token embedding. `token_embd` is GGUF
    /// `[hidden, vocab]`: column `t` is token `t`'s embedding
    /// (column-major, contiguous).
    fn embed_token_prep(prep: &V41SeqPrep, token: u32, hidden: usize) -> ModelResult<Vec<f32>> {
        let data = prep.embed.as_f32()?;
        let vocab = data.len().checked_div(hidden).ok_or_else(|| {
            ModelError::ConfigError("V41 embed table len not divisible by hidden".into())
        })?;
        if (token as usize) >= vocab {
            return Err(ModelError::ConfigError(format!(
                "Token id {token} >= vocab_size {vocab}"
            )));
        }
        let src = (token as usize) * hidden;
        Ok(data[src..src + hidden].to_vec())
    }

    /// Build the per-forward attention work for every layer: wrapper
    /// linears/norms, compressor/indexer per the source lists, rope table
    /// per the ratio, and the resolved source links.
    fn prepare_works(
        &self,
        dense_rope: &[f32],
        compress_rope: &[f32],
    ) -> ModelResult<Vec<V41LayerWork>> {
        let v41 = self.config.v41_attn.as_ref().ok_or_else(|| {
            ModelError::MissingMetadata("deepseek4 compress schedule (v41_attn) is required".into())
        })?;
        let hidden = self.config.hidden_size;
        let eps = self.config.norm_eps;
        let cand = v41.candidate_source as usize;
        let mut last_kv: Option<usize> = None;
        let mut last_owner: Option<usize> = None;
        let mut works = Vec::with_capacity(self.layers.len());
        for (li, layer) in self.layers.iter().enumerate() {
            let p = format!("blk.{li}");
            if layer.is_kv_source {
                last_kv = Some(li);
            }
            if layer.is_index_source && layer.is_kv_source {
                last_owner = Some(li);
            }
            let ratio = layer.compress_ratio as usize;
            let rope = if ratio == 0 {
                dense_rope.to_vec()
            } else {
                compress_rope.to_vec()
            };
            let lin = |t: &Tensor, name: &str| {
                Linear::new(t.clone(), None)
                    .map_err(|e| ModelError::ConfigError(format!("{p}.{name} linear: {e}")))
            };
            let norm = |t: &Tensor, name: &str| {
                // `tensor_to_f32` is a passthrough for F32 (what the
                // builder stores) and converts a BF16/F16/quantized scale
                // handed in through the `pub` layer fields instead.
                let f32t = crate::model::deepseek::tensor_to_f32(t.clone()).map_err(|e| {
                    ModelError::ConfigError(format!("{p}.{name} norm dequant: {e}"))
                })?;
                RMSNorm::new(f32t, eps)
                    .map_err(|e| ModelError::ConfigError(format!("{p}.{name} norm: {e}")))
            };
            let compressor = if layer.is_kv_source {
                let wkv = lin(
                    layer.compressor_kv.as_ref().ok_or_else(|| {
                        ModelError::ConfigError(format!(
                            "{p}: kv_source without attn_compressor_kv"
                        ))
                    })?,
                    "attn_compressor_kv",
                )?;
                let wgate = layer
                    .compressor_gate
                    .as_ref()
                    .map(|g| lin(g, "attn_compressor_gate"))
                    .transpose()?;
                let cnorm = norm(
                    layer.compressor_norm.as_ref().ok_or_else(|| {
                        ModelError::ConfigError(format!(
                            "{p}: kv_source without attn_compressor_norm"
                        ))
                    })?,
                    "attn_compressor_norm",
                )?;
                Some(
                    Csa2Compressor::new(ratio, self.head_dim, wkv, wgate, cnorm)
                        .map_err(|e| ModelError::ConfigError(format!("{p} compressor: {e}")))?,
                )
            } else {
                None
            };
            let indexer = if layer.is_index_source {
                let cfg = Csa2IndexerConfig {
                    n_heads: v41.index_n_heads,
                    index_dim: v41.index_head_dim,
                    rope_dim: rope.len() * 2,
                    q_lora_rank: self.q_lora_rank,
                    top_k: v41.index_top_k,
                    compress_ratio: ratio,
                    owns_k: layer.is_kv_source,
                    is_candidate_source: li == cand,
                    uses_candidates: li > cand,
                    candidate_topk_blocks: v41.candidate_topk_blocks,
                    candidate_block_size: v41.candidate_block_size,
                };
                let wq_b = lin(
                    layer.indexer_q_b.as_ref().ok_or_else(|| {
                        ModelError::ConfigError(format!(
                            "{p}: index_source without indexer.attn_q_b"
                        ))
                    })?,
                    "indexer.attn_q_b",
                )?;
                let proj = lin(
                    layer.indexer_proj.as_ref().ok_or_else(|| {
                        ModelError::ConfigError(format!("{p}: index_source without indexer.proj"))
                    })?,
                    "indexer.proj",
                )?;
                let wk = layer
                    .indexer_k
                    .as_ref()
                    .map(|k| lin(k, "indexer.attn_k"))
                    .transpose()?;
                let k_norm = layer
                    .indexer_k_norm
                    .as_ref()
                    .map(|k| norm(k, "indexer.k_norm"))
                    .transpose()?;
                Some(
                    Csa2Indexer::new(
                        cfg,
                        hidden,
                        self.head_dim,
                        wq_b,
                        proj,
                        wk,
                        k_norm,
                        rope.clone(),
                    )
                    .map_err(|e| ModelError::ConfigError(format!("{p} indexer: {e}")))?,
                )
            } else {
                None
            };
            works.push(V41LayerWork {
                compressor,
                indexer,
                q_a: lin(&layer.attn_q_a, "attn_q_a")?,
                q_norm: norm(&layer.attn_q_a_norm, "attn_q_a_norm")?,
                q_b: lin(&layer.attn_q_b, "attn_q_b")?,
                wkv: lin(&layer.attn_kv, "attn_kv")?,
                kv_norm: norm(&layer.attn_kv_a_norm, "attn_kv_a_norm")?,
                wo_b: lin(&layer.attn_output_b, "attn_output_b")?,
                rope,
                kv_src: last_kv,
                idx_owner: last_owner,
                union_ids: Vec::new(),
                union_experts: Vec::new(),
                shared_exp: MoeExpert {
                    gate_proj: layer.ffn_gate_shexp.clone(),
                    up_proj: layer.ffn_up_shexp.clone(),
                    down_proj: layer.ffn_down_shexp.clone(),
                    use_gelu: false,
                    swiglu_limit: V41_SWIGLU_LIMIT,
                },
            });
        }
        Ok(works)
    }

    /// Feed tokens through the full stack one at a time, returning the
    /// last token's logits.
    pub fn forward_with_cache(
        &self,
        tokens: &[u32],
        cache: &mut DeepSeekV41Cache,
        backend: &dyn Backend,
    ) -> ModelResult<Tensor> {
        let hidden_normed = self.final_hidden_with_cache(tokens, cache, backend)?;
        crate::model::deepseek::logits_from_hidden(
            &self.output_weight,
            self.config.vocab_size,
            &hidden_normed,
            backend,
        )
    }

    /// Feed tokens through the full stack, returning the last token's
    /// post-`output_norm` hidden state. Extends `cache.seq_len` one slot
    /// per successful token (a mid-batch error leaves the cache
    /// consistent up to the last completed token).
    ///
    /// PERF TRACKING (Plan 3): prefill is O(positions) sequential
    /// per-token forwards and each call re-splits the expert union (see
    /// [`V41LayerWork`]) — the Plan-3 cross-call expert cache + batched
    /// prefill work targets both; correctness here must not be traded for
    /// it.
    fn final_hidden_with_cache(
        &self,
        tokens: &[u32],
        cache: &mut DeepSeekV41Cache,
        backend: &dyn Backend,
    ) -> ModelResult<Tensor> {
        if tokens.is_empty() {
            return Err(ModelError::ConfigError("empty token slice".into()));
        }
        if cache.seq_len + tokens.len() > cache.max_seq_len {
            return Err(ModelError::ContextLengthExceeded {
                current: cache.seq_len + tokens.len(),
                max: cache.max_seq_len,
            });
        }
        if self.config.num_experts_per_token == 0 {
            return Err(ModelError::ConfigError(
                "V41 needs a nonzero expert_used_count for MoE routing".into(),
            ));
        }
        if cache.prepared.is_none() {
            cache.prepared = Some(V41SeqPrep::prepare(self)?);
        }
        // Engram hash history is sized to the sequence, like the
        // prepared weights it is built once per cache and survives
        // `reset()` (which zeroes it). Lazily here — not in
        // `create_cache` — so tables attached after context creation
        // still engage on the next forward.
        if self.engram_attached.is_some() && cache.engram_hash.is_none() {
            cache.engram_hash = Some(NgramHashState::new(cache.max_seq_len));
        }
        let (rope_dim, dense_rope, compress_rope) = v41_rope_tables(&self.config, self.head_dim)?;
        if cache.layers.len() != self.layers.len() {
            return Err(ModelError::ConfigError(format!(
                "V41 cache has {} layers for a {}-layer model",
                cache.layers.len(),
                self.layers.len()
            )));
        }
        let mut works = self.prepare_works(&dense_rope, &compress_rope)?;
        let hidden = self.config.hidden_size;
        let mult = self.hc_mult;
        // Chained pre-mix: the identity mix selects stream 0 for the
        // first layer's attention (reference `make_identity_pre_mix`).
        let mut pre_mix = vec![0.0f32; mult];
        pre_mix[0] = 1.0;
        let mut last_streams = vec![0.0f32; mult * hidden];
        for &token in tokens.iter() {
            // Every position restarts from identity (reference
            // `Transformer.forward` calls `make_identity_pre_mix` per
            // position): without this, tokens 2..n would feed layer-0
            // attention the previous token's final-layer FFN mix.
            pre_mix.fill(0.0);
            pre_mix[0] = 1.0;
            let position = cache.seq_len;
            // Engram hashes are computed once per token (the call
            // advances the hash cache), then sliced per layer inside
            // `run_token` — hashing once per engram layer would record
            // the token twice and shift every later n-gram. Text-only
            // inference has no image spans, so the mask is always `None`
            // (every position participates). Computed here rather than
            // in `run_token` because that function holds `cache.prepared`
            // borrowed across its layer loop.
            let engram_hashes = if self.engram_attached.is_some() {
                let state = cache.engram_hash.as_mut().ok_or_else(|| {
                    ModelError::ConfigError("V41 engram attached but hash state missing".into())
                })?;
                Some(state.hash_positions(&[token], position))
            } else {
                None
            };
            last_streams = self.run_token(
                token,
                position,
                &mut pre_mix,
                &mut works,
                cache,
                backend,
                rope_dim,
                engram_hashes.as_ref(),
            )?;
            cache.seq_len += 1;
        }
        // The final streams collapse with the last layer's FFN mix (the
        // reference's trailing `hc_pre`); there are no `output_hc_*`
        // tensors.
        let collapsed = v41_hc_pre(&last_streams, &pre_mix, mult, hidden)?;
        let head_t = Tensor::from_f32(&collapsed, vec![hidden])?;
        let mut hidden_normed = Tensor::zeros(vec![hidden], DType::F32);
        self.output_norm
            .forward(&head_t, &mut hidden_normed, backend)
            .map_err(ModelError::Backend)?;
        if hidden_normed.as_f32()?.iter().any(|v| !v.is_finite()) {
            return Err(ModelError::ConfigError(
                "V41 final hidden state is non-finite (corrupt weights?)".into(),
            ));
        }
        Ok(hidden_normed)
    }

    /// Run one token through every layer at `position`, threading the
    /// chained `pre_mix` (attention reads the previous mix, the FFN reads
    /// the current attention's mix, and the outgoing mix is the current
    /// FFN's). Returns the `[hc_mult * hidden]` output streams.
    ///
    /// `engram_hashes` is this token's hash slice (`None` unless tables
    /// are attached), computed once per token by the caller — see
    /// `final_hidden_with_cache`.
    #[allow(clippy::too_many_arguments)]
    fn run_token(
        &self,
        token: u32,
        position: usize,
        pre_mix: &mut Vec<f32>,
        works: &mut [V41LayerWork],
        cache: &mut DeepSeekV41Cache,
        backend: &dyn Backend,
        rope_dim: usize,
        engram_hashes: Option<&Vec<Vec<Vec<i64>>>>,
    ) -> ModelResult<Vec<f32>> {
        let hidden = self.config.hidden_size;
        let mult = self.hc_mult;
        let prep = cache.prepared.as_ref().ok_or_else(|| {
            ModelError::ConfigError("V41 forward ran without prepared weights".into())
        })?;
        let emb = Self::embed_token_prep(prep, token, hidden)?;
        let mut streams = emb.repeat(mult);
        let top_k = self.config.num_experts_per_token;
        for (li, layer) in self.layers.iter().enumerate() {
            // Reference `Transformer.forward`: the engram transform runs
            // on the incoming streams BEFORE the block's attention/FFN.
            // Attached tables run the real block; without them the layer
            // is identity (loud once per process).
            if layer.is_engram {
                match (&self.engram_attached, engram_hashes) {
                    (Some(eng), Some(hashes)) => {
                        let ord = self.engram_ordinal(li).ok_or_else(|| {
                            ModelError::ConfigError(format!(
                                "V41 layer {li} is flagged engram but absent from engram_layer_ids"
                            ))
                        })?;
                        streams = eng.transform(ord, streams, &hashes[0]);
                    }
                    _ => {
                        ENGRAM_FWD_WARNED.call_once(|| {
                            tracing::warn!(
                                "V41 engram transform is STUBBED (identity) on layers {:?}: \
                                 tables attach in Plan 4",
                                self.config
                                    .v41_attn
                                    .as_ref()
                                    .map(|v| v.engram_layer_ids.clone())
                                    .unwrap_or_default()
                            );
                        });
                    }
                }
            }
            let lp = &prep.layers[li];
            // Attention sub-block: mixes from the streams, input from the
            // previous (chained) mix.
            let attn_coeffs = v41_hc_mixes(
                &streams,
                &lp.hc_attn_fn,
                &lp.hc_attn_base,
                &lp.hc_attn_scale,
                mult,
                hidden,
                self.config.norm_eps,
                V41_HC_SINKHORN_ITERS,
                V41_HC_EPS,
            )?;
            let attn_in = v41_hc_pre(&streams, pre_mix, mult, hidden)?;
            let attn_in_t = Tensor::from_f32(&attn_in, vec![hidden])?;
            let mut a_norm = Tensor::zeros(vec![hidden], DType::F32);
            layer
                .attn_norm
                .forward(&attn_in_t, &mut a_norm, backend)
                .map_err(ModelError::Backend)?;
            let attn_out = self.attn_step(
                li,
                layer,
                a_norm.as_f32()?,
                position,
                &mut works[li],
                &mut cache.layers,
                &mut cache.shared,
                backend,
                rope_dim,
                &lp.sinks,
            )?;
            streams = v41_hc_post(
                &streams,
                &attn_out,
                &attn_coeffs.post,
                &attn_coeffs.comb,
                mult,
                hidden,
            )?;
            // FFN sub-block: mixes from the post-attention streams, input
            // from the current attention's mix; the outgoing mix is this
            // FFN's (chained into the next layer's attention).
            let ffn_coeffs = v41_hc_mixes(
                &streams,
                &lp.hc_ffn_fn,
                &lp.hc_ffn_base,
                &lp.hc_ffn_scale,
                mult,
                hidden,
                self.config.norm_eps,
                V41_HC_SINKHORN_ITERS,
                V41_HC_EPS,
            )?;
            let ffn_in = v41_hc_pre(&streams, &attn_coeffs.pre, mult, hidden)?;
            let ffn_in_t = Tensor::from_f32(&ffn_in, vec![hidden])?;
            let mut f_norm = Tensor::zeros(vec![hidden], DType::F32);
            layer
                .ffn_norm
                .forward(&ffn_in_t, &mut f_norm, backend)
                .map_err(ModelError::Backend)?;
            let moe_out = self.moe_step(
                li,
                layer,
                lp,
                f_norm.as_f32()?,
                top_k,
                backend,
                &mut works[li],
            )?;
            streams = v41_hc_post(
                &streams,
                &moe_out,
                &ffn_coeffs.post,
                &ffn_coeffs.comb,
                mult,
                hidden,
            )?;
            *pre_mix = ffn_coeffs.pre;
        }
        Ok(streams)
    }

    /// One layer's CSA2 attention over the post-norm vector `a` at
    /// `position`: Q + window KV + compressor/indexer + sparse attend +
    /// grouped-O. Sequential driving keeps every read causal: the window
    /// holds only past positions, pooled counts derive from `position`,
    /// and the indexer scores exactly the published slots.
    #[allow(clippy::too_many_arguments)]
    fn attn_step(
        &self,
        li: usize,
        layer: &DeepSeekV41Layer,
        a: &[f32],
        position: usize,
        work: &mut V41LayerWork,
        caches: &mut [DeepSeekV41LayerCache],
        shared: &mut SharedAttentionRuntime,
        backend: &dyn Backend,
        rope_dim: usize,
        sinks: &Tensor,
    ) -> ModelResult<Vec<f32>> {
        let p = format!("blk.{li}");
        let hidden = self.config.hidden_size;
        let n_heads = self.config.num_heads;
        let head_dim = self.head_dim;
        let ratio = layer.compress_ratio as usize;

        // Query: wq_a -> norm -> wq_b, roped per head at `position` with
        // this layer's table (compress table iff ratio > 0).
        let a_t = Tensor::from_f32(a, vec![hidden])?;
        let mut qr_t = Tensor::zeros(vec![self.q_lora_rank], DType::F32);
        work.q_a
            .forward(&a_t, &mut qr_t, backend)
            .map_err(ModelError::Backend)?;
        let mut qr_n = Tensor::zeros(vec![self.q_lora_rank], DType::F32);
        work.q_norm
            .forward(&qr_t, &mut qr_n, backend)
            .map_err(ModelError::Backend)?;
        let qr = qr_n.as_f32()?.to_vec();
        let mut q_t = Tensor::zeros(vec![n_heads * head_dim], DType::F32);
        work.q_b
            .forward(&qr_n, &mut q_t, backend)
            .map_err(ModelError::Backend)?;
        {
            let q = q_t.as_f32_mut()?;
            for h in 0..n_heads {
                csa2_rope_in_place(
                    &mut q[h * head_dim..(h + 1) * head_dim],
                    head_dim,
                    rope_dim,
                    position,
                    &work.rope,
                    false,
                )?;
            }
        }
        let q = q_t.as_f32()?.to_vec();

        // Window KV: norm(wkv(a)), roped at `position`, filed into the
        // ring (the write guard enforces strictly sequential positions).
        let mut kv_t = Tensor::zeros(vec![head_dim], DType::F32);
        work.wkv
            .forward(&a_t, &mut kv_t, backend)
            .map_err(ModelError::Backend)?;
        let mut kv_n = Tensor::zeros(vec![head_dim], DType::F32);
        work.kv_norm
            .forward(&kv_t, &mut kv_n, backend)
            .map_err(ModelError::Backend)?;
        let mut kv = kv_n.as_f32()?.to_vec();
        csa2_rope_in_place(&mut kv, head_dim, rope_dim, position, &work.rope, false)?;
        caches[li].window.write(kv, position).map_err(|e| {
            ModelError::ConfigError(format!("{p} window write at pos {position}: {e}"))
        })?;
        let window_keys = caches[li].window.ordered();
        let offset = window_keys.len();

        // Compressor (kv_source layers): pool boundaries publish a roped
        // latent into this layer's OWN buffer (mirroring the reference's
        // per-layer `compress_kv_cache`) plus the shared last-writer
        // mirror; the indexer consumes the unroped form first.
        let mut latent: Option<Vec<f32>> = None;
        if layer.is_kv_source {
            let comp = work.compressor.as_ref().ok_or_else(|| {
                ModelError::ConfigError(format!("{p}: kv_source without a compressor"))
            })?;
            let state = caches[li].compressor_state.as_mut().ok_or_else(|| {
                ModelError::ConfigError(format!("{p}: kv_source without compressor state"))
            })?;
            if let Some((slot, pooled)) = comp.step(a, position, state, backend)? {
                // A latent stands for the first token of its group
                // (`pos + 1 - ratio`), roped with the compress table.
                let mut roped = pooled.clone();
                csa2_rope_in_place(
                    &mut roped,
                    head_dim,
                    rope_dim,
                    position + 1 - ratio,
                    &work.rope,
                    false,
                )?;
                let own = &mut caches[li].compressed;
                if slot > own.len() {
                    return Err(ModelError::ConfigError(format!(
                        "{p}: compressor slot {slot} skips past {len} published",
                        len = own.len()
                    )));
                }
                if slot == own.len() {
                    own.push(roped.clone());
                } else {
                    own[slot] = roped.clone();
                }
                // Shared last-writer mirror (Task 3's caller-populated
                // contract; consumers read their resolved source buffer
                // directly — see below).
                if slot > shared.compress_kv.len() {
                    return Err(ModelError::ConfigError(format!(
                        "{p}: shared compress slot {slot} skips past {}",
                        shared.compress_kv.len()
                    )));
                }
                if slot == shared.compress_kv.len() {
                    shared.compress_kv.push(roped);
                } else {
                    shared.compress_kv[slot] = roped;
                }
                latent = Some(pooled);
            }
        }

        // Compressed selection: index sources run their own indexer
        // (against their resolved owner's key history, swapped in for
        // the call); other layers reuse the last published selection.
        let comp_slots: Vec<u32> = if layer.is_index_source {
            let idxr = work.indexer.as_ref().ok_or_else(|| {
                ModelError::ConfigError(format!("{p}: index_source without an indexer"))
            })?;
            match work.idx_owner {
                Some(owner) => {
                    // Swap in the owner's key history so `select` scores
                    // exactly it (then swap back): O(1), and the only
                    // writer of either buffer inside the call is `select`
                    // itself, publishing the fresh key when due.
                    std::mem::swap(&mut shared.index_k, &mut caches[owner].index_keys);
                    let out =
                        idxr.select(a, &qr, latent.as_deref(), position, offset, shared, backend);
                    std::mem::swap(&mut shared.index_k, &mut caches[owner].index_keys);
                    out.map_err(|e| {
                        ModelError::ConfigError(format!("{p} indexer at pos {position}: {e}"))
                    })?
                }
                // No index-key owner below this layer: still runs `select`
                // against the held `shared.index_k` (not window-only).
                // Unreachable on the real schedule, where every compressed
                // layer has an index source below it.
                None => idxr
                    .select(a, &qr, latent.as_deref(), position, offset, shared, backend)
                    .map_err(|e| {
                        ModelError::ConfigError(format!("{p} indexer at pos {position}: {e}"))
                    })?,
            }
        } else if ratio == 0 {
            Vec::new()
        } else {
            let compress_len = (position + 1)
                .checked_div(ratio)
                .ok_or_else(|| ModelError::ConfigError(format!("{p}: ratio is 0")))?;
            if compress_len == 0 {
                Vec::new()
            } else {
                if shared.topk_idxs.is_empty() {
                    return Err(ModelError::ConfigError(format!(
                        "{p}: {compress_len} compressed positions but no index source \
                         has published a selection yet"
                    )));
                }
                for &s in &shared.topk_idxs {
                    if s < offset as u32 || s >= (offset + compress_len) as u32 {
                        return Err(ModelError::ConfigError(format!(
                            "{p}: reused topk idx {s} outside window {offset} + \
                             {compress_len} compressed slots"
                        )));
                    }
                }
                shared.topk_idxs.clone()
            }
        };

        // Assemble keys: the valid window plus the SELECTED compressed
        // slots from this layer's resolved source buffer (selection is
        // encoded by which keys are passed — order is irrelevant).
        let mut keys: Vec<&[f32]> = Vec::with_capacity(offset + comp_slots.len());
        keys.extend(window_keys);
        if !comp_slots.is_empty() {
            let src = work.kv_src.ok_or_else(|| {
                ModelError::ConfigError(format!(
                    "{p}: compressed selection with no kv_source below layer {li}"
                ))
            })?;
            let buf = &caches[src].compressed;
            let compress_len = (position + 1) / ratio.max(1);
            if buf.len() < compress_len {
                return Err(ModelError::ConfigError(format!(
                    "{p}: source layer {src} holds {} compressed slots, need {compress_len}",
                    buf.len()
                )));
            }
            for s in &comp_slots {
                let slot = (*s as usize).checked_sub(offset).ok_or_else(|| {
                    ModelError::ConfigError(format!("{p}: topk idx {s} < offset {offset}"))
                })?;
                if slot >= compress_len {
                    return Err(ModelError::ConfigError(format!(
                        "{p}: topk slot {slot} beyond {compress_len} visible compressed positions"
                    )));
                }
                keys.push(&buf[slot]);
            }
        } else if ratio != 0 {
            // No selection (pooled == 0 this early): the source buffer
            // must still cover the visible prefix (usually empty too).
            let src = work.kv_src.ok_or_else(|| {
                ModelError::ConfigError(format!(
                    "{p}: compressing layer with no kv_source below layer {li}"
                ))
            })?;
            let compress_len = (position + 1) / ratio.max(1);
            if caches[src].compressed.len() < compress_len {
                return Err(ModelError::ConfigError(format!(
                    "{p}: source layer {src} holds {} compressed slots, need {compress_len}",
                    caches[src].compressed.len()
                )));
            }
        }
        let sinks = sinks.as_f32()?;
        if sinks.len() != n_heads {
            return Err(ModelError::ConfigError(format!(
                "{p}: {} sinks != {n_heads} heads",
                sinks.len()
            )));
        }
        let scale = (head_dim as f32).powf(-0.5);
        let mut o = csa2_attend(&q, &keys, sinks, scale);
        // The output carries the query's rotation; remove it (reference:
        // `apply_rotary_emb(o[..., -rd:], freqs, inverse=True)`).
        for h in 0..n_heads {
            csa2_rope_in_place(
                &mut o[h * head_dim..(h + 1) * head_dim],
                head_dim,
                rope_dim,
                position,
                &work.rope,
                true,
            )?;
        }
        csa2_grouped_o(
            &o,
            &layer.attn_output_a,
            &work.wo_b,
            self.config
                .v41_attn
                .as_ref()
                .map(|v| v.o_groups)
                .unwrap_or(0),
            backend,
        )
    }

    /// One layer's MoE over the post-norm vector `f`: route with the
    /// hoisted router/bias, run the selected experts plus the shared
    /// expert through the stock [`LocalExpertExecutor`]. Resident layers
    /// union-split the newly selected experts from the fused tensors;
    /// streamed layers resolve them through the [`ExpertBank`] (`get_many`
    /// fetch) — both accumulate in selection order, identically.
    /// `top_k` rides the config (`expert_used_count`), never a constant.
    //
    // `too_many_arguments` allowed: single call-site layer step threading
    // the model's layer, its prepared weights, and its per-forward work
    // entry; folding would just move the same params down.
    #[allow(clippy::too_many_arguments)]
    fn moe_step(
        &self,
        li: usize,
        layer: &DeepSeekV41Layer,
        lp: &V41LayerPrep,
        f: &[f32],
        top_k: usize,
        backend: &dyn Backend,
        work: &mut V41LayerWork,
    ) -> ModelResult<Vec<f32>> {
        let p = format!("blk.{li}");
        let (idx, weights) = v41_route(f, &lp.router, &lp.bias, top_k)?;
        // Plan-3 expert-parallel: the local range is dense per layer
        // (split once at enable time) and the remotes are connected
        // workers; the sharded executor groups this selection by owner and
        // combines in selection order — bit-identical to the local path
        // below. The sync→async bridge needs the multi-thread runtime the
        // engine checked at load.
        #[cfg(feature = "distributed")]
        if let Some(xp) = self.expert_parallel.as_ref() {
            let local = xp.local_experts.get(li).ok_or_else(|| {
                ModelError::ConfigError(format!(
                    "{p}: expert-parallel holds no local experts for this layer"
                ))
            })?;
            let exec = crate::distributed::expert::ShardedExpertExecutor::new(
                LocalExpertExecutor {
                    experts: local,
                    shared: &work.shared_exp,
                    backend,
                },
                (xp.local_range.start as usize)..(xp.local_range.end as usize),
                xp.remotes.clone(),
                li as u32,
                xp.timeout,
            )?;
            return exec.run_experts(f, &idx, &weights);
        }
        let hidden = self.config.hidden_size;
        if let Some(bank) = layer.expert_bank.as_ref() {
            let resolved = bank.resolve(&idx).map_err(ModelError::Backend)?;
            let f_t = Tensor::from_f32(f, vec![hidden])?;
            let mut out = vec![0.0f32; hidden];
            for (position, (&id, &w)) in idx.iter().zip(weights.iter()).enumerate() {
                let y = resolved
                    .expert(position, id)
                    .forward(&f_t, backend)
                    .map_err(ModelError::Backend)?;
                let y = y.as_f32()?;
                for (o, &e) in out.iter_mut().zip(y.iter()) {
                    *o += w * e;
                }
            }
            let s = work
                .shared_exp
                .forward(&f_t, backend)
                .map_err(ModelError::Backend)?;
            let s = s.as_f32()?;
            for (o, &e) in out.iter_mut().zip(s.iter()) {
                *o += e;
            }
            return Ok(out);
        }
        let (gate_t, up_t, down_t) = match (
            layer.ffn_gate_exps.as_ref(),
            layer.ffn_up_exps.as_ref(),
            layer.ffn_down_exps.as_ref(),
        ) {
            (Some(g), Some(u), Some(d)) => (g, u, d),
            _ => {
                return Err(ModelError::ConfigError(format!(
                    "{p}: resident MoE without fused expert tensors \
                     and without a streamed expert bank"
                )));
            }
        };
        let inter = self.config.expert_intermediate_size;
        let n_exp = self.config.num_experts;
        for &id in &idx {
            if !work.union_ids.contains(&id) {
                let expert =
                    v41_split_one_expert(gate_t, up_t, down_t, id, n_exp, hidden, inter, &p)?;
                work.union_ids.push(id);
                work.union_experts.push(expert);
            }
        }
        let remapped: Vec<usize> = idx
            .iter()
            .map(|id| {
                work.union_ids.iter().position(|u| u == id).ok_or_else(|| {
                    ModelError::ConfigError(format!("{p}: union misses selected expert {id}"))
                })
            })
            .collect::<ModelResult<Vec<_>>>()?;
        LocalExpertExecutor {
            experts: &work.union_experts,
            shared: &work.shared_exp,
            backend,
        }
        .run_experts(f, &remapped, &weights)
    }
}

/// DSpark/MTP checkpoint namespace probes. The reference stores every
/// DSpark draft stage under `mtp.*`; Plan 2 runs without draft, so any
/// hit refuses the load loudly. The exact per-tensor MTP inventory lands
/// with the Plan 5 converter — extend this list then, never silently
/// accept a draft-carrying file before that.
const MTP_PROBE_TENSORS: &[&str] = &["mtp.embed", "mtp.head", "mtp.0.attn_norm", "mtp.0.ffn_norm"];

/// Refuse draft-carrying checkpoints: Plan 2 runs without DSpark, and a
/// draft stage silently ignored would generate with the wrong acceptance
/// path rather than erroring.
fn reject_dspark_tensors(source: &dyn crate::model::ModelSource) -> ModelResult<()> {
    for name in MTP_PROBE_TENSORS {
        if source.try_load_tensor(name)?.is_some() {
            return Err(ModelError::ConfigError(format!(
                "checkpoint carries DSpark draft tensor {name}; \
                 Plan 2 runs without draft (DSpark verify lands in Plan 4)"
            )));
        }
    }
    Ok(())
}

/// Check `tensor` has exactly `expected` shape, naming the tensor on
/// mismatch.
fn expect_shape(tensor: &Tensor, name: &str, expected: &[usize]) -> ModelResult<()> {
    if tensor.shape() != expected {
        return Err(ModelError::TensorShapeMismatch {
            name: name.into(),
            expected: expected.to_vec(),
            got: tensor.shape().to_vec(),
        });
    }
    Ok(())
}

/// Load one weight tensor (`blk.{i}.{name}`); shape checks happen at the
/// call site where the config-derived expectation lives.
fn load_v41_weight(
    source: &dyn crate::model::ModelSource,
    prefix: &str,
    name: &str,
) -> ModelResult<Tensor> {
    source.load_tensor(&format!("{prefix}.{name}"))
}

/// Load a norm scale as F32. Dense GGUF checkpoints store norm weights in
/// BF16/F16 (the staged file's are BF16), but the F32-only `rms_norm`
/// kernel rejects them with `DType mismatch: expected F32, got BF16` at
/// the first forward. Matmul weights keep their native dtype (the
/// `Linear`/`MoeExpert`/`vec_mat_q` path dequants on the fly); norm
/// scales are converted once here so the hot path stays allocation-free.
fn load_v41_norm(
    source: &dyn crate::model::ModelSource,
    prefix: &str,
    name: &str,
) -> ModelResult<Tensor> {
    let t = load_v41_weight(source, prefix, name)?;
    crate::model::deepseek::tensor_to_f32(t)
}

/// Solve the hyper-connection multiplier from an `hc_*_base` length:
/// `base_len = mult * (mult + 2)`, i.e. `mult = -1 + sqrt(1 + base_len)`,
/// requiring an exact integer solution. Derived from the checkpoint
/// because the generic loader leaves `config.mhc` empty on a V41 arch.
/// The float sqrt is only a starting point: the `±2` neighbourhood search
/// keeps the solve exact for lengths beyond f64's integer precision.
fn solve_hc_mult(base_len: usize, tensor_name: &str) -> ModelResult<usize> {
    let disc = base_len
        .checked_add(1)
        .ok_or_else(|| ModelError::ConfigError(format!("{tensor_name} len overflow")))?;
    let approx = (disc as f64).sqrt() as usize;
    let lo = approx.saturating_sub(2);
    let hi = approx.saturating_add(2);
    let root = (lo..=hi).find(|&r| r.checked_mul(r) == Some(disc));
    match root {
        Some(r) if r >= 2 => Ok(r - 1),
        _ => Err(ModelError::ConfigError(format!(
            "{tensor_name} len {base_len} is not mult*(mult+2) for any mult >= 1"
        ))),
    }
}

/// Assemble a [`DeepSeekV41Model`] from any [`crate::model::ModelSource`].
///
/// Loads and shape-validates every tensor in the module-level inventory
/// map against the parsed config (see the module docs for the exact
/// shape formulas, pinned against the reference `Attention` / `Gate` /
/// `Expert` / `Block` constructors and the real MixedQ2 inventory).
/// Engram layers (from `engram_layer_ids`) set the stub flag with a
/// per-build [`tracing::warn!`]; DSpark/MTP tensors refuse the load.
pub fn build_deepseek_v41_model(
    source: &dyn crate::model::ModelSource,
) -> ModelResult<DeepSeekV41Model> {
    build_deepseek_v41_model_inner(source, false)
}

/// Build a V41 coordinator for Plan-3 expert-parallel (star): all dense
/// weights plus ONLY the `local_range` experts resident, sliced straight
/// from the GGUF's mmap bytes via the shared range-loading path
/// (`crate::model::moe::load_owned_expert_range`, the same slicing the
/// expert workers use).
///
/// The fused `ffn_*_exps` tensors are never materialized — not even
/// transiently: `skip_fused_experts` leaves them `None` at layer-build
/// time (the full ~190 GB fused set peaked the coordinator on the live
/// run), and [`DeepSeekV41Model::enable_expert_parallel`] refuses a model
/// that still holds them. Gated strictly on expert-parallel mode: the
/// single-node path above always passes `false` and is byte-identical.
#[cfg(feature = "distributed")]
pub fn build_deepseek_v41_model_for_expert_parallel(
    source: &dyn crate::model::ModelSource,
    gguf: &crate::gguf::GgufFile,
    local_range: std::ops::Range<u32>,
    remotes: Vec<crate::distributed::expert::RemoteExpert>,
    timeout: std::time::Duration,
) -> ModelResult<DeepSeekV41Model> {
    let mut model = build_deepseek_v41_model_inner(source, true)?;
    model.enable_expert_parallel(gguf, local_range, remotes, timeout)?;
    Ok(model)
}

fn build_deepseek_v41_model_inner(
    source: &dyn crate::model::ModelSource,
    skip_fused_experts: bool,
) -> ModelResult<DeepSeekV41Model> {
    let config = source.config().clone();
    if source.architecture() != Architecture::DeepSeekV41 {
        return Err(ModelError::ConfigError(format!(
            "build_deepseek_v41_model needs DeepSeekV41, got {:?}",
            source.architecture()
        )));
    }
    let v41 = config.v41_attn.clone().ok_or_else(|| {
        ModelError::MissingMetadata("deepseek4 compress schedule (v41_attn) is required".into())
    })?;
    // Builder-scoped anti-absurdity caps (generous headroom over real
    // values: hidden 5120, 40 layers): a crafted file must not reach the
    // unchecked allocations below.
    if config.max_seq_len > 1usize << 24 {
        return Err(ModelError::InvalidMetadata {
            key: "deepseek4.context_length".into(),
            message: format!(
                "max_seq_len {} exceeds V41 builder cap {}",
                config.max_seq_len,
                1usize << 24
            ),
        });
    }
    if config.hidden_size > 65536 {
        return Err(ModelError::InvalidMetadata {
            key: "deepseek4.embedding_length".into(),
            message: format!(
                "hidden_size {} exceeds V41 builder cap 65536",
                config.hidden_size
            ),
        });
    }
    if config.num_layers == 0 {
        return Err(ModelError::ConfigError(
            "V41 needs at least one layer".into(),
        ));
    }
    if v41.compress_ratios.len() < config.num_layers {
        return Err(ModelError::ConfigError(format!(
            "v41 compress schedule len {} < num_layers {}",
            v41.compress_ratios.len(),
            config.num_layers
        )));
    }
    // The shared-KV dim is square: key and value lengths must both equal
    // the per-head dim the layer attends over.
    if config.key_length != config.value_length {
        return Err(ModelError::ConfigError(format!(
            "V41 needs key_length == value_length, got {} and {}",
            config.key_length, config.value_length
        )));
    }
    let head_dim = config.key_length;
    if head_dim == 0 {
        return Err(ModelError::ConfigError("V41 head_dim is 0".into()));
    }
    if v41.o_groups == 0 || v41.o_lora_rank == 0 {
        return Err(ModelError::ConfigError(format!(
            "V41 needs nonzero o_groups and o_lora_rank, got {} and {}",
            v41.o_groups, v41.o_lora_rank
        )));
    }
    if config.num_experts == 0 || config.expert_intermediate_size == 0 {
        return Err(ModelError::ConfigError(format!(
            "V41 is always MoE: need nonzero expert_count and expert_feed_forward_length, got {} and {}",
            config.num_experts, config.expert_intermediate_size
        )));
    }

    reject_dspark_tensors(source)?;

    // Hyper-connection multiplier from layer 0's base length; every other
    // layer's hc shapes are checked against it below.
    let hc_probe = source.load_tensor("blk.0.hc_attn_base")?;
    let hc_mult = solve_hc_mult(hc_probe.numel(), "blk.0.hc_attn_base")?;
    if hc_mult > 64 {
        return Err(ModelError::InvalidMetadata {
            key: "deepseek4.hyper_connection.count".into(),
            message: format!("hc mult {hc_mult} exceeds V41 builder cap 64"),
        });
    }

    let token_embd = source.load_tensor("token_embd")?;
    expect_shape(
        &token_embd,
        "token_embd",
        &[config.hidden_size, config.vocab_size],
    )?;

    let mut layers = Vec::with_capacity(config.num_layers);
    let mut q_lora_rank: Option<usize> = None;
    for layer_idx in 0..config.num_layers {
        let layer = build_v41_layer(
            source,
            layer_idx,
            &config,
            &v41,
            head_dim,
            hc_mult,
            skip_fused_experts,
        )?;
        // The Q-LoRA rank rides no V41 metadata key: derive it from layer
        // 0's `attn_q_a` and require every layer (and its indexer) to
        // agree with it.
        let ql = layer.attn_q_a.shape()[1];
        match q_lora_rank {
            None => q_lora_rank = Some(ql),
            Some(first) if first == ql => {}
            Some(first) => {
                return Err(ModelError::TensorShapeMismatch {
                    name: format!("blk.{layer_idx}.attn_q_a"),
                    expected: vec![config.hidden_size, first],
                    got: layer.attn_q_a.shape().to_vec(),
                });
            }
        }
        layers.push(layer);
    }
    let q_lora_rank = q_lora_rank
        .ok_or_else(|| ModelError::ConfigError("V41 derived an empty Q-LoRA rank".into()))?;

    let output_norm = RMSNorm::new(
        crate::model::deepseek::tensor_to_f32(source.load_tensor("output_norm")?)?,
        config.norm_eps,
    )?;
    expect_shape(&output_norm.weight, "output_norm", &[config.hidden_size])?;
    let lm_weight = source.load_tensor("output")?;
    let output_weight = Linear::new(lm_weight, None)?;
    if output_weight.in_features != config.hidden_size
        || output_weight.out_features != config.vocab_size
    {
        return Err(ModelError::TensorShapeMismatch {
            name: "output".into(),
            expected: vec![config.hidden_size, config.vocab_size],
            got: output_weight.weight.shape().to_vec(),
        });
    }

    let engram_stubbed = !v41.engram_layer_ids.is_empty();
    if engram_stubbed {
        // Per build, not warn-once: a process-wide `Once` would swallow
        // this for a second `Engine::load` with different engram ids, and
        // a build runs once per load (never hot), so unconditional is
        // cheap. The per-token forward path keeps its own `Once`
        // ([`ENGRAM_FWD_WARNED`]) because that site runs per position.
        // (No `tracing_test`-style capture harness exists in this repo —
        // `Cargo.toml` has no such dev-dependency and no warn-count hook —
        // so the two-builds-two-warnings contract is structural, not
        // asserted by a test.)
        tracing::warn!(
            "V41 engram layers {:?} are STUBBED (identity) until Plan 4: \
             the GGUF carries no engram tables",
            v41.engram_layer_ids
        );
    }

    Ok({
        let mut model = DeepSeekV41Model {
            config,
            architecture: Architecture::DeepSeekV41,
            layers,
            token_embd,
            output_norm,
            output_weight,
            q_lora_rank,
            head_dim,
            hc_mult,
            engram_stubbed,
            engram_attached: None,
            #[cfg(feature = "distributed")]
            expert_parallel: None,
        };
        // Task 4: the ST sidecar is not part of the GGUF, so tables
        // attach after the build when `LLAMA_RS_ENGRAM_DIR` names one.
        // Absent/unusable sidecar keeps the stubbed warnings above.
        maybe_attach_engram_sidecar(&mut model);
        model
    })
}

/// Build one V41 layer: norms, attention weights (+ compressor/indexer per
/// the kv/index source lists), MoE weights, hyper-connection weights.
///
/// `skip_fused_experts` is the expert-parallel coordinator mode (Plan 3):
/// the fused `ffn_*_exps` tensors stay `None` (the owned local range is
/// sliced from GGUF bytes afterwards) instead of loading resident. The
/// single-node path always passes `false`.
fn build_v41_layer(
    source: &dyn crate::model::ModelSource,
    layer_idx: usize,
    config: &ModelConfig,
    v41: &crate::model::V41AttnConfig,
    head_dim: usize,
    hc_mult: usize,
    skip_fused_experts: bool,
) -> ModelResult<DeepSeekV41Layer> {
    let hidden = config.hidden_size;
    let heads = config.num_heads;
    let n_exp = config.num_experts;
    let inter = config.expert_intermediate_size;
    let p = format!("blk.{layer_idx}");

    let ratio = *v41.compress_ratios.get(layer_idx).ok_or_else(|| {
        ModelError::ConfigError(format!(
            "v41 compress schedule len {} < layer index {layer_idx}",
            v41.compress_ratios.len()
        ))
    })?;
    if ratio > 2 {
        return Err(ModelError::ConfigError(format!(
            "v41 compress_ratios[{layer_idx}] = {ratio} (expected 0, 1, or 2)"
        )));
    }
    let is_kv_source = v41.kv_source.contains(&(layer_idx as u32));
    let is_index_source = v41.index_source.contains(&(layer_idx as u32));
    let is_engram = v41.engram_layer_ids.contains(&(layer_idx as u32));
    // A kv_source layer with ratio 0 owns nothing to compress, and an
    // index_source layer with ratio 0 divides by zero in `(pos + 1) /
    // ratio` — both are file bugs the forward could only avenge with a
    // mid-generation panic, so the builder refuses them by name.
    if is_kv_source && ratio == 0 {
        return Err(ModelError::ConfigError(format!(
            "v41 layer {layer_idx} is a kv_source with compress ratio 0"
        )));
    }
    if is_index_source && ratio != 1 && ratio != 2 {
        return Err(ModelError::ConfigError(format!(
            "v41 layer {layer_idx} is an index_source with compress ratio {ratio} (expected 1 or 2)"
        )));
    }

    let attn_norm = RMSNorm::new(load_v41_norm(source, &p, "attn_norm")?, config.norm_eps)?;
    expect_shape(&attn_norm.weight, &format!("{p}.attn_norm"), &[hidden])?;
    let ffn_norm = RMSNorm::new(load_v41_norm(source, &p, "ffn_norm")?, config.norm_eps)?;
    expect_shape(&ffn_norm.weight, &format!("{p}.ffn_norm"), &[hidden])?;

    // Attention core (every layer): shapes from the reference `Attention`
    // constructor (`wq_a`: dim -> q_lora; `wq_b`: q_lora ->
    // heads*head_dim; `wkv`: dim -> head_dim; grouped `wo_a`/`wo_b`).
    let attn_q_a = load_v41_weight(source, &p, "attn_q_a")?;
    // GGUF `[hidden, q_lora]`: the rank is the SECOND axis (the Q-LoRA
    // rank rides no V41 metadata key, so the checkpoint shape is the
    // source of truth).
    let q_lora = attn_q_a.shape().get(1).copied().unwrap_or(0);
    expect_shape(&attn_q_a, &format!("{p}.attn_q_a"), &[hidden, q_lora])?;
    let attn_q_b = load_v41_weight(source, &p, "attn_q_b")?;
    let heads_x_hd = heads
        .checked_mul(head_dim)
        .ok_or_else(|| ModelError::ConfigError("V41 heads*head_dim overflow".into()))?;
    expect_shape(&attn_q_b, &format!("{p}.attn_q_b"), &[q_lora, heads_x_hd])?;
    let attn_kv = load_v41_weight(source, &p, "attn_kv")?;
    expect_shape(&attn_kv, &format!("{p}.attn_kv"), &[hidden, head_dim])?;
    let attn_sinks = load_v41_weight(source, &p, "attn_sinks")?;
    expect_shape(&attn_sinks, &format!("{p}.attn_sinks"), &[heads])?;
    let groups_x_hd = heads_x_hd
        .checked_div(v41.o_groups)
        .ok_or_else(|| ModelError::ConfigError("V41 heads*head_dim/o_groups failed".into()))?;
    if heads_x_hd % v41.o_groups != 0 {
        return Err(ModelError::ConfigError(format!(
            "V41 heads*head_dim {heads_x_hd} is not divisible by o_groups {}",
            v41.o_groups
        )));
    }
    let groups_x_lora = v41
        .o_groups
        .checked_mul(v41.o_lora_rank)
        .ok_or_else(|| ModelError::ConfigError("V41 o_groups*o_lora_rank overflow".into()))?;
    let attn_output_a = load_v41_weight(source, &p, "attn_output_a")?;
    expect_shape(
        &attn_output_a,
        &format!("{p}.attn_output_a"),
        &[groups_x_hd, groups_x_lora],
    )?;
    let attn_output_b = load_v41_weight(source, &p, "attn_output_b")?;
    expect_shape(
        &attn_output_b,
        &format!("{p}.attn_output_b"),
        &[groups_x_lora, hidden],
    )?;
    let attn_q_a_norm = load_v41_norm(source, &p, "attn_q_a_norm")?;
    expect_shape(&attn_q_a_norm, &format!("{p}.attn_q_a_norm"), &[q_lora])?;
    let attn_kv_a_norm = load_v41_norm(source, &p, "attn_kv_a_norm")?;
    expect_shape(&attn_kv_a_norm, &format!("{p}.attn_kv_a_norm"), &[head_dim])?;

    // Compressor (kv_source layers only; gate only on ratio-2
    // compressing layers — ratio-1 Reuse sources pool gateless, matching
    // the reference `Compressor` which builds `wgate` iff ratio > 1).
    let (compressor_kv, compressor_gate, compressor_norm) = if is_kv_source {
        let kv = load_v41_weight(source, &p, "attn_compressor_kv")?;
        expect_shape(&kv, &format!("{p}.attn_compressor_kv"), &[hidden, head_dim])?;
        let gate = if ratio == 2 {
            let g = load_v41_weight(source, &p, "attn_compressor_gate")?;
            expect_shape(
                &g,
                &format!("{p}.attn_compressor_gate"),
                &[hidden, head_dim],
            )?;
            Some(g)
        } else {
            None
        };
        let norm = load_v41_norm(source, &p, "attn_compressor_norm")?;
        expect_shape(&norm, &format!("{p}.attn_compressor_norm"), &[head_dim])?;
        (Some(kv), gate, Some(norm))
    } else {
        (None, None, None)
    };

    // Indexer (index_source layers only; the key projection + key norm
    // only where the layer also owns its KV, matching the reference
    // `Indexer owns_k`).
    let (indexer_q_b, indexer_proj, indexer_k, indexer_k_norm) = if is_index_source {
        let heads_x_idim = v41
            .index_n_heads
            .checked_mul(v41.index_head_dim)
            .ok_or_else(|| ModelError::ConfigError("V41 index_heads*index_dim overflow".into()))?;
        let qb = load_v41_weight(source, &p, "indexer.attn_q_b")?;
        expect_shape(
            &qb,
            &format!("{p}.indexer.attn_q_b"),
            &[q_lora, heads_x_idim],
        )?;
        // Cross-check the shared Q-LoRA rank derivation: the indexer's
        // input dim must equal layer 0's `attn_q_a` output dim. (Layer 0
        // builds first, so by the time a later layer disagrees the
        // builder's cross-check below already pins the rank; this names
        // the offending tensor directly.)
        let proj = load_v41_weight(source, &p, "indexer.proj")?;
        expect_shape(
            &proj,
            &format!("{p}.indexer.proj"),
            &[hidden, v41.index_n_heads],
        )?;
        if is_kv_source {
            let k = load_v41_weight(source, &p, "indexer.attn_k")?;
            expect_shape(
                &k,
                &format!("{p}.indexer.attn_k"),
                &[head_dim, v41.index_head_dim],
            )?;
            let kn = load_v41_norm(source, &p, "indexer.k_norm")?;
            expect_shape(&kn, &format!("{p}.indexer.k_norm"), &[v41.index_head_dim])?;
            (Some(qb), Some(proj), Some(k), Some(kn))
        } else {
            (Some(qb), Some(proj), None, None)
        }
    } else {
        (None, None, None, None)
    };

    // MoE (every layer): router + bias (Task 4), fused experts
    // `[hidden, inter, n]` / `[inter, hidden, n]`, one shared expert.
    let ffn_gate_inp = load_v41_weight(source, &p, "ffn_gate_inp")?;
    expect_shape(
        &ffn_gate_inp,
        &format!("{p}.ffn_gate_inp"),
        &[hidden, n_exp],
    )?;
    let exp_probs_b = source.load_tensor(&format!("{p}.exp_probs_b"))?;
    expect_shape(&exp_probs_b, &format!("{p}.exp_probs_b"), &[n_exp])?;
    let exp_probs_b_vl = source.try_load_tensor(&format!("{p}.exp_probs_b_vl"))?;
    if let Some(ref vl) = exp_probs_b_vl {
        expect_shape(vl, &format!("{p}.exp_probs_b_vl"), &[n_exp])?;
    }
    // Routed experts: stream per-expert specs through the source's
    // `ExpertStore` when streaming is enabled (the fused ~150 GB never
    // materialize — the OOM killer fires otherwise), else load the fused
    // tensors resident exactly as before. V41 tensor names carry no
    // `.weight` suffix, so the shared `register_streamed_layer` helper
    // (which appends it) does not apply; the spec resolution below is the
    // same fetch-slice-register-wrap sequence with V41 names.
    let store_opt = source.expert_store();
    // Streaming requested but no store attached must fail loudly: the
    // silent fallback is a resident load that materializes the fused
    // ~150 GB experts and OOMs the real checkpoint. (`set_streaming`
    // always builds the store, so only a foreign `ModelSource` — or a
    // store dropped mid-flight — can trip this.)
    if source.streaming_config().enabled && store_opt.is_none() {
        return Err(ModelError::ConfigError(format!(
            "V41 layer {layer_idx}: streaming is enabled but no expert store is attached \
             (refusing the resident fallback: the fused experts would materialize in RAM)"
        )));
    }
    let streaming = source.streaming_config().enabled && store_opt.is_some();
    let (ffn_gate_exps, ffn_up_exps, ffn_down_exps, expert_bank): (
        Option<Tensor>,
        Option<Tensor>,
        Option<Tensor>,
        Option<ExpertBank>,
    ) = if streaming {
        let store = store_opt.unwrap();
        let spec = |name: &str| {
            source
                .try_tensor_spec(&format!("{p}.{name}"))
                .ok_or_else(|| {
                    ModelError::ConfigError(format!(
                        "streaming enabled but no lazy spec for {p}.{name} \
                     (layer {layer_idx} expert {name})"
                    ))
                })
        };
        let (g, u, d) = (
            spec("ffn_gate_exps")?,
            spec("ffn_up_exps")?,
            spec("ffn_down_exps")?,
        );
        // Same fused-count validation as the resident path's `expect_shape`
        // below, on the lazy shapes: a cracked file must fail here, not
        // mis-slice thousands of tokens later.
        for (s, want) in [
            (&g, vec![hidden, inter, n_exp]),
            (&u, vec![hidden, inter, n_exp]),
            (&d, vec![inter, hidden, n_exp]),
        ] {
            if s.shape != want {
                return Err(ModelError::TensorShapeMismatch {
                    name: s.name.clone(),
                    expected: want,
                    got: s.shape.clone(),
                });
            }
        }
        if let Some(mismatch) =
            crate::model::moe::check_fused_expert_count_either_axis(&g.shape, n_exp)
        {
            return Err(ModelError::ConfigError(format!(
                "V41 MoE layer {layer_idx}: expert count mismatch — fused tensor shape {:?} agrees with neither axis for {n_exp} experts (encoded count {})",
                g.shape, mismatch.encoded
            )));
        }
        // Per-expert byte math is `TensorSpec::expert_slice_major`, whose
        // equal-chunk division mirrors `deepseek::split_experts` exactly
        // (same fused layout, mixed IQ2_XXS/Q2_K block sizes included) —
        // only the stamped per-expert `[in, out]` shape differs, and the
        // slice cross-checks it against the byte length.
        let specs = (0..n_exp)
            .map(|e| -> ModelResult<crate::model::streaming::ExpertSpec> {
                Ok(crate::model::streaming::ExpertSpec::new(
                    g.expert_slice_major(e, n_exp)
                        .map_err(ModelError::ConfigError)?,
                    u.expert_slice_major(e, n_exp)
                        .map_err(ModelError::ConfigError)?,
                    d.expert_slice_major(e, n_exp)
                        .map_err(ModelError::ConfigError)?,
                    false,
                    V41_SWIGLU_LIMIT,
                ))
            })
            .collect::<ModelResult<Vec<_>>>()?;
        store.register_layer(layer_idx, specs);
        (
            None,
            None,
            None,
            Some(ExpertBank::Streamed {
                store,
                layer_idx,
                num_experts: n_exp,
            }),
        )
    } else if skip_fused_experts {
        // Expert-parallel coordinator range (Plan 3): the fused tensors
        // never materialize — not even transiently. Presence still comes
        // from the header specs (no data is faulted in), so a missing
        // tensor fails here, during the layer build, exactly where the
        // resident path would fail; the owned per-expert load validates
        // shapes afterwards.
        for proj in ["ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"] {
            if source.try_tensor_spec(&format!("{p}.{proj}")).is_none() {
                return Err(ModelError::ConfigError(format!(
                    "V41 layer {layer_idx}: fused tensor {p}.{proj} is missing \
                     (expert-parallel slices the local range from it)"
                )));
            }
        }
        (None, None, None, None)
    } else {
        let gate_b = load_v41_weight(source, &p, "ffn_gate_exps")?;
        expect_shape(
            &gate_b,
            &format!("{p}.ffn_gate_exps"),
            &[hidden, inter, n_exp],
        )?;
        let up_b = load_v41_weight(source, &p, "ffn_up_exps")?;
        expect_shape(&up_b, &format!("{p}.ffn_up_exps"), &[hidden, inter, n_exp])?;
        let down_b = load_v41_weight(source, &p, "ffn_down_exps")?;
        expect_shape(
            &down_b,
            &format!("{p}.ffn_down_exps"),
            &[inter, hidden, n_exp],
        )?;
        (Some(gate_b), Some(up_b), Some(down_b), None)
    };
    let ffn_gate_shexp = load_v41_weight(source, &p, "ffn_gate_shexp")?;
    expect_shape(
        &ffn_gate_shexp,
        &format!("{p}.ffn_gate_shexp"),
        &[hidden, inter],
    )?;
    let ffn_up_shexp = load_v41_weight(source, &p, "ffn_up_shexp")?;
    expect_shape(
        &ffn_up_shexp,
        &format!("{p}.ffn_up_shexp"),
        &[hidden, inter],
    )?;
    let ffn_down_shexp = load_v41_weight(source, &p, "ffn_down_shexp")?;
    expect_shape(
        &ffn_down_shexp,
        &format!("{p}.ffn_down_shexp"),
        &[inter, hidden],
    )?;

    // Hyper-connections: `hc_fn` GGUF `[mult*hidden, base]`,
    // `hc_base`/`[base]`, `hc_scale`/`[3]`, with
    // `base = mult*(mult+2)` (reference `Block`: `mix_hc = (2+hc)*hc`).
    let hc_flat = hc_mult
        .checked_mul(hidden)
        .ok_or_else(|| ModelError::ConfigError("V41 hc mult*hidden overflow".into()))?;
    let hc_total = hc_mult
        .checked_add(2)
        .and_then(|m| m.checked_mul(hc_mult))
        .ok_or_else(|| ModelError::ConfigError("V41 hc total rows overflow".into()))?;
    let load_hc = |kind: &str| -> ModelResult<(Tensor, Tensor, Tensor)> {
        let f = load_v41_weight(source, &p, &format!("hc_{kind}_fn"))?;
        expect_shape(&f, &format!("{p}.hc_{kind}_fn"), &[hc_flat, hc_total])?;
        let b = load_v41_weight(source, &p, &format!("hc_{kind}_base"))?;
        expect_shape(&b, &format!("{p}.hc_{kind}_base"), &[hc_total])?;
        let s = load_v41_weight(source, &p, &format!("hc_{kind}_scale"))?;
        expect_shape(&s, &format!("{p}.hc_{kind}_scale"), &[3])?;
        Ok((f, b, s))
    };
    let (hc_attn_fn, hc_attn_base, hc_attn_scale) = load_hc("attn")?;
    let (hc_ffn_fn, hc_ffn_base, hc_ffn_scale) = load_hc("ffn")?;

    Ok(DeepSeekV41Layer {
        attn_norm,
        ffn_norm,
        compress_ratio: ratio,
        is_kv_source,
        is_index_source,
        is_engram,
        attn_q_a,
        attn_q_b,
        attn_kv,
        attn_sinks,
        attn_output_a,
        attn_output_b,
        attn_q_a_norm,
        attn_kv_a_norm,
        compressor_kv,
        compressor_gate,
        compressor_norm,
        indexer_q_b,
        indexer_proj,
        indexer_k,
        indexer_k_norm,
        ffn_gate_inp,
        exp_probs_b,
        exp_probs_b_vl,
        ffn_gate_exps,
        ffn_up_exps,
        ffn_down_exps,
        expert_bank,
        ffn_gate_shexp,
        ffn_up_shexp,
        ffn_down_shexp,
        hc_attn_fn,
        hc_attn_base,
        hc_attn_scale,
        hc_ffn_fn,
        hc_ffn_base,
        hc_ffn_scale,
    })
}

#[cfg(test)]
mod tests {
    use crate::backend::cpu::CpuBackend;
    use crate::gguf::{GgmlType, GgufBuilder, MetadataArray, MetadataValue, TensorToWrite};
    use crate::model::loader::ModelLoader;
    use crate::model::{Architecture, Model};

    use super::*;

    const H: usize = 8;
    const E: usize = 8;
    const NH: usize = 2;
    const HD: usize = 4;
    const QL: usize = 4;
    const NE: usize = 4;
    const V: usize = 32;
    const MULT: usize = 2;
    const GROUPS: usize = 1;
    const OLORA: usize = 2;
    const IH: usize = 2;
    const ID: usize = 2;
    const WINDOW: usize = 4;
    const CTX: usize = 64;

    fn varied(n: usize) -> Vec<f32> {
        (0..n)
            .map(|i| ((i.wrapping_mul(2654435761) % 2000) as f32) / 1000.0 - 1.0)
            .collect()
    }

    fn f32_bytes(v: &[f32]) -> Vec<u8> {
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    fn bf16_bytes(v: &[f32]) -> Vec<u8> {
        v.iter()
            .flat_map(|x| half::bf16::from_f32(*x).to_bits().to_le_bytes())
            .collect()
    }

    fn u32s(vals: &[u32]) -> MetadataValue {
        MetadataValue::Array(MetadataArray {
            values: vals.iter().map(|&v| MetadataValue::Uint32(v)).collect(),
        })
    }

    /// Minimal 2-layer V41 GGUF: ratios `[0, 2]`, kv/index source `[1]`,
    /// engram `[1]`, empty DSpark list (Plan 2 runs without draft). All F32.
    /// `candidate` is the candidate-source layer id: forward tests pass the
    /// index-source layer (`1`) so `uses_candidates` never reads an
    /// unpublished mask (layer 0 owns no indexer and can publish nothing).
    fn write_v41_fixture(path: &std::path::Path, with_mtp: bool, candidate: u32) {
        write_v41_fixture_with_dtype(path, with_mtp, candidate, false, false);
    }

    /// Fixture variant with BF16-encoded weights, mirroring the staged
    /// dense checkpoint (projections + norm scales in BF16). The HC
    /// base/scale vectors stay F32 unless `quant_base` is set: `prepare`
    /// reads them via raw `.as_f32()`, and the real file carries them as
    /// F32 (its load succeeds; only the forward failed).
    fn write_v41_fixture_with_dtype(
        path: &std::path::Path,
        with_mtp: bool,
        candidate: u32,
        bf16: bool,
        quant_base: bool,
    ) {
        let hc_rows = MULT * H;
        let hc_mix = (2 + MULT) * MULT;
        let mut b = GgufBuilder::new()
            .version(3)
            .architecture("deepseek4")
            .metadata(
                "v41.source_repo",
                MetadataValue::String("deepseek-ai/DeepSeek-V4.1-Flash".into()),
            )
            .metadata("deepseek4.vocab_size", MetadataValue::Uint32(V as u32))
            .metadata(
                "deepseek4.embedding_length",
                MetadataValue::Uint32(H as u32),
            )
            .metadata("deepseek4.block_count", MetadataValue::Uint32(2))
            .metadata(
                "deepseek4.context_length",
                MetadataValue::Uint32(CTX as u32),
            )
            .metadata(
                "deepseek4.attention.layer_norm_rms_epsilon",
                MetadataValue::Float32(1e-6),
            )
            .metadata(
                "deepseek4.attention.head_count",
                MetadataValue::Uint32(NH as u32),
            )
            .metadata(
                "deepseek4.attention.key_length",
                MetadataValue::Uint32(HD as u32),
            )
            .metadata(
                "deepseek4.attention.value_length",
                MetadataValue::Uint32(HD as u32),
            )
            .metadata("deepseek4.rope.dimension_count", MetadataValue::Uint32(2))
            .metadata("deepseek4.expert_count", MetadataValue::Uint32(NE as u32))
            .metadata("deepseek4.expert_used_count", MetadataValue::Uint32(2))
            .metadata(
                "deepseek4.expert_feed_forward_length",
                MetadataValue::Uint32(E as u32),
            )
            .metadata("deepseek4.expert_shared_count", MetadataValue::Uint32(1))
            .metadata(
                "deepseek4.attention.sliding_window",
                MetadataValue::Uint32(WINDOW as u32),
            )
            .metadata("deepseek4.attention.compress_ratios", u32s(&[0, 2]))
            .metadata("deepseek4.attention.kv_source_layer_ids", u32s(&[1]))
            .metadata("deepseek4.attention.index_source_layer_ids", u32s(&[1]))
            .metadata(
                "deepseek4.attention.candidate_source_layer_id",
                MetadataValue::Uint32(candidate),
            )
            .metadata(
                "deepseek4.attention.candidate_topk_blocks",
                MetadataValue::Uint32(4),
            )
            .metadata(
                "deepseek4.attention.candidate_block_size",
                MetadataValue::Uint32(2),
            )
            .metadata(
                "deepseek4.attention.indexer.head_count",
                MetadataValue::Uint32(IH as u32),
            )
            .metadata(
                "deepseek4.attention.indexer.key_length",
                MetadataValue::Uint32(ID as u32),
            )
            .metadata(
                "deepseek4.attention.indexer.top_k",
                MetadataValue::Uint32(2),
            )
            .metadata(
                "deepseek4.attention.compress_rope_freq_base",
                MetadataValue::Float32(10000.0),
            )
            .metadata(
                "deepseek4.attention.output_group_count",
                MetadataValue::Uint32(GROUPS as u32),
            )
            .metadata(
                "deepseek4.attention.output_lora_rank",
                MetadataValue::Uint32(OLORA as u32),
            )
            .metadata("deepseek4.attention.engram_layer_ids", u32s(&[1]))
            .metadata("deepseek4.attention.dspark_target_layer_ids", u32s(&[]));
        let mut owned: Vec<(String, Vec<u64>, Vec<f32>)> = vec![
            (
                "token_embd".to_string(),
                vec![H as u64, V as u64],
                varied(H * V),
            ),
            ("output_norm".to_string(), vec![H as u64], varied(H)),
            (
                "output".to_string(),
                vec![H as u64, V as u64],
                varied(H * V),
            ),
        ];
        for layer in 0..2 {
            let p = format!("blk.{layer}");
            let t = |n: &str| format!("{p}.{n}");
            owned.extend([
                (t("attn_norm"), vec![H as u64], varied(H)),
                (t("attn_q_a"), vec![H as u64, QL as u64], varied(H * QL)),
                (t("attn_q_a_norm"), vec![QL as u64], varied(QL)),
                (
                    t("attn_q_b"),
                    vec![QL as u64, (NH * HD) as u64],
                    varied(QL * NH * HD),
                ),
                (t("attn_kv"), vec![H as u64, HD as u64], varied(H * HD)),
                (t("attn_kv_a_norm"), vec![HD as u64], varied(HD)),
                (t("attn_sinks"), vec![NH as u64], varied(NH)),
                (
                    t("attn_output_a"),
                    vec![(NH * HD / GROUPS) as u64, (GROUPS * OLORA) as u64],
                    varied(NH * HD * OLORA),
                ),
                (
                    t("attn_output_b"),
                    vec![(GROUPS * OLORA) as u64, H as u64],
                    varied(GROUPS * OLORA * H),
                ),
                (t("ffn_norm"), vec![H as u64], varied(H)),
                (t("ffn_gate_inp"), vec![H as u64, NE as u64], varied(H * NE)),
                (t("exp_probs_b"), vec![NE as u64], varied(NE)),
                (t("exp_probs_b_vl"), vec![NE as u64], varied(NE)),
                (
                    t("ffn_gate_exps"),
                    vec![H as u64, E as u64, NE as u64],
                    varied(H * E * NE),
                ),
                (
                    t("ffn_up_exps"),
                    vec![H as u64, E as u64, NE as u64],
                    varied(H * E * NE),
                ),
                (
                    t("ffn_down_exps"),
                    vec![E as u64, H as u64, NE as u64],
                    varied(E * H * NE),
                ),
                (t("ffn_gate_shexp"), vec![H as u64, E as u64], varied(H * E)),
                (t("ffn_up_shexp"), vec![H as u64, E as u64], varied(H * E)),
                (t("ffn_down_shexp"), vec![E as u64, H as u64], varied(E * H)),
                (
                    t("hc_attn_fn"),
                    vec![hc_rows as u64, hc_mix as u64],
                    varied(hc_rows * hc_mix),
                ),
                (t("hc_attn_base"), vec![hc_mix as u64], varied(hc_mix)),
                (t("hc_attn_scale"), vec![3], varied(3)),
                (
                    t("hc_ffn_fn"),
                    vec![hc_rows as u64, hc_mix as u64],
                    varied(hc_rows * hc_mix),
                ),
                (t("hc_ffn_base"), vec![hc_mix as u64], varied(hc_mix)),
                (t("hc_ffn_scale"), vec![3], varied(3)),
            ]);
            if layer == 1 {
                owned.extend([
                    (
                        t("attn_compressor_kv"),
                        vec![H as u64, HD as u64],
                        varied(H * HD),
                    ),
                    (
                        t("attn_compressor_gate"),
                        vec![H as u64, HD as u64],
                        varied(H * HD),
                    ),
                    (t("attn_compressor_norm"), vec![HD as u64], varied(HD)),
                    (
                        t("indexer.attn_q_b"),
                        vec![QL as u64, (IH * ID) as u64],
                        varied(QL * IH * ID),
                    ),
                    (t("indexer.proj"), vec![H as u64, IH as u64], varied(H * IH)),
                    (
                        t("indexer.attn_k"),
                        vec![HD as u64, ID as u64],
                        varied(HD * ID),
                    ),
                    (t("indexer.k_norm"), vec![ID as u64], varied(ID)),
                ]);
            }
        }
        if with_mtp {
            owned.push(("mtp.0.attn_norm".to_string(), vec![H as u64], varied(H)));
        }
        for (name, dims, values) in &owned {
            let is_hc_base_scale = name.ends_with("hc_attn_base")
                || name.ends_with("hc_attn_scale")
                || name.ends_with("hc_ffn_base")
                || name.ends_with("hc_ffn_scale");
            let stays_f32 = !quant_base && is_hc_base_scale;
            let quantize = (bf16 && !stays_f32) || (quant_base && is_hc_base_scale);
            let (bytes, dtype) = if quantize {
                (bf16_bytes(values), GgmlType::BF16)
            } else {
                (f32_bytes(values), GgmlType::F32)
            };
            b = b.tensor(TensorToWrite::new(name, dims.clone(), dtype, bytes));
        }
        b.write_to_file(path).unwrap();
    }

    fn load_fixture(with_mtp: bool) -> (tempfile::TempDir, ModelLoader) {
        load_fixture_with_candidate(with_mtp, 0)
    }

    fn load_fixture_with_candidate(
        with_mtp: bool,
        candidate: u32,
    ) -> (tempfile::TempDir, ModelLoader) {
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("v41tiny.gguf");
        write_v41_fixture(&path, with_mtp, candidate);
        let loader = ModelLoader::load(&path).unwrap();
        assert_eq!(loader.architecture(), Architecture::DeepSeekV41);
        (dir, loader)
    }

    fn load_bf16_fixture() -> (tempfile::TempDir, ModelLoader) {
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("v41tiny_bf16.gguf");
        write_v41_fixture_with_dtype(&path, false, 1, true, false);
        let loader = ModelLoader::load(&path).unwrap();
        assert_eq!(loader.architecture(), Architecture::DeepSeekV41);
        (dir, loader)
    }

    #[test]
    fn scaffold_loads_two_layers_and_stubs_engram() {
        let (_dir, loader) = load_fixture(false);
        let model = build_deepseek_v41_model(&loader).unwrap();
        assert_eq!(model.layers.len(), 2);
        assert!(model.engram_stubbed);
        assert_eq!(model.q_lora_rank, QL);
        assert_eq!(model.hc_mult, MULT);

        let dense = &model.layers[0];
        assert_eq!(dense.compress_ratio, 0);
        assert!(!dense.is_kv_source);
        assert!(!dense.is_index_source);
        assert!(!dense.is_engram);
        assert!(dense.compressor_kv.is_none());
        assert!(dense.indexer_q_b.is_none());

        let comp = &model.layers[1];
        assert_eq!(comp.compress_ratio, 2);
        assert!(comp.is_kv_source);
        assert!(comp.is_index_source);
        assert!(comp.is_engram);
        assert!(comp.compressor_kv.is_some());
        assert!(comp.compressor_gate.is_some());
        assert!(comp.indexer_k.is_some());

        let cache = model.create_cache().unwrap();
        assert_eq!(cache.layers.len(), 2);
        assert_eq!(cache.layers[0].window_size, WINDOW);
        assert_eq!(cache.layers[0].compress_slots, 0);
        assert_eq!(cache.layers[1].compress_slots, CTX / 2 + 1);
        assert_eq!(cache.max_seq_len, CTX);
    }

    /// Fabricated engram ST sidecar sized to the tiny fixture geometry
    /// (`H = 8`, `MULT = 2`, engram layer 1): embed `[16, 2]`, wkv
    /// `[24, 48]` (`dim*(hc+1)` rows, `24 hash cols * head_dim 2`), q/k
    /// `[2, 8]` BF16. All zeros (E4M3 `0x00`, UE8M0 `e = 127`, BF16
    /// `1.0`), so the attached block is well-formed but contributes
    /// nothing yet — this pins attach/validation, not gate math.
    fn write_tiny_engram_sidecar(dir: &std::path::Path) {
        use crate::safetensors::SafeTensorsDtype;
        let n_embed = "layers.1.engram.embed.weight".to_string();
        let n_embed_scale = "layers.1.engram.embed.scale".to_string();
        let n_wkv = "layers.1.engram.wkv.weight".to_string();
        let n_wkv_scale = "layers.1.engram.wkv.scale".to_string();
        let n_q = "layers.1.engram.q_weight".to_string();
        let n_k = "layers.1.engram.k_weight".to_string();
        crate::safetensors::reader::write_test_safetensors(
            dir,
            &[
                (
                    n_embed.as_str(),
                    vec![16, 2],
                    SafeTensorsDtype::F8E4M3,
                    vec![0u8; 16 * 2],
                ),
                (
                    n_embed_scale.as_str(),
                    vec![16, 2],
                    SafeTensorsDtype::F8E8M0,
                    vec![127u8; 16 * 2],
                ),
                (
                    n_wkv.as_str(),
                    vec![24, 48],
                    SafeTensorsDtype::F8E4M3,
                    vec![0u8; 24 * 48],
                ),
                (
                    n_wkv_scale.as_str(),
                    vec![24, 48],
                    SafeTensorsDtype::F8E8M0,
                    vec![127u8; 24 * 48],
                ),
                (
                    n_q.as_str(),
                    vec![2, 8],
                    SafeTensorsDtype::BF16,
                    bf16_bytes(&[1.0; 16]),
                ),
                (
                    n_k.as_str(),
                    vec![2, 8],
                    SafeTensorsDtype::BF16,
                    bf16_bytes(&[1.0; 16]),
                ),
            ],
        );
    }

    // Task 4 (TDD RED): attaching a fabricated ST sidecar flips the stub
    // flag and builds one block for layer 1; a missing sidecar errors and
    // the model stays stubbed.
    #[test]
    fn engram_attach_flips_stub_flag() {
        let (_dir, loader) = load_fixture(false);
        let mut model = build_deepseek_v41_model(&loader).unwrap();
        assert!(model.engram_stubbed);

        let sidecar = tempfile::TempDir::new().unwrap();
        write_tiny_engram_sidecar(sidecar.path());
        model.attach_engram_tables(sidecar.path()).unwrap();
        assert!(!model.engram_stubbed);
        assert!(model.has_engram_tables());

        let (_dir2, loader2) = load_fixture(false);
        let mut missing = build_deepseek_v41_model(&loader2).unwrap();
        let err = missing
            .attach_engram_tables(std::path::Path::new("/nonexistent-engram-dir"))
            .unwrap_err();
        assert!(
            err.to_string().contains("engram"),
            "attach failure must name engram, got: {err}"
        );
        assert!(missing.engram_stubbed);
        assert!(!missing.has_engram_tables());
    }

    // Task 5 (TDD RED): V4.1 hyper-connection mixes match the reference
    // `Block.hc_mixes` + `hc_split_sinkhorn` kernel formula hand-computed in
    // f64 (values produced independently in Python, pasted as literals):
    // mult=2, hidden=2, streams [1,2,3,4], hc_fn columns
    // [e0,e1,e2,e3,e0+e1,e2+e3,e0+e2,e1+e3], scale [0.5,2,1],
    // base [0.1,-0.1,0.2,-0.2,0,0,0,0], norm_eps 1e-6, iters 1, eps 1e-6.
    #[test]
    fn hc_matches_reference_formula() {
        // GGUF [flat=4, mix=8] column-major: column j is data[j*4..(j+1)*4].
        let cols: [[f32; 4]; 8] = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
            [1.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 1.0],
            [1.0, 0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0, 1.0],
        ];
        let flat: Vec<f32> = cols.iter().flat_map(|c| c.iter().copied()).collect();
        let hc_fn = Tensor::from_f32(&flat, vec![4, 8]).unwrap();
        let hc_base =
            Tensor::from_f32(&[0.1, -0.1, 0.2, -0.2, 0.0, 0.0, 0.0, 0.0], vec![8]).unwrap();
        let hc_scale = Tensor::from_f32(&[0.5, 2.0, 1.0], vec![3]).unwrap();
        let streams = [1.0f32, 2.0, 3.0, 4.0];

        let coeffs = v41_hc_mixes(&streams, &hc_fn, &hc_base, &hc_scale, 2, 2, 1e-6, 1, 1e-6)
            .expect("hc mixes must compute");
        assert_eq!(coeffs.pre.len(), 2);
        assert_eq!(coeffs.post.len(), 2);
        assert_eq!(coeffs.comb.len(), 4);
        for (i, (got, want)) in coeffs.pre.iter().zip([0.5701782f32, 0.5659025]).enumerate() {
            assert!(
                (got - want).abs() < 1e-6,
                "pre[{i}]: got {got}, want {want}"
            );
        }
        for (i, (got, want)) in coeffs.post.iter().zip([1.83226f32, 1.8765306]).enumerate() {
            assert!(
                (got - want).abs() < 1e-6,
                "post[{i}]: got {got}, want {want}"
            );
        }
        for (i, (got, want)) in coeffs
            .comb
            .iter()
            .zip([0.3668436f32, 0.5459981, 0.6331544, 0.4540012])
            .enumerate()
        {
            assert!(
                (got - want).abs() < 1e-6,
                "comb[{i}]: got {got}, want {want}"
            );
        }

        // `hc_pre` collapses with the weights; `hc_post` mixes the residual
        // through `comb` and adds the scaled sublayer output (row-major
        // [i,k]).
        let collapsed = v41_hc_pre(&streams, &coeffs.pre, 2, 2).unwrap();
        let want_collapsed = [
            coeffs.pre[0] * 1.0 + coeffs.pre[1] * 3.0,
            coeffs.pre[0] * 2.0 + coeffs.pre[1] * 4.0,
        ];
        for (i, (got, want)) in collapsed.iter().zip(want_collapsed).enumerate() {
            assert!(
                (got - want).abs() < 1e-6,
                "collapsed[{i}]: got {got}, want {want}"
            );
        }
        let posted =
            v41_hc_post(&streams, &[10.0, 20.0], &coeffs.post, &coeffs.comb, 2, 2).unwrap();
        let c = &coeffs.comb;
        let want_posted = [
            coeffs.post[0] * 10.0 + c[0] * 1.0 + c[1] * 3.0,
            coeffs.post[0] * 20.0 + c[0] * 2.0 + c[1] * 4.0,
            coeffs.post[1] * 10.0 + c[2] * 1.0 + c[3] * 3.0,
            coeffs.post[1] * 20.0 + c[2] * 2.0 + c[3] * 4.0,
        ];
        for (i, (got, want)) in posted.iter().zip(want_posted).enumerate() {
            // 1e-5: `want` compounds the f32-rounded coefficients.
            assert!(
                (got - want).abs() < 1e-5,
                "posted[{i}]: got {got}, want {want}"
            );
        }
    }

    // Task 5 (TDD RED): the V4.1 HC formula is NOT V4's mHC path. Pin the
    // two differences on identical inputs: `pre` carries `+eps` (mHC has
    // none) and `comb` starts from a row-softmax (mHC starts from a bare
    // exp and alternates columns-first).
    #[test]
    fn v41_hc_differs_from_v4_sinkhorn_path() {
        use crate::model::config::MhcConfig;
        use crate::model::mhc::MhcBlock;

        let flat: Vec<f32> = [
            [1.0f32, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
            [1.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 1.0],
            [1.0, 0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0, 1.0],
        ]
        .iter()
        .flat_map(|c| c.iter().copied())
        .collect();
        // Same bytes, PyTorch `[mix, flat]` row-major view (what V4's
        // `restamp_f32` produces from the GGUF column-major layout).
        let gguf = Tensor::from_f32(&flat, vec![4, 8]).unwrap();
        let proj = gguf.reshape(vec![8, 4]).unwrap();
        let base = Tensor::from_f32(&[0.1, -0.1, 0.2, -0.2, 0.0, 0.0, 0.0, 0.0], vec![8]).unwrap();
        let scale = Tensor::from_f32(&[0.5, 2.0, 1.0], vec![3]).unwrap();
        let streams = [1.0f32, 2.0, 3.0, 4.0];

        let v41 = v41_hc_mixes(&streams, &gguf, &base, &scale, 2, 2, 1e-6, 1, 1e-6).unwrap();
        // NOTE: `v41_hc_mixes` reads the GGUF `[flat, mix]` layout, so it
        // takes the original view while `MhcBlock` takes the restamped one.
        let mhc = MhcBlock::new(
            proj,
            &base,
            &scale,
            MhcConfig {
                mult: 2,
                sinkhorn_iters: 1,
                eps: 1e-6,
            },
            2,
        )
        .unwrap()
        .coefficients(&streams)
        .unwrap();

        // `pre` differs by exactly the V4.1 `+eps` (the rsqrt-eps
        // contributes < 1e-7 through the sigmoid here).
        for (i, (&v, &m)) in v41.pre.iter().zip(mhc.pre.iter()).enumerate() {
            assert!(
                ((v - m) - 1e-6).abs() < 1e-7,
                "pre[{i}] must differ by exactly +eps: v41 {v} vs mhc {m}"
            );
        }
        // `comb` differs structurally (row-softmax-first vs exp +
        // columns-first).
        let frob: f32 = v41
            .comb
            .iter()
            .zip(mhc.res.iter())
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f32>()
            .sqrt();
        assert!(
            frob > 1e-3,
            "comb paths must differ structurally, got distance {frob}: \
             v41 {:?} vs mhc {:?}",
            v41.comb,
            mhc.res
        );
    }

    // Task 5 (TDD RED): the single-expert split used by the per-forward
    // union path must be byte-identical to the batch split from Task 4.
    #[test]
    fn single_expert_split_matches_batch_split() {
        let (_dir, loader) = load_fixture(false);
        let model = build_deepseek_v41_model(&loader).unwrap();
        let layer = &model.layers[0];
        let n_exp = layer.exp_probs_b.numel();
        let hidden = H;
        let inter = E;
        for e in 0..n_exp {
            let gate_t = layer.ffn_gate_exps.as_ref().unwrap();
            let up_t = layer.ffn_up_exps.as_ref().unwrap();
            let down_t = layer.ffn_down_exps.as_ref().unwrap();
            let one = v41_split_one_expert(gate_t, up_t, down_t, e, n_exp, hidden, inter, "blk.0")
                .unwrap();
            let batch = v41_split_experts(gate_t, up_t, down_t, n_exp, "blk.0").unwrap();
            for (name, a, b) in [
                ("gate", &one.gate_proj, &batch[e].gate_proj),
                ("up", &one.up_proj, &batch[e].up_proj),
                ("down", &one.down_proj, &batch[e].down_proj),
            ] {
                assert_eq!(a.shape(), b.shape(), "expert {e} {name} shape");
                assert_eq!(a.dtype(), b.dtype(), "expert {e} {name} dtype");
                assert_eq!(
                    a.data(),
                    b.data(),
                    "expert {e} {name} bytes must match the batch split"
                );
            }
            assert_eq!(one.swiglu_limit, V41_SWIGLU_LIMIT);
        }
        // Out-of-range expert ids refuse loudly, never wrap into a sibling.
        assert!(
            v41_split_one_expert(
                layer.ffn_gate_exps.as_ref().unwrap(),
                layer.ffn_up_exps.as_ref().unwrap(),
                layer.ffn_down_exps.as_ref().unwrap(),
                n_exp,
                n_exp,
                hidden,
                inter,
                "blk.0",
            )
            .is_err()
        );
    }

    // Task 5 (TDD RED): the per-forward union MoE path (hoisted router
    // dequant + single-split selected experts through
    // `LocalExpertExecutor`) must be bit-identical to the Task 4
    // `moe_forward` (split-all + same executor).
    #[test]
    fn prepared_moe_matches_layer_moe_forward() {
        use crate::backend::cpu::CpuBackend;
        use crate::model::moe::ExpertExecutor;

        let (_dir, loader) = load_fixture_with_candidate(false, 1);
        let model = build_deepseek_v41_model(&loader).unwrap();
        let backend = CpuBackend::new();
        let layer = &model.layers[0];
        let x = vec![0.3f32; H];
        let top_k = 2;

        let reference = layer.moe_forward(0, &x, top_k, &backend).unwrap();

        // The driver's composition, step by step: dequant once, route,
        // single-split the union, execute through the stock executor.
        let router = crate::model::deepseek::tensor_to_f32(layer.ffn_gate_inp.clone()).unwrap();
        let bias = crate::model::deepseek::tensor_to_f32(layer.exp_probs_b.clone()).unwrap();
        let (idx, weights) =
            v41_route(&x, router.as_f32().unwrap(), bias.as_f32().unwrap(), top_k).unwrap();
        let mut union_ids = Vec::new();
        let mut union_experts = Vec::new();
        for &id in &idx {
            if !union_ids.contains(&id) {
                union_experts.push(
                    v41_split_one_expert(
                        layer.ffn_gate_exps.as_ref().unwrap(),
                        layer.ffn_up_exps.as_ref().unwrap(),
                        layer.ffn_down_exps.as_ref().unwrap(),
                        id,
                        layer.exp_probs_b.numel(),
                        H,
                        E,
                        "blk.0",
                    )
                    .unwrap(),
                );
                union_ids.push(id);
            }
        }
        let remapped: Vec<usize> = idx
            .iter()
            .map(|id| union_ids.iter().position(|u| u == id).unwrap())
            .collect();
        let shared = MoeExpert {
            gate_proj: layer.ffn_gate_shexp.clone(),
            up_proj: layer.ffn_up_shexp.clone(),
            down_proj: layer.ffn_down_shexp.clone(),
            use_gelu: false,
            swiglu_limit: V41_SWIGLU_LIMIT,
        };
        let got = LocalExpertExecutor {
            experts: &union_experts,
            shared: &shared,
            backend: &backend,
        }
        .run_experts(&x, &remapped, &weights)
        .unwrap();
        assert_eq!(got.len(), reference.len());
        for (i, (g, r)) in got.iter().zip(reference.iter()).enumerate() {
            assert!(
                (g - r).abs() <= 0.0,
                "position {i}: prepared {g} != layer MoE {r} (must be bit-identical)"
            );
        }
    }

    // Task 5 (TDD RED): 2-token prefill then 1 decode step through the
    // sequential driver advances every cache (windows, compressor slots,
    // shared runtime, seq_len) and yields finite vocab logits.
    #[test]
    fn block_threads_caches_sequentially() {
        use std::sync::Arc;

        use crate::backend::cpu::CpuBackend;

        let (_dir, loader) = load_fixture_with_candidate(false, 1);
        let model = build_deepseek_v41_model(&loader).unwrap();
        let backend: Arc<dyn crate::backend::Backend> = Arc::new(CpuBackend::new());
        let mut cache = model.create_cache().unwrap();
        assert_eq!(cache.seq_len, 0);

        // Prefill 2 tokens: every window holds 2, seq advances by 2.
        let logits = model
            .forward_with_cache(&[1, 2], &mut cache, backend.as_ref())
            .unwrap();
        assert_eq!(logits.shape(), &[V]);
        assert!(
            logits.as_f32().unwrap().iter().all(|v| v.is_finite()),
            "prefill logits must be finite"
        );
        assert_eq!(cache.seq_len, 2);
        assert_eq!(cache.layers[0].window.len, 2);
        assert_eq!(cache.layers[1].window.len, 2);
        // Layer 1 (ratio 2) pooled exactly one group (positions 0,1).
        assert_eq!(cache.layers[1].compressed.len(), 1);
        assert_eq!(cache.layers[1].index_keys.len(), 1);
        assert_eq!(cache.shared.compress_kv.len(), 1);

        // Decode 1 more token: windows grow to 3, no new pooled group
        // (position 2 fills the next group without completing it).
        let logits = model
            .forward_with_cache(&[3], &mut cache, backend.as_ref())
            .unwrap();
        assert_eq!(logits.shape(), &[V]);
        assert!(
            logits.as_f32().unwrap().iter().all(|v| v.is_finite()),
            "decode logits must be finite"
        );
        assert_eq!(cache.seq_len, 3);
        assert_eq!(cache.layers[0].window.len, 3);
        assert_eq!(cache.layers[1].window.len, 3);
        assert_eq!(cache.layers[1].compressed.len(), 1);
        // Logits are genuinely computed, not a zero fill.
        assert!(
            logits.as_f32().unwrap().iter().any(|&v| v != 0.0),
            "logits must be non-zero"
        );
    }

    // BF16 dense weights (the staged real-file failure: projections and
    // norm scales load as BF16). The forward must run and match the
    // all-F32 fixture within BF16 rounding. Pre-fix this errored at the
    // first RMSNorm with `Backend error: DType mismatch: expected F32,
    // got BF16`.
    #[test]
    fn bf16_weights_match_f32_forward() {
        use std::sync::Arc;

        use crate::backend::cpu::CpuBackend;

        let (_dir_f32, loader_f32) = load_fixture_with_candidate(false, 1);
        let model_f32 = build_deepseek_v41_model(&loader_f32).unwrap();
        let (_dir_bf16, loader_bf16) = load_bf16_fixture();
        let model_bf16 = build_deepseek_v41_model(&loader_bf16).unwrap();
        // The fixture really exercises the half-weights path: matmul
        // projections stay BF16 (norm scales are F32 post-load by design).
        assert_eq!(model_bf16.layers[0].attn_q_a.dtype(), DType::BF16);
        assert_eq!(model_bf16.layers[0].attn_norm.weight.dtype(), DType::F32);

        let backend: Arc<dyn crate::backend::Backend> = Arc::new(CpuBackend::new());
        let mut cache_f32 = model_f32.create_cache().unwrap();
        let logits_f32 = model_f32
            .forward_with_cache(&[1, 2], &mut cache_f32, backend.as_ref())
            .unwrap();
        let mut cache_bf16 = model_bf16.create_cache().unwrap();
        let logits_bf16 = model_bf16
            .forward_with_cache(&[1, 2], &mut cache_bf16, backend.as_ref())
            .unwrap();
        let (f, b) = (logits_f32.as_f32().unwrap(), logits_bf16.as_f32().unwrap());
        assert!(
            b.iter().all(|v| v.is_finite()),
            "bf16 logits must be finite"
        );
        assert!(b.iter().any(|&v| v != 0.0), "bf16 logits must be non-zero");
        let max_diff = f
            .iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        // Post-fix both models run the identical F32 op sequence and differ
        // only in weight LSBs, so this is pure rounding propagation: BF16
        // eps at |w| ~ 1 is 2^-7 ~= 7.8e-3 (measured 5.6e-3 on |logits| ~
        // 2.6). An F16 fixture would shrink it ~8x with the mantissa.
        assert!(
            max_diff < 1e-2,
            "bf16 forward differs from f32 by {max_diff}"
        );
    }

    // Review fix (Important): every prefill position must start from the
    // identity pre-mix (reference `Transformer.forward` +
    // `make_identity_pre_mix`). A 2-token prefill must therefore yield the
    // same per-token hidden states as two sequential single-token forwards
    // (each starting from identity).
    #[test]
    fn prefill_matches_sequential_single_token_forwards() {
        use std::sync::Arc;

        use crate::backend::cpu::CpuBackend;

        let (_dir, loader) = load_fixture_with_candidate(false, 1);
        let model = build_deepseek_v41_model(&loader).unwrap();
        let backend: Arc<dyn crate::backend::Backend> = Arc::new(CpuBackend::new());

        // 2-token prefill in one call (returns the last token's hidden).
        let mut prefill_cache = model.create_cache().unwrap();
        let prefill_t2 = model
            .final_hidden_with_cache(&[1, 2], &mut prefill_cache, backend.as_ref())
            .unwrap();
        let prefill_t2 = prefill_t2.as_f32().unwrap().to_vec();

        // Same tokens, one at a time, each starting from the identity mix.
        let mut seq_cache = model.create_cache().unwrap();
        let seq_t1 = model
            .final_hidden_with_cache(&[1], &mut seq_cache, backend.as_ref())
            .unwrap();
        let seq_t1 = seq_t1.as_f32().unwrap().to_vec();
        let seq_t2 = model
            .final_hidden_with_cache(&[2], &mut seq_cache, backend.as_ref())
            .unwrap();
        let seq_t2 = seq_t2.as_f32().unwrap().to_vec();

        assert_eq!(prefill_cache.seq_len, seq_cache.seq_len);
        assert_eq!(prefill_t2.len(), seq_t2.len());
        // Exact equality: post-fix both paths run identical op sequences
        // (the expert executor reduces in routed order, so the prefill's
        // wider expert union cannot perturb token 2's sums). A stale
        // pre-mix rescales layer-0's attention input, which RMSNorm's
        // epsilon turns into a real (if small) numeric difference, so this
        // fails pre-fix and passes post-fix.
        let max_diff = prefill_t2
            .iter()
            .zip(seq_t2.iter())
            .map(|(p, s)| (p - s).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff == 0.0,
            "prefill token-2 hidden != sequential single-token hidden \
             (max abs diff {max_diff})"
        );
        // First-token sanity: identical single-token paths agree exactly.
        let mut lone_cache = model.create_cache().unwrap();
        let lone_t1 = model
            .final_hidden_with_cache(&[1], &mut lone_cache, backend.as_ref())
            .unwrap();
        assert_eq!(seq_t1, lone_t1.as_f32().unwrap().to_vec());
    }

    // Task 5 (TDD RED): `Model::forward` threads the cache through
    // `InferenceContext` (position tracks seq_len) and `hidden_states`
    // returns the post-norm single stream.
    #[test]
    fn model_forward_uses_context_cache() {
        use std::sync::Arc;

        use crate::backend::cpu::CpuBackend;

        let (_dir, loader) = load_fixture_with_candidate(false, 1);
        let model = build_deepseek_v41_model(&loader).unwrap();
        let backend: Arc<dyn crate::backend::Backend> = Arc::new(CpuBackend::new());
        let mut ctx = model.create_context(backend);
        let logits = model.forward(&[1, 2, 3], &mut ctx).unwrap();
        assert_eq!(logits.shape(), &[V]);
        assert_eq!(ctx.position, 3);
        let hidden = model.hidden_states(&[4], &mut ctx).unwrap();
        assert_eq!(hidden.shape(), &[H]);
        assert_eq!(ctx.position, 4);
        assert!(hidden.as_f32().unwrap().iter().all(|v| v.is_finite()));
    }

    #[test]
    fn builder_refuses_mtp_tensors() {
        let (_dir, loader) = load_fixture(true);
        let err = build_deepseek_v41_model(&loader).unwrap_err();
        assert!(err.to_string().contains("DSpark"), "got: {err}");
    }

    #[test]
    fn builder_rejects_non_v41_architecture() {
        use crate::model::ModelSource;
        use crate::tensor::Tensor;
        struct WrongArch {
            config: ModelConfig,
        }
        impl ModelSource for WrongArch {
            fn config(&self) -> &ModelConfig {
                &self.config
            }
            fn config_mut(&mut self) -> &mut ModelConfig {
                &mut self.config
            }
            fn architecture(&self) -> Architecture {
                Architecture::DeepSeekV2
            }
            fn load_tensor(&self, name: &str) -> ModelResult<Tensor> {
                Err(ModelError::MissingTensor(name.into()))
            }
            fn try_load_tensor(&self, _name: &str) -> ModelResult<Option<Tensor>> {
                Ok(None)
            }
        }
        let src = WrongArch {
            config: ModelConfig::default(),
        };
        let err = build_deepseek_v41_model(&src).unwrap_err();
        assert!(matches!(err, ModelError::ConfigError(_)), "got: {err}");
        assert!(err.to_string().contains("DeepSeekV41"), "got: {err}");
    }

    // Task 4 (TDD RED): routed weighted sum + shared add through the
    // `ExpertExecutor` trait, checked against hand-computed SwiGLU values
    // AND against sequential per-expert forwards + a manual reduce.
    #[test]
    fn local_executor_matches_sequential_experts() {
        use crate::model::moe::{ExpertExecutor, MoeExpert};
        let backend = CpuBackend::new();
        // GGUF [in, out] column-contiguous: W[i,j] = data[i + j*in].
        let ident = [1.0f32, 0.0, 0.0, 1.0];
        let twice = [2.0f32, 0.0, 0.0, 2.0];
        let mk = |g: &[f32], u: &[f32], d: &[f32]| MoeExpert {
            gate_proj: Tensor::from_f32(g, vec![2, 2]).unwrap(),
            up_proj: Tensor::from_f32(u, vec![2, 2]).unwrap(),
            down_proj: Tensor::from_f32(d, vec![2, 2]).unwrap(),
            use_gelu: false,
            swiglu_limit: 0.0,
        };
        let experts = vec![mk(&ident, &ident, &ident), mk(&ident, &twice, &ident)];
        let shared = mk(&ident, &ident, &twice);
        let exec = LocalExpertExecutor {
            experts: &experts,
            shared: &shared,
            backend: &backend,
        };
        let x = [1.0f32, 2.0];
        let got = exec.run_experts(&x, &[0, 1], &[0.25, 0.75]).unwrap();
        let silu = |v: f32| v / (1.0 + (-v).exp());
        // Expert 0: silu(x)*x; expert 1: silu(x)*2x; shared: 2*silu(x)*x.
        let expect = [
            0.25 * silu(1.0) + 0.75 * silu(1.0) * 2.0 + 2.0 * silu(1.0),
            0.25 * silu(2.0) * 2.0 + 0.75 * silu(2.0) * 4.0 + 2.0 * silu(2.0) * 2.0,
        ];
        assert!(
            (got[0] - expect[0]).abs() < 1e-5,
            "got {got:?}, want {expect:?}"
        );
        assert!(
            (got[1] - expect[1]).abs() < 1e-5,
            "got {got:?}, want {expect:?}"
        );
        // Cross-check: sequential per-expert forwards + manual reduce.
        let x_t = Tensor::from_f32(&x, vec![2]).unwrap();
        let a = experts[0].forward(&x_t, &backend).unwrap();
        let b = experts[1].forward(&x_t, &backend).unwrap();
        let s = shared.forward(&x_t, &backend).unwrap();
        let (a, b, s) = (
            a.as_f32().unwrap(),
            b.as_f32().unwrap(),
            s.as_f32().unwrap(),
        );
        for i in 0..2 {
            let seq = 0.25 * a[i] + 0.75 * b[i] + s[i];
            assert!(
                (got[i] - seq).abs() < 1e-6,
                "position {i}: got {}, sequential {seq}",
                got[i]
            );
        }
    }

    // Task 4 (TDD RED): the routing bias steers SELECTION only — the
    // returned weights are the unbiased raw scores (then norm + scale).
    #[test]
    fn router_bias_picks_not_weights() {
        // Zero router: every logit is 0, every raw score is sqrt(ln 2).
        let router = vec![0.0f32; 2 * 4]; // hidden=2, n_exp=4, expert-major
        let bias = vec![0.0, 0.0, 10.0, 0.0];
        let (idx, weights) = v41_route(&[1.0, -1.0], &router, &bias, 2).unwrap();
        assert!(
            idx.contains(&2),
            "bias must steer selection to expert 2, got {idx:?}"
        );
        // Equal raw scores s: norm over top-2 then x1.5 -> 0.75 each.
        let s = (2.0f32).ln().sqrt();
        let expect = s / (2.0 * s + 1e-20) * 1.5;
        assert_eq!(weights.len(), 2);
        for &w in &weights {
            assert!(
                (w - expect).abs() < 1e-5,
                "weight {w} must equal the unbiased score {expect}"
            );
        }
        // A bias-folded weight would carry the +10; unbiased weights stay < 1.
        assert!(weights.iter().all(|&w| w < 1.0), "got {weights:?}");
    }

    // Task 4 (TDD RED): V41 experts carry the pinned clamp (limit 10) —
    // `up` clamps both sides, `gate` above only — verified through the
    // fused-split path that attaches the limit.
    #[test]
    fn swiglu_limit_clamps_up_both_sides_gate_above_only() {
        let backend = CpuBackend::new();
        assert_eq!(V41_SWIGLU_LIMIT, 10.0);
        // One expert, hidden=2, inter=2: gate maps x -> [x0, 0], up/down
        // identity. GGUF [in, out] column-contiguous.
        let gate_fused = Tensor::from_f32(&[1.0, 0.0, 0.0, 0.0], vec![2, 2, 1]).unwrap();
        let up_fused = Tensor::from_f32(&[1.0, 0.0, 0.0, 1.0], vec![2, 2, 1]).unwrap();
        let down_fused = Tensor::from_f32(&[1.0, 0.0, 0.0, 1.0], vec![2, 2, 1]).unwrap();
        let experts = v41_split_experts(&gate_fused, &up_fused, &down_fused, 1, "test").unwrap();
        assert_eq!(experts.len(), 1);
        assert_eq!(experts[0].swiglu_limit, 10.0);
        let o = experts[0]
            .forward(
                &Tensor::from_f32(&[20.0, -20.0], vec![2]).unwrap(),
                &backend,
            )
            .unwrap();
        let o = o.as_f32().unwrap();
        let silu = |v: f32| v / (1.0 + (-v).exp());
        // gate [20,0] -> [10,0]; up [20,-20] -> [10,-10].
        assert!((o[0] - silu(10.0) * 10.0).abs() < 1e-3, "got {}", o[0]);
        assert!((o[1] - silu(0.0) * -10.0).abs() < 1e-3, "got {}", o[1]);
        // Gate asymmetry: gate maps x -> [-x0, 0], so -20 must pass
        // through UNCLAMPED (max-only clamp).
        let neg_gate = Tensor::from_f32(&[-1.0, 0.0, 0.0, 0.0], vec![2, 2, 1]).unwrap();
        let neg = v41_split_experts(&neg_gate, &up_fused, &down_fused, 1, "test").unwrap();
        let g = neg[0]
            .forward(
                &Tensor::from_f32(&[20.0, -20.0], vec![2]).unwrap(),
                &backend,
            )
            .unwrap();
        let g = g.as_f32().unwrap();
        assert!(
            (g[0] - silu(-20.0) * 10.0).abs() < 1e-3,
            "negative gate must pass unclamped: got {}",
            g[0]
        );
    }

    // Task 4 layer wiring: `moe_forward` routes through the built layer's
    // own `ffn_gate_inp`/`exp_probs_b` and returns a finite hidden vector.
    // Top-k rides the caller (the fixture's `expert_used_count` = 2).
    #[test]
    fn moe_forward_smoke_on_fixture_layer() {
        let (_dir, loader) = load_fixture(false);
        let model = build_deepseek_v41_model(&loader).unwrap();
        let backend = CpuBackend::new();
        let x = vec![0.1f32; H];
        let out = model.layers[0].moe_forward(0, &x, 2, &backend).unwrap();
        assert_eq!(out.len(), H);
        assert!(
            out.iter().all(|v| v.is_finite()),
            "moe_forward must return finite values, got {out:?}"
        );
        // top_k = 0 is refused loudly, never a silent empty sum.
        let err = model.layers[0].moe_forward(0, &x, 0, &backend).unwrap_err();
        assert!(err.to_string().contains("top_k"), "got: {err}");
    }

    /// Load the same fixture file twice: once resident, once with an
    /// `ExpertStore`. The streamed build must NOT materialize the fused
    /// routed tensors (the ~150 GB OOM on the real checkpoint) while
    /// registering per-expert specs; the resident build keeps the current
    /// behavior byte-identical (fused `Some`, no bank).
    #[test]
    fn streamed_builder_does_not_materialize_fused() {
        use crate::model::streaming::{CacheMode, StreamingConfig};

        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("v41tiny.gguf");
        write_v41_fixture(&path, false, 1);

        let resident_loader = ModelLoader::load(&path).unwrap();
        let resident = build_deepseek_v41_model(&resident_loader).unwrap();
        for (i, layer) in resident.layers.iter().enumerate() {
            assert!(
                layer.ffn_gate_exps.is_some()
                    && layer.ffn_up_exps.is_some()
                    && layer.ffn_down_exps.is_some(),
                "resident layer {i} must keep the fused tensors"
            );
            assert!(
                layer.expert_bank.is_none(),
                "resident layer {i} must not carry a streamed bank"
            );
        }

        let mut streamed_loader = ModelLoader::load(&path).unwrap();
        streamed_loader.set_streaming(StreamingConfig {
            enabled: true,
            cache: CacheMode::ViewOnly,
            ..Default::default()
        });
        let streamed = build_deepseek_v41_model(&streamed_loader).unwrap();
        for (i, layer) in streamed.layers.iter().enumerate() {
            assert!(
                layer.ffn_gate_exps.is_none()
                    && layer.ffn_up_exps.is_none()
                    && layer.ffn_down_exps.is_none(),
                "streamed layer {i} must NOT materialize the fused tensors"
            );
            match layer.expert_bank.as_ref() {
                Some(ExpertBank::Streamed {
                    layer_idx,
                    num_experts,
                    ..
                }) => {
                    assert_eq!(*layer_idx, i);
                    assert_eq!(*num_experts, NE);
                }
                other => panic!("streamed layer {i} must hold a Streamed bank, got {other:?}"),
            }
        }
    }

    /// The coordinator's expert-parallel build holds ONLY its `local_experts`
    /// range: dense weights + the owned range experts, with no fused expert
    /// tensor retained on any layer (the live run peaked the FULL fused set
    /// — ~190 GB across all 384 experts × 40 layers — and only survived on
    /// swap). No full-fused `Tensor` retained anywhere is the peak-RSS
    /// proxy: the peak cannot exist by construction.
    ///
    /// Owned values must equal the same experts split from the stock
    /// single-node build (which keeps the fused tensors resident), and
    /// non-owned experts must be absent (no fused tensors to split them
    /// from, no owned copies).
    #[test]
    #[cfg(feature = "distributed")]
    fn coordinator_loads_only_local_range() {
        use std::time::Duration;

        let (_dir, loader) = load_fixture(false);
        // Reference: the stock single-node build materializes the FULL
        // fused set — the resident `Some` below is what makes the
        // comparison meaningful.
        let full = build_deepseek_v41_model(&loader).unwrap();
        for (i, layer) in full.layers.iter().enumerate() {
            assert!(
                layer.ffn_gate_exps.is_some()
                    && layer.ffn_up_exps.is_some()
                    && layer.ffn_down_exps.is_some(),
                "reference layer {i} must keep the fused tensors"
            );
        }

        // Coordinator range build: local 0..2 of NE=4 (empty remotes: this
        // asserts load state, not dispatch).
        let coord = build_deepseek_v41_model_for_expert_parallel(
            &loader,
            loader.gguf_file(),
            0..2,
            Vec::new(),
            Duration::from_secs(1),
        )
        .unwrap();
        assert_eq!(coord.layers.len(), full.layers.len());
        let xp = coord
            .expert_parallel
            .as_ref()
            .expect("expert-parallel must be enabled on the coordinator build");
        assert_eq!(xp.local_range, 0..2);
        assert_eq!(xp.local_experts.len(), coord.layers.len());

        for (li, layer) in coord.layers.iter().enumerate() {
            // No full-fused Tensor retained: neither resident fused nor a
            // streamed bank (which would reintroduce the bytes on demand).
            assert!(
                layer.ffn_gate_exps.is_none()
                    && layer.ffn_up_exps.is_none()
                    && layer.ffn_down_exps.is_none(),
                "coordinator layer {li} must NOT retain the fused tensors"
            );
            assert!(
                layer.expert_bank.is_none(),
                "coordinator layer {li} must not carry an expert bank"
            );
            // Exactly the owned range resident: experts 0..2 present,
            // experts 2..NE absent (no fused tensors to split them from).
            let owned = &xp.local_experts[li];
            assert_eq!(
                owned.len(),
                2,
                "coordinator layer {li}: exactly the owned range resident"
            );
            let (g, u, d) = (
                full.layers[li].ffn_gate_exps.as_ref().unwrap(),
                full.layers[li].ffn_up_exps.as_ref().unwrap(),
                full.layers[li].ffn_down_exps.as_ref().unwrap(),
            );
            for (j, expert) in owned.iter().enumerate() {
                let want =
                    v41_split_one_expert(g, u, d, j, NE, H, E, &format!("blk.{li}")).unwrap();
                for (got_t, want_t, proj) in [
                    (&expert.gate_proj, &want.gate_proj, "gate"),
                    (&expert.up_proj, &want.up_proj, "up"),
                    (&expert.down_proj, &want.down_proj, "down"),
                ] {
                    assert_eq!(
                        got_t.shape(),
                        want_t.shape(),
                        "blk.{li} expert {j} {proj}: shape must match the resident split"
                    );
                    assert_eq!(
                        got_t.dtype(),
                        want_t.dtype(),
                        "blk.{li} expert {j} {proj}: dtype must match the resident split"
                    );
                    assert_eq!(
                        got_t.data(),
                        want_t.data(),
                        "blk.{li} expert {j} {proj}: bytes must match the resident split"
                    );
                }
            }
        }
    }

    /// Store-backed vs resident V41 inference on the same synthetic model:
    /// fixed tokens through the full stack must be byte-identical (the
    /// streamed `get_many` materialization copies the same F32 bytes the
    /// resident split reads, and both arms accumulate in selection order),
    /// plus the layer-level `moe_forward` for a fixed input/routing.
    #[test]
    fn streamed_v41_matches_resident() {
        use std::sync::Arc;

        use crate::model::streaming::{CacheMode, StreamingConfig};

        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("v41tiny.gguf");
        write_v41_fixture(&path, false, 1);

        let resident_loader = ModelLoader::load(&path).unwrap();
        let resident = build_deepseek_v41_model(&resident_loader).unwrap();
        let mut streamed_loader = ModelLoader::load(&path).unwrap();
        streamed_loader.set_streaming(StreamingConfig {
            enabled: true,
            cache: CacheMode::ViewOnly,
            ..Default::default()
        });
        let streamed = build_deepseek_v41_model(&streamed_loader).unwrap();

        let backend: Arc<dyn crate::backend::Backend> = Arc::new(CpuBackend::new());
        let mut ctx_r = resident.create_context(Arc::clone(&backend));
        let mut ctx_s = streamed.create_context(Arc::clone(&backend));
        let tokens = [1u32, 2, 3];
        let logits_r = resident.forward(&tokens, &mut ctx_r).unwrap();
        let logits_s = streamed.forward(&tokens, &mut ctx_s).unwrap();
        assert_eq!(logits_r.shape(), logits_s.shape());
        assert_eq!(
            logits_r.data(),
            logits_s.data(),
            "streamed V41 forward must be byte-identical to resident"
        );

        // Layer-level pin: same fixed input, same top-k as the fixture.
        let cpu = CpuBackend::new();
        let x = vec![0.1f32; H];
        for (i, (rl, sl)) in resident
            .layers
            .iter()
            .zip(streamed.layers.iter())
            .enumerate()
        {
            let a = rl.moe_forward(i, &x, 2, &cpu).unwrap();
            let b = sl.moe_forward(i, &x, 2, &cpu).unwrap();
            assert_eq!(a.len(), b.len());
            assert!(
                a.iter()
                    .zip(b.iter())
                    .all(|(p, q)| p.to_bits() == q.to_bits()),
                "layer {i}: streamed moe_forward must be bit-identical to resident"
            );
        }
    }

    /// Streaming enabled but no store attached must fail loudly
    /// (`ConfigError` naming the missing store), never silently fall back
    /// to a resident load that materializes the fused experts (~150 GB
    /// OOM on the real checkpoint).
    #[test]
    fn streaming_enabled_without_store_errors_loudly() {
        use crate::model::ModelSource;
        use crate::model::streaming::StreamingConfig;

        /// Test-only source: delegates to a real loader but reports
        /// streaming enabled with no store attached.
        /// `ModelLoader::set_streaming(enabled)` always builds a store, so
        /// only a foreign source (or a dropped store) can hit this shape.
        struct StreamingNoStore<'a> {
            inner: &'a mut ModelLoader,
            streaming: StreamingConfig,
        }

        impl ModelSource for StreamingNoStore<'_> {
            fn config(&self) -> &ModelConfig {
                self.inner.config()
            }
            fn config_mut(&mut self) -> &mut ModelConfig {
                self.inner.config_mut()
            }
            fn architecture(&self) -> Architecture {
                self.inner.architecture()
            }
            fn load_tensor(&self, name: &str) -> ModelResult<Tensor> {
                self.inner.load_tensor(name)
            }
            fn try_load_tensor(&self, name: &str) -> ModelResult<Option<Tensor>> {
                self.inner.try_load_tensor(name)
            }
            fn streaming_config(&self) -> &StreamingConfig {
                &self.streaming
            }
        }

        let (_dir, mut loader) = load_fixture_with_candidate(false, 1);
        let source = StreamingNoStore {
            inner: &mut loader,
            streaming: StreamingConfig {
                enabled: true,
                ..Default::default()
            },
        };
        match build_deepseek_v41_model(&source) {
            Err(ModelError::ConfigError(msg)) => {
                assert!(
                    msg.contains("streaming is enabled but no expert store is attached"),
                    "error must name the missing store: {msg}"
                );
            }
            other => panic!("expected ConfigError, got: {other:?}"),
        }
    }

    /// A non-F32 HC base must fail `prepare` with a `ConfigError` naming
    /// the tensor, the expected F32, and the got dtype — never a shape
    /// mismatch (dtype refusal is not a shape problem).
    #[test]
    fn non_f32_hc_base_names_dtype() {
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("v41tiny_qbase.gguf");
        write_v41_fixture_with_dtype(&path, false, 1, false, true);
        let loader = ModelLoader::load(&path).unwrap();
        // The build only shape-checks, so it still succeeds; the dtype
        // refusal fires in `prepare`.
        let model = build_deepseek_v41_model(&loader).unwrap();
        match V41SeqPrep::prepare(&model) {
            Err(ModelError::ConfigError(msg)) => {
                assert!(
                    msg.contains("hc_attn_base")
                        && msg.contains("expected F32")
                        && msg.contains("BF16"),
                    "error must name the tensor, expected F32 and got dtype: {msg}"
                );
            }
            other => panic!("expected ConfigError, got: {other:?}"),
        }
    }
}
