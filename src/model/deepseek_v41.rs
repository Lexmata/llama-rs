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
use crate::model::speculative::{DsparkStats, argmax_logit};
use crate::model::{Architecture, InferenceContext, Model, ModelConfig};
use crate::sampling::Sampler;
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
#[derive(Debug, Clone)]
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
#[derive(Debug, Clone)]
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
    /// Last token's concatenated DSpark target-layer means (the reference
    /// `Transformer.forward`'s `main_hidden`: each target layer's input
    /// streams averaged over the `hc_mult` copies, concatenated). Stashed
    /// by every forward while a draft is attached so `forward_spec` can
    /// project it without re-running the stack; `None` on the stock path.
    /// `reset()` drops it with the positions.
    pub dspark_main_hidden: Option<Vec<f32>>,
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
        self.dspark_main_hidden = None;
    }
}

/// DeepSeek-V4.1 model: embedding + blocks + final norm and head.
///
/// Hyper-connection blocks thread `hc_mult` residual streams per token;
/// attention uses the previous layer's FFN mix and the FFN uses the
/// current attention's mix (chained `pre_mix`, exactly like the reference
/// `Block.forward`). Engram layers run their block with the engram
/// transform once tables attach ([`Self::attach_engram_tables`]); until
/// then the transform is identity (see `ENGRAM_FWD_WARNED`).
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
    /// Attached DSpark draft state (draft stages + markov/confidence
    /// heads). `None` until [`Self::attach_dspark_tables`] succeeds or a
    /// test installs one directly — the stock GGUF-only path, which
    /// decodes plain greedy. Draft weights live in the ST sidecar, never
    /// the GGUF (which still refuses `mtp.*` tensors at load).
    pub dspark_attached: Option<DsparkDraft>,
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

    /// CPU DSpark speculative decoding, via [`DeepSeekV41Model::dspark_generate`].
    /// `None` when no draft weights are attached, or when `ctx` carries no
    /// V41 cache to drive them against — both are "fall back to plain
    /// decode", not errors (mirrors the V3 `mtp_generate` override).
    fn dspark_generate(
        &self,
        prompt: &[u32],
        ctx: &mut InferenceContext,
        max_tokens: usize,
        eos_token: u32,
        sampler: &mut crate::sampling::Sampler,
    ) -> Option<ModelResult<(Vec<u32>, crate::model::speculative::DsparkStats)>> {
        if !self.has_dspark() {
            return None;
        }
        let backend = Arc::clone(&ctx.backend);
        let cache = ctx.v41_cache.as_mut()?;
        Some(DeepSeekV41Model::dspark_generate(
            self,
            prompt,
            cache,
            backend.as_ref(),
            max_tokens,
            eos_token,
            sampler,
        ))
    }

    fn architecture(&self) -> Architecture {
        self.architecture
    }

    fn create_context(&self, backend: Arc<dyn Backend>) -> InferenceContext {
        // Attention state lives in v41_cache; the generic KV is never read.
        let mut ctx = InferenceContext::new_no_kv(&self.config, backend);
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
            dspark_main_hidden: None,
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

    /// Whether DSpark draft weights are attached (speculative block
    /// drafting is available).
    pub fn has_dspark(&self) -> bool {
        self.dspark_attached.is_some()
    }

    /// Attach DSpark draft weights from the ST sidecar at `dir`
    /// (`model.safetensors.index.json` + shards): resolves every draft
    /// stage's `mtp.*` tensors, decodes them to F32, and builds the
    /// [`DsparkDraft`]. The model must carry `dspark_target_layer_ids`;
    /// failures leave any previous draft in place and return the cause
    /// (the build-time sidecar hook downgrades that to a warning).
    ///
    /// Key vocabulary, pinned to the real-checkpoint 64-stem ST weight-map
    /// inventory (stages 0-2; see `DSPARK_EVERY_STAGE_BASES` and
    /// `attach_key_vocabulary_matches_inventory`): per-layer
    /// `attn.wq_a`/`wq_b`/`wkv`/`attn_sink`/`wo_a`/`wo_b`/`q_norm`/`kv_norm`,
    /// `attn_norm`/`ffn_norm`, stage-0 `main_proj`/`main_norm`, last-stage
    /// `norm`/`markov_head.embed`/`markov_head.head`/`confidence_head.proj`,
    /// `hc_*`, plus the three per-tensor `ffn.*` groups. Quant scale
    /// companions (`main_proj.scale`, per-tensor weight scales) are NOT
    /// consumed — the F32 draft path has nothing to dequantize with, so a
    /// quantized sidecar refuses loudly at decode instead of misreading
    /// bytes. 2D tensors read ST row-major `[out, in]` (reused byte-identical
    /// as GGUF `[in, out]`, the same trick `SafeTensorsLoader` uses);
    /// markov tables stay row-major `[vocab, rank]`. Dtypes accepted:
    /// F32/BF16/F16, decoded to F32 at attach (a 1-stage draft stays small;
    /// native-dtype draft weights are follow-up work).
    pub fn attach_dspark_tables(&mut self, dir: &std::path::Path) -> ModelResult<()> {
        let targets = self
            .config
            .v41_attn
            .as_ref()
            .map(|v| v.dspark_target_layers.clone())
            .unwrap_or_default();
        if targets.is_empty() {
            return Err(ModelError::ConfigError(
                "V41 DSpark attach needs dspark_target_layer_ids, found none".into(),
            ));
        }
        let shards = crate::safetensors::ShardedSafeTensors::open(dir).map_err(|e| {
            ModelError::ConfigError(format!(
                "V41 DSpark sidecar {} unusable: {e}",
                dir.display()
            ))
        })?;
        // Stage discovery: stages are numbered from 0; the first gap ends
        // the scan (a hole would silently reorder stages, so refuse it).
        let mut stages = Vec::new();
        for i in 0..64u32 {
            if dspark_stage_present(&shards, i) {
                stages.push(i);
            } else {
                break;
            }
        }
        if stages.is_empty() {
            return Err(ModelError::ConfigError(format!(
                "V41 DSpark sidecar {} carries no mtp.0.attn_norm (tried {}); \
                 draft weights live in the ST sidecar, never the GGUF",
                dir.display(),
                dspark_candidates(0, "attn_norm").join(", ")
            )));
        }
        let hidden = self.config.hidden_size;
        let vocab = self.config.vocab_size;
        let eps = self.config.norm_eps;
        let dsp_params = DsparkParams::default();
        let n_last = stages.len() - 1;
        let mut draft_layers = Vec::with_capacity(stages.len());
        let mut main_proj = None;
        let mut main_norm = None;
        let mut draft_norm = None;
        let mut markov_embed = None;
        let mut markov_head = None;
        let mut confidence_proj = None;
        for (s, &stage) in stages.iter().enumerate() {
            // Every base resolved below must be listed in the pinned
            // vocabulary consts (`DSPARK_*_BASES`), enforced by the
            // debug_assert in `tn` and covered by
            // `attach_key_vocabulary_matches_inventory`.
            let tn = |base: &str| {
                debug_assert!(
                    DSPARK_EVERY_STAGE_BASES.contains(&base)
                        || DSPARK_FIRST_STAGE_BASES.contains(&base)
                        || DSPARK_LAST_STAGE_BASES.contains(&base),
                    "DSpark ST base {base} not in the pinned vocabulary consts"
                );
                dspark_resolve_f32(&shards, stage, base)
                    .map_err(|e| ModelError::ConfigError(format!("V41 DSpark stage {stage}: {e}")))
            };
            let t2 = |base: &str, what: &str| -> ModelResult<Tensor> {
                let (data, shape) = tn(base)?;
                if shape.len() != 2 {
                    return Err(ModelError::ConfigError(format!(
                        "V41 DSpark stage {stage} {base}: need 2D [out, in], got {shape:?}"
                    )));
                }
                // Same-bytes trick as `SafeTensorsLoader`: ST row-major
                // `[out, in]` bytes are GGUF column-major `[in, out]` bytes.
                Tensor::from_f32(&data, vec![shape[1], shape[0]])
                    .map_err(|e| ModelError::ConfigError(format!("{what}: {e}")))
            };
            let t1 = |base: &str, what: &str| -> ModelResult<Tensor> {
                let (data, shape) = tn(base)?;
                if shape.len() != 1 {
                    return Err(ModelError::ConfigError(format!(
                        "V41 DSpark stage {stage} {base}: need 1D, got {shape:?}"
                    )));
                }
                Tensor::from_f32(&data, shape)
                    .map_err(|e| ModelError::ConfigError(format!("{what}: {e}")))
            };
            let norm = |base: &str| -> ModelResult<RMSNorm> {
                let t = t1(base, base)?;
                RMSNorm::new(t, eps)
                    .map_err(|e| ModelError::ConfigError(format!("dspark.{s}.{base} norm: {e}")))
            };
            if s == 0 {
                let (data, shape) = tn("main_proj")?;
                if shape.len() != 2 {
                    return Err(ModelError::ConfigError(format!(
                        "V41 DSpark stage {stage} main_proj: need 2D, got {shape:?}"
                    )));
                }
                main_proj = Some(
                    Tensor::from_f32(&data, vec![shape[1], shape[0]])
                        .map_err(|e| ModelError::ConfigError(format!("dspark main_proj: {e}")))?,
                );
                main_norm = Some(norm("main_norm")?);
            }
            if s == n_last {
                draft_norm = Some(norm("norm")?);
                let (data, shape) = tn("markov_head.embed")?;
                markov_embed = Some((data, shape));
                let (data, shape) = tn("markov_head.head")?;
                markov_head = Some((data, shape));
                let (data, shape) = tn("confidence_head.proj")?;
                confidence_proj = Some(dspark_flatten_projection(
                    "confidence_head.proj",
                    data,
                    &shape,
                )?);
            }
            let n_exp = dsp_params.n_routed;
            let (router_t, bias_t) = dspark_gate_group(&shards, stage, hidden, n_exp)?;
            let (gate, up, down, inter) = dspark_expert_group(&shards, stage, hidden, n_exp)?;
            let (she_gate, she_up, she_down) = dspark_shared_group(&shards, stage, hidden, inter)?;
            draft_layers.push(DeepSeekV41Layer {
                attn_norm: norm("attn_norm")?,
                ffn_norm: norm("ffn_norm")?,
                compress_ratio: 0,
                is_kv_source: false,
                is_index_source: false,
                is_engram: false,
                attn_q_a: t2("attn.wq_a", "attn.wq_a")?,
                attn_q_b: t2("attn.wq_b", "attn.wq_b")?,
                attn_kv: t2("attn.wkv", "attn.wkv")?,
                attn_sinks: t1("attn.attn_sink", "attn.attn_sink")?,
                attn_output_a: t2("attn.wo_a", "attn.wo_a")?,
                attn_output_b: t2("attn.wo_b", "attn.wo_b")?,
                attn_q_a_norm: t1("attn.q_norm", "attn.q_norm")?,
                attn_kv_a_norm: t1("attn.kv_norm", "attn.kv_norm")?,
                compressor_kv: None,
                compressor_gate: None,
                compressor_norm: None,
                indexer_q_b: None,
                indexer_proj: None,
                indexer_k: None,
                indexer_k_norm: None,
                ffn_gate_inp: router_t,
                exp_probs_b: bias_t,
                exp_probs_b_vl: None,
                ffn_gate_exps: Some(gate),
                ffn_up_exps: Some(up),
                ffn_down_exps: Some(down),
                expert_bank: None,
                ffn_gate_shexp: she_gate,
                ffn_up_shexp: she_up,
                ffn_down_shexp: she_down,
                hc_attn_fn: t2("hc_attn_fn", "hc_attn_fn")?,
                hc_attn_base: t1("hc_attn_base", "hc_attn_base")?,
                hc_attn_scale: t1("hc_attn_scale", "hc_attn_scale")?,
                hc_ffn_fn: t2("hc_ffn_fn", "hc_ffn_fn")?,
                hc_ffn_base: t1("hc_ffn_base", "hc_ffn_base")?,
                hc_ffn_scale: t1("hc_ffn_scale", "hc_ffn_scale")?,
            });
        }
        let (markov_embed_data, markov_embed_shape) = markov_embed.ok_or_else(|| {
            ModelError::ConfigError("V41 DSpark: last stage has no markov_embed".into())
        })?;
        if markov_embed_shape.len() != 2 {
            return Err(ModelError::ConfigError(format!(
                "V41 DSpark markov_embed: need 2D [vocab, rank], got {markov_embed_shape:?}"
            )));
        }
        let (markov_head_data, markov_head_shape) = markov_head.ok_or_else(|| {
            ModelError::ConfigError("V41 DSpark: last stage has no markov_head".into())
        })?;
        if markov_head_shape.len() != 2 {
            return Err(ModelError::ConfigError(format!(
                "V41 DSpark markov_head: need 2D [vocab, rank], got {markov_head_shape:?}"
            )));
        }
        // Markov tables stay row-major: the driver reads rows directly.
        let markov_embed_t = Tensor::from_f32(&markov_embed_data, markov_embed_shape)
            .map_err(|e| ModelError::ConfigError(format!("dspark markov_embed: {e}")))?;
        let markov_head_t = Tensor::from_f32(&markov_head_data, markov_head_shape)
            .map_err(|e| ModelError::ConfigError(format!("dspark markov_head: {e}")))?;
        let draft = DsparkDraft::new(
            dsp_params.clone(),
            targets.clone(),
            self.layers.len(),
            hidden,
            vocab,
            self.hc_mult,
            main_proj.ok_or_else(|| {
                ModelError::ConfigError("V41 DSpark: stage 0 has no main_proj".into())
            })?,
            main_norm.ok_or_else(|| {
                ModelError::ConfigError("V41 DSpark: stage 0 has no main_norm".into())
            })?,
            draft_layers,
            draft_norm.ok_or_else(|| {
                ModelError::ConfigError("V41 DSpark: last stage has no norm".into())
            })?,
            markov_embed_t,
            markov_head_t,
            confidence_proj.ok_or_else(|| {
                ModelError::ConfigError("V41 DSpark: last stage has no confidence_proj".into())
            })?,
        )
        .map_err(|e| {
            ModelError::ConfigError(format!(
                "V41 DSpark sidecar {} failed validation: {e}",
                dir.display()
            ))
        })?;
        let stages_n = draft.draft_layers.len();
        self.dspark_attached = Some(draft);
        tracing::info!(
            "V41 DSpark draft attached from {} (targets {targets:?}, {stages_n} stage(s))",
            dir.display()
        );
        Ok(())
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

/// Real-checkpoint MTP vocabulary: the single-tensor stems resolved for
/// EVERY draft stage, pinned to the 64-stem ST weight-map inventory
/// (stages 0-2). `attach_key_vocabulary_matches_inventory` asserts each
/// `mtp.{stage}.{base}` against the checked-in transcription, and the
/// `tn` closure in [`DeepSeekV41Model::attach_dspark_tables`] debug-asserts
/// every resolved base is listed here (or in the first/last-stage lists),
/// so a rename that drifts from the inventory fails tests, not silently.
pub(crate) const DSPARK_EVERY_STAGE_BASES: &[&str] = &[
    "attn_norm",
    "ffn_norm",
    "attn.wq_a",
    "attn.wq_b",
    "attn.wkv",
    "attn.attn_sink",
    "attn.wo_a",
    "attn.wo_b",
    "attn.q_norm",
    "attn.kv_norm",
    "hc_attn_fn",
    "hc_attn_base",
    "hc_attn_scale",
    "hc_ffn_fn",
    "hc_ffn_base",
    "hc_ffn_scale",
];
/// Stage-0-only single-tensor stems (input projection + norm).
pub(crate) const DSPARK_FIRST_STAGE_BASES: &[&str] = &["main_proj", "main_norm"];
/// Last-stage-only single-tensor stems (output norm + markov/confidence
/// heads).
pub(crate) const DSPARK_LAST_STAGE_BASES: &[&str] = &[
    "norm",
    "markov_head.embed",
    "markov_head.head",
    "confidence_head.proj",
];
/// Multi-tensor stem for the routed experts (`ffn.experts`, 768 tensors =
/// 128 experts × 6), resolved per-tensor via [`dspark_stem_group`] — never
/// as one fused `[n_exp, out, in]` chunk.
pub(crate) const DSPARK_EXPERTS_STEM: &str = "ffn.experts";
/// Multi-tensor stem for the draft router group (`ffn.gate`, 3 tensors:
/// router + bias + one companion).
pub(crate) const DSPARK_GATE_STEM: &str = "ffn.gate";
/// Multi-tensor stem for the shared experts (`ffn.shared_experts`, 6
/// tensors).
pub(crate) const DSPARK_SHARED_STEM: &str = "ffn.shared_experts";
/// All multi-tensor stems, for the inventory test (the live loaders use
/// the individual stem consts above).
#[cfg(test)]
pub(crate) const DSPARK_GROUP_STEMS: &[&str] =
    &[DSPARK_EXPERTS_STEM, DSPARK_GATE_STEM, DSPARK_SHARED_STEM];

/// All 64 real-checkpoint MTP stems, taken verbatim from the ST
/// weight-map inventory (every `mtp.*` key collapsed to its stem; counts
/// stripped). No file I/O, no network: the transcription is the ground
/// truth `attach_key_vocabulary_matches_inventory` checks the constructed
/// keys against.
#[cfg(test)]
const MTP_INVENTORY_STEMS: &[&str] = &[
    "mtp.0.attn.attn_sink",
    "mtp.0.attn.kv_norm",
    "mtp.0.attn.q_norm",
    "mtp.0.attn.wkv",
    "mtp.0.attn.wo_a",
    "mtp.0.attn.wo_b",
    "mtp.0.attn.wq_a",
    "mtp.0.attn.wq_b",
    "mtp.0.attn_norm.weight",
    "mtp.0.ffn.experts",
    "mtp.0.ffn.gate",
    "mtp.0.ffn.shared_experts",
    "mtp.0.ffn_norm.weight",
    "mtp.0.hc_attn_base",
    "mtp.0.hc_attn_fn",
    "mtp.0.hc_attn_scale",
    "mtp.0.hc_ffn_base",
    "mtp.0.hc_ffn_fn",
    "mtp.0.hc_ffn_scale",
    "mtp.0.main_norm.weight",
    "mtp.0.main_proj.scale",
    "mtp.0.main_proj.weight",
    "mtp.1.attn.attn_sink",
    "mtp.1.attn.kv_norm",
    "mtp.1.attn.q_norm",
    "mtp.1.attn.wkv",
    "mtp.1.attn.wo_a",
    "mtp.1.attn.wo_b",
    "mtp.1.attn.wq_a",
    "mtp.1.attn.wq_b",
    "mtp.1.attn_norm.weight",
    "mtp.1.ffn.experts",
    "mtp.1.ffn.gate",
    "mtp.1.ffn.shared_experts",
    "mtp.1.ffn_norm.weight",
    "mtp.1.hc_attn_base",
    "mtp.1.hc_attn_fn",
    "mtp.1.hc_attn_scale",
    "mtp.1.hc_ffn_base",
    "mtp.1.hc_ffn_fn",
    "mtp.1.hc_ffn_scale",
    "mtp.2.attn.attn_sink",
    "mtp.2.attn.kv_norm",
    "mtp.2.attn.q_norm",
    "mtp.2.attn.wkv",
    "mtp.2.attn.wo_a",
    "mtp.2.attn.wo_b",
    "mtp.2.attn.wq_a",
    "mtp.2.attn.wq_b",
    "mtp.2.attn_norm.weight",
    "mtp.2.confidence_head.proj",
    "mtp.2.ffn.experts",
    "mtp.2.ffn.gate",
    "mtp.2.ffn.shared_experts",
    "mtp.2.ffn_norm.weight",
    "mtp.2.hc_attn_base",
    "mtp.2.hc_attn_fn",
    "mtp.2.hc_attn_scale",
    "mtp.2.hc_ffn_base",
    "mtp.2.hc_ffn_fn",
    "mtp.2.hc_ffn_scale",
    "mtp.2.markov_head.embed",
    "mtp.2.markov_head.head",
    "mtp.2.norm.weight",
];

/// Candidate ST key names for one DSpark stage tensor: the checkpoint
/// namespace first, then the `model.`-prefixed HF source names with and
/// without `.weight` (same fallback shape as the Task 4 engram resolver).
/// The first candidate is the exact inventory key for stems the checkpoint
/// stores with a `.weight` suffix (e.g. `mtp.0.attn.wq_a.weight`); bare
/// stems (e.g. `mtp.0.hc_attn_fn`) hit the second.
fn dspark_candidates(stage: u32, base: &str) -> Vec<String> {
    vec![
        format!("mtp.{stage}.{base}.weight"),
        format!("mtp.{stage}.{base}"),
        format!("model.mtp.{stage}.{base}.weight"),
        format!("model.mtp.{stage}.{base}"),
    ]
}

/// Whether any candidate for the stage's probe tensor (`attn_norm`)
/// exists in the sidecar index.
fn dspark_stage_present(shards: &crate::safetensors::ShardedSafeTensors, stage: u32) -> bool {
    dspark_candidates(stage, "attn_norm")
        .iter()
        .any(|n| shards.tensor_info(n).is_some())
}

/// Fold a single-output projection weight to a 1D vector. The checkpoint's
/// `confidence_head.proj` is an `nn.Linear(input_dim, 1)` weight stored
/// `[1, K]`, while the draft consumes a plain dot-product vector; a
/// genuinely 1D tensor is passed through. Any other rank refuses loudly so
/// a differently-shaped export cannot be silently reinterpreted.
/// Remove once every supported pack stores 1-D confidence weights directly.
fn dspark_flatten_projection(name: &str, data: Vec<f32>, shape: &[usize]) -> ModelResult<Vec<f32>> {
    match shape {
        [_] | [1, _] => Ok(data),
        _ => Err(ModelError::ConfigError(format!(
            "V41 DSpark tensor {name}: expected a 1D vector or a [1, K] single-output \
             weight, got {shape:?}"
        ))),
    }
}

/// The `.scale` companion name for a quantized DSpark tensor. Quantized
/// weights end in `.weight`; refuse anything else loudly rather than
/// producing a nonsense `...scalescale` name that would fail obscurely.
fn dspark_scale_name(name: &str) -> ModelResult<String> {
    name.strip_suffix("weight")
        .map(|p| format!("{p}scale"))
        .ok_or_else(|| {
            ModelError::ConfigError(format!(
                "V41 DSpark tensor {name}: a quantized weight must end in `.weight` to \
                 locate its `.scale` companion"
            ))
        })
}

/// Resolve the `.scale` companion for a quantized DSpark tensor: its index
/// entry plus raw bytes, rejecting a companion whose wire dtype is not a
/// UE8M0 scale (`F8E8M0`, or bare `U8` as the engram tables also accept) —
/// a weight mislabeled as a scale would otherwise dequantize to garbage.
fn dspark_scale_tensor<'a>(
    shards: &'a crate::safetensors::ShardedSafeTensors,
    name: &str,
) -> ModelResult<(&'a crate::safetensors::SafeTensorInfo, &'a [u8])> {
    let scale_name = dspark_scale_name(name)?;
    let info = shards.tensor_info(&scale_name).ok_or_else(|| {
        ModelError::ConfigError(format!(
            "V41 DSpark tensor {name}: quantized weight has no scale companion {scale_name}"
        ))
    })?;
    match info.dtype {
        crate::safetensors::SafeTensorsDtype::F8E8M0 | crate::safetensors::SafeTensorsDtype::U8 => {
        }
        got => {
            return Err(ModelError::ConfigError(format!(
                "V41 DSpark tensor {scale_name}: expected F8E8M0 or U8 scale, got {got:?}"
            )));
        }
    }
    let data = shards.tensor_data(&scale_name).ok_or_else(|| {
        ModelError::ConfigError(format!(
            "V41 DSpark tensor {scale_name}: no data behind index"
        ))
    })?;
    Ok((info, data))
}

/// Decode one packed-E2M1 expert weight: `[out, in/2]` I8 bytes where
/// byte `j` holds K element `2j` in its low nibble and `2j+1` in its high
/// nibble, plus one UE8M0 scale per 32 K elements (`[out, in/32]`).
/// Returns F32 row-major `[out, in]`.
///
/// The nibble order is SafeTensors' consecutive-pair packing, NOT the
/// GGUF `block_mxfp4` order `dequantize_mxfp4` returns (`[low0..low15,
/// high0..high15]`), so each 16-byte block is un-permuted after decode.
/// Routing through `dequantize_mxfp4` keeps the E2M1 codebook and E8M0
/// scale single-sourced with the rest of the engine.
fn dspark_decode_packed_fp4(
    name: &str,
    weight: &[u8],
    scales: &[u8],
    out_dim: usize,
    in_dim: usize,
    scale_cols: usize,
) -> ModelResult<(Vec<f32>, Vec<usize>)> {
    use crate::tensor::quant::BlockMxfp4;
    const PACKED_BYTES: usize = BlockMxfp4::BLOCK_SIZE / 2;
    // Every shape here rides the SafeTensors header, so each product is
    // checked before it sizes an allocation or an index.
    let overflow = |what: &str| {
        ModelError::ConfigError(format!(
            "V41 DSpark tensor {name}: packed FP4 {what} overflow (out {out_dim}, in {in_dim})"
        ))
    };
    let packed_cols = in_dim / 2;
    let weight_expected = out_dim
        .checked_mul(packed_cols)
        .ok_or_else(|| overflow("weight dims"))?;
    if weight.len() != weight_expected {
        return Err(ModelError::ConfigError(format!(
            "V41 DSpark tensor {name}: {} bytes != {out_dim} x {packed_cols} packed FP4",
            weight.len()
        )));
    }
    let blocks_per_row = in_dim / BlockMxfp4::BLOCK_SIZE;
    let scale_expected = out_dim
        .checked_mul(scale_cols)
        .ok_or_else(|| overflow("scale dims"))?;
    if !in_dim.is_multiple_of(BlockMxfp4::BLOCK_SIZE)
        || scale_cols != blocks_per_row
        || scales.len() != scale_expected
    {
        return Err(ModelError::ConfigError(format!(
            "V41 DSpark tensor {name}: scale {} bytes != {out_dim} x {blocks_per_row} (one per 32 K elements)",
            scales.len()
        )));
    }
    let out_len = out_dim
        .checked_mul(in_dim)
        .ok_or_else(|| overflow("output dims"))?;
    let mut out = vec![0.0f32; out_len];
    for o in 0..out_dim {
        let row_bytes = o
            .checked_mul(packed_cols)
            .ok_or_else(|| overflow("weight row"))?;
        let scale_row = o
            .checked_mul(scale_cols)
            .ok_or_else(|| overflow("scale row"))?;
        let out_row = o
            .checked_mul(in_dim)
            .ok_or_else(|| overflow("output row"))?;
        for b in 0..scale_cols {
            let mut block = BlockMxfp4 {
                e: scales[scale_row + b],
                qs: [0u8; PACKED_BYTES],
            };
            let blk_off = b
                .checked_mul(PACKED_BYTES)
                .ok_or_else(|| overflow("weight block"))?;
            let blk_start = row_bytes
                .checked_add(blk_off)
                .ok_or_else(|| overflow("weight block"))?;
            let blk_end = blk_start
                .checked_add(PACKED_BYTES)
                .ok_or_else(|| overflow("weight block"))?;
            let wrow = &weight[blk_start..blk_end];
            block.qs.copy_from_slice(wrow);
            let mut deq = [0.0f32; BlockMxfp4::BLOCK_SIZE];
            crate::tensor::quant::dequantize_mxfp4(&block, &mut deq);
            let base = out_row
                .checked_add(
                    b.checked_mul(BlockMxfp4::BLOCK_SIZE)
                        .ok_or_else(|| overflow("output block"))?,
                )
                .ok_or_else(|| overflow("output block"))?;
            for j in 0..PACKED_BYTES {
                out[base + 2 * j] = deq[j];
                out[base + 2 * j + 1] = deq[j + PACKED_BYTES];
            }
        }
    }
    Ok((out, vec![out_dim, in_dim]))
}

/// Decode one named sidecar tensor to F32 + ST (logical, dequantized)
/// shape. Accepted wire dtypes: F32/BF16/F16 pass through; F8_E4M3
/// (MXFP8, 32x32 UE8M0 blocks) and I8 (packed E2M1 FP4, one UE8M0 scale
/// per 32 K elements) resolve their `.scale` companion and dequantize.
/// Anything else names the tensor and refuses — never a silent
/// reinterpretation.
fn dspark_decode_named(
    shards: &crate::safetensors::ShardedSafeTensors,
    name: &str,
) -> ModelResult<(Vec<f32>, Vec<usize>)> {
    let info = shards.tensor_info(name).ok_or_else(|| {
        ModelError::ConfigError(format!("V41 DSpark tensor {name}: not in sidecar index"))
    })?;
    let data = shards.tensor_data(name).ok_or_else(|| {
        ModelError::ConfigError(format!("V41 DSpark tensor {name}: no data behind index"))
    })?;
    let numel: usize = info.shape.iter().product();
    let values = match info.dtype {
        crate::safetensors::SafeTensorsDtype::F8E4M3 => {
            if info.shape.len() != 2 {
                return Err(ModelError::ConfigError(format!(
                    "V41 DSpark tensor {name}: MXFP8 weight must be 2D, got {:?}",
                    info.shape
                )));
            }
            let (out_dim, in_dim) = (info.shape[0], info.shape[1]);
            if out_dim == 0 || in_dim == 0 {
                return Err(ModelError::ConfigError(format!(
                    "V41 DSpark tensor {name}: MXFP8 weight has a zero dimension {:?}",
                    info.shape
                )));
            }
            let expected = out_dim.checked_mul(in_dim).ok_or_else(|| {
                ModelError::ConfigError(format!(
                    "V41 DSpark tensor {name}: MXFP8 weight dims overflow (out {out_dim}, in {in_dim})"
                ))
            })?;
            if data.len() != expected {
                return Err(ModelError::ConfigError(format!(
                    "V41 DSpark tensor {name}: {} bytes != {out_dim} x {in_dim} MXFP8",
                    data.len()
                )));
            }
            let (sinfo, sdata) = dspark_scale_tensor(shards, name)?;
            if sinfo.shape.len() != 2 {
                return Err(ModelError::ConfigError(format!(
                    "V41 DSpark tensor {name}: scale companion must be 2D, got {:?}",
                    sinfo.shape
                )));
            }
            if sinfo.shape[0] == 0 || sinfo.shape[1] == 0 {
                return Err(ModelError::ConfigError(format!(
                    "V41 DSpark tensor {name}: scale companion has a zero dimension {:?}",
                    sinfo.shape
                )));
            }
            let scale_expected = sinfo.shape[0].checked_mul(sinfo.shape[1]).ok_or_else(|| {
                ModelError::ConfigError(format!(
                    "V41 DSpark tensor {name}: scale companion dims overflow {:?}",
                    sinfo.shape
                ))
            })?;
            if sdata.len() != scale_expected {
                return Err(ModelError::ConfigError(format!(
                    "V41 DSpark tensor {name}: scale companion {} bytes != {:?}",
                    sdata.len(),
                    sinfo.shape
                )));
            }
            let decoded = crate::model::engram::decode_mxfp8_2d(
                name,
                data,
                sdata,
                out_dim,
                in_dim,
                sinfo.shape[0],
                sinfo.shape[1],
            )
            .map_err(|e| ModelError::ConfigError(format!("V41 DSpark tensor {name}: {e}")))?;
            return Ok((decoded, vec![out_dim, in_dim]));
        }
        crate::safetensors::SafeTensorsDtype::I8 => {
            if info.shape.len() != 2 {
                return Err(ModelError::ConfigError(format!(
                    "V41 DSpark tensor {name}: packed FP4 weight must be 2D, got {:?}",
                    info.shape
                )));
            }
            let (out_dim, packed_cols) = (info.shape[0], info.shape[1]);
            let in_dim = packed_cols.checked_mul(2).ok_or_else(|| {
                ModelError::ConfigError(format!(
                    "V41 DSpark tensor {name}: packed FP4 in_dim overflow (packed cols {packed_cols})"
                ))
            })?;
            let (sinfo, sdata) = dspark_scale_tensor(shards, name)?;
            if sinfo.shape.len() != 2 || sinfo.shape[0] != out_dim {
                return Err(ModelError::ConfigError(format!(
                    "V41 DSpark tensor {name}: expected scale [{out_dim}, {}], got {:?}",
                    in_dim / 32,
                    sinfo.shape
                )));
            }
            return dspark_decode_packed_fp4(name, data, sdata, out_dim, in_dim, sinfo.shape[1]);
        }
        crate::safetensors::SafeTensorsDtype::F32 => {
            if data.len() != numel * 4 {
                return Err(ModelError::ConfigError(format!(
                    "V41 DSpark tensor {name}: {} bytes != {numel} F32",
                    data.len()
                )));
            }
            data.as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        }
        crate::safetensors::SafeTensorsDtype::BF16 => {
            if data.len() != numel * 2 {
                return Err(ModelError::ConfigError(format!(
                    "V41 DSpark tensor {name}: {} bytes != {numel} BF16",
                    data.len()
                )));
            }
            data.as_chunks::<2>()
                .0
                .iter()
                .map(|c| f32::from_bits(u32::from(u16::from_le_bytes([c[0], c[1]])) << 16))
                .collect()
        }
        crate::safetensors::SafeTensorsDtype::F16 => {
            if data.len() != numel * 2 {
                return Err(ModelError::ConfigError(format!(
                    "V41 DSpark tensor {name}: {} bytes != {numel} F16",
                    data.len()
                )));
            }
            data.as_chunks::<2>()
                .0
                .iter()
                .map(|c| half::f16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32())
                .collect()
        }
        other => {
            return Err(ModelError::ConfigError(format!(
                "V41 DSpark tensor {name}: unsupported dtype {other:?} \
                 (need F32/BF16/F16/F8_E4M3/I8)"
            )));
        }
    };
    Ok((values, info.shape.clone()))
}

/// Resolve one stage tensor to F32 + ST shape, trying every candidate.
fn dspark_resolve_f32(
    shards: &crate::safetensors::ShardedSafeTensors,
    stage: u32,
    base: &str,
) -> ModelResult<(Vec<f32>, Vec<usize>)> {
    let mut tried = Vec::new();
    for name in dspark_candidates(stage, base) {
        if shards.tensor_info(&name).is_some() {
            return dspark_decode_named(shards, &name);
        }
        tried.push(name);
    }
    Err(ModelError::ConfigError(format!(
        "V41 DSpark tensor mtp.{stage}.{base} not in sidecar index (tried {})",
        tried.join(", ")
    )))
}

/// Collect every sidecar tensor under one multi-tensor inventory stem
/// (`mtp.{stage}.{stem}` plus dotted suffixes, with `model.`-prefixed
/// variants), sorted expert-numerically (digit runs compare by value, so
/// `experts.2.` sorts before `experts.10.` whether or not the checkpoint
/// zero-pads indices). Real shards store these groups per-tensor.
fn dspark_stem_group(
    shards: &crate::safetensors::ShardedSafeTensors,
    stage: u32,
    stem: &str,
) -> Vec<String> {
    let exact = format!("mtp.{stage}.{stem}");
    let prefix = format!("{exact}.");
    let model_exact = format!("model.{exact}");
    let model_prefix = format!("{model_exact}.");
    let mut names: Vec<String> = shards
        .tensor_names()
        .into_iter()
        .filter(|n| {
            n == &exact
                || n.starts_with(&prefix)
                || n == &model_exact
                || n.starts_with(&model_prefix)
        })
        .collect();
    dspark_sort_numeric(&mut names);
    names
}

/// Numeric-aware name sort: split into digit/non-digit runs, compare digit
/// runs by value. Keeps per-expert groups of N consecutive tensors aligned
/// to expert order under either zero-padded or plain index suffixes.
fn dspark_sort_numeric(names: &mut [String]) {
    names.sort_by_key(|n| dspark_name_key(n));
}

/// Sort key for [`dspark_sort_numeric`]: alternating text/numeric chunks.
fn dspark_name_key(name: &str) -> Vec<DsparkNameChunk> {
    let mut out = Vec::new();
    let mut text = String::new();
    let mut digits = String::new();
    let flush_text = |text: &mut String, out: &mut Vec<DsparkNameChunk>| {
        if !text.is_empty() {
            out.push(DsparkNameChunk::Text(std::mem::take(text)));
        }
    };
    let flush_digits = |digits: &mut String, out: &mut Vec<DsparkNameChunk>| {
        if !digits.is_empty() {
            let raw = std::mem::take(digits);
            out.push(DsparkNameChunk::Num(raw.parse::<u64>().unwrap_or(u64::MAX)));
            out.push(DsparkNameChunk::Text(raw.len().to_string()));
        }
    };
    for c in name.chars() {
        if c.is_ascii_digit() {
            flush_text(&mut text, &mut out);
            digits.push(c);
        } else {
            flush_digits(&mut digits, &mut out);
            text.push(c);
        }
    }
    flush_digits(&mut digits, &mut out);
    flush_text(&mut text, &mut out);
    out
}

/// One chunk of a [`dspark_name_key`]: text compares lexicographically,
/// numbers by value (plus a digit-length tiebreak so `02` and `2` order
/// deterministically).
#[derive(Debug, PartialEq, Eq, PartialOrd, Ord)]
enum DsparkNameChunk {
    Num(u64),
    Text(String),
}

/// Quant scale companion: a `*scale*` / `*inv*` sibling that carries no
/// weight role of its own. Lowercased so either checkpoint spelling
/// classifies the same.
fn dspark_is_scale_companion(name: &str) -> bool {
    let lower = name.to_lowercase();
    lower.contains("scale") || lower.contains("inv")
}

/// Vision-span companion (`bias_vl`), matched by exact name or suffix — a
/// bare `contains("vl")` would misclassify any future name that merely
/// embeds the letters.
fn dspark_is_vl(name: &str) -> bool {
    name == "bias_vl" || name.ends_with(".bias_vl") || name.ends_with("_vl")
}

/// Pick one SwiGLU role out of a decoded name group by suffix aliases,
/// ignoring quant scale companions (`*scale*`, `*inv*`). Requires exactly
/// one hit — zero or several refuse loudly listing the group, so a
/// checkpoint whose suffix convention differs (Task 6 grounds it against
/// real headers) can never misroute gate/up/down silently.
fn dspark_pick_role<'a>(
    names: &[&'a str],
    stage: u32,
    stem: &str,
    role: &str,
    aliases: &[&str],
) -> ModelResult<&'a str> {
    let hits: Vec<&str> = names
        .iter()
        .copied()
        .filter(|n| {
            !dspark_is_scale_companion(n) && aliases.iter().any(|a| n.to_lowercase().contains(a))
        })
        .collect();
    if hits.len() == 1 {
        return Ok(hits[0]);
    }
    Err(ModelError::ConfigError(format!(
        "V41 DSpark stage {stage} mtp.{stage}.{stem}: need exactly one {role} tensor, found {} in [{}]",
        hits.len(),
        names.join(", ")
    )))
}

/// Fold one ST 2D weight (`[out, in]` row-major) into a GGUF `[in, out]`
/// tensor: same bytes, swapped shape (ST row-major `[out, in]` bytes ARE
/// GGUF column-major `[in, out]` bytes — the trick `SafeTensorsLoader`
/// uses, matching the old `t2` closure this replaced).
fn dspark_wrap_2d(
    data: Vec<f32>,
    shape: &[usize],
    stage: u32,
    what: &str,
    hidden: usize,
    out_dim: usize,
) -> ModelResult<Tensor> {
    if shape != [out_dim, hidden] {
        return Err(ModelError::TensorShapeMismatch {
            name: format!("mtp.{stage}.{what}"),
            expected: vec![out_dim, hidden],
            got: shape.to_vec(),
        });
    }
    Tensor::from_f32(&data, vec![hidden, out_dim])
        .map_err(|e| ModelError::ConfigError(format!("V41 DSpark stage {stage} {what}: {e}")))
}

/// Router + bias from the `ffn.gate` stem group. The inventory carries 3
/// tensors per stage here: the 2D `[n_exp, hidden]` router (GGUF
/// `[hidden, n_exp]`, expert-major rows for [`v41_route`]) and the 1D
/// `[n_exp]` routing bias (`exp_probs_b`). The reference `Gate` adds the
/// bias before top-k, so a group without one refuses loudly instead of
/// routing bias-free and silently selecting different experts — and the
/// 64-stem inventory carries no standalone bias-like `mtp.*` tensor
/// (verified: no `bias`/`exp_probs` stem), so there is nothing else to
/// fall back to. Any third group member is named in the refusal: Task 6
/// grounds the gate-group layout against real headers.
fn dspark_gate_group(
    shards: &crate::safetensors::ShardedSafeTensors,
    stage: u32,
    hidden: usize,
    n_exp: usize,
) -> ModelResult<(Tensor, Tensor)> {
    // A quantized router contributes a `.scale` companion of its own; drop
    // scale companions before the count check so router + `.scale` does not
    // read as an extra non-bias member. The scale is consumed inside
    // `dspark_decode_named` when the router itself is decoded.
    let names: Vec<String> = dspark_stem_group(shards, stage, DSPARK_GATE_STEM)
        .into_iter()
        .filter(|n| !dspark_is_scale_companion(n))
        .collect();
    if names.len() != 3 {
        return Err(ModelError::ConfigError(format!(
            "V41 DSpark stage {stage} mtp.{stage}.ffn.gate: need 3 tensors (router + bias + bias_vl), found {} in [{}]",
            names.len(),
            names.join(", ")
        )));
    }
    let mut decoded = Vec::with_capacity(names.len());
    for name in &names {
        decoded.push((name.clone(), dspark_decode_named(shards, name)?));
    }
    let router_hit = decoded
        .iter()
        .filter(|(_, (_, shape))| shape.len() == 2)
        .collect::<Vec<_>>();
    if router_hit.len() != 1 {
        return Err(ModelError::ConfigError(format!(
            "V41 DSpark stage {stage} mtp.{stage}.ffn.gate: need exactly one 2D router, found {} in [{}]",
            router_hit.len(),
            names.join(", ")
        )));
    }
    let (router_name, (router_data, router_shape)) = router_hit[0].clone();
    let router = dspark_wrap_2d(
        router_data,
        &router_shape,
        stage,
        "ffn.gate(router)",
        hidden,
        n_exp,
    )?;
    // Text-only inference uses the plain bias; `bias_vl` is the vision-span
    // routing bias (reference `Gate.forward` reads it only when
    // `image_mask` is Some). Select the non-`vl` 1D `[n_exp]` tensor
    // explicitly — several 1D members share the shape, and picking the
    // wrong one would silently misroute.
    let bias_hits = decoded
        .iter()
        .filter(|(name, (_, shape))| shape.len() == 1 && shape[0] == n_exp && !dspark_is_vl(name))
        .collect::<Vec<_>>();
    let bias_name = match bias_hits.as_slice() {
        [(name, _)] => name.clone(),
        [] => {
            return Err(ModelError::ConfigError(format!(
                "V41 DSpark stage {stage}: no 1D [{n_exp}] text routing bias in \
                 mtp.{stage}.ffn.gate [{}]; the reference Gate adds exp_probs_b before top-k, \
                 so bias-free routing would select different experts — refusing instead of \
                 silently degrading",
                names.join(", ")
            )));
        }
        _ => {
            return Err(ModelError::ConfigError(format!(
                "V41 DSpark stage {stage}: {} 1D [{n_exp}] text routing biases in \
                 mtp.{stage}.ffn.gate [{}]; exactly one is expected",
                bias_hits.len(),
                names.join(", ")
            )));
        }
    };
    let (bias_data, bias_shape) = dspark_decode_named(shards, &bias_name)?;
    let bias = Tensor::from_f32(&bias_data, bias_shape).map_err(|e| {
        ModelError::ConfigError(format!("V41 DSpark stage {stage} ffn.gate(bias): {e}"))
    })?;
    for (name, _) in &decoded {
        // `bias_vl` is the unused companion on the text path; every other
        // member must be the router or the text bias.
        if name != &router_name && name != &bias_name && !dspark_is_vl(name) {
            let (_, shape) = dspark_decode_named(shards, name)?;
            return Err(ModelError::ConfigError(format!(
                "V41 DSpark stage {stage} mtp.{stage}.ffn.gate: unexpected tensor {name} with shape {shape:?} \
                 (router {router_name} + bias {bias_name} identified; Task 6 grounds the gate-group layout)"
            )));
        }
    }
    Ok((router, bias))
}

/// Routed experts from the `ffn.experts` stem group: `n_exp` per-expert
/// groups of 6 consecutive tensors (sorted expert-numerically), gate/up/
/// down picked by role suffix, each ST `[inter, hidden]` transposed into
/// the fused GGUF `[hidden, inter, n_exp]` the splitter reads. SwiGLU
/// shape cross-checks (gate == up, down transposed) run per expert; every
/// expert's gate shape must match the first, so a misaligned grouping
/// refuses instead of shuffling experts. Returns the three fused tensors
/// plus the intermediate dim.
fn dspark_expert_group(
    shards: &crate::safetensors::ShardedSafeTensors,
    stage: u32,
    hidden: usize,
    n_exp: usize,
) -> ModelResult<(Tensor, Tensor, Tensor, usize)> {
    let names = dspark_stem_group(shards, stage, DSPARK_EXPERTS_STEM);
    if names.len() != n_exp * 6 {
        return Err(ModelError::ConfigError(format!(
            "V41 DSpark stage {stage} mtp.{stage}.ffn.experts: need {n_exp} x 6 = {} per-tensor experts, found {}",
            n_exp * 6,
            names.len()
        )));
    }
    let mut gate_parts: Vec<Vec<f32>> = Vec::with_capacity(n_exp);
    let mut up_parts: Vec<Vec<f32>> = Vec::with_capacity(n_exp);
    let mut down_parts: Vec<Vec<f32>> = Vec::with_capacity(n_exp);
    let mut inter = 0usize;
    for (e, chunk) in names.chunks(6).enumerate() {
        let chunk_refs: Vec<&str> = chunk.iter().map(String::as_str).collect();
        // Reference `Expert`: gate = w1, up = w3, down = w2.
        let gate_name = dspark_pick_role(
            &chunk_refs,
            stage,
            DSPARK_EXPERTS_STEM,
            "gate",
            &["gate", "w1"],
        )?;
        let up_name =
            dspark_pick_role(&chunk_refs, stage, DSPARK_EXPERTS_STEM, "up", &["up", "w3"])?;
        let down_name = dspark_pick_role(
            &chunk_refs,
            stage,
            DSPARK_EXPERTS_STEM,
            "down",
            &["down", "w2"],
        )?;
        let (gate_data, gate_shape) = dspark_decode_named(shards, gate_name)?;
        let (up_data, up_shape) = dspark_decode_named(shards, up_name)?;
        let (down_data, down_shape) = dspark_decode_named(shards, down_name)?;
        if gate_shape.len() != 2 || gate_shape[1] != hidden || up_shape != gate_shape {
            return Err(ModelError::TensorShapeMismatch {
                name: format!("mtp.{stage}.ffn.experts expert {e} gate/up"),
                expected: vec![gate_shape[0], hidden],
                got: up_shape.clone(),
            });
        }
        if down_shape != [hidden, gate_shape[0]] {
            return Err(ModelError::TensorShapeMismatch {
                name: format!("mtp.{stage}.ffn.experts expert {e} down"),
                expected: vec![hidden, gate_shape[0]],
                got: down_shape.clone(),
            });
        }
        if e == 0 {
            inter = gate_shape[0];
        } else if gate_shape[0] != inter {
            return Err(ModelError::TensorShapeMismatch {
                name: format!("mtp.{stage}.ffn.experts expert {e} gate"),
                expected: vec![inter, hidden],
                got: gate_shape.clone(),
            });
        }
        gate_parts.push(gate_data);
        up_parts.push(up_data);
        down_parts.push(down_data);
    }
    // Each decoded weight is already in fused byte order: an ST `[out, in]`
    // row-major blob is the same bytes as a GGUF `[in, out]` column-major
    // one, and expert `e` occupies the contiguous trailing slice, so the
    // expert blobs concatenate verbatim. Gate/up fuse to
    // `[hidden, inter, n_exp]`, down to `[inter, hidden, n_exp]`.
    let stack = |parts: Vec<Vec<f32>>, shape: Vec<usize>, what: &str| -> ModelResult<Tensor> {
        let expected = hidden * inter;
        let mut flat = Vec::with_capacity(n_exp * expected);
        for (e, data) in parts.iter().enumerate() {
            if data.len() != expected {
                return Err(ModelError::ConfigError(format!(
                    "V41 DSpark stage {stage} {what} expert {e}: {} values != {hidden} x {inter}",
                    data.len()
                )));
            }
            flat.extend_from_slice(data);
        }
        Tensor::from_f32(&flat, shape)
            .map_err(|e| ModelError::ConfigError(format!("V41 DSpark stage {stage} {what}: {e}")))
    };
    Ok((
        stack(gate_parts, vec![hidden, inter, n_exp], "ffn.experts(gate)")?,
        stack(up_parts, vec![hidden, inter, n_exp], "ffn.experts(up)")?,
        stack(down_parts, vec![inter, hidden, n_exp], "ffn.experts(down)")?,
        inter,
    ))
}

/// Shared experts from the `ffn.shared_experts` stem group (6 tensors):
/// gate/up/down 2D weights by role suffix, each ST `[inter, hidden]`
/// transposed to GGUF `[hidden, inter]` and cross-checked against the
/// routed experts' intermediate dim. The remaining group members are
/// named in the refusal (Task 6 grounds the shared-group layout).
fn dspark_shared_group(
    shards: &crate::safetensors::ShardedSafeTensors,
    stage: u32,
    hidden: usize,
    inter: usize,
) -> ModelResult<(Tensor, Tensor, Tensor)> {
    let names = dspark_stem_group(shards, stage, DSPARK_SHARED_STEM);
    if names.len() != 6 {
        return Err(ModelError::ConfigError(format!(
            "V41 DSpark stage {stage} mtp.{stage}.ffn.shared_experts: need 6 tensors, found {} in [{}]",
            names.len(),
            names.join(", ")
        )));
    }
    let refs: Vec<&str> = names.iter().map(String::as_str).collect();
    // Reference `Expert`: gate = w1, up = w3, down = w2.
    let gate_name = dspark_pick_role(&refs, stage, DSPARK_SHARED_STEM, "gate", &["gate", "w1"])?;
    let up_name = dspark_pick_role(&refs, stage, DSPARK_SHARED_STEM, "up", &["up", "w3"])?;
    let down_name = dspark_pick_role(&refs, stage, DSPARK_SHARED_STEM, "down", &["down", "w2"])?;
    let (gate_data, gate_shape) = dspark_decode_named(shards, gate_name)?;
    let (up_data, up_shape) = dspark_decode_named(shards, up_name)?;
    let (down_data, down_shape) = dspark_decode_named(shards, down_name)?;
    let gate = dspark_wrap_2d(
        gate_data,
        &gate_shape,
        stage,
        "ffn.shared_experts(gate)",
        hidden,
        inter,
    )?;
    let up = dspark_wrap_2d(
        up_data,
        &up_shape,
        stage,
        "ffn.shared_experts(up)",
        hidden,
        inter,
    )?;
    let down = dspark_wrap_2d(
        down_data,
        &down_shape,
        stage,
        "ffn.shared_experts(down)",
        inter,
        hidden,
    )?;
    for name in &names {
        // Each quantized weight carries its own `.scale` companion (the
        // group is 3 weights + 3 scales); the scales are consumed inside
        // `dspark_decode_named`, so step over them here.
        if dspark_is_scale_companion(name) {
            continue;
        }
        if name != gate_name && name != up_name && name != down_name {
            let (_, shape) = dspark_decode_named(shards, name)?;
            return Err(ModelError::ConfigError(format!(
                "V41 DSpark stage {stage} mtp.{stage}.ffn.shared_experts: unexpected tensor {name} with shape {shape:?} \
                 (gate/up/down identified; Task 6 grounds the shared-group layout)"
            )));
        }
    }
    Ok((gate, up, down))
}

/// Build-time ST sidecar hook for the draft (mirrors
/// [`maybe_attach_engram_sidecar`]): when [`DSPARK_DIR_ENV`] names a
/// directory, attach now so the first forward can already draft. Unset /
/// empty means GGUF-only plain decode; an unusable directory warns loudly
/// and stays detached rather than failing the load.
fn maybe_attach_dspark_sidecar(model: &mut DeepSeekV41Model) {
    let dir = match std::env::var(DSPARK_DIR_ENV) {
        Ok(dir) if !dir.is_empty() => dir,
        _ => return,
    };
    if model
        .config
        .v41_attn
        .as_ref()
        .is_none_or(|v| v.dspark_target_layers.is_empty())
    {
        return;
    }
    if let Err(e) = model.attach_dspark_tables(std::path::Path::new(&dir)) {
        tracing::warn!("V41 DSpark sidecar {dir} unusable ({e}); decoding plain greedy");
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
        // Resident routed-expert path. On CUDA builds this is the fused
        // engine's MoE seam ([`crate::backend::cuda::v41_moe`]): one
        // implementation for both the CPU and fused forwards, so they cannot
        // drift. The non-CUDA build keeps the inline split+run (the seam
        // module is compiled only under the `cuda` feature).
        #[cfg(feature = "cuda")]
        {
            let _ = (gate_t, up_t, down_t, prefix);
            crate::backend::cuda::v41_moe::fused_v41_moe_forward(self, layer_idx, x, top_k, backend)
        }
        #[cfg(not(feature = "cuda"))]
        {
            let experts = v41_split_experts(gate_t, up_t, down_t, n_exp, &prefix)?;
            LocalExpertExecutor {
                experts: &experts,
                shared: &shared,
                backend,
            }
            .run_experts(x, &idx, &weights)
        }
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
#[derive(Debug, Clone)]
pub(crate) struct V41SeqPrep {
    /// F32 embedding table, GGUF `[hidden, vocab]` (column `t` is token
    /// `t`'s embedding).
    embed: Tensor,
    /// One entry per layer.
    layers: Vec<V41LayerPrep>,
}

/// Per-layer prepared weights (router + HC + sinks, all F32).
#[derive(Debug, Clone)]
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
/// Device override for a DENSE layer's attention sub-step.
///
/// When a [`DeepSeekV41Model`] forward is driven with such a hook (via
/// [`DeepSeekV41Model::forward_with_cache_hooked`]), every dense layer's
/// [`DeepSeekV41Model::attn_step`] delegates its entire body to
/// [`Self::dense_attn`] instead of running the host attend + grouped-O. The
/// implementor (the CUDA fused engine) runs the attend and the grouped-O
/// projection on the GPU, writing the same post-RoPE KV into `window` the
/// host path would, so the caller's cache lifecycle is byte-compatible.
///
/// The hook fires ONLY for dense layers (`compress_ratio == 0`, no
/// compressor/indexer); compressed layers keep the host `attn_step`, which
/// owns the compressor pool, indexer selection, and cross-layer source
/// swaps this narrow seam deliberately does not touch. The stock forward
/// passes no hook, so the CPU path is unchanged.
pub trait V41DenseAttnHook {
    /// Run one dense layer's attention over the post-norm vector `a` at
    /// `position`, returning the hidden-sized attention output and filing
    /// this token's post-RoPE KV into `window` (exactly as the host dense
    /// path does).
    ///
    /// # Errors
    ///
    /// Returns [`ModelError`] if the device attention step fails (bad
    /// shape, kernel launch, non-finite output) or `layer` is not dense.
    fn dense_attn(
        &self,
        model: &DeepSeekV41Model,
        layer: &DeepSeekV41Layer,
        a: &[f32],
        position: usize,
        window: &mut Csa2WindowCache,
        backend: &dyn Backend,
    ) -> ModelResult<Vec<f32>>;

    /// Device twin of [`csa2_attend`] for a COMPRESSED layer's assembled
    /// key set (window ++ selected compressed rows).
    ///
    /// The host `attn_step` keeps every bookkeeping-entangled sub-op on the
    /// host for compressed layers — the compressor pool inside
    /// [`Csa2Compressor::step`] (which files `caches[li].compressed` and the
    /// shared last-writer mirror) and the indexer scoring/selection inside
    /// [`Csa2Indexer::select`] (which publishes `shared.index_k`,
    /// `shared.candidates`, and `shared.topk_idxs`). Those live in `csa2`
    /// and cannot be spliced to the device without a scorer/pool seam there,
    /// so they stay byte-identical to the CPU reference. Only this attend
    /// over the already-assembled, already-committed key set — which touches
    /// no shared state — is routed to the device.
    ///
    /// The default runs the host [`csa2_attend`], so a hook that only wants
    /// the dense seam (or a non-CUDA build) is unaffected.
    ///
    /// `keys` are borrowed rows exactly as [`csa2_attend`] takes them; the
    /// implementor flattens them for the kernel. Returns the
    /// `[n_heads * head_dim]` attended output (pre-inverse-rope), matching
    /// [`csa2_attend`]'s contract.
    ///
    /// # Errors
    ///
    /// Returns [`ModelError`] if the device attend fails (bad shape, kernel
    /// launch, non-finite output).
    fn compressed_attend(
        &self,
        q: &[f32],
        keys: &[&[f32]],
        sinks: &[f32],
        scale: f32,
        n_heads: usize,
        head_dim: usize,
    ) -> ModelResult<Vec<f32>> {
        let _ = (n_heads, head_dim);
        Ok(csa2_attend(q, keys, sinks, scale))
    }

    /// Device twin of [`csa2_grouped_o`] for a COMPRESSED layer's grouped
    /// low-rank output projection.
    ///
    /// The inverse-RoPE that precedes it and the source selection that
    /// precedes the attend stay on the host; this is the pure grouped
    /// matmul + `wo_b` mix, touching no shared state. The default runs the
    /// host [`csa2_grouped_o`], so a hook that does not override it (or a
    /// non-CUDA build) is unaffected.
    ///
    /// # Errors
    ///
    /// Returns [`ModelError`] if the device grouped-O fails (bad geometry,
    /// kernel launch, non-finite output).
    fn compressed_grouped_o(
        &self,
        o_heads: &[f32],
        output_a: &Tensor,
        output_b: &Linear,
        n_groups: usize,
        backend: &dyn Backend,
    ) -> ModelResult<Vec<f32>> {
        csa2_grouped_o(o_heads, output_a, output_b, n_groups, backend)
    }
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
        self.prepare_works_for(&self.layers, dense_rope, compress_rope)
    }

    /// Slice-parameterized work builder behind [`Self::prepare_works`].
    /// The DSpark draft stages reuse it for their own dense layers (same
    /// attention geometry as the main stack, so the same wrappers apply;
    /// a draft-only slice simply never resolves a kv/index source).
    fn prepare_works_for(
        &self,
        layers: &[DeepSeekV41Layer],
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
        let mut works = Vec::with_capacity(layers.len());
        for (li, layer) in layers.iter().enumerate() {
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

    /// [`Self::forward_with_cache`] with a device override for dense-layer
    /// attention.
    ///
    /// Identical to the stock forward, except every DENSE layer routes its
    /// attention sub-step through `dense_hook` (the CUDA fused engine's
    /// device attend + grouped-O) instead of the host path. Compressed
    /// layers, the MoE block, norms, and the output head are unchanged, so
    /// the logits match the stock forward within GPU rounding — the fused
    /// engine's parity tests pin this. Used by the fused engine to exercise
    /// the verified device dense-attention step on the real forward path.
    ///
    /// # Errors
    ///
    /// Returns [`ModelError`] on the same conditions as
    /// [`Self::forward_with_cache`], plus any error the hook surfaces.
    pub fn forward_with_cache_hooked(
        &self,
        tokens: &[u32],
        cache: &mut DeepSeekV41Cache,
        backend: &dyn Backend,
        dense_hook: &dyn V41DenseAttnHook,
    ) -> ModelResult<Tensor> {
        let hidden_normed =
            self.final_hidden_inner(tokens, cache, backend, None, Some(dense_hook))?;
        crate::model::deepseek::logits_from_hidden(
            &self.output_weight,
            self.config.vocab_size,
            &hidden_normed,
            backend,
        )
    }

    /// [`Self::final_hidden_with_cache`] with the same device override for
    /// dense-layer attention that [`Self::forward_with_cache_hooked`] uses.
    ///
    /// Exists so the fused CUDA engine can serve `hidden_states` off the
    /// *same* path its `forward` runs: without this, hidden-state extraction
    /// on the fused engine would either be unavailable (the `Model` trait
    /// default errors with `UnsupportedCapability`) or silently take the host
    /// attention path while `forward` took the device one, so the two would
    /// disagree by more than GPU rounding.
    ///
    /// Returns the last token's post-`output_norm` hidden state — the vector
    /// the LM head consumes — which is what teacher-labelling and embedding
    /// extraction want.
    ///
    /// # Errors
    ///
    /// Returns [`ModelError`] on the same conditions as
    /// [`Self::final_hidden_with_cache`], plus any error the hook surfaces.
    pub fn final_hidden_with_cache_hooked(
        &self,
        tokens: &[u32],
        cache: &mut DeepSeekV41Cache,
        backend: &dyn Backend,
        dense_hook: &dyn V41DenseAttnHook,
    ) -> ModelResult<Tensor> {
        self.final_hidden_inner(tokens, cache, backend, None, Some(dense_hook))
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
        self.final_hidden_inner(tokens, cache, backend, None, None)
    }

    /// [`Self::final_hidden_with_cache`] plus optional DSpark window sync:
    /// with `dsync`, every committed token's `main_x` is projected and
    /// filed into the draft windows at its own position, keeping them
    /// aligned with the main cache for the next draft step. The stock path
    /// passes `None` (draft windows are driver state, never touched by
    /// plain forwards — verification runs on a clone, so it must not sync
    /// either). The last-token `dspark_main_hidden` stash happens whenever
    /// a draft is attached, with or without sync.
    ///
    /// `dense_hook`, when set, overrides every dense layer's attention
    /// sub-step with a device implementation (see
    /// [`Self::forward_with_cache_hooked`]); `None` keeps the host path.
    fn final_hidden_inner(
        &self,
        tokens: &[u32],
        cache: &mut DeepSeekV41Cache,
        backend: &dyn Backend,
        mut dsync: Option<&mut DsparkWindowSync>,
        dense_hook: Option<&dyn V41DenseAttnHook>,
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
        // DSpark draft-window sync state, built once per call (not per
        // token): one (wkv, kv_norm) pair per draft stage plus the dense
        // rope table the draft attention shares with dense main layers.
        // Requesting a sync without an attached draft is a driver bug, not
        // a silent no-op.
        let draft_kv: Option<Vec<(Linear, RMSNorm)>> =
            match (dsync.as_mut(), self.dspark_attached.as_ref()) {
                (Some(_), None) => {
                    return Err(ModelError::ConfigError(
                        "V41 DSpark window sync needs an attached draft head".into(),
                    ));
                }
                (Some(_), Some(draft)) => Some(
                    draft
                        .draft_layers
                        .iter()
                        .enumerate()
                        .map(|(i, layer)| {
                            let wkv = Linear::new(layer.attn_kv.clone(), None).map_err(|e| {
                                ModelError::ConfigError(format!("dspark.{i}.attn_kv linear: {e}"))
                            })?;
                            let norm_src =
                                crate::model::deepseek::tensor_to_f32(layer.attn_kv_a_norm.clone())
                                    .map_err(|e| {
                                        ModelError::ConfigError(format!(
                                            "dspark.{i}.attn_kv_a_norm dequant: {e}"
                                        ))
                                    })?;
                            let kv_norm =
                                RMSNorm::new(norm_src, self.config.norm_eps).map_err(|e| {
                                    ModelError::ConfigError(format!(
                                        "dspark.{i}.attn_kv_a_norm norm: {e}"
                                    ))
                                })?;
                            Ok((wkv, kv_norm))
                        })
                        .collect::<ModelResult<Vec<_>>>()?,
                ),
                _ => None,
            };
        // Chained pre-mix: the identity mix selects stream 0 for the
        // first layer's attention (reference `make_identity_pre_mix`).
        let mut pre_mix = vec![0.0f32; mult];
        pre_mix[0] = 1.0;
        let mut last_streams = vec![0.0f32; mult * hidden];
        for (ti, &token) in tokens.iter().enumerate() {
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
            // DSpark target means for this token (empty unless a draft is
            // attached — `run_token` only fills the sink when targets are
            // configured).
            let mut means: Vec<Vec<f32>> = Vec::new();
            let dspark_arg = self
                .dspark_attached
                .as_ref()
                .map(|d| (d.target_layers.as_slice(), &mut means));
            last_streams = self.run_token(
                token,
                position,
                &mut pre_mix,
                &mut works,
                cache,
                backend,
                rope_dim,
                engram_hashes.as_ref(),
                dspark_arg,
                dense_hook,
            )?;
            // Stash + sync the target means: the concatenated means are
            // the reference `main_hidden` for this token. The stash feeds
            // the next draft's `forward_embed`; the sync files this
            // token's `main_x` into every draft window at its own position
            // (reference `DSparkAttention` prefill/decode seeding).
            if let Some(draft) = self.dspark_attached.as_ref() {
                if means.len() != draft.target_layers.len() {
                    return Err(ModelError::ConfigError(format!(
                        "V41 DSpark collected {} target means for {} target layers",
                        means.len(),
                        draft.target_layers.len()
                    )));
                }
                let main_hidden: Vec<f32> = means.into_iter().flatten().collect();
                if ti + 1 == tokens.len() {
                    cache.dspark_main_hidden = Some(main_hidden.clone());
                }
                if let (Some(sync), Some(kv_pairs)) = (dsync.as_mut(), draft_kv.as_ref()) {
                    let main_x = draft.main_x(&main_hidden, backend)?;
                    let n_win = sync.windows.len();
                    for (stage, (wkv, kv_norm)) in kv_pairs.iter().enumerate() {
                        let x_t = Tensor::from_f32(&main_x, vec![hidden])?;
                        let mut kv_t = Tensor::zeros(vec![self.head_dim], DType::F32);
                        wkv.forward(&x_t, &mut kv_t, backend)
                            .map_err(ModelError::Backend)?;
                        let mut kv_n = Tensor::zeros(vec![self.head_dim], DType::F32);
                        kv_norm
                            .forward(&kv_t, &mut kv_n, backend)
                            .map_err(ModelError::Backend)?;
                        let mut kv = kv_n.as_f32()?.to_vec();
                        csa2_rope_in_place(
                            &mut kv,
                            self.head_dim,
                            rope_dim,
                            position,
                            &dense_rope,
                            false,
                        )?;
                        let win = sync.windows.get_mut(stage).ok_or_else(|| {
                            ModelError::ConfigError(format!(
                                "V41 DSpark sync has {n_win} windows for {} draft stages",
                                draft.draft_layers.len()
                            ))
                        })?;
                        win.window.write(kv, position).map_err(|e| {
                            ModelError::ConfigError(format!(
                                "dspark.{stage} window write at pos {position}: {e}"
                            ))
                        })?;
                    }
                }
            }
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
    ///
    /// `dspark` collects this token's target-layer input-stream means for
    /// the DSpark draft (`targets` selects layers, `means` receives one
    /// `[hidden]` mean per target in layer order — the reference
    /// `main_hiddens.append(h.mean(dim=2))`, read at the attention input,
    /// not the output). `None` on the stock path.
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
        dspark: Option<(&[u32], &mut Vec<Vec<f32>>)>,
        dense_hook: Option<&dyn V41DenseAttnHook>,
    ) -> ModelResult<Vec<f32>> {
        let hidden = self.config.hidden_size;
        let mult = self.hc_mult;
        let prep = cache.prepared.as_ref().ok_or_else(|| {
            ModelError::ConfigError("V41 forward ran without prepared weights".into())
        })?;
        let emb = Self::embed_token_prep(prep, token, hidden)?;
        let mut streams = emb.repeat(mult);
        let top_k = self.config.num_experts_per_token;
        let mut dspark = dspark;
        for (li, layer) in self.layers.iter().enumerate() {
            // Reference `Transformer.forward`: the MTP head reads the
            // attention INPUT of its target layers — the incoming streams,
            // averaged over the `hc_mult` copies.
            if let Some((targets, means)) = dspark.as_mut()
                && targets.iter().any(|&t| t as usize == li)
            {
                let mut mean = vec![0.0f32; hidden];
                for c in 0..mult {
                    for (d, s) in mean.iter_mut().zip(&streams[c * hidden..(c + 1) * hidden]) {
                        *d += *s;
                    }
                }
                let inv = 1.0 / mult as f32;
                for d in mean.iter_mut() {
                    *d *= inv;
                }
                means.push(mean);
            }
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
                dense_hook,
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
                self.config.num_experts,
                self.config.expert_intermediate_size,
                true,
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
        dense_hook: Option<&dyn V41DenseAttnHook>,
    ) -> ModelResult<Vec<f32>> {
        let p = format!("blk.{li}");
        let hidden = self.config.hidden_size;
        let n_heads = self.config.num_heads;
        let head_dim = self.head_dim;
        let ratio = layer.compress_ratio as usize;

        // Device dense-attention seam: a set hook takes over the WHOLE
        // attention sub-step for dense layers (`ratio == 0`, no
        // compressor/indexer), running the attend + grouped-O projection on
        // the GPU and filing this token's post-RoPE KV into the same window
        // ring the host path writes. Compressed layers never take this seam
        // — they own the compressor pool / indexer selection / cross-layer
        // source swaps below, which the dense device step does not touch.
        if let Some(hook) = dense_hook
            && ratio == 0
            && !layer.is_kv_source
            && !layer.is_index_source
        {
            return hook.dense_attn(self, layer, a, position, &mut caches[li].window, backend);
        }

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
        // Compressed layers keep the compressor pool + indexer selection +
        // cross-layer bookkeeping on the host (done above), but route the
        // pure attend over the already-assembled key set to the device when
        // a hook is present — the hook's default is the host `csa2_attend`,
        // so the stock CPU forward is unchanged.
        let mut o = match dense_hook {
            Some(hook) => hook.compressed_attend(&q, &keys, sinks, scale, n_heads, head_dim)?,
            None => csa2_attend(&q, &keys, sinks, scale),
        };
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
        let o_groups = self
            .config
            .v41_attn
            .as_ref()
            .map(|v| v.o_groups)
            .unwrap_or(0);
        match dense_hook {
            Some(hook) => {
                hook.compressed_grouped_o(&o, &layer.attn_output_a, &work.wo_b, o_groups, backend)
            }
            None => csa2_grouped_o(&o, &layer.attn_output_a, &work.wo_b, o_groups, backend),
        }
    }

    /// One layer's MoE over the post-norm vector `f`: route with the
    /// hoisted router/bias, run the selected experts plus the shared
    /// expert through the stock [`LocalExpertExecutor`]. Resident layers
    /// union-split the newly selected experts from the fused tensors;
    /// streamed layers resolve them through the [`ExpertBank`] (`get_many`
    /// fetch) — both accumulate in selection order, identically.
    /// `top_k` rides the config (`expert_used_count`), never a constant.
    ///
    /// `n_exp`/`inter` ride the caller rather than the config so the DSpark
    /// draft stages (128 routed experts, own inter dim) can share this
    /// executor instead of full-splitting per slot: the main path passes
    /// the config values, behavior unchanged. `allow_remote` gates the
    /// Plan-3 expert-parallel branch — the draft runs coordinator-local by
    /// design (Plan 4), so it always passes `false`.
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
        n_exp: usize,
        inter: usize,
        allow_remote: bool,
    ) -> ModelResult<Vec<f32>> {
        // `allow_remote` only reads under `feature = "distributed"` (the
        // expert-parallel branch below); the binding keeps the signature
        // honest on all feature sets.
        #[cfg(not(feature = "distributed"))]
        let _ = allow_remote;
        let p = format!("blk.{li}");
        let (idx, weights) = v41_route(f, &lp.router, &lp.bias, top_k)?;
        // Plan-3 expert-parallel: the local range is dense per layer
        // (split once at enable time) and the remotes are connected
        // workers; the sharded executor groups this selection by owner and
        // combines in selection order — bit-identical to the local path
        // below. The sync→async bridge needs the multi-thread runtime the
        // engine checked at load. Draft stages never take this branch
        // (`allow_remote == false`): their experts are coordinator-local.
        #[cfg(feature = "distributed")]
        if allow_remote && let Some(xp) = self.expert_parallel.as_ref() {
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

// ---------------------------------------------------------------------------
// Task 5 (Plan 4): V4.1 DSpark draft + verify.
//
// Reference: `DSparkBlock` / `DSparkAttention` / `DSparkMarkovHead` /
// `DSparkConfidenceHead` / `forward_spec` / `forward_head` /
// `get_dspark_topk_idxs` / `sample` in `inference_model.py`. The draft
// stage is a dense single transformer block under the `mtp.*` checkpoint
// namespace sharing the main embedding and LM head, with its own MoE
// (128 routed top-3 on the released checkpoint), a markov bias head, and
// a confidence head. The speculative-decoding LOOP is out of scope
// in the reference ("nothing calls forward_spec"); the loop here is ours, under
// the same greedy token-identical contract as the V3 MTP path.
// ---------------------------------------------------------------------------

/// Released-checkpoint DSpark geometry (plan ground truth): block size 5,
/// noise token 128799, markov rank 256, 128 draft experts top-3. These are
/// the `DsparkParams::default()` values the ST attach uses; tests pass
/// their own tiny geometry explicitly.
pub(crate) const DSPARK_BLOCK_SIZE: usize = 5;
pub(crate) const DSPARK_NOISE_TOKEN_ID: u32 = 128799;
pub(crate) const DSPARK_MARKOV_RANK: usize = 256;
pub(crate) const DSPARK_N_ROUTED: usize = 128;
pub(crate) const DSPARK_TOP_K: usize = 3;
/// Env var naming the ST sidecar directory carrying the draft weights
/// (same pattern as [`crate::model::engram::ENGRAM_DIR_ENV`]).
pub(crate) const DSPARK_DIR_ENV: &str = "LLAMA_RS_DSPARK_DIR";

/// DSpark draft geometry + schedule knob.
#[derive(Debug, Clone)]
pub struct DsparkParams {
    /// Draft slots per block (reference `dspark_block_size`).
    pub block_size: usize,
    /// Filler id for non-input draft slots (reference
    /// `dspark_noise_token_id`).
    pub noise_token_id: u32,
    /// Markov head rank (reference `dspark_markov_rank`).
    pub markov_rank: usize,
    /// Draft routed experts (reference `dspark_n_routed_experts`).
    pub n_routed: usize,
    /// Draft experts per token (reference `dspark_n_activated_experts`).
    pub top_k: usize,
    /// Confidence schedule: only the leading run of slots with confidence
    /// `>= threshold` is verified; the tail is never proposed. `0.0`
    /// verifies everything (raw confidence is an unbounded linear
    /// projection, so the calibrated value lands in Task 6).
    pub confidence_threshold: f32,
}

impl Default for DsparkParams {
    fn default() -> Self {
        Self {
            block_size: DSPARK_BLOCK_SIZE,
            noise_token_id: DSPARK_NOISE_TOKEN_ID,
            markov_rank: DSPARK_MARKOV_RANK,
            n_routed: DSPARK_N_ROUTED,
            top_k: DSPARK_TOP_K,
            confidence_threshold: 0.0,
        }
    }
}

/// One draft-block proposal: the `block + 1` ids (`[input, d_1..d_block]`),
/// the per-slot logit rows (markov bias included), and the per-slot
/// confidence scalars.
type DsparkDraftOutput = (Vec<u32>, Vec<Vec<f32>>, Vec<f32>);

/// Attached DSpark draft state: the draft stages plus the stage-0 input
/// projection and the last-stage heads.
///
/// A draft stage is a [`DeepSeekV41Layer`] with the dense geometry (ratio
/// 0, no compressor/indexer/engram) and resident fused experts — the
/// reference `DSparkBlock` minus its attention class, which the driver
/// handles by key assembly (see `DeepSeekV41Model::dspark_slot`). Draft
/// experts stay resident by design (Task 5): the ST attach decodes them to
/// F32 once, and streaming draft experts are follow-up work.
#[derive(Debug)]
pub struct DsparkDraft {
    /// Draft geometry + schedule.
    pub params: DsparkParams,
    /// Main layers whose attention-input means feed the draft (reference
    /// `dspark_target_layer_ids`; `[37, 38, 39]` on the released
    /// checkpoint).
    pub target_layers: Vec<u32>,
    /// Stage-0 input projection, GGUF `[hidden*n_targets, hidden]`
    /// (reference `main_proj`).
    pub main_proj: Tensor,
    /// Stage-0 input norm (reference `main_norm`).
    pub main_norm: RMSNorm,
    /// The draft stages (reference `mtp[i]`; one on the released
    /// checkpoint).
    pub draft_layers: Vec<DeepSeekV41Layer>,
    /// Hoisted per-stage weights (router/bias/HC/sinks), built once in
    /// [`Self::new`] like [`V41SeqPrep::prepare`].
    pub(crate) draft_prep: Vec<V41LayerPrep>,
    /// Last-stage output norm (reference `DSparkBlock.norm`).
    pub draft_norm: RMSNorm,
    /// Markov embed table, F32 row-major `[vocab, rank]` (reference
    /// `markov_head.embed`).
    pub markov_embed: Vec<f32>,
    /// Markov bias head, F32 row-major `[vocab, rank]` (reference
    /// `markov_head.head`).
    pub markov_head: Vec<f32>,
    /// Confidence projection, `[hidden + rank]` (reference
    /// `confidence_head.proj`).
    pub confidence_proj: Vec<f32>,
}

/// Hoist one draft layer's sequence-independent weights (router + bias +
/// HC + sinks), mirroring the per-layer body of [`V41SeqPrep::prepare`]
/// with the draft expert count. Kept as a free function rather than a
/// `prepare` refactor so the main path is untouched.
fn prepare_draft_prep(
    layer: &DeepSeekV41Layer,
    hidden: usize,
    n_exp: usize,
    mult: usize,
    stage: usize,
) -> ModelResult<V41LayerPrep> {
    let p = format!("dspark.{stage}");
    let flat = mult
        .checked_mul(hidden)
        .ok_or_else(|| ModelError::ConfigError(format!("{p}: mult * hidden overflows usize")))?;
    let mix = mult
        .checked_add(2)
        .and_then(|m| m.checked_mul(mult))
        .ok_or_else(|| ModelError::ConfigError(format!("{p}: hc mix rows overflow")))?;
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
        let b = b_t.as_f32().map_err(|_| {
            ModelError::ConfigError(format!(
                "{p}.hc_{kind}_base: expected F32, got {:?}",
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
                "{p}.hc_{kind}_scale: expected F32, got {:?}",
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
    Ok(V41LayerPrep {
        router: router.as_f32()?.to_vec(),
        bias: bias.as_f32()?.to_vec(),
        hc_attn_fn,
        hc_attn_base,
        hc_attn_scale,
        hc_ffn_fn,
        hc_ffn_base,
        hc_ffn_scale,
        sinks,
    })
}

impl DsparkDraft {
    /// Build and validate an attached draft. Every shape the driver reads
    /// is checked here so the per-token path never shape-tests: target
    /// ids, noise id, top-k, projection/norm/markov/confidence geometry,
    /// per-stage dense geometry with resident fused experts at exactly
    /// `params.n_routed`.
    //
    // `too_many_arguments` allowed: one constructor bundling the whole
    // draft inventory (tensors + geometry); callers pass it once.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        params: DsparkParams,
        target_layers: Vec<u32>,
        n_main_layers: usize,
        hidden: usize,
        vocab: usize,
        mult: usize,
        main_proj: Tensor,
        main_norm: RMSNorm,
        draft_layers: Vec<DeepSeekV41Layer>,
        draft_norm: RMSNorm,
        markov_embed: Tensor,
        markov_head: Tensor,
        confidence_proj: Vec<f32>,
    ) -> ModelResult<Self> {
        if params.block_size == 0 {
            return Err(ModelError::ConfigError(
                "DSpark block_size must be nonzero".into(),
            ));
        }
        if params.markov_rank == 0 {
            return Err(ModelError::ConfigError(
                "DSpark markov_rank must be nonzero".into(),
            ));
        }
        if params.top_k == 0 || params.top_k > params.n_routed {
            return Err(ModelError::ConfigError(format!(
                "DSpark top_k must be in [1, {}], got {}",
                params.n_routed, params.top_k
            )));
        }
        if target_layers.is_empty() {
            return Err(ModelError::ConfigError(
                "DSpark needs at least one target layer (dspark_target_layer_ids)".into(),
            ));
        }
        for &t in &target_layers {
            if t as usize >= n_main_layers {
                return Err(ModelError::ConfigError(format!(
                    "DSpark target layer {t} is outside the {n_main_layers}-layer stack"
                )));
            }
        }
        if params.noise_token_id as usize >= vocab {
            return Err(ModelError::ConfigError(format!(
                "DSpark noise id {} >= vocab_size {vocab}",
                params.noise_token_id
            )));
        }
        if draft_layers.is_empty() {
            return Err(ModelError::ConfigError(
                "DSpark needs at least one draft stage".into(),
            ));
        }
        let n_targets = target_layers.len();
        if main_proj.shape() != [hidden * n_targets, hidden] {
            return Err(ModelError::TensorShapeMismatch {
                name: "dspark.main_proj".into(),
                expected: vec![hidden * n_targets, hidden],
                got: main_proj.shape().to_vec(),
            });
        }
        let markov_embed_f = crate::model::deepseek::tensor_to_f32(markov_embed.clone())?;
        if markov_embed_f.shape() != [vocab, params.markov_rank] {
            return Err(ModelError::TensorShapeMismatch {
                name: "dspark.markov_embed".into(),
                expected: vec![vocab, params.markov_rank],
                got: markov_embed_f.shape().to_vec(),
            });
        }
        let markov_head_f = crate::model::deepseek::tensor_to_f32(markov_head.clone())?;
        if markov_head_f.shape() != [vocab, params.markov_rank] {
            return Err(ModelError::TensorShapeMismatch {
                name: "dspark.markov_head".into(),
                expected: vec![vocab, params.markov_rank],
                got: markov_head_f.shape().to_vec(),
            });
        }
        if confidence_proj.len() != hidden + params.markov_rank {
            return Err(ModelError::ConfigError(format!(
                "DSpark confidence proj len {} != hidden {hidden} + rank {}",
                confidence_proj.len(),
                params.markov_rank
            )));
        }
        // Per-stage dense geometry + resident fused experts at the draft
        // count, then hoist. The expert trailing axis is the count: a
        // cracked sidecar must fail here, not mis-route.
        let mut draft_prep = Vec::with_capacity(draft_layers.len());
        for (stage, layer) in draft_layers.iter().enumerate() {
            let p = format!("dspark.{stage}");
            if layer.compress_ratio != 0 || layer.is_kv_source || layer.is_index_source {
                return Err(ModelError::ConfigError(format!(
                    "{p}: draft stages must be dense (DSparkAttention asserts compress_ratio == 0)"
                )));
            }
            if layer.is_engram {
                return Err(ModelError::ConfigError(format!(
                    "{p}: draft stages never take engram memory"
                )));
            }
            if layer.expert_bank.is_some() {
                return Err(ModelError::ConfigError(format!(
                    "{p}: streamed draft experts are follow-up work; Task 5 decodes them resident"
                )));
            }
            let (gate_t, up_t, down_t) = match (
                layer.ffn_gate_exps.as_ref(),
                layer.ffn_up_exps.as_ref(),
                layer.ffn_down_exps.as_ref(),
            ) {
                (Some(g), Some(u), Some(d)) => (g, u, d),
                _ => {
                    return Err(ModelError::ConfigError(format!(
                        "{p}: draft stage without resident fused expert tensors"
                    )));
                }
            };
            for (t, name) in [(gate_t, "gate"), (up_t, "up"), (down_t, "down")] {
                let shape = t.shape();
                if shape.len() != 3 || shape[2] != params.n_routed {
                    return Err(ModelError::ConfigError(format!(
                        "{p}.ffn_{name}_exps shape {shape:?} is not [dim, dim, {}]",
                        params.n_routed
                    )));
                }
                if shape[1] == 0 {
                    return Err(ModelError::ConfigError(format!(
                        "{p}.ffn_{name}_exps has an empty intermediate dim"
                    )));
                }
            }
            // Gate and up project hidden -> inter; down mirrors inter ->
            // hidden. The trailing axis (validated above) is the expert
            // count.
            if gate_t.shape()[0] != hidden || up_t.shape()[0] != hidden {
                return Err(ModelError::ConfigError(format!(
                    "{p}: draft gate/up leading dim {:?} / {:?} != hidden {hidden}",
                    gate_t.shape(),
                    up_t.shape()
                )));
            }
            let inter = gate_t.shape()[1];
            if up_t.shape()[1] != inter || down_t.shape() != [inter, hidden, params.n_routed] {
                return Err(ModelError::ConfigError(format!(
                    "{p}: expert inter dims disagree (gate {inter}, up {:?}, down {:?})",
                    up_t.shape(),
                    down_t.shape()
                )));
            }
            draft_prep.push(prepare_draft_prep(
                layer,
                hidden,
                params.n_routed,
                mult,
                stage,
            )?);
        }
        Ok(Self {
            params,
            target_layers,
            main_proj,
            main_norm,
            draft_layers,
            draft_prep,
            draft_norm,
            markov_embed: markov_embed_f.as_f32()?.to_vec(),
            markov_head: markov_head_f.as_f32()?.to_vec(),
            confidence_proj,
        })
    }

    /// Stage-0 input: `main_norm(main_proj(main_hidden))`, the reference
    /// `forward_embed`'s `main_x`.
    fn main_x(&self, main_hidden: &[f32], backend: &dyn Backend) -> ModelResult<Vec<f32>> {
        let hidden = self.main_proj.shape().get(1).copied().unwrap_or(0);
        if self.main_proj.shape().first().copied().unwrap_or(0) != main_hidden.len() {
            return Err(ModelError::ConfigError(format!(
                "DSpark main_proj rows {} != main_hidden len {}",
                self.main_proj.shape().first().copied().unwrap_or(0),
                main_hidden.len()
            )));
        }
        let x_t = Tensor::from_f32(main_hidden, vec![main_hidden.len()])?;
        let mut y_t = Tensor::zeros(vec![hidden], DType::F32);
        Linear::new(self.main_proj.clone(), None)
            .map_err(|e| ModelError::ConfigError(format!("dspark.main_proj linear: {e}")))?
            .forward(&x_t, &mut y_t, backend)
            .map_err(ModelError::Backend)?;
        let mut out = Tensor::zeros(vec![hidden], DType::F32);
        self.main_norm
            .forward(&y_t, &mut out, backend)
            .map_err(ModelError::Backend)?;
        Ok(out.as_f32()?.to_vec())
    }
}

/// Per-run DSpark window state: one [`DeepSeekV41LayerCache`] per draft
/// stage (only the window ring is ever read — the stages are dense).
/// Created fresh per [`DeepSeekV41Model::dspark_generate`] run and synced
/// from main position 0, which is why generation needs a fresh main cache.
#[derive(Debug)]
pub struct DsparkWindowSync {
    /// One window cache per draft stage.
    pub windows: Vec<DeepSeekV41LayerCache>,
}

impl DsparkWindowSync {
    /// Empty windows for `n_stages` dense draft stages.
    pub fn new(n_stages: usize, window: usize, head_dim: usize) -> ModelResult<Self> {
        if n_stages == 0 {
            return Err(ModelError::ConfigError(
                "DSpark sync needs at least one draft stage".into(),
            ));
        }
        let windows = (0..n_stages)
            .map(|stage| {
                Ok(DeepSeekV41LayerCache {
                    window_size: window,
                    compress_slots: 0,
                    window: Csa2WindowCache::new(window, head_dim).map_err(|e| {
                        ModelError::ConfigError(format!("dspark.{stage} window: {e}"))
                    })?,
                    compressor_state: None,
                    compressed: Vec::new(),
                    index_keys: Vec::new(),
                })
            })
            .collect::<ModelResult<Vec<_>>>()?;
        Ok(Self { windows })
    }

    /// Snapshot every window (lengths + slot rows) before a speculative
    /// draft step. The draft slots share the mains' ring, so a wrapped
    /// ring overwrites live main rows — lengths alone cannot restore them.
    pub fn snapshot(&self) -> Vec<(usize, Vec<Vec<f32>>)> {
        self.windows
            .iter()
            .map(|w| (w.window.len, w.window.slots.clone()))
            .collect()
    }

    /// Restore a [`Self::snapshot`]: roll back the speculative tail (which
    /// re-arms the sequential-write invariant) and put the saved rows back.
    pub fn restore(&mut self, snap: Vec<(usize, Vec<Vec<f32>>)>) -> ModelResult<()> {
        if snap.len() != self.windows.len() {
            return Err(ModelError::ConfigError(format!(
                "DSpark restore has {} snapshots for {} windows",
                snap.len(),
                self.windows.len()
            )));
        }
        for (stage, (w, (len, slots))) in self.windows.iter_mut().zip(snap).enumerate() {
            let tail = w.window.len.checked_sub(len).ok_or_else(|| {
                ModelError::ConfigError(format!(
                    "dspark.{stage}: window len {} is behind snapshot len {len}",
                    w.window.len
                ))
            })?;
            w.window.rollback(tail)?;
            w.window.slots = slots;
        }
        Ok(())
    }
}

/// Reference `get_dspark_topk_idxs` (without the batch expansion, which is
/// a GPU batching detail): `[arange(min(win, start+1)),
/// win+arange(block)]`. The reference asserts `start_pos > 0` — drafting
/// with no main history has no window to attend — so this errors there.
///
/// Boundary: the driver assembles this key set (every valid window row
/// plus every block slot) only while the draft history fits the window —
/// true below ~123 positions on real geometry. Past the sliding-window
/// total the reference attends every slot against the full window while
/// the driver reuses [`DeepSeekV41Model::attn_step`] on one shared ring,
/// so the key sets diverge. Only draft PROPOSALS ever change, never the
/// verified stream (verification-gated, token-identical by construction).
pub(crate) fn dspark_topk_idxs(
    window_size: usize,
    block_size: usize,
    start_pos: usize,
) -> ModelResult<Vec<u32>> {
    if start_pos == 0 {
        return Err(ModelError::ConfigError(
            "DSpark topk idxs need start_pos > 0 (no main history to draft from)".into(),
        ));
    }
    if window_size == 0 || block_size == 0 {
        return Err(ModelError::ConfigError(format!(
            "DSpark topk idxs need nonzero window and block, got {window_size} and {block_size}"
        )));
    }
    let valid = window_size.min(start_pos + 1);
    let end = window_size
        .checked_add(block_size)
        .ok_or_else(|| ModelError::ConfigError("DSpark topk idx end overflows usize".into()))?;
    let mut out = Vec::with_capacity(valid + block_size);
    for i in 0..valid {
        out.push(u32::try_from(i).map_err(|_| {
            ModelError::ConfigError(format!("DSpark topk window idx {i} overflows u32"))
        })?);
    }
    for i in window_size..end {
        out.push(u32::try_from(i).map_err(|_| {
            ModelError::ConfigError(format!("DSpark topk block idx {i} overflows u32"))
        })?);
    }
    Ok(out)
}

/// Reference `DSparkMarkovHead.forward` for one token: the embed row plus
/// the `embed @ head^T` bias over the vocab. Tables are F32 row-major
/// `[vocab, rank]`; out-of-range ids refuse loudly (a noise id past the
/// vocab would otherwise wrap into another token's row).
pub(crate) fn dspark_markov_step(
    embed_table: &[f32],
    head_table: &[f32],
    token: u32,
    vocab: usize,
    rank: usize,
) -> ModelResult<(Vec<f32>, Vec<f32>)> {
    if vocab == 0 || rank == 0 {
        return Err(ModelError::ConfigError(format!(
            "DSpark markov step needs nonzero vocab and rank, got {vocab} and {rank}"
        )));
    }
    if embed_table.len() != vocab * rank || head_table.len() != vocab * rank {
        return Err(ModelError::ConfigError(format!(
            "DSpark markov tables len {} / {} != {vocab} x {rank}",
            embed_table.len(),
            head_table.len()
        )));
    }
    let t = token as usize;
    if t >= vocab {
        return Err(ModelError::ConfigError(format!(
            "DSpark markov token id {token} >= vocab_size {vocab}"
        )));
    }
    let emb = embed_table[t * rank..(t + 1) * rank].to_vec();
    let mut bias = Vec::with_capacity(vocab);
    for v in 0..vocab {
        let row = &head_table[v * rank..(v + 1) * rank];
        bias.push(row.iter().zip(emb.iter()).map(|(a, b)| a * b).sum());
    }
    Ok((bias, emb))
}

/// Reference `DSparkConfidenceHead.forward` for one slot: the scalar
/// projection of `[hidden || markov_embed]`. No sigmoid — the raw score
/// schedules verification against `confidence_threshold`.
pub(crate) fn dspark_confidence(
    hidden: &[f32],
    markov_embed: &[f32],
    proj: &[f32],
) -> ModelResult<f32> {
    if proj.is_empty() || hidden.len() + markov_embed.len() != proj.len() {
        return Err(ModelError::ConfigError(format!(
            "DSpark confidence needs hidden {} + markov {} == proj {}, got lengths that disagree",
            hidden.len(),
            markov_embed.len(),
            proj.len()
        )));
    }
    Ok(hidden
        .iter()
        .chain(markov_embed.iter())
        .zip(proj.iter())
        .map(|(a, b)| a * b)
        .sum())
}

impl DeepSeekV41Model {
    /// Reference `DSparkBlock.forward_embed`: project the stashed
    /// `main_hidden` to `main_x`, seed `block_size` draft slots with
    /// `[input_id, noise * (block-1)]`, and embed every slot across the
    /// `hc_mult` stream copies. Returns the ids, the per-slot streams, and
    /// `main_x` (the caller files it into the draft windows at the current
    /// position — or, on the synced path, it is already there).
    pub(crate) fn dspark_forward_embed(
        &self,
        prep: &V41SeqPrep,
        main_hidden: &[f32],
        input_id: u32,
        backend: &dyn Backend,
    ) -> ModelResult<DsparkDraftOutput> {
        let draft = self.dspark_attached.as_ref().ok_or_else(|| {
            ModelError::ConfigError(
                "DSpark forward_embed needs attached draft weights (ST sidecar)".into(),
            )
        })?;
        let hidden = self.config.hidden_size;
        let mult = self.hc_mult;
        let block = draft.params.block_size;
        if input_id as usize >= self.config.vocab_size {
            return Err(ModelError::ConfigError(format!(
                "DSpark input id {input_id} >= vocab_size {}",
                self.config.vocab_size
            )));
        }
        let main_x = draft.main_x(main_hidden, backend)?;
        let mut ids = vec![draft.params.noise_token_id; block];
        ids[0] = input_id;
        let mut slots = Vec::with_capacity(block);
        for &id in &ids {
            // The noise id was validated against the vocab at attach, so a
            // failure here names a corrupt draft, never a silent wrap.
            let emb = Self::embed_token_prep(prep, id, hidden)?;
            slots.push(emb.repeat(mult));
        }
        Ok((ids, slots, main_x))
    }

    /// Run one draft slot's streams through every draft stage at `position`
    /// (mirror of [`Self::run_token`'s] layer body for the draft stack:
    /// chained `pre_mix`, attention then MoE, no engram — draft stages
    /// never take it).
    ///
    /// `dcaches` is stage-indexed (one entry per draft stage), so the
    /// `li` argument to the shared steps is the STAGE index; error prefixes
    /// name draft stages, not main layers. `dummy_shared` is never touched
    /// (dense stages own no compressor/indexer) but the shared step
    /// signature carries it. The rope table rides the per-stage work entry
    /// (built by `prepare_works_for`), so no table is threaded here.
    //
    // `too_many_arguments` allowed: single call-site slot step threading
    // the draft stage's weights, work entry, and cache; folding would just
    // move the same params down.
    #[allow(clippy::too_many_arguments)]
    fn dspark_slot(
        &self,
        streams: Vec<f32>,
        pre_mix: &mut Vec<f32>,
        position: usize,
        dworks: &mut [V41LayerWork],
        dcaches: &mut [DeepSeekV41LayerCache],
        dummy_shared: &mut SharedAttentionRuntime,
        backend: &dyn Backend,
        rope_dim: usize,
    ) -> ModelResult<Vec<f32>> {
        let draft = self.dspark_attached.as_ref().ok_or_else(|| {
            ModelError::ConfigError("DSpark slot ran without attached draft weights".into())
        })?;
        let hidden = self.config.hidden_size;
        let mult = self.hc_mult;
        let mut streams = streams;
        for (stage, layer) in draft.draft_layers.iter().enumerate() {
            let lp = &draft.draft_prep[stage];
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
                stage,
                layer,
                a_norm.as_f32()?,
                position,
                &mut dworks[stage],
                dcaches,
                dummy_shared,
                backend,
                rope_dim,
                &lp.sinks,
                None,
            )?;
            streams = v41_hc_post(
                &streams,
                &attn_out,
                &attn_coeffs.post,
                &attn_coeffs.comb,
                mult,
                hidden,
            )?;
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
            let inter = layer
                .ffn_gate_exps
                .as_ref()
                .and_then(|g| g.shape().get(1).copied())
                .ok_or_else(|| {
                    ModelError::ConfigError(format!(
                        "dspark.{stage}: draft stage without resident fused gate experts"
                    ))
                })?;
            let moe_out = self.moe_step(
                stage,
                layer,
                lp,
                f_norm.as_f32()?,
                draft.params.top_k,
                backend,
                &mut dworks[stage],
                draft.params.n_routed,
                inter,
                false,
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

    /// Reference `DSparkBlock.forward_head`: collapse every slot with its
    /// outgoing mix, run the shared LM head, then chain markov bias +
    /// greedy sample per slot (`output_ids[:, 0]` is the input id, exactly
    /// like the reference). Returns the `block+1` ids, the per-slot logit
    /// rows (bias included), and the per-slot confidences from the
    /// pre-norm collapsed hidden plus the slot's markov embed.
    fn dspark_forward_head(
        &self,
        slot_streams: &[Vec<f32>],
        slot_pre: &[Vec<f32>],
        ids: &[u32],
        backend: &dyn Backend,
    ) -> ModelResult<DsparkDraftOutput> {
        let draft = self.dspark_attached.as_ref().ok_or_else(|| {
            ModelError::ConfigError("DSpark forward_head ran without attached draft".into())
        })?;
        let hidden = self.config.hidden_size;
        let mult = self.hc_mult;
        let vocab = self.config.vocab_size;
        let rank = draft.params.markov_rank;
        let block = draft.params.block_size;
        if slot_streams.len() != block || slot_pre.len() != block || ids.len() != block {
            return Err(ModelError::ConfigError(format!(
                "DSpark head needs {block} slots, ids and mixes, got {} / {} / {}",
                slot_streams.len(),
                slot_pre.len(),
                ids.len()
            )));
        }
        let mut output_ids = Vec::with_capacity(block + 1);
        output_ids.push(ids[0]);
        let mut all_logits = Vec::with_capacity(block);
        let mut markov_embs = Vec::with_capacity(block);
        let mut collapsed_all = Vec::with_capacity(block);
        for i in 0..block {
            let collapsed = v41_hc_pre(&slot_streams[i], &slot_pre[i], mult, hidden)?;
            let head_t = Tensor::from_f32(&collapsed, vec![hidden])?;
            let mut normed = Tensor::zeros(vec![hidden], DType::F32);
            draft
                .draft_norm
                .forward(&head_t, &mut normed, backend)
                .map_err(ModelError::Backend)?;
            let logits_t = crate::model::deepseek::logits_from_hidden(
                &self.output_weight,
                vocab,
                &normed,
                backend,
            )?;
            // Markov bias adds in place (reference `logits[:, i].add_`),
            // then the slot is sampled greedily (temperature 0 — the only
            // setting where the token-identical contract is checkable, same
            // reason the engine gates MTP on greedy).
            let mut row = logits_t.as_f32()?.to_vec();
            let (bias, emb) = dspark_markov_step(
                &draft.markov_embed,
                &draft.markov_head,
                output_ids[i],
                vocab,
                rank,
            )?;
            for (l, x) in row.iter_mut().zip(bias.iter()) {
                *l += *x;
            }
            let row_t = Tensor::from_f32(&row, vec![vocab])?;
            output_ids.push(argmax_logit(&row_t, 0)?);
            all_logits.push(row);
            markov_embs.push(emb);
            collapsed_all.push(collapsed);
        }
        let mut confidences = Vec::with_capacity(block);
        for i in 0..block {
            confidences.push(dspark_confidence(
                &collapsed_all[i],
                &markov_embs[i],
                &draft.confidence_proj,
            )?);
        }
        Ok((output_ids, all_logits, confidences))
    }

    /// Reference `forward_spec` for one decode step: embed the stashed
    /// `main_hidden` with the input id, run every slot through the draft
    /// stages at positions `P..P+block` (`P` = current main length), then
    /// the markov-chained head. The slot KV writes land in the draft
    /// windows' tail — the caller snapshots them first and restores the
    /// snapshot before committing, so speculation never leaks into the
    /// committed prefix.
    ///
    /// Returns the `block+1` ids (`[input, d_1..d_block]`), the per-slot
    /// logit rows, and the per-slot confidences. Prefill never calls this:
    /// with no main history there is nothing to draft from (the reference
    /// returns `None` at `start_pos == 0`; here the driver only drafts at
    /// `seq_len >= 1`, and errors loudly otherwise).
    fn dspark_draft_block(
        &self,
        input_id: u32,
        cache: &mut DeepSeekV41Cache,
        backend: &dyn Backend,
        sync: &mut DsparkWindowSync,
    ) -> ModelResult<DsparkDraftOutput> {
        let draft = self.dspark_attached.as_ref().ok_or_else(|| {
            ModelError::ConfigError("DSpark draft ran without attached draft weights".into())
        })?;
        let block = draft.params.block_size;
        let n_stages = draft.draft_layers.len();
        let position = cache.seq_len;
        if position == 0 {
            return Err(ModelError::ConfigError(
                "DSpark draft needs main history (seq_len >= 1); prefill seeds windows only".into(),
            ));
        }
        // Reference `get_dspark_topk_idxs` gate: drafting with no main
        // history has no window to attend. The assembled key set is every
        // valid window row plus every block slot (see `dspark_topk_idxs`),
        // provided here by the ring-ordered window plus the in-position
        // slot writes below.
        let _ = dspark_topk_idxs(self.config.sliding_window, block, position)?;
        if sync.windows.len() != n_stages {
            return Err(ModelError::ConfigError(format!(
                "DSpark sync has {} windows for {n_stages} draft stages",
                sync.windows.len()
            )));
        }
        // Sequential invariant: every window holds exactly the committed
        // main prefix, so the slot writes below land at `position..`.
        for (stage, w) in sync.windows.iter().enumerate() {
            if w.window.len != position {
                return Err(ModelError::ConfigError(format!(
                    "dspark.{stage} window len {} != main position {position} (windows drifted)",
                    w.window.len
                )));
            }
        }
        let main_hidden = cache.dspark_main_hidden.clone().ok_or_else(|| {
            ModelError::ConfigError(
                "DSpark draft needs the stashed target means (run a forward with the draft attached first)".into(),
            )
        })?;
        let prep = cache.prepared.as_ref().ok_or_else(|| {
            ModelError::ConfigError("V41 draft ran without prepared weights".into())
        })?;
        let (rope_dim, dense_rope, _) = v41_rope_tables(&self.config, self.head_dim)?;
        let (ids, slots, _main_x) =
            self.dspark_forward_embed(prep, &main_hidden, input_id, backend)?;
        let mut dworks = self.prepare_works_for(&draft.draft_layers, &dense_rope, &dense_rope)?;
        let mut dummy_shared = SharedAttentionRuntime::default();
        let mult = self.hc_mult;
        let mut finals = Vec::with_capacity(block);
        let mut pres = Vec::with_capacity(block);
        for (s, slot) in slots.iter().enumerate() {
            // Every slot restarts from the identity mix (reference
            // `make_identity_pre_mix` per `forward_spec` call).
            let mut pre = vec![0.0f32; mult];
            pre[0] = 1.0;
            let out = self.dspark_slot(
                slot.clone(),
                &mut pre,
                position + s,
                &mut dworks,
                &mut sync.windows,
                &mut dummy_shared,
                backend,
                rope_dim,
            )?;
            pres.push(pre);
            finals.push(out);
        }
        self.dspark_forward_head(&finals, &pres, &ids, backend)
    }
}

impl DeepSeekV41Model {
    /// Feed tokens through the full stack (logits for the last token) while
    /// syncing every committed token's `main_x` into the draft windows.
    /// The DSpark driver's commit/prefill/fall-back entry point: plain
    /// forwards ([`Self::forward_with_cache`]) never sync, so draft
    /// windows only ever observe committed tokens in order.
    pub fn forward_with_dspark_sync(
        &self,
        tokens: &[u32],
        cache: &mut DeepSeekV41Cache,
        backend: &dyn Backend,
        sync: &mut DsparkWindowSync,
    ) -> ModelResult<Tensor> {
        let hidden_normed = self.final_hidden_inner(tokens, cache, backend, Some(sync), None)?;
        crate::model::deepseek::logits_from_hidden(
            &self.output_weight,
            self.config.vocab_size,
            &hidden_normed,
            backend,
        )
    }

    /// Per-row logits for `tokens`, without any draft sync. The verify
    /// pass runs on a CLONED cache (speculation must not advance the real
    /// one), so syncing there would file speculative positions into the
    /// clone's future — and the clone is discarded anyway.
    ///
    /// PERF: one `prepare_works` per token (the per-forward hoist is not
    /// shared across the rows). Correctness first; the verify batch is
    /// `block + 1` rows on tiny fixtures.
    fn forward_rows_unsynced(
        &self,
        tokens: &[u32],
        cache: &mut DeepSeekV41Cache,
        backend: &dyn Backend,
    ) -> ModelResult<Vec<Tensor>> {
        let mut rows = Vec::with_capacity(tokens.len());
        for &t in tokens {
            let hidden =
                self.final_hidden_inner(std::slice::from_ref(&t), cache, backend, None, None)?;
            rows.push(crate::model::deepseek::logits_from_hidden(
                &self.output_weight,
                self.config.vocab_size,
                &hidden,
                backend,
            )?);
        }
        Ok(rows)
    }

    /// DSpark speculative generation: draft a block, verify it against the
    /// main stack on a cloned cache, commit the accepted prefix plus one
    /// main-model bonus token through the real cache.
    ///
    /// Exactness property (same as [`crate::model::speculative::mtp_generate`],
    /// separate code because a markov-chained block does not fit the
    /// draft-1/verify-2 trait): emits the identical greedy sequence plain
    /// decode would emit. A draft token is emitted only after the MAIN
    /// model's own sample at that position turns out to equal it, and the
    /// bonus token is always the main model's own sample — so draft
    /// quality moves [`DsparkStats::accepted`] and nothing else.
    /// Greedy-only, for the same sampler-RNG-order reason documented on
    /// the engine's MTP path (the driver never checks the temperature;
    /// the engine gates it).
    ///
    /// Draft-attention fidelity note: the draft slots share one window
    /// ring with the synced mains, so past `sliding_window` total entries
    /// the oldest mains age out in favor of earlier slots, while the
    /// reference keeps all `win` mains plus every slot (`sparse_attn` over
    /// the `get_dspark_topk_idxs` set). Only draft PROPOSALS change, never
    /// the verified stream — but if Task 6 acceptance misses its target,
    /// separate slot buffers are candidate fix #1.
    ///
    /// PERF notes (correctness first, all follow-ups): verification runs
    /// on a full cache clone (the compressor/indexer/hash states have no
    /// un-step, so the real cache only ever sees committed tokens), and
    /// the commit recomputes the accepted prefix the clone already ran.
    /// The clone copies the hoisted `V41SeqPrep` weights per step —
    /// sharing them behind `Arc` is the first optimization if Task 6
    /// shows the clone dominating step time.
    pub fn dspark_generate(
        &self,
        prompt: &[u32],
        cache: &mut DeepSeekV41Cache,
        backend: &dyn Backend,
        max_tokens: usize,
        eos_token: u32,
        sampler: &mut Sampler,
    ) -> ModelResult<(Vec<u32>, DsparkStats)> {
        let draft = self.dspark_attached.as_ref().ok_or_else(|| {
            ModelError::ConfigError(
                "DSpark generate needs attached draft weights (ST sidecar); \
                 refusing to silently decode plain"
                    .into(),
            )
        })?;
        if prompt.is_empty() {
            return Err(ModelError::ConfigError("empty prompt".into()));
        }
        if cache.seq_len != 0 {
            return Err(ModelError::ConfigError(format!(
                "DSpark generate needs a fresh cache (seq_len 0): draft windows \
                 track main positions from 0 and cannot align to a reused cache \
                 (got seq_len {})",
                cache.seq_len
            )));
        }
        let block = draft.params.block_size;
        let threshold = draft.params.confidence_threshold;
        if self.config.sliding_window == 0 {
            return Err(ModelError::ConfigError(
                "DSpark generate needs a nonzero sliding_window for the draft windows".into(),
            ));
        }
        // Context for the sampler's repetition penalty — mirrors the plain
        // decode path exactly or outputs diverge. Tracks every committed
        // token, prompt included; a rejected draft is never pushed.
        let mut all_tokens = prompt.to_vec();
        let mut sync = DsparkWindowSync::new(
            draft.draft_layers.len(),
            self.config.sliding_window,
            self.head_dim,
        )?;
        let last_logits = self.forward_with_dspark_sync(prompt, cache, backend, &mut sync)?;
        let mut next = sampler.sample(&last_logits, &all_tokens);
        let mut generated = Vec::new();
        let mut stats = DsparkStats::default();

        while generated.len() < max_tokens {
            if next == eos_token {
                generated.push(next);
                break;
            }
            let remaining = cache.max_seq_len.saturating_sub(cache.seq_len);
            if remaining == 0 {
                // Context exhausted: stop cleanly rather than erroring
                // mid-generation (mirrors `mtp_generate`). `next` was already
                // sampled and needs no forward to emit, as plain decoding
                // would emit it.
                generated.push(next);
                break;
            }
            if generated.len() + 1 >= max_tokens {
                // Only `next` itself fits the budget: emit it without
                // drafting, verifying or another forward.
                generated.push(next);
                break;
            }
            if remaining < block + 2 {
                // No room for a full draft block: verify needs `block + 1`
                // positions and a fully accepted block commits one more
                // (the bonus token), so `block + 2` is the worst case.
                // Plain single-token steps instead, still synced so the
                // windows stay aligned for later steps.
                let l = self.forward_with_dspark_sync(&[next], cache, backend, &mut sync)?;
                generated.push(next);
                all_tokens.push(next);
                next = sampler.sample(&l, &all_tokens);
                continue;
            }

            // Draft `block` tokens from (stashed main_hidden, next). The
            // slot writes land in the windows' tail; the snapshot restores
            // them before the commit below.
            let draft_start = std::time::Instant::now();
            let snap = sync.snapshot();
            let draft_out = self.dspark_draft_block(next, cache, backend, &mut sync);
            stats.draft_time += draft_start.elapsed();
            let (block_ids, _rows, confidences) = draft_out?;
            // Confidence schedule: verify the leading run at or above the
            // threshold. Unverified tail tokens were still proposed, but
            // they are never checked and never emitted, so they count as
            // neither drafted nor accepted.
            let mut n_verify = 0;
            while n_verify < block && confidences[n_verify] >= threshold {
                n_verify += 1;
            }
            let verify_ids = &block_ids[..1 + n_verify];

            // One main pass over [next, d_1..] on a CLONE: the real cache
            // only ever advances over committed tokens (the compressor /
            // indexer / hash states have no un-step).
            let verify_start = std::time::Instant::now();
            let mut vcache = cache.clone();
            let rows = self.forward_rows_unsynced(verify_ids, &mut vcache, backend)?;
            stats.verify_time += verify_start.elapsed();
            if rows.len() != verify_ids.len() {
                return Err(ModelError::ConfigError(format!(
                    "DSpark verify returned {} rows for {} tokens",
                    rows.len(),
                    verify_ids.len()
                )));
            }
            stats.drafted += n_verify;
            // The speculation is over: restore the windows before the
            // commit-sync writes the committed mains at the same positions.
            sync.restore(snap)?;

            // THE acceptance rule (same shape as `mtp_generate`'s): the
            // draft token at each position is emitted only if the main
            // model's own sample there agrees. `generated` takes `next`
            // first, exactly like the MTP loop.
            generated.push(next);
            all_tokens.push(next);
            let mut accepted = 0;
            let mut mismatch = None;
            while accepted < n_verify {
                let verified = sampler.sample(&rows[accepted], &all_tokens);
                if verified != block_ids[accepted + 1] {
                    mismatch = Some(verified);
                    break;
                }
                stats.accepted += 1;
                all_tokens.push(verified);
                accepted += 1;
            }
            // Bonus: the main sample at the first unverified position. On a
            // mismatch that sample was already drawn; drawing it again would
            // count it twice (penalties) or draw the RNG twice, so a committed
            // position is sampled exactly once, as in plain decoding.
            let bonus = match mismatch {
                Some(verified) => verified,
                None => sampler.sample(&rows[accepted], &all_tokens),
            };
            all_tokens.push(bonus);
            for i in 0..accepted {
                if generated.len() >= max_tokens {
                    break;
                }
                generated.push(block_ids[1 + i]);
            }
            if generated.len() < max_tokens {
                generated.push(bonus);
            }
            if bonus == eos_token {
                break;
            }
            if generated.len() >= max_tokens {
                // Max tokens reached: the cache state no longer matters, so
                // skip the commit forward and the next sample.
                break;
            }
            // Commit the emitted mainstream `[next, d_1..d_k, bonus]`
            // through the real cache: advances positions, syncs the
            // windows, and stashes `main_hidden(bonus)` for the next draft.
            // A recompute of rows the clone already ran — correctness
            // first (see the PERF note above).
            let mut commit_ids = Vec::with_capacity(2 + accepted);
            commit_ids.push(next);
            commit_ids.extend_from_slice(&block_ids[1..1 + accepted]);
            commit_ids.push(bonus);
            let commit_logits =
                self.forward_with_dspark_sync(&commit_ids, cache, backend, &mut sync)?;
            next = sampler.sample(&commit_logits, &all_tokens);
        }

        Ok((generated, stats))
    }
}

/// DSpark/MTP checkpoint namespace probes. The reference stores every
/// DSpark draft stage under `mtp.*`; the GGUF never carries them (Plan 4
/// attaches the draft from the ST sidecar instead), so any hit refuses the
/// load loudly. Probes are exact inventory stems from the 64-stem ST
/// weight-map inventory — extend this list if the inventory grows, never
/// silently accept a draft-carrying file.
const MTP_PROBE_TENSORS: &[&str] = &[
    "mtp.0.attn_norm.weight",
    "mtp.0.ffn_norm.weight",
    "mtp.2.markov_head.embed",
    "mtp.2.confidence_head.proj",
];

/// Refuse draft-carrying checkpoints: the draft lives in the ST sidecar
/// (Plan 4), and a GGUF draft stage silently ignored would generate with
/// the wrong acceptance behavior while claiming to draft.
fn reject_dspark_tensors(source: &dyn crate::model::ModelSource) -> ModelResult<()> {
    for name in MTP_PROBE_TENSORS {
        if source.try_load_tensor(name)?.is_some() {
            return Err(ModelError::ConfigError(format!(
                "checkpoint carries DSpark draft tensor {name}; \
                 the draft lives in the ST sidecar, never the GGUF"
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
    let mut t = try_load_v41_weight(source, prefix, name)?
        .ok_or_else(|| ModelError::MissingTensor(format!("{prefix}.{name}")))?;
    // Name the tensor canonically so the CUDA backend's name-keyed weight
    // store (see `upload_deepseek_v41_weights`) and the runtime
    // `Linear::forward` -> `vec_mat_q` lookup agree: an unnamed weight can
    // never be found resident and always falls back to CPU. The `.weight`
    // suffix matches the GGUF convention the store expects.
    if t.name().is_none() {
        t.set_name(format!("{prefix}.{name}.weight"));
    }
    Ok(t)
}

/// Try every storage spelling for one canonical V4.1 tensor, returning
/// `Ok(None)` when none is present. Shared by [`load_v41_weight`] (which
/// turns the miss into a `MissingTensor`) and genuinely optional tensors
/// such as `exp_probs_b_vl`.
fn try_load_v41_weight(
    source: &dyn crate::model::ModelSource,
    prefix: &str,
    name: &str,
) -> ModelResult<Option<Tensor>> {
    for cand in v41_tensor_name_variants(name) {
        if let Some(t) = source.try_load_tensor(&format!("{prefix}.{cand}"))? {
            return Ok(Some(t));
        }
    }
    Ok(None)
}

/// Storage-name variants for one canonical V4.1 tensor. The bare name and
/// the `.weight` suffix are handled by the source's name
/// resolution; this lists the genuine renames the official `deepseek41`
/// GGUFs use:
/// - the router bias is `exp_probs_b.bias` (not `.weight`),
/// - the indexer's key projection/norm are `indexer_compressor_{kv,norm}`.
///
/// Remove once every supported pack writes canonical `deepseek4` names
/// (no `exp_probs_b.bias` / `indexer_compressor_*` renames).
fn v41_tensor_name_variants(name: &str) -> Vec<String> {
    let mut variants = vec![name.to_string()];
    match name {
        "exp_probs_b" | "exp_probs_b_vl" => variants.push(format!("{name}.bias")),
        "indexer.attn_k" => variants.push("indexer_compressor_kv".to_string()),
        "indexer.k_norm" => variants.push("indexer_compressor_norm".to_string()),
        _ => {}
    }
    variants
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
            dspark_attached: None,
            #[cfg(feature = "distributed")]
            expert_parallel: None,
        };
        // Task 4: the ST sidecar is not part of the GGUF, so tables
        // attach after the build when `LLAMA_RS_ENGRAM_DIR` names one.
        // Absent/unusable sidecar keeps the stubbed warnings above.
        maybe_attach_engram_sidecar(&mut model);
        // Task 5: same sidecar pattern for the DSpark draft weights (the
        // GGUF never carries `mtp.*` tensors — the loader still refuses
        // them; the sidecar is the only draft source).
        maybe_attach_dspark_sidecar(&mut model);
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
    let exp_probs_b = load_v41_weight(source, &p, "exp_probs_b")?;
    expect_shape(&exp_probs_b, &format!("{p}.exp_probs_b"), &[n_exp])?;
    let exp_probs_b_vl = try_load_v41_weight(source, &p, "exp_probs_b_vl")?;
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
pub(crate) mod v41_test_fixture {
    //! Crate-visible tiny V4.1 GGUF fixture (CAI-65). Relocated out of the
    //! private `tests` module so the fused-path tests in
    //! `backend::cuda::v41_moe` / `v41_gpu` can build the same real model
    //! the CPU tests use, without duplicating the writer. Test-only.
    use crate::gguf::{GgmlType, GgufBuilder, MetadataArray, MetadataValue, TensorToWrite};
    use crate::model::Architecture;
    use crate::model::loader::ModelLoader;

    use super::{DeepSeekV41Model, build_deepseek_v41_model};

    pub(crate) const H: usize = 8;
    pub(crate) const E: usize = 8;
    pub(crate) const NH: usize = 2;
    pub(crate) const HD: usize = 4;
    pub(crate) const QL: usize = 4;
    pub(crate) const NE: usize = 4;
    pub(crate) const V: usize = 32;
    pub(crate) const MULT: usize = 2;
    pub(crate) const GROUPS: usize = 1;
    pub(crate) const OLORA: usize = 2;
    pub(crate) const IH: usize = 2;
    pub(crate) const ID: usize = 2;
    pub(crate) const WINDOW: usize = 4;
    pub(crate) const CTX: usize = 64;

    pub(crate) fn varied(n: usize) -> Vec<f32> {
        (0..n)
            .map(|i| ((i.wrapping_mul(2654435761) % 2000) as f32) / 1000.0 - 1.0)
            .collect()
    }

    pub(crate) fn f32_bytes(v: &[f32]) -> Vec<u8> {
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    pub(crate) fn bf16_bytes(v: &[f32]) -> Vec<u8> {
        v.iter()
            .flat_map(|x| half::bf16::from_f32(*x).to_bits().to_le_bytes())
            .collect()
    }

    pub(crate) fn u32s(vals: &[u32]) -> MetadataValue {
        MetadataValue::Array(MetadataArray {
            values: vals.iter().map(|&v| MetadataValue::Uint32(v)).collect(),
        })
    }

    /// Minimal 2-layer V41 GGUF: ratios `[0, 2]`, kv/index source `[1]`,
    /// engram `[1]`, empty DSpark list (Plan 2 runs without draft). All F32.
    /// `candidate` is the candidate-source layer id: forward tests pass the
    /// index-source layer (`1`) so `uses_candidates` never reads an
    /// unpublished mask (layer 0 owns no indexer and can publish nothing).
    pub(crate) fn write_v41_fixture(path: &std::path::Path, with_mtp: bool, candidate: u32) {
        write_v41_fixture_with_dtype(path, with_mtp, candidate, false, false);
    }

    /// Fixture variant with BF16-encoded weights, mirroring the staged
    /// dense checkpoint (projections + norm scales in BF16). The HC
    /// base/scale vectors stay F32 unless `quant_base` is set: `prepare`
    /// reads them via raw `.as_f32()`, and the real file carries them as
    /// F32 (its load succeeds; only the forward failed).
    pub(crate) fn write_v41_fixture_with_dtype(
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
            // Real inventory stem (`mtp.0.attn_norm.weight`), not the bare
            // pre-grounding guess: the probe matches exact checkpoint keys.
            owned.push((
                "mtp.0.attn_norm.weight".to_string(),
                vec![H as u64],
                varied(H),
            ));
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

    pub(crate) fn load_fixture(with_mtp: bool) -> (tempfile::TempDir, ModelLoader) {
        load_fixture_with_candidate(with_mtp, 0)
    }

    pub(crate) fn load_fixture_with_candidate(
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

    #[allow(dead_code)]
    pub(crate) fn load_bf16_fixture() -> (tempfile::TempDir, ModelLoader) {
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("v41tiny_bf16.gguf");
        write_v41_fixture_with_dtype(&path, false, 1, true, false);
        let loader = ModelLoader::load(&path).unwrap();
        assert_eq!(loader.architecture(), Architecture::DeepSeekV41);
        (dir, loader)
    }

    /// Build the tiny 2-layer V4.1 model directly (candidate-source layer
    /// id `candidate`). The reachable vehicle the fused-path tests drive.
    ///
    /// Consumed only by the CUDA fused-engine tests (all in the cuda-gated
    /// `v41_gpu` module), so a host build sees it as dead — the lint is
    /// silenced there rather than under `--features cuda`, where it is live.
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub(crate) fn tiny_v41_model(candidate: u32) -> DeepSeekV41Model {
        let (_dir, loader) = load_fixture_with_candidate(false, candidate);
        build_deepseek_v41_model(&loader).unwrap()
    }

    /// Minimal well-formed engram ST sidecar for layer 1 of the fixture.
    ///
    /// Relocated here from the private `tests` module for the same reason
    /// `tiny_v41_model` was: the fused-path tests need to build a model with
    /// engram tables ATTACHED (not stubbed) to prove the fused engine runs
    /// the engram block, and duplicating the writer would let the two copies
    /// drift.
    ///
    /// Weights are zeroed with unit gate projections, so the attached block
    /// is well-formed but contributes nothing yet — this pins
    /// attach/validation and the fused path's use of it, not gate math.
    pub(crate) fn write_tiny_engram_sidecar(dir: &std::path::Path) {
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
}

#[cfg(test)]
mod tests {
    use super::v41_test_fixture::write_tiny_engram_sidecar;
    use crate::backend::cpu::CpuBackend;
    use crate::model::loader::ModelLoader;
    use crate::model::{Architecture, Model};

    use super::v41_test_fixture::*;
    use super::*;

    /// CAI-65 Slice 2 harness: the tiny V4.1 fixture must build a real
    /// `DeepSeekV41Model`, and the dispatched fused engine builds and runs a
    /// real forward on it whose logits match the CPU forward (the fused path
    /// drives the same V4.1 pipeline on the CUDA backend). Runs on any CUDA
    /// host (the tiny fixture fits trivially — unlike the 376 GB model, which
    /// cannot be resident on a single GB10/H200 node); skips cleanly when no
    /// CUDA device is present.
    #[cfg(feature = "cuda")]
    #[test]
    fn fused_v41_engine_matches_cpu_forward_on_tiny_fixture() {
        use crate::backend::GpuInference;

        let model = build_deepseek_v41_model(&load_fixture_with_candidate(false, 1).1).unwrap();
        assert_eq!(model.layers.len(), 2, "tiny fixture is 2 layers");

        let tokens = [1u32, 2, 3];

        // CPU reference logits for the last token.
        let cpu_backend = CpuBackend::new();
        let mut cpu_cache = model.create_cache().unwrap();
        let cpu_logits = model
            .forward_with_cache(&tokens, &mut cpu_cache, &cpu_backend)
            .unwrap();
        let cpu_logits = cpu_logits.as_f32().unwrap().to_vec();

        // Fused engine (owns its own model copy). Skip if no CUDA device.
        let fixture_model =
            build_deepseek_v41_model(&load_fixture_with_candidate(false, 1).1).unwrap();
        let mut engine =
            match crate::backend::cuda::v41_gpu::V41FusedEngine::from_model(fixture_model, CTX) {
                Ok(e) => e,
                Err(e) => {
                    eprintln!("skipping fused-engine parity (no CUDA device): {e}");
                    return;
                }
            };
        let last = tokens.len() - 1;
        for &t in &tokens[..last] {
            engine.prefill_token(t).unwrap();
        }
        let fused_logits = engine.forward(tokens[last]).unwrap();

        assert_eq!(fused_logits.len(), cpu_logits.len());
        // Fused engine uses its own CUDA backend; agree within tolerance,
        // not exact bits (GPU fma / reduction order differs from CPU).
        let max_abs_diff = fused_logits
            .iter()
            .zip(cpu_logits.iter())
            .map(|(f, c)| (f - c).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_abs_diff < 1e-3,
            "fused vs CPU logits must agree within 1e-3, max diff {max_abs_diff}"
        );
        let argmax = |v: &[f32]| crate::sampling::argmax(v).unwrap();
        assert_eq!(
            argmax(&fused_logits),
            argmax(&cpu_logits),
            "fused and CPU forwards must pick the same next token"
        );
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

    // -----------------------------------------------------------------------
    // Task 5 (Plan 4): DSpark draft + verify — TDD tests (RED first).
    // -----------------------------------------------------------------------

    const DSPARK_TEST_RANK: usize = 4;
    const DSPARK_TEST_NE: usize = 2;
    const DSPARK_TEST_TOPK: usize = 2;
    const DSPARK_TEST_BLOCK: usize = 5;
    const DSPARK_TEST_NOISE: u32 = 30;

    fn const_f32(shape: Vec<usize>, v: f32) -> Tensor {
        let n: usize = shape.iter().product();
        Tensor::from_f32(&vec![v; n], shape).unwrap()
    }

    /// One dense synthetic draft stage (same attention geometry as the
    /// fixture main layers; 2 experts top-2). Constant weights keep every
    /// intermediate finite; routing ties resolve in expert order (stable
    /// sort), so the path is fully deterministic.
    fn tiny_draft_layer() -> DeepSeekV41Layer {
        let hc_mix = (2 + MULT) * MULT;
        let hc_rows = MULT * H;
        DeepSeekV41Layer {
            attn_norm: RMSNorm::new(const_f32(vec![H], 1.0), 1e-6).unwrap(),
            ffn_norm: RMSNorm::new(const_f32(vec![H], 1.0), 1e-6).unwrap(),
            compress_ratio: 0,
            is_kv_source: false,
            is_index_source: false,
            is_engram: false,
            attn_q_a: const_f32(vec![H, QL], 0.02),
            attn_q_b: const_f32(vec![QL, NH * HD], 0.02),
            attn_kv: const_f32(vec![H, HD], 0.02),
            attn_sinks: const_f32(vec![NH], 0.0),
            attn_output_a: const_f32(vec![NH * HD / GROUPS, GROUPS * OLORA], 0.02),
            attn_output_b: const_f32(vec![GROUPS * OLORA, H], 0.02),
            attn_q_a_norm: const_f32(vec![QL], 1.0),
            attn_kv_a_norm: const_f32(vec![HD], 1.0),
            compressor_kv: None,
            compressor_gate: None,
            compressor_norm: None,
            indexer_q_b: None,
            indexer_proj: None,
            indexer_k: None,
            indexer_k_norm: None,
            ffn_gate_inp: const_f32(vec![H, DSPARK_TEST_NE], 0.02),
            exp_probs_b: const_f32(vec![DSPARK_TEST_NE], 0.0),
            exp_probs_b_vl: None,
            ffn_gate_exps: Some(const_f32(vec![H, E, DSPARK_TEST_NE], 0.02)),
            ffn_up_exps: Some(const_f32(vec![H, E, DSPARK_TEST_NE], 0.02)),
            ffn_down_exps: Some(const_f32(vec![E, H, DSPARK_TEST_NE], 0.02)),
            expert_bank: None,
            ffn_gate_shexp: const_f32(vec![H, E], 0.02),
            ffn_up_shexp: const_f32(vec![H, E], 0.02),
            ffn_down_shexp: const_f32(vec![E, H], 0.02),
            hc_attn_fn: const_f32(vec![hc_rows, hc_mix], 0.02),
            hc_attn_base: const_f32(vec![hc_mix], 0.0),
            hc_attn_scale: const_f32(vec![3], 1.0),
            hc_ffn_fn: const_f32(vec![hc_rows, hc_mix], 0.02),
            hc_ffn_base: const_f32(vec![hc_mix], 0.0),
            hc_ffn_scale: const_f32(vec![3], 1.0),
        }
    }

    fn tiny_dspark_params() -> DsparkParams {
        DsparkParams {
            block_size: DSPARK_TEST_BLOCK,
            noise_token_id: DSPARK_TEST_NOISE,
            markov_rank: DSPARK_TEST_RANK,
            n_routed: DSPARK_TEST_NE,
            top_k: DSPARK_TEST_TOPK,
            confidence_threshold: 0.0,
        }
    }

    /// Synthetic draft head: all-ones markov embeds, markov head row `hot`
    /// at `+hot_val` and every other row at `-hot_val`, zero confidence
    /// projection. The markov bias then dominates every slot's argmax toward
    /// `hot`, whatever the draft stack computes.
    fn tiny_dspark_draft(hot: u32, hot_val: f32) -> DsparkDraft {
        let mut head = vec![-hot_val; V * DSPARK_TEST_RANK];
        for r in 0..DSPARK_TEST_RANK {
            head[hot as usize * DSPARK_TEST_RANK + r] = hot_val;
        }
        DsparkDraft::new(
            tiny_dspark_params(),
            vec![0],
            2,
            H,
            V,
            MULT,
            const_f32(vec![H, H], 0.02),
            RMSNorm::new(const_f32(vec![H], 1.0), 1e-6).unwrap(),
            vec![tiny_draft_layer()],
            RMSNorm::new(const_f32(vec![H], 1.0), 1e-6).unwrap(),
            Tensor::from_f32(&vec![1.0; V * DSPARK_TEST_RANK], vec![V, DSPARK_TEST_RANK]).unwrap(),
            Tensor::from_f32(&head, vec![V, DSPARK_TEST_RANK]).unwrap(),
            vec![0.0; H + DSPARK_TEST_RANK],
        )
        .unwrap()
    }

    /// Rig the shared LM head so greedy decoding always emits `winner`: a
    /// +1000 output bias on that row swamps every hidden-state contribution.
    /// Both the plain and the DSpark path read the same head, so any
    /// divergence is a verify bug, never a fixture tie.
    fn rigged_output(model: &mut DeepSeekV41Model, winner: u32) {
        let mut bias = vec![0.0f32; V];
        bias[winner as usize] = 1e3;
        model.output_weight = Linear::new(
            const_f32(vec![H, V], 0.01),
            Some(Tensor::from_f32(&bias, vec![V]).unwrap()),
        )
        .unwrap();
    }

    fn greedy_sampler() -> crate::sampling::Sampler {
        crate::sampling::Sampler::new(
            crate::sampling::SamplerConfig {
                temperature: 0.0,
                repeat_penalty: 1.0,
                ..Default::default()
            },
            V,
        )
    }

    /// Plain single-token greedy decode (the reference stream DSpark must
    /// reproduce exactly).
    fn plain_greedy(
        model: &DeepSeekV41Model,
        backend: &dyn crate::backend::Backend,
        prompt: &[u32],
        n: usize,
    ) -> Vec<u32> {
        let mut cache = model.create_cache().unwrap();
        let mut sampler = greedy_sampler();
        let mut logits = model
            .forward_with_cache(prompt, &mut cache, backend)
            .unwrap();
        let mut all = prompt.to_vec();
        let mut out = Vec::new();
        for _ in 0..n {
            let t = sampler.sample(&logits, &all);
            out.push(t);
            all.push(t);
            logits = model.forward_with_cache(&[t], &mut cache, backend).unwrap();
        }
        out
    }

    /// Reference `get_dspark_topk_idxs`: `[arange(min(win, start+1)),
    /// win+arange(block)]`, with the `start_pos > 0` assert as an error.
    #[test]
    fn dspark_topk_idxs_mirrors_reference() {
        assert_eq!(
            dspark_topk_idxs(4, 5, 3).unwrap(),
            vec![0, 1, 2, 3, 4, 5, 6, 7, 8]
        );
        assert_eq!(
            dspark_topk_idxs(8, 5, 3).unwrap(),
            vec![0, 1, 2, 3, 8, 9, 10, 11, 12]
        );
        assert!(dspark_topk_idxs(4, 5, 0).is_err());
    }

    /// Reference `forward_embed`: slot 0 is the input id, the remaining
    /// block slots are the noise token; every slot expands to `hc_mult`
    /// stream copies.
    #[test]
    fn dspark_forward_embed_seeds_input_then_noise() {
        let (_dir, loader) = load_fixture_with_candidate(false, 1);
        let mut model = build_deepseek_v41_model(&loader).unwrap();
        model.dspark_attached = Some(tiny_dspark_draft(3, 200.0));
        let backend = CpuBackend::new();
        let mut cache = model.create_cache().unwrap();
        model
            .forward_with_cache(&[1, 2], &mut cache, &backend)
            .unwrap();
        let prep = cache.prepared.as_ref().unwrap();
        let main_hidden = cache.dspark_main_hidden.clone().unwrap();
        let (ids, slots, _main_x) = model
            .dspark_forward_embed(prep, &main_hidden, 7, &backend)
            .unwrap();
        assert_eq!(ids, vec![7, 30, 30, 30, 30]);
        assert_eq!(slots.len(), DSPARK_TEST_BLOCK);
        for s in &slots {
            assert_eq!(s.len(), MULT * H);
            assert!(s.iter().all(|v| v.is_finite()));
        }
        // Slot 0 embeds the input id; noise slots share one embedding that
        // differs from the input's.
        assert_ne!(slots[0], slots[1]);
        assert_eq!(slots[1], slots[2]);
        assert_eq!(slots[1], slots[4]);
    }

    /// Reference `DSparkMarkovHead.forward`: row lookup + `embed @ head^T`
    /// bias. Hand-computed: embed row 2 is `[1, 1]`, so the bias is the
    /// head-row sum per vocab entry.
    #[test]
    fn dspark_markov_bias_add_matches_reference() {
        let embed = vec![1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 2.0, 0.0];
        let head = vec![1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0];
        let (bias, emb) = dspark_markov_step(&embed, &head, 2, 4, 2).unwrap();
        assert_eq!(emb, vec![1.0, 1.0]);
        assert_eq!(bias, vec![1.0, 1.0, 2.0, 0.0]);
        // Out-of-range ids refuse loudly (the noise id must be < vocab).
        assert!(dspark_markov_step(&embed, &head, 9, 4, 2).is_err());
    }

    /// Reference `DSparkConfidenceHead.forward`: scalar projection of
    /// `[hidden || markov_embed]`. Hand-computed: `1*1 + 4*1 = 5`.
    #[test]
    fn dspark_confidence_head_is_scalar_projection() {
        let c = dspark_confidence(&[1.0, 2.0], &[3.0, 4.0], &[1.0, 0.0, 0.0, 1.0]).unwrap();
        assert_eq!(c, 5.0);
        assert!(dspark_confidence(&[1.0], &[3.0, 4.0], &[1.0, 0.0, 0.0, 1.0]).is_err());
    }

    /// Token-identical contract, accept path: a markov head aligned with the
    /// rigged LM head drafts the winner every slot, so every draft verifies.
    /// Mirrors the V3 MTP token-identical test.
    #[test]
    fn dspark_accept_path_matches_plain_greedy() {
        use std::sync::Arc;

        let (_dir, loader) = load_fixture_with_candidate(false, 1);
        let mut model = build_deepseek_v41_model(&loader).unwrap();
        rigged_output(&mut model, 3);
        model.dspark_attached = Some(tiny_dspark_draft(3, 200.0));
        let backend: Arc<dyn crate::backend::Backend> = Arc::new(CpuBackend::new());
        let prompt = vec![1, 2];
        let plain = plain_greedy(&model, backend.as_ref(), &prompt, 6);
        assert!(plain.iter().all(|&t| t == 3), "rigged head must emit 3s");
        let mut cache = model.create_cache().unwrap();
        let mut sampler = greedy_sampler();
        let (tokens, stats) = model
            .dspark_generate(
                &prompt,
                &mut cache,
                backend.as_ref(),
                6,
                u32::MAX,
                &mut sampler,
            )
            .unwrap();
        assert_eq!(tokens, plain, "DSpark must not change greedy output");
        assert!(stats.drafted > 0, "drafting happened");
        assert_eq!(
            stats.accepted, stats.drafted,
            "aligned markov head must verify every draft"
        );
    }

    /// Token-identical contract, reject path: a hostile markov head drafts a
    /// different token every slot, so every draft rejects — yet the emitted
    /// stream still equals plain greedy (the bonus token carries the run).
    #[test]
    fn dspark_reject_path_matches_plain_greedy() {
        use std::sync::Arc;

        let (_dir, loader) = load_fixture_with_candidate(false, 1);
        let mut model = build_deepseek_v41_model(&loader).unwrap();
        rigged_output(&mut model, 3);
        // +500/slot overcomes the rigged head's +1000 at token 3 only when
        // aimed elsewhere: bias[7] = +2000, bias[3] = -2000.
        model.dspark_attached = Some(tiny_dspark_draft(7, 500.0));
        let backend: Arc<dyn crate::backend::Backend> = Arc::new(CpuBackend::new());
        let prompt = vec![1, 2];
        let plain = plain_greedy(&model, backend.as_ref(), &prompt, 6);
        let mut cache = model.create_cache().unwrap();
        let mut sampler = greedy_sampler();
        let (tokens, stats) = model
            .dspark_generate(
                &prompt,
                &mut cache,
                backend.as_ref(),
                6,
                u32::MAX,
                &mut sampler,
            )
            .unwrap();
        assert_eq!(tokens, plain, "rejections must not change greedy output");
        assert!(stats.drafted > 0, "drafting happened");
        assert_eq!(stats.accepted, 0, "hostile markov head must verify nothing");
    }

    /// Confidence scheduling: a threshold above every slot's confidence
    /// verifies nothing, yet generation still terminates with the plain
    /// greedy stream (each step commits next + bonus).
    #[test]
    fn dspark_confidence_threshold_truncates_but_stays_identical() {
        use std::sync::Arc;

        let (_dir, loader) = load_fixture_with_candidate(false, 1);
        let mut model = build_deepseek_v41_model(&loader).unwrap();
        rigged_output(&mut model, 3);
        let mut draft = tiny_dspark_draft(3, 200.0);
        // Zero confidence projection ⇒ every confidence is exactly 0.
        draft.params.confidence_threshold = 1.0;
        model.dspark_attached = Some(draft);
        let backend: Arc<dyn crate::backend::Backend> = Arc::new(CpuBackend::new());
        let prompt = vec![1, 2];
        let plain = plain_greedy(&model, backend.as_ref(), &prompt, 6);
        let mut cache = model.create_cache().unwrap();
        let mut sampler = greedy_sampler();
        let (tokens, stats) = model
            .dspark_generate(
                &prompt,
                &mut cache,
                backend.as_ref(),
                6,
                u32::MAX,
                &mut sampler,
            )
            .unwrap();
        assert_eq!(tokens, plain);
        assert_eq!(stats.drafted, 0);
        assert_eq!(stats.accepted, 0);
    }

    /// Like `CpuMtpDriver::new`: without an attached draft head there is
    /// nothing to draft with, and silently falling back would misreport a
    /// misconfigured `--dspark` run as working.
    #[test]
    fn dspark_generate_needs_attached_head() {
        let (_dir, loader) = load_fixture_with_candidate(false, 1);
        let model = build_deepseek_v41_model(&loader).unwrap();
        assert!(!model.has_dspark());
        let backend = CpuBackend::new();
        let mut cache = model.create_cache().unwrap();
        let mut sampler = greedy_sampler();
        match model.dspark_generate(&[1, 2], &mut cache, &backend, 6, u32::MAX, &mut sampler) {
            Err(ModelError::ConfigError(msg)) => assert!(msg.contains("DSpark"), "got: {msg}"),
            other => panic!("expected ConfigError, got: {other:?}"),
        }
    }

    /// Draft windows track main positions from 0; a reused cache has main
    /// history the windows never saw, so generation refuses it loudly
    /// instead of drafting from misaligned rows.
    #[test]
    fn dspark_generate_needs_fresh_cache() {
        let (_dir, loader) = load_fixture_with_candidate(false, 1);
        let mut model = build_deepseek_v41_model(&loader).unwrap();
        model.dspark_attached = Some(tiny_dspark_draft(3, 200.0));
        let backend = CpuBackend::new();
        let mut cache = model.create_cache().unwrap();
        model
            .forward_with_cache(&[1], &mut cache, &backend)
            .unwrap();
        let mut sampler = greedy_sampler();
        match model.dspark_generate(&[1, 2], &mut cache, &backend, 6, u32::MAX, &mut sampler) {
            Err(ModelError::ConfigError(msg)) => assert!(msg.contains("fresh"), "got: {msg}"),
            other => panic!("expected ConfigError, got: {other:?}"),
        }
    }

    /// Near the context end there is no room for a full draft block; the
    /// driver finishes with plain single-token steps rather than failing.
    #[test]
    fn dspark_falls_back_to_plain_near_context_end() {
        use std::sync::Arc;

        let (_dir, loader) = load_fixture_with_candidate(false, 1);
        let mut model = build_deepseek_v41_model(&loader).unwrap();
        rigged_output(&mut model, 3);
        model.dspark_attached = Some(tiny_dspark_draft(3, 200.0));
        let backend: Arc<dyn crate::backend::Backend> = Arc::new(CpuBackend::new());
        // CTX is 64: prefill 59, leaving room for < block+1, so every
        // step falls back to plain single-token decode.
        let prompt: Vec<u32> = (0..59).map(|i| (i % V) as u32).collect();
        let plain = plain_greedy(&model, backend.as_ref(), &prompt, 5);
        let mut cache = model.create_cache().unwrap();
        let mut sampler = greedy_sampler();
        let (tokens, _stats) = model
            .dspark_generate(
                &prompt,
                &mut cache,
                backend.as_ref(),
                5,
                u32::MAX,
                &mut sampler,
            )
            .unwrap();
        assert_eq!(tokens, plain);
    }

    /// `DsparkDraft::new` validates its geometry loudly: empty targets, an
    /// out-of-range target, a noise id outside the vocab, top-k above the
    /// expert count, and misshapen projections all refuse.
    #[test]
    fn dspark_new_validates_geometry() {
        let bad_targets = DsparkDraft::new(
            tiny_dspark_params(),
            vec![],
            2,
            H,
            V,
            MULT,
            const_f32(vec![H, H], 0.02),
            RMSNorm::new(const_f32(vec![H], 1.0), 1e-6).unwrap(),
            vec![tiny_draft_layer()],
            RMSNorm::new(const_f32(vec![H], 1.0), 1e-6).unwrap(),
            const_f32(vec![V, DSPARK_TEST_RANK], 1.0),
            const_f32(vec![V, DSPARK_TEST_RANK], 0.0),
            vec![0.0; H + DSPARK_TEST_RANK],
        );
        assert!(bad_targets.is_err());
        let mut params = tiny_dspark_params();
        params.noise_token_id = V as u32;
        let bad_noise = DsparkDraft::new(
            params,
            vec![0],
            2,
            H,
            V,
            MULT,
            const_f32(vec![H, H], 0.02),
            RMSNorm::new(const_f32(vec![H], 1.0), 1e-6).unwrap(),
            vec![tiny_draft_layer()],
            RMSNorm::new(const_f32(vec![H], 1.0), 1e-6).unwrap(),
            const_f32(vec![V, DSPARK_TEST_RANK], 1.0),
            const_f32(vec![V, DSPARK_TEST_RANK], 0.0),
            vec![0.0; H + DSPARK_TEST_RANK],
        );
        assert!(bad_noise.is_err());
    }

    /// Attaching without configured target layers refuses loudly (the stock
    /// fixture carries an empty DSpark list: draft lives in the ST sidecar,
    /// never the GGUF).
    #[test]
    fn dspark_attach_needs_target_layers() {
        let (_dir, loader) = load_fixture_with_candidate(false, 1);
        let mut model = build_deepseek_v41_model(&loader).unwrap();
        match model.attach_dspark_tables(std::path::Path::new("/nonexistent")) {
            Err(ModelError::ConfigError(msg)) => {
                assert!(msg.contains("dspark_target"), "got: {msg}")
            }
            other => panic!("expected ConfigError, got: {other:?}"),
        }
    }

    /// ST `mtp.*` key vocabulary: every stem the attach path constructs
    /// must appear in the checked-in 64-stem inventory transcription (no
    /// file I/O, no network). Stage-conditional stems (`main_*` on stage
    /// 0, `norm`/markov/confidence on the last stage) mirror the attach
    /// loop; the bias absence is pinned too — the inventory carries no
    /// bias-like `mtp.*` stem, which is why a gate group without a 1D
    /// bias refuses loudly instead of routing bias-free.
    #[test]
    fn attach_key_vocabulary_matches_inventory() {
        assert_eq!(
            MTP_INVENTORY_STEMS.len(),
            64,
            "inventory transcription must hold all 64 stems"
        );
        let mut sorted = MTP_INVENTORY_STEMS.to_vec();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(sorted.len(), 64, "inventory stems must be unique");
        let n_stages = 3u32;
        for stage in 0..n_stages {
            for base in DSPARK_EVERY_STAGE_BASES {
                // The attach path resolves each base through
                // `dspark_candidates`: at least the hitting candidate must
                // be an exact inventory stem (`.weight`-suffixed checkpoint
                // keys hit the first candidate, bare stems the second).
                let candidates = dspark_candidates(stage, base);
                assert!(
                    candidates
                        .iter()
                        .any(|c| MTP_INVENTORY_STEMS.contains(&c.as_str())),
                    "no candidate for mtp.{stage}.{base} in ST inventory (tried {})",
                    candidates.join(", ")
                );
            }
            for stem in DSPARK_GROUP_STEMS {
                let full = format!("mtp.{stage}.{stem}");
                assert!(
                    MTP_INVENTORY_STEMS.contains(&full.as_str()),
                    "attach group stem {full} missing from ST inventory"
                );
            }
        }
        for base in DSPARK_FIRST_STAGE_BASES {
            let candidates = dspark_candidates(0, base);
            assert!(
                candidates
                    .iter()
                    .any(|c| MTP_INVENTORY_STEMS.contains(&c.as_str())),
                "no candidate for stage-0 mtp.0.{base} in ST inventory (tried {})",
                candidates.join(", ")
            );
        }
        for base in DSPARK_LAST_STAGE_BASES {
            let last = n_stages - 1;
            let candidates = dspark_candidates(last, base);
            assert!(
                candidates
                    .iter()
                    .any(|c| MTP_INVENTORY_STEMS.contains(&c.as_str())),
                "no candidate for last-stage mtp.{last}.{base} in ST inventory (tried {})",
                candidates.join(", ")
            );
        }
        // main_proj is MXFP8, so its scale companion is consumed by the
        // F8_E4M3 decoder; pin it in the inventory alongside the weight.
        assert!(MTP_INVENTORY_STEMS.contains(&"mtp.0.main_proj.scale"));
        // No standalone bias tensor anywhere under mtp.*: verified by
        // grepping the inventory for bias-like stems.
        assert!(
            MTP_INVENTORY_STEMS
                .iter()
                .all(|s| !s.contains("bias") && !s.contains("exp_probs")),
            "inventory gained a bias-like mtp stem; re-decide exp_probs_b handling"
        );
    }

    // -----------------------------------------------------------------------
    // Plan 4 Task 5 follow-up: DSpark F8_E4M3 + I8 (packed E2M1) weights.
    //
    // The released ST checkpoint stores the draft's attention and shared
    // projections as MXFP8 (F8_E4M3 weight + F8_E8M0 32x32 scale) and its
    // routed experts as packed E2M1 FP4 (one I8 byte per K pair + one
    // F8_E8M0 scale per 32 K elements). These tests pin both decoders and
    // the group readers that consume them.
    // -----------------------------------------------------------------------

    fn write_dspark_st(
        dir: &std::path::Path,
        tensors: &[(
            &str,
            Vec<usize>,
            crate::safetensors::SafeTensorsDtype,
            Vec<u8>,
        )],
    ) {
        crate::safetensors::reader::write_test_safetensors(dir, tensors);
    }

    /// F8_E4M3 weight (32x32 UE8M0 blocks) decodes to
    /// `E4M3(byte) * 2^(scale-127)` at the right block. Every scale byte
    /// differs, so a decoder that drops the scale or mis-indexes blocks
    /// fails rather than accidentally reading 1.0 everywhere.
    #[test]
    fn dspark_decode_f8_e4m3_mxfp8_weight() {
        use crate::safetensors::{SafeTensorsDtype, ShardedSafeTensors};
        let dir = tempfile::TempDir::new().unwrap();
        let mut w = vec![0x38u8; 64 * 64]; // E4M3 1.0 (exp 7, mantissa 0)
        w[5 * 64 + 5] = 0xB8; // sign bit set -> -1.0
        write_dspark_st(
            dir.path(),
            &[
                (
                    "mtp.0.attn.wq_a.weight",
                    vec![64, 64],
                    SafeTensorsDtype::F8E4M3,
                    w,
                ),
                (
                    "mtp.0.attn.wq_a.scale",
                    vec![2, 2],
                    SafeTensorsDtype::F8E8M0,
                    vec![0x7F, 0x80, 0x81, 0x82],
                ),
            ],
        );
        let shards = ShardedSafeTensors::open(dir.path()).unwrap();
        let (data, shape) = dspark_decode_named(&shards, "mtp.0.attn.wq_a.weight").unwrap();
        assert_eq!(shape, vec![64, 64]);
        assert_eq!(data[0], 1.0, "block (0,0), scale 2^0");
        assert_eq!(data[32], 2.0, "block (0,1), scale 2^1");
        assert_eq!(data[32 * 64], 4.0, "block (1,0), scale 2^2");
        assert_eq!(data[32 * 64 + 32], 8.0, "block (1,1), scale 2^3");
        assert_eq!(data[5 * 64 + 5], -1.0, "sign survives dequant");
    }

    /// I8 packed-E2M1 weight decodes consecutive K elements from one byte
    /// (low nibble = even K, high nibble = odd K) with one E8M0 scale per
    /// 32 K elements, returning the *logical* `[out, in]` shape rather
    /// than the packed `[out, in/2]` on disk.
    #[test]
    fn dspark_decode_i8_packed_fp4_expert_weight() {
        use crate::safetensors::{SafeTensorsDtype, ShardedSafeTensors};
        let dir = tempfile::TempDir::new().unwrap();
        let mut w = vec![0u8; 2 * 16];
        for row in 0..2 {
            let b = row * 16;
            w[b] = 0x10; // low 0, high 1 -> 0.0, 0.5
            w[b + 1] = 0x32; // 2,3 -> 1.0, 1.5
            w[b + 2] = 0x54; // 4,5 -> 2.0, 3.0
            w[b + 3] = 0x76; // 6,7 -> 4.0, 6.0
            w[b + 4] = 0x98; // 8,9 -> -0.0, -0.5
        }
        write_dspark_st(
            dir.path(),
            &[
                (
                    "mtp.0.ffn.experts.0.w1.weight",
                    vec![2, 16],
                    SafeTensorsDtype::I8,
                    w,
                ),
                (
                    "mtp.0.ffn.experts.0.w1.scale",
                    vec![2, 1],
                    SafeTensorsDtype::F8E8M0,
                    vec![0x7F, 0x80],
                ),
            ],
        );
        let shards = ShardedSafeTensors::open(dir.path()).unwrap();
        let (data, shape) = dspark_decode_named(&shards, "mtp.0.ffn.experts.0.w1.weight").unwrap();
        assert_eq!(shape, vec![2, 32], "packed [2,16] -> logical [2,32]");
        assert_eq!(data[0], 0.0);
        assert_eq!(data[1], 0.5);
        assert_eq!(data[2], 1.0);
        assert_eq!(data[3], 1.5);
        assert_eq!(data[4], 2.0);
        assert_eq!(data[5], 3.0);
        assert_eq!(data[6], 4.0);
        assert_eq!(data[7], 6.0);
        assert_eq!(data[9], -0.5);
        // Row 1 scale 2^1 doubles every value.
        assert_eq!(data[32 + 1], 1.0);
        assert_eq!(data[32 + 7], 12.0);
    }

    /// The shared-expert group carries a `.scale` companion per weight
    /// (6 tensors); the reader must consume the F8 weights, step over the
    /// scales instead of naming them "unexpected", and map w1/w3 to
    /// gate/up and w2 to down (reference `Expert`: gate=w1, up=w3,
    /// down=w2). `inter != hidden` makes a swapped w2/w3 a shape error
    /// rather than a silent misroute.
    #[test]
    fn dspark_shared_group_decodes_f8_with_w3_up_and_w2_down() {
        use crate::safetensors::{SafeTensorsDtype, ShardedSafeTensors};
        let dir = tempfile::TempDir::new().unwrap();
        let all = |bytes: usize| vec![0x38u8; bytes]; // E4M3 1.0
        write_dspark_st(
            dir.path(),
            &[
                // gate/up are [inter, hidden] = [64, 32]; scale [2, 1].
                (
                    "mtp.0.ffn.shared_experts.w1.weight",
                    vec![64, 32],
                    SafeTensorsDtype::F8E4M3,
                    all(64 * 32),
                ),
                (
                    "mtp.0.ffn.shared_experts.w1.scale",
                    vec![2, 1],
                    SafeTensorsDtype::F8E8M0,
                    vec![0x80; 2],
                ),
                (
                    "mtp.0.ffn.shared_experts.w3.weight",
                    vec![64, 32],
                    SafeTensorsDtype::F8E4M3,
                    all(64 * 32),
                ),
                (
                    "mtp.0.ffn.shared_experts.w3.scale",
                    vec![2, 1],
                    SafeTensorsDtype::F8E8M0,
                    vec![0x80; 2],
                ),
                // down is [hidden, inter] = [32, 64]; scale [1, 2].
                (
                    "mtp.0.ffn.shared_experts.w2.weight",
                    vec![32, 64],
                    SafeTensorsDtype::F8E4M3,
                    all(32 * 64),
                ),
                (
                    "mtp.0.ffn.shared_experts.w2.scale",
                    vec![1, 2],
                    SafeTensorsDtype::F8E8M0,
                    vec![0x80; 2],
                ),
            ],
        );
        let shards = ShardedSafeTensors::open(dir.path()).unwrap();
        let (gate, up, down) = dspark_shared_group(&shards, 0, 32, 64).unwrap();
        assert_eq!(gate.shape(), &[32, 64], "GGUF [hidden, inter]");
        assert_eq!(up.shape(), &[32, 64]);
        assert_eq!(down.shape(), &[64, 32], "GGUF [inter, hidden]");
        for t in [&gate, &up, &down] {
            assert!(
                t.as_f32().unwrap().iter().all(|&x| x == 2.0),
                "F8 1.0 x scale 2^1 should decode to 2.0"
            );
        }
    }

    /// The gate group carries a `bias_vl` (vision routing bias) alongside
    /// the text `bias`. Text-only draft inference uses `bias`; the reader
    /// must select it by name and step over `bias_vl` rather than
    /// rejecting it or, worse, selecting it.
    #[test]
    fn dspark_gate_group_prefers_text_bias_over_bias_vl() {
        use crate::safetensors::{SafeTensorsDtype, ShardedSafeTensors};
        let dir = tempfile::TempDir::new().unwrap();
        write_dspark_st(
            dir.path(),
            &[
                (
                    "mtp.0.ffn.gate.weight",
                    vec![2, 32],
                    SafeTensorsDtype::BF16,
                    bf16_bytes(&vec![0.5f32; 64]),
                ),
                (
                    "mtp.0.ffn.gate.bias",
                    vec![2],
                    SafeTensorsDtype::F32,
                    [1.0f32, 2.0].iter().flat_map(|x| x.to_le_bytes()).collect(),
                ),
                (
                    "mtp.0.ffn.gate.bias_vl",
                    vec![2],
                    SafeTensorsDtype::F32,
                    [9.0f32, 9.0].iter().flat_map(|x| x.to_le_bytes()).collect(),
                ),
            ],
        );
        let shards = ShardedSafeTensors::open(dir.path()).unwrap();
        let (router, bias) = dspark_gate_group(&shards, 0, 32, 2).unwrap();
        assert_eq!(router.shape(), &[32, 2]);
        assert_eq!(
            bias.as_f32().unwrap(),
            &[1.0, 2.0],
            "text bias, not bias_vl"
        );
    }

    /// The V4.1 tensor-name variants add only the genuine renames the
    /// official `deepseek41` GGUFs use: the router bias `.bias` suffix and
    /// the indexer `indexer_compressor_*` spellings. Everything else
    /// resolves through the source's bare/`.weight` handling.
    #[test]
    fn v41_tensor_name_variants_cover_deepseek41_renames() {
        assert_eq!(v41_tensor_name_variants("attn_q_a"), vec!["attn_q_a"]);
        assert_eq!(
            v41_tensor_name_variants("exp_probs_b"),
            vec!["exp_probs_b", "exp_probs_b.bias"]
        );
        assert_eq!(
            v41_tensor_name_variants("indexer.attn_k"),
            vec!["indexer.attn_k", "indexer_compressor_kv"]
        );
        assert_eq!(
            v41_tensor_name_variants("indexer.k_norm"),
            vec!["indexer.k_norm", "indexer_compressor_norm"]
        );
    }

    /// The `exp_probs_b` fallback is wired, not just listed: a source that
    /// stores only the official `exp_probs_b.bias` spelling must resolve
    /// through `load_v41_weight`, and the returned tensor must carry the
    /// resolved name.
    #[test]
    fn load_v41_weight_resolves_exp_probs_b_bias_fallback() {
        use crate::model::ModelSource;
        use crate::tensor::Tensor;

        /// Answers ONLY the `.bias` spelling the official V4.1 packs use.
        struct BiasOnly;

        impl ModelSource for BiasOnly {
            fn config(&self) -> &ModelConfig {
                unreachable!("load_v41_weight never reads config")
            }
            fn config_mut(&mut self) -> &mut ModelConfig {
                unreachable!("load_v41_weight never reads config")
            }
            fn architecture(&self) -> Architecture {
                Architecture::DeepSeekV41
            }
            fn load_tensor(&self, name: &str) -> ModelResult<Tensor> {
                self.try_load_tensor(name)?
                    .ok_or_else(|| ModelError::MissingTensor(name.into()))
            }
            fn try_load_tensor(&self, name: &str) -> ModelResult<Option<Tensor>> {
                if name == "blk.0.exp_probs_b.bias" {
                    Ok(Some(
                        Tensor::from_f32(&[1.0, 2.0], vec![2])?.with_name(name),
                    ))
                } else {
                    Ok(None)
                }
            }
        }

        let t = load_v41_weight(&BiasOnly, "blk.0", "exp_probs_b").unwrap();
        assert_eq!(t.name(), Some("blk.0.exp_probs_b.bias"));
        assert_eq!(t.as_f32().unwrap(), &[1.0, 2.0]);
    }

    /// `confidence_head.proj` is an `nn.Linear(input_dim, 1)` weight in the
    /// checkpoint, stored `[1, K]`, while the draft consumes a plain 1D
    /// dot-product vector. A genuinely 1D tensor also passes through; any
    /// other rank is a loud error, never a silent reshape.
    #[test]
    fn dspark_flatten_projection_accepts_row_vector_and_1d() {
        assert_eq!(
            dspark_flatten_projection("p", vec![1.0, 2.0, 3.0], &[3]).unwrap(),
            vec![1.0, 2.0, 3.0]
        );
        assert_eq!(
            dspark_flatten_projection("p", vec![1.0, 2.0, 3.0], &[1, 3]).unwrap(),
            vec![1.0, 2.0, 3.0]
        );
        assert!(dspark_flatten_projection("p", vec![0.0; 6], &[2, 3]).is_err());
        assert!(dspark_flatten_projection("p", vec![0.0; 6], &[2, 1, 3]).is_err());
    }

    /// The routed-expert group reads I8 packed FP4 weights (w1=gate,
    /// w3=up, w2=down; 6 tensors per expert with the scale companions) and
    /// fuses them so that splitting expert 0 back out reproduces the
    /// decoded logical weights byte-for-byte. The round-trip through the
    /// production `v41_split_one_expert` pins both the w2/w3 mapping and
    /// the fused `[hidden, inter, n]` / `[inter, hidden, n]` layouts, which
    /// `inter != hidden` makes discriminating; row-varying scales make a
    /// permuted layout fail rather than coincidentally matching.
    #[test]
    fn dspark_expert_group_fuses_w1_w3_w2_with_round_trip() {
        use crate::safetensors::{SafeTensorsDtype, ShardedSafeTensors};
        let (hidden, inter) = (32usize, 64usize);
        let dir = tempfile::TempDir::new().unwrap();
        // gate/up packed [inter, hidden/2] = [64, 16]; down [hidden, inter/2] = [32, 32].
        let gate_scale: Vec<u8> = (0..inter).map(|o| 0x7F + (o % 3) as u8).collect();
        let down_scale: Vec<u8> = (0..hidden)
            .flat_map(|r| [0x7F + (r % 2) as u8, 0x7F])
            .collect();
        write_dspark_st(
            dir.path(),
            &[
                (
                    "mtp.0.ffn.experts.0.w1.weight",
                    vec![inter, hidden / 2],
                    SafeTensorsDtype::I8,
                    vec![0x11u8; inter * hidden / 2],
                ),
                (
                    "mtp.0.ffn.experts.0.w1.scale",
                    vec![inter, 1],
                    SafeTensorsDtype::F8E8M0,
                    gate_scale.clone(),
                ),
                (
                    "mtp.0.ffn.experts.0.w3.weight",
                    vec![inter, hidden / 2],
                    SafeTensorsDtype::I8,
                    vec![0x33u8; inter * hidden / 2],
                ),
                (
                    "mtp.0.ffn.experts.0.w3.scale",
                    vec![inter, 1],
                    SafeTensorsDtype::F8E8M0,
                    gate_scale.clone(),
                ),
                (
                    "mtp.0.ffn.experts.0.w2.weight",
                    vec![hidden, inter / 2],
                    SafeTensorsDtype::I8,
                    vec![0x55u8; hidden * inter / 2],
                ),
                (
                    "mtp.0.ffn.experts.0.w2.scale",
                    vec![hidden, inter / 32],
                    SafeTensorsDtype::F8E8M0,
                    down_scale,
                ),
            ],
        );
        let shards = ShardedSafeTensors::open(dir.path()).unwrap();
        let (gate, up, down, got_inter) = dspark_expert_group(&shards, 0, hidden, 1).unwrap();
        assert_eq!(got_inter, inter);
        assert_eq!(gate.shape(), &[hidden, inter, 1]);
        assert_eq!(up.shape(), &[hidden, inter, 1]);
        assert_eq!(down.shape(), &[inter, hidden, 1]);

        let (w1, _) = dspark_decode_named(&shards, "mtp.0.ffn.experts.0.w1.weight").unwrap();
        let (w3, _) = dspark_decode_named(&shards, "mtp.0.ffn.experts.0.w3.weight").unwrap();
        let (w2, _) = dspark_decode_named(&shards, "mtp.0.ffn.experts.0.w2.weight").unwrap();
        let expert = v41_split_one_expert(&gate, &up, &down, 0, 1, hidden, inter, "test").unwrap();
        assert_eq!(expert.gate_proj.as_f32().unwrap(), w1.as_slice());
        assert_eq!(expert.up_proj.as_f32().unwrap(), w3.as_slice());
        assert_eq!(expert.down_proj.as_f32().unwrap(), w2.as_slice());
    }
}
