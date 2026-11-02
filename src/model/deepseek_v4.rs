//! DeepSeek-V4-Flash: hybrid compressed attention + hyper-connections.
//!
//! Reference: `inference/model.py` of
//! `deepseek-ai/DeepSeek-V4-Flash-0731`. Each layer runs two
//! hyper-connection sub-blocks (attention, then MoE), every residual is
//! `hc_mult` (4) streams, and attention is dense sliding-window (ratio 0),
//! CSA with a learned indexer (ratio 4), or HCA uniform (ratio 128) per the
//! per-layer compress schedule.
//!
//! ```text
//!   h = repeat(embed(token), hc_mult)
//!   per layer:
//!     h = hc_post(attn(attn_norm(hc_pre(h))), h)       # 4 streams
//!     h = hc_post(moe(ffn_norm(hc_pre(h)), token), h)
//!   logits = lm_head(output_norm(hc_head(h)))
//! ```
//!
//! Tokens are driven strictly sequentially (position `n` follows `n - 1`,
//! like `DeepSeekModel`): the compressor/indexer decode states assume it,
//! and a pooled slot that does not extend the cache is a loud error, not
//! a silent hole. There is no batch prefill path — the prompt runs
//! token-by-token, exactly like the V2/V3 `final_hidden_with_mla_cache`
//! loop — and none is needed: sequential stepping from position 0
//! computes exactly what the reference prefill branch computes for the
//! same prefix (same ape indices, same window pooling, same overlap-head
//! seeding; proven by `sequential_steps_match_prefill_then_steps` in
//! `mla_v4.rs`, including the zero-head first pool that prefill group 0
//! shares). Acceptance met: `sequential_steps_match_prefill_then_steps`
//! passes — max early-token diff vs a prefill-seeded reference over the
//! first two windows stays within tolerance.
//!
//! CPU and per-op CUDA: the layer math runs through the `Backend` trait
//! (quantized linears included — Q8 via `vec_mat_q8_0`, MXFP4 experts via
//! `vec_mat_qmxfp4`), so `--gpu` uploads the matmul weights and runs them
//! on-device with activation-sized transfers while norms, routing, pooling
//! and mixing stay host-side. There is no fused V4 engine yet.

use std::sync::Arc;

use crate::backend::Backend;
use crate::model::deepseek::{split_experts, tensor_to_f32};
use crate::model::deepseek_moe::DeepSeekMoeLayer;
use crate::model::error::{ModelError, ModelResult};
use crate::model::layers::{Linear, RMSNorm};
use crate::model::mhc::{MhcBlock, MhcHead};
use crate::model::mla_v4::{
    Dsv4Compressor, Dsv4Indexer, MlaV4Cache, MlaV4Config, MlaV4IndexerConfig, MlaV4Layer,
    MlaV4RopeParams,
};
use crate::model::moe::MoeExpert;
use crate::model::rope_yarn::{YarnParams, build_yarn_inv_freq};
use crate::model::{Architecture, InferenceContext, Model, ModelConfig};
use crate::tensor::{DType, Tensor};

/// Distributed-mode gate message for V4: the engine and the pipeline shards
/// import this so every "not supported in distributed mode" path reports
/// the identical string.
pub(crate) const V4_DISTRIBUTED_UNSUPPORTED: &str =
    "DeepSeek-V4 is not supported in distributed (pipeline-parallel) mode yet; run it locally";

/// One V4 transformer block: HC-mixed attention + HC-mixed MoE.
///
/// `#[non_exhaustive]` so future mixer/norm fields can extend this without a
/// breaking change; all current fields stay `pub`. (`mod deepseek_v4` itself
/// must stay `pub`: `InferenceContext::mla_v4_cache` exposes
/// [`DeepSeekV4Cache`] through a public field.)
#[derive(Debug)]
#[non_exhaustive]
pub struct DeepSeekV4Layer {
    /// Input norm over the attention-mixed single stream.
    pub attn_norm: RMSNorm,
    /// Hybrid compressed attention.
    pub mla: MlaV4Layer,
    /// Input norm over the FFN-mixed single stream.
    pub ffn_norm: RMSNorm,
    /// Routed + shared experts (every V4 layer is MoE).
    pub ffn: DeepSeekMoeLayer,
    /// Residual mixer for the attention sub-block.
    pub hc_attn: MhcBlock,
    /// Residual mixer for the FFN sub-block.
    pub hc_ffn: MhcBlock,
}

/// Per-sequence attention state: one [`MlaV4Cache`] per layer.
///
/// `#[non_exhaustive]` for the same future-extension reason as
/// [`DeepSeekV4Layer`]; all current fields stay `pub`.
#[derive(Debug)]
#[non_exhaustive]
pub struct DeepSeekV4Cache {
    /// Per-layer caches (window ring + compressed region + states).
    pub layers: Vec<MlaV4Cache>,
    /// Tokens written so far.
    pub seq_len: usize,
    /// Maximum tokens before [`ModelError::ContextLengthExceeded`].
    pub max_seq_len: usize,
}

impl DeepSeekV4Cache {
    /// Forget all cached positions (start a new sequence).
    pub fn reset(&mut self) {
        for layer in &mut self.layers {
            layer.reset();
        }
        self.seq_len = 0;
    }
}

/// DeepSeek-V4-Flash model: embedding + HC-streamed blocks + HC head.
#[derive(Debug)]
pub struct DeepSeekV4Model {
    config: ModelConfig,
    architecture: Architecture,
    /// Token embedding `[vocab, hidden]` F32 (converted once at load).
    token_embd: Tensor,
    layers: Vec<DeepSeekV4Layer>,
    /// Final norm over the head-collapsed single stream.
    output_norm: RMSNorm,
    /// LM head (`output.weight`, any dtype `Linear` accepts).
    lm_head: Linear,
    /// Final stream collapse (`output_hc_*`).
    hc_head: MhcHead,
}

impl Model for DeepSeekV4Model {
    fn forward(&self, tokens: &[u32], ctx: &mut InferenceContext) -> ModelResult<Tensor> {
        let backend = Arc::clone(&ctx.backend);
        let cache = ctx.mla_v4_cache.as_mut().ok_or_else(|| {
            ModelError::ConfigError(
                "DeepSeekV4Model requires an InferenceContext with a V4 cache \
                 (create it via DeepSeekV4Model::create_context)"
                    .into(),
            )
        })?;
        let logits = self.forward_with_cache(tokens, cache, backend.as_ref())?;
        ctx.position = cache.seq_len;
        Ok(logits)
    }

    fn hidden_states(&self, tokens: &[u32], ctx: &mut InferenceContext) -> ModelResult<Tensor> {
        let backend = Arc::clone(&ctx.backend);
        let cache = ctx.mla_v4_cache.as_mut().ok_or_else(|| {
            ModelError::ConfigError(
                "DeepSeekV4Model requires an InferenceContext with a V4 cache \
                 (create it via DeepSeekV4Model::create_context)"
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
            Ok(cache) => ctx.mla_v4_cache = Some(cache),
            // Unreachable for builder-validated models; degrade to a
            // cache-less context (forward errors loudly) rather than panic.
            Err(e) => tracing::warn!("DeepSeekV4Model::create_context: {e}"),
        }
        ctx
    }
}

impl DeepSeekV4Model {
    /// All transformer blocks (for weight upload / inspection).
    pub fn layers(&self) -> &[DeepSeekV4Layer] {
        &self.layers
    }

    /// LM head (for weight upload).
    pub fn lm_head(&self) -> &Linear {
        &self.lm_head
    }

    /// Final norm (for weight upload).
    pub fn output_norm(&self) -> &RMSNorm {
        &self.output_norm
    }

    /// Token embedding table `[vocab, hidden]` F32 (for host lookup —
    /// one row per token, no reason to burn 2GB of VRAM on it).
    #[cfg(feature = "cuda")]
    pub(crate) fn token_embd_table(&self) -> ModelResult<&[f32]> {
        self.token_embd.as_f32().map_err(ModelError::Tensor)
    }

    /// Final stream collapse (runs on the host via the tested
    /// `MhcHead::forward`; 64KB per token is not worth a kernel).
    #[cfg(feature = "cuda")]
    pub(crate) fn hc_head(&self) -> &MhcHead {
        &self.hc_head
    }

    /// Per-layer caches sized from the (possibly capped) context length:
    /// `max_seq_len / ratio + 1` compressed slots (dense layers: none).
    ///
    /// Fallible: geometry the builder validated is re-checked here rather
    /// than `expect`ed, so a hand-built config reaching this path gets a
    /// `ConfigError`, not a panic.
    pub fn create_cache(&self) -> ModelResult<DeepSeekV4Cache> {
        let v4 = self.config.v4_attn.as_ref().ok_or_else(|| {
            ModelError::ConfigError("DeepSeekV4Model requires v4_attn config".into())
        })?;
        let max_seq = self.config.max_seq_len;
        let layers = self
            .layers
            .iter()
            .enumerate()
            .map(|(i, layer)| {
                let ratio = *v4.compress_ratios.get(i).ok_or_else(|| {
                    ModelError::ConfigError(format!(
                        "v4 compress schedule len {} < layer index {i}",
                        v4.compress_ratios.len()
                    ))
                })? as usize;
                // Dense layers keep no compressed region; the checked
                // division doubles as the zero guard.
                let slots = if ratio == 0 {
                    0
                } else {
                    max_seq.checked_div(ratio).unwrap_or(0) + 1
                };
                let idx_dim = if ratio == 4 { v4.index_head_dim } else { 0 };
                MlaV4Cache::new(
                    layer.mla.mla.window_size,
                    layer.mla.mla.head_dim,
                    slots,
                    idx_dim,
                )
                .map_err(|e| ModelError::ConfigError(format!("V4 layer {i} cache: {e}")))
            })
            .collect::<ModelResult<Vec<_>>>()?;
        Ok(DeepSeekV4Cache {
            layers,
            seq_len: 0,
            max_seq_len: max_seq,
        })
    }

    /// Look up token embedding. `token_embd` is `[vocab, hidden]` row-major
    /// F32 (converted once at load).
    ///
    /// Twin: `DeepSeekModel::embed_token` (deepseek.rs) performs the same
    /// row slice with a different error variant — kept as separate copies
    /// deliberately, do not merge; keep the slicing in sync.
    fn embed_token(&self, token: u32) -> ModelResult<Tensor> {
        let token_idx = token as usize;
        // Runtime input, not file metadata: ConfigError, not InvalidMetadata.
        if token_idx >= self.config.vocab_size {
            return Err(ModelError::ConfigError(format!(
                "Token id {token} >= vocab_size {}",
                self.config.vocab_size
            )));
        }
        let hidden = self.config.hidden_size;
        let embd_data = self.token_embd.as_f32()?;
        let src = token_idx.saturating_mul(hidden);
        let end = src
            .checked_add(hidden)
            .ok_or_else(|| ModelError::ConfigError("V4 embed offset overflow".into()))?;
        if end > embd_data.len() {
            return Err(ModelError::TensorShapeMismatch {
                name: "token_embd.weight".into(),
                expected: vec![self.config.vocab_size.saturating_mul(hidden)],
                got: vec![embd_data.len()],
            });
        }
        Tensor::from_f32(&embd_data[src..end], vec![hidden])
            .map_err(|e| ModelError::ConfigError(format!("Tensor::from_f32 in embed_token: {e}")))
    }

    /// Compute logits from a final hidden state of shape `[hidden_size]`.
    /// Shared driver [`crate::model::deepseek::logits_from_hidden`] — the
    /// same projection `DeepSeekModel` runs; one copy, zero drift.
    fn compute_logits(&self, hidden: &Tensor, backend: &dyn Backend) -> ModelResult<Tensor> {
        crate::model::deepseek::logits_from_hidden(
            &self.lm_head,
            self.config.vocab_size,
            hidden,
            backend,
        )
    }

    /// Feed tokens through the full stack one at a time, returning the
    /// last token's logits.
    pub fn forward_with_cache(
        &self,
        tokens: &[u32],
        cache: &mut DeepSeekV4Cache,
        backend: &dyn Backend,
    ) -> ModelResult<Tensor> {
        let hidden_normed = self.final_hidden_with_cache(tokens, cache, backend)?;
        self.compute_logits(&hidden_normed, backend)
    }

    /// Feed tokens through the full stack, returning the last token's
    /// post-`output_norm` hidden state. Extends `cache.seq_len`.
    ///
    /// Twin: `DeepSeekModel::final_hidden_with_mla_cache` (deepseek.rs)
    /// runs the same per-token-advance shape with MLA-cache plumbing instead
    /// of HC-stream plumbing — kept as separate copies deliberately, do not
    /// merge; keep the seq_len-advance discipline in sync.
    fn final_hidden_with_cache(
        &self,
        tokens: &[u32],
        cache: &mut DeepSeekV4Cache,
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
        let mult = self
            .config
            .mhc
            .as_ref()
            .ok_or_else(|| ModelError::ConfigError("DeepSeekV4Model requires mhc config".into()))?
            .mult;
        let streams_len = mult
            .checked_mul(self.config.hidden_size)
            .ok_or_else(|| ModelError::ConfigError("V4 streams buffer size overflow".into()))?;
        let mut last_streams = vec![0.0f32; streams_len];
        // Advance one slot per successful token (not `+= tokens.len()` at
        // the end): identical on success, and a mid-batch error leaves the
        // cache consistent up to the last completed token.
        for &token in tokens.iter() {
            let position = cache.seq_len;
            last_streams = self.run_token(token, cache, position, backend)?;
            cache.seq_len += 1;
        }

        let head_vec = self.hc_head.forward(&last_streams)?;
        let head_t = Tensor::from_f32(&head_vec, vec![self.config.hidden_size])?;
        let mut hidden_normed = Tensor::zeros(vec![self.config.hidden_size], DType::F32);
        self.output_norm
            .forward(&head_t, &mut hidden_normed, backend)
            .map_err(ModelError::Backend)?;
        // Corrupt-weight poisoning (NaN/Inf surviving the norm) is caught
        // here, once per forward, before it reaches the LM head.
        if hidden_normed.as_f32()?.iter().any(|v| !v.is_finite()) {
            return Err(ModelError::ConfigError(
                "V4 final hidden state is non-finite (corrupt weights?)".into(),
            ));
        }
        Ok(hidden_normed)
    }

    /// Run one token through every layer at `position`, threading the
    /// token id into the MoE (hash-routed layers index experts by it).
    /// Returns the `[hc_mult * hidden]` output streams.
    fn run_token(
        &self,
        token: u32,
        cache: &mut DeepSeekV4Cache,
        position: usize,
        backend: &dyn Backend,
    ) -> ModelResult<Vec<f32>> {
        let hidden = self.config.hidden_size;
        let mult = self
            .config
            .mhc
            .as_ref()
            .ok_or_else(|| ModelError::ConfigError("DeepSeekV4Model requires mhc config".into()))?
            .mult;
        mult.checked_mul(hidden).ok_or_else(|| {
            ModelError::ConfigError("V4 token streams buffer size overflow".into())
        })?;
        let emb = self.embed_token(token)?;
        let emb_data = emb.as_f32()?;
        let mut streams = emb_data.repeat(mult);
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            // Attention sub-block: mix -> norm -> MLA -> write back.
            let coeffs = layer.hc_attn.coefficients(&streams)?;
            let input = layer.hc_attn.read(&streams, &coeffs)?;
            let input_t = Tensor::from_f32(&input, vec![hidden])?;
            let mut h_norm = Tensor::zeros(vec![hidden], DType::F32);
            layer
                .attn_norm
                .forward(&input_t, &mut h_norm, backend)
                .map_err(ModelError::Backend)?;
            let mut attn_out = Tensor::zeros(vec![hidden], DType::F32);
            layer.mla.forward_decode(
                &h_norm,
                &mut attn_out,
                &mut cache.layers[layer_idx],
                position,
                backend,
            )?;
            streams = layer.hc_attn.write(&streams, attn_out.as_f32()?, &coeffs)?;
            // FFN sub-block: mix -> norm -> MoE (token-aware) -> write back.
            let coeffs = layer.hc_ffn.coefficients(&streams)?;
            let input = layer.hc_ffn.read(&streams, &coeffs)?;
            let input_t = Tensor::from_f32(&input, vec![hidden])?;
            let mut f_norm = Tensor::zeros(vec![hidden], DType::F32);
            layer
                .ffn_norm
                .forward(&input_t, &mut f_norm, backend)
                .map_err(ModelError::Backend)?;
            let moe_out = layer
                .ffn
                .forward_with_token(&f_norm, Some(token), backend)?;
            streams = layer.hc_ffn.write(&streams, moe_out.as_f32()?, &coeffs)?;
        }
        Ok(streams)
    }
}

/// Reinterpret a 2D F32 tensor's shape from GGUF `[in, out]` to PyTorch
/// `[out, in]` row-major WITHOUT moving bytes.
///
/// GGUF stores a torch `[out, in]` row-major matrix as dims `[in, out]`
/// over the identical byte stream (column-major `[in, out]` == row-major
/// `[out, in]` — the same equivalence `split_experts` and every `Linear`
/// rely on: see `vec_mat`'s `W[i,j] at i + j*k`). Transposing here would
/// silently scramble the rows the [`MhcBlock`] reads, so this only
/// re-stamps the shape after checking dtype, rank, and element count.
fn restamp_f32(t: &Tensor, name: &str, rows: usize, cols: usize) -> ModelResult<Tensor> {
    if t.dtype() != DType::F32 {
        return Err(ModelError::ConfigError(format!(
            "{name} must be f32, got {:?}",
            t.dtype()
        )));
    }
    let shape = t.shape();
    if shape.len() != 2 || shape[0] != cols || shape[1] != rows {
        return Err(ModelError::ConfigError(format!(
            "{name} must be GGUF [{cols}, {rows}], got shape {shape:?}"
        )));
    }
    t.reshape(vec![rows, cols])
        .map_err(|e| ModelError::ConfigError(format!("restamp {name}: {e}")))
}

/// Assemble a [`DeepSeekV4Model`] from any [`crate::model::ModelSource`].
///
/// Tensor names are the `deepseek4` GGUF namespace, pinned against the
/// real `unsloth/DeepSeek-V4-Flash-0731-GGUF` UD-Q4_K_XL inventory:
/// `attn_q_a`/`attn_q_b`/`attn_kv`/`attn_sinks`/grouped `attn_output_a/b`,
/// `attn_compressor_*` (+ `indexer.*`/`indexer_compressor_*` on CSA
/// layers), `ffn_gate_inp` (BF16 router) + stacked MXFP4
/// `ffn_{gate,up,down}_exps` + Q8 shared experts (+ `exp_probs_b` on
/// score-routed layers, `ffn_gate_tid2eid` on hash layers), and per-block
/// plus final `hc_*` hyper-connection tensors.
pub fn build_deepseek_v4_model(
    source: &dyn crate::model::ModelSource,
) -> ModelResult<DeepSeekV4Model> {
    let config = source.config().clone();
    if source.architecture() != Architecture::DeepSeekV4 {
        return Err(ModelError::ConfigError(format!(
            "build_deepseek_v4_model needs DeepSeekV4, got {:?}",
            source.architecture()
        )));
    }
    let eps = config.norm_eps;
    let hidden = config.hidden_size;
    let v4 = config.v4_attn.clone().ok_or_else(|| {
        ModelError::MissingMetadata("deepseek4 compress schedule (v4_attn) is required".into())
    })?;
    let mhc_cfg = config.mhc.clone().ok_or_else(|| {
        ModelError::MissingMetadata("deepseek4 hyper_connection (mhc) is required".into())
    })?;
    // Builder-scoped anti-absurdity caps (generous headroom over real
    // values: hidden 4096, mult 4): a crafted file must not reach the
    // unchecked allocations below. Shared-key loader caps are deliberately
    // NOT added (blast radius); these fire only on the V4 build path.
    if config.max_seq_len > 1usize << 24 {
        return Err(ModelError::InvalidMetadata {
            key: "deepseek4.context_length".into(),
            message: format!(
                "max_seq_len {} exceeds V4 builder cap {}",
                config.max_seq_len,
                1usize << 24
            ),
        });
    }
    if hidden > 65536 {
        return Err(ModelError::InvalidMetadata {
            key: "deepseek4.embedding_length".into(),
            message: format!("hidden_size {hidden} exceeds V4 builder cap 65536"),
        });
    }
    if mhc_cfg.mult > 64 {
        return Err(ModelError::InvalidMetadata {
            key: "deepseek4.hyper_connection.count".into(),
            message: format!("mhc mult {} exceeds V4 builder cap 64", mhc_cfg.mult),
        });
    }
    if v4.o_groups > 128 {
        return Err(ModelError::InvalidMetadata {
            key: "deepseek4.attention.output_group_count".into(),
            message: format!("o_groups {} exceeds V4 builder cap 128", v4.o_groups),
        });
    }
    if v4.o_lora_rank > 8192 {
        return Err(ModelError::InvalidMetadata {
            key: "deepseek4.attention.output_lora_rank".into(),
            message: format!("o_lora_rank {} exceeds V4 builder cap 8192", v4.o_lora_rank),
        });
    }
    if v4.compress_ratios.len() < config.num_layers {
        return Err(ModelError::ConfigError(format!(
            "v4 compress schedule len {} < num_layers {}",
            v4.compress_ratios.len(),
            config.num_layers
        )));
    }
    // The shared-KV dim is square: key and value lengths must both equal
    // the per-head dim the layer attends over.
    let head_dim = config
        .mla
        .qk_nope_head_dim
        .checked_add(config.mla.qk_rope_head_dim)
        .ok_or_else(|| ModelError::ConfigError("V4 head dim overflow".into()))?;
    if config.key_length != head_dim || config.value_length != head_dim {
        return Err(ModelError::ConfigError(format!(
            "V4 needs key_length == value_length == head_dim {head_dim}, got {} and {}",
            config.key_length, config.value_length
        )));
    }

    let token_embd = tensor_to_f32(source.load_tensor("token_embd.weight")?)?;

    let rc = &config.rope_config;
    let dense_rope = MlaV4RopeParams {
        freq_base: rc.freq_base,
        factor: 1.0,
        orig_ctx: 0.0,
        beta_fast: rc.yarn_beta_fast,
        beta_slow: rc.yarn_beta_slow,
    };
    let compress_rope = MlaV4RopeParams {
        freq_base: v4.compress_rope_base,
        factor: rc.freq_scale,
        orig_ctx: rc.original_max_position_embeddings as f32,
        beta_fast: rc.yarn_beta_fast,
        beta_slow: rc.yarn_beta_slow,
    };
    // Compressor/indexer rope table (compress theta + YaRN), shared by
    // the main and indexer compressors on this layer.
    let compress_table = |rope_dim: usize| -> ModelResult<Vec<f32>> {
        if rope_dim % 2 == 1 {
            return Err(ModelError::ConfigError(format!(
                "V4 rope_dim {rope_dim} must be even"
            )));
        }
        let yarn = YarnParams {
            freq_base: compress_rope.freq_base,
            factor: compress_rope.factor,
            original_max_position_embeddings: compress_rope.orig_ctx,
            beta_fast: compress_rope.beta_fast,
            beta_slow: compress_rope.beta_slow,
            mscale: 1.0,
            mscale_all_dim: 1.0,
        };
        Ok(build_yarn_inv_freq(rope_dim, &yarn))
    };

    let mut layers = Vec::with_capacity(config.num_layers);
    for layer_idx in 0..config.num_layers {
        layers.push(build_v4_layer(
            source,
            layer_idx,
            &config,
            &v4,
            mhc_cfg.clone(),
            head_dim,
            dense_rope,
            compress_rope,
            &compress_table,
        )?);
    }

    let output_norm = RMSNorm::new(source.load_tensor("output_norm.weight")?, eps)?;
    let lm_head = Linear::new(source.load_tensor("output.weight")?, None)?;
    // Final head projection rides GGUF `[in, out]`; the head takes
    // PyTorch rows over the same bytes.
    let flat_len = mhc_cfg
        .mult
        .checked_mul(hidden)
        .ok_or_else(|| ModelError::ConfigError("V4 hc flat len overflow".into()))?;
    let hc_head = MhcHead::new(
        restamp_f32(
            &source.load_tensor("output_hc_fn.weight")?,
            "output_hc_fn",
            mhc_cfg.mult,
            flat_len,
        )?,
        &source.load_tensor("output_hc_base.weight")?,
        &source.load_tensor("output_hc_scale.weight")?,
        mhc_cfg.mult,
        hidden,
        mhc_cfg.eps,
    )?;

    Ok(DeepSeekV4Model {
        config,
        architecture: Architecture::DeepSeekV4,
        token_embd,
        layers,
        output_norm,
        lm_head,
        hc_head,
    })
}

/// Load a per-layer RMSNorm (`blk.{i}.{name}`).
fn load_v4_norm(
    source: &dyn crate::model::ModelSource,
    p: &str,
    eps: f32,
    name: &str,
) -> ModelResult<RMSNorm> {
    RMSNorm::new(source.load_tensor(&format!("{p}.{name}"))?, eps)
}

/// Load a per-layer bias-free Linear (`blk.{i}.{name}`).
fn load_v4_linear(
    source: &dyn crate::model::ModelSource,
    p: &str,
    name: &str,
) -> ModelResult<Linear> {
    Linear::new(source.load_tensor(&format!("{p}.{name}"))?, None)
}

/// Build one V4 layer: norms, MLA (+ compressor/indexer per schedule),
/// MoE (hash- or score-routed per tensor presence), HC mixers.
// `too_many_arguments` allowed: single call site taking one loaded-weight
// bundle (9 params); folding into a struct buys nothing. Do NOT add a 10th
// param — fold into a params struct instead.
#[allow(clippy::too_many_arguments)]
fn build_v4_layer(
    source: &dyn crate::model::ModelSource,
    layer_idx: usize,
    config: &ModelConfig,
    v4: &crate::model::V4AttnConfig,
    mhc_cfg: crate::model::MhcConfig,
    head_dim: usize,
    dense_rope: MlaV4RopeParams,
    compress_rope: MlaV4RopeParams,
    compress_table: &dyn Fn(usize) -> ModelResult<Vec<f32>>,
) -> ModelResult<DeepSeekV4Layer> {
    let eps = config.norm_eps;
    let hidden = config.hidden_size;
    let p = format!("blk.{layer_idx}");

    let attn_norm = load_v4_norm(source, &p, eps, "attn_norm.weight")?;
    let ffn_norm = load_v4_norm(source, &p, eps, "ffn_norm.weight")?;
    let mla = build_v4_mla(
        source,
        &p,
        config,
        v4,
        head_dim,
        dense_rope,
        compress_rope,
        compress_table,
        layer_idx,
    )?;
    let ffn = build_v4_moe(source, &p, config, layer_idx)?;
    let (hc_attn, hc_ffn) = build_v4_hc(source, &p, mhc_cfg, hidden)?;

    Ok(DeepSeekV4Layer {
        attn_norm,
        mla,
        ffn_norm,
        ffn,
        hc_attn,
        hc_ffn,
    })
}

/// Build one V4 MLA block: Q/KV/O projections plus the compressor and
/// indexer the layer's schedule entry requires (dense layers get
/// neither).
// `too_many_arguments` allowed: single call site, one loaded-weight
// bundle; no 10th param without a struct fold.
#[allow(clippy::too_many_arguments)]
fn build_v4_mla(
    source: &dyn crate::model::ModelSource,
    p: &str,
    config: &ModelConfig,
    v4: &crate::model::V4AttnConfig,
    head_dim: usize,
    dense_rope: MlaV4RopeParams,
    compress_rope: MlaV4RopeParams,
    compress_table: &dyn Fn(usize) -> ModelResult<Vec<f32>>,
    layer_idx: usize,
) -> ModelResult<MlaV4Layer> {
    let eps = config.norm_eps;
    let hidden = config.hidden_size;
    let num_heads = config.num_heads;

    let ratio = v4.compress_ratios[layer_idx] as usize;
    let q_lora_rank = config.mla.q_lora_rank.ok_or_else(|| {
        ModelError::MissingMetadata(format!("{p}: V4 needs attention.q_lora_rank"))
    })?;
    let mla_cfg = MlaV4Config {
        num_heads,
        q_lora_rank,
        qk_nope_head_dim: config.mla.qk_nope_head_dim,
        qk_rope_head_dim: config.mla.qk_rope_head_dim,
        head_dim,
        o_groups: v4.o_groups,
        o_lora_rank: v4.o_lora_rank,
        window_size: config.sliding_window,
        norm_eps: eps,
        compress_ratio: v4.compress_ratios[layer_idx],
        indexer: if ratio == 4 {
            Some(MlaV4IndexerConfig {
                n_heads: v4.index_n_heads,
                head_dim: v4.index_head_dim,
                top_k: v4.index_top_k,
            })
        } else {
            None
        },
        dense_rope,
        compress_rope,
    };
    let sinks = source
        .load_tensor(&format!("{p}.attn_sinks.weight"))?
        .as_f32()
        .map_err(ModelError::Tensor)?
        .to_vec();

    let compressor = if ratio != 0 {
        let table = compress_table(config.mla.qk_rope_head_dim)?;
        Some(Dsv4Compressor::new(
            ratio,
            head_dim,
            config.mla.qk_rope_head_dim,
            hidden,
            load_v4_linear(source, p, "attn_compressor_kv.weight")?,
            load_v4_linear(source, p, "attn_compressor_gate.weight")?,
            source.load_tensor(&format!("{p}.attn_compressor_ape.weight"))?,
            load_v4_norm(source, p, eps, "attn_compressor_norm.weight")?,
            table,
        )?)
    } else {
        None
    };
    let indexer = if ratio == 4 {
        let table = compress_table(config.mla.qk_rope_head_dim)?;
        let icomp = Dsv4Compressor::new(
            ratio,
            v4.index_head_dim,
            config.mla.qk_rope_head_dim,
            hidden,
            load_v4_linear(source, p, "indexer_compressor_kv.weight")?,
            load_v4_linear(source, p, "indexer_compressor_gate.weight")?,
            source.load_tensor(&format!("{p}.indexer_compressor_ape.weight"))?,
            load_v4_norm(source, p, eps, "indexer_compressor_norm.weight")?,
            table.clone(),
        )?;
        Some(Dsv4Indexer::new(
            v4.index_n_heads,
            q_lora_rank,
            v4.index_top_k,
            hidden,
            load_v4_linear(source, p, "indexer.attn_q_b.weight")?,
            load_v4_linear(source, p, "indexer.proj.weight")?,
            icomp,
            table,
        )?)
    } else {
        None
    };
    let mla = MlaV4Layer::new(
        mla_cfg,
        load_v4_linear(source, p, "attn_q_a.weight")?,
        load_v4_norm(source, p, eps, "attn_q_a_norm.weight")?,
        load_v4_linear(source, p, "attn_q_b.weight")?,
        load_v4_linear(source, p, "attn_kv.weight")?,
        load_v4_norm(source, p, eps, "attn_kv_a_norm.weight")?,
        source.load_tensor(&format!("{p}.attn_output_a.weight"))?,
        load_v4_linear(source, p, "attn_output_b.weight")?,
        sinks,
        compressor,
        indexer,
    )?;
    Ok(mla)
}

/// Build one V4 MoE block: router plus routed experts (hash table on the
/// first layers, bias elsewhere — `DeepSeekMoeLayer::new` refuses a layer
/// with neither) and the always-on shared expert.
fn build_v4_moe(
    source: &dyn crate::model::ModelSource,
    p: &str,
    config: &ModelConfig,
    layer_idx: usize,
) -> ModelResult<DeepSeekMoeLayer> {
    let hidden = config.hidden_size;
    let n_exp = config.num_experts;
    let router = tensor_to_f32(source.load_tensor(&format!("{p}.ffn_gate_inp.weight"))?)?
        .reshape(vec![n_exp, hidden])?;
    let routing_bias = source.try_load_tensor(&format!("{p}.exp_probs_b.bias"))?;
    let hash_routing = source.try_load_tensor(&format!("{p}.ffn_gate_tid2eid.weight"))?;
    let swiglu_routed = config
        .swiglu_clamp
        .limit_for(layer_idx, crate::model::ExpertFamily::Routed);
    let swiglu_shared = config
        .swiglu_clamp
        .limit_for(layer_idx, crate::model::ExpertFamily::Shared);
    let store = source.expert_store();
    let streaming = source.streaming_config().enabled && store.is_some();
    let routed = if streaming {
        let store = store.unwrap();
        crate::model::streaming::register_streamed_layer(
            source,
            store,
            layer_idx,
            p,
            n_exp,
            crate::model::streaming::ExpertKnobs {
                use_gelu: false,
                swiglu_limit: swiglu_routed,
            },
            crate::model::streaming::FusedLayoutConvention::EitherAxis,
            |s, e| s.expert_slice_major(e, n_exp),
        )?
    } else {
        let gate_b = source.load_tensor(&format!("{p}.ffn_gate_exps.weight"))?;
        let up_b = source.load_tensor(&format!("{p}.ffn_up_exps.weight"))?;
        let down_b = source.load_tensor(&format!("{p}.ffn_down_exps.weight"))?;
        if let Some(mismatch) =
            crate::model::moe::check_fused_expert_count_either_axis(gate_b.shape(), n_exp)
        {
            return Err(ModelError::ConfigError(format!(
                "V4 MoE layer {layer_idx}: expert count mismatch — fused tensor shape {:?} agrees with neither axis for {n_exp} experts (encoded count {})",
                gate_b.shape(),
                mismatch.encoded
            )));
        }
        let gates = split_experts(&gate_b, n_exp, hidden, &format!("{p}.ffn_gate_exps"))?;
        let ups = split_experts(&up_b, n_exp, hidden, &format!("{p}.ffn_up_exps"))?;
        let e_inter = gates
            .first()
            .map(|t| t.shape()[1])
            .ok_or_else(|| ModelError::ConfigError("V4 MoE layer with 0 experts".into()))?;
        let downs = split_experts(&down_b, n_exp, e_inter, &format!("{p}.ffn_down_exps"))?;
        let experts: Vec<MoeExpert> = gates
            .into_iter()
            .zip(ups)
            .zip(downs)
            .map(|((g, u), d)| MoeExpert {
                gate_proj: g,
                up_proj: u,
                down_proj: d,
                use_gelu: false,
                swiglu_limit: swiglu_routed,
            })
            .collect();
        crate::model::moe::ExpertBank::Resident(experts)
    };
    let shared = if config.deepseek_moe.n_shared_experts > 0 {
        vec![MoeExpert {
            gate_proj: source.load_tensor(&format!("{p}.ffn_gate_shexp.weight"))?,
            up_proj: source.load_tensor(&format!("{p}.ffn_up_shexp.weight"))?,
            down_proj: source.load_tensor(&format!("{p}.ffn_down_shexp.weight"))?,
            use_gelu: false,
            swiglu_limit: swiglu_shared,
        }]
    } else {
        Vec::new()
    };
    let ffn = DeepSeekMoeLayer::new(
        config.deepseek_moe.clone(),
        hidden,
        n_exp,
        config.num_experts_per_token,
        router,
        routing_bias,
        hash_routing,
        routed,
        shared,
    )?;
    Ok(ffn)
}

/// Build one V4 layer's hyper-connection mixer pair. Both blocks ride
/// GGUF `[in, out]`; the block takes PyTorch rows over the same bytes.
fn build_v4_hc(
    source: &dyn crate::model::ModelSource,
    p: &str,
    mhc_cfg: crate::model::MhcConfig,
    hidden: usize,
) -> ModelResult<(MhcBlock, MhcBlock)> {
    let hc_total = mhc_cfg
        .mult
        .checked_mul(mhc_cfg.mult)
        .and_then(|sq| sq.checked_add(mhc_cfg.mult.checked_mul(2)?))
        .ok_or_else(|| ModelError::ConfigError("V4 hc total rows overflow".into()))?;
    let hc_flat = mhc_cfg
        .mult
        .checked_mul(hidden)
        .ok_or_else(|| ModelError::ConfigError("V4 hc flat len overflow".into()))?;
    let hc_attn = MhcBlock::new(
        restamp_f32(
            &source.load_tensor(&format!("{p}.hc_attn_fn.weight"))?,
            "hc_attn_fn",
            hc_total,
            hc_flat,
        )?,
        &source.load_tensor(&format!("{p}.hc_attn_base.weight"))?,
        &source.load_tensor(&format!("{p}.hc_attn_scale.weight"))?,
        mhc_cfg.clone(),
        hidden,
    )?;
    let hc_ffn = MhcBlock::new(
        restamp_f32(
            &source.load_tensor(&format!("{p}.hc_ffn_fn.weight"))?,
            "hc_ffn_fn",
            hc_total,
            hc_flat,
        )?,
        &source.load_tensor(&format!("{p}.hc_ffn_base.weight"))?,
        &source.load_tensor(&format!("{p}.hc_ffn_scale.weight"))?,
        mhc_cfg,
        hidden,
    )?;
    Ok((hc_attn, hc_ffn))
}

/// Synthetic V4 GGUFs shared by this module's tests and the fused CUDA
/// engine's tests (`backend::cuda::v4_gpu`).
#[cfg(test)]
pub(crate) mod test_fixtures {
    use crate::gguf::{GgmlType, GgufBuilder, MetadataValue, TensorToWrite};

    fn varied(n: usize, seed: usize) -> Vec<f32> {
        (0..n)
            .map(|i| (((i + seed * 7919).wrapping_mul(2654435761) % 2000) as f32) / 1000.0 - 1.0)
            .collect()
    }

    /// `numel` MXFP4 elements: unit-scale blocks (`e = 127`) of varied
    /// nibbles, so values span the E2M1 codebook without blowing up.
    fn mxfp4_bytes(numel: usize, seed: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(numel / 32 * 17);
        for b in 0..numel / 32 {
            out.push(127u8);
            for i in 0..16 {
                out.push(((b * 31 + i * 7 + seed * 13) % 251) as u8);
            }
        }
        out
    }

    /// 2-layer dense-schedule V4 GGUF with MXFP4 routed experts (the dtype
    /// the fused engine streams): hidden 32, 2 heads, q_lora 4, head_dim 4,
    /// 1 output group, 4 experts top-2 with FFN 32, 1 F32 shared expert,
    /// vocab 32, hc_mult 2.
    pub(crate) fn write_tiny_v4_mxfp4_gguf(path: &std::path::Path) {
        const H: u64 = 32;
        const FFN: u64 = 32;
        const HC: u64 = 2;
        let u = MetadataValue::Uint32;
        let mut b = GgufBuilder::new()
            .version(3)
            .architecture("deepseek4")
            .metadata("deepseek4.vocab_size", u(32))
            .metadata("deepseek4.embedding_length", u(H as u32))
            .metadata("deepseek4.block_count", u(2))
            .metadata("deepseek4.context_length", u(64))
            .metadata(
                "deepseek4.attention.layer_norm_rms_epsilon",
                MetadataValue::Float32(1e-6),
            )
            .metadata("deepseek4.attention.head_count", u(2))
            .metadata("deepseek4.attention.key_length", u(4))
            .metadata("deepseek4.attention.value_length", u(4))
            .metadata("deepseek4.attention.q_lora_rank", u(4))
            .metadata("deepseek4.attention.sliding_window", u(4))
            .metadata("deepseek4.rope.dimension_count", u(2))
            .metadata("deepseek4.expert_count", u(4))
            .metadata("deepseek4.expert_used_count", u(2))
            .metadata("deepseek4.expert_gating_func", u(4))
            .metadata("deepseek4.expert_feed_forward_length", u(FFN as u32))
            .metadata("deepseek4.expert_shared_count", u(1))
            .metadata("deepseek4.expert_weights_norm", MetadataValue::Bool(true))
            .metadata(
                "deepseek4.attention.compress_ratios",
                MetadataValue::Array(crate::gguf::MetadataArray {
                    values: vec![u(0), u(0)],
                }),
            )
            .metadata("deepseek4.attention.output_group_count", u(1))
            .metadata("deepseek4.attention.output_lora_rank", u(2))
            .metadata("deepseek4.hyper_connection.count", u(HC as u32))
            .metadata("deepseek4.hyper_connection.sinkhorn_iterations", u(20))
            .metadata(
                "deepseek4.hyper_connection.epsilon",
                MetadataValue::Float32(1e-6),
            );
        let mix = (2 + HC) * HC;
        let mut f32s: Vec<(String, Vec<u64>)> = vec![
            ("token_embd.weight".into(), vec![H, 32]),
            ("output_norm.weight".into(), vec![H]),
            ("output.weight".into(), vec![H, 32]),
            ("output_hc_fn.weight".into(), vec![HC * H, HC]),
            ("output_hc_base.weight".into(), vec![HC]),
        ];
        let mut mxfp4: Vec<(String, Vec<u64>)> = Vec::new();
        for layer in 0..2 {
            let t = |n: &str| format!("blk.{layer}.{n}");
            f32s.extend([
                (t("attn_norm.weight"), vec![H]),
                (t("attn_q_a.weight"), vec![H, 4]),
                (t("attn_q_a_norm.weight"), vec![4]),
                (t("attn_q_b.weight"), vec![4, 8]),
                (t("attn_kv.weight"), vec![H, 4]),
                (t("attn_kv_a_norm.weight"), vec![4]),
                (t("attn_sinks.weight"), vec![2]),
                (t("attn_output_a.weight"), vec![8, 2]),
                (t("attn_output_b.weight"), vec![2, H]),
                (t("ffn_norm.weight"), vec![H]),
                (t("ffn_gate_inp.weight"), vec![H, 4]),
                (t("exp_probs_b.bias"), vec![4]),
                (t("ffn_gate_shexp.weight"), vec![H, FFN]),
                (t("ffn_up_shexp.weight"), vec![H, FFN]),
                (t("ffn_down_shexp.weight"), vec![FFN, H]),
                (t("hc_attn_fn.weight"), vec![HC * H, mix]),
                (t("hc_attn_base.weight"), vec![mix]),
                (t("hc_attn_scale.weight"), vec![3]),
                (t("hc_ffn_fn.weight"), vec![HC * H, mix]),
                (t("hc_ffn_base.weight"), vec![mix]),
                (t("hc_ffn_scale.weight"), vec![3]),
            ]);
            mxfp4.extend([
                (t("ffn_gate_exps.weight"), vec![H, FFN, 4]),
                (t("ffn_up_exps.weight"), vec![H, FFN, 4]),
                (t("ffn_down_exps.weight"), vec![FFN, H, 4]),
            ]);
        }
        for (i, (name, dims)) in f32s.iter().enumerate() {
            let n: u64 = dims.iter().product();
            let mut vals = varied(n as usize, i);
            if name.ends_with("hc_scale.weight") {
                vals = vec![1.0; n as usize];
            }
            let bytes = vals.iter().flat_map(|x| x.to_le_bytes()).collect();
            b = b.tensor(TensorToWrite::new(name, dims.clone(), GgmlType::F32, bytes));
        }
        b = b.tensor(TensorToWrite::new(
            "output_hc_scale.weight",
            vec![1],
            GgmlType::F32,
            1.0f32.to_le_bytes().to_vec(),
        ));
        for (i, (name, dims)) in mxfp4.iter().enumerate() {
            let n: u64 = dims.iter().product();
            b = b.tensor(TensorToWrite::new(
                name,
                dims.clone(),
                GgmlType::MXFP4,
                mxfp4_bytes(n as usize, i),
            ));
        }
        b.write_to_file(path).unwrap();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::cpu::CpuBackend;
    use crate::gguf::{GgmlType, GgufBuilder, MetadataValue, TensorToWrite};
    use crate::model::loader::ModelLoader;

    /// Deterministic pseudo-random nonzero-ish values for synthetic weights.
    fn varied(n: usize) -> Vec<f32> {
        (0..n)
            .map(|i| ((i.wrapping_mul(2654435761) % 2000) as f32) / 1000.0 - 1.0)
            .collect()
    }

    fn f32_bytes(v: &[f32]) -> Vec<u8> {
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    /// Minimal 2-layer dense-schedule V4 GGUF: hidden 8, 2 heads,
    /// q_lora 4, head_dim 4, 1 group, 4 experts top-2, vocab 32, hc_mult 2.
    /// All F32; every tensor the builder loads is present.
    fn tiny_v4_gguf(path: &std::path::Path) {
        tiny_v4_gguf_inner(path, false, false);
    }

    /// `bad_moe`: write `blk.0.ffn_gate_exps` encoding 5 experts against a
    /// config claiming 4, so the fused-count check rejects the file naming
    /// the expert count mismatch (the router reshape still passes).
    fn tiny_v4_gguf_bad_moe(path: &std::path::Path) {
        tiny_v4_gguf_inner(path, false, true);
    }

    /// `swap_hc_attn`: write `blk.0.hc_attn_fn` in already-torch-order dims
    /// (`[rows, cols]` instead of GGUF `[cols, rows]`) so `restamp_f32`
    /// rejects the file naming that tensor.
    fn tiny_v4_gguf_inner(path: &std::path::Path, swap_hc_attn: bool, bad_moe: bool) {
        let mut b = GgufBuilder::new()
            .version(3)
            .architecture("deepseek4")
            .metadata("deepseek4.vocab_size", MetadataValue::Uint32(32))
            .metadata("deepseek4.embedding_length", MetadataValue::Uint32(8))
            .metadata("deepseek4.block_count", MetadataValue::Uint32(2))
            .metadata("deepseek4.context_length", MetadataValue::Uint32(64))
            .metadata(
                "deepseek4.attention.layer_norm_rms_epsilon",
                MetadataValue::Float32(1e-6),
            )
            .metadata("deepseek4.attention.head_count", MetadataValue::Uint32(2))
            .metadata("deepseek4.attention.key_length", MetadataValue::Uint32(4))
            .metadata("deepseek4.attention.value_length", MetadataValue::Uint32(4))
            .metadata("deepseek4.attention.q_lora_rank", MetadataValue::Uint32(4))
            .metadata(
                "deepseek4.attention.sliding_window",
                MetadataValue::Uint32(4),
            )
            .metadata("deepseek4.rope.dimension_count", MetadataValue::Uint32(2))
            .metadata("deepseek4.expert_count", MetadataValue::Uint32(4))
            .metadata("deepseek4.expert_used_count", MetadataValue::Uint32(2))
            .metadata("deepseek4.expert_gating_func", MetadataValue::Uint32(4))
            .metadata(
                "deepseek4.expert_feed_forward_length",
                MetadataValue::Uint32(8),
            )
            .metadata("deepseek4.expert_shared_count", MetadataValue::Uint32(1))
            .metadata("deepseek4.expert_weights_norm", MetadataValue::Bool(true))
            .metadata(
                "deepseek4.attention.compress_ratios",
                MetadataValue::Array(crate::gguf::MetadataArray {
                    values: vec![MetadataValue::Uint32(0), MetadataValue::Uint32(0)],
                }),
            )
            .metadata(
                "deepseek4.attention.output_group_count",
                MetadataValue::Uint32(1),
            )
            .metadata(
                "deepseek4.attention.output_lora_rank",
                MetadataValue::Uint32(2),
            )
            .metadata("deepseek4.hyper_connection.count", MetadataValue::Uint32(2))
            .metadata(
                "deepseek4.hyper_connection.sinkhorn_iterations",
                MetadataValue::Uint32(20),
            )
            .metadata(
                "deepseek4.hyper_connection.epsilon",
                MetadataValue::Float32(1e-6),
            );
        // (name, GGUF dims, values)
        let mut owned: Vec<(String, Vec<u64>, Vec<f32>)> = vec![
            ("token_embd.weight".to_string(), vec![8, 32], varied(8 * 32)),
            ("output_norm.weight".to_string(), vec![8], varied(8)),
            ("output.weight".to_string(), vec![8, 32], varied(8 * 32)),
            ("output_hc_fn.weight".to_string(), vec![16, 2], varied(32)),
            ("output_hc_base.weight".to_string(), vec![2], varied(2)),
            ("output_hc_scale.weight".to_string(), vec![1], vec![1.0]),
        ];
        for layer in 0..2 {
            let p = format!("blk.{layer}");
            let t = |n: &str| format!("{p}.{n}");
            owned.extend([
                (t("attn_norm.weight"), vec![8], varied(8)),
                (t("attn_q_a.weight"), vec![8, 4], varied(32)),
                (t("attn_q_a_norm.weight"), vec![4], varied(4)),
                (t("attn_q_b.weight"), vec![4, 8], varied(32)),
                (t("attn_kv.weight"), vec![8, 4], varied(32)),
                (t("attn_kv_a_norm.weight"), vec![4], varied(4)),
                (t("attn_sinks.weight"), vec![2], varied(2)),
                (t("attn_output_a.weight"), vec![8, 2], varied(16)),
                (t("attn_output_b.weight"), vec![2, 8], varied(16)),
                (t("ffn_norm.weight"), vec![8], varied(8)),
                (t("ffn_gate_inp.weight"), vec![8, 4], varied(32)),
                (t("exp_probs_b.bias"), vec![4], varied(4)),
                (t("ffn_gate_exps.weight"), vec![8, 8, 4], varied(256)),
                (t("ffn_up_exps.weight"), vec![8, 8, 4], varied(256)),
                (t("ffn_down_exps.weight"), vec![8, 8, 4], varied(256)),
                (t("ffn_gate_shexp.weight"), vec![8, 8], varied(64)),
                (t("ffn_up_shexp.weight"), vec![8, 8], varied(64)),
                (t("ffn_down_shexp.weight"), vec![8, 8], varied(64)),
                (t("hc_attn_fn.weight"), vec![16, 8], varied(128)),
                (t("hc_attn_base.weight"), vec![8], varied(8)),
                (t("hc_attn_scale.weight"), vec![3], varied(3)),
                (t("hc_ffn_fn.weight"), vec![16, 8], varied(128)),
                (t("hc_ffn_base.weight"), vec![8], varied(8)),
                (t("hc_ffn_scale.weight"), vec![3], varied(3)),
            ]);
        }
        if swap_hc_attn {
            // Already-torch-order dims: restamp must reject the file naming
            // this tensor (element count is unchanged, so the GGUF write
            // itself stays valid).
            for (name, dims, _) in owned.iter_mut() {
                if name == "blk.0.hc_attn_fn.weight" {
                    assert_eq!(*dims, vec![16, 8]);
                    *dims = vec![8, 16];
                }
            }
        }
        if bad_moe {
            // 5 encoded experts vs 4 configured: the fused-count check
            // fires (element count changes, so values are regenerated).
            for (name, dims, values) in owned.iter_mut() {
                if name == "blk.0.ffn_gate_exps.weight" {
                    assert_eq!(*dims, vec![8, 8, 4]);
                    *dims = vec![8, 8, 5];
                    *values = varied(8 * 8 * 5);
                }
            }
        }
        for (name, dims, values) in &owned {
            let bytes = f32_bytes(values);
            b = b.tensor(TensorToWrite::new(name, dims.clone(), GgmlType::F32, bytes));
        }
        b.write_to_file(path).unwrap();
    }

    /// The MXFP4-expert fixture loads and runs on the CPU (and can be
    /// streamed), so the fused CUDA engine's streaming tests have a valid
    /// model under them.
    #[test]
    fn mxfp4_fixture_runs_resident_and_streamed() {
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("v4mx.gguf");
        test_fixtures::write_tiny_v4_mxfp4_gguf(&path);
        let mut outs = Vec::new();
        for streamed in [false, true] {
            let mut loader = ModelLoader::load(&path).unwrap();
            if streamed {
                loader.set_streaming(crate::model::streaming::StreamingConfig {
                    enabled: true,
                    budget_bytes: Some(1 << 20),
                    ..Default::default()
                });
            }
            let model = build_deepseek_v4_model(&loader).unwrap();
            let mut ctx = model.create_context(Arc::new(CpuBackend::new()));
            let l = model.forward(&[1, 2, 3], &mut ctx).unwrap();
            let l = l.as_f32().unwrap().to_vec();
            assert!(l.iter().all(|v| v.is_finite()) && l.iter().any(|v| *v != 0.0));
            outs.push(l);
        }
        assert_eq!(outs[0], outs[1], "streamed CPU forward matches resident");
    }

    /// Full stack loads from a synthetic GGUF and produces finite logits;
    /// state extends across calls; reset restarts the sequence.
    #[test]
    fn tiny_model_forward_is_finite_and_stateful() {
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("v4tiny.gguf");
        tiny_v4_gguf(&path);

        let loader = ModelLoader::load(&path).unwrap();
        assert_eq!(loader.architecture(), Architecture::DeepSeekV4);
        let model = build_deepseek_v4_model(&loader).unwrap();
        assert_eq!(model.layers.len(), 2);

        let backend = Arc::new(CpuBackend::new());
        let mut ctx = model.create_context(backend);
        assert!(ctx.mla_v4_cache.is_some());

        let logits = model.forward(&[1, 2, 3], &mut ctx).unwrap();
        assert_eq!(logits.shape(), vec![32]);
        let l = logits.as_f32().unwrap();
        assert!(l.iter().all(|v| v.is_finite()), "logits must be finite");
        assert!(l.iter().any(|v| *v != 0.0), "logits must not be all zero");
        assert_eq!(ctx.position, 3);

        // Continuation extends the same sequence (new tokens attend the
        // cached prefix).
        let logits2 = model.forward(&[4, 5], &mut ctx).unwrap();
        assert!(logits2.as_f32().unwrap().iter().all(|v| v.is_finite()));
        assert_eq!(ctx.position, 5);

        // Hidden states expose the pre-head embedding.
        let h = model.hidden_states(&[6], &mut ctx).unwrap();
        assert_eq!(h.shape(), vec![8]);
        assert!(h.as_f32().unwrap().iter().all(|v| v.is_finite()));

        // Reset restarts the sequence; the cache behaves like fresh.
        ctx.reset();
        assert_eq!(ctx.position, 0);
        let logits3 = model.forward(&[1, 2, 3], &mut ctx).unwrap();
        let l3 = logits3.as_f32().unwrap();
        for (i, (&a, &b)) in l.iter().zip(l3.iter()).enumerate() {
            assert!(
                (a - b).abs() < 1e-5,
                "dim {i}: reset must reproduce ({a} vs {b})"
            );
        }
    }

    /// GGUF `[in, out]` bytes already are torch `[out, in]` rows
    /// (column-major `[in, out]` == row-major `[out, in]`): restamping
    /// must move no bytes. Distinct values per element, so a transpose
    /// (which would silently scramble every HC mix) fails the comparison.
    #[test]
    fn restamp_keeps_bytes_row_major() {
        let t = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![3, 2]).unwrap();
        let r = restamp_f32(&t, "x", 2, 3).unwrap();
        assert_eq!(r.shape(), vec![2, 3]);
        assert_eq!(r.as_f32().unwrap(), &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        // Wrong GGUF dims or dtype rejected by name, not reshaped.
        assert!(restamp_f32(&t, "x", 3, 2).is_err());
        let q = Tensor::zeros(vec![4], DType::F16);
        assert!(restamp_f32(&q, "x", 2, 2).is_err());
    }

    /// Context overflow is a clean error, not an OOB cache write.
    #[test]
    fn tiny_model_rejects_overflow() {
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("v4tiny.gguf");
        tiny_v4_gguf(&path);

        let loader = ModelLoader::load(&path).unwrap();
        let model = build_deepseek_v4_model(&loader).unwrap();
        let backend = Arc::new(CpuBackend::new());
        let mut ctx = model.create_context(backend);
        let err = model.forward(&[0; 65], &mut ctx).unwrap_err();
        assert!(
            matches!(err, ModelError::ContextLengthExceeded { .. }),
            "got: {err}"
        );
    }

    /// Fresh load of the tiny fixture; the returned dir must stay alive
    /// (the loader mmaps the file).
    fn tiny_loader() -> (tempfile::TempDir, ModelLoader) {
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("v4tiny.gguf");
        tiny_v4_gguf(&path);
        let loader = ModelLoader::load(&path).unwrap();
        (dir, loader)
    }

    /// Builder refuses a non-V4 architecture before touching any tensor.
    #[test]
    fn builder_rejects_non_v4_architecture() {
        use crate::model::ModelSource;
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
        let err = build_deepseek_v4_model(&src).unwrap_err();
        assert!(matches!(err, ModelError::ConfigError(_)), "got: {err}");
        assert!(err.to_string().contains("DeepSeekV4"), "got: {err}");
    }

    /// Missing compress schedule / hyper-connection config are named errors.
    #[test]
    fn builder_rejects_missing_schedule_configs() {
        let (_dir, mut loader) = tiny_loader();
        loader.config_mut().v4_attn = None;
        let err = build_deepseek_v4_model(&loader).unwrap_err();
        assert!(matches!(err, ModelError::MissingMetadata(_)), "got: {err}");
        assert!(err.to_string().contains("v4_attn"), "got: {err}");

        let (_dir, mut loader) = tiny_loader();
        loader.config_mut().mhc = None;
        let err = build_deepseek_v4_model(&loader).unwrap_err();
        assert!(matches!(err, ModelError::MissingMetadata(_)), "got: {err}");
        assert!(err.to_string().contains("mhc"), "got: {err}");
    }

    /// Short compress schedule and key/value-vs-head-dim mismatch are named.
    #[test]
    fn builder_rejects_bad_geometry() {
        let (_dir, mut loader) = tiny_loader();
        loader
            .config_mut()
            .v4_attn
            .as_mut()
            .unwrap()
            .compress_ratios
            .truncate(1);
        let err = build_deepseek_v4_model(&loader).unwrap_err();
        assert!(matches!(err, ModelError::ConfigError(_)), "got: {err}");
        assert!(err.to_string().contains("compress schedule"), "got: {err}");

        let (_dir, mut loader) = tiny_loader();
        loader.config_mut().mla.qk_nope_head_dim += 1;
        let err = build_deepseek_v4_model(&loader).unwrap_err();
        assert!(matches!(err, ModelError::ConfigError(_)), "got: {err}");
        assert!(err.to_string().contains("key_length"), "got: {err}");
    }

    /// Absurd geometry is rejected as invalid metadata, one arm at a time.
    ///
    /// Case table: display name, config mutation, metadata key expected
    /// in the error.
    type AbsurdCase = (&'static str, fn(&mut ModelConfig), &'static str);

    #[test]
    fn builder_rejects_absurd_geometry() {
        let cases: [AbsurdCase; 5] = [
            (
                "max_seq_len",
                |c| c.max_seq_len = (1usize << 24) + 1,
                "context_length",
            ),
            ("hidden", |c| c.hidden_size = 65537, "embedding_length"),
            (
                "mult",
                |c| c.mhc.as_mut().unwrap().mult = 65,
                "hyper_connection",
            ),
            (
                "o_groups",
                |c| c.v4_attn.as_mut().unwrap().o_groups = 129,
                "output_group_count",
            ),
            (
                "o_lora_rank",
                |c| c.v4_attn.as_mut().unwrap().o_lora_rank = 8193,
                "output_lora_rank",
            ),
        ];
        for (name, mutate, key) in cases {
            let (_dir, mut loader) = tiny_loader();
            mutate(loader.config_mut());
            let err = build_deepseek_v4_model(&loader).unwrap_err();
            assert!(
                matches!(err, ModelError::InvalidMetadata { .. }),
                "{name}: got {err}"
            );
            assert!(err.to_string().contains(key), "{name}: got {err}");
        }
    }

    /// Fused expert tensors encoding 5 experts against a config claiming
    /// 4 is rejected naming the expert count mismatch.
    #[test]
    fn builder_rejects_moe_count_mismatch() {
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("v4badmoe.gguf");
        tiny_v4_gguf_bad_moe(&path);
        let loader = ModelLoader::load(&path).unwrap();
        let err = build_deepseek_v4_model(&loader).unwrap_err();
        assert!(matches!(err, ModelError::ConfigError(_)), "got: {err}");
        assert!(
            err.to_string().contains("expert count mismatch"),
            "got: {err}"
        );
    }

    /// `blk.0.hc_attn_fn` written in already-torch-order dims is rejected
    /// naming that tensor (not silently restamped).
    #[test]
    fn builder_rejects_torch_order_hc_tensor() {
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("v4badhc.gguf");
        tiny_v4_gguf_inner(&path, true, false);
        let loader = ModelLoader::load(&path).unwrap();
        let err = build_deepseek_v4_model(&loader).unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("hc_attn_fn"), "got: {msg}");
    }

    /// Forward errors: empty slice, out-of-vocab token, and a context with
    /// no V4 cache (for both `forward` and `hidden_states`).
    #[test]
    fn forward_rejects_bad_inputs() {
        let (_dir, loader) = tiny_loader();
        let model = build_deepseek_v4_model(&loader).unwrap();
        let backend: Arc<dyn Backend> = Arc::new(CpuBackend::new());
        let mut ctx = model.create_context(Arc::clone(&backend));

        let err = model.forward(&[], &mut ctx).unwrap_err();
        assert!(matches!(err, ModelError::ConfigError(_)), "got: {err}");

        // Fixture vocab is 32, so 32 is the first OOB id.
        let err = model.forward(&[32], &mut ctx).unwrap_err();
        assert!(matches!(err, ModelError::ConfigError(_)), "got: {err}");
        assert!(err.to_string().contains("vocab_size"), "got: {err}");

        let mut bare = InferenceContext::new(model.config(), backend);
        let err = model.forward(&[1], &mut bare).unwrap_err();
        assert!(matches!(err, ModelError::ConfigError(_)), "got: {err}");
        let err = model.hidden_states(&[1], &mut bare).unwrap_err();
        assert!(matches!(err, ModelError::ConfigError(_)), "got: {err}");
    }
}
