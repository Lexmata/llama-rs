//! LLaMA model architecture implementation
//!
//! This module implements the LLaMA transformer architecture, supporting:
//! - LLaMA 1, 2, 3 variants
//! - Gemma2 (final logit softcapping)
//! - Grouped Query Attention (GQA)
//! - RoPE position embeddings
//! - Quantized weights

use std::sync::Arc;

use crate::backend::Backend;
use crate::tensor::{DType, Tensor};

use super::config::ModelConfig;
use super::deltanet::DeltaNetConfig;
use super::deltanet::DeltaNetGateActivation;
use super::deltanet::RecurrentConfig;
use super::error::{ModelError, ModelResult};
use super::layers::{Linear, NormLayer, TransformerLayer};
use super::streaming::{PrefetchMode, Priority};
use super::{Architecture, InferenceContext, Model};

/// Diagnostic counter: number of times the batched streamed-MoE prefill branch
/// in [`LlamaModel::forward`] was taken (incremented once per streamed-MoE
/// layer during a multi-token prefill). Used by the streaming test oracles to
/// prove the batched path actually engages for streamed multi-token prefill and
/// stays dormant for single-token decode / resident models. A single relaxed
/// atomic add per streamed layer during an already-expensive union-fetch is
/// negligible. Test-only: defined (and incremented) only under
/// `cfg(any(test, debug_assertions, feature = "diagnostics"))`, so a default
/// release build carries no dead public symbol. The `diagnostics` feature is
/// the escape hatch that lets a release-profile CI job run the test oracles
/// that assert on this counter (see `tests/streaming_prefetch_wiring.rs`).
#[doc(hidden)]
#[cfg(any(test, debug_assertions, feature = "diagnostics"))]
pub static BATCHED_PREFILL_LAYER_COUNT: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// Diagnostic counter: number of times [`LlamaModel::forward`] invoked a
/// background-prefetch hook — the deferred demand-prefetch at the
/// batched-prefill seam plus the experimental cross-layer router-lookahead
/// speculative prefetch. This counts hook INVOCATIONS, not submissions: the
/// `ExpertStore::prefetch` a hook calls may enqueue nothing at all (empty
/// routed union, or every id already resident/pinned). Used by the streaming
/// test oracles to prove prefetch is actually wired into the forward loop
/// (fires under `Deferred`/`Lookahead`, stays at 0 under `Off`) WITHOUT
/// asserting on background-thread timing. Best-effort/advisory: a single
/// relaxed atomic add per streamed layer, gated to test/debug builds.
/// Test-only: defined (and incremented) only under
/// `cfg(any(test, debug_assertions, feature = "diagnostics"))`, so a default
/// release build carries no dead public symbol. The `diagnostics` feature is
/// the escape hatch that lets a release-profile CI job run the test oracles
/// that assert on this counter (see `tests/streaming_prefetch_wiring.rs`).
#[doc(hidden)]
#[cfg(any(test, debug_assertions, feature = "diagnostics"))]
pub static PREFETCH_INVOCATION_COUNT: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// Rows converted per batch by `LlamaModel::embed_rows` for non-F32 tables.
const EMBED_BATCH_ROWS: usize = 64;

/// The recurrent-layer configuration a model with `config` uses for its
/// DeltaNet / Mamba / Mamba2 layers, or `None` when it has no SSM
/// hyperparameters. Shared by [`LlamaModel::new`] and by memory estimates
/// that run before any layer is built.
pub fn recurrent_config_for(
    config: &ModelConfig,
    architecture: Architecture,
) -> Option<RecurrentConfig> {
    if !config.has_ssm() {
        return None;
    }
    Some(if architecture == Architecture::Mamba2 {
        let n_heads = config.ssm_dt_rank.max(1);
        RecurrentConfig::Mamba2(super::mamba2::Mamba2Config {
            d_inner: config.ssm_d_inner,
            d_state: config.ssm_d_state,
            n_heads,
            head_dim: config.ssm_d_inner / n_heads,
            n_groups: config.ssm_n_group.max(1),
            conv_kernel: config.ssm_conv_kernel.max(1),
        })
    } else if architecture == Architecture::Mamba {
        RecurrentConfig::Mamba(super::mamba::MambaConfig {
            d_inner: config.ssm_d_inner,
            d_state: config.ssm_d_state,
            dt_rank: config.ssm_dt_rank,
            conv_kernel: config.ssm_conv_kernel.max(1),
        })
    } else {
        let d_inner = config.ssm_d_inner;
        let d_state = config.ssm_d_state;
        let num_v_heads = config.ssm_dt_rank;
        let num_k_heads = config.ssm_n_group.max(1);
        let head_v_dim = d_inner / num_v_heads.max(1);
        let head_k_dim = d_state;
        let conv_kernel = config.ssm_conv_kernel;
        let q_dim = num_k_heads * head_k_dim;
        let k_dim = num_k_heads * head_k_dim;
        let qkv_dim = q_dim + k_dim + d_inner;
        RecurrentConfig::DeltaNet(DeltaNetConfig {
            d_inner,
            d_state,
            num_v_heads,
            num_k_heads,
            head_v_dim,
            head_k_dim,
            conv_kernel,
            qkv_dim,
            gate_activation: if architecture == Architecture::Qwen4Exp {
                DeltaNetGateActivation::Sigmoid
            } else {
                DeltaNetGateActivation::Silu
            },
            norm_eps: if architecture == Architecture::Qwen4Exp {
                config.norm_eps
            } else {
                DeltaNetConfig::DEFAULT_NORM_EPS
            },
        })
    })
}

#[cfg(test)]
thread_local! {
    /// LM-head applications on this thread, so a test can tell a lazy
    /// `forward_verify` from one that computes every position's logits.
    pub(crate) static LM_HEAD_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// LLaMA model implementation
pub struct LlamaModel {
    /// Model configuration
    config: ModelConfig,
    /// Token embedding matrix [vocab_size, hidden_size]
    token_embedding: Tensor,
    /// Transformer layers
    layers: Vec<TransformerLayer>,
    /// Final normalization (RMSNorm or LayerNorm depending on architecture)
    norm: NormLayer,
    /// Output projection (may share weights with embedding)
    output: Linear,
    /// Model architecture variant
    architecture: Architecture,
    /// Per-layer recurrent flag (true = delta-net or Mamba, false = full attention)
    recurrent_mask: Vec<bool>,
    /// Recurrent config (None if no recurrent layers)
    recurrent_config: Option<RecurrentConfig>,
    /// Per-layer token embedding [n_epl * n_layers, vocab_size] (Gemma 4 PLIE)
    per_layer_token_embd: Option<Tensor>,
    /// Shared projection: hidden_size -> n_epl * n_layers (Gemma 4 PLIE)
    per_layer_model_proj: Option<Linear>,
    /// RMS norm for per-layer projection (applied per n_epl chunk)
    per_layer_proj_norm: Option<super::layers::RMSNorm>,
    /// Per-layer embedding dimension (256 for Gemma 4, 0 if PLIE inactive)
    n_epl: usize,
}

impl LlamaModel {
    /// Create a new LLaMA model from loaded weights
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        config: ModelConfig,
        token_embedding: Tensor,
        layers: Vec<TransformerLayer>,
        norm: NormLayer,
        output: Linear,
        architecture: Architecture,
        per_layer_token_embd: Option<Tensor>,
        per_layer_model_proj: Option<Linear>,
        per_layer_proj_norm: Option<super::layers::RMSNorm>,
        n_epl: usize,
    ) -> ModelResult<Self> {
        if layers.len() != config.num_layers {
            return Err(ModelError::ConfigError(format!(
                "Expected {} layers, got {}",
                config.num_layers,
                layers.len()
            )));
        }

        let recurrent_mask: Vec<bool> = layers.iter().map(|l| l.is_recurrent()).collect();
        let has_recurrent = recurrent_mask.iter().any(|&r| r);

        let recurrent_config = if has_recurrent {
            recurrent_config_for(&config, architecture)
        } else {
            None
        };

        Ok(Self {
            config,
            token_embedding,
            layers,
            norm,
            output,
            architecture,
            recurrent_mask,
            recurrent_config,
            per_layer_token_embd,
            per_layer_model_proj,
            per_layer_proj_norm,
            n_epl,
        })
    }

    /// Create an InferenceContext appropriate for this model (with recurrent state if needed).
    pub fn create_context(&self, backend: Arc<dyn Backend>) -> InferenceContext {
        if let Some(ref rc) = self.recurrent_config {
            InferenceContext::new_with_recurrent(&self.config, backend, &self.recurrent_mask, rc)
        } else {
            InferenceContext::new(&self.config, backend)
        }
    }

    /// Get model configuration
    pub fn config(&self) -> &ModelConfig {
        &self.config
    }

    /// Get transformer layers
    pub fn layers(&self) -> &[TransformerLayer] {
        &self.layers
    }

    /// The first layer whose dense feed-forward is wider than the
    /// model-wide `intermediate_size` (the fused GPU engines size their FFN
    /// buffers from the latter, and read each layer's own weight shape, so
    /// only a wider layer overflows), if any.
    pub fn first_irregular_ffn_width(&self) -> Option<(usize, usize)> {
        use super::layers::FfnLayer;
        self.layers.iter().enumerate().find_map(|(i, l)| {
            let width = match &l.ffn_layer {
                FfnLayer::Dense(f) => f.intermediate_size,
                FfnLayer::NoGate(f) => f.intermediate_size,
                _ => return None,
            };
            (width > self.config.intermediate_size).then_some((i, width))
        })
    }

    /// Whether the model carries Gemma 4 per-layer input embeddings (PLIE).
    pub fn has_per_layer_embeddings(&self) -> bool {
        self.per_layer_token_embd.is_some()
    }

    /// Decompose the model into its parts for GPU hybrid inference.
    /// The layers are moved out to avoid duplicating the weights.
    #[allow(clippy::type_complexity)]
    pub fn into_parts(
        self,
    ) -> (
        ModelConfig,
        Tensor,
        Vec<TransformerLayer>,
        NormLayer,
        Linear,
        Architecture,
        Vec<bool>,
        Option<RecurrentConfig>,
        Option<Tensor>,
        Option<Linear>,
        Option<super::layers::RMSNorm>,
        usize,
    ) {
        (
            self.config,
            self.token_embedding,
            self.layers,
            self.norm,
            self.output,
            self.architecture,
            self.recurrent_mask,
            self.recurrent_config,
            self.per_layer_token_embd,
            self.per_layer_model_proj,
            self.per_layer_proj_norm,
            self.n_epl,
        )
    }

    /// Get final normalization layer
    pub fn norm(&self) -> &NormLayer {
        &self.norm
    }

    /// Get output projection layer  
    pub fn output(&self) -> &Linear {
        &self.output
    }

    /// Get token embedding tensor
    pub fn token_embedding(&self) -> &Tensor {
        &self.token_embedding
    }

    /// Gather and convert only the embedding rows for `tokens`.
    ///
    /// Returns a flat `[tokens.len() * hidden_size]` f32 buffer. Only the
    /// requested rows are converted (F32 copy, or per-row dequantization for
    /// F16/BF16/quantized tables), so a large vocabulary is never expanded to
    /// f32 as a whole. Out-of-range token ids return an error.
    ///
    /// If a row is not a whole number of quantization blocks (unsupported
    /// hidden size for that dtype), falls back to dequantizing the full table.
    ///
    /// The table lives in host memory, so conversion always runs on the CPU
    /// backend (never a device backend per row), in batches of
    /// [`EMBED_BATCH_ROWS`] rows through two reused scratch tensors.
    fn embed_rows(&self, tokens: &[u32]) -> ModelResult<Vec<f32>> {
        let backend = crate::backend::cpu::CpuBackend::new();
        let hidden_size = self.config.hidden_size;
        let vocab_size = self.config.vocab_size;
        let dtype = self.token_embedding.dtype();

        for &token in tokens {
            if token as usize >= vocab_size {
                return Err(ModelError::InvalidMetadata {
                    key: "token".into(),
                    message: format!("Token ID {} exceeds vocab size {}", token, vocab_size),
                });
            }
        }

        let out_len =
            tokens
                .len()
                .checked_mul(hidden_size)
                .ok_or_else(|| ModelError::InvalidMetadata {
                    key: "embedding".into(),
                    message: "Embedding output size overflows usize".into(),
                })?;
        let mut output = Vec::with_capacity(out_len);

        let bounds_err = |token: u32, end: usize, len: usize| ModelError::InvalidMetadata {
            key: "embedding".into(),
            message: format!(
                "Embedding index out of bounds: token={}, src_end={}, embedding_len={}",
                token, end, len
            ),
        };

        if dtype == DType::F32 {
            let table = self.token_embedding.as_f32()?;
            for &token in tokens {
                let start = token as usize * hidden_size;
                let end = start + hidden_size;
                let row = table
                    .get(start..end)
                    .ok_or_else(|| bounds_err(token, end, table.len()))?;
                output.extend_from_slice(row);
            }
            return Ok(output);
        }

        let block = dtype.block_size();
        if !hidden_size.is_multiple_of(block) {
            // Row is not a whole number of blocks: use the whole-table path.
            let mut dequant = Tensor::zeros(vec![self.token_embedding.numel()], DType::F32);
            backend.dequantize(&self.token_embedding, &mut dequant)?;
            let table = dequant.as_f32()?;
            for &token in tokens {
                let start = token as usize * hidden_size;
                let end = start + hidden_size;
                let row = table
                    .get(start..end)
                    .ok_or_else(|| bounds_err(token, end, table.len()))?;
                output.extend_from_slice(row);
            }
            return Ok(output);
        }

        let row_bytes = hidden_size / block * dtype.block_bytes();
        let data = self.token_embedding.data();
        // Scratch pair sized for the current batch; reallocated only when
        // the batch size changes (at most once, for the final short batch).
        let mut scratch: Option<(Tensor, Tensor)> = None;
        for batch in tokens.chunks(EMBED_BATCH_ROWS) {
            let rows = batch.len();
            if scratch
                .as_ref()
                .is_some_and(|(src, _)| src.numel() != rows * hidden_size)
            {
                scratch = None;
            }
            let (src, dst) = scratch.get_or_insert_with(|| {
                (
                    Tensor::zeros(vec![rows * hidden_size], dtype),
                    Tensor::zeros(vec![rows * hidden_size], DType::F32),
                )
            });
            let src_bytes = src.data_mut().ok_or_else(|| ModelError::InvalidMetadata {
                key: "embedding".into(),
                message: "embedding scratch buffer is not writable".into(),
            })?;
            for (slot, &token) in src_bytes.chunks_exact_mut(row_bytes).zip(batch) {
                let start = token as usize * row_bytes;
                let end = start + row_bytes;
                let bytes = data
                    .get(start..end)
                    .ok_or_else(|| bounds_err(token, end, data.len()))?;
                slot.copy_from_slice(bytes);
            }
            backend.dequantize(src, dst)?;
            output.extend_from_slice(dst.as_f32()?);
        }
        Ok(output)
    }

    /// Dequantize the per-layer token embedding table once and return as `Cow`.
    fn dequantize_per_layer_embeddings<'a>(
        &'a self,
        backend: &dyn Backend,
    ) -> ModelResult<Option<std::borrow::Cow<'a, [f32]>>> {
        match self.per_layer_token_embd {
            None => Ok(None),
            Some(ref embd) => {
                if embd.dtype() == DType::F32 {
                    Ok(Some(std::borrow::Cow::Borrowed(embd.as_f32()?)))
                } else {
                    let numel = embd.numel();
                    let mut dequant = Tensor::zeros(vec![numel], DType::F32);
                    backend.dequantize(embd, &mut dequant)?;
                    Ok(Some(std::borrow::Cow::Owned(dequant.as_f32()?.to_vec())))
                }
            }
        }
    }

    /// Compute PLIE (per-layer input embedding) signals for all layers and tokens.
    ///
    /// Returns a flat Vec<f32> of shape [num_tokens, n_epl * n_layers] that the
    /// caller slices per-token and per-layer during the layer loop.
    /// Returns None if PLIE is not active.
    fn compute_plie_inputs(
        &self,
        tokens: &[u32],
        hiddens: &[Tensor],
        backend: &dyn Backend,
    ) -> ModelResult<Option<Vec<f32>>> {
        let n_epl = self.n_epl;
        if n_epl == 0 {
            return Ok(None);
        }
        let (per_layer_embd_data, per_layer_model_proj, per_layer_proj_norm) = match (
            &self.per_layer_token_embd,
            &self.per_layer_model_proj,
            &self.per_layer_proj_norm,
        ) {
            (Some(_), Some(proj), Some(norm)) => {
                let embd_data = self
                    .dequantize_per_layer_embeddings(backend)?
                    .expect("PLIE embedding must exist");
                (embd_data, proj, norm)
            }
            _ => return Ok(None),
        };

        let n_layers = self.config.num_layers;
        let hidden_size = self.config.hidden_size;
        let total_pl_dim = n_epl * n_layers;
        let num_tokens = tokens.len();

        let sqrt_n_epl = (n_epl as f32).sqrt();
        let inv_sqrt_hidden = 1.0 / (hidden_size as f32).sqrt();
        let inv_sqrt_2: f32 = 1.0 / 2.0f32.sqrt();
        let norm_eps = per_layer_proj_norm.eps;
        let norm_weight = per_layer_proj_norm.weight.as_f32()?;

        // Result: [num_tokens * total_pl_dim]
        let mut result = vec![0.0f32; num_tokens * total_pl_dim];

        for (tok_idx, &token) in tokens.iter().enumerate() {
            let token_id = token as usize;

            // 1. Look up per-layer embedding for this token
            // per_layer_token_embd is [total_pl_dim, vocab_size] in GGUF convention,
            // but data layout is [vocab_size][total_pl_dim] (row-major by token)
            let embd_start = token_id * total_pl_dim;
            let embd_end = embd_start + total_pl_dim;
            if embd_end > per_layer_embd_data.len() {
                return Err(super::error::ModelError::InvalidMetadata {
                    key: "per_layer_token_embd".into(),
                    message: format!(
                        "PLIE embedding out of bounds: token={}, need {}, have {}",
                        token,
                        embd_end,
                        per_layer_embd_data.len()
                    ),
                });
            }
            let mut pl_embed = per_layer_embd_data[embd_start..embd_end].to_vec();

            // Scale by sqrt(n_epl)
            for v in pl_embed.iter_mut() {
                *v *= sqrt_n_epl;
            }

            // 2. Project main embedding through per_layer_model_proj
            let hidden_tensor = &hiddens[tok_idx];
            let mut pl_proj_tensor = Tensor::zeros(vec![total_pl_dim], DType::F32);
            per_layer_model_proj.forward(hidden_tensor, &mut pl_proj_tensor, backend)?;

            let pl_proj = pl_proj_tensor.as_f32_mut()?;

            // Scale by 1/sqrt(hidden_size)
            for v in pl_proj.iter_mut() {
                *v *= inv_sqrt_hidden;
            }

            // 3. RMS norm each n_epl chunk independently
            for layer in 0..n_layers {
                let start = layer * n_epl;
                let end = start + n_epl;
                let chunk = &mut pl_proj[start..end];

                // Compute RMS
                let ss: f32 = chunk.iter().map(|x| x * x).sum::<f32>() / n_epl as f32;
                let rms_inv = 1.0 / (ss + norm_eps).sqrt();

                // Apply: chunk[i] = chunk[i] / rms * norm_weight[i]
                for (i, v) in chunk.iter_mut().enumerate() {
                    *v = *v * rms_inv * norm_weight[i];
                }
            }

            // 4. Combine: (pl_proj + pl_embed) * inv_sqrt_2
            let out_start = tok_idx * total_pl_dim;
            let out_slice = &mut result[out_start..out_start + total_pl_dim];
            for i in 0..total_pl_dim {
                out_slice[i] = (pl_proj[i] + pl_embed[i]) * inv_sqrt_2;
            }
        }

        Ok(Some(result))
    }

    /// Get token embedding for given token IDs (public for testing)
    ///
    /// `_backend` is unused: the embedding table is host memory and its rows
    /// are always converted on the CPU (see `embed_rows`).
    pub fn embed_tokens(&self, tokens: &[u32], _backend: &dyn Backend) -> ModelResult<Tensor> {
        let hidden_size = self.config.hidden_size;
        let seq_len = tokens.len();

        let output = self.embed_rows(tokens)?;

        if seq_len == 1 {
            Tensor::from_f32(&output, vec![hidden_size])
        } else {
            Tensor::from_f32(&output, vec![seq_len, hidden_size])
        }
        .map_err(|e| e.into())
    }

    /// Apply the final RMS/layer normalization to a hidden state, producing
    /// the post-final-norm, pre-LM-head vector. This is the true embedding
    /// (see [`Model::hidden_states`]); [`Self::compute_logits`] projects it
    /// through the LM head to obtain logits, so both share this step.
    fn apply_final_norm(&self, hidden: &Tensor, backend: &dyn Backend) -> ModelResult<Tensor> {
        let mut normed = Tensor::zeros(hidden.shape().to_vec(), DType::F32);
        self.norm.forward(hidden, &mut normed, backend)?;
        Ok(normed)
    }

    /// Compute logits from hidden state
    fn compute_logits(&self, hidden: &Tensor, backend: &dyn Backend) -> ModelResult<Tensor> {
        #[cfg(test)]
        LM_HEAD_CALLS.with(|c| c.set(c.get() + 1));
        // Apply final normalization (shared with hidden-state extraction).
        let normed = self.apply_final_norm(hidden, backend)?;

        // Project to vocabulary
        let mut logits = Tensor::zeros(vec![self.config.vocab_size], DType::F32);
        self.output.forward(&normed, &mut logits, backend)?;

        // Final logit softcapping (Gemma2): logits = cap * tanh(logits / cap)
        if self.config.final_logit_softcap > 0.0 {
            let cap = self.config.final_logit_softcap;
            let data = logits.as_f32_mut()?;
            for v in data.iter_mut() {
                *v = cap * (*v / cap).tanh();
            }
        }

        Ok(logits)
    }

    /// Run the token embeddings through the transformer stack, returning the
    /// per-token hidden states AFTER the transformer blocks (pre final-norm /
    /// LM head). When `max_layers` is `Some(n)`, only the first `n` blocks run
    /// (an early exit used by self-speculative drafting); `None` runs the full
    /// stack. Shared by [`Model::forward`], [`Model::hidden_states`], and
    /// [`Model::forward_partial`] so all three drive the identical layer loop.
    fn run_layers(
        &self,
        tokens: &[u32],
        ctx: &mut InferenceContext,
        max_layers: Option<usize>,
    ) -> ModelResult<Vec<Tensor>> {
        let backend = ctx.backend.as_ref();
        let num_tokens = tokens.len();

        // Check context length
        let new_pos = ctx.position + num_tokens;
        if new_pos > self.config.max_seq_len {
            return Err(ModelError::ContextLengthExceeded {
                current: new_pos,
                max: self.config.max_seq_len,
            });
        }

        let hidden_size = self.config.hidden_size;
        let embedding_data = self.embed_rows(tokens)?;

        // Build per-token hidden states from the gathered embedding rows
        let mut hiddens: Vec<Tensor> = Vec::with_capacity(num_tokens);
        for row in embedding_data.chunks_exact(hidden_size) {
            hiddens.push(Tensor::from_f32(row, vec![hidden_size])?);
        }

        if std::env::var("LLAMA_DEBUG").is_ok() && ctx.position == 0 {
            let h = hiddens.last().unwrap().as_f32().unwrap();
            let n = h.len().min(8);
            tracing::debug!("tokens: {:?}", tokens);
            tracing::debug!("embed[0..{}]: {:?}", n, &h[..n]);
        }

        // Gemma scales token embeddings by sqrt(hidden_size)
        if self.architecture.is_gemma() {
            let scale = (hidden_size as f32).sqrt();
            for hidden in &mut hiddens {
                let data = hidden.as_f32_mut()?;
                for v in data.iter_mut() {
                    *v *= scale;
                }
            }
        }

        // Gemma 4 PLIE: pre-compute per-layer input embeddings for all tokens.
        // This must happen AFTER Gemma embedding scaling but BEFORE the layer loop,
        // because the projection uses the scaled main embedding as input.
        let plie_inputs = self.compute_plie_inputs(tokens, &hiddens, backend)?;
        let n_epl = self.n_epl;
        let n_layers = self.config.num_layers;
        let total_pl_dim = n_epl * n_layers;

        // Number of transformer blocks to actually execute. `None` => full
        // stack; `Some(n)` => early exit after the first `n` blocks (draft).
        let layers_to_run = max_layers
            .map(|n| n.min(self.layers.len()))
            .unwrap_or(self.layers.len());

        // Advance the prefetch pool's generation epoch once per forward, so
        // last step's still-queued speculative (lookahead) loads are cancelled
        // (see `ExpertStore::new_generation_epoch`). Bump EVERY streamed layer's
        // store rather than assuming one shared store: today all streamed-MoE
        // layers of a model do share a single `ExpertStore` (one per loader,
        // cloned into each `ExpertBank::Streamed`), so the extra bumps are
        // redundant — but nothing submits between them, and bumping one shared
        // store N times is indistinguishable from bumping it once, so this is
        // free and drops an unenforced invariant. No-op (and no pool) when
        // streaming is off or `PrefetchMode::Off`.
        for layer in &self.layers {
            if let Some((store, _)) = layer.streamed_store() {
                store.new_generation_epoch();
            }
        }

        for (layer_idx, layer) in self.layers.iter().enumerate().take(layers_to_run) {
            if hiddens.len() > 1 && layer.qualifies_for_batched_prefill() {
                // BATCHED-PREFILL branch: multi-token prefill of a streamed-MoE
                // layer. Run attention per token (genuinely sequential — it
                // mutates the KV cache at `current_pos` and later tokens read
                // earlier tokens' KV), collecting each token's post-attention
                // residual state, then run ONE `forward_ffn_batch` for the whole
                // layer (union-fetch / chunked expert bank) instead of a
                // per-token MoE fetch. Byte-identical to the per-token path:
                // (a) attention order per token is preserved, so each token sees
                // the exact same KV-cache state; (b) the FFN half never touches
                // the KV cache and depends only on that token's own
                // post-attention state; (c) `forward_ffn_batch` is proven
                // byte-identical to per-token `forward` (Task 6). `qualifies_for_batched_prefill`
                // is false for recurrent (Identity-FFN) and parallel-residual
                // layers, so those never reach here.
                #[cfg(any(test, debug_assertions, feature = "diagnostics"))]
                BATCHED_PREFILL_LAYER_COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);

                let kv_slot = ctx.kv_cache.kv_source_layer[layer_idx];
                let skip_kv = kv_slot != layer_idx;

                // Collect owned post-attention states in token order.
                let mut post_attn: Vec<Tensor> = Vec::with_capacity(hiddens.len());
                for (token_offset, hidden) in hiddens.iter().enumerate() {
                    let current_pos = ctx.position + token_offset;
                    let recurrent_state = ctx
                        .recurrent_state
                        .as_mut()
                        .and_then(|rs| rs.states[layer_idx].as_mut());
                    // A streamed-MoE layer is never recurrent (its attention is
                    // FullAttention and its FFN is a streamed MoE), so it must
                    // never carry recurrent state into the batched path.
                    debug_assert!(
                        recurrent_state.is_none(),
                        "streamed-MoE layer must not be recurrent"
                    );
                    let h = layer.forward_attention(
                        hidden,
                        &mut ctx.kv_cache.k_cache[kv_slot],
                        &mut ctx.kv_cache.v_cache[kv_slot],
                        current_pos,
                        self.config.rope_config.freq_base,
                        self.config.rope_config.freq_scale,
                        backend,
                        recurrent_state,
                        skip_kv,
                    )?;
                    post_attn.push(h);
                }

                // DEFERRED prefetch (best-effort). The routed ids of a
                // streamed-MoE layer depend on its POST-attention hidden
                // (routing input is `ffn_norm(h)`), so the exact union is only
                // knowable now — after `forward_attention` produced all N
                // states, before `forward_ffn_batch` demand-fetches them. Peek
                // this layer's router for the EXACT deduped union, split it
                // into the same budget chunks `forward_ffn_batch`/`forward_batch`
                // will fetch, and submit only chunks[1..] as a `Demand`
                // prefetch: `forward_ffn_batch` fetches chunk 0 itself
                // microseconds later, so prefetching it too would be
                // duplicate I/O and would let the union-tail prefetch evict
                // chunk 0's head before it's used. The pool overlaps chunks
                // >= 1 landing while `forward_ffn_batch` computes chunk 0. The
                // FFN's own `get_many` remains the correctness path
                // (bit-identity unchanged); this only moves later chunks'
                // fetch earlier. Gated on `prefetch_mode() != Off` so an
                // `Off` store pays nothing (no peek, no pool). Only wired
                // here (the batched-prefill branch); the decode/monolithic
                // per-token path stays verbatim and relies on
                // router-lookahead below instead.
                if let Some((store, sl_idx)) = layer.streamed_store()
                    && store.prefetch_mode() != PrefetchMode::Off
                {
                    let post_refs: Vec<&Tensor> = post_attn.iter().collect();
                    if let Ok(union) = layer.peek_routed_union(&post_refs, backend) {
                        let chunks = store.chunk_union_by_budget(sl_idx, &union);
                        for c in chunks.iter().skip(1) {
                            store.prefetch(sl_idx, c, Priority::Demand);
                        }
                        #[cfg(any(test, debug_assertions, feature = "diagnostics"))]
                        PREFETCH_INVOCATION_COUNT
                            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    }
                }

                // Per-token PLIE slices (same computation as the default path).
                let pl_slices: Vec<Option<&[f32]>> = (0..hiddens.len())
                    .map(|token_offset| {
                        plie_inputs.as_ref().map(|all| {
                            let token_base = token_offset * total_pl_dim;
                            let layer_base = token_base + layer_idx * n_epl;
                            &all[layer_base..layer_base + n_epl]
                        })
                    })
                    .collect();

                // ONE batched FFN call across all tokens' post-attention states.
                let post_attn_refs: Vec<&Tensor> = post_attn.iter().collect();
                let outs = layer.forward_ffn_batch(&post_attn_refs, &pl_slices, backend)?;

                for (i, out) in outs.into_iter().enumerate() {
                    hiddens[i] = out;
                }
            } else {
                for (token_offset, hidden) in hiddens.iter_mut().enumerate() {
                    let current_pos = ctx.position + token_offset;
                    let recurrent_state = ctx
                        .recurrent_state
                        .as_mut()
                        .and_then(|rs| rs.states[layer_idx].as_mut());

                    // Extract per-layer input slice for this token + layer
                    let pl_slice = plie_inputs.as_ref().map(|all| {
                        let token_base = token_offset * total_pl_dim;
                        let layer_base = token_base + layer_idx * n_epl;
                        &all[layer_base..layer_base + n_epl]
                    });

                    let kv_slot = ctx.kv_cache.kv_source_layer[layer_idx];
                    let skip_kv = kv_slot != layer_idx;
                    *hidden = layer.forward(
                        hidden,
                        &mut ctx.kv_cache.k_cache[kv_slot],
                        &mut ctx.kv_cache.v_cache[kv_slot],
                        current_pos,
                        self.config.rope_config.freq_base,
                        self.config.rope_config.freq_scale,
                        backend,
                        recurrent_state,
                        pl_slice,
                        skip_kv,
                    )?;
                }
            }

            // ROUTER-LOOKAHEAD prefetch (experimental, best-effort). Works for
            // BOTH prefill and decode — it's an additive statement in the OUTER
            // layer loop, not a change to `layer.forward`. Layer L's outputs
            // (now in `hiddens`) approximate layer L+1's post-attention input,
            // so peek L+1's router on them and speculatively warm L+1's experts
            // before we even reach L+1's attention. Mispredictions only warm
            // cache; `Priority::Speculative` inserts are heat-free (Task 2), so
            // a lookahead run's heat snapshot equals a no-lookahead run's. Gated
            // on L+1 being a streamed MoE whose store is in `Lookahead` mode.
            let next = layer_idx + 1;
            if next < layers_to_run
                && self.layers[next].qualifies_for_batched_prefill()
                && let Some((store, sl_idx)) = self.layers[next].streamed_store()
                && store.prefetch_mode() == PrefetchMode::Lookahead
            {
                let refs: Vec<&Tensor> = hiddens.iter().collect();
                if let Ok(predicted) = self.layers[next].peek_routed_union(&refs, backend) {
                    store.prefetch(sl_idx, &predicted, Priority::Speculative);
                    #[cfg(any(test, debug_assertions, feature = "diagnostics"))]
                    PREFETCH_INVOCATION_COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
            }

            if std::env::var("LLAMA_DEBUG").is_ok() && ctx.position == 0 {
                let show = std::env::var("LLAMA_DEBUG_FULL").is_ok()
                    || layer_idx < 4
                    || layer_idx == self.layers.len() - 1;
                if show {
                    let h = hiddens.last().unwrap().as_f32().unwrap();
                    let rms: f32 = (h.iter().map(|x| x * x).sum::<f32>() / h.len() as f32).sqrt();
                    tracing::debug!(
                        "layer {:>2}: rms={:.6} first4=[{:.6},{:.6},{:.6},{:.6}]",
                        layer_idx,
                        rms,
                        h[0],
                        h[1],
                        h[2],
                        h[3]
                    );
                }
            }
        }

        ctx.position = new_pos;
        ctx.kv_cache.seq_len = new_pos;

        Ok(hiddens)
    }
}

impl Model for LlamaModel {
    /// Only a model without recurrent layers: DeltaNet/SSM state is not
    /// rewound by moving `ctx.position` back.
    fn supports_speculative_rollback(&self) -> bool {
        !self.recurrent_mask.iter().any(|&r| r)
    }

    fn create_context(&self, backend: Arc<dyn Backend>) -> InferenceContext {
        self.create_context(backend)
    }

    /// Forward pass. Supports LLaMA 1/2/3, Gemma2 (final logit softcapping when `final_logit_softcap` > 0).
    fn forward(&self, tokens: &[u32], ctx: &mut InferenceContext) -> ModelResult<Tensor> {
        let hiddens = self.run_layers(tokens, ctx, None)?;
        let backend = ctx.backend.as_ref();
        // Compute logits from the last token's hidden state.
        self.compute_logits(hiddens.last().unwrap(), backend)
    }

    /// All of `tokens` through the layer stack in one call; the LM head runs
    /// lazily, only for the positions `on_logits` examines.
    fn forward_verify(
        &self,
        tokens: &[u32],
        ctx: &mut InferenceContext,
        on_logits: &mut dyn FnMut(&Tensor) -> bool,
    ) -> ModelResult<()> {
        let hiddens = self.run_layers(tokens, ctx, None)?;
        let backend = ctx.backend.as_ref();
        for hidden in &hiddens {
            let logits = self.compute_logits(hidden, backend)?;
            if !on_logits(&logits) {
                break;
            }
        }
        Ok(())
    }

    /// Real hidden-state embedding: run the full transformer stack, then apply
    /// the final norm to the last token's hidden state (the pre-LM-head
    /// vector). Length is `hidden_size`, not `vocab_size`.
    fn hidden_states(&self, tokens: &[u32], ctx: &mut InferenceContext) -> ModelResult<Tensor> {
        let hiddens = self.run_layers(tokens, ctx, None)?;
        let backend = ctx.backend.as_ref();
        self.apply_final_norm(hiddens.last().unwrap(), backend)
    }

    /// Early-exit draft forward: run only the first `num_layers` transformer
    /// blocks, then the shared final-norm + LM-head tail on the truncated
    /// hidden state, yielding vocab-sized logits. Used by self-speculative
    /// decoding to produce a fast, approximate draft; correctness is preserved
    /// by full-model verification, so divergent early-exit logits are
    /// acceptable. `num_layers >= self.layers.len()` is equivalent to a full
    /// `forward`.
    fn forward_partial(
        &self,
        tokens: &[u32],
        ctx: &mut InferenceContext,
        num_layers: usize,
    ) -> ModelResult<Tensor> {
        let hiddens = self.run_layers(tokens, ctx, Some(num_layers))?;
        let backend = ctx.backend.as_ref();
        self.compute_logits(hiddens.last().unwrap(), backend)
    }

    fn config(&self) -> &ModelConfig {
        &self.config
    }

    fn architecture(&self) -> Architecture {
        self.architecture
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::cpu::CpuBackend;
    use crate::model::layers::{Attention, AttentionLayer, FeedForward, FfnLayer, RMSNorm};

    fn bf16_bytes(v: f32) -> [u8; 2] {
        let b = v.to_bits();
        [(b >> 16) as u8, (b >> 24) as u8]
    }

    fn bf16_table_model() -> (LlamaModel, Vec<f32>) {
        let mut model = tiny_llama();
        let (vocab, hidden) = (10usize, 8usize);
        model.config.vocab_size = vocab;
        model.config.hidden_size = hidden;
        // Values exactly representable in bf16.
        let vals: Vec<f32> = (0..vocab * hidden).map(|i| i as f32 * 0.25).collect();
        let bytes: Vec<u8> = vals.iter().flat_map(|&v| bf16_bytes(v)).collect();
        model.token_embedding = Tensor::new(bytes, vec![vocab, hidden], DType::BF16).unwrap();
        (model, vals)
    }

    #[test]
    fn embed_rows_bf16_matches_full_dequant() {
        let (model, _) = bf16_table_model();
        let backend = CpuBackend::new();
        let mut full = Tensor::zeros(vec![80], DType::F32);
        backend
            .dequantize(&model.token_embedding, &mut full)
            .unwrap();
        let full = full.as_f32().unwrap().to_vec();

        let got = model.embed_rows(&[7, 0, 7]).unwrap();
        let mut want = Vec::new();
        for t in [7usize, 0, 7] {
            want.extend_from_slice(&full[t * 8..(t + 1) * 8]);
        }
        assert_eq!(got, want);
    }

    #[test]
    fn embed_rows_rejects_out_of_range_token() {
        let (model, _) = bf16_table_model();
        assert!(model.embed_rows(&[10]).is_err());
        assert!(model.embed_rows(&[0, u32::MAX]).is_err());
    }

    fn table_model(vocab: usize, hidden: usize, table: Tensor) -> LlamaModel {
        let mut model = tiny_llama();
        model.config.vocab_size = vocab;
        model.config.hidden_size = hidden;
        model.token_embedding = table;
        model
    }

    fn gather(vals: &[f32], hidden: usize, tokens: &[u32]) -> Vec<f32> {
        tokens
            .iter()
            .flat_map(|&t| vals[t as usize * hidden..(t as usize + 1) * hidden].to_vec())
            .collect()
    }

    #[test]
    fn embed_rows_f32_copies_rows() {
        let (vocab, hidden) = (5usize, 4usize);
        let vals: Vec<f32> = (0..vocab * hidden).map(|i| i as f32 - 7.5).collect();
        let table = Tensor::from_f32(&vals, vec![vocab, hidden]).unwrap();
        let model = table_model(vocab, hidden, table);
        let tokens = [4u32, 1, 4, 0];
        assert_eq!(
            model.embed_rows(&tokens).unwrap(),
            gather(&vals, hidden, &tokens)
        );
    }

    #[test]
    fn embed_rows_f16_converts_rows() {
        let (vocab, hidden) = (6usize, 8usize);
        // Values exactly representable in f16.
        let vals: Vec<f32> = (0..vocab * hidden)
            .map(|i| i as f32 * 0.125 - 3.0)
            .collect();
        let bytes: Vec<u8> = vals
            .iter()
            .flat_map(|&v| half::f16::from_f32(v).to_le_bytes())
            .collect();
        let table = Tensor::new(bytes, vec![vocab, hidden], DType::F16).unwrap();
        let model = table_model(vocab, hidden, table);
        let tokens = [5u32, 2, 0, 2];
        assert_eq!(
            model.embed_rows(&tokens).unwrap(),
            gather(&vals, hidden, &tokens)
        );
    }

    /// Q8_0 table built by hand (block = f16 scale + 32 i8), one block per
    /// row, checked against independently computed `d * q` values.
    fn q8_0_table(vocab: usize, hidden: usize) -> (Tensor, Vec<f32>) {
        let mut bytes = Vec::new();
        let mut vals = Vec::new();
        for b in 0..vocab * hidden / 32 {
            let d = 0.5f32 + b as f32 * 0.25;
            bytes.extend_from_slice(&half::f16::from_f32(d).to_le_bytes());
            for i in 0..32 {
                let q = i as i8 - 16 + b as i8;
                bytes.push(q as u8);
                vals.push(d * q as f32);
            }
        }
        let table = Tensor::new(bytes, vec![vocab, hidden], DType::Q8_0).unwrap();
        (table, vals)
    }

    #[test]
    fn embed_rows_q8_0_dequantizes_rows() {
        let (vocab, hidden) = (4usize, 32usize);
        let (table, vals) = q8_0_table(vocab, hidden);
        let model = table_model(vocab, hidden, table);
        let tokens = [3u32, 0, 3, 1];
        assert_eq!(
            model.embed_rows(&tokens).unwrap(),
            gather(&vals, hidden, &tokens)
        );
    }

    /// Rows that are not whole blocks take the whole-table fallback.
    #[test]
    fn embed_rows_q8_0_partial_block_rows_fall_back() {
        let (vocab, hidden) = (4usize, 16usize);
        let (table, vals) = q8_0_table(vocab, hidden);
        let model = table_model(vocab, hidden, table);
        let tokens = [1u32, 3, 2, 0];
        assert_eq!(
            model.embed_rows(&tokens).unwrap(),
            gather(&vals, hidden, &tokens)
        );
    }

    /// More tokens than one batch: full batches plus a short tail reuse and
    /// then resize the scratch pair without mixing rows up.
    #[test]
    fn embed_rows_spans_multiple_batches() {
        let (model, vals) = bf16_table_model();
        let tokens: Vec<u32> = (0..EMBED_BATCH_ROWS * 2 + 7)
            .map(|i| ((i * 7) % 10) as u32)
            .collect();
        assert_eq!(
            model.embed_rows(&tokens).unwrap(),
            gather(&vals, 8, &tokens)
        );
    }

    #[test]
    fn test_llama_config() {
        let config = ModelConfig::llama_7b();
        assert_eq!(config.vocab_size, 32000);
        assert_eq!(config.hidden_size, 4096);
        assert_eq!(config.num_layers, 32);
        assert_eq!(config.num_heads, 32);
    }

    /// Build a tiny but real 2-layer LLaMA model (hidden=4, vocab=8). Attention
    /// and FFN weights are zero (identity residual — no NaN/softmax edge
    /// cases); the LM head is non-zero so logits are meaningful. Enough to
    /// drive the real layer loop for the early-exit smoke test.
    fn tiny_llama() -> LlamaModel {
        let hidden = 4usize;
        let vocab = 8usize;
        let inter = 8usize;
        let num_layers = 2usize;

        let config = ModelConfig {
            vocab_size: vocab,
            hidden_size: hidden,
            intermediate_size: inter,
            num_layers,
            num_heads: 1,
            num_kv_heads: 1,
            head_dim: hidden,
            key_length: hidden,
            value_length: hidden,
            max_seq_len: 16,
            ..Default::default()
        };

        let zeros_lin =
            |r: usize, c: usize| Linear::new(Tensor::zeros(vec![r, c], DType::F32), None).unwrap();
        let rms = || {
            NormLayer::RMS(
                RMSNorm::new(Tensor::from_f32(&[1.0; 4], vec![hidden]).unwrap(), 1e-5).unwrap(),
            )
        };

        let mut layers = Vec::new();
        for idx in 0..num_layers {
            let attn = AttentionLayer::FullAttention(Attention::new(
                zeros_lin(hidden, hidden),
                zeros_lin(hidden, hidden),
                zeros_lin(hidden, hidden),
                zeros_lin(hidden, hidden),
                1,
                1,
                hidden,
            ));
            let ffn = FfnLayer::Dense(FeedForward::new(
                zeros_lin(hidden, inter),
                zeros_lin(hidden, inter),
                zeros_lin(inter, hidden),
            ));
            layers.push(TransformerLayer {
                attn_norm: rms(),
                attn_layer: attn,
                post_attn_norm: None,
                ffn_norm: rms(),
                ffn_layer: ffn,
                post_ffn_norm: None,
                layer_idx: idx,
                use_parallel_residual: false,
                rope_freq_base_override: 0.0,
                plie_inp_gate: None,
                plie_proj: None,
                plie_post_norm: None,
                layer_output_scale: None,
            });
        }

        // Non-zero token embeddings (ramp) and LM head so logits are non-trivial.
        let embd: Vec<f32> = (0..vocab * hidden).map(|i| (i as f32) * 0.01).collect();
        let token_embedding = Tensor::from_f32(&embd, vec![vocab, hidden]).unwrap();
        let head: Vec<f32> = (0..hidden * vocab)
            .map(|i| (i as f32) * 0.02 - 0.1)
            .collect();
        let output =
            Linear::new(Tensor::from_f32(&head, vec![hidden, vocab]).unwrap(), None).unwrap();

        LlamaModel::new(
            config,
            token_embedding,
            layers,
            rms(),
            output,
            Architecture::Llama,
            None,
            None,
            None,
            0,
        )
        .unwrap()
    }

    #[test]
    fn test_forward_partial_returns_vocab_logits() {
        let model = tiny_llama();
        let backend: Arc<dyn Backend> = Arc::new(CpuBackend::new());

        // Early-exit draft over the first layer only (n < full).
        let mut ctx = model.create_context(Arc::clone(&backend));
        let draft = model.forward_partial(&[1u32, 2, 3], &mut ctx, 1).unwrap();
        assert_eq!(
            draft.as_f32().unwrap().len(),
            model.config.vocab_size,
            "forward_partial must return vocab-sized logits"
        );

        // Full forward for comparison — same vocab-sized shape.
        let mut ctx2 = model.create_context(Arc::clone(&backend));
        let full = model.forward(&[1u32, 2, 3], &mut ctx2).unwrap();
        assert_eq!(full.as_f32().unwrap().len(), model.config.vocab_size);
    }

    #[test]
    fn test_hidden_states_returns_hidden_sized_vector() {
        let model = tiny_llama();
        let backend: Arc<dyn Backend> = Arc::new(CpuBackend::new());
        let mut ctx = model.create_context(Arc::clone(&backend));

        let hidden = model.hidden_states(&[1u32, 2, 3], &mut ctx).unwrap();
        assert_eq!(
            hidden.as_f32().unwrap().len(),
            model.config.hidden_size,
            "hidden_states must return a hidden_size vector, not vocab logits"
        );
        assert_ne!(model.config.hidden_size, model.config.vocab_size);
    }
}
