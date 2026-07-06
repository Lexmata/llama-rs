//! DeepSeek V2/V3 / Kimi K2 model.
//!
//! Single-token autoregressive forward path: token embed → per-layer
//! (input_layernorm → MLA attn + residual → post_attention_layernorm →
//! FFN + residual) → output_norm → lm_head.
//!
//! FFN selection: layers `< first_k_dense_replace` get a dense
//! [FeedForward] (DeepSeek's "dense first layer" trick), the rest get a
//! [DeepSeekMoeLayer].
//!
//! The KV cache is **separate** from `InferenceContext.kv_cache` (an
//! `MlaKvCache`) because MLA stores K with `qk_head_dim` and V with
//! `v_head_dim`, and those two differ for DeepSeek (192 vs 128). The
//! existing `KVCache` assumes both share `head_dim`.

use std::sync::Arc;

use crate::backend::Backend;
use crate::model::config::ModelConfig;
use crate::model::deepseek_moe::DeepSeekMoeLayer;
use crate::model::error::{ModelError, ModelResult};
use crate::model::layers::{FeedForward, Linear, RMSNorm};
use crate::model::mla::MlaLayer;
use crate::model::{Architecture, InferenceContext, Model};
use crate::tensor::{DType, Tensor};

/// FFN variant per layer. Dense for the leading `first_k_dense_replace`
/// layers (DeepSeek V2-Lite/V3/Kimi K2 all use 1), MoE for the rest.
// One instance per layer; boxing the large MoE variant would complicate
// every access site for no measurable win at that count.
#[allow(clippy::large_enum_variant)]
#[derive(Debug)]
pub enum DeepSeekFfn {
    Dense(FeedForward),
    Moe(DeepSeekMoeLayer),
}

/// One transformer block: input norm + MLA attn + residual + post-attn norm
/// + FFN (dense or MoE) + residual.
#[derive(Debug)]
pub struct DeepSeekLayer {
    pub input_layernorm: RMSNorm,
    pub mla: MlaLayer,
    pub post_attention_layernorm: RMSNorm,
    pub ffn: DeepSeekFfn,
}

/// MLA-aware KV cache. One `(K, V)` pair per layer; per-layer
/// `K: [num_heads, max_seq, qk_head_dim]`, `V: [num_heads, max_seq, v_head_dim]`.
#[derive(Debug)]
pub struct MlaKvCache {
    pub k_cache: Vec<Tensor>,
    pub v_cache: Vec<Tensor>,
    pub seq_len: usize,
    pub max_seq_len: usize,
}

impl MlaKvCache {
    pub fn new(
        num_layers: usize,
        num_heads: usize,
        max_seq: usize,
        qk_head_dim: usize,
        v_head_dim: usize,
    ) -> Self {
        let k_cache: Vec<Tensor> = (0..num_layers)
            .map(|_| Tensor::zeros(vec![num_heads, max_seq, qk_head_dim], DType::F32))
            .collect();
        let v_cache: Vec<Tensor> = (0..num_layers)
            .map(|_| Tensor::zeros(vec![num_heads, max_seq, v_head_dim], DType::F32))
            .collect();
        Self {
            k_cache,
            v_cache,
            seq_len: 0,
            max_seq_len: max_seq,
        }
    }

    pub fn reset(&mut self) {
        self.seq_len = 0;
    }
}

/// Full DeepSeek V2/V3 / Kimi K2 model.
pub struct DeepSeekModel {
    config: ModelConfig,
    architecture: Architecture,
    token_embd: Tensor,
    layers: Vec<DeepSeekLayer>,
    output_norm: RMSNorm,
    lm_head: Linear,
}

impl std::fmt::Debug for DeepSeekModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DeepSeekModel")
            .field("architecture", &self.architecture)
            .field("num_layers", &self.layers.len())
            .field("hidden_size", &self.config.hidden_size)
            .field("num_heads", &self.config.num_heads)
            .field("vocab_size", &self.config.vocab_size)
            .finish_non_exhaustive()
    }
}

impl DeepSeekModel {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        config: ModelConfig,
        architecture: Architecture,
        token_embd: Tensor,
        layers: Vec<DeepSeekLayer>,
        output_norm: RMSNorm,
        lm_head: Linear,
    ) -> ModelResult<Self> {
        if !architecture.uses_mla() {
            return Err(ModelError::ConfigError(format!(
                "DeepSeekModel requires an MLA architecture, got {architecture:?}"
            )));
        }
        if !config.mla.is_active() {
            return Err(ModelError::ConfigError(
                "DeepSeekModel requires active MLA config (kv_lora_rank > 0)".into(),
            ));
        }
        if layers.len() != config.num_layers {
            return Err(ModelError::ConfigError(format!(
                "expected {} layers, got {}",
                config.num_layers,
                layers.len()
            )));
        }
        let token_embd_shape = token_embd.shape();
        if token_embd_shape != [config.vocab_size, config.hidden_size]
            && token_embd_shape != [config.hidden_size, config.vocab_size]
        {
            return Err(ModelError::ConfigError(format!(
                "token_embd shape {:?} doesn't match vocab x hidden ({} x {})",
                token_embd_shape, config.vocab_size, config.hidden_size
            )));
        }
        Ok(Self {
            config,
            architecture,
            token_embd,
            layers,
            output_norm,
            lm_head,
        })
    }

    pub fn config(&self) -> &ModelConfig {
        &self.config
    }

    pub fn layers(&self) -> &[DeepSeekLayer] {
        &self.layers
    }

    /// Allocate an MLA-aware KV cache sized for this model.
    pub fn create_mla_cache(&self) -> MlaKvCache {
        MlaKvCache::new(
            self.config.num_layers,
            self.config.num_heads,
            self.config.max_seq_len,
            self.config.mla.qk_head_dim(),
            self.config.mla.v_head_dim,
        )
    }

    /// Look up token embedding. token_embd is stored as
    /// `[vocab_size, hidden_size]` in PyTorch convention.
    fn embed_token(&self, token: u32) -> ModelResult<Tensor> {
        let token_idx = token as usize;
        if token_idx >= self.config.vocab_size {
            return Err(ModelError::InvalidMetadata {
                key: "token".into(),
                message: format!("Token id {token} >= vocab_size {}", self.config.vocab_size),
            });
        }
        let hidden = self.config.hidden_size;
        let embd_data = self.token_embd.as_f32()?;
        // PyTorch: [vocab, hidden] row-major. Row `token_idx` is the embedding.
        let src = token_idx * hidden;
        Tensor::from_f32(&embd_data[src..src + hidden], vec![hidden])
            .map_err(|e| ModelError::ConfigError(format!("Tensor::from_f32 in embed_token: {e}")))
    }

    /// Compute logits from a final hidden state of shape `[hidden_size]`.
    fn compute_logits(&self, hidden: &Tensor, backend: &dyn Backend) -> ModelResult<Tensor> {
        let mut logits = Tensor::zeros(vec![self.config.vocab_size], DType::F32);
        self.lm_head
            .forward(hidden, &mut logits, backend)
            .map_err(ModelError::Backend)?;
        Ok(logits)
    }

    /// Run one token through one transformer layer.
    ///
    /// `position` is the slot in the cache to write (and the position
    /// argument passed to YaRN).
    fn forward_layer(
        &self,
        layer_idx: usize,
        hidden: &mut Tensor,
        cache: &mut MlaKvCache,
        position: usize,
        backend: &dyn Backend,
    ) -> ModelResult<()> {
        let layer = &self.layers[layer_idx];
        let hidden_size = self.config.hidden_size;

        // ---- Attention block: norm -> MLA -> residual ----
        let mut h_norm = Tensor::zeros(vec![hidden_size], DType::F32);
        layer
            .input_layernorm
            .forward(hidden, &mut h_norm, backend)
            .map_err(ModelError::Backend)?;

        let mut attn_out = Tensor::zeros(vec![hidden_size], DType::F32);
        layer.mla.forward(
            &h_norm,
            &mut attn_out,
            &mut cache.k_cache[layer_idx],
            &mut cache.v_cache[layer_idx],
            position,
            backend,
            self.config.norm_eps,
        )?;

        {
            let h_data = hidden.as_f32_mut()?;
            let a_data = attn_out.as_f32()?;
            for (h, &a) in h_data.iter_mut().zip(a_data.iter()) {
                *h += a;
            }
        }

        // ---- FFN block: norm -> (dense | MoE) -> residual ----
        let mut h_norm2 = Tensor::zeros(vec![hidden_size], DType::F32);
        layer
            .post_attention_layernorm
            .forward(hidden, &mut h_norm2, backend)
            .map_err(ModelError::Backend)?;

        let ffn_out = match &layer.ffn {
            DeepSeekFfn::Dense(ffn) => {
                let mut out = Tensor::zeros(vec![hidden_size], DType::F32);
                ffn.forward(&h_norm2, &mut out, backend)
                    .map_err(ModelError::Backend)?;
                out
            }
            DeepSeekFfn::Moe(moe) => moe.forward(&h_norm2, backend)?,
        };

        {
            let h_data = hidden.as_f32_mut()?;
            let f_data = ffn_out.as_f32()?;
            for (h, &f) in h_data.iter_mut().zip(f_data.iter()) {
                *h += f;
            }
        }

        Ok(())
    }
}

impl Model for DeepSeekModel {
    fn create_context(&self, backend: Arc<dyn Backend>) -> InferenceContext {
        // The standard kv_cache stays unused (MLA K/V head dims differ);
        // attention state lives in the context's mla_cache instead.
        let mut ctx = InferenceContext::new(&self.config, backend);
        ctx.mla_cache = Some(MlaKvCache::new(
            self.config.num_layers,
            self.config.num_heads,
            self.config.max_seq_len,
            self.config.mla.qk_head_dim(),
            self.config.mla.v_head_dim,
        ));
        ctx
    }

    fn forward(&self, tokens: &[u32], ctx: &mut InferenceContext) -> ModelResult<Tensor> {
        let backend = Arc::clone(&ctx.backend);
        let cache = ctx.mla_cache.as_mut().ok_or_else(|| {
            ModelError::ConfigError(
                "DeepSeekModel requires an InferenceContext with an MLA cache \
                 (create it via DeepSeekModel::create_context)"
                    .into(),
            )
        })?;
        let logits = self.forward_with_mla_cache(tokens, cache, backend.as_ref())?;
        ctx.position = cache.seq_len;
        Ok(logits)
    }

    fn config(&self) -> &ModelConfig {
        &self.config
    }

    fn architecture(&self) -> Architecture {
        self.architecture
    }
}

impl DeepSeekModel {
    /// MLA-aware forward — feeds tokens through the model one at a time,
    /// extending `cache.seq_len` after each token. Returns the logits for
    /// the *last* token (matches the pattern used by `LlamaModel::forward`).
    pub fn forward_with_mla_cache(
        &self,
        tokens: &[u32],
        cache: &mut MlaKvCache,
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

        let mut last_hidden = Tensor::zeros(vec![self.config.hidden_size], DType::F32);
        for (offset, &token) in tokens.iter().enumerate() {
            let position = cache.seq_len + offset;
            let mut hidden = self.embed_token(token)?;

            for layer_idx in 0..self.config.num_layers {
                self.forward_layer(layer_idx, &mut hidden, cache, position, backend)?;
            }

            last_hidden = hidden;
        }
        cache.seq_len += tokens.len();

        let mut hidden_normed = Tensor::zeros(vec![self.config.hidden_size], DType::F32);
        self.output_norm
            .forward(&last_hidden, &mut hidden_normed, backend)
            .map_err(ModelError::Backend)?;

        self.compute_logits(&hidden_normed, backend)
    }
}

/// Slice a batched expert tensor (`[n_experts, out, in]` expert-major) into
/// per-expert GGUF-convention `[in, out]` tensors, preserving the dtype
/// (F32 / BF16 / F16). The bytes of each PyTorch row-major `[out, in]`
/// block are identical to GGML column-major `[in, out]`, so this is a
/// chunked byte copy with a shape stamp.
fn split_experts(batched: &Tensor, n_experts: usize, in_dim: usize) -> ModelResult<Vec<Tensor>> {
    let numel = batched.numel();
    if n_experts == 0 || !numel.is_multiple_of(n_experts) {
        return Err(ModelError::ConfigError(format!(
            "batched expert tensor numel {numel} not divisible by {n_experts} experts"
        )));
    }
    let per = numel / n_experts;
    if !per.is_multiple_of(in_dim) {
        return Err(ModelError::ConfigError(format!(
            "expert tensor size {per} not divisible by in_dim {in_dim}"
        )));
    }
    let out_dim = per / in_dim;
    let bytes = batched.data();
    let per_bytes = bytes.len() / n_experts;
    bytes
        .chunks_exact(per_bytes)
        .map(|c| {
            Ok(Tensor::new(
                c.to_vec(),
                vec![in_dim, out_dim],
                batched.dtype(),
            )?)
        })
        .collect()
}

/// Convert a tensor consumed as raw f32 (embedding table, router) to F32.
/// Handles half precision directly and quantized dtypes (GGUF embeddings are
/// typically K-quants) via the CPU dequantizer.
fn tensor_to_f32(t: Tensor) -> ModelResult<Tensor> {
    let shape = t.shape().to_vec();
    let f32_data: Vec<f32> = match t.dtype() {
        DType::F32 => return Ok(t),
        DType::BF16 => t
            .data()
            .chunks_exact(2)
            .map(|c| half::bf16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32())
            .collect(),
        DType::F16 => t
            .data()
            .chunks_exact(2)
            .map(|c| half::f16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32())
            .collect(),
        d if d.is_quantized() => {
            let mut out = Tensor::zeros(vec![t.numel()], DType::F32);
            crate::backend::cpu::CpuBackend::new()
                .dequantize(&t, &mut out)
                .map_err(ModelError::Backend)?;
            return Ok(out.reshape(shape)?);
        }
        other => {
            return Err(ModelError::ConfigError(format!(
                "cannot convert {other:?} tensor to F32"
            )));
        }
    };
    Ok(Tensor::from_f32(&f32_data, shape)?)
}

/// Assemble a [`DeepSeekModel`] from any [`ModelSource`].
///
/// Today this serves the SafeTensors path (V2-Lite / V3 / Kimi K2 tensor
/// names via `TensorNameMapper`); the GGUF path joins once the GGUF loader
/// parses MLA metadata into `ModelConfig`.
pub fn build_deepseek_model(source: &dyn crate::model::ModelSource) -> ModelResult<DeepSeekModel> {
    let config = source.config().clone();
    let architecture = source.architecture();
    let mla = config.mla;
    let hidden = config.hidden_size;
    let num_heads = config.num_heads;
    let eps = config.norm_eps;

    let rc = &config.rope_config;
    let yarn = crate::model::rope_yarn::YarnParams {
        freq_base: rc.freq_base,
        factor: rc.freq_scale,
        original_max_position_embeddings: rc.original_max_position_embeddings as f32,
        beta_fast: rc.yarn_beta_fast,
        beta_slow: rc.yarn_beta_slow,
        mscale: rc.yarn_mscale,
        mscale_all_dim: rc.yarn_mscale_all_dim,
    };

    // embed_token reads raw f32 rows; convert once (vocab × hidden only).
    let token_embd = tensor_to_f32(source.load_tensor("token_embd.weight")?)?;

    let moe_cfg = &config.deepseek_moe;
    let mut layers = Vec::with_capacity(config.num_layers);
    for layer_idx in 0..config.num_layers {
        let p = format!("blk.{layer_idx}");
        let norm = |name: &str| -> ModelResult<RMSNorm> {
            RMSNorm::new(source.load_tensor(&format!("{p}.{name}"))?, eps)
        };
        let linear = |name: &str| -> ModelResult<Linear> {
            Linear::new(source.load_tensor(&format!("{p}.{name}"))?, None)
        };

        let input_layernorm = norm("attn_norm.weight")?;
        let post_attention_layernorm = norm("ffn_norm.weight")?;

        // Q path: LoRA triple (V3 / Kimi K2) or direct q_proj (V2-Lite).
        let (q_proj, q_a_proj, q_a_norm, q_b_proj) =
            if let Some(qa) = source.try_load_tensor(&format!("{p}.attn_q_a.weight")) {
                (
                    None,
                    Some(Linear::new(qa, None)?),
                    Some(norm("attn_q_a_norm.weight")?),
                    Some(linear("attn_q_b.weight")?),
                )
            } else {
                (Some(linear("attn_q.weight")?), None, None, None)
            };

        let mla_layer = MlaLayer::new(
            mla,
            num_heads,
            q_proj,
            q_a_proj,
            q_a_norm,
            q_b_proj,
            linear("attn_kv_a_mqa.weight")?,
            norm("attn_kv_a_norm.weight")?,
            linear("attn_kv_b.weight")?,
            linear("attn_output.weight")?,
            yarn,
        )?;

        let is_moe = config.num_experts > 0
            && layer_idx >= moe_cfg.first_k_dense_replace
            && layer_idx.is_multiple_of(moe_cfg.moe_layer_freq.max(1));
        let ffn = if is_moe {
            let n_exp = config.num_experts;
            // Router bytes are expert-major [n_experts, hidden] in both
            // formats; shape metadata may say [hidden, n_experts], so restamp.
            // Routing math reads raw f32, so convert (n_experts × hidden only).
            let router = tensor_to_f32(source.load_tensor(&format!("{p}.ffn_gate_inp.weight"))?)?
                .reshape(vec![n_exp, hidden])?;
            let routing_bias = source.try_load_tensor(&format!("{p}.exp_probs_b.bias"));

            let gate_b = source.load_tensor(&format!("{p}.ffn_gate_exps.weight"))?;
            let up_b = source.load_tensor(&format!("{p}.ffn_up_exps.weight"))?;
            let down_b = source.load_tensor(&format!("{p}.ffn_down_exps.weight"))?;
            let gates = split_experts(&gate_b, n_exp, hidden)?;
            let ups = split_experts(&up_b, n_exp, hidden)?;
            // down_proj is [inter, hidden]: in_dim is the expert intermediate.
            let e_inter = gates
                .first()
                .map(|t| t.shape()[1])
                .ok_or_else(|| ModelError::ConfigError("MoE layer with 0 experts".into()))?;
            let downs = split_experts(&down_b, n_exp, e_inter)?;

            let routed: Vec<crate::model::moe::MoeExpert> = gates
                .into_iter()
                .zip(ups)
                .zip(downs)
                .map(|((g, u), d)| crate::model::moe::MoeExpert {
                    gate_proj: g,
                    up_proj: u,
                    down_proj: d,
                    use_gelu: false,
                })
                .collect();

            // HF fuses the shared experts into single tensors
            // ([hidden, n_shared*inter]); one merged MoeExpert is
            // mathematically identical since down_proj sums contributions.
            let shared = if moe_cfg.n_shared_experts > 0 {
                vec![crate::model::moe::MoeExpert {
                    gate_proj: source.load_tensor(&format!("{p}.ffn_gate_shexp.weight"))?,
                    up_proj: source.load_tensor(&format!("{p}.ffn_up_shexp.weight"))?,
                    down_proj: source.load_tensor(&format!("{p}.ffn_down_shexp.weight"))?,
                    use_gelu: false,
                }]
            } else {
                Vec::new()
            };

            DeepSeekFfn::Moe(DeepSeekMoeLayer::new(
                moe_cfg.clone(),
                hidden,
                n_exp,
                config.num_experts_per_token,
                router,
                routing_bias,
                routed,
                shared,
            )?)
        } else {
            DeepSeekFfn::Dense(FeedForward::new(
                linear("ffn_gate.weight")?,
                linear("ffn_up.weight")?,
                linear("ffn_down.weight")?,
            ))
        };

        layers.push(DeepSeekLayer {
            input_layernorm,
            mla: mla_layer,
            post_attention_layernorm,
            ffn,
        });
    }

    let output_norm = RMSNorm::new(source.load_tensor("output_norm.weight")?, eps)?;
    let lm_head = Linear::new(source.load_tensor("output.weight")?, None)?;

    DeepSeekModel::new(
        config,
        architecture,
        token_embd,
        layers,
        output_norm,
        lm_head,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::cpu::CpuBackend;
    use crate::model::config::{DeepSeekMoeConfig, MlaConfig, ScoringFunc, TopkMethod};
    use crate::model::moe::MoeExpert;
    use crate::model::rope_yarn::YarnParams;

    fn const_linear(shape: Vec<usize>, value: f32) -> Linear {
        let n: usize = shape.iter().product();
        let t = Tensor::from_f32(&vec![value; n], shape).unwrap();
        Linear::new(t, None).unwrap()
    }

    fn const_norm(dim: usize, w: f32) -> RMSNorm {
        let t = Tensor::from_f32(&vec![w; dim], vec![dim]).unwrap();
        RMSNorm::new(t, 1e-6).unwrap()
    }

    /// Smallest possible DeepSeek-shaped model: 2 layers, 2 heads, hidden=8,
    /// kv_lora=4, qk_nope=4, qk_rope=2, v_head=4. Layer 0 = dense FFN,
    /// layer 1 = MoE with 2 routed experts + 0 shared.
    fn tiny_deepseek_model() -> (DeepSeekModel, ModelConfig) {
        let hidden = 8;
        let vocab = 16;
        let num_layers = 2;
        let num_heads = 2;
        let mla = MlaConfig {
            q_lora_rank: None,
            kv_lora_rank: 4,
            qk_nope_head_dim: 4,
            qk_rope_head_dim: 2,
            v_head_dim: 4,
        };
        let qk_head_dim = mla.qk_head_dim();

        let mut config = ModelConfig {
            vocab_size: vocab,
            hidden_size: hidden,
            intermediate_size: 16,
            num_layers,
            num_heads,
            num_kv_heads: num_heads,
            head_dim: qk_head_dim,
            max_seq_len: 8,
            norm_eps: 1e-6,
            ..ModelConfig::default()
        };
        config.mla = mla;
        config.deepseek_moe = DeepSeekMoeConfig {
            n_shared_experts: 0,
            first_k_dense_replace: 1,
            moe_layer_freq: 1,
            routed_scaling_factor: 1.0,
            scoring_func: ScoringFunc::Softmax,
            topk_method: TopkMethod::Greedy,
            norm_topk_prob: false,
            n_group: 1,
            topk_group: 1,
        };
        config.num_experts = 2;
        config.num_experts_per_token = 1;
        config.expert_intermediate_size = 8;

        let yarn = YarnParams {
            freq_base: 10_000.0,
            factor: 1.0,
            original_max_position_embeddings: 4096.0,
            beta_fast: 32.0,
            beta_slow: 1.0,
            mscale: 1.0,
            mscale_all_dim: 1.0,
        };

        let token_embd = Tensor::from_f32(
            &(0..vocab * hidden)
                .map(|i| (i as f32) * 0.001)
                .collect::<Vec<_>>(),
            vec![vocab, hidden],
        )
        .unwrap();
        let lm_head = const_linear(vec![hidden, vocab], 0.01);
        let output_norm = const_norm(hidden, 1.0);

        let mut layers = Vec::with_capacity(num_layers);
        for layer_idx in 0..num_layers {
            let q_proj = const_linear(vec![hidden, num_heads * qk_head_dim], 0.02);
            let kv_a = const_linear(vec![hidden, mla.kv_lora_rank + mla.qk_rope_head_dim], 0.03);
            let kv_a_norm = const_norm(mla.kv_lora_rank, 1.0);
            let kv_b = const_linear(
                vec![
                    mla.kv_lora_rank,
                    num_heads * (mla.qk_nope_head_dim + mla.v_head_dim),
                ],
                0.04,
            );
            let o_proj = const_linear(vec![num_heads * mla.v_head_dim, hidden], 0.05);
            let mla_layer = MlaLayer::new(
                mla,
                num_heads,
                Some(q_proj),
                None,
                None,
                None,
                kv_a,
                kv_a_norm,
                kv_b,
                o_proj,
                yarn,
            )
            .unwrap();

            let input_layernorm = const_norm(hidden, 1.0);
            let post_attention_layernorm = const_norm(hidden, 1.0);

            let ffn = if layer_idx < config.deepseek_moe.first_k_dense_replace {
                // Dense FFN: gate, up, down
                let w_gate = const_linear(vec![hidden, config.intermediate_size], 0.02);
                let w_up = const_linear(vec![hidden, config.intermediate_size], 0.03);
                let w_down = const_linear(vec![config.intermediate_size, hidden], 0.04);
                DeepSeekFfn::Dense(FeedForward::new(w_gate, w_up, w_down))
            } else {
                let router_weight = Tensor::from_f32(
                    &vec![0.1_f32; config.num_experts * hidden],
                    vec![config.num_experts, hidden],
                )
                .unwrap();
                let mut routed_experts: Vec<MoeExpert> = (0..config.num_experts)
                    .map(|_| MoeExpert::new(hidden, config.expert_intermediate_size))
                    .collect();
                for expert in &mut routed_experts {
                    for proj in [&mut expert.gate_proj, &mut expert.up_proj] {
                        let n = proj.numel();
                        let data = proj.as_f32_mut().unwrap();
                        for v in data.iter_mut().take(n) {
                            *v = 0.05;
                        }
                    }
                    let n = expert.down_proj.numel();
                    let data = expert.down_proj.as_f32_mut().unwrap();
                    for v in data.iter_mut().take(n) {
                        *v = 0.05;
                    }
                }
                let moe = DeepSeekMoeLayer::new(
                    config.deepseek_moe.clone(),
                    hidden,
                    config.num_experts,
                    config.num_experts_per_token,
                    router_weight,
                    None,
                    routed_experts,
                    vec![],
                )
                .unwrap();
                DeepSeekFfn::Moe(moe)
            };

            layers.push(DeepSeekLayer {
                input_layernorm,
                mla: mla_layer,
                post_attention_layernorm,
                ffn,
            });
        }

        let model = DeepSeekModel::new(
            config.clone(),
            Architecture::DeepSeekV2,
            token_embd,
            layers,
            output_norm,
            lm_head,
        )
        .unwrap();
        (model, config)
    }

    #[test]
    fn rejects_non_mla_architecture() {
        let yarn = YarnParams {
            freq_base: 10_000.0,
            factor: 1.0,
            original_max_position_embeddings: 4096.0,
            beta_fast: 32.0,
            beta_slow: 1.0,
            mscale: 1.0,
            mscale_all_dim: 1.0,
        };
        let _ = yarn;
        let mut config = ModelConfig::default();
        config.num_layers = 0;
        config.vocab_size = 4;
        config.hidden_size = 4;
        let token_embd = Tensor::from_f32(&vec![0.0_f32; 16], vec![4, 4]).unwrap();
        let output_norm = const_norm(4, 1.0);
        let lm_head = const_linear(vec![4, 4], 0.0);
        let err = DeepSeekModel::new(
            config,
            Architecture::Llama, // not MLA
            token_embd,
            vec![],
            output_norm,
            lm_head,
        )
        .unwrap_err();
        match err {
            ModelError::ConfigError(_) => {}
            other => panic!("unexpected error: {other:?}"),
        }
    }

    #[test]
    fn forward_one_token_returns_vocab_logits() {
        let (model, cfg) = tiny_deepseek_model();
        let backend = CpuBackend::default();
        let mut cache = model.create_mla_cache();
        let logits = model
            .forward_with_mla_cache(&[3], &mut cache, &backend)
            .unwrap();
        assert_eq!(logits.shape(), &[cfg.vocab_size]);
        assert!(logits.as_f32().unwrap().iter().all(|v| v.is_finite()));
        assert_eq!(cache.seq_len, 1);
    }

    #[test]
    fn forward_extends_cache_across_calls() {
        let (model, _cfg) = tiny_deepseek_model();
        let backend = CpuBackend::default();
        let mut cache = model.create_mla_cache();
        let _ = model
            .forward_with_mla_cache(&[1], &mut cache, &backend)
            .unwrap();
        let _ = model
            .forward_with_mla_cache(&[2], &mut cache, &backend)
            .unwrap();
        assert_eq!(cache.seq_len, 2);
    }

    #[test]
    fn rejects_overflow_of_max_seq() {
        let (model, _cfg) = tiny_deepseek_model();
        let backend = CpuBackend::default();
        let mut cache = MlaKvCache::new(
            model.config.num_layers,
            model.config.num_heads,
            /*max_seq=*/ 1,
            model.config.mla.qk_head_dim(),
            model.config.mla.v_head_dim,
        );
        let err = model
            .forward_with_mla_cache(&[1, 2], &mut cache, &backend)
            .unwrap_err();
        match err {
            ModelError::ContextLengthExceeded { current, max } => {
                assert_eq!(current, 2);
                assert_eq!(max, 1);
            }
            other => panic!("unexpected: {other:?}"),
        }
    }

    /// In-memory ModelSource serving tensors under the loader's internal
    /// names, shaped exactly as SafeTensorsLoader delivers them (2D weights
    /// transposed to GGML [in, out]; router as [hidden, n_experts]; batched
    /// expert tensors as [n_experts, out, in] expert-major).
    struct MockSource {
        config: ModelConfig,
        tensors: std::collections::HashMap<String, Tensor>,
    }

    impl crate::model::ModelSource for MockSource {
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
            self.try_load_tensor(name)
                .ok_or_else(|| ModelError::MissingTensor(name.to_string()))
        }
        fn try_load_tensor(&self, name: &str) -> Option<Tensor> {
            self.tensors.get(name).cloned()
        }
    }

    fn const_tensor(shape: Vec<usize>, value: f32) -> Tensor {
        let n: usize = shape.iter().product();
        Tensor::from_f32(&vec![value; n], shape).unwrap()
    }

    /// Same dims as `tiny_deepseek_model()`, but expressed as raw named
    /// tensors the way the SafeTensors path provides them.
    fn mock_source() -> MockSource {
        let (_, config) = tiny_deepseek_model();
        let hidden = config.hidden_size;
        let vocab = config.vocab_size;
        let heads = config.num_heads;
        let mla = config.mla;
        let qk = mla.qk_head_dim();
        let inter = config.intermediate_size;
        let e_inter = config.expert_intermediate_size;
        let n_exp = config.num_experts;

        let mut t = std::collections::HashMap::new();
        let embd: Vec<f32> = (0..vocab * hidden).map(|i| (i as f32) * 0.001).collect();
        t.insert(
            "token_embd.weight".into(),
            Tensor::from_f32(&embd, vec![vocab, hidden]).unwrap(),
        );
        t.insert("output_norm.weight".into(), const_tensor(vec![hidden], 1.0));
        t.insert(
            "output.weight".into(),
            const_tensor(vec![hidden, vocab], 0.01),
        );

        for layer in 0..config.num_layers {
            let p = format!("blk.{layer}");
            t.insert(
                format!("{p}.attn_norm.weight"),
                const_tensor(vec![hidden], 1.0),
            );
            t.insert(
                format!("{p}.ffn_norm.weight"),
                const_tensor(vec![hidden], 1.0),
            );
            t.insert(
                format!("{p}.attn_q.weight"),
                const_tensor(vec![hidden, heads * qk], 0.02),
            );
            t.insert(
                format!("{p}.attn_kv_a_mqa.weight"),
                const_tensor(vec![hidden, mla.kv_lora_rank + mla.qk_rope_head_dim], 0.03),
            );
            t.insert(
                format!("{p}.attn_kv_a_norm.weight"),
                const_tensor(vec![mla.kv_lora_rank], 1.0),
            );
            t.insert(
                format!("{p}.attn_kv_b.weight"),
                const_tensor(
                    vec![
                        mla.kv_lora_rank,
                        heads * (mla.qk_nope_head_dim + mla.v_head_dim),
                    ],
                    0.04,
                ),
            );
            t.insert(
                format!("{p}.attn_output.weight"),
                const_tensor(vec![heads * mla.v_head_dim, hidden], 0.05),
            );

            if layer < config.deepseek_moe.first_k_dense_replace {
                t.insert(
                    format!("{p}.ffn_gate.weight"),
                    const_tensor(vec![hidden, inter], 0.02),
                );
                t.insert(
                    format!("{p}.ffn_up.weight"),
                    const_tensor(vec![hidden, inter], 0.03),
                );
                t.insert(
                    format!("{p}.ffn_down.weight"),
                    const_tensor(vec![inter, hidden], 0.04),
                );
            } else {
                // Router: SafeTensorsLoader transposes HF [n_exp, hidden] to
                // [hidden, n_exp] (metadata only; bytes are row-per-expert).
                t.insert(
                    format!("{p}.ffn_gate_inp.weight"),
                    const_tensor(vec![hidden, n_exp], 0.1),
                );
                t.insert(
                    format!("{p}.ffn_gate_exps.weight"),
                    const_tensor(vec![n_exp, e_inter, hidden], 0.02),
                );
                t.insert(
                    format!("{p}.ffn_up_exps.weight"),
                    const_tensor(vec![n_exp, e_inter, hidden], 0.03),
                );
                t.insert(
                    format!("{p}.ffn_down_exps.weight"),
                    const_tensor(vec![n_exp, hidden, e_inter], 0.04),
                );
            }
        }
        MockSource { config, tensors: t }
    }

    /// Engine-path integration: build from a ModelSource, then drive through
    /// the Model trait (create_context → forward with ctx-held MLA cache),
    /// exactly as Engine::generate does.
    #[test]
    fn test_build_from_source_and_trait_forward() {
        let source = mock_source();
        let model = build_deepseek_model(&source).unwrap();

        let backend: Arc<dyn Backend> = Arc::new(CpuBackend::new());
        let mut ctx = model.create_context(backend);
        assert!(
            ctx.mla_cache.is_some(),
            "create_context must allocate the MLA cache"
        );

        // Prefill two tokens through the trait entry point.
        let logits = Model::forward(&model, &[1, 2], &mut ctx).unwrap();
        let l = logits.as_f32().unwrap();
        assert_eq!(l.len(), source.config.vocab_size);
        assert!(l.iter().all(|v| v.is_finite()), "logits must be finite");
        assert_eq!(ctx.position, 2);

        // Autoregressive continuation with a single token.
        let logits2 = Model::forward(&model, &[3], &mut ctx).unwrap();
        assert!(logits2.as_f32().unwrap().iter().all(|v| v.is_finite()));
        assert_eq!(ctx.position, 3);
    }
}
