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
        // Use the existing InferenceContext but keep its standard kv_cache
        // empty (zero layers) — DeepSeekModel routes attention through its
        // own MlaKvCache which lives outside the trait. Callers that want
        // multi-token forward must use `forward_with_mla_cache` directly.
        InferenceContext::new(&self.config, backend)
    }

    fn forward(&self, _tokens: &[u32], _ctx: &mut InferenceContext) -> ModelResult<Tensor> {
        Err(ModelError::ConfigError(
            "DeepSeekModel requires forward_with_mla_cache (separate MLA cache); the standard \
             Model::forward path uses InferenceContext.kv_cache which is not MLA-shaped"
                .into(),
        ))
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
}
