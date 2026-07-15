//! HuggingFace config.json parser
//!
//! Parses the `config.json` file that accompanies HuggingFace Optimum ONNX exports
//! and SafeTensors models into the internal `ModelConfig` type.

use std::path::Path;

use crate::model::{
    ActivationType, Architecture, DeepSeekMoeConfig, MlaConfig, ModelConfig, RopeConfig,
    RopeScalingType, RopeType, ScoringFunc, TopkMethod,
};

use super::error::{ModelError, ModelResult};

/// Parsed HuggingFace config.json
#[derive(Debug, Clone, serde::Deserialize)]
pub struct HfConfig {
    /// Model type identifier (e.g., "llama", "mistral", "qwen2")
    pub model_type: Option<String>,

    /// Vocabulary size
    pub vocab_size: Option<usize>,

    /// Hidden size / embedding dimension
    pub hidden_size: Option<usize>,

    /// Intermediate (FFN) size
    pub intermediate_size: Option<usize>,

    /// Number of hidden layers
    pub num_hidden_layers: Option<usize>,

    /// Number of attention heads
    pub num_attention_heads: Option<usize>,

    /// Number of key-value heads (for GQA)
    pub num_key_value_heads: Option<usize>,

    /// Maximum position embeddings
    pub max_position_embeddings: Option<usize>,

    /// RMS normalization epsilon
    pub rms_norm_eps: Option<f32>,

    /// RoPE theta (frequency base)
    pub rope_theta: Option<f32>,

    /// RoPE scaling configuration
    pub rope_scaling: Option<RopeScalingConfig>,

    /// Whether to tie word embeddings (input and output)
    pub tie_word_embeddings: Option<bool>,

    /// Hidden activation function
    pub hidden_act: Option<String>,

    /// Whether attention uses bias
    #[serde(default)]
    pub attention_bias: bool,

    /// Whether MLP uses bias
    #[serde(default)]
    pub mlp_bias: bool,

    /// Head dimension (explicit override, rare)
    pub head_dim: Option<usize>,

    /// BOS token ID
    pub bos_token_id: Option<u32>,

    /// EOS token ID
    pub eos_token_id: Option<serde_json::Value>,

    // Gemma 4 architecture fields
    /// Per-layer sliding window attention pattern (Gemma 4)
    #[serde(default)]
    pub sliding_window_pattern: Option<Vec<bool>>,

    /// Number of KV shared layers (Gemma 4)
    #[serde(default)]
    pub num_key_value_shared_layers: Option<usize>,

    /// Per-layer input embedding dimension (Gemma 4 PLIE)
    #[serde(default)]
    pub n_embd_per_layer: Option<usize>,

    /// SWA head dimension (Gemma 4)
    #[serde(default)]
    pub head_dim_swa: Option<usize>,

    /// SWA RoPE frequency base (Gemma 4)
    #[serde(default)]
    pub rope_theta_swa: Option<f32>,

    /// Sliding window size
    #[serde(default)]
    pub sliding_window: Option<usize>,

    /// Final logit softcapping value (Gemma 4: 30.0)
    #[serde(default)]
    pub final_logit_softcapping: Option<f32>,

    /// Partial rotary factor for global attention (Gemma 4: 0.25)
    /// Parsed from rope_parameters.full_attention.partial_rotary_factor
    #[serde(default)]
    pub partial_rotary_factor: Option<f32>,

    /// Hidden activation function name (alternative to hidden_act, used by Gemma 4)
    #[serde(default)]
    pub hidden_activation: Option<String>,

    // ---------------------------------------------------------------------
    // Multi-head Latent Attention (MLA) — DeepSeek V2/V3 / Kimi K2.
    // All fields default to `None` and stay inactive for non-MLA architectures.
    // ---------------------------------------------------------------------
    /// Q-LoRA rank (V2-Lite: null/None — direct q_proj; V3 / Kimi K2: 1536).
    #[serde(default)]
    pub q_lora_rank: Option<usize>,
    /// KV-LoRA rank (compressed latent dim cached per token).
    #[serde(default)]
    pub kv_lora_rank: Option<usize>,
    /// Per-head dimension of the non-positional Q/K split.
    #[serde(default)]
    pub qk_nope_head_dim: Option<usize>,
    /// Per-head dimension of the rotary Q/K split.
    #[serde(default)]
    pub qk_rope_head_dim: Option<usize>,
    /// Per-head value dimension. Differs from qk_head_dim in DeepSeek (192 vs 128).
    #[serde(default)]
    pub v_head_dim: Option<usize>,

    // ---------------------------------------------------------------------
    // DeepSeek-style MoE.
    // ---------------------------------------------------------------------
    /// Per-expert FFN intermediate dimension (DeepSeek V2-Lite: 1408, Kimi K2: 2048).
    #[serde(default)]
    pub moe_intermediate_size: Option<usize>,
    /// Number of routed experts (V2-Lite: 64, Kimi K2: 384).
    #[serde(default)]
    pub n_routed_experts: Option<usize>,
    /// Number of experts (Qwen2-MoE / Qwen3-MoE HF key — non-MLA MoE family).
    #[serde(default)]
    pub num_experts: Option<usize>,
    /// Number of shared experts (V2-Lite: 2, Kimi K2: 1).
    #[serde(default)]
    pub n_shared_experts: Option<usize>,
    /// Top-k experts per token (V2-Lite: 6, Kimi K2: 8).
    #[serde(default)]
    pub num_experts_per_tok: Option<usize>,
    /// Number of leading dense layers before MoE kicks in.
    #[serde(default)]
    pub first_k_dense_replace: Option<usize>,
    /// MoE layer frequency.
    #[serde(default)]
    pub moe_layer_freq: Option<usize>,
    /// Output scale on routed-expert sum (V2-Lite: 1.0, Kimi K2: 2.827).
    #[serde(default)]
    pub routed_scaling_factor: Option<f32>,
    /// DeepSeek V3 MTP head count.
    pub num_nextn_predict_layers: Option<usize>,
    /// "softmax" or "sigmoid".
    #[serde(default)]
    pub scoring_func: Option<String>,
    /// "greedy", "group_limited_greedy", or "noaux_tc".
    #[serde(default)]
    pub topk_method: Option<String>,
    /// Renormalize the chosen top-k weights to sum to 1.
    #[serde(default)]
    pub norm_topk_prob: Option<bool>,
    /// Number of routing groups.
    #[serde(default)]
    pub n_group: Option<usize>,
    /// Top-k groups under group-limited routing.
    #[serde(default)]
    pub topk_group: Option<usize>,
    /// Layer indices forced to use the dense FFN even in an MoE model
    /// (Qwen2-MoE/Qwen3-MoE `mlp_only_layers`).
    #[serde(default)]
    pub mlp_only_layers: Option<Vec<usize>>,
    /// Stride at which layers use MoE FFN instead of dense (Qwen2-MoE/
    /// Qwen3-MoE `decoder_sparse_step`); layer `idx` (0-based) is MoE when
    /// `(idx + 1) % decoder_sparse_step == 0`.
    #[serde(default)]
    pub decoder_sparse_step: Option<usize>,
}

/// RoPE scaling configuration from config.json
#[derive(Debug, Clone, serde::Deserialize)]
pub struct RopeScalingConfig {
    /// Scaling type (e.g., "linear", "dynamic", "yarn")
    #[serde(rename = "type")]
    pub scaling_type: Option<String>,

    /// Scaling factor (e.g., 4.0 for linear x4, 40.0 for V2-Lite YaRN, 64.0 for Kimi K2)
    pub factor: Option<f32>,

    /// YaRN: high-frequency boundary (DeepSeek default 32).
    #[serde(default)]
    pub beta_fast: Option<f32>,
    /// YaRN: low-frequency boundary (DeepSeek default 1).
    #[serde(default)]
    pub beta_slow: Option<f32>,
    /// YaRN: post-rotation magnitude scale.
    #[serde(default)]
    pub mscale: Option<f32>,
    /// YaRN: same as `mscale` but applied across all dimensions.
    #[serde(default)]
    pub mscale_all_dim: Option<f32>,
    /// YaRN: original max position embeddings (defaults to model's
    /// `max_position_embeddings` when absent).
    #[serde(default)]
    pub original_max_position_embeddings: Option<usize>,
}

impl HfConfig {
    /// Load config from a JSON file path
    pub fn from_file<P: AsRef<Path>>(path: P) -> ModelResult<Self> {
        let path = path.as_ref();
        let data = std::fs::read_to_string(path)
            .map_err(|e| ModelError::ConfigError(format!("{}: {}", path.display(), e)))?;
        Self::from_json(&data)
    }

    /// Parse config from a JSON string.
    ///
    /// Handles multimodal models (Gemma 4) where the text model config is
    /// nested under `text_config`. Maps Gemma 4-specific field names to
    /// the HfConfig field names.
    pub fn from_json(json: &str) -> ModelResult<Self> {
        let raw: serde_json::Value = serde_json::from_str(json)
            .map_err(|e| ModelError::ConfigError(format!("Failed to parse config.json: {e}")))?;

        // For multimodal models, flatten text_config into the top level
        let config_value = if let Some(text_config) = raw.get("text_config") {
            let mut merged = text_config.clone();
            // Keep top-level model_type if present (e.g., "gemma4")
            if let Some(mt) = raw.get("model_type") {
                merged
                    .as_object_mut()
                    .unwrap()
                    .insert("model_type".into(), mt.clone());
            }
            if let Some(tie) = raw.get("tie_word_embeddings") {
                merged
                    .as_object_mut()
                    .unwrap()
                    .insert("tie_word_embeddings".into(), tie.clone());
            }
            merged
        } else {
            raw.clone()
        };

        let mut config: HfConfig = serde_json::from_value(config_value.clone())
            .map_err(|e| ModelError::ConfigError(format!("Failed to parse config.json: {e}")))?;

        // Map Gemma 4-specific field names to our generic fields
        if let Some(obj) = config_value.as_object() {
            // layer_types: ["sliding_attention", "full_attention", ...] → sliding_window_pattern
            if config.sliding_window_pattern.is_none()
                && let Some(layer_types) = obj.get("layer_types").and_then(|v| v.as_array())
            {
                config.sliding_window_pattern = Some(
                    layer_types
                        .iter()
                        .map(|v| v.as_str() == Some("sliding_attention"))
                        .collect(),
                );
            }

            // num_kv_shared_layers (Gemma 4 naming) → num_key_value_shared_layers
            if config.num_key_value_shared_layers.is_none()
                && let Some(v) = obj.get("num_kv_shared_layers").and_then(|v| v.as_u64())
            {
                config.num_key_value_shared_layers = Some(v as usize);
            }

            // hidden_size_per_layer_input → n_embd_per_layer
            if config.n_embd_per_layer.is_none()
                && let Some(v) = obj
                    .get("hidden_size_per_layer_input")
                    .and_then(|v| v.as_u64())
            {
                config.n_embd_per_layer = Some(v as usize);
            }

            // global_head_dim (Gemma 4: 512 for global attention)
            // head_dim is already parsed as the SWA head dim (256)
            // We need head_dim_swa = head_dim and then set head_dim = global_head_dim
            if config.head_dim_swa.is_none()
                && let Some(global_hd) = obj.get("global_head_dim").and_then(|v| v.as_u64())
            {
                // SWA head dim is the regular head_dim
                config.head_dim_swa = config.head_dim;
                // Override head_dim to global for the base config
                config.head_dim = Some(global_hd as usize);
            }

            // rope_parameters: { "sliding_attention": { "rope_theta": 10000 }, "full_attention": { "rope_theta": 1000000, "partial_rotary_factor": 0.25 } }
            if config.rope_theta_swa.is_none()
                && let Some(rp) = obj.get("rope_parameters").and_then(|v| v.as_object())
            {
                if let Some(swa) = rp.get("sliding_attention").and_then(|v| v.as_object())
                    && let Some(theta) = swa.get("rope_theta").and_then(|v| v.as_f64())
                {
                    config.rope_theta_swa = Some(theta as f32);
                }
                if let Some(full) = rp.get("full_attention").and_then(|v| v.as_object()) {
                    if let Some(theta) = full.get("rope_theta").and_then(|v| v.as_f64()) {
                        config.rope_theta = Some(theta as f32);
                    }
                    if config.partial_rotary_factor.is_none()
                        && let Some(prf) =
                            full.get("partial_rotary_factor").and_then(|v| v.as_f64())
                    {
                        config.partial_rotary_factor = Some(prf as f32);
                    }
                }
            }
        }

        Ok(config)
    }

    /// Detect the model architecture from model_type
    pub fn architecture(&self) -> Architecture {
        match self.model_type.as_deref() {
            Some("llama") => Architecture::Llama,
            Some("mistral") => Architecture::Mistral,
            Some("qwen2") => Architecture::Qwen2,
            Some("codellama") => Architecture::CodeLlama,
            Some("yi") => Architecture::Yi,
            // DeepSeek V1 (no MLA, dense)
            Some("deepseek") => Architecture::DeepSeek,
            // DeepSeek V2 family (MLA + softmax MoE) — V2-Lite reports "deepseek_v2"
            Some("deepseek_v2") => Architecture::DeepSeekV2,
            // DeepSeek V3 / R1 (MLA + sigmoid noaux_tc MoE + shared-expert gate)
            Some("deepseek_v3") | Some("deepseekv3") => Architecture::DeepSeekV3,
            // Moonshot Kimi K2 family — text backbone is DeepSeekV3, but detect
            // separately so we can branch on tokenizer / EOS / vision wrapper.
            // K2.5 / K2.6 use the outer wrapper "kimi_k25"; from_json descends
            // into text_config but preserves the outer model_type, so we still
            // see "kimi_k25" here.
            Some("kimi_k2") | Some("kimi_k25") | Some("kimi_k26") | Some("kimi_vl") => {
                Architecture::KimiK2
            }
            Some("mixtral") => Architecture::Mixtral,
            // Qwen2/Qwen3 MoE family (non-MLA, per-layer softmax router).
            Some("qwen3_moe") => Architecture::Qwen3Moe,
            Some("qwen2_moe") => Architecture::Qwen2Moe,
            Some("gemma4") | Some("gemma4_text") => Architecture::Gemma4,
            Some("gemma2") | Some("gemma2_text") => Architecture::Gemma2,
            Some("gemma") => Architecture::Gemma,
            _ => Architecture::Unknown,
        }
    }

    /// Sets the MoE fields shared verbatim by both the MLA (DeepSeek-style)
    /// and non-MLA (Qwen2/Qwen3-MoE) branches of `to_model_config`:
    /// `num_experts` and, if present, `expert_intermediate_size`.
    /// `num_experts_per_token` is deliberately NOT included here — the two
    /// branches disagree on how to handle a missing key (MLA keeps the
    /// existing default; non-MLA hard-errors per A4) and folding that in
    /// would erase the distinction.
    fn apply_common_moe_fields(
        config: &mut ModelConfig,
        num_experts: usize,
        moe_intermediate_size: Option<usize>,
    ) {
        config.num_experts = num_experts;
        if let Some(moe_intermediate) = moe_intermediate_size {
            config.expert_intermediate_size = moe_intermediate;
        }
    }

    /// Convert to internal ModelConfig
    pub fn to_model_config(&self) -> ModelResult<ModelConfig> {
        let hidden_size = self
            .hidden_size
            .ok_or_else(|| ModelError::ConfigError("missing hidden_size in config.json".into()))?;

        let num_heads = self.num_attention_heads.ok_or_else(|| {
            ModelError::ConfigError("missing num_attention_heads in config.json".into())
        })?;

        let num_layers = self.num_hidden_layers.ok_or_else(|| {
            ModelError::ConfigError("missing num_hidden_layers in config.json".into())
        })?;

        let num_kv_heads = self.num_key_value_heads.unwrap_or(num_heads);
        let head_dim = self.head_dim.unwrap_or(hidden_size / num_heads);
        let intermediate_size = self.intermediate_size.unwrap_or(hidden_size * 4 * 2 / 3);
        let max_seq_len = self.max_position_embeddings.unwrap_or(2048);
        let norm_eps = self.rms_norm_eps.unwrap_or(1e-5);
        let vocab_size = self.vocab_size.unwrap_or(32000);

        // Determine RoPE type from architecture
        let architecture = self.architecture();
        let rope_type = match architecture {
            Architecture::Qwen2 => RopeType::NeoX,
            _ => RopeType::Normal,
        };

        let freq_base = self.rope_theta.unwrap_or(10000.0);
        let rope_factor = self
            .rope_scaling
            .as_ref()
            .and_then(|s| s.factor)
            .unwrap_or(1.0);

        let rope_scaling_kind = self
            .rope_scaling
            .as_ref()
            .and_then(|s| s.scaling_type.as_deref())
            .map(|t| match t {
                "yarn" => RopeScalingType::Yarn,
                "linear" => RopeScalingType::Linear,
                "dynamic" | "dynamic_ntk" => RopeScalingType::DynamicNtk,
                _ => RopeScalingType::None,
            })
            .unwrap_or(RopeScalingType::None);

        // Original context length is what RoPE was trained at; YaRN extends from
        // there. For non-YaRN models this matches max_seq_len. For YaRN models
        // (DeepSeek, Kimi K2) it's the smaller pre-extension window.
        let original_max_position_embeddings = self
            .rope_scaling
            .as_ref()
            .and_then(|s| s.original_max_position_embeddings)
            .unwrap_or(max_seq_len);

        // YaRN parameters — only used when scaling_type == Yarn.
        let yarn_beta_fast = self
            .rope_scaling
            .as_ref()
            .and_then(|s| s.beta_fast)
            .unwrap_or(32.0);
        let yarn_beta_slow = self
            .rope_scaling
            .as_ref()
            .and_then(|s| s.beta_slow)
            .unwrap_or(1.0);
        let yarn_mscale = self
            .rope_scaling
            .as_ref()
            .and_then(|s| s.mscale)
            .unwrap_or(1.0);
        let yarn_mscale_all_dim = self
            .rope_scaling
            .as_ref()
            .and_then(|s| s.mscale_all_dim)
            .unwrap_or(yarn_mscale);

        // For YaRN we keep `freq_scale = factor` so downstream code can read it
        // directly; the sentinel for "no scaling applied" is scaling_type==None.
        // For linear scaling we follow the historical convention freq_scale=1/factor.
        let freq_scale = match rope_scaling_kind {
            RopeScalingType::Linear => {
                if rope_factor > 0.0 {
                    1.0 / rope_factor
                } else {
                    1.0
                }
            }
            _ => rope_factor,
        };

        let rope_config = RopeConfig {
            freq_base,
            freq_scale,
            n_dims: head_dim,
            scaling_type: rope_scaling_kind,
            original_max_position_embeddings,
            rope_type,
            mrope_sections: None,
            yarn_beta_fast,
            yarn_beta_slow,
            yarn_mscale,
            yarn_mscale_all_dim,
        };

        let act_str = self
            .hidden_activation
            .as_deref()
            .or(self.hidden_act.as_deref());
        let hidden_act = match act_str {
            Some("gelu") | Some("gelu_new") | Some("gelu_pytorch_tanh") => ActivationType::GELU,
            _ => ActivationType::SiLU,
        };
        let uses_gelu = matches!(hidden_act, ActivationType::GELU);

        let sliding_window = self.sliding_window.unwrap_or(0);

        let mut config = ModelConfig {
            vocab_size,
            hidden_size,
            intermediate_size,
            num_layers,
            num_heads,
            num_kv_heads,
            head_dim,
            max_seq_len,
            norm_eps,
            rope_config,
            use_parallel_residual: false,
            hidden_act,
            attention_bias: self.attention_bias,
            mlp_bias: self.mlp_bias,
            tie_word_embeddings: self.tie_word_embeddings.unwrap_or(false),
            num_experts: 0,
            num_experts_per_token: 0,
            expert_intermediate_size: 0,
            moe_renormalize_topk: true,
            mlp_only_layers: Vec::new(),
            decoder_sparse_step: 1,
            key_length: head_dim,
            value_length: head_dim,
            ssm_d_inner: 0,
            ssm_d_state: 0,
            ssm_n_group: 0,
            ssm_dt_rank: 0,
            ssm_conv_kernel: 0,
            attn_logit_softcap: 0.0,
            final_logit_softcap: self.final_logit_softcapping.unwrap_or(0.0),
            sliding_window,
            has_combined_qkv: false,
            uses_layer_norm: false,
            uses_gelu,
            has_ffn_gate: true,
            attention_layer_configs: None,
            kv_source_layer: None,
            mla: crate::model::MlaConfig::default(),
            deepseek_moe: crate::model::DeepSeekMoeConfig::default(),
            num_nextn_predict_layers: 0,
        };

        // After building the base ModelConfig, add Gemma 4 heterogeneous attention
        if let Some(ref pattern) = self.sliding_window_pattern {
            // Only proceed if we have the sliding window pattern
            if architecture.has_heterogeneous_attention() {
                // SWA-specific fields
                let swa_head_dim = self.head_dim_swa.unwrap_or(config.head_dim);
                let swa_kv_heads = config.num_kv_heads;
                let swa_rope_freq_base =
                    self.rope_theta_swa.unwrap_or(config.rope_config.freq_base);
                let swa_rope_dims = swa_head_dim; // SWA: full rotation

                // Global attention params
                let global_head_dim = config.head_dim;
                let global_kv_heads = config.num_kv_heads;
                let global_rope_freq_base = config.rope_config.freq_base;
                // Global rope_dims: head_dim * partial_rotary_factor (0.25 for Gemma 4)
                let prf = self.partial_rotary_factor.unwrap_or(1.0);
                let global_rope_dims = (global_head_dim as f32 * prf) as usize;

                // Build per-layer attention configs
                config.attention_layer_configs =
                    Some(ModelConfig::build_attention_layer_configs_from_pattern(
                        pattern,
                        swa_head_dim,
                        swa_kv_heads,
                        swa_rope_freq_base,
                        swa_rope_dims,
                        sliding_window,
                        global_head_dim,
                        global_kv_heads,
                        global_rope_freq_base,
                        global_rope_dims,
                    ));

                // Handle shared KV layers if specified
                if let Some(shared_layers) = self.num_key_value_shared_layers
                    && shared_layers > 0
                {
                    config.kv_source_layer = Some(ModelConfig::build_kv_source_mapping(
                        config.num_layers,
                        shared_layers,
                        config.attention_layer_configs.as_ref().unwrap(),
                    ));
                }
            }
        }

        // DeepSeek V2/V3 / Kimi K2 — wire MLA dims and DeepSeek-style MoE.
        if architecture.uses_mla() {
            let qk_nope = self.qk_nope_head_dim.unwrap_or(0);
            let qk_rope = self.qk_rope_head_dim.unwrap_or(0);
            let v_head_dim = self.v_head_dim.unwrap_or(0);
            let kv_lora_rank = self.kv_lora_rank.unwrap_or(0);

            config.mla = MlaConfig {
                q_lora_rank: self.q_lora_rank,
                kv_lora_rank,
                qk_nope_head_dim: qk_nope,
                qk_rope_head_dim: qk_rope,
                v_head_dim,
            };

            // For MLA the effective per-head Q/K dim is qk_nope+qk_rope, the
            // V dim is v_head_dim. Reflect that into key_length/value_length so
            // KV-cache sizing downstream is correct.
            if config.mla.is_active() {
                config.key_length = qk_nope + qk_rope;
                config.value_length = v_head_dim;
                config.head_dim = qk_nope + qk_rope;
            }

            // DeepSeek-style MoE — only set when n_routed_experts > 0.
            let n_routed = self.n_routed_experts.unwrap_or(0);
            if n_routed > 0 {
                Self::apply_common_moe_fields(&mut config, n_routed, self.moe_intermediate_size);
                config.num_experts_per_token = self
                    .num_experts_per_tok
                    .unwrap_or(config.num_experts_per_token);

                let scoring_func = match self.scoring_func.as_deref() {
                    Some("sigmoid") => ScoringFunc::Sigmoid,
                    _ => ScoringFunc::Softmax,
                };
                let topk_method = match self.topk_method.as_deref() {
                    Some("noaux_tc") => TopkMethod::NoauxTc,
                    Some("group_limited_greedy") => TopkMethod::GroupLimitedGreedy,
                    _ => TopkMethod::Greedy,
                };

                config.num_nextn_predict_layers = self.num_nextn_predict_layers.unwrap_or(0);
                config.deepseek_moe = DeepSeekMoeConfig {
                    n_shared_experts: self.n_shared_experts.unwrap_or(0),
                    first_k_dense_replace: self.first_k_dense_replace.unwrap_or(0),
                    moe_layer_freq: self.moe_layer_freq.unwrap_or(1),
                    routed_scaling_factor: self.routed_scaling_factor.unwrap_or(1.0),
                    scoring_func,
                    topk_method,
                    norm_topk_prob: self.norm_topk_prob.unwrap_or(false),
                    n_group: self.n_group.unwrap_or(1),
                    topk_group: self.topk_group.unwrap_or(1),
                };
            }
        } else if architecture.is_moe() {
            // Non-MLA MoE (Qwen2/Qwen3-MoE family): mirror the GGUF path's
            // unconditional expert fields (loader.rs:256-260). Plain softmax
            // router, per-layer — deepseek_moe stays default.
            let n_experts = self.num_experts.or(self.n_routed_experts).unwrap_or(0);
            if n_experts > 0 {
                Self::apply_common_moe_fields(&mut config, n_experts, self.moe_intermediate_size);
                config.num_experts_per_token = match self.num_experts_per_tok {
                    None => {
                        return Err(ModelError::ConfigError(
                            "qwen MoE config missing num_experts_per_tok".to_string(),
                        ));
                    }
                    Some(0) => {
                        return Err(ModelError::ConfigError(
                            "qwen MoE config num_experts_per_tok must be > 0".to_string(),
                        ));
                    }
                    Some(v) => v,
                };
                // HF norm_topk_prob absent-key default is per-family: HF's
                // Qwen2MoeConfig class defaults norm_topk_prob to False;
                // Qwen3MoeConfig (and everything else routed through this
                // non-MLA MoE branch) defaults it to True. Explicit
                // `norm_topk_prob` in config.json always wins. C4: promote
                // this `matches!` to an `Architecture` method if a third
                // family ever disagrees with both defaults.
                config.moe_renormalize_topk = self
                    .norm_topk_prob
                    .unwrap_or(!matches!(architecture, Architecture::Qwen2Moe));
                // mlp_only_layers / decoder_sparse_step: some Qwen2/Qwen3-MoE
                // layers may be forced dense — see ModelConfig::is_moe_layer.
                config.mlp_only_layers = self.mlp_only_layers.clone().unwrap_or_default();
                config.decoder_sparse_step = self.decoder_sparse_step.unwrap_or(1);
            }
        }

        Ok(config)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Non-MLA MoE (Qwen3-MoE family): plain softmax router, per-layer
    /// experts, no MLA dims, no shared experts.
    #[test]
    fn test_qwen3_moe_config() {
        let json = r#"{
            "model_type": "qwen3_moe",
            "architectures": ["Qwen3MoeForCausalLM"],
            "hidden_size": 128,
            "intermediate_size": 512,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "num_experts": 4,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": 8,
            "vocab_size": 1000,
            "rms_norm_eps": 1e-6,
            "rope_theta": 1000000.0
        }"#;
        let hf = HfConfig::from_json(json).unwrap();
        assert_eq!(hf.architecture(), Architecture::Qwen3Moe);
        let c = hf.to_model_config().unwrap();
        assert_eq!(c.num_experts, 4);
        assert_eq!(c.num_experts_per_token, 2);
        assert_eq!(c.expert_intermediate_size, 8);
        assert!(c.is_moe());
        // MLA stays inactive for the non-MLA MoE family.
        assert!(!c.mla.is_active());
    }

    /// Qwen2-MoE also reports `num_experts` (not `n_routed_experts`), and
    /// the fallback to `n_routed_experts` covers any HF checkpoint that
    /// uses the DeepSeek-style key name under this architecture instead.
    #[test]
    fn test_qwen2_moe_config_n_routed_experts_fallback() {
        let json = r#"{
            "model_type": "qwen2_moe",
            "hidden_size": 128,
            "intermediate_size": 512,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "n_routed_experts": 60,
            "num_experts_per_tok": 4,
            "moe_intermediate_size": 16,
            "vocab_size": 1000
        }"#;
        let hf = HfConfig::from_json(json).unwrap();
        assert_eq!(hf.architecture(), Architecture::Qwen2Moe);
        let c = hf.to_model_config().unwrap();
        assert_eq!(c.num_experts, 60);
        assert_eq!(c.num_experts_per_token, 4);
        assert_eq!(c.expert_intermediate_size, 16);
    }

    /// A1/C2: published Qwen2-MoE checkpoints ship `norm_topk_prob=false`
    /// (raw softmax-over-all-experts weights, not renormalized to sum to
    /// 1 over the selected top-k). Explicit key always wins regardless of
    /// family; the *absent*-key default is per-family (see the two tests
    /// below), matching HF's own `Qwen2MoeConfig`/`Qwen3MoeConfig` class
    /// defaults (norm_topk_prob=False / True respectively).
    #[test]
    fn test_qwen_moe_norm_topk_prob_explicit_key_wins() {
        let base = |model_type: &str, norm_topk_prob: &str| {
            format!(
                r#"{{
                "model_type": "{model_type}",
                "hidden_size": 128,
                "intermediate_size": 512,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "num_experts": 4,
                "num_experts_per_tok": 2,
                "moe_intermediate_size": 8,
                "vocab_size": 1000
                {norm_topk_prob}
            }}"#
            )
        };
        for model_type in ["qwen2_moe", "qwen3_moe"] {
            let hf_false =
                HfConfig::from_json(&base(model_type, r#", "norm_topk_prob": false"#)).unwrap();
            assert!(
                !hf_false.to_model_config().unwrap().moe_renormalize_topk,
                "{model_type}: explicit false must win"
            );

            let hf_true =
                HfConfig::from_json(&base(model_type, r#", "norm_topk_prob": true"#)).unwrap();
            assert!(
                hf_true.to_model_config().unwrap().moe_renormalize_topk,
                "{model_type}: explicit true must win"
            );
        }
    }

    /// C2: HF's `Qwen2MoeConfig` class defaults `norm_topk_prob` to `False`.
    /// A qwen2_moe checkpoint that omits the key must renormalize=false.
    #[test]
    fn test_qwen2_moe_norm_topk_prob_absent_defaults_false() {
        let json = r#"{
            "model_type": "qwen2_moe",
            "hidden_size": 128,
            "intermediate_size": 512,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "num_experts": 4,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": 8,
            "vocab_size": 1000
        }"#;
        let hf = HfConfig::from_json(json).unwrap();
        assert!(!hf.to_model_config().unwrap().moe_renormalize_topk);
    }

    /// C2: HF's `Qwen3MoeConfig` class defaults `norm_topk_prob` to `True`.
    /// A qwen3_moe checkpoint that omits the key must renormalize=true.
    #[test]
    fn test_qwen3_moe_norm_topk_prob_absent_defaults_true() {
        let json = r#"{
            "model_type": "qwen3_moe",
            "hidden_size": 128,
            "intermediate_size": 512,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "num_experts": 4,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": 8,
            "vocab_size": 1000
        }"#;
        let hf = HfConfig::from_json(json).unwrap();
        assert!(hf.to_model_config().unwrap().moe_renormalize_topk);
    }

    /// A3: `mlp_only_layers` forces specific layers dense even though the
    /// model is otherwise MoE.
    #[test]
    fn test_qwen_moe_mlp_only_layers() {
        let json = r#"{
            "model_type": "qwen2_moe",
            "hidden_size": 128,
            "intermediate_size": 512,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "num_experts": 4,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": 8,
            "vocab_size": 1000,
            "mlp_only_layers": [0]
        }"#;
        let hf = HfConfig::from_json(json).unwrap();
        let c = hf.to_model_config().unwrap();
        assert!(c.is_moe());
        assert!(!c.is_moe_layer(0), "layer 0 forced dense by mlp_only_layers");
        assert!(c.is_moe_layer(1), "layer 1 should stay MoE");
    }

    /// A3: `decoder_sparse_step` — only every s-th layer (1-based: `(idx+1)
    /// % step == 0`) uses MoE; the rest are dense.
    #[test]
    fn test_qwen_moe_decoder_sparse_step() {
        let json = r#"{
            "model_type": "qwen2_moe",
            "hidden_size": 128,
            "intermediate_size": 512,
            "num_hidden_layers": 4,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "num_experts": 4,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": 8,
            "vocab_size": 1000,
            "decoder_sparse_step": 2
        }"#;
        let hf = HfConfig::from_json(json).unwrap();
        let c = hf.to_model_config().unwrap();
        assert!(!c.is_moe_layer(0), "layer 0 (idx+1=1) not a multiple of 2");
        assert!(c.is_moe_layer(1), "layer 1 (idx+1=2) is a multiple of 2");
        assert!(!c.is_moe_layer(2), "layer 2 (idx+1=3) not a multiple of 2");
        assert!(c.is_moe_layer(3), "layer 3 (idx+1=4) is a multiple of 2");
    }

    /// A4/C5: missing `num_experts_per_tok` on a checkpoint that declares
    /// experts must be a hard error, not a silent top_k=0, and the message
    /// must accurately say the key is missing (not conflate it with the
    /// present-but-zero case below).
    #[test]
    fn test_qwen_moe_missing_num_experts_per_tok_errors() {
        let json = r#"{
            "model_type": "qwen2_moe",
            "hidden_size": 128,
            "intermediate_size": 512,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "num_experts": 4,
            "moe_intermediate_size": 8,
            "vocab_size": 1000
        }"#;
        let hf = HfConfig::from_json(json).unwrap();
        let err = hf.to_model_config().unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("missing num_experts_per_tok"),
            "expected a 'missing' message for an absent key, got: {msg}"
        );
    }

    /// C5: `num_experts_per_tok` present but `0` is a distinct error from
    /// the key being absent — the old code said "missing" for both.
    #[test]
    fn test_qwen_moe_zero_num_experts_per_tok_errors() {
        let json = r#"{
            "model_type": "qwen2_moe",
            "hidden_size": 128,
            "intermediate_size": 512,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "num_experts": 4,
            "num_experts_per_tok": 0,
            "moe_intermediate_size": 8,
            "vocab_size": 1000
        }"#;
        let hf = HfConfig::from_json(json).unwrap();
        let err = hf.to_model_config().unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("must be > 0"),
            "expected a 'must be > 0' message for a present-but-zero key, got: {msg}"
        );
        assert!(
            !msg.contains("missing"),
            "zero value must not be reported as missing: {msg}"
        );
    }

    /// Trimmed moonshotai/Kimi-K2.5 config.json (real values): outer
    /// model_type "kimi_k25" wrapping a DeepseekV3ForCausalLM text_config.
    /// Locks the wrapper-descent path for K2.x — full weights (1 T) exceed
    /// all available hardware, so config parsing is the K2.5 gate.
    #[test]
    fn test_kimi_k25_wrapper_config() {
        let json = r#"{
            "model_type": "kimi_k25",
            "architectures": ["KimiK25ForConditionalGeneration"],
            "bos_token_id": 163584,
            "eos_token_id": 163585,
            "text_config": {
                "model_type": "kimi_k2",
                "architectures": ["DeepseekV3ForCausalLM"],
                "hidden_size": 7168,
                "intermediate_size": 18432,
                "moe_intermediate_size": 2048,
                "num_hidden_layers": 61,
                "num_attention_heads": 64,
                "num_key_value_heads": 64,
                "q_lora_rank": 1536,
                "kv_lora_rank": 512,
                "qk_nope_head_dim": 128,
                "qk_rope_head_dim": 64,
                "v_head_dim": 128,
                "n_routed_experts": 384,
                "num_experts_per_tok": 8,
                "n_shared_experts": 1,
                "first_k_dense_replace": 1,
                "moe_layer_freq": 1,
                "scoring_func": "sigmoid",
                "topk_method": "noaux_tc",
                "norm_topk_prob": true,
                "routed_scaling_factor": 2.827,
                "n_group": 1,
                "topk_group": 1,
                "rope_theta": 50000.0,
                "rope_scaling": {
                    "beta_fast": 32.0,
                    "beta_slow": 1.0,
                    "factor": 64.0,
                    "mscale": 1.0,
                    "mscale_all_dim": 1.0,
                    "original_max_position_embeddings": 4096,
                    "type": "yarn"
                },
                "max_position_embeddings": 262144,
                "vocab_size": 163840,
                "rms_norm_eps": 1e-5,
                "bos_token_id": 163584,
                "eos_token_id": 163585
            }
        }"#;
        let hf = HfConfig::from_json(json).unwrap();
        assert_eq!(hf.architecture(), Architecture::KimiK2);
        let c = hf.to_model_config().unwrap();
        assert_eq!(c.hidden_size, 7168);
        assert_eq!(c.num_layers, 61);
        assert_eq!(c.num_heads, 64);
        assert_eq!(c.mla.q_lora_rank, Some(1536));
        assert_eq!(c.mla.kv_lora_rank, 512);
        assert_eq!(c.mla.qk_rope_head_dim, 64);
        assert_eq!(c.num_experts, 384);
        assert_eq!(c.num_experts_per_token, 8);
        assert_eq!(c.deepseek_moe.n_shared_experts, 1);
        assert_eq!(c.deepseek_moe.scoring_func, ScoringFunc::Sigmoid);
        assert_eq!(c.deepseek_moe.topk_method, TopkMethod::NoauxTc);
        assert!(c.deepseek_moe.norm_topk_prob);
        assert!((c.deepseek_moe.routed_scaling_factor - 2.827).abs() < 1e-3);
        assert_eq!(c.rope_config.scaling_type, RopeScalingType::Yarn);
        assert!((c.rope_config.freq_scale - 64.0).abs() < 1e-6);
        assert_eq!(c.rope_config.original_max_position_embeddings, 4096);
        assert_eq!(c.vocab_size, 163840);
    }

    /// Trimmed moonshotai/Kimi-VL-A3B config.json: outer "kimi_vl", and the
    /// text_config carries NO inner model_type — the outer one must drive
    /// detection. Same wrapper shape as K2.5, small enough to run E2E.
    #[test]
    fn test_kimi_vl_wrapper_config() {
        let json = r#"{
            "model_type": "kimi_vl",
            "architectures": ["KimiVLForConditionalGeneration"],
            "text_config": {
                "hidden_size": 2048,
                "intermediate_size": 11264,
                "moe_intermediate_size": 1408,
                "num_hidden_layers": 27,
                "num_attention_heads": 16,
                "num_key_value_heads": 16,
                "q_lora_rank": null,
                "kv_lora_rank": 512,
                "qk_nope_head_dim": 128,
                "qk_rope_head_dim": 64,
                "v_head_dim": 128,
                "n_routed_experts": 64,
                "num_experts_per_tok": 6,
                "n_shared_experts": 2,
                "first_k_dense_replace": 1,
                "moe_layer_freq": 1,
                "scoring_func": "sigmoid",
                "topk_method": "noaux_tc",
                "norm_topk_prob": true,
                "routed_scaling_factor": 2.446,
                "rope_theta": 800000.0,
                "max_position_embeddings": 131072,
                "vocab_size": 163840,
                "rms_norm_eps": 1e-5,
                "bos_token_id": 163584,
                "eos_token_id": 163585
            },
            "vision_config": {"model_type": "moonvit", "hidden_size": 1152}
        }"#;
        let hf = HfConfig::from_json(json).unwrap();
        assert_eq!(hf.architecture(), Architecture::KimiK2);
        let c = hf.to_model_config().unwrap();
        assert_eq!(c.hidden_size, 2048);
        assert_eq!(c.num_layers, 27);
        assert_eq!(c.mla.q_lora_rank, None);
        assert_eq!(c.num_experts, 64);
        assert_eq!(c.deepseek_moe.topk_method, TopkMethod::NoauxTc);
        assert!((c.deepseek_moe.routed_scaling_factor - 2.446).abs() < 1e-3);
        assert_eq!(c.rope_config.scaling_type, RopeScalingType::None);
        assert!((c.rope_config.freq_base - 800000.0).abs() < 1.0);
    }

    /// Trimmed DeepSeek-V2-Lite config.json — captures the MLA + softmax-MoE
    /// fields we care about end-to-end. Real V2-Lite weights are downloaded
    /// to `~/models/deepseek-v2-lite-hf` on spark for forward-pass validation.
    const V2_LITE_CONFIG: &str = r#"{
        "architectures": ["DeepseekV2ForCausalLM"],
        "model_type": "deepseek_v2",
        "hidden_size": 2048,
        "intermediate_size": 10944,
        "num_hidden_layers": 27,
        "num_attention_heads": 16,
        "num_key_value_heads": 16,
        "max_position_embeddings": 163840,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000,
        "vocab_size": 102400,
        "tie_word_embeddings": false,
        "kv_lora_rank": 512,
        "q_lora_rank": null,
        "qk_nope_head_dim": 128,
        "qk_rope_head_dim": 64,
        "v_head_dim": 128,
        "moe_intermediate_size": 1408,
        "n_routed_experts": 64,
        "n_shared_experts": 2,
        "num_experts_per_tok": 6,
        "first_k_dense_replace": 1,
        "moe_layer_freq": 1,
        "routed_scaling_factor": 1.0,
        "scoring_func": "softmax",
        "topk_method": "greedy",
        "norm_topk_prob": false,
        "rope_scaling": {
            "type": "yarn",
            "factor": 40,
            "beta_fast": 32,
            "beta_slow": 1,
            "mscale": 0.707,
            "mscale_all_dim": 0.707,
            "original_max_position_embeddings": 4096
        }
    }"#;

    /// Trimmed Kimi K2.5 wrapper — outer model_type is `kimi_k25`, the actual
    /// transformer config sits under `text_config` with model_type `kimi_k2`.
    /// `from_json` flattens text_config; we keep the outer `model_type`
    /// override path so detection routes to `Architecture::KimiK2`.
    const KIMI_K25_CONFIG: &str = r#"{
        "architectures": ["KimiK25ForConditionalGeneration"],
        "model_type": "kimi_k25",
        "tie_word_embeddings": false,
        "text_config": {
            "architectures": ["DeepseekV3ForCausalLM"],
            "model_type": "kimi_k2",
            "hidden_size": 7168,
            "intermediate_size": 18432,
            "num_hidden_layers": 61,
            "num_attention_heads": 64,
            "num_key_value_heads": 64,
            "max_position_embeddings": 262144,
            "rms_norm_eps": 1e-5,
            "rope_theta": 50000,
            "vocab_size": 163840,
            "kv_lora_rank": 512,
            "q_lora_rank": 1536,
            "qk_nope_head_dim": 128,
            "qk_rope_head_dim": 64,
            "v_head_dim": 128,
            "moe_intermediate_size": 2048,
            "n_routed_experts": 384,
            "n_shared_experts": 1,
            "num_experts_per_tok": 8,
            "first_k_dense_replace": 1,
            "moe_layer_freq": 1,
            "routed_scaling_factor": 2.827,
            "scoring_func": "sigmoid",
            "topk_method": "noaux_tc",
            "norm_topk_prob": true,
            "n_group": 1,
            "topk_group": 1,
            "rope_scaling": {
                "type": "yarn",
                "factor": 64,
                "beta_fast": 32,
                "beta_slow": 1,
                "mscale": 1.0,
                "mscale_all_dim": 1.0,
                "original_max_position_embeddings": 4096
            }
        }
    }"#;

    #[test]
    fn parses_deepseek_v2_lite_into_model_config() {
        let hf = HfConfig::from_json(V2_LITE_CONFIG).expect("parse V2-Lite config");
        assert_eq!(hf.architecture(), Architecture::DeepSeekV2);

        let cfg = hf.to_model_config().expect("V2-Lite to_model_config");

        // Backbone shape
        assert_eq!(cfg.num_layers, 27);
        assert_eq!(cfg.hidden_size, 2048);
        assert_eq!(cfg.num_heads, 16);
        assert_eq!(cfg.num_kv_heads, 16);

        // MLA dims (V2-Lite has no Q-LoRA)
        assert!(cfg.mla.is_active());
        assert_eq!(cfg.mla.q_lora_rank, None);
        assert_eq!(cfg.mla.kv_lora_rank, 512);
        assert_eq!(cfg.mla.qk_nope_head_dim, 128);
        assert_eq!(cfg.mla.qk_rope_head_dim, 64);
        assert_eq!(cfg.mla.v_head_dim, 128);
        assert_eq!(cfg.mla.qk_head_dim(), 192);
        assert_eq!(cfg.key_length, 192);
        assert_eq!(cfg.value_length, 128);

        // YaRN
        assert_eq!(cfg.rope_config.scaling_type, RopeScalingType::Yarn);
        assert_eq!(cfg.rope_config.freq_scale, 40.0);
        assert_eq!(cfg.rope_config.original_max_position_embeddings, 4096);
        assert_eq!(cfg.rope_config.yarn_beta_fast, 32.0);
        assert_eq!(cfg.rope_config.yarn_beta_slow, 1.0);
        assert!((cfg.rope_config.yarn_mscale - 0.707).abs() < 1e-6);
        assert!((cfg.rope_config.yarn_mscale_all_dim - 0.707).abs() < 1e-6);

        // MoE (V2-Lite: softmax greedy, no shared-gate, factor=1.0)
        assert_eq!(cfg.num_experts, 64);
        assert_eq!(cfg.num_experts_per_token, 6);
        assert_eq!(cfg.expert_intermediate_size, 1408);
        assert_eq!(cfg.deepseek_moe.n_shared_experts, 2);
        assert_eq!(cfg.deepseek_moe.first_k_dense_replace, 1);
        assert_eq!(cfg.deepseek_moe.moe_layer_freq, 1);
        assert_eq!(cfg.deepseek_moe.routed_scaling_factor, 1.0);
        assert_eq!(cfg.deepseek_moe.scoring_func, ScoringFunc::Softmax);
        assert_eq!(cfg.deepseek_moe.topk_method, TopkMethod::Greedy);
        assert!(!cfg.deepseek_moe.norm_topk_prob);
    }

    #[test]
    fn parses_kimi_k25_into_model_config_via_text_config() {
        let hf = HfConfig::from_json(KIMI_K25_CONFIG).expect("parse Kimi K2.5 config");
        // Outer model_type "kimi_k25" wins over inner "kimi_k2" because
        // from_json overrides the merged config's model_type with the outer value.
        assert_eq!(hf.architecture(), Architecture::KimiK2);

        let cfg = hf.to_model_config().expect("K2.5 to_model_config");

        // Backbone (K2 spec)
        assert_eq!(cfg.num_layers, 61);
        assert_eq!(cfg.hidden_size, 7168);
        assert_eq!(cfg.num_heads, 64);
        assert_eq!(cfg.num_kv_heads, 64);

        // MLA (K2 has Q-LoRA)
        assert_eq!(cfg.mla.q_lora_rank, Some(1536));
        assert_eq!(cfg.mla.kv_lora_rank, 512);
        assert_eq!(cfg.mla.qk_nope_head_dim, 128);
        assert_eq!(cfg.mla.qk_rope_head_dim, 64);
        assert_eq!(cfg.mla.v_head_dim, 128);

        // YaRN
        assert_eq!(cfg.rope_config.scaling_type, RopeScalingType::Yarn);
        assert_eq!(cfg.rope_config.freq_scale, 64.0);
        assert_eq!(cfg.rope_config.original_max_position_embeddings, 4096);
        assert_eq!(cfg.rope_config.freq_base, 50000.0);
        assert_eq!(cfg.rope_config.yarn_mscale, 1.0);

        // MoE — sigmoid + noaux_tc + norm_topk_prob + 2.827 scaling
        assert_eq!(cfg.num_experts, 384);
        assert_eq!(cfg.num_experts_per_token, 8);
        assert_eq!(cfg.expert_intermediate_size, 2048);
        assert_eq!(cfg.deepseek_moe.n_shared_experts, 1);
        assert!((cfg.deepseek_moe.routed_scaling_factor - 2.827).abs() < 1e-6);
        assert_eq!(cfg.deepseek_moe.scoring_func, ScoringFunc::Sigmoid);
        assert_eq!(cfg.deepseek_moe.topk_method, TopkMethod::NoauxTc);
        assert!(cfg.deepseek_moe.norm_topk_prob);
    }
}
