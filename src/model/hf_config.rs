//! HuggingFace config.json parser
//!
//! Parses the `config.json` file that accompanies HuggingFace Optimum ONNX exports
//! and SafeTensors models into the internal `ModelConfig` type.

use std::path::Path;

use crate::model::{
    ActivationType, Architecture, DeepSeekMoeConfig, DsaConfig, IndexerType, MlaConfig,
    ModelConfig, RopeConfig, RopeScalingType, RopeType, ScoringFunc, TopkMethod,
};

use super::error::{ModelError, ModelResult};

/// Some Hunyuan config.json fields (e.g. `moe_intermediate_size`) are
/// stored as a per-layer array of uniform values instead of DeepSeek's
/// plain scalar for the same field name. Accept either shape and collapse
/// an array to its first element (Hunyuan's real configs are uniform
/// across layers for these fields).
fn deserialize_scalar_or_first_of_array<'de, D>(deserializer: D) -> Result<Option<usize>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    #[derive(serde::Deserialize)]
    #[serde(untagged)]
    enum ScalarOrArray {
        Scalar(usize),
        Array(Vec<usize>),
    }

    Ok(
        <Option<ScalarOrArray> as serde::Deserialize>::deserialize(deserializer)?.map(
            |v| match v {
                ScalarOrArray::Scalar(n) => n,
                ScalarOrArray::Array(arr) => {
                    // Empty arrays aren't expected in practice (real Hunyuan
                    // configs always have >= 1 layer); 0 is a safe, inert fallback.
                    arr.first().copied().unwrap_or(0)
                }
            },
        ),
    )
}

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
    /// Hunyuan stores this as a per-layer array of a uniform value instead
    /// of a scalar — accept either shape.
    #[serde(default, deserialize_with = "deserialize_scalar_or_first_of_array")]
    pub moe_intermediate_size: Option<usize>,
    /// Number of routed experts (V2-Lite: 64, Kimi K2: 384).
    #[serde(default)]
    pub n_routed_experts: Option<usize>,
    /// Number of routed experts — Qwen2/Qwen3-MoE and Hunyuan-v1-MoE HF key
    /// (plain scalar, unlike DeepSeek's `n_routed_experts`).
    #[serde(default)]
    pub num_experts: Option<usize>,
    /// Number of shared experts (V2-Lite: 2, Kimi K2: 1). Hy3's config.json
    /// spells this `num_shared_experts` instead.
    #[serde(default, alias = "num_shared_experts")]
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
    /// Hy3's config.json spells this `router_scaling_factor` instead.
    #[serde(default, alias = "router_scaling_factor")]
    pub routed_scaling_factor: Option<f32>,
    /// DeepSeek V3 MTP head count.
    pub num_nextn_predict_layers: Option<usize>,
    /// "softmax" or "sigmoid".
    #[serde(default)]
    pub scoring_func: Option<String>,
    /// "greedy", "group_limited_greedy", or "noaux_tc".
    #[serde(default)]
    pub topk_method: Option<String>,
    /// Renormalize the chosen top-k weights to sum to 1. Hy3's config.json
    /// spells this `route_norm` instead.
    #[serde(default, alias = "route_norm")]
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

    /// Hunyuan-v1-MoE: top-k routed experts per token, per-layer array of a
    /// uniform value in real configs (DeepSeek's analogous field is the
    /// scalar `num_experts_per_tok`).
    #[serde(default)]
    pub moe_topk: Option<Vec<usize>>,
    /// Hunyuan-v1-MoE: number of shared experts, per-layer array of a
    /// uniform value in real configs (DeepSeek's analogous field is the
    /// scalar `n_shared_experts`).
    #[serde(default)]
    pub num_shared_expert: Option<Vec<usize>>,
    /// Hunyuan-v1-MoE: number of leading dense layers before MoE starts
    /// (DeepSeek's analogous field is `first_k_dense_replace`).
    #[serde(default)]
    pub moe_layer_num_skipped: Option<usize>,

    /// Hy3: whether the MoE router uses sigmoid scoring (DeepSeek infers
    /// this from a `scoring_func` string field instead; Hy3 uses a bool).
    #[serde(default)]
    pub moe_router_use_sigmoid: Option<bool>,
    /// Hy3: whether the MoE router has an aux-loss-free expert-routing bias
    /// (DeepSeek infers this from a `topk_method` string field instead;
    /// Hy3 uses a bool).
    #[serde(default)]
    pub moe_router_enable_expert_bias: Option<bool>,

    /// Hunyuan CLA: number of layers per KV-owning group (e.g. 2 = every
    /// other layer owns its KV; the rest reuse it).
    #[serde(default)]
    pub cla_share_factor: Option<usize>,
    /// Hunyuan CLA: whether cross-layer KV sharing is actually active.
    /// `cla_share_factor` may be present in config.json even when this is
    /// `false` (e.g. tencent/Hunyuan-7B-Instruct has both `cla_share_factor:
    /// 2` and `use_cla: false`) — CLA only applies when this is `true`.
    #[serde(default)]
    pub use_cla: Option<bool>,

    // ---------------------------------------------------------------------
    // DeepSeek Sparse Attention (DSA) "lightning indexer" — GLM-5.2.
    // ---------------------------------------------------------------------
    /// Number of indexer attention heads.
    #[serde(default)]
    pub index_n_heads: Option<usize>,
    /// Per-head dimension for the indexer projection.
    #[serde(default)]
    pub index_head_dim: Option<usize>,
    /// Number of tokens selected by the indexer's top-k.
    #[serde(default)]
    pub index_topk: Option<usize>,
    /// Frequency (in layers) at which top-k indexing is applied.
    #[serde(default)]
    pub index_topk_freq: Option<usize>,
    /// Number of leading layers to skip before top-k indexing kicks in.
    #[serde(default)]
    pub index_skip_topk_offset: Option<usize>,
    /// Whether the indexer's RoPE uses interleaved (GPT-NeoX style) layout.
    #[serde(default)]
    pub indexer_rope_interleave: Option<bool>,
    /// Per-layer indexer variant ("full"/"shared"), length ==
    /// `num_hidden_layers`. When absent, synthesized from
    /// `index_skip_topk_offset`/`index_topk_freq`.
    #[serde(default)]
    pub indexer_types: Option<Vec<String>>,
    /// Whether the MTP draft block skips its own indexer and attends
    /// densely over its own cache, instead of running its own indexer.
    /// This is NOT "reuse the main stack's DSA selection" — see
    /// [`DsaConfig::index_share_for_mtp_iteration`]'s doc comment for the
    /// canonical explanation of why a transplant is impossible and what
    /// "skip" actually means. Absent defaults to `false` in [`DsaConfig`]
    /// — see that field's doc comment for why GGUF and HF legitimately
    /// disagree here.
    #[serde(default)]
    pub index_share_for_mtp_iteration: Option<bool>,

    /// Weight-quantization block from `config.json`, when the checkpoint
    /// carries one. See [`QuantizationConfig`].
    #[serde(default)]
    pub quantization_config: Option<QuantizationConfig>,
}

/// `quantization_config` from config.json.
///
/// The shape below is identical across DeepSeek-V3 / V3.1 / V3.2-Exp,
/// Kimi-K2-Instruct and GLM-5.2-FP8:
/// `{"quant_method":"fp8","fmt":"e4m3","activation_scheme":"dynamic",
/// "weight_block_size":[128,128]}`, with V3.1/V3.2 adding
/// `"scale_fmt":"ue8m0"`.
///
/// Every field is optional and unknown fields are ignored, so a checkpoint
/// using a different scheme entirely (AWQ, GPTQ, compressed-tensors) still
/// deserializes — it just reports a `quant_method` the loader refuses by
/// name rather than failing obscurely on the first quantized tensor.
///
/// `modules_to_not_convert` (GLM-5.2-FP8's per-module exclusion list) is
/// deliberately NOT parsed: the per-tensor header dtype is authoritative
/// and cannot drift from the actual bytes, whereas the list is
/// model-specific and can. Quantization is decided strictly per tensor —
/// DeepSeek-V3's shard 1 holds BF16 `embed_tokens` and layernorms
/// alongside FP8 projections, so a config-driven "this model is FP8" flag
/// would be flatly wrong.
#[derive(Debug, Clone, serde::Deserialize)]
pub struct QuantizationConfig {
    /// `"fp8"` for the DeepSeek-style block scheme. Anything else (`"awq"`,
    /// `"gptq"`, `"compressed-tensors"`) is unsupported.
    #[serde(default)]
    pub quant_method: Option<String>,
    /// Float format of the stored weights; `"e4m3"` is the only supported
    /// value.
    #[serde(default)]
    pub fmt: Option<String>,
    /// `"dynamic"` in every checkpoint inspected. Not consulted: this
    /// engine quantizes no activations.
    #[serde(default)]
    pub activation_scheme: Option<String>,
    /// `[block_rows, block_cols]` of the scale grid; `[128, 128]`
    /// everywhere seen so far. See [`QuantizationConfig::weight_block`].
    #[serde(default)]
    pub weight_block_size: Option<Vec<usize>>,
    /// `"ue8m0"` on V3.1/V3.2. Needs no code path: the scale tensor is
    /// still F32 with the same grid shape, every value merely happens to
    /// be an exact power of two. It is a constraint on the payload's
    /// values, not on its storage format — do not add a u8 scale path.
    #[serde(default)]
    pub scale_fmt: Option<String>,

    /// NVIDIA ModelOpt's algorithm selector: `"NVFP4"` for the packed-FP4
    /// scheme in [`crate::safetensors::nvfp4`]. Paired with
    /// `quant_method: "modelopt"` — ModelOpt reuses the same
    /// `quant_method` for every algorithm it emits, so the algorithm name
    /// is the only thing that distinguishes NVFP4 from FP8 or INT4_AWQ in
    /// one of its exports.
    #[serde(default)]
    pub quant_algo: Option<String>,

    /// compressed-tensors-style per-group scheme description, as ModelOpt
    /// writes it:
    /// `{"group_0": {"targets": ["Linear"], "weights": {"num_bits": 4,
    /// "type": "float", "group_size": 16, ...}}}`.
    ///
    /// Only the `weights` block is read, and only to CHECK it against what
    /// [`crate::safetensors::nvfp4`] implements — the per-tensor header
    /// dtype and companion presence remain authoritative for whether a
    /// given tensor is quantized. `targets`/`ignore` are deliberately not
    /// used for that decision; see [`QuantizationConfig`]'s note on
    /// `modules_to_not_convert`.
    #[serde(default)]
    pub config_groups: Option<std::collections::BTreeMap<String, QuantConfigGroup>>,
}

/// One entry of [`QuantizationConfig::config_groups`].
#[derive(Debug, Clone, serde::Deserialize)]
pub struct QuantConfigGroup {
    /// Module classes the group applies to (`["Linear"]` in every NVFP4
    /// export inspected). Recorded for error messages only.
    #[serde(default)]
    pub targets: Option<Vec<String>>,
    /// Weight-quantization parameters.
    #[serde(default)]
    pub weights: Option<QuantWeightsSpec>,
}

/// The `weights` block of a [`QuantConfigGroup`].
#[derive(Debug, Clone, serde::Deserialize)]
pub struct QuantWeightsSpec {
    /// Bits per stored weight element; `4` for NVFP4.
    #[serde(default)]
    pub num_bits: Option<u32>,
    /// `"float"` for NVFP4's E2M1 code points (as opposed to `"int"`).
    #[serde(rename = "type", default)]
    pub value_type: Option<String>,
    /// Elements sharing one block scale; `16` for NVFP4.
    #[serde(default)]
    pub group_size: Option<usize>,
    /// Whether scales are computed per forward pass. NVFP4 weights are
    /// statically quantized (`false`); a `true` here would mean the stored
    /// scales are placeholders.
    #[serde(default)]
    pub dynamic: Option<bool>,
    /// Whether the quantizer is zero-centred. NVFP4 is symmetric, and an
    /// asymmetric export would need a zero-point tensor this module has no
    /// path for.
    #[serde(default)]
    pub symmetric: Option<bool>,
}

impl QuantizationConfig {
    /// The `[block_rows, block_cols]` tile geometry, defaulting to
    /// `[128, 128]` when `weight_block_size` is absent.
    ///
    /// Any other positive pair is accepted: the dequant code is fully
    /// general over block geometry, so refusing a layout it handles
    /// correctly would be arbitrary.
    pub fn weight_block(&self) -> ModelResult<[usize; 2]> {
        let Some(block) = self.weight_block_size.as_deref() else {
            return Ok(crate::safetensors::fp8::FP8_DEFAULT_BLOCK);
        };
        match block {
            [rows, cols] if *rows > 0 && *cols > 0 => Ok([*rows, *cols]),
            other => Err(ModelError::ConfigError(format!(
                "quantization_config.weight_block_size must be two positive \
                 entries, got {other:?}"
            ))),
        }
    }

    /// Whether this block declares NVIDIA ModelOpt's NVFP4 scheme.
    ///
    /// Both fields are required: ModelOpt stamps `quant_method:
    /// "modelopt"` on every algorithm it exports, so the method alone
    /// does not identify the payload, and `quant_algo` alone would accept
    /// an `"NVFP4"` written by some other producer whose companion layout
    /// has not been verified.
    pub fn is_nvfp4(&self) -> bool {
        self.quant_method.as_deref() == Some(crate::safetensors::nvfp4::QUANT_METHOD)
            && self.quant_algo.as_deref() == Some(crate::safetensors::nvfp4::QUANT_ALGO)
    }

    /// The NVFP4 group size to decode with, after checking every other
    /// field of the `config_groups` weight spec against what
    /// [`crate::safetensors::nvfp4`] implements.
    ///
    /// An absent `config_groups` defaults to
    /// [`crate::safetensors::nvfp4::NVFP4_GROUP_SIZE`]: the group size is
    /// fixed at 16 by the NVFP4 definition itself, so a config that names
    /// the algorithm but omits the redundant restatement is still
    /// unambiguous. Anything that CONTRADICTS the definition is refused by
    /// name rather than decoded into noise.
    pub fn nvfp4_group_size(&self) -> ModelResult<usize> {
        use crate::safetensors::nvfp4::{NVFP4_GROUP_SIZE, NVFP4_NUM_BITS};

        let Some(groups) = self.config_groups.as_ref() else {
            return Ok(NVFP4_GROUP_SIZE);
        };
        // Every export inspected carries exactly one group ("group_0")
        // targeting `["Linear"]`. Several groups would mean per-module
        // geometry, which the per-tensor decode path cannot express (it is
        // handed one group size for the whole checkpoint), so refuse
        // rather than silently applying the first group everywhere.
        if groups.len() > 1 {
            return Err(ModelError::ConfigError(format!(
                "quantization_config.config_groups declares {} groups ({}); NVFP4 \
                 loading supports a single group applying to every quantized \
                 Linear, because the decoder is handed one group size for the \
                 whole checkpoint",
                groups.len(),
                groups.keys().cloned().collect::<Vec<_>>().join(", "),
            )));
        }
        let Some((group_name, group)) = groups.iter().next() else {
            return Ok(NVFP4_GROUP_SIZE);
        };
        let Some(weights) = group.weights.as_ref() else {
            return Ok(NVFP4_GROUP_SIZE);
        };
        let where_ = format!("quantization_config.config_groups.{group_name}.weights");
        if let Some(bits) = weights.num_bits
            && bits != NVFP4_NUM_BITS
        {
            return Err(ModelError::ConfigError(format!(
                "{where_}.num_bits={bits} is not supported; NVFP4 stores {NVFP4_NUM_BITS}-bit \
                 E2M1 values, two packed per U8 byte"
            )));
        }
        if let Some(kind) = weights.value_type.as_deref()
            && kind != "float"
        {
            return Err(ModelError::ConfigError(format!(
                "{where_}.type=\"{kind}\" is not supported; NVFP4 weights are \
                 floating-point (E2M1), not integer"
            )));
        }
        if weights.dynamic == Some(true) {
            return Err(ModelError::ConfigError(format!(
                "{where_}.dynamic=true is not supported; the stored `weight_scale` \
                 companions would be placeholders recomputed at runtime, and this \
                 loader dequantizes statically from them"
            )));
        }
        if weights.symmetric == Some(false) {
            return Err(ModelError::ConfigError(format!(
                "{where_}.symmetric=false is not supported; an asymmetric NVFP4 \
                 export carries a zero-point tensor per group, which this loader \
                 has no path for"
            )));
        }
        match weights.group_size {
            None => Ok(NVFP4_GROUP_SIZE),
            Some(NVFP4_GROUP_SIZE) => Ok(NVFP4_GROUP_SIZE),
            Some(other) => Err(ModelError::ConfigError(format!(
                "{where_}.group_size={other} is not supported; NVFP4 is defined at \
                 {NVFP4_GROUP_SIZE} elements per block scale, and the \
                 `weight_scale` companions of this checkpoint are shaped \
                 [rows, cols / {NVFP4_GROUP_SIZE}]"
            ))),
        }
    }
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
    /// NTK-alpha scaling factor (Hunyuan `dynamic` rope_scaling.alpha).
    /// Distinct from YaRN's `factor` — this rescales the RoPE base directly.
    #[serde(default)]
    pub alpha: Option<f32>,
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
            // `config.json` comes from an untrusted checkpoint, so a
            // `text_config` that is a string or an array is a malformed
            // input, not an invariant violation. Resolve the object once
            // and error out rather than unwrapping at each hoist below.
            let merged_obj = merged.as_object_mut().ok_or_else(|| {
                ModelError::ConfigError("config.json: `text_config` must be a JSON object".into())
            })?;
            // Keep top-level model_type if present (e.g., "gemma4")
            if let Some(mt) = raw.get("model_type") {
                merged_obj.insert("model_type".into(), mt.clone());
            }
            if let Some(tie) = raw.get("tie_word_embeddings") {
                merged_obj.insert("tie_word_embeddings".into(), tie.clone());
            }
            // `quantization_config` is a whole-checkpoint property that
            // lives at the top level, never inside `text_config`, so a
            // multimodal wrapper (Kimi-VL and friends) would otherwise
            // silently drop it and load FP8 weights with the wrong block
            // geometry. `entry`, not `insert`: a text_config that does
            // carry one wins.
            if let Some(quant) = raw.get("quantization_config") {
                merged_obj
                    .entry("quantization_config")
                    .or_insert_with(|| quant.clone());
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

            // Hy3: rope_parameters is a FLAT object (not the Gemma 4
            // sliding/full split above): { "rope_theta": 11158840.0,
            // "rope_type": "default" }. Only fires if the top-level
            // rope_theta field (and the Gemma 4 nested form above) didn't
            // already set it.
            if config.rope_theta.is_none()
                && let Some(rp) = obj.get("rope_parameters").and_then(|v| v.as_object())
                && let Some(theta) = rp.get("rope_theta").and_then(|v| v.as_f64())
            {
                config.rope_theta = Some(theta as f32);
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
            // GLM-5.2: DeepSeek-V3.2-shaped (MLA + sigmoid noaux_tc MoE) plus
            // a DSA "lightning indexer" on top.
            Some("glm_moe_dsa") => Architecture::GlmMoeDsa,
            Some("mixtral") => Architecture::Mixtral,
            // Qwen2/Qwen3 MoE family (non-MLA, per-layer softmax router).
            Some("qwen3_moe") => Architecture::Qwen3Moe,
            Some("qwen2_moe") => Architecture::Qwen2Moe,
            Some("gemma4") | Some("gemma4_text") => Architecture::Gemma4,
            Some("gemma2") | Some("gemma2_text") => Architecture::Gemma2,
            Some("gemma") => Architecture::Gemma,
            Some("hunyuan_v1_dense") => Architecture::HunyuanDense,
            Some("hunyuan_v1_moe") => Architecture::HunyuanMoe,
            Some("hy_v3") => Architecture::Hy3,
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

        // NOTE: for MLA families (GLM-5.2, DeepSeek V2/V3, Kimi-K2) this field
        // is inert — MLA uses a latent KV cache and no attention/cache-sizing
        // code reads `num_kv_heads`. The GGUF path maps GLM's `head_count_kv`
        // to 1 while this HF path yields `num_key_value_heads` (64 for GLM), so
        // the two `ModelConfig`s differ on this one field; the divergence is
        // harmless precisely because the value is unused for MLA.
        let num_kv_heads = self.num_key_value_heads.unwrap_or(num_heads);
        let head_dim = self.head_dim.unwrap_or(hidden_size / num_heads);
        let intermediate_size = self.intermediate_size.unwrap_or(hidden_size * 4 * 2 / 3);
        let max_seq_len = self.max_position_embeddings.unwrap_or(2048);
        // `max_position_embeddings` is attacker-controlled (it comes straight
        // from an untrusted config.json) and sizes allocations elsewhere —
        // most notably the per-layer `[max_seq_len, index_head_dim]` DSA
        // indexer buffer built below. Bound it the same way
        // `MAX_GLM_DSA_LAYERS` bounds `num_hidden_layers` (CWE-789): the
        // longest published context window as of this writing is
        // 1,048,576 (GLM-5.2's own `max_position_embeddings`), so 16,777,216
        // (2^24) leaves 16x headroom for any real model while still
        // rejecting a multi-billion-token value designed to blow up a
        // downstream allocation.
        const MAX_HF_SEQ_LEN: usize = 16_777_216;
        if max_seq_len > MAX_HF_SEQ_LEN {
            return Err(ModelError::ConfigError(format!(
                "max_position_embeddings {max_seq_len} exceeds supported maximum {MAX_HF_SEQ_LEN}"
            )));
        }
        let norm_eps = self.rms_norm_eps.unwrap_or(1e-5);
        let vocab_size = self.vocab_size.unwrap_or(32000);

        // Determine RoPE type from architecture
        let architecture = self.architecture();
        let rope_type = match architecture {
            Architecture::Qwen2 => RopeType::NeoX,
            _ => RopeType::Normal,
        };

        let mut freq_base = self.rope_theta.unwrap_or(10000.0);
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

        // Hunyuan NTK-alpha RoPE rescale (v1 dense/MoE only).
        if matches!(
            architecture,
            Architecture::HunyuanDense | Architecture::HunyuanMoe
        ) {
            let alpha = self
                .rope_scaling
                .as_ref()
                .and_then(|s| s.alpha)
                .unwrap_or(1.0);
            if alpha != 1.0 {
                freq_base = super::config::hunyuan_ntk_alpha_freq_base(freq_base, alpha, head_dim);
            }
        }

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
            dsa: None,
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

        // Hunyuan CLA: cross-layer KV sharing (v1 dense/MoE only). Gated on
        // `use_cla` explicitly — `cla_share_factor` may be present even when
        // CLA is inactive (e.g. the real Hunyuan-7B-Instruct config has both
        // `cla_share_factor: 2` and `use_cla: false`).
        if matches!(
            architecture,
            Architecture::HunyuanDense | Architecture::HunyuanMoe
        ) && self.use_cla == Some(true)
            && let Some(cla_share_factor) = self.cla_share_factor
            && cla_share_factor > 1
        {
            config.kv_source_layer = Some(ModelConfig::build_cla_kv_source_mapping(
                config.num_layers,
                cla_share_factor,
            ));
        }

        // GLM-5.2 declares experts unconditionally (unlike V2-Lite, which can
        // be dense) — a config claiming this architecture without the two
        // load-bearing MoE keys is malformed, so hard-error instead of
        // silently falling back to dense.
        if matches!(architecture, Architecture::GlmMoeDsa) {
            if self.n_routed_experts.unwrap_or(0) == 0 {
                return Err(ModelError::ConfigError(
                    "missing n_routed_experts in config.json".into(),
                ));
            }
            if self.num_experts_per_tok.is_none() {
                return Err(ModelError::ConfigError(
                    "missing num_experts_per_tok in config.json".into(),
                ));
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
        } else if architecture.is_moe()
            && !matches!(architecture, Architecture::HunyuanMoe | Architecture::Hy3)
        {
            // Non-MLA MoE (Qwen2/Qwen3-MoE family): mirror the GGUF path's
            // unconditional expert fields (loader.rs:256-260). Plain softmax
            // router, per-layer — deepseek_moe stays default. Hunyuan-v1-MoE
            // and Hy3 are excluded here even though `is_moe()` includes
            // HunyuanMoe: they use `moe_topk`/booleans instead of
            // `num_experts_per_tok`, and are populated by their own dedicated
            // blocks below instead.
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

        // GLM-5.2 DSA "lightning indexer" — layered on top of the
        // DeepSeek-V3.2-shaped MLA + MoE base filled above.
        if matches!(architecture, Architecture::GlmMoeDsa) {
            let index_n_heads = self.index_n_heads.ok_or_else(|| {
                ModelError::ConfigError("missing index_n_heads in config.json".into())
            })?;
            let index_head_dim = self.index_head_dim.ok_or_else(|| {
                ModelError::ConfigError("missing index_head_dim in config.json".into())
            })?;
            // `index_n_heads` / `index_head_dim` are attacker-controlled
            // (straight from config.json) and size the per-layer
            // `[max_seq_len, index_head_dim]` DSA indexer buffer (and,
            // through `index_n_heads * index_head_dim`, the indexer query
            // projection) — an unbounded value lets a crafted config.json
            // request an arbitrarily large allocation (CWE-789), and the
            // multiplication that sizes it can itself wrap in a release
            // build (CWE-190; see the checked-multiplication fix in
            // `Tensor::zeros`/`Tensor::new`). Real GLM-5.2 ships
            // `index_head_dim: 128` and `index_n_heads: 32`; these ceilings
            // give an 8x/128x margin over that so no real model can hit
            // them.
            const MAX_INDEX_HEAD_DIM: usize = 1024;
            const MAX_INDEX_N_HEADS: usize = 4096;
            if index_head_dim > MAX_INDEX_HEAD_DIM {
                return Err(ModelError::ConfigError(format!(
                    "index_head_dim {index_head_dim} exceeds supported maximum {MAX_INDEX_HEAD_DIM}"
                )));
            }
            if index_n_heads > MAX_INDEX_N_HEADS {
                return Err(ModelError::ConfigError(format!(
                    "index_n_heads {index_n_heads} exceeds supported maximum {MAX_INDEX_N_HEADS}"
                )));
            }
            let index_topk = self.index_topk.ok_or_else(|| {
                ModelError::ConfigError("missing index_topk in config.json".into())
            })?;
            // Same guard as the GGUF loader and the `--dsa-topk` CLI check:
            // top-k 0 selects no positions, so every MLA attention output is
            // exactly zero and the model emits garbage logits with no error.
            if index_topk == 0 {
                return Err(ModelError::ConfigError(
                    "index_topk must be at least 1 in config.json (top-k 0 would select no \
                     positions at all, zeroing every attention output)"
                        .into(),
                ));
            }
            let index_topk_freq = self.index_topk_freq.unwrap_or(1).max(1);
            let index_skip_topk_offset = self.index_skip_topk_offset.unwrap_or(0);
            let rope_interleave = self.indexer_rope_interleave.unwrap_or(true);
            let index_share_for_mtp_iteration = self.index_share_for_mtp_iteration.unwrap_or(false);

            // Bound num_layers before allocating layer_types below — an
            // untrusted config.json could otherwise request an
            // arbitrarily large `Vec<IndexerType>` allocation (CWE-789).
            const MAX_GLM_DSA_LAYERS: usize = 1024;
            if config.num_layers > MAX_GLM_DSA_LAYERS {
                return Err(ModelError::ConfigError(format!(
                    "num_hidden_layers {} exceeds supported maximum {MAX_GLM_DSA_LAYERS}",
                    config.num_layers
                )));
            }

            // Per-layer indexer variant. When the config.json ships an
            // explicit `indexer_types` array it is authoritative — it is the
            // model's own unambiguous statement of which layers compute a
            // selection, and `DsaConfig::layer_is_scheduled` consults it
            // ahead of the closed-form freq/offset/dense-prefix rule.
            // `None` when absent (the GGUF path), where only the closed form
            // is available.
            let layer_types: Option<Vec<IndexerType>> = if let Some(types) = &self.indexer_types {
                if types.len() != config.num_layers {
                    return Err(ModelError::ConfigError(format!(
                        "indexer_types length ({}) does not match num_hidden_layers ({})",
                        types.len(),
                        config.num_layers
                    )));
                }
                Some(
                    types
                        .iter()
                        .map(|t| match t.as_str() {
                            "shared" => Ok(IndexerType::Shared),
                            "full" => Ok(IndexerType::Full),
                            other => Err(ModelError::ConfigError(format!(
                                "unknown indexer_types value {other:?} (expected \"full\" or \"shared\")"
                            ))),
                        })
                        .collect::<ModelResult<Vec<_>>>()?,
                )
            } else {
                None
            };

            let dsa = DsaConfig {
                index_n_heads,
                index_head_dim,
                index_topk,
                index_topk_freq,
                index_skip_topk_offset,
                // Same expression the `DeepSeekMoeConfig` above is built
                // from, so the schedule's copy can never disagree with the
                // MoE config's.
                first_k_dense_replace: self.first_k_dense_replace.unwrap_or(0),
                rope_interleave,
                index_share_for_mtp_iteration,
                layer_types,
            };

            // Load-time consistency check (chosen over a `debug_assert!`:
            // this runs in release too, and a mismatch is a property of the
            // checkpoint, not of our code — aborting on it would refuse to
            // load a model we can still run correctly, since the array
            // wins). It matters because the GGUF conversion of the same
            // model keeps only the closed form: a disagreement here means
            // the two formats would select different layers.
            let disagreements = dsa.schedule_disagreements();
            if !disagreements.is_empty() {
                tracing::warn!(
                    "indexer_types disagrees with the closed-form DSA schedule \
                     (first_k_dense_replace={}, index_skip_topk_offset={}, \
                     index_topk_freq={}) on {} layer(s), first at {:?}; the \
                     explicit array wins, but a GGUF of this model would run \
                     the closed-form schedule instead",
                    dsa.first_k_dense_replace,
                    dsa.index_skip_topk_offset,
                    dsa.index_topk_freq,
                    disagreements.len(),
                    &disagreements[..disagreements.len().min(8)],
                );
            }

            config.dsa = Some(dsa);
        }

        // Hunyuan-v1-MoE: softmax-gated MoE, no bias, no expert grouping.
        // Field names/shapes differ from DeepSeek's (see HfConfig field
        // docs) even though the underlying DeepSeekMoeConfig shape is the
        // same gating math.
        if matches!(architecture, Architecture::HunyuanMoe)
            && let Some(num_experts) = self.num_experts
            && num_experts > 0
        {
            config.num_experts = num_experts;
            config.num_experts_per_token = self
                .moe_topk
                .as_ref()
                .and_then(|v| v.first().copied())
                .unwrap_or(config.num_experts_per_token);
            if let Some(expert_intermediate) = self.moe_intermediate_size {
                config.expert_intermediate_size = expert_intermediate;
            }

            config.deepseek_moe = DeepSeekMoeConfig {
                n_shared_experts: self
                    .num_shared_expert
                    .as_ref()
                    .and_then(|v| v.first().copied())
                    .unwrap_or(0),
                first_k_dense_replace: self.moe_layer_num_skipped.unwrap_or(0),
                moe_layer_freq: 1,
                routed_scaling_factor: self.routed_scaling_factor.unwrap_or(1.0),
                scoring_func: ScoringFunc::Softmax,
                topk_method: TopkMethod::Greedy,
                // Unlike DeepSeek's block above (which defaults to false),
                // Hunyuan's real config.json omits norm_topk_prob and
                // expects true — do not collapse these two defaults if
                // this block is ever merged/refactored with DeepSeek's.
                norm_topk_prob: self.norm_topk_prob.unwrap_or(true),
                n_group: 1,
                topk_group: 1,
            };
        }

        // Hy3: sigmoid-gated MoE with an aux-loss-free expert-routing bias
        // (NoauxTc). Unlike Hunyuan-v1-MoE, scoring_func/topk_method come
        // from booleans (moe_router_use_sigmoid/moe_router_enable_expert_bias)
        // rather than being hardcoded, since Hy3's config.json could in
        // principle express either — though in practice both are always
        // true for this architecture.
        if matches!(architecture, Architecture::Hy3)
            && let Some(num_experts) = self.num_experts
            && num_experts > 0
        {
            config.num_experts = num_experts;
            config.num_experts_per_token = self
                .num_experts_per_tok
                .unwrap_or(config.num_experts_per_token);
            if let Some(expert_intermediate) = self.moe_intermediate_size {
                config.expert_intermediate_size = expert_intermediate;
            }

            let scoring_func = if self.moe_router_use_sigmoid.unwrap_or(true) {
                ScoringFunc::Sigmoid
            } else {
                ScoringFunc::Softmax
            };
            let topk_method = if self.moe_router_enable_expert_bias.unwrap_or(true) {
                TopkMethod::NoauxTc
            } else {
                TopkMethod::Greedy
            };

            config.deepseek_moe = DeepSeekMoeConfig {
                n_shared_experts: self.n_shared_experts.unwrap_or(0),
                first_k_dense_replace: self.first_k_dense_replace.unwrap_or(0),
                moe_layer_freq: 1,
                routed_scaling_factor: self.routed_scaling_factor.unwrap_or(1.0),
                scoring_func,
                topk_method,
                norm_topk_prob: self.norm_topk_prob.unwrap_or(true),
                n_group: 1,
                topk_group: 1,
            };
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
        assert!(
            !c.is_moe_layer(0),
            "layer 0 forced dense by mlp_only_layers"
        );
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

    /// Trimmed real tencent/Hunyuan-7B-Instruct config.json.
    const HUNYUAN_7B_DENSE_CONFIG: &str = r#"{
        "architectures": ["HunYuanDenseV1ForCausalLM"],
        "model_type": "hunyuan_v1_dense",
        "hidden_size": 4096,
        "intermediate_size": 14336,
        "num_hidden_layers": 32,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "attention_head_dim": 128,
        "max_position_embeddings": 32768,
        "rms_norm_eps": 1e-05,
        "rope_theta": 10000.0,
        "vocab_size": 128167,
        "tie_word_embeddings": true,
        "use_qk_norm": true,
        "use_cla": true,
        "cla_share_factor": 2,
        "rope_scaling": {
            "type": "dynamic",
            "alpha": 1000.0,
            "beta_fast": 32,
            "beta_slow": 1,
            "factor": 1.0,
            "mscale": 1.0,
            "mscale_all_dim": 1.0
        }
    }"#;

    #[test]
    fn hunyuan_7b_dense_detects_architecture_and_config() {
        let config = HfConfig::from_json(HUNYUAN_7B_DENSE_CONFIG).unwrap();
        assert_eq!(config.architecture(), Architecture::HunyuanDense);

        let model_config = config.to_model_config().unwrap();
        assert_eq!(model_config.hidden_size, 4096);
        assert_eq!(model_config.num_layers, 32);
        assert_eq!(model_config.num_heads, 32);
        assert_eq!(model_config.num_kv_heads, 8);
        assert!(model_config.tie_word_embeddings);

        // NTK-alpha: base = 10000 * 1000^(128/126), rescaled since alpha != 1.0.
        let expected_base = 10000.0_f32 * 1000.0_f32.powf(128.0 / 126.0);
        assert!(
            (model_config.rope_config.freq_base - expected_base).abs() < 1.0,
            "got {}, expected {}",
            model_config.rope_config.freq_base,
            expected_base
        );

        // CLA: cla_share_factor=2 over 32 layers -> even layers own, odd layers share.
        let kv_source = model_config
            .kv_source_layer
            .expect("CLA mapping must be set");
        assert_eq!(kv_source[0], 0);
        assert_eq!(kv_source[1], 0);
        assert_eq!(kv_source[2], 2);
        assert_eq!(kv_source[3], 2);
    }

    /// Real tencent/Hunyuan-7B-Instruct has cla_share_factor present but
    /// use_cla explicitly false — CLA must NOT activate in this case.
    const HUNYUAN_7B_DENSE_CONFIG_CLA_INACTIVE: &str = r#"{
        "architectures": ["HunYuanDenseV1ForCausalLM"],
        "model_type": "hunyuan_v1_dense",
        "hidden_size": 4096,
        "intermediate_size": 14336,
        "num_hidden_layers": 32,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "attention_head_dim": 128,
        "max_position_embeddings": 32768,
        "rms_norm_eps": 1e-05,
        "rope_theta": 10000.0,
        "vocab_size": 128167,
        "tie_word_embeddings": true,
        "use_qk_norm": true,
        "use_cla": false,
        "cla_share_factor": 2
    }"#;

    #[test]
    fn hunyuan_7b_dense_cla_inactive_when_use_cla_false() {
        let config = HfConfig::from_json(HUNYUAN_7B_DENSE_CONFIG_CLA_INACTIVE).unwrap();
        let model_config = config.to_model_config().unwrap();
        assert!(
            model_config.kv_source_layer.is_none(),
            "CLA must not activate when use_cla is false, even if cla_share_factor is present"
        );
    }

    /// Trimmed real tencent/Hunyuan-A13B-Instruct config.json. Uniform
    /// per-layer arrays (moe_topk, num_shared_expert, moe_intermediate_size)
    /// collapse to their single repeated value in the real file.
    const HUNYUAN_A13B_MOE_CONFIG: &str = r#"{
        "architectures": ["HunYuanMoEV1ForCausalLM"],
        "model_type": "hunyuan_v1_moe",
        "hidden_size": 4096,
        "intermediate_size": 3072,
        "num_hidden_layers": 32,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "max_position_embeddings": 32768,
        "rms_norm_eps": 1e-05,
        "rope_theta": 10000.0,
        "vocab_size": 128167,
        "tie_word_embeddings": true,
        "use_qk_norm": true,
        "use_cla": false,
        "cla_share_factor": 2,
        "num_experts": 64,
        "moe_topk": [8, 8, 8, 8],
        "num_shared_expert": [1, 1, 1, 1],
        "moe_intermediate_size": [3072, 3072, 3072, 3072],
        "moe_layer_num_skipped": 0,
        "norm_topk_prob": true,
        "routed_scaling_factor": 1.0,
        "rope_scaling": {
            "type": "dynamic",
            "alpha": 1000.0,
            "beta_fast": 32,
            "beta_slow": 1,
            "factor": 1.0,
            "mscale": 1.0,
            "mscale_all_dim": 1.0
        }
    }"#;

    #[test]
    fn hunyuan_a13b_moe_detects_architecture_and_config() {
        let config = HfConfig::from_json(HUNYUAN_A13B_MOE_CONFIG).unwrap();
        assert_eq!(config.architecture(), Architecture::HunyuanMoe);

        let model_config = config.to_model_config().unwrap();
        assert_eq!(model_config.num_experts, 64);
        assert_eq!(model_config.num_experts_per_token, 8);
        assert_eq!(model_config.expert_intermediate_size, 3072);
        assert_eq!(model_config.deepseek_moe.n_shared_experts, 1);
        assert_eq!(model_config.deepseek_moe.first_k_dense_replace, 0);
        assert_eq!(model_config.deepseek_moe.scoring_func, ScoringFunc::Softmax);
        assert_eq!(model_config.deepseek_moe.topk_method, TopkMethod::Greedy);
        assert!(model_config.deepseek_moe.norm_topk_prob);
        assert_eq!(model_config.deepseek_moe.routed_scaling_factor, 1.0);
        assert_eq!(model_config.deepseek_moe.n_group, 1);
        assert_eq!(model_config.deepseek_moe.topk_group, 1);

        // CLA still inactive (use_cla: false), same as the Phase 1 fix.
        assert!(model_config.kv_source_layer.is_none());
    }

    #[test]
    fn hunyuan_moe_intermediate_size_accepts_scalar_or_array() {
        let array_json = r#"{"model_type": "hunyuan_v1_moe", "moe_intermediate_size": [512, 512]}"#;
        let config = HfConfig::from_json(array_json).unwrap();
        assert_eq!(config.moe_intermediate_size, Some(512));

        let scalar_json = r#"{"model_type": "deepseek_v2", "moe_intermediate_size": 1408}"#;
        let config = HfConfig::from_json(scalar_json).unwrap();
        assert_eq!(config.moe_intermediate_size, Some(1408));
    }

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

    /// Trimmed real tencent/Hy3/config.json (confirmed against the actual
    /// released file during Phase 3 design revision — not a guess).
    const HY3_CONFIG: &str = r#"{
        "architectures": ["HYV3ForCausalLM"],
        "model_type": "hy_v3",
        "hidden_size": 4096,
        "intermediate_size": 13312,
        "moe_intermediate_size": 1536,
        "num_hidden_layers": 80,
        "num_attention_heads": 64,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "max_position_embeddings": 262144,
        "rms_norm_eps": 1e-05,
        "vocab_size": 120832,
        "tie_word_embeddings": false,
        "first_k_dense_replace": 1,
        "num_experts": 192,
        "num_experts_per_tok": 8,
        "num_shared_experts": 1,
        "moe_router_enable_expert_bias": true,
        "moe_router_use_sigmoid": true,
        "route_norm": true,
        "router_scaling_factor": 2.826,
        "rope_parameters": {
            "rope_theta": 11158840.0,
            "rope_type": "default"
        }
    }"#;

    #[test]
    fn hy3_detects_architecture_and_config() {
        let config = HfConfig::from_json(HY3_CONFIG).unwrap();
        assert_eq!(config.architecture(), Architecture::Hy3);

        let model_config = config.to_model_config().unwrap();
        assert_eq!(model_config.num_experts, 192);
        assert_eq!(model_config.num_experts_per_token, 8);
        assert_eq!(model_config.expert_intermediate_size, 1536);
        assert_eq!(model_config.deepseek_moe.n_shared_experts, 1);
        assert_eq!(model_config.deepseek_moe.first_k_dense_replace, 1);
        assert_eq!(model_config.deepseek_moe.scoring_func, ScoringFunc::Sigmoid);
        assert_eq!(model_config.deepseek_moe.topk_method, TopkMethod::NoauxTc);
        assert!(model_config.deepseek_moe.norm_topk_prob);
        assert_eq!(model_config.deepseek_moe.routed_scaling_factor, 2.826);
        assert_eq!(model_config.deepseek_moe.n_group, 1);
        assert_eq!(model_config.deepseek_moe.topk_group, 1);

        // rope_theta is nested under rope_parameters for Hy3, not top-level.
        assert_eq!(model_config.rope_config.freq_base, 11158840.0);

        // No CLA field exists for Hy3 at all — must stay inactive.
        assert!(model_config.kv_source_layer.is_none());
    }

    #[test]
    fn hy3_field_aliases_accept_renamed_deepseek_shaped_keys() {
        let json = r#"{
            "model_type": "hy_v3",
            "num_experts": 4,
            "num_shared_experts": 2,
            "router_scaling_factor": 1.5,
            "route_norm": false
        }"#;
        let config = HfConfig::from_json(json).unwrap();
        assert_eq!(config.n_shared_experts, Some(2));
        assert_eq!(config.routed_scaling_factor, Some(1.5));
        assert_eq!(config.norm_topk_prob, Some(false));
    }

    /// GLM-5.2 (`GlmMoeDsaForCausalLM`, model_type `glm_moe_dsa`) is
    /// DeepSeek-V3.2-shaped: its config maps 1:1 onto the existing
    /// `MlaConfig` + `DeepSeekMoeConfig`, plus a `DsaConfig` "lightning
    /// indexer". Real config.json values (trimmed to a small
    /// `num_hidden_layers` isn't done here — kept at the real 78 layers).
    /// This JSON omits `indexer_types`, so `layer_types` must be `None` —
    /// we no longer synthesize a full/shared schedule from
    /// skip-offset/freq.
    #[test]
    fn test_glm52_dsa_config() {
        let json = r#"{
            "model_type": "glm_moe_dsa",
            "architectures": ["GlmMoeDsaForCausalLM"],
            "hidden_size": 6144,
            "num_hidden_layers": 78,
            "vocab_size": 154880,
            "num_attention_heads": 64,
            "num_key_value_heads": 64,
            "rms_norm_eps": 1e-5,
            "max_position_embeddings": 1048576,
            "q_lora_rank": 2048,
            "kv_lora_rank": 512,
            "qk_nope_head_dim": 192,
            "qk_rope_head_dim": 64,
            "v_head_dim": 256,
            "rope_interleave": true,
            "n_routed_experts": 256,
            "num_experts_per_tok": 8,
            "n_shared_experts": 1,
            "moe_intermediate_size": 2048,
            "intermediate_size": 12288,
            "first_k_dense_replace": 3,
            "moe_layer_freq": 1,
            "scoring_func": "sigmoid",
            "topk_method": "noaux_tc",
            "norm_topk_prob": true,
            "routed_scaling_factor": 2.5,
            "n_group": 1,
            "topk_group": 1,
            "index_n_heads": 32,
            "index_head_dim": 128,
            "index_topk": 2048,
            "index_topk_freq": 4,
            "index_skip_topk_offset": 3,
            "indexer_rope_interleave": true
        }"#;
        let hf = HfConfig::from_json(json).unwrap();
        assert_eq!(hf.architecture(), Architecture::GlmMoeDsa);
        assert!(hf.architecture().uses_mla());

        let c = hf.to_model_config().unwrap();

        // MLA dims.
        assert_eq!(c.mla.q_lora_rank, Some(2048));
        assert_eq!(c.mla.kv_lora_rank, 512);
        assert_eq!(c.mla.qk_nope_head_dim, 192);
        assert_eq!(c.mla.qk_rope_head_dim, 64);
        assert_eq!(c.mla.v_head_dim, 256);

        // DeepSeek-style MoE.
        assert_eq!(c.num_experts, 256);
        assert_eq!(c.num_experts_per_token, 8);
        assert_eq!(c.deepseek_moe.n_shared_experts, 1);
        assert_eq!(c.deepseek_moe.first_k_dense_replace, 3);
        assert_eq!(c.deepseek_moe.scoring_func, ScoringFunc::Sigmoid);
        assert_eq!(c.deepseek_moe.topk_method, TopkMethod::NoauxTc);
        assert!(c.deepseek_moe.norm_topk_prob);
        assert!((c.deepseek_moe.routed_scaling_factor - 2.5).abs() < 1e-6);

        // DSA "lightning indexer".
        let dsa = c
            .dsa
            .as_ref()
            .expect("dsa config must be populated for GLM-5.2");
        assert_eq!(dsa.index_n_heads, 32);
        assert_eq!(dsa.index_head_dim, 128);
        assert_eq!(dsa.index_topk, 2048);
        assert_eq!(dsa.index_topk_freq, 4);
        assert_eq!(dsa.index_skip_topk_offset, 3);
        assert!(dsa.rope_interleave);
        assert!(
            dsa.layer_types.is_none(),
            "no indexer_types in config.json; layer_types must be None, not a synthesized schedule"
        );
    }

    /// GLM-5.2's config.json declares index_share_for_mtp_iteration; it
    /// governs whether the MTP draft block skips its own indexer and
    /// attends densely over its own cache, or runs its own indexer. See
    /// [`DsaConfig::index_share_for_mtp_iteration`]'s doc comment for the
    /// canonical explanation — it is a skip, not a transplant of the main
    /// stack's selection.
    #[test]
    fn test_glm52_index_share_for_mtp_iteration_is_parsed() {
        let json = r#"{
            "model_type": "glm_moe_dsa",
            "architectures": ["GlmMoeDsaForCausalLM"],
            "hidden_size": 6144,
            "num_hidden_layers": 78,
            "vocab_size": 154880,
            "num_attention_heads": 64,
            "num_key_value_heads": 64,
            "rms_norm_eps": 1e-5,
            "max_position_embeddings": 1048576,
            "q_lora_rank": 2048,
            "kv_lora_rank": 512,
            "qk_nope_head_dim": 192,
            "qk_rope_head_dim": 64,
            "v_head_dim": 256,
            "rope_interleave": true,
            "n_routed_experts": 256,
            "num_experts_per_tok": 8,
            "n_shared_experts": 1,
            "moe_intermediate_size": 2048,
            "intermediate_size": 12288,
            "first_k_dense_replace": 3,
            "moe_layer_freq": 1,
            "scoring_func": "sigmoid",
            "topk_method": "noaux_tc",
            "norm_topk_prob": true,
            "routed_scaling_factor": 2.5,
            "n_group": 1,
            "topk_group": 1,
            "index_n_heads": 32,
            "index_head_dim": 128,
            "index_topk": 2048,
            "index_topk_freq": 4,
            "index_skip_topk_offset": 3,
            "indexer_rope_interleave": true,
            "index_share_for_mtp_iteration": true
        }"#;
        let cfg = HfConfig::from_json(json)
            .unwrap()
            .to_model_config()
            .unwrap();
        assert!(cfg.dsa.as_ref().unwrap().index_share_for_mtp_iteration);
    }

    /// Absent key defaults to false — sharing is opt-in, so a config that
    /// says nothing gets the self-indexing behavior the weights support.
    #[test]
    fn test_index_share_for_mtp_iteration_defaults_to_false() {
        let json = r#"{
            "model_type": "glm_moe_dsa",
            "architectures": ["GlmMoeDsaForCausalLM"],
            "hidden_size": 6144,
            "num_hidden_layers": 78,
            "vocab_size": 154880,
            "num_attention_heads": 64,
            "num_key_value_heads": 64,
            "rms_norm_eps": 1e-5,
            "max_position_embeddings": 1048576,
            "q_lora_rank": 2048,
            "kv_lora_rank": 512,
            "qk_nope_head_dim": 192,
            "qk_rope_head_dim": 64,
            "v_head_dim": 256,
            "rope_interleave": true,
            "n_routed_experts": 256,
            "num_experts_per_tok": 8,
            "n_shared_experts": 1,
            "moe_intermediate_size": 2048,
            "intermediate_size": 12288,
            "first_k_dense_replace": 3,
            "moe_layer_freq": 1,
            "scoring_func": "sigmoid",
            "topk_method": "noaux_tc",
            "norm_topk_prob": true,
            "routed_scaling_factor": 2.5,
            "n_group": 1,
            "topk_group": 1,
            "index_n_heads": 32,
            "index_head_dim": 128,
            "index_topk": 2048,
            "index_topk_freq": 4,
            "index_skip_topk_offset": 3,
            "indexer_rope_interleave": true
        }"#;
        let cfg = HfConfig::from_json(json)
            .unwrap()
            .to_model_config()
            .unwrap();
        assert!(!cfg.dsa.as_ref().unwrap().index_share_for_mtp_iteration);
    }

    /// GLM-5.2 with an explicit `indexer_types` array must use it verbatim
    /// (as `Some(...)`), not synthesize from skip-offset/freq.
    #[test]
    fn test_glm52_dsa_config_explicit_indexer_types() {
        let json = r#"{
            "model_type": "glm_moe_dsa",
            "hidden_size": 64,
            "num_hidden_layers": 3,
            "num_attention_heads": 4,
            "num_key_value_heads": 4,
            "kv_lora_rank": 512,
            "qk_nope_head_dim": 192,
            "qk_rope_head_dim": 64,
            "v_head_dim": 256,
            "n_routed_experts": 4,
            "num_experts_per_tok": 2,
            "index_n_heads": 32,
            "index_head_dim": 128,
            "index_topk": 2048,
            "indexer_types": ["full", "shared", "full"]
        }"#;
        let hf = HfConfig::from_json(json).unwrap();
        let c = hf.to_model_config().unwrap();
        let dsa = c.dsa.as_ref().unwrap();
        use crate::model::IndexerType::{Full, Shared};
        assert_eq!(dsa.layer_types, Some(vec![Full, Shared, Full]));
    }

    /// GLM-5.2 with an explicit `indexer_types` array whose length doesn't
    /// match `num_hidden_layers` must hard-error rather than silently
    /// producing a wrong-length `layer_types` that misindexes per-layer.
    #[test]
    fn test_glm52_dsa_config_indexer_types_length_mismatch_errors() {
        let json = r#"{
            "model_type": "glm_moe_dsa",
            "hidden_size": 64,
            "num_hidden_layers": 3,
            "num_attention_heads": 4,
            "num_key_value_heads": 4,
            "kv_lora_rank": 512,
            "qk_nope_head_dim": 192,
            "qk_rope_head_dim": 64,
            "v_head_dim": 256,
            "n_routed_experts": 4,
            "num_experts_per_tok": 2,
            "index_n_heads": 32,
            "index_head_dim": 128,
            "index_topk": 2048,
            "indexer_types": ["full", "shared"]
        }"#;
        let hf = HfConfig::from_json(json).unwrap();
        let err = hf.to_model_config().unwrap_err();
        assert!(
            err.to_string().contains("indexer_types"),
            "error must mention indexer_types, got: {err}"
        );
    }

    /// GLM-5.2 config missing the load-bearing MoE keys must hard-error
    /// rather than silently falling back to a dense model.
    #[test]
    fn test_glm52_dsa_config_missing_moe_keys_errors() {
        let json = r#"{
            "model_type": "glm_moe_dsa",
            "hidden_size": 64,
            "num_hidden_layers": 3,
            "num_attention_heads": 4,
            "num_key_value_heads": 4
        }"#;
        let hf = HfConfig::from_json(json).unwrap();
        let err = hf.to_model_config().unwrap_err();
        assert!(err.to_string().contains("missing n_routed_experts"));
    }

    /// GLM-5.2 config with `n_routed_experts` present but
    /// `num_experts_per_tok` omitted must hard-error rather than silently
    /// defaulting the MoE top-k.
    #[test]
    fn test_glm52_dsa_config_missing_num_experts_per_tok_errors() {
        let json = r#"{
            "model_type": "glm_moe_dsa",
            "hidden_size": 64,
            "num_hidden_layers": 3,
            "num_attention_heads": 4,
            "num_key_value_heads": 4,
            "kv_lora_rank": 512,
            "qk_nope_head_dim": 192,
            "qk_rope_head_dim": 64,
            "v_head_dim": 256,
            "n_routed_experts": 4,
            "index_n_heads": 32,
            "index_head_dim": 128,
            "index_topk": 2048
        }"#;
        let hf = HfConfig::from_json(json).unwrap();
        let err = hf.to_model_config().unwrap_err();
        assert!(
            err.to_string().contains("num_experts_per_tok"),
            "error must mention num_experts_per_tok, got: {err}"
        );
    }

    /// GLM-5.2 config missing `index_n_heads` (the DSA lightning indexer's
    /// head count) must hard-error rather than silently defaulting it.
    #[test]
    fn test_glm52_dsa_config_missing_index_n_heads_errors() {
        let json = r#"{
            "model_type": "glm_moe_dsa",
            "hidden_size": 64,
            "num_hidden_layers": 3,
            "num_attention_heads": 4,
            "num_key_value_heads": 4,
            "kv_lora_rank": 512,
            "qk_nope_head_dim": 192,
            "qk_rope_head_dim": 64,
            "v_head_dim": 256,
            "n_routed_experts": 4,
            "num_experts_per_tok": 2,
            "index_head_dim": 128,
            "index_topk": 2048
        }"#;
        let hf = HfConfig::from_json(json).unwrap();
        let err = hf.to_model_config().unwrap_err();
        assert!(
            err.to_string().contains("index_n_heads"),
            "error must mention index_n_heads, got: {err}"
        );
    }

    /// `index_topk: 0` must hard-error, not load. An empty top-k selection
    /// gives `MlaLayer` attention `kv_len == 0` and a `0.0` softmax
    /// denominator, so every attention output is exactly zero and the model
    /// emits garbage logits with no error raised anywhere. The GGUF loader
    /// and the `--dsa-topk` CLI flag reject the same value.
    #[test]
    fn test_glm52_dsa_config_zero_index_topk_errors() {
        let json = r#"{
            "model_type": "glm_moe_dsa",
            "hidden_size": 64,
            "num_hidden_layers": 3,
            "num_attention_heads": 4,
            "num_key_value_heads": 4,
            "kv_lora_rank": 512,
            "qk_nope_head_dim": 192,
            "qk_rope_head_dim": 64,
            "v_head_dim": 256,
            "n_routed_experts": 4,
            "num_experts_per_tok": 2,
            "index_n_heads": 32,
            "index_head_dim": 128,
            "index_topk": 0
        }"#;
        let hf = HfConfig::from_json(json).unwrap();
        let err = hf.to_model_config().unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("index_topk") && msg.contains("at least 1"),
            "error must name index_topk and its minimum, got: {msg}"
        );
    }

    /// GLM-5.2 config with an explicit `indexer_types` entry that is
    /// neither "full" nor "shared" must hard-error rather than silently
    /// coercing the typo/unknown value to `Full` (Fix 2).
    #[test]
    fn test_glm52_dsa_config_unknown_indexer_type_errors() {
        let json = r#"{
            "model_type": "glm_moe_dsa",
            "hidden_size": 64,
            "num_hidden_layers": 3,
            "num_attention_heads": 4,
            "num_key_value_heads": 4,
            "kv_lora_rank": 512,
            "qk_nope_head_dim": 192,
            "qk_rope_head_dim": 64,
            "v_head_dim": 256,
            "n_routed_experts": 4,
            "num_experts_per_tok": 2,
            "index_n_heads": 32,
            "index_head_dim": 128,
            "index_topk": 2048,
            "indexer_types": ["full", "dense", "full"]
        }"#;
        let hf = HfConfig::from_json(json).unwrap();
        let err = hf.to_model_config().unwrap_err();
        assert!(
            err.to_string().contains("unknown indexer_types"),
            "error must mention unknown indexer_types, got: {err}"
        );
    }

    /// GLM-5.2 config with an absurdly large `num_hidden_layers` must
    /// hard-error before the `layer_types` allocation rather than attempting
    /// a huge `Vec<IndexerType>` allocation (Fix 1, CWE-789).
    #[test]
    fn test_glm52_dsa_config_num_hidden_layers_bound_errors() {
        let json = r#"{
            "model_type": "glm_moe_dsa",
            "hidden_size": 64,
            "num_hidden_layers": 5000,
            "num_attention_heads": 4,
            "num_key_value_heads": 4,
            "kv_lora_rank": 512,
            "qk_nope_head_dim": 192,
            "qk_rope_head_dim": 64,
            "v_head_dim": 256,
            "n_routed_experts": 4,
            "num_experts_per_tok": 2,
            "index_n_heads": 32,
            "index_head_dim": 128,
            "index_topk": 2048
        }"#;
        let hf = HfConfig::from_json(json).unwrap();
        let err = hf.to_model_config().unwrap_err();
        assert!(
            err.to_string().contains("exceeds supported maximum"),
            "error must mention exceeds supported maximum, got: {err}"
        );
    }

    /// GLM-5.2 config with an absurdly large `index_head_dim` must hard-error
    /// before it sizes the per-layer `[max_seq_len, index_head_dim]` DSA
    /// indexer buffer, rather than requesting a huge allocation (CWE-789).
    #[test]
    fn test_glm52_dsa_config_index_head_dim_bound_errors() {
        let json = r#"{
            "model_type": "glm_moe_dsa",
            "hidden_size": 64,
            "num_hidden_layers": 3,
            "num_attention_heads": 4,
            "num_key_value_heads": 4,
            "kv_lora_rank": 512,
            "qk_nope_head_dim": 192,
            "qk_rope_head_dim": 64,
            "v_head_dim": 256,
            "n_routed_experts": 4,
            "num_experts_per_tok": 2,
            "index_n_heads": 32,
            "index_head_dim": 100000000,
            "index_topk": 2048
        }"#;
        let hf = HfConfig::from_json(json).unwrap();
        let err = hf.to_model_config().unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("index_head_dim") && msg.contains("exceeds supported maximum"),
            "error must name index_head_dim and its ceiling, got: {msg}"
        );
    }

    /// GLM-5.2 config with an absurdly large `index_n_heads` must hard-error
    /// for the same reason as `index_head_dim` above (CWE-789).
    #[test]
    fn test_glm52_dsa_config_index_n_heads_bound_errors() {
        let json = r#"{
            "model_type": "glm_moe_dsa",
            "hidden_size": 64,
            "num_hidden_layers": 3,
            "num_attention_heads": 4,
            "num_key_value_heads": 4,
            "kv_lora_rank": 512,
            "qk_nope_head_dim": 192,
            "qk_rope_head_dim": 64,
            "v_head_dim": 256,
            "n_routed_experts": 4,
            "num_experts_per_tok": 2,
            "index_n_heads": 100000000,
            "index_head_dim": 128,
            "index_topk": 2048
        }"#;
        let hf = HfConfig::from_json(json).unwrap();
        let err = hf.to_model_config().unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("index_n_heads") && msg.contains("exceeds supported maximum"),
            "error must name index_n_heads and its ceiling, got: {msg}"
        );
    }

    /// An absurdly large `max_position_embeddings` must hard-error before it
    /// sizes the DSA indexer buffer (or any other max-seq-len-dependent
    /// allocation) rather than requesting a huge allocation (CWE-789).
    #[test]
    fn test_max_position_embeddings_bound_errors() {
        let json = r#"{
            "model_type": "llama",
            "hidden_size": 64,
            "num_hidden_layers": 3,
            "num_attention_heads": 4,
            "max_position_embeddings": 100000000000
        }"#;
        let hf = HfConfig::from_json(json).unwrap();
        let err = hf.to_model_config().unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("max_position_embeddings") && msg.contains("exceeds supported maximum"),
            "error must name max_position_embeddings and its ceiling, got: {msg}"
        );
    }

    /// The DeepSeek-V3 / Kimi-K2 / GLM-5.2-FP8 block, verbatim.
    #[test]
    fn test_quantization_config_fp8_block() {
        let json = r#"{
            "model_type": "deepseek_v3",
            "hidden_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "quantization_config": {
                "activation_scheme": "dynamic",
                "fmt": "e4m3",
                "quant_method": "fp8",
                "weight_block_size": [128, 128]
            }
        }"#;
        let hf = HfConfig::from_json(json).unwrap();
        let quant = hf.quantization_config.as_ref().unwrap();
        assert_eq!(quant.quant_method.as_deref(), Some("fp8"));
        assert_eq!(quant.fmt.as_deref(), Some("e4m3"));
        assert_eq!(quant.activation_scheme.as_deref(), Some("dynamic"));
        assert_eq!(quant.scale_fmt, None);
        assert_eq!(quant.weight_block().unwrap(), [128, 128]);
    }

    /// V3.1/V3.2 add `scale_fmt: "ue8m0"`. It must parse and change
    /// nothing: the companion is still F32 with the same grid shape.
    #[test]
    fn test_quantization_config_ue8m0_scale_fmt() {
        let json = r#"{
            "model_type": "deepseek_v3",
            "hidden_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "quantization_config": {
                "fmt": "e4m3",
                "quant_method": "fp8",
                "scale_fmt": "ue8m0",
                "weight_block_size": [128, 128]
            }
        }"#;
        let quant = HfConfig::from_json(json)
            .unwrap()
            .quantization_config
            .unwrap();
        assert_eq!(quant.scale_fmt.as_deref(), Some("ue8m0"));
        assert_eq!(quant.weight_block().unwrap(), [128, 128]);
    }

    #[test]
    fn test_weight_block_default_and_rejections() {
        let base = |extra: &str| {
            format!(
                r#"{{
                "model_type": "deepseek_v3",
                "hidden_size": 64,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "quantization_config": {{ "quant_method": "fp8"{extra} }}
            }}"#
            )
        };

        // Absent -> [128, 128].
        let quant = HfConfig::from_json(&base(""))
            .unwrap()
            .quantization_config
            .unwrap();
        assert_eq!(quant.weight_block().unwrap(), [128, 128]);

        // A non-128 geometry is accepted: the dequant code is fully general.
        let quant = HfConfig::from_json(&base(r#", "weight_block_size": [3, 3]"#))
            .unwrap()
            .quantization_config
            .unwrap();
        assert_eq!(quant.weight_block().unwrap(), [3, 3]);

        // Wrong arity and zero extents are not.
        for bad in [
            r#", "weight_block_size": [64]"#,
            r#", "weight_block_size": [0, 128]"#,
        ] {
            let quant = HfConfig::from_json(&base(bad))
                .unwrap()
                .quantization_config
                .unwrap();
            let msg = quant.weight_block().unwrap_err().to_string();
            assert!(
                msg.contains("weight_block_size"),
                "error must name the offending key, got: {msg}"
            );
        }
    }

    /// A checkpoint with no `quantization_config` still parses, and the
    /// field is `None` rather than a default that would be mistaken for a
    /// declared FP8 scheme.
    #[test]
    fn test_absent_quantization_config() {
        let json = r#"{
            "model_type": "llama",
            "hidden_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 4
        }"#;
        assert!(
            HfConfig::from_json(json)
                .unwrap()
                .quantization_config
                .is_none()
        );
    }

    /// `quantization_config` is a whole-checkpoint property living at the
    /// TOP level, but `from_json` flattens `text_config` over the top level
    /// for multimodal wrappers. Without the explicit hoist the block is
    /// silently dropped and FP8 weights load with the wrong block geometry.
    #[test]
    fn test_quantization_config_survives_text_config_flattening() {
        let json = r#"{
            "model_type": "kimi_vl",
            "quantization_config": {
                "fmt": "e4m3",
                "quant_method": "fp8",
                "weight_block_size": [128, 128]
            },
            "text_config": {
                "model_type": "deepseek_v3",
                "hidden_size": 64,
                "num_hidden_layers": 2,
                "num_attention_heads": 4
            }
        }"#;
        let hf = HfConfig::from_json(json).unwrap();
        let quant = hf
            .quantization_config
            .as_ref()
            .expect("top-level quantization_config must survive the text_config flattening");
        assert_eq!(quant.quant_method.as_deref(), Some("fp8"));
        assert_eq!(quant.weight_block().unwrap(), [128, 128]);
    }

    /// A nested block wins over the top-level one (the hoist uses `entry`,
    /// not `insert`).
    #[test]
    fn test_text_config_quantization_config_wins() {
        let json = r#"{
            "model_type": "kimi_vl",
            "quantization_config": { "quant_method": "fp8", "weight_block_size": [128, 128] },
            "text_config": {
                "model_type": "deepseek_v3",
                "hidden_size": 64,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "quantization_config": { "quant_method": "fp8", "weight_block_size": [64, 64] }
            }
        }"#;
        let quant = HfConfig::from_json(json)
            .unwrap()
            .quantization_config
            .unwrap();
        assert_eq!(quant.weight_block().unwrap(), [64, 64]);
    }

    /// A foreign scheme still deserializes; the loader refuses it by name
    /// rather than the parser choking.
    #[test]
    fn test_foreign_quant_method_parses() {
        let json = r#"{
            "model_type": "glm4_moe",
            "hidden_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "quantization_config": {
                "quant_method": "compressed-tensors",
                "format": "float-quantized",
                "config_groups": {}
            }
        }"#;
        let quant = HfConfig::from_json(json)
            .unwrap()
            .quantization_config
            .unwrap();
        assert_eq!(quant.quant_method.as_deref(), Some("compressed-tensors"));
        assert_eq!(quant.fmt, None);
    }
}
