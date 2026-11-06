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
#[non_exhaustive]
pub struct HfConfig {
    /// Model type identifier (e.g., "llama", "mistral", "qwen2")
    pub model_type: Option<String>,

    /// The transformers class names (`["LlamaForCausalLM"]`); a fallback
    /// for a config that has no `model_type`.
    /// Kept as raw JSON so a non-standard value (a bare string) does not
    /// make the whole config unparsable; only string array entries are used.
    #[serde(default)]
    pub architectures: Option<serde_json::Value>,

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
    pub partial_rotary_factor: Option<f64>,

    /// The same fraction as GPT-NeoX / Pythia spell it.
    #[serde(default)]
    pub rotary_pct: Option<f64>,

    /// The rotated width itself, as GPT-J / CodeGen / MiniMax spell it.
    #[serde(default)]
    pub rotary_dim: Option<usize>,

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

    /// Number of routed experts as transformers 5 serialises it for
    /// the Qwen MoE family (`num_local_experts`, replacing the hub
    /// checkpoints' `num_experts`). Read only as a fallback for
    /// `num_experts`, and only for Qwen2-MoE / Qwen3-MoE / Qwen3Next
    /// (Mixtral uses the same key natively).
    #[serde(default)]
    pub num_local_experts: Option<usize>,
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

    // ---- GLM-5.3-Flash (Glm5Next) ----
    /// Master switch for mHC multi-stream residuals. The three `hc_*`
    /// values below are meaningless without it, and a checkpoint that
    /// carries them with `mhc: false` is using plain residuals.
    #[serde(default)]
    pub mhc: Option<bool>,

    /// Number of mHC residual streams (`n` in the paper).
    #[serde(default)]
    pub hc_mult: Option<usize>,

    /// Sinkhorn-Knopp iterations projecting the residual mixer onto the
    /// doubly stochastic manifold.
    #[serde(default)]
    pub hc_sinkhorn_iters: Option<usize>,

    /// Numerical floor for the Sinkhorn row/column sums.
    #[serde(default)]
    pub hc_eps: Option<f32>,

    /// Per-layer token-mixer schedule. The accepted values are
    /// `"linear_attention"`, `"deepseek_sparse_attention"` and
    /// `"full_attention"` — the last two both mean full attention, and the
    /// checkpoint uses whichever its converter wrote.
    ///
    /// Distinct from [`Self::sliding_window_pattern`], which reads the same
    /// JSON key for Gemma's two-valued sliding/full pattern. The two
    /// vocabularies overlap on `"full_attention"`, so the model type breaks
    /// the tie; see the mapping in `from_json`.
    #[serde(default)]
    pub layer_types: Option<Vec<String>>,

    /// KDA linear-attention block.
    #[serde(default)]
    pub linear_attn_config: Option<LinearAttnConfig>,

    // ---------------------------------------------------------------------
    // DeepSeek-V4.1 GGUF sidecar fallback (Plan 1).
    //
    // The published V4.1 GGUFs (e.g. apetersson/DeepSeek-V4.1-Flash-GGUF)
    // omit most CSA2 keys from GGUF metadata; the sibling `config.json`
    // `text_config` sitting next to the GGUF carries them instead. These
    // fields are fallback-only: the GGUF loader (`model/loader.rs`) reads
    // them iff the corresponding GGUF key is absent (or the schedule is
    // a short placeholder). Field names are pinned by inspecting the
    // real sidecar's `text_config` — note they do NOT all match the GGUF
    // suffixes (`index_n_heads`/`index_head_dim`/`index_topk` already
    // exist above; the compress-path rope base is `compress_rope_theta`,
    // not `compress_rope_freq_base`).
    //
    // `q_lora_rank`, `qk_rope_head_dim` and the MoE scoring keys already
    // exist above but are deliberately NOT consumed by the V41 GGUF path:
    // V41 is excluded from `uses_mla()` by design (CSA2 is not MLA), and
    // its forward stubs until Plan 2.
    // ---------------------------------------------------------------------
    /// Per-layer compress schedule (`0` = dense, `1` = Reuse-group, `2` =
    /// compressing layer); backs `attention.compress_ratios`.
    #[serde(default)]
    pub compress_ratios: Option<Vec<u32>>,
    /// KV-sharing source layers; backs `attention.kv_source_layer_ids`.
    #[serde(default)]
    pub kv_source_layer_ids: Option<Vec<u32>>,
    /// Index-sharing source layers; backs `attention.index_source_layer_ids`.
    #[serde(default)]
    pub index_source_layer_ids: Option<Vec<u32>>,
    /// Candidate-pool source layer; backs `attention.candidate_source_layer_id`.
    #[serde(default)]
    pub candidate_source_layer_id: Option<u32>,
    /// Candidate-pool top-k blocks; backs `attention.candidate_topk_blocks`.
    #[serde(default)]
    pub candidate_topk_blocks: Option<u32>,
    /// Candidate-pool block size; backs `attention.candidate_block_size`.
    #[serde(default)]
    pub candidate_block_size: Option<u32>,
    /// Engram conditional-memory layers; backs `attention.engram_layer_ids`.
    #[serde(default)]
    pub engram_layer_ids: Option<Vec<u32>>,
    /// DSpark draft-target layers; backs `attention.dspark_target_layer_ids`.
    #[serde(default)]
    pub dspark_target_layer_ids: Option<Vec<u32>>,
    /// Compress-path rope base (160000.0 on the real checkpoint); backs
    /// `attention.compress_rope_freq_base`.
    #[serde(default)]
    pub compress_rope_theta: Option<f32>,
    /// Grouped-O output groups (8); backs `attention.output_group_count`.
    #[serde(default)]
    pub o_groups: Option<usize>,
    /// Per-group output LoRA rank (1024); backs `attention.output_lora_rank`.
    #[serde(default)]
    pub o_lora_rank: Option<usize>,
    // NOTE: GLM-5.3-Flash also declares `mla_use_nope`, `index_kpool`,
    // `index_kpool_compress`, `index_kpool_always_select_tail` and
    // `swiglu_limit`. They are deliberately NOT parsed yet: nothing reads
    // them until the NoPE-MLA / k-pool-indexer and MoE phases land, and a
    // field that is parsed but never read is indistinguishable from one
    // that is parsed and silently ignored. They arrive with the code that
    // consumes them, together with their validation and tests.

    // ---------------------------------------------------------------------
    // Qwen4Exp (`qwen4_exp` / `qwen4_exp_text`). These feed the SafeTensors
    // -> GGUF converter; the GGUF loader reads its own `qwen4exp.*` keys.
    // ---------------------------------------------------------------------
    /// Hyper-connection residual streams.
    #[serde(default)]
    pub hc_count: Option<usize>,
    /// Hyper-connection bottleneck rank.
    #[serde(default)]
    pub hc_lowrank: Option<usize>,
    /// PLE heads hashed per n-gram.
    #[serde(default)]
    pub heads_per_ngram: Option<usize>,
    /// PLE n-gram length.
    #[serde(default)]
    pub ngram_size: Option<usize>,
    /// QSA indexer token budget (`indexer.top_k`).
    #[serde(default)]
    pub indexer_budget: Option<usize>,
    /// QSA block size in tokens for sparse layers (`compress_ratios`).
    #[serde(default)]
    pub indexer_compress_ratio: Option<usize>,
    /// QSA indexer per-head dimension.
    #[serde(default)]
    pub indexer_head_dim: Option<usize>,
    /// QSA indexer query heads.
    #[serde(default)]
    pub indexer_n_heads: Option<usize>,
    /// Gated DeltaNet depthwise conv kernel.
    #[serde(default)]
    pub linear_conv_kernel_dim: Option<usize>,
    /// Gated DeltaNet per-key-head state dimension.
    #[serde(default)]
    pub linear_key_head_dim: Option<usize>,
    /// Gated DeltaNet key heads.
    #[serde(default)]
    pub linear_num_key_heads: Option<usize>,
    /// Gated DeltaNet value heads.
    #[serde(default)]
    pub linear_num_value_heads: Option<usize>,
    /// Gated DeltaNet per-value-head dimension.
    #[serde(default)]
    pub linear_value_head_dim: Option<usize>,
    /// PLE depthwise conv kernel over the fused signal.
    #[serde(default)]
    pub ple_conv_kernel_size: Option<usize>,
    /// PLE projection width; falls back to `hidden_size`.
    #[serde(default)]
    pub ple_embed_dim: Option<usize>,
    /// One-indexed PLE layer ids.
    #[serde(default)]
    pub ple_layer_ids: Option<Vec<usize>>,
    /// Always-on shared-expert FFN width.
    #[serde(default)]
    pub shared_expert_intermediate_size: Option<usize>,
    /// Full-attention stride when `layer_types` is absent.
    #[serde(default)]
    pub full_attention_interval: Option<usize>,
}

/// The `linear_attn_config` block of a Glm5Next `config.json`.
#[derive(Debug, Clone, serde::Deserialize)]
pub struct LinearAttnConfig {
    /// KDA heads.
    #[serde(default)]
    pub num_heads: Option<usize>,
    /// Per-head key/value dimension.
    #[serde(default)]
    pub head_dim: Option<usize>,
    /// Causal depthwise convolution width applied to q, k and v.
    #[serde(default)]
    pub short_conv_kernel_size: Option<usize>,
    /// Floor on the per-channel log decay.
    #[serde(default)]
    pub gate_lower_bound: Option<f32>,
    /// Absolute indices of the KDA layers. Redundant with
    /// [`HfConfig::layer_types`]; kept so the two can be cross-checked
    /// rather than one silently overriding the other.
    #[serde(default)]
    pub kda_layers: Option<Vec<usize>>,
    /// Absolute indices of the full-attention layers.
    #[serde(default)]
    pub full_attn_layers: Option<Vec<usize>>,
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
    /// scheme in `crate::safetensors::nvfp4`. Paired with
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
    /// `crate::safetensors::nvfp4` implements — the per-tensor header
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
    /// `crate::safetensors::nvfp4` implements.
    ///
    /// An absent `config_groups` defaults to
    /// `crate::safetensors::nvfp4::NVFP4_GROUP_SIZE`: the group size is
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

/// HF `model_type`s whose transformers attention pairs RoPE dims
/// interleaved, `(x[2i], x[2i+1])`, rather than half-split (see the pairing
/// comment in [`HfConfig::to_model_config`]).
fn hf_model_type_interleaves_rope(model_type: &str) -> bool {
    matches!(
        model_type,
        "cohere"
            | "cohere2"
            | "glm"
            | "glm4"
            | "gptj"
            | "ernie4_5"
            | "ernie4_5_moe"
            | "helium"
            | "llama4"
            | "llama4_text"
    )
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
            //
            // `layer_types` is not Gemma's alone: Glm5Next uses the same key
            // for a "linear_attention"/"deepseek_sparse_attention"/
            // "full_attention" schedule, and mapping that would hand every
            // consumer an all-false window pattern reading as "this model
            // has a sliding-window schedule in which no layer slides".
            //
            // The vocabulary alone cannot separate them: the two OVERLAP on
            // "full_attention", so a Glm5Next checkpoint whose layers are
            // all full attention passes a values-only test and gets exactly
            // the misreading this guard exists to prevent. The MODEL TYPE
            // breaks the tie, and it is the only thing that can — so the
            // key is claimed only for a checkpoint that resolves to a Gemma
            // architecture.
            //
            // The values are still checked, because a Gemma checkpoint
            // writing something outside the pair is one we do not
            // understand. What is deliberately NOT required is that some
            // layer slides: gating on that would drop the field for a
            // Gemma 4 checkpoint that is entirely "full_attention" — and
            // since `sliding_window_pattern` is the sole trigger for the
            // heterogeneous-attention block below (the only place
            // `attention_layer_configs` and `kv_source_layer` are built),
            // that would silently cost such a model its partial rotary
            // factor and its cross-layer KV sharing.
            const GEMMA_LAYER_TYPES: [&str; 2] = ["sliding_attention", "full_attention"];
            if config.sliding_window_pattern.is_none()
                && config.architecture().is_gemma()
                && let Some(layer_types) = obj.get("layer_types").and_then(|v| v.as_array())
                && !layer_types.is_empty()
                && layer_types
                    .iter()
                    .all(|v| v.as_str().is_some_and(|s| GEMMA_LAYER_TYPES.contains(&s)))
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
                    // `rope_parameters` is the authoritative home in
                    // current HF configs; it wins over a legacy top-level
                    // `partial_rotary_factor`.
                    if let Some(prf) = full.get("partial_rotary_factor").and_then(|v| v.as_f64()) {
                        config.partial_rotary_factor = Some(prf);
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

            // Qwen4Exp / Qwen3.5: `rope_parameters` is likewise flat, but
            // carries `partial_rotary_factor` (the Gemma 4 nested arm above
            // never sees it, so read it here). `rope.dimension_count` is
            // `head_dim * partial_rotary_factor`. As above, the
            // `rope_parameters` value wins over a top-level one (which may
            // be absent, null, or a stale legacy copy).
            if let Some(prf) = obj
                .get("rope_parameters")
                .and_then(|v| v.as_object())
                .and_then(|rp| rp.get("partial_rotary_factor"))
                .and_then(|v| v.as_f64())
            {
                config.partial_rotary_factor = Some(prf);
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
            // DeepSeek V4-Flash (hybrid compressed attention + indexer, HC
            // residuals, sqrtsoftplus MoE, MXFP4 experts).
            Some("deepseek_v4") | Some("deepseekv4") => Architecture::DeepSeekV4,
            // DeepSeek V4.1-Flash. The release reports `deepseek_v41` at the
            // wrapper level and `deepseek_v41_text` on the inner text_config
            // (`from_json` descends but preserves the outer model_type, so
            // either can reach here). Unlike the GGUF path — where
            // `deepseek41` maps to the V4 base and is promoted to V4.1 by
            // `resolve_deepseek4_arch`'s schedule check — the config states
            // the architecture outright, so map it directly.
            Some("deepseek_v41") | Some("deepseekv41") | Some("deepseek_v41_text") => {
                Architecture::DeepSeekV41
            }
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
            // GLM-5.3-Flash. The outer wrapper reports "glm5_next" and the
            // text block "glm5_next_text"; `from_json` hoists the outer one
            // over the inner, so both must map here.
            Some("glm5_next") | Some("glm5_next_text") => Architecture::Glm5Next,
            Some("mixtral") => Architecture::Mixtral,
            // Qwen2/Qwen3 MoE family (non-MLA, per-layer softmax router).
            Some("qwen3_moe") => Architecture::Qwen3Moe,
            Some("qwen2_moe") => Architecture::Qwen2Moe,
            // Qwen3-Next / Qwen3-Coder-Next: hybrid Gated DeltaNet + gated
            // full attention with a Qwen-style MoE.
            Some("qwen3_next") => Architecture::Qwen3Next,
            // Qwen4Exp (Qwen3.8-Flash-Next). The text config reports
            // `qwen4_exp_text`; a multimodal wrapper reports `qwen4_exp`, so
            // accept both.
            Some("qwen4_exp") | Some("qwen4_exp_text") => Architecture::Qwen4Exp,
            // Qwen3.5 dense hybrid (Gated DeltaNet + gated full attention).
            // The text config reports `qwen3_5_text`; the multimodal wrapper
            // reports `qwen3_5` (`from_json` keeps the outer model_type).
            Some("qwen3_5") | Some("qwen3_5_text") => Architecture::Qwen35,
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

    /// Rotated width of a partial-RoPE head: `head_dim *
    /// partial_rotary_factor`, with `default` when the config omits the
    /// factor (transformers' own class default). The factor is kept as the
    /// JSON double and the product truncated, exactly as transformers'
    /// `int(head_dim * partial_rotary_factor)`. A factor outside `(0, 1]`
    /// (or one that gives an odd or zero width) would make the runtime
    /// silently fall back to full rotation, so it is refused instead.
    fn partial_rope_dims(&self, head_dim: usize, default: f64) -> ModelResult<usize> {
        if self.partial_rotary_factor.is_none()
            && self.rotary_pct.is_none()
            && let Some(dims) = self.rotary_dim
        {
            if dims == 0 || dims > head_dim || !dims.is_multiple_of(2) {
                return Err(ModelError::ConfigError(format!(
                    "rotary_dim {dims} must be a positive even width no wider than head_dim \
                     {head_dim}"
                )));
            }
            return Ok(dims);
        }
        let factor = self
            .partial_rotary_factor
            .or(self.rotary_pct)
            .unwrap_or(default);
        if !(factor > 0.0 && factor <= 1.0) {
            return Err(ModelError::ConfigError(format!(
                "partial_rotary_factor {factor} is outside (0, 1]"
            )));
        }
        let dims = (head_dim as f64 * factor).floor() as usize;
        if dims == 0 || !dims.is_multiple_of(2) {
            return Err(ModelError::ConfigError(format!(
                "partial_rotary_factor {factor} gives {dims} rotated dims of head_dim \
                 {head_dim}; RoPE needs a positive even width"
            )));
        }
        Ok(dims)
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
        if num_heads == 0 {
            return Err(ModelError::ConfigError(
                "num_attention_heads must be nonzero".into(),
            ));
        }
        // GQA needs whole query groups per KV head; the attention paths
        // index KV heads as `head / (num_heads / num_kv_heads)`. MLA families
        // do not read `num_kv_heads` (see above).
        if !self.architecture().uses_mla()
            && (num_kv_heads == 0 || !num_heads.is_multiple_of(num_kv_heads))
        {
            return Err(ModelError::ConfigError(format!(
                "num_attention_heads {num_heads} is not a multiple of num_key_value_heads \
                 {num_kv_heads}"
            )));
        }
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

        // RoPE pairing, by running each transformers class's own rotate
        // function. Most HF checkpoints rotate half-split pairs
        // (x[i], x[i + d/2]) -- `rotate_half` -- including the LLaMA family.
        // (GGUF LLaMA files are `Normal` only because the GGUF conversion
        // permutes their Q/K rows into interleaved order; HF SafeTensors are
        // never permuted.) Half-split: llama, mistral, mixtral, qwen2,
        // qwen2_moe, qwen3, qwen3_moe, qwen3_next, qwen4_exp, gemma 1-4,
        // hunyuan_v1_dense/moe, hy_v3, phi, phi3, glm4_moe, stablelm,
        // starcoder2, olmo/olmo2, granite/granitemoe, exaone4, gpt_neox,
        // falcon, nemotron, minimax, seed_oss, smollm3, apertus, arcee.
        // Interleaved (x[2i], x[2i+1]): cohere/cohere2, glm/glm4, gptj
        // (`rotate_every_two`), ernie4_5, helium, and llama4 (complex
        // multiplication of adjacent pairs). The MLA families (DeepSeek
        // V2/V3/V4, Kimi K2, GLM-5.2) carry their own RoPE handling and do
        // not read this field.
        let architecture = self.architecture();
        // Keyed on `model_type`; a config without one falls back to its
        // `architectures` class names (`CohereForCausalLM` -> `cohere`).
        let interleaves = match self.model_type.as_deref() {
            Some(t) => hf_model_type_interleaves_rope(t),
            None => self
                .architectures
                .as_ref()
                .and_then(|v| v.as_array())
                .into_iter()
                .flatten()
                .filter_map(|v| v.as_str())
                .any(|class| {
                    let stem = class
                        .trim_end_matches("ForCausalLM")
                        .trim_end_matches("ForConditionalGeneration");
                    hf_model_type_interleaves_rope(&stem.to_ascii_lowercase())
                }),
        };
        let rope_type = if interleaves {
            RopeType::Normal
        } else {
            RopeType::NeoX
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

        // Qwen4Exp keeps its schedule/PLE/SSM geometry in dedicated config
        // types so the canonical `model_config_to_metadata` can emit it.
        let (qsa, qwen4exp) = if matches!(self.architecture(), Architecture::Qwen4Exp) {
            let (qe, qsa) = crate::model::qwen4exp::qwen4exp_from_hf(self, num_layers)?;
            (Some(qsa), Some(qe))
        } else {
            (None, None)
        };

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
            pooling_type: None,
            has_combined_qkv: false,
            uses_layer_norm: false,
            uses_gelu,
            has_ffn_gate: true,
            attention_layer_configs: None,
            kv_source_layer: None,
            mla: crate::model::MlaConfig::default(),
            deepseek_moe: crate::model::DeepSeekMoeConfig::default(),
            dsa: None,
            kda: None,
            mhc: None,
            v4_attn: None,
            v41_attn: if matches!(self.architecture(), Architecture::DeepSeekV41) {
                // Reuses the GGUF path's validation wholesale (empty GgufData
                // + this config as the authoritative sidecar), so SafeTensors
                // and GGUF cannot disagree about what a valid V4.1 schedule is.
                crate::model::loader::v41_attn_from_hf(self, num_layers)?
            } else {
                None
            },
            qsa,
            qwen4exp,
            swiglu_clamp: crate::model::SwigluClampConfig::default(),
            num_nextn_predict_layers: 0,
        };

        // Any family that declares a partial rotary width (StableLM / Phi /
        // GLM4 / Nemotron `partial_rotary_factor`, GPT-NeoX `rotary_pct`,
        // GPT-J / CodeGen / MiniMax `rotary_dim`) rotates only that leading
        // slice;
        // the architecture blocks below set their own (Qwen3Next defaults
        // it), and Gemma 4 derives per-layer dims from its own pattern.
        let declares_partial = self.partial_rotary_factor.is_some()
            || self.rotary_pct.is_some()
            || self.rotary_dim.is_some();
        // MLA families size their own rotary head (`qk_rope_head_dim`) and
        // do not read this width.
        if declares_partial
            && !architecture.has_heterogeneous_attention()
            && !architecture.uses_mla()
        {
            config.rope_config.n_dims = self.partial_rope_dims(config.head_dim, 1.0)?;
        }

        if self.architecture() == Architecture::Qwen3Next {
            // DeltaNet geometry, validated (and bounded) by the same
            // geometry the SafeTensors loader de-groups the fused
            // projections with, so the two cannot disagree.
            let g = crate::safetensors::qwen3next::Qwen3NextGeometry::from_hf(self)?;
            let v_heads = g.num_k_heads * g.kv_ratio;
            config.ssm_conv_kernel = match self.linear_conv_kernel_dim {
                Some(k) if k > 0 && k <= 64 => k,
                other => {
                    return Err(ModelError::ConfigError(format!(
                        "qwen3_next: linear_conv_kernel_dim {other:?} must be in 1..=64"
                    )));
                }
            };
            config.ssm_d_inner = v_heads * g.head_v_dim;
            config.ssm_d_state = g.head_k_dim;
            config.ssm_n_group = g.num_k_heads;
            config.ssm_dt_rank = v_heads;
            // Partial RoPE: the attention reads `n_dims` as the rotated
            // width, not the head width (real checkpoints rotate 64 of 256).
            // transformers' `Qwen3NextConfig` defaults the factor to 0.25.
            config.rope_config.n_dims = self.partial_rope_dims(config.head_dim, 0.25)?;
        }

        if matches!(
            self.architecture(),
            Architecture::Qwen4Exp | Architecture::Qwen35
        ) {
            // The canonical ssm.* keys come from these generic fields
            // (GGUF semantics: inner_size = v_heads * v_dim, state_size =
            // head_k_dim, group_count = k_heads, time_step_rank = v_heads).
            let v_heads = self.linear_num_value_heads.unwrap_or(0);
            config.ssm_conv_kernel = self.linear_conv_kernel_dim.unwrap_or(0);
            config.ssm_d_inner = v_heads.saturating_mul(self.linear_value_head_dim.unwrap_or(0));
            config.ssm_d_state = self.linear_key_head_dim.unwrap_or(0);
            config.ssm_n_group = self.linear_num_key_heads.unwrap_or(0);
            config.ssm_dt_rank = v_heads;
            // The generic MoE emitter sources `expert_weights_norm` from
            // `deepseek_moe.norm_topk_prob`; Qwen4Exp renormalizes top-k
            // (HF's router does), so carry the flag there.
            if self.architecture() == Architecture::Qwen4Exp {
                config.deepseek_moe.norm_topk_prob = self.norm_topk_prob.unwrap_or(true);
            }
            // Partial RoPE: the runtime reads `rope.dimension_count` into
            // `n_dims`, so it must carry the rotated dims, not the head dim.
            config.rope_config.n_dims = self.partial_rope_dims(config.head_dim, 1.0)?;
        }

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
                let global_rope_dims = self.partial_rope_dims(global_head_dim, 1.0)?;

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

        config
            .validate_kv_source_layer()
            .map_err(ModelError::ConfigError)?;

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

                // Absent keys keep the legacy V2 defaults; a present but
                // unknown string is a loud error, not a silent V2 routing
                // (a typo like "sqrt_softplus" would otherwise pick wrong
                // experts with no signal).
                let scoring_func = match self.scoring_func.as_deref() {
                    None | Some("softmax") => ScoringFunc::Softmax,
                    Some("sigmoid") => ScoringFunc::Sigmoid,
                    Some("sqrtsoftplus") => ScoringFunc::SqrtSoftplus,
                    Some(other) => {
                        return Err(ModelError::ConfigError(format!(
                            "unknown scoring_func {other:?} (expected softmax|sigmoid|sqrtsoftplus)"
                        )));
                    }
                };
                let topk_method = match self.topk_method.as_deref() {
                    None | Some("greedy") => TopkMethod::Greedy,
                    Some("noaux_tc") => TopkMethod::NoauxTc,
                    Some("group_limited_greedy") => TopkMethod::GroupLimitedGreedy,
                    Some(other) => {
                        return Err(ModelError::ConfigError(format!(
                            "unknown topk_method {other:?} (expected greedy|noaux_tc|group_limited_greedy)"
                        )));
                    }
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
            // `num_local_experts` is the transformers-5 spelling for the
            // Qwen MoE family only. Mixtral uses the same key natively and
            // does reach this block (it is `is_moe()`), but the SafeTensors
            // path has no Mixtral `block_sparse_moe` mapping, so reading its
            // key here would only change the expert metadata of a checkpoint
            // that cannot build; it keeps `num_experts = 0` as before.
            let local_experts = if matches!(
                architecture,
                Architecture::Qwen2Moe | Architecture::Qwen3Moe | Architecture::Qwen3Next
            ) {
                self.num_local_experts
            } else {
                None
            };
            let n_experts = self
                .num_experts
                .or(local_experts)
                .or(self.n_routed_experts)
                .unwrap_or(0);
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

        if architecture == Architecture::Glm5Next {
            config.kda = Some(self.build_kda_config(config.num_layers)?);
            config.mhc = self.build_mhc_config()?;
        }

        Ok(config)
    }

    /// Build the KDA block for a Glm5Next checkpoint.
    ///
    /// The per-layer schedule is taken from `layer_types`, which is the
    /// authoritative list. `linear_attn_config.kda_layers` /
    /// `full_attn_layers` say the same thing as index sets; they are
    /// cross-checked rather than merged, because a checkpoint whose two
    /// statements of the schedule disagree is one where picking either
    /// silently runs the wrong operator on some layer.
    fn build_kda_config(&self, num_layers: usize) -> ModelResult<crate::model::KdaConfig> {
        use crate::model::TokenMixer;

        let linear = self.linear_attn_config.as_ref().ok_or_else(|| {
            ModelError::ConfigError(
                "glm5_next config.json has no `linear_attn_config`; the KDA \
                 layers cannot be built without their head count and \
                 convolution width"
                    .into(),
            )
        })?;

        let layer_types = self.layer_types.as_ref().ok_or_else(|| {
            ModelError::ConfigError(
                "glm5_next config.json has no `layer_types`; which layers are \
                 linear-attention and which are full attention cannot be \
                 inferred from a formula"
                    .into(),
            )
        })?;

        if layer_types.len() != num_layers {
            return Err(ModelError::ConfigError(format!(
                "glm5_next `layer_types` lists {} layers but \
                 `num_hidden_layers` is {num_layers}",
                layer_types.len()
            )));
        }

        let mixers: Vec<TokenMixer> = layer_types
            .iter()
            .enumerate()
            .map(|(idx, name)| match name.as_str() {
                "linear_attention" => Ok(TokenMixer::LinearAttention),
                "deepseek_sparse_attention" | "full_attention" => {
                    Ok(TokenMixer::SparseFullAttention)
                }
                other => Err(ModelError::ConfigError(format!(
                    "glm5_next `layer_types[{idx}]` is \"{other}\"; the \
                     accepted values are \"linear_attention\", \
                     \"deepseek_sparse_attention\" and \"full_attention\". \
                     Refusing to guess which operator that layer runs"
                ))),
            })
            .collect::<ModelResult<_>>()?;

        let num_heads = linear.num_heads.ok_or_else(|| {
            ModelError::ConfigError("glm5_next `linear_attn_config.num_heads` is missing".into())
        })?;
        let head_dim = linear.head_dim.ok_or_else(|| {
            ModelError::ConfigError("glm5_next `linear_attn_config.head_dim` is missing".into())
        })?;
        let short_conv_kernel_size = linear.short_conv_kernel_size.ok_or_else(|| {
            ModelError::ConfigError(
                "glm5_next `linear_attn_config.short_conv_kernel_size` is missing".into(),
            )
        })?;
        if num_heads == 0 || head_dim == 0 {
            return Err(ModelError::ConfigError(format!(
                "glm5_next KDA geometry is degenerate: num_heads={num_heads}, \
                 head_dim={head_dim}"
            )));
        }
        // Ceilings, in the style of the DSA indexer's: these numbers come
        // out of a checkpoint's own config.json, and each of them sizes an
        // allocation (`num_heads * head_dim * head_dim` of recurrent state
        // per layer per sequence) or a per-token loop trip count. The real
        // checkpoint runs 64 heads of 128, so these leave two orders of
        // magnitude of headroom while keeping a malformed or hostile
        // config.json from asking for a terabyte of state.
        const MAX_KDA_NUM_HEADS: usize = 1024;
        const MAX_KDA_HEAD_DIM: usize = 1024;
        if num_heads > MAX_KDA_NUM_HEADS {
            return Err(ModelError::ConfigError(format!(
                "glm5_next `linear_attn_config.num_heads` is {num_heads}, \
                 above the supported maximum {MAX_KDA_NUM_HEADS}"
            )));
        }
        if head_dim > MAX_KDA_HEAD_DIM {
            return Err(ModelError::ConfigError(format!(
                "glm5_next `linear_attn_config.head_dim` is {head_dim}, \
                 above the supported maximum {MAX_KDA_HEAD_DIM}"
            )));
        }
        if short_conv_kernel_size == 0 {
            return Err(ModelError::ConfigError(
                "glm5_next `short_conv_kernel_size` is 0; the causal \
                 convolution needs at least the current position"
                    .into(),
            ));
        }

        // Absent means "no floor". 0.0 would be a floor of alpha >= 1,
        // i.e. no decay at all, so it cannot be the default. NaN is not a
        // floor at all: every `alpha >= NaN` comparison is false, so a
        // NaN bound silently disables the clamp it exists to enforce.
        let gate_lower_bound = match linear.gate_lower_bound {
            Some(v) if v.is_nan() => {
                return Err(ModelError::ConfigError(
                    "glm5_next `linear_attn_config.gate_lower_bound` is NaN; \
                     a NaN floor compares false against every decay and so \
                     removes the clamp instead of setting it"
                        .into(),
                ));
            }
            Some(v) => v,
            None => f32::NEG_INFINITY,
        };

        let kda = crate::model::KdaConfig {
            num_heads,
            head_dim,
            short_conv_kernel_size,
            gate_lower_bound,
            layer_types: mixers,
        };

        // Cross-check the redundant index lists when the checkpoint gives
        // them, so a disagreement is an error rather than a silent choice.
        // One closure for both lists: they were two copy-pasted loops, and
        // their messages had already drifted apart from each other.
        //
        // The schedule is read back through `KdaConfig::mixer_for_layer`
        // rather than by indexing `layer_types`, so the "what does layer
        // `idx` run" rule lives in exactly one place. That accessor answers
        // "full attention" for an out-of-range index, so the bound is
        // checked explicitly first — otherwise a `full_attn_layers` entry
        // past the end of the stack would pass silently.
        let cross_check =
            |listed: Option<&Vec<usize>>, expected: TokenMixer, field: &str| -> ModelResult<()> {
                let Some(listed) = listed else {
                    return Ok(());
                };
                for &idx in listed {
                    if idx >= num_layers {
                        return Err(ModelError::ConfigError(format!(
                            "glm5_next `linear_attn_config.{field}` names layer \
                         {idx}, past the {num_layers}-layer stack"
                        )));
                    }
                    let actual = kda.mixer_for_layer(idx);
                    if actual != expected {
                        return Err(ModelError::ConfigError(format!(
                            "glm5_next layer {idx} is listed in \
                         `linear_attn_config.{field}`, so `layer_types[{idx}]` \
                         should be {}, but it is {}",
                            layer_type_spelling(expected),
                            layer_type_spelling(actual)
                        )));
                    }
                }
                Ok(())
            };
        cross_check(
            linear.kda_layers.as_ref(),
            TokenMixer::LinearAttention,
            "kda_layers",
        )?;
        cross_check(
            linear.full_attn_layers.as_ref(),
            TokenMixer::SparseFullAttention,
            "full_attn_layers",
        )?;

        Ok(kda)
    }

    /// Build the mHC block, or `None` when the checkpoint uses plain
    /// residuals. `mhc: false` with `hc_*` values present is explicitly
    /// "off", not "on with these settings".
    fn build_mhc_config(&self) -> ModelResult<Option<crate::model::MhcConfig>> {
        if self.mhc != Some(true) {
            return Ok(None);
        }
        let mult = self.hc_mult.ok_or_else(|| {
            ModelError::ConfigError(
                "glm5_next sets `mhc: true` but gives no `hc_mult`; the \
                 residual stream count cannot be guessed"
                    .into(),
            )
        })?;
        if mult == 0 {
            return Err(ModelError::ConfigError(
                "glm5_next `hc_mult` is 0; the residual needs at least one stream".into(),
            ));
        }
        if mult > MAX_HC_MULT {
            return Err(ModelError::ConfigError(format!(
                "glm5_next `hc_mult` is {mult}, above the supported maximum \
                 {MAX_HC_MULT}; the residual is `hc_mult` copies of the whole \
                 hidden state and the mixer is `hc_mult^2` per block"
            )));
        }

        // 0 iterations would leave the mixer un-normalized, i.e. not on the
        // manifold the whole mechanism is defined by.
        let sinkhorn_iters = self.hc_sinkhorn_iters.filter(|n| *n > 0).ok_or_else(|| {
            ModelError::ConfigError(
                "glm5_next sets `mhc: true` but `hc_sinkhorn_iters` is \
                 missing or zero; without the projection the residual \
                 mixer is not doubly stochastic"
                    .into(),
            )
        })?;
        if sinkhorn_iters > MAX_SINKHORN_ITERS {
            return Err(ModelError::ConfigError(format!(
                "glm5_next `hc_sinkhorn_iters` is {sinkhorn_iters}, above the \
                 supported maximum {MAX_SINKHORN_ITERS}; it is the trip count \
                 of a loop that runs per mHC block per layer per token, so a \
                 large value is a wedged core rather than a slow model \
                 (the reference checkpoint uses 20)"
            )));
        }

        // `hc_eps` only floors the Sinkhorn row and column sums, so unlike
        // `hc_sinkhorn_iters` a missing value has a safe answer and does not
        // have to be refused. A non-positive or non-finite one does: zero or
        // negative removes the floor that stops the division by zero, and
        // NaN poisons every entry of the mixer.
        let eps = match self.hc_eps {
            Some(v) if !v.is_finite() || v <= 0.0 => {
                return Err(ModelError::ConfigError(format!(
                    "glm5_next `hc_eps` is {v}; the Sinkhorn row/column floor \
                     must be a positive finite number"
                )));
            }
            Some(v) => v,
            None => DEFAULT_HC_EPS,
        };

        Ok(Some(crate::model::MhcConfig {
            mult,
            sinkhorn_iters,
            eps,
        }))
    }
}

/// Ceiling on `hc_mult`, the residual stream count.
///
/// The residual becomes `hc_mult` copies of the hidden state and the mixer
/// `hc_mult^2` coefficients per mHC block, both of which a checkpoint's own
/// `config.json` would otherwise size without limit. The reference
/// checkpoint uses 4.
const MAX_HC_MULT: usize = 16;

/// Ceiling on `hc_sinkhorn_iters`.
///
/// It is the trip count of an `O(iters * n^2)` loop that runs once per mHC
/// block per layer per token, so an absurd value does not load slowly — it
/// loads fine and then pins a core for the lifetime of the process, holding
/// an inference permit that is never released. The reference checkpoint
/// uses 20; Sinkhorn-Knopp on a 4x4 has long converged by 256.
const MAX_SINKHORN_ITERS: usize = 256;

/// Default Sinkhorn floor when `hc_eps` is absent.
///
/// Safe to default, unlike `hc_sinkhorn_iters`: `eps` only stops a division
/// by zero on a degenerate row or column, so any small positive number
/// gives the same matrix on well-conditioned input, whereas the iteration
/// count changes the matrix itself and so must come from the checkpoint.
const DEFAULT_HC_EPS: f32 = 1e-6;

/// The `layer_types` string a mixer is written as, for error messages that
/// have to name both what the checkpoint said and what it should have said.
fn layer_type_spelling(mixer: crate::model::TokenMixer) -> &'static str {
    match mixer {
        crate::model::TokenMixer::LinearAttention => "\"linear_attention\"",
        crate::model::TokenMixer::SparseFullAttention => {
            "\"deepseek_sparse_attention\" or \"full_attention\""
        }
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

    /// Minimal MLA-branch (DeepSeek V3) fixture exercising the
    /// `scoring_func`/`topk_method` string parsing in `to_model_config`:
    /// the MoE block only runs when `n_routed_experts > 0`.
    fn deepseek_v3_moe_json(extra: &str) -> String {
        format!(
            r#"{{
                "model_type": "deepseek_v3",
                "hidden_size": 64,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "n_routed_experts": 4,
                "num_experts_per_tok": 2
                {extra}
            }}"#
        )
    }

    /// `"sqrtsoftplus"` maps to `ScoringFunc::SqrtSoftplus` (DeepSeek V4
    /// scorer), not a silent V2 fallback.
    #[test]
    fn hf_scoring_sqrtsoftplus_maps() {
        let hf = HfConfig::from_json(&deepseek_v3_moe_json(
            r#", "scoring_func": "sqrtsoftplus", "topk_method": "noaux_tc""#,
        ))
        .unwrap();
        let c = hf.to_model_config().unwrap();
        assert_eq!(c.deepseek_moe.scoring_func, ScoringFunc::SqrtSoftplus);
        assert_eq!(c.deepseek_moe.topk_method, TopkMethod::NoauxTc);
    }

    /// Explicit `"softmax"`/`"greedy"` map to the same defaults the absent
    /// keys produce.
    #[test]
    fn hf_explicit_softmax_greedy_map_to_defaults() {
        let hf = HfConfig::from_json(&deepseek_v3_moe_json(
            r#", "scoring_func": "softmax", "topk_method": "greedy""#,
        ))
        .unwrap();
        let c = hf.to_model_config().unwrap();
        assert_eq!(c.deepseek_moe.scoring_func, ScoringFunc::Softmax);
        assert_eq!(c.deepseek_moe.topk_method, TopkMethod::Greedy);

        let hf = HfConfig::from_json(&deepseek_v3_moe_json("")).unwrap();
        let c = hf.to_model_config().unwrap();
        assert_eq!(c.deepseek_moe.scoring_func, ScoringFunc::Softmax);
        assert_eq!(c.deepseek_moe.topk_method, TopkMethod::Greedy);
    }

    /// A present-but-unknown `scoring_func` (e.g. the `"sqrt_softplus"`
    /// typo) hard-errors rather than silently routing as V2 softmax.
    #[test]
    fn hf_unknown_scoring_func_errors() {
        let hf = HfConfig::from_json(&deepseek_v3_moe_json(
            r#", "scoring_func": "sqrt_softplus""#,
        ))
        .unwrap();
        let err = hf.to_model_config().unwrap_err();
        assert!(
            err.to_string().contains("unknown scoring_func"),
            "error must name the offending key, got: {err}"
        );
    }

    /// A present-but-unknown `topk_method` hard-errors rather than silently
    /// selecting plain greedy top-k.
    #[test]
    fn hf_unknown_topk_method_errors() {
        let hf = HfConfig::from_json(&deepseek_v3_moe_json(r#", "topk_method": "beam_search""#))
            .unwrap();
        let err = hf.to_model_config().unwrap_err();
        assert!(
            err.to_string().contains("unknown topk_method"),
            "error must name the offending key, got: {err}"
        );
    }

    /// V41 GGUF-sidecar fields parse out of a `text_config`-nested
    /// sidecar shaped like the real DeepSeek-V4.1-Flash `config.json`
    /// (trimmed). The loader maps these onto the V41 GGUF keys the
    /// published GGUFs omit.
    #[test]
    fn v41_sidecar_fields_parse_from_text_config() {
        let json = r#"{
            "model_type": "deepseek_v41",
            "text_config": {
                "compress_ratios": [0, 2, 1],
                "kv_source_layer_ids": [2],
                "index_source_layer_ids": [4],
                "candidate_source_layer_id": 3,
                "candidate_topk_blocks": 2048,
                "candidate_block_size": 8,
                "index_n_heads": 32,
                "index_head_dim": 128,
                "index_topk": 512,
                "compress_rope_theta": 160000,
                "o_groups": 8,
                "o_lora_rank": 1024,
                "engram_layer_ids": [1, 14],
                "dspark_target_layer_ids": [37, 38, 39]
            }
        }"#;
        let hf = HfConfig::from_json(json).unwrap();
        assert_eq!(hf.compress_ratios, Some(vec![0, 2, 1]));
        assert_eq!(hf.kv_source_layer_ids, Some(vec![2]));
        assert_eq!(hf.index_source_layer_ids, Some(vec![4]));
        assert_eq!(hf.candidate_source_layer_id, Some(3));
        assert_eq!(hf.candidate_topk_blocks, Some(2048));
        assert_eq!(hf.candidate_block_size, Some(8));
        assert_eq!(hf.index_n_heads, Some(32));
        assert_eq!(hf.index_head_dim, Some(128));
        assert_eq!(hf.index_topk, Some(512));
        assert_eq!(hf.compress_rope_theta, Some(160000.0));
        assert_eq!(hf.o_groups, Some(8));
        assert_eq!(hf.o_lora_rank, Some(1024));
        assert_eq!(hf.engram_layer_ids, Some(vec![1, 14]));
        assert_eq!(hf.dspark_target_layer_ids, Some(vec![37, 38, 39]));
    }

    /// CAI-69: a `config.json` shaped like the REAL DeepSeek-V4.1-Flash release
    /// must (a) detect as `DeepSeekV41` and (b) yield a validated `v41_attn`,
    /// so the SafeTensors path can build the model without any GGUF metadata.
    ///
    /// Values are the real release's (`index_source_layer_ids` is a strict
    /// superset of `kv_source_layer_ids` — layers 24/28/32/36 own an indexer
    /// and no compressor, which is the schedule shape that CAI-68 had to teach
    /// the fused engine to represent).
    #[test]
    fn real_v41_config_detects_arch_and_builds_v41_attn() {
        let json = r#"{
            "model_type": "deepseek_v41",
            "architectures": ["DeepseekV41ForCausalLM"],
            "text_config": {
                "model_type": "deepseek_v41_text",
                "num_hidden_layers": 6,
                "hidden_size": 512,
                "num_attention_heads": 8,
                "vocab_size": 1024,
                "sliding_window": 128,
                "q_lora_rank": 1280,
                "kv_lora_rank": 512,
                "qk_nope_head_dim": 128,
                "qk_rope_head_dim": 64,
                "v_head_dim": 128,
                "compress_ratios": [0, 0, 2, 1, 1, 1],
                "kv_source_layer_ids": [2],
                "index_source_layer_ids": [2, 4],
                "candidate_source_layer_id": 2,
                "candidate_topk_blocks": 2048,
                "candidate_block_size": 8,
                "index_n_heads": 32,
                "index_head_dim": 128,
                "index_topk": 512,
                "compress_rope_theta": 160000,
                "o_groups": 8,
                "o_lora_rank": 1024,
                "engram_layer_ids": [1, 4],
                "dspark_target_layer_ids": [5]
            }
        }"#;
        let hf = HfConfig::from_json(json).unwrap();
        assert_eq!(
            hf.architecture(),
            Architecture::DeepSeekV41,
            "the release states deepseek_v41 outright; no schedule promotion needed"
        );

        let cfg = hf.to_model_config().unwrap();
        let v41 = cfg
            .v41_attn
            .as_ref()
            .expect("SafeTensors path must get a v41_attn from config.json alone");
        assert_eq!(v41.compress_ratios, vec![0, 0, 2, 1, 1, 1]);
        assert_eq!(v41.kv_source, vec![2]);
        assert_eq!(
            v41.index_source,
            vec![2, 4],
            "an index source that owns no compressor is legal (CAI-68)"
        );
        assert_eq!(v41.candidate_source, 2);
        assert_eq!(v41.index_n_heads, 32);
        assert_eq!(v41.index_head_dim, 128);
        assert_eq!(v41.index_top_k, 512);
        assert_eq!(v41.o_groups, 8);
        assert_eq!(v41.o_lora_rank, 1024);
        assert_eq!(v41.engram_layer_ids, vec![1, 4]);
        assert_eq!(v41.dspark_target_layers, vec![5]);
    }

    /// A non-V4.1 config must not sprout a `v41_attn` just because the shared
    /// parser exists.
    #[test]
    fn non_v41_configs_get_no_v41_attn() {
        let hf = HfConfig::from_json(&deepseek_v3_moe_json("")).unwrap();
        assert_ne!(hf.architecture(), Architecture::DeepSeekV41);
        assert!(hf.to_model_config().unwrap().v41_attn.is_none());
    }

    /// Absent V41 sidecar fields stay `None` (a non-V41 `config.json`
    /// must not sprout V41 values).
    #[test]
    fn v41_sidecar_fields_absent_by_default() {
        let json = r#"{"model_type": "qwen3_moe", "hidden_size": 128}"#;
        let hf = HfConfig::from_json(json).unwrap();
        assert_eq!(hf.compress_ratios, None);
        assert_eq!(hf.kv_source_layer_ids, None);
        assert_eq!(hf.o_groups, None);
        assert_eq!(hf.o_lora_rank, None);
    }
}

#[cfg(test)]
mod glm5_next_tests {
    use super::*;
    use crate::model::TokenMixer;

    /// A Glm5Next config.json shaped like the real GLM-5.3-Flash one:
    /// wrapper `model_type` outside, text block nested, a 3:1 KDA/full
    /// schedule, mHC on.
    fn flash_config(layers: usize) -> String {
        let types: Vec<String> = (0..layers)
            .map(|i| {
                if (i + 1) % 4 == 0 {
                    "\"deepseek_sparse_attention\"".to_string()
                } else {
                    "\"linear_attention\"".to_string()
                }
            })
            .collect();
        let kda: Vec<String> = (0..layers)
            .filter(|i| (i + 1) % 4 != 0)
            .map(|i| i.to_string())
            .collect();
        let full: Vec<String> = (0..layers)
            .filter(|i| (i + 1) % 4 == 0)
            .map(|i| i.to_string())
            .collect();
        format!(
            r#"{{
              "architectures": ["Glm5NextForConditionalGeneration"],
              "model_type": "glm5_next",
              "text_config": {{
                "model_type": "glm5_next_text",
                "hidden_size": 4096,
                "intermediate_size": 12288,
                "num_hidden_layers": {layers},
                "num_attention_heads": 64,
                "num_key_value_heads": 64,
                "vocab_size": 154880,
                "max_position_embeddings": 1024,
                "rms_norm_eps": 1e-5,
                "mhc": true,
                "hc_mult": 4,
                "hc_sinkhorn_iters": 20,
                "hc_eps": 1e-06,
                "mla_use_nope": true,
                "qk_rope_head_dim": 0,
                "qk_nope_head_dim": 256,
                "v_head_dim": 256,
                "kv_lora_rank": 512,
                "q_lora_rank": 1536,
                "index_head_dim": 128,
                "index_n_heads": 32,
                "index_topk": 2048,
                "index_kpool": 4,
                "index_kpool_compress": true,
                "index_kpool_always_select_tail": true,
                "swiglu_limit": 10.0,
                "n_routed_experts": 288,
                "n_shared_experts": 1,
                "num_experts_per_tok": 8,
                "moe_intermediate_size": 2048,
                "first_k_dense_replace": 3,
                "scoring_func": "sigmoid",
                "topk_method": "noaux_tc",
                "routed_scaling_factor": 2.5,
                "layer_types": [{types}],
                "linear_attn_config": {{
                  "num_heads": 64,
                  "head_dim": 128,
                  "short_conv_kernel_size": 4,
                  "gate_lower_bound": -5.0,
                  "kda_layers": [{kda}],
                  "full_attn_layers": [{full}]
                }}
              }}
            }}"#,
            types = types.join(","),
            kda = kda.join(","),
            full = full.join(",")
        )
    }

    #[test]
    fn wrapper_model_type_resolves_to_glm5_next() {
        let cfg = HfConfig::from_json(&flash_config(8)).unwrap();
        // The outer "glm5_next" is hoisted over the inner
        // "glm5_next_text"; both must land on the same architecture.
        assert_eq!(cfg.architecture(), Architecture::Glm5Next);
        assert!(cfg.architecture().uses_mla());
        assert!(cfg.architecture().is_hybrid_linear_attention());
    }

    #[test]
    fn the_layer_schedule_comes_from_layer_types() {
        let cfg = HfConfig::from_json(&flash_config(8)).unwrap();
        let model = cfg.to_model_config().unwrap();
        let kda = model.kda.expect("glm5_next must carry a KDA config");
        assert_eq!(kda.layer_types.len(), 8);
        // 3:1 — layers 3 and 7 are full attention here.
        for idx in 0..8 {
            let expected = if (idx + 1) % 4 == 0 {
                TokenMixer::SparseFullAttention
            } else {
                TokenMixer::LinearAttention
            };
            assert_eq!(kda.mixer_for_layer(idx), expected, "layer {idx}");
        }
    }

    #[test]
    fn kda_geometry_matches_the_checkpoint() {
        let model = HfConfig::from_json(&flash_config(8))
            .unwrap()
            .to_model_config()
            .unwrap();
        let kda = model.kda.unwrap();
        assert_eq!(kda.num_heads, 64);
        assert_eq!(kda.head_dim, 128);
        assert_eq!(kda.short_conv_kernel_size, 4);
        assert_eq!(kda.gate_lower_bound, -5.0);
        // 64 * 128 — the width of q/k/v_proj and dt_bias on the real
        // checkpoint, which stores them [8192, 4096] and [8192].
        assert_eq!(kda.num_heads * kda.head_dim, 8192);
    }

    #[test]
    fn mhc_geometry_predicts_the_checkpoints_fused_tensor() {
        let model = HfConfig::from_json(&flash_config(8))
            .unwrap()
            .to_model_config()
            .unwrap();
        let mhc = model.mhc.expect("mhc: true must produce a config");
        assert_eq!(mhc.mult, 4);
        assert_eq!(mhc.sinkhorn_iters, 20);
        assert_eq!(mhc.eps, 1e-6);
        // The real checkpoint stores hc_attn_fn as [24, 4 * 4096] and
        // hc_attn_base as [24]; n^2 + 2n must reproduce that 24. The row
        // layout has exactly one definition — `MhcRows` — and this asserts
        // against it rather than against a second copy on `MhcConfig`.
        let rows = crate::model::mhc::MhcRows::new(mhc.mult);
        assert_eq!(rows.total(), 24);
        assert_eq!(rows.pre().len(), 4);
        assert_eq!(rows.post().len(), 4);
        assert_eq!(rows.res().len(), 16);
    }

    #[test]
    fn mhc_false_means_plain_residuals() {
        let json = flash_config(8).replace("\"mhc\": true", "\"mhc\": false");
        let model = HfConfig::from_json(&json)
            .unwrap()
            .to_model_config()
            .unwrap();
        assert!(
            model.mhc.is_none(),
            "an explicit `mhc: false` must not be read as on"
        );
    }

    #[test]
    fn a_layer_schedule_of_the_wrong_length_is_refused() {
        // 8 layers of schedule against a 9-layer stack.
        let json = flash_config(8).replace("\"num_hidden_layers\": 8", "\"num_hidden_layers\": 9");
        let err = HfConfig::from_json(&json)
            .unwrap()
            .to_model_config()
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("layer_types") && err.contains('9'),
            "the error must name the mismatch: {err}"
        );
    }

    #[test]
    fn an_unknown_layer_type_is_refused_rather_than_guessed() {
        let json = flash_config(8).replace("\"linear_attention\"", "\"mamba\"");
        let err = HfConfig::from_json(&json)
            .unwrap()
            .to_model_config()
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("mamba"),
            "the error must name the operator it will not guess: {err}"
        );
    }

    #[test]
    fn a_schedule_that_contradicts_kda_layers_is_refused() {
        // Claim layer 3 is KDA while layer_types says it is full attention.
        let json =
            flash_config(8).replace("\"kda_layers\": [0,1,2,4,5,6]", "\"kda_layers\": [0,1,2,3]");
        let err = HfConfig::from_json(&json)
            .unwrap()
            .to_model_config()
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("kda_layers") && err.contains('3'),
            "a contradiction between the two schedules must be an error: {err}"
        );
    }

    #[test]
    fn mhc_true_without_hc_mult_is_refused() {
        let json = flash_config(8).replace("\"hc_mult\": 4,", "");
        let err = HfConfig::from_json(&json)
            .unwrap()
            .to_model_config()
            .unwrap_err()
            .to_string();
        assert!(err.contains("hc_mult"), "{err}");
    }

    /// Parse the real GLM-5.3-Flash `config.json`. Gated because the
    /// checkpoint lives only on the Spark nodes:
    ///
    /// ```text
    /// GLM5_NEXT_MODEL_PATH=~/models/GLM-5.3-Flash-NVFP4 cargo test --lib glm5_next
    /// ```
    // `#[ignore]`, not an early `return`: a test that returns early
    // reports "ok", so a CI run without the checkpoint would show this
    // real-checkpoint verification as passing when it never ran. Ignored
    // reports as ignored.
    #[test]
    #[ignore = "needs GLM5_NEXT_MODEL_PATH pointing at a GLM-5.3-Flash checkpoint"]
    fn real_checkpoint_config_parses() {
        let dir = std::env::var("GLM5_NEXT_MODEL_PATH")
            .expect("GLM5_NEXT_MODEL_PATH must be set to run this test");
        let json = std::fs::read_to_string(std::path::Path::new(&dir).join("config.json"))
            .expect("read the checkpoint's config.json");
        let cfg = HfConfig::from_json(&json).expect("parse config.json");
        assert_eq!(cfg.architecture(), Architecture::Glm5Next);

        let model = cfg.to_model_config().expect("build the ModelConfig");
        assert_eq!(model.num_layers, 45);
        assert_eq!(model.hidden_size, 4096);

        let kda = model.kda.expect("KDA config");
        assert_eq!(kda.num_heads, 64);
        assert_eq!(kda.head_dim, 128);
        assert_eq!(kda.short_conv_kernel_size, 4);
        assert_eq!(kda.gate_lower_bound, -5.0);
        // q/k/v_proj are [8192, 4096] and dt_bias [8192] on disk.
        assert_eq!(kda.num_heads * kda.head_dim, 8192);
        // The published 3:1 hybrid: 34 KDA layers, 11 full-attention.
        let linear = (0..model.num_layers)
            .filter(|i| kda.mixer_for_layer(*i) == TokenMixer::LinearAttention)
            .count();
        assert_eq!(linear, 34, "KDA layers");
        assert_eq!(model.num_layers - linear, 11, "full-attention layers");

        let mhc = model.mhc.expect("mHC config");
        assert_eq!(mhc.mult, 4);
        assert_eq!(mhc.sinkhorn_iters, 20);
        // hc_attn_fn is stored [24, 16384]; this is where that 24 comes from.
        assert_eq!(crate::model::mhc::MhcRows::new(mhc.mult).total(), 24);
        assert_eq!(mhc.mult * model.hidden_size, 16384);
    }

    #[test]
    fn glm5_next_layer_types_do_not_become_a_sliding_window_pattern() {
        let cfg = HfConfig::from_json(&flash_config(8)).unwrap();
        // Gemma reads the same JSON key. Claiming an all-false pattern here
        // would tell every consumer this model has a sliding-window
        // schedule in which no layer slides.
        assert!(
            cfg.sliding_window_pattern.is_none(),
            "a schedule with no sliding layers must not populate the Gemma field"
        );
    }

    /// The two `layer_types` vocabularies OVERLAP on "full_attention", so
    /// a values-only test cannot separate them: a Glm5Next checkpoint whose
    /// layers are all full attention satisfies `GEMMA_LAYER_TYPES` exactly
    /// and would be handed the all-false window pattern the guard exists to
    /// prevent. The model type is what breaks the tie.
    #[test]
    fn an_all_full_attention_glm5_next_config_gets_no_window_pattern() {
        let json = flash_config(8)
            .replace("\"deepseek_sparse_attention\"", "\"full_attention\"")
            .replace("\"linear_attention\"", "\"full_attention\"");
        let cfg = HfConfig::from_json(&json).unwrap();
        assert!(
            cfg.architecture().is_hybrid_linear_attention(),
            "the fixture must still resolve to Glm5Next"
        );
        assert!(
            cfg.sliding_window_pattern.is_none(),
            "an all-\"full_attention\" Glm5Next schedule is inside Gemma's \
             vocabulary; only the model type keeps it out of the Gemma field"
        );
    }

    /// "full_attention" is a value the schedule parser accepts, so the
    /// refusal message has to list it. An operator reading a message that
    /// named only two of the three accepted spellings would "fix" a typo by
    /// editing away from a value that already works.
    #[test]
    fn the_layer_type_refusal_lists_every_accepted_value() {
        let json = flash_config(8).replace("\"linear_attention\"", "\"kda\"");
        let err = HfConfig::from_json(&json)
            .unwrap()
            .to_model_config()
            .expect_err("\"kda\" is not a layer type we accept")
            .to_string();
        for accepted in [
            "linear_attention",
            "deepseek_sparse_attention",
            "full_attention",
        ] {
            assert!(
                err.contains(accepted),
                "the refusal must list {accepted}: {err}"
            );
        }
    }

    #[test]
    fn full_attention_is_accepted_in_a_glm5_next_schedule() {
        let json = flash_config(8).replace("\"deepseek_sparse_attention\"", "\"full_attention\"");
        let model = HfConfig::from_json(&json)
            .unwrap()
            .to_model_config()
            .expect("\"full_attention\" names the same operator");
        let kda = model.kda.unwrap();
        assert_eq!(kda.mixer_for_layer(3), TokenMixer::SparseFullAttention);
        assert_eq!(kda.mixer_for_layer(0), TokenMixer::LinearAttention);
    }

    /// The cross-check messages must name BOTH what the index list claims
    /// and what `layer_types` actually says — the two loops were copies of
    /// each other and one of them had already lost the second half.
    #[test]
    fn a_contradicting_full_attn_layers_names_both_sides() {
        // Claim layer 0 is full attention while layer_types says KDA.
        let json = flash_config(8).replace(
            "\"full_attn_layers\": [3,7]",
            "\"full_attn_layers\": [0,3,7]",
        );
        let err = HfConfig::from_json(&json)
            .unwrap()
            .to_model_config()
            .expect_err("the two statements of the schedule disagree")
            .to_string();
        assert!(err.contains("full_attn_layers"), "{err}");
        assert!(err.contains("deepseek_sparse_attention"), "{err}");
        assert!(err.contains("linear_attention"), "{err}");
    }

    #[test]
    fn a_full_attn_layers_index_past_the_stack_is_refused() {
        let json = flash_config(8).replace(
            "\"full_attn_layers\": [3,7]",
            "\"full_attn_layers\": [3,7,99]",
        );
        let err = HfConfig::from_json(&json)
            .unwrap()
            .to_model_config()
            .expect_err("layer 99 does not exist in an 8-layer stack")
            .to_string();
        assert!(
            err.contains("99") && err.contains("full_attn_layers"),
            "{err}"
        );
    }

    // ---------------- ceilings on checkpoint-controlled values ----------

    /// `hc_sinkhorn_iters` is the trip count of a loop that runs per mHC
    /// block per layer per token. A checkpoint declaring a huge value loads
    /// without complaint and then wedges the core that serves it, holding
    /// an inference permit that is never released.
    #[test]
    fn an_absurd_sinkhorn_iteration_count_is_refused() {
        let json = flash_config(8).replace(
            "\"hc_sinkhorn_iters\": 20",
            "\"hc_sinkhorn_iters\": 100000000",
        );
        let err = HfConfig::from_json(&json)
            .unwrap()
            .to_model_config()
            .expect_err("100000000 Sinkhorn iterations per token is a denial of service")
            .to_string();
        assert!(err.contains("hc_sinkhorn_iters"), "{err}");
        assert!(err.contains("256"), "the ceiling must be named: {err}");
    }

    #[test]
    fn the_reference_sinkhorn_iteration_count_is_under_the_ceiling() {
        let model = HfConfig::from_json(&flash_config(8))
            .unwrap()
            .to_model_config()
            .unwrap();
        assert_eq!(model.mhc.unwrap().sinkhorn_iters, 20);
    }

    #[test]
    fn an_absurd_hc_mult_is_refused() {
        let json = flash_config(8).replace("\"hc_mult\": 4", "\"hc_mult\": 4096");
        let err = HfConfig::from_json(&json)
            .unwrap()
            .to_model_config()
            .expect_err("4096 residual streams is 4096 copies of the hidden state")
            .to_string();
        assert!(err.contains("hc_mult") && err.contains("16"), "{err}");
    }

    #[test]
    fn an_absurd_kda_geometry_is_refused() {
        for (field, value) in [
            ("\"num_heads\": 64", "\"num_heads\": 99999"),
            ("\"head_dim\": 128", "\"head_dim\": 99999"),
        ] {
            let json = flash_config(8).replace(field, value);
            let err = HfConfig::from_json(&json)
                .unwrap()
                .to_model_config()
                .expect_err("KDA state is heads * head_dim^2 per layer per sequence")
                .to_string();
            assert!(err.contains("99999") && err.contains("1024"), "{err}");
        }
    }

    // ---------------- hc_eps and gate_lower_bound ----------------

    #[test]
    fn a_non_positive_or_non_finite_hc_eps_is_refused() {
        for bad in ["0.0", "-1e-6", "NaN"] {
            let json = flash_config(8).replace("\"hc_eps\": 1e-06", &format!("\"hc_eps\": {bad}"));
            // serde_json cannot parse a bare NaN literal, so that case is
            // exercised through the struct instead of the JSON text.
            let cfg = match HfConfig::from_json(&json) {
                Ok(mut cfg) => {
                    if bad == "NaN" {
                        cfg.hc_eps = Some(f32::NAN);
                    }
                    cfg
                }
                Err(_) => {
                    let mut cfg = HfConfig::from_json(&flash_config(8)).unwrap();
                    cfg.hc_eps = Some(f32::NAN);
                    cfg
                }
            };
            let err = cfg
                .to_model_config()
                .expect_err("the Sinkhorn floor must be positive and finite")
                .to_string();
            assert!(err.contains("hc_eps"), "{err}");
        }
    }

    #[test]
    fn an_absent_hc_eps_defaults_rather_than_failing() {
        let json = flash_config(8).replace("\"hc_eps\": 1e-06,", "");
        let model = HfConfig::from_json(&json)
            .unwrap()
            .to_model_config()
            .expect("eps only floors a division; a missing one has a safe answer");
        assert_eq!(model.mhc.unwrap().eps, 1e-6);
    }

    #[test]
    fn a_nan_gate_lower_bound_is_refused() {
        let mut cfg = HfConfig::from_json(&flash_config(8)).unwrap();
        cfg.linear_attn_config.as_mut().unwrap().gate_lower_bound = Some(f32::NAN);
        let err = cfg
            .to_model_config()
            .expect_err("every `alpha >= NaN` is false, so a NaN floor is no floor")
            .to_string();
        assert!(err.contains("gate_lower_bound"), "{err}");
    }

    /// The Glm5Next guard keys on Gemma's VOCABULARY, not on whether some
    /// layer slides. Gating on "at least one sliding layer" would drop the
    /// field for an all-full-attention Gemma 4 config — and because
    /// `sliding_window_pattern` is the sole trigger for the
    /// heterogeneous-attention block, that silently costs such a model its
    /// partial rotary factor and its cross-layer KV sharing.
    #[test]
    fn an_all_full_attention_gemma_config_still_gets_a_window_pattern() {
        let json = r#"{
          "model_type": "gemma4_text",
          "hidden_size": 64,
          "intermediate_size": 128,
          "num_hidden_layers": 4,
          "num_attention_heads": 4,
          "num_key_value_heads": 2,
          "head_dim": 16,
          "vocab_size": 256,
          "max_position_embeddings": 128,
          "rms_norm_eps": 1e-6,
          "layer_types": ["full_attention","full_attention","full_attention","full_attention"]
        }"#;
        let cfg = HfConfig::from_json(json).unwrap();
        assert_eq!(
            cfg.sliding_window_pattern,
            Some(vec![false, false, false, false]),
            "an all-full-attention Gemma schedule is still a Gemma schedule"
        );
    }

    #[test]
    fn a_mixed_gemma_schedule_still_maps() {
        let json = r#"{
          "model_type": "gemma4_text",
          "hidden_size": 64,
          "intermediate_size": 128,
          "num_hidden_layers": 3,
          "num_attention_heads": 4,
          "num_key_value_heads": 2,
          "head_dim": 16,
          "vocab_size": 256,
          "max_position_embeddings": 128,
          "rms_norm_eps": 1e-6,
          "layer_types": ["sliding_attention","full_attention","sliding_attention"]
        }"#;
        let cfg = HfConfig::from_json(json).unwrap();
        assert_eq!(cfg.sliding_window_pattern, Some(vec![true, false, true]));
    }

    /// The published `Qwen/Qwen3-Coder-Next` `config.json` (verbatim apart
    /// from dropping inert training keys): `qwen3_next` maps to Qwen3Next,
    /// the DeltaNet geometry lands in the `ssm_*` fields, the MoE routes 10 of
    /// 512 with renormalised top-k, and the top-level
    /// `partial_rotary_factor` makes RoPE rotate 64 of the 256 head dims with
    /// the NeoX (half-split) pairing HF uses.
    #[test]
    fn qwen3_coder_next_hub_config_maps_to_qwen3next() {
        let json = r#"{
          "architectures": ["Qwen3NextForCausalLM"],
          "attention_bias": false,
          "decoder_sparse_step": 1,
          "eos_token_id": 151645,
          "full_attention_interval": 4,
          "head_dim": 256,
          "hidden_act": "silu",
          "hidden_size": 2048,
          "intermediate_size": 5120,
          "linear_conv_kernel_dim": 4,
          "linear_key_head_dim": 128,
          "linear_num_key_heads": 16,
          "linear_num_value_heads": 32,
          "linear_value_head_dim": 128,
          "max_position_embeddings": 262144,
          "mlp_only_layers": [],
          "model_type": "qwen3_next",
          "moe_intermediate_size": 512,
          "norm_topk_prob": true,
          "num_attention_heads": 16,
          "num_experts": 512,
          "num_experts_per_tok": 10,
          "num_hidden_layers": 48,
          "num_key_value_heads": 2,
          "partial_rotary_factor": 0.25,
          "rms_norm_eps": 1e-06,
          "rope_scaling": null,
          "rope_theta": 5000000,
          "shared_expert_intermediate_size": 512,
          "tie_word_embeddings": false,
          "torch_dtype": "bfloat16",
          "vocab_size": 151936
        }"#;
        let hf = HfConfig::from_json(json).unwrap();
        assert_eq!(hf.architecture(), Architecture::Qwen3Next);
        let cfg = hf.to_model_config().unwrap();
        assert_eq!(cfg.num_layers, 48);
        assert_eq!(cfg.head_dim, 256);
        assert_eq!(cfg.num_kv_heads, 2);
        assert_eq!(cfg.ssm_n_group, 16);
        assert_eq!(cfg.ssm_dt_rank, 32);
        assert_eq!(cfg.ssm_d_state, 128);
        assert_eq!(cfg.ssm_d_inner, 32 * 128);
        assert_eq!(cfg.ssm_conv_kernel, 4);
        assert_eq!(cfg.num_experts, 512);
        assert_eq!(cfg.num_experts_per_token, 10);
        assert_eq!(cfg.expert_intermediate_size, 512);
        assert!(cfg.moe_renormalize_topk);
        assert_eq!(cfg.rope_config.n_dims, 64);
        assert_eq!(cfg.rope_config.rope_type, RopeType::NeoX);
        assert!((cfg.rope_config.freq_base - 5_000_000.0).abs() < 1.0);
    }

    /// A tiny Qwen3Next config with `overrides` merged in.
    fn qwen3next_json(overrides: serde_json::Value) -> String {
        let mut v = serde_json::json!({
            "model_type": "qwen3_next",
            "hidden_size": 16,
            "intermediate_size": 24,
            "num_hidden_layers": 4,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "partial_rotary_factor": 0.5,
            "rope_theta": 10000.0,
            "max_position_embeddings": 64,
            "rms_norm_eps": 1e-6,
            "vocab_size": 32,
            "full_attention_interval": 4,
            "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": 4,
            "linear_value_head_dim": 4,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "num_experts": 4,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": 8,
            "shared_expert_intermediate_size": 8,
            "norm_topk_prob": true
        });
        for (k, val) in overrides.as_object().unwrap() {
            v[k] = val.clone();
        }
        v.to_string()
    }

    /// A `partial_rotary_factor` outside `(0, 1]`, or one that leaves an odd
    /// or zero rotated width, would silently fall back to full rotation at
    /// runtime, so the config is refused.
    #[test]
    fn partial_rotary_factor_out_of_range_is_refused() {
        for bad in [0.0, -0.5, 1.5, 0.1] {
            let hf = HfConfig::from_json(&qwen3next_json(
                serde_json::json!({ "partial_rotary_factor": bad }),
            ))
            .unwrap();
            assert!(
                hf.to_model_config().is_err(),
                "partial_rotary_factor {bad} must be refused"
            );
        }
        let hf = HfConfig::from_json(&qwen3next_json(serde_json::json!({}))).unwrap();
        assert_eq!(hf.to_model_config().unwrap().rope_config.n_dims, 4);
        // HF computes int(head_dim * factor) on the JSON double: 20 * 0.7
        // is 14.0 there (0.7 narrowed to f32 would give 13.999999).
        let hf = HfConfig::from_json(&qwen3next_json(
            serde_json::json!({ "head_dim": 20, "partial_rotary_factor": 0.7 }),
        ))
        .unwrap();
        assert_eq!(hf.to_model_config().unwrap().rope_config.n_dims, 14);
        // A config without the factor gets transformers' Qwen3Next default.
        let mut v: serde_json::Value =
            serde_json::from_str(&qwen3next_json(serde_json::json!({}))).unwrap();
        v.as_object_mut().unwrap().remove("partial_rotary_factor");
        let hf = HfConfig::from_json(&v.to_string()).unwrap();
        assert_eq!(hf.to_model_config().unwrap().rope_config.n_dims, 2);
    }

    /// Each DeltaNet field passes its own cap, but the product sizes the
    /// fused projections, so an absurd combination is refused up front.
    #[test]
    fn deltanet_geometry_product_is_bounded() {
        let hf = HfConfig::from_json(&qwen3next_json(serde_json::json!({
            "linear_num_key_heads": 1,
            "linear_num_value_heads": 65536,
            "linear_key_head_dim": 65536,
            "linear_value_head_dim": 65536
        })))
        .unwrap();
        let err = hf.to_model_config().unwrap_err().to_string();
        assert!(err.contains("fused projection rows"), "{err}");
    }

    /// RoPE pairing follows transformers per family: half-split for most,
    /// interleaved for the families whose own rotate function pairs
    /// adjacent dims (established by running each class's rotate function).
    #[test]
    fn hf_rope_pairing_matches_transformers_family() {
        let cfg = |model_type: &str| {
            HfConfig::from_json(&format!(
                r#"{{"model_type": "{model_type}", "hidden_size": 16, "intermediate_size": 24,
                    "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2,
                    "vocab_size": 32, "max_position_embeddings": 64, "rms_norm_eps": 1e-5}}"#
            ))
            .unwrap()
            .to_model_config()
            .unwrap()
            .rope_config
            .rope_type
        };
        for t in [
            "llama", "mistral", "qwen2", "qwen3", "phi3", "stablelm", "gemma",
        ] {
            assert_eq!(cfg(t), RopeType::NeoX, "{t}");
        }
        for t in [
            "cohere", "cohere2", "glm", "glm4", "gptj", "ernie4_5", "helium", "llama4",
        ] {
            assert_eq!(cfg(t), RopeType::Normal, "{t}");
        }
    }

    /// Every spelling of a partial rotary width reaches `n_dims` for a
    /// non-Qwen family (head_dim 16 here).
    #[test]
    fn partial_rotary_width_spellings_reach_n_dims() {
        let dims = |extra: &str| {
            HfConfig::from_json(&format!(
                r#"{{"model_type": "stablelm", "hidden_size": 64, "intermediate_size": 24,
                    "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 4,
                    "vocab_size": 32, "max_position_embeddings": 64, "rms_norm_eps": 1e-5{extra}}}"#
            ))
            .unwrap()
            .to_model_config()
            .unwrap()
            .rope_config
            .n_dims
        };
        assert_eq!(dims(""), 16);
        assert_eq!(dims(r#", "partial_rotary_factor": 0.25"#), 4);
        assert_eq!(dims(r#", "rotary_pct": 0.5"#), 8);
        assert_eq!(dims(r#", "rotary_dim": 6"#), 6);
    }

    /// A config without `model_type` is classified by its `architectures`
    /// class name, and a non-standard `architectures` value does not make
    /// the config unparsable.
    #[test]
    fn architectures_fallback_picks_the_rope_pairing() {
        let cfg = |extra: &str| {
            HfConfig::from_json(&format!(
                r#"{{"hidden_size": 16, "intermediate_size": 24, "num_hidden_layers": 2,
                    "num_attention_heads": 4, "num_key_value_heads": 2, "vocab_size": 32,
                    "max_position_embeddings": 64, "rms_norm_eps": 1e-5{extra}}}"#
            ))
            .unwrap()
            .to_model_config()
            .unwrap()
            .rope_config
            .rope_type
        };
        assert_eq!(
            cfg(r#", "architectures": ["CohereForCausalLM"]"#),
            RopeType::Normal
        );
        assert_eq!(
            cfg(r#", "architectures": ["LlamaForCausalLM"]"#),
            RopeType::NeoX
        );
        assert_eq!(
            cfg(r#", "architectures": "LlamaForCausalLM""#),
            RopeType::NeoX
        );
    }

    /// A Qwen3Next config without a usable `linear_conv_kernel_dim` is
    /// refused at config time, not as a conv1d shape mismatch later.
    #[test]
    fn qwen3next_conv_kernel_is_required() {
        for bad in [
            serde_json::json!(null),
            serde_json::json!(0),
            serde_json::json!(1000),
        ] {
            let hf = HfConfig::from_json(&qwen3next_json(
                serde_json::json!({ "linear_conv_kernel_dim": bad }),
            ))
            .unwrap();
            assert!(
                hf.to_model_config().is_err(),
                "conv kernel {bad} must be refused"
            );
        }
    }

    /// `num_local_experts` is the transformers-5 spelling for the Qwen MoE
    /// family only; Mixtral's native key must not turn on the Qwen expert
    /// fields.
    #[test]
    fn num_local_experts_fallback_is_qwen_only() {
        let mixtral = HfConfig::from_json(
            r#"{"model_type": "mixtral", "hidden_size": 16, "intermediate_size": 24,
                "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2,
                "vocab_size": 32, "num_local_experts": 8, "num_experts_per_tok": 2,
                "max_position_embeddings": 64, "rms_norm_eps": 1e-5}"#,
        )
        .unwrap();
        assert_eq!(mixtral.to_model_config().unwrap().num_experts, 0);

        let qwen3_moe = HfConfig::from_json(
            r#"{"model_type": "qwen3_moe", "hidden_size": 16, "intermediate_size": 24,
                "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2,
                "head_dim": 8, "vocab_size": 32, "num_local_experts": 4,
                "num_experts_per_tok": 2, "moe_intermediate_size": 8,
                "max_position_embeddings": 64, "rms_norm_eps": 1e-6}"#,
        )
        .unwrap();
        assert_eq!(qwen3_moe.to_model_config().unwrap().num_experts, 4);
    }
}
