//! Model configuration types

use serde::{Deserialize, Serialize};

/// RoPE implementation type
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum RopeType {
    /// Normal/LLaMA style: consecutive pairs (`x[2i]`, `x[2i+1]`)
    #[default]
    Normal,
    /// NeoX/Qwen2 style: first half paired with second half (`x[i]`, `x[i+d/2]`)
    NeoX,
}

/// Configuration for Rotary Position Embeddings (RoPE)
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RopeConfig {
    /// Base frequency for RoPE (typically 10000.0)
    pub freq_base: f32,
    /// Frequency scale factor (interpreted as 1/factor for linear scaling).
    /// For YaRN this is also the factor (extension multiple over original_max).
    pub freq_scale: f32,
    /// Number of dimensions to apply RoPE to (usually head_dim)
    pub n_dims: usize,
    /// RoPE scaling type
    pub scaling_type: RopeScalingType,
    /// Original context length (for scaled RoPE)
    pub original_max_position_embeddings: usize,
    /// RoPE implementation type (Normal vs NeoX)
    pub rope_type: RopeType,
    /// MRoPE dimension sections (number of pairs per axis).
    /// E.g., [11, 11, 10] means 3 axes with 22, 22, 20 dims each. They only
    /// choose the position axis per pair; for text positions MRoPE equals
    /// plain RoPE (see `Attention::mrope_sections`).
    pub mrope_sections: Option<Vec<usize>>,
    /// YaRN: high-frequency boundary (in wavelength terms). DeepSeek default 32.
    pub yarn_beta_fast: f32,
    /// YaRN: low-frequency boundary. DeepSeek default 1.
    pub yarn_beta_slow: f32,
    /// YaRN: post-rotation magnitude scale (attention-temperature compensation).
    /// `attn_factor` in the original YaRN paper. 1.0 = no compensation.
    pub yarn_mscale: f32,
    /// YaRN: same as `mscale` but applied across all dimensions (some configs
    /// expose both with different values, e.g. V2-Lite has mscale=mscale_all_dim=0.707).
    pub yarn_mscale_all_dim: f32,
}

impl Default for RopeConfig {
    fn default() -> Self {
        Self {
            freq_base: 10000.0,
            freq_scale: 1.0,
            n_dims: 0, // Will be set from head_dim
            scaling_type: RopeScalingType::None,
            original_max_position_embeddings: 2048,
            rope_type: RopeType::Normal,
            mrope_sections: None,
            yarn_beta_fast: 32.0,
            yarn_beta_slow: 1.0,
            yarn_mscale: 1.0,
            yarn_mscale_all_dim: 1.0,
        }
    }
}

/// RoPE scaling types for extended context
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum RopeScalingType {
    /// No scaling
    #[default]
    None,
    /// Linear scaling (divide positions by factor)
    Linear,
    /// YaRN (Yet another RoPE extension)
    Yarn,
    /// Dynamic NTK-aware scaling
    DynamicNtk,
}

/// Attention layer type for architectures with heterogeneous attention
/// (e.g., Gemma 4's 5:1 sliding/global pattern).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum AttentionLayerType {
    /// Sliding-window attention with local context.
    Sliding,
    /// Full global attention over the entire sequence.
    Global,
}

/// Per-layer attention configuration for heterogeneous architectures.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AttentionLayerConfig {
    /// Whether this layer uses sliding or global attention.
    pub layer_type: AttentionLayerType,
    /// Per-head dimension for this layer's K/Q projections.
    pub head_dim: usize,
    /// Number of KV heads for this layer.
    pub num_kv_heads: usize,
    /// RoPE frequency base for this layer.
    pub rope_freq_base: f32,
    /// Number of head dimensions to apply RoPE to.
    pub rope_dims: usize,
    /// Sliding window size (0 = full attention).
    pub sliding_window: usize,
}

/// Full model configuration.
///
/// `#[non_exhaustive]`: new model families add fields (e.g. `v41_attn`),
/// and each addition would otherwise break every downstream exhaustive
/// literal. Construct with `..Default::default()` for the remaining fields.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct ModelConfig {
    /// Vocabulary size
    pub vocab_size: usize,
    /// Hidden dimension (embedding size)
    pub hidden_size: usize,
    /// Intermediate size (FFN dimension, typically 4 * hidden_size or computed)
    pub intermediate_size: usize,
    /// Number of transformer layers
    pub num_layers: usize,
    /// Number of attention heads
    pub num_heads: usize,
    /// Number of key-value heads (for GQA/MQA)
    pub num_kv_heads: usize,
    /// Dimension per head
    pub head_dim: usize,
    /// Maximum sequence length
    pub max_seq_len: usize,
    /// RMS normalization epsilon
    pub norm_eps: f32,
    /// RoPE configuration
    pub rope_config: RopeConfig,
    /// Whether to use parallel attention (compute QKV in parallel)
    pub use_parallel_residual: bool,
    /// Activation function type
    pub hidden_act: ActivationType,
    /// Whether there's a bias in attention projections
    pub attention_bias: bool,
    /// Whether there's a bias in MLP layers
    pub mlp_bias: bool,
    /// Tie word embeddings with output projection
    pub tie_word_embeddings: bool,
    /// Number of MoE experts (0 = dense model)
    pub num_experts: usize,
    /// Number of experts activated per token
    pub num_experts_per_token: usize,
    /// Expert FFN intermediate dimension (may differ from dense intermediate_size)
    pub expert_intermediate_size: usize,
    /// Whether to renormalize the router's selected top-k weights to sum to
    /// 1.0 (HF `norm_topk_prob`). Only meaningful for non-MLA MoE (the
    /// DeepSeek-style router has its own `DeepSeekMoeConfig::norm_topk_prob`
    /// handling). Default `true` matches GGUF's existing behavior.
    pub moe_renormalize_topk: bool,
    /// Layer indices forced to use the dense FFN path even though the model
    /// is MoE overall (HF `mlp_only_layers`).
    pub mlp_only_layers: Vec<usize>,
    /// Stride at which layers use MoE FFN instead of dense (HF
    /// `decoder_sparse_step`); layer `idx` is MoE when
    /// `(idx + 1) % decoder_sparse_step == 0`. `1` (default) means every
    /// layer is MoE, matching GGUF's unconditional behavior.
    pub decoder_sparse_step: usize,
    /// DeepSeek V3 multi-token-prediction heads appended after the main
    /// layers (0 = none). Weights live at layer index `num_layers`.
    pub num_nextn_predict_layers: usize,
    /// Per-head key dimension (defaults to head_dim if not specified)
    pub key_length: usize,
    /// Per-head value dimension (defaults to head_dim if not specified)
    pub value_length: usize,
    /// SSM/DeltaNet inner dimension (0 = no SSM layers)
    pub ssm_d_inner: usize,
    /// SSM state dimension (per-head key dim for delta-net)
    pub ssm_d_state: usize,
    /// SSM group count (number of key heads in delta-net)
    pub ssm_n_group: usize,
    /// SSM time step rank (number of value heads in delta-net)
    pub ssm_dt_rank: usize,
    /// SSM convolution kernel size
    pub ssm_conv_kernel: usize,
    /// Attention logit soft-capping value (Gemma2: 50.0, 0.0 = disabled)
    pub attn_logit_softcap: f32,
    /// Final logit soft-capping value (Gemma2: 30.0, 0.0 = disabled)
    pub final_logit_softcap: f32,
    /// Sliding window attention size (0 = disabled)
    pub sliding_window: usize,
    /// The GGUF's `<arch>.pooling_type`, read at load whatever integer type
    /// it is stored as: how an embedding model's per-token states become
    /// one vector (see `EmbeddingConfig::for_model`). `None` when the file
    /// states none (a generative model).
    #[serde(default)]
    pub pooling_type: Option<i64>,
    /// Whether this architecture uses combined QKV tensor
    pub has_combined_qkv: bool,
    /// Whether this architecture uses LayerNorm instead of RMSNorm
    pub uses_layer_norm: bool,
    /// Whether this architecture uses GELU activation
    pub uses_gelu: bool,
    /// Whether this architecture has a gate projection in FFN
    pub has_ffn_gate: bool,
    /// Per-layer attention configs for architectures with heterogeneous
    /// attention (e.g., Gemma 4). None means all layers use uniform config.
    pub attention_layer_configs: Option<Vec<AttentionLayerConfig>>,
    /// Maps layer index to physical KV cache slot. Identity by default.
    /// For KV shared layers, multiple indices map to the same slot.
    pub kv_source_layer: Option<Vec<usize>>,
    /// Multi-head Latent Attention parameters (DeepSeek V2/V3 / Kimi K2).
    /// Inactive (`is_active() == false`) for non-MLA architectures.
    pub mla: MlaConfig,
    /// DeepSeek-style MoE parameters (DeepSeek V2/V3 / Kimi K2). Only
    /// meaningful when `num_experts > 0` AND `n_shared_experts > 0` OR
    /// `scoring_func != Softmax` OR `first_k_dense_replace > 0`.
    pub deepseek_moe: DeepSeekMoeConfig,
    /// DeepSeek Sparse Attention "lightning indexer" parameters (GLM-5.2).
    /// `None` for architectures without a DSA indexer.
    pub dsa: Option<DsaConfig>,
    /// KDA linear-attention parameters (GLM-5.3-Flash). `None` for
    /// architectures whose every token-mixing layer is full attention.
    pub kda: Option<KdaConfig>,
    /// mHC multi-stream residual parameters (GLM-5.3-Flash). `None` means
    /// the ordinary single-stream residual sum.
    pub mhc: Option<MhcConfig>,
    /// Clamped-SwiGLU limits (DeepSeek V4). Both vectors empty (the default)
    /// means unclamped; a present per-layer entry clamps that layer's
    /// experts.
    #[serde(default)]
    pub swiglu_clamp: SwigluClampConfig,
    /// Hybrid compressed-attention parameters (DeepSeek V4). `None` for
    /// every other family.
    #[serde(default)]
    pub v4_attn: Option<V4AttnConfig>,
    /// CSA2 compressed-attention parameters (DeepSeek V4.1). `None` for
    /// every other family.
    #[serde(default)]
    pub v41_attn: Option<V41AttnConfig>,
    /// QSA (Qwen Sparse Attention) geometry, qwen4exp only.
    #[serde(default)]
    pub qsa: Option<QsaConfig>,
    /// qwen4exp per-layer schedule and hyper-connection geometry.
    #[serde(default)]
    pub qwen4exp: Option<Qwen4ExpConfig>,
}

/// Per-layer clamped-SwiGLU limits, DeepSeek V4 (`Expert` in the
/// reference `inference/model.py`):
///
/// ```text
/// up   = clamp(up,   min=-limit, max=+limit)
/// gate = clamp(gate, max=+limit)   // lower side unclamped
/// x    = silu(gate) * up
/// ```
///
/// `limit <= 0` disables the clamp (the reference default
/// `swiglu_limit=0`); empty vectors (checkpoints without the metadata
/// keys) behave the same as all-zero.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SwigluClampConfig {
    /// Per-layer limit for routed experts (`{arch}.swiglu_clamp_exp`).
    pub routed: Vec<f32>,
    /// Per-layer limit for shared experts (`{arch}.swiglu_clamp_shexp`).
    pub shared: Vec<f32>,
}

impl SwigluClampConfig {
    /// Limit for `layer_idx`. Missing entries (short/absent arrays) mean
    /// unclamped — but only because `parse_config` has already rejected
    /// present-but-malformed arrays; this fallback exists for checkpoints
    /// that carry no clamp keys at all, never to paper over a misshapen
    /// one. See the length/finiteness validation at the parse site.
    pub fn limit_for(&self, layer_idx: usize, family: ExpertFamily) -> f32 {
        let vec = match family {
            ExpertFamily::Routed => &self.routed,
            ExpertFamily::Shared => &self.shared,
        };
        vec.get(layer_idx).copied().unwrap_or(0.0)
    }
}

/// Hybrid compressed-attention parameters (DeepSeek V4): the per-layer
/// compress schedule plus the indexer geometry shared by all ratio-4
/// (CSA) layers. Mirrors the loader's strictness: ratios validated to
/// `{0, 4, 128}` at parse (nothing else is accepted), indexer keys required
/// iff any layer needs one.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct V4AttnConfig {
    /// Per-layer compression ratio (`{arch}.attention.compress_ratios`),
    /// length `== num_layers`. `0` = dense sliding-window, `4` = CSA
    /// (indexer), `128` = HCA (uniform).
    pub compress_ratios: Vec<u32>,
    /// Indexer heads (`{arch}.attention.indexer.head_count`, 64).
    pub index_n_heads: usize,
    /// Indexer head dim (`{arch}.attention.indexer.key_length`, 128).
    pub index_head_dim: usize,
    /// Indexer top-k (`{arch}.attention.indexer.top_k`, 512).
    pub index_top_k: usize,
    /// Compress-path rope base (`{arch}.attention.compress_rope_freq_base`,
    /// 160000.0). YaRN factor/origin/betas ride the shared rope keys.
    pub compress_rope_base: f32,
    /// Grouped-O output groups (`{arch}.attention.output_group_count`, 8).
    /// Needed by every layer (dense ones included), so it lives here
    /// rather than behind the compress-gated indexer fields.
    ///
    /// `#[serde(default)]`: a missing key deserializes to `0`, which the
    /// downstream builder rejects loudly — the same failure as a
    /// zero-valued key today, never a silently valid config.
    #[serde(default)]
    pub o_groups: usize,
    /// Per-group output LoRA rank (`{arch}.attention.output_lora_rank`,
    /// 1024).
    ///
    /// `#[serde(default)]`: see `o_groups` — missing deserializes to `0`
    /// and fails loudly downstream, same as today.
    #[serde(default)]
    pub o_lora_rank: usize,
}

/// CSA2 compressed-attention parameters (DeepSeek V4.1): the per-layer
/// compress schedule (`0` = dense, `1` = Reuse-group, `2` = compressing
/// layer) plus the cross-layer KV/index sharing ids, the candidate-pool
/// geometry, the indexer geometry, the compress-path rope base, the
/// grouped-O geometry, and the engram/DSpark layer lists. Mirrors the
/// loader's strictness: ratios validated to `{0, 1, 2}` at parse, every
/// other key required on a V41 arch (a missing schedule is
/// `MissingMetadata` — the per-layer mode is unknowable without it; a
/// present-but-wrong-typed value is `InvalidMetadata`).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct V41AttnConfig {
    /// Per-layer compression ratio (`{arch}.attention.compress_ratios`),
    /// length `== num_layers`.
    pub compress_ratios: Vec<u32>,
    /// KV-sharing source layers (`{arch}.attention.kv_source_layer_ids`).
    pub kv_source: Vec<u32>,
    /// Index-sharing source layers
    /// (`{arch}.attention.index_source_layer_ids`).
    pub index_source: Vec<u32>,
    /// Candidate-pool source layer
    /// (`{arch}.attention.candidate_source_layer_id`).
    pub candidate_source: u32,
    /// Candidate-pool top-k blocks
    /// (`{arch}.attention.candidate_topk_blocks`).
    pub candidate_topk_blocks: usize,
    /// Candidate-pool block size
    /// (`{arch}.attention.candidate_block_size`).
    pub candidate_block_size: usize,
    /// Indexer heads (`{arch}.attention.indexer.head_count`, 32).
    pub index_n_heads: usize,
    /// Indexer head dim (`{arch}.attention.indexer.key_length`, 128).
    pub index_head_dim: usize,
    /// Indexer top-k (`{arch}.attention.indexer.top_k`, 512).
    pub index_top_k: usize,
    /// Compress-path rope base
    /// (`{arch}.attention.compress_rope_freq_base`, 160000.0).
    pub compress_rope_base: f32,
    /// Grouped-O output groups (`{arch}.attention.output_group_count`, 8).
    ///
    /// `#[serde(default)]`: a missing key deserializes to `0`, which the
    /// downstream builder rejects loudly — the same failure as a
    /// zero-valued key today, never a silently valid config. Contrast the
    /// other V41 keys (schedule, sharing ids, candidate geometry, rope
    /// base): those have no serde default and fail at parse time as
    /// `MissingMetadata`/`InvalidMetadata` instead.
    #[serde(default)]
    pub o_groups: usize,
    /// Per-group output LoRA rank (`{arch}.attention.output_lora_rank`,
    /// 1024).
    ///
    /// `#[serde(default)]`: see `o_groups` — missing deserializes to `0`
    /// and fails loudly downstream, same as today.
    #[serde(default)]
    pub o_lora_rank: usize,
    /// Engram conditional-memory layers
    /// (`{arch}.attention.engram_layer_ids`).
    pub engram_layer_ids: Vec<u32>,
    /// DSpark draft-target layers
    /// (`{arch}.attention.dspark_target_layer_ids`).
    ///
    /// The field name drops the key's `_ids` suffix to match the
    /// loader-local `V41IndexerParams` member it is copied from verbatim;
    /// the GGUF metadata key keeps the suffix.
    pub dspark_target_layers: Vec<u32>,
}

/// QSA (Qwen Sparse Attention) geometry, shared by every attention layer of a
/// `qwen4exp` model. The keys live in the same `{arch}.attention.indexer.*`
/// namespace DeepSeek's DSA indexer uses, hence the `index_` field names
/// already used by [`V4AttnConfig`].
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct QsaConfig {
    /// Indexer query heads (`{arch}.attention.indexer.head_count`).
    pub index_n_heads: usize,
    /// Indexer head dim; one shared key head
    /// (`{arch}.attention.indexer.key_length`).
    pub index_head_dim: usize,
    /// Token budget (`{arch}.attention.indexer.top_k`, HF `indexer_budget`).
    /// The indexer selects `index_top_k / compress_ratio` whole blocks.
    pub index_top_k: usize,
}

/// `qwen4exp`'s per-layer schedule and residual geometry. The hyper-connection
/// fields are the *low-rank* formulation: a silu-gated `down`/`up` bottleneck
/// around a grouped RMS norm, collapsing the streams by their mean. That is
/// **not** DeepSeek-V4's Sinkhorn-normalized [`MhcConfig`], which projects the
/// mixer onto the doubly stochastic manifold.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Qwen4ExpConfig {
    /// Per-layer QSA block size (`{arch}.attention.compress_ratios`), length
    /// `num_layers`. `0` = that layer attends densely; `1..=64` = QSA with
    /// blocks of that many tokens. The key is optional, so an absent key
    /// leaves every layer dense.
    pub compress_ratios: Vec<u32>,
    /// `true` = Gated DeltaNet layer, `false` = QSA layer. Same length as
    /// `num_layers`. From `{arch}.attention.recurrent_layers`, else derived
    /// from `{arch}.full_attention_interval` (optional, default 4).
    pub recurrent_layers: Vec<bool>,
    /// `true` = the PLE n-gram table feeds this layer. Always a subset of
    /// `recurrent_layers`: PLE on an attention layer is rejected.
    pub ple_layers: Vec<bool>,
    /// Hyper-connection residual streams
    /// (`{arch}.hyper_connection.count`).
    pub hc_count: usize,
    /// Hyper-connection bottleneck rank
    /// (`{arch}.hyper_connection.low_rank`). Recorded and range-checked by
    /// the loader; the rank actually used comes from each block's `down`
    /// projection shape, which [`crate::model::qwen4exp::build_qwen4exp_model`]
    /// cross-checks against this value.
    pub hc_low_rank: usize,

    /// PLE n-gram length (`{arch}.ple.ngram_size`). Zero when the file has
    /// no PLE layer, in which case every other `ple_*` field is inert.
    pub ple_ngram_size: usize,
    /// Heads hashed per n-gram (`{arch}.ple.heads_per_ngram`). The hash
    /// emits `(ple_ngram_size - 1) * ple_heads_per_ngram` rows.
    pub ple_heads_per_ngram: usize,
    /// Depthwise causal conv kernel over the fused PLE signal
    /// (`{arch}.ple.conv_kernel`), dilated by `ple_ngram_size`.
    pub ple_conv_kernel: usize,
    /// Hash multiplier per context position
    /// (`{arch}.ple.layer_multipliers`, length `ple_ngram_size`).
    pub ple_layer_multipliers: Vec<u64>,
    /// Per-head row offset into the PLE table
    /// (`{arch}.ple.head_offsets`), narrowed from the file's uint64 once it
    /// is known to fit an int32 row index.
    pub ple_head_offsets: Vec<u32>,
    /// Per-head row count; the hash lands on
    /// `mixed % ple_head_vocab_sizes[h] + ple_head_offsets[h]`
    /// (`{arch}.ple.head_vocab_sizes`).
    pub ple_head_vocab_sizes: Vec<u32>,
    /// Token id that resets the n-gram window
    /// (`{arch}.ple.eos_token_id`).
    pub ple_eos_token_id: u32,
    /// PLE table row width (`{arch}.embedding_length_per_layer_input`); the
    /// product with the derived head count is `n_embd`, and
    /// [`crate::model::qwen4exp::build_qwen4exp_model`] cross-checks that
    /// against the PLE table's own row width and `hidden_size`.
    pub ple_head_dim: usize,
    /// Shared-expert FFN width (`{arch}.expert_shared_feed_forward_length`).
    pub shared_expert_ff: usize,
    /// Full-attention stride (`{arch}.full_attention_interval`), recorded
    /// for the emitter; the schedule itself is `recurrent_layers`.
    pub full_attention_interval: usize,
    /// Routed-expert scale (`{arch}.expert_weights_scale`). Qwen4Exp has no
    /// such scale — HF's `Qwen4ExpTextTopKRouter` only softmaxes, top-k's and
    /// renormalizes, and the released GGUF carries no key — so this is always
    /// `1.0` in practice. A parseable non-unit value is refused at build
    /// rather than silently ignored.
    pub expert_weights_scale: f32,
}

impl Default for Qwen4ExpConfig {
    fn default() -> Self {
        Self {
            compress_ratios: Vec::new(),
            recurrent_layers: Vec::new(),
            ple_layers: Vec::new(),
            hc_count: 0,
            hc_low_rank: 0,
            ple_ngram_size: 0,
            ple_heads_per_ngram: 0,
            ple_conv_kernel: 0,
            ple_layer_multipliers: Vec::new(),
            ple_head_offsets: Vec::new(),
            ple_head_vocab_sizes: Vec::new(),
            ple_eos_token_id: 0,
            ple_head_dim: 0,
            shared_expert_ff: 0,
            full_attention_interval: 4,
            // The default: an absent key means an unscaled MoE.
            expert_weights_scale: 1.0,
        }
    }
}

impl Default for ModelConfig {
    fn default() -> Self {
        Self {
            vocab_size: 32000,
            hidden_size: 4096,
            intermediate_size: 11008,
            num_layers: 32,
            num_heads: 32,
            num_kv_heads: 32,
            head_dim: 128,
            max_seq_len: 2048,
            norm_eps: 1e-5,
            rope_config: RopeConfig::default(),
            use_parallel_residual: false,
            hidden_act: ActivationType::SiLU,
            attention_bias: false,
            mlp_bias: false,
            tie_word_embeddings: false,
            num_experts: 0,
            num_experts_per_token: 0,
            expert_intermediate_size: 0,
            moe_renormalize_topk: true,
            mlp_only_layers: Vec::new(),
            decoder_sparse_step: 1,
            num_nextn_predict_layers: 0,
            key_length: 128,
            value_length: 128,
            ssm_d_inner: 0,
            ssm_d_state: 0,
            ssm_n_group: 0,
            ssm_dt_rank: 0,
            ssm_conv_kernel: 0,
            attn_logit_softcap: 0.0,
            final_logit_softcap: 0.0,
            sliding_window: 0,
            pooling_type: None,
            has_combined_qkv: false,
            uses_layer_norm: false,
            uses_gelu: false,
            has_ffn_gate: true,
            attention_layer_configs: None,
            kv_source_layer: None,
            mla: MlaConfig::default(),
            deepseek_moe: DeepSeekMoeConfig::default(),
            dsa: None,
            kda: None,
            mhc: None,
            v4_attn: None,
            v41_attn: None,
            qsa: None,
            qwen4exp: None,
            swiglu_clamp: SwigluClampConfig::default(),
        }
    }
}

impl ModelConfig {
    /// Whether this model has SSM/delta-net recurrent layers
    pub fn has_ssm(&self) -> bool {
        self.ssm_d_inner > 0
    }

    /// Check if this is an MoE model
    pub fn is_moe(&self) -> bool {
        self.num_experts > 0
    }

    /// Whether transformer layer `idx` uses the MoE FFN path (vs. dense).
    ///
    /// Combines HF `mlp_only_layers` (explicit dense override) and
    /// `decoder_sparse_step` (MoE stride: layer `idx` is MoE when
    /// `(idx + 1) % decoder_sparse_step == 0`, matching Qwen2/Qwen3-MoE
    /// config semantics). Defaults (`mlp_only_layers` empty,
    /// `decoder_sparse_step == 1`) make every layer MoE when `is_moe()`,
    /// preserving GGUF's unconditional per-layer MoE behavior.
    ///
    /// Not used by DeepSeek: that family gates per-layer MoE separately, via
    /// `first_k_dense_replace`/`moe_layer_freq` computed inline where its FFN
    /// is built (`deepseek.rs`'s `is_moe` local, near
    /// `moe_cfg.first_k_dense_replace`) rather than through this method.
    pub fn is_moe_layer(&self, idx: usize) -> bool {
        if !self.is_moe() {
            return false;
        }
        if self.mlp_only_layers.contains(&idx) {
            return false;
        }
        let step = self.decoder_sparse_step.max(1);
        (idx + 1).is_multiple_of(step)
    }

    /// Create config for LLaMA 7B
    pub fn llama_7b() -> Self {
        Self {
            vocab_size: 32000,
            hidden_size: 4096,
            intermediate_size: 11008,
            num_layers: 32,
            num_heads: 32,
            num_kv_heads: 32,
            head_dim: 128,
            max_seq_len: 2048,
            norm_eps: 1e-5,
            rope_config: RopeConfig {
                freq_base: 10000.0,
                freq_scale: 1.0,
                n_dims: 128,
                scaling_type: RopeScalingType::None,
                original_max_position_embeddings: 2048,
                rope_type: RopeType::Normal,
                mrope_sections: None,
                yarn_beta_fast: 32.0,
                yarn_beta_slow: 1.0,
                yarn_mscale: 1.0,
                yarn_mscale_all_dim: 1.0,
            },
            use_parallel_residual: false,
            hidden_act: ActivationType::SiLU,
            attention_bias: false,
            mlp_bias: false,
            tie_word_embeddings: false,
            num_experts: 0,
            num_experts_per_token: 0,
            expert_intermediate_size: 0,
            moe_renormalize_topk: true,
            mlp_only_layers: Vec::new(),
            decoder_sparse_step: 1,
            num_nextn_predict_layers: 0,
            key_length: 128,
            value_length: 128,
            ssm_d_inner: 0,
            ssm_d_state: 0,
            ssm_n_group: 0,
            ssm_dt_rank: 0,
            ssm_conv_kernel: 0,
            attn_logit_softcap: 0.0,
            final_logit_softcap: 0.0,
            sliding_window: 0,
            pooling_type: None,
            has_combined_qkv: false,
            uses_layer_norm: false,
            uses_gelu: false,
            has_ffn_gate: true,
            attention_layer_configs: None,
            kv_source_layer: None,
            mla: crate::model::MlaConfig::default(),
            deepseek_moe: crate::model::DeepSeekMoeConfig::default(),
            dsa: None,
            kda: None,
            mhc: None,
            v4_attn: None,
            v41_attn: None,
            qsa: None,
            qwen4exp: None,
            swiglu_clamp: crate::model::SwigluClampConfig::default(),
        }
    }

    /// Create config for LLaMA 2 7B
    pub fn llama2_7b() -> Self {
        let mut config = Self::llama_7b();
        config.max_seq_len = 4096;
        config.rope_config.original_max_position_embeddings = 4096;
        config.attn_logit_softcap = 0.0;
        config.final_logit_softcap = 0.0;
        config.sliding_window = 0;
        config.has_combined_qkv = false;
        config.uses_layer_norm = false;
        config.uses_gelu = false;
        config.has_ffn_gate = true;
        config
    }

    /// Create config for LLaMA 3 8B
    pub fn llama3_8b() -> Self {
        Self {
            vocab_size: 128256,
            hidden_size: 4096,
            intermediate_size: 14336,
            num_layers: 32,
            num_heads: 32,
            num_kv_heads: 8, // GQA
            head_dim: 128,
            max_seq_len: 8192,
            norm_eps: 1e-5,
            rope_config: RopeConfig {
                freq_base: 500000.0,
                freq_scale: 1.0,
                n_dims: 128,
                scaling_type: RopeScalingType::None,
                original_max_position_embeddings: 8192,
                rope_type: RopeType::Normal,
                mrope_sections: None,
                yarn_beta_fast: 32.0,
                yarn_beta_slow: 1.0,
                yarn_mscale: 1.0,
                yarn_mscale_all_dim: 1.0,
            },
            use_parallel_residual: false,
            hidden_act: ActivationType::SiLU,
            attention_bias: false,
            mlp_bias: false,
            tie_word_embeddings: false,
            num_experts: 0,
            num_experts_per_token: 0,
            expert_intermediate_size: 0,
            moe_renormalize_topk: true,
            mlp_only_layers: Vec::new(),
            decoder_sparse_step: 1,
            num_nextn_predict_layers: 0,
            key_length: 128,
            value_length: 128,
            ssm_d_inner: 0,
            ssm_d_state: 0,
            ssm_n_group: 0,
            ssm_dt_rank: 0,
            ssm_conv_kernel: 0,
            attn_logit_softcap: 0.0,
            final_logit_softcap: 0.0,
            sliding_window: 0,
            pooling_type: None,
            has_combined_qkv: false,
            uses_layer_norm: false,
            uses_gelu: false,
            has_ffn_gate: true,
            attention_layer_configs: None,
            kv_source_layer: None,
            mla: crate::model::MlaConfig::default(),
            deepseek_moe: crate::model::DeepSeekMoeConfig::default(),
            dsa: None,
            kda: None,
            mhc: None,
            v4_attn: None,
            v41_attn: None,
            qsa: None,
            qwen4exp: None,
            swiglu_clamp: crate::model::SwigluClampConfig::default(),
        }
    }

    /// Check if this model uses Grouped Query Attention
    pub fn uses_gqa(&self) -> bool {
        self.num_kv_heads < self.num_heads
    }

    /// Get the number of query heads per KV head
    pub fn num_queries_per_kv(&self) -> usize {
        self.num_heads / self.num_kv_heads
    }

    /// Build attention layer configs for a sliding/global pattern.
    ///
    /// `pattern_period` layers form one cycle, where the last layer is Global
    /// and the rest are Sliding. E.g., period=6 gives 5 sliding + 1 global.
    #[allow(clippy::too_many_arguments)]
    pub fn build_attention_layer_configs(
        num_layers: usize,
        pattern_period: usize,
        sliding_head_dim: usize,
        sliding_kv_heads: usize,
        sliding_rope_freq_base: f32,
        sliding_window: usize,
        global_head_dim: usize,
        global_kv_heads: usize,
        global_rope_freq_base: f32,
        global_rope_dims: usize,
    ) -> Vec<AttentionLayerConfig> {
        (0..num_layers)
            .map(|i| {
                if i % pattern_period == pattern_period - 1 {
                    AttentionLayerConfig {
                        layer_type: AttentionLayerType::Global,
                        head_dim: global_head_dim,
                        num_kv_heads: global_kv_heads,
                        rope_freq_base: global_rope_freq_base,
                        rope_dims: global_rope_dims,
                        sliding_window: 0,
                    }
                } else {
                    AttentionLayerConfig {
                        layer_type: AttentionLayerType::Sliding,
                        head_dim: sliding_head_dim,
                        num_kv_heads: sliding_kv_heads,
                        rope_freq_base: sliding_rope_freq_base,
                        rope_dims: sliding_head_dim,
                        sliding_window,
                    }
                }
            })
            .collect()
    }

    /// Build attention layer configs from a per-layer boolean SWA pattern.
    ///
    /// `is_swa[i]` is true if layer `i` uses sliding-window attention, false
    /// for global attention. This matches the `sliding_window_pattern` array
    /// stored in Gemma 4 GGUF files.
    #[allow(clippy::too_many_arguments)]
    pub fn build_attention_layer_configs_from_pattern(
        is_swa: &[bool],
        sliding_head_dim: usize,
        sliding_kv_heads: usize,
        sliding_rope_freq_base: f32,
        sliding_rope_dims: usize,
        sliding_window: usize,
        global_head_dim: usize,
        global_kv_heads: usize,
        global_rope_freq_base: f32,
        global_rope_dims: usize,
    ) -> Vec<AttentionLayerConfig> {
        is_swa
            .iter()
            .map(|&swa| {
                if swa {
                    AttentionLayerConfig {
                        layer_type: AttentionLayerType::Sliding,
                        head_dim: sliding_head_dim,
                        num_kv_heads: sliding_kv_heads,
                        rope_freq_base: sliding_rope_freq_base,
                        rope_dims: sliding_rope_dims,
                        sliding_window,
                    }
                } else {
                    AttentionLayerConfig {
                        layer_type: AttentionLayerType::Global,
                        head_dim: global_head_dim,
                        num_kv_heads: global_kv_heads,
                        rope_freq_base: global_rope_freq_base,
                        rope_dims: global_rope_dims,
                        sliding_window: 0,
                    }
                }
            })
            .collect()
    }

    /// Build KV source layer mapping for shared KV cache.
    ///
    /// The last `shared_layers` layers reuse cached K/V from earlier layers
    /// instead of projecting their own. The mapping is TYPE-SPECIFIC: shared
    /// SWA layers map to the last KV-owning SWA layer, shared global layers
    /// map to the last KV-owning global layer.
    ///
    /// Requires `layer_configs` to determine each layer's type.
    pub fn build_kv_source_mapping(
        num_layers: usize,
        shared_layers: usize,
        layer_configs: &[AttentionLayerConfig],
    ) -> Vec<usize> {
        if shared_layers == 0 || shared_layers >= num_layers {
            return (0..num_layers).collect();
        }
        let kv_boundary = num_layers - shared_layers;

        // Find the last KV-owning layer for each type
        let mut last_swa_kv = 0;
        let mut last_global_kv = 0;
        for (i, lc) in layer_configs.iter().enumerate().take(kv_boundary) {
            match lc.layer_type {
                AttentionLayerType::Sliding => last_swa_kv = i,
                AttentionLayerType::Global => last_global_kv = i,
            }
        }

        (0..num_layers)
            .map(|i| {
                if i < kv_boundary {
                    i // owns its own KV cache
                } else {
                    // Shared: map to last KV-owning layer of same type
                    match layer_configs[i].layer_type {
                        AttentionLayerType::Sliding => last_swa_kv,
                        AttentionLayerType::Global => last_global_kv,
                    }
                }
            })
            .collect()
    }

    /// Check `kv_source_layer`: one entry per layer, each pointing at a layer
    /// that owns its own slot (`mapping[src] == src`). Attention indexes the
    /// mapping and that slot's tensors for every layer, so a malformed
    /// mapping must be refused at load rather than surface as a zero-length
    /// slot mid-inference. `None` (no sharing) is always valid.
    pub fn validate_kv_source_layer(&self) -> Result<(), String> {
        let Some(mapping) = self.kv_source_layer.as_ref() else {
            return Ok(());
        };
        if mapping.len() != self.num_layers {
            return Err(format!(
                "kv_source_layer has {} entries for {} layers",
                mapping.len(),
                self.num_layers
            ));
        }
        if let Some(layers) = self.attention_layer_configs.as_ref()
            && layers.len() != mapping.len()
        {
            return Err(format!(
                "kv_source_layer has {} entries for {} attention layer configs",
                mapping.len(),
                layers.len()
            ));
        }
        for (i, &src) in mapping.iter().enumerate() {
            if src >= mapping.len() || mapping[src] != src {
                return Err(format!(
                    "kv_source_layer[{i}] = {src} does not name a layer that owns its KV slot"
                ));
            }
            // A layer reading another layer's slot must agree on its shape.
            if let Some(layers) = self.attention_layer_configs.as_ref() {
                let (reader, owner) = (&layers[i], &layers[src]);
                if (reader.num_kv_heads, reader.head_dim) != (owner.num_kv_heads, owner.head_dim) {
                    return Err(format!(
                        "kv_source_layer[{i}] = {src}: layer {i} has {} KV heads of {} dims \
                         but its source has {} of {}",
                        reader.num_kv_heads, reader.head_dim, owner.num_kv_heads, owner.head_dim
                    ));
                }
                // Cached keys are stored rotated, so the reader must share the
                // owner's attention type and RoPE.
                if reader.layer_type != owner.layer_type
                    || reader.rope_dims != owner.rope_dims
                    || reader.rope_freq_base != owner.rope_freq_base
                {
                    return Err(format!(
                        "kv_source_layer[{i}] = {src}: layer {i} ({:?}, rope base {}, {} dims) \
                         cannot read keys cached by layer {src} ({:?}, rope base {}, {} dims)",
                        reader.layer_type,
                        reader.rope_freq_base,
                        reader.rope_dims,
                        owner.layer_type,
                        owner.rope_freq_base,
                        owner.rope_dims
                    ));
                }
            }
        }
        Ok(())
    }

    /// Build the CLA (cross-layer attention) KV-source mapping: every
    /// `cla_share_factor`-th layer (starting at 0) owns its own KV cache
    /// slot; the layers in between reuse the most recent owning layer's
    /// slot instead of projecting new K/V. `cla_share_factor <= 1` means no
    /// sharing (identity mapping).
    pub fn build_cla_kv_source_mapping(num_layers: usize, cla_share_factor: usize) -> Vec<usize> {
        if cla_share_factor <= 1 {
            return (0..num_layers).collect();
        }
        (0..num_layers)
            .map(|i| i - (i % cla_share_factor))
            .collect()
    }
}

/// Hunyuan's "dynamic" RoPE scaling is NTK-alpha rescaling of the RoPE base,
/// NOT YaRN despite the shared config field names (`beta_fast`/`beta_slow`/
/// `mscale` are present in Hunyuan's config.json but unused by its
/// `HunYuanDynamicNTKAlphaRotaryEmbedding` — confirmed against the actual
/// modeling source). `alpha == 1.0` is a no-op.
pub(crate) fn hunyuan_ntk_alpha_freq_base(base: f32, alpha: f32, head_dim: usize) -> f32 {
    base * alpha.powf(head_dim as f32 / (head_dim as f32 - 2.0))
}

/// MoE expert-scoring function. Softmax = DeepSeek V2 / standard MoE,
/// Sigmoid = DeepSeek V3 / Kimi K2, SqrtSoftplus = DeepSeek V4
/// (`sqrt(softplus(x))`, i.e. `sqrt(ln(1 + e^x))`).
///
/// `#[non_exhaustive]`: new scorers arrive with new model families
/// (sigmoid, then sqrtsoftplus), and each addition would otherwise break
/// every downstream exhaustive match. Matches *inside* this crate stay
/// exhaustive; external consumers need a wildcard arm.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[non_exhaustive]
pub enum ScoringFunc {
    #[default]
    Softmax,
    Sigmoid,
    SqrtSoftplus,
}

/// Which expert family a per-layer MoE knob applies to. A bare `bool`
/// (`limit_for(layer, true)`) is trivially flippable and greps poorly;
/// every other MoE knob in this file is already an enum.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExpertFamily {
    Routed,
    Shared,
}

/// MoE top-k selection method.
/// - `Greedy`: plain top-k over scores (DeepSeek V2 / V2-Lite default).
/// - `GroupLimitedGreedy`: group-limited top-k (DeepSeek V2/V2.5 large variants).
/// - `NoauxTc`: auxiliary-loss-free balancing via per-expert routing bias
///   (DeepSeek V3 / Kimi K2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum TopkMethod {
    #[default]
    Greedy,
    GroupLimitedGreedy,
    NoauxTc,
}

/// Multi-head Latent Attention (MLA) parameters used by DeepSeek V2/V3 and
/// Kimi K2 family. All fields are 0/None when MLA is not in use.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct MlaConfig {
    /// Q-LoRA rank: hidden_size → q_lora_rank → num_heads * (qk_nope+qk_rope).
    /// `None` means the architecture uses a direct q_proj (no Q-LoRA);
    /// DeepSeek-V2-Lite is `None`, V3 / Kimi K2 are `Some(1536)`.
    pub q_lora_rank: Option<usize>,
    /// KV-LoRA rank — compressed latent dimension cached per token.
    pub kv_lora_rank: usize,
    /// Per-head dimension for the non-positional (NoPE) Q/K split.
    pub qk_nope_head_dim: usize,
    /// Per-head dimension for the rotary (RoPE) Q/K split.
    pub qk_rope_head_dim: usize,
    /// Per-head value dimension. May differ from qk_head_dim
    /// (DeepSeek: qk_nope+qk_rope=192 but v_head=128).
    pub v_head_dim: usize,
}

impl MlaConfig {
    /// Total per-head Q/K dimension (nope + rope).
    pub fn qk_head_dim(&self) -> usize {
        self.qk_nope_head_dim + self.qk_rope_head_dim
    }

    /// Whether MLA is active (any non-zero dim).
    pub fn is_active(&self) -> bool {
        self.kv_lora_rank > 0 && self.qk_nope_head_dim > 0
    }
}

/// DeepSeek-style MoE configuration (sparse routing + shared experts +
/// optional dense layers at the bottom).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct DeepSeekMoeConfig {
    /// Number of shared experts always evaluated for every token.
    pub n_shared_experts: usize,
    /// Number of leading dense layers before MoE kicks in. `1` means layer 0
    /// is a normal dense FFN; layers 1..N are MoE. `0` = all layers are MoE.
    pub first_k_dense_replace: usize,
    /// MoE layer frequency: 1 = every layer (after first_k_dense_replace) is MoE.
    /// >1 lets dense layers interleave with MoE layers.
    pub moe_layer_freq: usize,
    /// Routed-expert output scale (V2-Lite=1.0, Kimi K2=2.827).
    pub routed_scaling_factor: f32,
    /// Scoring function for routing.
    pub scoring_func: ScoringFunc,
    /// Top-k selection method.
    pub topk_method: TopkMethod,
    /// Renormalize the chosen top-k weights to sum to 1 (V3/K2 = true,
    /// V2-Lite = false).
    pub norm_topk_prob: bool,
    /// Number of routing groups (V3/K2: split experts into n_group groups,
    /// pick top-k groups, then top-k experts within those). 1 = no grouping.
    pub n_group: usize,
    /// Top-k groups under group-limited routing.
    pub topk_group: usize,
}

/// DSA "lightning indexer" layer variant (GLM-5.2), per the IndexCache/
/// IndexShare paper (arXiv 2603.12201 §3): `Full` retains its indexer,
/// computes a fresh index set over all preceding tokens, and performs sparse
/// core attention on the selected subset — "identical to standard DSA".
/// `Shared` has **no indexer at all**; it inherits the index set from the
/// nearest preceding `Full` layer (`f(l) = max{j < l : c_j = Full}`) and
/// applies sparse core attention with those inherited indices — it does not
/// attend densely and does not recompute. The first layer is always `Full`,
/// to seed the initial indices.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum IndexerType {
    Full,
    Shared,
}

/// Which token-mixing operator a layer runs, for architectures that
/// interleave them (GLM-5.3-Flash).
///
/// The schedule is read from the checkpoint's own `layer_types` array
/// rather than derived from a formula: GLM-5.3-Flash ships an explicit
/// per-layer list, and inferring the cadence instead has already been a
/// bug once on the GLM-5.2 DSA path.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TokenMixer {
    /// KDA gated-delta-rule linear attention.
    LinearAttention,
    /// Full MLA attention with the DeepSeek sparse-attention indexer.
    SparseFullAttention,
}

/// Kimi Delta Attention (KDA) parameters -- the linear-attention operator
/// GLM-5.3-Flash runs on most of its layers.
///
/// The recurrence is a gated delta rule with a PER-CHANNEL decay:
///
/// ```text
/// S_t = (I - beta_t k_t k_t^T) Diag(alpha_t) S_{t-1} + beta_t k_t v_t^T
/// o_t = S_t^T q_t
/// ```
///
/// where `beta_t` is one scalar per head (`b_proj`, sigmoid) and `alpha_t`
/// is a vector per channel produced by a low-rank projection whose rank
/// equals the head dimension (`f_a_proj` then `f_b_proj`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KdaConfig {
    /// Linear-attention heads. Independent of `ModelConfig::num_heads`,
    /// which describes the full-attention layers.
    pub num_heads: usize,
    /// Per-head key and value dimension (both, on this architecture).
    pub head_dim: usize,
    /// Width of the causal depthwise convolution applied to q, k and v
    /// before normalization.
    pub short_conv_kernel_size: usize,
    /// Floor on the per-channel LOG decay, i.e. `alpha >= exp(bound)`.
    /// Without it a saturated gate erases the recurrent state outright.
    pub gate_lower_bound: f32,
    /// Per-layer operator schedule, indexed by absolute layer number.
    pub layer_types: Vec<TokenMixer>,
}

impl KdaConfig {
    /// The operator layer `idx` runs. Layers past the end of the schedule
    /// are full attention: that is the conservative direction, since a
    /// full-attention layer computes the same function a linear one
    /// approximates, and it never silently drops the KV cache.
    ///
    /// The only caller today is the `linear_attn_config` cross-check in
    /// `HfConfig::build_kda_config`, which reads the schedule back through
    /// this accessor rather than indexing `layer_types` so that the
    /// out-of-range rule is stated once. Sizing helpers for the KDA state
    /// (`inner_dim`, the recurrent and convolution element counts) were
    /// dropped for now: nothing reads them until the forward path exists,
    /// and an unread accessor is an unverified one.
    pub fn mixer_for_layer(&self, idx: usize) -> TokenMixer {
        self.layer_types
            .get(idx)
            .copied()
            .unwrap_or(TokenMixer::SparseFullAttention)
    }
}

/// Manifold-Constrained Hyper-Connections (mHC) parameters.
///
/// The residual is `mult` parallel streams rather than one vector, mixed
/// each layer by a doubly stochastic matrix obtained by Sinkhorn-Knopp
/// normalization. Per mHC block the checkpoint stores one fused projection
/// `hc_*_fn` of shape `[n^2 + 2n, mult * hidden]`, a bias `hc_*_base` of
/// `[n^2 + 2n]`, and three scalars `hc_*_scale`; the `n^2 + 2n` rows split
/// into the `n x n` residual mixer, the `n` input weights and the `n`
/// output weights.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MhcConfig {
    /// Number of residual streams (`hc_mult`, `n` in the paper).
    pub mult: usize,
    /// Sinkhorn-Knopp iterations used to project the residual mixer onto
    /// the doubly stochastic manifold.
    pub sinkhorn_iters: usize,
    /// Numerical floor for the Sinkhorn row/column sums.
    pub eps: f32,
}

/// DeepSeek Sparse Attention (DSA) "lightning indexer" configuration
/// (GLM-5.2).
///
/// A real GLM-5.2 GGUF ships a complete `blk.N.indexer.*` tensor set for
/// every layer `N`, but carries none of the schedule metadata
/// (`indexer_types` / `index_topk_freq` / `index_skip_topk_offset`) that the
/// published `zai-org/GLM-5.2` `config.json` declares — the conversion drops
/// those keys. In the reference design a `Shared` layer has no indexer at
/// all (arXiv 2603.12201 §3); weights being present for every layer in the
/// GGUF is a conversion artifact of the format, not evidence that every
/// layer indexes in the reference model. The GGUF loader pins the published
/// schedule values explicitly rather than inferring "every layer indexes"
/// from the weight set — that exact inference was made once and shipped as
/// a bug (see the loader's `.attention.indexer.*` fallback comment). Both
/// formats therefore produce the same schedule for the same model; see
/// [`DsaConfig::layer_is_scheduled`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DsaConfig {
    /// Number of indexer attention heads.
    pub index_n_heads: usize,
    /// Per-head dimension for the indexer projection.
    pub index_head_dim: usize,
    /// Number of tokens selected by the indexer's top-k.
    pub index_topk: usize,
    /// Indexing frequency in layers (HF `index_topk_freq`). Read by the
    /// forward path via [`DsaConfig::layer_is_scheduled`] on both the CPU
    /// and CUDA backends.
    ///
    /// `#[serde(default)]`: older persisted `DsaConfig` blobs predate this
    /// field; a missing key defaults to `0`, which `layer_is_scheduled`
    /// clamps to `1` ("every layer past the offset indexes").
    #[serde(default)]
    pub index_topk_freq: usize,
    /// Phase offset, in layers, applied on top of `first_k_dense_replace`
    /// before the every-`index_topk_freq`-th cadence starts (HF
    /// `index_skip_topk_offset`). Read by the forward path via
    /// [`DsaConfig::layer_is_scheduled`] on both the CPU and CUDA backends.
    ///
    /// `#[serde(default)]`: older persisted `DsaConfig` blobs predate this
    /// field; a missing key defaults to `0` (no extra phase shift).
    #[serde(default)]
    pub index_skip_topk_offset: usize,
    /// Mirror of [`DeepSeekMoeConfig::first_k_dense_replace`] (HF
    /// `first_k_dense_replace`, GGUF `*.leading_dense_block_count`): the
    /// count of leading dense-FFN layers, each of which also carries a full
    /// indexer. It is duplicated here — rather than read off the MoE config
    /// at the call site — because it is a *term of the indexer schedule*
    /// (see [`DsaConfig::layer_is_scheduled`]), and both backends query that
    /// schedule through a `&DsaConfig` alone. Every construction site must
    /// set it from the same value it sets
    /// `DeepSeekMoeConfig::first_k_dense_replace` from.
    ///
    /// `#[serde(default)]`: older persisted `DsaConfig` blobs predate this
    /// field; a missing key defaults to `0`, which degenerates the schedule
    /// to the pre-CAI-41 offset/frequency-only form.
    #[serde(default)]
    pub first_k_dense_replace: usize,
    /// Advisory-only declaration of whether the indexer's RoPE uses an
    /// interleaved (GPT-NeoX style) layout. The forward path MUST NOT read
    /// this field: both the CPU and CUDA indexer RoPE implementations are
    /// unconditionally interleaved (see `apply_partial_rope` and the
    /// `dsa_rope` kernel).
    ///
    /// `#[serde(default)]`: older persisted `DsaConfig` blobs predate this
    /// field; a missing key defaults to `false`. Harmless either way since
    /// the forward path never reads it.
    #[serde(default)]
    pub rope_interleave: bool,
    /// Whether the MTP draft block skips its own indexer and attends
    /// densely over its own cache instead of running it, as declared by an
    /// HF `config.json`. `false` for GGUF-loaded models: a real GGUF ships
    /// `blk.N.indexer.*` for every layer including the MTP block, so that
    /// representation says the draft block can index itself.
    ///
    /// This is a skip, NOT a transplant of the main stack's selection: a
    /// DSA selection is a set of row indices into the specific KV cache the
    /// indexer scored, and the draft block's single-layer cache is a
    /// private store the main stack never writes (plus the draft block has
    /// its own attention projections, so even a written row's K/V would
    /// differ from the main stack's). That private cache is sparsely
    /// populated either way — dense or transplanted, its `seq_len` tracks
    /// the main cache's position while only the handful of positions a
    /// draft actually touched were ever written, so both paths gather
    /// mostly-zero rows for the untouched positions. Dense is preferred not
    /// because it avoids those zero rows (it doesn't) but because it is a
    /// strict superset: dense gathers every row 0..=position, the zero ones
    /// AND the real drafted ones, where a transplanted selection (indices
    /// computed against the *main* cache's population) would land on
    /// positions the draft cache never wrote at all and gather only zero
    /// rows. So `true` here means "the draft block goes dense, subject to
    /// `dsa_top_k`" (see
    /// `DeepSeekModel::generate_mtp` and `MtpHead::forward`); `false` means
    /// "the draft block indexes itself, subject to
    /// [`DsaConfig::layer_is_scheduled`] at its own schedule index (the
    /// MTP/`nextn` block's `blk.{num_layers}`), same as any other layer".
    ///
    /// This is the second field (with the `index_topk_freq` /
    /// `index_skip_topk_offset` schedule) where HF and GGUF legitimately
    /// declare different behavior for the same model. If that pattern is
    /// ever unwanted, both must change together.
    ///
    /// `#[serde(default)]`: older persisted `DsaConfig` blobs predate this
    /// field, so without a serde default they fail to deserialize at
    /// runtime instead of at compile time. A missing key defaults to
    /// `false`, matching every existing GGUF/absent-case construction site
    /// ("the draft block indexes itself" — see above).
    #[serde(default)]
    pub index_share_for_mtp_iteration: bool,
    /// Authoritative per-layer indexer variant (`Full` vs `Shared`), sourced
    /// from an HF `config.json`'s explicit `indexer_types` array when
    /// present. This is HF-side metadata that the GGUF conversion does not
    /// carry — `None` when absent (including always for GGUF-loaded models,
    /// which fall back to the closed-form schedule).
    ///
    /// When present this array DECIDES: it is the model's own unambiguous
    /// statement of which layers compute a selection, so
    /// [`DsaConfig::layer_is_scheduled`] consults it before the closed form.
    /// It is also the output of a per-checkpoint greedy search (arXiv
    /// 2603.12201 §3.1, Algorithm 1) over which layers keep `Full` indexers,
    /// not a value derivable from architecture constants alone — see the
    /// closed-form doc on [`DsaConfig::layer_is_scheduled`] for what that
    /// means for the fallback below. The two are expected to agree (they do
    /// for real GLM-5.2 — [`DsaConfig::schedule_disagreements`] is run at HF
    /// load time and warns if they ever do not).
    ///
    /// `#[serde(default)]`: older persisted `DsaConfig` blobs predate this
    /// field; a missing key defaults to `None`, matching the GGUF/absent
    /// case.
    #[serde(default)]
    pub layer_types: Option<Vec<IndexerType>>,
}

impl DsaConfig {
    /// Whether `layer_idx` COMPUTES a lightning-indexer selection
    /// (`IndexerType::Full`). Per arXiv 2603.12201 §3: a `Full` layer
    /// retains its indexer, computes a fresh index set over all preceding
    /// tokens, and performs sparse core attention on that selection —
    /// "identical to standard DSA". A layer for which this is `false`
    /// (`IndexerType::Shared`) has no indexer at all; it inherits the index
    /// set from the nearest preceding `Full` layer
    /// (`f(l) = max{j < l : c_j = Full}`) and applies sparse core attention
    /// with those inherited indices — it does not attend densely and does
    /// not recompute; see `forward_deepseek_layer`. The first layer is
    /// always `Full`, to seed the initial indices.
    ///
    /// The explicit [`Self::layer_types`] array decides when present: it is
    /// the model's own per-layer statement, so nothing is inferred where it
    /// exists. The closed form below is the fallback for indices the array
    /// does not cover — the whole stack on the GGUF path (no `indexer_types`
    /// key survives conversion), and the MTP/`nextn` block, which sits at
    /// index `num_layers`, one past the end of an array sized
    /// `num_hidden_layers`.
    ///
    /// Closed form, which reproduces real GLM-5.2's 78-entry
    /// `indexer_types` array exactly (`first_k_dense_replace: 3`,
    /// `index_skip_topk_offset: 3`, `index_topk_freq: 4` -> full at
    /// 0,1,2,6,10,...,74):
    ///
    /// ```text
    /// full(i) <=> i < first_k_dense_replace
    ///          || (i >= start && (i - start) % freq == 0),
    ///     where start = first_k_dense_replace + index_skip_topk_offset
    /// ```
    ///
    /// i.e. every leading dense-FFN layer carries a full indexer, then the
    /// cadence resumes every `freq`-th layer from `start`. Omitting the
    /// `first_k_dense_replace` term (as this method did before CAI-41)
    /// phase-shifts the cadence by exactly that many layers and agrees with
    /// the real array on ZERO layers.
    ///
    /// IMPORTANT — this closed form is a FIT to GLM-5.2's checkpoint, not a
    /// rule the architecture implies. Per arXiv 2603.12201 §3.1 (Algorithm
    /// 1), the `Full`/`Shared` pattern `c` is chosen by an LM-loss-guided
    /// greedy search over a calibration set, and §3.1.1 ("Why Uniform
    /// Interleaving Is Suboptimal") argues a uniform cadence "may remove a
    /// critical indexer while retaining a redundant one, leading to
    /// noticeable quality degradation". The freq/offset/`first_k_dense_replace`
    /// triple above only reproduces the search *result* published for
    /// GLM-5.2 — do not assume it is correct for another DSA checkpoint
    /// with its own searched pattern; that checkpoint's own `indexer_types`
    /// array (via [`Self::layer_types`]), where available, is what actually
    /// describes it.
    ///
    /// Both the CPU and the fused CUDA path route through here, so both pick
    /// the same `Full` layers.
    pub fn layer_is_scheduled(&self, layer_idx: usize) -> bool {
        if let Some(kind) = self
            .layer_types
            .as_ref()
            .and_then(|types| types.get(layer_idx))
        {
            return matches!(kind, IndexerType::Full);
        }
        self.closed_form_layer_is_scheduled(layer_idx)
    }

    /// The closed-form half of [`Self::layer_is_scheduled`], without the
    /// [`Self::layer_types`] override. Public so a load-time consistency
    /// check ([`Self::schedule_disagreements`]) can compare the two.
    pub fn closed_form_layer_is_scheduled(&self, layer_idx: usize) -> bool {
        if layer_idx < self.first_k_dense_replace {
            return true;
        }
        // `freq` is clamped to >= 1 at both load paths, but `DsaConfig` is
        // public and constructible by library users — a literal 0 would
        // divide by zero here.
        let freq = self.index_topk_freq.max(1);
        let start = self.first_k_dense_replace + self.index_skip_topk_offset;
        layer_idx >= start && (layer_idx - start).is_multiple_of(freq)
    }

    /// Layer indices where the explicit [`Self::layer_types`] array and the
    /// closed-form schedule disagree. Empty when the array is absent (there
    /// is nothing to compare) and, for real GLM-5.2, when it is present.
    ///
    /// A non-empty result is not an error — the array wins either way — but
    /// it means this config's freq/offset/`first_k_dense_replace` triple
    /// does not describe its own layer list, so a GGUF of the same model
    /// (which has only the closed form to go on) would run a different
    /// schedule. The HF load path logs it for exactly that reason.
    pub fn schedule_disagreements(&self) -> Vec<usize> {
        let Some(types) = self.layer_types.as_ref() else {
            return Vec::new();
        };
        types
            .iter()
            .enumerate()
            .filter(|(idx, kind)| {
                matches!(kind, IndexerType::Full) != self.closed_form_layer_is_scheduled(*idx)
            })
            .map(|(idx, _)| idx)
            .collect()
    }
}

/// Activation function types
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum ActivationType {
    /// Gaussian Error Linear Unit
    GELU,
    /// GELU approximation (tanh-based)
    GELUApprox,
    /// Sigmoid Linear Unit (Swish)
    #[default]
    SiLU,
    /// Rectified Linear Unit
    ReLU,
    /// Squared ReLU
    ReLUSquared,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_default_config() {
        let config = ModelConfig::default();
        assert_eq!(config.vocab_size, 32000);
        assert_eq!(config.hidden_size, 4096);
        assert_eq!(config.num_layers, 32);
    }

    #[test]
    fn qwen4exp_config_defaults_are_inert() {
        let cfg = ModelConfig::default();
        assert!(cfg.qsa.is_none(), "no QSA config unless the arch sets one");
        assert!(
            cfg.qwen4exp.is_none(),
            "no qwen4exp schedule unless the arch sets one"
        );
    }

    #[test]
    fn test_dsa_config_layer_types() {
        let dsa = DsaConfig {
            index_n_heads: 32,
            index_head_dim: 128,
            index_topk: 2048,
            index_topk_freq: 4,
            index_skip_topk_offset: 3,
            first_k_dense_replace: 3,
            rope_interleave: true,
            index_share_for_mtp_iteration: false,
            layer_types: Some(vec![
                IndexerType::Full,
                IndexerType::Shared,
                IndexerType::Shared,
                IndexerType::Shared,
            ]),
        };
        let layer_types = dsa.layer_types.as_ref().expect("layer_types set");
        assert_eq!(layer_types[0], IndexerType::Full);
        assert_eq!(
            layer_types
                .iter()
                .filter(|t| **t == IndexerType::Full)
                .count(),
            1
        );
    }

    /// Absent `o_groups`/`o_lora_rank` keys deserialize to `0` (never a
    /// silently valid config — the downstream builder rejects them); every
    /// other V41 key stays required at parse.
    #[test]
    fn v41_attn_missing_grouped_o_keys_deserialize_to_zero() {
        let cfg: V41AttnConfig = serde_json::from_value(serde_json::json!({
            "compress_ratios": [0],
            "kv_source": [0],
            "index_source": [0],
            "candidate_source": 0,
            "candidate_topk_blocks": 1,
            "candidate_block_size": 1,
            "index_n_heads": 32,
            "index_head_dim": 128,
            "index_top_k": 512,
            "compress_rope_base": 160000.0,
            "engram_layer_ids": [],
            "dspark_target_layers": []
        }))
        .expect("V41AttnConfig without grouped-O keys must parse");
        assert_eq!(cfg.o_groups, 0);
        assert_eq!(cfg.o_lora_rank, 0);
    }

    #[test]
    fn test_llama3_gqa() {
        let config = ModelConfig::llama3_8b();
        assert!(config.uses_gqa());
        assert_eq!(config.num_queries_per_kv(), 4);
    }

    #[test]
    fn test_llama_no_gqa() {
        let config = ModelConfig::llama_7b();
        assert!(!config.uses_gqa());
        assert_eq!(config.num_queries_per_kv(), 1);
    }

    #[test]
    fn test_attention_layer_configs_pattern() {
        let configs = ModelConfig::build_attention_layer_configs(
            12,
            6,
            256,
            4,
            10000.0,
            1024,
            512,
            2,
            1_000_000.0,
            128,
        );
        assert_eq!(configs.len(), 12);
        for (i, cfg) in configs.iter().enumerate() {
            if i % 6 == 5 {
                assert_eq!(cfg.layer_type, AttentionLayerType::Global);
                assert_eq!(cfg.head_dim, 512);
                assert_eq!(cfg.num_kv_heads, 2);
                assert_eq!(cfg.sliding_window, 0);
                assert_eq!(cfg.rope_dims, 128);
            } else {
                assert_eq!(cfg.layer_type, AttentionLayerType::Sliding);
                assert_eq!(cfg.head_dim, 256);
                assert_eq!(cfg.num_kv_heads, 4);
                assert_eq!(cfg.sliding_window, 1024);
                assert_eq!(cfg.rope_dims, 256);
            }
        }
    }

    #[test]
    fn test_attention_layer_configs_from_bool_pattern() {
        // Gemma 4 E2B actual pattern: true=SWA, false=global, 4:1 repeating over 35 layers
        let pattern: Vec<bool> = (0..35).map(|i| i % 5 != 4).collect();
        let configs = ModelConfig::build_attention_layer_configs_from_pattern(
            &pattern,
            256,
            1,
            10000.0,
            256,
            512,
            512,
            1,
            1_000_000.0,
            512,
        );
        assert_eq!(configs.len(), 35);
        assert_eq!(configs[0].layer_type, AttentionLayerType::Sliding);
        assert_eq!(configs[0].head_dim, 256);
        assert_eq!(configs[4].layer_type, AttentionLayerType::Global);
        assert_eq!(configs[4].head_dim, 512);
        assert_eq!(configs[4].sliding_window, 0);
        assert_eq!(configs[34].layer_type, AttentionLayerType::Global);
    }

    #[test]
    fn test_kv_source_mapping_no_sharing() {
        let configs = ModelConfig::build_attention_layer_configs(
            6,
            6,
            256,
            4,
            10000.0,
            1024,
            512,
            2,
            1_000_000.0,
            128,
        );
        let mapping = ModelConfig::build_kv_source_mapping(6, 0, &configs);
        assert_eq!(mapping, (0..6).collect::<Vec<_>>());
    }

    #[test]
    fn test_kv_source_mapping_type_specific() {
        // 12 layers, pattern period 5 (4 SWA + 1 global), 7 shared layers
        // KV-owning: layers 0-4, Shared: layers 5-11
        // Layer types: 0=SWA,1=SWA,2=SWA,3=SWA,4=Global, 5=SWA,...,9=Global, 10=SWA,11=SWA
        let configs = ModelConfig::build_attention_layer_configs(
            12,
            5,
            256,
            4,
            10000.0,
            1024,
            512,
            2,
            1_000_000.0,
            128,
        );
        let mapping = ModelConfig::build_kv_source_mapping(12, 7, &configs);
        assert_eq!(mapping.len(), 12);
        // Layers 0-4 own their cache
        for (i, &m) in mapping.iter().enumerate().take(5) {
            assert_eq!(m, i, "layer {i}");
        }
        // Last KV-owning SWA layer = 3, last KV-owning global layer = 4
        // Shared layers map by type:
        assert_eq!(mapping[5], 3); // SWA -> last SWA (3)
        assert_eq!(mapping[6], 3); // SWA -> 3
        assert_eq!(mapping[7], 3); // SWA -> 3
        assert_eq!(mapping[8], 3); // SWA -> 3
        assert_eq!(mapping[9], 4); // Global -> last global (4)
        assert_eq!(mapping[10], 3); // SWA -> 3
        assert_eq!(mapping[11], 3); // SWA -> 3
    }

    #[test]
    fn kv_source_layer_validation() {
        let mut cfg = ModelConfig {
            num_layers: 4,
            ..Default::default()
        };
        assert!(cfg.validate_kv_source_layer().is_ok());
        cfg.kv_source_layer = Some(ModelConfig::build_cla_kv_source_mapping(4, 2));
        assert!(cfg.validate_kv_source_layer().is_ok());
        cfg.kv_source_layer = Some(vec![0, 0, 1, 3]);
        assert!(
            cfg.validate_kv_source_layer()
                .unwrap_err()
                .contains("kv_source_layer[2]")
        );
        cfg.kv_source_layer = Some(vec![0, 0, 9, 3]);
        assert!(cfg.validate_kv_source_layer().is_err());
        cfg.kv_source_layer = Some(vec![0, 0]);
        assert!(
            cfg.validate_kv_source_layer()
                .unwrap_err()
                .contains("2 entries for 4")
        );
        // Heterogeneous: a shared slot must have the reader's geometry.
        let layer = |heads, dim| AttentionLayerConfig {
            layer_type: AttentionLayerType::Global,
            head_dim: dim,
            num_kv_heads: heads,
            rope_freq_base: 10_000.0,
            rope_dims: dim,
            sliding_window: 0,
        };
        cfg.attention_layer_configs =
            Some(vec![layer(2, 8), layer(2, 8), layer(1, 4), layer(2, 8)]);
        cfg.kv_source_layer = Some(vec![0, 0, 2, 0]);
        assert!(cfg.validate_kv_source_layer().is_ok());
        cfg.kv_source_layer = Some(vec![0, 0, 0, 0]);
        assert!(
            cfg.validate_kv_source_layer()
                .unwrap_err()
                .contains("kv_source_layer[2] = 0")
        );
        // Same geometry but a different RoPE base: the cached keys were
        // rotated for the owner, so the reader cannot share them.
        let mut other_rope = layer(2, 8);
        other_rope.rope_freq_base = 1_000_000.0;
        cfg.attention_layer_configs = Some(vec![layer(2, 8), other_rope, layer(1, 4), layer(2, 8)]);
        cfg.kv_source_layer = Some(vec![0, 0, 2, 0]);
        assert!(
            cfg.validate_kv_source_layer()
                .unwrap_err()
                .contains("rope base")
        );
        let mut sliding = layer(2, 8);
        sliding.layer_type = AttentionLayerType::Sliding;
        cfg.attention_layer_configs = Some(vec![layer(2, 8), layer(2, 8), layer(1, 4), sliding]);
        assert!(
            cfg.validate_kv_source_layer()
                .unwrap_err()
                .contains("Sliding")
        );
        cfg.attention_layer_configs = Some(vec![layer(2, 8); 3]);
        cfg.kv_source_layer = Some(vec![0, 1, 2, 3]);
        assert!(
            cfg.validate_kv_source_layer()
                .unwrap_err()
                .contains("3 attention layer configs")
        );
    }

    #[test]
    fn cla_kv_source_mapping_factor_two() {
        // 6 layers, share_factor=2: layer 0 owns, layer 1 shares layer 0;
        // layer 2 owns, layer 3 shares layer 2; layer 4 owns, layer 5 shares layer 4.
        let mapping = ModelConfig::build_cla_kv_source_mapping(6, 2);
        assert_eq!(mapping, vec![0, 0, 2, 2, 4, 4]);
    }

    #[test]
    fn cla_kv_source_mapping_factor_one_is_identity() {
        // share_factor=1 means every layer owns its own KV (no sharing).
        let mapping = ModelConfig::build_cla_kv_source_mapping(4, 1);
        assert_eq!(mapping, vec![0, 1, 2, 3]);
    }

    #[test]
    fn cla_kv_source_mapping_factor_equals_num_layers() {
        // Only layer 0 owns; all others share it.
        let mapping = ModelConfig::build_cla_kv_source_mapping(5, 5);
        assert_eq!(mapping, vec![0, 0, 0, 0, 0]);
    }

    #[test]
    fn hunyuan_ntk_alpha_rescale_matches_dynamic_ntk_formula() {
        // Hunyuan-7B: rope_theta=10000, alpha=1000, head_dim=128.
        // base = base * alpha^(dim / (dim - 2))
        let rescaled = hunyuan_ntk_alpha_freq_base(10000.0, 1000.0, 128);
        let expected = 10000.0_f32 * 1000.0_f32.powf(128.0 / 126.0);
        assert!(
            (rescaled - expected).abs() < 1.0,
            "got {rescaled}, expected {expected}"
        );
    }

    #[test]
    fn hunyuan_ntk_alpha_rescale_is_noop_at_alpha_one() {
        assert_eq!(hunyuan_ntk_alpha_freq_base(10000.0, 1.0, 128), 10000.0);
    }

    fn dsa_cfg(freq: usize, skip: usize) -> DsaConfig {
        dsa_cfg_dense_prefix(freq, skip, 0)
    }

    fn dsa_cfg_dense_prefix(freq: usize, skip: usize, first_k_dense: usize) -> DsaConfig {
        DsaConfig {
            index_n_heads: 4,
            index_head_dim: 16,
            index_topk: 8,
            index_topk_freq: freq,
            index_skip_topk_offset: skip,
            first_k_dense_replace: first_k_dense,
            rope_interleave: true,
            index_share_for_mtp_iteration: false,
            layer_types: None,
        }
    }

    /// Real `zai-org/GLM-5.2` schedule keys.
    const GLM52_LAYERS: usize = 78;
    const GLM52_FIRST_K_DENSE: usize = 3;
    const GLM52_SKIP_OFFSET: usize = 3;
    const GLM52_TOPK_FREQ: usize = 4;

    /// Ground truth: the `full` entries of real GLM-5.2's 78-entry
    /// `indexer_types` array, read off the published `config.json`. The
    /// closed form must reproduce this list exactly — it is what CAI-41
    /// fixed, and the pre-fix rule (`i >= offset && (i - offset) % freq`,
    /// which yields 3, 7, 11, ...) agreed with it on zero layers.
    const GLM52_FULL_LAYERS: &[usize] = &[
        0, 1, 2, 6, 10, 14, 18, 22, 26, 30, 34, 38, 42, 46, 50, 54, 58, 62, 66, 70, 74,
    ];

    fn glm52_dsa_cfg() -> DsaConfig {
        dsa_cfg_dense_prefix(GLM52_TOPK_FREQ, GLM52_SKIP_OFFSET, GLM52_FIRST_K_DENSE)
    }

    #[test]
    fn dsa_schedule_closed_form_reproduces_real_glm52_indexer_types() {
        let cfg = glm52_dsa_cfg();
        let selected: Vec<usize> = (0..GLM52_LAYERS)
            .filter(|&i| cfg.layer_is_scheduled(i))
            .collect();
        assert_eq!(selected, GLM52_FULL_LAYERS);
    }

    /// The explicit array wins over the closed form wherever they differ.
    #[test]
    fn dsa_schedule_layer_types_array_overrides_the_formula() {
        let mut cfg = glm52_dsa_cfg();
        // Invert the real schedule: every layer the formula calls Full is
        // Shared here, and vice versa. If the array were still advisory,
        // `layer_is_scheduled` would answer with the formula's list.
        let inverted: Vec<IndexerType> = (0..GLM52_LAYERS)
            .map(|i| {
                if cfg.closed_form_layer_is_scheduled(i) {
                    IndexerType::Shared
                } else {
                    IndexerType::Full
                }
            })
            .collect();
        cfg.layer_types = Some(inverted);

        let selected: Vec<usize> = (0..GLM52_LAYERS)
            .filter(|&i| cfg.layer_is_scheduled(i))
            .collect();
        let expected: Vec<usize> = (0..GLM52_LAYERS)
            .filter(|i| !GLM52_FULL_LAYERS.contains(i))
            .collect();
        assert_eq!(selected, expected);
        assert_eq!(
            cfg.schedule_disagreements().len(),
            GLM52_LAYERS,
            "an inverted array disagrees with the formula on every layer"
        );
    }

    /// The real model's array and its freq/offset/dense-prefix triple
    /// describe the same schedule, so a GGUF (formula only) and the HF
    /// checkpoint (array) select identical layers.
    #[test]
    fn dsa_schedule_real_glm52_array_and_formula_agree() {
        let mut cfg = glm52_dsa_cfg();
        cfg.layer_types = Some(
            (0..GLM52_LAYERS)
                .map(|i| {
                    if GLM52_FULL_LAYERS.contains(&i) {
                        IndexerType::Full
                    } else {
                        IndexerType::Shared
                    }
                })
                .collect(),
        );
        assert!(cfg.schedule_disagreements().is_empty());
    }

    /// Indices past the end of the array (the MTP/`nextn` block lives at
    /// `num_layers`) fall back to the closed form rather than reading as
    /// "not Full" off a missing entry.
    #[test]
    fn dsa_schedule_index_past_the_array_falls_back_to_the_formula() {
        let mut cfg = glm52_dsa_cfg();
        cfg.layer_types = Some(vec![IndexerType::Shared; GLM52_LAYERS]);
        assert!(!cfg.layer_is_scheduled(GLM52_LAYERS - 1));
        // GLM-5.2's formula (fkdr: 3, offset: 3, freq: 4) schedules layer 78:
        // 78 >= 3 + 3 and (78 - 6) % 4 == 0. Asserted as a literal, not by
        // comparing against `closed_form_layer_is_scheduled` directly — that
        // would just be testing the dispatch against the branch it dispatches
        // to, which can co-vary with a bug in the same direction.
        assert!(cfg.layer_is_scheduled(GLM52_LAYERS));
    }

    /// Every leading dense-FFN layer carries a full indexer, whatever the
    /// offset says — that term is what the pre-CAI-41 rule dropped.
    #[test]
    fn dsa_schedule_selects_every_leading_dense_layer() {
        let cfg = dsa_cfg_dense_prefix(4, 1000, 3);
        assert!((0..3).all(|i| cfg.layer_is_scheduled(i)));
        assert!((3..64).all(|i| !cfg.layer_is_scheduled(i)));
    }

    /// `freq: 1, offset: 0, first_k_dense_replace: 0` must select every
    /// layer — the degenerate "no schedule at all" configuration, which is
    /// what a model with none of the schedule keys collapses to.
    #[test]
    fn dsa_schedule_freq_one_offset_zero_selects_every_layer() {
        let cfg = dsa_cfg(1, 0);
        assert!((0..16).all(|i| cfg.layer_is_scheduled(i)));
    }

    /// Test schedule with `freq: 4, offset: 1`: layers 1, 5, 9, ... index;
    /// layer 0 is skipped by the offset and 2/3/4 by the frequency.
    /// (This offset differs from the real GLM-5.2 model, which uses offset 3.)
    #[test]
    fn dsa_schedule_honors_frequency_and_offset() {
        let cfg = dsa_cfg(4, 1);
        let selected: Vec<usize> = (0..14).filter(|&i| cfg.layer_is_scheduled(i)).collect();
        assert_eq!(selected, vec![1, 5, 9, 13]);
    }

    /// The offset is a floor, not a modulus phase — layers below it are never
    /// selected regardless of how the frequency divides them.
    #[test]
    fn dsa_schedule_skips_every_layer_below_the_offset() {
        let cfg = dsa_cfg(2, 5);
        assert!((0..5).all(|i| !cfg.layer_is_scheduled(i)));
        assert!(cfg.layer_is_scheduled(5));
    }

    /// A frequency past the layer count still selects the FIRST eligible
    /// layer — `(idx - offset) % freq == 0` holds there for every `freq`.
    /// Emptying the schedule entirely takes an offset past the layer count,
    /// not a large frequency.
    #[test]
    fn dsa_schedule_large_frequency_selects_only_the_first_eligible_layer() {
        let cfg = dsa_cfg(1000, 0);
        assert!((1..64).all(|i| !cfg.layer_is_scheduled(i)));
        // Layer 0 is still selected: it is the first scheduled layer.
        assert!(cfg.layer_is_scheduled(0));
    }

    /// `DsaConfig` is public, so a library user can construct `freq: 0`.
    /// That must clamp rather than divide by zero.
    #[test]
    fn dsa_schedule_frequency_zero_clamps_instead_of_dividing_by_zero() {
        let cfg = dsa_cfg(0, 0);
        assert!((0..8).all(|i| cfg.layer_is_scheduled(i)));
    }
}
