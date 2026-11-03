//! Model architectures and inference
//!
//! This module provides:
//! - Model configuration types
//! - Architecture definitions
//! - The `Model` trait for inference
//! - LLaMA and other model implementations
//! - Model loading from GGUF files
//! - Speculative decoding

mod architecture;
pub mod bert;
pub mod cache;
mod config;
pub mod csa2;
pub mod deepseek;
pub mod deepseek_moe;
pub mod deepseek_v4;
pub mod deepseek_v41;
pub mod deltanet;
pub mod dsa;
pub mod embeddings;
pub mod engram;
pub mod engram_consts;
mod error;
pub mod glm;
pub mod hf_config;
mod kv_quantized;
pub mod kv_turboquant;
pub mod layers;
mod llama;
mod loader;
pub mod lora;
pub mod mamba;
pub mod mamba2;
pub(crate) mod mhc;
pub mod mla;
pub mod mla_v4;
pub mod moe;
pub mod paged;
pub mod qwen4exp;
pub mod rope_yarn;
pub mod speculative;
pub mod streaming;
pub mod turboquant;

pub use architecture::Architecture;
pub(crate) use architecture::V41_DISTRIBUTED_UNSUPPORTED;
pub use bert::{BertLayer, BertModel};
pub use cache::{
    CachedPrefix, PrefixId, PrefixSharing, PromptCache, PromptCacheConfig, PromptCacheStats,
};
pub use config::{
    ActivationType, AttentionLayerConfig, AttentionLayerType, DeepSeekMoeConfig, DsaConfig,
    ExpertFamily, IndexerType, KdaConfig, MhcConfig, MlaConfig, ModelConfig, RopeConfig,
    RopeScalingType, RopeType, ScoringFunc, SwigluClampConfig, TokenMixer, TopkMethod,
    V4AttnConfig, V41AttnConfig,
};
pub use csa2::{
    Csa2Compressor, Csa2CompressorState, Csa2Indexer, Csa2IndexerConfig, Csa2WindowCache,
    SharedAttentionRuntime, csa2_attend, csa2_grouped_o, csa2_rope_in_place,
    select_candidate_blocks,
};
#[cfg(any(test, debug_assertions, feature = "diagnostics"))]
pub use deepseek::{DSA_SELECTION_REUSE_COUNT, MTP_INDEXER_INVOCATION_COUNT};
pub use deepseek_v41::{
    DeepSeekV41Cache, DeepSeekV41Layer, DeepSeekV41LayerCache, DeepSeekV41Model,
    build_deepseek_v41_model,
};
pub use deltanet::{
    DeltaNetConfig, DeltaNetLayer, DeltaNetState, RecurrentConfig, RecurrentLayerState,
    RecurrentState,
};
pub use embeddings::{
    EmbeddingConfig, EmbeddingError, EmbeddingExtractor, PoolingStrategy, TruncationStrategy,
    cosine_similarity, dot_product, euclidean_distance, find_nearest,
};
pub use error::{ModelError, ModelResult};
pub use glm::build_glm_model;
pub use hf_config::{HfConfig, RopeScalingConfig};
pub use kv_quantized::{KVCacheFormat, QuantizedKVCache};
pub use kv_turboquant::TurboQuantKVCache;
pub use layers::{AttentionLayer, FfnLayer, TransformerLayer};
pub use llama::LlamaModel;
#[cfg(any(test, debug_assertions, feature = "diagnostics"))]
pub use llama::{BATCHED_PREFILL_LAYER_COUNT, PREFETCH_INVOCATION_COUNT};
pub(crate) use loader::gguf_rope_type;
pub(crate) use loader::resolve_deepseek4_arch;
pub use loader::{
    HeadAndTail, LayerPlan, ModelLoader, ModelPlan, ModelSource, build_llama_model,
    load_head_and_tail, load_layers_in, load_llama_model,
};
#[cfg(feature = "distributed")]
pub(crate) use loader::{
    detect_v41, load_v41_sidecar, normalize_v41_arch_keys, resolve_v41_expert_ffn,
};
pub use lora::{LoraAdapter, LoraAdapters, LoraConfig};
pub use mamba::{MambaConfig, MambaLayer, MambaState};
pub use mamba2::{Mamba2Config, Mamba2Layer, Mamba2State};
pub use moe::{ExpertExecutor, MoeConfig, MoeExpert, MoeLayer, MoeRouter, MoeStats};
pub use paged::{
    BlockId, BlockTable, DEFAULT_BLOCK_SIZE, PageAllocator, PagedKVPool, PagedSequence,
};
pub use qwen4exp::{
    HcBlock, PleHashGeometry, PleHistory, PleLayer, PleTable, QsaScratch, Qwen4ExpAttention,
    Qwen4ExpAttn, Qwen4ExpCache, Qwen4ExpLayer, Qwen4ExpMixer, Qwen4ExpModel, Qwen4ExpState,
    attend, build_qwen4exp_model, hc_combine,
};
#[cfg(any(test, debug_assertions, feature = "diagnostics"))]
pub use speculative::FORWARD_BATCH_PASS_COUNT;
pub use speculative::{
    MtpStats, SpeculativeBackend, SpeculativeConfig, SpeculativeDecoder, SpeculativeMode,
    SpeculativeStats, mtp_generate,
};
pub use turboquant::TurboQuantConfig;

use std::sync::Arc;

use crate::backend::Backend;
use crate::tensor::Tensor;

/// KV cache for efficient autoregressive generation
#[derive(Debug)]
pub struct KVCache {
    /// Key cache for each layer: [num_kv_heads, max_seq_len, head_dim]
    pub k_cache: Vec<Tensor>,
    /// Value cache for each layer
    pub v_cache: Vec<Tensor>,
    /// Current sequence length in cache
    pub seq_len: usize,
    /// Maximum sequence length
    pub max_seq_len: usize,
    /// Number of KV heads
    pub num_kv_heads: usize,
    /// Head dimension
    pub head_dim: usize,
    /// Number of layers
    pub num_layers: usize,
    /// Maps layer index to physical KV cache slot (identity by default).
    pub kv_source_layer: Vec<usize>,
}

impl KVCache {
    /// Create a new KV cache whose V heads are as wide as its K heads.
    pub fn new(
        num_layers: usize,
        num_kv_heads: usize,
        max_seq_len: usize,
        head_dim: usize,
    ) -> Self {
        Self::with_value_dim(num_layers, num_kv_heads, max_seq_len, head_dim, head_dim)
    }

    /// Create a new KV cache with K heads `head_dim` wide and V heads
    /// `value_dim` wide (they differ for a layer whose value width is not its
    /// key width; the attention writes and reads V with `value_dim`).
    pub fn with_value_dim(
        num_layers: usize,
        num_kv_heads: usize,
        max_seq_len: usize,
        head_dim: usize,
        value_dim: usize,
    ) -> Self {
        use crate::tensor::DType;

        let k_cache: Vec<Tensor> = (0..num_layers)
            .map(|_| Tensor::zeros(vec![num_kv_heads, max_seq_len, head_dim], DType::F32))
            .collect();

        let v_cache: Vec<Tensor> = (0..num_layers)
            .map(|_| Tensor::zeros(vec![num_kv_heads, max_seq_len, value_dim], DType::F32))
            .collect();

        Self {
            k_cache,
            v_cache,
            seq_len: 0,
            max_seq_len,
            num_kv_heads,
            head_dim,
            num_layers,
            kv_source_layer: (0..num_layers).collect(),
        }
    }

    /// Create a KV cache with per-layer dimensions and optional KV sharing.
    ///
    /// V is allocated at each layer's `head_dim`: `AttentionLayerConfig`
    /// carries one width, and the loaders that build it (Gemma 4) set a
    /// layer's value width equal to its key width.
    pub fn new_heterogeneous(
        layer_configs: &[AttentionLayerConfig],
        max_seq_len: usize,
        kv_source_layer: Vec<usize>,
    ) -> Self {
        use crate::tensor::DType;

        let num_layers = layer_configs.len();

        // Only allocate cache for layers that own their slot (kv_source_layer[i] == i).
        // Shared layers will index into another layer's cache.
        let k_cache: Vec<Tensor> = (0..num_layers)
            .map(|i| {
                if kv_source_layer[i] == i {
                    let cfg = &layer_configs[i];
                    Tensor::zeros(
                        vec![cfg.num_kv_heads, max_seq_len, cfg.head_dim],
                        DType::F32,
                    )
                } else {
                    // Placeholder — this layer uses another layer's cache
                    Tensor::zeros(vec![0], DType::F32)
                }
            })
            .collect();

        let v_cache: Vec<Tensor> = (0..num_layers)
            .map(|i| {
                if kv_source_layer[i] == i {
                    let cfg = &layer_configs[i];
                    Tensor::zeros(
                        vec![cfg.num_kv_heads, max_seq_len, cfg.head_dim],
                        DType::F32,
                    )
                } else {
                    Tensor::zeros(vec![0], DType::F32)
                }
            })
            .collect();

        // Use first layer's config as the default for methods that need uniform params
        let first = &layer_configs[0];
        Self {
            k_cache,
            v_cache,
            seq_len: 0,
            max_seq_len,
            num_kv_heads: first.num_kv_heads,
            head_dim: first.head_dim,
            num_layers,
            kv_source_layer,
        }
    }

    /// Reset the cache for a new sequence.
    ///
    /// Only resets the position counter. Cache data is not zeroed because
    /// `attention_cached` only reads positions `0..seq_len`, so stale data
    /// beyond `seq_len` is never accessed.
    pub fn reset(&mut self) {
        self.seq_len = 0;
    }

    /// Get remaining capacity
    pub fn remaining_capacity(&self) -> usize {
        self.max_seq_len.saturating_sub(self.seq_len)
    }

    /// Check if cache is full
    pub fn is_full(&self) -> bool {
        self.seq_len >= self.max_seq_len
    }

    /// Truncate cache to a specific length (for context shifting)
    pub fn truncate(&mut self, new_len: usize) {
        if new_len < self.seq_len {
            self.seq_len = new_len;
        }
    }

    /// Shift cache left by `amount` positions (for sliding window).
    /// Keeps the last `(seq_len - amount)` positions.
    ///
    /// Uses `copy_within` for each head's contiguous run, which compiles to
    /// a single `memmove` — dramatically faster than the element-wise loop
    /// it replaces (especially for long sequences).
    pub fn shift_left(&mut self, amount: usize) {
        if amount == 0 || amount >= self.seq_len {
            self.seq_len = 0;
            return;
        }

        let new_len = self.seq_len - amount;

        for layer_idx in 0..self.num_layers {
            // Skip shared layers — their anchor is shifted in its own iteration
            if self.kv_source_layer[layer_idx] != layer_idx {
                continue;
            }

            let shape = self.k_cache[layer_idx].shape();
            if shape.len() < 3 {
                continue; // placeholder tensor
            }
            let num_heads = shape[0];
            let max_seq = shape[1];
            let dim = shape[2];
            let row_stride = max_seq * dim;
            let copy_elems = new_len * dim;

            if let Ok(k_data) = self.k_cache[layer_idx].as_f32_mut() {
                for head in 0..num_heads {
                    let base = head * row_stride;
                    let src_start = base + amount * dim;
                    k_data.copy_within(src_start..src_start + copy_elems, base);
                }
            }

            // V has its own width (`with_value_dim`), so shift it with its
            // own geometry rather than K's.
            let v_shape = self.v_cache[layer_idx].shape().to_vec();
            if v_shape.len() >= 3 {
                let (v_heads, v_max_seq, v_dim) = (v_shape[0], v_shape[1], v_shape[2]);
                let v_row_stride = v_max_seq * v_dim;
                let v_copy_elems = new_len * v_dim;
                if let Ok(v_data) = self.v_cache[layer_idx].as_f32_mut() {
                    for head in 0..v_heads {
                        let base = head * v_row_stride;
                        let src_start = base + amount * v_dim;
                        v_data.copy_within(src_start..src_start + v_copy_elems, base);
                    }
                }
            }
        }

        self.seq_len = new_len;
    }

    /// Get memory usage in bytes
    pub fn memory_usage(&self) -> usize {
        self.k_cache
            .iter()
            .chain(self.v_cache.iter())
            .map(|t| t.numel() * 4) // f32 = 4 bytes
            .sum()
    }
}

/// Which KV cache implementation to use.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize, Default)]
pub enum KVCacheType {
    /// Standard f32 KV cache (default).
    #[default]
    F32,
    /// TurboQuant MSE: Hadamard rotation + scalar quantization (biased, lower overhead).
    TurboQuantMSE { bits: u8 },
    /// TurboQuant prod: MSE + QJL correction (unbiased, higher accuracy).
    TurboQuantProd { bits: u8 },
}

impl KVCacheType {
    /// Convert to a `TurboQuantConfig` if this is a TurboQuant variant.
    pub fn to_tq_config(&self, dim: usize) -> Option<TurboQuantConfig> {
        match *self {
            Self::F32 => None,
            Self::TurboQuantMSE { bits } => Some(TurboQuantConfig {
                bits,
                use_qjl: false,
                dim,
            }),
            Self::TurboQuantProd { bits } => Some(TurboQuantConfig {
                bits,
                use_qjl: true,
                dim,
            }),
        }
    }

    /// Whether this is any TurboQuant variant.
    pub fn is_turboquant(&self) -> bool {
        !matches!(self, Self::F32)
    }

    /// Encode as a `(type_tag, bits)` pair for the distributed wire
    /// (`ConfigureRequest.kv_cache_type` / `kv_cache_bits`):
    /// 0 = F32 (bits ignored), 1 = TurboQuant MSE, 2 = TurboQuant prod.
    pub fn to_wire(&self) -> (u32, u32) {
        match *self {
            Self::F32 => (0, 0),
            Self::TurboQuantMSE { bits } => (1, bits as u32),
            Self::TurboQuantProd { bits } => (2, bits as u32),
        }
    }

    /// Decode a `(type_tag, bits)` pair from the distributed wire. An
    /// unrecognized tag, or a bit-width the TurboQuant quantizer does not
    /// support (only 2 or 3), is an error rather than a silent F32 — the
    /// caller must refuse loudly, per Req 1.3.5.
    pub fn from_wire(type_tag: u32, bits: u32) -> Result<Self, String> {
        match type_tag {
            0 => Ok(Self::F32),
            1 | 2 => {
                let bits = match bits {
                    2 | 3 => bits as u8,
                    other => {
                        return Err(format!(
                            "TurboQuant KV cache supports 2 or 3 bits, not {other}"
                        ));
                    }
                };
                Ok(if type_tag == 1 {
                    Self::TurboQuantMSE { bits }
                } else {
                    Self::TurboQuantProd { bits }
                })
            }
            other => Err(format!(
                "unknown kv_cache_type tag {other} (expected 0, 1, or 2)"
            )),
        }
    }

    /// Parse a KV cache type string, failing loudly on an unrecognized value.
    ///
    /// Unlike `crate::config::parse_kv_cache_type` (which defaults unknown
    /// values to F32 for lenient CLI parsing), this refuses so a distributed
    /// cluster config cannot silently run an unquantized cache when the
    /// operator asked for a quantized one.
    pub fn parse_strict(s: &str) -> Result<Self, String> {
        match s.trim().to_lowercase().as_str() {
            "" | "f32" => Ok(Self::F32),
            "turboquant2" | "tq2" => Ok(Self::TurboQuantMSE { bits: 2 }),
            "turboquant3" | "tq3" => Ok(Self::TurboQuantMSE { bits: 3 }),
            "turboquant2-qjl" | "tq2-qjl" => Ok(Self::TurboQuantProd { bits: 2 }),
            "turboquant3-qjl" | "tq3-qjl" => Ok(Self::TurboQuantProd { bits: 3 }),
            other => Err(format!(
                "unknown kv_cache_type {other:?}; expected \"f32\", \"tq2\", \"tq3\", \
                 \"tq2-qjl\", or \"tq3-qjl\""
            )),
        }
    }
}

/// Context for model inference
///
/// `#[non_exhaustive]`: new per-model caches arrive with new families
/// (MLA, then V4), and each addition would otherwise break every
/// downstream struct literal. Construct via `InferenceContext::new` (or
/// the `new_with_*` variants) and mutate the `pub` fields; matches and
/// field assignment inside this crate are unaffected.
#[non_exhaustive]
pub struct InferenceContext {
    /// KV cache for attention
    pub kv_cache: KVCache,
    /// Backend to use for computation
    pub backend: Arc<dyn Backend>,
    /// Current position in sequence
    pub position: usize,
    /// Recurrent state for delta-net layers (None if model has no SSM layers)
    pub recurrent_state: Option<RecurrentState>,
    /// Optional TurboQuant-compressed KV cache (replaces f32 cache for attention)
    pub tq_cache: Option<TurboQuantKVCache>,
    /// MLA KV cache for DeepSeek-family models (K/V head dims differ, so the
    /// standard `KVCache` cannot hold them). `None` for non-MLA models.
    pub mla_cache: Option<deepseek::MlaKvCache>,
    /// V4 attention state (window rings + compressed regions + compressor
    /// states, one per layer). `None` for non-V4 models.
    pub mla_v4_cache: Option<deepseek_v4::DeepSeekV4Cache>,
    /// V4.1 attention state (window rings + compressor states + per-source
    /// compressed buffers + shared runtime, one entry per layer).
    /// `None` for non-V4.1 models.
    pub v41_cache: Option<deepseek_v41::DeepSeekV41Cache>,
    /// Identity of this sequence for state held elsewhere: distributed
    /// shards keep one KV cache per id. Random and never 0, so two
    /// coordinator processes reaching one shard do not collide, and the id
    /// cannot be guessed by counting -- a shard has no other notion of who
    /// owns a sequence.
    pub sequence_id: u64,
    /// Qwen4Exp per-sequence QSA caches and PLE conv history. `None` for
    /// every other architecture, and lazily built on the first forward for
    /// Qwen4Exp.
    pub qwen4exp_state: Option<qwen4exp::Qwen4ExpState>,
}

fn next_sequence_id() -> u64 {
    loop {
        let id: u64 = rand::random();
        if id != 0 {
            return id;
        }
    }
}

/// [`build_kv_cache`] for tests outside this module that pin what the
/// forward's cache actually allocates.
#[cfg(test)]
pub(crate) fn build_kv_cache_for_test(config: &ModelConfig) -> KVCache {
    build_kv_cache(config)
}

fn build_kv_cache(config: &ModelConfig) -> KVCache {
    if let Some(ref layer_configs) = config.attention_layer_configs {
        let kv_mapping = config
            .kv_source_layer
            .clone()
            .unwrap_or_else(|| (0..config.num_layers).collect());
        KVCache::new_heterogeneous(layer_configs, config.max_seq_len, kv_mapping)
    } else {
        KVCache::with_value_dim(
            config.num_layers,
            config.num_kv_heads,
            config.max_seq_len,
            config.key_length,
            // A config that leaves the value width unset means V is as wide
            // as K (the attention layers fall back the same way).
            if config.value_length > 0 {
                config.value_length
            } else {
                config.key_length
            },
        )
    }
}

/// Build the generic KV cache, or an empty one when `allocate` is false.
///
/// `allocate == false` is the Qwen4Exp case: the model owns its attention
/// state (`qwen4exp_state`) and never reads `ctx.kv_cache`, so nothing is
/// allocated (the real geometry would otherwise reserve ~100 GB). When true,
/// the cache is sized from `config` exactly as [`build_kv_cache`] does.
fn build_kv_cache_with_layers(config: &ModelConfig, allocate: bool) -> KVCache {
    if allocate {
        build_kv_cache(config)
    } else {
        KVCache::new(0, config.num_kv_heads, 0, config.key_length)
    }
}

impl InferenceContext {
    /// Create a new inference context
    pub fn new(config: &ModelConfig, backend: Arc<dyn Backend>) -> Self {
        Self {
            kv_cache: build_kv_cache(config),
            backend,
            position: 0,
            recurrent_state: None,
            tq_cache: None,
            mla_cache: None,
            mla_v4_cache: None,
            v41_cache: None,
            sequence_id: next_sequence_id(),
            qwen4exp_state: None,
        }
    }

    /// Create inference context with a specific KV cache type.
    #[deprecated(
        note = "only distributed shards read a TurboQuant cache, and this context carries no \
                recurrent state for DeltaNet / Mamba layers; use `Model::create_context`"
    )]
    pub fn new_with_cache_type(
        config: &ModelConfig,
        backend: Arc<dyn Backend>,
        cache_type: KVCacheType,
    ) -> Self {
        let tq_cache = cache_type.to_tq_config(config.key_length).map(|tq_config| {
            TurboQuantKVCache::new(
                config.num_layers,
                config.num_kv_heads,
                config.max_seq_len,
                config.key_length,
                tq_config,
            )
        });

        Self {
            kv_cache: build_kv_cache(config),
            backend,
            position: 0,
            recurrent_state: None,
            tq_cache,
            mla_cache: None,
            mla_v4_cache: None,
            v41_cache: None,
            sequence_id: next_sequence_id(),
            qwen4exp_state: None,
        }
    }

    /// Create an inference context with **no** generic KV cache and no
    /// recurrent state, for a model that owns all of its attention state
    /// (Qwen4Exp's `Qwen4ExpState`) even when it has no recurrent layers. An
    /// all-attention Qwen4Exp schedule still never reads `ctx.kv_cache`, so
    /// the generic allocation would reserve the full
    /// `num_layers x num_kv_heads x max_seq_len x (k+v)` block as dead weight.
    /// A model that also has recurrent layers uses
    /// [`new_with_recurrent_no_kv`](Self::new_with_recurrent_no_kv) instead.
    pub fn new_no_kv(config: &ModelConfig, backend: Arc<dyn Backend>) -> Self {
        Self {
            kv_cache: build_kv_cache_with_layers(config, false),
            backend,
            position: 0,
            recurrent_state: None,
            tq_cache: None,
            mla_cache: None,
            mla_v4_cache: None,
            v41_cache: None,
            sequence_id: next_sequence_id(),
            qwen4exp_state: None,
        }
    }

    /// Create inference context with recurrent state for SSM layers.
    /// `is_recurrent[i]` marks which layers are recurrent (DeltaNet or Mamba).
    pub fn new_with_recurrent(
        config: &ModelConfig,
        backend: Arc<dyn Backend>,
        is_recurrent: &[bool],
        rc: &RecurrentConfig,
    ) -> Self {
        Self::new_with_recurrent_impl(config, backend, is_recurrent, rc, true)
    }

    /// Create an inference context for a model that owns its attention state
    /// and never reads `ctx.kv_cache` (Qwen4Exp's `Qwen4ExpState`): the
    /// generic KV cache is built with **zero** layers, so the full
    /// `num_layers x num_kv_heads x max_seq_len x (k+v)` allocation is
    /// skipped. `is_recurrent`/`rc` behave exactly as in
    /// [`new_with_recurrent`](Self::new_with_recurrent).
    pub fn new_with_recurrent_no_kv(
        config: &ModelConfig,
        backend: Arc<dyn Backend>,
        is_recurrent: &[bool],
        rc: &RecurrentConfig,
    ) -> Self {
        Self::new_with_recurrent_impl(config, backend, is_recurrent, rc, false)
    }

    fn new_with_recurrent_impl(
        config: &ModelConfig,
        backend: Arc<dyn Backend>,
        is_recurrent: &[bool],
        rc: &RecurrentConfig,
        allocate_kv: bool,
    ) -> Self {
        Self {
            kv_cache: build_kv_cache_with_layers(config, allocate_kv),
            backend,
            position: 0,
            recurrent_state: Some(RecurrentState::new(config.num_layers, is_recurrent, rc)),
            tq_cache: None,
            mla_cache: None,
            mla_v4_cache: None,
            v41_cache: None,
            sequence_id: next_sequence_id(),
            qwen4exp_state: None,
        }
    }

    /// Reset context for a new sequence
    pub fn reset(&mut self) {
        self.kv_cache.reset();
        self.position = 0;
        if let Some(ref mut rs) = self.recurrent_state {
            rs.reset();
        }
        if let Some(ref mut tq) = self.tq_cache {
            tq.reset();
        }
        if let Some(ref mut mla) = self.mla_cache {
            mla.reset();
        }
        if let Some(ref mut v4) = self.mla_v4_cache {
            v4.reset();
        }
        if let Some(ref mut v41) = self.v41_cache {
            v41.reset();
        }
        self.qwen4exp_state = None;
    }

    /// Whether TurboQuant KV cache is active.
    pub fn has_turboquant(&self) -> bool {
        self.tq_cache.is_some()
    }
}

/// Trait for language models
pub trait Model: Send + Sync {
    /// Run forward pass and return logits
    ///
    /// # Arguments
    /// * `tokens` - Input token IDs
    /// * `ctx` - Inference context with KV cache
    ///
    /// # Returns
    /// Logits tensor of shape [batch_size, vocab_size] or [batch_size, seq_len, vocab_size]
    fn forward(&self, tokens: &[u32], ctx: &mut InferenceContext) -> ModelResult<Tensor>;

    /// Extract the model's final hidden state — the post-final-norm,
    /// pre-LM-head vector for the LAST token. This is the true embedding of
    /// length `hidden_size` (contrast with [`Model::forward`], which returns
    /// vocab-sized logits from *after* the LM head).
    ///
    /// The default implementation returns
    /// [`ModelError::UnsupportedCapability`] so models that do not expose a
    /// final-norm site keep the current honest behavior. Models with a
    /// final-norm tail (LLaMA-family, DeepSeek) override this. Only the final
    /// layer's hidden state is exposed through this hook — per-layer capture
    /// is not available.
    fn hidden_states(&self, tokens: &[u32], ctx: &mut InferenceContext) -> ModelResult<Tensor> {
        let _ = (tokens, ctx);
        Err(ModelError::UnsupportedCapability(
            "hidden-state extraction not supported for this model".into(),
        ))
    }

    /// Run only the first `num_layers` transformer blocks, then the final norm
    /// and LM head, returning vocab-sized logits (an "early-exit" forward used
    /// as a fast, approximate draft for self-speculative decoding).
    ///
    /// The default implementation ignores `num_layers` and falls back to the
    /// full [`Model::forward`] pass, preserving correctness for models that
    /// cannot truncate their layer stack. `LlamaModel` overrides this to run a
    /// genuine early exit.
    fn forward_partial(
        &self,
        tokens: &[u32],
        ctx: &mut InferenceContext,
        num_layers: usize,
    ) -> ModelResult<Tensor> {
        let _ = num_layers;
        self.forward(tokens, ctx)
    }

    /// Get model configuration
    fn config(&self) -> &ModelConfig;

    /// Get model architecture
    fn architecture(&self) -> Architecture;

    /// Create an InferenceContext with the right state for this model.
    fn create_context(&self, backend: Arc<dyn Backend>) -> InferenceContext {
        InferenceContext::new(self.config(), backend)
    }

    /// Release whatever per-sequence state this model keeps OUTSIDE `ctx` for
    /// `ctx.sequence_id`.
    ///
    /// A local model keeps everything in the context, so the default is a
    /// no-op. `DistributedModel` overrides it: the shards hold one KV cache
    /// per sequence id, capped at `max_sequences`, and a context that simply
    /// goes away holds its slot until it is evicted -- so every caller that
    /// knows a sequence is finished (an HTTP request that answered, or whose
    /// client hung up) must say so. Callers should treat a failure as
    /// advisory: the sequence is already unusable, and the shard's LRU will
    /// reclaim the slot eventually.
    fn release_sequence(&self, ctx: &InferenceContext) -> ModelResult<()> {
        let _ = ctx;
        Ok(())
    }

    /// Get vocabulary size
    fn vocab_size(&self) -> usize {
        self.config().vocab_size
    }

    /// Downcast hook for DeepSeek-specific capabilities. Default None; only
    /// DeepSeekModel overrides.
    fn as_deepseek(&self) -> Option<&deepseek::DeepSeekModel> {
        None
    }

    /// Generate with MTP speculative decoding, or `None` when this
    /// model/backend pair cannot: no loaded MTP head, or (on the CPU path) no
    /// MLA cache in `ctx`.
    ///
    /// A "run it" hook rather than a `&mut dyn SpeculativeBackend`
    /// accessor because the two implementors reach their driver differently
    /// and neither can hand out a bare reference: the CPU path builds a
    /// `CpuMtpDriver` borrowing `ctx`'s cache plus per-run state that must not
    /// outlive one generation, and the GPU path's engine sits behind a
    /// `Mutex` whose guard cannot be outlived by a reference into it. Both
    /// still run the SAME acceptance policy —
    /// [`speculative::mtp_generate`] — so this hook chooses a backend, never
    /// a rule.
    ///
    /// `None` is the "fall back to plain decode" signal, not an error: `--mtp`
    /// on a model without a head must still generate.
    fn mtp_generate(
        &self,
        prompt: &[u32],
        ctx: &mut InferenceContext,
        max_tokens: usize,
        eos_token: u32,
        sampler: &mut crate::sampling::Sampler,
    ) -> Option<ModelResult<(Vec<u32>, speculative::MtpStats)>> {
        let _ = (prompt, ctx, max_tokens, eos_token, sampler);
        None
    }

    /// Generate with V41 DSpark speculative decoding, or `None` when this
    /// model/backend pair cannot: no attached DSpark draft weights, or (on
    /// the CPU path) no V41 cache in `ctx`.
    ///
    /// Same "run it" hook shape as [`Model::mtp_generate`] (a driver cannot
    /// be handed out by reference: the draft run owns per-run window state),
    /// but a separate rule: DSpark drafts a block of tokens with markov
    /// chaining, not one MTP token, so the draft-1/verify-2 policy in
    /// [`speculative::mtp_generate`] does not fit. The contract is the same —
    /// greedy token-identical to plain decode — and greedy-only for the same
    /// sampler-RNG-order reason documented on the engine's MTP path.
    ///
    /// `None` is the "fall back to plain decode" signal, not an error.
    fn dspark_generate(
        &self,
        prompt: &[u32],
        ctx: &mut InferenceContext,
        max_tokens: usize,
        eos_token: u32,
        sampler: &mut crate::sampling::Sampler,
    ) -> Option<ModelResult<(Vec<u32>, speculative::DsparkStats)>> {
        let _ = (prompt, ctx, max_tokens, eos_token, sampler);
        None
    }

    /// Get maximum sequence length
    fn max_seq_len(&self) -> usize {
        self.config().max_seq_len
    }

    /// VRAM expert-cache counters (spec §3) for streamed GPU MoE backends.
    /// Default `None`; `backend::GpuModelWrapper` overrides this by
    /// delegating to the wrapped `GpuInference::vram_cache_stats`, which in
    /// turn is only non-`None` for the CUDA DeepSeek fused path
    /// (`backend::cuda::deepseek_gpu::DeepSeekGpuInference`). Exposed so
    /// integration tests (and future diagnostics) can confirm a streamed
    /// run actually exercised the VRAM cache rather than silently falling
    /// back to a resident path.
    fn vram_cache_stats(&self) -> Option<streaming::VramCacheStats> {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `shift_left` must move V by V's own width: with V narrower than K it
    /// used K's row stride and ran past the V buffer; wider, it moved the
    /// wrong rows.
    #[test]
    fn shift_left_moves_v_with_its_own_width() {
        for vl in [2usize, 6] {
            let (heads, max_seq, kl) = (2usize, 4usize, 4usize);
            let mut cache = KVCache::with_value_dim(1, heads, max_seq, kl, vl);
            // V[h, p, d] = 100 h + 10 p + d.
            let v: Vec<f32> = (0..heads * max_seq * vl)
                .map(|i| {
                    let (h, rem) = (i / (max_seq * vl), i % (max_seq * vl));
                    (100 * h + 10 * (rem / vl) + rem % vl) as f32
                })
                .collect();
            cache.v_cache[0] = Tensor::from_f32(&v, vec![heads, max_seq, vl]).unwrap();
            cache.seq_len = 3;
            cache.shift_left(1);
            let got = cache.v_cache[0].as_f32().unwrap();
            for h in 0..heads {
                for p in 0..2 {
                    for d in 0..vl {
                        let want = (100 * h + 10 * (p + 1) + d) as f32;
                        assert_eq!(
                            got[h * max_seq * vl + p * vl + d],
                            want,
                            "vl {vl} h {h} p {p}"
                        );
                    }
                }
            }
        }
    }

    fn tiny_deltanet_recurrent_config() -> RecurrentConfig {
        RecurrentConfig::DeltaNet(DeltaNetConfig {
            d_inner: 2,
            d_state: 2,
            num_v_heads: 1,
            num_k_heads: 1,
            head_v_dim: 2,
            head_k_dim: 2,
            conv_kernel: 1,
            qkv_dim: 6,
            gate_activation: deltanet::DeltaNetGateActivation::Silu,
            norm_eps: DeltaNetConfig::DEFAULT_NORM_EPS,
        })
    }

    /// Every pre-existing architecture keeps the generic KV cache: the
    /// Qwen4Exp no-KV constructor must not have changed `new_with_recurrent`.
    #[test]
    fn test_new_with_recurrent_allocates_generic_kv_cache() {
        let config = ModelConfig {
            num_layers: 3,
            num_kv_heads: 2,
            max_seq_len: 8,
            key_length: 4,
            ..Default::default()
        };
        let ctx = InferenceContext::new_with_recurrent(
            &config,
            std::sync::Arc::from(crate::backend::default_backend()),
            &[true, false, true],
            &tiny_deltanet_recurrent_config(),
        );
        assert_eq!(ctx.kv_cache.num_layers, 3);
        assert_eq!(ctx.kv_cache.k_cache.len(), 3);
        assert!(ctx.recurrent_state.is_some());
    }

    /// Qwen4Exp owns its attention state (`qwen4exp_state`); the generic KV
    /// cache must stay empty so a 48-layer / 262144-context model does not
    /// reserve ~100 GB that `run` never reads.
    #[test]
    fn test_new_with_recurrent_no_kv_allocates_nothing() {
        let config = ModelConfig {
            num_layers: 48,
            num_kv_heads: 8,
            max_seq_len: 262_144,
            key_length: 128,
            ..Default::default()
        };
        let ctx = InferenceContext::new_with_recurrent_no_kv(
            &config,
            std::sync::Arc::from(crate::backend::default_backend()),
            &[true; 48],
            &tiny_deltanet_recurrent_config(),
        );
        assert_eq!(ctx.kv_cache.num_layers, 0);
        assert!(
            ctx.kv_cache.k_cache.is_empty() && ctx.kv_cache.v_cache.is_empty(),
            "no per-layer tensor may be allocated"
        );
        assert_eq!(ctx.kv_cache.max_seq_len, 0);
        assert!(ctx.recurrent_state.is_some());
    }

    /// The no-recurrent no-KV variant (an all-attention Qwen4Exp schedule)
    /// allocates no KV and leaves `recurrent_state` `None`.
    #[test]
    fn test_new_no_kv_allocates_nothing() {
        let config = ModelConfig {
            num_layers: 48,
            num_kv_heads: 8,
            max_seq_len: 262_144,
            key_length: 128,
            ..Default::default()
        };
        let ctx = InferenceContext::new_no_kv(
            &config,
            std::sync::Arc::from(crate::backend::default_backend()),
        );
        assert_eq!(ctx.kv_cache.num_layers, 0);
        assert!(
            ctx.kv_cache.k_cache.is_empty() && ctx.kv_cache.v_cache.is_empty(),
            "no per-layer tensor may be allocated"
        );
        assert_eq!(ctx.kv_cache.max_seq_len, 0);
        assert!(ctx.recurrent_state.is_none());
    }

    #[test]
    fn test_kv_cache_type_default() {
        assert_eq!(KVCacheType::default(), KVCacheType::F32);
    }

    #[test]
    fn test_kv_cache_type_is_turboquant() {
        assert!(!KVCacheType::F32.is_turboquant());
        assert!(KVCacheType::TurboQuantMSE { bits: 2 }.is_turboquant());
        assert!(KVCacheType::TurboQuantProd { bits: 3 }.is_turboquant());
    }

    #[test]
    fn test_kv_cache_type_wire_roundtrip() {
        for ct in [
            KVCacheType::F32,
            KVCacheType::TurboQuantMSE { bits: 2 },
            KVCacheType::TurboQuantMSE { bits: 3 },
            KVCacheType::TurboQuantProd { bits: 2 },
            KVCacheType::TurboQuantProd { bits: 3 },
        ] {
            let (tag, bits) = ct.to_wire();
            assert_eq!(KVCacheType::from_wire(tag, bits).unwrap(), ct);
        }
        // F32 encodes to (0, 0); bits are ignored on decode for F32.
        assert_eq!(KVCacheType::F32.to_wire(), (0, 0));
        assert_eq!(KVCacheType::from_wire(0, 7).unwrap(), KVCacheType::F32);
    }

    #[test]
    fn test_kv_cache_type_from_wire_rejects_bad_values() {
        // Unknown type tag.
        assert!(KVCacheType::from_wire(9, 2).is_err());
        // Unsupported bit widths for a quantized type (only 2 or 3).
        assert!(KVCacheType::from_wire(1, 1).is_err());
        assert!(KVCacheType::from_wire(1, 4).is_err());
        assert!(KVCacheType::from_wire(2, 8).is_err());
        // Supported widths pass.
        assert!(KVCacheType::from_wire(1, 2).is_ok());
        assert!(KVCacheType::from_wire(2, 3).is_ok());
    }

    #[test]
    fn test_kv_cache_type_parse_strict() {
        assert_eq!(KVCacheType::parse_strict("f32").unwrap(), KVCacheType::F32);
        assert_eq!(KVCacheType::parse_strict("").unwrap(), KVCacheType::F32);
        assert_eq!(
            KVCacheType::parse_strict("tq2").unwrap(),
            KVCacheType::TurboQuantMSE { bits: 2 }
        );
        assert_eq!(
            KVCacheType::parse_strict("TQ3").unwrap(),
            KVCacheType::TurboQuantMSE { bits: 3 }
        );
        assert_eq!(
            KVCacheType::parse_strict("tq2-qjl").unwrap(),
            KVCacheType::TurboQuantProd { bits: 2 }
        );
        // Unknown value is a loud error, not a silent F32.
        let err = KVCacheType::parse_strict("int4").unwrap_err();
        assert!(err.contains("int4"), "error must name the value: {err}");
    }

    #[test]
    fn test_kv_cache_type_to_tq_config() {
        assert!(KVCacheType::F32.to_tq_config(64).is_none());

        let cfg = KVCacheType::TurboQuantMSE { bits: 2 }
            .to_tq_config(128)
            .unwrap();
        assert_eq!(cfg.bits, 2);
        assert_eq!(cfg.dim, 128);
        assert!(!cfg.use_qjl);

        let cfg = KVCacheType::TurboQuantProd { bits: 3 }
            .to_tq_config(64)
            .unwrap();
        assert_eq!(cfg.bits, 3);
        assert_eq!(cfg.dim, 64);
        assert!(cfg.use_qjl);
    }

    #[test]
    fn test_kv_cache_type_serde_roundtrip() {
        let types = [
            KVCacheType::F32,
            KVCacheType::TurboQuantMSE { bits: 2 },
            KVCacheType::TurboQuantProd { bits: 3 },
        ];
        for ty in &types {
            let json = serde_json::to_string(ty).unwrap();
            let parsed: KVCacheType = serde_json::from_str(&json).unwrap();
            assert_eq!(*ty, parsed);
        }
    }

    #[test]
    fn test_kv_cache_heterogeneous() {
        use crate::model::config::{AttentionLayerConfig, AttentionLayerType};

        let configs = vec![
            AttentionLayerConfig {
                layer_type: AttentionLayerType::Sliding,
                head_dim: 256,
                num_kv_heads: 4,
                rope_freq_base: 10000.0,
                rope_dims: 256,
                sliding_window: 1024,
            },
            AttentionLayerConfig {
                layer_type: AttentionLayerType::Global,
                head_dim: 512,
                num_kv_heads: 2,
                rope_freq_base: 1_000_000.0,
                rope_dims: 128,
                sliding_window: 0,
            },
        ];
        let mapping = vec![0, 1];
        let cache = super::KVCache::new_heterogeneous(&configs, 128, mapping);

        assert_eq!(cache.k_cache[0].shape(), &[4, 128, 256]);
        assert_eq!(cache.v_cache[0].shape(), &[4, 128, 256]);
        assert_eq!(cache.k_cache[1].shape(), &[2, 128, 512]);
        assert_eq!(cache.v_cache[1].shape(), &[2, 128, 512]);
    }

    #[test]
    fn test_kv_cache_shared_layers() {
        use crate::model::config::{AttentionLayerConfig, AttentionLayerType};

        let cfg = AttentionLayerConfig {
            layer_type: AttentionLayerType::Sliding,
            head_dim: 128,
            num_kv_heads: 4,
            rope_freq_base: 10000.0,
            rope_dims: 128,
            sliding_window: 1024,
        };
        let configs = vec![cfg.clone(), cfg.clone(), cfg.clone()];
        let mapping = vec![0, 1, 0];
        let cache = super::KVCache::new_heterogeneous(&configs, 64, mapping);

        assert_eq!(cache.k_cache[0].shape(), &[4, 64, 128]);
        assert_eq!(cache.k_cache[1].shape(), &[4, 64, 128]);
        assert_eq!(cache.k_cache[2].shape(), &[0]);
        assert_eq!(cache.kv_source_layer[2], 0);
    }
}
