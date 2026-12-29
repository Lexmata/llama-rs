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
#[cfg(test)]
pub(crate) mod kv_dims_fixture;
mod kv_quantized;
pub mod kv_turboquant;
pub mod layers;
mod llama;
mod loader;
pub mod lora;
pub mod lora_merge;
pub mod mamba;
pub mod mamba2;
pub(crate) mod mhc;
pub mod mla;
pub mod mla_v4;
pub mod moe;
pub mod paged;
pub mod qwen4exp;
mod qwen4exp_upstream;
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
#[cfg(test)]
pub(crate) use config::{QsaConfig, Qwen4ExpConfig};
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
#[cfg(any(test, debug_assertions, feature = "diagnostics"))]
pub use llama::{BATCHED_PREFILL_LAYER_COUNT, PREFETCH_INVOCATION_COUNT};
pub use llama::{LlamaModel, recurrent_config_for};
pub(crate) use loader::gguf_rope_type;
pub(crate) use loader::resolve_deepseek4_arch;
pub use loader::{
    HeadAndTail, LayerPlan, ModelLoader, ModelPlan, ModelSource, build_llama_model,
    build_llama_model_hidden_only, deltanet_config_from_source, load_head_and_tail, load_layers_in,
    load_llama_model,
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
    /// Create a new KV cache whose key and value heads are both `head_dim`
    /// wide.
    pub fn new(
        num_layers: usize,
        num_kv_heads: usize,
        max_seq_len: usize,
        head_dim: usize,
    ) -> Self {
        Self::with_value_dim(num_layers, num_kv_heads, max_seq_len, head_dim, head_dim)
    }

    /// Create a KV cache with key heads `head_dim` wide and value heads
    /// `value_dim` wide (`attention.key_length` / `attention.value_length`).
    /// Each layer's K cache is `[num_kv_heads, max_seq_len, head_dim]` and its
    /// V cache `[num_kv_heads, max_seq_len, value_dim]`.
    pub fn with_value_dim(
        num_layers: usize,
        num_kv_heads: usize,
        max_seq_len: usize,
        head_dim: usize,
        value_dim: usize,
    ) -> Self {
        Self::allocate(
            num_layers,
            max_seq_len,
            (0..num_layers).collect(),
            (num_kv_heads, head_dim),
            |_| Some((num_kv_heads, head_dim, value_dim)),
        )
    }

    /// Create a KV cache with per-layer dimensions and optional KV sharing.
    /// Only layers that own their slot (`kv_source_layer[i] == i`) allocate;
    /// shared layers get a zero-length placeholder and index the owner's.
    pub fn new_heterogeneous(
        layer_configs: &[AttentionLayerConfig],
        max_seq_len: usize,
        kv_source_layer: Vec<usize>,
    ) -> Self {
        // Attention indexes `kv_source_layer[i]` and that slot's tensors for
        // every layer, so a malformed mapping must fail here, at load, rather
        // than as a zero-length slot mid-inference.
        assert!(
            !layer_configs.is_empty(),
            "heterogeneous KV cache needs at least one layer config"
        );
        assert_eq!(
            kv_source_layer.len(),
            layer_configs.len(),
            "kv_source_layer must map every layer"
        );
        assert!(
            kv_source_layer
                .iter()
                .all(|&src| src < layer_configs.len() && kv_source_layer[src] == src),
            "kv_source_layer must point at layers that own their slot: {kv_source_layer:?}"
        );
        let plan = plan_kv_slots(layer_configs.len(), &kv_source_layer, &[], |i| {
            layer_configs.get(i).map(heterogeneous_kv_dims)
        });
        let first = &layer_configs[0];
        let defaults = first_allocated(&plan).unwrap_or((first.num_kv_heads, first.head_dim));
        Self::allocate(
            layer_configs.len(),
            max_seq_len,
            kv_source_layer,
            defaults,
            |i| plan[i],
        )
    }

    /// The single KV allocator: slot `i` gets `[heads, max_seq_len, k]` and
    /// `[heads, max_seq_len, v]` f32 buffers when `dims(i)` is
    /// `Some((heads, k, v))`, and a zero-length placeholder otherwise.
    /// `defaults` is the `(num_kv_heads, head_dim)` reported for callers that
    /// need uniform parameters.
    fn allocate(
        num_layers: usize,
        max_seq_len: usize,
        kv_source_layer: Vec<usize>,
        defaults: (usize, usize),
        dims: impl Fn(usize) -> Option<(usize, usize, usize)>,
    ) -> Self {
        use crate::tensor::DType;

        let (k_cache, v_cache): (Vec<Tensor>, Vec<Tensor>) = (0..num_layers)
            .map(|i| match dims(i) {
                Some((heads, k, v)) => (
                    Tensor::zeros(vec![heads, max_seq_len, k], DType::F32),
                    Tensor::zeros(vec![heads, max_seq_len, v], DType::F32),
                ),
                None => (
                    Tensor::zeros(vec![0], DType::F32),
                    Tensor::zeros(vec![0], DType::F32),
                ),
            })
            .unzip();
        Self {
            k_cache,
            v_cache,
            seq_len: 0,
            max_seq_len,
            num_kv_heads: defaults.0,
            head_dim: defaults.1,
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

            // K and V may have different head widths, so each cache is
            // shifted with its own geometry.
            for cache in [&mut self.k_cache[layer_idx], &mut self.v_cache[layer_idx]] {
                let shape = cache.shape();
                if shape.len() < 3 {
                    continue; // placeholder tensor
                }
                let (num_heads, max_seq, dim) = (shape[0], shape[1], shape[2]);
                let row_stride = max_seq * dim;
                let copy_elems = new_len * dim;
                if let Ok(data) = cache.as_f32_mut() {
                    for head in 0..num_heads {
                        let base = head * row_stride;
                        let src_start = base + amount * dim;
                        data.copy_within(src_start..src_start + copy_elems, base);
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

pub(crate) fn next_sequence_id() -> u64 {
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
    build_kv_cache_skipping(config, &[])
}

/// KV source slot of each layer: `config.kv_source_layer` when the model
/// shares KV between layers, else the identity.
fn kv_slot_mapping(config: &ModelConfig) -> Vec<usize> {
    match (&config.attention_layer_configs, &config.kv_source_layer) {
        (Some(_), Some(mapping)) => mapping.clone(),
        _ => (0..config.num_layers).collect(),
    }
}

/// Per-slot KV geometry: `Some((num_kv_heads, key_dim, value_dim))` for a
/// slot that allocates, `None` for one that does not. A slot allocates when
/// its layer owns it (`kv_source_layer[i] == i`) and at least one layer
/// reading it is not marked in `skip` (recurrent layers never read their KV
/// slot), so a recurrent owner whose slot an attention layer shares still
/// allocates it.
///
/// Heterogeneous layers size V with the layer's `head_dim`, as the attention
/// loader does (`load_full_attention` takes `vl = head_dim` from
/// `attention_layer_configs`).
///
/// The one place KV geometry is decided, shared by
/// [`build_kv_cache_skipping`], [`kv_cache_bytes`] and
/// [`kv_cache_bytes_per_position`] so an allocation and its estimates cannot
/// drift apart.
fn kv_slot_plan(config: &ModelConfig, skip: &[bool]) -> Vec<Option<(usize, usize, usize)>> {
    kv_slot_plan_with(config, skip, true)
}

/// [`kv_slot_plan`], optionally ignoring `kv_source_layer` sharing
/// (`share = false`: every layer owns its own slot), for engines that
/// allocate a K/V pair per attention layer regardless of sharing.
fn kv_slot_plan_with(
    config: &ModelConfig,
    skip: &[bool],
    share: bool,
) -> Vec<Option<(usize, usize, usize)>> {
    let mapping = if share {
        kv_slot_mapping(config)
    } else {
        (0..config.num_layers).collect()
    };
    let layers = config
        .attention_layer_configs
        .as_ref()
        .map_or(config.num_layers, Vec::len);
    plan_kv_slots(layers, &mapping, skip, |i| {
        match config.attention_layer_configs {
            Some(ref l) => l.get(i).map(heterogeneous_kv_dims),
            // A config that leaves the value width unset means V is as wide
            // as K (the attention layers fall back the same way).
            None => Some((
                config.num_kv_heads,
                config.key_length,
                if config.value_length > 0 {
                    config.value_length
                } else {
                    config.key_length
                },
            )),
        }
    })
}

/// `(num_kv_heads, key_dim, value_dim)` of a heterogeneous layer: V is the
/// layer's `head_dim` wide, as `load_full_attention` builds it.
fn heterogeneous_kv_dims(l: &AttentionLayerConfig) -> (usize, usize, usize) {
    (l.num_kv_heads, l.head_dim, l.head_dim)
}

/// The slot rule behind every KV cache: slot `i` gets `dims(i)` when layer
/// `i` owns it (`mapping[i] == i`) and some layer reading it is not marked
/// in `skip`; otherwise `None`. One pass over `mapping`.
fn plan_kv_slots(
    layers: usize,
    mapping: &[usize],
    skip: &[bool],
    dims: impl Fn(usize) -> Option<(usize, usize, usize)>,
) -> Vec<Option<(usize, usize, usize)>> {
    let mut needed = vec![false; layers];
    for (j, &slot) in mapping.iter().enumerate().take(layers) {
        if !skip.get(j).copied().unwrap_or(false)
            && let Some(n) = needed.get_mut(slot)
        {
            *n = true;
        }
    }
    (0..layers)
        .map(|i| {
            if mapping.get(i).copied() == Some(i) && needed[i] {
                dims(i)
            } else {
                None
            }
        })
        .collect()
}

/// `(num_kv_heads, key_dim)` of the first slot in `plan` that allocates.
fn first_allocated(plan: &[Option<(usize, usize, usize)>]) -> Option<(usize, usize)> {
    plan.iter()
        .flatten()
        .next()
        .map(|&(heads, k, _)| (heads, k))
}

/// Bytes the f32 KV cache [`build_kv_cache_skipping`] allocates per
/// sequence position for `config` with the same `skip` mask (K and V of
/// every allocating slot).
pub fn kv_cache_bytes_per_position(config: &ModelConfig, skip: &[bool]) -> u64 {
    plan_bytes(kv_slot_plan(config, skip))
}

/// [`kv_cache_bytes_per_position`] for an engine that does not share KV
/// slots between layers: every non-skipped attention layer is priced.
pub fn kv_cache_bytes_per_position_unshared(config: &ModelConfig, skip: &[bool]) -> u64 {
    plan_bytes(kv_slot_plan_with(config, skip, false))
}

fn plan_bytes(plan: Vec<Option<(usize, usize, usize)>>) -> u64 {
    plan.into_iter()
        .flatten()
        .map(|(heads, k, v)| (heads * (k + v)) as u64 * 4)
        .sum()
}

/// Bytes of the f32 KV cache [`build_kv_cache_skipping`] allocates for
/// `config` (at `config.max_seq_len`) with the same `skip` mask.
pub fn kv_cache_bytes(config: &ModelConfig, skip: &[bool]) -> u64 {
    kv_cache_bytes_per_position(config, skip) * config.max_seq_len as u64
}

/// Which layers of `source` are recurrent (DeltaNet / Mamba / Mamba2), read
/// from tensor metadata without loading any weight. A layer counts as
/// recurrent only when the model has SSM hyperparameters, the layer carries
/// the `ssm_a` tensor every recurrent mixer loads, and it has no `attn_q`
/// projection; anything else is treated as attention, so a misread can only
/// over-estimate KV memory, never under-estimate it.
pub fn recurrent_layer_mask(source: &dyn ModelSource) -> ModelResult<Vec<bool>> {
    let config = source.config();
    if !config.has_ssm() {
        return Ok(vec![false; config.num_layers]);
    }
    (0..config.num_layers)
        .map(|i| {
            Ok(source.has_tensor(&format!("blk.{i}.ssm_a"))?
                && !source.has_tensor(&format!("blk.{i}.attn_q.weight"))?)
        })
        .collect()
}

/// Build the generic KV cache, giving layers marked in `skip` (and layers
/// that share another layer's slot) a zero-length placeholder instead of a
/// `[num_kv_heads, max_seq_len, dim]` buffer.
fn build_kv_cache_skipping(config: &ModelConfig, skip: &[bool]) -> KVCache {
    let plan = kv_slot_plan(config, skip);
    // Uniform parameters come from the first slot that allocates (layer 0
    // may be a recurrent placeholder), else from the config.
    let defaults = first_allocated(&plan).unwrap_or((config.num_kv_heads, config.key_length));
    KVCache::allocate(
        plan.len(),
        config.max_seq_len,
        kv_slot_mapping(config),
        defaults,
        |i| plan[i],
    )
}

/// Build the generic KV cache for a model with recurrent layers, or an
/// empty one when `allocate` is false.
///
/// `allocate == false` is the Qwen4Exp case: the model owns its attention
/// state (`qwen4exp_state`) and never reads `ctx.kv_cache`, so nothing is
/// allocated (the real geometry would otherwise reserve ~100 GB). When true,
/// recurrent layers (`is_recurrent[i]`) get a placeholder: they keep their
/// state in `recurrent_state` and never read their KV slot.
fn build_kv_cache_with_layers(
    config: &ModelConfig,
    is_recurrent: &[bool],
    allocate: bool,
) -> KVCache {
    if allocate {
        build_kv_cache_skipping(config, is_recurrent)
    } else {
        KVCache::new(0, config.num_kv_heads, 0, config.key_length)
    }
}

/// The one format for "a requested TurboQuant cache was not attached"
/// warnings; callers decide how often to emit it.
pub(crate) fn log_turboquant_skip(config: &ModelConfig, reason: &str) {
    tracing::warn!(
        key_length = config.key_length,
        value_length = config.value_length,
        "{reason}"
    );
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

    /// Create a plain generic-KV context with a specific KV cache type.
    ///
    /// This builds the generic context ([`Self::new`]), not a model's own:
    /// for a model with recurrent, MLA or other per-sequence state, use
    /// `Model::create_context` followed by [`Self::with_turboquant`]. When
    /// the TurboQuant cache cannot be attached (K and V widths differ, or the
    /// config has no layers), the generic cache is kept and the reason is
    /// logged once per process per reason.
    pub fn new_with_cache_type(
        config: &ModelConfig,
        backend: Arc<dyn Backend>,
        cache_type: KVCacheType,
    ) -> Self {
        let (ctx, skipped) = Self::new(config, backend).with_turboquant(config, cache_type);
        // Once per distinct reason, so a second model skipped for a
        // different reason is still reported.
        static WARNED: std::sync::Mutex<Vec<&'static str>> = std::sync::Mutex::new(Vec::new());
        if let Some(reason) = skipped {
            let mut warned = WARNED.lock().unwrap_or_else(|e| e.into_inner());
            if !warned.contains(&reason) {
                warned.push(reason);
                log_turboquant_skip(config, reason);
            }
        }
        ctx
    }

    /// Attach a TurboQuant KV cache for `cache_type` (no-op for `F32`).
    ///
    /// Only a context on the plain generic KV path gets one: a context
    /// carrying recurrent, MLA, V4/V4.1 or Qwen4Exp state, or with no
    /// generic KV layers at all (a device engine's or a shard cluster's), is
    /// returned unchanged. The TurboQuant cache stores keys and values with one
    /// head width, so a model whose value heads differ from its key heads
    /// keeps the f32 cache alone. The second value is the reason a requested
    /// TurboQuant cache was not attached, for the caller to log; `None` when
    /// it was attached or none was requested.
    #[must_use = "the second value says why a requested TurboQuant cache was not attached"]
    pub fn with_turboquant(
        mut self,
        config: &ModelConfig,
        cache_type: KVCacheType,
    ) -> (Self, Option<&'static str>) {
        let Some(tq_config) = cache_type.to_tq_config(config.key_length) else {
            return (self, None);
        };
        if let Some(reason) = self.turboquant_skip_reason(config) {
            return (self, Some(reason));
        }
        self.tq_cache = Some(TurboQuantKVCache::new(
            config.num_layers,
            config.num_kv_heads,
            config.max_seq_len,
            config.key_length,
            tq_config,
        ));
        (self, None)
    }

    /// Whether the context carries model-specific attention or sequence
    /// state beyond the generic KV cache.
    fn has_model_state(&self) -> bool {
        self.recurrent_state.is_some()
            || self.mla_cache.is_some()
            || self.mla_v4_cache.is_some()
            || self.v41_cache.is_some()
            || self.qwen4exp_state.is_some()
    }

    /// Why a requested TurboQuant cache cannot be attached to this context,
    /// or `None` when it can.
    fn turboquant_skip_reason(&self, config: &ModelConfig) -> Option<&'static str> {
        let generic_kv = self.kv_cache.num_layers > 0 && !self.has_model_state();
        if !generic_kv {
            return Some(
                "TurboQuant KV cache requested, but this context has no generic host KV \
                 cache to quantize (its attention state is recurrent, MLA/V4, on a device, \
                 on shards, or there are no layers); using its own cache instead",
            );
        }
        if config.key_length != config.value_length {
            return Some(
                "TurboQuant KV cache needs key_length == value_length; using the generic cache",
            );
        }
        // The TQ cache is sized from the uniform head count/width with one
        // slot per layer; per-layer geometry or shared KV slots would make
        // it write layers at the wrong width or into the wrong slot.
        let heterogeneous = config
            .attention_layer_configs
            .as_ref()
            .is_some_and(|layers| {
                layers.iter().any(|l| {
                    l.head_dim != config.key_length || l.num_kv_heads != config.num_kv_heads
                })
            });
        if heterogeneous {
            return Some(
                "TurboQuant KV cache needs uniform per-layer attention geometry; using the \
                 generic cache",
            );
        }
        let shared_slots = config
            .kv_source_layer
            .as_ref()
            .is_some_and(|map| map.iter().enumerate().any(|(layer, &slot)| layer != slot));
        if shared_slots {
            return Some(
                "TurboQuant KV cache does not support KV-sharing layers; using the generic cache",
            );
        }
        None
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
            kv_cache: build_kv_cache_with_layers(config, &[], false),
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
            kv_cache: build_kv_cache_with_layers(config, is_recurrent, allocate_kv),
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

    /// Rewind the sequence to `position` tokens, dropping the generic KV
    /// (and any TurboQuant) cells past it. Only meaningful for a context whose
    /// model reports [`Model::supports_speculative_rollback`]: other state
    /// (recurrent, MLA, device) is not rewound.
    pub fn rewind_to(&mut self, position: usize) {
        self.position = position;
        self.kv_cache.truncate(position);
        if let Some(ref mut tq) = self.tq_cache {
            tq.truncate(position);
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

    /// Every position's final hidden state for the whole sequence at once
    /// -- what a bidirectional encoder (BERT-family) produces, where a
    /// token's state depends on the tokens after it too, so it cannot be fed
    /// one token at a time like [`Self::hidden_states`].
    ///
    /// The default returns [`ModelError::UnsupportedCapability`]: causal
    /// models expose their states through [`Self::hidden_states`] instead.
    fn encode_sequence(
        &self,
        tokens: &[u32],
        ctx: &mut InferenceContext,
    ) -> ModelResult<Vec<Tensor>> {
        let _ = (tokens, ctx);
        Err(ModelError::UnsupportedCapability(
            "whole-sequence encoding not supported for this model".into(),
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

    /// Run `tokens` from `ctx.position`, handing the logits after each
    /// token to `on_logits` in order (call `i` predicts the token after
    /// `tokens[i]`) until it returns `false`. Used by speculative
    /// verification, which stops at the first draft the target rejects.
    ///
    /// Afterwards `ctx` has advanced by at least the number of calls made and
    /// at most `tokens.len()`; the caller rewinds it to what it keeps. The
    /// default forwards one token per call and stops feeding tokens at the
    /// first `false`. `LlamaModel` runs all of `tokens` through the layer
    /// stack in one call and applies the LM head only to the positions
    /// `on_logits` actually examines.
    fn forward_verify(
        &self,
        tokens: &[u32],
        ctx: &mut InferenceContext,
        on_logits: &mut dyn FnMut(&Tensor) -> bool,
    ) -> ModelResult<()> {
        for &token in tokens {
            let logits = self.forward(&[token], ctx)?;
            if !on_logits(&logits) {
                break;
            }
        }
        Ok(())
    }

    /// Whether rewinding `ctx.position` and `ctx.kv_cache.seq_len` fully
    /// undoes a forward over tokens past that point, i.e. the generic host
    /// KV cache is the model's only per-sequence state. Speculative decoding
    /// rolls drafts back exactly that way, so it refuses models that return
    /// `false` (the default): MLA/V4 caches, recurrent (DeltaNet/SSM) state,
    /// device-side KV and sharded KV are not rewound by it.
    fn supports_speculative_rollback(&self) -> bool {
        false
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

    /// Name of the GPU backend that runs this whole model, such as `"cuda"`
    /// or `"metal"`. `None` for a model that runs its ops through the
    /// engine's per-op backend.
    fn gpu_backend_name(&self) -> Option<&'static str> {
        None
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
        eos_tokens: &[u32],
        sampler: &mut crate::sampling::Sampler,
    ) -> Option<ModelResult<(Vec<u32>, speculative::MtpStats)>> {
        let _ = (prompt, ctx, max_tokens, eos_tokens, sampler);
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
        eos_tokens: &[u32],
        sampler: &mut crate::sampling::Sampler,
    ) -> Option<ModelResult<(Vec<u32>, speculative::DsparkStats)>> {
        let _ = (prompt, ctx, max_tokens, eos_tokens, sampler);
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
        // Only the attention layer owns a buffer; recurrent layers get a
        // placeholder, since they never read their KV slot.
        let numel = |t: &Tensor| t.shape().iter().product::<usize>();
        assert_eq!(numel(&ctx.kv_cache.k_cache[0]), 0);
        assert_eq!(numel(&ctx.kv_cache.k_cache[1]), 2 * 8 * 4);
        assert_eq!(numel(&ctx.kv_cache.v_cache[2]), 0);
        let allocated: u64 = ctx
            .kv_cache
            .k_cache
            .iter()
            .chain(&ctx.kv_cache.v_cache)
            .map(|t| t.data().len() as u64)
            .sum();
        assert_eq!(kv_cache_bytes(&config, &[true, false, true]), allocated);
    }

    /// TurboQuant attaches only to a plain generic-KV context; recurrent,
    /// no-KV and mismatched-width contexts are left as built.
    #[test]
    fn with_turboquant_keeps_model_state_and_skips_non_generic_contexts() {
        let tq = KVCacheType::TurboQuantMSE { bits: 3 };
        let config = ModelConfig {
            num_layers: 3,
            num_kv_heads: 2,
            max_seq_len: 8,
            key_length: 4,
            value_length: 4,
            ..Default::default()
        };
        let backend = || std::sync::Arc::from(crate::backend::default_backend());
        let ctx = InferenceContext::new_with_recurrent(
            &config,
            backend(),
            &[true, false, true],
            &tiny_deltanet_recurrent_config(),
        )
        .with_turboquant(&config, tq)
        .0;
        assert!(ctx.tq_cache.is_none(), "hybrid contexts keep the f32 cache");
        assert!(
            ctx.recurrent_state.is_some(),
            "recurrent state must survive"
        );
        let ctx = InferenceContext::new(&config, backend())
            .with_turboquant(&config, tq)
            .0;
        assert!(ctx.tq_cache.is_some());
        let ctx = InferenceContext::new_no_kv(&config, backend())
            .with_turboquant(&config, tq)
            .0;
        assert!(ctx.tq_cache.is_none(), "no generic KV, nothing to quantize");
        let wide_v = ModelConfig {
            value_length: 8,
            ..config.clone()
        };
        let ctx = InferenceContext::new(&wide_v, backend())
            .with_turboquant(&wide_v, tq)
            .0;
        assert!(ctx.tq_cache.is_none(), "K/V widths differ");
        let shared = ModelConfig {
            kv_source_layer: Some(vec![0, 1, 1]),
            ..config.clone()
        };
        let ctx = InferenceContext::new(&shared, backend())
            .with_turboquant(&shared, tq)
            .0;
        assert!(ctx.tq_cache.is_none(), "KV-sharing layers");
        let identity = ModelConfig {
            kv_source_layer: Some(vec![0, 1, 2]),
            ..config.clone()
        };
        let ctx = InferenceContext::new(&identity, backend())
            .with_turboquant(&identity, tq)
            .0;
        assert!(ctx.tq_cache.is_some(), "an identity slot map is uniform");
        let ctx = InferenceContext::new(&config, backend())
            .with_turboquant(&config, KVCacheType::F32)
            .0;
        assert!(ctx.tq_cache.is_none());
    }

    #[test]
    fn kv_cache_bytes_matches_allocation_for_every_layout() {
        let sum = |c: &KVCache| -> u64 {
            c.k_cache
                .iter()
                .chain(&c.v_cache)
                .map(|t| t.data().len() as u64)
                .sum()
        };
        // Homogeneous with distinct K/V widths.
        let config = ModelConfig {
            num_layers: 4,
            num_kv_heads: 2,
            max_seq_len: 16,
            key_length: 8,
            value_length: 6,
            ..Default::default()
        };
        for skip in [&[][..], &[false, true, false, true][..]] {
            assert_eq!(
                kv_cache_bytes(&config, skip),
                sum(&build_kv_cache_skipping(&config, skip))
            );
        }
        assert_eq!(kv_cache_bytes(&config, &[]), 4 * 2 * (8 + 6) * 16 * 4);
        // Heterogeneous with a shared slot.
        let layer = |heads, dim| AttentionLayerConfig {
            layer_type: AttentionLayerType::Global,
            head_dim: dim,
            num_kv_heads: heads,
            rope_freq_base: 10_000.0,
            rope_dims: dim,
            sliding_window: 0,
        };
        let config = ModelConfig {
            num_layers: 3,
            max_seq_len: 16,
            attention_layer_configs: Some(vec![layer(2, 8), layer(1, 4), layer(2, 8)]),
            kv_source_layer: Some(vec![0, 1, 0]),
            ..Default::default()
        };
        let built = build_kv_cache_skipping(&config, &[]);
        assert_eq!(kv_cache_bytes(&config, &[]), sum(&built));
        assert_eq!(kv_cache_bytes(&config, &[]), (2 * 16 + 4 * 2) * 16 * 4);
        // A recurrent owner whose slot an attention layer reads still
        // allocates it; a slot only recurrent layers read does not.
        let skip = [true, true, false];
        let built = build_kv_cache_skipping(&config, &skip);
        assert_eq!(built.k_cache[0].shape(), &[2, 16, 8]);
        assert_eq!(built.k_cache[1].shape(), &[0]);
        assert_eq!(kv_cache_bytes(&config, &skip), sum(&built));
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
