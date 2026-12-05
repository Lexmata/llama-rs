//! High-level inference engine for llama-rs.
//!
//! Provides [`Engine`] and [`ChatEngine`] for easy model loading and text generation
//! without needing to manually wire together GGUF files, tokenizers, backends, and samplers.
//!
//! # Example
//!
//! ```no_run
//! use llama_rs::engine::{Engine, EngineConfig};
//!
//! let engine = Engine::load(EngineConfig {
//!     model_path: "model.gguf".into(),
//!     ..Default::default()
//! }).unwrap();
//!
//! let response = engine.generate("What is a tort?", 256).unwrap();
//! println!("{}", response);
//! ```

use std::sync::Arc;

use crate::backend::Backend;
use crate::gguf::GgufFile;
use crate::model::{
    Architecture, EmbeddingConfig, EmbeddingExtractor, InferenceContext, Model, ModelConfig,
    ModelLoader, ModelSource, build_llama_model,
};
use crate::safetensors::SafeTensorsLoader;
use crate::sampling::{Sampler, SamplerConfig};
use crate::tokenizer::Tokenizer;

// ============================================================================
// Error type
// ============================================================================

/// Errors that can occur during engine operations.
#[derive(thiserror::Error, Debug)]
pub enum EngineError {
    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),

    #[error("GGUF error: {0}")]
    Gguf(#[from] crate::gguf::GgufError),

    #[error("Model error: {0}")]
    Model(#[from] crate::model::ModelError),

    #[error("Tokenizer error: {0}")]
    Tokenizer(#[from] crate::tokenizer::TokenizerError),

    #[error("Embedding error: {0}")]
    Embedding(#[from] crate::model::EmbeddingError),

    /// The request's grammar cannot be served. A property of the request,
    /// not an engine fault.
    #[error("Grammar error: {0}")]
    Grammar(GrammarError),

    /// The prompt leaves no room in the context to generate.
    #[error(
        "the prompt is {prompt} tokens, which does not fit the {context}-token context with room to generate"
    )]
    PromptTooLong { prompt: usize, context: usize },

    #[error("Engine error: {0}")]
    Other(String),
}

/// The one prompt-fit rule (the engine, the OpenAI server and the cluster
/// worker all apply it): a `prompt_len`-token prompt must leave room in a
/// `context`-token window for at least one generated token, else
/// [`EngineError::PromptTooLong`].
pub fn check_prompt_fits(prompt_len: usize, context: usize) -> Result<(), EngineError> {
    if prompt_len >= context {
        return Err(EngineError::PromptTooLong {
            prompt: prompt_len,
            context,
        });
    }
    Ok(())
}

/// Why a request's grammar cannot be served (see [`EngineError::Grammar`]).
#[derive(thiserror::Error, Debug, Clone, PartialEq, Eq)]
pub enum GrammarError {
    /// The grammar source does not parse.
    #[error("invalid GBNF grammar: {0}")]
    Invalid(String),
    /// The grammar admits no next token.
    #[error("the grammar admits no next token; generation cannot continue")]
    DeadEnd,
}

/// Longest token span a single prefill forward processes. The fused CUDA
/// engine sizes its persistent arena to this, and `forward_prefill` uses it to
/// bound the activation memory a long qwen4exp prompt would otherwise allocate
/// in one pass. A prompt no longer than this takes exactly one forward, so
/// short prompts are unchanged.
pub const PREFILL_CHUNK: usize = 512;

/// Run a prefill through `model` in bounded chunks, returning the final
/// chunk's logits (the last token's, as [`Model::forward`] defines them). The
/// model is stateful, so each chunk advances the KV/recurrent state and the
/// result equals a single uncapped pass; only the final chunk's logits are
/// kept.
///
/// Chunking is applied to `qwen4exp` only. Its CPU forward widens the residual
/// to `[n_embd, hc, T]` and runs the full MoE over every token, so an
/// unbounded prompt can OOM where the fused GPU path already chunks; the other
/// architectures have their own prefill batching (e.g. the streamed-MoE path)
/// and are left on their existing single-pass behaviour.
fn forward_prefill(
    model: &dyn Model,
    tokens: &[u32],
    ctx: &mut InferenceContext,
    chunk: usize,
) -> Result<crate::tensor::Tensor, EngineError> {
    forward_prefill_cancellable(model, tokens, ctx, chunk, &|| false)?
        .ok_or_else(|| EngineError::Other("prefill was cancelled".into()))
}

/// What one [`constrained_step`] produced.
pub(crate) enum CoreStep {
    /// The sampled token.
    Token(u32),
    /// `cancelled` was set before or during the forward.
    Cancelled,
    /// The grammar can take nothing more and its output is a full match.
    GrammarComplete,
}

/// The core of one decode step, shared by [`Engine`]'s loop and the OpenAI
/// server's (`ServerDecoder`): forward the input (the whole prompt on the
/// first step, chunked and cancellable; the last token after), mask the
/// logits in place with the grammar (reusing `mask`), and sample. The
/// callers add only their own end-id, render and record rules, so a
/// sampling or grammar rule cannot reach one loop and miss the other.
/// A grammar that admits no token (short of a full match) is
/// [`GrammarError::DeadEnd`].
pub(crate) fn constrained_step(
    model: &dyn Model,
    ctx: &mut InferenceContext,
    tokens: &[u32],
    sampler: &mut Sampler,
    grammar: Option<&crate::sampling::grammar::GrammarSampler>,
    mask: &mut Vec<bool>,
    cancelled: &dyn Fn() -> bool,
) -> Result<CoreStep, EngineError> {
    if cancelled() {
        return Ok(CoreStep::Cancelled);
    }
    let input = if ctx.position == 0 {
        tokens
    } else {
        &tokens[tokens.len() - 1..]
    };
    let mut logits = match forward_prefill_cancellable(model, input, ctx, PREFILL_CHUNK, cancelled)?
    {
        Some(logits) => logits,
        None => return Ok(CoreStep::Cancelled),
    };
    // Mask in place: `apply_mask_into` reuses `mask`, and mutating the
    // sampled tensor avoids a per-token copy and rebuild.
    if let Some(gs) = grammar {
        let data = logits
            .as_f32_mut()
            .map_err(|e| EngineError::Other(format!("logits must be f32: {e}")))?;
        if !gs.apply_mask_into(data, mask) {
            if gs.exhausted_is_complete() {
                return Ok(CoreStep::GrammarComplete);
            }
            return Err(EngineError::Grammar(GrammarError::DeadEnd));
        }
    }
    Ok(CoreStep::Token(sampler.sample(&logits, tokens)))
}

/// Whether `tokens` already end in EOS, so there is nothing to generate --
/// the one rule for the engine's decode loop and the server's decoder. A
/// lone BOS is a sequence's start, not its end, even where the model's BOS
/// and EOS are the same id (`<|endoftext|>`): an empty prompt that encodes
/// to just BOS still generates.
pub(crate) fn ends_in_eos(tokenizer: &Tokenizer, tokens: &[u32]) -> bool {
    match tokens {
        [only] if tokenizer.special_tokens.bos() == Some(*only) => false,
        [.., last] => tokenizer.is_eos(*last),
        [] => false,
    }
}

/// [`forward_prefill`] that checks `cancelled` before each chunk and returns
/// `Ok(None)` once it is set, so an abandoned long prefill ends at the next
/// chunk boundary rather than running to completion.
fn forward_prefill_cancellable(
    model: &dyn Model,
    tokens: &[u32],
    ctx: &mut InferenceContext,
    chunk: usize,
    cancelled: &dyn Fn() -> bool,
) -> Result<Option<crate::tensor::Tensor>, EngineError> {
    let chunk = if model.architecture() == Architecture::Qwen4Exp {
        chunk.max(1)
    } else {
        tokens.len().max(1)
    };
    let mut logits = None;
    for part in tokens.chunks(chunk) {
        if cancelled() {
            return Ok(None);
        }
        logits = Some(model.forward(part, ctx)?);
    }
    logits
        .map(Some)
        .ok_or_else(|| EngineError::Other("prefill requires at least one token".into()))
}

// ============================================================================
// Configuration
// ============================================================================

/// Share of available memory an auto-sized KV cache may claim, in percent.
///
/// The cache is not the only claimant — weights, activations and (on the
/// streaming path) the expert cache come from the same pool — so the automatic
/// size deliberately takes a minority share. An explicit `--ctx-len` bypasses
/// this entirely.
pub const KV_MEMORY_BUDGET_PERCENT: u64 = 25;

/// Floor for an auto-sized context, so a large model on a small host still gets
/// a usable window rather than being whittled to nothing.
///
/// If even this does not fit, it is still used: failing loudly at allocation
/// beats silently handing back a context too short to hold a prompt.
pub const MIN_AUTO_CONTEXT_LEN: usize = 512;

/// Bytes the KV cache consumes per cached position, across all layers.
///
/// Mirrors what the caches actually allocate, because the shapes differ by an
/// order of magnitude and guessing wrong in either direction is harmful:
///
/// - **MLA** (`MlaKvCache::new` in [`crate::model::deepseek`]) eagerly
///   allocates `[num_heads, max_seq, qk_head_dim]` plus `[num_heads, max_seq,
///   v_head_dim]` per layer. For a 78-layer model this runs to megabytes per
///   position, which is why DeepSeek-V2/V3 and GLM-5.x exhaust memory at large
///   contexts.
/// - **Qwen4Exp** never allocates the generic cache; each attention layer owns
///   a `Qwen4ExpCache` (K, V and the QSA indexer keys), priced by
///   [`crate::model::qwen4exp::kv_bytes_per_position`] from the same geometry
///   `Qwen4ExpCache::new` allocates.
/// - **Dense** (uniform or heterogeneous) is priced by the per-slot plan the
///   CPU allocator uses: K at `key_length` and V at `value_length` (not
///   `head_dim`, which differs on real models), and no slot for recurrent
///   layers (`recurrent`, from [`crate::model::recurrent_layer_mask`]), which
///   keep their state outside the KV cache on both the CPU and CUDA paths.
///   On the CPU (`use_gpu == false`) only layers owning their slot
///   (`kv_source_layer[i] == i`) are counted
///   ([`crate::model::kv_cache_bytes_per_position`]). With `use_gpu` every
///   attention layer is counted
///   ([`crate::model::kv_cache_bytes_per_position_unshared`]), because the
///   CUDA engine does not share slots; on the other GPU backends, which do,
///   that over-counts, the safe direction.
///
/// f32 is exact for the dense CPU cache: `build_kv_cache` allocates
/// `DType::F32` unconditionally and never consults `kv_cache_type`. The
/// quantized cache types live on paths that do not route through
/// `clamp_context_len_with`.
///
/// Known limits of the GPU budget (both pre-date this estimate): free VRAM is
/// read before the weights upload, so the 25 % share is of a pool the weights
/// then shrink; and Qwen4Exp QSA layers (and every layer on a fallback tier)
/// keep their caches in host RAM while the budget is VRAM.
///
/// One known omission: the DSA indexer's per-layer `[max_seq_len,
/// index_head_dim]` buffer is not counted, absorbed by
/// [`KV_MEMORY_BUDGET_PERCENT`] taking only a minority share.
///
/// One known over-count: DeepSeek-V4 (`deepseek4`) reports `mla.is_active() ==
/// false` and so takes the uniform-dense branch, but its hybrid compressed
/// attention caches windowed slots that are cheaper than dense. V4 is therefore
/// under-granted context rather than over-granted — the safe direction, but not
/// exact. Making it exact means teaching this function the V4 cache shape.
pub(crate) fn kv_bytes_per_position(cfg: &ModelConfig, recurrent: &[bool], use_gpu: bool) -> u64 {
    const F32: u64 = 4;
    if cfg.mla.is_active() {
        let per_layer =
            cfg.num_heads as u64 * (cfg.mla.qk_head_dim() + cfg.mla.v_head_dim) as u64 * F32;
        return per_layer * cfg.num_layers as u64;
    }
    if cfg.qwen4exp.is_some() {
        // Qwen4Exp never allocates the generic KV cache: each attention layer
        // owns a `Qwen4ExpCache` (K, V and QSA indexer keys).
        return crate::model::qwen4exp::kv_bytes_per_position(cfg);
    }
    // Dense caches (uniform and heterogeneous) are sized by the same slot
    // plan the CPU allocator uses. The CUDA engine allocates a K/V pair for
    // every attention layer and does not share slots, so the GPU estimate
    // prices shared layers too (an over-count on the other GPU backends,
    // which share like the CPU: the safe direction).
    if use_gpu {
        return crate::model::kv_cache_bytes_per_position_unshared(cfg, recurrent);
    }
    crate::model::kv_cache_bytes_per_position(cfg, recurrent)
}

/// Resolve the context length to actually allocate for.
///
/// `requested` is [`EngineConfig::max_context_len`]; `model_max` is the model's
/// advertised `max_seq_len`. The result never exceeds `model_max`, because the
/// KV cache cannot address positions the model has no RoPE table for.
///
/// With nothing requested the size is derived from memory rather than a fixed
/// constant. A model whose per-position cost is small enough gets its full
/// advertised context — up to and including a million tokens — while an MLA
/// model whose cache costs megabytes per position is bounded to what the host
/// can actually hold. A fixed default cannot do both: any constant large enough
/// to be useful on the first is far too large for the second.
///
/// `Some(0)` opts out entirely and takes `model_max` however large.
pub(crate) fn effective_context_len(
    requested: Option<usize>,
    model_max: usize,
    kv_bytes_per_position: u64,
    available_bytes: u64,
) -> usize {
    match requested {
        // Explicit opt-out: whatever the model claims, however large.
        Some(0) => model_max,
        // Explicit request wins, clamped to what the model can address.
        Some(n) => n.min(model_max),
        None => {
            if kv_bytes_per_position == 0 {
                return model_max;
            }
            let budget = available_bytes / 100 * KV_MEMORY_BUDGET_PERCENT;
            let fits = (budget / kv_bytes_per_position) as usize;
            // The floor may itself exceed `model_max` on a tiny model, so clamp
            // it before use or `clamp` would panic.
            fits.clamp(MIN_AUTO_CONTEXT_LEN.min(model_max), model_max)
        }
    }
}

/// Memory the auto-sized KV cache is measured against.
///
/// On the GPU path the cache lands in VRAM, so free VRAM is the real limit.
/// On unified-memory hosts (GB10) the driver reports the same pool as RAM, so
/// this is correct there too without special-casing.
fn available_memory_for_kv(use_gpu: bool) -> u64 {
    #[cfg(feature = "cuda")]
    if use_gpu {
        match crate::backend::cuda::CudaBackend::new() {
            // `mem_info` already logs its own failure; say that the budget is
            // now being measured against the wrong pool either way.
            Ok(cuda) => match cuda.mem_info() {
                Some((free, _total)) => return free as u64,
                None => tracing::warn!(
                    "could not read free VRAM; sizing the KV cache against host RAM \
                     instead. On a discrete GPU that over-estimates the budget — \
                     pass --ctx-len if the context does not fit VRAM"
                ),
            },
            Err(e) => tracing::warn!(
                error = %e,
                "CUDA unavailable while sizing the KV cache; measuring host RAM \
                 instead. On a discrete GPU that over-estimates the budget — pass \
                 --ctx-len if the context does not fit VRAM"
            ),
        }
    }
    #[cfg(not(feature = "cuda"))]
    let _ = use_gpu;
    crate::model::streaming::available_ram_bytes()
}

/// Apply the resolved context bound to a freshly-loaded model config.
///
/// Applied on the single-node GGUF, SafeTensors and V4.1 expert-parallel load
/// paths, before the loader config is cloned, so the bound reaches the CPU KV
/// cache and the DSA indexer buffers and not only `select_gpu_model`'s sequence
/// length.
///
/// `load_distributed` and `load_onnx` do NOT route through here.
/// `load_distributed` honours an explicit `max_context_len` but applies no
/// memory-derived bound, because the shards' memory is not this node's to
/// measure.
fn clamp_context_len<S: crate::model::ModelSource>(
    source: &mut S,
    requested: Option<usize>,
    use_gpu: bool,
) -> Result<(), EngineError> {
    let recurrent = crate::model::recurrent_layer_mask(&*source)?;
    clamp_context_len_with(
        source.config_mut(),
        requested,
        available_memory_for_kv(use_gpu),
        &recurrent,
        use_gpu,
    );
    Ok(())
}

/// [`clamp_context_len`] with the memory figure supplied.
///
/// Split out so the write-back is testable: the bound is only useful if it
/// actually lands in `cfg.max_seq_len`, and probing real host memory or a CUDA
/// device inside a unit test is neither deterministic nor available on CI.
fn clamp_context_len_with(
    cfg: &mut ModelConfig,
    requested: Option<usize>,
    available: u64,
    recurrent: &[bool],
    use_gpu: bool,
) {
    let model_max = cfg.max_seq_len;
    let per_position = kv_bytes_per_position(cfg, recurrent, use_gpu);
    let effective = effective_context_len(requested, model_max, per_position, available);
    if effective < model_max {
        tracing::info!(
            "Capping context length from {} to {} (KV cache needs {} KiB per \
             position, {} MiB available); pass --ctx-len to override \
             (--ctx-len 0 for the model's full context)",
            model_max,
            effective,
            per_position / 1024,
            available / (1024 * 1024)
        );
        cfg.max_seq_len = effective;
    }
}

/// Configuration for creating an [`Engine`].
///
/// Can be constructed manually, from a [`Config`](crate::config::Config) TOML file,
/// or with [`Default::default()`].
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct EngineConfig {
    /// Path to the model file (GGUF or ONNX).
    pub model_path: String,

    /// Optional path to a tokenizer file.
    ///
    /// For ONNX models, this defaults to `tokenizer.json` in the same directory.
    /// Can also point to a GGUF file to extract just the tokenizer.
    pub tokenizer_path: Option<String>,

    /// Temperature for sampling (0.0 = greedy, higher = more random).
    pub temperature: f32,

    /// Top-K sampling: only consider the K most likely tokens (0 = disabled).
    pub top_k: usize,

    /// Top-P (nucleus) sampling: only consider tokens with cumulative probability <= p.
    pub top_p: f32,

    /// Repetition penalty (1.0 = no penalty).
    pub repeat_penalty: f32,

    /// Default maximum tokens to generate.
    pub max_tokens: usize,

    /// Random seed for reproducible generation (None = random).
    pub seed: Option<u64>,

    /// Use GPU acceleration (requires `cuda` feature).
    pub use_gpu: bool,

    /// Maximum context length override.
    ///
    /// Caps the model's context length, and thus the KV cache (plus, on DSA
    /// models, the indexer buffers). A model's native `max_seq_len` from GGUF
    /// metadata can be enormous — GLM-5.x advertises 1,048,576 — and sizing
    /// allocations from that figure exhausts memory before a single token is
    /// generated.
    ///
    /// - `None` (default): sized from available memory — see
    ///   `effective_context_len` — never exceeding the model's own maximum. A
    ///   model whose cache is cheap per position gets its full advertised
    ///   context; an expensive MLA cache is bounded to a
    ///   [`KV_MEMORY_BUDGET_PERCENT`] share of memory, with
    ///   [`MIN_AUTO_CONTEXT_LEN`] as the floor.
    /// - `Some(n)` with `n > 0`: use `n`, clamped to the model's maximum. This
    ///   may exceed what the memory-derived size would have picked; the
    ///   automatic size is a default, not a ceiling.
    /// - `Some(0)`: explicit opt-out — use the model's native `max_seq_len`
    ///   however large.
    ///
    /// Applies to the single-node load paths. `load_distributed` honours an
    /// explicit value but applies no memory-derived bound, since the shards'
    /// memory is not this node's to measure.
    pub max_context_len: Option<usize>,

    /// Optional Hailo accelerator configuration.
    /// When set, enables Hailo NPU inference in the GPU selection chain.
    #[cfg(feature = "hailo")]
    pub hailo_config: Option<crate::backend::hailo::HailoConfig>,

    /// KV cache type for memory-efficient inference.
    pub kv_cache_type: crate::model::KVCacheType,

    /// Use DeepSeek V3 multi-token-prediction speculative decoding when the
    /// model ships an MTP head. Greedy (temperature 0) only — the MTP loop
    /// guarantees token-identical output to plain greedy decoding.
    pub use_mtp: bool,

    /// Use DeepSeek V4.1 DSpark speculative decoding when the model has an
    /// attached draft (ST sidecar). Greedy (temperature 0) only — the
    /// DSpark loop guarantees token-identical output to plain greedy
    /// decoding, same contract as `use_mtp` but a separate block-draft
    /// rule. Coordinator-local; has no effect on GPU/distributed paths
    /// (the model hook returns `None` there and generation falls back to
    /// plain decode with a warning).
    pub use_dspark: bool,

    /// Opt-in expert weight streaming (phase 1: CPU + GGUF). When `Some`,
    /// routed MoE experts are fetched from disk on demand through an
    /// `ExpertStore` instead of being fully resident. Not part of the TOML
    /// config surface — set from CLI flags only.
    #[serde(skip)]
    pub streaming: Option<crate::model::streaming::StreamingConfig>,

    /// Path to a cluster TOML. When set, the model runs pipeline-parallel
    /// across the shards it names instead of locally; `model_path` is the
    /// checkpoint on THIS node, and with `local_load` every shard reads its
    /// own copy at the same path. CLI-only (`run --distributed`).
    #[serde(skip)]
    pub distributed_cluster: Option<String>,

    /// Enable DSA (DeepSeek Sparse Attention) sparse selection for GLM-5.2
    /// models. `true` (the default) engages sparse top-k attention whenever
    /// the loaded model carries DSA indexer weights; `false` forces every
    /// layer to dense attention regardless (the `--dsa off` CLI bypass).
    /// Has no effect on non-GLM models (DeepSeek/Kimi-K2 never load a
    /// `DsaIndexer` to begin with).
    pub dsa_enabled: bool,

    /// Override the DSA top-k selection size. `None` (the default) uses the
    /// value from the model's own metadata (`DsaConfig::index_topk`); `Some`
    /// overrides it (the `--dsa-topk` CLI flag). Ignored when `dsa_enabled`
    /// is `false`. `Some(0)` is rejected by [`Engine::load`] — see
    /// `validate_dsa_top_k`.
    pub dsa_top_k: Option<usize>,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            model_path: String::new(),
            tokenizer_path: None,
            temperature: 0.7,
            top_k: 40,
            top_p: 0.95,
            repeat_penalty: 1.1,
            max_tokens: 512,
            seed: None,
            use_gpu: false,
            max_context_len: None,
            #[cfg(feature = "hailo")]
            hailo_config: None,
            kv_cache_type: crate::model::KVCacheType::F32,
            use_mtp: false,
            use_dspark: false,
            streaming: None,
            distributed_cluster: None,
            dsa_enabled: true,
            dsa_top_k: None,
        }
    }
}

impl EngineConfig {
    /// Load an `EngineConfig` from a [`Config`](crate::config::Config) TOML file.
    ///
    /// This is a convenience method that loads the full config and extracts
    /// the engine-relevant sections.
    pub fn from_config_file(
        path: impl AsRef<std::path::Path>,
    ) -> Result<Self, crate::config::ConfigError> {
        let config = crate::config::Config::from_file(path)?;
        Ok(config.to_engine_config(None))
    }

    /// Load an `EngineConfig` using the full config precedence chain.
    ///
    /// Searches default config file locations, then applies environment
    /// variable overrides.
    pub fn from_config(
        config_path: Option<impl AsRef<std::path::Path>>,
    ) -> Result<Self, crate::config::ConfigError> {
        let config = crate::config::Config::load(config_path)?;
        Ok(config.to_engine_config(None))
    }
}

// ============================================================================
// Chat template detection
// ============================================================================

/// Detected chat template format from the GGUF metadata.
#[derive(Debug, Clone, PartialEq)]
pub enum ChatTemplate {
    /// `<|user|>\n...<|assistant|>\n` format
    UserAssistant,
    /// ChatML: `<|im_start|>user\n...<|im_end|>\n<|im_start|>assistant\n`
    ChatML,
    /// Moonshot variant (Moonlight, Kimi K2):
    /// `<|im_user|>user<|im_middle|>...<|im_end|><|im_assistant|>assistant<|im_middle|>`
    MoonshotChatML,
    /// Llama-2: `[INST] ... [/INST]`
    Llama2,
    /// No template detected, use raw text.
    None,
}

impl ChatTemplate {
    /// Detect chat template from a HuggingFace `tokenizer_config.json` file.
    ///
    /// Reads the `chat_template` field (a Jinja2 string) and pattern-matches
    /// against known token markers.  Returns `None` on any IO or parse error.
    pub fn from_tokenizer_config(path: &std::path::Path) -> Option<Self> {
        let data = std::fs::read_to_string(path).ok()?;
        let json: serde_json::Value = serde_json::from_str(&data).ok()?;
        let template = json.get("chat_template")?.as_str()?;

        if template.contains("<|user|>") {
            Some(ChatTemplate::UserAssistant)
        } else if template.contains("<|im_middle|>") {
            Some(ChatTemplate::MoonshotChatML)
        } else if template.contains("<|im_start|>") {
            Some(ChatTemplate::ChatML)
        } else if template.contains("[INST]") {
            Some(ChatTemplate::Llama2)
        } else {
            Some(ChatTemplate::None)
        }
    }

    /// Detect chat template from model type string (for ONNX models without GGUF metadata).
    pub fn detect_from_model_type(model_type: Option<&str>) -> Self {
        match model_type {
            Some("qwen2" | "qwen") => ChatTemplate::ChatML,
            Some("llama" | "codellama") => ChatTemplate::Llama2,
            Some("mistral" | "mixtral") => ChatTemplate::Llama2,
            _ => ChatTemplate::None,
        }
    }

    /// Detect chat template from GGUF metadata.
    pub fn detect(gguf: &GgufFile) -> Self {
        if let Some(template) = gguf.data.get_string("tokenizer.chat_template") {
            if template.contains("<|user|>") {
                ChatTemplate::UserAssistant
            } else if template.contains("<|im_start|>") {
                ChatTemplate::ChatML
            } else if template.contains("[INST]") {
                ChatTemplate::Llama2
            } else {
                ChatTemplate::None
            }
        } else if let Some(arch) = gguf.data.get_string("general.architecture") {
            match arch.to_lowercase().as_str() {
                "qwen2" | "qwen" | "qwen3" | "qwen35" | "qwen3moe" | "qwen3next" => {
                    ChatTemplate::ChatML
                }
                _ => ChatTemplate::None,
            }
        } else {
            ChatTemplate::None
        }
    }

    /// Wrap a raw prompt in the appropriate chat format.
    pub fn wrap_prompt(&self, prompt: &str) -> String {
        // If prompt already contains chat tokens, return as-is
        if prompt.contains("<|user|>")
            || prompt.contains("<|im_start|>")
            || prompt.contains("<|im_middle|>")
            || prompt.contains("[INST]")
        {
            return prompt.to_string();
        }

        match self {
            ChatTemplate::UserAssistant => {
                format!("<|user|>\n{}<|assistant|>\n", prompt)
            }
            ChatTemplate::ChatML => {
                format!(
                    "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n",
                    prompt
                )
            }
            ChatTemplate::Llama2 => {
                format!("[INST] {} [/INST]", prompt)
            }
            ChatTemplate::MoonshotChatML => {
                format!(
                    "<|im_system|>system<|im_middle|>You are a helpful assistant<|im_end|><|im_user|>user<|im_middle|>{}<|im_end|><|im_assistant|>assistant<|im_middle|>",
                    prompt
                )
            }
            ChatTemplate::None => prompt.to_string(),
        }
    }

    /// Format a chat message with system prompt for the first turn.
    pub fn format_first_turn(&self, system_prompt: &str, user_message: &str) -> String {
        match self {
            ChatTemplate::UserAssistant => {
                format!(
                    "<|system|>\n{}<|user|>\n{}<|assistant|>\n",
                    system_prompt, user_message
                )
            }
            ChatTemplate::ChatML => {
                format!(
                    "<|im_start|>system\n{}<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n",
                    system_prompt, user_message
                )
            }
            ChatTemplate::Llama2 => {
                format!(
                    "[INST] <<SYS>>\n{}\n<</SYS>>\n\n{} [/INST]",
                    system_prompt, user_message
                )
            }
            ChatTemplate::MoonshotChatML => {
                format!(
                    "<|im_system|>system<|im_middle|>{}<|im_end|><|im_user|>user<|im_middle|>{}<|im_end|><|im_assistant|>assistant<|im_middle|>",
                    system_prompt, user_message
                )
            }
            ChatTemplate::None => {
                format!(
                    "System: {}\n\nUser: {}\n\nAssistant:",
                    system_prompt, user_message
                )
            }
        }
    }

    /// Format a continuation turn (not the first message).
    pub fn format_continuation(&self, user_message: &str) -> String {
        match self {
            ChatTemplate::UserAssistant => {
                format!("<|user|>\n{}<|assistant|>\n", user_message)
            }
            ChatTemplate::ChatML => {
                format!(
                    "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n",
                    user_message
                )
            }
            ChatTemplate::Llama2 => {
                format!(" [INST] {} [/INST]", user_message)
            }
            ChatTemplate::MoonshotChatML => {
                format!(
                    "<|im_user|>user<|im_middle|>{}<|im_end|><|im_assistant|>assistant<|im_middle|>",
                    user_message
                )
            }
            ChatTemplate::None => {
                format!("\n\nUser: {}\n\nAssistant:", user_message)
            }
        }
    }

    /// Render a completed assistant turn from history, closing it with the
    /// template's end-of-turn marker so the next `format_continuation` does
    /// not run straight into the assistant text.
    pub fn format_assistant_turn(&self, content: &str) -> String {
        match self {
            // `format_continuation` opens with `<|user|>`, which is also the
            // end-of-turn marker for this family.
            ChatTemplate::UserAssistant => content.to_string(),
            ChatTemplate::ChatML => format!("{content}<|im_end|>\n"),
            ChatTemplate::Llama2 => format!(" {content}</s>"),
            ChatTemplate::MoonshotChatML => format!("{content}<|im_end|>"),
            ChatTemplate::None => content.to_string(),
        }
    }

    /// Patterns that indicate the model is trying to generate a new user turn
    /// (i.e., the response is complete).
    pub fn stop_patterns(&self) -> &[&str] {
        match self {
            ChatTemplate::UserAssistant => &["<|user|>", "<|end|>"],
            ChatTemplate::ChatML => &["<|im_end|>", "<|im_start|>"],
            ChatTemplate::Llama2 => &["[INST]", "</s>"],
            ChatTemplate::MoonshotChatML => &["<|im_end|>", "<|im_user|>"],
            ChatTemplate::None => &["User:", "\nUser:"],
        }
    }
}

// ============================================================================
// Token-id generation
// ============================================================================

/// Reserved [`SamplingParams::grammar`] value selecting the engine's built-in
/// structural-JSON grammar instead of parsing the string as GBNF.
///
/// The OpenAI tools path needs a JSON constraint, but the GBNF implementation
/// cannot express JSON (no quantifiers, negation, or `.`), so the gateway and
/// the direct server both select `GrammarSampler::json` through this marker.
/// It is not valid GBNF, so a real grammar can never collide with it.
pub const JSON_GRAMMAR_SENTINEL: &str = "@json";

/// Per-request sampling and stopping parameters for [`Engine::generate_ids`].
///
/// The caller has already dressed the prompt (chat template, BOS) and encoded
/// it, so this carries no prompt text and no chat template — only what the
/// sampler and the stopping rules need. It is the token-id-only sibling of
/// [`EngineConfig`]'s sampling fields, so a worker forwarding a request can
/// build it without touching the engine's own defaults.
#[derive(Debug, Clone)]
pub struct SamplingParams {
    /// Softmax temperature; `0.0` selects greedy argmax.
    pub temperature: f32,
    /// Top-K cutoff (`0` disabled; `1` is greedy).
    pub top_k: usize,
    /// Top-P (nucleus) cutoff.
    pub top_p: f32,
    /// Frequency penalty (0.0 = none).
    pub frequency_penalty: f32,
    /// Presence penalty (0.0 = none).
    pub presence_penalty: f32,
    /// Repetition penalty (1.0 = none).
    pub repetition_penalty: f32,
    /// Sampler RNG seed (`None` = entropy-seeded).
    pub seed: Option<u64>,
    /// Hard cap on tokens generated in this call.
    pub max_tokens: usize,
    /// Token ids that end generation without being emitted.
    pub stop_token_ids: Vec<u32>,
    /// Optional grammar constraining the sampled tokens: either a GBNF source,
    /// or [`JSON_GRAMMAR_SENTINEL`] for the built-in structural-JSON grammar.
    pub grammar: Option<String>,
}

impl Default for SamplingParams {
    fn default() -> Self {
        // Mirrors the defaults `EngineConfig` feeds into `SamplerConfig`, so a
        // caller that sets only `max_tokens` gets the engine's usual sampling.
        // `sampling_params_default_mirrors_engine_config_sampling_defaults`
        // pins every field that has an `EngineConfig` counterpart; change one
        // without the other and it fails.
        Self {
            temperature: 0.7,
            top_k: 40,
            top_p: 0.95,
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
            repetition_penalty: 1.1,
            seed: None,
            max_tokens: 512,
            stop_token_ids: Vec::new(),
            grammar: None,
        }
    }
}

impl SamplingParams {
    /// Greedy parameters with a `max_tokens` budget: temperature 0, no
    /// penalties, no seed dependence.
    pub fn greedy(max_tokens: usize) -> Self {
        Self {
            temperature: 0.0,
            top_k: 1,
            top_p: 1.0,
            repetition_penalty: 1.0,
            max_tokens,
            ..Self::default()
        }
    }

    /// The [`SamplerConfig`] these parameters describe.
    fn sampler_config(&self) -> SamplerConfig {
        SamplerConfig {
            temperature: self.temperature,
            top_k: self.top_k,
            top_p: self.top_p,
            frequency_penalty: self.frequency_penalty,
            presence_penalty: self.presence_penalty,
            repeat_penalty: self.repetition_penalty,
            seed: self.seed,
            ..SamplerConfig::default()
        }
    }
}

/// Why [`Engine::generate_ids`] stopped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StopReason {
    /// The model emitted its end-of-sequence token.
    EndOfSequence,
    /// The model emitted one of [`SamplingParams::stop_token_ids`].
    StopToken(u32),
    /// The `max_tokens` budget was exhausted.
    MaxTokens,
    /// The per-token callback returned `false`.
    Callback,
    /// A JSON/choice grammar reported the output complete. The direct OpenAI
    /// handler stops on the same condition, so a routed tools request ends
    /// where the direct one does.
    GrammarComplete,
}

impl StopReason {
    /// A short wire-facing reason, matching the server's OpenAI-ish finish
    /// vocabulary (`"stop"` / `"length"`).
    pub fn finish_reason(&self) -> &'static str {
        match self {
            StopReason::EndOfSequence | StopReason::StopToken(_) => "stop",
            StopReason::MaxTokens => "length",
            StopReason::Callback => "cancelled",
            StopReason::GrammarComplete => "stop",
        }
    }
}

/// The per-step stopping policy for [`Engine::decode_step`]: the token ids
/// that end generation, plus the callback that receives each generated id and
/// returns whether to continue.
struct DecodePolicy<'a> {
    stop_token_ids: &'a [u32],
    on_token: &'a mut dyn FnMut(u32) -> bool,
    /// Whether the consumer has gone away; checked before each step and
    /// between prefill chunks, so an abandoned run stops promptly.
    cancelled: &'a dyn Fn() -> bool,
}

// ============================================================================
// Engine
// ============================================================================

/// High-level inference engine that wraps model loading, tokenization, and generation.
///
/// `Engine` is `Send + Sync` safe for the immutable model and config, but the
/// mutable inference context and sampler are created per-call via internal state.
pub struct Engine {
    gguf: Option<GgufFile>,
    model: Box<dyn Model>,
    tokenizer: Tokenizer,
    config: ModelConfig,
    backend: Arc<dyn Backend>,
    sampler_config: SamplerConfig,
    chat_template: ChatTemplate,
    add_bos: bool,
    engine_config: EngineConfig,
    expert_store: Option<Arc<crate::model::streaming::ExpertStore>>,
    /// The cluster TOML's `max_sequences`, when this engine drives a shard
    /// cluster. Carried out of the [`ClusterConfig`](crate::distributed::ClusterConfig)
    /// this load already parsed and validated, so a caller that has to bound
    /// its concurrency by it (the HTTP server) never re-reads the file --
    /// a second read can fail on its own, and failing open there would
    /// silently drop the clamp that keeps shards from evicting a sequence
    /// that is still generating.
    cluster_max_sequences: Option<usize>,
}

/// A dismantled [`Engine`]: see [`Engine::into_parts`].
pub struct EngineParts {
    /// The loaded model, shareable across request workers.
    pub model: Arc<dyn Model>,
    /// The tokenizer built from the checkpoint.
    pub tokenizer: Tokenizer,
    /// The model's configuration, with any context-length override applied.
    pub config: ModelConfig,
    /// The backend the coordinator's own tensor work runs on.
    pub backend: Arc<dyn Backend>,
    /// The chat template detected from the checkpoint's metadata.
    pub chat_template: ChatTemplate,
    /// The streaming expert store, when this load enabled streaming.
    pub expert_store: Option<Arc<crate::model::streaming::ExpertStore>>,
    /// The cluster's per-shard sequence cap, when this engine was loaded
    /// across a shard cluster. `None` for a locally loaded model.
    pub cluster_max_sequences: Option<usize>,
}

/// See `Engine::gguf_tail`.
struct GgufTail {
    chat_template: ChatTemplate,
    add_bos: bool,
    sampler_config: SamplerConfig,
}

/// Auto-pin hottest experts from the usage file, now that the store's
/// layers are registered and the budget floor has been validated. Advisory
/// — `auto_pin` never fails load; it only warns. Shared by the GGUF/MLA and
/// SafeTensors load paths in `Engine::load`, which used to duplicate this
/// block verbatim (simplify).
fn auto_pin_store(store: &Option<Arc<crate::model::streaming::ExpertStore>>) {
    if let Some(store) = store {
        let pinned = store.auto_pin().unwrap_or_else(|e| {
            tracing::warn!("streaming: auto_pin failed: {e}");
            0
        });
        if pinned > 0 {
            tracing::info!("streaming: auto-pinned {pinned} bytes from usage file");
        }
    }
}

/// Whether the build can actually run streaming on the GPU. Streaming's CUDA
/// hybrid tier (spec §3) is only wired for CUDA builds; other GPU backends
/// (Metal/DX12/Vulkan) still require resident experts, so `--gpu --streaming`
/// on those must remain an explicit error rather than silently pre-uploading.
fn gpu_streaming_supported() -> bool {
    cfg!(feature = "cuda")
}

/// Validate the `--gpu --streaming` combination at load, independent of build
/// features so it is unit-testable on a CPU-only box. `cuda_build` is whether
/// the CUDA hybrid tier is compiled in (the real caller passes
/// `gpu_streaming_supported()`).
///
/// Two rejections, both arch-agnostic (they run before the model is opened):
/// 1. Non-CUDA build: GPU streaming's hybrid tier only exists under `cuda`
///    (Metal/DX12/Vulkan still require resident experts), so reject.
/// 2. CUDA build + `--streaming-cache off` (`ViewOnly`): the VRAM LRU cache
///    accounts every entry by its device byte size, but ViewOnly (mmap
///    zero-copy) experts own no device buffer and account as 0 bytes, so the
///    budget never evicts and VRAM grows unbounded. GPU streaming therefore
///    requires the real LRU cache. The CPU streaming path does not touch the
///    VRAM cache, so this is gated on `use_gpu` only (mirroring how ViewOnly
///    already rejects pinning/prefetch in `streaming_config_from_flags`).
fn validate_gpu_streaming(
    use_gpu: bool,
    streaming: Option<&crate::model::streaming::StreamingConfig>,
    cuda_build: bool,
) -> Result<(), EngineError> {
    let Some(streaming) = streaming.filter(|s| s.enabled) else {
        return Ok(());
    };
    if !use_gpu {
        return Ok(());
    }
    if !cuda_build {
        return Err(EngineError::Other(
            "GPU streaming requires the `cuda` feature; drop --streaming, \
             drop the GPU flag, or rebuild with --features cuda"
                .into(),
        ));
    }
    if streaming.cache == crate::model::streaming::CacheMode::ViewOnly {
        return Err(EngineError::Other(
            "GPU streaming requires the LRU cache; drop --streaming-cache off \
             (ViewOnly mmap experts own no device buffer, so the VRAM budget \
             cannot evict them and would grow unbounded)"
                .into(),
        ));
    }
    Ok(())
}

/// Refuse an architecture whose configuration llama-rs can read but whose
/// forward path is not implemented yet.
///
/// `Architecture::uses_mla()` is true for GLM-5.3-Flash because its
/// full-attention layers really are MLA — but only 11 of its 45 layers are
/// full attention, and the other 34 carry KDA linear-attention tensors and
/// nothing the DeepSeek builder knows how to load. Without this the
/// `uses_mla()` arm below would hand the whole stack to
/// `build_deepseek_model`, which would fail deep inside a tensor lookup
/// with a missing-weight error naming a layer, rather than saying plainly
/// that the architecture is not supported.
///
/// The reason text lives on [`Architecture`] because the shard server has
/// to make the same refusal in its own process.
fn reject_unimplemented_forward_path(arch: Architecture) -> Result<(), EngineError> {
    if let Some(reason) = arch.unimplemented_forward_path_reason() {
        return Err(EngineError::Model(
            crate::model::ModelError::UnsupportedArchitecture(reason),
        ));
    }
    Ok(())
}

/// Reject `--gpu --streaming` on a non-MLA architecture. GPU streaming's
/// hybrid tier is only wired for the DeepSeek/MLA route
/// (`DeepSeekGpuInference`). A non-MLA MoE model (Mixtral, Qwen2-MoE, generic
/// Llama-family MoE) dispatches to `select_gpu_model` -> `GpuOnlyInference`,
/// which requires resident experts and would fail per-token once streaming
/// hands it an `ExpertBank::Streamed`. Called at the non-MLA GPU dispatch
/// sites (arch is only known after the loader parses the model, so this can't
/// live in the arch-agnostic top guard).
fn reject_non_mla_gpu_streaming(config: &EngineConfig) -> Result<(), EngineError> {
    if config.use_gpu && config.streaming.as_ref().is_some_and(|s| s.enabled) {
        return Err(EngineError::Other(
            "GPU streaming is only supported for DeepSeek/MLA-family models; \
             drop --streaming or the GPU flag for this architecture, or use CPU"
                .into(),
        ));
    }
    Ok(())
}

/// Reject a DSA top-k override of `0`.
///
/// `0` is not a synonym for "disable DSA" — it means two *different* wrong
/// things depending on the backend, and neither is what a user typing
/// `--dsa-topk 0` could plausibly want:
///
/// - CPU: `seq_len <= top_k` is false at every position, so `select_topk`
///   returns an empty selection, `MlaLayer::attention` runs with `kv_len == 0`
///   and a zero softmax denominator, and every layer's attention output is
///   zeroed — silent garbage generation, no error.
/// - Fused CUDA: `DeepSeekGpuInference::from_model`'s `top_k > 0` guard fails,
///   so no `DsaGpu` is built and the model runs fully dense, silently ignoring
///   the flag.
///
/// Checked here (in `Engine::load`, ahead of any model construction) rather
/// than only at the CLI so the TOML-config route (`Config::dsa_top_k`) and
/// library embedders are covered too: this is the single choke point through
/// which every `set_dsa_top_k` call is reached. Gated on `dsa_enabled` because
/// `--dsa off` already discards the override entirely, so `--dsa off
/// --dsa-topk 0` is genuinely inert rather than wrong.
fn validate_dsa_top_k(dsa_enabled: bool, dsa_top_k: Option<usize>) -> Result<(), EngineError> {
    if dsa_enabled && dsa_top_k == Some(0) {
        return Err(EngineError::Other(
            "--dsa-topk must be at least 1; use `--dsa off` to disable DSA \
             (top-k 0 would select no positions at all, zeroing every \
             attention output on CPU and being ignored outright on the fused \
             GPU path)"
                .into(),
        ));
    }
    Ok(())
}

/// Whether the `deepseek4` compress schedule reads as a well-formed V4
/// schedule: every entry a Uint32-style value in `{0, 4, 128}` (V4's only
/// ratios — dense, CSA, HCA) and at least `block_count` entries long.
///
/// Used only to name the `--distributed` refusal correctly. A resolved-V4
/// file whose schedule is absent is a V4 file; one whose schedule is
/// present but fails this check is not a V4 file — `detect_v41` already
/// ruled out a well-formed V41 schedule, so what remains is a `deepseek4`
/// file with a corrupt schedule, and the refusal says so (naming V4.1 and
/// Plan 3) rather than mislabeling it V4. Element strictness mirrors the
/// loader's `validate_u32_entries` (Uint32 / non-negative Int32 / fitting
/// Uint64; anything else is malformed, never coerced).
fn deepseek4_schedule_reads_as_v4(data: &crate::gguf::GgufData, arch_str: &str) -> bool {
    use crate::gguf::MetadataValue;

    let ratios_key = format!("{arch_str}.attention.compress_ratios");
    let num_layers = match data.get_u32(&format!("{arch_str}.block_count")) {
        Some(n) => n as usize,
        None => return false,
    };
    let Some(raw) = data.metadata.get(&ratios_key) else {
        return false;
    };
    let entries: Vec<u32> = match raw {
        MetadataValue::Array(arr) => {
            let mut out = Vec::with_capacity(arr.values.len());
            for v in &arr.values {
                match v {
                    MetadataValue::Uint32(x) => out.push(*x),
                    MetadataValue::Int32(x) if *x >= 0 => out.push(*x as u32),
                    MetadataValue::Uint64(x) if *x <= u32::MAX as u64 => out.push(*x as u32),
                    _ => return false,
                }
            }
            out
        }
        MetadataValue::Uint32(x) => vec![*x],
        _ => return false,
    };
    entries.len() >= num_layers
        && entries
            .into_iter()
            .take(num_layers)
            .all(|r| r == 0 || r == 4 || r == 128)
}

/// A selected compute backend plus the model that runs on it: the return
/// shape of the `select_*_model` dispatch arms (named so the fallible arms
/// stay under clippy's `type_complexity` threshold).
type SelectedModel = (Arc<dyn Backend>, Box<dyn Model>);

impl Engine {
    /// Load a model and create an inference engine.
    ///
    /// This opens the model file (GGUF or ONNX), loads the tokenizer and model weights,
    /// and selects the appropriate backend (CPU or GPU).
    ///
    /// Format is auto-detected by file extension:
    /// - `.gguf` -- GGUF format (default)
    /// - `.onnx` -- ONNX format (requires `onnx` feature, companion config.json + tokenizer.json)
    pub fn load(config: EngineConfig) -> Result<Self, EngineError> {
        if config.model_path.is_empty() {
            return Err(EngineError::Other("model_path is required".into()));
        }
        if config.kv_cache_type.is_turboquant() && config.distributed_cluster.is_none() {
            // Only distributed shards run TurboQuant attention; the
            // single-node forward always attends over its f32 KV cache.
            tracing::warn!(
                "TurboQuant KV is implemented for distributed shards only; this single-node \
                 run uses an f32 KV cache"
            );
        }

        validate_gpu_streaming(
            config.use_gpu,
            config.streaming.as_ref(),
            gpu_streaming_supported(),
        )?;
        validate_dsa_top_k(config.dsa_enabled, config.dsa_top_k)?;

        let path = std::path::Path::new(&config.model_path);

        // Detect format by extension or directory contents
        // Only the GGUF constructor honours `distributed_cluster`. State that
        // positively: an enumerated list of unsupported formats let `.onnx`
        // through to a single-node load that silently ignored the cluster.
        if config.distributed_cluster.is_some() {
            let p = std::path::Path::new(&config.model_path);
            let is_gguf = p.extension().and_then(|e| e.to_str()) == Some("gguf");
            if !is_gguf {
                return Err(EngineError::Other(format!(
                    "--distributed requires a GGUF checkpoint (.gguf); got {}",
                    p.display()
                )));
            }
        }
        match path.extension().and_then(|e| e.to_str()) {
            #[cfg(feature = "onnx")]
            Some("onnx") => Self::load_onnx(config),
            #[cfg(not(feature = "onnx"))]
            Some("onnx") => Err(EngineError::Other(
                "ONNX support requires the `onnx` feature. Build with: cargo build --features onnx"
                    .into(),
            )),
            Some("safetensors") => Self::load_safetensors(config),
            _ if path.is_dir() && path.join("config.json").exists() => {
                Self::load_safetensors(config)
            }
            _ => Self::load_gguf(config),
        }
    }

    /// Build an engine whose model runs across a cluster.
    ///
    /// The tokenizer and chat template come from the local GGUF exactly as in
    /// the single-node path; only the model differs. With `local_load` the
    /// coordinator's resident footprint is the embedding, final norm and
    /// output projection -- the checkpoint never has to fit here. Without it
    /// the legacy `setup` path streams every tensor from this node, which
    /// works for dense models that fit and nothing else.
    ///
    /// Requires a multi-thread tokio runtime on the calling thread:
    /// `DistributedModel::forward` bridges into async with `block_in_place`,
    /// and so does cluster setup here.
    #[cfg(feature = "distributed")]
    fn load_distributed(
        config: EngineConfig,
        gguf: GgufFile,
        tokenizer: Tokenizer,
        cluster_path: &str,
    ) -> Result<Self, EngineError> {
        let shown = crate::cluster_spec::redact_cluster_spec(cluster_path);
        let cluster = crate::distributed::ClusterConfig::from_spec(cluster_path)
            .map_err(|e| EngineError::Other(format!("cluster config {shown}: {e}")))?;
        Self::load_distributed_parsed(config, gguf, tokenizer, &shown, cluster)
    }

    /// [`Self::load_distributed`] for a cluster spec already parsed (and
    /// validated) as `cluster`; `shown` names it in errors -- already
    /// redacted by the caller (the one place that decides what is shown).
    #[cfg(feature = "distributed")]
    fn load_distributed_parsed(
        config: EngineConfig,
        gguf: GgufFile,
        tokenizer: Tokenizer,
        shown: &str,
        mut cluster: crate::distributed::ClusterConfig,
    ) -> Result<Self, EngineError> {
        use crate::distributed::Coordinator;

        // The TOML's `model_path` is where the SHARDS find the checkpoint; the
        // CLI argument is the coordinator's copy. They are usually the same
        // path on every node, so an empty TOML value falls back to the
        // argument -- but a TOML value is never overwritten, because it is
        // the only place a different shard-side location can be named.
        // The coordinator always opens its own copy.
        cluster.coordinator_model_path = config.model_path.clone();
        if cluster.model_path.is_empty() {
            cluster.model_path = config.model_path.clone();
        } else if cluster.model_path != config.model_path {
            tracing::info!(
                "shards will open {} while this node opens {}",
                cluster.model_path,
                config.model_path
            );
        }
        if cluster.shards.is_empty() && !cluster.discovers_shards() {
            // Only an expert-parallel cluster validates without pipeline
            // stages, and those are V41-only (V41 never reaches this
            // pipeline entry). Anything else arriving here named expert
            // workers for a model that has no expert-parallel path.
            debug_assert!(
                !cluster.expert_workers.is_empty(),
                "validate() guarantees a shard-less cluster is an expert-mode one"
            );
            let arch_note = gguf
                .data
                .get_string("general.architecture")
                .map_or("this checkpoint".to_string(), |a| {
                    format!("architecture '{a}'")
                });
            return Err(EngineError::Other(format!(
                "cluster config {shown}: no [[shards]] pipeline stages, but \
                 {arch_note} has no expert-parallel path (expert_workers are \
                 DeepSeek-V4.1 only); add pipeline stages or drop the expert workers"
            )));
        }
        // `use_gpu` in the TOML governs the SHARDS and is left alone: the
        // coordinator's --gpu says nothing about what the worker nodes have.
        if let Some(n) = config.max_context_len {
            cluster.max_seq_len = n;
        }
        // The CLI's DSA and streaming flags reach the shards, or they are
        // parsed, validated and silently dropped -- `--dsa off` exists to
        // isolate DSA bugs and was a no-op here.
        // CLI flags override the TOML only when the operator actually set
        // them; the defaults (`--dsa on`, no top-k) must not clobber a TOML
        // that says otherwise.
        if !config.dsa_enabled {
            cluster.dsa_enabled = false;
        }
        if let Some(k) = config.dsa_top_k {
            cluster.dsa_top_k = k as u32;
        }
        if let Some(st) = &config.streaming
            && st.enabled
        {
            cluster.streaming = true;
            if let Some(b) = st.budget_bytes {
                cluster.streaming_budget_bytes = b;
            }
            cluster.streaming_config = Some(st.clone());
        }
        if config.kv_cache_type != crate::model::KVCacheType::F32 {
            // Quantized KV is honoured on the CPU dense shard path (Req 1.3);
            // the shard validates its own backend support at Configure and
            // refuses loudly if it cannot (e.g. a GPU shard). Surface the
            // chosen type to the cluster config so every shard is told, in the
            // cluster's string vocabulary.
            cluster.kv_cache_type = match config.kv_cache_type {
                crate::model::KVCacheType::F32 => "f32".to_string(),
                crate::model::KVCacheType::TurboQuantMSE { bits } => format!("tq{bits}"),
                crate::model::KVCacheType::TurboQuantProd { bits } => format!("tq{bits}-qjl"),
            };
        }
        if config.use_mtp {
            tracing::warn!(
                "--mtp is not available on the distributed path; decoding one token \
                 at a time"
            );
        }

        let handle = crate::distributed::multi_thread_runtime().ok_or_else(|| {
            EngineError::Other("distributed inference requires a multi-thread tokio runtime".into())
        })?;
        let coordinator = Coordinator::new(cluster.clone());
        let model = tokio::task::block_in_place(|| {
            handle.block_on(async {
                if cluster.local_load {
                    coordinator.setup_local().await
                } else {
                    coordinator.setup().await
                }
            })
        })
        .map_err(|e| EngineError::Other(format!("cluster setup failed: {e}")))?;

        let model_config = model.config().clone();
        tracing::info!(
            "distributed model: {} layers across {} shards ({} load)",
            model_config.num_layers,
            model.num_shards(),
            if cluster.local_load {
                "local"
            } else {
                "streamed"
            }
        );

        // The coordinator's own compute is the LM head matvec and the final
        // norm; `--gpu` applies to it like anywhere else.
        let backend: Arc<dyn Backend> = if config.use_gpu {
            Self::coordinator_gpu_backend()
        } else {
            Arc::new(crate::backend::cpu::CpuBackend::new())
        };
        let tail = Self::gguf_tail(&gguf, &tokenizer, &config);
        Ok(Self {
            gguf: Some(gguf),
            model: Box::new(model),
            tokenizer,
            config: model_config,
            backend,
            sampler_config: tail.sampler_config,
            chat_template: tail.chat_template,
            add_bos: tail.add_bos,
            engine_config: config,
            expert_store: None,
            cluster_max_sequences: Some(cluster.max_sequences),
        })
    }

    /// A GPU backend for the coordinator when one is compiled in and usable,
    /// else CPU with a note -- never silently.
    #[cfg(feature = "distributed")]
    fn coordinator_gpu_backend() -> Arc<dyn Backend> {
        #[cfg(feature = "cuda")]
        {
            match crate::backend::cuda::CudaBackend::new() {
                Ok(b) => return Arc::new(b),
                Err(e) => tracing::warn!(
                    "--gpu requested but CUDA unavailable on the coordinator ({e}); using CPU"
                ),
            }
        }
        #[cfg(not(feature = "cuda"))]
        tracing::warn!("--gpu requested but this build has no GPU backend; coordinator uses CPU");
        Arc::new(crate::backend::cpu::CpuBackend::new())
    }

    /// The parts of an engine that come from the GGUF and the request rather
    /// than from the model: chat template, BOS policy, sampler settings.
    /// Shared by every GGUF-backed constructor so they cannot drift.
    fn gguf_tail(gguf: &GgufFile, tokenizer: &Tokenizer, config: &EngineConfig) -> GgufTail {
        let chat_template = ChatTemplate::detect(gguf);
        // The tokenizer's single BOS policy (it already reads the GGUF's
        // `add_bos_token` key).
        let add_bos = tokenizer.default_add_bos();
        let sampler_config = SamplerConfig {
            temperature: config.temperature,
            top_k: config.top_k,
            top_p: config.top_p,
            repeat_penalty: config.repeat_penalty,
            seed: config.seed,
            ..Default::default()
        };
        GgufTail {
            chat_template,
            add_bos,
            sampler_config,
        }
    }

    #[cfg(not(feature = "distributed"))]
    fn load_distributed(
        _config: EngineConfig,
        _gguf: GgufFile,
        _tokenizer: Tokenizer,
        cluster_path: &str,
    ) -> Result<Self, EngineError> {
        let shown = crate::cluster_spec::redact_cluster_spec(cluster_path);
        Err(EngineError::Other(format!(
            "--distributed {shown} requires a build with --features distributed"
        )))
    }

    /// Qwen4exp + `--distributed`: `local_load = true` takes the local-load
    /// pipeline (its only sharded mode); anything else keeps the refusal,
    /// because the streamed `LoadLayers` path cannot carry its layers.
    #[cfg(feature = "distributed")]
    fn load_qwen4exp_distributed_or_refuse(
        config: EngineConfig,
        gguf: GgufFile,
        tokenizer: Tokenizer,
        cluster_path: &str,
    ) -> Result<Self, EngineError> {
        let shown = crate::cluster_spec::redact_cluster_spec(cluster_path);
        use crate::distributed::ClusterConfig;

        let cluster = ClusterConfig::from_spec(cluster_path)
            .map_err(|e| EngineError::Other(format!("cluster config {shown}: {e}")))?;
        if !cluster.local_load {
            return Err(Self::qwen4exp_distributed_refusal());
        }
        // Parsed once: handed on rather than read and validated again.
        Self::load_distributed_parsed(config, gguf, tokenizer, &shown, cluster)
    }

    /// Qwen4exp + `--distributed` without the feature: there is no
    /// local-load pipeline to take, so the refusal stands.
    #[cfg(not(feature = "distributed"))]
    fn load_qwen4exp_distributed_or_refuse(
        _config: EngineConfig,
        _gguf: GgufFile,
        _tokenizer: Tokenizer,
        _cluster_path: &str,
    ) -> Result<Self, EngineError> {
        Err(Self::qwen4exp_distributed_refusal())
    }

    /// The qwen4exp distributed refusal, worded once so the engine arm and
    /// the shard's own gate cannot drift apart.
    fn qwen4exp_distributed_refusal() -> EngineError {
        EngineError::Model(crate::model::ModelError::UnsupportedArchitecture(
            crate::model::qwen4exp::QWEN4EXP_DISTRIBUTED_UNSUPPORTED.to_string(),
        ))
    }

    /// The Plan-1 V41 distributed refusal, worded once so the pipeline arm
    /// and the expert-parallel fallback cannot drift apart.
    fn v41_distributed_refusal() -> EngineError {
        EngineError::Model(crate::model::ModelError::UnsupportedArchitecture(
            crate::model::V41_DISTRIBUTED_UNSUPPORTED.to_string(),
        ))
    }

    /// V41 + `--distributed`: expert-parallel iff the cluster names expert
    /// workers, otherwise the Plan-1 refusal (pipeline layer sharding stays
    /// refused; a cluster with neither mode has no V41 path either).
    #[cfg(feature = "distributed")]
    fn load_v41_distributed_or_refuse(
        config: EngineConfig,
        gguf: GgufFile,
        tokenizer: Tokenizer,
        cluster_path: &str,
    ) -> Result<Self, EngineError> {
        let shown = crate::cluster_spec::redact_cluster_spec(cluster_path);
        use crate::distributed::ClusterConfig;

        let cluster = ClusterConfig::from_spec(cluster_path)
            .map_err(|e| EngineError::Other(format!("cluster config {shown}: {e}")))?;
        if cluster.expert_workers.is_empty() {
            return Err(Self::v41_distributed_refusal());
        }
        Self::load_v41_expert_parallel(config, gguf, tokenizer, cluster, &shown)
    }

    /// V41 + `--distributed` without the feature: the refusal stands —
    /// there is no expert-parallel branch to take.
    #[cfg(not(feature = "distributed"))]
    fn load_v41_distributed_or_refuse(
        _config: EngineConfig,
        _gguf: GgufFile,
        _tokenizer: Tokenizer,
        _cluster_path: &str,
    ) -> Result<Self, EngineError> {
        Err(Self::v41_distributed_refusal())
    }

    /// Load a V41 model with Plan-3 expert-parallel MoE: the coordinator
    /// runs the full non-expert path plus its own expert range locally and
    /// fans the remaining ranges out to the cluster's expert workers.
    ///
    /// Fail-fast order (all loud at load, before any forward): partition
    /// math against the checkpoint's expert count, wiring constraints
    /// (`--gpu`, streaming, nonzero local start), worker handshake, then
    /// the local model build. A worker that never answers, reports the
    /// wrong range/version, or holds a different checkpoint aborts the
    /// load — never a partial cluster.
    ///
    /// Requires a multi-thread tokio runtime on the calling thread: worker
    /// connects and every sharded forward bridge into async with
    /// `block_in_place`, exactly like the pipeline path.
    #[cfg(feature = "distributed")]
    fn load_v41_expert_parallel(
        config: EngineConfig,
        gguf: GgufFile,
        tokenizer: Tokenizer,
        cluster: crate::distributed::ClusterConfig,
        // The spec as errors name it: already redacted by the caller.
        shown: &str,
    ) -> Result<Self, EngineError> {
        use crate::distributed::expert::{connect_expert_workers, expert_dispatch_timeout};

        // Expert count from the loaded checkpoint, not a constant: the
        // partition must tile THIS file's experts (384 on the released
        // V41). Read before the (expensive) weight load so a mis-tiled
        // cluster fails without opening the weights.
        let arch_key = gguf
            .data
            .get_string("general.architecture")
            .unwrap_or("deepseek4");
        let expert_count_key = format!("{arch_key}.expert_count");
        let n_experts = gguf.data.get_u32(&expert_count_key).unwrap_or(0) as usize;
        if n_experts == 0 {
            return Err(EngineError::Other(format!(
                "cluster config {shown}: V41 expert-parallel needs a nonzero \
                 {expert_count_key} in {}; the coordinator cannot validate the \
                 expert partition without it",
                config.model_path
            )));
        }
        cluster
            .validate_expert_partition(n_experts)
            .map_err(|e| EngineError::Other(format!("cluster config {shown}: {e}")))?;

        let (local_start, local_end) = cluster.local_experts;
        if local_start != 0 {
            return Err(EngineError::Other(format!(
                "cluster config {shown}: local_experts {local_start}..{local_end} \
                 must start at 0 in Plan 3 (the sharded executor indexes local \
                 experts by global id); tile the workers above the low range"
            )));
        }
        if config.use_gpu {
            return Err(EngineError::Other(
                "--gpu has no expert-parallel path in Plan 3: V41 distributed \
                 inference is CPU-only (attention, router and both expert legs \
                 run on CPU); drop --gpu for this run"
                    .into(),
            ));
        }
        if config.streaming.as_ref().is_some_and(|s| s.enabled) {
            return Err(EngineError::Other(format!(
                "cluster config {shown}: --streaming and expert-parallel both \
                 own the coordinator's expert weights; Plan 3 needs the local \
                 range resident, so drop --streaming for this run"
            )));
        }

        let handle = crate::distributed::multi_thread_runtime().ok_or_else(|| {
            EngineError::Other("distributed inference requires a multi-thread tokio runtime".into())
        })?;
        let remotes =
            tokio::task::block_in_place(|| handle.block_on(connect_expert_workers(&cluster)))
                .map_err(|e| EngineError::Other(format!("expert worker connect failed: {e}")))?;

        tracing::info!(
            "Loading V41 model weights (coordinator holds all non-expert weights + local experts {local_start}..{local_end}; fused tensors never resident)..."
        );
        let mut loader = ModelLoader::load(&config.model_path)?;
        // This path builds a RESIDENT local CPU model whose MLA cache is sized
        // from `max_seq_len`, so it needs the same bound as the single-node
        // paths. `--gpu` is rejected above, hence `use_gpu: false`.
        clamp_context_len(&mut loader, config.max_context_len, false)?;
        let model_config = loader.config().clone();
        for remote in &remotes {
            if remote.num_layers() as usize != model_config.num_layers {
                return Err(EngineError::Other(format!(
                    "expert worker '{}' serves {} layers but the coordinator's model \
                     has {}; the worker loaded a different checkpoint",
                    remote.name(),
                    remote.num_layers(),
                    model_config.num_layers
                )));
            }
        }
        let (backend, model) = Self::build_v41_coordinator_cpu_model(
            &loader,
            &model_config,
            local_start..local_end,
            remotes,
            expert_dispatch_timeout(&cluster),
        )?;

        let tail = Self::gguf_tail(&gguf, &tokenizer, &config);
        tracing::info!("Engine ready (V41 expert-parallel)");
        Ok(Self {
            gguf: Some(gguf),
            model: Box::new(model),
            tokenizer,
            config: model_config,
            backend,
            sampler_config: tail.sampler_config,
            chat_template: tail.chat_template,
            add_bos: tail.add_bos,
            engine_config: config,
            expert_store: None,
            cluster_max_sequences: None,
        })
    }

    /// Load from a GGUF model file (existing path).
    fn load_gguf(mut config: EngineConfig) -> Result<Self, EngineError> {
        tracing::info!("Loading GGUF model from: {}", config.model_path);

        // Load GGUF file
        let gguf = GgufFile::open(&config.model_path)?;

        // Load tokenizer
        tracing::info!("Loading tokenizer...");
        let tokenizer = if let Some(ref tok_path) = config.tokenizer_path {
            // User-specified tokenizer (could be a tokenizer.json or a GGUF file)
            if tok_path.ends_with(".json") {
                Tokenizer::from_hf_json(tok_path)?
            } else {
                let tok_gguf = GgufFile::open(tok_path)?;
                Tokenizer::from_gguf(&tok_gguf)?
            }
        } else {
            Tokenizer::from_gguf(&gguf)?
        };
        tracing::info!("Vocabulary size: {}", tokenizer.vocab_size);

        // Before the distributed fork, not after: `load_distributed` never
        // reaches the `ModelLoader` guard below, and each shard would
        // instead discover the unsupported architecture as a missing tensor
        // deep inside its own process, reported back across gRPC as an
        // internal error naming a layer. The shard checks again on its own
        // (a shard can be driven by any coordinator), but the coordinator
        // holds the file here and can say plainly what is wrong.
        if let Some(arch_str) = gguf.data.get_string("general.architecture") {
            reject_unimplemented_forward_path(Architecture::from_gguf_str(arch_str))?;
        }

        if let Some(cluster_path) = config.distributed_cluster.clone() {
            // V4 runs locally but has no pipeline-parallel sharding yet;
            // the shards refuse it too, but the coordinator holds the file
            // here and can say plainly what is wrong.
            // Loan term: lift (here and in the shard's own refusal) once
            // a sharded V4 forward exists; until then both refusals stay.
            if let Some(arch_str) = gguf.data.get_string("general.architecture") {
                // V4.1 reuses the `deepseek4` arch string: resolve via the
                // same promotion helper the loader uses (R5), so the
                // refusal names the right model and the two sites cannot
                // drift. NB: the raw `arch_str` is passed —
                // `general.architecture` is lowercase by convention.
                match crate::model::resolve_deepseek4_arch(&gguf.data, arch_str) {
                    Architecture::DeepSeekV41 => {
                        // Plan 3: a cluster naming expert workers takes the
                        // expert-parallel branch; anything else (pipeline
                        // shards, or neither) keeps the Plan-1 refusal.
                        return Self::load_v41_distributed_or_refuse(
                            config,
                            gguf,
                            tokenizer,
                            &cluster_path,
                        );
                    }
                    Architecture::DeepSeekV4 => {
                        // Three states: no schedule key at all, or a
                        // well-formed V4 schedule, is a V4 file; a present
                        // but unreadable schedule is a `deepseek4`-family
                        // file whose V4.1 schedule is corrupt — name that
                        // (V4.1, Plan 3), not V4.
                        let ratios_key = format!("{arch_str}.attention.compress_ratios");
                        if gguf.data.metadata.contains_key(&ratios_key)
                            && !deepseek4_schedule_reads_as_v4(&gguf.data, arch_str)
                        {
                            return Err(EngineError::Model(
                                crate::model::ModelError::UnsupportedArchitecture(
                                    "DeepSeek-V4.1 schedule present but unreadable \
                                     (deepseek4 family, V4.1 schedule corrupt — see Plan 3)"
                                        .to_string(),
                                ),
                            ));
                        }
                        return Err(EngineError::Model(
                            crate::model::ModelError::UnsupportedArchitecture(
                                crate::model::deepseek_v4::V4_DISTRIBUTED_UNSUPPORTED.to_string(),
                            ),
                        ));
                    }
                    // qwen4exp's layers are only reachable through
                    // `local_load` (its own layer type, its own range
                    // forward, no MoE or QK-norm on the streamed wire).
                    // Refuse before any cluster setup unless the cluster says
                    // `local_load = true`; the streamed path would otherwise
                    // distribute layers the shards themselves refuse.
                    Architecture::Qwen4Exp => {
                        return Self::load_qwen4exp_distributed_or_refuse(
                            config,
                            gguf,
                            tokenizer,
                            &cluster_path,
                        );
                    }
                    _ => {}
                }
            }
            return Self::load_distributed(config, gguf, tokenizer, &cluster_path);
        }

        // Load model weights
        tracing::info!("Loading model weights...");
        let mut loader = ModelLoader::load(&config.model_path)?;
        if let Some(streaming_cfg) = config.streaming.clone()
            && streaming_cfg.enabled
        {
            loader.set_streaming(streaming_cfg);
            // Read back rather than trusting the request. The SafeTensors
            // loader turns streaming off for an FP8 checkpoint, whose
            // block-scale companions `TensorSpec` cannot address. Logging
            // beforehand announced streaming that never happened, and
            // leaving `config.streaming` set made every later consumer act
            // on a request the loader had already declined -- most visibly
            // `reject_non_mla_gpu_streaming`, which refused a non-MLA FP8
            // MoE under `--gpu --streaming` even though the eager path it
            // had just fallen back to would have worked, and the VRAM
            // budget, which sized a cache for a store that is now None.
            let effective = loader.streaming_config().clone();
            if effective.enabled {
                tracing::info!(
                    "Weight streaming enabled: budget={:?} io_threads={} cache={:?}",
                    effective.budget_bytes,
                    effective.io_threads,
                    effective.cache,
                );
            }
            config.streaming = Some(effective);
        }
        // Bound the context before the config is cloned; see clamp_context_len.
        clamp_context_len(&mut loader, config.max_context_len, config.use_gpu)?;
        let expert_store = loader.expert_store();
        let model_config = loader.config().clone();
        tracing::info!(
            "Model: {} layers, {} heads, {} hidden dim, {} ctx",
            model_config.num_layers,
            model_config.num_heads,
            model_config.hidden_size,
            model_config.max_seq_len,
        );

        let arch = loader.architecture();
        // M5: a `deepseek4` file promotes to V4.1 in the loader when its
        // schedule contains 1/2. Say so at promotion time, naming the
        // file and the rule.
        if arch == Architecture::DeepSeekV41 {
            tracing::warn!(
                "{}: schedule contains 1/2 → loading as DeepSeek-V4.1 (CPU forward, engram stubbed)",
                config.model_path
            );
        }
        // Before any dispatch: an architecture we can configure but cannot
        // run must be refused here, not discovered as a missing tensor.
        reject_unimplemented_forward_path(arch)?;

        let (backend, model): (Arc<dyn Backend>, Box<dyn Model>) = if arch.is_encoder_only() {
            tracing::info!("Detected encoder-only architecture: {:?}", arch);
            let bert_model = loader.build_bert_model()?;
            (
                Arc::new(crate::backend::cpu::CpuBackend::new()),
                Box::new(bert_model),
            )
        } else if arch == Architecture::GlmMoeDsa {
            let ds_model = crate::model::glm::build_glm_model(&loader)?;
            let rebuild = || Ok(crate::model::glm::build_glm_model(&loader)?);
            Self::select_deepseek_model(
                ds_model,
                &model_config,
                &config,
                expert_store.as_ref(),
                &rebuild,
            )?
        } else if arch == Architecture::DeepSeekV41 {
            Self::select_v41_model(&loader, &model_config, &config)?
        } else if arch == Architecture::DeepSeekV4 {
            let v4_model = crate::model::deepseek_v4::build_deepseek_v4_model(&loader)?;
            Self::select_v4_model(v4_model, &model_config, &config, expert_store.as_ref())
        } else if arch == Architecture::Qwen4Exp {
            Self::select_qwen4exp_model(&loader, &model_config, &config)?
        } else if arch.uses_mla() {
            let ds_model = crate::model::deepseek::build_deepseek_model(&loader)?;
            let rebuild = || Ok(crate::model::deepseek::build_deepseek_model(&loader)?);
            Self::select_deepseek_model(
                ds_model,
                &model_config,
                &config,
                expert_store.as_ref(),
                &rebuild,
            )?
        } else {
            reject_non_mla_gpu_streaming(&config)?;
            let concrete_model = loader.build_model_ref()?;

            // When CUDA is available we try to create a GpuModelWrapper first.
            // This runs the entire forward pass on GPU with pre-allocated scratch
            // buffers, eliminating ~770 host↔device transfers per token that the
            // standard Backend-trait path incurs.  If GPU-only init fails we
            // fall back to the regular CudaBackend (per-op transfers) or CPU.
            if config.use_gpu {
                let rebuild = || Ok(loader.build_model_ref()?);
                Self::select_gpu_model(concrete_model, &model_config, &config, &rebuild)?
            } else {
                (
                    Arc::new(crate::backend::cpu::CpuBackend::new()),
                    Box::new(concrete_model),
                )
            }
        };

        // Auto-pin hottest experts from the usage file, now that the store's
        // layers are registered and the budget floor has been validated
        // (inside `build_model`/`build_deepseek_model` above).
        auto_pin_store(&expert_store);

        // Detect chat template
        let tail = Self::gguf_tail(&gguf, &tokenizer, &config);
        tracing::info!("Chat template: {:?}", tail.chat_template);
        tracing::info!("Engine ready");

        Ok(Self {
            gguf: Some(gguf),
            model,
            tokenizer,
            config: model_config,
            backend,
            sampler_config: tail.sampler_config,
            chat_template: tail.chat_template,
            add_bos: tail.add_bos,
            engine_config: config,
            expert_store,
            cluster_max_sequences: None,
        })
    }

    /// Load from a HuggingFace SafeTensors model directory.
    ///
    /// Expects a directory containing `config.json`, `tokenizer.json`, and one
    /// or more `.safetensors` weight files.  Also accepts a path pointing to a
    /// specific `.safetensors` file, in which case the parent directory is used.
    fn load_safetensors(mut config: EngineConfig) -> Result<Self, EngineError> {
        tracing::info!("Loading SafeTensors model from: {}", config.model_path);

        let path = std::path::Path::new(&config.model_path);
        let dir = if path.is_dir() {
            path
        } else {
            path.parent().unwrap_or(std::path::Path::new("."))
        };

        // Load tokenizer
        tracing::info!("Loading tokenizer...");
        let mut tokenizer = if let Some(ref tok_path) = config.tokenizer_path {
            // User-specified tokenizer
            if tok_path.ends_with(".json") {
                Tokenizer::from_hf_json(tok_path)?
            } else {
                let tok_gguf = GgufFile::open(tok_path)?;
                Tokenizer::from_gguf(&tok_gguf)?
            }
        } else {
            // Look for tokenizer.json (HF fast) or tiktoken.model (Moonshot)
            // in the model directory.
            let tok_path = dir.join("tokenizer.json");
            let tiktoken_path = dir.join("tiktoken.model");
            if tok_path.exists() {
                tracing::info!("Using tokenizer.json from: {}", tok_path.display());
                Tokenizer::from_hf_json(&tok_path)?
            } else if tiktoken_path.exists() {
                tracing::info!("Using tiktoken.model from: {}", tiktoken_path.display());
                Tokenizer::from_tiktoken(&tiktoken_path)?
            } else {
                return Err(EngineError::Other(format!(
                    "No tokenizer.json or tiktoken.model found in {}. Use --tokenizer to specify one.",
                    dir.display()
                )));
            }
        };
        // generation_config.json's eos_token_id overrides the tokenizer's:
        // instruct models often stop on a turn marker (e.g. Moonlight stops
        // on <|im_end|>, not [EOS]) and never emit the tokenizer EOS.
        {
            let gen_config_path = dir.join("generation_config.json");
            if let Ok(gen_str) = std::fs::read_to_string(&gen_config_path)
                && let Ok(gen_cfg) = serde_json::from_str::<serde_json::Value>(&gen_str)
                && let Some(eos) = gen_cfg.get("eos_token_id")
            {
                apply_generation_eos(&mut tokenizer, eos);
            }
        }
        if tokenizer.special_tokens.eos().is_none() {
            tracing::warn!(
                "the tokenizer and generation_config.json name no EOS token; generation \
                 only stops at max_tokens or a stop pattern"
            );
        }

        tracing::info!("Vocabulary size: {}", tokenizer.vocab_size);

        // Load model weights from SafeTensors
        tracing::info!("Loading model weights...");
        let mut loader = SafeTensorsLoader::load(path)?;
        if let Some(streaming_cfg) = config.streaming.clone()
            && streaming_cfg.enabled
        {
            loader.set_streaming(streaming_cfg)?;
            // Read back rather than trusting the request. The SafeTensors
            // loader turns streaming off for an FP8 checkpoint, whose
            // block-scale companions `TensorSpec` cannot address. Logging
            // beforehand announced streaming that never happened, and
            // leaving `config.streaming` set made every later consumer act
            // on a request the loader had already declined -- most visibly
            // `reject_non_mla_gpu_streaming`, which refused a non-MLA FP8
            // MoE under `--gpu --streaming` even though the eager path it
            // had just fallen back to would have worked, and the VRAM
            // budget, which sized a cache for a store that is now None.
            let effective = loader.streaming_config().clone();
            if effective.enabled {
                tracing::info!(
                    "Weight streaming enabled: budget={:?} io_threads={} cache={:?}",
                    effective.budget_bytes,
                    effective.io_threads,
                    effective.cache,
                );
            }
            config.streaming = Some(effective);
        }

        // Bound the context before the config is cloned; see clamp_context_len.
        clamp_context_len(&mut loader, config.max_context_len, config.use_gpu)?;

        let expert_store = loader.expert_store();
        let model_config = loader.config().clone();
        let architecture = loader.architecture();

        tracing::info!(
            "Model: {} layers, {} heads, {} hidden dim, {} ctx, arch={:?}",
            model_config.num_layers,
            model_config.num_heads,
            model_config.hidden_size,
            model_config.max_seq_len,
            architecture,
        );

        // Build model using the shared format-independent builder.
        // MLA architectures (DeepSeek V2/V3, Kimi K2, GLM-5.2) have their own
        // model type with a compressed-shape KV cache; everything else goes
        // through the LLaMA-shaped builder. The free-function builders
        // (`build_deepseek_model`/`build_glm_model`) validate the streaming
        // budget floor themselves (they bypass `ModelLoader::build_model`'s
        // wrapper), so the per-arm dispatch below does not duplicate that check.
        // GLM currently delegates to `build_deepseek_model`; its dedicated arm
        // is the seam where the DSA forward path diverges (milestone 6b).
        reject_unimplemented_forward_path(architecture)?;
        let (backend, model): (Arc<dyn Backend>, Box<dyn Model>) =
            if architecture == Architecture::GlmMoeDsa {
                let ds_model = crate::model::glm::build_glm_model(&loader)?;
                let rebuild = || Ok(crate::model::glm::build_glm_model(&loader)?);
                Self::select_deepseek_model(
                    ds_model,
                    &model_config,
                    &config,
                    expert_store.as_ref(),
                    &rebuild,
                )?
            } else if architecture == Architecture::DeepSeekV41 {
                Self::select_v41_model(&loader, &model_config, &config)?
            } else if architecture == Architecture::DeepSeekV4 {
                // GGUF-only for now (the SafeTensors side carries no V4
                // fields); the builder says exactly what is missing.
                // Loan term: lift once the SafeTensors loader carries the
                // V4 fields; until then the builder error is the contract.
                let v4_model = crate::model::deepseek_v4::build_deepseek_v4_model(&loader)?;
                Self::select_v4_model(v4_model, &model_config, &config, expert_store.as_ref())
            } else if architecture == Architecture::Qwen4Exp {
                Self::select_qwen4exp_model(&loader, &model_config, &config)?
            } else if architecture.uses_mla() {
                let ds_model = crate::model::deepseek::build_deepseek_model(&loader)?;
                let rebuild = || Ok(crate::model::deepseek::build_deepseek_model(&loader)?);
                Self::select_deepseek_model(
                    ds_model,
                    &model_config,
                    &config,
                    expert_store.as_ref(),
                    &rebuild,
                )?
            } else {
                reject_non_mla_gpu_streaming(&config)?;
                let concrete_model = build_llama_model(&loader)?;
                // `build_llama_model` is the same free function `ModelLoader::build_model`
                // delegates to for GGUF, but its budget-floor check lives in that
                // wrapper, not in the free function -- so the SafeTensors path (which
                // calls the free function directly) must validate it here itself.
                if let Some(store) = &expert_store {
                    store
                        .validate_budget(model_config.num_experts_per_token)
                        .map_err(crate::model::ModelError::ConfigError)?;
                }
                if config.use_gpu {
                    let rebuild = || Ok(build_llama_model(&loader)?);
                    Self::select_gpu_model(concrete_model, &model_config, &config, &rebuild)?
                } else {
                    (
                        Arc::new(crate::backend::cpu::CpuBackend::new()),
                        Box::new(concrete_model),
                    )
                }
            };

        // Auto-pin hottest experts from the usage file, now that the store's
        // layers are registered and the budget floor has been validated
        // above (or inside `build_deepseek_model` for MLA architectures).
        auto_pin_store(&expert_store);

        // Detect chat template from tokenizer_config.json, then fall back
        // to model-type heuristic.
        let chat_template = {
            let tc_path = dir.join("tokenizer_config.json");
            ChatTemplate::from_tokenizer_config(&tc_path)
        }
        .unwrap_or_else(|| {
            // Read model_type from config.json for fallback detection
            let config_path = dir.join("config.json");
            let model_type = std::fs::read_to_string(&config_path).ok().and_then(|s| {
                let v: serde_json::Value = serde_json::from_str(&s).ok()?;
                v.get("model_type")?.as_str().map(|s| s.to_string())
            });
            ChatTemplate::detect_from_model_type(model_type.as_deref())
        });
        tracing::info!("Chat template: {:?}", chat_template);

        // For HF models, default to adding BOS
        // The tokenizer's own policy (stated `add_bos_token`, a BOS-leading
        // template, the family default), as for GGUF.
        let add_bos = tokenizer.default_add_bos();

        let sampler_config = SamplerConfig {
            temperature: config.temperature,
            top_k: config.top_k,
            top_p: config.top_p,
            repeat_penalty: config.repeat_penalty,
            seed: config.seed,
            ..Default::default()
        };

        tracing::info!("Engine ready (SafeTensors)");

        Ok(Self {
            gguf: None,
            model,
            tokenizer,
            config: model_config,
            backend,
            sampler_config,
            chat_template,
            add_bos,
            engine_config: config,
            expert_store,
            cluster_max_sequences: None,
        })
    }

    /// Load from an ONNX model file with companion config.json and tokenizer.json.
    #[cfg(feature = "onnx")]
    fn load_onnx(config: EngineConfig) -> Result<Self, EngineError> {
        use crate::onnx::OnnxModelLoader;

        tracing::info!("Loading ONNX model from: {}", config.model_path);

        let model_dir = std::path::Path::new(&config.model_path)
            .parent()
            .unwrap_or(std::path::Path::new("."));

        // Load model via ONNX loader
        let loader = OnnxModelLoader::load(&config.model_path)
            .map_err(|e| EngineError::Other(format!("ONNX load error: {}", e)))?;
        let model_config = loader.config().clone();
        let hf_config = loader.hf_config().clone();

        tracing::info!(
            "Model: {} layers, {} heads, {} hidden dim, {} ctx",
            model_config.num_layers,
            model_config.num_heads,
            model_config.hidden_size,
            model_config.max_seq_len,
        );

        let concrete_model = loader
            .build_model()
            .map_err(|e| EngineError::Other(format!("ONNX model build error: {}", e)))?;

        // Load tokenizer
        tracing::info!("Loading tokenizer...");
        let tokenizer = if let Some(ref tok_path) = config.tokenizer_path {
            if tok_path.ends_with(".json") {
                Tokenizer::from_hf_json(tok_path)?
            } else {
                let tok_gguf = GgufFile::open(tok_path)?;
                Tokenizer::from_gguf(&tok_gguf)?
            }
        } else {
            // Look for tokenizer.json in the same directory
            let tokenizer_path = model_dir.join("tokenizer.json");
            if tokenizer_path.exists() {
                tracing::info!("Using tokenizer.json from: {}", tokenizer_path.display());
                Tokenizer::from_hf_json(&tokenizer_path)?
            } else {
                return Err(EngineError::Other(format!(
                    "No tokenizer found. ONNX models require a tokenizer.json file \
                     in the same directory as the model, or specify --tokenizer <path>. \
                     Looked for: {}",
                    tokenizer_path.display()
                )));
            }
        };
        tracing::info!("Vocabulary size: {}", tokenizer.vocab_size);

        // Select backend
        let backend: Arc<dyn Backend> = if config.use_gpu {
            Self::select_gpu_backend(&concrete_model)
        } else {
            Arc::new(crate::backend::cpu::CpuBackend::new())
        };

        let model: Box<dyn Model> = Box::new(concrete_model);

        // Infer chat template from model type
        let chat_template = ChatTemplate::detect_from_model_type(hf_config.model_type.as_deref());
        tracing::info!("Chat template: {:?}", chat_template);

        // For ONNX models, default to adding BOS
        // The tokenizer's own policy (stated `add_bos_token`, a BOS-leading
        // template, the family default), as for GGUF.
        let add_bos = tokenizer.default_add_bos();

        let sampler_config = SamplerConfig {
            temperature: config.temperature,
            top_k: config.top_k,
            top_p: config.top_p,
            repeat_penalty: config.repeat_penalty,
            seed: config.seed,
            ..Default::default()
        };

        tracing::info!("Engine ready (ONNX)");

        Ok(Self {
            gguf: None,
            model,
            tokenizer,
            config: model_config,
            backend,
            sampler_config,
            chat_template,
            add_bos,
            engine_config: config,
            expert_store: None,
            cluster_max_sequences: None,
        })
    }

    /// Select the best GPU model + backend combination.
    ///
    /// Tries GPU-only inference first (all computation on GPU, ~386× fewer
    /// host↔device transfers), then falls back to the per-op CudaBackend,
    /// then to CPU.
    ///
    /// A GPU-only engine consumes the model even when it fails to start, so
    /// after a failure `rebuild` builds a fresh copy and the next backend is
    /// tried. A GPU that fails to start never fails the load.
    #[allow(unused_variables, unused_mut)]
    fn select_gpu_model(
        mut model: crate::model::LlamaModel,
        config: &ModelConfig,
        engine_config: &EngineConfig,
        rebuild: &dyn Fn() -> Result<crate::model::LlamaModel, EngineError>,
    ) -> Result<SelectedModel, EngineError> {
        let gpu_seq_len = match engine_config.max_context_len {
            Some(cap) if cap > 0 && cap < config.max_seq_len => {
                tracing::info!(
                    "Capping GPU context length from {} to {} (max_context_len)",
                    config.max_seq_len,
                    cap
                );
                cap
            }
            _ => config.max_seq_len,
        };

        // Priority: CUDA > Vulkan > Metal > DX12 > per-op fallback
        // Each gpu_only engine consumes the model, so a failed one is followed
        // by a rebuild before the next backend is tried.

        #[cfg(feature = "cuda")]
        {
            if crate::backend::cuda::open_context(0).is_ok() {
                if let Some(reason) =
                    crate::backend::cuda::gpu_only::GpuOnlyInference::unsupported_reason(&model)
                {
                    tracing::warn!("fused CUDA engine skipped: {reason}; trying the next backend");
                } else {
                    let architecture = model.architecture();
                    // `from_model` compiles kernels through NVRTC, which panics
                    // when it is missing; treat that like any other init failure.
                    let started = crate::backend::cuda::catch_cuda_panic(|| {
                        crate::backend::cuda::gpu_only::GpuOnlyInference::from_model(
                            model,
                            gpu_seq_len,
                        )
                    })
                    .and_then(|result| result.map_err(|e| e.to_string()));
                    match started {
                        Ok(gpu) => {
                            tracing::info!(
                                "Using full GPU inference (attention + DeltaNet + MoE all on CUDA)"
                            );
                            let wrapper = crate::backend::GpuModelWrapper::new(
                                gpu,
                                config.clone(),
                                architecture,
                            );
                            return Ok((
                                Arc::new(crate::backend::cpu::CpuBackend::new()),
                                Box::new(wrapper),
                            ));
                        }
                        Err(e) => {
                            // The engine consumed the model: build a fresh copy for
                            // the next backend.
                            tracing::warn!(
                                "CUDA GPU inference init failed: {e}; trying the next backend"
                            );
                            model = rebuild()?;
                        }
                    }
                }
            } else {
                tracing::info!("No CUDA device available, trying other GPU backends...");
            }
        }

        #[cfg(feature = "vulkan")]
        {
            if crate::backend::vulkan::VulkanBackend::new().is_ok() {
                if let Some(reason) = crate::backend::generic_gpu_unsupported(
                    &model,
                    "Vulkan",
                    crate::backend::GenericGpuCaps::VULKAN,
                    gpu_seq_len,
                ) {
                    tracing::warn!(
                        "Vulkan GPU-only engine skipped: {reason}; trying the next backend"
                    );
                } else {
                    let architecture = model.architecture();
                    match crate::backend::vulkan::gpu_only::VulkanGpuInference::from_model(
                        model,
                        gpu_seq_len,
                    ) {
                        Ok(gpu) => {
                            tracing::info!("Using full GPU inference on Vulkan");
                            let wrapper = crate::backend::GpuModelWrapper::new(
                                gpu,
                                config.clone(),
                                architecture,
                            );
                            return Ok((
                                Arc::new(crate::backend::cpu::CpuBackend::new()),
                                Box::new(wrapper),
                            ));
                        }
                        Err(e) => {
                            // The engine consumed the model: build a fresh copy for
                            // the next backend.
                            tracing::warn!(
                                "Vulkan GPU inference init failed: {e}; trying the next backend"
                            );
                            model = rebuild()?;
                        }
                    }
                }
            } else {
                tracing::info!("No Vulkan device available, trying other GPU backends...");
            }
        }

        #[cfg(all(feature = "metal", target_os = "macos"))]
        {
            if crate::backend::metal::MetalBackend::new().is_ok() {
                if let Some(reason) = crate::backend::generic_gpu_unsupported(
                    &model,
                    "Metal",
                    crate::backend::GenericGpuCaps::METAL,
                    gpu_seq_len,
                ) {
                    tracing::warn!(
                        "Metal GPU-only engine skipped: {reason}; trying the next backend"
                    );
                } else {
                    let architecture = model.architecture();
                    match crate::backend::metal::gpu_only::MetalGpuInference::from_model(
                        model,
                        gpu_seq_len,
                    ) {
                        Ok(gpu) => {
                            tracing::info!("Using full GPU inference on Metal");
                            let wrapper = crate::backend::GpuModelWrapper::new(
                                gpu,
                                config.clone(),
                                architecture,
                            );
                            return Ok((
                                Arc::new(crate::backend::cpu::CpuBackend::new()),
                                Box::new(wrapper),
                            ));
                        }
                        Err(e) => {
                            // The engine consumed the model: build a fresh copy for
                            // the next backend.
                            tracing::warn!(
                                "Metal GPU inference init failed: {e}; trying the next backend"
                            );
                            model = rebuild()?;
                        }
                    }
                }
            } else {
                tracing::info!("No Metal device available, trying other GPU backends...");
            }
        }

        #[cfg(all(feature = "dx12", target_os = "windows"))]
        {
            if crate::backend::dx12::Dx12Backend::new().is_ok() {
                if let Some(reason) = crate::backend::generic_gpu_unsupported(
                    &model,
                    "DX12",
                    crate::backend::GenericGpuCaps::DX12,
                    gpu_seq_len,
                ) {
                    tracing::warn!(
                        "DX12 GPU-only engine skipped: {reason}; trying the next backend"
                    );
                } else {
                    let architecture = model.architecture();
                    match crate::backend::dx12::gpu_only::Dx12GpuInference::from_model(
                        model,
                        gpu_seq_len,
                    ) {
                        Ok(gpu) => {
                            tracing::info!("Using full GPU inference on DX12");
                            let wrapper = crate::backend::GpuModelWrapper::new(
                                gpu,
                                config.clone(),
                                architecture,
                            );
                            return Ok((
                                Arc::new(crate::backend::cpu::CpuBackend::new()),
                                Box::new(wrapper),
                            ));
                        }
                        Err(e) => {
                            // The engine consumed the model: build a fresh copy for
                            // the next backend.
                            tracing::warn!(
                                "DX12 GPU inference init failed: {e}; trying the next backend"
                            );
                            model = rebuild()?;
                        }
                    }
                }
            } else {
                tracing::info!("No DX12 device available");
            }
        }

        #[cfg(feature = "hailo")]
        {
            if let Some(ref hailo_config) = engine_config.hailo_config {
                // Hailo runs the projections and a SiLU-gated FFN on the NPU
                // with full-head RoPE on the host; refuse what it cannot run.
                if let Some(reason) = crate::backend::generic_gpu_unsupported(
                    &model,
                    "Hailo",
                    crate::backend::GenericGpuCaps::HAILO,
                    gpu_seq_len,
                ) {
                    tracing::warn!("Hailo engine skipped: {reason}; using the per-op backend");
                } else if crate::backend::hailo::context::check_device_available().is_ok() {
                    let architecture = model.architecture();
                    match crate::backend::hailo::gpu_only::HailoGpuInference::from_model(
                        model,
                        gpu_seq_len,
                        hailo_config.clone(),
                    ) {
                        Ok(gpu) => {
                            tracing::info!("Using hybrid CPU+Hailo inference");
                            let wrapper = crate::backend::GpuModelWrapper::new(
                                gpu,
                                config.clone(),
                                architecture,
                            );
                            return Ok((
                                Arc::new(crate::backend::cpu::CpuBackend::new()),
                                Box::new(wrapper),
                            ));
                        }
                        Err(e) => {
                            // The engine consumed the model: build a fresh copy for
                            // the next backend.
                            tracing::warn!(
                                "Hailo inference init failed: {e}; trying the next backend"
                            );
                            model = rebuild()?;
                        }
                    }
                } else {
                    tracing::info!("No Hailo device available, falling back to CPU...");
                }
            }
        }

        // No GPU-only engine available: fall back to per-op backend
        let backend = Self::select_gpu_backend(&model);
        Ok((backend, Box::new(model)))
    }

    /// Select the best available GPU backend.
    ///
    /// Priority: CUDA > Metal > DX12 > Vulkan > CPU fallback.
    #[allow(unused_variables)]
    pub fn select_gpu_backend(model: &crate::model::LlamaModel) -> Arc<dyn Backend> {
        // Try CUDA first (NVIDIA GPUs)
        #[cfg(feature = "cuda")]
        {
            match crate::backend::cuda::CudaBackend::new() {
                Ok(mut cuda) => {
                    tracing::info!("Using CUDA backend: {}", cuda.device_name());
                    if let Err(e) = cuda.load_model_weights(model) {
                        tracing::warn!("Failed to load GPU weights ({}), using quantized ops", e);
                    }
                    return Arc::new(cuda);
                }
                Err(e) => {
                    tracing::info!("CUDA not available ({}), trying Metal...", e);
                }
            }
        }

        // Try Metal (native macOS / Apple Silicon)
        #[cfg(all(feature = "metal", target_os = "macos"))]
        {
            match crate::backend::metal::MetalBackend::new() {
                Ok(metal) => {
                    tracing::info!("Using Metal backend: {}", metal.device_name());
                    return Arc::new(metal);
                }
                Err(e) => {
                    tracing::info!("Metal not available ({}), trying DX12...", e);
                }
            }
        }

        // Try DX12 (native Windows GPU compute)
        #[cfg(all(feature = "dx12", target_os = "windows"))]
        {
            match crate::backend::dx12::Dx12Backend::new() {
                Ok(dx12) => {
                    tracing::info!("Using DX12 backend: {}", dx12.device_name());
                    return Arc::new(dx12);
                }
                Err(e) => {
                    tracing::info!("DX12 not available ({}), trying Vulkan...", e);
                }
            }
        }

        // Try Vulkan (cross-platform: AMD, Intel, NVIDIA, etc.)
        #[cfg(feature = "vulkan")]
        {
            match crate::backend::vulkan::VulkanBackend::new() {
                Ok(vk) => {
                    tracing::info!("Using Vulkan backend: {}", vk.device_name());
                    return Arc::new(vk);
                }
                Err(e) => {
                    tracing::warn!("Vulkan not available ({}), falling back to CPU", e);
                }
            }
        }

        // Fallback message when no GPU backend is compiled
        #[cfg(not(any(
            feature = "cuda",
            feature = "vulkan",
            all(feature = "metal", target_os = "macos"),
            all(feature = "dx12", target_os = "windows")
        )))]
        {
            tracing::warn!(
                "No GPU backend compiled. Build with --features cuda, --features metal, --features dx12, or --features vulkan"
            );
        }

        Arc::new(crate::backend::cpu::CpuBackend::new())
    }

    /// Get the model configuration.
    pub fn model_config(&self) -> &ModelConfig {
        &self.config
    }

    /// Get the detected chat template.
    pub fn chat_template(&self) -> &ChatTemplate {
        &self.chat_template
    }

    /// Get the GGUF file metadata (None for ONNX-loaded models).
    pub fn gguf(&self) -> Option<&GgufFile> {
        self.gguf.as_ref()
    }

    /// Get the tokenizer.
    pub fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }

    /// Get the engine configuration.
    pub fn engine_config(&self) -> &EngineConfig {
        &self.engine_config
    }

    /// Get the underlying model (for advanced usage like perplexity computation).
    pub fn model(&self) -> &dyn Model {
        &*self.model
    }

    /// Get the backend.
    ///
    /// This is the per-op backend. When a fused GPU engine runs the whole
    /// model, it is the CPU backend; use [`Engine::inference_backend_name`]
    /// to find out where inference runs.
    pub fn backend(&self) -> &Arc<dyn Backend> {
        &self.backend
    }

    /// Name of the backend that runs inference, such as `"cuda"`, `"metal"`
    /// or `"cpu"`.
    pub fn inference_backend_name(&self) -> &str {
        self.model
            .gpu_backend_name()
            .unwrap_or_else(|| self.backend.name())
    }

    /// Take the engine apart into the pieces a long-lived service needs to
    /// hold behind its own locks.
    ///
    /// `Engine` owns its model as a `Box` and generates from `&self`, which is
    /// everything a CLI run needs. An HTTP server instead needs the model as
    /// an `Arc<dyn Model>` (cloned into every request's blocking worker) and
    /// the tokenizer, template and config in `RwLock`s it can swap. Handing
    /// those out rather than reimplementing loading is what lets
    /// `llama-rs-server --distributed` reuse `Engine::load` -- and with it
    /// every cluster validation and CLI-flag merge -- instead of carrying a
    /// second copy of the setup path.
    ///
    /// The sampler config and BOS policy are deliberately not part of this:
    /// a server takes those per request.
    pub fn into_parts(self) -> EngineParts {
        EngineParts {
            model: Arc::from(self.model),
            tokenizer: self.tokenizer,
            config: self.config,
            backend: self.backend,
            chat_template: self.chat_template,
            expert_store: self.expert_store,
            cluster_max_sequences: self.cluster_max_sequences,
        }
    }

    /// VRAM expert-cache counters (spec §3) if this engine is running the
    /// CUDA DeepSeek fused streaming path (`GpuModelWrapper<DeepSeekGpuInference>`);
    /// `None` for every other model/backend combination. Delegates through
    /// `Model::vram_cache_stats` (default `None`, overridden by
    /// `GpuModelWrapper`), so no downcasting is needed here. Lets callers —
    /// notably the GPU integration tests — confirm a streamed run actually
    /// exercised the VRAM cache (uploads/evictions > 0) rather than silently
    /// falling back to a resident path.
    pub fn vram_cache_stats(&self) -> Option<crate::model::streaming::VramCacheStats> {
        self.model.vram_cache_stats()
    }

    /// Whether to add a BOS token when encoding prompts.
    pub fn add_bos(&self) -> bool {
        self.add_bos
    }

    /// The streaming expert cache, if `--streaming` (or `EngineConfig::streaming`)
    /// was enabled for this load. `None` only for non-streaming loads.
    ///
    /// Note: this is `Some` whenever streaming was requested, even for a
    /// dense (non-MoE) architecture — the store is constructed eagerly in
    /// `ModelLoader::set_streaming` before the architecture's layers are
    /// built, so it can't yet know whether any layer will register experts.
    /// A dense model's store simply never has anything registered in it.
    pub fn expert_store(&self) -> Option<&Arc<crate::model::streaming::ExpertStore>> {
        self.expert_store.as_ref()
    }

    /// Report an MTP run's counters and decode its tokens, shared by every
    /// backend so `--mtp --gpu` and `--mtp` on CPU cannot drift in what they
    /// print or how they trim.
    fn finish_mtp(&self, generated: &[u32], stats: crate::model::speculative::MtpStats) -> String {
        // eprintln, not tracing: this is requested output, not a log
        // record. The acceptance rate is the point of --mtp, so it must
        // appear whatever RUST_LOG says.
        //
        // The timings ride on the same line because acceptance rate alone
        // cannot answer whether MTP was a net win: a run at 90% acceptance
        // still loses if the draft head cost more than the main-model pass
        // it saved. Reported in milliseconds rather than `Duration`'s Debug
        // form, which switches units between runs (`1.2ms` vs `450µs`) and
        // so cannot be eyeballed or diffed across two runs.
        eprintln!(
            "MTP: drafted {} accepted {} ({:.0}% acceptance), \
             draft {:.1}ms verify {:.1}ms",
            stats.drafted,
            stats.accepted,
            100.0 * stats.accepted as f32 / stats.drafted.max(1) as f32,
            stats.draft_time.as_secs_f64() * 1000.0,
            stats.verify_time.as_secs_f64() * 1000.0,
        );
        // The reply ends at the first end-of-generation id the run emitted.
        let end = generated
            .iter()
            .position(|&t| self.tokenizer.is_eos(t))
            .unwrap_or(generated.len());
        // Render exactly as the plain path does (`render_reply`: streaming
        // decode + stop filter, an undecodable token ends the reply with a
        // warning), so stop patterns cannot leak chat scaffolding and the
        // "token-identical to the plain path by design" property holds for
        // the printed text too; then the plain path's trim.
        self.render_reply(&generated[..end]).trim().to_string()
    }

    /// Render generated `tokens` exactly as the plain decode loop does:
    /// streaming byte-safe decoding through a [`StopFilter`], ending at a
    /// stop pattern or at an undecodable token (warned), with leftover bytes
    /// finished at the end. The `--mtp`/`--dspark` paths use it so they print
    /// what plain decoding would.
    fn render_reply(&self, tokens: &[u32]) -> String {
        let patterns = self.chat_template.stop_patterns();
        let mut render = ReplyRenderer::default();
        let mut out = String::new();
        for &token in tokens {
            match render.push(&self.tokenizer, token, patterns, &mut out) {
                Ok(false) => {}
                Ok(true) => break,
                Err(e) => {
                    tracing::warn!("generation stopped at a token that cannot be decoded: {e}");
                    break;
                }
            }
        }
        if let Some(rest) = render.finish(patterns) {
            out.push_str(&rest);
        }
        out
    }

    /// Report a DSpark run's counters and decode its tokens. Same shared-
    /// backend discipline as [`Self::finish_mtp`]: one trim path so
    /// `--dspark` cannot drift from plain decode in what it prints.
    fn finish_dspark(
        &self,
        generated: &[u32],
        stats: crate::model::speculative::DsparkStats,
    ) -> String {
        // eprintln, not tracing: requested output, not a log record.
        eprintln!(
            "DSpark: drafted {} accepted {} ({:.0}% acceptance), \
             draft {:.1}ms verify {:.1}ms",
            stats.drafted,
            stats.accepted,
            100.0 * stats.accepted as f32 / stats.drafted.max(1) as f32,
            stats.draft_time.as_secs_f64() * 1000.0,
            stats.verify_time.as_secs_f64() * 1000.0,
        );
        // The reply ends at the first end-of-generation id the run emitted.
        let end = generated
            .iter()
            .position(|&t| self.tokenizer.is_eos(t))
            .unwrap_or(generated.len());
        self.render_reply(&generated[..end]).trim().to_string()
    }

    /// Create an [`InferenceContext`] for this engine's model, honouring the
    /// configured KV cache type.
    ///
    /// Always the model's own context, so model-specific state (recurrent,
    /// MLA, V4/V4.1, Qwen4Exp, a device engine's or a shard cluster's no-KV
    /// context) is never lost. No TurboQuant cache is attached: the
    /// single-node forward never reads one (only distributed shards run
    /// TurboQuant attention).
    pub fn create_inference_context(&self) -> InferenceContext {
        // Qwen4Exp owns its per-sequence attention state (`qwen4exp_state`)
        // and never reads `ctx.kv_cache`, so route it straight through the
        // model's own context (the generic cache is dead weight for it); the
        // fused tier's wrapper delegates to the engine's no-KV context.
        if matches!(self.model.architecture(), Architecture::Qwen4Exp) {
            return self.model.create_context(self.backend.clone());
        }
        // The single-node forward attends over the f32 `kv_cache` and never
        // reads a TurboQuant cache (only distributed shards run TurboQuant
        // attention), so the model's own context is always the right one:
        // building `new_with_cache_type` here allocated a cache nothing read
        // and dropped the recurrent state DeltaNet / Mamba layers need.
        // `Engine::load` warns when TurboQuant was requested.
        self.model.create_context(self.backend.clone())
    }

    /// Model + backend selection for DeepSeek-family models. With `use_gpu`
    /// and the cuda feature, the model is consumed into the fused full-GPU
    /// forward (resident activations, MLA kernels). MTP speculative decoding
    /// runs on that path too, through `Model::mtp_generate` ->
    /// `GpuInference::as_speculative` -> the shared
    /// `speculative::mtp_generate` policy.
    ///
    /// The fused CUDA engine consumes the model even when it fails to start;
    /// `rebuild` then builds a fresh copy for the CPU fallback.
    fn select_deepseek_model(
        mut model: crate::model::deepseek::DeepSeekModel,
        config: &ModelConfig,
        engine_config: &EngineConfig,
        expert_store: Option<&Arc<crate::model::streaming::ExpertStore>>,
        rebuild: &dyn Fn() -> Result<crate::model::deepseek::DeepSeekModel, EngineError>,
    ) -> Result<SelectedModel, EngineError> {
        // DSA (GLM-5.2 only; inert on plain DeepSeek/Kimi-K2 models, which
        // never load a DsaIndexer): `dsa_enabled: false` forces dense
        // attention regardless of loaded indexers; otherwise apply the
        // `--dsa-topk` override on top of the model's own metadata default
        // (already set by `DeepSeekModel::new`).
        let apply_dsa = |model: &mut crate::model::deepseek::DeepSeekModel| {
            if !engine_config.dsa_enabled {
                model.set_dsa_top_k(None);
            } else if let Some(top_k) = engine_config.dsa_top_k {
                model.set_dsa_top_k(Some(top_k));
            }
        };
        apply_dsa(&mut model);
        if !engine_config.use_gpu {
            return Ok((
                Arc::new(crate::backend::cpu::CpuBackend::new()),
                Box::new(model),
            ));
        }
        #[cfg(feature = "cuda")]
        {
            let gpu_seq_len = match engine_config.max_context_len {
                Some(cap) if cap > 0 && cap < config.max_seq_len => cap,
                _ => config.max_seq_len,
            };
            let architecture = model.architecture();
            let model_config = model.config().clone();
            let vram_budget = engine_config
                .streaming
                .as_ref()
                .filter(|s| s.enabled)
                .and_then(|s| s.vram_budget);
            let store = expert_store.map(Arc::clone);
            match crate::backend::cuda::catch_cuda_panic(|| {
                crate::backend::cuda::deepseek_gpu::DeepSeekGpuInference::from_model(
                    model,
                    gpu_seq_len,
                    store,
                    vram_budget,
                )
            })
            .and_then(|started| started.map_err(|e| e.to_string()))
            {
                Ok(gpu) => {
                    let wrapper =
                        crate::backend::GpuModelWrapper::new(gpu, model_config, architecture);
                    Ok((
                        Arc::new(crate::backend::cpu::CpuBackend::new()),
                        Box::new(wrapper),
                    ))
                }
                Err(e) => {
                    // The engine consumed the model; rebuild it for the CPU.
                    tracing::warn!("DeepSeek GPU inference init failed: {e}; using the CPU");
                    let mut model = rebuild()?;
                    apply_dsa(&mut model);
                    Ok((
                        Arc::new(crate::backend::cpu::CpuBackend::new()),
                        Box::new(model),
                    ))
                }
            }
        }
        #[cfg(not(feature = "cuda"))]
        {
            tracing::warn!("GPU requested but the cuda feature is not enabled; using CPU");
            let _ = config;
            let _ = expert_store;
            let _ = rebuild;
            Ok((
                Arc::new(crate::backend::cpu::CpuBackend::new()),
                Box::new(model),
            ))
        }
    }

    /// Per-op CUDA backend for V4 with uploaded weights, or `None` when
    /// CUDA is unavailable or the upload fails (the caller falls back to
    /// CPU — neither case fails the load, unlike the fused path whose
    /// init consumes the model).
    #[cfg(feature = "cuda")]
    fn select_v4_cuda_backend(
        model: &crate::model::deepseek_v4::DeepSeekV4Model,
    ) -> Option<Arc<dyn Backend>> {
        let mut cuda = match crate::backend::cuda::CudaBackend::new() {
            Ok(b) => b,
            Err(e) => {
                tracing::warn!("CUDA backend init failed ({e}); V4 falls back to CPU");
                return None;
            }
        };
        match cuda.load_v4_weights(model) {
            Ok(()) => {
                tracing::info!("V4 matmul weights uploaded to CUDA (per-op path)");
                Some(Arc::new(cuda))
            }
            Err(e) => {
                tracing::warn!("V4 CUDA weight upload failed ({e}); falling back to CPU");
                None
            }
        }
    }

    /// V4 model selection: fused CUDA engine first, per-op CUDA second,
    /// plain CPU last. Neither GPU path fails the load — fused init takes
    /// only `&model`, and per-op failure degrades to CPU with a warning.
    /// Mirrors `select_deepseek_model`'s structure for the V4 stack.
    fn select_v4_model(
        v4_model: crate::model::deepseek_v4::DeepSeekV4Model,
        model_config: &ModelConfig,
        engine_config: &EngineConfig,
        expert_store: Option<&Arc<crate::model::streaming::ExpertStore>>,
    ) -> (Arc<dyn Backend>, Box<dyn Model>) {
        if !engine_config.use_gpu {
            return (
                Arc::new(crate::backend::cpu::CpuBackend::new()),
                Box::new(v4_model),
            );
        }
        #[cfg(feature = "cuda")]
        {
            let gpu_seq_len = match engine_config.max_context_len {
                Some(cap) if cap > 0 && cap < model_config.max_seq_len => cap,
                _ => model_config.max_seq_len,
            };
            match crate::backend::cuda::catch_cuda_panic(|| {
                crate::backend::cuda::v4_gpu::V4GpuInference::from_v4_model(
                    &v4_model,
                    gpu_seq_len,
                    expert_store.map(Arc::clone),
                )
            })
            .and_then(|started| started.map_err(|e| e.to_string()))
            {
                Ok(fused) => {
                    tracing::info!("DeepSeek-V4 on fused CUDA");
                    let wrapper = crate::backend::GpuModelWrapper::new(
                        fused,
                        model_config.clone(),
                        Architecture::DeepSeekV4,
                    );
                    return (
                        Arc::new(crate::backend::cpu::CpuBackend::new()),
                        Box::new(wrapper),
                    );
                }
                Err(e) => {
                    tracing::warn!("V4 fused CUDA init failed ({e}); trying per-op CUDA");
                }
            }
            match Self::select_v4_cuda_backend(&v4_model) {
                Some(cuda) => {
                    tracing::info!(
                        "DeepSeek-V4 on per-op CUDA (fused engine init failed; fallback path)"
                    );
                    return (cuda, Box::new(v4_model));
                }
                None => {
                    tracing::warn!(
                        "DeepSeek-V4 per-op CUDA unavailable; running on CPU \
                         even though --gpu was passed"
                    );
                }
            }
        }
        #[cfg(not(feature = "cuda"))]
        {
            if engine_config.use_gpu {
                tracing::warn!(
                    "GPU requested but the cuda feature is not enabled; using CPU for DeepSeek-V4"
                );
            }
            let _ = (model_config, expert_store);
        }
        (
            Arc::new(crate::backend::cpu::CpuBackend::new()),
            Box::new(v4_model),
        )
    }

    /// V41 model selection (Plan 2): builds the real CPU model. `--gpu`
    /// degrades to CPU with a warning — Plan 2 has no GPU forward (same
    /// posture as the V4 non-CUDA fallback).
    ///
    /// Fallible: the loader validates `v41_attn` before dispatch, but this
    /// is the last gate before a load succeeds, and a config reaching here
    /// without a parsed schedule (or with degenerate grouped-O geometry,
    /// or a short schedule) must fail `Engine::load` rather than serve a
    /// model whose geometry was never validated.
    ///
    /// Engram is stubbed by default (the GGUF carries no engram tables, so
    /// the builder always sets `engram_stubbed` when ids are present and
    /// those layers run as identity): the loud refusal the brief reserves
    /// for "required-but-absent AND not stubbed" has no reachable state on
    /// this path, and is a warning instead of an error.
    fn select_v41_model(
        source: &dyn crate::model::ModelSource,
        model_config: &ModelConfig,
        engine_config: &EngineConfig,
    ) -> Result<SelectedModel, EngineError> {
        Self::check_v41_attn_config(model_config)?;
        let model = crate::model::deepseek_v41::build_deepseek_v41_model(source)
            .map_err(EngineError::Model)?;
        if model.engram_stubbed {
            tracing::warn!(
                "DeepSeek-V4.1 engram layers run as identity (stubbed until engram tables attach)"
            );
        }

        // Fused CUDA path (CAI-65): try the dispatched fused V4.1 engine
        // first, fall back to the CPU forward on any init failure so `--gpu`
        // degrades gracefully rather than failing the load. The fused engine
        // drives the verified V4.1 pipeline on the CUDA backend (GPU matmuls
        // via the Backend trait); its per-layer device state backs the
        // incremental CSA2-attention kernel port.
        #[cfg(feature = "cuda")]
        if engine_config.use_gpu {
            let gpu_seq_len = match engine_config.max_context_len {
                Some(cap) if cap > 0 && cap < model_config.max_seq_len => cap,
                _ => model_config.max_seq_len,
            };
            match crate::backend::cuda::catch_cuda_panic(|| {
                crate::backend::cuda::v41_gpu::V41FusedEngine::from_model(model, gpu_seq_len)
            })
            .and_then(|started| started.map_err(|e| e.to_string()))
            {
                Ok(fused) => {
                    tracing::info!("DeepSeek-V4.1 on fused CUDA");
                    let wrapper = crate::backend::GpuModelWrapper::new(
                        fused,
                        model_config.clone(),
                        Architecture::DeepSeekV41,
                    );
                    return Ok((
                        Arc::new(crate::backend::cpu::CpuBackend::new()),
                        Box::new(wrapper),
                    ));
                }
                Err(e) => {
                    // The engine consumed `model`; rebuild it for the CPU
                    // fallback so a fused-init failure never fails the load.
                    tracing::warn!("V4.1 fused CUDA init failed ({e}); using CPU forward");
                    let model = crate::model::deepseek_v41::build_deepseek_v41_model(source)
                        .map_err(EngineError::Model)?;
                    return Ok((
                        Arc::new(crate::backend::cpu::CpuBackend::new()),
                        Box::new(model),
                    ));
                }
            }
        }
        #[cfg(not(feature = "cuda"))]
        if engine_config.use_gpu {
            tracing::warn!(
                "GPU requested but the cuda feature is not enabled; using CPU for DeepSeek-V4.1"
            );
        }

        Ok((
            Arc::new(crate::backend::cpu::CpuBackend::new()),
            Box::new(model),
        ))
    }

    /// Per-op CUDA backend for `qwen4exp` with uploaded weights, or `None`
    /// when CUDA is unavailable or the upload fails (the caller falls back to
    /// CPU — neither case fails the load, since the selector borrows the
    /// model and never consumes it).
    #[cfg(feature = "cuda")]
    fn select_qwen4exp_cuda_backend(
        model: &crate::model::qwen4exp::Qwen4ExpModel,
    ) -> Option<Arc<dyn Backend>> {
        let mut cuda = match crate::backend::cuda::CudaBackend::new() {
            Ok(b) => b,
            Err(e) => {
                tracing::warn!("CUDA backend init failed ({e}); qwen4exp falls back to CPU");
                return None;
            }
        };
        match cuda.load_qwen4exp_weights(model) {
            Ok(()) => {
                tracing::info!("Qwen3.8-Flash-Next matmul weights uploaded to CUDA (per-op path)");
                Some(Arc::new(cuda))
            }
            Err(e) => {
                tracing::warn!("qwen4exp CUDA weight upload failed ({e}); falling back to CPU");
                None
            }
        }
    }

    /// Qwen3.8-Flash-Next (`qwen4exp`) model selection: builds the real CPU
    /// model, then, when `--gpu` was passed and the CUDA feature is compiled
    /// in, tries the fused CUDA engine first (`Qwen4ExpGpuInference`) and the
    /// per-op CUDA backend second (`select_qwen4exp_cuda_backend`). Any GPU
    /// failure warns and degrades to the next tier — fused → per-op → CPU — so
    /// it never fails the load and never `exit`s (the same posture as
    /// `select_v41_model`). The fused constructor consumes the model, so its
    /// error arm rebuilds it from `source` before falling through.
    ///
    /// Fallible only through the builder: `build_qwen4exp_model` validates the
    /// parsed config (schedule length, key/value geometry, PLE table size) and
    /// returns a named `ModelError`, so a config reaching here without a
    /// forward-capable geometry fails `Engine::load` rather than serving a
    /// model that panics mid-forward.
    fn select_qwen4exp_model(
        source: &dyn crate::model::ModelSource,
        model_config: &ModelConfig,
        engine_config: &EngineConfig,
    ) -> Result<SelectedModel, EngineError> {
        // qwen4exp has no MLA and no streamed-expert GPU path. Under
        // `--streaming` the routed expert bank holds no resident tensors, so
        // the per-op GPU path would leave every expert matmul on the CPU —
        // a mixed GPU/CPU path that is slower and gives no speedup, not the
        // streaming tier. Refuse the combination loudly before the build
        // (the same guard every other non-MLA dispatch uses) rather than
        // silently ignoring `--streaming`; the check is arch-specific because
        // the architecture is only known after the loader parses the model.
        reject_non_mla_gpu_streaming(engine_config)?;
        let model =
            crate::model::qwen4exp::build_qwen4exp_model(source).map_err(EngineError::Model)?;

        // Only the fused tier below reads `model_config`; without the cuda
        // feature it has no reader, so keep the borrow explicitly live rather
        // than add an unused-parameter allow.
        #[cfg(not(feature = "cuda"))]
        let _ = model_config;

        #[cfg(feature = "cuda")]
        if engine_config.use_gpu {
            // Tier 1: the fused engine, which keeps the HC residuals
            // device-resident and fuses the hyper-connection blocks. The arena
            // is sized to a prefill chunk (never the 262144-token context,
            // which would turn a recoverable init into an OOM) and
            // `prefill_tokens` chunks the prompt through it, so prompt tokens
            // do not pay the per-token LM head. `min` keeps tiny-context
            // fixtures on the fused tier instead of degrading on the cap.
            let prefill_chunk = PREFILL_CHUNK.min(model_config.max_seq_len).max(1);
            match crate::backend::cuda::catch_cuda_panic(|| {
                crate::backend::cuda::qwen4exp_gpu::Qwen4ExpGpuInference::from_model(
                    model,
                    prefill_chunk,
                )
            })
            .and_then(|started| started.map_err(|e| e.to_string()))
            {
                Ok(fused) => {
                    tracing::info!("qwen4exp (Qwen3.8-Flash-Next / Qwen4) on fused CUDA");
                    let wrapper = crate::backend::GpuModelWrapper::new(
                        fused,
                        model_config.clone(),
                        Architecture::Qwen4Exp,
                    );
                    return Ok((
                        Arc::new(crate::backend::cpu::CpuBackend::new()),
                        Box::new(wrapper),
                    ));
                }
                Err(e) => {
                    // `from_model` consumed `model`; rebuild it so the per-op
                    // and CPU tiers below can still serve the same weights.
                    tracing::warn!(
                        "qwen4exp fused CUDA init failed ({e}); trying the per-op CUDA path"
                    );
                    let model = crate::model::qwen4exp::build_qwen4exp_model(source)
                        .map_err(EngineError::Model)?;
                    return Ok(Self::qwen4exp_per_op_or_cpu(model, engine_config));
                }
            }
        }

        Ok(Self::qwen4exp_per_op_or_cpu(model, engine_config))
    }

    /// Tiers 2 and 3 of the qwen4exp GPU degrade chain: the per-op CUDA
    /// backend when the weight upload succeeds, CPU otherwise. Never fails —
    /// the caller's model is handed back either way so the load completes.
    fn qwen4exp_per_op_or_cpu(
        model: crate::model::qwen4exp::Qwen4ExpModel,
        engine_config: &EngineConfig,
    ) -> SelectedModel {
        if engine_config.use_gpu {
            #[cfg(feature = "cuda")]
            {
                if let Some(backend) = Self::select_qwen4exp_cuda_backend(&model) {
                    return (backend, Box::new(model));
                }
                tracing::warn!(
                    "qwen4exp per-op CUDA unavailable; running on CPU even though --gpu was passed"
                );
            }
            #[cfg(not(feature = "cuda"))]
            {
                tracing::warn!(
                    "GPU requested but the cuda feature is not enabled; using CPU for qwen4exp"
                );
            }
        }
        (
            Arc::new(crate::backend::cpu::CpuBackend::new()),
            Box::new(model),
        )
    }

    /// V41 attention-geometry gate shared by the single-node and
    /// expert-parallel CPU builders: a config reaching either without a
    /// parsed schedule (or with degenerate grouped-O geometry, or a short
    /// schedule) fails `Engine::load` rather than serving a model whose
    /// geometry was never validated. Worded once so the two builders
    /// cannot drift apart.
    fn check_v41_attn_config(model_config: &ModelConfig) -> Result<(), EngineError> {
        let attn = model_config.v41_attn.as_ref().ok_or_else(|| {
            EngineError::Model(crate::model::ModelError::MissingMetadata(
                "deepseek4.attention.compress_ratios".to_string(),
            ))
        })?;
        if attn.o_groups == 0 || attn.o_lora_rank == 0 {
            return Err(EngineError::Model(
                crate::model::ModelError::InvalidMetadata {
                    key: "deepseek4.attention.output_group_count".to_string(),
                    message: format!(
                        "o_groups {} and o_lora_rank {} must both be nonzero",
                        attn.o_groups, attn.o_lora_rank
                    ),
                },
            ));
        }
        if attn.compress_ratios.len() < model_config.num_layers {
            return Err(EngineError::Model(
                crate::model::ModelError::InvalidMetadata {
                    key: "deepseek4.attention.compress_ratios".to_string(),
                    message: format!(
                        "compress_ratios len {} < num_layers {}",
                        attn.compress_ratios.len(),
                        model_config.num_layers
                    ),
                },
            ));
        }
        Ok(())
    }

    /// The expert-parallel twin of the single-node V41 CPU build in
    /// [`Self::select_v41_model`]: the
    /// coordinator's local expert range is sliced from GGUF bytes without
    /// ever materializing the fused tensors (the full fused set peaked the
    /// live run). Gated strictly on expert-parallel mode — the single-node
    /// builder above is untouched.
    #[cfg(feature = "distributed")]
    fn build_v41_coordinator_cpu_model(
        loader: &ModelLoader,
        model_config: &ModelConfig,
        local_range: std::ops::Range<u32>,
        remotes: Vec<crate::distributed::expert::RemoteExpert>,
        timeout: std::time::Duration,
    ) -> Result<
        (
            Arc<dyn Backend>,
            crate::model::deepseek_v41::DeepSeekV41Model,
        ),
        EngineError,
    > {
        Self::check_v41_attn_config(model_config)?;
        // `--gpu` and `--streaming` are refused in
        // `load_v41_expert_parallel` before this runs (and the model
        // builder refuses a streamed bank again at enable time), so there
        // is no engine-config gate left here.
        let model = crate::model::deepseek_v41::build_deepseek_v41_model_for_expert_parallel(
            loader,
            loader.gguf_file(),
            local_range,
            remotes,
            timeout,
        )
        .map_err(EngineError::Model)?;
        if model.engram_stubbed {
            tracing::warn!("DeepSeek-V4.1 engram layers run as identity (stubbed until Plan 4)");
        }
        Ok((Arc::new(crate::backend::cpu::CpuBackend::new()), model))
    }

    /// The tokenizer's full vocabulary as strings, built once and cached.
    ///
    /// Grammar masking needs every token's text; the tokenizer is immutable
    /// for a loaded engine, so this walks it at most once and hands out a
    /// cheap `Arc` clone thereafter.
    fn grammar_vocab(&self) -> Arc<crate::sampling::grammar::GrammarVocab> {
        // The tokenizer's own cached builder (shared with the server).
        self.tokenizer.grammar_vocab(self.config.vocab_size)
    }

    /// One iteration of the token decode loop shared by [`Engine::generate`]
    /// and [`Engine::generate_ids`]: pick the input slice (the whole prompt on
    /// the first step, the last token after), run the forward pass, mask the
    /// logits with `grammar` when one is present, sample, apply the EOS and
    /// stop-token rules, advance the grammar state, hand the id to `on_token`,
    /// and append it to `tokens`.
    ///
    /// Returns `Ok(Some(reason))` when generation must stop and `Ok(None)` to
    /// continue. Callers own the loop bound and the reason plumbing, so their
    /// state machines cannot drift. `mask_scratch` is reused across steps so
    /// the grammar path does not allocate a mask per token.
    fn decode_step(
        &self,
        ctx: &mut InferenceContext,
        sampler: &mut Sampler,
        tokens: &mut Vec<u32>,
        mut grammar: Option<&mut crate::sampling::grammar::GrammarSampler>,
        mask_scratch: &mut Vec<bool>,
        policy: DecodePolicy<'_>,
    ) -> Result<Option<StopReason>, EngineError> {
        // A prompt (or a previous step's token) that is already EOS has
        // nothing to generate.
        if ends_in_eos(&self.tokenizer, tokens) {
            return Ok(Some(StopReason::EndOfSequence));
        }

        let next_token = match constrained_step(
            self.model.as_ref(),
            ctx,
            tokens,
            sampler,
            grammar.as_deref(),
            mask_scratch,
            policy.cancelled,
        )? {
            CoreStep::Token(t) => t,
            CoreStep::Cancelled => return Ok(Some(StopReason::Callback)),
            CoreStep::GrammarComplete => return Ok(Some(StopReason::GrammarComplete)),
        };

        if self.tokenizer.is_eos(next_token) {
            return Ok(Some(StopReason::EndOfSequence));
        }
        if policy.stop_token_ids.contains(&next_token) {
            return Ok(Some(StopReason::StopToken(next_token)));
        }
        // The grammar records the token by id, through its bytes: a
        // character split across tokens is recorded whole once it completes,
        // exactly the text the mask checked.
        if let Some(gs) = grammar.as_mut() {
            gs.record_token_id(next_token);
        }

        if !(policy.on_token)(next_token) {
            return Ok(Some(StopReason::Callback));
        }
        tokens.push(next_token);
        // The completing token is emitted first, then generation ends, exactly
        // as the direct handler's loop does. GBNF never reports complete, so
        // this only affects the JSON/choice grammars.
        if grammar.as_ref().is_some_and(|gs| gs.is_complete()) {
            return Ok(Some(StopReason::GrammarComplete));
        }
        Ok(None)
    }

    /// [`check_prompt_fits`] against this engine's context.
    fn check_prompt_fits(&self, prompt_len: usize) -> Result<(), EngineError> {
        check_prompt_fits(prompt_len, self.config.max_seq_len)
    }

    /// Returns the generated text (not including the prompt).
    pub fn generate(&self, prompt: &str, max_tokens: usize) -> Result<String, EngineError> {
        let mut ctx = self.create_inference_context();
        let mut sampler = Sampler::new(self.sampler_config.clone(), self.config.vocab_size);

        // Wrap prompt with chat template
        let formatted = self.chat_template.wrap_prompt(prompt);
        let mut tokens = self.tokenizer.encode(&formatted, self.add_bos)?;
        // A prompt with no room to generate is an error, not an empty reply,
        // on every path (the MTP/DSpark branches below included).
        self.check_prompt_fits(tokens.len())?;

        // MTP speculative decoding: greedy-only, DeepSeek models with a
        // loaded MTP head. Token-identical to the plain path by design.
        //
        // Greedy-only, and deliberately not widened to sampling: MTP's
        // acceptance rule (`speculative::mtp_generate`) is distributionally
        // correct under sampling too — every emitted token still comes from
        // the main model's own sample at that position — but MTP and plain
        // decode draw from the sampler's RNG in a different order (MTP
        // sometimes draws a bonus sample the plain path wouldn't have
        // reached yet, or skips one the plain path would have drawn on a
        // rejection). With a fixed seed the two paths produce different,
        // equally valid sequences, which breaks "token-identical to plain
        // decode" as an observable property — and that property is exactly
        // what this project's MTP tests assert. Greedy is the only setting
        // where there is no RNG draw order to diverge on, so it's the only
        // setting where the identity is literally checkable. Greedy does keep
        // penalty counts, so the identity also needs every committed position
        // sampled exactly once -- which `mtp_generate` and `dspark_generate`
        // both guarantee (a rejected position's sample is the token they emit).
        if self.engine_config.use_mtp {
            if !self.sampler_config.is_greedy() {
                tracing::warn!(
                    "--mtp requires greedy decoding (temperature 0 or top-k 1, Mirostat off); \
                     running plain decode"
                );
            } else {
                // Every end-of-generation id stops the draft loop itself.
                let eos = self.tokenizer.eos_ids();
                // One hook for both backends (`Model::mtp_generate`): the CPU
                // DeepSeek model drives `CpuMtpDriver`, the fused CUDA path
                // drives `DeepSeekGpuInference` through
                // `GpuInference::as_speculative`, and BOTH run the single
                // acceptance policy in `speculative::mtp_generate`. `None`
                // means "this model/backend pair cannot draft" — no head, or
                // no MLA cache on the CPU path — and is a fall-back, not an
                // error.
                match self
                    .model
                    .mtp_generate(&tokens, &mut ctx, max_tokens, &eos, &mut sampler)
                {
                    Some(run) => {
                        let (generated, stats) = run.map_err(EngineError::Model)?;
                        return Ok(self.finish_mtp(&generated, stats));
                    }
                    None => tracing::warn!(
                        "--mtp needs a DeepSeek/GLM-5.2 model with a loaded MTP \
                         head (and, on the CPU path, an MLA cache); running plain decode"
                    ),
                }
            }
        }

        // DSpark speculative decoding: greedy-only, V4.1 models with
        // attached draft weights. Token-identical to the plain path by
        // design, same greedy-only rationale as the MTP branch above (the
        // draft/verify draws would otherwise perturb the sampler RNG
        // order). One hook (`Model::dspark_generate`); `None` means "this
        // model/backend pair cannot draft" and is a fall-back, not an
        // error.
        if self.engine_config.use_dspark {
            if !self.sampler_config.is_greedy() {
                tracing::warn!(
                    "--dspark requires greedy decoding (temperature 0 or top-k 1, Mirostat off); \
                     running plain decode"
                );
            } else {
                // Every end-of-generation id stops the draft loop itself.
                let eos = self.tokenizer.eos_ids();
                match self
                    .model
                    .dspark_generate(&tokens, &mut ctx, max_tokens, &eos, &mut sampler)
                {
                    Some(run) => {
                        let (generated, stats) = run.map_err(EngineError::Model)?;
                        return Ok(self.finish_dspark(&generated, stats));
                    }
                    None => tracing::warn!(
                        "--dspark needs a DeepSeek-V4.1 model with attached DSpark \
                         draft weights (ST sidecar) and a V41 cache; running plain decode"
                    ),
                }
            }
        }

        let mut output = String::new();
        let stop_patterns = self.chat_template.stop_patterns();
        let mut mask_scratch: Vec<bool> = Vec::new();
        // A token that cannot be decoded ends generation (its text is lost, so
        // a stop pattern spanning it could not be detected); the text the
        // filter had released before it is returned, as a stream yields it.
        let mut decode_error = None;
        // The streams' renderer: same stop, hold-back and end-of-text rules.
        let mut render = ReplyRenderer::default();

        // Never decode past the context (the reply ends there); the prompt
        // was checked to fit right after encoding.
        let max_tokens = max_tokens.min(self.config.max_seq_len - tokens.len());
        for _ in 0..max_tokens {
            let step = self.decode_step(
                &mut ctx,
                &mut sampler,
                &mut tokens,
                None,
                &mut mask_scratch,
                DecodePolicy {
                    stop_token_ids: &[],
                    cancelled: &|| false,
                    on_token: &mut |next_token| match render.push(
                        &self.tokenizer,
                        next_token,
                        stop_patterns,
                        &mut output,
                    ) {
                        Ok(stopped) => !stopped,
                        Err(e) => {
                            decode_error = Some(e);
                            false
                        }
                    },
                },
            )?;
            if step.is_some() {
                break;
            }
        }
        if let Some(e) = decode_error {
            // As a stream would have yielded the text before the error, keep
            // what was generated and say why it stopped.
            tracing::warn!("generation stopped at a token that cannot be decoded: {e}");
        }
        if let Some(rest) = render.finish(stop_patterns) {
            output.push_str(&rest);
        }

        Ok(output.trim().to_string())
    }

    /// Generate token ids from prompt token ids, one at a time.
    ///
    /// This is the token-id-only sibling of [`Engine::generate`]: the prompt is
    /// already encoded and the output is never detokenized, so a caller that
    /// owns its own OpenAI surface (the cluster worker, and any future peer
    /// transport) can drive the sampler without the chat-template and
    /// stop-string logic that `generate`/`generate_streaming` bundle in.
    ///
    /// `on_token` is called with each generated id in order and returns
    /// whether to keep going; a `false` stops immediately with
    /// [`StopReason::Callback`] (the hook for a vanished consumer). Generation
    /// also stops at the model's EOS token, at any
    /// [`SamplingParams::stop_token_ids`] entry (neither is emitted), or at
    /// `max_tokens`. The prompt itself is not passed to `on_token` and the
    /// sampler state is per-call, so the same engine can be reused.
    pub fn generate_ids(
        &self,
        tokens: &[u32],
        sampling: SamplingParams,
        on_token: impl FnMut(u32) -> bool,
    ) -> Result<StopReason, EngineError> {
        self.generate_ids_cancellable(tokens, sampling, on_token, &|| false)
    }

    /// [`Self::generate_ids`] that also stops (with
    /// [`StopReason::Callback`]) once `cancelled` returns true, checked
    /// before each decode step and between prefill chunks, so a consumer
    /// that went away ends the run promptly even mid-prefill, not only at
    /// the next emitted token.
    pub fn generate_ids_cancellable(
        &self,
        tokens: &[u32],
        sampling: SamplingParams,
        mut on_token: impl FnMut(u32) -> bool,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<StopReason, EngineError> {
        if tokens.is_empty() {
            return Err(EngineError::Other(
                "generate_ids requires at least one prompt token".into(),
            ));
        }
        // A prompt with no room is refused before any setup (a grammar's
        // first use decodes the whole vocabulary).
        self.check_prompt_fits(tokens.len())?;

        let mut ctx = self.create_inference_context();
        let mut sampler = Sampler::new(sampling.sampler_config(), self.config.vocab_size);
        let grammar = match sampling.grammar.as_deref() {
            // The reserved marker selects the same `Grammar::Json` sampler the
            // direct OpenAI handler builds for a tools request, so a routed
            // tools request samples under exactly the direct path's grammar.
            Some(JSON_GRAMMAR_SENTINEL) => Some(crate::sampling::grammar::GrammarSampler::json(
                &self.grammar_vocab(),
            )),
            Some(src) => {
                let gram = crate::sampling::grammar::GbnfGrammar::parse(src)
                    .map_err(|e| EngineError::Grammar(GrammarError::Invalid(e.to_string())))?;
                Some(crate::sampling::grammar::GrammarSampler::from_vocab(
                    crate::sampling::grammar::Grammar::Gbnf(gram),
                    &self.grammar_vocab(),
                ))
            }
            None => None,
        };
        // A complete match may stop on any end-of-generation id, the
        // request's stop ids (a routed turn's end-of-turn ids) included.
        let end_ids: Vec<u32> = self
            .tokenizer
            .eos_ids()
            .into_iter()
            .chain(sampling.stop_token_ids.iter().copied())
            .collect();
        let mut grammar = grammar.map(|g| g.with_end_ids(end_ids));

        let mut all_tokens: Vec<u32> = tokens.to_vec();

        // A prompt that already ends in EOS is handled by `decode_step`'s
        // top-of-loop check (its first iteration), exactly as the old inline
        // loop did -- including reporting `MaxTokens` for a zero-token budget.
        let mut mask_scratch: Vec<bool> = Vec::new();
        let mut reason = StopReason::MaxTokens;
        // Never decode past the context: a routed request whose prompt
        // nearly fills it ends with `MaxTokens` ("length"), exactly as the
        // direct handler does, instead of a forward error.
        let budget = sampling
            .max_tokens
            .min(self.config.max_seq_len - all_tokens.len());
        for _ in 0..budget {
            if let Some(stop) = self.decode_step(
                &mut ctx,
                &mut sampler,
                &mut all_tokens,
                grammar.as_mut(),
                &mut mask_scratch,
                DecodePolicy {
                    stop_token_ids: &sampling.stop_token_ids,
                    on_token: &mut on_token,
                    cancelled,
                },
            )? {
                reason = stop;
                break;
            }
        }

        Ok(reason)
    }

    /// Generate text from a prompt, yielding tokens as they are produced.
    ///
    /// Each item in the returned iterator is a `Result<String, EngineError>` containing
    /// the decoded text of one or more tokens.
    pub fn generate_streaming(&self, prompt: &str, max_tokens: usize) -> GenerationStream<'_> {
        GenerationStream::new(self, prompt, max_tokens)
    }

    /// Extract embeddings from text using the model.
    pub fn embed(&self, text: &str) -> Result<Vec<f32>, EngineError> {
        self.embed_with(&self.embedding_config()?, text)
    }

    /// [`Self::embed`] for several texts, in order, through one inference
    /// context (reset between texts) -- not a fresh context, and KV cache,
    /// per text.
    pub fn embed_batch(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>, EngineError> {
        self.embed_batch_with(&self.embedding_config()?, texts)
    }

    /// [`Self::embed`] with an explicit configuration (see
    /// [`Self::embedding_config`]).
    pub fn embed_with(
        &self,
        config: &EmbeddingConfig,
        text: &str,
    ) -> Result<Vec<f32>, EngineError> {
        let mut ctx = self.create_inference_context();
        let extractor = EmbeddingExtractor::new(config.clone(), &self.config);
        Ok(extractor.embed_text(self.model.as_ref(), &self.tokenizer, &mut ctx, text)?)
    }

    /// [`Self::embed_batch`] with an explicit configuration.
    pub fn embed_batch_with(
        &self,
        config: &EmbeddingConfig,
        texts: &[&str],
    ) -> Result<Vec<Vec<f32>>, EngineError> {
        let mut ctx = self.create_inference_context();
        self.embed_batch_in(config, &mut ctx, texts)
    }

    /// [`Self::embed_batch_with`] through a caller's context (from
    /// [`Self::create_inference_context`], reset before each text): a
    /// caller embedding batch after batch keeps one context, and its KV
    /// cache, instead of allocating one per batch.
    pub fn embed_batch_in(
        &self,
        config: &EmbeddingConfig,
        ctx: &mut InferenceContext,
        texts: &[&str],
    ) -> Result<Vec<Vec<f32>>, EngineError> {
        let extractor = EmbeddingExtractor::new(config.clone(), &self.config);
        Ok(extractor.embed_batch(self.model.as_ref(), &self.tokenizer, ctx, texts)?)
    }

    /// How this model's embeddings are made: its own pooling (see
    /// [`EmbeddingConfig::for_model`]), the same for every embedding path.
    pub fn embedding_config(&self) -> Result<EmbeddingConfig, EngineError> {
        Ok(EmbeddingConfig::for_model(&self.config)?)
    }
}

// ============================================================================
// Streaming generation
// ============================================================================

/// Length of the longest stop pattern (`0` when there is none).
fn max_stop_len(patterns: &[&str]) -> usize {
    patterns.iter().map(|p| p.len()).max().unwrap_or(0)
}

/// Earliest start of a full stop pattern in `text` that could involve the
/// text appended after `prev_len` (earlier text was already checked), given
/// the patterns' maximum length.
fn earliest_stop_within(
    text: &str,
    prev_len: usize,
    patterns: &[&str],
    max_len: usize,
) -> Option<usize> {
    if max_len == 0 {
        return None;
    }
    let mut start = prev_len.saturating_sub(max_len - 1);
    while !text.is_char_boundary(start) {
        start -= 1;
    }
    let window = &text[start..];
    patterns
        .iter()
        // An empty pattern would match everywhere; it is not a stop pattern.
        .filter(|p| !p.is_empty())
        .filter_map(|p| window.find(*p))
        .min()
        .map(|i| start + i)
}

/// How much of `text` can be emitted without risk: everything except the
/// longest suffix that is a proper prefix of some stop pattern (it may yet
/// complete into one and must then be withheld).
fn stop_safe_end(text: &str, patterns: &[&str], max_len: usize) -> usize {
    let hold = (1..max_len.min(text.len() + 1))
        .rev()
        .find(|&k| {
            let start = text.len() - k;
            text.is_char_boundary(start)
                && patterns
                    .iter()
                    .any(|p| p.len() > k && p.as_bytes().starts_with(&text.as_bytes()[start..]))
        })
        .unwrap_or(0);
    text.len() - hold
}

/// Streams a reply as the non-streaming path returns it, `trim()`med:
/// leading whitespace is dropped until the first non-whitespace text, and
/// trailing whitespace is held back until more text follows (so the reply's
/// final whitespace is never sent). Shared by the direct streaming handler
/// and the cluster gateway.
#[cfg(feature = "server")]
#[derive(Default)]
pub(crate) struct ReplyTrim {
    started: bool,
    held: String,
}

#[cfg(feature = "server")]
impl ReplyTrim {
    /// The part of `text` that can go out now (possibly empty).
    pub(crate) fn push(&mut self, text: &str) -> String {
        let text = if self.started {
            text
        } else {
            text.trim_start()
        };
        if text.is_empty() {
            return String::new();
        }
        self.started = true;
        // Only `text` is scanned: a whitespace-only chunk extends the held
        // run in place (linear in a long run, never quadratic); otherwise
        // the held run plus `text` up to its own trailing whitespace goes
        // out, and that trailing whitespace becomes the new held run.
        let keep = text.trim_end().len();
        if keep == 0 {
            self.held.push_str(text);
            return String::new();
        }
        let mut out = std::mem::take(&mut self.held);
        out.push_str(&text[..keep]);
        self.held.push_str(&text[keep..]);
        out
    }
}

/// The one per-token render step, shared by `Engine::generate`,
/// `render_reply` (`--mtp`/`--dspark`), `ChatEngine::chat_with_prefix`, both
/// engine streams, the OpenAI server handlers and the cluster gateway:
/// byte-safe streaming decode (with partial UTF-8 kept across tokens)
/// straight into the [`StopFilter`]'s buffer, stop-pattern hold-back, and the
/// end-of-text tail (a character the text ended inside as U+FFFD; nothing
/// after a stop pattern).
#[derive(Default)]
pub(crate) struct ReplyRenderer {
    stop: StopFilter,
    pending: Vec<u8>,
}

impl ReplyRenderer {
    /// Decode `token` and append what the filter releases to `out`.
    /// `Ok(true)` when a stop pattern ended the text. On an undecodable token
    /// the filter is aborted (nothing it held is released) and the error
    /// returned for the caller to report.
    pub(crate) fn push(
        &mut self,
        tokenizer: &Tokenizer,
        token: u32,
        patterns: &[&str],
        out: &mut String,
    ) -> Result<bool, crate::tokenizer::TokenizerError> {
        // Decode straight into the filter's own buffer (no scratch copy).
        let pending = &mut self.pending;
        let result = self.stop.push_with(patterns, out, |buf| {
            tokenizer.decode_token_streaming_into(token, pending, buf)
        });
        if result.is_err() {
            self.stop.abort();
        }
        result
    }

    /// A renderer whose text starts with `prefix` (the start of a chat
    /// reply): the prefix goes through the stop filter like generated text,
    /// so a stop pattern beginning in it and ending in generated text is
    /// caught. Also returns whether a stop pattern inside the prefix already
    /// ended the reply.
    fn with_prefix(prefix: &str, patterns: &[&str], out: &mut String) -> (Self, bool) {
        let mut render = Self::default();
        let stopped = render.stop.push_into(prefix, patterns, out);
        (render, stopped)
    }

    /// The stream failed: nothing held back is released.
    fn abort(&mut self) {
        self.stop.abort();
    }

    /// End of text: leftover bytes, then whatever the filter held back
    /// (nothing after a stop pattern or an error; `None` when there is no
    /// text). Every stream path also calls it before reporting a mid-stream
    /// error, since held-back text is real output.
    pub(crate) fn finish(&mut self, patterns: &[&str]) -> Option<String> {
        self.stop.finish(&mut self.pending, patterns)
    }
}

/// Apply generation_config.json's `eos_token_id` (an id or an array) to
/// `tokenizer`: every listed id ends generation. The tokenizer's own EOS
/// stays primary when the list contains it (tokenizer_config.json named the
/// end-of-turn marker the chat template emits); otherwise the first listed
/// id becomes the EOS and the tokenizer's own EOS is kept as an extra stop
/// id, so neither config's end marker is lost. The rest are extra
/// end-of-generation ids.
fn apply_generation_eos(tokenizer: &mut Tokenizer, eos: &serde_json::Value) {
    // Only ids inside the vocabulary (`u32::try_from` also refuses a value
    // that would wrap to an unrelated id); anything else is logged.
    let vocab = tokenizer.vocab_size;
    let valid = |v: &serde_json::Value| -> Option<u32> {
        let id = v
            .as_u64()
            .and_then(|n| u32::try_from(n).ok())
            .filter(|&id| (id as usize) < vocab);
        if id.is_none() {
            tracing::warn!(
                "generation_config.json eos_token_id {v} is not a vocabulary id; ignored"
            );
        }
        id
    };
    let ids: Vec<u32> = match eos.as_array() {
        Some(a) => a.iter().filter_map(valid).collect(),
        None => valid(eos).into_iter().collect(),
    };
    let Some(&first) = ids.first() else {
        return;
    };
    let current = tokenizer.special_tokens.eos();
    let primary = match current {
        Some(c) if ids.contains(&c) => c,
        _ => first,
    };
    tokenizer.special_tokens.eos_token_id = primary;
    // An ordinary piece made EOS keeps decoding as its text.
    tokenizer.note_plain_special(primary);
    let extra: Vec<u32> = ids
        .iter()
        .copied()
        .chain(current)
        .filter(|&i| i != primary)
        .collect();
    tokenizer.set_extra_eos_ids(extra);
    tracing::info!(
        "Generation EOS from generation_config.json: {primary} (also stopping on {:?})",
        tokenizer.extra_eos_ids()
    );
}

/// Streamed text with stop-pattern handling shared by [`GenerationStream`]
/// and [`ChatStream`]: emits only text that can no longer turn out to be the
/// start of a stop pattern, stops at the earliest pattern (in any order of
/// the pattern list), and flushes what it held back when the stream ends.
#[derive(Default)]
struct StopFilter {
    /// Unemitted text plus a lookback of already-emitted text, enough for a
    /// pattern to straddle the boundary; older text is dropped.
    text: String,
    emitted: usize,
    stopped: bool,
    /// Longest pattern length, computed once per stream.
    max_len: Option<usize>,
    /// Ended by an error ([`Self::abort`]) rather than a stop pattern.
    aborted: bool,
}

impl StopFilter {
    /// Append `piece`; returns the text now safe to emit and whether a stop
    /// pattern ended the stream.
    #[cfg(test)]
    fn push(&mut self, piece: &str, patterns: &[&str]) -> (String, bool) {
        let mut out = String::new();
        let stopped = self.push_into(piece, patterns, &mut out);
        (out, stopped)
    }

    /// Like [`Self::push_into`], with the new text written straight into the
    /// filter's buffer by `write` (a decoder), avoiding an intermediate copy.
    /// A `write` error leaves the buffer as it was and is returned.
    fn push_with<E>(
        &mut self,
        patterns: &[&str],
        out: &mut String,
        write: impl FnOnce(&mut String) -> Result<(), E>,
    ) -> Result<bool, E> {
        debug_assert!(!self.aborted, "StopFilter pushed after an error");
        if self.stopped {
            return Ok(true);
        }
        let prev = self.text.len();
        if let Err(e) = write(&mut self.text) {
            self.text.truncate(prev);
            return Err(e);
        }
        Ok(self.release(prev, patterns, out))
    }

    /// [`Self::push`] appending the releasable text to `out` in place (no
    /// per-piece allocation on the non-stream paths); returns whether a stop
    /// pattern ended the text.
    fn push_into(&mut self, piece: &str, patterns: &[&str], out: &mut String) -> bool {
        // After a stop pattern or an error nothing more is released (and no
        // path pushes after an error).
        debug_assert!(!self.aborted, "StopFilter pushed after an error");
        if self.stopped {
            return true;
        }
        let prev = self.text.len();
        self.text.push_str(piece);
        self.release(prev, patterns, out)
    }

    /// After text was appended at `prev`: stop at a pattern involving the new
    /// text, or release what can no longer start one; trims the buffer.
    fn release(&mut self, prev: usize, patterns: &[&str], out: &mut String) -> bool {
        let max_len = *self.max_len.get_or_insert_with(|| max_stop_len(patterns));
        if let Some(idx) = earliest_stop_within(&self.text, prev, patterns, max_len) {
            out.push_str(&self.text[self.emitted..idx.max(self.emitted)]);
            self.emitted = self.text.len();
            self.stopped = true;
            return true;
        }
        let safe = stop_safe_end(&self.text, patterns, max_len).max(self.emitted);
        out.push_str(&self.text[self.emitted..safe]);
        self.emitted = safe;
        // Keep only what a future match could still start in: the
        // unemitted tail plus `max_len - 1` bytes before it.
        let lookback = max_len.saturating_sub(1);
        let mut cut = self.emitted.saturating_sub(lookback);
        while !self.text.is_char_boundary(cut) {
            cut -= 1;
        }
        if cut > 0 {
            self.text.drain(..cut);
            self.emitted -= cut;
        }
        false
    }

    /// End of a stream: leftover partial UTF-8 `pending` bytes (decoded
    /// lossily) go through the filter, then whatever it held back is
    /// released; nothing after a stop pattern or an error.
    fn finish(&mut self, pending: &mut Vec<u8>, patterns: &[&str]) -> Option<String> {
        if self.stopped {
            pending.clear();
            return None;
        }
        let mut out = String::new();
        if !pending.is_empty() {
            let tail = String::from_utf8_lossy(&std::mem::take(pending)).into_owned();
            let stopped = self.push_into(&tail, patterns, &mut out);
            if stopped {
                return (!out.is_empty()).then_some(out);
            }
        }
        if let Some(rest) = self.flush() {
            out.push_str(&rest);
        }
        (!out.is_empty()).then_some(out)
    }

    /// The stream failed: nothing held back is released after the error.
    /// The filter then reports the text as ended, like after a stop pattern;
    /// [`Self::aborted`] tells the two apart.
    fn abort(&mut self) {
        self.stopped = true;
        self.aborted = true;
    }

    /// Whether the text ended on an error rather than a stop pattern.
    #[cfg(test)]
    fn aborted(&self) -> bool {
        self.aborted
    }

    /// The held-back tail, once, when the stream ends without a stop pattern.
    fn flush(&mut self) -> Option<String> {
        if self.stopped || self.emitted >= self.text.len() {
            return None;
        }
        let out = self.text[self.emitted..].to_string();
        self.emitted = self.text.len();
        Some(out)
    }
}

/// Iterator that yields generated tokens as strings.
///
/// Created by [`Engine::generate_streaming`].
pub struct GenerationStream<'a> {
    engine: &'a Engine,
    ctx: InferenceContext,
    sampler: Sampler,
    tokens: Vec<u32>,
    remaining: usize,
    done: bool,
    /// Decode, partial-UTF-8 and stop-pattern state (see [`ReplyRenderer`]).
    render: ReplyRenderer,
    /// A prompt-encoding failure, yielded as the first item.
    init_error: Option<EngineError>,
    /// A mid-stream error, yielded after the held-back text before it.
    pending_error: Option<EngineError>,
}

impl<'a> GenerationStream<'a> {
    fn new(engine: &'a Engine, prompt: &str, max_tokens: usize) -> Self {
        let ctx = engine.create_inference_context();
        let sampler = Sampler::new(engine.sampler_config.clone(), engine.config.vocab_size);

        let formatted = engine.chat_template.wrap_prompt(prompt);
        if std::env::var("LLAMA_DEBUG").is_ok() {
            tracing::debug!("formatted prompt: {:?}", formatted);
            tracing::debug!("add_bos: {}", engine.add_bos);
        }
        let (tokens, init_error) = match engine.tokenizer.encode(&formatted, engine.add_bos) {
            Ok(tokens) => (tokens, None),
            // Surfaced as the stream's first item, like any other failure,
            // instead of generating from an empty prompt.
            Err(e) => (Vec::new(), Some(EngineError::Tokenizer(e))),
        };
        if std::env::var("LLAMA_DEBUG").is_ok() {
            tracing::debug!(
                "encoded {} tokens: {:?}",
                tokens.len(),
                &tokens[..tokens.len().min(50)]
            );
            for (i, &tid) in tokens.iter().enumerate() {
                if let Some(s) = engine.tokenizer.get_token(tid) {
                    tracing::debug!("  token[{}] = {} -> {:?}", i, tid, s);
                }
            }
        }

        // The same prompt-fit rule and context cap as `generate` and
        // `generate_ids`: a prompt with no room is the stream's first error,
        // and decoding never runs past the context.
        let init_error = init_error.or_else(|| engine.check_prompt_fits(tokens.len()).err());
        let remaining = max_tokens.min(engine.config.max_seq_len.saturating_sub(tokens.len()));
        Self {
            engine,
            ctx,
            sampler,
            tokens,
            remaining,
            done: false,
            render: ReplyRenderer::default(),
            init_error,
            pending_error: None,
        }
    }
}

impl GenerationStream<'_> {
    /// End of stream: decode any incomplete UTF-8 bytes still pending
    /// (lossily, as the non-streaming path would), run them through the stop
    /// filter, and release whatever it held back.
    fn finish(&mut self) -> Option<Result<String, EngineError>> {
        self.done = true;
        self.render
            .finish(self.engine.chat_template.stop_patterns())
            .map(Ok)
    }
}

impl<'a> Iterator for GenerationStream<'a> {
    type Item = Result<String, EngineError>;

    fn next(&mut self) -> Option<Self::Item> {
        if let Some(e) = self.init_error.take() {
            self.render.abort();
            self.done = true;
            return Some(Err(e));
        }
        if let Some(e) = self.pending_error.take() {
            return Some(Err(e));
        }
        loop {
            if self.done || self.remaining == 0 {
                return self.finish();
            }

            // Check EOS from last token
            if let Some(&last) = self.tokens.last()
                && self.engine.tokenizer.is_eos(last)
            {
                return self.finish();
            }

            // Forward pass
            let input_tokens = if self.ctx.position == 0 {
                &self.tokens[..]
            } else {
                &self.tokens[self.tokens.len() - 1..]
            };

            let logits = match forward_prefill(
                self.engine.model.as_ref(),
                input_tokens,
                &mut self.ctx,
                PREFILL_CHUNK,
            ) {
                Ok(l) => l,
                Err(e) => {
                    // The text held back as a possible stop prefix is real
                    // output: yield it before the error (as the server and
                    // gateway do), then the error on the next call.
                    self.done = true;
                    let patterns = self.engine.chat_template.stop_patterns();
                    if let Some(rest) = self.render.finish(patterns) {
                        self.pending_error = Some(e);
                        return Some(Ok(rest));
                    }
                    return Some(Err(e));
                }
            };

            let next_token = self.sampler.sample(&logits, &self.tokens);

            if std::env::var("LLAMA_DEBUG_LOGITS").is_ok() {
                let logit_data = logits.as_f32().unwrap();
                let mut indexed: Vec<(usize, f32)> =
                    logit_data.iter().copied().enumerate().collect();
                indexed.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
                let step = self.tokens.len();
                let mut top5 = String::new();
                use std::fmt::Write as _;
                for (id, score) in indexed.iter().take(5) {
                    let tok_str = self
                        .engine
                        .tokenizer
                        .get_token(*id as u32)
                        .unwrap_or_default();
                    let _ = write!(top5, " {}({:.2})={:?}", id, score, tok_str);
                }
                let chosen_str = self
                    .engine
                    .tokenizer
                    .get_token(next_token)
                    .unwrap_or_default();
                tracing::debug!("step={step} top5:{top5} -> chosen={next_token}({chosen_str:?})");
            }

            // Check EOS
            if self.engine.tokenizer.is_eos(next_token) {
                return self.finish();
            }

            // Decode (streaming-aware: accumulates incomplete UTF-8 across tokens)
            let mut out = String::new();
            return match self.render.push(
                &self.engine.tokenizer,
                next_token,
                self.engine.chat_template.stop_patterns(),
                &mut out,
            ) {
                Ok(stopped) => {
                    self.tokens.push(next_token);
                    self.remaining -= 1;
                    if stopped {
                        self.done = true;
                        return (!out.is_empty()).then_some(Ok(out));
                    }
                    if out.is_empty() {
                        // Pending bytes, or held back as a possible
                        // stop-pattern prefix.
                        continue;
                    }
                    Some(Ok(out))
                }
                Err(e) => {
                    // The token's text is lost, so a stop pattern spanning it
                    // could never be seen: end the stream here, without
                    // adding the token to the history (as every other path).
                    self.done = true;
                    Some(Err(EngineError::Tokenizer(e)))
                }
            };
        }
    }
}

// ============================================================================
// ChatEngine
// ============================================================================

/// Spare positions kept free when the chat history is trimmed, so the next
/// turn is not immediately over the limit. (A fresh context's first-turn
/// prompt is checked against the hard limit.)
const CONTEXT_SLACK: usize = 100;

/// High-level chat engine that maintains conversation state.
///
/// Wraps an [`Engine`] with conversation history, context management,
/// and automatic chat template formatting.
pub struct ChatEngine {
    engine: Engine,
    system_prompt: String,
    conversation_tokens: Vec<u32>,
    ctx: InferenceContext,
    sampler: Sampler,
    is_first_turn: bool,
}

impl ChatEngine {
    /// Create a new chat engine from a loaded [`Engine`].
    pub fn new(engine: Engine, system_prompt: Option<String>) -> Self {
        let ctx = engine.create_inference_context();
        let sampler = Sampler::new(engine.sampler_config.clone(), engine.config.vocab_size);

        Self {
            system_prompt: system_prompt
                .unwrap_or_else(|| "You are a helpful AI assistant.".to_string()),
            conversation_tokens: Vec::new(),
            ctx,
            sampler,
            is_first_turn: true,
            engine,
        }
    }

    /// Get a reference to the underlying engine.
    pub fn engine(&self) -> &Engine {
        &self.engine
    }

    /// Get the current system prompt.
    pub fn system_prompt(&self) -> &str {
        &self.system_prompt
    }

    /// Get the number of tokens in the current conversation context.
    pub fn context_len(&self) -> usize {
        self.conversation_tokens.len()
    }

    /// Send a message and get the full response.
    pub fn chat(&mut self, message: &str) -> Result<String, EngineError> {
        self.chat_with_prefix(message, "")
    }

    /// Send a message and get the full response, with a prefix injected as the
    /// start of the assistant's reply. The prefix tokens are prefilled alongside
    /// the prompt tokens so the model continues from the prefix text. The prefix
    /// is prepended to the returned string.
    ///
    /// This is useful for forcing the model to start with a particular token
    /// sequence (e.g. `{` for JSON output).
    pub fn chat_with_prefix(&mut self, message: &str, prefix: &str) -> Result<String, EngineError> {
        let max_tokens = self.engine.engine_config.max_tokens;
        let mut response_text = String::new();

        // The prefix is appended to the formatted prompt so it becomes part
        // of the prefill.
        let Some(prefill_logits) = self.begin_turn(message, prefix, max_tokens)? else {
            self.is_first_turn = false;
            return Ok(self.prefix_only_reply(prefix));
        };
        // The prompt (with any first-turn header) is committed and in the
        // context: even if a decode step fails below, the next turn must not
        // add a second header.
        self.is_first_turn = false;
        if max_tokens == 0 {
            // The prompt is in the context; there is no budget for a reply
            // (as `chat_streaming` yields nothing).
            return Ok(self.prefix_only_reply(prefix));
        }
        let mut logits = prefill_logits;
        // The same renderer the streams use, so stop patterns, held-back
        // prefixes, leftover bytes and decode errors end every path alike.
        let patterns = self.engine.chat_template.stop_patterns();
        let (mut render, prefix_stopped) =
            ReplyRenderer::with_prefix(prefix, patterns, &mut response_text);
        if prefix_stopped {
            return Ok(self.finish_turn(response_text));
        }
        for step in 0..max_tokens {
            if step > 0 {
                let last_token = self
                    .conversation_tokens
                    .last()
                    .copied()
                    .unwrap_or_else(|| self.engine.tokenizer.special_tokens.seed_token());
                logits = self.engine.model.forward(&[last_token], &mut self.ctx)?;
            }
            let next_token = self.sampler.sample(&logits, &self.conversation_tokens);
            if self.engine.tokenizer.is_eos(next_token) {
                // Not committed to the conversation: no penalty for later turns.
                self.sampler.forget(next_token);
                break;
            }
            match render.push(
                &self.engine.tokenizer,
                next_token,
                patterns,
                &mut response_text,
            ) {
                Ok(stopped) => {
                    self.conversation_tokens.push(next_token);
                    if stopped {
                        break;
                    }
                }
                Err(e) => {
                    // Its text (and any stop pattern spanning it) is lost:
                    // end the turn with the reply so far, without committing
                    // or counting a token nobody saw.
                    tracing::warn!("chat turn stopped at a token that cannot be decoded: {e}");
                    self.sampler.forget(next_token);
                    break;
                }
            }
        }
        if let Some(rest) = render.finish(patterns) {
            response_text.push_str(&rest);
        }
        Ok(self.finish_turn(response_text))
    }

    /// How a generated reply leaves `chat_with_prefix`: the stop filter has
    /// already cut it, so it is only trimmed.
    fn finish_turn(&self, text: String) -> String {
        text.trim().to_string()
    }

    /// The reply of a turn that generated nothing: the prefix, cut at any
    /// stop pattern inside it, trimmed.
    fn prefix_only_reply(&self, prefix: &str) -> String {
        // The same seeding the generating path uses.
        let patterns = self.engine.chat_template.stop_patterns();
        let mut text = String::new();
        let (mut render, stopped) = ReplyRenderer::with_prefix(prefix, patterns, &mut text);
        if !stopped && let Some(rest) = render.finish(patterns) {
            text.push_str(&rest);
        }
        text.trim().to_string()
    }

    /// Send a message and stream the response token by token.
    ///
    /// Returns an iterator of `Result<String, EngineError>` where each item is
    /// a decoded token chunk.
    pub fn chat_streaming(&mut self, message: &str) -> Result<ChatStream<'_>, EngineError> {
        let max_tokens = self.engine.engine_config.max_tokens;

        // Batch-prefill all prompt tokens in a single forward pass.
        let prefill_logits = self.begin_turn(message, "", max_tokens)?;

        self.is_first_turn = false;

        Ok(ChatStream {
            chat_engine: self,
            remaining: max_tokens,
            // Nothing new to consume means nothing to continue from: the
            // conversation's last token is already in the context, and
            // forwarding it again would put the context ahead of it (as
            // `chat` returns early in the same case).
            done: prefill_logits.is_none(),
            render: ReplyRenderer::default(),
            prefill_logits,
            pending_error: None,
        })
    }

    /// Clear conversation history and reset context.
    pub fn clear_history(&mut self) {
        self.conversation_tokens.clear();
        self.ctx.reset();
        self.sampler.reset();
        self.is_first_turn = true;
    }

    /// Format and encode `message` (plus `prefix`, appended to the formatted
    /// prompt) for the next turn, make room in the context, append it to the
    /// conversation, and prefill every committed token the context has not
    /// consumed yet: the new prompt plus, when the previous turn ended on a
    /// stop pattern or `max_tokens`, its last committed token, which was
    /// never fed forward. Returns the prefill logits, or `None` when there
    /// was nothing to prefill. A failed prefill un-commits the prompt.
    ///
    /// A turn that opens a fresh context (the first turn, or one after a
    /// context-full reset) gets the first-turn prompt with the system prompt
    /// and BOS when that fits with `max_tokens`; otherwise the bare message
    /// with BOS (logged), and an error when not even that fits.
    fn begin_turn(
        &mut self,
        message: &str,
        prefix: &str,
        max_tokens: usize,
    ) -> Result<Option<crate::tensor::Tensor>, EngineError> {
        let limit = self.engine.config.max_seq_len;
        let add_bos = self.engine.add_bos;
        let encode = |this: &Self, first_turn: bool| -> Result<Vec<u32>, EngineError> {
            let formatted = if first_turn {
                this.engine
                    .chat_template
                    .format_first_turn(&this.system_prompt, message)
            } else {
                this.engine.chat_template.format_continuation(message)
            };
            Ok(this
                .engine
                .tokenizer
                .encode(&format!("{formatted}{prefix}"), first_turn && add_bos)?)
        };

        // Plan first, changing nothing, so a refused turn leaves the
        // conversation, context, sampler and first-turn flag as they were.
        // An empty conversation is a fresh context whatever the flag says.
        let first = self.is_first_turn || self.conversation_tokens.is_empty();
        let continuation = if first {
            None
        } else {
            Some(encode(self, false)?)
        };
        let overflow = continuation
            .as_ref()
            .and_then(|c| self.context_overflow(c.len(), max_tokens));
        let reset = overflow.is_some_and(|excess| excess >= self.conversation_tokens.len());
        let (new_tokens, as_first_turn) = if first || reset {
            // A fresh context: the first-turn prompt (system prompt, BOS)
            // when it fits with the budget; otherwise the bare message, still
            // with BOS; refused when not even that fits.
            let first_turn = encode(self, true)?;
            if first_turn.len() + max_tokens <= limit {
                (first_turn, true)
            } else {
                let mut bare = match continuation {
                    Some(c) => c,
                    None => encode(self, false)?,
                };
                if add_bos && let Some(bos) = self.engine.tokenizer.special_tokens.bos() {
                    bare.insert(0, bos);
                }
                if bare.len() + max_tokens > limit {
                    return Err(EngineError::Other(format!(
                        "the message ({} tokens) plus max_tokens ({max_tokens}) exceeds the \
                         context length ({limit})",
                        bare.len()
                    )));
                }
                tracing::warn!(
                    "the first-turn prompt (with system prompt) does not fit with max_tokens; \
                     continuing without the system prompt"
                );
                (bare, false)
            }
        } else {
            (continuation.unwrap_or_default(), false)
        };

        // Apply. When the history is trimmed or reset, keep a copy of it so a
        // failed prefill can give it back.
        let first_before = self.is_first_turn;
        let prior_history = overflow.map(|_| self.conversation_tokens.clone());
        if reset {
            tracing::warn!("Context full, resetting conversation");
            self.conversation_tokens.clear();
            self.ctx.reset();
            // The penalties described the dropped history.
            self.sampler.reset();
        } else if let Some(excess) = overflow {
            self.trim_history(excess);
        }
        if first || reset {
            self.is_first_turn = as_first_turn;
        }
        let (committed_from, position_before) = (self.conversation_tokens.len(), self.ctx.position);
        self.conversation_tokens.extend(&new_tokens);
        let consumed = self.ctx.position.min(self.conversation_tokens.len());
        if consumed == self.conversation_tokens.len() {
            return Ok(None);
        }
        match forward_prefill(
            self.engine.model.as_ref(),
            &self.conversation_tokens[consumed..],
            &mut self.ctx,
            PREFILL_CHUNK,
        ) {
            Ok(logits) => Ok(Some(logits)),
            Err(e) => {
                // Do not keep a prompt the model never consumed: the next
                // turn would prefill it again (with a second first-turn
                // header when this was the first turn).
                self.is_first_turn = first_before;
                match prior_history {
                    // The history was trimmed or reset first, which cannot be
                    // undone in the context: give the conversation back and
                    // start the context afresh, so the next turn re-prefills
                    // what still fits.
                    Some(history) => {
                        self.conversation_tokens = history;
                        self.ctx.reset();
                    }
                    None => {
                        self.conversation_tokens.truncate(committed_from);
                        if self.engine.model.supports_speculative_rollback() {
                            self.ctx.rewind_to(position_before);
                        } else {
                            // Recurrent (or other non-KV) state cannot be
                            // rewound past the partial prefill: rebuild the
                            // context from the kept conversation next turn.
                            self.ctx.reset();
                        }
                    }
                }
                Err(e)
            }
        }
    }

    /// How many history tokens must go for `new_token_count` prompt tokens
    /// plus `max_gen_tokens` to fit, keeping [`CONTEXT_SLACK`] spare; `None`
    /// when everything fits. An excess of at least the history length means
    /// a full reset.
    fn context_overflow(&self, new_token_count: usize, max_gen_tokens: usize) -> Option<usize> {
        let total_len = self.conversation_tokens.len() + new_token_count + max_gen_tokens;
        let max = self.engine.config.max_seq_len;
        (total_len > max).then(|| total_len - max + CONTEXT_SLACK)
    }

    /// Drop the oldest `excess` history tokens from the conversation and
    /// the context.
    ///
    /// Trimming keeps the sampler's penalty counts: they count sampled
    /// tokens, not conversation positions, so there is no exact per-token
    /// undo for the dropped prefix. A full reset clears them.
    fn trim_history(&mut self, excess: usize) {
        tracing::info!("Trimming {} tokens from context", excess);
        self.conversation_tokens.drain(..excess);
        self.ctx.kv_cache.shift_left(excess);
        self.ctx.position = self.ctx.position.saturating_sub(excess);
    }
}

// ============================================================================
// Chat streaming
// ============================================================================

/// Iterator that yields chat response tokens as strings.
///
/// Created by [`ChatEngine::chat_streaming`].
pub struct ChatStream<'a> {
    chat_engine: &'a mut ChatEngine,
    remaining: usize,
    done: bool,
    /// Decode, partial-UTF-8 and stop-pattern state (see [`ReplyRenderer`]).
    render: ReplyRenderer,
    /// Logits from the batched prefill pass; consumed on the first `next()` call.
    prefill_logits: Option<crate::tensor::Tensor>,
    /// An error to yield on the next call, after the held-back text that
    /// preceded it.
    pending_error: Option<EngineError>,
}

impl ChatStream<'_> {
    /// End of stream: decode leftover partial UTF-8 bytes (lossily), run them
    /// through the stop filter, and release what it held back; nothing after
    /// a stop pattern or an error.
    fn finish(&mut self) -> Option<Result<String, EngineError>> {
        self.done = true;
        self.render
            .finish(self.chat_engine.engine.chat_template.stop_patterns())
            .map(Ok)
    }
}

impl<'a> Iterator for ChatStream<'a> {
    type Item = Result<String, EngineError>;

    fn next(&mut self) -> Option<Self::Item> {
        if let Some(e) = self.pending_error.take() {
            return Some(Err(e));
        }
        loop {
            if self.done || self.remaining == 0 {
                return self.finish();
            }

            // On the first call, use the prefill logits (no extra forward pass).
            // On subsequent calls, run the standard single-token decode.
            let logits = if let Some(prefill) = self.prefill_logits.take() {
                prefill
            } else {
                let last_token = self
                    .chat_engine
                    .conversation_tokens
                    .last()
                    .copied()
                    .unwrap_or_else(|| {
                        self.chat_engine
                            .engine
                            .tokenizer
                            .special_tokens
                            .seed_token()
                    });

                match self
                    .chat_engine
                    .engine
                    .model
                    .forward(&[last_token], &mut self.chat_engine.ctx)
                {
                    Ok(l) => l,
                    Err(e) => {
                        // Held-back text first (real output), then the error.
                        self.done = true;
                        let patterns = self.chat_engine.engine.chat_template.stop_patterns();
                        if let Some(rest) = self.render.finish(patterns) {
                            self.pending_error = Some(EngineError::Model(e));
                            return Some(Ok(rest));
                        }
                        return Some(Err(EngineError::Model(e)));
                    }
                }
            };

            let next_token = self
                .chat_engine
                .sampler
                .sample(&logits, &self.chat_engine.conversation_tokens);

            // Check for EOS
            if self.chat_engine.engine.tokenizer.is_eos(next_token) {
                // The EOS ends the turn without joining the conversation, so it
                // must not carry a penalty into the next one.
                self.chat_engine.sampler.forget(next_token);
                return self.finish();
            }

            let mut out = String::new();
            return match self.render.push(
                &self.chat_engine.engine.tokenizer,
                next_token,
                self.chat_engine.engine.chat_template.stop_patterns(),
                &mut out,
            ) {
                Ok(stopped) => {
                    self.chat_engine.conversation_tokens.push(next_token);
                    if stopped {
                        self.done = true;
                        return (!out.is_empty()).then_some(Ok(out));
                    }
                    self.remaining -= 1;
                    if out.is_empty() {
                        // Pending bytes, or held back as a possible
                        // stop-pattern prefix.
                        continue;
                    }
                    Some(Ok(out))
                }
                Err(e) => {
                    // The token's text is lost, so a stop pattern spanning it
                    // could never be seen: end the stream here, without
                    // committing (or counting) a token nobody saw.
                    self.chat_engine.sampler.forget(next_token);
                    self.done = true;
                    Some(Err(EngineError::Tokenizer(e)))
                }
            };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A prompt ending in EOS has nothing to generate, but a lone BOS that
    /// shares its id with EOS (`<|endoftext|>`) is a start, not an end.
    #[test]
    fn ends_in_eos_exempts_a_lone_bos() {
        use crate::tokenizer::TokenType;
        let vocab = ["<|endoftext|>", "a"];
        let mut tok = Tokenizer::for_test(&vocab, vec![TokenType::Normal; vocab.len()]);
        tok.special_tokens.bos_token_id = 0;
        tok.special_tokens.eos_token_id = 0;
        assert!(!ends_in_eos(&tok, &[0]), "a lone BOS generates");
        assert!(ends_in_eos(&tok, &[1, 0]));
        assert!(!ends_in_eos(&tok, &[0, 1]));
        assert!(!ends_in_eos(&tok, &[]));
    }

    /// generation_config.json's EOS array: the tokenizer's own EOS stays
    /// primary when listed, and every listed id ends generation.
    #[test]
    fn generation_eos_array_keeps_the_named_eos_and_stops_on_all() {
        let json = r#"{
            "model": {"type": "BPE", "vocab": {"a": 0, "<|end_of_text|>": 1, "<|eom|>": 2, "<|eot_id|>": 3}, "merges": []},
            "added_tokens": []
        }"#;
        let mut tok = Tokenizer::from_hf_json_str(json).unwrap();
        tok.special_tokens.eos_token_id = 3;
        apply_generation_eos(&mut tok, &serde_json::json!([1, 2, 3]));
        assert_eq!(tok.special_tokens.eos(), Some(3));
        assert_eq!(tok.extra_eos_ids(), &[1, 2]);
        assert!(tok.is_eos(1) && tok.is_eos(2) && tok.is_eos(3));
        assert!(!tok.is_eos(0));

        // No EOS yet: the first listed id is primary.
        let mut tok = Tokenizer::from_hf_json_str(json).unwrap();
        tok.special_tokens.eos_token_id = crate::tokenizer::NO_TOKEN;
        apply_generation_eos(&mut tok, &serde_json::json!(2));
        assert_eq!(tok.special_tokens.eos(), Some(2));
        assert!(tok.extra_eos_ids().is_empty());

        // An EOS the list omits stays a stop id behind the listed primary.
        let mut tok = Tokenizer::from_hf_json_str(json).unwrap();
        tok.special_tokens.eos_token_id = 3;
        apply_generation_eos(&mut tok, &serde_json::json!(1));
        assert_eq!(tok.special_tokens.eos(), Some(1));
        assert_eq!(tok.extra_eos_ids(), &[3]);
        assert!(!tok.is_eos(crate::tokenizer::NO_TOKEN));

        // Out-of-vocabulary or wrapping ids are refused; the EOS is kept.
        let mut tok = Tokenizer::from_hf_json_str(json).unwrap();
        tok.special_tokens.eos_token_id = 3;
        apply_generation_eos(&mut tok, &serde_json::json!([99, 4294967298u64]));
        assert_eq!(tok.special_tokens.eos(), Some(3));
        assert!(tok.extra_eos_ids().is_empty());
    }

    const GIB: u64 = 1024 * 1024 * 1024;
    const MILLION_CTX: usize = 1_048_576;

    /// The headline case: a model whose cache is cheap per position gets its
    /// FULL advertised context, a million tokens included. A fixed default
    /// constant could never do this.
    #[test]
    fn a_cheap_kv_cache_gets_the_models_full_million_token_context() {
        // 1 KiB per position across all layers, 128 GiB free.
        assert_eq!(
            effective_context_len(None, MILLION_CTX, 1024, 128 * GIB),
            MILLION_CTX
        );
    }

    /// The other half: an MLA cache costing megabytes per position is bounded
    /// to what the host holds. GLM-5.x is 78 layers of eagerly-allocated
    /// `[num_heads, max_seq, qk_head_dim]`, so a fixed 8192 would have OOMed
    /// exactly as the unbounded model maximum did.
    #[test]
    fn an_expensive_mla_cache_is_bounded_to_what_memory_holds() {
        let got = effective_context_len(None, MILLION_CTX, 12 * 1024 * 1024, 122 * GIB);
        assert!(
            got > MIN_AUTO_CONTEXT_LEN && got < 8192,
            "12 MiB/position against 122 GiB must land well below both the model \
             maximum and a fixed 8192 default, got {got}"
        );
    }

    /// The memory-derived size is a default, not a ceiling: an explicit request
    /// is honoured even when it exceeds what the budget would have picked.
    #[test]
    fn an_explicit_context_length_wins_over_the_memory_derived_size() {
        assert_eq!(
            effective_context_len(Some(65_536), MILLION_CTX, 12 * 1024 * 1024, 122 * GIB),
            65_536
        );
    }

    /// A request above what the model supports is clamped to the model: the KV
    /// cache cannot address positions the model has no RoPE table for.
    #[test]
    fn an_explicit_request_above_the_model_maximum_is_clamped_to_the_model() {
        assert_eq!(
            effective_context_len(Some(200_000), 32_768, 1024, 128 * GIB),
            32_768
        );
    }

    /// `0` is the explicit opt-out: the model's advertised maximum regardless
    /// of what memory says.
    #[test]
    fn an_explicit_zero_opts_out_of_memory_derived_sizing() {
        assert_eq!(
            effective_context_len(Some(0), MILLION_CTX, 12 * 1024 * 1024, GIB),
            MILLION_CTX
        );
    }

    /// A host too small for even the floor still gets the floor. Failing loudly
    /// at allocation beats handing back a window too short to hold a prompt.
    #[test]
    fn a_host_too_small_for_the_floor_still_gets_the_floor() {
        assert_eq!(
            effective_context_len(None, MILLION_CTX, 12 * 1024 * 1024, GIB / 4),
            MIN_AUTO_CONTEXT_LEN
        );
    }

    /// The floor must not raise a small model above its own maximum, which
    /// would also make `clamp` panic on an inverted range.
    #[test]
    fn a_model_advertising_less_than_the_floor_keeps_its_own_maximum() {
        assert_eq!(
            effective_context_len(None, 256, 12 * 1024 * 1024, GIB / 4),
            256
        );
    }

    /// The dense estimate must use the dimension the cache ACTUALLY allocates.
    /// `build_kv_cache` passes `config.key_length` to `KVCache::with_value_dim`, and
    /// `key_length` is read independently from GGUF metadata
    /// (`{arch}.attention.key_length`) rather than derived from `head_dim`.
    /// Using `head_dim` under-counts whenever `key_length` is larger, which
    /// over-grants context and allocates a cache too big for memory — the very
    /// OOM this module exists to prevent.
    #[test]
    fn the_dense_estimate_uses_the_dimension_the_cache_actually_allocates() {
        let cfg = ModelConfig {
            num_layers: 32,
            num_kv_heads: 8,
            head_dim: 64,
            key_length: 128,
            ..Default::default()
        };
        assert_eq!(
            kv_bytes_per_position(&cfg, &[], false),
            32 * 2 * 8 * 128 * 4,
            "must size on key_length (128), not head_dim (64)"
        );
    }

    /// V is priced at `value_length`, which can differ from `key_length`, and
    /// recurrent layers, which never allocate a KV slot, are not priced.
    #[test]
    fn the_dense_estimate_prices_value_length_and_skips_recurrent_layers() {
        let cfg = ModelConfig {
            num_layers: 4,
            num_kv_heads: 2,
            key_length: 128,
            value_length: 256,
            ..Default::default()
        };
        assert_eq!(
            kv_bytes_per_position(&cfg, &[], false),
            4 * 2 * (128 + 256) * 4
        );
        let hybrid = [true, true, true, false];
        assert_eq!(
            kv_bytes_per_position(&cfg, &hybrid, false),
            2 * (128 + 256) * 4
        );
        // The estimate is exactly what a context of that length allocates.
        let mut one = cfg.clone();
        one.max_seq_len = 1;
        assert_eq!(
            kv_bytes_per_position(&cfg, &hybrid, false),
            crate::model::kv_cache_bytes(&one, &hybrid)
        );
    }

    /// The CUDA engine allocates every attention layer's K/V and ignores
    /// `kv_source_layer`, so the GPU estimate must not discount shared slots.
    #[test]
    fn the_gpu_estimate_prices_shared_slots() {
        let layer = |kv_heads: usize, head_dim: usize| crate::model::AttentionLayerConfig {
            layer_type: crate::model::AttentionLayerType::Global,
            head_dim,
            num_kv_heads: kv_heads,
            rope_freq_base: 10_000.0,
            rope_dims: head_dim,
            sliding_window: 0,
        };
        let cfg = ModelConfig {
            num_layers: 3,
            attention_layer_configs: Some(vec![layer(8, 128), layer(8, 128), layer(4, 64)]),
            kv_source_layer: Some(vec![0, 0, 2]),
            ..Default::default()
        };
        let cpu = 2 * 8 * 128 * 4 + 2 * 4 * 64 * 4;
        assert_eq!(kv_bytes_per_position(&cfg, &[], false), cpu);
        assert_eq!(
            kv_bytes_per_position(&cfg, &[], true),
            cpu + 2 * 8 * 128 * 4
        );
    }

    /// Qwen4Exp keeps K, V and the QSA indexer keys per attention layer in
    /// its own cache; recurrent layers have none.
    #[test]
    fn the_qwen4exp_estimate_prices_its_own_attention_cache() {
        let cfg = ModelConfig {
            num_layers: 4,
            num_kv_heads: 2,
            key_length: 16,
            value_length: 16,
            qsa: Some(crate::model::QsaConfig {
                index_n_heads: 4,
                index_head_dim: 32,
                index_top_k: 64,
            }),
            qwen4exp: Some(crate::model::Qwen4ExpConfig {
                recurrent_layers: vec![true, false, true, false],
                compress_ratios: vec![0, 4, 0, 0],
                ..Default::default()
            }),
            ..Default::default()
        };
        // Layer 1: K+V plus a 32-wide indexer; layer 3: K+V plus width 1.
        let expect = ((2 * 32 + 32) + (2 * 32 + 1)) * 4;
        assert_eq!(kv_bytes_per_position(&cfg, &[], false), expect);
    }

    /// V is allocated at `value_length`, so a model whose value width
    /// differs from its key width is budgeted at `key_length + value_length`.
    #[test]
    fn the_dense_estimate_counts_v_at_its_own_width() {
        let cfg = ModelConfig {
            num_layers: 2,
            num_kv_heads: 4,
            key_length: 192,
            value_length: 128,
            ..Default::default()
        };
        assert_eq!(
            kv_bytes_per_position(&cfg, &[], false),
            2 * 4 * (192 + 128) * 4
        );
        // And it matches what the cache the forward uses actually allocates.
        let cfg = ModelConfig {
            max_seq_len: 8,
            ..cfg
        };
        let cache = crate::model::build_kv_cache_for_test(&cfg);
        assert_eq!(
            kv_bytes_per_position(&cfg, &[], false),
            (cache.memory_usage() / cfg.max_seq_len) as u64
        );
    }

    /// A heterogeneous cache allocates only for layers that OWN their slot
    /// (`kv_source_layer[i] == i`); sharing layers index into another layer's
    /// tensors. Counting every layer would over-count and needlessly shrink
    /// the context.
    #[test]
    fn a_heterogeneous_cache_counts_only_layers_owning_their_slot() {
        let layer = |kv_heads: usize, head_dim: usize| crate::model::AttentionLayerConfig {
            layer_type: crate::model::AttentionLayerType::Global,
            head_dim,
            num_kv_heads: kv_heads,
            rope_freq_base: 10_000.0,
            rope_dims: head_dim,
            sliding_window: 0,
        };
        let cfg = ModelConfig {
            num_layers: 3,
            attention_layer_configs: Some(vec![layer(8, 128), layer(8, 128), layer(4, 64)]),
            // Layer 1 shares layer 0's slot, so only 0 and 2 allocate.
            kv_source_layer: Some(vec![0, 0, 2]),
            ..Default::default()
        };
        let expect = 2 * 8 * 128 * 4 + 2 * 4 * 64 * 4;
        assert_eq!(kv_bytes_per_position(&cfg, &[], false), expect);
    }

    /// A degenerate config (no layers, or no KV dims) yields a zero
    /// per-position cost. The guard must return the model maximum rather than
    /// dividing by zero, which panics.
    #[test]
    fn a_zero_cost_cache_returns_the_model_maximum_without_dividing_by_zero() {
        assert_eq!(
            effective_context_len(None, MILLION_CTX, 0, 128 * GIB),
            MILLION_CTX
        );
    }

    /// Zero available memory truncates the budget to zero; the floor still
    /// applies rather than yielding a zero-length context.
    #[test]
    fn zero_available_memory_still_yields_the_floor() {
        assert_eq!(
            effective_context_len(None, MILLION_CTX, 1024, 0),
            MIN_AUTO_CONTEXT_LEN
        );
    }

    /// The resolver is pure, but the fix is the WRITE-BACK: nothing else in the
    /// engine bounds the KV cache. Without this test the whole body of
    /// `clamp_context_len_with` can be emptied and every other test stays
    /// green -- which is exactly how the first attempt at this fix landed in
    /// the wrong loader and still passed.
    #[test]
    fn clamp_context_len_writes_the_bound_back_into_the_config() {
        let mut cfg = ModelConfig {
            max_seq_len: MILLION_CTX,
            num_layers: 32,
            num_kv_heads: 8,
            key_length: 128,
            ..Default::default()
        };
        clamp_context_len_with(&mut cfg, Some(4096), 128 * GIB, &[], false);
        assert_eq!(
            cfg.max_seq_len, 4096,
            "an explicit request must be written back"
        );

        let mut opted_out = ModelConfig {
            max_seq_len: MILLION_CTX,
            ..Default::default()
        };
        clamp_context_len_with(&mut opted_out, Some(0), GIB / 4, &[], false);
        assert_eq!(
            opted_out.max_seq_len, MILLION_CTX,
            "--ctx-len 0 must leave the model maximum untouched"
        );
    }

    /// MLA and dense caches differ by orders of magnitude per position, which
    /// is the whole reason sizing has to be architecture-aware.
    #[test]
    fn mla_costs_far_more_per_position_than_a_dense_cache() {
        let dense = ModelConfig {
            num_layers: 32,
            num_kv_heads: 8,
            key_length: 128,
            ..Default::default()
        };
        let mla = ModelConfig {
            num_layers: 32,
            num_heads: 128,
            mla: crate::model::MlaConfig {
                kv_lora_rank: 512,
                qk_nope_head_dim: 128,
                qk_rope_head_dim: 64,
                v_head_dim: 128,
                ..Default::default()
            },
            ..Default::default()
        };
        assert!(
            mla.mla.is_active(),
            "fixture must take the MLA branch or this test silently compares two \
             dense costs"
        );
        assert!(!dense.mla.is_active(), "dense fixture must not be MLA");

        let dense_cost = kv_bytes_per_position(&dense, &[], false);
        let mla_cost = kv_bytes_per_position(&mla, &[], false);
        assert_eq!(dense_cost, 32 * 2 * 8 * 128 * 4);
        assert_eq!(mla_cost, 32 * 128 * (192 + 128) * 4);
        assert!(
            mla_cost > dense_cost * 10,
            "MLA ({mla_cost}) must dwarf dense ({dense_cost}); sizing both with \
             one formula is what makes a fixed default wrong in both directions"
        );
    }

    /// GPU streaming requires the `cuda` feature (phase 5). On non-CUDA
    /// builds, `--streaming --gpu` previously panicked deep in the load path
    /// (a `.expect` in the CUDA DeepSeek dequant path, or a mid-generation
    /// panic on the generic GPU path) instead of failing fast with a config
    /// error. This check must run before any model file I/O, so a bogus
    /// `model_path` is enough to prove it fires first. Under `--features
    /// cuda` this combination is now permitted (see phase5_guard_tests), so
    /// this test only asserts the rejection on the default (no-cuda) build.
    #[test]
    fn streaming_with_gpu_fails_fast_as_config_error() {
        if cfg!(feature = "cuda") {
            return;
        }

        let config = EngineConfig {
            model_path: "/nonexistent/path/does-not-exist.gguf".into(),
            use_gpu: true,
            streaming: Some(crate::model::streaming::StreamingConfig {
                enabled: true,
                ..Default::default()
            }),
            ..Default::default()
        };

        let err = Engine::load(config)
            .err()
            .expect("streaming + gpu must be rejected");
        match err {
            EngineError::Other(msg) => {
                assert!(
                    msg.contains("requires the `cuda` feature"),
                    "expected a cuda-feature explanation, got: {msg}"
                );
            }
            other => panic!("expected EngineError::Other, got: {other:?}"),
        }
    }

    /// Streaming without GPU, or GPU without streaming, must not trip the
    /// new check (they should fail later, on the missing model file, not
    /// on the streaming/GPU guard).
    #[test]
    fn streaming_without_gpu_is_not_rejected_by_the_gpu_guard() {
        let config = EngineConfig {
            model_path: "/nonexistent/path/does-not-exist.gguf".into(),
            use_gpu: false,
            streaming: Some(crate::model::streaming::StreamingConfig {
                enabled: true,
                ..Default::default()
            }),
            ..Default::default()
        };

        let err = Engine::load(config)
            .err()
            .expect("bogus model path must still fail");
        if let EngineError::Other(msg) = &err {
            assert!(
                !msg.contains("CPU-only"),
                "the gpu guard should not fire when use_gpu is false"
            );
        }
    }

    /// Writes the smallest possible loadable Qwen3-MoE-shaped GGUF: 1 layer,
    /// hidden=8, 2 heads, 2 routed experts (top-1), F32 throughout. Only
    /// used to prove the non-streaming load path never populates
    /// `expert_store()`, so it deliberately skips anything not required for
    /// `Engine::load_gguf` to succeed.
    fn write_tiny_moe_gguf_for_engine_test() -> (tempfile::TempDir, std::path::PathBuf) {
        use crate::gguf::{GgmlType, GgufBuilder, MetadataArray, MetadataValue, TensorToWrite};

        const HIDDEN: usize = 8;
        const N_HEADS: usize = 2;
        const N_LAYERS: usize = 1;
        const VOCAB: usize = 16;
        const NUM_EXPERTS: usize = 2;
        const TOP_K: usize = 1;
        const EXPERT_FFN: usize = 8;

        fn f32_bytes(vals: &[f32]) -> Vec<u8> {
            vals.iter().flat_map(|f| f.to_le_bytes()).collect()
        }
        fn gen_vals(n: usize, seed: u32) -> Vec<f32> {
            (0..n)
                .map(|i| {
                    let x = (i as f32) * 0.7 + (seed as f32) * 1.3;
                    0.02 * x.sin()
                })
                .collect()
        }

        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("tiny_moe.gguf");
        let head_dim = HIDDEN / N_HEADS;
        let arch = "qwen3moe";

        let mut b = GgufBuilder::new()
            .version(3)
            .architecture(arch)
            .metadata(
                format!("{arch}.embedding_length"),
                MetadataValue::Uint32(HIDDEN as u32),
            )
            .metadata(
                format!("{arch}.block_count"),
                MetadataValue::Uint32(N_LAYERS as u32),
            )
            .metadata(
                format!("{arch}.attention.head_count"),
                MetadataValue::Uint32(N_HEADS as u32),
            )
            .metadata(
                format!("{arch}.attention.head_count_kv"),
                MetadataValue::Uint32(N_HEADS as u32),
            )
            .metadata(
                format!("{arch}.feed_forward_length"),
                MetadataValue::Uint32((HIDDEN * 2) as u32),
            )
            .metadata(
                format!("{arch}.expert_count"),
                MetadataValue::Uint32(NUM_EXPERTS as u32),
            )
            .metadata(
                format!("{arch}.expert_used_count"),
                MetadataValue::Uint32(TOP_K as u32),
            )
            .metadata(
                format!("{arch}.expert_feed_forward_length"),
                MetadataValue::Uint32(EXPERT_FFN as u32),
            )
            .metadata(
                "tokenizer.ggml.tokens",
                MetadataValue::Array(MetadataArray {
                    values: (0..VOCAB)
                        .map(|i| MetadataValue::String(format!("<tok{i}>")))
                        .collect(),
                }),
            );

        b = b.tensor(TensorToWrite::new(
            "token_embd.weight",
            vec![HIDDEN as u64, VOCAB as u64],
            GgmlType::F32,
            f32_bytes(&gen_vals(HIDDEN * VOCAB, 1)),
        ));
        b = b.tensor(TensorToWrite::new(
            "output_norm.weight",
            vec![HIDDEN as u64],
            GgmlType::F32,
            f32_bytes(&[1.0f32; HIDDEN]),
        ));
        b = b.tensor(TensorToWrite::new(
            "output.weight",
            vec![HIDDEN as u64, VOCAB as u64],
            GgmlType::F32,
            f32_bytes(&gen_vals(HIDDEN * VOCAB, 2)),
        ));

        for l in 0..N_LAYERS {
            let seed = 100 * (l as u32 + 1);
            b = b.tensor(TensorToWrite::new(
                format!("blk.{l}.attn_norm.weight"),
                vec![HIDDEN as u64],
                GgmlType::F32,
                f32_bytes(&[1.0f32; HIDDEN]),
            ));
            b = b.tensor(TensorToWrite::new(
                format!("blk.{l}.attn_q.weight"),
                vec![HIDDEN as u64, (N_HEADS * head_dim) as u64],
                GgmlType::F32,
                f32_bytes(&gen_vals(HIDDEN * N_HEADS * head_dim, seed + 1)),
            ));
            b = b.tensor(TensorToWrite::new(
                format!("blk.{l}.attn_k.weight"),
                vec![HIDDEN as u64, (N_HEADS * head_dim) as u64],
                GgmlType::F32,
                f32_bytes(&gen_vals(HIDDEN * N_HEADS * head_dim, seed + 2)),
            ));
            b = b.tensor(TensorToWrite::new(
                format!("blk.{l}.attn_v.weight"),
                vec![HIDDEN as u64, (N_HEADS * head_dim) as u64],
                GgmlType::F32,
                f32_bytes(&gen_vals(HIDDEN * N_HEADS * head_dim, seed + 3)),
            ));
            b = b.tensor(TensorToWrite::new(
                format!("blk.{l}.attn_output.weight"),
                vec![(N_HEADS * head_dim) as u64, HIDDEN as u64],
                GgmlType::F32,
                f32_bytes(&gen_vals(HIDDEN * N_HEADS * head_dim, seed + 4)),
            ));
            b = b.tensor(TensorToWrite::new(
                format!("blk.{l}.ffn_norm.weight"),
                vec![HIDDEN as u64],
                GgmlType::F32,
                f32_bytes(&[1.0f32; HIDDEN]),
            ));
            b = b.tensor(TensorToWrite::new(
                format!("blk.{l}.ffn_gate_inp.weight"),
                vec![HIDDEN as u64, NUM_EXPERTS as u64],
                GgmlType::F32,
                f32_bytes(&gen_vals(HIDDEN * NUM_EXPERTS, seed + 5)),
            ));

            let gate_vals: Vec<f32> = (0..NUM_EXPERTS)
                .flat_map(|e| gen_vals(HIDDEN * EXPERT_FFN, seed + 10 + e as u32))
                .collect();
            let up_vals: Vec<f32> = (0..NUM_EXPERTS)
                .flat_map(|e| gen_vals(HIDDEN * EXPERT_FFN, seed + 20 + e as u32))
                .collect();
            let down_vals: Vec<f32> = (0..NUM_EXPERTS)
                .flat_map(|e| gen_vals(EXPERT_FFN * HIDDEN, seed + 30 + e as u32))
                .collect();

            b = b.tensor(TensorToWrite::new(
                format!("blk.{l}.ffn_gate_exps.weight"),
                vec![HIDDEN as u64, EXPERT_FFN as u64, NUM_EXPERTS as u64],
                GgmlType::F32,
                f32_bytes(&gate_vals),
            ));
            b = b.tensor(TensorToWrite::new(
                format!("blk.{l}.ffn_up_exps.weight"),
                vec![HIDDEN as u64, EXPERT_FFN as u64, NUM_EXPERTS as u64],
                GgmlType::F32,
                f32_bytes(&up_vals),
            ));
            b = b.tensor(TensorToWrite::new(
                format!("blk.{l}.ffn_down_exps.weight"),
                vec![EXPERT_FFN as u64, HIDDEN as u64, NUM_EXPERTS as u64],
                GgmlType::F32,
                f32_bytes(&down_vals),
            ));
        }

        b.write_to_file(&path).expect("write tiny MoE gguf");
        (dir, path)
    }

    /// A first turn whose system prompt cannot fit with the generation
    /// budget falls back to the continuation form (with BOS) instead of
    /// overrunning the context, on the first try and on every retry.
    #[test]
    fn first_turn_that_cannot_fit_drops_the_system_prompt() {
        let (_dir, path) = write_tiny_moe_gguf_for_engine_test();
        let config = EngineConfig {
            model_path: path.to_string_lossy().into_owned(),
            max_tokens: 40,
            max_context_len: Some(64),
            temperature: 0.0,
            ..Default::default()
        };
        let engine = Engine::load(config).expect("tiny MoE fixture must load");
        assert_eq!(engine.config.max_seq_len, 64);
        let system = "<tok3>".repeat(40);
        let sys_id = engine.tokenizer().encode("<tok3>", false).unwrap()[0];
        let mut chat = ChatEngine::new(engine, Some(system));
        for _ in 0..2 {
            chat.chat("<tok4><tok5>").unwrap();
            // The model may emit the token itself; the 40-token system
            // prompt must not be there.
            let count = chat
                .conversation_tokens
                .iter()
                .filter(|&&t| t == sys_id)
                .count();
            assert!(
                count < 40,
                "the oversized system prompt was prefilled ({count})"
            );
            assert!(chat.conversation_tokens.len() <= 64);
            // Start a fresh context for the retry.
            chat.conversation_tokens.clear();
            chat.ctx.reset();
            chat.is_first_turn = true;
        }
        // A message that cannot fit even without the system prompt is
        // refused before anything is committed.
        let err = chat.chat(&"<tok4>".repeat(40)).unwrap_err();
        assert!(
            err.to_string().contains("exceeds the context length"),
            "{err}"
        );
        assert!(chat.conversation_tokens.is_empty());
        assert_eq!(chat.ctx.position, 0);
        assert!(
            chat.is_first_turn,
            "a refused turn must leave the next one a first turn"
        );

        // Mid-conversation, a refused oversized message leaves the history,
        // the context and the first-turn flag untouched.
        chat.chat("<tok4>").unwrap();
        let before = (
            chat.conversation_tokens.clone(),
            chat.ctx.position,
            chat.is_first_turn,
        );
        let err = chat.chat(&"<tok4>".repeat(40)).unwrap_err();
        assert!(
            err.to_string().contains("exceeds the context length"),
            "{err}"
        );
        assert_eq!(
            (
                chat.conversation_tokens.clone(),
                chat.ctx.position,
                chat.is_first_turn
            ),
            before
        );
    }

    /// `--mtp`/`--dspark` render their tokens like the plain loop: a stop
    /// pattern split across tokens cuts the reply, and an undecodable token
    /// ends it with what came before. A reply that only has a prefix is cut
    /// at a stop pattern inside the prefix, by the same filter.
    #[test]
    fn render_reply_and_prefix_reply_use_the_stop_filter() {
        let (dir, path) = write_tiny_moe_gguf_for_engine_test();
        let mut engine = Engine::load(EngineConfig {
            model_path: path.to_string_lossy().into_owned(),
            ..Default::default()
        })
        .expect("tiny MoE fixture must load");
        let tok_path = dir.path().join("tokenizer.json");
        std::fs::write(
            &tok_path,
            r#"{"model": {"type": "BPE", "vocab": {"<unk>":0,"<s>":1,"</s>":2,"Hi":3," Us":4,"er:":5,"x":6}, "merges": []}}"#,
        )
        .unwrap();
        engine.tokenizer = Tokenizer::from_hf_json(&tok_path).unwrap();
        engine.chat_template = ChatTemplate::None; // stop pattern "User:"
        assert_eq!(engine.render_reply(&[3, 6]), "Hix");
        assert_eq!(engine.render_reply(&[3, 4, 5, 6]).trim(), "Hi");
        // An out-of-range id ends the reply; text before it survives.
        assert_eq!(engine.render_reply(&[3, 6, 999, 3]), "Hix");

        let chat = ChatEngine::new(engine, None);
        assert_eq!(chat.prefix_only_reply("ab User: cd"), "ab");
        assert_eq!(chat.prefix_only_reply(" {"), "{");
    }

    /// A stop pattern split across pieces is never leaked: its leading
    /// fragment is held back and dropped once the pattern completes; text
    /// that turns out not to be a pattern is released; and the earliest
    /// pattern wins regardless of the order of the pattern list.
    #[test]
    fn stop_filter_holds_back_split_patterns() {
        let patterns = ["<|im_end|>", "<|im_start|>"];
        let mut f = StopFilter::default();
        let mut out = String::new();
        for piece in ["Hello", " wor", "ld<|im", "_end|> ignored"] {
            let (emit, stopped) = f.push(piece, &patterns);
            out.push_str(&emit);
            if stopped {
                break;
            }
        }
        assert_eq!(out, "Hello world");
        assert_eq!(f.flush(), None);

        // A held prefix that never completes is flushed at the end.
        let mut f = StopFilter::default();
        let (emit, stopped) = f.push("a <|im", &patterns);
        assert_eq!((emit.as_str(), stopped), ("a ", false));
        let (emit, _) = f.push("pressive", &patterns);
        assert_eq!(emit, "<|impressive");
        let (emit, _) = f.push(" <|", &patterns);
        assert_eq!(emit, " ");
        assert_eq!(f.flush().as_deref(), Some("<|"));

        // Memory stays bounded: only a pattern-length lookback is kept.
        let mut f = StopFilter::default();
        for _ in 0..1000 {
            let (emit, stopped) = f.push("word ", &patterns);
            assert_eq!((emit.as_str(), stopped), ("word ", false));
        }
        assert!(f.text.len() < 32, "kept {} bytes", f.text.len());
        // A pattern still straddling the kept lookback is caught.
        let (emit, stopped) = f.push("<|im_e", &patterns);
        assert_eq!((emit.as_str(), stopped), ("", false));
        let (emit, stopped) = f.push("nd|>", &patterns);
        assert_eq!((emit.as_str(), stopped), ("", true));

        // An empty pattern is not a stop pattern.
        let with_empty = ["", "<|im_end|>"];
        let mut f = StopFilter::default();
        assert_eq!(f.push("abc", &with_empty), ("abc".to_string(), false));

        // After an error nothing held back is released, by flush or push.
        let mut f = StopFilter::default();
        let _ = f.push("x <|", &patterns);
        f.abort();
        assert_eq!(f.flush(), None);
        assert!(f.aborted(), "an error is not a stop pattern");

        // Earliest match, not list order.
        let late_first = ["</s>", "<|im_end|>"];
        assert_eq!(
            earliest_stop_within(
                "x<|im_end|>y</s>",
                0,
                &late_first,
                max_stop_len(&late_first)
            ),
            Some(1)
        );
        assert_eq!(
            stop_safe_end("abc<", &late_first, max_stop_len(&late_first)),
            3
        );
        assert_eq!(
            stop_safe_end("abc", &late_first, max_stop_len(&late_first)),
            3
        );
    }

    /// A chat turn that ends on `max_tokens` leaves its last committed
    /// token unforwarded; the next turn must prefill it with the new prompt,
    /// so the context never falls more than that one token behind the
    /// conversation, whichever chat entry point is used.
    #[test]
    fn chat_turns_keep_the_context_in_step_with_the_conversation() {
        let (_dir, path) = write_tiny_moe_gguf_for_engine_test();
        let config = EngineConfig {
            model_path: path.to_string_lossy().into_owned(),
            max_tokens: 3,
            temperature: 0.0,
            ..Default::default()
        };
        let engine = Engine::load(config).expect("tiny MoE fixture must load");
        let prompt = "<tok3><tok4><tok5>";
        assert!(
            !engine.tokenizer().encode(prompt, false).unwrap().is_empty(),
            "the fixture tokenizer must encode the test prompt"
        );
        let mut chat = ChatEngine::new(engine, None);
        let behind = |chat: &ChatEngine| {
            chat.conversation_tokens.len() as isize - chat.ctx.position as isize
        };
        let mut lens = Vec::new();
        for turn in 0..4 {
            match turn % 3 {
                0 => {
                    chat.chat(prompt).unwrap();
                }
                1 => {
                    chat.chat_with_prefix(prompt, "<tok6>").unwrap();
                }
                _ => {
                    for piece in chat.chat_streaming(prompt).unwrap() {
                        piece.unwrap();
                    }
                }
            }
            let b = behind(&chat);
            assert!((0..=1).contains(&b), "turn {turn}: context behind by {b}");
            lens.push(chat.conversation_tokens.len());
        }
        assert!(
            lens.windows(2).all(|w| w[0] < w[1]),
            "turns must grow the conversation: {lens:?}"
        );
        // An empty prompt never re-forwards a consumed token: positions only
        // move forward, nothing committed is dropped, and the context ends
        // within one token of the conversation (never ahead of it).
        let (len_before, pos_before) = (chat.conversation_tokens.len(), chat.ctx.position);
        let was_behind = behind(&chat);
        for piece in chat.chat_streaming("").unwrap() {
            piece.unwrap();
        }
        let b = behind(&chat);
        assert!((0..=1).contains(&b), "empty prompt: context behind by {b}");
        assert!(chat.conversation_tokens.len() >= len_before);
        assert!(chat.ctx.position >= pos_before);
        if was_behind == 0 {
            assert_eq!(
                (chat.conversation_tokens.len(), chat.ctx.position),
                (len_before, pos_before),
                "nothing pending: an empty prompt must change nothing"
            );
        }
    }

    /// A non-streaming load (the overwhelmingly common case: `--streaming`
    /// not passed, `EngineConfig::streaming` left at its default `None`)
    /// must never populate `expert_store()`. `ModelLoader::set_streaming`
    /// is only called when `config.streaming` carries an enabled
    /// `StreamingConfig`; this exercises that seam end-to-end through a
    /// real (tiny) model load rather than asserting on the wiring alone.
    #[test]
    fn non_streaming_load_has_no_expert_store() {
        let (_dir, path) = write_tiny_moe_gguf_for_engine_test();
        let config = EngineConfig {
            model_path: path.to_string_lossy().into_owned(),
            ..Default::default()
        };
        assert!(config.streaming.is_none());

        let engine = Engine::load(config).expect("tiny MoE fixture must load");
        assert!(
            engine.expert_store().is_none(),
            "non-streaming load must not populate expert_store()"
        );
    }

    /// A streaming-enabled load of a SafeTensors directory must engage the
    /// expert store, mirroring the GGUF path's wiring at load_gguf.
    #[test]
    fn safetensors_streaming_load_engages_store() {
        use crate::model::streaming::{CacheMode, StreamingConfig};

        let (dir, _n) = crate::safetensors::loader::tests::write_tiny_moe_safetensors_fixture();
        // The fixture is loader-focused (Task 4) and has no tokenizer;
        // Engine::load_safetensors requires one, so supply a minimal BPE
        // tokenizer.json here rather than teaching the shared fixture about
        // tokenizers it doesn't otherwise need.
        std::fs::write(
            dir.path().join("tokenizer.json"),
            r#"{"model": {"type": "BPE", "vocab": {"<unk>":0,"<s>":1,"</s>":2,"a":3,"b":4,"c":5,"d":6,"e":7}, "merges": []}}"#,
        )
        .unwrap();
        let config = EngineConfig {
            model_path: dir.path().to_string_lossy().into_owned(),
            streaming: Some(StreamingConfig {
                enabled: true,
                cache: CacheMode::ViewOnly,
                ..Default::default()
            }),
            ..Default::default()
        };
        let engine = Engine::load(config).expect("tiny MoE safetensors fixture must load");
        assert!(engine.expert_store().is_some());
    }

    /// Minimal 2-layer dense-schedule V4 GGUF mirroring the loader-level
    /// `tiny_v4_gguf` fixture in `model::deepseek_v4` (hidden 8, 2 heads,
    /// q_lora 4, 1 group, 4 experts top-2, vocab 32, hc_mult 2, all F32),
    /// plus the tokenizer tokens `Engine::load_gguf` requires. Proves the
    /// V4 dispatch arm end to end rather than asserting on the wiring alone.
    fn write_tiny_v4_gguf_for_engine_test() -> (tempfile::TempDir, std::path::PathBuf) {
        use crate::gguf::{GgmlType, GgufBuilder, MetadataArray, MetadataValue, TensorToWrite};

        fn f32_bytes(vals: &[f32]) -> Vec<u8> {
            vals.iter().flat_map(|f| f.to_le_bytes()).collect()
        }
        fn varied(n: usize, seed: u32) -> Vec<f32> {
            (0..n)
                .map(|i| (((i * 2654435761 + seed as usize) % 2000) as f32) / 1000.0 - 1.0)
                .collect()
        }

        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("tiny_v4.gguf");
        let arch = "deepseek4";

        let b = GgufBuilder::new()
            .version(3)
            .architecture(arch)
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
                MetadataValue::Array(MetadataArray {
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
            )
            .metadata(
                "tokenizer.ggml.tokens",
                MetadataValue::Array(MetadataArray {
                    values: (0..32)
                        .map(|i| MetadataValue::String(format!("<tok{i}>")))
                        .collect(),
                }),
            );

        let mut b = b;
        let put = |b: GgufBuilder, name: String, dims: Vec<u64>, vals: Vec<f32>| {
            let bytes = f32_bytes(&vals);
            b.tensor(TensorToWrite::new(&name, dims, GgmlType::F32, bytes))
        };
        b = put(
            b,
            "token_embd.weight".into(),
            vec![8, 32],
            varied(8 * 32, 1),
        );
        b = put(b, "output_norm.weight".into(), vec![8], varied(8, 2));
        b = put(b, "output.weight".into(), vec![8, 32], varied(8 * 32, 3));
        b = put(b, "output_hc_fn.weight".into(), vec![16, 2], varied(32, 4));
        b = put(b, "output_hc_base.weight".into(), vec![2], varied(2, 5));
        b = put(b, "output_hc_scale.weight".into(), vec![1], vec![1.0]);
        for layer in 0..2 {
            let p = format!("blk.{layer}");
            let t = |n: &str| format!("{p}.{n}");
            let s = 100 * (layer as u32 + 1);
            b = put(b, t("attn_norm.weight"), vec![8], varied(8, s));
            b = put(b, t("attn_q_a.weight"), vec![8, 4], varied(32, s + 1));
            b = put(b, t("attn_q_a_norm.weight"), vec![4], varied(4, s + 2));
            b = put(b, t("attn_q_b.weight"), vec![4, 8], varied(32, s + 3));
            b = put(b, t("attn_kv.weight"), vec![8, 4], varied(32, s + 4));
            b = put(b, t("attn_kv_a_norm.weight"), vec![4], varied(4, s + 5));
            b = put(b, t("attn_sinks.weight"), vec![2], varied(2, s + 6));
            b = put(b, t("attn_output_a.weight"), vec![8, 2], varied(16, s + 7));
            b = put(b, t("attn_output_b.weight"), vec![2, 8], varied(16, s + 8));
            b = put(b, t("ffn_norm.weight"), vec![8], varied(8, s + 9));
            b = put(b, t("ffn_gate_inp.weight"), vec![8, 4], varied(32, s + 10));
            b = put(b, t("exp_probs_b.bias"), vec![4], varied(4, s + 11));
            b = put(
                b,
                t("ffn_gate_exps.weight"),
                vec![8, 8, 4],
                varied(256, s + 12),
            );
            b = put(
                b,
                t("ffn_up_exps.weight"),
                vec![8, 8, 4],
                varied(256, s + 13),
            );
            b = put(
                b,
                t("ffn_down_exps.weight"),
                vec![8, 8, 4],
                varied(256, s + 14),
            );
            b = put(
                b,
                t("ffn_gate_shexp.weight"),
                vec![8, 8],
                varied(64, s + 15),
            );
            b = put(b, t("ffn_up_shexp.weight"), vec![8, 8], varied(64, s + 16));
            b = put(
                b,
                t("ffn_down_shexp.weight"),
                vec![8, 8],
                varied(64, s + 17),
            );
            b = put(b, t("hc_attn_fn.weight"), vec![16, 8], varied(128, s + 18));
            b = put(b, t("hc_attn_base.weight"), vec![8], varied(8, s + 19));
            b = put(b, t("hc_attn_scale.weight"), vec![3], varied(3, s + 20));
            b = put(b, t("hc_ffn_fn.weight"), vec![16, 8], varied(128, s + 21));
            b = put(b, t("hc_ffn_base.weight"), vec![8], varied(8, s + 22));
            b = put(b, t("hc_ffn_scale.weight"), vec![3], varied(3, s + 23));
        }

        b.write_to_file(&path).expect("write tiny V4 gguf");
        (dir, path)
    }

    /// The V4 dispatch arm loads a real fixture through `Engine::load`.
    /// Without CUDA, `--gpu` pins the CPU backend and populates the V4
    /// cache; with CUDA the fused engine is attempted first and degrades
    /// through per-op to CPU when no device is usable. Either way forward
    /// must yield finite, non-zero vocab logits.
    #[test]
    fn v4_arm_loads_locally_on_cpu_backend() {
        let (_dir, path) = write_tiny_v4_gguf_for_engine_test();
        let config = EngineConfig {
            model_path: path.to_string_lossy().into_owned(),
            use_gpu: true,
            ..Default::default()
        };
        let engine = Engine::load(config).expect("tiny V4 fixture must load even with --gpu");
        let mut ctx = engine.create_inference_context();
        if !cfg!(feature = "cuda") {
            assert_eq!(
                engine.backend().name(),
                "cpu",
                "--gpu without CUDA must pin the CPU backend, got: {}",
                engine.backend().name()
            );
            assert!(
                ctx.mla_v4_cache.is_some(),
                "a CPU V4 engine must carry the V4 cache"
            );
        }
        let logits = engine
            .model()
            .forward(&[1, 2, 3], &mut ctx)
            .expect("V4 forward must run");
        assert_eq!(logits.shape(), vec![32]);
        let l = logits.as_f32().unwrap();
        assert!(l.iter().all(|v| v.is_finite()), "logits must be finite");
        assert!(l.iter().any(|v| *v != 0.0), "logits must not be all zero");
    }

    /// A V4 model with a cluster configured is refused by name before any
    /// cluster setup runs (the refusal fires ahead of `load_distributed`,
    /// so no cluster file, shards, or runtime are needed to observe it).
    #[test]
    fn v4_with_distributed_cluster_is_refused_before_setup() {
        let (_dir, path) = write_tiny_v4_gguf_for_engine_test();
        let config = EngineConfig {
            model_path: path.to_string_lossy().into_owned(),
            distributed_cluster: Some("/nonexistent/cluster.toml".into()),
            ..Default::default()
        };
        let err = Engine::load(config)
            .err()
            .expect("V4 + distributed must be refused");
        let msg = err.to_string();
        assert!(
            msg.contains("DeepSeek-V4") && msg.contains("distributed"),
            "the refusal must name the model and the mode, got: {msg}"
        );
    }

    /// Minimal 2-layer V41 GGUF with the bare `deepseek4` tensor names the
    /// Task 2 builder reads (ratios `[0, 2]`, kv/index source `[1]`,
    /// candidate source `1` so `uses_candidates` always reads a published
    /// mask, engram `[1]`, empty DSpark list). Weights mirror the
    /// `deepseek_v41` fixture but are actually read — Plan 2 dispatches to
    /// the real model.
    fn write_v41_forward_gguf_for_engine_test() -> (tempfile::TempDir, std::path::PathBuf) {
        use crate::gguf::{GgmlType, GgufBuilder, MetadataArray, MetadataValue, TensorToWrite};

        fn f32_bytes(vals: &[f32]) -> Vec<u8> {
            vals.iter().flat_map(|f| f.to_le_bytes()).collect()
        }
        fn varied(n: usize, seed: u32) -> Vec<f32> {
            (0..n)
                .map(|i| (((i * 2654435761 + seed as usize) % 2000) as f32) / 1000.0 - 1.0)
                .collect()
        }
        fn u32s(vals: &[u32]) -> MetadataValue {
            MetadataValue::Array(MetadataArray {
                values: vals.iter().map(|&v| MetadataValue::Uint32(v)).collect(),
            })
        }

        const H: usize = 8;
        const E: usize = 8;
        const NH: usize = 2;
        const HD: usize = 4;
        const QL: usize = 4;
        const NE: usize = 4;
        const V: usize = 32;
        const MULT: usize = 2;
        const GROUPS: usize = 1;
        const OLORA: usize = 2;
        const IH: usize = 2;
        const ID: usize = 2;

        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("tiny_v41.gguf");
        let hc_rows = MULT * H;
        let hc_mix = (2 + MULT) * MULT;

        let b = GgufBuilder::new()
            .version(3)
            .architecture("deepseek4")
            .metadata(
                "v41.source_repo",
                MetadataValue::String("deepseek-ai/DeepSeek-V4.1-Flash".into()),
            )
            .metadata("deepseek4.vocab_size", MetadataValue::Uint32(V as u32))
            .metadata(
                "deepseek4.embedding_length",
                MetadataValue::Uint32(H as u32),
            )
            .metadata("deepseek4.block_count", MetadataValue::Uint32(2))
            .metadata("deepseek4.context_length", MetadataValue::Uint32(64))
            .metadata(
                "deepseek4.attention.layer_norm_rms_epsilon",
                MetadataValue::Float32(1e-6),
            )
            .metadata(
                "deepseek4.attention.head_count",
                MetadataValue::Uint32(NH as u32),
            )
            .metadata(
                "deepseek4.attention.key_length",
                MetadataValue::Uint32(HD as u32),
            )
            .metadata(
                "deepseek4.attention.value_length",
                MetadataValue::Uint32(HD as u32),
            )
            .metadata("deepseek4.rope.dimension_count", MetadataValue::Uint32(2))
            .metadata("deepseek4.expert_count", MetadataValue::Uint32(NE as u32))
            .metadata("deepseek4.expert_used_count", MetadataValue::Uint32(2))
            .metadata(
                "deepseek4.expert_feed_forward_length",
                MetadataValue::Uint32(E as u32),
            )
            .metadata("deepseek4.expert_shared_count", MetadataValue::Uint32(1))
            .metadata(
                "deepseek4.attention.sliding_window",
                MetadataValue::Uint32(4),
            )
            .metadata("deepseek4.attention.compress_ratios", u32s(&[0, 2]))
            .metadata("deepseek4.attention.kv_source_layer_ids", u32s(&[1]))
            .metadata("deepseek4.attention.index_source_layer_ids", u32s(&[1]))
            .metadata(
                "deepseek4.attention.candidate_source_layer_id",
                MetadataValue::Uint32(1),
            )
            .metadata(
                "deepseek4.attention.candidate_topk_blocks",
                MetadataValue::Uint32(4),
            )
            .metadata(
                "deepseek4.attention.candidate_block_size",
                MetadataValue::Uint32(2),
            )
            .metadata(
                "deepseek4.attention.indexer.head_count",
                MetadataValue::Uint32(IH as u32),
            )
            .metadata(
                "deepseek4.attention.indexer.key_length",
                MetadataValue::Uint32(ID as u32),
            )
            .metadata(
                "deepseek4.attention.indexer.top_k",
                MetadataValue::Uint32(2),
            )
            .metadata(
                "deepseek4.attention.compress_rope_freq_base",
                MetadataValue::Float32(10000.0),
            )
            .metadata(
                "deepseek4.attention.output_group_count",
                MetadataValue::Uint32(GROUPS as u32),
            )
            .metadata(
                "deepseek4.attention.output_lora_rank",
                MetadataValue::Uint32(OLORA as u32),
            )
            .metadata("deepseek4.attention.engram_layer_ids", u32s(&[1]))
            .metadata("deepseek4.attention.dspark_target_layer_ids", u32s(&[]))
            .metadata(
                "tokenizer.ggml.tokens",
                MetadataValue::Array(MetadataArray {
                    values: (0..32)
                        .map(|i| MetadataValue::String(format!("<tok{i}>")))
                        .collect(),
                }),
            );

        let mut owned: Vec<(String, Vec<u64>, Vec<f32>)> = vec![
            (
                "token_embd".to_string(),
                vec![H as u64, V as u64],
                varied(H * V, 1),
            ),
            ("output_norm".to_string(), vec![H as u64], varied(H, 2)),
            (
                "output".to_string(),
                vec![H as u64, V as u64],
                varied(H * V, 3),
            ),
        ];
        for layer in 0..2 {
            let p = format!("blk.{layer}");
            let t = |n: &str| format!("{p}.{n}");
            owned.extend([
                (t("attn_norm"), vec![H as u64], varied(H, 10)),
                (t("attn_q_a"), vec![H as u64, QL as u64], varied(H * QL, 11)),
                (t("attn_q_a_norm"), vec![QL as u64], varied(QL, 12)),
                (
                    t("attn_q_b"),
                    vec![QL as u64, (NH * HD) as u64],
                    varied(QL * NH * HD, 13),
                ),
                (t("attn_kv"), vec![H as u64, HD as u64], varied(H * HD, 14)),
                (t("attn_kv_a_norm"), vec![HD as u64], varied(HD, 15)),
                (t("attn_sinks"), vec![NH as u64], varied(NH, 16)),
                (
                    t("attn_output_a"),
                    vec![(NH * HD / GROUPS) as u64, (GROUPS * OLORA) as u64],
                    varied(NH * HD * OLORA, 17),
                ),
                (
                    t("attn_output_b"),
                    vec![(GROUPS * OLORA) as u64, H as u64],
                    varied(GROUPS * OLORA * H, 18),
                ),
                (t("ffn_norm"), vec![H as u64], varied(H, 19)),
                (
                    t("ffn_gate_inp"),
                    vec![H as u64, NE as u64],
                    varied(H * NE, 20),
                ),
                (t("exp_probs_b"), vec![NE as u64], varied(NE, 21)),
                (t("exp_probs_b_vl"), vec![NE as u64], varied(NE, 22)),
                (
                    t("ffn_gate_exps"),
                    vec![H as u64, E as u64, NE as u64],
                    varied(H * E * NE, 23),
                ),
                (
                    t("ffn_up_exps"),
                    vec![H as u64, E as u64, NE as u64],
                    varied(H * E * NE, 24),
                ),
                (
                    t("ffn_down_exps"),
                    vec![E as u64, H as u64, NE as u64],
                    varied(E * H * NE, 25),
                ),
                (
                    t("ffn_gate_shexp"),
                    vec![H as u64, E as u64],
                    varied(H * E, 26),
                ),
                (
                    t("ffn_up_shexp"),
                    vec![H as u64, E as u64],
                    varied(H * E, 27),
                ),
                (
                    t("ffn_down_shexp"),
                    vec![E as u64, H as u64],
                    varied(E * H, 28),
                ),
                (
                    t("hc_attn_fn"),
                    vec![hc_rows as u64, hc_mix as u64],
                    varied(hc_rows * hc_mix, 29),
                ),
                (t("hc_attn_base"), vec![hc_mix as u64], varied(hc_mix, 30)),
                (t("hc_attn_scale"), vec![3], varied(3, 31)),
                (
                    t("hc_ffn_fn"),
                    vec![hc_rows as u64, hc_mix as u64],
                    varied(hc_rows * hc_mix, 32),
                ),
                (t("hc_ffn_base"), vec![hc_mix as u64], varied(hc_mix, 33)),
                (t("hc_ffn_scale"), vec![3], varied(3, 34)),
            ]);
            if layer == 1 {
                owned.extend([
                    (
                        t("attn_compressor_kv"),
                        vec![H as u64, HD as u64],
                        varied(H * HD, 35),
                    ),
                    (
                        t("attn_compressor_gate"),
                        vec![H as u64, HD as u64],
                        varied(H * HD, 36),
                    ),
                    (t("attn_compressor_norm"), vec![HD as u64], varied(HD, 37)),
                    (
                        t("indexer.attn_q_b"),
                        vec![QL as u64, (IH * ID) as u64],
                        varied(QL * IH * ID, 38),
                    ),
                    (
                        t("indexer.proj"),
                        vec![H as u64, IH as u64],
                        varied(H * IH, 39),
                    ),
                    (
                        t("indexer.attn_k"),
                        vec![HD as u64, ID as u64],
                        varied(HD * ID, 40),
                    ),
                    (t("indexer.k_norm"), vec![ID as u64], varied(ID, 41)),
                ]);
            }
        }
        let mut b = b;
        for (name, dims, values) in &owned {
            let bytes = f32_bytes(values);
            b = b.tensor(TensorToWrite::new(name, dims.clone(), GgmlType::F32, bytes));
        }
        b.write_to_file(&path).expect("write tiny V41 gguf");
        (dir, path)
    }

    /// The V41 dispatch arm loads the fixture through `Engine::load` on
    /// the CPU backend and runs a real forward: `[1, 2, 3]` yields finite,
    /// non-zero vocab logits (Task 5 e2e).
    #[test]
    fn v41_dispatch_runs_real_forward_on_cpu() {
        let (_dir, path) = write_v41_forward_gguf_for_engine_test();
        let engine = Engine::load(EngineConfig {
            model_path: path.to_string_lossy().into_owned(),
            use_gpu: false,
            ..Default::default()
        })
        .unwrap();
        assert_eq!(engine.backend().name(), "cpu");
        assert_eq!(
            engine.model().architecture(),
            Architecture::DeepSeekV41,
            "the dispatch arm must serve the V41 identity, not V4"
        );
        assert!(
            engine.model_config().v41_attn.is_some(),
            "a dispatched V41 engine must carry the parsed CSA2 config"
        );
        let logits = engine
            .model()
            .forward(&[1, 2, 3], &mut engine.create_inference_context())
            .expect("V41 forward must run, not refuse");
        assert_eq!(logits.shape(), &[32]);
        let data = logits.as_f32().unwrap();
        assert!(
            data.iter().all(|v| v.is_finite()),
            "V41 engine logits must be finite"
        );
        assert!(
            data.iter().any(|&v| v != 0.0),
            "V41 engine logits must be non-zero"
        );
    }

    /// `--gpu` on a V41 model loads and runs: the dispatched fused engine
    /// when a CUDA device is present, or a clean degrade to the CPU forward
    /// when it is not (init failure never fails the load). Either way the
    /// backend handle is CPU (the fused engine drives CUDA internally via
    /// the wrapper), the architecture is V41, and forward returns finite
    /// vocab logits.
    #[test]
    fn v41_with_gpu_requested_loads_and_runs_forward() {
        let (_dir, path) = write_v41_forward_gguf_for_engine_test();
        let engine = Engine::load(EngineConfig {
            model_path: path.to_string_lossy().into_owned(),
            use_gpu: true,
            ..Default::default()
        })
        .expect("V41 + --gpu must load (fused or degraded), not fail");
        assert_eq!(engine.backend().name(), "cpu");
        assert_eq!(
            engine.model().architecture(),
            Architecture::DeepSeekV41,
            "a V41 engine must report the V41 identity whether fused or degraded"
        );
        let logits = engine
            .model()
            .forward(&[1, 2, 3], &mut engine.create_inference_context())
            .expect("V41 forward must run (fused or degraded)");
        assert_eq!(logits.shape(), &[32]);
        assert!(logits.as_f32().unwrap().iter().all(|v| v.is_finite()));
    }

    /// A chunked prefill must equal a single uncapped forward. The tiny
    /// qwen4exp fixture is stateful (KV, GDN recurrence and PLE history all
    /// carry across calls), so splitting the prompt at an arbitrary boundary
    /// must not change the final logits.
    #[test]
    fn forward_prefill_chunking_matches_a_single_pass() {
        use crate::backend::cpu::CpuBackend;
        use crate::model::qwen4exp::tests::write_qwen4exp_model_gguf;
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("tiny_qwen4exp.gguf");
        write_qwen4exp_model_gguf(&path, 8, 1, 2);
        let loader = ModelLoader::load(&path).unwrap();
        let model = crate::model::qwen4exp::build_qwen4exp_model(&loader).unwrap();

        let tokens = [1u32, 2, 3, 4, 5];
        let backend = || Arc::new(CpuBackend::new()) as Arc<dyn Backend>;
        let single = model
            .forward(&tokens, &mut model.create_context(backend()))
            .unwrap();
        let chunked = forward_prefill(&model, &tokens, &mut model.create_context(backend()), 2)
            .expect("chunked prefill");
        assert_eq!(
            chunked.as_f32().unwrap(),
            single.as_f32().unwrap(),
            "a 2-token chunk size must reproduce the single-pass logits"
        );
    }

    /// The qwen4exp dispatch arm loads the tiny synthetic checkpoint through
    /// `Engine::load` and runs a real forward: `[1, 2, 3]` yields finite,
    /// non-zero vocab logits. `--gpu` is requested on purpose: where no CUDA
    /// device is available the load must degrade to CPU, never fail. This test
    /// therefore asserts the *CPU fallback*; with a device the fused engine is
    /// selected instead and the CPU-selection assertion is skipped.
    /// `qwen4exp_dispatch_selects_fused_engine_when_device_present` pins the
    /// selection instead.
    #[test]
    fn qwen4exp_dispatch_degrades_to_cpu_without_a_device() {
        use crate::model::qwen4exp::tests::write_qwen4exp_model_gguf;
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("tiny_qwen4exp.gguf");
        write_qwen4exp_model_gguf(&path, 8, 1, 2);
        let engine = Engine::load(EngineConfig {
            model_path: path.to_string_lossy().into_owned(),
            use_gpu: true,
            ..Default::default()
        })
        .expect("qwen4exp must load (CPU forward or per-op CUDA), even with --gpu");
        #[cfg(feature = "cuda")]
        let cuda_device =
            crate::backend::cuda::cuda_present_or_skip("qwen4exp dispatch CPU degrade");
        #[cfg(not(feature = "cuda"))]
        let cuda_device = false;
        if !cuda_device {
            assert_eq!(
                engine.backend().name(),
                "cpu",
                "with no CUDA device, --gpu must degrade to CPU"
            );
        }
        assert_eq!(engine.model().architecture(), Architecture::Qwen4Exp);
        assert!(
            engine.model_config().qwen4exp.is_some(),
            "a dispatched qwen4exp engine must carry the parsed config"
        );
        let logits = engine
            .model()
            .forward(&[1, 2, 3], &mut engine.create_inference_context())
            .expect("qwen4exp forward must run, not refuse");
        let vocab = engine.model_config().vocab_size;
        assert_eq!(logits.shape(), &[vocab]);
        let data = logits.as_f32().unwrap();
        assert!(
            data.iter().all(|v| v.is_finite()),
            "qwen4exp engine logits must be finite"
        );
        assert!(
            data.iter().any(|&v| v != 0.0),
            "qwen4exp engine logits must not be all zero"
        );
    }

    /// A hybrid DeltaNet model (the tiny Qwen3Next fixture) loaded with a
    /// TurboQuant KV type must still get its recurrent state: the
    /// single-node forward never reads a TurboQuant cache, and the old
    /// TurboQuant context dropped `recurrent_state`, so the first token
    /// failed with "DeltaNet layer requires recurrent state".
    #[test]
    fn a_hybrid_model_with_turboquant_requested_keeps_its_recurrent_state() {
        let fixture = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/qwen3next/hf_reference");
        let dir = tempfile::TempDir::new().unwrap();
        for f in ["config.json", "model.safetensors"] {
            std::fs::copy(fixture.join(f), dir.path().join(f)).unwrap();
        }
        let vocab: serde_json::Map<String, serde_json::Value> = (0..32)
            .map(|i| (format!("t{i}"), serde_json::json!(i)))
            .collect();
        std::fs::write(
            dir.path().join("tokenizer.json"),
            serde_json::json!({ "model": { "type": "BPE", "vocab": vocab, "merges": [] } })
                .to_string(),
        )
        .unwrap();
        let engine = Engine::load(EngineConfig {
            model_path: dir.path().to_string_lossy().into_owned(),
            kv_cache_type: crate::model::KVCacheType::TurboQuantMSE { bits: 2 },
            ..Default::default()
        })
        .expect("the hybrid fixture must load with a TurboQuant kv-cache type");
        let mut ctx = engine.create_inference_context();
        assert!(
            ctx.tq_cache.is_none(),
            "no TurboQuant cache on a single node"
        );
        assert!(
            ctx.recurrent_state.is_some(),
            "DeltaNet layers need their state"
        );
        engine
            .model
            .forward(&[1, 2, 3], &mut ctx)
            .expect("the first forward must run");
    }

    /// qwen4exp must ignore `kv_cache_type` entirely: it owns its attention
    /// state and reads no generic cache, so `create_inference_context` routes
    /// straight through the model's no-KV context even when a TurboQuant type
    /// is requested. Pin that the routing allocates no cache (no context on a
    /// single node builds a TurboQuant cache any more; the hybrid test above
    /// pins the recurrent state for a non-qwen4exp model).
    #[test]
    fn qwen4exp_ignores_turboquant_kv_cache_type() {
        use crate::model::KVCacheType;
        use crate::model::qwen4exp::tests::write_qwen4exp_model_gguf;
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("tiny_qwen4exp.gguf");
        write_qwen4exp_model_gguf(&path, 8, 1, 2);
        let engine = Engine::load(EngineConfig {
            model_path: path.to_string_lossy().into_owned(),
            kv_cache_type: KVCacheType::TurboQuantMSE { bits: 2 },
            ..Default::default()
        })
        .expect("qwen4exp must load with a TurboQuant kv-cache type");

        let ctx = engine.create_inference_context();
        assert!(
            ctx.tq_cache.is_none(),
            "qwen4exp must not build a TurboQuant cache it never reads"
        );
        assert_eq!(ctx.kv_cache.num_layers, 0);
        assert!(
            ctx.kv_cache.k_cache.is_empty() && ctx.kv_cache.v_cache.is_empty(),
            "qwen4exp must allocate no generic KV cache"
        );
        // And the forward still runs through that context.
        let logits = engine
            .model()
            .forward(&[1, 2, 3], &mut engine.create_inference_context())
            .expect("qwen4exp forward must run with a TurboQuant type requested");
        assert!(logits.as_f32().unwrap().iter().all(|v| v.is_finite()));
    }

    /// Tiny qwen4exp fixture + a loaded engine, shared by the `generate_ids`
    /// tests below.
    fn tiny_qwen4exp_engine() -> (tempfile::TempDir, Engine) {
        use crate::model::qwen4exp::tests::write_qwen4exp_model_gguf;
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("tiny_qwen4exp.gguf");
        write_qwen4exp_model_gguf(&path, 8, 1, 2);
        let engine = Engine::load(EngineConfig {
            model_path: path.to_string_lossy().into_owned(),
            ..Default::default()
        })
        .expect("tiny qwen4exp must load");
        (dir, engine)
    }

    /// `generate_ids` must reproduce a manual forward+argmax greedy decode
    /// exactly: it is the server's sampling loop lifted into the engine, so
    /// the token stream may not change.
    #[test]
    fn generate_ids_matches_a_manual_greedy_decode() {
        let (_dir, engine) = tiny_qwen4exp_engine();
        let prompt = [1u32, 2, 3];
        let max_tokens = 8usize;

        let mut ctx = engine.create_inference_context();
        let mut fed = prompt.to_vec();
        let mut expected = Vec::new();
        for _ in 0..max_tokens {
            let input: &[u32] = if ctx.position == 0 {
                &fed[..]
            } else {
                &fed[fed.len() - 1..]
            };
            let logits = engine.model().forward(input, &mut ctx).unwrap();
            let next = crate::sampling::argmax(logits.as_f32().unwrap()).unwrap() as u32;
            if next == engine.tokenizer().special_tokens.eos_token_id {
                break;
            }
            fed.push(next);
            expected.push(next);
        }

        let mut got = Vec::new();
        let reason = engine
            .generate_ids(&prompt, SamplingParams::greedy(max_tokens), |id| {
                got.push(id);
                true
            })
            .unwrap();
        assert_eq!(got, expected);
        assert_eq!(reason, StopReason::MaxTokens);
    }

    /// A callback that bails stops generation immediately and reports
    /// [`StopReason::Callback`] — the hook a worker uses when its gRPC client
    /// has hung up.
    #[test]
    fn generate_ids_stops_when_the_callback_bails() {
        let (_dir, engine) = tiny_qwen4exp_engine();
        let mut got = Vec::new();
        let reason = engine
            .generate_ids(&[1, 2, 3], SamplingParams::greedy(8), |id| {
                got.push(id);
                false
            })
            .unwrap();
        assert_eq!(reason, StopReason::Callback);
        assert_eq!(got.len(), 1, "the first token is delivered, then it stops");
    }

    /// A GBNF grammar forces the sampled ids: with only `<tok5>` admissible
    /// three times in a row, no model weight can change the output.
    #[test]
    fn generate_ids_applies_a_gbnf_grammar() {
        let (_dir, engine) = tiny_qwen4exp_engine();
        let params = SamplingParams {
            grammar: Some(r#"root ::= "<tok5>" "<tok5>" "<tok5>""#.to_string()),
            ..SamplingParams::greedy(3)
        };
        let mut got = Vec::new();
        let reason = engine
            .generate_ids(&[1, 2, 3], params, |id| {
                got.push(id);
                true
            })
            .unwrap();
        assert_eq!(got, vec![5, 5, 5]);
        assert_eq!(reason, StopReason::MaxTokens);
    }

    /// Streamed text is trimmed exactly as the non-streaming reply's
    /// `trim()`: leading whitespace dropped (a whitespace-only first chunk
    /// included), trailing whitespace never sent.
    #[test]
    #[cfg(feature = "server")]
    fn reply_trim_matches_a_whole_trim() {
        let chunks = ["\n", " Hello", " ", "world", "\n\n"];
        let mut trim = ReplyTrim::default();
        let streamed: String = chunks.iter().map(|c| trim.push(c)).collect();
        assert_eq!(streamed, chunks.concat().trim());
    }

    /// A cancelled run stops before any work: no token, `Callback`.
    #[test]
    fn generate_ids_cancellable_stops_when_cancelled() {
        let (_dir, engine) = tiny_qwen4exp_engine();
        let mut got = Vec::new();
        let reason = engine
            .generate_ids_cancellable(
                &[1, 2, 3],
                SamplingParams::greedy(4),
                |id| {
                    got.push(id);
                    true
                },
                &|| true,
            )
            .unwrap();
        assert_eq!(reason, StopReason::Callback);
        assert!(got.is_empty());
    }

    /// The reserved JSON marker selects the structural-JSON grammar rather
    /// than failing to parse as GBNF. The fixture's vocabulary is all
    /// `<tokN>` strings, none of which can begin a JSON document, so under the
    /// grammar every token is masked: the run must stop with the
    /// grammar-exhausted error (never sample a forbidden token), which only
    /// the JSON grammar reaches — a GBNF parse of the marker would fail
    /// before generating. This is the grammar the direct OpenAI tools path
    /// and the cluster gateway both use.
    #[test]
    fn generate_ids_honors_the_json_grammar_sentinel() {
        let (_dir, engine) = tiny_qwen4exp_engine();
        let mut constrained = Vec::new();
        let err = engine
            .generate_ids(
                &[1, 2, 3],
                SamplingParams {
                    grammar: Some(JSON_GRAMMAR_SENTINEL.to_string()),
                    ..SamplingParams::greedy(4)
                },
                |id| {
                    constrained.push(id);
                    true
                },
            )
            .expect_err("no fixture token can start JSON");
        assert!(
            err.to_string().contains("grammar admits no next token"),
            "the JSON marker must be recognized, not parsed as GBNF: {err}"
        );
        assert!(constrained.is_empty(), "no forbidden token may be emitted");
    }

    /// `stop_token_ids` ends generation without emitting the stop id, the
    /// worker-side counterpart of a gateway stop-token set.
    #[test]
    fn generate_ids_stops_on_a_stop_token_id() {
        let (_dir, engine) = tiny_qwen4exp_engine();
        // Learn the first greedy id from a one-token unconstrained run.
        let mut first = Vec::new();
        engine
            .generate_ids(&[1, 2, 3], SamplingParams::greedy(1), |id| {
                first.push(id);
                true
            })
            .unwrap();
        let first = first[0];
        assert_ne!(
            first,
            engine.tokenizer().special_tokens.eos_token_id,
            "fixture precondition: the first greedy token must not already be EOS"
        );

        let params = SamplingParams {
            stop_token_ids: vec![first],
            ..SamplingParams::greedy(8)
        };
        let mut got = Vec::new();
        let reason = engine
            .generate_ids(&[1, 2, 3], params, |id| {
                got.push(id);
                true
            })
            .unwrap();
        assert_eq!(got, Vec::<u32>::new());
        assert_eq!(reason, StopReason::StopToken(first));
    }

    /// An empty prompt is a caller error, not a panic or a zero-token
    /// "success": the engine has nothing to condition on.
    #[test]
    fn generate_ids_rejects_an_empty_prompt() {
        let (_dir, engine) = tiny_qwen4exp_engine();
        let err = engine
            .generate_ids(&[], SamplingParams::greedy(1), |_| true)
            .expect_err("an empty prompt must be rejected");
        match err {
            EngineError::Other(msg) => assert!(
                msg.contains("at least one prompt token"),
                "the guard's own message must survive, got {msg:?}"
            ),
            other => panic!("expected the empty-prompt guard, got {other:?}"),
        }
    }

    /// `SamplingParams::default()` is a hand-written mirror of the sampling
    /// defaults `EngineConfig` feeds into `SamplerConfig`. Pin every field
    /// that has an `EngineConfig` counterpart, so editing one default without
    /// the other fails here.
    #[test]
    fn sampling_params_default_mirrors_engine_config_sampling_defaults() {
        let config = EngineConfig::default();
        let params = SamplingParams::default();
        assert_eq!(params.temperature, config.temperature);
        assert_eq!(params.top_k, config.top_k);
        assert_eq!(params.top_p, config.top_p);
        assert_eq!(params.repetition_penalty, config.repeat_penalty);
        assert_eq!(params.max_tokens, config.max_tokens);
        assert_eq!(params.seed, config.seed);
        // No `EngineConfig` counterpart: the sampler's own neutral defaults.
        assert_eq!(params.frequency_penalty, 0.0);
        assert_eq!(params.presence_penalty, 0.0);
        assert!(params.stop_token_ids.is_empty());
        assert!(params.grammar.is_none());
    }

    /// With a CUDA device present, the qwen4exp dispatch arm must actually
    /// select the *fused* engine for `--gpu` (not the per-op CUDA tier) and run
    /// the forward through it. The fused engine hands back a trampoline whose
    /// backend name is `"cpu"` (it owns its CUDA context internally), so a
    /// `"cpu"` name on a CUDA host is what proves fused won. Skips cleanly when
    /// no device is available; the GPU-only build on spark1 actually runs it.
    #[test]
    #[cfg(feature = "cuda")]
    fn qwen4exp_dispatch_selects_fused_engine_when_device_present() {
        use crate::model::qwen4exp::tests::write_qwen4exp_model_gguf;

        if !crate::backend::cuda::cuda_present_or_skip("qwen4exp fused dispatch") {
            return; // no CUDA device: skip cleanly
        }

        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("tiny_qwen4exp.gguf");
        write_qwen4exp_model_gguf(&path, 8, 1, 2);
        let engine = Engine::load(EngineConfig {
            model_path: path.to_string_lossy().into_owned(),
            use_gpu: true,
            ..Default::default()
        })
        .expect("qwen4exp must load with --gpu on a CUDA host");
        // The fused tier hands back a `GpuModelWrapper` whose trampoline is the
        // CPU backend (the engine owns its CUDA context internally); the per-op
        // tier would report "cuda" here. On a CUDA host "cpu" therefore proves
        // the fused engine won — if fused init regressed and per-op took over,
        // this assertion would read "cuda" and fail. The forced-failure test
        // below pins the "cuda" side of that alternative.
        assert_eq!(
            engine.backend().name(),
            "cpu",
            "with a CUDA device, --gpu must select the fused engine (CPU trampoline)"
        );
        assert_eq!(engine.model().architecture(), Architecture::Qwen4Exp);

        let logits = engine
            .model()
            .forward(&[1, 2, 3], &mut engine.create_inference_context())
            .expect("qwen4exp fused forward must run");
        assert!(
            logits.as_f32().unwrap().iter().all(|v| v.is_finite()),
            "qwen4exp fused logits must be finite"
        );
    }

    /// The degrade contract: when the fused constructor fails, the dispatch
    /// must fall through to the per-op CUDA backend (or CPU off-device) and
    /// still serve the same weights. The failure is injected on this test's
    /// thread so it cannot perturb the parity tests.
    #[test]
    #[cfg(feature = "cuda")]
    fn qwen4exp_dispatch_falls_back_to_per_op_when_fused_init_fails() {
        use crate::model::qwen4exp::tests::write_qwen4exp_model_gguf;

        if !crate::backend::cuda::cuda_present_or_skip("qwen4exp fused-init fallback") {
            return; // no CUDA device: the CPU fallback is covered elsewhere
        }

        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("tiny_qwen4exp.gguf");
        write_qwen4exp_model_gguf(&path, 8, 1, 2);

        crate::backend::cuda::qwen4exp_gpu::force_fused_init_failure_for_test(true);
        let loaded = Engine::load(EngineConfig {
            model_path: path.to_string_lossy().into_owned(),
            use_gpu: true,
            ..Default::default()
        });
        crate::backend::cuda::qwen4exp_gpu::force_fused_init_failure_for_test(false);

        let engine = loaded.expect("a fused-init failure must not fail the load");
        assert_eq!(
            engine.backend().name(),
            "cuda",
            "a failed fused init must degrade to the per-op CUDA backend, not fail"
        );
        let logits = engine
            .model()
            .forward(&[1, 2, 3], &mut engine.create_inference_context())
            .expect("per-op forward must run after the fused fallback");
        assert!(
            logits.as_f32().unwrap().iter().all(|v| v.is_finite()),
            "per-op fallback logits must be finite"
        );
    }

    /// qwen4exp runs distributed only through `local_load = true`: a cluster
    /// that does not set it must refuse by name *before* any cluster setup,
    /// because the streamed `LoadLayers` path cannot carry qwen4exp's layers.
    #[test]
    fn qwen4exp_without_local_load_is_refused_before_setup() {
        use crate::model::qwen4exp::tests::write_qwen4exp_model_gguf;
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("tiny_qwen4exp.gguf");
        write_qwen4exp_model_gguf(&path, 8, 1, 2);
        let cluster = dir.path().join("cluster.toml");
        // A real TOML with local_load left at its false default and a
        // syntactic shard, so the refusal comes from the mode check rather
        // than a parse or validation error (the shard is never contacted --
        // the refusal happens before any connection).
        std::fs::write(
            &cluster,
            "use_gpu = false\n\n[[shards]]\nname = \"unused\"\naddress = \"127.0.0.1:1\"\n",
        )
        .unwrap();
        let config = EngineConfig {
            model_path: path.to_string_lossy().into_owned(),
            distributed_cluster: Some(cluster.to_string_lossy().into_owned()),
            ..Default::default()
        };
        let err = Engine::load(config)
            .err()
            .expect("qwen4exp + distributed without local_load must be refused");
        let msg = err.to_string();
        assert!(
            msg.contains("qwen4exp") && msg.contains("local_load"),
            "the refusal must name the model and the supported mode, got: {msg}"
        );
    }

    /// qwen4exp has neither MLA nor a streamed-expert GPU path, so
    /// `--gpu --streaming` must be refused loudly rather than silently
    /// ignored. The guard runs before the build, so a dummy source proves it
    /// is wired into the qwen4exp dispatch itself. Feature-independent: the
    /// arch-specific check runs on every build, unlike the top-level
    /// `validate_gpu_streaming` gate (which rejects `--gpu --streaming`
    /// without the `cuda` feature before dispatch is ever reached).
    #[test]
    fn qwen4exp_gpu_streaming_is_refused_before_build() {
        use crate::model::streaming::{CacheMode, StreamingConfig};
        use crate::model::{ModelError, ModelResult, ModelSource};
        use crate::tensor::Tensor;

        struct DummySource {
            config: ModelConfig,
        }
        impl ModelSource for DummySource {
            fn config(&self) -> &ModelConfig {
                &self.config
            }
            fn config_mut(&mut self) -> &mut ModelConfig {
                &mut self.config
            }
            fn architecture(&self) -> Architecture {
                Architecture::Qwen4Exp
            }
            fn load_tensor(&self, name: &str) -> ModelResult<Tensor> {
                Err(ModelError::MissingTensor(name.into()))
            }
            fn try_load_tensor(&self, _name: &str) -> ModelResult<Option<Tensor>> {
                Ok(None)
            }
        }

        let source = DummySource {
            config: ModelConfig::default(),
        };
        let config = EngineConfig {
            use_gpu: true,
            streaming: Some(StreamingConfig {
                enabled: true,
                cache: CacheMode::Lru,
                ..Default::default()
            }),
            ..Default::default()
        };
        let err = Engine::select_qwen4exp_model(&source, &ModelConfig::default(), &config)
            .err()
            .expect("qwen4exp --gpu --streaming must be refused");
        let msg = err.to_string();
        assert!(
            msg.contains("MLA"),
            "the refusal must explain the MLA/streaming restriction, got: {msg}"
        );
    }

    /// `select_v41_model` validates the parsed CSA2 config at both dispatch
    /// sites: a missing schedule, zeroed grouped-O geometry, or a schedule
    /// shorter than the layer count fails `Engine::load` instead of serving
    /// a model whose geometry was never validated. The source is never
    /// touched on these paths (validation precedes the build), so a dummy
    /// source suffices.
    #[test]
    fn select_v41_model_rejects_unvalidated_configs() {
        use crate::model::{ModelError, ModelResult, ModelSource, V41AttnConfig};
        use crate::tensor::Tensor;

        struct DummySource {
            config: ModelConfig,
        }
        impl ModelSource for DummySource {
            fn config(&self) -> &ModelConfig {
                &self.config
            }
            fn config_mut(&mut self) -> &mut ModelConfig {
                &mut self.config
            }
            fn architecture(&self) -> Architecture {
                Architecture::DeepSeekV41
            }
            fn load_tensor(&self, name: &str) -> ModelResult<Tensor> {
                Err(crate::model::ModelError::MissingTensor(name.into()))
            }
            fn try_load_tensor(&self, _name: &str) -> ModelResult<Option<Tensor>> {
                Ok(None)
            }
        }

        fn config_with(attn: Option<V41AttnConfig>) -> (DummySource, ModelConfig) {
            let config = ModelConfig {
                num_layers: 2,
                v41_attn: attn,
                ..Default::default()
            };
            let source = DummySource {
                config: config.clone(),
            };
            (source, config)
        }
        fn valid_attn() -> V41AttnConfig {
            V41AttnConfig {
                compress_ratios: vec![0, 2],
                o_groups: 1,
                o_lora_rank: 2,
                ..Default::default()
            }
        }
        let engine_config = EngineConfig::default();

        // Missing schedule.
        let (source, config) = config_with(None);
        let err = Engine::select_v41_model(&source, &config, &engine_config)
            .err()
            .expect("a V41 config without v41_attn must fail");
        match err {
            EngineError::Model(ModelError::MissingMetadata(key)) => {
                assert!(key.contains("compress_ratios"), "got: {key}");
            }
            other => panic!("expected MissingMetadata, got: {other:?}"),
        }

        // Zeroed grouped-O geometry.
        let mut zeroed = valid_attn();
        zeroed.o_groups = 0;
        let (source, config) = config_with(Some(zeroed));
        let err = Engine::select_v41_model(&source, &config, &engine_config)
            .err()
            .expect("zeroed grouped-O geometry must fail");
        match err {
            EngineError::Model(ModelError::InvalidMetadata { key, .. }) => {
                assert!(key.contains("output_group_count"), "got: {key}");
            }
            other => panic!("expected InvalidMetadata, got: {other:?}"),
        }

        // Schedule shorter than the layer count.
        let mut short = valid_attn();
        short.compress_ratios = vec![2];
        let (source, config) = config_with(Some(short));
        let err = Engine::select_v41_model(&source, &config, &engine_config)
            .err()
            .expect("a short schedule must fail");
        match err {
            EngineError::Model(ModelError::InvalidMetadata { key, message }) => {
                assert!(key.contains("compress_ratios"), "got: {key}");
                assert!(message.contains("num_layers"), "got: {message}");
            }
            other => panic!("expected InvalidMetadata, got: {other:?}"),
        }
    }

    /// Minimal `deepseek4` GGUF that reaches the `--distributed` refusal:
    /// arch + layer count + tokenizer tokens only. `schedule` controls the
    /// `compress_ratios` key: `None` omits it (schedule absent), `Some`
    /// writes the given entries (well-formed or corrupt). No tensors: the
    /// refusal fires before the loader ever reads one.
    fn write_minimal_deepseek4_gguf_for_refusal_test(
        schedule: Option<Vec<crate::gguf::MetadataValue>>,
    ) -> (tempfile::TempDir, std::path::PathBuf) {
        use crate::gguf::{GgufBuilder, MetadataArray, MetadataValue};

        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("tiny_deepseek4_refusal.gguf");
        let b = GgufBuilder::new()
            .version(3)
            .architecture("deepseek4")
            .metadata("deepseek4.block_count", MetadataValue::Uint32(2))
            .metadata(
                "tokenizer.ggml.tokens",
                MetadataValue::Array(MetadataArray {
                    values: (0..32)
                        .map(|i| MetadataValue::String(format!("<tok{i}>")))
                        .collect(),
                }),
            );
        let b = if let Some(entries) = schedule {
            b.metadata(
                "deepseek4.attention.compress_ratios",
                MetadataValue::Array(MetadataArray { values: entries }),
            )
        } else {
            b
        };
        b.write_to_file(&path)
            .expect("write minimal deepseek4 gguf");
        (dir, path)
    }

    /// A `deepseek4` file whose schedule is present but unreadable as V4
    /// (entry `7` is no family's ratio, so `detect_v41` stays false) is a
    /// corrupt V4.1 file, not a V4 file: the refusal must name V4.1 and its
    /// corrupt schedule, not V4.
    #[test]
    fn deepseek4_with_corrupt_schedule_is_refused_as_v41_before_setup() {
        use crate::gguf::MetadataValue;
        let (_dir, path) = write_minimal_deepseek4_gguf_for_refusal_test(Some(vec![
            MetadataValue::Uint32(0),
            MetadataValue::Uint32(7),
        ]));
        let config = EngineConfig {
            model_path: path.to_string_lossy().into_owned(),
            distributed_cluster: Some("/nonexistent/cluster.toml".into()),
            ..Default::default()
        };
        let err = Engine::load(config)
            .err()
            .expect("corrupt schedule + distributed must be refused");
        let msg = err.to_string();
        assert!(
            msg.contains("DeepSeek-V4.1") && msg.contains("unreadable"),
            "the refusal must name the corrupt V4.1 schedule, got: {msg}"
        );
    }

    /// A `deepseek4` file with no schedule key at all is a V4 file (the
    /// schedule-absent state): the refusal names V4, never V4.1.
    #[test]
    fn deepseek4_without_schedule_is_refused_as_v4_before_setup() {
        let (_dir, path) = write_minimal_deepseek4_gguf_for_refusal_test(None);
        let config = EngineConfig {
            model_path: path.to_string_lossy().into_owned(),
            distributed_cluster: Some("/nonexistent/cluster.toml".into()),
            ..Default::default()
        };
        let err = Engine::load(config)
            .err()
            .expect("schedule-absent V4 + distributed must be refused");
        let msg = err.to_string();
        assert!(
            msg.contains("DeepSeek-V4") && !msg.contains("V4.1") && msg.contains("distributed"),
            "the refusal must name V4 (not V4.1) and the mode, got: {msg}"
        );
    }

    /// A V41 model with a cluster configured is refused by name before any
    /// cluster setup runs (mirrors the V4 refusal; the `deepseek4` arch
    /// string promotes to V41 via the schedule discriminator, so the
    /// refusal must name V4.1/Plan 3, not V4).
    ///
    /// The cluster names pipeline shards but no expert workers, so Plan 3
    /// has no expert-parallel branch to take: the Plan-1 refusal stands.
    /// (Task 4: the file must now exist — the coordinator reads the TOML
    /// to decide pipeline vs expert-parallel before refusing.)
    #[test]
    fn v41_with_distributed_cluster_is_refused_before_setup() {
        let (_dir, path) = write_v41_forward_gguf_for_engine_test();
        let cluster = _dir.path().join("cluster-pipeline.toml");
        std::fs::write(
            &cluster,
            r#"
model_path = "model.gguf"

[[shards]]
name = "a"
address = "127.0.0.1:50051"

[[shards]]
name = "b"
address = "127.0.0.1:50052"
"#,
        )
        .unwrap();
        let config = EngineConfig {
            model_path: path.to_string_lossy().into_owned(),
            distributed_cluster: Some(cluster.to_string_lossy().into_owned()),
            ..Default::default()
        };
        let err = Engine::load(config)
            .err()
            .expect("V41 + distributed must be refused");
        let msg = err.to_string();
        assert!(
            msg.contains("DeepSeek-V4.1") && msg.contains("Plan 3"),
            "the refusal must name the model and the plan, got: {msg}"
        );
    }

    /// V41 pipeline (layer-range) sharding stays refused under Plan 3:
    /// only expert-parallel is allowed, and a cluster pinning layers to
    /// stages takes the same refusal as before.
    #[test]
    fn v41_pipeline_layers_still_refused() {
        let (_dir, path) = write_v41_forward_gguf_for_engine_test();
        let cluster = _dir.path().join("cluster-layers.toml");
        std::fs::write(
            &cluster,
            r#"
model_path = "model.gguf"

[[shards]]
name = "a"
address = "127.0.0.1:50051"
layer_start = 0
layer_end = 1

[[shards]]
name = "b"
address = "127.0.0.1:50052"
layer_start = 1
layer_end = 2
"#,
        )
        .unwrap();
        let config = EngineConfig {
            model_path: path.to_string_lossy().into_owned(),
            distributed_cluster: Some(cluster.to_string_lossy().into_owned()),
            ..Default::default()
        };
        let err = Engine::load(config)
            .err()
            .expect("V41 + pipeline layer ranges must stay refused");
        let msg = err.to_string();
        assert!(
            msg.contains("DeepSeek-V4.1") && msg.contains("Plan 3"),
            "the pipeline refusal must be unchanged, got: {msg}"
        );
    }

    /// Expert-parallel V41 over two real loopback workers is bit-identical
    /// to the single-node run: same file, same tokens, same bytes. The
    /// local range holds a single expert (0..1) with top-k 2, so EVERY
    /// selection is forced onto a remote leg — an all-local routing would
    /// still pass an equality check without ever touching the wire.
    #[test]
    #[cfg(feature = "distributed")]
    fn v41_expert_parallel_matches_single_node() {
        use crate::distributed::ExpertShardServer;

        let (_dir, path) = write_v41_forward_gguf_for_engine_test();
        let gguf_str = path.to_string_lossy().into_owned();

        let rt = tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()
            .unwrap();
        rt.block_on(async move {
            let l1 = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let l2 = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let p1 = l1.local_addr().unwrap().port();
            let p2 = l2.local_addr().unwrap().port();
            let s1 = ExpertShardServer::load("w1", &path, 1, 2).expect("worker 1..2 must load");
            let s2 = ExpertShardServer::load("w2", &path, 2, 4).expect("worker 2..4 must load");
            tokio::spawn(async move {
                s1.serve_on(l1).await.unwrap();
            });
            tokio::spawn(async move {
                s2.serve_on(l2).await.unwrap();
            });

            let cluster = _dir.path().join("cluster-experts.toml");
            std::fs::write(
                &cluster,
                format!(
                    r#"
model_path = "{gguf_str}"
local_experts = [0, 1]

[[expert_workers]]
name = "w1"
address = "127.0.0.1:{p1}"
expert_start = 1
expert_end = 2

[[expert_workers]]
name = "w2"
address = "127.0.0.1:{p2}"
expert_start = 2
expert_end = 4
"#
                ),
            )
            .unwrap();

            let sharded = Engine::load(EngineConfig {
                model_path: gguf_str.clone(),
                distributed_cluster: Some(cluster.to_string_lossy().into_owned()),
                ..Default::default()
            })
            .expect("expert-parallel load must succeed");
            let single = Engine::load(EngineConfig {
                model_path: gguf_str,
                ..Default::default()
            })
            .expect("single-node load must succeed");

            let tokens = [1u32, 2, 3];
            let got = sharded
                .model()
                .forward(&tokens, &mut sharded.create_inference_context())
                .expect("sharded forward must run");
            let want = single
                .model()
                .forward(&tokens, &mut single.create_inference_context())
                .expect("single-node forward must run");
            assert_eq!(
                got.as_f32().unwrap(),
                want.as_f32().unwrap(),
                "expert-parallel forward must be bit-identical to single-node"
            );
        });
    }

    /// `--gpu` has no expert-parallel path in Plan 3 (V41 distributed is
    /// CPU-only): the combination is a loud error, not a silent fallback.
    #[test]
    #[cfg(feature = "distributed")]
    fn v41_expert_parallel_refuses_gpu() {
        let (_dir, path) = write_v41_forward_gguf_for_engine_test();
        let cluster = _dir.path().join("cluster-gpu.toml");
        std::fs::write(
            &cluster,
            r#"
model_path = "model.gguf"
local_experts = [0, 2]

[[expert_workers]]
name = "w1"
address = "127.0.0.1:50052"
expert_start = 2
expert_end = 3

[[expert_workers]]
name = "w2"
address = "127.0.0.1:50053"
expert_start = 3
expert_end = 4
"#,
        )
        .unwrap();
        let err = Engine::load(EngineConfig {
            model_path: path.to_string_lossy().into_owned(),
            distributed_cluster: Some(cluster.to_string_lossy().into_owned()),
            use_gpu: true,
            ..Default::default()
        })
        .err()
        .expect("--gpu + distributed V41 must be refused");
        assert!(
            err.to_string().contains("--gpu"),
            "the refusal must name the flag, got: {err}"
        );
    }

    /// Streaming (disk-backed experts) and expert-parallel (dense local
    /// experts) both own the coordinator's expert weights: the combination
    /// is refused at load rather than resolved silently either way.
    #[test]
    #[cfg(feature = "distributed")]
    fn v41_expert_parallel_refuses_streaming() {
        use crate::model::streaming::StreamingConfig;

        let (_dir, path) = write_v41_forward_gguf_for_engine_test();
        let cluster = _dir.path().join("cluster-streaming.toml");
        std::fs::write(
            &cluster,
            r#"
model_path = "model.gguf"
local_experts = [0, 2]

[[expert_workers]]
name = "w1"
address = "127.0.0.1:50052"
expert_start = 2
expert_end = 3

[[expert_workers]]
name = "w2"
address = "127.0.0.1:50053"
expert_start = 3
expert_end = 4
"#,
        )
        .unwrap();
        let err = Engine::load(EngineConfig {
            model_path: path.to_string_lossy().into_owned(),
            distributed_cluster: Some(cluster.to_string_lossy().into_owned()),
            streaming: Some(StreamingConfig {
                enabled: true,
                ..Default::default()
            }),
            ..Default::default()
        })
        .err()
        .expect("streaming + distributed V41 must be refused");
        assert!(
            err.to_string().contains("streaming"),
            "the refusal must name streaming, got: {err}"
        );
    }

    /// The coordinator's local experts are densely indexed from global 0
    /// (the sharded executor's contract): a tiling whose local range does
    /// not start at 0 validates as partition math but is refused at wiring,
    /// loudly, before any worker is dialed.
    #[test]
    #[cfg(feature = "distributed")]
    fn v41_expert_parallel_requires_local_range_from_zero() {
        let (_dir, path) = write_v41_forward_gguf_for_engine_test();
        let cluster = _dir.path().join("cluster-nonzero.toml");
        std::fs::write(
            &cluster,
            r#"
model_path = "model.gguf"
local_experts = [2, 4]

[[expert_workers]]
name = "w1"
address = "127.0.0.1:50052"
expert_start = 0
expert_end = 1

[[expert_workers]]
name = "w2"
address = "127.0.0.1:50053"
expert_start = 1
expert_end = 2
"#,
        )
        .unwrap();
        let err = Engine::load(EngineConfig {
            model_path: path.to_string_lossy().into_owned(),
            distributed_cluster: Some(cluster.to_string_lossy().into_owned()),
            ..Default::default()
        })
        .err()
        .expect("nonzero local start must be refused");
        assert!(
            err.to_string().contains("2..4"),
            "the refusal must name the local range, got: {err}"
        );
    }
}

#[cfg(test)]
mod phase5_guard_tests {
    use super::{
        EngineConfig, EngineError, gpu_streaming_supported, reject_non_mla_gpu_streaming,
        validate_dsa_top_k, validate_gpu_streaming,
    };
    use crate::model::streaming::{CacheMode, StreamingConfig};

    fn streaming(cache: CacheMode) -> StreamingConfig {
        StreamingConfig {
            enabled: true,
            cache,
            ..Default::default()
        }
    }

    #[test]
    fn gpu_streaming_supported_matches_cuda_feature() {
        assert_eq!(gpu_streaming_supported(), cfg!(feature = "cuda"));
    }

    // --- validate_gpu_streaming (arch-agnostic top guard) ---

    #[test]
    fn validate_allows_non_streaming_and_cpu_streaming() {
        // No streaming config at all.
        assert!(validate_gpu_streaming(true, None, true).is_ok());
        // Streaming but not GPU: fine on any build, any cache mode.
        let s = streaming(CacheMode::ViewOnly);
        assert!(validate_gpu_streaming(false, Some(&s), true).is_ok());
        assert!(validate_gpu_streaming(false, Some(&s), false).is_ok());
        // Streaming struct present but disabled.
        let disabled = StreamingConfig {
            enabled: false,
            ..Default::default()
        };
        assert!(validate_gpu_streaming(true, Some(&disabled), false).is_ok());
    }

    #[test]
    fn validate_rejects_gpu_streaming_without_cuda_build() {
        let s = streaming(CacheMode::Lru);
        let err = validate_gpu_streaming(true, Some(&s), false).unwrap_err();
        match err {
            EngineError::Other(msg) => {
                assert!(msg.contains("requires the `cuda` feature"), "got: {msg}");
            }
            other => panic!("expected Other, got: {other:?}"),
        }
    }

    #[test]
    fn validate_rejects_gpu_streaming_viewonly_on_cuda_build() {
        // Finding 2: --streaming-cache off (ViewOnly) + GPU voids the VRAM
        // budget (every mmap expert accounts as 0 bytes -> no eviction).
        let s = streaming(CacheMode::ViewOnly);
        let err = validate_gpu_streaming(true, Some(&s), true).unwrap_err();
        match err {
            EngineError::Other(msg) => {
                assert!(msg.contains("requires the LRU cache"), "got: {msg}");
            }
            other => panic!("expected Other, got: {other:?}"),
        }
    }

    #[test]
    fn validate_allows_gpu_streaming_lru_on_cuda_build() {
        let s = streaming(CacheMode::Lru);
        assert!(validate_gpu_streaming(true, Some(&s), true).is_ok());
    }

    // --- reject_non_mla_gpu_streaming (per-dispatch, Finding 1a) ---

    #[test]
    fn non_mla_gpu_streaming_is_rejected() {
        let config = EngineConfig {
            use_gpu: true,
            streaming: Some(streaming(CacheMode::Lru)),
            ..Default::default()
        };
        let err = reject_non_mla_gpu_streaming(&config).unwrap_err();
        match err {
            EngineError::Other(msg) => {
                assert!(
                    msg.contains("DeepSeek/MLA-family models"),
                    "expected an MLA-only explanation, got: {msg}"
                );
            }
            other => panic!("expected Other, got: {other:?}"),
        }
    }

    #[test]
    fn non_mla_gpu_without_streaming_is_allowed() {
        // GPU but no streaming: the resident MoE GPU path is fine.
        let gpu_only = EngineConfig {
            use_gpu: true,
            streaming: None,
            ..Default::default()
        };
        assert!(reject_non_mla_gpu_streaming(&gpu_only).is_ok());
        // Streaming on CPU (no GPU): the CPU streaming path is fine.
        let cpu_stream = EngineConfig {
            use_gpu: false,
            streaming: Some(streaming(CacheMode::Lru)),
            ..Default::default()
        };
        assert!(reject_non_mla_gpu_streaming(&cpu_stream).is_ok());
    }

    // --- validate_dsa_top_k (A1: `--dsa-topk 0` means two different things) ---

    #[test]
    fn dsa_top_k_zero_is_rejected() {
        let err = validate_dsa_top_k(true, Some(0)).expect_err("top-k 0 must be rejected");
        match err {
            EngineError::Other(msg) => {
                assert!(
                    msg.contains("at least 1") && msg.contains("--dsa off"),
                    "the error must state the minimum and point at the supported \
                     way to disable DSA, got: {msg}"
                );
            }
            other => panic!("expected Other, got: {other:?}"),
        }
    }

    #[test]
    fn dsa_top_k_zero_is_inert_when_dsa_is_off() {
        // `--dsa off` discards the override before it can reach
        // `set_dsa_top_k`, so 0 is genuinely harmless there.
        assert!(validate_dsa_top_k(false, Some(0)).is_ok());
    }

    #[test]
    fn dsa_top_k_accepts_one_and_unset() {
        // 1 is the smallest meaningful selection (attend to a single position).
        assert!(validate_dsa_top_k(true, Some(1)).is_ok());
        assert!(validate_dsa_top_k(true, Some(2048)).is_ok());
        // Unset: the model's own `index_topk` metadata wins.
        assert!(validate_dsa_top_k(true, None).is_ok());
    }
}

#[cfg(test)]
mod unimplemented_forward_path_tests {
    use super::reject_unimplemented_forward_path;
    use crate::model::Architecture;

    /// `Architecture::uses_mla()` is true for Glm5Next because its
    /// full-attention layers really are MLA. Without an explicit refusal
    /// the `uses_mla()` arm in both model-build paths would hand the whole
    /// 45-layer stack to `build_deepseek_model`, which would fail deep in a
    /// tensor lookup for one of the 34 KDA layers that carry no MLA weights
    /// at all — if it failed at all.
    #[test]
    fn a_hybrid_linear_attention_architecture_is_refused_by_name() {
        let err = reject_unimplemented_forward_path(Architecture::Glm5Next)
            .expect_err("Glm5Next has no forward path yet and must be refused");
        let msg = err.to_string();
        assert!(
            msg.contains("glm5_next"),
            "the refusal must name the architecture: {msg}"
        );
        assert!(
            msg.contains("linear-attention"),
            "the refusal must say why: {msg}"
        );
    }

    /// qwen4exp has a CPU forward: the pre-dispatch refusal must
    /// lift for it *only*. Glm5Next keeps refusing for the same reason it
    /// always did (no forward path for its linear-attention mix). A lift that
    /// was not per-arch would wave Glm5Next into the MLA builder.
    #[test]
    fn qwen4exp_is_not_refused_and_glm5next_still_is() {
        assert!(
            reject_unimplemented_forward_path(Architecture::Qwen4Exp).is_ok(),
            "qwen4exp has a CPU forward and must load"
        );
        let err = reject_unimplemented_forward_path(Architecture::Glm5Next)
            .expect_err("Glm5Next still has no forward path and must be refused");
        let msg = err.to_string();
        assert!(
            msg.contains("glm5_next"),
            "the refusal must name the architecture: {msg}"
        );
        assert!(
            msg.contains("linear-attention"),
            "the refusal must say why: {msg}"
        );
    }

    #[test]
    fn architectures_with_a_forward_path_are_not_refused() {
        for arch in [
            Architecture::GlmMoeDsa,
            Architecture::DeepSeekV3,
            Architecture::DeepSeekV4,
            Architecture::KimiK2,
            Architecture::Llama,
        ] {
            assert!(
                reject_unimplemented_forward_path(arch).is_ok(),
                "{arch:?} has a forward path and must load"
            );
        }
    }

    /// DSpark speculation is opt-in (like `--mtp`): default configs decode
    /// plain greedy, never draft.
    #[test]
    fn dspark_flag_defaults_off() {
        assert!(!crate::engine::EngineConfig::default().use_dspark);
    }
}
