//! Hardware backends for tensor operations
//!
//! This module defines the `Backend` trait which provides an abstraction
//! over different hardware implementations (CPU, CUDA, Vulkan, Metal, etc.)

pub mod cpu;
#[cfg(feature = "cuda")]
pub mod cuda;
pub mod dx12;
mod error;
#[cfg(feature = "hailo")]
pub mod hailo;
pub mod metal;
pub mod tensor_parallel;
#[cfg(feature = "vulkan")]
pub mod vulkan;

pub use error::BackendError;

use crate::tensor::{DType, Tensor};

/// Result type for backend operations
pub type BackendResult<T> = Result<T, BackendError>;

/// Hardware backend trait for tensor operations
///
/// This trait defines all the operations needed for LLM inference.
/// Each backend (CPU, CUDA, etc.) implements this trait.
pub trait Backend: Send + Sync {
    /// Get the name of this backend
    fn name(&self) -> &str;

    /// Op-level GPU dispatch counters `(hits, cpu_fallbacks)` for backends that
    /// track them: each dispatched op records exactly one hit (it executed on
    /// the GPU) or one fallback (it was delegated to the CPU backend). None for
    /// pure-CPU backends.
    fn gpu_stats(&self) -> Option<(usize, usize)> {
        None
    }

    /// Check if this backend is available on the current system
    fn is_available(&self) -> bool;

    // =========================================================================
    // Memory operations
    // =========================================================================

    /// Allocate a tensor with the given shape and dtype
    fn alloc(&self, shape: &[usize], dtype: DType) -> BackendResult<Tensor>;

    /// Copy a tensor to this backend (may be a no-op for CPU)
    fn copy_to(&self, tensor: &Tensor) -> BackendResult<Tensor>;

    // =========================================================================
    // Element-wise operations
    // =========================================================================

    /// Element-wise addition: out = a + b
    fn add(&self, a: &Tensor, b: &Tensor, out: &mut Tensor) -> BackendResult<()>;

    /// Element-wise multiplication: out = a * b
    fn mul(&self, a: &Tensor, b: &Tensor, out: &mut Tensor) -> BackendResult<()>;

    /// Scale tensor by scalar: out = a * scalar
    fn scale(&self, a: &Tensor, scalar: f32, out: &mut Tensor) -> BackendResult<()>;

    // =========================================================================
    // Activation functions
    // =========================================================================

    /// SiLU activation: out = x * sigmoid(x)
    fn silu(&self, x: &Tensor, out: &mut Tensor) -> BackendResult<()>;

    /// GELU activation
    fn gelu(&self, x: &Tensor, out: &mut Tensor) -> BackendResult<()>;

    /// Softmax along last dimension
    fn softmax(&self, x: &Tensor, out: &mut Tensor) -> BackendResult<()>;

    // =========================================================================
    // Normalization
    // =========================================================================

    /// RMS normalization: out = x / rms(x) * weight
    fn rms_norm(
        &self,
        x: &Tensor,
        weight: &Tensor,
        eps: f32,
        out: &mut Tensor,
    ) -> BackendResult<()>;

    // =========================================================================
    // Matrix operations
    // =========================================================================

    /// Matrix multiplication: out = a @ b
    fn matmul(&self, a: &Tensor, b: &Tensor, out: &mut Tensor) -> BackendResult<()>;

    /// Matrix-vector multiplication: out = a @ b where a is 2D, b is 1D
    fn matvec(&self, a: &Tensor, b: &Tensor, out: &mut Tensor) -> BackendResult<()>;

    /// Vector-matrix multiplication: out = a @ b where a is 1D, b is 2D
    /// This computes y = x @ W where x is `[k]` and W is `[k, n]`, giving y `[n]`
    fn vec_mat(&self, a: &Tensor, b: &Tensor, out: &mut Tensor) -> BackendResult<()>;

    // =========================================================================
    // Quantization
    // =========================================================================

    /// Dequantize tensor to f32
    fn dequantize(&self, src: &Tensor, out: &mut Tensor) -> BackendResult<()>;

    /// Quantized matrix-vector multiply (fused dequant + matvec for performance)
    fn matvec_q(&self, a: &Tensor, b: &Tensor, out: &mut Tensor) -> BackendResult<()>;

    /// Quantized vector-matrix multiply (fused dequant + vec_mat for performance)
    fn vec_mat_q(&self, a: &Tensor, b: &Tensor, out: &mut Tensor) -> BackendResult<()>;

    /// [`Backend::vec_mat_q`] for several input vectors against the same
    /// matrix (`outs[t] = xs[t] @ b`), as batched prefill needs. Each output
    /// must equal what `vec_mat_q` produces for that input. The default runs
    /// `vec_mat_q` per input; backends override it to reuse the weights.
    fn vec_mat_q_batch(
        &self,
        xs: &[&Tensor],
        b: &Tensor,
        outs: &mut [Tensor],
    ) -> BackendResult<()> {
        if xs.len() != outs.len() {
            return Err(BackendError::InvalidArgument(format!(
                "vec_mat_q_batch: {} inputs but {} outputs",
                xs.len(),
                outs.len()
            )));
        }
        for (x, out) in xs.iter().zip(outs.iter_mut()) {
            self.vec_mat_q(x, b, out)?;
        }
        Ok(())
    }

    // =========================================================================
    // Position embeddings
    // =========================================================================

    /// Apply Rotary Position Embedding (RoPE) to query and key tensors
    ///
    /// # Arguments
    /// * `q` - Query tensor of shape [num_heads, seq_len, head_dim]
    /// * `k` - Key tensor of shape [num_kv_heads, seq_len, head_dim]
    /// * `pos` - Starting position for RoPE
    /// * `freq_base` - Base frequency (typically 10000.0)
    /// * `freq_scale` - Frequency scale factor (typically 1.0)
    /// * `use_neox` - Use NeoX style (first half with second half) vs Normal (consecutive pairs)
    fn rope(
        &self,
        q: &mut Tensor,
        k: &mut Tensor,
        pos: usize,
        freq_base: f32,
        freq_scale: f32,
        use_neox: bool,
    ) -> BackendResult<()>;

    // =========================================================================
    // Attention operations
    // =========================================================================

    /// Compute causal self-attention
    ///
    /// # Arguments
    /// * `q` - Query tensor [num_heads, seq_len, head_dim]
    /// * `k` - Key tensor [num_kv_heads, kv_len, head_dim]
    /// * `v` - Value tensor [num_kv_heads, kv_len, head_dim]
    /// * `out` - Output tensor [num_heads, seq_len, head_dim]
    /// * `scale` - Attention scale factor (typically 1/sqrt(head_dim))
    fn attention(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        out: &mut Tensor,
        scale: f32,
    ) -> BackendResult<()>;

    /// Compute Flash Attention (memory-efficient tiled attention)
    ///
    /// Flash Attention computes attention using tiling to reduce memory usage
    /// from O(n²) to O(n). This is especially beneficial for long sequences.
    ///
    /// # Arguments
    /// * `q` - Query tensor [batch, num_heads, seq_len, head_dim]
    /// * `k` - Key tensor [batch, num_kv_heads, kv_len, head_dim]
    /// * `v` - Value tensor [batch, num_kv_heads, kv_len, head_dim]
    /// * `out` - Output tensor [batch, num_heads, seq_len, head_dim]
    /// * `scale` - Attention scale factor (typically 1/sqrt(head_dim))
    /// * `causal` - Whether to apply causal masking
    fn flash_attention(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        out: &mut Tensor,
        scale: f32,
        _causal: bool,
    ) -> BackendResult<()> {
        // Default implementation falls back to standard attention
        // Backends can override this with optimized implementations
        self.attention(q, k, v, out, scale)
    }

    /// Compute causal self-attention directly from KV cache tensors.
    ///
    /// This avoids copying the KV cache into contiguous tensors for each
    /// token, which is a major performance win during autoregressive
    /// generation and prefill.
    ///
    /// # Arguments
    /// * `q` - Query tensor [num_heads, 1, head_dim] (single query position)
    /// * `k_cache` - Key cache tensor [num_kv_heads, max_seq_len, head_dim]
    /// * `v_cache` - Value cache tensor [num_kv_heads, max_seq_len, head_dim]
    /// * `out` - Output tensor [num_heads, 1, head_dim]
    /// * `scale` - Attention scale factor (typically 1/sqrt(head_dim))
    /// * `kv_len` - Number of valid positions in the cache (positions 0..kv_len)
    fn attention_cached(
        &self,
        q: &Tensor,
        k_cache: &Tensor,
        v_cache: &Tensor,
        out: &mut Tensor,
        scale: f32,
        kv_len: usize,
    ) -> BackendResult<()> {
        // Default: extract contiguous k/v from cache and call standard attention.
        // Backends should override with strided implementations for better performance.
        let num_kv_heads = k_cache.shape()[0];
        let max_seq_len = k_cache.shape()[1];
        let head_dim = k_cache.shape()[2];

        let mut k_contig = Tensor::zeros(vec![num_kv_heads, kv_len, head_dim], DType::F32);
        let mut v_contig = Tensor::zeros(vec![num_kv_heads, kv_len, head_dim], DType::F32);

        {
            let k_src = k_cache.as_f32()?;
            let k_dst = k_contig.as_f32_mut()?;
            for h in 0..num_kv_heads {
                for p in 0..kv_len {
                    let src_off = h * max_seq_len * head_dim + p * head_dim;
                    let dst_off = h * kv_len * head_dim + p * head_dim;
                    k_dst[dst_off..dst_off + head_dim]
                        .copy_from_slice(&k_src[src_off..src_off + head_dim]);
                }
            }
        }
        {
            let v_src = v_cache.as_f32()?;
            let v_dst = v_contig.as_f32_mut()?;
            for h in 0..num_kv_heads {
                for p in 0..kv_len {
                    let src_off = h * max_seq_len * head_dim + p * head_dim;
                    let dst_off = h * kv_len * head_dim + p * head_dim;
                    v_dst[dst_off..dst_off + head_dim]
                        .copy_from_slice(&v_src[src_off..src_off + head_dim]);
                }
            }
        }

        self.attention(q, &k_contig, &v_contig, out, scale)
    }

    /// Compute attention with TurboQuant-compressed KV cache.
    ///
    /// The default implementation delegates to the cache's own CPU path
    /// (`TurboQuantKVCache::attention_layer`). GPU backends can override
    /// this with fused kernels that operate on compressed data directly.
    ///
    /// # Arguments
    /// * `queries` - Query tensor [num_heads * key_length] (flat, after RoPE)
    /// * `tq_cache` - The TurboQuant KV cache
    /// * `layer_idx` - Which transformer layer
    /// * `num_heads` - Number of attention heads
    /// * `scale` - Attention scale factor
    ///
    /// Returns a `Vec<f32>` of shape `[num_heads * value_length]`.
    fn attention_turboquant(
        &self,
        queries: &[f32],
        tq_cache: &crate::model::kv_turboquant::TurboQuantKVCache,
        layer_idx: usize,
        num_heads: usize,
        scale: f32,
    ) -> BackendResult<Vec<f32>> {
        Ok(tq_cache.attention_layer(layer_idx, queries, num_heads, scale))
    }
}

/// Get the default backend (CPU)
pub fn default_backend() -> Box<dyn Backend> {
    Box::new(cpu::CpuBackend::new())
}

// =============================================================================
// GPU-only inference abstraction
// =============================================================================

/// Trait for GPU-only inference engines that run the entire forward pass on GPU.
///
/// All GPU backends (CUDA, Vulkan, Metal, DX12) implement this trait with the
/// same contract: consume a `LlamaModel`, upload all weights to VRAM, and
/// provide token-level forward/prefill methods that return CPU-side logits.
///
/// Use [`GpuModelWrapper`] to adapt any `GpuInference` into a `Model`.
pub trait GpuInference: Send {
    /// Run a single token through all layers, returning logit vector on CPU.
    fn forward(&mut self, token_id: u32) -> BackendResult<Vec<f32>>;

    /// Process a token through all layers (updating KV cache) without
    /// computing output logits. Used for prompt prefill.
    fn prefill_token(&mut self, token_id: u32) -> BackendResult<()>;

    /// Prefill `tokens` (KV cache only, no logits). The default body is the
    /// per-token loop every backend used before this method existed; a backend
    /// that can process several rows in one pass overrides it. Batching prefill
    /// is why the method exists, so an override must not reintroduce a
    /// one-token-per-pass loop.
    fn prefill_tokens(&mut self, tokens: &[u32]) -> BackendResult<()> {
        for &token in tokens {
            self.prefill_token(token)?;
        }
        Ok(())
    }

    /// Reset all state (KV caches, position counter) for a new sequence.
    fn reset(&mut self);

    /// Name of the backend this engine runs on, such as `"cuda"` or `"metal"`.
    fn backend_name(&self) -> &'static str {
        "gpu"
    }

    /// Current sequence position (number of tokens processed so far).
    fn position(&self) -> usize;

    /// VRAM expert-cache counters (spec §3), for backends that stream MoE
    /// experts through a device-side cache. Default `None`; only the CUDA
    /// DeepSeek fused path (`DeepSeekGpuInference`) overrides this. Lets
    /// callers (tests, diagnostics) confirm the streamed path actually
    /// uploaded/evicted experts rather than silently falling back.
    fn vram_cache_stats(&self) -> Option<crate::model::streaming::VramCacheStats> {
        None
    }

    /// Whether this backend can serve [`Self::hidden_states`].
    ///
    /// Pure query, deliberately separate from `hidden_states` itself: that
    /// method *computes* (it advances the KV cache), so it cannot double as
    /// a capability probe the way `as_speculative` can. `GpuModelWrapper`
    /// checks this before touching engine state.
    fn supports_hidden_states(&self) -> bool {
        false
    }

    /// Last token's post-final-norm hidden state, for backends that can
    /// serve hidden-state extraction off the same path as [`Self::forward`].
    ///
    /// Default `None` — "this backend cannot extract hidden states", which
    /// [`GpuModelWrapper`] turns into the `Model` trait's
    /// `UnsupportedCapability` error rather than a wrong answer. Only
    /// backends whose forward can stop before the LM head override it, and
    /// they must also override [`Self::supports_hidden_states`].
    ///
    /// Returning the vector (not a tensor) keeps this seam consistent with
    /// [`Self::forward`], which also hands back a plain `Vec<f32>`.
    fn hidden_states(&mut self, token_id: u32) -> Option<BackendResult<Vec<f32>>> {
        let _ = token_id;
        None
    }

    /// Whether this backend can drive V4.1 DSpark speculative decoding.
    ///
    /// Pure query, separate from [`Self::dspark_generate`] for the same
    /// reason `supports_hidden_states` is separate: the driver consumes the
    /// sequence, so it cannot double as a probe.
    fn supports_dspark(&self) -> bool {
        false
    }

    /// Drive V4.1 DSpark speculative decoding on this backend.
    ///
    /// `None` means "this backend cannot draft, run plain decode instead" —
    /// the same contract `Model::dspark_generate` has, so
    /// [`GpuModelWrapper`] can forward it unchanged. Backends that override
    /// this must also override [`Self::supports_dspark`].
    ///
    /// The acceptance policy deliberately stays inside the model's
    /// `dspark_generate` (shared with the CPU path) rather than being
    /// reimplemented here: one draft/verify rule for both backends is the
    /// whole point, and DSpark's contract is that it drafts
    /// token-identically to plain greedy.
    fn dspark_generate(
        &mut self,
        prompt: &[u32],
        max_tokens: usize,
        eos_tokens: &[u32],
        sampler: &mut crate::sampling::Sampler,
    ) -> Option<BackendResult<(Vec<u32>, crate::model::speculative::DsparkStats)>> {
        let _ = (prompt, max_tokens, eos_tokens, sampler);
        None
    }

    /// This engine as an MTP [`crate::model::speculative::SpeculativeBackend`],
    /// if it can draft.
    ///
    /// Default `None` — most GPU backends have no MTP head, and `--mtp` must
    /// fall back to plain decode for them rather than fail. Only the CUDA
    /// DeepSeek fused path (`DeepSeekGpuInference`) overrides it, and only
    /// when a head is actually loaded.
    ///
    /// Returns a trait object rather than running the loop itself so the
    /// draft/verify acceptance policy stays in
    /// [`crate::model::speculative::mtp_generate`] — one rule for both
    /// backends, which is the entire premise of the trait.
    fn as_speculative(&mut self) -> Option<&mut dyn crate::model::speculative::SpeculativeBackend> {
        None
    }

    /// Build the per-sequence [`crate::model::InferenceContext`] the wrapper
    /// hands back to callers, or `None` to take a no-KV context
    /// (`InferenceContext::new_no_kv(config, backend)`): no wrapped engine
    /// reads the host KV cache.
    ///
    /// Default `None`. A backend that owns its attention state — Qwen4Exp
    /// keeps its QSA caches in `qwen4exp_state` and never reads
    /// `ctx.kv_cache` — overrides this with the model's no-KV context.
    /// [`GpuModelWrapper`] touches only `ctx.position`/`ctx.kv_cache.seq_len`,
    /// so the generic allocation would otherwise reserve the full
    /// `num_layers x num_kv_heads x max_seq_len x (k+v)` block as dead
    /// weight (tens of GiB on the real Qwen4Exp config, once per request).
    fn create_context(
        &self,
        _config: &crate::model::ModelConfig,
        _backend: std::sync::Arc<dyn Backend>,
    ) -> Option<crate::model::InferenceContext> {
        None
    }
}

/// Generic wrapper that adapts any [`GpuInference`] engine into a `Model`.
///
/// This eliminates the duplicated `*GpuModelWrapper` structs that previously
/// existed in each backend module with identical logic.
pub struct GpuModelWrapper<T: GpuInference> {
    gpu: std::sync::Mutex<T>,
    config: crate::model::ModelConfig,
    architecture: crate::model::Architecture,
    backend_name: &'static str,
}

impl<T: GpuInference> GpuModelWrapper<T> {
    pub fn new(
        gpu: T,
        config: crate::model::ModelConfig,
        architecture: crate::model::Architecture,
    ) -> Self {
        Self {
            backend_name: gpu.backend_name(),
            gpu: std::sync::Mutex::new(gpu),
            config,
            architecture,
        }
    }
}

impl<T: GpuInference + 'static> crate::model::Model for GpuModelWrapper<T> {
    fn forward(
        &self,
        tokens: &[u32],
        ctx: &mut crate::model::InferenceContext,
    ) -> crate::model::ModelResult<crate::tensor::Tensor> {
        let mut gpu = self.gpu.lock().map_err(|e| {
            crate::model::ModelError::ConfigError(format!("GPU inference lock poisoned: {}", e))
        })?;

        if ctx.position == 0 && gpu.position() > 0 {
            gpu.reset();
        }

        if tokens.is_empty() {
            return Err(crate::model::ModelError::ConfigError(
                "No tokens to process".into(),
            ));
        }

        let last_idx = tokens.len() - 1;
        gpu.prefill_tokens(&tokens[..last_idx])?;

        let logits_vec = gpu.forward(tokens[last_idx])?;
        ctx.position += tokens.len();
        ctx.kv_cache.seq_len = ctx.position;

        crate::tensor::Tensor::from_f32(&logits_vec, vec![logits_vec.len()]).map_err(|e| e.into())
    }

    /// Hidden-state extraction served by the wrapped engine's own
    /// [`GpuInference::hidden_states`], mirroring what `Self::forward` does
    /// for logits: prefill everything but the last token, then take the last
    /// token's post-final-norm vector.
    ///
    /// When the engine cannot extract hidden states the wrapper falls
    /// through to the `Model` trait's `UnsupportedCapability` error instead
    /// of inventing an answer — a caller asking for hidden states must not
    /// silently receive logits or zeros.
    ///
    /// The engine's position is reset on a fresh sequence for the same
    /// reason `Self::forward` resets: a leftover position would make the
    /// prompt attend over another sequence's KV.
    fn hidden_states(
        &self,
        tokens: &[u32],
        ctx: &mut crate::model::InferenceContext,
    ) -> crate::model::ModelResult<crate::tensor::Tensor> {
        let mut gpu = self.gpu.lock().map_err(|e| {
            crate::model::ModelError::ConfigError(format!("GPU inference lock poisoned: {e}"))
        })?;

        if tokens.is_empty() {
            return Err(crate::model::ModelError::ConfigError(
                "No tokens to process".into(),
            ));
        }

        // Ask before mutating: an unsupported engine must leave state
        // untouched (same discipline as `mtp_generate`), and the probe has
        // to be the pure query — `hidden_states` itself computes.
        if !gpu.supports_hidden_states() {
            return Err(crate::model::ModelError::UnsupportedCapability(
                "hidden-state extraction not supported by this GPU engine".into(),
            ));
        }

        let last_idx = tokens.len() - 1;
        if ctx.position == 0 && gpu.position() > 0 {
            gpu.reset();
        }
        gpu.prefill_tokens(&tokens[..last_idx])?;
        // Defensive, not redundant: `supports_hidden_states` answered yes a
        // moment ago, so a `None` here means the engine contradicts its own
        // probe. `ConfigError`, NOT `UnsupportedCapability`: the latter means
        // "this backend cannot, fall back" and callers are entitled to absorb
        // it silently, which would bury an engine bug. Matches the DSpark
        // contradiction branch below so one failure class has one variant.
        let Some(hidden) = gpu.hidden_states(tokens[last_idx]) else {
            return Err(crate::model::ModelError::ConfigError(
                "GPU engine advertised hidden-state support then declined to \
                 produce a hidden state"
                    .into(),
            ));
        };
        // `?` on purpose: ModelError::Backend(#[from] BackendError) preserves
        // the variant and source chain, which stringifying into ConfigError
        // would throw away (callers match on Backend to tell OOM from config).
        let hidden = hidden?;
        ctx.position += tokens.len();
        ctx.kv_cache.seq_len = ctx.position;

        crate::tensor::Tensor::from_f32(&hidden, vec![hidden.len()]).map_err(Into::into)
    }

    /// V4.1 DSpark speculative decoding driven by the wrapped engine's own
    /// [`GpuInference::dspark_generate`]. `None` means the engine cannot
    /// draft, and `Engine` runs plain decode — the same contract the CPU
    /// model's `dspark_generate` has.
    ///
    /// Without this override a fused V4.1 engine silently lost DSpark: the
    /// `Model` default returns `None`, so `--dspark` degraded to plain greedy
    /// on GPU while working on CPU.
    ///
    /// Probe first, mutate after: `supports_dspark` is the pure question, so
    /// a backend that cannot speculate is left untouched (identical
    /// discipline to `Self::mtp_generate`). The engine is reset only when it
    /// holds a previous sequence's position, because DSpark prefills the
    /// prompt itself from 0 and a leftover position would attend over that
    /// sequence's KV.
    fn dspark_generate(
        &self,
        prompt: &[u32],
        _ctx: &mut crate::model::InferenceContext,
        max_tokens: usize,
        eos_tokens: &[u32],
        sampler: &mut crate::sampling::Sampler,
    ) -> Option<crate::model::ModelResult<(Vec<u32>, crate::model::speculative::DsparkStats)>> {
        let mut gpu = match self.gpu.lock() {
            Ok(gpu) => gpu,
            Err(e) => {
                return Some(Err(crate::model::ModelError::ConfigError(format!(
                    "GPU inference lock poisoned: {e}"
                ))));
            }
        };
        if !gpu.supports_dspark() {
            return None;
        }
        // Conditional, matching `Self::mtp_generate` exactly: DSpark prefills
        // the prompt from position 0, so a leftover position would attend over
        // the previous sequence's KV — but a fresh engine needs no reset, and
        // this path advertises itself as leaving unsupported engines alone.
        if gpu.position() > 0 {
            gpu.reset();
        }
        // Past the probe and past the reset, a `None` is the engine
        // contradicting `supports_dspark`. Returning `None` here would mean
        // "run plain decode" *after* having discarded the engine's state, which
        // is precisely what the probe-before-mutate contract promises cannot
        // happen — so surface it instead (same posture as `hidden_states`).
        let Some(drafted) = gpu.dspark_generate(prompt, max_tokens, eos_tokens, sampler) else {
            return Some(Err(crate::model::ModelError::ConfigError(
                "GPU engine advertised DSpark support then declined to draft".into(),
            )));
        };
        // From<BackendError>, so the Backend variant and its source survive
        // instead of being flattened into a ConfigError string.
        Some(drafted.map_err(crate::model::ModelError::from))
    }

    fn config(&self) -> &crate::model::ModelConfig {
        &self.config
    }

    fn architecture(&self) -> crate::model::Architecture {
        self.architecture
    }

    fn gpu_backend_name(&self) -> Option<&'static str> {
        Some(self.backend_name)
    }

    /// Ask the wrapped engine for its per-sequence context, falling back to
    /// a no-KV one. See [`GpuInference::create_context`]: an engine with
    /// extra per-sequence state (Qwen4Exp) supplies its own. A lock failure
    /// is not fatal here: the no-KV context still satisfies the
    /// `position`/`kv_cache.seq_len` the wrapper touches.
    fn create_context(
        &self,
        backend: std::sync::Arc<dyn Backend>,
    ) -> crate::model::InferenceContext {
        let engine_ctx = self
            .gpu
            .lock()
            .ok()
            .and_then(|gpu| gpu.create_context(&self.config, backend.clone()));
        // No engine reads the host KV (`GpuInference::forward` takes only a
        // token id), so the fallback, including a poisoned lock, is a no-KV
        // context rather than a full host cache.
        engine_ctx
            .unwrap_or_else(|| crate::model::InferenceContext::new_no_kv(&self.config, backend))
    }

    /// Delegates to the wrapped `GpuInference`'s VRAM cache counters (see
    /// `GpuInference::vram_cache_stats`), so `Engine::vram_cache_stats` can
    /// reach them through the `dyn Model` handle without downcasting.
    fn vram_cache_stats(&self) -> Option<crate::model::streaming::VramCacheStats> {
        self.gpu.lock().ok().and_then(|gpu| gpu.vram_cache_stats())
    }

    /// MTP speculative decoding driven by the wrapped engine's own
    /// [`GpuInference::as_speculative`]. `None` when it cannot draft, which
    /// is every GPU backend except a CUDA DeepSeek/GLM path with a loaded
    /// MTP head.
    ///
    /// The engine's position is reset when it holds a previous sequence's
    /// state, mirroring what `Self::forward` does for the plain path:
    /// `mtp_generate` prefills from position 0, so a leftover position would
    /// make the prompt attend over another sequence's KV.
    ///
    /// The reset happens only AFTER `as_speculative` has confirmed it will
    /// return a driver. Returning `None` means "this backend cannot
    /// speculate, run plain decode instead", and a `None` return that had
    /// already discarded the engine's position would be a side effect on a
    /// path the caller is entitled to treat as a no-op. Hence the two
    /// `as_speculative` calls: the first is the question, the second takes
    /// the borrow.
    fn mtp_generate(
        &self,
        prompt: &[u32],
        _ctx: &mut crate::model::InferenceContext,
        max_tokens: usize,
        eos_tokens: &[u32],
        sampler: &mut crate::sampling::Sampler,
    ) -> Option<crate::model::ModelResult<(Vec<u32>, crate::model::speculative::MtpStats)>> {
        let mut gpu = match self.gpu.lock() {
            Ok(gpu) => gpu,
            Err(e) => {
                return Some(Err(crate::model::ModelError::ConfigError(format!(
                    "GPU inference lock poisoned: {e}"
                ))));
            }
        };
        gpu.as_speculative()?;
        if gpu.position() > 0 {
            gpu.reset();
        }
        let driver = gpu
            .as_speculative()
            .expect("as_speculative answered Some a moment ago; reset() cannot revoke a head");
        Some(crate::model::speculative::mtp_generate(
            driver, prompt, max_tokens, eos_tokens, sampler,
        ))
    }
}

/// What a generic GPU-only engine (Vulkan, Metal, DX12, Hailo) implements beyond
/// plain causal attention with full-head RoPE.
#[derive(Debug, Clone, Copy, Default)]
pub struct GenericGpuCaps {
    /// Rotates only the leading `rope_dims` of each head, with `rope_dims`
    /// as the frequency denominator.
    pub partial_rope: bool,
    /// Honours a `rope_freq_dim` other than `rope_dims` (Gemma 4 global).
    pub rope_freq_dim: bool,
    /// Honours `rope_partial_at_end` (rotated slice last in the head).
    pub trailing_rope: bool,
    /// Masks keys outside a sliding window.
    pub sliding_window: bool,
    /// Runs MoE feed-forwards.
    pub moe: bool,
    /// Applies an attention logit softcap.
    pub attn_softcap: bool,
    /// Applies post-attention / post-FFN norms (Gemma 2/3 sandwich).
    pub post_norms: bool,
    /// Adds an LM-head bias.
    pub lm_head_bias: bool,
    /// Uses each layer's own head width (rather than one model-wide width).
    pub per_layer_head_dim: bool,
    /// Runs GPT-NeoX-style parallel residual blocks.
    pub parallel_residual: bool,
    /// Runs LayerNorm (not only RMSNorm).
    pub layer_norm: bool,
    /// Adds Q/K/V and non-gated (NoGate) FFN projection biases. Gated FFN
    /// biases are refused for every engine.
    pub proj_biases: bool,
    /// Widest head the engine's attention holds (the shaders' shared
    /// accumulator), if it has a limit.
    pub max_head_dim: Option<usize>,
}

impl GenericGpuCaps {
    /// Vulkan: partial RoPE over `rope_dims`.
    pub const VULKAN: Self = Self {
        partial_rope: true,
        rope_freq_dim: false,
        trailing_rope: false,
        sliding_window: false,
        moe: true,
        attn_softcap: true,
        post_norms: true,
        lm_head_bias: false,
        per_layer_head_dim: true,
        parallel_residual: true,
        layer_norm: true,
        proj_biases: true,
        max_head_dim: Some(256),
    };
    /// Metal: partial RoPE over `rope_dims`.
    pub const METAL: Self = Self {
        partial_rope: true,
        rope_freq_dim: false,
        trailing_rope: false,
        sliding_window: false,
        moe: true,
        attn_softcap: true,
        post_norms: true,
        lm_head_bias: false,
        per_layer_head_dim: true,
        parallel_residual: true,
        layer_norm: true,
        proj_biases: true,
        max_head_dim: Some(256),
    };
    /// DX12: partial RoPE with `rope_freq_dim` and offset, and sliding
    /// windows.
    pub const DX12: Self = Self {
        partial_rope: true,
        rope_freq_dim: true,
        trailing_rope: true,
        sliding_window: true,
        moe: true,
        attn_softcap: true,
        post_norms: true,
        lm_head_bias: false,
        per_layer_head_dim: true,
        parallel_residual: true,
        layer_norm: true,
        proj_biases: true,
        max_head_dim: Some(256),
    };
    /// Hailo (hybrid CPU + NPU): bias-free projections and a SiLU-gated
    /// dense FFN on the NPU with RMSNorm, full-head RoPE and plain attention
    /// on the host, serial residuals, an LM-head bias, one model-wide head
    /// width whose heads fill `hidden_size`; no MoE, softcap, post-norms,
    /// LayerNorm, parallel residual or projection biases.
    pub const HAILO: Self = Self {
        partial_rope: false,
        rope_freq_dim: false,
        trailing_rope: false,
        sliding_window: false,
        moe: false,
        attn_softcap: false,
        post_norms: false,
        lm_head_bias: true,
        per_layer_head_dim: false,
        parallel_residual: false,
        layer_norm: false,
        proj_biases: false,
        // Hailo runs attention on the host.
        max_head_dim: None,
    };
}

/// Why a generic GPU-only engine cannot run `model` faithfully, or `None`
/// when it can.
///
/// None of those engines implements recurrent (DeltaNet / Mamba) layers,
/// GELU gated feed-forwards (dense or expert), clamped SwiGLU experts, the
/// Gemma 4 layer output scale, an LM-head bias (except Hailo), dense FFNs
/// wider than the model's, per-head QK norm, an attention output gate, V normalization, per-layer
/// RoPE bases, Gemma 4 per-layer embeddings, cross-layer KV sharing,
/// DeepSeek-style MoE gating, MoE routing without top-k renormalization
/// (`norm_topk_prob = false`), a value width different from the key width,
/// or heads wider than 256 (their attention shaders' accumulator); `caps`
/// covers what differs between them. A model needing any missing feature
/// would compute different logits from the host forward, so callers check
/// this before consuming the model and fall through instead. A window no
/// shorter than `max_seq_len` never masks a key and is accepted.
pub fn generic_gpu_unsupported(
    model: &crate::model::LlamaModel,
    engine: &str,
    caps: GenericGpuCaps,
    max_seq_len: usize,
) -> Option<String> {
    use crate::model::layers::FfnLayer;

    let config = model.config();
    if model.output().bias.is_some() && !caps.lm_head_bias {
        return Some(format!(
            "{engine}: the LM head has a bias, which the engine does not add"
        ));
    }
    if let Some((i, width)) = model.first_irregular_ffn_width() {
        return Some(format!(
            "{engine}: layer {i} has a {width}-wide feed-forward, not the model's {}",
            config.intermediate_size
        ));
    }
    if model.has_per_layer_embeddings() {
        return Some(format!(
            "{engine}: per-layer input embeddings (PLIE) are not implemented"
        ));
    }
    if let Some(sources) = &config.kv_source_layer
        && sources.iter().enumerate().any(|(i, &src)| src != i)
    {
        return Some(format!(
            "{engine}: cross-layer KV sharing is not implemented"
        ));
    }
    for (i, layer) in model.layers().iter().enumerate() {
        if layer.rope_freq_base_override > 0.0 {
            return Some(format!("{engine}: layer {i} has a per-layer RoPE base"));
        }
        if layer.layer_output_scale.is_some() {
            return Some(format!("{engine}: layer {i} scales its output (Gemma 4)"));
        }
        if !caps.parallel_residual && layer.use_parallel_residual {
            return Some(format!("{engine}: layer {i} uses a parallel residual"));
        }
        if !caps.layer_norm
            && (matches!(layer.attn_norm, crate::model::layers::NormLayer::Layer(_))
                || matches!(layer.ffn_norm, crate::model::layers::NormLayer::Layer(_)))
        {
            return Some(format!("{engine}: layer {i} uses LayerNorm"));
        }
        if !caps.proj_biases {
            let attn_bias = layer
                .attention()
                .is_some_and(|a| a.wq.bias.is_some() || a.wk.bias.is_some() || a.wv.bias.is_some());
            let ffn_bias = match &layer.ffn_layer {
                FfnLayer::NoGate(f) => f.w_up.bias.is_some() || f.w_down.bias.is_some(),
                _ => false,
            };
            if attn_bias || ffn_bias {
                return Some(format!("{engine}: layer {i} has projection biases"));
            }
        }
        if !caps.post_norms && (layer.post_attn_norm.is_some() || layer.post_ffn_norm.is_some()) {
            return Some(format!(
                "{engine}: layer {i} uses post-attention / post-FFN norms"
            ));
        }
        if !caps.moe && matches!(layer.ffn_layer, FfnLayer::Moe(_) | FfnLayer::Identity) {
            return Some(format!(
                "{engine}: layer {i} has a MoE or empty feed-forward"
            ));
        }
        // No engine adds gated-FFN (`mlp_bias`) biases.
        if let FfnLayer::Dense(f) = &layer.ffn_layer
            && (f.w_gate.bias.is_some() || f.w_up.bias.is_some() || f.w_down.bias.is_some())
        {
            return Some(format!("{engine}: layer {i} has gated feed-forward biases"));
        }
        match &layer.ffn_layer {
            FfnLayer::Dense(ffn) if ffn.use_gelu => {
                return Some(format!(
                    "{engine}: layer {i} uses a GELU feed-forward (the engine applies SiLU)"
                ));
            }
            FfnLayer::Moe(moe)
                if moe
                    .shared_expert_gate
                    .as_ref()
                    .is_some_and(|g| g.dtype() != crate::tensor::DType::F32) =>
            {
                return Some(format!(
                    "{engine}: layer {i} has a non-F32 shared-expert gate (read on the host as f32)"
                ));
            }
            FfnLayer::Moe(moe) if !crate::model::moe::experts_are_resident(moe) => {
                return Some(format!(
                    "{engine}: layer {i} streams its experts; the engine needs them resident"
                ));
            }
            FfnLayer::Moe(moe) if crate::model::moe::experts_need_gelu_or_clamp(moe) => {
                return Some(format!(
                    "{engine}: layer {i} has GELU or clamped-SwiGLU experts (the engine \
                     applies plain SiLU)"
                ));
            }
            FfnLayer::DeepSeekMoe(_) => {
                return Some(format!(
                    "{engine}: layer {i} uses DeepSeek-style MoE gating"
                ));
            }
            FfnLayer::Moe(moe) if !moe.router.renormalize_topk() => {
                return Some(format!(
                    "{engine}: layer {i} routes MoE without top-k renormalization"
                ));
            }
            _ => {}
        }
        // These engines run only full attention; a recurrent mixer would
        // fail on the first token, after the model is consumed.
        let Some(attn) = layer.attention() else {
            return Some(format!(
                "{engine}: layer {i} is a recurrent (DeltaNet / Mamba) layer"
            ));
        };
        if attn.attn_logit_softcap > 0.0 && !caps.attn_softcap {
            return Some(format!("{engine}: layer {i} softcaps its attention logits"));
        }
        // All of these engines size K / V buffers with the model-wide KV head
        // count; Hailo also uses one model-wide head width whose query heads
        // fill `hidden_size`.
        if attn.num_kv_heads != config.num_kv_heads {
            return Some(format!(
                "{engine}: layer {i} has {} KV heads, not the model's {}",
                attn.num_kv_heads, config.num_kv_heads
            ));
        }
        // Hailo also takes one attention scale and RoPE pairing for every
        // layer (the first layer's here; the host uses each layer's own).
        if !caps.per_layer_head_dim
            && let Some(first) = model.layers().iter().find_map(|l| l.attention())
            && ((attn.scale - first.scale).abs() > f32::EPSILON
                || attn.use_neox_rope != first.use_neox_rope)
        {
            return Some(format!(
                "{engine}: layer {i} has its own attention scale or RoPE pairing"
            ));
        }
        if !caps.per_layer_head_dim
            && (attn.key_length != config.head_dim
                || attn.num_heads * attn.key_length != config.hidden_size)
        {
            return Some(format!(
                "{engine}: layer {i} has its own head geometry ({} heads x {})",
                attn.num_heads, attn.key_length
            ));
        }
        if attn.key_length != attn.value_length {
            return Some(format!(
                "{engine}: layer {i} has value width {} != key width {}",
                attn.value_length, attn.key_length
            ));
        }
        if let Some(max) = caps.max_head_dim
            && attn.key_length > max
        {
            return Some(format!(
                "{engine}: layer {i} has a {}-wide head (the attention holds {max})",
                attn.key_length
            ));
        }
        if attn.q_norm.is_some() || attn.k_norm.is_some() {
            return Some(format!("{engine}: layer {i} uses per-head QK norm"));
        }
        if attn.has_attention_gate {
            return Some(format!("{engine}: layer {i} uses an attention output gate"));
        }
        if attn.normalize_v {
            return Some(format!("{engine}: layer {i} normalizes V"));
        }
        if attn.sliding_window > 0 && attn.sliding_window < max_seq_len && !caps.sliding_window {
            return Some(format!(
                "{engine}: layer {i} uses a {}-key sliding window (cap the context to {} \
                 to use this engine)",
                attn.sliding_window, attn.sliding_window
            ));
        }
        let partial = attn.rope_dims > 0 && attn.rope_dims < attn.key_length;
        if partial && attn.rope_partial_at_end && !caps.trailing_rope {
            return Some(format!(
                "{engine}: layer {i} rotates the trailing RoPE dims"
            ));
        }
        if partial && !caps.partial_rope {
            return Some(format!(
                "{engine}: layer {i} uses partial RoPE ({} of {} dims)",
                attn.rope_dims, attn.key_length
            ));
        }
        if partial && attn.rope_freq_dim != attn.rope_dims && !caps.rope_freq_dim {
            return Some(format!(
                "{engine}: layer {i} uses RoPE frequency dim {} for {} rotated dims",
                attn.rope_freq_dim, attn.rope_dims
            ));
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::{GpuInference, GpuModelWrapper};
    use crate::backend::BackendResult;
    use crate::model::Model;

    /// Engine that supports neither optional capability and records every
    /// state-mutating call, so a test can assert the wrapper really left it
    /// alone rather than merely returning the right error afterwards.
    #[derive(Default)]
    struct SpyEngine {
        resets: usize,
        prefills: usize,
    }

    impl GpuInference for SpyEngine {
        fn forward(&mut self, _token_id: u32) -> BackendResult<Vec<f32>> {
            Ok(vec![0.0])
        }
        fn prefill_token(&mut self, _token_id: u32) -> BackendResult<()> {
            self.prefills += 1;
            Ok(())
        }
        fn reset(&mut self) {
            self.resets += 1;
        }
        /// Nonzero on purpose. Both reset sites are gated on
        /// `gpu.position() > 0`, so a spy reporting 0 could never observe a
        /// reset and the `resets == 0` assertions below would hold even if the
        /// capability probes were deleted — the guard would not guard. With a
        /// nonzero position, bypassing a probe fires `reset()` and fails the
        /// test, which is the whole point of these cases.
        fn position(&self) -> usize {
            7
        }
    }

    /// The engine's per-op backend is the CPU one when a fused GPU engine runs
    /// the whole model, so the wrapper must report the GPU engine's name.
    #[test]
    fn wrapper_reports_its_engines_backend_name() {
        struct NamedEngine(SpyEngine);
        impl GpuInference for NamedEngine {
            fn forward(&mut self, token_id: u32) -> BackendResult<Vec<f32>> {
                self.0.forward(token_id)
            }
            fn prefill_token(&mut self, token_id: u32) -> BackendResult<()> {
                self.0.prefill_token(token_id)
            }
            fn reset(&mut self) {
                self.0.reset()
            }
            fn position(&self) -> usize {
                self.0.position()
            }
            fn backend_name(&self) -> &'static str {
                "metal"
            }
        }
        let config = crate::model::ModelConfig::default();
        let architecture = crate::model::Architecture::Llama;

        let named = GpuModelWrapper::new(
            NamedEngine(SpyEngine::default()),
            config.clone(),
            architecture,
        );
        assert_eq!(named.gpu_backend_name(), Some("metal"));

        let unnamed = GpuModelWrapper::new(SpyEngine::default(), config, architecture);
        assert_eq!(unnamed.gpu_backend_name(), Some("gpu"));
    }

    #[test]
    fn wrapper_never_allocates_a_host_kv_cache() {
        let config = crate::model::ModelConfig {
            num_layers: 4,
            max_seq_len: 64,
            ..Default::default()
        };
        let w = GpuModelWrapper::new(
            SpyEngine::default(),
            config,
            crate::model::Architecture::Llama,
        );
        // Rollback-based speculation must refuse a device engine.
        let mut ctx = w.create_context(std::sync::Arc::from(crate::backend::default_backend()));
        let mut ts = crate::sampling::Sampler::new(crate::sampling::SamplerConfig::greedy(), 4);
        let mut dec =
            crate::model::SpeculativeDecoder::new(crate::model::SpeculativeConfig::default());
        let err = dec
            .generate_self_speculative(&w, &mut ctx, &mut ts, &[1], 4, 0, 1)
            .unwrap_err();
        assert!(err.to_string().contains("cannot use the model"), "{err}");
        let ctx = w.create_context(std::sync::Arc::from(crate::backend::default_backend()));
        assert!(ctx.kv_cache.k_cache.is_empty() && ctx.kv_cache.v_cache.is_empty());
    }

    fn wrapper() -> GpuModelWrapper<SpyEngine> {
        GpuModelWrapper::new(
            SpyEngine::default(),
            crate::model::ModelConfig::default(),
            crate::model::Architecture::Llama,
        )
    }

    /// The probe/driver split exists so an unsupported engine is untouched.
    /// Returning the error is half the contract; not having prefilled or reset
    /// on the way to it is the other half, and only this asserts it.
    #[test]
    fn hidden_states_on_an_unsupported_engine_errors_without_touching_it() {
        let w = wrapper();
        let mut ctx = crate::model::InferenceContext::new(
            &crate::model::ModelConfig::default(),
            std::sync::Arc::new(crate::backend::cpu::CpuBackend::new()),
        );
        let err = w
            .hidden_states(&[1, 2, 3], &mut ctx)
            .expect_err("an engine without hidden-state support must not answer");
        assert!(
            matches!(err, crate::model::ModelError::UnsupportedCapability(_)),
            "expected UnsupportedCapability, got {err:?}"
        );
        let spy = w.gpu.lock().expect("spy lock");
        assert_eq!(spy.prefills, 0, "must not prefill before the probe passes");
        assert_eq!(spy.resets, 0, "must not reset an engine it cannot use");
        assert_eq!(
            ctx.position, 0,
            "ctx must not advance on an unsupported path"
        );
    }

    #[test]
    fn dspark_on_an_unsupported_engine_declines_without_touching_it() {
        let w = wrapper();
        let mut ctx = crate::model::InferenceContext::new(
            &crate::model::ModelConfig::default(),
            std::sync::Arc::new(crate::backend::cpu::CpuBackend::new()),
        );
        let mut sampler =
            crate::sampling::Sampler::new(crate::sampling::SamplerConfig::default(), 8);
        assert!(
            w.dspark_generate(&[1, 2], &mut ctx, 4, &[0], &mut sampler)
                .is_none(),
            "None means 'run plain decode', which is what an engine without \
             draft weights must produce"
        );
        let spy = w.gpu.lock().expect("spy lock");
        // `reset` is the ONLY observable side effect on this path — the
        // wrapper's DSpark branch never prefills — so asserting on prefills
        // here would be decorative. This assertion carries the guard, and a
        // deleted probe trips it (verified by mutation).
        assert_eq!(
            spy.resets, 0,
            "must not reset an engine it cannot draft with"
        );
    }

    /// An empty token slice is a caller bug, and it must be caught before the
    /// capability probe so the diagnostic names the real problem.
    #[test]
    fn hidden_states_rejects_an_empty_prompt() {
        let w = wrapper();
        let mut ctx = crate::model::InferenceContext::new(
            &crate::model::ModelConfig::default(),
            std::sync::Arc::new(crate::backend::cpu::CpuBackend::new()),
        );
        let err = w
            .hidden_states(&[], &mut ctx)
            .expect_err("empty is invalid");
        assert!(
            matches!(err, crate::model::ModelError::ConfigError(_)),
            "expected ConfigError for an empty prompt, got {err:?}"
        );
    }
}
