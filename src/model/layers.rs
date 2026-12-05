//! Neural network layer building blocks
//!
//! This module provides common layer types used in transformer models.

use crate::backend::{Backend, BackendResult};
use crate::tensor::{DType, Tensor};

use super::error::{ModelError, ModelResult};

/// Linear (fully connected) layer: y = x @ W + b
///
/// GGUF convention: weight is stored as [in_features, out_features]
/// This is transposed from the typical PyTorch convention [out_features, in_features]
#[derive(Debug, Clone)]
pub struct Linear {
    /// Weight matrix [in_features, out_features] (GGUF convention)
    pub weight: Tensor,
    /// Optional bias `[out_features]`
    pub bias: Option<Tensor>,
    /// Input dimension
    pub in_features: usize,
    /// Output dimension
    pub out_features: usize,
}

impl Linear {
    /// Create a new linear layer
    pub fn new(weight: Tensor, bias: Option<Tensor>) -> ModelResult<Self> {
        if weight.ndim() != 2 {
            return Err(ModelError::ConfigError("Linear weight must be 2D".into()));
        }

        // GGUF convention: [in_features, out_features]
        let in_features = weight.shape()[0];
        let out_features = weight.shape()[1];

        if let Some(ref b) = bias
            && b.shape() != [out_features]
        {
            return Err(ModelError::TensorShapeMismatch {
                name: "bias".into(),
                expected: vec![out_features],
                got: b.shape().to_vec(),
            });
        }

        Ok(Self {
            weight,
            bias,
            in_features,
            out_features,
        })
    }

    /// Forward pass: y = x @ W + b
    pub fn forward(
        &self,
        x: &Tensor,
        out: &mut Tensor,
        backend: &dyn Backend,
    ) -> BackendResult<()> {
        // vec_mat only handles F32; vec_mat_q handles quantized AND half (F16/BF16)
        if self.weight.dtype() == crate::tensor::DType::F32 {
            backend.vec_mat(x, &self.weight, out)?;
        } else {
            backend.vec_mat_q(x, &self.weight, out)?;
        }

        if let Some(ref bias) = self.bias {
            let out_data = out.as_f32_mut()?;
            let bias_data = bias.as_f32()?;
            for (o, &b) in out_data.iter_mut().zip(bias_data.iter()) {
                *o += b;
            }
        }

        Ok(())
    }

    /// Forward pass without bias: y = x @ W
    /// This is useful when bias needs to be applied after another operation (e.g., RoPE)
    pub fn forward_no_bias(
        &self,
        x: &Tensor,
        out: &mut Tensor,
        backend: &dyn Backend,
    ) -> BackendResult<()> {
        if self.weight.dtype() == crate::tensor::DType::F32 {
            backend.vec_mat(x, &self.weight, out)?;
        } else {
            backend.vec_mat_q(x, &self.weight, out)?;
        }
        Ok(())
    }

    /// [`Self::forward`] for several inputs: `outs[t] = xs[t] @ W + b`, each
    /// equal to what `forward` produces. Quantized and half weights go
    /// through [`Backend::vec_mat_q_batch`], which reuses the weights across
    /// inputs; F32 weights run `forward` per input.
    pub fn forward_batch(
        &self,
        xs: &[&Tensor],
        outs: &mut [Tensor],
        backend: &dyn Backend,
    ) -> BackendResult<()> {
        if self.weight.dtype() == crate::tensor::DType::F32 {
            for (x, out) in xs.iter().zip(outs.iter_mut()) {
                self.forward(x, out, backend)?;
            }
            return Ok(());
        }
        backend.vec_mat_q_batch(xs, &self.weight, outs)?;
        for out in outs.iter_mut() {
            self.apply_bias(out, backend)?;
        }
        Ok(())
    }

    /// Apply bias to output tensor (if bias exists)
    pub fn apply_bias(&self, out: &mut Tensor, _backend: &dyn Backend) -> BackendResult<()> {
        if let Some(ref bias) = self.bias {
            let out_data = out.as_f32_mut()?;
            let bias_data = bias.as_f32()?;
            for (o, &b) in out_data.iter_mut().zip(bias_data.iter()) {
                *o += b;
            }
        }
        Ok(())
    }
}

/// RMS Normalization layer
#[derive(Debug)]
pub struct RMSNorm {
    /// Learned scale parameter `[hidden_size]`
    pub weight: Tensor,
    /// Epsilon for numerical stability
    pub eps: f32,
    /// Hidden dimension
    pub hidden_size: usize,
}

impl RMSNorm {
    /// Create a new RMS normalization layer
    pub fn new(weight: Tensor, eps: f32) -> ModelResult<Self> {
        if weight.ndim() != 1 {
            return Err(ModelError::ConfigError("RMSNorm weight must be 1D".into()));
        }

        let hidden_size = weight.shape()[0];

        Ok(Self {
            weight,
            eps,
            hidden_size,
        })
    }

    /// Forward pass: out = x / rms(x) * weight
    pub fn forward(
        &self,
        x: &Tensor,
        out: &mut Tensor,
        backend: &dyn Backend,
    ) -> BackendResult<()> {
        backend.rms_norm(x, &self.weight, self.eps, out)
    }
}

/// Layer Normalization (used by GPT-2, BLOOM, Falcon, etc.)
#[derive(Debug)]
pub struct LayerNorm {
    /// Learned scale parameter `[hidden_size]`
    pub weight: Tensor,
    /// Learned bias parameter `[hidden_size]`
    pub bias: Tensor,
    /// Epsilon for numerical stability
    pub eps: f32,
    /// Hidden dimension
    pub hidden_size: usize,
}

impl LayerNorm {
    /// Create a new layer normalization layer
    pub fn new(weight: Tensor, bias: Tensor, eps: f32) -> ModelResult<Self> {
        if weight.ndim() != 1 {
            return Err(ModelError::ConfigError(
                "LayerNorm weight must be 1D".into(),
            ));
        }
        let hidden_size = weight.shape()[0];
        Ok(Self {
            weight,
            bias,
            eps,
            hidden_size,
        })
    }

    /// Forward pass: out = (x - mean(x)) / sqrt(var(x) + eps) * weight + bias
    pub fn forward(
        &self,
        x: &Tensor,
        out: &mut Tensor,
        _backend: &dyn Backend,
    ) -> BackendResult<()> {
        let x_data = x.as_f32()?;
        let out_data = out.as_f32_mut()?;
        let w_data = self.weight.as_f32()?;
        let b_data = self.bias.as_f32()?;
        let n = self.hidden_size;

        let mean: f32 = x_data[..n].iter().sum::<f32>() / n as f32;
        let var: f32 = x_data[..n]
            .iter()
            .map(|&v| (v - mean) * (v - mean))
            .sum::<f32>()
            / n as f32;
        let std_inv = 1.0 / (var + self.eps).sqrt();

        for i in 0..n {
            out_data[i] = (x_data[i] - mean) * std_inv * w_data[i] + b_data[i];
        }
        Ok(())
    }
}

/// Unified normalization layer (RMSNorm or LayerNorm)
#[derive(Debug)]
pub enum NormLayer {
    RMS(RMSNorm),
    Layer(LayerNorm),
}

impl NormLayer {
    pub fn forward(
        &self,
        x: &Tensor,
        out: &mut Tensor,
        backend: &dyn Backend,
    ) -> BackendResult<()> {
        match self {
            Self::RMS(norm) => norm.forward(x, out, backend),
            Self::Layer(norm) => norm.forward(x, out, backend),
        }
    }

    pub fn hidden_size(&self) -> usize {
        match self {
            Self::RMS(n) => n.hidden_size,
            Self::Layer(n) => n.hidden_size,
        }
    }

    pub fn weight(&self) -> &Tensor {
        match self {
            Self::RMS(n) => &n.weight,
            Self::Layer(n) => &n.weight,
        }
    }

    pub fn eps(&self) -> f32 {
        match self {
            Self::RMS(n) => n.eps,
            Self::Layer(n) => n.eps,
        }
    }

    pub fn as_rms(&self) -> Option<&RMSNorm> {
        match self {
            Self::RMS(n) => Some(n),
            Self::Layer(_) => None,
        }
    }

    pub fn as_layer_norm(&self) -> Option<&LayerNorm> {
        match self {
            Self::Layer(n) => Some(n),
            Self::RMS(_) => None,
        }
    }

    pub fn is_layer_norm(&self) -> bool {
        matches!(self, Self::Layer(_))
    }

    pub fn bias(&self) -> Option<&Tensor> {
        match self {
            Self::Layer(n) => Some(&n.bias),
            Self::RMS(_) => None,
        }
    }
}

/// Self-attention layer with Grouped Query Attention support
#[derive(Debug)]
pub struct Attention {
    /// Query projection
    pub wq: Linear,
    /// Key projection
    pub wk: Linear,
    /// Value projection
    pub wv: Linear,
    /// Output projection
    pub wo: Linear,
    /// Number of attention heads
    pub num_heads: usize,
    /// Number of key-value heads (for GQA)
    pub num_kv_heads: usize,
    /// Dimension per head for traditional models (hidden_size / num_heads)
    pub head_dim: usize,
    /// Per-head key/query dimension (may differ from head_dim)
    pub key_length: usize,
    /// Per-head value dimension (may differ from head_dim)
    pub value_length: usize,
    /// Number of RoPE dimensions per head (may be less than key_length)
    pub rope_dims: usize,
    /// Dimension used in RoPE frequency denominator: freq = 1/base^(2i/rope_freq_dim).
    /// Usually equals rope_dims. For Gemma 4 global layers, equals full head_dim (512)
    /// even though only rope_dims (128) dimensions are rotated.
    pub rope_freq_dim: usize,
    /// Attention scale factor (1 / sqrt(key_length))
    pub scale: f32,
    /// Whether to use NeoX-style RoPE (Qwen2) or normal style (LLaMA)
    pub use_neox_rope: bool,
    /// Whether Q projection includes an attention gate
    pub has_attention_gate: bool,
    /// Optional per-head Q normalization (Qwen3)
    pub q_norm: Option<RMSNorm>,
    /// Optional per-head K normalization (Qwen3)
    pub k_norm: Option<RMSNorm>,
    /// Whether QK normalization is applied AFTER RoPE instead of before
    /// (Hunyuan). Qwen3-style QK-norm (the default) applies it before RoPE.
    pub qk_norm_after_rope: bool,
    /// Attention logit softcap (Gemma2: 50.0, 0.0 = disabled)
    pub attn_logit_softcap: f32,
    /// If true, partial RoPE applies to the LAST rope_dims per head [nope|rope].
    /// If false (default), partial RoPE applies to the FIRST rope_dims [rope|nope].
    /// No loader sets it today (Qwen3Next and Qwen 3.5 / 3.6 both rotate the
    /// leading dims, in HF and in their GGUFs); it is kept, and honoured by
    /// the CPU, CUDA and DX12 paths, for a layout that does store the rotated
    /// slice last.
    pub rope_partial_at_end: bool,
    /// Sliding window size for local attention (0 = full attention).
    pub sliding_window: usize,
    /// Apply raw RMS norm to V values (Gemma 4). No learned weights, just normalization.
    pub normalize_v: bool,
    /// MRoPE dimension sections (pairs per position axis), as Qwen 3.5 / 3.6
    /// GGUFs record them. They choose which position axis (temporal, height,
    /// width) drives each rotary pair; every pair keeps the standard
    /// frequency `1 / base^(2i / rope_dims)`. This runtime feeds text only,
    /// where all axes carry the same position, so MRoPE equals plain RoPE
    /// and the sections do not change the forward (HF's
    /// `Qwen3_5MoeTextRotaryEmbedding` gives identical cos/sin to standard
    /// RoPE for text positions). Kept for the distributed protocol and for
    /// backends that refuse what they cannot place.
    pub mrope_sections: Option<Vec<usize>>,
}

impl Attention {
    /// Create a new attention layer
    pub fn new(
        wq: Linear,
        wk: Linear,
        wv: Linear,
        wo: Linear,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
    ) -> Self {
        Self::with_rope_type(wq, wk, wv, wo, num_heads, num_kv_heads, head_dim, false)
    }

    /// Create a new attention layer with explicit RoPE type
    #[allow(clippy::too_many_arguments)]
    pub fn with_rope_type(
        wq: Linear,
        wk: Linear,
        wv: Linear,
        wo: Linear,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        use_neox_rope: bool,
    ) -> Self {
        Self {
            wq,
            wk,
            wv,
            wo,
            num_heads,
            num_kv_heads,
            head_dim,
            key_length: head_dim,
            value_length: head_dim,
            rope_dims: head_dim,
            rope_freq_dim: head_dim,
            normalize_v: false,
            mrope_sections: None,
            scale: 1.0 / (head_dim as f32).sqrt(),
            use_neox_rope,
            has_attention_gate: false,
            q_norm: None,
            k_norm: None,
            qk_norm_after_rope: false,
            attn_logit_softcap: 0.0,
            rope_partial_at_end: false,
            sliding_window: 0,
        }
    }

    /// Create attention with explicit key/value/rope dimensions (for Qwen3Next etc.)
    #[allow(clippy::too_many_arguments)]
    pub fn with_kv_dims(
        wq: Linear,
        wk: Linear,
        wv: Linear,
        wo: Linear,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        key_length: usize,
        value_length: usize,
        rope_dims: usize,
        use_neox_rope: bool,
        has_attention_gate: bool,
    ) -> Self {
        Self {
            wq,
            wk,
            wv,
            wo,
            num_heads,
            num_kv_heads,
            head_dim,
            key_length,
            value_length,
            rope_dims,
            rope_freq_dim: rope_dims,
            normalize_v: false,
            mrope_sections: None,
            scale: 1.0 / (key_length as f32).sqrt(),
            use_neox_rope,
            has_attention_gate,
            q_norm: None,
            k_norm: None,
            qk_norm_after_rope: false,
            attn_logit_softcap: 0.0,
            rope_partial_at_end: false,
            sliding_window: 0,
        }
    }

    /// Set the RoPE frequency computation dimension (denominator in freq formula).
    /// Used when rope_freq_dim differs from rope_dims (e.g., Gemma 4 global layers).
    pub fn set_rope_freq_dim(&mut self, dim: usize) {
        self.rope_freq_dim = dim;
    }

    /// Why the TurboQuant KV path cannot run this layer faithfully, if it
    /// cannot. That path attends over every cached key with a plain softmax
    /// and rotates through the backend's compact RoPE, so it has no logit
    /// softcap, sliding-window mask, `rope_freq_dim` denominator or V norm.
    /// A window no shorter than the cache (`max_seq_len`) never masks a key
    /// and is accepted. The cache also holds one geometry for K, V and every
    /// layer (`head_dim` wide, `num_kv_heads` heads), so a layer that differs
    /// is refused rather than sliced past the end or truncated.
    pub fn turboquant_unsupported(
        &self,
        max_seq_len: usize,
        head_dim: usize,
        num_kv_heads: usize,
    ) -> Option<String> {
        if self.key_length != self.value_length {
            return Some(format!(
                "a value width ({}) different from the key width ({})",
                self.value_length, self.key_length
            ));
        }
        if self.key_length != head_dim || self.num_kv_heads != num_kv_heads {
            return Some(format!(
                "a layer geometry ({} KV heads x {}) different from the cache's ({} x {})",
                self.num_kv_heads, self.key_length, num_kv_heads, head_dim
            ));
        }
        if self.attn_logit_softcap > 0.0 {
            return Some(format!(
                "attention logit softcapping ({})",
                self.attn_logit_softcap
            ));
        }
        if self.sliding_window > 0 && self.sliding_window < max_seq_len {
            return Some(format!(
                "sliding-window attention ({})",
                self.sliding_window
            ));
        }
        if self.rope_dims > 0
            && self.rope_dims < self.key_length
            && self.rope_freq_dim != self.rope_dims
        {
            return Some(format!(
                "a RoPE frequency dimension ({}) other than the rotated width ({})",
                self.rope_freq_dim, self.rope_dims
            ));
        }
        if self.normalize_v {
            return Some("value normalization".to_string());
        }
        None
    }

    /// Set whether partial RoPE applies to the end of each head (see
    /// `rope_partial_at_end`).
    pub fn set_rope_partial_at_end(&mut self, at_end: bool) {
        self.rope_partial_at_end = at_end;
    }

    /// Set QK normalization layers (used by Qwen3/Qwen3Moe)
    pub fn set_qk_norms(&mut self, q_norm: RMSNorm, k_norm: RMSNorm) {
        self.q_norm = Some(q_norm);
        self.k_norm = Some(k_norm);
    }

    /// Set whether QK normalization is applied after RoPE instead of before
    /// (Hunyuan; default is before-RoPE, used by Qwen3).
    pub fn set_qk_norm_after_rope(&mut self, after_rope: bool) {
        self.qk_norm_after_rope = after_rope;
    }

    /// Set attention logit softcap (Gemma2: 50.0, 0.0 = disabled)
    pub fn set_attn_logit_softcap(&mut self, cap: f32) {
        self.attn_logit_softcap = cap;
    }

    pub fn set_sliding_window(&mut self, window: usize) {
        self.sliding_window = window;
    }

    /// Forward pass with KV cache
    ///
    /// Supports standard attention and Qwen3Next-style attention with:
    /// - Separate nope/rope dimensions (partial RoPE application)
    /// - Attention gating (Q includes gate component)
    /// - Different key_length/value_length from head_dim
    ///
    /// KV caches: `[num_kv_heads, max_seq_len, key_length]`
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        x: &Tensor,
        k_cache: &mut Tensor,
        v_cache: &mut Tensor,
        pos: usize,
        freq_base: f32,
        freq_scale: f32,
        backend: &dyn Backend,
        skip_kv: bool,
    ) -> ModelResult<Tensor> {
        let hidden_size = x.shape().last().copied().unwrap_or(0);
        let seq_len = if x.ndim() == 1 { 1 } else { x.shape()[0] };
        let kl = self.key_length;
        let vl = self.value_length;

        let x_vec = if x.ndim() == 2 {
            let x_data = x.as_f32()?;
            let start = (seq_len - 1) * hidden_size;
            Tensor::from_f32(&x_data[start..start + hidden_size], vec![hidden_size])?
        } else {
            x.clone()
        };

        // Determine Q output size: with gate, Q outputs Q proper + gate
        let q_out_size = self.wq.out_features;
        let mut q_raw = Tensor::zeros(vec![q_out_size], DType::F32);
        self.wq.forward(&x_vec, &mut q_raw, backend)?;

        // K/V projection: skip for shared KV layers (they reuse anchor's cache)
        let mut k = Tensor::zeros(vec![self.num_kv_heads * kl], DType::F32);
        let mut v = Tensor::zeros(vec![self.num_kv_heads * vl], DType::F32);
        if !skip_kv {
            self.wk.forward(&x_vec, &mut k, backend)?;
            self.wv.forward(&x_vec, &mut v, backend)?;
        }

        let attn_flat = self.attend(
            &q_raw, k, v, k_cache, v_cache, pos, freq_base, freq_scale, backend, skip_kv,
        )?;

        // Output projection
        let mut out = Tensor::zeros(vec![hidden_size], DType::F32);
        self.wo.forward(&attn_flat, &mut out, backend)?;

        Ok(out)
    }

    /// [`Self::forward`] for consecutive tokens at positions `start_pos..`:
    /// the Q/K/V and output projections run batched across tokens
    /// ([`Linear::forward_batch`]), and [`Self::attend`] runs per token in
    /// order, so each token sees exactly the KV-cache state `forward` would
    /// give it. Each output equals `forward` for that token.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_batch(
        &self,
        xs: &[&Tensor],
        k_cache: &mut Tensor,
        v_cache: &mut Tensor,
        start_pos: usize,
        freq_base: f32,
        freq_scale: f32,
        backend: &dyn Backend,
        skip_kv: bool,
    ) -> ModelResult<Vec<Tensor>> {
        let n = xs.len();
        let (kl, vl) = (self.key_length, self.value_length);
        let zeros = |len: usize| -> Vec<Tensor> {
            (0..n)
                .map(|_| Tensor::zeros(vec![len], DType::F32))
                .collect()
        };
        let mut q_raw = zeros(self.wq.out_features);
        self.wq.forward_batch(xs, &mut q_raw, backend)?;
        let mut k = zeros(self.num_kv_heads * kl);
        let mut v = zeros(self.num_kv_heads * vl);
        if !skip_kv {
            self.wk.forward_batch(xs, &mut k, backend)?;
            self.wv.forward_batch(xs, &mut v, backend)?;
        }

        let mut attn_flat = Vec::with_capacity(n);
        for (i, ((q, k), v)) in q_raw.iter().zip(k).zip(v).enumerate() {
            attn_flat.push(self.attend(
                q,
                k,
                v,
                k_cache,
                v_cache,
                start_pos + i,
                freq_base,
                freq_scale,
                backend,
                skip_kv,
            )?);
        }

        let hidden_size = self.wo.out_features;
        let refs: Vec<&Tensor> = attn_flat.iter().collect();
        let mut out = zeros(hidden_size);
        self.wo.forward_batch(&refs, &mut out, backend)?;
        Ok(out)
    }

    /// Everything [`Self::forward`] does between the Q/K/V projections and
    /// the output projection, for one token at `pos`: Q/gate split, QK norm,
    /// V norm, RoPE, KV-cache write, attention over the cache, and the
    /// attention gate. Returns the flat pre-output-projection vector.
    #[allow(clippy::too_many_arguments)]
    fn attend(
        &self,
        q_raw: &Tensor,
        k: Tensor,
        v: Tensor,
        k_cache: &mut Tensor,
        v_cache: &mut Tensor,
        pos: usize,
        freq_base: f32,
        freq_scale: f32,
        backend: &dyn Backend,
        skip_kv: bool,
    ) -> ModelResult<Tensor> {
        let kl = self.key_length;
        let vl = self.value_length;

        // Split Q into q_proper and gate if attention gating is active
        // Per head in Q output: [q_proper(kl) | gate(vl)]
        let (q_proper_data, gate_data) = if self.has_attention_gate {
            let raw = q_raw.as_f32()?;
            let q_proper_len = self.num_heads * kl;
            let gate_len = self.num_heads * vl;
            if raw.len() >= q_proper_len + gate_len {
                // Per-head split: each head has (kl + vl) contiguous elements
                let per_head_total = kl + vl;
                let mut q_buf = vec![0.0f32; q_proper_len];
                let mut g_buf = vec![0.0f32; gate_len];
                for h in 0..self.num_heads {
                    let src = h * per_head_total;
                    let q_dst = h * kl;
                    let g_dst = h * vl;
                    q_buf[q_dst..q_dst + kl].copy_from_slice(&raw[src..src + kl]);
                    g_buf[g_dst..g_dst + vl].copy_from_slice(&raw[src + kl..src + kl + vl]);
                }
                (q_buf, Some(g_buf))
            } else {
                (raw.to_vec(), None)
            }
        } else {
            (q_raw.as_f32()?.to_vec(), None)
        };

        let q_flat = Tensor::from_f32(&q_proper_data, vec![self.num_heads * kl])?;

        // Reshape for per-head operations
        let mut q_reshaped = q_flat.reshape(vec![self.num_heads, 1, kl])?;
        let mut k_reshaped = k.reshape(vec![self.num_kv_heads, 1, kl])?;
        let mut v_reshaped = v.reshape(vec![self.num_kv_heads, 1, vl])?;

        // Per-head QK normalization — applied before RoPE (Qwen3) unless
        // qk_norm_after_rope is set (Hunyuan applies it after).
        if !self.qk_norm_after_rope {
            self.apply_qk_norm(&mut q_reshaped, &mut k_reshaped, skip_kv)?;
        }

        // V normalization: raw RMS norm without learned weights (Gemma 4)
        if !skip_kv && self.normalize_v {
            let v_data = v_reshaped.as_f32_mut()?;
            let eps = self.q_norm.as_ref().map(|n| n.eps).unwrap_or(1e-6);
            for h in 0..self.num_kv_heads {
                let offset = h * vl;
                let head_slice = &v_data[offset..offset + vl];
                let ss: f32 = head_slice.iter().map(|x| x * x).sum::<f32>() / vl as f32;
                let rms_inv = 1.0 / (ss + eps).sqrt();
                let v_out = &mut v_data[offset..offset + vl];
                for v in v_out.iter_mut() {
                    *v *= rms_inv;
                }
            }
        }

        // Partial RoPE: rotate only `rope_dims` dimensions per head.
        // Two layouts:
        //   rope_partial_at_end=false (default; Qwen3Next, Qwen3.5, Phi-2, ...):
        //       [rope | nope] - rotate FIRST dims
        //   rope_partial_at_end=true: [nope | rope] - rotate LAST dims
        //
        // Frequency computation uses `rope_freq_dim` (not `rope_dims`) as the
        // denominator: freq[i] = 1 / freq_base^(2i / rope_freq_dim).
        // For most models rope_freq_dim == rope_dims. For Gemma 4 global
        // layers, rope_freq_dim = 512 (full head_dim) but rope_dims = 128
        // (only 64 pairs are rotated).
        if self.rope_dims > 0 && self.rope_dims < kl {
            let rope_offset = if self.rope_partial_at_end {
                kl - self.rope_dims
            } else {
                0
            };
            // MRoPE sections do not change text-position RoPE (see
            // `mrope_sections`), so only a frequency denominator other than
            // the rotated width needs the inline loop.
            let needs_inline = self.rope_freq_dim != self.rope_dims;

            if needs_inline {
                // Inline RoPE: needed when freq_dim != rope_dims (Gemma 4 global).
                let freq_dim = self.rope_freq_dim;
                let half_rope = self.rope_dims / 2;
                let position = pos as f32 / freq_scale;
                let neox_half = half_rope;

                let q_out = q_reshaped.as_f32_mut()?;
                let k_out = k_reshaped.as_f32_mut()?;

                for i in 0..half_rope {
                    let freq = 1.0 / freq_base.powf((2 * i) as f32 / freq_dim as f32);
                    let theta = position * freq;
                    let cos_t = theta.cos();
                    let sin_t = theta.sin();

                    for h in 0..self.num_heads {
                        let base = h * kl + rope_offset;
                        if self.use_neox_rope {
                            let idx0 = base + i;
                            let idx1 = base + i + neox_half;
                            let x0 = q_out[idx0];
                            let x1 = q_out[idx1];
                            q_out[idx0] = x0 * cos_t - x1 * sin_t;
                            q_out[idx1] = x0 * sin_t + x1 * cos_t;
                        } else {
                            let idx0 = base + 2 * i;
                            let idx1 = base + 2 * i + 1;
                            let x0 = q_out[idx0];
                            let x1 = q_out[idx1];
                            q_out[idx0] = x0 * cos_t - x1 * sin_t;
                            q_out[idx1] = x0 * sin_t + x1 * cos_t;
                        }
                    }

                    for h in 0..self.num_kv_heads {
                        let base = h * kl + rope_offset;
                        if self.use_neox_rope {
                            let idx0 = base + i;
                            let idx1 = base + i + neox_half;
                            let x0 = k_out[idx0];
                            let x1 = k_out[idx1];
                            k_out[idx0] = x0 * cos_t - x1 * sin_t;
                            k_out[idx1] = x0 * sin_t + x1 * cos_t;
                        } else {
                            let idx0 = base + 2 * i;
                            let idx1 = base + 2 * i + 1;
                            let x0 = k_out[idx0];
                            let x1 = k_out[idx1];
                            k_out[idx0] = x0 * cos_t - x1 * sin_t;
                            k_out[idx1] = x0 * sin_t + x1 * cos_t;
                        }
                    }
                }
            } else {
                // Standard partial RoPE via backend: extract rope dims into
                // a compact tensor, apply backend.rope(), copy back.
                let q_data = q_reshaped.as_f32()?.to_vec();
                let k_data = k_reshaped.as_f32()?.to_vec();

                let mut q_rope = vec![0.0f32; self.num_heads * self.rope_dims];
                let mut k_rope = vec![0.0f32; self.num_kv_heads * self.rope_dims];

                for h in 0..self.num_heads {
                    let src = h * kl + rope_offset;
                    let dst = h * self.rope_dims;
                    q_rope[dst..dst + self.rope_dims]
                        .copy_from_slice(&q_data[src..src + self.rope_dims]);
                }
                for h in 0..self.num_kv_heads {
                    let src = h * kl + rope_offset;
                    let dst = h * self.rope_dims;
                    k_rope[dst..dst + self.rope_dims]
                        .copy_from_slice(&k_data[src..src + self.rope_dims]);
                }

                let mut q_rope_t =
                    Tensor::from_f32(&q_rope, vec![self.num_heads, 1, self.rope_dims])?;
                let mut k_rope_t =
                    Tensor::from_f32(&k_rope, vec![self.num_kv_heads, 1, self.rope_dims])?;

                backend.rope(
                    &mut q_rope_t,
                    &mut k_rope_t,
                    pos,
                    freq_base,
                    freq_scale,
                    self.use_neox_rope,
                )?;

                let q_rope_out = q_rope_t.as_f32()?;
                let k_rope_out = k_rope_t.as_f32()?;
                let q_out = q_reshaped.as_f32_mut()?;
                let k_out = k_reshaped.as_f32_mut()?;

                for h in 0..self.num_heads {
                    let dst = h * kl + rope_offset;
                    let src = h * self.rope_dims;
                    q_out[dst..dst + self.rope_dims]
                        .copy_from_slice(&q_rope_out[src..src + self.rope_dims]);
                }
                for h in 0..self.num_kv_heads {
                    let dst = h * kl + rope_offset;
                    let src = h * self.rope_dims;
                    k_out[dst..dst + self.rope_dims]
                        .copy_from_slice(&k_rope_out[src..src + self.rope_dims]);
                }
            }
        } else {
            // Standard: RoPE on all dimensions
            backend.rope(
                &mut q_reshaped,
                &mut k_reshaped,
                pos,
                freq_base,
                freq_scale,
                self.use_neox_rope,
            )?;
        }

        if self.qk_norm_after_rope {
            self.apply_qk_norm(&mut q_reshaped, &mut k_reshaped, skip_kv)?;
        }

        let max_seq_len = k_cache.shape()[1];
        let num_kv_heads = self.num_kv_heads;

        // Write K, V to cache (skip for shared KV layers)
        if !skip_kv {
            {
                let k_cache_data = k_cache.as_f32_mut()?;
                let k_new_data = k_reshaped.as_f32()?;
                for h in 0..num_kv_heads {
                    let cache_offset = h * max_seq_len * kl + pos * kl;
                    let new_offset = h * kl;
                    k_cache_data[cache_offset..cache_offset + kl]
                        .copy_from_slice(&k_new_data[new_offset..new_offset + kl]);
                }
            }
            {
                let v_cache_data = v_cache.as_f32_mut()?;
                let v_new_data = v_reshaped.as_f32()?;
                for h in 0..num_kv_heads {
                    let cache_offset = h * max_seq_len * vl + pos * vl;
                    let new_offset = h * vl;
                    v_cache_data[cache_offset..cache_offset + vl]
                        .copy_from_slice(&v_new_data[new_offset..new_offset + vl]);
                }
            }
        }

        // Compute attention
        let kv_len = pos + 1;
        let mut attn_out = Tensor::zeros(vec![self.num_heads, 1, vl], DType::F32);

        // A window no shorter than the context so far masks nothing, so the
        // fast path stays exact until a key actually falls outside it.
        let window_active = self.sliding_window > 0 && kv_len > self.sliding_window;
        if self.attn_logit_softcap > 0.0 || window_active {
            // Manual attention loop: required for logit softcapping (Gemma2)
            // and/or an active sliding window (Gemma 4, Mistral). The fast
            // backend.attention_cached path doesn't support either. Parallel
            // over heads and limited to the window's keys.
            let cap = self.attn_logit_softcap;
            let num_queries_per_kv = self.num_heads / self.num_kv_heads;
            let max_seq_len = k_cache.shape()[1];

            let q_data = q_reshaped.as_f32()?;
            let k_data = k_cache.as_f32()?;
            let v_data = v_cache.as_f32()?;
            let out_data = attn_out.as_f32_mut()?;

            let k_head_stride = max_seq_len * kl;
            let v_head_stride = max_seq_len * vl;
            // A sliding window of `w` keeps the last `w` keys, the query's own
            // position included (HF's convention; the windowed mistral
            // HF-parity fixture pins it), so only `kv_start..=pos` is scored.
            let kv_start = if self.sliding_window > 0 {
                (pos + 1).saturating_sub(self.sliding_window)
            } else {
                0
            };
            let scale = self.scale;

            {
                use rayon::prelude::*;
                out_data[..self.num_heads * vl]
                    .par_chunks_mut(vl)
                    .enumerate()
                    // One score buffer per worker thread, reused across the
                    // heads it handles (no per-head allocation).
                    .for_each_init(Vec::new, |scores: &mut Vec<f32>, (head, out_vec)| {
                        let kv_head = head / num_queries_per_kv;
                        let q_vec = &q_data[head * kl..(head + 1) * kl];
                        let k_base = kv_head * k_head_stride;
                        let v_base = kv_head * v_head_stride;

                        scores.clear();
                        scores.extend((kv_start..=pos).map(|kv_pos| {
                            let k_offset = k_base + kv_pos * kl;
                            let dot = crate::backend::cpu::simd::dot_f32(
                                q_vec,
                                &k_data[k_offset..k_offset + kl],
                            );
                            let score = dot * scale;
                            if cap > 0.0 {
                                cap * (score / cap).tanh()
                            } else {
                                score
                            }
                        }));

                        // Softmax
                        let max_score = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                        let mut sum = 0.0f32;
                        for s in scores.iter_mut() {
                            *s = (*s - max_score).exp();
                            sum += *s;
                        }
                        let inv_sum = 1.0 / sum;

                        // Weighted sum of values
                        out_vec.fill(0.0);
                        for (i, &score_val) in scores.iter().enumerate() {
                            let w = score_val * inv_sum;
                            if w > 1e-8 {
                                let v_offset = v_base + (kv_start + i) * vl;
                                crate::backend::cpu::simd::axpy_f32(
                                    w,
                                    &v_data[v_offset..v_offset + vl],
                                    out_vec,
                                );
                            }
                        }
                    });
            }
        } else {
            backend.attention_cached(
                &q_reshaped,
                k_cache,
                v_cache,
                &mut attn_out,
                self.scale,
                kv_len,
            )?;
        }

        // Apply attention gate: output = sigmoid(gate) * attn_output
        let attn_flat = if let Some(ref gate) = gate_data {
            let attn_data = attn_out.as_f32()?;
            let total = self.num_heads * vl;
            let mut gated = vec![0.0f32; total];
            for i in 0..total {
                let sigmoid_g = 1.0 / (1.0 + (-gate[i]).exp());
                gated[i] = sigmoid_g * attn_data[i];
            }
            Tensor::from_f32(&gated, vec![total])?
        } else {
            attn_out.reshape(vec![self.num_heads * vl])?
        };

        Ok(attn_flat)
    }

    /// Apply per-head Q/K RMSNorm in place. Called either before or after
    /// RoPE depending on `qk_norm_after_rope`.
    fn apply_qk_norm(
        &self,
        q_reshaped: &mut Tensor,
        k_reshaped: &mut Tensor,
        skip_kv: bool,
    ) -> ModelResult<()> {
        let kl = self.key_length;
        if let Some(ref q_norm) = self.q_norm {
            let q_data = q_reshaped.as_f32()?.to_vec();
            let q_out = q_reshaped.as_f32_mut()?;
            let norm_w = q_norm.weight.as_f32()?;
            let norm_dim = norm_w.len();
            for h in 0..self.num_heads {
                let offset = h * kl;
                let head_slice = &q_data[offset..offset + kl];
                let ss: f32 =
                    head_slice[..norm_dim].iter().map(|x| x * x).sum::<f32>() / norm_dim as f32;
                let rms = (ss + q_norm.eps).sqrt();
                for d in 0..norm_dim.min(kl) {
                    q_out[offset + d] = head_slice[d] / rms * norm_w[d];
                }
            }
        }
        if !skip_kv && let Some(ref k_norm) = self.k_norm {
            let k_data = k_reshaped.as_f32()?.to_vec();
            let k_out = k_reshaped.as_f32_mut()?;
            let norm_w = k_norm.weight.as_f32()?;
            let norm_dim = norm_w.len();
            for h in 0..self.num_kv_heads {
                let offset = h * kl;
                let head_slice = &k_data[offset..offset + kl];
                let ss: f32 =
                    head_slice[..norm_dim].iter().map(|x| x * x).sum::<f32>() / norm_dim as f32;
                let rms = (ss + k_norm.eps).sqrt();
                for d in 0..norm_dim.min(kl) {
                    k_out[offset + d] = head_slice[d] / rms * norm_w[d];
                }
            }
        }
        Ok(())
    }

    /// Forward pass with TurboQuant-compressed KV cache.
    ///
    /// Same Q/K/V projection and RoPE as standard `forward`, but stores K/V
    /// in compressed form and computes attention via the TurboQuant engine.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_turboquant(
        &self,
        x: &Tensor,
        tq_cache: &mut super::kv_turboquant::TurboQuantKVCache,
        layer_idx: usize,
        pos: usize,
        freq_base: f32,
        freq_scale: f32,
        backend: &dyn Backend,
    ) -> ModelResult<Tensor> {
        if let Some(reason) = self.turboquant_unsupported(
            tq_cache.max_seq_len(),
            tq_cache.head_dim(),
            tq_cache.num_kv_heads(),
        ) {
            return Err(ModelError::ConfigError(format!(
                "layer {layer_idx}: TurboQuant KV does not support {reason}"
            )));
        }
        let hidden_size = x.shape().last().copied().unwrap_or(0);
        let seq_len = if x.ndim() == 1 { 1 } else { x.shape()[0] };
        let kl = self.key_length;
        let vl = self.value_length;

        let x_vec = if x.ndim() == 2 {
            let x_data = x.as_f32()?;
            let start = (seq_len - 1) * hidden_size;
            Tensor::from_f32(&x_data[start..start + hidden_size], vec![hidden_size])?
        } else {
            x.clone()
        };

        let q_out_size = self.wq.out_features;
        let mut q_raw = Tensor::zeros(vec![q_out_size], DType::F32);
        let mut k = Tensor::zeros(vec![self.num_kv_heads * kl], DType::F32);
        let mut v = Tensor::zeros(vec![self.num_kv_heads * vl], DType::F32);

        self.wq.forward(&x_vec, &mut q_raw, backend)?;
        self.wk.forward(&x_vec, &mut k, backend)?;
        self.wv.forward(&x_vec, &mut v, backend)?;

        let (q_proper_data, gate_data) = if self.has_attention_gate {
            let raw = q_raw.as_f32()?;
            let q_proper_len = self.num_heads * kl;
            let gate_len = self.num_heads * vl;
            if raw.len() >= q_proper_len + gate_len {
                let per_head_total = kl + vl;
                let mut q_buf = vec![0.0f32; q_proper_len];
                let mut g_buf = vec![0.0f32; gate_len];
                for h in 0..self.num_heads {
                    let src = h * per_head_total;
                    let q_dst = h * kl;
                    let g_dst = h * vl;
                    q_buf[q_dst..q_dst + kl].copy_from_slice(&raw[src..src + kl]);
                    g_buf[g_dst..g_dst + vl].copy_from_slice(&raw[src + kl..src + kl + vl]);
                }
                (q_buf, Some(g_buf))
            } else {
                (raw.to_vec(), None)
            }
        } else {
            (q_raw.as_f32()?.to_vec(), None)
        };

        let q_flat = Tensor::from_f32(&q_proper_data, vec![self.num_heads * kl])?;
        let mut q_reshaped = q_flat.reshape(vec![self.num_heads, 1, kl])?;
        let mut k_reshaped = k.reshape(vec![self.num_kv_heads, 1, kl])?;
        let v_reshaped = v.reshape(vec![self.num_kv_heads, 1, vl])?;

        // Per-head QK normalization — applied before RoPE (Qwen3) unless
        // qk_norm_after_rope is set (Hunyuan applies it after).
        if !self.qk_norm_after_rope {
            self.apply_qk_norm(&mut q_reshaped, &mut k_reshaped, false)?;
        }

        // RoPE
        if self.rope_dims > 0 && self.rope_dims < kl {
            let rope_offset = if self.rope_partial_at_end {
                kl - self.rope_dims
            } else {
                0
            };
            let q_data = q_reshaped.as_f32()?.to_vec();
            let k_data = k_reshaped.as_f32()?.to_vec();
            let mut q_rope = vec![0.0f32; self.num_heads * self.rope_dims];
            let mut k_rope = vec![0.0f32; self.num_kv_heads * self.rope_dims];
            for h in 0..self.num_heads {
                let src = h * kl + rope_offset;
                let dst = h * self.rope_dims;
                q_rope[dst..dst + self.rope_dims]
                    .copy_from_slice(&q_data[src..src + self.rope_dims]);
            }
            for h in 0..self.num_kv_heads {
                let src = h * kl + rope_offset;
                let dst = h * self.rope_dims;
                k_rope[dst..dst + self.rope_dims]
                    .copy_from_slice(&k_data[src..src + self.rope_dims]);
            }
            let mut q_rope_t = Tensor::from_f32(&q_rope, vec![self.num_heads, 1, self.rope_dims])?;
            let mut k_rope_t =
                Tensor::from_f32(&k_rope, vec![self.num_kv_heads, 1, self.rope_dims])?;
            backend.rope(
                &mut q_rope_t,
                &mut k_rope_t,
                pos,
                freq_base,
                freq_scale,
                self.use_neox_rope,
            )?;
            let q_rope_out = q_rope_t.as_f32()?;
            let k_rope_out = k_rope_t.as_f32()?;
            let q_out = q_reshaped.as_f32_mut()?;
            let k_out = k_reshaped.as_f32_mut()?;
            for h in 0..self.num_heads {
                let dst = h * kl + rope_offset;
                let src = h * self.rope_dims;
                q_out[dst..dst + self.rope_dims]
                    .copy_from_slice(&q_rope_out[src..src + self.rope_dims]);
            }
            for h in 0..self.num_kv_heads {
                let dst = h * kl + rope_offset;
                let src = h * self.rope_dims;
                k_out[dst..dst + self.rope_dims]
                    .copy_from_slice(&k_rope_out[src..src + self.rope_dims]);
            }
        } else {
            backend.rope(
                &mut q_reshaped,
                &mut k_reshaped,
                pos,
                freq_base,
                freq_scale,
                self.use_neox_rope,
            )?;
        }

        if self.qk_norm_after_rope {
            self.apply_qk_norm(&mut q_reshaped, &mut k_reshaped, false)?;
        }

        // Write K/V to TurboQuant cache (compressed)
        let k_data = k_reshaped.as_f32()?;
        let v_data = v_reshaped.as_f32()?;
        tq_cache.write_kv(layer_idx, k_data, v_data);

        // Compute attention via backend (allows GPU override)
        let q_data = q_reshaped.as_f32()?;
        let attn_flat = backend.attention_turboquant(
            q_data,
            tq_cache,
            layer_idx,
            self.num_heads,
            self.scale,
        )?;

        // Apply attention gate if present
        let attn_vec = if let Some(ref gate) = gate_data {
            let total = self.num_heads * vl;
            let mut gated = vec![0.0f32; total];
            for i in 0..total {
                let sigmoid_g = 1.0 / (1.0 + (-gate[i]).exp());
                gated[i] = sigmoid_g * attn_flat[i];
            }
            gated
        } else {
            attn_flat
        };

        let attn_tensor = Tensor::from_f32(&attn_vec, vec![self.num_heads * vl])?;
        let mut out = Tensor::zeros(vec![hidden_size], DType::F32);
        self.wo.forward(&attn_tensor, &mut out, backend)?;
        Ok(out)
    }
}

/// Feed-forward network (MLP) layer
#[derive(Debug)]
pub struct FeedForward {
    /// Gate projection [intermediate_size, hidden_size]
    pub w_gate: Linear,
    /// Up projection [intermediate_size, hidden_size]
    pub w_up: Linear,
    /// Down projection [hidden_size, intermediate_size]
    pub w_down: Linear,
    /// Hidden dimension
    pub hidden_size: usize,
    /// Intermediate dimension
    pub intermediate_size: usize,
    /// Use GELU-tanh activation instead of SiLU
    pub use_gelu: bool,
}

impl FeedForward {
    /// Create a new feed-forward layer
    pub fn new(w_gate: Linear, w_up: Linear, w_down: Linear) -> Self {
        let hidden_size = w_down.out_features;
        let intermediate_size = w_gate.out_features;

        Self {
            w_gate,
            w_up,
            w_down,
            hidden_size,
            intermediate_size,
            use_gelu: false,
        }
    }

    /// Forward pass: out = down(silu(gate(x)) * up(x))
    ///
    /// Uses fused silu*mul to eliminate two intermediate tensor allocations
    /// and reduce from 3 memory passes to 1 over the intermediate data.
    pub fn forward(
        &self,
        x: &Tensor,
        out: &mut Tensor,
        backend: &dyn Backend,
    ) -> BackendResult<()> {
        let mut gate = Tensor::zeros(vec![self.intermediate_size], DType::F32);
        let mut up = Tensor::zeros(vec![self.intermediate_size], DType::F32);

        self.w_gate.forward(x, &mut gate, backend)?;
        self.w_up.forward(x, &mut up, backend)?;

        {
            let gate_data = gate.as_f32_mut()?;
            let up_data = up.as_f32()?;
            if self.use_gelu {
                // GELU-tanh: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
                for (g, u) in gate_data.iter_mut().zip(up_data.iter()) {
                    let x = *g;
                    *g = 0.5 * x * (1.0 + (0.797_884_6 * (x + 0.044715 * x * x * x)).tanh()) * u;
                }
            } else {
                crate::backend::cpu::simd::silu_mul_inplace(gate_data, up_data);
            }
        }

        self.w_down.forward(&gate, out, backend)?;

        Ok(())
    }
}

impl FeedForward {
    /// [`Self::forward`] for several inputs, each output equal to what
    /// `forward` produces for that input. The three projections run batched
    /// (see [`Linear::forward_batch`]); the activation is the same per-token
    /// code as `forward`.
    pub fn forward_batch(
        &self,
        xs: &[&Tensor],
        backend: &dyn Backend,
    ) -> BackendResult<Vec<Tensor>> {
        let n = xs.len();
        let zeros = |len: usize| -> Vec<Tensor> {
            (0..n)
                .map(|_| Tensor::zeros(vec![len], DType::F32))
                .collect()
        };
        let mut gate = zeros(self.intermediate_size);
        let mut up = zeros(self.intermediate_size);
        self.w_gate.forward_batch(xs, &mut gate, backend)?;
        self.w_up.forward_batch(xs, &mut up, backend)?;

        for (g, u) in gate.iter_mut().zip(up.iter()) {
            let gate_data = g.as_f32_mut()?;
            let up_data = u.as_f32()?;
            if self.use_gelu {
                for (g, u) in gate_data.iter_mut().zip(up_data.iter()) {
                    let x = *g;
                    *g = 0.5 * x * (1.0 + (0.797_884_6 * (x + 0.044715 * x * x * x)).tanh()) * u;
                }
            } else {
                crate::backend::cpu::simd::silu_mul_inplace(gate_data, up_data);
            }
        }

        let gate_refs: Vec<&Tensor> = gate.iter().collect();
        let mut out = zeros(self.hidden_size);
        self.w_down.forward_batch(&gate_refs, &mut out, backend)?;
        Ok(out)
    }
}

/// Feed-forward network WITHOUT gate projection (GPT-2, BLOOM, GPT-NeoX, etc.)
/// FFN: out = down(act(up(x)))
#[derive(Debug)]
pub struct NoGateFeedForward {
    /// Up projection [intermediate_size, hidden_size]
    pub w_up: Linear,
    /// Down projection [hidden_size, intermediate_size]
    pub w_down: Linear,
    /// Hidden dimension
    pub hidden_size: usize,
    /// Intermediate dimension
    pub intermediate_size: usize,
    /// Use GELU activation instead of SiLU
    pub use_gelu: bool,
}

impl NoGateFeedForward {
    pub fn new(w_up: Linear, w_down: Linear, use_gelu: bool) -> Self {
        let hidden_size = w_down.out_features;
        let intermediate_size = w_up.out_features;
        Self {
            w_up,
            w_down,
            hidden_size,
            intermediate_size,
            use_gelu,
        }
    }

    pub fn forward(
        &self,
        x: &Tensor,
        out: &mut Tensor,
        backend: &dyn Backend,
    ) -> BackendResult<()> {
        let mut up = Tensor::zeros(vec![self.intermediate_size], DType::F32);
        self.w_up.forward(x, &mut up, backend)?;

        {
            let data = up.as_f32_mut()?;
            if self.use_gelu {
                for v in data.iter_mut() {
                    // GELU approximation: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
                    let x = *v;
                    *v = 0.5 * x * (1.0 + (0.797_884_6 * (x + 0.044715 * x * x * x)).tanh());
                }
            } else {
                // SiLU: x * sigmoid(x)
                for v in data.iter_mut() {
                    *v = *v / (1.0 + (-*v).exp());
                }
            }
        }

        self.w_down.forward(&up, out, backend)?;
        Ok(())
    }
}

/// FFN variant: either dense FFN, non-gated FFN, Mixture of Experts, or none (Mamba)
#[derive(Debug)]
#[allow(clippy::large_enum_variant)]
pub enum FfnLayer {
    /// Standard gated feed-forward network (LLaMA, Mistral, etc.)
    Dense(FeedForward),
    /// Non-gated feed-forward network (GPT-2, BLOOM, GPT-NeoX, etc.)
    NoGate(NoGateFeedForward),
    /// Mixture of Experts
    Moe(super::moe::MoeLayer),
    /// Mixture of Experts with DeepSeek-style gating (softmax/sigmoid
    /// scoring, optional expert-routing bias, routed_scaling_factor).
    /// Used by Hunyuan-v1-MoE and Hy3, not just DeepSeek.
    DeepSeekMoe(super::deepseek_moe::DeepSeekMoeLayer),
    /// No FFN (pure SSM layers like Mamba)
    Identity,
}

/// Attention variant: full softmax attention, delta-net, or Mamba SSM.
#[derive(Debug)]
#[allow(clippy::large_enum_variant)]
pub enum AttentionLayer {
    /// Standard multi-head softmax attention (with optional gating, partial RoPE)
    FullAttention(Attention),
    /// Gated DeltaNet linear attention (SSM/recurrent) for Qwen3Next
    DeltaNet(Box<super::deltanet::DeltaNetLayer>),
    /// Mamba v1 selective state space model
    Mamba(Box<super::mamba::MambaLayer>),
    /// Mamba2 state space duality (per-head scalar decay, grouped B/C)
    Mamba2(Box<super::mamba2::Mamba2Layer>),
}

/// Single transformer layer (decoder block)
#[derive(Debug)]
pub struct TransformerLayer {
    /// Attention normalization
    pub attn_norm: NormLayer,
    /// Attention: either full softmax or delta-net recurrent
    pub attn_layer: AttentionLayer,
    /// Optional post-attention normalization (Qwen3Next)
    pub post_attn_norm: Option<NormLayer>,
    /// FFN normalization
    pub ffn_norm: NormLayer,
    /// Feed-forward network (dense, non-gated, or MoE)
    pub ffn_layer: FfnLayer,
    /// Optional post-FFN normalization (Gemma2, Cohere2)
    pub post_ffn_norm: Option<NormLayer>,
    /// Layer index
    pub layer_idx: usize,
    /// Whether to use parallel residual (GPT-NeoX, GPT-J, StableLM):
    /// h = x + attn(norm(x)) + ffn(norm(x))
    pub use_parallel_residual: bool,
    /// Per-layer RoPE freq_base override (0.0 = use model-global config).
    pub rope_freq_base_override: f32,
    /// Per-layer input gate projection (Gemma 4 PLIE): hidden_size -> n_epl
    pub plie_inp_gate: Option<Linear>,
    /// Per-layer output projection (Gemma 4 PLIE): n_epl -> hidden_size
    pub plie_proj: Option<Linear>,
    /// Per-layer post-PLIE normalization (RMS norm over hidden_size)
    pub plie_post_norm: Option<RMSNorm>,
    /// Per-layer output scale (scalar, Gemma 4 PLIE)
    pub layer_output_scale: Option<f32>,
}

impl TransformerLayer {
    /// Get the full attention layer if this is not a delta-net or Mamba layer
    pub fn attention(&self) -> Option<&Attention> {
        match &self.attn_layer {
            AttentionLayer::FullAttention(attn) => Some(attn),
            AttentionLayer::DeltaNet(_) | AttentionLayer::Mamba(_) | AttentionLayer::Mamba2(_) => {
                None
            }
        }
    }

    /// Get the dense FFN layer if this is not an MoE or NoGate layer
    pub fn ffn(&self) -> Option<&FeedForward> {
        match &self.ffn_layer {
            FfnLayer::Dense(ffn) => Some(ffn),
            FfnLayer::NoGate(_)
            | FfnLayer::Moe(_)
            | FfnLayer::DeepSeekMoe(_)
            | FfnLayer::Identity => None,
        }
    }

    /// A short name for this layer's attention and FFN kinds.
    ///
    /// For diagnostics that must say WHICH layer type could not be handled.
    /// The distributed coordinator needs this: without it, sending an
    /// unsupported layer produces a "missing tensor: ffn_gate.weight" error
    /// from a shard on another machine, which describes the symptom and not
    /// the cause.
    pub fn kind_name(&self) -> (&'static str, &'static str) {
        let attn = match &self.attn_layer {
            AttentionLayer::FullAttention(_) => "full-attention",
            AttentionLayer::DeltaNet(_) => "deltanet",
            AttentionLayer::Mamba(_) => "mamba",
            AttentionLayer::Mamba2(_) => "mamba2",
        };
        let ffn = match &self.ffn_layer {
            FfnLayer::Dense(_) => "dense-ffn",
            FfnLayer::NoGate(_) => "nogate-ffn",
            FfnLayer::Moe(_) => "moe",
            FfnLayer::DeepSeekMoe(_) => "deepseek-moe",
            FfnLayer::Identity => "identity",
        };
        (attn, ffn)
    }

    /// Get the MoE layer if this is not a dense or NoGate FFN layer
    pub fn moe(&self) -> Option<&super::moe::MoeLayer> {
        match &self.ffn_layer {
            FfnLayer::Dense(_)
            | FfnLayer::NoGate(_)
            | FfnLayer::DeepSeekMoe(_)
            | FfnLayer::Identity => None,
            FfnLayer::Moe(moe) => Some(moe),
        }
    }

    /// Get the DeepSeek-style MoE layer (Hunyuan-MoE, Hy3) if this is not a
    /// dense, generic-MoE, or NoGate FFN layer
    pub fn deepseek_moe(&self) -> Option<&super::deepseek_moe::DeepSeekMoeLayer> {
        match &self.ffn_layer {
            FfnLayer::Dense(_) | FfnLayer::Moe(_) | FfnLayer::NoGate(_) | FfnLayer::Identity => {
                None
            }
            FfnLayer::DeepSeekMoe(moe) => Some(moe),
        }
    }

    /// Get the NoGate FFN layer if this is not a dense or MoE layer
    pub fn no_gate_ffn(&self) -> Option<&NoGateFeedForward> {
        match &self.ffn_layer {
            FfnLayer::Dense(_)
            | FfnLayer::Moe(_)
            | FfnLayer::DeepSeekMoe(_)
            | FfnLayer::Identity => None,
            FfnLayer::NoGate(ffn) => Some(ffn),
        }
    }

    /// Whether this is a recurrent (delta-net or Mamba) layer
    pub fn is_recurrent(&self) -> bool {
        matches!(
            &self.attn_layer,
            AttentionLayer::DeltaNet(_) | AttentionLayer::Mamba(_) | AttentionLayer::Mamba2(_)
        )
    }

    /// Forward pass with residual connections.
    /// `recurrent_state` is used only for DeltaNet layers.
    /// `per_layer_input` is the PLIE signal for this layer (Gemma 4 only).
    ///
    /// Uses in-place residual accumulation to avoid allocating separate
    /// tensors for `h` and the final output — saves 3 tensor allocations
    /// per layer per token.
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        x: &Tensor,
        k_cache: &mut Tensor,
        v_cache: &mut Tensor,
        pos: usize,
        freq_base: f32,
        freq_scale: f32,
        backend: &dyn Backend,
        recurrent_state: Option<&mut super::deltanet::RecurrentLayerState>,
        per_layer_input: Option<&[f32]>,
        skip_kv: bool,
    ) -> ModelResult<Tensor> {
        let hidden_size = x.shape().last().copied().unwrap_or(0);

        let freq_base = if self.rope_freq_base_override > 0.0 {
            self.rope_freq_base_override
        } else {
            freq_base
        };

        let mut norm_out = Tensor::zeros(x.shape().to_vec(), DType::F32);
        self.attn_norm.forward(x, &mut norm_out, backend)?;

        let attn_out = match &self.attn_layer {
            AttentionLayer::FullAttention(attn) => attn.forward(
                &norm_out, k_cache, v_cache, pos, freq_base, freq_scale, backend, skip_kv,
            )?,
            AttentionLayer::DeltaNet(dn) => {
                let state = recurrent_state.ok_or_else(|| {
                    ModelError::ConfigError("DeltaNet layer requires recurrent state".into())
                })?;
                match state {
                    super::deltanet::RecurrentLayerState::DeltaNet(ds) => {
                        dn.forward(&norm_out, ds, backend)?
                    }
                    _ => {
                        return Err(ModelError::ConfigError(
                            "Expected DeltaNet state for DeltaNet layer".into(),
                        ));
                    }
                }
            }
            AttentionLayer::Mamba(mb) => {
                let state = recurrent_state.ok_or_else(|| {
                    ModelError::ConfigError("Mamba layer requires recurrent state".into())
                })?;
                match state {
                    super::deltanet::RecurrentLayerState::Mamba(ms) => {
                        mb.forward(&norm_out, ms, backend)?
                    }
                    _ => {
                        return Err(ModelError::ConfigError(
                            "Expected Mamba state for Mamba layer".into(),
                        ));
                    }
                }
            }
            AttentionLayer::Mamba2(mb) => {
                let state = recurrent_state.ok_or_else(|| {
                    ModelError::ConfigError("Mamba2 layer requires recurrent state".into())
                })?;
                match state {
                    super::deltanet::RecurrentLayerState::Mamba2(ms) => {
                        mb.forward(&norm_out, ms, backend)?
                    }
                    _ => {
                        return Err(ModelError::ConfigError(
                            "Expected Mamba2 state for Mamba2 layer".into(),
                        ));
                    }
                }
            }
        };

        let x_data = x.as_f32()?;
        let x_start = if x.ndim() == 2 {
            (x.shape()[0] - 1) * hidden_size
        } else {
            0
        };

        if matches!(self.ffn_layer, FfnLayer::Identity) {
            // Pure SSM (Mamba): output = x + ssm(norm(x)), no FFN
            let mut out = attn_out;
            {
                let out_data = out.as_f32_mut()?;
                let x_slice = &x_data[x_start..x_start + hidden_size];
                for (o, &xv) in out_data.iter_mut().zip(x_slice.iter()) {
                    *o += xv;
                }
            }
            return Ok(out);
        }

        if self.use_parallel_residual {
            // Parallel residual (GPT-NeoX, GPT-J, Phi-2, StableLM):
            // output = x + attn(norm(x)) + ffn(norm(x))
            // Both branches use the SAME norm_out (attn_norm applied to x).
            let mut ffn_out = match &self.ffn_layer {
                FfnLayer::Dense(ffn) => {
                    let mut out = Tensor::zeros(vec![hidden_size], DType::F32);
                    ffn.forward(&norm_out, &mut out, backend)?;
                    out
                }
                FfnLayer::NoGate(ffn) => {
                    let mut out = Tensor::zeros(vec![hidden_size], DType::F32);
                    ffn.forward(&norm_out, &mut out, backend)?;
                    out
                }
                FfnLayer::Moe(moe) => moe.forward(&norm_out, backend)?,
                FfnLayer::DeepSeekMoe(moe) => moe.forward(&norm_out, backend)?,
                FfnLayer::Identity => unreachable!(),
            };

            // output = x + attn_out + ffn_out
            {
                let out_data = ffn_out.as_f32_mut()?;
                let attn_data = attn_out.as_f32()?;
                let x_slice = &x_data[x_start..x_start + hidden_size];
                for i in 0..hidden_size {
                    out_data[i] += attn_data[i] + x_slice[i];
                }
            }
            Ok(ffn_out)
        } else {
            // Serial residual (LLaMA, Mistral, Qwen, Gemma, etc.):
            // h = x + post_attn_norm?(attn(norm(x)))
            // output = h + post_ffn_norm?(ffn(ffn_norm(h)))
            let mut h = attn_out;

            // Post-attention normalization (Gemma2, Cohere2): normalize
            // attention output BEFORE adding residual
            if let Some(ref pan) = self.post_attn_norm {
                let mut normed = Tensor::zeros(vec![hidden_size], DType::F32);
                pan.forward(&h, &mut normed, backend)?;
                h = normed;
            }

            // Residual: h = x + (post_attn_normed) attn_out
            {
                let h_data = h.as_f32_mut()?;
                let x_slice = &x_data[x_start..x_start + hidden_size];
                for (a, &xv) in h_data.iter_mut().zip(x_slice.iter()) {
                    *a += xv;
                }
            }

            let mut ffn_norm_out = Tensor::zeros(vec![hidden_size], DType::F32);
            self.ffn_norm.forward(&h, &mut ffn_norm_out, backend)?;

            let mut ffn_out = match &self.ffn_layer {
                FfnLayer::Dense(ffn) => {
                    let mut out = Tensor::zeros(vec![hidden_size], DType::F32);
                    ffn.forward(&ffn_norm_out, &mut out, backend)?;
                    out
                }
                FfnLayer::NoGate(ffn) => {
                    let mut out = Tensor::zeros(vec![hidden_size], DType::F32);
                    ffn.forward(&ffn_norm_out, &mut out, backend)?;
                    out
                }
                FfnLayer::Moe(moe) => moe.forward(&ffn_norm_out, backend)?,
                FfnLayer::DeepSeekMoe(moe) => moe.forward(&ffn_norm_out, backend)?,
                FfnLayer::Identity => unreachable!(),
            };

            if let Some(ref norm) = self.post_ffn_norm {
                let mut normed = Tensor::zeros(vec![hidden_size], DType::F32);
                norm.forward(&ffn_out, &mut normed, backend)?;
                ffn_out = normed;
            }

            // In-place residual: ffn_out += h
            {
                let ffn_data = ffn_out.as_f32_mut()?;
                let h_data = h.as_f32()?;
                for (f, &hv) in ffn_data.iter_mut().zip(h_data.iter()) {
                    *f += hv;
                }
            }

            // Gemma 4 PLIE: gated per-layer input embedding applied after FFN residual
            if let (Some(inp_gate), Some(proj), Some(post_norm), Some(pl_input)) = (
                &self.plie_inp_gate,
                &self.plie_proj,
                &self.plie_post_norm,
                per_layer_input,
            ) {
                Self::apply_plie(
                    &mut ffn_out,
                    inp_gate,
                    proj,
                    post_norm,
                    pl_input,
                    hidden_size,
                    backend,
                )?;
            }

            // Gemma 4: per-layer output scaling (applied independently of PLIE)
            if let Some(scale) = self.layer_output_scale {
                let data = ffn_out.as_f32_mut()?;
                for v in data.iter_mut() {
                    *v *= scale;
                }
            }

            Ok(ffn_out)
        }
    }

    /// Attention half of the serial-residual `forward`, for the batched
    /// streaming-MoE prefill path.
    ///
    /// Runs the `freq_base` override, `attn_norm`, the attention match (all
    /// four variants), the optional `post_attn_norm`, and the attention
    /// residual, returning the post-attention residual state `h` (i.e.
    /// everything `forward` does UP TO `ffn_norm`).
    ///
    /// # Duplication note
    /// This DUPLICATES `forward`'s steps 1-3 verbatim rather than refactoring
    /// `forward` to call it. `forward` stays byte-for-byte unchanged so every
    /// existing resident/decode caller is unaffected; the byte-identity test
    /// (`forward_attention_then_ffn_batch_equals_forward_single_token`)
    /// guarantees this half matches. Intentional — correctness over DRY.
    ///
    /// Prefill now uses [`Self::forward_attention_batch`]; this per-token
    /// half stays as the reference the identity tests compare it against.
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_attention(
        &self,
        x: &Tensor,
        k_cache: &mut Tensor,
        v_cache: &mut Tensor,
        pos: usize,
        freq_base: f32,
        freq_scale: f32,
        backend: &dyn Backend,
        recurrent_state: Option<&mut super::deltanet::RecurrentLayerState>,
        skip_kv: bool,
    ) -> ModelResult<Tensor> {
        let hidden_size = x.shape().last().copied().unwrap_or(0);

        let freq_base = if self.rope_freq_base_override > 0.0 {
            self.rope_freq_base_override
        } else {
            freq_base
        };

        let mut norm_out = Tensor::zeros(x.shape().to_vec(), DType::F32);
        self.attn_norm.forward(x, &mut norm_out, backend)?;

        let attn_out = match &self.attn_layer {
            AttentionLayer::FullAttention(attn) => attn.forward(
                &norm_out, k_cache, v_cache, pos, freq_base, freq_scale, backend, skip_kv,
            )?,
            AttentionLayer::DeltaNet(dn) => {
                let state = recurrent_state.ok_or_else(|| {
                    ModelError::ConfigError("DeltaNet layer requires recurrent state".into())
                })?;
                match state {
                    super::deltanet::RecurrentLayerState::DeltaNet(ds) => {
                        dn.forward(&norm_out, ds, backend)?
                    }
                    _ => {
                        return Err(ModelError::ConfigError(
                            "Expected DeltaNet state for DeltaNet layer".into(),
                        ));
                    }
                }
            }
            AttentionLayer::Mamba(mb) => {
                let state = recurrent_state.ok_or_else(|| {
                    ModelError::ConfigError("Mamba layer requires recurrent state".into())
                })?;
                match state {
                    super::deltanet::RecurrentLayerState::Mamba(ms) => {
                        mb.forward(&norm_out, ms, backend)?
                    }
                    _ => {
                        return Err(ModelError::ConfigError(
                            "Expected Mamba state for Mamba layer".into(),
                        ));
                    }
                }
            }
            AttentionLayer::Mamba2(mb) => {
                let state = recurrent_state.ok_or_else(|| {
                    ModelError::ConfigError("Mamba2 layer requires recurrent state".into())
                })?;
                match state {
                    super::deltanet::RecurrentLayerState::Mamba2(ms) => {
                        mb.forward(&norm_out, ms, backend)?
                    }
                    _ => {
                        return Err(ModelError::ConfigError(
                            "Expected Mamba2 state for Mamba2 layer".into(),
                        ));
                    }
                }
            }
        };

        let x_data = x.as_f32()?;
        let x_start = if x.ndim() == 2 {
            (x.shape()[0] - 1) * hidden_size
        } else {
            0
        };

        // h = x + (post_attn_normed) attn_out (serial-residual path). The
        // Identity/parallel-residual branches of `forward` are not part of the
        // batched streamed-MoE path, so this half only reproduces the serial
        // residual (the same one streamed MoE uses).
        let mut h = attn_out;

        if let Some(ref pan) = self.post_attn_norm {
            let mut normed = Tensor::zeros(vec![hidden_size], DType::F32);
            pan.forward(&h, &mut normed, backend)?;
            h = normed;
        }

        {
            let h_data = h.as_f32_mut()?;
            let x_slice = &x_data[x_start..x_start + hidden_size];
            for (a, &xv) in h_data.iter_mut().zip(x_slice.iter()) {
                *a += xv;
            }
        }

        Ok(h)
    }

    /// [`Self::forward_attention`] for consecutive tokens at positions
    /// `start_pos..`, with the attention projections batched across tokens
    /// ([`Attention::forward_batch`]). Only `FullAttention` layers reach it
    /// (`qualifies_for_batched_prefill`); each output equals
    /// `forward_attention` for that token
    /// (`forward_attention_batch_equals_per_token` pins it).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_attention_batch(
        &self,
        xs: &[&Tensor],
        k_cache: &mut Tensor,
        v_cache: &mut Tensor,
        start_pos: usize,
        freq_base: f32,
        freq_scale: f32,
        backend: &dyn Backend,
        skip_kv: bool,
    ) -> ModelResult<Vec<Tensor>> {
        let AttentionLayer::FullAttention(attn) = &self.attn_layer else {
            return Err(ModelError::ConfigError(
                "forward_attention_batch requires FullAttention; gated by \
                 qualifies_for_batched_prefill"
                    .into(),
            ));
        };
        let freq_base = if self.rope_freq_base_override > 0.0 {
            self.rope_freq_base_override
        } else {
            freq_base
        };

        let mut norm_outs = Vec::with_capacity(xs.len());
        for x in xs {
            let mut norm_out = Tensor::zeros(x.shape().to_vec(), DType::F32);
            self.attn_norm.forward(x, &mut norm_out, backend)?;
            norm_outs.push(norm_out);
        }
        let refs: Vec<&Tensor> = norm_outs.iter().collect();
        let attn_outs = attn.forward_batch(
            &refs, k_cache, v_cache, start_pos, freq_base, freq_scale, backend, skip_kv,
        )?;

        let mut results = Vec::with_capacity(xs.len());
        for (x, attn_out) in xs.iter().zip(attn_outs) {
            let hidden_size = x.shape().last().copied().unwrap_or(0);
            let mut h = attn_out;
            if let Some(ref pan) = self.post_attn_norm {
                let mut normed = Tensor::zeros(vec![hidden_size], DType::F32);
                pan.forward(&h, &mut normed, backend)?;
                h = normed;
            }
            let x_data = x.as_f32()?;
            let x_start = if x.ndim() == 2 {
                (x.shape()[0] - 1) * hidden_size
            } else {
                0
            };
            let h_data = h.as_f32_mut()?;
            let x_slice = &x_data[x_start..x_start + hidden_size];
            for (a, &xv) in h_data.iter_mut().zip(x_slice.iter()) {
                *a += xv;
            }
            results.push(h);
        }
        Ok(results)
    }

    /// FFN half of the serial-residual `forward`, batched across N tokens'
    /// post-attention residual states.
    ///
    /// For each token: `ffn_norm`, the FFN, optional `post_ffn_norm`, the FFN
    /// residual, PLIE (Gemma 4), and `layer_output_scale`. For a MoE FFN this
    /// runs ONE `forward_batch` across all N tokens (union-fetch / chunked for
    /// the streamed bank) instead of N per-token `forward` calls; the batched
    /// path is proven byte-identical to per-token `forward`, so each output
    /// matches `forward`'s FFN half exactly.
    ///
    /// `per_layer_inputs[i]` is the PLIE signal for token `i` (may be `None`).
    ///
    /// # Duplication note
    /// Steps 4-8 of `forward` are DUPLICATED here (per token) rather than
    /// refactoring `forward`. `forward` stays byte-for-byte unchanged; the
    /// byte-identity test guarantees the FFN half matches. Intentional.
    ///
    /// # FFN-variant handling
    /// - `Moe` / `DeepSeekMoe`: single batched `forward_batch`.
    /// - `Dense` / `NoGate`: per-token loop replicating `forward`'s step-5
    ///   dense path (no batched kernel exists; correctness preserved).
    /// - `Identity`: unreachable via the batched caller (Identity is a distinct
    ///   early-return branch in `forward` with no `ffn_norm`/FFN); returns a
    ///   `ConfigError` rather than silently producing a wrong result.
    pub(crate) fn forward_ffn_batch(
        &self,
        post_attn: &[&Tensor],
        per_layer_inputs: &[Option<&[f32]>],
        backend: &dyn Backend,
    ) -> ModelResult<Vec<Tensor>> {
        let n = post_attn.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        if per_layer_inputs.len() != n {
            return Err(ModelError::ConfigError(format!(
                "forward_ffn_batch: per_layer_inputs len {} != post_attn len {n}",
                per_layer_inputs.len()
            )));
        }

        // Step 4 (per token): ffn_norm_out_i = ffn_norm(post_attn[i]).
        let mut ffn_norm_outs: Vec<Tensor> = Vec::with_capacity(n);
        for &h in post_attn {
            let hidden_size = h.shape().last().copied().unwrap_or(0);
            let mut ffn_norm_out = Tensor::zeros(vec![hidden_size], DType::F32);
            self.ffn_norm.forward(h, &mut ffn_norm_out, backend)?;
            ffn_norm_outs.push(ffn_norm_out);
        }

        // Step 5: the FFN. For MoE, ONE batched forward across all tokens.
        let mut ffn_outs: Vec<Tensor> = match &self.ffn_layer {
            FfnLayer::Moe(moe) => {
                let refs: Vec<&Tensor> = ffn_norm_outs.iter().collect();
                moe.forward_batch(&refs, backend)
                    .map_err(ModelError::Backend)?
            }
            FfnLayer::DeepSeekMoe(moe) => {
                let refs: Vec<&Tensor> = ffn_norm_outs.iter().collect();
                moe.forward_batch(&refs, backend)?
            }
            // Dense: the three projections batched across tokens; each
            // output equals `FeedForward::forward` for that token (the
            // `dense_ffn_batch_equals_per_token_forward` test pins it).
            FfnLayer::Dense(ffn) => {
                let refs: Vec<&Tensor> = ffn_norm_outs.iter().collect();
                ffn.forward_batch(&refs, backend)
                    .map_err(ModelError::Backend)?
            }
            // NoGate/Identity are unreachable here: the batched caller gates
            // entry on `qualifies_for_batched_prefill`, which admits only
            // streamed MoE and dense FFN layers. Surface either as a clear
            // invariant violation rather than computing a result down a path
            // with no identity test.
            FfnLayer::NoGate(_) | FfnLayer::Identity => {
                return Err(ModelError::ConfigError(
                    "NoGate/Identity FFN should not reach forward_ffn_batch; \
                     gated to Moe/DeepSeekMoe/Dense via qualifies_for_batched_prefill"
                        .into(),
                ));
            }
        };

        // Steps 6-8 (per token): post_ffn_norm, ffn residual, PLIE, scale.
        let mut results: Vec<Tensor> = Vec::with_capacity(n);
        for i in 0..n {
            let h = post_attn[i];
            let hidden_size = h.shape().last().copied().unwrap_or(0);
            let mut ffn_out =
                std::mem::replace(&mut ffn_outs[i], Tensor::zeros(vec![0], DType::F32));

            if let Some(ref norm) = self.post_ffn_norm {
                let mut normed = Tensor::zeros(vec![hidden_size], DType::F32);
                norm.forward(&ffn_out, &mut normed, backend)?;
                ffn_out = normed;
            }

            // In-place residual: ffn_out += h (same iteration order as forward).
            {
                let ffn_data = ffn_out.as_f32_mut()?;
                let h_data = h.as_f32()?;
                for (f, &hv) in ffn_data.iter_mut().zip(h_data.iter()) {
                    *f += hv;
                }
            }

            // Gemma 4 PLIE.
            if let (Some(inp_gate), Some(proj), Some(post_norm), Some(pl_input)) = (
                &self.plie_inp_gate,
                &self.plie_proj,
                &self.plie_post_norm,
                per_layer_inputs[i],
            ) {
                Self::apply_plie(
                    &mut ffn_out,
                    inp_gate,
                    proj,
                    post_norm,
                    pl_input,
                    hidden_size,
                    backend,
                )?;
            }

            // Gemma 4: per-layer output scaling.
            if let Some(scale) = self.layer_output_scale {
                let data = ffn_out.as_f32_mut()?;
                for v in data.iter_mut() {
                    *v *= scale;
                }
            }

            results.push(ffn_out);
        }

        Ok(results)
    }

    /// Whether this layer may take the batched-prefill path: a streamed-MoE
    /// or dense gated FFN with plain `FullAttention`, serial residual. Returns `false` for
    /// genuinely-streamed-MoE layers that are parallel-residual or recurrent —
    /// which is why the name is not a plain "is streamed MoE?" predicate.
    ///
    /// The batched path (`forward_attention` + `forward_ffn_batch`) implements
    /// ONLY the serial-residual composition of `forward`; it does not reproduce
    /// the parallel-residual branch, so parallel-residual layers stay on the
    /// per-token path.
    ///
    /// It also requires `FullAttention` and deliberately EXCLUDES recurrent /
    /// hybrid attention (DeltaNet, Mamba, Mamba2). Qwen3-Next, for instance, is
    /// a supported arch that pairs DeltaNet attention with a streamed MoE FFN;
    /// but the batched-prefill branch in `Model::forward` carries
    /// `recurrent_state.is_none()` as an invariant (it feeds the split path a
    /// single shared KV batch, not per-token recurrent state). Letting a
    /// recurrent layer take the batched path would trip that `debug_assert`
    /// and, worse, has NO bit-identity oracle covering the hybrid
    /// recurrent+MoE composition. We therefore keep such layers on the
    /// per-token path for now — a conservative capability choice, recorded here
    /// so it is revisited (not silently dropped) once a hybrid bit-identity
    /// oracle exists.
    pub(crate) fn qualifies_for_batched_prefill(&self) -> bool {
        if self.use_parallel_residual {
            return false;
        }
        if !matches!(self.attn_layer, AttentionLayer::FullAttention(_)) {
            return false;
        }
        match &self.ffn_layer {
            FfnLayer::Moe(m) => m.experts.is_streamed(),
            FfnLayer::DeepSeekMoe(m) => m.routed_experts.is_streamed(),
            // Dense FFNs batch their projections across tokens
            // (`FeedForward::forward_batch`), so prefill reads each weight
            // once per token tile instead of once per token.
            FfnLayer::Dense(_) => true,
            FfnLayer::NoGate(_) | FfnLayer::Identity => false,
        }
    }

    /// If this layer's FFN is a streamed MoE, hand back a clone of the backing
    /// `ExpertStore` and the layer index it registered under. `None` for any
    /// resident/dense/non-MoE FFN. The forward loop uses this to reach the
    /// store for its best-effort prefetch hooks (mode gate + submissions) and
    /// for the per-forward generation-epoch bump.
    pub(crate) fn streamed_store(
        &self,
    ) -> Option<(std::sync::Arc<super::streaming::ExpertStore>, usize)> {
        match &self.ffn_layer {
            FfnLayer::Moe(m) => m.experts.streamed_store(),
            FfnLayer::DeepSeekMoe(m) => m.routed_experts.streamed_store(),
            FfnLayer::Dense(_) | FfnLayer::NoGate(_) | FfnLayer::Identity => None,
        }
    }

    /// Peek-route `hiddens` through THIS layer's MoE router and return the
    /// order-preserving deduped union of routed expert ids across all of them.
    /// Empty for a non-MoE FFN.
    ///
    /// `hiddens` are POST-ATTENTION residual states — the same tensor space
    /// `forward_ffn_batch` takes. The MoE router does NOT see those raw states:
    /// `forward_ffn_batch` first computes `ffn_norm(h)` (its Step 4) and routes
    /// THAT. So this peek mirrors Step 4 exactly — allocate an `[hidden_size]`
    /// F32 output, run `self.ffn_norm.forward`, and route the normalized
    /// tensor. Skipping the norm would only coincide with the FFN's routing
    /// when the norm gain is uniform (a positive rescale preserves top-k
    /// ranking); with the learned per-channel gains every real model carries,
    /// `W·x` and `W·(g ⊙ x)/rms` are different linear functionals and the
    /// peeked top-k genuinely diverges — mispredicted ids would then be
    /// submitted at `Demand` (epoch-immune, queue-jumping) and evict entries
    /// the FFN actually needs.
    ///
    /// Reused for both prefetch hooks: the deferred seam peeks THIS layer's
    /// post-attention states (exact ids the FFN is about to demand-fetch), and
    /// the lookahead hook peeks layer L+1's router (through L+1's OWN
    /// `ffn_norm`) on layer L's outputs — still an approximation of L+1's
    /// post-attention input, but at least evaluated in the space L+1's router
    /// actually works in. The routing is a tiny matmul; the redundant re-route
    /// inside `forward_batch` is acceptable (see the design resolution in the
    /// Task 8 report). This performs NO fetch and mutates nothing.
    pub(crate) fn peek_routed_union(
        &self,
        hiddens: &[&Tensor],
        backend: &dyn Backend,
    ) -> ModelResult<Vec<usize>> {
        // Non-MoE FFNs have no router to peek — skip the norm work entirely.
        match &self.ffn_layer {
            FfnLayer::Moe(_) | FfnLayer::DeepSeekMoe(_) => {}
            FfnLayer::Dense(_) | FfnLayer::NoGate(_) | FfnLayer::Identity => {
                return Ok(Vec::new());
            }
        }

        let mut seen = std::collections::HashSet::new();
        let mut union: Vec<usize> = Vec::new();
        for &h in hiddens {
            // Mirror `forward_ffn_batch` Step 4 exactly.
            let hidden_size = h.shape().last().copied().unwrap_or(0);
            let mut normed = Tensor::zeros(vec![hidden_size], DType::F32);
            self.ffn_norm.forward(h, &mut normed, backend)?;

            match &self.ffn_layer {
                FfnLayer::Moe(m) => {
                    let sel = m.router.route(&normed).map_err(ModelError::Backend)?;
                    for idx in &sel.indices {
                        for &id in idx {
                            if seen.insert(id) {
                                union.push(id);
                            }
                        }
                    }
                }
                FfnLayer::DeepSeekMoe(m) => {
                    let (idx, _weights) = m.select_experts(normed.as_f32()?)?;
                    for id in idx {
                        if seen.insert(id) {
                            union.push(id);
                        }
                    }
                }
                FfnLayer::Dense(_) | FfnLayer::NoGate(_) | FfnLayer::Identity => unreachable!(),
            }
        }
        Ok(union)
    }

    /// Apply the PLIE (Per-Layer Input Embedding) block.
    ///
    /// This is the Gemma 4 per-layer gating mechanism:
    ///   1. Gate: project hidden down to n_epl dims + GELU activation
    ///   2. Element-wise multiply with per-layer embedding signal
    ///   3. Project back up to hidden_size
    ///   4. RMS normalize the projection
    ///   5. Residual add (cur += normed)
    ///
    /// The per-layer output scaling is applied separately by the caller.
    #[allow(clippy::too_many_arguments)]
    fn apply_plie(
        cur: &mut Tensor,
        inp_gate: &Linear,
        proj: &Linear,
        post_norm: &RMSNorm,
        pl_input: &[f32],
        hidden_size: usize,
        backend: &dyn Backend,
    ) -> ModelResult<()> {
        let n_epl = inp_gate.out_features;

        // 1. Gate: project down + GELU-tanh activation
        let mut gated = Tensor::zeros(vec![n_epl], DType::F32);
        inp_gate.forward(cur, &mut gated, backend)?;
        {
            let gated_data = gated.as_f32_mut()?;
            for v in gated_data.iter_mut() {
                let x = *v;
                *v = 0.5 * x * (1.0 + (0.797_884_6 * (x + 0.044715 * x * x * x)).tanh());
            }

            // 2. Element-wise multiply with per-layer embedding
            for (g, &p) in gated_data.iter_mut().zip(pl_input.iter()) {
                *g *= p;
            }
        }

        // 3. Project back up to hidden_size
        let mut plie_out = Tensor::zeros(vec![hidden_size], DType::F32);
        proj.forward(&gated, &mut plie_out, backend)?;

        // 4. RMS normalize
        let mut normed = Tensor::zeros(vec![hidden_size], DType::F32);
        post_norm.forward(&plie_out, &mut normed, backend)?;

        // 5. Residual: cur += normed
        {
            let cur_data = cur.as_f32_mut()?;
            let normed_data = normed.as_f32()?;
            for (c, &n) in cur_data.iter_mut().zip(normed_data.iter()) {
                *c += n;
            }
        }

        Ok(())
    }

    /// Forward pass with TurboQuant KV cache instead of f32 tensors.
    ///
    /// Only applies to FullAttention layers; DeltaNet/Mamba layers don't
    /// use KV caches and fall back to their normal path.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_tq(
        &self,
        x: &Tensor,
        tq_cache: &mut super::kv_turboquant::TurboQuantKVCache,
        cache_layer_idx: usize,
        _k_cache: &mut Tensor,
        _v_cache: &mut Tensor,
        pos: usize,
        freq_base: f32,
        freq_scale: f32,
        backend: &dyn Backend,
        recurrent_state: Option<&mut super::deltanet::RecurrentLayerState>,
        per_layer_input: Option<&[f32]>,
    ) -> ModelResult<Tensor> {
        let hidden_size = x.shape().last().copied().unwrap_or(0);

        let mut norm_out = Tensor::zeros(x.shape().to_vec(), DType::F32);
        self.attn_norm.forward(x, &mut norm_out, backend)?;

        let attn_out = match &self.attn_layer {
            // `cache_layer_idx` is the index into `tq_cache`, which is NOT the
            // model-absolute `self.layer_idx` when the cache holds only a
            // contiguous SUBRANGE of layers (a distributed shard sizes its
            // cache to its own range and indexes it locally). The caller owns
            // that mapping; a single-node run passes `self.layer_idx`.
            AttentionLayer::FullAttention(attn) => attn.forward_turboquant(
                &norm_out,
                tq_cache,
                cache_layer_idx,
                pos,
                // Per-layer RoPE base, as `forward_attention` applies it.
                if self.rope_freq_base_override > 0.0 {
                    self.rope_freq_base_override
                } else {
                    freq_base
                },
                freq_scale,
                backend,
            )?,
            AttentionLayer::DeltaNet(dn) => {
                let state = recurrent_state.ok_or_else(|| {
                    ModelError::ConfigError("DeltaNet layer requires recurrent state".into())
                })?;
                match state {
                    super::deltanet::RecurrentLayerState::DeltaNet(ds) => {
                        dn.forward(&norm_out, ds, backend)?
                    }
                    _ => {
                        return Err(ModelError::ConfigError(
                            "Expected DeltaNet state for DeltaNet layer".into(),
                        ));
                    }
                }
            }
            AttentionLayer::Mamba(mb) => {
                let state = recurrent_state.ok_or_else(|| {
                    ModelError::ConfigError("Mamba layer requires recurrent state".into())
                })?;
                match state {
                    super::deltanet::RecurrentLayerState::Mamba(ms) => {
                        mb.forward(&norm_out, ms, backend)?
                    }
                    _ => {
                        return Err(ModelError::ConfigError(
                            "Expected Mamba state for Mamba layer".into(),
                        ));
                    }
                }
            }
            AttentionLayer::Mamba2(mb) => {
                let state = recurrent_state.ok_or_else(|| {
                    ModelError::ConfigError("Mamba2 layer requires recurrent state".into())
                })?;
                match state {
                    super::deltanet::RecurrentLayerState::Mamba2(ms) => {
                        mb.forward(&norm_out, ms, backend)?
                    }
                    _ => {
                        return Err(ModelError::ConfigError(
                            "Expected Mamba2 state for Mamba2 layer".into(),
                        ));
                    }
                }
            }
        };

        let x_data = x.as_f32()?;
        let x_start = if x.ndim() == 2 {
            (x.shape()[0] - 1) * hidden_size
        } else {
            0
        };

        if matches!(self.ffn_layer, FfnLayer::Identity) {
            let mut out = attn_out;
            {
                let out_data = out.as_f32_mut()?;
                let x_slice = &x_data[x_start..x_start + hidden_size];
                for (o, &xv) in out_data.iter_mut().zip(x_slice.iter()) {
                    *o += xv;
                }
            }
            return Ok(out);
        }

        if self.use_parallel_residual {
            let mut ffn_out = match &self.ffn_layer {
                FfnLayer::Dense(ffn) => {
                    let mut out = Tensor::zeros(vec![hidden_size], DType::F32);
                    ffn.forward(&norm_out, &mut out, backend)?;
                    out
                }
                FfnLayer::NoGate(ffn) => {
                    let mut out = Tensor::zeros(vec![hidden_size], DType::F32);
                    ffn.forward(&norm_out, &mut out, backend)?;
                    out
                }
                FfnLayer::Moe(moe) => moe.forward(&norm_out, backend)?,
                FfnLayer::DeepSeekMoe(moe) => moe.forward(&norm_out, backend)?,
                FfnLayer::Identity => unreachable!(),
            };
            {
                let out_data = ffn_out.as_f32_mut()?;
                let attn_data = attn_out.as_f32()?;
                let x_slice = &x_data[x_start..x_start + hidden_size];
                for i in 0..hidden_size {
                    out_data[i] += attn_data[i] + x_slice[i];
                }
            }
            Ok(ffn_out)
        } else {
            let mut h = attn_out;
            if let Some(ref pan) = self.post_attn_norm {
                let mut normed = Tensor::zeros(vec![hidden_size], DType::F32);
                pan.forward(&h, &mut normed, backend)?;
                h = normed;
            }
            {
                let h_data = h.as_f32_mut()?;
                let x_slice = &x_data[x_start..x_start + hidden_size];
                for (a, &xv) in h_data.iter_mut().zip(x_slice.iter()) {
                    *a += xv;
                }
            }
            let mut ffn_norm_out = Tensor::zeros(vec![hidden_size], DType::F32);
            self.ffn_norm.forward(&h, &mut ffn_norm_out, backend)?;
            let mut ffn_out = match &self.ffn_layer {
                FfnLayer::Dense(ffn) => {
                    let mut out = Tensor::zeros(vec![hidden_size], DType::F32);
                    ffn.forward(&ffn_norm_out, &mut out, backend)?;
                    out
                }
                FfnLayer::NoGate(ffn) => {
                    let mut out = Tensor::zeros(vec![hidden_size], DType::F32);
                    ffn.forward(&ffn_norm_out, &mut out, backend)?;
                    out
                }
                FfnLayer::Moe(moe) => moe.forward(&ffn_norm_out, backend)?,
                FfnLayer::DeepSeekMoe(moe) => moe.forward(&ffn_norm_out, backend)?,
                FfnLayer::Identity => unreachable!(),
            };
            if let Some(ref norm) = self.post_ffn_norm {
                let mut normed = Tensor::zeros(vec![hidden_size], DType::F32);
                norm.forward(&ffn_out, &mut normed, backend)?;
                ffn_out = normed;
            }
            {
                let ffn_data = ffn_out.as_f32_mut()?;
                let h_data = h.as_f32()?;
                for (f, &hv) in ffn_data.iter_mut().zip(h_data.iter()) {
                    *f += hv;
                }
            }

            // Gemma 4 PLIE: gated per-layer input embedding applied after FFN residual
            if let (Some(inp_gate), Some(proj), Some(post_norm), Some(pl_input)) = (
                &self.plie_inp_gate,
                &self.plie_proj,
                &self.plie_post_norm,
                per_layer_input,
            ) {
                Self::apply_plie(
                    &mut ffn_out,
                    inp_gate,
                    proj,
                    post_norm,
                    pl_input,
                    hidden_size,
                    backend,
                )?;
            }

            // Gemma 4: per-layer output scaling (applied independently of PLIE)
            if let Some(scale) = self.layer_output_scale {
                let data = ffn_out.as_f32_mut()?;
                for v in data.iter_mut() {
                    *v *= scale;
                }
            }

            Ok(ffn_out)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qk_norm_after_rope_differs_from_before_rope_with_nonuniform_weight() {
        // head_dim=4 so RoPE has 2 rotation pairs. Non-uniform norm weight
        // ([2.0, 1.0, 2.0, 1.0]) makes pre- vs post-RoPE norm application
        // produce different results: RoPE mixes pairs (0,2) and (1,3) BEFORE
        // the per-channel weight would be applied in the post-rope case, but
        // the weight is applied to already-rotated components either way — the
        // difference shows up because rotate_half pairs (i, i+d/2), and the
        // weight is not the same at index i and i+d/2 here.
        let head_dim = 4usize;
        let num_heads = 1usize;
        let num_kv_heads = 1usize;
        let hidden = head_dim;

        let make_attn = |after_rope: bool| {
            let wq = Linear::new(
                Tensor::from_f32(
                    &[
                        1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0,
                        1.0,
                    ],
                    vec![hidden, head_dim],
                )
                .unwrap(),
                None,
            )
            .unwrap();
            let wk = Linear::new(
                Tensor::from_f32(
                    &[
                        1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0,
                        1.0,
                    ],
                    vec![hidden, head_dim],
                )
                .unwrap(),
                None,
            )
            .unwrap();
            let wv = Linear::new(
                Tensor::from_f32(
                    &[
                        1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0,
                        1.0,
                    ],
                    vec![hidden, head_dim],
                )
                .unwrap(),
                None,
            )
            .unwrap();
            let wo = Linear::new(
                Tensor::from_f32(
                    &[
                        1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0,
                        1.0,
                    ],
                    vec![head_dim, hidden],
                )
                .unwrap(),
                None,
            )
            .unwrap();
            let mut attn =
                Attention::with_rope_type(wq, wk, wv, wo, num_heads, num_kv_heads, head_dim, false);
            let norm_w = Tensor::from_f32(&[2.0, 1.0, 2.0, 1.0], vec![head_dim]).unwrap();
            let q_norm = RMSNorm::new(norm_w.clone(), 1e-6).unwrap();
            let k_norm = RMSNorm::new(norm_w, 1e-6).unwrap();
            attn.set_qk_norms(q_norm, k_norm);
            attn.set_qk_norm_after_rope(after_rope);
            attn
        };

        let backend = crate::backend::cpu::CpuBackend::new();
        let x = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], vec![hidden]).unwrap();

        let attn_before = make_attn(false);
        let mut k_cache_before = Tensor::zeros(vec![num_kv_heads, 8, head_dim], DType::F32);
        let mut v_cache_before = Tensor::zeros(vec![num_kv_heads, 8, head_dim], DType::F32);
        let out_before = attn_before
            .forward(
                &x,
                &mut k_cache_before,
                &mut v_cache_before,
                2,
                10000.0,
                1.0,
                &backend,
                false,
            )
            .unwrap();

        let attn_after = make_attn(true);
        let mut k_cache_after = Tensor::zeros(vec![num_kv_heads, 8, head_dim], DType::F32);
        let mut v_cache_after = Tensor::zeros(vec![num_kv_heads, 8, head_dim], DType::F32);
        let out_after = attn_after
            .forward(
                &x,
                &mut k_cache_after,
                &mut v_cache_after,
                2,
                10000.0,
                1.0,
                &backend,
                false,
            )
            .unwrap();

        let before_data = out_before.as_f32().unwrap();
        let after_data = out_after.as_f32().unwrap();
        assert_ne!(
            before_data, after_data,
            "qk_norm_after_rope=false and true must produce different output with a non-uniform norm weight"
        );
    }

    #[test]
    fn forward_turboquant_qk_norm_after_rope_differs_from_before_rope() {
        // Mirrors qk_norm_after_rope_differs_from_before_rope_with_nonuniform_weight
        // but exercises forward_turboquant (the TurboQuant-compressed KV-cache
        // path) instead of forward (the plain f32 KV-cache path), proving the
        // fix routes qk_norm_after_rope through apply_qk_norm() there too.
        use super::super::kv_turboquant::TurboQuantKVCache;
        use super::super::turboquant::TurboQuantConfig;

        let head_dim = 4usize;
        let num_heads = 1usize;
        let num_kv_heads = 1usize;
        let hidden = head_dim;

        let make_attn = |after_rope: bool| {
            let wq = Linear::new(
                Tensor::from_f32(
                    &[
                        1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0,
                        1.0,
                    ],
                    vec![hidden, head_dim],
                )
                .unwrap(),
                None,
            )
            .unwrap();
            let wk = Linear::new(
                Tensor::from_f32(
                    &[
                        1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0,
                        1.0,
                    ],
                    vec![hidden, head_dim],
                )
                .unwrap(),
                None,
            )
            .unwrap();
            let wv = Linear::new(
                Tensor::from_f32(
                    &[
                        1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0,
                        1.0,
                    ],
                    vec![hidden, head_dim],
                )
                .unwrap(),
                None,
            )
            .unwrap();
            let wo = Linear::new(
                Tensor::from_f32(
                    &[
                        1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0,
                        1.0,
                    ],
                    vec![head_dim, hidden],
                )
                .unwrap(),
                None,
            )
            .unwrap();
            let mut attn =
                Attention::with_rope_type(wq, wk, wv, wo, num_heads, num_kv_heads, head_dim, false);
            let norm_w = Tensor::from_f32(&[2.0, 1.0, 2.0, 1.0], vec![head_dim]).unwrap();
            let q_norm = RMSNorm::new(norm_w.clone(), 1e-6).unwrap();
            let k_norm = RMSNorm::new(norm_w, 1e-6).unwrap();
            attn.set_qk_norms(q_norm, k_norm);
            attn.set_qk_norm_after_rope(after_rope);
            attn
        };

        let backend = crate::backend::cpu::CpuBackend::new();
        let x = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], vec![hidden]).unwrap();

        // bits=3 (max supported), no QJL: highest-fidelity quantization
        // available so the norm-before-vs-after-RoPE difference isn't washed
        // out by compression error.
        let tq_config = TurboQuantConfig {
            bits: 3,
            use_qjl: false,
            dim: head_dim,
        };

        // Seed each cache with a prior (distinct) K/V entry so attention has
        // more than one key to weigh — with only one cached key, softmax is
        // trivially 1.0 and the output collapses to V regardless of Q/K,
        // masking the very difference this test needs to detect.
        let dummy_k = [0.3, -0.7, 0.9, -0.2];
        let dummy_v = [5.0, -3.0, 2.0, 1.0];

        let attn_before = make_attn(false);
        let mut tq_cache_before =
            TurboQuantKVCache::new(1, num_kv_heads, 8, head_dim, tq_config.clone());
        tq_cache_before.write_kv(0, &dummy_k, &dummy_v);
        let out_before = attn_before
            .forward_turboquant(&x, &mut tq_cache_before, 0, 2, 10000.0, 1.0, &backend)
            .unwrap();

        let attn_after = make_attn(true);
        let mut tq_cache_after = TurboQuantKVCache::new(1, num_kv_heads, 8, head_dim, tq_config);
        tq_cache_after.write_kv(0, &dummy_k, &dummy_v);
        let out_after = attn_after
            .forward_turboquant(&x, &mut tq_cache_after, 0, 2, 10000.0, 1.0, &backend)
            .unwrap();

        let before_data = out_before.as_f32().unwrap();
        let after_data = out_after.as_f32().unwrap();
        assert_ne!(
            before_data, after_data,
            "forward_turboquant: qk_norm_after_rope=false and true must produce different output with a non-uniform norm weight"
        );
    }

    /// MRoPE sections (Qwen 3.5 / 3.6 GGUFs: `[11, 11, 10]`) only pick the
    /// position axis per rotary pair; for text every axis carries the same
    /// position, so the forward must equal plain partial RoPE. (HF's
    /// `Qwen3_5MoeTextRotaryEmbedding` produces cos/sin identical to standard
    /// RoPE for text positions; the old section-local frequency formula was
    /// off by up to ~1.9 in cos.)
    #[test]
    fn mrope_sections_leave_text_positions_as_plain_rope() {
        let (d, rope) = (8usize, 4usize);
        let lin = |seed: f32| {
            let m: Vec<f32> = (0..d * d)
                .map(|i| ((i as f32 * 0.37 + seed).sin()) * 0.5)
                .collect();
            Linear::new(Tensor::from_f32(&m, vec![d, d]).unwrap(), None).unwrap()
        };
        let run = |sections: Option<Vec<usize>>| -> Vec<f32> {
            let mut attn = Attention::with_kv_dims(
                lin(0.1),
                lin(0.2),
                lin(0.3),
                lin(0.4),
                1,
                1,
                d,
                d,
                d,
                rope,
                true,
                false,
            );
            attn.mrope_sections = sections;
            let backend = crate::backend::cpu::CpuBackend::new();
            let mut k_cache = Tensor::zeros(vec![1, 8, d], DType::F32);
            let mut v_cache = Tensor::zeros(vec![1, 8, d], DType::F32);
            let mut out = Vec::new();
            for pos in 0..5 {
                let x: Vec<f32> = (0..d)
                    .map(|i| ((pos * d + i) as f32 * 0.61).cos())
                    .collect();
                let x = Tensor::from_f32(&x, vec![d]).unwrap();
                out = attn
                    .forward(
                        &x,
                        &mut k_cache,
                        &mut v_cache,
                        pos,
                        10000.0,
                        1.0,
                        &backend,
                        false,
                    )
                    .unwrap()
                    .as_f32()
                    .unwrap()
                    .to_vec();
            }
            out
        };
        let plain = run(None);
        let mrope = run(Some(vec![1, 1]));
        let diff = plain
            .iter()
            .zip(&mrope)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(diff < 1e-5, "MRoPE sections changed text RoPE by {diff}");
    }

    /// A layer whose value width differs from its key width runs end to end
    /// on a cache built with that value width (`KVCache::with_value_dim`):
    /// the V write, the host attention kernel and the output all use `vl`.
    #[test]
    fn attention_with_value_width_different_from_key_width_runs() {
        let (hidden, kl) = (8usize, 4usize);
        for vl in [2usize, 6] {
            let lin = |rows: usize, cols: usize, seed: f32| {
                let m: Vec<f32> = (0..rows * cols)
                    .map(|i| ((i as f32 * 0.29 + seed).sin()) * 0.5)
                    .collect();
                Linear::new(Tensor::from_f32(&m, vec![rows, cols]).unwrap(), None).unwrap()
            };
            // One head: Q/K project to kl, V to vl, the output from vl.
            let attn = Attention::with_kv_dims(
                lin(hidden, kl, 0.1),
                lin(hidden, kl, 0.2),
                lin(hidden, vl, 0.3),
                lin(vl, hidden, 0.4),
                1,
                1,
                kl,
                kl,
                vl,
                kl,
                true,
                false,
            );
            let cache = crate::model::KVCache::with_value_dim(1, 1, 8, kl, vl);
            let (mut k_cache, mut v_cache) = (cache.k_cache[0].clone(), cache.v_cache[0].clone());
            let backend = crate::backend::cpu::CpuBackend::new();
            for pos in 0..4 {
                let x: Vec<f32> = (0..hidden)
                    .map(|i| ((pos * hidden + i) as f32 * 0.37).cos())
                    .collect();
                let x = Tensor::from_f32(&x, vec![hidden]).unwrap();
                let out = attn
                    .forward(
                        &x,
                        &mut k_cache,
                        &mut v_cache,
                        pos,
                        10000.0,
                        1.0,
                        &backend,
                        false,
                    )
                    .unwrap_or_else(|e| panic!("vl {vl} pos {pos}: {e}"));
                assert_eq!(out.as_f32().unwrap().len(), hidden, "vl {vl} pos {pos}");
            }
        }
    }

    /// A sliding window of `w` keeps the last `w` keys, the query's own
    /// included (HF Mistral / Qwen2 / Gemma 2-4, established by running each
    /// transformers model): at position 3 with `w = 2` only keys 2 and 3 are
    /// attended. The mask used to admit `w + 1` keys.
    #[test]
    fn sliding_window_keeps_exactly_window_keys() {
        let d = 4usize;
        let eye = || {
            let mut m = vec![0.0f32; d * d];
            for i in 0..d {
                m[i * d + i] = 1.0;
            }
            Linear::new(Tensor::from_f32(&m, vec![d, d]).unwrap(), None).unwrap()
        };
        let run = |tokens: &[[f32; 4]]| -> Vec<f32> {
            let mut attn = Attention::with_rope_type(eye(), eye(), eye(), eye(), 1, 1, d, false);
            attn.set_sliding_window(2);
            let backend = crate::backend::cpu::CpuBackend::new();
            let mut k_cache = Tensor::zeros(vec![1, 8, d], DType::F32);
            let mut v_cache = Tensor::zeros(vec![1, 8, d], DType::F32);
            let mut out = Vec::new();
            for (pos, t) in tokens.iter().enumerate() {
                let x = Tensor::from_f32(t, vec![d]).unwrap();
                out = attn
                    .forward(
                        &x,
                        &mut k_cache,
                        &mut v_cache,
                        pos,
                        10000.0,
                        1.0,
                        &backend,
                        false,
                    )
                    .unwrap()
                    .as_f32()
                    .unwrap()
                    .to_vec();
            }
            out
        };
        let base = [
            [1.0, 0.0, 0.5, 0.2],
            [0.3, 2.0, -1.0, 0.4],
            [-0.5, 0.7, 1.5, 0.1],
            [0.2, -0.3, 0.8, 1.0],
        ];
        let reference = run(&base);
        // Position 1 is outside a 2-key window at position 3.
        let mut outside = base;
        outside[1] = [5.0, -4.0, 3.0, 9.0];
        assert_eq!(run(&outside), reference, "key 1 leaked into a 2-key window");
        // Position 2 is inside it.
        let mut inside = base;
        inside[2] = [5.0, -4.0, 3.0, 9.0];
        assert_ne!(run(&inside), reference, "key 2 must be attended");
    }

    #[test]
    fn ffn_layer_deepseek_moe_variant_routes_through_forward() {
        use crate::model::config::{DeepSeekMoeConfig, ScoringFunc, TopkMethod};
        use crate::model::deepseek_moe::DeepSeekMoeLayer;
        use crate::model::moe::{ExpertBank, MoeExpert};

        let hidden = 4usize;
        let num_experts = 2usize;

        let cfg = DeepSeekMoeConfig {
            n_shared_experts: 0,
            first_k_dense_replace: 0,
            moe_layer_freq: 1,
            routed_scaling_factor: 1.0,
            scoring_func: ScoringFunc::Softmax,
            topk_method: TopkMethod::Greedy,
            norm_topk_prob: true,
            n_group: 1,
            topk_group: 1,
        };

        let router_weight = Tensor::from_f32(
            &[1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            vec![num_experts, hidden],
        )
        .unwrap();
        let experts: Vec<MoeExpert> = (0..num_experts)
            .map(|_| MoeExpert::new(hidden, hidden))
            .collect();
        let moe = DeepSeekMoeLayer::new(
            cfg,
            hidden,
            num_experts,
            1,
            router_weight,
            None,
            None,
            ExpertBank::Resident(experts),
            vec![],
        )
        .unwrap();

        let attn_norm = NormLayer::RMS(
            RMSNorm::new(Tensor::from_f32(&[1.0; 4], vec![4]).unwrap(), 1e-5).unwrap(),
        );
        let ffn_norm = NormLayer::RMS(
            RMSNorm::new(Tensor::from_f32(&[1.0; 4], vec![4]).unwrap(), 1e-5).unwrap(),
        );
        let wq = Linear::new(Tensor::zeros(vec![4, 4], DType::F32), None).unwrap();
        let wk = Linear::new(Tensor::zeros(vec![4, 4], DType::F32), None).unwrap();
        let wv = Linear::new(Tensor::zeros(vec![4, 4], DType::F32), None).unwrap();
        let wo = Linear::new(Tensor::zeros(vec![4, 4], DType::F32), None).unwrap();
        let attn = Attention::new(wq, wk, wv, wo, 1, 1, 4);

        let layer = TransformerLayer {
            attn_norm,
            attn_layer: AttentionLayer::FullAttention(attn),
            post_attn_norm: None,
            ffn_norm,
            ffn_layer: FfnLayer::DeepSeekMoe(moe),
            post_ffn_norm: None,
            layer_idx: 0,
            use_parallel_residual: false,
            rope_freq_base_override: 0.0,
            plie_inp_gate: None,
            plie_proj: None,
            plie_post_norm: None,
            layer_output_scale: None,
        };

        let backend = crate::backend::cpu::CpuBackend::new();
        let mut k_cache = Tensor::zeros(vec![1, 8, 4], DType::F32);
        let mut v_cache = Tensor::zeros(vec![1, 8, 4], DType::F32);
        let x = Tensor::from_f32(&[1.0, 0.5, -0.5, 0.25], vec![4]).unwrap();

        let out = layer
            .forward(
                &x,
                &mut k_cache,
                &mut v_cache,
                0,
                10000.0,
                1.0,
                &backend,
                None,
                None,
                false,
            )
            .unwrap();

        assert_eq!(out.shape(), &[4]);
    }

    /// Build a deterministic serial-residual MoE `TransformerLayer` (generic
    /// `FfnLayer::Moe`, resident bank, FullAttention) for the attention/FFN
    /// split byte-identity oracle. hidden=8, num_heads=2, head_dim=4, 4
    /// experts top-2.
    fn split_test_moe_layer() -> TransformerLayer {
        use crate::model::moe::{ExpertBank, MoeConfig, MoeExpert, MoeLayer, MoeRouter};

        const HIDDEN: usize = 8;
        let inter = 16usize;
        let config = MoeConfig {
            num_experts: 4,
            num_experts_per_token: 2,
            expert_hidden_dim: inter,
            num_shared_experts: 0,
            aux_loss_coef: 0.0,
            normalize_router_logits: true,
            renormalize_topk: true,
        };
        let mut moe = MoeLayer::new(HIDDEN, config);
        let router_w: Vec<f32> = (0..4 * HIDDEN).map(|i| ((i as f32) * 0.37).sin()).collect();
        moe.router = MoeRouter::from_weight(
            Tensor::from_f32(&router_w, vec![HIDDEN, 4]).unwrap(),
            2,
            true,
            true,
        );
        let experts: Vec<MoeExpert> = (0..4)
            .map(|e| {
                let gate: Vec<f32> = (0..HIDDEN * inter)
                    .map(|i| (((e * 31 + i) as f32) * 0.02).cos() * 0.1)
                    .collect();
                let up: Vec<f32> = (0..HIDDEN * inter)
                    .map(|i| (((e * 17 + i) as f32) * 0.015).sin() * 0.1)
                    .collect();
                let down: Vec<f32> = (0..inter * HIDDEN)
                    .map(|i| (((e * 13 + i) as f32) * 0.01).cos() * 0.1)
                    .collect();
                MoeExpert {
                    gate_proj: Tensor::from_f32(&gate, vec![HIDDEN, inter]).unwrap(),
                    up_proj: Tensor::from_f32(&up, vec![HIDDEN, inter]).unwrap(),
                    down_proj: Tensor::from_f32(&down, vec![inter, HIDDEN]).unwrap(),
                    use_gelu: false,
                    swiglu_limit: 0.0,
                }
            })
            .collect();
        moe.experts = ExpertBank::Resident(experts);

        // Non-trivial deterministic attention weights so the attention
        // residual actually contributes to the post-attention state.
        let head_dim = 4usize;
        let num_heads = 2usize;
        let num_kv_heads = 2usize;
        let make_w = |seed: usize, rows: usize, cols: usize| {
            let data: Vec<f32> = (0..rows * cols)
                .map(|i| (((seed * 7 + i) as f32) * 0.05).sin() * 0.3)
                .collect();
            Linear::new(Tensor::from_f32(&data, vec![rows, cols]).unwrap(), None).unwrap()
        };
        let attn = Attention::new(
            make_w(1, HIDDEN, num_heads * head_dim),
            make_w(2, HIDDEN, num_kv_heads * head_dim),
            make_w(3, HIDDEN, num_kv_heads * head_dim),
            make_w(4, num_heads * head_dim, HIDDEN),
            num_heads,
            num_kv_heads,
            head_dim,
        );

        let attn_norm = NormLayer::RMS(
            RMSNorm::new(
                Tensor::from_f32(&[1.0; HIDDEN], vec![HIDDEN]).unwrap(),
                1e-5,
            )
            .unwrap(),
        );
        let ffn_norm = NormLayer::RMS(
            RMSNorm::new(
                Tensor::from_f32(&[1.0; HIDDEN], vec![HIDDEN]).unwrap(),
                1e-5,
            )
            .unwrap(),
        );

        TransformerLayer {
            attn_norm,
            attn_layer: AttentionLayer::FullAttention(attn),
            post_attn_norm: None,
            ffn_norm,
            ffn_layer: FfnLayer::Moe(moe),
            post_ffn_norm: None,
            layer_idx: 0,
            use_parallel_residual: false,
            rope_freq_base_override: 0.0,
            plie_inp_gate: None,
            plie_proj: None,
            plie_post_norm: None,
            layer_output_scale: None,
        }
    }

    #[test]
    fn forward_attention_then_ffn_batch_equals_forward_single_token() {
        const HIDDEN: usize = 8;
        let layer = split_test_moe_layer();
        let backend = crate::backend::cpu::CpuBackend::new();
        let x = Tensor::from_f32(
            &(0..HIDDEN)
                .map(|j| ((j as f32) * 0.3).sin())
                .collect::<Vec<_>>(),
            vec![HIDDEN],
        )
        .unwrap();

        // Reference path: monolithic forward with its own fresh caches.
        let mut k_cache_ref = Tensor::zeros(vec![2, 8, 4], DType::F32);
        let mut v_cache_ref = Tensor::zeros(vec![2, 8, 4], DType::F32);
        let expected = layer
            .forward(
                &x,
                &mut k_cache_ref,
                &mut v_cache_ref,
                0,
                10000.0,
                1.0,
                &backend,
                None,
                None,
                false,
            )
            .unwrap();

        // Composed path: forward_attention + forward_ffn_batch with an
        // IDENTICAL set of fresh caches seeded the same way (zeros), so
        // attention sees the same state.
        let mut k_cache_split = Tensor::zeros(vec![2, 8, 4], DType::F32);
        let mut v_cache_split = Tensor::zeros(vec![2, 8, 4], DType::F32);
        let post_attn = layer
            .forward_attention(
                &x,
                &mut k_cache_split,
                &mut v_cache_split,
                0,
                10000.0,
                1.0,
                &backend,
                None,
                false,
            )
            .unwrap();
        let batched = layer
            .forward_ffn_batch(&[&post_attn], &[None], &backend)
            .unwrap();

        assert_eq!(batched.len(), 1);
        assert_eq!(
            batched[0].as_f32().unwrap(),
            expected.as_f32().unwrap(),
            "compose(forward_attention, forward_ffn_batch) must equal forward byte-for-byte"
        );
    }

    /// Build a "Gemma-shaped" serial-residual MoE `TransformerLayer` that
    /// ENABLES every optional branch the bare `split_test_moe_layer` leaves off:
    /// `post_attn_norm`, `post_ffn_norm`, the PLIE triple
    /// (`plie_inp_gate`/`plie_proj`/`plie_post_norm`) and `layer_output_scale`.
    /// This exercises `forward_attention`'s `post_attn_norm` branch and
    /// `forward_ffn_batch`'s `post_ffn_norm` + PLIE + scale branches against the
    /// monolithic `forward` — branches the bare split test never touches.
    ///
    /// `n_epl = 4` (< hidden = 8), so the PLIE gate down-projects to 4, is
    /// element-wise multiplied by the per-layer input, projected back up to 8,
    /// RMS-normed, and residual-added, then the whole layer output is scaled.
    fn gemma_shaped_split_test_layer() -> TransformerLayer {
        const HIDDEN: usize = 8;
        const N_EPL: usize = 4;
        let mut layer = split_test_moe_layer();

        // Non-trivial (non-uniform) post-attention and post-FFN norm gains so
        // these branches genuinely alter the values — a no-op norm would leave
        // the branch technically covered but numerically invisible.
        let pan_gains: Vec<f32> = (0..HIDDEN)
            .map(|i| 0.5 + ((i as f32) * 0.41).sin().abs())
            .collect();
        let pfn_gains: Vec<f32> = (0..HIDDEN)
            .map(|i| 0.7 + ((i as f32) * 0.53).cos().abs())
            .collect();
        layer.post_attn_norm = Some(NormLayer::RMS(
            RMSNorm::new(Tensor::from_f32(&pan_gains, vec![HIDDEN]).unwrap(), 1e-5).unwrap(),
        ));
        layer.post_ffn_norm = Some(NormLayer::RMS(
            RMSNorm::new(Tensor::from_f32(&pfn_gains, vec![HIDDEN]).unwrap(), 1e-5).unwrap(),
        ));

        // PLIE triple. inp_gate: [HIDDEN -> N_EPL]; proj: [N_EPL -> HIDDEN];
        // post_norm over HIDDEN. Deterministic non-trivial weights.
        let gate_w: Vec<f32> = (0..HIDDEN * N_EPL)
            .map(|i| (((i + 3) as f32) * 0.09).sin() * 0.4)
            .collect();
        let proj_w: Vec<f32> = (0..N_EPL * HIDDEN)
            .map(|i| (((i + 5) as f32) * 0.07).cos() * 0.3)
            .collect();
        let plie_norm_gains: Vec<f32> = (0..HIDDEN)
            .map(|i| 0.6 + ((i as f32) * 0.29).sin().abs())
            .collect();
        layer.plie_inp_gate = Some(
            Linear::new(
                Tensor::from_f32(&gate_w, vec![HIDDEN, N_EPL]).unwrap(),
                None,
            )
            .unwrap(),
        );
        layer.plie_proj = Some(
            Linear::new(
                Tensor::from_f32(&proj_w, vec![N_EPL, HIDDEN]).unwrap(),
                None,
            )
            .unwrap(),
        );
        layer.plie_post_norm = Some(
            RMSNorm::new(
                Tensor::from_f32(&plie_norm_gains, vec![HIDDEN]).unwrap(),
                1e-5,
            )
            .unwrap(),
        );

        // Per-layer output scale (Gemma 4). Non-1.0 so the scale branch bites.
        layer.layer_output_scale = Some(0.73);

        layer
    }

    /// H1: Gemma-shaped split byte-identity oracle. Unlike the bare
    /// `forward_attention_then_ffn_batch_equals_forward_single_token` (which
    /// leaves `post_attn_norm`/`post_ffn_norm`/PLIE/`layer_output_scale` all
    /// `None` — so those branches in `forward_attention`/`forward_ffn_batch` run
    /// DUPLICATED and unverified), this drives a 3-token batch through a layer
    /// with ALL of them enabled and a distinct per-layer input per token, and
    /// asserts the split path is byte-for-byte identical to per-token `forward`.
    ///
    /// Reference: per-token `forward` (pos 0,1,2) accumulating one shared KV
    /// cache. Split: per-token `forward_attention` (same positions) into an
    /// IDENTICALLY-seeded fresh KV cache, then ONE `forward_ffn_batch` over all
    /// three post-attention states + their per-layer inputs. Each token's input
    /// at this layer is fixed data (not a prior token's output), so attention KV
    /// writes are position-deterministic and both caches evolve identically —
    /// making the two paths bit-equal iff the post-norm/PLIE/scale composition
    /// matches. Three positions exercise `forward_ffn_batch`'s per-token
    /// PLIE/scale loop across positions.
    #[test]
    fn gemma_shaped_split_equals_forward_per_token_across_batch() {
        const HIDDEN: usize = 8;
        const N_EPL: usize = 4;
        const N_TOK: usize = 3;
        let layer = gemma_shaped_split_test_layer();
        let backend = crate::backend::cpu::CpuBackend::new();

        // Distinct per-token hidden inputs and per-layer (PLIE) inputs.
        let xs: Vec<Tensor> = (0..N_TOK)
            .map(|t| {
                let v: Vec<f32> = (0..HIDDEN)
                    .map(|j| (((t * 13 + j) as f32) * 0.37).sin() * 0.8)
                    .collect();
                Tensor::from_f32(&v, vec![HIDDEN]).unwrap()
            })
            .collect();
        let pl_inputs: Vec<Vec<f32>> = (0..N_TOK)
            .map(|t| {
                (0..N_EPL)
                    .map(|j| (((t * 5 + j) as f32) * 0.53).cos() * 0.6)
                    .collect()
            })
            .collect();

        // Reference path: per-token monolithic forward, one shared KV cache
        // (cap 8 positions), each token at its own position with its own PLIE.
        let mut k_cache_ref = Tensor::zeros(vec![2, 8, 4], DType::F32);
        let mut v_cache_ref = Tensor::zeros(vec![2, 8, 4], DType::F32);
        let expected: Vec<Tensor> = (0..N_TOK)
            .map(|t| {
                layer
                    .forward(
                        &xs[t],
                        &mut k_cache_ref,
                        &mut v_cache_ref,
                        t,
                        10000.0,
                        1.0,
                        &backend,
                        None,
                        Some(&pl_inputs[t]),
                        false,
                    )
                    .unwrap()
            })
            .collect();

        // Composed path: per-token forward_attention into an IDENTICALLY-seeded
        // fresh KV cache (mirror the bare split test's zeros seeding), then ONE
        // batched forward_ffn_batch over all N post-attention states.
        let mut k_cache_split = Tensor::zeros(vec![2, 8, 4], DType::F32);
        let mut v_cache_split = Tensor::zeros(vec![2, 8, 4], DType::F32);
        let post_attn: Vec<Tensor> = (0..N_TOK)
            .map(|t| {
                layer
                    .forward_attention(
                        &xs[t],
                        &mut k_cache_split,
                        &mut v_cache_split,
                        t,
                        10000.0,
                        1.0,
                        &backend,
                        None,
                        false,
                    )
                    .unwrap()
            })
            .collect();
        let pa_refs: Vec<&Tensor> = post_attn.iter().collect();
        let pl_opts: Vec<Option<&[f32]>> = pl_inputs.iter().map(|p| Some(p.as_slice())).collect();
        let batched = layer
            .forward_ffn_batch(&pa_refs, &pl_opts, &backend)
            .unwrap();

        assert_eq!(batched.len(), N_TOK);
        for t in 0..N_TOK {
            assert_eq!(
                batched[t].data(),
                expected[t].data(),
                "token {t}: Gemma-shaped compose(forward_attention, forward_ffn_batch) \
                 must equal forward byte-for-byte (post_attn_norm + post_ffn_norm + \
                 PLIE + layer_output_scale all enabled)"
            );
        }
    }

    /// `peek_routed_union` must route through `ffn_norm` — the same Step 4 the
    /// FFN applies — so the peeked ids are the ids `forward_ffn_batch` will
    /// actually demand-fetch.
    ///
    /// The gains here are deliberately NON-UNIFORM. With a uniform gain the
    /// norm is just a positive rescale (`x -> x/rms`), which preserves top-k
    /// ranking, so an un-normalized peek would coincide with the FFN's routing
    /// and the test would be vacuous. The `assert_ne!` below pins that
    /// non-vacuity: it asserts the un-normalized route genuinely disagrees, so
    /// this test fails against a peek that skips `ffn_norm`.
    #[test]
    fn peek_routed_union_routes_through_ffn_norm_with_nonuniform_gains() {
        const HIDDEN: usize = 8;
        let mut layer = split_test_moe_layer();
        // Varied per-channel gains (the fixture's default is all-ones).
        let gains: Vec<f32> = vec![8.11, 4.57, 2.82, 7.02, 7.98, 8.55, 3.02, 0.59];
        layer.ffn_norm = NormLayer::RMS(
            RMSNorm::new(Tensor::from_f32(&gains, vec![HIDDEN]).unwrap(), 1e-5).unwrap(),
        );

        let backend = crate::backend::cpu::CpuBackend::new();
        // These gains + this input make the two routings select DIFFERENT
        // expert SETS (not merely a different order): the ffn_norm'd route
        // picks {3, 0}, the raw route picks {3, 1}.
        let post_attn = Tensor::from_f32(
            &(0..HIDDEN)
                .map(|j| ((j as f32 + 7.0) * 0.7).cos() * 0.9)
                .collect::<Vec<_>>(),
            vec![HIDDEN],
        )
        .unwrap();

        // What the FFN actually routes: router.route(ffn_norm(post_attn)).
        let mut normed = Tensor::zeros(vec![HIDDEN], DType::F32);
        layer
            .ffn_norm
            .forward(&post_attn, &mut normed, &backend)
            .unwrap();
        let moe = match &layer.ffn_layer {
            FfnLayer::Moe(m) => m,
            _ => unreachable!("split_test_moe_layer builds FfnLayer::Moe"),
        };
        let dedup = |sel: &crate::model::moe::ExpertSelection| {
            let mut seen = std::collections::HashSet::new();
            let mut ids = Vec::new();
            for idx in &sel.indices {
                for &id in idx {
                    if seen.insert(id) {
                        ids.push(id);
                    }
                }
            }
            ids
        };
        let expected = dedup(&moe.router.route(&normed).unwrap());

        // Non-vacuity guard: the pre-fix peek (raw post-attn, no ffn_norm) must
        // disagree with what the FFN routes. If this ever holds, pick gains
        // that do diverge — otherwise the assert below proves nothing.
        let unnormalized = dedup(&moe.router.route(&post_attn).unwrap());
        assert_ne!(
            unnormalized, expected,
            "test is vacuous: chosen gains do not change the routed top-k, so an \
             un-normalized peek would pass by coincidence"
        );

        let peeked = layer.peek_routed_union(&[&post_attn], &backend).unwrap();
        assert_eq!(
            peeked, expected,
            "peek_routed_union must route ffn_norm(post_attn), matching forward_ffn_batch"
        );
    }

    // ---- I1: qualifies_for_batched_prefill gate coverage ------------------------------

    /// Smallest valid DeltaNet attention layer (all dims = 1, zero weights).
    /// `qualifies_for_batched_prefill` only pattern-matches the variant, so no forward pass
    /// is exercised — the tensors just have to construct.
    fn tiny_deltanet() -> AttentionLayer {
        use crate::model::deltanet::{
            BetaAlphaProjection, DeltaNetConfig, DeltaNetGateActivation, DeltaNetLayer,
        };
        let lin = || Linear::new(Tensor::zeros(vec![1, 1], DType::F32), None).unwrap();
        AttentionLayer::DeltaNet(Box::new(DeltaNetLayer {
            config: DeltaNetConfig {
                d_inner: 1,
                d_state: 1,
                num_v_heads: 1,
                num_k_heads: 1,
                head_v_dim: 1,
                head_k_dim: 1,
                conv_kernel: 1,
                qkv_dim: 1,
                gate_activation: DeltaNetGateActivation::Silu,
                norm_eps: DeltaNetConfig::DEFAULT_NORM_EPS,
            },
            attn_qkv: lin(),
            attn_gate: lin(),
            ssm_ba: BetaAlphaProjection::Separate {
                beta: lin(),
                alpha: lin(),
            },
            ssm_conv1d_weight: Tensor::zeros(vec![1, 1], DType::F32),
            ssm_a: Tensor::zeros(vec![1], DType::F32),
            ssm_dt_bias: Tensor::zeros(vec![1], DType::F32),
            ssm_norm: RMSNorm::new(Tensor::from_f32(&[1.0], vec![1]).unwrap(), 1e-5).unwrap(),
            ssm_out: lin(),
        }))
    }

    /// Smallest valid Mamba attention layer (all dims = 1, zero weights).
    fn tiny_mamba() -> AttentionLayer {
        use crate::model::mamba::{MambaConfig, MambaLayer};
        let lin = || Linear::new(Tensor::zeros(vec![1, 1], DType::F32), None).unwrap();
        AttentionLayer::Mamba(Box::new(MambaLayer {
            ssm_in: lin(),
            ssm_conv1d_weight: Tensor::zeros(vec![1, 1], DType::F32),
            ssm_conv1d_bias: None,
            ssm_x: lin(),
            ssm_dt: lin(),
            ssm_dt_bias: Tensor::zeros(vec![1], DType::F32),
            ssm_a: Tensor::zeros(vec![1], DType::F32),
            ssm_d: None,
            ssm_norm: None,
            ssm_out: lin(),
            config: MambaConfig {
                d_inner: 1,
                d_state: 1,
                dt_rank: 1,
                conv_kernel: 1,
            },
        }))
    }

    /// Smallest valid Mamba2 attention layer (all dims = 1, zero weights).
    fn tiny_mamba2() -> AttentionLayer {
        use crate::model::mamba2::{Mamba2Config, Mamba2Layer};
        let lin = || Linear::new(Tensor::zeros(vec![1, 1], DType::F32), None).unwrap();
        AttentionLayer::Mamba2(Box::new(Mamba2Layer {
            ssm_in: lin(),
            ssm_conv1d_weight: Tensor::zeros(vec![1, 1], DType::F32),
            ssm_conv1d_bias: None,
            ssm_dt_bias: Tensor::zeros(vec![1], DType::F32),
            ssm_a: Tensor::zeros(vec![1], DType::F32),
            ssm_d: None,
            ssm_norm: RMSNorm::new(Tensor::from_f32(&[1.0], vec![1]).unwrap(), 1e-5).unwrap(),
            ssm_out: lin(),
            config: Mamba2Config {
                d_inner: 1,
                d_state: 1,
                n_heads: 1,
                head_dim: 1,
                n_groups: 1,
                conv_kernel: 1,
            },
        }))
    }

    fn tiny_full_attention() -> AttentionLayer {
        let w = || Linear::new(Tensor::zeros(vec![4, 4], DType::F32), None).unwrap();
        AttentionLayer::FullAttention(Attention::new(w(), w(), w(), w(), 1, 1, 4))
    }

    /// A streamed `FfnLayer::Moe` backed by a real (registered) `ExpertStore`,
    /// plus the tempdir keeping its GGUF alive.
    fn streamed_moe_ffn() -> (FfnLayer, tempfile::TempDir) {
        use crate::model::moe::{ExpertBank, MoeConfig, MoeLayer, MoeRouter};
        use crate::model::streaming::{
            CacheMode, ExpertStore, StreamingConfig, WeightSource, store::test_fixture,
        };

        let (dir, f, specs) = test_fixture();
        let store = std::sync::Arc::new(ExpertStore::new(
            std::sync::Arc::new(WeightSource::Gguf(f)),
            StreamingConfig {
                enabled: true,
                cache: CacheMode::Lru,
                budget_bytes: Some(1 << 20),
                ..Default::default()
            },
        ));
        let n = specs.len();
        store.register_layer(0, specs);

        let mut moe = MoeLayer::new(
            4,
            MoeConfig {
                num_experts: n,
                num_experts_per_token: 1,
                expert_hidden_dim: 8,
                num_shared_experts: 0,
                aux_loss_coef: 0.0,
                normalize_router_logits: false,
                renormalize_topk: true,
            },
        );
        moe.router = MoeRouter::from_weight(Tensor::zeros(vec![4, n], DType::F32), 1, false, true);
        moe.experts = ExpertBank::Streamed {
            store,
            layer_idx: 0,
            num_experts: n,
        };
        (FfnLayer::Moe(moe), dir)
    }

    fn resident_moe_ffn() -> FfnLayer {
        use crate::model::moe::{ExpertBank, MoeConfig, MoeExpert, MoeLayer};
        let mut moe = MoeLayer::new(
            4,
            MoeConfig {
                num_experts: 2,
                num_experts_per_token: 1,
                expert_hidden_dim: 8,
                num_shared_experts: 0,
                aux_loss_coef: 0.0,
                normalize_router_logits: false,
                renormalize_topk: true,
            },
        );
        moe.experts = ExpertBank::Resident(vec![MoeExpert::new(4, 8), MoeExpert::new(4, 8)]);
        FfnLayer::Moe(moe)
    }

    fn dense_ffn() -> FfnLayer {
        FfnLayer::Dense(FeedForward::new(
            Linear::new(Tensor::zeros(vec![4, 8], DType::F32), None).unwrap(),
            Linear::new(Tensor::zeros(vec![4, 8], DType::F32), None).unwrap(),
            Linear::new(Tensor::zeros(vec![8, 4], DType::F32), None).unwrap(),
        ))
    }

    fn assemble_layer(attn: AttentionLayer, ffn: FfnLayer, parallel: bool) -> TransformerLayer {
        let rms = || {
            NormLayer::RMS(
                RMSNorm::new(Tensor::from_f32(&[1.0; 4], vec![4]).unwrap(), 1e-5).unwrap(),
            )
        };
        TransformerLayer {
            attn_norm: rms(),
            attn_layer: attn,
            post_attn_norm: None,
            ffn_norm: rms(),
            ffn_layer: ffn,
            post_ffn_norm: None,
            layer_idx: 0,
            use_parallel_residual: parallel,
            rope_freq_base_override: 0.0,
            plie_inp_gate: None,
            plie_proj: None,
            plie_post_norm: None,
            layer_output_scale: None,
        }
    }

    /// Table test (finding I1): the batched-prefill gate must be TRUE only for
    /// `FullAttention` + a STREAMED MoE/DeepSeekMoe or dense FFN +
    /// `!parallel_residual`.
    /// Every recurrent/hybrid attention (DeltaNet, Mamba, Mamba2), every
    /// non-streamed / non-MoE FFN, and every parallel-residual layer must fall
    /// back to the safe per-token path. This gap previously let Qwen3-Next
    /// (DeltaNet + streamed MoE) hit the batched branch and trip the
    /// `recurrent_state.is_none()` debug_assert.
    #[test]
    fn qualifies_for_batched_prefill_only_full_attention_streamed_moe_serial() {
        // FFN builders paired with whether the FFN alone qualifies as streamed MoE.
        let (streamed_moe, _keep) = streamed_moe_ffn();
        let (streamed_ds, _keep_ds) = streamed_deepseek_ffn();
        let ffns: Vec<(FfnLayer, bool)> = vec![
            (streamed_moe, true),
            (streamed_ds, true),
            (resident_moe_ffn(), false),
            (dense_ffn(), true),
            (FfnLayer::Identity, false),
        ];

        for (ffn, ffn_qualifies) in ffns {
            for parallel in [false, true] {
                // FullAttention: qualifies iff the FFN is streamed MoE and serial.
                let full = assemble_layer(tiny_full_attention(), clone_ffn(&ffn), parallel);
                assert_eq!(
                    full.qualifies_for_batched_prefill(),
                    ffn_qualifies && !parallel,
                    "FullAttention parallel={parallel} ffn_streamed={ffn_qualifies}"
                );

                // Recurrent attention: ALWAYS false, regardless of FFN/residual.
                for attn in [tiny_deltanet(), tiny_mamba(), tiny_mamba2()] {
                    let rec = assemble_layer(attn, clone_ffn(&ffn), parallel);
                    assert!(
                        !rec.qualifies_for_batched_prefill(),
                        "recurrent attention must never take the batched path \
                         (ffn_streamed={ffn_qualifies}, parallel={parallel})"
                    );
                }
            }
        }
    }

    /// Rebuild a fresh `FfnLayer` mirroring `src`'s streamed-ness so the table
    /// test can reuse a case across attention/residual combinations without
    /// moving the original (FfnLayer isn't `Clone`; a streamed bank clones its
    /// `Arc<ExpertStore>`, a resident/dense/identity is rebuilt equivalently).
    fn clone_ffn(src: &FfnLayer) -> FfnLayer {
        use crate::model::moe::{ExpertBank, MoeConfig, MoeLayer, MoeRouter};
        match src {
            FfnLayer::Moe(m) => match &m.experts {
                ExpertBank::Streamed {
                    store,
                    layer_idx,
                    num_experts,
                } => {
                    let mut moe = MoeLayer::new(
                        4,
                        MoeConfig {
                            num_experts: *num_experts,
                            num_experts_per_token: 1,
                            expert_hidden_dim: 8,
                            num_shared_experts: 0,
                            aux_loss_coef: 0.0,
                            normalize_router_logits: false,
                            renormalize_topk: true,
                        },
                    );
                    moe.router = MoeRouter::from_weight(
                        Tensor::zeros(vec![4, *num_experts], DType::F32),
                        1,
                        false,
                        true,
                    );
                    moe.experts = ExpertBank::Streamed {
                        store: std::sync::Arc::clone(store),
                        layer_idx: *layer_idx,
                        num_experts: *num_experts,
                    };
                    FfnLayer::Moe(moe)
                }
                ExpertBank::Resident(_) => resident_moe_ffn(),
            },
            FfnLayer::DeepSeekMoe(m) => {
                if m.routed_experts.is_streamed() {
                    // The returned `TempDir` is intentionally dropped here:
                    // `qualifies_for_batched_prefill` only pattern-matches the variant and
                    // never fetches an expert, so no file I/O touches the temp
                    // GGUF. Do NOT copy this `.0` pattern into a test that
                    // actually materializes experts — that would read a deleted
                    // file. Keep the `TempDir` bound (like `streamed_deepseek_ffn`
                    // returns it) for any fetch-driving reuse.
                    streamed_deepseek_ffn().0
                } else {
                    unreachable!("table test uses only streamed DeepSeekMoe")
                }
            }
            FfnLayer::Dense(_) | FfnLayer::NoGate(_) => dense_ffn(),
            FfnLayer::Identity => FfnLayer::Identity,
        }
    }

    /// A streamed `FfnLayer::DeepSeekMoe` backed by a registered `ExpertStore`.
    fn streamed_deepseek_ffn() -> (FfnLayer, tempfile::TempDir) {
        use crate::model::config::{DeepSeekMoeConfig, ScoringFunc, TopkMethod};
        use crate::model::deepseek_moe::DeepSeekMoeLayer;
        use crate::model::moe::ExpertBank;
        use crate::model::streaming::{
            CacheMode, ExpertStore, StreamingConfig, WeightSource, store::test_fixture,
        };

        let (dir, f, specs) = test_fixture();
        let store = std::sync::Arc::new(ExpertStore::new(
            std::sync::Arc::new(WeightSource::Gguf(f)),
            StreamingConfig {
                enabled: true,
                cache: CacheMode::Lru,
                budget_bytes: Some(1 << 20),
                ..Default::default()
            },
        ));
        let n = specs.len();
        store.register_layer(0, specs);

        let cfg = DeepSeekMoeConfig {
            n_shared_experts: 0,
            first_k_dense_replace: 0,
            moe_layer_freq: 1,
            scoring_func: ScoringFunc::Softmax,
            topk_method: TopkMethod::Greedy,
            routed_scaling_factor: 1.0,
            norm_topk_prob: true,
            n_group: 1,
            topk_group: 1,
        };
        let router_weight = Tensor::zeros(vec![n, 4], DType::F32);
        let moe = DeepSeekMoeLayer::new(
            cfg,
            4,
            n,
            1,
            router_weight,
            None,
            None,
            ExpertBank::Streamed {
                store,
                layer_idx: 0,
                num_experts: n,
            },
            vec![],
        )
        .unwrap();
        (FfnLayer::DeepSeekMoe(moe), dir)
    }

    /// Direct `ExpertBank::is_streamed` unit test (finding I1): true only for
    /// the `Streamed` variant.
    #[test]
    fn expert_bank_is_streamed_variant_only() {
        use crate::model::moe::{ExpertBank, MoeExpert};
        use crate::model::streaming::{
            CacheMode, ExpertStore, StreamingConfig, WeightSource, store::test_fixture,
        };

        let resident = ExpertBank::Resident(vec![MoeExpert::new(4, 8)]);
        assert!(!resident.is_streamed(), "resident bank is not streamed");

        let (_dir, f, specs) = test_fixture();
        let store = std::sync::Arc::new(ExpertStore::new(
            std::sync::Arc::new(WeightSource::Gguf(f)),
            StreamingConfig {
                enabled: true,
                cache: CacheMode::Lru,
                budget_bytes: Some(1 << 20),
                ..Default::default()
            },
        ));
        let n = specs.len();
        store.register_layer(0, specs);
        let streamed = ExpertBank::Streamed {
            store,
            layer_idx: 0,
            num_experts: n,
        };
        assert!(
            streamed.is_streamed(),
            "streamed bank must report is_streamed"
        );
    }

    /// Random Q4_K weights `[k, n]` with finite block scales.
    fn q4k_linear(k: usize, n: usize, seed: u64) -> Linear {
        use crate::tensor::quant::BlockQ4K;
        let mut s = seed | 1;
        let mut raw: Vec<u8> = (0..k * n / BlockQ4K::BLOCK_SIZE * BlockQ4K::TYPE_SIZE)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                s as u8
            })
            .collect();
        for block in raw.as_chunks_mut::<{ BlockQ4K::TYPE_SIZE }>().0 {
            block[0..2].copy_from_slice(&half::f16::from_f32(0.02).to_le_bytes());
            block[2..4].copy_from_slice(&half::f16::from_f32(0.004).to_le_bytes());
        }
        Linear::new(Tensor::new(raw, vec![k, n], DType::Q4K).unwrap(), None).unwrap()
    }

    /// The dense FFN's batched forward must match per-token `forward` bit for
    /// bit on Q4_K weights, so batched prefill changes no logits.
    #[test]
    fn dense_ffn_batch_equals_per_token_forward() {
        const HIDDEN: usize = 256;
        const INTER: usize = 512;
        let ffn = FeedForward::new(
            q4k_linear(HIDDEN, INTER, 11),
            q4k_linear(HIDDEN, INTER, 23),
            q4k_linear(INTER, HIDDEN, 37),
        );
        let backend = crate::backend::cpu::CpuBackend::new();
        let xs: Vec<Tensor> = (0..5)
            .map(|t| {
                let v: Vec<f32> = (0..HIDDEN)
                    .map(|j| ((j * 7 + t * 13) as f32 * 0.11).sin())
                    .collect();
                Tensor::from_f32(&v, vec![HIDDEN]).unwrap()
            })
            .collect();
        let refs: Vec<&Tensor> = xs.iter().collect();
        let batched = ffn.forward_batch(&refs, &backend).unwrap();
        for (t, x) in xs.iter().enumerate() {
            let mut single = Tensor::zeros(vec![HIDDEN], DType::F32);
            ffn.forward(x, &mut single, &backend).unwrap();
            let (a, b) = (batched[t].as_f32().unwrap(), single.as_f32().unwrap());
            assert!(
                a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()),
                "token {t}: batched FFN differs from per-token forward"
            );
        }
    }

    /// Batched attention half over several consecutive tokens must equal
    /// per-token `forward_attention` bit for bit, including the KV cache it
    /// leaves behind.
    #[test]
    fn forward_attention_batch_equals_per_token() {
        const HIDDEN: usize = 8;
        let layer = gemma_shaped_split_test_layer();
        let backend = crate::backend::cpu::CpuBackend::new();
        let xs: Vec<Tensor> = (0..4)
            .map(|t| {
                let v: Vec<f32> = (0..HIDDEN)
                    .map(|j| ((j + 3 * t) as f32 * 0.37).sin())
                    .collect();
                Tensor::from_f32(&v, vec![HIDDEN]).unwrap()
            })
            .collect();

        let mut k_ref = Tensor::zeros(vec![2, 8, 4], DType::F32);
        let mut v_ref = Tensor::zeros(vec![2, 8, 4], DType::F32);
        let expected: Vec<Tensor> = xs
            .iter()
            .enumerate()
            .map(|(pos, x)| {
                layer
                    .forward_attention(
                        x, &mut k_ref, &mut v_ref, pos, 10000.0, 1.0, &backend, None, false,
                    )
                    .unwrap()
            })
            .collect();

        let mut k_b = Tensor::zeros(vec![2, 8, 4], DType::F32);
        let mut v_b = Tensor::zeros(vec![2, 8, 4], DType::F32);
        let refs: Vec<&Tensor> = xs.iter().collect();
        let got = layer
            .forward_attention_batch(&refs, &mut k_b, &mut v_b, 0, 10000.0, 1.0, &backend, false)
            .unwrap();

        for (t, (g, e)) in got.iter().zip(&expected).enumerate() {
            assert_eq!(g.as_f32().unwrap(), e.as_f32().unwrap(), "token {t}");
        }
        assert_eq!(k_b.as_f32().unwrap(), k_ref.as_f32().unwrap(), "K cache");
        assert_eq!(v_b.as_f32().unwrap(), v_ref.as_f32().unwrap(), "V cache");
    }
}
