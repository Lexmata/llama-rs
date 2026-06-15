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
#[derive(Debug)]
pub struct Linear {
    /// Weight matrix [in_features, out_features] (GGUF convention)
    pub weight: Tensor,
    /// Optional bias [out_features]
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
        if self.weight.dtype().is_quantized() {
            backend.vec_mat_q(x, &self.weight, out)?;
        } else {
            backend.vec_mat(x, &self.weight, out)?;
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
        if self.weight.dtype().is_quantized() {
            backend.vec_mat_q(x, &self.weight, out)?;
        } else {
            backend.vec_mat(x, &self.weight, out)?;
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
    /// Learned scale parameter [hidden_size]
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
    /// Learned scale parameter [hidden_size]
    pub weight: Tensor,
    /// Learned bias parameter [hidden_size]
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
            return Err(ModelError::ConfigError("LayerNorm weight must be 1D".into()));
        }
        let hidden_size = weight.shape()[0];
        Ok(Self { weight, bias, eps, hidden_size })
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
        let var: f32 = x_data[..n].iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / n as f32;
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
    /// Attention logit softcap (Gemma2: 50.0, 0.0 = disabled)
    pub attn_logit_softcap: f32,
    /// If true, partial RoPE applies to the LAST rope_dims per head [nope|rope].
    /// If false (default), partial RoPE applies to the FIRST rope_dims [rope|nope].
    pub rope_partial_at_end: bool,
    /// Sliding window size for local attention (0 = full attention).
    pub sliding_window: usize,
    /// Apply raw RMS norm to V values (Gemma 4). No learned weights, just normalization.
    pub normalize_v: bool,
    /// MRoPE dimension sections (pairs per axis). When present, frequency index
    /// resets per section rather than using a global index.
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

    /// Set whether partial RoPE applies to the end of each head (Qwen3Next)
    pub fn set_rope_partial_at_end(&mut self, at_end: bool) {
        self.rope_partial_at_end = at_end;
    }

    /// Set QK normalization layers (used by Qwen3/Qwen3Moe)
    pub fn set_qk_norms(&mut self, q_norm: RMSNorm, k_norm: RMSNorm) {
        self.q_norm = Some(q_norm);
        self.k_norm = Some(k_norm);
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

        // Debug: dump attention internals for one specific call (layer 0, last
        // token of a 4-token prompt = the 4th call). Gated by LLAMA_ATTNDBG.
        static ATTN_DBG_CALL: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let _attndbg = std::env::var("LLAMA_ATTNDBG").is_ok()
            && ATTN_DBG_CALL.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 4;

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

        if _attndbg {
            let xv = x_vec.as_f32()?;
            let qr = q_raw.as_f32()?;
            let n = xv.len();
            let qn = qr.len();
            eprintln!("[ATTN] x_vec  first3=[{:.4},{:.4},{:.4}] mid[1920..]=[{:.4},{:.4},{:.4}] last3=[{:.4},{:.4},{:.4}]",
                xv[0], xv[1], xv[2], xv[1920], xv[1921], xv[1922], xv[n-3], xv[n-2], xv[n-1]);
            eprintln!("[ATTN] q_raw  first3=[{:.4},{:.4},{:.4}] last3=[{:.4},{:.4},{:.4}]",
                qr[0], qr[1], qr[2], qr[qn-3], qr[qn-2], qr[qn-1]);
        }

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

        // Per-head QK normalization before RoPE
        if let Some(ref q_norm) = self.q_norm {
            let q_data = q_reshaped.as_f32()?.to_vec();
            let q_out = q_reshaped.as_f32_mut()?;
            let norm_w = q_norm.weight.as_f32()?;
            let norm_dim = norm_w.len();
            for h in 0..self.num_heads {
                let offset = h * kl;
                let head_slice = &q_data[offset..offset + kl];
                let ss: f32 = head_slice[..norm_dim].iter().map(|x| x * x).sum::<f32>()
                    / norm_dim as f32;
                let rms = (ss + q_norm.eps).sqrt();
                for d in 0..norm_dim.min(kl) {
                    q_out[offset + d] = head_slice[d] / rms * norm_w[d];
                }
            }
        }
        if !skip_kv {
            if let Some(ref k_norm) = self.k_norm {
                let k_data = k_reshaped.as_f32()?.to_vec();
                let k_out = k_reshaped.as_f32_mut()?;
                let norm_w = k_norm.weight.as_f32()?;
                let norm_dim = norm_w.len();
                for h in 0..self.num_kv_heads {
                    let offset = h * kl;
                    let head_slice = &k_data[offset..offset + kl];
                    let ss: f32 = head_slice[..norm_dim].iter().map(|x| x * x).sum::<f32>()
                        / norm_dim as f32;
                    let rms = (ss + k_norm.eps).sqrt();
                    for d in 0..norm_dim.min(kl) {
                        k_out[offset + d] = head_slice[d] / rms * norm_w[d];
                    }
                }
            }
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

        if _attndbg {
            let q = q_reshaped.as_f32()?;
            let v = v_reshaped.as_f32()?;
            eprintln!("[ATTN] Q_normed first3=[{:.4},{:.4},{:.4}]  V_normed first3=[{:.4},{:.4},{:.4}]",
                q[0], q[1], q[2], v[0], v[1], v[2]);
        }

        // Partial RoPE: rotate only `rope_dims` dimensions per head.
        // Two layouts:
        //   rope_partial_at_end=true  (Qwen3Next): [nope | rope] - rotate LAST dims
        //   rope_partial_at_end=false (Phi-2, etc): [rope | nope] - rotate FIRST dims
        //
        // Frequency computation uses `rope_freq_dim` (not `rope_dims`) as the
        // denominator: freq[i] = 1 / freq_base^(2i / rope_freq_dim).
        // For most models rope_freq_dim == rope_dims. For Gemma 4 global
        // layers, rope_freq_dim = 512 (full head_dim) but rope_dims = 128
        // (only 64 pairs are rotated).
        if self.rope_dims > 0 && self.rope_dims < kl {
            let rope_offset = if self.rope_partial_at_end { kl - self.rope_dims } else { 0 };
            let needs_inline = self.rope_freq_dim != self.rope_dims || self.mrope_sections.is_some();

            if needs_inline {
                // Inline RoPE: needed when freq_dim != rope_dims (Gemma 4 global)
                // or when MRoPE sections are present (Qwen 3.6).
                let freq_dim = self.rope_freq_dim;
                let half_rope = self.rope_dims / 2;
                let position = pos as f32 / freq_scale;
                let neox_half = half_rope;

                let q_out = q_reshaped.as_f32_mut()?;
                let k_out = k_reshaped.as_f32_mut()?;

                for i in 0..half_rope {
                    let freq = if let Some(ref sections) = self.mrope_sections {
                        let n_axes = sections.len();
                        let axis = i % n_axes;
                        let local_i = i / n_axes;
                        let section_size = sections[axis] * 2;
                        1.0 / freq_base.powf((2 * local_i) as f32 / section_size as f32)
                    } else {
                        1.0 / freq_base.powf((2 * i) as f32 / freq_dim as f32)
                    };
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

        if _attndbg {
            let q = q_reshaped.as_f32()?;
            let k = k_reshaped.as_f32()?;
            eprintln!("[ATTN] pos={} Qroped first3=[{:.4},{:.4},{:.4}]  Kroped first3=[{:.4},{:.4},{:.4}]",
                pos, q[0], q[1], q[2], k[0], k[1], k[2]);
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

        if self.attn_logit_softcap > 0.0 || self.sliding_window > 0 {
            // Manual attention loop: required for logit softcapping (Gemma2)
            // and/or sliding window masking (Gemma4). The fast
            // backend.attention_cached path doesn't support either.
            let cap = self.attn_logit_softcap;
            let num_queries_per_kv = self.num_heads / self.num_kv_heads;
            let max_seq_len = k_cache.shape()[1];

            let q_data = q_reshaped.as_f32()?;
            let k_data = k_cache.as_f32()?;
            let v_data = v_cache.as_f32()?;
            let out_data = attn_out.as_f32_mut()?;

            let k_head_stride = max_seq_len * kl;
            let v_head_stride = max_seq_len * vl;

            for head in 0..self.num_heads {
                let kv_head = head / num_queries_per_kv;
                let q_offset = head * kl;
                let q_vec = &q_data[q_offset..q_offset + kl];

                let mut scores = vec![0.0f32; kv_len];
                let k_base = kv_head * k_head_stride;
                let v_base = kv_head * v_head_stride;

                for (kv_pos, score) in scores.iter_mut().enumerate() {
                    if kv_pos > pos
                        || (self.sliding_window > 0 && pos - kv_pos > self.sliding_window)
                    {
                        *score = f32::NEG_INFINITY;
                        continue;
                    }
                    let k_offset = k_base + kv_pos * kl;
                    let k_vec = &k_data[k_offset..k_offset + kl];
                    let mut dot = 0.0f32;
                    for d in 0..kl {
                        dot += q_vec[d] * k_vec[d];
                    }
                    *score = dot * self.scale;
                    if cap > 0.0 {
                        *score = cap * (*score / cap).tanh();
                    }
                }

                // Softmax
                let max_score = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0.0f32;
                for s in &mut scores {
                    *s = (*s - max_score).exp();
                    sum += *s;
                }
                let inv_sum = 1.0 / sum;
                for s in &mut scores {
                    *s *= inv_sum;
                }

                // Weighted sum of values
                let out_offset = head * vl;
                let out_vec = &mut out_data[out_offset..out_offset + vl];
                out_vec.fill(0.0);
                for (kv_pos, &score_val) in scores.iter().enumerate() {
                    if score_val > 1e-8 {
                        let v_offset = v_base + kv_pos * vl;
                        let v_vec = &v_data[v_offset..v_offset + vl];
                        for d in 0..vl {
                            out_vec[d] += score_val * v_vec[d];
                        }
                    }
                }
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

        if _attndbg {
            let a = attn_out.as_f32()?;
            eprintln!("[ATTN] kqv head0=[{:.4},{:.4},{:.4}] head1=[{:.4},{:.4},{:.4}] head2=[{:.4},{:.4},{:.4}] nqpkv={}",
                a[0], a[1], a[2], a[vl], a[vl+1], a[vl+2], a[2*vl], a[2*vl+1], a[2*vl+2],
                self.num_heads / self.num_kv_heads);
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

        // Output projection
        let mut out = Tensor::zeros(vec![hidden_size], DType::F32);
        self.wo.forward(&attn_flat, &mut out, backend)?;

        Ok(out)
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

        // Per-head QK normalization
        if let Some(ref q_norm) = self.q_norm {
            let q_data = q_reshaped.as_f32()?.to_vec();
            let q_out = q_reshaped.as_f32_mut()?;
            let norm_w = q_norm.weight.as_f32()?;
            let norm_dim = norm_w.len();
            for h in 0..self.num_heads {
                let offset = h * kl;
                let head_slice = &q_data[offset..offset + kl];
                let ss: f32 = head_slice[..norm_dim].iter().map(|x| x * x).sum::<f32>()
                    / norm_dim as f32;
                let rms = (ss + q_norm.eps).sqrt();
                for d in 0..norm_dim.min(kl) {
                    q_out[offset + d] = head_slice[d] / rms * norm_w[d];
                }
            }
        }
        if let Some(ref k_norm) = self.k_norm {
            let k_data = k_reshaped.as_f32()?.to_vec();
            let k_out = k_reshaped.as_f32_mut()?;
            let norm_w = k_norm.weight.as_f32()?;
            let norm_dim = norm_w.len();
            for h in 0..self.num_kv_heads {
                let offset = h * kl;
                let head_slice = &k_data[offset..offset + kl];
                let ss: f32 = head_slice[..norm_dim].iter().map(|x| x * x).sum::<f32>()
                    / norm_dim as f32;
                let rms = (ss + k_norm.eps).sqrt();
                for d in 0..norm_dim.min(kl) {
                    k_out[offset + d] = head_slice[d] / rms * norm_w[d];
                }
            }
        }

        // RoPE
        if self.rope_dims > 0 && self.rope_dims < kl {
            let rope_offset = if self.rope_partial_at_end { kl - self.rope_dims } else { 0 };
            let q_data = q_reshaped.as_f32()?.to_vec();
            let k_data = k_reshaped.as_f32()?.to_vec();
            let mut q_rope = vec![0.0f32; self.num_heads * self.rope_dims];
            let mut k_rope = vec![0.0f32; self.num_kv_heads * self.rope_dims];
            for h in 0..self.num_heads {
                let src = h * kl + rope_offset;
                let dst = h * self.rope_dims;
                q_rope[dst..dst + self.rope_dims].copy_from_slice(&q_data[src..src + self.rope_dims]);
            }
            for h in 0..self.num_kv_heads {
                let src = h * kl + rope_offset;
                let dst = h * self.rope_dims;
                k_rope[dst..dst + self.rope_dims].copy_from_slice(&k_data[src..src + self.rope_dims]);
            }
            let mut q_rope_t = Tensor::from_f32(&q_rope, vec![self.num_heads, 1, self.rope_dims])?;
            let mut k_rope_t = Tensor::from_f32(&k_rope, vec![self.num_kv_heads, 1, self.rope_dims])?;
            backend.rope(&mut q_rope_t, &mut k_rope_t, pos, freq_base, freq_scale, self.use_neox_rope)?;
            let q_rope_out = q_rope_t.as_f32()?;
            let k_rope_out = k_rope_t.as_f32()?;
            let q_out = q_reshaped.as_f32_mut()?;
            let k_out = k_reshaped.as_f32_mut()?;
            for h in 0..self.num_heads {
                let dst = h * kl + rope_offset;
                let src = h * self.rope_dims;
                q_out[dst..dst + self.rope_dims].copy_from_slice(&q_rope_out[src..src + self.rope_dims]);
            }
            for h in 0..self.num_kv_heads {
                let dst = h * kl + rope_offset;
                let src = h * self.rope_dims;
                k_out[dst..dst + self.rope_dims].copy_from_slice(&k_rope_out[src..src + self.rope_dims]);
            }
        } else {
            backend.rope(&mut q_reshaped, &mut k_reshaped, pos, freq_base, freq_scale, self.use_neox_rope)?;
        }

        // Write K/V to TurboQuant cache (compressed)
        let k_data = k_reshaped.as_f32()?;
        let v_data = v_reshaped.as_f32()?;
        tq_cache.write_kv(layer_idx, k_data, v_data);

        // Compute attention via backend (allows GPU override)
        let q_data = q_reshaped.as_f32()?;
        let attn_flat = backend.attention_turboquant(
            q_data, tq_cache, layer_idx, self.num_heads, self.scale,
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
                    *g = 0.5 * x
                        * (1.0 + (0.797_884_6 * (x + 0.044715 * x * x * x)).tanh())
                        * u;
                }
            } else {
                crate::backend::cpu::simd::silu_mul_inplace(gate_data, up_data);
            }
        }

        self.w_down.forward(&gate, out, backend)?;

        Ok(())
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
        Self { w_up, w_down, hidden_size, intermediate_size, use_gelu }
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
                    *v = 0.5 * x
                        * (1.0 + (0.797_884_6 * (x + 0.044715 * x * x * x)).tanh());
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
            AttentionLayer::DeltaNet(_) | AttentionLayer::Mamba(_) => None,
        }
    }

    /// Get the dense FFN layer if this is not an MoE or NoGate layer
    pub fn ffn(&self) -> Option<&FeedForward> {
        match &self.ffn_layer {
            FfnLayer::Dense(ffn) => Some(ffn),
            FfnLayer::NoGate(_) | FfnLayer::Moe(_) | FfnLayer::Identity => None,
        }
    }

    /// Get the MoE layer if this is not a dense or NoGate FFN layer
    pub fn moe(&self) -> Option<&super::moe::MoeLayer> {
        match &self.ffn_layer {
            FfnLayer::Dense(_) | FfnLayer::NoGate(_) | FfnLayer::Identity => None,
            FfnLayer::Moe(moe) => Some(moe),
        }
    }

    /// Get the NoGate FFN layer if this is not a dense or MoE layer
    pub fn no_gate_ffn(&self) -> Option<&NoGateFeedForward> {
        match &self.ffn_layer {
            FfnLayer::Dense(_) | FfnLayer::Moe(_) | FfnLayer::Identity => None,
            FfnLayer::NoGate(ffn) => Some(ffn),
        }
    }

    /// Whether this is a recurrent (delta-net or Mamba) layer
    pub fn is_recurrent(&self) -> bool {
        matches!(
            &self.attn_layer,
            AttentionLayer::DeltaNet(_) | AttentionLayer::Mamba(_)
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

        let _subdbg = self.layer_idx == 0 && std::env::var("LLAMA_SUBDBG").is_ok();
        if _subdbg {
            let xd = x.as_f32()?;
            let xs = xd.len() - hidden_size;
            eprintln!("[SUB] layer_in  first3=[{:.4},{:.4},{:.4}] mid[1920..]=[{:.4},{:.4},{:.4}] last3=[{:.4},{:.4},{:.4}]",
                xd[xs], xd[xs + 1], xd[xs + 2],
                xd[xs + 1920], xd[xs + 1921], xd[xs + 1922],
                xd[xs + hidden_size - 3], xd[xs + hidden_size - 2], xd[xs + hidden_size - 1]);
            let n = norm_out.as_f32()?;
            let s = n.len() - hidden_size;
            eprintln!("[SUB] attn_norm first3=[{:.4},{:.4},{:.4}]", n[s], n[s + 1], n[s + 2]);
            // Raw attn_norm weight values.
            if let crate::model::layers::NormLayer::RMS(ref r) = self.attn_norm {
                let w = r.weight.as_f32()?;
                let m = w.len();
                eprintln!("[SUB] norm_wt   first3=[{:.4},{:.4},{:.4}] mid[1920..]=[{:.4},{:.4},{:.4}] last3=[{:.4},{:.4},{:.4}] len={}",
                    w[0], w[1], w[2], w[1920], w[1921], w[1922], w[m-3], w[m-2], w[m-1], m);
            }
        }

        let attn_out = match &self.attn_layer {
            AttentionLayer::FullAttention(attn) => {
                attn.forward(&norm_out, k_cache, v_cache, pos, freq_base, freq_scale, backend, skip_kv)?
            }
            AttentionLayer::DeltaNet(dn) => {
                let state = recurrent_state.ok_or_else(|| {
                    ModelError::ConfigError(
                        "DeltaNet layer requires recurrent state".into(),
                    )
                })?;
                match state {
                    super::deltanet::RecurrentLayerState::DeltaNet(ds) => {
                        dn.forward(&norm_out, ds, backend)?
                    }
                    _ => {
                        return Err(ModelError::ConfigError(
                            "Expected DeltaNet state for DeltaNet layer".into(),
                        ))
                    }
                }
            }
            AttentionLayer::Mamba(mb) => {
                let state = recurrent_state.ok_or_else(|| {
                    ModelError::ConfigError(
                        "Mamba layer requires recurrent state".into(),
                    )
                })?;
                match state {
                    super::deltanet::RecurrentLayerState::Mamba(ms) => {
                        mb.forward(&norm_out, ms, backend)?
                    }
                    _ => {
                        return Err(ModelError::ConfigError(
                            "Expected Mamba state for Mamba layer".into(),
                        ))
                    }
                }
            }
        };

        if _subdbg {
            let a = attn_out.as_f32()?;
            let s = a.len() - hidden_size;
            eprintln!("[SUB] attn_out  first3=[{:.4},{:.4},{:.4}]", a[s], a[s + 1], a[s + 2]);
        }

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
            if _subdbg {
                let a = h.as_f32()?;
                eprintln!("[SUB] wo_out     first3=[{:.4},{:.4},{:.4}]", a[0], a[1], a[2]);
            }
            if let Some(ref pan) = self.post_attn_norm {
                let mut normed = Tensor::zeros(vec![hidden_size], DType::F32);
                pan.forward(&h, &mut normed, backend)?;
                h = normed;
            }
            if _subdbg {
                let a = h.as_f32()?;
                eprintln!("[SUB] post_attn  first3=[{:.4},{:.4},{:.4}]", a[0], a[1], a[2]);
            }

            // Residual: h = x + (post_attn_normed) attn_out
            {
                let h_data = h.as_f32_mut()?;
                let x_slice = &x_data[x_start..x_start + hidden_size];
                for (a, &xv) in h_data.iter_mut().zip(x_slice.iter()) {
                    *a += xv;
                }
            }
            if _subdbg {
                let a = h.as_f32()?;
                eprintln!("[SUB] h_resid    first3=[{:.4},{:.4},{:.4}]", a[0], a[1], a[2]);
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
            if let (
                Some(inp_gate),
                Some(proj),
                Some(post_norm),
                Some(pl_input),
            ) = (
                &self.plie_inp_gate,
                &self.plie_proj,
                &self.plie_post_norm,
                per_layer_input,
            ) {
                Self::apply_plie(&mut ffn_out, inp_gate, proj, post_norm, pl_input, hidden_size, backend)?;
            }

            if _subdbg {
                let a = ffn_out.as_f32()?;
                eprintln!("[SUB] node_41    first3=[{:.4},{:.4},{:.4}]  lscale={:?}",
                    a[0], a[1], a[2], self.layer_output_scale);
            }

            // Gemma 4: per-layer output scaling (applied independently of PLIE)
            if let Some(scale) = self.layer_output_scale {
                let data = ffn_out.as_f32_mut()?;
                for v in data.iter_mut() {
                    *v *= scale;
                }
            }

            if _subdbg {
                let a = ffn_out.as_f32()?;
                eprintln!("[SUB] l_out      first3=[{:.4},{:.4},{:.4}]", a[0], a[1], a[2]);
            }

            Ok(ffn_out)
        }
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
            AttentionLayer::FullAttention(attn) => {
                attn.forward_turboquant(
                    &norm_out, tq_cache, self.layer_idx,
                    pos, freq_base, freq_scale, backend,
                )?
            }
            AttentionLayer::DeltaNet(dn) => {
                let state = recurrent_state.ok_or_else(|| {
                    ModelError::ConfigError("DeltaNet layer requires recurrent state".into())
                })?;
                match state {
                    super::deltanet::RecurrentLayerState::DeltaNet(ds) => {
                        dn.forward(&norm_out, ds, backend)?
                    }
                    _ => return Err(ModelError::ConfigError(
                        "Expected DeltaNet state for DeltaNet layer".into(),
                    )),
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
                    _ => return Err(ModelError::ConfigError(
                        "Expected Mamba state for Mamba layer".into(),
                    )),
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
            if let (
                Some(inp_gate),
                Some(proj),
                Some(post_norm),
                Some(pl_input),
            ) = (
                &self.plie_inp_gate,
                &self.plie_proj,
                &self.plie_post_norm,
                per_layer_input,
            ) {
                Self::apply_plie(&mut ffn_out, inp_gate, proj, post_norm, pl_input, hidden_size, backend)?;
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
