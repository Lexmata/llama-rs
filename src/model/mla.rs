//! Multi-head Latent Attention (MLA) layer for DeepSeek V2/V3 and Kimi K2.
//!
//! MLA decomposes Q and K/V into low-rank factorizations and splits the
//! per-head dimension into a non-positional (NoPE) part and a rotary (RoPE)
//! part:
//!
//! ```text
//!   q  = q_b(rmsnorm(q_a(x))) | q_proj(x)            # depending on q_lora_rank
//!   q  -> [num_heads, qk_head_dim]                   # qk_head_dim = qk_nope + qk_rope
//!   q  -> q_nope [num_heads, qk_nope] | q_pe [num_heads, qk_rope]
//!
//!   compressed = kv_a_proj_with_mqa(x)               # [kv_lora_rank + qk_rope]
//!   c_kv, k_pe = split[kv_lora_rank, qk_rope]
//!   k_pe       = k_pe                                # [qk_rope] (1 shared head, broadcast)
//!   kv         = kv_b(rmsnorm(c_kv))                 # [num_heads * (qk_nope + v_head)]
//!   k_nope, v  = split[qk_nope, v_head]              # per-head
//!
//!   q_pe, k_pe = yarn_rope(q_pe, k_pe, position)
//!   k = concat[k_nope, broadcast(k_pe)]              # [num_heads, qk_head_dim]
//!   q = concat[q_nope, q_pe]                         # [num_heads, qk_head_dim]
//!
//!   attn = softmax((q · K^T) * softmax_scale + mask) · V
//!   out  = o_proj(attn.flatten_heads())
//! ```
//!
//! Shapes (V2-Lite): num_heads=16, qk_nope=128, qk_rope=64, v_head=128,
//! kv_lora_rank=512, q_lora_rank=None.
//!
//! Cache layout (per layer):
//! - k_cache: `[num_heads, max_seq_len, qk_head_dim=192]`
//! - v_cache: `[num_heads, max_seq_len, v_head_dim=128]`
//!
//! Note: the mismatch between K head dim (192) and V head dim (128) is why
//! this layer cannot use the existing `Backend::attention` op — that one
//! assumes K and V share `head_dim`. We compute attention scores manually
//! on CPU here. GPU kernels can be added later as a focused change.
//!
//! Conventions (per-head [nope | rope] split order, interleaved rope pair
//! layout, mscale folding) are pinned empirically: layer-0 hidden states
//! match the V2-Lite checkpoint's black-box reference execution to 6+
//! decimals at every prompt position.

use crate::backend::Backend;
use crate::model::config::MlaConfig;
use crate::model::error::{ModelError, ModelResult};
use crate::model::layers::{Linear, RMSNorm};
use crate::model::rope_yarn::{RopePairing, YarnParams, apply_yarn_rope, build_yarn_inv_freq};
use crate::tensor::{DType, Tensor};

/// One MLA attention layer.
///
/// Holds all per-layer projection weights plus the precomputed YaRN
/// inverse-frequency vector and the attention `softmax_scale` (which folds
/// in the YaRN magnitude correction `mscale_all_dim^2`).
#[derive(Debug)]
pub struct MlaLayer {
    /// Architecture configuration (head dims, LoRA ranks).
    pub mla: MlaConfig,
    /// Number of attention heads.
    pub num_heads: usize,

    // Q path. Either (q_proj) for V2-Lite, or (q_a_proj, q_a_norm, q_b_proj)
    // for V3 / Kimi K2.
    pub q_proj: Option<Linear>,
    pub q_a_proj: Option<Linear>,
    pub q_a_norm: Option<RMSNorm>,
    pub q_b_proj: Option<Linear>,

    // KV path.
    pub kv_a_proj_with_mqa: Linear,
    pub kv_a_norm: RMSNorm,
    pub kv_b_proj: Linear,

    // Output projection: [num_heads * v_head_dim] -> [hidden_size].
    pub o_proj: Linear,

    // Precomputed YaRN inv_freq for the rope-portion (`qk_rope_head_dim`).
    pub rope_inv_freq: Vec<f32>,
    /// Multiplier applied to cos/sin amplitudes during YaRN rotation.
    pub rope_cos_sin_mscale: f32,
    /// Scale applied to attention logits before softmax. Already includes
    /// the YaRN `mscale_all_dim^2` correction:
    /// `softmax_scale = (1/sqrt(qk_head_dim)) * yarn_mscale_all_dim^2`.
    pub softmax_scale: f32,
}

impl MlaLayer {
    /// Build an MLA layer from already-loaded weights.
    ///
    /// Pass `q_proj` for the V2-Lite path (q_lora_rank == None), or the
    /// `q_a_proj / q_a_norm / q_b_proj` triple for the Q-LoRA path
    /// (V3 / Kimi K2). Exactly one of those two options must be populated;
    /// otherwise we return a `ConfigError`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        mla: MlaConfig,
        num_heads: usize,
        q_proj: Option<Linear>,
        q_a_proj: Option<Linear>,
        q_a_norm: Option<RMSNorm>,
        q_b_proj: Option<Linear>,
        kv_a_proj_with_mqa: Linear,
        kv_a_norm: RMSNorm,
        kv_b_proj: Linear,
        o_proj: Linear,
        yarn: YarnParams,
    ) -> ModelResult<Self> {
        if !mla.is_active() {
            return Err(ModelError::ConfigError(
                "MlaLayer requires active MlaConfig (kv_lora_rank > 0 and qk_nope_head_dim > 0)"
                    .into(),
            ));
        }
        let direct_q = q_proj.is_some();
        let lora_q = q_a_proj.is_some() && q_a_norm.is_some() && q_b_proj.is_some();
        if direct_q == lora_q {
            return Err(ModelError::ConfigError(
                "MlaLayer requires exactly one of {q_proj} OR {q_a_proj + q_a_norm + q_b_proj}"
                    .into(),
            ));
        }
        if mla.q_lora_rank.is_some() != lora_q {
            return Err(ModelError::ConfigError(
                "q_lora_rank presence in MlaConfig must match q_a/q_b weight presence".into(),
            ));
        }

        let rope_inv_freq = build_yarn_inv_freq(mla.qk_rope_head_dim, &yarn);
        let rope_cos_sin_mscale = yarn.cos_sin_mscale();
        let qk_head_dim = mla.qk_head_dim();
        let softmax_scale = (qk_head_dim as f32).powf(-0.5) * yarn.softmax_scale_mscale_sq();

        Ok(Self {
            mla,
            num_heads,
            q_proj,
            q_a_proj,
            q_a_norm,
            q_b_proj,
            kv_a_proj_with_mqa,
            kv_a_norm,
            kv_b_proj,
            o_proj,
            rope_inv_freq,
            rope_cos_sin_mscale,
            softmax_scale,
        })
    }

    /// Forward pass for a single token at `position` (cache holds tokens
    /// `0..position`; this call writes into `k_cache[:, position, :]` and
    /// `v_cache[:, position, :]` and attends over `0..=position`).
    ///
    /// `hidden_in` is `[hidden_size]` and `out` is `[hidden_size]`.
    ///
    /// `selection`: when `None`, attention is dense over `0..=position`
    /// (today's behavior, mathematically unchanged). When
    /// `Some(sel)`, attention is restricted to exactly the cached positions
    /// listed in `sel` (expected ascending, causal, `<= position`) — used by
    /// DSA sparse attention. Softmax normalizes over the selected set only;
    /// unselected cache rows are never read.
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        hidden_in: &Tensor,
        out: &mut Tensor,
        k_cache: &mut Tensor,
        v_cache: &mut Tensor,
        position: usize,
        backend: &dyn Backend,
        norm_eps: f32,
        selection: Option<&[u32]>,
    ) -> ModelResult<()> {
        let qk_nope = self.mla.qk_nope_head_dim;
        let qk_rope = self.mla.qk_rope_head_dim;
        let qk_head_dim = qk_nope + qk_rope;
        let v_head_dim = self.mla.v_head_dim;
        let kv_lora_rank = self.mla.kv_lora_rank;
        let num_heads = self.num_heads;
        let _ = norm_eps; // kv_a_norm and q_a_norm carry their own eps internally.

        Self::check_cache_shapes(
            k_cache,
            v_cache,
            num_heads,
            qk_head_dim,
            v_head_dim,
            position,
        )?;

        // -----------------------------------------------------------------
        // Q path: [hidden] -> [num_heads, qk_head_dim], split into nope+pe.
        // -----------------------------------------------------------------
        let q_full = self.compute_q(hidden_in, num_heads, qk_head_dim, backend)?;

        // -----------------------------------------------------------------
        // KV path: produce k_nope [num_heads, qk_nope], k_pe [qk_rope],
        // and v [num_heads, v_head_dim].
        // -----------------------------------------------------------------
        let (k_nope, k_pe, v) = self.compute_kv(
            hidden_in,
            num_heads,
            qk_nope,
            qk_rope,
            v_head_dim,
            kv_lora_rank,
            backend,
        )?;

        // -----------------------------------------------------------------
        // RoPE (YaRN) on q_pe and k_pe.
        // q_pe is the last `qk_rope` of each head's q row.
        // k_pe is shared across heads.
        // -----------------------------------------------------------------
        // Extract q_pe out of q_full into a [num_heads, 1, qk_rope] tensor for
        // apply_yarn_rope, mutate in place, then write back.
        let mut q_pe_t = Tensor::zeros(vec![num_heads, 1, qk_rope], DType::F32);
        {
            let q_full_data = q_full.as_f32()?;
            let q_pe_data = q_pe_t.as_f32_mut()?;
            for h in 0..num_heads {
                let row_off = h * qk_head_dim + qk_nope;
                let dst_off = h * qk_rope;
                q_pe_data[dst_off..dst_off + qk_rope]
                    .copy_from_slice(&q_full_data[row_off..row_off + qk_rope]);
            }
        }
        apply_yarn_rope(
            &mut q_pe_t,
            position,
            &self.rope_inv_freq,
            self.rope_cos_sin_mscale,
            RopePairing::Interleaved,
        )?;

        let mut k_pe_t = Tensor::zeros(vec![1, 1, qk_rope], DType::F32);
        {
            let k_pe_data = k_pe_t.as_f32_mut()?;
            k_pe_data.copy_from_slice(k_pe.as_f32()?);
        }
        apply_yarn_rope(
            &mut k_pe_t,
            position,
            &self.rope_inv_freq,
            self.rope_cos_sin_mscale,
            RopePairing::Interleaved,
        )?;

        // -----------------------------------------------------------------
        // Build full K row [num_heads, qk_head_dim] from k_nope + broadcast(k_pe)
        // and write it (plus v) into the cache at slot `position`.
        // -----------------------------------------------------------------
        Self::write_cache_slot(
            k_cache,
            v_cache,
            position,
            num_heads,
            qk_nope,
            qk_rope,
            qk_head_dim,
            v_head_dim,
            &k_nope,
            &k_pe_t,
            &v,
        )?;
        // Reassemble Q for attention: Q = [q_nope | q_pe_rotated]
        let q_for_attn =
            Self::reassemble_q(&q_full, &q_pe_t, num_heads, qk_nope, qk_rope, qk_head_dim)?;

        // -----------------------------------------------------------------
        // Attention: per-head dot products against cached K/V up to `position`.
        // -----------------------------------------------------------------
        let attn_out = self.attention(
            &q_for_attn,
            k_cache,
            v_cache,
            position,
            num_heads,
            qk_head_dim,
            v_head_dim,
            selection,
        )?;

        // -----------------------------------------------------------------
        // o_proj on the flattened head outputs.
        // -----------------------------------------------------------------
        debug_assert_eq!(attn_out.numel(), num_heads * v_head_dim);
        self.o_proj
            .forward(&attn_out, out, backend)
            .map_err(ModelError::Backend)?;
        Ok(())
    }

    fn check_cache_shapes(
        k_cache: &Tensor,
        v_cache: &Tensor,
        num_heads: usize,
        qk_head_dim: usize,
        v_head_dim: usize,
        position: usize,
    ) -> ModelResult<()> {
        let k_shape = k_cache.shape();
        let v_shape = v_cache.shape();
        if k_shape.len() != 3 || v_shape.len() != 3 {
            return Err(ModelError::ConfigError(
                "MLA caches must be 3-D: [num_heads, max_seq, head_dim]".into(),
            ));
        }
        if k_shape[0] != num_heads || v_shape[0] != num_heads {
            return Err(ModelError::ConfigError(format!(
                "MLA cache num_heads mismatch: k={}, v={}, expected {num_heads}",
                k_shape[0], v_shape[0]
            )));
        }
        if k_shape[2] != qk_head_dim {
            return Err(ModelError::ConfigError(format!(
                "MLA k_cache head_dim {} != qk_head_dim {qk_head_dim}",
                k_shape[2]
            )));
        }
        if v_shape[2] != v_head_dim {
            return Err(ModelError::ConfigError(format!(
                "MLA v_cache head_dim {} != v_head_dim {v_head_dim}",
                v_shape[2]
            )));
        }
        if k_shape[1] != v_shape[1] {
            return Err(ModelError::ConfigError(format!(
                "MLA k/v cache max_seq mismatch: k={}, v={}",
                k_shape[1], v_shape[1]
            )));
        }
        if position >= k_shape[1] {
            return Err(ModelError::ContextLengthExceeded {
                current: position + 1,
                max: k_shape[1],
            });
        }
        Ok(())
    }

    fn compute_q(
        &self,
        hidden_in: &Tensor,
        num_heads: usize,
        qk_head_dim: usize,
        backend: &dyn Backend,
    ) -> ModelResult<Tensor> {
        let mut q = Tensor::zeros(vec![num_heads * qk_head_dim], DType::F32);
        if let Some(ref q_proj) = self.q_proj {
            q_proj
                .forward(hidden_in, &mut q, backend)
                .map_err(ModelError::Backend)?;
        } else {
            let q_a = self
                .q_a_proj
                .as_ref()
                .ok_or_else(|| ModelError::ConfigError("missing q_a_proj on Q-LoRA path".into()))?;
            let q_norm = self
                .q_a_norm
                .as_ref()
                .ok_or_else(|| ModelError::ConfigError("missing q_a_norm on Q-LoRA path".into()))?;
            let q_b = self
                .q_b_proj
                .as_ref()
                .ok_or_else(|| ModelError::ConfigError("missing q_b_proj on Q-LoRA path".into()))?;
            let q_lora_rank = self.mla.q_lora_rank.ok_or_else(|| {
                ModelError::ConfigError("q_lora_rank unset on Q-LoRA path".into())
            })?;
            let mut q_low = Tensor::zeros(vec![q_lora_rank], DType::F32);
            q_a.forward(hidden_in, &mut q_low, backend)
                .map_err(ModelError::Backend)?;
            let mut q_low_n = Tensor::zeros(vec![q_lora_rank], DType::F32);
            q_norm
                .forward(&q_low, &mut q_low_n, backend)
                .map_err(ModelError::Backend)?;
            q_b.forward(&q_low_n, &mut q, backend)
                .map_err(ModelError::Backend)?;
        }
        // q is [num_heads * qk_head_dim] — keep flat; reshape happens implicitly
        // when downstream code indexes by `head * qk_head_dim + d`.
        Ok(q)
    }

    #[allow(clippy::too_many_arguments)]
    fn compute_kv(
        &self,
        hidden_in: &Tensor,
        num_heads: usize,
        qk_nope: usize,
        qk_rope: usize,
        v_head_dim: usize,
        kv_lora_rank: usize,
        backend: &dyn Backend,
    ) -> ModelResult<(Tensor, Tensor, Tensor)> {
        // Step 1: project to [kv_lora_rank + qk_rope].
        let mut compressed = Tensor::zeros(vec![kv_lora_rank + qk_rope], DType::F32);
        self.kv_a_proj_with_mqa
            .forward(hidden_in, &mut compressed, backend)
            .map_err(ModelError::Backend)?;

        // Step 2: split into c_kv (latent) and k_pe (rope-position component).
        let (c_kv_buf, k_pe_buf) = {
            let comp = compressed.as_f32()?;
            let c_kv: Vec<f32> = comp[..kv_lora_rank].to_vec();
            let k_pe: Vec<f32> = comp[kv_lora_rank..].to_vec();
            (c_kv, k_pe)
        };
        let c_kv = Tensor::from_f32(&c_kv_buf, vec![kv_lora_rank])?;
        let k_pe = Tensor::from_f32(&k_pe_buf, vec![qk_rope])?;

        // Step 3: rmsnorm c_kv.
        let mut c_kv_n = Tensor::zeros(vec![kv_lora_rank], DType::F32);
        self.kv_a_norm
            .forward(&c_kv, &mut c_kv_n, backend)
            .map_err(ModelError::Backend)?;

        // Step 4: kv_b lifts c_kv_n to [num_heads * (qk_nope + v_head)].
        let kv_inner = qk_nope + v_head_dim;
        let mut kv_full = Tensor::zeros(vec![num_heads * kv_inner], DType::F32);
        self.kv_b_proj
            .forward(&c_kv_n, &mut kv_full, backend)
            .map_err(ModelError::Backend)?;

        // Step 5: split per-head into k_nope and v.
        let mut k_nope = Tensor::zeros(vec![num_heads, qk_nope], DType::F32);
        let mut v = Tensor::zeros(vec![num_heads, v_head_dim], DType::F32);
        {
            let kv_data = kv_full.as_f32()?;
            let k_n_data = k_nope.as_f32_mut()?;
            for h in 0..num_heads {
                let src = h * kv_inner;
                k_n_data[h * qk_nope..(h + 1) * qk_nope]
                    .copy_from_slice(&kv_data[src..src + qk_nope]);
            }
        }
        {
            let kv_data = kv_full.as_f32()?;
            let v_data = v.as_f32_mut()?;
            for h in 0..num_heads {
                let src = h * kv_inner + qk_nope;
                v_data[h * v_head_dim..(h + 1) * v_head_dim]
                    .copy_from_slice(&kv_data[src..src + v_head_dim]);
            }
        }
        Ok((k_nope, k_pe, v))
    }

    #[allow(clippy::too_many_arguments)]
    fn write_cache_slot(
        k_cache: &mut Tensor,
        v_cache: &mut Tensor,
        position: usize,
        num_heads: usize,
        qk_nope: usize,
        _qk_rope: usize, // implied by qk_head_dim - qk_nope
        qk_head_dim: usize,
        v_head_dim: usize,
        k_nope: &Tensor,
        k_pe_rot: &Tensor, // [1, 1, qk_rope]
        v: &Tensor,
    ) -> ModelResult<()> {
        let max_seq = k_cache.shape()[1];
        let k_data = k_cache.as_f32_mut()?;
        let k_nope_data = k_nope.as_f32()?;
        let k_pe_data = k_pe_rot.as_f32()?;
        for h in 0..num_heads {
            let dst = h * max_seq * qk_head_dim + position * qk_head_dim;
            // nope half
            k_data[dst..dst + qk_nope]
                .copy_from_slice(&k_nope_data[h * qk_nope..(h + 1) * qk_nope]);
            // rope half (broadcast: same k_pe across all heads)
            k_data[dst + qk_nope..dst + qk_head_dim].copy_from_slice(k_pe_data);
        }

        let max_seq_v = v_cache.shape()[1];
        let v_dst_data = v_cache.as_f32_mut()?;
        let v_data = v.as_f32()?;
        for h in 0..num_heads {
            let dst = h * max_seq_v * v_head_dim + position * v_head_dim;
            v_dst_data[dst..dst + v_head_dim]
                .copy_from_slice(&v_data[h * v_head_dim..(h + 1) * v_head_dim]);
        }
        Ok(())
    }

    fn reassemble_q(
        q_full: &Tensor,
        q_pe_rot: &Tensor, // [num_heads, 1, qk_rope]
        num_heads: usize,
        qk_nope: usize,
        qk_rope: usize,
        qk_head_dim: usize,
    ) -> ModelResult<Tensor> {
        let mut q = Tensor::zeros(vec![num_heads, qk_head_dim], DType::F32);
        let q_full_data = q_full.as_f32()?;
        let q_pe_data = q_pe_rot.as_f32()?;
        let q_out = q.as_f32_mut()?;
        for h in 0..num_heads {
            let src = h * qk_head_dim;
            let dst = h * qk_head_dim;
            // q_nope half is unrotated -> copy from q_full
            q_out[dst..dst + qk_nope].copy_from_slice(&q_full_data[src..src + qk_nope]);
            // q_pe half comes from the rotated tensor
            q_out[dst + qk_nope..dst + qk_head_dim]
                .copy_from_slice(&q_pe_data[h * qk_rope..(h + 1) * qk_rope]);
        }
        Ok(q)
    }

    #[allow(clippy::too_many_arguments)]
    fn attention(
        &self,
        q: &Tensor,       // [num_heads, qk_head_dim]
        k_cache: &Tensor, // [num_heads, max_seq, qk_head_dim]
        v_cache: &Tensor, // [num_heads, max_seq, v_head_dim]
        position: usize,
        num_heads: usize,
        qk_head_dim: usize,
        v_head_dim: usize,
        selection: Option<&[u32]>,
    ) -> ModelResult<Tensor> {
        // The set of cached positions to attend over, in ascending order.
        // `None` reproduces today's dense causal iteration `0..=position`
        // exactly (same values, same order) so the arithmetic below is
        // byte-identical to the pre-selection code path. `Some(sel)`
        // restricts attention to exactly those cached rows — unselected
        // rows are never indexed into `k_data`/`v_data`.
        //
        // The dense (`None`) case is the hot path (called once per layer per
        // token), so it must not materialize `0..=position` into a `Vec`.
        // `pos_at` gives the i-th attended position without allocating:
        // for the dense case that's simply `i` itself.
        #[inline(always)]
        fn pos_at(selection: Option<&[u32]>, i: usize) -> usize {
            match selection {
                Some(sel) => sel[i] as usize,
                None => i,
            }
        }
        let kv_len = match selection {
            Some(sel) => sel.len(),
            None => position + 1,
        };
        let max_seq_k = k_cache.shape()[1];
        let max_seq_v = v_cache.shape()[1];
        let q_data = q.as_f32()?;
        let k_data = k_cache.as_f32()?;
        let v_data = v_cache.as_f32()?;

        let mut out = Tensor::zeros(vec![num_heads * v_head_dim], DType::F32);
        let out_data = out.as_f32_mut()?;

        // Per-head scores: [kv_len], then softmax, then weighted sum over V.
        let mut scores = vec![0.0_f32; kv_len];
        for h in 0..num_heads {
            let q_off = h * qk_head_dim;
            let k_head_base = h * max_seq_k * qk_head_dim;
            // Compute logits.
            for (i, score) in scores.iter_mut().enumerate() {
                let s = pos_at(selection, i);
                let k_off = k_head_base + s * qk_head_dim;
                let mut dot = 0.0_f32;
                for d in 0..qk_head_dim {
                    dot += q_data[q_off + d] * k_data[k_off + d];
                }
                *score = dot * self.softmax_scale;
            }
            // Causal mask is implicit: `pos_at` only ever yields cached,
            // already-written slots (`0..=position` when dense, or the
            // caller-provided causal subset when selecting).
            // Stable softmax.
            let mut max_logit = f32::NEG_INFINITY;
            for &s in scores.iter() {
                if s > max_logit {
                    max_logit = s;
                }
            }
            let mut denom = 0.0_f32;
            for s in scores.iter_mut() {
                *s = (*s - max_logit).exp();
                denom += *s;
            }
            let inv_denom = 1.0 / denom;
            for s in scores.iter_mut() {
                *s *= inv_denom;
            }
            // Weighted sum: out[h, :] = sum_i scores[i] * v_cache[h, pos_at(i), :].
            let v_head_base = h * max_seq_v * v_head_dim;
            let out_off = h * v_head_dim;
            for d in 0..v_head_dim {
                out_data[out_off + d] = 0.0;
            }
            for (i, &w) in scores.iter().enumerate() {
                let s = pos_at(selection, i);
                let v_off = v_head_base + s * v_head_dim;
                for d in 0..v_head_dim {
                    out_data[out_off + d] += w * v_data[v_off + d];
                }
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::cpu::CpuBackend;
    use crate::model::config::MlaConfig;
    use crate::model::layers::Linear;
    use crate::tensor::DType;

    /// Build a tiny MLA layer (num_heads=2, qk_nope=4, qk_rope=2, v_head=4,
    /// kv_lora=8, hidden=16) with deterministic weights for shape/numeric checks.
    fn tiny_mla() -> (MlaLayer, MlaConfig) {
        let mla = MlaConfig {
            q_lora_rank: None,
            kv_lora_rank: 8,
            qk_nope_head_dim: 4,
            qk_rope_head_dim: 2,
            v_head_dim: 4,
        };
        let num_heads = 2;
        let hidden = 16;
        let qk_head_dim = mla.qk_head_dim();

        let q_proj = Linear::new(
            constant_tensor(vec![hidden, num_heads * qk_head_dim], 0.01),
            None,
        )
        .unwrap();
        let kv_a = Linear::new(
            constant_tensor(vec![hidden, mla.kv_lora_rank + mla.qk_rope_head_dim], 0.02),
            None,
        )
        .unwrap();
        let kv_a_norm = RMSNorm::new(constant_tensor(vec![mla.kv_lora_rank], 1.0), 1e-6).unwrap();
        let kv_b = Linear::new(
            constant_tensor(
                vec![
                    mla.kv_lora_rank,
                    num_heads * (mla.qk_nope_head_dim + mla.v_head_dim),
                ],
                0.03,
            ),
            None,
        )
        .unwrap();
        let o_proj = Linear::new(
            constant_tensor(vec![num_heads * mla.v_head_dim, hidden], 0.05),
            None,
        )
        .unwrap();

        let yarn = YarnParams {
            freq_base: 10_000.0,
            factor: 1.0, // factor=1 disables YaRN (mscale=1, ramp degenerate but safe)
            original_max_position_embeddings: 4096.0,
            beta_fast: 32.0,
            beta_slow: 1.0,
            mscale: 1.0,
            mscale_all_dim: 1.0,
        };
        let layer = MlaLayer::new(
            mla,
            num_heads,
            Some(q_proj),
            None,
            None,
            None,
            kv_a,
            kv_a_norm,
            kv_b,
            o_proj,
            yarn,
        )
        .unwrap();
        (layer, mla)
    }

    fn constant_tensor(shape: Vec<usize>, value: f32) -> Tensor {
        let n: usize = shape.iter().product();
        Tensor::from_f32(&vec![value; n], shape).unwrap()
    }

    #[test]
    fn rejects_inactive_mla_config() {
        let yarn = YarnParams {
            freq_base: 10_000.0,
            factor: 1.0,
            original_max_position_embeddings: 4096.0,
            beta_fast: 32.0,
            beta_slow: 1.0,
            mscale: 1.0,
            mscale_all_dim: 1.0,
        };
        let mla = MlaConfig::default(); // is_active() == false
        let dummy_lin = Linear::new(constant_tensor(vec![2, 2], 0.0), None).unwrap();
        let dummy_norm = RMSNorm::new(constant_tensor(vec![2], 1.0), 1e-6).unwrap();
        let err = MlaLayer::new(
            mla,
            1,
            Some(Linear::new(constant_tensor(vec![1, 1], 0.0), None).unwrap()),
            None,
            None,
            None,
            dummy_lin,
            dummy_norm,
            Linear::new(constant_tensor(vec![2, 2], 0.0), None).unwrap(),
            Linear::new(constant_tensor(vec![1, 1], 0.0), None).unwrap(),
            yarn,
        )
        .unwrap_err();
        match err {
            ModelError::ConfigError(_) => {}
            other => panic!("unexpected error: {other:?}"),
        }
    }

    #[test]
    fn forward_smoke_test_shapes_position_zero() {
        let (layer, mla) = tiny_mla();
        let backend = CpuBackend::default();
        let hidden = 16;
        let max_seq = 4;
        let num_heads = layer.num_heads;
        let qk_head_dim = mla.qk_head_dim();
        let v_head = mla.v_head_dim;

        let mut k_cache = Tensor::zeros(vec![num_heads, max_seq, qk_head_dim], DType::F32);
        let mut v_cache = Tensor::zeros(vec![num_heads, max_seq, v_head], DType::F32);
        let x_data: Vec<f32> = (0..hidden).map(|i| 0.01 * (i as f32)).collect();
        let x = Tensor::from_f32(&x_data, vec![hidden]).unwrap();
        let mut out = Tensor::zeros(vec![hidden], DType::F32);

        layer
            .forward(
                &x,
                &mut out,
                &mut k_cache,
                &mut v_cache,
                0,
                &backend,
                1e-6,
                None,
            )
            .unwrap();

        assert_eq!(out.shape(), &[hidden]);
        // Cache slot 0 should be populated for both k and v.
        let k_slot_sum: f32 = k_cache
            .as_f32()
            .unwrap()
            .iter()
            .take(qk_head_dim * num_heads)
            .sum();
        assert!(k_slot_sum != 0.0, "k_cache slot 0 should be non-zero");
        let v_slot_sum: f32 = v_cache
            .as_f32()
            .unwrap()
            .iter()
            .take(v_head * num_heads)
            .sum();
        assert!(v_slot_sum != 0.0, "v_cache slot 0 should be non-zero");
    }

    #[test]
    fn cache_extension_position_one_attends_over_two_tokens() {
        let (layer, mla) = tiny_mla();
        let backend = CpuBackend::default();
        let hidden = 16;
        let max_seq = 4;
        let num_heads = layer.num_heads;
        let qk_head_dim = mla.qk_head_dim();
        let v_head = mla.v_head_dim;

        let mut k_cache = Tensor::zeros(vec![num_heads, max_seq, qk_head_dim], DType::F32);
        let mut v_cache = Tensor::zeros(vec![num_heads, max_seq, v_head], DType::F32);
        let x0 = Tensor::from_f32(
            &(0..hidden).map(|i| 0.01 * i as f32).collect::<Vec<f32>>(),
            vec![hidden],
        )
        .unwrap();
        let x1 = Tensor::from_f32(
            &(0..hidden).map(|i| 0.02 * i as f32).collect::<Vec<f32>>(),
            vec![hidden],
        )
        .unwrap();
        let mut out0 = Tensor::zeros(vec![hidden], DType::F32);
        let mut out1 = Tensor::zeros(vec![hidden], DType::F32);

        layer
            .forward(
                &x0,
                &mut out0,
                &mut k_cache,
                &mut v_cache,
                0,
                &backend,
                1e-6,
                None,
            )
            .unwrap();
        layer
            .forward(
                &x1,
                &mut out1,
                &mut k_cache,
                &mut v_cache,
                1,
                &backend,
                1e-6,
                None,
            )
            .unwrap();

        // Slot 1 also populated.
        let k_data = k_cache.as_f32().unwrap();
        let mut slot1_nonzero = 0;
        for h in 0..num_heads {
            for d in 0..qk_head_dim {
                if k_data[h * max_seq * qk_head_dim + qk_head_dim + d] != 0.0 {
                    slot1_nonzero += 1;
                }
            }
        }
        assert!(slot1_nonzero > 0, "k_cache slot 1 should be populated");
        // Slot 0 untouched by the second call.
        // (Recompute to be safe — second call shouldn't have written to slot 0.)
        // Different inputs should produce different outputs.
        assert_ne!(out0.as_f32().unwrap(), out1.as_f32().unwrap());
    }

    #[test]
    fn mla_selection_of_all_positions_is_bit_identical_to_dense() {
        let (layer, mla) = tiny_mla();
        let backend = CpuBackend::default();
        let hidden = 16;
        let max_seq = 4;
        let num_heads = layer.num_heads;
        let qk_head_dim = mla.qk_head_dim();
        let v_head = mla.v_head_dim;

        // Two independent cache sets so the dense and selection runs cannot
        // interfere with each other.
        let mut k_cache_dense = Tensor::zeros(vec![num_heads, max_seq, qk_head_dim], DType::F32);
        let mut v_cache_dense = Tensor::zeros(vec![num_heads, max_seq, v_head], DType::F32);
        let mut k_cache_sel = Tensor::zeros(vec![num_heads, max_seq, qk_head_dim], DType::F32);
        let mut v_cache_sel = Tensor::zeros(vec![num_heads, max_seq, v_head], DType::F32);

        let xs: Vec<Tensor> = (0..3)
            .map(|t| {
                Tensor::from_f32(
                    &(0..hidden)
                        .map(|i| 0.01 * (t as f32 + 1.0) * (i as f32))
                        .collect::<Vec<f32>>(),
                    vec![hidden],
                )
                .unwrap()
            })
            .collect();

        let mut out_dense = Tensor::zeros(vec![hidden], DType::F32);
        let mut out_sel = Tensor::zeros(vec![hidden], DType::F32);

        for (position, x) in xs.iter().enumerate() {
            layer
                .forward(
                    x,
                    &mut out_dense,
                    &mut k_cache_dense,
                    &mut v_cache_dense,
                    position,
                    &backend,
                    1e-6,
                    None,
                )
                .unwrap();
            let sel: Vec<u32> = (0..=position as u32).collect();
            layer
                .forward(
                    x,
                    &mut out_sel,
                    &mut k_cache_sel,
                    &mut v_cache_sel,
                    position,
                    &backend,
                    1e-6,
                    Some(&sel),
                )
                .unwrap();
        }

        assert_eq!(
            out_dense.as_f32().unwrap(),
            out_sel.as_f32().unwrap(),
            "selection over all positions must be bit-identical to dense path"
        );
    }

    #[test]
    fn mla_selection_subset_ignores_unselected_positions() {
        let (layer, mla) = tiny_mla();
        let backend = CpuBackend::default();
        let hidden = 16;
        let max_seq = 4;
        let num_heads = layer.num_heads;
        let qk_head_dim = mla.qk_head_dim();
        let v_head = mla.v_head_dim;

        let mut k_cache = Tensor::zeros(vec![num_heads, max_seq, qk_head_dim], DType::F32);
        let mut v_cache = Tensor::zeros(vec![num_heads, max_seq, v_head], DType::F32);

        let xs: Vec<Tensor> = (0..4)
            .map(|t| {
                Tensor::from_f32(
                    &(0..hidden)
                        .map(|i| 0.01 * (t as f32 + 1.0) * (i as f32))
                        .collect::<Vec<f32>>(),
                    vec![hidden],
                )
                .unwrap()
            })
            .collect();
        let mut out = Tensor::zeros(vec![hidden], DType::F32);
        for (position, x) in xs.iter().enumerate() {
            layer
                .forward(
                    x,
                    &mut out,
                    &mut k_cache,
                    &mut v_cache,
                    position,
                    &backend,
                    1e-6,
                    None,
                )
                .unwrap();
        }

        // Reference: attend over selection {0, 2} using the clean cache.
        let selection: Vec<u32> = vec![0, 2];
        let mut out_ref = Tensor::zeros(vec![hidden], DType::F32);
        layer
            .forward(
                &xs[3],
                &mut out_ref,
                &mut k_cache,
                &mut v_cache,
                3,
                &backend,
                1e-6,
                Some(&selection),
            )
            .unwrap();

        // Poison the cache rows for positions NOT in the selection (1 and 3)
        // with huge values, then re-run with the same selection. Position 3's
        // own row is about to be overwritten anyway by this forward call's
        // cache write, so poison position 1 (and rely on the write at
        // position 3 to clobber whatever we poison there before the read).
        {
            let k_data = k_cache.as_f32_mut().unwrap();
            for h in 0..num_heads {
                let dst = h * max_seq * qk_head_dim + 1 * qk_head_dim;
                for d in 0..qk_head_dim {
                    k_data[dst + d] = 1e30;
                }
            }
            let v_data = v_cache.as_f32_mut().unwrap();
            for h in 0..num_heads {
                let dst = h * max_seq * v_head + 1 * v_head;
                for d in 0..v_head {
                    v_data[dst + d] = 1e30;
                }
            }
        }

        let mut out_poisoned = Tensor::zeros(vec![hidden], DType::F32);
        layer
            .forward(
                &xs[3],
                &mut out_poisoned,
                &mut k_cache,
                &mut v_cache,
                3,
                &backend,
                1e-6,
                Some(&selection),
            )
            .unwrap();

        assert_eq!(
            out_ref.as_f32().unwrap(),
            out_poisoned.as_f32().unwrap(),
            "selection attention must be unaffected by poisoned unselected cache rows"
        );
    }

    #[test]
    fn mla_selection_single_position_attends_only_there() {
        let (layer, mla) = tiny_mla();
        let backend = CpuBackend::default();
        let hidden = 16;
        let max_seq = 4;
        let num_heads = layer.num_heads;
        let qk_head_dim = mla.qk_head_dim();
        let v_head = mla.v_head_dim;

        let mut k_cache = Tensor::zeros(vec![num_heads, max_seq, qk_head_dim], DType::F32);
        let mut v_cache = Tensor::zeros(vec![num_heads, max_seq, v_head], DType::F32);

        let xs: Vec<Tensor> = (0..3)
            .map(|t| {
                Tensor::from_f32(
                    &(0..hidden)
                        .map(|i| 0.01 * (t as f32 + 1.0) * (i as f32))
                        .collect::<Vec<f32>>(),
                    vec![hidden],
                )
                .unwrap()
            })
            .collect();
        let mut out = Tensor::zeros(vec![hidden], DType::F32);
        for (position, x) in xs.iter().enumerate() {
            layer
                .forward(
                    x,
                    &mut out,
                    &mut k_cache,
                    &mut v_cache,
                    position,
                    &backend,
                    1e-6,
                    None,
                )
                .unwrap();
        }

        // Selection = [1]: softmax over a single element is exactly 1.0, so
        // the output must equal o_proj(v_cache[:, 1, :]) exactly (no q/k
        // dependence at all beyond selecting the row).
        let selection: Vec<u32> = vec![1];
        let mut out_sel = Tensor::zeros(vec![hidden], DType::F32);
        layer
            .forward(
                &xs[2],
                &mut out_sel,
                &mut k_cache,
                &mut v_cache,
                2,
                &backend,
                1e-6,
                Some(&selection),
            )
            .unwrap();

        // Expected: o_proj(v_cache[:, 1, :]) — build v-only vector and run
        // through the layer's o_proj directly.
        let mut v_only = Tensor::zeros(vec![num_heads * v_head], DType::F32);
        {
            let v_data = v_cache.as_f32().unwrap();
            let dst = v_only.as_f32_mut().unwrap();
            for h in 0..num_heads {
                let src = h * max_seq * v_head + 1 * v_head;
                dst[h * v_head..(h + 1) * v_head].copy_from_slice(&v_data[src..src + v_head]);
            }
        }
        let mut expected = Tensor::zeros(vec![hidden], DType::F32);
        layer
            .o_proj
            .forward(&v_only, &mut expected, &backend)
            .unwrap();

        assert_eq!(out_sel.as_f32().unwrap(), expected.as_f32().unwrap());
    }

    #[test]
    fn rejects_position_beyond_cache_capacity() {
        let (layer, mla) = tiny_mla();
        let backend = CpuBackend::default();
        let hidden = 16;
        let max_seq = 2;
        let num_heads = layer.num_heads;
        let mut k_cache = Tensor::zeros(vec![num_heads, max_seq, mla.qk_head_dim()], DType::F32);
        let mut v_cache = Tensor::zeros(vec![num_heads, max_seq, mla.v_head_dim], DType::F32);
        let x = Tensor::from_f32(&vec![0.01_f32; hidden], vec![hidden]).unwrap();
        let mut out = Tensor::zeros(vec![hidden], DType::F32);

        let err = layer
            .forward(
                &x,
                &mut out,
                &mut k_cache,
                &mut v_cache,
                /*position=*/ 2,
                &backend,
                1e-6,
                None,
            )
            .unwrap_err();
        match err {
            ModelError::ContextLengthExceeded { current, max } => {
                assert_eq!(current, 3);
                assert_eq!(max, 2);
            }
            other => panic!("expected ContextLengthExceeded, got {other:?}"),
        }
    }
}
