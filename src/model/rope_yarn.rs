//! YaRN-scaled Rotary Position Embeddings.
//!
//! YaRN (Yet another RoPE extensioN method) extends a model trained with a
//! base RoPE wavelength out to longer contexts by interpolating only the
//! lowest-frequency dimensions while keeping the highest-frequency ones at
//! their original spacing. The boundary between "interpolate" and "leave
//! alone" is controlled by `beta_fast` (high-frequency cutoff, in rotations
//! across the original context) and `beta_slow` (low-frequency cutoff).
//!
//! Formulas follow the YaRN paper ("YaRN: Efficient Context Window
//! Extension of Large Language Models"); layout conventions are pinned
//! empirically against real checkpoints (see [`RopePairing`]).
//!
//! The MLA forward path applies this rotation only to the rope-portion of
//! Q/K (`qk_rope_head_dim` per head, e.g. 64 of 192 in DeepSeek), so this
//! module operates on a 3-D tensor sliced to those dims.
//!
//! Pair layout is caller-selected via [`RopePairing`]: DeepSeek MLA rope
//! dims are stored interleaved (pairs `(2i, 2i+1)`).

use crate::backend::{BackendError, BackendResult};
use crate::tensor::{DType, Tensor};

/// YaRN rotation parameters distilled from a model's `RopeConfig`.
///
/// Mirrors the keys under `rope_scaling` in HF DeepSeek/Kimi configs.
#[derive(Debug, Clone, Copy)]
pub struct YarnParams {
    /// Base frequency the model was trained at (`rope_theta`, 10_000 / 50_000).
    pub freq_base: f32,
    /// YaRN extension factor (40 for V2-Lite, 64 for Kimi K2).
    pub factor: f32,
    /// Original training context length the YaRN ramp is anchored to (4096).
    pub original_max_position_embeddings: f32,
    /// High-frequency boundary in rotations (DeepSeek default 32).
    pub beta_fast: f32,
    /// Low-frequency boundary in rotations (DeepSeek default 1).
    pub beta_slow: f32,
    /// Magnitude scale on the cos/sin cache itself.
    pub mscale: f32,
    /// Magnitude scale used to derive the attention `softmax_scale`.
    pub mscale_all_dim: f32,
}

impl YarnParams {
    /// `_mscale` factor that the reference code multiplies into cos/sin.
    /// Equals 1.0 in the common case where `mscale == mscale_all_dim` (both
    /// V2-Lite and Kimi K2 hit this).
    pub fn cos_sin_mscale(&self) -> f32 {
        let num = yarn_get_mscale(self.factor, self.mscale);
        let den = yarn_get_mscale(self.factor, self.mscale_all_dim);
        num / den
    }

    /// Multiplier the attention layer should fold into its `softmax_scale`:
    /// `softmax_scale = (1 / sqrt(qk_head_dim)) * softmax_scale_mscale()`.
    /// Reference squares `mscale_all_dim`, so we return the squared value
    /// directly.
    pub fn softmax_scale_mscale_sq(&self) -> f32 {
        let m = yarn_get_mscale(self.factor, self.mscale_all_dim);
        m * m
    }
}

/// `yarn_get_mscale(scale, mscale)` from the reference implementation —
/// the magnitude correction the YaRN paper ties to `log(scale)`.
fn yarn_get_mscale(scale: f32, mscale: f32) -> f32 {
    if scale <= 1.0 {
        1.0
    } else {
        0.1 * mscale * scale.ln() + 1.0
    }
}

/// `yarn_find_correction_dim` — for a target number of full rotations across
/// `original_max_position_embeddings`, returns the (fractional) dimension index
/// at which the original RoPE frequency would produce that many rotations.
/// Used to locate the smooth-ramp boundaries.
fn yarn_correction_dim(num_rotations: f32, dim: usize, base: f32, original_max: f32) -> f32 {
    let dim_f = dim as f32;
    (dim_f * (original_max / (num_rotations * 2.0 * std::f32::consts::PI)).ln()) / (2.0 * base.ln())
}

/// `yarn_find_correction_range`. Returns (low, high) integer dim bounds for
/// the smooth ramp, clamped to `[0, dim-1]`.
fn yarn_correction_range(
    low_rot: f32,
    high_rot: f32,
    dim: usize,
    base: f32,
    original_max: f32,
) -> (i32, i32) {
    let low = yarn_correction_dim(low_rot, dim, base, original_max).floor() as i32;
    let high = yarn_correction_dim(high_rot, dim, base, original_max).ceil() as i32;
    let dim_minus_1 = dim as i32 - 1;
    (low.max(0), high.min(dim_minus_1))
}

/// `yarn_linear_ramp_mask`. Returns a value in `[0, 1]` for index `i` —
/// 0 at and below `min`, 1 at and above `max`, linear in between.
fn yarn_linear_ramp(min: f32, max: f32, i: usize) -> f32 {
    // Reference uses `if min == max: max += 0.001` to avoid div-by-zero.
    let max = if (min - max).abs() < f32::EPSILON {
        max + 0.001
    } else {
        max
    };
    let v = (i as f32 - min) / (max - min);
    v.clamp(0.0, 1.0)
}

/// Build the YaRN-scaled inverse-frequency vector of length `dim/2`.
///
/// `dim` is the per-head dimension that gets rotated (`qk_rope_head_dim` for
/// MLA; full head_dim for vanilla LLaMA). Caller passes the same `dim` it
/// will rotate over.
pub fn build_yarn_inv_freq(dim: usize, params: &YarnParams) -> Vec<f32> {
    assert!(
        dim.is_multiple_of(2),
        "YaRN inv_freq requires even dim, got {dim}"
    );
    let half = dim / 2;
    let dim_f = dim as f32;

    let (low, high) = yarn_correction_range(
        params.beta_fast,
        params.beta_slow,
        dim,
        params.freq_base,
        params.original_max_position_embeddings,
    );
    // Reference computes the ramp over `dim // 2` indices, so the boundary
    // values from `correction_range` (which span `[0, dim-1]`) are reused
    // verbatim against indices in `[0, dim/2 - 1]`.
    let low_f = low as f32;
    let high_f = high as f32;

    (0..half)
        .map(|i| {
            // 2i / dim term shared by both extra and inter.
            let exp = (2 * i) as f32 / dim_f;
            let extra = 1.0 / params.freq_base.powf(exp);
            let inter = extra / params.factor;
            // ramp = 1 at low-i (high freq), 0 at high-i (low freq).
            // mask  = 1 - ramp.
            let ramp = 1.0 - yarn_linear_ramp(low_f, high_f, i);
            // inv_freq = inter * (1 - mask) + extra * mask
            //          = inter * ramp + extra * (1 - ramp)
            inter * (1.0 - ramp) + extra * ramp
        })
        .collect()
}

/// RoPE pair layout within the rotated dimension.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RopePairing {
    /// NeoX / half-split: pair `(i, i + dim/2)` rotates with frequency `i`.
    Neox,
    /// Interleaved: pair `(2i, 2i+1)` rotates with frequency `i`.
    ///
    /// DeepSeek MLA checkpoints store the rope dims of `q_pe` / `k_pe` in
    /// this order. Pinned empirically against deepseek-v2-lite: the
    /// checkpoint's own reference implementation de-interleaves
    /// (evens-then-odds) before a NeoX rotation, which is equivalent to
    /// rotating the raw layout with interleaved pairs; layer-0 hidden
    /// states match the reference to 6+ decimals with this pairing and
    /// diverge from position 1 with Neox.
    Interleaved,
}

/// Apply YaRN-scaled RoPE in-place to a 3-D F32 tensor of shape
/// `[num_heads, seq_len, dim]` where `dim` is the rotated dimension
/// (`qk_rope_head_dim` in MLA).
///
/// `pos` is the position offset for the first token in this slice (decoding
/// passes an offset > 0; prefill passes 0).
pub fn apply_yarn_rope(
    tensor: &mut Tensor,
    pos: usize,
    inv_freq: &[f32],
    cos_sin_mscale: f32,
    pairing: RopePairing,
) -> BackendResult<()> {
    if tensor.dtype() != DType::F32 {
        return Err(BackendError::InvalidArgument(format!(
            "apply_yarn_rope requires F32, got {:?}",
            tensor.dtype()
        )));
    }
    if tensor.ndim() != 3 {
        return Err(BackendError::InvalidArgument(
            "apply_yarn_rope expects 3D tensor [num_heads, seq_len, dim]".into(),
        ));
    }
    let shape = tensor.shape();
    let num_heads = shape[0];
    let seq_len = shape[1];
    let dim = shape[2];
    if dim != inv_freq.len() * 2 {
        return Err(BackendError::InvalidArgument(format!(
            "apply_yarn_rope dim mismatch: tensor dim={dim}, inv_freq len={} (expected dim/2)",
            inv_freq.len(),
        )));
    }
    let half = dim / 2;
    let data = tensor.as_f32_mut()?;

    for head in 0..num_heads {
        for s in 0..seq_len {
            let position = (pos + s) as f32;
            let head_seq_off = head * seq_len * dim + s * dim;
            for (i, &freq) in inv_freq.iter().enumerate().take(half) {
                let theta = position * freq;
                let cos_t = theta.cos() * cos_sin_mscale;
                let sin_t = theta.sin() * cos_sin_mscale;

                let (idx0, idx1) = match pairing {
                    RopePairing::Interleaved => (head_seq_off + 2 * i, head_seq_off + 2 * i + 1),
                    RopePairing::Neox => (head_seq_off + i, head_seq_off + i + half),
                };
                let x0 = data[idx0];
                let x1 = data[idx1];
                data[idx0] = x0 * cos_t - x1 * sin_t;
                data[idx1] = x0 * sin_t + x1 * cos_t;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    // Machine-generated torch reference vectors (`%.7e`): the trailing
    // digits trip `excessive_precision`, which is noise here — the values
    // are compared with tolerance, never for exact decimal identity.
    #![allow(clippy::excessive_precision)]
    use super::*;

    /// V2-Lite YaRN parameters, ground-truth values from the model card.
    fn v2_lite_params() -> YarnParams {
        YarnParams {
            freq_base: 10_000.0,
            factor: 40.0,
            original_max_position_embeddings: 4096.0,
            beta_fast: 32.0,
            beta_slow: 1.0,
            mscale: 0.707,
            mscale_all_dim: 0.707,
        }
    }

    /// Kimi K2 YaRN parameters.
    fn kimi_k2_params() -> YarnParams {
        YarnParams {
            freq_base: 50_000.0,
            factor: 64.0,
            original_max_position_embeddings: 4096.0,
            beta_fast: 32.0,
            beta_slow: 1.0,
            mscale: 1.0,
            mscale_all_dim: 1.0,
        }
    }

    fn approx(a: f32, b: f32, tol: f32) {
        assert!(
            (a - b).abs() < tol,
            "values not close: {a} vs {b} (tol {tol})"
        );
    }

    #[test]
    fn yarn_get_mscale_matches_reference_v2_lite() {
        // 0.1 * 0.707 * ln(40) + 1 = 1.2608648... (f64 reference)
        // f32 precision tolerance ~1e-4.
        approx(yarn_get_mscale(40.0, 0.707), 1.260_864_8, 1e-4);
        // factor <= 1 returns 1.0
        approx(yarn_get_mscale(1.0, 0.707), 1.0, 1e-7);
        approx(yarn_get_mscale(0.5, 0.707), 1.0, 1e-7);
    }

    #[test]
    fn cos_sin_mscale_is_one_when_mscale_equals_mscale_all_dim() {
        // Both V2-Lite (0.707/0.707) and Kimi K2 (1.0/1.0) end up with 1.0,
        // i.e. cos/sin cache is unmodified by YaRN magnitude correction.
        approx(v2_lite_params().cos_sin_mscale(), 1.0, 1e-6);
        approx(kimi_k2_params().cos_sin_mscale(), 1.0, 1e-6);
    }

    #[test]
    fn softmax_scale_mscale_sq_v2_lite() {
        // (0.1 * 0.707 * ln(40) + 1)^2 = 1.589...
        let m = yarn_get_mscale(40.0, 0.707);
        approx(v2_lite_params().softmax_scale_mscale_sq(), m * m, 1e-6);
    }

    #[test]
    fn correction_range_v2_lite_qk_rope_64() {
        // Reproduce the (low, high) the V2-Lite YaRN cache would compute:
        //   dim=64 (qk_rope_head_dim), base=10000, original_max=4096,
        //   beta_fast=32, beta_slow=1.
        let p = v2_lite_params();
        let (low, high) = yarn_correction_range(
            p.beta_fast,
            p.beta_slow,
            64,
            p.freq_base,
            p.original_max_position_embeddings,
        );
        // correction_dim(32) ≈ 10.47 → floor = 10
        // correction_dim(1)  ≈ 22.51 → ceil  = 23
        assert_eq!(low, 10);
        assert_eq!(high, 23);
    }

    #[test]
    fn correction_range_kimi_k2_qk_rope_64() {
        // Kimi K2 base=50000, original_max=4096, factor=64, dims=64.
        // correction_dim depends only on (num_rotations, dim, base, original_max),
        // NOT on the factor — so smaller base shifts the range.
        let p = kimi_k2_params();
        let (low, high) = yarn_correction_range(
            p.beta_fast,
            p.beta_slow,
            64,
            p.freq_base,
            p.original_max_position_embeddings,
        );
        // base=50000 makes 2*ln(base) ≈ 21.64, dim=64
        // correction_dim(32) = 64 * ln(4096/(32*2π)) / 21.64
        //                    = 64 * ln(20.37) / 21.64
        //                    ≈ 64 * 3.014 / 21.64 ≈ 8.91 → floor 8
        // correction_dim(1)  = 64 * ln(4096/(2π)) / 21.64
        //                    ≈ 64 * 6.480 / 21.64 ≈ 19.16 → ceil 20
        assert_eq!(low, 8);
        assert_eq!(high, 20);
    }

    #[test]
    fn inv_freq_below_low_dim_uses_unscaled_frequency() {
        // Below the `low` boundary we keep the original (extra) frequency.
        let p = v2_lite_params();
        let inv = build_yarn_inv_freq(64, &p);
        // i=0: extra = 1 / base^(0/64) = 1, inter = 1/40 = 0.025.
        // ramp(0; low=10, high=23) = clip((0-10)/13, 0, 1) → 0; mask = 1.
        // inv_freq = inter*(1-1) + extra*1 = extra = 1.0
        approx(inv[0], 1.0, 1e-6);
        // Same logic at i=5: still in the unscaled regime.
        let exp_5 = (2.0 * 5.0_f32) / 64.0;
        let extra_5 = 1.0 / 10_000.0_f32.powf(exp_5);
        approx(inv[5], extra_5, 1e-6);
    }

    #[test]
    fn inv_freq_above_high_dim_uses_fully_scaled_frequency() {
        // Above the `high` boundary the dimension is fully linearly-scaled.
        let p = v2_lite_params();
        let inv = build_yarn_inv_freq(64, &p);
        // half = 32. At i = 31 (≫ high=23) ramp=1, mask=0, inv = inter.
        let exp_31 = (2.0 * 31.0_f32) / 64.0;
        let inter_31 = 1.0 / (40.0 * 10_000.0_f32.powf(exp_31));
        approx(inv[31], inter_31, 1e-7);
    }

    #[test]
    fn inv_freq_inside_ramp_blends_extra_and_inter() {
        // At i=15 (between low=10, high=23) the value is a blend.
        let p = v2_lite_params();
        let inv = build_yarn_inv_freq(64, &p);
        let exp_15 = (2.0 * 15.0_f32) / 64.0;
        let extra = 1.0 / 10_000.0_f32.powf(exp_15);
        let inter = extra / 40.0;
        // ramp = clip((15 - 10) / (23 - 10), 0, 1) = 5/13.
        // inv = inter * (1 - ramp) + extra * ramp.
        let ramp = 1.0 - 5.0_f32 / 13.0;
        let expected = inter * (1.0 - ramp) + extra * ramp;
        approx(inv[15], expected, 1e-7);
    }

    /// Interleaved pairing must rotate (2i, 2i+1) with frequency i.
    /// With inv_freq [w, 0] and pos 1: dims (0,1) rotate by w, dims (2,3)
    /// stay (theta = 0).
    #[test]
    fn apply_yarn_rope_interleaved_pairs_adjacent_dims() {
        let w = 0.5_f32;
        let inv = vec![w, 0.0];
        let mut t = Tensor::from_f32(&[1.0, 0.0, 3.0, 4.0], vec![1, 1, 4]).unwrap();
        apply_yarn_rope(&mut t, 1, &inv, 1.0, RopePairing::Interleaved).unwrap();
        let d = t.as_f32().unwrap();
        assert!((d[0] - w.cos()).abs() < 1e-6, "dim0: {}", d[0]);
        assert!((d[1] - w.sin()).abs() < 1e-6, "dim1: {}", d[1]);
        assert!((d[2] - 3.0).abs() < 1e-6, "dim2 untouched: {}", d[2]);
        assert!((d[3] - 4.0).abs() < 1e-6, "dim3 untouched: {}", d[3]);
    }

    #[test]
    fn apply_yarn_rope_at_position_zero_is_identity() {
        // theta = pos * inv_freq, at pos=0 cos=1, sin=0, mscale=1
        // → rotation should be identity.
        let p = v2_lite_params();
        let inv = build_yarn_inv_freq(64, &p);
        let mut t = Tensor::zeros(vec![2, 1, 64], DType::F32);
        // Fill with deterministic distinct values so we can detect any change.
        {
            let data = t.as_f32_mut().unwrap();
            for (i, slot) in data.iter_mut().enumerate() {
                *slot = (i as f32) * 0.001;
            }
        }
        let snapshot: Vec<f32> = t.as_f32().unwrap().to_vec();
        apply_yarn_rope(&mut t, 0, &inv, 1.0, RopePairing::Neox).unwrap();
        let after = t.as_f32().unwrap();
        for (a, b) in snapshot.iter().zip(after.iter()) {
            approx(*a, *b, 1e-6);
        }
    }

    #[test]
    fn apply_yarn_rope_preserves_norm_per_pair() {
        // RoPE is a rotation in 2-D. Norm of (x[i], x[i+half]) is invariant.
        let p = v2_lite_params();
        let inv = build_yarn_inv_freq(64, &p);
        let mut t = Tensor::zeros(vec![1, 4, 64], DType::F32);
        {
            let data = t.as_f32_mut().unwrap();
            for (i, slot) in data.iter_mut().enumerate() {
                *slot = ((i % 7) as f32 - 3.0) * 0.5;
            }
        }
        let before: Vec<f32> = t.as_f32().unwrap().to_vec();
        apply_yarn_rope(&mut t, 0, &inv, 1.0, RopePairing::Neox).unwrap();
        let after = t.as_f32().unwrap();

        let dim = 64;
        let half = dim / 2;
        let seq_len = 4;
        for s in 0..seq_len {
            let off = s * dim;
            for i in 0..half {
                let a0 = before[off + i];
                let a1 = before[off + i + half];
                let b0 = after[off + i];
                let b1 = after[off + i + half];
                let n_before = (a0 * a0 + a1 * a1).sqrt();
                let n_after = (b0 * b0 + b1 * b1).sqrt();
                approx(n_before, n_after, 1e-5);
            }
        }
    }

    /// DeepSeek-V4 rope tables, ground truth from torch
    /// `precompute_freqs_cis` in `inference/model.py`
    /// (`deepseek-ai/DeepSeek-V4-Flash-0731`): dense disables YaRN
    /// (`original_seq_len = 0`), compress runs YaRN at theta 160000,
    /// factor 16, original length 65536. A swapped factor/origin would
    /// shift every rotated position with no other test noticing (the
    /// layer fixtures use factor-1 tables on both paths).
    #[test]
    fn yarn_inv_freq_matches_torch_reference_v4() {
        let dense_params = YarnParams {
            freq_base: 10_000.0,
            factor: 1.0,
            original_max_position_embeddings: 0.0,
            beta_fast: 32.0,
            beta_slow: 1.0,
            mscale: 1.0,
            mscale_all_dim: 1.0,
        };
        let compress_params = YarnParams {
            freq_base: 160_000.0,
            factor: 16.0,
            original_max_position_embeddings: 65536.0,
            beta_fast: 32.0,
            beta_slow: 1.0,
            mscale: 1.0,
            mscale_all_dim: 1.0,
        };
        let want_dense: [f32; 32] = [
            1.0000000e+00f32,
            7.4989420e-01f32,
            5.6234133e-01f32,
            4.2169651e-01f32,
            3.1622776e-01f32,
            2.3713736e-01f32,
            1.7782794e-01f32,
            1.3335215e-01f32,
            1.0000000e-01f32,
            7.4989416e-02f32,
            5.6234129e-02f32,
            4.2169649e-02f32,
            3.1622779e-02f32,
            2.3713736e-02f32,
            1.7782794e-02f32,
            1.3335215e-02f32,
            9.9999998e-03f32,
            7.4989423e-03f32,
            5.6234132e-03f32,
            4.2169648e-03f32,
            3.1622779e-03f32,
            2.3713738e-03f32,
            1.7782794e-03f32,
            1.3335214e-03f32,
            1.0000000e-03f32,
            7.4989418e-04f32,
            5.6234130e-04f32,
            4.2169649e-04f32,
            3.1622779e-04f32,
            2.3713738e-04f32,
            1.7782794e-04f32,
            1.3335215e-04f32,
        ];
        let want_compress: [f32; 32] = [
            1.0000000e+00f32,
            6.8765604e-01f32,
            4.7287080e-01f32,
            3.2517245e-01f32,
            2.2360680e-01f32,
            1.5376456e-01f32,
            1.0573712e-01f32,
            7.2710775e-02f32,
            5.0000001e-02f32,
            3.4382802e-02f32,
            2.3643540e-02f32,
            1.6258623e-02f32,
            1.1180340e-02f32,
            7.6882280e-03f32,
            5.2868566e-03f32,
            3.6355385e-03f32,
            2.2656249e-03f32,
            1.3968013e-03f32,
            8.4968971e-04f32,
            5.0808198e-04f32,
            2.9697779e-04f32,
            1.6817998e-04f32,
            9.0867841e-05f32,
            4.5444231e-05f32,
            1.9531253e-05f32,
            5.3723124e-06f32,
            3.6943034e-06f32,
            2.5404097e-06f32,
            1.7469282e-06f32,
            1.2012856e-06f32,
            8.2607130e-07f32,
            5.6805294e-07f32,
        ];
        let got_dense = build_yarn_inv_freq(64, &dense_params);
        let got_compress = build_yarn_inv_freq(64, &compress_params);
        assert_eq!(got_dense.len(), 32);
        assert_eq!(got_compress.len(), 32);
        for (i, (g, w)) in got_dense.iter().zip(want_dense.iter()).enumerate() {
            assert!((g - w).abs() < 1e-6, "dense[{i}]: got {g}, want {w}");
        }
        for (i, (g, w)) in got_compress.iter().zip(want_compress.iter()).enumerate() {
            assert!((g - w).abs() < 1e-6, "compress[{i}]: got {g}, want {w}");
        }
        // The paths genuinely differ (a shared table would pass only one).
        assert!(
            (got_dense[4] - got_compress[4]).abs() > 1e-3,
            "dense/compress tables must differ"
        );
    }
}
