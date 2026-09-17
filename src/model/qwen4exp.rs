//! Qwen3.8-Flash-Next (`qwen4exp`) gated-residual (hyper-connection) mixing.
//!
//! The residual is not one `[n_embd, T]` stream but a widened
//! `[n_embd, hc, T]` block of `hc` parallel streams. Where a plain
//! transformer applies `x + block(x)` through a norm, `qwen4exp` reads a
//! single `[n_embd, T]` vector out of the streams with a low-rank silu gate
//! and writes the sub-block output back with a per-stream scatter weight.
//!
//! This is **not** DeepSeek-V4's mHC ([`crate::model::mhc`]). The two share
//! only the `[n_embd, hc, T]` residual layout; V4 projects onto the
//! doubly-stochastic manifold with Sinkhorn iterations, whereas `qwen4exp`
//! uses a rank-`hc_low_rank` silu gate and collapses the streams by their
//! **mean**. Upstream deliberately rejected sharing the two implementations.
//!
//! # Read (`mix`)
//!
//! ```text
//! xn    = group_rms_norm(x, gamma)       # reduce over n_embd per stream,
//!                                        # then scale stream c by gamma[:, c]
//! flat  = xn.reshape([hc * n_embd, T])   # stream-major: row = c*n_embd + e
//! lo    = down(flat)                     # [hc_low_rank, T]
//! lo    = silu(lo / hc)                  # oracle scales before silu
//! gate  = up(lo)                         # [hc * n_embd, T]
//! mixed = mean_c(xn * sigmoid(gate))     # [n_embd, T]
//! inj   = inject(flat)                   # [hc, T]
//! ```
//!
//! The norm is "grouped": each stream is RMS-normalized over its own
//! `n_embd` axis, then the `[n_embd, hc]` gamma scales every stream. The
//! converter folds the learned `1 + w` into the stored gamma, so the weight
//! is applied as given.
//!
//! # Write (`hc_combine`)
//!
//! ```text
//! w   = 2 * sigmoid(inj / hc)            # [hc, T], centred on 1
//! out = x + block_out * w                # w broadcast over n_embd
//! ```
//!
//! `2 * sigmoid` centres the scatter weights on one, so a zero injection is
//! a plain residual add. Every stream adds the same `[n_embd, T]` block
//! output, scaled by its own weight.
//!
//! # Tensor layout
//!
//! Shapes are Rust row-major with the token axis last:
//! `x`/`out` are `[n_embd, hc, T]`, `block_out`/`mixed` are
//! `[n_embd, T]`, `inj` is `[hc, T]`. The projection weight shapes follow
//! the GGUF convention `[in_features, out_features]`, so `down` is
//! `[hc * n_embd, hc_low_rank]`, `up` is `[hc_low_rank, hc * n_embd]`, and
//! `inject` is `[hc * n_embd, hc]`. A `[n_embd, hc]` gamma is a loaded
//! weight, so it keeps GGUF column-major order: gamma(e, c) is at raw index
//! `e + c * n_embd`, the same stream-major index as `flat[c * n_embd + e]`.
//!
//! Transcribed from upstream llama.cpp's `llama-model-qwen4exp`
//! `build_hc_mix` / `build_hc_combine`.

use crate::backend::Backend;
use crate::model::error::{ModelError, ModelResult};
use crate::model::layers::{Linear, RMSNorm};
use crate::tensor::{DType, Tensor};

/// One hyper-connection read/write module: the `hc_*_{norm,down,up,inject}`
/// projection set upstream attaches before a token mixer or before the MoE.
///
/// The head mixer is stored the same way but has no `inject` projection; its
/// `mix` output is the model's final norm (there is no separate output norm).
#[derive(Debug)]
pub struct HcBlock {
    /// Grouped RMS norm. `weight` is the `[n_embd, hc]` gamma flattened to
    /// `[n_embd * hc]` in GGUF column-major order (gamma(e, c) at
    /// `c * n_embd + e`); `hidden_size` is `n_embd` because the reduction is
    /// per stream, not across the flattened block.
    pub norm: RMSNorm,
    /// `[hc * n_embd, hc_low_rank]`, GGUF `[in, out]`.
    pub down: Linear,
    /// `[hc_low_rank, hc * n_embd]`, GGUF `[in, out]`.
    pub up: Linear,
    /// `[hc * n_embd, hc]` when the module writes back; `None` for the head
    /// mixer, which only produces the normed output.
    pub inject: Option<Linear>,
}

impl HcBlock {
    /// Assemble a block from its stored weights.
    ///
    /// `norm_weight` is the `[n_embd, hc]` gamma in any of F32/F16/BF16
    /// (half and bf16 are decoded to F32; a quantized gamma is refused). The
    /// projections keep their native dtype — [`Linear::forward`] dispatches
    /// to the quantized kernel as needed. The shapes are cross-checked so a
    /// transposed `down`/`up` fails at load rather than producing plausible
    /// garbage.
    pub fn new(
        norm_weight: Tensor,
        eps: f32,
        down: Linear,
        up: Linear,
        inject: Option<Linear>,
    ) -> ModelResult<Self> {
        let norm_weight = norm_weight_to_f32(&norm_weight)?;
        if norm_weight.ndim() != 2 {
            return Err(ModelError::TensorShapeMismatch {
                name: "hc norm weight".into(),
                expected: vec![0, 0],
                got: norm_weight.shape().to_vec(),
            });
        }
        let n_embd = norm_weight.shape()[0];
        let hc = norm_weight.shape()[1];
        let hc_dim = n_embd.checked_mul(hc).ok_or_else(|| {
            ModelError::ConfigError("hc norm weight: n_embd * hc overflows usize".into())
        })?;

        if down.in_features != hc_dim {
            return Err(ModelError::TensorShapeMismatch {
                name: "hc down weight".into(),
                expected: vec![hc_dim, down.out_features],
                got: down.weight.shape().to_vec(),
            });
        }
        if up.out_features != hc_dim {
            return Err(ModelError::TensorShapeMismatch {
                name: "hc up weight".into(),
                expected: vec![up.in_features, hc_dim],
                got: up.weight.shape().to_vec(),
            });
        }
        if up.in_features != down.out_features {
            return Err(ModelError::TensorShapeMismatch {
                name: "hc up weight".into(),
                expected: vec![down.out_features, hc_dim],
                got: up.weight.shape().to_vec(),
            });
        }
        if let Some(ref inj) = inject
            && (inj.in_features != hc_dim || inj.out_features != hc)
        {
            return Err(ModelError::TensorShapeMismatch {
                name: "hc inject weight".into(),
                expected: vec![hc_dim, hc],
                got: inj.weight.shape().to_vec(),
            });
        }

        Ok(Self {
            // `RMSNorm::new` rejects a 2D weight and would set `hidden_size`
            // to the flattened length; the grouped application needs the
            // `[n_embd, hc]` gamma flattened to `[hc_dim]` with
            // `hidden_size = n_embd`. `reshape` only relabels the loaded
            // bytes, so the gamma keeps the loader's GGUF column-major order
            // (gamma(e, c) at `c * n_embd + e`).
            norm: RMSNorm {
                weight: norm_weight.reshape(vec![hc_dim])?,
                eps,
                hidden_size: n_embd,
            },
            down,
            up,
            inject,
        })
    }

    /// Read a single `[n_embd, T]` vector out of the `[n_embd, hc, T]`
    /// residual `x`, returning `(mixed, inject)` of shapes `[n_embd, T]` and
    /// `[hc, T]`.
    ///
    /// `hc` must equal `x.shape()[1]`. When the block has no inject
    /// projection the returned injection is all zeros, which makes
    /// [`hc_combine`] a plain residual add.
    pub fn mix(
        &self,
        residual: &Tensor,
        hc: usize,
        backend: &dyn Backend,
    ) -> ModelResult<(Tensor, Tensor)> {
        let shape = residual.shape();
        if shape.len() != 3 || shape[1] != hc {
            return Err(ModelError::TensorShapeMismatch {
                name: "hc residual".into(),
                expected: vec![0, hc, 0],
                got: shape.to_vec(),
            });
        }
        if hc == 0 {
            return Err(ModelError::ConfigError(
                "hc residual: hc must be nonzero".into(),
            ));
        }
        let n_embd = shape[0];
        let n_tokens = shape[2];
        let hc_dim = n_embd
            .checked_mul(hc)
            .ok_or_else(|| ModelError::ConfigError("hc residual: n_embd * hc overflows".into()))?;
        if self.norm.hidden_size != n_embd {
            return Err(ModelError::TensorShapeMismatch {
                name: "hc norm weight".into(),
                expected: vec![n_embd, hc],
                got: vec![self.norm.hidden_size],
            });
        }

        let res = residual.as_f32()?;
        let gamma = self.norm.weight.as_f32()?;
        if gamma.len() != hc_dim {
            return Err(ModelError::TensorShapeMismatch {
                name: "hc norm weight".into(),
                expected: vec![n_embd, hc],
                got: self.norm.weight.shape().to_vec(),
            });
        }

        let mut mixed = Tensor::zeros(vec![n_embd, n_tokens], DType::F32);
        let mut inject_out = Tensor::zeros(vec![hc, n_tokens], DType::F32);

        // Reused across tokens so the per-token path does not allocate.
        let mut flat = Tensor::zeros(vec![hc_dim], DType::F32);
        let mut lo = Tensor::zeros(vec![self.down.out_features], DType::F32);
        let mut gate = Tensor::zeros(vec![self.up.out_features], DType::F32);
        let mut inj = Tensor::zeros(vec![hc], DType::F32);
        let mut xn = vec![0.0f32; hc_dim];

        let eps = self.norm.eps;
        let inv_hc = 1.0 / hc as f32;

        {
            let mixed_data = mixed.as_f32_mut()?;
            let inject_data = inject_out.as_f32_mut()?;

            for token in 0..n_tokens {
                // Grouped RMSNorm + gamma in the stream-major order the
                // projections expect: flat[c * n_embd + e]. The gamma is a
                // loaded `[n_embd, hc]` weight in GGUF column-major order, so
                // gamma(e, c) is at raw index `e + c * n_embd`, i.e. the same
                // `c * n_embd + e` index.
                for c in 0..hc {
                    let mut sum_sq = 0.0f32;
                    for e in 0..n_embd {
                        let v = res[(e * hc + c) * n_tokens + token];
                        sum_sq += v * v;
                    }
                    let inv_rms = 1.0 / (sum_sq / n_embd as f32 + eps).sqrt();
                    for e in 0..n_embd {
                        let v = res[(e * hc + c) * n_tokens + token];
                        xn[c * n_embd + e] = v * inv_rms * gamma[c * n_embd + e];
                    }
                }
                flat.as_f32_mut()?.copy_from_slice(&xn);

                self.down.forward(&flat, &mut lo, backend)?;
                {
                    let lo_data = lo.as_f32_mut()?;
                    for v in lo_data.iter_mut() {
                        // The oracle scales before the activation:
                        // silu(lo / hc) = (lo/hc) * sigmoid(lo/hc).
                        let s = *v * inv_hc;
                        *v = s / (1.0 + (-s).exp());
                    }
                }
                self.up.forward(&lo, &mut gate, backend)?;

                let gate_data = gate.as_f32()?;
                for e in 0..n_embd {
                    let mut acc = 0.0f32;
                    for c in 0..hc {
                        let g = gate_data[c * n_embd + e];
                        acc += xn[c * n_embd + e] * (1.0 / (1.0 + (-g).exp()));
                    }
                    mixed_data[e * n_tokens + token] = acc * inv_hc;
                }

                match &self.inject {
                    Some(inject_proj) => {
                        inject_proj.forward(&flat, &mut inj, backend)?;
                        let inj_data = inj.as_f32()?;
                        for c in 0..hc {
                            inject_data[c * n_tokens + token] = inj_data[c];
                        }
                    }
                    None => {
                        for c in 0..hc {
                            inject_data[c * n_tokens + token] = 0.0;
                        }
                    }
                }
            }
        }

        Ok((mixed, inject_out))
    }
}

/// Write a sub-block output back into the `[n_embd, hc, T]` residual.
///
/// `block_out` is `[n_embd, T]` and `inject` is `[hc, T]`. The scatter weight
/// `2 * sigmoid(inject / hc)` is broadcast over `n_embd`, so a zero injection
/// reduces to `residual + block_out`.
pub fn hc_combine(
    residual: &Tensor,
    block_out: &Tensor,
    inject: &Tensor,
    hc: usize,
    _backend: &dyn Backend,
) -> ModelResult<Tensor> {
    let shape = residual.shape();
    if shape.len() != 3 || shape[1] != hc {
        return Err(ModelError::TensorShapeMismatch {
            name: "hc residual".into(),
            expected: vec![0, hc, 0],
            got: shape.to_vec(),
        });
    }
    if hc == 0 {
        return Err(ModelError::ConfigError(
            "hc residual: hc must be nonzero".into(),
        ));
    }
    let n_embd = shape[0];
    let n_tokens = shape[2];
    if block_out.shape() != [n_embd, n_tokens] {
        return Err(ModelError::TensorShapeMismatch {
            name: "hc block output".into(),
            expected: vec![n_embd, n_tokens],
            got: block_out.shape().to_vec(),
        });
    }
    if inject.shape() != [hc, n_tokens] {
        return Err(ModelError::TensorShapeMismatch {
            name: "hc inject".into(),
            expected: vec![hc, n_tokens],
            got: inject.shape().to_vec(),
        });
    }

    let res = residual.as_f32()?;
    let block = block_out.as_f32()?;
    let inj = inject.as_f32()?;
    let mut out = Tensor::zeros(vec![n_embd, hc, n_tokens], DType::F32);
    let out_data = out.as_f32_mut()?;

    let inv_hc = 1.0 / hc as f32;
    for c in 0..hc {
        for token in 0..n_tokens {
            // 2 * sigmoid(inject / hc): centred on one, so a zero injection
            // is a plain residual add.
            let w = 2.0 / (1.0 + (-inj[c * n_tokens + token] * inv_hc).exp());
            for e in 0..n_embd {
                let idx = (e * hc + c) * n_tokens + token;
                out_data[idx] = res[idx] + block[e * n_tokens + token] * w;
            }
        }
    }

    Ok(out)
}

/// Decode a stored gamma to F32. F32 passes through; F16/BF16 are decoded via
/// the same helpers the safetensors loader uses.
fn norm_weight_to_f32(t: &Tensor) -> ModelResult<Tensor> {
    match t.dtype() {
        DType::F32 => Ok(t.clone()),
        DType::F16 | DType::BF16 => {
            use crate::safetensors::reader::{bf16_to_f32, f16_to_f32};
            let raw = t.data();
            let vals = if t.dtype() == DType::F16 {
                f16_to_f32(raw)
            } else {
                bf16_to_f32(raw)
            };
            Ok(Tensor::from_f32(&vals, t.shape().to_vec())?)
        }
        other => Err(ModelError::TensorDTypeMismatch {
            name: "hc norm weight".into(),
            expected: DType::F32,
            got: other,
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::default_backend;

    fn t(data: &[f32], shape: &[usize]) -> Tensor {
        Tensor::from_f32(data, shape.to_vec()).unwrap()
    }

    fn linear(weight: &[f32], in_f: usize, out_f: usize, bias: Option<&[f32]>) -> Linear {
        let w = t(weight, &[in_f, out_f]);
        let b = bias.map(|b| t(b, &[out_f]));
        Linear::new(w, b).unwrap()
    }

    fn gamma_ones(n_embd: usize, hc: usize) -> Tensor {
        t(&vec![1.0; n_embd * hc], &[n_embd, hc])
    }

    /// Build a block whose gate is a constant: `down` is zero and `up` is a
    /// zero matrix plus `bias`, so `gate = bias` regardless of the input.
    fn block_constant_gate(n_embd: usize, hc: usize, hc_lr: usize, gate: f32) -> HcBlock {
        let hc_dim = n_embd * hc;
        let down = linear(&vec![0.0; hc_dim * hc_lr], hc_dim, hc_lr, None);
        let up = linear(
            &vec![0.0; hc_lr * hc_dim],
            hc_lr,
            hc_dim,
            Some(&vec![gate; hc_dim]),
        );
        HcBlock::new(gamma_ones(n_embd, hc), 0.0, down, up, None).unwrap()
    }

    fn assert_close(actual: f32, expected: f32, what: &str) {
        assert!(
            (actual - expected).abs() < 1e-5,
            "{what}: expected {expected}, got {actual}"
        );
    }

    #[test]
    fn mix_mean_collapses_the_streams() {
        // n_embd = 2, hc = 2, one token. Each stream has unit RMS and
        // gamma = 1, so xn is the raw residual: stream 0 = [1, 1],
        // stream 1 = [2, -2] -> xn = [1, -1]. A zero gate makes
        // sigmoid(gate) = 0.5 for every element.
        let backend = default_backend();
        let block = block_constant_gate(2, 2, 2, 0.0);
        // [n_embd, hc, T] row-major, (e, c) pairs: (0,0)=1, (0,1)=2,
        // (1,0)=1, (1,1)=-2.
        let residual = t(&[1.0, 2.0, 1.0, -2.0], &[2, 2, 1]);

        let (mixed, inject) = block.mix(&residual, 2, backend.as_ref()).unwrap();

        assert_eq!(mixed.shape(), &[2, 1]);
        assert_eq!(inject.shape(), &[2, 1]);
        // e = 0: 0.5 * (1 + 1) / 2 = 0.5. e = 1: 0.5 * (1 - 1) / 2 = 0.
        let m = mixed.as_f32().unwrap();
        assert_close(m[0], 0.5, "mixed[0]");
        assert_close(m[1], 0.0, "mixed[1]");
        // Not a sum (would be 1.0) and not a max (would be 0.5 at e = 1).
        assert!(
            (m[0] - 1.0).abs() > 0.4,
            "the collapse must average the streams, not sum them"
        );
        assert!(
            (m[1] - 0.5).abs() > 0.4,
            "the collapse must average the streams, not take the max"
        );
        // No inject projection means a zero injection -> a plain add later.
        assert_eq!(inject.as_f32().unwrap(), &[0.0, 0.0]);
    }

    #[test]
    fn mix_gate_is_sigmoid_not_silu() {
        // Same residual as above; a constant gate of 2 gives
        // sigmoid(2) = 0.880797. silu(2) = 2 * sigmoid(2) = 1.761594, so the
        // assertion below fails if the gate is implemented as silu.
        let backend = default_backend();
        let block = block_constant_gate(2, 2, 2, 2.0);
        let residual = t(&[1.0, 2.0, 1.0, -2.0], &[2, 2, 1]);

        let (mixed, _) = block.mix(&residual, 2, backend.as_ref()).unwrap();

        let sig = 1.0 / (1.0 + (-2.0f32).exp());
        let silu = 2.0 * sig;
        let m = mixed.as_f32().unwrap();
        assert_close(m[0], sig, "mixed[0] uses sigmoid(gate)");
        assert_close(m[1], 0.0, "mixed[1]");
        assert!(
            (m[0] - silu).abs() > 0.5,
            "gate must be sigmoid, not silu: sigmoid(2)={sig}, silu(2)={silu}, got {}",
            m[0]
        );
    }

    #[test]
    fn mix_bottleneck_is_silu_of_lo_over_hc() {
        // n_embd = 2, hc = 2, hc_low_rank = 1, one token, gamma = 1, eps = 0.
        // Both streams are [1, 1] (unit RMS), so xn = [1, 1, 1, 1] in the
        // stream-major order the projections use. `down = [1, 1, 1, 1]`
        // gives lo = 4, so the gate is driven by silu(4 / 2) = silu(2).
        // `up = [1, 0, 0, 0]` routes that single value into stream 0 / e = 0.
        let backend = default_backend();
        let hc_dim = 4;
        let down = linear(&[1.0; 4], hc_dim, 1, None);
        let up = linear(&[1.0, 0.0, 0.0, 0.0], 1, hc_dim, None);
        let block = HcBlock::new(gamma_ones(2, 2), 0.0, down, up, None).unwrap();
        let residual = t(&[1.0, 1.0, 1.0, 1.0], &[2, 2, 1]);

        let (mixed, _) = block.mix(&residual, 2, backend.as_ref()).unwrap();

        // Oracle: gate = up(silu(down(xn) / hc)) = up(silu(4 / 2)) = up(silu(2)).
        // With up = [1, 0, 0, 0] only stream 0 / e = 0 is gated:
        //   mixed[0] = 0.5 * (1 * sigmoid(silu(2)) + 1 * sigmoid(0))
        //            = 0.5 * (0.853409... + 0.5) = 0.6767046.
        // mixed[1] = 0.5 * (1 * sigmoid(0) + 1 * sigmoid(0)) = 0.5.
        let m = mixed.as_f32().unwrap();
        assert_close(
            m[0],
            0.676_704_6,
            "mixed[0] pinned to the hand-computed silu(lo / hc) value",
        );
        assert_close(m[1], 0.5, "mixed[1]");
        // The brief's paraphrase (silu(lo) / hc) would give 0.688_484 instead;
        // this test is not vacuous against that transcription.
        assert!(
            (m[0] - 0.688_484).abs() > 1e-3,
            "gate must use silu(lo / hc), the oracle's order"
        );
    }

    #[test]
    fn mix_gamma_uses_gguf_column_major_index() {
        // n_embd = 3 != hc = 2. A loaded `[n_embd, hc]` weight is GGUF
        // column-major (loader copies raw bytes, vec_mat indexes `i + j*k`),
        // so gamma(e, c) lives at raw index e + c * n_embd. The raw bytes
        // here are [1, 2, 3, 4, 5, 6], i.e.
        //   gamma(:, 0) = [1, 2, 3], gamma(:, 1) = [4, 5, 6].
        // Row-major `e * hc + c` indexing would instead pair (1, 2), (3, 4),
        // (5, 6) and give mixed = [0.75, 1.75, 2.75], not [1.25, 1.75, 2.25].
        let backend = default_backend();
        let gamma = t(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[3, 2]);
        let down = linear(&[0.0; 6], 6, 1, None); // lo = 0
        let up = linear(&[0.0; 6], 1, 6, Some(&[0.0; 6])); // gate = 0
        let block = HcBlock::new(gamma, 0.0, down, up, None).unwrap();
        // Both streams are [1, 1, 1]: unit RMS, so xn = gamma elementwise.
        let residual = t(&[1.0; 6], &[3, 2, 1]);

        let (mixed, _) = block.mix(&residual, 2, backend.as_ref()).unwrap();

        let m = mixed.as_f32().unwrap();
        // sigmoid(0) = 0.5; mean over two streams => 0.25 * (gamma(e,0)+gamma(e,1)).
        assert_close(m[0], 0.25 * (1.0 + 4.0), "mixed[0]");
        assert_close(m[1], 0.25 * (2.0 + 5.0), "mixed[1]");
        assert_close(m[2], 0.25 * (3.0 + 6.0), "mixed[2]");
    }

    #[test]
    fn mix_inject_projection_is_written_back_per_stream() {
        // n_embd = 3 != hc = 2. Unit gamma and unit-RMS streams make the
        // projection input the all-ones [hc * n_embd] vector, so the
        // returned injection is just the column sums of the inject weight.
        // The weight is a loaded `[hc * n_embd, hc]` tensor in GGUF
        // column-major order: column c is contiguous, so
        //   inject[:, 0] = [1, 2, 3, 4, 5, 6],
        //   inject[:, 1] = [10, 20, 30, 40, 50, 60].
        let backend = default_backend();
        let down = linear(&[0.0; 6], 6, 1, None);
        let up = linear(&[0.0; 6], 1, 6, Some(&[0.0; 6]));
        let inject = linear(
            &[
                1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0,
            ],
            6,
            2,
            None,
        );
        let block = HcBlock::new(gamma_ones(3, 2), 0.0, down, up, Some(inject)).unwrap();
        let residual = t(&[1.0; 6], &[3, 2, 1]);

        let (mixed, injection) = block.mix(&residual, 2, backend.as_ref()).unwrap();

        assert_eq!(mixed.shape(), &[3, 1]);
        assert_eq!(injection.shape(), &[2, 1]);
        let inj = injection.as_f32().unwrap();
        assert_close(inj[0], 21.0, "stream 0 injection");
        assert_close(inj[1], 210.0, "stream 1 injection");
    }

    #[test]
    fn combine_zero_injection_is_a_plain_residual_add() {
        // w = 2 * sigmoid(0) = 1, so out = residual + block_out broadcast.
        let backend = default_backend();
        let residual = t(&[1.0, 2.0, 3.0, 4.0], &[2, 2, 1]);
        let block_out = t(&[10.0, 20.0], &[2, 1]);
        let inject = t(&[0.0, 0.0], &[2, 1]);

        let out = hc_combine(&residual, &block_out, &inject, 2, backend.as_ref()).unwrap();

        assert_eq!(out.shape(), &[2, 2, 1]);
        let o = out.as_f32().unwrap();
        // e = 0: stream 0 = 1 + 10, stream 1 = 2 + 10.
        // e = 1: stream 0 = 3 + 20, stream 1 = 4 + 20.
        assert_eq!(o, &[11.0, 12.0, 23.0, 24.0]);
    }

    #[test]
    fn combine_scales_each_stream_by_two_sigmoid_of_inject_over_hc() {
        // hc = 2, inject = [2, -2] -> w = [2*sigmoid(1), 2*sigmoid(-1)].
        // The whole point of the 2*sigmoid is that it is centred on one.
        let backend = default_backend();
        let residual = t(&[0.0, 0.0, 0.0, 0.0], &[2, 2, 1]);
        let block_out = t(&[1.0, 1.0], &[2, 1]);
        let inject = t(&[2.0, -2.0], &[2, 1]);

        let out = hc_combine(&residual, &block_out, &inject, 2, backend.as_ref()).unwrap();

        let w0 = 2.0 / (1.0 + (-1.0f32).exp());
        let w1 = 2.0 / (1.0 + (1.0f32).exp());
        let o = out.as_f32().unwrap();
        assert_close(o[0], w0, "stream 0, e = 0");
        assert_close(o[1], w1, "stream 1, e = 0");
        assert_close(o[2], w0, "stream 0, e = 1");
        assert_close(o[3], w1, "stream 1, e = 1");
        // Centred on one: a zero inject would give w = 1, not 0 or 2.
        assert!((w0 - 1.0).abs() > 0.4);
    }
}
