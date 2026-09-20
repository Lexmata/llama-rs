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
//! **mean**. The two are deliberately kept as separate implementations.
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
//! The hyper-connection gated residual follows the Qwen3.8-Flash-Next model
//! card's gated-residual (multi-stream) design; the projection names and
//! shapes are those of the checkpoint's `hc_*` tensors.

use crate::backend::Backend;
use crate::gguf::GgufFile;
use crate::model::config::{ModelConfig, QsaConfig, Qwen4ExpConfig, RopeType};
use crate::model::deltanet::DeltaNetLayer;
use crate::model::error::{ModelError, ModelResult};
use crate::model::layers::{FfnLayer, Linear, RMSNorm};
use crate::model::loader::{
    MAX_QSA_COMPRESS_RATIO, ModelSource, load_deltanet_layer, load_moe_layer,
};
use crate::model::rope_yarn::{RopePairing, apply_yarn_rope};
use crate::model::{
    Architecture, InferenceContext, Model, RecurrentConfig, RecurrentLayerState, RecurrentState,
};
use crate::tensor::{DType, Tensor};
use std::borrow::Cow;
use std::sync::Arc;

/// Distributed-mode gate message for Qwen3.8-Flash-Next (`qwen4exp`): the
/// engine and the pipeline shards import this so every "not supported in
/// distributed mode" path reports the identical string.
///
/// A `qwen4exp` pipeline shard exists and is reached through
/// `local_load = true`; this message now guards only the paths that cannot
/// carry its layers — the coordinator's streamed `LoadLayers` path (no MoE,
/// no QK-norm on that wire) and the generic dense builder a shard would
/// otherwise fall into. Keep the constant next to the forward path, like
/// V4's.
pub(crate) const QWEN4EXP_DISTRIBUTED_UNSUPPORTED: &str = "Qwen3.8-Flash-Next (qwen4exp) distributed inference requires local_load = true; \
     the streamed/generic layer path cannot carry its hyper-connection, MoE and \
     QK-norm layers";

/// One hyper-connection read/write module: the `hc_*_{norm,down,up,inject}`
/// projection set the checkpoint attaches before a token mixer or before the MoE.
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

/// The two intermediate activations [`HcBlock::mix`] computes before the
/// sigmoid gate collapses them: the grouped RMS-normed/gamma-scaled residual
/// (`norm`, the oracle's `hc_norm`) and the pre-sigmoid gate (`gate`, the
/// oracle's `hc_gate`). Both are stored one token at a time, each token's
/// `hc_dim` slice already in `[n_embd, hc]` column-major order, so
/// concatenating them is the oracle's flattened `[hc_dim, n_tokens]` tensor.
///
/// Only the oracle-trace path (`run_impl` with a `Some` trace) fills this; a
/// production forward passes no trace and constructs none.
#[derive(Debug, Default)]
struct HcMixTrace {
    norm: Vec<f32>,
    gate: Vec<f32>,
}

impl HcBlock {
    /// Assemble a block from its stored weights.
    ///
    /// `norm_weight` is the grouped `[n_embd, hc]` gamma in any of
    /// F32/F16/BF16, either as the 2D `[n_embd, hc]` shape or the 1D
    /// `[n_embd * hc]` form the checkpoint stores (see
    /// [`grouped_gamma`]); `n_embd` and `hc` come from the model config and
    /// both forms are validated against them. A quantized gamma is refused.
    /// The projections keep their native dtype — [`Linear::forward`]
    /// dispatches to the quantized kernel as needed. The shapes are
    /// cross-checked so a transposed `down`/`up` fails at load rather than
    /// producing plausible garbage.
    pub fn new(
        norm_weight: Tensor,
        n_embd: usize,
        hc: usize,
        eps: f32,
        down: Linear,
        up: Linear,
        inject: Option<Linear>,
    ) -> ModelResult<Self> {
        let norm = grouped_gamma(&norm_weight, "hc norm weight", n_embd, hc, eps)?;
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
            // `grouped_gamma` has already flattened the gamma to `[hc_dim]`
            // with `hidden_size = n_embd` in the loader's GGUF column-major
            // order (gamma(e, c) at `c * n_embd + e`).
            norm,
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
        self.mix_inner(residual, hc, backend, None)
    }

    /// [`mix`](Self::mix) with the oracle-trace capture sink. `capture` is
    /// only ever `Some` from [`Qwen4ExpModel::run_with_trace`]; production
    /// forwards pass `None`, so the extra writes are skipped and the
    /// arithmetic below is byte-for-byte the production path.
    fn mix_inner(
        &self,
        residual: &Tensor,
        hc: usize,
        backend: &dyn Backend,
        mut capture: Option<&mut HcMixTrace>,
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
                if let Some(cap) = capture.as_mut() {
                    cap.norm.extend_from_slice(&xn);
                }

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
                if let Some(cap) = capture.as_mut() {
                    cap.gate.extend_from_slice(gate_data);
                }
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

/// Device seam for the per-layer compute, mirroring `V41DenseAttnHook`:
/// [`qwen4exp_forward_range`] stays the single orchestrator (CPU and GPU share
/// one control flow), and a fused engine overrides the hyper-connection
/// read/write, the GDN recurrence, dense attention and the MoE with its device
/// blocks. The default methods are the host path, so a `None` hook (every
/// production caller and the oracle-trace harness) is byte-identical to the
/// pre-hook forward.
///
/// `hc_mix`/`hc_combine` take `&mut self` because a fused implementor owns a
/// device scratch arena it copies the residual into and out of; a stateless
/// host implementor ignores the mutability.
pub trait Qwen4ExpHcHook {
    /// Read `(mixed, inject)` (`[n_embd, T]`, `[hc, T]`) out of the
    /// `[n_embd, hc, T]` residual using `block`. Default: the host path.
    fn hc_mix(
        &mut self,
        block: &HcBlock,
        residual: &Tensor,
        hc: usize,
        backend: &dyn Backend,
    ) -> ModelResult<(Tensor, Tensor)> {
        block.mix_inner(residual, hc, backend, None)
    }

    /// Write the `[n_embd, T]` `block_out` back into the residual with the
    /// per-stream scatter weights from `inject` (`[hc, T]`). Default: the
    /// host path.
    fn hc_combine(
        &mut self,
        residual: &Tensor,
        block_out: &Tensor,
        inject: &Tensor,
        hc: usize,
        backend: &dyn Backend,
    ) -> ModelResult<Tensor> {
        hc_combine(residual, block_out, inject, hc, backend)
    }

    /// Run one GDN token-mixer block (`DeltaNetLayer`) on the device for
    /// `mixed` (`[n_embd, T]`), returning the block output `[n_embd, T]`.
    ///
    /// `layer_idx` is the layer's position in the slice being forwarded, the
    /// same key `mixer_forward` uses for `state`/`recurrent`. Returning
    /// `Ok(None)` means "no device path here": the caller then falls back to
    /// the host `DeltaNetLayer::forward` loop. The default is `Ok(None)`, so a
    /// `None` hook and every host-only implementor stay byte-identical to the
    /// pre-hook forward.
    fn gdn_forward(
        &mut self,
        layer_idx: usize,
        delta: &DeltaNetLayer,
        mixed: &Tensor,
        backend: &dyn Backend,
    ) -> ModelResult<Option<Tensor>> {
        let _ = (layer_idx, delta, mixed, backend);
        Ok(None)
    }

    /// Run one dense-attention token-mixer block (`Qwen4ExpAttention`, no QSA
    /// indexer) on the device for `mixed` (`[n_embd, T]`), returning the block
    /// output `[n_embd, T]`.
    ///
    /// `layer_idx` is the layer's position in the slice being forwarded, the
    /// same key `mixer_forward` uses for `state`. `base_pos` is the absolute
    /// position of the chunk's first token and `inv_freq` the layer's RoPE
    /// inverse-frequency table. Returning `Ok(None)` means "no device path
    /// here": the caller then falls back to the host `mixer_forward` (including
    /// every QSA/indexer layer, which stays host-only). The default is
    /// `Ok(None)`, so a `None` hook and every host-only implementor stay
    /// byte-identical to the pre-hook forward.
    fn attn_forward(
        &mut self,
        layer_idx: usize,
        attn: &Qwen4ExpAttention,
        mixed: &Tensor,
        base_pos: usize,
        inv_freq: &[f32],
        backend: &dyn Backend,
    ) -> ModelResult<Option<Tensor>> {
        let _ = (layer_idx, attn, mixed, base_pos, inv_freq, backend);
        Ok(None)
    }

    /// Run one MoE FFN block on the device for `mixed` (`[n_embd, T]`),
    /// returning the block output `[n_embd, T]`. `n` is the token count.
    /// Returning `Ok(None)` means "no device path here": the caller falls back
    /// to the host [`moe_forward`]. The default is `Ok(None)`, so a `None` hook
    /// and every host-only implementor stay byte-identical to the pre-hook
    /// forward.
    fn moe_forward(
        &mut self,
        layer_idx: usize,
        ffn: &FfnLayer,
        mixed: &Tensor,
        n: usize,
        backend: &dyn Backend,
    ) -> ModelResult<Option<Tensor>> {
        let _ = (layer_idx, ffn, mixed, n, backend);
        Ok(None)
    }
}

/// One captured `qwen4exp` activation from [`Qwen4ExpModel::run_with_trace`].
///
/// `data` is flattened in **column-major order** (dim 0 fastest), which
/// is the layout the oracle's `cb(name, il)` tensors dump, so `data[i]` lines
/// up element-for-element with the oracle's `index` `i` for the same tensor.
// The fields are populated by `run_impl`'s capture path on every build but
// read only by the `cfg(test)` oracle-trace harness, so a normal `cargo build`
// sees them as write-only. Kept un-gated so `run_impl` keeps a single body.
#[allow(dead_code)]
#[derive(Debug)]
pub(crate) struct Qwen4ExpTrace {
    /// The oracle's capture name (`hc_norm`, `hc_gate`, `hc_mixed`,
    /// `hc_inject`, `hc_combine`, `linear_attn_out`/`attn_output`,
    /// `ffn_out`, `result_norm`).
    pub name: &'static str,
    /// Layer index, or `-1` for the head (`result_norm`).
    pub layer: i32,
    /// Call site: `mix_attn`/`mix_ffn` (the two `hc_mix` invocations), `mixer`
    /// (token-mixer output), `combine_attn`/`combine_ffn`, or `head`. The
    /// oracle reuses `hc_norm`..`hc_inject` for both `hc_mix` calls, so this
    /// is what disambiguates them when two `(name, layer)` rows exist.
    pub phase: &'static str,
    /// `[hc_dim * n_tokens]` (or the tensor's own flattened length).
    pub data: Vec<f32>,
}

/// Flatten a `[rows, cols]` row-major tensor (`data[r * cols + c]`) into
/// column-major order (`flat[c * rows + r]`), i.e. dim 0 fastest.
fn flatten_ggml_2d(data: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * cols];
    for c in 0..cols {
        for r in 0..rows {
            out[c * rows + r] = data[r * cols + c];
        }
    }
    out
}

/// Flatten the `[n_embd, hc, T]` residual, stored row-major as
/// `data[(e * hc + c) * t + token]`, into column-major order
/// `e + n_embd * c + n_embd * hc * token`.
fn flatten_ggml_hc(data: &[f32], n_embd: usize, hc: usize, t: usize) -> Vec<f32> {
    let hc_dim = n_embd * hc;
    let mut out = vec![0.0f32; hc_dim * t];
    for token in 0..t {
        for c in 0..hc {
            for e in 0..n_embd {
                out[token * hc_dim + c * n_embd + e] = data[(e * hc + c) * t + token];
            }
        }
    }
    out
}

/// Decode a stored gamma/kernel to F32. F32 passes through; F16/BF16 are
/// decoded via the same helpers the safetensors loader uses. `name` labels
/// the dtype-mismatch error.
fn norm_weight_to_f32(t: &Tensor, name: &str) -> ModelResult<Tensor> {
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
            // Preserve the source name. `require_hc_residency` resolves the
            // gamma in the device store by name, so dropping it here made an
            // F16/BF16 gamma fail as "no tensor name" and silently degrade the
            // fused engine instead of finding the resident weight.
            Ok(Tensor::from_f32(&vals, t.shape().to_vec())?
                .with_name(t.name().unwrap_or(name).to_string()))
        }
        other => Err(unsupported_host_dtype(name, other)),
    }
}

/// The error for a tensor that must be F32/F16/BF16 to be decoded on the host.
/// `TensorDTypeMismatch` carries a single `expected` dtype, so it cannot name
/// the three accepted ones; this reports them explicitly.
fn unsupported_host_dtype(name: &str, got: DType) -> ModelError {
    ModelError::ConfigError(format!(
        "{name} must be F32, F16 or BF16 to decode on the host, got {got:?}"
    ))
}

// ---------------------------------------------------------------------------
// PLE (per-layer embedding / n-gram) lookup and injection
// ---------------------------------------------------------------------------

/// Row-addressed slice of the model's shared PLE embedding table
/// (`per_layer_token_embd`).
///
/// The table holds one `row_width`-long row per hash bucket across every
/// head; the hash picks `n_heads` rows per token and concatenates them. It
/// is large and read by row, so it stays memory-mapped: [`from_gguf`] keeps
/// the `Arc<GgufFile>` alive and [`gather`] decodes only the requested rows.
/// It must never be uploaded to a backend or copied whole into RAM.
///
/// [`from_gguf`]: PleTable::from_gguf
/// [`gather`]: PleTable::gather
#[derive(Debug)]
pub struct PleTable {
    rows: usize,
    row_width: usize,
    dtype: DType,
    storage: PleStorage,
}

#[derive(Debug)]
enum PleStorage {
    /// Owned bytes: only [`PleTable::from_bytes`] (a test constructor) builds
    /// this; production tables always borrow the GGUF mapping.
    #[cfg(test)]
    Owned(Vec<u8>),
    /// A byte range of a retained GGUF mapping; `file` keeps the map alive.
    Mapped {
        file: Arc<GgufFile>,
        shard: usize,
        offset: u64,
        len: usize,
    },
}

impl PleStorage {
    fn bytes(&self) -> Option<&[u8]> {
        match self {
            #[cfg(test)]
            Self::Owned(v) => Some(v),
            Self::Mapped {
                file,
                shard,
                offset,
                len,
            } => file.tensor_slice(*shard, *offset, *len),
        }
    }
}

impl PleTable {
    /// Wrap owned row bytes. `row_width` is the per-row element count; the
    /// byte length must hold a whole number of rows. F32/F16/BF16 only.
    /// `#[cfg(test)]` on purpose: production tables come from the GGUF mapping
    /// via [`from_gguf`](Self::from_gguf), so there is no non-test caller.
    #[cfg(test)]
    pub fn from_bytes(bytes: Vec<u8>, row_width: usize, dtype: DType) -> ModelResult<Self> {
        if row_width == 0 {
            return Err(ModelError::ConfigError(
                "PLE table row_width must be nonzero".into(),
            ));
        }
        if !matches!(dtype, DType::F32 | DType::F16 | DType::BF16) {
            return Err(unsupported_host_dtype("per_layer_token_embd", dtype));
        }
        let row_bytes = dtype.size_for_elements(row_width);
        if row_bytes == 0 || !bytes.len().is_multiple_of(row_bytes) {
            return Err(ModelError::TensorShapeMismatch {
                name: "per_layer_token_embd".into(),
                expected: vec![row_width, 0],
                got: vec![row_width, bytes.len() / row_bytes.max(1)],
            });
        }
        Ok(Self {
            rows: bytes.len() / row_bytes,
            row_width,
            dtype,
            storage: PleStorage::Owned(bytes),
        })
    }

    /// Borrow `per_layer_token_embd` from a retained GGUF mapping (no bytes
    /// copied). GGUF stores it `[row_width, rows]` with `ne0` first.
    pub fn from_gguf(file: Arc<GgufFile>, name: &str) -> ModelResult<Self> {
        let (resolved, info) = file
            .data
            .get_tensor_resolved(name)
            .ok_or_else(|| ModelError::MissingTensor(name.to_string()))?;
        let resolved = resolved.to_string();
        let dims: Vec<usize> = info.dims.iter().map(|&d| d as usize).collect();
        let (shard, offset, len) = (info.shard as usize, info.offset, info.data_size());
        let dtype = DType::from(info.dtype);
        if dims.len() != 2 {
            return Err(ModelError::TensorShapeMismatch {
                name: resolved,
                expected: vec![0, 0],
                got: dims,
            });
        }
        let (row_width, rows) = (dims[0], dims[1]);
        if row_width == 0 || rows == 0 {
            return Err(ModelError::ConfigError(format!(
                "PLE table {resolved} has a zero dimension {row_width}x{rows}"
            )));
        }
        if !matches!(dtype, DType::F32 | DType::F16 | DType::BF16) {
            return Err(unsupported_host_dtype(&resolved, dtype));
        }
        Ok(Self {
            rows,
            row_width,
            dtype,
            storage: PleStorage::Mapped {
                file,
                shard,
                offset,
                len,
            },
        })
    }

    /// Number of rows in the table.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Elements per row (`embedding_length_per_layer_input`).
    pub fn row_width(&self) -> usize {
        self.row_width
    }

    /// Decode `row_indices` into `out`, row-major: row `i` lands at
    /// `out[i * row_width..(i + 1) * row_width]`. F16/BF16 are converted to
    /// F32 on read. An index past the last row is an error, not a panic.
    pub fn gather(&self, row_indices: &[u32], out: &mut [f32]) -> ModelResult<()> {
        let expect = row_indices
            .len()
            .checked_mul(self.row_width)
            .ok_or_else(|| ModelError::ConfigError("PLE gather size overflows usize".into()))?;
        if out.len() != expect {
            return Err(ModelError::TensorShapeMismatch {
                name: "PLE gather output".into(),
                expected: vec![expect],
                got: vec![out.len()],
            });
        }
        let bytes = self
            .storage
            .bytes()
            .ok_or_else(|| ModelError::ConfigError("PLE table mapping is unavailable".into()))?;
        let row_bytes = self.dtype.size_for_elements(self.row_width);
        for (i, &row) in row_indices.iter().enumerate() {
            let row = row as usize;
            if row >= self.rows {
                return Err(ModelError::ConfigError(format!(
                    "PLE table row {row} out of range ({} rows)",
                    self.rows
                )));
            }
            let start = row * row_bytes;
            let src = bytes
                .get(start..start + row_bytes)
                .ok_or_else(|| ModelError::ConfigError("PLE table row is truncated".into()))?;
            let dst = &mut out[i * self.row_width..(i + 1) * self.row_width];
            decode_ple_row(src, self.dtype, dst)?;
        }
        Ok(())
    }
}

/// Decode one stored row into `dst` (F32/F16/BF16). Reads via
/// `from_le_bytes`, so an unaligned mmap offset is fine.
fn decode_ple_row(src: &[u8], dtype: DType, dst: &mut [f32]) -> ModelResult<()> {
    match dtype {
        DType::F32 => {
            for (d, c) in dst.iter_mut().zip(src.as_chunks::<4>().0) {
                *d = f32::from_le_bytes(*c);
            }
        }
        DType::F16 => {
            for (d, c) in dst.iter_mut().zip(src.as_chunks::<2>().0) {
                *d = half::f16::from_le_bytes(*c).to_f32();
            }
        }
        DType::BF16 => {
            for (d, c) in dst.iter_mut().zip(src.as_chunks::<2>().0) {
                *d = half::bf16::from_le_bytes(*c).to_f32();
            }
        }
        other => return Err(unsupported_host_dtype("per_layer_token_embd", other)),
    }
    Ok(())
}

/// The PLE n-gram hash constants, host-side because the hash is a 64-bit
/// multiply/xor mix the tensor ops do not express.
#[derive(Debug, Clone)]
pub struct PleHashGeometry {
    /// N-gram length; the hash walks `n = 2..=ngram_size`.
    pub ngram_size: usize,
    /// Heads hashed per n-gram.
    pub heads_per_ngram: usize,
    /// Multiplier per context position (length `ngram_size`).
    pub layer_multipliers: Vec<u64>,
    /// Row offset per head.
    pub head_offsets: Vec<u32>,
    /// Row count per head; the hash takes `mixed % head_vocab_sizes[h]`.
    pub head_vocab_sizes: Vec<u32>,
    /// Token id that truncates the window.
    pub eos_token_id: u32,
}

impl PleHashGeometry {
    /// `(ngram_size - 1) * heads_per_ngram` rows per token.
    pub fn n_heads(&self) -> usize {
        self.ngram_size
            .saturating_sub(1)
            .saturating_mul(self.heads_per_ngram)
    }

    /// Build the geometry from a parsed [`Qwen4ExpConfig`]. The parse step
    /// already validated the lengths and bounds; this only re-labels them.
    ///
    /// [`Qwen4ExpConfig`]: crate::model::config::Qwen4ExpConfig
    pub fn from_config(cfg: &crate::model::config::Qwen4ExpConfig) -> Self {
        Self {
            ngram_size: cfg.ple_ngram_size,
            heads_per_ngram: cfg.ple_heads_per_ngram,
            layer_multipliers: cfg.ple_layer_multipliers.clone(),
            head_offsets: cfg.ple_head_offsets.clone(),
            head_vocab_sizes: cfg.ple_head_vocab_sizes.clone(),
            eos_token_id: cfg.ple_eos_token_id,
        }
    }

    /// Row index per head for one position.
    ///
    /// `window[0]` is the token itself and `window[s]` is `s` positions back;
    /// a short window is EOS-padded, and the first EOS among the predecessors
    /// (slots `>= 1`) truncates every older slot to EOS. Slot 0 is the current
    /// token and is kept even when it is EOS. Then
    /// `mixed_n = t0*m0 ^ ... ^ t_{n-1}*m_{n-1}` (recomputed per `n`, so the
    /// bigram is the trigram's first two terms) and
    /// `row_h = mixed % vocab[h] + offset[h]`.
    pub fn row_indices(&self, window: &[u32]) -> ModelResult<Vec<u32>> {
        let n = self.ngram_size;
        let n_heads = self.n_heads();
        if n < 2 || self.heads_per_ngram == 0 {
            return Err(ModelError::ConfigError(
                "PLE hash geometry has no n-gram heads".into(),
            ));
        }
        if self.layer_multipliers.len() < n {
            return Err(ModelError::ConfigError(format!(
                "PLE layer_multipliers has {} entries for an n-gram of {n}",
                self.layer_multipliers.len()
            )));
        }
        // Only the first `n_heads` entries are read; an array longer than
        // the head count is accepted and its tail ignored.
        if self.head_offsets.len() < n_heads || self.head_vocab_sizes.len() < n_heads {
            return Err(ModelError::ConfigError(format!(
                "PLE head arrays must have at least {n_heads} entries"
            )));
        }
        if self.head_vocab_sizes[..n_heads].contains(&0) {
            return Err(ModelError::ConfigError(
                "PLE head vocab size must be nonzero".into(),
            ));
        }

        let eos = self.eos_token_id;
        let mut ctx = vec![0u32; n];
        // Slot 0 is the current token and is always kept as-is, even when it is
        // EOS: the oracle's cut walks the predecessors only (the committed
        // `[1, 2]` probe, whose second token is EOS, pins this).
        ctx[0] = window.first().copied().unwrap_or(eos);
        // Scanning predecessor slots oldest-last, the first EOS truncates every
        // older slot to EOS; a missing predecessor (short window) reads as EOS.
        let mut cut = false;
        for (s, slot) in ctx.iter_mut().enumerate().take(n).skip(1) {
            let t = window.get(s).copied().unwrap_or(eos);
            cut = cut || t == eos;
            *slot = if cut { eos } else { t };
        }

        let mut rows = vec![0u32; n_heads];
        for nn in 2..=n {
            let mut mixed = (ctx[0] as u64).wrapping_mul(self.layer_multipliers[0]);
            for (j, &t) in ctx.iter().enumerate().take(nn).skip(1) {
                mixed ^= (t as u64).wrapping_mul(self.layer_multipliers[j]);
            }
            let base = (nn - 2) * self.heads_per_ngram;
            for g in 0..self.heads_per_ngram {
                let h = base + g;
                rows[h] =
                    (mixed % u64::from(self.head_vocab_sizes[h])) as u32 + self.head_offsets[h];
            }
        }
        Ok(rows)
    }
}

/// Grouped RMSNorm over a flat `[hc * n_embd]` vector whose stream `c`
/// occupies `c * n_embd..(c + 1) * n_embd`, the order the projections emit.
/// `gamma` is the `[n_embd, hc]` weight flattened GGUF column-major
/// (`gamma(e, c)` at `c * n_embd + e`), so it indexes the same stream-major
/// slot as `x`.
fn grouped_norm(x: &[f32], gamma: &[f32], n_embd: usize, hc: usize, eps: f32, out: &mut [f32]) {
    for c in 0..hc {
        let base = c * n_embd;
        let mut sum_sq = 0.0f32;
        for e in 0..n_embd {
            let v = x[base + e];
            sum_sq += v * v;
        }
        let inv_rms = 1.0 / (sum_sq / n_embd as f32 + eps).sqrt();
        for e in 0..n_embd {
            out[base + e] = x[base + e] * inv_rms * gamma[base + e];
        }
    }
}

/// Depthwise causal conv, dilated by the n-gram size, as a sum of shifted
/// copies.
///
/// `normalized` and `out` are `[tokens, channels]`; `history` is
/// `[channels, hist]` (`hist = (kernel - 1) * dilation` positions, oldest
/// first) and `taps` is the raw GGUF `[kernel, channels]` kernel with
/// `ne0 = kernel` fastest, i.e. `taps[ch * kernel + k]`. The history is the
/// front of the padded signal, so
/// `out[ch, t] = sum_k taps[ch, k] * full[ch, k * dilation + t]`.
fn depthwise_conv_dilated(
    normalized: &[f32],
    history: &[f32],
    channels: usize,
    kernel: usize,
    dilation: usize,
    taps: &[f32],
    out: &mut [f32],
) -> ModelResult<()> {
    if channels == 0 || kernel == 0 {
        return Err(ModelError::ConfigError(
            "PLE conv requires nonzero channels and kernel".into(),
        ));
    }
    if !normalized.len().is_multiple_of(channels) || out.len() != normalized.len() {
        return Err(ModelError::TensorShapeMismatch {
            name: "PLE conv".into(),
            expected: vec![normalized.len()],
            got: vec![out.len()],
        });
    }
    if taps.len() != kernel * channels {
        return Err(ModelError::ConfigError(format!(
            "PLE conv kernel has {} taps, expected {}",
            taps.len(),
            kernel * channels
        )));
    }
    let hist = (kernel - 1) * dilation;
    if history.len() != hist * channels {
        return Err(ModelError::ConfigError(format!(
            "PLE conv history has {} values, expected {}",
            history.len(),
            hist * channels
        )));
    }
    let tokens = normalized.len() / channels;
    for t in 0..tokens {
        for ch in 0..channels {
            let mut acc = 0.0f32;
            for k in 0..kernel {
                let i = k * dilation + t;
                let v = if i < hist {
                    history[ch * hist + i]
                } else {
                    normalized[(i - hist) * channels + ch]
                };
                acc += taps[ch * kernel + k] * v;
            }
            out[t * channels + ch] = acc;
        }
    }
    Ok(())
}

/// Floor under the signed-square-root magnitude of the PLE per-stream gate dot
/// product. The gate clamps `|dot|` to this before the signed sqrt so an
/// exactly-zero dot yields a defined gate instead of a zero gradient.
const PLE_GATE_MAG_FLOOR: f32 = 1e-6;

/// One PLE module: the `ple_key`/`ple_value` projections, the three grouped
/// `[n_embd, hc]` norms and the depthwise `ple_conv1d` kernel that fuse the
/// gathered n-gram rows into the widened residual.
#[derive(Debug)]
pub struct PleLayer {
    /// `[n_embd, hc * n_embd]`, gathers the concatenated rows to `hc * n_embd`.
    pub key: Linear,
    /// `[n_embd, n_embd]`, the value broadcast over the streams.
    pub value: Linear,
    /// `[n_embd, hc]` gamma for the gathered key (flattened).
    pub norm_key: RMSNorm,
    /// `[n_embd, hc]` gamma for the residual query (flattened).
    pub norm_query: RMSNorm,
    /// `[n_embd, hc]` gamma before the conv (flattened).
    pub norm_conv: RMSNorm,
    /// `[kernel, hc * n_embd]` depthwise conv kernel, decoded to F32.
    pub conv1d: Tensor,
    n_embd: usize,
    hc: usize,
    kernel: usize,
}

impl PleLayer {
    /// Assemble the module from its stored weights. The three gammas are the
    /// grouped `[n_embd, hc]` shape in any of F32/F16/BF16, either 2D or the
    /// 1D reshaped form the checkpoint stores (see [`grouped_gamma`]); `n_embd` and `hc`
    /// come from the model config. A quantized gamma is refused. Shapes are
    /// cross-checked so a transposed weight fails at load, not on the first
    /// forward.
    // The six stored weights, the config's grouped-gamma `(n_embd, hc)` and
    // `eps` are independent inputs; bundling them would only rename the args.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        key: Linear,
        value: Linear,
        norm_key: Tensor,
        norm_query: Tensor,
        norm_conv: Tensor,
        conv1d: Tensor,
        n_embd: usize,
        hc: usize,
        eps: f32,
    ) -> ModelResult<Self> {
        let norm_key = grouped_gamma(&norm_key, "ple_norm_key", n_embd, hc, eps)?;
        let norm_query = grouped_gamma(&norm_query, "ple_norm_query", n_embd, hc, eps)?;
        let norm_conv = grouped_gamma(&norm_conv, "ple_norm_conv", n_embd, hc, eps)?;
        let hc_dim = n_embd.checked_mul(hc).ok_or_else(|| {
            ModelError::ConfigError("PLE layer: n_embd * hc overflows usize".into())
        })?;
        if key.in_features != n_embd || key.out_features != hc_dim {
            return Err(ModelError::TensorShapeMismatch {
                name: "ple_key weight".into(),
                expected: vec![n_embd, hc_dim],
                got: key.weight.shape().to_vec(),
            });
        }
        if value.in_features != n_embd || value.out_features != n_embd {
            return Err(ModelError::TensorShapeMismatch {
                name: "ple_value weight".into(),
                expected: vec![n_embd, n_embd],
                got: value.weight.shape().to_vec(),
            });
        }
        let conv1d = norm_weight_to_f32(&conv1d, "ple_conv1d")?;
        if conv1d.ndim() != 2 || conv1d.shape()[0] == 0 || conv1d.shape()[1] != hc_dim {
            return Err(ModelError::TensorShapeMismatch {
                name: "ple_conv1d weight".into(),
                expected: vec![0, hc_dim],
                got: conv1d.shape().to_vec(),
            });
        }
        let kernel = conv1d.shape()[0];
        Ok(Self {
            key,
            value,
            norm_key,
            norm_query,
            norm_conv,
            conv1d,
            n_embd,
            hc,
            kernel,
        })
    }

    /// Inject the gathered PLE rows into `res_hc` (`[n_embd, hc, T]`) and
    /// return the widened residual.
    ///
    /// `row_indices` is `n_heads * T`, token-major (`token t`'s rows at
    /// `t * n_heads..(t + 1) * n_heads`); `head_dim = n_embd / n_heads` is
    /// `table.row_width()` and the concatenated rows fill `n_embd`.
    /// `conv_history` is the previous tokens' normalized signal laid out
    /// `[hc * n_embd, hist]` channel-major (`ch * hist + p`, oldest first)
    /// with `hist = (kernel - 1) * dilation`; a sequence's first chunk passes
    /// a zero-initialized buffer of that full length (a fresh `PleHistory`).
    /// `dilation` is the n-gram size.
    pub fn forward(
        &self,
        table: &PleTable,
        row_indices: &[u32],
        res_hc: &Tensor,
        conv_history: &[f32],
        dilation: usize,
        backend: &dyn Backend,
    ) -> ModelResult<Tensor> {
        Ok(self
            .forward_with_norm(table, row_indices, res_hc, conv_history, dilation, backend)?
            .0)
    }

    /// As [`forward`](Self::forward), but also returns the per-token
    /// normalized signal `[n_tokens, hc * n_embd]` (token-major) that feeds
    /// the dilated conv. A chunked forward persists the tail of this signal
    /// as the next chunk's `conv_history`.
    pub fn forward_with_norm(
        &self,
        table: &PleTable,
        row_indices: &[u32],
        res_hc: &Tensor,
        conv_history: &[f32],
        dilation: usize,
        backend: &dyn Backend,
    ) -> ModelResult<(Tensor, Vec<f32>)> {
        let shape = res_hc.shape();
        if shape.len() != 3 || shape[1] != self.hc || shape[0] != self.n_embd {
            return Err(ModelError::TensorShapeMismatch {
                name: "ple residual".into(),
                expected: vec![self.n_embd, self.hc, 0],
                got: shape.to_vec(),
            });
        }
        let n_tokens = shape[2];
        let (n_embd, hc) = (self.n_embd, self.hc);
        let hc_dim = n_embd * hc;
        let head_dim = table.row_width();
        if head_dim == 0 || !n_embd.is_multiple_of(head_dim) {
            return Err(ModelError::TensorShapeMismatch {
                name: "PLE table row width".into(),
                expected: vec![n_embd],
                got: vec![head_dim],
            });
        }
        let n_heads = n_embd / head_dim;
        let want_rows = n_heads.checked_mul(n_tokens).ok_or_else(|| {
            ModelError::ConfigError("PLE forward: n_heads * T overflows usize".into())
        })?;
        if row_indices.len() != want_rows {
            return Err(ModelError::TensorShapeMismatch {
                name: "PLE row indices".into(),
                expected: vec![want_rows],
                got: vec![row_indices.len()],
            });
        }

        let res = res_hc.as_f32()?;
        let gamma_key = self.norm_key.weight.as_f32()?;
        let gamma_query = self.norm_query.weight.as_f32()?;
        let gamma_conv = self.norm_conv.weight.as_f32()?;
        let taps = self.conv1d.as_f32()?;
        let eps = self.norm_key.eps;

        let mut emb = Tensor::zeros(vec![n_embd], DType::F32);
        let mut key = Tensor::zeros(vec![hc_dim], DType::F32);
        let mut value = Tensor::zeros(vec![n_embd], DType::F32);

        // Reused per token; the two `*_seq` buffers keep each token's signal
        // for the cross-token conv and the final add.
        let mut gathered = vec![0.0f32; n_embd];
        let mut hidden_c = vec![0.0f32; hc_dim];
        let mut key_n = vec![0.0f32; hc_dim];
        let mut query_n = vec![0.0f32; hc_dim];
        let mut gated = vec![0.0f32; hc_dim];
        let mut gate = vec![0.0f32; hc];
        let mut gated_seq = vec![0.0f32; hc_dim * n_tokens];
        let mut normalized_seq = vec![0.0f32; hc_dim * n_tokens];
        let mut conv_seq = vec![0.0f32; hc_dim * n_tokens];
        let inv_sqrt_n = 1.0 / (n_embd as f32).sqrt();

        for t in 0..n_tokens {
            table.gather(&row_indices[t * n_heads..(t + 1) * n_heads], &mut gathered)?;
            emb.as_f32_mut()?.copy_from_slice(&gathered);
            self.key.forward(&emb, &mut key, backend)?;
            self.value.forward(&emb, &mut value, backend)?;

            // Query the residual stream by (e, c) at our row-major
            // [n_embd, hc, T] slot (e * hc + c) * T + t; repack to the
            // stream-major order grouped_norm expects.
            for c in 0..hc {
                for e in 0..n_embd {
                    hidden_c[c * n_embd + e] = res[(e * hc + c) * n_tokens + t];
                }
            }
            grouped_norm(key.as_f32()?, gamma_key, n_embd, hc, eps, &mut key_n);
            grouped_norm(&hidden_c, gamma_query, n_embd, hc, eps, &mut query_n);

            // Per-stream dot product, scaled; signed square root before the
            // sigmoid.
            for (c, g) in gate.iter_mut().enumerate() {
                let mut s = 0.0f32;
                for e in 0..n_embd {
                    s += key_n[c * n_embd + e] * query_n[c * n_embd + e];
                }
                s *= inv_sqrt_n;
                let mag = s.abs().max(PLE_GATE_MAG_FLOOR).sqrt();
                let signed = if s.is_sign_negative() { -mag } else { mag };
                *g = 1.0 / (1.0 + (-signed).exp());
            }

            let v = value.as_f32()?;
            for c in 0..hc {
                for e in 0..n_embd {
                    gated[c * n_embd + e] = v[e] * gate[c];
                }
            }
            gated_seq[t * hc_dim..(t + 1) * hc_dim].copy_from_slice(&gated);
            grouped_norm(
                &gated,
                gamma_conv,
                n_embd,
                hc,
                eps,
                &mut normalized_seq[t * hc_dim..(t + 1) * hc_dim],
            );
        }

        depthwise_conv_dilated(
            &normalized_seq,
            conv_history,
            hc_dim,
            self.kernel,
            dilation,
            taps,
            &mut conv_seq,
        )?;

        let mut out = Tensor::zeros(vec![n_embd, hc, n_tokens], DType::F32);
        let out_data = out.as_f32_mut()?;
        for t in 0..n_tokens {
            for c in 0..hc {
                for e in 0..n_embd {
                    let idx = (e * hc + c) * n_tokens + t;
                    let ch = e + c * n_embd;
                    let x = conv_seq[t * hc_dim + ch];
                    out_data[idx] = res[idx] + gated_seq[t * hc_dim + ch] + x / (1.0 + (-x).exp());
                }
            }
        }
        Ok((out, normalized_seq))
    }
}

/// Decode a grouped `[n_embd, hc]` gamma and store it flattened for
/// [`grouped_norm`], matching [`HcBlock`]: column-major,
/// `hidden_size = n_embd`.
///
/// Two on-disk forms are accepted, because the converters emit both:
///
/// * the 2D `[n_embd, hc]` shape, and
/// * the 1D `[n_embd * hc]` form — the real Q4_K_M checkpoint stores every
///   grouped gamma this way.
///
/// The 1D form is only a reshape of the same column-major bytes, so the
/// `(n_embd, hc)` split is taken from the model config (`hidden_size`,
/// `qwen4exp.hyper_connection.count`) and validated: a flattened length that
/// is not exactly `n_embd * hc`, or a 2D gamma whose dims differ from the
/// config, is refused rather than silently reinterpreted. F32 inputs are only
/// reshaped (an Arc refcount bump, no data copy); F16/BF16 are decoded once.
fn grouped_gamma(
    t: &Tensor,
    name: &str,
    n_embd: usize,
    hc: usize,
    eps: f32,
) -> ModelResult<RMSNorm> {
    if n_embd == 0 || hc == 0 {
        return Err(ModelError::ConfigError(format!(
            "{name}: grouped gamma needs a nonzero n_embd and hc"
        )));
    }
    let hc_dim = n_embd
        .checked_mul(hc)
        .ok_or_else(|| ModelError::ConfigError(format!("{name}: n_embd * hc overflows usize")))?;
    let w = norm_weight_to_f32(t, name)?;
    let ok = match w.ndim() {
        1 => w.shape()[0] == hc_dim,
        2 => w.shape()[0] == n_embd && w.shape()[1] == hc,
        _ => false,
    };
    if !ok {
        return Err(ModelError::TensorShapeMismatch {
            name: name.into(),
            expected: vec![n_embd, hc],
            got: t.shape().to_vec(),
        });
    }
    Ok(RMSNorm {
        weight: w.reshape(vec![hc_dim])?,
        eps,
        hidden_size: n_embd,
    })
}

// ---------------------------------------------------------------------------
// QSA (Qwen Sparse Attention) indexer and its per-sequence cache
// ---------------------------------------------------------------------------

/// The causal tail is always visible: every block at or past the query's own
/// (incomplete) block — plus the spare block that holds its unpooled cells —
/// is biased by this finite amount, so the tail outranks any pooled block
/// score without ever meeting a `-inf`.
const QSA_TAIL_BIAS: f32 = 1e9;

/// Reusable per-call scratch for [`Qwen4ExpAttn`]'s indexer, so the hot path
/// does not heap-allocate its projection outputs and RoPE staging on every
/// token of every QSA layer.
#[derive(Debug)]
pub struct QsaScratch {
    /// `index_k_proj` output `[index_head_dim]`.
    k_raw: Tensor,
    /// `index_q_proj` output `[index_n_heads * index_head_dim]`.
    q: Tensor,
    /// One block's mean-pooled key `[index_head_dim]`.
    pooled: Tensor,
    /// RoPE staging `[1, 1, index_rope_dims]` (one row at a time).
    rope: Tensor,
    /// Selection-bias staging `[n_kv]`, reused across tokens so the QSA top-k
    /// does not reallocate it on every token.
    expanded: Vec<f32>,
}

impl QsaScratch {
    /// Allocate scratch for an indexer with `index_n_heads` heads of
    /// `index_head_dim` and `rope_dims` rotated dimensions per row.
    pub fn new(index_n_heads: usize, index_head_dim: usize, rope_dims: usize) -> Self {
        Self {
            k_raw: Tensor::zeros(vec![index_head_dim], DType::F32),
            q: Tensor::zeros(vec![index_n_heads * index_head_dim], DType::F32),
            pooled: Tensor::zeros(vec![index_head_dim], DType::F32),
            rope: Tensor::zeros(vec![1, 1, rope_dims.max(1)], DType::F32),
            expanded: Vec::new(),
        }
    }
}

/// One sequence's QSA caches: the ordinary attention key/value cache plus the
/// indexer key cache. They are written at the same cell index and share
/// [`n_kv`](Self::n_kv), so the indexer cache tracks the attention cache cell
/// for cell.
///
/// The indexer key is a single shared MQA head: `indexer_k` is
/// `[max_seq_len, index_head_dim]`, not per-head. It holds the **raw**
/// `index_k_proj` output; mean-pooling, norm and RoPE happen only when a
/// block is scored, never on the stored key.
#[derive(Debug)]
pub struct Qwen4ExpCache {
    /// `[num_kv_heads, max_seq_len, key_length]`.
    pub k: Tensor,
    /// `[num_kv_heads, max_seq_len, value_length]`.
    pub v: Tensor,
    /// `[max_seq_len, index_head_dim]` raw indexer keys, one shared head.
    pub indexer_k: Tensor,
    /// Cells written so far (`0..n_kv`). One counter for all three tensors,
    /// so a key and its indexer key always land in the same cell.
    pub n_kv: usize,
}

impl Qwen4ExpCache {
    /// Allocate caches for one sequence. `max_seq_len` fixes the number of
    /// cells; `n_kv` starts at zero.
    pub fn new(
        num_kv_heads: usize,
        key_length: usize,
        value_length: usize,
        index_head_dim: usize,
        max_seq_len: usize,
    ) -> ModelResult<Self> {
        if num_kv_heads == 0 || key_length == 0 || value_length == 0 {
            return Err(ModelError::ConfigError(
                "qwen4exp cache needs nonzero kv heads and key/value sizes".into(),
            ));
        }
        if index_head_dim == 0 {
            return Err(ModelError::ConfigError(
                "qwen4exp indexer cache needs a nonzero head dim".into(),
            ));
        }
        if max_seq_len == 0 {
            return Err(ModelError::ConfigError(
                "qwen4exp cache needs a nonzero max_seq_len".into(),
            ));
        }
        // The cache element counts are products of GGUF metadata, so check
        // them for overflow before `Tensor::zeros` (which panics on a shape
        // whose element count overflows).
        let cells = num_kv_heads.checked_mul(max_seq_len).ok_or_else(|| {
            ModelError::ConfigError("qwen4exp cache: kv_heads * max_seq_len overflows usize".into())
        })?;
        for (name, width) in [("key", key_length), ("value", value_length)] {
            cells.checked_mul(width).ok_or_else(|| {
                ModelError::ConfigError(format!(
                    "qwen4exp cache: {name} element count overflows usize"
                ))
            })?;
        }
        max_seq_len.checked_mul(index_head_dim).ok_or_else(|| {
            ModelError::ConfigError("qwen4exp indexer cache size overflows usize".into())
        })?;
        Ok(Self {
            k: Tensor::zeros(vec![num_kv_heads, max_seq_len, key_length], DType::F32),
            v: Tensor::zeros(vec![num_kv_heads, max_seq_len, value_length], DType::F32),
            indexer_k: Tensor::zeros(vec![max_seq_len, index_head_dim], DType::F32),
            n_kv: 0,
        })
    }

    /// Number of cells the caches can hold.
    pub fn max_seq_len(&self) -> usize {
        self.k.shape()[1]
    }

    /// Forget the sequence by rewinding the write cursor. Cells past `n_kv`
    /// are never read (`attend`/the indexer walk `0..n_kv`), so unlike the
    /// PLE history they need no zeroing, and the key/value bytes stay put for
    /// the next sequence to overwrite.
    pub fn reset(&mut self) {
        self.n_kv = 0;
    }
}

/// The QSA indexer for one attention layer: the query/key projections and
/// norms, the block budget and the RoPE geometry used to score pooled blocks.
/// (The type name is historical; the dense-attention layer it scores for is
/// [`Qwen4ExpAttention`], and this is not it.)
///
/// The block-granular top-k selection: one mean-pooled
/// indexer key scores each full block of `compress_ratio` cached tokens, every
/// token of a block inherits that score, and the top-k budget cuts on a block
/// boundary. The selection width is `min(n_kv, index_top_k + compress_ratio -
/// 1)` — whole blocks plus the incomplete tail.
///
/// This type implements the indexer and the selection only; [`attend`]
/// consumes the selection and re-applies the causal mask. Below the budget
/// `n_kv <= index_top_k + compress_ratio - 1`, [`select`](Self::select)
/// returns every cell, so attending densely is bit-identical to sparse
/// attention there.
#[derive(Debug)]
pub struct Qwen4ExpAttn {
    /// `[n_embd, index_n_heads * index_head_dim]`.
    pub index_q_proj: Linear,
    /// `[n_embd, index_head_dim]` — one shared MQA key head.
    pub index_k_proj: Linear,
    /// RMS norm over `index_head_dim`, applied per query head.
    pub index_q_norm: RMSNorm,
    /// RMS norm over `index_head_dim`, applied to a block's pooled key.
    pub index_k_norm: RMSNorm,
    /// Indexer query heads (`H_I`).
    pub index_n_heads: usize,
    /// Per-head / per-key dimension (`d_I`).
    pub index_head_dim: usize,
    /// Block budget (`attention.indexer.top_k`).
    pub index_top_k: usize,
    /// Block size in tokens (`attention.compress_ratios[layer]`), `1..=64`.
    pub compress_ratio: usize,
    /// Rotated dimensions at the **start** of each `index_head_dim` vector
    /// (`0` disables indexer RoPE; only the leading `n_rot` dims are rotated).
    pub index_rope_dims: usize,
    /// Precomputed inverse frequencies (`index_rope_dims / 2` entries) with
    /// the layer's `freq_scale` folded in.
    index_rope_inv_freq: Vec<f32>,
    /// NeoX half-split pairing when true, interleaved otherwise.
    index_rope_neox: bool,
}

impl Qwen4ExpAttn {
    /// Assemble an indexer from its stored weights and geometry, validating
    /// every shape so a transposed projection fails at load rather than
    /// producing a plausible-but-wrong selection.
    ///
    /// The indexer's RoPE uses the standard 1-D schedule
    /// [`build_standard_inv_freq`]; `rope.dimension_sections` does **not**
    /// enter it. A multi-axis RoPE keeps `theta_scale = base^(-2/n_dims)` for
    /// every axis and only reads a different position per section, so for a
    /// 1-D text position stream the sections are inert (see
    /// `build_standard_inv_freq`).
    // The geometry mirrors the checkpoint's flat metadata fields; a config
    // struct would only move the argument list, not shrink it.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        index_q_proj: Linear,
        index_k_proj: Linear,
        index_q_norm: RMSNorm,
        index_k_norm: RMSNorm,
        index_n_heads: usize,
        index_head_dim: usize,
        index_top_k: usize,
        compress_ratio: usize,
        index_rope_dims: usize,
        index_rope_base: f32,
        index_rope_freq_scale: f32,
        index_rope_neox: bool,
    ) -> ModelResult<Self> {
        if index_n_heads == 0 {
            return Err(ModelError::ConfigError(
                "qwen4exp indexer needs at least one head".into(),
            ));
        }
        if index_head_dim == 0 {
            return Err(ModelError::ConfigError(
                "qwen4exp indexer head dim must be nonzero".into(),
            ));
        }
        if index_top_k == 0 {
            return Err(ModelError::ConfigError(
                "qwen4exp indexer top_k must be nonzero".into(),
            ));
        }
        if !(1..=MAX_QSA_COMPRESS_RATIO as usize).contains(&compress_ratio) {
            return Err(ModelError::ConfigError(format!(
                "qwen4exp compress_ratio {compress_ratio} outside 1..={MAX_QSA_COMPRESS_RATIO}"
            )));
        }
        if index_q_proj.out_features != index_n_heads * index_head_dim {
            return Err(ModelError::TensorShapeMismatch {
                name: "indexer.q_proj".into(),
                expected: vec![index_q_proj.in_features, index_n_heads * index_head_dim],
                got: index_q_proj.weight.shape().to_vec(),
            });
        }
        if index_k_proj.out_features != index_head_dim {
            return Err(ModelError::TensorShapeMismatch {
                name: "indexer.k_proj".into(),
                expected: vec![index_k_proj.in_features, index_head_dim],
                got: index_k_proj.weight.shape().to_vec(),
            });
        }
        if index_q_norm.weight.shape() != [index_head_dim] {
            return Err(ModelError::TensorShapeMismatch {
                name: "indexer.q_norm".into(),
                expected: vec![index_head_dim],
                got: index_q_norm.weight.shape().to_vec(),
            });
        }
        if index_k_norm.weight.shape() != [index_head_dim] {
            return Err(ModelError::TensorShapeMismatch {
                name: "indexer.k_norm".into(),
                expected: vec![index_head_dim],
                got: index_k_norm.weight.shape().to_vec(),
            });
        }
        if index_rope_dims > index_head_dim || !index_rope_dims.is_multiple_of(2) {
            return Err(ModelError::ConfigError(format!(
                "qwen4exp indexer rope dims {index_rope_dims} must be even and <= head dim \
                 {index_head_dim}"
            )));
        }
        let index_rope_inv_freq = if index_rope_dims == 0 {
            Vec::new()
        } else {
            if !index_rope_base.is_finite() || index_rope_base <= 0.0 {
                return Err(ModelError::ConfigError(format!(
                    "qwen4exp indexer rope base {index_rope_base} must be finite and > 0"
                )));
            }
            if !index_rope_freq_scale.is_finite() || index_rope_freq_scale <= 0.0 {
                return Err(ModelError::ConfigError(format!(
                    "qwen4exp indexer rope freq_scale {index_rope_freq_scale} must be finite and > 0"
                )));
            }
            build_standard_inv_freq(index_rope_dims, index_rope_base, index_rope_freq_scale)
        };
        Ok(Self {
            index_q_proj,
            index_k_proj,
            index_q_norm,
            index_k_norm,
            index_n_heads,
            index_head_dim,
            index_top_k,
            compress_ratio,
            index_rope_dims,
            index_rope_inv_freq,
            index_rope_neox,
        })
    }

    /// Project this token's indexer key from `hidden` (`[n_embd]`) and store
    /// it **raw** at `cell`: no norm, no RoPE. Pooling precedes norm and
    /// rotation, so neither applies to the cache.
    ///
    /// Advances `cache.n_kv` to at least `cell + 1` (`max` with its current
    /// value), so callers that write the same cell to the attention cache keep
    /// the two in lockstep.
    pub fn write_indexer_key(
        &self,
        hidden: &Tensor,
        cell: usize,
        cache: &mut Qwen4ExpCache,
        scratch: &mut QsaScratch,
        backend: &dyn Backend,
    ) -> ModelResult<()> {
        if hidden.ndim() != 1 || hidden.shape()[0] != self.index_k_proj.in_features {
            return Err(ModelError::TensorShapeMismatch {
                name: "indexer hidden".into(),
                expected: vec![self.index_k_proj.in_features],
                got: hidden.shape().to_vec(),
            });
        }
        let d_i = self.index_head_dim;
        if cache.indexer_k.shape() != [cache.max_seq_len(), d_i] {
            return Err(ModelError::TensorShapeMismatch {
                name: "indexer cache".into(),
                expected: vec![cache.max_seq_len(), d_i],
                got: cache.indexer_k.shape().to_vec(),
            });
        }
        if cell >= cache.max_seq_len() {
            return Err(ModelError::ContextLengthExceeded {
                current: cell + 1,
                max: cache.max_seq_len(),
            });
        }

        self.index_k_proj
            .forward_no_bias(hidden, &mut scratch.k_raw, backend)?;
        let raw = scratch.k_raw.as_f32()?;
        let cache_data = cache.indexer_k.as_f32_mut()?;
        let off = cell * d_i;
        cache_data[off..off + d_i].copy_from_slice(&raw[..d_i]);
        cache.n_kv = cache.n_kv.max(cell + 1);
        Ok(())
    }

    /// One indexer score per **full** block of `compress_ratio` cached tokens.
    ///
    /// Each block's key is the mean of its members' raw keys, then RMS-normed
    /// and RoPE-rotated at the block's first position (`pb * ratio`). The query
    /// is normed and rotated at `position`. The score is the sum over heads of
    /// the rectified (ReLU'd) dot product, as in the DeepSeek lightning
    /// indexer. The incomplete tail has no full block and is
    /// scored separately by [`select`](Self::select).
    pub fn block_scores(
        &self,
        query_hidden: &Tensor,
        position: usize,
        cache: &Qwen4ExpCache,
        scratch: &mut QsaScratch,
        backend: &dyn Backend,
    ) -> ModelResult<Vec<f32>> {
        if query_hidden.ndim() != 1 || query_hidden.shape()[0] != self.index_q_proj.in_features {
            return Err(ModelError::TensorShapeMismatch {
                name: "indexer query hidden".into(),
                expected: vec![self.index_q_proj.in_features],
                got: query_hidden.shape().to_vec(),
            });
        }
        let d_i = self.index_head_dim;
        let n_heads = self.index_n_heads;
        let r = self.compress_ratio;
        let n_kv = cache.n_kv;
        let n_full = n_kv / r;
        if n_full == 0 {
            return Ok(Vec::new());
        }
        if cache.indexer_k.shape() != [cache.max_seq_len(), d_i] {
            return Err(ModelError::TensorShapeMismatch {
                name: "indexer cache".into(),
                expected: vec![cache.max_seq_len(), d_i],
                got: cache.indexer_k.shape().to_vec(),
            });
        }

        // Query: project, per-head RMS norm, then RoPE at the query position.
        self.index_q_proj
            .forward_no_bias(query_hidden, &mut scratch.q, backend)?;
        {
            let q_norm_weight = self.index_q_norm.weight.as_f32()?;
            let q_data = scratch.q.as_f32_mut()?;
            rms_norm_rows(q_data, n_heads, d_i, q_norm_weight, self.index_q_norm.eps)?;
            self.indexer_rope_rows(q_data, d_i, n_heads, position, &mut scratch.rope)?;
        }

        let k_weight = self.index_k_norm.weight.as_f32()?;
        let keys = cache.indexer_k.as_f32()?;
        let mut scores = Vec::with_capacity(n_full);
        for b in 0..n_full {
            // Mean-pool the block's raw members into `pooled`.
            {
                let pooled = scratch.pooled.as_f32_mut()?;
                pooled.fill(0.0);
                for m in 0..r {
                    let off = (b * r + m) * d_i;
                    for (p, &k) in pooled.iter_mut().zip(&keys[off..off + d_i]) {
                        *p += k;
                    }
                }
                let inv_r = 1.0 / r as f32;
                for p in pooled.iter_mut() {
                    *p *= inv_r;
                }
            }
            {
                let pooled = scratch.pooled.as_f32_mut()?;
                rms_norm_rows(pooled, 1, d_i, k_weight, self.index_k_norm.eps)?;
                // The pooled key belongs to the block's first position.
                self.indexer_rope_rows(pooled, d_i, 1, b * r, &mut scratch.rope)?;
            }

            // Sum of rectified per-head dot products.
            let q_data = scratch.q.as_f32()?;
            let pooled = scratch.pooled.as_f32()?;
            let mut score = 0.0f32;
            for h in 0..n_heads {
                let q_row = &q_data[h * d_i..(h + 1) * d_i];
                let mut dot = 0.0f32;
                for d in 0..d_i {
                    dot += q_row[d] * pooled[d];
                }
                score += dot.max(0.0);
            }
            scores.push(score);
        }
        Ok(scores)
    }

    /// Select the cached cells the layer may attend to, returned in ascending
    /// cache order. Below the budget every cell is selected, which is the
    /// dense-equivalence fast path.
    ///
    /// **The caller must re-apply the causal mask.** This returns cache
    /// positions only: future cells (`> position`) are down-weighted to
    /// `-inf`, but `qsa_select_topk` still returns them when the budget
    /// `width` exceeds the number of visible cells, and the dense fast path
    /// below returns *every* cell, future ones included. Masked cells are
    /// likewise selected here and later dropped by the causal mask.
    ///
    /// The width is `min(n_kv, index_top_k + compress_ratio - 1)`: whole
    /// blocks, plus the query's own (incomplete) block and every later block,
    /// plus the spare block that holds the unpooled tail cells. Those all carry
    /// [`QSA_TAIL_BIAS`], so they stay visible regardless of their pooled
    /// score.
    pub fn select(
        &self,
        query_hidden: &Tensor,
        position: usize,
        cache: &Qwen4ExpCache,
        scratch: &mut QsaScratch,
        backend: &dyn Backend,
    ) -> ModelResult<Vec<u32>> {
        let n_kv = cache.n_kv;
        if n_kv == 0 {
            return Err(ModelError::ConfigError(
                "qwen4exp QSA selection needs at least one cached cell".into(),
            ));
        }
        if position >= n_kv {
            return Err(ModelError::ContextLengthExceeded {
                current: position + 1,
                max: n_kv,
            });
        }
        let r = self.compress_ratio;
        let width = (self.index_top_k + r - 1).min(n_kv);
        if n_kv <= width {
            // Whole budget available: QSA is dense by construction.
            return Ok((0..n_kv as u32).collect());
        }

        let scores = self.block_scores(query_hidden, position, cache, scratch, backend)?;
        let n_full = n_kv / r;
        if scores.len() != n_full {
            return Err(ModelError::ConfigError(format!(
                "qwen4exp indexer produced {} block scores for {n_full} full blocks",
                scores.len()
            )));
        }
        // The per-block bias: a block that contains a future cell (the
        // query's own incomplete
        // block) and every later block are always visible (finite `1e9`),
        // while the spare block that holds the unpooled cells — the incomplete
        // tail — carries the same value. The causal mask then drops future
        // cells.
        let tail_start = (position + 1) / r * r;
        scratch.expanded.clear();
        scratch.expanded.resize(n_kv, 0.0);
        let expanded = &mut scratch.expanded;
        for (cell, slot) in expanded.iter_mut().enumerate().take(n_full * r) {
            let block_start = (cell / r) * r;
            *slot = scores[cell / r]
                + if block_start >= tail_start {
                    QSA_TAIL_BIAS
                } else {
                    0.0
                };
        }
        for slot in expanded.iter_mut().take(n_kv).skip(n_full * r) {
            *slot = QSA_TAIL_BIAS;
        }
        for (cell, slot) in expanded.iter_mut().enumerate() {
            if cell > position {
                *slot = f32::NEG_INFINITY;
            }
        }
        let cells = qsa_select_topk(expanded, width);
        #[cfg(test)]
        let cells = QSA_CELL_OVERRIDE
            .with(|cell| {
                cell.borrow()
                    .as_ref()
                    .and_then(|map| map.get(&position).cloned())
            })
            .unwrap_or(cells);
        #[cfg(test)]
        qsa_selection_capture(QsaSelectionRecord {
            position,
            n_kv,
            width,
            block_scores: scores,
            expanded: expanded.clone(),
            cells: cells.clone(),
        });
        Ok(cells)
    }
}

impl Qwen4ExpAttn {
    /// Apply the indexer's partial RoPE, in place, to the leading
    /// `index_rope_dims` of each of `rows` `row_len`-wide rows in `data`.
    /// `rope` is the `[1, 1, index_rope_dims]` staging tensor. No-op when
    /// `index_rope_dims == 0`.
    fn indexer_rope_rows(
        &self,
        data: &mut [f32],
        row_len: usize,
        rows: usize,
        position: usize,
        rope: &mut Tensor,
    ) -> ModelResult<()> {
        let rd = self.index_rope_dims;
        if rd == 0 {
            return Ok(());
        }
        // `rd` is this indexer's rotated width, but the staging tensor is
        // sized by whatever `rope_dims` the caller handed `QsaScratch::new`.
        // Nothing ties the two, so refuse a short staging tensor here rather
        // than panicking on the slice below.
        if rope.numel() < rd {
            return Err(ModelError::TensorShapeMismatch {
                name: "indexer.rope".into(),
                expected: vec![rd],
                got: rope.shape().to_vec(),
            });
        }
        let pairing = if self.index_rope_neox {
            RopePairing::Neox
        } else {
            RopePairing::Interleaved
        };
        for row in 0..rows {
            let off = row * row_len;
            {
                let staging = rope.as_f32_mut()?;
                staging[..rd].copy_from_slice(&data[off..off + rd]);
            }
            apply_yarn_rope(rope, position, &self.index_rope_inv_freq, 1.0, pairing)?;
            {
                let staging = rope.as_f32()?;
                data[off..off + rd].copy_from_slice(&staging[..rd]);
            }
        }
        Ok(())
    }
}

/// Dense scaled-dot-product attention over the cells `select` returned for the
/// current position, with the causal mask **re-applied**.
///
/// `q` is this token's query `[num_heads, key_length]`, already projected,
/// per-head normed and RoPE-rotated; `cache` holds every written key/value cell
/// and `cells` is [`Qwen4ExpAttn::select`]'s **strictly ascending, unique**
/// cell list, which may include future cells by design. Every cell past
/// `position` is masked to `-inf` here, so a selected future cell cannot
/// contribute — exactly the causal mask re-applied after un-masking the
/// top-k cells.
///
/// The return value is the concatenated per-head attention output
/// `[num_heads * value_length]`: the attention output before the caller's
/// `sigmoid(gate)` multiply and `wo`. Those
/// two stay with the caller because the gate is applied *between* the
/// attention output and `wo`.
///
/// The arithmetic mirrors `Attention`'s manual attention loop (max-subtracted
/// softmax, GQA head grouping, weighted-value accumulation). Below the budget
/// QSA is dense by construction, so every cell is selected and this is
/// bit-identical to dense attention over the same K/V; above it, only the
/// selected cells contribute, with the causal mask still applied here.
pub fn attend(
    q: &Tensor,
    cells: &[u32],
    position: usize,
    cache: &Qwen4ExpCache,
    scale: f32,
) -> ModelResult<Tensor> {
    if q.ndim() != 2 {
        return Err(ModelError::ConfigError(format!(
            "qwen4exp QSA query must be [num_heads, key_length], got {:?}",
            q.shape()
        )));
    }
    let k_shape = cache.k.shape();
    let v_shape = cache.v.shape();
    if k_shape.len() != 3 || v_shape.len() != 3 {
        return Err(ModelError::ConfigError(
            "qwen4exp QSA cache must be [num_kv_heads, max_seq_len, dim]".into(),
        ));
    }
    let num_kv_heads = k_shape[0];
    let max_seq_len = k_shape[1];
    let kl = k_shape[2];
    let vl = v_shape[2];
    if v_shape[0] != num_kv_heads || v_shape[1] != max_seq_len {
        return Err(ModelError::TensorShapeMismatch {
            name: "qwen4exp QSA value cache".into(),
            expected: vec![num_kv_heads, max_seq_len, vl],
            got: v_shape.to_vec(),
        });
    }
    let num_heads = q.shape()[0];
    if num_heads == 0 || num_kv_heads == 0 {
        return Err(ModelError::ConfigError(
            "qwen4exp QSA attention needs nonzero head counts".into(),
        ));
    }
    if !num_heads.is_multiple_of(num_kv_heads) {
        return Err(ModelError::ConfigError(format!(
            "qwen4exp QSA has {num_heads} query heads over {num_kv_heads} KV heads"
        )));
    }
    if q.shape()[1] != kl {
        return Err(ModelError::TensorShapeMismatch {
            name: "qwen4exp QSA query".into(),
            expected: vec![num_heads, kl],
            got: q.shape().to_vec(),
        });
    }
    if position >= cache.n_kv {
        return Err(ModelError::ContextLengthExceeded {
            current: position + 1,
            max: cache.n_kv,
        });
    }
    if cells.is_empty() {
        return Err(ModelError::ConfigError(
            "qwen4exp QSA attention needs at least one selected cell".into(),
        ));
    }
    // `select` returns ascending, unique cells; a duplicated or out-of-order
    // list would double-count a cell or silently diverge from the oracle. This
    // is a `pub` entry point, so the precondition is a hard contract.
    for pair in cells.windows(2) {
        if pair[1] <= pair[0] {
            return Err(ModelError::ConfigError(format!(
                "qwen4exp QSA cells must be strictly ascending, got {} after {}",
                pair[1], pair[0]
            )));
        }
    }
    for &cell in cells {
        if cell as usize >= cache.n_kv {
            return Err(ModelError::ConfigError(format!(
                "qwen4exp QSA cell {cell} is outside the {}-cell cache",
                cache.n_kv
            )));
        }
    }
    // At least one selected cell must survive the causal mask, else the
    // softmax below would be all `-inf` and produce a NaN.
    if !cells.iter().any(|&c| c as usize <= position) {
        return Err(ModelError::ConfigError(
            "qwen4exp QSA attention has no visible cell".into(),
        ));
    }

    let group = num_heads / num_kv_heads;
    let q_data = q.as_f32()?;
    let k_data = cache.k.as_f32()?;
    let v_data = cache.v.as_f32()?;
    let mut out = vec![0.0f32; num_heads * vl];
    let mut scores = vec![0.0f32; cells.len()];

    for h in 0..num_heads {
        let kv_head = h / group;
        let q_row = &q_data[h * kl..(h + 1) * kl];
        let k_base = kv_head * max_seq_len * kl;
        let v_base = kv_head * max_seq_len * vl;

        for (i, &cell) in cells.iter().enumerate() {
            let c = cell as usize;
            if c > position {
                scores[i] = f32::NEG_INFINITY;
                continue;
            }
            let k_off = k_base + c * kl;
            let mut dot = 0.0f32;
            for d in 0..kl {
                dot += q_row[d] * k_data[k_off + d];
            }
            scores[i] = dot * scale;
        }

        // Max-subtracted softmax, the same order `Attention` uses. Masked
        // cells contribute `exp(-inf) == 0`.
        let max_score = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0.0f32;
        for s in scores.iter_mut() {
            *s = (*s - max_score).exp();
            sum += *s;
        }
        if !sum.is_finite() || sum <= 0.0 {
            return Err(ModelError::ConfigError(
                "qwen4exp QSA attention has no visible cell".into(),
            ));
        }
        let inv_sum = 1.0 / sum;
        for s in scores.iter_mut() {
            *s *= inv_sum;
        }

        let out_row = &mut out[h * vl..(h + 1) * vl];
        for (i, &cell) in cells.iter().enumerate() {
            let w = scores[i];
            let v_off = v_base + cell as usize * vl;
            for d in 0..vl {
                out_row[d] += w * v_data[v_off + d];
            }
        }
    }

    Ok(Tensor::from_f32(&out, vec![num_heads * vl])?)
}

/// Select the `width` highest-scoring cells by `(score desc, position asc)`,
/// returned in ascending position order.
///
/// The position tie-break makes the selection deterministic where the top-k
/// ordering is otherwise unspecified: equal-scoring cells at the budget
/// boundary resolve to the earliest positions, so the block-boundary cut is
/// stable.
///
/// A non-stable partial sort can instead keep the *later* cell when the budget
/// cuts a block whose cells tie exactly (every cell of a block inherits the
/// same pooled score); this keeps the earlier one. That difference is
/// implementation-defined. On the committed fixture it fires at positions
/// 5/7/9/11 of the `[0..11]` probe; forcing the later cells lowers the layer-3
/// `attn_output` residual from 8.2e-6 to 2.6e-7 relative and leaves the final
/// logits at ~2e-7 either way. The difference is known and bounded — do not
/// reorder the selection to chase an unspecified tie-break.
fn qsa_select_topk(expanded: &[f32], width: usize) -> Vec<u32> {
    let n = expanded.len();
    if width >= n {
        return (0..n as u32).collect();
    }
    let mut order: Vec<u32> = (0..n as u32).collect();
    order.sort_unstable_by(|&a, &b| {
        // Normalize NaN to -inf before comparing so the comparator is a total
        // order (`partial_cmp` alone is transitive-inconsistent when a NaN is
        // involved, which is undefined behaviour for `sort_unstable_by`).
        let key = |s: f32| if s.is_nan() { f32::NEG_INFINITY } else { s };
        let (sa, sb) = (key(expanded[a as usize]), key(expanded[b as usize]));
        // Higher score first, NaN (now -inf) last, then earlier position.
        sb.partial_cmp(&sa)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.cmp(&b))
    });
    order.truncate(width);
    order.sort_unstable();
    order
}

/// One `Qwen4ExpAttn::select` call, captured for the oracle selection
/// bisection (test-only). `block_scores` is the pre-bias per-block indexer
/// score, `expanded` the per-cell score after the tail bias and causal mask,
/// and `cells` the selection [`qsa_select_topk`] returned.
#[cfg(test)]
#[derive(Debug, Clone)]
pub(crate) struct QsaSelectionRecord {
    pub position: usize,
    pub n_kv: usize,
    pub width: usize,
    pub block_scores: Vec<f32>,
    pub expanded: Vec<f32>,
    pub cells: Vec<u32>,
}

#[cfg(test)]
thread_local! {
    static QSA_SELECTION_TRACE: std::cell::RefCell<Option<Vec<QsaSelectionRecord>>> =
        const { std::cell::RefCell::new(None) };
}

#[cfg(test)]
fn qsa_selection_capture(record: QsaSelectionRecord) {
    QSA_SELECTION_TRACE.with(|cell| {
        if let Some(out) = cell.borrow_mut().as_mut() {
            out.push(record);
        }
    });
}

/// Arm the QSA selection capture for the duration of `f` and hand back the
/// records it produced. Test-only; a normal build does not compile this, the
/// thread-local, or the capture call in [`Qwen4ExpAttn::select`].
#[cfg(test)]
pub(crate) fn with_qsa_selection_trace<R>(f: impl FnOnce() -> R) -> (R, Vec<QsaSelectionRecord>) {
    QSA_SELECTION_TRACE.with(|cell| *cell.borrow_mut() = Some(Vec::new()));
    let result = f();
    let records = QSA_SELECTION_TRACE
        .with(|cell| cell.borrow_mut().take())
        .unwrap_or_default();
    (result, records)
}

// Test-only override of the QSA selection, keyed by position: when armed,
// `Qwen4ExpAttn::select` returns `map[position]` instead of its own top-k.
// Used to prove a selection difference is the whole cause of a divergence.
#[cfg(test)]
thread_local! {
    static QSA_CELL_OVERRIDE: std::cell::RefCell<Option<std::collections::HashMap<usize, Vec<u32>>>> =
        const { std::cell::RefCell::new(None) };
}

/// Run `f` with the QSA selection forced to `cells_by_position` for the
/// positions it names, so a test can prove a selection difference is the whole
/// cause of an output divergence. Test-only; the override is cleared after `f`
/// returns.
#[cfg(test)]
pub(crate) fn with_qsa_cell_override<R>(
    cells_by_position: std::collections::HashMap<usize, Vec<u32>>,
    f: impl FnOnce() -> R,
) -> R {
    QSA_CELL_OVERRIDE.with(|cell| *cell.borrow_mut() = Some(cells_by_position));
    let result = f();
    QSA_CELL_OVERRIDE.with(|cell| *cell.borrow_mut() = None);
    result
}

/// One layer-3 attention intermediate, captured in [`Qwen4ExpAttention::forward`]
/// for the reference bisection (test-only). `data` is in the order the Rust
/// forward computes it; the column-major order is recovered by the caller.
#[cfg(test)]
#[derive(Debug, Clone)]
pub(crate) struct QsaAttnRecord {
    pub position: usize,
    pub name: &'static str,
    pub data: Vec<f32>,
}

#[cfg(test)]
thread_local! {
    static QSA_ATTN_TRACE: std::cell::RefCell<Option<Vec<QsaAttnRecord>>> =
        const { std::cell::RefCell::new(None) };
}

#[cfg(test)]
fn qsa_attn_capture(position: usize, name: &'static str, data: Vec<f32>) {
    QSA_ATTN_TRACE.with(|cell| {
        if let Some(out) = cell.borrow_mut().as_mut() {
            out.push(QsaAttnRecord {
                position,
                name,
                data,
            });
        }
    });
}

/// Arm the layer-3 attention-intermediate capture for the duration of `f`.
#[cfg(test)]
pub(crate) fn with_qsa_attn_trace<R>(f: impl FnOnce() -> R) -> (R, Vec<QsaAttnRecord>) {
    QSA_ATTN_TRACE.with(|cell| *cell.borrow_mut() = Some(Vec::new()));
    let result = f();
    let records = QSA_ATTN_TRACE
        .with(|cell| cell.borrow_mut().take())
        .unwrap_or_default();
    (result, records)
}

/// RMS-normalize each of `rows` `dim`-wide rows in place, scaling by `weight`
/// (the same per-element order as `Attention`'s in-place QK norm).
fn rms_norm_rows(
    data: &mut [f32],
    rows: usize,
    dim: usize,
    weight: &[f32],
    eps: f32,
) -> ModelResult<()> {
    if weight.len() != dim {
        return Err(ModelError::TensorShapeMismatch {
            name: "rms norm weight".into(),
            expected: vec![dim],
            got: vec![weight.len()],
        });
    }
    if data.len() < rows * dim {
        return Err(ModelError::TensorShapeMismatch {
            name: "rms norm input".into(),
            expected: vec![rows * dim],
            got: vec![data.len()],
        });
    }
    for row in 0..rows {
        let off = row * dim;
        let ss: f32 = data[off..off + dim].iter().map(|x| x * x).sum::<f32>() / dim as f32;
        let rms = (ss + eps).sqrt();
        for d in 0..dim {
            data[off + d] = data[off + d] / rms * weight[d];
        }
    }
    Ok(())
}

/// Standard 1-D RoPE inverse frequencies for `dims` rotated dimensions.
///
/// A multi-axis (M-)RoPE, but for a text-only position stream every axis
/// carries the same position, and each axis's theta is still multiplied by
/// `theta_scale = base^(-2/n_dims)` — the sections only choose which axis's
/// *position* is read, never the frequency schedule. The pairing is
/// `rotate_pairs(n_dims, n_dims/2)`, i.e. NeoX. So M-RoPE is bit-identical
/// to plain NeoX RoPE of `n_dims` dimensions here, and the model uses that.
fn build_standard_inv_freq(dims: usize, base: f32, freq_scale: f32) -> Vec<f32> {
    (0..dims / 2)
        .map(|i| 1.0 / base.powf((2 * i) as f32 / dims as f32) / freq_scale)
        .collect()
}

/// Rotate the leading `rotated` dimensions of each of `rows` `row_len`-wide
/// rows in `data` with NeoX-paired RoPE at `position`. A no-op when
/// `rotated == 0`.
fn rope_leading_neox(
    data: &mut [f32],
    rows: usize,
    row_len: usize,
    rotated: usize,
    position: usize,
    inv_freq: &[f32],
) -> ModelResult<()> {
    if rotated == 0 {
        return Ok(());
    }
    if !rotated.is_multiple_of(2) || rotated > row_len {
        return Err(ModelError::ConfigError(format!(
            "qwen4exp rope dims {rotated} must be even and <= row width {row_len}"
        )));
    }
    if data.len() < rows * row_len {
        return Err(ModelError::TensorShapeMismatch {
            name: "qwen4exp rope input".into(),
            expected: vec![rows * row_len],
            got: vec![data.len()],
        });
    }
    let mut staging = Tensor::zeros(vec![rows, 1, rotated], DType::F32);
    {
        let s = staging.as_f32_mut()?;
        for r in 0..rows {
            s[r * rotated..(r + 1) * rotated]
                .copy_from_slice(&data[r * row_len..r * row_len + rotated]);
        }
    }
    apply_yarn_rope(&mut staging, position, inv_freq, 1.0, RopePairing::Neox)?;
    {
        let s = staging.as_f32()?;
        for r in 0..rows {
            data[r * row_len..r * row_len + rotated]
                .copy_from_slice(&s[r * rotated..(r + 1) * rotated]);
        }
    }
    Ok(())
}

/// Write one token's key/value into the QSA cache at `cell`, advancing
/// `cache.n_kv`. The cache tracks the attention cell for cell with the
/// indexer key ([`Qwen4ExpAttn::write_indexer_key`]).
fn write_cache_kv(
    cache: &mut Qwen4ExpCache,
    cell: usize,
    k: &[f32],
    v: &[f32],
    num_kv_heads: usize,
    kl: usize,
    vl: usize,
) -> ModelResult<()> {
    let max = cache.max_seq_len();
    if cell >= max {
        return Err(ModelError::ContextLengthExceeded {
            current: cell + 1,
            max,
        });
    }
    if k.len() < num_kv_heads * kl || v.len() < num_kv_heads * vl {
        return Err(ModelError::ConfigError(
            "qwen4exp cache write: key/value shorter than the head layout".into(),
        ));
    }
    let kd = cache.k.as_f32_mut()?;
    let vd = cache.v.as_f32_mut()?;
    for h in 0..num_kv_heads {
        let kd_off = (h * max + cell) * kl;
        kd[kd_off..kd_off + kl].copy_from_slice(&k[h * kl..(h + 1) * kl]);
        let vd_off = (h * max + cell) * vl;
        vd[vd_off..vd_off + vl].copy_from_slice(&v[h * vl..(h + 1) * vl]);
    }
    cache.n_kv = cache.n_kv.max(cell + 1);
    Ok(())
}

/// The full-attention (QSA) token mixer of one `qwen4exp` layer.
///
/// `wq` projects query **and** a per-head output gate interleaved
/// (`[q_h | gate_h]` per head); `wo` is applied *after* `sigmoid(gate)`, so
/// `attend` returns the
/// pre-gate, pre-`wo` attention output.
#[derive(Debug)]
pub struct Qwen4ExpAttention {
    /// `[n_embd, 2 * n_head * head_dim]` — `[q | gate]` interleaved per head.
    pub wq: Linear,
    /// `[n_embd, n_kv_heads * head_dim]`.
    pub wk: Linear,
    /// `[n_embd, n_kv_heads * head_dim]`.
    pub wv: Linear,
    /// `[n_head * head_dim, n_embd]`.
    pub wo: Linear,
    /// Per-head RMS norm over `head_dim`.
    pub q_norm: RMSNorm,
    /// Per-head RMS norm over `head_dim`.
    pub k_norm: RMSNorm,
    /// QSA indexer; `None` when the layer attends densely (compress ratio 0).
    pub indexer: Option<Qwen4ExpAttn>,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    /// Rotated dimensions per head (`rope.dimension_count`).
    pub rope_dims: usize,
}

impl Qwen4ExpAttention {
    /// Assemble a mixer, cross-checking every projection shape so a
    /// transposed or mismatched weight fails at load, not on the first token.
    // One weight, one head geometry field; bundling them into a struct would
    // only move the argument list to its constructor.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        wq: Linear,
        wk: Linear,
        wv: Linear,
        wo: Linear,
        q_norm: RMSNorm,
        k_norm: RMSNorm,
        indexer: Option<Qwen4ExpAttn>,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        n_embd: usize,
        rope_dims: usize,
    ) -> ModelResult<Self> {
        if num_heads == 0 || num_kv_heads == 0 || head_dim == 0 {
            return Err(ModelError::ConfigError(
                "qwen4exp attention needs nonzero head counts and head dim".into(),
            ));
        }
        if !num_heads.is_multiple_of(num_kv_heads) {
            return Err(ModelError::ConfigError(format!(
                "qwen4exp has {num_heads} query heads over {num_kv_heads} KV heads"
            )));
        }
        // head counts and head_dim come from GGUF u32 metadata, so their
        // products can overflow usize; compute each geometry width with
        // checked arithmetic and refuse a config the projections cannot match.
        let q_width = num_heads
            .checked_mul(head_dim)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| {
                ModelError::ConfigError("qwen4exp attention q width overflows usize".into())
            })?;
        let kv_width = num_kv_heads.checked_mul(head_dim).ok_or_else(|| {
            ModelError::ConfigError("qwen4exp attention kv width overflows usize".into())
        })?;
        let q_out = q_width / 2;
        let check = |lin: &Linear, name: &str, in_f: usize, out_f: usize| -> ModelResult<()> {
            if lin.in_features != in_f || lin.out_features != out_f {
                return Err(ModelError::TensorShapeMismatch {
                    name: name.into(),
                    expected: vec![in_f, out_f],
                    got: lin.weight.shape().to_vec(),
                });
            }
            Ok(())
        };
        check(&wq, "attn_q.weight", n_embd, q_width)?;
        check(&wk, "attn_k.weight", n_embd, kv_width)?;
        check(&wv, "attn_v.weight", n_embd, kv_width)?;
        check(&wo, "attn_output.weight", q_out, n_embd)?;
        // The indexer's own constructor validates its output widths but knows
        // nothing of `n_embd`, so the input widths are checked here. Without
        // this a wrong-input-width indexer loads and only fails on the first
        // token, contradicting this constructor's fail-at-load contract.
        if let Some(indexer) = &indexer {
            check(
                &indexer.index_q_proj,
                "indexer.q_proj",
                n_embd,
                indexer.index_q_proj.out_features,
            )?;
            check(
                &indexer.index_k_proj,
                "indexer.k_proj",
                n_embd,
                indexer.index_k_proj.out_features,
            )?;
        }
        if q_norm.hidden_size != head_dim {
            return Err(ModelError::TensorShapeMismatch {
                name: "attn_q_norm.weight".into(),
                expected: vec![head_dim],
                got: q_norm.weight.shape().to_vec(),
            });
        }
        if k_norm.hidden_size != head_dim {
            return Err(ModelError::TensorShapeMismatch {
                name: "attn_k_norm.weight".into(),
                expected: vec![head_dim],
                got: k_norm.weight.shape().to_vec(),
            });
        }
        if rope_dims == 0 || !rope_dims.is_multiple_of(2) || rope_dims > head_dim {
            return Err(ModelError::ConfigError(format!(
                "qwen4exp rope dims {rope_dims} must be even and in 2..={head_dim}"
            )));
        }
        Ok(Self {
            wq,
            wk,
            wv,
            wo,
            q_norm,
            k_norm,
            indexer,
            num_heads,
            num_kv_heads,
            head_dim,
            rope_dims,
        })
    }

    /// One token's attention: project `[q | gate]`, per-head norm, NeoX RoPE,
    /// write the KV cache, select cells, dense attention, `sigmoid(gate)`,
    /// then `wo`. `hidden` and the return are `[n_embd]`.
    // One token's arguments (cache, optional indexer scratch, RoPE table)
    // mirror the oracle's graph inputs; a scratch struct is not worth it.
    fn forward(
        &self,
        hidden: &Tensor,
        position: usize,
        cache: &mut Qwen4ExpCache,
        scratch: Option<&mut QsaScratch>,
        inv_freq: &[f32],
        backend: &dyn Backend,
    ) -> ModelResult<Tensor> {
        let n_embd = self.wo.out_features;
        let hd = self.head_dim;
        let nh = self.num_heads;
        let nkv = self.num_kv_heads;

        // `q`/`gate` are the two halves of the interleaved `wq` output; keep
        // them as tensors so the norms and RoPE run in place and `attend`
        // borrows `q` directly (no per-token Vec round trip).
        let mut q_full = Tensor::zeros(vec![2 * nh * hd], DType::F32);
        self.wq.forward_no_bias(hidden, &mut q_full, backend)?;
        let mut q = Tensor::zeros(vec![nh * hd], DType::F32);
        let mut gate = vec![0.0f32; nh * hd];
        {
            let qf = q_full.as_f32()?;
            let qd = q.as_f32_mut()?;
            for h in 0..nh {
                let src = h * 2 * hd;
                qd[h * hd..(h + 1) * hd].copy_from_slice(&qf[src..src + hd]);
                gate[h * hd..(h + 1) * hd].copy_from_slice(&qf[src + hd..src + 2 * hd]);
            }
        }
        let q_w = self.q_norm.weight.as_f32()?;
        rms_norm_rows(q.as_f32_mut()?, nh, hd, q_w, self.q_norm.eps)?;
        rope_leading_neox(q.as_f32_mut()?, nh, hd, self.rope_dims, position, inv_freq)?;
        #[cfg(test)]
        {
            qsa_attn_capture(position, "Qcur", q.as_f32()?.to_vec());
            qsa_attn_capture(position, "gate", gate.clone());
        }

        let mut k = Tensor::zeros(vec![nkv * hd], DType::F32);
        self.wk.forward_no_bias(hidden, &mut k, backend)?;
        #[cfg(test)]
        qsa_attn_capture(position, "Kcur_raw", k.as_f32()?.to_vec());
        let k_w = self.k_norm.weight.as_f32()?;
        rms_norm_rows(k.as_f32_mut()?, nkv, hd, k_w, self.k_norm.eps)?;
        rope_leading_neox(k.as_f32_mut()?, nkv, hd, self.rope_dims, position, inv_freq)?;
        #[cfg(test)]
        qsa_attn_capture(position, "Kcur", k.as_f32()?.to_vec());

        let mut v = Tensor::zeros(vec![nkv * hd], DType::F32);
        self.wv.forward_no_bias(hidden, &mut v, backend)?;
        #[cfg(test)]
        {
            qsa_attn_capture(position, "Vcur_raw", v.as_f32()?.to_vec());
            qsa_attn_capture(position, "Vcur", v.as_f32()?.to_vec());
        }
        write_cache_kv(cache, position, k.as_f32()?, v.as_f32()?, nkv, hd, hd)?;

        let cells = match &self.indexer {
            Some(indexer) => {
                let scratch = scratch.ok_or_else(|| {
                    ModelError::ConfigError("qwen4exp indexer scratch is missing".into())
                })?;
                indexer.write_indexer_key(hidden, position, cache, scratch, backend)?;
                indexer.select(hidden, position, cache, scratch, backend)?
            }
            None => (0..cache.n_kv as u32).collect(),
        };

        let scale = 1.0 / (hd as f32).sqrt();
        let q_t = q.reshape(vec![nh, hd])?;
        let attended = attend(&q_t, &cells, position, cache, scale)?;
        let mut out = attended.as_f32()?.to_vec();
        #[cfg(test)]
        qsa_attn_capture(position, "attn_pregate", out.clone());
        for (o, &g) in out.iter_mut().zip(gate.iter()) {
            *o /= 1.0 + (-g).exp();
        }
        #[cfg(test)]
        qsa_attn_capture(position, "attn_gated", out.clone());

        let out_t = Tensor::from_f32(&out, vec![nh * hd])?;
        let mut res = Tensor::zeros(vec![n_embd], DType::F32);
        self.wo.forward_no_bias(&out_t, &mut res, backend)?;
        #[cfg(test)]
        qsa_attn_capture(position, "attn_output", res.as_f32()?.to_vec());
        Ok(res)
    }
}

/// How one `qwen4exp` layer mixes tokens: a gated DeltaNet (recurrent) or the
/// QSA full-attention path.
#[derive(Debug)]
pub enum Qwen4ExpMixer {
    /// Gated DeltaNet linear attention (sigmoid output gate).
    Gdn(Box<DeltaNetLayer>),
    /// Full attention with a Q/K RMS norm, a per-head sigmoid output gate and
    /// the QSA indexer (present only when the layer's compress ratio is
    /// nonzero).
    Attn(Box<Qwen4ExpAttention>),
}

/// One `qwen4exp` layer: two hyper-connection mix/combine modules around the
/// token mixer and the MoE, with an optional PLE injection.
#[derive(Debug)]
pub struct Qwen4ExpLayer {
    /// Hyper-connection read/write before the token mixer.
    pub hc_attn: HcBlock,
    /// Hyper-connection read/write before the MoE.
    pub hc_ffn: HcBlock,
    /// Gated DeltaNet or QSA attention.
    pub mixer: Qwen4ExpMixer,
    /// Routed + shared expert MoE (`FfnLayer::Moe`).
    pub ffn: FfnLayer,
    /// PLE n-gram injection; `Some` only on the (single) PLE layer.
    pub ple: Option<PleLayer>,
}

/// Rolling history for the PLE dilated conv: the last `hist` tokens'
/// normalized signals, laid out `[channels, hist]` channel-major, oldest
/// first, **right-aligned**. The `valid` most recent tokens occupy the last
/// `valid` columns; the leading `hist - valid` columns are the zeros a fresh
/// conv state carries, so the conv's oldest taps read pre-sequence padding.
#[derive(Debug)]
pub struct PleHistory {
    buf: Vec<f32>,
    valid: usize,
    hist: usize,
    channels: usize,
}

impl PleHistory {
    /// Allocate an empty history for `channels` PLE signal channels and
    /// `hist` positions (the conv's receptive field, `(kernel - 1) * ngram`).
    /// The buffer starts all-zero and `valid == 0`, so the conv's oldest taps
    /// read pre-sequence padding until tokens are pushed.
    pub fn new(channels: usize, hist: usize) -> ModelResult<Self> {
        let len = channels.checked_mul(hist).ok_or_else(|| {
            ModelError::ConfigError(format!(
                "PLE history {channels} channels * {hist} positions overflows usize"
            ))
        })?;
        Ok(Self {
            buf: vec![0.0; len],
            valid: 0,
            hist,
            channels,
        })
    }

    /// The `[channels, hist]` history slice `PleLayer::forward` expects.
    pub fn as_slice(&self) -> &[f32] {
        &self.buf
    }

    /// Append a chunk's normalized signal (`[n_tokens, channels]`,
    /// token-major) and keep only the last `hist` tokens, right-aligned so
    /// the newest token lands in the last column. A short `norm` is truncated
    /// rather than panicking (`push` is `pub(crate)` and its only caller sizes
    /// the slice exactly, but a panic in library code is still wrong).
    pub(crate) fn push(&mut self, norm: &[f32], n_tokens: usize) {
        if self.hist == 0 || self.channels == 0 {
            return;
        }
        let have = n_tokens.min(norm.len() / self.channels);
        // Existing live tokens occupy the last `valid` columns, oldest first.
        let live_start = self.hist - self.valid;
        let mut combined = Vec::with_capacity((self.valid + have) * self.channels);
        for p in 0..self.valid {
            for ch in 0..self.channels {
                combined.push(self.buf[ch * self.hist + live_start + p]);
            }
        }
        combined.extend_from_slice(&norm[..have * self.channels]);
        let total = self.valid + have;
        let keep = total.min(self.hist);
        let start = total - keep;
        // Right-align: the newest kept token lands at column `hist - 1`, so
        // `dst_start..hist` holds the kept tokens and the front stays zero.
        let dst_start = self.hist - keep;
        for p in 0..keep {
            for ch in 0..self.channels {
                self.buf[ch * self.hist + dst_start + p] =
                    combined[(start + p) * self.channels + ch];
            }
        }
        for p in 0..dst_start {
            for ch in 0..self.channels {
                self.buf[ch * self.hist + p] = 0.0;
            }
        }
        self.valid = keep;
    }

    /// Forget the sequence: zero every column and mark none live, so the
    /// history is indistinguishable from a freshly built one.
    pub fn reset(&mut self) {
        self.buf.fill(0.0);
        self.valid = 0;
    }
}

/// Per-sequence state a `qwen4exp` forward needs beyond the generic KV cache:
/// one QSA cache (and indexer scratch) per attention layer, and the PLE conv
/// history per PLE layer.
#[derive(Debug)]
pub struct Qwen4ExpState {
    /// `[layer]`; `Some` only for attention layers.
    pub caches: Vec<Option<Qwen4ExpCache>>,
    /// `[layer]`; `Some` only for attention layers with an indexer.
    pub scratches: Vec<Option<QsaScratch>>,
    /// `[layer]`; `Some` only for PLE layers.
    pub ple_history: Vec<Option<PleHistory>>,
    /// Every token seen by this sequence, for the PLE n-gram window.
    pub ple_tokens: Vec<u32>,
}

impl Qwen4ExpState {
    /// Fresh caches for `layers`, which are a contiguous slice of the model's
    /// layers: the whole vector single-node, one shard's loaded range
    /// otherwise. Every per-layer vector is indexed by the layer's position
    /// *within `layers`*, so a range forward addresses slot `i` for its
    /// `i`-th layer.
    ///
    /// `hc_count`, `ple_conv_kernel` and `ngram_size` mirror the assembled
    /// model's fields; the PLE conv history is `(ple_conv_kernel - 1) *
    /// ngram_size` deep.
    pub fn for_layers(
        layers: &[Qwen4ExpLayer],
        config: &ModelConfig,
        hc_count: usize,
        ple_conv_kernel: usize,
        ngram_size: usize,
    ) -> ModelResult<Self> {
        Self::build(layers, config, hc_count, ple_conv_kernel, ngram_size, &[])
    }

    /// As [`Self::for_layers`], but `device_owned[i] == true` means layer `i`'s
    /// dense attention runs on a fused device block that owns its K/V and never
    /// declines to the host path, so the host equivalent is not allocated. The
    /// mask is indexed by layer position and may be shorter than `layers`
    /// (anything past its end stays host-owned). A `true` on a non-attention or
    /// QSA/indexer layer is rejected: the device block does not own those, so
    /// the host path would then fail on a missing cache at forward time.
    fn build(
        layers: &[Qwen4ExpLayer],
        config: &ModelConfig,
        hc_count: usize,
        ple_conv_kernel: usize,
        ngram_size: usize,
        device_owned: &[bool],
    ) -> ModelResult<Self> {
        let mut caches = Vec::with_capacity(layers.len());
        let mut scratches = Vec::with_capacity(layers.len());
        let mut ple_history = Vec::with_capacity(layers.len());
        for (i, layer) in layers.iter().enumerate() {
            let defer = device_owned.get(i).copied().unwrap_or(false);
            match &layer.mixer {
                Qwen4ExpMixer::Attn(a) => {
                    let idx_dim = a.indexer.as_ref().map(|i| i.index_head_dim).unwrap_or(1);
                    if defer {
                        if a.indexer.is_some() {
                            return Err(ModelError::ConfigError(format!(
                                "qwen4exp layer {i}: device-owned attention mask set on a \
                                 QSA/indexer layer"
                            )));
                        }
                        caches.push(None);
                    } else {
                        caches.push(Some(Qwen4ExpCache::new(
                            config.num_kv_heads,
                            config.key_length,
                            config.value_length,
                            idx_dim,
                            config.max_seq_len,
                        )?));
                    }
                    scratches.push(a.indexer.as_ref().map(|i| {
                        QsaScratch::new(i.index_n_heads, idx_dim, config.rope_config.n_dims)
                    }));
                }
                Qwen4ExpMixer::Gdn(_) => {
                    if defer {
                        return Err(ModelError::ConfigError(format!(
                            "qwen4exp layer {i}: device-owned attention mask set on a GDN layer"
                        )));
                    }
                    caches.push(None);
                    scratches.push(None);
                }
            }
            if layer.ple.is_some() {
                if ple_conv_kernel < 2 {
                    return Err(ModelError::ConfigError(format!(
                        "qwen4exp layer {i}: PLE conv kernel {ple_conv_kernel} must be at \
                         least 2; the history depth is `ple_conv_kernel - 1`"
                    )));
                }
                let channels = hc_count.checked_mul(config.hidden_size).ok_or_else(|| {
                    ModelError::ConfigError(format!(
                        "qwen4exp layer {i}: hyper-connection channel count {hc_count} * \
                         hidden_size {} overflows usize",
                        config.hidden_size
                    ))
                })?;
                let hist = (ple_conv_kernel - 1).checked_mul(ngram_size).ok_or_else(|| {
                    ModelError::ConfigError(format!(
                        "qwen4exp layer {i}: PLE history depth ({ple_conv_kernel} - 1) * ngram_size {ngram_size} overflows usize"
                    ))
                })?;
                ple_history.push(Some(PleHistory::new(channels, hist)?));
            } else {
                ple_history.push(None);
            }
        }
        Ok(Self {
            caches,
            scratches,
            ple_history,
            ple_tokens: Vec::new(),
        })
    }

    /// Forget every token seen: rewind the caches, zero the PLE conv history
    /// and clear the n-gram window, so the state serves a new sequence without
    /// reallocating.
    pub fn reset(&mut self) {
        for cache in self.caches.iter_mut().flatten() {
            cache.reset();
        }
        for history in self.ple_history.iter_mut().flatten() {
            history.reset();
        }
        self.ple_tokens.clear();
    }

    /// Resident bytes of this sequence's caches: QSA K/V and indexer keys, the
    /// fixed indexer scratches, the PLE conv history and the n-gram window.
    /// A shard reports the sum over its live sequences through `memory_used`.
    pub fn memory_usage(&self) -> usize {
        let f32_bytes = std::mem::size_of::<f32>();
        let mut bytes = self.ple_tokens.len() * std::mem::size_of::<u32>();
        for c in self.caches.iter().flatten() {
            bytes += (c.k.numel() + c.v.numel() + c.indexer_k.numel()) * f32_bytes;
        }
        for s in self.scratches.iter().flatten() {
            bytes += (s.k_raw.numel()
                + s.q.numel()
                + s.pooled.numel()
                + s.rope.numel()
                + s.expanded.len())
                * f32_bytes;
        }
        for h in self.ple_history.iter().flatten() {
            bytes += h.buf.len() * f32_bytes;
        }
        bytes
    }
}

/// Everything one sequence needs to run a `qwen4exp` layer range: its QSA and
/// PLE caches plus the DeltaNet recurrent state, all sized for that range.
///
/// Single-node forwards keep these split across
/// [`InferenceContext`](crate::model::InferenceContext)'s `qwen4exp_state` /
/// `recurrent_state`; a pipeline shard holds one bundle per sequence and hands
/// a single `&mut` to [`qwen4exp_forward_range`].
#[derive(Debug)]
pub struct Qwen4ExpSequenceState {
    /// QSA caches, indexer scratches and PLE history.
    pub qwen4exp: Qwen4ExpState,
    /// DeltaNet state, `None` when the range holds no recurrent layer.
    pub recurrent: Option<RecurrentState>,
    /// Whether a forward on this bundle failed partway. `qwen4exp_forward_range`
    /// writes the QSA/PLE caches and the DeltaNet recurrence as it goes but
    /// only commits `ple_tokens` after the whole range, so a failure leaves the
    /// state inconsistent with the coordinator's position. A retry at that
    /// position would re-apply the updates; refusing every later forward until
    /// the bundle is rebuilt at position 0 turns that into one loud `aborted`
    /// instead. Mirrors `GpuSequenceCache::poisoned`.
    poisoned: bool,
}

impl Qwen4ExpSequenceState {
    /// Fresh state for `layers`, a contiguous slice of the model's layers.
    pub fn for_layers(
        layers: &[Qwen4ExpLayer],
        config: &ModelConfig,
        hc_count: usize,
        ple_conv_kernel: usize,
        ngram_size: usize,
    ) -> ModelResult<Self> {
        let qwen4exp =
            Qwen4ExpState::for_layers(layers, config, hc_count, ple_conv_kernel, ngram_size)?;
        // The recurrent mask/config come from the slice itself, so a shard's
        // range state is sized to the range, not the whole model.
        let recurrent_config = layers.iter().find_map(|l| match &l.mixer {
            Qwen4ExpMixer::Gdn(d) => Some(RecurrentConfig::DeltaNet(d.config.clone())),
            Qwen4ExpMixer::Attn(_) => None,
        });
        let mask: Vec<bool> = layers
            .iter()
            .map(|l| matches!(l.mixer, Qwen4ExpMixer::Gdn(_)))
            .collect();
        let recurrent = recurrent_config.map(|rc| RecurrentState::new(layers.len(), &mask, &rc));
        Ok(Self {
            qwen4exp,
            recurrent,
            poisoned: false,
        })
    }

    /// Forget the sequence: reset both halves and clear any poison, since the
    /// zeroed state is as trustworthy as a freshly built one.
    pub fn reset(&mut self) {
        self.qwen4exp.reset();
        if let Some(recurrent) = self.recurrent.as_mut() {
            recurrent.reset();
        }
        self.poisoned = false;
    }

    /// Whether a forward on this bundle failed partway and left its QSA/PLE
    /// caches and DeltaNet recurrence inconsistent with the committed
    /// position. A poisoned bundle must not forward again; the only recovery is
    /// a rebuild (`for_layers`) at position 0.
    pub fn is_poisoned(&self) -> bool {
        self.poisoned
    }

    /// Record that a forward touched the state and did not complete.
    pub fn poison(&mut self) {
        self.poisoned = true;
    }

    /// Resident bytes of this bundle: the QSA/PLE caches plus the DeltaNet
    /// recurrent state. Mamba variants are not used by `qwen4exp`, so a
    /// non-DeltaNet layer (impossible for this architecture) contributes
    /// nothing rather than being miscounted.
    pub fn memory_usage(&self) -> usize {
        let f32_bytes = std::mem::size_of::<f32>();
        let mut bytes = self.qwen4exp.memory_usage();
        if let Some(recurrent) = self.recurrent.as_ref() {
            for state in recurrent.states.iter().flatten() {
                if let RecurrentLayerState::DeltaNet(d) = state {
                    bytes += (d.conv_state.len() + d.ssm_state.len()) * f32_bytes;
                }
            }
        }
        bytes
    }
}

/// The assembled `qwen4exp` text model.
#[derive(Debug)]
pub struct Qwen4ExpModel {
    config: ModelConfig,
    token_embedding: Tensor,
    hc_head: HcBlock,
    output: Linear,
    layers: Vec<Qwen4ExpLayer>,
    hc_count: usize,
    ple_table: Option<PleTable>,
    ple_geometry: PleHashGeometry,
    ple_conv_kernel: usize,
    recurrent_mask: Vec<bool>,
    recurrent_config: Option<RecurrentConfig>,
    /// The 1-D RoPE inverse-frequency table every attention layer uses,
    /// computed once at build so each forward borrows it instead of rebuilding
    /// it (see [`qwen4exp_attention_inv_freq`]).
    attention_inv_freq: Vec<f32>,
    /// Per-layer `true` where a fused device block owns the dense-attention
    /// K/V, so `init_state` skips the host cache for that layer. Empty (the
    /// default and every non-fused path) means every attention layer keeps its
    /// host cache.
    device_owned_attn: Vec<bool>,
}

/// Largest row any PLE head addresses: `max_h(offset[h] + vocab[h])`. The
/// table must have at least this many rows;
/// [`PleTable::gather`] alone only errors at runtime on the first token that
/// happens to hash past the end.
fn ple_required_rows(geom: &PleHashGeometry) -> ModelResult<usize> {
    let n_heads = geom.n_heads();
    if geom.head_offsets.len() < n_heads || geom.head_vocab_sizes.len() < n_heads {
        return Err(ModelError::ConfigError(format!(
            "PLE head arrays must have at least {n_heads} entries"
        )));
    }
    let mut required = 0usize;
    for h in 0..n_heads {
        let end = (geom.head_offsets[h] as usize)
            .checked_add(geom.head_vocab_sizes[h] as usize)
            .ok_or_else(|| ModelError::ConfigError("PLE head range overflows usize".into()))?;
        required = required.max(end);
    }
    Ok(required)
}

/// Load the model-wide PLE table, or `None` when the geometry derives no heads.
/// Validates that the table has at least [`ple_required_rows`] rows. Shared by
/// [`build_qwen4exp_model`] and [`Qwen4ExpEnvParts::from_source`] so a single-node
/// model and a pipeline shard see byte-identical PLE state and the same errors.
fn load_ple_table(
    source: &dyn ModelSource,
    ple_geometry: &PleHashGeometry,
) -> ModelResult<Option<PleTable>> {
    if ple_geometry.n_heads() == 0 {
        return Ok(None);
    }
    let gguf = source.gguf().ok_or_else(|| {
        ModelError::ConfigError(
            "qwen4exp PLE needs a GGUF-backed source for per_layer_token_embd.weight".into(),
        )
    })?;
    let table = PleTable::from_gguf(gguf, "per_layer_token_embd.weight")?;
    let required = ple_required_rows(ple_geometry)?;
    if table.rows() < required {
        return Err(ModelError::ConfigError(format!(
            "per_layer_token_embd.weight has {} rows, too few for the PLE head ranges \
             ({required})",
            table.rows()
        )));
    }
    Ok(Some(table))
}

/// Load one hyper-connection block from its four (or three) stored weights.
/// `n_embd` and `hc` are the config's `hidden_size` and
/// `qwen4exp.hyper_connection.count`; the grouped gamma may be stored 2D or
/// as the 1D reshape the checkpoint stores (see [`grouped_gamma`]).
// The tensor names, the config's grouped-gamma `(n_embd, hc)` and `eps` are
// disjoint inputs; a wrapper struct would not make the call sites clearer.
#[allow(clippy::too_many_arguments)]
fn load_hc_block(
    source: &dyn ModelSource,
    norm: &str,
    down: &str,
    up: &str,
    inject: Option<&str>,
    n_embd: usize,
    hc: usize,
    eps: f32,
) -> ModelResult<HcBlock> {
    let inject = match inject {
        Some(name) => Some(Linear::new(source.load_tensor(name)?, None)?),
        None => None,
    };
    HcBlock::new(
        source.load_tensor(norm)?,
        n_embd,
        hc,
        eps,
        Linear::new(source.load_tensor(down)?, None)?,
        Linear::new(source.load_tensor(up)?, None)?,
        inject,
    )
}

/// Load one PLE module from its six stored weights.
fn load_ple_layer(
    source: &dyn ModelSource,
    layer: usize,
    n_embd: usize,
    hc: usize,
    eps: f32,
) -> ModelResult<PleLayer> {
    let p = format!("blk.{layer}");
    PleLayer::new(
        Linear::new(source.load_tensor(&format!("{p}.ple_key.weight"))?, None)?,
        Linear::new(source.load_tensor(&format!("{p}.ple_value.weight"))?, None)?,
        source.load_tensor(&format!("{p}.ple_norm_key.weight"))?,
        source.load_tensor(&format!("{p}.ple_norm_query.weight"))?,
        source.load_tensor(&format!("{p}.ple_norm_conv.weight"))?,
        source.load_tensor(&format!("{p}.ple_conv1d.weight"))?,
        n_embd,
        hc,
        eps,
    )
}

/// Load the full-attention mixer of one layer, including the QSA indexer when
/// the layer's compress ratio is nonzero.
fn load_qwen4exp_attention(
    source: &dyn ModelSource,
    layer: usize,
    config: &ModelConfig,
    qsa: &QsaConfig,
    qe: &Qwen4ExpConfig,
) -> ModelResult<Qwen4ExpAttention> {
    let p = format!("blk.{layer}");
    let eps = config.norm_eps;
    let wq = Linear::new(source.load_tensor(&format!("{p}.attn_q.weight"))?, None)?;
    let wk = Linear::new(source.load_tensor(&format!("{p}.attn_k.weight"))?, None)?;
    let wv = Linear::new(source.load_tensor(&format!("{p}.attn_v.weight"))?, None)?;
    let wo = Linear::new(
        source.load_tensor(&format!("{p}.attn_output.weight"))?,
        None,
    )?;
    let q_norm = RMSNorm::new(source.load_tensor(&format!("{p}.attn_q_norm.weight"))?, eps)?;
    let k_norm = RMSNorm::new(source.load_tensor(&format!("{p}.attn_k_norm.weight"))?, eps)?;

    let ratio = qe.compress_ratios.get(layer).copied().unwrap_or(0) as usize;
    let indexer = if ratio > 0 {
        let iq = Linear::new(
            source.load_tensor(&format!("{p}.indexer.q_proj.weight"))?,
            None,
        )?;
        let ik = Linear::new(
            source.load_tensor(&format!("{p}.indexer.k_proj.weight"))?,
            None,
        )?;
        let iqn = RMSNorm::new(
            source.load_tensor(&format!("{p}.indexer.q_norm.weight"))?,
            eps,
        )?;
        let ikn = RMSNorm::new(
            source.load_tensor(&format!("{p}.indexer.k_norm.weight"))?,
            eps,
        )?;
        let neox = matches!(config.rope_config.rope_type, RopeType::NeoX);
        Some(Qwen4ExpAttn::new(
            iq,
            ik,
            iqn,
            ikn,
            qsa.index_n_heads,
            qsa.index_head_dim,
            qsa.index_top_k,
            ratio,
            config.rope_config.n_dims,
            config.rope_config.freq_base,
            config.rope_config.freq_scale,
            neox,
        )?)
    } else {
        None
    };

    Qwen4ExpAttention::new(
        wq,
        wk,
        wv,
        wo,
        q_norm,
        k_norm,
        indexer,
        config.num_heads,
        config.num_kv_heads,
        config.key_length,
        config.hidden_size,
        config.rope_config.n_dims,
    )
}

/// The 1-D RoPE inverse-frequency table a `qwen4exp` attention layer uses.
///
/// The M-RoPE schedule for a text position stream is the standard
/// `base^(-2i/n_dims)` schedule (see [`build_standard_inv_freq`]). Exposed so a
/// shard/coordinator can build a [`Qwen4ExpForwardEnv`] without duplicating the
/// schedule (and its IM-RoPE equivalence reasoning).
pub fn qwen4exp_attention_inv_freq(config: &ModelConfig) -> Vec<f32> {
    build_standard_inv_freq(
        config.rope_config.n_dims,
        config.rope_config.freq_base,
        config.rope_config.freq_scale,
    )
}

/// Gather `token_embd.weight` rows for `tokens` into a token-major
/// `[tokens.len(), n_embd]` buffer, so row `t` is the embedding of `tokens[t]`
/// (the gather is by token id).
///
/// The table is `[vocab, n_embd]` with `n_embd` contiguous (the GGUF `ne0`
/// dimension), so each token's row is a self-contained byte span. A quantized
/// table is dequantized **one row at a time** — the real Q4_K table is ~2.5 GB,
/// so dequantizing it whole would be a transient that size on every forward.
///
/// Shared by [`Qwen4ExpModel::embed_tokens`] and [`Qwen4ExpHead::embed`] so a
/// coordinator reproduces the single-node gather exactly.
pub fn gather_token_embeddings(
    table: &Tensor,
    vocab: usize,
    n_embd: usize,
    tokens: &[u32],
    backend: &dyn Backend,
) -> ModelResult<Vec<f32>> {
    for &t in tokens {
        if t as usize >= vocab {
            return Err(ModelError::InvalidMetadata {
                key: "token".into(),
                message: format!("Token ID {t} exceeds vocab size {vocab}"),
            });
        }
    }
    // The row stride below is derived from the caller's `n_embd`, so a table
    // whose own row width disagrees silently gathers a prefix of each row
    // (wrong logits, no error). The token-id bound cannot see that, and the
    // buffer-length guard only fires for rows past the end.
    let table_width = table.shape().first().copied().unwrap_or(0);
    if table_width != n_embd {
        return Err(ModelError::InvalidMetadata {
            key: "token_embd.weight".into(),
            message: format!(
                "token_embd.weight row width {table_width} does not match hidden_size {n_embd}"
            ),
        });
    }
    let dtype = table.dtype();
    let block = dtype.block_size();
    if n_embd == 0 || !n_embd.is_multiple_of(block) {
        return Err(ModelError::InvalidMetadata {
            key: "embedding".into(),
            message: format!(
                "embedding width {n_embd} is not a nonzero multiple of the {dtype:?} \
                 block size {block}"
            ),
        });
    }
    let row_bytes = n_embd / block * dtype.block_bytes();
    let data = table.data();
    let mut gathered = Vec::with_capacity(tokens.len() * n_embd);
    // Reused across rows: one staging tensor for the quantized row and one F32
    // output, so the gather allocates nothing per token.
    let mut row = (dtype != DType::F32).then(|| Tensor::zeros(vec![1, n_embd], dtype));
    let mut dequant = (dtype != DType::F32).then(|| Tensor::zeros(vec![1, n_embd], DType::F32));
    for &t in tokens {
        let token = t as usize;
        let start = token * row_bytes;
        let end = start + row_bytes;
        if end > data.len() {
            return Err(ModelError::InvalidMetadata {
                key: "embedding".into(),
                message: format!(
                    "Embedding index out of bounds: token_idx={t}, end={end}, \
                     embedding_len={}",
                    data.len()
                ),
            });
        }
        let span = &data[start..end];
        if dtype == DType::F32 {
            for c in span.as_chunks::<4>().0 {
                gathered.push(f32::from_le_bytes(*c));
            }
        } else {
            let row_t = row.as_mut().expect("staged for non-F32");
            row_t
                .data_mut()
                .expect("staging tensor is owned")
                .copy_from_slice(span);
            let out = dequant.as_mut().expect("staged for non-F32");
            backend.dequantize(row_t, out)?;
            gathered.extend_from_slice(out.as_f32()?);
        }
    }
    Ok(gathered)
}

/// Refuse `qwen4exp.expert_weights_scale != 1.0` on every path that builds the
/// MoE layers.
///
/// The forward threads the scale into its routed-expert weighting; the
/// generic `MoeLayer` has no such scale, so a non-unit value would silently
/// scale every routed expert wrong. `build_qwen4exp_model`,
/// `load_qwen4exp_layers_in` and `build_qwen4exp_head` all route through here,
/// so a shard cannot bypass the single-node refusal.
fn validate_qwen4exp_moe_scale(qe: &Qwen4ExpConfig) -> ModelResult<()> {
    if qe.expert_weights_scale != 1.0 {
        return Err(ModelError::ConfigError(format!(
            "qwen4exp.expert_weights_scale = {} is not modeled by the CPU MoE forward; \
             refusing rather than computing unscaled routed experts",
            qe.expert_weights_scale
        )));
    }
    Ok(())
}

/// Reject an expert mesh the generic `load_moe_layer` cannot build.
///
/// qwen4exp is always MoE, but the shared classifier reads `expert_count`,
/// `expert_used_count` and `expert_feed_forward_length` with `unwrap_or(0)`.
/// `load_moe_layer` divides `intermediate_size` by `expert_used_count` when the
/// expert width is absent (division by zero) and the router slices
/// `[..expert_used_count]` (a range panic when it exceeds `expert_count`), so a
/// malformed GGUF would abort `Engine::load` instead of returning a named
/// error. The V41 builder guards the identical class (`deepseek_v41.rs:5379`).
fn validate_qwen4exp_moe_geometry(config: &ModelConfig) -> ModelResult<()> {
    if config.num_experts == 0 {
        return Err(ModelError::InvalidMetadata {
            key: "qwen4exp.expert_count".into(),
            message: "qwen4exp is always MoE: expert_count must be nonzero".into(),
        });
    }
    if config.num_experts_per_token == 0 || config.num_experts_per_token > config.num_experts {
        return Err(ModelError::InvalidMetadata {
            key: "qwen4exp.expert_used_count".into(),
            message: format!(
                "must be within [1, expert_count {}], got {}",
                config.num_experts, config.num_experts_per_token
            ),
        });
    }
    if config.expert_intermediate_size == 0 {
        return Err(ModelError::InvalidMetadata {
            key: "qwen4exp.expert_feed_forward_length".into(),
            message: "qwen4exp is always MoE: expert_feed_forward_length must be nonzero".into(),
        });
    }
    Ok(())
}

/// Cross-check the loaded hyper-connection blocks, PLE conv kernels and PLE
/// table against the `qwen4exp.*` metadata that describes them.
///
/// `hyper_connection.low_rank`, `ple.conv_kernel` and
/// `embedding_length_per_layer_input` are recorded (and range-checked in the
/// loader) but never cross-checked against the weights they describe, so
/// nothing would otherwise notice a checkpoint whose metadata disagrees with
/// its tensors.
///
/// Every entry point loads a different subset — the single-node build has all
/// three, the coordinator only the head mixer, a pipeline shard only the
/// table — so each passes only what it loaded, and the rest stay empty.
fn validate_qwen4exp_build_geometry(
    qe: &Qwen4ExpConfig,
    config: &ModelConfig,
    hc_blocks: &[(String, usize)],
    ple_kernels: &[(usize, usize)],
    ple_table: Option<&PleTable>,
) -> ModelResult<()> {
    for (what, out_features) in hc_blocks {
        if *out_features != qe.hc_low_rank {
            return Err(ModelError::ConfigError(format!(
                "qwen4exp.hyper_connection.low_rank {} disagrees with {what} \
                 down projection out_features {}",
                qe.hc_low_rank, out_features
            )));
        }
    }
    // `ple.conv_kernel` sizes the PLE conv history in `Qwen4ExpState`
    // (`(ple_conv_kernel - 1) * ngram_size`), while `PleLayer::forward` runs
    // the loaded `ple_conv1d` kernel's own tap count. A mismatch would size the
    // history wrong (reading past or ignoring taps), so pin the two together.
    for (layer, kernel) in ple_kernels {
        if *kernel != qe.ple_conv_kernel {
            return Err(ModelError::ConfigError(format!(
                "qwen4exp.ple.conv_kernel {} disagrees with layer {layer}'s loaded \
                 ple_conv1d kernel {}",
                qe.ple_conv_kernel, kernel
            )));
        }
    }
    if let Some(table) = ple_table {
        let derived_heads = PleHashGeometry::from_config(qe).n_heads();
        if table.row_width() != qe.ple_head_dim {
            return Err(ModelError::ConfigError(format!(
                "qwen4exp.embedding_length_per_layer_input {} disagrees with the PLE \
                 table row width {}",
                qe.ple_head_dim,
                table.row_width()
            )));
        }
        if table.row_width().checked_mul(derived_heads) != Some(config.hidden_size) {
            return Err(ModelError::ConfigError(format!(
                "PLE geometry: row width {} x derived head count {derived_heads} != \
                 hidden_size {}",
                table.row_width(),
                config.hidden_size
            )));
        }
    }
    Ok(())
}

/// The head of a `qwen4exp` model: the token embedding, the final norm and the
/// output projection.
///
/// The final norm *is* `hc_head` (there is no `output_norm.weight`); it mixes
/// the hyper-connection streams down to `[n_embd, T]`. A pipeline coordinator
/// owns these pieces and applies them to the last shard's hidden state.
#[derive(Debug)]
pub struct Qwen4ExpHead {
    /// `token_embd.weight` (or its source), gathered by token id.
    pub token_embedding: Tensor,
    /// `output_hc_{norm,down,up}.weight`; the model's final norm.
    pub hc_head: HcBlock,
    /// `output.weight`, or the tied token embedding when the file omits it.
    pub output: Linear,
    /// Vocab width, for [`embed`](Self::embed)'s id check.
    pub vocab_size: usize,
    /// Hidden width, for [`embed`](Self::embed)'s row stride.
    pub hidden_size: usize,
}

impl Qwen4ExpHead {
    /// Gather the token embedding rows for `tokens`, identical to the
    /// single-node [`Qwen4ExpModel::embed_tokens`]. The distributed coordinator
    /// builds shard 0's widened residual from its own `token_embedding` via
    /// `DistributedModel::embedding_row`, so this is only the head-side
    /// counterpart the parity test uses to prove the two entry points agree.
    #[cfg(test)]
    pub fn embed(&self, tokens: &[u32], backend: &dyn Backend) -> ModelResult<Vec<f32>> {
        gather_token_embeddings(
            &self.token_embedding,
            self.vocab_size,
            self.hidden_size,
            tokens,
            backend,
        )
    }
}

/// Build only the head pieces of a `qwen4exp` model, for a coordinator that
/// runs the head itself over a pipeline's final hidden state.
///
/// Same weights and tied-embedding fallback `build_qwen4exp_model` uses, so the
/// head is byte-identical to the single-node one.
pub fn build_qwen4exp_head(
    source: &dyn ModelSource,
    config: &ModelConfig,
) -> ModelResult<Qwen4ExpHead> {
    let arch = source.architecture();
    if !matches!(arch, Architecture::Qwen4Exp) {
        return Err(ModelError::UnsupportedArchitecture(format!(
            "build_qwen4exp_head needs Qwen4Exp, got {arch:?}"
        )));
    }
    let qe = config
        .qwen4exp
        .as_ref()
        .ok_or_else(|| ModelError::MissingMetadata("qwen4exp config".into()))?;
    validate_qwen4exp_moe_scale(qe)?;
    let token_embedding = source.load_tensor("token_embd.weight")?;
    let output = match source.try_load_tensor("output.weight")? {
        Some(w) => Linear::new(w, None)?,
        None => Linear::new(token_embedding.clone(), None)?,
    };
    let hc_head = load_hc_block(
        source,
        "output_hc_norm.weight",
        "output_hc_down.weight",
        "output_hc_up.weight",
        None,
        config.hidden_size,
        qe.hc_count,
        config.norm_eps,
    )?;
    validate_qwen4exp_build_geometry(
        qe,
        config,
        &[("the head mixer".to_string(), hc_head.down.out_features)],
        &[],
        None,
    )?;
    Ok(Qwen4ExpHead {
        token_embedding,
        hc_head,
        output,
        vocab_size: config.vocab_size,
        hidden_size: config.hidden_size,
    })
}

/// Build only the `qwen4exp` layers in `range`, as a pipeline shard does.
///
/// Same per-layer builder and schedule `build_qwen4exp_model` uses, so a
/// shard's layers are byte-identical to a single-node build's. `range` is over
/// the whole model's layer indices; the returned vector is in ascending order
/// and its slot `i` is the model's layer `range.start + i`. Per-sequence state
/// for the result comes from [`Qwen4ExpSequenceState::for_layers`] over the
/// same vector.
pub fn load_qwen4exp_layers_in(
    source: &dyn ModelSource,
    range: std::ops::Range<usize>,
    config: &ModelConfig,
) -> ModelResult<Vec<Qwen4ExpLayer>> {
    let arch = source.architecture();
    if !matches!(arch, Architecture::Qwen4Exp) {
        return Err(ModelError::UnsupportedArchitecture(format!(
            "load_qwen4exp_layers_in needs Qwen4Exp, got {arch:?}"
        )));
    }
    let num_layers = config.num_layers;
    if range.end > num_layers {
        return Err(ModelError::ConfigError(format!(
            "layer range {}..{} exceeds the model's {} layers",
            range.start, range.end, num_layers
        )));
    }
    let qe = config
        .qwen4exp
        .as_ref()
        .ok_or_else(|| ModelError::MissingMetadata("qwen4exp config".into()))?;
    validate_qwen4exp_moe_scale(qe)?;
    validate_qwen4exp_moe_geometry(config)?;
    if qe.recurrent_layers.len() != num_layers || qe.ple_layers.len() != num_layers {
        return Err(ModelError::InvalidMetadata {
            key: "qwen4exp.attention.recurrent_layers".into(),
            message: format!("schedule must have {num_layers} entries"),
        });
    }
    let qsa = config
        .qsa
        .clone()
        .ok_or_else(|| ModelError::MissingMetadata("qwen4exp QSA config".into()))?;
    // The attention mixer uses one `head_dim` for both, so the key and value
    // head widths must match.
    if config.key_length != config.value_length {
        return Err(ModelError::ConfigError(format!(
            "qwen4exp key_length {} and value_length {} must match",
            config.key_length, config.value_length
        )));
    }
    let eps = config.norm_eps;
    let n_embd = config.hidden_size;
    let hc = qe.hc_count;

    let mut layers = Vec::with_capacity(range.len());
    let mut hc_blocks: Vec<(String, usize)> = Vec::with_capacity(range.len() * 2);
    let mut ple_kernels: Vec<(usize, usize)> = Vec::new();
    for il in range {
        let hc_attn = load_hc_block(
            source,
            &format!("blk.{il}.hc_attn_norm.weight"),
            &format!("blk.{il}.hc_attn_down.weight"),
            &format!("blk.{il}.hc_attn_up.weight"),
            Some(&format!("blk.{il}.hc_attn_inject.weight")),
            n_embd,
            hc,
            eps,
        )?;
        let hc_ffn = load_hc_block(
            source,
            &format!("blk.{il}.hc_ffn_norm.weight"),
            &format!("blk.{il}.hc_ffn_down.weight"),
            &format!("blk.{il}.hc_ffn_up.weight"),
            Some(&format!("blk.{il}.hc_ffn_inject.weight")),
            n_embd,
            hc,
            eps,
        )?;
        hc_blocks.push((format!("layer {il} hc_attn"), hc_attn.down.out_features));
        hc_blocks.push((format!("layer {il} hc_ffn"), hc_ffn.down.out_features));
        let mixer = if qe.recurrent_layers[il] {
            Qwen4ExpMixer::Gdn(Box::new(load_deltanet_layer(source, il)?))
        } else {
            Qwen4ExpMixer::Attn(Box::new(load_qwen4exp_attention(
                source, il, config, &qsa, qe,
            )?))
        };
        let ffn = load_moe_layer(source, il)?;
        let ple = if qe.ple_layers[il] {
            let ple = load_ple_layer(source, il, n_embd, hc, eps)?;
            ple_kernels.push((il, ple.kernel));
            Some(ple)
        } else {
            None
        };
        layers.push(Qwen4ExpLayer {
            hc_attn,
            hc_ffn,
            mixer,
            ffn,
            ple,
        });
    }
    // The same cross-checks the single-node build runs, so a shard cannot
    // load a range whose geometry the metadata describes wrongly.
    validate_qwen4exp_build_geometry(qe, config, &hc_blocks, &ple_kernels, None)?;
    Ok(layers)
}

/// Immutable, model-wide pieces a range forward reads besides the layers
/// themselves: the hyper-connection stream count, the PLE geometry/table and
/// the RoPE inverse-frequency table.
///
/// A shard builds the same values from its config (and PLE table, when it owns
/// the PLE layer) via [`Qwen4ExpForwardEnv::new`]; the single-node model uses
/// [`Qwen4ExpForwardEnv::from_model`].
pub struct Qwen4ExpForwardEnv<'a> {
    /// Hyper-connection residual streams.
    pub hc_count: usize,
    /// n-gram geometry that turns a token window into PLE table rows.
    pub ple_geometry: &'a PleHashGeometry,
    /// PLE table, `Some` iff the model has a PLE layer.
    pub ple_table: Option<&'a PleTable>,
    /// The 1-D RoPE inverse-frequency table every attention layer uses (see
    /// [`qwen4exp_attention_inv_freq`]). Borrowed from the model/parts when one
    /// already owns it, owned when built from a bare config, so `env()` never
    /// clones it.
    pub inv_freq: Cow<'a, [f32]>,
}

impl<'a> Qwen4ExpForwardEnv<'a> {
    /// Build from a config and the PLE pieces, for a shard/coordinator that has
    /// no assembled model.
    pub fn new(
        hc_count: usize,
        ple_geometry: &'a PleHashGeometry,
        ple_table: Option<&'a PleTable>,
        config: &ModelConfig,
    ) -> Self {
        Self {
            hc_count,
            ple_geometry,
            ple_table,
            inv_freq: Cow::Owned(qwen4exp_attention_inv_freq(config)),
        }
    }

    /// Borrow the model-wide fields out of an assembled model.
    pub fn from_model(model: &'a Qwen4ExpModel) -> Self {
        Self {
            hc_count: model.hc_count,
            ple_geometry: &model.ple_geometry,
            ple_table: model.ple_table.as_ref(),
            inv_freq: Cow::Borrowed(model.attention_inv_freq()),
        }
    }
}

/// The model-wide pieces a shard needs to build a [`Qwen4ExpForwardEnv`] per
/// forward, owned rather than borrowed.
///
/// A single-node model already holds these on [`Qwen4ExpModel`]; a pipeline
/// shard has only a layer range and a config, so it materializes the PLE
/// geometry/table (when the model has a PLE layer) and the RoPE inverse
/// frequencies once at load and hands out a borrowed env on each forward.
pub struct Qwen4ExpEnvParts {
    /// Hyper-connection residual streams.
    pub hc_count: usize,
    /// n-gram geometry for the PLE hash.
    pub ple_geometry: PleHashGeometry,
    /// PLE table, `Some` iff the model has a PLE layer.
    pub ple_table: Option<PleTable>,
    /// The 1-D RoPE inverse-frequency table attention layers use.
    pub inv_freq: Vec<f32>,
}

impl Qwen4ExpEnvParts {
    /// Load the model-wide pieces from `source`, mirroring
    /// [`build_qwen4exp_model`]'s own load (same geometry, same required-row
    /// validation), so a shard's env is byte-identical to the single-node
    /// one.
    pub fn from_source(source: &dyn ModelSource, config: &ModelConfig) -> ModelResult<Self> {
        if !matches!(source.architecture(), Architecture::Qwen4Exp) {
            return Err(ModelError::UnsupportedArchitecture(format!(
                "Qwen4ExpEnvParts needs Qwen4Exp, got {:?}",
                source.architecture()
            )));
        }
        let qe = config
            .qwen4exp
            .as_ref()
            .ok_or_else(|| ModelError::MissingMetadata("qwen4exp config".into()))?;
        let ple_geometry = PleHashGeometry::from_config(qe);
        let ple_table = load_ple_table(source, &ple_geometry)?;
        validate_qwen4exp_build_geometry(qe, config, &[], &[], ple_table.as_ref())?;
        Ok(Self {
            hc_count: qe.hc_count,
            ple_geometry,
            ple_table,
            inv_freq: qwen4exp_attention_inv_freq(config),
        })
    }

    /// Borrow an env for one forward.
    pub fn env(&self) -> Qwen4ExpForwardEnv<'_> {
        Qwen4ExpForwardEnv {
            hc_count: self.hc_count,
            ple_geometry: &self.ple_geometry,
            ple_table: self.ple_table.as_ref(),
            inv_freq: Cow::Borrowed(&self.inv_freq),
        }
    }
}

/// PLE row indices for `tokens`, using `history` (every token before this
/// chunk) to build each token's n-gram window. `row_indices` applies the EOS
/// cut and treats a missing predecessor as EOS.
fn ple_row_indices(
    geometry: &PleHashGeometry,
    history: &[u32],
    tokens: &[u32],
    base_pos: usize,
) -> ModelResult<Vec<u32>> {
    let n_heads = geometry.n_heads();
    let ngram = geometry.ngram_size;
    let eos = geometry.eos_token_id;
    let mut rows = Vec::with_capacity(n_heads * tokens.len());
    // Reuse one window across tokens; every slot is reassigned each pass, so
    // the hot path does not allocate a window per token.
    let mut window = vec![eos; ngram];
    for (t, &tok) in tokens.iter().enumerate() {
        let cur = base_pos + t;
        for (s, slot) in window.iter_mut().enumerate() {
            *slot = if s == 0 {
                tok
            } else if s <= t {
                tokens[t - s]
            } else if cur >= s {
                history.get(cur - s).copied().unwrap_or(eos)
            } else {
                eos
            };
        }
        rows.extend(geometry.row_indices(&window)?);
    }
    Ok(rows)
}

/// Run the per-layer body of a `qwen4exp` forward over every layer in
/// `layers`, returning the updated residual `[n_embd, hc, n]`.
///
/// This is the loop [`Qwen4ExpModel::run_impl`] used to inline. Single-node
/// passes the whole layer vector; a pipeline shard passes the vector
/// [`load_qwen4exp_layers_in`] returned for its absolute range. There is no
/// range parameter: the slice *is* the range, so a caller cannot pass a
/// model-absolute range and index past the end. `state` and `recurrent` are
/// indexed by the layer's position within `layers`, so they must come from
/// [`Qwen4ExpSequenceState::for_layers`] over the same slice. `tokens` is the
/// current chunk and `base_pos` its first absolute position; `residual` is the
/// widened embedding for that chunk (`[hidden_size, env.hc_count, tokens.len()]`,
/// as built by the model's embedding widening or [`Qwen4ExpHead::embed`]).
// The env, layer slice, tokens, position, residual, the two state refs and the
// backend are each owned by a different caller; a context struct would only
// move the argument list.
#[allow(clippy::too_many_arguments)]
pub fn qwen4exp_forward_range(
    env: &Qwen4ExpForwardEnv<'_>,
    layers: &[Qwen4ExpLayer],
    tokens: &[u32],
    base_pos: usize,
    residual: Tensor,
    state: &mut Qwen4ExpState,
    recurrent: &mut Option<RecurrentState>,
    backend: &dyn Backend,
) -> ModelResult<Tensor> {
    qwen4exp_forward_range_impl(
        env,
        layers,
        tokens,
        base_pos,
        residual,
        state,
        recurrent,
        backend,
        None,
        None::<&mut dyn Qwen4ExpHcHook>,
    )
}

/// [`qwen4exp_forward_range`] with an optional oracle-trace sink. Kept
/// crate-internal because [`Qwen4ExpTrace`] is; production callers use the
/// public wrapper.
// Same arguments as the public wrapper plus the mutually-exclusive trace and
// hook sinks; bundling would not reduce the coupling.
#[allow(clippy::too_many_arguments)]
pub(crate) fn qwen4exp_forward_range_impl<H>(
    env: &Qwen4ExpForwardEnv<'_>,
    layers: &[Qwen4ExpLayer],
    tokens: &[u32],
    base_pos: usize,
    residual: Tensor,
    state: &mut Qwen4ExpState,
    recurrent: &mut Option<RecurrentState>,
    backend: &dyn Backend,
    mut trace: Option<&mut Vec<Qwen4ExpTrace>>,
    mut hook: Option<&mut H>,
) -> ModelResult<Tensor>
where
    H: Qwen4ExpHcHook + ?Sized,
{
    let n = tokens.len();
    let shape = residual.shape();
    let expected = vec![*shape.first().unwrap_or(&0), env.hc_count, n];
    if shape.len() != 3 || shape[1] != env.hc_count || shape[2] != n {
        return Err(ModelError::TensorShapeMismatch {
            name: "qwen4exp residual".into(),
            expected,
            got: shape.to_vec(),
        });
    }
    let n_embd = shape[0];
    let hc = env.hc_count;
    // `state` is indexed by the layer's position in `layers`, not by absolute
    // layer index; a state built for a different slice (or none) would read out
    // of bounds in the loop below. Refuse instead of panicking.
    if state.caches.len() != layers.len()
        || state.scratches.len() != layers.len()
        || state.ple_history.len() != layers.len()
    {
        return Err(ModelError::ConfigError(format!(
            "qwen4exp state has {} cache(s), {} scratch(es) and {} PLE history slot(s) \
             for {} layer(s); state must come from Qwen4ExpState::for_layers over the \
             same slice",
            state.caches.len(),
            state.scratches.len(),
            state.ple_history.len(),
            layers.len()
        )));
    }
    if let Some(rs) = recurrent.as_ref()
        && rs.states.len() != layers.len()
    {
        return Err(ModelError::ConfigError(format!(
            "qwen4exp recurrent state has {} layer slot(s) for {} layer(s)",
            rs.states.len(),
            layers.len()
        )));
    }
    let mut res = residual;

    for (layer_idx, layer) in layers.iter().enumerate() {
        let li = layer_idx as i32;
        if let Some(ple) = layer.ple.as_ref() {
            let rows = ple_row_indices(env.ple_geometry, &state.ple_tokens, tokens, base_pos)?;
            let (new_res, norm) = {
                let table = env.ple_table.ok_or_else(|| {
                    ModelError::ConfigError("qwen4exp PLE layer without a table".into())
                })?;
                let hist = state.ple_history[layer_idx]
                    .as_ref()
                    .map(|h| h.as_slice())
                    .unwrap_or(&[]);
                ple.forward_with_norm(
                    table,
                    &rows,
                    &res,
                    hist,
                    env.ple_geometry.ngram_size,
                    backend,
                )?
            };
            res = new_res;
            if let Some(h) = state.ple_history[layer_idx].as_mut() {
                h.push(&norm, n);
            }
        }

        let mut attn_mix = HcMixTrace::default();
        let (mixed, inject) = match hook.as_deref_mut() {
            Some(h) => h.hc_mix(&layer.hc_attn, &res, hc, backend)?,
            // The hook and the oracle-trace sink are mutually exclusive by
            // construction (`run_with_trace` passes no hook), so the capture
            // stays on the host branch.
            None if trace.is_some() => {
                layer
                    .hc_attn
                    .mix_inner(&res, hc, backend, Some(&mut attn_mix))?
            }
            None => layer.hc_attn.mix_inner(&res, hc, backend, None)?,
        };
        if let Some(out) = trace.as_mut() {
            out.push(Qwen4ExpTrace {
                name: "hc_norm",
                layer: li,
                phase: "mix_attn",
                data: attn_mix.norm,
            });
            out.push(Qwen4ExpTrace {
                name: "hc_gate",
                layer: li,
                phase: "mix_attn",
                data: attn_mix.gate,
            });
            out.push(Qwen4ExpTrace {
                name: "hc_mixed",
                layer: li,
                phase: "mix_attn",
                data: flatten_ggml_2d(mixed.as_f32()?, n_embd, n),
            });
            out.push(Qwen4ExpTrace {
                name: "hc_inject",
                layer: li,
                phase: "mix_attn",
                data: flatten_ggml_2d(inject.as_f32()?, hc, n),
            });
        }

        // A device hook may run the whole GDN block itself; a dense-attention
        // layer may likewise run on device. QSA/indexer layers, an unhandled
        // page or no hook at all stay on the host `mixer_forward` path.
        // `device_block` is owned, so the hook borrow ends here and the later
        // `hc_combine` can reborrow it.
        let mut device_block = None;
        if let (Qwen4ExpMixer::Gdn(delta), Some(h)) = (&layer.mixer, hook.as_deref_mut()) {
            device_block = h.gdn_forward(layer_idx, delta, &mixed, backend)?;
        }
        if device_block.is_none()
            && let (Qwen4ExpMixer::Attn(attn), Some(h)) = (&layer.mixer, hook.as_deref_mut())
        {
            device_block = h.attn_forward(
                layer_idx,
                attn,
                &mixed,
                base_pos,
                env.inv_freq.as_ref(),
                backend,
            )?;
        }
        let block_out = match device_block {
            Some(out) => out,
            None => mixer_forward(
                layer,
                &mixed,
                base_pos,
                layer_idx,
                state,
                recurrent,
                env.inv_freq.as_ref(),
                backend,
            )?,
        };
        if let Some(out) = trace.as_mut() {
            let name = match &layer.mixer {
                Qwen4ExpMixer::Gdn(_) => "linear_attn_out",
                Qwen4ExpMixer::Attn(_) => "attn_output",
            };
            out.push(Qwen4ExpTrace {
                name,
                layer: li,
                phase: "mixer",
                data: flatten_ggml_2d(block_out.as_f32()?, n_embd, n),
            });
        }
        res = match hook.as_deref_mut() {
            Some(h) => h.hc_combine(&res, &block_out, &inject, hc, backend)?,
            None => hc_combine(&res, &block_out, &inject, hc, backend)?,
        };
        if let Some(out) = trace.as_mut() {
            out.push(Qwen4ExpTrace {
                name: "hc_combine",
                layer: li,
                phase: "combine_attn",
                data: flatten_ggml_hc(res.as_f32()?, n_embd, hc, n),
            });
        }

        let mut ffn_mix = HcMixTrace::default();
        let (mixed, inject) = match hook.as_deref_mut() {
            Some(h) => h.hc_mix(&layer.hc_ffn, &res, hc, backend)?,
            None if trace.is_some() => {
                layer
                    .hc_ffn
                    .mix_inner(&res, hc, backend, Some(&mut ffn_mix))?
            }
            None => layer.hc_ffn.mix_inner(&res, hc, backend, None)?,
        };
        if let Some(out) = trace.as_mut() {
            out.push(Qwen4ExpTrace {
                name: "hc_norm",
                layer: li,
                phase: "mix_ffn",
                data: ffn_mix.norm,
            });
            out.push(Qwen4ExpTrace {
                name: "hc_gate",
                layer: li,
                phase: "mix_ffn",
                data: ffn_mix.gate,
            });
            out.push(Qwen4ExpTrace {
                name: "hc_mixed",
                layer: li,
                phase: "mix_ffn",
                data: flatten_ggml_2d(mixed.as_f32()?, n_embd, n),
            });
            out.push(Qwen4ExpTrace {
                name: "hc_inject",
                layer: li,
                phase: "mix_ffn",
                data: flatten_ggml_2d(inject.as_f32()?, hc, n),
            });
        }

        let ffn_out = match hook.as_deref_mut() {
            Some(h) => match h.moe_forward(layer_idx, &layer.ffn, &mixed, n, backend)? {
                Some(out) => out,
                None => moe_forward(&layer.ffn, &mixed, n, backend)?,
            },
            None => moe_forward(&layer.ffn, &mixed, n, backend)?,
        };
        if let Some(out) = trace.as_mut() {
            out.push(Qwen4ExpTrace {
                name: "ffn_out",
                layer: li,
                phase: "ffn",
                data: flatten_ggml_2d(ffn_out.as_f32()?, n_embd, n),
            });
        }
        res = match hook.as_deref_mut() {
            Some(h) => h.hc_combine(&res, &ffn_out, &inject, hc, backend)?,
            None => hc_combine(&res, &ffn_out, &inject, hc, backend)?,
        };
        if let Some(out) = trace.as_mut() {
            out.push(Qwen4ExpTrace {
                name: "hc_combine",
                layer: li,
                phase: "combine_ffn",
                data: flatten_ggml_hc(res.as_f32()?, n_embd, hc, n),
            });
        }
    }

    state.ple_tokens.extend_from_slice(tokens);
    Ok(res)
}

/// Build a [`Qwen4ExpModel`] from any [`ModelSource`].
///
/// Mirrors the oracle's `load_arch_tensors` + layer loop: the head mixer
/// (`output_hc_*`) *is* the final norm, and every layer runs
/// `PLE? -> hc_mix -> (GDN|QSA) -> hc_combine -> hc_mix -> MoE ->
/// hc_combine`.
pub fn build_qwen4exp_model(source: &dyn ModelSource) -> ModelResult<Qwen4ExpModel> {
    let arch = source.architecture();
    if !matches!(arch, Architecture::Qwen4Exp) {
        return Err(ModelError::UnsupportedArchitecture(format!(
            "build_qwen4exp_model needs Qwen4Exp, got {arch:?}"
        )));
    }
    let config = source.config().clone();
    let qe = config
        .qwen4exp
        .clone()
        .ok_or_else(|| ModelError::MissingMetadata("qwen4exp config".into()))?;
    // The forward threads `expert_weights_scale` into its MoE; the generic
    // `MoeLayer` has no such scale, so a non-unit value is refused rather than
    // silently ignored (which would
    // scale every routed expert wrong). The shard entry points check it too.
    validate_qwen4exp_moe_scale(&qe)?;
    let num_layers = config.num_layers;
    if qe.recurrent_layers.len() != num_layers || qe.ple_layers.len() != num_layers {
        return Err(ModelError::InvalidMetadata {
            key: "qwen4exp.attention.recurrent_layers".into(),
            message: format!("schedule must have {num_layers} entries"),
        });
    }
    // Load the head first, then the model-wide PLE pieces, exactly in the
    // order the original inline build did, so a malformed model still reports
    // the same error first.
    let head = build_qwen4exp_head(source, &config)?;

    let ple_geometry = PleHashGeometry::from_config(&qe);
    let ple_table = load_ple_table(source, &ple_geometry)?;

    // Same per-layer loader a pipeline shard calls for a sub-range; it also
    // re-checks the QSA config and the key/value head dims.
    let layers = load_qwen4exp_layers_in(source, 0..num_layers, &config)?;

    // The head and per-layer cross-checks run inside `build_qwen4exp_head`
    // and `load_qwen4exp_layers_in`; this build also materializes the PLE
    // table, so re-run just the table half through the same shared validator.
    validate_qwen4exp_build_geometry(&qe, &config, &[], &[], ple_table.as_ref())?;

    let recurrent_config = layers.iter().find_map(|l| match &l.mixer {
        Qwen4ExpMixer::Gdn(d) => Some(RecurrentConfig::DeltaNet(d.config.clone())),
        Qwen4ExpMixer::Attn(_) => None,
    });
    let attention_inv_freq = qwen4exp_attention_inv_freq(&config);

    Ok(Qwen4ExpModel {
        hc_count: qe.hc_count,
        ple_conv_kernel: qe.ple_conv_kernel,
        recurrent_mask: qe.recurrent_layers.clone(),
        recurrent_config,
        config,
        token_embedding: head.token_embedding,
        hc_head: head.hc_head,
        output: head.output,
        layers,
        ple_table,
        ple_geometry,
        attention_inv_freq,
        device_owned_attn: Vec::new(),
    })
}

impl Qwen4ExpModel {
    /// Number of hyper-connection residual streams.
    pub fn hc_count(&self) -> usize {
        self.hc_count
    }

    /// Declare the dense-attention layers a fused device block owns, so
    /// [`Self::init_state`] does not allocate their host K/V cache. Only the
    /// fused CUDA engine calls this, and it installs its hook on every forward,
    /// so those layers never reach the host `mixer_forward`. The mask is
    /// indexed by [`Self::layers`] position and must cover every layer.
    ///
    /// `pub(crate)` on purpose: a mask set without the matching hook would make
    /// [`Self::forward`]/[`Self::run_hooked`] fail on a missing host cache.
    #[cfg(feature = "cuda")]
    pub(crate) fn set_device_owned_attention(&mut self, mask: Vec<bool>) -> ModelResult<()> {
        if mask.len() != self.layers.len() {
            return Err(ModelError::ConfigError(format!(
                "qwen4exp device-owned attention mask has {} entries for {} layers",
                mask.len(),
                self.layers.len()
            )));
        }
        self.device_owned_attn = mask;
        Ok(())
    }

    /// The per-layer modules: the source for weight upload, the fused CUDA
    /// device blocks and residency probe, and diagnostics/tests.
    pub fn layers(&self) -> &[Qwen4ExpLayer] {
        &self.layers
    }

    /// The PLE table, when the model has a PLE layer. Test-only accessor: the
    /// forward reaches the table through `ple_geometry`, so nothing in the
    /// library reads this back.
    #[cfg(test)]
    pub(crate) fn ple_table(&self) -> Option<&PleTable> {
        self.ple_table.as_ref()
    }

    /// The token embedding table, for GPU weight upload.
    pub fn token_embedding(&self) -> &Tensor {
        &self.token_embedding
    }

    /// The output (LM head) projection, for GPU weight upload.
    pub fn output(&self) -> &Linear {
        &self.output
    }

    /// The head hyper-connection mixer (which *is* the final norm), for GPU
    /// weight upload.
    pub fn hc_head(&self) -> &HcBlock {
        &self.hc_head
    }

    /// The 1-D RoPE inverse-frequency table `run` passes to every attention
    /// layer, computed once at build (see [`qwen4exp_attention_inv_freq`]).
    fn attention_inv_freq(&self) -> &[f32] {
        &self.attention_inv_freq
    }

    /// Gather the `token_embd.weight` rows for `tokens`; see
    /// [`gather_token_embeddings`].
    fn embed_tokens(&self, tokens: &[u32], backend: &dyn Backend) -> ModelResult<Vec<f32>> {
        gather_token_embeddings(
            &self.token_embedding,
            self.config.vocab_size,
            self.config.hidden_size,
            tokens,
            backend,
        )
    }

    /// Fresh per-sequence caches for every attention and PLE layer, indexed by
    /// the layer's position in `self.layers`.
    fn init_state(&self) -> ModelResult<Qwen4ExpState> {
        Qwen4ExpState::build(
            &self.layers,
            &self.config,
            self.hc_count,
            self.ple_conv_kernel,
            self.ple_geometry.ngram_size,
            &self.device_owned_attn,
        )
    }

    /// Run the whole stack, returning the post-head-mixer hidden states
    /// `[n_embd, n]`.
    fn run(&self, tokens: &[u32], ctx: &mut InferenceContext) -> ModelResult<Tensor> {
        self.run_impl(tokens, ctx, None, None::<&mut dyn Qwen4ExpHcHook>)
    }

    /// [`run`](Self::run) with an optional oracle-trace sink. `trace` is only
    /// ever `Some` from [`run_with_trace`](Self::run_with_trace); production
    /// forwards pass `None`, so each capture block below is skipped entirely
    /// (no extra arithmetic, allocations or tensor reads) and the result is
    /// bit-identical to [`run`](Self::run).
    fn run_impl<H>(
        &self,
        tokens: &[u32],
        ctx: &mut InferenceContext,
        mut trace: Option<&mut Vec<Qwen4ExpTrace>>,
        hook: Option<&mut H>,
    ) -> ModelResult<Tensor>
    where
        H: Qwen4ExpHcHook + ?Sized,
    {
        let n = tokens.len();
        if n == 0 {
            return Err(ModelError::ConfigError(
                "qwen4exp forward got an empty token list".into(),
            ));
        }
        let new_pos = ctx
            .position
            .checked_add(n)
            .ok_or_else(|| ModelError::ConfigError("qwen4exp position overflow".into()))?;
        if new_pos > self.config.max_seq_len {
            return Err(ModelError::ContextLengthExceeded {
                current: new_pos,
                max: self.config.max_seq_len,
            });
        }
        let backend_arc = ctx.backend.clone();
        let backend = backend_arc.as_ref();
        let n_embd = self.config.hidden_size;
        let hc = self.hc_count;
        let base_pos = ctx.position;

        let emb = self.embed_tokens(tokens, backend)?;
        let mut res = Tensor::zeros(vec![n_embd, hc, n], DType::F32);
        {
            let d = res.as_f32_mut()?;
            for t in 0..n {
                for c in 0..hc {
                    for e in 0..n_embd {
                        d[(e * hc + c) * n + t] = emb[t * n_embd + e];
                    }
                }
            }
        }
        let (q4_state, recurrent_state) = (&mut ctx.qwen4exp_state, &mut ctx.recurrent_state);
        if q4_state.is_none() {
            *q4_state = Some(self.init_state()?);
        }
        let state = q4_state
            .as_mut()
            .ok_or_else(|| ModelError::ConfigError("qwen4exp state failed to initialize".into()))?;

        // The single-node forward runs the whole layer vector through the same
        // function a pipeline shard calls.
        let env = Qwen4ExpForwardEnv::from_model(self);
        res = qwen4exp_forward_range_impl(
            &env,
            &self.layers,
            tokens,
            base_pos,
            res,
            state,
            recurrent_state,
            backend,
            trace.as_deref_mut(),
            hook,
        )?;

        let (hidden, _inject) = self.hc_head.mix(&res, hc, backend)?;
        if let Some(out) = trace.as_mut() {
            out.push(Qwen4ExpTrace {
                name: "result_norm",
                layer: -1,
                phase: "head",
                data: flatten_ggml_2d(hidden.as_f32()?, n_embd, n),
            });
        }
        ctx.position = new_pos;
        Ok(hidden)
    }

    /// Run the stack and return the post-head-mixer hidden states plus every
    /// oracle-capture activation (in capture order). Test-only: the crate's
    /// oracle-trace harness is the only caller.
    #[cfg(test)]
    pub(crate) fn run_with_trace(
        &self,
        tokens: &[u32],
        ctx: &mut InferenceContext,
    ) -> ModelResult<(Tensor, Vec<Qwen4ExpTrace>)> {
        let mut trace = Vec::new();
        let hidden = self.run_impl(
            tokens,
            ctx,
            Some(&mut trace),
            None::<&mut dyn Qwen4ExpHcHook>,
        )?;
        Ok((hidden, trace))
    }

    /// [`run`](Self::run) with a per-layer device hook. `pub(crate)` so the
    /// fused CUDA engine can route the HC, GDN, attention and MoE blocks
    /// through its device kernels while this remains the single orchestrator;
    /// every other caller passes no hook and runs the host path unchanged.
    #[cfg(feature = "cuda")]
    pub(crate) fn run_hooked(
        &self,
        tokens: &[u32],
        ctx: &mut InferenceContext,
        hook: &mut dyn Qwen4ExpHcHook,
    ) -> ModelResult<Tensor> {
        self.run_impl(tokens, ctx, None, Some(hook))
    }

    /// The hidden state of the last token in `[n_embd, T]`.
    ///
    /// `pub(crate)` so a distributed coordinator's `hidden_states` returns the
    /// same shape the single-node model does -- the last token only -- rather
    /// than a second, drifting copy of this.
    pub(crate) fn last_column(hidden: &Tensor) -> ModelResult<Tensor> {
        let shape = hidden.shape();
        let rows = *shape.first().ok_or_else(|| {
            ModelError::ConfigError("last_column on a tensor with no dimensions".into())
        })?;
        let cols = *shape.get(1).unwrap_or(&1);
        if cols == 0 {
            return Err(ModelError::ConfigError(
                "last_column on a tensor with no columns".into(),
            ));
        }
        let d = hidden.as_f32()?;
        let mut v = vec![0.0f32; rows];
        for (r, slot) in v.iter_mut().enumerate() {
            *slot = d[r * cols + (cols - 1)];
        }
        Tensor::from_f32(&v, vec![rows]).map_err(Into::into)
    }
}

/// Run one layer's token mixer over all `n` tokens of `mixed`
/// (`[n_embd, n]`), returning the block output `[n_embd, n]`.
///
/// `layer_idx` is the layer's position in the slice the caller forwards, so
/// `state` and `recurrent` must be indexed the same way (see
/// [`Qwen4ExpSequenceState::for_layers`] / [`Qwen4ExpState::for_layers`]).
// The layer, its input, the position, the state/recurrent refs and the RoPE
// table are each owned by a different caller field; a wrapper would only move
// the argument list to its constructor.
#[allow(clippy::too_many_arguments)]
fn mixer_forward(
    layer: &Qwen4ExpLayer,
    mixed: &Tensor,
    base_pos: usize,
    layer_idx: usize,
    state: &mut Qwen4ExpState,
    recurrent: &mut Option<RecurrentState>,
    inv_freq: &[f32],
    backend: &dyn Backend,
) -> ModelResult<Tensor> {
    let n_embd = mixed.shape()[0];
    let n = mixed.shape()[1];
    if layer_idx >= state.caches.len() || layer_idx >= state.scratches.len() {
        return Err(ModelError::ConfigError(format!(
            "qwen4exp layer {layer_idx} out of range for {} state slot(s)",
            state.caches.len()
        )));
    }
    let md = mixed.as_f32()?;
    let mut out = Tensor::zeros(vec![n_embd, n], DType::F32);
    // Reused across tokens so the per-token mixer loop allocates nothing.
    let mut x = Tensor::zeros(vec![n_embd], DType::F32);

    match &layer.mixer {
        Qwen4ExpMixer::Gdn(delta) => {
            let ds = recurrent
                .as_mut()
                .and_then(|rs| rs.states.get_mut(layer_idx))
                .and_then(|s| s.as_mut())
                .and_then(|s| match s {
                    RecurrentLayerState::DeltaNet(d) => Some(d),
                    _ => None,
                })
                .ok_or_else(|| {
                    ModelError::ConfigError(format!(
                        "qwen4exp layer {layer_idx}: missing DeltaNet recurrent state"
                    ))
                })?;
            let od = out.as_f32_mut()?;
            for t in 0..n {
                {
                    let xd = x.as_f32_mut()?;
                    for e in 0..n_embd {
                        xd[e] = md[e * n + t];
                    }
                }
                let y = delta.forward(&x, ds, backend)?;
                let yd = y.as_f32()?;
                for e in 0..n_embd {
                    od[e * n + t] = yd[e];
                }
            }
        }
        Qwen4ExpMixer::Attn(attn) => {
            let cache = state.caches[layer_idx].as_mut().ok_or_else(|| {
                ModelError::ConfigError(format!(
                    "qwen4exp layer {layer_idx}: missing attention cache"
                ))
            })?;
            let mut scratch = state.scratches[layer_idx].as_mut();
            let od = out.as_f32_mut()?;
            for t in 0..n {
                {
                    let xd = x.as_f32_mut()?;
                    for e in 0..n_embd {
                        xd[e] = md[e * n + t];
                    }
                }
                let y = attn.forward(
                    &x,
                    base_pos + t,
                    cache,
                    scratch.as_deref_mut(),
                    inv_freq,
                    backend,
                )?;
                let yd = y.as_f32()?;
                for e in 0..n_embd {
                    od[e * n + t] = yd[e];
                }
            }
        }
    }
    Ok(out)
}

/// The MoE FFN over a `[n_embd, n]` block. `MoeLayer::forward` is
/// `[n_tokens, n_embd]`, so transpose in and out.
fn moe_forward(
    ffn: &FfnLayer,
    mixed: &Tensor,
    n: usize,
    backend: &dyn Backend,
) -> ModelResult<Tensor> {
    let n_embd = mixed.shape()[0];
    let moe = match ffn {
        FfnLayer::Moe(m) => m,
        _ => {
            return Err(ModelError::ConfigError(
                "qwen4exp layers require an MoE FFN".into(),
            ));
        }
    };
    let md = mixed.as_f32()?;
    // Two tensors, not two tensors plus two staging `Vec`s: write the
    // transposed input in place and read the output back into the result.
    let mut input_t = Tensor::zeros(vec![n, n_embd], DType::F32);
    {
        let id = input_t.as_f32_mut()?;
        for t in 0..n {
            for e in 0..n_embd {
                id[t * n_embd + e] = md[e * n + t];
            }
        }
    }
    let out_t = moe.forward(&input_t, backend)?;
    let od = out_t.as_f32()?;
    let mut out = Tensor::zeros(vec![n_embd, n], DType::F32);
    {
        let odata = out.as_f32_mut()?;
        for t in 0..n {
            for e in 0..n_embd {
                odata[e * n + t] = od[t * n_embd + e];
            }
        }
    }
    Ok(out)
}

impl Model for Qwen4ExpModel {
    fn forward(&self, tokens: &[u32], ctx: &mut InferenceContext) -> ModelResult<Tensor> {
        let hidden = self.run(tokens, ctx)?;
        let last = Self::last_column(&hidden)?;
        let mut logits = Tensor::zeros(vec![self.config.vocab_size], DType::F32);
        let backend = ctx.backend.clone();
        self.output
            .forward_no_bias(&last, &mut logits, backend.as_ref())?;
        Ok(logits)
    }

    fn hidden_states(&self, tokens: &[u32], ctx: &mut InferenceContext) -> ModelResult<Tensor> {
        let hidden = self.run(tokens, ctx)?;
        Self::last_column(&hidden)
    }

    fn config(&self) -> &ModelConfig {
        &self.config
    }

    fn architecture(&self) -> Architecture {
        Architecture::Qwen4Exp
    }

    fn create_context(&self, backend: Arc<dyn Backend>) -> InferenceContext {
        match &self.recurrent_config {
            // `no_kv`: Qwen4Exp keeps its QSA indexer keys in `Qwen4ExpState`
            // and never reads `ctx.kv_cache`, so the generic per-layer cache
            // is left unallocated (zero layers).
            Some(rc) => InferenceContext::new_with_recurrent_no_kv(
                &self.config,
                backend,
                &self.recurrent_mask,
                rc,
            ),
            // An all-attention Qwen4Exp schedule has no `RecurrentConfig`, but
            // it still owns its attention state and never reads
            // `ctx.kv_cache`, so the no-recurrent no-KV constructor avoids the
            // full generic allocation the plain `new` would reserve.
            None => InferenceContext::new_no_kv(&self.config, backend),
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::backend::cpu::CpuBackend;
    use crate::backend::default_backend;
    use std::sync::Arc;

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
        HcBlock::new(gamma_ones(n_embd, hc), n_embd, hc, 0.0, down, up, None).unwrap()
    }

    fn assert_close(actual: f32, expected: f32, what: &str) {
        assert!(
            (actual - expected).abs() < 1e-5,
            "{what}: expected {expected}, got {actual}"
        );
    }

    /// Fetch a real-checkpoint path for the `#[ignore]`d tests below. Unset is
    /// a skip, matching the opt-in design — but `QWEN4EXP_REQUIRE_REAL_MODEL=1`
    /// says this host is supposed to run them, so then an unset variable fails
    /// loudly instead of letting an `--ignored` run report these as passed
    /// while never loading a model. Mirrors `tests/qwen4exp_gpu.rs`.
    fn real_checkpoint_env(var: &str) -> Option<String> {
        match std::env::var(var) {
            Ok(value) => Some(value),
            Err(_) => {
                assert!(
                    std::env::var("QWEN4EXP_REQUIRE_REAL_MODEL").ok().as_deref() != Some("1"),
                    "QWEN4EXP_REQUIRE_REAL_MODEL=1 but {var} is unset, so this \
                     real-checkpoint test would skip instead of running"
                );
                eprintln!("{var} unset; skipping");
                None
            }
        }
    }

    /// Parse an oracle trace CSV (`name,layer,phase,occ,ne0..ne3,index,value`)
    /// into `(name, layer, phase) -> values by ascending index`, keeping only
    /// the requested tensor names. Real-weight probe helper only.
    fn trace_groups(
        path: &str,
        wanted: &[&str],
    ) -> std::collections::HashMap<(String, i32, String), Vec<f32>> {
        let data = std::fs::read_to_string(path).expect("read trace");
        let mut acc: std::collections::HashMap<(String, i32, String), Vec<(usize, f32)>> =
            std::collections::HashMap::new();
        for line in data.lines().skip(1) {
            let f: Vec<&str> = line.split(',').collect();
            if f.len() < 10 || !wanted.contains(&f[0]) {
                continue;
            }
            acc.entry((f[0].to_string(), f[1].parse().unwrap(), f[2].to_string()))
                .or_default()
                .push((f[8].parse().unwrap(), f[9].parse().unwrap()));
        }
        acc.into_iter()
            .map(|(k, mut rows)| {
                rows.sort_by_key(|(i, _)| *i);
                (k, rows.into_iter().map(|(_, v)| v).collect())
            })
            .collect()
    }

    fn trace_group(
        groups: &std::collections::HashMap<(String, i32, String), Vec<f32>>,
        name: &str,
        layer: i32,
        phase: &str,
    ) -> Vec<f32> {
        groups
            .get(&(name.to_string(), layer, phase.to_string()))
            .cloned()
            .unwrap_or_default()
    }

    /// `(max abs, relative max abs / max |expected|)`.
    fn max_abs_rel(a: &[f32], b: &[f32]) -> (f32, f32) {
        let (mut md, mut mx) = (0.0f32, 0.0f32);
        for (x, y) in a.iter().zip(b.iter()) {
            md = md.max((x - y).abs());
            mx = mx.max(y.abs());
        }
        (md, md / mx.max(1e-30))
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
        let block = HcBlock::new(gamma_ones(2, 2), 2, 2, 0.0, down, up, None).unwrap();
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
        let block = HcBlock::new(gamma, 3, 2, 0.0, down, up, None).unwrap();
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
    fn grouped_gamma_accepts_upstream_reshaped_1d() {
        // The real Q4_K_M checkpoint stores every grouped gamma as 1D
        // `[n_embd * hc]`, e.g.
        // `output_hc_norm.weight [10240]` for n_embd=2560, hc=4. The 1D
        // bytes are the same column-major sequence as the 2D form, so both
        // must decode to the identical flattened `[hc_dim]` gamma with
        // `hidden_size = n_embd`.
        let data = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
        let flat = grouped_gamma(&t(&data, &[6]), "hc norm weight", 3, 2, 0.0).unwrap();
        let shaped = grouped_gamma(&t(&data, &[3, 2]), "hc norm weight", 3, 2, 0.0).unwrap();
        assert_eq!(flat.hidden_size, 3);
        assert_eq!(flat.hidden_size, shaped.hidden_size);
        assert_eq!(flat.weight.shape(), &[6]);
        assert_eq!(flat.weight.as_f32().unwrap(), &data);
        assert_eq!(
            flat.weight.as_f32().unwrap(),
            shaped.weight.as_f32().unwrap()
        );
    }

    #[test]
    fn grouped_gamma_rejects_wrong_flattened_length() {
        // 1D length must be exactly n_embd * hc; 5 != 3 * 2.
        let err = grouped_gamma(&t(&[0.0; 5], &[5]), "ple_norm_key", 3, 2, 0.0).unwrap_err();
        assert!(
            matches!(err, ModelError::TensorShapeMismatch { ref name, .. } if name == "ple_norm_key"),
            "expected TensorShapeMismatch for ple_norm_key, got {err:?}"
        );
    }

    #[test]
    fn grouped_gamma_rejects_2d_dim_mismatch() {
        // A 2D gamma must match the config dims exactly (3, 2), not (3, 3).
        let err = grouped_gamma(&t(&[0.0; 9], &[3, 3]), "hc norm weight", 3, 2, 0.0).unwrap_err();
        assert!(
            matches!(err, ModelError::TensorShapeMismatch { .. }),
            "expected TensorShapeMismatch, got {err:?}"
        );
    }

    #[test]
    fn grouped_gamma_rejects_zero_dims() {
        let err = grouped_gamma(&t(&[], &[0]), "hc norm weight", 0, 2, 0.0).unwrap_err();
        assert!(
            matches!(err, ModelError::ConfigError(_)),
            "zero n_embd must be a config error, got {err:?}"
        );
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
        let block = HcBlock::new(gamma_ones(3, 2), 3, 2, 0.0, down, up, Some(inject)).unwrap();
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

    // ------------------------------------------------------------------
    // PLE n-gram lookup
    // ------------------------------------------------------------------

    fn f32_bytes(vals: &[f32]) -> Vec<u8> {
        vals.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    /// `[current, predecessor]` with two heads: head 0 owns rows `[0, 2)`,
    /// head 1 owns rows `[10, 13)`, so the two heads disagree about which
    /// row a given hash lands on.
    fn geom_two_heads() -> PleHashGeometry {
        PleHashGeometry {
            ngram_size: 2,
            heads_per_ngram: 2,
            layer_multipliers: vec![1, 1],
            head_offsets: vec![0, 10],
            head_vocab_sizes: vec![2, 3],
            eos_token_id: 99,
        }
    }

    #[test]
    fn ple_table_gathers_selected_rows() {
        // 4 rows of width 2, each row a distinct constant.
        let bytes = f32_bytes(&[1., 2., 3., 4., 5., 6., 7., 8.]);
        let table = PleTable::from_bytes(bytes, 2, DType::F32).unwrap();
        assert_eq!(table.rows(), 4);
        assert_eq!(table.row_width(), 2);

        let mut out = [0.0f32; 4];
        table.gather(&[2, 0], &mut out).unwrap();
        assert_eq!(out, [5., 6., 1., 2.]);
        // Requesting the rows in a different order must not re-sort them.
        table.gather(&[1, 3], &mut out).unwrap();
        assert_eq!(out, [3., 4., 7., 8.]);
    }

    #[test]
    fn ple_table_gather_decodes_bf16_on_read() {
        use half::bf16;
        let vals = [1.5f32, -2.25, 3.0, 4.0];
        let bytes: Vec<u8> = vals
            .iter()
            .flat_map(|v| bf16::from_f32(*v).to_le_bytes())
            .collect();
        let table = PleTable::from_bytes(bytes, 2, DType::BF16).unwrap();

        let mut out = [0.0f32; 2];
        table.gather(&[1], &mut out).unwrap();
        assert_eq!(out, [3.0, 4.0]);
    }

    #[test]
    fn ple_table_rejects_out_of_range_row() {
        let table = PleTable::from_bytes(f32_bytes(&[1., 2.]), 2, DType::F32).unwrap();
        let mut out = [0.0f32; 2];
        assert!(
            table.gather(&[1], &mut out).is_err(),
            "row 1 of a 1-row table must be refused"
        );
    }

    #[test]
    fn ple_table_gather_rejects_a_wrong_output_length() {
        // Two rows of width 2 need a 4-element `out`; a 2-element slice is a
        // caller bug, documented as a shape mismatch rather than a slice panic.
        let table = PleTable::from_bytes(f32_bytes(&[1., 2., 3., 4.]), 2, DType::F32).unwrap();
        let mut out = [0.0f32; 2];
        let err = table.gather(&[0, 1], &mut out).unwrap_err();
        assert!(
            matches!(err, ModelError::TensorShapeMismatch { ref name, .. } if name == "PLE gather output"),
            "expected TensorShapeMismatch for the output length, got {err:?}"
        );
    }

    #[test]
    fn ple_table_gather_rejects_a_row_truncated_by_the_mapping() {
        // A table that claims two rows but supplies only one row's bytes
        // simulates a short/misaligned mapping: row 0 decodes, row 1 is
        // truncated. `from_bytes` cannot build this (it derives `rows` from the
        // byte length), so construct the invariant-violating table directly —
        // the documented "an error, not a panic" behaviour must still hold.
        let table = PleTable {
            rows: 2,
            row_width: 2,
            dtype: DType::F32,
            storage: PleStorage::Owned(f32_bytes(&[1., 2.])),
        };
        let mut out = [0.0f32; 2];
        let err = table.gather(&[1], &mut out).unwrap_err();
        assert!(
            matches!(err, ModelError::ConfigError(ref m) if m.contains("truncated")),
            "expected a truncated-row config error, got {err:?}"
        );
    }

    #[test]
    fn ple_hash_uses_each_heads_own_row_count() {
        let g = geom_two_heads();
        assert_eq!(g.n_heads(), 2);
        // window [current, predecessor] = [1, 2] -> mixed = 1 ^ 2 = 3.
        // head 0: 3 % 2 + 0 = 1; head 1: 3 % 3 + 10 = 10.
        // Reusing head 0's modulus for head 1 would give 3 % 2 + 10 = 11.
        assert_eq!(g.row_indices(&[1, 2]).unwrap(), vec![1, 10]);
    }

    #[test]
    fn ple_hash_cuts_the_window_at_eos_and_treats_missing_as_eos() {
        let g = geom_two_heads();
        // An EOS predecessor is replaced by EOS and cuts everything after.
        // mixed = 1 ^ 99 = 98 -> head 0: 98 % 2 + 0 = 0, head 1: 98 % 3 + 10 = 12.
        assert_eq!(g.row_indices(&[1, 99]).unwrap(), vec![0, 12]);
        // A missing predecessor (before the sequence start) reads as EOS, so
        // a short window matches an explicit EOS in the same slot.
        assert_eq!(g.row_indices(&[1]).unwrap(), vec![0, 12]);
    }

    /// The current token (slot 0) is kept even when it is EOS; only the
    /// predecessors are cut. This matches the oracle, whose committed `[1, 2]`
    /// probe has an EOS second token and still reproduces.
    #[test]
    fn ple_hash_keeps_an_eos_current_token() {
        let g = PleHashGeometry {
            ngram_size: 2,
            heads_per_ngram: 1,
            layer_multipliers: vec![1, 1],
            head_offsets: vec![0],
            head_vocab_sizes: vec![7],
            eos_token_id: 99,
        };
        // window [current=99, predecessor=5]: 99 ^ 5 = 102 -> 102 % 7 = 4.
        // Cutting slot 0 too would give 99 ^ 99 = 0 -> row 0.
        assert_eq!(g.row_indices(&[99, 5]).unwrap(), vec![4]);
    }

    #[test]
    fn ple_hash_prefix_uses_one_multiplier_per_ngram_step() {
        let g = PleHashGeometry {
            ngram_size: 3,
            heads_per_ngram: 1,
            layer_multipliers: vec![1, 2, 3],
            head_offsets: vec![0, 5],
            head_vocab_sizes: vec![3, 7],
            eos_token_id: 99,
        };
        // window [1, 1, 1]:
        //   bigram mixed = 1*1 ^ 1*2 = 3     -> head 0 = 3 % 3 + 0 = 0.
        //   trigram mixed = 3 ^ 1*3 = 0      -> head 1 = 0 % 7 + 5 = 5.
        // A loop that restarted the roll per n would disagree on head 1.
        assert_eq!(g.row_indices(&[1, 1, 1]).unwrap(), vec![0, 5]);
    }

    #[test]
    fn ple_geometry_from_config_maps_every_field() {
        use crate::model::config::Qwen4ExpConfig;
        let cfg = Qwen4ExpConfig {
            ple_ngram_size: 2,
            ple_heads_per_ngram: 2,
            ple_layer_multipliers: vec![1, 1],
            ple_head_offsets: vec![0, 10],
            ple_head_vocab_sizes: vec![2, 3],
            ple_eos_token_id: 99,
            ..Default::default()
        };
        let g = PleHashGeometry::from_config(&cfg);
        assert_eq!(g.n_heads(), 2);
        // Same window as `ple_hash_uses_each_heads_own_row_count`.
        assert_eq!(g.row_indices(&[1, 2]).unwrap(), vec![1, 10]);
    }

    #[test]
    fn ple_hash_drops_spare_trailing_entries() {
        // Arrays longer than the hash reads still work: only the first
        // `ngram_size` multipliers and `n_heads` head entries participate.
        let g = PleHashGeometry {
            ngram_size: 2,
            heads_per_ngram: 2,
            layer_multipliers: vec![1, 1, 123],
            head_offsets: vec![0, 10, 77],
            head_vocab_sizes: vec![2, 3, 55],
            eos_token_id: 99,
        };
        assert_eq!(g.row_indices(&[1, 2]).unwrap(), vec![1, 10]);

        // A zero in the ignored tail is fine; a zero in the used prefix is
        // still refused.
        let mut tail_zero = g.clone();
        tail_zero.head_vocab_sizes = vec![2, 3, 0];
        assert!(tail_zero.row_indices(&[1, 2]).is_ok());

        let mut prefix_zero = g;
        prefix_zero.head_vocab_sizes = vec![2, 0, 55];
        assert!(prefix_zero.row_indices(&[1, 2]).is_err());
    }

    // ------------------------------------------------------------------
    // PLE injection
    // ------------------------------------------------------------------

    /// A PLE layer with all-ones gammas and no bias, so a test only has to
    /// reason about the projections and the conv taps.
    fn ple_layer_ones_gamma(
        n_embd: usize,
        hc: usize,
        kernel: usize,
        key_w: &[f32],
        value_w: &[f32],
        conv_w: &[f32],
    ) -> PleLayer {
        let gamma = || t(&vec![1.0; n_embd * hc], &[n_embd, hc]);
        PleLayer::new(
            linear(key_w, n_embd, hc * n_embd, None),
            linear(value_w, n_embd, n_embd, None),
            gamma(),
            gamma(),
            gamma(),
            t(conv_w, &[kernel, hc * n_embd]),
            n_embd,
            hc,
            0.0,
        )
        .unwrap()
    }

    #[test]
    fn ple_forward_injects_gated_value_and_conv_into_every_stream() {
        let backend = default_backend();
        // n_embd = 3 != hc = 2, one head of width 3. `key` copies the
        // gathered row into both streams, `value` passes it through, and the
        // kernel-1 conv applies a distinct tap per channel.
        let key_w = [
            1., 0., 0., 0., 1., 0., 0., 0., 1., // stream 0: identity
            1., 0., 0., 0., 1., 0., 0., 0., 1., // stream 1: identity
        ];
        let value_w = [1., 0., 0., 0., 1., 0., 0., 0., 1.];
        let conv_w = [1., 2., 3., 4., 5., 6.];
        let layer = ple_layer_ones_gamma(3, 2, 1, &key_w, &value_w, &conv_w);

        let table = PleTable::from_bytes(f32_bytes(&[1., 2., 3.]), 3, DType::F32).unwrap();
        // hidden stream 0 = [1,1,1], stream 1 = [2,2,2], layout (e*hc+c).
        let res = t(&[1., 2., 1., 2., 1., 2.], &[3, 2, 1]);

        let out = layer
            .forward(&table, &[0], &res, &[], 1, backend.as_ref())
            .unwrap();

        assert_eq!(out.shape(), &[3, 2, 1]);
        let o = out.as_f32().unwrap();
        // Hand-computed from the oracle:
        //   key_n = [1,2,3]/rms = [0.46291, 0.92582, 1.38873] per stream
        //   s = dot(key_n, query_n)/sqrt(3) = 1.603567, gate = sigmoid(sqrt(|s|)) = 0.780112
        //   gated = value * gate, norm_conv = gated/rms, conv = silu(tap * norm)
        let expected = [2.064202, 4.380521, 4.160633, 8.144566, 7.442891, 12.670713];
        for (i, want) in expected.iter().enumerate() {
            assert!(
                (o[i] - want).abs() < 1e-4,
                "out[{i}]: expected {want}, got {}",
                o[i]
            );
        }
        // Every stream is touched: a zero/gated-into-one-stream bug leaves
        // the stream-1 entries equal to the hidden value.
        assert!((o[1] - 2.0).abs() > 0.5, "stream 1 must be injected");
        assert!((o[5] - 2.0).abs() > 0.5, "stream 1 must be injected");
    }

    #[test]
    fn ple_grouped_norm_reads_gamma_in_gguf_column_major_order() {
        // n_embd = 3 != hc = 2. Both streams are constant (unit RMS after
        // normalization), so out = gamma broadcast, stream by stream.
        // Column-major storage means gamma(:, 0) = [1,2,3] and
        // gamma(:, 1) = [4,5,6]; a row-major `e * hc + c` read would pair
        // them as [1,3,5] and [2,4,6].
        let x = [1., 1., 1., 2., 2., 2.];
        let gamma = [1., 2., 3., 4., 5., 6.];
        let mut out = [0.0f32; 6];

        grouped_norm(&x, &gamma, 3, 2, 0.0, &mut out);

        assert_eq!(out, [1., 2., 3., 4., 5., 6.]);
        assert_ne!(
            out,
            [1., 3., 5., 2., 4., 6.],
            "must not read gamma row-major"
        );
    }

    #[test]
    fn ple_depthwise_conv_reads_history_and_skips_by_dilation() {
        // channels = 2, kernel = 2, dilation = 2 => history holds 2 positions.
        let history = [1.0, 2.0, 3.0, 4.0]; // ch 0: [1, 2]; ch 1: [3, 4]
        let normalized = [5.0, 6.0, 7.0, 8.0]; // t0: (ch0, ch1); t1: (ch0, ch1)
        let taps = [1.0, 2.0, 10.0, 20.0]; // ch 0: (k0, k1); ch 1: (k0, k1)
        let mut out = [0.0f32; 4];

        depthwise_conv_dilated(&normalized, &history, 2, 2, 2, &taps, &mut out).unwrap();

        // out[ch, t] = sum_k taps[ch, k] * full[ch, k*dilation + t], with the
        // history prepended to the chunk. At t = 0 the k=0 tap must read
        // history, not the first chunk value.
        assert_eq!(out, [11.0, 150.0, 16.0, 200.0]);
    }

    #[test]
    fn ple_depthwise_conv_rejects_short_history() {
        let normalized = [1.0, 2.0];
        let short = [0.0f32; 2]; // needs (2-1)*2*2 = 4
        let taps = [1.0, 1.0, 1.0, 1.0];
        let mut out = [0.0f32; 2];
        assert!(depthwise_conv_dilated(&normalized, &short, 2, 2, 2, &taps, &mut out).is_err());
    }

    /// The PLE n-gram window must be identical whether a sequence is hashed in
    /// one chunk or split at any token boundary: [`ple_row_indices`] derives
    /// each token's window from `history` (every token before the chunk) plus
    /// the chunk itself, so a per-chunk reset (an empty `history` once the
    /// sequence spans more than one chunk) or a wrong `base_pos` would change
    /// the rows. This is a pure-function invariant over an already-ordered
    /// `history` slice; producing that slice in the right order (right-aligned,
    /// not left-aligned) is `PleHistory::push`'s job and is pinned by the
    /// `ple_history_*` tests. Brute-forces every sequence of length 1..=5 over
    /// a small alphabet (EOS included, so the predecessor cut is covered)
    /// against every composition of its length, and asserts the concatenated
    /// rows match the single-chunk reference exactly.
    #[test]
    fn ple_row_indices_is_chunk_invariant() {
        let (_dir, model) = load_qwen4exp_model(8, 1, 2);
        let g = &model.ple_geometry;
        // Fixture geometry: vocab 32, ngram 3, eos 2.
        let alpha = [0u32, 1, 2, 3, 4, 5, 30, 31];

        fn compositions(rem: usize, cur: &mut Vec<usize>, out: &mut Vec<Vec<usize>>) {
            if rem == 0 {
                out.push(cur.clone());
                return;
            }
            for take in 1..=rem {
                cur.push(take);
                compositions(rem - take, cur, out);
                cur.pop();
            }
        }

        let mut checked = 0usize;
        for len in 1..=5usize {
            for code in 0..alpha.len().pow(len as u32) {
                let mut x = code;
                let mut seq = Vec::with_capacity(len);
                for _ in 0..len {
                    seq.push(alpha[x % alpha.len()]);
                    x /= alpha.len();
                }
                let full = ple_row_indices(g, &[], &seq, 0).unwrap();
                let mut comps = Vec::new();
                compositions(len, &mut Vec::new(), &mut comps);
                for comp in comps {
                    let mut rows = Vec::new();
                    let mut base = 0usize;
                    for c in &comp {
                        rows.extend_from_slice(
                            &ple_row_indices(g, &seq[..base], &seq[base..base + c], base).unwrap(),
                        );
                        base += c;
                    }
                    assert_eq!(
                        rows, full,
                        "PLE rows changed for seq {seq:?} split as {comp:?}"
                    );
                    checked += 1;
                }
            }
        }
        assert!(checked > 1000, "the sweep must exercise many schedules");
    }

    /// `PleHistory` must right-align the live tokens: after a 1-token push the
    /// token lands in the *last* column and the front stays zero. The old
    /// left-aligned layout put it at column 0, which the next chunk's oldest
    /// tap then read instead of the pre-sequence zero.
    #[test]
    fn ple_history_right_aligns_the_live_tokens() {
        // channels = 2, hist = 3.
        let mut h = PleHistory::new(2, 3).unwrap();
        // One token: (ch0=1, ch1=2).
        h.push(&[1.0, 2.0], 1);
        // Right-aligned: column 2 holds the token, columns 0-1 are zero.
        assert_eq!(h.as_slice(), &[0.0, 0.0, 1.0, 0.0, 0.0, 2.0]);

        // A second token (ch0=3, ch1=4): both live, still right-aligned.
        h.push(&[3.0, 4.0], 1);
        assert_eq!(h.as_slice(), &[0.0, 1.0, 3.0, 0.0, 2.0, 4.0]);

        // A third and fourth token: the oldest falls off the front.
        h.push(&[5.0, 6.0], 1);
        h.push(&[7.0, 8.0], 1);
        assert_eq!(h.as_slice(), &[3.0, 5.0, 7.0, 4.0, 6.0, 8.0]);
    }

    /// The chunked-decode seam the left-aligned bug broke: after a 1-token
    /// decode, the conv's oldest tap must read a pre-sequence zero, not the
    /// decoded token. Compare the history handed to the conv against an
    /// independently right-aligned reference (all-but-the-newest slots zero
    /// when the history is shorter than `hist`).
    #[test]
    fn ple_history_pads_the_front_so_oldest_taps_read_zero() {
        let channels = 2;
        let hist = 3; // (kernel-1)*dilation with kernel 2, dilation 3

        // Two tokens decoded one at a time; only 2 < hist positions are live.
        let mut h = PleHistory::new(channels, hist).unwrap();
        h.push(&[10.0, 11.0], 1);
        h.push(&[20.0, 21.0], 1);

        // Two live tokens occupy columns 1 and 2 (oldest first), right-aligned;
        // column 0 stays zero.
        let mut want = vec![0.0f32; channels * hist];
        want[1] = 10.0;
        want[hist + 1] = 11.0;
        want[2] = 20.0;
        want[hist + 2] = 21.0;
        assert_eq!(h.as_slice(), want.as_slice());

        // The conv reads the front of this history at its oldest taps, so the
        // column-0 slot of each channel (`c * hist`) must be zero, not a
        // decoded token.
        assert_eq!(h.as_slice()[0], 0.0, "oldest tap must read padding");
        assert_eq!(h.as_slice()[hist], 0.0, "oldest tap must read padding");
    }

    /// `push` documents that a short `norm` is truncated rather than panicking:
    /// it accepts `n_tokens.min(norm.len() / channels)` tokens and ignores the
    /// rest, never reading past the slice or writing a partial token.
    #[test]
    fn ple_history_truncates_a_short_norm_instead_of_panicking() {
        let mut h = PleHistory::new(2, 3).unwrap();
        // Claims 2 tokens but supplies one token (2 values) plus a stray third
        // value: floor(3 / 2) = 1 usable token, so only (10, 11) is kept.
        h.push(&[10.0, 11.0, 12.0], 2);
        assert_eq!(h.as_slice(), &[0.0, 0.0, 10.0, 0.0, 0.0, 11.0]);

        // A `norm` shorter than one token contributes nothing at all (no
        // partial-channel write) and must not panic either.
        let mut h = PleHistory::new(2, 3).unwrap();
        h.push(&[99.0], 1);
        assert_eq!(h.as_slice(), &[0.0; 6]);
    }

    /// `push` returns early when the history has no room (`hist == 0`) or no
    /// channels (`channels == 0`), rather than dividing by zero or indexing an
    /// empty buffer. Both geometries produce an empty history that a push
    /// leaves untouched.
    #[test]
    fn ple_history_empty_geometry_is_a_noop() {
        let mut zero_hist = PleHistory::new(2, 0).unwrap();
        zero_hist.push(&[1.0, 2.0], 1);
        assert!(zero_hist.as_slice().is_empty());

        let mut zero_channels = PleHistory::new(0, 3).unwrap();
        zero_channels.push(&[1.0, 2.0], 1);
        assert!(zero_channels.as_slice().is_empty());
    }

    /// `PleHistory::new` is public; an overflowing `channels * hist` must be
    /// a config error rather than wrapping into a bogus buffer length (debug:
    /// a multiply-overflow panic; release: a far-too-small allocation).
    #[test]
    fn ple_history_rejects_overflowing_allocation() {
        match PleHistory::new(usize::MAX, 2) {
            Err(ModelError::ConfigError(_)) => {}
            other => panic!("expected ConfigError, got {other:?}"),
        }
        assert_eq!(PleHistory::new(2, 3).unwrap().as_slice().len(), 6);
    }

    // ------------------------------------------------------------------
    // QSA indexer and cache
    // ------------------------------------------------------------------

    fn identity(n: usize) -> Vec<f32> {
        let mut m = vec![0.0f32; n * n];
        for i in 0..n {
            m[i * n + i] = 1.0;
        }
        m
    }

    fn rms(weight: &[f32], eps: f32) -> RMSNorm {
        RMSNorm::new(t(weight, &[weight.len()]), eps).unwrap()
    }

    /// An indexer over `d_i`-wide heads with identity projections and unit
    /// norms — so its raw keys and queries are the inputs verbatim — and no
    /// RoPE. `r` is the block size, `top_k` the budget.
    fn unit_indexer(d_i: usize, n_heads: usize, r: usize, top_k: usize) -> Qwen4ExpAttn {
        Qwen4ExpAttn::new(
            linear(&identity(n_heads * d_i), n_heads * d_i, n_heads * d_i, None),
            linear(&identity(d_i), d_i, d_i, None),
            rms(&vec![1.0; d_i], 0.0),
            rms(&vec![1.0; d_i], 0.0),
            n_heads,
            d_i,
            top_k,
            r,
            0,
            10_000.0,
            1.0,
            false,
        )
        .unwrap()
    }

    fn write_keys(
        idx: &Qwen4ExpAttn,
        cache: &mut Qwen4ExpCache,
        scratch: &mut QsaScratch,
        rows: &[[f32; 4]],
    ) {
        let backend = default_backend();
        for (cell, row) in rows.iter().enumerate() {
            let hidden = t(row, &[4]);
            idx.write_indexer_key(&hidden, cell, cache, scratch, backend.as_ref())
                .unwrap();
        }
    }

    /// The cached indexer key is the raw projection: no norm, no RoPE. The
    /// norm weight is 10 (not 1) and RoPE is on, so a cache that stored a
    /// normed or rotated key could not hold the raw `[1, 2, 3, 4]`.
    #[test]
    fn qsa_cached_indexer_keys_are_raw() {
        let backend = default_backend();
        let idx = Qwen4ExpAttn::new(
            linear(&identity(4), 4, 4, None),
            linear(&identity(4), 4, 4, None),
            rms(&[1.0; 4], 0.0),
            rms(&[10.0; 4], 0.0),
            1,
            4,
            8,
            4,
            4,
            10_000.0,
            1.0,
            false,
        )
        .unwrap();
        let mut cache = Qwen4ExpCache::new(2, 4, 4, 4, 8).unwrap();
        let mut scratch = QsaScratch::new(1, 4, 4);
        let hidden = t(&[1.0, 2.0, 3.0, 4.0], &[4]);

        idx.write_indexer_key(&hidden, 0, &mut cache, &mut scratch, backend.as_ref())
            .unwrap();

        let indexer = cache.indexer_k.as_f32().unwrap();
        assert_eq!(indexer[..4], [1.0f32, 2.0, 3.0, 4.0][..]);
        assert_eq!(cache.n_kv, 1);
        // An indexer write must not touch the attention cache.
        assert!(
            cache.k.as_f32().unwrap().iter().all(|v| *v == 0.0),
            "the attention key cache must be untouched"
        );
        assert!(
            cache.v.as_f32().unwrap().iter().all(|v| *v == 0.0),
            "the attention value cache must be untouched"
        );
    }

    /// Hand-computed block selection, so a test that passes for any selection
    /// (or a token-level top-k) cannot pass.
    ///
    /// `r = 4`, `top_k = 2`, `n_kv = 8` gives width
    /// `min(8, 2 + 4 - 1) = 5`. With unit norms and RoPE off, a block's score
    /// is `q_norm . pooled_norm`:
    ///   block 0 (cells 0-3): keys `[1,0,0,0]` -> mean/norm `[2,0,0,0]` -> 4
    ///   block 1 (cells 4-7): three `[0,1,0,0]` and one `[1,0,0,0]` ->
    ///       mean `[0.25,0.75,0,0]`, norm `[0.63246,1.89737,0,0]` -> 1.26491
    /// Query `[1,0,0,0]` -> `q_norm [2,0,0,0]`.
    /// The 5 cells are block 0's four, plus one of the tied runner-up cells;
    /// the position tie-break takes cell 4.
    #[test]
    fn qsa_block_selection_is_hand_computed() {
        let backend = default_backend();
        let idx = unit_indexer(4, 1, 4, 2);
        let mut cache = Qwen4ExpCache::new(2, 4, 4, 4, 8).unwrap();
        let mut scratch = QsaScratch::new(1, 4, 0);
        let rows: Vec<[f32; 4]> = (0..8)
            .map(|cell| match cell {
                0..=3 => [1.0, 0.0, 0.0, 0.0],
                4..=6 => [0.0, 1.0, 0.0, 0.0],
                _ => [1.0, 0.0, 0.0, 0.0],
            })
            .collect();
        write_keys(&idx, &mut cache, &mut scratch, &rows);

        let scores = idx
            .block_scores(
                &t(&[1.0, 0.0, 0.0, 0.0], &[4]),
                7,
                &cache,
                &mut scratch,
                backend.as_ref(),
            )
            .unwrap();
        assert!((scores[0] - 4.0).abs() < 1e-5, "block 0 = {}", scores[0]);
        assert!(
            (scores[1] - 1.264_911).abs() < 1e-5,
            "block 1 = {}",
            scores[1]
        );

        let sel = idx
            .select(
                &t(&[1.0, 0.0, 0.0, 0.0], &[4]),
                7,
                &cache,
                &mut scratch,
                backend.as_ref(),
            )
            .unwrap();

        assert_eq!(sel, vec![0, 1, 2, 3, 4]);
        // A token-level top-5 (raw keys, no pooling) would pick cell 7 instead
        // of cell 4; the block-granular cut is what makes this pass.
        assert_ne!(sel, vec![0, 1, 2, 3, 7]);
    }

    /// Two sequences have independent indexer caches: the same cell holds each
    /// sequence's own key, and writing one never touches the other.
    #[test]
    fn qsa_indexer_cache_is_per_sequence() {
        let backend = default_backend();
        let idx = unit_indexer(4, 1, 4, 2);
        let mut a = Qwen4ExpCache::new(2, 4, 4, 4, 8).unwrap();
        let mut b = Qwen4ExpCache::new(2, 4, 4, 4, 8).unwrap();
        let mut sa = QsaScratch::new(1, 4, 0);
        let mut sb = QsaScratch::new(1, 4, 0);

        idx.write_indexer_key(
            &t(&[1.0, 0.0, 0.0, 0.0], &[4]),
            0,
            &mut a,
            &mut sa,
            backend.as_ref(),
        )
        .unwrap();
        idx.write_indexer_key(
            &t(&[0.0, 1.0, 0.0, 0.0], &[4]),
            0,
            &mut b,
            &mut sb,
            backend.as_ref(),
        )
        .unwrap();

        let row = |c: &Qwen4ExpCache, cell: usize| {
            c.indexer_k.as_f32().unwrap()[cell * 4..cell * 4 + 4].to_vec()
        };
        assert_eq!(row(&a, 0), vec![1.0, 0.0, 0.0, 0.0]);
        assert_eq!(row(&b, 0), vec![0.0, 1.0, 0.0, 0.0]);
        assert_ne!(row(&a, 0), row(&b, 0));

        // A later write into `a` neither leaks into `b` nor bumps its count.
        idx.write_indexer_key(
            &t(&[0.0, 0.0, 1.0, 0.0], &[4]),
            3,
            &mut a,
            &mut sa,
            backend.as_ref(),
        )
        .unwrap();
        assert_eq!(a.n_kv, 4);
        assert_eq!(b.n_kv, 1);
        assert_eq!(row(&a, 3), vec![0.0, 0.0, 1.0, 0.0]);
        assert_eq!(row(&b, 3), vec![0.0, 0.0, 0.0, 0.0]);
    }

    /// Below the budget QSA is dense by construction, so the selection covers
    /// every cell; one cell past it, the width caps the selection.
    ///
    /// `top_k = 2`, `r = 4` gives `width = top_k + r - 1 = 5`, so `n_kv = 5`
    /// satisfies `n_kv <= width` and takes the dense fast path at
    /// `qwen4exp.rs` `select`. `n_kv = 6` is one over and takes the sparse
    /// path, whose own-block/tail bias puts the two tail cells ahead of the
    /// pooled block.
    #[test]
    fn qsa_dense_below_budget_selects_every_cell() {
        let backend = default_backend();
        let idx = unit_indexer(4, 1, 4, 2);
        let mut cache = Qwen4ExpCache::new(2, 4, 4, 4, 8).unwrap();
        let mut scratch = QsaScratch::new(1, 4, 0);
        let rows: Vec<[f32; 4]> = (0..6).map(|_| [1.0, 0.0, 0.0, 0.0]).collect();
        write_keys(&idx, &mut cache, &mut scratch, &rows[..5]);

        // n_kv = 5 == width 5: the dense fast path returns 0..n_kv.
        let sel = idx
            .select(
                &t(&[1.0, 0.0, 0.0, 0.0], &[4]),
                4,
                &cache,
                &mut scratch,
                backend.as_ref(),
            )
            .unwrap();
        assert_eq!(sel, vec![0, 1, 2, 3, 4]);

        // n_kv = 6 > width 5: the sparse path caps it at five cells, with the
        // two tail cells (4 and 5) outranking the pooled block.
        idx.write_indexer_key(
            &t(&rows[5], &[4]),
            5,
            &mut cache,
            &mut scratch,
            backend.as_ref(),
        )
        .unwrap();
        let sel = idx
            .select(
                &t(&[1.0, 0.0, 0.0, 0.0], &[4]),
                5,
                &cache,
                &mut scratch,
                backend.as_ref(),
            )
            .unwrap();
        assert_eq!(sel, vec![0, 1, 2, 4, 5]);
    }

    #[test]
    fn qsa_write_indexer_key_rejects_out_of_range_cell() {
        let backend = default_backend();
        let idx = unit_indexer(4, 1, 4, 2);
        let mut cache = Qwen4ExpCache::new(2, 4, 4, 4, 3).unwrap();
        let mut scratch = QsaScratch::new(1, 4, 0);
        let hidden = t(&[1.0, 0.0, 0.0, 0.0], &[4]);
        assert!(matches!(
            idx.write_indexer_key(&hidden, 3, &mut cache, &mut scratch, backend.as_ref()),
            Err(ModelError::ContextLengthExceeded { .. })
        ));
    }

    /// `select` is `pub` and must refuse a cache with nothing written rather
    /// than build an empty selection or panic.
    #[test]
    fn qsa_select_rejects_an_empty_cache() {
        let backend = default_backend();
        let idx = unit_indexer(4, 2, 2, 2);
        let cache = Qwen4ExpCache::new(2, 4, 4, 4, 8).unwrap(); // n_kv == 0
        let mut scratch = QsaScratch::new(2, 4, 0);
        let q = t(&[1.0; 8], &[8]);
        let err = idx
            .select(&q, 0, &cache, &mut scratch, backend.as_ref())
            .unwrap_err();
        assert!(matches!(err, ModelError::ConfigError(_)), "got {err:?}");
    }

    /// Chunked prefill: the cache already holds the whole chunk (`n_kv = 8`)
    /// but the query is at position 4. Its own block (cells 4-7) is a real
    /// pooled block that scores 0, yet the oracle biases every block at or
    /// past `tail_start = (pos + 1) / r * r = 4` by `1e9`, so cell 4 is always
    /// selected; the future cells 5-7 are masked. Width is
    /// `min(8, top_k 1 + r 4 - 1) = 4`, so the selection is block 0's three
    /// best cells plus cell 4.
    #[test]
    fn qsa_current_block_is_always_visible() {
        let backend = default_backend();
        let idx = unit_indexer(4, 1, 4, 1);
        let mut cache = Qwen4ExpCache::new(2, 4, 4, 4, 8).unwrap();
        let mut scratch = QsaScratch::new(1, 4, 0);
        let rows: Vec<[f32; 4]> = (0..8)
            .map(|cell| {
                if cell < 4 {
                    [1.0, 0.0, 0.0, 0.0]
                } else {
                    [0.0, 1.0, 0.0, 0.0]
                }
            })
            .collect();
        write_keys(&idx, &mut cache, &mut scratch, &rows);

        let sel = idx
            .select(
                &t(&[1.0, 0.0, 0.0, 0.0], &[4]),
                4,
                &cache,
                &mut scratch,
                backend.as_ref(),
            )
            .unwrap();

        assert_eq!(sel, vec![0, 1, 2, 4]);
        assert!(
            !sel.contains(&5),
            "with width 4 <= the 5 finite cells, the future cell loses to them"
        );
    }

    /// The selection does **not** itself enforce causality: when the budget
    /// exceeds the number of visible cells, `qsa_select_topk` still hands back
    /// `-inf` future cells, exactly as the oracle does. The caller re-applies
    /// the causal mask.
    ///
    /// `unit_indexer(4, 1, 4, 3)`, 8 keys, query at 4: `width =
    /// min(8, 3 + 4 - 1) = 6`, but only cells 0-4 are visible (cell 4 via the
    /// `1e9` own-block bias), so the sixth slot is the future cell 5.
    #[test]
    fn qsa_future_cells_may_be_returned_when_width_exceeds_visible() {
        let backend = default_backend();
        let idx = unit_indexer(4, 1, 4, 3);
        let mut cache = Qwen4ExpCache::new(2, 4, 4, 4, 8).unwrap();
        let mut scratch = QsaScratch::new(1, 4, 0);
        let rows: Vec<[f32; 4]> = (0..8)
            .map(|cell| {
                if cell < 4 {
                    [1.0, 0.0, 0.0, 0.0]
                } else {
                    [0.0, 1.0, 0.0, 0.0]
                }
            })
            .collect();
        write_keys(&idx, &mut cache, &mut scratch, &rows);

        let sel = idx
            .select(
                &t(&[1.0, 0.0, 0.0, 0.0], &[4]),
                4,
                &cache,
                &mut scratch,
                backend.as_ref(),
            )
            .unwrap();

        assert_eq!(sel, vec![0, 1, 2, 3, 4, 5]);
        assert!(
            sel.contains(&5),
            "a future cell is returned when width exceeds the visible cells; \
             the caller must re-apply the causal mask"
        );
    }

    /// `qsa_select_topk` must order deterministically even when a score is
    /// NaN: the comparator normalizes NaN to `-inf`, so a NaN never sorts
    /// ahead of a finite score and the result is stable. (An un-normalized
    /// `partial_cmp` would be a non-total order and `sort_unstable_by` is
    /// allowed to misbehave on one.)
    #[test]
    fn qsa_select_topk_normalizes_nan() {
        let scores = [1.0f32, f32::NAN, 3.0, 2.0, f32::NAN];
        // Highest finite scores first: 3.0, 2.0, 1.0; both NaNs last. The
        // return is re-sorted into ascending cell order.
        let picked = qsa_select_topk(&scores, 3);
        assert_eq!(picked, vec![0, 2, 3]);
        // With one slot left after the three finite scores, the earlier NaN
        // (cell 1) is chosen over the later one (cell 4).
        let four = qsa_select_topk(&scores, 4);
        assert_eq!(four, vec![0, 1, 2, 3]);
    }

    /// The indexer's RoPE uses the standard 1-D schedule
    /// `base^(-2i/n_dims)`, **not** a per-section reset. This is the same
    /// equivalence the main attention relies on (M-RoPE keeps
    /// `theta_scale = base^(-2/n_dims)` for every axis and only reads a
    /// different position per section). The old per-section table for these
    /// dims was `[1, 1, base^-1, base^-(1/3)]`, so every asserted entry from
    /// index 1 on fails under it. `freq_scale` folds in as a division.
    #[test]
    fn qsa_indexer_rope_uses_the_standard_schedule() {
        let idx = Qwen4ExpAttn::new(
            linear(&identity(8), 8, 8, None),
            linear(&identity(8), 8, 8, None),
            rms(&[1.0; 8], 0.0),
            rms(&[1.0; 8], 0.0),
            1,
            8,
            8,
            4,
            8,
            10_000.0,
            1.0,
            true,
        )
        .unwrap();

        let inv = &idx.index_rope_inv_freq;
        assert_eq!(inv.len(), 4);
        let expected = build_standard_inv_freq(8, 10_000.0, 1.0);
        for (i, (got, want)) in inv.iter().zip(expected.iter()).enumerate() {
            assert!(
                (got - want).abs() < 1e-9,
                "inv_freq[{i}] = {got}, want standard {want}"
            );
        }
        assert!(
            (inv[1] - 10_000.0f32.powf(-0.25)).abs() < 1e-9,
            "inv[1] = {} (standard base^-2/8)",
            inv[1]
        );

        let scaled = Qwen4ExpAttn::new(
            linear(&identity(8), 8, 8, None),
            linear(&identity(8), 8, 8, None),
            rms(&[1.0; 8], 0.0),
            rms(&[1.0; 8], 0.0),
            1,
            8,
            8,
            4,
            8,
            10_000.0,
            2.0,
            true,
        )
        .unwrap();
        assert!((scaled.index_rope_inv_freq[1] - inv[1] / 2.0).abs() < 1e-12);
    }

    /// The pooled block key and the query are **each** RoPE-rotated, at their
    /// own positions: the pooled key at the block's first position (`b * r`),
    /// the query at `position`. Pinned to hand-computed `cos`/`sin` values so
    /// rotating only one of the two fails.
    ///
    /// `r = 2`, `d_i = 4`, `rope_dims = 2` (so the one pair rotates with
    /// frequency `base^0 = 1` under the standard schedule), every raw key
    /// `[1, 0, 0, 0]`.
    /// After the unit RMS norm both rows are `[2, 0, 0, 0]`; RoPE rotates the
    /// leading pair `(x0, x1)` to `(x0 cos p - x1 sin p, x0 sin p + x1 cos p)`.
    /// Query at 3, block 0 at 0, block 1 at 2:
    ///   score(block 0) = relu(4 cos(3 - 0)) = relu(-3.95997) = 0
    ///   score(block 1) = relu(4 cos(3 - 2)) = 4 cos(1) = 2.161209
    /// If the pooled key were not rotated both scores would be 0; if only the
    /// pooled key were rotated block 0 would be 4.0.
    #[test]
    fn qsa_pooled_and_query_keys_are_individually_roped() {
        let backend = default_backend();
        let rows: Vec<[f32; 4]> = (0..4).map(|_| [1.0, 0.0, 0.0, 0.0]).collect();
        let query = t(&[1.0, 0.0, 0.0, 0.0], &[4]);

        // RoPE off: both pooled blocks and the query collapse to [2,0,0,0],
        // so both blocks score 4.0.
        let plain = unit_indexer(4, 1, 2, 2);
        let mut cp = Qwen4ExpCache::new(2, 4, 4, 4, 4).unwrap();
        let mut sp = QsaScratch::new(1, 4, 0);
        write_keys(&plain, &mut cp, &mut sp, &rows);
        let s_plain = plain
            .block_scores(&query, 3, &cp, &mut sp, backend.as_ref())
            .unwrap();
        assert_eq!(s_plain, vec![4.0, 4.0]);

        let roped = Qwen4ExpAttn::new(
            linear(&identity(4), 4, 4, None),
            linear(&identity(4), 4, 4, None),
            rms(&[1.0; 4], 0.0),
            rms(&[1.0; 4], 0.0),
            1,
            4,
            8,
            2,
            2,
            10_000.0,
            1.0,
            false,
        )
        .unwrap();
        let mut cr = Qwen4ExpCache::new(2, 4, 4, 4, 4).unwrap();
        let mut sr = QsaScratch::new(1, 4, 2);
        write_keys(&roped, &mut cr, &mut sr, &rows);
        let s_roped = roped
            .block_scores(&query, 3, &cr, &mut sr, backend.as_ref())
            .unwrap();

        assert_eq!(s_roped.len(), 2);
        assert_eq!(s_roped[0], 0.0, "4 cos(3) is negative, so the ReLU is 0");
        let expected = 4.0 * 1.0f32.cos();
        assert!(
            (s_roped[1] - expected).abs() < 1e-4,
            "block 1 should be 4 cos(1) = {expected}, got {}",
            s_roped[1]
        );
        // Both individually-roped mutations are excluded: no pooled rotation
        // gives [0, 0]; query-only rotation gives [0, 0]; pooled-only gives
        // [4.0, 0].
        assert_ne!(s_roped, vec![0.0, 0.0]);
        assert_ne!(s_roped, vec![4.0, 0.0]);
    }

    /// `QsaScratch::new`'s `rope_dims` is independent of the indexer's own
    /// `index_rope_dims`, and both the constructor and `indexer_rope_rows` are
    /// reachable: a scratch staging tensor narrower than the indexer's rotated
    /// width must be refused with a shape error rather than panic slicing
    /// `staging[..rd]`.
    #[test]
    fn qsa_indexer_rope_rejects_a_short_staging_tensor() {
        let idx = Qwen4ExpAttn::new(
            linear(&identity(8), 8, 8, None),
            linear(&identity(8), 8, 8, None),
            rms(&[1.0; 8], 0.0),
            rms(&[1.0; 8], 0.0),
            1,
            8,
            8,
            4,
            4,
            10_000.0,
            1.0,
            true,
        )
        .unwrap();
        // The indexer rotates four dims, but this scratch stages only two.
        let mut scratch = QsaScratch::new(1, 8, 2);
        let mut data = vec![0.0f32; 8];
        let err = idx
            .indexer_rope_rows(&mut data, 8, 1, 0, &mut scratch.rope)
            .unwrap_err();
        assert!(
            matches!(err, ModelError::TensorShapeMismatch { .. }),
            "a short RoPE staging tensor must be refused, got {err:?}"
        );
    }

    // ------------------------------------------------------------------
    // QSA dense attention
    // ------------------------------------------------------------------

    /// Seed every attention cache cell with deterministic, position-dependent
    /// values so a wrong head grouping or cell stride cannot pass by luck.
    fn seed_kv(
        cache: &mut Qwen4ExpCache,
        k_fn: impl Fn(usize, usize, usize) -> f32,
        v_fn: impl Fn(usize, usize, usize) -> f32,
    ) {
        let n_kv_heads = cache.k.shape()[0];
        let max_seq_len = cache.k.shape()[1];
        let kl = cache.k.shape()[2];
        let vl = cache.v.shape()[2];
        {
            let k = cache.k.as_f32_mut().unwrap();
            for h in 0..n_kv_heads {
                for c in 0..max_seq_len {
                    for d in 0..kl {
                        k[h * max_seq_len * kl + c * kl + d] = k_fn(h, c, d);
                    }
                }
            }
        }
        {
            let v = cache.v.as_f32_mut().unwrap();
            for h in 0..n_kv_heads {
                for c in 0..max_seq_len {
                    for d in 0..vl {
                        v[h * max_seq_len * vl + c * vl + d] = v_fn(h, c, d);
                    }
                }
            }
        }
    }

    /// A from-scratch dense causal GQA attention over **every** cache cell,
    /// used as the independent reference for `attend`. It ignores the QSA
    /// selection entirely: it walks `0..n_kv`, masks `cell > position`,
    /// max-subtracts, softmaxes and accumulates values with its own loops.
    /// Sharing no code with `attend` is the whole point of the comparison.
    fn dense_reference(
        q: &[f32],
        cache: &Qwen4ExpCache,
        num_heads: usize,
        num_kv_heads: usize,
        position: usize,
        scale: f32,
    ) -> Vec<f32> {
        let k = cache.k.as_f32().unwrap();
        let v = cache.v.as_f32().unwrap();
        let max_seq_len = cache.k.shape()[1];
        let kl = cache.k.shape()[2];
        let vl = cache.v.shape()[2];
        let n_kv = cache.n_kv;
        let group = num_heads / num_kv_heads;
        let mut out = vec![0.0f32; num_heads * vl];
        let mut scores = vec![0.0f32; n_kv];
        for h in 0..num_heads {
            let kv = h / group;
            let k_base = kv * max_seq_len * kl;
            let v_base = kv * max_seq_len * vl;
            for c in 0..n_kv {
                if c > position {
                    scores[c] = f32::NEG_INFINITY;
                    continue;
                }
                let mut dot = 0.0f32;
                for d in 0..kl {
                    dot += q[h * kl + d] * k[k_base + c * kl + d];
                }
                scores[c] = dot * scale;
            }
            let max_score = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0f32;
            for s in scores.iter_mut() {
                *s = (*s - max_score).exp();
                sum += *s;
            }
            let inv_sum = 1.0 / sum;
            for s in scores.iter_mut() {
                *s *= inv_sum;
            }
            for c in 0..n_kv {
                let w = scores[c];
                for d in 0..vl {
                    out[h * vl + d] += w * v[v_base + c * vl + d];
                }
            }
        }
        out
    }

    /// Below the budget QSA is dense by construction, so `select` returns
    /// every cell and `attend` must reproduce a from-scratch dense GQA
    /// attention exactly, bit for bit. `unit_indexer(4, 1, 4, 2)` with five
    /// cached cells takes the dense fast path (`n_kv 5 <= width 5`).
    #[test]
    fn qsa_attend_dense_below_budget_is_bit_identical_to_dense() {
        let backend = default_backend();
        let idx = unit_indexer(4, 1, 4, 2);
        let mut cache = Qwen4ExpCache::new(2, 4, 4, 4, 8).unwrap();
        let mut scratch = QsaScratch::new(1, 4, 0);
        let rows: Vec<[f32; 4]> = (0..5).map(|c| [1.0, 0.25 * c as f32, 0.5, 0.0]).collect();
        write_keys(&idx, &mut cache, &mut scratch, &rows);
        seed_kv(
            &mut cache,
            |h, c, d| 1.0 + 0.1 * (h as f32 + 1.0) + 0.07 * c as f32 - 0.03 * d as f32,
            |h, c, d| 2.0 + 0.2 * (h as f32 + 1.0) - 0.05 * c as f32 + 0.11 * d as f32,
        );

        let q_data: Vec<f32> = (0..16).map(|i| 0.3 + 0.05 * i as f32).collect();
        let q = t(&q_data, &[4, 4]);

        let cells = idx
            .select(
                &t(&[1.0, 0.0, 0.0, 0.0], &[4]),
                4,
                &cache,
                &mut scratch,
                backend.as_ref(),
            )
            .unwrap();
        assert_eq!(
            cells,
            vec![0, 1, 2, 3, 4],
            "dense fast path selects every cell"
        );

        let got = attend(&q, &cells, 4, &cache, 0.5).unwrap();
        let want = dense_reference(q.as_f32().unwrap(), &cache, 4, 2, 4, 0.5);

        assert_eq!(got.shape(), &[16]);
        assert_eq!(
            got.as_f32().unwrap(),
            want.as_slice(),
            "below the budget attend must equal dense attention bit for bit"
        );
        // Not a constant that could pass by construction.
        let g = got.as_f32().unwrap();
        assert!(
            g.windows(2).any(|w| w[0] != w[1]),
            "the output must vary across heads/dims"
        );
    }

    /// `select` may return a future cell (`-inf`, not dropped), and `attend`
    /// must re-apply the causal mask. The mask is tested **structurally**: two
    /// caches that agree on every visible cell but hold *different finite* data
    /// at the future cell 5 must produce exactly the same output. Any path that
    /// lets future content reach the output — directly, or through a
    /// post-softmax scale that depends on the future cell — changes the output
    /// and fails, without relying on the leaked value being huge.
    #[test]
    fn qsa_attend_reapplies_the_causal_mask() {
        let backend = default_backend();
        let idx = unit_indexer(4, 1, 4, 3);
        let rows: Vec<[f32; 4]> = (0..8)
            .map(|cell| {
                if cell < 4 {
                    [1.0, 0.0, 0.0, 0.0]
                } else {
                    [0.0, 1.0, 0.0, 0.0]
                }
            })
            .collect();
        let mut a = Qwen4ExpCache::new(2, 4, 4, 4, 8).unwrap();
        let mut b = Qwen4ExpCache::new(2, 4, 4, 4, 8).unwrap();
        let mut sa = QsaScratch::new(1, 4, 0);
        let mut sb = QsaScratch::new(1, 4, 0);
        write_keys(&idx, &mut a, &mut sa, &rows);
        write_keys(&idx, &mut b, &mut sb, &rows);
        // Visible cells 0..=4 are identical in both caches; only the future
        // cell 5 differs, by a modest finite amount (no saturation).
        let seed = |cache: &mut Qwen4ExpCache, fk: f32, fv: f32| {
            seed_kv(
                cache,
                move |_h, c, d| {
                    if c == 5 {
                        fk + 0.1 * d as f32
                    } else {
                        1.0 - 0.02 * d as f32
                    }
                },
                move |_h, c, d| {
                    if c == 5 {
                        fv - 0.2 * d as f32
                    } else {
                        0.5 + 0.03 * c as f32
                    }
                },
            );
        };
        seed(&mut a, 1.0, 2.0);
        seed(&mut b, -2.0, -1.5);

        let q_data: Vec<f32> = (0..16).map(|i| 0.25 + 0.03 * i as f32).collect();
        let q = t(&q_data, &[4, 4]);

        let sel = idx
            .select(
                &t(&[1.0, 0.0, 0.0, 0.0], &[4]),
                4,
                &a,
                &mut sa,
                backend.as_ref(),
            )
            .unwrap();
        assert_eq!(sel, vec![0, 1, 2, 3, 4, 5]);
        assert!(
            sel.contains(&5),
            "the fixture must actually return a future cell"
        );

        let masked_a = attend(&q, &sel, 4, &a, 0.5).unwrap();
        let masked_b = attend(&q, &sel, 4, &b, 0.5).unwrap();
        let visible_only = attend(&q, &[0, 1, 2, 3, 4], 4, &a, 0.5).unwrap();
        let want = dense_reference(q.as_f32().unwrap(), &a, 4, 2, 4, 0.5);

        // Structural: the future cell's content cannot reach the output.
        assert_eq!(masked_a.as_f32().unwrap(), masked_b.as_f32().unwrap());
        // Nor can its presence in the selection.
        assert_eq!(masked_a.as_f32().unwrap(), visible_only.as_f32().unwrap());
        assert_eq!(masked_a.as_f32().unwrap(), want.as_slice());

        // Non-vacuous: at position 5 cell 5 is visible and the two caches do
        // differ, so `attend` would read it if it were allowed to.
        let leaked_a = attend(&q, &sel, 5, &a, 0.5).unwrap();
        let leaked_b = attend(&q, &sel, 5, &b, 0.5).unwrap();
        assert_ne!(leaked_a.as_f32().unwrap(), leaked_b.as_f32().unwrap());
        assert_ne!(masked_a.as_f32().unwrap(), leaked_a.as_f32().unwrap());
    }

    /// `attend` is `pub` and assumes strictly ascending, unique cells; a
    /// duplicated or out-of-order list must be refused, not double-counted.
    #[test]
    fn qsa_attend_rejects_non_ascending_cells() {
        let mut cache = Qwen4ExpCache::new(2, 4, 4, 4, 8).unwrap();
        cache.n_kv = 4;
        seed_kv(&mut cache, |_, c, d| (c + d) as f32 + 1.0, |_, _c, _d| 2.0);
        let q = t(&[0.5; 8], &[2, 4]);

        for bad in [vec![0, 0, 1], vec![0, 2, 1], vec![1, 0]] {
            let err = attend(&q, &bad, 2, &cache, 0.5).unwrap_err();
            assert!(
                matches!(err, ModelError::ConfigError(_)),
                "cells {bad:?} must be refused, got {err:?}"
            );
        }
        // The well-formed ascending list still works.
        assert!(attend(&q, &[0, 1, 2], 2, &cache, 0.5).is_ok());
    }

    /// 24 query heads over 2 KV heads with head dim 256: the twelve-query
    /// group per KV head is exercised, so a head/kv-head mapping bug cannot
    /// pass, and the output is still bit-identical to the dense reference.
    #[test]
    fn qsa_attend_maps_gqa_heads_across_kv_heads() {
        let n_head = 24usize;
        let n_kv_head = 2usize;
        let dim = 256usize;
        let mut cache = Qwen4ExpCache::new(n_kv_head, dim, dim, 4, 8).unwrap();
        cache.n_kv = 3;
        seed_kv(
            &mut cache,
            |h, c, d| 0.5 + 0.01 * (h as f32 + 1.0) + 0.02 * c as f32 - 0.003 * d as f32,
            |h, c, d| 1.5 - 0.02 * (h as f32 + 1.0) + 0.04 * c as f32 + 0.007 * d as f32,
        );
        let q_data: Vec<f32> = (0..n_head * dim)
            .map(|i| 0.2 + ((i % 7) as f32) * 0.03 - ((i % 5) as f32) * 0.01)
            .collect();
        let q = t(&q_data, &[n_head, dim]);
        let scale = 1.0 / (dim as f32).sqrt();

        let got = attend(&q, &[0, 1, 2], 2, &cache, scale).unwrap();
        let want = dense_reference(q.as_f32().unwrap(), &cache, n_head, n_kv_head, 2, scale);

        assert_eq!(got.shape(), &[n_head * dim]);
        assert_eq!(got.as_f32().unwrap(), want.as_slice());
    }

    /// Malformed inputs must return a `ModelError`, not panic or hand back a
    /// `NaN` from an all-masked softmax.
    #[test]
    fn qsa_attend_rejects_malformed_inputs() {
        let mut cache = Qwen4ExpCache::new(2, 4, 4, 4, 8).unwrap();
        cache.n_kv = 4;
        seed_kv(
            &mut cache,
            |_, c, d| (c + d) as f32 + 1.0,
            |_, c, d| (c * 2 + d) as f32 + 0.5,
        );
        let q = t(&[1.0; 8], &[2, 4]);

        // Every selected cell is future: nothing visible to normalise over.
        let err = attend(&q, &[2, 3], 1, &cache, 0.5).unwrap_err();
        assert!(matches!(err, ModelError::ConfigError(_)), "got {err:?}");

        // The query position is past the written cells.
        let err = attend(&q, &[0, 1], 4, &cache, 0.5).unwrap_err();
        assert!(
            matches!(err, ModelError::ContextLengthExceeded { .. }),
            "got {err:?}"
        );

        // The query head dim disagrees with the key cache.
        let bad = t(&[1.0; 6], &[2, 3]);
        let err = attend(&bad, &[0, 1], 1, &cache, 0.5).unwrap_err();
        assert!(
            matches!(err, ModelError::TensorShapeMismatch { .. }),
            "got {err:?}"
        );

        // A selected cell past the written cells must be refused, not read out
        // of bounds.
        let err = attend(&q, &[0, 99], 1, &cache, 0.5).unwrap_err();
        assert!(
            matches!(err, ModelError::ConfigError(_)),
            "an out-of-range cell must be refused, got {err:?}"
        );

        // A value cache whose head count disagrees with the key cache is the
        // shape guard's first arm.
        cache.v = Tensor::zeros(vec![1, 4, 4], DType::F32);
        let err = attend(&q, &[0, 1], 1, &cache, 0.5).unwrap_err();
        assert!(
            matches!(&err, ModelError::TensorShapeMismatch { name, .. }
                if name == "qwen4exp QSA value cache"),
            "a head-count mismatch must be refused by name, got {err:?}"
        );

        // A `max_seq_len` disagreement is the second arm.
        cache.v = Tensor::zeros(vec![2, 3, 4], DType::F32);
        let err = attend(&q, &[0, 1], 1, &cache, 0.5).unwrap_err();
        assert!(
            matches!(&err, ModelError::TensorShapeMismatch { name, .. }
                if name == "qwen4exp QSA value cache"),
            "a cell-count mismatch must be refused by name, got {err:?}"
        );

        // The value-cache arms above deliberately corrupt `cache.v`, so the
        // guards below start from a clean cache (and each case names the
        // message, so deleting the guard cannot pass via a later one).
        let mut cache = Qwen4ExpCache::new(2, 4, 4, 4, 8).unwrap();
        cache.n_kv = 4;
        seed_kv(
            &mut cache,
            |_, c, d| (c + d) as f32 + 1.0,
            |_, c, d| (c * 2 + d) as f32 + 0.5,
        );

        // A rank-1 query is refused before the cache shapes are read.
        let err = attend(&t(&[1.0; 8], &[8]), &[0, 1], 1, &cache, 0.5).unwrap_err();
        assert!(
            matches!(&err, ModelError::ConfigError(m)
                if m.contains("must be [num_heads, key_length]")),
            "a non-2-D query must be refused, got {err:?}"
        );

        // GQA query heads must divide the KV heads.
        let err = attend(&t(&[1.0; 12], &[3, 4]), &[0, 1], 1, &cache, 0.5).unwrap_err();
        assert!(
            matches!(&err, ModelError::ConfigError(m) if m.contains("query heads over")),
            "a non-divisible GQA head count must be refused, got {err:?}"
        );

        // Zero query heads.
        let err = attend(
            &Tensor::zeros(vec![0, 4], DType::F32),
            &[0, 1],
            1,
            &cache,
            0.5,
        )
        .unwrap_err();
        assert!(
            matches!(&err, ModelError::ConfigError(m) if m.contains("nonzero head counts")),
            "zero query heads must be refused, got {err:?}"
        );

        // An empty cell list must not reach the softmax.
        let err = attend(&q, &[], 1, &cache, 0.5).unwrap_err();
        assert!(
            matches!(&err, ModelError::ConfigError(m)
                if m.contains("at least one selected cell")),
            "an empty cell list must be refused, got {err:?}"
        );

        // A cache with zero KV heads, checked last: it corrupts the shapes the
        // earlier cases rely on.
        cache.k = Tensor::zeros(vec![0, 8, 4], DType::F32);
        cache.v = Tensor::zeros(vec![0, 8, 4], DType::F32);
        let err = attend(&q, &[0, 1], 1, &cache, 0.5).unwrap_err();
        assert!(
            matches!(&err, ModelError::ConfigError(m) if m.contains("nonzero head counts")),
            "zero KV heads must be refused, got {err:?}"
        );

        // A rank-2 key cache.
        cache.k = Tensor::zeros(vec![2, 4], DType::F32);
        let err = attend(&q, &[0, 1], 1, &cache, 0.5).unwrap_err();
        assert!(
            matches!(&err, ModelError::ConfigError(m)
                if m.contains("cache must be [num_kv_heads, max_seq_len, dim]")),
            "a non-3-D key cache must be refused, got {err:?}"
        );

        // A rank-2 value cache.
        cache.k = Tensor::zeros(vec![2, 8, 4], DType::F32);
        cache.v = Tensor::zeros(vec![2, 4], DType::F32);
        let err = attend(&q, &[0, 1], 1, &cache, 0.5).unwrap_err();
        assert!(
            matches!(&err, ModelError::ConfigError(m)
                if m.contains("cache must be [num_kv_heads, max_seq_len, dim]")),
            "a non-3-D value cache must be refused, got {err:?}"
        );
    }

    #[test]
    fn qsa_construct_rejects_transposed_projection() {
        // n_heads = 2, d_i = 4 -> q_proj must be out 8; give it 4.
        let err = Qwen4ExpAttn::new(
            linear(&identity(4), 4, 4, None),
            linear(&identity(4), 4, 4, None),
            rms(&[1.0; 4], 0.0),
            rms(&[1.0; 4], 0.0),
            2,
            4,
            8,
            4,
            0,
            10_000.0,
            1.0,
            false,
        )
        .unwrap_err();
        assert!(
            matches!(err, ModelError::TensorShapeMismatch { .. }),
            "got {err:?}"
        );
    }

    // ------------------------------------------------------------------
    // Assembled model
    // ------------------------------------------------------------------

    use crate::gguf::{GgmlType, GgufBuilder, MetadataArray, MetadataValue, TensorToWrite};
    use crate::model::loader::ModelLoader;

    const QE_N_EMBD: usize = 16;
    const QE_VOCAB: usize = 32;
    const QE_HC: usize = 3;
    const QE_HC_LR: usize = 4;
    const QE_N_HEAD: usize = 4;
    const QE_N_KV: usize = 2;
    const QE_HEAD_DIM: usize = 4;
    const QE_IDX_HEAD: usize = 4;
    const QE_IDX_N_HEAD: usize = 2;
    const QE_IDX_TOP_K: usize = 4;
    const QE_SSM_STATE: usize = 4;
    const QE_SSM_INNER: usize = 8;
    const QE_SSM_DT: usize = 2;
    const QE_SSM_GROUP: usize = 1;
    const QE_CONV: usize = 2;
    const QE_N_EXPERTS: usize = 3;
    const QE_FF_EXP: usize = 6;
    const QE_FF_SHEXP: usize = 5;
    const QE_PLE_HEADS: usize = 2;
    const QE_PLE_ROWDIM: usize = QE_N_EMBD / QE_PLE_HEADS;

    fn qe_fill(n: usize, seed: u32) -> Vec<f32> {
        (0..n)
            .map(|i| {
                let x = (i as u32)
                    .wrapping_mul(2_654_435_761)
                    .wrapping_add(seed.wrapping_mul(97));
                0.1 + 0.9 * (x as f32 / u32::MAX as f32)
            })
            .collect()
    }

    fn qe_add_scaled(
        b: GgufBuilder,
        name: &str,
        dims: &[u64],
        seed: u32,
        scale: f32,
    ) -> GgufBuilder {
        let n: usize = dims.iter().map(|&d| d as usize).product();
        let vals: Vec<f32> = qe_fill(n, seed).into_iter().map(|v| v * scale).collect();
        let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        b.tensor(TensorToWrite::new(
            name,
            dims.to_vec(),
            GgmlType::F32,
            bytes,
        ))
    }

    fn qe_add(b: GgufBuilder, name: &str, dims: &[u64], seed: u32) -> GgufBuilder {
        qe_add_scaled(b, name, dims, seed, 1.0)
    }

    /// Add a grouped `[n_embd, hc]` gamma, either as the 2D shape or as the
    /// 1D `[n_embd * hc]` reshape the checkpoint stores, so a test can build the fixture
    /// the real converters emit.
    fn qe_gamma(
        b: GgufBuilder,
        name: &str,
        n_embd: u64,
        hc: u64,
        seed: u32,
        gamma_1d: bool,
    ) -> GgufBuilder {
        if gamma_1d {
            qe_add(b, name, &[n_embd * hc], seed)
        } else {
            qe_add(b, name, &[n_embd, hc], seed)
        }
    }

    /// A 4-layer tiny `qwen4exp` with real tensor names and dimensions that
    /// are deliberately asymmetric (n_embd != hc, n_head != n_kv_heads), so a
    /// transposed/HC-order/head-grouping bug cannot pass by luck.
    /// `table_seed` varies only the PLE table. Layers 0-2 recur (PLE on 2);
    /// layer 3 attends with a compress ratio of 2.
    ///
    /// `pub(crate)` so the engine-level dispatch test can load the identical
    /// checkpoint through `Engine::load`; the tokenizer metadata below is what
    /// `Tokenizer::from_gguf` needs and is inert to `ModelLoader`.
    pub(crate) fn write_qwen4exp_model_gguf(
        path: &std::path::Path,
        ple_rows: u64,
        table_seed: u32,
        ratio: u32,
    ) {
        write_qwen4exp_model_gguf_with_scale(path, ple_rows, table_seed, ratio, None);
    }

    /// As [`write_qwen4exp_model_gguf`], but optionally writes
    /// `qwen4exp.expert_weights_scale` (absent by default, matching the
    /// oracle's default-1.0 behaviour).
    pub(crate) fn write_qwen4exp_model_gguf_with_scale(
        path: &std::path::Path,
        ple_rows: u64,
        table_seed: u32,
        ratio: u32,
        expert_weights_scale: Option<f32>,
    ) {
        write_qwen4exp_model_gguf_inner(
            path,
            ple_rows,
            table_seed,
            ratio,
            expert_weights_scale,
            false,
            QE_HEAD_DIM,
            1,
        );
    }

    /// As [`write_qwen4exp_model_gguf`], but with a partial leading RoPE
    /// (`rope_dims < head_dim`) and a multi-expert top-k. Exercises the real
    /// checkpoint's 64-of-256 leading rotation and a routed-expert
    /// accumulation wider than one, neither of which the default fixture
    /// (full-width RoPE, top-k 1) reaches. `ratio` selects dense (`0`) or
    /// QSA (`> 0`) attention.
    ///
    /// CUDA-gated because its only caller is the fused-engine parity test in
    /// `backend::cuda::qwen4exp_gpu`; under default features it would be dead
    /// code in the test build.
    #[cfg(feature = "cuda")]
    pub(crate) fn write_qwen4exp_model_gguf_rope_topk(
        path: &std::path::Path,
        ple_rows: u64,
        table_seed: u32,
        ratio: u32,
        rope_dims: usize,
        expert_used: usize,
    ) {
        write_qwen4exp_model_gguf_inner(
            path,
            ple_rows,
            table_seed,
            ratio,
            None,
            false,
            rope_dims,
            expert_used,
        );
    }

    /// As [`write_qwen4exp_model_gguf`], but stores every grouped `[n_embd,
    /// hc]` gamma in the 1D `[n_embd * hc]` form, which is what the real
    /// Q4_K_M checkpoint does. Regression
    /// fixture for the loader refusing the real 1D gamma shape.
    pub(crate) fn write_qwen4exp_model_gguf_reshaped_gammas(
        path: &std::path::Path,
        ple_rows: u64,
        table_seed: u32,
        ratio: u32,
    ) {
        write_qwen4exp_model_gguf_inner(
            path,
            ple_rows,
            table_seed,
            ratio,
            None,
            true,
            QE_HEAD_DIM,
            1,
        );
    }

    /// As [`write_qwen4exp_model_gguf`], but with one metadata value deliberately
    /// disagreeing with the tensor it describes, for the build-time geometry
    /// cross-check tests.
    pub(crate) fn write_qwen4exp_model_gguf_with_geometry_override(
        path: &std::path::Path,
        geometry: GeometryOverride,
    ) {
        write_qwen4exp_model_gguf_override(
            path,
            8,
            1,
            2,
            None,
            false,
            QE_HEAD_DIM,
            1,
            Some(geometry),
        );
    }

    /// Which build-time geometry cross-check a fixture should violate, so the
    /// writer emits metadata that disagrees with its own tensors. `None` is the
    /// well-formed fixture every other test uses.
    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    pub(crate) enum GeometryOverride {
        /// `ple.conv_kernel` != the loaded `ple_conv1d` kernel.
        PleConvKernel(usize),
        /// `hyper_connection.low_rank` != the mixer `down` out_features.
        HcLowRank(usize),
        /// `embedding_length_per_layer_input` != the PLE table row width.
        PleRowWidth(usize),
    }

    // Test-only writer: its seven knobs (fixture size, seed, compress ratio,
    // expert scale, gamma form, RoPE width, top-k) are independent and only
    // the test call sites vary them, so a config struct would add more ceremony
    // than it removes.
    #[allow(clippy::too_many_arguments)]
    fn write_qwen4exp_model_gguf_inner(
        path: &std::path::Path,
        ple_rows: u64,
        table_seed: u32,
        ratio: u32,
        expert_weights_scale: Option<f32>,
        gamma_1d: bool,
        rope_dims: usize,
        expert_used: usize,
    ) {
        write_qwen4exp_model_gguf_override(
            path,
            ple_rows,
            table_seed,
            ratio,
            expert_weights_scale,
            gamma_1d,
            rope_dims,
            expert_used,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn write_qwen4exp_model_gguf_override(
        path: &std::path::Path,
        ple_rows: u64,
        table_seed: u32,
        ratio: u32,
        expert_weights_scale: Option<f32>,
        gamma_1d: bool,
        rope_dims: usize,
        expert_used: usize,
        geometry: Option<GeometryOverride>,
    ) {
        // Only the *metadata* value is perturbed; every tensor keeps its
        // well-formed shape, so the loaded tensors disagree with the declared
        // geometry exactly as a malformed real checkpoint would.
        let hc_low_rank = QE_HC_LR;
        let ple_conv_kernel = QE_CONV;
        let ple_row_width = QE_PLE_ROWDIM;
        let u32_arr = |v: &[u32]| {
            MetadataValue::Array(MetadataArray {
                values: v.iter().map(|&x| MetadataValue::Uint32(x)).collect(),
            })
        };
        let u64_arr = |v: &[u64]| {
            MetadataValue::Array(MetadataArray {
                values: v.iter().map(|&x| MetadataValue::Uint64(x)).collect(),
            })
        };
        // `rope.dimension_sections` is read as an Int32 array (the loader's
        // MRoPE parse filters on `MetadataValue::Int32`), matching the
        // `int32_t sections[4]` the metadata stores.
        let i32_arr = |v: &[i32]| {
            MetadataValue::Array(MetadataArray {
                values: v.iter().map(|&x| MetadataValue::Int32(x)).collect(),
            })
        };
        let mut b = GgufBuilder::new()
            .version(3)
            .architecture("qwen4exp")
            .metadata(
                "qwen4exp.vocab_size",
                MetadataValue::Uint32(QE_VOCAB as u32),
            )
            .metadata(
                "qwen4exp.embedding_length",
                MetadataValue::Uint32(QE_N_EMBD as u32),
            )
            .metadata("qwen4exp.block_count", MetadataValue::Uint32(4))
            .metadata("qwen4exp.context_length", MetadataValue::Uint32(64))
            .metadata(
                "qwen4exp.attention.head_count",
                MetadataValue::Uint32(QE_N_HEAD as u32),
            )
            .metadata(
                "qwen4exp.attention.head_count_kv",
                MetadataValue::Uint32(QE_N_KV as u32),
            )
            .metadata(
                "qwen4exp.attention.key_length",
                MetadataValue::Uint32(QE_HEAD_DIM as u32),
            )
            .metadata(
                "qwen4exp.attention.value_length",
                MetadataValue::Uint32(QE_HEAD_DIM as u32),
            )
            .metadata(
                "qwen4exp.attention.layer_norm_rms_epsilon",
                MetadataValue::Float32(1e-5),
            )
            .metadata("qwen4exp.rope.freq_base", MetadataValue::Float32(10_000.0))
            .metadata(
                "qwen4exp.rope.dimension_count",
                MetadataValue::Uint32(rope_dims as u32),
            )
            .metadata("qwen4exp.rope.dimension_sections", i32_arr(&[1, 1, 1, 1]))
            .metadata(
                "qwen4exp.hyper_connection.count",
                MetadataValue::Uint32(QE_HC as u32),
            )
            .metadata(
                "qwen4exp.hyper_connection.low_rank",
                MetadataValue::Uint32(match geometry {
                    Some(GeometryOverride::HcLowRank(r)) => r as u32,
                    _ => hc_low_rank as u32,
                }),
            )
            .metadata(
                "qwen4exp.attention.indexer.head_count",
                MetadataValue::Uint32(QE_IDX_N_HEAD as u32),
            )
            .metadata(
                "qwen4exp.attention.indexer.key_length",
                MetadataValue::Uint32(QE_IDX_HEAD as u32),
            )
            .metadata(
                "qwen4exp.attention.indexer.top_k",
                MetadataValue::Uint32(QE_IDX_TOP_K as u32),
            )
            .metadata(
                "qwen4exp.attention.compress_ratios",
                u32_arr(&[0, 0, 0, ratio]),
            )
            .metadata("qwen4exp.full_attention_interval", MetadataValue::Uint32(4))
            .metadata(
                "qwen4exp.expert_count",
                MetadataValue::Uint32(QE_N_EXPERTS as u32),
            )
            .metadata(
                "qwen4exp.expert_used_count",
                MetadataValue::Uint32(expert_used as u32),
            )
            .metadata(
                "qwen4exp.expert_feed_forward_length",
                MetadataValue::Uint32(QE_FF_EXP as u32),
            )
            .metadata(
                "qwen4exp.expert_shared_feed_forward_length",
                MetadataValue::Uint32(QE_FF_SHEXP as u32),
            )
            .metadata(
                "qwen4exp.ssm.conv_kernel",
                MetadataValue::Uint32(QE_CONV as u32),
            )
            .metadata(
                "qwen4exp.ssm.inner_size",
                MetadataValue::Uint32(QE_SSM_INNER as u32),
            )
            .metadata(
                "qwen4exp.ssm.state_size",
                MetadataValue::Uint32(QE_SSM_STATE as u32),
            )
            .metadata(
                "qwen4exp.ssm.time_step_rank",
                MetadataValue::Uint32(QE_SSM_DT as u32),
            )
            .metadata(
                "qwen4exp.ssm.group_count",
                MetadataValue::Uint32(QE_SSM_GROUP as u32),
            )
            .metadata("qwen4exp.ple.layers", u32_arr(&[2]))
            .metadata("qwen4exp.ple.ngram_size", MetadataValue::Uint32(3))
            .metadata("qwen4exp.ple.heads_per_ngram", MetadataValue::Uint32(1))
            .metadata(
                "qwen4exp.ple.conv_kernel",
                MetadataValue::Uint32(match geometry {
                    Some(GeometryOverride::PleConvKernel(k)) => k as u32,
                    _ => ple_conv_kernel as u32,
                }),
            )
            .metadata("qwen4exp.ple.eos_token_id", MetadataValue::Uint32(2))
            .metadata("qwen4exp.ple.layer_multipliers", u64_arr(&[1, 2, 3]))
            .metadata("qwen4exp.ple.head_offsets", u64_arr(&[0, 4]))
            .metadata("qwen4exp.ple.head_vocab_sizes", u64_arr(&[4, 4]))
            .metadata(
                "qwen4exp.embedding_length_per_layer_input",
                MetadataValue::Uint32(match geometry {
                    Some(GeometryOverride::PleRowWidth(w)) => w as u32,
                    _ => ple_row_width as u32,
                }),
            )
            .metadata(
                "tokenizer.ggml.model",
                MetadataValue::String("llama".into()),
            )
            .metadata(
                "tokenizer.ggml.tokens",
                MetadataValue::Array(MetadataArray {
                    values: (0..QE_VOCAB)
                        .map(|i| MetadataValue::String(format!("<tok{i}>")))
                        .collect(),
                }),
            );
        if let Some(scale) = expert_weights_scale {
            b = b.metadata(
                "qwen4exp.expert_weights_scale",
                MetadataValue::Float32(scale),
            );
        }

        let hc_dim = (QE_HC * QE_N_EMBD) as u64;
        b = qe_add(
            b,
            "token_embd.weight",
            &[QE_N_EMBD as u64, QE_VOCAB as u64],
            1,
        );
        b = qe_gamma(
            b,
            "output_hc_norm.weight",
            QE_N_EMBD as u64,
            QE_HC as u64,
            2,
            gamma_1d,
        );
        b = qe_add(b, "output_hc_down.weight", &[hc_dim, hc_low_rank as u64], 3);
        b = qe_add(b, "output_hc_up.weight", &[hc_low_rank as u64, hc_dim], 4);

        for il in 0..4u32 {
            let s = 10 + il * 100;
            let p = format!("blk.{il}");
            b = qe_gamma(
                b,
                &format!("{p}.hc_attn_norm.weight"),
                QE_N_EMBD as u64,
                QE_HC as u64,
                s + 1,
                gamma_1d,
            );
            b = qe_add(
                b,
                &format!("{p}.hc_attn_down.weight"),
                &[hc_dim, hc_low_rank as u64],
                s + 2,
            );
            b = qe_add(
                b,
                &format!("{p}.hc_attn_up.weight"),
                &[hc_low_rank as u64, hc_dim],
                s + 3,
            );
            b = qe_add(
                b,
                &format!("{p}.hc_attn_inject.weight"),
                &[hc_dim, QE_HC as u64],
                s + 4,
            );
            b = qe_gamma(
                b,
                &format!("{p}.hc_ffn_norm.weight"),
                QE_N_EMBD as u64,
                QE_HC as u64,
                s + 5,
                gamma_1d,
            );
            b = qe_add(
                b,
                &format!("{p}.hc_ffn_down.weight"),
                &[hc_dim, hc_low_rank as u64],
                s + 6,
            );
            b = qe_add(
                b,
                &format!("{p}.hc_ffn_up.weight"),
                &[hc_low_rank as u64, hc_dim],
                s + 7,
            );
            b = qe_add(
                b,
                &format!("{p}.hc_ffn_inject.weight"),
                &[hc_dim, QE_HC as u64],
                s + 8,
            );

            b = qe_add(
                b,
                &format!("{p}.ffn_gate_inp.weight"),
                &[QE_N_EMBD as u64, QE_N_EXPERTS as u64],
                s + 10,
            );
            b = qe_add(
                b,
                &format!("{p}.ffn_gate_exps.weight"),
                &[QE_N_EMBD as u64, QE_FF_EXP as u64, QE_N_EXPERTS as u64],
                s + 11,
            );
            b = qe_add(
                b,
                &format!("{p}.ffn_up_exps.weight"),
                &[QE_N_EMBD as u64, QE_FF_EXP as u64, QE_N_EXPERTS as u64],
                s + 12,
            );
            b = qe_add(
                b,
                &format!("{p}.ffn_down_exps.weight"),
                &[QE_FF_EXP as u64, QE_N_EMBD as u64, QE_N_EXPERTS as u64],
                s + 13,
            );
            b = qe_add(
                b,
                &format!("{p}.ffn_gate_inp_shexp.weight"),
                &[QE_N_EMBD as u64],
                s + 14,
            );
            b = qe_add(
                b,
                &format!("{p}.ffn_gate_shexp.weight"),
                &[QE_N_EMBD as u64, QE_FF_SHEXP as u64],
                s + 15,
            );
            b = qe_add(
                b,
                &format!("{p}.ffn_up_shexp.weight"),
                &[QE_N_EMBD as u64, QE_FF_SHEXP as u64],
                s + 16,
            );
            b = qe_add(
                b,
                &format!("{p}.ffn_down_shexp.weight"),
                &[QE_FF_SHEXP as u64, QE_N_EMBD as u64],
                s + 17,
            );

            if il < 3 {
                let qkv_dim = (2 * QE_SSM_GROUP * QE_SSM_STATE + QE_SSM_INNER) as u64;
                b = qe_add(
                    b,
                    &format!("{p}.attn_qkv.weight"),
                    &[QE_N_EMBD as u64, qkv_dim],
                    s + 20,
                );
                b = qe_add(
                    b,
                    &format!("{p}.attn_gate.weight"),
                    &[QE_N_EMBD as u64, QE_SSM_INNER as u64],
                    s + 21,
                );
                b = qe_add(
                    b,
                    &format!("{p}.ssm_conv1d.weight"),
                    &[QE_CONV as u64, qkv_dim],
                    s + 22,
                );
                b = qe_add(b, &format!("{p}.ssm_dt.bias"), &[QE_SSM_DT as u64], s + 23);
                b = qe_add_scaled(b, &format!("{p}.ssm_a"), &[QE_SSM_DT as u64], s + 24, -1.0);
                b = qe_add(
                    b,
                    &format!("{p}.ssm_beta.weight"),
                    &[QE_N_EMBD as u64, QE_SSM_DT as u64],
                    s + 25,
                );
                b = qe_add(
                    b,
                    &format!("{p}.ssm_alpha.weight"),
                    &[QE_N_EMBD as u64, QE_SSM_DT as u64],
                    s + 26,
                );
                b = qe_add(
                    b,
                    &format!("{p}.ssm_norm.weight"),
                    &[QE_SSM_STATE as u64],
                    s + 27,
                );
                b = qe_add(
                    b,
                    &format!("{p}.ssm_out.weight"),
                    &[QE_SSM_INNER as u64, QE_N_EMBD as u64],
                    s + 28,
                );
            } else {
                b = qe_add(
                    b,
                    &format!("{p}.attn_q.weight"),
                    &[QE_N_EMBD as u64, (2 * QE_N_HEAD * QE_HEAD_DIM) as u64],
                    s + 30,
                );
                b = qe_add(
                    b,
                    &format!("{p}.attn_k.weight"),
                    &[QE_N_EMBD as u64, (QE_N_KV * QE_HEAD_DIM) as u64],
                    s + 31,
                );
                b = qe_add(
                    b,
                    &format!("{p}.attn_v.weight"),
                    &[QE_N_EMBD as u64, (QE_N_KV * QE_HEAD_DIM) as u64],
                    s + 32,
                );
                b = qe_add(
                    b,
                    &format!("{p}.attn_output.weight"),
                    &[(QE_N_HEAD * QE_HEAD_DIM) as u64, QE_N_EMBD as u64],
                    s + 33,
                );
                b = qe_add(
                    b,
                    &format!("{p}.attn_q_norm.weight"),
                    &[QE_HEAD_DIM as u64],
                    s + 34,
                );
                b = qe_add(
                    b,
                    &format!("{p}.attn_k_norm.weight"),
                    &[QE_HEAD_DIM as u64],
                    s + 35,
                );
                b = qe_add(
                    b,
                    &format!("{p}.indexer.q_proj.weight"),
                    &[QE_N_EMBD as u64, (QE_IDX_N_HEAD * QE_IDX_HEAD) as u64],
                    s + 36,
                );
                b = qe_add(
                    b,
                    &format!("{p}.indexer.k_proj.weight"),
                    &[QE_N_EMBD as u64, QE_IDX_HEAD as u64],
                    s + 37,
                );
                b = qe_add(
                    b,
                    &format!("{p}.indexer.q_norm.weight"),
                    &[QE_IDX_HEAD as u64],
                    s + 38,
                );
                b = qe_add(
                    b,
                    &format!("{p}.indexer.k_norm.weight"),
                    &[QE_IDX_HEAD as u64],
                    s + 39,
                );
            }
        }

        b = qe_add(b, "blk.2.ple_key.weight", &[QE_N_EMBD as u64, hc_dim], 500);
        b = qe_add(
            b,
            "blk.2.ple_value.weight",
            &[QE_N_EMBD as u64, QE_N_EMBD as u64],
            501,
        );
        b = qe_gamma(
            b,
            "blk.2.ple_norm_key.weight",
            QE_N_EMBD as u64,
            QE_HC as u64,
            502,
            gamma_1d,
        );
        b = qe_gamma(
            b,
            "blk.2.ple_norm_query.weight",
            QE_N_EMBD as u64,
            QE_HC as u64,
            503,
            gamma_1d,
        );
        b = qe_gamma(
            b,
            "blk.2.ple_norm_conv.weight",
            QE_N_EMBD as u64,
            QE_HC as u64,
            504,
            gamma_1d,
        );
        b = qe_add(
            b,
            "blk.2.ple_conv1d.weight",
            &[ple_conv_kernel as u64, hc_dim],
            505,
        );

        b = qe_add(
            b,
            "per_layer_token_embd.weight",
            &[ple_row_width as u64, ple_rows],
            table_seed,
        );

        b.write_to_file(path).unwrap();
    }

    // ------------------------------------------------------------------
    // HuggingFace reference oracle (clean-room, Phase 6 Task 1)
    // ------------------------------------------------------------------

    /// Backend for the HF parity oracle. CPU by default; set
    /// `QWEN4EXP_HF_BACKEND=cuda` (with `--features cuda`) to run the identical
    /// comparisons through the per-op CUDA backend.
    fn hf_test_backend() -> Arc<dyn Backend> {
        match std::env::var("QWEN4EXP_HF_BACKEND").ok().as_deref() {
            #[cfg(feature = "cuda")]
            Some("cuda") => Arc::new(
                crate::backend::cuda::CudaBackend::new().expect("QWEN4EXP_HF_BACKEND=cuda"),
            ),
            _ => Arc::new(CpuBackend::new()),
        }
    }

    /// The port's logits, final mixed hidden state and per-layer widened
    /// residuals must match the HF `Qwen4ExpForCausalLM` reference computed on
    /// the same weights.
    ///
    /// `tests/fixtures/qwen4exp/hf_reference/model_hf.gguf` is emitted from
    /// the HF `model.safetensors` by `make_hf_gguf.py`; `reference.json` holds
    /// the HF fp32 logits (every position and the incremental decode), the
    /// `hyper_connection_mixer` output and each decoder layer's output.
    /// Compared here: every-position logits, `mixer_out` -> the `result_norm`
    /// capture, `layer_{i}_mixer_out` -> the token-mixer capture
    /// (`linear_attn_out`/`attn_output`), and `layer_{i}_out` -> the
    /// `hc_combine`/`combine_ffn` capture (the widened residual returned by the
    /// HF decoder layer), plus the incremental (cache) step logits.
    ///
    /// fp32 vs fp32 is not bit-exact (torch and the port sum in different
    /// orders), so the gate is an absolute ceiling justified by the geometry,
    /// not a fitted tolerance; a real disagreement (a transposed weight, a
    /// wrong norm convention, a missed tensor) fails far past it and is named
    /// with its first divergent element.
    #[test]
    #[ignore = "known HF divergence owned by Phase 6 Task 3 (QSA selection): the port \
                selects QSA cells with a flat per-cell top-k of width \
                `index_top_k + compress_ratio - 1` plus a tail bias, so when the flat \
                top-k spills it attends one cell from an otherwise-unselected compressed \
                block. HF selects whole blocks (`block_topk = indexer_budget / \
                compress_ratio`) plus the unpooled tail. Forcing HF's selection (the \
                `with_qsa_cell_override` test in the crate) makes every compared tensor \
                match to fp32 noise, so the selection is the whole divergence; layer 3 \
                (the QSA layer) is the first tensor that differs. Remove this ignore when \
                Task 3 re-grounds the selection."]
    fn hf_reference_oracle_matches_logits_and_intermediates() {
        let ref_dir = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/qwen4exp/hf_reference"
        );
        let reference: serde_json::Value =
            serde_json::from_slice(&std::fs::read(format!("{ref_dir}/reference.json")).unwrap())
                .unwrap();
        let loader = ModelLoader::load(
            std::path::Path::new(ref_dir)
                .join("model_hf.gguf")
                .as_path(),
        )
        .unwrap();
        assert_eq!(loader.architecture(), Architecture::Qwen4Exp);
        let model = build_qwen4exp_model(&loader).unwrap();
        let n_embd = model.config.hidden_size;
        let hc = model.config.qwen4exp.as_ref().unwrap().hc_count;
        let hc_dim = n_embd * hc;
        let vocab = model.config.vocab_size;

        // Flatten an HF `[1, T, D]` nested list to token-major `[T, D]`.
        fn ref_3d(v: &serde_json::Value, t: usize, d: usize) -> Vec<f32> {
            let rows = v[0].as_array().expect("HF batch dim");
            assert_eq!(rows.len(), t, "reference token count");
            let mut out = Vec::with_capacity(t * d);
            for row in rows {
                let cells = row.as_array().expect("HF token dim");
                assert_eq!(cells.len(), d, "reference feature dim");
                out.extend(cells.iter().map(|x| x.as_f64().unwrap() as f32));
            }
            out
        }
        // Worst |port - HF|, panicking on the first tensor past `tol`.
        fn check(what: &str, ours: &[f32], theirs: &[f32], tol: f32) -> f32 {
            assert_eq!(ours.len(), theirs.len(), "{what}: length");
            let mut worst = 0.0f32;
            let mut at = 0usize;
            for (i, (a, b)) in ours.iter().zip(theirs).enumerate() {
                let d = (a - b).abs();
                if d > worst {
                    worst = d;
                    at = i;
                }
            }
            assert!(
                worst <= tol,
                "HF parity: `{what}` first divergent element {at}: port {} vs HF {} \
                 (max|diff| {worst} > {tol})",
                ours[at],
                theirs[at]
            );
            worst
        }
        fn argmax(v: &[f32]) -> usize {
            let mut best = 0usize;
            for i in 1..v.len() {
                if v[i] > v[best] {
                    best = i;
                }
            }
            best
        }

        // Both sides run in fp32; only accumulation order differs. The tiny
        // geometry (matmul K <= 48, 4 layers) keeps that far under this
        // geometry-justified ceiling.
        const TOL: f32 = 1e-4;

        let probes = reference["probes"].as_array().expect("probes");
        assert!(!probes.is_empty(), "the HF reference must carry probes");
        let backend = hf_test_backend();
        let mut worst_all = 0.0f32;
        for probe in probes {
            let ids: Vec<u32> = probe["input_ids"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap() as u32)
                .collect();
            let n = ids.len();

            let mut ctx = model.create_context(Arc::clone(&backend));
            let (hidden, trace) = model.run_with_trace(&ids, &mut ctx).unwrap();
            assert_eq!(hidden.shape(), vec![n_embd, n]);
            let hdata = hidden.as_f32().unwrap();

            // Per-layer token-mixer output and widened residual.
            for i in 0..model.layers.len() {
                let mixer_name = if matches!(model.layers[i].mixer, Qwen4ExpMixer::Gdn(_)) {
                    "linear_attn_out"
                } else {
                    "attn_output"
                };
                let mix = trace
                    .iter()
                    .find(|e| e.name == mixer_name && e.phase == "mixer" && e.layer == i as i32)
                    .unwrap_or_else(|| panic!("layer {i} {mixer_name} capture"));
                let mix_key = format!("layer_{i}_mixer_out");
                let ref_mix = ref_3d(&probe[&mix_key]["values"], n, n_embd);
                worst_all = worst_all.max(check(&mix_key, &mix.data, &ref_mix, TOL));

                let key = format!("layer_{i}_out");
                let cap = trace
                    .iter()
                    .find(|e| {
                        e.name == "hc_combine" && e.phase == "combine_ffn" && e.layer == i as i32
                    })
                    .unwrap_or_else(|| panic!("layer {i} hc_combine capture"));
                let ref_layer = ref_3d(&probe[&key]["values"], n, hc_dim);
                worst_all = worst_all.max(check(&key, &cap.data, &ref_layer, TOL));
            }

            // Final mixed hidden (`hyper_connection_mixer` output).
            let mixer = trace
                .iter()
                .find(|e| e.name == "result_norm")
                .expect("result_norm capture");
            let ref_mixer = ref_3d(&probe["mixer_out"]["values"], n, n_embd);
            worst_all = worst_all.max(check("mixer_out", &mixer.data, &ref_mixer, TOL));

            // Every-position logits, computed from the shared final mixed
            // hidden exactly as `Qwen4ExpModel::forward` does for the last one.
            let ref_logits = ref_3d(&probe["logits"], n, vocab);
            let mut col = Tensor::zeros(vec![n_embd], DType::F32);
            let mut logits_t = Tensor::zeros(vec![vocab], DType::F32);
            let mut ours_logits = vec![0.0f32; n * vocab];
            for t in 0..n {
                {
                    let cd = col.as_f32_mut().unwrap();
                    for e in 0..n_embd {
                        cd[e] = hdata[e * n + t];
                    }
                }
                model
                    .output
                    .forward_no_bias(&col, &mut logits_t, backend.as_ref())
                    .unwrap();
                ours_logits[t * vocab..(t + 1) * vocab].copy_from_slice(logits_t.as_f32().unwrap());
            }
            for t in 0..n {
                assert_eq!(
                    argmax(&ours_logits[t * vocab..(t + 1) * vocab]),
                    argmax(&ref_logits[t * vocab..(t + 1) * vocab]),
                    "HF parity: logits argmax at probe {ids:?} position {t}"
                );
            }
            worst_all = worst_all.max(check("logits", &ours_logits, &ref_logits, TOL));

            // Incremental (cache) decode must match HF's cached step logits.
            let ref_inc: Vec<Vec<f32>> = probe["incremental"]["step_logits"]
                .as_array()
                .unwrap()
                .iter()
                .map(|s| {
                    s[0].as_array()
                        .unwrap()
                        .iter()
                        .map(|x| x.as_f64().unwrap() as f32)
                        .collect()
                })
                .collect();
            assert_eq!(ref_inc.len(), n, "one reference step per prompt token");
            let mut ictx = model.create_context(Arc::clone(&backend));
            for (t, &tok) in ids.iter().enumerate() {
                let got = model.forward(&[tok], &mut ictx).unwrap();
                let got = got.as_f32().unwrap();
                assert_eq!(
                    argmax(got),
                    argmax(&ref_inc[t]),
                    "HF parity: incremental argmax at probe {ids:?} step {t}"
                );
                worst_all = worst_all.max(check(
                    &format!("incremental step {t}"),
                    got,
                    &ref_inc[t],
                    TOL,
                ));
            }
        }
        eprintln!(
            "qwen4exp HF reference parity: {} probes, worst |port-HF| = {worst_all} (tol {TOL})",
            probes.len()
        );
    }

    fn load_qwen4exp_model(
        ple_rows: u64,
        table_seed: u32,
        ratio: u32,
    ) -> (tempfile::TempDir, Qwen4ExpModel) {
        load_qwen4exp_model_with_gamma_form(ple_rows, table_seed, ratio, false)
    }

    /// As [`load_qwen4exp_model`], but with `gamma_1d` selecting the 1D
    /// `[n_embd * hc]` grouped-gamma form (what the real checkpoint uses)
    /// instead of the 2D `[n_embd, hc]` fixture shape.
    fn load_qwen4exp_model_with_gamma_form(
        ple_rows: u64,
        table_seed: u32,
        ratio: u32,
        gamma_1d: bool,
    ) -> (tempfile::TempDir, Qwen4ExpModel) {
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("qwen4exp-model.gguf");
        if gamma_1d {
            write_qwen4exp_model_gguf_reshaped_gammas(&path, ple_rows, table_seed, ratio);
        } else {
            write_qwen4exp_model_gguf(&path, ple_rows, table_seed, ratio);
        }
        let loader = ModelLoader::load(&path).unwrap();
        assert_eq!(loader.architecture(), Architecture::Qwen4Exp);
        let model = build_qwen4exp_model(&loader).unwrap();
        (dir, model)
    }

    /// FNV-1a 64 over the produced fixture. Not cryptographic — the point is a
    /// stable, dependency-free pin the two independent copies of the writer
    /// can share (see `tiny_fixture_bytes_are_pinned_for_the_tests_common_port`).
    fn fnv1a64(bytes: &[u8]) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for &b in bytes {
            h ^= b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        h
    }

    /// Drift guard for the `tests/common/mod.rs` byte-exact port of
    /// [`write_qwen4exp_model_gguf`]. That copy lives in an integration-test
    /// module (it cannot call a `cfg(test)` item), so the two writers are kept
    /// equal by *convention*, not by a shared symbol: an integration test
    /// cannot name a `pub(crate)` item, and making this constant `pub` would
    /// leak a test-fixture detail into the crate's public API. Each side hashes
    /// its own bytes against its own copy of the literal, so editing one writer
    /// and its literal alone leaves the other side green. Whoever changes
    /// either writer must update both literals (`TINY_QWEN4EXP_FNV1A` here and
    /// in `tests/qwen4exp_fixture_drift.rs`); each side's assertion catches
    /// whichever side was left stale. The writer is deterministic — GGUF
    /// metadata keys are sorted before writing and no timestamp is emitted — so
    /// the whole-file hash is stable across runs and hosts.
    #[test]
    fn tiny_fixture_bytes_are_pinned_for_the_tests_common_port() {
        // Must equal `TINY_QWEN4EXP_FNV1A` in `tests/qwen4exp_fixture_drift.rs`.
        const TINY_QWEN4EXP_FNV1A: u64 = 0x0f25_249d_6ccc_c0f7;
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("tiny_qwen4exp.gguf");
        write_qwen4exp_model_gguf(&path, 8, 1, 2);
        let bytes = std::fs::read(&path).unwrap();
        assert_eq!(
            fnv1a64(&bytes),
            TINY_QWEN4EXP_FNV1A,
            "the in-crate tiny qwen4exp fixture changed bytes; update this pin \
             and the matching one in tests/qwen4exp_fixture_drift.rs together"
        );
    }

    /// The real Q4_K_M checkpoint stores every grouped gamma 1D; the loader
    /// previously rejected that shape because `HcBlock::new` and `grouped_gamma`
    /// required 2D. The bytes are
    /// the same column-major sequence, so the 1D fixture must load and
    /// forward byte-identically to the 2D one.
    #[test]
    fn qwen4exp_loads_with_1d_reshaped_grouped_gammas() {
        let (_d2, shaped) = load_qwen4exp_model_with_gamma_form(8, 1, 2, false);
        let (_d1, flat) = load_qwen4exp_model_with_gamma_form(8, 1, 2, true);

        let mut shaped_ctx = shaped.create_context(Arc::new(CpuBackend::new()));
        let mut flat_ctx = flat.create_context(Arc::new(CpuBackend::new()));
        let shaped_logits = shaped.forward(&[1, 2, 3], &mut shaped_ctx).unwrap();
        let flat_logits = flat.forward(&[1, 2, 3], &mut flat_ctx).unwrap();

        assert_eq!(
            shaped_logits.as_f32().unwrap(),
            flat_logits.as_f32().unwrap(),
            "1D reshaped gammas must be byte-identical to the 2D form"
        );
    }

    /// A pipeline-shaped decomposition: the range loader, the head builder and
    /// the range forward, each with a range-local `Qwen4ExpSequenceState`,
    /// must reproduce the single-node forward byte-for-byte — both as one
    /// `0..N` range and as two contiguous halves (the shard case).
    #[test]
    fn qwen4exp_range_load_and_head_match_the_full_model() {
        fn widen(emb: &[f32], n_embd: usize, hc: usize, n: usize) -> Tensor {
            let mut res = Tensor::zeros(vec![n_embd, hc, n], DType::F32);
            let d = res.as_f32_mut().unwrap();
            for t in 0..n {
                for c in 0..hc {
                    for e in 0..n_embd {
                        d[(e * hc + c) * n + t] = emb[t * n_embd + e];
                    }
                }
            }
            res
        }

        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("qwen4exp-range.gguf");
        write_qwen4exp_model_gguf(&path, 8, 1, 2);
        let loader = ModelLoader::load(&path).unwrap();
        let model = build_qwen4exp_model(&loader).unwrap();
        let config = model.config().clone();
        let hc = model.hc_count();
        let ngram = model.ple_geometry.ngram_size;
        let ple_conv_kernel = config.qwen4exp.as_ref().unwrap().ple_conv_kernel;
        let n_embd = config.hidden_size;

        let tokens = [1u32, 2, 3, 4];
        let n = tokens.len();
        let backend = CpuBackend::new();
        let env = Qwen4ExpForwardEnv::from_model(&model);
        let head = build_qwen4exp_head(&loader, &config).unwrap();
        // The coordinator reconstructs the widened embedding through the head,
        // not the model. Both now route through `gather_token_embeddings`, so
        // this pins that the head carries the model's vocab/hidden widths and
        // not that the two gathers are independent implementations.
        let emb = head.embed(&tokens, &backend).unwrap();
        assert_eq!(emb, model.embed_tokens(&tokens, &backend).unwrap());

        // Whole-range load: 0..4 in one call, one state.
        let all = load_qwen4exp_layers_in(&loader, 0..4, &config).unwrap();
        assert_eq!(all.len(), 4);
        let mut whole =
            Qwen4ExpSequenceState::for_layers(&all, &config, hc, ple_conv_kernel, ngram).unwrap();
        let res = qwen4exp_forward_range(
            &env,
            &all,
            &tokens,
            0,
            widen(&emb, n_embd, hc, n),
            &mut whole.qwen4exp,
            &mut whole.recurrent,
            &backend,
        )
        .unwrap();
        let (hidden, _) = head.hc_head.mix(&res, hc, &backend).unwrap();
        let mut whole_logits = Tensor::zeros(vec![QE_VOCAB], DType::F32);
        head.output
            .forward_no_bias(
                &Qwen4ExpModel::last_column(&hidden).unwrap(),
                &mut whole_logits,
                &backend,
            )
            .unwrap();

        // Two contiguous shards, each with its own range-local state.
        let lo = load_qwen4exp_layers_in(&loader, 0..2, &config).unwrap();
        let hi = load_qwen4exp_layers_in(&loader, 2..4, &config).unwrap();
        let mut lo_state =
            Qwen4ExpSequenceState::for_layers(&lo, &config, hc, ple_conv_kernel, ngram).unwrap();
        let mut hi_state =
            Qwen4ExpSequenceState::for_layers(&hi, &config, hc, ple_conv_kernel, ngram).unwrap();
        let res = qwen4exp_forward_range(
            &env,
            &lo,
            &tokens,
            0,
            widen(&emb, n_embd, hc, n),
            &mut lo_state.qwen4exp,
            &mut lo_state.recurrent,
            &backend,
        )
        .unwrap();
        let res = qwen4exp_forward_range(
            &env,
            &hi,
            &tokens,
            0,
            res,
            &mut hi_state.qwen4exp,
            &mut hi_state.recurrent,
            &backend,
        )
        .unwrap();
        let (hidden, _) = head.hc_head.mix(&res, hc, &backend).unwrap();
        let mut shard_logits = Tensor::zeros(vec![QE_VOCAB], DType::F32);
        head.output
            .forward_no_bias(
                &Qwen4ExpModel::last_column(&hidden).unwrap(),
                &mut shard_logits,
                &backend,
            )
            .unwrap();

        // The assembled single-node model, fresh.
        let mut ctx = model.create_context(Arc::new(CpuBackend::new()));
        let want = model.forward(&tokens, &mut ctx).unwrap();
        assert_eq!(
            whole_logits.as_f32().unwrap(),
            want.as_f32().unwrap(),
            "whole-range load + head must match the single-node logits"
        );
        assert_eq!(
            shard_logits.as_f32().unwrap(),
            want.as_f32().unwrap(),
            "two contiguous shards must match the single-node logits"
        );

        // A residual whose token axis disagrees with `tokens` is refused
        // before any state is touched, not read out of bounds.
        let err = qwen4exp_forward_range(
            &env,
            &all,
            &tokens,
            0,
            Tensor::zeros(vec![n_embd, hc, n + 1], DType::F32),
            &mut whole.qwen4exp,
            &mut whole.recurrent,
            &backend,
        )
        .unwrap_err();
        assert!(
            matches!(err, ModelError::TensorShapeMismatch { .. }),
            "a mis-shaped residual must be a shape error, got {err:?}"
        );

        // Reset forgets the sequence: no tokens, no live K/V cells, a zeroed
        // PLE conv history and zeroed recurrent state.
        whole.reset();
        assert!(whole.qwen4exp.ple_tokens.is_empty());
        assert!(whole.qwen4exp.caches.iter().flatten().all(|c| c.n_kv == 0));
        assert!(
            whole
                .qwen4exp
                .ple_history
                .iter()
                .flatten()
                .all(|h| h.as_slice().iter().all(|v| *v == 0.0))
        );
        for state in whole
            .recurrent
            .iter()
            .flat_map(|r| r.states.iter().flatten())
        {
            if let RecurrentLayerState::DeltaNet(d) = state {
                assert!(d.conv_state.iter().all(|v| *v == 0.0));
                assert!(d.ssm_state.iter().all(|v| *v == 0.0));
            }
        }
        // Re-running after reset must reproduce the single-node logits, so a
        // reset that left stale K/V or PLE history behind would fail here.
        let res = qwen4exp_forward_range(
            &env,
            &all,
            &tokens,
            0,
            widen(&emb, n_embd, hc, n),
            &mut whole.qwen4exp,
            &mut whole.recurrent,
            &backend,
        )
        .unwrap();
        let (hidden, _) = head.hc_head.mix(&res, hc, &backend).unwrap();
        let mut reset_logits = Tensor::zeros(vec![QE_VOCAB], DType::F32);
        head.output
            .forward_no_bias(
                &Qwen4ExpModel::last_column(&hidden).unwrap(),
                &mut reset_logits,
                &backend,
            )
            .unwrap();
        assert_eq!(
            reset_logits.as_f32().unwrap(),
            want.as_f32().unwrap(),
            "a reset sequence must reproduce the single-node logits"
        );
    }

    /// The synthetic `qwen4exp` GGUF loads through the real loader and the
    /// assembled model runs a real forward: logits of the right shape, finite
    /// and non-vacuous, stateful across calls, and resettable.
    #[test]
    fn qwen4exp_model_loads_and_forwards() {
        let (_dir, model) = load_qwen4exp_model(8, 1, 2);
        assert_eq!(model.layers().len(), 4);
        assert_eq!(model.hc_count(), QE_HC);
        assert!(model.ple_table().is_some());
        assert!(matches!(model.layers()[2].mixer, Qwen4ExpMixer::Gdn(_)));
        assert!(matches!(model.layers()[3].mixer, Qwen4ExpMixer::Attn(_)));
        // The fixture writes `layer_norm_rms_epsilon = 1e-5`, which the GDN
        // L2 norm must use — not the Qwen3Next default `1e-6`.
        if let Qwen4ExpMixer::Gdn(d) = &model.layers()[2].mixer {
            assert_eq!(model.config().norm_eps, 1e-5, "fixture epsilon");
            assert_eq!(
                d.config.norm_eps, 1e-5,
                "GDN L2 epsilon must come from the model, not the 1e-6 default"
            );
        }

        let mut ctx = model.create_context(Arc::new(CpuBackend::new()));
        assert!(ctx.recurrent_state.is_some(), "GDN layers need state");
        assert!(
            ctx.qwen4exp_state.is_none(),
            "state is built on first forward"
        );
        // Qwen4Exp never reads `ctx.kv_cache`; allocating the generic
        // `num_layers x num_kv_heads x max_seq_len x (k+v)` cache would be
        // ~100 GB at the real 48-layer / 262144-context geometry.
        assert_eq!(
            ctx.kv_cache.num_layers, 0,
            "Qwen4Exp must not allocate the unused generic KV cache"
        );
        assert!(ctx.kv_cache.k_cache.is_empty() && ctx.kv_cache.v_cache.is_empty());

        let logits = model.forward(&[1, 2, 3], &mut ctx).unwrap();
        assert_eq!(logits.shape(), vec![QE_VOCAB]);
        let l = logits.as_f32().unwrap();
        assert!(l.iter().all(|v| v.is_finite()), "logits must be finite");
        assert!(l.iter().any(|v| *v != 0.0), "logits must not be all zero");
        assert_eq!(ctx.position, 3);

        let l2 = model.forward(&[4, 5], &mut ctx).unwrap();
        assert!(l2.as_f32().unwrap().iter().all(|v| v.is_finite()));
        assert_eq!(ctx.position, 5);

        let h = model.hidden_states(&[6], &mut ctx).unwrap();
        assert_eq!(h.shape(), vec![QE_N_EMBD]);
        assert!(h.as_f32().unwrap().iter().all(|v| v.is_finite()));
        assert_eq!(ctx.position, 6);

        ctx.reset();
        assert!(ctx.qwen4exp_state.is_none());
        assert_eq!(ctx.position, 0);
        let l3 = model.forward(&[1, 2, 3], &mut ctx).unwrap();
        for (i, (&a, &b)) in l.iter().zip(l3.as_f32().unwrap().iter()).enumerate() {
            assert!(
                (a - b).abs() < 1e-5,
                "dim {i}: reset must reproduce ({a} vs {b})"
            );
        }
    }

    /// Regression for the embedding-lookup bug found by the layer-trace
    /// bisection: `run_impl` used to index the whole embedding table by
    /// sequence position, so any prompt with `tokens[t] != t` ran on the wrong
    /// token stream. The oracle gathers rows by token id (`build_inp_embd`),
    /// so `embed_tokens` must return row `tokens[t]` for position `t`.
    #[test]
    fn embed_tokens_gathers_rows_by_token_id_not_position() {
        let (_dir, model) = load_qwen4exp_model(8, 1, 2);
        let backend = CpuBackend::new();
        // Token ids deliberately different from their positions.
        let tokens = [5u32, 6, 7, 8];
        let gathered = model.embed_tokens(&tokens, &backend).unwrap();
        let n_embd = QE_N_EMBD;
        assert_eq!(
            gathered.len(),
            tokens.len() * n_embd,
            "embed_tokens must return one gathered row per token, not the whole table"
        );
        let table = model.token_embedding.as_f32().unwrap();
        for (t, &tok) in tokens.iter().enumerate() {
            let want = &table[tok as usize * n_embd..(tok as usize + 1) * n_embd];
            let got = &gathered[t * n_embd..(t + 1) * n_embd];
            assert_eq!(
                got, want,
                "position {t} must gather the row for token {tok}, not row {t}"
            );
        }
        assert_ne!(
            &gathered[..n_embd],
            &table[..n_embd],
            "token 5's embedding must not be table row 0"
        );
    }

    /// `config.vocab_size` comes from `qwen4exp.vocab_size` /
    /// `tokenizer.ggml.vocab_size` / the tokenizer-array length
    /// (`loader.rs`) and is never cross-checked against the `token_embd.weight`
    /// row count. A file whose metadata overstates the vocab therefore has
    /// tokens that pass the id check but index past the table; the gather must
    /// return an error, not panic on an out-of-bounds slice (matching
    /// `LlamaModel::embed_tokens`).
    #[test]
    fn embed_tokens_rejects_tokens_past_embedding_rows() {
        let (_dir, mut model) = load_qwen4exp_model(8, 1, 2);
        let backend = CpuBackend::new();
        // Inflate the metadata vocab past the table's `QE_VOCAB` rows without
        // growing the tensor, so token `QE_VOCAB` passes the id check while its
        // row starts exactly one row past the end.
        model.config.vocab_size = QE_VOCAB * 2;
        let err = model
            .embed_tokens(&[QE_VOCAB as u32], &backend)
            .expect_err("a token whose row is past the table must be an error, not a panic");
        assert!(
            matches!(err, ModelError::InvalidMetadata { .. }),
            "expected InvalidMetadata for an out-of-range embedding row, got {err:?}"
        );
    }

    /// `gather_token_embeddings` must dequantize a non-F32 table row-wise and
    /// return exactly the rows the whole-table dequant would. The row-wise
    /// path is what keeps the real Q4_K table (~2.5 GB) from being
    /// materialized in F32 on every forward.
    #[test]
    fn gather_token_embeddings_dequantizes_a_quantized_table_row_wise() {
        use crate::tensor::quant::quantize_q8_0;
        // 3 rows of width 32 (one Q8_0 block per row), each row a distinct
        // constant so a row-order bug is visible.
        let vocab = 3usize;
        let n_embd = 32usize;
        let mut bytes = Vec::new();
        for row in 0..vocab {
            let vals = [row as f32 + 1.0; 32];
            bytes.extend_from_slice(bytemuck::bytes_of(&quantize_q8_0(&vals)));
        }
        let table = Tensor::new(bytes, vec![n_embd, vocab], DType::Q8_0).unwrap();
        let backend = CpuBackend::new();

        // Whole-table dequant as the reference.
        let mut full = Tensor::zeros(vec![n_embd, vocab], DType::F32);
        backend.dequantize(&table, &mut full).unwrap();
        let full = full.as_f32().unwrap();

        // Gather rows 2 and 0, in that order.
        let got = gather_token_embeddings(&table, vocab, n_embd, &[2, 0], &backend).unwrap();
        let mut want = Vec::new();
        for &row in &[2usize, 0] {
            want.extend_from_slice(&full[row * n_embd..(row + 1) * n_embd]);
        }
        assert_eq!(
            got, want,
            "row-wise gather must match the whole-table dequant"
        );
        // Row 2 is all 3.0 and row 0 all 1.0: the order is not sorted.
        assert!((got[0] - 3.0).abs() < 1e-2 && (got[n_embd] - 1.0).abs() < 1e-2);
    }

    /// `gather_token_embeddings` derives its row stride from the caller's
    /// `n_embd`. A table whose own row width disagrees would otherwise gather
    /// a prefix of each row -- wrong logits with no error -- so the width must
    /// be cross-checked and reported as `InvalidMetadata`.
    #[test]
    fn gather_token_embeddings_rejects_table_width_mismatch() {
        let backend = CpuBackend::new();
        // Table rows are 8 wide; the caller claims 4.
        let table = Tensor::zeros(vec![8, 3], DType::F32);
        let err = gather_token_embeddings(&table, 3, 4, &[0], &backend).unwrap_err();
        assert!(
            matches!(err, ModelError::InvalidMetadata { .. }),
            "expected InvalidMetadata, got {err:?}"
        );
        assert!(
            err.to_string().contains("row width"),
            "the error must name the width mismatch: {err}"
        );

        // The matching width still gathers the full row.
        let got = gather_token_embeddings(&table, 3, 8, &[0], &backend).unwrap();
        assert_eq!(got.len(), 8);
    }

    /// Public `forward` entry points must reject empty input and an over-long
    /// sequence with a `ModelError` rather than panic.
    #[test]
    fn qwen4exp_forward_rejects_empty_and_over_long_inputs() {
        let (_dir, model) = load_qwen4exp_model(8, 1, 2);
        let mut ctx = model.create_context(Arc::new(CpuBackend::new()));
        let err = model.forward(&[], &mut ctx).unwrap_err();
        assert!(matches!(err, ModelError::ConfigError(_)), "empty: {err:?}");

        // Shrink the context so a 3-token forward overflows it.
        let (_dir2, mut model) = load_qwen4exp_model(8, 1, 2);
        model.config.max_seq_len = 2;
        let mut ctx = model.create_context(Arc::new(CpuBackend::new()));
        let err = model.forward(&[1, 2, 3], &mut ctx).unwrap_err();
        assert!(
            matches!(err, ModelError::ContextLengthExceeded { .. }),
            "over-long: {err:?}"
        );
    }

    /// The PLE table actually feeds the forward: changing only the table
    /// changes the logits, so a forward that silently skipped the PLE layer
    /// fails.
    #[test]
    fn qwen4exp_model_uses_the_ple_table() {
        let (_a, m0) = load_qwen4exp_model(8, 1, 2);
        let mut c0 = m0.create_context(Arc::new(CpuBackend::new()));
        let l0 = m0.forward(&[1, 2, 3], &mut c0).unwrap();

        let (_b, m1) = load_qwen4exp_model(8, 9999, 2);
        let mut c1 = m1.create_context(Arc::new(CpuBackend::new()));
        let l1 = m1.forward(&[1, 2, 3], &mut c1).unwrap();

        let a = l0.as_f32().unwrap();
        let b = l1.as_f32().unwrap();
        // A skipped PLE layer would leave the two models bit-identical (the
        // table is the only difference), so a nonzero diff proves the table
        // feeds the forward. The floor is a relative one: on this tiny fixture
        // the PLE path attenuates to ~1e-6 of the logit scale, so an absolute
        // 1e-7 could pass on rounding alone. Compare against the logits' own
        // magnitude instead.
        let max_diff = a
            .iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        let scale = a.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        assert!(
            max_diff > 1e-7 && max_diff / scale.max(f32::MIN_POSITIVE) > 1e-8,
            "a different PLE table must change the logits (max diff {max_diff}, scale {scale})"
        );
    }

    /// The shared build-geometry check must run on the distributed entry
    /// points too, not only the single-node build: `build_qwen4exp_head`
    /// (the coordinator) and `Qwen4ExpEnvParts::from_source` (a shard) used to
    /// load without cross-checking `hyper_connection.low_rank` /
    /// `embedding_length_per_layer_input` against the weights they describe.
    #[test]
    fn qwen4exp_distributed_entry_points_validate_build_geometry() {
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("qwen4exp-geometry.gguf");
        write_qwen4exp_model_gguf(&path, 8, 1, 2);
        let loader = ModelLoader::load(&path).unwrap();

        // Shard env: a `ple_head_dim` that disagrees with the table's width.
        let mut cfg = loader.config().clone();
        cfg.qwen4exp.as_mut().unwrap().ple_head_dim += 1;
        // `Qwen4ExpEnvParts` is not `Debug`, so match rather than `unwrap_err`.
        let err = match Qwen4ExpEnvParts::from_source(&loader, &cfg) {
            Ok(_) => panic!("the shard env must cross-check ple_head_dim"),
            Err(e) => e,
        };
        assert!(
            err.to_string().contains("embedding_length_per_layer_input"),
            "the shard env must cross-check ple_head_dim, got: {err}"
        );

        // Coordinator head: an `hc_low_rank` that disagrees with the loaded
        // head mixer's down projection.
        let mut cfg = loader.config().clone();
        cfg.qwen4exp.as_mut().unwrap().hc_low_rank += 1;
        let err = build_qwen4exp_head(&loader, &cfg).unwrap_err();
        assert!(
            err.to_string().contains("hyper_connection.low_rank"),
            "the head builder must cross-check hc_low_rank, got: {err}"
        );
    }

    /// A failed forward leaves the QSA/PLE caches and DeltaNet recurrence
    /// mutated while `ple_tokens` is only committed at the end, so retrying at
    /// the reported position would re-apply those updates. The bundle records
    /// the failure and refuses until a rebuild at position 0, mirroring
    /// `GpuSequenceCache`'s poison bit; `reset` clears it because it zeroes the
    /// state.
    #[test]
    fn qwen4exp_sequence_state_poison_refuses_until_rebuilt() {
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("qwen4exp-poison.gguf");
        write_qwen4exp_model_gguf(&path, 8, 1, 2);
        let loader = ModelLoader::load(&path).unwrap();
        let config = loader.config().clone();
        let model = build_qwen4exp_model(&loader).unwrap();
        let layers = load_qwen4exp_layers_in(&loader, 0..4, &config).unwrap();
        let hc = model.hc_count();
        let ngram = model.ple_geometry.ngram_size;
        let kernel = config.qwen4exp.as_ref().unwrap().ple_conv_kernel;

        let mut state =
            Qwen4ExpSequenceState::for_layers(&layers, &config, hc, kernel, ngram).unwrap();
        assert!(!state.is_poisoned(), "a fresh bundle must be usable");

        state.poison();
        assert!(
            state.is_poisoned(),
            "poisoning is not consumed by being observed"
        );

        // Only a rebuild at position 0 recovers, exactly as `admit` rebuilds.
        let fresh = Qwen4ExpSequenceState::for_layers(&layers, &config, hc, kernel, ngram).unwrap();
        assert!(!fresh.is_poisoned());

        // A reset zeroes the state, so it is as good as a fresh bundle.
        state.reset();
        assert!(
            !state.is_poisoned(),
            "reset must clear the poison it zeroed"
        );
    }

    /// `Qwen4ExpState::for_layers` and `Qwen4ExpSequenceState::for_layers`
    /// are public entry points that take `ple_conv_kernel` from the caller and
    /// size the PLE conv history as `(ple_conv_kernel - 1) * ngram_size`. The
    /// loader guards the real checkpoint, but the exported API did not: a PLE
    /// layer with `ple_conv_kernel == 0` underflowed (debug panic / release
    /// wrap into a huge allocation). Reject it as a config error instead.
    #[test]
    fn qwen4exp_state_rejects_sub_two_ple_conv_kernel() {
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("qwen4exp-kernel.gguf");
        write_qwen4exp_model_gguf(&path, 8, 1, 2);
        let loader = ModelLoader::load(&path).unwrap();
        let config = loader.config().clone();
        let model = build_qwen4exp_model(&loader).unwrap();
        let layers = load_qwen4exp_layers_in(&loader, 0..4, &config).unwrap();
        assert!(
            layers.iter().any(|l| l.ple.is_some()),
            "the fixture must have a PLE layer to exercise the guard"
        );
        let hc = model.hc_count();
        let ngram = model.ple_geometry.ngram_size;
        let kernel = config.qwen4exp.as_ref().unwrap().ple_conv_kernel;

        for bad in [0usize, 1] {
            let err = Qwen4ExpState::for_layers(&layers, &config, hc, bad, ngram).unwrap_err();
            assert!(
                matches!(err, ModelError::ConfigError(_)),
                "ple_conv_kernel {bad}: expected ConfigError, got {err:?}"
            );
            let err =
                Qwen4ExpSequenceState::for_layers(&layers, &config, hc, bad, ngram).unwrap_err();
            assert!(
                matches!(err, ModelError::ConfigError(_)),
                "sequence ple_conv_kernel {bad}: expected ConfigError, got {err:?}"
            );
        }
        // The boundary still builds: the configured kernel is a valid history.
        Qwen4ExpState::for_layers(&layers, &config, hc, kernel, ngram)
            .expect("the configured kernel must still build");
    }

    /// qwen4exp is always MoE, but the shared classifier reads the expert mesh
    /// with `unwrap_or(0)`. `load_moe_layer` divides `intermediate_size` by
    /// `expert_used_count` when the expert width is absent and the router
    /// slices `[..expert_used_count]`, so each malformed mesh must be a named
    /// `InvalidMetadata` at load, not a division-by-zero or slice panic.
    #[test]
    fn qwen4exp_rejects_malformed_expert_mesh() {
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("qwen4exp-mesh.gguf");
        write_qwen4exp_model_gguf(&path, 8, 1, 2);
        let loader = ModelLoader::load(&path).unwrap();
        let base = loader.config().clone();
        let n_layers = base.num_layers;

        type Mutator = fn(&mut ModelConfig);
        let cases: [(&str, Mutator); 4] = [
            ("expert_count", |c: &mut ModelConfig| c.num_experts = 0),
            ("expert_used_count", |c: &mut ModelConfig| {
                c.num_experts_per_token = 0;
                // Also drop the expert width so the absent-width fallback
                // would divide by zero without the guard.
                c.expert_intermediate_size = 0;
            }),
            ("expert_used_count", |c: &mut ModelConfig| {
                c.num_experts_per_token = c.num_experts + 1
            }),
            ("expert_feed_forward_length", |c: &mut ModelConfig| {
                c.expert_intermediate_size = 0
            }),
        ];
        for (key, mutate) in cases {
            let mut cfg = base.clone();
            mutate(&mut cfg);
            let err = load_qwen4exp_layers_in(&loader, 0..n_layers, &cfg)
                .expect_err("a malformed expert mesh must be rejected at load");
            match err {
                ModelError::InvalidMetadata { key: k, .. } => {
                    assert!(k.ends_with(key), "expected key ending in {key}, got {k}");
                }
                other => panic!("{key}: expected InvalidMetadata, got {other:?}"),
            }
        }
    }

    /// `ple.conv_kernel == 1` sizes `Qwen4ExpState`'s PLE history depth as
    /// `conv_kernel - 1 == 0` while the loaded conv still has taps, so the
    /// checkpoint would load and then fail at forward. The parser must reject
    /// it, mirroring the GDN `ssm.conv_kernel < 2` guard.
    #[test]
    fn qwen4exp_parse_rejects_ple_conv_kernel_below_two() {
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("qwen4exp-ple-kernel.gguf");
        write_qwen4exp_model_gguf_with_geometry_override(&path, GeometryOverride::PleConvKernel(1));
        // `ModelLoader` is not `Debug`, so `unwrap_err` is unavailable.
        let err = match ModelLoader::load(&path) {
            Ok(_) => panic!("ple.conv_kernel 1 must be rejected at parse"),
            Err(err) => err,
        };
        match err {
            ModelError::InvalidMetadata { key, .. } => {
                assert!(key.ends_with("ple.conv_kernel"), "got key {key}");
            }
            other => panic!("expected InvalidMetadata, got {other:?}"),
        }
    }

    /// The forward threads `expert_weights_scale` into its MoE; this CPU forward
    /// does not model it. A file that
    /// sets it to something other than 1.0 must be refused at every load entry
    /// point — the single-node build, the coordinator's head builder and the
    /// shard's range loader — never silently run with unscaled routed experts.
    #[test]
    fn qwen4exp_rejects_non_unit_expert_weights_scale() {
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("qwen4exp-scale.gguf");
        write_qwen4exp_model_gguf_with_scale(&path, 8, 1, 2, Some(2.5));
        let loader = ModelLoader::load(&path).unwrap();
        assert_eq!(
            loader
                .config()
                .qwen4exp
                .as_ref()
                .unwrap()
                .expert_weights_scale,
            2.5,
            "the key must be parsed, not ignored"
        );
        let cfg = loader.config().clone();
        let errs = [
            ("build", build_qwen4exp_model(&loader).unwrap_err()),
            ("head", build_qwen4exp_head(&loader, &cfg).unwrap_err()),
            (
                "layer range",
                load_qwen4exp_layers_in(&loader, 0..cfg.num_layers, &cfg).unwrap_err(),
            ),
        ];
        for (what, err) in errs {
            let msg = err.to_string();
            assert!(msg.contains("expert_weights_scale"), "{what}: {msg}");
            assert!(msg.contains("2.5"), "{what}: {msg}");
        }
    }

    /// An absent `expert_weights_scale` defaults to 1.0, which the
    /// forward models exactly; it must build and run.
    #[test]
    fn qwen4exp_absent_expert_weights_scale_defaults_to_one() {
        let (_dir, model) = load_qwen4exp_model(8, 1, 2);
        assert_eq!(
            model
                .config()
                .qwen4exp
                .as_ref()
                .unwrap()
                .expert_weights_scale,
            1.0
        );
    }

    /// `PleTable::gather` only errors at runtime; the model must reject a
    /// table with fewer rows than the head ranges address at load.
    #[test]
    fn qwen4exp_model_rejects_a_short_ple_table() {
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("qwen4exp-short.gguf");
        write_qwen4exp_model_gguf(&path, 4, 1, 2);
        let loader = ModelLoader::load(&path).unwrap();
        let err = build_qwen4exp_model(&loader).unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("per_layer_token_embd"), "{msg}");
        assert!(msg.contains("too few"), "{msg}");
        assert!(msg.contains("8"), "must name the required rows: {msg}");
    }

    /// Each build-time geometry cross-check must reject a fixture whose
    /// metadata disagrees with its own tensors. `ple.conv_kernel`,
    /// `hyper_connection.low_rank` and `embedding_length_per_layer_input` are
    /// recorded but never size an allocation, so without these checks a
    /// malformed checkpoint would build and misbehave at forward time.
    #[test]
    fn qwen4exp_build_rejects_metadata_tensor_geometry_mismatch() {
        let cases = [
            (
                GeometryOverride::PleConvKernel(3),
                "ple.conv_kernel",
                "kernel 3",
            ),
            (
                GeometryOverride::HcLowRank(QE_HC_LR + 1),
                "hyper_connection.low_rank",
                "disagrees",
            ),
            (
                GeometryOverride::PleRowWidth(QE_PLE_ROWDIM + 1),
                "embedding_length_per_layer_input",
                "row width",
            ),
        ];
        for (geometry, needle, needle2) in cases {
            let dir = tempfile::TempDir::new().unwrap();
            let path = dir.path().join("qwen4exp-geometry.gguf");
            write_qwen4exp_model_gguf_with_geometry_override(&path, geometry);
            let loader = ModelLoader::load(&path).unwrap();
            let err = build_qwen4exp_model(&loader)
                .err()
                .unwrap_or_else(|| panic!("{geometry:?} must fail the build cross-check"));
            let msg = err.to_string();
            assert!(msg.contains(needle), "{geometry:?}: {msg}");
            assert!(msg.contains(needle2), "{geometry:?}: {msg}");
        }
    }

    /// A compress ratio of 0 makes the attention layer dense: no indexer, no
    /// indexer scratch. The forward must still work, so a mixer that
    /// unconditionally required a scratch would fail here.
    #[test]
    fn qwen4exp_dense_attention_layer_forwards() {
        let (_dir, model) = load_qwen4exp_model(8, 1, 0);
        match &model.layers()[3].mixer {
            Qwen4ExpMixer::Attn(a) => assert!(a.indexer.is_none(), "ratio 0 is dense"),
            _ => panic!("layer 3 must be full attention"),
        }
        let mut ctx = model.create_context(Arc::new(CpuBackend::new()));
        let logits = model.forward(&[1, 2, 3], &mut ctx).unwrap();
        assert_eq!(logits.shape(), vec![QE_VOCAB]);
        assert!(logits.as_f32().unwrap().iter().all(|v| v.is_finite()));
    }

    /// An all-attention qwen4exp schedule has no `RecurrentConfig`, but it
    /// still owns its attention state and never reads `ctx.kv_cache`.
    /// `create_context` must therefore skip the generic KV allocation on that
    /// arm too, not just when a recurrent config is present. The tiny fixture
    /// is a hybrid schedule, so the all-attention arm is forced by clearing the
    /// field directly.
    #[test]
    fn qwen4exp_all_attention_context_allocates_no_kv() {
        let (_dir, mut model) = load_qwen4exp_model(8, 1, 0);
        model.recurrent_config = None;
        let ctx = model.create_context(Arc::new(CpuBackend::new()));
        assert_eq!(ctx.kv_cache.num_layers, 0);
        assert!(
            ctx.kv_cache.k_cache.is_empty() && ctx.kv_cache.v_cache.is_empty(),
            "an all-attention schedule must not allocate the generic KV cache"
        );
        assert!(ctx.recurrent_state.is_none());
    }

    /// `Qwen4ExpAttention::forward` is the oracle's
    /// `attend -> sigmoid(gate) -> wo` composition. Two tokens' K/V are
    /// written and the second token attends both; the expected output is
    /// computed by hand, so applying the gate before attention, dropping the
    /// gate, or dropping `wo` all fail.
    #[test]
    fn qwen4exp_attention_applies_sigmoid_gate_then_wo() {
        let backend = default_backend();
        let c = 2.0f32;
        // n_embd = 2, 1 head, head_dim = 4, rope on the leading 2 dims which
        // stay zero, so the rotation is a no-op and the score is exact.
        // hidden0 = [1, 0] -> q dim2 = 1; hidden1 = [0, 1] -> q dim2 = 1,
        // gate dim2 = c. Weights are laid out GGUF column-major (W(i, j) at
        // i + j*in), the order `vec_mat` reads.
        let at = |i: usize, j: usize, in_f: usize| i + j * in_f;
        let mut wq = vec![0.0f32; 16];
        wq[at(0, 2, 2)] = 1.0; // W(0, q dim2)
        wq[at(1, 2, 2)] = 1.0; // W(1, q dim2)
        wq[at(1, 6, 2)] = c; // W(1, gate dim2)
        let wq = linear(&wq, 2, 8, None);
        // cell0 k/v = dim2 (W(0,2)), cell1 k/v = dim3 (W(1,3)).
        let mut wkv = vec![0.0f32; 8];
        wkv[at(0, 2, 2)] = 1.0;
        wkv[at(1, 3, 2)] = 1.0;
        let wk = linear(&wkv, 2, 4, None);
        let wv = linear(&wkv, 2, 4, None);
        // wo reads dims 2 and 3 into the 2 outputs: W(2,0), W(3,1).
        let mut wo_w = vec![0.0f32; 8];
        wo_w[at(2, 0, 4)] = 1.0;
        wo_w[at(3, 1, 4)] = 1.0;
        let wo = linear(&wo_w, 4, 2, None);
        let attn = Qwen4ExpAttention::new(
            wq,
            wk,
            wv,
            wo,
            rms(&[1.0; 4], 0.0),
            rms(&[1.0; 4], 0.0),
            None,
            1,
            1,
            4,
            2,
            2,
        )
        .unwrap();

        let inv = build_standard_inv_freq(2, 10_000.0, 1.0);
        let mut cache = Qwen4ExpCache::new(1, 4, 4, 1, 4).unwrap();
        let mut scratch = QsaScratch::new(1, 1, 1);
        attn.forward(
            &t(&[1.0, 0.0], &[2]),
            0,
            &mut cache,
            Some(&mut scratch),
            &inv,
            backend.as_ref(),
        )
        .unwrap();
        let out = attn
            .forward(
                &t(&[0.0, 1.0], &[2]),
                1,
                &mut cache,
                Some(&mut scratch),
                &inv,
                backend.as_ref(),
            )
            .unwrap();

        // q = [0,0,2,0], k0 = [0,0,2,0] (dot 4), k1 = [0,0,0,2] (dot 0),
        // scale = 1/sqrt(4) = 0.5 -> scores [2, 0]. softmax = [e^2, 1]/sum.
        let a = 2.0f32.exp();
        let w0 = a / (a + 1.0);
        let w1 = 1.0 / (a + 1.0);
        let sig = 1.0 / (1.0 + (-c).exp());
        let expected = [w0 * sig, w1 * 0.5];
        let got = out.as_f32().unwrap();
        assert!(
            (got[0] - expected[0]).abs() < 1e-5 && (got[1] - expected[1]).abs() < 1e-5,
            "sigmoid(gate)+wo mismatch: got {got:?}, expected {expected:?}"
        );
    }

    /// `Qwen4ExpAttn::new` cross-checks the indexer projections' *outputs*, but
    /// only the mixer knows `n_embd`. A wrong-input-width indexer must be
    /// refused at load, not on the first token, and each projection's check is
    /// independently load-bearing: the q_proj arm trips first whenever both
    /// widths are wrong, so the k_proj arm needs its own case.
    #[test]
    fn qwen4exp_attention_rejects_indexer_with_wrong_input_width() {
        // The indexer only validates its outputs, so both input widths are free
        // to be wrong here. Its `index_n_heads * index_head_dim = 2` output
        // keeps `Qwen4ExpAttn::new` happy.
        fn indexer_with_inputs(q_in: usize, k_in: usize) -> Qwen4ExpAttn {
            Qwen4ExpAttn::new(
                linear(&vec![0.0; q_in * 2], q_in, 2, None),
                linear(&vec![0.0; k_in * 2], k_in, 2, None),
                rms(&[1.0; 2], 0.0),
                rms(&[1.0; 2], 0.0),
                1,
                2,
                1,
                1,
                0,
                10_000.0,
                1.0,
                false,
            )
            .unwrap()
        }
        // Mixer geometry: `n_embd = 4`, 2 query heads of dim 2 (q_out 8), one
        // KV head of dim 2.
        fn mixer(indexer: Qwen4ExpAttn) -> ModelResult<Qwen4ExpAttention> {
            Qwen4ExpAttention::new(
                linear(&[0.0; 32], 4, 8, None),
                linear(&[0.0; 8], 4, 2, None),
                linear(&[0.0; 8], 4, 2, None),
                linear(&[0.0; 16], 4, 4, None),
                rms(&[1.0; 2], 0.0),
                rms(&[1.0; 2], 0.0),
                Some(indexer),
                2,
                1,
                2,
                4,
                2,
            )
        }

        // Both projections read width 8: the q_proj check trips first.
        let err = mixer(indexer_with_inputs(8, 8)).unwrap_err();
        assert!(
            matches!(&err, ModelError::TensorShapeMismatch { name, .. } if name == "indexer.q_proj"),
            "a wrong-input-width indexer q_proj must be refused, got {err:?}"
        );

        // q_proj reads `n_embd` but k_proj does not: without the k_proj check
        // this constructs and only fails on the first token.
        let err = mixer(indexer_with_inputs(4, 8)).unwrap_err();
        assert!(
            matches!(&err, ModelError::TensorShapeMismatch { name, .. } if name == "indexer.k_proj"),
            "a wrong-input-width indexer k_proj must be refused, got {err:?}"
        );
    }

    /// The main attention uses plain NeoX RoPE: the standard full-dim
    /// frequency schedule with split-half pairing. M-RoPE uses the same
    /// `theta_scale = base^(-2/n_dims)` for every axis and only reads a
    /// different *position* per section, so for a 1-D text position stream it
    /// is bit-identical to NeoX; the indexer reuses the same schedule for its
    /// first `n_dims` dims. Interleaved pairing and a per-section frequency
    /// reset both fail here.
    #[test]
    fn qwen4exp_attention_rope_is_standard_neox() {
        let inv = build_standard_inv_freq(4, 10_000.0, 1.0);
        // inv[0] is `1/base^0/freq_scale == 1` for every base and scale, so on
        // its own it is a construction sanity check, not a schedule check. The
        // non-unit `freq_scale` below gives it real content.
        assert!((inv[0] - 1.0).abs() < 1e-6, "inv[0] = {}", inv[0]);
        assert!(
            (inv[1] - 1.0 / 100.0).abs() < 1e-6,
            "inv[1] = {} (standard base^-2/4)",
            inv[1]
        );
        // A linear `freq_scale` divides every frequency, including the first.
        let scaled = build_standard_inv_freq(4, 10_000.0, 2.0);
        assert!(
            (scaled[0] - 0.5).abs() < 1e-6 && (scaled[1] - 1.0 / 200.0).abs() < 1e-6,
            "freq_scale must divide every frequency: {scaled:?}"
        );

        let mut data = vec![1.0f32, 0.0, 0.0, 1.0];
        rope_leading_neox(&mut data, 1, 4, 4, 1, &inv).unwrap();
        let c1 = 1.0f32.cos();
        let s1 = 1.0f32.sin();
        let c01 = 0.01f32.cos();
        let s01 = 0.01f32.sin();
        // NeoX pairs (0,2) and (1,3): (1,0) by theta=1, (0,1) by theta=0.01.
        let expected = [c1, -s01, s1, c01];
        for (i, (got, want)) in data.iter().zip(expected.iter()).enumerate() {
            assert!(
                (got - want).abs() < 1e-6,
                "dim {i}: got {got}, want {want} (NeoX split-half)"
            );
        }
    }

    /// The assembled forward's RoPE table is the standard schedule, pinned at
    /// the call site: a regression that reintroduced a per-section table
    /// (`[1, 1, ...]` for this 4-dim geometry) fails here, not only at the
    /// committed-oracle parity test. The table is what `run` hands every
    /// attention layer.
    #[test]
    fn qwen4exp_model_attention_uses_the_standard_rope_schedule() {
        let (_dir, model) = load_qwen4exp_model(8, 1, 2);
        let inv = model.attention_inv_freq();
        let expected = build_standard_inv_freq(QE_HEAD_DIM, 10_000.0, 1.0);
        assert_eq!(inv, expected, "the forward must use the standard schedule");
        // Under a per-section reset with sections [1, 1, 1, 1] this pair would
        // carry frequency 1, not base^-0.5.
        assert!(
            (inv[1] - 10_000.0f32.powf(-0.5)).abs() < 1e-9,
            "inv[1] = {} (standard base^-2/4)",
            inv[1]
        );
    }

    /// Format an `f32` like C's `printf("%.9g", v)`: at most 9 significant
    /// digits, fixed notation when the decimal exponent is in `[-4, 9)` and
    /// scientific otherwise, trailing zeros trimmed. Rust's `std` has no `%g`,
    /// and the oracle harness dumps with `%.9g`, so this keeps the two trace
    /// dumps text-diffable as well as numerically comparable.
    fn fmt_g9(v: f32) -> String {
        fn trim(s: String) -> String {
            if !s.contains('.') {
                return s;
            }
            s.trim_end_matches('0').trim_end_matches('.').to_string()
        }
        if v == 0.0 {
            return if v.is_sign_negative() { "-0" } else { "0" }.to_string();
        }
        if !v.is_finite() {
            return format!("{v}");
        }
        let sci = format!("{v:e}");
        let (_, exp) = sci.split_once('e').expect("scientific form");
        let exp: i32 = exp.parse().expect("exponent");
        const PREC: i32 = 9;
        if (-4..PREC).contains(&exp) {
            let decimals = (PREC - 1 - exp).max(0) as usize;
            trim(format!("{v:.decimals$}"))
        } else {
            let s = format!("{v:.8e}");
            let (m, e) = s.split_once('e').expect("scientific form");
            let m = trim(m.to_string());
            let e: i32 = e.parse().expect("exponent");
            format!("{m}e{}{:02}", if e < 0 { '-' } else { '+' }, e.abs())
        }
    }

    #[test]
    fn fmt_g9_matches_c_percent_g() {
        // Spot values whose `%.9g` rendering is unambiguous.
        assert_eq!(fmt_g9(0.0), "0");
        assert_eq!(fmt_g9(1.0), "1");
        assert_eq!(fmt_g9(0.5), "0.5");
        // 1e-4 is below the `%g` fixed threshold, and 1/1024 is exact.
        assert_eq!(fmt_g9(9.765625e-4), "0.0009765625");
        // 1e-5f32 is 9.99999975e-6; `%.9g` prints all nine significant digits
        // and falls back to scientific, so this is not "1e-05".
        assert_eq!(fmt_g9(1.0e-5), "9.99999975e-06");
        assert_eq!(fmt_g9(1.5e8), "150000000");
        assert_eq!(fmt_g9(1.5e9), "1.5e+09");
        assert_eq!(fmt_g9(-9.765625e-4), "-0.0009765625");
    }

    /// Oracle-trace harness (not an assertion): dumps the per-layer hidden
    /// states of the `qwen4exp` CPU forward for every committed probe so they
    /// can be diffed against the reference oracle's `cb(...)` dump.
    ///
    /// One CSV per probe at `$QWEN4EXP_TRACE_OUT`
    /// (default `/tmp/opencode/rust-trace`), named `probe_<tokens>.csv` with
    /// the prompt's token ids joined by `_`. Header and rows:
    ///
    /// ```text
    /// name,layer,index,value,phase,seq
    /// ```
    ///
    /// Columns: `name` is the oracle capture name (`hc_norm`, `hc_gate`,
    /// `hc_mixed`, `hc_inject`, `hc_combine`, `linear_attn_out`/`attn_output`,
    /// `ffn_out`, `result_norm`); `layer` is the layer index (`-1` for
    /// `result_norm`); `index` is the element's flat index in the oracle
    /// tensor's column-major order (dim 0 fastest), directly comparable
    /// to the oracle's own element index; `value` is `%.9g` via [`fmt_g9`];
    /// `phase` is `mix_attn`/`mix_ffn`/`mixer`/`combine_attn`/`combine_ffn`/
    /// `head` and disambiguates the oracle's two `hc_mix` captures per layer;
    /// `seq` is the per-probe capture order (0-based), matching the oracle's
    /// `cb` call order layer by layer.
    #[test]
    #[ignore = "writes oracle-trace files under /tmp; run explicitly"]
    fn dump_qwen4exp_trace_for_oracle() {
        use std::fmt::Write as _;
        let ref_dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/qwen4exp");
        let manifest = std::fs::read_to_string(format!("{ref_dir}/manifest.txt"))
            .expect("read the committed probe manifest");
        let out_dir = std::env::var("QWEN4EXP_TRACE_OUT")
            .unwrap_or_else(|_| "/tmp/opencode/rust-trace".to_string());
        std::fs::create_dir_all(&out_dir).expect("create the trace output dir");

        let (_fixture, model) = load_qwen4exp_model(8, 1, 2);
        for line in manifest.lines().filter(|l| !l.trim().is_empty()) {
            // Per-probe capture order, matching a per-probe oracle dump.
            let mut seq = 0usize;
            let prompt: Vec<u32> = line
                .split_whitespace()
                .next()
                .expect("prompt column")
                .split(',')
                .map(|t| t.parse::<u32>().expect("prompt token id"))
                .collect();
            let mut ctx = model.create_context(Arc::new(CpuBackend::new()));
            let (_hidden, trace) = model
                .run_with_trace(&prompt, &mut ctx)
                .expect("trace forward must run");
            // The trace must be in the oracle's per-layer order: 12 captures
            // per layer (4 per hc_mix, the mixer, an `hc_combine` after each, and `ffn_out`)
            // plus the head norm.
            let names: Vec<&str> = trace.iter().map(|e| e.name).collect();
            assert_eq!(
                names.len(),
                4 * 12 + 1,
                "prompt {prompt:?}: unexpected capture count {names:?}"
            );
            assert_eq!(
                &names[0..4],
                ["hc_norm", "hc_gate", "hc_mixed", "hc_inject"]
            );
            assert_eq!(names[4], "linear_attn_out", "layer 0 is a GDN layer");
            assert_eq!(names[5], "hc_combine");
            assert_eq!(
                &names[6..10],
                ["hc_norm", "hc_gate", "hc_mixed", "hc_inject"]
            );
            assert_eq!(names[10], "ffn_out");
            assert_eq!(names[11], "hc_combine");
            assert_eq!(*names.last().unwrap(), "result_norm");

            let mut body = String::from("name,layer,index,value,phase,seq\n");
            for entry in &trace {
                for (i, v) in entry.data.iter().enumerate() {
                    writeln!(
                        body,
                        "{},{},{},{},{},{}",
                        entry.name,
                        entry.layer,
                        i,
                        fmt_g9(*v),
                        entry.phase,
                        seq
                    )
                    .expect("write to a String");
                    seq += 1;
                }
            }
            let name = format!(
                "{out_dir}/probe_{}.csv",
                prompt
                    .iter()
                    .map(|t| t.to_string())
                    .collect::<Vec<_>>()
                    .join("_")
            );
            std::fs::write(&name, body).expect("write the probe trace");
            eprintln!("wrote {name}");
        }
    }

    /// QSA selection oracle capture (not an assertion): dumps the layer-3
    /// indexer block scores, the per-cell expanded scores, and the selected
    /// cells for the `[0..11]` probe, so they can be diffed against the
    /// reference `indexer_score` / `indexer_score_tokens` / `indexer_top_k`
    /// tensors. Writes to `$QWEN4EXP_QSA_OUT` (default
    /// `/tmp/opencode/qsa-diag/rust`).
    #[test]
    #[ignore = "writes oracle-trace files under /tmp; run explicitly"]
    fn dump_qwen4exp_qsa_selection_for_oracle() {
        use std::fmt::Write as _;
        let out_dir = std::env::var("QWEN4EXP_QSA_OUT")
            .unwrap_or_else(|_| "/tmp/opencode/qsa-diag/rust".to_string());
        std::fs::create_dir_all(&out_dir).expect("create the qsa output dir");

        let prompt: Vec<u32> = (0..12).collect();
        let (_dir, model) = load_qwen4exp_model(8, 1, 2);
        let mut ctx = model.create_context(Arc::new(CpuBackend::new()));
        let (_hidden, mut records) =
            with_qsa_selection_trace(|| model.run(&prompt, &mut ctx).expect("forward"));
        // Positions whose cache is at or below the budget take the dense
        // fast path and are not captured; the rest do a real selection. The
        // capture order is position order for the single QSA layer, so the
        // one-selection-per-position check runs *before* the sort (sorting
        // first would make a sorted-order assert tautological).
        assert!(!records.is_empty(), "the QSA selection must be captured");
        assert!(
            records.windows(2).all(|w| w[0].position < w[1].position),
            "exactly one selection per position, in capture order"
        );
        records.sort_by_key(|r| r.position);

        let mut body = String::from("position,n_kv,width,kind,index,value\n");
        for r in &records {
            for (b, v) in r.block_scores.iter().enumerate() {
                writeln!(
                    body,
                    "{},{},{},block,{},{}",
                    r.position,
                    r.n_kv,
                    r.width,
                    b,
                    fmt_g9(*v)
                )
                .expect("write to a String");
            }
            for (i, v) in r.expanded.iter().enumerate() {
                writeln!(
                    body,
                    "{},{},{},expanded,{},{}",
                    r.position,
                    r.n_kv,
                    r.width,
                    i,
                    fmt_g9(*v)
                )
                .expect("write to a String");
            }
            for (i, c) in r.cells.iter().enumerate() {
                writeln!(
                    body,
                    "{},{},{},cell,{},{}",
                    r.position, r.n_kv, r.width, i, c
                )
                .expect("write to a String");
            }
        }
        let name = format!("{out_dir}/qsa_selection.csv");
        std::fs::write(&name, body).expect("write the qsa selection trace");
        eprintln!("wrote {name}");
    }

    /// Runs the `[0..11]` probe with the **oracle's** layer-3 QSA selection
    /// forced in (its tie-break on the tied boundary block) and dumps the full
    /// trace in the oracle CSV shape. If the layer-3 divergence
    /// collapses to f32 noise, the selection tie is the entire cause. Writes
    /// to `$QWEN4EXP_QSA_OUT` (default `/tmp/opencode/qsa-diag/rust`).
    #[test]
    #[ignore = "writes oracle-trace files under /tmp; run explicitly"]
    fn dump_qwen4exp_trace_with_oracle_qsa_selection() {
        use std::collections::HashMap;
        use std::fmt::Write as _;
        let out_dir = std::env::var("QWEN4EXP_QSA_OUT")
            .unwrap_or_else(|_| "/tmp/opencode/qsa-diag/rust".to_string());
        std::fs::create_dir_all(&out_dir).expect("create the qsa output dir");

        // The oracle's `indexer_top_k` rows from
        // `tests/fixtures/qwen4exp/trace/probe_0_1_2_..._11.trace.csv`, sorted
        // ascending. Positions <= the budget take the dense path, so only
        // these need an override.
        let oracle_cells: [(usize, &[u32]); 7] = [
            (5, &[0, 1, 3, 4, 5]),
            (6, &[0, 1, 4, 5, 6]),
            (7, &[0, 1, 3, 6, 7]),
            (8, &[0, 1, 2, 3, 8]),
            (9, &[2, 3, 5, 8, 9]),
            (10, &[2, 3, 4, 5, 10]),
            (11, &[4, 5, 7, 10, 11]),
        ];
        let by_pos: HashMap<usize, Vec<u32>> =
            oracle_cells.iter().map(|(p, c)| (*p, c.to_vec())).collect();

        let prompt: Vec<u32> = (0..12).collect();
        let (_dir, model) = load_qwen4exp_model(8, 1, 2);
        let mut ctx = model.create_context(Arc::new(CpuBackend::new()));
        let (_hidden, trace) = with_qsa_cell_override(by_pos, || {
            model
                .run_with_trace(&prompt, &mut ctx)
                .expect("trace forward must run")
        });

        let mut seq = 0usize;
        let mut body = String::from("name,layer,index,value,phase,seq\n");
        for entry in &trace {
            for (i, v) in entry.data.iter().enumerate() {
                writeln!(
                    body,
                    "{},{},{},{},{},{}",
                    entry.name,
                    entry.layer,
                    i,
                    fmt_g9(*v),
                    entry.phase,
                    seq
                )
                .expect("write to a String");
                seq += 1;
            }
        }
        let name = format!("{out_dir}/probe_0_11_oracle_cells.csv");
        std::fs::write(&name, body).expect("write the override trace");
        eprintln!("wrote {name}");
    }

    /// Layer-3 attention-intermediate oracle capture (not an assertion):
    /// dumps the `[0..11]` probe's per-token `Qcur`/`Kcur`/`Vcur`/`gate` and
    /// the pre-gate / gated / projected attention output in the order the
    /// Rust forward computes them, for diffing against the reference
    /// `Qcur`/`Kcur`/`Vcur`/`attn_pregate`/`attn_gated`/`attn_output`. Writes
    /// to `$QWEN4EXP_QSA_OUT` (default `/tmp/opencode/qsa-diag/rust`).
    #[test]
    #[ignore = "writes oracle-trace files under /tmp; run explicitly"]
    fn dump_qwen4exp_attn_intermediates_for_oracle() {
        use std::fmt::Write as _;
        let out_dir = std::env::var("QWEN4EXP_QSA_OUT")
            .unwrap_or_else(|_| "/tmp/opencode/qsa-diag/rust".to_string());
        std::fs::create_dir_all(&out_dir).expect("create the qsa output dir");

        let prompt: Vec<u32> = (0..12).collect();
        let (_dir, model) = load_qwen4exp_model(8, 1, 2);
        let mut ctx = model.create_context(Arc::new(CpuBackend::new()));
        let (_hidden, records) =
            with_qsa_attn_trace(|| model.run(&prompt, &mut ctx).expect("forward"));
        assert!(
            !records.is_empty(),
            "attention intermediates must be captured"
        );

        let mut body = String::from("position,name,index,value\n");
        for r in &records {
            for (i, v) in r.data.iter().enumerate() {
                writeln!(body, "{},{},{},{}", r.position, r.name, i, fmt_g9(*v))
                    .expect("write to a String");
            }
        }
        let name = format!("{out_dir}/attn_intermediates.csv");
        std::fs::write(&name, body).expect("write the attention intermediates");
        eprintln!("wrote {name}");
    }

    /// The capture path must not perturb the production forward: a traced run
    /// and a plain run on two identical fresh contexts must produce
    /// bit-identical hidden states.
    #[test]
    fn qwen4exp_trace_is_bit_identical_to_run() {
        let (_dir, model) = load_qwen4exp_model(8, 1, 2);
        let prompt = [1u32, 2, 3, 20, 21];

        let mut plain_ctx = model.create_context(Arc::new(CpuBackend::new()));
        let plain = model.run(&prompt, &mut plain_ctx).unwrap();

        let mut trace_ctx = model.create_context(Arc::new(CpuBackend::new()));
        let (traced, trace) = model.run_with_trace(&prompt, &mut trace_ctx).unwrap();

        assert!(!trace.is_empty(), "the trace must capture activations");
        assert_eq!(plain.shape(), traced.shape());
        let a = plain.as_f32().unwrap();
        let b = traced.as_f32().unwrap();
        for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
            assert_eq!(
                x.to_bits(),
                y.to_bits(),
                "hidden[{i}] differs: traced must be bit-identical ({x} vs {y})"
            );
        }
    }

    /// Real-checkpoint full-vocab logit dump and reference comparison -- the
    /// "real-quant top-1" acceptance harness. `#[ignore]`d: it needs the real
    /// 28.4 GB Q4_K_M checkpoint on disk, so it must never run in CI.
    ///
    /// Env:
    ///   `QWEN4EXP_REAL_MODEL`   path to the real `qwen4exp` Q4_K_M GGUF (required)
    ///   `QWEN4EXP_REAL_ORACLE`  path to `real_weights_oracle`; when set the test
    ///                           tokenizes and dumps logits through the oracle
    ///                           and reports tokenizer agreement + deltas
    ///   `QWEN4EXP_REAL_PROMPT`  prompt text (a fixed prose paragraph, repeated
    ///                           to `QWEN4EXP_REAL_TOKENS`, by default)
    ///   `QWEN4EXP_REAL_TOKENS`  target prompt length (default 512)
    ///   `QWEN4EXP_REAL_OUT`     output dir (default `/tmp/opencode/qwen4exp-real`)
    ///   `QWEN4EXP_REAL_CTX`     context cap (default 2048)
    ///
    /// Writes `tokens.csv`, `rust.logits.f32`, `rust.argmax.csv` and, with the
    /// oracle, `oracle.logits.f32`, `oracle.argmax.csv`, `tokens.oracle.csv`,
    /// `summary.txt` (top-1 agreement, max absolute/relative logit delta,
    /// tokenizer agreement, per-engine teacher-forcing accuracy).
    #[test]
    #[ignore = "needs the real 28.4 GB Q4_K_M checkpoint"]
    fn dump_and_compare_qwen4exp_real_weights() {
        use std::fmt::Write as _;
        use std::io::Write as _;
        use std::process::Command;

        const DEFAULT_PROMPT: &str = "The quick brown fox jumps over the lazy dog. \
            A compiler translates source code written in a high level language into machine \
            instructions that a processor can execute directly. During this translation the \
            front end parses the program, builds a syntax tree, and checks that every name \
            refers to a declaration in scope. The middle end then lowers the tree to a \
            simpler intermediate representation and applies optimisations such as constant \
            folding, dead code elimination, and loop invariant hoisting. Finally the back end \
            selects instructions for the target architecture, allocates registers, and emits \
            assembly. A well designed compiler keeps each of these stages independent so that \
            adding a new target requires only a new back end.";

        let Some(model_path) = real_checkpoint_env("QWEN4EXP_REAL_MODEL") else {
            return;
        };
        let out_dir = std::env::var("QWEN4EXP_REAL_OUT")
            .unwrap_or_else(|_| "/tmp/opencode/qwen4exp-real".to_string());
        let target: usize = std::env::var("QWEN4EXP_REAL_TOKENS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(512);
        let ctx_cap: usize = std::env::var("QWEN4EXP_REAL_CTX")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(2048);
        let oracle = std::env::var("QWEN4EXP_REAL_ORACLE").ok();
        std::fs::create_dir_all(&out_dir).expect("create out dir");

        // --- tokenize with the port's own tokenizer -----------------------
        let gguf = GgufFile::open(std::path::Path::new(&model_path)).expect("open gguf");
        let tokenizer = crate::tokenizer::Tokenizer::from_gguf(&gguf).expect("tokenizer");
        let prompt_text = match std::env::var("QWEN4EXP_REAL_PROMPT") {
            Ok(text) => text,
            Err(_) => {
                let mut text = String::new();
                loop {
                    text.push_str(DEFAULT_PROMPT);
                    text.push('\n');
                    if tokenizer.encode(&text, true).expect("encode").len() >= target
                        || text.len() > 1_000_000
                    {
                        break;
                    }
                }
                text
            }
        };
        let full_rust_tokens = tokenizer.encode(&prompt_text, true).expect("encode prompt");
        std::fs::write(
            format!("{out_dir}/tokens.rust.csv"),
            full_rust_tokens
                .iter()
                .map(|t| t.to_string())
                .collect::<Vec<_>>()
                .join(","),
        )
        .unwrap();
        let mut rust_tokens = full_rust_tokens.clone();
        rust_tokens.truncate(target);

        // --- oracle tokenizer agreement (optional) ------------------------
        let mut tokens = rust_tokens.clone();
        let mut tokenizer_note = "oracle not provided".to_string();
        if let Some(ref bin) = oracle {
            let out = Command::new(bin)
                .args(["tokenize", model_path.as_str(), prompt_text.as_str()])
                .output()
                .expect("run oracle tokenize");
            assert!(
                out.status.success(),
                "oracle tokenize failed: {}",
                String::from_utf8_lossy(&out.stderr)
            );
            let line = String::from_utf8_lossy(&out.stdout).trim().to_string();
            let oracle_tokens: Vec<u32> = if line.is_empty() {
                Vec::new()
            } else {
                line.split(',').map(|s| s.trim().parse().unwrap()).collect()
            };
            std::fs::write(format!("{out_dir}/tokens.oracle.csv"), &line).unwrap();
            tokenizer_note = format!(
                "rust_n={} oracle_n={} agree={}",
                full_rust_tokens.len(),
                oracle_tokens.len(),
                full_rust_tokens == oracle_tokens
            );
            eprintln!("tokenizer: {tokenizer_note}");
            // Compare the forward on the oracle's own token stream so a
            // tokenizer disagreement cannot masquerade as a logit disagreement.
            if !oracle_tokens.is_empty() {
                tokens = oracle_tokens;
            }
        }
        let tokens_csv = tokens
            .iter()
            .map(|t| t.to_string())
            .collect::<Vec<_>>()
            .join(",");
        std::fs::write(format!("{out_dir}/tokens.csv"), &tokens_csv).unwrap();

        // --- oracle logits (optional) -------------------------------------
        let oracle_logits_path = format!("{out_dir}/oracle.logits.f32");
        if let Some(ref bin) = oracle {
            let oracle_argmax_path = format!("{out_dir}/oracle.argmax.csv");
            let out = Command::new(bin)
                .args([
                    "logits",
                    model_path.as_str(),
                    tokens_csv.as_str(),
                    oracle_logits_path.as_str(),
                    oracle_argmax_path.as_str(),
                ])
                .output()
                .expect("run oracle logits");
            assert!(
                out.status.success(),
                "oracle logits failed: {}",
                String::from_utf8_lossy(&out.stderr)
            );
            eprint!("{}", String::from_utf8_lossy(&out.stdout));
        }

        // --- the port's forward over the whole stream ---------------------
        let mut loader = crate::model::loader::ModelLoader::load(&model_path).expect("load model");
        let model_max = loader.config().max_seq_len;
        loader.config_mut().max_seq_len = ctx_cap.min(model_max);
        let model = build_qwen4exp_model(&loader).expect("build qwen4exp");
        let n_tok = tokens.len();
        let n_embd = model.config.hidden_size;
        let vocab = model.config.vocab_size;
        let backend: Arc<dyn Backend> = Arc::new(CpuBackend::new());
        let mut ctx = model.create_context(backend.clone());
        let hidden = model.run(&tokens, &mut ctx).expect("forward");
        let hd = hidden.as_f32().expect("hidden f32");
        assert_eq!(hd.len(), n_embd * n_tok, "hidden shape");

        let mut rust_logits = vec![0.0f32; n_tok * vocab];
        let mut rust_argmax = vec![0i32; n_tok];
        let mut rust_max = vec![0.0f32; n_tok];
        for t in 0..n_tok {
            let col = Tensor::from_f32(&hd[t * n_embd..(t + 1) * n_embd], vec![n_embd]).unwrap();
            let mut logits = Tensor::zeros(vec![vocab], DType::F32);
            model
                .output
                .forward_no_bias(&col, &mut logits, backend.as_ref())
                .unwrap();
            let ld = logits.as_f32().unwrap();
            rust_logits[t * vocab..(t + 1) * vocab].copy_from_slice(ld);
            let (mut am, mut mv) = (0usize, f32::NEG_INFINITY);
            for (i, &v) in ld.iter().enumerate() {
                if v > mv {
                    mv = v;
                    am = i;
                }
            }
            rust_argmax[t] = am as i32;
            rust_max[t] = mv;
        }

        // Optional per-layer trace for bisecting against qwen4exp_trace.cpp's
        // real-model CSV (`name,layer,phase,index,value` here).
        if std::env::var("QWEN4EXP_REAL_TRACE").is_ok() {
            let mut tctx = model.create_context(backend.clone());
            let (_hidden, trace) = model
                .run_with_trace(&tokens, &mut tctx)
                .expect("trace forward");
            let mut tc = String::from("name,layer,phase,index,value\n");
            for e in &trace {
                for (i, v) in e.data.iter().enumerate() {
                    writeln!(
                        tc,
                        "{},{},{},{},{}",
                        e.name,
                        e.layer,
                        e.phase,
                        i,
                        fmt_g9(*v)
                    )
                    .unwrap();
                }
            }
            std::fs::write(format!("{out_dir}/rust.trace.csv"), tc).unwrap();
            eprintln!("wrote {out_dir}/rust.trace.csv ({} captures)", trace.len());
        }

        let mut rb = std::fs::File::create(format!("{out_dir}/rust.logits.f32")).unwrap();
        for v in &rust_logits {
            rb.write_all(&v.to_le_bytes()).unwrap();
        }
        drop(rb);
        let mut ac = String::from("position,argmax,argmax_logit\n");
        for t in 0..n_tok {
            writeln!(ac, "{t},{},{:.9}", rust_argmax[t], rust_max[t]).unwrap();
        }
        std::fs::write(format!("{out_dir}/rust.argmax.csv"), &ac).unwrap();

        // --- compare ------------------------------------------------------
        let mut summary = String::new();
        writeln!(summary, "n_tok={n_tok} vocab={vocab} ctx_cap={ctx_cap}").unwrap();
        writeln!(summary, "tokenizer: {tokenizer_note}").unwrap();
        let mut oracle_argmax: Option<Vec<i32>> = None;
        match std::fs::read(&oracle_logits_path) {
            Ok(bytes) => {
                assert_eq!(bytes.len(), n_tok * vocab * 4, "oracle logits size");
                let oracle: Vec<f32> = bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| f32::from_le_bytes(*c))
                    .collect();
                let (mut max_abs, mut max_abs_pos, mut max_rel) = (0.0f32, 0usize, 0.0f32);
                let mut agree = 0usize;
                let mut oam_all = vec![0i32; n_tok];
                for t in 0..n_tok {
                    let (r, o) = (
                        &rust_logits[t * vocab..(t + 1) * vocab],
                        &oracle[t * vocab..(t + 1) * vocab],
                    );
                    let (mut oam, mut omv) = (0usize, f32::NEG_INFINITY);
                    for (i, (rv, ov)) in r.iter().zip(o).enumerate() {
                        let d = (rv - ov).abs();
                        if d > max_abs {
                            max_abs = d;
                            max_abs_pos = t;
                        }
                        let rel = d / ov.abs().max(1.0);
                        if rel > max_rel {
                            max_rel = rel;
                        }
                        if *ov > omv {
                            omv = *ov;
                            oam = i;
                        }
                    }
                    oam_all[t] = oam as i32;
                    if oam as i32 == rust_argmax[t] {
                        agree += 1;
                    }
                }
                let tf = |am: &[i32]| -> usize {
                    (0..n_tok.saturating_sub(1))
                        .filter(|&t| am[t] as u32 == tokens[t + 1])
                        .count()
                };
                writeln!(
                    summary,
                    "top1_agreement={agree}/{n_tok} = {:.4}",
                    agree as f64 / n_tok as f64
                )
                .unwrap();
                writeln!(
                    summary,
                    "max_abs_logit_delta={max_abs:.6e} at position {max_abs_pos}"
                )
                .unwrap();
                writeln!(summary, "max_rel_logit_delta={max_rel:.6e}").unwrap();
                writeln!(
                    summary,
                    "teacher_forcing_top1: rust={}/{} oracle={}/{}",
                    tf(&rust_argmax),
                    n_tok.saturating_sub(1),
                    tf(&oam_all),
                    n_tok.saturating_sub(1)
                )
                .unwrap();
                eprintln!("{summary}");
                oracle_argmax = Some(oam_all);
            }
            Err(_) => {
                writeln!(
                    summary,
                    "no oracle logits at {oracle_logits_path}; rust dump only"
                )
                .unwrap();
                let tf = (0..n_tok.saturating_sub(1))
                    .filter(|&t| rust_argmax[t] as u32 == tokens[t + 1])
                    .count();
                writeln!(
                    summary,
                    "teacher_forcing_top1: rust={tf}/{}",
                    n_tok.saturating_sub(1)
                )
                .unwrap();
            }
        }
        std::fs::write(format!("{out_dir}/summary.txt"), &summary).unwrap();
        eprintln!("wrote {out_dir}/summary.txt");
        if let Some(am) = oracle_argmax {
            eprintln!("rust_argmax[0..8]={:?}", &rust_argmax[..8.min(n_tok)]);
            eprintln!("oracle_argmax[0..8]={:?}", &am[..8.min(n_tok)]);
        }
    }

    /// The fused quantized matvec (`vec_mat_q`, which is what every `Linear`
    /// uses for a k-quant weight) must agree with dequantizing the same tensor
    /// and doing an F32 matvec. If it does not, the fused kernel itself is
    /// wrong and real-weight inference will diverge for reasons unrelated to
    /// the reference's activation quantization. Needs the real checkpoint only
    /// for its quantized tensors; it loads one tensor at a time (no 28 GB load).
    #[test]
    #[ignore = "needs the real checkpoint for its quantized tensors"]
    fn qwen4exp_real_quantized_matvec_matches_dequant_reference() {
        let Some(model_path) = real_checkpoint_env("QWEN4EXP_REAL_MODEL") else {
            return;
        };
        let gguf = GgufFile::open(std::path::Path::new(&model_path)).expect("open gguf");
        let backend = CpuBackend::new();
        let names = [
            "blk.0.hc_attn_inject.weight",
            "blk.0.hc_attn_down.weight",
            "blk.0.hc_attn_up.weight",
            "blk.0.attn_qkv.weight",
            "token_embd.weight",
        ];
        for name in names {
            let info = gguf.data.get_tensor(name).expect("tensor present");
            let shape: Vec<usize> = info.dims.iter().map(|&d| d as usize).collect();
            let dtype = DType::from(info.dtype);
            let bytes = gguf.tensor_data(name).expect("tensor bytes");
            let w = Tensor::new(bytes.to_vec(), shape.clone(), dtype).unwrap();
            let (k, n) = (shape[0], shape[1]);
            let x: Vec<f32> = (0..k)
                .map(|i| (((i * 7 % 23) as f32) - 11.0) * 0.013)
                .collect();
            let xt = Tensor::from_f32(&x, vec![k]).unwrap();

            let mut out_q = Tensor::zeros(vec![n], DType::F32);
            backend.vec_mat_q(&xt, &w, &mut out_q).unwrap();

            let mut wf = Tensor::zeros(vec![k * n], DType::F32);
            backend.dequantize(&w, &mut wf).unwrap();
            let wf2 = Tensor::from_f32(wf.as_f32().unwrap(), vec![k, n]).unwrap();
            let mut out_f = Tensor::zeros(vec![n], DType::F32);
            backend.vec_mat(&xt, &wf2, &mut out_f).unwrap();

            let a = out_q.as_f32().unwrap();
            let b = out_f.as_f32().unwrap();
            let (mut md, mut mx) = (0.0f32, 0.0f32);
            for (p, q) in a.iter().zip(b.iter()) {
                md = md.max((p - q).abs());
                mx = mx.max(q.abs());
            }
            eprintln!(
                "{name:<28} dtype={dtype:?} k={k} n={n} max_abs_diff={md:.6e} max_val={mx:.6e}"
            );
            assert!(
                md <= 1e-4 * mx.max(1.0),
                "{name}: fused vs dequant matvec differs by {md} (max val {mx})"
            );
        }
    }

    /// Hypothesis test for the real-weight divergence: does emulating
    /// the reference's Q8_K/Q8_0 activation quantization on the HC gate
    /// reproduce the oracle at **every** layer/phase, where the port's exact
    /// f32 matmul does not? Teacher-forces each gate from the oracle's own
    /// `hc_norm`, so the only error left is that single op's -- a structural
    /// bug in the HC weights would survive the emulation, activation
    /// quantization would not.
    ///
    /// Also a quantization-free structural check of the HC read path: the
    /// oracle's own `hc_norm` and `hc_gate` pushed through the port's
    /// elementwise `mixed = mean_c(xn * sigmoid(gate))` (no quantized op at
    /// all) must reproduce the oracle's `hc_mixed`. Any mismatch there is a
    /// structural bug, not activation quantization.
    ///
    /// Needs the real checkpoint plus the oracle trace CSV in
    /// `QWEN4EXP_REAL_ORACLE_TRACE`.
    #[test]
    #[ignore = "needs the real checkpoint and the oracle trace CSV"]
    fn qwen4exp_real_hc_gate_q8_activation_hypothesis() {
        let Some(model_path) = real_checkpoint_env("QWEN4EXP_REAL_MODEL") else {
            return;
        };
        let Some(trace_path) = real_checkpoint_env("QWEN4EXP_REAL_ORACLE_TRACE") else {
            return;
        };
        let groups = trace_groups(&trace_path, &["hc_norm", "hc_gate", "hc_mixed"]);

        let gguf = GgufFile::open(std::path::Path::new(&model_path)).expect("open gguf");
        let backend = CpuBackend::new();
        let load_dequant = |name: &str| -> (Vec<f32>, usize, usize) {
            let info = gguf.data.get_tensor(name).expect("tensor");
            let shape: Vec<usize> = info.dims.iter().map(|&d| d as usize).collect();
            let dtype = DType::from(info.dtype);
            let bytes = gguf.tensor_data(name).expect("bytes");
            let w = Tensor::new(bytes.to_vec(), shape.clone(), dtype).unwrap();
            let (k, n) = (shape[0], shape[1]);
            let mut wf = Tensor::zeros(vec![k * n], DType::F32);
            backend.dequantize(&w, &mut wf).unwrap();
            (wf.as_f32().unwrap().to_vec(), k, n)
        };

        // Activation quantization as the reference's quantized matmuls do it:
        // Q8_K (256-block) for k-quant weights, Q8_0 (32-block) for Q5_0.
        let q8 = |x: &[f32], bs: usize| -> Vec<f32> {
            let mut out = vec![0.0f32; x.len()];
            for (b, chunk) in x.chunks(bs).enumerate() {
                let amax = chunk.iter().fold(0.0f32, |m, v| m.max(v.abs()));
                let d = if amax == 0.0 { 1.0 } else { amax / 127.0 };
                for (i, v) in chunk.iter().enumerate() {
                    out[b * bs + i] = (v / d).round().clamp(-128.0, 127.0) * d;
                }
            }
            out
        };
        let matvec = |w: &[f32], k: usize, n: usize, x: &[f32]| -> Vec<f32> {
            (0..n)
                .map(|j| (0..k).map(|i| w[i + j * k] * x[i]).sum::<f32>())
                .collect()
        };
        let hc = 4usize;
        let inv_hc = 1.0 / hc as f32;
        let silu = |v: &[f32]| -> Vec<f32> {
            v.iter()
                .map(|x| {
                    let s = x * inv_hc;
                    s / (1.0 + (-s).exp())
                })
                .collect()
        };

        println!(
            "{:>3} {:<9} {:>10} {:>10} {:>7} {:>10} {:>10}",
            "L", "phase", "gate_exact", "gate_q8", "q8/x", "mixed_chk", "exact_rel"
        );
        let mut worst_mixed = 0.0f32;
        let mut worst_ratio = 0.0f32;
        for l in 0..48i32 {
            for (phase, dn, up) in [
                ("mix_attn", "hc_attn_down", "hc_attn_up"),
                ("mix_ffn", "hc_ffn_down", "hc_ffn_up"),
            ] {
                let norm = trace_group(&groups, "hc_norm", l, phase);
                let oracle_gate = trace_group(&groups, "hc_gate", l, phase);
                if norm.is_empty() || oracle_gate.is_empty() {
                    continue;
                }
                let (w_down, k, n_down) = load_dequant(&format!("blk.{l}.{dn}.weight"));
                let (w_up, k_up, n_up) = load_dequant(&format!("blk.{l}.{up}.weight"));
                assert_eq!((k, k_up), (norm.len(), n_down));

                let gate_exact =
                    matvec(&w_up, k_up, n_up, &silu(&matvec(&w_down, k, n_down, &norm)));
                let lo_q = silu(&matvec(&w_down, k, n_down, &q8(&norm, 256)));
                let gate_q8 = matvec(&w_up, k_up, n_up, &q8(&lo_q, 32));

                let (de, exact_rel) = max_abs_rel(&gate_exact, &oracle_gate);
                let (dq, _) = max_abs_rel(&gate_q8, &oracle_gate);
                let ratio = if dq > 0.0 { de / dq } else { f32::INFINITY };

                // Quantization-free structural check of the HC read formula
                // from the oracle's own inputs.
                let mixed_chk = if phase == "mix_attn" {
                    let oracle_mixed = trace_group(&groups, "hc_mixed", l, phase);
                    let n_embd = oracle_mixed.len();
                    let mut m = vec![0.0f32; n_embd];
                    for c in 0..hc {
                        let base = c * n_embd;
                        for (e, slot) in m.iter_mut().enumerate() {
                            let idx = base + e;
                            // mixed = mean_c(xn * sigmoid(gate))
                            *slot += norm[idx] * (1.0 + (-oracle_gate[idx]).exp()).recip();
                        }
                    }
                    for v in m.iter_mut() {
                        *v *= inv_hc;
                    }
                    max_abs_rel(&m, &oracle_mixed).0
                } else {
                    f32::NAN
                };
                if mixed_chk.is_finite() {
                    worst_mixed = worst_mixed.max(mixed_chk);
                }
                worst_ratio = worst_ratio.max(ratio);

                println!(
                    "{l:>3} {phase:<9} {de:>10.3e} {dq:>10.3e} {ratio:>7.2} {mixed_chk:>10.3e} {exact_rel:>10.3e}"
                );
            }
        }
        eprintln!("worst gate exact/q8 ratio = {worst_ratio:.2}x");
        eprintln!("worst mixed structural residual = {worst_mixed:.3e}");
        // Every probed gate must be explained by activation quantization, and
        // the quant-free mixed recompute must land at float noise.
        assert!(
            worst_ratio > 2.0,
            "emulating activation quantization did not dominate exact f32 (worst {worst_ratio:.2}x)"
        );
        assert!(
            worst_mixed < 1e-4,
            "quant-free HC mixed recompute diverged ({worst_mixed:.3e}) -- structural bug"
        );
    }

    /// Teacher-forces the real MoE (160 experts, top-10) from the *oracle's*
    /// own `hc_mixed` MoE input and compares the port's `ffn_out` with the
    /// oracle's. With the oracle input the router sees the same f32 logits on
    /// both sides, so the only remaining difference is the port's f32 expert
    /// matmuls vs the reference's Q8_K/Q8_0 activation quantization: a
    /// structural mis-index of the expert axis would show up as an O(1)
    /// relative error,
    /// not the ~1e-2 act-quant scale.
    #[test]
    #[ignore = "needs the real checkpoint and the oracle trace CSV"]
    fn qwen4exp_real_moe_teacher_forcing() {
        let Some(model_path) = real_checkpoint_env("QWEN4EXP_REAL_MODEL") else {
            return;
        };
        let Some(trace_path) = real_checkpoint_env("QWEN4EXP_REAL_ORACLE_TRACE") else {
            return;
        };
        let groups = trace_groups(&trace_path, &["hc_mixed", "ffn_out"]);
        let loader =
            crate::model::loader::ModelLoader::load(&model_path).expect("load model source");
        let backend = CpuBackend::new();
        let n_embd = 2560usize;

        println!(
            "{:>3} {:>10} {:>10} {:>9}",
            "L", "ffn_max_abs", "rel", "or_max"
        );
        let mut worst_rel = 0.0f32;
        let mut compared = 0usize;
        for l in [0i32, 1, 2, 3, 5, 8, 12, 20, 32, 47] {
            let mixed = trace_group(&groups, "hc_mixed", l, "mix_ffn");
            let expect = trace_group(&groups, "ffn_out", l, "ffn");
            if mixed.is_empty() || expect.is_empty() {
                continue;
            }
            compared += 1;
            assert_eq!(mixed.len(), n_embd);
            let ffn = crate::model::loader::load_moe_layer(&loader, l as usize).expect("moe layer");
            let mt = Tensor::from_f32(&mixed, vec![n_embd, 1]).unwrap();
            let out = moe_forward(&ffn, &mt, 1, &backend).expect("moe forward");
            let od = out.as_f32().unwrap();
            let (md, rel) = max_abs_rel(od, &expect);
            let or_max = expect.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            worst_rel = worst_rel.max(rel);
            println!("{l:>3} {md:>10.3e} {rel:>10.3e} {or_max:>9.3e}");
        }
        eprintln!("worst MoE teacher-forced relative error = {worst_rel:.3e}");
        assert!(
            compared > 0,
            "no layer produced both hc_mixed and ffn_out; the trace groups were empty and \
             the assertion below would have passed vacuously"
        );
        assert!(
            worst_rel < 5e-2,
            "teach-forced MoE diverged beyond act-quant scale ({worst_rel:.3e}) -- structural bug"
        );
    }

    /// Teacher-forces the real token mixer (gated DeltaNet on the 36 recurrent
    /// layers, QSA full attention on the 12 interval layers) from the oracle's
    /// own `hc_mixed` mixer input and compares the port's `linear_attn_out` /
    /// `attn_output` with the oracle's. Single-token decode from a zero state,
    /// matching the oracle's fresh-context first step; a real-geometry mixer
    /// bug (RoPE sections, head mapping, QSA ratios) would show as an O(1)
    /// relative error rather than the act-quant ~1e-2 scale.
    #[test]
    #[ignore = "needs the real checkpoint and the oracle trace CSV"]
    fn qwen4exp_real_mixer_teacher_forcing() {
        let Some(model_path) = real_checkpoint_env("QWEN4EXP_REAL_MODEL") else {
            return;
        };
        let Some(trace_path) = real_checkpoint_env("QWEN4EXP_REAL_ORACLE_TRACE") else {
            return;
        };
        let groups = trace_groups(&trace_path, &["hc_mixed", "linear_attn_out", "attn_output"]);
        let loader =
            crate::model::loader::ModelLoader::load(&model_path).expect("load model source");
        let config = loader.config().clone();
        let qe = config.qwen4exp.clone().expect("qwen4exp config");
        let qsa = config.qsa.clone().expect("qsa config");
        let backend = CpuBackend::new();
        let n_embd = config.hidden_size;
        let inv_freq = build_standard_inv_freq(
            config.rope_config.n_dims,
            config.rope_config.freq_base,
            config.rope_config.freq_scale,
        );

        println!(
            "{:>3} {:<15} {:>10} {:>10}",
            "L", "tensor", "max_abs", "rel"
        );
        let mut worst = 0.0f32;
        let mut compared = 0usize;
        for il in 0..config.num_layers {
            let mixed = trace_group(&groups, "hc_mixed", il as i32, "mix_attn");
            if mixed.is_empty() {
                continue;
            }
            let x = Tensor::from_f32(&mixed, vec![n_embd]).unwrap();
            let (out, name) = if qe.recurrent_layers[il] {
                let delta = load_deltanet_layer(&loader, il).expect("gdn layer");
                let cfg = &delta.config;
                let mut st = crate::model::deltanet::DeltaNetState {
                    conv_state: vec![0.0; (cfg.conv_kernel - 1) * cfg.qkv_dim],
                    ssm_state: vec![0.0; cfg.num_v_heads * cfg.head_v_dim * cfg.head_k_dim],
                };
                (
                    delta.forward(&x, &mut st, &backend).expect("gdn forward"),
                    "linear_attn_out",
                )
            } else {
                let attn =
                    load_qwen4exp_attention(&loader, il, &config, &qsa, &qe).expect("attn layer");
                let idx_dim = attn.indexer.as_ref().map(|i| i.index_head_dim).unwrap_or(1);
                let mut cache = Qwen4ExpCache::new(
                    config.num_kv_heads,
                    config.key_length,
                    config.value_length,
                    idx_dim,
                    config.max_seq_len.min(64),
                )
                .expect("cache");
                (
                    attn.forward(&x, 0, &mut cache, None, &inv_freq, &backend)
                        .expect("attn forward"),
                    "attn_output",
                )
            };
            let expect = trace_group(&groups, name, il as i32, "mixer");
            if expect.is_empty() {
                continue;
            }
            compared += 1;
            let (md, rel) = max_abs_rel(out.as_f32().unwrap(), &expect);
            worst = worst.max(rel);
            println!("{il:>3} {name:<15} {md:>10.3e} {rel:>10.3e}");
        }
        eprintln!("worst mixer teacher-forced relative error = {worst:.3e}");
        assert!(
            compared > 0,
            "no layer produced both hc_mixed and a mixer trace; the groups were empty and \
             the assertion below would have passed vacuously"
        );
        assert!(
            worst < 5e-2,
            "teach-forced mixer diverged beyond act-quant scale ({worst:.3e}) -- structural bug"
        );
    }

    /// Greedy generation through the real chat prompt, with and without an
    /// explicit BOS (`add_bos` false/true). Compared against the reference
    /// CLI's output for the same prompt (which does not add BOS).
    #[test]
    #[ignore = "needs the real 28.4 GB checkpoint"]
    fn qwen4exp_real_greedy_chat_bos_probe() {
        use crate::engine::{Engine, EngineConfig};

        let Some(model_path) = real_checkpoint_env("QWEN4EXP_REAL_MODEL") else {
            return;
        };
        let n_gen: usize = std::env::var("QWEN4EXP_REAL_GEN")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(100);
        let prompt = std::env::var("QWEN4EXP_REAL_PROMPT").unwrap_or_else(|_| {
            "<|im_start|>user\nWrite a Python function to merge two sorted linked lists.<|im_end|>\n<|im_start|>assistant\n".to_string()
        });

        let cfg = EngineConfig {
            model_path: model_path.clone(),
            max_context_len: Some(1024),
            temperature: 0.0,
            top_k: 1,
            ..Default::default()
        };
        let engine = Engine::load(cfg).expect("load engine");
        let model = engine.model();
        for add_bos in [false, true] {
            let prompt_tokens = engine.tokenizer().encode(&prompt, add_bos).expect("encode");
            let mut ctx = model.create_context(Arc::new(CpuBackend::new()));
            let mut logits = model.forward(&prompt_tokens, &mut ctx).expect("prefill");
            let mut generated = Vec::new();
            for _ in 0..n_gen {
                let l = logits.as_f32().unwrap();
                let mut am = 0usize;
                for (i, &v) in l.iter().enumerate() {
                    if v > l[am] {
                        am = i;
                    }
                }
                generated.push(am as u32);
                logits = model.forward(&[am as u32], &mut ctx).expect("decode");
            }
            let mut text = String::new();
            for t in &generated {
                text.push_str(&engine.tokenizer().decode_token(*t).unwrap_or_default());
            }
            eprintln!(
                "=== add_bos={add_bos} prompt_n={} first_tokens={:?} ===\n{text}\n",
                prompt_tokens.len(),
                &prompt_tokens[..4.min(prompt_tokens.len())]
            );
        }
    }

    /// Every matmul weight the `qwen4exp` CPU forward dispatches through the
    /// `Backend` trait, by the exact name `Linear::forward` / `MoeExpert::forward`
    /// present. Walked independently of `upload_qwen4exp_weights` so an upload
    /// that drops a name fails here rather than silently falling back to the
    /// CPU at inference. Mirrors the layer field layout read from
    /// `Qwen4ExpModel`.
    #[cfg(feature = "cuda")]
    fn qwen4exp_forward_weight_names(model: &Qwen4ExpModel) -> Vec<String> {
        use crate::model::deltanet::BetaAlphaProjection;
        use crate::model::layers::FfnLayer;

        let mut names = vec![
            model.token_embedding().name().unwrap().to_string(),
            model.output().weight.name().unwrap().to_string(),
        ];
        let push_hc = |hc: &HcBlock, names: &mut Vec<String>| {
            names.push(hc.down.weight.name().unwrap().to_string());
            names.push(hc.up.weight.name().unwrap().to_string());
            if let Some(inject) = &hc.inject {
                names.push(inject.weight.name().unwrap().to_string());
            }
        };
        push_hc(model.hc_head(), &mut names);

        for layer in model.layers() {
            push_hc(&layer.hc_attn, &mut names);
            push_hc(&layer.hc_ffn, &mut names);
            match &layer.mixer {
                Qwen4ExpMixer::Gdn(dn) => {
                    names.push(dn.attn_qkv.weight.name().unwrap().to_string());
                    names.push(dn.attn_gate.weight.name().unwrap().to_string());
                    match &dn.ssm_ba {
                        BetaAlphaProjection::Combined(l) => {
                            names.push(l.weight.name().unwrap().to_string())
                        }
                        BetaAlphaProjection::Separate { beta, alpha } => {
                            names.push(beta.weight.name().unwrap().to_string());
                            names.push(alpha.weight.name().unwrap().to_string());
                        }
                    }
                    names.push(dn.ssm_out.weight.name().unwrap().to_string());
                }
                Qwen4ExpMixer::Attn(a) => {
                    names.push(a.wq.weight.name().unwrap().to_string());
                    names.push(a.wk.weight.name().unwrap().to_string());
                    names.push(a.wv.weight.name().unwrap().to_string());
                    names.push(a.wo.weight.name().unwrap().to_string());
                    if let Some(idx) = &a.indexer {
                        names.push(idx.index_q_proj.weight.name().unwrap().to_string());
                        names.push(idx.index_k_proj.weight.name().unwrap().to_string());
                    }
                }
            }
            match &layer.ffn {
                FfnLayer::Moe(moe) => {
                    if let Some(routed) = moe.experts.as_resident() {
                        for e in routed {
                            names.push(e.gate_proj.name().unwrap().to_string());
                            names.push(e.up_proj.name().unwrap().to_string());
                            names.push(e.down_proj.name().unwrap().to_string());
                        }
                    }
                    for e in &moe.shared_experts {
                        names.push(e.gate_proj.name().unwrap().to_string());
                        names.push(e.up_proj.name().unwrap().to_string());
                        names.push(e.down_proj.name().unwrap().to_string());
                    }
                }
                other => panic!("qwen4exp layer FFN must be MoE, got {other:?}"),
            }
            if let Some(ple) = &layer.ple {
                names.push(ple.key.weight.name().unwrap().to_string());
                names.push(ple.value.weight.name().unwrap().to_string());
            }
        }
        names
    }

    /// The per-op Qwen3.8-Flash-Next weight upload: `load_qwen4exp_weights`
    /// succeeds on the tiny synthetic fixture, every name the CPU forward
    /// requests resolves in the store, and a forward against the CUDA backend
    /// runs to finite logits. Skips cleanly with no CUDA device (the GPU-only
    /// build on spark1 actually runs it).
    #[test]
    #[cfg(feature = "cuda")]
    fn qwen4exp_cuda_weight_upload_covers_forward_and_forwards() {
        use crate::backend::cuda::{CudaBackend, cuda_present_or_skip};

        if !cuda_present_or_skip("qwen4exp per-op weight upload") {
            return;
        }
        let (_dir, model) = load_qwen4exp_model(8, 1, 2);

        let mut backend = CudaBackend::new().expect("device present");
        backend
            .load_qwen4exp_weights(&model)
            .expect("qwen4exp weight upload must succeed on the synthetic fixture");
        assert!(backend.has_gpu_weights());
        assert!(
            backend.gpu_weight_vram() > 0,
            "the upload must place weights in VRAM"
        );

        // Every matmul name the forward will present must resolve; a missing
        // name would fall through to the CPU fallback forever.
        let names = qwen4exp_forward_weight_names(&model);
        let missing: Vec<String> = names
            .iter()
            .filter(|n| !backend.has_gpu_weight(n))
            .cloned()
            .collect();
        assert!(
            missing.is_empty(),
            "upload omitted {} forward weight name(s): {missing:?}",
            missing.len()
        );

        // The dtype accessor must agree with the store's own layout, on a real
        // device: the synthetic fixture is all-F32, so every resident matmul
        // weight reports `F32` and an absent name reports `None`. This is what
        // lets the real-checkpoint arm (`tests/qwen4exp_gpu.rs`) assert the
        // uploaded Q4_K_M entry stayed quantized rather than silently
        // dequantizing to f32.
        for name in &names {
            assert_eq!(
                backend.gpu_weight_dtype(name),
                Some(DType::F32),
                "the F32 fixture must upload {name} as an F32 store entry"
            );
        }
        assert_eq!(
            backend.gpu_weight_dtype("blk.9999.absent.weight"),
            None,
            "an absent name must report no store entry rather than a default dtype"
        );

        // Numeric parity of the *production* per-op path — the pre-uploaded
        // weight store is what the CPU-orchestrated forward dispatches its
        // matmuls through, and this is the only test that compares it to the
        // CPU reference (the base fused tests upload nothing).
        let cpu_logits = model
            .forward(
                &[1, 2, 3],
                &mut model.create_context(Arc::new(CpuBackend::new()) as Arc<dyn Backend>),
            )
            .unwrap();
        let mut ctx = model.create_context(Arc::new(backend));
        let logits = model.forward(&[1, 2, 3], &mut ctx).unwrap();
        assert_eq!(logits.shape(), vec![QE_VOCAB]);
        let l = logits.as_f32().unwrap();
        assert!(l.iter().all(|v| v.is_finite()), "logits must be finite");
        assert!(l.iter().any(|v| *v != 0.0), "logits must not be all zero");
        let cpu = cpu_logits.as_f32().unwrap();
        let max_abs = l
            .iter()
            .zip(cpu.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_abs < 1e-4,
            "the pre-uploaded per-op path must match the CPU reference, max abs {max_abs}"
        );
    }
}
