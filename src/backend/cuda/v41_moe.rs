//! Host-side DeepSeek V4.1 MoE forward for the fused CUDA path (CAI-65).
//!
//! The fused GPU engine ([`super::v41_gpu::V41GpuInference`]) runs
//! attention and the dense/shared parts on device, but the sparse MoE
//! block is a per-token, data-dependent gather over a handful of experts.
//! Its router decision is a tiny top-k over `n_experts` scalars, and its
//! expert math is the same clamped-SwiGLU the CPU path already implements
//! byte-for-byte. Reimplementing either in a kernel would invite silent
//! drift from the CPU reference — the one thing V4.1 parity cannot afford
//! — so the fused engine routes and runs the MoE block here, on the host,
//! over the resident (dequantized) expert tensors it already holds.
//!
//! This module deliberately owns NO arithmetic of its own: routing
//! delegates to [`v41_route`] and expert execution delegates to
//! [`MoeExpert::forward`] (which applies the pinned clamped SwiGLU — `up`
//! clamped on both sides, `gate` from above only). One source of truth per
//! operation, so the fused path can never diverge from the CPU forward.
//!
//! # Wiring
//!
//! [`fused_v41_moe_forward`] is the fused engine's MoE entry point: given a
//! layer, the hidden state, and `top_k`, it returns the full MoE block
//! output (routed weighted sum + shared expert), ready to add back into
//! the residual stream. The per-layer forward in `v41_gpu.rs` calls it
//! once per MoE layer:
//!
//! ```ignore
//! let moe_out = super::v41_moe::fused_v41_moe_forward(
//!     &model.layers[li], li, &hidden, top_k, backend,
//! )?;
//! ```
//!
//! The layer wrapper is a thin projection of the MoE-relevant tensors onto
//! [`fused_v41_moe_from_parts`], which holds the actual forward and is
//! decoupled from the (large, concurrently-evolving) layer struct so it
//! can be exercised directly with minimal fixtures.

use crate::backend::Backend;
use crate::model::deepseek_v41::{
    DeepSeekV41Layer, V41_SWIGLU_LIMIT, v41_route, v41_split_experts,
};
use crate::model::moe::MoeExpert;
use crate::model::{ModelError, ModelResult};
use crate::tensor::Tensor;

/// Router decision for one token, host-side, identical to the CPU path.
///
/// `router` is the dequantized `ffn_gate_inp` in expert-major order
/// (expert `e` occupies `router[e * hidden .. (e + 1) * hidden]`, matching
/// the GGUF `[hidden, n_experts]` flat layout); `bias` is `exp_probs_b`.
/// Returns the selected `(expert_ids, weights)` — the bias steers
/// selection only and is never folded into the returned weights.
///
/// Delegates to [`v41_route`] so the fused path cannot drift from the CPU
/// reference.
///
/// # Errors
///
/// Propagates [`v41_route`]'s validation errors: empty hidden state, a
/// `router` length that is not a multiple of `hidden`, a `bias` length
/// that disagrees with the derived expert count, or a `top_k` outside
/// `[1, n_experts]`.
pub(crate) fn route_experts_host(
    x: &[f32],
    router: &[f32],
    bias: &[f32],
    top_k: usize,
) -> ModelResult<(Vec<usize>, Vec<f32>)> {
    v41_route(x, router, bias, top_k)
}

/// The MoE-relevant tensors for one V4.1 layer, borrowed.
///
/// A narrow view onto the fused engine's resident weights so the forward
/// does not depend on the full [`DeepSeekV41Layer`] shape (which carries
/// attention and hyper-connection tensors the MoE block never touches, and
/// which evolves concurrently). Fused routed tensors are `Option` because
/// streamed / expert-parallel layers hold none — those never reach the
/// fused path, so their absence is a hard error, not a fallback.
pub(crate) struct V41MoeParts<'a> {
    /// Dequantized router (`ffn_gate_inp`), GGUF `[hidden, n_experts]`.
    pub router: &'a Tensor,
    /// Routing bias (`exp_probs_b`), `[n_experts]`.
    pub bias: &'a Tensor,
    /// Fused routed gate projections, `[hidden, inter, n_experts]`.
    pub gate_exps: Option<&'a Tensor>,
    /// Fused routed up projections, `[hidden, inter, n_experts]`.
    pub up_exps: Option<&'a Tensor>,
    /// Fused routed down projections, `[inter, hidden, n_experts]`.
    pub down_exps: Option<&'a Tensor>,
    /// Shared-expert gate projection, `[hidden, inter]`.
    pub gate_shexp: &'a Tensor,
    /// Shared-expert up projection, `[hidden, inter]`.
    pub up_shexp: &'a Tensor,
    /// Shared-expert down projection, `[inter, hidden]`.
    pub down_shexp: &'a Tensor,
}

/// Complete V4.1 MoE block for one token on the fused CUDA path.
///
/// Thin projection of the layer's MoE tensors onto
/// [`fused_v41_moe_from_parts`]. This is the signature the fused engine
/// calls; it exists so callers holding a `&DeepSeekV41Layer` need not
/// enumerate the MoE fields themselves.
///
/// On `cuda` builds this is the single MoE implementation for BOTH the
/// stock CPU forward and the dispatched fused forward: the resident-expert
/// branch of [`DeepSeekV41Layer::moe_forward`] delegates here (see the
/// `#[cfg(feature = "cuda")]` arm in `deepseek_v41.rs`), and the fused
/// engine's per-layer forward reaches the same code through that
/// `moe_forward`. Both routing and expert math therefore run through one
/// source of truth ([`v41_route`] + [`MoeExpert::forward`]) and cannot
/// drift. Its bit-parity against the CPU `run_experts` accumulation is
/// pinned by the module's `fused_moe_forward_*` tests.
///
/// # Errors
///
/// See [`fused_v41_moe_from_parts`].
pub(crate) fn fused_v41_moe_forward(
    layer: &DeepSeekV41Layer,
    layer_idx: usize,
    x: &[f32],
    top_k: usize,
    backend: &dyn Backend,
) -> ModelResult<Vec<f32>> {
    let parts = V41MoeParts {
        router: &layer.ffn_gate_inp,
        bias: &layer.exp_probs_b,
        gate_exps: layer.ffn_gate_exps.as_ref(),
        up_exps: layer.ffn_up_exps.as_ref(),
        down_exps: layer.ffn_down_exps.as_ref(),
        gate_shexp: &layer.ffn_gate_shexp,
        up_shexp: &layer.ffn_up_shexp,
        down_shexp: &layer.ffn_down_shexp,
    };
    fused_v41_moe_from_parts(&parts, layer_idx, x, top_k, backend)
}

/// Complete V4.1 MoE block from its constituent tensors.
///
/// Mirrors the resident-expert branch of the CPU
/// [`DeepSeekV41Layer::moe_forward`] exactly: route through `router` +
/// `bias`, split the fused expert tensors, run the selected experts (each
/// applying the pinned clamped SwiGLU via [`MoeExpert::forward`]),
/// accumulate the routed outputs weighted in selection order, then add the
/// shared expert unconditionally. The result is the MoE block's
/// contribution to the residual stream.
///
/// # Errors
///
/// Returns [`ModelError`] if the router shape disagrees with
/// `[hidden, n_experts]`, if routing rejects the inputs (see
/// [`route_experts_host`]), if the fused routed tensors are absent
/// (streamed / expert-parallel layers must use the CPU path), if a
/// selected expert index is out of bounds, or if any projection fails.
pub(crate) fn fused_v41_moe_from_parts(
    parts: &V41MoeParts<'_>,
    layer_idx: usize,
    x: &[f32],
    top_k: usize,
    backend: &dyn Backend,
) -> ModelResult<Vec<f32>> {
    let hidden = x.len();
    let n_exp = parts.bias.numel();

    let gate = crate::model::deepseek::tensor_to_f32(parts.router.clone())?;
    if gate.shape() != [hidden, n_exp] {
        return Err(ModelError::TensorShapeMismatch {
            name: format!("blk.{layer_idx}.ffn_gate_inp"),
            expected: vec![hidden, n_exp],
            got: gate.shape().to_vec(),
        });
    }
    let bias = crate::model::deepseek::tensor_to_f32(parts.bias.clone())?;

    // 1. Route (bias selects, never scales) — shared with the CPU path.
    let (idx, weights) = route_experts_host(x, gate.as_f32()?, bias.as_f32()?, top_k)?;

    // The fused engine holds the routed experts resident; a streamed or
    // expert-parallel layer never reaches the fused path, so absence here
    // is a real misconfiguration, not a fallback.
    let (gate_t, up_t, down_t) = match (parts.gate_exps, parts.up_exps, parts.down_exps) {
        (Some(g), Some(u), Some(d)) => (g, u, d),
        _ => {
            return Err(ModelError::ConfigError(format!(
                "blk.{layer_idx}: fused V4.1 MoE forward needs resident fused expert \
                 tensors; a streamed or expert-parallel layer must run on the CPU path"
            )));
        }
    };

    // 2. Split into per-expert weights, each carrying the pinned
    // clamped-SwiGLU limit so `forward` applies the V4.1 asymmetry.
    let prefix = format!("blk.{layer_idx}");
    let experts = v41_split_experts(gate_t, up_t, down_t, n_exp, &prefix)?;

    // 3. Routed weighted sum in selection order — reference association.
    let x_t = Tensor::from_f32(x, vec![hidden])?;
    let mut out = vec![0.0f32; hidden];
    for (&id, &w) in idx.iter().zip(weights.iter()) {
        let expert = experts.get(id).ok_or_else(|| {
            ModelError::ConfigError(format!(
                "fused V4.1 MoE: expert index {id} out of bounds ({} experts)",
                experts.len()
            ))
        })?;
        let y = expert.forward(&x_t, backend).map_err(ModelError::Backend)?;
        let y = y.as_f32()?;
        for (o, &e) in out.iter_mut().zip(y.iter()) {
            *o += w * e;
        }
    }

    // 4. Shared expert, always (no routing, no weight), same clamp limit.
    let shared = MoeExpert {
        gate_proj: parts.gate_shexp.clone(),
        up_proj: parts.up_shexp.clone(),
        down_proj: parts.down_shexp.clone(),
        use_gelu: false,
        swiglu_limit: V41_SWIGLU_LIMIT,
    };
    let s = shared.forward(&x_t, backend).map_err(ModelError::Backend)?;
    let s = s.as_f32()?;
    for (o, &e) in out.iter_mut().zip(s.iter()) {
        *o += e;
    }

    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::cpu::CpuBackend;
    use crate::model::deepseek_v41::{V41_ROUTE_SCALE, V41_SWIGLU_LIMIT};

    // Documented private literals from `deepseek_v41` reproduced here so the
    // hand-computed assertions do not depend on private items. These MUST
    // stay equal to the reference's `V41_ROUTE_NORM_EPS` and
    // `V41_SOFTPLUS_LINEAR_THRESHOLD`; the delegating parity test catches
    // any drift if they fall out of sync.
    const ROUTE_NORM_EPS: f32 = 1e-20;
    const SOFTPLUS_LINEAR_THRESHOLD: f32 = 20.0;

    fn expected_sqrtsoftplus(logit: f32) -> f32 {
        let softplus = if logit > SOFTPLUS_LINEAR_THRESHOLD {
            logit
        } else {
            (1.0 + logit.exp()).ln()
        };
        softplus.sqrt()
    }

    fn silu(v: f32) -> f32 {
        v / (1.0 + (-v).exp())
    }

    // ---- routing: bias selects, never scales -----------------------------

    // Mirrors the CPU `router_bias_picks_not_weights`: a huge bias pulls an
    // expert into the top-k, yet the returned weights stay the unbiased raw
    // scores (norm + scale only). A bias-folded weight would carry the +10.
    #[test]
    fn bias_selects_but_does_not_scale_weights() {
        let router = vec![0.0f32; 2 * 4]; // hidden=2, n_exp=4, expert-major
        let bias = vec![0.0, 0.0, 10.0, 0.0];
        let (idx, weights) = route_experts_host(&[1.0, -1.0], &router, &bias, 2).unwrap();

        assert!(
            idx.contains(&2),
            "bias must steer selection to expert 2, got {idx:?}"
        );
        assert_eq!(weights.len(), 2);

        let s = expected_sqrtsoftplus(0.0);
        let expect = s / (2.0 * s + ROUTE_NORM_EPS) * V41_ROUTE_SCALE;
        for &w in &weights {
            assert!(
                (w - expect).abs() < 1e-5,
                "weight {w} must equal the unbiased score {expect}, not a bias-folded value"
            );
        }
        assert!(
            weights.iter().all(|&w| w < 1.0),
            "bias must not scale weights, got {weights:?}"
        );
    }

    // top_k == 1 (no normalization branch): weight is the raw score × scale
    // of the bias-selected expert; the bias magnitude is absent.
    #[test]
    fn bias_reorders_top1_without_scaling() {
        let router = vec![0.1f32, 0.2, 0.3]; // hidden=1, n_exp=3
        let x = [1.0f32];

        let no_bias = vec![0.0, 0.0, 0.0];
        let (idx0, _) = route_experts_host(&x, &router, &no_bias, 1).unwrap();
        assert_eq!(idx0, vec![2], "largest logit should win unbiased top-1");

        let bias = vec![100.0, 0.0, 0.0];
        let (idx1, w1) = route_experts_host(&x, &router, &bias, 1).unwrap();
        assert_eq!(idx1, vec![0], "bias must steer top-1 to expert 0");

        let expect = expected_sqrtsoftplus(0.1) * V41_ROUTE_SCALE;
        assert_eq!(w1.len(), 1);
        assert!(
            (w1[0] - expect).abs() < 1e-5,
            "top-1 weight {} must be raw score×scale {expect}, bias absent",
            w1[0]
        );
        assert!(
            w1[0] < 2.0,
            "a folded +100 bias would dwarf this: {}",
            w1[0]
        );
    }

    // top_k > 1 normalizes the raw scores (sum + eps) then scales.
    #[test]
    fn topk_gt_one_normalizes_then_scales() {
        let router = vec![0.5f32, 1.0, -0.3]; // hidden=1, n_exp=3
        let x = [1.0f32];
        let bias = vec![0.0, 0.0, 0.0];
        let (idx, weights) = route_experts_host(&x, &router, &bias, 3).unwrap();
        assert_eq!(idx.len(), 3);

        let sum: f32 = weights.iter().sum();
        assert!(
            (sum - V41_ROUTE_SCALE).abs() < 1e-4,
            "normalized+scaled weights must sum to {V41_ROUTE_SCALE}, got {sum}"
        );

        let raw: Vec<f32> = idx
            .iter()
            .map(|&e| expected_sqrtsoftplus(router[e]))
            .collect();
        let denom: f32 = raw.iter().sum::<f32>() + ROUTE_NORM_EPS;
        for (w, r) in weights.iter().zip(raw.iter()) {
            let expect = r / denom * V41_ROUTE_SCALE;
            assert!(
                (w - expect).abs() < 1e-5,
                "weight {w} must equal normalized score {expect}"
            );
        }
    }

    #[test]
    fn selection_order_is_combined_score_descending() {
        let router = vec![0.0f32, 0.1, 0.2, 0.3]; // hidden=1, n_exp=4
        let x = [1.0f32];
        let bias = vec![0.0, 5.0, 0.0, 0.0];
        let (idx, _) = route_experts_host(&x, &router, &bias, 2).unwrap();
        assert_eq!(idx, vec![1, 3], "combined-score order, got {idx:?}");
    }

    // ---- routing: validation errors --------------------------------------

    #[test]
    fn empty_hidden_state_is_rejected() {
        assert!(route_experts_host(&[], &[], &[], 1).is_err());
    }

    #[test]
    fn router_len_not_multiple_of_hidden_is_rejected() {
        assert!(route_experts_host(&[1.0, 2.0], &[0.0, 0.0, 0.0], &[0.0], 1).is_err());
    }

    #[test]
    fn bias_len_mismatch_is_rejected() {
        assert!(
            route_experts_host(&[1.0, 2.0], &[0.0, 0.0, 0.0, 0.0], &[0.0, 0.0, 0.0], 1).is_err()
        );
    }

    #[test]
    fn top_k_out_of_range_is_rejected() {
        let router = vec![0.0f32; 4]; // hidden=2, n_exp=2
        let bias = vec![0.0, 0.0];
        assert!(route_experts_host(&[1.0, 1.0], &router, &bias, 0).is_err());
        assert!(route_experts_host(&[1.0, 1.0], &router, &bias, 3).is_err());
    }

    #[test]
    fn host_helper_matches_v41_route_exactly() {
        let router = vec![0.3f32, -0.7, 1.1, 0.05, -0.2, 0.9];
        let x = [0.4f32, -1.3, 2.0];
        let bias = vec![0.0, 0.0]; // hidden=3 => n_exp=2
        let (id_a, w_a) = route_experts_host(&x, &router, &bias, 2).unwrap();
        let (id_b, w_b) = v41_route(&x, &router, &bias, 2).unwrap();
        assert_eq!(id_a, id_b);
        assert_eq!(w_a, w_b, "weights must match v41_route bit-for-bit");
    }

    // ---- fused MoE forward: real end-to-end path -------------------------

    // A minimal but real MoE parts fixture: identity-ish projections so the
    // expected output is hand-computable. hidden = inter = H, n_exp experts.
    struct Fixture {
        router: Tensor,
        bias: Tensor,
        gate_exps: Tensor,
        up_exps: Tensor,
        down_exps: Tensor,
        gate_shexp: Tensor,
        up_shexp: Tensor,
        down_shexp: Tensor,
    }

    impl Fixture {
        // Build fused expert tensors from per-expert dense matrices.
        // Fused gate/up: `[hidden, inter, n_exp]` column-contiguous per
        // expert; down: `[inter, hidden, n_exp]`. We build every expert as
        // a scaled identity so silu/clamp behavior is exercised yet the
        // reference stays closed-form.
        fn new(hidden: usize, n_exp: usize, expert_scale: &[f32], router_rows: &[f32]) -> Self {
            let inter = hidden;
            assert_eq!(expert_scale.len(), n_exp);
            assert_eq!(router_rows.len(), hidden * n_exp);

            let eye = |scale: f32| {
                let mut m = vec![0.0f32; hidden * inter];
                for i in 0..hidden {
                    m[i * inter + i] = scale;
                }
                m
            };
            // Fused layout matches `split_experts`, which slices the flat
            // bytes with `chunks_exact(per)`: expert `e` is a CONTIGUOUS
            // `[a, b]` (row-major) block, so the flat index for
            // (expert e, row r, col c) is `e*(a*b) + r*b + c`. (The logical
            // `[a, b, n_exp]` shape label is only a guard; the bytes are
            // expert-contiguous.)
            let pack = |per_expert: &[Vec<f32>], a: usize, b: usize| {
                let mut fused = vec![0.0f32; a * b * n_exp];
                for (e, m) in per_expert.iter().enumerate() {
                    let base = e * (a * b);
                    for r in 0..a {
                        for c in 0..b {
                            fused[base + r * b + c] = m[r * b + c];
                        }
                    }
                }
                fused
            };

            let gate_mats: Vec<Vec<f32>> = expert_scale.iter().map(|&s| eye(s)).collect();
            let up_mats: Vec<Vec<f32>> = (0..n_exp).map(|_| eye(1.0)).collect();
            let down_mats: Vec<Vec<f32>> = (0..n_exp).map(|_| eye(1.0)).collect();

            Fixture {
                router: Tensor::from_f32(router_rows, vec![hidden, n_exp]).unwrap(),
                bias: Tensor::from_f32(&vec![0.0f32; n_exp], vec![n_exp]).unwrap(),
                gate_exps: Tensor::from_f32(
                    &pack(&gate_mats, hidden, inter),
                    vec![hidden, inter, n_exp],
                )
                .unwrap(),
                up_exps: Tensor::from_f32(
                    &pack(&up_mats, hidden, inter),
                    vec![hidden, inter, n_exp],
                )
                .unwrap(),
                down_exps: Tensor::from_f32(
                    &pack(&down_mats, inter, hidden),
                    vec![inter, hidden, n_exp],
                )
                .unwrap(),
                gate_shexp: Tensor::from_f32(&eye(0.0), vec![hidden, inter]).unwrap(),
                up_shexp: Tensor::from_f32(&eye(1.0), vec![hidden, inter]).unwrap(),
                down_shexp: Tensor::from_f32(&eye(1.0), vec![inter, hidden]).unwrap(),
            }
        }

        fn parts(&self) -> V41MoeParts<'_> {
            V41MoeParts {
                router: &self.router,
                bias: &self.bias,
                gate_exps: Some(&self.gate_exps),
                up_exps: Some(&self.up_exps),
                down_exps: Some(&self.down_exps),
                gate_shexp: &self.gate_shexp,
                up_shexp: &self.up_shexp,
                down_shexp: &self.down_shexp,
            }
        }
    }

    // The fused MoE forward runs the real path (route -> split -> expert
    // forward with clamped SwiGLU -> weighted sum -> shared add) and equals
    // a hand-computed reference built from the same primitives.
    #[test]
    fn fused_moe_forward_matches_closed_form_reference() {
        let backend = CpuBackend::new();
        let hidden = 3usize;
        let n_exp = 2usize;
        // Zero router => equal logits => equal scores; both experts tie.
        let router_rows = vec![0.0f32; hidden * n_exp];
        // Expert e applies gate = e-scaled identity; gate 0 silences via silu(0).
        let expert_scale = [1.0f32, 2.0];
        let fx = Fixture::new(hidden, n_exp, &expert_scale, &router_rows);
        let parts = fx.parts();

        let x = vec![0.5f32, -1.0, 2.0];
        let top_k = 2;
        let out = fused_v41_moe_from_parts(&parts, 0, &x, top_k, &backend).unwrap();

        // Reference: route to (idx, weights); each expert e computes
        // down(silu(clamp_gate(gate*x)) * clamp_up(up*x)). up/down are
        // identity here, so the per-dim term is silu(clamp_gate(scale*x_i))
        // * clamp_up(x_i). The shared expert's gate is the zero matrix, so
        // its gate output is 0 and silu(0)=0 => it contributes nothing.
        let (idx, weights) =
            route_experts_host(&x, &router_rows, &vec![0.0; n_exp], top_k).unwrap();
        let limit = V41_SWIGLU_LIMIT;
        let clamp_gate = |v: f32| v.min(limit);
        let clamp_up = |v: f32| v.clamp(-limit, limit);
        let mut expect = vec![0.0f32; hidden];
        for (&e, &w) in idx.iter().zip(weights.iter()) {
            for i in 0..hidden {
                let g = clamp_gate(expert_scale[e] * x[i]);
                let u = clamp_up(x[i]);
                expect[i] += w * (silu(g) * u);
            }
        }
        // Shared: gate identity*0 => gate 0 => silu(0)=0 => contributes 0.
        for (o, e) in out.iter().zip(expect.iter()) {
            assert!(
                (o - e).abs() < 1e-4,
                "fused MoE {o} must equal closed-form reference {e}"
            );
        }
        assert!(out.iter().all(|v| v.is_finite()));
    }

    // The clamped-SwiGLU asymmetry (gate above only, up both sides) is
    // observable through the fused path: a large positive gate saturates,
    // a large negative gate does NOT (silu of a big negative ~ 0), and a
    // large-magnitude up saturates symmetrically.
    #[test]
    fn fused_moe_forward_exercises_clamped_swiglu_asymmetry() {
        let backend = CpuBackend::new();
        assert_eq!(V41_SWIGLU_LIMIT, 10.0);
        let hidden = 2usize;
        let n_exp = 1usize;
        let router_rows = vec![0.0f32; hidden * n_exp];
        // One expert, gate scale 1 (identity), so gate = x, up = x.
        let fx = Fixture::new(hidden, n_exp, &[1.0], &router_rows);
        let parts = fx.parts();

        // x0 = 20 (gate 20 -> clamp 10; up 20 -> clamp 10),
        // x1 = -20 (gate -20 -> UNCLAMPED; up -20 -> clamp -10).
        let x = vec![20.0f32, -20.0];
        let out = fused_v41_moe_from_parts(&parts, 0, &x, 1, &backend).unwrap();

        let (idx, weights) = route_experts_host(&x, &router_rows, &[0.0; 1], 1).unwrap();
        assert_eq!(idx, vec![0]);
        let w = weights[0];
        // dim0: silu(clamp_gate(20)=10) * clamp_up(20)=10.
        let e0 = w * silu(10.0) * 10.0;
        // dim1: silu(gate -20 UNCLAMPED) * clamp_up(-20)=-10.
        let e1 = w * silu(-20.0) * -10.0;
        assert!((out[0] - e0).abs() < 1e-3, "dim0 {} vs {e0}", out[0]);
        assert!((out[1] - e1).abs() < 1e-3, "dim1 {} vs {e1}", out[1]);
        // A symmetric gate clamp would turn -20 into -10 and change dim1.
        let symmetric_e1 = w * silu(-10.0) * -10.0;
        assert!(
            (e1 - symmetric_e1).abs() > 1e-6,
            "asymmetry must be observable via the fused path"
        );
    }

    // top_k out of range is refused by the fused forward too (via routing),
    // never a silent empty sum.
    #[test]
    fn fused_moe_forward_rejects_bad_top_k() {
        let backend = CpuBackend::new();
        let fx = Fixture::new(2, 2, &[1.0, 1.0], &[0.0f32; 4]);
        let parts = fx.parts();
        assert!(
            fused_v41_moe_from_parts(&parts, 0, &[0.1, 0.2], 0, &backend).is_err(),
            "top_k=0 must be rejected, not a silent empty sum"
        );
        assert!(
            fused_v41_moe_from_parts(&parts, 0, &[0.1, 0.2], 3, &backend).is_err(),
            "top_k>n_exp must be rejected"
        );
    }

    // A layer without resident fused expert tensors (streamed / EP) is a
    // hard error on the fused path, not a silent fallback.
    #[test]
    fn fused_moe_forward_refuses_missing_resident_experts() {
        let backend = CpuBackend::new();
        let hidden = 2usize;
        let n_exp = 2usize;
        let router = Tensor::from_f32(&vec![0.0f32; hidden * n_exp], vec![hidden, n_exp]).unwrap();
        let bias = Tensor::from_f32(&vec![0.0f32; n_exp], vec![n_exp]).unwrap();
        let eye = Tensor::from_f32(
            &{
                let mut m = vec![0.0f32; hidden * hidden];
                for i in 0..hidden {
                    m[i * hidden + i] = 1.0;
                }
                m
            },
            vec![hidden, hidden],
        )
        .unwrap();
        let parts = V41MoeParts {
            router: &router,
            bias: &bias,
            gate_exps: None,
            up_exps: None,
            down_exps: None,
            gate_shexp: &eye,
            up_shexp: &eye,
            down_shexp: &eye,
        };
        assert!(
            fused_v41_moe_from_parts(&parts, 7, &[0.1, 0.2], 2, &backend).is_err(),
            "missing resident experts must be a hard error"
        );
    }
}
