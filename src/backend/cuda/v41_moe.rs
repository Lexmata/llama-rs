//! Host-side DeepSeek V4.1 MoE routing for the fused CUDA forward path
//! (CAI-65).
//!
//! The fused GPU engine computes attention and the shared/dense parts on
//! device, but the sparse router decision — "which experts, at what
//! weights" — is a tiny top-k over `n_experts` scalars that is cheaper and
//! far easier to keep bit-for-bit identical to the CPU path when done on
//! the host over the downloaded router logits. This module is that bridge.
//!
//! The single source of truth for the math is
//! [`crate::model::deepseek_v41::v41_route`]; this module delegates to it
//! rather than forking the arithmetic, so the fused path can never drift
//! from the CPU reference. The wrapper exists so the CUDA engine has a
//! clearly named, feature-local entry point (and so the routing contract
//! is pinned by tests that live next to the GPU code that depends on it).
//!
//! Two invariants are load-bearing for the fused path and are pinned by
//! the tests below, mirroring the CPU `router_bias_picks_not_weights` and
//! `swiglu_limit_clamps_up_both_sides_gate_above_only` expectations:
//!
//! 1. The `exp_probs_b` bias **selects** experts but never **scales** the
//!    returned weights (the weights are the unbiased raw scores, then a
//!    `top_k > 1` normalization, then `× V41_ROUTE_SCALE`).
//! 2. The clamped SwiGLU limit clamps `up` on **both** sides
//!    (`[-limit, +limit]`) but `gate` from **above only**
//!    (`(-inf, +limit]`).

use crate::model::ModelResult;
use crate::model::deepseek_v41::v41_route;

/// Router decision for one token: given the dequantized router weights
/// (`ffn_gate_inp` in expert-major order, i.e. expert `e` occupies
/// `router[e * hidden .. (e + 1) * hidden]`, matching the GGUF
/// `[hidden, n_experts]` flat layout), the `exp_probs_b` selection `bias`,
/// and `top_k`, return the selected `(expert_ids, weights)`.
///
/// This is the entry point a fused forward calls after downloading the
/// per-token router logits' inputs. The result is **identical** to
/// [`v41_route`]: same selection, same normalization, same scale. The
/// bias steers selection only — it is never folded into the returned
/// weights.
///
/// # Errors
///
/// Propagates [`v41_route`]'s validation errors: empty hidden state, a
/// `router` length that is not a multiple of `hidden`, a `bias` length
/// that disagrees with the derived expert count, or a `top_k` outside
/// `[1, n_experts]`.
//
// On-demand by design: this is the fused engine's routing entry point.
// The fused forward in `v41_gpu.rs` is being wired concurrently (CAI-65);
// until that call lands, the helper is exercised only by the pinning
// tests below, so tolerate the interim unused-symbol warning rather than
// leaving the routing contract untested.
#[allow(dead_code)]
pub(crate) fn route_experts_host(
    x: &[f32],
    router: &[f32],
    bias: &[f32],
    top_k: usize,
) -> ModelResult<(Vec<usize>, Vec<f32>)> {
    v41_route(x, router, bias, top_k)
}

/// Clamped-SwiGLU activation for one intermediate lane, matching the
/// DeepSeek V4.1 `Expert.forward` semantics (see
/// [`crate::model::moe`]'s expert forward and the V4.1 `swiglu_limit`).
///
/// The asymmetry is intentional and the whole point of the fused-path
/// pinning test: `up` is clamped to `[-limit, +limit]` (an unbounded
/// negative `up` would flip the sign of the product), while `gate` is
/// clamped from above only, to `(-inf, +limit]` (a very negative gate is
/// already silenced by `silu`, so a lower clamp would change nothing).
///
/// A `limit <= 0.0` disables the clamp entirely, exactly like the
/// reference and the CPU `MoeExpert` (`swiglu_limit <= 0.0`).
///
/// Returns `silu(clamp_gate(gate)) * clamp_up(up)`.
//
// On-demand by design: the fused per-expert kernel wiring in `v41_gpu.rs`
// (CAI-65) will consume this; until then it is pinned by the tests below.
#[allow(dead_code)]
pub(crate) fn clamped_swiglu(gate: f32, up: f32, limit: f32) -> f32 {
    let (gate_c, up_c) = if limit > 0.0 {
        (gate.min(limit), up.clamp(-limit, limit))
    } else {
        (gate, up)
    };
    silu(gate_c) * up_c
}

/// SiLU (a.k.a. swish): `x * sigmoid(x)`. Kept private and shared by the
/// clamped-SwiGLU helper so the activation is defined in exactly one place.
#[allow(dead_code)]
#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::deepseek_v41::{V41_ROUTE_SCALE, V41_SWIGLU_LIMIT};

    // Documented private literals from `deepseek_v41` we reproduce here so
    // the hand-computed assertions do not depend on private items. These
    // MUST stay equal to the reference's `V41_ROUTE_NORM_EPS` and
    // `V41_SOFTPLUS_LINEAR_THRESHOLD`.
    const ROUTE_NORM_EPS: f32 = 1e-20;
    const SOFTPLUS_LINEAR_THRESHOLD: f32 = 20.0;

    /// Independent re-derivation of `v41_sqrtsoftplus` used only to
    /// hand-compute expected values in these tests. If this and the
    /// reference ever disagree, the delegating tests below catch it.
    fn expected_sqrtsoftplus(logit: f32) -> f32 {
        let softplus = if logit > SOFTPLUS_LINEAR_THRESHOLD {
            logit
        } else {
            (1.0 + logit.exp()).ln()
        };
        softplus.sqrt()
    }

    // ---- routing: bias selects, never scales -----------------------------

    // Mirrors the CPU `router_bias_picks_not_weights`: a huge bias on one
    // expert must pull it into the top-k, yet the returned weights stay the
    // unbiased raw scores (norm + scale only). A bias-folded weight would
    // carry the +10 and blow past 1.0.
    #[test]
    fn bias_selects_but_does_not_scale_weights() {
        // hidden=2, n_exp=4, expert-major zero router => every logit 0.
        let router = vec![0.0f32; 2 * 4];
        let bias = vec![0.0, 0.0, 10.0, 0.0];
        let (idx, weights) = route_experts_host(&[1.0, -1.0], &router, &bias, 2).unwrap();

        assert!(
            idx.contains(&2),
            "bias must steer selection to expert 2, got {idx:?}"
        );
        assert_eq!(weights.len(), 2);

        // Equal raw scores s = sqrt(ln 2); top-2 norm then ×scale.
        let s = expected_sqrtsoftplus(0.0);
        let expect = s / (2.0 * s + ROUTE_NORM_EPS) * V41_ROUTE_SCALE;
        for &w in &weights {
            assert!(
                (w - expect).abs() < 1e-5,
                "weight {w} must equal the unbiased score {expect}, not a bias-folded value"
            );
        }
        // The +10 bias never leaks into a weight.
        assert!(
            weights.iter().all(|&w| w < 1.0),
            "bias must not scale weights, got {weights:?}"
        );
    }

    // Even when the bias reorders selection AND we ask for top_k=1 (no
    // normalization branch), the returned weight is the raw score × scale
    // of the *bias-selected* expert — the bias magnitude itself is absent.
    #[test]
    fn bias_reorders_top1_without_scaling() {
        // hidden=1, n_exp=3, expert-major. Distinct logits so scores differ.
        // router[e] = weight for expert e; x = [1.0] => logit_e = router[e].
        let router = vec![0.1f32, 0.2, 0.3];
        let x = [1.0f32];

        // Without bias, expert 2 (largest logit) would win top-1.
        let no_bias = vec![0.0, 0.0, 0.0];
        let (idx0, _) = route_experts_host(&x, &router, &no_bias, 1).unwrap();
        assert_eq!(idx0, vec![2], "largest logit should win unbiased top-1");

        // A big bias on expert 0 must flip the selection to expert 0.
        let bias = vec![100.0, 0.0, 0.0];
        let (idx1, w1) = route_experts_host(&x, &router, &bias, 1).unwrap();
        assert_eq!(idx1, vec![0], "bias must steer top-1 to expert 0");

        // top_k == 1 => no normalization; weight is raw score × scale of
        // expert 0, computed from its logit 0.1 — NOT the +100 bias.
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

    // top_k > 1 normalizes the raw scores (sum + eps) then scales; the
    // returned weights sum to V41_ROUTE_SCALE (within eps).
    #[test]
    fn topk_gt_one_normalizes_then_scales() {
        // hidden=1, n_exp=3, non-degenerate logits.
        let router = vec![0.5f32, 1.0, -0.3];
        let x = [1.0f32];
        let bias = vec![0.0, 0.0, 0.0];
        let (idx, weights) = route_experts_host(&x, &router, &bias, 3).unwrap();
        assert_eq!(idx.len(), 3);
        assert_eq!(weights.len(), 3);

        let sum: f32 = weights.iter().sum();
        assert!(
            (sum - V41_ROUTE_SCALE).abs() < 1e-4,
            "normalized+scaled weights must sum to {V41_ROUTE_SCALE}, got {sum}"
        );

        // Each weight equals raw_score/denom × scale.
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

    // Selection order follows scores+bias descending; the returned ids are
    // ordered highest-combined-first, and weights track the ids position.
    #[test]
    fn selection_order_is_combined_score_descending() {
        // hidden=1, n_exp=4. Logits ascending by index; a bias on index 1
        // lifts it above index 3.
        let router = vec![0.0f32, 0.1, 0.2, 0.3];
        let x = [1.0f32];
        let bias = vec![0.0, 5.0, 0.0, 0.0];
        let (idx, _) = route_experts_host(&x, &router, &bias, 2).unwrap();
        // combined: e0=s(0), e1=s(0.1)+5, e2=s(0.2), e3=s(0.3).
        // e1 is far the largest; next largest combined is e3 (0.3).
        assert_eq!(idx, vec![1, 3], "combined-score order, got {idx:?}");
    }

    // ---- routing: validation errors --------------------------------------

    #[test]
    fn empty_hidden_state_is_rejected() {
        let err = route_experts_host(&[], &[], &[], 1);
        assert!(err.is_err(), "empty hidden state must be an error");
    }

    #[test]
    fn router_len_not_multiple_of_hidden_is_rejected() {
        // hidden=2 but router len 3 is not a multiple of 2.
        let err = route_experts_host(&[1.0, 2.0], &[0.0, 0.0, 0.0], &[0.0], 1);
        assert!(err.is_err(), "ragged router length must be an error");
    }

    #[test]
    fn bias_len_mismatch_is_rejected() {
        // hidden=2, router => n_exp=2, but bias has 3 entries.
        let err = route_experts_host(&[1.0, 2.0], &[0.0, 0.0, 0.0, 0.0], &[0.0, 0.0, 0.0], 1);
        assert!(err.is_err(), "bias/n_exp mismatch must be an error");
    }

    #[test]
    fn top_k_out_of_range_is_rejected() {
        // n_exp=2; top_k 0 and 3 are both invalid.
        let router = vec![0.0f32; 4]; // hidden=2, n_exp=2
        let bias = vec![0.0, 0.0];
        assert!(
            route_experts_host(&[1.0, 1.0], &router, &bias, 0).is_err(),
            "top_k=0 must be rejected"
        );
        assert!(
            route_experts_host(&[1.0, 1.0], &router, &bias, 3).is_err(),
            "top_k>n_exp must be rejected"
        );
    }

    // The host helper is byte-for-byte the CPU `v41_route` — assert exact
    // equality on a non-trivial case so the delegation can never silently
    // diverge.
    #[test]
    fn host_helper_matches_v41_route_exactly() {
        let router = vec![0.3f32, -0.7, 1.1, 0.05, -0.2, 0.9];
        let x = [0.4f32, -1.3, 2.0];
        let bias = vec![0.0, 0.0]; // hidden=3 => n_exp=2
        let (id_a, w_a) = route_experts_host(&x, &router, &bias, 2).unwrap();
        let (id_b, w_b) = v41_route(&x, &router, &bias, 2).unwrap();
        assert_eq!(id_a, id_b, "ids must match v41_route exactly");
        assert_eq!(w_a, w_b, "weights must match v41_route bit-for-bit");
    }

    // ---- clamped SwiGLU: up both sides, gate above only ------------------

    // Mirrors the CPU `swiglu_limit_clamps_up_both_sides_gate_above_only`
    // at the scalar-activation level: positive gate/up clamp to the limit,
    // and a very negative gate passes through UNCLAMPED (max-only), while a
    // very negative up is clamped to -limit.
    #[test]
    fn clamped_swiglu_up_both_sides_gate_above_only() {
        let limit = V41_SWIGLU_LIMIT;
        assert_eq!(limit, 10.0);

        // gate 20 -> clamped to 10; up 20 -> clamped to 10.
        let o = clamped_swiglu(20.0, 20.0, limit);
        assert!(
            (o - silu(10.0) * 10.0).abs() < 1e-4,
            "gate/up both clamp: {o}"
        );

        // up -20 -> clamped to -10 (lower clamp active on up).
        let o = clamped_swiglu(0.0, -20.0, limit);
        assert!((o - silu(0.0) * -10.0).abs() < 1e-4, "up lower-clamps: {o}");

        // gate -20 -> passes UNCLAMPED (gate is max-only). Deleting the
        // asymmetry (symmetric gate clamp) would turn -20 into -10 and
        // change silu(gate); we assert the unclamped value.
        let o = clamped_swiglu(-20.0, 10.0, limit);
        assert!(
            (o - silu(-20.0) * 10.0).abs() < 1e-4,
            "negative gate must pass unclamped: {o}"
        );
        // And prove it differs from what a symmetric gate clamp would give.
        let symmetric = silu(-10.0) * 10.0;
        assert!(
            (o - symmetric).abs() > 1e-6,
            "asymmetry must be observable vs symmetric gate clamp"
        );
    }

    // Values already inside the band are untouched.
    #[test]
    fn clamped_swiglu_passes_in_band_values() {
        let limit = 10.0;
        let o = clamped_swiglu(2.0, -3.0, limit);
        assert!(
            (o - silu(2.0) * -3.0).abs() < 1e-6,
            "in-band unchanged: {o}"
        );
    }

    // A non-positive limit disables the clamp entirely (reference parity).
    #[test]
    fn clamped_swiglu_nonpositive_limit_disables_clamp() {
        for limit in [0.0f32, -1.0] {
            // Without a clamp, gate 20 and up -20 pass through raw.
            let o = clamped_swiglu(20.0, -20.0, limit);
            assert!(
                (o - silu(20.0) * -20.0).abs() < 1e-3,
                "limit {limit} must disable the clamp: {o}"
            );
        }
    }

    // The gate lower bound is genuinely unbounded: gate at -1000 still runs
    // through silu without saturation from a clamp.
    #[test]
    fn clamped_swiglu_gate_has_no_lower_bound() {
        let o = clamped_swiglu(-1000.0, 5.0, 10.0);
        // silu(-1000) is ~0, so the product is ~0 — but crucially computed
        // from the true gate, not a clamped -10.
        assert!(
            (o - silu(-1000.0) * 5.0).abs() < 1e-6,
            "gate unbounded below: {o}"
        );
        assert!(o.abs() < 1e-3, "silu of a huge negative gate ~ 0: {o}");
    }
}
