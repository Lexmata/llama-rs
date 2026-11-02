//! Mixture of Experts (MoE) support
//!
//! MoE models use a gating/router network to select which expert FFN layers
//! to use for each token. This enables sparse computation where only a subset
//! of experts are activated, allowing for larger model capacity without
//! proportional compute increase.
//!
//! Supports architectures like:
//! - Mixtral (top-2 routing)
//! - Qwen MoE
//! - DeepSeek MoE

use crate::backend::Backend;
use crate::backend::cpu::simd;
use crate::tensor::{DType, Tensor};
use rayon::prelude::*;

/// A2/A3: a fused expert tensor's own encoded expert count (`shape[2]` in
/// the `[in, out, n_experts]` ne-order convention used by both GGUF and
/// SafeTensors fused MoE tensors) disagrees with the count a caller is
/// about to assume.
///
/// Both `loader::load_moe_layer` (non-MLA) and `deepseek::split_experts`'s
/// call site share this exact failure class: extraction/splitting logic
/// that derives its own count from something other than the fused
/// tensor's true shape (a caller-bounded loop, or plain numel
/// divisibility) can silently succeed against a fused tensor that encodes
/// a different expert count, dropping or mis-slicing experts with no
/// diagnostic until a mid-generation panic or wrong-token output. Catching
/// this once, at load time, before any extraction is attempted, closes
/// that gap for both call sites.
pub(crate) struct FusedExpertCountMismatch {
    /// The fused tensor's own `shape[2]`.
    pub encoded: usize,
    /// `shape[0]` also equals `expected` — the tensor is very likely the
    /// legacy expert-axis-first layout (`[n_experts, in, out]`) misread
    /// under the ne-order convention; callers should append a diagnostic
    /// hint for this case.
    pub legacy_axis_first_hint: bool,
}

/// Returns `Some` when a 3D fused tensor's encoded expert count
/// (`shape[2]`) disagrees with `expected`. Non-3D shapes (e.g. an
/// already-flattened tensor) are not this convention and return `None`,
/// leaving validation to whatever the caller does next.
pub(crate) fn check_fused_expert_count(
    shape: &[usize],
    expected: usize,
) -> Option<FusedExpertCountMismatch> {
    if shape.len() != 3 {
        return None;
    }
    let encoded = shape[2];
    if encoded == expected {
        return None;
    }
    Some(FusedExpertCountMismatch {
        encoded,
        legacy_axis_first_hint: shape[0] == expected,
    })
}

/// Shared diagnostic suffix appended when `legacy_axis_first_hint` fires.
pub(crate) const LEGACY_AXIS_FIRST_HINT: &str = "; tensor appears to be expert-axis-first ([n_experts, ...]); expected ne-order ([in, out, n_experts])";

/// Slice one layer's owned experts for a contiguous global range straight
/// from the GGUF's memory-mapped bytes — the SINGLE range-loading path for
/// V41 expert-parallel (Plan 3), shared by the expert worker
/// (`distributed::expert_shard::load_expert_range`, which owns its range
/// and serves it over gRPC) and the coordinator's local range
/// (`deepseek_v41::build_deepseek_v41_model_for_expert_parallel`).
///
/// The fused `blk.{layer}.ffn_{gate,up,down}_exps` tensors are never
/// materialized — not even transiently: each owned expert is an owned copy
/// of its own mmap byte range via `TensorSpec::expert_slice_major` (the
/// same equal-chunk math as `deepseek::split_experts`, mixed quant block
/// sizes included — only the stamped per-expert `[in, out]` shape differs,
/// cross-checked against the byte length). GGUF flat bytes are never
/// reordered.
///
/// Returns the owned [`MoeExpert`]s for global ids `start..end`, in order.
/// Missing/misshapen fused tensors and undecodable ranges fail as `Err`
/// naming the layer, tensor, and expert; callers map into their own error
/// type. Range validity (`end > start`, `end <= n_experts`) is
/// caller-checked so each side keeps its own CLI/config-facing wording.
//
// `too_many_arguments` allowed: one call-site bundle (GGUF + layer +
/// range + geometry + expert flags), mirroring the `v41_split_one_expert`
/// bundle; folding would just move the same params down.
#[allow(clippy::too_many_arguments)]
#[cfg(feature = "distributed")]
pub(crate) fn load_owned_expert_range(
    gguf: &crate::gguf::GgufFile,
    layer_idx: usize,
    start: u32,
    end: u32,
    n_experts: u32,
    hidden: usize,
    inter: usize,
    use_gelu: bool,
    swiglu_limit: f32,
) -> Result<Vec<MoeExpert>, String> {
    let p = format!("blk.{layer_idx}");
    // Per-projection owned experts for the range, copied straight from
    // each fused tensor's mmap byte ranges.
    let mut proj_experts: Vec<Vec<Tensor>> = Vec::with_capacity(3);
    for proj in ["ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"] {
        let name = format!("{p}.{proj}");
        let spec = gguf
            .tensor_spec(&name)
            .ok_or_else(|| format!("blk.{layer_idx}: fused tensor '{name}' is missing"))?;
        // Confirm the fused tensor really encodes `n_experts` before
        // slicing: `expert_slice_major` accepts EITHER axis, and a file
        // whose NEITHER axis matches must fail named, not mis-slice.
        let shape = spec.shape.clone();
        if shape.len() != 3 || (shape[0] as u32 != n_experts && shape[2] as u32 != n_experts) {
            return Err(format!(
                "blk.{layer_idx}: fused tensor '{name}' shape {shape:?} encodes neither expert-major nor GGUF order for {n_experts} experts"
            ));
        }
        let mut owned = Vec::with_capacity(end.saturating_sub(start) as usize);
        for id in start..end {
            let sub = spec
                .expert_slice_major(id as usize, n_experts as usize)
                .map_err(|e| {
                    format!("blk.{layer_idx}: cannot slice expert {id} of '{name}': {e}")
                })?;
            let bytes = gguf
                .tensor_slice(sub.shard, sub.offset, sub.len)
                .ok_or_else(|| {
                    format!("blk.{layer_idx}: expert {id} byte range of '{name}' is out of bounds")
                })?;
            let mut t = Tensor::new(bytes.to_vec(), sub.shape.clone(), sub.dtype).map_err(|e| {
                format!("blk.{layer_idx}: expert {id} tensor of '{name}' is undecodable: {e}")
            })?;
            t.set_name(sub.name.clone());
            owned.push(t);
        }
        proj_experts.push(owned);
    }
    let [gate, up, down]: [Vec<Tensor>; 3] = proj_experts
        .try_into()
        .map_err(|_| format!("blk.{layer_idx}: internal error building expert projections"))?;
    // The stamped shapes are the contract with `MoeExpert::forward`:
    // gate/up `[hidden, inter]`, down `[inter, hidden]`.
    let mut out = Vec::with_capacity(end.saturating_sub(start) as usize);
    for (i, ((g, u), d)) in gate.into_iter().zip(up).zip(down).enumerate() {
        let id = start + i as u32;
        if g.shape() != [hidden, inter] || u.shape() != [hidden, inter] {
            return Err(format!(
                "blk.{layer_idx}: expert {id} gate/up shape {:?}/{:?} is not [{hidden}, {inter}]",
                g.shape(),
                u.shape()
            ));
        }
        if d.shape() != [inter, hidden] {
            return Err(format!(
                "blk.{layer_idx}: expert {id} down shape {:?} is not [{inter}, {hidden}]",
                d.shape()
            ));
        }
        out.push(MoeExpert {
            gate_proj: g,
            up_proj: u,
            down_proj: d,
            use_gelu,
            swiglu_limit,
        });
    }
    Ok(out)
}

/// A3: DeepSeek's fused expert tensors may be either expert-major
/// (`shape[0] == n_experts`) or ne-order (`shape[2] == n_experts`) — see
/// `TensorSpec::expert_slice_major`'s auto-detection, which the streaming
/// path already relies on. `split_experts` (the non-streaming/resident
/// path) has no equivalent check at all: it derives its per-expert split
/// purely from `numel`/`n_experts` divisibility, with no signal from the
/// tensor's own shape, so a fused tensor whose real encoded count
/// disagrees with the caller's `n_experts` but is still evenly divisible
/// would silently produce wrongly-shaped per-expert chunks. Returns `Some`
/// (mismatch) only when NEITHER axis agrees with `expected` — either axis
/// matching is a legitimate DeepSeek layout, not an error.
pub(crate) fn check_fused_expert_count_either_axis(
    shape: &[usize],
    expected: usize,
) -> Option<FusedExpertCountMismatch> {
    if shape.len() != 3 {
        return None;
    }
    if shape[0] == expected || shape[2] == expected {
        return None;
    }
    Some(FusedExpertCountMismatch {
        encoded: shape[2],
        legacy_axis_first_hint: false,
    })
}

/// MoE configuration
#[derive(Debug, Clone)]
pub struct MoeConfig {
    /// Number of experts
    pub num_experts: usize,
    /// Number of experts to route to per token (top-k)
    pub num_experts_per_token: usize,
    /// Hidden dimension of experts
    pub expert_hidden_dim: usize,
    /// Whether to use shared experts (in addition to routed experts)
    pub num_shared_experts: usize,
    /// Auxiliary load balancing loss coefficient
    pub aux_loss_coef: f32,
    /// Whether to normalize router logits
    pub normalize_router_logits: bool,
    /// Whether to renormalize the selected top-k routing weights to sum to
    /// 1.0 (HF `norm_topk_prob`). When `false`, the routing weights are the
    /// raw softmax-over-all-experts probabilities for the selected experts
    /// (they do not sum to 1.0). Default `true` matches every previously
    /// supported architecture's behavior.
    pub renormalize_topk: bool,
}

impl Default for MoeConfig {
    fn default() -> Self {
        Self {
            num_experts: 8,
            num_experts_per_token: 2,
            expert_hidden_dim: 14336,
            num_shared_experts: 0,
            aux_loss_coef: 0.01,
            normalize_router_logits: true,
            renormalize_topk: true,
        }
    }
}

impl MoeConfig {
    /// Create a Mixtral-style config (8 experts, top-2 routing)
    pub fn mixtral() -> Self {
        Self {
            num_experts: 8,
            num_experts_per_token: 2,
            expert_hidden_dim: 14336,
            num_shared_experts: 0,
            aux_loss_coef: 0.01,
            normalize_router_logits: true,
            renormalize_topk: true,
        }
    }

    /// Create a DeepSeek-style config with shared experts
    pub fn deepseek(num_experts: usize, num_shared: usize) -> Self {
        Self {
            num_experts,
            num_experts_per_token: 2,
            expert_hidden_dim: 11008,
            num_shared_experts: num_shared,
            aux_loss_coef: 0.01,
            normalize_router_logits: true,
            renormalize_topk: true,
        }
    }
}

/// Expert selection result
#[derive(Debug, Clone)]
pub struct ExpertSelection {
    /// Selected expert indices for each token [batch_size, num_experts_per_token]
    pub indices: Vec<Vec<usize>>,
    /// Routing weights for each selected expert [batch_size, num_experts_per_token]
    pub weights: Vec<Vec<f32>>,
}

/// Router/Gating network for MoE
#[derive(Debug)]
pub struct MoeRouter {
    /// Router weights, flat expert-major: expert `e` occupies
    /// `weight[e*hidden_dim..(e+1)*hidden_dim]`. The declared shape is
    /// `[hidden_dim, num_experts]` (the GGUF `ffn_gate_inp.weight` convention
    /// `from_weight` receives and `route` reads its width from).
    pub weight: Tensor,
    /// Number of experts
    num_experts: usize,
    /// Number of experts to select per token
    top_k: usize,
    /// Whether to normalize logits
    normalize: bool,
    /// Whether to renormalize the selected top-k weights to sum to 1.0
    /// (HF `norm_topk_prob`). See `MoeConfig::renormalize_topk`.
    renormalize_topk: bool,
}

impl MoeRouter {
    /// Create a new router
    pub fn new(
        hidden_dim: usize,
        num_experts: usize,
        top_k: usize,
        normalize: bool,
        renormalize_topk: bool,
    ) -> Self {
        let weight = Tensor::zeros(vec![hidden_dim, num_experts], DType::F32);
        Self {
            weight,
            num_experts,
            top_k,
            normalize,
            renormalize_topk,
        }
    }

    /// Create from existing weight tensor.
    /// Shape convention: `[hidden_dim, num_experts]` where dim 0 is fastest.
    ///
    /// Only a 2-D weight carries an expert count; a 1-D (or scalar) weight is
    /// recorded with a best-effort count here so construction cannot panic, and
    /// [`route`](Self::route) rejects it before any per-expert slice.
    pub fn from_weight(
        weight: Tensor,
        top_k: usize,
        normalize: bool,
        renormalize_topk: bool,
    ) -> Self {
        let shape = weight.shape();
        let num_experts = match shape.len() {
            0 => 0,
            1 => shape[0],
            _ => shape[1],
        };
        Self {
            weight,
            num_experts,
            top_k,
            normalize,
            renormalize_topk,
        }
    }

    /// Number of experts this router selects among (derived from the
    /// router weight's own shape at construction — may disagree with a
    /// separately-loaded expert bank or config value; callers that fuse
    /// multiple independently-declared counts should cross-check them).
    pub fn num_experts(&self) -> usize {
        self.num_experts
    }

    /// Route tokens to experts
    ///
    /// # Arguments
    /// * `hidden_states` - Input tensor `[batch_size, hidden_dim]` or `[hidden_dim]`
    ///
    /// # Returns
    /// Expert selection with indices and weights
    pub fn route(
        &self,
        hidden_states: &Tensor,
    ) -> Result<ExpertSelection, crate::backend::BackendError> {
        // The per-expert slice below assumes the 2-D convention
        // `[hidden_dim, num_experts]`. A 1-D weight makes `shape[0]` do double
        // duty as both width and expert count, so the `e = 1` slice reads past
        // the end; reject it before deriving `hidden_dim` from the shape.
        let w_shape = self.weight.shape();
        if w_shape.len() != 2 {
            return Err(crate::backend::BackendError::InvalidArgument(format!(
                "MoE router weight must be 2-D [hidden_dim, num_experts], got shape {w_shape:?}"
            )));
        }
        if self.top_k > self.num_experts {
            return Err(crate::backend::BackendError::InvalidArgument(format!(
                "MoE router top_k {} exceeds num_experts {}",
                self.top_k, self.num_experts
            )));
        }
        let h_data = hidden_states.as_f32()?;
        let w_data = self.weight.as_f32()?;

        let hidden_dim = w_shape[0];
        let h_shape = hidden_states.shape();

        // Belt-and-braces against a tensor whose buffer is shorter than its
        // declared shape: every `e` slice must stay inside `w_data`.
        if w_data.len() < self.num_experts.saturating_mul(hidden_dim) {
            return Err(crate::backend::BackendError::InvalidArgument(format!(
                "MoE router weight holds {} values, fewer than num_experts {} * hidden_dim \
                 {hidden_dim}",
                w_data.len(),
                self.num_experts
            )));
        }

        // The loop below slices `h_data[..hidden_dim]` and walks a
        // `hidden_dim`-wide stride, both read off the router weight's own
        // `ne0`. A token narrower or wider than the weight (a router whose
        // `ne0` disagrees with the model's `hidden_size`) would panic on the
        // short slice or silently read across tokens. The batched caller
        // checks its rows against `expected_hidden_dim`; the bare `[n_embd]`
        // callers do not, so guard the router itself.
        if h_shape.last() != Some(&hidden_dim) {
            return Err(crate::backend::BackendError::InvalidArgument(format!(
                "MoE router weight expects hidden width {hidden_dim}, got input shape {h_shape:?}"
            )));
        }

        // Handle both batched and unbatched inputs
        let (batch_size, h_offset_stride) = if h_shape.len() == 1 {
            (1, 0)
        } else {
            (h_shape[0], hidden_dim)
        };

        let mut all_indices = Vec::with_capacity(batch_size);
        let mut all_weights = Vec::with_capacity(batch_size);

        for b in 0..batch_size {
            let h_offset = b * h_offset_stride;
            let h_slice = &h_data[h_offset..h_offset + hidden_dim];
            let mut logits = vec![0.0f32; self.num_experts];

            for e in 0..self.num_experts {
                logits[e] = simd::dot_f32(
                    h_slice,
                    &w_data[e * hidden_dim..e * hidden_dim + hidden_dim],
                );
            }

            // Optionally normalize logits
            if self.normalize {
                let max_logit = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                for l in &mut logits {
                    *l -= max_logit;
                }
            }

            // Find top-k experts
            let mut indexed_logits: Vec<(usize, f32)> =
                logits.iter().cloned().enumerate().collect();
            indexed_logits
                .sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

            let top_k_indices: Vec<usize> = indexed_logits[..self.top_k]
                .iter()
                .map(|(i, _)| *i)
                .collect();
            let top_k_logits: Vec<f32> = indexed_logits[..self.top_k]
                .iter()
                .map(|(_, l)| *l)
                .collect();

            // Routing weights for the selected experts.
            let weights: Vec<f32> = if self.renormalize_topk {
                // HF norm_topk_prob=true (default): softmax over the
                // selected top-k logits only. This is mathematically
                // equivalent to computing softmax over all experts and then
                // renormalizing the selected subset to sum to 1.0 (the
                // shared normalizer cancels), so it's expressed directly.
                let max_val = top_k_logits
                    .iter()
                    .cloned()
                    .fold(f32::NEG_INFINITY, f32::max);
                let exp_sum: f32 = top_k_logits.iter().map(|&l| (l - max_val).exp()).sum();
                top_k_logits
                    .iter()
                    .map(|&l| (l - max_val).exp() / exp_sum)
                    .collect()
            } else {
                // HF norm_topk_prob=false: raw softmax-over-ALL-experts
                // probabilities for the selected experts — these do NOT
                // renormalize to sum to 1.0 over the selected subset.
                //
                // C3: always recompute the fold directly from `logits`,
                // rather than special-casing `self.normalize` to skip it
                // (provably a no-op there — `logits`' true max is exactly
                // `0.0` after the subtraction above). The special case
                // saved an O(num_experts) fold at the cost of coupling this
                // branch's correctness to an invariant enforced several
                // lines away; a negligible fold next to the O(num_experts)
                // `exp()` sum immediately below isn't worth that coupling.
                let max_all = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let exp_sum_all: f32 = logits.iter().map(|&l| (l - max_all).exp()).sum();
                top_k_logits
                    .iter()
                    .map(|&l| (l - max_all).exp() / exp_sum_all)
                    .collect()
            };

            all_indices.push(top_k_indices);
            all_weights.push(weights);
        }

        Ok(ExpertSelection {
            indices: all_indices,
            weights: all_weights,
        })
    }
}

/// Single MoE expert (feed-forward network)
///
/// Non-exhaustive: construct via `MoeExpert::new(..)` (then set fields as
/// needed) so future field additions do not break downstream code; struct
/// literals from outside the crate are intentionally unsupported.
#[derive(Debug)]
#[non_exhaustive]
pub struct MoeExpert {
    /// Gate projection [hidden_dim, intermediate_dim]
    pub gate_proj: Tensor,
    /// Up projection [hidden_dim, intermediate_dim]
    pub up_proj: Tensor,
    /// Down projection [intermediate_dim, hidden_dim]
    pub down_proj: Tensor,
    /// Use GELU-tanh activation instead of SiLU
    pub use_gelu: bool,
    /// Clamped-SwiGLU limit (DeepSeek V4 `swiglu_limit`): `up` is clamped
    /// to `[-limit, +limit]` and `gate` to `(-inf, +limit]` before
    /// `silu(gate) * up`. `<= 0.0` disables the clamp (the reference
    /// default), which is the state every non-V4 model leaves it in.
    pub swiglu_limit: f32,
}

/// Clamp values to `[lo, hi]`.
fn clamp_range(values: &mut [f32], lo: f32, hi: f32) {
    for v in values {
        *v = v.clamp(lo, hi);
    }
}

impl MoeExpert {
    /// Create a new expert with GGUF-convention weight shapes [in_features, out_features]
    pub fn new(hidden_dim: usize, intermediate_dim: usize) -> Self {
        Self {
            gate_proj: Tensor::zeros(vec![hidden_dim, intermediate_dim], DType::F32),
            up_proj: Tensor::zeros(vec![hidden_dim, intermediate_dim], DType::F32),
            down_proj: Tensor::zeros(vec![intermediate_dim, hidden_dim], DType::F32),
            use_gelu: false,
            swiglu_limit: 0.0,
        }
    }

    /// Forward pass through expert (SwiGLU activation)
    ///
    /// output = down_proj(silu(gate_proj(x)) * up_proj(x))
    ///
    /// GGUF convention: weight shape is `[in_features, out_features]` (column-major).
    pub fn forward(
        &self,
        x: &Tensor,
        backend: &dyn Backend,
    ) -> Result<Tensor, crate::backend::BackendError> {
        let intermediate_dim = self.gate_proj.shape()[1];
        let hidden_dim = self.down_proj.shape()[1];

        // Gate and up projections: x @ gate_proj, x @ up_proj. Both
        // quantized/half → one `vec_mat_q_pair` (the CPU backend runs them
        // concurrently); `vec_mat` only handles F32, so any F32 projection
        // goes through the per-projection calls.
        let mut gate_out = Tensor::zeros(vec![intermediate_dim], DType::F32);
        let mut up_out = Tensor::zeros(vec![intermediate_dim], DType::F32);
        if self.gate_proj.dtype() != DType::F32 && self.up_proj.dtype() != DType::F32 {
            backend.vec_mat_q_pair(
                x,
                &self.gate_proj,
                &mut gate_out,
                &self.up_proj,
                &mut up_out,
            )?;
        } else {
            for (w, out) in [
                (&self.gate_proj, &mut gate_out),
                (&self.up_proj, &mut up_out),
            ] {
                if w.dtype() == DType::F32 {
                    backend.vec_mat(x, w, out)?;
                } else {
                    backend.vec_mat_q(x, w, out)?;
                }
            }
        }

        // Clamped SwiGLU (DeepSeek V4, `Expert` in the reference
        // `inference/model.py`): the gate clamps BEFORE silu, and only
        // from above. The asymmetry is intentional — reference
        // `Expert.forward` clamps `gate` with `max=limit` only but `up`
        // with `min=-limit, max=limit`: a very negative gate already
        // silences its unit through `silu`, so clamping it would change
        // nothing but cost a branch — while an unbounded negative `up`
        // flips the sign of the product.
        if self.swiglu_limit > 0.0 {
            clamp_range(gate_out.as_f32_mut()?, f32::NEG_INFINITY, self.swiglu_limit);
            clamp_range(up_out.as_f32_mut()?, -self.swiglu_limit, self.swiglu_limit);
        }

        // Apply activation to gate
        let mut gate_act = Tensor::zeros(vec![intermediate_dim], DType::F32);
        if self.use_gelu {
            let src = gate_out.as_f32()?;
            let dst = gate_act.as_f32_mut()?;
            for (d, &x) in dst.iter_mut().zip(src.iter()) {
                *d = 0.5 * x * (1.0 + (0.797_884_6 * (x + 0.044715 * x * x * x)).tanh());
            }
        } else {
            backend.silu(&gate_out, &mut gate_act)?;
        }

        // Element-wise multiply
        let mut intermediate = Tensor::zeros(vec![intermediate_dim], DType::F32);
        backend.mul(&gate_act, &up_out, &mut intermediate)?;

        // Down projection: intermediate @ down_proj
        let mut output = Tensor::zeros(vec![hidden_dim], DType::F32);
        if self.down_proj.dtype() == DType::F32 {
            backend.vec_mat(&intermediate, &self.down_proj, &mut output)?;
        } else {
            backend.vec_mat_q(&intermediate, &self.down_proj, &mut output)?;
        }

        Ok(output)
    }
}

/// Object-safe expert-execution boundary (DeepSeek V4.1 Task 4).
///
/// The layer wiring routes tokens first and then calls `run_experts` with
/// the already-selected indices + weights; HOW the experts run (local and
/// resident in Plan 2, remote in Plan 3) stays behind this trait so the
/// callers never change. `x` is one token's hidden state; the returned
/// vector is the routed weighted sum PLUS the shared-expert contribution.
///
/// The signature is frozen for Plan 3's `RemoteExpertExecutor`: do not add
/// parameters (not even a backend — each impl carries its own).
pub trait ExpertExecutor {
    fn run_experts(
        &self,
        x: &[f32],
        idx: &[usize],
        weights: &[f32],
    ) -> crate::model::error::ModelResult<Vec<f32>>;
}

/// Routed experts: fully resident (default) or streamed from disk on
/// demand through an ExpertStore (spec §1). Dense/shared experts are
/// always resident.
#[derive(Debug)]
pub enum ExpertBank {
    Resident(Vec<MoeExpert>),
    Streamed {
        store: std::sync::Arc<crate::model::streaming::ExpertStore>,
        layer_idx: usize,
        num_experts: usize,
    },
}

impl ExpertBank {
    pub fn len(&self) -> usize {
        match self {
            Self::Resident(v) => v.len(),
            Self::Streamed { num_experts, .. } => *num_experts,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Whether this bank streams experts from disk (vs. resident in RAM).
    pub(crate) fn is_streamed(&self) -> bool {
        matches!(self, ExpertBank::Streamed { .. })
    }

    /// If this bank streams from disk, hand back a clone of its `ExpertStore`
    /// handle plus the layer index it registered under. `None` for a resident
    /// bank. Used by the forward loop's prefetch hooks to reach the store
    /// (mode gate + `prefetch`/`new_generation_epoch` submissions).
    pub(crate) fn streamed_store(
        &self,
    ) -> Option<(std::sync::Arc<crate::model::streaming::ExpertStore>, usize)> {
        match self {
            Self::Resident(_) => None,
            Self::Streamed {
                store, layer_idx, ..
            } => Some((std::sync::Arc::clone(store), *layer_idx)),
        }
    }

    /// Run every routed expert in `ids` on the single-token input `x` and
    /// return each one's output, indexed by selection POSITION (so
    /// `out[p]` is expert `ids[p]`'s output — duplicates included).
    ///
    /// Experts run in parallel. For a streamed bank the compute is
    /// overlapped with the fetch ([`ExpertStore::get_many_with`]): resident
    /// experts start computing immediately and each missing expert starts
    /// the moment its own read lands, so a decode step costs roughly
    /// `max(fetch, compute)` rather than `fetch + compute`.
    ///
    /// Only the ORDER experts finish in varies; each output is written to its
    /// own position slot, so a caller that reduces `out` in position order
    /// gets bit-identical results to the sequential resolve-then-compute
    /// path. `speculative` suppresses routing heat exactly like
    /// [`Self::resolve_speculative`].
    ///
    /// [`ExpertStore::get_many_with`]: crate::model::streaming::ExpertStore::get_many_with
    pub(crate) fn forward_routed(
        &self,
        ids: &[usize],
        x: &Tensor,
        backend: &dyn Backend,
        speculative: bool,
    ) -> Result<Vec<Vec<f32>>, crate::backend::BackendError> {
        use crate::backend::BackendError;
        use std::sync::atomic::{AtomicBool, Ordering};
        type Slot = std::sync::Mutex<Option<Vec<f32>>>;
        let slots: Vec<Slot> = (0..ids.len())
            .map(|_| std::sync::Mutex::new(None))
            .collect();
        // The first expert error is the result; once one is recorded the
        // remaining experts skip their compute (it would be discarded).
        let first_err: std::sync::Mutex<Option<BackendError>> = std::sync::Mutex::new(None);
        let failed = AtomicBool::new(false);
        let run = |position: usize, expert: &MoeExpert| {
            if failed.load(Ordering::Relaxed) {
                return;
            }
            match expert
                .forward(x, backend)
                .and_then(|t| Ok(t.as_f32()?.to_vec()))
            {
                Ok(v) => {
                    *slots[position].lock().unwrap_or_else(|p| p.into_inner()) = Some(v);
                }
                Err(e) => {
                    first_err
                        .lock()
                        .unwrap_or_else(|p| p.into_inner())
                        .get_or_insert(e);
                    failed.store(true, Ordering::Relaxed);
                }
            }
        };
        match self {
            Self::Resident(v) => {
                if let Some(&bad) = ids.iter().find(|&&id| id >= v.len()) {
                    return Err(BackendError::InvalidArgument(format!(
                        "routed expert {bad} out of range ({} experts)",
                        v.len()
                    )));
                }
                ids.par_iter()
                    .enumerate()
                    .for_each(|(position, &id)| run(position, &v[id]));
            }
            Self::Streamed {
                store, layer_idx, ..
            } => {
                store
                    .get_many_with(*layer_idx, ids, speculative, &|position, cached| {
                        run(position, &cached.expert)
                    })
                    .map_err(BackendError::Streaming)?;
            }
        }
        if let Some(e) = first_err.into_inner().unwrap_or_else(|p| p.into_inner()) {
            return Err(e);
        }
        slots
            .into_iter()
            .enumerate()
            .map(|(position, slot)| {
                slot.into_inner()
                    .unwrap_or_else(|p| p.into_inner())
                    .ok_or_else(|| {
                        BackendError::Streaming(format!(
                            "routed expert at position {position} was never computed"
                        ))
                    })
            })
            .collect()
    }

    pub fn as_resident(&self) -> Option<&Vec<MoeExpert>> {
        match self {
            Self::Resident(v) => Some(v),
            Self::Streamed { .. } => None,
        }
    }

    pub fn as_resident_mut(&mut self) -> Option<&mut Vec<MoeExpert>> {
        match self {
            Self::Resident(v) => Some(v),
            Self::Streamed { .. } => None,
        }
    }

    /// Resolve the selected expert ids once, up front. For the streamed
    /// bank this performs the `get_many` fetch; for the resident bank it
    /// borrows in place (no allocation). Public API for callers that run
    /// the experts themselves; the crate's own forward paths use
    /// `forward_routed`, which overlaps the fetch with compute.
    pub fn resolve(
        &self,
        ids: &[usize],
    ) -> Result<ResolvedExperts<'_>, crate::backend::BackendError> {
        self.resolve_inner(ids, false)
    }

    /// Like [`Self::resolve`], but a streamed fetch does NOT accumulate
    /// routing heat (phase 7: MTP-aware heat exclusion): for a caller that
    /// runs the experts itself on a speculative (draft) path, whose expert
    /// accesses must warm the cache without polluting the persisted usage
    /// profile. The crate's own MTP draft path goes through
    /// `forward_routed` with `speculative = true` instead. No effect on the
    /// resident bank.
    pub fn resolve_speculative(
        &self,
        ids: &[usize],
    ) -> Result<ResolvedExperts<'_>, crate::backend::BackendError> {
        self.resolve_inner(ids, true)
    }

    fn resolve_inner(
        &self,
        ids: &[usize],
        speculative: bool,
    ) -> Result<ResolvedExperts<'_>, crate::backend::BackendError> {
        match self {
            Self::Resident(v) => Ok(ResolvedExperts::Resident(v)),
            Self::Streamed {
                store, layer_idx, ..
            } => {
                let fetched = if speculative {
                    store.get_many_speculative(*layer_idx, ids)
                } else {
                    store.get_many(*layer_idx, ids)
                }
                .map_err(crate::backend::BackendError::Streaming)?;
                Ok(ResolvedExperts::Streamed(fetched))
            }
        }
    }
}

/// Resolved view of the routed experts for one token's selection. Holds
/// streamed Arcs alive for the duration of the compute.
pub enum ResolvedExperts<'a> {
    Resident(&'a [MoeExpert]),
    Streamed(Vec<std::sync::Arc<crate::model::streaming::CachedExpert>>),
}

impl ResolvedExperts<'_> {
    /// Expert for the `position`-th selected id (`id` = the routed index).
    /// Resident indexes by id; streamed indexes by position (`get_many`
    /// returns request order).
    #[inline]
    pub fn expert(&self, position: usize, id: usize) -> &MoeExpert {
        match self {
            Self::Resident(v) => &v[id],
            Self::Streamed(f) => &f[position].expert,
        }
    }
}

/// Fill the per-token, per-selected-position expert-output slots shared by
/// both `MoeLayer::forward_batch` and `DeepSeekMoeLayer::forward_batch`.
///
/// For each token `t` and each selected routing `position`, computes
/// `expert.forward(token_input)?.as_f32()?.to_vec()` and stores it at
/// `slots[t][position]` (indexed `[token][position]`). Handles both bank
/// arms:
///   - `Resident`: index experts directly by id, no fetch; an out-of-range id
///     is an `Err(BackendError::InvalidArgument)` (as in
///     [`ExpertBank::forward_routed`]), never a panic.
///   - `Streamed`: order-preserving union dedup of the routed ids →
///     `chunk_union_by_budget` → per-chunk `get_many_with`, whose callback
///     runs as each expert becomes available (resident ones at once, missing
///     ones as their reads land, experts in parallel) and applies it to every
///     (token, position) routed to it, writing each output into that
///     position's own `Mutex` slot cell. The first forward error is recorded
///     and the remaining callbacks stop computing (they return early); it is
///     returned once the chunk's `get_many_with` completes. Each chunk's Arcs
///     drop before the next chunk is fetched, so the working-set budget
///     (spec §2) is never exceeded.
///
/// Fill ORDER is irrelevant — these are indexed writes, not an accumulation —
/// so the chunked/parallel fetch cannot reorder the caller's position-order
/// reduce. The per-token REDUCE and the shared-expert handling stay in EACH
/// caller: that is the bit-identity-critical, caller-specific part (MoeLayer
/// has a shared-expert `gate_scale`; DeepSeek has none). Only the fetch +
/// slot-fill lives here.
///
/// `get_many_with`'s `String` error maps to `BackendError::Streaming`;
/// `MoeExpert::forward`/`as_f32` already return `BackendError`. DeepSeek's
/// caller wraps the whole result with `ModelError::Backend`, which is
/// behavior-identical to its previous per-op `.map_err(ModelError::Backend)`
/// for the expert-`forward` error path. One documented exception: an
/// `as_f32()` failure on a routed expert's output is now surfaced as
/// `ModelError::Backend(BackendError::Tensor(e))`, whereas the pre-extraction
/// inline code produced `ModelError::Tensor(e)` directly (via
/// `From<TensorError>`). Same underlying `TensorError`, still a real `Err`
/// (never a silent zero) — just a relabeled variant — and unreachable in
/// practice since a routed expert's output is always F32, so `as_f32` never
/// actually fails.
pub(crate) fn fill_union_expert_slots(
    bank: &ExpertBank,
    per_token_ids: &[Vec<usize>],
    token_inputs: &[&Tensor],
    backend: &dyn Backend,
) -> Result<Vec<Vec<Option<Vec<f32>>>>, crate::backend::BackendError> {
    let n = per_token_ids.len();

    // Per-token, per-selected-position result slot (in SELECTION order).
    // Order of filling is irrelevant — these are indexed writes, not an
    // accumulation — so chunked/parallel fetch cannot reorder the reduce.
    let mut slots: Vec<Vec<Option<Vec<f32>>>> = per_token_ids
        .iter()
        .map(|idx| vec![None; idx.len()])
        .collect();

    match bank {
        ExpertBank::Resident(experts) => {
            // No fetch/chunking: index in place, fill each slot.
            for t in 0..n {
                for (position, &id) in per_token_ids[t].iter().enumerate() {
                    let expert = experts.get(id).ok_or_else(|| {
                        crate::backend::BackendError::InvalidArgument(format!(
                            "routed expert {id} out of range ({} experts)",
                            experts.len()
                        ))
                    })?;
                    let out = expert.forward(token_inputs[t], backend)?;
                    slots[t][position] = Some(out.as_f32()?.to_vec());
                }
            }
        }
        ExpertBank::Streamed {
            store, layer_idx, ..
        } => {
            // Deduped union of selected ids across all N tokens.
            let mut seen = std::collections::HashSet::new();
            let mut union: Vec<usize> = Vec::new();
            for idx in per_token_ids {
                for &id in idx {
                    if seen.insert(id) {
                        union.push(id);
                    }
                }
            }

            // Fetch the union in budget-sized chunks; never hold the whole
            // union resident (spec §2). Each chunk's experts are applied to
            // every token/position routing to them, then the chunk's Arcs
            // are dropped before the next `get_many`.
            //
            // Within a chunk, each expert is applied to all of its routed
            // tokens the moment it is available (`get_many_with`): resident
            // experts at once, missing ones as their reads land, different
            // experts in parallel. Each (token, position) slot is written by
            // exactly one expert, so the fill order cannot change the result.
            let slot_cells: Vec<Vec<std::sync::Mutex<Option<Vec<f32>>>>> = per_token_ids
                .iter()
                .map(|idx| idx.iter().map(|_| std::sync::Mutex::new(None)).collect())
                .collect();
            let first_err: std::sync::Mutex<Option<crate::backend::BackendError>> =
                std::sync::Mutex::new(None);
            // Set with `first_err`: lets other experts' callbacks stop
            // computing outputs that will be discarded, without taking the
            // error lock on every (token, position).
            let failed = std::sync::atomic::AtomicBool::new(false);
            for chunk in store.chunk_union_by_budget(*layer_idx, &union) {
                store
                    .get_many_with(*layer_idx, &chunk, false, &|chunk_pos, cached| {
                        use std::sync::atomic::Ordering;
                        if failed.load(Ordering::Relaxed) {
                            return;
                        }
                        let id = chunk[chunk_pos];
                        // Every (token, position) this expert is routed to,
                        // run in parallel: with a tight budget a chunk may
                        // hold only an expert or two, and a batched prefill
                        // routes many tokens to each — run serially, those
                        // matvecs would leave most of the pool idle. Each
                        // pair writes its own slot cell.
                        let pairs: Vec<(usize, usize)> = (0..n)
                            .flat_map(|t| {
                                per_token_ids[t]
                                    .iter()
                                    .enumerate()
                                    .filter(move |&(_, &rid)| rid == id)
                                    .map(move |(position, _)| (t, position))
                            })
                            .collect();
                        pairs.par_iter().for_each(|&(t, position)| {
                            if failed.load(Ordering::Relaxed) {
                                return;
                            }
                            let out = cached
                                .expert
                                .forward(token_inputs[t], backend)
                                .and_then(|o| Ok(o.as_f32()?.to_vec()));
                            match out {
                                Ok(v) => {
                                    *slot_cells[t][position]
                                        .lock()
                                        .unwrap_or_else(|p| p.into_inner()) = Some(v);
                                }
                                Err(e) => {
                                    first_err
                                        .lock()
                                        .unwrap_or_else(|p| p.into_inner())
                                        .get_or_insert(e);
                                    failed.store(true, Ordering::Relaxed);
                                }
                            }
                        });
                    })
                    .map_err(crate::backend::BackendError::Streaming)?;
                if let Some(e) = first_err.lock().unwrap_or_else(|p| p.into_inner()).take() {
                    return Err(e);
                }
                // The chunk's Arcs dropped inside `get_many_with`'s return
                // value above, before the next chunk is fetched.
            }
            for (t, row) in slot_cells.into_iter().enumerate() {
                for (position, cell) in row.into_iter().enumerate() {
                    slots[t][position] = cell.into_inner().unwrap_or_else(|p| p.into_inner());
                }
            }
        }
    }

    Ok(slots)
}

/// Weighted-sum reduce of one token's routed-expert output slots, in
/// selection/position order. Shared by `MoeLayer::forward_batch` and
/// `DeepSeekMoeLayer::forward_batch` — the accumulation ORDER and float ops
/// are bit-identity-critical, so both callers route through this. Each caller
/// adds its OWN shared-expert contribution AFTER (MoeLayer applies a
/// `gate_scale`; DeepSeek is un-gated) and maps the returned `String` error to
/// its own error type.
///
/// Iterates `weights` in position order and indexes `slots[position]`; a
/// `None` slot means the union fetch failed to cover a routed id (unreachable
/// in practice — the union spans every routed id) and yields an `Err`, never a
/// silent zero.
pub(crate) fn reduce_routed_slots(
    slots: &[Option<Vec<f32>>],
    weights: &[f32],
    hidden_dim: usize,
) -> Result<Vec<f32>, String> {
    let mut output_data = vec![0.0f32; hidden_dim];
    for (position, &weight) in weights.iter().enumerate() {
        let expert_data = slots[position].as_ref().ok_or_else(|| {
            format!(
                "forward_batch: expert result missing for position {position}; \
                 union fetch should have covered it"
            )
        })?;
        for (o, &e) in output_data.iter_mut().zip(expert_data.iter()) {
            *o += weight * e;
        }
    }
    Ok(output_data)
}

/// Mixture of Experts layer
#[derive(Debug)]
pub struct MoeLayer {
    /// Configuration
    config: MoeConfig,
    /// Router/gating network
    pub router: MoeRouter,
    /// Expert networks
    pub experts: ExpertBank,
    /// Shared experts (if any)
    pub shared_experts: Vec<MoeExpert>,
    /// Optional shared expert gate weight `[hidden_dim]` for sigmoid gating
    pub shared_expert_gate: Option<Tensor>,
}

impl MoeLayer {
    /// Create a new MoE layer
    pub fn new(hidden_dim: usize, config: MoeConfig) -> Self {
        let router = MoeRouter::new(
            hidden_dim,
            config.num_experts,
            config.num_experts_per_token,
            config.normalize_router_logits,
            config.renormalize_topk,
        );

        let experts = (0..config.num_experts)
            .map(|_| MoeExpert::new(hidden_dim, config.expert_hidden_dim))
            .collect();

        let shared_experts = (0..config.num_shared_experts)
            .map(|_| MoeExpert::new(hidden_dim, config.expert_hidden_dim))
            .collect();

        Self {
            config,
            router,
            experts: ExpertBank::Resident(experts),
            shared_experts,
            shared_expert_gate: None,
        }
    }

    /// Forward pass through MoE layer
    ///
    /// # Arguments
    /// * `hidden_states` - Input tensor `[batch_size, hidden_dim]` or `[hidden_dim]`
    /// * `backend` - Backend for computation
    ///
    /// # Returns
    /// Output tensor with same shape as input
    pub fn forward(
        &self,
        hidden_states: &Tensor,
        backend: &dyn Backend,
    ) -> Result<Tensor, crate::backend::BackendError> {
        let h_shape = hidden_states.shape();
        let hidden_dim = *h_shape.last().unwrap_or(&0);

        // Route tokens to experts
        let selection = self.router.route(hidden_states)?;

        // Process each token
        let h_data = hidden_states.as_f32()?;
        let batch_size = if h_shape.len() == 1 { 1 } else { h_shape[0] };

        let mut output_data = vec![0.0f32; batch_size * hidden_dim];

        for (b, (indices, weights)) in selection
            .indices
            .iter()
            .zip(selection.weights.iter())
            .enumerate()
        {
            let h_offset = b * hidden_dim;
            let token_input = if h_shape.len() == 1 {
                hidden_states.clone()
            } else {
                Tensor::from_f32(&h_data[h_offset..h_offset + hidden_dim], vec![hidden_dim])?
            };

            // Run this token's routed experts in parallel. For the streamed
            // bank the compute overlaps the get_many fetch (spec §1): a
            // resident expert starts at once, a missing one as soon as its
            // read lands. Outputs come back in selection order, so the
            // position-order reduce below is unchanged.
            let expert_outputs =
                self.experts
                    .forward_routed(indices.as_slice(), &token_input, backend, false)?;

            for (expert_data, weight) in expert_outputs.iter().zip(weights.iter()) {
                let out_slice = &mut output_data[b * hidden_dim..(b + 1) * hidden_dim];
                for (o, &e) in out_slice.iter_mut().zip(expert_data.iter()) {
                    *o += weight * e;
                }
            }

            // Add shared expert contributions (if any)
            if !self.shared_experts.is_empty() {
                let gate_scale = if let Some(ref gate_w) = self.shared_expert_gate {
                    let gw = gate_w.as_f32()?;
                    let h_slice = if h_shape.len() == 1 {
                        h_data
                    } else {
                        &h_data[h_offset..h_offset + hidden_dim]
                    };
                    let len = hidden_dim.min(gw.len());
                    let dot = simd::dot_f32(&h_slice[..len], &gw[..len]);
                    1.0 / (1.0 + (-dot).exp())
                } else {
                    1.0
                };

                // Run shared experts in parallel too
                let shared_results: Vec<Vec<f32>> = self
                    .shared_experts
                    .par_iter()
                    .map(|expert| -> Result<Vec<f32>, crate::backend::BackendError> {
                        Ok(expert.forward(&token_input, backend)?.as_f32()?.to_vec())
                    })
                    .collect::<Result<_, _>>()?;

                for shared_data in &shared_results {
                    let out_slice = &mut output_data[b * hidden_dim..(b + 1) * hidden_dim];
                    for (o, &s) in out_slice.iter_mut().zip(shared_data.iter()) {
                        *o += gate_scale * s;
                    }
                }
            }
        }

        if h_shape.len() == 1 {
            Ok(Tensor::from_f32(&output_data, vec![hidden_dim])?)
        } else {
            Ok(Tensor::from_f32(
                &output_data,
                vec![batch_size, hidden_dim],
            )?)
        }
    }

    /// Batched MoE forward for streaming prefill.
    ///
    /// Processes N single-token hidden states (`[hidden_dim]` each) for one
    /// layer, fetching the UNION of selected experts across all N tokens
    /// (deduped) instead of per-token. For the streamed bank the union is
    /// fetched in budget-sized chunks (spec §2) so the working-set cap is
    /// never exceeded.
    ///
    /// `out[i]` is byte-for-byte identical to `self.forward(hidden_states[i],
    /// backend)`. The union/chunk only reorders FETCH, never the per-token
    /// math: for each token we fill a per-position result slot (in selection
    /// order) as experts arrive, then — after every slot is filled —
    /// accumulate into the output buffer in position order, exactly as the
    /// per-token path does (moe.rs:592-597). f32 addition is not associative,
    /// so preserving this reduction order is what makes the outputs bit-equal
    /// even when a token's experts span multiple chunks.
    pub(crate) fn forward_batch(
        &self,
        hidden_states: &[&Tensor],
        backend: &dyn Backend,
    ) -> Result<Vec<Tensor>, crate::backend::BackendError> {
        let n = hidden_states.len();
        if n == 0 {
            return Ok(Vec::new());
        }

        // Route every token and clone its single-token input (identical to the
        // per-token `forward`, which routes each token and, for a [hidden_dim]
        // input, uses the tensor itself as `token_input`).
        let mut indices: Vec<Vec<usize>> = Vec::with_capacity(n);
        let mut weights: Vec<Vec<f32>> = Vec::with_capacity(n);
        let mut token_inputs: Vec<Tensor> = Vec::with_capacity(n);
        let mut hidden_dims: Vec<usize> = Vec::with_capacity(n);
        let expected_hidden_dim = self.router.weight.shape()[0];
        for &h in hidden_states {
            if h.shape() != [expected_hidden_dim] {
                return Err(crate::backend::BackendError::ShapeMismatch {
                    expected: vec![expected_hidden_dim],
                    got: h.shape().to_vec(),
                });
            }
            let mut sel = self.router.route(h)?;
            indices.push(sel.indices.swap_remove(0));
            weights.push(sel.weights.swap_remove(0));
            hidden_dims.push(*h.shape().last().unwrap_or(&0));
            token_inputs.push((*h).clone());
        }

        // Fetch + per-position slot-fill (union/chunk machinery shared with
        // `DeepSeekMoeLayer::forward_batch`). The per-token reduce and the
        // shared-expert `gate_scale` path below stay here — they are the
        // bit-identity-critical, caller-specific part.
        let input_refs: Vec<&Tensor> = token_inputs.iter().collect();
        let results = fill_union_expert_slots(&self.experts, &indices, &input_refs, backend)?;

        // Reduce per token in position order, then add shared experts —
        // identical math and order to the per-token path (moe.rs:592-632).
        let mut outputs = Vec::with_capacity(n);
        for t in 0..n {
            let hidden_dim = hidden_dims[t];
            let mut output_data = reduce_routed_slots(&results[t], &weights[t], hidden_dim)
                .map_err(crate::backend::BackendError::OperationFailed)?;

            // Shared expert contributions (always resident), per token.
            if !self.shared_experts.is_empty() {
                let token_h = token_inputs[t].as_f32()?;
                let gate_scale = if let Some(ref gate_w) = self.shared_expert_gate {
                    let gw = gate_w.as_f32()?;
                    let len = hidden_dim.min(gw.len());
                    let dot = simd::dot_f32(&token_h[..len], &gw[..len]);
                    1.0 / (1.0 + (-dot).exp())
                } else {
                    1.0
                };

                let shared_results: Vec<Vec<f32>> = self
                    .shared_experts
                    .par_iter()
                    .map(|expert| {
                        let out = expert.forward(&token_inputs[t], backend)?;
                        Ok(out.as_f32()?.to_vec())
                    })
                    .collect::<Result<Vec<_>, crate::backend::BackendError>>()?;

                for shared_data in &shared_results {
                    for (o, &s) in output_data.iter_mut().zip(shared_data.iter()) {
                        *o += gate_scale * s;
                    }
                }
            }

            outputs.push(Tensor::from_f32(&output_data, vec![hidden_dim])?);
        }

        Ok(outputs)
    }

    /// Get number of experts
    pub fn num_experts(&self) -> usize {
        self.config.num_experts
    }

    /// Get number of experts per token
    pub fn num_experts_per_token(&self) -> usize {
        self.config.num_experts_per_token
    }
}

/// Statistics from MoE routing (for load balancing analysis)
#[derive(Debug, Clone, Default)]
pub struct MoeStats {
    /// Number of tokens routed
    pub total_tokens: usize,
    /// Count per expert
    pub expert_counts: Vec<usize>,
    /// Total weight per expert
    pub expert_weights: Vec<f32>,
}

impl MoeStats {
    /// Create new stats for given number of experts
    pub fn new(num_experts: usize) -> Self {
        Self {
            total_tokens: 0,
            expert_counts: vec![0; num_experts],
            expert_weights: vec![0.0; num_experts],
        }
    }

    /// Record routing decision
    pub fn record(&mut self, selection: &ExpertSelection) {
        for (indices, weights) in selection.indices.iter().zip(selection.weights.iter()) {
            self.total_tokens += 1;
            for (&idx, &weight) in indices.iter().zip(weights.iter()) {
                self.expert_counts[idx] += 1;
                self.expert_weights[idx] += weight;
            }
        }
    }

    /// Get load balance factor (1.0 = perfectly balanced)
    pub fn load_balance_factor(&self) -> f32 {
        if self.total_tokens == 0 {
            return 1.0;
        }

        let n = self.expert_counts.len() as f32;
        let ideal = self.total_tokens as f32 / n;

        let variance: f32 = self
            .expert_counts
            .iter()
            .map(|&c| (c as f32 - ideal).powi(2))
            .sum::<f32>()
            / n;

        1.0 / (1.0 + variance / ideal.powi(2))
    }

    /// Reset statistics
    pub fn reset(&mut self) {
        self.total_tokens = 0;
        self.expert_counts.fill(0);
        self.expert_weights.fill(0.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::cpu::CpuBackend;

    /// BF16 expert weights must route through vec_mat_q (which handles
    /// halves), not the F32-only vec_mat — same dispatch bug Linear had.
    /// Needed for memory-efficient SafeTensors loading of MoE models.
    #[test]
    fn test_expert_forward_bf16_weights() {
        let hidden = 2;
        let inter = 2;
        let to_bf16 = |vals: &[f32], shape: Vec<usize>| {
            let bytes: Vec<u8> = vals
                .iter()
                .flat_map(|&v| half::bf16::from_f32(v).to_le_bytes())
                .collect();
            Tensor::new(bytes, shape, DType::BF16).unwrap()
        };
        // GGUF convention [in, out], column-contiguous: W[i,j] = data[i + j*in]
        let expert = MoeExpert {
            gate_proj: to_bf16(&[1.0, 0.0, 0.0, 1.0], vec![hidden, inter]),
            up_proj: to_bf16(&[0.5, 0.0, 0.0, 0.5], vec![hidden, inter]),
            down_proj: to_bf16(&[1.0, 0.0, 0.0, 1.0], vec![inter, hidden]),
            use_gelu: false,
            swiglu_limit: 0.0,
        };
        let x = Tensor::from_f32(&[2.0, 3.0], vec![hidden]).unwrap();
        let backend = CpuBackend::new();
        let out = expert.forward(&x, &backend).unwrap();
        let o = out.as_f32().unwrap();
        // gate = x (identity), up = 0.5x; silu(gate) * up, down = identity
        let expect = |v: f32| (v / (1.0 + (-v).exp())) * (0.5 * v);
        assert!(
            (o[0] - expect(2.0)).abs() < 1e-2,
            "got {}, want {}",
            o[0],
            expect(2.0)
        );
        assert!(
            (o[1] - expect(3.0)).abs() < 1e-2,
            "got {}, want {}",
            o[1],
            expect(3.0)
        );
    }

    /// Clamped SwiGLU (DeepSeek V4): `up` clamps to [-L, +L], `gate`
    /// clamps to (-inf, +L], both before `silu(gate) * up`.
    ///
    /// The gate-zero column makes the LOWER clamp observable: with
    /// gate[1] == 0, `silu(0) == 0.5`, so `o[1]` is exactly half the
    /// (clamped) up value — deleting the lower clamp would move it from
    /// -5 to -10, far outside tolerance.
    #[test]
    fn test_expert_forward_swiglu_clamp() {
        let hidden = 2;
        let inter = 2;
        // gate_proj maps x -> [x[0], 0]; up/down are identity.
        let gate_w = [1.0, 0.0, 0.0, 0.0];
        let eye = [1.0, 0.0, 0.0, 1.0];
        let expert = MoeExpert {
            gate_proj: Tensor::from_f32(&gate_w, vec![hidden, inter]).unwrap(),
            up_proj: Tensor::from_f32(&eye, vec![hidden, inter]).unwrap(),
            down_proj: Tensor::from_f32(&eye, vec![inter, hidden]).unwrap(),
            use_gelu: false,
            swiglu_limit: 10.0,
        };
        let x = Tensor::from_f32(&[20.0, -20.0], vec![hidden]).unwrap();
        let backend = CpuBackend::new();
        let o = expert.forward(&x, &backend).unwrap();
        let o = o.as_f32().unwrap();
        // gate [20,0] -> [10,0]; up [20,-20] -> [10,-10].
        let silu = |v: f32| v / (1.0 + (-v).exp());
        assert!((o[0] - silu(10.0) * 10.0).abs() < 1e-3, "got {}", o[0]);
        assert!((o[1] - silu(0.0) * -10.0).abs() < 1e-3, "got {}", o[1]);
        // Unclamped control diverges on both dims.
        let mut unclamped = MoeExpert::new(hidden, inter);
        unclamped.gate_proj = Tensor::from_f32(&gate_w, vec![hidden, inter]).unwrap();
        unclamped.up_proj = Tensor::from_f32(&eye, vec![hidden, inter]).unwrap();
        unclamped.down_proj = Tensor::from_f32(&eye, vec![inter, hidden]).unwrap();
        let u = unclamped.forward(&x, &backend).unwrap();
        let u = u.as_f32().unwrap();
        assert!((u[0] - silu(20.0) * 20.0).abs() < 1e-2, "got {}", u[0]);
        assert!((u[1] - silu(0.0) * -20.0).abs() < 1e-2, "got {}", u[1]);
        // Non-positive limits disable the clamp entirely.
        let mut neg = MoeExpert::new(hidden, inter);
        neg.gate_proj = Tensor::from_f32(&gate_w, vec![hidden, inter]).unwrap();
        neg.up_proj = Tensor::from_f32(&eye, vec![hidden, inter]).unwrap();
        neg.down_proj = Tensor::from_f32(&eye, vec![inter, hidden]).unwrap();
        neg.swiglu_limit = -1.0;
        let n = neg.forward(&x, &backend).unwrap();
        assert_eq!(n.as_f32().unwrap(), u);
        // Gate asymmetry: a very negative gate must pass through UNCLAMPED
        // (max-only clamp). gate_proj maps x -> [-x[0], 0], so with
        // x = [20, -20] the gate is [-20, 0]; up clamps [20,-20] -> [10,-10].
        // A symmetric gate clamp would turn -20 into -10 and move o[0] from
        // silu(-20)*10 to silu(-10)*10.
        let neg_gate_w = [-1.0, 0.0, 0.0, 0.0];
        let neg_gate_expert = MoeExpert {
            gate_proj: Tensor::from_f32(&neg_gate_w, vec![hidden, inter]).unwrap(),
            up_proj: Tensor::from_f32(&eye, vec![hidden, inter]).unwrap(),
            down_proj: Tensor::from_f32(&eye, vec![inter, hidden]).unwrap(),
            use_gelu: false,
            swiglu_limit: 10.0,
        };
        let g = neg_gate_expert.forward(&x, &backend).unwrap();
        let g = g.as_f32().unwrap();
        assert!(
            (g[0] - silu(-20.0) * 10.0).abs() < 1e-3,
            "negative gate must pass unclamped: got {}, want {}",
            g[0],
            silu(-20.0) * 10.0
        );
        assert!(
            (g[0] - silu(-10.0) * 10.0).abs() > 1e-3,
            "symmetric gate clamp would give {}, got {}",
            silu(-10.0) * 10.0,
            g[0]
        );
    }

    #[test]
    fn test_moe_config_default() {
        let config = MoeConfig::default();
        assert_eq!(config.num_experts, 8);
        assert_eq!(config.num_experts_per_token, 2);
    }

    #[test]
    fn test_moe_config_mixtral() {
        let config = MoeConfig::mixtral();
        assert_eq!(config.num_experts, 8);
        assert_eq!(config.num_experts_per_token, 2);
    }

    #[test]
    fn test_moe_router() {
        let router = MoeRouter::new(64, 4, 2, true, true);
        let hidden = Tensor::from_f32(&vec![0.1f32; 64], vec![64]).unwrap();

        let selection = router.route(&hidden).unwrap();
        assert_eq!(selection.indices.len(), 1);
        assert_eq!(selection.indices[0].len(), 2);
        assert_eq!(selection.weights[0].len(), 2);

        // Weights should sum to ~1.0
        let weight_sum: f32 = selection.weights[0].iter().sum();
        assert!((weight_sum - 1.0).abs() < 0.01);
    }

    /// `from_weight` derives `num_experts` from the router weight's shape and
    /// takes `top_k` separately, so a malformed config can declare more
    /// selections than experts. `route` must return an error rather than
    /// slicing `indexed_logits[..top_k]` past the end.
    #[test]
    fn router_rejects_top_k_above_num_experts() {
        // Shape convention: [hidden_dim, num_experts] = [4, 2].
        let weight = Tensor::zeros(vec![4, 2], DType::F32);
        let router = MoeRouter::from_weight(weight, 3, false, false);
        let hidden = Tensor::zeros(vec![4], DType::F32);
        let err = router.route(&hidden).unwrap_err();
        assert!(
            matches!(err, crate::backend::BackendError::InvalidArgument(_)),
            "expected InvalidArgument, got {err:?}"
        );
    }

    /// The per-token path reads its slice width and stride off
    /// `weight.shape()[0]`, so a token whose width disagrees with the router
    /// weight must be an `InvalidArgument` error rather than an out-of-bounds
    /// slice (too narrow) or a silent read across tokens (too wide). The
    /// batched caller guards its own rows; `route` guards every caller.
    #[test]
    fn router_rejects_input_width_mismatch() {
        // Shape convention: [hidden_dim, num_experts] = [4, 2].
        let weight = Tensor::zeros(vec![4, 2], DType::F32);
        let router = MoeRouter::from_weight(weight, 1, false, false);

        for hidden in [
            Tensor::zeros(vec![3], DType::F32),
            Tensor::zeros(vec![1, 5], DType::F32),
        ] {
            let err = router.route(&hidden).unwrap_err();
            assert!(
                matches!(err, crate::backend::BackendError::InvalidArgument(_)),
                "input shape {:?}: expected InvalidArgument, got {err:?}",
                hidden.shape()
            );
        }

        // The matching width still routes.
        let hidden = Tensor::zeros(vec![4], DType::F32);
        let selection = router.route(&hidden).unwrap();
        assert_eq!(selection.indices[0].len(), 1);
    }

    /// A 1-D router weight makes `shape[0]` serve as both `hidden_dim` and
    /// `num_experts`, so the per-expert slice for `e = 1` reads past the end.
    /// The Round-17 input-width guard cannot see it (the input width matches
    /// `shape[0]`), so `route` must reject the weight shape outright.
    #[test]
    fn router_rejects_non_2d_weight() {
        let weight = Tensor::from_f32(&[1.0, 2.0, 3.0], vec![3]).unwrap();
        let router = MoeRouter::from_weight(weight, 1, false, false);
        let hidden = Tensor::zeros(vec![3], DType::F32);
        let err = router.route(&hidden).unwrap_err();
        assert!(
            matches!(err, crate::backend::BackendError::InvalidArgument(_)),
            "a 1-D router weight must be InvalidArgument, got {err:?}"
        );
        assert!(
            err.to_string().contains("2-D"),
            "the error must name the required rank, got: {err}"
        );
    }

    /// A1: `renormalize_topk=false` (HF `norm_topk_prob=false`) must yield
    /// the raw softmax-over-ALL-experts probability for each selected
    /// expert, NOT renormalized to sum to 1 over the selected top-k.
    /// Hand-computed 3-expert case: logits [2.0, 1.0, 0.0], top_k=2 selects
    /// experts 0 and 1 (weight[0]=hidden_dim=1 scalar, so logits == weight
    /// values directly).
    #[test]
    fn test_moe_router_renormalize_topk_false_yields_raw_full_softmax() {
        // Shape convention: [hidden_dim, num_experts] = [1, 3].
        let weight = Tensor::from_f32(&[2.0, 1.0, 0.0], vec![1, 3]).unwrap();
        let router = MoeRouter::from_weight(weight, 2, false, false);
        let hidden = Tensor::from_f32(&[1.0], vec![1]).unwrap();

        let selection = router.route(&hidden).unwrap();
        assert_eq!(selection.indices[0], vec![0, 1]);

        let exp_sum: f32 = [2.0f32, 1.0, 0.0].iter().map(|l| l.exp()).sum();
        let expect_p0 = 2.0f32.exp() / exp_sum;
        let expect_p1 = 1.0f32.exp() / exp_sum;

        let w = &selection.weights[0];
        assert!(
            (w[0] - expect_p0).abs() < 1e-5,
            "got {}, want {}",
            w[0],
            expect_p0
        );
        assert!(
            (w[1] - expect_p1).abs() < 1e-5,
            "got {}, want {}",
            w[1],
            expect_p1
        );

        // Sum over the selected subset must be < 1.0 (expert 2's mass is
        // dropped, not redistributed).
        let sum: f32 = w.iter().sum();
        assert!(sum < 1.0 - 1e-4, "expected sum<1, got {sum}");
    }

    /// Sanity check that `renormalize_topk=true` (the pre-A1 default
    /// behavior) DOES renormalize the same logits to sum to 1.0.
    #[test]
    fn test_moe_router_renormalize_topk_true_sums_to_one() {
        let weight = Tensor::from_f32(&[2.0, 1.0, 0.0], vec![1, 3]).unwrap();
        let router = MoeRouter::from_weight(weight, 2, false, true);
        let hidden = Tensor::from_f32(&[1.0], vec![1]).unwrap();

        let selection = router.route(&hidden).unwrap();
        let sum: f32 = selection.weights[0].iter().sum();
        assert!((sum - 1.0).abs() < 1e-5, "expected sum==1, got {sum}");
    }

    #[test]
    fn test_moe_expert() {
        let backend = CpuBackend::new();
        let expert = MoeExpert::new(64, 256);
        let input = Tensor::from_f32(&vec![0.1f32; 64], vec![64]).unwrap();

        let output = expert.forward(&input, &backend).unwrap();
        assert_eq!(output.shape(), &[64]);
    }

    #[test]
    fn test_moe_layer() {
        let backend = CpuBackend::new();
        let config = MoeConfig {
            num_experts: 4,
            num_experts_per_token: 2,
            expert_hidden_dim: 128,
            num_shared_experts: 0,
            aux_loss_coef: 0.01,
            normalize_router_logits: true,
            renormalize_topk: true,
        };

        let layer = MoeLayer::new(64, config);
        let input = Tensor::from_f32(&vec![0.1f32; 64], vec![64]).unwrap();

        let output = layer.forward(&input, &backend).unwrap();
        assert_eq!(output.shape(), &[64]);
    }

    const HIDDEN: usize = 8;

    /// Deterministic resident MoE layer (4 experts, top-2, fixed router +
    /// expert weights) so `forward` and `forward_batch` produce bit-identical
    /// output — the equivalence oracle for Task 4.
    fn test_moe_layer_resident() -> MoeLayer {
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
        let mut layer = MoeLayer::new(HIDDEN, config);

        // Router weights: shape [hidden_dim, num_experts], data laid out
        // expert-major ([e*hidden_dim..]). Deterministic, spread so different
        // tokens pick different top-2 experts.
        let router_w: Vec<f32> = (0..4 * HIDDEN).map(|i| ((i as f32) * 0.37).sin()).collect();
        layer.router = MoeRouter::from_weight(
            Tensor::from_f32(&router_w, vec![HIDDEN, 4]).unwrap(),
            2,
            true,
            true,
        );

        // Distinct deterministic weights per expert.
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
        layer.experts = ExpertBank::Resident(experts);
        layer
    }

    #[test]
    fn forward_batch_equals_per_token_forward() {
        let layer = test_moe_layer_resident();
        let backend = crate::backend::cpu::CpuBackend::new();
        let h: Vec<Tensor> = (0..3)
            .map(|i| {
                Tensor::from_f32(
                    &(0..HIDDEN)
                        .map(|j| ((i * 7 + j) as f32).sin())
                        .collect::<Vec<_>>(),
                    vec![HIDDEN],
                )
                .unwrap()
            })
            .collect();
        let refs: Vec<&Tensor> = h.iter().collect();

        let per_token: Vec<Tensor> = h
            .iter()
            .map(|x| layer.forward(x, &backend).unwrap())
            .collect();
        let batched = layer.forward_batch(&refs, &backend).unwrap();

        assert_eq!(batched.len(), 3);
        for (b, p) in batched.iter().zip(per_token.iter()) {
            assert_eq!(
                b.as_f32().unwrap(),
                p.as_f32().unwrap(),
                "batched must equal per-token exactly"
            );
        }
    }

    /// Streamed cross-chunk accumulation-order proof: an Lru store with a
    /// budget that holds only ONE expert forces `forward_batch` to fetch the
    /// two-expert union in two separate `get_many` chunks. Because both
    /// experts of a token then land in different chunks, this exercises the
    /// slot-fill-then-reduce structure that keeps the per-token reduction
    /// order identical to `forward`. Both sides go through the SAME streamed
    /// store, so any requant applies to both and only reduction order is under
    /// test.
    #[test]
    fn forward_batch_streamed_cross_chunk_equals_per_token() {
        use crate::model::streaming::{
            CacheMode, ExpertStore, StreamingConfig, WeightSource, store::test_fixture,
        };
        use std::sync::Arc;

        let (_dir, f, specs) = test_fixture();
        let backend = crate::backend::cpu::CpuBackend::new();

        // Each expert on disk = gate+up+down = 3 * (4*8 f32) = 384 bytes.
        // Budget 400 holds one expert but not two -> union {0,1} chunks to
        // [[0],[1]].
        let store = Arc::new(ExpertStore::new(
            Arc::new(WeightSource::Gguf(Arc::clone(&f))),
            StreamingConfig {
                enabled: true,
                cache: CacheMode::Lru,
                budget_bytes: Some(400),
                ..Default::default()
            },
        ));
        store.register_layer(0, specs.clone());

        let mut layer = test_moe_layer_fixture();
        layer.experts = ExpertBank::Streamed {
            store,
            layer_idx: 0,
            num_experts: specs.len(),
        };

        let h: Vec<Tensor> = [
            [0.5f32, -1.0, 2.0, 0.25],
            [1.5, 0.5, -0.5, 2.0],
            [-2.0, 1.0, 0.75, -0.5],
        ]
        .iter()
        .map(|v| Tensor::from_f32(v, vec![4]).unwrap())
        .collect();
        let refs: Vec<&Tensor> = h.iter().collect();

        let per_token: Vec<Tensor> = h
            .iter()
            .map(|x| layer.forward(x, &backend).unwrap())
            .collect();
        let batched = layer.forward_batch(&refs, &backend).unwrap();

        assert_eq!(batched.len(), 3);
        for (b, p) in batched.iter().zip(per_token.iter()) {
            assert_eq!(
                b.data(),
                p.data(),
                "streamed batched must equal per-token exactly"
            );
        }
    }

    /// Proves batch-union issues fewer `ExpertStore` fetches than per-token
    /// streaming over the SAME inputs (Task 9b). The model-level attempt at
    /// this (`tests/streaming_prefetch.rs::batch_union_reduces_fetch_count`)
    /// could not discriminate: the tiny GGUF fixture has a stable top-2 per
    /// layer across all positions, so every token routes to the same
    /// experts and there's nothing for a per-token path to thrash on. Here
    /// we control routing directly: 4 tokens, top-2 = {token-specific expert
    /// i+1, a shared expert reused by every OTHER token: 5 for tokens 0/2,
    /// 6 for tokens 1/3}, over an 8-expert fixture (`test_fixture_n(8)`,
    /// hidden=4/ffn=8/F32 -> 384 disk bytes/expert) with `budget_bytes:
    /// Some(400)` (holds exactly ONE resident expert).
    ///
    /// Per-token path: each `forward` call fetches its token's 2-expert
    /// selection in one `get_many`. Eviction never drops the experts the
    /// current call holds, so when token t's two experts are inserted the
    /// only freeable victim is what token t-1 left resident; a shared expert
    /// therefore never survives the token between its two uses, and every
    /// access misses: 4 tokens x 2 ids = 8 misses. (A shared expert reused by
    /// CONSECUTIVE tokens would legitimately stay cached — the SLRU keeps a
    /// repeat-routed expert — which is why the sharing here alternates.)
    ///
    /// Union path: `forward_batch` computes the deduped union {1..=6}
    /// (6 ids) up front and fetches it in budget-sized chunks. Each id is
    /// fetched exactly once — applied to every token that routes to it while
    /// resident: 6 misses.
    ///
    /// 6 < 8: union strictly reduces fetch count under budget pressure that
    /// forces the per-token path to re-fetch shared experts.
    #[test]
    fn forward_batch_streamed_union_reduces_fetch_count_vs_per_token() {
        use crate::model::streaming::{
            CacheMode, ExpertStore, StreamingConfig, WeightSource, store::test_fixture_n,
        };
        use std::sync::Arc;

        const N_EXPERTS: usize = 8;
        const N_TOKENS: usize = 4;

        let (_dir, f, specs) = test_fixture_n(N_EXPERTS);
        let backend = crate::backend::cpu::CpuBackend::new();

        let config = MoeConfig {
            num_experts: N_EXPERTS,
            num_experts_per_token: 2,
            expert_hidden_dim: 8,
            num_shared_experts: 0,
            aux_loss_coef: 0.0,
            normalize_router_logits: false,
            renormalize_topk: true,
        };

        // Router weights (expert-major, [hidden=4, num_experts=8]): expert
        // (i+1) scores 1000 against token i only (token-specific); expert 5
        // scores 100 against tokens 0 and 2, expert 6 against tokens 1 and 3
        // (shared, alternating); experts 0 and 7 are never routed. Top-2 per
        // token i is therefore unambiguously {i+1, 5 + i % 2}.
        let hidden = 4usize;
        let shared = |i: usize| 5 + i % 2;
        let mut router_w = vec![0f32; hidden * N_EXPERTS];
        for i in 0..N_TOKENS {
            router_w[(i + 1) * hidden + i] = 100.0; // expert i+1: token-i-only
            router_w[shared(i) * hidden + i] = 10.0; // shared, every other token
        }
        let router = MoeRouter::from_weight(
            Tensor::from_f32(&router_w, vec![hidden, N_EXPERTS]).unwrap(),
            2,
            false,
            true,
        );

        // Token i's hidden state: one-hot in dimension i, value 10.
        let h: Vec<Tensor> = (0..N_TOKENS)
            .map(|i| {
                let mut v = vec![0f32; hidden];
                v[i] = 10.0;
                Tensor::from_f32(&v, vec![hidden]).unwrap()
            })
            .collect();

        // Non-vacuity guard: routing must actually be diverse (this is the
        // property the GGUF-fixture attempt lacked). Assert the per-token
        // routed id sets are NOT all identical.
        let routed_sets: Vec<std::collections::BTreeSet<usize>> = h
            .iter()
            .map(|x| {
                let sel = router.route(x).unwrap();
                sel.indices[0].iter().copied().collect()
            })
            .collect();
        assert!(
            routed_sets.windows(2).any(|w| w[0] != w[1]),
            "routing must be diverse across tokens, got {routed_sets:?}"
        );
        // And each set really is {i+1, shared(i)}, confirming the intended
        // overlap (alternating shared experts) plus per-token uniqueness.
        for (i, set) in routed_sets.iter().enumerate() {
            let expected: std::collections::BTreeSet<usize> =
                [shared(i), i + 1].into_iter().collect();
            assert_eq!(*set, expected, "token {i} routed set");
        }

        let build_layer = |store: Arc<ExpertStore>| {
            let mut layer = MoeLayer::new(hidden, config.clone());
            layer.router = MoeRouter::from_weight(
                Tensor::from_f32(&router_w, vec![hidden, N_EXPERTS]).unwrap(),
                2,
                false,
                true,
            );
            layer.experts = ExpertBank::Streamed {
                store,
                layer_idx: 0,
                num_experts: N_EXPERTS,
            };
            layer
        };

        // Measurement A: per-token, fresh store.
        let store_a = Arc::new(ExpertStore::new(
            Arc::new(WeightSource::Gguf(Arc::clone(&f))),
            StreamingConfig {
                enabled: true,
                cache: CacheMode::Lru,
                budget_bytes: Some(400),
                ..Default::default()
            },
        ));
        store_a.register_layer(0, specs.clone());
        let layer_a = build_layer(Arc::clone(&store_a));
        let per_token: Vec<Tensor> = h
            .iter()
            .map(|x| layer_a.forward(x, &backend).unwrap())
            .collect();
        let misses_per_token = store_a.stats().misses;

        // Measurement B: union, fresh store (identical config, new counters).
        let store_b = Arc::new(ExpertStore::new(
            Arc::new(WeightSource::Gguf(Arc::clone(&f))),
            StreamingConfig {
                enabled: true,
                cache: CacheMode::Lru,
                budget_bytes: Some(400),
                ..Default::default()
            },
        ));
        store_b.register_layer(0, specs.clone());
        let layer_b = build_layer(Arc::clone(&store_b));
        let refs: Vec<&Tensor> = h.iter().collect();
        let batched = layer_b.forward_batch(&refs, &backend).unwrap();
        let misses_union = store_b.stats().misses;

        // Guard the comparison's own validity: outputs must be byte-identical
        // (already proven elsewhere as the cross-chunk oracle) — if they
        // diverged, a fetch-count comparison between the two paths would be
        // meaningless.
        assert_eq!(batched.len(), N_TOKENS);
        for (b, p) in batched.iter().zip(per_token.iter()) {
            assert_eq!(
                b.data(),
                p.data(),
                "union output must equal per-token exactly"
            );
        }

        assert_eq!(
            (misses_per_token, misses_union),
            (8, 6),
            "per-token must re-fetch the shared experts; the union fetches each once"
        );
    }

    fn test_moe_layer_fixture() -> MoeLayer {
        let config = MoeConfig {
            num_experts: 2,
            num_experts_per_token: 2,
            expert_hidden_dim: 8,
            num_shared_experts: 0,
            aux_loss_coef: 0.0,
            normalize_router_logits: false,
            renormalize_topk: true,
        };
        let mut layer = MoeLayer::new(4, config);
        let router_w: Vec<f32> = (0..4 * 2).map(|i| (i as f32) * 0.1).collect();
        layer.router = MoeRouter::from_weight(
            Tensor::from_f32(&router_w, vec![4, 2]).unwrap(),
            2,
            false,
            true,
        );
        layer
    }

    #[test]
    fn streamed_forward_bit_identical_to_resident() {
        use crate::model::streaming::{
            CacheMode, ExpertStore, StreamingConfig, WeightSource, store::test_fixture,
        };
        use std::sync::Arc;

        let (_dir, f, specs) = test_fixture();
        let backend = crate::backend::cpu::CpuBackend::new();

        // Resident bank: load experts eagerly via extract-style copies.
        let resident: Vec<MoeExpert> = specs
            .iter()
            .map(|s| MoeExpert {
                gate_proj: {
                    let b = f
                        .tensor_slice(s.gate.shard, s.gate.offset, s.gate.len)
                        .unwrap();
                    Tensor::new(b.to_vec(), s.gate.shape.clone(), s.gate.dtype).unwrap()
                },
                up_proj: {
                    let b = f.tensor_slice(s.up.shard, s.up.offset, s.up.len).unwrap();
                    Tensor::new(b.to_vec(), s.up.shape.clone(), s.up.dtype).unwrap()
                },
                down_proj: {
                    let b = f
                        .tensor_slice(s.down.shard, s.down.offset, s.down.len)
                        .unwrap();
                    Tensor::new(b.to_vec(), s.down.shape.clone(), s.down.dtype).unwrap()
                },
                use_gelu: false,
                swiglu_limit: s.swiglu_limit,
            })
            .collect();

        let store = Arc::new(ExpertStore::new(
            Arc::new(WeightSource::Gguf(Arc::clone(&f))),
            StreamingConfig {
                enabled: true,
                cache: CacheMode::ViewOnly,
                ..Default::default()
            },
        ));
        store.register_layer(0, specs.clone());

        let mut layer_r = test_moe_layer_fixture();
        layer_r.experts = ExpertBank::Resident(resident);
        let mut layer_s = test_moe_layer_fixture();
        layer_s.experts = ExpertBank::Streamed {
            store,
            layer_idx: 0,
            num_experts: specs.len(),
        };

        let x = Tensor::from_f32(&[0.5, -1.0, 2.0, 0.25], vec![4]).unwrap();
        let out_r = layer_r.forward(&x, &backend).unwrap();
        let out_s = layer_s.forward(&x, &backend).unwrap();
        // THE oracle: byte-identical output (spec §7).
        assert_eq!(out_r.data(), out_s.data());
    }

    #[test]
    fn test_moe_stats() {
        let mut stats = MoeStats::new(4);

        let selection = ExpertSelection {
            indices: vec![vec![0, 1], vec![1, 2]],
            weights: vec![vec![0.6, 0.4], vec![0.7, 0.3]],
        };

        stats.record(&selection);

        assert_eq!(stats.total_tokens, 2);
        assert_eq!(stats.expert_counts[0], 1);
        assert_eq!(stats.expert_counts[1], 2);
        assert_eq!(stats.expert_counts[2], 1);
        assert_eq!(stats.expert_counts[3], 0);
    }

    /// M1: reduction-ORDER oracle for `forward_batch`.
    ///
    /// Every other streamed forward_batch fixture is top-2, and a 2-term f32
    /// weighted sum `w0·e0 + w1·e1` is order-INDEPENDENT (commutativity), so a
    /// regression that reduced experts in CHUNK/arrival order (or any order
    /// other than the token's `topk_idx` position order) would still pass every
    /// 2-term test. This test uses `top_k = 3` so the per-token reduce has THREE
    /// terms — f32 addition is not associative, so `(a+b)+c` ≠ `(c+b)+a` in the
    /// low bits, and only reducing in the exact per-token position order matches
    /// `forward`.
    ///
    /// Construction that makes order genuinely matter:
    ///   * `test_fixture_n(8)` streamed over an Lru store, `budget = 400` B ⇒
    ///     each 384-B expert is its OWN chunk, so a token's 3 experts land in 3
    ///     SEPARATE `get_many` chunks.
    ///   * We route the 3 tokens to experts {4,5,6} (comparable output
    ///     magnitudes — same order of magnitude in `test_fixture_n`'s
    ///     `e*1000+i` payload — with comparable softmax weights, so no single
    ///     term dominates and reordering perturbs the low bits).
    ///   * The three tokens' position orders — A:[6,5,4], B:[4,5,6], C:[5,6,4]
    ///     — DIFFER from each other AND from the union's first-seen/chunk order
    ///     ([6,5,4]). So for tokens B and C the chunk-arrival order diverges
    ///     from that token's selection order: a chunk-order reduce would give a
    ///     different byte result than the position-order reduce this asserts.
    #[test]
    fn forward_batch_streamed_three_term_reduce_is_position_order() {
        use crate::model::streaming::{
            CacheMode, ExpertStore, StreamingConfig, WeightSource, store::test_fixture_n,
        };
        use std::sync::Arc;

        const N_EXPERTS: usize = 8;
        let hidden = 4usize;

        let (_dir, f, specs) = test_fixture_n(N_EXPERTS);
        let backend = crate::backend::cpu::CpuBackend::new();

        // Expert-major router weights [hidden=4, num_experts=8]: index =
        // expert*hidden + dim. For a one-hot token in dim d, expert e scores
        // `router_w[e*hidden + d]`. Experts 4,5,6 get positive, per-dim-ranked
        // scores; all other experts score -1 so the top-3 is unambiguously
        // {4,5,6} with a per-token-specific ORDER.
        let mut router_w = vec![-1.0f32; hidden * N_EXPERTS];
        // dim 0 (token A): e6=1.0 > e5=0.5 > e4=0.3  ⇒ order [6,5,4]
        router_w[6 * hidden] = 1.0;
        router_w[5 * hidden] = 0.5;
        router_w[4 * hidden] = 0.3;
        // dim 1 (token B): e4=1.0 > e5=0.5 > e6=0.3  ⇒ order [4,5,6]
        router_w[4 * hidden + 1] = 1.0;
        router_w[5 * hidden + 1] = 0.5;
        router_w[6 * hidden + 1] = 0.3;
        // dim 2 (token C): e5=1.0 > e6=0.5 > e4=0.3  ⇒ order [5,6,4]
        router_w[5 * hidden + 2] = 1.0;
        router_w[6 * hidden + 2] = 0.5;
        router_w[4 * hidden + 2] = 0.3;

        let make_router = || {
            MoeRouter::from_weight(
                Tensor::from_f32(&router_w, vec![hidden, N_EXPERTS]).unwrap(),
                3,
                false,
                true,
            )
        };

        let config = MoeConfig {
            num_experts: N_EXPERTS,
            num_experts_per_token: 3,
            expert_hidden_dim: 8,
            num_shared_experts: 0,
            aux_loss_coef: 0.0,
            normalize_router_logits: false,
            renormalize_topk: true,
        };

        // One-hot tokens A/B/C in dims 0/1/2.
        let h: Vec<Tensor> = (0..3)
            .map(|d| {
                let mut v = vec![0f32; hidden];
                v[d] = 1.0;
                Tensor::from_f32(&v, vec![hidden]).unwrap()
            })
            .collect();

        // Guard the fixture actually delivers the intended distinct 3-expert
        // position orders (so the ≥3-term reduce is genuinely order-sensitive).
        let router = make_router();
        let orders: Vec<Vec<usize>> = h
            .iter()
            .map(|x| router.route(x).unwrap().indices.swap_remove(0))
            .collect();
        assert_eq!(orders[0], vec![6, 5, 4], "token A position order");
        assert_eq!(orders[1], vec![4, 5, 6], "token B position order");
        assert_eq!(orders[2], vec![5, 6, 4], "token C position order");
        // Tokens B and C route to the same expert SET as A but in a DIFFERENT
        // order than the union/chunk-arrival order ([6,5,4]) — the property a
        // chunk-order reduce would get wrong.
        assert_ne!(
            orders[1], orders[0],
            "B order must differ from A/union order"
        );
        // Explicit, in-test proof (post-review) that token C's order also
        // genuinely diverges from the union/chunk-arrival order `[6, 5, 4]`
        // (== `orders[0]`) — not just from `orders[1]` above. Without this,
        // the >= 3-term reorder discrimination this test exists to exercise
        // is only author-claimed for token C, not asserted.
        assert_ne!(
            orders[2],
            vec![6, 5, 4],
            "token C's position order must differ from the union/chunk-arrival \
             order for this test to exercise >= 3-term reorder"
        );

        let store = Arc::new(ExpertStore::new(
            Arc::new(WeightSource::Gguf(Arc::clone(&f))),
            StreamingConfig {
                enabled: true,
                cache: CacheMode::Lru,
                budget_bytes: Some(400), // one 384-B expert per chunk
                ..Default::default()
            },
        ));
        store.register_layer(0, specs.clone());

        let mut layer = MoeLayer::new(hidden, config);
        layer.router = make_router();
        layer.experts = ExpertBank::Streamed {
            store,
            layer_idx: 0,
            num_experts: N_EXPERTS,
        };

        let refs: Vec<&Tensor> = h.iter().collect();
        let per_token: Vec<Tensor> = h
            .iter()
            .map(|x| layer.forward(x, &backend).unwrap())
            .collect();
        let batched = layer.forward_batch(&refs, &backend).unwrap();

        assert_eq!(batched.len(), 3);
        for (t, (b, p)) in batched.iter().zip(per_token.iter()).enumerate() {
            // Byte-identical: only a position-order reduce (matching `forward`)
            // achieves this for a 3-term sum spread across 3 chunks. A
            // chunk-order or reversed reduce diverges in the f32 low bits.
            assert_eq!(
                b.data(),
                p.data(),
                "token {t}: streamed batched must equal per-token exactly (3-term \
                 position-order reduce)"
            );
        }
    }

    /// H2: the shared-budget invariant `resident_bytes + pinned_bytes <=
    /// budget_bytes` must hold through the ACTUAL batched-prefill fetch while a
    /// pinned tier is non-empty — the exact condition the `chunk_union_by_budget`
    /// fix protects. The chunker PARTITION math is unit-tested in isolation
    /// (`store::tests::chunk_union_packs_against_lru_headroom_not_full_budget`),
    /// but nothing exercised it through `forward_batch`'s real `get_many` fetch
    /// under a pin.
    ///
    /// Setup: `test_fixture_n(8)` (384 B/expert), `budget = 4×384 = 1536` B,
    /// `working_set_floor(1) = 2×384 = 768` B ⇒ `effective_pin_budget = 768` B,
    /// so pinning experts {0,1} fills the pin tier exactly (768 B) and leaves an
    /// LRU headroom of `1536 − 768 = 768` B = 2 experts.
    ///
    /// Because `forward_batch` holds every expert of a chunk alive together
    /// while it runs them, and evicting a still-referenced entry moves it to
    /// `evicted_pending` WITHOUT reclaiming `resident_bytes`, the peak live
    /// footprint during a chunk is `pinned_bytes + (chunk's non-pinned bytes)`.
    /// The fix caps a chunk's non-pinned bytes at the headroom (`budget −
    /// pinned`), so the peak stays ≤ `budget`. Packing against the FULL budget
    /// instead lets a chunk carry up to `budget` non-pinned bytes ⇒ peak ≈
    /// `budget + pinned` ≈ 2× budget (the DeepSeek-V3 OOM this guards).
    ///
    /// We assert the invariant two ways: (a) `forward_batch` == per-token
    /// `forward` byte-identical AND the post-call snapshot is within budget
    /// (a sanity anchor — the transient peak is already reclaimed by then); and
    /// (b) the load-bearing check — we replay `forward_batch`'s own fetch loop
    /// (`chunk_union_by_budget` + `get_many`, HOLDING each chunk's `Arc`s the
    /// way `forward_batch` does) and assert `resident_bytes + pinned_bytes <=
    /// budget` AT THE PEAK, while the chunk is still referenced. Reverting the
    /// chunker to pack against the full budget makes some chunk hold enough
    /// non-pinned experts to blow past budget → (b) fails.
    #[test]
    fn forward_batch_shared_budget_invariant_holds_with_pinned_tier() {
        use crate::model::streaming::{
            CacheMode, ExpertStore, StreamingConfig, WeightSource, store::test_fixture_n,
        };
        use std::sync::Arc;

        const N_EXPERTS: usize = 8;
        let hidden = 4usize;

        let (_dir, f, specs) = test_fixture_n(N_EXPERTS);
        let per_expert = (specs[0].gate.len + specs[0].up.len + specs[0].down.len) as u64;
        assert_eq!(per_expert, 384);
        let budget_bytes = 4 * per_expert; // 1536: room for 4 experts total
        let backend = crate::backend::cpu::CpuBackend::new();

        let store = Arc::new(ExpertStore::new(
            Arc::new(WeightSource::Gguf(Arc::clone(&f))),
            StreamingConfig {
                enabled: true,
                cache: CacheMode::Lru,
                budget_bytes: Some(budget_bytes),
                ..Default::default()
            },
        ));
        store.register_layer(0, specs.clone());

        // Pin a real subset: experts 0 and 1 fill the pin tier exactly
        // (effective_pin_budget = budget - floor(1) = 768 = 2 experts). Pass a
        // huge caller budget; the store clamps to what it can afford.
        let pinned = store
            .pin_experts(&[(0, 0), (0, 1)], 100 * per_expert)
            .unwrap();
        assert_eq!(pinned, 2 * per_expert, "both experts must pin");
        let pinned_bytes = store.stats().pinned_bytes;
        assert_eq!(pinned_bytes, 2 * per_expert);
        let headroom = budget_bytes - pinned_bytes; // 768 = 2 experts

        // --- (a) forward_batch == per-token forward, byte-identical ---
        // 4 one-hot tokens; router routes token i to {0 (pinned), i+2}.
        let mut router_w = vec![0f32; hidden * N_EXPERTS];
        router_w[..hidden].fill(5.0); // expert 0 (row 0): shared, pinned
        for i in 0..hidden {
            router_w[(i + 2) * hidden + i] = 10.0; // expert i+2: token-i-specific
        }
        let make_router = || {
            MoeRouter::from_weight(
                Tensor::from_f32(&router_w, vec![hidden, N_EXPERTS]).unwrap(),
                2,
                false,
                true,
            )
        };
        let config = MoeConfig {
            num_experts: N_EXPERTS,
            num_experts_per_token: 2,
            expert_hidden_dim: 8,
            num_shared_experts: 0,
            aux_loss_coef: 0.0,
            normalize_router_logits: false,
            renormalize_topk: true,
        };
        let mut layer = MoeLayer::new(hidden, config);
        layer.router = make_router();
        layer.experts = ExpertBank::Streamed {
            store: Arc::clone(&store),
            layer_idx: 0,
            num_experts: N_EXPERTS,
        };

        let h: Vec<Tensor> = (0..hidden)
            .map(|i| {
                let mut v = vec![0f32; hidden];
                v[i] = 1.0;
                Tensor::from_f32(&v, vec![hidden]).unwrap()
            })
            .collect();
        let refs: Vec<&Tensor> = h.iter().collect();
        let per_token: Vec<Tensor> = h
            .iter()
            .map(|x| layer.forward(x, &backend).unwrap())
            .collect();
        let batched = layer.forward_batch(&refs, &backend).unwrap();
        assert_eq!(batched.len(), hidden);
        for (t, (b, p)) in batched.iter().zip(per_token.iter()).enumerate() {
            assert_eq!(
                b.data(),
                p.data(),
                "token {t}: batched must equal per-token"
            );
        }
        // Post-call snapshot within budget (sanity anchor; the transient peak is
        // already reclaimed here since forward_batch dropped every chunk's Arcs).
        let s = store.stats();
        assert!(
            s.resident_bytes + s.pinned_bytes <= budget_bytes,
            "post-call resident {} + pinned {} exceeded budget {budget_bytes}",
            s.resident_bytes,
            s.pinned_bytes
        );

        // --- (b) PEAK invariant through the real fetch path ---
        // Replay forward_batch's fetch loop over a union spanning every expert,
        // HOLDING each chunk's Arcs exactly as forward_batch holds `fetched`
        // while it runs a chunk. The peak resident during a chunk is what the
        // shared-budget fix caps; a full-budget chunker blows past it here.
        let union: Vec<usize> = (0..N_EXPERTS).collect();
        let chunks = store.chunk_union_by_budget(0, &union);
        let mut peak: u64 = 0;
        for chunk in &chunks {
            let held = store.get_many(0, chunk).unwrap();
            let s = store.stats();
            let live = s.resident_bytes + s.pinned_bytes;
            peak = peak.max(live);
            assert!(
                live <= budget_bytes,
                "PEAK shared-budget invariant violated on chunk {chunk:?}: resident {} \
                 + pinned {} = {live} > budget {budget_bytes} (headroom {headroom})",
                s.resident_bytes,
                s.pinned_bytes,
            );
            drop(held); // release before the next chunk (as forward_batch does)
        }
        // The peak must have actually reached the working set (otherwise the
        // budget was too loose to be a meaningful test): with headroom = 2
        // experts + a 2-expert pin tier, a full chunk drives resident to the
        // headroom, so peak == budget.
        assert_eq!(
            peak, budget_bytes,
            "expected the fetch to reach the full shared budget at peak; peak={peak}"
        );
    }

    /// Phase 7 (CAI-44): the public `ExpertBank::resolve_speculative` must
    /// fetch through `get_many_speculative` (no heat) while `resolve` fetches
    /// through `get_many` (heat). The forward paths no longer resolve (they
    /// run `forward_routed`, pinned by
    /// `forward_routed_speculative_does_not_record_heat`); this keeps the
    /// public resolve pair honest.
    #[test]
    fn expert_bank_resolve_speculative_does_not_record_heat() {
        use crate::model::streaming::{
            CacheMode, ExpertStore, StreamingConfig, WeightSource, store::test_fixture_n,
        };
        use std::sync::Arc;

        const N_EXPERTS: usize = 4;
        let (_dir, f, specs) = test_fixture_n(N_EXPERTS);
        let store = Arc::new(ExpertStore::new(
            Arc::new(WeightSource::Gguf(f)),
            StreamingConfig {
                enabled: true,
                cache: CacheMode::Lru,
                budget_bytes: Some(1 << 20),
                // repin > 0 activates the learning cache so heat is recorded.
                repin: 1,
                ..Default::default()
            },
        ));
        store.register_layer(0, specs);

        let bank = ExpertBank::Streamed {
            store: Arc::clone(&store),
            layer_idx: 0,
            num_experts: N_EXPERTS,
        };

        // Committed resolve records heat for expert 0.
        let _ = bank.resolve(&[0]).unwrap();
        // Speculative resolve of a different expert records none, and a
        // speculative re-resolve of expert 0 leaves its heat untouched.
        let _ = bank.resolve_speculative(&[1]).unwrap();
        let _ = bank.resolve_speculative(&[0]).unwrap();

        let heats: std::collections::HashMap<_, _> = store.heat_snapshot().into_iter().collect();
        assert_eq!(
            heats.get(&(0, 0)).copied(),
            Some(1.0),
            "resolve() must earn heat; a later resolve_speculative() of the \
             same expert must not raise it"
        );
        assert_eq!(
            heats.get(&(0, 1)).copied(),
            None,
            "an expert touched only by resolve_speculative() must record no heat"
        );
    }

    /// Phase 7 (CAI-44), the last link of the MTP draft's CPU chain: a
    /// speculative `ExpertBank::forward_routed` must reach the store without
    /// recording routing heat, while a committed one records it. (The whole
    /// chain from `DeepSeekMoeLayer::forward_speculative` is pinned by
    /// `deepseek_moe`'s `forward_speculative_records_no_heat_and_forward_does`.)
    #[test]
    fn forward_routed_speculative_does_not_record_heat() {
        use crate::model::streaming::{
            CacheMode, ExpertStore, StreamingConfig, WeightSource, store::test_fixture_n,
        };
        use std::sync::Arc;

        let (_dir, f, specs) = test_fixture_n(4);
        let store = Arc::new(ExpertStore::new(
            Arc::new(WeightSource::Gguf(f)),
            StreamingConfig {
                enabled: true,
                cache: CacheMode::Lru,
                budget_bytes: Some(1 << 20),
                // repin > 0 activates the learning cache so heat is recorded.
                repin: 1,
                ..Default::default()
            },
        ));
        store.register_layer(0, specs);
        let bank = ExpertBank::Streamed {
            store: Arc::clone(&store),
            layer_idx: 0,
            num_experts: 4,
        };
        let backend = CpuBackend::new();
        // The fixture's experts are hidden = 4.
        let x = Tensor::from_f32(&[0.1f32, -0.2, 0.3, 0.05], vec![4]).unwrap();

        bank.forward_routed(&[0], &x, &backend, false).unwrap();
        bank.forward_routed(&[1], &x, &backend, true).unwrap();
        bank.forward_routed(&[0], &x, &backend, true).unwrap();

        let heats: std::collections::HashMap<_, _> = store.heat_snapshot().into_iter().collect();
        assert_eq!(
            heats.get(&(0, 0)).copied(),
            Some(1.0),
            "a committed forward_routed earns heat; a speculative one of the \
             same expert must not raise it"
        );
        assert_eq!(
            heats.get(&(0, 1)).copied(),
            None,
            "an expert run only speculatively must record no heat"
        );
    }

    /// A shared expert whose forward fails makes `MoeLayer::forward` return
    /// `Err` (like a routed one) instead of panicking.
    #[test]
    fn a_failing_shared_expert_is_an_error_not_a_panic() {
        let backend = CpuBackend::new();
        let config = MoeConfig {
            num_experts: 4,
            num_experts_per_token: 2,
            expert_hidden_dim: 16,
            num_shared_experts: 1,
            aux_loss_coef: 0.0,
            normalize_router_logits: true,
            renormalize_topk: true,
        };
        let mut layer = MoeLayer::new(8, config);
        let input = Tensor::from_f32(&[0.1f32; 8], vec![8]).unwrap();
        assert!(
            layer.forward(&input, &backend).is_ok(),
            "the same layer with a well-formed shared expert succeeds"
        );
        // A down projection of the wrong width: [3, 5] instead of [16, 8].
        layer.shared_experts[0].down_proj = Tensor::from_f32(&[0.0f32; 15], vec![3, 5]).unwrap();
        // Only the shared expert changed, so its error is the one returned.
        assert!(layer.forward(&input, &backend).is_err());
        assert!(
            layer.shared_experts[0].forward(&input, &backend).is_err(),
            "the mis-shaped shared expert fails on its own"
        );
    }

    /// Task 4 (V41 MoE): `ExpertExecutor` is object-safe — Plan 3's remote
    /// impl slots behind `&dyn ExpertExecutor` without touching callers.
    #[test]
    fn test_expert_executor_dyn_dispatch() {
        struct ScaleByTwo;
        impl ExpertExecutor for ScaleByTwo {
            fn run_experts(
                &self,
                x: &[f32],
                idx: &[usize],
                weights: &[f32],
            ) -> crate::model::error::ModelResult<Vec<f32>> {
                assert_eq!(idx.len(), weights.len());
                Ok(x.iter().map(|v| 2.0 * v).collect())
            }
        }
        let exec: &dyn ExpertExecutor = &ScaleByTwo;
        assert_eq!(
            exec.run_experts(&[1.0, 2.0], &[0], &[1.0]).unwrap(),
            vec![2.0, 4.0]
        );
    }

    /// `[k, n]` column-major Q8_0 tensor of `w` (`W[i, j] = w[i + j * k]`)
    /// and its dequantized f32 values in the same layout.
    fn q8_0_matrix(w: &[f32], k: usize, n: usize) -> (Tensor, Vec<f32>) {
        use crate::tensor::quant::{dequantize_q8_0, quantize_q8_0};
        let mut bytes = Vec::new();
        let mut deq = vec![0.0f32; k * n];
        for (c, chunk) in w.as_chunks::<32>().0.iter().enumerate() {
            let block = quantize_q8_0(chunk);
            let out: &mut [f32; 32] = (&mut deq[c * 32..(c + 1) * 32]).try_into().unwrap();
            dequantize_q8_0(&block, out);
            bytes.extend_from_slice(bytemuck::bytes_of(&block));
        }
        (Tensor::new(bytes, vec![k, n], DType::Q8_0).unwrap(), deq)
    }

    /// `y[j] = sum_i x[i] * W[i, j]` in f64 for a `[k, n]` column-major `w`.
    fn vec_mat_f64(x: &[f64], w: &[f32], k: usize, n: usize) -> Vec<f64> {
        (0..n)
            .map(|j| (0..k).map(|i| x[i] * f64::from(w[i + j * k])).sum())
            .collect()
    }

    /// The mixed gate/up path of `MoeExpert::forward` — one projection F32
    /// (`vec_mat`), the other quantized (`vec_mat_q`), so the paired
    /// `vec_mat_q_pair` is NOT taken — matches an f64 SwiGLU over the
    /// dequantized weights, for both orientations, with a quantized down
    /// projection.
    #[test]
    fn expert_forward_mixed_f32_and_quantized_matches_reference() {
        let (hidden, inter) = (64usize, 32usize);
        let wave = |seed: usize, len: usize| -> Vec<f32> {
            (0..len)
                .map(|i| (((seed * 131 + i * 7) % 97) as f32 - 48.0) * 0.004)
                .collect()
        };
        let gate_w = wave(1, hidden * inter);
        let up_w = wave(2, hidden * inter);
        let down_w = wave(3, inter * hidden);
        let (down_q, down_deq) = q8_0_matrix(&down_w, inter, hidden);
        let x: Vec<f32> = (0..hidden).map(|i| ((i as f32) * 0.21).sin()).collect();
        let xt = Tensor::from_f32(&x, vec![hidden]).unwrap();
        let backend = CpuBackend::new();
        let x64: Vec<f64> = x.iter().map(|&v| f64::from(v)).collect();

        for quantized_gate in [true, false] {
            let (gate_q, gate_deq) = q8_0_matrix(&gate_w, hidden, inter);
            let (up_q, up_deq) = q8_0_matrix(&up_w, hidden, inter);
            let (gate_proj, gate_ref, up_proj, up_ref) = if quantized_gate {
                (
                    gate_q,
                    gate_deq,
                    Tensor::from_f32(&up_w, vec![hidden, inter]).unwrap(),
                    up_w.clone(),
                )
            } else {
                (
                    Tensor::from_f32(&gate_w, vec![hidden, inter]).unwrap(),
                    gate_w.clone(),
                    up_q,
                    up_deq,
                )
            };
            let expert = MoeExpert {
                gate_proj,
                up_proj,
                down_proj: down_q.clone(),
                use_gelu: false,
                swiglu_limit: 0.0,
            };
            let got = expert.forward(&xt, &backend).unwrap();
            let got = got.as_f32().unwrap();

            let g = vec_mat_f64(&x64, &gate_ref, hidden, inter);
            let u = vec_mat_f64(&x64, &up_ref, hidden, inter);
            let h: Vec<f64> = g
                .iter()
                .zip(&u)
                .map(|(&g, &u)| g / (1.0 + (-g).exp()) * u)
                .collect();
            let want = vec_mat_f64(&h, &down_deq, inter, hidden);
            assert_eq!(got.len(), hidden);
            for (j, (&o, &w)) in got.iter().zip(&want).enumerate() {
                assert!(
                    (f64::from(o) - w).abs() <= 1e-5 + w.abs() * 1e-4,
                    "quantized_gate={quantized_gate} out[{j}]: got {o}, want {w}"
                );
            }
        }
    }

    /// The clamped SwiGLU on the paired path — gate and up both quantized, so
    /// `vec_mat_q_pair` runs them together (the DeepSeek V4/V4.1 expert
    /// path) — clamps `up` to `[-limit, limit]` and `gate` to at most
    /// `limit`, matching an f64 reference over the dequantized weights.
    #[test]
    fn expert_forward_paired_quantized_swiglu_clamp_matches_reference() {
        let (hidden, inter) = (64usize, 32usize);
        let limit = 0.05f32;
        let wave = |seed: usize, len: usize| -> Vec<f32> {
            (0..len)
                .map(|i| (((seed * 131 + i * 7) % 97) as f32 - 48.0) * 0.004)
                .collect()
        };
        let (gate_q, gate_deq) = q8_0_matrix(&wave(1, hidden * inter), hidden, inter);
        let (up_q, up_deq) = q8_0_matrix(&wave(2, hidden * inter), hidden, inter);
        let (down_q, down_deq) = q8_0_matrix(&wave(3, inter * hidden), inter, hidden);
        let x: Vec<f32> = (0..hidden).map(|i| ((i as f32) * 0.21).sin()).collect();
        let expert = MoeExpert {
            gate_proj: gate_q,
            up_proj: up_q,
            down_proj: down_q,
            use_gelu: false,
            swiglu_limit: limit,
        };
        let backend = CpuBackend::new();
        let got = expert
            .forward(&Tensor::from_f32(&x, vec![hidden]).unwrap(), &backend)
            .unwrap();
        let got = got.as_f32().unwrap();

        let x64: Vec<f64> = x.iter().map(|&v| f64::from(v)).collect();
        let l = f64::from(limit);
        let g = vec_mat_f64(&x64, &gate_deq, hidden, inter);
        let u = vec_mat_f64(&x64, &up_deq, hidden, inter);
        assert!(
            g.iter().any(|&v| v > l) && u.iter().any(|&v| v.abs() > l),
            "the inputs must exercise both clamps"
        );
        let h: Vec<f64> = g
            .iter()
            .zip(&u)
            .map(|(&g, &u)| {
                let g = g.min(l);
                let u = u.clamp(-l, l);
                g / (1.0 + (-g).exp()) * u
            })
            .collect();
        let want = vec_mat_f64(&h, &down_deq, inter, hidden);
        for (j, (&o, &w)) in got.iter().zip(&want).enumerate() {
            assert!(
                (f64::from(o) - w).abs() <= 1e-6 + w.abs() * 1e-4,
                "out[{j}]: got {o}, want {w}"
            );
        }
    }

    /// On a streamed bank, an expert's own forward error comes back from
    /// `forward_routed` as that error (not the "never computed" fallback).
    #[test]
    fn forward_routed_streamed_expert_error_is_returned() {
        use crate::model::streaming::{
            CacheMode, ExpertStore, StreamingConfig, WeightSource, store::test_fixture_n,
        };
        use std::sync::Arc;

        let (_dir, f, specs) = test_fixture_n(4);
        let store = Arc::new(ExpertStore::new(
            Arc::new(WeightSource::Gguf(f)),
            StreamingConfig {
                enabled: true,
                cache: CacheMode::Lru,
                budget_bytes: Some(1 << 20),
                ..Default::default()
            },
        ));
        store.register_layer(0, specs);
        let bank = ExpertBank::Streamed {
            store,
            layer_idx: 0,
            num_experts: 4,
        };
        // The fixture's experts are hidden = 4; a 3-wide input fails them.
        let x = Tensor::from_f32(&[0.1f32, 0.2, 0.3], vec![3]).unwrap();
        let err = bank
            .forward_routed(&[0, 1, 2], &x, &CpuBackend::new(), false)
            .unwrap_err();
        assert!(
            !err.to_string().contains("never computed"),
            "the expert's own error is returned: {err}"
        );
    }

    /// `forward_routed` refuses an out-of-range id on a resident bank with
    /// `InvalidArgument` (no panic, no partial result); on success each
    /// output is its selection position's expert's; and an expert's own
    /// forward error is returned as itself (the first one recorded) — not
    /// the "never computed" fallback, which a resident bank cannot reach
    /// (every position is run before the slots are read; only a streamed
    /// store that skipped a callback could leave one empty).
    #[test]
    fn forward_routed_resident_errors() {
        use crate::backend::BackendError;
        let layer = test_moe_layer_resident();
        let backend = CpuBackend::new();
        let x = Tensor::from_f32(&[0.25f32; HIDDEN], vec![HIDDEN]).unwrap();

        let err = layer
            .experts
            .forward_routed(&[0, 4], &x, &backend, false)
            .unwrap_err();
        match err {
            BackendError::InvalidArgument(msg) => {
                assert!(
                    msg.contains("routed expert 4 out of range (4 experts)"),
                    "{msg}"
                );
            }
            other => panic!("expected InvalidArgument, got {other:?}"),
        }

        let ok = layer
            .experts
            .forward_routed(&[3, 1], &x, &backend, false)
            .unwrap();
        assert_eq!(ok.len(), 2);
        let experts = layer.experts.as_resident().unwrap();
        for (out, id) in ok.iter().zip([3usize, 1]) {
            let want = experts[id].forward(&x, &backend).unwrap();
            assert_eq!(
                out.as_slice(),
                want.as_f32().unwrap(),
                "position order: expert {id}"
            );
        }

        let bad_x = Tensor::from_f32(&[0.25f32; HIDDEN + 1], vec![HIDDEN + 1]).unwrap();
        let err = layer
            .experts
            .forward_routed(&[3, 1], &bad_x, &backend, false)
            .unwrap_err();
        assert!(
            !err.to_string().contains("never computed"),
            "an expert's forward error must surface as itself, got {err}"
        );
    }

    /// The batched/union fill's resident arm returns `InvalidArgument` for
    /// an out-of-range routed id (it used to index `experts[id]` and panic),
    /// matching `forward_routed`.
    #[test]
    fn fill_union_expert_slots_resident_out_of_range_id_is_err() {
        use crate::backend::BackendError;
        let layer = test_moe_layer_resident();
        let backend = CpuBackend::new();
        let x = Tensor::from_f32(&[0.5f32; HIDDEN], vec![HIDDEN]).unwrap();
        let inputs = [&x, &x];
        let ids = vec![vec![0usize, 1], vec![2, 9]];
        // A panic (the old unchecked `experts[id]`) fails this test too.
        let err = fill_union_expert_slots(&layer.experts, &ids, &inputs, &backend).unwrap_err();
        match err {
            BackendError::InvalidArgument(msg) => {
                assert!(
                    msg.contains("routed expert 9 out of range (4 experts)"),
                    "{msg}"
                );
            }
            other => panic!("expected InvalidArgument, got {other:?}"),
        }
        // In-range ids still fill every slot.
        let ok_ids = vec![vec![0usize, 1], vec![2, 3]];
        let slots = fill_union_expert_slots(&layer.experts, &ok_ids, &inputs, &backend).unwrap();
        assert!(slots.iter().flatten().all(Option::is_some));
    }

    /// The streamed union fill returns an expert forward error (here a token
    /// input of the wrong width) as `Err` — the first error recorded, after
    /// which the remaining callbacks stop computing — never a partial fill.
    #[test]
    fn fill_union_expert_slots_streamed_forward_error_is_err() {
        use crate::model::streaming::{
            CacheMode, ExpertStore, StreamingConfig, WeightSource, store::test_fixture,
        };
        use std::sync::Arc;

        let (_dir, f, specs) = test_fixture();
        let backend = CpuBackend::new();
        let store = Arc::new(ExpertStore::new(
            Arc::new(WeightSource::Gguf(Arc::clone(&f))),
            StreamingConfig {
                enabled: true,
                cache: CacheMode::Lru,
                ..Default::default()
            },
        ));
        store.register_layer(0, specs.clone());
        let bank = ExpertBank::Streamed {
            store,
            layer_idx: 0,
            num_experts: specs.len(),
        };
        let good = Tensor::from_f32(&[0.5f32, -1.0, 2.0, 0.25], vec![4]).unwrap();
        let bad = Tensor::from_f32(&[0.5f32; 5], vec![5]).unwrap();
        let ids = vec![vec![0usize, 1], vec![1, 0], vec![0, 1]];

        let ok = fill_union_expert_slots(&bank, &ids, &[&good, &good, &good], &backend).unwrap();
        assert!(ok.iter().flatten().all(Option::is_some));

        let err = fill_union_expert_slots(&bank, &ids, &[&good, &bad, &good], &backend);
        assert!(err.is_err(), "a failing expert forward must fail the fill");
    }
}
