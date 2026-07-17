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
    /// Router weights [num_experts, hidden_dim]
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
        let weight = Tensor::zeros(vec![num_experts, hidden_dim], DType::F32);
        Self {
            weight,
            num_experts,
            top_k,
            normalize,
            renormalize_topk,
        }
    }

    /// Create from existing weight tensor.
    /// GGML shape convention: `[hidden_dim, num_experts]` where dim 0 is fastest.
    pub fn from_weight(weight: Tensor, top_k: usize, normalize: bool, renormalize_topk: bool) -> Self {
        let shape = weight.shape();
        let num_experts = if shape.len() >= 2 { shape[1] } else { shape[0] };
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
    /// * `hidden_states` - Input tensor [batch_size, hidden_dim] or [hidden_dim]
    ///
    /// # Returns
    /// Expert selection with indices and weights
    pub fn route(
        &self,
        hidden_states: &Tensor,
    ) -> Result<ExpertSelection, crate::backend::BackendError> {
        let h_data = hidden_states.as_f32()?;
        let w_data = self.weight.as_f32()?;

        let hidden_dim = self.weight.shape()[0];
        let h_shape = hidden_states.shape();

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
#[derive(Debug)]
pub struct MoeExpert {
    /// Gate projection [hidden_dim, intermediate_dim]
    pub gate_proj: Tensor,
    /// Up projection [hidden_dim, intermediate_dim]
    pub up_proj: Tensor,
    /// Down projection [intermediate_dim, hidden_dim]
    pub down_proj: Tensor,
    /// Use GELU-tanh activation instead of SiLU
    pub use_gelu: bool,
}

impl MoeExpert {
    /// Create a new expert with GGUF-convention weight shapes [in_features, out_features]
    pub fn new(hidden_dim: usize, intermediate_dim: usize) -> Self {
        Self {
            gate_proj: Tensor::zeros(vec![hidden_dim, intermediate_dim], DType::F32),
            up_proj: Tensor::zeros(vec![hidden_dim, intermediate_dim], DType::F32),
            down_proj: Tensor::zeros(vec![intermediate_dim, hidden_dim], DType::F32),
            use_gelu: false,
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

        // Gate projection: x @ gate_proj
        let mut gate_out = Tensor::zeros(vec![intermediate_dim], DType::F32);
        // vec_mat only handles F32; vec_mat_q handles quantized AND half (F16/BF16)
        if self.gate_proj.dtype() == DType::F32 {
            backend.vec_mat(x, &self.gate_proj, &mut gate_out)?;
        } else {
            backend.vec_mat_q(x, &self.gate_proj, &mut gate_out)?;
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

        // Up projection: x @ up_proj
        let mut up_out = Tensor::zeros(vec![intermediate_dim], DType::F32);
        // vec_mat only handles F32; vec_mat_q handles quantized AND half (F16/BF16)
        if self.up_proj.dtype() == DType::F32 {
            backend.vec_mat(x, &self.up_proj, &mut up_out)?;
        } else {
            backend.vec_mat_q(x, &self.up_proj, &mut up_out)?;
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
    pub fn is_streamed(&self) -> bool {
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
    /// borrows in place (no allocation).
    pub fn resolve(&self, ids: &[usize]) -> Result<ResolvedExperts<'_>, crate::backend::BackendError> {
        match self {
            Self::Resident(v) => Ok(ResolvedExperts::Resident(v)),
            Self::Streamed { store, layer_idx, .. } => Ok(ResolvedExperts::Streamed(
                store
                    .get_many(*layer_idx, ids)
                    .map_err(crate::backend::BackendError::Streaming)?,
            )),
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
    /// Optional shared expert gate weight [hidden_dim] for sigmoid gating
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
    /// * `hidden_states` - Input tensor [batch_size, hidden_dim] or [hidden_dim]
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

            // Resolve this token's routed experts once, up front. For the
            // streamed bank this is the get_many fetch (spec §1); for the
            // resident bank it borrows in place (no allocation). `resolved`
            // keeps streamed Arcs alive across the parallel compute below.
            let resolved = self.experts.resolve(indices.as_slice())?;

            // Run selected experts in parallel
            let expert_results: Vec<(Vec<f32>, f32)> = indices
                .par_iter()
                .zip(weights.par_iter())
                .enumerate()
                .map(|(position, (&id, &weight))| {
                    let expert = resolved.expert(position, id);
                    let out = expert
                        .forward(&token_input, backend)
                        .expect("expert forward failed");
                    (out.as_f32().unwrap().to_vec(), weight)
                })
                .collect();

            for (expert_data, weight) in &expert_results {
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
                    .map(|expert| {
                        let out = expert
                            .forward(&token_input, backend)
                            .expect("shared expert forward failed");
                        out.as_f32().unwrap().to_vec()
                    })
                    .collect();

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

        // Per-token, per-selected-position result slot (in SELECTION order).
        // Order of filling is irrelevant — these are indexed writes, not an
        // accumulation — so chunked/parallel fetch cannot reorder the reduce.
        let mut results: Vec<Vec<Option<Vec<f32>>>> =
            indices.iter().map(|idx| vec![None; idx.len()]).collect();

        match &self.experts {
            ExpertBank::Resident(experts) => {
                // No fetch/chunking: index in place, fill each slot.
                for t in 0..n {
                    for (position, &id) in indices[t].iter().enumerate() {
                        let out = experts[id].forward(&token_inputs[t], backend)?;
                        results[t][position] = Some(out.as_f32()?.to_vec());
                    }
                }
            }
            ExpertBank::Streamed { store, layer_idx, .. } => {
                // Deduped union of selected ids across all N tokens.
                let mut seen = std::collections::HashSet::new();
                let mut union: Vec<usize> = Vec::new();
                for idx in &indices {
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
                for chunk in store.chunk_union_by_budget(*layer_idx, &union) {
                    let fetched = store
                        .get_many(*layer_idx, &chunk)
                        .map_err(crate::backend::BackendError::Streaming)?;
                    let chunk_map: std::collections::HashMap<usize, &MoeExpert> = chunk
                        .iter()
                        .zip(fetched.iter())
                        .map(|(&id, cached)| (id, &cached.expert))
                        .collect();

                    for t in 0..n {
                        for (position, &id) in indices[t].iter().enumerate() {
                            if let Some(expert) = chunk_map.get(&id) {
                                let out = expert.forward(&token_inputs[t], backend)?;
                                results[t][position] = Some(out.as_f32()?.to_vec());
                            }
                        }
                    }
                    // `fetched` (and its Arcs) drop here.
                }
            }
        }

        // Reduce per token in position order, then add shared experts —
        // identical math and order to the per-token path (moe.rs:592-632).
        let mut outputs = Vec::with_capacity(n);
        for t in 0..n {
            let hidden_dim = hidden_dims[t];
            let mut output_data = vec![0.0f32; hidden_dim];

            for (position, &weight) in weights[t].iter().enumerate() {
                let expert_data = results[t][position].as_ref().ok_or_else(|| {
                    crate::backend::BackendError::OperationFailed(format!(
                        "forward_batch: expert result missing for token {t} position {position} \
                         (id {}); union fetch should have covered it",
                        indices[t][position]
                    ))
                })?;
                for (o, &e) in output_data.iter_mut().zip(expert_data.iter()) {
                    *o += weight * e;
                }
            }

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
                        let out = expert
                            .forward(&token_inputs[t], backend)
                            .expect("shared expert forward failed");
                        out.as_f32().unwrap().to_vec()
                    })
                    .collect();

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

    /// A1: `renormalize_topk=false` (HF `norm_topk_prob=false`) must yield
    /// the raw softmax-over-ALL-experts probability for each selected
    /// expert, NOT renormalized to sum to 1 over the selected top-k.
    /// Hand-computed 3-expert case: logits [2.0, 1.0, 0.0], top_k=2 selects
    /// experts 0 and 1 (weight[0]=hidden_dim=1 scalar, so logits == weight
    /// values directly).
    #[test]
    fn test_moe_router_renormalize_topk_false_yields_raw_full_softmax() {
        // GGML shape convention: [hidden_dim, num_experts] = [1, 3].
        let weight = Tensor::from_f32(&[2.0, 1.0, 0.0], vec![1, 3]).unwrap();
        let router = MoeRouter::from_weight(weight, 2, false, false);
        let hidden = Tensor::from_f32(&[1.0], vec![1]).unwrap();

        let selection = router.route(&hidden).unwrap();
        assert_eq!(selection.indices[0], vec![0, 1]);

        let exp_sum: f32 = [2.0f32, 1.0, 0.0].iter().map(|l| l.exp()).sum();
        let expect_p0 = 2.0f32.exp() / exp_sum;
        let expect_p1 = 1.0f32.exp() / exp_sum;

        let w = &selection.weights[0];
        assert!((w[0] - expect_p0).abs() < 1e-5, "got {}, want {}", w[0], expect_p0);
        assert!((w[1] - expect_p1).abs() < 1e-5, "got {}, want {}", w[1], expect_p1);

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

        // Router weights: GGML shape [hidden_dim, num_experts], data laid out
        // expert-major ([e*hidden_dim..]). Deterministic, spread so different
        // tokens pick different top-2 experts.
        let router_w: Vec<f32> = (0..4 * HIDDEN)
            .map(|i| ((i as f32) * 0.37).sin())
            .collect();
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

        let per_token: Vec<Tensor> = h.iter().map(|x| layer.forward(x, &backend).unwrap()).collect();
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
            store::test_fixture, CacheMode, ExpertStore, StreamingConfig, WeightSource,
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

        let per_token: Vec<Tensor> = h.iter().map(|x| layer.forward(x, &backend).unwrap()).collect();
        let batched = layer.forward_batch(&refs, &backend).unwrap();

        assert_eq!(batched.len(), 3);
        for (b, p) in batched.iter().zip(per_token.iter()) {
            assert_eq!(b.data(), p.data(), "streamed batched must equal per-token exactly");
        }
    }

    /// Proves batch-union issues fewer `ExpertStore` fetches than per-token
    /// streaming over the SAME inputs (Task 9b). The model-level attempt at
    /// this (`tests/streaming_prefetch.rs::batch_union_reduces_fetch_count`)
    /// could not discriminate: the tiny GGUF fixture has a stable top-2 per
    /// layer across all positions, so every token routes to the same
    /// experts and there's nothing for a per-token path to thrash on. Here
    /// we control routing directly: 4 tokens, top-2 = {shared expert 0,
    /// token-specific expert}, over an 8-expert fixture (`test_fixture_n(8)`,
    /// hidden=4/ffn=8/F32 -> 384 disk bytes/expert) with `budget_bytes:
    /// Some(400)` (holds exactly ONE resident expert).
    ///
    /// Per-token path: each `forward` call fetches its token's 2-expert
    /// selection in one `get_many`. Since only 1 expert fits resident,
    /// expert 0 (shared by every token) is evicted after each token and
    /// re-fetched (a miss) by the next token's call: 4 tokens x 2 ids = 8
    /// misses total.
    ///
    /// Union path: `forward_batch` computes the deduped union {0,1,2,3,4}
    /// (5 ids) up front and fetches it in budget-sized chunks (one expert
    /// per chunk here). Each id appears exactly once in the union, so it is
    /// fetched exactly once — applied to every token that routes to it while
    /// resident, then dropped before the next chunk: 5 misses total.
    ///
    /// 5 < 8: union strictly reduces fetch count under budget pressure that
    /// forces the per-token path to re-fetch a shared expert repeatedly.
    #[test]
    fn forward_batch_streamed_union_reduces_fetch_count_vs_per_token() {
        use crate::model::streaming::{
            store::test_fixture_n, CacheMode, ExpertStore, StreamingConfig, WeightSource,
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

        // Router weights (expert-major, [hidden=4, num_experts=8]): expert 0
        // scores 100 against ANY one-hot token (shared "always top-2"
        // expert); expert (i+1) scores 1000 against token i only, 0 against
        // the rest (token-specific expert). Experts 5..7 are never routed.
        // Top-2 per token i is therefore unambiguously {i+1, 0}.
        let hidden = 4usize;
        let mut router_w = vec![0f32; hidden * N_EXPERTS];
        for d in 0..hidden {
            router_w[0 * hidden + d] = 10.0; // expert 0: shared
        }
        for i in 0..N_TOKENS {
            router_w[(i + 1) * hidden + i] = 100.0; // expert i+1: token-i-only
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
        // And each set really is {0, i+1}, confirming the intended overlap
        // (shared expert 0) plus per-token uniqueness (expert i+1).
        for (i, set) in routed_sets.iter().enumerate() {
            let expected: std::collections::BTreeSet<usize> = [0, i + 1].into_iter().collect();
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
        let per_token: Vec<Tensor> = h.iter().map(|x| layer_a.forward(x, &backend).unwrap()).collect();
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
            assert_eq!(b.data(), p.data(), "union output must equal per-token exactly");
        }

        assert!(
            misses_union < misses_per_token,
            "expected union to issue strictly fewer fetches than per-token; \
             misses_per_token={misses_per_token} misses_union={misses_union}"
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
            store::test_fixture, CacheMode, ExpertStore, StreamingConfig, WeightSource,
        };
        use std::sync::Arc;

        let (_dir, f, specs) = test_fixture();
        let backend = crate::backend::cpu::CpuBackend::new();

        // Resident bank: load experts eagerly via extract-style copies.
        let resident: Vec<MoeExpert> = specs
            .iter()
            .map(|s| MoeExpert {
                gate_proj: {
                    let b = f.tensor_slice(s.gate.shard, s.gate.offset, s.gate.len).unwrap();
                    Tensor::new(b.to_vec(), s.gate.shape.clone(), s.gate.dtype).unwrap()
                },
                up_proj: {
                    let b = f.tensor_slice(s.up.shard, s.up.offset, s.up.len).unwrap();
                    Tensor::new(b.to_vec(), s.up.shape.clone(), s.up.dtype).unwrap()
                },
                down_proj: {
                    let b = f.tensor_slice(s.down.shard, s.down.offset, s.down.len).unwrap();
                    Tensor::new(b.to_vec(), s.down.shape.clone(), s.down.dtype).unwrap()
                },
                use_gelu: false,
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
}
