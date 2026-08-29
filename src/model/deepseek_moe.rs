//! DeepSeek-style Mixture of Experts (V2 / V3 / Kimi K2).
//!
//! Two routing variants share the same shape:
//!
//! 1. **V2 family** (DeepSeek-V2 / V2-Lite):
//!    - `scoring_func = softmax` over all routed experts
//!    - `topk_method  = greedy` (plain top-k) OR `group_limited_greedy`
//!    - `norm_topk_prob = false` AND `routed_scaling_factor = 1.0` for V2-Lite
//!    - shared experts always run, no shared-expert gate
//!
//! 2. **V3 / Kimi K2 family**:
//!    - `scoring_func = sigmoid` over all routed experts
//!    - `topk_method  = noaux_tc` — auxiliary-loss-free balancing via a
//!      per-expert routing bias added before group selection
//!    - `norm_topk_prob = true` then weights are scaled by
//!      `routed_scaling_factor`
//!    - shared experts always run
//!
//! In both variants the chosen experts' weights come from the original
//! per-expert scores (no re-softmax over the picked subset). This is the
//! key behavioural difference from the legacy `model::moe::MoeRouter`,
//! which softmaxes the picked-top-k logits and is wrong for DeepSeek.
//!
//! Routing semantics follow the DeepSeek V2/V3 papers; weight/selection
//! conventions verified empirically against deepseek-v2-lite.

use crate::backend::Backend;
use crate::backend::cpu::simd;
use crate::model::config::{DeepSeekMoeConfig, ScoringFunc, TopkMethod};
use crate::model::error::{ModelError, ModelResult};
use crate::model::moe::{ExpertBank, MoeExpert, fill_union_expert_slots};
use crate::tensor::Tensor;

/// One DeepSeek-style MoE FFN layer.
///
/// Owns its router weight, optional V3 expert-routing bias, the routed
/// experts, and the shared experts.
#[derive(Debug)]
pub struct DeepSeekMoeLayer {
    pub config: DeepSeekMoeConfig,
    /// Number of routed experts (`num_experts` in `ModelConfig`).
    pub num_routed_experts: usize,
    /// Top-k experts per token (`num_experts_per_token` in `ModelConfig`).
    pub top_k: usize,
    /// Hidden dim for the input/output of this layer.
    pub hidden_dim: usize,

    /// Router weight `[num_routed_experts, hidden_dim]` (PyTorch row-major).
    pub router_weight: Tensor,
    /// V3 noaux_tc routing bias `[num_routed_experts]`. None for V2.
    pub expert_routing_bias: Option<Tensor>,

    /// Routed experts: resident (default) or streamed from disk on demand
    /// through an `ExpertStore` (spec Task 9). Shared experts always stay
    /// eager — they run on every token, so streaming buys nothing there.
    pub routed_experts: ExpertBank,
    pub shared_experts: Vec<MoeExpert>,
}

impl DeepSeekMoeLayer {
    /// Build a new DeepSeek MoE layer.
    ///
    /// `router_weight` must have shape `[num_routed_experts, hidden_dim]`,
    /// matching the HF `mlp.gate.weight` layout. The forward path computes
    /// logits as `router_weight · x`, equivalent to PyTorch's
    /// `F.linear(x, router_weight, None)`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        config: DeepSeekMoeConfig,
        hidden_dim: usize,
        num_routed_experts: usize,
        top_k: usize,
        router_weight: Tensor,
        expert_routing_bias: Option<Tensor>,
        routed_experts: ExpertBank,
        shared_experts: Vec<MoeExpert>,
    ) -> ModelResult<Self> {
        if router_weight.shape() != [num_routed_experts, hidden_dim] {
            return Err(ModelError::ConfigError(format!(
                "router_weight shape {:?} != [{num_routed_experts}, {hidden_dim}]",
                router_weight.shape()
            )));
        }
        if routed_experts.len() != num_routed_experts {
            return Err(ModelError::ConfigError(format!(
                "routed_experts has {} entries, expected {num_routed_experts}",
                routed_experts.len()
            )));
        }
        if top_k == 0 || top_k > num_routed_experts {
            return Err(ModelError::ConfigError(format!(
                "top_k must be in [1, {num_routed_experts}], got {top_k}"
            )));
        }
        if let Some(ref bias) = expert_routing_bias
            && bias.shape() != [num_routed_experts]
        {
            return Err(ModelError::ConfigError(format!(
                "expert_routing_bias shape {:?} != [{num_routed_experts}]",
                bias.shape()
            )));
        }
        if config.topk_method == TopkMethod::NoauxTc && expert_routing_bias.is_none() {
            return Err(ModelError::ConfigError(
                "noaux_tc routing requires expert_routing_bias".into(),
            ));
        }
        if config.n_group == 0 {
            return Err(ModelError::ConfigError("n_group must be >= 1".into()));
        }
        if !num_routed_experts.is_multiple_of(config.n_group) {
            return Err(ModelError::ConfigError(format!(
                "num_routed_experts ({num_routed_experts}) must be divisible by n_group ({})",
                config.n_group
            )));
        }
        if (config.topk_method == TopkMethod::GroupLimitedGreedy
            || config.topk_method == TopkMethod::NoauxTc)
            && (config.topk_group == 0 || config.topk_group > config.n_group)
        {
            return Err(ModelError::ConfigError(format!(
                "topk_group must be in [1, n_group={}], got {}",
                config.n_group, config.topk_group
            )));
        }

        Ok(Self {
            config,
            num_routed_experts,
            top_k,
            hidden_dim,
            router_weight,
            expert_routing_bias,
            routed_experts,
            shared_experts,
        })
    }

    /// Forward over a single token.
    ///
    /// `x` is `[hidden_dim]`. Returns `[hidden_dim]`.
    pub fn forward(&self, x: &Tensor, backend: &dyn Backend) -> ModelResult<Tensor> {
        self.forward_maybe_speculative(x, backend, false)
    }

    /// Like [`Self::forward`], but a streamed expert fetch does NOT accumulate
    /// routing heat (phase 7: MTP-aware heat exclusion). Used by the MTP draft
    /// block via `forward_deepseek_layer`.
    pub fn forward_speculative(&self, x: &Tensor, backend: &dyn Backend) -> ModelResult<Tensor> {
        self.forward_maybe_speculative(x, backend, true)
    }

    fn forward_maybe_speculative(
        &self,
        x: &Tensor,
        backend: &dyn Backend,
        speculative: bool,
    ) -> ModelResult<Tensor> {
        if x.shape() != [self.hidden_dim] {
            return Err(ModelError::ConfigError(format!(
                "DeepSeekMoeLayer expects [hidden_dim={}] input, got shape {:?}",
                self.hidden_dim,
                x.shape()
            )));
        }
        let (topk_idx, topk_weight) = self.select_experts(x.as_f32()?)?;
        self.forward_selected_maybe_speculative(x, &topk_idx, &topk_weight, backend, speculative)
    }

    /// Routing decision only (steps 1–6 of the reference flow): returns the
    /// selected expert indices and their final weights. Split out so the GPU
    /// path can make the (tiny) routing decision on CPU while running the
    /// expert matmuls on device.
    pub fn select_experts(&self, h: &[f32]) -> ModelResult<(Vec<usize>, Vec<f32>)> {
        // -----------------------------------------------------------------
        // 1. Router logits: r[e] = sum_d router_weight[e, d] * x[d].
        // -----------------------------------------------------------------
        let w = self.router_weight.as_f32()?;
        let mut logits = vec![0.0_f32; self.num_routed_experts];
        for e in 0..self.num_routed_experts {
            let row = &w[e * self.hidden_dim..(e + 1) * self.hidden_dim];
            logits[e] = simd::dot_f32(h, row);
        }

        // -----------------------------------------------------------------
        // 2. Scores = scoring_func(logits) — softmax for V2, sigmoid for V3/K2.
        // For sigmoid, scores are independent per expert (not a probability
        // distribution); selection is still by score magnitude.
        // -----------------------------------------------------------------
        let scores = score_logits(&logits, self.config.scoring_func);

        // -----------------------------------------------------------------
        // 3. Apply V3 noaux_tc routing bias to selection scores (NOT to
        // weights). The bias is only used to *pick* experts; the returned
        // weight is the original score.
        // -----------------------------------------------------------------
        let selection_scores = if self.config.topk_method == TopkMethod::NoauxTc {
            let bias = self
                .expert_routing_bias
                .as_ref()
                .expect("expert_routing_bias guaranteed by constructor");
            let bias_data = bias.as_f32()?;
            scores
                .iter()
                .zip(bias_data.iter())
                .map(|(s, b)| s + b)
                .collect::<Vec<f32>>()
        } else {
            scores.clone()
        };

        // -----------------------------------------------------------------
        // 4. Pick top-k experts.
        // -----------------------------------------------------------------
        let topk_idx = match self.config.topk_method {
            TopkMethod::Greedy => greedy_topk(&selection_scores, self.top_k),
            TopkMethod::GroupLimitedGreedy => group_limited_topk(
                &selection_scores,
                self.config.n_group,
                self.config.topk_group,
                self.top_k,
            ),
            TopkMethod::NoauxTc => {
                // V3 picks via sum-of-top-2-per-group group score, then top-k
                // within picked groups. For V2-Lite test we won't hit this
                // path; still implementing it so Kimi K2 routing works.
                noaux_tc_topk(
                    &selection_scores,
                    self.config.n_group,
                    self.config.topk_group,
                    self.top_k,
                )
            }
        };

        // -----------------------------------------------------------------
        // 5. Look up the *original* (un-biased) score at each chosen index;
        // those become the routing weights. Reference: `topk_weight = scores[
        // gather(topk_idx)]` semantics — V3 doesn't use the biased score as
        // the weight, only to pick.
        // -----------------------------------------------------------------
        let mut topk_weight: Vec<f32> = topk_idx.iter().map(|&i| scores[i]).collect();

        // -----------------------------------------------------------------
        // 6. norm_topk_prob (V3) OR routed_scaling_factor (V2): exactly one.
        // Reference logic: `if top_k > 1 and norm_topk_prob: normalize ;
        // else: multiply by routed_scaling_factor`. V3 normalises and then
        // also multiplies by routed_scaling_factor (this is the post-V2
        // behaviour). Match that exactly:
        // -----------------------------------------------------------------
        if self.top_k > 1 && self.config.norm_topk_prob {
            let denom: f32 = topk_weight.iter().sum::<f32>() + 1e-20;
            for w in &mut topk_weight {
                *w /= denom;
            }
            // V3 also scales after normalising. V2 falls into the `else`
            // below where the same multiply happens with factor=1.0.
            if self.config.routed_scaling_factor != 1.0 {
                for w in &mut topk_weight {
                    *w *= self.config.routed_scaling_factor;
                }
            }
        } else {
            for w in &mut topk_weight {
                *w *= self.config.routed_scaling_factor;
            }
        }

        Ok((topk_idx, topk_weight))
    }

    /// Run the already-selected experts (plus shared experts) and weighted-sum.
    pub fn forward_selected(
        &self,
        x: &Tensor,
        topk_idx: &[usize],
        topk_weight: &[f32],
        backend: &dyn Backend,
    ) -> ModelResult<Tensor> {
        self.forward_selected_maybe_speculative(x, topk_idx, topk_weight, backend, false)
    }

    /// `forward_selected` with a `speculative` flag: when `true`, a streamed
    /// expert fetch warms the cache without accumulating routing heat (phase
    /// 7). `false` is the ordinary committed path (unchanged behavior).
    fn forward_selected_maybe_speculative(
        &self,
        x: &Tensor,
        topk_idx: &[usize],
        topk_weight: &[f32],
        backend: &dyn Backend,
        speculative: bool,
    ) -> ModelResult<Tensor> {
        // -----------------------------------------------------------------
        // 7. Run picked experts and weighted-sum into the output.
        //
        // Resolve the selected experts once, up front: `Resident` borrows
        // them in place; `Streamed` fetches them via `ExpertStore::get_many`
        // (spec Task 9). `fetched` keeps the streamed Arcs alive across the
        // loop below.
        // -----------------------------------------------------------------
        let resolved = if speculative {
            self.routed_experts.resolve_speculative(topk_idx)
        } else {
            self.routed_experts.resolve(topk_idx)
        }
        .map_err(ModelError::Backend)?;

        let mut output_data = vec![0.0_f32; self.hidden_dim];
        for (position, (&id, &weight)) in topk_idx.iter().zip(topk_weight.iter()).enumerate() {
            let expert = resolved.expert(position, id);
            let expert_out = expert.forward(x, backend).map_err(ModelError::Backend)?;
            let expert_data = expert_out.as_f32()?;
            for (o, &e) in output_data.iter_mut().zip(expert_data.iter()) {
                *o += weight * e;
            }
        }

        // -----------------------------------------------------------------
        // 8. Shared experts always run, no gate (DeepSeek V2/V3 / Kimi K2).
        // -----------------------------------------------------------------
        for shared in &self.shared_experts {
            let shared_out = shared.forward(x, backend).map_err(ModelError::Backend)?;
            let shared_data = shared_out.as_f32()?;
            for (o, &s) in output_data.iter_mut().zip(shared_data.iter()) {
                *o += s;
            }
        }

        Tensor::from_f32(&output_data, vec![self.hidden_dim]).map_err(|e| {
            ModelError::ConfigError(format!("Tensor::from_f32 in DeepSeekMoeLayer.forward: {e}"))
        })
    }

    /// Batched DeepSeek MoE forward for streaming prefill.
    ///
    /// Processes N single-token hidden states (`[hidden_dim]` each) for one
    /// layer, fetching the UNION of selected routed experts across all N
    /// tokens (deduped) instead of per-token. For the streamed bank the union
    /// is fetched in budget-sized chunks (`ExpertStore::chunk_union_by_budget`,
    /// the same helper `MoeLayer::forward_batch` uses) so the working-set cap
    /// is never exceeded.
    ///
    /// `out[i]` is byte-for-byte identical to `self.forward(hidden_states[i],
    /// backend)`. The union/chunk only reorders FETCH, never the per-token
    /// math: for each token we fill a per-position result slot (in
    /// `select_experts`'s `topk_idx` order) as experts arrive, then — after
    /// every slot for that token is filled — accumulate into the output
    /// buffer in position order, exactly as `forward_selected` does
    /// (deepseek_moe.rs:278-285). f32 addition is not associative, so
    /// preserving this reduction order is what makes the outputs bit-equal
    /// even when a token's experts span multiple chunks. Shared experts are
    /// then added per token with no gate (deepseek_moe.rs:290-296), also
    /// unchanged.
    pub(crate) fn forward_batch(
        &self,
        hidden_states: &[&Tensor],
        backend: &dyn Backend,
    ) -> ModelResult<Vec<Tensor>> {
        let n = hidden_states.len();
        if n == 0 {
            return Ok(Vec::new());
        }

        // Route every token via the identical per-token routing decision.
        let mut topk_idx: Vec<Vec<usize>> = Vec::with_capacity(n);
        let mut topk_weight: Vec<Vec<f32>> = Vec::with_capacity(n);
        for &x in hidden_states {
            if x.shape() != [self.hidden_dim] {
                return Err(ModelError::ConfigError(format!(
                    "DeepSeekMoeLayer expects [hidden_dim={}] input, got shape {:?}",
                    self.hidden_dim,
                    x.shape()
                )));
            }
            let (idx, weight) = self.select_experts(x.as_f32()?)?;
            topk_idx.push(idx);
            topk_weight.push(weight);
        }

        // Fetch + per-position slot-fill (union/chunk machinery shared with
        // `MoeLayer::forward_batch`). The per-token reduce and the un-gated
        // shared-expert path below stay here — they are the
        // bit-identity-critical, caller-specific part (DeepSeek has no
        // shared-expert gate). `fill_union_expert_slots` surfaces
        // `get_many`/`forward` errors as `BackendError`; wrap once here.
        let results =
            fill_union_expert_slots(&self.routed_experts, &topk_idx, hidden_states, backend)
                .map_err(ModelError::Backend)?;

        // Reduce per token in position order, then add shared experts —
        // identical math and order to `forward_selected`
        // (deepseek_moe.rs:278-296).
        let mut outputs = Vec::with_capacity(n);
        for t in 0..n {
            let mut output_data = crate::model::moe::reduce_routed_slots(
                &results[t],
                &topk_weight[t],
                self.hidden_dim,
            )
            .map_err(ModelError::ConfigError)?;

            for shared in &self.shared_experts {
                let shared_out = shared
                    .forward(hidden_states[t], backend)
                    .map_err(ModelError::Backend)?;
                let shared_data = shared_out.as_f32()?;
                for (o, &s) in output_data.iter_mut().zip(shared_data.iter()) {
                    *o += s;
                }
            }

            outputs.push(
                Tensor::from_f32(&output_data, vec![self.hidden_dim]).map_err(|e| {
                    ModelError::ConfigError(format!(
                        "Tensor::from_f32 in DeepSeekMoeLayer.forward_batch: {e}"
                    ))
                })?,
            );
        }

        Ok(outputs)
    }
}

// ---------------------------------------------------------------------------
// Internal helpers — kept private so the routing rules live in one place.
// ---------------------------------------------------------------------------

fn score_logits(logits: &[f32], func: ScoringFunc) -> Vec<f32> {
    match func {
        ScoringFunc::Softmax => {
            // Stable softmax.
            let max = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let mut exps: Vec<f32> = logits.iter().map(|&l| (l - max).exp()).collect();
            let denom: f32 = exps.iter().sum();
            let inv = 1.0 / denom;
            for e in &mut exps {
                *e *= inv;
            }
            exps
        }
        ScoringFunc::Sigmoid => logits.iter().map(|&l| 1.0 / (1.0 + (-l).exp())).collect(),
    }
}

fn greedy_topk(scores: &[f32], k: usize) -> Vec<usize> {
    let mut idx: Vec<(usize, f32)> = scores.iter().cloned().enumerate().collect();
    idx.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    idx.into_iter().take(k).map(|(i, _)| i).collect()
}

/// Group-limited top-k (DeepSeek V2 large variant): split experts into
/// `n_group` equal groups, take the *max* score per group, pick the top
/// `topk_group` groups, then run plain top-k over only those groups'
/// experts. Reference: `MoEGate.forward` `group_limited_greedy` branch.
fn group_limited_topk(scores: &[f32], n_group: usize, topk_group: usize, k: usize) -> Vec<usize> {
    let experts_per_group = scores.len() / n_group;
    let group_scores: Vec<f32> = (0..n_group)
        .map(|g| {
            let lo = g * experts_per_group;
            let hi = lo + experts_per_group;
            scores[lo..hi]
                .iter()
                .cloned()
                .fold(f32::NEG_INFINITY, f32::max)
        })
        .collect();
    let chosen_groups: Vec<usize> = greedy_topk(&group_scores, topk_group);
    let mut allowed = vec![false; scores.len()];
    for g in chosen_groups {
        let lo = g * experts_per_group;
        allowed[lo..lo + experts_per_group].fill(true);
    }
    let masked: Vec<f32> = scores
        .iter()
        .zip(allowed.iter())
        .map(|(s, &allow)| if allow { *s } else { f32::NEG_INFINITY })
        .collect();
    greedy_topk(&masked, k)
}

/// V3 noaux_tc top-k: group score is the *sum of the top-2* expert scores
/// per group (not the max). Then pick top `topk_group` groups, and within
/// those run plain top-k. Reference: `MoEGate.forward` `noaux_tc` branch
/// in DeepSeek V3 modeling code (sum-of-top-2 distinguishes V3 from V2's
/// max-of-group).
fn noaux_tc_topk(scores: &[f32], n_group: usize, topk_group: usize, k: usize) -> Vec<usize> {
    let experts_per_group = scores.len() / n_group;
    let group_scores: Vec<f32> = (0..n_group)
        .map(|g| {
            let lo = g * experts_per_group;
            let hi = lo + experts_per_group;
            // sum of top-2 within the group
            let mut group: Vec<f32> = scores[lo..hi].to_vec();
            group.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
            group.iter().take(2).sum()
        })
        .collect();
    let chosen_groups: Vec<usize> = greedy_topk(&group_scores, topk_group);
    let mut allowed = vec![false; scores.len()];
    for g in chosen_groups {
        let lo = g * experts_per_group;
        allowed[lo..lo + experts_per_group].fill(true);
    }
    let masked: Vec<f32> = scores
        .iter()
        .zip(allowed.iter())
        .map(|(s, &allow)| if allow { *s } else { f32::NEG_INFINITY })
        .collect();
    greedy_topk(&masked, k)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::cpu::CpuBackend;
    use crate::tensor::DType;

    /// Hand-built MoE: 4 experts, hidden=2, top-2, no shared. Forces
    /// deterministic routing so we can pin which experts get picked.
    fn tiny_moe_v2(hidden: usize) -> DeepSeekMoeLayer {
        // Router that strongly prefers expert 2 then expert 0 for x=[1,1]:
        //   logits[0] = 1*1 + 1*1 = 2
        //   logits[1] = 1*0 + 1*0 = 0
        //   logits[2] = 1*3 + 1*3 = 6
        //   logits[3] = 1*0 + 1*1 = 1
        let router_w = vec![1.0, 1.0, 0.0, 0.0, 3.0, 3.0, 0.0, 1.0];
        let router_weight = Tensor::from_f32(&router_w, vec![4, hidden]).unwrap();

        // Expert e: SwiGLU with gate=I, up=I, down=scale*I, so for x=[a,b]
        //   silu([a,b]) * [a,b] -> down -> scale * silu([a,b]) * [a,b]
        // i.e. element-wise scale of x*silu(x). Non-zero for non-zero input.
        let mut experts = Vec::new();
        for e in 0..4 {
            let scale = (e + 1) as f32;
            let mut expert = MoeExpert::new(hidden, hidden);
            for proj in [&mut expert.gate_proj, &mut expert.up_proj] {
                let data = proj.as_f32_mut().unwrap();
                for i in 0..hidden {
                    data[i * hidden + i] = 1.0;
                }
            }
            {
                let down = expert.down_proj.as_f32_mut().unwrap();
                for i in 0..hidden {
                    down[i * hidden + i] = scale;
                }
            }
            experts.push(expert);
        }
        let cfg = DeepSeekMoeConfig {
            n_shared_experts: 0,
            first_k_dense_replace: 0,
            moe_layer_freq: 1,
            routed_scaling_factor: 1.0,
            scoring_func: ScoringFunc::Softmax,
            topk_method: TopkMethod::Greedy,
            norm_topk_prob: false,
            n_group: 1,
            topk_group: 1,
        };
        DeepSeekMoeLayer::new(
            cfg,
            hidden,
            4,
            2,
            router_weight,
            None,
            ExpertBank::Resident(experts),
            vec![],
        )
        .unwrap()
    }

    #[test]
    fn score_logits_softmax_sums_to_one() {
        let s = score_logits(&[1.0, 2.0, 3.0, 4.0], ScoringFunc::Softmax);
        let total: f32 = s.iter().sum();
        assert!((total - 1.0).abs() < 1e-5, "softmax sum {total}");
    }

    #[test]
    fn score_logits_sigmoid_independent_per_expert() {
        let s = score_logits(&[0.0, 1.0, -1.0], ScoringFunc::Sigmoid);
        assert!((s[0] - 0.5).abs() < 1e-6);
        assert!((s[1] - 0.731_058_6).abs() < 1e-5);
        assert!((s[2] - 0.268_941_4).abs() < 1e-5);
        let total: f32 = s.iter().sum();
        assert!(total > 1.0, "sigmoid scores need not sum to 1, got {total}");
    }

    #[test]
    fn greedy_topk_returns_top_indices_by_score() {
        let picks = greedy_topk(&[0.1, 0.5, 0.3, 0.9, 0.2], 3);
        assert_eq!(picks, vec![3, 1, 2]);
    }

    #[test]
    fn group_limited_topk_respects_groups() {
        // 8 experts, 4 groups of 2. Group-max scores: [g0=0.9, g1=0.2, g2=0.7, g3=0.3].
        // topk_group=2 picks g0 and g2. Top-2 within {0,1,4,5} = indices 0 (0.9) and 4 (0.7).
        let scores = [0.9, 0.1, 0.2, 0.05, 0.7, 0.4, 0.3, 0.25];
        let picks = group_limited_topk(&scores, 4, 2, 2);
        assert_eq!(picks, vec![0, 4]);
    }

    #[test]
    fn noaux_tc_topk_uses_sum_of_top_two_per_group() {
        // 8 experts, 4 groups of 2. Sum-of-top-2 per group:
        //   g0: 0.9 + 0.1 = 1.0
        //   g1: 0.2 + 0.05 = 0.25
        //   g2: 0.7 + 0.4 = 1.1
        //   g3: 0.3 + 0.25 = 0.55
        // topk_group=2 picks g2 (1.1) and g0 (1.0). Top-3 within {0,1,4,5}:
        // [0.9, 0.1, 0.7, 0.4] → indices 0, 4, 5.
        let scores = [0.9, 0.1, 0.2, 0.05, 0.7, 0.4, 0.3, 0.25];
        let picks = noaux_tc_topk(&scores, 4, 2, 3);
        assert_eq!(picks, vec![0, 4, 5]);
    }

    #[test]
    fn rejects_router_weight_shape_mismatch() {
        let cfg = DeepSeekMoeConfig::default();
        let bad_router = Tensor::zeros(vec![3, 5], DType::F32); // expects [4, 5]
        let experts: Vec<MoeExpert> = (0..4).map(|_| MoeExpert::new(5, 5)).collect();
        let err = DeepSeekMoeLayer::new(
            cfg,
            5,
            4,
            2,
            bad_router,
            None,
            ExpertBank::Resident(experts),
            vec![],
        )
        .unwrap_err();
        match err {
            ModelError::ConfigError(_) => {}
            other => panic!("expected ConfigError, got {other:?}"),
        }
    }

    #[test]
    fn forward_picks_top_two_experts_for_v2_softmax_greedy() {
        // tiny_moe_v2 builds router with logits [2, 0, 6, 1] for x=[1,1].
        // Softmax + greedy top-2 → indices {2, 0}. Weights from softmax(scores)
        // (which we only need to be > 0 — the actual numeric output depends
        // on the SwiGLU expert math, which is hard to pin by hand).
        // Verify it runs and produces a finite, non-zero vector.
        let layer = tiny_moe_v2(2);
        let backend = CpuBackend::default();
        let x = Tensor::from_f32(&[1.0_f32, 1.0], vec![2]).unwrap();
        let out = layer.forward(&x, &backend).unwrap();
        let data = out.as_f32().unwrap();
        assert!(data.iter().all(|v| v.is_finite()));
        // No shared experts, no scaling, so output is sum_e w_e * expert_e(x).
        // We at least know it's not identically zero (top-2 weights > 0,
        // expert outputs non-zero given the diagonal down_proj).
        let total: f32 = data.iter().map(|v| v.abs()).sum();
        assert!(total > 0.0);
    }

    const BHIDDEN: usize = 8;

    /// Deterministic resident DeepSeek MoE layer (4 routed experts, top-2,
    /// sigmoid+greedy V3-style routing, 2 shared experts, norm_topk_prob +
    /// routed_scaling_factor both active) so `forward` and `forward_batch`
    /// can be compared bit-for-bit — the equivalence oracle for Task 5.
    fn test_deepseek_layer_resident() -> DeepSeekMoeLayer {
        let inter = 16usize;
        let num_experts = 4usize;

        let router_w: Vec<f32> = (0..num_experts * BHIDDEN)
            .map(|i| ((i as f32) * 0.29).sin())
            .collect();
        let router_weight = Tensor::from_f32(&router_w, vec![num_experts, BHIDDEN]).unwrap();

        let experts: Vec<MoeExpert> = (0..num_experts)
            .map(|e| {
                let gate: Vec<f32> = (0..BHIDDEN * inter)
                    .map(|i| (((e * 31 + i) as f32) * 0.02).cos() * 0.1)
                    .collect();
                let up: Vec<f32> = (0..BHIDDEN * inter)
                    .map(|i| (((e * 17 + i) as f32) * 0.015).sin() * 0.1)
                    .collect();
                let down: Vec<f32> = (0..inter * BHIDDEN)
                    .map(|i| (((e * 13 + i) as f32) * 0.01).cos() * 0.1)
                    .collect();
                MoeExpert {
                    gate_proj: Tensor::from_f32(&gate, vec![BHIDDEN, inter]).unwrap(),
                    up_proj: Tensor::from_f32(&up, vec![BHIDDEN, inter]).unwrap(),
                    down_proj: Tensor::from_f32(&down, vec![inter, BHIDDEN]).unwrap(),
                    use_gelu: false,
                }
            })
            .collect();

        let shared: Vec<MoeExpert> = (0..2)
            .map(|e| {
                let gate: Vec<f32> = (0..BHIDDEN * inter)
                    .map(|i| (((e * 7 + i) as f32) * 0.03).sin() * 0.05)
                    .collect();
                let up: Vec<f32> = (0..BHIDDEN * inter)
                    .map(|i| (((e * 11 + i) as f32) * 0.025).cos() * 0.05)
                    .collect();
                let down: Vec<f32> = (0..inter * BHIDDEN)
                    .map(|i| (((e * 19 + i) as f32) * 0.018).sin() * 0.05)
                    .collect();
                MoeExpert {
                    gate_proj: Tensor::from_f32(&gate, vec![BHIDDEN, inter]).unwrap(),
                    up_proj: Tensor::from_f32(&up, vec![BHIDDEN, inter]).unwrap(),
                    down_proj: Tensor::from_f32(&down, vec![inter, BHIDDEN]).unwrap(),
                    use_gelu: false,
                }
            })
            .collect();

        let cfg = DeepSeekMoeConfig {
            n_shared_experts: 2,
            first_k_dense_replace: 0,
            moe_layer_freq: 1,
            routed_scaling_factor: 1.5,
            scoring_func: ScoringFunc::Sigmoid,
            topk_method: TopkMethod::Greedy,
            norm_topk_prob: true,
            n_group: 1,
            topk_group: 1,
        };

        DeepSeekMoeLayer::new(
            cfg,
            BHIDDEN,
            num_experts,
            2,
            router_weight,
            None,
            ExpertBank::Resident(experts),
            shared,
        )
        .unwrap()
    }

    #[test]
    fn forward_batch_equals_per_token_forward() {
        let layer = test_deepseek_layer_resident();
        let backend = CpuBackend::default();
        let h: Vec<Tensor> = (0..3)
            .map(|i| {
                Tensor::from_f32(
                    &(0..BHIDDEN)
                        .map(|j| ((i * 7 + j) as f32).sin())
                        .collect::<Vec<_>>(),
                    vec![BHIDDEN],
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

    /// Streamed cross-chunk accumulation-order proof: a budget that holds
    /// only ONE expert forces `forward_batch` to fetch the two-expert union
    /// in two separate `get_many` chunks. With top-2 over 2 routed experts,
    /// every token's two experts land in different chunks, exercising the
    /// slot-fill-then-reduce structure that keeps DeepSeek's `forward_selected`
    /// position-order reduction (deepseek_moe.rs:278-285) bit-identical.
    #[test]
    fn forward_batch_streamed_cross_chunk_equals_per_token() {
        use crate::model::streaming::{
            CacheMode, ExpertStore, StreamingConfig, WeightSource, store::test_fixture,
        };
        use std::sync::Arc;

        let (_dir, f, specs) = test_fixture();
        let backend = CpuBackend::default();

        // Fixture is hidden=4, ffn=8, 2 experts, 384 bytes each on disk.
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

        let hidden = 4usize;
        let router_w: Vec<f32> = (0..2 * hidden).map(|i| (i as f32) * 0.1).collect();
        let router_weight = Tensor::from_f32(&router_w, vec![2, hidden]).unwrap();
        let cfg = DeepSeekMoeConfig {
            n_shared_experts: 0,
            first_k_dense_replace: 0,
            moe_layer_freq: 1,
            routed_scaling_factor: 1.0,
            scoring_func: ScoringFunc::Softmax,
            topk_method: TopkMethod::Greedy,
            norm_topk_prob: false,
            n_group: 1,
            topk_group: 1,
        };
        let layer = DeepSeekMoeLayer::new(
            cfg,
            hidden,
            2,
            2,
            router_weight,
            None,
            ExpertBank::Streamed {
                store,
                layer_idx: 0,
                num_experts: specs.len(),
            },
            vec![],
        )
        .unwrap();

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

    /// H2: DeepSeek ≥3-term reduction-order oracle. The DeepSeek analog of
    /// MoE's `forward_batch_streamed_three_term_reduce_is_position_order`.
    ///
    /// `forward_batch`'s per-token reduce (`reduce_routed_slots`, in position /
    /// `topk_idx` order) is structurally independent from MoE's and, until now,
    /// was only tested top-2. A 2-term f32 sum is commutative in the bits, so a
    /// top-2 test cannot distinguish a position-order reduce from a
    /// chunk-arrival-order (or reversed) reduce. With `top_k = 3` streamed over
    /// a one-expert-per-chunk budget, each token's three experts land in three
    /// separate chunks in an ARRIVAL order (the deduped union order) that
    /// DIFFERS from that token's `topk_idx` position order — so only a
    /// position-order reduce reproduces per-token `forward` byte-for-byte.
    #[test]
    fn forward_batch_streamed_three_term_reduce_is_position_order() {
        use crate::model::streaming::{
            CacheMode, ExpertStore, StreamingConfig, WeightSource, store::test_fixture_n,
        };
        use std::sync::Arc;

        const N_EXPERTS: usize = 8;
        let hidden = 4usize;

        let (_dir, f, specs) = test_fixture_n(N_EXPERTS);
        let backend = CpuBackend::default();

        // Expert-major router weight [num_experts=8, hidden=4]: DeepSeek's
        // `select_experts` computes logits[e] = dot(x, router_row_e). For a
        // one-hot token in dim d, expert e scores `router_w[e*hidden + d]`.
        // Experts 4,5,6 get positive per-dim-ranked scores; all others score
        // -1 so the top-3 is unambiguously {4,5,6} in a per-token-specific
        // ORDER. Softmax + greedy preserves the logit ranking, so the top-3
        // order equals the logit order.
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

        let make_cfg = || DeepSeekMoeConfig {
            n_shared_experts: 0,
            first_k_dense_replace: 0,
            moe_layer_freq: 1,
            routed_scaling_factor: 1.0,
            scoring_func: ScoringFunc::Softmax,
            topk_method: TopkMethod::Greedy,
            norm_topk_prob: false,
            n_group: 1,
            topk_group: 1,
        };

        // One-hot tokens A/B/C in dims 0/1/2.
        let h: Vec<Tensor> = (0..3)
            .map(|d| {
                let mut v = vec![0f32; hidden];
                v[d] = 1.0;
                Tensor::from_f32(&v, vec![hidden]).unwrap()
            })
            .collect();

        // Self-guard: the fixture must actually deliver the intended distinct
        // 3-expert position orders (so the ≥3-term reduce is genuinely
        // order-sensitive). Route through the layer's own `select_experts`.
        let guard_layer = DeepSeekMoeLayer::new(
            make_cfg(),
            hidden,
            N_EXPERTS,
            3,
            Tensor::from_f32(&router_w, vec![N_EXPERTS, hidden]).unwrap(),
            None,
            ExpertBank::Resident((0..N_EXPERTS).map(|_| MoeExpert::new(hidden, 8)).collect()),
            vec![],
        )
        .unwrap();
        let orders: Vec<Vec<usize>> = h
            .iter()
            .map(|x| guard_layer.select_experts(x.as_f32().unwrap()).unwrap().0)
            .collect();
        assert_eq!(orders[0], vec![6, 5, 4], "token A position order");
        assert_eq!(orders[1], vec![4, 5, 6], "token B position order");
        assert_eq!(orders[2], vec![5, 6, 4], "token C position order");
        // The deduped union (in token order A,B,C) is [6,5,4]; with one expert
        // per chunk the arrival order is 6,5,4. Tokens B and C route to the
        // same SET but in a DIFFERENT order than that arrival order — the exact
        // property a chunk-order (or reversed) reduce would get wrong.
        assert_ne!(
            orders[1],
            vec![6, 5, 4],
            "B order must differ from union/arrival order"
        );
        assert_ne!(
            orders[2],
            vec![6, 5, 4],
            "C order must differ from union/arrival order"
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

        let layer = DeepSeekMoeLayer::new(
            make_cfg(),
            hidden,
            N_EXPERTS,
            3,
            Tensor::from_f32(&router_w, vec![N_EXPERTS, hidden]).unwrap(),
            None,
            ExpertBank::Streamed {
                store,
                layer_idx: 0,
                num_experts: specs.len(),
            },
            vec![],
        )
        .unwrap();

        let refs: Vec<&Tensor> = h.iter().collect();
        let per_token: Vec<Tensor> = h
            .iter()
            .map(|x| layer.forward(x, &backend).unwrap())
            .collect();
        let batched = layer.forward_batch(&refs, &backend).unwrap();

        assert_eq!(batched.len(), 3);
        for (t, (b, p)) in batched.iter().zip(per_token.iter()).enumerate() {
            // Byte-identical: only a position-order reduce (matching
            // `forward_selected`) achieves this for a 3-term sum spread across
            // 3 chunks. A chunk-order or reversed reduce diverges in the f32
            // low bits.
            assert_eq!(
                b.data(),
                p.data(),
                "token {t}: streamed DeepSeek batched must equal per-token exactly \
                 (3-term position-order reduce)"
            );
        }
    }

    #[test]
    fn forward_norm_topk_prob_redistributes_weights_to_sum_one_then_scales() {
        // V3-style routing config: norm_topk_prob=true + routed_scaling_factor=2.5.
        // After normalisation top-k weights sum to 1; then scaling multiplies
        // each by 2.5 so they sum to 2.5. Verify the forward path actually
        // applies the scale: build a layer where every expert returns the
        // same vector and shared experts are absent — output magnitude must
        // scale linearly with `routed_scaling_factor`.
        let mut layer = tiny_moe_v2(2);
        layer.config.norm_topk_prob = true;
        layer.config.routed_scaling_factor = 1.0;
        let backend = CpuBackend::default();
        let x = Tensor::from_f32(&[1.0_f32, 1.0], vec![2]).unwrap();
        let out_1 = layer.forward(&x, &backend).unwrap();

        layer.config.routed_scaling_factor = 2.5;
        let out_25 = layer.forward(&x, &backend).unwrap();

        let d1 = out_1.as_f32().unwrap();
        let d25 = out_25.as_f32().unwrap();
        for (a, b) in d1.iter().zip(d25.iter()) {
            // d25 should be ~2.5 * d1 (allow small fp tolerance)
            if a.abs() > 1e-6 {
                let ratio = b / a;
                assert!(
                    (ratio - 2.5).abs() < 1e-3,
                    "scaling not applied: ratio={ratio}"
                );
            }
        }
    }

    /// M2: RESIDENT ground-truth oracle for DeepSeek's STREAMED
    /// `forward_batch` materialization.
    ///
    /// The existing `forward_batch_streamed_cross_chunk_equals_per_token`
    /// compares streamed-batched against streamed-per-token through the SAME
    /// store — so any requant/materialization quirk cancels on both sides and
    /// is never checked against ground truth. This test instead compares
    /// DeepSeek `forward_batch` on a STREAMED routed bank against the identical
    /// layer built RESIDENT, where the resident `MoeExpert`s are constructed
    /// from the SAME fixture bytes the streamed store serves (`test_fixture` is
    /// F32 with requant off, so the streamed store's `materialize_owned` copy is
    /// byte-identical to the resident tensors). A production DeepSeek streamed
    /// model takes the batched branch, so this gives that batched
    /// materialization a real ground-truth check: if streamed materialization
    /// ever returned wrong bytes, streamed `forward_batch` would diverge from
    /// the resident result.
    ///
    /// `budget = 400` B (< 2 experts) forces the streamed union to fetch in
    /// separate `get_many` chunks, exercising the cross-chunk materialize path.
    #[test]
    fn forward_batch_streamed_equals_resident_ground_truth() {
        use crate::model::streaming::{
            CacheMode, ExpertStore, StreamingConfig, WeightSource, store::test_fixture,
        };
        use std::sync::Arc;

        let (_dir, f, specs) = test_fixture();
        let backend = CpuBackend::default();
        let hidden = 4usize;

        // Resident experts built from the fixture's raw (F32) bytes — the exact
        // bytes the streamed store's `materialize_owned` will copy out, so the
        // two banks are ground-truth-identical unless materialization corrupts
        // them.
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
            })
            .collect();

        let store = Arc::new(ExpertStore::new(
            Arc::new(WeightSource::Gguf(Arc::clone(&f))),
            StreamingConfig {
                enabled: true,
                cache: CacheMode::Lru,
                budget_bytes: Some(400), // < 2 experts ⇒ chunked union fetch
                ..Default::default()
            },
        ));
        store.register_layer(0, specs.clone());

        let router_w: Vec<f32> = (0..2 * hidden).map(|i| (i as f32) * 0.1).collect();
        let make_cfg = || DeepSeekMoeConfig {
            n_shared_experts: 0,
            first_k_dense_replace: 0,
            moe_layer_freq: 1,
            routed_scaling_factor: 1.0,
            scoring_func: ScoringFunc::Softmax,
            topk_method: TopkMethod::Greedy,
            norm_topk_prob: false,
            n_group: 1,
            topk_group: 1,
        };
        let make_layer = |bank: ExpertBank| {
            DeepSeekMoeLayer::new(
                make_cfg(),
                hidden,
                2,
                2,
                Tensor::from_f32(&router_w, vec![2, hidden]).unwrap(),
                None,
                bank,
                vec![],
            )
            .unwrap()
        };

        let layer_resident = make_layer(ExpertBank::Resident(resident));
        let layer_streamed = make_layer(ExpertBank::Streamed {
            store,
            layer_idx: 0,
            num_experts: specs.len(),
        });

        let h: Vec<Tensor> = [
            [0.5f32, -1.0, 2.0, 0.25],
            [1.5, 0.5, -0.5, 2.0],
            [-2.0, 1.0, 0.75, -0.5],
        ]
        .iter()
        .map(|v| Tensor::from_f32(v, vec![4]).unwrap())
        .collect();
        let refs: Vec<&Tensor> = h.iter().collect();

        let out_resident = layer_resident.forward_batch(&refs, &backend).unwrap();
        let out_streamed = layer_streamed.forward_batch(&refs, &backend).unwrap();

        assert_eq!(out_resident.len(), 3);
        assert_eq!(out_streamed.len(), 3);
        for (t, (r, s)) in out_resident.iter().zip(out_streamed.iter()).enumerate() {
            // Ground truth: streamed batched materialization must reproduce the
            // resident result byte-for-byte.
            assert_eq!(
                r.data(),
                s.data(),
                "token {t}: streamed forward_batch must equal resident ground truth exactly"
            );
        }
    }
}
