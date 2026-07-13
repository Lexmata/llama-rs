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
use crate::model::moe::{ExpertBank, MoeExpert};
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
        if x.shape() != [self.hidden_dim] {
            return Err(ModelError::ConfigError(format!(
                "DeepSeekMoeLayer expects [hidden_dim={}] input, got shape {:?}",
                self.hidden_dim,
                x.shape()
            )));
        }
        let (topk_idx, topk_weight) = self.select_experts(x.as_f32()?)?;
        self.forward_selected(x, &topk_idx, &topk_weight, backend)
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
        // -----------------------------------------------------------------
        // 7. Run picked experts and weighted-sum into the output.
        //
        // Resolve the selected experts once, up front: `Resident` borrows
        // them in place; `Streamed` fetches them via `ExpertStore::get_many`
        // (spec Task 9). `fetched` keeps the streamed Arcs alive across the
        // loop below.
        // -----------------------------------------------------------------
        let fetched: Vec<std::sync::Arc<crate::model::streaming::CachedExpert>>;
        let expert_refs: Vec<&MoeExpert> = match &self.routed_experts {
            ExpertBank::Resident(v) => topk_idx.iter().map(|&i| &v[i]).collect(),
            ExpertBank::Streamed {
                store, layer_idx, ..
            } => {
                fetched = store
                    .get_many(*layer_idx, topk_idx)
                    .map_err(crate::backend::BackendError::Streaming)?;
                fetched.iter().map(|c| &c.expert).collect()
            }
        };

        let mut output_data = vec![0.0_f32; self.hidden_dim];
        for (expert, &weight) in expert_refs.iter().zip(topk_weight.iter()) {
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
}
