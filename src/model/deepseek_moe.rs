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
use crate::tensor::{DType, Tensor};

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
    /// V4 hash-routing table `[top_k, vocab]` I32 (`ffn_gate_tid2eid`).
    /// `Some` on the first `n_hash_layers` layers: expert indices come
    /// straight from the current token id instead of top-k selection, and
    /// no routing bias is used. `None` everywhere else (including every
    /// non-V4 model).
    pub tid2eid: Option<Tensor>,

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
        hash_routing: Option<Tensor>,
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
        // Hash-routed (V4) layers carry no routing bias by design: the
        // reference `Gate` sets `bias = None` when `hash` and selects via
        // the tid2eid table instead.
        if let Some(ref table) = hash_routing {
            if table.dtype() != DType::I32 {
                return Err(ModelError::TensorDTypeMismatch {
                    name: "ffn_gate_tid2eid.weight".into(),
                    expected: DType::I32,
                    got: table.dtype(),
                });
            }
            if table.shape().len() != 2 || table.shape()[0] != top_k || table.shape()[1] == 0 {
                return Err(ModelError::ConfigError(format!(
                    "hash-routing table shape {:?} != [top_k={top_k}, vocab > 0]",
                    table.shape()
                )));
            }
            let vocab = table.shape()[1];
            let expected = top_k.checked_mul(vocab).ok_or_else(|| {
                ModelError::ConfigError(format!(
                    "hash-routing table dims overflow: top_k {top_k} * vocab {vocab}"
                ))
            })?;
            if table.numel() != expected {
                return Err(ModelError::ConfigError(format!(
                    "hash-routing table numel {} != top_k {top_k} * vocab {}",
                    table.numel(),
                    table.shape()[1]
                )));
            }
        }
        if config.topk_method == TopkMethod::NoauxTc
            && expert_routing_bias.is_none()
            && hash_routing.is_none()
        {
            return Err(ModelError::ConfigError(
                "noaux_tc routing requires expert_routing_bias (or hash-routing table)".into(),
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
            tid2eid: hash_routing,
            routed_experts,
            shared_experts,
        })
    }

    /// Forward over a single token.
    ///
    /// `x` is `[hidden_dim]`. Returns `[hidden_dim]`. Hash-routed layers
    /// (V4) reject this entry point: they need the token id, so callers
    /// must use [`Self::forward_with_token`].
    ///
    /// Entry-point matrix (deliberate, not duplication): three orthogonal
    /// axes — token id (`_with_token`, V4 hash layers), speculative heat
    /// exclusion (`_speculative`, MTP draft path), batching (`forward_batch*`) —
    /// and every combination has a caller except the reserved corners:
    /// `forward` (V2/V3 main + CUDA GPU + `select_experts` callers),
    /// `forward_with_token` (V4 model), `forward_speculative` (MTP draft
    /// via `forward_deepseek_layer`), `forward_batch` (`layers.rs` batch
    /// path). `forward_speculative_with_token` and
    /// `forward_batch_with_tokens` are test-only until a hash-routed
    /// speculative/batch driver needs them; collapsing the matrix into
    /// one options-struct call would churn all of those live callers for
    /// no behavior gain.
    pub fn forward(&self, x: &Tensor, backend: &dyn Backend) -> ModelResult<Tensor> {
        self.forward_inner(x, None, backend, false)
    }

    /// Forward over a single token with an explicit token id, for
    /// hash-routed layers. `None` behaves exactly like [`Self::forward`].
    pub fn forward_with_token(
        &self,
        x: &Tensor,
        token_id: Option<u32>,
        backend: &dyn Backend,
    ) -> ModelResult<Tensor> {
        self.forward_inner(x, token_id, backend, false)
    }

    /// Like [`Self::forward`], but a streamed expert fetch does NOT accumulate
    /// routing heat (phase 7: MTP-aware heat exclusion). Used by the MTP draft
    /// block via `forward_deepseek_layer`.
    pub fn forward_speculative(&self, x: &Tensor, backend: &dyn Backend) -> ModelResult<Tensor> {
        self.forward_inner(x, None, backend, true)
    }

    /// Token-aware [`Self::forward_speculative`], for hash-routed layers in
    /// the draft path. `None` behaves exactly like [`Self::forward_speculative`].
    pub fn forward_speculative_with_token(
        &self,
        x: &Tensor,
        token_id: Option<u32>,
        backend: &dyn Backend,
    ) -> ModelResult<Tensor> {
        self.forward_inner(x, token_id, backend, true)
    }

    fn forward_inner(
        &self,
        x: &Tensor,
        token_id: Option<u32>,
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
        let (topk_idx, topk_weight) = self.select_experts_inner(x.as_f32()?, token_id)?;
        self.forward_selected_inner(x, &topk_idx, &topk_weight, backend, speculative)
    }

    /// Routing decision only (steps 1–6 of the reference flow): returns the
    /// selected expert indices and their final weights. Split out so the GPU
    /// path can make the (tiny) routing decision on CPU while running the
    /// expert matmuls on device.
    ///
    /// Token-id contract (mirrors the reference `Gate`, which always
    /// receives `input_ids`): a `Some` id on a non-hash layer is ignored;
    /// a `None` id on a hash layer errors. Callers may therefore thread ids
    /// uniformly without branching per layer.
    pub fn select_experts(&self, h: &[f32]) -> ModelResult<(Vec<usize>, Vec<f32>)> {
        self.select_experts_inner(h, None)
    }

    /// Routing decision with an explicit token id. Required when this layer
    /// carries a hash-routing table; otherwise identical to
    /// [`Self::select_experts`] (the id is ignored).
    pub fn select_experts_with_token(
        &self,
        h: &[f32],
        token_id: u32,
    ) -> ModelResult<(Vec<usize>, Vec<f32>)> {
        self.select_experts_inner(h, Some(token_id))
    }

    fn select_experts_inner(
        &self,
        h: &[f32],
        token_id: Option<u32>,
    ) -> ModelResult<(Vec<usize>, Vec<f32>)> {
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
        // 2. Scores = scoring_func(logits) — softmax for V2, sigmoid for V3/K2,
        // sqrtsoftplus for V4. For non-softmax scorers, scores are
        // independent per expert (not a probability distribution);
        // selection is still by score magnitude.
        // -----------------------------------------------------------------
        let scores = score_logits(&logits, self.config.scoring_func);

        // -----------------------------------------------------------------
        // 3. Hash routing (V4 first layers): indices come from the tid2eid
        // table, no bias, no top-k. Reference: `indices =
        // self.tid2eid[input_ids]`.
        // -----------------------------------------------------------------
        if let Some(ref table) = self.tid2eid {
            let id = token_id.ok_or_else(|| {
                ModelError::ConfigError(
                    "hash-routed MoE layer requires a token id; \
                     use select_experts_with_token"
                        .into(),
                )
            })?;
            // GGUF stores the torch [vocab, top_k] table with dims reversed
            // ([top_k, vocab]) but bytes preserved, so token t's row is the
            // contiguous run data[t * top_k .. (t+1) * top_k] — the same
            // layout the checkpoint's tid2eid table uses. NOT `k * vocab + t`.
            let vocab = table.shape()[1];
            if (id as usize) >= vocab {
                return Err(ModelError::ConfigError(format!(
                    "token id {id} out of bounds for hash-routing table (vocab {vocab})"
                )));
            }
            let raw = table
                .as_i32()
                .map_err(|_| ModelError::ConfigError("hash-routing table must be I32".into()))?;
            let base = (id as usize).checked_mul(self.top_k).ok_or_else(|| {
                ModelError::ConfigError("hash-routing table offset overflow".into())
            })?;
            let end = base.checked_add(self.top_k).ok_or_else(|| {
                ModelError::ConfigError("hash-routing table offset overflow".into())
            })?;
            if end > raw.len() {
                return Err(ModelError::ConfigError(format!(
                    "hash-routing table too short for token {id} (need {end} entries, have {})",
                    raw.len()
                )));
            }
            let mut topk_idx = Vec::with_capacity(self.top_k);
            for k in 0..self.top_k {
                let e = raw[base + k];
                if e < 0 || (e as usize) >= self.num_routed_experts {
                    return Err(ModelError::ConfigError(format!(
                        "hash-routing table maps token {id} to invalid expert {e}"
                    )));
                }
                topk_idx.push(e as usize);
            }
            let weights = self.gather_weights(&scores, &topk_idx)?;
            return Ok((topk_idx, weights));
        }

        // -----------------------------------------------------------------
        // 3b. Apply V3 noaux_tc routing bias to selection scores (NOT to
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

        Ok((topk_idx.clone(), self.gather_weights(&scores, &topk_idx)?))
    }

    // -----------------------------------------------------------------
    // 5+6. Look up the *original* (un-biased, or hash-table-selected)
    // score at each chosen index; those become the routing weights.
    // Reference: `topk_weight = scores[gather(topk_idx)]` semantics — the
    // bias / table only picks, never weights.
    //
    // norm_topk_prob (V3/V4) OR routed_scaling_factor (V2): exactly one.
    // Reference logic: `if top_k > 1 and norm_topk_prob: normalize ;
    // else: multiply by routed_scaling_factor`. V3/V4 normalise and then
    // also multiply by routed_scaling_factor (this is the post-V2
    // behaviour). Match that exactly:
    // -----------------------------------------------------------------
    fn gather_weights(&self, scores: &[f32], topk_idx: &[usize]) -> ModelResult<Vec<f32>> {
        let mut topk_weight: Vec<f32> = topk_idx.iter().map(|&i| scores[i]).collect();
        if self.top_k > 1 && self.config.norm_topk_prob {
            let denom: f32 = topk_weight.iter().sum::<f32>() + 1e-20;
            for w in &mut topk_weight {
                *w /= denom;
            }
            // V3/V4 also scale after normalising. V2 falls into the `else`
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
        Ok(topk_weight)
    }

    /// Run the already-selected experts (plus shared experts) and weighted-sum.
    pub fn forward_selected(
        &self,
        x: &Tensor,
        topk_idx: &[usize],
        topk_weight: &[f32],
        backend: &dyn Backend,
    ) -> ModelResult<Tensor> {
        self.forward_selected_inner(x, topk_idx, topk_weight, backend, false)
    }

    /// `forward_selected` with a `speculative` flag: when `true`, a streamed
    /// expert fetch warms the cache without accumulating routing heat (phase
    /// 7). `false` is the ordinary committed path (unchanged behavior).
    fn forward_selected_inner(
        &self,
        x: &Tensor,
        topk_idx: &[usize],
        topk_weight: &[f32],
        backend: &dyn Backend,
        speculative: bool,
    ) -> ModelResult<Tensor> {
        // -----------------------------------------------------------------
        // 7. Run picked experts and weighted-sum into the output.
        // -----------------------------------------------------------------
        // Experts run in parallel; for the streamed bank their compute
        // overlaps the fetch (`ExpertBank::forward_routed`). Outputs come
        // back in selection order and are reduced in that order below.
        let expert_outputs = self
            .routed_experts
            .forward_routed(topk_idx, x, backend, speculative)
            .map_err(ModelError::Backend)?;

        let mut output_data = vec![0.0_f32; self.hidden_dim];
        for (expert_data, &weight) in expert_outputs.iter().zip(topk_weight.iter()) {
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
        self.forward_batch_inner(hidden_states, None, backend)
    }

    /// Batched forward with explicit token ids, for hash-routed layers.
    /// `token_ids` must be `Some` with one id per state when this layer
    /// carries a hash-routing table, `None` otherwise.
    ///
    /// Only exercised by tests: the V4 model drives tokens one at a time
    /// through `forward_with_token`, so no batch driver needs this yet.
    /// Make it `pub` and remove the allow when one does.
    #[allow(dead_code)]
    pub(crate) fn forward_batch_with_tokens(
        &self,
        hidden_states: &[&Tensor],
        token_ids: Option<&[u32]>,
        backend: &dyn Backend,
    ) -> ModelResult<Vec<Tensor>> {
        self.forward_batch_inner(hidden_states, token_ids, backend)
    }

    fn forward_batch_inner(
        &self,
        hidden_states: &[&Tensor],
        token_ids: Option<&[u32]>,
        backend: &dyn Backend,
    ) -> ModelResult<Vec<Tensor>> {
        let n = hidden_states.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        if let Some(ids) = token_ids
            && ids.len() != n
        {
            return Err(ModelError::ConfigError(format!(
                "token id count {} != hidden state count {n}",
                ids.len()
            )));
        }

        // Route every token via the identical per-token routing decision.
        let mut topk_idx: Vec<Vec<usize>> = Vec::with_capacity(n);
        let mut topk_weight: Vec<Vec<f32>> = Vec::with_capacity(n);
        for (i, &x) in hidden_states.iter().enumerate() {
            if x.shape() != [self.hidden_dim] {
                return Err(ModelError::ConfigError(format!(
                    "DeepSeekMoeLayer expects [hidden_dim={}] input, got shape {:?}",
                    self.hidden_dim,
                    x.shape()
                )));
            }
            let token = token_ids.map(|ids| ids[i]);
            let (idx, weight) = self.select_experts_inner(x.as_f32()?, token)?;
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

/// PyTorch switches `softplus` to its linear tail at `beta*x > 20`;
/// mirror that cutoff so large logits cannot overflow `exp`.
const SOFTPLUS_LINEAR_THRESHOLD: f32 = 20.0;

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
        // DeepSeek V4 (`F.softplus(scores).sqrt()` in the reference
        // `inference/model.py`). Stable form: softplus(x) == x for large x
        // (PyTorch switches at beta*x > 20), avoiding `exp` overflow.
        ScoringFunc::SqrtSoftplus => logits
            .iter()
            .map(|&l| {
                let softplus = if l > SOFTPLUS_LINEAR_THRESHOLD {
                    l
                } else {
                    (1.0 + l.exp()).ln()
                };
                softplus.sqrt()
            })
            .collect(),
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

    /// DeepSeek V4 routing (`F.softplus(scores).sqrt()` in the reference
    /// `inference/model.py`): sqrt(ln2) at zero, asymptotically sqrt(x) for
    /// large x, and no overflow for very large logits.
    #[test]
    fn score_logits_sqrtsoftplus_matches_reference() {
        let s = score_logits(&[0.0, 1.0, -1.0], ScoringFunc::SqrtSoftplus);
        assert!((s[0] - 2f32.ln().sqrt()).abs() < 1e-6, "got {}", s[0]);
        assert!((s[1] - (1.0f32.exp() + 1.0).ln().sqrt()).abs() < 1e-6);
        assert!((s[2] - (1.0f32.exp().recip() + 1.0).ln().sqrt()).abs() < 1e-6);
        // Large-logit stability: naive exp would overflow to inf.
        let big = score_logits(&[100.0], ScoringFunc::SqrtSoftplus);
        assert!((big[0] - 10.0).abs() < 1e-4, "got {}", big[0]);
        // The linear-tail cutoff is exactly PyTorch's `beta*x > 20`: both
        // sides agree at the boundary, and large negatives stay tiny but
        // finite (exp underflows to 0, ln(1) = 0, never NaN).
        for l in [19.9f32, 20.0, 20.1] {
            let got = score_logits(&[l], ScoringFunc::SqrtSoftplus)[0];
            let want = ((1.0 + l.exp()).ln().sqrt()).min(l.sqrt());
            assert!((got - want).abs() < 1e-5, "l={l}: got {got}, want {want}");
        }
        let neg = score_logits(&[-100.0], ScoringFunc::SqrtSoftplus)[0];
        assert!(neg.is_finite() && neg >= 0.0, "got {neg}");
    }

    /// V4 hash routing: indices come from the tid2eid table (not top-k),
    /// weights are renormalized sqrtsoftplus scores at those indices times
    /// the route scale. The table here maps token 3 -> experts [1, 3].
    #[test]
    fn hash_routing_selects_from_table_not_topk() {
        use crate::tensor::DType;
        use crate::tensor::Tensor;

        let hidden = 4usize;
        let n_exp = 4usize;
        let top_k = 2usize;
        let vocab = 8usize;
        // Router: expert e scores 1+e on x = [1,0,0,0], so plain top-2
        // would pick [3, 2] — the table ([1, 3]) must override that.
        let mut router = vec![0.0f32; n_exp * hidden];
        for e in 0..n_exp {
            router[e * hidden] = 1.0 + e as f32;
        }
        // tid2eid [top_k, vocab] in GGUF dim order but torch [vocab,
        // top_k] byte order: token t's row is data[t * top_k ..]. Token 3
        // -> [1, 3]. (A row-major [top_k, vocab] reading would be the
        // transpose.)
        let mut table = vec![0i32; top_k * vocab];
        table[3 * top_k] = 1;
        table[3 * top_k + 1] = 3;
        let table_bytes: Vec<u8> = table.iter().flat_map(|&v| v.to_le_bytes()).collect();
        let tid2eid = Tensor::new(table_bytes, vec![top_k, vocab], DType::I32).unwrap();

        let cfg = DeepSeekMoeConfig {
            n_shared_experts: 0,
            first_k_dense_replace: 0,
            moe_layer_freq: 1,
            routed_scaling_factor: 1.5,
            scoring_func: ScoringFunc::SqrtSoftplus,
            topk_method: TopkMethod::NoauxTc,
            norm_topk_prob: true,
            n_group: 1,
            topk_group: 1,
        };
        let experts = (0..n_exp).map(|_| MoeExpert::new(hidden, hidden)).collect();
        // NoauxTc without a bias is legal exactly when hash-routed.
        let layer = DeepSeekMoeLayer::new(
            cfg,
            hidden,
            n_exp,
            top_k,
            Tensor::from_f32(&router, vec![n_exp, hidden]).unwrap(),
            None,
            Some(tid2eid),
            ExpertBank::Resident(experts),
            vec![],
        )
        .unwrap();

        let x = [1.0f32, 0.0, 0.0, 0.0];
        let (idx, w) = layer.select_experts_with_token(&x, 3).unwrap();
        assert_eq!(idx, vec![1, 3]);
        // Hand-computed: logits = router rows . x = [1,2,3,4].
        let logits = [1.0f32, 2.0, 3.0, 4.0];
        let sp = |l: f32| if l > 20.0 { l } else { (1.0 + l.exp()).ln() };
        let s: Vec<f32> = logits.iter().map(|&l| sp(l).sqrt()).collect();
        let denom = s[1] + s[3];
        assert!((w[0] - s[1] / denom * 1.5).abs() < 1e-5, "got {}", w[0]);
        assert!((w[1] - s[3] / denom * 1.5).abs() < 1e-5, "got {}", w[1]);

        // Without a token id the hash layer must refuse, not guess.
        assert!(layer.select_experts(&x).is_err());
        // Out-of-vocab token ids are rejected, not wrapped.
        assert!(layer.select_experts_with_token(&x, 8).is_err());
        assert!(layer.select_experts_with_token(&x, 999).is_err());
    }

    /// NoauxTc without bias AND without a hash table is still rejected.
    #[test]
    fn noaux_tc_without_bias_or_table_still_rejected() {
        use crate::tensor::Tensor;

        let cfg = DeepSeekMoeConfig {
            topk_method: TopkMethod::NoauxTc,
            ..DeepSeekMoeConfig::default()
        };
        let experts = (0..4).map(|_| MoeExpert::new(4, 4)).collect();
        let err = DeepSeekMoeLayer::new(
            cfg,
            4,
            4,
            2,
            Tensor::from_f32(&[0.0; 16], vec![4, 4]).unwrap(),
            None,
            None,
            ExpertBank::Resident(experts),
            vec![],
        )
        .unwrap_err();
        assert!(err.to_string().contains("expert_routing_bias"));
    }

    /// The batched hash-routed path is bit-identical to per-token forward,
    /// and a token-count/row-count mismatch is rejected.
    #[test]
    fn hash_routing_batch_matches_per_token_forward() {
        use crate::backend::cpu::CpuBackend;
        use crate::tensor::DType;
        use crate::tensor::Tensor;

        let hidden = 4usize;
        let n_exp = 4usize;
        let top_k = 2usize;
        let vocab = 8usize;
        let mut router = vec![0.0f32; n_exp * hidden];
        for e in 0..n_exp {
            router[e * hidden] = 1.0 + e as f32;
        }
        // Token 3 -> [1, 3]; token 5 -> [2, 0]. Torch [vocab, top_k]
        // byte order: token t's row starts at t * top_k.
        let mut table = vec![0i32; top_k * vocab];
        table[3 * top_k] = 1;
        table[3 * top_k + 1] = 3;
        table[5 * top_k] = 2;
        table[5 * top_k + 1] = 0;
        let table_bytes: Vec<u8> = table.iter().flat_map(|&v| v.to_le_bytes()).collect();
        let tid2eid = Tensor::new(table_bytes, vec![top_k, vocab], DType::I32).unwrap();

        let cfg = DeepSeekMoeConfig {
            n_shared_experts: 1,
            first_k_dense_replace: 0,
            moe_layer_freq: 1,
            routed_scaling_factor: 1.5,
            scoring_func: ScoringFunc::SqrtSoftplus,
            topk_method: TopkMethod::NoauxTc,
            norm_topk_prob: true,
            n_group: 1,
            topk_group: 1,
        };
        // Identity experts so outputs are nonzero (a zero-expert layer
        // would make the batch-vs-solo comparison vacuous).
        let identity = || {
            let mut e = MoeExpert::new(hidden, hidden);
            let eye: Vec<f32> = (0..hidden * hidden)
                .map(|i| f32::from(i / hidden == i % hidden))
                .collect();
            e.gate_proj = Tensor::from_f32(&eye, vec![hidden, hidden]).unwrap();
            e.up_proj = Tensor::from_f32(&eye, vec![hidden, hidden]).unwrap();
            e.down_proj = Tensor::from_f32(&eye, vec![hidden, hidden]).unwrap();
            e
        };
        let experts = (0..n_exp).map(|_| identity()).collect();
        let shared = vec![identity()];
        let layer = DeepSeekMoeLayer::new(
            cfg,
            hidden,
            n_exp,
            top_k,
            Tensor::from_f32(&router, vec![n_exp, hidden]).unwrap(),
            None,
            Some(tid2eid),
            ExpertBank::Resident(experts),
            shared,
        )
        .unwrap();

        let backend = CpuBackend::default();
        let x1 = Tensor::from_f32(&[1.0, 0.0, 0.0, 0.0], vec![hidden]).unwrap();
        let x2 = Tensor::from_f32(&[0.0, 1.0, 0.0, 0.0], vec![hidden]).unwrap();
        let solo1 = layer.forward_with_token(&x1, Some(3), &backend).unwrap();
        let solo2 = layer.forward_with_token(&x2, Some(5), &backend).unwrap();
        let batched = layer
            .forward_batch_with_tokens(&[&x1, &x2], Some(&[3, 5]), &backend)
            .unwrap();
        assert_eq!(batched.len(), 2);
        for (b, s) in batched
            .iter()
            .zip([solo1.as_f32().unwrap(), solo2.as_f32().unwrap()])
        {
            assert_eq!(b.as_f32().unwrap(), s);
        }
        // Mismatched id count is rejected, not truncated.
        assert!(
            layer
                .forward_batch_with_tokens(&[&x1, &x2], Some(&[3]), &backend)
                .is_err()
        );
    }

    /// Forward-time hash failures are loud: wrong-dtype table, negative
    /// expert id, and out-of-range expert id all error (never route).
    #[test]
    fn hash_routing_forward_failures_are_loud() {
        use crate::tensor::DType;
        use crate::tensor::Tensor;

        let hidden = 4usize;
        let n_exp = 4usize;
        let top_k = 2usize;
        let vocab = 8usize;
        let router = Tensor::from_f32(&[1.0; 16], vec![n_exp, hidden]).unwrap();
        let make_cfg = || DeepSeekMoeConfig {
            scoring_func: ScoringFunc::SqrtSoftplus,
            topk_method: TopkMethod::NoauxTc,
            norm_topk_prob: true,
            n_group: 1,
            topk_group: 1,
            ..DeepSeekMoeConfig::default()
        };
        let build = |table: Tensor| {
            DeepSeekMoeLayer::new(
                make_cfg(),
                hidden,
                n_exp,
                top_k,
                router.clone(),
                None,
                Some(table),
                ExpertBank::Resident((0..n_exp).map(|_| MoeExpert::new(hidden, hidden)).collect()),
                vec![],
            )
            .unwrap()
        };
        let x = [1.0f32, 0.0, 0.0, 0.0];

        // F32-typed table passes build shape checks but must fail at
        // routing time with the dtype named.
        let f32_table = Tensor::from_f32(&[0.0; 16], vec![top_k, vocab]).unwrap();
        // (Bypasses the new() dtype gate on purpose: F32 [2,8] must still
        // fail loudly if it ever reaches routing, e.g. via a mutated layer.)
        let mut sneaky = build(
            Tensor::new(vec![0u8; top_k * vocab * 4], vec![top_k, vocab], DType::I32).unwrap(),
        );
        sneaky.tid2eid = Some(f32_table);
        let err = sneaky.select_experts_with_token(&x, 3).unwrap_err();
        assert!(err.to_string().contains("I32"), "got: {err}");

        // Negative expert id.
        let mut neg = vec![0i32; top_k * vocab];
        neg[3 * top_k] = -1;
        let neg_bytes: Vec<u8> = neg.iter().flat_map(|&v| v.to_le_bytes()).collect();
        let neg_layer = build(Tensor::new(neg_bytes, vec![top_k, vocab], DType::I32).unwrap());
        let err = neg_layer.select_experts_with_token(&x, 3).unwrap_err();
        assert!(err.to_string().contains("invalid expert"), "got: {err}");

        // Expert id past the end.
        let mut big = vec![0i32; top_k * vocab];
        big[3 * top_k] = 99;
        let big_bytes: Vec<u8> = big.iter().flat_map(|&v| v.to_le_bytes()).collect();
        let big_layer = build(Tensor::new(big_bytes, vec![top_k, vocab], DType::I32).unwrap());
        let err = big_layer.select_experts_with_token(&x, 3).unwrap_err();
        assert!(err.to_string().contains("invalid expert"), "got: {err}");
    }

    /// A hash table whose leading dim is not top_k is rejected at build.
    #[test]
    fn hash_table_with_wrong_topk_dim_rejected() {
        use crate::tensor::DType;
        use crate::tensor::Tensor;

        let bad = Tensor::new(vec![0u8; 3 * 8 * 4], vec![3, 8], DType::I32).unwrap();
        let experts = (0..4).map(|_| MoeExpert::new(4, 4)).collect();
        let err = DeepSeekMoeLayer::new(
            DeepSeekMoeConfig::default(),
            4,
            4,
            2,
            Tensor::from_f32(&[0.0; 16], vec![4, 4]).unwrap(),
            None,
            Some(bad),
            ExpertBank::Resident(experts),
            vec![],
        )
        .unwrap_err();
        assert!(err.to_string().contains("top_k"));
    }

    /// Shared fixture for the hash forward-path tests below: 4 experts,
    /// hidden=4, top-2, vocab=8, token 3 -> [1, 3], identity experts so
    /// forward outputs are nonzero. Same table layout as
    /// `hash_routing_selects_from_table_not_topk` /
    /// `hash_routing_batch_matches_per_token_forward` (torch [vocab, top_k]
    /// byte order: token t's row starts at `t * top_k`).
    fn tiny_hash_layer_for_forward() -> DeepSeekMoeLayer {
        use crate::tensor::Tensor;

        let hidden = 4usize;
        let n_exp = 4usize;
        let top_k = 2usize;
        let vocab = 8usize;
        let mut router = vec![0.0f32; n_exp * hidden];
        for e in 0..n_exp {
            router[e * hidden] = 1.0 + e as f32;
        }
        let mut table = vec![0i32; top_k * vocab];
        table[3 * top_k] = 1;
        table[3 * top_k + 1] = 3;
        let table_bytes: Vec<u8> = table.iter().flat_map(|&v| v.to_le_bytes()).collect();
        let tid2eid = Tensor::new(table_bytes, vec![top_k, vocab], DType::I32).unwrap();

        let cfg = DeepSeekMoeConfig {
            n_shared_experts: 0,
            first_k_dense_replace: 0,
            moe_layer_freq: 1,
            routed_scaling_factor: 1.5,
            scoring_func: ScoringFunc::SqrtSoftplus,
            topk_method: TopkMethod::NoauxTc,
            norm_topk_prob: true,
            n_group: 1,
            topk_group: 1,
        };
        let identity = || {
            let mut e = MoeExpert::new(hidden, hidden);
            let eye: Vec<f32> = (0..hidden * hidden)
                .map(|i| f32::from(i / hidden == i % hidden))
                .collect();
            e.gate_proj = Tensor::from_f32(&eye, vec![hidden, hidden]).unwrap();
            e.up_proj = Tensor::from_f32(&eye, vec![hidden, hidden]).unwrap();
            e.down_proj = Tensor::from_f32(&eye, vec![hidden, hidden]).unwrap();
            e
        };
        DeepSeekMoeLayer::new(
            cfg,
            hidden,
            n_exp,
            top_k,
            Tensor::from_f32(&router, vec![n_exp, hidden]).unwrap(),
            None,
            Some(tid2eid),
            ExpertBank::Resident((0..n_exp).map(|_| identity()).collect()),
            vec![],
        )
        .unwrap()
    }

    /// `forward()` (no token id) on a hash-routed layer must Err, not guess.
    #[test]
    fn hash_forward_without_token_errors() {
        use crate::tensor::Tensor;

        let layer = tiny_hash_layer_for_forward();
        let backend = CpuBackend::default();
        let x = Tensor::from_f32(&[1.0, 0.0, 0.0, 0.0], vec![4]).unwrap();
        assert!(layer.forward(&x, &backend).is_err());
        assert!(layer.forward_speculative(&x, &backend).is_err());
        assert!(layer.forward_with_token(&x, None, &backend).is_err());
    }

    /// `forward_with_token` on a hash layer equals manual
    /// select-then-`forward_selected`.
    #[test]
    fn hash_forward_with_token_matches_select() {
        use crate::tensor::Tensor;

        let layer = tiny_hash_layer_for_forward();
        let backend = CpuBackend::default();
        let x = Tensor::from_f32(&[1.0, 0.0, 0.0, 0.0], vec![4]).unwrap();
        let h: Vec<f32> = x.as_f32().unwrap().to_vec();
        let (idx, w) = layer.select_experts_with_token(&h, 3).unwrap();
        assert_eq!(idx, vec![1, 3]);
        let via_select = layer.forward_selected(&x, &idx, &w, &backend).unwrap();
        let via_forward = layer.forward_with_token(&x, Some(3), &backend).unwrap();
        assert_eq!(via_forward.as_f32().unwrap(), via_select.as_f32().unwrap());
        assert!(
            via_forward.as_f32().unwrap().iter().any(|v| *v != 0.0),
            "identity experts must give a nonzero output so the comparison is not vacuous"
        );
    }

    /// `Some(id)` on a non-hash layer behaves exactly like `forward` (the id
    /// is ignored per the `select_experts_inner` token-id contract).
    #[test]
    fn nonhash_forward_with_token_ignores_id() {
        use crate::tensor::Tensor;

        let layer = tiny_moe_v2(2);
        let backend = CpuBackend::default();
        let x = Tensor::from_f32(&[1.0_f32, 1.0], vec![2]).unwrap();
        let plain = layer.forward(&x, &backend).unwrap();
        let with_id = layer.forward_with_token(&x, Some(42), &backend).unwrap();
        assert_eq!(plain.as_f32().unwrap(), with_id.as_f32().unwrap());
        let h: Vec<f32> = x.as_f32().unwrap().to_vec();
        let (i1, w1) = layer.select_experts(&h).unwrap();
        let (i2, w2) = layer.select_experts_with_token(&h, 999).unwrap();
        assert_eq!(i1, i2);
        assert_eq!(w1, w2);
    }

    /// On a hash layer with a resident bank, the speculative draft path
    /// matches the committed path byte-for-byte.
    #[test]
    fn speculative_with_token_matches_non_speculative() {
        use crate::tensor::Tensor;

        let layer = tiny_hash_layer_for_forward();
        let backend = CpuBackend::default();
        let x = Tensor::from_f32(&[1.0, 0.0, 0.0, 0.0], vec![4]).unwrap();
        let committed = layer.forward_with_token(&x, Some(3), &backend).unwrap();
        let speculative = layer
            .forward_speculative_with_token(&x, Some(3), &backend)
            .unwrap();
        assert_eq!(committed.data(), speculative.data());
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
                    swiglu_limit: 0.0,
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
                    swiglu_limit: 0.0,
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

    /// Phase 7 (CAI-44), end to end on the CPU chain the MTP draft runs:
    /// `DeepSeekMoeLayer::forward_speculative` must reach the store without
    /// recording routing heat, and `forward` must record it. A dropped or
    /// inverted `speculative` flag anywhere between the layer and the store
    /// would let every draft pollute the persisted usage profile.
    #[test]
    fn forward_speculative_records_no_heat_and_forward_does() {
        use crate::model::streaming::{
            CacheMode, ExpertStore, StreamingConfig, WeightSource, store::test_fixture_n,
        };
        use std::sync::Arc;

        const N_EXPERTS: usize = 8;
        let hidden = 4usize;
        let (_dir, f, specs) = test_fixture_n(N_EXPERTS);
        let backend = CpuBackend::default();
        // Experts 4, 5, 6 win for a token in dim 0; every other expert -1.
        let mut router_w = vec![-1.0f32; hidden * N_EXPERTS];
        router_w[6 * hidden] = 1.0;
        router_w[5 * hidden] = 0.5;
        router_w[4 * hidden] = 0.3;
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
        store.register_layer(0, specs.clone());
        let layer = DeepSeekMoeLayer::new(
            DeepSeekMoeConfig {
                n_shared_experts: 0,
                first_k_dense_replace: 0,
                moe_layer_freq: 1,
                routed_scaling_factor: 1.0,
                scoring_func: ScoringFunc::Softmax,
                topk_method: TopkMethod::Greedy,
                norm_topk_prob: false,
                n_group: 1,
                topk_group: 1,
            },
            hidden,
            N_EXPERTS,
            3,
            Tensor::from_f32(&router_w, vec![N_EXPERTS, hidden]).unwrap(),
            None,
            None,
            ExpertBank::Streamed {
                store: Arc::clone(&store),
                layer_idx: 0,
                num_experts: specs.len(),
            },
            vec![],
        )
        .unwrap();
        let x = Tensor::from_f32(&[1.0f32, 0.0, 0.0, 0.0], vec![hidden]).unwrap();

        layer.forward_speculative(&x, &backend).unwrap();
        assert!(
            store.heat_snapshot().is_empty(),
            "a speculative forward recorded heat: {:?}",
            store.heat_snapshot()
        );
        layer.forward(&x, &backend).unwrap();
        layer.forward_speculative(&x, &backend).unwrap();
        let heats: std::collections::HashMap<_, _> = store.heat_snapshot().into_iter().collect();
        for e in [4usize, 5, 6] {
            assert_eq!(
                heats.get(&(0, e)).copied(),
                Some(1.0),
                "expert {e}: one committed forward earns exactly one unit of heat"
            );
        }
        assert_eq!(
            heats.len(),
            3,
            "only the routed experts carry heat: {heats:?}"
        );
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
                swiglu_limit: s.swiglu_limit,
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

    /// The `swiglu_limit` threaded through `register_streamed_layer` →
    /// `ExpertSpec` → materialization must reach the fetched expert: a
    /// streamed clamped expert behaves exactly like its resident twin,
    /// and differently from an unclamped one. (The fixture's expert
    /// values are in the thousands, so limit 10.0 always binds.)
    #[test]
    fn streamed_experts_carry_swiglu_limit() {
        use crate::model::streaming::{
            CacheMode, ExpertStore, StreamingConfig, WeightSource, store::test_fixture,
        };
        use std::sync::Arc;

        let (_dir, f, mut specs) = test_fixture();
        for s in specs.iter_mut() {
            s.swiglu_limit = 10.0;
        }
        let backend = CpuBackend::default();
        let hidden = 4usize;

        let resident: Vec<MoeExpert> = specs
            .iter()
            .map(|s| {
                let bytes = |ts: &crate::model::streaming::TensorSpec| {
                    f.tensor_slice(ts.shard, ts.offset, ts.len)
                        .unwrap()
                        .to_vec()
                };
                MoeExpert {
                    gate_proj: Tensor::new(bytes(&s.gate), s.gate.shape.clone(), s.gate.dtype)
                        .unwrap(),
                    up_proj: Tensor::new(bytes(&s.up), s.up.shape.clone(), s.up.dtype).unwrap(),
                    down_proj: Tensor::new(bytes(&s.down), s.down.shape.clone(), s.down.dtype)
                        .unwrap(),
                    use_gelu: false,
                    swiglu_limit: s.swiglu_limit,
                }
            })
            .collect();

        let store = Arc::new(ExpertStore::new(
            Arc::new(WeightSource::Gguf(Arc::clone(&f))),
            StreamingConfig {
                enabled: true,
                cache: CacheMode::Lru,
                budget_bytes: None,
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
                None,
                bank,
                vec![],
            )
            .unwrap()
        };
        let x = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], vec![4]).unwrap();
        let clamped_resident = make_layer(ExpertBank::Resident(resident))
            .forward(&x, &backend)
            .unwrap();
        let clamped_streamed = make_layer(ExpertBank::Streamed {
            store,
            layer_idx: 0,
            num_experts: specs.len(),
        })
        .forward(&x, &backend)
        .unwrap();
        assert_eq!(
            clamped_resident.data(),
            clamped_streamed.data(),
            "streamed clamped expert must equal resident clamped expert exactly"
        );

        // Same weights, no limit: must differ (proves the limit was
        // active, not merely plumbed).
        let mut plain_specs = specs.clone();
        for s in plain_specs.iter_mut() {
            s.swiglu_limit = 0.0;
        }
        let plain: Vec<MoeExpert> = plain_specs
            .iter()
            .map(|s| {
                let bytes = |ts: &crate::model::streaming::TensorSpec| {
                    f.tensor_slice(ts.shard, ts.offset, ts.len)
                        .unwrap()
                        .to_vec()
                };
                MoeExpert {
                    gate_proj: Tensor::new(bytes(&s.gate), s.gate.shape.clone(), s.gate.dtype)
                        .unwrap(),
                    up_proj: Tensor::new(bytes(&s.up), s.up.shape.clone(), s.up.dtype).unwrap(),
                    down_proj: Tensor::new(bytes(&s.down), s.down.shape.clone(), s.down.dtype)
                        .unwrap(),
                    use_gelu: false,
                    swiglu_limit: 0.0,
                }
            })
            .collect();
        let unclamped = make_layer(ExpertBank::Resident(plain))
            .forward(&x, &backend)
            .unwrap();
        assert_ne!(
            clamped_resident.data(),
            unclamped.data(),
            "limit 10.0 must change the output vs unclamped"
        );
    }
}
