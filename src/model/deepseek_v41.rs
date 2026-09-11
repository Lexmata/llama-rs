//! DeepSeek-V4.1 scaffold: model, layers, cache, and builder.
//!
//! Plan 2 builds the CPU forward path in stages. This module owns the weight
//! inventory and shape validation; the math lands later:
//! - Task 3: CSA2 attention (compressor, indexer, shared runtime, grouped-O)
//!   built from the raw attention tensors stored on [`DeepSeekV41Layer`].
//! - Task 4: MoE routing + `ExpertExecutor` over the stored expert tensors.
//! - Task 5: hyper-connection blocks, `Model::forward`, engine dispatch.
//!
//! Tensor names are the `deepseek4` GGUF namespace (V4.1 reuses the arch
//! string), pinned against the real apetersson MixedQ2 inventory (1038
//! tensors): per layer `attn_norm`, `attn_q_a`, `attn_q_a_norm`, `attn_q_b`,
//! `attn_kv`, `attn_kv_a_norm`, `attn_sinks`, `attn_output_a`, `attn_output_b`,
//! `attn_compressor_{kv,gate,norm}` (kv_source layers only; `gate` only on
//! ratio-2 compressing layers), `indexer.attn_q_b`, `indexer.proj`
//! (index_source layers only), `indexer.attn_k`, `indexer.k_norm` (layers that
//! are both index- and kv-source), `ffn_norm`, `ffn_gate_inp`, `exp_probs_b`
//! (+`exp_probs_b_vl`), fused `ffn_{gate,up,down}_exps`, shared
//! `ffn_{gate,up,down}_shexp`, `hc_attn_{fn,base,scale}`,
//! `hc_ffn_{fn,base,scale}`; globals `token_embd`,
//! `output_norm`, `output`. There are no `output_hc_*`
//! tensors: the reference collapses the final streams with the last
//! `hc_pre` mix, then norm + head (Task 5).
//!
//! Two config gaps the builder closes from the checkpoint itself, because
//! the generic loader leaves them at their defaults on a V41 arch
//! (`Architecture::uses_mla` is false, and `parse_v4_mhc` only runs for
//! V4): the Q-LoRA rank is derived from `attn_q_a` and cross-checked
//! against `attn_q_b` / `indexer.attn_q_b`, and the hyper-connection
//! multiplier is solved from the `hc_*_base` length and cross-checked
//! against every layer's `hc_*_fn`.

use std::sync::Once;

use crate::backend::Backend;
use crate::model::error::{ModelError, ModelResult};
use crate::model::layers::{Linear, RMSNorm};
use crate::model::moe::{ExpertExecutor, MoeExpert};
use crate::model::{Architecture, InferenceContext, Model, ModelConfig};
use crate::tensor::Tensor;

/// Warn-once gate for the engram stub: every build with a non-empty
/// `engram_layer_ids` trips it, but the process logs the stub line once.
static ENGRAM_STUB_WARNED: Once = Once::new();

/// One V4.1 transformer block: raw weights now, math in Tasks 3-5.
///
/// `#[non_exhaustive]` so Tasks 3-5 can add built attention/MoE/mixer
/// fields without breaking downstream literals; every field below stays
/// `pub` with a stable name.
#[derive(Debug)]
#[non_exhaustive]
pub struct DeepSeekV41Layer {
    /// Input norm over the attention-mixed single stream.
    pub attn_norm: RMSNorm,
    /// Input norm over the FFN-mixed single stream.
    pub ffn_norm: RMSNorm,
    /// This layer's compress schedule entry (`0` dense, `1` Reuse-group,
    /// `2` compressing).
    pub compress_ratio: u32,
    /// Whether this layer owns a compressor (member of `kv_source`).
    pub is_kv_source: bool,
    /// Whether this layer owns an indexer (member of `index_source`).
    pub is_index_source: bool,
    /// Whether this layer takes engram memory (member of
    /// `engram_layer_ids`; stubbed until Plan 4).
    pub is_engram: bool,
    /// Query LoRA down-projection, GGUF `[hidden, q_lora]`.
    pub attn_q_a: Tensor,
    /// Query LoRA up-projection, GGUF `[q_lora, heads * head_dim]`.
    pub attn_q_b: Tensor,
    /// Key/value projection, GGUF `[hidden, head_dim]`.
    pub attn_kv: Tensor,
    /// Per-head attention sinks, `[heads]`.
    pub attn_sinks: Tensor,
    /// Grouped-O down-projection, GGUF `[heads*head_dim/groups,
    /// groups*o_lora]`.
    pub attn_output_a: Tensor,
    /// Grouped-O up-projection, GGUF `[groups*o_lora, hidden]`.
    pub attn_output_b: Tensor,
    /// Query-norm scale, `[q_lora]`.
    pub attn_q_a_norm: Tensor,
    /// KV-norm scale, `[head_dim]`.
    pub attn_kv_a_norm: Tensor,
    /// Compressor KV projection, GGUF `[hidden, head_dim]` (`None` unless
    /// `is_kv_source`).
    pub compressor_kv: Option<Tensor>,
    /// Compressor gate projection, GGUF `[hidden, head_dim]` (`None`
    /// unless `is_kv_source` with ratio 2; ratio-1 Reuse sources pool
    /// without a gate).
    pub compressor_gate: Option<Tensor>,
    /// Compressor norm scale, `[head_dim]` (`None` unless `is_kv_source`).
    pub compressor_norm: Option<Tensor>,
    /// Indexer query projection, GGUF `[q_lora, index_heads*index_dim]`
    /// (`None` unless `is_index_source`).
    pub indexer_q_b: Option<Tensor>,
    /// Indexer score projection, GGUF `[hidden, index_heads]` (`None`
    /// unless `is_index_source`).
    pub indexer_proj: Option<Tensor>,
    /// Indexer key projection, GGUF `[head_dim, index_dim]` (`None` unless
    /// `is_index_source` and `is_kv_source`).
    pub indexer_k: Option<Tensor>,
    /// Indexer key-norm scale, `[index_dim]` (`None` unless
    /// `is_index_source` and `is_kv_source`).
    pub indexer_k_norm: Option<Tensor>,
    /// MoE router, GGUF `[hidden, n_experts]`.
    pub ffn_gate_inp: Tensor,
    /// Routing correction bias, `[n_experts]` (selects, never scales).
    pub exp_probs_b: Tensor,
    /// Image-span routing bias, `[n_experts]`; text-only inference ignores
    /// it (Task 4 wires the text bias; the VL bias stays stored).
    pub exp_probs_b_vl: Option<Tensor>,
    /// Fused routed gate projections, `[hidden, inter, n_experts]`.
    pub ffn_gate_exps: Tensor,
    /// Fused routed up projections, `[hidden, inter, n_experts]`.
    pub ffn_up_exps: Tensor,
    /// Fused routed down projections, `[inter, hidden, n_experts]`.
    pub ffn_down_exps: Tensor,
    /// Shared-expert gate projection, GGUF `[hidden, inter]`.
    pub ffn_gate_shexp: Tensor,
    /// Shared-expert up projection, GGUF `[hidden, inter]`.
    pub ffn_up_shexp: Tensor,
    /// Shared-expert down projection, GGUF `[inter, hidden]`.
    pub ffn_down_shexp: Tensor,
    /// Attention hyper-connection projection, GGUF
    /// `[mult*hidden, (2+mult)*mult]`.
    pub hc_attn_fn: Tensor,
    /// Attention hyper-connection base, `[(2+mult)*mult]`.
    pub hc_attn_base: Tensor,
    /// Attention hyper-connection scale, `[3]`.
    pub hc_attn_scale: Tensor,
    /// FFN hyper-connection projection, GGUF `[mult*hidden, (2+mult)*mult]`.
    pub hc_ffn_fn: Tensor,
    /// FFN hyper-connection base, `[(2+mult)*mult]`.
    pub hc_ffn_base: Tensor,
    /// FFN hyper-connection scale, `[3]`.
    pub hc_ffn_scale: Tensor,
}

/// Per-sequence attention state: one [`DeepSeekV41LayerCache`] per layer.
///
/// Task 2 sizes only (window rings + compressed slots); Task 3 threads the
/// actual key/value/index buffers through these entries.
///
/// `#[non_exhaustive]` for the same future-extension reason as
/// [`DeepSeekV41Layer`]; all current fields stay `pub`.
#[derive(Debug)]
#[non_exhaustive]
pub struct DeepSeekV41LayerCache {
    /// Sliding-window ring slots (from `attention.sliding_window`).
    pub window_size: usize,
    /// Compressed-KV slots (`0` on dense layers, else
    /// `max_seq_len / ratio + 1`).
    pub compress_slots: usize,
}

/// Per-sequence V4.1 cache: one entry per layer.
#[derive(Debug)]
#[non_exhaustive]
pub struct DeepSeekV41Cache {
    /// Per-layer caches (window ring + compressed region sizes).
    pub layers: Vec<DeepSeekV41LayerCache>,
    /// Tokens written so far.
    pub seq_len: usize,
    /// Maximum tokens before [`ModelError::ContextLengthExceeded`].
    pub max_seq_len: usize,
}

impl DeepSeekV41Cache {
    /// Forget all cached positions (start a new sequence).
    pub fn reset(&mut self) {
        self.seq_len = 0;
    }
}

/// DeepSeek-V4.1 model: embedding + blocks + final norm and head.
///
/// Forward math lands in Task 5; until then every compute entry point
/// fails loudly with the owning task number, never `todo!()`.
#[derive(Debug)]
pub struct DeepSeekV41Model {
    config: ModelConfig,
    architecture: Architecture,
    /// All transformer blocks (for weight upload / inspection).
    pub layers: Vec<DeepSeekV41Layer>,
    /// Token embedding `[vocab, hidden]` (stored as loaded; Task 5
    /// converts for lookup).
    pub token_embd: Tensor,
    /// Final norm over the head-collapsed single stream.
    pub output_norm: RMSNorm,
    /// LM head (`output`).
    pub output_weight: Linear,
    /// Query LoRA rank, derived from `attn_q_a` (the generic loader leaves
    /// `config.mla` inactive on a V41 arch).
    pub q_lora_rank: usize,
    /// Per-head attention dim (`key_length == value_length`).
    pub head_dim: usize,
    /// Hyper-connection multiplier, solved from `hc_*_base`.
    pub hc_mult: usize,
    /// True while any layer takes engram memory: the tables are absent
    /// from the GGUF, so those layers run as identity until Plan 4.
    pub engram_stubbed: bool,
}

impl Model for DeepSeekV41Model {
    fn forward(&self, tokens: &[u32], ctx: &mut InferenceContext) -> ModelResult<Tensor> {
        let _ = (tokens, ctx);
        Err(ModelError::ConfigError(
            "V41 forward lands in Task 5".into(),
        ))
    }

    fn hidden_states(&self, tokens: &[u32], ctx: &mut InferenceContext) -> ModelResult<Tensor> {
        let _ = (tokens, ctx);
        Err(ModelError::ConfigError(
            "V41 hidden-states lands in Task 5".into(),
        ))
    }

    fn config(&self) -> &ModelConfig {
        &self.config
    }

    fn architecture(&self) -> Architecture {
        self.architecture
    }
}

impl DeepSeekV41Model {
    /// Per-layer caches sized from the (possibly capped) context length:
    /// `max_seq_len / ratio + 1` compressed slots (dense layers: none).
    pub fn create_cache(&self) -> ModelResult<DeepSeekV41Cache> {
        let max_seq = self.config.max_seq_len;
        let layers = self
            .layers
            .iter()
            .enumerate()
            .map(|(i, layer)| {
                let ratio = layer.compress_ratio as usize;
                // Dense layers keep no compressed region; the checked
                // division doubles as the zero guard.
                let slots = if ratio == 0 {
                    0
                } else {
                    max_seq.checked_div(ratio).unwrap_or(0) + 1
                };
                let window_size = self.config.sliding_window;
                if window_size == 0 {
                    return Err(ModelError::ConfigError(format!(
                        "V41 layer {i} cache: sliding_window is 0"
                    )));
                }
                Ok(DeepSeekV41LayerCache {
                    window_size,
                    compress_slots: slots,
                })
            })
            .collect::<ModelResult<Vec<_>>>()?;
        Ok(DeepSeekV41Cache {
            layers,
            seq_len: 0,
            max_seq_len: max_seq,
        })
    }
}

// ---------------------------------------------------------------------------
// Task 4: V41 MoE routing + local expert execution.
// ---------------------------------------------------------------------------

/// V41 MoE knobs, pinned from the released checkpoint config
/// (`inference_config.json`: `score_func: sqrtsoftplus`,
/// `route_scale: 1.5`, `swiglu_limit: 10.0`, 384 routed / 6 activated / 1
/// shared) and the reference `Gate` / `Expert` / `MoE` (`Gate.forward` /
/// `Expert.forward` in `inference_model.py`).
///
/// The SHAPES (expert count, top-k, inter dim) are deliberately NOT pinned
/// here: they ride the loaded tensors/metadata path (`config.num_experts`
/// from `expert_count`, `config.num_experts_per_token` from
/// `expert_used_count`, fused shapes validated at build).
/// `config.deepseek_moe` stays at its default on a V41 arch (the loader's
/// non-MLA branch) and must not drive V41 routing.
//
// Task 5 wires every item in this section into the live forward path; until
// then they are test-only, hence the per-item `dead_code` allows below
// (one line each, so the Task 5 diff that deletes them stays trivial).
#[allow(dead_code)]
pub(crate) const V41_ROUTE_SCALE: f32 = 1.5;
#[allow(dead_code)]
pub(crate) const V41_SWIGLU_LIMIT: f32 = 10.0;
/// Training-time normalizer epsilon from the reference `Gate`
/// (`weights.sum(dim=-1) + 1e-20`) — deliberately NOT the model `norm_eps`.
#[allow(dead_code)]
const V41_ROUTE_NORM_EPS: f32 = 1e-20;
/// PyTorch switches `softplus` to its linear tail at `beta*x > 20`; mirror
/// that cutoff so large logits cannot overflow `exp` (same rule as
/// `deepseek_moe`'s private `score_logits`).
#[allow(dead_code)]
const V41_SOFTPLUS_LINEAR_THRESHOLD: f32 = 20.0;

/// Reference `Gate` scoring with the released `gate_temp = 1.0` (no
/// temperature division): `sqrt(softplus(logit))`.
#[allow(dead_code)]
pub(crate) fn v41_sqrtsoftplus(logit: f32) -> f32 {
    let softplus = if logit > V41_SOFTPLUS_LINEAR_THRESHOLD {
        logit
    } else {
        (1.0 + logit.exp()).ln()
    };
    softplus.sqrt()
}

/// V41 bias routing for one token: sqrtsoftplus scores → `+bias` pick →
/// gather raw scores → norm (`sum + 1e-20`, only when `top_k > 1`) →
/// `×1.5`. Reimplemented from `DeepSeekMoeLayer::select_experts_inner`
/// semantics but WITHOUT hash (the V41 GGUF carries no `tid2eid` table —
/// do NOT call the cuda-gated `route_host` in `v4_gpu.rs`) and with the
/// reference `Gate`'s plain top-k (no V3 group logic: the V41 reference
/// calls `(scores + bias).topk` directly over all experts).
///
/// `router` is the dequantized `ffn_gate_inp` in expert-major order
/// (expert `e`'s row is `router[e*hidden..(e+1)*hidden]`, matching the
/// GGUF `[hidden, n_experts]` flat layout); `bias` is `exp_probs_b`.
/// `exp_probs_b_vl` is deliberately NOT consulted: text-only inference
/// always routes with the text bias (the reference swaps in `bias_vl`
/// only under an image-span mask, which never fires here).
#[allow(dead_code)]
pub(crate) fn v41_route(
    x: &[f32],
    router: &[f32],
    bias: &[f32],
    top_k: usize,
) -> ModelResult<(Vec<usize>, Vec<f32>)> {
    let hidden = x.len();
    if hidden == 0 {
        return Err(ModelError::ConfigError(
            "v41_route: empty hidden state".into(),
        ));
    }
    if !router.len().is_multiple_of(hidden) {
        return Err(ModelError::ConfigError(format!(
            "v41_route: router len {} is not a multiple of hidden {hidden}",
            router.len()
        )));
    }
    let n_exp = router.len() / hidden;
    if bias.len() != n_exp {
        return Err(ModelError::ConfigError(format!(
            "v41_route: bias len {} != n_experts {n_exp}",
            bias.len()
        )));
    }
    if top_k == 0 || top_k > n_exp {
        return Err(ModelError::ConfigError(format!(
            "v41_route: top_k must be in [1, {n_exp}], got {top_k}"
        )));
    }
    // 1+2. Router logits r[e] = router[e] . x, then sqrtsoftplus scores
    // (independent per expert, not a distribution).
    let mut scores = Vec::with_capacity(n_exp);
    for e in 0..n_exp {
        let row = &router[e * hidden..(e + 1) * hidden];
        let logit: f32 = row.iter().zip(x.iter()).map(|(w, v)| w * v).sum();
        scores.push(v41_sqrtsoftplus(logit));
    }
    // 3b+4. The bias steers SELECTION only; plain top-k over scores+bias.
    let mut order: Vec<usize> = (0..n_exp).collect();
    order.sort_by(|&a, &b| {
        (scores[b] + bias[b])
            .partial_cmp(&(scores[a] + bias[a]))
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    order.truncate(top_k);
    // 5+6. Gather the RAW scores at the picked indices; normalize (top_k >
    // 1 only, exactly like the reference `if norm_topk_prob and topk > 1`),
    // then always scale by the route scale.
    let mut weights: Vec<f32> = order.iter().map(|&i| scores[i]).collect();
    if top_k > 1 {
        let denom: f32 = weights.iter().sum::<f32>() + V41_ROUTE_NORM_EPS;
        for w in &mut weights {
            *w /= denom;
        }
    }
    for w in &mut weights {
        *w *= V41_ROUTE_SCALE;
    }
    Ok((order, weights))
}

/// Split one layer's fused routed experts (`ffn_gate_exps` /
/// `ffn_up_exps` `[hidden, inter, n]`, `ffn_down_exps`
/// `[inter, hidden, n]`) into per-expert [`MoeExpert`]s carrying the
/// pinned [`V41_SWIGLU_LIMIT`]. Thin wrapper over
/// `deepseek::split_experts` (the same byte-exact chunking the V4 path
/// uses); every fused tensor's trailing axis must equal `n_exp` or the
/// split refuses loudly instead of mis-slicing.
///
/// On-demand by design: the layer keeps the fused tensors resident (GGUF
/// flat bytes are never reordered) and Task 5 decides what to cache.
#[allow(dead_code)]
pub(crate) fn v41_split_experts(
    gate: &Tensor,
    up: &Tensor,
    down: &Tensor,
    n_exp: usize,
    name_prefix: &str,
) -> ModelResult<Vec<MoeExpert>> {
    for (t, name) in [(gate, "gate"), (up, "up"), (down, "down")] {
        if t.shape().last().copied() != Some(n_exp) {
            return Err(ModelError::ConfigError(format!(
                "v41 fused {name} tensor shape {:?} encodes a different expert count than {n_exp}",
                t.shape()
            )));
        }
    }
    let hidden = gate.shape().first().copied().unwrap_or(0);
    let gates = crate::model::deepseek::split_experts(
        gate,
        n_exp,
        hidden,
        &format!("{name_prefix}.ffn_gate_exps"),
    )?;
    let ups = crate::model::deepseek::split_experts(
        up,
        n_exp,
        hidden,
        &format!("{name_prefix}.ffn_up_exps"),
    )?;
    let inter = gates
        .first()
        .map(|t| t.shape()[1])
        .ok_or_else(|| ModelError::ConfigError("v41 MoE layer with 0 experts".into()))?;
    let downs = crate::model::deepseek::split_experts(
        down,
        n_exp,
        inter,
        &format!("{name_prefix}.ffn_down_exps"),
    )?;
    Ok(gates
        .into_iter()
        .zip(ups)
        .zip(downs)
        .map(|((g, u), d)| MoeExpert {
            gate_proj: g,
            up_proj: u,
            down_proj: d,
            use_gelu: false,
            swiglu_limit: V41_SWIGLU_LIMIT,
        })
        .collect())
}

/// Local [`ExpertExecutor`]: runs the selected routed experts plus the
/// always-on shared expert on the CPU backend (quantized weights go
/// through `Backend::vec_mat_q`, which covers IQ2_XXS/Q2_K/F32 via the
/// Task 1 dequant arm).
///
/// Holds borrows only — the layer owns the tensors. The extra `backend`
/// field (beyond the brief's two-field sketch) is load-bearing: the frozen
/// trait signature carries no backend, so the impl must bring its own to
/// run `MoeExpert::forward`. All experts stay local (the reference splits
/// them across ranks; `world_size == 1` here) — Plan 3's
/// `RemoteExpertExecutor` implements the same trait without touching
/// callers.
pub struct LocalExpertExecutor<'a> {
    pub experts: &'a [MoeExpert],
    pub shared: &'a MoeExpert,
    pub backend: &'a dyn Backend,
}

impl ExpertExecutor for LocalExpertExecutor<'_> {
    /// Routed weighted sum in selection order, then the shared add —
    /// mirroring the reference `MoE.forward` (`y[idx] += expert(...)`
    /// over the owned experts; `y += shared(x)` unconditionally).
    fn run_experts(&self, x: &[f32], idx: &[usize], weights: &[f32]) -> ModelResult<Vec<f32>> {
        if idx.len() != weights.len() {
            return Err(ModelError::ConfigError(format!(
                "run_experts: {} indices but {} weights",
                idx.len(),
                weights.len()
            )));
        }
        let hidden = x.len();
        let x_t = Tensor::from_f32(x, vec![hidden])?;
        let mut out = vec![0.0f32; hidden];
        for (&id, &w) in idx.iter().zip(weights.iter()) {
            let expert = self.experts.get(id).ok_or_else(|| {
                ModelError::ConfigError(format!(
                    "run_experts: expert index {id} out of bounds ({} experts)",
                    self.experts.len()
                ))
            })?;
            let y = expert
                .forward(&x_t, self.backend)
                .map_err(ModelError::Backend)?;
            let y = y.as_f32()?;
            for (o, &e) in out.iter_mut().zip(y.iter()) {
                *o += w * e;
            }
        }
        let s = self
            .shared
            .forward(&x_t, self.backend)
            .map_err(ModelError::Backend)?;
        let s = s.as_f32()?;
        for (o, &e) in out.iter_mut().zip(s.iter()) {
            *o += e;
        }
        Ok(out)
    }
}

impl DeepSeekV41Layer {
    /// Task 4 layer MoE wiring: route `x` through `ffn_gate_inp` +
    /// `exp_probs_b`, run the selected experts plus the shared expert,
    /// return the combined hidden vector.
    ///
    /// `top_k` rides the caller (Task 5 passes
    /// `config.num_experts_per_token` from the `expert_used_count`
    /// metadata — never a hardcoded 6). The router and bias are
    /// dequantized per call and the experts split per call (cloned
    /// tensors); Task 5 hoists both out of the hot loop. `layer_idx`
    /// names the split experts (`blk.{i}.ffn_*_exps.{e}.weight`) so a
    /// future GPU weight store can dispatch them per layer.
    #[allow(dead_code)]
    pub(crate) fn moe_forward(
        &self,
        layer_idx: usize,
        x: &[f32],
        top_k: usize,
        backend: &dyn Backend,
    ) -> ModelResult<Vec<f32>> {
        let n_exp = self.exp_probs_b.numel();
        let hidden = x.len();
        let gate = crate::model::deepseek::tensor_to_f32(self.ffn_gate_inp.clone())?;
        if gate.shape() != [hidden, n_exp] {
            return Err(ModelError::TensorShapeMismatch {
                name: format!("blk.{layer_idx}.ffn_gate_inp"),
                expected: vec![hidden, n_exp],
                got: gate.shape().to_vec(),
            });
        }
        let bias = crate::model::deepseek::tensor_to_f32(self.exp_probs_b.clone())?;
        let (idx, weights) = v41_route(x, gate.as_f32()?, bias.as_f32()?, top_k)?;
        let prefix = format!("blk.{layer_idx}");
        let experts = v41_split_experts(
            &self.ffn_gate_exps,
            &self.ffn_up_exps,
            &self.ffn_down_exps,
            n_exp,
            &prefix,
        )?;
        let shared = MoeExpert {
            gate_proj: self.ffn_gate_shexp.clone(),
            up_proj: self.ffn_up_shexp.clone(),
            down_proj: self.ffn_down_shexp.clone(),
            use_gelu: false,
            swiglu_limit: V41_SWIGLU_LIMIT,
        };
        LocalExpertExecutor {
            experts: &experts,
            shared: &shared,
            backend,
        }
        .run_experts(x, &idx, &weights)
    }
}

/// DSpark/MTP checkpoint namespace probes. The reference stores every
/// DSpark draft stage under `mtp.*`; Plan 2 runs without draft, so any
/// hit refuses the load loudly. The exact per-tensor MTP inventory lands
/// with the Plan 5 converter — extend this list then, never silently
/// accept a draft-carrying file before that.
const MTP_PROBE_TENSORS: &[&str] = &["mtp.embed", "mtp.head", "mtp.0.attn_norm", "mtp.0.ffn_norm"];

/// Refuse draft-carrying checkpoints: Plan 2 runs without DSpark, and a
/// draft stage silently ignored would generate with the wrong acceptance
/// path rather than erroring.
fn reject_dspark_tensors(source: &dyn crate::model::ModelSource) -> ModelResult<()> {
    for name in MTP_PROBE_TENSORS {
        if source.try_load_tensor(name)?.is_some() {
            return Err(ModelError::ConfigError(format!(
                "checkpoint carries DSpark draft tensor {name}; \
                 Plan 2 runs without draft (DSpark verify lands in Plan 4)"
            )));
        }
    }
    Ok(())
}

/// Check `tensor` has exactly `expected` shape, naming the tensor on
/// mismatch.
fn expect_shape(tensor: &Tensor, name: &str, expected: &[usize]) -> ModelResult<()> {
    if tensor.shape() != expected {
        return Err(ModelError::TensorShapeMismatch {
            name: name.into(),
            expected: expected.to_vec(),
            got: tensor.shape().to_vec(),
        });
    }
    Ok(())
}

/// Load one weight tensor (`blk.{i}.{name}`); shape checks happen at the
/// call site where the config-derived expectation lives.
fn load_v41_weight(
    source: &dyn crate::model::ModelSource,
    prefix: &str,
    name: &str,
) -> ModelResult<Tensor> {
    source.load_tensor(&format!("{prefix}.{name}"))
}

/// Solve the hyper-connection multiplier from an `hc_*_base` length:
/// `base_len = mult * (mult + 2)`, i.e. `mult = -1 + sqrt(1 + base_len)`,
/// requiring an exact integer solution. Derived from the checkpoint
/// because the generic loader leaves `config.mhc` empty on a V41 arch.
/// The float sqrt is only a starting point: the `±2` neighbourhood search
/// keeps the solve exact for lengths beyond f64's integer precision.
fn solve_hc_mult(base_len: usize, tensor_name: &str) -> ModelResult<usize> {
    let disc = base_len
        .checked_add(1)
        .ok_or_else(|| ModelError::ConfigError(format!("{tensor_name} len overflow")))?;
    let approx = (disc as f64).sqrt() as usize;
    let lo = approx.saturating_sub(2);
    let hi = approx.saturating_add(2);
    let root = (lo..=hi).find(|&r| r.checked_mul(r) == Some(disc));
    match root {
        Some(r) if r >= 2 => Ok(r - 1),
        _ => Err(ModelError::ConfigError(format!(
            "{tensor_name} len {base_len} is not mult*(mult+2) for any mult >= 1"
        ))),
    }
}

/// Assemble a [`DeepSeekV41Model`] from any [`crate::model::ModelSource`].
///
/// Loads and shape-validates every tensor in the module-level inventory
/// map against the parsed config (see the module docs for the exact
/// shape formulas, pinned against the reference `Attention` / `Gate` /
/// `Expert` / `Block` constructors and the real MixedQ2 inventory).
/// Engram layers (from `engram_layer_ids`) set the stub flag with one
/// process-wide [`tracing::warn!`]; DSpark/MTP tensors refuse the load.
pub fn build_deepseek_v41_model(
    source: &dyn crate::model::ModelSource,
) -> ModelResult<DeepSeekV41Model> {
    let config = source.config().clone();
    if source.architecture() != Architecture::DeepSeekV41 {
        return Err(ModelError::ConfigError(format!(
            "build_deepseek_v41_model needs DeepSeekV41, got {:?}",
            source.architecture()
        )));
    }
    let v41 = config.v41_attn.clone().ok_or_else(|| {
        ModelError::MissingMetadata("deepseek4 compress schedule (v41_attn) is required".into())
    })?;
    // Builder-scoped anti-absurdity caps (generous headroom over real
    // values: hidden 5120, 40 layers): a crafted file must not reach the
    // unchecked allocations below.
    if config.max_seq_len > 1usize << 24 {
        return Err(ModelError::InvalidMetadata {
            key: "deepseek4.context_length".into(),
            message: format!(
                "max_seq_len {} exceeds V41 builder cap {}",
                config.max_seq_len,
                1usize << 24
            ),
        });
    }
    if config.hidden_size > 65536 {
        return Err(ModelError::InvalidMetadata {
            key: "deepseek4.embedding_length".into(),
            message: format!(
                "hidden_size {} exceeds V41 builder cap 65536",
                config.hidden_size
            ),
        });
    }
    if config.num_layers == 0 {
        return Err(ModelError::ConfigError(
            "V41 needs at least one layer".into(),
        ));
    }
    if v41.compress_ratios.len() < config.num_layers {
        return Err(ModelError::ConfigError(format!(
            "v41 compress schedule len {} < num_layers {}",
            v41.compress_ratios.len(),
            config.num_layers
        )));
    }
    // The shared-KV dim is square: key and value lengths must both equal
    // the per-head dim the layer attends over.
    if config.key_length != config.value_length {
        return Err(ModelError::ConfigError(format!(
            "V41 needs key_length == value_length, got {} and {}",
            config.key_length, config.value_length
        )));
    }
    let head_dim = config.key_length;
    if head_dim == 0 {
        return Err(ModelError::ConfigError("V41 head_dim is 0".into()));
    }
    if v41.o_groups == 0 || v41.o_lora_rank == 0 {
        return Err(ModelError::ConfigError(format!(
            "V41 needs nonzero o_groups and o_lora_rank, got {} and {}",
            v41.o_groups, v41.o_lora_rank
        )));
    }
    if config.num_experts == 0 || config.expert_intermediate_size == 0 {
        return Err(ModelError::ConfigError(format!(
            "V41 is always MoE: need nonzero expert_count and expert_feed_forward_length, got {} and {}",
            config.num_experts, config.expert_intermediate_size
        )));
    }

    reject_dspark_tensors(source)?;

    // Hyper-connection multiplier from layer 0's base length; every other
    // layer's hc shapes are checked against it below.
    let hc_probe = source.load_tensor("blk.0.hc_attn_base")?;
    let hc_mult = solve_hc_mult(hc_probe.numel(), "blk.0.hc_attn_base")?;
    if hc_mult > 64 {
        return Err(ModelError::InvalidMetadata {
            key: "deepseek4.hyper_connection.count".into(),
            message: format!("hc mult {hc_mult} exceeds V41 builder cap 64"),
        });
    }

    let token_embd = source.load_tensor("token_embd")?;
    expect_shape(
        &token_embd,
        "token_embd",
        &[config.hidden_size, config.vocab_size],
    )?;

    let mut layers = Vec::with_capacity(config.num_layers);
    let mut q_lora_rank: Option<usize> = None;
    for layer_idx in 0..config.num_layers {
        let layer = build_v41_layer(source, layer_idx, &config, &v41, head_dim, hc_mult)?;
        // The Q-LoRA rank rides no V41 metadata key: derive it from layer
        // 0's `attn_q_a` and require every layer (and its indexer) to
        // agree with it.
        let ql = layer.attn_q_a.shape()[1];
        match q_lora_rank {
            None => q_lora_rank = Some(ql),
            Some(first) if first == ql => {}
            Some(first) => {
                return Err(ModelError::TensorShapeMismatch {
                    name: format!("blk.{layer_idx}.attn_q_a"),
                    expected: vec![config.hidden_size, first],
                    got: layer.attn_q_a.shape().to_vec(),
                });
            }
        }
        layers.push(layer);
    }
    let q_lora_rank = q_lora_rank
        .ok_or_else(|| ModelError::ConfigError("V41 derived an empty Q-LoRA rank".into()))?;

    let output_norm = RMSNorm::new(source.load_tensor("output_norm")?, config.norm_eps)?;
    expect_shape(&output_norm.weight, "output_norm", &[config.hidden_size])?;
    let lm_weight = source.load_tensor("output")?;
    let output_weight = Linear::new(lm_weight, None)?;
    if output_weight.in_features != config.hidden_size
        || output_weight.out_features != config.vocab_size
    {
        return Err(ModelError::TensorShapeMismatch {
            name: "output".into(),
            expected: vec![config.hidden_size, config.vocab_size],
            got: output_weight.weight.shape().to_vec(),
        });
    }

    let engram_stubbed = !v41.engram_layer_ids.is_empty();
    if engram_stubbed {
        ENGRAM_STUB_WARNED.call_once(|| {
            tracing::warn!(
                "V41 engram layers {:?} are STUBBED (identity) until Plan 4: \
                 the GGUF carries no engram tables",
                v41.engram_layer_ids
            );
        });
    }

    Ok(DeepSeekV41Model {
        config,
        architecture: Architecture::DeepSeekV41,
        layers,
        token_embd,
        output_norm,
        output_weight,
        q_lora_rank,
        head_dim,
        hc_mult,
        engram_stubbed,
    })
}

/// Build one V41 layer: norms, attention weights (+ compressor/indexer per
/// the kv/index source lists), MoE weights, hyper-connection weights.
fn build_v41_layer(
    source: &dyn crate::model::ModelSource,
    layer_idx: usize,
    config: &ModelConfig,
    v41: &crate::model::V41AttnConfig,
    head_dim: usize,
    hc_mult: usize,
) -> ModelResult<DeepSeekV41Layer> {
    let hidden = config.hidden_size;
    let heads = config.num_heads;
    let n_exp = config.num_experts;
    let inter = config.expert_intermediate_size;
    let p = format!("blk.{layer_idx}");

    let ratio = *v41.compress_ratios.get(layer_idx).ok_or_else(|| {
        ModelError::ConfigError(format!(
            "v41 compress schedule len {} < layer index {layer_idx}",
            v41.compress_ratios.len()
        ))
    })?;
    if ratio > 2 {
        return Err(ModelError::ConfigError(format!(
            "v41 compress_ratios[{layer_idx}] = {ratio} (expected 0, 1, or 2)"
        )));
    }
    let is_kv_source = v41.kv_source.contains(&(layer_idx as u32));
    let is_index_source = v41.index_source.contains(&(layer_idx as u32));
    let is_engram = v41.engram_layer_ids.contains(&(layer_idx as u32));

    let attn_norm = RMSNorm::new(load_v41_weight(source, &p, "attn_norm")?, config.norm_eps)?;
    expect_shape(&attn_norm.weight, &format!("{p}.attn_norm"), &[hidden])?;
    let ffn_norm = RMSNorm::new(load_v41_weight(source, &p, "ffn_norm")?, config.norm_eps)?;
    expect_shape(&ffn_norm.weight, &format!("{p}.ffn_norm"), &[hidden])?;

    // Attention core (every layer): shapes from the reference `Attention`
    // constructor (`wq_a`: dim -> q_lora; `wq_b`: q_lora ->
    // heads*head_dim; `wkv`: dim -> head_dim; grouped `wo_a`/`wo_b`).
    let attn_q_a = load_v41_weight(source, &p, "attn_q_a")?;
    // GGUF `[hidden, q_lora]`: the rank is the SECOND axis (the Q-LoRA
    // rank rides no V41 metadata key, so the checkpoint shape is the
    // source of truth).
    let q_lora = attn_q_a.shape().get(1).copied().unwrap_or(0);
    expect_shape(&attn_q_a, &format!("{p}.attn_q_a"), &[hidden, q_lora])?;
    let attn_q_b = load_v41_weight(source, &p, "attn_q_b")?;
    let heads_x_hd = heads
        .checked_mul(head_dim)
        .ok_or_else(|| ModelError::ConfigError("V41 heads*head_dim overflow".into()))?;
    expect_shape(&attn_q_b, &format!("{p}.attn_q_b"), &[q_lora, heads_x_hd])?;
    let attn_kv = load_v41_weight(source, &p, "attn_kv")?;
    expect_shape(&attn_kv, &format!("{p}.attn_kv"), &[hidden, head_dim])?;
    let attn_sinks = load_v41_weight(source, &p, "attn_sinks")?;
    expect_shape(&attn_sinks, &format!("{p}.attn_sinks"), &[heads])?;
    let groups_x_hd = heads_x_hd
        .checked_div(v41.o_groups)
        .ok_or_else(|| ModelError::ConfigError("V41 heads*head_dim/o_groups failed".into()))?;
    if heads_x_hd % v41.o_groups != 0 {
        return Err(ModelError::ConfigError(format!(
            "V41 heads*head_dim {heads_x_hd} is not divisible by o_groups {}",
            v41.o_groups
        )));
    }
    let groups_x_lora = v41
        .o_groups
        .checked_mul(v41.o_lora_rank)
        .ok_or_else(|| ModelError::ConfigError("V41 o_groups*o_lora_rank overflow".into()))?;
    let attn_output_a = load_v41_weight(source, &p, "attn_output_a")?;
    expect_shape(
        &attn_output_a,
        &format!("{p}.attn_output_a"),
        &[groups_x_hd, groups_x_lora],
    )?;
    let attn_output_b = load_v41_weight(source, &p, "attn_output_b")?;
    expect_shape(
        &attn_output_b,
        &format!("{p}.attn_output_b"),
        &[groups_x_lora, hidden],
    )?;
    let attn_q_a_norm = load_v41_weight(source, &p, "attn_q_a_norm")?;
    expect_shape(&attn_q_a_norm, &format!("{p}.attn_q_a_norm"), &[q_lora])?;
    let attn_kv_a_norm = load_v41_weight(source, &p, "attn_kv_a_norm")?;
    expect_shape(&attn_kv_a_norm, &format!("{p}.attn_kv_a_norm"), &[head_dim])?;

    // Compressor (kv_source layers only; gate only on ratio-2
    // compressing layers — ratio-1 Reuse sources pool gateless, matching
    // the reference `Compressor` which builds `wgate` iff ratio > 1).
    let (compressor_kv, compressor_gate, compressor_norm) = if is_kv_source {
        let kv = load_v41_weight(source, &p, "attn_compressor_kv")?;
        expect_shape(&kv, &format!("{p}.attn_compressor_kv"), &[hidden, head_dim])?;
        let gate = if ratio == 2 {
            let g = load_v41_weight(source, &p, "attn_compressor_gate")?;
            expect_shape(
                &g,
                &format!("{p}.attn_compressor_gate"),
                &[hidden, head_dim],
            )?;
            Some(g)
        } else {
            None
        };
        let norm = load_v41_weight(source, &p, "attn_compressor_norm")?;
        expect_shape(&norm, &format!("{p}.attn_compressor_norm"), &[head_dim])?;
        (Some(kv), gate, Some(norm))
    } else {
        (None, None, None)
    };

    // Indexer (index_source layers only; the key projection + key norm
    // only where the layer also owns its KV, matching the reference
    // `Indexer owns_k`).
    let (indexer_q_b, indexer_proj, indexer_k, indexer_k_norm) = if is_index_source {
        let heads_x_idim = v41
            .index_n_heads
            .checked_mul(v41.index_head_dim)
            .ok_or_else(|| ModelError::ConfigError("V41 index_heads*index_dim overflow".into()))?;
        let qb = load_v41_weight(source, &p, "indexer.attn_q_b")?;
        expect_shape(
            &qb,
            &format!("{p}.indexer.attn_q_b"),
            &[q_lora, heads_x_idim],
        )?;
        // Cross-check the shared Q-LoRA rank derivation: the indexer's
        // input dim must equal layer 0's `attn_q_a` output dim. (Layer 0
        // builds first, so by the time a later layer disagrees the
        // builder's cross-check below already pins the rank; this names
        // the offending tensor directly.)
        let proj = load_v41_weight(source, &p, "indexer.proj")?;
        expect_shape(
            &proj,
            &format!("{p}.indexer.proj"),
            &[hidden, v41.index_n_heads],
        )?;
        if is_kv_source {
            let k = load_v41_weight(source, &p, "indexer.attn_k")?;
            expect_shape(
                &k,
                &format!("{p}.indexer.attn_k"),
                &[head_dim, v41.index_head_dim],
            )?;
            let kn = load_v41_weight(source, &p, "indexer.k_norm")?;
            expect_shape(&kn, &format!("{p}.indexer.k_norm"), &[v41.index_head_dim])?;
            (Some(qb), Some(proj), Some(k), Some(kn))
        } else {
            (Some(qb), Some(proj), None, None)
        }
    } else {
        (None, None, None, None)
    };

    // MoE (every layer): router + bias (Task 4), fused experts
    // `[hidden, inter, n]` / `[inter, hidden, n]`, one shared expert.
    let ffn_gate_inp = load_v41_weight(source, &p, "ffn_gate_inp")?;
    expect_shape(
        &ffn_gate_inp,
        &format!("{p}.ffn_gate_inp"),
        &[hidden, n_exp],
    )?;
    let exp_probs_b = source.load_tensor(&format!("{p}.exp_probs_b"))?;
    expect_shape(&exp_probs_b, &format!("{p}.exp_probs_b"), &[n_exp])?;
    let exp_probs_b_vl = source.try_load_tensor(&format!("{p}.exp_probs_b_vl"))?;
    if let Some(ref vl) = exp_probs_b_vl {
        expect_shape(vl, &format!("{p}.exp_probs_b_vl"), &[n_exp])?;
    }
    let ffn_gate_exps = load_v41_weight(source, &p, "ffn_gate_exps")?;
    expect_shape(
        &ffn_gate_exps,
        &format!("{p}.ffn_gate_exps"),
        &[hidden, inter, n_exp],
    )?;
    let ffn_up_exps = load_v41_weight(source, &p, "ffn_up_exps")?;
    expect_shape(
        &ffn_up_exps,
        &format!("{p}.ffn_up_exps"),
        &[hidden, inter, n_exp],
    )?;
    let ffn_down_exps = load_v41_weight(source, &p, "ffn_down_exps")?;
    expect_shape(
        &ffn_down_exps,
        &format!("{p}.ffn_down_exps"),
        &[inter, hidden, n_exp],
    )?;
    let ffn_gate_shexp = load_v41_weight(source, &p, "ffn_gate_shexp")?;
    expect_shape(
        &ffn_gate_shexp,
        &format!("{p}.ffn_gate_shexp"),
        &[hidden, inter],
    )?;
    let ffn_up_shexp = load_v41_weight(source, &p, "ffn_up_shexp")?;
    expect_shape(
        &ffn_up_shexp,
        &format!("{p}.ffn_up_shexp"),
        &[hidden, inter],
    )?;
    let ffn_down_shexp = load_v41_weight(source, &p, "ffn_down_shexp")?;
    expect_shape(
        &ffn_down_shexp,
        &format!("{p}.ffn_down_shexp"),
        &[inter, hidden],
    )?;

    // Hyper-connections: `hc_fn` GGUF `[mult*hidden, base]`,
    // `hc_base`/`[base]`, `hc_scale`/`[3]`, with
    // `base = mult*(mult+2)` (reference `Block`: `mix_hc = (2+hc)*hc`).
    let hc_flat = hc_mult
        .checked_mul(hidden)
        .ok_or_else(|| ModelError::ConfigError("V41 hc mult*hidden overflow".into()))?;
    let hc_total = hc_mult
        .checked_add(2)
        .and_then(|m| m.checked_mul(hc_mult))
        .ok_or_else(|| ModelError::ConfigError("V41 hc total rows overflow".into()))?;
    let load_hc = |kind: &str| -> ModelResult<(Tensor, Tensor, Tensor)> {
        let f = load_v41_weight(source, &p, &format!("hc_{kind}_fn"))?;
        expect_shape(&f, &format!("{p}.hc_{kind}_fn"), &[hc_flat, hc_total])?;
        let b = load_v41_weight(source, &p, &format!("hc_{kind}_base"))?;
        expect_shape(&b, &format!("{p}.hc_{kind}_base"), &[hc_total])?;
        let s = load_v41_weight(source, &p, &format!("hc_{kind}_scale"))?;
        expect_shape(&s, &format!("{p}.hc_{kind}_scale"), &[3])?;
        Ok((f, b, s))
    };
    let (hc_attn_fn, hc_attn_base, hc_attn_scale) = load_hc("attn")?;
    let (hc_ffn_fn, hc_ffn_base, hc_ffn_scale) = load_hc("ffn")?;

    Ok(DeepSeekV41Layer {
        attn_norm,
        ffn_norm,
        compress_ratio: ratio,
        is_kv_source,
        is_index_source,
        is_engram,
        attn_q_a,
        attn_q_b,
        attn_kv,
        attn_sinks,
        attn_output_a,
        attn_output_b,
        attn_q_a_norm,
        attn_kv_a_norm,
        compressor_kv,
        compressor_gate,
        compressor_norm,
        indexer_q_b,
        indexer_proj,
        indexer_k,
        indexer_k_norm,
        ffn_gate_inp,
        exp_probs_b,
        exp_probs_b_vl,
        ffn_gate_exps,
        ffn_up_exps,
        ffn_down_exps,
        ffn_gate_shexp,
        ffn_up_shexp,
        ffn_down_shexp,
        hc_attn_fn,
        hc_attn_base,
        hc_attn_scale,
        hc_ffn_fn,
        hc_ffn_base,
        hc_ffn_scale,
    })
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use crate::backend::cpu::CpuBackend;
    use crate::gguf::{GgmlType, GgufBuilder, MetadataArray, MetadataValue, TensorToWrite};
    use crate::model::loader::ModelLoader;
    use crate::model::{Architecture, Model};

    use super::*;

    const H: usize = 8;
    const E: usize = 8;
    const NH: usize = 2;
    const HD: usize = 4;
    const QL: usize = 4;
    const NE: usize = 4;
    const V: usize = 32;
    const MULT: usize = 2;
    const GROUPS: usize = 1;
    const OLORA: usize = 2;
    const IH: usize = 2;
    const ID: usize = 2;
    const WINDOW: usize = 4;
    const CTX: usize = 64;

    fn varied(n: usize) -> Vec<f32> {
        (0..n)
            .map(|i| ((i.wrapping_mul(2654435761) % 2000) as f32) / 1000.0 - 1.0)
            .collect()
    }

    fn f32_bytes(v: &[f32]) -> Vec<u8> {
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    fn u32s(vals: &[u32]) -> MetadataValue {
        MetadataValue::Array(MetadataArray {
            values: vals.iter().map(|&v| MetadataValue::Uint32(v)).collect(),
        })
    }

    /// Minimal 2-layer V41 GGUF: ratios `[0, 2]`, kv/index source `[1]`,
    /// engram `[1]`, empty DSpark list (Plan 2 runs without draft). All F32.
    fn write_v41_fixture(path: &std::path::Path, with_mtp: bool) {
        let hc_rows = MULT * H;
        let hc_mix = (2 + MULT) * MULT;
        let mut b = GgufBuilder::new()
            .version(3)
            .architecture("deepseek4")
            .metadata(
                "v41.source_repo",
                MetadataValue::String("deepseek-ai/DeepSeek-V4.1-Flash".into()),
            )
            .metadata("deepseek4.vocab_size", MetadataValue::Uint32(V as u32))
            .metadata(
                "deepseek4.embedding_length",
                MetadataValue::Uint32(H as u32),
            )
            .metadata("deepseek4.block_count", MetadataValue::Uint32(2))
            .metadata(
                "deepseek4.context_length",
                MetadataValue::Uint32(CTX as u32),
            )
            .metadata(
                "deepseek4.attention.layer_norm_rms_epsilon",
                MetadataValue::Float32(1e-6),
            )
            .metadata(
                "deepseek4.attention.head_count",
                MetadataValue::Uint32(NH as u32),
            )
            .metadata(
                "deepseek4.attention.key_length",
                MetadataValue::Uint32(HD as u32),
            )
            .metadata(
                "deepseek4.attention.value_length",
                MetadataValue::Uint32(HD as u32),
            )
            .metadata("deepseek4.rope.dimension_count", MetadataValue::Uint32(2))
            .metadata("deepseek4.expert_count", MetadataValue::Uint32(NE as u32))
            .metadata("deepseek4.expert_used_count", MetadataValue::Uint32(2))
            .metadata(
                "deepseek4.expert_feed_forward_length",
                MetadataValue::Uint32(E as u32),
            )
            .metadata("deepseek4.expert_shared_count", MetadataValue::Uint32(1))
            .metadata(
                "deepseek4.attention.sliding_window",
                MetadataValue::Uint32(WINDOW as u32),
            )
            .metadata("deepseek4.attention.compress_ratios", u32s(&[0, 2]))
            .metadata("deepseek4.attention.kv_source_layer_ids", u32s(&[1]))
            .metadata("deepseek4.attention.index_source_layer_ids", u32s(&[1]))
            .metadata(
                "deepseek4.attention.candidate_source_layer_id",
                MetadataValue::Uint32(0),
            )
            .metadata(
                "deepseek4.attention.candidate_topk_blocks",
                MetadataValue::Uint32(4),
            )
            .metadata(
                "deepseek4.attention.candidate_block_size",
                MetadataValue::Uint32(2),
            )
            .metadata(
                "deepseek4.attention.indexer.head_count",
                MetadataValue::Uint32(IH as u32),
            )
            .metadata(
                "deepseek4.attention.indexer.key_length",
                MetadataValue::Uint32(ID as u32),
            )
            .metadata(
                "deepseek4.attention.indexer.top_k",
                MetadataValue::Uint32(2),
            )
            .metadata(
                "deepseek4.attention.compress_rope_freq_base",
                MetadataValue::Float32(10000.0),
            )
            .metadata(
                "deepseek4.attention.output_group_count",
                MetadataValue::Uint32(GROUPS as u32),
            )
            .metadata(
                "deepseek4.attention.output_lora_rank",
                MetadataValue::Uint32(OLORA as u32),
            )
            .metadata("deepseek4.attention.engram_layer_ids", u32s(&[1]))
            .metadata("deepseek4.attention.dspark_target_layer_ids", u32s(&[]));
        let mut owned: Vec<(String, Vec<u64>, Vec<f32>)> = vec![
            (
                "token_embd".to_string(),
                vec![H as u64, V as u64],
                varied(H * V),
            ),
            ("output_norm".to_string(), vec![H as u64], varied(H)),
            (
                "output".to_string(),
                vec![H as u64, V as u64],
                varied(H * V),
            ),
        ];
        for layer in 0..2 {
            let p = format!("blk.{layer}");
            let t = |n: &str| format!("{p}.{n}");
            owned.extend([
                (t("attn_norm"), vec![H as u64], varied(H)),
                (t("attn_q_a"), vec![H as u64, QL as u64], varied(H * QL)),
                (t("attn_q_a_norm"), vec![QL as u64], varied(QL)),
                (
                    t("attn_q_b"),
                    vec![QL as u64, (NH * HD) as u64],
                    varied(QL * NH * HD),
                ),
                (t("attn_kv"), vec![H as u64, HD as u64], varied(H * HD)),
                (t("attn_kv_a_norm"), vec![HD as u64], varied(HD)),
                (t("attn_sinks"), vec![NH as u64], varied(NH)),
                (
                    t("attn_output_a"),
                    vec![(NH * HD / GROUPS) as u64, (GROUPS * OLORA) as u64],
                    varied(NH * HD * OLORA),
                ),
                (
                    t("attn_output_b"),
                    vec![(GROUPS * OLORA) as u64, H as u64],
                    varied(GROUPS * OLORA * H),
                ),
                (t("ffn_norm"), vec![H as u64], varied(H)),
                (t("ffn_gate_inp"), vec![H as u64, NE as u64], varied(H * NE)),
                (t("exp_probs_b"), vec![NE as u64], varied(NE)),
                (t("exp_probs_b_vl"), vec![NE as u64], varied(NE)),
                (
                    t("ffn_gate_exps"),
                    vec![H as u64, E as u64, NE as u64],
                    varied(H * E * NE),
                ),
                (
                    t("ffn_up_exps"),
                    vec![H as u64, E as u64, NE as u64],
                    varied(H * E * NE),
                ),
                (
                    t("ffn_down_exps"),
                    vec![E as u64, H as u64, NE as u64],
                    varied(E * H * NE),
                ),
                (t("ffn_gate_shexp"), vec![H as u64, E as u64], varied(H * E)),
                (t("ffn_up_shexp"), vec![H as u64, E as u64], varied(H * E)),
                (t("ffn_down_shexp"), vec![E as u64, H as u64], varied(E * H)),
                (
                    t("hc_attn_fn"),
                    vec![hc_rows as u64, hc_mix as u64],
                    varied(hc_rows * hc_mix),
                ),
                (t("hc_attn_base"), vec![hc_mix as u64], varied(hc_mix)),
                (t("hc_attn_scale"), vec![3], varied(3)),
                (
                    t("hc_ffn_fn"),
                    vec![hc_rows as u64, hc_mix as u64],
                    varied(hc_rows * hc_mix),
                ),
                (t("hc_ffn_base"), vec![hc_mix as u64], varied(hc_mix)),
                (t("hc_ffn_scale"), vec![3], varied(3)),
            ]);
            if layer == 1 {
                owned.extend([
                    (
                        t("attn_compressor_kv"),
                        vec![H as u64, HD as u64],
                        varied(H * HD),
                    ),
                    (
                        t("attn_compressor_gate"),
                        vec![H as u64, HD as u64],
                        varied(H * HD),
                    ),
                    (t("attn_compressor_norm"), vec![HD as u64], varied(HD)),
                    (
                        t("indexer.attn_q_b"),
                        vec![QL as u64, (IH * ID) as u64],
                        varied(QL * IH * ID),
                    ),
                    (t("indexer.proj"), vec![H as u64, IH as u64], varied(H * IH)),
                    (
                        t("indexer.attn_k"),
                        vec![HD as u64, ID as u64],
                        varied(HD * ID),
                    ),
                    (t("indexer.k_norm"), vec![ID as u64], varied(ID)),
                ]);
            }
        }
        if with_mtp {
            owned.push(("mtp.0.attn_norm".to_string(), vec![H as u64], varied(H)));
        }
        for (name, dims, values) in &owned {
            let bytes = f32_bytes(values);
            b = b.tensor(TensorToWrite::new(name, dims.clone(), GgmlType::F32, bytes));
        }
        b.write_to_file(path).unwrap();
    }

    fn load_fixture(with_mtp: bool) -> (tempfile::TempDir, ModelLoader) {
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("v41tiny.gguf");
        write_v41_fixture(&path, with_mtp);
        let loader = ModelLoader::load(&path).unwrap();
        assert_eq!(loader.architecture(), Architecture::DeepSeekV41);
        (dir, loader)
    }

    #[test]
    fn scaffold_loads_two_layers_and_stubs_engram() {
        let (_dir, loader) = load_fixture(false);
        let model = build_deepseek_v41_model(&loader).unwrap();
        assert_eq!(model.layers.len(), 2);
        assert!(model.engram_stubbed);
        assert_eq!(model.q_lora_rank, QL);
        assert_eq!(model.hc_mult, MULT);

        let dense = &model.layers[0];
        assert_eq!(dense.compress_ratio, 0);
        assert!(!dense.is_kv_source);
        assert!(!dense.is_index_source);
        assert!(!dense.is_engram);
        assert!(dense.compressor_kv.is_none());
        assert!(dense.indexer_q_b.is_none());

        let comp = &model.layers[1];
        assert_eq!(comp.compress_ratio, 2);
        assert!(comp.is_kv_source);
        assert!(comp.is_index_source);
        assert!(comp.is_engram);
        assert!(comp.compressor_kv.is_some());
        assert!(comp.compressor_gate.is_some());
        assert!(comp.indexer_k.is_some());

        let cache = model.create_cache().unwrap();
        assert_eq!(cache.layers.len(), 2);
        assert_eq!(cache.layers[0].window_size, WINDOW);
        assert_eq!(cache.layers[0].compress_slots, 0);
        assert_eq!(cache.layers[1].compress_slots, CTX / 2 + 1);
        assert_eq!(cache.max_seq_len, CTX);
    }

    #[test]
    fn forward_errors_naming_task5() {
        let (_dir, loader) = load_fixture(false);
        let model = build_deepseek_v41_model(&loader).unwrap();
        let backend = Arc::new(CpuBackend::new());
        let mut ctx = model.create_context(backend);
        let err = model.forward(&[1, 2, 3], &mut ctx).unwrap_err();
        assert!(err.to_string().contains("Task 5"), "got: {err}");
        let err = model.hidden_states(&[1], &mut ctx).unwrap_err();
        assert!(err.to_string().contains("Task 5"), "got: {err}");
    }

    #[test]
    fn builder_refuses_mtp_tensors() {
        let (_dir, loader) = load_fixture(true);
        let err = build_deepseek_v41_model(&loader).unwrap_err();
        assert!(err.to_string().contains("DSpark"), "got: {err}");
    }

    #[test]
    fn builder_rejects_non_v41_architecture() {
        use crate::model::ModelSource;
        use crate::tensor::Tensor;
        struct WrongArch {
            config: ModelConfig,
        }
        impl ModelSource for WrongArch {
            fn config(&self) -> &ModelConfig {
                &self.config
            }
            fn config_mut(&mut self) -> &mut ModelConfig {
                &mut self.config
            }
            fn architecture(&self) -> Architecture {
                Architecture::DeepSeekV2
            }
            fn load_tensor(&self, name: &str) -> ModelResult<Tensor> {
                Err(ModelError::MissingTensor(name.into()))
            }
            fn try_load_tensor(&self, _name: &str) -> ModelResult<Option<Tensor>> {
                Ok(None)
            }
        }
        let src = WrongArch {
            config: ModelConfig::default(),
        };
        let err = build_deepseek_v41_model(&src).unwrap_err();
        assert!(matches!(err, ModelError::ConfigError(_)), "got: {err}");
        assert!(err.to_string().contains("DeepSeekV41"), "got: {err}");
    }

    // Task 4 (TDD RED): routed weighted sum + shared add through the
    // `ExpertExecutor` trait, checked against hand-computed SwiGLU values
    // AND against sequential per-expert forwards + a manual reduce.
    #[test]
    fn local_executor_matches_sequential_experts() {
        use crate::model::moe::{ExpertExecutor, MoeExpert};
        let backend = CpuBackend::new();
        // GGUF [in, out] column-contiguous: W[i,j] = data[i + j*in].
        let ident = [1.0f32, 0.0, 0.0, 1.0];
        let twice = [2.0f32, 0.0, 0.0, 2.0];
        let mk = |g: &[f32], u: &[f32], d: &[f32]| MoeExpert {
            gate_proj: Tensor::from_f32(g, vec![2, 2]).unwrap(),
            up_proj: Tensor::from_f32(u, vec![2, 2]).unwrap(),
            down_proj: Tensor::from_f32(d, vec![2, 2]).unwrap(),
            use_gelu: false,
            swiglu_limit: 0.0,
        };
        let experts = vec![mk(&ident, &ident, &ident), mk(&ident, &twice, &ident)];
        let shared = mk(&ident, &ident, &twice);
        let exec = LocalExpertExecutor {
            experts: &experts,
            shared: &shared,
            backend: &backend,
        };
        let x = [1.0f32, 2.0];
        let got = exec.run_experts(&x, &[0, 1], &[0.25, 0.75]).unwrap();
        let silu = |v: f32| v / (1.0 + (-v).exp());
        // Expert 0: silu(x)*x; expert 1: silu(x)*2x; shared: 2*silu(x)*x.
        let expect = [
            0.25 * silu(1.0) + 0.75 * silu(1.0) * 2.0 + 2.0 * silu(1.0),
            0.25 * silu(2.0) * 2.0 + 0.75 * silu(2.0) * 4.0 + 2.0 * silu(2.0) * 2.0,
        ];
        assert!(
            (got[0] - expect[0]).abs() < 1e-5,
            "got {got:?}, want {expect:?}"
        );
        assert!(
            (got[1] - expect[1]).abs() < 1e-5,
            "got {got:?}, want {expect:?}"
        );
        // Cross-check: sequential per-expert forwards + manual reduce.
        let x_t = Tensor::from_f32(&x, vec![2]).unwrap();
        let a = experts[0].forward(&x_t, &backend).unwrap();
        let b = experts[1].forward(&x_t, &backend).unwrap();
        let s = shared.forward(&x_t, &backend).unwrap();
        let (a, b, s) = (
            a.as_f32().unwrap(),
            b.as_f32().unwrap(),
            s.as_f32().unwrap(),
        );
        for i in 0..2 {
            let seq = 0.25 * a[i] + 0.75 * b[i] + s[i];
            assert!(
                (got[i] - seq).abs() < 1e-6,
                "position {i}: got {}, sequential {seq}",
                got[i]
            );
        }
    }

    // Task 4 (TDD RED): the routing bias steers SELECTION only — the
    // returned weights are the unbiased raw scores (then norm + scale).
    #[test]
    fn router_bias_picks_not_weights() {
        // Zero router: every logit is 0, every raw score is sqrt(ln 2).
        let router = vec![0.0f32; 2 * 4]; // hidden=2, n_exp=4, expert-major
        let bias = vec![0.0, 0.0, 10.0, 0.0];
        let (idx, weights) = v41_route(&[1.0, -1.0], &router, &bias, 2).unwrap();
        assert!(
            idx.contains(&2),
            "bias must steer selection to expert 2, got {idx:?}"
        );
        // Equal raw scores s: norm over top-2 then x1.5 -> 0.75 each.
        let s = (2.0f32).ln().sqrt();
        let expect = s / (2.0 * s + 1e-20) * 1.5;
        assert_eq!(weights.len(), 2);
        for &w in &weights {
            assert!(
                (w - expect).abs() < 1e-5,
                "weight {w} must equal the unbiased score {expect}"
            );
        }
        // A bias-folded weight would carry the +10; unbiased weights stay < 1.
        assert!(weights.iter().all(|&w| w < 1.0), "got {weights:?}");
    }

    // Task 4 (TDD RED): V41 experts carry the pinned clamp (limit 10) —
    // `up` clamps both sides, `gate` above only — verified through the
    // fused-split path that attaches the limit.
    #[test]
    fn swiglu_limit_clamps_up_both_sides_gate_above_only() {
        let backend = CpuBackend::new();
        assert_eq!(V41_SWIGLU_LIMIT, 10.0);
        // One expert, hidden=2, inter=2: gate maps x -> [x0, 0], up/down
        // identity. GGUF [in, out] column-contiguous.
        let gate_fused = Tensor::from_f32(&[1.0, 0.0, 0.0, 0.0], vec![2, 2, 1]).unwrap();
        let up_fused = Tensor::from_f32(&[1.0, 0.0, 0.0, 1.0], vec![2, 2, 1]).unwrap();
        let down_fused = Tensor::from_f32(&[1.0, 0.0, 0.0, 1.0], vec![2, 2, 1]).unwrap();
        let experts = v41_split_experts(&gate_fused, &up_fused, &down_fused, 1, "test").unwrap();
        assert_eq!(experts.len(), 1);
        assert_eq!(experts[0].swiglu_limit, 10.0);
        let o = experts[0]
            .forward(
                &Tensor::from_f32(&[20.0, -20.0], vec![2]).unwrap(),
                &backend,
            )
            .unwrap();
        let o = o.as_f32().unwrap();
        let silu = |v: f32| v / (1.0 + (-v).exp());
        // gate [20,0] -> [10,0]; up [20,-20] -> [10,-10].
        assert!((o[0] - silu(10.0) * 10.0).abs() < 1e-3, "got {}", o[0]);
        assert!((o[1] - silu(0.0) * -10.0).abs() < 1e-3, "got {}", o[1]);
        // Gate asymmetry: gate maps x -> [-x0, 0], so -20 must pass
        // through UNCLAMPED (max-only clamp).
        let neg_gate = Tensor::from_f32(&[-1.0, 0.0, 0.0, 0.0], vec![2, 2, 1]).unwrap();
        let neg = v41_split_experts(&neg_gate, &up_fused, &down_fused, 1, "test").unwrap();
        let g = neg[0]
            .forward(
                &Tensor::from_f32(&[20.0, -20.0], vec![2]).unwrap(),
                &backend,
            )
            .unwrap();
        let g = g.as_f32().unwrap();
        assert!(
            (g[0] - silu(-20.0) * 10.0).abs() < 1e-3,
            "negative gate must pass unclamped: got {}",
            g[0]
        );
    }

    // Task 4 layer wiring: `moe_forward` routes through the built layer's
    // own `ffn_gate_inp`/`exp_probs_b` and returns a finite hidden vector.
    // Top-k rides the caller (the fixture's `expert_used_count` = 2).
    #[test]
    fn moe_forward_smoke_on_fixture_layer() {
        let (_dir, loader) = load_fixture(false);
        let model = build_deepseek_v41_model(&loader).unwrap();
        let backend = CpuBackend::new();
        let x = vec![0.1f32; H];
        let out = model.layers[0].moe_forward(0, &x, 2, &backend).unwrap();
        assert_eq!(out.len(), H);
        assert!(
            out.iter().all(|v| v.is_finite()),
            "moe_forward must return finite values, got {out:?}"
        );
        // top_k = 0 is refused loudly, never a silent empty sum.
        let err = model.layers[0].moe_forward(0, &x, 0, &backend).unwrap_err();
        assert!(err.to_string().contains("top_k"), "got: {err}");
    }
}
