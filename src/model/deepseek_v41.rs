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
//! `hc_ffn_{fn,base,scale}`; globals `token_embd.weight`,
//! `output_norm.weight`, `output.weight`. There are no `output_hc_*`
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

use crate::model::error::{ModelError, ModelResult};
use crate::model::layers::{Linear, RMSNorm};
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
    /// LM head (`output.weight`).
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

/// DSpark/MTP checkpoint namespace probes. The reference stores every
/// DSpark draft stage under `mtp.*`; Plan 2 runs without draft, so any
/// hit refuses the load loudly. The exact per-tensor MTP inventory lands
/// with the Plan 5 converter — extend this list then, never silently
/// accept a draft-carrying file before that.
const MTP_PROBE_TENSORS: &[&str] = &[
    "mtp.embed.weight",
    "mtp.head.weight",
    "mtp.0.attn_norm.weight",
    "mtp.0.ffn_norm.weight",
];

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
    let hc_probe = source.load_tensor("blk.0.hc_attn_base.weight")?;
    let hc_mult = solve_hc_mult(hc_probe.numel(), "blk.0.hc_attn_base.weight")?;
    if hc_mult > 64 {
        return Err(ModelError::InvalidMetadata {
            key: "deepseek4.hyper_connection.count".into(),
            message: format!("hc mult {hc_mult} exceeds V41 builder cap 64"),
        });
    }

    let token_embd = source.load_tensor("token_embd.weight")?;
    expect_shape(
        &token_embd,
        "token_embd.weight",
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
                    name: format!("blk.{layer_idx}.attn_q_a.weight"),
                    expected: vec![config.hidden_size, first],
                    got: layer.attn_q_a.shape().to_vec(),
                });
            }
        }
        layers.push(layer);
    }
    let q_lora_rank = q_lora_rank
        .ok_or_else(|| ModelError::ConfigError("V41 derived an empty Q-LoRA rank".into()))?;

    let output_norm = RMSNorm::new(source.load_tensor("output_norm.weight")?, config.norm_eps)?;
    expect_shape(
        &output_norm.weight,
        "output_norm.weight",
        &[config.hidden_size],
    )?;
    let lm_weight = source.load_tensor("output.weight")?;
    let output_weight = Linear::new(lm_weight, None)?;
    if output_weight.in_features != config.hidden_size
        || output_weight.out_features != config.vocab_size
    {
        return Err(ModelError::TensorShapeMismatch {
            name: "output.weight".into(),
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

    let attn_norm = RMSNorm::new(
        load_v41_weight(source, &p, "attn_norm.weight")?,
        config.norm_eps,
    )?;
    expect_shape(
        &attn_norm.weight,
        &format!("{p}.attn_norm.weight"),
        &[hidden],
    )?;
    let ffn_norm = RMSNorm::new(
        load_v41_weight(source, &p, "ffn_norm.weight")?,
        config.norm_eps,
    )?;
    expect_shape(&ffn_norm.weight, &format!("{p}.ffn_norm.weight"), &[hidden])?;

    // Attention core (every layer): shapes from the reference `Attention`
    // constructor (`wq_a`: dim -> q_lora; `wq_b`: q_lora ->
    // heads*head_dim; `wkv`: dim -> head_dim; grouped `wo_a`/`wo_b`).
    let attn_q_a = load_v41_weight(source, &p, "attn_q_a.weight")?;
    // GGUF `[hidden, q_lora]`: the rank is the SECOND axis (the Q-LoRA
    // rank rides no V41 metadata key, so the checkpoint shape is the
    // source of truth).
    let q_lora = attn_q_a.shape().get(1).copied().unwrap_or(0);
    expect_shape(
        &attn_q_a,
        &format!("{p}.attn_q_a.weight"),
        &[hidden, q_lora],
    )?;
    let attn_q_b = load_v41_weight(source, &p, "attn_q_b.weight")?;
    let heads_x_hd = heads
        .checked_mul(head_dim)
        .ok_or_else(|| ModelError::ConfigError("V41 heads*head_dim overflow".into()))?;
    expect_shape(
        &attn_q_b,
        &format!("{p}.attn_q_b.weight"),
        &[q_lora, heads_x_hd],
    )?;
    let attn_kv = load_v41_weight(source, &p, "attn_kv.weight")?;
    expect_shape(
        &attn_kv,
        &format!("{p}.attn_kv.weight"),
        &[hidden, head_dim],
    )?;
    let attn_sinks = load_v41_weight(source, &p, "attn_sinks.weight")?;
    expect_shape(&attn_sinks, &format!("{p}.attn_sinks.weight"), &[heads])?;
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
    let attn_output_a = load_v41_weight(source, &p, "attn_output_a.weight")?;
    expect_shape(
        &attn_output_a,
        &format!("{p}.attn_output_a.weight"),
        &[groups_x_hd, groups_x_lora],
    )?;
    let attn_output_b = load_v41_weight(source, &p, "attn_output_b.weight")?;
    expect_shape(
        &attn_output_b,
        &format!("{p}.attn_output_b.weight"),
        &[groups_x_lora, hidden],
    )?;
    let attn_q_a_norm = load_v41_weight(source, &p, "attn_q_a_norm.weight")?;
    expect_shape(
        &attn_q_a_norm,
        &format!("{p}.attn_q_a_norm.weight"),
        &[q_lora],
    )?;
    let attn_kv_a_norm = load_v41_weight(source, &p, "attn_kv_a_norm.weight")?;
    expect_shape(
        &attn_kv_a_norm,
        &format!("{p}.attn_kv_a_norm.weight"),
        &[head_dim],
    )?;

    // Compressor (kv_source layers only; gate only on ratio-2
    // compressing layers — ratio-1 Reuse sources pool gateless, matching
    // the reference `Compressor` which builds `wgate` iff ratio > 1).
    let (compressor_kv, compressor_gate, compressor_norm) = if is_kv_source {
        let kv = load_v41_weight(source, &p, "attn_compressor_kv.weight")?;
        expect_shape(
            &kv,
            &format!("{p}.attn_compressor_kv.weight"),
            &[hidden, head_dim],
        )?;
        let gate = if ratio == 2 {
            let g = load_v41_weight(source, &p, "attn_compressor_gate.weight")?;
            expect_shape(
                &g,
                &format!("{p}.attn_compressor_gate.weight"),
                &[hidden, head_dim],
            )?;
            Some(g)
        } else {
            None
        };
        let norm = load_v41_weight(source, &p, "attn_compressor_norm.weight")?;
        expect_shape(
            &norm,
            &format!("{p}.attn_compressor_norm.weight"),
            &[head_dim],
        )?;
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
        let qb = load_v41_weight(source, &p, "indexer.attn_q_b.weight")?;
        expect_shape(
            &qb,
            &format!("{p}.indexer.attn_q_b.weight"),
            &[q_lora, heads_x_idim],
        )?;
        // Cross-check the shared Q-LoRA rank derivation: the indexer's
        // input dim must equal layer 0's `attn_q_a` output dim. (Layer 0
        // builds first, so by the time a later layer disagrees the
        // builder's cross-check below already pins the rank; this names
        // the offending tensor directly.)
        let proj = load_v41_weight(source, &p, "indexer.proj.weight")?;
        expect_shape(
            &proj,
            &format!("{p}.indexer.proj.weight"),
            &[hidden, v41.index_n_heads],
        )?;
        if is_kv_source {
            let k = load_v41_weight(source, &p, "indexer.attn_k.weight")?;
            expect_shape(
                &k,
                &format!("{p}.indexer.attn_k.weight"),
                &[head_dim, v41.index_head_dim],
            )?;
            let kn = load_v41_weight(source, &p, "indexer.k_norm.weight")?;
            expect_shape(
                &kn,
                &format!("{p}.indexer.k_norm.weight"),
                &[v41.index_head_dim],
            )?;
            (Some(qb), Some(proj), Some(k), Some(kn))
        } else {
            (Some(qb), Some(proj), None, None)
        }
    } else {
        (None, None, None, None)
    };

    // MoE (every layer): router + bias (Task 4), fused experts
    // `[hidden, inter, n]` / `[inter, hidden, n]`, one shared expert.
    let ffn_gate_inp = load_v41_weight(source, &p, "ffn_gate_inp.weight")?;
    expect_shape(
        &ffn_gate_inp,
        &format!("{p}.ffn_gate_inp.weight"),
        &[hidden, n_exp],
    )?;
    let exp_probs_b = source.load_tensor(&format!("{p}.exp_probs_b.bias"))?;
    expect_shape(&exp_probs_b, &format!("{p}.exp_probs_b.bias"), &[n_exp])?;
    let exp_probs_b_vl = source.try_load_tensor(&format!("{p}.exp_probs_b_vl.bias"))?;
    if let Some(ref vl) = exp_probs_b_vl {
        expect_shape(vl, &format!("{p}.exp_probs_b_vl.bias"), &[n_exp])?;
    }
    let ffn_gate_exps = load_v41_weight(source, &p, "ffn_gate_exps.weight")?;
    expect_shape(
        &ffn_gate_exps,
        &format!("{p}.ffn_gate_exps.weight"),
        &[hidden, inter, n_exp],
    )?;
    let ffn_up_exps = load_v41_weight(source, &p, "ffn_up_exps.weight")?;
    expect_shape(
        &ffn_up_exps,
        &format!("{p}.ffn_up_exps.weight"),
        &[hidden, inter, n_exp],
    )?;
    let ffn_down_exps = load_v41_weight(source, &p, "ffn_down_exps.weight")?;
    expect_shape(
        &ffn_down_exps,
        &format!("{p}.ffn_down_exps.weight"),
        &[inter, hidden, n_exp],
    )?;
    let ffn_gate_shexp = load_v41_weight(source, &p, "ffn_gate_shexp.weight")?;
    expect_shape(
        &ffn_gate_shexp,
        &format!("{p}.ffn_gate_shexp.weight"),
        &[hidden, inter],
    )?;
    let ffn_up_shexp = load_v41_weight(source, &p, "ffn_up_shexp.weight")?;
    expect_shape(
        &ffn_up_shexp,
        &format!("{p}.ffn_up_shexp.weight"),
        &[hidden, inter],
    )?;
    let ffn_down_shexp = load_v41_weight(source, &p, "ffn_down_shexp.weight")?;
    expect_shape(
        &ffn_down_shexp,
        &format!("{p}.ffn_down_shexp.weight"),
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
        let f = load_v41_weight(source, &p, &format!("hc_{kind}_fn.weight"))?;
        expect_shape(
            &f,
            &format!("{p}.hc_{kind}_fn.weight"),
            &[hc_flat, hc_total],
        )?;
        let b = load_v41_weight(source, &p, &format!("hc_{kind}_base.weight"))?;
        expect_shape(&b, &format!("{p}.hc_{kind}_base.weight"), &[hc_total])?;
        let s = load_v41_weight(source, &p, &format!("hc_{kind}_scale.weight"))?;
        expect_shape(&s, &format!("{p}.hc_{kind}_scale.weight"), &[3])?;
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
                "token_embd.weight".to_string(),
                vec![H as u64, V as u64],
                varied(H * V),
            ),
            ("output_norm.weight".to_string(), vec![H as u64], varied(H)),
            (
                "output.weight".to_string(),
                vec![H as u64, V as u64],
                varied(H * V),
            ),
        ];
        for layer in 0..2 {
            let p = format!("blk.{layer}");
            let t = |n: &str| format!("{p}.{n}");
            owned.extend([
                (t("attn_norm.weight"), vec![H as u64], varied(H)),
                (
                    t("attn_q_a.weight"),
                    vec![H as u64, QL as u64],
                    varied(H * QL),
                ),
                (t("attn_q_a_norm.weight"), vec![QL as u64], varied(QL)),
                (
                    t("attn_q_b.weight"),
                    vec![QL as u64, (NH * HD) as u64],
                    varied(QL * NH * HD),
                ),
                (
                    t("attn_kv.weight"),
                    vec![H as u64, HD as u64],
                    varied(H * HD),
                ),
                (t("attn_kv_a_norm.weight"), vec![HD as u64], varied(HD)),
                (t("attn_sinks.weight"), vec![NH as u64], varied(NH)),
                (
                    t("attn_output_a.weight"),
                    vec![(NH * HD / GROUPS) as u64, (GROUPS * OLORA) as u64],
                    varied(NH * HD * OLORA),
                ),
                (
                    t("attn_output_b.weight"),
                    vec![(GROUPS * OLORA) as u64, H as u64],
                    varied(GROUPS * OLORA * H),
                ),
                (t("ffn_norm.weight"), vec![H as u64], varied(H)),
                (
                    t("ffn_gate_inp.weight"),
                    vec![H as u64, NE as u64],
                    varied(H * NE),
                ),
                (t("exp_probs_b.bias"), vec![NE as u64], varied(NE)),
                (t("exp_probs_b_vl.bias"), vec![NE as u64], varied(NE)),
                (
                    t("ffn_gate_exps.weight"),
                    vec![H as u64, E as u64, NE as u64],
                    varied(H * E * NE),
                ),
                (
                    t("ffn_up_exps.weight"),
                    vec![H as u64, E as u64, NE as u64],
                    varied(H * E * NE),
                ),
                (
                    t("ffn_down_exps.weight"),
                    vec![E as u64, H as u64, NE as u64],
                    varied(E * H * NE),
                ),
                (
                    t("ffn_gate_shexp.weight"),
                    vec![H as u64, E as u64],
                    varied(H * E),
                ),
                (
                    t("ffn_up_shexp.weight"),
                    vec![H as u64, E as u64],
                    varied(H * E),
                ),
                (
                    t("ffn_down_shexp.weight"),
                    vec![E as u64, H as u64],
                    varied(E * H),
                ),
                (
                    t("hc_attn_fn.weight"),
                    vec![hc_rows as u64, hc_mix as u64],
                    varied(hc_rows * hc_mix),
                ),
                (
                    t("hc_attn_base.weight"),
                    vec![hc_mix as u64],
                    varied(hc_mix),
                ),
                (t("hc_attn_scale.weight"), vec![3], varied(3)),
                (
                    t("hc_ffn_fn.weight"),
                    vec![hc_rows as u64, hc_mix as u64],
                    varied(hc_rows * hc_mix),
                ),
                (t("hc_ffn_base.weight"), vec![hc_mix as u64], varied(hc_mix)),
                (t("hc_ffn_scale.weight"), vec![3], varied(3)),
            ]);
            if layer == 1 {
                owned.extend([
                    (
                        t("attn_compressor_kv.weight"),
                        vec![H as u64, HD as u64],
                        varied(H * HD),
                    ),
                    (
                        t("attn_compressor_gate.weight"),
                        vec![H as u64, HD as u64],
                        varied(H * HD),
                    ),
                    (
                        t("attn_compressor_norm.weight"),
                        vec![HD as u64],
                        varied(HD),
                    ),
                    (
                        t("indexer.attn_q_b.weight"),
                        vec![QL as u64, (IH * ID) as u64],
                        varied(QL * IH * ID),
                    ),
                    (
                        t("indexer.proj.weight"),
                        vec![H as u64, IH as u64],
                        varied(H * IH),
                    ),
                    (
                        t("indexer.attn_k.weight"),
                        vec![HD as u64, ID as u64],
                        varied(HD * ID),
                    ),
                    (t("indexer.k_norm.weight"), vec![ID as u64], varied(ID)),
                ]);
            }
        }
        if with_mtp {
            owned.push((
                "mtp.0.attn_norm.weight".to_string(),
                vec![H as u64],
                varied(H),
            ));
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
}
