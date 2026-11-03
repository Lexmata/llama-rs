//! GPU-accelerated inference engine for Qwen3Next and similar architectures.
//!
//! - Attention layers: fully on GPU (QKV projections, QK norm, partial/full
//!   RoPE, GPU KV cache, attention, optional gating, output projection)
//! - DeltaNet layers: fully on GPU (matmul projections + fused CUDA kernels)
//! - MoE layers: router on GPU, active expert weights streamed from CPU,
//!   SwiGLU computed on GPU, weighted accumulation on GPU
//! - Dense FFN: fully on GPU

use cudarc::driver::{CudaContext, CudaSlice, CudaStream, LaunchConfig};
use std::sync::Arc;

use crate::backend::cpu::CpuBackend;
use crate::backend::cpu::simd;
use crate::backend::{BackendError, BackendResult};
use crate::model::layers::{AttentionLayer, FfnLayer, TransformerLayer};
use crate::model::{LlamaModel, ModelConfig, ModelSource};
use crate::tensor::{DType, Tensor};

use super::dequant_weights::GpuWeightStore;
use super::kernels::CudaKernels;

pub struct GpuOnlyInference {
    #[allow(dead_code)]
    ctx: Arc<CudaContext>,
    stream: Arc<CudaStream>,
    kernels: CudaKernels,
    weights: GpuWeightStore,
    config: InferenceConfig,
    pos: usize,
    // GPU scratch buffers
    hidden: CudaSlice<f32>,
    hidden_norm: CudaSlice<f32>,
    residual: CudaSlice<f32>,
    ffn_gate: CudaSlice<f32>,
    ffn_up: CudaSlice<f32>,
    ffn_down: CudaSlice<f32>,
    logits: CudaSlice<f32>,
    // Host token embedding table (rows copied to the device per token)
    embeddings: HostEmbedding,
    // Host scratch row for `embed_token`
    embed_row: Vec<f32>,
    // Owned model layers (for MoE expert weights and the Mamba CPU path).
    // Empty for an engine built by `from_source`, which keeps only `layer_meta`.
    layers: Vec<TransformerLayer>,
    // Per-layer shape/flags the forward pass needs (no host weights)
    layer_meta: Vec<LayerMeta>,
    // Built without the LM head (`GpuOnlyOptions::hidden_only`)
    hidden_only: bool,
    // Built with bf16-resident weights (`GpuOnlyOptions::keep_bf16`): the
    // prompt is prefilled in chunks of `PREFILL_CHUNK` tokens.
    keep_bf16: bool,
    // `PREFILL_CHUNK`-row scratch for chunked prefill, allocated on first use.
    chunk: Option<ChunkBufs>,
    // KV cache capacity in positions
    max_seq_len: usize,
    // CPU backend for running attention forward passes
    cpu_backend: CpuBackend,
    // GPU KV caches [num_kv_heads * max_seq_len * key_length]
    gpu_k_caches: Vec<Option<CudaSlice<f32>>>,
    gpu_v_caches: Vec<Option<CudaSlice<f32>>>,
    // GPU attention scratch buffers
    attn_q_raw: CudaSlice<f32>,
    attn_k: CudaSlice<f32>,
    attn_v: CudaSlice<f32>,
    attn_q_proper: CudaSlice<f32>,
    attn_gate: CudaSlice<f32>,
    attn_out: CudaSlice<f32>,
    // Ones buffer reused as the (weightless) norm weight for Gemma 4 V-normalization.
    v_norm_ones: CudaSlice<f32>,
    // hidden_size scratch for the Gemma post-norm sandwich + output scale.
    gemma_scratch: CudaSlice<f32>,
    // Recurrent config (DeltaNet or Mamba)
    deltanet_config: Option<crate::model::deltanet::RecurrentConfig>,
    // DeltaNet GPU state buffers (conv_state + ssm_state per DeltaNet layer)
    dn_conv_states: Vec<Option<CudaSlice<f32>>>,
    dn_ssm_states: Vec<Option<CudaSlice<f32>>>,
    // DeltaNet scratch buffers
    dn_qkv: Option<CudaSlice<f32>>,
    dn_gate_z: Option<CudaSlice<f32>>,
    dn_ba: Option<CudaSlice<f32>>,
    dn_conv_out: Option<CudaSlice<f32>>,
    dn_recurrent_out: Option<CudaSlice<f32>>,
    // DeltaNet config buffer on GPU: [num_v_heads, num_k_heads, head_v_dim, head_k_dim, kv_ratio, d_inner, qkv_dim]
    dn_config_gpu: Option<CudaSlice<i32>>,
    // Whether DeltaNet uses separate beta/alpha projections (Qwen3.5) vs combined
    dn_ba_separate: bool,
    dn_beta_tmp: Option<CudaSlice<f32>>,
    dn_alpha_tmp: Option<CudaSlice<f32>>,
    // MoE scratch buffers
    moe_hidden: CudaSlice<f32>,
    moe_expert_out: CudaSlice<f32>,
    moe_expert_gate: CudaSlice<f32>,
    moe_expert_up: CudaSlice<f32>,
    moe_expert_down: CudaSlice<f32>,
    // Per-layer flag: true if this layer has full attention
    has_gpu_attention: Vec<bool>,
    // Per-layer flag: true if this layer is DeltaNet
    is_deltanet: Vec<bool>,
    // Per-layer flag: true if this layer is Mamba SSM
    is_mamba: Vec<bool>,
    // Per-layer Mamba recurrent states (CPU-side, since Mamba is inherently sequential)
    mamba_states: Vec<Option<crate::model::deltanet::RecurrentLayerState>>,
    // Per-layer flag: true if this layer is Mamba2 SSD
    is_mamba2: Vec<bool>,
    // Mamba2 GPU state buffers (conv ring buffer + ssm state per Mamba2 layer)
    m2_conv_states: Vec<Option<CudaSlice<f32>>>,
    m2_ssm_states: Vec<Option<CudaSlice<f32>>>,
    // Mamba2 scratch buffers
    m2_in_proj: Option<CudaSlice<f32>>,
    m2_xbc: Option<CudaSlice<f32>>,
    m2_conv_out: Option<CudaSlice<f32>>,
    m2_y: Option<CudaSlice<f32>>,
    m2_y_normed: Option<CudaSlice<f32>>,
    // Mamba2 config buffer on GPU: [n_heads, head_dim, d_state, n_groups, d_inner, has_d]
    m2_config_gpu: Option<CudaSlice<i32>>,
}

#[derive(Clone)]
struct InferenceConfig {
    hidden_size: usize,
    intermediate_size: usize,
    num_layers: usize,
    norm_eps: f32,
    freq_base: f32,
    freq_scale: f32,
    expert_intermediate: usize,
}

/// Options for [`GpuOnlyInference::from_source`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GpuOnlyOptions {
    /// Keep 2-D BF16 matmul weights bf16 on the device (bf16 matvec
    /// kernels) instead of widening them to f32.
    pub keep_bf16: bool,
    /// Hidden states only: `output.weight` is never loaded, and a BF16 token
    /// embedding stays on the host, one row converted per token.
    /// [`GpuOnlyInference::forward`] is unavailable; use
    /// [`GpuOnlyInference::last_hidden`].
    pub hidden_only: bool,
}

/// Host-side token embedding table.
enum HostEmbedding {
    /// f32 rows, any input scale already applied.
    F32(Vec<f32>),
    /// Raw BF16 table (`[vocab, hidden]` row-major), converted one row at a
    /// time, then multiplied by `scale` when set.
    Bf16 { table: Tensor, scale: Option<f32> },
}

impl HostEmbedding {
    /// Write the `hidden_size` values of row `token_id` into `out`.
    fn row_into(&self, token_id: u32, hidden_size: usize, out: &mut [f32]) -> BackendResult<()> {
        let start = token_id as usize * hidden_size;
        let oob = |len: usize| {
            BackendError::InvalidArgument(format!(
                "token id {} is outside the embedding table ({} rows)",
                token_id,
                len / hidden_size.max(1)
            ))
        };
        match self {
            Self::F32(table) => {
                let row = table
                    .get(start..start + hidden_size)
                    .ok_or_else(|| oob(table.len()))?;
                out.copy_from_slice(row);
            }
            Self::Bf16 { table, scale } => {
                let bytes = table.data();
                let numel = bytes.len() / 2;
                let row = bytes
                    .get(start * 2..(start + hidden_size) * 2)
                    .ok_or_else(|| oob(numel))?;
                let s = scale.unwrap_or(1.0);
                for (o, c) in out.iter_mut().zip(row.as_chunks::<2>().0) {
                    *o = half::bf16::from_le_bytes(*c).to_f32() * s;
                }
            }
        }
        Ok(())
    }
}

/// The FFN variant of a layer, without its weights.
#[derive(Clone, Copy, Debug)]
enum FfnKind {
    Dense { use_gelu: bool },
    NoGate { use_gelu: bool },
    Moe,
    DeepSeekMoe,
    Identity,
}

/// Full-attention geometry and flags, without weights.
#[derive(Clone, Debug)]
struct AttnMeta {
    num_heads: usize,
    num_kv_heads: usize,
    key_length: usize,
    value_length: usize,
    q_out: usize,
    rope_dims: usize,
    rope_at_end: bool,
    scale: f32,
    use_neox: bool,
    has_gate: bool,
    has_q_norm: bool,
    has_k_norm: bool,
    normalize_v: bool,
}

/// What the forward pass needs to know about a layer, without its weights.
#[derive(Clone, Debug)]
struct LayerMeta {
    attn: Option<AttnMeta>,
    is_deltanet: bool,
    is_mamba: bool,
    is_mamba2: bool,
    ffn: FfnKind,
    use_parallel_residual: bool,
    has_post_attn_norm: bool,
    has_post_ffn_norm: bool,
    layer_output_scale: Option<f32>,
}

impl LayerMeta {
    fn of(layer: &TransformerLayer) -> Self {
        let attn = layer.attention().map(|a| AttnMeta {
            num_heads: a.num_heads,
            num_kv_heads: a.num_kv_heads,
            key_length: a.key_length,
            value_length: a.value_length,
            q_out: a.wq.out_features,
            rope_dims: a.rope_dims,
            rope_at_end: a.rope_partial_at_end,
            scale: a.scale,
            use_neox: a.use_neox_rope,
            has_gate: a.has_attention_gate,
            has_q_norm: a.q_norm.is_some(),
            has_k_norm: a.k_norm.is_some(),
            normalize_v: a.normalize_v,
        });
        let ffn = match &layer.ffn_layer {
            FfnLayer::Dense(f) => FfnKind::Dense {
                use_gelu: f.use_gelu,
            },
            FfnLayer::NoGate(f) => FfnKind::NoGate {
                use_gelu: f.use_gelu,
            },
            FfnLayer::Moe(_) => FfnKind::Moe,
            FfnLayer::DeepSeekMoe(_) => FfnKind::DeepSeekMoe,
            FfnLayer::Identity => FfnKind::Identity,
        };
        Self {
            attn,
            is_deltanet: matches!(&layer.attn_layer, AttentionLayer::DeltaNet(_)),
            is_mamba: matches!(&layer.attn_layer, AttentionLayer::Mamba(_)),
            is_mamba2: matches!(&layer.attn_layer, AttentionLayer::Mamba2(_)),
            ffn,
            use_parallel_residual: layer.use_parallel_residual,
            has_post_attn_norm: layer.post_attn_norm.is_some(),
            has_post_ffn_norm: layer.post_ffn_norm.is_some(),
            layer_output_scale: layer.layer_output_scale,
        }
    }
}

/// Tokens per chunk in chunked prefill: every linear projection reads its
/// weight once per chunk (one batched matvec launch for all its rows).
pub const PREFILL_CHUNK: usize = 16;

const _: () = assert!(PREFILL_CHUNK <= super::kernels::MATVEC_BF16_MAX_T);

/// Row-major `[PREFILL_CHUNK, width]` scratch for chunked prefill. Each
/// buffer is `PREFILL_CHUNK` rows of its single-token twin on
/// [`GpuOnlyInference`].
struct ChunkBufs {
    hidden: CudaSlice<f32>,
    residual: CudaSlice<f32>,
    norm: CudaSlice<f32>,
    ffn_gate: CudaSlice<f32>,
    ffn_up: CudaSlice<f32>,
    ffn_act: CudaSlice<f32>,
    attn_q: CudaSlice<f32>,
    attn_k: CudaSlice<f32>,
    attn_v: CudaSlice<f32>,
    attn_qp: CudaSlice<f32>,
    attn_gate: CudaSlice<f32>,
    attn_out: CudaSlice<f32>,
    dn_qkv: CudaSlice<f32>,
    dn_conv_out: CudaSlice<f32>,
    dn_gate_z: CudaSlice<f32>,
    dn_beta: CudaSlice<f32>,
    dn_alpha: CudaSlice<f32>,
    dn_ba: CudaSlice<f32>,
    dn_out: CudaSlice<f32>,
    /// Host staging for the chunk's embedding rows.
    embed_host: Vec<f32>,
}

/// `(in, out)` of a linear weight, whichever form the store holds it in.
fn linear_dims(weights: &GpuWeightStore, name: &str) -> BackendResult<(usize, usize)> {
    let shape = if let Some(w) = weights.get_bf16(name) {
        &w.shape
    } else if let Some(w) = weights.get_quantized(name) {
        &w.shape
    } else if let Some(w) = weights.get(name) {
        &w.shape
    } else {
        return Err(BackendError::OperationFailed(format!("Missing {}", name)));
    };
    let k = shape.first().copied().unwrap_or(0);
    let n = shape.get(1).copied().unwrap_or(1);
    Ok((k, n))
}

/// Fail unless linear weight `name` maps `want_in` inputs to `want_out`
/// outputs (the chunk buffers use these as row strides).
fn expect_linear_dims(
    weights: &GpuWeightStore,
    name: &str,
    want_in: usize,
    want_out: usize,
) -> BackendResult<()> {
    let (k, n) = linear_dims(weights, name)?;
    if k != want_in || n != want_out {
        return Err(BackendError::OperationFailed(format!(
            "{}: shape [{}, {}], expected [{}, {}]",
            name, k, n, want_in, want_out
        )));
    }
    Ok(())
}

fn op_err(e: impl std::fmt::Display) -> BackendError {
    BackendError::OperationFailed(format!("{}", e))
}

// ---------------------------------------------------------------------------
// Free-standing GPU kernel helpers
// ---------------------------------------------------------------------------

/// Row-batched RMSNorm. `x_row_offset`/`out_row_offset` let one launch either
/// batch `n_rows` rows of two T-wide buffers in lockstep (both `0`, `n_rows`
/// rows) or normalize exactly row `r` of a T-wide input into a single-row
/// scratch output (`x_row_offset = r`, `out_row_offset = 0`, `n_rows = 1`) —
/// see the row-batched kernel doc comment in `kernels.rs` for the full
/// contract. Called only through [`norm_gpu_rows`]/[`norm_gpu`], which pick
/// this or [`layer_norm_gpu_rows`] by whether a bias weight exists, so the
/// single- and multi-row paths share one kernel and cannot drift (GLM-5.2
/// phase 6d, Task 2).
#[allow(clippy::too_many_arguments)]
pub(crate) fn rms_norm_gpu_rows(
    kernels: &CudaKernels,
    weights: &GpuWeightStore,
    stream: &Arc<CudaStream>,
    hidden_size: usize,
    norm_eps: f32,
    weight_name: &str,
    x_row_offset: usize,
    out_row_offset: usize,
    n_rows: usize,
    x: &CudaSlice<f32>,
    out: &mut CudaSlice<f32>,
) -> BackendResult<()> {
    let weight = weights
        .get(weight_name)
        .ok_or_else(|| BackendError::OperationFailed(format!("Missing {}", weight_name)))?;

    let config = LaunchConfig {
        grid_dim: (1, n_rows as u32, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 256 * 4,
    };

    crate::launch_kernel!(
        stream,
        kernels.rms_norm_fused_rows,
        config,
        x,
        &weight.data,
        out,
        &norm_eps,
        &(hidden_size as i32),
        &(x_row_offset as i32),
        &(out_row_offset as i32),
        &(n_rows as i32)
    )
    .map_err(|e| BackendError::OperationFailed(format!("{}", e)))
}

/// Row-batched LayerNorm — see [`rms_norm_gpu_rows`] for the offset contract.
#[allow(clippy::too_many_arguments)]
fn layer_norm_gpu_rows(
    kernels: &CudaKernels,
    weights: &GpuWeightStore,
    stream: &Arc<CudaStream>,
    hidden_size: usize,
    norm_eps: f32,
    weight_name: &str,
    bias_name: &str,
    x_row_offset: usize,
    out_row_offset: usize,
    n_rows: usize,
    x: &CudaSlice<f32>,
    out: &mut CudaSlice<f32>,
) -> BackendResult<()> {
    let weight = weights
        .get(weight_name)
        .ok_or_else(|| BackendError::OperationFailed(format!("Missing {}", weight_name)))?;
    let bias = weights
        .get(bias_name)
        .ok_or_else(|| BackendError::OperationFailed(format!("Missing {}", bias_name)))?;

    let config = LaunchConfig {
        grid_dim: (1, n_rows as u32, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 256 * 4,
    };

    crate::launch_kernel!(
        stream,
        kernels.layer_norm_fused_rows,
        config,
        x,
        &weight.data,
        &bias.data,
        out,
        &norm_eps,
        &(hidden_size as i32),
        &(x_row_offset as i32),
        &(out_row_offset as i32),
        &(n_rows as i32)
    )
    .map_err(|e| BackendError::OperationFailed(format!("{}", e)))
}

/// Dispatch to RMSNorm or LayerNorm depending on whether a bias weight
/// exists. See [`rms_norm_gpu_rows`] for the row-offset contract;
/// [`norm_gpu`] is `norm_gpu_rows(.., 0, 0, 1, ..)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn norm_gpu_rows(
    kernels: &CudaKernels,
    weights: &GpuWeightStore,
    stream: &Arc<CudaStream>,
    hidden_size: usize,
    norm_eps: f32,
    weight_name: &str,
    bias_name: &str,
    x_row_offset: usize,
    out_row_offset: usize,
    n_rows: usize,
    x: &CudaSlice<f32>,
    out: &mut CudaSlice<f32>,
) -> BackendResult<()> {
    if weights.contains(bias_name) {
        layer_norm_gpu_rows(
            kernels,
            weights,
            stream,
            hidden_size,
            norm_eps,
            weight_name,
            bias_name,
            x_row_offset,
            out_row_offset,
            n_rows,
            x,
            out,
        )
    } else {
        rms_norm_gpu_rows(
            kernels,
            weights,
            stream,
            hidden_size,
            norm_eps,
            weight_name,
            x_row_offset,
            out_row_offset,
            n_rows,
            x,
            out,
        )
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn norm_gpu(
    kernels: &CudaKernels,
    weights: &GpuWeightStore,
    stream: &Arc<CudaStream>,
    hidden_size: usize,
    norm_eps: f32,
    weight_name: &str,
    bias_name: &str,
    x: &CudaSlice<f32>,
    out: &mut CudaSlice<f32>,
) -> BackendResult<()> {
    norm_gpu_rows(
        kernels,
        weights,
        stream,
        hidden_size,
        norm_eps,
        weight_name,
        bias_name,
        0,
        0,
        1,
        x,
        out,
    )
}

/// Add `bias_name` (when resident) to rows `out_row_offset..+n_rows` of the
/// `[_, n]` buffer `out`. Shared tail of every [`linear_gpu_rows`] weight path.
#[allow(clippy::too_many_arguments)]
fn add_bias_rows_gpu(
    kernels: &CudaKernels,
    weights: &GpuWeightStore,
    stream: &Arc<CudaStream>,
    bias_name: Option<&str>,
    n: usize,
    out_row_offset: usize,
    n_rows: usize,
    out: &mut CudaSlice<f32>,
) -> BackendResult<()> {
    let Some(bias) = bias_name.and_then(|b| weights.get(b)) else {
        return Ok(());
    };
    let config = LaunchConfig {
        grid_dim: (n.div_ceil(256) as u32, n_rows as u32, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    let mut temp = stream
        .alloc_zeros::<f32>(n * n_rows)
        .map_err(|e| BackendError::AllocationFailed(format!("{}", e)))?;
    crate::launch_kernel!(
        stream,
        kernels.add_bias_rows,
        config,
        &*out as &CudaSlice<f32>,
        &bias.data,
        &mut temp,
        &(n as i32),
        &(out_row_offset as i32),
        &0i32,
        &(n_rows as i32)
    )
    .map_err(|e| BackendError::OperationFailed(format!("{}", e)))?;
    let lo = out_row_offset * n;
    let hi = lo + n * n_rows;
    stream
        .memcpy_dtod(&temp, &mut out.slice_mut(lo..hi))
        .map_err(|e| BackendError::OperationFailed(format!("{}", e)))?;
    Ok(())
}

/// Row-batched linear (matmul + optional bias). `x_row_offset`/`out_row_offset`
/// follow the same contract as [`rms_norm_gpu_rows`]: batch `n_rows` rows of
/// two T-wide buffers in lockstep, or project exactly one row `r` of a T-wide
/// input into a single-row scratch output. [`linear_gpu`] is
/// `linear_gpu_rows(.., 0, 0, 1, ..)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn linear_gpu_rows(
    kernels: &CudaKernels,
    weights: &GpuWeightStore,
    stream: &Arc<CudaStream>,
    weight_name: &str,
    bias_name: Option<&str>,
    x_row_offset: usize,
    out_row_offset: usize,
    n_rows: usize,
    x: &CudaSlice<f32>,
    out: &mut CudaSlice<f32>,
) -> BackendResult<()> {
    if let Some(bw) = weights.get_bf16(weight_name) {
        // Internal linear shape is `[in, out]`; the bf16 bytes are the HF
        // `[out, in]` rows `matvec_bf16_rows` reads.
        let k = bw.shape[0];
        let n = if bw.shape.len() >= 2 { bw.shape[1] } else { 1 };
        // Chunk the rows so each launch reads every weight row once per
        // `MATVEC_BF16_MAX_T` activation rows.
        let mut done = 0usize;
        while done < n_rows {
            let t = (n_rows - done).min(super::kernels::MATVEC_BF16_MAX_T);
            kernels.matvec_bf16_rows(
                stream,
                &bw.data,
                x,
                out,
                n,
                k,
                x_row_offset + done,
                out_row_offset + done,
                t,
            )?;
            done += t;
        }
        add_bias_rows_gpu(
            kernels,
            weights,
            stream,
            bias_name,
            n,
            out_row_offset,
            n_rows,
            out,
        )?;
        return Ok(());
    }

    if let Some(qw) = weights.get_quantized(weight_name) {
        let k = qw.shape[0];
        let n = if qw.shape.len() >= 2 { qw.shape[1] } else { 1 };

        let config = LaunchConfig {
            grid_dim: (n.div_ceil(256) as u32, n_rows as u32, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };

        match qw.dtype {
            DType::Q4K => crate::launch_kernel!(
                stream,
                kernels.vec_mat_q4k_rows,
                config,
                &qw.data,
                x,
                &mut *out,
                &(k as i32),
                &(n as i32),
                &(x_row_offset as i32),
                &(out_row_offset as i32),
                &(n_rows as i32)
            ),
            DType::Q6K => crate::launch_kernel!(
                stream,
                kernels.vec_mat_q6k_rows,
                config,
                &qw.data,
                x,
                &mut *out,
                &(k as i32),
                &(n as i32),
                &(x_row_offset as i32),
                &(out_row_offset as i32),
                &(n_rows as i32)
            ),
            DType::Q5K => crate::launch_kernel!(
                stream,
                kernels.vec_mat_q5k_rows,
                config,
                &qw.data,
                x,
                &mut *out,
                &(k as i32),
                &(n as i32),
                &(x_row_offset as i32),
                &(out_row_offset as i32),
                &(n_rows as i32)
            ),
            DType::Q4_0 => crate::launch_kernel!(
                stream,
                kernels.vec_mat_q4_0_rows,
                config,
                &qw.data,
                x,
                &mut *out,
                &(k as i32),
                &(n as i32),
                &(x_row_offset as i32),
                &(out_row_offset as i32),
                &(n_rows as i32)
            ),
            DType::Q8_0 => crate::launch_kernel!(
                stream,
                kernels.vec_mat_q8_0_rows,
                config,
                &qw.data,
                x,
                &mut *out,
                &(k as i32),
                &(n as i32),
                &(x_row_offset as i32),
                &(out_row_offset as i32),
                &(n_rows as i32)
            ),
            _ => {
                return Err(BackendError::OperationFailed(format!(
                    "No GPU kernel for {:?} ({})",
                    qw.dtype, weight_name
                )));
            }
        }
        .map_err(|e| BackendError::OperationFailed(format!("{}", e)))?;

        add_bias_rows_gpu(
            kernels,
            weights,
            stream,
            bias_name,
            n,
            out_row_offset,
            n_rows,
            out,
        )?;
        return Ok(());
    }

    let weight = weights
        .get(weight_name)
        .ok_or_else(|| BackendError::OperationFailed(format!("Missing {}", weight_name)))?;

    let k = weight.shape[0];
    let n = weight.shape[1];

    let config = LaunchConfig {
        grid_dim: (n.div_ceil(256) as u32, n_rows as u32, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };

    crate::launch_kernel!(
        stream,
        kernels.vec_mat_f32_rows,
        config,
        x,
        &weight.data,
        &mut *out,
        &(k as i32),
        &(n as i32),
        &(x_row_offset as i32),
        &(out_row_offset as i32),
        &(n_rows as i32)
    )
    .map_err(|e| BackendError::OperationFailed(format!("{}", e)))?;

    add_bias_rows_gpu(
        kernels,
        weights,
        stream,
        bias_name,
        n,
        out_row_offset,
        n_rows,
        out,
    )?;

    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn linear_gpu(
    kernels: &CudaKernels,
    weights: &GpuWeightStore,
    stream: &Arc<CudaStream>,
    weight_name: &str,
    bias_name: Option<&str>,
    x: &CudaSlice<f32>,
    out: &mut CudaSlice<f32>,
) -> BackendResult<()> {
    linear_gpu_rows(
        kernels,
        weights,
        stream,
        weight_name,
        bias_name,
        0,
        0,
        1,
        x,
        out,
    )
}

/// Row-batched residual add. All three buffers share one `row_offset` since
/// every caller keeps them row-aligned (see the kernel doc comment in
/// `kernels.rs`). [`add_gpu`] is `add_gpu_rows(.., 0, 1, ..)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn add_gpu_rows(
    kernels: &CudaKernels,
    stream: &Arc<CudaStream>,
    hidden_size: usize,
    row_offset: usize,
    n_rows: usize,
    a: &CudaSlice<f32>,
    b: &CudaSlice<f32>,
    out: &mut CudaSlice<f32>,
) -> BackendResult<()> {
    let n = hidden_size;
    let config = LaunchConfig {
        grid_dim: (n.div_ceil(256) as u32, n_rows as u32, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    crate::launch_kernel!(
        stream,
        kernels.add_f32_rows,
        config,
        a,
        b,
        out,
        &(n as i32),
        &(row_offset as i32),
        &(n_rows as i32)
    )
    .map_err(|e| BackendError::OperationFailed(format!("{}", e)))
}

pub(crate) fn add_gpu(
    kernels: &CudaKernels,
    stream: &Arc<CudaStream>,
    hidden_size: usize,
    a: &CudaSlice<f32>,
    b: &CudaSlice<f32>,
    out: &mut CudaSlice<f32>,
) -> BackendResult<()> {
    add_gpu_rows(kernels, stream, hidden_size, 0, 1, a, b, out)
}

/// Row-batched elementwise multiply — see [`add_gpu_rows`] for the offset
/// contract. [`mul_gpu`] is `mul_gpu_rows(.., 0, 1, ..)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn mul_gpu_rows(
    kernels: &CudaKernels,
    stream: &Arc<CudaStream>,
    n: usize,
    row_offset: usize,
    n_rows: usize,
    a: &CudaSlice<f32>,
    b: &CudaSlice<f32>,
    out: &mut CudaSlice<f32>,
) -> BackendResult<()> {
    let config = LaunchConfig {
        grid_dim: (n.div_ceil(256) as u32, n_rows as u32, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    crate::launch_kernel!(
        stream,
        kernels.mul_f32_rows,
        config,
        a,
        b,
        out,
        &(n as i32),
        &(row_offset as i32),
        &(n_rows as i32)
    )
    .map_err(|e| BackendError::OperationFailed(format!("{}", e)))
}

pub(crate) fn mul_gpu(
    kernels: &CudaKernels,
    stream: &Arc<CudaStream>,
    n: usize,
    a: &CudaSlice<f32>,
    b: &CudaSlice<f32>,
    out: &mut CudaSlice<f32>,
) -> BackendResult<()> {
    mul_gpu_rows(kernels, stream, n, 0, 1, a, b, out)
}

/// Row-batched in-place SiLU — see [`add_gpu_rows`] for the offset contract.
/// [`silu_gpu`] is `silu_gpu_rows(.., 0, 1, ..)`.
pub(crate) fn silu_gpu_rows(
    kernels: &CudaKernels,
    stream: &Arc<CudaStream>,
    n: usize,
    row_offset: usize,
    n_rows: usize,
    x: &mut CudaSlice<f32>,
) -> BackendResult<()> {
    let config = LaunchConfig {
        grid_dim: (n.div_ceil(256) as u32, n_rows as u32, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    let mut temp = stream
        .alloc_zeros::<f32>(n * n_rows)
        .map_err(|e| BackendError::AllocationFailed(format!("{}", e)))?;
    crate::launch_kernel!(
        stream,
        kernels.silu_f32_rows,
        config,
        &*x as &CudaSlice<f32>,
        &mut temp,
        &(n as i32),
        &(row_offset as i32),
        &0i32,
        &(n_rows as i32)
    )
    .map_err(|e| BackendError::OperationFailed(format!("{}", e)))?;
    let lo = row_offset * n;
    let hi = lo + n * n_rows;
    stream
        .memcpy_dtod(&temp, &mut x.slice_mut(lo..hi))
        .map_err(|e| BackendError::OperationFailed(format!("{}", e)))
}

pub(crate) fn silu_gpu(
    kernels: &CudaKernels,
    stream: &Arc<CudaStream>,
    n: usize,
    x: &mut CudaSlice<f32>,
) -> BackendResult<()> {
    silu_gpu_rows(kernels, stream, n, 0, 1, x)
}

/// Row-batched twin of `mla_rope_write` (GLM-5.2 phase 6d, Task 3): RoPE
/// `q_pe`/`k_pe` in place and write the K/V cache rows for `n_rows` rows
/// starting at `row_offset`. Every row's causal position comes from
/// `positions[row_offset + row]` — a DEVICE ARRAY, never a scalar base plus
/// row — because rows write disjoint cache slots at their own absolute
/// position with no ordering constraint between them (see the kernel doc
/// comment in `kernels.rs`). At `row_offset = 0, n_rows = 1` this must stay
/// byte-identical to the single-row `mla_rope_write` kernel.
#[allow(clippy::too_many_arguments)]
pub(crate) fn mla_rope_write_gpu_rows(
    kernels: &CudaKernels,
    stream: &Arc<CudaStream>,
    q: &mut CudaSlice<f32>,
    kva: &CudaSlice<f32>,
    kvb: &CudaSlice<f32>,
    k_cache: &mut CudaSlice<f32>,
    v_cache: &mut CudaSlice<f32>,
    inv_freq: &CudaSlice<f32>,
    mscale: f32,
    positions: &CudaSlice<i32>,
    heads: usize,
    qk_nope: usize,
    qk_rope: usize,
    v_head: usize,
    max_seq: usize,
    kv_lora: usize,
    row_offset: usize,
    n_rows: usize,
) -> BackendResult<()> {
    let config = LaunchConfig {
        grid_dim: (heads as u32, n_rows as u32, 1),
        block_dim: (1, 1, 1),
        shared_mem_bytes: 0,
    };
    crate::launch_kernel!(
        stream,
        kernels.mla_rope_write_rows,
        config,
        q,
        kva,
        kvb,
        k_cache,
        v_cache,
        inv_freq,
        &mscale,
        positions,
        &(heads as i32),
        &(qk_nope as i32),
        &(qk_rope as i32),
        &(v_head as i32),
        &(max_seq as i32),
        &(kv_lora as i32),
        &(row_offset as i32),
        &(n_rows as i32)
    )
    .map_err(|e| BackendError::OperationFailed(format!("mla_rope_write_rows: {e}")))
}

/// Row-batched twin of `mla_attn` (dense causal attention) — see
/// [`mla_rope_write_gpu_rows`] for the row/offset/position-array contract.
#[allow(clippy::too_many_arguments)]
pub(crate) fn mla_attn_gpu_rows(
    kernels: &CudaKernels,
    stream: &Arc<CudaStream>,
    q: &CudaSlice<f32>,
    k_cache: &CudaSlice<f32>,
    v_cache: &CudaSlice<f32>,
    scores: &mut CudaSlice<f32>,
    out: &mut CudaSlice<f32>,
    positions: &CudaSlice<i32>,
    softmax_scale: f32,
    heads: usize,
    qk_head: usize,
    v_head: usize,
    max_seq: usize,
    row_offset: usize,
    n_rows: usize,
) -> BackendResult<()> {
    let config = LaunchConfig {
        grid_dim: (heads as u32, n_rows as u32, 1),
        block_dim: (1, 1, 1),
        shared_mem_bytes: 0,
    };
    crate::launch_kernel!(
        stream,
        kernels.mla_attn_rows,
        config,
        q,
        k_cache,
        v_cache,
        scores,
        out,
        positions,
        &softmax_scale,
        &(heads as i32),
        &(qk_head as i32),
        &(v_head as i32),
        &(max_seq as i32),
        &(row_offset as i32),
        &(n_rows as i32)
    )
    .map_err(|e| BackendError::OperationFailed(format!("mla_attn_rows: {e}")))
}

/// Row-batched twin of `mla_attn_sparse` (DSA sparse causal attention) — see
/// [`mla_rope_write_gpu_rows`] for the row/offset contract. `sel` is
/// `DsaGpu::sel` unsliced (row `r` at `r * max_seq`), and `sel_lens` holds
/// each row's selection length at `sel_lens[row_offset + row]`: the
/// device-array twin of the scalar `sel_len` the single-row
/// `mla_attn_sparse` kernel takes, needed because different rows in one
/// batched launch can carry different selection lengths (or none at all).
#[allow(clippy::too_many_arguments)]
pub(crate) fn mla_attn_sparse_gpu_rows(
    kernels: &CudaKernels,
    stream: &Arc<CudaStream>,
    q: &CudaSlice<f32>,
    k_cache: &CudaSlice<f32>,
    v_cache: &CudaSlice<f32>,
    scores: &mut CudaSlice<f32>,
    out: &mut CudaSlice<f32>,
    sel: &CudaSlice<i32>,
    sel_lens: &CudaSlice<i32>,
    softmax_scale: f32,
    heads: usize,
    qk_head: usize,
    v_head: usize,
    max_seq: usize,
    row_offset: usize,
    n_rows: usize,
) -> BackendResult<()> {
    let config = LaunchConfig {
        grid_dim: (heads as u32, n_rows as u32, 1),
        block_dim: (1, 1, 1),
        shared_mem_bytes: 0,
    };
    crate::launch_kernel!(
        stream,
        kernels.mla_attn_sparse_rows,
        config,
        q,
        k_cache,
        v_cache,
        scores,
        out,
        sel,
        sel_lens,
        &softmax_scale,
        &(heads as i32),
        &(qk_head as i32),
        &(v_head as i32),
        &(max_seq as i32),
        &(row_offset as i32),
        &(n_rows as i32)
    )
    .map_err(|e| BackendError::OperationFailed(format!("mla_attn_sparse_rows: {e}")))
}

/// In-place GELU (tanh approximation, i.e. gelu_pytorch_tanh) — Gemma's FFN gate
/// activation. Matches the CPU `gelu` path.
fn gelu_gpu(
    kernels: &CudaKernels,
    stream: &Arc<CudaStream>,
    n: usize,
    x: &mut CudaSlice<f32>,
) -> BackendResult<()> {
    let config = LaunchConfig {
        grid_dim: (n.div_ceil(256) as u32, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    crate::launch_kernel!(stream, kernels.gelu_inplace, config, &mut *x, &(n as i32))
        .map_err(|e| BackendError::OperationFailed(format!("{}", e)))
}

fn scaled_add_gpu(
    kernels: &CudaKernels,
    stream: &Arc<CudaStream>,
    n: usize,
    out: &mut CudaSlice<f32>,
    x: &CudaSlice<f32>,
    scale: f32,
) -> BackendResult<()> {
    let config = LaunchConfig {
        grid_dim: (n.div_ceil(256) as u32, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    crate::launch_kernel!(
        stream,
        kernels.scaled_add_f32,
        config,
        &mut *out,
        x,
        &scale,
        &(n as i32)
    )
    .map_err(|e| BackendError::OperationFailed(format!("{}", e)))
}

// ---------------------------------------------------------------------------
// GpuOnlyInference implementation
// ---------------------------------------------------------------------------

impl GpuOnlyInference {
    pub fn from_model(model: LlamaModel, max_seq_len: usize) -> BackendResult<Self> {
        let (
            model_config,
            token_embedding,
            layers,
            norm,
            output,
            _architecture,
            _recurrent_mask,
            deltanet_config,
            _per_layer_token_embd,
            _per_layer_model_proj,
            _per_layer_proj_norm,
            _n_epl,
        ) = model.into_parts();

        let ctx = CudaContext::new(0)
            .map_err(|e| BackendError::InitializationFailed(format!("{}", e)))?;
        let stream = ctx.default_stream();

        tracing::info!("initializing full GPU inference");

        let kernels = CudaKernels::new(Arc::clone(&ctx))?;

        let weights = super::dequant_weights::upload_model_weights(
            Arc::clone(&stream),
            &layers,
            &token_embedding,
            &output,
            &norm,
        )?;
        drop(output);
        drop(norm);

        // CPU embeddings table for token lookup
        let cpu_embeddings = if token_embedding.dtype() == DType::F32 {
            token_embedding
                .as_f32()
                .map_err(|e| BackendError::OperationFailed(format!("{}", e)))?
                .to_vec()
        } else {
            let numel = token_embedding.numel();
            let mut dequant = Tensor::zeros(vec![numel], DType::F32);
            crate::backend::cpu::ops::dequantize(&token_embedding, &mut dequant)?;
            dequant
                .as_f32()
                .map_err(|e| BackendError::OperationFailed(format!("{}", e)))?
                .to_vec()
        };

        // Gemma scales input embeddings by sqrt(hidden_size). The CPU path applies
        // this in LlamaModel::forward, but the GPU embed path copies cpu_embeddings
        // straight into the residual stream, so bake the scale in here. (RMSNorm is
        // scale-invariant, which is why only the residual — not the normed/attention
        // path — was affected when this was missing.)
        let cpu_embeddings = if _architecture.is_gemma() {
            let scale = (model_config.hidden_size as f32).sqrt();
            cpu_embeddings
                .iter()
                .map(|v| v * scale)
                .collect::<Vec<f32>>()
        } else {
            cpu_embeddings
        };

        let layer_meta: Vec<LayerMeta> = layers.iter().map(LayerMeta::of).collect();
        Self::assemble(
            ctx,
            stream,
            kernels,
            weights,
            &model_config,
            layers,
            layer_meta,
            deltanet_config,
            HostEmbedding::F32(cpu_embeddings),
            max_seq_len,
            false,
        )
    }

    /// Build an engine from any [`ModelSource`], streaming the layers: each
    /// one is loaded, uploaded and dropped before the next, so host memory
    /// never holds more than one layer's weights. Supports full-attention,
    /// Gated DeltaNet and Mamba2 mixers with dense or no-gate FFNs; MoE and
    /// Mamba (v1) layers need their host weights at run time and are refused.
    ///
    /// `config` must describe the same model as `source.config()`.
    pub fn from_source(
        source: &dyn ModelSource,
        config: &ModelConfig,
        max_seq_len: usize,
        opts: GpuOnlyOptions,
    ) -> BackendResult<Self> {
        let src_cfg = source.config();
        if src_cfg.num_layers != config.num_layers || src_cfg.hidden_size != config.hidden_size {
            return Err(BackendError::InvalidArgument(format!(
                "config ({} layers, hidden {}) does not match the source ({} layers, hidden {})",
                config.num_layers, config.hidden_size, src_cfg.num_layers, src_cfg.hidden_size
            )));
        }
        let model_err = |what: &str, e: crate::model::ModelError| {
            BackendError::OperationFailed(format!("loading {what}: {e}"))
        };

        let ctx = CudaContext::new(0)
            .map_err(|e| BackendError::InitializationFailed(format!("{}", e)))?;
        let stream = ctx.default_stream();
        let kernels = CudaKernels::new(Arc::clone(&ctx))?;
        let mut weights = GpuWeightStore::new(Arc::clone(&stream));
        weights.set_keep_bf16(opts.keep_bf16);

        tracing::info!(
            layers = config.num_layers,
            keep_bf16 = opts.keep_bf16,
            hidden_only = opts.hidden_only,
            "initializing streaming GPU inference"
        );

        let mut layer_meta = Vec::with_capacity(config.num_layers);
        // The Mamba2 geometry the loader derived for the first Mamba2 layer,
        // reused so the engine's recurrent state matches the weights exactly.
        let mut mamba2_config: Option<crate::model::mamba2::Mamba2Config> = None;
        for i in 0..config.num_layers {
            let layer = crate::model::load_layers_in(source, i..i + 1)
                .map_err(|e| model_err(&format!("layer {i}"), e))?
                .pop()
                .ok_or_else(|| BackendError::OperationFailed(format!("layer {i} not loaded")))?;
            if mamba2_config.is_none()
                && let AttentionLayer::Mamba2(m) = &layer.attn_layer
            {
                mamba2_config = Some(m.config.clone());
            }
            let meta = LayerMeta::of(&layer);
            if meta.is_mamba || matches!(meta.ffn, FfnKind::Moe | FfnKind::DeepSeekMoe) {
                return Err(BackendError::InvalidArgument(format!(
                    "layer {i}: streaming GPU load does not support MoE or Mamba layers; use from_model"
                )));
            }
            super::dequant_weights::upload_layer_weights(&mut weights, i, &layer)?;
            layer_meta.push(meta);
            // `layer` (all of its host weights) is dropped here.
        }

        let norm_w = source
            .load_tensor("output_norm.weight")
            .map_err(|e| model_err("output_norm.weight", e))?;
        weights.upload("output_norm.weight", &norm_w)?;
        drop(norm_w);
        if let Some(bias) = source
            .try_load_tensor("output_norm.bias")
            .map_err(|e| model_err("output_norm.bias", e))?
        {
            weights.upload("output_norm.bias", &bias)?;
        }

        let token_embedding = source
            .load_tensor("token_embd.weight")
            .map_err(|e| model_err("token_embd.weight", e))?;

        if !opts.hidden_only {
            let output = if config.tie_word_embeddings {
                None
            } else {
                source
                    .try_load_tensor("output.weight")
                    .map_err(|e| model_err("output.weight", e))?
            };
            let output = output.as_ref().unwrap_or(&token_embedding);
            super::dequant_weights::upload_weight(&mut weights, "output.weight", output)?;
            if let Some(bias) = source
                .try_load_tensor("output.bias")
                .map_err(|e| model_err("output.bias", e))?
            {
                weights.upload("output.bias", &bias)?;
            }
        }

        let scale = source
            .architecture()
            .is_gemma()
            .then(|| (config.hidden_size as f32).sqrt());
        if opts.hidden_only && token_embedding.dtype() != DType::BF16 {
            tracing::warn!(
                dtype = ?token_embedding.dtype(),
                "hidden_only engine has a non-bf16 token embedding; \
                 expanding the whole table to f32 on the host"
            );
        }
        let embeddings = if opts.hidden_only && token_embedding.dtype() == DType::BF16 {
            HostEmbedding::Bf16 {
                table: token_embedding,
                scale,
            }
        } else {
            let numel = token_embedding.numel();
            let mut dequant = Tensor::zeros(vec![numel], DType::F32);
            crate::backend::cpu::ops::dequantize(&token_embedding, &mut dequant)?;
            let mut table = dequant
                .as_f32()
                .map_err(|e| BackendError::OperationFailed(format!("{}", e)))?
                .to_vec();
            if let Some(s) = scale {
                for v in &mut table {
                    *v *= s;
                }
            }
            HostEmbedding::F32(table)
        };

        let deltanet_config = if layer_meta.iter().any(|m| m.is_deltanet) {
            crate::model::deltanet_config_from_source(source)
                .map(crate::model::deltanet::RecurrentConfig::DeltaNet)
        } else if let Some(m2) = mamba2_config {
            Some(crate::model::deltanet::RecurrentConfig::Mamba2(m2))
        } else {
            None
        };

        let mut engine = Self::assemble(
            ctx,
            stream,
            kernels,
            weights,
            config,
            Vec::new(),
            layer_meta,
            deltanet_config,
            embeddings,
            max_seq_len,
            opts.hidden_only,
        )?;
        engine.keep_bf16 = opts.keep_bf16;
        Ok(engine)
    }

    /// Allocate the scratch buffers, caches and recurrent state around an
    /// uploaded weight store. `layers` may be empty (streaming load); every
    /// per-layer decision is read from `layer_meta`.
    #[allow(clippy::too_many_arguments)]
    fn assemble(
        ctx: Arc<CudaContext>,
        stream: Arc<CudaStream>,
        kernels: CudaKernels,
        weights: GpuWeightStore,
        model_config: &ModelConfig,
        layers: Vec<TransformerLayer>,
        layer_meta: Vec<LayerMeta>,
        deltanet_config: Option<crate::model::deltanet::RecurrentConfig>,
        embeddings: HostEmbedding,
        max_seq_len: usize,
        hidden_only: bool,
    ) -> BackendResult<Self> {
        if layer_meta.len() != model_config.num_layers {
            return Err(BackendError::InvalidArgument(format!(
                "{} layer descriptions for {} layers",
                layer_meta.len(),
                model_config.num_layers
            )));
        }
        let has_gpu_attention: Vec<bool> = layer_meta
            .iter()
            .enumerate()
            .map(|(i, m)| m.attn.is_some() && weights.contains(&format!("blk.{}.attn_q.weight", i)))
            .collect();

        let is_deltanet: Vec<bool> = layer_meta.iter().map(|m| m.is_deltanet).collect();
        let is_mamba: Vec<bool> = layer_meta.iter().map(|m| m.is_mamba).collect();
        let is_mamba2: Vec<bool> = layer_meta.iter().map(|m| m.is_mamba2).collect();

        // Initialize Mamba recurrent states for CPU-side SSM computation
        let mamba_states: Vec<Option<crate::model::deltanet::RecurrentLayerState>> = (0
            ..model_config.num_layers)
            .map(|i| {
                if let Some(AttentionLayer::Mamba(mb)) = layers.get(i).map(|l| &l.attn_layer) {
                    Some(crate::model::deltanet::RecurrentLayerState::Mamba(
                        crate::model::mamba::MambaState::new(&mb.config),
                    ))
                } else {
                    None
                }
            })
            .collect();

        // Determine expert intermediate size from first MoE layer
        let expert_intermediate = layers
            .iter()
            .find_map(|l| l.moe())
            .map(|m| {
                m.experts
                    .as_resident()
                    .and_then(|v| v.first())
                    .map(|e| e.gate_proj.shape()[1])
                    .unwrap_or(512)
            })
            .unwrap_or(model_config.intermediate_size);

        let config = InferenceConfig {
            hidden_size: model_config.hidden_size,
            intermediate_size: model_config.intermediate_size,
            num_layers: model_config.num_layers,
            norm_eps: model_config.norm_eps,
            freq_base: model_config.rope_config.freq_base,
            freq_scale: model_config.rope_config.freq_scale,
            expert_intermediate,
        };

        // Allocate GPU scratch buffers
        let alloc = |size: usize| -> BackendResult<CudaSlice<f32>> {
            stream
                .alloc_zeros(size)
                .map_err(|e| BackendError::AllocationFailed(format!("{}", e)))
        };

        let hidden = alloc(model_config.hidden_size)?;
        let hidden_norm = alloc(model_config.hidden_size)?;
        let residual = alloc(model_config.hidden_size)?;
        let ffn_gate = alloc(model_config.intermediate_size)?;
        let ffn_up = alloc(model_config.intermediate_size)?;
        // `ffn_down` holds the `intermediate_size` gate*up product fed to the
        // down projection (and hidden-size scratch elsewhere), so it needs the
        // larger of the two.
        let ffn_down = alloc(model_config.hidden_size.max(model_config.intermediate_size))?;
        // A hidden-only engine never runs the LM head.
        let logits = alloc(if hidden_only {
            1
        } else {
            model_config.vocab_size
        })?;

        // MoE scratch buffers
        let moe_hidden = alloc(model_config.hidden_size)?;
        let moe_expert_out = alloc(model_config.hidden_size)?;
        let moe_expert_gate = alloc(expert_intermediate)?;
        let moe_expert_up = alloc(expert_intermediate)?;
        let moe_expert_down = alloc(model_config.hidden_size)?;

        // KV caches (device only: every attention layer runs on the GPU)
        let cpu_backend = CpuBackend::new();
        let mut gpu_k_caches: Vec<Option<CudaSlice<f32>>> =
            Vec::with_capacity(model_config.num_layers);
        let mut gpu_v_caches: Vec<Option<CudaSlice<f32>>> =
            Vec::with_capacity(model_config.num_layers);

        let mut max_q_out = 0usize;
        let mut max_kv_flat = 0usize;
        let mut max_attn_flat = 0usize;

        for i in 0..model_config.num_layers {
            if has_gpu_attention[i] {
                if let Some(attn) = layer_meta[i].attn.as_ref() {
                    let kl = attn.key_length;
                    let vl = attn.value_length;
                    // Per-layer KV head count (Gemma 4: 8 for sliding layers, 1 for
                    // global). Using the scalar model_config.num_kv_heads here would
                    // under/over-size the cache for heterogeneous-attention models.
                    let nkv = attn.num_kv_heads;
                    let kv_size = nkv * max_seq_len * kl;
                    let kv_v_size = nkv * max_seq_len * vl;

                    gpu_k_caches.push(Some(alloc(kv_size)?));
                    gpu_v_caches.push(Some(alloc(kv_v_size)?));

                    max_q_out = max_q_out.max(attn.q_out);
                    max_kv_flat = max_kv_flat.max(nkv * kl);
                    max_kv_flat = max_kv_flat.max(nkv * vl);
                    max_attn_flat = max_attn_flat.max(model_config.num_heads * vl.max(kl));
                } else {
                    gpu_k_caches.push(None);
                    gpu_v_caches.push(None);
                }
            } else {
                gpu_k_caches.push(None);
                gpu_v_caches.push(None);
            }
        }

        let attn_q_raw = alloc(max_q_out.max(1))?;
        let attn_k = alloc(max_kv_flat.max(1))?;
        let attn_v = alloc(max_kv_flat.max(1))?;
        let attn_q_proper = alloc(max_attn_flat.max(1))?;
        let attn_gate = alloc(max_attn_flat.max(1))?;
        let attn_out = alloc(max_attn_flat.max(1))?;

        // Constant ones vector used as the norm weight for Gemma 4's weightless V
        // RMS-norm (`normalize_v`). Sized to the largest per-layer KV head stride so
        // the first `value_length` entries are always valid.
        let v_norm_ones = {
            let ones = vec![1.0f32; max_kv_flat.max(1)];
            stream
                .clone_htod(&ones)
                .map_err(|e| BackendError::AllocationFailed(format!("{}", e)))?
        };
        let gemma_scratch = alloc(model_config.hidden_size)?;

        // DeltaNet GPU state buffers
        let mut dn_conv_states = Vec::with_capacity(model_config.num_layers);
        let mut dn_ssm_states = Vec::with_capacity(model_config.num_layers);

        let mut dn_qkv_buf = None;
        let mut dn_gate_z_buf = None;
        let mut dn_ba_buf = None;
        let mut dn_conv_out_buf = None;
        let mut dn_recurrent_out_buf = None;
        let mut dn_config_gpu_buf = None;
        let mut dn_ba_separate = false;
        let mut dn_beta_tmp_buf = None;
        let mut dn_alpha_tmp_buf = None;

        // Extract DeltaNet config from the RecurrentConfig enum (if present)
        let dn_cfg_opt = deltanet_config.as_ref().and_then(|rc| match rc {
            crate::model::deltanet::RecurrentConfig::DeltaNet(c) => Some(c),
            _ => None,
        });
        if let Some(dn_cfg) = dn_cfg_opt {
            for &layer_is_dn in is_deltanet.iter().take(model_config.num_layers) {
                if layer_is_dn {
                    let conv_len = (dn_cfg.conv_kernel - 1) * dn_cfg.qkv_dim;
                    let ssm_len = dn_cfg.num_v_heads * dn_cfg.head_v_dim * dn_cfg.head_k_dim;
                    dn_conv_states.push(Some(alloc(conv_len)?));
                    dn_ssm_states.push(Some(alloc(ssm_len)?));
                } else {
                    dn_conv_states.push(None);
                    dn_ssm_states.push(None);
                }
            }
            dn_qkv_buf = Some(alloc(dn_cfg.qkv_dim)?);
            dn_gate_z_buf = Some(alloc(dn_cfg.d_inner)?);
            let ba_size = dn_cfg.num_k_heads * 2 * (dn_cfg.num_v_heads / dn_cfg.num_k_heads.max(1));
            dn_ba_buf = Some(alloc(ba_size)?);

            dn_ba_separate = is_deltanet
                .iter()
                .position(|&d| d)
                .is_some_and(|i| weights.contains(&format!("blk.{}.ssm_beta.weight", i)));
            if dn_ba_separate {
                dn_beta_tmp_buf = Some(alloc(dn_cfg.num_v_heads)?);
                dn_alpha_tmp_buf = Some(alloc(dn_cfg.num_v_heads)?);
            }

            dn_conv_out_buf = Some(alloc(dn_cfg.qkv_dim)?);
            dn_recurrent_out_buf = Some(alloc(dn_cfg.d_inner)?);

            // Upload DeltaNet config as GPU i32 buffer
            let kv_ratio = dn_cfg.num_v_heads / dn_cfg.num_k_heads.max(1);
            let cfg_data = vec![
                dn_cfg.num_v_heads as i32,
                dn_cfg.num_k_heads as i32,
                dn_cfg.head_v_dim as i32,
                dn_cfg.head_k_dim as i32,
                kv_ratio as i32,
                dn_cfg.d_inner as i32,
                dn_cfg.qkv_dim as i32,
            ];
            dn_config_gpu_buf = Some(
                stream
                    .clone_htod(&cfg_data)
                    .map_err(|e| BackendError::AllocationFailed(format!("{}", e)))?,
            );
        } else {
            for _ in 0..model_config.num_layers {
                dn_conv_states.push(None);
                dn_ssm_states.push(None);
            }
        }

        // Mamba2 GPU state + scratch buffers
        let mut m2_conv_states: Vec<Option<CudaSlice<f32>>> = Vec::new();
        let mut m2_ssm_states: Vec<Option<CudaSlice<f32>>> = Vec::new();
        let mut m2_in_proj_buf = None;
        let mut m2_xbc_buf = None;
        let mut m2_conv_out_buf = None;
        let mut m2_y_buf = None;
        let mut m2_y_normed_buf = None;
        let mut m2_config_gpu_buf = None;

        let m2_cfg_opt = deltanet_config.as_ref().and_then(|rc| match rc {
            crate::model::deltanet::RecurrentConfig::Mamba2(c) => Some(c),
            _ => None,
        });
        if let Some(m2_cfg) = m2_cfg_opt {
            let conv_ch = m2_cfg.conv_channels();
            for &layer_is_m2 in is_mamba2.iter().take(model_config.num_layers) {
                if layer_is_m2 {
                    let conv_len = (m2_cfg.conv_kernel - 1) * conv_ch;
                    let ssm_len = m2_cfg.n_heads * m2_cfg.head_dim * m2_cfg.d_state;
                    m2_conv_states.push(Some(alloc(conv_len)?));
                    m2_ssm_states.push(Some(alloc(ssm_len)?));
                } else {
                    m2_conv_states.push(None);
                    m2_ssm_states.push(None);
                }
            }
            let proj_len = m2_cfg.d_inner + conv_ch + m2_cfg.n_heads;
            m2_in_proj_buf = Some(alloc(proj_len)?);
            m2_xbc_buf = Some(alloc(conv_ch)?);
            m2_conv_out_buf = Some(alloc(conv_ch)?);
            m2_y_buf = Some(alloc(m2_cfg.d_inner)?);
            m2_y_normed_buf = Some(alloc(m2_cfg.d_inner)?);

            let has_d = weights.contains("blk.0.ssm_d");
            let cfg_data = vec![
                m2_cfg.n_heads as i32,
                m2_cfg.head_dim as i32,
                m2_cfg.d_state as i32,
                m2_cfg.n_groups as i32,
                m2_cfg.d_inner as i32,
                has_d as i32,
            ];
            m2_config_gpu_buf = Some(
                stream
                    .clone_htod(&cfg_data)
                    .map_err(|e| BackendError::AllocationFailed(format!("{}", e)))?,
            );
        } else {
            for _ in 0..model_config.num_layers {
                m2_conv_states.push(None);
                m2_ssm_states.push(None);
            }
        }

        let attn_count = has_gpu_attention.iter().filter(|&&x| x).count();
        let dn_count = is_deltanet.iter().filter(|&&x| x).count();
        let mamba_count = is_mamba.iter().filter(|&&x| x).count();
        let mamba2_count = is_mamba2.iter().filter(|&&x| x).count();
        let moe_count = layer_meta
            .iter()
            .filter(|m| matches!(m.ffn, FfnKind::Moe))
            .count();
        let vram_mb = weights.vram_usage() as f64 / (1024.0 * 1024.0);
        tracing::info!(
            "full GPU inference ready: {:.1} MB VRAM, {} attn + {} DeltaNet + {} Mamba + {} Mamba2 + {} MoE layers",
            vram_mb,
            attn_count,
            dn_count,
            mamba_count,
            mamba2_count,
            moe_count,
        );

        Ok(Self {
            ctx,
            stream,
            kernels,
            weights,
            config,
            pos: 0,
            hidden,
            hidden_norm,
            residual,
            ffn_gate,
            ffn_up,
            ffn_down,
            logits,
            embeddings,
            embed_row: vec![0.0f32; model_config.hidden_size],
            layers,
            layer_meta,
            hidden_only,
            keep_bf16: false,
            chunk: None,
            max_seq_len,
            cpu_backend,
            gpu_k_caches,
            gpu_v_caches,
            attn_q_raw,
            attn_k,
            attn_v,
            attn_q_proper,
            attn_gate,
            attn_out,
            v_norm_ones,
            gemma_scratch,
            deltanet_config,
            dn_conv_states,
            dn_ssm_states,
            dn_qkv: dn_qkv_buf,
            dn_gate_z: dn_gate_z_buf,
            dn_ba: dn_ba_buf,
            dn_conv_out: dn_conv_out_buf,
            dn_recurrent_out: dn_recurrent_out_buf,
            dn_config_gpu: dn_config_gpu_buf,
            dn_ba_separate,
            dn_beta_tmp: dn_beta_tmp_buf,
            dn_alpha_tmp: dn_alpha_tmp_buf,
            moe_hidden,
            moe_expert_out,
            moe_expert_gate,
            moe_expert_up,
            moe_expert_down,
            has_gpu_attention,
            is_deltanet,
            is_mamba,
            mamba_states,
            is_mamba2,
            m2_conv_states,
            m2_ssm_states,
            m2_in_proj: m2_in_proj_buf,
            m2_xbc: m2_xbc_buf,
            m2_conv_out: m2_conv_out_buf,
            m2_y: m2_y_buf,
            m2_y_normed: m2_y_normed_buf,
            m2_config_gpu: m2_config_gpu_buf,
        })
    }

    pub fn forward(&mut self, token_id: u32) -> BackendResult<Vec<f32>> {
        if self.hidden_only {
            return Err(BackendError::InvalidArgument(
                "engine was built hidden_only (no LM head); use last_hidden".into(),
            ));
        }
        self.check_capacity(1)?;
        self.embed_token(token_id)?;

        self.stream
            .memcpy_dtod(&self.hidden, &mut self.residual)
            .map_err(|e| BackendError::OperationFailed(format!("{}", e)))?;

        let num_layers = self.config.num_layers;
        for layer_idx in 0..num_layers {
            self.process_layer(layer_idx)?;
        }

        // Final norm (RMSNorm or LayerNorm depending on architecture)
        norm_gpu(
            &self.kernels,
            &self.weights,
            &self.stream,
            self.config.hidden_size,
            self.config.norm_eps,
            "output_norm.weight",
            "output_norm.bias",
            &self.hidden,
            &mut self.hidden_norm,
        )?;

        // Output projection
        linear_gpu(
            &self.kernels,
            &self.weights,
            &self.stream,
            "output.weight",
            None,
            &self.hidden_norm,
            &mut self.logits,
        )?;

        let logits = self
            .stream
            .clone_dtoh(&self.logits)
            .map_err(|e| BackendError::OperationFailed(format!("{}", e)))?;

        self.pos += 1;
        Ok(logits)
    }

    /// Process a batch of tokens during prefill. Returns logits for the last token.
    /// Each token is processed sequentially through all layers but the batch
    /// enables future optimization with batched attention during prefill.
    pub fn forward_batch(&mut self, token_ids: &[u32]) -> BackendResult<Vec<f32>> {
        if token_ids.is_empty() {
            return Err(BackendError::InvalidArgument(
                "Empty token batch".to_string(),
            ));
        }

        // Process all tokens except the last as prefill
        for &tid in &token_ids[..token_ids.len() - 1] {
            self.prefill_token(tid)?;
        }

        // Process the last token and return logits
        self.forward(*token_ids.last().unwrap())
    }

    pub fn prefill_token(&mut self, token_id: u32) -> BackendResult<()> {
        self.check_capacity(1)?;
        self.embed_token(token_id)?;

        self.stream
            .memcpy_dtod(&self.hidden, &mut self.residual)
            .map_err(|e| BackendError::OperationFailed(format!("{}", e)))?;

        let num_layers = self.config.num_layers;
        for layer_idx in 0..num_layers {
            self.process_layer(layer_idx)?;
        }

        self.pos += 1;
        Ok(())
    }

    /// Post-final-norm hidden state of the last of `tokens`, run from a
    /// fresh state (recurrent state cleared, position 0).
    ///
    /// An engine built with `keep_bf16` prefills in chunks of
    /// [`PREFILL_CHUNK`] tokens, so each weight is read once per chunk;
    /// otherwise (or for a layer mix the chunked path does not cover) every
    /// token runs on its own, as [`Self::last_hidden_per_token`].
    pub fn last_hidden(&mut self, tokens: &[u32]) -> BackendResult<Vec<f32>> {
        self.begin_request(tokens)?;
        if !(self.keep_bf16 && self.chunk_supported()) {
            for &tid in tokens {
                self.prefill_token(tid)?;
            }
            return self.final_hidden();
        }
        for chunk in tokens.chunks(PREFILL_CHUNK) {
            self.prefill_chunk(chunk)?;
        }
        self.final_hidden()
    }

    /// [`Self::last_hidden`] with one token per step and no chunking: the
    /// reference the chunked path is checked and timed against.
    pub fn last_hidden_per_token(&mut self, tokens: &[u32]) -> BackendResult<Vec<f32>> {
        self.begin_request(tokens)?;
        for &tid in tokens {
            self.prefill_token(tid)?;
        }
        self.final_hidden()
    }

    /// Validate a request's tokens and clear the state it may observe.
    fn begin_request(&mut self, tokens: &[u32]) -> BackendResult<()> {
        if tokens.is_empty() {
            return Err(BackendError::InvalidArgument("empty token sequence".into()));
        }
        if tokens.len() > self.max_seq_len {
            return Err(BackendError::InvalidArgument(format!(
                "{} tokens exceed max_seq_len {}",
                tokens.len(),
                self.max_seq_len
            )));
        }
        self.reset_state()
    }

    /// Final norm of `hidden` (the last prefilled token), downloaded.
    fn final_hidden(&mut self) -> BackendResult<Vec<f32>> {
        norm_gpu(
            &self.kernels,
            &self.weights,
            &self.stream,
            self.config.hidden_size,
            self.config.norm_eps,
            "output_norm.weight",
            "output_norm.bias",
            &self.hidden,
            &mut self.hidden_norm,
        )?;
        self.stream.clone_dtoh(&self.hidden_norm).map_err(op_err)
    }

    /// Bytes of model weights resident on the device.
    pub fn vram_usage(&self) -> usize {
        self.weights.vram_usage()
    }

    /// Fail when `n` more positions would overrun the KV cache.
    fn check_capacity(&self, n: usize) -> BackendResult<()> {
        if self.pos + n > self.max_seq_len {
            return Err(BackendError::InvalidArgument(format!(
                "position {} exceeds max_seq_len {}",
                self.pos + n,
                self.max_seq_len
            )));
        }
        Ok(())
    }

    /// Start a new sequence. Errors are logged; [`Self::last_hidden`] uses
    /// the fallible reset internally.
    pub fn reset(&mut self) {
        if let Err(e) = self.reset_state() {
            tracing::error!(error = %e, "GPU engine reset failed");
        }
    }

    /// Start a new sequence: position 0 and zeroed recurrent state.
    ///
    /// The KV caches are left as they are: position `p` is written before
    /// any attention launch reads it, and attention at position `p` reads
    /// only positions `0..=p`, so stale entries from an earlier sequence are
    /// never observed.
    fn reset_state(&mut self) -> BackendResult<()> {
        self.pos = 0;
        for state in self
            .m2_conv_states
            .iter_mut()
            .chain(self.m2_ssm_states.iter_mut())
            .chain(self.dn_conv_states.iter_mut())
            .chain(self.dn_ssm_states.iter_mut())
            .flatten()
        {
            self.stream.memset_zeros(state).map_err(op_err)?;
        }
        for ms in self.mamba_states.iter_mut().flatten() {
            ms.reset();
        }
        Ok(())
    }

    /// Whether every layer is one the chunked prefill handles: GPU
    /// attention (equal key/value head size, at most
    /// `FLASH_ROWS_MAX_HEAD_DIM`) or Gated DeltaNet, followed by
    /// a serial-residual SiLU dense FFN with no Gemma sandwich norms or
    /// output scale.
    fn chunk_supported(&self) -> bool {
        let dn_ok = matches!(
            self.deltanet_config,
            Some(crate::model::deltanet::RecurrentConfig::DeltaNet(_))
        );
        self.layer_meta.iter().enumerate().all(|(i, m)| {
            let mixer_ok = if self.has_gpu_attention[i] {
                m.attn.as_ref().is_some_and(|a| {
                    a.key_length == a.value_length
                        && a.key_length <= super::kernels::FLASH_ROWS_MAX_HEAD_DIM
                })
            } else {
                self.is_deltanet[i] && dn_ok
            };
            mixer_ok
                && matches!(m.ffn, FfnKind::Dense { use_gelu: false })
                && !m.use_parallel_residual
                && !m.has_post_ffn_norm
                && m.layer_output_scale.is_none()
        })
    }

    /// Allocate the chunk scratch on first use.
    fn ensure_chunk_bufs(&mut self) -> BackendResult<()> {
        if self.chunk.is_some() {
            return Ok(());
        }
        let t = PREFILL_CHUNK;
        let stream = &self.stream;
        let rows_of = |single: usize| -> BackendResult<CudaSlice<f32>> {
            stream
                .alloc_zeros(t * single.max(1))
                .map_err(|e| BackendError::AllocationFailed(format!("{}", e)))
        };
        let len_of = |b: &Option<CudaSlice<f32>>| b.as_ref().map_or(1, |b| b.len());
        let h = self.config.hidden_size;
        let inter = self.config.intermediate_size;
        self.chunk = Some(ChunkBufs {
            hidden: rows_of(h)?,
            residual: rows_of(h)?,
            norm: rows_of(h)?,
            ffn_gate: rows_of(inter)?,
            ffn_up: rows_of(inter)?,
            ffn_act: rows_of(inter)?,
            attn_q: rows_of(self.attn_q_raw.len())?,
            attn_k: rows_of(self.attn_k.len())?,
            attn_v: rows_of(self.attn_v.len())?,
            attn_qp: rows_of(self.attn_q_proper.len())?,
            attn_gate: rows_of(self.attn_gate.len())?,
            attn_out: rows_of(self.attn_out.len())?,
            dn_qkv: rows_of(len_of(&self.dn_qkv))?,
            dn_conv_out: rows_of(len_of(&self.dn_conv_out))?,
            dn_gate_z: rows_of(len_of(&self.dn_gate_z))?,
            dn_beta: rows_of(len_of(&self.dn_beta_tmp))?,
            dn_alpha: rows_of(len_of(&self.dn_alpha_tmp))?,
            dn_ba: rows_of(len_of(&self.dn_ba))?,
            dn_out: rows_of(len_of(&self.dn_recurrent_out))?,
            embed_host: vec![0.0; t * h],
        });
        Ok(())
    }

    /// Prefill up to [`PREFILL_CHUNK`] tokens at positions `pos..pos+len`.
    /// Every linear projection runs once for all the chunk's rows (one
    /// weight read); norms, RoPE, the KV cache write, attention, the conv
    /// and the DeltaNet recurrence run per token, in order. Leaves the last
    /// token's hidden state in `hidden`.
    fn prefill_chunk(&mut self, tokens: &[u32]) -> BackendResult<()> {
        let t_n = tokens.len();
        if t_n == 0 || t_n > PREFILL_CHUNK {
            return Err(BackendError::InvalidArgument(format!(
                "prefill_chunk: {} tokens (1..={} allowed)",
                t_n, PREFILL_CHUNK
            )));
        }
        self.check_capacity(t_n)?;
        self.ensure_chunk_bufs()?;
        let mut c = self
            .chunk
            .take()
            .ok_or_else(|| BackendError::OperationFailed("chunk buffers missing".into()))?;
        let result = self.prefill_chunk_with(&mut c, tokens);
        self.chunk = Some(c);
        result
    }

    fn prefill_chunk_with(&mut self, c: &mut ChunkBufs, tokens: &[u32]) -> BackendResult<()> {
        let t_n = tokens.len();
        let h = self.config.hidden_size;
        for (t, &tid) in tokens.iter().enumerate() {
            self.embeddings
                .row_into(tid, h, &mut c.embed_host[t * h..(t + 1) * h])?;
        }
        self.stream
            .memcpy_htod(&c.embed_host[..t_n * h], &mut c.hidden.slice_mut(..t_n * h))
            .map_err(op_err)?;
        self.stream
            .memcpy_dtod(&c.hidden, &mut c.residual)
            .map_err(op_err)?;

        for layer_idx in 0..self.config.num_layers {
            self.process_layer_chunk(c, layer_idx, t_n)?;
        }

        let last = c.hidden.slice((t_n - 1) * h..t_n * h);
        self.stream
            .memcpy_dtod(&last, &mut self.hidden)
            .map_err(op_err)?;
        self.pos += t_n;
        Ok(())
    }

    /// One layer over the chunk's `t_n` rows (`c.hidden` == `c.residual`
    /// on entry and exit). Mirrors the serial-residual path of
    /// [`Self::process_layer`].
    fn process_layer_chunk(
        &mut self,
        c: &mut ChunkBufs,
        layer_idx: usize,
        t_n: usize,
    ) -> BackendResult<()> {
        let prefix = format!("blk.{}", layer_idx);
        let h = self.config.hidden_size;
        let eps = self.config.norm_eps;

        norm_gpu_rows(
            &self.kernels,
            &self.weights,
            &self.stream,
            h,
            eps,
            &format!("{}.attn_norm.weight", prefix),
            &format!("{}.attn_norm.bias", prefix),
            0,
            0,
            t_n,
            &c.hidden,
            &mut c.norm,
        )?;

        if self.has_gpu_attention[layer_idx] {
            self.attention_chunk(c, layer_idx, &prefix, t_n)?;
        } else if self.is_deltanet[layer_idx] {
            self.deltanet_chunk(c, layer_idx, &prefix, t_n)?;
        } else {
            return Err(BackendError::OperationFailed(format!(
                "layer {} is not supported by chunked prefill",
                layer_idx
            )));
        }

        add_gpu_rows(
            &self.kernels,
            &self.stream,
            h,
            0,
            t_n,
            &c.residual,
            &c.norm,
            &mut c.hidden,
        )?;
        self.stream
            .memcpy_dtod(&c.hidden, &mut c.residual)
            .map_err(op_err)?;

        // Same FFN-norm choice as `process_layer` (no Gemma sandwich here).
        let ffn_norm = if self.layer_meta[layer_idx].has_post_attn_norm {
            "post_attention_norm"
        } else {
            "ffn_norm"
        };
        norm_gpu_rows(
            &self.kernels,
            &self.weights,
            &self.stream,
            h,
            eps,
            &format!("{}.{}.weight", prefix, ffn_norm),
            &format!("{}.{}.bias", prefix, ffn_norm),
            0,
            0,
            t_n,
            &c.hidden,
            &mut c.norm,
        )?;

        self.dense_ffn_chunk(c, &prefix, t_n)?;

        add_gpu_rows(
            &self.kernels,
            &self.stream,
            h,
            0,
            t_n,
            &c.residual,
            &c.norm,
            &mut c.hidden,
        )?;
        self.stream
            .memcpy_dtod(&c.hidden, &mut c.residual)
            .map_err(op_err)?;
        Ok(())
    }

    /// SiLU-gated dense FFN over `c.norm` rows, result in `c.norm`.
    fn dense_ffn_chunk(
        &mut self,
        c: &mut ChunkBufs,
        prefix: &str,
        t_n: usize,
    ) -> BackendResult<()> {
        let inter = self.config.intermediate_size;
        let h = self.config.hidden_size;
        let gate = format!("{}.ffn_gate.weight", prefix);
        let up = format!("{}.ffn_up.weight", prefix);
        let down = format!("{}.ffn_down.weight", prefix);
        expect_linear_dims(&self.weights, &gate, h, inter)?;
        expect_linear_dims(&self.weights, &up, h, inter)?;
        expect_linear_dims(&self.weights, &down, inter, h)?;
        let (k, s, w) = (&self.kernels, &self.stream, &self.weights);
        linear_gpu_rows(k, w, s, &gate, None, 0, 0, t_n, &c.norm, &mut c.ffn_gate)?;
        linear_gpu_rows(k, w, s, &up, None, 0, 0, t_n, &c.norm, &mut c.ffn_up)?;
        let cfg = LaunchConfig {
            grid_dim: (inter.div_ceil(256) as u32, t_n as u32, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        crate::launch_kernel!(
            s,
            k.silu_f32_rows,
            cfg,
            &c.ffn_gate,
            &mut c.ffn_act,
            &(inter as i32),
            &0i32,
            &0i32,
            &(t_n as i32)
        )
        .map_err(op_err)?;
        mul_gpu_rows(k, s, inter, 0, t_n, &c.ffn_act, &c.ffn_up, &mut c.ffn_gate)?;
        linear_gpu_rows(k, w, s, &down, None, 0, 0, t_n, &c.ffn_gate, &mut c.norm)
    }

    /// Full attention over the chunk: batched Q/K/V and output projections
    /// around the per-token [`Self::attention_core`]. Result in `c.norm`.
    fn attention_chunk(
        &mut self,
        c: &mut ChunkBufs,
        layer_idx: usize,
        prefix: &str,
        t_n: usize,
    ) -> BackendResult<()> {
        let h = self.config.hidden_size;
        let q_name = format!("{}.attn_q.weight", prefix);
        let k_name = format!("{}.attn_k.weight", prefix);
        let v_name = format!("{}.attn_v.weight", prefix);
        let o_name = format!("{}.attn_output.weight", prefix);
        let (_, q_n) = linear_dims(&self.weights, &q_name)?;
        let (_, k_n) = linear_dims(&self.weights, &k_name)?;
        let (_, v_n) = linear_dims(&self.weights, &v_name)?;
        let (o_k, _) = linear_dims(&self.weights, &o_name)?;
        expect_linear_dims(&self.weights, &q_name, h, q_n)?;
        expect_linear_dims(&self.weights, &k_name, h, k_n)?;
        expect_linear_dims(&self.weights, &v_name, h, v_n)?;
        expect_linear_dims(&self.weights, &o_name, o_k, h)?;
        if q_n > self.attn_q_raw.len()
            || k_n > self.attn_k.len()
            || v_n > self.attn_v.len()
            || o_k > self.attn_out.len()
        {
            return Err(BackendError::OperationFailed(format!(
                "layer {}: attention widths exceed the scratch buffers",
                layer_idx
            )));
        }

        for (name, out) in [
            (&q_name, &mut c.attn_q),
            (&k_name, &mut c.attn_k),
            (&v_name, &mut c.attn_v),
        ] {
            let bias = name.replace(".weight", ".bias");
            let bias = self.weights.contains(&bias).then_some(bias);
            linear_gpu_rows(
                &self.kernels,
                &self.weights,
                &self.stream,
                name,
                bias.as_deref(),
                0,
                0,
                t_n,
                &c.norm,
                out,
            )?;
        }

        let attn = self.layer_meta[layer_idx]
            .attn
            .clone()
            .ok_or_else(|| BackendError::OperationFailed("Expected attention layer".into()))?;
        let qp_w = attn.num_heads * attn.key_length;
        let out_w = attn.num_heads * attn.value_length;
        if o_k != out_w || out_w > q_n || qp_w > self.attn_q_proper.len() {
            return Err(BackendError::OperationFailed(format!(
                "layer {}: attention widths (q {}, out-proj in {}) do not match {} heads x {}",
                layer_idx, q_n, o_k, attn.num_heads, attn.value_length
            )));
        }

        // Per token, in order: norms, RoPE, KV cache write.
        for t in 0..t_n {
            self.stream
                .memcpy_dtod(
                    &c.attn_q.slice(t * q_n..(t + 1) * q_n),
                    &mut self.attn_q_raw.slice_mut(..q_n),
                )
                .map_err(op_err)?;
            self.stream
                .memcpy_dtod(
                    &c.attn_k.slice(t * k_n..(t + 1) * k_n),
                    &mut self.attn_k.slice_mut(..k_n),
                )
                .map_err(op_err)?;
            self.stream
                .memcpy_dtod(
                    &c.attn_v.slice(t * v_n..(t + 1) * v_n),
                    &mut self.attn_v.slice_mut(..v_n),
                )
                .map_err(op_err)?;
            self.attention_prep(layer_idx, self.pos + t)?;
            self.stream
                .memcpy_dtod(
                    &self.attn_q_proper.slice(..qp_w),
                    &mut c.attn_qp.slice_mut(t * qp_w..(t + 1) * qp_w),
                )
                .map_err(op_err)?;
            if attn.has_gate {
                self.stream
                    .memcpy_dtod(
                        &self.attn_gate.slice(..out_w),
                        &mut c.attn_gate.slice_mut(t * out_w..(t + 1) * out_w),
                    )
                    .map_err(op_err)?;
            }
        }

        // All the chunk's queries at once, each causal at its own position.
        let k_cache = self.gpu_k_caches[layer_idx]
            .as_ref()
            .ok_or_else(|| BackendError::OperationFailed("Missing GPU K cache".into()))?;
        let v_cache = self.gpu_v_caches[layer_idx]
            .as_ref()
            .ok_or_else(|| BackendError::OperationFailed("Missing GPU V cache".into()))?;
        let max_seq_len = k_cache.len() / (attn.num_kv_heads * attn.key_length).max(1);
        self.kernels.flash_attention_rows(
            &self.stream,
            &c.attn_qp.slice(..),
            &k_cache.slice(..),
            &v_cache.slice(..),
            &mut c.attn_out.slice_mut(..),
            attn.num_heads,
            attn.num_kv_heads,
            attn.key_length,
            max_seq_len,
            self.pos + 1,
            t_n,
            attn.scale,
        )?;

        // Output gate (elementwise over all rows) into `c.attn_q`.
        let proj_in = if attn.has_gate {
            let total = t_n * out_w;
            let cfg = LaunchConfig {
                grid_dim: (total.div_ceil(256) as u32, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            crate::launch_kernel!(
                self.stream,
                self.kernels.attention_gate_sigmoid,
                cfg,
                &c.attn_gate,
                &c.attn_out,
                &mut c.attn_q,
                &(total as i32)
            )
            .map_err(op_err)?;
            &c.attn_q
        } else {
            &c.attn_out
        };

        linear_gpu_rows(
            &self.kernels,
            &self.weights,
            &self.stream,
            &o_name,
            None,
            0,
            0,
            t_n,
            proj_in,
            &mut c.norm,
        )
    }

    /// Gated DeltaNet over the chunk: batched projections, then the conv and
    /// recurrence per token in order, then the batched output projection.
    /// Result in `c.norm`.
    fn deltanet_chunk(
        &mut self,
        c: &mut ChunkBufs,
        layer_idx: usize,
        prefix: &str,
        t_n: usize,
    ) -> BackendResult<()> {
        let dn_cfg = match self.deltanet_config.as_ref() {
            Some(crate::model::deltanet::RecurrentConfig::DeltaNet(c)) => c.clone(),
            _ => return Err(BackendError::OperationFailed("No DeltaNet config".into())),
        };
        let h = self.config.hidden_size;
        let qkv_dim = dn_cfg.qkv_dim;
        let d_inner = dn_cfg.d_inner;
        let nv = dn_cfg.num_v_heads;
        let nk = dn_cfg.num_k_heads;
        let kv_ratio = nv / nk.max(1);
        let ba_len = nk * 2 * kv_ratio;

        let qkv_name = format!("{}.attn_qkv.weight", prefix);
        let gate_name = format!("{}.attn_gate.weight", prefix);
        let out_name = format!("{}.ssm_out.weight", prefix);
        expect_linear_dims(&self.weights, &qkv_name, h, qkv_dim)?;
        expect_linear_dims(&self.weights, &gate_name, h, d_inner)?;
        expect_linear_dims(&self.weights, &out_name, d_inner, h)?;

        let (k, s, w) = (&self.kernels, &self.stream, &self.weights);
        linear_gpu_rows(k, w, s, &qkv_name, None, 0, 0, t_n, &c.norm, &mut c.dn_qkv)?;
        linear_gpu_rows(
            k,
            w,
            s,
            &gate_name,
            None,
            0,
            0,
            t_n,
            &c.norm,
            &mut c.dn_gate_z,
        )?;
        if self.dn_ba_separate {
            let beta_name = format!("{}.ssm_beta.weight", prefix);
            let alpha_name = format!("{}.ssm_alpha.weight", prefix);
            expect_linear_dims(w, &beta_name, h, nv)?;
            expect_linear_dims(w, &alpha_name, h, nv)?;
            linear_gpu_rows(
                k,
                w,
                s,
                &beta_name,
                None,
                0,
                0,
                t_n,
                &c.norm,
                &mut c.dn_beta,
            )?;
            linear_gpu_rows(
                k,
                w,
                s,
                &alpha_name,
                None,
                0,
                0,
                t_n,
                &c.norm,
                &mut c.dn_alpha,
            )?;
            k.deltanet_ba_pack_rows(
                s,
                &c.dn_beta.slice(..t_n * nv),
                &c.dn_alpha.slice(..t_n * nv),
                &mut c.dn_ba.slice_mut(..t_n * ba_len),
                nk,
                nv,
                kv_ratio,
                t_n,
            )?;
        } else {
            let ba_name = format!("{}.ssm_ba.weight", prefix);
            expect_linear_dims(w, &ba_name, h, ba_len)?;
            linear_gpu_rows(k, w, s, &ba_name, None, 0, 0, t_n, &c.norm, &mut c.dn_ba)?;
        }

        let missing = |what: &str| BackendError::OperationFailed(format!("Missing {}", what));
        let conv_state = self.dn_conv_states[layer_idx]
            .as_mut()
            .ok_or_else(|| missing("DeltaNet conv state"))?;
        let ssm_state = self.dn_ssm_states[layer_idx]
            .as_mut()
            .ok_or_else(|| missing("DeltaNet ssm state"))?;
        let conv_w = w
            .get(&format!("{}.ssm_conv1d.weight", prefix))
            .ok_or_else(|| missing("ssm_conv1d.weight"))?;
        let ssm_a = w
            .get(&format!("{}.ssm_a", prefix))
            .ok_or_else(|| missing("ssm_a"))?;
        let dt_bias = w
            .get(&format!("{}.ssm_dt.bias", prefix))
            .ok_or_else(|| missing("ssm_dt.bias"))?;
        let norm_w = w
            .get(&format!("{}.ssm_norm.weight", prefix))
            .ok_or_else(|| missing("ssm_norm.weight"))?;
        let dn_config_gpu = self
            .dn_config_gpu
            .as_ref()
            .ok_or_else(|| missing("DeltaNet config buffer"))?;

        for t in 0..t_n {
            k.deltanet_conv1d_silu(
                s,
                &mut conv_state.slice_mut(..),
                &c.dn_qkv.slice(t * qkv_dim..(t + 1) * qkv_dim),
                &conv_w.data.slice(..),
                &mut c.dn_conv_out.slice_mut(t * qkv_dim..(t + 1) * qkv_dim),
                qkv_dim,
                dn_cfg.conv_kernel,
            )?;
            k.deltanet_recurrent(
                s,
                &mut ssm_state.slice_mut(..),
                &c.dn_conv_out.slice(t * qkv_dim..(t + 1) * qkv_dim),
                &c.dn_gate_z.slice(t * d_inner..(t + 1) * d_inner),
                &c.dn_ba.slice(t * ba_len..(t + 1) * ba_len),
                &ssm_a.data.slice(..),
                &dt_bias.data.slice(..),
                &norm_w.data.slice(..),
                &mut c.dn_out.slice_mut(t * d_inner..(t + 1) * d_inner),
                &dn_config_gpu.slice(..),
                nv,
                self.config.norm_eps,
                dn_cfg.norm_eps,
                dn_cfg.gate_activation,
            )?;
        }

        linear_gpu_rows(k, w, s, &out_name, None, 0, 0, t_n, &c.dn_out, &mut c.norm)
    }

    pub fn position(&self) -> usize {
        self.pos
    }

    fn embed_token(&mut self, token_id: u32) -> BackendResult<()> {
        let hidden_size = self.config.hidden_size;
        self.embeddings
            .row_into(token_id, hidden_size, &mut self.embed_row)?;
        self.stream
            .memcpy_htod(&self.embed_row, &mut self.hidden)
            .map_err(|e| BackendError::OperationFailed(format!("{}", e)))
    }

    fn process_layer(&mut self, layer_idx: usize) -> BackendResult<()> {
        let prefix = format!("blk.{}", layer_idx);
        let hidden_size = self.config.hidden_size;

        // ---- Attention normalization (RMSNorm or LayerNorm) ----
        norm_gpu(
            &self.kernels,
            &self.weights,
            &self.stream,
            hidden_size,
            self.config.norm_eps,
            &format!("{}.attn_norm.weight", prefix),
            &format!("{}.attn_norm.bias", prefix),
            &self.hidden,
            &mut self.hidden_norm,
        )?;

        // ---- Attention (GPU) / DeltaNet (GPU) / Mamba (CPU fallback) ----
        if self.has_gpu_attention[layer_idx] {
            self.attention_gpu_forward(layer_idx)?;
        } else if self.is_deltanet[layer_idx] {
            self.deltanet_gpu_forward(layer_idx, &prefix)?;
        } else if self.is_mamba2[layer_idx] {
            self.mamba2_gpu_forward(layer_idx, &prefix)?;
        } else if self.is_mamba[layer_idx] {
            self.mamba_cpu_forward(layer_idx)?;
        } else {
            return Err(BackendError::OperationFailed(format!(
                "Layer {} has no GPU attention, DeltaNet, or Mamba path",
                layer_idx
            )));
        }

        // For Mamba (FfnLayer::Identity): output = x + ssm(norm(x)), no FFN
        if matches!(self.layer_meta[layer_idx].ffn, FfnKind::Identity) {
            add_gpu(
                &self.kernels,
                &self.stream,
                hidden_size,
                &self.residual,
                &self.hidden_norm,
                &mut self.hidden,
            )?;
            self.stream
                .memcpy_dtod(&self.hidden, &mut self.residual)
                .map_err(|e| BackendError::OperationFailed(format!("{}", e)))?;
            return Ok(());
        }

        // ---- Parallel residual (Phi-2, GPT-NeoX, GPT-J, StableLM) ----
        if self.layer_meta[layer_idx].use_parallel_residual {
            // Both branches use the same norm_out; FFN uses hidden_norm (= norm(x))
            // attn output is already in hidden_norm
            // Save attn_output in residual temporarily
            let mut attn_output_buf = vec![0.0f32; hidden_size];
            self.stream
                .memcpy_dtoh(&self.hidden_norm, &mut attn_output_buf)
                .map_err(|e| BackendError::OperationFailed(format!("{}", e)))?;

            // Re-normalize x for the FFN branch (same input as attention)
            norm_gpu(
                &self.kernels,
                &self.weights,
                &self.stream,
                hidden_size,
                self.config.norm_eps,
                &format!("{}.attn_norm.weight", prefix),
                &format!("{}.attn_norm.bias", prefix),
                &self.residual,
                &mut self.hidden_norm,
            )?;

            // FFN on normalized input
            self.ffn_forward(layer_idx, &prefix)?;

            // output = x + attn_out + ffn_out
            // hidden_norm now holds ffn_out, upload attn_output back
            let attn_gpu = self
                .stream
                .clone_htod(&attn_output_buf)
                .map_err(|e| BackendError::OperationFailed(format!("{}", e)))?;
            // hidden = residual + hidden_norm (ffn_out) + attn_gpu
            // Use ffn_down as scratch to avoid aliased borrow
            add_gpu(
                &self.kernels,
                &self.stream,
                hidden_size,
                &self.residual,
                &self.hidden_norm,
                &mut self.ffn_down,
            )?;
            add_gpu(
                &self.kernels,
                &self.stream,
                hidden_size,
                &self.ffn_down,
                &attn_gpu,
                &mut self.hidden,
            )?;
            self.stream
                .memcpy_dtod(&self.hidden, &mut self.residual)
                .map_err(|e| BackendError::OperationFailed(format!("{}", e)))?;

            return Ok(());
        }

        // ---- Serial residual ----
        // Gemma uses a 4-norm sandwich: post_attention_norm on the attention
        // output BEFORE the residual, a separate pre-FFN norm, a post_ffw_norm on
        // the FFN output before its residual, and a per-layer output scale. Other
        // architectures add the raw attention/FFN outputs directly. `ffn_gate` is
        // reused as scratch (it is >= hidden_size and free at these points).
        let gemma = self.layer_meta[layer_idx].has_post_ffn_norm;
        let lscale = self.layer_meta[layer_idx].layer_output_scale;

        // Add attention residual: hidden = residual + post_attn_norm?(attn_output)
        if gemma {
            norm_gpu(
                &self.kernels,
                &self.weights,
                &self.stream,
                hidden_size,
                self.config.norm_eps,
                &format!("{}.post_attention_norm.weight", prefix),
                &format!("{}.post_attention_norm.bias", prefix),
                &self.hidden_norm,
                &mut self.gemma_scratch,
            )?;
            add_gpu(
                &self.kernels,
                &self.stream,
                hidden_size,
                &self.residual,
                &self.gemma_scratch,
                &mut self.hidden,
            )?;
        } else {
            add_gpu(
                &self.kernels,
                &self.stream,
                hidden_size,
                &self.residual,
                &self.hidden_norm,
                &mut self.hidden,
            )?;
        }
        self.stream
            .memcpy_dtod(&self.hidden, &mut self.residual)
            .map_err(|e| BackendError::OperationFailed(format!("{}", e)))?;

        // ---- FFN normalization ----
        // Gemma: real pre-FFN norm (ffn_norm). Qwen3.5/3.6 MoE: post_attention_norm
        // IS the FFN norm. Others: ffn_norm.
        let (ffn_norm_weight, ffn_norm_bias) =
            if !gemma && self.layer_meta[layer_idx].has_post_attn_norm {
                (
                    format!("{}.post_attention_norm.weight", prefix),
                    format!("{}.post_attention_norm.bias", prefix),
                )
            } else {
                (
                    format!("{}.ffn_norm.weight", prefix),
                    format!("{}.ffn_norm.bias", prefix),
                )
            };
        norm_gpu(
            &self.kernels,
            &self.weights,
            &self.stream,
            hidden_size,
            self.config.norm_eps,
            &ffn_norm_weight,
            &ffn_norm_bias,
            &self.hidden,
            &mut self.hidden_norm,
        )?;

        // ---- FFN (Dense GPU / NoGate GPU / MoE GPU) ----
        self.ffn_forward(layer_idx, &prefix)?;

        // Add FFN residual: hidden = residual + post_ffw_norm?(ffn_output)
        if gemma {
            norm_gpu(
                &self.kernels,
                &self.weights,
                &self.stream,
                hidden_size,
                self.config.norm_eps,
                &format!("{}.post_ffw_norm.weight", prefix),
                &format!("{}.post_ffw_norm.bias", prefix),
                &self.hidden_norm,
                &mut self.gemma_scratch,
            )?;
            add_gpu(
                &self.kernels,
                &self.stream,
                hidden_size,
                &self.residual,
                &self.gemma_scratch,
                &mut self.hidden,
            )?;
        } else {
            add_gpu(
                &self.kernels,
                &self.stream,
                hidden_size,
                &self.residual,
                &self.hidden_norm,
                &mut self.hidden,
            )?;
        }

        // Gemma per-layer output scale: hidden *= layer_output_scale.
        if let Some(scale) = lscale {
            let n = hidden_size;
            let cfg = LaunchConfig {
                grid_dim: (n.div_ceil(256) as u32, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            crate::launch_kernel!(
                self.stream,
                self.kernels.scale_f32,
                cfg,
                &self.hidden,
                &scale,
                &mut self.gemma_scratch,
                &(n as i32)
            )
            .map_err(|e| BackendError::OperationFailed(format!("scale_f32 failed: {}", e)))?;
            self.stream
                .memcpy_dtod(&self.gemma_scratch, &mut self.hidden)
                .map_err(|e| BackendError::OperationFailed(format!("{}", e)))?;
        }

        self.stream
            .memcpy_dtod(&self.hidden, &mut self.residual)
            .map_err(|e| BackendError::OperationFailed(format!("{}", e)))?;

        Ok(())
    }

    /// Run layer `layer_idx`'s FFN on `hidden_norm` (result in `hidden_norm`).
    fn ffn_forward(&mut self, layer_idx: usize, prefix: &str) -> BackendResult<()> {
        match self.layer_meta[layer_idx].ffn {
            FfnKind::Dense { use_gelu } => self.dense_ffn_gpu_forward(prefix, use_gelu),
            FfnKind::NoGate { use_gelu } => self.nogate_ffn_gpu_forward(prefix, use_gelu),
            FfnKind::Moe => self.moe_gpu_forward(layer_idx),
            FfnKind::DeepSeekMoe => Err(BackendError::OperationFailed(
                "Hunyuan-MoE (DeepSeekMoe FFN) is not yet supported on the CUDA GPU backend; use the CPU backend for this model".into(),
            )),
            FfnKind::Identity => Err(BackendError::OperationFailed(format!(
                "layer {} has no FFN",
                layer_idx
            ))),
        }
    }

    // -----------------------------------------------------------------------
    // Attention (fully on GPU: QKV projections, QK norm, partial/full RoPE,
    // KV cache update, attention, optional gating, output projection)
    // -----------------------------------------------------------------------

    fn attention_gpu_forward(&mut self, layer_idx: usize) -> BackendResult<()> {
        let prefix = format!("blk.{}", layer_idx);
        let pos = self.pos;

        // 1. Q/K/V projections on GPU (with optional biases for Phi-2, etc.)
        let q_bias_name = format!("{}.attn_q.bias", prefix);
        let k_bias_name = format!("{}.attn_k.bias", prefix);
        let v_bias_name = format!("{}.attn_v.bias", prefix);
        linear_gpu(
            &self.kernels,
            &self.weights,
            &self.stream,
            &format!("{}.attn_q.weight", prefix),
            if self.weights.contains(&q_bias_name) {
                Some(q_bias_name.as_str())
            } else {
                None
            },
            &self.hidden_norm,
            &mut self.attn_q_raw,
        )?;
        linear_gpu(
            &self.kernels,
            &self.weights,
            &self.stream,
            &format!("{}.attn_k.weight", prefix),
            if self.weights.contains(&k_bias_name) {
                Some(k_bias_name.as_str())
            } else {
                None
            },
            &self.hidden_norm,
            &mut self.attn_k,
        )?;
        linear_gpu(
            &self.kernels,
            &self.weights,
            &self.stream,
            &format!("{}.attn_v.weight", prefix),
            if self.weights.contains(&v_bias_name) {
                Some(v_bias_name.as_str())
            } else {
                None
            },
            &self.hidden_norm,
            &mut self.attn_v,
        )?;

        self.attention_core(layer_idx, pos)?;

        // 8. Output projection: hidden_norm = wo @ attn_out
        linear_gpu(
            &self.kernels,
            &self.weights,
            &self.stream,
            &format!("{}.attn_output.weight", prefix),
            None,
            &self.attn_out,
            &mut self.hidden_norm,
        )?;

        Ok(())
    }

    /// Attention steps after the Q/K/V projections for one token at `pos`:
    /// [`Self::attention_prep`], then attention and the output gate. Reads
    /// `attn_q_raw`/`attn_k`/`attn_v`, writes `attn_out`.
    fn attention_core(&mut self, layer_idx: usize, pos: usize) -> BackendResult<()> {
        self.attention_prep(layer_idx, pos)?;
        self.attention_finish(layer_idx, pos)
    }

    /// Gate split, QK norm, RoPE and V norm for one token at `pos`, and its
    /// K/V cache write. Reads `attn_q_raw`/`attn_k`/`attn_v`; leaves the
    /// query in `attn_q_proper` and the gate in `attn_gate`.
    fn attention_prep(&mut self, layer_idx: usize, pos: usize) -> BackendResult<()> {
        let attn = self.layer_meta[layer_idx]
            .attn
            .clone()
            .ok_or_else(|| BackendError::OperationFailed("Expected attention layer".into()))?;

        let prefix = format!("blk.{}", layer_idx);
        let num_heads = attn.num_heads;
        let num_kv_heads = attn.num_kv_heads;
        let kl = attn.key_length;
        let vl = attn.value_length;
        let rope_dims = attn.rope_dims;
        let rope_at_end = attn.rope_at_end;
        let use_neox = attn.use_neox;
        let has_gate = attn.has_gate;
        let has_q_norm = attn.has_q_norm;
        let has_k_norm = attn.has_k_norm;
        let normalize_v = attn.normalize_v;
        let norm_eps = self.config.norm_eps;
        let freq_base = self.config.freq_base;
        let freq_scale = self.config.freq_scale;

        // 2. Split Q into q_proper and gate if needed
        if has_gate {
            let config = LaunchConfig {
                grid_dim: (num_heads as u32, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            crate::launch_kernel!(
                self.stream,
                self.kernels.split_q_gate,
                config,
                &self.attn_q_raw,
                &mut self.attn_q_proper,
                &mut self.attn_gate,
                &(num_heads as i32),
                &(kl as i32),
                &(vl as i32)
            )
            .map_err(|e| BackendError::OperationFailed(format!("split_q_gate failed: {}", e)))?;
        } else {
            self.stream
                .memcpy_dtod(&self.attn_q_raw, &mut self.attn_q_proper)
                .map_err(|e| BackendError::OperationFailed(format!("{}", e)))?;
        }

        // 3. QK normalization (per-head RMS norm)
        if has_q_norm {
            let norm_name = format!("{}.attn_q_norm.weight", prefix);
            let norm_gpu = self
                .weights
                .get(&norm_name)
                .ok_or_else(|| BackendError::OperationFailed(format!("Missing {}", norm_name)))?;
            let norm_dim = norm_gpu.numel;

            let block_size = 256.min(norm_dim.next_power_of_two());
            let config = LaunchConfig {
                grid_dim: (num_heads as u32, 1, 1),
                block_dim: (block_size as u32, 1, 1),
                shared_mem_bytes: (block_size * 4) as u32,
            };
            crate::launch_kernel!(
                self.stream,
                self.kernels.qk_norm_per_head,
                config,
                &mut self.attn_q_proper,
                &norm_gpu.data,
                &norm_eps,
                &(num_heads as i32),
                &(kl as i32),
                &(norm_dim as i32)
            )
            .map_err(|e| BackendError::OperationFailed(format!("qk_norm Q failed: {}", e)))?;
        }
        if has_k_norm {
            let norm_name = format!("{}.attn_k_norm.weight", prefix);
            let norm_gpu = self
                .weights
                .get(&norm_name)
                .ok_or_else(|| BackendError::OperationFailed(format!("Missing {}", norm_name)))?;
            let norm_dim = norm_gpu.numel;

            let block_size = 256.min(norm_dim.next_power_of_two());
            let config = LaunchConfig {
                grid_dim: (num_kv_heads as u32, 1, 1),
                block_dim: (block_size as u32, 1, 1),
                shared_mem_bytes: (block_size * 4) as u32,
            };
            crate::launch_kernel!(
                self.stream,
                self.kernels.qk_norm_per_head,
                config,
                &mut self.attn_k,
                &norm_gpu.data,
                &norm_eps,
                &(num_kv_heads as i32),
                &(kl as i32),
                &(norm_dim as i32)
            )
            .map_err(|e| BackendError::OperationFailed(format!("qk_norm K failed: {}", e)))?;
        }

        // 4. RoPE (full or partial)
        if rope_dims > 0 && rope_dims < kl {
            let total_blocks = (num_heads + num_kv_heads) as u32;
            let half_rope = (rope_dims / 2) as u32;
            let config = LaunchConfig {
                grid_dim: (total_blocks, 1, 1),
                block_dim: (half_rope.min(256), 1, 1),
                shared_mem_bytes: 0,
            };
            crate::launch_kernel!(
                self.stream,
                self.kernels.partial_rope,
                config,
                &mut self.attn_q_proper,
                &mut self.attn_k,
                &(num_heads as i32),
                &(num_kv_heads as i32),
                &(kl as i32),
                &(rope_dims as i32),
                &(pos as i32),
                &freq_base,
                &freq_scale,
                &(if use_neox { 1i32 } else { 0i32 }),
                &(if rope_at_end { 1i32 } else { 0i32 })
            )
            .map_err(|e| BackendError::OperationFailed(format!("partial_rope failed: {}", e)))?;
        } else {
            let max_heads = num_heads.max(num_kv_heads) as u32;
            let half_dim = (kl / 2) as u32;
            let config = LaunchConfig {
                grid_dim: (max_heads, 1, 1),
                block_dim: (half_dim.min(256), 1, 1),
                shared_mem_bytes: 0,
            };
            crate::launch_kernel!(
                self.stream,
                self.kernels.rope_single_pos,
                config,
                &mut self.attn_q_proper,
                &mut self.attn_k,
                &(num_heads as i32),
                &(num_kv_heads as i32),
                &(kl as i32),
                &(pos as i32),
                &freq_base,
                &freq_scale,
                &(if use_neox { 1i32 } else { 0i32 })
            )
            .map_err(|e| BackendError::OperationFailed(format!("rope_single_pos failed: {}", e)))?;
        }

        // 4b. Gemma 4 V normalization: weightless per-head RMS norm over the value
        // vector (no RoPE, no k-norm). Reuses qk_norm_per_head with a ones weight so
        // the result is `v[d] * rsqrt(mean(v^2) + eps)`, matching the CPU path. For
        // global layers V is the (un-normed, un-roped) key projection output, so this
        // reproduces the reference `value = v_norm(k_proj(x))`.
        if normalize_v {
            let block_size = 256.min(vl.next_power_of_two());
            let config = LaunchConfig {
                grid_dim: (num_kv_heads as u32, 1, 1),
                block_dim: (block_size as u32, 1, 1),
                shared_mem_bytes: (block_size * 4) as u32,
            };
            crate::launch_kernel!(
                self.stream,
                self.kernels.qk_norm_per_head,
                config,
                &mut self.attn_v,
                &self.v_norm_ones,
                &norm_eps,
                &(num_kv_heads as i32),
                &(vl as i32),
                &(vl as i32)
            )
            .map_err(|e| BackendError::OperationFailed(format!("v_norm failed: {}", e)))?;
        }

        // 5. Update GPU KV cache
        let gpu_k_cache = self.gpu_k_caches[layer_idx]
            .as_mut()
            .ok_or_else(|| BackendError::OperationFailed("Missing GPU K cache".into()))?;
        let gpu_v_cache = self.gpu_v_caches[layer_idx]
            .as_mut()
            .ok_or_else(|| BackendError::OperationFailed("Missing GPU V cache".into()))?;

        // K and V heads may differ in width (kl vs vl); the kernel writes
        // each with its own stride into its own cache.
        let max_seq_len = gpu_k_cache.len() / (num_kv_heads * kl);
        let total_kv = num_kv_heads * kl.max(vl);
        let block_size = 256.min(total_kv.next_power_of_two());
        let grid = total_kv.div_ceil(block_size) as u32;
        let config = LaunchConfig {
            grid_dim: (grid, 1, 1),
            block_dim: (block_size as u32, 1, 1),
            shared_mem_bytes: 0,
        };
        crate::launch_kernel!(
            self.stream,
            self.kernels.update_kv_cache,
            config,
            &self.attn_k,
            &self.attn_v,
            &mut *gpu_k_cache,
            &mut *gpu_v_cache,
            &(num_kv_heads as i32),
            &(kl as i32),
            &(vl as i32),
            &(max_seq_len as i32),
            &(pos as i32)
        )
        .map_err(|e| BackendError::OperationFailed(format!("update_kv_cache failed: {}", e)))?;

        Ok(())
    }

    /// Attention of the query at `pos` over cache positions `0..=pos`, then
    /// the output gate. Reads `attn_q_proper`/`attn_gate`, writes `attn_out`.
    fn attention_finish(&mut self, layer_idx: usize, pos: usize) -> BackendResult<()> {
        let attn = self.layer_meta[layer_idx]
            .attn
            .clone()
            .ok_or_else(|| BackendError::OperationFailed("Expected attention layer".into()))?;
        let num_heads = attn.num_heads;
        let num_kv_heads = attn.num_kv_heads;
        let kl = attn.key_length;
        let vl = attn.value_length;
        let scale = attn.scale;
        let has_gate = attn.has_gate;
        let max_seq_len = self.gpu_k_caches[layer_idx]
            .as_ref()
            .map_or(0, |c| c.len() / (num_kv_heads * kl).max(1));

        // 6. Flash Attention — O(vl) shared memory, supports any kv_len
        let kv_len = pos + 1;
        let block_attn = 256u32;
        let shared_bytes = (vl + 256 + 4) * 4;
        let config_attn = LaunchConfig {
            grid_dim: (num_heads as u32, 1, 1),
            block_dim: (block_attn, 1, 1),
            shared_mem_bytes: shared_bytes as u32,
        };
        let k_cache = self.gpu_k_caches[layer_idx]
            .as_ref()
            .ok_or_else(|| BackendError::OperationFailed("Missing GPU K cache".into()))?;
        let v_cache = self.gpu_v_caches[layer_idx]
            .as_ref()
            .ok_or_else(|| BackendError::OperationFailed("Missing GPU V cache".into()))?;
        crate::launch_kernel!(
            self.stream,
            self.kernels.flash_attention_cached,
            config_attn,
            &self.attn_q_proper,
            k_cache,
            v_cache,
            &mut self.attn_out,
            &(num_heads as i32),
            &(num_kv_heads as i32),
            &(kl as i32),
            &(vl as i32),
            &(max_seq_len as i32),
            &(kv_len as i32),
            &scale
        )
        .map_err(|e| {
            BackendError::OperationFailed(format!("flash_attention_cached failed: {}", e))
        })?;

        // 7. Apply attention gate: out = sigmoid(gate) * attn_out
        if has_gate {
            let total = num_heads * vl;
            let bs = 256;
            let grid_gate = total.div_ceil(bs) as u32;
            let config_gate = LaunchConfig {
                grid_dim: (grid_gate, 1, 1),
                block_dim: (bs as u32, 1, 1),
                shared_mem_bytes: 0,
            };
            crate::launch_kernel!(
                self.stream,
                self.kernels.attention_gate_sigmoid,
                config_gate,
                &self.attn_gate,
                &self.attn_out,
                &mut self.attn_q_raw,
                &(total as i32)
            )
            .map_err(|e| BackendError::OperationFailed(format!("attention_gate failed: {}", e)))?;
            let src = self
                .attn_q_raw
                .try_slice(..total)
                .ok_or_else(|| BackendError::OperationFailed("gate slice out of bounds".into()))?;
            let mut dst = self.attn_out.try_slice_mut(..total).ok_or_else(|| {
                BackendError::OperationFailed("gate slice_mut out of bounds".into())
            })?;
            self.stream
                .memcpy_dtod(&src, &mut dst)
                .map_err(|e| BackendError::OperationFailed(format!("{}", e)))?;
        }

        Ok(())
    }

    // -----------------------------------------------------------------------
    // DeltaNet (full GPU: projections + fused kernels)
    // -----------------------------------------------------------------------

    fn deltanet_gpu_forward(&mut self, layer_idx: usize, prefix: &str) -> BackendResult<()> {
        let dn_cfg = match self.deltanet_config.as_ref() {
            Some(crate::model::deltanet::RecurrentConfig::DeltaNet(c)) => c.clone(),
            _ => return Err(BackendError::OperationFailed("No DeltaNet config".into())),
        };

        // 1. QKV projection on GPU
        let dn_qkv = self
            .dn_qkv
            .as_mut()
            .ok_or_else(|| BackendError::OperationFailed("No DeltaNet QKV buffer".into()))?;
        linear_gpu(
            &self.kernels,
            &self.weights,
            &self.stream,
            &format!("{}.attn_qkv.weight", prefix),
            None,
            &self.hidden_norm,
            dn_qkv,
        )?;

        // 2. Gate projection on GPU
        let dn_gate_z = self
            .dn_gate_z
            .as_mut()
            .ok_or_else(|| BackendError::OperationFailed("No DeltaNet gate buffer".into()))?;
        linear_gpu(
            &self.kernels,
            &self.weights,
            &self.stream,
            &format!("{}.attn_gate.weight", prefix),
            None,
            &self.hidden_norm,
            dn_gate_z,
        )?;

        // 3. Beta/Alpha projection on GPU
        let dn_ba = self
            .dn_ba
            .as_mut()
            .ok_or_else(|| BackendError::OperationFailed("No DeltaNet ba buffer".into()))?;

        if self.dn_ba_separate {
            let dn_beta = self
                .dn_beta_tmp
                .as_mut()
                .ok_or_else(|| BackendError::OperationFailed("No DeltaNet beta buffer".into()))?;
            let dn_alpha = self
                .dn_alpha_tmp
                .as_mut()
                .ok_or_else(|| BackendError::OperationFailed("No DeltaNet alpha buffer".into()))?;
            linear_gpu(
                &self.kernels,
                &self.weights,
                &self.stream,
                &format!("{}.ssm_beta.weight", prefix),
                None,
                &self.hidden_norm,
                dn_beta,
            )?;
            linear_gpu(
                &self.kernels,
                &self.weights,
                &self.stream,
                &format!("{}.ssm_alpha.weight", prefix),
                None,
                &self.hidden_norm,
                dn_alpha,
            )?;

            // Pack on the device: no host round trip (and no sync) per token.
            let kv_ratio = dn_cfg.num_v_heads / dn_cfg.num_k_heads.max(1);
            self.kernels.deltanet_ba_pack(
                &self.stream,
                &dn_beta.slice(..),
                &dn_alpha.slice(..),
                &mut dn_ba.slice_mut(..),
                dn_cfg.num_k_heads,
                dn_cfg.num_v_heads,
                kv_ratio,
            )?;
        } else {
            linear_gpu(
                &self.kernels,
                &self.weights,
                &self.stream,
                &format!("{}.ssm_ba.weight", prefix),
                None,
                &self.hidden_norm,
                dn_ba,
            )?;
        }

        // 4. Conv1d + SiLU on GPU
        let conv_state = self.dn_conv_states[layer_idx]
            .as_mut()
            .ok_or_else(|| BackendError::OperationFailed("No DeltaNet conv state".into()))?;

        let conv_w = self
            .weights
            .get(&format!("{}.ssm_conv1d.weight", prefix))
            .ok_or_else(|| BackendError::OperationFailed("Missing ssm_conv1d.weight".into()))?;

        let dn_conv_out = self
            .dn_conv_out
            .as_mut()
            .ok_or_else(|| BackendError::OperationFailed("No DeltaNet conv_out buffer".into()))?;

        {
            let channels = dn_cfg.qkv_dim;
            let config = LaunchConfig {
                grid_dim: (channels.div_ceil(256) as u32, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            crate::launch_kernel!(
                self.stream,
                self.kernels.deltanet_conv1d_silu,
                config,
                &mut *conv_state,
                &*dn_qkv,
                &conv_w.data,
                &mut *dn_conv_out,
                &(channels as i32),
                &(dn_cfg.conv_kernel as i32)
            )
            .map_err(|e| BackendError::OperationFailed(format!("conv1d_silu: {}", e)))?;
        }

        // 5. Recurrent state update on GPU
        let ssm_state = self.dn_ssm_states[layer_idx]
            .as_mut()
            .ok_or_else(|| BackendError::OperationFailed("No DeltaNet ssm state".into()))?;

        let ssm_a = self
            .weights
            .get(&format!("{}.ssm_a", prefix))
            .ok_or_else(|| BackendError::OperationFailed("Missing ssm_a".into()))?;

        let dt_bias = self
            .weights
            .get(&format!("{}.ssm_dt.bias", prefix))
            .ok_or_else(|| BackendError::OperationFailed("Missing ssm_dt.bias".into()))?;

        let norm_w = self
            .weights
            .get(&format!("{}.ssm_norm.weight", prefix))
            .ok_or_else(|| BackendError::OperationFailed("Missing ssm_norm.weight".into()))?;

        let dn_recurrent_out = self.dn_recurrent_out.as_mut().ok_or_else(|| {
            BackendError::OperationFailed("No DeltaNet recurrent_out buffer".into())
        })?;

        let dn_config_gpu = self
            .dn_config_gpu
            .as_ref()
            .ok_or_else(|| BackendError::OperationFailed("No DeltaNet config buffer".into()))?;

        self.kernels
            .deltanet_recurrent(
                &self.stream,
                &mut ssm_state.slice_mut(..),
                &dn_conv_out.slice(..),
                &dn_gate_z.slice(..),
                &dn_ba.slice(..),
                &ssm_a.data.slice(..),
                &dt_bias.data.slice(..),
                &norm_w.data.slice(..),
                &mut dn_recurrent_out.slice_mut(..),
                &dn_config_gpu.slice(..),
                dn_cfg.num_v_heads,
                self.config.norm_eps,
                dn_cfg.norm_eps,
                dn_cfg.gate_activation,
            )
            .map_err(|e| BackendError::OperationFailed(format!("deltanet_recurrent: {}", e)))?;

        // 6. Output projection on GPU → result goes into hidden_norm (reused as scratch)
        linear_gpu(
            &self.kernels,
            &self.weights,
            &self.stream,
            &format!("{}.ssm_out.weight", prefix),
            None,
            dn_recurrent_out as &CudaSlice<f32>,
            &mut self.hidden_norm,
        )?;

        Ok(())
    }

    // -----------------------------------------------------------------------
    // Mamba2 (full GPU path)
    // -----------------------------------------------------------------------

    /// Mamba2 SSD layer fully on GPU: in_proj matmul, conv1d+SiLU (reusing the
    /// generic deltanet_conv1d_silu kernel), per-head recurrent scan + gate,
    /// gated RMSNorm over d_inner, out_proj matmul. Result lands in
    /// hidden_norm, matching the other attention paths.
    fn mamba2_gpu_forward(&mut self, layer_idx: usize, prefix: &str) -> BackendResult<()> {
        let m2_cfg = match self.deltanet_config.as_ref() {
            Some(crate::model::deltanet::RecurrentConfig::Mamba2(c)) => c.clone(),
            _ => return Err(BackendError::OperationFailed("No Mamba2 config".into())),
        };
        let d_inner = m2_cfg.d_inner;
        let conv_ch = m2_cfg.conv_channels();

        // 1. in_proj on GPU: hidden_norm -> [z | x||B||C | dt]
        let m2_in_proj = self
            .m2_in_proj
            .as_mut()
            .ok_or_else(|| BackendError::OperationFailed("No Mamba2 in_proj buffer".into()))?;
        linear_gpu(
            &self.kernels,
            &self.weights,
            &self.stream,
            &format!("{}.ssm_in.weight", prefix),
            None,
            &self.hidden_norm,
            m2_in_proj,
        )?;

        // 2. Slice out the x||B||C channels for the conv kernel
        let m2_xbc = self
            .m2_xbc
            .as_mut()
            .ok_or_else(|| BackendError::OperationFailed("No Mamba2 xbc buffer".into()))?;
        self.stream
            .memcpy_dtod(&m2_in_proj.slice(d_inner..d_inner + conv_ch), m2_xbc)
            .map_err(|e| BackendError::OperationFailed(format!("xbc slice: {}", e)))?;

        // 3. Conv1d + bias + SiLU on GPU
        let conv_state = self.m2_conv_states[layer_idx]
            .as_mut()
            .ok_or_else(|| BackendError::OperationFailed("No Mamba2 conv state".into()))?;
        let conv_w = self
            .weights
            .get(&format!("{}.ssm_conv1d.weight", prefix))
            .ok_or_else(|| BackendError::OperationFailed("Missing ssm_conv1d.weight".into()))?;
        let conv_b = self.weights.get(&format!("{}.ssm_conv1d.bias", prefix));
        let has_bias = conv_b.is_some();
        // The kernel needs a valid pointer even when there is no bias; reuse
        // the weight buffer as a dummy that is never read (has_bias = 0).
        let conv_b = conv_b.unwrap_or(conv_w);
        let m2_conv_out = self
            .m2_conv_out
            .as_mut()
            .ok_or_else(|| BackendError::OperationFailed("No Mamba2 conv_out buffer".into()))?;
        {
            let config = LaunchConfig {
                grid_dim: (conv_ch.div_ceil(256) as u32, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            crate::launch_kernel!(
                self.stream,
                self.kernels.mamba2_conv1d_silu,
                config,
                &mut *conv_state,
                &*m2_xbc,
                &conv_w.data,
                &conv_b.data,
                &mut *m2_conv_out,
                &(conv_ch as i32),
                &(m2_cfg.conv_kernel as i32),
                &(has_bias as i32)
            )
            .map_err(|e| BackendError::OperationFailed(format!("mamba2 conv1d_silu: {}", e)))?;
        }

        // 4. Per-head recurrent scan + silu(z) gate
        let ssm_state = self.m2_ssm_states[layer_idx]
            .as_mut()
            .ok_or_else(|| BackendError::OperationFailed("No Mamba2 ssm state".into()))?;
        let ssm_a = self
            .weights
            .get(&format!("{}.ssm_a", prefix))
            .ok_or_else(|| BackendError::OperationFailed("Missing ssm_a".into()))?;
        let ssm_d = self
            .weights
            .get(&format!("{}.ssm_d", prefix))
            .unwrap_or(ssm_a);
        let dt_bias = self
            .weights
            .get(&format!("{}.ssm_dt.bias", prefix))
            .ok_or_else(|| BackendError::OperationFailed("Missing ssm_dt.bias".into()))?;
        let m2_y = self
            .m2_y
            .as_mut()
            .ok_or_else(|| BackendError::OperationFailed("No Mamba2 y buffer".into()))?;
        let m2_config_gpu = self
            .m2_config_gpu
            .as_ref()
            .ok_or_else(|| BackendError::OperationFailed("No Mamba2 config buffer".into()))?;
        {
            let config = LaunchConfig {
                grid_dim: (m2_cfg.n_heads as u32, 1, 1),
                block_dim: (1, 1, 1),
                shared_mem_bytes: 0,
            };
            crate::launch_kernel!(
                self.stream,
                self.kernels.mamba2_recurrent,
                config,
                &mut *ssm_state,
                &*m2_conv_out,
                &*m2_in_proj,
                &ssm_a.data,
                &ssm_d.data,
                &dt_bias.data,
                &mut *m2_y,
                m2_config_gpu
            )
            .map_err(|e| BackendError::OperationFailed(format!("mamba2_recurrent: {}", e)))?;
        }

        // 5. Gated RMSNorm with per-group statistics (ssm_norm is [d_inner/g, g])
        let m2_y_normed = self
            .m2_y_normed
            .as_mut()
            .ok_or_else(|| BackendError::OperationFailed("No Mamba2 y_normed buffer".into()))?;
        let norm_w = self
            .weights
            .get(&format!("{}.ssm_norm.weight", prefix))
            .ok_or_else(|| BackendError::OperationFailed("Missing ssm_norm.weight".into()))?;
        {
            let config = LaunchConfig {
                grid_dim: (m2_cfg.n_groups as u32, 1, 1),
                block_dim: (1, 1, 1),
                shared_mem_bytes: 0,
            };
            crate::launch_kernel!(
                self.stream,
                self.kernels.mamba2_group_norm,
                config,
                &*m2_y,
                &norm_w.data,
                &mut *m2_y_normed,
                &((d_inner / m2_cfg.n_groups) as i32),
                &self.config.norm_eps
            )
            .map_err(|e| BackendError::OperationFailed(format!("mamba2_group_norm: {}", e)))?;
        }

        // 6. out_proj on GPU → hidden_norm (scratch, matching other paths)
        linear_gpu(
            &self.kernels,
            &self.weights,
            &self.stream,
            &format!("{}.ssm_out.weight", prefix),
            None,
            m2_y_normed as &CudaSlice<f32>,
            &mut self.hidden_norm,
        )?;

        Ok(())
    }

    // -----------------------------------------------------------------------
    // Dense FFN (existing GPU path)
    // -----------------------------------------------------------------------

    fn dense_ffn_gpu_forward(&mut self, prefix: &str, use_gelu: bool) -> BackendResult<()> {
        linear_gpu(
            &self.kernels,
            &self.weights,
            &self.stream,
            &format!("{}.ffn_gate.weight", prefix),
            None,
            &self.hidden_norm,
            &mut self.ffn_gate,
        )?;
        linear_gpu(
            &self.kernels,
            &self.weights,
            &self.stream,
            &format!("{}.ffn_up.weight", prefix),
            None,
            &self.hidden_norm,
            &mut self.ffn_up,
        )?;

        if use_gelu {
            gelu_gpu(
                &self.kernels,
                &self.stream,
                self.config.intermediate_size,
                &mut self.ffn_gate,
            )?;
        } else {
            silu_gpu(
                &self.kernels,
                &self.stream,
                self.config.intermediate_size,
                &mut self.ffn_gate,
            )?;
        }

        mul_gpu(
            &self.kernels,
            &self.stream,
            self.config.intermediate_size,
            &self.ffn_gate,
            &self.ffn_up,
            &mut self.ffn_down,
        )?;

        linear_gpu(
            &self.kernels,
            &self.weights,
            &self.stream,
            &format!("{}.ffn_down.weight", prefix),
            None,
            &self.ffn_down,
            &mut self.hidden_norm,
        )?;

        Ok(())
    }

    // -----------------------------------------------------------------------
    // NoGate FFN (Phi-2, GPT-NeoX, etc.): out = down(act(up(x)))
    // -----------------------------------------------------------------------

    fn nogate_ffn_gpu_forward(&mut self, prefix: &str, use_gelu: bool) -> BackendResult<()> {
        let up_bias = format!("{}.ffn_up.bias", prefix);
        let down_bias = format!("{}.ffn_down.bias", prefix);

        linear_gpu(
            &self.kernels,
            &self.weights,
            &self.stream,
            &format!("{}.ffn_up.weight", prefix),
            if self.weights.contains(&up_bias) {
                Some(up_bias.as_str())
            } else {
                None
            },
            &self.hidden_norm,
            &mut self.ffn_up,
        )?;

        // Activation: GELU for Phi-2 etc., SiLU for others
        if use_gelu {
            let n = self.config.intermediate_size;
            let config = LaunchConfig {
                grid_dim: (n.div_ceil(256) as u32, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            crate::launch_kernel!(
                self.stream,
                self.kernels.gelu_inplace,
                config,
                &mut self.ffn_up,
                &(n as i32)
            )
            .map_err(|e| BackendError::OperationFailed(format!("gelu_inplace: {}", e)))?;
        } else {
            silu_gpu(
                &self.kernels,
                &self.stream,
                self.config.intermediate_size,
                &mut self.ffn_up,
            )?;
        }

        linear_gpu(
            &self.kernels,
            &self.weights,
            &self.stream,
            &format!("{}.ffn_down.weight", prefix),
            if self.weights.contains(&down_bias) {
                Some(down_bias.as_str())
            } else {
                None
            },
            &self.ffn_up,
            &mut self.hidden_norm,
        )?;

        Ok(())
    }

    // -----------------------------------------------------------------------
    // Mamba SSM (CPU fallback — Mamba SSM is inherently sequential)
    // -----------------------------------------------------------------------

    fn mamba_cpu_forward(&mut self, layer_idx: usize) -> BackendResult<()> {
        let hidden_size = self.config.hidden_size;

        // Download normalized hidden state from GPU to CPU
        let norm_data = self
            .stream
            .clone_dtoh(&self.hidden_norm)
            .map_err(|e| BackendError::OperationFailed(format!("{}", e)))?;
        let norm_tensor = Tensor::from_f32(&norm_data, vec![hidden_size])
            .map_err(|e| BackendError::OperationFailed(format!("{}", e)))?;

        // Run Mamba forward on CPU
        let mamba_state = self.mamba_states[layer_idx]
            .as_mut()
            .ok_or_else(|| BackendError::OperationFailed("Missing Mamba state".into()))?;
        let mb_state = match mamba_state {
            crate::model::deltanet::RecurrentLayerState::Mamba(ms) => ms,
            _ => return Err(BackendError::OperationFailed("Expected Mamba state".into())),
        };

        let mamba_layer = match self.layers.get(layer_idx).map(|l| &l.attn_layer) {
            Some(AttentionLayer::Mamba(mb)) => mb,
            _ => return Err(BackendError::OperationFailed("Expected Mamba layer".into())),
        };

        let output = mamba_layer
            .forward(&norm_tensor, mb_state, &self.cpu_backend)
            .map_err(|e| BackendError::OperationFailed(format!("Mamba forward: {}", e)))?;

        // Upload result back to GPU
        let out_data = output
            .as_f32()
            .map_err(|e| BackendError::OperationFailed(format!("{}", e)))?;
        self.stream
            .memcpy_htod(out_data, &mut self.hidden_norm)
            .map_err(|e| BackendError::OperationFailed(format!("{}", e)))?;

        Ok(())
    }

    // -----------------------------------------------------------------------
    // MoE (full GPU: router + stream active expert weights + GPU compute)
    // -----------------------------------------------------------------------

    fn moe_gpu_forward(&mut self, layer_idx: usize) -> BackendResult<()> {
        let prefix = format!("blk.{}", layer_idx);
        let hidden_size = self.config.hidden_size;
        let expert_intermediate = self.config.expert_intermediate;

        // 1. Router projection on GPU (weights already uploaded)
        let moe = self
            .layers
            .get(layer_idx)
            .and_then(|l| l.moe())
            .ok_or_else(|| BackendError::OperationFailed("Expected MoE layer".into()))?;

        let num_experts = moe.num_experts();
        let top_k = moe.num_experts_per_token();

        // Router: compute logits on GPU, then download for top-k selection
        let mut router_logits_gpu = self
            .stream
            .alloc_zeros::<f32>(num_experts)
            .map_err(|e| BackendError::AllocationFailed(format!("{}", e)))?;

        linear_gpu(
            &self.kernels,
            &self.weights,
            &self.stream,
            &format!("{}.ffn_gate_inp.weight", prefix),
            None,
            &self.hidden_norm,
            &mut router_logits_gpu,
        )?;

        // Download router logits to CPU for top-k selection (~2 KB)
        let mut logits_cpu = self
            .stream
            .clone_dtoh(&router_logits_gpu)
            .map_err(|e| BackendError::OperationFailed(format!("{}", e)))?;

        // Normalize logits (subtract max for numerical stability)
        let max_logit = logits_cpu.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        for l in &mut logits_cpu {
            *l -= max_logit;
        }

        // Top-k selection on CPU
        let mut indexed: Vec<(usize, f32)> = logits_cpu.iter().cloned().enumerate().collect();
        indexed.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

        let top_indices: Vec<usize> = indexed[..top_k].iter().map(|(i, _)| *i).collect();
        let top_logits: Vec<f32> = indexed[..top_k].iter().map(|(_, l)| *l).collect();

        // Softmax over top-k to get routing weights
        let max_val = top_logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let exp_sum: f32 = top_logits.iter().map(|&l| (l - max_val).exp()).sum();
        let routing_weights: Vec<f32> = top_logits
            .iter()
            .map(|&l| (l - max_val).exp() / exp_sum)
            .collect();

        // 2. Zero accumulator
        let zeros = vec![0.0f32; hidden_size];
        self.stream
            .memcpy_htod(&zeros, &mut self.moe_hidden)
            .map_err(|e| BackendError::OperationFailed(format!("{}", e)))?;

        // 3. For each selected expert: upload weights, compute on GPU, accumulate
        for (sel_idx, &expert_idx) in top_indices.iter().enumerate() {
            let weight = routing_weights[sel_idx];
            let residents = moe.experts.as_resident().ok_or_else(|| {
                BackendError::OperationFailed(
                    "CUDA MoE path requires resident experts (GPU streaming is only \
                     supported for DeepSeek/MLA-family models; drop --streaming or the \
                     GPU flag for this architecture, or use CPU)"
                        .into(),
                )
            })?;
            let expert = &residents[expert_idx];

            // Upload expert weights to GPU scratch store (transposed for kernels)
            let gate_name = format!("{}.moe_scratch.gate", prefix);
            let up_name = format!("{}.moe_scratch.up", prefix);
            let down_name = format!("{}.moe_scratch.down", prefix);

            super::dequant_weights::upload_expert_weight_to_store(
                &mut self.weights,
                &gate_name,
                &expert.gate_proj,
            )?;
            super::dequant_weights::upload_expert_weight_to_store(
                &mut self.weights,
                &up_name,
                &expert.up_proj,
            )?;
            super::dequant_weights::upload_expert_weight_to_store(
                &mut self.weights,
                &down_name,
                &expert.down_proj,
            )?;

            // Gate projection: hidden_norm → moe_expert_gate
            linear_gpu(
                &self.kernels,
                &self.weights,
                &self.stream,
                &gate_name,
                None,
                &self.hidden_norm,
                &mut self.moe_expert_gate,
            )?;

            // SiLU(gate)
            silu_gpu(
                &self.kernels,
                &self.stream,
                expert_intermediate,
                &mut self.moe_expert_gate,
            )?;

            // Up projection: hidden_norm → moe_expert_up
            linear_gpu(
                &self.kernels,
                &self.weights,
                &self.stream,
                &up_name,
                None,
                &self.hidden_norm,
                &mut self.moe_expert_up,
            )?;

            // gate * up → moe_expert_down (reuse as intermediate)
            mul_gpu(
                &self.kernels,
                &self.stream,
                expert_intermediate,
                &self.moe_expert_gate,
                &self.moe_expert_up,
                &mut self.moe_expert_down,
            )?;

            // Down projection: intermediate → moe_expert_out
            linear_gpu(
                &self.kernels,
                &self.weights,
                &self.stream,
                &down_name,
                None,
                &self.moe_expert_down,
                &mut self.moe_expert_out,
            )?;

            // Weighted accumulation: moe_hidden += weight * expert_out
            scaled_add_gpu(
                &self.kernels,
                &self.stream,
                hidden_size,
                &mut self.moe_hidden,
                &self.moe_expert_out,
                weight,
            )?;
        }

        // 4. Shared experts (always active, on GPU)
        let has_shared = !moe.shared_experts.is_empty();
        if has_shared {
            // Shared expert gate (sigmoid) if present
            let gate_scale = if self
                .weights
                .contains(&format!("{}.ffn_gate_shexp_gate", prefix))
            {
                // Download hidden_norm to CPU to compute dot product for sigmoid gate
                let h = self
                    .stream
                    .clone_dtoh(&self.hidden_norm)
                    .map_err(|e| BackendError::OperationFailed(format!("{}", e)))?;
                let gw = moe
                    .shared_expert_gate
                    .as_ref()
                    .and_then(|t| t.as_f32().ok())
                    .map(|d| d.to_vec())
                    .unwrap_or_default();
                let len = hidden_size.min(gw.len());
                let dot = simd::dot_f32(&h[..len], &gw[..len]);
                1.0 / (1.0 + (-dot).exp())
            } else {
                1.0
            };

            for se_idx in 0..moe.shared_experts.len() {
                let gate_name = format!("{}.ffn_gate_shexp.{}.weight", prefix, se_idx);
                let up_name = format!("{}.ffn_up_shexp.{}.weight", prefix, se_idx);
                let down_name = format!("{}.ffn_down_shexp.{}.weight", prefix, se_idx);

                linear_gpu(
                    &self.kernels,
                    &self.weights,
                    &self.stream,
                    &gate_name,
                    None,
                    &self.hidden_norm,
                    &mut self.moe_expert_gate,
                )?;

                silu_gpu(
                    &self.kernels,
                    &self.stream,
                    expert_intermediate,
                    &mut self.moe_expert_gate,
                )?;

                linear_gpu(
                    &self.kernels,
                    &self.weights,
                    &self.stream,
                    &up_name,
                    None,
                    &self.hidden_norm,
                    &mut self.moe_expert_up,
                )?;

                mul_gpu(
                    &self.kernels,
                    &self.stream,
                    expert_intermediate,
                    &self.moe_expert_gate,
                    &self.moe_expert_up,
                    &mut self.moe_expert_down,
                )?;

                linear_gpu(
                    &self.kernels,
                    &self.weights,
                    &self.stream,
                    &down_name,
                    None,
                    &self.moe_expert_down,
                    &mut self.moe_expert_out,
                )?;

                scaled_add_gpu(
                    &self.kernels,
                    &self.stream,
                    hidden_size,
                    &mut self.moe_hidden,
                    &self.moe_expert_out,
                    gate_scale,
                )?;
            }
        }

        // 5. Copy MoE result to hidden_norm (used by residual add)
        self.stream
            .memcpy_dtod(&self.moe_hidden, &mut self.hidden_norm)
            .map_err(|e| BackendError::OperationFailed(format!("{}", e)))?;

        Ok(())
    }

    // (Attention is handled via CPU roundtrip in attention_cpu_forward)
}

// ---------------------------------------------------------------------------
// GpuInference trait implementation
// ---------------------------------------------------------------------------

impl crate::backend::GpuInference for GpuOnlyInference {
    fn forward(&mut self, token_id: u32) -> crate::backend::BackendResult<Vec<f32>> {
        GpuOnlyInference::forward(self, token_id)
    }
    fn prefill_token(&mut self, token_id: u32) -> crate::backend::BackendResult<()> {
        GpuOnlyInference::prefill_token(self, token_id)
    }
    fn reset(&mut self) {
        GpuOnlyInference::reset(self)
    }
    fn position(&self) -> usize {
        GpuOnlyInference::position(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::{GgmlType, GgufBuilder, MetadataValue, TensorToWrite};
    use crate::model::Model;

    /// Deterministic weights in `[-scale, scale]`.
    fn seeded(n: usize, seed: u64, scale: f32) -> Vec<u8> {
        let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let mut out = Vec::with_capacity(n * 4);
        for _ in 0..n {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let u = (s >> 40) as f32 / (1u64 << 24) as f32;
            out.extend_from_slice(&((u * 2.0 - 1.0) * scale).to_le_bytes());
        }
        out
    }

    /// Tiny F32 LLaMA GGUF with separate per-head key and value lengths:
    /// Q/K heads are `kl` wide, V heads are `vl` wide.
    fn write_llama_kv_gguf(path: &std::path::Path, kl: usize, vl: usize) {
        let hidden = 32usize;
        let heads = 4usize;
        let kv_heads = 2usize;
        let ff = 48usize;
        let vocab = 64usize;
        let layers = 2usize;
        let u = |v: usize| MetadataValue::Uint32(v as u32);
        let mut b = GgufBuilder::new()
            .architecture("llama")
            .metadata("llama.embedding_length", u(hidden))
            .metadata("llama.context_length", u(64))
            .metadata("llama.block_count", u(layers))
            .metadata("llama.feed_forward_length", u(ff))
            .metadata("llama.attention.head_count", u(heads))
            .metadata("llama.attention.head_count_kv", u(kv_heads))
            .metadata("llama.attention.key_length", u(kl))
            .metadata("llama.attention.value_length", u(vl))
            .metadata("llama.rope.dimension_count", u(kl))
            .metadata(
                "llama.attention.layer_norm_rms_epsilon",
                MetadataValue::Float32(1e-5),
            )
            .metadata("llama.rope.freq_base", MetadataValue::Float32(10000.0));
        let mut seed = 1u64;
        let mut add = |b: GgufBuilder, name: String, dims: Vec<u64>, scale: f32| {
            seed += 1;
            let n = dims.iter().product::<u64>() as usize;
            b.tensor(TensorToWrite::new(
                name,
                dims,
                GgmlType::F32,
                seeded(n, seed, scale),
            ))
        };
        let h = hidden as u64;
        b = add(b, "token_embd.weight".into(), vec![h, vocab as u64], 1.0);
        b = add(b, "output_norm.weight".into(), vec![h], 1.0);
        b = add(b, "output.weight".into(), vec![h, vocab as u64], 0.3);
        for l in 0..layers {
            let p = format!("blk.{l}");
            b = add(b, format!("{p}.attn_norm.weight"), vec![h], 1.0);
            b = add(
                b,
                format!("{p}.attn_q.weight"),
                vec![h, (heads * kl) as u64],
                0.4,
            );
            b = add(
                b,
                format!("{p}.attn_k.weight"),
                vec![h, (kv_heads * kl) as u64],
                0.4,
            );
            b = add(
                b,
                format!("{p}.attn_v.weight"),
                vec![h, (kv_heads * vl) as u64],
                0.4,
            );
            b = add(
                b,
                format!("{p}.attn_output.weight"),
                vec![(heads * vl) as u64, h],
                0.3,
            );
            b = add(b, format!("{p}.ffn_norm.weight"), vec![h], 1.0);
            b = add(b, format!("{p}.ffn_gate.weight"), vec![h, ff as u64], 0.3);
            b = add(b, format!("{p}.ffn_up.weight"), vec![h, ff as u64], 0.3);
            b = add(b, format!("{p}.ffn_down.weight"), vec![ff as u64, h], 0.3);
        }
        b.write_to_file(path).unwrap();
    }

    /// Raw little-endian F32 payload of `name` in the written GGUF.
    fn gguf_f32(file: &crate::gguf::GgufFile, name: &str) -> Vec<f32> {
        file.tensor_data(name)
            .unwrap_or_else(|| panic!("missing {name}"))
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect()
    }

    /// `y[o] = sum_i w[o * inp + i] * x[i]` (GGUF `[inp, out]` weights).
    fn host_linear(w: &[f32], x: &[f32], out: usize) -> Vec<f32> {
        let inp = x.len();
        (0..out)
            .map(|o| {
                w[o * inp..(o + 1) * inp]
                    .iter()
                    .zip(x)
                    .map(|(a, b)| a * b)
                    .sum()
            })
            .collect()
    }

    fn host_rms_norm(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
        let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
        let inv = 1.0 / (ms + eps).sqrt();
        x.iter().zip(w).map(|(v, g)| v * inv * g).collect()
    }

    /// Independent host forward of the `write_llama_kv_gguf` model, written
    /// from the LLaMA definition with separate key (`kl`) and value (`vl`)
    /// head widths: per-token logits for `tokens`. Used as the oracle for
    /// kl != vl, where the generic CPU model's single-width KV cache cannot
    /// run; for kl == vl it is itself checked against the CPU model.
    fn host_llama_kv_logits(path: &std::path::Path, tokens: &[u32]) -> Vec<Vec<f32>> {
        let file = crate::gguf::GgufFile::open(path).unwrap();
        let (hidden, heads, kv_heads, ff, vocab, layers) = (32usize, 4, 2, 48, 64, 2);
        let meta = |k: &str| match file.data.metadata.get(k) {
            Some(MetadataValue::Uint32(v)) => *v as usize,
            other => panic!("{k}: {other:?}"),
        };
        let (kl, vl) = (
            meta("llama.attention.key_length"),
            meta("llama.attention.value_length"),
        );
        let eps = 1e-5f32;
        let scale = 1.0 / (kl as f32).sqrt();
        let group = heads / kv_heads;
        let embd = gguf_f32(&file, "token_embd.weight");
        let w = |n: &str| gguf_f32(&file, n);
        let mut k_cache: Vec<Vec<Vec<f32>>> = vec![Vec::new(); layers];
        let mut v_cache: Vec<Vec<Vec<f32>>> = vec![Vec::new(); layers];
        let mut all = Vec::new();
        for (pos, &t) in tokens.iter().enumerate() {
            let t = t as usize;
            let mut x = embd[t * hidden..(t + 1) * hidden].to_vec();
            for l in 0..layers {
                let p = format!("blk.{l}");
                let xn = host_rms_norm(&x, &w(&format!("{p}.attn_norm.weight")), eps);
                let mut q = host_linear(&w(&format!("{p}.attn_q.weight")), &xn, heads * kl);
                let mut k = host_linear(&w(&format!("{p}.attn_k.weight")), &xn, kv_heads * kl);
                let v = host_linear(&w(&format!("{p}.attn_v.weight")), &xn, kv_heads * vl);
                // Normal (adjacent-pair) RoPE over the whole key width.
                for i in 0..kl / 2 {
                    let theta = pos as f32 / 10000f32.powf((2 * i) as f32 / kl as f32);
                    let (sin, cos) = theta.sin_cos();
                    for head in q.chunks_mut(kl).chain(k.chunks_mut(kl)) {
                        let (a, b) = (head[2 * i], head[2 * i + 1]);
                        head[2 * i] = a * cos - b * sin;
                        head[2 * i + 1] = b * cos + a * sin;
                    }
                }
                k_cache[l].push(k);
                v_cache[l].push(v);
                let mut attn = vec![0.0f32; heads * vl];
                for h in 0..heads {
                    let kvh = h / group;
                    let qh = &q[h * kl..(h + 1) * kl];
                    let scores: Vec<f32> = k_cache[l]
                        .iter()
                        .map(|kp| {
                            let kh = &kp[kvh * kl..(kvh + 1) * kl];
                            qh.iter().zip(kh).map(|(a, b)| a * b).sum::<f32>() * scale
                        })
                        .collect();
                    let mx = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                    let e: Vec<f32> = scores.iter().map(|s| (s - mx).exp()).collect();
                    let sum: f32 = e.iter().sum();
                    for (j, vp) in v_cache[l].iter().enumerate() {
                        let vh = &vp[kvh * vl..(kvh + 1) * vl];
                        for d in 0..vl {
                            attn[h * vl + d] += e[j] / sum * vh[d];
                        }
                    }
                }
                let o = host_linear(&w(&format!("{p}.attn_output.weight")), &attn, hidden);
                for (xi, oi) in x.iter_mut().zip(&o) {
                    *xi += oi;
                }
                let xn = host_rms_norm(&x, &w(&format!("{p}.ffn_norm.weight")), eps);
                let g = host_linear(&w(&format!("{p}.ffn_gate.weight")), &xn, ff);
                let u = host_linear(&w(&format!("{p}.ffn_up.weight")), &xn, ff);
                let act: Vec<f32> = g
                    .iter()
                    .zip(&u)
                    .map(|(g, u)| g / (1.0 + (-g).exp()) * u)
                    .collect();
                let d = host_linear(&w(&format!("{p}.ffn_down.weight")), &act, hidden);
                for (xi, di) in x.iter_mut().zip(&d) {
                    *xi += di;
                }
            }
            let xn = host_rms_norm(&x, &w("output_norm.weight"), eps);
            all.push(host_linear(&w("output.weight"), &xn, vocab));
        }
        all
    }

    fn assert_logits_close(got: &[f32], want: &[f32], what: &str) {
        assert_eq!(got.len(), want.len(), "{what}: logits length");
        let max_diff = got
            .iter()
            .zip(want)
            .fold(0f32, |m, (a, b)| m.max((a - b).abs()));
        let ref_max = want.iter().fold(0f32, |m, v| m.max(v.abs()));
        assert!(
            max_diff <= 1e-3 * ref_max.max(1.0),
            "{what}: max |got - want| = {max_diff:e} (ref max {ref_max})"
        );
    }

    /// Per-token logits from the GPU-only engine (per-token attention path)
    /// match the host oracle at every position for the given key/value head
    /// lengths. The oracle is checked against the CPU model when kl == vl.
    fn assert_gpu_logits_match_host(kl: usize, vl: usize) {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("kv.gguf");
        write_llama_kv_gguf(&path, kl, vl);
        let tokens: Vec<u32> = (0..12u32).map(|i| (i * 13 + 5) % 64).collect();
        let want = host_llama_kv_logits(&path, &tokens);

        if kl == vl {
            let cpu_model = crate::model::load_llama_model(&path).unwrap();
            let mut ctx = cpu_model.create_context(Arc::new(CpuBackend::new()));
            for (pos, &t) in tokens.iter().enumerate() {
                let logits = cpu_model.forward(&[t], &mut ctx).unwrap();
                assert_logits_close(
                    logits.as_f32().unwrap(),
                    &want[pos],
                    &format!("host oracle vs CPU model, pos {pos}"),
                );
            }
        }

        let gpu_model = crate::model::load_llama_model(&path).unwrap();
        let mut engine = GpuOnlyInference::from_model(gpu_model, 64).unwrap();
        for (pos, &t) in tokens.iter().enumerate() {
            let got = engine.forward(t).unwrap();
            assert_logits_close(&got, &want[pos], &format!("kl={kl} vl={vl} gpu pos {pos}"));
        }
    }

    /// Tiny F32 pure-Mamba2 GGUF (no FFN): hidden 32, d_inner 64,
    /// d_state 16, 8 heads of 8, 2 groups, conv kernel 4.
    fn write_mamba2_gguf(path: &std::path::Path) {
        let (hidden, d_inner, d_state, n_heads, groups, conv) = (32usize, 64, 16, 8, 2, 4);
        let (vocab, layers) = (64usize, 2usize);
        let conv_ch = d_inner + 2 * groups * d_state;
        let in_out = 2 * d_inner + 2 * groups * d_state + n_heads;
        let u = |v: usize| MetadataValue::Uint32(v as u32);
        let mut b = GgufBuilder::new()
            .architecture("mamba2")
            .metadata("mamba2.embedding_length", u(hidden))
            .metadata("mamba2.context_length", u(64))
            .metadata("mamba2.block_count", u(layers))
            .metadata("mamba2.ssm.inner_size", u(d_inner))
            .metadata("mamba2.ssm.state_size", u(d_state))
            .metadata("mamba2.ssm.time_step_rank", u(n_heads))
            .metadata("mamba2.ssm.group_count", u(groups))
            .metadata("mamba2.ssm.conv_kernel", u(conv))
            .metadata(
                "mamba2.attention.layer_norm_rms_epsilon",
                MetadataValue::Float32(1e-5),
            );
        let mut seed = 100u64;
        let mut add = |b: GgufBuilder, name: String, dims: Vec<u64>, scale: f32| {
            seed += 1;
            let n = dims.iter().product::<u64>() as usize;
            b.tensor(TensorToWrite::new(
                name,
                dims,
                GgmlType::F32,
                seeded(n, seed, scale),
            ))
        };
        let h = hidden as u64;
        b = add(b, "token_embd.weight".into(), vec![h, vocab as u64], 1.0);
        b = add(b, "output_norm.weight".into(), vec![h], 1.0);
        b = add(b, "output.weight".into(), vec![h, vocab as u64], 0.3);
        for l in 0..layers {
            let p = format!("blk.{l}");
            b = add(b, format!("{p}.attn_norm.weight"), vec![h], 1.0);
            b = add(b, format!("{p}.ssm_in.weight"), vec![h, in_out as u64], 0.3);
            b = add(
                b,
                format!("{p}.ssm_conv1d.weight"),
                vec![conv as u64, conv_ch as u64],
                0.5,
            );
            b = add(b, format!("{p}.ssm_conv1d.bias"), vec![conv_ch as u64], 0.1);
            b = add(b, format!("{p}.ssm_dt.bias"), vec![n_heads as u64], 0.5);
            // Decay must be negative (decay = exp(dt * A)).
            let a: Vec<u8> = (0..n_heads)
                .flat_map(|i| (-(0.5 + 0.25 * i as f32)).to_le_bytes())
                .collect();
            b = b.tensor(TensorToWrite::new(
                format!("{p}.ssm_a"),
                vec![n_heads as u64],
                GgmlType::F32,
                a,
            ));
            b = add(b, format!("{p}.ssm_d"), vec![n_heads as u64], 0.5);
            b = add(b, format!("{p}.ssm_norm.weight"), vec![d_inner as u64], 1.0);
            b = add(
                b,
                format!("{p}.ssm_out.weight"),
                vec![d_inner as u64, h],
                0.3,
            );
        }
        b.write_to_file(path).unwrap();
    }

    /// The streaming loader takes its Mamba2 geometry from the loaded layer
    /// (the loader's own derivation), so its logits match the CPU model.
    #[test]
    fn from_source_mamba2_matches_cpu() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("m2.gguf");
        write_mamba2_gguf(&path);
        let tokens: Vec<u32> = (0..10u32).map(|i| (i * 7 + 3) % 64).collect();

        let cpu_model = crate::model::ModelLoader::load(&path)
            .unwrap()
            .build_model()
            .unwrap();
        let mut ctx = cpu_model.create_context(Arc::new(CpuBackend::new()));
        let loader = crate::model::ModelLoader::load(&path).unwrap();
        let config = loader.config().clone();
        let opts = GpuOnlyOptions {
            keep_bf16: false,
            hidden_only: false,
        };
        let mut engine = GpuOnlyInference::from_source(&loader, &config, 64, opts).unwrap();
        for (pos, &t) in tokens.iter().enumerate() {
            let want = cpu_model.forward(&[t], &mut ctx).unwrap();
            let got = engine.forward(t).unwrap();
            assert_logits_close(&got, want.as_f32().unwrap(), &format!("mamba2 pos {pos}"));
        }
    }

    #[test]
    fn per_token_attention_matches_host_equal_kv_lengths() {
        assert_gpu_logits_match_host(16, 16);
    }

    #[test]
    fn per_token_attention_matches_host_value_shorter_than_key() {
        assert_gpu_logits_match_host(16, 8);
    }

    #[test]
    fn per_token_attention_matches_host_value_longer_than_key() {
        assert_gpu_logits_match_host(8, 16);
    }
}
