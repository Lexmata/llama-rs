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
use crate::model::LlamaModel;
use crate::model::layers::{AttentionLayer, FfnLayer, TransformerLayer};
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
    // CPU copy of dequantized embeddings
    cpu_embeddings: Vec<f32>,
    // Owned model layers (for accessing MoE expert weights and CPU attention at inference time)
    layers: Vec<TransformerLayer>,
    // CPU backend for running attention forward passes
    cpu_backend: CpuBackend,
    // CPU KV caches (kept as fallback for unsupported attention configs)
    cpu_k_caches: Vec<Option<Tensor>>,
    cpu_v_caches: Vec<Option<Tensor>>,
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
    /// LM-head bias (Phi-2, GPT-J style heads), added on the host after the
    /// logits are read back, as the host `Linear` adds it.
    output_bias: Option<Vec<f32>>,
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
    /// Final logit softcap (Gemma 2 / 4), 0.0 = off.
    final_logit_softcap: f32,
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

        if let Some(bias_name) = bias_name
            && let Some(bias) = weights.get(bias_name)
        {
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
        }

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

    if let Some(bias_name) = bias_name
        && let Some(bias) = weights.get(bias_name)
    {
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
    }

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
    /// Why this engine cannot run `model` faithfully, or `None` when it can.
    ///
    /// Call it before [`Self::from_model`], which consumes the model: a
    /// caller that gets `Some` keeps the model and falls back to another
    /// path instead of computing different logits from the host forward.
    /// The engine has no Gemma 4 per-layer input embeddings (PLIE), no
    /// cross-layer KV sharing and no DeepSeek-style MoE gating (Hunyuan-MoE,
    /// Hy3), which would otherwise fail on the first token after the model
    /// is gone.
    pub fn unsupported_reason(model: &LlamaModel) -> Option<String> {
        // The shared-expert gate is read as f32 on the host side of the MoE
        // step (the loader always hands over F32; guard the invariant).
        if let Some(i) = model.layers().iter().position(|l| {
            l.moe()
                .and_then(|m| m.shared_expert_gate.as_ref())
                .is_some_and(|g| g.dtype() != crate::tensor::DType::F32)
        }) {
            return Some(format!(
                "the fused CUDA engine reads the shared-expert gate as f32, but layer {i}'s is not"
            ));
        }
        if let Some(i) = model.layers().iter().position(|l| {
            matches!(&l.ffn_layer, crate::model::layers::FfnLayer::Dense(f)
                if f.w_gate.bias.is_some() || f.w_up.bias.is_some() || f.w_down.bias.is_some())
        }) {
            return Some(format!(
                "the fused CUDA engine does not add gated feed-forward biases (layer {i})"
            ));
        }
        if let Some((i, width)) = model.first_irregular_ffn_width() {
            return Some(format!(
                "the fused CUDA engine sizes its FFN buffers for {} but layer {i} is {width} wide",
                model.config().intermediate_size
            ));
        }
        if let Some(i) = model.layers().iter().position(|l| {
            matches!(&l.ffn_layer, crate::model::layers::FfnLayer::Moe(m)
                if !crate::model::moe::experts_are_resident(m))
        }) {
            return Some(format!(
                "the fused CUDA engine needs resident experts, but layer {i} streams them"
            ));
        }
        if let Some(i) = model.layers().iter().position(|l| {
            matches!(&l.ffn_layer, crate::model::layers::FfnLayer::Moe(m)
                if crate::model::moe::experts_need_gelu_or_clamp(m))
        }) {
            return Some(format!(
                "the fused CUDA engine runs MoE experts as plain SiLU, but layer {i} has GELU \
                 or clamped-SwiGLU experts"
            ));
        }
        if let Some(i) = model
            .layers()
            .iter()
            .position(|l| matches!(l.ffn_layer, crate::model::layers::FfnLayer::DeepSeekMoe(_)))
        {
            return Some(format!(
                "the fused CUDA engine does not implement DeepSeek-style MoE gating (layer {i})"
            ));
        }
        if model.has_per_layer_embeddings() {
            return Some(
                "the fused CUDA engine does not implement per-layer input embeddings (PLIE)"
                    .to_string(),
            );
        }
        if let Some(sources) = &model.config().kv_source_layer
            && sources.iter().enumerate().any(|(i, &src)| src != i)
        {
            return Some(
                "the fused CUDA engine does not implement cross-layer KV sharing".to_string(),
            );
        }
        // The V cache is written and read with the key stride, so a layer
        // whose value width differs from its key width would read wrong V.
        if let Some((i, a)) = model
            .layers()
            .iter()
            .enumerate()
            .filter_map(|(i, l)| l.attention().map(|a| (i, a)))
            .find(|(_, a)| a.key_length != a.value_length)
        {
            return Some(format!(
                "the fused CUDA engine does not implement value width {} != key width {} \
                 (layer {i})",
                a.value_length, a.key_length
            ));
        }
        None
    }

    pub fn from_model(model: LlamaModel, max_seq_len: usize) -> BackendResult<Self> {
        if let Some(reason) = Self::unsupported_reason(&model) {
            return Err(BackendError::InitializationFailed(reason));
        }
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

        let has_gpu_attention: Vec<bool> = layers
            .iter()
            .enumerate()
            .map(|(i, layer)| {
                layer.attention().is_some() && weights.contains(&format!("blk.{}.attn_q.weight", i))
            })
            .collect();

        let is_deltanet: Vec<bool> = layers
            .iter()
            .map(|l| matches!(&l.attn_layer, AttentionLayer::DeltaNet(_)))
            .collect();

        let is_mamba: Vec<bool> = layers
            .iter()
            .map(|l| matches!(&l.attn_layer, AttentionLayer::Mamba(_)))
            .collect();

        let is_mamba2: Vec<bool> = layers
            .iter()
            .map(|l| matches!(&l.attn_layer, AttentionLayer::Mamba2(_)))
            .collect();

        // Initialize Mamba recurrent states for CPU-side SSM computation
        let mamba_states: Vec<Option<crate::model::deltanet::RecurrentLayerState>> = layers
            .iter()
            .map(|l| {
                if let AttentionLayer::Mamba(mb) = &l.attn_layer {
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

        let output_bias = match &output.bias {
            Some(b) => Some(
                b.as_f32()
                    .map_err(|e| BackendError::InitializationFailed(format!("output.bias: {e}")))?
                    .to_vec(),
            ),
            None => None,
        };
        let config = InferenceConfig {
            hidden_size: model_config.hidden_size,
            intermediate_size: model_config.intermediate_size,
            num_layers: model_config.num_layers,
            norm_eps: model_config.norm_eps,
            freq_base: model_config.rope_config.freq_base,
            freq_scale: model_config.rope_config.freq_scale,
            final_logit_softcap: model_config.final_logit_softcap,
        };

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
        // Holds the gate*up product (intermediate wide) before the down
        // projection reads it, and hidden-size scratch elsewhere.
        let ffn_down = alloc(model_config.hidden_size.max(model_config.intermediate_size))?;
        let logits = alloc(model_config.vocab_size)?;

        // MoE scratch buffers. The gate / up / gate*up intermediates hold one
        // expert's activations, so they are sized for the widest routed or
        // shared expert in any layer (a shared expert can be wider than the
        // routed ones, and layers can differ).
        let widest_expert = layers
            .iter()
            .filter_map(|l| l.moe())
            .flat_map(|m| {
                m.experts
                    .as_resident()
                    .into_iter()
                    .flatten()
                    .chain(m.shared_experts.iter())
                    .map(|e| e.gate_proj.shape()[1])
            })
            .max()
            .unwrap_or(0)
            .max(expert_intermediate);
        let moe_hidden = alloc(model_config.hidden_size)?;
        let moe_expert_out = alloc(model_config.hidden_size)?;
        let moe_expert_gate = alloc(widest_expert)?;
        let moe_expert_up = alloc(widest_expert)?;
        let moe_expert_down = alloc(widest_expert.max(model_config.hidden_size))?;

        // KV caches — GPU primary, CPU fallback
        let cpu_backend = CpuBackend::new();
        let mut cpu_k_caches: Vec<Option<Tensor>> = Vec::with_capacity(model_config.num_layers);
        let mut cpu_v_caches: Vec<Option<Tensor>> = Vec::with_capacity(model_config.num_layers);
        let mut gpu_k_caches: Vec<Option<CudaSlice<f32>>> =
            Vec::with_capacity(model_config.num_layers);
        let mut gpu_v_caches: Vec<Option<CudaSlice<f32>>> =
            Vec::with_capacity(model_config.num_layers);

        let mut max_q_out = 0usize;
        let mut max_kv_flat = 0usize;
        let mut max_attn_flat = 0usize;

        for i in 0..model_config.num_layers {
            if has_gpu_attention[i] {
                if let Some(attn) = layers[i].attention() {
                    let kl = attn.key_length;
                    let vl = attn.value_length;
                    // Per-layer KV head count (Gemma 4: 8 for sliding layers, 1 for
                    // global). Using the scalar model_config.num_kv_heads here would
                    // under/over-size the cache for heterogeneous-attention models.
                    let nkv = attn.num_kv_heads;
                    let kv_size = nkv * max_seq_len * kl;
                    let kv_v_size = nkv * max_seq_len * vl;

                    cpu_k_caches.push(Some(Tensor::zeros(vec![nkv, max_seq_len, kl], DType::F32)));
                    cpu_v_caches.push(Some(Tensor::zeros(vec![nkv, max_seq_len, vl], DType::F32)));
                    gpu_k_caches.push(Some(alloc(kv_size)?));
                    gpu_v_caches.push(Some(alloc(kv_v_size)?));

                    max_q_out = max_q_out.max(attn.wq.out_features);
                    max_kv_flat = max_kv_flat.max(nkv * kl);
                    max_kv_flat = max_kv_flat.max(nkv * vl);
                    max_attn_flat = max_attn_flat.max(model_config.num_heads * vl.max(kl));
                } else {
                    cpu_k_caches.push(None);
                    cpu_v_caches.push(None);
                    gpu_k_caches.push(None);
                    gpu_v_caches.push(None);
                }
            } else {
                cpu_k_caches.push(None);
                cpu_v_caches.push(None);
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

            dn_ba_separate = weights.contains("blk.0.ssm_beta.weight");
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
        let moe_count = layers.iter().filter(|l| l.moe().is_some()).count();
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
            cpu_embeddings,
            layers,
            cpu_backend,
            cpu_k_caches,
            cpu_v_caches,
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
            output_bias,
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

        let mut logits = self
            .stream
            .clone_dtoh(&self.logits)
            .map_err(|e| BackendError::OperationFailed(format!("{}", e)))?;

        if let Some(bias) = &self.output_bias {
            for (l, b) in logits.iter_mut().zip(bias) {
                *l += b;
            }
        }

        // Final logit softcapping (Gemma 2 / 4), as the host forward applies it.
        let cap = self.config.final_logit_softcap;
        if cap > 0.0 {
            for v in logits.iter_mut() {
                *v = cap * (*v / cap).tanh();
            }
        }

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

    pub fn reset(&mut self) {
        self.pos = 0;
        // Zero DeltaNet states
        for cs in self.dn_conv_states.iter_mut().flatten() {
            let len = cs.len();
            let _ = self.stream.memcpy_htod(&vec![0.0f32; len], cs);
        }
        for ss in self.dn_ssm_states.iter_mut().flatten() {
            let len = ss.len();
            let _ = self.stream.memcpy_htod(&vec![0.0f32; len], ss);
        }
        // Zero CPU KV caches
        for kc in self.cpu_k_caches.iter_mut().flatten() {
            if let Ok(data) = kc.as_f32_mut() {
                data.fill(0.0);
            }
        }
        for vc in self.cpu_v_caches.iter_mut().flatten() {
            if let Ok(data) = vc.as_f32_mut() {
                data.fill(0.0);
            }
        }
        // Zero GPU KV caches
        for kc in self.gpu_k_caches.iter_mut().flatten() {
            let len = kc.len();
            let _ = self.stream.memcpy_htod(&vec![0.0f32; len], kc);
        }
        for vc in self.gpu_v_caches.iter_mut().flatten() {
            let len = vc.len();
            let _ = self.stream.memcpy_htod(&vec![0.0f32; len], vc);
        }
        // Reset Mamba states
        for ms in self.mamba_states.iter_mut().flatten() {
            ms.reset();
        }
    }

    pub fn position(&self) -> usize {
        self.pos
    }

    fn embed_token(&mut self, token_id: u32) -> BackendResult<()> {
        let hidden_size = self.config.hidden_size;
        let offset = token_id as usize * hidden_size;
        self.stream
            .memcpy_htod(
                &self.cpu_embeddings[offset..offset + hidden_size],
                &mut self.hidden,
            )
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
        if matches!(self.layers[layer_idx].ffn_layer, FfnLayer::Identity) {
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
        if self.layers[layer_idx].use_parallel_residual {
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
            match &self.layers[layer_idx].ffn_layer {
                FfnLayer::Dense(ffn) => {
                    let g = ffn.use_gelu;
                    self.dense_ffn_gpu_forward(&prefix, g)?
                }
                FfnLayer::NoGate(_) => self.nogate_ffn_gpu_forward(&prefix)?,
                FfnLayer::Moe(_) => self.moe_gpu_forward(layer_idx)?,
                FfnLayer::DeepSeekMoe(_) => {
                    return Err(BackendError::OperationFailed(
                        "Hunyuan-MoE (DeepSeekMoe FFN) is not yet supported on the CUDA GPU backend; use the CPU backend for this model".into(),
                    ));
                }
                FfnLayer::Identity => unreachable!(),
            }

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
        let gemma = self.layers[layer_idx].post_ffn_norm.is_some();
        let lscale = self.layers[layer_idx].layer_output_scale;
        // As on the host: a `post_attn_norm` always normalizes the attention
        // output before its residual (the loader remaps a Qwen 3.5 / 3.6
        // `post_attention_norm`, which is their FFN norm, into `ffn_norm`).
        let post_attn = self.layers[layer_idx].post_attn_norm.is_some();

        // Add attention residual: hidden = residual + post_attn_norm?(attn_output)
        if post_attn {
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
        // Always `ffn_norm`, as on the host (see `post_attn` above).
        let (ffn_norm_weight, ffn_norm_bias) = (
            format!("{}.ffn_norm.weight", prefix),
            format!("{}.ffn_norm.bias", prefix),
        );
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
        match &self.layers[layer_idx].ffn_layer {
            FfnLayer::Dense(ffn) => {
                let g = ffn.use_gelu;
                self.dense_ffn_gpu_forward(&prefix, g)?
            }
            FfnLayer::NoGate(_) => self.nogate_ffn_gpu_forward(&prefix)?,
            FfnLayer::Moe(_) => self.moe_gpu_forward(layer_idx)?,
            FfnLayer::DeepSeekMoe(_) => {
                return Err(BackendError::OperationFailed(
                    "Hunyuan-MoE (DeepSeekMoe FFN) is not yet supported on the CUDA GPU backend; use the CPU backend for this model".into(),
                ));
            }
            FfnLayer::Identity => unreachable!(),
        }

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

    // -----------------------------------------------------------------------
    // Attention (fully on GPU: QKV projections, QK norm, partial/full RoPE,
    // KV cache update, attention, optional gating, output projection)
    // -----------------------------------------------------------------------

    fn attention_gpu_forward(&mut self, layer_idx: usize) -> BackendResult<()> {
        let attn = self.layers[layer_idx]
            .attention()
            .ok_or_else(|| BackendError::OperationFailed("Expected attention layer".into()))?;

        let prefix = format!("blk.{}", layer_idx);
        let num_heads = attn.num_heads;
        let num_kv_heads = attn.num_kv_heads;
        let kl = attn.key_length;
        let vl = attn.value_length;
        let rope_dims = attn.rope_dims;
        let rope_partial_at_end = attn.rope_partial_at_end;
        let rope_freq_dim = attn.rope_freq_dim;
        let sliding_window = attn.sliding_window;
        let softcap = attn.attn_logit_softcap;
        let scale = attn.scale;
        let use_neox = attn.use_neox_rope;
        let has_gate = attn.has_attention_gate;
        let qk_norm_after_rope = attn.qk_norm_after_rope;
        let normalize_v = attn.normalize_v;
        let norm_eps = self.config.norm_eps;
        // Per-layer RoPE base (Gemma 4 sliding layers), as the host forward
        // reads `rope_freq_base_override`; 0.0 means the model-wide base.
        let layer_base = self.layers[layer_idx].rope_freq_base_override;
        let freq_base = if layer_base > 0.0 {
            layer_base
        } else {
            self.config.freq_base
        };
        let freq_scale = self.config.freq_scale;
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

        // 3. QK normalization (per-head RMS norm), before RoPE unless the
        // layer applies it after (Hunyuan), as the host forward does.
        if !qk_norm_after_rope {
            self.qk_norm_gpu(layer_idx, num_heads, num_kv_heads, kl, norm_eps)?;
        }

        // 4. RoPE (full or partial)
        if rope_dims > 0 && rope_dims < kl {
            // Same leading/trailing choice as the host forward.
            let rope_offset = if rope_partial_at_end {
                kl - rope_dims
            } else {
                0
            };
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
                &(rope_offset as i32),
                &(pos as i32),
                &freq_base,
                &freq_scale,
                &(if use_neox { 1i32 } else { 0i32 }),
                &(rope_freq_dim as i32)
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

        if qk_norm_after_rope {
            self.qk_norm_gpu(layer_idx, num_heads, num_kv_heads, kl, norm_eps)?;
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

        let max_seq_len = gpu_k_cache.len() / (num_kv_heads * kl);
        let total_kv = num_kv_heads * kl;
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
            &(max_seq_len as i32),
            &(pos as i32)
        )
        .map_err(|e| BackendError::OperationFailed(format!("update_kv_cache failed: {}", e)))?;

        // The cache update above and the attention kernel both stride V by
        // `kl`; a layer whose value width differs is refused by
        // `unsupported_reason`, so reaching here with one is a bug.
        if vl != kl {
            return Err(BackendError::OperationFailed(format!(
                "{prefix}: value width {vl} != key width {kl} is not supported by the fused \
                 CUDA engine"
            )));
        }

        // 6. Flash Attention — O(head_dim) shared memory, supports any kv_len.
        // A sliding window of `w` keeps the last `w` keys (the current one
        // included), as the host forward does; Gemma-2 logit softcapping is
        // applied to the scaled scores before the softmax.
        let kv_len = pos + 1;
        let kv_start = if sliding_window > 0 {
            kv_len.saturating_sub(sliding_window)
        } else {
            0
        };
        let block_attn = 256u32;
        let shared_bytes = (kl + 256 + 4) * 4;
        let config_attn = LaunchConfig {
            grid_dim: (num_heads as u32, 1, 1),
            block_dim: (block_attn, 1, 1),
            shared_mem_bytes: shared_bytes as u32,
        };
        crate::launch_kernel!(
            self.stream,
            self.kernels.flash_attention_cached,
            config_attn,
            &self.attn_q_proper,
            self.gpu_k_caches[layer_idx].as_ref().unwrap(),
            self.gpu_v_caches[layer_idx].as_ref().unwrap(),
            &mut self.attn_out,
            &(num_heads as i32),
            &(num_kv_heads as i32),
            &(kl as i32),
            &(max_seq_len as i32),
            &(kv_len as i32),
            &scale,
            &(kv_start as i32),
            &softcap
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

    /// Per-head RMS norm of Q and K in place (`q_norm` / `k_norm`, when the
    /// layer has them).
    fn qk_norm_gpu(
        &mut self,
        layer_idx: usize,
        num_heads: usize,
        num_kv_heads: usize,
        kl: usize,
        norm_eps: f32,
    ) -> BackendResult<()> {
        let (has_q_norm, has_k_norm) = match self.layers[layer_idx].attention() {
            Some(a) => (a.q_norm.is_some(), a.k_norm.is_some()),
            None => (false, false),
        };
        if has_q_norm {
            let q_norm = self.layers[layer_idx]
                .attention()
                .and_then(|a| a.q_norm.as_ref())
                .ok_or_else(|| BackendError::OperationFailed("Missing q_norm".into()))?;
            let norm_w = q_norm
                .weight
                .as_f32()
                .map_err(|e| BackendError::OperationFailed(format!("{}", e)))?;
            let norm_dim = norm_w.len();
            let norm_gpu = self
                .stream
                .clone_htod(norm_w)
                .map_err(|e| BackendError::OperationFailed(format!("{}", e)))?;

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
                &norm_gpu,
                &norm_eps,
                &(num_heads as i32),
                &(kl as i32),
                &(norm_dim as i32)
            )
            .map_err(|e| BackendError::OperationFailed(format!("qk_norm Q failed: {}", e)))?;
        }
        if has_k_norm {
            let k_norm = self.layers[layer_idx]
                .attention()
                .and_then(|a| a.k_norm.as_ref())
                .ok_or_else(|| BackendError::OperationFailed("Missing k_norm".into()))?;
            let norm_w = k_norm
                .weight
                .as_f32()
                .map_err(|e| BackendError::OperationFailed(format!("{}", e)))?;
            let norm_dim = norm_w.len();
            let norm_gpu = self
                .stream
                .clone_htod(norm_w)
                .map_err(|e| BackendError::OperationFailed(format!("{}", e)))?;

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
                &norm_gpu,
                &norm_eps,
                &(num_kv_heads as i32),
                &(kl as i32),
                &(norm_dim as i32)
            )
            .map_err(|e| BackendError::OperationFailed(format!("qk_norm K failed: {}", e)))?;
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

            let beta_cpu = self
                .stream
                .clone_dtoh(dn_beta)
                .map_err(|e| BackendError::OperationFailed(format!("beta download: {}", e)))?;
            let alpha_cpu = self
                .stream
                .clone_dtoh(dn_alpha)
                .map_err(|e| BackendError::OperationFailed(format!("alpha download: {}", e)))?;

            let kv_ratio = dn_cfg.num_v_heads / dn_cfg.num_k_heads.max(1);
            let mut ba_combined = vec![0.0f32; dn_cfg.num_k_heads * 2 * kv_ratio];
            for kh in 0..dn_cfg.num_k_heads {
                for r in 0..kv_ratio {
                    let vh = kh * kv_ratio + r;
                    let group_offset = kh * 2 * kv_ratio;
                    ba_combined[group_offset + r] = beta_cpu[vh];
                    ba_combined[group_offset + kv_ratio + r] = alpha_cpu[vh];
                }
            }

            self.stream
                .memcpy_htod(&ba_combined, dn_ba)
                .map_err(|e| BackendError::OperationFailed(format!("ba upload: {}", e)))?;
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

    fn nogate_ffn_gpu_forward(&mut self, prefix: &str) -> BackendResult<()> {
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

        // Determine activation: GELU for Phi-2 etc., SiLU for others
        let use_gelu = self
            .layers
            .iter()
            .find_map(|l| l.no_gate_ffn())
            .is_some_and(|f| f.use_gelu);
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

        let mamba_layer = match &self.layers[layer_idx].attn_layer {
            AttentionLayer::Mamba(mb) => mb,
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

        // 1. Router projection on GPU (weights already uploaded)
        let moe = self.layers[layer_idx]
            .moe()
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

        // Download router logits to CPU for top-k selection (~2 KB), then
        // select with the host router's own semantics (top-k renormalization
        // per `norm_topk_prob`; Qwen2-MoE keeps the full-softmax weights).
        let logits_cpu = self
            .stream
            .clone_dtoh(&router_logits_gpu)
            .map_err(|e| BackendError::OperationFailed(format!("{}", e)))?;
        let router_top_k = moe.router.top_k();
        if router_top_k != top_k || top_k > logits_cpu.len() {
            return Err(BackendError::InvalidArgument(format!(
                "{prefix}: MoE router top_k {router_top_k} (layer top_k {top_k}) does not fit \
                 {} experts",
                logits_cpu.len()
            )));
        }
        let (top_indices, routing_weights) = moe.router.select(logits_cpu);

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
            let expert_width = expert.gate_proj.shape()[1];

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
                expert_width,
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
                expert_width,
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
                let shared_width = moe.shared_experts[se_idx].gate_proj.shape()[1];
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
                    shared_width,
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
                    shared_width,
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
