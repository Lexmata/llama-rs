//! Fused Qwen3.8-Flash-Next (`qwen4exp`) GPU inference engine.
//!
//! Mirrors [`super::v4_gpu`]'s true-fused shape (a persistent device scratch
//! arena plus a per-op kernel chain) rather than [`super::v41_gpu`]'s hybrid
//! shape. Static weights stay device-resident, the hyper-connection blocks run
//! through the `hc_mix`/`hc_combine` kernels, and the GDN recurrence, dense
//! attention (device KV cache) and MoE expert dispatch each have their own
//! device block. QSA/indexer layers and PLE stay host-orchestrated through the
//! per-op CUDA backend, since the device blocks do not own their state.
//!
//! [`crate::model::qwen4exp::qwen4exp_forward_range`] stays the single
//! orchestrator. The engine implements
//! [`crate::model::qwen4exp::Qwen4ExpHcHook`], so the per-layer HC, GDN,
//! attention and MoE invocations are handed to the device blocks; a block that
//! cannot handle a layer returns `None` and the same `Backend` trait the CPU
//! path uses runs it. A `None` hook is the pure host path.
//!
//! Init never fails a load: [`Qwen4ExpGpuInference::from_model`] returns
//! `Result`, and the dispatch falls back to the per-op path / CPU on any error.

use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream, CudaView, LaunchConfig};

use crate::backend::{Backend, BackendError, BackendResult, GpuInference};
use crate::model::deltanet::{BetaAlphaProjection, DeltaNetConfig, DeltaNetLayer};
use crate::model::layers::{FfnLayer, Linear};
use crate::model::qwen4exp::{
    HcBlock, Qwen4ExpAttention, Qwen4ExpHcHook, Qwen4ExpMixer, Qwen4ExpModel,
    qwen4exp_attention_inv_freq,
};
use crate::model::{Model, ModelError, ModelResult};
use crate::tensor::{DType, Tensor};

use super::CudaBackend;
use super::dequant_weights::GpuWeightStore;
use super::kernels::{CudaKernels, HcMixScratch, HcWeight, validate_hc_quant_weight};

// Test-only injection scoped to the calling thread: the dispatch tests force
// the fused constructor to fail so the fused -> per-op -> CPU degrade chain
// can be exercised on a healthy GPU host. A `thread_local` (not a process
// static) keeps it from racing with the parity tests, which build a real
// fused engine on their own threads. Compiled out of every non-test build.
#[cfg(test)]
thread_local! {
    static FORCE_FUSED_INIT_FAILURE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Set this thread's forced-failure flag; see [`FORCE_FUSED_INIT_FAILURE`].
#[cfg(test)]
pub(crate) fn force_fused_init_failure_for_test(force: bool) {
    FORCE_FUSED_INIT_FAILURE.with(|f| f.set(force));
}

// Thread-scoped injection that makes the next `DnDevice::reset` fail, so the
// reset-failure -> host-fallback path can be exercised on a healthy device.
#[cfg(test)]
thread_local! {
    static FORCE_DN_RESET_FAILURE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Force this thread's device-GDN reset to fail; see [`FORCE_DN_RESET_FAILURE`].
#[cfg(test)]
pub(crate) fn force_dn_reset_failure_for_test(force: bool) {
    FORCE_DN_RESET_FAILURE.with(|f| f.set(force));
}

fn alloc_f32(stream: &Arc<CudaStream>, n: usize, what: &str) -> BackendResult<CudaSlice<f32>> {
    stream
        .alloc_zeros::<f32>(n.max(1))
        .map_err(|e| BackendError::AllocationFailed(format!("qwen4exp {what} scratch: {e}")))
}

/// Persistent device scratch, reused across the four HC calls of every layer
/// and across tokens (the forward is sequential). Sized once at init for
/// `max_t` tokens.
struct Scratch {
    /// `[n_embd, hc, max_t]` residual, row-major with the token axis last.
    res: CudaSlice<f32>,
    /// `[n_embd, max_t]` mixed read.
    mixed: CudaSlice<f32>,
    /// `[hc, max_t]` injection.
    inject: CudaSlice<f32>,
    /// `[n_embd, max_t]` sub-block output staged for `hc_combine`.
    block_out: CudaSlice<f32>,
    /// `[n_embd, hc, max_t]` combine output.
    combined: CudaSlice<f32>,
    /// Reusable intermediates for every `hc_mix` call, so the two
    /// hyper-connection reads of each layer allocate nothing per call.
    mix: HcMixScratch,
}

impl Scratch {
    fn new(
        stream: &Arc<CudaStream>,
        n_embd: usize,
        hc: usize,
        max_rank: usize,
        max_t: usize,
    ) -> BackendResult<Self> {
        let res_len = n_embd
            .checked_mul(hc)
            .and_then(|v| v.checked_mul(max_t))
            .ok_or_else(|| {
                BackendError::AllocationFailed("qwen4exp res scratch overflow".into())
            })?;
        let n_t = n_embd.checked_mul(max_t).ok_or_else(|| {
            BackendError::AllocationFailed("qwen4exp mixed scratch overflow".into())
        })?;
        let hc_t = hc.checked_mul(max_t).ok_or_else(|| {
            BackendError::AllocationFailed("qwen4exp inject scratch overflow".into())
        })?;
        Ok(Self {
            res: alloc_f32(stream, res_len, "res")?,
            mixed: alloc_f32(stream, n_t, "mixed")?,
            inject: alloc_f32(stream, hc_t, "inject")?,
            block_out: alloc_f32(stream, n_t, "block_out")?,
            combined: alloc_f32(stream, res_len, "combined")?,
            mix: HcMixScratch::new(stream, n_embd, hc, max_rank, max_t)?,
        })
    }
}

/// Resolve a `Linear`'s resident device weight by tensor name. See
/// [`hc_weight_tensor`].
fn hc_weight<'a>(
    store: &'a GpuWeightStore,
    linear: &Linear,
    what: &str,
) -> ModelResult<HcWeight<'a>> {
    hc_weight_tensor(store, &linear.weight, what)
}

/// Resolve an arbitrary named tensor's resident device weight: F32 when the
/// upload kept it dense, otherwise the transposed quantized block layout the
/// `vec_mat_q*_rows` kernels read. A missing weight is an error, not a silent
/// CPU fall-back: the hook's whole point is the device path. Used for the
/// MoE expert projections, which are bare `Tensor`s rather than `Linear`s.
fn hc_weight_tensor<'a>(
    store: &'a GpuWeightStore,
    weight: &Tensor,
    what: &str,
) -> ModelResult<HcWeight<'a>> {
    let name = weight.name().ok_or_else(|| {
        ModelError::ConfigError(format!("qwen4exp fused: {what} weight has no tensor name"))
    })?;
    if let Some(w) = store.get(name) {
        return Ok(HcWeight::F32(w.data.slice(..)));
    }
    if let Some(w) = store.get_quantized(name) {
        return Ok(HcWeight::Quant(w.data.slice(..), w.dtype));
    }
    Err(ModelError::ConfigError(format!(
        "qwen4exp fused: {what} weight {name:?} is not device-resident"
    )))
}

/// Validate an uploaded [`HcWeight`] against the geometry `hc_matmul` will
/// actually launch with. Presence is not enough: the upload routes a quant
/// dtype down `HcWeight::Quant`, and `hc_matmul` has no kernel for every dtype
/// (e.g. MXFP4) nor for a `k` that is not a multiple of the block size or a
/// byte length that does not match the geometry. Accepting such a weight here
/// would build an engine that errors on every forward token, bypassing the
/// dispatch's degrade — so reject it at init and let the dispatch fall back.
/// Shared by every residency probe so they cannot re-drift from `hc_matmul`'s
/// own check.
fn require_hc_weight_geometry(
    weight: &HcWeight<'_>,
    k: usize,
    n: usize,
    what: &str,
    name: &str,
) -> BackendResult<()> {
    if let HcWeight::Quant(bytes, dtype) = weight {
        validate_hc_quant_weight(*dtype, k, n, bytes.len()).map_err(|e| {
            BackendError::OperationFailed(format!(
                "qwen4exp fused: {what} weight {name:?} is resident as {dtype:?}, which \
                 `hc_matmul` cannot run ({e}); refusing init so the dispatch can degrade"
            ))
        })?;
    }
    Ok(())
}

/// Resolve a `Linear`'s resident HC weight and validate the geometry
/// `hc_matmul` will run it with (`in_features` x `out_features`). See
/// [`require_hc_weight_geometry`].
fn require_hc_linear<'a>(
    store: &'a GpuWeightStore,
    linear: &Linear,
    what: &str,
) -> BackendResult<HcWeight<'a>> {
    let weight = hc_weight(store, linear, what).map_err(|e| {
        BackendError::OperationFailed(format!("qwen4exp fused residency probe: {e}"))
    })?;
    let name = linear.weight.name().unwrap_or("<unnamed>");
    require_hc_weight_geometry(&weight, linear.in_features, linear.out_features, what, name)?;
    Ok(weight)
}

/// Resolve a bare tensor's resident HC weight and validate the geometry
/// `hc_matmul` will run it with. `t.shape()` is the GGUF `[in, out]` the expert
/// projections use. See [`require_hc_weight_geometry`].
fn require_hc_tensor<'a>(
    store: &'a GpuWeightStore,
    t: &Tensor,
    what: &str,
) -> BackendResult<HcWeight<'a>> {
    let weight = hc_weight_tensor(store, t, what).map_err(|e| {
        BackendError::OperationFailed(format!("qwen4exp fused residency probe: {e}"))
    })?;
    let shape = t.shape();
    let k = shape.first().copied().unwrap_or(0);
    let n = shape.get(1).copied().unwrap_or(0);
    let name = t.name().unwrap_or("<unnamed>");
    require_hc_weight_geometry(&weight, k, n, what, name)?;
    Ok(weight)
}

/// Probe that every HC weight and gamma the fused hook looks up by name is
/// device-resident and runnable. [`Qwen4ExpGpuInference::from_model`] runs this
/// so a missing gamma, a missing projection, or a quant dtype `hc_matmul` has no
/// kernel for fails init — engaging the dispatch's degrade — instead of
/// building an engine that errors on every token. The head mixer is checked
/// too: its projections are resolved through the same per-op backend, and a
/// partially-resident fused engine is a load-time bug, not a forward-time
/// surprise.
fn require_hc_residency(store: &GpuWeightStore, block: &HcBlock, what: &str) -> BackendResult<()> {
    let gamma = block.norm.weight.name().ok_or_else(|| {
        BackendError::OperationFailed(format!("qwen4exp fused: {what} gamma has no tensor name"))
    })?;
    if store.get(gamma).is_none() {
        return Err(BackendError::OperationFailed(format!(
            "qwen4exp fused: {what} gamma {gamma:?} is not device-resident (f32)"
        )));
    }
    let projections = [
        ("down", Some(&block.down)),
        ("up", Some(&block.up)),
        ("inject", block.inject.as_ref()),
    ];
    for (label, linear) in projections {
        let Some(linear) = linear else { continue };
        require_hc_linear(store, linear, &format!("{what} {label}"))?;
    }
    Ok(())
}

/// Probe that every GDN weight the fused device block looks up by name is
/// resident: the projections (any quant `hc_matmul` supports) and the F32
/// convolution/decay/norm tensors the device conv and recurrence consume. A
/// missing one fails init — engaging the dispatch's degrade to the per-op path —
/// instead of erroring on the 36 recurrent layers at forward time.
fn require_dn_residency(
    store: &GpuWeightStore,
    dn: &DeltaNetLayer,
    what: &str,
) -> BackendResult<()> {
    let probe = |linear: &Linear, label: &str| -> BackendResult<()> {
        require_hc_linear(store, linear, &format!("{what} {label}")).map(|_| ())
    };
    probe(&dn.attn_qkv, "attn_qkv")?;
    probe(&dn.attn_gate, "attn_gate")?;
    probe(&dn.ssm_out, "ssm_out")?;
    match &dn.ssm_ba {
        BetaAlphaProjection::Combined(l) => probe(l, "ssm_ba")?,
        BetaAlphaProjection::Separate { beta, alpha } => {
            probe(beta, "ssm_beta")?;
            probe(alpha, "ssm_alpha")?;
        }
    }
    let require_f32 = |t: &Tensor, label: &str| -> BackendResult<()> {
        let name = t.name().ok_or_else(|| {
            BackendError::OperationFailed(format!(
                "qwen4exp fused: {what} {label} has no tensor name"
            ))
        })?;
        if store.get(name).is_none() {
            return Err(BackendError::OperationFailed(format!(
                "qwen4exp fused: {what} {label} {name:?} is not device-resident (f32)"
            )));
        }
        Ok(())
    };
    require_f32(&dn.ssm_conv1d_weight, "ssm_conv1d.weight")?;
    require_f32(&dn.ssm_a, "ssm_a")?;
    require_f32(&dn.ssm_dt_bias, "ssm_dt.bias")?;
    require_f32(&dn.ssm_norm.weight, "ssm_norm.weight")?;
    Ok(())
}

/// Probe that a dense-attention layer's device block has every weight it looks
/// up by name: the four projections (any quant `hc_matmul` supports) and the
/// F32 Q/K per-head norms. A QSA/indexer layer is handled entirely on the host
/// (the device block declines it), so its indexer weights are not probed. A
/// missing required weight fails init — engaging the dispatch's degrade — instead of
/// erroring on the first attention layer at forward time.
fn require_attn_residency(
    store: &GpuWeightStore,
    attn: &Qwen4ExpAttention,
    what: &str,
) -> BackendResult<()> {
    let probe = |linear: &Linear, label: &str| -> BackendResult<()> {
        require_hc_linear(store, linear, &format!("{what} {label}")).map(|_| ())
    };
    if attn.indexer.is_some() {
        return Ok(());
    }
    probe(&attn.wq, "attn_q")?;
    probe(&attn.wk, "attn_k")?;
    probe(&attn.wv, "attn_v")?;
    probe(&attn.wo, "attn_output")?;
    for (t, label) in [
        (&attn.q_norm.weight, "attn_q_norm.weight"),
        (&attn.k_norm.weight, "attn_k_norm.weight"),
    ] {
        let name = t.name().ok_or_else(|| {
            BackendError::OperationFailed(format!(
                "qwen4exp fused: {what} {label} has no tensor name"
            ))
        })?;
        if store.get(name).is_none() {
            return Err(BackendError::OperationFailed(format!(
                "qwen4exp fused: {what} {label} {name:?} is not device-resident (f32)"
            )));
        }
    }
    Ok(())
}

/// Probe that a MoE layer's device block has the expert weights it looks up:
/// every resident routed expert's three projections and every shared expert's,
/// all required (the block runs the routed experts itself). A missing one fails
/// init — engaging the dispatch's degrade — instead of erroring mid-forward. A
/// streamed bank has no resident experts, so the device block declines it and
/// nothing is probed.
fn require_moe_residency(store: &GpuWeightStore, ffn: &FfnLayer, what: &str) -> BackendResult<()> {
    let FfnLayer::Moe(moe) = ffn else {
        return Ok(());
    };
    // Mirror `moe_forward`'s decline vocabulary exactly. A streamed bank, or
    // any expert using gelu or a SwiGLU limit, means the device block returns
    // `Ok(None)` and the host `moe_forward` runs: probing weights it will never
    // read would degrade the whole engine for a layer the block already
    // declines. Only a layer the block will actually run must be resident.
    let Some(routed) = moe.experts.as_resident() else {
        return Ok(());
    };
    if routed
        .iter()
        .chain(moe.shared_experts.iter())
        .any(|e| e.use_gelu || e.swiglu_limit > 0.0)
    {
        return Ok(());
    }
    let probe = |t: &Tensor, label: &str| -> BackendResult<()> {
        require_hc_tensor(store, t, &format!("{what} {label}")).map(|_| ())
    };
    for (e, expert) in routed.iter().enumerate() {
        probe(&expert.gate_proj, &format!("expert {e} gate"))?;
        probe(&expert.up_proj, &format!("expert {e} up"))?;
        probe(&expert.down_proj, &format!("expert {e} down"))?;
    }
    for (e, expert) in moe.shared_experts.iter().enumerate() {
        probe(&expert.gate_proj, &format!("shared expert {e} gate"))?;
        probe(&expert.up_proj, &format!("shared expert {e} up"))?;
        probe(&expert.down_proj, &format!("shared expert {e} down"))?;
    }
    Ok(())
}

/// Resolve a named F32 tensor to a device view, or fail the forward. Used for
/// the GDN tensors the recurrent kernels read directly (conv weights, decay,
/// dt bias, norm).
fn f32_view<'a>(
    store: &'a GpuWeightStore,
    t: &Tensor,
    what: &str,
) -> ModelResult<CudaView<'a, f32>> {
    let name = t.name().ok_or_else(|| {
        ModelError::ConfigError(format!("qwen4exp fused gdn: {what} has no tensor name"))
    })?;
    store.get(name).map(|w| w.data.slice(..)).ok_or_else(|| {
        ModelError::ConfigError(format!(
            "qwen4exp fused gdn: {what} {name:?} is not device-resident"
        ))
    })
}

/// Stable identity for a GDN layer's device state: the absolute tensor name
/// of its QKV projection (e.g. `blk.12.attn_qkv.weight`). Keyed by name rather
/// than the slice-relative `layer_idx` because a sharded caller forwards a
/// sub-slice, and reading another layer's recurrent state would be silent.
fn dn_layer_id(delta: &DeltaNetLayer) -> ModelResult<&str> {
    delta.attn_qkv.weight.name().ok_or_else(|| {
        ModelError::ConfigError(
            "qwen4exp fused gdn: attn_qkv weight has no name to key device state".into(),
        )
    })
}

/// The beta/alpha projection weights, resolved once per layer.
enum BaWeights<'a> {
    Combined(HcWeight<'a>),
    Separate(HcWeight<'a>, HcWeight<'a>),
}

/// Per-GDN-layer device buffers: the recurrent state that must persist across
/// tokens (`conv_state`, `ssm_state`) plus the per-token staging the block
/// reuses. Sizes come from the layer's [`DeltaNetConfig`].
struct DnDeviceState {
    /// `[(conv_kernel-1), qkv_dim]` convolution ring buffer.
    conv_state: CudaSlice<f32>,
    /// `[num_v_heads * head_v_dim * head_k_dim]` delta-rule state.
    ssm_state: CudaSlice<f32>,
    /// `[n_embd]` current input column.
    x: CudaSlice<f32>,
    /// `[qkv_dim]` QKV projection.
    qkv: CudaSlice<f32>,
    /// `[d_inner]` output-gate projection.
    gate_z: CudaSlice<f32>,
    /// `[num_v_heads]` beta projection (separate `ssm_ba` only).
    beta: CudaSlice<f32>,
    /// `[num_v_heads]` alpha projection (separate `ssm_ba` only).
    alpha: CudaSlice<f32>,
    /// Group-interleaved beta/alpha the recurrent kernel reads.
    ba: CudaSlice<f32>,
    /// `[2*num_v_heads]` staging for a combined beta/alpha projection, packed
    /// into `ba` on device.
    ba_scratch: CudaSlice<f32>,
    /// `[qkv_dim]` conv+SiLU output.
    conv_out: CudaSlice<f32>,
    /// `[d_inner]` post-recurrence, pre-out-projection.
    rec_out: CudaSlice<f32>,
    /// `[n_embd]` output column.
    out: CudaSlice<f32>,
    /// `[num_v_heads, num_k_heads, head_v_dim, head_k_dim, kv_ratio, d_inner,
    /// qkv_dim]`.
    config: CudaSlice<i32>,
    /// Absolute tensor-name identity of this layer (`blk.N.attn_qkv.weight`),
    /// checked against the layer the hook was handed so a shunted layer slice
    /// cannot silently read another layer's recurrent state.
    id: String,
}

impl DnDeviceState {
    fn new(
        stream: &Arc<CudaStream>,
        cfg: &DeltaNetConfig,
        n_embd: usize,
        id: String,
    ) -> BackendResult<Self> {
        // Reject a malformed geometry before sizing buffers: a zero or
        // non-divisible head count would make `ba_len` disagree with
        // `2*num_v_heads`, so the per-token `..2*num_v_heads` slices would
        // overrun `ba`.
        if n_embd == 0
            || cfg.num_v_heads == 0
            || cfg.num_k_heads == 0
            || !cfg.num_v_heads.is_multiple_of(cfg.num_k_heads)
            || cfg.head_v_dim == 0
            || cfg.head_k_dim == 0
            || cfg.d_inner == 0
            || cfg.qkv_dim == 0
            || cfg.conv_kernel < 2
        {
            return Err(BackendError::OperationFailed(format!(
                "qwen4exp fused dn: invalid DeltaNet geometry (n_embd={n_embd}, num_v={}, \
                 num_k={}, head_v={}, head_k={}, d_inner={}, qkv={}, conv={})",
                cfg.num_v_heads,
                cfg.num_k_heads,
                cfg.head_v_dim,
                cfg.head_k_dim,
                cfg.d_inner,
                cfg.qkv_dim,
                cfg.conv_kernel
            )));
        }
        let conv_len = (cfg.conv_kernel - 1) * cfg.qkv_dim;
        let state_len = cfg.num_v_heads * cfg.head_v_dim * cfg.head_k_dim;
        let kv_ratio = cfg.num_v_heads / cfg.num_k_heads;
        // `ba` holds the group-interleaved layout (`num_k_heads * 2 * kv_ratio`
        // = `2*num_v_heads` entries); the pack kernel and the recurrent kernel
        // must agree on it.
        let ba_len = 2 * cfg.num_v_heads;
        let config = [
            cfg.num_v_heads as i32,
            cfg.num_k_heads as i32,
            cfg.head_v_dim as i32,
            cfg.head_k_dim as i32,
            kv_ratio as i32,
            cfg.d_inner as i32,
            cfg.qkv_dim as i32,
        ];
        Ok(Self {
            conv_state: alloc_f32(stream, conv_len, "qwen4exp dn conv_state")?,
            ssm_state: alloc_f32(stream, state_len, "qwen4exp dn ssm_state")?,
            x: alloc_f32(stream, n_embd, "qwen4exp dn x")?,
            qkv: alloc_f32(stream, cfg.qkv_dim, "qwen4exp dn qkv")?,
            gate_z: alloc_f32(stream, cfg.d_inner, "qwen4exp dn gate_z")?,
            beta: alloc_f32(stream, cfg.num_v_heads, "qwen4exp dn beta")?,
            alpha: alloc_f32(stream, cfg.num_v_heads, "qwen4exp dn alpha")?,
            ba: alloc_f32(stream, ba_len, "qwen4exp dn ba")?,
            ba_scratch: alloc_f32(stream, ba_len, "qwen4exp dn ba_scratch")?,
            conv_out: alloc_f32(stream, cfg.qkv_dim, "qwen4exp dn conv_out")?,
            rec_out: alloc_f32(stream, cfg.d_inner, "qwen4exp dn rec_out")?,
            out: alloc_f32(stream, n_embd, "qwen4exp dn out")?,
            config: stream
                .clone_htod(&config)
                .map_err(|e| BackendError::AllocationFailed(format!("qwen4exp dn config: {e}")))?,
            id,
        })
    }

    fn reset(&mut self, stream: &Arc<CudaStream>) -> BackendResult<()> {
        #[cfg(test)]
        if FORCE_DN_RESET_FAILURE.with(std::cell::Cell::get) {
            return Err(BackendError::OperationFailed(
                "qwen4exp dn reset: forced failure (test)".into(),
            ));
        }
        stream
            .memset_zeros(&mut self.conv_state)
            .map_err(|e| BackendError::OperationFailed(format!("qwen4exp dn conv reset: {e}")))?;
        stream
            .memset_zeros(&mut self.ssm_state)
            .map_err(|e| BackendError::OperationFailed(format!("qwen4exp dn ssm reset: {e}")))?;
        Ok(())
    }
}

/// The fused engine's device GDN state: one slot per model layer, `None` on
/// attention layers.
struct DnDevice {
    layers: Vec<Option<DnDeviceState>>,
    /// Set when a device-state reset fails: the hook then declines GDN, so the
    /// forward falls back to the host path (whose state `ctx.reset` zeroed)
    /// rather than decoding on stale device state.
    disabled: bool,
    /// Device GDN blocks actually executed; the parity test asserts this
    /// reaches the fixture's GDN-layer count so a silent host fallback cannot
    /// let the device path look green.
    #[cfg(test)]
    calls: usize,
}

impl DnDevice {
    fn new(stream: &Arc<CudaStream>, model: &Qwen4ExpModel, n_embd: usize) -> BackendResult<Self> {
        let mut layers = Vec::with_capacity(model.layers().len());
        for layer in model.layers() {
            match &layer.mixer {
                Qwen4ExpMixer::Gdn(dn) => {
                    let id = dn_layer_id(dn)
                        .map_err(|e| BackendError::OperationFailed(e.to_string()))?
                        .to_string();
                    layers.push(Some(DnDeviceState::new(stream, &dn.config, n_embd, id)?));
                }
                Qwen4ExpMixer::Attn(_) => layers.push(None),
            }
        }
        Ok(Self {
            layers,
            disabled: false,
            #[cfg(test)]
            calls: 0,
        })
    }

    fn reset(&mut self, stream: &Arc<CudaStream>) -> BackendResult<()> {
        for state in self.layers.iter_mut().flatten() {
            state.reset(stream)?;
        }
        Ok(())
    }
}

/// Per-dense-attention-layer device state: a device-resident KV cache plus the
/// per-token staging the attention block reuses. The cache cells past the
/// current position are never read (`flash_attention_cached` loops `0..=pos`),
/// so — like the host cache — a reset only needs to rewind the write cursor,
/// which is the caller's `position`; no zeroing is required.
struct AttnDeviceState {
    /// `[num_kv_heads, max_seq_len, head_dim]` key cache.
    k_cache: CudaSlice<f32>,
    /// `[num_kv_heads, max_seq_len, head_dim]` value cache.
    v_cache: CudaSlice<f32>,
    /// `[n_embd]` current input column.
    x: CudaSlice<f32>,
    /// `[2 * num_heads * head_dim]` raw `[q | gate]` projection.
    q_raw: CudaSlice<f32>,
    /// `[num_heads * head_dim]` query.
    q: CudaSlice<f32>,
    /// `[num_heads * head_dim]` per-head output gate.
    gate: CudaSlice<f32>,
    /// `[num_kv_heads * head_dim]` key.
    k: CudaSlice<f32>,
    /// `[num_kv_heads * head_dim]` value.
    v: CudaSlice<f32>,
    /// `[num_heads * head_dim]` attention output.
    attn: CudaSlice<f32>,
    /// `[num_heads * head_dim]` `sigmoid(gate) * attn`.
    gated: CudaSlice<f32>,
    /// `[n_embd]` output projection.
    out: CudaSlice<f32>,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    rope_dims: usize,
    max_seq: usize,
    /// Absolute tensor-name identity of the layer's `attn_q` weight, checked
    /// against the layer the hook was handed so a shunted layer slice cannot
    /// silently read another layer's KV cache.
    id: String,
}

impl AttnDeviceState {
    fn new(
        stream: &Arc<CudaStream>,
        attn: &Qwen4ExpAttention,
        n_embd: usize,
        max_seq: usize,
        id: String,
    ) -> BackendResult<Self> {
        let hd = attn.head_dim;
        let nh = attn.num_heads;
        let nkv = attn.num_kv_heads;
        if n_embd == 0 || hd == 0 || nh == 0 || nkv == 0 || max_seq == 0 {
            return Err(BackendError::OperationFailed(format!(
                "qwen4exp fused attn: invalid geometry (n_embd={n_embd}, heads={nh}, \
                 kv_heads={nkv}, head_dim={hd}, max_seq={max_seq})"
            )));
        }
        if !nh.is_multiple_of(nkv) {
            return Err(BackendError::OperationFailed(format!(
                "qwen4exp fused attn: {nh} query heads over {nkv} KV heads"
            )));
        }
        let kv_len = nkv
            .checked_mul(max_seq)
            .and_then(|v| v.checked_mul(hd))
            .ok_or_else(|| {
                BackendError::AllocationFailed("qwen4exp attn cache size overflow".into())
            })?;
        Ok(Self {
            k_cache: alloc_f32(stream, kv_len, "qwen4exp attn k_cache")?,
            v_cache: alloc_f32(stream, kv_len, "qwen4exp attn v_cache")?,
            x: alloc_f32(stream, n_embd, "qwen4exp attn x")?,
            q_raw: alloc_f32(stream, 2 * nh * hd, "qwen4exp attn q_raw")?,
            q: alloc_f32(stream, nh * hd, "qwen4exp attn q")?,
            gate: alloc_f32(stream, nh * hd, "qwen4exp attn gate")?,
            k: alloc_f32(stream, nkv * hd, "qwen4exp attn k")?,
            v: alloc_f32(stream, nkv * hd, "qwen4exp attn v")?,
            attn: alloc_f32(stream, nh * hd, "qwen4exp attn attn")?,
            gated: alloc_f32(stream, nh * hd, "qwen4exp attn gated")?,
            out: alloc_f32(stream, n_embd, "qwen4exp attn out")?,
            num_heads: nh,
            num_kv_heads: nkv,
            head_dim: hd,
            rope_dims: attn.rope_dims,
            max_seq,
            id,
        })
    }
}

/// The fused engine's device dense-attention state: one [`AttnDeviceState`] per
/// dense-attention layer, `None` on GDN and QSA/indexer layers (both stay
/// host-orchestrated). The RoPE inverse-frequency table is shared across
/// layers.
struct AttnDevice {
    layers: Vec<Option<AttnDeviceState>>,
    /// `[rope_dims/2]` inverse frequencies with `freq_scale` folded in.
    inv_freq: CudaSlice<f32>,
    /// Host copy of the same table. [`HcDeviceHook::attn_forward`] value-checks
    /// the orchestrator's per-call `inv_freq` against it, so the device block
    /// only ever runs on the exact table it uploaded.
    inv_freq_host: Vec<f32>,
    /// Device dense-attention blocks actually executed; a test asserts this
    /// reaches the model's dense-attention-layer count so a silent host
    /// fallback cannot let the device path look green.
    #[cfg(test)]
    calls: usize,
}

impl AttnDevice {
    fn new(stream: &Arc<CudaStream>, model: &Qwen4ExpModel, n_embd: usize) -> BackendResult<Self> {
        let config = model.config();
        let inv = qwen4exp_attention_inv_freq(config);
        if inv.is_empty() {
            return Err(BackendError::OperationFailed(
                "qwen4exp fused attn: empty RoPE inverse-frequency table".into(),
            ));
        }
        let mut layers = Vec::with_capacity(model.layers().len());
        for layer in model.layers() {
            match &layer.mixer {
                // Dense attention only; a QSA/indexer layer stays host-only.
                Qwen4ExpMixer::Attn(a) if a.indexer.is_none() => {
                    // The table is shared across layers and is exactly
                    // `rope_dims/2` long; a layer disagreeing would read the
                    // wrong frequencies. The host `apply_yarn_rope` rejects the
                    // same mismatch.
                    if a.rope_dims != 2 * inv.len() {
                        return Err(BackendError::OperationFailed(format!(
                            "qwen4exp fused attn: layer rope_dims {} != 2 * inv_freq len {}",
                            a.rope_dims,
                            inv.len()
                        )));
                    }
                    let id =
                        a.wq.weight
                            .name()
                            .ok_or_else(|| {
                                BackendError::OperationFailed(
                                    "qwen4exp fused attn: attn_q weight has no name to key device \
                                 state"
                                        .into(),
                                )
                            })?
                            .to_string();
                    layers.push(Some(AttnDeviceState::new(
                        stream,
                        a,
                        n_embd,
                        config.max_seq_len,
                        id,
                    )?));
                }
                _ => layers.push(None),
            }
        }
        let inv_freq = stream.clone_htod(&inv).map_err(|e| {
            BackendError::AllocationFailed(format!("qwen4exp fused attn inv_freq: {e}"))
        })?;
        Ok(Self {
            layers,
            inv_freq,
            inv_freq_host: inv,
            #[cfg(test)]
            calls: 0,
        })
    }
}

/// The fused engine's device MoE state. Scratch is shared across every layer
/// (the forward is sequential), sized to the model's largest expert geometry.
struct MoeDevice {
    /// Largest expert intermediate width (routed or shared).
    ff: usize,
    /// `[n_embd]` current input column.
    x: CudaSlice<f32>,
    /// `[ff]` gate projection.
    gate: CudaSlice<f32>,
    /// `[ff]` `silu(gate)`.
    act: CudaSlice<f32>,
    /// `[ff]` up projection.
    up: CudaSlice<f32>,
    /// `[ff]` `act * up`.
    inter: CudaSlice<f32>,
    /// `[n_embd]` one expert's down projection.
    expert_out: CudaSlice<f32>,
    /// `[n_embd]` weighted accumulation across routed + shared experts.
    acc: CudaSlice<f32>,
    /// Test-only: force the device MoE block to decline so the host
    /// `moe_forward` fallback can be exercised against the CPU reference. No
    /// production path sets it (unlike the GDN block, the MoE block holds no
    /// state that a reset could fail to clear).
    #[cfg(test)]
    disabled: bool,
    /// Device MoE blocks actually executed (test-only counter).
    #[cfg(test)]
    calls: usize,
}

impl MoeDevice {
    fn new(stream: &Arc<CudaStream>, model: &Qwen4ExpModel, n_embd: usize) -> BackendResult<Self> {
        let mut max_ff = 1usize;
        for layer in model.layers() {
            let FfnLayer::Moe(moe) = &layer.ffn else {
                continue;
            };
            if let Some(routed) = moe.experts.as_resident() {
                for e in routed {
                    max_ff = max_ff.max(e.gate_proj.shape().get(1).copied().unwrap_or(0));
                }
            }
            for e in &moe.shared_experts {
                max_ff = max_ff.max(e.gate_proj.shape().get(1).copied().unwrap_or(0));
            }
        }
        Ok(Self {
            ff: max_ff,
            x: alloc_f32(stream, n_embd, "qwen4exp moe x")?,
            gate: alloc_f32(stream, max_ff, "qwen4exp moe gate")?,
            act: alloc_f32(stream, max_ff, "qwen4exp moe act")?,
            up: alloc_f32(stream, max_ff, "qwen4exp moe up")?,
            inter: alloc_f32(stream, max_ff, "qwen4exp moe inter")?,
            expert_out: alloc_f32(stream, n_embd, "qwen4exp moe expert_out")?,
            acc: alloc_f32(stream, n_embd, "qwen4exp moe acc")?,
            #[cfg(test)]
            disabled: false,
            #[cfg(test)]
            calls: 0,
        })
    }
}

/// [`Qwen4ExpHcHook`] implementor backing the fused engine. It owns the device
/// path for every part of a layer that runs on the GPU: the hyper-connection
/// read/write (`hc_mix`), the GDN convolution/recurrence, the dense-attention
/// K/V write and scored attention (minus the QSA indexer, which [`Self::qsa_select`]
/// leaves to the orchestrator), and the MoE routed/shared expert dispatch.
/// QSA block selection and the PLE path stay on the `Backend` the orchestrator
/// was handed, reached through the trait's default methods.
struct HcDeviceHook<'a> {
    backend: &'a CudaBackend,
    scratch: &'a mut Scratch,
    dn: &'a mut DnDevice,
    attn: &'a mut AttnDevice,
    moe: &'a mut MoeDevice,
    n_embd: usize,
    max_t: usize,
}

impl Qwen4ExpHcHook for HcDeviceHook<'_> {
    fn hc_mix(
        &mut self,
        block: &HcBlock,
        residual: &Tensor,
        hc: usize,
        _backend: &dyn Backend,
    ) -> ModelResult<(Tensor, Tensor)> {
        let shape = residual.shape();
        if shape.len() != 3 || shape[1] != hc || shape[0] != self.n_embd {
            return Err(ModelError::TensorShapeMismatch {
                name: "hc residual".into(),
                expected: vec![self.n_embd, hc, 0],
                got: shape.to_vec(),
            });
        }
        let t = shape[2];
        if t == 0 || t > self.max_t {
            return Err(ModelError::ConfigError(format!(
                "qwen4exp fused hc_mix: token count {t} outside 1..={}",
                self.max_t
            )));
        }
        let n_embd = self.n_embd;
        let rank = block.down.out_features;
        let res_len = n_embd * hc * t;
        let mixed_len = n_embd * t;
        let inj_len = hc * t;

        let store = self.backend.gpu_weights.as_ref().ok_or_else(|| {
            ModelError::ConfigError("qwen4exp fused engine has no resident weights".into())
        })?;
        let gamma_name = block.norm.weight.name().ok_or_else(|| {
            ModelError::ConfigError("qwen4exp fused: hc gamma has no tensor name".into())
        })?;
        let gamma = store.get(gamma_name).ok_or_else(|| {
            ModelError::ConfigError(format!(
                "qwen4exp fused: hc gamma {gamma_name:?} is not device-resident (f32)"
            ))
        })?;
        let down = hc_weight(store, &block.down, "hc down")?;
        let up = hc_weight(store, &block.up, "hc up")?;
        let inject = match &block.inject {
            Some(l) => Some(hc_weight(store, l, "hc inject")?),
            None => None,
        };

        let stream = &self.backend.stream;
        stream
            .memcpy_htod(
                residual.as_f32()?,
                &mut self.scratch.res.slice_mut(..res_len),
            )
            .map_err(|e| BackendError::OperationFailed(format!("qwen4exp hc_mix htod: {e}")))?;

        self.backend
            .kernels
            .hc_mix(
                stream,
                &self.scratch.res.slice(..res_len),
                &gamma.data.slice(..),
                &down,
                &up,
                inject.as_ref(),
                &mut self.scratch.mixed.slice_mut(..mixed_len),
                &mut self.scratch.inject.slice_mut(..inj_len),
                &mut self.scratch.mix,
                n_embd,
                hc,
                rank,
                t,
                block.norm.eps,
            )
            .map_err(ModelError::Backend)?;

        let mixed = stream
            .clone_dtoh(&self.scratch.mixed.slice(..mixed_len))
            .map_err(|e| {
                BackendError::OperationFailed(format!("qwen4exp hc_mix dtoh mixed: {e}"))
            })?;
        let inj = stream
            .clone_dtoh(&self.scratch.inject.slice(..inj_len))
            .map_err(|e| {
                BackendError::OperationFailed(format!("qwen4exp hc_mix dtoh inject: {e}"))
            })?;
        Ok((
            Tensor::from_f32(&mixed, vec![n_embd, t])?,
            Tensor::from_f32(&inj, vec![hc, t])?,
        ))
    }

    fn hc_combine(
        &mut self,
        residual: &Tensor,
        block_out: &Tensor,
        inject: &Tensor,
        hc: usize,
        _backend: &dyn Backend,
    ) -> ModelResult<Tensor> {
        let shape = residual.shape();
        if shape.len() != 3 || shape[1] != hc || shape[0] != self.n_embd {
            return Err(ModelError::TensorShapeMismatch {
                name: "hc residual".into(),
                expected: vec![self.n_embd, hc, 0],
                got: shape.to_vec(),
            });
        }
        let t = shape[2];
        if t == 0 || t > self.max_t {
            return Err(ModelError::ConfigError(format!(
                "qwen4exp fused hc_combine: token count {t} outside 1..={}",
                self.max_t
            )));
        }
        let n_embd = self.n_embd;
        let total = n_embd * hc * t;
        let n_t = n_embd * t;
        let hc_t = hc * t;
        if block_out.shape() != [n_embd, t] {
            return Err(ModelError::TensorShapeMismatch {
                name: "hc block output".into(),
                expected: vec![n_embd, t],
                got: block_out.shape().to_vec(),
            });
        }
        if inject.shape() != [hc, t] {
            return Err(ModelError::TensorShapeMismatch {
                name: "hc inject".into(),
                expected: vec![hc, t],
                got: inject.shape().to_vec(),
            });
        }

        let stream = &self.backend.stream;
        stream
            .memcpy_htod(residual.as_f32()?, &mut self.scratch.res.slice_mut(..total))
            .map_err(|e| {
                BackendError::OperationFailed(format!("qwen4exp hc_combine htod res: {e}"))
            })?;
        stream
            .memcpy_htod(
                block_out.as_f32()?,
                &mut self.scratch.block_out.slice_mut(..n_t),
            )
            .map_err(|e| {
                BackendError::OperationFailed(format!("qwen4exp hc_combine htod block: {e}"))
            })?;
        stream
            .memcpy_htod(inject.as_f32()?, &mut self.scratch.inject.slice_mut(..hc_t))
            .map_err(|e| {
                BackendError::OperationFailed(format!("qwen4exp hc_combine htod inject: {e}"))
            })?;

        self.backend
            .kernels
            .hc_combine(
                stream,
                &self.scratch.res.slice(..total),
                &self.scratch.block_out.slice(..n_t),
                &self.scratch.inject.slice(..hc_t),
                &mut self.scratch.combined.slice_mut(..total),
                n_embd,
                hc,
                t,
            )
            .map_err(ModelError::Backend)?;

        let out = stream
            .clone_dtoh(&self.scratch.combined.slice(..total))
            .map_err(|e| BackendError::OperationFailed(format!("qwen4exp hc_combine dtoh: {e}")))?;
        Tensor::from_f32(&out, vec![n_embd, hc, t]).map_err(Into::into)
    }

    /// Run the whole GDN block on the device: QKV/gate/beta/alpha projections
    /// via the resident weights, `deltanet_conv1d_silu`, the on-device
    /// beta/alpha pack, `deltanet_recurrent` and the output projection. The
    /// convolution ring buffer and delta-rule state live in `self.dn` across
    /// tokens; only the input column and the output column cross the bus. The
    /// host beta/alpha re-interleave (and its two synchronous transfers per
    /// GDN layer per token) is gone. Returns `Ok(None)` when the device block
    /// is unavailable (disabled after a failed reset), so the caller uses the
    /// host `DeltaNetLayer::forward` loop unchanged.
    ///
    /// `self.backend` — not the passed trampoline — owns the resident weights
    /// and kernels this block drives; the passed `backend` is the handler the
    /// host-orchestrated ops use, which this method does not call (the block
    /// never declines a GDN layer once enabled, so it has no host fallback).
    fn gdn_forward(
        &mut self,
        layer_idx: usize,
        delta: &DeltaNetLayer,
        mixed: &Tensor,
        _backend: &dyn Backend,
    ) -> ModelResult<Option<Tensor>> {
        if self.dn.disabled {
            return Ok(None);
        }
        let n_embd = self.n_embd;
        let shape = mixed.shape();
        if shape.len() != 2 || shape[0] != n_embd {
            return Err(ModelError::TensorShapeMismatch {
                name: "gdn mixed".into(),
                expected: vec![n_embd, 0],
                got: shape.to_vec(),
            });
        }
        let t = shape[1];
        if t == 0 || t > self.max_t {
            return Err(ModelError::ConfigError(format!(
                "qwen4exp fused gdn: token count {t} outside 1..={}",
                self.max_t
            )));
        }
        #[cfg(test)]
        {
            self.dn.calls += 1;
        }

        let store = self.backend.gpu_weights.as_ref().ok_or_else(|| {
            ModelError::ConfigError("qwen4exp fused engine has no resident weights".into())
        })?;
        let stream = Arc::clone(&self.backend.stream);
        let cfg = delta.config.clone();
        // The geometry was validated nonzero in `DnDevice::new`, so the plain
        // division is exact here; `max(1)` would silently mask a regression.
        let kv_ratio = cfg.num_v_heads / cfg.num_k_heads;
        let ba_len = cfg.num_k_heads * 2 * kv_ratio;
        let conv_state_len = (cfg.conv_kernel - 1) * cfg.qkv_dim;

        let qkv_w = hc_weight(store, &delta.attn_qkv, "gdn attn_qkv")?;
        let gate_w = hc_weight(store, &delta.attn_gate, "gdn attn_gate")?;
        let out_w = hc_weight(store, &delta.ssm_out, "gdn ssm_out")?;
        let ba_w = match &delta.ssm_ba {
            BetaAlphaProjection::Combined(l) => {
                BaWeights::Combined(hc_weight(store, l, "gdn ssm_ba")?)
            }
            BetaAlphaProjection::Separate { beta, alpha } => BaWeights::Separate(
                hc_weight(store, beta, "gdn ssm_beta")?,
                hc_weight(store, alpha, "gdn ssm_alpha")?,
            ),
        };
        let conv_w = f32_view(store, &delta.ssm_conv1d_weight, "ssm_conv1d.weight")?;
        let ssm_a = f32_view(store, &delta.ssm_a, "ssm_a")?;
        let dt_bias = f32_view(store, &delta.ssm_dt_bias, "ssm_dt.bias")?;
        let norm_w = f32_view(store, &delta.ssm_norm.weight, "ssm_norm.weight")?;

        let state = self
            .dn
            .layers
            .get_mut(layer_idx)
            .and_then(|s| s.as_mut())
            .ok_or_else(|| {
                ModelError::ConfigError(format!(
                    "qwen4exp fused gdn: layer {layer_idx} has no device GDN state"
                ))
            })?;

        // `layer_idx` is slice-relative while `self.dn` is keyed to
        // `self.model.layers()`; the tensor-name identity catches a shunted
        // slice instead of silently reading another layer's state.
        let expected_id = dn_layer_id(delta)?;
        if state.id != expected_id {
            return Err(ModelError::ConfigError(format!(
                "qwen4exp fused gdn: layer_idx {layer_idx} addresses device state for {:?} but \
                 was handed {:?}; the hook was given a different layer slice",
                state.id, expected_id
            )));
        }

        let dtoh = |view: &CudaView<'_, f32>| -> ModelResult<Vec<f32>> {
            stream.clone_dtoh(view).map_err(|e| {
                ModelError::Backend(BackendError::OperationFailed(format!(
                    "qwen4exp fused gdn dtoh: {e}"
                )))
            })
        };

        let md = mixed.as_f32()?;
        let mut out = vec![0.0f32; n_embd * t];
        let kernels = &self.backend.kernels;
        let mut col = vec![0.0f32; n_embd];
        for ti in 0..t {
            for (e, slot) in col.iter_mut().enumerate() {
                *slot = md[e * t + ti];
            }
            stream
                .memcpy_htod(&col, &mut state.x.slice_mut(..n_embd))
                .map_err(|e| {
                    ModelError::Backend(BackendError::OperationFailed(format!(
                        "qwen4exp fused gdn htod: {e}"
                    )))
                })?;

            CudaKernels::hc_matmul(
                kernels,
                &stream,
                &qkv_w,
                &state.x.slice(..n_embd),
                &mut state.qkv.slice_mut(..cfg.qkv_dim),
                n_embd,
                cfg.qkv_dim,
                1,
            )
            .map_err(ModelError::Backend)?;
            CudaKernels::hc_matmul(
                kernels,
                &stream,
                &gate_w,
                &state.x.slice(..n_embd),
                &mut state.gate_z.slice_mut(..cfg.d_inner),
                n_embd,
                cfg.d_inner,
                1,
            )
            .map_err(ModelError::Backend)?;

            // beta/alpha on device, then the group-interleaved layout the
            // recurrent kernel reads (`[kh][beta_r..][alpha_r..]`) is produced
            // by the device pack kernel — no host round-trip per layer per
            // token. A combined projection emits `[beta.. | alpha..]`, so its
            // two halves are passed as separate views.
            match &ba_w {
                BaWeights::Combined(w) => {
                    CudaKernels::hc_matmul(
                        kernels,
                        &stream,
                        w,
                        &state.x.slice(..n_embd),
                        &mut state.ba_scratch.slice_mut(..2 * cfg.num_v_heads),
                        n_embd,
                        2 * cfg.num_v_heads,
                        1,
                    )
                    .map_err(ModelError::Backend)?;
                    let v = cfg.num_v_heads;
                    kernels
                        .deltanet_ba_pack(
                            &stream,
                            &state.ba_scratch.slice(..v),
                            &state.ba_scratch.slice(v..2 * v),
                            &mut state.ba.slice_mut(..ba_len),
                            cfg.num_k_heads,
                            cfg.num_v_heads,
                            kv_ratio,
                        )
                        .map_err(ModelError::Backend)?;
                }
                BaWeights::Separate(bw, aw) => {
                    CudaKernels::hc_matmul(
                        kernels,
                        &stream,
                        bw,
                        &state.x.slice(..n_embd),
                        &mut state.beta.slice_mut(..cfg.num_v_heads),
                        n_embd,
                        cfg.num_v_heads,
                        1,
                    )
                    .map_err(ModelError::Backend)?;
                    CudaKernels::hc_matmul(
                        kernels,
                        &stream,
                        aw,
                        &state.x.slice(..n_embd),
                        &mut state.alpha.slice_mut(..cfg.num_v_heads),
                        n_embd,
                        cfg.num_v_heads,
                        1,
                    )
                    .map_err(ModelError::Backend)?;
                    kernels
                        .deltanet_ba_pack(
                            &stream,
                            &state.beta.slice(..cfg.num_v_heads),
                            &state.alpha.slice(..cfg.num_v_heads),
                            &mut state.ba.slice_mut(..ba_len),
                            cfg.num_k_heads,
                            cfg.num_v_heads,
                            kv_ratio,
                        )
                        .map_err(ModelError::Backend)?;
                }
            }

            kernels
                .deltanet_conv1d_silu(
                    &stream,
                    &mut state.conv_state.slice_mut(..conv_state_len),
                    &state.qkv.slice(..cfg.qkv_dim),
                    &conv_w,
                    &mut state.conv_out.slice_mut(..cfg.qkv_dim),
                    cfg.qkv_dim,
                    cfg.conv_kernel,
                )
                .map_err(ModelError::Backend)?;

            kernels
                .deltanet_recurrent(
                    &stream,
                    &mut state.ssm_state.slice_mut(..),
                    &state.conv_out.slice(..cfg.qkv_dim),
                    &state.gate_z.slice(..cfg.d_inner),
                    &state.ba.slice(..ba_len),
                    &ssm_a,
                    &dt_bias,
                    &norm_w,
                    &mut state.rec_out.slice_mut(..cfg.d_inner),
                    &state.config.slice(..),
                    cfg.num_v_heads,
                    delta.ssm_norm.eps,
                    cfg.norm_eps,
                    cfg.gate_activation,
                )
                .map_err(ModelError::Backend)?;

            CudaKernels::hc_matmul(
                kernels,
                &stream,
                &out_w,
                &state.rec_out.slice(..cfg.d_inner),
                &mut state.out.slice_mut(..n_embd),
                cfg.d_inner,
                n_embd,
                1,
            )
            .map_err(ModelError::Backend)?;

            let out_col = dtoh(&state.out.slice(..n_embd))?;
            for e in 0..n_embd {
                out[e * t + ti] = out_col[e];
            }
        }
        Tensor::from_f32(&out, vec![n_embd, t])
            .map(Some)
            .map_err(Into::into)
    }

    /// Run the whole dense-attention block on the device: Q/K/V projections
    /// from the resident weights, `split_q_gate` + `qk_norm_per_head` + the
    /// leading NeoX RoPE, a device-resident KV cache, `flash_attention_cached`,
    /// the per-head sigmoid gate and the output projection. Only the input
    /// column and the output column cross the bus. Returns `Ok(None)` only for
    /// a QSA/indexer layer (host-only), so the caller falls back to the host
    /// `mixer_forward`; a dense layer the device owns never declines.
    fn attn_forward(
        &mut self,
        layer_idx: usize,
        attn: &Qwen4ExpAttention,
        mixed: &Tensor,
        base_pos: usize,
        inv_freq: &[f32],
        _backend: &dyn Backend,
    ) -> ModelResult<Option<Tensor>> {
        if attn.indexer.is_some() {
            return Ok(None);
        }
        let n_embd = self.n_embd;
        let shape = mixed.shape();
        if shape.len() != 2 || shape[0] != n_embd {
            return Err(ModelError::TensorShapeMismatch {
                name: "attn mixed".into(),
                expected: vec![n_embd, 0],
                got: shape.to_vec(),
            });
        }
        let t = shape[1];
        if t == 0 || t > self.max_t {
            return Err(ModelError::ConfigError(format!(
                "qwen4exp fused attn: token count {t} outside 1..={}",
                self.max_t
            )));
        }
        if inv_freq != self.attn.inv_freq_host.as_slice() {
            // The tables are compared value-wise, so report the values: a
            // length-only message is misleading when the lengths match and
            // only an entry differs.
            let detail = match inv_freq
                .iter()
                .zip(self.attn.inv_freq_host.iter())
                .position(|(a, b)| a != b)
            {
                Some(i) => format!(
                    "first mismatch at index {i}: orchestrator {} vs device {}",
                    inv_freq[i], self.attn.inv_freq_host[i]
                ),
                None => format!(
                    "lengths differ: orchestrator {} vs device {}",
                    inv_freq.len(),
                    self.attn.inv_freq_host.len()
                ),
            };
            return Err(ModelError::ConfigError(format!(
                "qwen4exp fused attn: the orchestrator's RoPE table disagrees with the \
                 device table ({detail})"
            )));
        }
        #[cfg(test)]
        {
            self.attn.calls += 1;
        }

        let store = self.backend.gpu_weights.as_ref().ok_or_else(|| {
            ModelError::ConfigError("qwen4exp fused engine has no resident weights".into())
        })?;
        let stream = Arc::clone(&self.backend.stream);
        let kernels = &self.backend.kernels;
        let hd = attn.head_dim;
        let nh = attn.num_heads;
        let nkv = attn.num_kv_heads;
        let rope_dims = attn.rope_dims;

        let wq = hc_weight(store, &attn.wq, "attn_q")?;
        let wk = hc_weight(store, &attn.wk, "attn_k")?;
        let wv = hc_weight(store, &attn.wv, "attn_v")?;
        let wo = hc_weight(store, &attn.wo, "attn_output")?;
        let q_norm = f32_view(store, &attn.q_norm.weight, "attn_q_norm.weight")?;
        let k_norm = f32_view(store, &attn.k_norm.weight, "attn_k_norm.weight")?;

        let state = self
            .attn
            .layers
            .get_mut(layer_idx)
            .and_then(|s| s.as_mut())
            .ok_or_else(|| {
                ModelError::ConfigError(format!(
                    "qwen4exp fused attn: layer {layer_idx} has no device attention state"
                ))
            })?;
        let expected_id = attn.wq.weight.name().ok_or_else(|| {
            ModelError::ConfigError(
                "qwen4exp fused attn: attn_q weight has no name to key device state".into(),
            )
        })?;
        if state.id != expected_id {
            return Err(ModelError::ConfigError(format!(
                "qwen4exp fused attn: layer_idx {layer_idx} addresses device state for {:?} but \
                 was handed {:?}; the hook was given a different layer slice",
                state.id, expected_id
            )));
        }
        if state.num_heads != nh
            || state.num_kv_heads != nkv
            || state.head_dim != hd
            || state.rope_dims != rope_dims
        {
            return Err(ModelError::ConfigError(
                "qwen4exp fused attn: device geometry disagrees with the layer".into(),
            ));
        }
        // Mirror the host path's context bound before writing the KV cache:
        // `update_kv_cache` indexes `pos` into `[nkv, max_seq, hd]`, so an
        // out-of-range position would corrupt neighboring memory rather than
        // error. `run_impl` already rejects it, but the block owns its bounds.
        let end = base_pos.checked_add(t).ok_or_else(|| {
            ModelError::ConfigError("qwen4exp fused attn: position overflow".into())
        })?;
        if end > state.max_seq {
            return Err(ModelError::ContextLengthExceeded {
                current: end,
                max: state.max_seq,
            });
        }

        let scale = 1.0f32 / (hd as f32).sqrt();
        let md = mixed.as_f32()?;
        let mut out = vec![0.0f32; n_embd * t];
        let half_rope = rope_dims / 2;
        let mut col = vec![0.0f32; n_embd];
        for ti in 0..t {
            let pos = base_pos + ti;
            for (e, slot) in col.iter_mut().enumerate() {
                *slot = md[e * t + ti];
            }
            stream
                .memcpy_htod(&col, &mut state.x.slice_mut(..n_embd))
                .map_err(|e| {
                    ModelError::Backend(BackendError::OperationFailed(format!(
                        "qwen4exp fused attn htod x: {e}"
                    )))
                })?;

            CudaKernels::hc_matmul(
                kernels,
                &stream,
                &wq,
                &state.x.slice(..n_embd),
                &mut state.q_raw.slice_mut(..2 * nh * hd),
                n_embd,
                2 * nh * hd,
                1,
            )
            .map_err(ModelError::Backend)?;

            // Split the interleaved `[q_h | gate_h]` wq output per head.
            {
                let cfg = LaunchConfig {
                    grid_dim: (nh as u32, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                };
                crate::launch_kernel!(
                    stream,
                    kernels.split_q_gate,
                    cfg,
                    &state.q_raw,
                    &mut state.q,
                    &mut state.gate,
                    &(nh as i32),
                    &(hd as i32),
                    &(hd as i32)
                )
                .map_err(|e| {
                    ModelError::Backend(BackendError::OperationFailed(format!(
                        "qwen4exp fused attn split_q_gate: {e}"
                    )))
                })?;
            }

            // Per-head RMS norm on Q and K.
            {
                let block = 256.min(hd.next_power_of_two()) as u32;
                let cfg = LaunchConfig {
                    grid_dim: (nh as u32, 1, 1),
                    block_dim: (block, 1, 1),
                    shared_mem_bytes: block * 4,
                };
                crate::launch_kernel!(
                    stream,
                    kernels.qk_norm_per_head,
                    cfg,
                    &mut state.q,
                    &q_norm,
                    &attn.q_norm.eps,
                    &(nh as i32),
                    &(hd as i32),
                    &(hd as i32)
                )
                .map_err(|e| {
                    ModelError::Backend(BackendError::OperationFailed(format!(
                        "qwen4exp fused attn q_norm: {e}"
                    )))
                })?;
            }

            CudaKernels::hc_matmul(
                kernels,
                &stream,
                &wk,
                &state.x.slice(..n_embd),
                &mut state.k.slice_mut(..nkv * hd),
                n_embd,
                nkv * hd,
                1,
            )
            .map_err(ModelError::Backend)?;
            {
                let block = 256.min(hd.next_power_of_two()) as u32;
                let cfg = LaunchConfig {
                    grid_dim: (nkv as u32, 1, 1),
                    block_dim: (block, 1, 1),
                    shared_mem_bytes: block * 4,
                };
                crate::launch_kernel!(
                    stream,
                    kernels.qk_norm_per_head,
                    cfg,
                    &mut state.k,
                    &k_norm,
                    &attn.k_norm.eps,
                    &(nkv as i32),
                    &(hd as i32),
                    &(hd as i32)
                )
                .map_err(|e| {
                    ModelError::Backend(BackendError::OperationFailed(format!(
                        "qwen4exp fused attn k_norm: {e}"
                    )))
                })?;
            }

            CudaKernels::hc_matmul(
                kernels,
                &stream,
                &wv,
                &state.x.slice(..n_embd),
                &mut state.v.slice_mut(..nkv * hd),
                n_embd,
                nkv * hd,
                1,
            )
            .map_err(ModelError::Backend)?;

            // Leading-section NeoX RoPE (the real geometry is 64 of 256 dims).
            {
                let block = 256.min(half_rope).max(1) as u32;
                let cfg = LaunchConfig {
                    grid_dim: ((nh + nkv) as u32, 1, 1),
                    block_dim: (block, 1, 1),
                    shared_mem_bytes: 0,
                };
                crate::launch_kernel!(
                    stream,
                    kernels.rope_leading,
                    cfg,
                    &self.attn.inv_freq,
                    &mut state.q,
                    &mut state.k,
                    &(nh as i32),
                    &(nkv as i32),
                    &(hd as i32),
                    &(rope_dims as i32),
                    &(pos as i32)
                )
                .map_err(|e| {
                    ModelError::Backend(BackendError::OperationFailed(format!(
                        "qwen4exp fused attn rope_leading: {e}"
                    )))
                })?;
            }

            // Write the new K/V into the device cache at `pos`.
            {
                let total = nkv * hd;
                let block = 256.min(total.next_power_of_two()) as u32;
                let cfg = LaunchConfig {
                    grid_dim: (total.div_ceil(block as usize) as u32, 1, 1),
                    block_dim: (block, 1, 1),
                    shared_mem_bytes: 0,
                };
                crate::launch_kernel!(
                    stream,
                    kernels.update_kv_cache,
                    cfg,
                    &state.k,
                    &state.v,
                    &mut state.k_cache,
                    &mut state.v_cache,
                    &(nkv as i32),
                    &(hd as i32),
                    &(hd as i32),
                    &(state.max_seq as i32),
                    &(pos as i32)
                )
                .map_err(|e| {
                    ModelError::Backend(BackendError::OperationFailed(format!(
                        "qwen4exp fused attn update_kv_cache: {e}"
                    )))
                })?;
            }

            // Dense causal attention over cells `0..=pos`.
            {
                let block_attn = 256u32;
                let shared = (hd + 256 + 4) * 4;
                let cfg = LaunchConfig {
                    grid_dim: (nh as u32, 1, 1),
                    block_dim: (block_attn, 1, 1),
                    shared_mem_bytes: shared as u32,
                };
                crate::launch_kernel!(
                    stream,
                    kernels.flash_attention_cached,
                    cfg,
                    &state.q,
                    &state.k_cache,
                    &state.v_cache,
                    &mut state.attn,
                    &(nh as i32),
                    &(nkv as i32),
                    &(hd as i32),
                    &(hd as i32),
                    &(state.max_seq as i32),
                    &((pos + 1) as i32),
                    &scale,
                    &0i32,
                    &0.0f32
                )
                .map_err(|e| {
                    ModelError::Backend(BackendError::OperationFailed(format!(
                        "qwen4exp fused attn flash_attention_cached: {e}"
                    )))
                })?;
            }

            // `gated = sigmoid(gate) * attn`.
            {
                let total = nh * hd;
                let cfg = LaunchConfig {
                    grid_dim: (total.div_ceil(256) as u32, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                };
                crate::launch_kernel!(
                    stream,
                    kernels.attention_gate_sigmoid,
                    cfg,
                    &state.gate,
                    &state.attn,
                    &mut state.gated,
                    &(total as i32)
                )
                .map_err(|e| {
                    ModelError::Backend(BackendError::OperationFailed(format!(
                        "qwen4exp fused attn gate: {e}"
                    )))
                })?;
            }

            CudaKernels::hc_matmul(
                kernels,
                &stream,
                &wo,
                &state.gated.slice(..nh * hd),
                &mut state.out.slice_mut(..n_embd),
                nh * hd,
                n_embd,
                1,
            )
            .map_err(ModelError::Backend)?;

            let out_col = stream.clone_dtoh(&state.out.slice(..n_embd)).map_err(|e| {
                ModelError::Backend(BackendError::OperationFailed(format!(
                    "qwen4exp fused attn dtoh: {e}"
                )))
            })?;
            for e in 0..n_embd {
                out[e * t + ti] = out_col[e];
            }
        }
        Tensor::from_f32(&out, vec![n_embd, t])
            .map(Some)
            .map_err(Into::into)
    }

    /// Run the MoE FFN on the device: host router selection (as `gpu_only.rs`
    /// does), then each selected routed expert and each shared expert via the
    /// resident weights with device `hc_matmul` + `silu_f32` + `mul_f32`, and a
    /// device `scaled_add_f32` accumulation in selection order. Returns
    /// `Ok(None)` for a non-MoE or streamed bank, an unsupported activation, or
    /// when the test-only disable flag is set, so the caller falls back to the
    /// host [`moe_forward`].
    fn moe_forward(
        &mut self,
        _layer_idx: usize,
        ffn: &FfnLayer,
        mixed: &Tensor,
        n: usize,
        _backend: &dyn Backend,
    ) -> ModelResult<Option<Tensor>> {
        #[cfg(test)]
        if self.moe.disabled {
            return Ok(None);
        }
        let FfnLayer::Moe(moe) = ffn else {
            return Ok(None);
        };
        let Some(residents) = moe.experts.as_resident() else {
            return Ok(None);
        };
        if residents
            .iter()
            .chain(moe.shared_experts.iter())
            .any(|e| e.use_gelu || e.swiglu_limit > 0.0)
        {
            return Ok(None);
        }
        let n_embd = self.n_embd;
        let shape = mixed.shape();
        if shape.len() != 2 || shape[0] != n_embd || shape[1] != n {
            return Err(ModelError::TensorShapeMismatch {
                name: "moe mixed".into(),
                expected: vec![n_embd, n],
                got: shape.to_vec(),
            });
        }
        if n == 0 || n > self.max_t {
            return Err(ModelError::ConfigError(format!(
                "qwen4exp fused moe: token count {n} outside 1..={}",
                self.max_t
            )));
        }
        #[cfg(test)]
        {
            self.moe.calls += 1;
        }

        let store = self.backend.gpu_weights.as_ref().ok_or_else(|| {
            ModelError::ConfigError("qwen4exp fused engine has no resident weights".into())
        })?;
        let stream = Arc::clone(&self.backend.stream);
        let kernels = &self.backend.kernels;
        let md = mixed.as_f32()?;
        let mut out = vec![0.0f32; n_embd * n];
        let mut col = vec![0.0f32; n_embd];
        for ti in 0..n {
            for (e, slot) in col.iter_mut().enumerate() {
                *slot = md[e * n + ti];
            }
            // Router selection exactly as the host `MoeLayer::forward` does, so
            // the expert set and weights are bit-identical to the CPU path; the
            // device block only replaces the expert matmuls.
            let input_t = Tensor::from_f32(&col, vec![n_embd])?;
            let selection = moe.router.route(&input_t).map_err(ModelError::Backend)?;
            let indices = &selection.indices[0];
            let weights = &selection.weights[0];

            stream
                .memcpy_htod(&col, &mut self.moe.x.slice_mut(..n_embd))
                .map_err(|e| {
                    ModelError::Backend(BackendError::OperationFailed(format!(
                        "qwen4exp fused moe htod x: {e}"
                    )))
                })?;
            stream.memset_zeros(&mut self.moe.acc).map_err(|e| {
                ModelError::Backend(BackendError::OperationFailed(format!(
                    "qwen4exp fused moe acc reset: {e}"
                )))
            })?;

            for (position, &eid) in indices.iter().enumerate() {
                let expert = &residents[eid];
                let ff = expert.gate_proj.shape().get(1).copied().unwrap_or(0);
                if ff == 0 || ff > self.moe.ff {
                    return Err(ModelError::ConfigError(format!(
                        "qwen4exp fused moe: expert {eid} intermediate {ff} outside 1..={}",
                        self.moe.ff
                    )));
                }
                let gate_w = hc_weight_tensor(store, &expert.gate_proj, "moe expert gate")?;
                let up_w = hc_weight_tensor(store, &expert.up_proj, "moe expert up")?;
                let down_w = hc_weight_tensor(store, &expert.down_proj, "moe expert down")?;
                run_expert_device(
                    self.moe,
                    &stream,
                    kernels,
                    &gate_w,
                    &up_w,
                    &down_w,
                    ff,
                    n_embd,
                    weights[position],
                )?;
            }

            if !moe.shared_experts.is_empty() {
                let gate_scale = match &moe.shared_expert_gate {
                    Some(gate_w) => {
                        let gw = gate_w.as_f32()?;
                        let len = n_embd.min(gw.len());
                        let dot = crate::backend::cpu::simd::dot_f32(&col[..len], &gw[..len]);
                        1.0 / (1.0 + (-dot).exp())
                    }
                    None => 1.0,
                };
                for expert in &moe.shared_experts {
                    let ff = expert.gate_proj.shape().get(1).copied().unwrap_or(0);
                    if ff == 0 || ff > self.moe.ff {
                        return Err(ModelError::ConfigError(format!(
                            "qwen4exp fused moe: shared expert intermediate {ff} outside 1..={}",
                            self.moe.ff
                        )));
                    }
                    let gate_w = hc_weight_tensor(store, &expert.gate_proj, "moe shared gate")?;
                    let up_w = hc_weight_tensor(store, &expert.up_proj, "moe shared up")?;
                    let down_w = hc_weight_tensor(store, &expert.down_proj, "moe shared down")?;
                    run_expert_device(
                        self.moe, &stream, kernels, &gate_w, &up_w, &down_w, ff, n_embd, gate_scale,
                    )?;
                }
            }

            let out_col = stream
                .clone_dtoh(&self.moe.acc.slice(..n_embd))
                .map_err(|e| {
                    ModelError::Backend(BackendError::OperationFailed(format!(
                        "qwen4exp fused moe dtoh: {e}"
                    )))
                })?;
            for e in 0..n_embd {
                out[e * n + ti] = out_col[e];
            }
        }
        Tensor::from_f32(&out, vec![n_embd, n])
            .map(Some)
            .map_err(Into::into)
    }
}

/// One expert's `down(silu(gate(x)) * up(x))`, scaled by `scale` and added into
/// the MoE accumulator. `x` is `[n_embd]` in `moe.x`. The per-expert matmuls
/// use the same resident weights the per-op path dispatched by name.
//
// 9 parameters: the three resident weight views, the shared `MoeDevice`
// scratch, stream/kernels, and the expert geometry plus scale. The scratch is
// already the `&mut MoeDevice` receiver, so a wrapper would only move the same
// list into its constructor.
#[allow(clippy::too_many_arguments)]
fn run_expert_device(
    moe: &mut MoeDevice,
    stream: &Arc<CudaStream>,
    kernels: &CudaKernels,
    gate_w: &HcWeight<'_>,
    up_w: &HcWeight<'_>,
    down_w: &HcWeight<'_>,
    ff: usize,
    n_embd: usize,
    scale: f32,
) -> ModelResult<()> {
    CudaKernels::hc_matmul(
        kernels,
        stream,
        gate_w,
        &moe.x.slice(..n_embd),
        &mut moe.gate.slice_mut(..ff),
        n_embd,
        ff,
        1,
    )
    .map_err(ModelError::Backend)?;

    let silu_cfg = LaunchConfig {
        grid_dim: (ff.div_ceil(256) as u32, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    crate::launch_kernel!(
        stream,
        kernels.silu_f32,
        silu_cfg,
        &moe.gate,
        &mut moe.act,
        &(ff as i32)
    )
    .map_err(|e| {
        ModelError::Backend(BackendError::OperationFailed(format!(
            "qwen4exp fused moe silu: {e}"
        )))
    })?;

    CudaKernels::hc_matmul(
        kernels,
        stream,
        up_w,
        &moe.x.slice(..n_embd),
        &mut moe.up.slice_mut(..ff),
        n_embd,
        ff,
        1,
    )
    .map_err(ModelError::Backend)?;

    crate::launch_kernel!(
        stream,
        kernels.mul_f32,
        silu_cfg,
        &moe.act,
        &moe.up,
        &mut moe.inter,
        &(ff as i32)
    )
    .map_err(|e| {
        ModelError::Backend(BackendError::OperationFailed(format!(
            "qwen4exp fused moe mul: {e}"
        )))
    })?;

    CudaKernels::hc_matmul(
        kernels,
        stream,
        down_w,
        &moe.inter.slice(..ff),
        &mut moe.expert_out.slice_mut(..n_embd),
        ff,
        n_embd,
        1,
    )
    .map_err(ModelError::Backend)?;

    let add_cfg = LaunchConfig {
        grid_dim: (n_embd.div_ceil(256) as u32, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    crate::launch_kernel!(
        stream,
        kernels.scaled_add_f32,
        add_cfg,
        &mut moe.acc,
        &moe.expert_out,
        &scale,
        &(n_embd as i32)
    )
    .map_err(|e| {
        ModelError::Backend(BackendError::OperationFailed(format!(
            "qwen4exp fused moe scaled_add: {e}"
        )))
    })?;
    Ok(())
}

/// Fused Qwen3.8-Flash-Next inference engine (single sequence).
pub(crate) struct Qwen4ExpGpuInference {
    /// The per-op backend the host-orchestrated ops (QSA mixer, PLE, and any
    /// layer a device block declines) dispatch through, and the owner of the
    /// resident weight store the device blocks read.
    backend: Arc<CudaBackend>,
    model: Qwen4ExpModel,
    ctx: crate::model::InferenceContext,
    scratch: Scratch,
    dn: DnDevice,
    attn: AttnDevice,
    moe: MoeDevice,
    n_embd: usize,
    vocab: usize,
    max_t: usize,
}

impl Qwen4ExpGpuInference {
    /// Build the fused engine for `model`, sizing the scratch to `max_batch`
    /// tokens — the most one `run_hooked` call may carry, and the chunk width
    /// [`GpuInference::prefill_tokens`] splits a prompt into.
    ///
    /// The arena is deliberately capped at a prefill chunk, NOT sized to
    /// `config.max_seq_len`: at the real checkpoint's context (262144) the
    /// `[n_embd, hc, T]` residual would reserve tens of GiB of
    /// always-zero-touch scratch and turn a recoverable init into an OOM,
    /// defeating the degrade goal. [`HcDeviceHook`] rejects any chunk larger
    /// than the allocation, so the cap cannot be silently exceeded.
    ///
    /// Borrows `model` for weight upload and context creation only. Fallible
    /// by design: a CUDA init/OOM/upload failure or a missing required HC
    /// weight must stay recoverable so the dispatch can degrade to
    /// the per-op path or CPU rather than failing the load.
    pub(crate) fn from_model(model: Qwen4ExpModel, max_batch: usize) -> BackendResult<Self> {
        #[cfg(test)]
        if FORCE_FUSED_INIT_FAILURE.with(std::cell::Cell::get) {
            return Err(BackendError::OperationFailed(
                "qwen4exp fused: forced init failure (test)".into(),
            ));
        }
        let mut backend = CudaBackend::new()?;
        backend.load_qwen4exp_weights(&model)?;
        Self::from_loaded_backend(backend, model, max_batch)
    }

    /// Build on an already-uploaded backend. Split from [`Self::from_model`]
    /// so a test can hand in a store with a required HC weight removed and
    /// prove the residency probe rejects it.
    fn from_loaded_backend(
        backend: CudaBackend,
        mut model: Qwen4ExpModel,
        max_batch: usize,
    ) -> BackendResult<Self> {
        let config = model.config();
        let n_embd = config.hidden_size;
        let vocab = config.vocab_size;
        let max_seq = config.max_seq_len;
        if max_batch == 0 {
            return Err(BackendError::OperationFailed(
                "qwen4exp fused: max_batch must be nonzero".into(),
            ));
        }
        if max_batch > max_seq {
            return Err(BackendError::OperationFailed(format!(
                "qwen4exp fused: max_batch {max_batch} exceeds model context {max_seq}"
            )));
        }

        // Residency probe before any allocation: a missing weight must fail
        // here, not on every token at forward time.
        {
            let store = backend.gpu_weights.as_ref().ok_or_else(|| {
                BackendError::OperationFailed(
                    "qwen4exp fused: weight upload produced no device store".into(),
                )
            })?;
            require_hc_residency(store, model.hc_head(), "hc_head")?;
            for (i, layer) in model.layers().iter().enumerate() {
                require_hc_residency(store, &layer.hc_attn, &format!("layer {i} hc_attn"))?;
                require_hc_residency(store, &layer.hc_ffn, &format!("layer {i} hc_ffn"))?;
                if let Qwen4ExpMixer::Gdn(dn) = &layer.mixer {
                    require_dn_residency(store, dn, &format!("layer {i} gdn"))?;
                }
                if let Qwen4ExpMixer::Attn(a) = &layer.mixer {
                    require_attn_residency(store, a, &format!("layer {i} attn"))?;
                }
                require_moe_residency(store, &layer.ffn, &format!("layer {i} moe"))?;
            }
        }

        let backend = Arc::new(backend);
        let hc = model.hc_count();
        // The `hc_mix` arena's rank buffers are sized to the widest low-rank
        // gate across the model's HC blocks, so one arena serves every layer.
        let max_rank = model
            .layers()
            .iter()
            .flat_map(|l| [&l.hc_attn, &l.hc_ffn])
            .chain(std::iter::once(model.hc_head()))
            .map(|b| b.down.out_features)
            .max()
            .unwrap_or(0);
        let scratch = Scratch::new(&backend.stream, n_embd, hc, max_rank, max_batch)?;
        let dn = DnDevice::new(&backend.stream, &model, n_embd)?;
        let attn = AttnDevice::new(&backend.stream, &model, n_embd)?;
        let moe = MoeDevice::new(&backend.stream, &model, n_embd)?;
        // The device block owns exactly the layers `AttnDevice` allocated state
        // for. Tell the model to skip their host K/V cache: those layers never
        // decline to the host path, so the allocation would be dead weight (on
        // the real config, roughly half the ~24 GiB of Qwen4Exp KV).
        let device_owned: Vec<bool> = attn.layers.iter().map(|s| s.is_some()).collect();
        model
            .set_device_owned_attention(device_owned)
            .map_err(|e| BackendError::OperationFailed(e.to_string()))?;
        let ctx = model.create_context(Arc::clone(&backend) as Arc<dyn Backend>);
        Ok(Self {
            backend,
            model,
            ctx,
            scratch,
            dn,
            attn,
            moe,
            n_embd,
            vocab,
            max_t: max_batch,
        })
    }

    /// One chunk through the orchestrator with the HC hook installed, returning
    /// the post-head-mixer hidden states `[n_embd, n]`.
    fn run_hidden(&mut self, tokens: &[u32]) -> BackendResult<Tensor> {
        let mut hook = HcDeviceHook {
            backend: &self.backend,
            scratch: &mut self.scratch,
            dn: &mut self.dn,
            attn: &mut self.attn,
            moe: &mut self.moe,
            n_embd: self.n_embd,
            max_t: self.max_t,
        };
        self.model
            .run_hooked(tokens, &mut self.ctx, &mut hook)
            .map_err(|e| BackendError::OperationFailed(format!("qwen4exp fused forward: {e}")))
    }

    /// Hidden states plus the LM head, as [`GpuInference::forward`] consumes.
    fn run_logits(&mut self, tokens: &[u32]) -> BackendResult<Vec<f32>> {
        let hidden = self.run_hidden(tokens)?;
        let last = Qwen4ExpModel::last_column(&hidden).map_err(|e| {
            BackendError::OperationFailed(format!("qwen4exp fused last column: {e}"))
        })?;
        let mut logits = Tensor::zeros(vec![self.vocab], DType::F32);
        self.model
            .output()
            .forward_no_bias(&last, &mut logits, self.backend.as_ref())
            .map_err(|e| BackendError::OperationFailed(format!("qwen4exp fused logits: {e}")))?;
        logits
            .as_f32()
            .map(<[f32]>::to_vec)
            .map_err(|e| BackendError::OperationFailed(format!("qwen4exp fused logits: {e}")))
    }
}

impl GpuInference for Qwen4ExpGpuInference {
    fn backend_name(&self) -> &'static str {
        "cuda"
    }

    fn forward(&mut self, token_id: u32) -> BackendResult<Vec<f32>> {
        self.run_logits(&[token_id])
    }

    fn prefill_token(&mut self, token_id: u32) -> BackendResult<()> {
        // No head: `run_hidden` advances exactly the same QSA/PLE/DeltaNet and
        // device state a full forward would, so prefill must not pay the
        // LM-head projection.
        self.run_hidden(&[token_id]).map(|_| ())
    }

    /// Chunked prefill through the device blocks: one `run_hidden` per
    /// `max_t`-token chunk, so the per-layer HC kernels launch once per chunk
    /// instead of once per token and the LM head never runs for a prompt token.
    /// The device GDN/attention/MoE blocks still loop a chunk's tokens one at a
    /// time (only the HC kernels carry the `T` axis); the chunking is purely to
    /// keep the prompt off the LM head. Positions and the persistent KV/GDN
    /// state advance exactly as the per-token loop would — the blocks iterate a
    /// chunk's tokens in order and `base_pos` is the chunk's first position —
    /// so this is token-for-token identical to calling `prefill_token` per token.
    fn prefill_tokens(&mut self, tokens: &[u32]) -> BackendResult<()> {
        for chunk in tokens.chunks(self.max_t) {
            self.run_hidden(chunk)?;
        }
        Ok(())
    }

    fn reset(&mut self) {
        // `InferenceContext::reset` rewinds `position`, the recurrent state and
        // the lazily-built qwen4exp (QSA/PLE) state, so it is equivalent to a
        // rebuild: the next forward reallocates the qwen4exp state fresh.
        self.ctx.reset();
        // The device GDN state is not part of `ctx`, so zero it explicitly.
        // A failed reset disables the device GDN block: the hook then declines
        // and the forward uses the host path, whose state `ctx.reset` already
        // zeroed, rather than decoding on stale device state.
        if let Err(e) = self.dn.reset(&self.backend.stream) {
            tracing::error!("qwen4exp fused: device GDN reset failed: {e}; using host GDN");
            self.dn.disabled = true;
        }
    }

    fn position(&self) -> usize {
        self.ctx.position
    }

    /// The model owns its per-sequence attention state (`qwen4exp_state`), so
    /// hand back its no-KV context: the wrapper reads only `ctx.position` /
    /// `ctx.kv_cache.seq_len`, and the generic cache (tens of GiB at the real
    /// config) would be dead weight. See `Qwen4ExpModel::create_context`.
    fn create_context(
        &self,
        _config: &crate::model::ModelConfig,
        backend: Arc<dyn Backend>,
    ) -> Option<crate::model::InferenceContext> {
        Some(self.model.create_context(backend))
    }

    fn supports_hidden_states(&self) -> bool {
        true
    }

    fn hidden_states(&mut self, token_id: u32) -> Option<BackendResult<Vec<f32>>> {
        let hidden = match self.run_hidden(&[token_id]) {
            Ok(h) => h,
            Err(e) => return Some(Err(e)),
        };
        let last = match Qwen4ExpModel::last_column(&hidden) {
            Ok(l) => l,
            Err(e) => {
                return Some(Err(BackendError::OperationFailed(format!(
                    "qwen4exp fused hidden: {e}"
                ))));
            }
        };
        Some(
            last.as_f32()
                .map(<[f32]>::to_vec)
                .map_err(|e| BackendError::OperationFailed(format!("qwen4exp fused hidden: {e}"))),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::cpu::CpuBackend;
    use crate::backend::cuda::cuda_present_or_skip;
    use crate::model::ModelLoader;
    use crate::model::qwen4exp::{
        build_qwen4exp_model, tests::write_qwen4exp_model_gguf,
        tests::write_qwen4exp_model_gguf_rope_topk,
    };

    /// Greedy parity, mirroring `v41_gpu.rs`'s
    /// `fused_engine_forward_matches_cpu_forward`: the same tiny qwen4exp
    /// fixture on the CPU reference and the fused engine, prefill plus final
    /// token, logits within 1e-3 and the same argmax, and `reset()` rewinds.
    #[test]
    fn fused_engine_forward_matches_cpu_forward() {
        if !cuda_present_or_skip("qwen4exp fused parity") {
            return;
        }
        let tokens = [1u32, 2, 3, 0, 2];
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("tiny_qwen4exp.gguf");
        write_qwen4exp_model_gguf(&path, 8, 1, 2);

        // Reference: CPU forward over the whole prompt, last-token logits.
        let cpu_loader = ModelLoader::load(&path).unwrap();
        let cpu_model = build_qwen4exp_model(&cpu_loader).unwrap();
        let mut cpu_ctx = cpu_model.create_context(Arc::new(CpuBackend::new()) as Arc<dyn Backend>);
        let cpu_logits = cpu_model.forward(&tokens, &mut cpu_ctx).unwrap();
        let cpu_logits = cpu_logits.as_f32().unwrap().to_vec();

        // Fused engine, driven exactly as `GpuModelWrapper` would.
        let gpu_loader = ModelLoader::load(&path).unwrap();
        let gpu_model = build_qwen4exp_model(&gpu_loader).unwrap();
        let mut engine = Qwen4ExpGpuInference::from_model(gpu_model, 1)
            .expect("fused engine must build on a CUDA host");
        let last = tokens.len() - 1;
        for &t in &tokens[..last] {
            engine.prefill_token(t).unwrap();
        }
        let fused = engine.forward(tokens[last]).unwrap();

        assert_eq!(
            engine.position(),
            tokens.len(),
            "position advances per token"
        );
        assert_eq!(fused.len(), cpu_logits.len(), "logit shape parity");
        assert!(
            fused.iter().all(|v| v.is_finite()),
            "fused logits must be finite"
        );
        let max_abs = fused
            .iter()
            .zip(cpu_logits.iter())
            .map(|(f, c)| (f - c).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_abs < 1e-3,
            "fused vs CPU logits must agree within 1e-3, max abs {max_abs}"
        );

        // First-maximum argmax.
        let argmax = |v: &[f32]| {
            let mut best = 0usize;
            for (i, &x) in v.iter().enumerate().skip(1) {
                if x > v[best] {
                    best = i;
                }
            }
            best
        };
        assert_eq!(
            argmax(&fused),
            argmax(&cpu_logits),
            "fused and CPU forwards must pick the same next token"
        );
        eprintln!(
            "qwen4exp fused parity: max_abs={max_abs:e}, argmax fused={} cpu={}",
            argmax(&fused),
            argmax(&cpu_logits)
        );

        engine.reset();
        assert_eq!(engine.position(), 0, "reset must rewind the cache");
    }

    /// Every residency probe must reject a resident quant dtype `hc_matmul`
    /// cannot run at *init* — not just the HC probe. An MXFP4 GDN/attn/MoE
    /// projection would otherwise pass presence-only probing, build the engine
    /// and then error on every token, bypassing the dispatch's degrade.
    ///
    /// The shared check resolves the tensor exactly as the forward does
    /// (`hc_weight`/`hc_weight_tensor`) and then validates the geometry
    /// `hc_matmul` will launch with. This test drives the resolution with a
    /// store that holds each projection resident as MXFP4, asserting every
    /// probe helper refuses it — so a future probe that forgets the check
    /// fails here.
    #[test]
    fn residency_probe_rejects_unsupported_quant_dtypes() {
        if !cuda_present_or_skip("residency dtype probe") {
            return;
        }
        let ctx = cudarc::driver::CudaContext::new(0).expect("cuda context");
        let stream = ctx.new_stream().expect("cuda stream");
        // MXFP4: resident-able, but `hc_matmul` has no kernel for it.
        assert!(!super::super::kernels::hc_matmul_supports_quant(
            DType::MXFP4
        ));

        let (k, n) = (256usize, 4usize);
        let mut store = GpuWeightStore::new(stream.clone());
        let bytes = vec![0u8; (k / DType::MXFP4.block_size()) * n * DType::MXFP4.block_bytes()];
        let dev = stream.clone_htod(&bytes).expect("mxfp4 bytes htod");
        store.insert_quantized_slice("w", dev, vec![k, n], DType::MXFP4, k * n);

        let mut weight = Tensor::zeros(vec![k, n], DType::F32);
        weight.set_name("w");
        let linear = Linear::new(weight.clone(), None).expect("linear");
        // `HcWeight` is not `Debug`, so match rather than `expect_err`.
        let err = match require_hc_linear(&store, &linear, "probe") {
            Ok(_) => panic!("an MXFP4 resident weight must be refused at init"),
            Err(e) => e,
        };
        let msg = err.to_string();
        assert!(
            msg.contains("MXFP4") && msg.contains("cannot run"),
            "the refusal must name the dtype and that hc_matmul cannot run it: {msg}"
        );

        let err = match require_hc_tensor(&store, &weight, "probe") {
            Ok(_) => panic!("an MXFP4 resident expert weight must be refused at init"),
            Err(e) => e,
        };
        assert!(err.to_string().contains("MXFP4"), "{err}");
    }

    /// `CudaBackend::gpu_weight_dtype` must report the *stored* dtype of a
    /// quantized entry, not just `F32`. The synthetic upload fixture is
    /// all-F32, so the upload test cannot reach this branch; insert a Q4_K
    /// store entry directly (no real checkpoint needed) and pin both the
    /// quantized and the absent result.
    #[test]
    fn gpu_weight_dtype_reports_the_quantized_store_branch() {
        if !cuda_present_or_skip("gpu_weight_dtype quantized branch") {
            return;
        }
        let mut backend = CudaBackend::new().expect("device present");
        let mut store = GpuWeightStore::new(backend.stream.clone());
        let (k, n) = (256usize, 4usize);
        let bytes = vec![0u8; (k / DType::Q4K.block_size()) * n * DType::Q4K.block_bytes()];
        let dev = store.stream().clone_htod(&bytes).expect("q4k bytes htod");
        store.insert_quantized_slice("w", dev, vec![k, n], DType::Q4K, k * n);
        backend.gpu_weights = Some(store);

        assert_eq!(
            backend.gpu_weight_dtype("w"),
            Some(DType::Q4K),
            "a resident quantized entry must report its block dtype"
        );
        assert_eq!(
            backend.gpu_weight_dtype("absent"),
            None,
            "an absent name must report no store entry rather than a default dtype"
        );
    }

    /// `hidden_states` on the fused engine must match the CPU's
    /// post-final-norm last-token vector. The fused `run_hidden` is otherwise
    /// only reached through `forward`, which also applies the LM head, so a
    /// broken hidden-only path could hide behind a correct logits argmax.
    #[test]
    fn fused_engine_hidden_states_match_cpu() {
        if !cuda_present_or_skip("qwen4exp fused hidden states") {
            return;
        }
        let tokens = [1u32, 2, 3, 0, 2];
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("tiny_qwen4exp.gguf");
        write_qwen4exp_model_gguf(&path, 8, 1, 2);

        let cpu_loader = ModelLoader::load(&path).unwrap();
        let cpu_model = build_qwen4exp_model(&cpu_loader).unwrap();
        let mut cpu_ctx = cpu_model.create_context(Arc::new(CpuBackend::new()) as Arc<dyn Backend>);
        let cpu_hidden = cpu_model.hidden_states(&tokens, &mut cpu_ctx).unwrap();
        let cpu_hidden = cpu_hidden.as_f32().unwrap().to_vec();

        let gpu_loader = ModelLoader::load(&path).unwrap();
        let gpu_model = build_qwen4exp_model(&gpu_loader).unwrap();
        let mut engine =
            Qwen4ExpGpuInference::from_model(gpu_model, 1).expect("fused engine builds");
        let last = tokens.len() - 1;
        engine.prefill_tokens(&tokens[..last]).unwrap();
        let fused = engine
            .hidden_states(tokens[last])
            .expect("fused engine advertises hidden-state support")
            .expect("hidden state");
        assert_eq!(fused.len(), cpu_hidden.len(), "hidden width parity");
        let max_abs = fused
            .iter()
            .zip(cpu_hidden.iter())
            .map(|(f, c)| (f - c).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_abs < 1e-3,
            "fused hidden states must match the CPU within 1e-3, max abs {max_abs}"
        );
    }

    /// The parity test would also pass if `gdn_forward` silently declined and
    /// the forward fell back to the host loop, so pin the device path: every
    /// GDN layer runs on device, and the device conv/ssm state advances off
    /// zero (proving it is the stateful device block that produced the
    /// logits, not the host `RecurrentState`).
    #[test]
    fn fused_engine_runs_gdn_on_device() {
        if !cuda_present_or_skip("qwen4exp device GDN") {
            return;
        }
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("tiny_qwen4exp.gguf");
        write_qwen4exp_model_gguf(&path, 8, 1, 2);
        let loader = ModelLoader::load(&path).unwrap();
        let model = build_qwen4exp_model(&loader).unwrap();
        let gdn_layers = model
            .layers()
            .iter()
            .filter(|l| matches!(&l.mixer, Qwen4ExpMixer::Gdn(_)))
            .count();
        assert!(gdn_layers > 0, "the fixture must carry GDN layers");

        let mut engine = Qwen4ExpGpuInference::from_model(model, 1).expect("fused engine builds");
        assert!(!engine.dn.disabled, "device GDN must be enabled at init");
        assert_eq!(engine.dn.calls, 0);

        engine.prefill_token(7).unwrap();
        assert_eq!(
            engine.dn.calls, gdn_layers,
            "one token must run each of the {gdn_layers} GDN layers on device"
        );

        let stream = Arc::clone(&engine.backend.stream);
        let state = engine
            .dn
            .layers
            .iter()
            .flatten()
            .next()
            .expect("a GDN layer state");
        let conv = stream.clone_dtoh(&state.conv_state).unwrap();
        let ssm = stream.clone_dtoh(&state.ssm_state).unwrap();
        assert!(
            conv.iter().any(|v| *v != 0.0) && ssm.iter().any(|v| *v != 0.0),
            "device conv/ssm state must have advanced off zero"
        );
    }

    /// `reset` must zero the device GDN state, or sequence N+1 would inherit
    /// sequence N's recurrent state. Forward the same token before and after a
    /// reset: the logits must be bit-identical.
    #[test]
    fn reset_zeroes_device_gdn_state() {
        if !cuda_present_or_skip("qwen4exp device GDN reset") {
            return;
        }
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("tiny_qwen4exp.gguf");
        write_qwen4exp_model_gguf(&path, 8, 1, 2);
        let loader = ModelLoader::load(&path).unwrap();
        let model = build_qwen4exp_model(&loader).unwrap();
        let mut engine = Qwen4ExpGpuInference::from_model(model, 1).expect("fused engine builds");
        let gdn_layers = engine.dn.layers.iter().filter(|l| l.is_some()).count();
        assert!(gdn_layers > 0, "the fixture must carry GDN layers");

        let first = engine.forward(7).unwrap();
        assert_eq!(engine.dn.calls, gdn_layers);
        engine.reset();
        assert_eq!(engine.position(), 0, "reset must rewind the position");
        let second = engine.forward(7).unwrap();
        assert_eq!(
            first, second,
            "a token forwarded after reset must match the first run: device GDN state was not \
             zeroed"
        );
    }

    /// If the device-state reset fails, the engine must not decode on stale
    /// device state: it disables the device GDN block and the forward falls
    /// back to the host path (whose state `ctx.reset` zeroed), which still
    /// matches the CPU reference. The failure is thread-scoped, like the
    /// fused-init injection.
    #[test]
    fn failed_device_reset_disables_and_falls_back() {
        if !cuda_present_or_skip("qwen4exp device GDN reset failure") {
            return;
        }
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("tiny_qwen4exp.gguf");
        write_qwen4exp_model_gguf(&path, 8, 1, 2);
        let loader = ModelLoader::load(&path).unwrap();
        let model = build_qwen4exp_model(&loader).unwrap();
        let mut engine = Qwen4ExpGpuInference::from_model(model, 1).expect("fused engine builds");

        engine.prefill_token(7).unwrap();
        let device_calls = engine.dn.calls;
        assert!(device_calls > 0, "the device GDN block must have run");

        force_dn_reset_failure_for_test(true);
        engine.reset();
        force_dn_reset_failure_for_test(false);
        assert!(engine.dn.disabled, "a failed reset must disable device GDN");

        // The fallback forward must not touch the device GDN block and must
        // still agree with the CPU reference.
        let fallback = engine.forward(7).unwrap();
        assert_eq!(
            engine.dn.calls, device_calls,
            "no device GDN block may run after a failed reset"
        );
        assert!(fallback.iter().all(|v| v.is_finite()));

        let cpu_loader = ModelLoader::load(&path).unwrap();
        let cpu_model = build_qwen4exp_model(&cpu_loader).unwrap();
        let mut cpu_ctx = cpu_model.create_context(Arc::new(CpuBackend::new()) as Arc<dyn Backend>);
        let cpu = cpu_model.forward(&[7], &mut cpu_ctx).unwrap();
        let cpu = cpu.as_f32().unwrap();
        let max_abs = fallback
            .iter()
            .zip(cpu)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_abs < 1e-3,
            "host-fallback forward must match the CPU reference, max abs {max_abs}"
        );
    }

    /// A required HC weight that is not device-resident must fail
    /// init (engaging the dispatch's degrade) rather than build an engine that errors
    /// on every token. Drop the head mixer's gamma from the store and drive the
    /// same construction path `from_model` uses.
    #[test]
    fn from_model_rejects_a_nonresident_hc_weight() {
        if !cuda_present_or_skip("qwen4exp HC residency probe") {
            return;
        }
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("tiny_qwen4exp.gguf");
        write_qwen4exp_model_gguf(&path, 8, 1, 2);
        let loader = ModelLoader::load(&path).unwrap();
        let model = build_qwen4exp_model(&loader).unwrap();
        let gamma = model
            .hc_head()
            .norm
            .weight
            .name()
            .expect("fixture gamma is named")
            .to_string();

        let mut backend = CudaBackend::new().unwrap();
        backend.load_qwen4exp_weights(&model).unwrap();
        // The gamma is uploaded best-effort, so it must be present before the
        // removal proves anything.
        assert!(
            backend.gpu_weights.as_ref().unwrap().get(&gamma).is_some(),
            "fixture gamma must be resident before the negative case"
        );
        backend.gpu_weights.as_mut().unwrap().remove(&gamma);

        let err = match Qwen4ExpGpuInference::from_loaded_backend(backend, model, 1) {
            Ok(_) => panic!("a non-resident HC gamma must fail init, not build an engine"),
            Err(e) => e,
        };
        let msg = err.to_string();
        assert!(
            msg.contains("gamma") && msg.contains(&gamma),
            "init error should name the missing gamma, got: {msg}"
        );
    }

    /// The residency probe must reject an HC projection uploaded
    /// in a quant dtype `hc_matmul` has no kernel for. Presence alone would let
    /// the engine build and then error on every forward token, bypassing the
    /// degrade. Stage an MXFP4 entry under a required projection's name (the
    /// real upload would reject a non-block-aligned geometry, so insert
    /// directly into the store) and drive the same construction path.
    #[test]
    fn from_model_rejects_an_hc_weight_in_an_unsupported_quant_dtype() {
        if !cuda_present_or_skip("qwen4exp HC dtype probe") {
            return;
        }
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("tiny_qwen4exp.gguf");
        write_qwen4exp_model_gguf(&path, 8, 1, 2);
        let loader = ModelLoader::load(&path).unwrap();
        let model = build_qwen4exp_model(&loader).unwrap();
        let name = model
            .hc_head()
            .down
            .weight
            .name()
            .expect("fixture HC down is named")
            .to_string();

        let mut backend = CudaBackend::new().unwrap();
        backend.load_qwen4exp_weights(&model).unwrap();
        let store = backend.gpu_weights.as_mut().unwrap();
        assert!(
            store.get(&name).is_some(),
            "fixture HC down must be resident (f32) before the negative case"
        );
        store.remove(&name);
        let data = store
            .stream()
            .alloc_zeros::<u8>(16)
            .expect("allocate a placeholder quantized slice");
        store.insert_quantized_slice(&name, data, vec![16, 1], DType::MXFP4, 16);

        let err = match Qwen4ExpGpuInference::from_loaded_backend(backend, model, 1) {
            Ok(_) => panic!("an unsupported-dtype HC weight must fail init, not build"),
            Err(e) => e,
        };
        let msg = err.to_string();
        assert!(
            msg.contains("MXFP4") && msg.contains("hc_matmul") && msg.contains(&name),
            "init error should name the dtype and the offending weight, got: {msg}"
        );
    }

    /// The fused tier's wrapper must hand back the model's no-KV
    /// context. The default `Model::create_context` allocates the full generic
    /// `[num_layers, num_kv_heads, max_seq_len, key_length]` K+V cache (tens of
    /// GiB at the real config, once per request) that no fused engine reads.
    #[test]
    fn fused_wrapper_context_allocates_no_generic_kv_cache() {
        if !cuda_present_or_skip("qwen4exp fused no-KV context") {
            return;
        }
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("tiny_qwen4exp.gguf");
        write_qwen4exp_model_gguf(&path, 8, 1, 2);
        let loader = ModelLoader::load(&path).unwrap();
        let model = build_qwen4exp_model(&loader).unwrap();
        let config = model.config().clone();
        let engine = Qwen4ExpGpuInference::from_model(model, 1).expect("engine builds");
        let wrapper = crate::backend::GpuModelWrapper::new(
            engine,
            config,
            crate::model::Architecture::Qwen4Exp,
        );
        let ctx = wrapper.create_context(Arc::new(CpuBackend::new()));
        assert_eq!(
            ctx.kv_cache.memory_usage(),
            0,
            "the fused wrapper must not allocate the generic KV cache"
        );
    }

    /// `max_batch == 0` would size a zero-length arena and make every hook
    /// chunk overflow; it must be rejected at init (so the dispatch can degrade)
    /// rather than build an engine that cannot run a single token.
    #[test]
    fn from_model_rejects_zero_max_batch() {
        if !cuda_present_or_skip("qwen4exp max_batch guard") {
            return;
        }
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("tiny_qwen4exp.gguf");
        write_qwen4exp_model_gguf(&path, 8, 1, 2);
        let loader = ModelLoader::load(&path).unwrap();
        let model = build_qwen4exp_model(&loader).unwrap();
        let err = match Qwen4ExpGpuInference::from_model(model, 0) {
            Ok(_) => panic!("max_batch == 0 must be rejected at init"),
            Err(e) => e,
        };
        assert!(
            err.to_string().contains("max_batch must be nonzero"),
            "zero-cap error should say so, got: {err}"
        );
    }

    /// A cap above the model context is unreachable for the same reason a cap
    /// below it is: positions past `max_seq_len` have no RoPE table. Reject it
    /// at init.
    #[test]
    fn from_model_rejects_max_batch_above_context() {
        if !cuda_present_or_skip("qwen4exp max_batch guard") {
            return;
        }
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("tiny_qwen4exp.gguf");
        write_qwen4exp_model_gguf(&path, 8, 1, 2);
        let loader = ModelLoader::load(&path).unwrap();
        let model = build_qwen4exp_model(&loader).unwrap();
        let max_seq = model.config().max_seq_len;
        let err = match Qwen4ExpGpuInference::from_model(model, max_seq + 1) {
            Ok(_) => panic!("a cap above the model context must be rejected at init"),
            Err(e) => e,
        };
        assert!(
            err.to_string().contains("exceeds model context"),
            "over-cap error should name the bound, got: {err}"
        );
    }

    /// The init cap is a hard runtime guard, not documentation: a chunk wider
    /// than `max_t` must error through the hook instead of writing past the
    /// scratch arena.
    #[test]
    fn hook_rejects_a_chunk_larger_than_max_t() {
        if !cuda_present_or_skip("qwen4exp chunk cap") {
            return;
        }
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("tiny_qwen4exp.gguf");
        write_qwen4exp_model_gguf(&path, 8, 1, 2);
        let loader = ModelLoader::load(&path).unwrap();
        let model = build_qwen4exp_model(&loader).unwrap();
        let mut engine =
            Qwen4ExpGpuInference::from_model(model, 1).expect("engine builds with max_batch 1");
        let err = engine
            .run_hidden(&[1, 2])
            .expect_err("a 2-token chunk must exceed the max_batch=1 arena");
        assert!(
            err.to_string().contains("outside 1..=1"),
            "chunk-cap error should name the bound, got: {err}"
        );
    }

    /// Count the fixture's dense-attention, QSA and MoE layers; a test uses
    /// these to assert exactly which blocks ran on device.
    fn layer_counts(model: &Qwen4ExpModel) -> (usize, usize, usize) {
        let mut dense = 0usize;
        let mut qsa = 0usize;
        let mut moe = 0usize;
        for layer in model.layers() {
            match &layer.mixer {
                Qwen4ExpMixer::Attn(a) if a.indexer.is_none() => dense += 1,
                Qwen4ExpMixer::Attn(_) => qsa += 1,
                Qwen4ExpMixer::Gdn(_) => {}
            }
            if matches!(&layer.ffn, FfnLayer::Moe(_)) {
                moe += 1;
            }
        }
        (dense, qsa, moe)
    }

    /// A parity test alone cannot distinguish the device block from a silent
    /// host fallback, so pin it: on a dense (`ratio == 0`) fixture every
    /// attention and MoE layer runs on device, the device KV cache advances off
    /// zero, and disabling the MoE block stops its counter while the host
    /// fallback still matches CPU. (Dense attention has no disable path: the
    /// fused engine skips its host cache, so the device block owns it.)
    #[test]
    fn fused_engine_runs_attn_and_moe_on_device() {
        if !cuda_present_or_skip("qwen4exp device attn+moe") {
            return;
        }
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("tiny_qwen4exp_dense.gguf");
        // ratio 0 => dense attention (the real checkpoint's only kind).
        write_qwen4exp_model_gguf(&path, 8, 1, 0);
        let loader = ModelLoader::load(&path).unwrap();
        let model = build_qwen4exp_model(&loader).unwrap();
        let (dense, qsa, moe_layers) = layer_counts(&model);
        assert!(
            dense > 0,
            "the dense fixture must carry a dense-attention layer"
        );
        assert_eq!(qsa, 0, "ratio 0 must not build a QSA layer");
        assert!(moe_layers > 0, "the fixture must carry MoE layers");

        let mut engine = Qwen4ExpGpuInference::from_model(model, 1).expect("fused engine builds");
        assert!(!engine.moe.disabled);
        assert_eq!(engine.attn.calls, 0);
        assert_eq!(engine.moe.calls, 0);

        engine.prefill_token(7).unwrap();
        assert_eq!(
            engine.attn.calls, dense,
            "one token must run each of the {dense} dense attention layers on device"
        );
        assert_eq!(
            engine.moe.calls, moe_layers,
            "one token must run each of the {moe_layers} MoE layers on device"
        );

        // The device KV cache must have advanced off zero, proving the
        // stateful device block produced the output, not the host cache.
        let stream = Arc::clone(&engine.backend.stream);
        let attn_state = engine
            .attn
            .layers
            .iter()
            .flatten()
            .next()
            .expect("a dense attention layer state");
        let kv_head = attn_state.num_kv_heads * attn_state.head_dim;
        let k = stream
            .clone_dtoh(&attn_state.k_cache.slice(..kv_head))
            .unwrap();
        assert!(
            k.iter().any(|v| *v != 0.0),
            "device KV cache must have advanced off zero"
        );

        // Disable the MoE block: its counter must stop and the host
        // `moe_forward` fallback must still match CPU. Dense attention has no
        // disable path (the fused engine skips its host cache), so it stays on
        // device and runs once more after the reset.
        engine.reset();
        engine.moe.disabled = true;
        let attn_calls = engine.attn.calls;
        let moe_calls = engine.moe.calls;
        let fallback = engine.forward(7).unwrap();
        assert_eq!(
            engine.attn.calls,
            attn_calls + dense,
            "a reset forward must still run every dense attention layer on device"
        );
        assert_eq!(
            engine.moe.calls, moe_calls,
            "no device MoE block may run after disabling"
        );
        assert!(fallback.iter().all(|v| v.is_finite()));

        let cpu_loader = ModelLoader::load(&path).unwrap();
        let cpu_model = build_qwen4exp_model(&cpu_loader).unwrap();
        let mut cpu_ctx = cpu_model.create_context(Arc::new(CpuBackend::new()) as Arc<dyn Backend>);
        let cpu = cpu_model.forward(&[7], &mut cpu_ctx).unwrap();
        let cpu = cpu.as_f32().unwrap();
        let max_abs = fallback
            .iter()
            .zip(cpu)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_abs < 1e-3,
            "host-fallback forward must match the CPU reference, max abs {max_abs}"
        );
    }

    /// The fused engine must still match CPU end to end when the attention
    /// layers run on device (a dense fixture), since the existing parity test's
    /// QSA fixture leaves attention on the host.
    #[test]
    fn fused_engine_dense_attention_matches_cpu_forward() {
        if !cuda_present_or_skip("qwen4exp dense fused parity") {
            return;
        }
        let tokens = [1u32, 2, 3, 0, 2];
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("tiny_qwen4exp_dense.gguf");
        write_qwen4exp_model_gguf(&path, 8, 1, 0);

        let cpu_loader = ModelLoader::load(&path).unwrap();
        let cpu_model = build_qwen4exp_model(&cpu_loader).unwrap();
        let mut cpu_ctx = cpu_model.create_context(Arc::new(CpuBackend::new()) as Arc<dyn Backend>);
        let cpu_logits = cpu_model.forward(&tokens, &mut cpu_ctx).unwrap();
        let cpu_logits = cpu_logits.as_f32().unwrap().to_vec();

        let gpu_loader = ModelLoader::load(&path).unwrap();
        let gpu_model = build_qwen4exp_model(&gpu_loader).unwrap();
        let mut engine =
            Qwen4ExpGpuInference::from_model(gpu_model, 1).expect("fused engine builds");
        let last = tokens.len() - 1;
        for &t in &tokens[..last] {
            engine.prefill_token(t).unwrap();
        }
        let fused = engine.forward(tokens[last]).unwrap();

        assert_eq!(fused.len(), cpu_logits.len(), "logit shape parity");
        assert!(fused.iter().all(|v| v.is_finite()));
        let max_abs = fused
            .iter()
            .zip(cpu_logits.iter())
            .map(|(f, c)| (f - c).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_abs < 1e-3,
            "dense fused vs CPU logits must agree within 1e-3, max abs {max_abs}"
        );
        let argmax = |v: &[f32]| {
            let mut best = 0usize;
            for (i, &x) in v.iter().enumerate().skip(1) {
                if x > v[best] {
                    best = i;
                }
            }
            best
        };
        assert_eq!(
            argmax(&fused),
            argmax(&cpu_logits),
            "dense fused and CPU forwards must pick the same next token"
        );
    }

    /// A QSA/indexer layer has no device attention path (the real checkpoint
    /// has none): it must stay on the host, not silently run dense attention
    /// where the indexer would select a sparse cell set. MoE still runs on
    /// device.
    #[test]
    fn fused_engine_declines_qsa_layer_on_host() {
        if !cuda_present_or_skip("qwen4exp QSA decline") {
            return;
        }
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("tiny_qwen4exp_qsa.gguf");
        // ratio 2 => layer 3 carries the QSA indexer.
        write_qwen4exp_model_gguf(&path, 8, 1, 2);
        let loader = ModelLoader::load(&path).unwrap();
        let model = build_qwen4exp_model(&loader).unwrap();
        let (dense, qsa, moe_layers) = layer_counts(&model);
        assert_eq!(dense, 0, "ratio 2 must not build a dense attention layer");
        assert!(qsa > 0, "ratio 2 must build a QSA layer");

        let mut engine = Qwen4ExpGpuInference::from_model(model, 1).expect("fused engine builds");
        assert!(
            engine.attn.layers.iter().all(|s| s.is_none()),
            "a QSA layer must have no device attention state"
        );
        engine.prefill_token(7).unwrap();
        assert_eq!(
            engine.attn.calls, 0,
            "no device attention block for a QSA layer"
        );
        assert_eq!(
            engine.moe.calls, moe_layers,
            "MoE layers still run on device behind a QSA attention layer"
        );
    }

    /// The default fixture pins `rope_dims == head_dim` (so the leading and
    /// trailing RoPE sections coincide) and top-k 1, so the real checkpoint's
    /// partial leading RoPE and multi-expert accumulation are otherwise only
    /// exercised by the real run. This fixture sets `rope_dims = 2` of
    /// `head_dim = 4` and `expert_used = 2`, and drives the prompt through one
    /// `prefill_tokens` call so the `t > 1` hook is covered end to end against
    /// the CPU reference. (The device blocks still process a chunk's tokens one
    /// at a time; only the HC kernels carry the `T` axis.)
    #[test]
    fn fused_engine_partial_rope_topk_chunked_prefill_matches_cpu() {
        if !cuda_present_or_skip("qwen4exp partial-rope top-k parity") {
            return;
        }
        let tokens = [1u32, 2, 3, 0, 2];
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("tiny_qwen4exp_rope_topk.gguf");
        // ratio 0 => dense attention; rope_dims 2 of head_dim 4; top-2 experts.
        write_qwen4exp_model_gguf_rope_topk(&path, 8, 1, 0, 2, 2);

        let cpu_loader = ModelLoader::load(&path).unwrap();
        let cpu_model = build_qwen4exp_model(&cpu_loader).unwrap();
        assert_eq!(
            cpu_model.config().rope_config.n_dims,
            2,
            "fixture must use partial leading RoPE"
        );
        let mut cpu_ctx = cpu_model.create_context(Arc::new(CpuBackend::new()) as Arc<dyn Backend>);
        let cpu_logits = cpu_model.forward(&tokens, &mut cpu_ctx).unwrap();
        let cpu_logits = cpu_logits.as_f32().unwrap().to_vec();

        let gpu_loader = ModelLoader::load(&path).unwrap();
        let gpu_model = build_qwen4exp_model(&gpu_loader).unwrap();
        let (dense, _, moe_layers) = layer_counts(&gpu_model);
        assert!(dense > 0, "the fixture must carry a dense-attention layer");
        assert!(moe_layers > 0, "the fixture must carry MoE layers");
        let mut engine =
            Qwen4ExpGpuInference::from_model(gpu_model, 8).expect("fused engine builds");
        let last = tokens.len() - 1;

        engine.prefill_tokens(&tokens[..last]).unwrap();
        assert_eq!(engine.position(), last, "chunked prefill advances position");
        let fused = engine.forward(tokens[last]).unwrap();

        // Two invocations per block (one 4-token chunk + the final token), so
        // the counters pin the one-call-per-chunk path: a `prefill_token` loop
        // would give `dense * 5` / `moe_layers * 5` instead.
        assert_eq!(
            engine.attn.calls,
            dense * 2,
            "the 4-token chunk must reach each dense attention block once"
        );
        assert_eq!(
            engine.moe.calls,
            moe_layers * 2,
            "the 4-token chunk must reach each MoE block once (top-2 experts)"
        );

        assert_eq!(fused.len(), cpu_logits.len(), "logit shape parity");
        assert!(fused.iter().all(|v| v.is_finite()));
        let max_abs = fused
            .iter()
            .zip(cpu_logits.iter())
            .map(|(f, c)| (f - c).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_abs < 1e-3,
            "partial-rope top-k fused vs CPU must agree within 1e-3, max abs {max_abs}"
        );
        let argmax = |v: &[f32]| {
            let mut best = 0usize;
            for (i, &x) in v.iter().enumerate().skip(1) {
                if x > v[best] {
                    best = i;
                }
            }
            best
        };
        assert_eq!(
            argmax(&fused),
            argmax(&cpu_logits),
            "chunked partial-rope top-k must pick the CPU's next token"
        );
    }

    /// `prefill_tokens` splits a
    /// prompt at `max_t`, and the only state carrying across a chunk boundary is
    /// `ctx.position` advancing inside each `run_hidden`. Every other test uses
    /// a prompt shorter than the batch cap, so a seam regression (a per-chunk
    /// state reset, or a reused `base_pos`) would not show. This drives a
    /// 7-token prompt through a 3-token arena (two full chunks plus the final
    /// token via `forward`) and compares the final logits to a single-pass CPU
    /// forward.
    #[test]
    fn fused_engine_multi_chunk_prefill_state_continues_across_chunks() {
        if !cuda_present_or_skip("qwen4exp multi-chunk prefill") {
            return;
        }
        // 7 tokens with a 3-token cap: chunks [1,2,3], [0,2,1], final 3. Two
        // chunk boundaries, each of which must continue the position and state.
        let tokens = [1u32, 2, 3, 0, 2, 1, 3];
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("tiny_qwen4exp_multichunk.gguf");
        write_qwen4exp_model_gguf_rope_topk(&path, 8, 1, 0, 2, 2);

        let cpu_loader = ModelLoader::load(&path).unwrap();
        let cpu_model = build_qwen4exp_model(&cpu_loader).unwrap();
        let mut cpu_ctx = cpu_model.create_context(Arc::new(CpuBackend::new()) as Arc<dyn Backend>);
        // Single pass over the whole prompt: the reference the chunked device
        // path must reproduce.
        let cpu_logits = cpu_model.forward(&tokens, &mut cpu_ctx).unwrap();
        let cpu_logits = cpu_logits.as_f32().unwrap().to_vec();

        let gpu_loader = ModelLoader::load(&path).unwrap();
        let gpu_model = build_qwen4exp_model(&gpu_loader).unwrap();
        let (dense, _, moe_layers) = layer_counts(&gpu_model);
        // `max_batch = 3` < prompt length 7 forces `prefill_tokens` to chunk.
        let mut engine =
            Qwen4ExpGpuInference::from_model(gpu_model, 3).expect("fused engine builds");
        let last = tokens.len() - 1;
        engine.prefill_tokens(&tokens[..last]).unwrap();
        assert_eq!(
            engine.position(),
            last,
            "prefill must advance the position across every chunk"
        );
        let fused = engine.forward(tokens[last]).unwrap();

        // Two 3-token chunks plus the final single-token forward => 3 calls per
        // device block. A seam that restarted or dropped a chunk would not match
        // this, and the logits below would drift from the single-pass CPU run.
        assert_eq!(
            engine.attn.calls,
            dense * 3,
            "a 7-token prompt through a 3-token arena must reach each dense block 3 times"
        );
        assert_eq!(
            engine.moe.calls,
            moe_layers * 3,
            "a 7-token prompt through a 3-token arena must reach each MoE block 3 times"
        );

        assert_eq!(fused.len(), cpu_logits.len(), "logit shape parity");
        assert!(fused.iter().all(|v| v.is_finite()));
        let max_abs = fused
            .iter()
            .zip(cpu_logits.iter())
            .map(|(f, c)| (f - c).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_abs < 1e-3,
            "chunked prefill must match the single-pass CPU forward within 1e-3, max abs {max_abs}"
        );
        let argmax = |v: &[f32]| {
            let mut best = 0usize;
            for (i, &x) in v.iter().enumerate().skip(1) {
                if x > v[best] {
                    best = i;
                }
            }
            best
        };
        assert_eq!(
            argmax(&fused),
            argmax(&cpu_logits),
            "chunked prefill must pick the CPU's next token"
        );
    }

    /// A device-owned dense attention layer must not allocate a
    /// host K/V cache (the device block never falls back to it); a QSA/indexer
    /// layer is host-only and must keep its cache. On the real config the
    /// skipped half is ~12 GiB.
    #[test]
    fn fused_engine_skips_host_kv_for_device_owned_attention() {
        if !cuda_present_or_skip("qwen4exp host KV skip") {
            return;
        }
        let dir = tempfile::TempDir::new().unwrap();

        // Dense fixture: every attention layer is device-owned.
        let dense_path = dir.path().join("tiny_dense.gguf");
        write_qwen4exp_model_gguf(&dense_path, 8, 1, 0);
        let loader = ModelLoader::load(&dense_path).unwrap();
        let model = build_qwen4exp_model(&loader).unwrap();
        let mut engine = Qwen4ExpGpuInference::from_model(model, 1).expect("fused engine builds");
        engine.forward(1).unwrap();
        let state = engine
            .ctx
            .qwen4exp_state
            .as_ref()
            .expect("state is built on the first forward");
        let mut dense_checked = 0;
        for (i, layer) in engine.model.layers().iter().enumerate() {
            if matches!(&layer.mixer, Qwen4ExpMixer::Attn(_)) {
                assert!(
                    engine.attn.layers[i].is_some(),
                    "dense layer {i} must be device-owned"
                );
                assert!(
                    state.caches[i].is_none(),
                    "device-owned layer {i} must skip the host KV cache"
                );
                dense_checked += 1;
            }
        }
        assert!(
            dense_checked > 0,
            "the dense fixture needs an attention layer"
        );

        // QSA fixture: the indexer layer stays host-only and keeps its cache.
        let qsa_path = dir.path().join("tiny_qsa.gguf");
        write_qwen4exp_model_gguf(&qsa_path, 8, 1, 2);
        let loader = ModelLoader::load(&qsa_path).unwrap();
        let model = build_qwen4exp_model(&loader).unwrap();
        let mut engine = Qwen4ExpGpuInference::from_model(model, 1).expect("fused engine builds");
        engine.forward(1).unwrap();
        let state = engine
            .ctx
            .qwen4exp_state
            .as_ref()
            .expect("state is built on the first forward");
        let mut qsa_checked = 0;
        for (i, layer) in engine.model.layers().iter().enumerate() {
            if matches!(&layer.mixer, Qwen4ExpMixer::Attn(_)) {
                assert!(
                    engine.attn.layers[i].is_none(),
                    "QSA layer {i} must not be device-owned"
                );
                assert!(
                    state.caches[i].is_some(),
                    "QSA layer {i} must keep its host KV cache"
                );
                qsa_checked += 1;
            }
        }
        assert!(qsa_checked > 0, "the QSA fixture needs an attention layer");
    }
}
