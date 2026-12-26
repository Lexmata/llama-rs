//! CUDA GPU backend for tensor operations
//!
//! This module provides a CUDA-based GPU implementation of the Backend trait
//! for NVIDIA GPUs.
//!
//! # Features
//! - High-performance matrix operations via cuBLAS
//! - Custom CUDA kernels for quantized operations
//! - Efficient memory management
//!
//! # Requirements
//! - NVIDIA GPU with compute capability 6.0+
//! - CUDA Toolkit 11.0+
//! - Build with `--features cuda`

/// Launch a CUDA kernel on a stream using cudarc 0.19's `launch_builder` API.
///
/// Every argument is passed by reference: device buffers as `&buf` / `&mut buf`
/// and scalars as `&(expr)`. Each argument is bound to a `let` first so that any
/// temporaries (e.g. `&(n as i32)`) live for the whole launch — cudarc's
/// `LaunchArgs::arg` borrows each argument until `launch` runs. Expands to an
/// `unsafe { ... }` launch and yields `Result<(), DriverError>` so callers can
/// `.map_err(...)` as before.
#[cfg(feature = "cuda")]
#[macro_export]
macro_rules! launch_kernel {
    // Entry point: start building, then recurse to bind + push each argument.
    ($stream:expr, $func:expr, $cfg:expr, $($arg:expr),* $(,)?) => {{
        use cudarc::driver::PushKernelArg;
        let stream = &$stream;
        let mut b = stream.launch_builder(&$func);
        $crate::launch_kernel!(@push b, $cfg, $($arg,)*)
    }};
    // Recurse: bind one argument to a `let` (extending temporary lifetimes),
    // push it, then process the rest within the same scope.
    (@push $b:ident, $cfg:expr, $arg:expr, $($rest:expr,)*) => {{
        let arg = $arg;
        $b.arg(arg);
        $crate::launch_kernel!(@push $b, $cfg, $($rest,)*)
    }};
    // Base case: no more arguments — launch. The config is bound outside the
    // unsafe block so caller expressions never expand inside it.
    (@push $b:ident, $cfg:expr,) => {{
        let cfg = $cfg;
        unsafe { $b.launch(cfg) }.map(|_| ())
    }};
}

#[cfg(feature = "cuda")]
pub mod deepseek_gpu;
#[cfg(feature = "cuda")]
pub mod dequant_weights;
#[cfg(feature = "cuda")]
pub mod gpu_only;
/// Raw CUDA kernel handles. `pub` only so integration tests
/// (`tests/glm_dsa_gpu.rs`) can launch individual kernels against CPU
/// references without a device-side test harness inside the crate;
/// `#[doc(hidden)]` keeps it out of the published API surface, since the
/// launch contracts (grid geometry, buffer sizes, `int` argument widths) are
/// internal and unstable.
#[cfg(feature = "cuda")]
#[doc(hidden)]
pub mod kernels;
#[cfg(feature = "cuda")]
mod memory;
/// Fused Qwen3.8-Flash-Next engine. `Engine::select_qwen4exp_model` tries it
/// first under `--gpu`, before the per-op CUDA path and CPU.
#[cfg(feature = "cuda")]
pub(crate) mod qwen4exp_gpu;
/// Fused DeepSeek-V4.1-Flash engine. Separate from [`v4_gpu`] because the
/// V4 engine's per-layer state layout is keyed to V4's ratio vocabulary
/// `{0, 4, 128}`; V4.1's is `{0, 1, 2}` (see the module docs).
#[cfg(feature = "cuda")]
pub(crate) mod v41_gpu;
/// Host-side V4.1 MoE routing helpers for the fused CUDA forward path
/// (CAI-65). Kept separate from [`v41_gpu`] so the routing contract is
/// pinned next to the GPU code without touching the fused engine module.
#[cfg(feature = "cuda")]
pub(crate) mod v41_moe;
#[cfg(feature = "cuda")]
pub mod v4_gpu;
#[cfg(feature = "cuda")]
pub(crate) mod vram_uploader;

use crate::backend::{Backend, BackendError, BackendResult};
use crate::tensor::{DType, Tensor};

#[cfg(feature = "cuda")]
use cudarc::driver::{CudaContext, CudaSlice, CudaStream, LaunchConfig};
#[cfg(feature = "cuda")]
use std::sync::Arc;

#[cfg(feature = "cuda")]
use kernels::CudaKernels;

/// CUDA backend configuration
#[derive(Debug, Clone)]
pub struct CudaConfig {
    /// Device index to use (0 = first GPU)
    pub device_index: usize,
    /// Whether to use TensorCores (if available)
    pub use_tensor_cores: bool,
}

impl Default for CudaConfig {
    fn default() -> Self {
        Self {
            device_index: 0,
            use_tensor_cores: true,
        }
    }
}

/// CUDA GPU backend
#[cfg(feature = "cuda")]
pub struct CudaBackend {
    #[allow(dead_code)]
    ctx: Arc<CudaContext>,
    stream: Arc<CudaStream>,
    kernels: CudaKernels,
    config: CudaConfig,
    // CPU backend for fallback operations that aren't yet GPU-accelerated
    cpu_backend: crate::backend::cpu::CpuBackend,
    // Optional: dequantized weights stored on GPU for fast inference
    gpu_weights: Option<dequant_weights::GpuWeightStore>,
    // Debug counters
    #[cfg(feature = "cuda")]
    gpu_hits: std::sync::atomic::AtomicUsize,
    #[cfg(feature = "cuda")]
    cpu_fallbacks: std::sync::atomic::AtomicUsize,
}

#[cfg(not(feature = "cuda"))]
pub struct CudaBackend {
    config: CudaConfig,
}

/// Run CUDA setup code, turning a panic into an error.
///
/// cudarc loads the CUDA driver (`libcuda`) and the runtime compiler
/// (`libnvrtc`) on first use, and panics when either is missing: for example
/// on a machine without the NVIDIA driver, or under WSL, which provides the
/// driver but not NVRTC. Catching the panic lets callers fall back to another
/// backend instead of taking the process down. The panic message is still
/// printed by the panic hook.
#[cfg(feature = "cuda")]
pub fn catch_cuda_panic<T>(setup: impl FnOnce() -> T) -> Result<T, String> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(setup)).map_err(|panic| {
        let message = panic
            .downcast_ref::<String>()
            .map(String::as_str)
            .or_else(|| panic.downcast_ref::<&str>().copied())
            .unwrap_or("unknown panic");
        format!("CUDA setup panicked: {message}")
    })
}

/// Open CUDA device `index`, without panicking when the driver is missing.
#[cfg(feature = "cuda")]
pub fn open_context(index: usize) -> Result<Arc<CudaContext>, String> {
    catch_cuda_panic(|| CudaContext::new(index))?.map_err(|e| e.to_string())
}

impl CudaBackend {
    /// Create a new CUDA backend with default configuration
    pub fn new() -> Result<Self, BackendError> {
        Self::with_config(CudaConfig::default())
    }

    /// Create a CUDA backend with custom configuration
    #[cfg(feature = "cuda")]
    pub fn with_config(config: CudaConfig) -> Result<Self, BackendError> {
        let ctx = open_context(config.device_index)
            .map_err(|e| BackendError::InitializationFailed(format!("CUDA init failed: {}", e)))?;
        let stream = ctx.default_stream();

        // Compiling the kernels loads NVRTC, which panics when it is missing.
        let kernels = catch_cuda_panic(|| CudaKernels::new(Arc::clone(&ctx)))
            .map_err(BackendError::InitializationFailed)??;

        Ok(Self {
            ctx,
            stream,
            kernels,
            config,
            cpu_backend: crate::backend::cpu::CpuBackend::new(),
            gpu_weights: None,
            gpu_hits: std::sync::atomic::AtomicUsize::new(0),
            cpu_fallbacks: std::sync::atomic::AtomicUsize::new(0),
        })
    }

    #[cfg(not(feature = "cuda"))]
    pub fn with_config(_config: CudaConfig) -> Result<Self, BackendError> {
        Err(BackendError::NotAvailable(
            "CUDA support not compiled. Build with --features cuda".to_string(),
        ))
    }

    /// Get device name
    #[cfg(feature = "cuda")]
    pub fn device_name(&self) -> String {
        format!("CUDA Device {}", self.config.device_index)
    }

    /// Free and total device memory in bytes, from a single driver query, or
    /// `None` if the driver could not report it (any `mem_get_info` error).
    ///
    /// `None` rather than `(0, 0)` on purpose: a failed probe and a genuinely
    /// empty device are different facts, and callers that conflate them
    /// mis-report hardware. [`Self::total_memory`] and [`Self::free_memory`]
    /// keep flattening to 0 for convenience, so reach for those only where the
    /// distinction genuinely does not matter.
    ///
    /// Prefer this over calling [`Self::free_memory`] and
    /// [`Self::total_memory`] in sequence: those issue independent queries, so
    /// the pair can be torn and yield a `free` larger than `total`.
    pub fn mem_info(&self) -> Option<(usize, usize)> {
        match self.ctx.mem_get_info() {
            Ok((free, total)) => Some((free, total)),
            Err(e) => {
                tracing::warn!(
                    device_index = self.config.device_index,
                    error = %e,
                    "cuMemGetInfo failed; VRAM for this device is unknown"
                );
                None
            }
        }
    }

    /// Total device memory in bytes, or 0 if the driver cannot report it (any
    /// `mem_get_info` error, logged by [`Self::mem_info`]).
    ///
    /// Cannot distinguish an unreadable device from an empty one; use
    /// [`Self::mem_info`] when that matters.
    pub fn total_memory(&self) -> usize {
        self.mem_info().map_or(0, |(_free, total)| total)
    }

    /// Currently free device memory in bytes, or 0 if the driver cannot report
    /// it (any `mem_get_info` error, logged by [`Self::mem_info`]).
    ///
    /// Cannot distinguish an unreadable device from an empty one; use
    /// [`Self::mem_info`] when that matters.
    pub fn free_memory(&self) -> usize {
        self.mem_info().map_or(0, |(free, _total)| free)
    }

    #[cfg(not(feature = "cuda"))]
    pub fn device_name(&self) -> String {
        "CUDA disabled".to_string()
    }

    /// Load dequantized model weights onto GPU for accelerated inference
    #[cfg(feature = "cuda")]
    pub fn load_model_weights(
        &mut self,
        model: &crate::model::LlamaModel,
    ) -> Result<(), BackendError> {
        let store = dequant_weights::upload_model_weights(
            Arc::clone(&self.stream),
            model.layers(),
            model.token_embedding(),
            model.output(),
            model.norm(),
        )?;
        self.gpu_weights = Some(store);
        Ok(())
    }

    /// Upload a DeepSeek model's matmul weights for named-dispatch GPU
    /// acceleration (the model itself stays CPU-orchestrated).
    #[cfg(feature = "cuda")]
    pub fn load_deepseek_weights(
        &mut self,
        model: &crate::model::deepseek::DeepSeekModel,
    ) -> Result<(), BackendError> {
        let store = dequant_weights::upload_deepseek_weights(Arc::clone(&self.stream), model)?;
        self.gpu_weights = Some(store);
        Ok(())
    }

    /// Upload a DeepSeek-V4 model's matmul weights: Q8 dense projections
    /// and (resident) MXFP4 experts through their kernels, everything else
    /// host-side. The model stays CPU-orchestrated; there is no fused V4
    /// engine yet, so this is the per-op CUDA path (activation-sized
    /// transfers, GPU matmuls).
    #[cfg(feature = "cuda")]
    pub fn load_v4_weights(
        &mut self,
        model: &crate::model::deepseek_v4::DeepSeekV4Model,
    ) -> Result<(), BackendError> {
        let store = dequant_weights::upload_deepseek_v4_weights(Arc::clone(&self.stream), model)?;
        self.gpu_weights = Some(store);
        Ok(())
    }

    /// Upload a DeepSeek-V4.1 model's matmul weights for the dispatched
    /// fused engine (CAI-65): dense attention projections, the router, the
    /// shared expert, and the head become GPU-resident, so the forward's
    /// `vec_mat`/`vec_mat_q` calls hit the GPU kernels instead of the CPU
    /// fallback. The model stays CPU-orchestrated (activation-sized
    /// transfers only). Routed experts are not pre-uploaded (see
    /// `upload_deepseek_v41_weights`).
    #[cfg(feature = "cuda")]
    pub fn load_v41_weights(
        &mut self,
        model: &crate::model::deepseek_v41::DeepSeekV41Model,
    ) -> Result<(), BackendError> {
        let store = dequant_weights::upload_deepseek_v41_weights(Arc::clone(&self.stream), model)?;
        self.gpu_weights = Some(store);
        Ok(())
    }

    /// Upload a Qwen3.8-Flash-Next (`qwen4exp`) model's matmul weights for the
    /// per-op CUDA path. The model stays CPU-orchestrated (activation-sized
    /// transfers); the forward's `vec_mat`/`vec_mat_q` calls hit the GPU
    /// kernels by tensor name. Unlike V4.1, routed experts are uploaded
    /// per-expert (qwen4exp has no fused/streamed expert path) — see
    /// `upload_qwen4exp_weights`.
    #[cfg(feature = "cuda")]
    pub fn load_qwen4exp_weights(
        &mut self,
        model: &crate::model::qwen4exp::Qwen4ExpModel,
    ) -> Result<(), BackendError> {
        let store = dequant_weights::upload_qwen4exp_weights(Arc::clone(&self.stream), model)?;
        self.gpu_weights = Some(store);
        Ok(())
    }

    /// Upload one layer range's `qwen4exp` matmul weights for a pipeline
    /// shard's per-op CUDA path. A shard owns only its range (`local_load`) and
    /// never the head, which the coordinator holds, so this is the range-aware
    /// counterpart of [`Self::load_qwen4exp_weights`]: it uploads only the
    /// layers it is handed, not all 48.
    #[cfg(feature = "cuda")]
    pub fn load_qwen4exp_layer_weights(
        &mut self,
        layers: &[crate::model::qwen4exp::Qwen4ExpLayer],
    ) -> Result<(), BackendError> {
        let store =
            dequant_weights::upload_qwen4exp_layer_weights(Arc::clone(&self.stream), layers)?;
        self.gpu_weights = Some(store);
        Ok(())
    }

    /// Check if GPU weights are loaded
    #[cfg(feature = "cuda")]
    pub fn has_gpu_weights(&self) -> bool {
        self.gpu_weights.is_some()
    }

    /// Whether a weight with `name` is resident in the loaded GPU store
    /// (either the f32 or the quantized table). Used by upload tests to prove
    /// every name the forward will dispatch actually resolved.
    #[cfg(feature = "cuda")]
    pub fn has_gpu_weight(&self, name: &str) -> bool {
        self.gpu_weights.as_ref().is_some_and(|w| w.contains(name))
    }

    /// The dtype the loaded GPU store holds `name` at, or `None` if the name
    /// is not resident.
    ///
    /// This is the *uploaded store entry's* dtype, not the source tensor's:
    /// a weight the store holds as f32 reports [`DType::F32`] even when the
    /// GGUF tensor was quantized and dequantized on the host before upload,
    /// while one held in its compressed block format reports that block dtype.
    /// It lets a test prove the arm exercised the quantized store and its
    /// `vec_mat_q*` kernels rather than a silent dequantize-to-f32 fallback --
    /// which [`Self::has_gpu_weight`] cannot, since it is true either way.
    #[cfg(feature = "cuda")]
    pub fn gpu_weight_dtype(&self, name: &str) -> Option<crate::tensor::DType> {
        self.gpu_weights.as_ref().and_then(|w| w.weight_dtype(name))
    }

    /// Get VRAM usage of loaded weights
    #[cfg(feature = "cuda")]
    pub fn gpu_weight_vram(&self) -> usize {
        self.gpu_weights
            .as_ref()
            .map(|w| w.vram_usage())
            .unwrap_or(0)
    }

    /// Get GPU hit/miss statistics.
    ///
    /// Each counter is incremented once per dispatched op: `gpu_hits` for ops
    /// that executed on the GPU, `cpu_fallbacks` for ops delegated to the CPU
    /// backend. This is an op-level GPU-vs-CPU dispatch split, not a
    /// weight-level count.
    #[cfg(feature = "cuda")]
    pub fn stats(&self) -> (usize, usize) {
        (
            self.gpu_hits.load(std::sync::atomic::Ordering::Relaxed),
            self.cpu_fallbacks
                .load(std::sync::atomic::Ordering::Relaxed),
        )
    }

    /// Record that an op executed on the GPU. Called once per GPU-executed op
    /// so `gpu_stats()` reflects the real GPU-vs-CPU split (Step 1.6).
    #[cfg(feature = "cuda")]
    #[inline]
    fn record_gpu_hit(&self) {
        self.gpu_hits
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }

    /// Record that an op fell back to the CPU backend. Called once per CPU
    /// fallback so `gpu_stats()` surfaces how often the GPU path was missed
    /// (the Tier 2 targets to drive to zero).
    #[cfg(feature = "cuda")]
    #[inline]
    fn record_cpu_fallback(&self) {
        self.cpu_fallbacks
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }

    /// Allocate GPU memory and copy data
    #[cfg(feature = "cuda")]
    fn to_device(&self, data: &[f32]) -> Result<CudaSlice<f32>, BackendError> {
        self.stream
            .clone_htod(data)
            .map_err(|e| BackendError::AllocationFailed(format!("GPU copy failed: {}", e)))
    }

    /// Copy data back from GPU
    #[cfg(feature = "cuda")]
    fn device_to_host(&self, slice: &CudaSlice<f32>) -> Result<Vec<f32>, BackendError> {
        self.stream
            .clone_dtoh(slice)
            .map_err(|e| BackendError::OperationFailed(format!("GPU read failed: {}", e)))
    }

    /// Allocate GPU buffer
    #[cfg(feature = "cuda")]
    fn alloc_gpu(&self, size: usize) -> Result<CudaSlice<f32>, BackendError> {
        self.stream
            .alloc_zeros::<f32>(size)
            .map_err(|e| BackendError::AllocationFailed(format!("{}", e)))
    }
}

impl Default for CudaBackend {
    fn default() -> Self {
        Self::new().unwrap_or_else(|_| {
            #[cfg(feature = "cuda")]
            panic!("Failed to create CUDA backend");
            #[cfg(not(feature = "cuda"))]
            Self {
                config: CudaConfig::default(),
            }
        })
    }
}

/// Helper function to create a 1D launch configuration
#[cfg(feature = "cuda")]
pub(crate) fn launch_config_1d(n: usize, block_size: usize) -> LaunchConfig {
    let grid_size = n.div_ceil(block_size);
    LaunchConfig {
        grid_dim: (grid_size as u32, 1, 1),
        block_dim: (block_size as u32, 1, 1),
        shared_mem_bytes: 0,
    }
}

#[cfg(feature = "cuda")]
impl Backend for CudaBackend {
    fn name(&self) -> &str {
        "cuda"
    }

    fn gpu_stats(&self) -> Option<(usize, usize)> {
        Some(self.stats())
    }

    fn is_available(&self) -> bool {
        true
    }

    fn alloc(&self, shape: &[usize], dtype: DType) -> BackendResult<Tensor> {
        Ok(Tensor::zeros(shape.to_vec(), dtype))
    }

    fn copy_to(&self, tensor: &Tensor) -> BackendResult<Tensor> {
        Ok(tensor.clone())
    }

    fn add(&self, a: &Tensor, b: &Tensor, out: &mut Tensor) -> BackendResult<()> {
        let a_data = a.as_f32()?;
        let b_data = b.as_f32()?;
        let out_data = out.as_f32_mut()?;
        let n = a_data.len();

        // Upload to GPU
        let a_gpu = self.to_device(a_data)?;
        let b_gpu = self.to_device(b_data)?;
        let mut out_gpu = self.alloc_gpu(n)?;

        // Launch kernel
        let config = launch_config_1d(n, 256);
        crate::launch_kernel!(
            self.stream,
            self.kernels.add_f32,
            config,
            &a_gpu,
            &b_gpu,
            &mut out_gpu,
            &(n as i32)
        )
        .map_err(|e| BackendError::OperationFailed(format!("add kernel failed: {}", e)))?;

        // Copy back
        let result = self.device_to_host(&out_gpu)?;
        out_data.copy_from_slice(&result);

        Ok(())
    }

    fn mul(&self, a: &Tensor, b: &Tensor, out: &mut Tensor) -> BackendResult<()> {
        let a_data = a.as_f32()?;
        let b_data = b.as_f32()?;
        let out_data = out.as_f32_mut()?;
        let n = a_data.len();

        let a_gpu = self.to_device(a_data)?;
        let b_gpu = self.to_device(b_data)?;
        let mut out_gpu = self.alloc_gpu(n)?;

        let config = launch_config_1d(n, 256);
        crate::launch_kernel!(
            self.stream,
            self.kernels.mul_f32,
            config,
            &a_gpu,
            &b_gpu,
            &mut out_gpu,
            &(n as i32)
        )
        .map_err(|e| BackendError::OperationFailed(format!("mul kernel failed: {}", e)))?;

        let result = self.device_to_host(&out_gpu)?;
        out_data.copy_from_slice(&result);

        Ok(())
    }

    fn scale(&self, a: &Tensor, scalar: f32, out: &mut Tensor) -> BackendResult<()> {
        let a_data = a.as_f32()?;
        let out_data = out.as_f32_mut()?;
        let n = a_data.len();

        let a_gpu = self.to_device(a_data)?;
        let mut out_gpu = self.alloc_gpu(n)?;

        let config = launch_config_1d(n, 256);
        crate::launch_kernel!(
            self.stream,
            self.kernels.scale_f32,
            config,
            &a_gpu,
            &scalar,
            &mut out_gpu,
            &(n as i32)
        )
        .map_err(|e| BackendError::OperationFailed(format!("scale kernel failed: {}", e)))?;

        let result = self.device_to_host(&out_gpu)?;
        out_data.copy_from_slice(&result);

        Ok(())
    }

    fn silu(&self, x: &Tensor, out: &mut Tensor) -> BackendResult<()> {
        let x_data = x.as_f32()?;
        let out_data = out.as_f32_mut()?;
        let n = x_data.len();

        let x_gpu = self.to_device(x_data)?;
        let mut out_gpu = self.alloc_gpu(n)?;

        let config = launch_config_1d(n, 256);
        crate::launch_kernel!(
            self.stream,
            self.kernels.silu_f32,
            config,
            &x_gpu,
            &mut out_gpu,
            &(n as i32)
        )
        .map_err(|e| BackendError::OperationFailed(format!("silu kernel failed: {}", e)))?;

        let result = self.device_to_host(&out_gpu)?;
        out_data.copy_from_slice(&result);

        Ok(())
    }

    fn gelu(&self, x: &Tensor, out: &mut Tensor) -> BackendResult<()> {
        let x_data = x.as_f32()?;
        let out_data = out.as_f32_mut()?;
        let n = x_data.len();

        let x_gpu = self.to_device(x_data)?;
        let mut out_gpu = self.alloc_gpu(n)?;

        let config = launch_config_1d(n, 256);
        crate::launch_kernel!(
            self.stream,
            self.kernels.gelu_f32,
            config,
            &x_gpu,
            &mut out_gpu,
            &(n as i32)
        )
        .map_err(|e| BackendError::OperationFailed(format!("gelu kernel failed: {}", e)))?;

        let result = self.device_to_host(&out_gpu)?;
        out_data.copy_from_slice(&result);

        Ok(())
    }

    fn softmax(&self, x: &Tensor, out: &mut Tensor) -> BackendResult<()> {
        let x_data = x.as_f32()?;
        let out_data = out.as_f32_mut()?;
        let n = x_data.len();

        let x_gpu = self.to_device(x_data)?;
        let mut out_gpu = self.alloc_gpu(n)?;

        // Fused single-kernel softmax — no CPU round-trips.
        // One block with up to 1024 threads processes the full vector.
        // Shared memory: block_size floats for max + block_size floats for sum.
        let block_size = 1024.min(n.next_power_of_two());
        let config = LaunchConfig {
            grid_dim: (1, 1, 1),
            block_dim: (block_size as u32, 1, 1),
            shared_mem_bytes: (block_size * 4 * 2) as u32,
        };

        crate::launch_kernel!(
            self.stream,
            self.kernels.softmax_fused,
            config,
            &x_gpu,
            &mut out_gpu,
            &(n as i32)
        )
        .map_err(|e| {
            BackendError::OperationFailed(format!("softmax_fused kernel failed: {}", e))
        })?;

        let result = self.device_to_host(&out_gpu)?;
        out_data.copy_from_slice(&result);

        Ok(())
    }

    fn rms_norm(
        &self,
        x: &Tensor,
        weight: &Tensor,
        eps: f32,
        out: &mut Tensor,
    ) -> BackendResult<()> {
        let x_data = x.as_f32()?;
        let w_data = weight.as_f32()?;
        let out_data = out.as_f32_mut()?;
        let n = x_data.len();

        let x_gpu = self.to_device(x_data)?;
        let w_gpu = self.to_device(w_data)?;
        let mut out_gpu = self.alloc_gpu(n)?;

        // Fused single-kernel RMS norm — no CPU round-trip.
        // One block with up to 1024 threads processes the full vector.
        let block_size = 1024.min(n.next_power_of_two());
        let config = LaunchConfig {
            grid_dim: (1, 1, 1),
            block_dim: (block_size as u32, 1, 1),
            shared_mem_bytes: (block_size * 4) as u32,
        };

        crate::launch_kernel!(
            self.stream,
            self.kernels.rms_norm_fused,
            config,
            &x_gpu,
            &w_gpu,
            &mut out_gpu,
            &eps,
            &(n as i32)
        )
        .map_err(|e| {
            BackendError::OperationFailed(format!("rms_norm_fused kernel failed: {}", e))
        })?;

        let result = self.device_to_host(&out_gpu)?;
        out_data.copy_from_slice(&result);

        Ok(())
    }

    fn matmul(&self, a: &Tensor, b: &Tensor, out: &mut Tensor) -> BackendResult<()> {
        // Fall back to CPU for matmul until cuBLAS is properly integrated
        self.cpu_backend.matmul(a, b, out)
    }

    fn matvec(&self, a: &Tensor, b: &Tensor, out: &mut Tensor) -> BackendResult<()> {
        self.cpu_backend.matvec(a, b, out)
    }

    fn vec_mat(&self, a: &Tensor, b: &Tensor, out: &mut Tensor) -> BackendResult<()> {
        // Check if we have pre-uploaded GPU weights for this tensor
        if let Some(ref gpu_weights) = self.gpu_weights
            && let Some(weight_name) = b.name()
            && let Some(gpu_weight) = gpu_weights.get(weight_name)
        {
            // GPU-accelerated path: weight is already on GPU
            let a_data = a.as_f32()?;
            let out_data = out.as_f32_mut()?;

            let k = gpu_weight.shape[0];
            let n_out = gpu_weight.shape[1];

            let a_gpu = self.to_device(a_data)?;
            let mut out_gpu = self.alloc_gpu(n_out)?;

            let config = launch_config_1d(n_out, 256);
            crate::launch_kernel!(
                self.stream,
                self.kernels.vec_mat_f32,
                config,
                &a_gpu,
                &gpu_weight.data,
                &mut out_gpu,
                &(k as i32),
                &(n_out as i32)
            )
            .map_err(|e| BackendError::OperationFailed(format!("vec_mat kernel failed: {}", e)))?;

            let result = self.device_to_host(&out_gpu)?;
            out_data.copy_from_slice(&result);

            return Ok(());
        }

        // Standard path: upload weight from CPU each time
        let a_data = a.as_f32()?;
        let b_data = b.as_f32()?;
        let out_data = out.as_f32_mut()?;

        let k = b.shape()[0];
        let n_out = b.shape()[1];

        let a_gpu = self.to_device(a_data)?;
        let b_gpu = self.to_device(b_data)?;
        let mut out_gpu = self.alloc_gpu(n_out)?;

        // Use our custom kernel for vec_mat
        let config = launch_config_1d(n_out, 256);
        crate::launch_kernel!(
            self.stream,
            self.kernels.vec_mat_f32,
            config,
            &a_gpu,
            &b_gpu,
            &mut out_gpu,
            &(k as i32),
            &(n_out as i32)
        )
        .map_err(|e| BackendError::OperationFailed(format!("vec_mat kernel failed: {}", e)))?;

        let result = self.device_to_host(&out_gpu)?;
        out_data.copy_from_slice(&result);

        Ok(())
    }

    fn dequantize(&self, src: &Tensor, out: &mut Tensor) -> BackendResult<()> {
        self.cpu_backend.dequantize(src, out)
    }

    fn matvec_q(&self, a: &Tensor, b: &Tensor, out: &mut Tensor) -> BackendResult<()> {
        self.cpu_backend.matvec_q(a, b, out)
    }

    fn vec_mat_q(&self, a: &Tensor, b: &Tensor, out: &mut Tensor) -> BackendResult<()> {
        if let Some(ref gpu_weights) = self.gpu_weights
            && let Some(weight_name) = b.name()
        {
            // Try quantized GPU weight first (most MoE expert weights)
            if let Some(qw) = gpu_weights.get_quantized(weight_name) {
                let a_data = a.as_f32()?;
                let out_data = out.as_f32_mut()?;

                let k = qw.shape[0];
                let n_out = if qw.shape.len() >= 2 { qw.shape[1] } else { 1 };

                if a_data.len() != k {
                    return Err(BackendError::OperationFailed(format!(
                        "vec_mat_q (GPU quant) dim mismatch: expected {}, got {}",
                        k,
                        a_data.len()
                    )));
                }

                let a_gpu = self.to_device(a_data)?;
                let mut out_gpu = self.alloc_gpu(n_out)?;

                let config = launch_config_1d(n_out, 256);
                match qw.dtype {
                    DType::Q4K => crate::launch_kernel!(
                        self.stream,
                        self.kernels.vec_mat_q4k,
                        config,
                        &qw.data,
                        &a_gpu,
                        &mut out_gpu,
                        &(k as i32),
                        &(n_out as i32)
                    ),
                    DType::Q6K => crate::launch_kernel!(
                        self.stream,
                        self.kernels.vec_mat_q6k,
                        config,
                        &qw.data,
                        &a_gpu,
                        &mut out_gpu,
                        &(k as i32),
                        &(n_out as i32)
                    ),
                    DType::Q5K => crate::launch_kernel!(
                        self.stream,
                        self.kernels.vec_mat_q5k,
                        config,
                        &qw.data,
                        &a_gpu,
                        &mut out_gpu,
                        &(k as i32),
                        &(n_out as i32)
                    ),
                    DType::Q4_0 => crate::launch_kernel!(
                        self.stream,
                        self.kernels.vec_mat_q4_0,
                        config,
                        &qw.data,
                        &a_gpu,
                        &mut out_gpu,
                        &(k as i32),
                        &(n_out as i32)
                    ),
                    DType::Q8_0 => crate::launch_kernel!(
                        self.stream,
                        self.kernels.vec_mat_q8_0,
                        config,
                        &qw.data,
                        &a_gpu,
                        &mut out_gpu,
                        &(k as i32),
                        &(n_out as i32)
                    ),
                    DType::MXFP4 => crate::launch_kernel!(
                        self.stream,
                        self.kernels.vec_mat_qmxfp4,
                        config,
                        &qw.data,
                        &a_gpu,
                        &mut out_gpu,
                        &(k as i32),
                        &(n_out as i32)
                    ),
                    _ => {
                        self.record_cpu_fallback();
                        return self.cpu_backend.vec_mat_q(a, b, out);
                    }
                }
                .map_err(|e| BackendError::OperationFailed(format!("vec_mat_q kernel: {}", e)))?;

                let result = self.device_to_host(&out_gpu)?;
                out_data.copy_from_slice(&result);
                self.record_gpu_hit();
                return Ok(());
            }

            // Try f32 (dequantized) GPU weight
            if let Some(gpu_weight) = gpu_weights.get(weight_name) {
                let a_data = a.as_f32()?;
                let out_data = out.as_f32_mut()?;

                let k = gpu_weight.shape[0];
                let n_out = gpu_weight.shape[1];

                if a_data.len() != k {
                    return Err(BackendError::OperationFailed(format!(
                        "vec_mat_q (GPU f32) dim mismatch: expected {}, got {}",
                        k,
                        a_data.len()
                    )));
                }

                let a_gpu = self.to_device(a_data)?;
                let mut out_gpu = self.alloc_gpu(n_out)?;

                let config = launch_config_1d(n_out, 256);
                crate::launch_kernel!(
                    self.stream,
                    self.kernels.vec_mat_f32,
                    config,
                    &a_gpu,
                    &gpu_weight.data,
                    &mut out_gpu,
                    &(k as i32),
                    &(n_out as i32)
                )
                .map_err(|e| BackendError::OperationFailed(format!("vec_mat kernel: {}", e)))?;

                let result = self.device_to_host(&out_gpu)?;
                out_data.copy_from_slice(&result);
                self.record_gpu_hit();
                return Ok(());
            }
        }

        if std::env::var("LLAMA_RS_GPU_DEBUG").is_ok() {
            tracing::debug!(
                "vec_mat_q fallback: name={:?} dtype={:?}",
                b.name(),
                b.dtype()
            );
        }
        self.record_cpu_fallback();
        self.cpu_backend.vec_mat_q(a, b, out)
    }

    fn rope(
        &self,
        q: &mut Tensor,
        k: &mut Tensor,
        pos: usize,
        freq_base: f32,
        freq_scale: f32,
        use_neox: bool,
    ) -> BackendResult<()> {
        // Get dimensions - for single position inference, q/k are [num_heads, head_dim]
        // or [num_heads, 1, head_dim]
        let q_shape = q.shape();
        let k_shape = k.shape();

        // Handle different tensor layouts
        let (num_heads, head_dim) = if q_shape.len() == 2 {
            (q_shape[0], q_shape[1])
        } else if q_shape.len() == 3 && q_shape[1] == 1 {
            // [num_heads, 1, head_dim] for single token
            (q_shape[0], q_shape[2])
        } else {
            // Fall back to CPU for complex shapes
            self.record_cpu_fallback();
            return self
                .cpu_backend
                .rope(q, k, pos, freq_base, freq_scale, use_neox);
        };

        // Derive num_kv_heads from K shape (may differ from num_heads for GQA)
        let num_kv_heads = if k_shape.len() == 2 || (k_shape.len() == 3 && k_shape[1] == 1) {
            k_shape[0]
        } else {
            num_heads // fallback
        };

        let q_data = q.as_f32_mut()?;
        let k_data = k.as_f32_mut()?;

        // Upload to GPU
        let mut q_gpu = self.to_device(q_data)?;
        let mut k_gpu = self.to_device(k_data)?;

        // Launch kernel - one block per head, threads for dimension pairs
        let config = LaunchConfig {
            grid_dim: (num_heads as u32, 1, 1),
            // The kernel strides its pairs, so cap the block like the fused
            // engine does (an uncapped wide head would fail to launch).
            block_dim: ((head_dim / 2).clamp(1, 256) as u32, 1, 1),
            shared_mem_bytes: 0,
        };

        crate::launch_kernel!(
            self.stream,
            self.kernels.rope_single_pos,
            config,
            &mut q_gpu,
            &mut k_gpu,
            &(num_heads as i32),
            &(num_kv_heads as i32),
            &(head_dim as i32),
            &(pos as i32),
            &freq_base,
            &freq_scale,
            &(if use_neox { 1i32 } else { 0i32 })
        )
        .map_err(|e| BackendError::OperationFailed(format!("rope kernel failed: {}", e)))?;

        // Copy back
        let q_result = self.device_to_host(&q_gpu)?;
        let k_result = self.device_to_host(&k_gpu)?;
        q_data.copy_from_slice(&q_result);
        k_data.copy_from_slice(&k_result);
        self.record_gpu_hit();

        Ok(())
    }

    fn attention(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        out: &mut Tensor,
        scale: f32,
    ) -> BackendResult<()> {
        let q_shape = q.shape();
        let k_shape = k.shape();

        let num_heads = q_shape[0];
        let seq_len = q_shape[1];
        let head_dim = q_shape[2];
        let num_kv_heads = k_shape[0];
        let kv_len = k_shape[1];

        let q_data = q.as_f32()?;
        let k_data = k.as_f32()?;
        let v_data = v.as_f32()?;
        let out_data = out.as_f32_mut()?;

        let q_gpu = self.to_device(q_data)?;
        let k_gpu = self.to_device(k_data)?;
        let v_gpu = self.to_device(v_data)?;
        let mut out_gpu = self.alloc_gpu(num_heads * seq_len * head_dim)?;

        let block_size = 256u32;
        let shared_bytes = (head_dim + block_size as usize + 4) * 4;
        let config = LaunchConfig {
            grid_dim: (num_heads as u32, seq_len as u32, 1),
            block_dim: (block_size, 1, 1),
            shared_mem_bytes: shared_bytes as u32,
        };

        crate::launch_kernel!(
            self.stream,
            self.kernels.attention_full,
            config,
            &q_gpu,
            &k_gpu,
            &v_gpu,
            &mut out_gpu,
            &(num_heads as i32),
            &(num_kv_heads as i32),
            &(seq_len as i32),
            &(kv_len as i32),
            &(head_dim as i32),
            &scale
        )
        .map_err(|e| {
            BackendError::OperationFailed(format!("attention_full kernel failed: {}", e))
        })?;

        let result = self.device_to_host(&out_gpu)?;
        out_data.copy_from_slice(&result);
        self.record_gpu_hit();

        Ok(())
    }

    fn attention_cached(
        &self,
        q: &Tensor,
        k_cache: &Tensor,
        v_cache: &Tensor,
        out: &mut Tensor,
        scale: f32,
        kv_len: usize,
    ) -> BackendResult<()> {
        // The kernel reads V with the key stride; a value width different
        // from the key width takes the exact host kernel instead.
        if v_cache.shape().last() != k_cache.shape().last() {
            return crate::backend::cpu::ops::attention_cached(
                q, k_cache, v_cache, out, scale, kv_len,
            );
        }
        let q_shape = q.shape();
        let k_shape = k_cache.shape();

        let num_heads = q_shape[0];
        let head_dim = q_shape[2];
        let num_kv_heads = k_shape[0];
        let max_seq_len = k_shape[1];
        // Value heads may be narrower or wider than key heads.
        let v_dim = v_cache.shape().get(2).copied().unwrap_or(head_dim);

        let q_data = q.as_f32()?;
        let k_data = k_cache.as_f32()?;
        let v_data = v_cache.as_f32()?;
        let out_data = out.as_f32_mut()?;

        let q_gpu = self.to_device(q_data)?;
        let k_gpu = self.to_device(k_data)?;
        let v_gpu = self.to_device(v_data)?;
        let mut out_gpu = self.alloc_gpu(num_heads * v_dim)?;

        // Flash Attention — O(v_dim) shared memory, supports any kv_len
        let block_size = 256u32;
        let shared_bytes = (v_dim + 256 + 4) * 4;
        let config = LaunchConfig {
            grid_dim: (num_heads as u32, 1, 1),
            block_dim: (block_size, 1, 1),
            shared_mem_bytes: shared_bytes as u32,
        };

        crate::launch_kernel!(
            self.stream,
            self.kernels.flash_attention_cached,
            config,
            &q_gpu,
            &k_gpu,
            &v_gpu,
            &mut out_gpu,
            &(num_heads as i32),
            &(num_kv_heads as i32),
            &(head_dim as i32),
            &(v_dim as i32),
            &(max_seq_len as i32),
            &(kv_len as i32),
            &scale,
            &0i32,
            &0.0f32
        )
        .map_err(|e| {
            BackendError::OperationFailed(format!("flash_attention_cached failed: {}", e))
        })?;

        // Download result
        let result = self.device_to_host(&out_gpu)?;
        out_data.copy_from_slice(&result);
        self.record_gpu_hit();

        Ok(())
    }
}

#[cfg(not(feature = "cuda"))]
impl Backend for CudaBackend {
    fn name(&self) -> &str {
        "cuda"
    }

    fn is_available(&self) -> bool {
        false
    }

    fn alloc(&self, _shape: &[usize], _dtype: DType) -> BackendResult<Tensor> {
        Err(BackendError::NotAvailable("CUDA".to_string()))
    }

    fn copy_to(&self, _tensor: &Tensor) -> BackendResult<Tensor> {
        Err(BackendError::NotAvailable("CUDA".to_string()))
    }

    fn add(&self, _a: &Tensor, _b: &Tensor, _out: &mut Tensor) -> BackendResult<()> {
        Err(BackendError::NotAvailable("CUDA".to_string()))
    }

    fn mul(&self, _a: &Tensor, _b: &Tensor, _out: &mut Tensor) -> BackendResult<()> {
        Err(BackendError::NotAvailable("CUDA".to_string()))
    }

    fn scale(&self, _a: &Tensor, _scalar: f32, _out: &mut Tensor) -> BackendResult<()> {
        Err(BackendError::NotAvailable("CUDA".to_string()))
    }

    fn silu(&self, _x: &Tensor, _out: &mut Tensor) -> BackendResult<()> {
        Err(BackendError::NotAvailable("CUDA".to_string()))
    }

    fn gelu(&self, _x: &Tensor, _out: &mut Tensor) -> BackendResult<()> {
        Err(BackendError::NotAvailable("CUDA".to_string()))
    }

    fn softmax(&self, _x: &Tensor, _out: &mut Tensor) -> BackendResult<()> {
        Err(BackendError::NotAvailable("CUDA".to_string()))
    }

    fn rms_norm(
        &self,
        _x: &Tensor,
        _weight: &Tensor,
        _eps: f32,
        _out: &mut Tensor,
    ) -> BackendResult<()> {
        Err(BackendError::NotAvailable("CUDA".to_string()))
    }

    fn matmul(&self, _a: &Tensor, _b: &Tensor, _out: &mut Tensor) -> BackendResult<()> {
        Err(BackendError::NotAvailable("CUDA".to_string()))
    }

    fn matvec(&self, _a: &Tensor, _b: &Tensor, _out: &mut Tensor) -> BackendResult<()> {
        Err(BackendError::NotAvailable("CUDA".to_string()))
    }

    fn vec_mat(&self, _a: &Tensor, _b: &Tensor, _out: &mut Tensor) -> BackendResult<()> {
        Err(BackendError::NotAvailable("CUDA".to_string()))
    }

    fn dequantize(&self, _src: &Tensor, _out: &mut Tensor) -> BackendResult<()> {
        Err(BackendError::NotAvailable("CUDA".to_string()))
    }

    fn matvec_q(&self, _a: &Tensor, _b: &Tensor, _out: &mut Tensor) -> BackendResult<()> {
        Err(BackendError::NotAvailable("CUDA".to_string()))
    }

    fn vec_mat_q(&self, _a: &Tensor, _b: &Tensor, _out: &mut Tensor) -> BackendResult<()> {
        Err(BackendError::NotAvailable("CUDA".to_string()))
    }

    fn rope(
        &self,
        _q: &mut Tensor,
        _k: &mut Tensor,
        _pos: usize,
        _freq_base: f32,
        _freq_scale: f32,
        _use_neox: bool,
    ) -> BackendResult<()> {
        Err(BackendError::NotAvailable("CUDA".to_string()))
    }

    fn attention(
        &self,
        _q: &Tensor,
        _k: &Tensor,
        _v: &Tensor,
        _out: &mut Tensor,
        _scale: f32,
    ) -> BackendResult<()> {
        Err(BackendError::NotAvailable("CUDA".to_string()))
    }
}

/// Shared test guard for every device test in the crate: returns whether a
/// CUDA device is present. `LLAMA_RS_REQUIRE_CUDA=1` turns an absent device
/// into a hard failure so a GPU host cannot go vacuously green, and the reason
/// is logged on skip. Crate-wide so `engine.rs`/`model::qwen4exp` tests use the
/// same policy as the `backend::cuda` ones.
#[cfg(test)]
pub(crate) fn cuda_present_or_skip(what: &str) -> bool {
    match CudaBackend::new() {
        Ok(_) => true,
        Err(e) => {
            if std::env::var("LLAMA_RS_REQUIRE_CUDA").ok().as_deref() == Some("1") {
                panic!("LLAMA_RS_REQUIRE_CUDA=1 but no CUDA device for {what}: {e}");
            }
            eprintln!("skipping {what} (no CUDA device): {e}");
            false
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cuda_config_default() {
        let config = CudaConfig::default();
        assert_eq!(config.device_index, 0);
        assert!(config.use_tensor_cores);
    }

    #[test]
    #[cfg(feature = "cuda")]
    fn test_cuda_backend_creation() {
        match CudaBackend::new() {
            Ok(backend) => {
                assert_eq!(backend.name(), "cuda");
                assert!(backend.is_available());
                println!("CUDA backend created: {}", backend.device_name());
            }
            Err(e) => {
                println!("CUDA not available: {}", e);
            }
        }
    }

    #[test]
    #[cfg(feature = "cuda")]
    fn test_cuda_add() {
        let backend = match CudaBackend::new() {
            Ok(b) => b,
            Err(_) => return,
        };

        let a = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], vec![4]).unwrap();
        let b = Tensor::from_f32(&[0.5, 0.5, 0.5, 0.5], vec![4]).unwrap();
        let mut out = Tensor::zeros(vec![4], DType::F32);

        backend.add(&a, &b, &mut out).unwrap();

        let result = out.as_f32().unwrap();
        assert!((result[0] - 1.5).abs() < 1e-5);
        assert!((result[1] - 2.5).abs() < 1e-5);
        assert!((result[2] - 3.5).abs() < 1e-5);
        assert!((result[3] - 4.5).abs() < 1e-5);
    }

    /// MXFP4 GPU matmul matches the CPU dequantize+dot path: exercises
    /// NVRTC compilation of `vec_mat_qmxfp4`, the upload byte transpose
    /// for 17-byte blocks, the E2M1 codebook, and the E8M0 scale quirk.
    /// No GPU here → returns early like the other CUDA tests.
    #[test]
    #[cfg(feature = "cuda")]
    fn test_vec_mat_qmxfp4_matches_cpu() {
        use crate::backend::Backend;
        use crate::tensor::DType;

        let mut backend = match CudaBackend::new() {
            Ok(b) => b,
            Err(_) => return,
        };

        // Weight [k=256, n=128] (8 blocks/col): GGUF column-major blocks —
        // all 8 blocks of col 0, then col 1, etc. Even blocks run at unit
        // scale (e=127), odd blocks at 4x (e=129); block 7 of every 4th
        // column exercises the subnormal scale (e=0).
        let (k, n) = (256usize, 128usize);
        let mut bytes = Vec::with_capacity(k / 32 * n * 17);
        for col in 0..n {
            for blk in 0..k / 32 {
                let e = if blk == 7 && col % 4 == 0 {
                    0u8
                } else if blk % 2 == 1 {
                    129u8
                } else {
                    127u8
                };
                bytes.push(e);
                for j in 0..16 {
                    let lo = ((blk * 16 + j + col) % 16) as u8;
                    let hi = ((blk * 16 + j + col + 8) % 16) as u8;
                    bytes.push(lo | (hi << 4));
                }
            }
        }
        let mut w =
            Tensor::new(bytes, vec![k, n], DType::MXFP4).expect("fixture dims match MXFP4 blocks");
        w.set_name("probe_mxfp4.w");
        let mut store =
            dequant_weights::GpuWeightStore::new(std::sync::Arc::clone(&backend.stream));
        store
            .upload_quantized("probe_mxfp4.w", &w)
            .expect("MXFP4 upload transposes 17-byte blocks");
        backend.gpu_weights = Some(store);

        let x: Vec<f32> = (0..k).map(|i| 1.0 + ((i % 7) as f32) * 0.25).collect();
        let x_t = Tensor::from_f32(&x, vec![k]).unwrap();
        let mut out = Tensor::zeros(vec![n], DType::F32);
        backend
            .vec_mat_q(&x_t, &w, &mut out)
            .expect("quantized GPU dispatch must take the MXFP4 kernel");
        let got = out.as_f32().unwrap().to_vec();

        let cpu = crate::backend::cpu::CpuBackend::new();
        let mut want = Tensor::zeros(vec![n], DType::F32);
        cpu.vec_mat_q(&x_t, &w, &mut want).unwrap();
        let want = want.as_f32().unwrap();

        assert_eq!(got.len(), want.len());
        let scale = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        assert!(
            scale > 1.0,
            "fixture must produce non-cancelling outputs, max |want| = {scale}"
        );
        for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
            let tol = 1e-3 * w.abs().max(1.0);
            assert!(
                (g - w).abs() <= tol,
                "col {i}: gpu {g} vs cpu {w} (tol {tol})"
            );
        }
    }

    /// `v4_rope` matches interleaved-pair rotation with an inv_freq table,
    /// and inverse rotation restores the input. Hand-computed pair 0 plus
    /// a roundtrip for the rest.
    #[test]
    #[cfg(feature = "cuda")]
    fn test_v4_rope_matches_interleaved_pairs() {
        let backend = match CudaBackend::new() {
            Ok(b) => b,
            Err(_) => return,
        };
        // 2 rows x head_dim 8, rope_dim 4 (last 4 dims rotate).
        let data: Vec<f32> = vec![
            1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 2.0, 0.5, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 3.0,
        ];
        let inv_freq = vec![0.5f32, 0.25f32];
        let mut d = backend.to_device(&data).unwrap();
        let d_freq = backend.to_device(&inv_freq).unwrap();
        let cfg = launch_config_1d(2 * 2, 256);
        crate::launch_kernel!(
            backend.stream,
            backend.kernels.v4_rope,
            cfg,
            &mut d,
            &d_freq,
            &(2i32),
            &(8i32),
            &(4i32),
            &(3i32),
            &0i32
        )
        .unwrap();
        let got = backend.device_to_host(&d).unwrap();
        // Pair 0 of row 0: theta = 3*0.5 = 1.5; (1,0) -> (cos1.5, sin1.5).
        let (s, c) = 1.5f32.sin_cos();
        assert!((got[4] - c).abs() < 1e-5, "got {} want {c}", got[4]);
        assert!((got[5] - s).abs() < 1e-5, "got {} want {s}", got[5]);
        // First 4 dims untouched (non-rope).
        assert_eq!(&got[..4], &[1.0, 0.0, 0.0, 0.0]);
        // Inverse restores the input.
        crate::launch_kernel!(
            backend.stream,
            backend.kernels.v4_rope,
            cfg,
            &mut d,
            &d_freq,
            &(2i32),
            &(8i32),
            &(4i32),
            &(3i32),
            &1i32
        )
        .unwrap();
        let back = backend.device_to_host(&d).unwrap();
        for (i, (&g, &w)) in back.iter().zip(data.iter()).enumerate() {
            assert!((g - w).abs() < 1e-5, "dim {i}: got {g}, want {w}");
        }
    }

    /// `v4_scores` computes scaled dots, one thread per (head, key).
    #[test]
    #[cfg(feature = "cuda")]
    fn test_v4_scores_matches_dots() {
        let backend = match CudaBackend::new() {
            Ok(b) => b,
            Err(_) => return,
        };
        // 2 heads x dim 4; 3 keys.
        let q = vec![1.0f32, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0];
        let keys = vec![
            1.0f32, 2.0, 3.0, 4.0, //
            0.0, 1.0, 0.0, 1.0, //
            1.0, 1.0, 1.0, 1.0,
        ];
        let d_q = backend.to_device(&q).unwrap();
        let d_k = backend.to_device(&keys).unwrap();
        let mut d_s = backend.alloc_gpu(2 * 3).unwrap();
        let cfg = launch_config_1d(2 * 3, 256);
        crate::launch_kernel!(
            backend.stream,
            backend.kernels.v4_scores,
            cfg,
            &d_q,
            &d_k,
            &mut d_s,
            &0.5f32,
            &(2i32),
            &(4i32),
            &(3i32)
        )
        .unwrap();
        let got = backend.device_to_host(&d_s).unwrap();
        // head0: dots 1, 0, 1 -> x0.5. head1: dots 5, 1, 2 -> x0.5.
        let want = [0.5f32, 0.0, 0.5, 2.5, 0.5, 1.0];
        for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
            assert!((g - w).abs() < 1e-5, "score {i}: got {g}, want {w}");
        }
    }

    /// `v4_attn_weighted` matches host softmax-with-sink + weighted sum.
    #[test]
    #[cfg(feature = "cuda")]
    fn test_v4_attn_weighted_matches_host() {
        let backend = match CudaBackend::new() {
            Ok(b) => b,
            Err(_) => return,
        };
        let scores = vec![1.0f32, 0.0, -1.0, 0.5, 0.5, 0.5];
        let keys = vec![
            1.0f32, 0.0, 0.0, 1.0, //
            0.0, 1.0, 1.0, 0.0, //
            2.0, 2.0, 0.0, 0.0,
        ];
        let sinks = vec![0.0f32, -10.0f32];
        let d_sc = backend.to_device(&scores).unwrap();
        let d_k = backend.to_device(&keys).unwrap();
        let d_sink = backend.to_device(&sinks).unwrap();
        let mut d_o = backend.alloc_gpu(2 * 4).unwrap();
        let cfg = LaunchConfig {
            grid_dim: (2, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 256 * 4,
        };
        crate::launch_kernel!(
            backend.stream,
            backend.kernels.v4_attn_weighted,
            cfg,
            &d_sc,
            &d_k,
            &d_sink,
            &mut d_o,
            &(2i32),
            &(4i32),
            &(3i32)
        )
        .unwrap();
        let got = backend.device_to_host(&d_o).unwrap();
        // Host reference in f64.
        let mut want = [0.0f64; 8];
        for h in 0..2 {
            let sc = &scores[h * 3..h * 3 + 3];
            let m = sc
                .iter()
                .fold(f64::NEG_INFINITY, |a, &b| f64::max(a, b as f64));
            let mut denom = ((sinks[h] as f64) - m).exp();
            for s in sc {
                denom += ((*s as f64) - m).exp();
            }
            for d in 0..4 {
                let mut acc = 0.0f64;
                for (s, w) in sc.iter().enumerate() {
                    acc += ((*w as f64) - m).exp() * keys[s * 4 + d] as f64;
                }
                want[h * 4 + d] = acc / denom;
            }
        }
        for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
            assert!((g - w as f32).abs() < 1e-4, "dim {i}: got {g}, want {w}");
        }
    }

    /// `v4_pool` matches host per-column gated softmax pooling.
    #[test]
    #[cfg(feature = "cuda")]
    fn test_v4_pool_matches_host() {
        let backend = match CudaBackend::new() {
            Ok(b) => b,
            Err(_) => return,
        };
        // 4 rows x dim 3.
        let k = vec![
            1.0f32, 0.0, 2.0, //
            0.0, 1.0, 0.0, //
            1.0, 1.0, 1.0, //
            2.0, 0.0, 1.0,
        ];
        let s = vec![
            0.0f32, 1.0, 0.0, //
            1.0, 0.0, 1.0, //
            0.0, 0.0, 2.0, //
            1.0, 1.0, 1.0,
        ];
        let d_k = backend.to_device(&k).unwrap();
        let d_s = backend.to_device(&s).unwrap();
        let mut d_o = backend.alloc_gpu(3).unwrap();
        let cfg = launch_config_1d(3, 256);
        crate::launch_kernel!(
            backend.stream,
            backend.kernels.v4_pool,
            cfg,
            &d_k,
            &d_s,
            &mut d_o,
            &(4i32),
            &(3i32)
        )
        .unwrap();
        let got = backend.device_to_host(&d_o).unwrap();
        let mut want = [0.0f64; 3];
        for c in 0..3 {
            let col: Vec<f64> = (0..4).map(|r| s[r * 3 + c] as f64).collect();
            let m = col.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let denom: f64 = col.iter().map(|v| (v - m).exp()).sum();
            want[c] = (0..4)
                .map(|r| ((s[r * 3 + c] as f64) - m).exp() / denom * k[r * 3 + c] as f64)
                .sum();
        }
        for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
            assert!((g - w as f32).abs() < 1e-5, "dim {i}: got {g}, want {w}");
        }
    }

    /// `v4_write_row` is a memcpy.
    #[test]
    #[cfg(feature = "cuda")]
    fn test_v4_write_row_copies() {
        let backend = match CudaBackend::new() {
            Ok(b) => b,
            Err(_) => return,
        };
        let src = vec![1.0f32, 2.0, 3.0, 4.0, 5.0];
        let d_s = backend.to_device(&src).unwrap();
        let mut d_d = backend.alloc_gpu(5).unwrap();
        let cfg = launch_config_1d(5, 256);
        crate::launch_kernel!(
            backend.stream,
            backend.kernels.v4_write_row,
            cfg,
            &mut d_d,
            &d_s,
            &(5i32)
        )
        .unwrap();
        assert_eq!(backend.device_to_host(&d_d).unwrap(), src);
    }

    /// `v4_gather_rows` copies strided slices (used for the compressor
    /// overlap head halves and the window/comp key gather).
    #[test]
    #[cfg(feature = "cuda")]
    fn test_v4_gather_rows_strided_slice() {
        let backend = match CudaBackend::new() {
            Ok(b) => b,
            Err(_) => return,
        };
        // src: 3 rows x stride 8, values 0..24.
        let mut src = vec![0.0f32; 3 * 8];
        for r in 0..3 {
            for c in 0..8 {
                src[r * 8 + c] = (r * 8 + c) as f32;
            }
        }
        let d_src = backend.to_device(&src).unwrap();
        let idx = vec![2i32, 0];
        let d_idx = backend.stream.clone_htod(&idx).unwrap();
        let mut d_dst = backend.alloc_gpu(2 * 8).unwrap();
        let cfg = crate::backend::cuda::launch_config_1d(2 * 8, 256);
        // Full row (off=0,len=8,stride=8) -> rows 2,0.
        crate::launch_kernel!(
            backend.stream,
            backend.kernels.v4_gather_rows,
            cfg,
            &d_src,
            &d_idx,
            &mut d_dst,
            &0i32,
            &8i32,
            &8i32,
            &2i32
        )
        .unwrap();
        assert_eq!(
            backend.device_to_host(&d_dst).unwrap(),
            vec![
                16., 17., 18., 19., 20., 21., 22., 23., 0., 1., 2., 3., 4., 5., 6., 7.
            ]
        );
        // Second half (off=4,len=4,stride=8) -> [20..23, 4..7].
        let mut d_dst2 = backend.alloc_gpu(2 * 4).unwrap();
        let cfg2 = crate::backend::cuda::launch_config_1d(2 * 4, 256);
        crate::launch_kernel!(
            backend.stream,
            backend.kernels.v4_gather_rows,
            cfg2,
            &d_src,
            &d_idx,
            &mut d_dst2,
            &4i32,
            &4i32,
            &8i32,
            &2i32
        )
        .unwrap();
        assert_eq!(
            backend.device_to_host(&d_dst2).unwrap(),
            vec![20., 21., 22., 23., 4., 5., 6., 7.]
        );
        // n_idx=0 must not crash.
        let mut d_dst3 = backend.alloc_gpu(1).unwrap();
        let empty: Vec<i32> = vec![];
        let empty_idx = backend.stream.clone_htod(&empty).unwrap();
        let cfg3 = crate::backend::cuda::launch_config_1d(1, 256);
        crate::launch_kernel!(
            backend.stream,
            backend.kernels.v4_gather_rows,
            cfg3,
            &d_src,
            &empty_idx,
            &mut d_dst3,
            &0i32,
            &8i32,
            &8i32,
            &0i32
        )
        .unwrap();
    }

    /// `v4_pool` with a `-inf` head row (the overlap init) yields the single
    /// finite row.
    #[test]
    #[cfg(feature = "cuda")]
    fn test_v4_pool_ignores_neg_inf_rows() {
        let backend = match CudaBackend::new() {
            Ok(b) => b,
            Err(_) => return,
        };
        // Two rows x dim 3: row 0 NEG_INFINITY, row 1 [10,20,30] at score 0.
        let k2 = vec![0.0f32, 0.0, 0.0, 10.0, 20.0, 30.0];
        let s2 = vec![
            f32::NEG_INFINITY,
            f32::NEG_INFINITY,
            f32::NEG_INFINITY,
            0.0,
            0.0,
            0.0,
        ];
        let d_k = backend.to_device(&k2).unwrap();
        let d_s = backend.to_device(&s2).unwrap();
        let mut d_o = backend.alloc_gpu(3).unwrap();
        let cfg = crate::backend::cuda::launch_config_1d(3, 256);
        crate::launch_kernel!(
            backend.stream,
            backend.kernels.v4_pool,
            cfg,
            &d_k,
            &d_s,
            &mut d_o,
            &2i32,
            &3i32
        )
        .unwrap();
        let got = backend.device_to_host(&d_o).unwrap();
        for (i, &v) in got.iter().enumerate() {
            assert!(
                v.is_finite() && (v - [10.0, 20.0, 30.0][i]).abs() < 1e-5,
                "dim {i}: got {v}"
            );
        }
    }

    /// `v4_swiglu_clamp_mul` matches clamp(up, ±L), clamp(gate, +L),
    /// silu(gate)*up — including a negative gate passing through.
    #[test]
    #[cfg(feature = "cuda")]
    fn test_v4_swiglu_clamp_mul_matches_host() {
        let backend = match CudaBackend::new() {
            Ok(b) => b,
            Err(_) => return,
        };
        let up = vec![100.0f32, -100.0, 1.0, -1.0];
        let gate = vec![100.0f32, -100.0, 0.0, 2.0];
        let d_u = backend.to_device(&up).unwrap();
        let d_g = backend.to_device(&gate).unwrap();
        let mut d_o = backend.alloc_gpu(4).unwrap();
        let cfg = launch_config_1d(4, 256);
        crate::launch_kernel!(
            backend.stream,
            backend.kernels.v4_swiglu_clamp_mul,
            cfg,
            &d_u,
            &d_g,
            &mut d_o,
            &10.0f32,
            &(4i32)
        )
        .unwrap();
        let got = backend.device_to_host(&d_o).unwrap();
        let silu = |g: f32| g / (1.0 + (-g).exp());
        let want = [
            silu(10.0) * 10.0,
            silu(-100.0) * -10.0,
            silu(0.0) * 1.0,
            -silu(2.0),
        ];
        for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
            assert!((g - w).abs() < 1e-4, "dim {i}: got {g}, want {w}");
        }
    }

    #[test]
    #[cfg(feature = "cuda")]
    fn test_cuda_silu() {
        let backend = match CudaBackend::new() {
            Ok(b) => b,
            Err(_) => return,
        };

        let x = Tensor::from_f32(&[0.0, 1.0, -1.0, 2.0], vec![4]).unwrap();
        let mut out = Tensor::zeros(vec![4], DType::F32);

        backend.silu(&x, &mut out).unwrap();

        let result = out.as_f32().unwrap();
        // SiLU(0) = 0
        assert!(result[0].abs() < 1e-5);
        // SiLU(1) = 1 / (1 + e^-1) ≈ 0.731
        assert!((result[1] - 0.731).abs() < 0.01);
    }
}
