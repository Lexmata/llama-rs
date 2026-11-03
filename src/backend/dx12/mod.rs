//! DirectX 12 GPU backend for tensor operations
//!
//! This module provides a DX12-based GPU implementation of the Backend trait.
//! DX12 enables native Windows GPU compute with full hardware access.
//!
//! # Features
//! - Native Windows GPU compute via DirectX 12
//! - HLSL compute shaders compiled at build time (CSO bytecode)
//! - Explicit resource management with root descriptors
//! - Fence-based GPU synchronization
//! - Full Backend trait implementation with CPU fallback for complex operations
//!
//! # Requirements
//! - Windows 10+ with DirectX 12 capable GPU
//! - DirectX Shader Compiler (dxc.exe) for shader compilation at build time
//! - Build with `--features dx12`

#[cfg(all(feature = "dx12", target_os = "windows"))]
pub(crate) mod context;
#[cfg(all(feature = "dx12", target_os = "windows"))]
pub mod gpu_only;
#[cfg(all(feature = "dx12", target_os = "windows"))]
pub(crate) mod ops;

use crate::backend::{Backend, BackendError, BackendResult};
use crate::tensor::{DType, Tensor};

/// DX12 backend configuration
#[derive(Debug, Clone, Default)]
pub struct Dx12Config {
    /// Device index to use (0 = first GPU)
    pub device_index: usize,
    /// Prefer WARP (Windows Advanced Rasterization Platform) software adapter
    pub prefer_warp: bool,
}

/// Information about a DX12-capable device
#[derive(Debug, Clone)]
pub struct Dx12DeviceInfo {
    /// Device name
    pub name: String,
    /// Device type
    pub device_type: Dx12DeviceType,
    /// Dedicated video memory in bytes
    pub dedicated_video_memory: u64,
    /// Shared system memory in bytes
    pub shared_system_memory: u64,
    /// Feature level supported (e.g., "12.0", "12.1")
    pub feature_level: String,
}

/// DX12 device type
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dx12DeviceType {
    Discrete,
    Integrated,
    Warp,
    Other,
}

/// DirectX 12 GPU backend
///
/// Implements the Backend trait using DX12 compute shaders for GPU-accelerated
/// tensor operations. Falls back to the CPU backend only for quantized
/// operations whose dtype has no DX12 kernel.
#[cfg(all(feature = "dx12", target_os = "windows"))]
pub struct Dx12Backend {
    ctx: context::Dx12Context,
    cpu_fallback: crate::backend::cpu::CpuBackend,
}

#[cfg(not(all(feature = "dx12", target_os = "windows")))]
pub struct Dx12Backend {
    _config: Dx12Config,
}

impl Dx12Backend {
    /// Create a new DX12 backend with default configuration
    pub fn new() -> Result<Self, BackendError> {
        Self::with_config(Dx12Config::default())
    }

    /// Create a DX12 backend with custom configuration.
    ///
    /// When `device_index == 0` and the hardware adapter cannot create a
    /// D3D12 device, the backend transparently falls back to the WARP
    /// software adapter and `is_warp()` reports true. An explicit non-zero
    /// `device_index` is never silently substituted.
    #[cfg(all(feature = "dx12", target_os = "windows"))]
    pub fn with_config(config: Dx12Config) -> Result<Self, BackendError> {
        let ctx = context::Dx12Context::new(config.device_index, config.prefer_warp)?;

        Ok(Self {
            ctx,
            cpu_fallback: crate::backend::cpu::CpuBackend::new(),
        })
    }

    #[cfg(not(all(feature = "dx12", target_os = "windows")))]
    pub fn with_config(_config: Dx12Config) -> Result<Self, BackendError> {
        Err(BackendError::NotAvailable(
            "DX12 support not compiled. Build on Windows with --features dx12".to_string(),
        ))
    }

    /// True when the device is running on the WARP software rasterizer rather
    /// than a hardware adapter.
    pub fn is_warp(&self) -> bool {
        #[cfg(all(feature = "dx12", target_os = "windows"))]
        {
            self.ctx.using_warp
        }
        #[cfg(not(all(feature = "dx12", target_os = "windows")))]
        {
            false
        }
    }

    /// Get device name
    pub fn device_name(&self) -> &str {
        #[cfg(all(feature = "dx12", target_os = "windows"))]
        {
            // The context is the single source of truth (it may be WARP).
            &self.ctx.device_name
        }
        #[cfg(not(all(feature = "dx12", target_os = "windows")))]
        {
            "DX12 disabled"
        }
    }

    /// Enumerate available DX12 devices
    #[cfg(all(feature = "dx12", target_os = "windows"))]
    pub fn enumerate_devices() -> Vec<Dx12DeviceInfo> {
        unsafe {
            use windows::Win32::Graphics::Dxgi::*;

            let Ok(factory): Result<IDXGIFactory4, _> =
                CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0))
            else {
                return vec![];
            };

            let mut idx = 0u32;
            let mut result = Vec::new();

            loop {
                match factory.EnumAdapters1(idx) {
                    Ok(adapter) => {
                        if let Ok(desc) = adapter.GetDesc1() {
                            let name = String::from_utf16_lossy(
                                &desc.Description[..desc
                                    .Description
                                    .iter()
                                    .position(|&c| c == 0)
                                    .unwrap_or(desc.Description.len())],
                            );

                            let is_software =
                                (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32) != 0;
                            let device_type = if is_software {
                                Dx12DeviceType::Warp
                            } else if desc.DedicatedVideoMemory > 0 {
                                Dx12DeviceType::Discrete
                            } else {
                                Dx12DeviceType::Integrated
                            };

                            result.push(Dx12DeviceInfo {
                                name: name.trim().to_string(),
                                device_type,
                                dedicated_video_memory: desc.DedicatedVideoMemory as u64,
                                shared_system_memory: desc.SharedSystemMemory as u64,
                                feature_level: "12.0".to_string(),
                            });
                        }
                        idx += 1;
                    }
                    Err(_) => break,
                }
            }

            result
        }
    }

    #[cfg(not(all(feature = "dx12", target_os = "windows")))]
    pub fn enumerate_devices() -> Vec<Dx12DeviceInfo> {
        vec![]
    }
}

// =============================================================================
// Backend trait implementation
// =============================================================================

#[cfg(all(feature = "dx12", target_os = "windows"))]
impl Backend for Dx12Backend {
    fn name(&self) -> &str {
        "dx12"
    }

    fn is_available(&self) -> bool {
        true
    }

    fn alloc(&self, shape: &[usize], dtype: DType) -> BackendResult<Tensor> {
        // Allocate on CPU side (tensors are CPU-resident, data is uploaded to GPU per-op)
        Ok(Tensor::zeros(shape.to_vec(), dtype))
    }

    fn copy_to(&self, tensor: &Tensor) -> BackendResult<Tensor> {
        Ok(tensor.clone())
    }

    fn add(&self, a: &Tensor, b: &Tensor, out: &mut Tensor) -> BackendResult<()> {
        ops::add(&self.ctx, a, b, out)
    }

    fn mul(&self, a: &Tensor, b: &Tensor, out: &mut Tensor) -> BackendResult<()> {
        ops::mul(&self.ctx, a, b, out)
    }

    fn scale(&self, a: &Tensor, scalar: f32, out: &mut Tensor) -> BackendResult<()> {
        ops::scale(&self.ctx, a, scalar, out)
    }

    fn silu(&self, x: &Tensor, out: &mut Tensor) -> BackendResult<()> {
        ops::silu(&self.ctx, x, out)
    }

    fn gelu(&self, x: &Tensor, out: &mut Tensor) -> BackendResult<()> {
        ops::gelu(&self.ctx, x, out)
    }

    fn softmax(&self, x: &Tensor, out: &mut Tensor) -> BackendResult<()> {
        ops::softmax(&self.ctx, x, out)
    }

    fn rms_norm(
        &self,
        x: &Tensor,
        weight: &Tensor,
        eps: f32,
        out: &mut Tensor,
    ) -> BackendResult<()> {
        ops::rms_norm(&self.ctx, x, weight, eps, out)
    }

    fn matmul(&self, a: &Tensor, b: &Tensor, out: &mut Tensor) -> BackendResult<()> {
        ops::matmul(&self.ctx, a, b, out)
    }

    fn matvec(&self, a: &Tensor, b: &Tensor, out: &mut Tensor) -> BackendResult<()> {
        ops::matvec(&self.ctx, a, b, out)
    }

    fn vec_mat(&self, a: &Tensor, b: &Tensor, out: &mut Tensor) -> BackendResult<()> {
        ops::vec_mat(&self.ctx, a, b, out)
    }

    fn dequantize(&self, src: &Tensor, out: &mut Tensor) -> BackendResult<()> {
        match ops::dequantize(&self.ctx, src, out) {
            Err(BackendError::Unsupported(_)) => self.cpu_fallback.dequantize(src, out),
            other => other,
        }
    }

    fn matvec_q(&self, a: &Tensor, b: &Tensor, out: &mut Tensor) -> BackendResult<()> {
        match ops::matvec_q(&self.ctx, a, b, out) {
            Err(BackendError::Unsupported(_)) => self.cpu_fallback.matvec_q(a, b, out),
            other => other,
        }
    }

    fn vec_mat_q(&self, a: &Tensor, b: &Tensor, out: &mut Tensor) -> BackendResult<()> {
        match ops::vec_mat_q(&self.ctx, a, b, out) {
            Err(BackendError::Unsupported(_)) => self.cpu_fallback.vec_mat_q(a, b, out),
            other => other,
        }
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
        ops::rope(&self.ctx, q, k, pos, freq_base, freq_scale, use_neox)
    }

    fn attention(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        out: &mut Tensor,
        scale: f32,
    ) -> BackendResult<()> {
        ops::attention(&self.ctx, q, k, v, out, scale)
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
        // The device kernel assumes value heads as wide as key heads; a model
        // with `value_length != key_length` takes the CPU path instead.
        if v_cache.shape().get(2) != q.shape().get(2) {
            return crate::backend::cpu::ops::attention_cached(
                q, k_cache, v_cache, out, scale, kv_len,
            );
        }
        ops::attention_cached(&self.ctx, q, k_cache, v_cache, out, scale, kv_len)
    }
}

#[cfg(not(all(feature = "dx12", target_os = "windows")))]
impl Backend for Dx12Backend {
    fn name(&self) -> &str {
        "dx12"
    }

    fn is_available(&self) -> bool {
        false
    }

    fn alloc(&self, _shape: &[usize], _dtype: DType) -> BackendResult<Tensor> {
        Err(BackendError::NotAvailable("DX12".to_string()))
    }

    fn copy_to(&self, _tensor: &Tensor) -> BackendResult<Tensor> {
        Err(BackendError::NotAvailable("DX12".to_string()))
    }

    fn add(&self, _a: &Tensor, _b: &Tensor, _out: &mut Tensor) -> BackendResult<()> {
        Err(BackendError::NotAvailable("DX12".to_string()))
    }

    fn mul(&self, _a: &Tensor, _b: &Tensor, _out: &mut Tensor) -> BackendResult<()> {
        Err(BackendError::NotAvailable("DX12".to_string()))
    }

    fn scale(&self, _a: &Tensor, _scalar: f32, _out: &mut Tensor) -> BackendResult<()> {
        Err(BackendError::NotAvailable("DX12".to_string()))
    }

    fn silu(&self, _x: &Tensor, _out: &mut Tensor) -> BackendResult<()> {
        Err(BackendError::NotAvailable("DX12".to_string()))
    }

    fn gelu(&self, _x: &Tensor, _out: &mut Tensor) -> BackendResult<()> {
        Err(BackendError::NotAvailable("DX12".to_string()))
    }

    fn softmax(&self, _x: &Tensor, _out: &mut Tensor) -> BackendResult<()> {
        Err(BackendError::NotAvailable("DX12".to_string()))
    }

    fn rms_norm(
        &self,
        _x: &Tensor,
        _weight: &Tensor,
        _eps: f32,
        _out: &mut Tensor,
    ) -> BackendResult<()> {
        Err(BackendError::NotAvailable("DX12".to_string()))
    }

    fn matmul(&self, _a: &Tensor, _b: &Tensor, _out: &mut Tensor) -> BackendResult<()> {
        Err(BackendError::NotAvailable("DX12".to_string()))
    }

    fn matvec(&self, _a: &Tensor, _b: &Tensor, _out: &mut Tensor) -> BackendResult<()> {
        Err(BackendError::NotAvailable("DX12".to_string()))
    }

    fn vec_mat(&self, _a: &Tensor, _b: &Tensor, _out: &mut Tensor) -> BackendResult<()> {
        Err(BackendError::NotAvailable("DX12".to_string()))
    }

    fn dequantize(&self, _src: &Tensor, _out: &mut Tensor) -> BackendResult<()> {
        Err(BackendError::NotAvailable("DX12".to_string()))
    }

    fn matvec_q(&self, _a: &Tensor, _b: &Tensor, _out: &mut Tensor) -> BackendResult<()> {
        Err(BackendError::NotAvailable("DX12".to_string()))
    }

    fn vec_mat_q(&self, _a: &Tensor, _b: &Tensor, _out: &mut Tensor) -> BackendResult<()> {
        Err(BackendError::NotAvailable("DX12".to_string()))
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
        Err(BackendError::NotAvailable("DX12".to_string()))
    }

    fn attention(
        &self,
        _q: &Tensor,
        _k: &Tensor,
        _v: &Tensor,
        _out: &mut Tensor,
        _scale: f32,
    ) -> BackendResult<()> {
        Err(BackendError::NotAvailable("DX12".to_string()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // =========================================================================
    // Helper: create backend or skip test if DX12 unavailable
    // =========================================================================

    #[cfg(all(feature = "dx12", target_os = "windows"))]
    fn dx12_backend() -> Option<&'static Dx12Backend> {
        // One shared device for the whole test binary. WARP is not robust to
        // many `ID3D12Device`s being alive and torn down concurrently: the
        // parallel harness intermittently dies with STATUS_ACCESS_VIOLATION
        // when every test builds its own. Dispatches on the shared context are
        // serialized internally by its fence mutex, so sharing is safe.
        static SHARED: std::sync::OnceLock<Option<Dx12Backend>> = std::sync::OnceLock::new();
        SHARED.get_or_init(|| Dx12Backend::new().ok()).as_ref()
    }

    /// Shared context for the context-level tests, so they reuse the single
    /// test device rather than each constructing another.
    #[cfg(all(feature = "dx12", target_os = "windows"))]
    fn dx12_ctx() -> Option<&'static super::context::Dx12Context> {
        dx12_backend().map(|b| &b.ctx)
    }

    /// Assert two f32 slices are approximately equal.
    #[cfg(all(feature = "dx12", target_os = "windows"))]
    fn assert_approx_eq(a: &[f32], b: &[f32], tol: f32) {
        assert_eq!(
            a.len(),
            b.len(),
            "length mismatch: {} vs {}",
            a.len(),
            b.len()
        );
        for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
            assert!(
                (x - y).abs() < tol,
                "element {} differs: gpu={} expected={} (diff={}, tol={})",
                i,
                x,
                y,
                (x - y).abs(),
                tol,
            );
        }
    }

    /// Reference SiLU: x * sigmoid(x)
    #[allow(dead_code)]
    fn ref_silu(x: f32) -> f32 {
        x / (1.0 + (-x).exp())
    }

    /// Reference GELU (tanh approximation)
    #[allow(dead_code)]
    fn ref_gelu(x: f32) -> f32 {
        let k = (2.0f32 / std::f32::consts::PI).sqrt();
        0.5 * x * (1.0 + (k * (x + 0.044715 * x * x * x)).tanh())
    }

    // =========================================================================
    // Config / enumeration
    // =========================================================================

    #[test]
    fn test_dx12_config_default() {
        let config = Dx12Config::default();
        assert_eq!(config.device_index, 0);
        assert!(!config.prefer_warp);
    }

    #[test]
    fn test_dx12_config_custom() {
        let config = Dx12Config {
            device_index: 1,
            prefer_warp: true,
        };
        assert_eq!(config.device_index, 1);
        assert!(config.prefer_warp);
    }

    #[test]
    fn test_dx12_enumerate_devices() {
        let devices = Dx12Backend::enumerate_devices();
        println!("Found {} DX12 devices", devices.len());
        for (i, dev) in devices.iter().enumerate() {
            println!(
                "  [{}] {} ({:?}, {:.0} MB dedicated, {:.0} MB shared, FL {})",
                i,
                dev.name,
                dev.device_type,
                dev.dedicated_video_memory as f64 / 1024.0 / 1024.0,
                dev.shared_system_memory as f64 / 1024.0 / 1024.0,
                dev.feature_level,
            );
        }
    }

    // =========================================================================
    // Backend creation / trait
    // =========================================================================

    #[test]
    #[cfg(all(feature = "dx12", target_os = "windows"))]
    fn test_dx12_backend_creation() {
        let backend = match dx12_backend() {
            Some(b) => b,
            None => return,
        };
        assert_eq!(backend.name(), "dx12");
        assert!(backend.is_available());
        println!("DX12 backend: {}", backend.device_name());
    }

    #[test]
    #[cfg(all(feature = "dx12", target_os = "windows"))]
    fn test_dx12_invalid_device_index() {
        let result = Dx12Backend::with_config(Dx12Config {
            device_index: 999,
            prefer_warp: false,
        });
        assert!(result.is_err());
    }

    #[test]
    #[cfg(all(feature = "dx12", target_os = "windows"))]
    fn test_dx12_alloc() {
        let backend = match dx12_backend() {
            Some(b) => b,
            None => return,
        };

        let tensor = backend.alloc(&[2, 3], DType::F32).unwrap();
        assert_eq!(tensor.shape(), &[2, 3]);
        assert_eq!(tensor.dtype(), DType::F32);

        // Should be zero-initialized
        let data = tensor.as_f32().unwrap();
        assert!(data.iter().all(|&v| v == 0.0));
    }

    #[test]
    #[cfg(all(feature = "dx12", target_os = "windows"))]
    fn test_dx12_copy_to() {
        let backend = match dx12_backend() {
            Some(b) => b,
            None => return,
        };

        let src = Tensor::from_f32(&[1.0, 2.0, 3.0], vec![3]).unwrap();
        let copy = backend.copy_to(&src).unwrap();

        assert_eq!(copy.shape(), src.shape());
        let src_data = src.as_f32().unwrap();
        let copy_data = copy.as_f32().unwrap();
        assert_eq!(src_data, copy_data);
    }

    /// Regression: a buffer created from data must have that data in its
    /// default heap. Neither `dispatch` nor `dispatch_persistent` copies
    /// upload → default; `create_uploaded_buffer` seeds the default heap at
    /// creation. This pins the persistent path (used by the GPU-resident
    /// engine), which never copies upload → default or default → readback.
    /// Before the fix every uploaded weight read back as zero.
    #[test]
    #[cfg(all(feature = "dx12", target_os = "windows"))]
    fn test_dx12_uploaded_buffer_readable_by_persistent_dispatch() {
        let ctx = match dx12_ctx() {
            Some(c) => c,
            None => return,
        };

        let n = 256usize;
        let data: Vec<f32> = (0..n).map(|i| (i as f32 + 1.0) * 0.5).collect();
        let input = ctx.create_buffer_with_data(&data).unwrap();
        let out = ctx.create_persistent_buffer(n).unwrap();

        let constants = [n as u32, 2.0f32.to_bits()];
        let wg = super::context::Dx12Context::workgroup_count_1d(n, 256);
        ctx.dispatch_persistent("scale", &[&input, &out], &constants, wg)
            .unwrap();

        let result = ctx.read_persistent_buffer(&out, n).unwrap();
        for (i, (r, e)) in result.iter().zip(data.iter()).enumerate() {
            assert!(
                (r - e * 2.0).abs() < 1e-5,
                "element {}: got {} expected {} (upload heap not copied to default heap)",
                i,
                r,
                e * 2.0
            );
        }
    }

    // =========================================================================
    // Element-wise: add
    // =========================================================================

    #[test]
    #[cfg(all(feature = "dx12", target_os = "windows"))]
    fn test_dx12_add() {
        let backend = match dx12_backend() {
            Some(b) => b,
            None => return,
        };

        let a = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], vec![4]).unwrap();
        let b = Tensor::from_f32(&[0.5, 0.5, 0.5, 0.5], vec![4]).unwrap();
        let mut out = Tensor::zeros(vec![4], DType::F32);

        backend.add(&a, &b, &mut out).unwrap();
        assert_approx_eq(out.as_f32().unwrap(), &[1.5, 2.5, 3.5, 4.5], 1e-5);
    }

    #[test]
    #[cfg(all(feature = "dx12", target_os = "windows"))]
    fn test_dx12_add_negatives() {
        let backend = match dx12_backend() {
            Some(b) => b,
            None => return,
        };

        let a = Tensor::from_f32(&[-1.0, -2.0, 3.0, 0.0], vec![4]).unwrap();
        let b = Tensor::from_f32(&[1.0, -3.0, -3.0, 0.0], vec![4]).unwrap();
        let mut out = Tensor::zeros(vec![4], DType::F32);

        backend.add(&a, &b, &mut out).unwrap();
        assert_approx_eq(out.as_f32().unwrap(), &[0.0, -5.0, 0.0, 0.0], 1e-5);
    }

    #[test]
    #[cfg(all(feature = "dx12", target_os = "windows"))]
    fn test_dx12_add_large() {
        let backend = match dx12_backend() {
            Some(b) => b,
            None => return,
        };

        let n = 4096;
        let a_data: Vec<f32> = (0..n).map(|i| i as f32).collect();
        let b_data: Vec<f32> = (0..n).map(|i| (n - i) as f32).collect();
        let expected: Vec<f32> = vec![n as f32; n];

        let a = Tensor::from_f32(&a_data, vec![n]).unwrap();
        let b = Tensor::from_f32(&b_data, vec![n]).unwrap();
        let mut out = Tensor::zeros(vec![n], DType::F32);

        backend.add(&a, &b, &mut out).unwrap();
        assert_approx_eq(out.as_f32().unwrap(), &expected, 1e-3);
    }

    // =========================================================================
    // Element-wise: mul
    // =========================================================================

    #[test]
    #[cfg(all(feature = "dx12", target_os = "windows"))]
    fn test_dx12_mul() {
        let backend = match dx12_backend() {
            Some(b) => b,
            None => return,
        };

        let a = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], vec![4]).unwrap();
        let b = Tensor::from_f32(&[2.0, 3.0, 4.0, 5.0], vec![4]).unwrap();
        let mut out = Tensor::zeros(vec![4], DType::F32);

        backend.mul(&a, &b, &mut out).unwrap();
        assert_approx_eq(out.as_f32().unwrap(), &[2.0, 6.0, 12.0, 20.0], 1e-5);
    }

    #[test]
    #[cfg(all(feature = "dx12", target_os = "windows"))]
    fn test_dx12_mul_zeros() {
        let backend = match dx12_backend() {
            Some(b) => b,
            None => return,
        };

        let a = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], vec![4]).unwrap();
        let b = Tensor::from_f32(&[0.0, 0.0, 0.0, 0.0], vec![4]).unwrap();
        let mut out = Tensor::zeros(vec![4], DType::F32);

        backend.mul(&a, &b, &mut out).unwrap();
        assert_approx_eq(out.as_f32().unwrap(), &[0.0, 0.0, 0.0, 0.0], 1e-5);
    }

    // =========================================================================
    // Scale
    // =========================================================================

    #[test]
    #[cfg(all(feature = "dx12", target_os = "windows"))]
    fn test_dx12_scale() {
        let backend = match dx12_backend() {
            Some(b) => b,
            None => return,
        };

        let a = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], vec![4]).unwrap();
        let mut out = Tensor::zeros(vec![4], DType::F32);

        backend.scale(&a, 2.5, &mut out).unwrap();
        assert_approx_eq(out.as_f32().unwrap(), &[2.5, 5.0, 7.5, 10.0], 1e-5);
    }

    #[test]
    #[cfg(all(feature = "dx12", target_os = "windows"))]
    fn test_dx12_scale_zero() {
        let backend = match dx12_backend() {
            Some(b) => b,
            None => return,
        };

        let a = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], vec![4]).unwrap();
        let mut out = Tensor::zeros(vec![4], DType::F32);

        backend.scale(&a, 0.0, &mut out).unwrap();
        assert_approx_eq(out.as_f32().unwrap(), &[0.0, 0.0, 0.0, 0.0], 1e-5);
    }

    // =========================================================================
    // SiLU activation
    // =========================================================================

    #[test]
    #[cfg(all(feature = "dx12", target_os = "windows"))]
    fn test_dx12_silu() {
        let backend = match dx12_backend() {
            Some(b) => b,
            None => return,
        };

        let x = Tensor::from_f32(&[0.0, 1.0, -1.0, 2.0], vec![4]).unwrap();
        let mut out = Tensor::zeros(vec![4], DType::F32);

        backend.silu(&x, &mut out).unwrap();

        let result = out.as_f32().unwrap();
        assert!(result[0].abs() < 1e-5); // SiLU(0) = 0
        assert!((result[1] - 0.731).abs() < 0.01); // SiLU(1) ~ 0.731
        assert!((result[2] - (-0.269)).abs() < 0.01); // SiLU(-1) ~ -0.269
    }

    #[test]
    #[cfg(all(feature = "dx12", target_os = "windows"))]
    fn test_dx12_silu_large() {
        let backend = match dx12_backend() {
            Some(b) => b,
            None => return,
        };

        let n = 1024;
        let x_data: Vec<f32> = (0..n).map(|i| (i as f32 - 512.0) * 0.01).collect();
        let expected: Vec<f32> = x_data.iter().map(|&v| ref_silu(v)).collect();

        let x = Tensor::from_f32(&x_data, vec![n]).unwrap();
        let mut out = Tensor::zeros(vec![n], DType::F32);

        backend.silu(&x, &mut out).unwrap();
        assert_approx_eq(out.as_f32().unwrap(), &expected, 1e-4);
    }

    // =========================================================================
    // GELU activation
    // =========================================================================

    #[test]
    #[cfg(all(feature = "dx12", target_os = "windows"))]
    fn test_dx12_gelu() {
        let backend = match dx12_backend() {
            Some(b) => b,
            None => return,
        };

        let x = Tensor::from_f32(&[0.0, 1.0, -1.0, 2.0], vec![4]).unwrap();
        let mut out = Tensor::zeros(vec![4], DType::F32);

        backend.gelu(&x, &mut out).unwrap();

        let result = out.as_f32().unwrap();
        let expected: Vec<f32> = [0.0, 1.0, -1.0, 2.0].iter().map(|&v| ref_gelu(v)).collect();
        assert_approx_eq(result, &expected, 1e-4);
    }

    // =========================================================================
    // Softmax
    // =========================================================================

    #[test]
    #[cfg(all(feature = "dx12", target_os = "windows"))]
    fn test_dx12_softmax_gpu_path() {
        let backend = match dx12_backend() {
            Some(b) => b,
            None => return,
        };

        let n = 2048;
        let x_data: Vec<f32> = (0..n).map(|i| (i as f32) * 0.001).collect();

        let x = Tensor::from_f32(&x_data, vec![n]).unwrap();
        let mut out = Tensor::zeros(vec![n], DType::F32);

        backend.softmax(&x, &mut out).unwrap();

        let result = out.as_f32().unwrap();
        let sum: f32 = result.iter().sum();
        assert!(
            (sum - 1.0).abs() < 1e-4,
            "softmax sum = {} (expected 1.0)",
            sum
        );
        assert!(result.iter().all(|&v| v >= 0.0));
    }

    // =========================================================================
    // RMS Norm
    // =========================================================================

    #[test]
    #[cfg(all(feature = "dx12", target_os = "windows"))]
    fn test_dx12_rms_norm() {
        let backend = match dx12_backend() {
            Some(b) => b,
            None => return,
        };

        let x = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], vec![4]).unwrap();
        let weight = Tensor::from_f32(&[1.0, 1.0, 1.0, 1.0], vec![4]).unwrap();
        let mut out = Tensor::zeros(vec![4], DType::F32);

        backend.rms_norm(&x, &weight, 1e-5, &mut out).unwrap();

        let result = out.as_f32().unwrap();
        assert!((result[0] - 0.365).abs() < 0.01);
        assert!((result[1] - 0.730).abs() < 0.01);
        assert!((result[2] - 1.095).abs() < 0.01);
        assert!((result[3] - 1.461).abs() < 0.01);
    }

    #[test]
    #[cfg(all(feature = "dx12", target_os = "windows"))]
    fn test_dx12_rms_norm_large() {
        let backend = match dx12_backend() {
            Some(b) => b,
            None => return,
        };

        let n = 4096;
        let x_data: Vec<f32> = (0..n).map(|i| ((i % 7) as f32 - 3.0) * 0.5).collect();
        let w_data = vec![1.0f32; n];

        let x = Tensor::from_f32(&x_data, vec![n]).unwrap();
        let weight = Tensor::from_f32(&w_data, vec![n]).unwrap();
        let mut gpu_out = Tensor::zeros(vec![n], DType::F32);

        backend.rms_norm(&x, &weight, 1e-5, &mut gpu_out).unwrap();

        let cpu = crate::backend::cpu::CpuBackend::new();
        let mut cpu_out = Tensor::zeros(vec![n], DType::F32);
        cpu.rms_norm(&x, &weight, 1e-5, &mut cpu_out).unwrap();

        assert_approx_eq(gpu_out.as_f32().unwrap(), cpu_out.as_f32().unwrap(), 1e-3);
    }

    // =========================================================================
    // vec_mat
    // =========================================================================

    #[test]
    #[cfg(all(feature = "dx12", target_os = "windows"))]
    fn test_dx12_vec_mat() {
        let backend = match dx12_backend() {
            Some(b) => b,
            None => return,
        };

        let a = Tensor::from_f32(&[1.0, 2.0], vec![2]).unwrap();
        let b = Tensor::from_f32(&[1.0, 0.0, 0.0, 1.0], vec![2, 2]).unwrap();
        let mut out = Tensor::zeros(vec![2], DType::F32);

        backend.vec_mat(&a, &b, &mut out).unwrap();
        assert_approx_eq(out.as_f32().unwrap(), &[1.0, 2.0], 1e-5);
    }

    #[test]
    #[cfg(all(feature = "dx12", target_os = "windows"))]
    fn test_dx12_vec_mat_large() {
        let backend = match dx12_backend() {
            Some(b) => b,
            None => return,
        };

        let k = 128;
        let n = 512;
        let a_data: Vec<f32> = (0..k).map(|i| (i as f32 + 1.0) * 0.01).collect();
        let b_data: Vec<f32> = (0..k * n).map(|i| ((i % 13) as f32 - 6.0) * 0.1).collect();

        let a = Tensor::from_f32(&a_data, vec![k]).unwrap();
        let b = Tensor::from_f32(&b_data, vec![k, n]).unwrap();
        let mut gpu_out = Tensor::zeros(vec![n], DType::F32);

        backend.vec_mat(&a, &b, &mut gpu_out).unwrap();

        let cpu = crate::backend::cpu::CpuBackend::new();
        let mut cpu_out = Tensor::zeros(vec![n], DType::F32);
        cpu.vec_mat(&a, &b, &mut cpu_out).unwrap();

        assert_approx_eq(gpu_out.as_f32().unwrap(), cpu_out.as_f32().unwrap(), 1e-2);
    }

    // =========================================================================
    // RoPE
    // =========================================================================

    #[test]
    #[cfg(all(feature = "dx12", target_os = "windows"))]
    fn test_dx12_rope() {
        let backend = match dx12_backend() {
            Some(b) => b,
            None => return,
        };

        let head_dim = 8;
        let num_heads = 2;
        let seq_len = 1;
        let n = num_heads * seq_len * head_dim;

        let q_data: Vec<f32> = (0..n).map(|i| (i as f32 + 1.0) * 0.1).collect();
        let k_data: Vec<f32> = (0..n).map(|i| (i as f32 + 1.0) * 0.2).collect();

        let mut q_gpu = Tensor::from_f32(&q_data, vec![num_heads, seq_len, head_dim]).unwrap();
        let mut k_gpu = Tensor::from_f32(&k_data, vec![num_heads, seq_len, head_dim]).unwrap();

        let mut q_cpu = Tensor::from_f32(&q_data, vec![num_heads, seq_len, head_dim]).unwrap();
        let mut k_cpu = Tensor::from_f32(&k_data, vec![num_heads, seq_len, head_dim]).unwrap();

        let pos = 5;
        backend
            .rope(&mut q_gpu, &mut k_gpu, pos, 10000.0, 1.0, false)
            .unwrap();

        let cpu = crate::backend::cpu::CpuBackend::new();
        cpu.rope(&mut q_cpu, &mut k_cpu, pos, 10000.0, 1.0, false)
            .unwrap();

        assert_approx_eq(q_gpu.as_f32().unwrap(), q_cpu.as_f32().unwrap(), 1e-3);
        assert_approx_eq(k_gpu.as_f32().unwrap(), k_cpu.as_f32().unwrap(), 1e-3);
    }

    #[test]
    #[cfg(all(feature = "dx12", target_os = "windows"))]
    fn test_dx12_rope_pos_zero() {
        let backend = match dx12_backend() {
            Some(b) => b,
            None => return,
        };

        let head_dim = 8;
        let data: Vec<f32> = (0..head_dim).map(|i| i as f32 + 1.0).collect();

        let mut q = Tensor::from_f32(&data, vec![1, 1, head_dim]).unwrap();
        let mut k = Tensor::from_f32(&data, vec![1, 1, head_dim]).unwrap();

        backend
            .rope(&mut q, &mut k, 0, 10000.0, 1.0, false)
            .unwrap();

        assert_approx_eq(q.as_f32().unwrap(), &data, 1e-4);
        assert_approx_eq(k.as_f32().unwrap(), &data, 1e-4);
    }

    /// Partial RoPE with `rope_dims < head_dim` and the rotated slice at the
    /// end of each head, as Qwen3Next/DeepSeek use. The shader must honour
    /// `rope_dims`/`rope_freq_dim`/`rope_offset` and divide positions by
    /// `freq_scale` (the pre-fix shader rotated every dimension and
    /// multiplied by `freq_scale`).
    #[test]
    #[cfg(all(feature = "dx12", target_os = "windows"))]
    fn test_dx12_rope_partial_matches_reference() {
        let ctx = match dx12_ctx() {
            Some(c) => c,
            None => return,
        };

        // Nine params mirror the shader's root constants one-for-one; grouping
        // them into a struct would obscure that mapping in the reference.
        #[allow(clippy::too_many_arguments)]
        fn ref_partial(
            data: &mut [f32],
            num_heads: usize,
            head_dim: usize,
            rope_dims: usize,
            freq_dim: usize,
            offset: usize,
            pos: usize,
            base: f32,
            scale: f32,
            neox: bool,
        ) {
            let half = rope_dims / 2;
            for h in 0..num_heads {
                let head = h * head_dim + offset;
                for i in 0..half {
                    let freq = 1.0 / base.powf((2 * i) as f32 / freq_dim as f32);
                    let angle = (pos as f32 / scale) * freq;
                    let (c, s) = (angle.cos(), angle.sin());
                    let (i0, i1) = if neox {
                        (head + i, head + i + half)
                    } else {
                        (head + 2 * i, head + 2 * i + 1)
                    };
                    let (x0, x1) = (data[i0], data[i1]);
                    data[i0] = x0 * c - x1 * s;
                    data[i1] = x0 * s + x1 * c;
                }
            }
        }

        let num_heads = 3usize;
        let num_kv_heads = 1usize;
        let head_dim = 16usize;
        let pos = 7usize;
        let freq_base = 10000.0f32;
        let freq_scale = 2.0f32;

        let q_data: Vec<f32> = (0..num_heads * head_dim)
            .map(|i| (i as f32 + 1.0) * 0.1)
            .collect();
        let k_data: Vec<f32> = (0..num_kv_heads * head_dim)
            .map(|i| (i as f32 + 1.0) * 0.2)
            .collect();

        // (neox, rope_dims, freq_dim, at_end): normal and NeoX partial RoPE
        // with `[nope|rope]` and `[rope|nope]`, plus the Gemma-4
        // `freq_dim != rope_dims` case.
        let cases = [
            (false, 8usize, 8usize, true),
            (true, 8, 8, true),
            (false, 8, 16, true),
            (false, 8, 8, false),
            (true, 8, 8, false),
        ];

        for (neox, rope_dims, freq_dim, at_end) in cases {
            let offset = if at_end { head_dim - rope_dims } else { 0 };

            let mut q_ref = q_data.clone();
            let mut k_ref = k_data.clone();
            ref_partial(
                &mut q_ref, num_heads, head_dim, rope_dims, freq_dim, offset, pos, freq_base,
                freq_scale, neox,
            );
            ref_partial(
                &mut k_ref,
                num_kv_heads,
                head_dim,
                rope_dims,
                freq_dim,
                offset,
                pos,
                freq_base,
                freq_scale,
                neox,
            );

            let q_buf = ctx.create_readwrite_buffer(&q_data).unwrap();
            let k_buf = ctx.create_readwrite_buffer(&k_data).unwrap();
            let constants = [
                num_heads as u32,
                num_kv_heads as u32,
                head_dim as u32,
                pos as u32,
                freq_base.to_bits(),
                freq_scale.to_bits(),
                if neox { 1u32 } else { 0u32 },
                rope_dims as u32,
                freq_dim as u32,
                offset as u32,
            ];
            ctx.dispatch_persistent(
                "rope",
                &[&q_buf, &k_buf],
                &constants,
                (num_heads as u32, 1, 1),
            )
            .unwrap();

            let q_out = ctx.read_persistent_buffer(&q_buf, q_data.len()).unwrap();
            let k_out = ctx.read_persistent_buffer(&k_buf, k_data.len()).unwrap();
            assert_approx_eq(&q_out, &q_ref, 1e-4);
            assert_approx_eq(&k_out, &k_ref, 1e-4);
        }
    }

    /// Q5_0 dequant must match the CPU reference, including the high-bit
    /// halves, zero/negative scales and a multi-block dispatch (block stride).
    /// Q4_K_M files use Q5_0 for dimensions not divisible by 256, and the
    /// loader previously fell back to a full F32 dequantization for them.
    #[test]
    #[cfg(all(feature = "dx12", target_os = "windows"))]
    fn test_dx12_dequant_q5_0_matches_cpu() {
        use crate::tensor::quant::{BlockQ5_0, dequantize_q5_0};

        let ctx = match dx12_ctx() {
            Some(c) => c,
            None => return,
        };

        let blocks = [
            BlockQ5_0 {
                d: half::f16::from_f32(0.25),
                qh: [0xA5, 0x5A, 0xFF, 0x00],
                qs: [
                    0x12, 0x34, 0x56, 0x78, 0x9A, 0xBC, 0xDE, 0xF0, 0x0F, 0x1E, 0x2D, 0x3C, 0x4B,
                    0x5A, 0x69, 0x78,
                ],
            },
            BlockQ5_0 {
                d: half::f16::from_f32(0.0),
                qh: [0x00, 0x00, 0x00, 0x00],
                qs: [0xFF; 16],
            },
            BlockQ5_0 {
                d: half::f16::from_f32(-0.5),
                qh: [0xFF, 0xFF, 0xFF, 0xFF],
                qs: [0x00; 16],
            },
        ];

        let mut bytes = Vec::new();
        let mut expected = Vec::new();
        for block in &blocks {
            bytes.extend_from_slice(bytemuck::bytes_of(block));
            let mut out = [0f32; 32];
            dequantize_q5_0(block, &mut out);
            expected.extend_from_slice(&out);
        }
        assert_eq!(bytes.len(), 22 * blocks.len());

        let raw_buf = ctx.create_buffer_with_raw_bytes(&bytes).unwrap();
        let out_buf = ctx.create_output_buffer(32 * blocks.len()).unwrap();
        ctx.dispatch(
            "dequant_q5_0",
            &[&raw_buf, &out_buf],
            &[blocks.len() as u32],
            super::context::Dx12Context::dequant_grid(blocks.len() as u32),
        )
        .unwrap();
        let got = ctx.read_buffer(&out_buf).unwrap();

        assert_approx_eq(&got, &expected, 1e-6);
    }

    /// The Q8_0 / Q4_K / Q6_K dequant shaders must match the CPU reference
    /// within 1e-6 (both paths decode the same f16 scales and integer quants).
    #[test]
    #[cfg(all(feature = "dx12", target_os = "windows"))]
    fn test_dx12_dequant_k_quants_match_cpu() {
        use super::context::Dx12Context;
        use crate::tensor::quant::{
            dequantize_q4_k, dequantize_q6_k, dequantize_q8_0, quantize_q4_k, quantize_q6_k,
            quantize_q8_0,
        };

        let ctx = match dx12_ctx() {
            Some(c) => c,
            None => return,
        };

        fn gpu_dequant(
            ctx: &Dx12Context,
            shader: &str,
            bytes: &[u8],
            n: usize,
            blocks: u32,
        ) -> Vec<f32> {
            let raw = ctx.create_buffer_with_raw_bytes(bytes).unwrap();
            let out = ctx.create_output_buffer(n).unwrap();
            ctx.dispatch(
                shader,
                &[&raw, &out],
                &[blocks],
                super::context::Dx12Context::dequant_grid(blocks),
            )
            .unwrap();
            ctx.read_buffer(&out).unwrap()
        }

        // Q8_0
        {
            let input: [f32; 32] = std::array::from_fn(|i| ((i % 9) as f32 - 4.0) * 0.25);
            let block = quantize_q8_0(&input);
            let mut expected = [0f32; 32];
            dequantize_q8_0(&block, &mut expected);
            let got = gpu_dequant(&ctx, "dequant_q8_0", bytemuck::bytes_of(&block), 32, 1);
            assert_approx_eq(&got, &expected, 1e-6);
        }

        // Q4_K
        {
            let input: [f32; 256] = std::array::from_fn(|i| ((i % 17) as f32 - 8.0) * 0.1);
            let block = quantize_q4_k(&input);
            let mut expected = [0f32; 256];
            dequantize_q4_k(&block, &mut expected);
            let got = gpu_dequant(&ctx, "dequant_q4_k", bytemuck::bytes_of(&block), 256, 1);
            assert_approx_eq(&got, &expected, 1e-6);
        }

        // Q6_K
        {
            let input: [f32; 256] = std::array::from_fn(|i| ((i % 13) as f32 - 6.0) * 0.2);
            let block = quantize_q6_k(&input);
            let mut expected = [0f32; 256];
            dequantize_q6_k(&block, &mut expected);
            let got = gpu_dequant(&ctx, "dequant_q6_k", bytemuck::bytes_of(&block), 256, 1);
            assert_approx_eq(&got, &expected, 1e-6);
        }
    }

    /// The grid-stride dequant loop must process blocks beyond the first
    /// 65535 (the launch is capped at 65535 workgroups).
    #[test]
    #[cfg(all(feature = "dx12", target_os = "windows"))]
    fn test_dx12_dequant_grid_stride_covers_high_blocks() {
        use crate::tensor::quant::{dequantize_q8_0, quantize_q8_0};

        let ctx = match dx12_ctx() {
            Some(c) => c,
            None => return,
        };

        let num_blocks = 65_537usize; // 65535 + 2
        let vals_for = |b: usize| -> [f32; 32] {
            std::array::from_fn(|t| (((b + t) % 17) as f32 - 8.0) * 0.1)
        };

        let mut bytes = Vec::with_capacity(num_blocks * 34);
        for b in 0..num_blocks {
            bytes.extend_from_slice(bytemuck::bytes_of(&quantize_q8_0(&vals_for(b))));
        }

        let raw = ctx.create_buffer_with_raw_bytes(&bytes).unwrap();
        let out = ctx.create_output_buffer(num_blocks * 32).unwrap();
        ctx.dispatch(
            "dequant_q8_0",
            &[&raw, &out],
            &[num_blocks as u32],
            super::context::Dx12Context::dequant_grid(num_blocks as u32),
        )
        .unwrap();
        let got = ctx.read_buffer(&out).unwrap();

        for b in [0usize, 65_534, 65_535, 65_536] {
            let mut expected = [0f32; 32];
            dequantize_q8_0(&quantize_q8_0(&vals_for(b)), &mut expected);
            assert_approx_eq(&got[b * 32..(b + 1) * 32], &expected, 1e-6);
        }
    }

    /// Partial-RoPE geometry: full, `[rope|nope]`, `[nope|rope]` and the
    /// Gemma-4 `rope_freq_dim != rope_dims` case.
    #[test]
    #[cfg(all(feature = "dx12", target_os = "windows"))]
    fn test_partial_rope_geometry() {
        use super::gpu_only::partial_rope_geometry as g;

        assert_eq!(g(0, 0, false, 16), (16, 16, 0));
        assert_eq!(g(16, 16, false, 16), (16, 16, 0));
        assert_eq!(g(32, 32, false, 16), (16, 16, 0));
        assert_eq!(g(8, 0, false, 16), (8, 8, 0));
        assert_eq!(g(8, 8, true, 16), (8, 8, 8));
        assert_eq!(g(8, 16, true, 16), (8, 16, 8));
    }

    /// MRoPE models must be rejected loudly rather than mis-rotated.
    #[test]
    #[cfg(all(feature = "dx12", target_os = "windows"))]
    fn test_ensure_no_mrope_rejects_sections() {
        use super::gpu_only::ensure_no_mrope;

        assert!(ensure_no_mrope(&None, 0).is_ok());
        let err = ensure_no_mrope(&Some(vec![16, 24, 24]), 3).unwrap_err();
        assert!(matches!(err, BackendError::OperationFailed(_)));
        assert!(err.to_string().contains('3'));
    }

    /// `dequant_grid` must cap the launch at D3D12's 65535-per-dimension
    /// limit; the shaders grid-stride over the remainder.
    #[test]
    #[cfg(all(feature = "dx12", target_os = "windows"))]
    fn test_dequant_grid_boundaries() {
        use super::context::Dx12Context;

        assert_eq!(Dx12Context::dequant_grid(0), (1, 1, 1));
        assert_eq!(Dx12Context::dequant_grid(3), (3, 1, 1));
        assert_eq!(Dx12Context::dequant_grid(65535), (65535, 1, 1));
        assert_eq!(Dx12Context::dequant_grid(65536), (65535, 1, 1));
        assert_eq!(Dx12Context::dequant_grid(u32::MAX), (65535, 1, 1));
    }

    /// The device poison state machine rejects reuse after a fence failure.
    #[test]
    #[cfg(all(feature = "dx12", target_os = "windows"))]
    fn test_device_health_state_machine() {
        use super::context::DeviceHealth;

        let health = DeviceHealth::default();
        assert!(health.ensure_ok().is_ok());
        health.poison();
        let err = health.ensure_ok().unwrap_err();
        assert!(matches!(err, BackendError::OperationFailed(_)));
        assert!(err.to_string().contains("poisoned"));
        assert!(health.ensure_ok().is_err(), "poison is sticky");
    }

    /// A panic while the submission lock was held poisons the device, so the
    /// recovered guard is never reused. Exercised on a local mutex, no device.
    #[test]
    #[cfg(all(feature = "dx12", target_os = "windows"))]
    fn test_lock_healthy_poisons_on_panicked_lock() {
        use super::context::{DeviceHealth, lock_healthy_impl};
        use std::sync::Mutex;

        let lock = Mutex::new(0u64);
        let health = DeviceHealth::default();
        assert!(lock_healthy_impl(&lock, &health).is_ok());

        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _guard = lock.lock().unwrap();
            panic!("poison the lock");
        }));
        assert!(lock.is_poisoned());

        let health = DeviceHealth::default();
        let err = lock_healthy_impl(&lock, &health).unwrap_err();
        assert!(matches!(err, BackendError::OperationFailed(_)));
        assert!(health.ensure_ok().is_err(), "device is poisoned");
    }

    /// The WARP auto-fallback policy: only the default device, and only when
    /// WARP was not explicitly requested or already chosen.
    #[test]
    #[cfg(all(feature = "dx12", target_os = "windows"))]
    fn test_warp_fallback_policy() {
        use super::context::warp_fallback_allowed;

        assert!(warp_fallback_allowed(false, 0, false));
        assert!(!warp_fallback_allowed(false, 1, false));
        assert!(!warp_fallback_allowed(false, 0, true));
        assert!(!warp_fallback_allowed(true, 0, false));
        assert!(!warp_fallback_allowed(true, 0, true));
    }

    /// Fence-wait status predicate used by every dispatch/upload.
    #[test]
    #[cfg(all(feature = "dx12", target_os = "windows"))]
    fn test_fence_wait_status_predicate() {
        use super::context::fence_wait_ok;
        use windows::Win32::Foundation::{
            WAIT_ABANDONED, WAIT_FAILED, WAIT_OBJECT_0, WAIT_TIMEOUT,
        };

        assert!(fence_wait_ok(WAIT_OBJECT_0));
        assert!(!fence_wait_ok(WAIT_TIMEOUT));
        assert!(!fence_wait_ok(WAIT_FAILED));
        assert!(!fence_wait_ok(WAIT_ABANDONED));
    }

    /// The HLSL grid stride and the Rust launch cap are one invariant; pin
    /// them together so drift cannot silently skip blocks.
    #[test]
    #[cfg(all(feature = "dx12", target_os = "windows"))]
    fn test_dequant_stride_matches_grid_cap() {
        use super::context::Dx12Context;

        let header = include_str!("shaders/dequant_common.hlsli");
        let stride: u32 = header
            .lines()
            .find_map(|l| l.trim().strip_prefix("#define DEQUANT_BLOCK_STRIDE "))
            .and_then(|v| v.trim_end_matches('u').parse().ok())
            .expect("DEQUANT_BLOCK_STRIDE define");
        assert_eq!(stride, Dx12Context::dequant_grid(u32::MAX).0);
    }

    /// `checked_block_count` rejects counts that cannot be addressed.
    #[test]
    #[cfg(all(feature = "dx12", target_os = "windows", target_pointer_width = "64"))]
    fn test_checked_block_count_rejects_over_u32() {
        use super::ops::checked_block_count;

        assert_eq!(checked_block_count(u32::MAX as usize).unwrap(), u32::MAX);
        let err = checked_block_count(u32::MAX as usize + 1).unwrap_err();
        assert!(matches!(err, BackendError::OperationFailed(_)));
        assert!(err.to_string().contains("exceeds u32"));
    }

    /// Raw-buffer allocation: 4-byte rounding and the 32-bit size rejection.
    #[test]
    #[cfg(all(feature = "dx12", target_os = "windows"))]
    fn test_raw_buffer_allocation() {
        use super::context::raw_buffer_allocation;

        assert_eq!(raw_buffer_allocation(0).unwrap(), (0, 0));
        assert_eq!(raw_buffer_allocation(1).unwrap(), (4, 3));
        assert_eq!(raw_buffer_allocation(4).unwrap(), (4, 0));
        assert_eq!(raw_buffer_allocation(22).unwrap(), (24, 2));

        #[cfg(target_pointer_width = "64")]
        {
            // The rounded size must also fit in 32 bits, so the limit is
            // u32::MAX - 3, not u32::MAX.
            assert_eq!(
                raw_buffer_allocation((u32::MAX - 3) as usize).unwrap(),
                ((u32::MAX - 3) as u64, 0)
            );
            assert!(raw_buffer_allocation((u32::MAX - 2) as usize).is_err());
            let err = raw_buffer_allocation(u32::MAX as usize + 1).unwrap_err();
            assert!(matches!(err, BackendError::AllocationFailed(_)));
        }
    }

    /// The dequant scratch must cover the largest quantized weight or resident
    /// MoE expert projection.
    #[test]
    #[cfg(all(feature = "dx12", target_os = "windows"))]
    fn test_scratch_floats_covers_largest() {
        use super::gpu_only::scratch_floats;

        assert_eq!(scratch_floats(std::iter::empty()), 1);
        assert_eq!(scratch_floats([4096usize, 8192, 256].into_iter()), 8192);
    }

    /// Every resident MoE expert projection (gate/up/down) must feed the
    /// scratch sizing; they are uploaded lazily after it is computed.
    #[test]
    #[cfg(all(feature = "dx12", target_os = "windows"))]
    fn test_expert_projection_numels_covers_all_projections() {
        use super::gpu_only::{expert_projection_numels, scratch_floats};
        use crate::model::layers::{FeedForward, FfnLayer, Linear};
        use crate::model::moe::{ExpertBank, MoeConfig, MoeExpert, MoeLayer};

        let mut moe = MoeLayer::new(
            4,
            MoeConfig {
                num_experts: 2,
                num_experts_per_token: 1,
                expert_hidden_dim: 8,
                num_shared_experts: 0,
                aux_loss_coef: 0.0,
                normalize_router_logits: false,
                renormalize_topk: true,
            },
        );
        moe.experts = ExpertBank::Resident(vec![MoeExpert::new(4, 8), MoeExpert::new(4, 8)]);

        let numels = expert_projection_numels(&FfnLayer::Moe(moe));
        assert_eq!(numels.len(), 6, "two experts x gate/up/down");
        assert_eq!(scratch_floats(numels.into_iter()), 32);

        let linear = |rows: usize, cols: usize| {
            Linear::new(Tensor::zeros(vec![rows, cols], DType::F32), None).unwrap()
        };
        let dense = FeedForward::new(linear(4, 8), linear(4, 8), linear(8, 4));
        assert!(expert_projection_numels(&FfnLayer::Dense(dense)).is_empty());
    }

    /// `create_buffer_with_raw_bytes` rounds the allocation up to a 4-byte
    /// boundary so word-granular shader reads stay in bounds.
    #[test]
    #[cfg(all(feature = "dx12", target_os = "windows"))]
    fn test_dx12_raw_buffer_allocation_is_word_aligned() {
        let ctx = match dx12_ctx() {
            Some(c) => c,
            None => return,
        };

        for len in 1usize..=8 {
            let buf = ctx
                .create_buffer_with_raw_bytes(&vec![0xFFu8; len])
                .unwrap();
            assert_eq!(buf.size, ((len + 3) & !3) as u64, "len {len}");
        }
    }

    /// Quantized weights are uploaded with `create_buffer_with_raw_bytes` and
    /// read via `dispatch_persistent`, which never copies upload→default.
    /// Before the fix this path read zeros, so cover it directly.
    #[test]
    #[cfg(all(feature = "dx12", target_os = "windows"))]
    fn test_dx12_raw_bytes_buffer_readable_by_persistent_dispatch() {
        use crate::tensor::quant::{dequantize_q5_0, quantize_q5_0};

        let ctx = match dx12_ctx() {
            Some(c) => c,
            None => return,
        };

        let input: [f32; 32] = std::array::from_fn(|i| ((i % 7) as f32 - 3.0) * 0.5);
        let block = quantize_q5_0(&input);
        let mut expected = [0f32; 32];
        dequantize_q5_0(&block, &mut expected);

        let raw = ctx
            .create_buffer_with_raw_bytes(bytemuck::bytes_of(&block))
            .unwrap();
        let out = ctx.create_persistent_buffer(32).unwrap();
        ctx.dispatch_persistent("dequant_q5_0", &[&raw, &out], &[1u32], (1, 1, 1))
            .unwrap();
        let got = ctx.read_persistent_buffer(&out, 32).unwrap();
        assert_approx_eq(&got, &expected, 1e-6);
    }

    /// A 2-D Q5_0 tensor must stay in the quantized store (dequantized on GPU
    /// per op), not be expanded to F32 at load. Regression for Q4_K_M models
    /// OOMing on the F32 fallback.
    #[test]
    #[cfg(all(feature = "dx12", target_os = "windows"))]
    fn test_upload_auto_keeps_q5_0_quantized() {
        use super::gpu_only::Dx12WeightStore;
        use crate::tensor::quant::quantize_q5_0;

        let ctx = match dx12_ctx() {
            Some(c) => c,
            None => return,
        };
        let mut store = Dx12WeightStore::new();

        let mut bytes = Vec::new();
        for b in 0..2 {
            let vals: [f32; 32] = std::array::from_fn(|t| (((b * 32 + t) % 7) as f32 - 3.0) * 0.1);
            bytes.extend_from_slice(bytemuck::bytes_of(&quantize_q5_0(&vals)));
        }
        let t = Tensor::new(bytes, vec![32, 2], DType::Q5_0).unwrap();

        store.upload_auto(ctx, "w", &t).unwrap();
        assert!(store.has_quant("w"), "Q5_0 must stay quantized");
        assert!(!store.has_f32("w"), "Q5_0 must not expand to F32");
        assert_eq!(store.total_bytes(), t.data().len());
    }

    /// Exercise the ops-layer Q5_0 mapping (block/type sizes, dequant + matvec)
    /// rather than dispatching the shader directly.
    #[test]
    #[cfg(all(feature = "dx12", target_os = "windows"))]
    fn test_dx12_vec_mat_q_q5_0_matches_cpu() {
        use crate::tensor::quant::{dequantize_q5_0, quantize_q5_0};

        let ctx = match dx12_ctx() {
            Some(c) => c,
            None => return,
        };

        let k = 64usize; // two 32-element blocks per column
        let n = 3usize;
        let a_data: Vec<f32> = (0..k).map(|i| ((i % 5) as f32 - 2.0) * 0.3).collect();

        let mut bytes = Vec::new();
        let mut dequant = vec![0f32; k * n];
        for j in 0..n {
            for blk in 0..(k / 32) {
                let vals: [f32; 32] =
                    std::array::from_fn(|t| ((j * 7 + blk * 3 + t) as f32 % 13.0 - 6.0) * 0.1);
                let block = quantize_q5_0(&vals);
                bytes.extend_from_slice(bytemuck::bytes_of(&block));
                let mut out = [0f32; 32];
                dequantize_q5_0(&block, &mut out);
                for (t, v) in out.iter().enumerate() {
                    dequant[blk * 32 + t + j * k] = *v;
                }
            }
        }
        let expected: Vec<f32> = (0..n)
            .map(|j| (0..k).map(|i| a_data[i] * dequant[i + j * k]).sum())
            .collect();

        let a = Tensor::from_f32(&a_data, vec![k]).unwrap();
        let b = Tensor::new(bytes, vec![k, n], DType::Q5_0).unwrap();
        let mut out = Tensor::zeros(vec![n], DType::F32);
        super::ops::vec_mat_q(ctx, &a, &b, &mut out).unwrap();
        assert_approx_eq(out.as_f32().unwrap(), &expected, 1e-4);
    }

    /// `dequant_shader` must reject dtypes the DX12 kernels do not cover, so
    /// the backend falls back to CPU rather than dispatching a missing shader.
    #[test]
    #[cfg(all(feature = "dx12", target_os = "windows"))]
    fn test_dequant_shader_rejects_unsupported_dtypes() {
        use super::ops::dequant_shader;

        assert!(dequant_shader(DType::Q8_0).is_some());
        assert!(dequant_shader(DType::Q5_0).is_some());
        assert!(dequant_shader(DType::Q4K).is_some());
        assert!(dequant_shader(DType::Q6K).is_some());
        assert!(dequant_shader(DType::F32).is_none());
        assert!(dequant_shader(DType::F16).is_none());
        assert!(dequant_shader(DType::Q4_0).is_none());
        assert!(dequant_shader(DType::Q2K).is_none());
    }

    /// ops-layer `matvec_q` on Q5_0 must match the CPU reference.
    #[test]
    #[cfg(all(feature = "dx12", target_os = "windows"))]
    fn test_dx12_matvec_q_q5_0_matches_cpu() {
        use crate::tensor::quant::quantize_q5_0;

        let ctx = match dx12_ctx() {
            Some(c) => c,
            None => return,
        };

        let m = 2usize;
        let k = 64usize; // two blocks per row
        let mut bytes = Vec::new();
        for row in 0..m {
            for blk in 0..(k / 32) {
                let vals: [f32; 32] =
                    std::array::from_fn(|t| ((row * 5 + blk * 3 + t) as f32 % 13.0 - 6.0) * 0.1);
                bytes.extend_from_slice(bytemuck::bytes_of(&quantize_q5_0(&vals)));
            }
        }
        let a = Tensor::new(bytes, vec![m, k], DType::Q5_0).unwrap();
        let b_data: Vec<f32> = (0..k).map(|i| ((i % 7) as f32 - 3.0) * 0.2).collect();
        let b = Tensor::from_f32(&b_data, vec![k]).unwrap();

        let mut gpu = Tensor::zeros(vec![m], DType::F32);
        super::ops::matvec_q(ctx, &a, &b, &mut gpu).unwrap();

        let mut cpu = Tensor::zeros(vec![m], DType::F32);
        crate::backend::cpu::ops::matvec_q(&a, &b, &mut cpu).unwrap();

        assert_approx_eq(gpu.as_f32().unwrap(), cpu.as_f32().unwrap(), 1e-4);
    }

    /// ops-layer `dequantize` on Q5_0 must match the CPU reference.
    #[test]
    #[cfg(all(feature = "dx12", target_os = "windows"))]
    fn test_dx12_dequantize_q5_0_matches_cpu() {
        use crate::tensor::quant::quantize_q5_0;

        let ctx = match dx12_ctx() {
            Some(c) => c,
            None => return,
        };

        let blocks = 4usize;
        let mut bytes = Vec::new();
        for b in 0..blocks {
            let vals: [f32; 32] = std::array::from_fn(|t| ((b * 32 + t) as f32 % 11.0 - 5.0) * 0.1);
            bytes.extend_from_slice(bytemuck::bytes_of(&quantize_q5_0(&vals)));
        }
        let src = Tensor::new(bytes, vec![32, blocks], DType::Q5_0).unwrap();

        let mut gpu = Tensor::zeros(vec![32 * blocks], DType::F32);
        super::ops::dequantize(ctx, &src, &mut gpu).unwrap();

        let mut cpu = Tensor::zeros(vec![32 * blocks], DType::F32);
        crate::backend::cpu::ops::dequantize(&src, &mut cpu).unwrap();

        assert_approx_eq(gpu.as_f32().unwrap(), cpu.as_f32().unwrap(), 1e-5);
    }

    /// A quantized dtype with no DX12 kernel must go to the F32 store.
    #[test]
    #[cfg(all(feature = "dx12", target_os = "windows"))]
    fn test_upload_auto_falls_back_to_f32_for_unsupported_quant() {
        use super::gpu_only::Dx12WeightStore;

        let ctx = match dx12_ctx() {
            Some(c) => c,
            None => return,
        };
        let mut store = Dx12WeightStore::new();

        // Q4_0 has no DX12 dequant kernel.
        let src = Tensor::zeros(vec![32, 2], DType::Q4_0);
        store.upload_auto(ctx, "w", &src).unwrap();
        assert!(store.has_f32("w"), "Q4_0 must fall back to F32");
        assert!(!store.has_quant("w"));
    }

    /// A quantized dtype with no DX12 kernel must fall back to the CPU backend
    /// through the `Unsupported` error contract, not fail the model.
    #[test]
    #[cfg(all(feature = "dx12", target_os = "windows"))]
    fn test_dx12_unsupported_quant_falls_back_to_cpu() {
        let backend = match dx12_backend() {
            Some(b) => b,
            None => return,
        };
        let ctx = match dx12_ctx() {
            Some(c) => c,
            None => return,
        };

        // Q4_0 has no DX12 kernel.
        let q = Tensor::zeros(vec![32, 2], DType::Q4_0);
        // matvec_q: a=[m,n]=q, b=[n]=[2], out=[m]=[32].
        let b_n = Tensor::from_f32(&vec![0.5f32; 2], vec![2]).unwrap();
        // vec_mat_q: a=[k]=[32], b=[k,n]=q, out=[n]=[2].
        let a_k = Tensor::from_f32(&vec![0.5f32; 32], vec![32]).unwrap();

        // Ops layer reports `Unsupported` (the fallback routing contract).
        let mut out = Tensor::zeros(vec![32, 2], DType::F32);
        assert!(matches!(
            super::ops::dequantize(ctx, &q, &mut out),
            Err(BackendError::Unsupported(_))
        ));
        let mut out = Tensor::zeros(vec![32], DType::F32);
        assert!(matches!(
            super::ops::matvec_q(ctx, &q, &b_n, &mut out),
            Err(BackendError::Unsupported(_))
        ));
        let mut out = Tensor::zeros(vec![2], DType::F32);
        assert!(matches!(
            super::ops::vec_mat_q(ctx, &a_k, &q, &mut out),
            Err(BackendError::Unsupported(_))
        ));

        // The backend degrades to CPU instead of failing.
        let mut out = Tensor::zeros(vec![32, 2], DType::F32);
        backend
            .dequantize(&q, &mut out)
            .expect("must fall back to CPU");
        let mut out = Tensor::zeros(vec![32], DType::F32);
        backend
            .matvec_q(&q, &b_n, &mut out)
            .expect("must fall back to CPU");
        let mut out = Tensor::zeros(vec![2], DType::F32);
        backend
            .vec_mat_q(&a_k, &q, &mut out)
            .expect("must fall back to CPU");
    }

    /// `attention_cached` must apply the Gemma2 logit softcap and the sliding
    /// window exactly as the CPU manual loop does, and leave both disabled
    /// when their parameters are zero.
    #[test]
    #[cfg(all(feature = "dx12", target_os = "windows"))]
    fn test_dx12_attention_cached_softcap_and_window() {
        let ctx = match dx12_ctx() {
            Some(c) => c,
            None => return,
        };

        let num_heads = 2usize;
        let num_kv_heads = 1usize;
        let head_dim = 8usize;
        let max_seq_len = 8usize;
        let kv_len = 5usize;
        let scale = 1.0f32 / (head_dim as f32).sqrt();

        let q_data: Vec<f32> = (0..num_heads * head_dim)
            .map(|i| ((i % 11) as f32 - 5.0) * 0.1)
            .collect();
        let k_data: Vec<f32> = (0..num_kv_heads * max_seq_len * head_dim)
            .map(|i| ((i % 13) as f32 - 6.0) * 0.05)
            .collect();
        let v_data: Vec<f32> = (0..num_kv_heads * max_seq_len * head_dim)
            .map(|i| ((i % 7) as f32 - 3.0) * 0.2)
            .collect();

        let q_buf = ctx.create_buffer_with_data(&q_data).unwrap();
        let k_buf = ctx.create_buffer_with_data(&k_data).unwrap();
        let v_buf = ctx.create_buffer_with_data(&v_data).unwrap();

        // (softcap, window): both on, each alone, and both off.
        for (softcap, window) in [(50.0f32, 2usize), (50.0, 0), (0.0, 2), (0.0, 0)] {
            // CPU reference: softcap then softmax over the windowed positions.
            let mut expected = vec![0f32; num_heads * head_dim];
            let queries_per_kv = num_heads / num_kv_heads;
            for head in 0..num_heads {
                let kv_head = head / queries_per_kv;
                let q = &q_data[head * head_dim..(head + 1) * head_dim];
                let mut scores = Vec::new();
                let mut positions = Vec::new();
                for kv_pos in 0..kv_len {
                    if window > 0 && (kv_len - 1 - kv_pos) > window {
                        continue;
                    }
                    let base = kv_head * max_seq_len * head_dim + kv_pos * head_dim;
                    let dot: f32 = (0..head_dim).map(|d| q[d] * k_data[base + d]).sum();
                    let mut s = dot * scale;
                    if softcap > 0.0 {
                        s = softcap * (s / softcap).tanh();
                    }
                    scores.push(s);
                    positions.push(kv_pos);
                }
                let max = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let exps: Vec<f32> = scores.iter().map(|s| (s - max).exp()).collect();
                let sum: f32 = exps.iter().sum();
                for (w, kv_pos) in exps.iter().zip(positions.iter()) {
                    let base = kv_head * max_seq_len * head_dim + kv_pos * head_dim;
                    let weight = w / sum;
                    for d in 0..head_dim {
                        expected[head * head_dim + d] += weight * v_data[base + d];
                    }
                }
            }

            let constants = [
                num_heads as u32,
                num_kv_heads as u32,
                kv_len as u32,
                max_seq_len as u32,
                head_dim as u32,
                scale.to_bits(),
                softcap.to_bits(),
                window as u32,
            ];
            let out_buf = ctx.create_output_buffer(num_heads * head_dim).unwrap();
            ctx.dispatch(
                "attention_cached",
                &[&q_buf, &k_buf, &v_buf, &out_buf],
                &constants,
                (num_heads as u32, 1, 1),
            )
            .unwrap();
            let got = ctx.read_buffer(&out_buf).unwrap();
            assert_approx_eq(&got, &expected, 1e-4);
        }
    }

    /// The `ops::attention_cached` wrapper (generic backend path) must forward
    /// the 8-constant signature correctly; softcap/window are disabled there.
    #[test]
    #[cfg(all(feature = "dx12", target_os = "windows"))]
    fn test_dx12_attention_cached_wrapper_matches_cpu() {
        let ctx = match dx12_ctx() {
            Some(c) => c,
            None => return,
        };

        let num_heads = 2usize;
        let num_kv_heads = 1usize;
        let head_dim = 8usize;
        let max_seq_len = 8usize;
        let kv_len = 5usize;
        let scale = 1.0 / (head_dim as f32).sqrt();

        let q_data: Vec<f32> = (0..num_heads * head_dim)
            .map(|i| ((i % 11) as f32 - 5.0) * 0.1)
            .collect();
        let k_data: Vec<f32> = (0..num_kv_heads * max_seq_len * head_dim)
            .map(|i| ((i % 13) as f32 - 6.0) * 0.05)
            .collect();
        let v_data: Vec<f32> = (0..num_kv_heads * max_seq_len * head_dim)
            .map(|i| ((i % 7) as f32 - 3.0) * 0.2)
            .collect();

        // CPU reference: plain single-query softmax over the cached positions.
        let mut expected = vec![0f32; num_heads * head_dim];
        let queries_per_kv = num_heads / num_kv_heads;
        for head in 0..num_heads {
            let kv_head = head / queries_per_kv;
            let q = &q_data[head * head_dim..(head + 1) * head_dim];
            let mut scores = Vec::with_capacity(kv_len);
            for kv_pos in 0..kv_len {
                let base = kv_head * max_seq_len * head_dim + kv_pos * head_dim;
                let dot: f32 = (0..head_dim).map(|d| q[d] * k_data[base + d]).sum();
                scores.push(dot * scale);
            }
            let max = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = scores.iter().map(|s| (s - max).exp()).collect();
            let sum: f32 = exps.iter().sum();
            for (kv_pos, exp) in exps.iter().enumerate() {
                let base = kv_head * max_seq_len * head_dim + kv_pos * head_dim;
                let weight = exp / sum;
                for d in 0..head_dim {
                    expected[head * head_dim + d] += weight * v_data[base + d];
                }
            }
        }

        let q = Tensor::from_f32(&q_data, vec![num_heads, 1, head_dim]).unwrap();
        let k = Tensor::from_f32(&k_data, vec![num_kv_heads, max_seq_len, head_dim]).unwrap();
        let v = Tensor::from_f32(&v_data, vec![num_kv_heads, max_seq_len, head_dim]).unwrap();
        let mut out = Tensor::zeros(vec![num_heads, head_dim], DType::F32);
        super::ops::attention_cached(ctx, &q, &k, &v, &mut out, scale, kv_len).unwrap();
        assert_approx_eq(out.as_f32().unwrap(), &expected, 1e-4);
    }

    /// Fixed-vector Q5_0 oracle: pins the high-bit placement independently of
    /// the CPU decoder (both could otherwise share a wrong layout).
    #[test]
    #[cfg(all(feature = "dx12", target_os = "windows"))]
    fn test_dx12_dequant_q5_0_fixed_oracle() {
        use crate::tensor::quant::BlockQ5_0;

        let ctx = match dx12_ctx() {
            Some(c) => c,
            None => return,
        };

        // d = 1.0; qh bit 0 set (element 0's 5th bit); low nibble 0xF everywhere.
        let block = BlockQ5_0 {
            d: half::f16::from_f32(1.0),
            qh: [1, 0, 0, 0],
            qs: [0x0F; 16],
        };
        let raw = ctx
            .create_buffer_with_raw_bytes(bytemuck::bytes_of(&block))
            .unwrap();
        let out = ctx.create_output_buffer(32).unwrap();
        ctx.dispatch("dequant_q5_0", &[&raw, &out], &[1u32], (1, 1, 1))
            .unwrap();
        let got = ctx.read_buffer(&out).unwrap();

        // element 0: (0xF | (1 << 4)) - 16 = 15
        assert!((got[0] - 15.0).abs() < 1e-4, "got {}", got[0]);
        // elements 1..15: 0xF - 16 = -1
        for (i, v) in got.iter().enumerate().take(16).skip(1) {
            assert!((*v + 1.0).abs() < 1e-4, "i={i} got {v}");
        }
        // elements 16..31: high nibble 0 and high bit 0 -> -16
        for (i, v) in got.iter().enumerate().take(32).skip(16) {
            assert!((*v + 16.0).abs() < 1e-4, "i={i} got {v}");
        }
    }

    // =========================================================================
    // GPU vs CPU agreement
    // =========================================================================

    #[test]
    #[cfg(all(feature = "dx12", target_os = "windows"))]
    fn test_dx12_vs_cpu_add() {
        let backend = match dx12_backend() {
            Some(b) => b,
            None => return,
        };
        let cpu = crate::backend::cpu::CpuBackend::new();

        let n = 1000;
        let a_data: Vec<f32> = (0..n).map(|i| (i as f32 * 0.37).sin()).collect();
        let b_data: Vec<f32> = (0..n).map(|i| (i as f32 * 0.71).cos()).collect();

        let a = Tensor::from_f32(&a_data, vec![n]).unwrap();
        let b = Tensor::from_f32(&b_data, vec![n]).unwrap();

        let mut gpu_out = Tensor::zeros(vec![n], DType::F32);
        let mut cpu_out = Tensor::zeros(vec![n], DType::F32);

        backend.add(&a, &b, &mut gpu_out).unwrap();
        cpu.add(&a, &b, &mut cpu_out).unwrap();

        assert_approx_eq(gpu_out.as_f32().unwrap(), cpu_out.as_f32().unwrap(), 1e-5);
    }

    #[test]
    #[cfg(all(feature = "dx12", target_os = "windows"))]
    fn test_dx12_vs_cpu_silu() {
        let backend = match dx12_backend() {
            Some(b) => b,
            None => return,
        };
        let cpu = crate::backend::cpu::CpuBackend::new();

        let n = 1000;
        let x_data: Vec<f32> = (0..n).map(|i| (i as f32 - 500.0) * 0.01).collect();
        let x = Tensor::from_f32(&x_data, vec![n]).unwrap();

        let mut gpu_out = Tensor::zeros(vec![n], DType::F32);
        let mut cpu_out = Tensor::zeros(vec![n], DType::F32);

        backend.silu(&x, &mut gpu_out).unwrap();
        cpu.silu(&x, &mut cpu_out).unwrap();

        assert_approx_eq(gpu_out.as_f32().unwrap(), cpu_out.as_f32().unwrap(), 1e-4);
    }

    // =========================================================================
    // Edge cases
    // =========================================================================

    #[test]
    #[cfg(all(feature = "dx12", target_os = "windows"))]
    fn test_dx12_add_single_element() {
        let backend = match dx12_backend() {
            Some(b) => b,
            None => return,
        };

        let a = Tensor::from_f32(&[42.0], vec![1]).unwrap();
        let b = Tensor::from_f32(&[58.0], vec![1]).unwrap();
        let mut out = Tensor::zeros(vec![1], DType::F32);

        backend.add(&a, &b, &mut out).unwrap();
        assert_approx_eq(out.as_f32().unwrap(), &[100.0], 1e-5);
    }

    #[test]
    #[cfg(all(feature = "dx12", target_os = "windows"))]
    fn test_dx12_ops_non_power_of_two() {
        let backend = match dx12_backend() {
            Some(b) => b,
            None => return,
        };
        let cpu = crate::backend::cpu::CpuBackend::new();

        for n in [1, 3, 7, 17, 127, 255, 257, 511, 513, 1023, 1025] {
            let a_data: Vec<f32> = (0..n).map(|i| i as f32 * 0.1).collect();
            let b_data: Vec<f32> = (0..n).map(|i| (n - i) as f32 * 0.1).collect();

            let a = Tensor::from_f32(&a_data, vec![n]).unwrap();
            let b = Tensor::from_f32(&b_data, vec![n]).unwrap();

            let mut gpu_out = Tensor::zeros(vec![n], DType::F32);
            let mut cpu_out = Tensor::zeros(vec![n], DType::F32);

            backend.add(&a, &b, &mut gpu_out).unwrap();
            cpu.add(&a, &b, &mut cpu_out).unwrap();

            assert_approx_eq(gpu_out.as_f32().unwrap(), cpu_out.as_f32().unwrap(), 1e-4);
        }
    }

    #[test]
    #[cfg(all(feature = "dx12", target_os = "windows"))]
    fn test_dx12_repeated_ops() {
        let backend = match dx12_backend() {
            Some(b) => b,
            None => return,
        };

        let a = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], vec![4]).unwrap();
        let b = Tensor::from_f32(&[1.0, 1.0, 1.0, 1.0], vec![4]).unwrap();
        let mut out = Tensor::zeros(vec![4], DType::F32);

        for i in 0..50 {
            backend.add(&a, &b, &mut out).unwrap();
            assert_approx_eq(out.as_f32().unwrap(), &[2.0, 3.0, 4.0, 5.0], 1e-5);

            backend.mul(&a, &b, &mut out).unwrap();
            assert_approx_eq(out.as_f32().unwrap(), &[1.0, 2.0, 3.0, 4.0], 1e-5);

            backend.scale(&a, 0.5, &mut out).unwrap();
            assert_approx_eq(out.as_f32().unwrap(), &[0.5, 1.0, 1.5, 2.0], 1e-5);

            if i % 10 == 0 {
                println!("iteration {} ok", i);
            }
        }
    }
}
