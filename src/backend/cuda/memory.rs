//! GPU memory management for CUDA backend
//!
//! This module provides GPU-resident tensors and memory management utilities.

use cudarc::driver::{CudaSlice, CudaStream};
use std::sync::Arc;

use crate::backend::{BackendError, BackendResult};
use crate::tensor::DType;

/// A tensor stored in GPU memory
#[allow(dead_code)]
pub struct GpuTensor {
    /// GPU memory buffer
    data: GpuBuffer,
    /// Tensor shape
    shape: Vec<usize>,
    /// Data type
    dtype: DType,
}

/// GPU memory buffer (type-erased for flexibility)
#[allow(dead_code)]
pub enum GpuBuffer {
    F32(CudaSlice<f32>),
    F16(CudaSlice<u16>), // f16 stored as u16
    U8(CudaSlice<u8>),   // for quantized data
}

#[allow(dead_code)]
impl GpuTensor {
    /// Create a new GPU tensor with uninitialized memory
    pub fn alloc(stream: &Arc<CudaStream>, shape: Vec<usize>, dtype: DType) -> BackendResult<Self> {
        let numel: usize = shape.iter().product();

        let data = match dtype {
            DType::F32 => {
                let slice = stream
                    .alloc_zeros::<f32>(numel)
                    .map_err(|e| BackendError::AllocationFailed(format!("{}", e)))?;
                GpuBuffer::F32(slice)
            }
            DType::F16 => {
                let slice = stream
                    .alloc_zeros::<u16>(numel)
                    .map_err(|e| BackendError::AllocationFailed(format!("{}", e)))?;
                GpuBuffer::F16(slice)
            }
            DType::Q4_0
            | DType::Q4_1
            | DType::Q5_0
            | DType::Q5_1
            | DType::Q8_0
            | DType::Q8_1
            | DType::Q2K
            | DType::Q3K
            | DType::Q4K
            | DType::Q5K
            | DType::Q6K
            | DType::Q8K => {
                // Quantized types: allocate as raw bytes
                let bytes = quantized_bytes(numel, dtype);
                let slice = stream
                    .alloc_zeros::<u8>(bytes)
                    .map_err(|e| BackendError::AllocationFailed(format!("{}", e)))?;
                GpuBuffer::U8(slice)
            }
            _ => return Err(BackendError::UnsupportedDType(dtype)),
        };

        Ok(Self { data, shape, dtype })
    }

    /// Create GPU tensor from CPU data (f32)
    pub fn from_f32(
        stream: &Arc<CudaStream>,
        data: &[f32],
        shape: Vec<usize>,
    ) -> BackendResult<Self> {
        let slice = stream
            .clone_htod(data)
            .map_err(|e| BackendError::AllocationFailed(format!("{}", e)))?;

        Ok(Self {
            data: GpuBuffer::F32(slice),
            shape,
            dtype: DType::F32,
        })
    }

    /// Create GPU tensor from raw bytes (for quantized data)
    pub fn from_bytes(
        stream: &Arc<CudaStream>,
        data: &[u8],
        shape: Vec<usize>,
        dtype: DType,
    ) -> BackendResult<Self> {
        // `alloc` rejects dtypes the backend has no kernels for; this
        // constructor stored whatever it was handed, so an FP8 GpuTensor was
        // constructible and only avoided the byte-size path by not calling
        // it. Reject the same set here so the two constructors cannot
        // disagree about what a GpuTensor may contain.
        if !dtype.is_quantized() && !matches!(dtype, DType::F32 | DType::F16 | DType::BF16) {
            return Err(BackendError::UnsupportedDType(dtype));
        }
        if matches!(dtype, DType::FP8E4M3) {
            // Block scales live in a companion tensor the GPU never
            // receives, so FP8 bytes on-device are undecodable.
            return Err(BackendError::UnsupportedDType(dtype));
        }
        let slice = stream
            .clone_htod(data)
            .map_err(|e| BackendError::AllocationFailed(format!("{}", e)))?;

        Ok(Self {
            data: GpuBuffer::U8(slice),
            shape,
            dtype,
        })
    }

    /// Copy tensor data back to CPU
    pub fn to_f32(&self, stream: &Arc<CudaStream>) -> BackendResult<Vec<f32>> {
        match &self.data {
            GpuBuffer::F32(slice) => stream
                .clone_dtoh(slice)
                .map_err(|e| BackendError::OperationFailed(format!("{}", e))),
            _ => Err(BackendError::DTypeMismatch {
                expected: DType::F32,
                got: self.dtype,
            }),
        }
    }

    /// Get a reference to the underlying GPU slice (f32)
    pub fn as_f32_slice(&self) -> BackendResult<&CudaSlice<f32>> {
        match &self.data {
            GpuBuffer::F32(slice) => Ok(slice),
            _ => Err(BackendError::DTypeMismatch {
                expected: DType::F32,
                got: self.dtype,
            }),
        }
    }

    /// Get a mutable reference to the underlying GPU slice (f32)
    pub fn as_f32_slice_mut(&mut self) -> BackendResult<&mut CudaSlice<f32>> {
        match &mut self.data {
            GpuBuffer::F32(slice) => Ok(slice),
            _ => Err(BackendError::DTypeMismatch {
                expected: DType::F32,
                got: self.dtype,
            }),
        }
    }

    /// Get a reference to the underlying GPU slice (u8)
    pub fn as_u8_slice(&self) -> BackendResult<&CudaSlice<u8>> {
        match &self.data {
            GpuBuffer::U8(slice) => Ok(slice),
            _ => Err(BackendError::DTypeMismatch {
                expected: DType::Q4K, // Generic quantized
                got: self.dtype,
            }),
        }
    }

    /// Get tensor shape
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// Get total number of elements
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }

    /// Get data type
    pub fn dtype(&self) -> DType {
        self.dtype
    }
}

/// Calculate bytes needed for quantized data
#[allow(dead_code)]
fn quantized_bytes(numel: usize, dtype: DType) -> usize {
    match dtype {
        DType::Q4_0 => (numel / 32) * 18, // 32 values -> 18 bytes
        DType::Q4_1 => (numel / 32) * 20,
        DType::Q5_0 => (numel / 32) * 22,
        DType::Q5_1 => (numel / 32) * 24,
        DType::Q8_0 => (numel / 32) * 34,
        DType::Q8_1 => (numel / 32) * 36,
        DType::Q2K => (numel / 256) * 84,
        DType::Q3K => (numel / 256) * 110,
        DType::Q4K => (numel / 256) * 144,
        DType::Q5K => (numel / 256) * 176,
        DType::Q6K => (numel / 256) * 210,
        DType::Q8K => (numel / 256) * 292,
        // Defensive. `GpuTensor::alloc` -- this function's only caller --
        // enumerates the quantized types explicitly and drops FP8 into its
        // `_ => Err(UnsupportedDType)` arm, so the f32 guess below is not
        // reachable for FP8 today. That is a property of `alloc`'s match,
        // not an invariant of the type: `GpuTensor::from_bytes` takes a
        // `dtype` and stores it with no validation at all, so an FP8
        // `GpuTensor` can already be constructed and only avoids this
        // function by not calling it. One byte per element is the right
        // answer whenever a caller does arrive -- the block scales live in
        // a separate companion tensor, not inline.
        DType::FP8E4M3 => numel,
        _ => numel * 4, // Assume f32 for unknown
    }
}

/// Weight cache for GPU - stores model weights on GPU
#[allow(dead_code)]
pub struct GpuWeightCache {
    stream: Arc<CudaStream>,
    /// Cached weights by layer name/index
    weights: std::collections::HashMap<String, GpuTensor>,
    /// Total bytes allocated
    total_bytes: usize,
}

#[allow(dead_code)]
impl GpuWeightCache {
    /// Create a new weight cache
    pub fn new(stream: Arc<CudaStream>) -> Self {
        Self {
            stream,
            weights: std::collections::HashMap::new(),
            total_bytes: 0,
        }
    }

    /// Upload a weight tensor to GPU
    pub fn upload_f32(
        &mut self,
        name: String,
        data: &[f32],
        shape: Vec<usize>,
    ) -> BackendResult<()> {
        let gpu_tensor = GpuTensor::from_f32(&self.stream, data, shape)?;
        self.total_bytes += data.len() * 4;
        self.weights.insert(name, gpu_tensor);
        Ok(())
    }

    /// Upload quantized weight to GPU
    pub fn upload_quantized(
        &mut self,
        name: String,
        data: &[u8],
        shape: Vec<usize>,
        dtype: DType,
    ) -> BackendResult<()> {
        let gpu_tensor = GpuTensor::from_bytes(&self.stream, data, shape, dtype)?;
        self.total_bytes += data.len();
        self.weights.insert(name, gpu_tensor);
        Ok(())
    }

    /// Get a cached weight
    pub fn get(&self, name: &str) -> Option<&GpuTensor> {
        self.weights.get(name)
    }

    /// Get total bytes allocated
    pub fn total_bytes(&self) -> usize {
        self.total_bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `quantized_bytes` is a pure function and not reachable for FP8 today
    /// (its only caller, `GpuTensor::alloc`, rejects the dtype first), so
    /// nothing else pins its FP8 arm -- deleting the arm compiles and
    /// passes. Pin it here so the trailing `_ => numel * 4` guess cannot
    /// silently reclaim FP8 when a caller does arrive.
    ///
    /// NOTE: this test does not run in CI. No workflow job enables the
    /// `cuda` feature, so nothing under `src/backend/cuda/` is compiled,
    /// linted, or executed by the pipeline.
    #[test]
    fn fp8_is_one_byte_per_element_not_four() {
        assert_eq!(quantized_bytes(576 * 7168, DType::FP8E4M3), 576 * 7168);
        // The wildcard the arm above exists to escape.
        assert_eq!(quantized_bytes(100, DType::F32), 400);
        // A real quantized type still routes through its block math.
        assert_eq!(quantized_bytes(256, DType::Q4K), 144);
    }
}
