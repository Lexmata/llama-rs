//! CPU backend tensor operations
//!
//! This module implements all tensor operations for the CPU backend.
//! Operations use rayon for parallelism where beneficial.

use crate::backend::{BackendError, BackendResult};
use crate::tensor::quant::{
    BlockIQ2XXS, BlockMxfp4, BlockQ2K, BlockQ3K, BlockQ4_0, BlockQ4_1, BlockQ4K, BlockQ5_0,
    BlockQ5_1, BlockQ5K, BlockQ6K, BlockQ8_0, BlockQ8_1, BlockQ8K, dequantize_iq2_xxs,
    dequantize_mxfp4, dequantize_q2_k, dequantize_q3_k, dequantize_q4_0, dequantize_q4_1,
    dequantize_q4_k, dequantize_q5_0, dequantize_q5_1, dequantize_q5_k, dequantize_q6_k,
    dequantize_q8_0, dequantize_q8_1, dequantize_q8_k,
};
use crate::tensor::{DType, Tensor};
use rayon::prelude::*;

// =============================================================================
// Element-wise Operations
// =============================================================================

// Threshold for using parallel execution (avoid rayon overhead for small arrays)
const PARALLEL_THRESHOLD: usize = 8192;

/// Element-wise addition: out = a + b
pub fn add(a: &Tensor, b: &Tensor, out: &mut Tensor) -> BackendResult<()> {
    check_same_shape(a, b)?;
    check_same_shape(a, out)?;
    check_dtype(a, DType::F32)?;

    let a_data = a.as_f32()?;
    let b_data = b.as_f32()?;
    let out_data = out.as_f32_mut()?;

    if out_data.len() >= PARALLEL_THRESHOLD {
        out_data
            .par_iter_mut()
            .zip(a_data.par_iter().zip(b_data.par_iter()))
            .for_each(|(o, (&a, &b))| *o = a + b);
    } else {
        // Sequential with SIMD
        add_f32_simd(a_data, b_data, out_data);
    }

    Ok(())
}

/// SIMD-optimized element-wise add
fn add_f32_simd(a: &[f32], b: &[f32], out: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if super::simd::has_avx2() {
        // SAFETY: has_avx2() confirmed AVX2 support above before this
        // #[target_feature(enable = "avx2")] call.
        unsafe { add_f32_avx2(a, b, out) };
    } else {
        add_f32_scalar(a, b, out);
    }

    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on aarch64; these intrinsics are always available.
        unsafe { add_f32_neon(a, b, out) };
    }

    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    add_f32_scalar(a, b, out);
}

/// Scalar reference for [`add_f32_simd`], and its fallback on x86_64 without
/// AVX2. Always compiled (never `cfg`-gated) so it is both reachable on every
/// target and directly unit-testable on SIMD-capable CI hardware.
// Off x86_64 the SIMD arm is unconditional, so this is test-only there.
#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
pub(crate) fn add_f32_scalar(a: &[f32], b: &[f32], out: &mut [f32]) {
    for ((o, &a_val), &b_val) in out.iter_mut().zip(a.iter()).zip(b.iter()) {
        *o = a_val + b_val;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn add_f32_avx2(a: &[f32], b: &[f32], out: &mut [f32]) {
    unsafe {
        use std::arch::x86_64::*;

        let n = a.len();
        let chunks = n / 8;

        let a_ptr = a.as_ptr();
        let b_ptr = b.as_ptr();
        let out_ptr = out.as_mut_ptr();

        for i in 0..chunks {
            let offset = i * 8;
            let va = _mm256_loadu_ps(a_ptr.add(offset));
            let vb = _mm256_loadu_ps(b_ptr.add(offset));
            let vr = _mm256_add_ps(va, vb);
            _mm256_storeu_ps(out_ptr.add(offset), vr);
        }

        // Handle remainder
        for i in (chunks * 8)..n {
            *out.get_unchecked_mut(i) = *a.get_unchecked(i) + *b.get_unchecked(i);
        }
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn add_f32_neon(a: &[f32], b: &[f32], out: &mut [f32]) {
    unsafe {
        use std::arch::aarch64::*;

        let n = a.len();
        let chunks = n / 4;

        let a_ptr = a.as_ptr();
        let b_ptr = b.as_ptr();
        let out_ptr = out.as_mut_ptr();

        for i in 0..chunks {
            let offset = i * 4;
            let va = vld1q_f32(a_ptr.add(offset));
            let vb = vld1q_f32(b_ptr.add(offset));
            let vr = vaddq_f32(va, vb);
            vst1q_f32(out_ptr.add(offset), vr);
        }

        for i in (chunks * 4)..n {
            *out.get_unchecked_mut(i) = *a.get_unchecked(i) + *b.get_unchecked(i);
        }
    }
}

/// Element-wise multiplication: out = a * b
pub fn mul(a: &Tensor, b: &Tensor, out: &mut Tensor) -> BackendResult<()> {
    check_same_shape(a, b)?;
    check_same_shape(a, out)?;
    check_dtype(a, DType::F32)?;

    let a_data = a.as_f32()?;
    let b_data = b.as_f32()?;
    let out_data = out.as_f32_mut()?;

    if out_data.len() >= PARALLEL_THRESHOLD {
        out_data
            .par_iter_mut()
            .zip(a_data.par_iter().zip(b_data.par_iter()))
            .for_each(|(o, (&a, &b))| *o = a * b);
    } else {
        mul_f32_simd(a_data, b_data, out_data);
    }

    Ok(())
}

/// SIMD-optimized element-wise mul
fn mul_f32_simd(a: &[f32], b: &[f32], out: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if super::simd::has_avx2() {
        // SAFETY: has_avx2() confirmed AVX2 support above before this
        // #[target_feature(enable = "avx2")] call.
        unsafe { mul_f32_avx2(a, b, out) };
    } else {
        mul_f32_scalar(a, b, out);
    }

    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on aarch64; these intrinsics are always available.
        unsafe { mul_f32_neon(a, b, out) };
    }

    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    mul_f32_scalar(a, b, out);
}

/// Scalar reference for [`mul_f32_simd`], and its fallback on x86_64 without
/// AVX2. See [`add_f32_scalar`] for why this is never `cfg`-gated.
// Off x86_64 the SIMD arm is unconditional, so this is test-only there.
#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
pub(crate) fn mul_f32_scalar(a: &[f32], b: &[f32], out: &mut [f32]) {
    for ((o, &a_val), &b_val) in out.iter_mut().zip(a.iter()).zip(b.iter()) {
        *o = a_val * b_val;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn mul_f32_avx2(a: &[f32], b: &[f32], out: &mut [f32]) {
    unsafe {
        use std::arch::x86_64::*;

        let n = a.len();
        let chunks = n / 8;

        let a_ptr = a.as_ptr();
        let b_ptr = b.as_ptr();
        let out_ptr = out.as_mut_ptr();

        for i in 0..chunks {
            let offset = i * 8;
            let va = _mm256_loadu_ps(a_ptr.add(offset));
            let vb = _mm256_loadu_ps(b_ptr.add(offset));
            let vr = _mm256_mul_ps(va, vb);
            _mm256_storeu_ps(out_ptr.add(offset), vr);
        }

        for i in (chunks * 8)..n {
            *out.get_unchecked_mut(i) = *a.get_unchecked(i) * *b.get_unchecked(i);
        }
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn mul_f32_neon(a: &[f32], b: &[f32], out: &mut [f32]) {
    unsafe {
        use std::arch::aarch64::*;

        let n = a.len();
        let chunks = n / 4;

        let a_ptr = a.as_ptr();
        let b_ptr = b.as_ptr();
        let out_ptr = out.as_mut_ptr();

        for i in 0..chunks {
            let offset = i * 4;
            let va = vld1q_f32(a_ptr.add(offset));
            let vb = vld1q_f32(b_ptr.add(offset));
            let vr = vmulq_f32(va, vb);
            vst1q_f32(out_ptr.add(offset), vr);
        }

        for i in (chunks * 4)..n {
            *out.get_unchecked_mut(i) = *a.get_unchecked(i) * *b.get_unchecked(i);
        }
    }
}

/// Scale by scalar: out = a * scalar
pub fn scale(a: &Tensor, scalar: f32, out: &mut Tensor) -> BackendResult<()> {
    check_same_shape(a, out)?;
    check_dtype(a, DType::F32)?;

    let a_data = a.as_f32()?;
    let out_data = out.as_f32_mut()?;

    if out_data.len() >= PARALLEL_THRESHOLD {
        out_data
            .par_iter_mut()
            .zip(a_data.par_iter())
            .for_each(|(o, &a)| *o = a * scalar);
    } else {
        scale_f32_simd(a_data, scalar, out_data);
    }

    Ok(())
}

/// SIMD-optimized scale
fn scale_f32_simd(a: &[f32], scalar: f32, out: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if super::simd::has_avx2() {
        // SAFETY: has_avx2() confirmed AVX2 support above before this
        // #[target_feature(enable = "avx2")] call.
        unsafe { scale_f32_avx2(a, scalar, out) };
    } else {
        scale_f32_scalar(a, scalar, out);
    }

    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on aarch64; these intrinsics are always available.
        unsafe { scale_f32_neon(a, scalar, out) };
    }

    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    scale_f32_scalar(a, scalar, out);
}

/// Scalar reference for [`scale_f32_simd`], and its fallback on x86_64 without
/// AVX2. See [`add_f32_scalar`] for why this is never `cfg`-gated.
// Off x86_64 the SIMD arm is unconditional, so this is test-only there.
#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
pub(crate) fn scale_f32_scalar(a: &[f32], scalar: f32, out: &mut [f32]) {
    for (o, &a_val) in out.iter_mut().zip(a.iter()) {
        *o = a_val * scalar;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn scale_f32_avx2(a: &[f32], scalar: f32, out: &mut [f32]) {
    unsafe {
        use std::arch::x86_64::*;

        let n = a.len();
        let chunks = n / 8;
        let vscalar = _mm256_set1_ps(scalar);

        let a_ptr = a.as_ptr();
        let out_ptr = out.as_mut_ptr();

        for i in 0..chunks {
            let offset = i * 8;
            let va = _mm256_loadu_ps(a_ptr.add(offset));
            let vr = _mm256_mul_ps(va, vscalar);
            _mm256_storeu_ps(out_ptr.add(offset), vr);
        }

        for i in (chunks * 8)..n {
            *out.get_unchecked_mut(i) = *a.get_unchecked(i) * scalar;
        }
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn scale_f32_neon(a: &[f32], scalar: f32, out: &mut [f32]) {
    unsafe {
        use std::arch::aarch64::*;

        let n = a.len();
        let chunks = n / 4;
        let vscalar = vdupq_n_f32(scalar);

        let a_ptr = a.as_ptr();
        let out_ptr = out.as_mut_ptr();

        for i in 0..chunks {
            let offset = i * 4;
            let va = vld1q_f32(a_ptr.add(offset));
            let vr = vmulq_f32(va, vscalar);
            vst1q_f32(out_ptr.add(offset), vr);
        }

        for i in (chunks * 4)..n {
            *out.get_unchecked_mut(i) = *a.get_unchecked(i) * scalar;
        }
    }
}

// =============================================================================
// Activation Functions
// =============================================================================

/// SiLU (Swish) activation: out = x * sigmoid(x)
pub fn silu(x: &Tensor, out: &mut Tensor) -> BackendResult<()> {
    check_same_shape(x, out)?;
    check_dtype(x, DType::F32)?;

    let x_data = x.as_f32()?;
    let out_data = out.as_f32_mut()?;

    if out_data.len() >= PARALLEL_THRESHOLD {
        out_data
            .par_iter_mut()
            .zip(x_data.par_iter())
            .for_each(|(o, &x)| {
                *o = x / (1.0 + (-x).exp());
            });
    } else {
        // Sequential - avoid rayon overhead
        for (o, &x) in out_data.iter_mut().zip(x_data.iter()) {
            *o = x / (1.0 + (-x).exp());
        }
    }

    Ok(())
}

/// GELU activation (approximation used in transformers)
pub fn gelu(x: &Tensor, out: &mut Tensor) -> BackendResult<()> {
    check_same_shape(x, out)?;
    check_dtype(x, DType::F32)?;

    let x_data = x.as_f32()?;
    let out_data = out.as_f32_mut()?;

    // GELU(x) = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    const SQRT_2_OVER_PI: f32 = 0.797_884_6;

    out_data
        .par_iter_mut()
        .zip(x_data.par_iter())
        .for_each(|(o, &x)| {
            let inner = SQRT_2_OVER_PI * (x + 0.044715 * x * x * x);
            *o = 0.5 * x * (1.0 + inner.tanh());
        });

    Ok(())
}

/// Softmax along last dimension (SIMD-optimized)
pub fn softmax(x: &Tensor, out: &mut Tensor) -> BackendResult<()> {
    check_same_shape(x, out)?;
    check_dtype(x, DType::F32)?;

    let x_data = x.as_f32()?;
    let out_data = out.as_f32_mut()?;

    let last_dim = *x.shape().last().unwrap_or(&1);
    let n_rows = x.numel() / last_dim;

    // Process each row
    for row in 0..n_rows {
        let start = row * last_dim;
        let end = start + last_dim;
        let row_x = &x_data[start..end];
        let row_out = &mut out_data[start..end];

        // Use SIMD-optimized max
        let max = super::simd::max_f32(row_x);

        // Compute exp(x - max) and sum
        let mut sum = 0.0f32;
        for (o, &x) in row_out.iter_mut().zip(row_x.iter()) {
            *o = (x - max).exp();
            sum += *o;
        }

        // Normalize
        let inv_sum = 1.0 / sum;
        for o in row_out.iter_mut() {
            *o *= inv_sum;
        }
    }

    Ok(())
}

// =============================================================================
// Normalization
// =============================================================================

/// RMS normalization: out = x / rms(x) * weight (SIMD-optimized)
pub fn rms_norm(x: &Tensor, weight: &Tensor, eps: f32, out: &mut Tensor) -> BackendResult<()> {
    check_same_shape(x, out)?;
    check_dtype(x, DType::F32)?;
    check_dtype(weight, DType::F32)?;

    let x_data = x.as_f32()?;
    let w_data = weight.as_f32()?;
    let out_data = out.as_f32_mut()?;

    let hidden_size = *x.shape().last().unwrap_or(&1);
    let n_rows = x.numel() / hidden_size;

    if w_data.len() != hidden_size {
        return Err(BackendError::ShapeMismatch {
            expected: vec![hidden_size],
            got: weight.shape().to_vec(),
        });
    }

    for row in 0..n_rows {
        let start = row * hidden_size;
        let end = start + hidden_size;
        let row_x = &x_data[start..end];
        let row_out = &mut out_data[start..end];

        // Use SIMD-optimized RMS norm
        super::simd::rms_norm(row_x, w_data, eps, row_out);
    }

    Ok(())
}

// =============================================================================
// Matrix Operations
// =============================================================================

/// Matrix multiplication: out = a @ b (2D matrices)
pub fn matmul(a: &Tensor, b: &Tensor, out: &mut Tensor) -> BackendResult<()> {
    check_dtype(a, DType::F32)?;
    check_dtype(b, DType::F32)?;
    check_dtype(out, DType::F32)?;

    if a.ndim() != 2 || b.ndim() != 2 {
        return Err(BackendError::InvalidArgument(
            "matmul requires 2D tensors".into(),
        ));
    }

    let (m, k1) = (a.shape()[0], a.shape()[1]);
    let (k2, n) = (b.shape()[0], b.shape()[1]);

    if k1 != k2 {
        return Err(BackendError::ShapeMismatch {
            expected: vec![m, k1],
            got: vec![k2, n],
        });
    }

    if out.shape() != [m, n] {
        return Err(BackendError::ShapeMismatch {
            expected: vec![m, n],
            got: out.shape().to_vec(),
        });
    }

    let a_data = a.as_f32()?;
    let b_data = b.as_f32()?;
    let out_data = out.as_f32_mut()?;

    // Use different strategies based on matrix size
    let total_ops = m * k1 * n;

    if total_ops < 256 * 256 * 256 {
        // Simple parallel implementation for small matrices
        matmul_simple(a_data, b_data, out_data, m, k1, n);
    } else {
        // Tiled matmul for large matrices
        matmul_tiled(a_data, b_data, out_data, m, k1, n);
    }

    Ok(())
}

/// Simple parallel matmul for small matrices
fn matmul_simple(a: &[f32], b: &[f32], c: &mut [f32], _m: usize, k: usize, n: usize) {
    c.par_chunks_mut(n).enumerate().for_each(|(i, row_out)| {
        for (j, out_val) in row_out.iter_mut().enumerate().take(n) {
            let mut sum = 0.0f32;
            let a_row = i * k;
            for kk in 0..k {
                sum += unsafe { *a.get_unchecked(a_row + kk) * *b.get_unchecked(kk * n + j) };
            }
            *out_val = sum;
        }
    });
}

/// Tiled matrix multiplication for better cache utilization (large matrices)
fn matmul_tiled(a: &[f32], b: &[f32], c: &mut [f32], _m: usize, k: usize, n: usize) {
    // Tile sizes tuned for L2 cache (~256KB)
    const _TILE_M: usize = 32;
    const TILE_N: usize = 256;
    const TILE_K: usize = 32;

    // Initialize output to zero
    c.iter_mut().for_each(|x| *x = 0.0);

    // Process rows in parallel
    c.par_chunks_mut(n).enumerate().for_each(|(i, c_row)| {
        for kk in (0..k).step_by(TILE_K) {
            let k_end = (kk + TILE_K).min(k);

            for jj in (0..n).step_by(TILE_N) {
                let j_end = (jj + TILE_N).min(n);

                let a_row = i * k;

                for (j, c_val) in c_row.iter_mut().enumerate().take(j_end).skip(jj) {
                    let mut sum = *c_val;

                    for kk_inner in kk..k_end {
                        sum += unsafe {
                            *a.get_unchecked(a_row + kk_inner) * *b.get_unchecked(kk_inner * n + j)
                        };
                    }

                    *c_val = sum;
                }
            }
        }
    });
}

/// Matrix-vector multiplication: out = a @ b where b is 1D (SIMD-optimized)
///
/// Computes y = A @ x where A is `[m, k]` and x is `[k]`, giving y `[m]`
///
/// Uses row-major storage (standard Rust/C convention).
/// For shape [m, k], element (i, j) is at index i * k + j.
pub fn matvec(a: &Tensor, b: &Tensor, out: &mut Tensor) -> BackendResult<()> {
    check_dtype(a, DType::F32)?;
    check_dtype(b, DType::F32)?;
    check_dtype(out, DType::F32)?;

    if a.ndim() != 2 || b.ndim() != 1 {
        return Err(BackendError::InvalidArgument(
            "matvec requires 2D matrix and 1D vector".into(),
        ));
    }

    let (m, k) = (a.shape()[0], a.shape()[1]);
    if b.shape()[0] != k {
        return Err(BackendError::ShapeMismatch {
            expected: vec![k],
            got: b.shape().to_vec(),
        });
    }

    if out.shape() != [m] {
        return Err(BackendError::ShapeMismatch {
            expected: vec![m],
            got: out.shape().to_vec(),
        });
    }

    let a_data = a.as_f32()?;
    let b_data = b.as_f32()?;
    let out_data = out.as_f32_mut()?;

    // Parallel over rows with SIMD dot product
    out_data.par_iter_mut().enumerate().for_each(|(i, o)| {
        let row_start = i * k;
        let row_end = row_start + k;
        *o = super::simd::dot_f32(&a_data[row_start..row_end], b_data);
    });

    Ok(())
}

// =============================================================================
// Quantization Operations
// =============================================================================

/// Dequantize one 32-element-block format (Q4_0/Q4_1/Q5_0/Q5_1/Q8_0/
/// Q8_1/MXFP4): shared parallel skeleton; only the per-block decoder
/// differs, so the length check, disjoint-write reasoning, and
/// trailing-byte behavior live here exactly once.
///
/// `bytemuck::cast_slice` silently drops trailing partial blocks, so the
/// byte length is checked for whole blocks up front — a truncated file
/// must fail here, not dequantize short.
fn dequant_blocks_32<B>(
    src: &Tensor,
    out: &mut Tensor,
    f: impl Fn(&B, &mut [f32; 32]) + Sync,
) -> BackendResult<()>
where
    B: bytemuck::Pod + Sync,
{
    let bytes = src.data();
    let block_bytes = std::mem::size_of::<B>();
    if !bytes.len().is_multiple_of(block_bytes) {
        return Err(BackendError::InvalidArgument(format!(
            "quantized tensor byte length {} is not a multiple of {block_bytes}-byte blocks",
            bytes.len()
        )));
    }
    let blocks: &[B] = bytemuck::cast_slice(bytes);
    let out_data = out.as_f32_mut()?;
    if out_data.len() != blocks.len() * 32 {
        return Err(BackendError::ShapeMismatch {
            expected: vec![blocks.len() * 32],
            got: vec![out_data.len()],
        });
    }
    blocks.par_iter().enumerate().for_each(|(i, block)| {
        let mut tmp = [0.0f32; 32];
        f(block, &mut tmp);
        let start = i * 32;
        // Safe because we're writing to non-overlapping regions
        unsafe {
            std::ptr::copy_nonoverlapping(
                tmp.as_ptr(),
                out_data.as_ptr().add(start) as *mut f32,
                32,
            );
        }
    });
    Ok(())
}

/// Dequantize a quantized tensor to f32
pub fn dequantize(src: &Tensor, out: &mut Tensor) -> BackendResult<()> {
    check_dtype(out, DType::F32)?;

    match src.dtype() {
        DType::Q4_0 => dequant_blocks_32::<BlockQ4_0>(src, out, dequantize_q4_0),
        DType::Q4_1 => dequant_blocks_32::<BlockQ4_1>(src, out, dequantize_q4_1),
        DType::Q5_0 => dequant_blocks_32::<BlockQ5_0>(src, out, dequantize_q5_0),
        DType::Q5_1 => dequant_blocks_32::<BlockQ5_1>(src, out, dequantize_q5_1),
        DType::Q8_0 => dequant_blocks_32::<BlockQ8_0>(src, out, dequantize_q8_0),
        DType::Q8_1 => dequant_blocks_32::<BlockQ8_1>(src, out, dequantize_q8_1),
        DType::MXFP4 => dequant_blocks_32::<BlockMxfp4>(src, out, dequantize_mxfp4),
        DType::Q2K => {
            let blocks: &[BlockQ2K] = bytemuck::cast_slice(src.data());
            let out_data = out.as_f32_mut()?;

            if out_data.len() != blocks.len() * 256 {
                return Err(BackendError::ShapeMismatch {
                    expected: vec![blocks.len() * 256],
                    got: vec![out_data.len()],
                });
            }

            blocks.par_iter().enumerate().for_each(|(i, block)| {
                let mut tmp = [0.0f32; 256];
                dequantize_q2_k(block, &mut tmp);
                let start = i * 256;
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        tmp.as_ptr(),
                        out_data.as_ptr().add(start) as *mut f32,
                        256,
                    );
                }
            });

            Ok(())
        }
        DType::Q3K => {
            let blocks: &[BlockQ3K] = bytemuck::cast_slice(src.data());
            let out_data = out.as_f32_mut()?;

            if out_data.len() != blocks.len() * 256 {
                return Err(BackendError::ShapeMismatch {
                    expected: vec![blocks.len() * 256],
                    got: vec![out_data.len()],
                });
            }

            blocks.par_iter().enumerate().for_each(|(i, block)| {
                let mut tmp = [0.0f32; 256];
                dequantize_q3_k(block, &mut tmp);
                let start = i * 256;
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        tmp.as_ptr(),
                        out_data.as_ptr().add(start) as *mut f32,
                        256,
                    );
                }
            });

            Ok(())
        }
        DType::Q4K => {
            let blocks: &[BlockQ4K] = bytemuck::cast_slice(src.data());
            let out_data = out.as_f32_mut()?;

            if out_data.len() != blocks.len() * 256 {
                return Err(BackendError::ShapeMismatch {
                    expected: vec![blocks.len() * 256],
                    got: vec![out_data.len()],
                });
            }

            blocks.par_iter().enumerate().for_each(|(i, block)| {
                let mut tmp = [0.0f32; 256];
                dequantize_q4_k(block, &mut tmp);
                let start = i * 256;
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        tmp.as_ptr(),
                        out_data.as_ptr().add(start) as *mut f32,
                        256,
                    );
                }
            });

            Ok(())
        }
        DType::Q5K => {
            let blocks: &[BlockQ5K] = bytemuck::cast_slice(src.data());
            let out_data = out.as_f32_mut()?;

            if out_data.len() != blocks.len() * 256 {
                return Err(BackendError::ShapeMismatch {
                    expected: vec![blocks.len() * 256],
                    got: vec![out_data.len()],
                });
            }

            blocks.par_iter().enumerate().for_each(|(i, block)| {
                let mut tmp = [0.0f32; 256];
                dequantize_q5_k(block, &mut tmp);
                let start = i * 256;
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        tmp.as_ptr(),
                        out_data.as_ptr().add(start) as *mut f32,
                        256,
                    );
                }
            });

            Ok(())
        }
        DType::Q6K => {
            let blocks: &[BlockQ6K] = bytemuck::cast_slice(src.data());
            let out_data = out.as_f32_mut()?;

            if out_data.len() != blocks.len() * 256 {
                return Err(BackendError::ShapeMismatch {
                    expected: vec![blocks.len() * 256],
                    got: vec![out_data.len()],
                });
            }

            blocks.par_iter().enumerate().for_each(|(i, block)| {
                let mut tmp = [0.0f32; 256];
                dequantize_q6_k(block, &mut tmp);
                let start = i * 256;
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        tmp.as_ptr(),
                        out_data.as_ptr().add(start) as *mut f32,
                        256,
                    );
                }
            });

            Ok(())
        }
        DType::Q8K => {
            let blocks: &[BlockQ8K] = bytemuck::cast_slice(src.data());
            let out_data = out.as_f32_mut()?;

            if out_data.len() != blocks.len() * 256 {
                return Err(BackendError::ShapeMismatch {
                    expected: vec![blocks.len() * 256],
                    got: vec![out_data.len()],
                });
            }

            blocks.par_iter().enumerate().for_each(|(i, block)| {
                let mut tmp = [0.0f32; 256];
                dequantize_q8_k(block, &mut tmp);
                let start = i * 256;
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        tmp.as_ptr(),
                        out_data.as_ptr().add(start) as *mut f32,
                        256,
                    );
                }
            });

            Ok(())
        }
        DType::IQ2XXS => {
            let blocks: &[BlockIQ2XXS] = bytemuck::cast_slice(src.data());
            let out_data = out.as_f32_mut()?;

            if out_data.len() != blocks.len() * 256 {
                return Err(BackendError::ShapeMismatch {
                    expected: vec![blocks.len() * 256],
                    got: vec![out_data.len()],
                });
            }

            blocks.par_iter().enumerate().for_each(|(i, block)| {
                let mut tmp = [0.0f32; 256];
                dequantize_iq2_xxs(block, &mut tmp);
                let start = i * 256;
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        tmp.as_ptr(),
                        out_data.as_ptr().add(start) as *mut f32,
                        256,
                    );
                }
            });

            Ok(())
        }
        DType::F32 => {
            let src_data = src.as_f32()?;
            let out_data = out.as_f32_mut()?;
            out_data.copy_from_slice(src_data);
            Ok(())
        }
        DType::F16 => {
            let src_bytes = src.data();
            let out_data = out.as_f32_mut()?;
            let f16_slice: &[half::f16] = bytemuck::cast_slice(src_bytes);
            for (o, &h) in out_data.iter_mut().zip(f16_slice.iter()) {
                *o = h.to_f32();
            }
            Ok(())
        }
        DType::BF16 => {
            let src_bytes = src.data();
            let out_data = out.as_f32_mut()?;
            let bf16_slice: &[half::bf16] = bytemuck::cast_slice(src_bytes);
            for (o, &b) in out_data.iter_mut().zip(bf16_slice.iter()) {
                *o = b.to_f32();
            }
            Ok(())
        }
        dtype => Err(BackendError::UnsupportedDType(dtype)),
    }
}

/// Quantized matrix-vector multiply: out = A @ x
///
/// A is `[m, k]` quantized (row-major), x is `[k]` f32, out is `[m]` f32.
/// Each row of A is a contiguous sequence of quantized blocks.
pub fn matvec_q(a: &Tensor, b: &Tensor, out: &mut Tensor) -> BackendResult<()> {
    check_dtype(b, DType::F32)?;
    check_dtype(out, DType::F32)?;

    if a.ndim() != 2 || b.ndim() != 1 {
        return Err(BackendError::InvalidArgument(
            "matvec_q requires 2D quantized matrix and 1D vector".into(),
        ));
    }

    let (m, k) = (a.shape()[0], a.shape()[1]);
    if b.shape()[0] != k {
        return Err(BackendError::ShapeMismatch {
            expected: vec![k],
            got: b.shape().to_vec(),
        });
    }
    if out.shape() != [m] {
        return Err(BackendError::ShapeMismatch {
            expected: vec![m],
            got: out.shape().to_vec(),
        });
    }

    let x = b.as_f32()?;
    let out_data = out.as_f32_mut()?;
    let raw = a.data();

    fused_matvec_dispatch(a.dtype(), raw, x, out_data, m, k)
}

/// Vector-matrix multiplication: out = a @ b where a is 1D, b is 2D
///
/// Computes y = x @ W where x is `[k]` and W is `[k, n]`, giving y `[n]`
///
/// GGUF stores matrices in column-major order (`ne[0]` is contiguous).
/// For shape `[k, n]`, element (i, j) is at index i + j * k.
pub fn vec_mat(a: &Tensor, b: &Tensor, out: &mut Tensor) -> BackendResult<()> {
    check_dtype(a, DType::F32)?;
    check_dtype(b, DType::F32)?;
    check_dtype(out, DType::F32)?;

    if a.ndim() != 1 || b.ndim() != 2 {
        return Err(BackendError::InvalidArgument(
            "vec_mat requires 1D vector and 2D matrix".into(),
        ));
    }

    let k = a.shape()[0];
    let (k2, n) = (b.shape()[0], b.shape()[1]);

    if k != k2 {
        return Err(BackendError::ShapeMismatch {
            expected: vec![k],
            got: vec![k2],
        });
    }

    if out.shape() != [n] {
        return Err(BackendError::ShapeMismatch {
            expected: vec![n],
            got: out.shape().to_vec(),
        });
    }

    let a_data = a.as_f32()?;
    let b_data = b.as_f32()?;
    let out_data = out.as_f32_mut()?;

    // Compute y[j] = sum_i x[i] * W[i,j] for each j
    // GGUF column-major: W[i,j] is at index i + j * k
    out_data.par_iter_mut().enumerate().for_each(|(j, o)| {
        let mut sum = 0.0f32;
        for i in 0..k {
            sum += a_data[i] * b_data[i + j * k];
        }
        *o = sum;
    });

    Ok(())
}

/// Fused quantized vector-matrix multiply: out = x @ W
///
/// x is `[k]` f32, W is `[k, n]` quantized (GGUF column-major), out is `[n]` f32.
/// Each column of W is a contiguous sequence of quantized blocks.
pub fn vec_mat_q(a: &Tensor, b: &Tensor, out: &mut Tensor) -> BackendResult<()> {
    check_dtype(a, DType::F32)?;
    check_dtype(out, DType::F32)?;

    if a.ndim() != 1 || b.ndim() != 2 {
        return Err(BackendError::InvalidArgument(
            "vec_mat_q requires 1D vector and 2D quantized matrix".into(),
        ));
    }

    let k = a.shape()[0];
    let (k2, n) = (b.shape()[0], b.shape()[1]);

    if k != k2 {
        return Err(BackendError::ShapeMismatch {
            expected: vec![k],
            got: vec![k2],
        });
    }
    if out.shape() != [n] {
        return Err(BackendError::ShapeMismatch {
            expected: vec![n],
            got: out.shape().to_vec(),
        });
    }

    let x = a.as_f32()?;
    let out_data = out.as_f32_mut()?;
    let raw = b.data();

    fused_vecmat_dispatch(b.dtype(), raw, x, out_data, k, n)
}

// =============================================================================
// Fused Quantized Dispatch Helpers
// =============================================================================

/// Output rows per rayon task for a fused quantized matvec over `raw_len`
/// bytes of weights producing `rows` outputs.
///
/// The heuristic is "am I already on a rayon worker?". That is how the MoE
/// expert loop (`ExpertBank::forward_routed`, the batched-prefill fill)
/// runs each expert's matvecs — in parallel with the other experts' — and
/// there it batches rows so each task covers ~64 KiB of weights: one task
/// per ~0.5 µs row from several experts' matvecs at once made rayon's
/// work-stealing a third of compute time. Called from outside the pool (a
/// dense projection on the forward thread) it returns 1, leaving rayon's
/// adaptive split alone: measured on the same box, batching an isolated
/// 512x2048 Q4_K/Q8_0 matvec made it 1.25-2.3x slower.
///
/// It is a heuristic, not a guarantee that other work is in flight: a
/// matvec that runs on a worker alone (a single shared expert's projection,
/// or `vec_mat_q_pair`'s `rayon::join` halves) is batched too. Measured,
/// that case goes both ways by shape (~0.7-1.4x of the per-row split for a
/// single matvec) and the gate/up pair still beats the two sequential calls
/// it replaced. Each output is one dot product either way, so results never
/// depend on this.
fn min_rows_per_task(raw_len: usize, rows: usize) -> usize {
    if rayon::current_thread_index().is_none() {
        return 1;
    }
    const BYTES_PER_TASK: usize = 64 * 1024;
    let row_bytes = (raw_len / rows.max(1)).max(1);
    (BYTES_PER_TASK / row_bytes).clamp(1, 256)
}

/// Decode one weight row (`row` bytes of `dtype`, `out.len()` elements)
/// into `out` with the same per-block decoders `dequantize` uses. `false`
/// when `dtype` has no row decoder here, or the bytes are misaligned or
/// mis-sized for its blocks — the caller then takes the whole-matrix path.
fn decode_row(dtype: DType, row: &[u8], out: &mut [f32]) -> bool {
    if !row_decodable(dtype, row, out.len()) {
        return false;
    }
    fn blocks<B: bytemuck::Pod, const N: usize>(
        row: &[u8],
        out: &mut [f32],
        f: fn(&B, &mut [f32; N]),
    ) {
        let bs: &[B] = bytemuck::cast_slice(row);
        for (b, o) in bs.iter().zip(out.as_chunks_mut::<N>().0) {
            f(b, o);
        }
    }
    match dtype {
        DType::F16 | DType::BF16 => {
            for (o, c) in out.iter_mut().zip(row.as_chunks::<2>().0) {
                let bits = u16::from_le_bytes(*c);
                *o = if dtype == DType::F16 {
                    half::f16::from_bits(bits).to_f32()
                } else {
                    half::bf16::from_bits(bits).to_f32()
                };
            }
        }
        DType::Q4_1 => blocks::<BlockQ4_1, 32>(row, out, dequantize_q4_1),
        DType::Q5_0 => blocks::<BlockQ5_0, 32>(row, out, dequantize_q5_0),
        DType::Q5_1 => blocks::<BlockQ5_1, 32>(row, out, dequantize_q5_1),
        DType::Q8_1 => blocks::<BlockQ8_1, 32>(row, out, dequantize_q8_1),
        DType::MXFP4 => blocks::<BlockMxfp4, 32>(row, out, dequantize_mxfp4),
        DType::Q2K => blocks::<BlockQ2K, 256>(row, out, dequantize_q2_k),
        DType::Q3K => blocks::<BlockQ3K, 256>(row, out, dequantize_q3_k),
        DType::IQ2XXS => blocks::<BlockIQ2XXS, 256>(row, out, dequantize_iq2_xxs),
        _ => unreachable!("row_decodable accepts only the dtypes decoded above"),
    }
    true
}

/// Whether [`decode_row`] accepts a `row` of `len` elements of `dtype`: a
/// dtype it decodes, bytes aligned for and exactly filling that dtype's
/// blocks. Validation only — nothing is decoded.
fn row_decodable(dtype: DType, row: &[u8], len: usize) -> bool {
    fn fits<B: bytemuck::Pod, const N: usize>(row: &[u8], len: usize) -> bool {
        bytemuck::try_cast_slice::<u8, B>(row).is_ok_and(|bs| bs.len() * N == len)
    }
    match dtype {
        DType::F16 | DType::BF16 => row.len() == len * 2,
        DType::Q4_1 => fits::<BlockQ4_1, 32>(row, len),
        DType::Q5_0 => fits::<BlockQ5_0, 32>(row, len),
        DType::Q5_1 => fits::<BlockQ5_1, 32>(row, len),
        DType::Q8_1 => fits::<BlockQ8_1, 32>(row, len),
        DType::MXFP4 => fits::<BlockMxfp4, 32>(row, len),
        DType::Q2K => fits::<BlockQ2K, 256>(row, len),
        DType::Q3K => fits::<BlockQ3K, 256>(row, len),
        DType::IQ2XXS => fits::<BlockIQ2XXS, 256>(row, len),
        _ => false,
    }
}

/// Matvec over `out.len()` weight rows of `k` elements each, for a dtype
/// without a fused dot kernel: decode each row into a per-task scratch
/// buffer and `simd::dot_f32` it against `x`.
///
/// Replaces dequantizing the WHOLE matrix to a fresh f32 buffer (after
/// copying its raw bytes) on every call — for a streamed BF16 or MXFP4
/// expert that was a multi-MB allocation, copy and decode per projection
/// per token. Same decoders, same `dot_f32` (argument order kept via
/// `x_first`), so results are bit-identical to that path. `None` when a
/// row can't be decoded here (see `decode_row`); nothing has been written.
fn dot_decoded_rows(
    dtype: DType,
    raw: &[u8],
    x: &[f32],
    out: &mut [f32],
    k: usize,
    x_first: bool,
) -> Option<()> {
    use super::simd;
    let rows = out.len();
    if rows == 0 || k == 0 || !raw.len().is_multiple_of(rows) {
        return None;
    }
    let row_bytes = raw.len() / rows;
    // Validate the first row (no decode) so an unsupported dtype or a layout
    // mismatch is refused before any output is touched. Sizes are multiples
    // of alignment and `row_bytes` is a whole number of blocks, so if row 0
    // passes, every row does.
    if !row_decodable(dtype, &raw[..row_bytes], k) {
        return None;
    }
    let rows_per_task = min_rows_per_task(raw.len(), rows);
    let decode_chunk = |scratch: &mut [f32], c: usize, chunk: &mut [f32]| {
        for (r, o) in chunk.iter_mut().enumerate() {
            let j = c * rows_per_task + r;
            let ok = decode_row(dtype, &raw[j * row_bytes..][..row_bytes], scratch);
            // Never stale scratch in an output: row 0's validation implies
            // this, but it is checked, not assumed.
            assert!(ok, "every row decodes once the first one does");
            *o = if x_first {
                simd::dot_f32(x, scratch)
            } else {
                simd::dot_f32(scratch, x)
            };
        }
    };
    out.par_chunks_mut(rows_per_task)
        .enumerate()
        .for_each(|(c, chunk)| {
            DECODE_SCRATCH.with(|cell| match cell.try_borrow_mut() {
                Ok(mut buf) => {
                    // Every element is overwritten by `decode_row` before it
                    // is read, so stale contents from a previous call (or a
                    // previous dtype) never reach an output.
                    buf.resize(k, 0.0);
                    decode_chunk(&mut buf[..k], c, chunk);
                }
                Err(_) => {
                    // Defensive only, unreachable today: the borrow spans
                    // just `decode_row` + `dot_f32`, neither of which yields
                    // to rayon, so no other job can run on this thread (and
                    // reach this scratch) while it is held. Should that ever
                    // change, use a private buffer rather than share it.
                    let mut buf = vec![0.0f32; k];
                    decode_chunk(&mut buf, c, chunk);
                }
            });
        });
    Some(())
}

thread_local! {
    /// Per-thread row-decode buffer for [`dot_decoded_rows`], kept across
    /// calls (grown to the largest `k` seen) so a streamed BF16 / MXFP4
    /// expert's projections do not allocate and zero a `k`-float buffer per
    /// rayon task every token.
    static DECODE_SCRATCH: std::cell::RefCell<Vec<f32>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// Run `f` with `x`'s first `n` K-quant sub-block sums
/// ([`super::simd::kquant_x_sums`]): computed once per Q4_K/Q5_K matvec and
/// shared by every row's dot, instead of each row re-summing all of `x`.
///
/// The sums live on the stack for any `k` up to 32768 (`n <= 1024`) — no
/// heap allocation and no shared scratch to guard against re-entrancy;
/// only a larger input falls back to a heap buffer.
fn with_kquant_x_sums<R>(x: &[f32], n: usize, f: impl FnOnce(&[f32]) -> R) -> R {
    use super::simd;
    const STACK_SUMS: usize = 1024;
    if n <= STACK_SUMS {
        let mut buf = [0.0f32; STACK_SUMS];
        simd::kquant_x_sums(x, &mut buf[..n]);
        f(&buf[..n])
    } else {
        let mut buf = vec![0.0f32; n];
        simd::kquant_x_sums(x, &mut buf);
        f(&buf)
    }
}

/// Dispatch fused matvec (A @ x) over quantized row data.
/// Each of the `m` rows consists of `k/block_size` contiguous blocks.
fn fused_matvec_dispatch(
    dtype: DType,
    raw: &[u8],
    x: &[f32],
    out: &mut [f32],
    m: usize,
    k: usize,
) -> BackendResult<()> {
    use super::simd;

    // Coarser tasks only when nested inside another parallel loop (MoE
    // experts); see `min_rows_per_task`. Results never depend on it.
    let rows_per_task = min_rows_per_task(raw.len(), out.len());

    match dtype {
        DType::Q4_0 => {
            let all: &[BlockQ4_0] = bytemuck::cast_slice(raw);
            let bpc = k / 32;
            out.par_iter_mut()
                .with_min_len(rows_per_task)
                .enumerate()
                .for_each(|(i, o)| {
                    *o = simd::dot_q4_0(&all[i * bpc..(i + 1) * bpc], x);
                });
            Ok(())
        }
        DType::Q8_0 => {
            let all: &[BlockQ8_0] = bytemuck::cast_slice(raw);
            let bpc = k / 32;
            out.par_iter_mut()
                .with_min_len(rows_per_task)
                .enumerate()
                .for_each(|(i, o)| {
                    *o = simd::dot_q8_0(&all[i * bpc..(i + 1) * bpc], x);
                });
            Ok(())
        }
        DType::Q4K => {
            let all: &[BlockQ4K] = bytemuck::cast_slice(raw);
            let bpc = k / 256;
            with_kquant_x_sums(x, bpc * 8, |sums| {
                out.par_iter_mut()
                    .with_min_len(rows_per_task)
                    .enumerate()
                    .for_each(|(i, o)| {
                        *o = simd::dot_q4_k(&all[i * bpc..(i + 1) * bpc], x, sums);
                    });
            });
            Ok(())
        }
        DType::Q5K => {
            let all: &[BlockQ5K] = bytemuck::cast_slice(raw);
            let bpc = k / 256;
            with_kquant_x_sums(x, bpc * 8, |sums| {
                out.par_iter_mut()
                    .with_min_len(rows_per_task)
                    .enumerate()
                    .for_each(|(i, o)| {
                        *o = simd::dot_q5_k(&all[i * bpc..(i + 1) * bpc], x, sums);
                    });
            });
            Ok(())
        }
        DType::Q6K => {
            let all: &[BlockQ6K] = bytemuck::cast_slice(raw);
            let bpc = k / 256;
            out.par_iter_mut()
                .with_min_len(rows_per_task)
                .enumerate()
                .for_each(|(i, o)| {
                    *o = simd::dot_q6_k(&all[i * bpc..(i + 1) * bpc], x);
                });
            Ok(())
        }
        DType::Q8K => {
            let all: &[BlockQ8K] = bytemuck::cast_slice(raw);
            let bpc = k / 256;
            out.par_iter_mut()
                .with_min_len(rows_per_task)
                .enumerate()
                .for_each(|(i, o)| {
                    *o = simd::dot_q8_k(&all[i * bpc..(i + 1) * bpc], x);
                });
            Ok(())
        }
        _ => {
            if dot_decoded_rows(dtype, raw, x, out, k, false).is_some() {
                return Ok(());
            }
            let mut a_f32 = Tensor::zeros(vec![m, k], DType::F32);
            let a_tensor = Tensor::new(raw.to_vec(), vec![m, k], dtype)
                .map_err(|e| BackendError::InvalidArgument(format!("tensor rebuild: {e}")))?;
            dequantize(&a_tensor, &mut a_f32)?;
            let a_data = a_f32.as_f32()?;
            out.par_iter_mut()
                .with_min_len(rows_per_task)
                .enumerate()
                .for_each(|(i, o)| {
                    *o = simd::dot_f32(&a_data[i * k..(i + 1) * k], x);
                });
            Ok(())
        }
    }
}

/// Dispatch fused vecmat (x @ W) over quantized column data.
/// W is [k, n] in GGUF column-major: each of the `n` columns consists of
/// `k/block_size` contiguous blocks.
fn fused_vecmat_dispatch(
    dtype: DType,
    raw: &[u8],
    x: &[f32],
    out: &mut [f32],
    k: usize,
    n: usize,
) -> BackendResult<()> {
    use super::simd;

    // Coarser tasks only when nested inside another parallel loop (MoE
    // experts); see `min_rows_per_task`. Results never depend on it.
    let rows_per_task = min_rows_per_task(raw.len(), out.len());

    match dtype {
        DType::Q4_0 => {
            let all: &[BlockQ4_0] = bytemuck::cast_slice(raw);
            let bpc = k / 32;
            out.par_iter_mut()
                .with_min_len(rows_per_task)
                .enumerate()
                .for_each(|(j, o)| {
                    *o = simd::dot_q4_0(&all[j * bpc..(j + 1) * bpc], x);
                });
            Ok(())
        }
        DType::Q8_0 => {
            let all: &[BlockQ8_0] = bytemuck::cast_slice(raw);
            let bpc = k / 32;
            out.par_iter_mut()
                .with_min_len(rows_per_task)
                .enumerate()
                .for_each(|(j, o)| {
                    *o = simd::dot_q8_0(&all[j * bpc..(j + 1) * bpc], x);
                });
            Ok(())
        }
        DType::Q4K => {
            let all: &[BlockQ4K] = bytemuck::cast_slice(raw);
            let bpc = k / 256;
            with_kquant_x_sums(x, bpc * 8, |sums| {
                out.par_iter_mut()
                    .with_min_len(rows_per_task)
                    .enumerate()
                    .for_each(|(j, o)| {
                        *o = simd::dot_q4_k(&all[j * bpc..(j + 1) * bpc], x, sums);
                    });
            });
            Ok(())
        }
        DType::Q5K => {
            let all: &[BlockQ5K] = bytemuck::cast_slice(raw);
            let bpc = k / 256;
            with_kquant_x_sums(x, bpc * 8, |sums| {
                out.par_iter_mut()
                    .with_min_len(rows_per_task)
                    .enumerate()
                    .for_each(|(j, o)| {
                        *o = simd::dot_q5_k(&all[j * bpc..(j + 1) * bpc], x, sums);
                    });
            });
            Ok(())
        }
        DType::Q6K => {
            let all: &[BlockQ6K] = bytemuck::cast_slice(raw);
            let bpc = k / 256;
            out.par_iter_mut()
                .with_min_len(rows_per_task)
                .enumerate()
                .for_each(|(j, o)| {
                    *o = simd::dot_q6_k(&all[j * bpc..(j + 1) * bpc], x);
                });
            Ok(())
        }
        DType::Q8K => {
            let all: &[BlockQ8K] = bytemuck::cast_slice(raw);
            let bpc = k / 256;
            out.par_iter_mut()
                .with_min_len(rows_per_task)
                .enumerate()
                .for_each(|(j, o)| {
                    *o = simd::dot_q8_k(&all[j * bpc..(j + 1) * bpc], x);
                });
            Ok(())
        }
        _ => {
            if dot_decoded_rows(dtype, raw, x, out, k, true).is_some() {
                return Ok(());
            }
            let mut b_f32 = Tensor::zeros(vec![k, n], DType::F32);
            let b_tensor = Tensor::new(raw.to_vec(), vec![k, n], dtype)
                .map_err(|e| BackendError::InvalidArgument(format!("tensor rebuild: {e}")))?;
            dequantize(&b_tensor, &mut b_f32)?;
            vec_mat_f32_inner(x, b_f32.as_f32()?, out, k, n);
            Ok(())
        }
    }
}

fn vec_mat_f32_inner(x: &[f32], w: &[f32], out: &mut [f32], k: usize, n: usize) {
    use super::simd;
    out.par_iter_mut().enumerate().for_each(|(j, o)| {
        *o = simd::dot_f32(x, &w[j * k..(j + 1) * k]);
    });
    let _ = n;
}

// =============================================================================
// Position Embeddings
// =============================================================================

/// Apply Rotary Position Embedding (RoPE) to query and key tensors
///
/// RoPE applies rotation in 2D subspaces of the embedding based on position.
/// This enables the model to learn relative positions through the attention mechanism.
///
/// # Arguments
/// * `q` - Query tensor, modified in place. Shape: [num_heads, seq_len, head_dim]
/// * `k` - Key tensor, modified in place. Shape: [num_kv_heads, seq_len, head_dim]
/// * `pos` - Starting position in the sequence
/// * `freq_base` - Base frequency (typically 10000.0)
/// * `freq_scale` - Frequency scale factor (typically 1.0)
pub fn rope(
    q: &mut Tensor,
    k: &mut Tensor,
    pos: usize,
    freq_base: f32,
    freq_scale: f32,
    use_neox: bool,
) -> BackendResult<()> {
    check_dtype(q, DType::F32)?;
    check_dtype(k, DType::F32)?;

    if q.ndim() != 3 || k.ndim() != 3 {
        return Err(BackendError::InvalidArgument(
            "RoPE requires 3D tensors [num_heads, seq_len, head_dim]".into(),
        ));
    }

    // Capture shape values before mutable borrow
    let (q_num_heads, q_seq_len, q_head_dim) = (q.shape()[0], q.shape()[1], q.shape()[2]);
    let (k_num_kv_heads, k_seq_len, k_head_dim) = (k.shape()[0], k.shape()[1], k.shape()[2]);

    if k_seq_len != q_seq_len || k_head_dim != q_head_dim {
        return Err(BackendError::InvalidArgument(
            "Q and K must have same seq_len and head_dim".into(),
        ));
    }

    // Apply RoPE to Q
    {
        let q_data = q.as_f32_mut()?;
        apply_rope_to_tensor(
            q_data,
            q_num_heads,
            q_seq_len,
            q_head_dim,
            pos,
            freq_base,
            freq_scale,
            use_neox,
        );
    }

    // Apply RoPE to K
    {
        let k_data = k.as_f32_mut()?;
        apply_rope_to_tensor(
            k_data,
            k_num_kv_heads,
            k_seq_len,
            k_head_dim,
            pos,
            freq_base,
            freq_scale,
            use_neox,
        );
    }

    Ok(())
}

/// Internal function to apply RoPE to a tensor
///
/// Supports two RoPE styles:
/// - LLaMA/Standard (Normal RoPE): consecutive pairs (x[2i], x[2i+1])
/// - NeoX (NeoX RoPE): first half paired with second half (x[i], x[i+d/2])
///
/// Qwen2 uses NeoX style RoPE.
#[allow(clippy::too_many_arguments)]
fn apply_rope_to_tensor(
    data: &mut [f32],
    num_heads: usize,
    seq_len: usize,
    head_dim: usize,
    pos: usize,
    freq_base: f32,
    freq_scale: f32,
    use_neox: bool,
) {
    let half_dim = head_dim / 2;

    // Compute the rotation frequency for each dimension once; it depends only
    // on the dimension index. Frequency decreases as dimension index increases.
    let freqs: Vec<f32> = (0..half_dim)
        .map(|i| 1.0 / freq_base.powf((2 * i) as f32 / head_dim as f32))
        .collect();
    let mut cos_table = vec![0.0f32; half_dim];
    let mut sin_table = vec![0.0f32; half_dim];

    for s in 0..seq_len {
        // For linear scaling, positions are divided by the scale factor
        // (e.g., if scale_linear=4.0, position 4 becomes 1)
        let position = (pos + s) as f32 / freq_scale;

        // theta/cos/sin depend only on (position, i); compute once per
        // position and reuse across all heads.
        for i in 0..half_dim {
            let theta = position * freqs[i];
            cos_table[i] = theta.cos();
            sin_table[i] = theta.sin();
        }

        for head in 0..num_heads {
            let head_offset = head * seq_len * head_dim + s * head_dim;

            for i in 0..half_dim {
                let cos_theta = cos_table[i];
                let sin_theta = sin_table[i];

                if use_neox {
                    // NeoX style: pairs are (i, i+half_dim)
                    let idx0 = head_offset + i;
                    let idx1 = head_offset + i + half_dim;

                    let x0 = data[idx0];
                    let x1 = data[idx1];

                    // Apply rotation
                    data[idx0] = x0 * cos_theta - x1 * sin_theta;
                    data[idx1] = x0 * sin_theta + x1 * cos_theta;
                } else {
                    // Normal/LLaMA style: consecutive pairs (2i, 2i+1)
                    let idx0 = head_offset + 2 * i;
                    let idx1 = head_offset + 2 * i + 1;

                    let x0 = data[idx0];
                    let x1 = data[idx1];

                    // Apply rotation
                    data[idx0] = x0 * cos_theta - x1 * sin_theta;
                    data[idx1] = x0 * sin_theta + x1 * cos_theta;
                }
            }
        }
    }
}

// =============================================================================
// Attention Operations
// =============================================================================

/// Compute causal self-attention
///
/// Computes: softmax(Q @ K^T / scale) @ V with causal masking
///
/// # Arguments
/// * `q` - Query tensor [num_heads, seq_len, head_dim]
/// * `k` - Key tensor [num_kv_heads, kv_len, head_dim]
/// * `v` - Value tensor [num_kv_heads, kv_len, head_dim]
/// * `out` - Output tensor [num_heads, seq_len, head_dim]
/// * `scale` - Attention scale factor (typically 1/sqrt(head_dim))
pub fn attention(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    out: &mut Tensor,
    scale: f32,
) -> BackendResult<()> {
    check_dtype(q, DType::F32)?;
    check_dtype(k, DType::F32)?;
    check_dtype(v, DType::F32)?;
    check_dtype(out, DType::F32)?;

    if q.ndim() != 3 || k.ndim() != 3 || v.ndim() != 3 {
        return Err(BackendError::InvalidArgument(
            "Attention requires 3D tensors".into(),
        ));
    }

    let q_shape = q.shape();
    let k_shape = k.shape();
    let v_shape = v.shape();

    let num_heads = q_shape[0];
    let seq_len = q_shape[1];
    let head_dim = q_shape[2];
    let num_kv_heads = k_shape[0];
    let kv_len = k_shape[1];

    if k_shape[2] != head_dim
        || v_shape[0] != num_kv_heads
        || v_shape[1] != kv_len
        || v_shape[2] != head_dim
    {
        return Err(BackendError::InvalidArgument(
            "Attention tensor dimension mismatch".into(),
        ));
    }

    // Handle Grouped Query Attention (GQA): num_heads may be > num_kv_heads
    let num_queries_per_kv = num_heads / num_kv_heads;

    let q_data = q.as_f32()?;
    let k_data = k.as_f32()?;
    let v_data = v.as_f32()?;
    let out_data = out.as_f32_mut()?;

    // Process each head
    for head in 0..num_heads {
        let kv_head = head / num_queries_per_kv; // Map to KV head for GQA

        for s in 0..seq_len {
            // Compute attention scores for this query position
            let q_offset = head * seq_len * head_dim + s * head_dim;
            let q_vec = &q_data[q_offset..q_offset + head_dim];

            // Attention scores: Q @ K^T
            let mut scores = vec![0.0f32; kv_len];
            for (kv_pos, score) in scores.iter_mut().enumerate() {
                // Causal mask: only attend to positions <= current position
                // For inference: current query is at position (kv_len - seq_len + s)
                let q_abs_pos = kv_len.saturating_sub(seq_len) + s;
                if kv_pos > q_abs_pos {
                    *score = f32::NEG_INFINITY;
                    continue;
                }

                let k_offset = kv_head * kv_len * head_dim + kv_pos * head_dim;
                let k_vec = &k_data[k_offset..k_offset + head_dim];

                // Dot product
                let mut dot = 0.0f32;
                for d in 0..head_dim {
                    dot += q_vec[d] * k_vec[d];
                }
                *score = dot * scale;
            }

            // Softmax on scores
            let max_score = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0f32;
            for score in &mut scores {
                *score = (*score - max_score).exp();
                sum += *score;
            }
            let inv_sum = 1.0 / sum;
            for score in &mut scores {
                *score *= inv_sum;
            }

            // Weighted sum of values
            let out_offset = head * seq_len * head_dim + s * head_dim;
            let out_vec = &mut out_data[out_offset..out_offset + head_dim];
            out_vec.fill(0.0);

            for (kv_pos, &score_val) in scores.iter().enumerate() {
                if score_val > 0.0 {
                    let v_offset = kv_head * kv_len * head_dim + kv_pos * head_dim;
                    let v_vec = &v_data[v_offset..v_offset + head_dim];

                    for d in 0..head_dim {
                        out_vec[d] += score_val * v_vec[d];
                    }
                }
            }
        }
    }

    Ok(())
}

// =============================================================================
// Cached KV Attention (zero-copy from KV cache)
// =============================================================================

/// Compute causal self-attention reading K/V directly from cache tensors.
///
/// K/V cache layout: `[num_kv_heads, max_seq_len, head_dim]`.
/// Only the first `kv_len` positions are valid.  This avoids allocating +
/// copying a contiguous `[num_kv_heads, kv_len, head_dim]` tensor on every
/// token, which previously caused O(n²) total memory traffic during prefill.
///
/// Optimizations:
/// - SIMD dot products (AVX2/AVX-512/NEON) for Q·K^T and V accumulation
/// - SIMD softmax with vectorized normalization pass
/// - SIMD AXPY for weighted V accumulation
/// - Rayon parallelism across attention heads
pub fn attention_cached(
    q: &Tensor,
    k_cache: &Tensor,
    v_cache: &Tensor,
    out: &mut Tensor,
    scale: f32,
    kv_len: usize,
) -> BackendResult<()> {
    check_dtype(q, DType::F32)?;
    check_dtype(k_cache, DType::F32)?;
    check_dtype(v_cache, DType::F32)?;
    check_dtype(out, DType::F32)?;

    let q_shape = q.shape();
    let k_shape = k_cache.shape();

    let num_heads = q_shape[0];
    let head_dim = q_shape[2];
    let num_kv_heads = k_shape[0];
    let max_seq_len = k_shape[1];

    let num_queries_per_kv = num_heads / num_kv_heads;

    let q_data = q.as_f32()?;
    let k_data = k_cache.as_f32()?;
    let v_data = v_cache.as_f32()?;
    let out_data = out.as_f32_mut()?;

    let head_stride = max_seq_len * head_dim;

    out_data[..num_heads * head_dim]
        .par_chunks_mut(head_dim)
        .enumerate()
        .for_each(|(head, out_vec)| {
            let kv_head = head / num_queries_per_kv;
            let q_vec = &q_data[head * head_dim..(head + 1) * head_dim];
            let k_base = kv_head * head_stride;
            let v_base = kv_head * head_stride;

            let mut scores = vec![0.0f32; kv_len];

            for (kv_pos, score) in scores.iter_mut().enumerate() {
                let k_vec =
                    &k_data[k_base + kv_pos * head_dim..k_base + kv_pos * head_dim + head_dim];
                *score = super::simd::dot_f32(q_vec, k_vec) * scale;
            }

            super::simd::softmax_inplace(&mut scores);

            out_vec.fill(0.0);
            for (kv_pos, &score_val) in scores.iter().enumerate() {
                if score_val > 1e-8 {
                    let v_vec =
                        &v_data[v_base + kv_pos * head_dim..v_base + kv_pos * head_dim + head_dim];
                    super::simd::axpy_f32(score_val, v_vec, out_vec);
                }
            }
        });

    Ok(())
}

// =============================================================================
// Helper Functions
// =============================================================================

fn check_same_shape(a: &Tensor, b: &Tensor) -> BackendResult<()> {
    if a.shape() != b.shape() {
        return Err(BackendError::ShapeMismatch {
            expected: a.shape().to_vec(),
            got: b.shape().to_vec(),
        });
    }
    Ok(())
}

fn check_dtype(t: &Tensor, expected: DType) -> BackendResult<()> {
    if t.dtype() != expected {
        return Err(BackendError::DTypeMismatch {
            expected,
            got: t.dtype(),
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Above 32768 inputs (`n > 1024` sub-blocks) the K-quant sums move off
    /// the stack to a heap buffer; both paths hand `f` exactly
    /// `kquant_x_sums`' result.
    #[test]
    fn kquant_x_sums_heap_fallback_matches_the_direct_sums() {
        for n in [1024usize, 1025, 1100] {
            let x: Vec<f32> = (0..n * 32)
                .map(|i| ((i % 97) as f32 - 48.0) * 0.01)
                .collect();
            let mut direct = vec![0.0f32; n];
            crate::backend::cpu::simd::kquant_x_sums(&x, &mut direct);
            let got = with_kquant_x_sums(&x, n, |sums| sums.to_vec());
            assert_eq!(got, direct, "n = {n}");
        }
    }

    /// The same bit-identity, through the BATCHED task split: run on a rayon
    /// worker (as inside the MoE expert loop) with rows wide enough that
    /// each task covers several rows and the last chunk is ragged — the
    /// libtest thread alone only ever sees one-row tasks. BF16 exercises the
    /// decoded-row path's multi-row indexing; a Q4_K matrix exercises the
    /// fused-kernel dispatch under the same batching, compared bit-for-bit
    /// against the same call made off the pool (one-row tasks).
    #[test]
    fn batched_row_tasks_are_bit_identical_inside_a_worker() {
        let (k, rows) = (8192usize, 37usize); // BF16: 16 KiB rows
        let raw: Vec<u8> = (0..k * rows)
            .flat_map(|i| {
                half::bf16::from_f32(((i * 7919 % 1000) as f32 - 500.0) * 1e-3)
                    .to_bits()
                    .to_le_bytes()
            })
            .collect();
        let x: Vec<f32> = (0..k)
            .map(|i| ((i * 31 % 17) as f32 - 8.0) * 0.125)
            .collect();
        let w = Tensor::new(raw.clone(), vec![k, rows], DType::BF16).unwrap();
        let mut w_f32 = Tensor::zeros(vec![k, rows], DType::F32);
        dequantize(&w, &mut w_f32).unwrap();
        let wf = w_f32.as_f32().unwrap().to_vec();
        let xt = Tensor::from_f32(&x, vec![k]).unwrap();
        // Q4_K: finite scales, varied quants; reference computed off the
        // pool (one-row tasks).
        let mut q4k: Vec<u8> = (0..DType::Q4K.size_for_elements(k * rows))
            .map(|i| (i * 131 % 251) as u8)
            .collect();
        for blk in q4k
            .as_chunks_mut::<{ crate::tensor::quant::BlockQ4K::TYPE_SIZE }>()
            .0
        {
            blk[..2].copy_from_slice(&half::f16::from_f32(0.01).to_bits().to_le_bytes());
            blk[2..4].copy_from_slice(&half::f16::from_f32(0.005).to_bits().to_le_bytes());
        }
        let wq = Tensor::new(q4k.clone(), vec![k, rows], DType::Q4K).unwrap();
        let mut q_ref = Tensor::zeros(vec![rows], DType::F32);
        vec_mat_q(&xt, &wq, &mut q_ref).unwrap();
        rayon::scope(|sc| {
            sc.spawn(|_| {
                let per_task = min_rows_per_task(raw.len(), rows);
                assert!(per_task > 1, "the batched split must engage on a worker");
                assert_ne!(rows % per_task, 0, "the last chunk must be ragged");
                let mut out = Tensor::zeros(vec![rows], DType::F32);
                vec_mat_q(&xt, &w, &mut out).unwrap();
                let mut out2 = vec![0.0f32; rows];
                fused_matvec_dispatch(DType::BF16, &raw, &x, &mut out2, rows, k).unwrap();
                assert!(
                    min_rows_per_task(q4k.len(), rows) > 1,
                    "the Q4_K matvec must batch too"
                );
                let mut q_out = Tensor::zeros(vec![rows], DType::F32);
                vec_mat_q(&xt, &wq, &mut q_out).unwrap();
                for (j, (a, b)) in q_out
                    .as_f32()
                    .unwrap()
                    .iter()
                    .zip(q_ref.as_f32().unwrap())
                    .enumerate()
                {
                    assert_eq!(a.to_bits(), b.to_bits(), "Q4_K row {j}");
                }
                for j in 0..rows {
                    let row = &wf[j * k..(j + 1) * k];
                    let want = super::super::simd::dot_f32(&x, row);
                    assert_eq!(
                        out.as_f32().unwrap()[j].to_bits(),
                        want.to_bits(),
                        "vec_mat row {j}"
                    );
                    let want2 = super::super::simd::dot_f32(row, &x);
                    assert_eq!(out2[j].to_bits(), want2.to_bits(), "matvec row {j}");
                }
            });
        });
    }

    /// The row-streaming path for dtypes without a fused dot kernel is
    /// bit-identical to dequantizing the whole matrix first (the path it
    /// replaced), in both orientations.
    #[test]
    fn decoded_row_matvec_is_bit_identical_to_whole_matrix_dequant() {
        let mut state = 0x2545_F491_4F6C_DD1Du64;
        let mut byte = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 24) as u8
        };
        for dtype in [
            DType::BF16,
            DType::F16,
            DType::MXFP4,
            DType::Q4_1,
            DType::Q5_0,
            DType::Q5_1,
            DType::Q8_1,
            DType::Q2K,
            DType::Q3K,
            DType::IQ2XXS,
        ] {
            let (k, rows) = (512usize, 37usize);
            let mut raw: Vec<u8> = (0..dtype.size_for_elements(k * rows))
                .map(|_| byte())
                .collect();
            if matches!(dtype, DType::BF16 | DType::F16) {
                // Keep half values finite so the comparison is meaningful.
                for c in raw.as_chunks_mut::<2>().0 {
                    c[1] &= 0x3F;
                }
            }
            let x: Vec<f32> = (0..k).map(|i| ((i * 7 % 13) as f32 - 6.0) * 0.25).collect();
            let w = Tensor::new(raw.clone(), vec![k, rows], dtype).unwrap();
            let mut w_f32 = Tensor::zeros(vec![k, rows], DType::F32);
            dequantize(&w, &mut w_f32).unwrap();
            let wf = w_f32.as_f32().unwrap();

            // vec_mat_q orientation: dot_f32(x, row).
            let xt = Tensor::from_f32(&x, vec![k]).unwrap();
            let mut out = Tensor::zeros(vec![rows], DType::F32);
            vec_mat_q(&xt, &w, &mut out).unwrap();
            for (j, &o) in out.as_f32().unwrap().iter().enumerate() {
                let want = super::super::simd::dot_f32(&x, &wf[j * k..(j + 1) * k]);
                assert_eq!(o.to_bits(), want.to_bits(), "{dtype:?} vec_mat row {j}");
            }

            // matvec orientation: dot_f32(row, x).
            let mut out2 = vec![0.0f32; rows];
            fused_matvec_dispatch(dtype, &raw, &x, &mut out2, rows, k).unwrap();
            for (j, &o) in out2.iter().enumerate() {
                let want = super::super::simd::dot_f32(&wf[j * k..(j + 1) * k], &x);
                assert_eq!(o.to_bits(), want.to_bits(), "{dtype:?} matvec row {j}");
            }
        }
    }

    /// The fused quantized dispatch (`matvec_q` / `vec_mat_q`) against an
    /// independent f64 reference, in both orientations, for every dtype with
    /// a fused kernel arm that the generic path does not cover. Several
    /// blocks per row and several rows make per-row slicing (`i * bpc`), the
    /// K-quant sub-block sums (`with_kquant_x_sums(x, bpc * 8, ..)`, shared
    /// by every row) and the per-orientation arms observable: a slip there
    /// still agrees with itself, but not with dequantize-then-dot.
    ///
    /// Tolerance: |got - ref| <= sum|w*x| * 1e-6 + 1e-6, the same bound as
    /// the per-kernel tests in `simd.rs`. It holds here (debug and release)
    /// even though each row reduces 768 products across 3-24 blocks and the
    /// K-quant kernels compute `d*sc*sum(q*x) - dmin*m*sum(x)` per sub-block:
    /// the f32 rounding stays well under ~8 ulp of the magnitude, while any
    /// plumbing slip moves a row by O(1) of its magnitude.
    #[test]
    fn fused_quant_dispatch_matches_f64_dequant_reference_both_orientations() {
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let (m, k) = (5usize, 768usize);
        // Nonzero mean so the K-quant `dmin * m * sum(x)` term matters.
        let x: Vec<f32> = (0..k)
            .map(|_| ((next() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 0.7)
            .collect();
        for dtype in [DType::Q4_0, DType::Q8_0, DType::Q4K, DType::Q5K, DType::Q6K] {
            let mut raw: Vec<u8> = (0..dtype.size_for_elements(k * m))
                .map(|_| (next() >> 24) as u8)
                .collect();
            let scale = |next: &mut dyn FnMut() -> u64| {
                half::f16::from_f32(0.002 + ((next() >> 56) as f32) * 1e-4)
                    .to_bits()
                    .to_le_bytes()
            };
            // Overwrite the f16 scale fields with finite, varied values.
            match dtype {
                DType::Q4_0 => {
                    for blk in raw.as_chunks_mut::<{ BlockQ4_0::TYPE_SIZE }>().0 {
                        blk[..2].copy_from_slice(&scale(&mut next));
                    }
                }
                DType::Q8_0 => {
                    for blk in raw.as_chunks_mut::<{ BlockQ8_0::TYPE_SIZE }>().0 {
                        blk[..2].copy_from_slice(&scale(&mut next));
                    }
                }
                DType::Q4K => {
                    for blk in raw.as_chunks_mut::<{ BlockQ4K::TYPE_SIZE }>().0 {
                        blk[..2].copy_from_slice(&scale(&mut next));
                        blk[2..4].copy_from_slice(&scale(&mut next));
                    }
                }
                DType::Q5K => {
                    for blk in raw.as_chunks_mut::<{ BlockQ5K::TYPE_SIZE }>().0 {
                        blk[..2].copy_from_slice(&scale(&mut next));
                        blk[2..4].copy_from_slice(&scale(&mut next));
                    }
                }
                DType::Q6K => {
                    for blk in raw.as_chunks_mut::<{ BlockQ6K::TYPE_SIZE }>().0 {
                        blk[208..210].copy_from_slice(&scale(&mut next));
                    }
                }
                _ => unreachable!(),
            }

            // Reference: dequantize every block with the crate's
            // `dequantize_*`, row r = outputs r, element order = k.
            let mut wf = vec![0.0f32; m * k];
            match dtype {
                DType::Q4_0 => {
                    let blocks: &[BlockQ4_0] = bytemuck::cast_slice(&raw);
                    for (b, o) in blocks.iter().zip(wf.as_chunks_mut::<32>().0) {
                        dequantize_q4_0(b, o);
                    }
                }
                DType::Q8_0 => {
                    let blocks: &[BlockQ8_0] = bytemuck::cast_slice(&raw);
                    for (b, o) in blocks.iter().zip(wf.as_chunks_mut::<32>().0) {
                        dequantize_q8_0(b, o);
                    }
                }
                DType::Q4K => {
                    let blocks: &[BlockQ4K] = bytemuck::cast_slice(&raw);
                    for (b, o) in blocks.iter().zip(wf.as_chunks_mut::<256>().0) {
                        dequantize_q4_k(b, o);
                    }
                }
                DType::Q5K => {
                    let blocks: &[BlockQ5K] = bytemuck::cast_slice(&raw);
                    for (b, o) in blocks.iter().zip(wf.as_chunks_mut::<256>().0) {
                        dequantize_q5_k(b, o);
                    }
                }
                DType::Q6K => {
                    let blocks: &[BlockQ6K] = bytemuck::cast_slice(&raw);
                    for (b, o) in blocks.iter().zip(wf.as_chunks_mut::<256>().0) {
                        dequantize_q6_k(b, o);
                    }
                }
                _ => unreachable!(),
            }
            assert!(wf.iter().all(|v| v.is_finite()), "{dtype:?} weights finite");

            let xt = Tensor::from_f32(&x, vec![k]).unwrap();
            // matvec_q: A is [m, k], row i holds output i's k/bs blocks.
            let a = Tensor::new(raw.clone(), vec![m, k], dtype).unwrap();
            let mut mv = Tensor::zeros(vec![m], DType::F32);
            matvec_q(&a, &xt, &mut mv).unwrap();
            // vec_mat_q: W is GGUF [k, n] (`ne[0] = k` contiguous), the
            // same bytes with column j holding output j's blocks.
            let w = Tensor::new(raw.clone(), vec![k, m], dtype).unwrap();
            let mut vm = Tensor::zeros(vec![m], DType::F32);
            vec_mat_q(&xt, &w, &mut vm).unwrap();

            for r in 0..m {
                let row = &wf[r * k..(r + 1) * k];
                let (mut want, mut mag) = (0.0f64, 0.0f64);
                for (&wi, &xi) in row.iter().zip(&x) {
                    let p = f64::from(wi) * f64::from(xi);
                    want += p;
                    mag += p.abs();
                }
                let tol = mag * 1e-6 + 1e-6;
                for (name, got) in [
                    ("matvec_q", mv.as_f32().unwrap()[r]),
                    ("vec_mat_q", vm.as_f32().unwrap()[r]),
                ] {
                    let err = (f64::from(got) - want).abs();
                    assert!(
                        err <= tol,
                        "{dtype:?} {name} row {r}: got {got}, want {want}, err {err:e}, tol {tol:e}"
                    );
                }
            }
        }
    }

    /// Deterministic probe vector spanning several SIMD chunks + a remainder.
    fn simd_probe(n: usize) -> Vec<f32> {
        (0..n)
            .map(|i| ((i as f32) * 0.41).cos() * 2.0 + 0.3)
            .collect()
    }

    /// `add/mul/scale_f32_simd` have no `else` arm on x86_64, so on a host
    /// without AVX2 the scalar helper is the only implementation that runs —
    /// and before this fix there was none, leaving the output buffer at its
    /// prior contents (silently wrong logits, no error). CI/dev hardware all
    /// has SIMD, so the fallback is only reachable from a direct call: these
    /// tests do that and pin it to the dispatcher's SIMD result.
    #[test]
    fn scalar_elementwise_fallbacks_match_the_simd_dispatchers() {
        const N: usize = 37;
        let (a, b) = (
            simd_probe(N),
            simd_probe(N).iter().rev().copied().collect::<Vec<_>>(),
        );

        // NaN, not 0.0: NaN is the sentinel a no-op dispatcher leaves behind,
        // so prefilling with 0.0 would make the finiteness guard below pass
        // for a dispatcher that wrote nothing at all.
        let mut simd_add = vec![f32::NAN; N];
        add_f32_simd(&a, &b, &mut simd_add);
        let mut scalar_add = vec![f32::NAN; N];
        add_f32_scalar(&a, &b, &mut scalar_add);
        assert_eq!(scalar_add, simd_add, "add_f32_scalar must match SIMD");

        let mut simd_mul = vec![f32::NAN; N];
        mul_f32_simd(&a, &b, &mut simd_mul);
        let mut scalar_mul = vec![f32::NAN; N];
        mul_f32_scalar(&a, &b, &mut scalar_mul);
        assert_eq!(scalar_mul, simd_mul, "mul_f32_scalar must match SIMD");

        let mut simd_scale = vec![f32::NAN; N];
        scale_f32_simd(&a, -1.75, &mut simd_scale);
        let mut scalar_scale = vec![f32::NAN; N];
        scale_f32_scalar(&a, -1.75, &mut scalar_scale);
        assert_eq!(scalar_scale, simd_scale, "scale_f32_scalar must match SIMD");

        // Regression guard for the silent no-op: every dispatcher must have
        // written the whole buffer, never left the NaN sentinel behind.
        for (name, v) in [
            ("add", &simd_add),
            ("mul", &simd_mul),
            ("scale", &simd_scale),
        ] {
            assert!(
                v.iter().all(|x| x.is_finite()),
                "{name}_f32_simd left the output buffer unwritten"
            );
        }
    }

    #[test]
    fn test_add() {
        let a = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], vec![4]).unwrap();
        let b = Tensor::from_f32(&[10.0, 20.0, 30.0, 40.0], vec![4]).unwrap();
        let mut out = Tensor::zeros(vec![4], DType::F32);

        add(&a, &b, &mut out).unwrap();

        let result = out.as_f32().unwrap();
        assert_eq!(result, &[11.0, 22.0, 33.0, 44.0]);
    }

    /// vec_mat_q must accept half-precision (F16/BF16) weight matrices so
    /// unquantized bf16 GGUFs (e.g. mamba2 checkpoints) run without a
    /// per-tensor conversion hack. Layout matches vec_mat: W[i,j] = data[i + j*k].
    #[test]
    fn test_vec_mat_q_half_precision() {
        let x = Tensor::from_f32(&[1.0, 2.0], vec![2]).unwrap();
        // W (k=2, n=3): columns contiguous. Expected out[j] = x . W[:,j]
        let w_f32: [f32; 6] = [0.5, -1.0, 2.0, 0.25, -0.75, 1.5];
        let expected = [0.5 - 2.0, 2.0 + 0.5, -0.75 + 3.0];

        let bf16_bytes: Vec<u8> = w_f32
            .iter()
            .flat_map(|&v| half::bf16::from_f32(v).to_le_bytes())
            .collect();
        let w_bf16 = Tensor::new(bf16_bytes, vec![2, 3], DType::BF16).unwrap();
        let mut out = Tensor::zeros(vec![3], DType::F32);
        vec_mat_q(&x, &w_bf16, &mut out).unwrap();
        for (j, (&g, &e)) in out
            .as_f32()
            .unwrap()
            .iter()
            .zip(expected.iter())
            .enumerate()
        {
            assert!((g - e).abs() < 0.05, "bf16 out[{j}]: got {g}, expected {e}");
        }

        let f16_bytes: Vec<u8> = w_f32
            .iter()
            .flat_map(|&v| half::f16::from_f32(v).to_le_bytes())
            .collect();
        let w_f16 = Tensor::new(f16_bytes, vec![2, 3], DType::F16).unwrap();
        let mut out = Tensor::zeros(vec![3], DType::F32);
        vec_mat_q(&x, &w_f16, &mut out).unwrap();
        for (j, (&g, &e)) in out
            .as_f32()
            .unwrap()
            .iter()
            .zip(expected.iter())
            .enumerate()
        {
            assert!((g - e).abs() < 0.05, "f16 out[{j}]: got {g}, expected {e}");
        }
    }

    #[test]
    fn test_mul() {
        let a = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], vec![4]).unwrap();
        let b = Tensor::from_f32(&[2.0, 3.0, 4.0, 5.0], vec![4]).unwrap();
        let mut out = Tensor::zeros(vec![4], DType::F32);

        mul(&a, &b, &mut out).unwrap();

        let result = out.as_f32().unwrap();
        assert_eq!(result, &[2.0, 6.0, 12.0, 20.0]);
    }

    #[test]
    fn test_scale() {
        let a = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], vec![4]).unwrap();
        let mut out = Tensor::zeros(vec![4], DType::F32);

        scale(&a, 2.5, &mut out).unwrap();

        let result = out.as_f32().unwrap();
        assert_eq!(result, &[2.5, 5.0, 7.5, 10.0]);
    }

    #[test]
    fn test_silu() {
        let x = Tensor::from_f32(&[0.0, 1.0, -1.0, 2.0], vec![4]).unwrap();
        let mut out = Tensor::zeros(vec![4], DType::F32);

        silu(&x, &mut out).unwrap();

        let result = out.as_f32().unwrap();
        // SiLU(0) = 0
        assert!((result[0] - 0.0).abs() < 1e-6);
        // SiLU(1) ≈ 0.731
        assert!((result[1] - 0.731).abs() < 0.01);
        // SiLU(-1) ≈ -0.269
        assert!((result[2] - (-0.269)).abs() < 0.01);
    }

    #[test]
    fn test_softmax() {
        let x = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], vec![4]).unwrap();
        let mut out = Tensor::zeros(vec![4], DType::F32);

        softmax(&x, &mut out).unwrap();

        let result = out.as_f32().unwrap();
        // Sum should be 1.0
        let sum: f32 = result.iter().sum();
        assert!((sum - 1.0).abs() < 1e-6);
        // Values should be monotonically increasing
        assert!(result[0] < result[1]);
        assert!(result[1] < result[2]);
        assert!(result[2] < result[3]);
    }

    #[test]
    fn test_rms_norm() {
        let x = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], vec![4]).unwrap();
        let weight = Tensor::from_f32(&[1.0, 1.0, 1.0, 1.0], vec![4]).unwrap();
        let mut out = Tensor::zeros(vec![4], DType::F32);

        rms_norm(&x, &weight, 1e-5, &mut out).unwrap();

        let result = out.as_f32().unwrap();
        // RMS of [1,2,3,4] = sqrt(30/4) ≈ 2.74
        // So output ≈ [0.37, 0.73, 1.10, 1.46]
        assert!((result[0] - 0.365).abs() < 0.01);
        assert!((result[3] - 1.46).abs() < 0.01);
    }

    #[test]
    fn test_matmul() {
        // 2x3 @ 3x2 = 2x2
        let a = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![2, 3]).unwrap();
        let b = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![3, 2]).unwrap();
        let mut out = Tensor::zeros(vec![2, 2], DType::F32);

        matmul(&a, &b, &mut out).unwrap();

        let result = out.as_f32().unwrap();
        // [[1,2,3], [4,5,6]] @ [[1,2], [3,4], [5,6]]
        // = [[1*1+2*3+3*5, 1*2+2*4+3*6], [4*1+5*3+6*5, 4*2+5*4+6*6]]
        // = [[22, 28], [49, 64]]
        assert_eq!(result, &[22.0, 28.0, 49.0, 64.0]);
    }

    #[test]
    fn test_matvec() {
        // 3x4 @ 4 = 3
        let a = Tensor::from_f32(
            &[
                1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0,
            ],
            vec![3, 4],
        )
        .unwrap();
        let b = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], vec![4]).unwrap();
        let mut out = Tensor::zeros(vec![3], DType::F32);

        matvec(&a, &b, &mut out).unwrap();

        let result = out.as_f32().unwrap();
        // [1,2,3,4] · [1,2,3,4] = 30
        // [5,6,7,8] · [1,2,3,4] = 70
        // [9,10,11,12] · [1,2,3,4] = 110
        assert_eq!(result, &[30.0, 70.0, 110.0]);
    }

    #[test]
    fn test_rope() {
        // Create Q and K tensors with shape [2 heads, 1 seq, 4 head_dim]
        let q_data: Vec<f32> = vec![1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0];
        let k_data: Vec<f32> = vec![1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0];

        let mut q = Tensor::from_f32(&q_data, vec![2, 1, 4]).unwrap();
        let mut k = Tensor::from_f32(&k_data, vec![2, 1, 4]).unwrap();

        // Apply RoPE at position 0 (use NeoX style for this test)
        rope(&mut q, &mut k, 0, 10000.0, 1.0, true).unwrap();

        // At position 0, rotation is by angle 0 for all dimensions
        // cos(0) = 1, sin(0) = 0, so values should be unchanged
        let q_result = q.as_f32().unwrap();
        assert!((q_result[0] - 1.0).abs() < 1e-5);
        assert!((q_result[1] - 0.0).abs() < 1e-5);
    }

    #[test]
    fn test_rope_position() {
        // Test that position affects the rotation
        let q_data: Vec<f32> = vec![1.0, 0.0, 0.0, 0.0];
        let k_data: Vec<f32> = vec![1.0, 0.0, 0.0, 0.0];

        let mut q = Tensor::from_f32(&q_data, vec![1, 1, 4]).unwrap();
        let mut k = Tensor::from_f32(&k_data, vec![1, 1, 4]).unwrap();

        // Apply RoPE at position 1 (use Normal/LLaMA style for this test)
        rope(&mut q, &mut k, 1, 10000.0, 1.0, false).unwrap();

        let q_result = q.as_f32().unwrap();
        // At position 1, there should be some rotation
        // For consecutive pairing (LLaMA style): pairs are (0,1) and (2,3)
        // theta = 1 / 10000^0 = 1 for the first pair
        // x'[0] = x[0]*cos(1) - x[1]*sin(1) = 1*cos(1) - 0*sin(1) = cos(1) ≈ 0.54
        assert!((q_result[0] - 0.54).abs() < 0.02);
    }

    #[test]
    fn test_rope_consecutive_pairing() {
        // Test that RoPE uses consecutive pairing (LLaMA style)
        // Input: [1, 2, 3, 4] for head_dim=4
        // With NeoX pairing: pairs are (0,2) and (1,3) (first half paired with second half)
        // At position 1:
        //   theta_0 = 1 / 10000^0 = 1
        //   theta_1 = 1 / 10000^(2/4) = 1/100 = 0.01
        //
        // With x = [1, 2, 3, 4]:
        //   x'[0] = x[0]*cos(1) - x[2]*sin(1) = 1*0.5403 - 3*0.8415 ≈ -1.98
        //   x'[2] = x[0]*sin(1) + x[2]*cos(1) = 1*0.8415 + 3*0.5403 ≈ 2.46
        //   x'[1] = x[1]*cos(0.01) - x[3]*sin(0.01) = 2*1 - 4*0.01 ≈ 1.96
        //   x'[3] = x[1]*sin(0.01) + x[3]*cos(0.01) = 2*0.01 + 4*1 ≈ 4.02

        let q_data: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0];
        let k_data: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0];

        let mut q = Tensor::from_f32(&q_data, vec![1, 1, 4]).unwrap();
        let mut k = Tensor::from_f32(&k_data, vec![1, 1, 4]).unwrap();

        // Use NeoX style RoPE for this test
        rope(&mut q, &mut k, 1, 10000.0, 1.0, true).unwrap();

        let q_result = q.as_f32().unwrap();

        // Verify NeoX pairing behavior
        // First pair (0,2): significant rotation (theta=1)
        assert!(
            (q_result[0] - (-1.98)).abs() < 0.05,
            "q[0]={} expected ~-1.98",
            q_result[0]
        );
        assert!(
            (q_result[2] - 2.46).abs() < 0.05,
            "q[2]={} expected ~2.46",
            q_result[2]
        );

        // Second pair (1,3): minimal rotation (theta=0.01)
        assert!(
            (q_result[1] - 1.96).abs() < 0.05,
            "q[1]={} expected ~1.96",
            q_result[1]
        );
        assert!(
            (q_result[3] - 4.02).abs() < 0.05,
            "q[3]={} expected ~4.02",
            q_result[3]
        );
    }

    #[test]
    fn test_attention_simple() {
        // Simple attention test: 1 head, 2 positions, 4 head_dim
        let q = Tensor::from_f32(&[1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0], vec![1, 2, 4]).unwrap();
        let k = Tensor::from_f32(&[1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0], vec![1, 2, 4]).unwrap();
        let v = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], vec![1, 2, 4]).unwrap();
        let mut out = Tensor::zeros(vec![1, 2, 4], DType::F32);

        let scale = 1.0 / 2.0f32.sqrt(); // 1/sqrt(head_dim)
        attention(&q, &k, &v, &mut out, scale).unwrap();

        // With causal mask:
        // Position 0: can only attend to position 0, so output = v[0]
        // Position 1: can attend to both, weights depend on Q@K^T
        let result = out.as_f32().unwrap();
        assert!((result[0] - 1.0).abs() < 0.1); // Should be close to v[0]
    }

    #[test]
    fn test_attention_gqa() {
        // Test Grouped Query Attention: 4 query heads, 2 KV heads
        let q = Tensor::from_f32(&[1.0f32; 16], vec![4, 1, 4]).unwrap();
        let k = Tensor::from_f32(&[1.0f32; 8], vec![2, 1, 4]).unwrap();
        let v = Tensor::from_f32(&[1.0f32; 8], vec![2, 1, 4]).unwrap();
        let mut out = Tensor::zeros(vec![4, 1, 4], DType::F32);

        attention(&q, &k, &v, &mut out, 0.5).unwrap();

        // Should complete without error (GQA handled correctly)
        let result = out.as_f32().unwrap();
        assert!(result.iter().all(|&x| x.is_finite()));
    }

    #[test]
    fn test_vec_mat_gguf_layout() {
        // Test vec_mat with GGUF-style memory layout
        //
        // Simulates a PyTorch Linear layer with:
        //   - in_features = 3
        //   - out_features = 2
        //   - PyTorch weight shape: [out_features, in_features] = [2, 3]
        //   - PyTorch weight (row-major):
        //       W = [[1, 2, 3],    <- weights for output 0
        //            [4, 5, 6]]   <- weights for output 1
        //     Flat: [1, 2, 3, 4, 5, 6]
        //
        // After GGUF conversion (dimensions reversed, data unchanged):
        //   - GGUF dims: [in_features, out_features] = [3, 2]
        //   - Data still: [1, 2, 3, 4, 5, 6]
        //
        // For input x = [1, 1, 1]:
        //   y[0] = 1*1 + 2*1 + 3*1 = 6  (output 0)
        //   y[1] = 4*1 + 5*1 + 6*1 = 15 (output 1)

        // GGUF weight: shape [3, 2], data is PyTorch row-major
        let weight_data = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
        let weight = Tensor::from_f32(&weight_data, vec![3, 2]).unwrap();

        let x = Tensor::from_f32(&[1.0, 1.0, 1.0], vec![3]).unwrap();
        let mut out = Tensor::zeros(vec![2], DType::F32);

        vec_mat(&x, &weight, &mut out).unwrap();

        let result = out.as_f32().unwrap();
        // y[j] = sum_i x[i] * W[i + j * k]
        // j=0: x[0]*W[0] + x[1]*W[1] + x[2]*W[2] = 1*1 + 1*2 + 1*3 = 6
        // j=1: x[0]*W[3] + x[1]*W[4] + x[2]*W[5] = 1*4 + 1*5 + 1*6 = 15
        assert_eq!(result, &[6.0, 15.0]);
    }

    #[test]
    fn test_vec_mat_identity_pattern() {
        // Test that vec_mat produces correct results for identity-like weights
        // PyTorch: W = [[1,0,0], [0,1,0]] (2 outputs, 3 inputs), selects first 2 inputs
        // Flat (row-major): [1, 0, 0, 0, 1, 0]
        // GGUF shape: [3, 2]

        let weight_data = [1.0f32, 0.0, 0.0, 0.0, 1.0, 0.0];
        let weight = Tensor::from_f32(&weight_data, vec![3, 2]).unwrap();

        let x = Tensor::from_f32(&[7.0, 8.0, 9.0], vec![3]).unwrap();
        let mut out = Tensor::zeros(vec![2], DType::F32);

        vec_mat(&x, &weight, &mut out).unwrap();

        let result = out.as_f32().unwrap();
        // Should select first two inputs: [7, 8]
        assert_eq!(result, &[7.0, 8.0]);
    }

    /// MXFP4 through the shared `dequantize()` dispatch (not just the
    /// scalar decoder): block cast, output length, and values. Nibbles 7
    /// and 15 at unit scale decode to +6.0/-6.0.
    #[test]
    fn test_dequantize_mxfp4_dispatch() {
        // e=127 -> halved scale 2^-1; byte 0: lo=7, hi=15.
        let mut bytes = vec![127u8];
        bytes.push(0xF7);
        bytes.extend_from_slice(&[0u8; 15]);
        assert_eq!(bytes.len(), BlockMxfp4::TYPE_SIZE);
        let src = Tensor::new(bytes, vec![32], DType::MXFP4).unwrap();
        let mut out = Tensor::zeros(vec![32], DType::F32);
        dequantize(&src, &mut out).unwrap();
        let o = out.as_f32().unwrap();
        assert_eq!(o[0], 6.0);
        assert_eq!(o[16], -6.0);
        assert!(o[1..16].iter().all(|&v| v == 0.0));
        assert!(o[17..].iter().all(|&v| v == 0.0));
    }

    /// A trailing partial MXFP4 block must fail, not dequantize short
    /// (`cast_slice` would silently drop the orphan byte). Enforcement is
    /// pinned at both levels where it actually happens:
    ///
    /// 1. `Tensor::new` rejects the over-long buffer at construction
    ///    (2 blocks = 34 bytes, so 35 bytes for 64 elements is an error).
    /// 2. The `dequant_blocks_32` length guard rejects byte buffers that
    ///    are not a whole number of blocks. This is exercised white-box:
    ///    no public `Tensor` constructor can smuggle trailing bytes past
    ///    it (`Tensor::data` exposes exactly `size_for_elements(numel)`
    ///    bytes -- always a whole number of blocks -- and `from_storage`
    ///    with over-long storage is trimmed the same way, so there is no
    ///    working `unsafe` bypass to test through `dequantize()`), hence
    ///    18 Q4_0 bytes against the 17-byte MXFP4 block type.
    #[test]
    fn test_dequantize_mxfp4_trailing_byte_errors() {
        // Level 1: construction rejects the trailing byte.
        let mut oversized = vec![0u8; 2 * BlockMxfp4::TYPE_SIZE + 1];
        oversized[0] = 127;
        oversized[BlockMxfp4::TYPE_SIZE] = 127;
        match Tensor::new(oversized, vec![64], DType::MXFP4) {
            Err(crate::tensor::TensorError::SizeMismatch { expected, got }) => {
                assert_eq!(expected, 2 * BlockMxfp4::TYPE_SIZE);
                assert_eq!(got, 2 * BlockMxfp4::TYPE_SIZE + 1);
            }
            other => panic!("expected SizeMismatch, got {other:?}"),
        }

        // Level 2: the shared guard names the block size.
        let src = Tensor::new(vec![0u8; BlockQ4_0::TYPE_SIZE], vec![32], DType::Q4_0).unwrap();
        let mut out = Tensor::zeros(vec![32], DType::F32);
        match dequant_blocks_32::<BlockMxfp4>(&src, &mut out, dequantize_mxfp4) {
            Err(BackendError::InvalidArgument(msg)) => {
                assert!(
                    msg.contains(&format!("{}-byte", BlockMxfp4::TYPE_SIZE)),
                    "error must name the MXFP4 block size, got: {msg}"
                );
            }
            other => panic!("expected InvalidArgument, got {other:?}"),
        }
    }

    /// Dispatch-level spot checks: one block per 32-element dtype through
    /// `dequantize()`, pinning the first output element, plus one
    /// shape-mismatch error case. Expected values follow directly from the
    /// scalar decoders in `tensor::quant::dequant`; the decoder-level
    /// roundtrips there cover accuracy, this covers the dispatch wiring.
    #[test]
    fn dequantize_dispatch_spot_checks() {
        use half::f16;

        let mut q4_0 = vec![];
        q4_0.extend_from_slice(&f16::from_f32(1.0).to_le_bytes());
        q4_0.extend_from_slice(&[0u8; 16]); // lo nibble 0 -> (0 - 8) * 1.0
        let mut q4_1 = vec![];
        q4_1.extend_from_slice(&f16::from_f32(1.0).to_le_bytes());
        q4_1.extend_from_slice(&f16::from_f32(0.5).to_le_bytes());
        q4_1.extend_from_slice(&[0u8; 16]); // 0 * 1.0 + 0.5
        let mut q5_0 = vec![];
        q5_0.extend_from_slice(&f16::from_f32(1.0).to_le_bytes());
        q5_0.extend_from_slice(&[0u8; 4]); // qh: high bits clear
        q5_0.extend_from_slice(&[0u8; 16]); // (0 | 0) - 16 = -16
        let mut q5_1 = vec![];
        q5_1.extend_from_slice(&f16::from_f32(1.0).to_le_bytes());
        q5_1.extend_from_slice(&f16::from_f32(0.5).to_le_bytes());
        q5_1.extend_from_slice(&[0u8; 4]);
        q5_1.extend_from_slice(&[0u8; 16]); // 0 * 1.0 + 0.5
        let mut q8_0 = vec![];
        q8_0.extend_from_slice(&f16::from_f32(0.5).to_le_bytes());
        q8_0.push(4);
        q8_0.extend_from_slice(&[0u8; 31]); // 4 * 0.5
        let mut q8_1 = vec![];
        q8_1.extend_from_slice(&0.5f32.to_le_bytes());
        q8_1.push((-6i8) as u8);
        q8_1.extend_from_slice(&[0u8; 31]); // -6 * 0.5
        let mut mxfp4 = vec![127u8]; // e=127 -> unit scale
        mxfp4.push(0xF7); // lo nibble 7 -> +6.0
        mxfp4.extend_from_slice(&[0u8; 15]);

        let cases: &[(DType, Vec<u8>, f32)] = &[
            (DType::Q4_0, q4_0, -8.0),
            (DType::Q4_1, q4_1, 0.5),
            (DType::Q5_0, q5_0, -16.0),
            (DType::Q5_1, q5_1, 0.5),
            (DType::Q8_0, q8_0, 2.0),
            (DType::Q8_1, q8_1, -3.0),
            (DType::MXFP4, mxfp4, 6.0),
        ];
        for (dtype, bytes, expected_first) in cases {
            assert_eq!(
                bytes.len(),
                dtype.block_bytes(),
                "{dtype:?} fixture must be exactly one block"
            );
            let src = Tensor::new(bytes.clone(), vec![32], *dtype).unwrap();
            let mut out = Tensor::zeros(vec![32], DType::F32);
            dequantize(&src, &mut out).unwrap();
            let o = out.as_f32().unwrap();
            assert_eq!(o.len(), 32);
            assert_eq!(o[0], *expected_first, "{dtype:?} dispatch out[0]");
            assert!(o.iter().all(|v| v.is_finite()), "{dtype:?} outputs finite");
        }

        // Shape mismatch: one Q4_0 block decoded into a 31-element output.
        let src = Tensor::new(
            {
                let mut b = vec![];
                b.extend_from_slice(&f16::from_f32(1.0).to_le_bytes());
                b.extend_from_slice(&[0u8; 16]);
                b
            },
            vec![32],
            DType::Q4_0,
        )
        .unwrap();
        let mut bad_out = Tensor::zeros(vec![31], DType::F32);
        match dequantize(&src, &mut bad_out) {
            Err(BackendError::ShapeMismatch { expected, got }) => {
                assert_eq!(expected, vec![32]);
                assert_eq!(got, vec![31]);
            }
            other => panic!("expected ShapeMismatch, got {other:?}"),
        }
    }

    /// IQ2_XXS through the shared `dequantize()` dispatch (not just the
    /// scalar decoder): block cast, output length, and finiteness. One
    /// zeroed block decodes to 256 elements.
    #[test]
    fn dequantize_iq2xxs_dispatch_roundtrip() {
        // One BlockIQ2XXS = 256 elements; byte count from BlockIQ2XXS::TYPE_SIZE.
        let nbytes = std::mem::size_of::<BlockIQ2XXS>();
        assert_eq!(nbytes, BlockIQ2XXS::TYPE_SIZE);
        let src = Tensor::new(vec![0u8; nbytes], vec![256], DType::IQ2XXS).unwrap();
        let mut out = Tensor::zeros(vec![256], DType::F32);
        dequantize(&src, &mut out).unwrap();
        let o = out.as_f32().unwrap();
        assert_eq!(o.len(), 256);
        assert!(o.iter().all(|v| v.is_finite()));
    }

    /// IQ2_XXS shape mismatch: one block decoded into a 255-element
    /// output must fail, and a trailing partial block must fail at
    /// construction (`Tensor::new` rejects the over-long buffer), not
    /// dequantize short.
    #[test]
    fn dequantize_iq2xxs_shape_and_trailing_byte_errors() {
        let src = Tensor::new(vec![0u8; BlockIQ2XXS::TYPE_SIZE], vec![256], DType::IQ2XXS).unwrap();
        let mut bad_out = Tensor::zeros(vec![255], DType::F32);
        match dequantize(&src, &mut bad_out) {
            Err(BackendError::ShapeMismatch { expected, got }) => {
                assert_eq!(expected, vec![256]);
                assert_eq!(got, vec![255]);
            }
            other => panic!("expected ShapeMismatch, got {other:?}"),
        }

        let oversized = vec![0u8; 2 * BlockIQ2XXS::TYPE_SIZE + 1];
        match Tensor::new(oversized, vec![512], DType::IQ2XXS) {
            Err(crate::tensor::TensorError::SizeMismatch { expected, got }) => {
                assert_eq!(expected, 2 * BlockIQ2XXS::TYPE_SIZE);
                assert_eq!(got, 2 * BlockIQ2XXS::TYPE_SIZE + 1);
            }
            other => panic!("expected SizeMismatch, got {other:?}"),
        }
    }
}
