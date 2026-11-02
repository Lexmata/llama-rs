//! SIMD-optimized operations for CPU backend
//!
//! This module provides optimized implementations using:
//! - AVX2 (256-bit vectors, 8 floats)
//! - AVX-512 (512-bit vectors, 16 floats) - when available
//! - NEON (128-bit vectors, 4 floats) - for ARM
//!
//! Runtime feature detection is used to select the best implementation.

// Allow unsafe operations in unsafe functions (Rust 2024 compatibility)
#![allow(unsafe_op_in_unsafe_fn)]

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::*;

// =============================================================================
// Feature Detection
// =============================================================================

/// Check if AVX2 is available at runtime
#[cfg(target_arch = "x86_64")]
pub fn has_avx2() -> bool {
    is_x86_feature_detected!("avx2")
}

/// Check if both AVX2 and FMA are available at runtime.
///
/// Kernels annotated `#[target_feature(enable = "avx2", enable = "fma")]` require
/// *both* features present. AVX2 alone is insufficient: invoking an FMA-enabled
/// target-feature function on a CPU without FMA is undefined behaviour. Dispatch
/// sites that call such kernels must gate on this predicate (not `has_avx2()`),
/// falling back to scalar when FMA is absent.
#[cfg(target_arch = "x86_64")]
fn has_avx2_fma() -> bool {
    is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")
}

/// Check if AVX-512F is available at runtime
#[cfg(target_arch = "x86_64")]
pub fn has_avx512() -> bool {
    is_x86_feature_detected!("avx512f")
}

/// Check if NEON is available (always true on aarch64)
#[cfg(target_arch = "aarch64")]
pub fn has_neon() -> bool {
    true
}

/// AVX2 is not available on aarch64
#[cfg(target_arch = "aarch64")]
pub fn has_avx2() -> bool {
    false
}

/// AVX-512 is not available on aarch64
#[cfg(target_arch = "aarch64")]
pub fn has_avx512() -> bool {
    false
}

/// Check if NEON is available (always false on x86_64)
#[cfg(target_arch = "x86_64")]
pub fn has_neon() -> bool {
    false
}

// Fallback for other architectures (not x86_64, not aarch64)
#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
pub fn has_avx2() -> bool {
    false
}

#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
pub fn has_avx512() -> bool {
    false
}

#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
pub fn has_neon() -> bool {
    false
}

// =============================================================================
// Dot Product
// =============================================================================

/// Compute dot product of two f32 slices using best available SIMD
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());

    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512() {
            // SAFETY: has_avx512() confirmed AVX-512F support above before this
            // #[target_feature(enable = "avx512f")] call.
            return unsafe { dot_f32_avx512(a, b) };
        }
        if has_avx2_fma() {
            // SAFETY: has_avx2_fma() confirmed AVX2+FMA support above before this
            // #[target_feature(enable = "avx2,fma")] call.
            return unsafe { dot_f32_avx2(a, b) };
        }
    }

    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on aarch64; these intrinsics are always available.
        return unsafe { dot_f32_neon(a, b) };
    }

    // Scalar fallback (also taken on x86_64 lacking AVX2/FMA). Unreachable on
    // aarch64 only, where the NEON arm above returns unconditionally — the
    // `allow` is for that arch, not a claim the tail is dead in general.
    #[cfg_attr(target_arch = "aarch64", allow(unreachable_code))]
    dot_f32_scalar(a, b)
}

/// Scalar dot product (fallback)
fn dot_f32_scalar(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

/// AVX2 dot product (8 floats at a time)
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_f32_avx2(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len();
    let chunks = n / 8;

    let mut sum = _mm256_setzero_ps();

    let a_ptr = a.as_ptr();
    let b_ptr = b.as_ptr();

    for i in 0..chunks {
        let offset = i * 8;
        let va = _mm256_loadu_ps(a_ptr.add(offset));
        let vb = _mm256_loadu_ps(b_ptr.add(offset));
        sum = _mm256_fmadd_ps(va, vb, sum);
    }

    // Horizontal sum of 8 floats
    let mut result = hsum_avx2(sum);

    // Handle remainder
    for i in (chunks * 8)..n {
        result += a[i] * b[i];
    }

    result
}

/// AVX-512 dot product (16 floats at a time)
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn dot_f32_avx512(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len();
    let chunks = n / 16;

    let mut sum = _mm512_setzero_ps();

    let a_ptr = a.as_ptr();
    let b_ptr = b.as_ptr();

    for i in 0..chunks {
        let offset = i * 16;
        let va = _mm512_loadu_ps(a_ptr.add(offset));
        let vb = _mm512_loadu_ps(b_ptr.add(offset));
        sum = _mm512_fmadd_ps(va, vb, sum);
    }

    // Reduce 512-bit to scalar
    let mut result = _mm512_reduce_add_ps(sum);

    // Handle remainder
    for i in (chunks * 16)..n {
        result += a[i] * b[i];
    }

    result
}

/// NEON dot product (4 floats at a time)
#[cfg(target_arch = "aarch64")]
unsafe fn dot_f32_neon(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len();
    let chunks = n / 4;

    let mut sum = vdupq_n_f32(0.0);

    let a_ptr = a.as_ptr();
    let b_ptr = b.as_ptr();

    for i in 0..chunks {
        let offset = i * 4;
        let va = vld1q_f32(a_ptr.add(offset));
        let vb = vld1q_f32(b_ptr.add(offset));
        sum = vfmaq_f32(sum, va, vb);
    }

    // Horizontal sum
    let mut result = vaddvq_f32(sum);

    // Handle remainder
    for i in (chunks * 4)..n {
        result += a[i] * b[i];
    }

    result
}

/// Horizontal sum for AVX2 (sum 8 floats to 1)
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn hsum_avx2(v: __m256) -> f32 {
    // Add high 128 bits to low 128 bits
    let high = _mm256_extractf128_ps(v, 1);
    let low = _mm256_castps256_ps128(v);
    let sum128 = _mm_add_ps(high, low);

    // Now sum 4 floats
    let shuf = _mm_movehdup_ps(sum128);
    let sum64 = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_movehl_ps(sum64, sum64);
    let sum32 = _mm_add_ss(sum64, shuf2);

    _mm_cvtss_f32(sum32)
}

// =============================================================================
// Vector Operations
// =============================================================================

/// Element-wise multiply-add: out = a * b + c
pub fn fma_f32(a: &[f32], b: &[f32], c: &[f32], out: &mut [f32]) {
    debug_assert_eq!(a.len(), b.len());
    debug_assert_eq!(a.len(), c.len());
    debug_assert_eq!(a.len(), out.len());

    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma() {
            // SAFETY: has_avx2_fma() confirmed AVX2+FMA support above before this
            // #[target_feature(enable = "avx2,fma")] call.
            unsafe {
                fma_f32_avx2(a, b, c, out);
            }
        } else {
            // No plain-AVX2 variant exists; fall back to scalar when FMA is absent.
            fma_f32_scalar(a, b, c, out);
        }
    }

    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on aarch64; these intrinsics are always available.
        unsafe {
            fma_f32_neon(a, b, c, out);
        }
    }

    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    fma_f32_scalar(a, b, c, out);
}

/// Scalar reference for [`fma_f32`], and its fallback on x86_64 without
/// AVX2+FMA. Always compiled (never `cfg`-gated) so it is both reachable on
/// every target and directly unit-testable on SIMD-capable CI hardware.
// Off x86_64 the SIMD arm is unconditional, so this is test-only there.
#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
pub(crate) fn fma_f32_scalar(a: &[f32], b: &[f32], c: &[f32], out: &mut [f32]) {
    for (o, ((&a_v, &b_v), &c_v)) in out.iter_mut().zip(a.iter().zip(b.iter()).zip(c.iter())) {
        *o = a_v * b_v + c_v;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn fma_f32_avx2(a: &[f32], b: &[f32], c: &[f32], out: &mut [f32]) {
    let n = a.len();
    let chunks = n / 8;

    for i in 0..chunks {
        let offset = i * 8;
        let va = _mm256_loadu_ps(a.as_ptr().add(offset));
        let vb = _mm256_loadu_ps(b.as_ptr().add(offset));
        let vc = _mm256_loadu_ps(c.as_ptr().add(offset));
        let result = _mm256_fmadd_ps(va, vb, vc);
        _mm256_storeu_ps(out.as_mut_ptr().add(offset), result);
    }

    // Handle remainder
    for i in (chunks * 8)..n {
        out[i] = a[i] * b[i] + c[i];
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn fma_f32_neon(a: &[f32], b: &[f32], c: &[f32], out: &mut [f32]) {
    let n = a.len();
    let chunks = n / 4;

    for i in 0..chunks {
        let offset = i * 4;
        let va = vld1q_f32(a.as_ptr().add(offset));
        let vb = vld1q_f32(b.as_ptr().add(offset));
        let vc = vld1q_f32(c.as_ptr().add(offset));
        let result = vfmaq_f32(vc, va, vb);
        vst1q_f32(out.as_mut_ptr().add(offset), result);
    }

    for i in (chunks * 4)..n {
        out[i] = a[i] * b[i] + c[i];
    }
}

/// Scale a vector: out = a * scalar
pub fn scale_f32(a: &[f32], scalar: f32, out: &mut [f32]) {
    debug_assert_eq!(a.len(), out.len());

    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() {
            // SAFETY: has_avx2() confirmed AVX2 support above before this
            // #[target_feature(enable = "avx2")] call.
            unsafe {
                scale_f32_avx2(a, scalar, out);
            }
        } else {
            scale_f32_scalar(a, scalar, out);
        }
    }

    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on aarch64; these intrinsics are always available.
        unsafe {
            scale_f32_neon(a, scalar, out);
        }
    }

    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    scale_f32_scalar(a, scalar, out);
}

/// Scalar reference for [`scale_f32`], and its fallback on x86_64 without
/// AVX2. See [`fma_f32_scalar`] for why this is never `cfg`-gated.
// Off x86_64 the SIMD arm is unconditional, so this is test-only there.
#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
pub(crate) fn scale_f32_scalar(a: &[f32], scalar: f32, out: &mut [f32]) {
    for (o, &a_v) in out.iter_mut().zip(a.iter()) {
        *o = a_v * scalar;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn scale_f32_avx2(a: &[f32], scalar: f32, out: &mut [f32]) {
    let n = a.len();
    let chunks = n / 8;
    let vscalar = _mm256_set1_ps(scalar);

    for i in 0..chunks {
        let offset = i * 8;
        let va = _mm256_loadu_ps(a.as_ptr().add(offset));
        let result = _mm256_mul_ps(va, vscalar);
        _mm256_storeu_ps(out.as_mut_ptr().add(offset), result);
    }

    for i in (chunks * 8)..n {
        out[i] = a[i] * scalar;
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn scale_f32_neon(a: &[f32], scalar: f32, out: &mut [f32]) {
    let n = a.len();
    let chunks = n / 4;
    let vscalar = vdupq_n_f32(scalar);

    for i in 0..chunks {
        let offset = i * 4;
        let va = vld1q_f32(a.as_ptr().add(offset));
        let result = vmulq_f32(va, vscalar);
        vst1q_f32(out.as_mut_ptr().add(offset), result);
    }

    for i in (chunks * 4)..n {
        out[i] = a[i] * scalar;
    }
}

/// Fused multiply-add accumulate: `y[i]` += alpha * `x[i]` (SIMD accelerated)
///
/// This is the BLAS-like AXPY operation, critical for attention weighted V accumulation.
pub fn axpy_f32(alpha: f32, x: &[f32], y: &mut [f32]) {
    debug_assert_eq!(x.len(), y.len());

    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512() {
            // SAFETY: has_avx512() confirmed AVX-512F support above before this
            // #[target_feature(enable = "avx512f")] call.
            unsafe {
                axpy_f32_avx512(alpha, x, y);
            }
            return;
        }
        if has_avx2_fma() {
            // SAFETY: has_avx2_fma() confirmed AVX2+FMA support above before this
            // #[target_feature(enable = "avx2,fma")] call.
            unsafe {
                axpy_f32_avx2(alpha, x, y);
            }
        } else {
            // No plain-AVX2 variant exists; fall back to scalar when FMA is absent.
            for i in 0..x.len() {
                y[i] += alpha * x[i];
            }
        }
    }

    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on aarch64; these intrinsics are always available.
        unsafe {
            axpy_f32_neon(alpha, x, y);
        }
    }

    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    for i in 0..x.len() {
        y[i] += alpha * x[i];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn axpy_f32_avx2(alpha: f32, x: &[f32], y: &mut [f32]) {
    let n = x.len();
    let chunks = n / 8;
    let valpha = _mm256_set1_ps(alpha);

    for i in 0..chunks {
        let offset = i * 8;
        let vx = _mm256_loadu_ps(x.as_ptr().add(offset));
        let vy = _mm256_loadu_ps(y.as_ptr().add(offset));
        let result = _mm256_fmadd_ps(valpha, vx, vy);
        _mm256_storeu_ps(y.as_mut_ptr().add(offset), result);
    }

    for i in (chunks * 8)..n {
        y[i] += alpha * x[i];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn axpy_f32_avx512(alpha: f32, x: &[f32], y: &mut [f32]) {
    let n = x.len();
    let chunks = n / 16;
    let valpha = _mm512_set1_ps(alpha);

    for i in 0..chunks {
        let offset = i * 16;
        let vx = _mm512_loadu_ps(x.as_ptr().add(offset));
        let vy = _mm512_loadu_ps(y.as_ptr().add(offset));
        let result = _mm512_fmadd_ps(valpha, vx, vy);
        _mm512_storeu_ps(y.as_mut_ptr().add(offset), result);
    }

    for i in (chunks * 16)..n {
        y[i] += alpha * x[i];
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn axpy_f32_neon(alpha: f32, x: &[f32], y: &mut [f32]) {
    let n = x.len();
    let chunks = n / 4;
    let valpha = vdupq_n_f32(alpha);

    for i in 0..chunks {
        let offset = i * 4;
        let vx = vld1q_f32(x.as_ptr().add(offset));
        let vy = vld1q_f32(y.as_ptr().add(offset));
        let result = vfmaq_f32(vy, valpha, vx);
        vst1q_f32(y.as_mut_ptr().add(offset), result);
    }

    for i in (chunks * 4)..n {
        y[i] += alpha * x[i];
    }
}

/// Sum all elements in a slice
pub fn sum_f32(a: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() {
            // SAFETY: has_avx2() confirmed AVX2 support above before this
            // #[target_feature(enable = "avx2")] call.
            return unsafe { sum_f32_avx2(a) };
        }
        a.iter().sum()
    }

    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on aarch64; these intrinsics are always available.
        unsafe { sum_f32_neon(a) }
    }

    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    a.iter().sum()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn sum_f32_avx2(a: &[f32]) -> f32 {
    let n = a.len();
    let chunks = n / 8;
    let mut sum = _mm256_setzero_ps();

    for i in 0..chunks {
        let offset = i * 8;
        let va = _mm256_loadu_ps(a.as_ptr().add(offset));
        sum = _mm256_add_ps(sum, va);
    }

    let mut result = hsum_avx2(sum);

    for item in a.iter().take(n).skip(chunks * 8) {
        result += item;
    }

    result
}

#[cfg(target_arch = "aarch64")]
unsafe fn sum_f32_neon(a: &[f32]) -> f32 {
    let n = a.len();
    let chunks = n / 4;
    let mut sum = vdupq_n_f32(0.0);

    for i in 0..chunks {
        let offset = i * 4;
        let va = vld1q_f32(a.as_ptr().add(offset));
        sum = vaddq_f32(sum, va);
    }

    let mut result = vaddvq_f32(sum);

    for &v in &a[chunks * 4..n] {
        result += v;
    }

    result
}

/// Find maximum value in a slice
pub fn max_f32(a: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() {
            // SAFETY: has_avx2() confirmed AVX2 support above before this
            // #[target_feature(enable = "avx2")] call.
            return unsafe { max_f32_avx2(a) };
        }
        a.iter().cloned().fold(f32::NEG_INFINITY, f32::max)
    }

    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on aarch64; these intrinsics are always available.
        unsafe { max_f32_neon(a) }
    }

    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    a.iter().cloned().fold(f32::NEG_INFINITY, f32::max)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn max_f32_avx2(a: &[f32]) -> f32 {
    let n = a.len();
    if n == 0 {
        return f32::NEG_INFINITY;
    }

    let chunks = n / 8;
    let mut vmax = _mm256_set1_ps(f32::NEG_INFINITY);

    for i in 0..chunks {
        let offset = i * 8;
        let va = _mm256_loadu_ps(a.as_ptr().add(offset));
        vmax = _mm256_max_ps(vmax, va);
    }

    // Reduce to scalar
    let high = _mm256_extractf128_ps(vmax, 1);
    let low = _mm256_castps256_ps128(vmax);
    let max128 = _mm_max_ps(high, low);

    let shuf = _mm_movehdup_ps(max128);
    let max64 = _mm_max_ps(max128, shuf);
    let shuf2 = _mm_movehl_ps(max64, max64);
    let max32 = _mm_max_ss(max64, shuf2);

    let mut result = _mm_cvtss_f32(max32);

    for item in a.iter().take(n).skip(chunks * 8) {
        result = result.max(*item);
    }

    result
}

#[cfg(target_arch = "aarch64")]
unsafe fn max_f32_neon(a: &[f32]) -> f32 {
    let n = a.len();
    if n == 0 {
        return f32::NEG_INFINITY;
    }

    let chunks = n / 4;
    let mut vmax = vdupq_n_f32(f32::NEG_INFINITY);

    for i in 0..chunks {
        let offset = i * 4;
        let va = vld1q_f32(a.as_ptr().add(offset));
        vmax = vmaxq_f32(vmax, va);
    }

    let mut result = vmaxvq_f32(vmax);

    for &v in &a[chunks * 4..n] {
        result = result.max(v);
    }

    result
}

// =============================================================================
// Fused SiLU * Multiply
// =============================================================================

/// Fused SiLU activation and element-wise multiply: `gate[i]` = silu(`gate[i]`) * `up[i]`
///
/// Computes `gate[i] = gate[i] * sigmoid(gate[i]) * up[i]` in a single pass.
/// This eliminates two intermediate tensor allocations in the FFN hot path.
pub fn silu_mul_inplace(gate: &mut [f32], up: &[f32]) {
    debug_assert_eq!(gate.len(), up.len());

    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma() {
            // SAFETY: has_avx2_fma() confirmed AVX2+FMA support above before this
            // #[target_feature(enable = "avx2,fma")] call.
            unsafe {
                silu_mul_inplace_avx2(gate, up);
            }
        } else {
            // No plain-AVX2 variant exists; fall back to scalar when FMA is absent.
            silu_mul_inplace_scalar(gate, up);
        }
    }

    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on aarch64; these intrinsics are always available.
        unsafe {
            silu_mul_inplace_neon(gate, up);
        }
    }

    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    silu_mul_inplace_scalar(gate, up);
}

/// Scalar reference for [`silu_mul_inplace`], and its fallback on x86_64
/// without AVX2+FMA. See [`fma_f32_scalar`] for why this is never `cfg`-gated.
// Off x86_64 the SIMD arm is unconditional, so this is test-only there.
#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
pub(crate) fn silu_mul_inplace_scalar(gate: &mut [f32], up: &[f32]) {
    for (g, &u) in gate.iter_mut().zip(up.iter()) {
        let x = *g;
        *g = x / (1.0 + (-x).exp()) * u;
    }
}

/// AVX2: fused silu * mul — SIMD for the multiply, scalar for sigmoid (no native exp)
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn silu_mul_inplace_avx2(gate: &mut [f32], up: &[f32]) {
    let n = gate.len();
    let chunks = n / 8;

    for i in 0..chunks {
        let offset = i * 8;
        let g = gate.as_mut_ptr().add(offset);
        for j in 0..8 {
            let x = *g.add(j);
            *g.add(j) = x / (1.0 + (-x).exp());
        }
        let vg = _mm256_loadu_ps(g);
        let vu = _mm256_loadu_ps(up.as_ptr().add(offset));
        _mm256_storeu_ps(g, _mm256_mul_ps(vg, vu));
    }

    for i in (chunks * 8)..n {
        let x = gate[i];
        gate[i] = x / (1.0 + (-x).exp()) * up[i];
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn silu_mul_inplace_neon(gate: &mut [f32], up: &[f32]) {
    let n = gate.len();
    let chunks = n / 4;

    for i in 0..chunks {
        let offset = i * 4;
        let g = gate.as_mut_ptr().add(offset);
        for j in 0..4 {
            let x = *g.add(j);
            *g.add(j) = x / (1.0 + (-x).exp());
        }
        let vg = vld1q_f32(g);
        let vu = vld1q_f32(up.as_ptr().add(offset));
        vst1q_f32(g, vmulq_f32(vg, vu));
    }

    for i in (chunks * 4)..n {
        let x = gate[i];
        gate[i] = x / (1.0 + (-x).exp()) * up[i];
    }
}

// =============================================================================
// Softmax (SIMD-optimized)
// =============================================================================

/// Compute softmax in-place with SIMD
pub fn softmax_inplace(x: &mut [f32]) {
    if x.is_empty() {
        return;
    }

    // Find max for numerical stability
    let max_val = max_f32(x);

    // Subtract max and compute exp
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() {
            // SAFETY: has_avx2() confirmed AVX2 support above before this
            // #[target_feature(enable = "avx2")] call.
            unsafe {
                softmax_inplace_avx2(x, max_val);
            }
        } else {
            softmax_inplace_scalar(x, max_val);
        }
    }

    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on aarch64; these intrinsics are always available.
        unsafe {
            softmax_inplace_neon(x, max_val);
        }
    }

    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    softmax_inplace_scalar(x, max_val);
}

/// Scalar reference for [`softmax_inplace`], and its fallback on x86_64
/// without AVX2. `max_val` is the already-computed row max (the caller does
/// that reduction). See [`fma_f32_scalar`] for why this is never `cfg`-gated.
// Off x86_64 the SIMD arm is unconditional, so this is test-only there.
#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
pub(crate) fn softmax_inplace_scalar(x: &mut [f32], max_val: f32) {
    let mut sum = 0.0f32;
    for v in x.iter_mut() {
        *v = (*v - max_val).exp();
        sum += *v;
    }
    let inv_sum = 1.0 / sum;
    for v in x.iter_mut() {
        *v *= inv_sum;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn softmax_inplace_avx2(x: &mut [f32], max_val: f32) {
    let n = x.len();
    let _vmax = _mm256_set1_ps(max_val);

    // Compute exp(x - max)
    // Note: We use a fast exp approximation here
    let mut sum = 0.0f32;
    for v in x.iter_mut() {
        *v = (*v - max_val).exp();
        sum += *v;
    }

    // Divide by sum
    let inv_sum = 1.0 / sum;
    let vinv = _mm256_set1_ps(inv_sum);
    let chunks = n / 8;

    for i in 0..chunks {
        let offset = i * 8;
        let vx = _mm256_loadu_ps(x.as_ptr().add(offset));
        let result = _mm256_mul_ps(vx, vinv);
        _mm256_storeu_ps(x.as_mut_ptr().add(offset), result);
    }

    for item in x.iter_mut().take(n).skip(chunks * 8) {
        *item *= inv_sum;
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn softmax_inplace_neon(x: &mut [f32], max_val: f32) {
    let n = x.len();

    // Compute exp(x - max) - still use scalar for exp() as NEON doesn't have native exp
    let mut sum = 0.0f32;
    for v in x.iter_mut() {
        *v = (*v - max_val).exp();
        sum += *v;
    }

    // Divide by sum using NEON
    let inv_sum = 1.0 / sum;
    let vinv = vdupq_n_f32(inv_sum);
    let chunks = n / 4;

    for i in 0..chunks {
        let offset = i * 4;
        let vx = vld1q_f32(x.as_ptr().add(offset));
        let result = vmulq_f32(vx, vinv);
        vst1q_f32(x.as_mut_ptr().add(offset), result);
    }

    for v in &mut x[chunks * 4..n] {
        *v *= inv_sum;
    }
}

// =============================================================================
// RMS Norm (SIMD-optimized)
// =============================================================================

/// Compute sum of squares for RMS norm
pub fn sum_of_squares(x: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma() {
            // SAFETY: has_avx2_fma() confirmed AVX2+FMA support above before this
            // #[target_feature(enable = "avx2,fma")] call.
            return unsafe { sum_of_squares_avx2(x) };
        }
        // Falls through to scalar when FMA is absent (no plain-AVX2 variant).
        x.iter().map(|&v| v * v).sum()
    }

    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on aarch64; these intrinsics are always available.
        unsafe { sum_of_squares_neon(x) }
    }

    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    x.iter().map(|&v| v * v).sum()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn sum_of_squares_avx2(x: &[f32]) -> f32 {
    let n = x.len();
    let chunks = n / 8;
    let mut sum = _mm256_setzero_ps();

    for i in 0..chunks {
        let offset = i * 8;
        let vx = _mm256_loadu_ps(x.as_ptr().add(offset));
        sum = _mm256_fmadd_ps(vx, vx, sum);
    }

    let mut result = hsum_avx2(sum);

    for item in x.iter().take(n).skip(chunks * 8) {
        result += item * item;
    }

    result
}

#[cfg(target_arch = "aarch64")]
unsafe fn sum_of_squares_neon(x: &[f32]) -> f32 {
    let n = x.len();
    let chunks = n / 4;
    let mut sum = vdupq_n_f32(0.0);

    for i in 0..chunks {
        let offset = i * 4;
        let vx = vld1q_f32(x.as_ptr().add(offset));
        sum = vfmaq_f32(sum, vx, vx);
    }

    let mut result = vaddvq_f32(sum);

    for &v in &x[chunks * 4..n] {
        result += v * v;
    }

    result
}

/// Apply RMS normalization: out = x / rms * weight
pub fn rms_norm(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
    debug_assert_eq!(x.len(), weight.len());
    debug_assert_eq!(x.len(), out.len());

    let n = x.len();
    let ss = sum_of_squares(x);
    let rms = (ss / n as f32 + eps).sqrt();
    let inv_rms = 1.0 / rms;

    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() {
            // SAFETY: has_avx2() confirmed AVX2 support above before this
            // #[target_feature(enable = "avx2")] call.
            unsafe {
                rms_norm_avx2(x, weight, inv_rms, out);
            }
        } else {
            rms_norm_scale_scalar(x, weight, inv_rms, out);
        }
    }

    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on aarch64; these intrinsics are always available.
        unsafe {
            rms_norm_neon(x, weight, inv_rms, out);
        }
    }

    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    rms_norm_scale_scalar(x, weight, inv_rms, out);
}

/// Scalar reference for [`rms_norm`]'s scale step, and its fallback on x86_64
/// without AVX2. `inv_rms` is the already-computed `1 / rms` (the caller does
/// that reduction). See [`fma_f32_scalar`] for why this is never `cfg`-gated.
// Off x86_64 the SIMD arm is unconditional, so this is test-only there.
#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
pub(crate) fn rms_norm_scale_scalar(x: &[f32], weight: &[f32], inv_rms: f32, out: &mut [f32]) {
    for ((o, &x_v), &w) in out.iter_mut().zip(x.iter()).zip(weight.iter()) {
        *o = x_v * inv_rms * w;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn rms_norm_avx2(x: &[f32], weight: &[f32], inv_rms: f32, out: &mut [f32]) {
    let n = x.len();
    let chunks = n / 8;
    let vinv_rms = _mm256_set1_ps(inv_rms);

    for i in 0..chunks {
        let offset = i * 8;
        let vx = _mm256_loadu_ps(x.as_ptr().add(offset));
        let vw = _mm256_loadu_ps(weight.as_ptr().add(offset));
        let scaled = _mm256_mul_ps(vx, vinv_rms);
        let result = _mm256_mul_ps(scaled, vw);
        _mm256_storeu_ps(out.as_mut_ptr().add(offset), result);
    }

    for i in (chunks * 8)..n {
        out[i] = x[i] * inv_rms * weight[i];
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn rms_norm_neon(x: &[f32], weight: &[f32], inv_rms: f32, out: &mut [f32]) {
    let n = x.len();
    let chunks = n / 4;
    let vinv_rms = vdupq_n_f32(inv_rms);

    for i in 0..chunks {
        let offset = i * 4;
        let vx = vld1q_f32(x.as_ptr().add(offset));
        let vw = vld1q_f32(weight.as_ptr().add(offset));
        let scaled = vmulq_f32(vx, vinv_rms);
        let result = vmulq_f32(scaled, vw);
        vst1q_f32(out.as_mut_ptr().add(offset), result);
    }

    for i in (chunks * 4)..n {
        out[i] = x[i] * inv_rms * weight[i];
    }
}

// =============================================================================
// Fused Quantized Dot Products
// =============================================================================
//
// These compute dot(dequant(blocks), x) without materializing the full
// dequantized vector, saving both the allocation and the extra memory read.

use crate::tensor::quant::{BlockQ4_0, BlockQ4K, BlockQ5K, BlockQ6K, BlockQ8_0, BlockQ8K};

/// Fused dot product: Q4_0 blocks against f32 vector (32 elements/block)
pub fn dot_q4_0(weights: &[BlockQ4_0], x: &[f32]) -> f32 {
    debug_assert!(x.len() >= weights.len() * 32);
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma() && x.len() >= weights.len() * 32 {
            // SAFETY: has_avx2_fma() confirmed AVX2+FMA support before this
            // #[target_feature(enable = "avx2,fma")] call, and `x` holds 32
            // floats per block (checked just above), every element read.
            return unsafe { dot_q4_0_avx2(weights, x) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if x.len() >= weights.len() * 32 {
            // SAFETY: NEON is baseline on aarch64; `x` holds 32 floats per
            // block, every element the kernel reads.
            return unsafe { dot_q4_0_neon(weights, x) };
        }
    }
    dot_q4_0_scalar(weights, x)
}

/// Scalar reference for [`dot_q4_0`].
fn dot_q4_0_scalar(weights: &[BlockQ4_0], x: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    let mut offset = 0;

    for block in weights {
        let d = block.d.to_f32();
        let mut acc_lo = 0.0f32;
        let mut acc_hi = 0.0f32;

        for i in 0..16 {
            let byte = block.qs[i];
            acc_lo += ((byte & 0x0F) as i32 - 8) as f32 * x[offset + i];
            acc_hi += (((byte >> 4) & 0x0F) as i32 - 8) as f32 * x[offset + i + 16];
        }

        sum += d * (acc_lo + acc_hi);
        offset += 32;
    }

    sum
}

/// Fused dot product: Q8_0 blocks against f32 vector (32 elements/block)
pub fn dot_q8_0(weights: &[BlockQ8_0], x: &[f32]) -> f32 {
    debug_assert!(x.len() >= weights.len() * 32);
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma() && x.len() >= weights.len() * 32 {
            // SAFETY: has_avx2_fma() confirmed AVX2+FMA support before this
            // #[target_feature(enable = "avx2,fma")] call, and `x` holds at
            // least 32 floats per block (checked just above), which is every
            // element the kernel reads.
            return unsafe { dot_q8_0_avx2(weights, x) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if x.len() >= weights.len() * 32 {
            // SAFETY: NEON is baseline on aarch64; `x` holds at least 32
            // floats per block, every element the kernel reads.
            return unsafe { dot_q8_0_neon(weights, x) };
        }
    }
    dot_q8_0_scalar(weights, x)
}

/// Scalar Q8_0 dot (fallback, and the reference the SIMD kernels are
/// tested against).
fn dot_q8_0_scalar(weights: &[BlockQ8_0], x: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    let mut offset = 0;

    for block in weights {
        let d = block.d.to_f32();
        let mut acc = 0.0f32;

        for i in 0..32 {
            acc += block.qs[i] as f32 * x[offset + i];
        }

        sum += d * acc;
        offset += 32;
    }

    sum
}

/// AVX2+FMA Q8_0 dot: each block's 32 int8 quants are widened to f32 eight
/// at a time and FMA'd against `x` in two independent accumulator chains;
/// the block sum is then folded into the running total scaled by the
/// block's `d` with one more FMA. Same math as the scalar kernel, with
/// rounding-level differences (summation order and FMA contraction).
///
/// # Safety
/// Requires AVX2 and FMA, and `x.len() >= weights.len() * 32`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_q8_0_avx2(weights: &[BlockQ8_0], x: &[f32]) -> f32 {
    let mut total = _mm256_setzero_ps();
    let xp = x.as_ptr();
    for (b, block) in weights.iter().enumerate() {
        let q = block.qs.as_ptr() as *const __m128i;
        let xb = xp.add(b * 32);
        // SAFETY (all loads): `qs` is 32 bytes (two unaligned 16-byte
        // loads); `xb..xb+32` is in bounds per the function contract.
        let q_lo = _mm_loadu_si128(q);
        let q_hi = _mm_loadu_si128(q.add(1));
        let f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q_lo));
        let f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q_lo, 8)));
        let f2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q_hi));
        let f3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q_hi, 8)));
        let a = _mm256_mul_ps(f0, _mm256_loadu_ps(xb));
        let c = _mm256_mul_ps(f1, _mm256_loadu_ps(xb.add(8)));
        let a = _mm256_fmadd_ps(f2, _mm256_loadu_ps(xb.add(16)), a);
        let c = _mm256_fmadd_ps(f3, _mm256_loadu_ps(xb.add(24)), c);
        let d = _mm256_set1_ps(block.d.to_f32());
        total = _mm256_fmadd_ps(d, _mm256_add_ps(a, c), total);
    }
    hsum_avx2(total)
}

/// NEON Q8_0 dot: as `dot_q8_0_avx2`, four lanes at a time.
///
/// # Safety
/// `x.len() >= weights.len() * 32`.
#[cfg(target_arch = "aarch64")]
unsafe fn dot_q8_0_neon(weights: &[BlockQ8_0], x: &[f32]) -> f32 {
    let mut total = vdupq_n_f32(0.0);
    let xp = x.as_ptr();
    for (b, block) in weights.iter().enumerate() {
        let xb = xp.add(b * 32);
        // SAFETY (all loads): `qs` is 32 bytes; `xb..xb+32` is in bounds per
        // the function contract.
        let q0 = vld1q_s8(block.qs.as_ptr());
        let q1 = vld1q_s8(block.qs.as_ptr().add(16));
        let mut acc = vdupq_n_f32(0.0);
        for (i, q) in [q0, q1].into_iter().enumerate() {
            let lo = vmovl_s8(vget_low_s8(q));
            let hi = vmovl_s8(vget_high_s8(q));
            let base = xb.add(i * 16);
            acc = vfmaq_f32(
                acc,
                vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo))),
                vld1q_f32(base),
            );
            acc = vfmaq_f32(
                acc,
                vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo))),
                vld1q_f32(base.add(4)),
            );
            acc = vfmaq_f32(
                acc,
                vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi))),
                vld1q_f32(base.add(8)),
            );
            acc = vfmaq_f32(
                acc,
                vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi))),
                vld1q_f32(base.add(12)),
            );
        }
        total = vfmaq_n_f32(total, acc, block.d.to_f32());
    }
    vaddvq_f32(total)
}

/// Sums of `x` over each 32-element K-quant sub-block:
/// `out[i] = sum(x[32 * i..32 * i + 32])`, for every `i < out.len()`.
///
/// The Q4_K / Q5_K dots need these for their `dmin * min * sum(x)` term.
/// They depend only on `x`, so a matvec computes them once (here) and hands
/// them to every row's [`dot_q4_k`] / [`dot_q5_k`] instead of each row
/// re-summing the whole input. Eight independent lane accumulators, then a
/// fixed pairwise fold: the order is the same on every target, so the sums
/// do not depend on the SIMD level (the dots built on them still do, at
/// float-rounding level: each kernel adds its terms in its own order).
///
/// # Panics
/// If `x.len() < out.len() * 32`.
pub fn kquant_x_sums(x: &[f32], out: &mut [f32]) {
    assert!(
        x.len() >= out.len() * 32,
        "x too short for its sub-block sums"
    );
    for (o, sub) in out.iter_mut().zip(x.as_chunks::<32>().0) {
        let mut acc = [0.0f32; 8];
        for lanes in sub.as_chunks::<8>().0 {
            for (a, &v) in acc.iter_mut().zip(lanes) {
                *a += v;
            }
        }
        *o = ((acc[0] + acc[4]) + (acc[2] + acc[6])) + ((acc[1] + acc[5]) + (acc[3] + acc[7]));
    }
}

/// Fused dot product: Q4_K blocks against f32 vector (256 elements/block)
///
/// Separates the scale*q and dmin*min terms so that the inner loops only
/// accumulate integer-weighted sums, multiplying by the per-sub-block
/// scale/min factors once per 32-element group. `x_sums` holds the input's
/// per-sub-block sums from [`kquant_x_sums`] (eight per block), shared by
/// every row of a matvec.
///
/// # Panics
/// If `x` holds fewer than 256 or `x_sums` fewer than 8 values per block
/// (bounds-checked; never an out-of-bounds read).
pub fn dot_q4_k(weights: &[BlockQ4K], x: &[f32], x_sums: &[f32]) -> f32 {
    let fits = x.len() >= weights.len() * 256 && x_sums.len() >= weights.len() * 8;
    debug_assert!(fits, "dot_q4_k: input or sub-block sums too short");
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma() && fits {
            // SAFETY: has_avx2_fma() confirmed AVX2+FMA support before this
            // #[target_feature(enable = "avx2,fma")] call, and `x` / `x_sums`
            // hold 256 / 8 floats per block (checked just above), every
            // element read.
            return unsafe { dot_q4_k_avx2(weights, x, x_sums) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if fits {
            // SAFETY: NEON is baseline on aarch64; `x` / `x_sums` hold 256 / 8
            // floats per block (checked just above), every element read.
            return unsafe { dot_q4_k_neon(weights, x, x_sums) };
        }
    }
    // Too-short inputs reach the bounds-checked scalar kernel, which panics.
    dot_q4_k_scalar(weights, x, x_sums)
}

/// `dmin * min[sb]` for a block's eight sub-blocks, ready to dot with that
/// block's eight [`kquant_x_sums`]. Only the SIMD kernels use it.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[inline(always)]
fn kquant_min_factors(dmin: f32, mins: &[u8; 8]) -> [f32; 8] {
    std::array::from_fn(|i| dmin * mins[i] as f32)
}

/// AVX2+FMA Q4_K dot. Per 32-element sub-block it accumulates
/// `sum(q * x)` as a vector and folds `d * scale * qx` into the running
/// total; the `dmin * min * sum(x)` terms take the precomputed sub-block
/// sums, one 8-lane FMA per block into a separate accumulator subtracted at
/// the end — the scalar kernel's math, vectorized, with rounding-level
/// differences (summation order and FMA contraction).
///
/// # Safety
/// Requires AVX2 and FMA, `x.len() >= weights.len() * 256` and
/// `x_sums.len() >= weights.len() * 8`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_q4_k_avx2(weights: &[BlockQ4K], x: &[f32], x_sums: &[f32]) -> f32 {
    let mut total = _mm256_setzero_ps();
    let mut min_total = _mm256_setzero_ps();
    let mask = _mm_set1_epi8(0x0F);
    for (b, block) in weights.iter().enumerate() {
        let d = block.d.to_f32();
        let (scales, mins) = q4k_scales_mins(&block.scales);
        let mf = kquant_min_factors(block.dmin.to_f32(), &mins);
        // SAFETY: `x_sums` holds eight floats per block.
        min_total = _mm256_fmadd_ps(
            _mm256_loadu_ps(mf.as_ptr()),
            _mm256_loadu_ps(x_sums.as_ptr().add(b * 8)),
            min_total,
        );
        let xb = x.as_ptr().add(b * 256);
        for g in 0..4 {
            // SAFETY (all loads): `qs` holds 128 bytes (g*32+16+16 <= 128);
            // `x` reads stay inside this block's 256 floats.
            let q = block.qs.as_ptr().add(g * 32) as *const __m128i;
            let raw = [_mm_loadu_si128(q), _mm_loadu_si128(q.add(1))];
            for half in 0..2 {
                // half 0: low nibbles (sub-block 2g); half 1: high (2g+1).
                let xs = xb.add(g * 64 + half * 32);
                let mut qx = _mm256_setzero_ps();
                for (r, &v) in raw.iter().enumerate() {
                    let nib = if half == 0 {
                        _mm_and_si128(v, mask)
                    } else {
                        _mm_and_si128(_mm_srli_epi16(v, 4), mask)
                    };
                    let f_lo = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(nib));
                    let f_hi = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(nib, 8)));
                    let x0 = _mm256_loadu_ps(xs.add(r * 16));
                    let x1 = _mm256_loadu_ps(xs.add(r * 16 + 8));
                    qx = _mm256_fmadd_ps(f_lo, x0, qx);
                    qx = _mm256_fmadd_ps(f_hi, x1, qx);
                }
                let sb = 2 * g + half;
                total = _mm256_fmadd_ps(_mm256_set1_ps(d * scales[sb] as f32), qx, total);
            }
        }
    }
    hsum_avx2(total) - hsum_avx2(min_total)
}

/// NEON Q4_K dot: as `dot_q4_k_avx2`, four lanes at a time.
///
/// # Safety
/// `x.len() >= weights.len() * 256` and `x_sums.len() >= weights.len() * 8`.
#[cfg(target_arch = "aarch64")]
unsafe fn dot_q4_k_neon(weights: &[BlockQ4K], x: &[f32], x_sums: &[f32]) -> f32 {
    let mut total = vdupq_n_f32(0.0);
    let mut min_total = vdupq_n_f32(0.0);
    let mask = vdupq_n_u8(0x0F);
    for (b, block) in weights.iter().enumerate() {
        let d = block.d.to_f32();
        let (scales, mins) = q4k_scales_mins(&block.scales);
        let mf = kquant_min_factors(block.dmin.to_f32(), &mins);
        // SAFETY: `x_sums` holds eight floats per block.
        let sp = x_sums.as_ptr().add(b * 8);
        min_total = vfmaq_f32(min_total, vld1q_f32(mf.as_ptr()), vld1q_f32(sp));
        min_total = vfmaq_f32(
            min_total,
            vld1q_f32(mf.as_ptr().add(4)),
            vld1q_f32(sp.add(4)),
        );
        let xb = x.as_ptr().add(b * 256);
        for g in 0..4 {
            // SAFETY (all loads): `qs` holds 128 bytes; `x` reads stay
            // inside this block's 256 floats.
            let raw = [
                vld1q_u8(block.qs.as_ptr().add(g * 32)),
                vld1q_u8(block.qs.as_ptr().add(g * 32 + 16)),
            ];
            for half in 0..2 {
                let xs = xb.add(g * 64 + half * 32);
                let mut qx = vdupq_n_f32(0.0);
                for (r, &v) in raw.iter().enumerate() {
                    let nib = if half == 0 {
                        vandq_u8(v, mask)
                    } else {
                        vshrq_n_u8::<4>(v)
                    };
                    let lo = vmovl_u8(vget_low_u8(nib));
                    let hi = vmovl_u8(vget_high_u8(nib));
                    let parts = [
                        vmovl_u16(vget_low_u16(lo)),
                        vmovl_u16(vget_high_u16(lo)),
                        vmovl_u16(vget_low_u16(hi)),
                        vmovl_u16(vget_high_u16(hi)),
                    ];
                    for (p, &q) in parts.iter().enumerate() {
                        let xv = vld1q_f32(xs.add(r * 16 + p * 4));
                        qx = vfmaq_f32(qx, vcvtq_f32_u32(q), xv);
                    }
                }
                let sb = 2 * g + half;
                total = vfmaq_n_f32(total, qx, d * scales[sb] as f32);
            }
        }
    }
    vaddvq_f32(total) - vaddvq_f32(min_total)
}

/// AVX2+FMA Q6_K dot: the scalar kernel's per-element terms
/// `d * scale * q * x`, eight lanes at a time into four independent
/// accumulators (one per quarter of each 128-element half), with
/// rounding-level differences (summation order and FMA contraction).
///
/// # Safety
/// Requires AVX2 and FMA, and `x.len() >= weights.len() * 256`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_q6_k_avx2(weights: &[BlockQ6K], x: &[f32]) -> f32 {
    // One accumulator per `k` (q1..q4): four independent FMA chains instead
    // of a single latency-bound one, summed at the end.
    let mut acc = [_mm256_setzero_ps(); 4];
    let m4 = _mm256_set1_epi32(0x0F);
    let m2 = _mm256_set1_epi32(0x03);
    let bias = _mm256_set1_epi32(32);
    for (b, block) in weights.iter().enumerate() {
        let d = block.d.to_f32();
        let xb = x.as_ptr().add(b * 256);
        for n in 0..2 {
            let ql = block.ql.as_ptr().add(n * 64);
            let qh = block.qh.as_ptr().add(n * 32);
            let sc = n * 8;
            let xo = xb.add(n * 128);
            for c in 0..4 {
                let l0 = c * 8;
                let is = l0 / 16;
                // SAFETY (all loads): 8-byte loads at `ql + l0 (+32)` and
                // `qh + l0` stay inside `ql` (128 B) / `qh` (64 B); `x`
                // reads stay inside this block's 256 floats.
                let a = _mm256_cvtepu8_epi32(_mm_loadl_epi64(ql.add(l0) as *const __m128i));
                let bq = _mm256_cvtepu8_epi32(_mm_loadl_epi64(ql.add(l0 + 32) as *const __m128i));
                let h = _mm256_cvtepu8_epi32(_mm_loadl_epi64(qh.add(l0) as *const __m128i));
                let q1 = _mm256_or_si256(
                    _mm256_and_si256(a, m4),
                    _mm256_slli_epi32(_mm256_and_si256(h, m2), 4),
                );
                let q2 = _mm256_or_si256(
                    _mm256_and_si256(bq, m4),
                    _mm256_slli_epi32(_mm256_and_si256(_mm256_srli_epi32(h, 2), m2), 4),
                );
                let q3 = _mm256_or_si256(
                    _mm256_srli_epi32(a, 4),
                    _mm256_slli_epi32(_mm256_and_si256(_mm256_srli_epi32(h, 4), m2), 4),
                );
                let q4 = _mm256_or_si256(
                    _mm256_srli_epi32(bq, 4),
                    _mm256_slli_epi32(_mm256_and_si256(_mm256_srli_epi32(h, 6), m2), 4),
                );
                for (k, q) in [q1, q2, q3, q4].into_iter().enumerate() {
                    let qf = _mm256_cvtepi32_ps(_mm256_sub_epi32(q, bias));
                    let s = d * block.scales[sc + is + 2 * k] as f32;
                    let xv = _mm256_loadu_ps(xo.add(l0 + 32 * k));
                    acc[k] = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_set1_ps(s), qf), xv, acc[k]);
                }
            }
        }
    }
    hsum_avx2(_mm256_add_ps(
        _mm256_add_ps(acc[0], acc[1]),
        _mm256_add_ps(acc[2], acc[3]),
    ))
}

/// NEON Q6_K dot: as `dot_q6_k_avx2`, four lanes at a time.
///
/// # Safety
/// `x.len() >= weights.len() * 256`.
#[cfg(target_arch = "aarch64")]
unsafe fn dot_q6_k_neon(weights: &[BlockQ6K], x: &[f32]) -> f32 {
    // One accumulator per `k` (q1..q4): four independent FMA chains instead
    // of a single latency-bound one, summed at the end.
    let mut acc = [vdupq_n_f32(0.0); 4];
    let m4 = vdup_n_u8(0x0F);
    let m2 = vdup_n_u8(0x03);
    let bias = vdupq_n_s16(32);
    for (b, block) in weights.iter().enumerate() {
        let d = block.d.to_f32();
        let xb = x.as_ptr().add(b * 256);
        for n in 0..2 {
            let ql = block.ql.as_ptr().add(n * 64);
            let qh = block.qh.as_ptr().add(n * 32);
            let sc = n * 8;
            let xo = xb.add(n * 128);
            for c in 0..4 {
                let l0 = c * 8;
                let is = l0 / 16;
                // SAFETY (all loads): 8-byte loads at `ql + l0 (+32)` and
                // `qh + l0` stay inside `ql` (128 B) / `qh` (64 B); `x`
                // reads stay inside this block's 256 floats.
                let a = vld1_u8(ql.add(l0));
                let bq = vld1_u8(ql.add(l0 + 32));
                let h = vld1_u8(qh.add(l0));
                let q1 = vorr_u8(vand_u8(a, m4), vshl_n_u8::<4>(vand_u8(h, m2)));
                let q2 = vorr_u8(
                    vand_u8(bq, m4),
                    vshl_n_u8::<4>(vand_u8(vshr_n_u8::<2>(h), m2)),
                );
                let q3 = vorr_u8(
                    vshr_n_u8::<4>(a),
                    vshl_n_u8::<4>(vand_u8(vshr_n_u8::<4>(h), m2)),
                );
                let q4 = vorr_u8(vshr_n_u8::<4>(bq), vshl_n_u8::<4>(vshr_n_u8::<6>(h)));
                for (k, q) in [q1, q2, q3, q4].into_iter().enumerate() {
                    let w = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(q)), bias);
                    let s = d * block.scales[sc + is + 2 * k] as f32;
                    let xs = xo.add(l0 + 32 * k);
                    let lo = vcvtq_f32_s32(vmovl_s16(vget_low_s16(w)));
                    let hi = vcvtq_f32_s32(vmovl_s16(vget_high_s16(w)));
                    acc[k] = vfmaq_f32(acc[k], vmulq_n_f32(lo, s), vld1q_f32(xs));
                    acc[k] = vfmaq_f32(acc[k], vmulq_n_f32(hi, s), vld1q_f32(xs.add(4)));
                }
            }
        }
    }
    vaddvq_f32(vaddq_f32(
        vaddq_f32(acc[0], acc[1]),
        vaddq_f32(acc[2], acc[3]),
    ))
}

/// AVX2+FMA Q5_K dot: `dot_q4_k_avx2` plus each element's fifth bit from
/// `qh` (bit `2g + half` of `qh[l]`, worth 16).
///
/// # Safety
/// Requires AVX2 and FMA, `x.len() >= weights.len() * 256` and
/// `x_sums.len() >= weights.len() * 8`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_q5_k_avx2(weights: &[BlockQ5K], x: &[f32], x_sums: &[f32]) -> f32 {
    let mut total = _mm256_setzero_ps();
    let mut min_total = _mm256_setzero_ps();
    let mask = _mm_set1_epi8(0x0F);
    let one = _mm_set1_epi8(1);
    for (b, block) in weights.iter().enumerate() {
        let d = block.d.to_f32();
        let (scales, mins) = q4k_scales_mins(&block.scales);
        let mf = kquant_min_factors(block.dmin.to_f32(), &mins);
        // SAFETY: `x_sums` holds eight floats per block.
        min_total = _mm256_fmadd_ps(
            _mm256_loadu_ps(mf.as_ptr()),
            _mm256_loadu_ps(x_sums.as_ptr().add(b * 8)),
            min_total,
        );
        let xb = x.as_ptr().add(b * 256);
        // SAFETY (all loads): `qh` is 32 bytes, `qs` 128; `x` reads stay
        // inside this block's 256 floats.
        let qhp = block.qh.as_ptr() as *const __m128i;
        let qh = [_mm_loadu_si128(qhp), _mm_loadu_si128(qhp.add(1))];
        for g in 0..4 {
            let q = block.qs.as_ptr().add(g * 32) as *const __m128i;
            let raw = [_mm_loadu_si128(q), _mm_loadu_si128(q.add(1))];
            for half in 0..2 {
                let shift = _mm_cvtsi32_si128((2 * g + half) as i32);
                let xs = xb.add(g * 64 + half * 32);
                let mut qx = _mm256_setzero_ps();
                for r in 0..2 {
                    let nib = if half == 0 {
                        _mm_and_si128(raw[r], mask)
                    } else {
                        _mm_and_si128(_mm_srli_epi16(raw[r], 4), mask)
                    };
                    // Bit `shift` of each qh byte, moved to bit 4. A 16-bit
                    // lane shift drags the neighbouring byte's bits into the
                    // top of each byte; the `& 1` keeps only the wanted one.
                    let hb = _mm_and_si128(_mm_srl_epi16(qh[r], shift), one);
                    let v = _mm_or_si128(nib, _mm_slli_epi16(hb, 4));
                    let f_lo = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(v));
                    let f_hi = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(v, 8)));
                    let x0 = _mm256_loadu_ps(xs.add(r * 16));
                    let x1 = _mm256_loadu_ps(xs.add(r * 16 + 8));
                    qx = _mm256_fmadd_ps(f_lo, x0, qx);
                    qx = _mm256_fmadd_ps(f_hi, x1, qx);
                }
                let sb = 2 * g + half;
                total = _mm256_fmadd_ps(_mm256_set1_ps(d * scales[sb] as f32), qx, total);
            }
        }
    }
    hsum_avx2(total) - hsum_avx2(min_total)
}

/// NEON Q5_K dot: as `dot_q5_k_avx2`, four lanes at a time.
///
/// # Safety
/// `x.len() >= weights.len() * 256` and `x_sums.len() >= weights.len() * 8`.
#[cfg(target_arch = "aarch64")]
unsafe fn dot_q5_k_neon(weights: &[BlockQ5K], x: &[f32], x_sums: &[f32]) -> f32 {
    let mut total = vdupq_n_f32(0.0);
    let mut min_total = vdupq_n_f32(0.0);
    let mask = vdupq_n_u8(0x0F);
    let one = vdupq_n_u8(1);
    for (b, block) in weights.iter().enumerate() {
        let d = block.d.to_f32();
        let (scales, mins) = q4k_scales_mins(&block.scales);
        let mf = kquant_min_factors(block.dmin.to_f32(), &mins);
        // SAFETY: `x_sums` holds eight floats per block.
        let sp = x_sums.as_ptr().add(b * 8);
        min_total = vfmaq_f32(min_total, vld1q_f32(mf.as_ptr()), vld1q_f32(sp));
        min_total = vfmaq_f32(
            min_total,
            vld1q_f32(mf.as_ptr().add(4)),
            vld1q_f32(sp.add(4)),
        );
        let xb = x.as_ptr().add(b * 256);
        // SAFETY (all loads): `qh` is 32 bytes, `qs` 128; `x` reads stay
        // inside this block's 256 floats.
        let qh = [
            vld1q_u8(block.qh.as_ptr()),
            vld1q_u8(block.qh.as_ptr().add(16)),
        ];
        for g in 0..4 {
            let raw = [
                vld1q_u8(block.qs.as_ptr().add(g * 32)),
                vld1q_u8(block.qs.as_ptr().add(g * 32 + 16)),
            ];
            for half in 0..2 {
                let shift = vdupq_n_s8(-((2 * g + half) as i8));
                let xs = xb.add(g * 64 + half * 32);
                let mut qx = vdupq_n_f32(0.0);
                for r in 0..2 {
                    let nib = if half == 0 {
                        vandq_u8(raw[r], mask)
                    } else {
                        vshrq_n_u8::<4>(raw[r])
                    };
                    let hb = vandq_u8(vshlq_u8(qh[r], shift), one);
                    let v = vorrq_u8(nib, vshlq_n_u8::<4>(hb));
                    let lo = vmovl_u8(vget_low_u8(v));
                    let hi = vmovl_u8(vget_high_u8(v));
                    let parts = [
                        vmovl_u16(vget_low_u16(lo)),
                        vmovl_u16(vget_high_u16(lo)),
                        vmovl_u16(vget_low_u16(hi)),
                        vmovl_u16(vget_high_u16(hi)),
                    ];
                    for (p, &q) in parts.iter().enumerate() {
                        let xv = vld1q_f32(xs.add(r * 16 + p * 4));
                        qx = vfmaq_f32(qx, vcvtq_f32_u32(q), xv);
                    }
                }
                let sb = 2 * g + half;
                total = vfmaq_n_f32(total, qx, d * scales[sb] as f32);
            }
        }
    }
    vaddvq_f32(total) - vaddvq_f32(min_total)
}

/// AVX2+FMA Q4_0 dot: low nibbles weight `x[0..16]`, high nibbles
/// `x[16..32]`, each minus 8, scaled by the block's `d`.
///
/// # Safety
/// Requires AVX2 and FMA, and `x.len() >= weights.len() * 32`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_q4_0_avx2(weights: &[BlockQ4_0], x: &[f32]) -> f32 {
    let mut total = _mm256_setzero_ps();
    let mask = _mm_set1_epi8(0x0F);
    let eight = _mm256_set1_epi32(8);
    for (b, block) in weights.iter().enumerate() {
        // SAFETY (all loads): `qs` is 16 bytes; `x` reads stay inside this
        // block's 32 floats.
        let v = _mm_loadu_si128(block.qs.as_ptr() as *const __m128i);
        let xb = x.as_ptr().add(b * 32);
        let lo = _mm_and_si128(v, mask);
        let hi = _mm_and_si128(_mm_srli_epi16(v, 4), mask);
        let mut acc = _mm256_setzero_ps();
        for (h, nib) in [lo, hi].into_iter().enumerate() {
            let a = _mm256_sub_epi32(_mm256_cvtepu8_epi32(nib), eight);
            let c = _mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(nib, 8)), eight);
            acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(a), _mm256_loadu_ps(xb.add(h * 16)), acc);
            acc = _mm256_fmadd_ps(
                _mm256_cvtepi32_ps(c),
                _mm256_loadu_ps(xb.add(h * 16 + 8)),
                acc,
            );
        }
        total = _mm256_fmadd_ps(_mm256_set1_ps(block.d.to_f32()), acc, total);
    }
    hsum_avx2(total)
}

/// NEON Q4_0 dot: as `dot_q4_0_avx2`, four lanes at a time.
///
/// # Safety
/// `x.len() >= weights.len() * 32`.
#[cfg(target_arch = "aarch64")]
unsafe fn dot_q4_0_neon(weights: &[BlockQ4_0], x: &[f32]) -> f32 {
    let mut total = vdupq_n_f32(0.0);
    let mask = vdupq_n_u8(0x0F);
    let eight = vdupq_n_s32(8);
    for (b, block) in weights.iter().enumerate() {
        // SAFETY (all loads): `qs` is 16 bytes; `x` reads stay inside this
        // block's 32 floats.
        let v = vld1q_u8(block.qs.as_ptr());
        let xb = x.as_ptr().add(b * 32);
        let mut acc = vdupq_n_f32(0.0);
        for (h, nib) in [vandq_u8(v, mask), vshrq_n_u8::<4>(v)]
            .into_iter()
            .enumerate()
        {
            let lo = vmovl_u8(vget_low_u8(nib));
            let hi = vmovl_u8(vget_high_u8(nib));
            let parts = [
                vmovl_u16(vget_low_u16(lo)),
                vmovl_u16(vget_high_u16(lo)),
                vmovl_u16(vget_low_u16(hi)),
                vmovl_u16(vget_high_u16(hi)),
            ];
            for (p, &q) in parts.iter().enumerate() {
                let qf = vcvtq_f32_s32(vsubq_s32(vreinterpretq_s32_u32(q), eight));
                acc = vfmaq_f32(acc, qf, vld1q_f32(xb.add(h * 16 + p * 4)));
            }
        }
        total = vfmaq_n_f32(total, acc, block.d.to_f32());
    }
    vaddvq_f32(total)
}

/// Unpack a Q4_K/Q5_K block's eight 6-bit sub-block scales and mins.
#[inline(always)]
fn q4k_scales_mins(packed: &[u8; 12]) -> ([u8; 8], [u8; 8]) {
    let mut scales = [0u8; 8];
    let mut mins = [0u8; 8];
    for j in 0..4 {
        scales[j] = packed[j] & 0x3F;
        mins[j] = packed[j + 4] & 0x3F;
    }
    for j in 4..8 {
        scales[j] = (packed[j + 4] & 0x0F) | ((packed[j - 4] >> 6) << 4);
        mins[j] = ((packed[j + 4] >> 4) & 0x0F) | ((packed[j] >> 6) << 4);
    }
    (scales, mins)
}

/// Scalar reference for [`dot_q4_k`].
fn dot_q4_k_scalar(weights: &[BlockQ4K], x: &[f32], x_sums: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    let mut x_off = 0;

    for block in weights {
        let d = block.d.to_f32();
        let dmin = block.dmin.to_f32();
        let (scales, mins) = q4k_scales_mins(&block.scales);

        let mut qs_ptr = 0;
        let mut is = 0;

        for _ in 0..4 {
            let d1 = d * scales[is] as f32;
            let m1 = dmin * mins[is] as f32;
            let d2 = d * scales[is + 1] as f32;
            let m2 = dmin * mins[is + 1] as f32;

            let mut q_acc1 = 0.0f32;
            for l in 0..32 {
                let q = (block.qs[qs_ptr + l] & 0x0F) as f32;
                q_acc1 += q * x[x_off + l];
            }
            sum += d1 * q_acc1 - m1 * x_sums[x_off / 32];
            x_off += 32;

            let mut q_acc2 = 0.0f32;
            for l in 0..32 {
                let q = ((block.qs[qs_ptr + l] >> 4) & 0x0F) as f32;
                q_acc2 += q * x[x_off + l];
            }
            sum += d2 * q_acc2 - m2 * x_sums[x_off / 32];
            x_off += 32;

            qs_ptr += 32;
            is += 2;
        }
    }

    sum
}

/// Fused dot product: Q5_K blocks against f32 vector (256 elements/block).
/// `x_sums` as for [`dot_q4_k`].
///
/// # Panics
/// If `x` holds fewer than 256 or `x_sums` fewer than 8 values per block
/// (bounds-checked; never an out-of-bounds read).
pub fn dot_q5_k(weights: &[BlockQ5K], x: &[f32], x_sums: &[f32]) -> f32 {
    let fits = x.len() >= weights.len() * 256 && x_sums.len() >= weights.len() * 8;
    debug_assert!(fits, "dot_q5_k: input or sub-block sums too short");
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma() && fits {
            // SAFETY: has_avx2_fma() confirmed AVX2+FMA support before this
            // #[target_feature(enable = "avx2,fma")] call, and `x` / `x_sums`
            // hold 256 / 8 floats per block (checked just above), every
            // element read.
            return unsafe { dot_q5_k_avx2(weights, x, x_sums) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if fits {
            // SAFETY: NEON is baseline on aarch64; `x` / `x_sums` hold 256 / 8
            // floats per block (checked just above), every element read.
            return unsafe { dot_q5_k_neon(weights, x, x_sums) };
        }
    }
    // Too-short inputs reach the bounds-checked scalar kernel, which panics.
    dot_q5_k_scalar(weights, x, x_sums)
}

/// Scalar reference for [`dot_q5_k`].
fn dot_q5_k_scalar(weights: &[BlockQ5K], x: &[f32], x_sums: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    let mut x_off = 0;

    for block in weights {
        let d = block.d.to_f32();
        let dmin = block.dmin.to_f32();
        let (scales, mins) = q4k_scales_mins(&block.scales);

        let mut ql_ptr = 0;
        let mut is = 0;
        let mut u1: u8 = 1;
        let mut u2: u8 = 2;

        for _ in 0..4 {
            let d1 = d * scales[is] as f32;
            let m1 = dmin * mins[is] as f32;
            let d2 = d * scales[is + 1] as f32;
            let m2 = dmin * mins[is + 1] as f32;

            let mut q_acc1 = 0.0f32;
            for l in 0..32 {
                let lo4 = (block.qs[ql_ptr + l] & 0x0F) as f32;
                let hi5 = if block.qh[l] & u1 != 0 { 16.0 } else { 0.0 };
                q_acc1 += (lo4 + hi5) * x[x_off + l];
            }
            sum += d1 * q_acc1 - m1 * x_sums[x_off / 32];
            x_off += 32;

            let mut q_acc2 = 0.0f32;
            for l in 0..32 {
                let hi4 = ((block.qs[ql_ptr + l] >> 4) & 0x0F) as f32;
                let hi5 = if block.qh[l] & u2 != 0 { 16.0 } else { 0.0 };
                q_acc2 += (hi4 + hi5) * x[x_off + l];
            }
            sum += d2 * q_acc2 - m2 * x_sums[x_off / 32];
            x_off += 32;

            ql_ptr += 32;
            is += 2;
            u1 <<= 2;
            u2 <<= 2;
        }
    }

    sum
}

/// Fused dot product: Q6_K blocks against f32 vector (256 elements/block)
pub fn dot_q6_k(weights: &[BlockQ6K], x: &[f32]) -> f32 {
    debug_assert!(x.len() >= weights.len() * 256);
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma() && x.len() >= weights.len() * 256 {
            // SAFETY: has_avx2_fma() confirmed AVX2+FMA support before this
            // #[target_feature(enable = "avx2,fma")] call, and `x` holds 256
            // floats per block (checked just above), every element read.
            return unsafe { dot_q6_k_avx2(weights, x) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if x.len() >= weights.len() * 256 {
            // SAFETY: NEON is baseline on aarch64; `x` holds 256 floats per
            // block, every element the kernel reads.
            return unsafe { dot_q6_k_neon(weights, x) };
        }
    }
    dot_q6_k_scalar(weights, x)
}

/// Scalar reference for [`dot_q6_k`].
fn dot_q6_k_scalar(weights: &[BlockQ6K], x: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    let mut x_off = 0;

    for block in weights {
        let d = block.d.to_f32();

        for n in 0..2 {
            let ql_base = n * 64;
            let qh_base = n * 32;
            let sc_base = n * 8;

            for l in 0..32 {
                let is = l / 16;

                let q1 = ((block.ql[ql_base + l] & 0x0F) | ((block.qh[qh_base + l] & 0x03) << 4))
                    as i32
                    - 32;
                let q2 = ((block.ql[ql_base + l + 32] & 0x0F)
                    | (((block.qh[qh_base + l] >> 2) & 0x03) << 4)) as i32
                    - 32;
                let q3 = ((block.ql[ql_base + l] >> 4)
                    | (((block.qh[qh_base + l] >> 4) & 0x03) << 4)) as i32
                    - 32;
                let q4 = ((block.ql[ql_base + l + 32] >> 4)
                    | (((block.qh[qh_base + l] >> 6) & 0x03) << 4)) as i32
                    - 32;

                let out_base = n * 128;
                let s1 = block.scales[sc_base + is] as f32;
                let s2 = block.scales[sc_base + is + 2] as f32;
                let s3 = block.scales[sc_base + is + 4] as f32;
                let s4 = block.scales[sc_base + is + 6] as f32;

                sum += d * s1 * q1 as f32 * x[x_off + out_base + l];
                sum += d * s2 * q2 as f32 * x[x_off + out_base + l + 32];
                sum += d * s3 * q3 as f32 * x[x_off + out_base + l + 64];
                sum += d * s4 * q4 as f32 * x[x_off + out_base + l + 96];
            }
        }

        x_off += 256;
    }

    sum
}

/// Fused dot product: Q8_K blocks against f32 vector (256 elements/block)
pub fn dot_q8_k(weights: &[BlockQ8K], x: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    let mut offset = 0;

    for block in weights {
        let d = block.d;
        let mut acc = 0.0f32;

        for i in 0..256 {
            acc += block.qs[i] as f32 * x[offset + i];
        }

        sum += d * acc;
        offset += 256;
    }

    sum
}

// =============================================================================
// Tests
// =============================================================================

// =============================================================================
// TurboQuant SIMD helpers
// =============================================================================

/// SIMD-optimized dot product between f32 values and packed sign bits.
///
/// Each bit in `bits` encodes +1 (set) or -1 (clear). This is the hot loop
/// for QJL inner product estimation.
pub fn dot_with_sign_bits_fast(values: &[f32], bits: &[u64], count: usize) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() {
            // SAFETY: has_avx2() confirmed AVX2 support above before this
            // #[target_feature(enable = "avx2")] call.
            return unsafe { dot_sign_bits_avx2(values, bits, count) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on aarch64; these intrinsics are always available.
        return unsafe { dot_sign_bits_neon(values, bits, count) };
    }
    #[allow(unreachable_code)]
    dot_sign_bits_scalar(values, bits, count)
}

fn dot_sign_bits_scalar(values: &[f32], bits: &[u64], count: usize) -> f32 {
    crate::model::turboquant::qjl::dot_with_sign_bits(values, bits, count)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_sign_bits_avx2(values: &[f32], bits: &[u64], count: usize) -> f32 {
    let mut acc = _mm256_setzero_ps();
    let mut scalar_tail = 0.0f32;
    let mut pos = 0;

    for &word in bits.iter() {
        let remaining = count - pos;
        if remaining == 0 {
            break;
        }
        let n = remaining.min(64);
        let mut bit_idx = 0;
        while bit_idx + 8 <= n && pos + 8 <= count {
            let v = _mm256_loadu_ps(values.as_ptr().add(pos));
            let sign_vec = _mm256_set_ps(
                if (word >> (bit_idx + 7)) & 1 == 1 {
                    1.0
                } else {
                    -1.0
                },
                if (word >> (bit_idx + 6)) & 1 == 1 {
                    1.0
                } else {
                    -1.0
                },
                if (word >> (bit_idx + 5)) & 1 == 1 {
                    1.0
                } else {
                    -1.0
                },
                if (word >> (bit_idx + 4)) & 1 == 1 {
                    1.0
                } else {
                    -1.0
                },
                if (word >> (bit_idx + 3)) & 1 == 1 {
                    1.0
                } else {
                    -1.0
                },
                if (word >> (bit_idx + 2)) & 1 == 1 {
                    1.0
                } else {
                    -1.0
                },
                if (word >> (bit_idx + 1)) & 1 == 1 {
                    1.0
                } else {
                    -1.0
                },
                if (word >> bit_idx) & 1 == 1 {
                    1.0
                } else {
                    -1.0
                },
            );
            acc = _mm256_fmadd_ps(v, sign_vec, acc);
            bit_idx += 8;
            pos += 8;
        }
        // Scalar tail
        while bit_idx < n && pos < count {
            let sign = if (word >> bit_idx) & 1 == 1 {
                1.0f32
            } else {
                -1.0f32
            };
            scalar_tail += values[pos] * sign;
            bit_idx += 1;
            pos += 1;
        }
    }

    // Horizontal sum
    let mut sum_arr = [0.0f32; 8];
    _mm256_storeu_ps(sum_arr.as_mut_ptr(), acc);
    sum_arr.iter().sum::<f32>() + scalar_tail
}

#[cfg(target_arch = "aarch64")]
unsafe fn dot_sign_bits_neon(values: &[f32], bits: &[u64], count: usize) -> f32 {
    let ones = vdupq_n_f32(1.0);
    let neg_ones = vdupq_n_f32(-1.0);
    let mut acc = vdupq_n_f32(0.0);
    // Remainder elements (count not a multiple of 4) accumulate here as a
    // plain scalar. They must NOT be broadcast into `acc`'s lanes: `acc` is
    // horizontally reduced by `vaddvq_f32` at the end, so a value added to all
    // four lanes would be counted four times.
    let mut tail = 0.0f32;
    let mut pos = 0;

    for &word in bits.iter() {
        let remaining = count - pos;
        if remaining == 0 {
            break;
        }
        let n = remaining.min(64);
        let mut bit_idx = 0;
        while bit_idx + 4 <= n && pos + 4 <= count {
            let v = vld1q_f32(values.as_ptr().add(pos));
            let mask: [u32; 4] = [
                if (word >> bit_idx) & 1 == 1 {
                    0xFFFFFFFF
                } else {
                    0
                },
                if (word >> (bit_idx + 1)) & 1 == 1 {
                    0xFFFFFFFF
                } else {
                    0
                },
                if (word >> (bit_idx + 2)) & 1 == 1 {
                    0xFFFFFFFF
                } else {
                    0
                },
                if (word >> (bit_idx + 3)) & 1 == 1 {
                    0xFFFFFFFF
                } else {
                    0
                },
            ];
            let mask_v = vld1q_u32(mask.as_ptr());
            let signs = vbslq_f32(mask_v, ones, neg_ones);
            acc = vfmaq_f32(acc, v, signs);
            bit_idx += 4;
            pos += 4;
        }
        while bit_idx < n && pos < count {
            let sign = if (word >> bit_idx) & 1 == 1 {
                1.0f32
            } else {
                -1.0f32
            };
            tail += values[pos] * sign;
            bit_idx += 1;
            pos += 1;
        }
    }

    vaddvq_f32(acc) + tail
}

#[cfg(test)]
mod tests {
    /// Whether the dispatched kernels in these tests actually run SIMD on
    /// this host; if not they compare scalar against scalar, so say so
    /// rather than pass silently.
    fn note_if_simd_unavailable(test: &str) {
        #[cfg(target_arch = "x86_64")]
        if !super::has_avx2_fma() {
            eprintln!(
                "{test}: AVX2+FMA unavailable on this host; the SIMD kernels were not exercised"
            );
        }
        // Neither x86_64 nor aarch64 (NEON is baseline there): scalar only.
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        eprintln!("{test}: no SIMD kernels on this target; the scalar kernels were compared");
        let _ = test;
    }

    /// A rounding-error scale for comparing a SIMD dot against its scalar
    /// reference: the sum of the MAGNITUDES of every product the kernels
    /// accumulate, `sum_i |term_i| * |x_i|`. Each block is dequantized with
    /// its scales made non-negative (and a K-quant's `dmin` negated, so its
    /// min term ADDS), so the decoded values are exactly those term
    /// magnitudes with nothing cancelling. Rounding-level differences
    /// (summation order and FMA contraction) are bounded by a few ULPs of
    /// this.
    fn term_magnitude<B: Copy, const N: usize>(
        blocks: &[B],
        x: &[f32],
        positive: impl Fn(B) -> B,
        dequant: fn(&B, &mut [f32; N]),
    ) -> f32 {
        let mut out = [0.0f32; N];
        blocks
            .iter()
            .enumerate()
            .map(|(b, &blk)| {
                dequant(&positive(blk), &mut out);
                out.iter()
                    .zip(&x[b * N..(b + 1) * N])
                    .map(|(w, v)| w.abs() * v.abs())
                    .sum::<f32>()
            })
            .sum()
    }

    /// `x`'s K-quant sub-block sums, as a matvec dispatch computes them.
    fn x_sums_of(x: &[f32]) -> Vec<f32> {
        let mut sums = vec![0.0f32; x.len() / 32];
        super::kquant_x_sums(x, &mut sums);
        sums
    }

    /// `sum(dequant(w) * x)` in f64: an independent reference for every
    /// fused dot, so a block-layout error shared by a SIMD kernel and its
    /// scalar twin is still caught (for Q4_K/Q5_K that includes the
    /// precomputed-sum `dmin * min` term both share).
    fn dequant_dot_f64<B: Copy, const N: usize>(
        blocks: &[B],
        x: &[f32],
        dequant: fn(&B, &mut [f32; N]),
    ) -> f64 {
        let mut out = [0.0f32; N];
        blocks
            .iter()
            .enumerate()
            .map(|(b, blk)| {
                dequant(blk, &mut out);
                out.iter()
                    .zip(&x[b * N..(b + 1) * N])
                    .map(|(&w, &v)| f64::from(w) * f64::from(v))
                    .sum::<f64>()
            })
            .sum()
    }

    /// `kquant_x_sums` is each 32-element sub-block's sum (to rounding),
    /// ignores a trailing partial sub-block, and refuses a too-short input.
    #[test]
    fn kquant_x_sums_are_sub_block_sums() {
        let x: Vec<f32> = (0..32 * 5 + 7)
            .map(|i| ((i * 53 % 97) as f32 - 48.0) * 0.17)
            .collect();
        let mut sums = [0.0f32; 5];
        super::kquant_x_sums(&x, &mut sums);
        for (i, &s) in sums.iter().enumerate() {
            let sub = &x[i * 32..(i + 1) * 32];
            let exact: f64 = sub.iter().map(|&v| f64::from(v)).sum();
            let mag: f64 = sub.iter().map(|&v| f64::from(v.abs())).sum();
            assert!(
                (f64::from(s) - exact).abs() <= mag * 1e-6,
                "sub-block {i}: {s} vs {exact}"
            );
        }
        let short = std::panic::catch_unwind(|| {
            let mut too_many = [0.0f32; 6];
            super::kquant_x_sums(&x, &mut too_many);
        });
        assert!(short.is_err(), "a too-short input must be refused");
    }

    fn abs_f16(h: half::f16) -> half::f16 {
        half::f16::from_f32(h.to_f32().abs())
    }

    fn neg_abs_f16(h: half::f16) -> half::f16 {
        half::f16::from_f32(-h.to_f32().abs())
    }

    /// The dispatched Q4_K / Q6_K dots match their scalar kernels to float
    /// rounding (summation order and FMA contraction differ).
    #[test]
    fn dot_q4_k_and_q6_k_simd_match_scalar() {
        note_if_simd_unavailable("dot_q4_k_and_q6_k_simd_match_scalar");
        use crate::tensor::quant::{BlockQ4K, BlockQ6K};
        let mut state = 0x1234_5678_9ABC_DEF1u64;
        let mut byte = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 24) as u8
        };
        for n_blocks in [1usize, 3, 8] {
            let x: Vec<f32> = (0..n_blocks * 256)
                .map(|i| ((i * 37 % 101) as f32 - 50.0) * 0.03)
                .collect();
            let q4: Vec<BlockQ4K> = (0..n_blocks)
                .map(|_| BlockQ4K {
                    d: half::f16::from_f32(0.01 + (byte() as f32) * 1e-4),
                    dmin: half::f16::from_f32(0.005 + (byte() as f32) * 1e-4),
                    scales: std::array::from_fn(|_| byte()),
                    qs: std::array::from_fn(|_| byte()),
                })
                .collect();
            let q6: Vec<BlockQ6K> = (0..n_blocks)
                .map(|_| BlockQ6K {
                    ql: std::array::from_fn(|_| byte()),
                    qh: std::array::from_fn(|_| byte()),
                    scales: std::array::from_fn(|_| byte() as i8),
                    d: half::f16::from_f32(0.002 + (byte() as f32) * 1e-5),
                })
                .collect();
            let mag4 = term_magnitude(
                &q4,
                &x,
                |mut b: BlockQ4K| {
                    b.d = abs_f16(b.d);
                    b.dmin = neg_abs_f16(b.dmin);
                    b
                },
                crate::tensor::quant::dequantize_q4_k,
            );
            let mag6 = term_magnitude(
                &q6,
                &x,
                |mut b: BlockQ6K| {
                    b.d = abs_f16(b.d);
                    b
                },
                crate::tensor::quant::dequantize_q6_k,
            );
            let sums = x_sums_of(&x);
            let (f4, s4) = (
                super::dot_q4_k(&q4, &x, &sums),
                super::dot_q4_k_scalar(&q4, &x, &sums),
            );
            assert!(
                (f4 - s4).abs() <= mag4 * 1e-6 + 1e-6,
                "q4_k n_blocks={n_blocks}: simd {f4} vs scalar {s4}"
            );
            let r4 = dequant_dot_f64(&q4, &x, crate::tensor::quant::dequantize_q4_k);
            assert!(
                (f64::from(f4) - r4).abs() <= f64::from(mag4) * 1e-6 + 1e-6,
                "q4_k n_blocks={n_blocks}: simd {f4} vs dequantized reference {r4}"
            );
            let (f6, s6) = (super::dot_q6_k(&q6, &x), super::dot_q6_k_scalar(&q6, &x));
            assert!(
                (f6 - s6).abs() <= mag6 * 1e-6 + 1e-6,
                "q6_k n_blocks={n_blocks}: simd {f6} vs scalar {s6}"
            );
            let r6 = dequant_dot_f64(&q6, &x, crate::tensor::quant::dequantize_q6_k);
            assert!(
                (f64::from(f6) - r6).abs() <= f64::from(mag6) * 1e-6 + 1e-6,
                "q6_k n_blocks={n_blocks}: simd {f6} vs dequantized reference {r6}"
            );
        }
    }

    /// `dot_q4_k` / `dot_q5_k` panic when `x_sums` is one block short,
    /// instead of reading out of bounds. In a debug build the dispatchers'
    /// `debug_assert` fires first; in release a short input falls through to
    /// the scalar kernel, whose indexing is bounds-checked — so that kernel
    /// is also called directly here, which pins the bounds check in every
    /// build profile.
    #[test]
    fn dot_q4_k_and_q5_k_panic_on_short_x_sums() {
        use crate::tensor::quant::{BlockQ4K, BlockQ5K};
        let n_blocks = 2usize;
        let x = vec![0.5f32; n_blocks * 256];
        let short_sums = vec![1.0f32; (n_blocks - 1) * 8];
        let q4: Vec<BlockQ4K> = (0..n_blocks)
            .map(|_| BlockQ4K {
                d: half::f16::from_f32(0.01),
                dmin: half::f16::from_f32(0.005),
                scales: [0x21; 12],
                qs: [0x5A; 128],
            })
            .collect();
        let q5: Vec<BlockQ5K> = (0..n_blocks)
            .map(|_| BlockQ5K {
                d: half::f16::from_f32(0.01),
                dmin: half::f16::from_f32(0.005),
                scales: [0x21; 12],
                qh: [0xA5; 32],
                qs: [0x5A; 128],
            })
            .collect();
        let r4 = std::panic::catch_unwind(|| super::dot_q4_k(&q4, &x, &short_sums));
        assert!(r4.is_err(), "dot_q4_k must panic on x_sums one block short");
        let r5 = std::panic::catch_unwind(|| super::dot_q5_k(&q5, &x, &short_sums));
        assert!(r5.is_err(), "dot_q5_k must panic on x_sums one block short");
        let s4 = std::panic::catch_unwind(|| super::dot_q4_k_scalar(&q4, &x, &short_sums));
        assert!(s4.is_err(), "the Q4_K scalar kernel bounds-checks x_sums");
        let s5 = std::panic::catch_unwind(|| super::dot_q5_k_scalar(&q5, &x, &short_sums));
        assert!(s5.is_err(), "the Q5_K scalar kernel bounds-checks x_sums");
    }

    /// The dispatched Q5_K / Q4_0 dots match their scalar kernels to float
    /// rounding.
    #[test]
    fn dot_q5_k_and_q4_0_simd_match_scalar() {
        note_if_simd_unavailable("dot_q5_k_and_q4_0_simd_match_scalar");
        use crate::tensor::quant::{BlockQ4_0, BlockQ5K};
        let mut state = 0x0BAD_C0DE_F00D_1234u64;
        let mut byte = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 24) as u8
        };
        for n_blocks in [1usize, 3, 8] {
            let x: Vec<f32> = (0..n_blocks * 256)
                .map(|i| ((i * 37 % 101) as f32 - 50.0) * 0.03)
                .collect();
            let q5: Vec<BlockQ5K> = (0..n_blocks)
                .map(|_| BlockQ5K {
                    d: half::f16::from_f32(0.01 + (byte() as f32) * 1e-4),
                    dmin: half::f16::from_f32(0.005 + (byte() as f32) * 1e-4),
                    scales: std::array::from_fn(|_| byte()),
                    qh: std::array::from_fn(|_| byte()),
                    qs: std::array::from_fn(|_| byte()),
                })
                .collect();
            let mag5 = term_magnitude(
                &q5,
                &x,
                |mut b: BlockQ5K| {
                    b.d = abs_f16(b.d);
                    b.dmin = neg_abs_f16(b.dmin);
                    b
                },
                crate::tensor::quant::dequantize_q5_k,
            );
            let sums = x_sums_of(&x);
            let (f, sl) = (
                super::dot_q5_k(&q5, &x, &sums),
                super::dot_q5_k_scalar(&q5, &x, &sums),
            );
            assert!(
                (f - sl).abs() <= mag5 * 1e-6 + 1e-6,
                "q5_k n_blocks={n_blocks}: simd {f} vs scalar {sl}"
            );
            let r5 = dequant_dot_f64(&q5, &x, crate::tensor::quant::dequantize_q5_k);
            assert!(
                (f64::from(f) - r5).abs() <= f64::from(mag5) * 1e-6 + 1e-6,
                "q5_k n_blocks={n_blocks}: simd {f} vs dequantized reference {r5}"
            );
            let q40: Vec<BlockQ4_0> = (0..n_blocks * 8)
                .map(|_| BlockQ4_0 {
                    d: half::f16::from_f32(0.01 + (byte() as f32) * 1e-4),
                    qs: std::array::from_fn(|_| byte()),
                })
                .collect();
            let mag40 = term_magnitude(
                &q40,
                &x,
                |mut b: BlockQ4_0| {
                    b.d = abs_f16(b.d);
                    b
                },
                crate::tensor::quant::dequantize_q4_0,
            );
            let (f, sl) = (super::dot_q4_0(&q40, &x), super::dot_q4_0_scalar(&q40, &x));
            assert!(
                (f - sl).abs() <= mag40 * 1e-6 + 1e-6,
                "q4_0 n_blocks={n_blocks}: simd {f} vs scalar {sl}"
            );
            let r40 = dequant_dot_f64(&q40, &x, crate::tensor::quant::dequantize_q4_0);
            assert!(
                (f64::from(f) - r40).abs() <= f64::from(mag40) * 1e-6 + 1e-6,
                "q4_0 n_blocks={n_blocks}: simd {f} vs dequantized reference {r40}"
            );
        }
    }

    /// The dispatched Q8_0 dot (AVX2/NEON where available) matches the
    /// scalar kernel to float rounding: the SIMD kernels differ only in
    /// summation order and FMA contraction, so the difference is bounded by
    /// a few ULPs of the magnitude sum, never a real deviation.
    #[test]
    fn dot_q8_0_simd_matches_scalar() {
        note_if_simd_unavailable("dot_q8_0_simd_matches_scalar");
        use crate::tensor::quant::BlockQ8_0;
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut rnd = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        for n_blocks in [1usize, 2, 7, 64, 129] {
            let blocks: Vec<BlockQ8_0> = (0..n_blocks)
                .map(|_| BlockQ8_0 {
                    d: half::f16::from_f32((rnd() as f32 - 0.5) * 0.1),
                    qs: std::array::from_fn(|_| ((rnd() * 255.0) as i32 - 128) as i8),
                })
                .collect();
            let x: Vec<f32> = (0..n_blocks * 32)
                .map(|_| (rnd() as f32 - 0.5) * 4.0)
                .collect();
            let fast = super::dot_q8_0(&blocks, &x);
            let slow = super::dot_q8_0_scalar(&blocks, &x);
            let mag: f32 = blocks
                .iter()
                .enumerate()
                .map(|(b, blk)| {
                    let d = blk.d.to_f32().abs();
                    (0..32)
                        .map(|i| d * (blk.qs[i] as f32).abs() * x[b * 32 + i].abs())
                        .sum::<f32>()
                })
                .sum();
            assert!(
                (fast - slow).abs() <= mag * 1e-6 + 1e-6,
                "n_blocks={n_blocks}: simd {fast} vs scalar {slow} (magnitude {mag})"
            );
            let reference = dequant_dot_f64(&blocks, &x, crate::tensor::quant::dequantize_q8_0);
            assert!(
                (f64::from(fast) - reference).abs() <= f64::from(mag) * 1e-6 + 1e-6,
                "n_blocks={n_blocks}: simd {fast} vs dequantized reference {reference}"
            );
        }
    }

    /// Deterministic pseudo-random test vector, long enough to cover several
    /// SIMD chunks plus a non-zero remainder.
    fn probe(n: usize) -> Vec<f32> {
        (0..n)
            .map(|i| ((i as f32) * 0.37).sin() * 3.0 - 0.5)
            .collect()
    }

    /// The scalar fallbacks are the *only* implementation on x86_64 without
    /// AVX2 (and on non-x86/non-aarch64 targets), but CI and dev hardware all
    /// have SIMD, so calling the public dispatchers never reaches them. These
    /// tests call each `*_scalar` helper directly and compare against the
    /// dispatcher, which is the SIMD path on this host — so they cover the
    /// fallback and pin the two implementations to each other at once.
    ///
    /// Before this, the x86_64 arms had no `else`, so a non-AVX2 x86 host
    /// silently left the output buffer at its previous contents.
    const SCALAR_TOL: f32 = 1e-5;

    fn assert_close(got: &[f32], want: &[f32], what: &str) {
        assert_eq!(got.len(), want.len(), "{what}: length mismatch");
        for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
            assert!(
                (g - w).abs() <= SCALAR_TOL * (1.0 + w.abs()),
                "{what}: element {i} scalar={g} simd={w}"
            );
        }
    }

    #[test]
    fn scalar_fma_matches_simd_dispatcher() {
        let (a, b, c) = (probe(37), probe(37), probe(37));
        // BOTH buffers are NaN-prefilled: NaN is the sentinel the no-op
        // regression leaves behind, and a `0.0` prefill would have made the
        // finiteness guard below pass for a dispatcher that wrote nothing.
        let mut simd = vec![f32::NAN; 37];
        fma_f32(&a, &b, &c, &mut simd);
        let mut scalar = vec![f32::NAN; 37];
        fma_f32_scalar(&a, &b, &c, &mut scalar);
        assert_close(&scalar, &simd, "fma_f32");
        // Guard against the no-op regression specifically: the dispatcher must
        // have written every element, not left the NaN sentinel behind.
        assert!(simd.iter().all(|v| v.is_finite()), "fma_f32 left NaN/inf");
    }

    #[test]
    fn scalar_scale_matches_simd_dispatcher() {
        let a = probe(37);
        let mut simd = vec![f32::NAN; 37];
        scale_f32(&a, -2.5, &mut simd);
        let mut scalar = vec![f32::NAN; 37];
        scale_f32_scalar(&a, -2.5, &mut scalar);
        assert_close(&scalar, &simd, "scale_f32");
        assert!(simd.iter().all(|v| v.is_finite()), "scale_f32 left NaN/inf");
    }

    #[test]
    fn scalar_silu_mul_matches_simd_dispatcher() {
        let up = probe(37);
        let mut simd = probe(37);
        silu_mul_inplace(&mut simd, &up);
        let mut scalar = probe(37);
        silu_mul_inplace_scalar(&mut scalar, &up);
        assert_close(&scalar, &simd, "silu_mul_inplace");
    }

    #[test]
    fn scalar_softmax_matches_simd_dispatcher() {
        let mut simd = probe(37);
        softmax_inplace(&mut simd);
        let mut scalar = probe(37);
        let max_val = max_f32(&scalar);
        softmax_inplace_scalar(&mut scalar, max_val);
        assert_close(&scalar, &simd, "softmax_inplace");
        let sum: f32 = scalar.iter().sum();
        assert!(
            (sum - 1.0).abs() < 1e-5,
            "scalar softmax must normalize, got sum {sum}"
        );
    }

    #[test]
    fn scalar_rms_norm_matches_simd_dispatcher() {
        let x = probe(37);
        let weight = probe(37).iter().map(|v| v.abs() + 0.25).collect::<Vec<_>>();
        let eps = 1e-6;
        let mut simd = vec![f32::NAN; 37];
        rms_norm(&x, &weight, eps, &mut simd);

        let inv_rms = 1.0 / (sum_of_squares(&x) / 37.0 + eps).sqrt();
        let mut scalar = vec![f32::NAN; 37];
        rms_norm_scale_scalar(&x, &weight, inv_rms, &mut scalar);
        assert_close(&scalar, &simd, "rms_norm");
        assert!(simd.iter().all(|v| v.is_finite()), "rms_norm left NaN/inf");
    }

    use super::*;

    #[test]
    fn test_dot_product() {
        let a = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let b = vec![1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0];

        let result = dot_f32(&a, &b);
        assert!((result - 36.0).abs() < 1e-6);
    }

    #[test]
    fn test_sum() {
        let a = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0];
        let result = sum_f32(&a);
        assert!((result - 55.0).abs() < 1e-6);
    }

    #[test]
    fn test_max() {
        let a = vec![1.0, 5.0, 3.0, 9.0, 2.0, 8.0, 4.0, 7.0, 6.0];
        let result = max_f32(&a);
        assert!((result - 9.0).abs() < 1e-6);
    }

    #[test]
    fn test_rms_norm() {
        let x = vec![1.0, 2.0, 3.0, 4.0];
        let weight = vec![1.0, 1.0, 1.0, 1.0];
        let mut out = vec![0.0; 4];

        rms_norm(&x, &weight, 1e-6, &mut out);

        // RMS = sqrt((1+4+9+16)/4) = sqrt(7.5) ≈ 2.739
        // Each output should be x[i] / rms
        let rms = (30.0f32 / 4.0).sqrt();
        for i in 0..4 {
            let expected = x[i] / rms;
            assert!(
                (out[i] - expected).abs() < 1e-5,
                "mismatch at {}: {} vs {}",
                i,
                out[i],
                expected
            );
        }
    }

    #[test]
    fn test_scale() {
        let a = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let mut out = vec![0.0; 8];

        scale_f32(&a, 2.0, &mut out);

        for i in 0..8 {
            assert!((out[i] - a[i] * 2.0).abs() < 1e-6);
        }
    }

    #[test]
    fn test_silu_mul_inplace() {
        let mut gate = vec![1.0, -1.0, 2.0, 0.0, 0.5, -0.5, 3.0, -2.0];
        let up = vec![2.0, 3.0, 1.0, 5.0, 4.0, 2.0, 0.5, 1.0];
        let original_gate = gate.clone();

        silu_mul_inplace(&mut gate, &up);

        for i in 0..gate.len() {
            let x = original_gate[i];
            let expected = x / (1.0 + (-x).exp()) * up[i];
            assert!(
                (gate[i] - expected).abs() < 1e-5,
                "mismatch at {}: {} vs {}",
                i,
                gate[i],
                expected
            );
        }
    }

    #[test]
    fn test_axpy() {
        let x = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let mut y = vec![10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0];

        axpy_f32(2.0, &x, &mut y);

        let expected = [12.0, 24.0, 36.0, 48.0, 60.0, 72.0, 84.0, 96.0];
        for i in 0..8 {
            assert!(
                (y[i] - expected[i]).abs() < 1e-6,
                "mismatch at {}: {} vs {}",
                i,
                y[i],
                expected[i]
            );
        }
    }

    #[test]
    fn test_feature_detection() {
        // Just ensure these don't panic
        println!("AVX2: {}", has_avx2());
        println!("AVX-512: {}", has_avx512());
    }

    #[test]
    fn test_dot_sign_bits() {
        let values: Vec<f32> = (0..128).map(|i| (i as f32) * 0.1).collect();
        let mut bits = vec![0u64; 2];
        for i in 0..128 {
            if i % 2 == 0 {
                bits[i / 64] |= 1u64 << (i % 64);
            }
        }
        let result = dot_with_sign_bits_fast(&values, &bits, 128);
        let mut expected = 0.0f32;
        for (i, &v) in values.iter().enumerate() {
            let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
            expected += v * sign;
        }
        assert!(
            (result - expected).abs() < 1e-3,
            "got {result}, expected {expected}"
        );
    }

    #[test]
    fn test_dot_sign_bits_fast_basic() {
        let values = vec![1.0f32, 2.0, 3.0, 4.0];
        let bits: Vec<u64> = vec![0b1010]; // bits: idx0=0(-1), idx1=1(+1), idx2=0(-1), idx3=1(+1)
        let result = super::dot_with_sign_bits_fast(&values, &bits, 4);
        let expected = -1.0 + 2.0 - 3.0 + 4.0; // 2.0
        assert!(
            (result - expected).abs() < 1e-5,
            "got {result}, expected {expected}"
        );
    }

    #[test]
    fn test_dot_sign_bits_fast_all_ones() {
        let n: usize = 128;
        let values: Vec<f32> = (0..n).map(|i| (i + 1) as f32).collect();
        let bits: Vec<u64> = vec![u64::MAX; n.div_ceil(64)];
        let result = super::dot_with_sign_bits_fast(&values, &bits, n);
        let expected: f32 = values.iter().sum();
        assert!(
            (result - expected).abs() < 1e-2,
            "got {result}, expected {expected}"
        );
    }

    #[test]
    fn test_dot_sign_bits_fast_all_zeros() {
        let n = 64;
        let values: Vec<f32> = vec![1.0; n];
        let bits: Vec<u64> = vec![0u64];
        let result = super::dot_with_sign_bits_fast(&values, &bits, n);
        let expected = -(n as f32);
        assert!(
            (result - expected).abs() < 1e-5,
            "got {result}, expected {expected}"
        );
    }

    #[test]
    fn test_dot_sign_bits_fast_odd_count() {
        let values = vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0];
        let bits: Vec<u64> = vec![0b1111111]; // all +1
        let result = super::dot_with_sign_bits_fast(&values, &bits, 7);
        let expected: f32 = values.iter().sum();
        assert!(
            (result - expected).abs() < 1e-5,
            "got {result}, expected {expected}"
        );
    }
}
