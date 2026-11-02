//! CPU backend implementation
//!
//! This module provides a CPU-based implementation of the `Backend` trait
//! using SIMD operations where possible and rayon for parallelism.

pub mod flash_attn;
pub mod ops;
pub mod simd;

use crate::backend::{Backend, BackendResult};
use crate::tensor::{DType, Tensor};

/// CPU backend using SIMD operations and rayon for parallelism
pub struct CpuBackend {
    /// Number of threads to use for parallel operations
    num_threads: usize,
    /// Whether AVX2 is available
    has_avx2: bool,
    /// Whether AVX-512 is available
    has_avx512: bool,
    /// Whether NEON is available
    has_neon: bool,
}

impl CpuBackend {
    /// Create a new CPU backend with default thread count
    pub fn new() -> Self {
        Self {
            num_threads: rayon::current_num_threads(),
            has_avx2: simd::has_avx2(),
            has_avx512: simd::has_avx512(),
            has_neon: simd::has_neon(),
        }
    }

    /// Create a CPU backend with a specific thread count
    pub fn with_threads(num_threads: usize) -> Self {
        Self {
            num_threads,
            has_avx2: simd::has_avx2(),
            has_avx512: simd::has_avx512(),
            has_neon: simd::has_neon(),
        }
    }

    /// Get the number of threads used by this backend
    pub fn num_threads(&self) -> usize {
        self.num_threads
    }

    /// Check if AVX2 SIMD is available
    pub fn has_avx2(&self) -> bool {
        self.has_avx2
    }

    /// Check if AVX-512 SIMD is available
    pub fn has_avx512(&self) -> bool {
        self.has_avx512
    }

    /// Check if NEON SIMD is available
    pub fn has_neon(&self) -> bool {
        self.has_neon
    }

    /// Get a string describing the SIMD capabilities
    pub fn simd_info(&self) -> String {
        let mut features = Vec::new();
        if self.has_avx512 {
            features.push("AVX-512");
        }
        if self.has_avx2 {
            features.push("AVX2");
        }
        if self.has_neon {
            features.push("NEON");
        }
        if features.is_empty() {
            "scalar".to_string()
        } else {
            features.join(", ")
        }
    }
}

impl Default for CpuBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl Backend for CpuBackend {
    fn name(&self) -> &str {
        "cpu"
    }

    fn is_available(&self) -> bool {
        true // CPU is always available
    }

    fn alloc(&self, shape: &[usize], dtype: DType) -> BackendResult<Tensor> {
        Ok(Tensor::zeros(shape.to_vec(), dtype))
    }

    fn copy_to(&self, tensor: &Tensor) -> BackendResult<Tensor> {
        // CPU to CPU is just a clone
        Ok(tensor.clone())
    }

    fn add(&self, a: &Tensor, b: &Tensor, out: &mut Tensor) -> BackendResult<()> {
        ops::add(a, b, out)
    }

    fn mul(&self, a: &Tensor, b: &Tensor, out: &mut Tensor) -> BackendResult<()> {
        ops::mul(a, b, out)
    }

    fn scale(&self, a: &Tensor, scalar: f32, out: &mut Tensor) -> BackendResult<()> {
        ops::scale(a, scalar, out)
    }

    fn silu(&self, x: &Tensor, out: &mut Tensor) -> BackendResult<()> {
        ops::silu(x, out)
    }

    fn gelu(&self, x: &Tensor, out: &mut Tensor) -> BackendResult<()> {
        ops::gelu(x, out)
    }

    fn softmax(&self, x: &Tensor, out: &mut Tensor) -> BackendResult<()> {
        ops::softmax(x, out)
    }

    fn rms_norm(
        &self,
        x: &Tensor,
        weight: &Tensor,
        eps: f32,
        out: &mut Tensor,
    ) -> BackendResult<()> {
        ops::rms_norm(x, weight, eps, out)
    }

    fn matmul(&self, a: &Tensor, b: &Tensor, out: &mut Tensor) -> BackendResult<()> {
        ops::matmul(a, b, out)
    }

    fn matvec(&self, a: &Tensor, b: &Tensor, out: &mut Tensor) -> BackendResult<()> {
        ops::matvec(a, b, out)
    }

    fn vec_mat(&self, a: &Tensor, b: &Tensor, out: &mut Tensor) -> BackendResult<()> {
        ops::vec_mat(a, b, out)
    }

    fn dequantize(&self, src: &Tensor, out: &mut Tensor) -> BackendResult<()> {
        ops::dequantize(src, out)
    }

    fn matvec_q(&self, a: &Tensor, b: &Tensor, out: &mut Tensor) -> BackendResult<()> {
        ops::matvec_q(a, b, out)
    }

    fn vec_mat_q(&self, a: &Tensor, b: &Tensor, out: &mut Tensor) -> BackendResult<()> {
        ops::vec_mat_q(a, b, out)
    }

    /// Both matvecs at once on the rayon pool: one fork-join phase instead
    /// of two per SwiGLU expert, so the gate and up projections share the
    /// cores rather than each waiting on the other's slowest task. Each
    /// output is computed exactly as by its own `vec_mat_q`.
    fn vec_mat_q_pair(
        &self,
        a: &Tensor,
        b: &Tensor,
        out_b: &mut Tensor,
        c: &Tensor,
        out_c: &mut Tensor,
    ) -> BackendResult<()> {
        let (rb, rc) = rayon::join(
            || ops::vec_mat_q(a, b, out_b),
            || ops::vec_mat_q(a, c, out_c),
        );
        rb.and(rc)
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
        ops::rope(q, k, pos, freq_base, freq_scale, use_neox)
    }

    fn attention(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        out: &mut Tensor,
        scale: f32,
    ) -> BackendResult<()> {
        ops::attention(q, k, v, out, scale)
    }

    fn flash_attention(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        out: &mut Tensor,
        scale: f32,
        causal: bool,
    ) -> BackendResult<()> {
        flash_attn::flash_attention(q, k, v, out, scale, causal)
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
        ops::attention_cached(q, k_cache, v_cache, out, scale, kv_len)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cpu_backend_creation() {
        let backend = CpuBackend::new();
        assert_eq!(backend.name(), "cpu");
        assert!(backend.is_available());
        assert!(backend.num_threads() > 0);
    }

    /// A deterministic `[k, n]` column-major quantized matrix.
    fn quantized_matrix(dtype: DType, k: usize, n: usize, seed: usize) -> Tensor {
        use crate::tensor::quant::{quantize_q4_k, quantize_q8_0};
        let w: Vec<f32> = (0..k * n)
            .map(|i| ((((i + seed * 977) * 37) % 113) as f32 - 56.0) * 0.011)
            .collect();
        let mut bytes = Vec::new();
        match dtype {
            DType::Q8_0 => {
                for c in w.as_chunks::<32>().0 {
                    bytes.extend_from_slice(bytemuck::bytes_of(&quantize_q8_0(c)));
                }
            }
            DType::Q4K => {
                for c in w.as_chunks::<256>().0 {
                    bytes.extend_from_slice(bytemuck::bytes_of(&quantize_q4_k(c)));
                }
            }
            other => panic!("no test quantizer for {other:?}"),
        }
        Tensor::new(bytes, vec![k, n], dtype).unwrap()
    }

    /// `vec_mat_q_pair` is exactly two `vec_mat_q` calls run concurrently:
    /// bit-identical outputs for quantized weights (Q8_0, Q4_K, and one of
    /// each), and an error from either half fails the pair.
    #[test]
    fn vec_mat_q_pair_matches_two_vec_mat_q_calls() {
        let backend = CpuBackend::new();
        let (k, n) = (512usize, 24usize);
        let x: Vec<f32> = (0..k).map(|i| ((i as f32) * 0.173).sin()).collect();
        let x = Tensor::from_f32(&x, vec![k]).unwrap();
        for (db, dc) in [
            (DType::Q8_0, DType::Q8_0),
            (DType::Q4K, DType::Q4K),
            (DType::Q8_0, DType::Q4K),
        ] {
            let b = quantized_matrix(db, k, n, 1);
            let c = quantized_matrix(dc, k, n, 2);
            let mut want_b = Tensor::zeros(vec![n], DType::F32);
            let mut want_c = Tensor::zeros(vec![n], DType::F32);
            backend.vec_mat_q(&x, &b, &mut want_b).unwrap();
            backend.vec_mat_q(&x, &c, &mut want_c).unwrap();
            let mut got_b = Tensor::zeros(vec![n], DType::F32);
            let mut got_c = Tensor::zeros(vec![n], DType::F32);
            backend
                .vec_mat_q_pair(&x, &b, &mut got_b, &c, &mut got_c)
                .unwrap();
            assert_eq!(got_b.data(), want_b.data(), "{db:?} half differs");
            assert_eq!(got_c.data(), want_c.data(), "{dc:?} half differs");
        }

        // Either half's error propagates: a mis-shaped output on one side.
        let b = quantized_matrix(DType::Q8_0, k, n, 1);
        let c = quantized_matrix(DType::Q4K, k, n, 2);
        let mut good = Tensor::zeros(vec![n], DType::F32);
        let mut bad = Tensor::zeros(vec![n + 1], DType::F32);
        assert!(
            backend
                .vec_mat_q_pair(&x, &b, &mut bad, &c, &mut good)
                .is_err(),
            "first-half error must propagate"
        );
        let mut good = Tensor::zeros(vec![n], DType::F32);
        let mut bad = Tensor::zeros(vec![n + 1], DType::F32);
        assert!(
            backend
                .vec_mat_q_pair(&x, &b, &mut good, &c, &mut bad)
                .is_err(),
            "second-half error must propagate"
        );
    }

    #[test]
    fn test_cpu_backend_alloc() {
        let backend = CpuBackend::new();
        let tensor = backend.alloc(&[4, 4], DType::F32).unwrap();
        assert_eq!(tensor.shape(), &[4, 4]);
        assert_eq!(tensor.dtype(), DType::F32);
        assert_eq!(tensor.numel(), 16);
    }
}
