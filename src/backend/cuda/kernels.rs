//! CUDA kernel implementations for tensor operations
//!
//! This module contains PTX kernels for GPU-accelerated operations.
//! Kernels are compiled at runtime using cudarc's nvrtc support.

use cudarc::driver::{
    CudaContext, CudaFunction, CudaSlice, CudaStream, CudaView, CudaViewMut, LaunchConfig,
};
use std::sync::Arc;

use crate::backend::{BackendError, BackendResult};
use crate::model::deltanet::DeltaNetGateActivation;
use crate::tensor::DType;

use super::launch_config_1d;

/// CUDA kernel source code
pub const KERNEL_SOURCE: &str = r#"
// FP16 support
#include <cuda_fp16.h>

// Define infinity for CUDA
#define CUDART_INF_F __int_as_float(0x7f800000)
#define MY_INFINITY CUDART_INF_F

// Helper to convert f16 (as unsigned short) to f32
__device__ __forceinline__ float half_to_float(unsigned short h) {
    // Simple f16 to f32 conversion
    unsigned int sign = (h >> 15) & 0x1;
    unsigned int exp = (h >> 10) & 0x1F;
    unsigned int mant = h & 0x3FF;
    
    if (exp == 0) {
        if (mant == 0) { return sign ? -0.0f : 0.0f; }
        // Denormal
        while ((mant & 0x400) == 0) { mant <<= 1; exp--; }
        exp++; mant &= 0x3FF;
    } else if (exp == 31) {
        // Inf or NaN
        unsigned int f = (sign << 31) | 0x7F800000 | (mant << 13);
        return __int_as_float(f);
    }
    
    unsigned int f = (sign << 31) | ((exp + 112) << 23) | (mant << 13);
    return __int_as_float(f);
}

extern "C" {

// ============================================================================
// Element-wise operations
// ============================================================================

__global__ void add_f32(const float* a, const float* b, float* out, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        out[idx] = a[idx] + b[idx];
    }
}

__global__ void mul_f32(const float* a, const float* b, float* out, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        out[idx] = a[idx] * b[idx];
    }
}

__global__ void scale_f32(const float* a, float scalar, float* out, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        out[idx] = a[idx] * scalar;
    }
}

// ============================================================================
// Activation functions
// ============================================================================

__global__ void silu_f32(const float* x, float* out, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float val = x[idx];
        out[idx] = val / (1.0f + expf(-val));
    }
}

__global__ void gelu_f32(const float* x, float* out, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float val = x[idx];
        // GELU approximation
        const float SQRT_2_OVER_PI = 0.7978845608f;
        const float GELU_COEF = 0.044715f;
        float inner = SQRT_2_OVER_PI * (val + GELU_COEF * val * val * val);
        out[idx] = 0.5f * val * (1.0f + tanhf(inner));
    }
}

// ============================================================================
// Normalization
// ============================================================================

// Fused RMS normalization — single kernel, no CPU round-trip.
// One block processes the entire vector.  Shared memory holds partial
// sums-of-squares; after reduction we broadcast rms_inv and each
// thread writes its output element.
__global__ void rms_norm_fused(const float* x, const float* weight,
                                float* out, float eps, int n) {
    extern __shared__ float sdata[];
    
    int tid = threadIdx.x;
    int stride = blockDim.x;
    
    // Step 1: Each thread accumulates partial sum-of-squares.
    float local_sum = 0.0f;
    for (int i = tid; i < n; i += stride) {
        float v = x[i];
        local_sum += v * v;
    }
    sdata[tid] = local_sum;
    __syncthreads();
    
    // Step 2: Parallel reduction over shared memory.
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }
    
    // Step 3: Compute rms_inv and broadcast via shared memory.
    if (tid == 0) {
        float rms = sqrtf(sdata[0] / (float)n + eps);
        sdata[0] = 1.0f / rms;  // reuse sdata[0] for rms_inv
    }
    __syncthreads();
    
    float rms_inv = sdata[0];
    
    // Step 4: Scale output — each thread writes its elements.
    for (int i = tid; i < n; i += stride) {
        out[i] = x[i] * rms_inv * weight[i];
    }
}

// Fused Layer Normalization used to live here as a single-row kernel. It is
// now dead code: `layer_norm_gpu` (the only Rust caller) was rewritten to
// call `layer_norm_fused_rows` directly (n_rows == 1) rather than this
// kernel, so nothing loads or launches it — GLM-5.2 phase 6d, Task 2's
// "exactly one implementation" property would otherwise be diluted by an
// unreachable copy sitting next to the one `norm_gpu_rows` actually calls.
// See `layer_norm_fused_rows` in the row-batched section below.

// GELU activation: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
__global__ void gelu_inplace(float* data, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float x = data[idx];
        data[idx] = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    }
}

// ============================================================================
// Softmax
// ============================================================================

__global__ void softmax_max(const float* x, float* max_val, int n) {
    extern __shared__ float sdata[];
    
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    sdata[tid] = (idx < n) ? x[idx] : -MY_INFINITY;
    __syncthreads();
    
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] = fmaxf(sdata[tid], sdata[tid + s]);
        }
        __syncthreads();
    }
    
    if (tid == 0) {
        // Atomic max for floats using int representation
        int* max_int = (int*)max_val;
        int old = *max_int;
        int assumed;
        do {
            assumed = old;
            float old_f = __int_as_float(assumed);
            float new_f = fmaxf(old_f, sdata[0]);
            old = atomicCAS(max_int, assumed, __float_as_int(new_f));
        } while (assumed != old);
    }
}

__global__ void softmax_exp_sum(const float* x, float* out, float* sum, float max_val, int n) {
    extern __shared__ float sdata[];
    
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    float val = 0.0f;
    if (idx < n) {
        val = expf(x[idx] - max_val);
        out[idx] = val;
    }
    sdata[tid] = val;
    __syncthreads();
    
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }
    
    if (tid == 0) {
        atomicAdd(sum, sdata[0]);
    }
}

__global__ void softmax_div(float* out, float sum_inv, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        out[idx] *= sum_inv;
    }
}

// Fused softmax — single kernel using online softmax algorithm.
// One block processes the entire vector.  No CPU round-trips.
__global__ void softmax_fused(const float* x, float* out, int n) {
    extern __shared__ float sdata[];
    // sdata layout: [blockDim.x] for max, then [blockDim.x] for sum
    float* smax = sdata;
    float* ssum = sdata + blockDim.x;
    
    int tid = threadIdx.x;
    int stride = blockDim.x;
    
    // Step 1: Find maximum (parallel reduction).
    float local_max = -MY_INFINITY;
    for (int i = tid; i < n; i += stride) {
        local_max = fmaxf(local_max, x[i]);
    }
    smax[tid] = local_max;
    __syncthreads();
    
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            smax[tid] = fmaxf(smax[tid], smax[tid + s]);
        }
        __syncthreads();
    }
    float max_val = smax[0];
    __syncthreads();
    
    // Step 2: Compute exp(x - max) and sum (parallel reduction).
    float local_sum = 0.0f;
    for (int i = tid; i < n; i += stride) {
        float e = expf(x[i] - max_val);
        out[i] = e;
        local_sum += e;
    }
    ssum[tid] = local_sum;
    __syncthreads();
    
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            ssum[tid] += ssum[tid + s];
        }
        __syncthreads();
    }
    float inv_sum = 1.0f / ssum[0];
    __syncthreads();
    
    // Step 3: Normalize.
    for (int i = tid; i < n; i += stride) {
        out[i] *= inv_sum;
    }
}

// ============================================================================
// Matrix operations
// ============================================================================

// Vector-matrix multiplication: out = vec @ mat
// vec: [k], mat: [k, n], out: [n]
// vec_mat: y[j] = sum_i x[i] * W[i,j]
// GGUF stores weights in column-major order: W[i,j] is at index i + j * k
// vec: [k], mat: [k, n] (stored column-major), out: [n]
__global__ void vec_mat_f32(const float* vec, const float* mat, float* out,
                            int k, int n) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (col < n) {
        float sum = 0.0f;
        // Column-major indexing: mat[i, col] = mat[i + col * k]
        for (int i = 0; i < k; i++) {
            sum += vec[i] * mat[i + col * k];
        }
        out[col] = sum;
    }
}

// ============================================================================
// RoPE (Rotary Position Embedding)
// ============================================================================

// RoPE for LLaMA-style (consecutive pairs)
// q, k: [num_heads * head_dim] for single position
__global__ void rope_single_pos(float* q, float* k,
                                 int num_heads, int num_kv_heads, int head_dim,
                                 int pos, float freq_base, float freq_scale,
                                 int use_neox) {
    int head = blockIdx.x;
    int half_dim = head_dim / 2;
    if (head >= num_heads) { return; }
    float position = (float)pos / freq_scale;

    // Block-strided over the pairs, so a head wider than 2 * blockDim.x
    // dims is fully rotated.
    for (int i = threadIdx.x; i < half_dim; i += blockDim.x) {
        float freq = 1.0f / powf(freq_base, (float)(2 * i) / (float)head_dim);
        float theta = position * freq;
        float cos_theta = cosf(theta);
        float sin_theta = sinf(theta);
        int idx0 = use_neox ? i : 2 * i;
        int idx1 = use_neox ? i + half_dim : 2 * i + 1;

        // Rotate Q (always — all heads)
        int q_base = head * head_dim;
        float q0 = q[q_base + idx0];
        float q1 = q[q_base + idx1];
        q[q_base + idx0] = q0 * cos_theta - q1 * sin_theta;
        q[q_base + idx1] = q0 * sin_theta + q1 * cos_theta;

        // Rotate K only for KV heads (skip for GQA heads beyond num_kv_heads)
        if (head < num_kv_heads) {
            int k_base = head * head_dim;
            float k0 = k[k_base + idx0];
            float k1 = k[k_base + idx1];
            k[k_base + idx0] = k0 * cos_theta - k1 * sin_theta;
            k[k_base + idx1] = k0 * sin_theta + k1 * cos_theta;
        }
    }
}

// ============================================================================
// Quantized Operations - Q4_K (most common for good quality/size)
// ============================================================================

// Q4_K block layout (144 bytes for 256 values):
// - d: f16 (2 bytes) - scale
// - dmin: f16 (2 bytes) - min scale  
// - scales: [12] u8 - packed 6-bit scales/mins
// - qs: [128] u8 - 256 4-bit values

// Fused dequantize + vec_mat for Q4_K
// Each thread handles one output column
__global__ void vec_mat_q4k(const unsigned char* weight,  // [num_blocks, 144]
                            const float* vec,              // [k]
                            float* out,                    // [n]
                            int k, int n) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= n) { return; }
    
    int num_blocks = k / 256;
    float sum = 0.0f;
    
    for (int block_idx = 0; block_idx < num_blocks; block_idx++) {
        // Pointer to this block's data for this output column
        // Layout: blocks are stored as [num_blocks, n, 144] for coalesced access
        const unsigned char* block = weight + (block_idx * n + col) * 144;
        
        // Read d and dmin (f16)
        unsigned short d_bits = block[0] | (block[1] << 8);
        unsigned short dmin_bits = block[2] | (block[3] << 8);
        float d = half_to_float(d_bits);
        float dmin = half_to_float(dmin_bits);
        
        // Decode scales and mins from 12 bytes
        float scales[8], mins[8];
        for (int j = 0; j < 4; j++) {
            scales[j] = (float)(block[4 + j] & 0x3F);
            mins[j] = (float)(block[4 + j + 4] & 0x3F);
        }
        for (int j = 4; j < 8; j++) {
            scales[j] = (float)((block[4 + j + 4] & 0x0F) | ((block[4 + j - 4] >> 6) << 4));
            mins[j] = (float)(((block[4 + j + 4] >> 4) & 0x0F) | ((block[4 + j] >> 6) << 4));
        }
        
        // Process 256 values
        const unsigned char* qs = block + 16;  // After d, dmin, scales
        int vec_base = block_idx * 256;
        int qs_idx = 0;
        int is = 0;
        
        for (int group = 0; group < 4; group++) {
            float d1 = d * scales[is];
            float m1 = dmin * mins[is];
            float d2 = d * scales[is + 1];
            float m2 = dmin * mins[is + 1];
            
            // First 32: low nibbles
            for (int l = 0; l < 32; l++) {
                float q = (float)(qs[qs_idx + l] & 0x0F);
                float val = d1 * q - m1;
                sum += vec[vec_base] * val;
                vec_base++;
            }
            
            // Next 32: high nibbles
            for (int l = 0; l < 32; l++) {
                float q = (float)((qs[qs_idx + l] >> 4) & 0x0F);
                float val = d2 * q - m2;
                sum += vec[vec_base] * val;
                vec_base++;
            }
            
            qs_idx += 32;
            is += 2;
        }
    }
    
    out[col] = sum;
}

// ============================================================================
// Quantized Operations - Q8_0 (high quality)
// ============================================================================

// Q8_0 block layout (34 bytes for 32 values):
// - d: f16 (2 bytes) - scale
// - qs: [32] i8 - 32 signed 8-bit values

__global__ void vec_mat_q8_0(const unsigned char* weight,  // [num_blocks, n, 34]
                              const float* vec,             // [k]
                              float* out,                   // [n]
                              int k, int n) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= n) { return; }
    
    int num_blocks = k / 32;
    float sum = 0.0f;
    
    for (int block_idx = 0; block_idx < num_blocks; block_idx++) {
        const unsigned char* block = weight + (block_idx * n + col) * 34;
        
        // Read d (f16)
        unsigned short d_bits = block[0] | (block[1] << 8);
        float d = half_to_float(d_bits);
        
        const signed char* qs = (const signed char*)(block + 2);
        int vec_base = block_idx * 32;
        
        for (int i = 0; i < 32; i++) {
            float val = d * (float)qs[i];
            sum += vec[vec_base + i] * val;
        }
    }
    
    out[col] = sum;
}

// ============================================================================
// Quantized Operations - Q4_0 (legacy, smaller models)
// ============================================================================

// Q4_0 block layout (18 bytes for 32 values):
// - d: f16 (2 bytes)
// - qs: [16] u8 - 32 4-bit values packed

__global__ void vec_mat_q4_0(const unsigned char* weight,  // [num_blocks, n, 18]
                              const float* vec,             // [k]
                              float* out,                   // [n]
                              int k, int n) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= n) { return; }
    
    int num_blocks = k / 32;
    float sum = 0.0f;
    
    for (int block_idx = 0; block_idx < num_blocks; block_idx++) {
        const unsigned char* block = weight + (block_idx * n + col) * 18;
        
        unsigned short d_bits = block[0] | (block[1] << 8);
        float d = half_to_float(d_bits);
        
        const unsigned char* qs = block + 2;
        int vec_base = block_idx * 32;
        
        for (int i = 0; i < 16; i++) {
            unsigned char byte = qs[i];
            // Low nibble (first half)
            float q_lo = (float)((byte & 0x0F) - 8);
            // High nibble (second half)
            float q_hi = (float)(((byte >> 4) & 0x0F) - 8);
            
            sum += vec[vec_base + i] * (d * q_lo);
            sum += vec[vec_base + i + 16] * (d * q_hi);
        }
    }
    
    out[col] = sum;
}

// ============================================================================
// Quantized Operations - MXFP4 (OCP microscaling, DeepSeek-V4 experts)
// ============================================================================

// MXFP4 block layout (17 bytes for 32 values):
// - e: u8 E8M0 shared scale (value multiplier 2^(e-127))
// - qs: [16] u8 - 32 E2M1 values packed (low nibble = elements 0..16,
//   high nibble = elements 16..32). Matches `BlockMxfp4` and the GGUF
//   `block_mxfp4` layout exactly.

__global__ void vec_mat_qmxfp4(const unsigned char* weight,  // [num_blocks, n, 17]
                               const float* vec,             // [k]
                               float* out,                   // [n]
                               int k, int n) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= n) { return; }

    // Doubled E2M1 codebook in nibble order, matching the host
    // `KVALUES_FP4_DOUBLED` and the OCP `kvalues_fp4`: the halved scale
    // below cancels the doubling, yielding the OCP value
    // `E2M1(nibble) * 2^(e-127)` (same convention as `dequantize_mxfp4`).
    static const float E2M1[16] = {
        0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 6.0f, 8.0f, 12.0f,
        0.0f, -1.0f, -2.0f, -3.0f, -4.0f, -6.0f, -8.0f, -12.0f
    };

    int num_blocks = k / 32;
    float sum = 0.0f;

    for (int block_idx = 0; block_idx < num_blocks; block_idx++) {
        const unsigned char* block = weight + (block_idx * n + col) * 17;

        unsigned char e = block[0];
        // Bit-exact with the reference `e8m0_to_fp32_half` (which folds the
        // codebook doubling into the scale): subnormals via denormal bit
        // patterns, and 0xFF falls through to 2^127.
        float scale;
        if (e < 2) {
            scale = __uint_as_float(0x00200000u << e);
        } else {
            scale = __uint_as_float(((unsigned int)(e - 1)) << 23);
        }

        const unsigned char* qs = block + 1;
        int vec_base = block_idx * 32;

        for (int i = 0; i < 16; i++) {
            unsigned char byte = qs[i];
            sum += vec[vec_base + i] * (E2M1[byte & 0x0F] * scale);
            sum += vec[vec_base + i + 16] * (E2M1[byte >> 4] * scale);
        }
    }

    out[col] = sum;
}

// ============================================================================
// DeepSeek-V4 fused decode kernels
// ============================================================================
//
// The V4 attention core differs from absorbed MLA (no kv_b expansion:
// values ARE the shared keys) and from DSA (no per-layer index reuse
// across the stack here — the selection is computed fresh per layer),
// so it gets its own small kernels. All of them mirror a CPU function
// in `model/mla_v4.rs` exactly (named in each doc comment); the residue
// the reference keeps on the host (top-k picks, Sinkhorn, hash lookups)
// stays on the host in the engine too.

// Trailing-dim interleaved RoPE with a precomputed inverse-frequency
// table and an inverse (de-rotation) flag. Mirrors
// `MlaV4Layer::rope_trailing`: pairs (2i, 2i+1) of the trailing
// `rope_dim` of every `head_dim`-wide row; inverse conjugates sin.
__global__ void v4_rope(float* data,           // [rows, head_dim] in-place
                        const float* inv_freq, // [rope_dim / 2]
                        int rows, int head_dim, int rope_dim,
                        int pos, int inverse) {
    int half = rope_dim / 2;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * half) { return; }
    int row = idx / half;
    int i = idx % half;
    float theta = (float)pos * inv_freq[i];
    float s = sinf(theta);
    float c = cosf(theta);
    if (inverse) { s = -s; }
    float* base = data + (size_t)row * head_dim + (head_dim - rope_dim);
    float x0 = base[2 * i];
    float x1 = base[2 * i + 1];
    base[2 * i] = x0 * c - x1 * s;
    base[2 * i + 1] = x0 * s + x1 * c;
}

// Raw attention dots (no softmax): scores[h, s] = scale * (q[h] . keys[s]).
// Mirrors the scoring half of the `MlaV4Layer::forward_decode` softmax
// loop; the softmax itself (with the per-head sink term) runs in
// `v4_attn_weighted` so dense, CSA and HCA selections share one
// weighting path.
__global__ void v4_scores(const float* q,     // [heads, head_dim]
                          const float* keys,  // [n_keys, head_dim]
                          float* scores,      // [heads, n_keys] out
                          float scale,
                          int heads, int head_dim, int n_keys) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = heads * n_keys;
    if (idx >= total) { return; }
    int h = idx / n_keys;
    int s = idx % n_keys;
    const float* qh = q + (size_t)h * head_dim;
    const float* ks = keys + (size_t)s * head_dim;
    float dot = 0.0f;
    for (int d = 0; d < head_dim; d++) {
        dot += qh[d] * ks[d];
    }
    scores[(size_t)h * n_keys + s] = dot * scale;
}

// Softmax (with sink mass in the denominator only) + weighted sum over
// keys, where values ARE keys (V4 shared compressed KV). Mirrors the
// accumulation half of the `forward_decode` loop, including the
// max-shift: denom = exp(sink - max) + sum(exp(score - max)).
__global__ void v4_attn_weighted(const float* scores, // [heads, n_keys]
                                 const float* keys,   // [n_keys, head_dim]
                                 const float* sinks,  // [heads]
                                 float* out,          // [heads, head_dim]
                                 int heads, int head_dim, int n_keys) {
    int h = blockIdx.x;
    if (h >= heads) { return; }
    int tid = threadIdx.x;
    int nt = blockDim.x;
    const float* sc = scores + (size_t)h * n_keys;
    // Max over keys (grid-stride; every thread sees every key).
    float mx = -3.402823466e+38F;
    for (int s = tid; s < n_keys; s += nt) {
        mx = fmaxf(mx, sc[s]);
    }
    // Block reduce to the max (shared, nt <= 1024).
    extern __shared__ float sh[];
    sh[tid] = mx;
    __syncthreads();
    for (int stride = nt / 2; stride > 0; stride >>= 1) {
        if (tid < stride) { sh[tid] = fmaxf(sh[tid], sh[tid + stride]); }
        __syncthreads();
    }
    float mx_all = sh[0];
    // Pass 2: denominator (sink term + key weights). The sink mass is a
    // single term — adding it on every thread would count it once per
    // thread (256x). Only thread 0 seeds it; every thread adds its
    // strided key subset.
    float ds = 0.0f;
    if (tid == 0) { ds = expf(sinks[h] - mx_all); }
    for (int s = tid; s < n_keys; s += nt) {
        ds += expf(sc[s] - mx_all);
    }
    sh[tid] = ds;
    __syncthreads();
    for (int stride = nt / 2; stride > 0; stride >>= 1) {
        if (tid < stride) { sh[tid] += sh[tid + stride]; }
        __syncthreads();
    }
    float inv = 1.0f / sh[0];
    // Pass 3: normalized weighted sum, one strided dim-band per thread.
    // exp() is recomputed per key (no score-temp buffer); result matches
    // the CPU loop up to float association (parity-tested, not bit-exact).
    float* oh = out + (size_t)h * head_dim;
    for (int d = tid; d < head_dim; d += nt) {
        float acc = 0.0f;
        for (int s = 0; s < n_keys; s++) {
            acc += expf(sc[s] - mx_all) * keys[(size_t)s * head_dim + d];
        }
        oh[d] = acc * inv;
    }
}

// Gated pooling: per-column softmax over state rows, weighted sum into
// one compressed vector. Mirrors `Dsv4Compressor::pool_one`: column `c`
// pools rows with weights softmax(score_col); the caller passes rows
// already resolved (overlap head first-halves + current second-halves,
// or plain rows) so no layout logic lives here. Output is UNNORMED and
// UNROPED — norm + rope run through their own kernels after.
__global__ void v4_pool(const float* k_rows, // [n_rows, d]
                        const float* s_rows, // [n_rows, d]
                        float* out,          // [d]
                        int n_rows, int d) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= d) { return; }
    float mx = -3.402823466e+38F;
    for (int r = 0; r < n_rows; r++) {
        mx = fmaxf(mx, s_rows[(size_t)r * d + c]);
    }
    float denom = 0.0f;
    for (int r = 0; r < n_rows; r++) {
        denom += expf(s_rows[(size_t)r * d + c] - mx);
    }
    float acc = 0.0f;
    for (int r = 0; r < n_rows; r++) {
        acc += expf(s_rows[(size_t)r * d + c] - mx) / denom
             * k_rows[(size_t)r * d + c];
    }
    out[c] = acc;
}

// Flat row copy on device (ring slots, comp slots, state rows, carry
// blocks): one thread per element, no reason to round-trip through the
// host for a memcpy.
__global__ void v4_write_row(float* dst, const float* src, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { dst[i] = src[i]; }
}

// Strided row-slice gather: dst[row*len + c] = src[idx[row]*stride + off
// + c]. Covers key gathering (full rows), overlap halves (off 0/d,
// len head_dim, stride wide), and any future strided pick — one thread
// per output element, index list uploaded per use (tiny).
__global__ void v4_gather_rows(const float* src, const int* idx,
                               float* dst, int off, int len, int stride,
                               int n_idx) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_idx * len) { return; }
    int row = i / len;
    int c = i % len;
    dst[(size_t)row * len + c] = src[(size_t)idx[row] * stride + off + c];
}

// Clamped SwiGLU elementwise: up = clamp(up, -L, +L) asymmetrically,
// gate = clamp(gate, -inf, +L] (upper only), out = silu(gate) * up.
// Mirrors `clamp_range` + activation in `MoeExpert::forward` for
// `swiglu_limit > 0`. The unclamped path composes silu_f32 + mul_f32.
__global__ void v4_swiglu_clamp_mul(const float* up, const float* gate,
                                    float* out, float limit, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) { return; }
    float u = fminf(fmaxf(up[i], -limit), limit);
    float g = fminf(gate[i], limit);
    // SiLU(g) * u, matching the CPU `backend.silu` = g / (1 + exp(-g)).
    float s = g / (1.0f + expf(-g));
    out[i] = s * u;
}

// ============================================================================
// Quantized Operations - Q6_K (high quality K-quant)
// ============================================================================

// Q6_K block layout (210 bytes for 256 values):
// - ql: [128] u8 - low 4 bits
// - qh: [64] u8 - high 2 bits
// - scales: [16] i8 - signed per-group scales
// - d: f16 (2 bytes) - super scale

__global__ void vec_mat_q6k(const unsigned char* weight,
                            const float* vec,
                            float* out,
                            int k, int n) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= n) { return; }

    int num_blocks = k / 256;
    float sum = 0.0f;

    for (int block_idx = 0; block_idx < num_blocks; block_idx++) {
        const unsigned char* block = weight + (block_idx * n + col) * 210;

        // d is at offset 208 (after ql[128] + qh[64] + scales[16])
        unsigned short d_bits = block[208] | (block[209] << 8);
        float d = half_to_float(d_bits);

        int vec_base = block_idx * 256;

        // Process 256 elements in two groups of 128
        for (int ng = 0; ng < 2; ng++) {
            int ql_base = ng * 64;
            int qh_base = 128 + ng * 32;
            int sc_base = 192 + ng * 8;
            int o_base = ng * 128;

            for (int l = 0; l < 32; l++) {
                int is_idx = l / 16;

                int q1 = ((block[ql_base + l] & 0x0F) | ((block[qh_base + l] & 0x03) << 4)) - 32;
                int q2 = ((block[ql_base + l + 32] & 0x0F) | (((block[qh_base + l] >> 2) & 0x03) << 4)) - 32;
                int q3 = ((block[ql_base + l] >> 4) | (((block[qh_base + l] >> 4) & 0x03) << 4)) - 32;
                int q4 = ((block[ql_base + l + 32] >> 4) | (((block[qh_base + l] >> 6) & 0x03) << 4)) - 32;

                float sc1 = d * (float)((signed char)block[sc_base + is_idx]);
                float sc2 = d * (float)((signed char)block[sc_base + is_idx + 2]);
                float sc3 = d * (float)((signed char)block[sc_base + is_idx + 4]);
                float sc4 = d * (float)((signed char)block[sc_base + is_idx + 6]);

                sum += vec[vec_base + o_base + l]      * (sc1 * (float)q1);
                sum += vec[vec_base + o_base + l + 32]  * (sc2 * (float)q2);
                sum += vec[vec_base + o_base + l + 64]  * (sc3 * (float)q3);
                sum += vec[vec_base + o_base + l + 96]  * (sc4 * (float)q4);
            }
        }
    }

    out[col] = sum;
}

// ============================================================================
// Quantized Operations - Q5_K (5-bit K-quant)
// ============================================================================

// Q5_K block layout (176 bytes for 256 values):
// - d: f16 (2 bytes) at offset 0
// - dmin: f16 (2 bytes) at offset 2
// - scales: [12] u8 at offset 4
// - qh: [32] u8 at offset 16  (high bits)
// - qs: [128] u8 at offset 48 (low 4 bits)

__global__ void vec_mat_q5k(const unsigned char* weight,
                            const float* vec,
                            float* out,
                            int k, int n) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= n) { return; }

    int num_blocks = k / 256;
    float sum = 0.0f;

    for (int block_idx = 0; block_idx < num_blocks; block_idx++) {
        const unsigned char* block = weight + (block_idx * n + col) * 176;

        unsigned short d_bits = block[0] | (block[1] << 8);
        unsigned short dmin_bits = block[2] | (block[3] << 8);
        float d = half_to_float(d_bits);
        float dmin = half_to_float(dmin_bits);

        // Decode scales and mins from 12 bytes at offset 4
        float scales[8], mins[8];
        for (int j = 0; j < 4; j++) {
            scales[j] = (float)(block[4 + j] & 0x3F);
            mins[j] = (float)(block[4 + j + 4] & 0x3F);
        }
        for (int j = 4; j < 8; j++) {
            scales[j] = (float)((block[4 + j + 4] & 0x0F) | ((block[4 + j - 4] >> 6) << 4));
            mins[j] = (float)(((block[4 + j + 4] >> 4) & 0x0F) | ((block[4 + j] >> 6) << 4));
        }

        const unsigned char* qh = block + 16;   // [32] high bits
        const unsigned char* qs = block + 48;    // [128] low nibbles

        int vec_base = block_idx * 256;
        int qs_idx = 0;
        int is = 0;
        unsigned char u1 = 1;
        unsigned char u2 = 2;

        for (int group = 0; group < 4; group++) {
            float d1 = d * scales[is];
            float m1 = dmin * mins[is];
            float d2 = d * scales[is + 1];
            float m2 = dmin * mins[is + 1];

            // First 32: low nibbles + high bit u1
            for (int l = 0; l < 32; l++) {
                float lo4 = (float)(qs[qs_idx + l] & 0x0F);
                float hi5 = (qh[l] & u1) ? 16.0f : 0.0f;
                sum += vec[vec_base] * (d1 * (lo4 + hi5) - m1);
                vec_base++;
            }

            // Next 32: high nibbles + high bit u2
            for (int l = 0; l < 32; l++) {
                float hi4 = (float)((qs[qs_idx + l] >> 4) & 0x0F);
                float hi5 = (qh[l] & u2) ? 16.0f : 0.0f;
                sum += vec[vec_base] * (d2 * (hi4 + hi5) - m2);
                vec_base++;
            }

            qs_idx += 32;
            is += 2;
            u1 <<= 2;
            u2 <<= 2;
        }
    }

    out[col] = sum;
}

// ============================================================================
// Attention
// ============================================================================

// Single-head attention for one query position
// Computes: softmax(q @ K^T / sqrt(d)) @ V
__global__ void attention_single_head(const float* q,        // [head_dim]
                                       const float* k_cache, // [kv_len, head_dim]
                                       const float* v_cache, // [kv_len, head_dim]
                                       float* out,           // [head_dim]
                                       int head_dim, int kv_len, int q_pos,
                                       float scale) {
    extern __shared__ float shared[];
    float* scores = shared;  // [kv_len]
    
    int tid = threadIdx.x;
    int dim = threadIdx.y * blockDim.x + threadIdx.x;
    
    // Step 1: Compute attention scores (q @ K^T)
    if (dim < kv_len) {
        float score = 0.0f;
        for (int d = 0; d < head_dim; d++) {
            score += q[d] * k_cache[dim * head_dim + d];
        }
        score *= scale;
        
        // Apply causal mask
        if (dim > q_pos) {
            score = -MY_INFINITY;
        }
        scores[dim] = score;
    }
    __syncthreads();
    
    // Step 2: Softmax
    // Find max
    if (tid == 0) {
        float max_val = -MY_INFINITY;
        for (int i = 0; i < kv_len; i++) {
            max_val = fmaxf(max_val, scores[i]);
        }
        
        // Exp and sum
        float sum = 0.0f;
        for (int i = 0; i < kv_len; i++) {
            scores[i] = expf(scores[i] - max_val);
            sum += scores[i];
        }
        
        // Normalize
        for (int i = 0; i < kv_len; i++) {
            scores[i] /= sum;
        }
    }
    __syncthreads();
    
    // Step 3: Weighted sum of values (scores @ V)
    if (dim < head_dim) {
        float sum = 0.0f;
        for (int i = 0; i < kv_len; i++) {
            sum += scores[i] * v_cache[i * head_dim + dim];
        }
        out[dim] = sum;
    }
}

// Copy a single KV pair to the cache at position pos. Keys and values may
// have different per-head widths (k_dim, v_dim).
// k: [num_kv_heads * k_dim], v: [num_kv_heads * v_dim]
// k_cache: [num_kv_heads, max_seq_len, k_dim]
// v_cache: [num_kv_heads, max_seq_len, v_dim]
// Dispatch: at least num_kv_heads * max(k_dim, v_dim) threads.
__global__ void update_kv_cache(const float* k, const float* v,
                                 float* k_cache, float* v_cache,
                                 int num_kv_heads, int k_dim, int v_dim,
                                 int max_seq_len, int pos) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < num_kv_heads * k_dim) {
        int head = idx / k_dim;
        int d = idx % k_dim;
        k_cache[((size_t)head * max_seq_len + pos) * k_dim + d] = k[idx];
    }
    if (idx < num_kv_heads * v_dim) {
        int head = idx / v_dim;
        int d = idx % v_dim;
        v_cache[((size_t)head * max_seq_len + pos) * v_dim + d] = v[idx];
    }
}

// Multi-head attention with GQA support
// q: [num_heads * head_dim]
// k_cache, v_cache: [num_kv_heads * max_seq_len * head_dim]
// out: [num_heads * head_dim]
// One block per query head
//
// Shared memory layout: scores[kv_len] + reduce[blockDim.x]
__global__ void attention_multihead(const float* q,
                                     const float* k_cache,
                                     const float* v_cache,
                                     float* out,
                                     int num_heads, int num_kv_heads,
                                     int head_dim, int max_seq_len,
                                     int kv_len, float scale) {
    extern __shared__ float shared[];
    float* scores = shared;            // [kv_len]
    float* reduce = shared + kv_len;   // [blockDim.x]
    
    int head = blockIdx.x;
    int tid = threadIdx.x;
    int nthreads = blockDim.x;
    
    // GQA: map query head to KV head
    int heads_per_kv = num_heads / num_kv_heads;
    int kv_head = head / heads_per_kv;
    
    // Offset into Q for this head
    const float* q_head = q + head * head_dim;
    // Offset into KV cache for this KV head
    const float* k_head = k_cache + kv_head * max_seq_len * head_dim;
    const float* v_head = v_cache + kv_head * max_seq_len * head_dim;
    
    // Step 1: Compute attention scores (parallel over kv_len)
    for (int pos = tid; pos < kv_len; pos += nthreads) {
        float score = 0.0f;
        for (int d = 0; d < head_dim; d++) {
            score += q_head[d] * k_head[pos * head_dim + d];
        }
        scores[pos] = score * scale;
    }
    __syncthreads();
    
    // Step 2: Parallel softmax over scores[0..kv_len]
    // 2a: Find max via parallel reduction.
    float local_max = -MY_INFINITY;
    for (int i = tid; i < kv_len; i += nthreads) {
        local_max = fmaxf(local_max, scores[i]);
    }
    reduce[tid] = local_max;
    __syncthreads();
    for (int s = nthreads / 2; s > 0; s >>= 1) {
        if (tid < s) {
            reduce[tid] = fmaxf(reduce[tid], reduce[tid + s]);
        }
        __syncthreads();
    }
    float max_val = reduce[0];
    __syncthreads();
    
    // 2b: Compute exp(score - max) and sum via parallel reduction.
    float local_sum = 0.0f;
    for (int i = tid; i < kv_len; i += nthreads) {
        float e = expf(scores[i] - max_val);
        scores[i] = e;
        local_sum += e;
    }
    reduce[tid] = local_sum;
    __syncthreads();
    for (int s = nthreads / 2; s > 0; s >>= 1) {
        if (tid < s) {
            reduce[tid] += reduce[tid + s];
        }
        __syncthreads();
    }
    float inv_sum = 1.0f / reduce[0];
    __syncthreads();
    
    // 2c: Normalize.
    for (int i = tid; i < kv_len; i += nthreads) {
        scores[i] *= inv_sum;
    }
    __syncthreads();
    
    // Step 3: Weighted sum of values (parallel over head_dim)
    float* out_head = out + head * head_dim;
    for (int d = tid; d < head_dim; d += nthreads) {
        float sum = 0.0f;
        for (int pos = 0; pos < kv_len; pos++) {
            sum += scores[pos] * v_head[pos * head_dim + d];
        }
        out_head[d] = sum;
    }
}

// ============================================================================
// Weighted accumulation: out[i] += scale * x[i]
// ============================================================================

__global__ void scaled_add_f32(float* out, const float* x, float scale, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        out[idx] += scale * x[idx];
    }
}

// ============================================================================
// DeltaNet: Depthwise 1D Convolution + SiLU
// ============================================================================
//
// conv_state: [(kernel_size-1), channels] ring buffer
// qkv_in: [channels] current input
// conv_w: [channels * kernel_size] (weight[ch * ks + ki])
// conv_out: [channels] = silu(conv(state, qkv))
// Updates conv_state in-place.

__global__ void deltanet_conv1d_silu(
    float* conv_state,
    const float* qkv_in,
    const float* conv_w,
    float* conv_out,
    int channels,
    int kernel_size
) {
    int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= channels) { return; }

    int buf_len = kernel_size - 1;

    float sum = 0.0f;
    for (int ki = 0; ki < buf_len; ki++) {
        sum += conv_state[ki * channels + ch] * conv_w[ch * kernel_size + ki];
    }
    sum += qkv_in[ch] * conv_w[ch * kernel_size + (kernel_size - 1)];

    // SiLU
    float sig = 1.0f / (1.0f + expf(-sum));
    conv_out[ch] = sum * sig;

    // Update state: shift left and append current input
    // Each thread handles its own channel - no race
    for (int ki = 0; ki < buf_len - 1; ki++) {
        conv_state[ki * channels + ch] = conv_state[(ki + 1) * channels + ch];
    }
    conv_state[(buf_len - 1) * channels + ch] = qkv_in[ch];
}

// ============================================================================
// DeltaNet: Full recurrent state update + gated RMS norm output
// ============================================================================
//
// One block per value head; the block's threads split the head's value rows
// (state rows). Every per-row operation (decay, S k, delta update, S q) only
// touches its own row of S, so rows are independent; each element sees the
// same operations in the same order as a single-thread sweep, and the scalar
// per-head terms (beta, gate, Q/K norms, the output RMS) are computed by every
// thread with the same sequential sums.
//
// conv_out: [qkv_dim] - output of conv1d+silu
// gate_z: [d_inner] - output of gate projection
// ba_raw: [num_k_heads * ba_per_group] - beta/alpha from ssm_ba projection
// ssm_a: [num_v_heads] - decay multiplier
// dt_bias: [num_v_heads] - decay bias
// norm_w: [head_v_dim] - RMS norm weights
// ssm_state: [num_v_heads * head_v_dim * head_k_dim] - recurrent state (modified)
// output: [d_inner] - final output before output projection

// config_buf: [num_v_heads, num_k_heads, head_v_dim, head_k_dim, kv_ratio, d_inner, qkv_dim]
// norm_eps: epsilon for the output gated RMS norm (host `ssm_norm.eps`).
// l2_eps: epsilon for the per-head Q/K L2 normalization. Qwen3Next/Qwen3.5
//   pass 1e-6 (the hardcoded historical value); Qwen4Exp passes the model's
//   `layer_norm_rms_epsilon`.
// gate_activation: output-gate activation, 0 = silu (Qwen3Next/Qwen3.5, the
//   historical value), 1 = sigmoid (Qwen4Exp).
__global__ void deltanet_recurrent(
    float* ssm_state,
    const float* conv_out,
    const float* gate_z,
    const float* ba_raw,
    const float* ssm_a,
    const float* dt_bias,
    const float* norm_w,
    float* output,
    const int* config_buf,
    float norm_eps,
    float l2_eps,
    int gate_activation
) {
    int num_v_heads = config_buf[0];
    int num_k_heads = config_buf[1];
    int head_v_dim  = config_buf[2];
    int head_k_dim  = config_buf[3];
    int kv_ratio    = config_buf[4];

    int vh = blockIdx.x;
    if (vh >= num_v_heads) {
        return;
    }

    // Beta/alpha uses interleaved group layout for the packed ba_raw buffer
    int ba_kh = vh / kv_ratio;
    int ba_r = vh % kv_ratio;

    int ba_per_group = 2 * kv_ratio;
    int group_offset = ba_kh * ba_per_group;
    float beta_raw = ba_raw[group_offset + ba_r];
    float alpha_raw = ba_raw[group_offset + kv_ratio + ba_r];

    float beta = 1.0f / (1.0f + expf(-beta_raw));

    // Gate: softplus(alpha + dt_bias) * ssm_a
    float gate_val = alpha_raw + dt_bias[vh];
    float gate;
    if (gate_val > 20.0f) {
        gate = gate_val;
    } else {
        gate = logf(1.0f + expf(gate_val));
    }
    gate *= ssm_a[vh];

    // Q, K, V offsets into conv_out
    // Layout: [Q: num_k_heads*head_k_dim | K: num_k_heads*head_k_dim | V: d_inner]
    // Q and K repeat each key head `kv_ratio` times in place (the reference's
    // `repeat_interleave(kv_ratio, dim=head)`), so v-head `vh` reads k-head
    // `vh / kv_ratio` — the same grouping as the packed beta/alpha layout.
    int q_dim = num_k_heads * head_k_dim;
    int qk_head = vh / kv_ratio;
    int q_offset = qk_head * head_k_dim;
    int k_offset = q_dim + qk_head * head_k_dim;
    int v_offset = q_dim + q_dim + vh * head_v_dim;

    // L2 normalize Q (per k-head)
    float q_norm_sq = 0.0f;
    for (int i = 0; i < head_k_dim; i++) {
        float val = conv_out[q_offset + i];
        q_norm_sq += val * val;
    }
    float q_inv_norm = rsqrtf(q_norm_sq + l2_eps);
    float q_scale = rsqrtf((float)head_k_dim);

    // L2 normalize K (per k-head)
    float k_norm_sq = 0.0f;
    for (int i = 0; i < head_k_dim; i++) {
        float val = conv_out[k_offset + i];
        k_norm_sq += val * val;
    }
    float k_inv_norm = rsqrtf(k_norm_sq + l2_eps);

    // State pointer for this head
    int s_offset = vh * head_v_dim * head_k_dim;
    float* s = ssm_state + s_offset;

    float decay = expf(gate);
    if (decay > 1e10f) {
        decay = 1e10f;
    }

    int o_offset = vh * head_v_dim;
    for (int vi = threadIdx.x; vi < head_v_dim; vi += blockDim.x) {
        float* row = s + vi * head_k_dim;

        // Decay the row (s *= exp(gate)) and form sk = S[vi, :] . k_normalized
        float dot = 0.0f;
        for (int ki = 0; ki < head_k_dim; ki++) {
            float sv = row[ki] * decay;
            row[ki] = sv;
            float k_val = conv_out[k_offset + ki] * k_inv_norm;
            dot += sv * k_val;
        }

        // delta = (v - sk) * beta
        float v_val = conv_out[v_offset + vi];
        float delta = (v_val - dot) * beta;

        // State update s[vi, :] += delta * k^T, then o[vi] = S[vi, :] . q_normalized
        float odot = 0.0f;
        for (int ki = 0; ki < head_k_dim; ki++) {
            float k_val = conv_out[k_offset + ki] * k_inv_norm;
            float sv = row[ki] + delta * k_val;
            row[ki] = sv;
            float q_val = conv_out[q_offset + ki] * q_inv_norm * q_scale;
            odot += sv * q_val;
        }
        output[o_offset + vi] = odot;
    }
    __syncthreads();

    // Gated RMS norm: output = rms_norm(output) * silu(gate_z)
    float ss = 0.0f;
    for (int d = 0; d < head_v_dim; d++) {
        float val = output[o_offset + d];
        ss += val * val;
    }
    float rms = sqrtf(ss / (float)head_v_dim + norm_eps);
    float rms_inv = 1.0f / rms;
    // Every thread has read all of `output` before any overwrites it.
    __syncthreads();

    int norm_w_len = head_v_dim;
    for (int d = threadIdx.x; d < head_v_dim; d += blockDim.x) {
        float normed = output[o_offset + d] * rms_inv * norm_w[d % norm_w_len];
        float z = gate_z[o_offset + d];
        // 0 = silu (default, Qwen3Next/Qwen3.5), 1 = sigmoid (Qwen4Exp).
        float act_z = (gate_activation == 1) ? (1.0f / (1.0f + expf(-z)))
                                             : (z / (1.0f + expf(-z)));
        output[o_offset + d] = normed * act_z;
    }
}

// ============================================================================
// DeltaNet: pack beta/alpha into the group-interleaved recurrent layout
// ============================================================================
//
// beta/alpha: [rows, num_v_heads] each, in value-head order.
// ba: [rows, num_k_heads * 2 * kv_ratio], each row grouped as
// [kh][beta_r..][alpha_r..].
// Grid (num_k_heads, rows): one block per k-head group of one row;
// `kv_ratio` lanes (looped if wider than a block).
__global__ void deltanet_ba_pack(
    const float* beta,
    const float* alpha,
    float* ba,
    int num_k_heads,
    int num_v_heads,
    int kv_ratio
) {
    int kh = blockIdx.x;
    if (kh >= num_k_heads) { return; }
    size_t row = blockIdx.y;
    const float* beta_r = beta + row * (size_t)num_v_heads;
    const float* alpha_r = alpha + row * (size_t)num_v_heads;
    float* ba_r = ba + row * (size_t)num_k_heads * 2 * (size_t)kv_ratio;
    int group = kh * 2 * kv_ratio;
    for (int r = threadIdx.x; r < kv_ratio; r += blockDim.x) {
        int vh = kh * kv_ratio + r;
        if (vh >= num_v_heads) { continue; }
        ba_r[group + r] = beta_r[vh];
        ba_r[group + kv_ratio + r] = alpha_r[vh];
    }
}

// ============================================================================
// Mamba2: Depthwise 1D Convolution + bias + SiLU
// ============================================================================
//
// Same as deltanet_conv1d_silu but with an optional per-channel bias added
// before the SiLU (mamba2 checkpoints carry ssm_conv1d.bias; DeltaNet ones
// do not). conv_state ring buffer is updated in place.
__global__ void mamba2_conv1d_silu(
    float* conv_state,
    const float* xbc_in,
    const float* conv_w,
    const float* conv_b,
    float* conv_out,
    int channels,
    int kernel_size,
    int has_bias
) {
    int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= channels) { return; }

    int buf_len = kernel_size - 1;

    float sum = 0.0f;
    for (int ki = 0; ki < buf_len; ki++) {
        sum += conv_state[ki * channels + ch] * conv_w[ch * kernel_size + ki];
    }
    sum += xbc_in[ch] * conv_w[ch * kernel_size + (kernel_size - 1)];
    if (has_bias != 0) {
        sum += conv_b[ch];
    }

    float sig = 1.0f / (1.0f + expf(-sum));
    conv_out[ch] = sum * sig;

    for (int ki = 0; ki < buf_len - 1; ki++) {
        conv_state[ki * channels + ch] = conv_state[(ki + 1) * channels + ch];
    }
    conv_state[(buf_len - 1) * channels + ch] = xbc_in[ch];
}

// ============================================================================
// Mamba2: Per-head recurrent scan + silu(z) gate
// ============================================================================
//
// One block per head, single thread per block (mirrors deltanet_recurrent;
// head count is 80 for mamba2-2.7b so parallelism is across heads).
//
// The x||B||C conv+SiLU reuses deltanet_conv1d_silu (it is generic over
// channels). The gated RMSNorm over d_inner runs as a separate rms_norm
// launch afterwards because it needs a cross-head reduction.
//
// ssm_state: [n_heads * head_dim * d_state], s[(h*head_dim+p)*d_state + n]
// conv_out:  [conv_ch] = silu(conv(x||B||C)), conv_ch = d_inner + 2*g*d_state
// in_proj:   [d_inner (z) | conv_ch (raw x||B||C, unused here) | n_heads (dt)]
// ssm_a:     [n_heads] stored negative, decay = exp(dt * A)
// ssm_d:     [n_heads] skip connection (read only when has_d != 0)
// dt_bias:   [n_heads]
// output:    [d_inner] = (C·state + D*x) * silu(z), pre-norm
// config_buf: [n_heads, head_dim, d_state, n_groups, d_inner, has_d]
__global__ void mamba2_recurrent(
    float* ssm_state,
    const float* conv_out,
    const float* in_proj,
    const float* ssm_a,
    const float* ssm_d,
    const float* dt_bias,
    float* output,
    const int* config_buf
) {
    int n_heads  = config_buf[0];
    int head_dim = config_buf[1];
    int d_state  = config_buf[2];
    int n_groups = config_buf[3];
    int d_inner  = config_buf[4];
    int has_d    = config_buf[5];

    int h = blockIdx.x;
    if (h >= n_heads) { return; }
    if (threadIdx.x != 0) { return; }

    int conv_ch = d_inner + 2 * n_groups * d_state;
    int group_size = n_heads / n_groups;
    int g = h / group_size;

    // dt = softplus(dt_raw + dt_bias)
    float dt_val = in_proj[d_inner + conv_ch + h] + dt_bias[h];
    float dt = dt_val > 20.0f ? dt_val : logf(1.0f + expf(dt_val));
    float decay = expf(dt * ssm_a[h]);

    const float* b = conv_out + d_inner + g * d_state;
    const float* c = conv_out + d_inner + n_groups * d_state + g * d_state;

    for (int p = 0; p < head_dim; p++) {
        int idx = h * head_dim + p;
        float x = conv_out[idx];
        float* s = ssm_state + idx * d_state;
        float acc = 0.0f;
        for (int n = 0; n < d_state; n++) {
            s[n] = decay * s[n] + dt * b[n] * x;
            acc += c[n] * s[n];
        }
        if (has_d != 0) { acc += ssm_d[h] * x; }

        float z = in_proj[idx];
        float silu_z = z / (1.0f + expf(-z));
        output[idx] = acc * silu_z;
    }
}

// ============================================================================
// Mamba2: Per-group RMS normalization
// ============================================================================
//
// Normalizes each contiguous group of d_inner/n_groups channels with its own
// RMS statistic (mamba2 stores ssm_norm as [d_inner/g, g]). One block per
// group, single thread (group sizes are ~1-8k, launched once per token).
__global__ void mamba2_group_norm(
    const float* y,
    const float* norm_w,
    float* out,
    int group_size,
    float eps
) {
    int g = blockIdx.x;
    if (threadIdx.x != 0) { return; }

    const float* yg = y + g * group_size;
    float* og = out + g * group_size;

    float ss = 0.0f;
    for (int i = 0; i < group_size; i++) {
        ss += yg[i] * yg[i];
    }
    float inv_rms = rsqrtf(ss / (float)group_size + eps);
    for (int i = 0; i < group_size; i++) {
        og[i] = yg[i] * inv_rms * norm_w[g * group_size + i];
    }
}

// ============================================================================
// DeepSeek MLA: interleaved RoPE + KV cache row write
// ============================================================================
//
// GLM-5.2 phase 6d, Task 3: `mla_rope_write`/`mla_attn`/`mla_attn_sparse`
// below have no production launch site anymore — `process_tokens` calls
// only their `_rows` twins (`mla_rope_write_rows`/`mla_attn_rows`/
// `mla_attn_sparse_rows`, further down). DO NOT DELETE these three: they are
// the reference implementation the `*_matches_*_at_one_row` kernel-vs-kernel
// equality oracles in `tests/glm_dsa_gpu.rs` measure the `_rows` kernels
// against. A dead-code sweep (or Task 6, which changes the batching again)
// removing them would silently delete the ground truth those tests compare
// to, not just unreachable code.
//
// One block per head, single thread (head dims are small; parallelism is
// across heads — the proven deltanet/mamba2 pattern).
//
// q:   [heads * (qk_nope+qk_rope)] — q_pe (last qk_rope of each head) is
//      rotated IN PLACE with interleaved pairs (2i, 2i+1), the DeepSeek
//      checkpoint layout.
// kva: [kv_lora + qk_rope] — the shared k_pe lives at offset kv_lora; it is
//      read-only here (every head computes the same rotation into its own
//      cache row, so there is no race).
// kvb: [heads * (qk_nope + v_head)] — per-head [k_nope | v].
__global__ void mla_rope_write(
    float* q,
    const float* kva,
    const float* kvb,
    float* k_cache,
    float* v_cache,
    const float* inv_freq,
    float mscale,
    int position,
    int heads,
    int qk_nope,
    int qk_rope,
    int v_head,
    int max_seq,
    int kv_lora
) {
    int h = blockIdx.x;
    if (h >= heads || threadIdx.x != 0) { return; }
    int qk_head = qk_nope + qk_rope;
    int half = qk_rope / 2;
    float pos = (float)position;

    // Rope q_pe in place.
    float* qpe = q + h * qk_head + qk_nope;
    for (int i = 0; i < half; i++) {
        float theta = pos * inv_freq[i];
        float c = cosf(theta) * mscale;
        float s = sinf(theta) * mscale;
        float x0 = qpe[2 * i];
        float x1 = qpe[2 * i + 1];
        qpe[2 * i] = x0 * c - x1 * s;
        qpe[2 * i + 1] = x0 * s + x1 * c;
    }

    // K row: [k_nope | rope(k_pe)].
    float* krow = k_cache + ((size_t)h * max_seq + position) * qk_head;
    const float* knope = kvb + h * (qk_nope + v_head);
    for (int d = 0; d < qk_nope; d++) {
        krow[d] = knope[d];
    }
    const float* kpe = kva + kv_lora;
    for (int i = 0; i < half; i++) {
        float theta = pos * inv_freq[i];
        float c = cosf(theta) * mscale;
        float s = sinf(theta) * mscale;
        float x0 = kpe[2 * i];
        float x1 = kpe[2 * i + 1];
        krow[qk_nope + 2 * i] = x0 * c - x1 * s;
        krow[qk_nope + 2 * i + 1] = x0 * s + x1 * c;
    }

    // V row.
    float* vrow = v_cache + ((size_t)h * max_seq + position) * v_head;
    const float* v = kvb + h * (qk_nope + v_head) + qk_nope;
    for (int d = 0; d < v_head; d++) {
        vrow[d] = v[d];
    }
}

// ============================================================================
// DeepSeek MLA: per-head attention over the cache (K dim != V dim)
// ============================================================================
__global__ void mla_attn(
    const float* q,
    const float* k_cache,
    const float* v_cache,
    float* scores,   // [heads * max_seq] scratch
    float* out,      // [heads * v_head]
    float softmax_scale,
    int position,
    int heads,
    int qk_head,
    int v_head,
    int max_seq
) {
    int h = blockIdx.x;
    if (h >= heads || threadIdx.x != 0) { return; }
    int kv_len = position + 1;
    const float* qh = q + h * qk_head;
    const float* kh = k_cache + (size_t)h * max_seq * qk_head;
    float* sh = scores + (size_t)h * max_seq;

    float max_logit = -1e30f;
    for (int t = 0; t < kv_len; t++) {
        const float* kt = kh + (size_t)t * qk_head;
        float dot = 0.0f;
        for (int d = 0; d < qk_head; d++) {
            dot += qh[d] * kt[d];
        }
        dot *= softmax_scale;
        sh[t] = dot;
        if (dot > max_logit) { max_logit = dot; }
    }
    float denom = 0.0f;
    for (int t = 0; t < kv_len; t++) {
        sh[t] = expf(sh[t] - max_logit);
        denom += sh[t];
    }
    float inv = 1.0f / denom;

    const float* vh = v_cache + (size_t)h * max_seq * v_head;
    float* oh = out + h * v_head;
    for (int d = 0; d < v_head; d++) {
        oh[d] = 0.0f;
    }
    for (int t = 0; t < kv_len; t++) {
        float w = sh[t] * inv;
        const float* vt = vh + (size_t)t * v_head;
        for (int d = 0; d < v_head; d++) {
            oh[d] += w * vt[d];
        }
    }
}

// ============================================================================
// out += w * x  (MoE expert accumulation)
// ============================================================================
__global__ void scale_add_f32(float* out, const float* x, float w, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] += w * x[i];
    }
}

// Per-head RMS normalization for QK norm (Qwen3)
// data: [num_heads * kl] in-place
// norm_weight: [norm_dim]
// One block per head, threads cooperate on the reduction
__global__ void qk_norm_per_head(float* data, const float* norm_weight,
                                  float eps, int num_heads, int kl, int norm_dim) {
    extern __shared__ float shared[];
    float* reduce = shared;

    int head = blockIdx.x;
    if (head >= num_heads) { return; }

    float* head_data = data + head * kl;
    int tid = threadIdx.x;
    int nt = blockDim.x;

    // Sum of squares
    float local_ss = 0.0f;
    for (int d = tid; d < norm_dim; d += nt) {
        local_ss += head_data[d] * head_data[d];
    }
    reduce[tid] = local_ss;
    __syncthreads();
    for (int s = nt / 2; s > 0; s >>= 1) {
        if (tid < s) { reduce[tid] += reduce[tid + s]; }
        __syncthreads();
    }

    float rms_inv = rsqrtf(reduce[0] / (float)norm_dim + eps);

    // Scale
    for (int d = tid; d < norm_dim && d < kl; d += nt) {
        head_data[d] = head_data[d] * rms_inv * norm_weight[d];
    }
}

// Partial RoPE: apply RoPE only to `rope_dims` dimensions of each head,
// starting at `rope_offset` within the head (0 = the leading section, the
// HF convention; `kl - rope_dims` = the trailing section). Mirrors the host
// `Attention::forward` partial-RoPE branch: the offset comes from
// `rope_partial_at_end` and pair `i`'s frequency is
// `1 / freq_base^(2i / freq_dim)` (`freq_dim` = `rope_freq_dim`, which
// differs from `rope_dims` for Gemma-4 global layers). Text-position MRoPE
// is plain RoPE, so there is no section term.
// q: [num_q_heads * kl], k: [num_kv_heads * kl], both in-place
// Dispatch: (num_q_heads + num_kv_heads) blocks; any block size (the pair
// loop is block-strided).
__global__ void partial_rope(float* q, float* k,
                              int num_q_heads, int num_kv_heads,
                              int kl, int rope_dims, int rope_offset,
                              int pos, float freq_base, float freq_scale,
                              int use_neox, int freq_dim) {
    int block = blockIdx.x;
    int half_dim = rope_dims / 2;

    float* head_ptr;

    if (block < num_q_heads) {
        head_ptr = q + block * kl + rope_offset;
    } else {
        int kv_head = block - num_q_heads;
        if (kv_head >= num_kv_heads) { return; }
        head_ptr = k + kv_head * kl + rope_offset;
    }

    float position = (float)pos / freq_scale;
    for (int i = threadIdx.x; i < half_dim; i += blockDim.x) {
        float freq = 1.0f / powf(freq_base, (float)(2 * i) / (float)freq_dim);
        float theta = position * freq;
        float cos_val = cosf(theta);
        float sin_val = sinf(theta);

        if (use_neox) {
            float x0 = head_ptr[i];
            float x1 = head_ptr[i + half_dim];
            head_ptr[i]            = x0 * cos_val - x1 * sin_val;
            head_ptr[i + half_dim] = x1 * cos_val + x0 * sin_val;
        } else {
            float x0 = head_ptr[2 * i];
            float x1 = head_ptr[2 * i + 1];
            head_ptr[2 * i]     = x0 * cos_val - x1 * sin_val;
            head_ptr[2 * i + 1] = x1 * cos_val + x0 * sin_val;
        }
    }
}

// Leading-section NeoX RoPE: rotate the first `rope_dims` dimensions of each
// of the `num_q_heads + num_kv_heads` heads in place. Like `partial_rope`
// with `rope_offset = 0`, but with a precomputed `inv_freq` table and fixed
// NeoX pairing, matching the host `rope_leading_neox` for Qwen3.8-Flash-Next. Head stride is
// `head_dim`; `inv_freq` holds `rope_dims/2` frequencies with `freq_scale`
// already folded by the caller. Pair layout is fixed NeoX:
// (i, i + rope_dims/2).
// Dispatch: (num_q_heads + num_kv_heads) blocks, blockDim.x threads; the
// kernel grid-strides the `rope_dims/2` pairs so a 256-thread block still
// rotates a leading section wider than 512 dims.
__global__ void rope_leading(const float* inv_freq,
                              float* q, float* k,
                              int num_q_heads, int num_kv_heads,
                              int head_dim, int rope_dims, int pos) {
    int block = blockIdx.x;
    int half = rope_dims / 2;

    float* head_ptr;
    if (block < num_q_heads) {
        head_ptr = q + block * head_dim;
    } else {
        int kv_head = block - num_q_heads;
        if (kv_head >= num_kv_heads) { return; }
        head_ptr = k + kv_head * head_dim;
    }

    for (int i = threadIdx.x; i < half; i += blockDim.x) {
        float theta = (float)pos * inv_freq[i];
        float cos_val = cosf(theta);
        float sin_val = sinf(theta);

        float x0 = head_ptr[i];
        float x1 = head_ptr[i + half];
        head_ptr[i]           = x0 * cos_val - x1 * sin_val;
        head_ptr[i + half]    = x0 * sin_val + x1 * cos_val;
    }
}

// Attention gate: out[i] = sigmoid(gate[i]) * attn[i]
__global__ void attention_gate_sigmoid(const float* gate, const float* attn,
                                        float* out, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float g = 1.0f / (1.0f + expf(-gate[idx]));
        out[idx] = g * attn[idx];
    }
}

// Split Q output into q_proper and gate per head
// q_raw: [num_heads * (kl + vl)] — per head: [q(kl) | gate(vl)]
// q_out: [num_heads * kl], gate_out: [num_heads * vl]
__global__ void split_q_gate(const float* q_raw, float* q_out, float* gate_out,
                              int num_heads, int kl, int vl) {
    int head = blockIdx.x;
    if (head >= num_heads) { return; }
    int tid = threadIdx.x;
    int nt = blockDim.x;
    int per_head = kl + vl;

    for (int d = tid; d < kl; d += nt) {
        q_out[head * kl + d] = q_raw[head * per_head + d];
    }
    for (int d = tid; d < vl; d += nt) {
        gate_out[head * vl + d] = q_raw[head * per_head + kl + d];
    }
}

// Full attention with causal masking (for non-cached attention)
// q: [num_heads, seq_len, head_dim], k: [num_kv_heads, kv_len, head_dim]
// v: [num_kv_heads, kv_len, head_dim], out: [num_heads, seq_len, head_dim]
// Online softmax — uses O(head_dim + blockDim.x) shared memory
// Dispatch: grid(num_heads, seq_len), block(256)
__global__ void attention_full(const float* q, const float* k, const float* v,
                                float* out,
                                int num_heads, int num_kv_heads,
                                int seq_len, int kv_len, int head_dim,
                                float scale) {
    extern __shared__ float shared[];
    float* accum     = shared;              // [head_dim]
    float* reduction = shared + head_dim;   // [blockDim.x]
    // 4 extra floats at shared + head_dim + blockDim.x
    float* s_vals    = shared + head_dim + blockDim.x;

    int head = blockIdx.x;
    int s    = blockIdx.y;
    int tid  = threadIdx.x;
    int nt   = blockDim.x;

    int kv_head = head / (num_heads / num_kv_heads);
    int q_abs_pos = kv_len - seq_len + s;

    for (int d = tid; d < head_dim; d += nt) {
        accum[d] = 0.0f;
    }
    if (tid == 0) {
        s_vals[0] = -CUDART_INF_F; // max_score
        s_vals[1] = 0.0f;          // sum_exp
    }
    __syncthreads();

    int q_base = head * seq_len * head_dim + s * head_dim;

    for (int kv_pos = 0; kv_pos <= q_abs_pos && kv_pos < kv_len; kv_pos++) {
        // Dot product Q · K
        float local_dot = 0.0f;
        int k_base = kv_head * kv_len * head_dim + kv_pos * head_dim;
        for (int d = tid; d < head_dim; d += nt) {
            local_dot += q[q_base + d] * k[k_base + d];
        }
        reduction[tid] = local_dot;
        __syncthreads();
        for (int stride = nt / 2; stride > 0; stride >>= 1) {
            if (tid < stride) { reduction[tid] += reduction[tid + stride]; }
            __syncthreads();
        }

        float score = reduction[0] * scale;

        if (tid == 0) {
            float old_max = s_vals[0];
            if (score > old_max) {
                s_vals[3] = expf(old_max - score); // correction
                s_vals[1] *= s_vals[3];
                s_vals[0] = score;
            } else {
                s_vals[3] = 1.0f;
            }
            s_vals[2] = expf(score - s_vals[0]); // weight
            s_vals[1] += s_vals[2];
        }
        __syncthreads();

        float w = s_vals[2];
        float c = s_vals[3];
        int v_base = kv_head * kv_len * head_dim + kv_pos * head_dim;
        for (int d = tid; d < head_dim; d += nt) {
            accum[d] = accum[d] * c + w * v[v_base + d];
        }
        __syncthreads();
    }

    float inv_sum = (s_vals[1] > 0.0f) ? 1.0f / s_vals[1] : 0.0f;
    int out_base = head * seq_len * head_dim + s * head_dim;
    for (int d = tid; d < head_dim; d += nt) {
        out[out_base + d] = accum[d] * inv_sum;
    }
}

// FP16 conversion: f32 -> f16
__global__ void f32_to_f16(const float* input, half* output, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        output[idx] = __float2half(input[idx]);
    }
}

// FP16 conversion: f16 -> f32
__global__ void f16_to_f32(const half* input, float* output, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        output[idx] = __half2float(input[idx]);
    }
}

// FP16 vector-matrix multiply: out = x @ W^T (FP16 compute, FP32 accumulation)
// x: [in_dim] (f16), W: [out_dim, in_dim] (f16), out: [out_dim] (f16)
// Each thread block computes one output element
__global__ void vec_mat_f16(const half* x, const half* weight,
                             half* out, int in_dim, int out_dim) {
    extern __shared__ float reduce[];
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int nt  = blockDim.x;
    if (row >= out_dim) { return; }

    float sum = 0.0f;
    const half* w_row = weight + row * in_dim;
    for (int i = tid; i < in_dim; i += nt) {
        sum += __half2float(x[i]) * __half2float(w_row[i]);
    }
    reduce[tid] = sum;
    __syncthreads();
    for (int s = nt / 2; s > 0; s >>= 1) {
        if (tid < s) { reduce[tid] += reduce[tid + s]; }
        __syncthreads();
    }
    if (tid == 0) {
        out[row] = __float2half(reduce[0]);
    }
}

// FP16 element-wise add
__global__ void add_f16(const half* a, const half* b, half* out, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        out[idx] = __float2half(__half2float(a[idx]) + __half2float(b[idx]));
    }
}

// FP16 SiLU activation
__global__ void silu_f16(const half* input, half* output, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float x = __half2float(input[idx]);
        output[idx] = __float2half(x / (1.0f + expf(-x)));
    }
}

// FP16 element-wise multiply
__global__ void mul_f16(const half* a, const half* b, half* out, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        out[idx] = __float2half(__half2float(a[idx]) * __half2float(b[idx]));
    }
}

// FP16 RMS norm (fused: normalize and scale)
__global__ void rms_norm_f16(const half* x, const half* weight,
                              half* out, int n, float eps) {
    extern __shared__ float reduce[];
    int tid = threadIdx.x;
    int nt  = blockDim.x;

    float local_ss = 0.0f;
    for (int i = tid; i < n; i += nt) {
        float xi = __half2float(x[i]);
        local_ss += xi * xi;
    }
    reduce[tid] = local_ss;
    __syncthreads();
    for (int s = nt / 2; s > 0; s >>= 1) {
        if (tid < s) { reduce[tid] += reduce[tid + s]; }
        __syncthreads();
    }
    float rms_inv = rsqrtf(reduce[0] / (float)n + eps);
    for (int i = tid; i < n; i += nt) {
        out[i] = __float2half(__half2float(x[i]) * rms_inv * __half2float(weight[i]));
    }
}

// Flash Attention (cached) — O(v_dim) shared memory, supports any kv_len
// Replaces attention_multihead for generation (single query per head)
// Uses online softmax: no materialization of full score array
// Query/key heads are head_dim wide; value heads are v_dim wide.
// Dispatch: grid(num_heads), block(256),
// shared (v_dim + blockDim.x + 4) floats
__global__ void flash_attention_cached(
    const float* q,         // [num_heads * head_dim]
    const float* k_cache,   // [num_kv_heads * max_seq_len * head_dim]
    const float* v_cache,   // [num_kv_heads * max_seq_len * v_dim]
    float* out,             // [num_heads * v_dim]
    int num_heads, int num_kv_heads,
    int head_dim, int v_dim, int max_seq_len,
    int kv_len, float scale,
    int kv_start,           // first key attended (sliding window), 0 = all
    float softcap           // logit softcap (cap * tanh(s / cap)), 0 = off
) {
    extern __shared__ float smem[];
    float* accum   = smem;                      // [v_dim]
    float* reduce  = smem + v_dim;              // [blockDim.x]
    float* s_vals  = smem + v_dim + blockDim.x; // [4]: max, sum, weight, correction

    int head = blockIdx.x;
    int tid  = threadIdx.x;
    int nt   = blockDim.x;
    int kv_head = head / (num_heads / num_kv_heads);

    for (int d = tid; d < v_dim; d += nt) { accum[d] = 0.0f; }
    if (tid == 0) { s_vals[0] = -CUDART_INF_F; s_vals[1] = 0.0f; }
    __syncthreads();

    const float* q_head = q + head * head_dim;
    size_t k_off = (size_t)kv_head * max_seq_len * head_dim;
    size_t v_off = (size_t)kv_head * max_seq_len * v_dim;

    for (int pos = kv_start; pos < kv_len; pos++) {
        float local_dot = 0.0f;
        for (int d = tid; d < head_dim; d += nt) {
            local_dot += q_head[d] * k_cache[k_off + pos * head_dim + d];
        }
        reduce[tid] = local_dot;
        __syncthreads();
        for (int s = nt / 2; s > 0; s >>= 1) {
            if (tid < s) { reduce[tid] += reduce[tid + s]; }
            __syncthreads();
        }
        float score = reduce[0] * scale;
        if (softcap > 0.0f) {
            score = softcap * tanhf(score / softcap);
        }

        if (tid == 0) {
            float old_max = s_vals[0];
            if (score > old_max) {
                s_vals[3] = expf(old_max - score);
                s_vals[1] *= s_vals[3];
                s_vals[0] = score;
            } else {
                s_vals[3] = 1.0f;
            }
            s_vals[2] = expf(score - s_vals[0]);
            s_vals[1] += s_vals[2];
        }
        __syncthreads();

        float w = s_vals[2], c = s_vals[3];
        for (int d = tid; d < v_dim; d += nt) {
            accum[d] = accum[d] * c + w * v_cache[v_off + (size_t)pos * v_dim + d];
        }
        __syncthreads();
    }

    float inv = (s_vals[1] > 0.0f) ? 1.0f / s_vals[1] : 0.0f;
    int out_base = head * v_dim;
    for (int d = tid; d < v_dim; d += nt) {
        out[out_base + d] = accum[d] * inv;
    }
}

// Causal attention for a run of query rows at consecutive positions.
// Row r's query sits at position first_kv_len - 1 + r and attends cache
// positions 0..first_kv_len + r (its own K/V must already be in the cache).
// Dispatch: grid(num_heads, n_rows), block(32 * n_warps), dynamic shared
// memory n_warps * (v_dim + 2) floats. Each warp takes every n_warps-th
// position with a lane-split dot product and its own online softmax; the
// warps' partial results are merged at the end. head_dim (the key width)
// and v_dim (the value width) are each <= 32 * FA_ROWS_MAX_PER_LANE.
// q: [n_rows, num_heads * head_dim], out: [n_rows, num_heads * v_dim],
// k_cache: [num_kv_heads, max_seq_len, head_dim],
// v_cache: [num_kv_heads, max_seq_len, v_dim].
#define FA_ROWS_MAX_PER_LANE 16
__global__ void flash_attention_rows(
    const float* q, const float* k_cache, const float* v_cache, float* out,
    int num_heads, int num_kv_heads, int head_dim, int v_dim, int max_seq_len,
    int first_kv_len, float scale
) {
    extern __shared__ float smem[];
    int n_warps = blockDim.x / 32;
    float* w_acc = smem;                        // [n_warps * v_dim]
    float* w_max = smem + n_warps * v_dim;      // [n_warps]
    float* w_sum = w_max + n_warps;             // [n_warps]

    int head = blockIdx.x;
    int row = blockIdx.y;
    int warp = threadIdx.x / 32;
    int lane = threadIdx.x % 32;
    int kv_len = first_kv_len + row;
    int kv_head = head / (num_heads / num_kv_heads);
    int per_lane = (head_dim + 31) / 32;
    int per_lane_v = (v_dim + 31) / 32;

    const float* qh = q + ((size_t)row * num_heads + head) * head_dim;
    const float* kb = k_cache + (size_t)kv_head * max_seq_len * head_dim;
    const float* vb = v_cache + (size_t)kv_head * max_seq_len * v_dim;

    float qr[FA_ROWS_MAX_PER_LANE];
    float acc[FA_ROWS_MAX_PER_LANE];
    #pragma unroll
    for (int j = 0; j < FA_ROWS_MAX_PER_LANE; j++) {
        int d = lane + 32 * j;
        qr[j] = (j < per_lane && d < head_dim) ? qh[d] : 0.0f;
        acc[j] = 0.0f;
    }

    float m = -CUDART_INF_F;
    float l = 0.0f;
    for (int pos = warp; pos < kv_len; pos += n_warps) {
        const float* kr = kb + (size_t)pos * head_dim;
        float dot = 0.0f;
        #pragma unroll
        for (int j = 0; j < FA_ROWS_MAX_PER_LANE; j++) {
            int d = lane + 32 * j;
            if (j < per_lane && d < head_dim) {
                dot += qr[j] * kr[d];
            }
        }
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_xor_sync(0xffffffff, dot, off);
        }
        float score = dot * scale;
        float m_new = fmaxf(m, score);
        float corr = expf(m - m_new);
        float p = expf(score - m_new);
        l = l * corr + p;
        const float* vr = vb + (size_t)pos * v_dim;
        #pragma unroll
        for (int j = 0; j < FA_ROWS_MAX_PER_LANE; j++) {
            int d = lane + 32 * j;
            if (j < per_lane_v && d < v_dim) {
                acc[j] = acc[j] * corr + p * vr[d];
            }
        }
        m = m_new;
    }

    #pragma unroll
    for (int j = 0; j < FA_ROWS_MAX_PER_LANE; j++) {
        int d = lane + 32 * j;
        if (j < per_lane_v && d < v_dim) {
            w_acc[warp * v_dim + d] = acc[j];
        }
    }
    if (lane == 0) {
        w_max[warp] = m;
        w_sum[warp] = l;
    }
    __syncthreads();

    float gmax = -CUDART_INF_F;
    for (int w = 0; w < n_warps; w++) {
        gmax = fmaxf(gmax, w_max[w]);
    }
    float* o = out + ((size_t)row * num_heads + head) * v_dim;
    for (int d = threadIdx.x; d < v_dim; d += blockDim.x) {
        float total = 0.0f;
        float val = 0.0f;
        for (int w = 0; w < n_warps; w++) {
            if (w_sum[w] > 0.0f) {
                float c = expf(w_max[w] - gmax);
                total += w_sum[w] * c;
                val += w_acc[w * v_dim + d] * c;
            }
        }
        o[d] = (total > 0.0f) ? val / total : 0.0f;
    }
}

// Batched RoPE: apply RoPE to [num_heads, seq_len, head_dim] tensors
// Each position gets a different frequency based on (start_pos + s)
// Dispatch: grid(max(num_heads, num_kv_heads), seq_len), block(half_dim)
__global__ void rope_batch(float* q, float* k,
                            int num_heads, int num_kv_heads, int head_dim,
                            int seq_len, int start_pos,
                            float freq_base, float freq_scale,
                            int use_neox) {
    int head = blockIdx.x;
    int s    = blockIdx.y;
    int i    = threadIdx.x;
    int half_dim = head_dim / 2;

    if (i >= half_dim) { return; }

    int pos = start_pos + s;
    float freq = 1.0f / powf(freq_base, (float)(2 * i) / (float)head_dim);
    float position = (float)pos / freq_scale;
    float theta = position * freq;
    float cos_theta = cosf(theta);
    float sin_theta = sinf(theta);

    if (head < num_heads) {
        int base = head * seq_len * head_dim + s * head_dim;
        int idx0, idx1;
        if (use_neox) {
            idx0 = base + i;
            idx1 = base + i + half_dim;
        } else {
            idx0 = base + 2 * i;
            idx1 = base + 2 * i + 1;
        }
        float q0 = q[idx0];
        float q1 = q[idx1];
        q[idx0] = q0 * cos_theta - q1 * sin_theta;
        q[idx1] = q0 * sin_theta + q1 * cos_theta;
    }

    if (head < num_kv_heads) {
        int base = head * seq_len * head_dim + s * head_dim;
        int idx0, idx1;
        if (use_neox) {
            idx0 = base + i;
            idx1 = base + i + half_dim;
        } else {
            idx0 = base + 2 * i;
            idx1 = base + 2 * i + 1;
        }
        float k0 = k[idx0];
        float k1 = k[idx1];
        k[idx0] = k0 * cos_theta - k1 * sin_theta;
        k[idx1] = k0 * sin_theta + k1 * cos_theta;
    }
}

// Batched KV cache update: write seq_len positions to cache starting at start_pos
// k_new: [num_kv_heads, seq_len, head_dim]
// k_cache: [num_kv_heads, max_seq_len, head_dim]
// Dispatch: grid((total + 255) / 256), block(256)
__global__ void update_kv_cache_batch(const float* k_new, const float* v_new,
                                       float* k_cache, float* v_cache,
                                       int num_kv_heads, int head_dim,
                                       int max_seq_len, int seq_len,
                                       int start_pos) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = num_kv_heads * seq_len * head_dim;
    if (idx >= total) { return; }

    int head = idx / (seq_len * head_dim);
    int remainder = idx % (seq_len * head_dim);
    int s = remainder / head_dim;
    int d = remainder % head_dim;

    int cache_pos = start_pos + s;
    int cache_idx = head * max_seq_len * head_dim + cache_pos * head_dim + d;

    k_cache[cache_idx] = k_new[idx];
    v_cache[cache_idx] = v_new[idx];
}

// Batched matrix-vector multiply for linear projections on batch of tokens
// x: [batch_size, in_dim], weight: [out_dim, in_dim], out: [batch_size, out_dim]
// Dispatch: grid(out_dim, batch_size), block(256)
__global__ void batched_linear(const float* x, const float* weight,
                                float* out, int batch_size,
                                int in_dim, int out_dim) {
    int row = blockIdx.x;   // output dimension
    int b   = blockIdx.y;   // batch index
    int tid = threadIdx.x;
    int nt  = blockDim.x;

    if (row >= out_dim || b >= batch_size) { return; }

    extern __shared__ float reduce[];

    float sum = 0.0f;
    const float* x_ptr = x + b * in_dim;
    const float* w_ptr = weight + row * in_dim;
    for (int i = tid; i < in_dim; i += nt) {
        sum += x_ptr[i] * w_ptr[i];
    }
    reduce[tid] = sum;
    __syncthreads();
    for (int s = nt / 2; s > 0; s >>= 1) {
        if (tid < s) { reduce[tid] += reduce[tid + s]; }
        __syncthreads();
    }
    if (tid == 0) {
        out[b * out_dim + row] = reduce[0];
    }
}

// =========================================================================
// TurboQuant: attention with compressed KV cache
// =========================================================================

// Compute attention scores between a full-precision query and 2-bit packed
// quantized keys, then apply softmax and return weighted sum of dequantized
// values. Each block handles one attention head.
//
// Keys are stored as packed 2-bit codebook indices (4 values per byte).
// Values are stored identically. The codebook has 4 centroids.
//
// Dispatch: grid(num_heads), block(256)
__global__ void turboquant_attention_2bit(
    const float* q,                 // [num_heads * head_dim] — rotated query
    const unsigned char* k_packed,  // [num_kv_heads * kv_len * packed_dim] — packed keys
    const unsigned char* v_packed,  // [num_kv_heads * kv_len * packed_dim]
    const float* k_centroids,       // [4] — codebook centroids for keys
    const float* v_centroids,       // [4] — codebook centroids for values
    const float* v_rotation_signs,  // [num_kv_heads * head_dim] — sign flip for inverse rotation
    float* out,                     // [num_heads * head_dim]
    int num_heads, int num_kv_heads,
    int head_dim, int kv_len,
    int packed_dim,                 // = (head_dim + 3) / 4
    float scale
) {
    int head = blockIdx.x;
    int tid = threadIdx.x;
    int kv_head = head / (num_heads / num_kv_heads);

    extern __shared__ float smem[];
    float* scores = smem;                   // [kv_len]
    float* value_accum = smem + kv_len;     // [head_dim]

    const float* q_head = q + head * head_dim;
    const unsigned char* k_base = k_packed + kv_head * kv_len * packed_dim;
    const unsigned char* v_base = v_packed + kv_head * kv_len * packed_dim;

    // Phase 1: compute attention scores
    for (int pos = tid; pos < kv_len; pos += blockDim.x) {
        const unsigned char* k_entry = k_base + pos * packed_dim;
        float dot = 0.0f;
        for (int d = 0; d < packed_dim; d++) {
            unsigned char packed = k_entry[d];
            int base_d = d * 4;
            if (base_d < head_dim) { dot += q_head[base_d] * k_centroids[packed & 0x3]; }
            if (base_d + 1 < head_dim) { dot += q_head[base_d + 1] * k_centroids[(packed >> 2) & 0x3]; }
            if (base_d + 2 < head_dim) { dot += q_head[base_d + 2] * k_centroids[(packed >> 4) & 0x3]; }
            if (base_d + 3 < head_dim) { dot += q_head[base_d + 3] * k_centroids[(packed >> 6) & 0x3]; }
        }
        scores[pos] = dot * scale;
    }
    __syncthreads();

    // Phase 2: online softmax (find max, compute exp, normalize)
    float local_max = -1e30f;
    for (int pos = tid; pos < kv_len; pos += blockDim.x) {
        local_max = fmaxf(local_max, scores[pos]);
    }
    // Warp reduce max
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_max = fmaxf(local_max, __shfl_down_sync(0xFFFFFFFF, local_max, offset));
    }
    if (tid % 32 == 0) { smem[kv_len + head_dim + (tid / 32)] = local_max; }
    __syncthreads();
    float global_max = -1e30f;
    int num_warps_actual = (blockDim.x + 31) / 32;
    for (int w = 0; w < num_warps_actual; w++) {
        global_max = fmaxf(global_max, smem[kv_len + head_dim + w]);
    }

    float local_sum = 0.0f;
    for (int pos = tid; pos < kv_len; pos += blockDim.x) {
        float e = expf(scores[pos] - global_max);
        scores[pos] = e;
        local_sum += e;
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_sum += __shfl_down_sync(0xFFFFFFFF, local_sum, offset);
    }
    if (tid % 32 == 0) { smem[kv_len + head_dim + (tid / 32)] = local_sum; }
    __syncthreads();
    float total_sum = 0.0f;
    for (int w = 0; w < num_warps_actual; w++) {
        total_sum += smem[kv_len + head_dim + w];
    }
    float inv_sum = 1.0f / (total_sum + 1e-8f);

    for (int pos = tid; pos < kv_len; pos += blockDim.x) {
        scores[pos] *= inv_sum;
    }
    __syncthreads();

    // Phase 3: weighted sum of dequantized values
    // Zero output accumulator
    for (int d = tid; d < head_dim; d += blockDim.x) {
        value_accum[d] = 0.0f;
    }
    __syncthreads();

    for (int pos = 0; pos < kv_len; pos++) {
        float w = scores[pos];
        if (w < 1e-8f) { continue; }
        const unsigned char* v_entry = v_base + pos * packed_dim;
        for (int d = tid; d < head_dim; d += blockDim.x) {
            int byte_idx = d / 4;
            int bit_offset = (d % 4) * 2;
            unsigned char packed = v_entry[byte_idx];
            int idx = (packed >> bit_offset) & 0x3;
            float deq_val = v_centroids[idx];
            atomicAdd(&value_accum[d], w * deq_val);
        }
    }
    __syncthreads();

    // Write output (value_accum is in rotated space; for now, output directly)
    float* out_head = out + head * head_dim;
    for (int d = tid; d < head_dim; d += blockDim.x) {
        out_head[d] = value_accum[d];
    }
}

// ---- GLM-5.2 DSA (DeepSeek Sparse Attention) ----

// Partial interleaved RoPE over the LAST `rope_dims` of each `d_i`-wide row
// (`num_rows` contiguous rows). Mirrors model::dsa::apply_partial_rope:
// pairs (2i, 2i+1) with freq i, mscale 1.0 (the indexer uses a plain base
// frequency, no YaRN ramp). One block per row.
//
// An ODD `rope_dims` leaves the unpaired trailing dimension unrotated:
// interleaved rope rotates (2i, 2i+1) pairs, `inv_freq` is only `rope_dims/2`
// long, and model::dsa's CPU twin (via apply_yarn_rope) does exactly the same,
// so this is the parity-preserving behavior rather than an oversight. It is a
// deliberate no-op on that one dimension, not a dropped write.
//
// DO NOT DELETE — see the retention banner above `mla_rope_write`. Since
// GLM-5.2 phase 6d Task 4 this kernel has no production launch site
// (`dsa_select_rows` calls `dsa_rope_rows`), but it is the reference
// implementation `dsa_rope_rows_matches_dsa_rope_at_one_row` measures the
// batched twin against, and the CPU-parity tests
// (`dsa_rope_kernel_matches_cpu_interleaved_partial_rope` and the two
// degenerate-geometry tests) pin its arithmetic to `model::dsa`.
__global__ void dsa_rope(
    float* data,
    const float* inv_freq,
    int num_rows,
    int d_i,
    int rope_dims,
    int position
) {
    int r = blockIdx.x;
    if (r >= num_rows || threadIdx.x != 0) { return; }
    if (rope_dims <= 0) { return; }
    // `rope_dims > d_i` would make the offset below negative and this kernel
    // would write *ahead* of `data` — out of bounds with no fault reported.
    // Host-side validation (validate_dsa_supported) rejects that geometry
    // before any device state exists; this is the belt-and-braces device guard.
    if (rope_dims > d_i) { return; }
    int half = rope_dims / 2;
    float* row = data + (size_t)r * d_i + (d_i - rope_dims);
    float pos = (float)position;
    for (int i = 0; i < half; i++) {
        float theta = pos * inv_freq[i];
        float c = cosf(theta);
        float s = sinf(theta);
        float x0 = row[2 * i];
        float x1 = row[2 * i + 1];
        row[2 * i]     = x0 * c - x1 * s;
        row[2 * i + 1] = x0 * s + x1 * c;
    }
}

// Lightning-indexer score for every cached key position:
//   I_s = sum_{j<h_i} w_j * ReLU(q_j . k_s)
// `keys` is the MQA indexer key cache [max_seq, d_i] (one key per token,
// shared across indexer heads); one thread per key position.
//
// DO NOT DELETE — see the retention banner above `mla_rope_write`. Since
// GLM-5.2 phase 6d Task 4 this kernel has no production launch site
// (`dsa_select_rows` calls `dsa_scores_rows`), but it is the reference
// implementation `dsa_scores_rows_matches_dsa_scores_at_one_row` measures the
// batched twin against, and `dsa_scores_kernel_matches_cpu_reference` pins its
// arithmetic to the CPU indexer formula.
__global__ void dsa_scores(
    const float* q,
    const float* keys,
    const float* w,
    float* scores,
    int kv_len,
    int h_i,
    int d_i
) {
    int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= kv_len) { return; }
    const float* k = keys + (size_t)s * d_i;
    float acc = 0.0f;
    for (int j = 0; j < h_i; j++) {
        const float* qj = q + (size_t)j * d_i;
        float dot = 0.0f;
        for (int d = 0; d < d_i; d++) {
            dot += qj[d] * k[d];
        }
        acc += w[j] * fmaxf(dot, 0.0f);
    }
    scores[s] = acc;
}

// ============================================================================
// Row-batched DSA indexer (GLM-5.2 phase 6d, Task 4)
// ============================================================================
//
// Same contract as the row-batched MLA section further down: one launch covers
// `n_rows` rows of the T-wide indexer scratch (row `i` at offset
// `i * <stride>`, row-major by row), `blockIdx.y` selects the row, and the
// absolute causal position of row `i` comes from `positions[row_offset + i]` —
// a DEVICE ARRAY, never a scalar base plus row. That matters more here than
// anywhere else in the forward: the indexer's candidate pool is
// `positions[r] + 1` keys long, so it is one key LONGER for every successive
// row of the batch. A shared bound would let an earlier row score (and then
// select) keys belonging to positions it cannot causally see, which stays
// finite and plausible in the logits.
//
// Both kernels are REQUIRED to be byte-identical to their single-row twins
// (`dsa_rope`/`dsa_scores`) at `n_rows == 1, row_offset == 0`, enforced by
// `dsa_rope_rows_matches_dsa_rope_at_one_row` and
// `dsa_scores_rows_matches_dsa_scores_at_one_row` in tests/glm_dsa_gpu.rs.

// Row-batched twin of `dsa_rope`. `data` holds `rows_per_token` consecutive
// `d_i`-wide rows per batch row (1 for the indexer key, `h_i` for the indexer
// query rows), so batch row `r` starts at `r * rows_per_token * d_i`.
__global__ void dsa_rope_rows(
    float* data,
    const float* inv_freq,
    int rows_per_token,
    int d_i,
    int rope_dims,
    const int* positions,
    int row_offset,
    int n_rows
) {
    int row = blockIdx.y;
    if (row >= n_rows) { return; }
    int r = blockIdx.x;
    if (r >= rows_per_token || threadIdx.x != 0) { return; }
    if (rope_dims <= 0) { return; }
    // Same belt-and-braces guard as `dsa_rope`: `rope_dims > d_i` would make
    // the offset below negative and write *ahead* of `data`.
    if (rope_dims > d_i) { return; }
    int actual_row = row_offset + row;
    int half = rope_dims / 2;
    float* rowp = data
        + (size_t)actual_row * rows_per_token * d_i
        + (size_t)r * d_i
        + (d_i - rope_dims);
    float pos = (float)positions[actual_row];
    for (int i = 0; i < half; i++) {
        float theta = pos * inv_freq[i];
        float c = cosf(theta);
        float s = sinf(theta);
        float x0 = rowp[2 * i];
        float x1 = rowp[2 * i + 1];
        rowp[2 * i]     = x0 * c - x1 * s;
        rowp[2 * i + 1] = x0 * s + x1 * c;
    }
}

// Row-batched twin of `dsa_scores`. `q` is [n_rows_total, h_i, d_i], `w` is
// [n_rows_total, h_i] and `scores` is [n_rows_total, max_seq]; `keys` is the
// single shared MQA indexer key cache, exactly as in the scalar kernel.
//
// The scalar kernel takes `kv_len` as an argument; here each row derives its
// own from `positions[actual_row] + 1` (the causal window IS the candidate
// pool) rather than taking a per-row array the host would have to upload.
// Entries of `scores` past a row's own `kv_len` are left untouched — the host
// slices each row's scores to that row's `kv_len` before running top-k, and
// reading further would hand an earlier row positions it cannot see.
__global__ void dsa_scores_rows(
    const float* q,
    const float* keys,
    const float* w,
    float* scores,
    const int* positions,
    int h_i,
    int d_i,
    int max_seq,
    int row_offset,
    int n_rows
) {
    int row = blockIdx.y;
    if (row >= n_rows) { return; }
    int actual_row = row_offset + row;
    int kv_len = positions[actual_row] + 1;
    int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= kv_len) { return; }
    const float* qr = q + (size_t)actual_row * h_i * d_i;
    const float* wr = w + (size_t)actual_row * h_i;
    const float* k = keys + (size_t)s * d_i;
    float acc = 0.0f;
    for (int j = 0; j < h_i; j++) {
        const float* qj = qr + (size_t)j * d_i;
        float dot = 0.0f;
        for (int d = 0; d < d_i; d++) {
            dot += qj[d] * k[d];
        }
        acc += wr[j] * fmaxf(dot, 0.0f);
    }
    scores[(size_t)actual_row * max_seq + s] = acc;
}

// mla_attn restricted to the `sel_len` key positions listed in `sel`
// (ascending, as produced by model::dsa::select_topk). With `sel` covering
// every causal position this is bit-identical to mla_attn.
//
// Two degenerate inputs are handled defensively rather than trusted, because
// both are silent on a GPU: an empty selection (`sel_len <= 0`) would divide by
// a zero softmax denominator, and an out-of-range `sel[i]` would read (and
// weight) memory past the end of the key/value caches. Neither is reachable
// through dsa_select_rows today — it early-returns to dense below top_k and
// select_topk only ever emits in-range positions — so these guards cost one
// comparison per selected position and never change a valid launch's result.
// DO NOT DELETE — see the retention banner above `mla_rope_write`. This
// kernel has no production launch site (`process_tokens` calls
// `mla_attn_sparse_rows`), but it is the reference implementation
// `mla_attn_sparse_rows_matches_mla_attn_sparse_at_one_row` measures the
// batched twin against. The banner lives ~800 lines up, in a different
// section, so it is repeated here where a top-down dead-code sweep reads.
__global__ void mla_attn_sparse(
    const float* q,
    const float* k_cache,
    const float* v_cache,
    float* scores,   // [heads * max_seq] scratch
    float* out,      // [heads * v_head]
    const int* sel,
    int sel_len,
    float softmax_scale,
    int heads,
    int qk_head,
    int v_head,
    int max_seq
) {
    int h = blockIdx.x;
    if (h >= heads || threadIdx.x != 0) { return; }
    const float* qh = q + h * qk_head;
    const float* kh = k_cache + (size_t)h * max_seq * qk_head;
    float* sh = scores + (size_t)h * max_seq;
    float* oh = out + h * v_head;

    // Zero the output first so every bail-out below leaves a defined result
    // (an empty or fully-invalid selection contributes nothing, which is the
    // only safe interpretation of "attend to no positions").
    for (int d = 0; d < v_head; d++) {
        oh[d] = 0.0f;
    }
    if (sel_len <= 0) { return; }

    float max_logit = -1e30f;
    int valid = 0;
    for (int i = 0; i < sel_len; i++) {
        int p = sel[i];
        if (p < 0 || p >= max_seq) {
            // Out-of-range: park it at -inf so its softmax weight is exactly
            // 0 and it never indexes the caches.
            sh[i] = -MY_INFINITY;
            continue;
        }
        const float* kt = kh + (size_t)p * qk_head;
        float dot = 0.0f;
        for (int d = 0; d < qk_head; d++) {
            dot += qh[d] * kt[d];
        }
        dot *= softmax_scale;
        sh[i] = dot;
        if (dot > max_logit) { max_logit = dot; }
        valid++;
    }
    if (valid == 0) { return; }

    float denom = 0.0f;
    for (int i = 0; i < sel_len; i++) {
        sh[i] = expf(sh[i] - max_logit);
        denom += sh[i];
    }
    // At least one entry is `expf(max_logit - max_logit) == 1`, so denom >= 1.
    float inv = 1.0f / denom;

    const float* vh = v_cache + (size_t)h * max_seq * v_head;
    for (int i = 0; i < sel_len; i++) {
        int p = sel[i];
        if (p < 0 || p >= max_seq) { continue; }
        float wgt = sh[i] * inv;
        const float* vt = vh + (size_t)p * v_head;
        for (int d = 0; d < v_head; d++) {
            oh[d] += wgt * vt[d];
        }
    }
}

// ============================================================================
// Row-batched variants (GLM-5.2 phase 6d, Task 2)
//
// Each kernel processes `n_rows` rows out of a row-major-by-row buffer (row
// `i` at offset `i * n`, never interleaved — see `deepseek_gpu.rs`'s T-row
// scratch buffers). The row a given block handles comes from `blockIdx.y`
// (`blockIdx.x` already indexes within a row), guarded by
// `if (row >= n_rows) return;` so a grid sized larger than the actual row
// count cannot write out of bounds.
//
// `x_row_offset`/`out_row_offset` (norm/matmul kernels) let one launch either
// batch all T rows of two T-wide buffers in lockstep (offsets 0, n_rows = T)
// or process exactly one row `r` of a T-wide input against a single-row-sized
// scratch output at offset 0 (`x_row_offset = r, out_row_offset = 0,
// n_rows = 1`) — the shape the still-per-row DSA/attention/MoE stages need
// (Tasks 3-5 batch those; this task only widens their inputs/outputs).
// add/mul/silu use one `row_offset` since every caller keeps their operand
// buffers row-aligned. Weights, norm weight/bias, and matmul/bias operands
// are shared across rows and are never row-indexed.
//
// Each kernel is REQUIRED to be byte-identical to its single-row twin at
// n_rows == 1 (offsets 0) — enforced directly by
// `rms_norm_fused_rows_matches_rms_norm_fused_at_one_row` and
// `vec_mat_f32_rows_matches_vec_mat_f32_at_one_row` in tests/glm_dsa_gpu.rs,
// which launch the plain and the `_rows` kernel independently and compare.
// (`gpu_batched_t1_is_byte_identical_to_single_token` looks like it checks
// this too, but both its sides bottom out in the same `process_tokens` call
// — it is a real smoke check on the public T=1 path, not a kernel-arithmetic
// regression net.)

__global__ void add_f32_rows(const float* a, const float* b, float* out,
                              int n, int row_offset, int n_rows) {
    int row = blockIdx.y;
    if (row >= n_rows) { return; }
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) { return; }
    int base = (row_offset + row) * n;
    out[base + idx] = a[base + idx] + b[base + idx];
}

// Broadcasts a shared (non-row-indexed) `bias[n]` onto `n_rows` rows read
// from `out_in` at `in_row_offset` and written to `out` at `out_row_offset`.
// The two offsets are independent (not one shared `row_offset`) because the
// caller writes into a small freshly-allocated `out` scratch buffer sized
// only `n * n_rows` — its own row 0 is `in_row_offset`'s row, not row
// `in_row_offset` of some larger buffer.
__global__ void add_bias_rows(const float* out_in, const float* bias,
                               float* out, int n, int in_row_offset,
                               int out_row_offset, int n_rows) {
    int row = blockIdx.y;
    if (row >= n_rows) { return; }
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) { return; }
    out[(out_row_offset + row) * n + idx] =
        out_in[(in_row_offset + row) * n + idx] + bias[idx];
}

__global__ void mul_f32_rows(const float* a, const float* b, float* out,
                              int n, int row_offset, int n_rows) {
    int row = blockIdx.y;
    if (row >= n_rows) { return; }
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) { return; }
    int base = (row_offset + row) * n;
    out[base + idx] = a[base + idx] * b[base + idx];
}

// `x_row_offset`/`out_row_offset` are independent for the same reason as
// `add_bias_rows`: [`silu_gpu_rows`] writes into a small freshly-allocated
// `out` temp buffer (sized `n * n_rows`, its own row 0 at `out_row_offset`)
// while reading `x` — the real, possibly larger, T-wide buffer — starting at
// `x_row_offset`.
__global__ void silu_f32_rows(const float* x, float* out, int n,
                               int x_row_offset, int out_row_offset,
                               int n_rows) {
    int row = blockIdx.y;
    if (row >= n_rows) { return; }
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) { return; }
    float val = x[(x_row_offset + row) * n + idx];
    out[(out_row_offset + row) * n + idx] = val / (1.0f + expf(-val));
}

__global__ void rms_norm_fused_rows(const float* x, const float* weight,
                                     float* out, float eps, int n,
                                     int x_row_offset, int out_row_offset,
                                     int n_rows) {
    int row = blockIdx.y;
    if (row >= n_rows) { return; }
    const float* xr = x + (x_row_offset + row) * n;
    float* outr = out + (out_row_offset + row) * n;

    extern __shared__ float sdata[];
    int tid = threadIdx.x;
    int stride = blockDim.x;

    float local_sum = 0.0f;
    for (int i = tid; i < n; i += stride) {
        float v = xr[i];
        local_sum += v * v;
    }
    sdata[tid] = local_sum;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) { sdata[tid] += sdata[tid + s]; }
        __syncthreads();
    }

    if (tid == 0) {
        float rms = sqrtf(sdata[0] / (float)n + eps);
        sdata[0] = 1.0f / rms;
    }
    __syncthreads();

    float rms_inv = sdata[0];
    for (int i = tid; i < n; i += stride) {
        outr[i] = xr[i] * rms_inv * weight[i];
    }
}

__global__ void layer_norm_fused_rows(const float* x, const float* weight,
                                       const float* bias, float* out,
                                       float eps, int n,
                                       int x_row_offset, int out_row_offset,
                                       int n_rows) {
    int row = blockIdx.y;
    if (row >= n_rows) { return; }
    const float* xr = x + (x_row_offset + row) * n;
    float* outr = out + (out_row_offset + row) * n;

    extern __shared__ float sdata[];
    int tid = threadIdx.x;
    int stride = blockDim.x;

    float local_sum = 0.0f;
    for (int i = tid; i < n; i += stride) {
        local_sum += xr[i];
    }
    sdata[tid] = local_sum;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) { sdata[tid] += sdata[tid + s]; }
        __syncthreads();
    }
    float mean = sdata[0] / (float)n;
    __syncthreads();

    float local_var = 0.0f;
    for (int i = tid; i < n; i += stride) {
        float d = xr[i] - mean;
        local_var += d * d;
    }
    sdata[tid] = local_var;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) { sdata[tid] += sdata[tid + s]; }
        __syncthreads();
    }

    if (tid == 0) {
        sdata[0] = 1.0f / sqrtf(sdata[0] / (float)n + eps);
    }
    __syncthreads();

    float inv_std = sdata[0];
    for (int i = tid; i < n; i += stride) {
        outr[i] = (xr[i] - mean) * inv_std * weight[i] + bias[i];
    }
}

__global__ void vec_mat_f32_rows(const float* vec, const float* mat, float* out,
                                  int k, int n,
                                  int x_row_offset, int out_row_offset,
                                  int n_rows) {
    int row = blockIdx.y;
    if (row >= n_rows) { return; }
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= n) { return; }

    const float* vecr = vec + (x_row_offset + row) * k;
    float sum = 0.0f;
    for (int i = 0; i < k; i++) {
        sum += vecr[i] * mat[i + col * k];
    }
    out[(out_row_offset + row) * n + col] = sum;
}

__global__ void vec_mat_q4k_rows(const unsigned char* weight, const float* vec,
                                  float* out, int k, int n,
                                  int x_row_offset, int out_row_offset,
                                  int n_rows) {
    int row = blockIdx.y;
    if (row >= n_rows) { return; }
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= n) { return; }

    const float* vecr = vec + (x_row_offset + row) * k;
    int num_blocks = k / 256;
    float sum = 0.0f;

    for (int block_idx = 0; block_idx < num_blocks; block_idx++) {
        const unsigned char* block = weight + (block_idx * n + col) * 144;

        unsigned short d_bits = block[0] | (block[1] << 8);
        unsigned short dmin_bits = block[2] | (block[3] << 8);
        float d = half_to_float(d_bits);
        float dmin = half_to_float(dmin_bits);

        float scales[8], mins[8];
        for (int j = 0; j < 4; j++) {
            scales[j] = (float)(block[4 + j] & 0x3F);
            mins[j] = (float)(block[4 + j + 4] & 0x3F);
        }
        for (int j = 4; j < 8; j++) {
            scales[j] = (float)((block[4 + j + 4] & 0x0F) | ((block[4 + j - 4] >> 6) << 4));
            mins[j] = (float)(((block[4 + j + 4] >> 4) & 0x0F) | ((block[4 + j] >> 6) << 4));
        }

        const unsigned char* qs = block + 16;
        int vec_base = block_idx * 256;
        int qs_idx = 0;
        int is = 0;

        for (int group = 0; group < 4; group++) {
            float d1 = d * scales[is];
            float m1 = dmin * mins[is];
            float d2 = d * scales[is + 1];
            float m2 = dmin * mins[is + 1];

            for (int l = 0; l < 32; l++) {
                float q = (float)(qs[qs_idx + l] & 0x0F);
                float val = d1 * q - m1;
                sum += vecr[vec_base] * val;
                vec_base++;
            }

            for (int l = 0; l < 32; l++) {
                float q = (float)((qs[qs_idx + l] >> 4) & 0x0F);
                float val = d2 * q - m2;
                sum += vecr[vec_base] * val;
                vec_base++;
            }

            qs_idx += 32;
            is += 2;
        }
    }

    out[(out_row_offset + row) * n + col] = sum;
}

__global__ void vec_mat_q8_0_rows(const unsigned char* weight, const float* vec,
                                   float* out, int k, int n,
                                   int x_row_offset, int out_row_offset,
                                   int n_rows) {
    int row = blockIdx.y;
    if (row >= n_rows) { return; }
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= n) { return; }

    const float* vecr = vec + (x_row_offset + row) * k;
    int num_blocks = k / 32;
    float sum = 0.0f;

    for (int block_idx = 0; block_idx < num_blocks; block_idx++) {
        const unsigned char* block = weight + (block_idx * n + col) * 34;

        unsigned short d_bits = block[0] | (block[1] << 8);
        float d = half_to_float(d_bits);

        const signed char* qs = (const signed char*)(block + 2);
        int vec_base = block_idx * 32;

        for (int i = 0; i < 32; i++) {
            float val = d * (float)qs[i];
            sum += vecr[vec_base + i] * val;
        }
    }

    out[(out_row_offset + row) * n + col] = sum;
}

__global__ void vec_mat_q4_0_rows(const unsigned char* weight, const float* vec,
                                   float* out, int k, int n,
                                   int x_row_offset, int out_row_offset,
                                   int n_rows) {
    int row = blockIdx.y;
    if (row >= n_rows) { return; }
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= n) { return; }

    const float* vecr = vec + (x_row_offset + row) * k;
    int num_blocks = k / 32;
    float sum = 0.0f;

    for (int block_idx = 0; block_idx < num_blocks; block_idx++) {
        const unsigned char* block = weight + (block_idx * n + col) * 18;

        unsigned short d_bits = block[0] | (block[1] << 8);
        float d = half_to_float(d_bits);

        const unsigned char* qs = block + 2;
        int vec_base = block_idx * 32;

        for (int i = 0; i < 16; i++) {
            unsigned char byte = qs[i];
            float q_lo = (float)((byte & 0x0F) - 8);
            float q_hi = (float)(((byte >> 4) & 0x0F) - 8);

            sum += vecr[vec_base + i] * (d * q_lo);
            sum += vecr[vec_base + i + 16] * (d * q_hi);
        }
    }

    out[(out_row_offset + row) * n + col] = sum;
}

__global__ void vec_mat_q6k_rows(const unsigned char* weight, const float* vec,
                                  float* out, int k, int n,
                                  int x_row_offset, int out_row_offset,
                                  int n_rows) {
    int row = blockIdx.y;
    if (row >= n_rows) { return; }
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= n) { return; }

    const float* vecr = vec + (x_row_offset + row) * k;
    int num_blocks = k / 256;
    float sum = 0.0f;

    for (int block_idx = 0; block_idx < num_blocks; block_idx++) {
        const unsigned char* block = weight + (block_idx * n + col) * 210;

        unsigned short d_bits = block[208] | (block[209] << 8);
        float d = half_to_float(d_bits);

        int vec_base = block_idx * 256;

        for (int ng = 0; ng < 2; ng++) {
            int ql_base = ng * 64;
            int qh_base = 128 + ng * 32;
            int sc_base = 192 + ng * 8;
            int o_base = ng * 128;

            for (int l = 0; l < 32; l++) {
                int is_idx = l / 16;

                int q1 = ((block[ql_base + l] & 0x0F) | ((block[qh_base + l] & 0x03) << 4)) - 32;
                int q2 = ((block[ql_base + l + 32] & 0x0F) | (((block[qh_base + l] >> 2) & 0x03) << 4)) - 32;
                int q3 = ((block[ql_base + l] >> 4) | (((block[qh_base + l] >> 4) & 0x03) << 4)) - 32;
                int q4 = ((block[ql_base + l + 32] >> 4) | (((block[qh_base + l] >> 6) & 0x03) << 4)) - 32;

                float sc1 = d * (float)((signed char)block[sc_base + is_idx]);
                float sc2 = d * (float)((signed char)block[sc_base + is_idx + 2]);
                float sc3 = d * (float)((signed char)block[sc_base + is_idx + 4]);
                float sc4 = d * (float)((signed char)block[sc_base + is_idx + 6]);

                sum += vecr[vec_base + o_base + l]      * (sc1 * (float)q1);
                sum += vecr[vec_base + o_base + l + 32]  * (sc2 * (float)q2);
                sum += vecr[vec_base + o_base + l + 64]  * (sc3 * (float)q3);
                sum += vecr[vec_base + o_base + l + 96]  * (sc4 * (float)q4);
            }
        }
    }

    out[(out_row_offset + row) * n + col] = sum;
}

__global__ void vec_mat_q5k_rows(const unsigned char* weight, const float* vec,
                                  float* out, int k, int n,
                                  int x_row_offset, int out_row_offset,
                                  int n_rows) {
    int row = blockIdx.y;
    if (row >= n_rows) { return; }
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= n) { return; }

    const float* vecr = vec + (x_row_offset + row) * k;
    int num_blocks = k / 256;
    float sum = 0.0f;

    for (int block_idx = 0; block_idx < num_blocks; block_idx++) {
        const unsigned char* block = weight + (block_idx * n + col) * 176;

        unsigned short d_bits = block[0] | (block[1] << 8);
        unsigned short dmin_bits = block[2] | (block[3] << 8);
        float d = half_to_float(d_bits);
        float dmin = half_to_float(dmin_bits);

        float scales[8], mins[8];
        for (int j = 0; j < 4; j++) {
            scales[j] = (float)(block[4 + j] & 0x3F);
            mins[j] = (float)(block[4 + j + 4] & 0x3F);
        }
        for (int j = 4; j < 8; j++) {
            scales[j] = (float)((block[4 + j + 4] & 0x0F) | ((block[4 + j - 4] >> 6) << 4));
            mins[j] = (float)(((block[4 + j + 4] >> 4) & 0x0F) | ((block[4 + j] >> 6) << 4));
        }

        const unsigned char* qh = block + 16;
        const unsigned char* qs = block + 48;

        int vec_base = block_idx * 256;
        int qs_idx = 0;
        int is = 0;
        unsigned char u1 = 1;
        unsigned char u2 = 2;

        for (int group = 0; group < 4; group++) {
            float d1 = d * scales[is];
            float m1 = dmin * mins[is];
            float d2 = d * scales[is + 1];
            float m2 = dmin * mins[is + 1];

            for (int l = 0; l < 32; l++) {
                float lo4 = (float)(qs[qs_idx + l] & 0x0F);
                float hi5 = (qh[l] & u1) ? 16.0f : 0.0f;
                sum += vecr[vec_base] * (d1 * (lo4 + hi5) - m1);
                vec_base++;
            }

            for (int l = 0; l < 32; l++) {
                float hi4 = (float)((qs[qs_idx + l] >> 4) & 0x0F);
                float hi5 = (qh[l] & u2) ? 16.0f : 0.0f;
                sum += vecr[vec_base] * (d2 * (hi4 + hi5) - m2);
                vec_base++;
            }

            qs_idx += 32;
            is += 2;
            u1 <<= 2;
            u2 <<= 2;
        }
    }

    out[(out_row_offset + row) * n + col] = sum;
}

// ============================================================================
// Row-batched MLA attention (GLM-5.2 phase 6d, Task 3)
// ============================================================================
//
// One launch covers `n_rows` rows of the T-wide `q`/`kva`/`kvb`/`scores`/`out`
// buffers (row `i` at offset `i * <stride>`, same row-major-by-row layout as
// the Task 2 kernels above), all sharing one `row_offset` since every caller
// keeps operand buffers row-aligned (the `add_f32_rows` convention, not the
// `x_row_offset`/`out_row_offset` split used where input and output buffers
// differ in size). `blockIdx.y` selects the row, `blockIdx.x` the head,
// guarded by `if (row >= n_rows) return;` / `if (h >= heads) return;` so an
// oversized grid cannot write out of bounds.
//
// Positions and (for the sparse kernel) selection lengths are passed as
// DEVICE ARRAYS indexed by `row_offset + row`, never a scalar base plus row:
// causal masking rests entirely on each row's own absolute position
// (`deepseek_gpu.rs` — the fused forward's causal bound is `position`, not
// write ordering), so a shared/derived bound would let every row but the
// last attend past its own position while staying finite and plausible —
// the exact silent-wrong-output failure mode this design guards against.
//
// Each kernel is REQUIRED to be byte-identical to its single-row-loop twin
// (`mla_rope_write`/`mla_attn`/`mla_attn_sparse`) at `n_rows == 1,
// row_offset == 0` — enforced by the `*_matches_*_at_one_row` tests in
// tests/glm_dsa_gpu.rs, following the pattern of
// `rms_norm_fused_rows_matches_rms_norm_fused_at_one_row`.
__global__ void mla_rope_write_rows(
    float* q,
    const float* kva,
    const float* kvb,
    float* k_cache,
    float* v_cache,
    const float* inv_freq,
    float mscale,
    const int* positions,
    int heads,
    int qk_nope,
    int qk_rope,
    int v_head,
    int max_seq,
    int kv_lora,
    int row_offset,
    int n_rows
) {
    int row = blockIdx.y;
    if (row >= n_rows) { return; }
    int h = blockIdx.x;
    if (h >= heads || threadIdx.x != 0) { return; }
    int actual_row = row_offset + row;
    int qk_head = qk_nope + qk_rope;
    int half = qk_rope / 2;
    int position = positions[actual_row];
    float pos = (float)position;

    // Rope q_pe in place.
    float* qpe = q + (size_t)actual_row * heads * qk_head + h * qk_head + qk_nope;
    for (int i = 0; i < half; i++) {
        float theta = pos * inv_freq[i];
        float c = cosf(theta) * mscale;
        float s = sinf(theta) * mscale;
        float x0 = qpe[2 * i];
        float x1 = qpe[2 * i + 1];
        qpe[2 * i] = x0 * c - x1 * s;
        qpe[2 * i + 1] = x0 * s + x1 * c;
    }

    // K row: [k_nope | rope(k_pe)].
    float* krow = k_cache + ((size_t)h * max_seq + position) * qk_head;
    const float* kvb_row = kvb + (size_t)actual_row * heads * (qk_nope + v_head);
    const float* knope = kvb_row + h * (qk_nope + v_head);
    for (int d = 0; d < qk_nope; d++) {
        krow[d] = knope[d];
    }
    const float* kpe = kva + (size_t)actual_row * (kv_lora + qk_rope) + kv_lora;
    for (int i = 0; i < half; i++) {
        float theta = pos * inv_freq[i];
        float c = cosf(theta) * mscale;
        float s = sinf(theta) * mscale;
        float x0 = kpe[2 * i];
        float x1 = kpe[2 * i + 1];
        krow[qk_nope + 2 * i] = x0 * c - x1 * s;
        krow[qk_nope + 2 * i + 1] = x0 * s + x1 * c;
    }

    // V row.
    float* vrow = v_cache + ((size_t)h * max_seq + position) * v_head;
    const float* v = kvb_row + h * (qk_nope + v_head) + qk_nope;
    for (int d = 0; d < v_head; d++) {
        vrow[d] = v[d];
    }
}

// Row-batched twin of `mla_attn` — see the section banner above for the
// shared row/offset/position-array contract.
__global__ void mla_attn_rows(
    const float* q,
    const float* k_cache,
    const float* v_cache,
    float* scores,   // [n_rows_total * heads * max_seq] scratch
    float* out,      // [n_rows_total * heads * v_head]
    const int* positions,
    float softmax_scale,
    int heads,
    int qk_head,
    int v_head,
    int max_seq,
    int row_offset,
    int n_rows
) {
    int row = blockIdx.y;
    if (row >= n_rows) { return; }
    int h = blockIdx.x;
    if (h >= heads || threadIdx.x != 0) { return; }
    int actual_row = row_offset + row;
    int position = positions[actual_row];
    int kv_len = position + 1;
    const float* qh = q + (size_t)actual_row * heads * qk_head + h * qk_head;
    const float* kh = k_cache + (size_t)h * max_seq * qk_head;
    float* sh = scores + (size_t)actual_row * heads * max_seq + h * max_seq;

    float max_logit = -1e30f;
    for (int t = 0; t < kv_len; t++) {
        const float* kt = kh + (size_t)t * qk_head;
        float dot = 0.0f;
        for (int d = 0; d < qk_head; d++) {
            dot += qh[d] * kt[d];
        }
        dot *= softmax_scale;
        sh[t] = dot;
        if (dot > max_logit) { max_logit = dot; }
    }
    float denom = 0.0f;
    for (int t = 0; t < kv_len; t++) {
        sh[t] = expf(sh[t] - max_logit);
        denom += sh[t];
    }
    float inv = 1.0f / denom;

    const float* vh = v_cache + (size_t)h * max_seq * v_head;
    float* oh = out + (size_t)actual_row * heads * v_head + h * v_head;
    for (int d = 0; d < v_head; d++) {
        oh[d] = 0.0f;
    }
    for (int t = 0; t < kv_len; t++) {
        float w = sh[t] * inv;
        const float* vt = vh + (size_t)t * v_head;
        for (int d = 0; d < v_head; d++) {
            oh[d] += w * vt[d];
        }
    }
}

// Row-batched twin of `mla_attn_sparse` — see the section banner above for
// the shared row/offset/position-array contract. `sel` is `dsa.sel`
// unsliced ([MAX_BATCH_ROWS * max_seq], row `r` at `r * max_seq` — the same
// buffer and layout `dsa_select_rows` already writes), and `sel_lens[actual_row]`
// is that row's selection length (the device-array twin of the scalar
// `sel_len` the single-row `mla_attn_sparse` takes).
__global__ void mla_attn_sparse_rows(
    const float* q,
    const float* k_cache,
    const float* v_cache,
    float* scores,   // [n_rows_total * heads * max_seq] scratch
    float* out,      // [n_rows_total * heads * v_head]
    const int* sel,       // [n_rows_total * max_seq], row `r` at `r * max_seq`
    const int* sel_lens,  // per-row selection length, indexed by actual_row
    float softmax_scale,
    int heads,
    int qk_head,
    int v_head,
    int max_seq,
    int row_offset,
    int n_rows
) {
    int row = blockIdx.y;
    if (row >= n_rows) { return; }
    int h = blockIdx.x;
    if (h >= heads || threadIdx.x != 0) { return; }
    int actual_row = row_offset + row;
    int sel_len = sel_lens[actual_row];
    const int* sel_r = sel + (size_t)actual_row * max_seq;
    const float* qh = q + (size_t)actual_row * heads * qk_head + h * qk_head;
    const float* kh = k_cache + (size_t)h * max_seq * qk_head;
    float* sh = scores + (size_t)actual_row * heads * max_seq + h * max_seq;
    float* oh = out + (size_t)actual_row * heads * v_head + h * v_head;

    // Zero the output first so every bail-out below leaves a defined result,
    // matching `mla_attn_sparse`'s own defensive-degenerate-input handling.
    for (int d = 0; d < v_head; d++) {
        oh[d] = 0.0f;
    }
    if (sel_len <= 0) { return; }

    float max_logit = -1e30f;
    int valid = 0;
    for (int i = 0; i < sel_len; i++) {
        int p = sel_r[i];
        if (p < 0 || p >= max_seq) {
            sh[i] = -MY_INFINITY;
            continue;
        }
        const float* kt = kh + (size_t)p * qk_head;
        float dot = 0.0f;
        for (int d = 0; d < qk_head; d++) {
            dot += qh[d] * kt[d];
        }
        dot *= softmax_scale;
        sh[i] = dot;
        if (dot > max_logit) { max_logit = dot; }
        valid++;
    }
    if (valid == 0) { return; }

    float denom = 0.0f;
    for (int i = 0; i < sel_len; i++) {
        sh[i] = expf(sh[i] - max_logit);
        denom += sh[i];
    }
    float inv = 1.0f / denom;

    const float* vh = v_cache + (size_t)h * max_seq * v_head;
    for (int i = 0; i < sel_len; i++) {
        int p = sel_r[i];
        if (p < 0 || p >= max_seq) { continue; }
        float wgt = sh[i] * inv;
        const float* vt = vh + (size_t)p * v_head;
        for (int d = 0; d < v_head; d++) {
            oh[d] += wgt * vt[d];
        }
    }
}

// ============================================================================
// Qwen3.8-Flash-Next hyper-connection blocks.
//
// `hc_mix` is the device twin of `HcBlock::mix_inner`: a grouped RMSNorm over
// the `[n_embd, hc, T]` residual, the low-rank `down -> silu(lo/hc) -> up`
// gate, the per-(e,c) sigmoid mean collapse and the `inject` projection. The
// down/up/inject matmuls reuse the existing `vec_mat_*_rows` kernels; these
// four kernels cover everything the matmuls do not. `hc_combine` is the twin
// of `hc_combine`.
//
// Residual layout is row-major `[n_embd, hc, T]` (token axis last; only the gamma is GGUF column-major): element (e, c,
// token) is at `(e * hc + c) * T + token`. The grouped gamma is the loader's
// GGUF column-major weight, gamma(e, c) at `c * n_embd + e` (NOT `e * hc + c`).
// ============================================================================

// Grouped RMSNorm + gamma. One block per (stream, token): reduce the
// sum-of-squares over `n_embd`, then write the normalized, gamma-scaled
// vector token-major so each token's flat `[hc * n_embd]` row is contiguous
// for the matmuls: xn[token * hc * n_embd + c * n_embd + e].
//
// grid: (hc, T); block: power-of-two >= n_embd (<= 1024), dynamic shared.
__global__ void hc_mix_norm(const float* res, const float* gamma, float* xn,
                            int n_embd, int hc, int T, float eps) {
    extern __shared__ float sdata[];
    int c = blockIdx.x;
    int token = blockIdx.y;
    int tid = threadIdx.x;
    int stride = blockDim.x;

    float local_sum = 0.0f;
    for (int e = tid; e < n_embd; e += stride) {
        float v = res[(e * hc + c) * T + token];
        local_sum += v * v;
    }
    sdata[tid] = local_sum;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) { sdata[tid] += sdata[tid + s]; }
        __syncthreads();
    }
    if (tid == 0) {
        float rms = sqrtf(sdata[0] / (float)n_embd + eps);
        sdata[0] = 1.0f / rms;
    }
    __syncthreads();
    float rms_inv = sdata[0];
    int out_base = token * hc * n_embd + c * n_embd;
    for (int e = tid; e < n_embd; e += stride) {
        float v = res[(e * hc + c) * T + token];
        xn[out_base + e] = v * rms_inv * gamma[c * n_embd + e];
    }
}

// Host gate `silu(lo / hc)` = (lo/hc) * sigmoid(lo/hc), elementwise over the
// low-rank `[T * rank]` activation. `inv_hc` is `1/hc`.
__global__ void hc_mix_gate(const float* lo, float* out, float inv_hc, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float s = lo[i] * inv_hc;
        out[i] = s / (1.0f + expf(-s));
    }
}

// Sigmoid mean collapse plus the inject scatter. grid.x covers n_embd + hc
// lanes: the first n_embd lanes write the collapsed mix
//   mixed[e * T + token] = (1/hc) * sum_c xn[tok, c, e] * sigmoid(gate[tok, c, e])
// and the remaining hc lanes write the injection (or zeros) into the
// `[hc, T]` column-major buffer
//   inject_out[c * T + token] = has_inject ? inj[token * hc + c] : 0.
//
// grid: (ceil((n_embd + hc)/256), T); block: 256.
__global__ void hc_mix_collapse(const float* xn, const float* gate,
                                const float* inj, float* mixed,
                                float* inject_out, int n_embd, int hc, int T,
                                int has_inject) {
    int token = blockIdx.y;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int hc_dim = n_embd * hc;
    if (i < n_embd) {
        int base = token * hc_dim + i;
        float acc = 0.0f;
        for (int c = 0; c < hc; c++) {
            float g = gate[base + c * n_embd];
            acc += xn[base + c * n_embd] * (1.0f / (1.0f + expf(-g)));
        }
        mixed[i * T + token] = acc / (float)hc;
    } else if (i < n_embd + hc) {
        int c = i - n_embd;
        inject_out[c * T + token] = has_inject ? inj[token * hc + c] : 0.0f;
    }
}

// Write a sub-block output back into the `[n_embd, hc, T]` residual:
//   out[(e*hc + c)*T + token] = res[..] + block_out[e*T + token] * w
//   w = 2 * sigmoid(inject[c*T + token] / hc)
// broadcast over the streams; one thread per residual element.
__global__ void hc_combine(const float* res, const float* block_out,
                           const float* inject, float* out,
                           int n_embd, int hc, int T) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = n_embd * hc * T;
    if (idx >= total) { return; }
    int token = idx % T;
    int rest = idx / T;
    int c = rest % hc;
    int e = rest / hc;
    float w = 2.0f / (1.0f + expf(-inject[c * T + token] / (float)hc));
    out[idx] = res[idx] + block_out[e * T + token] * w;
}

// bf16-resident weight matvec (Jev / Qwen3.5 bf16 checkpoints).
//
// `w` is the HF `[out, inp]` row-major bf16 matrix, so output row `o` is the
// `inp` contiguous bf16 values at `w + o * inp`. One warp owns one output row:
// it streams that row from global memory exactly once, widens bf16 -> f32 in
// registers (bf16 is the top half of an f32) and dots it against `t` (<= 16)
// activation rows at once, so a prefill chunk of `t` tokens pays one weight
// read instead of `t`. Activation row `r` is `x[(x_row_offset + r) * inp ..]`,
// its result lands at `y[(y_row_offset + r) * out + o]`.
//
// When `inp % 8 == 0` each lane loads 8 bf16 (16 bytes) per step and the
// matching activations as two float4; otherwise a scalar loop handles any
// `inp`. Accumulation is f32 per lane followed by a warp shuffle reduction.
#define MATVEC_BF16_MAX_T 16

__device__ __forceinline__ float bf16_lo_f32(unsigned int u) {
    return __uint_as_float(u << 16);
}

__device__ __forceinline__ float bf16_hi_f32(unsigned int u) {
    return __uint_as_float(u & 0xffff0000u);
}

__global__ void matvec_bf16_rows(const unsigned short* __restrict__ w,
                                 const float* __restrict__ x,
                                 float* __restrict__ y,
                                 int out, int inp,
                                 int x_row_offset, int y_row_offset,
                                 int t) {
    int row = (int)((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    int lane = threadIdx.x & 31;
    if (row >= out) {
        return;
    }
    const unsigned short* wr = w + (size_t)row * (size_t)inp;
    const float* xb = x + (size_t)x_row_offset * (size_t)inp;

    float acc[MATVEC_BF16_MAX_T];
    #pragma unroll
    for (int j = 0; j < MATVEC_BF16_MAX_T; j++) {
        acc[j] = 0.0f;
    }

    if ((inp & 7) == 0) {
        const uint4* wv = (const uint4*)wr;
        int nvec = inp >> 3;
        for (int v = lane; v < nvec; v += 32) {
            uint4 p = wv[v];
            float w0 = bf16_lo_f32(p.x);
            float w1 = bf16_hi_f32(p.x);
            float w2 = bf16_lo_f32(p.y);
            float w3 = bf16_hi_f32(p.y);
            float w4 = bf16_lo_f32(p.z);
            float w5 = bf16_hi_f32(p.z);
            float w6 = bf16_lo_f32(p.w);
            float w7 = bf16_hi_f32(p.w);
            size_t base = (size_t)v << 3;
            #pragma unroll
            for (int j = 0; j < MATVEC_BF16_MAX_T; j++) {
                if (j < t) {
                    const float4* xv = (const float4*)(xb + (size_t)j * (size_t)inp + base);
                    float4 a = xv[0];
                    float4 b = xv[1];
                    acc[j] += w0 * a.x + w1 * a.y + w2 * a.z + w3 * a.w
                            + w4 * b.x + w5 * b.y + w6 * b.z + w7 * b.w;
                }
            }
        }
    } else {
        for (int i = lane; i < inp; i += 32) {
            float wf = __uint_as_float(((unsigned int)wr[i]) << 16);
            #pragma unroll
            for (int j = 0; j < MATVEC_BF16_MAX_T; j++) {
                if (j < t) {
                    acc[j] += wf * xb[(size_t)j * (size_t)inp + i];
                }
            }
        }
    }

    #pragma unroll
    for (int j = 0; j < MATVEC_BF16_MAX_T; j++) {
        if (j < t) {
            float v = acc[j];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                v += __shfl_xor_sync(0xffffffffu, v, off);
            }
            if (lane == 0) {
                y[(size_t)(y_row_offset + j) * (size_t)out + row] = v;
            }
        }
    }
}

} // extern "C"
"#;

/// The include directory NVRTC needs for `cuda_fp16.h`: `$CUDA_HOME/include`,
/// then `$CUDA_PATH/include`, then a fixed list of common toolkit locations.
/// The first one that actually contains `cuda_fp16.h` wins; the result is
/// empty when none does. `env` looks up an environment variable (injected so
/// the ordering is testable without touching the process environment).
pub(crate) fn nvrtc_include_dirs(env: impl Fn(&str) -> Option<String>) -> Vec<String> {
    let from_env = ["CUDA_HOME", "CUDA_PATH"].into_iter().filter_map(|k| {
        env(k).filter(|v| !v.is_empty()).map(|v| {
            std::path::Path::new(&v)
                .join("include")
                .to_string_lossy()
                .into_owned()
        })
    });
    let fixed = [
        "/usr/local/cuda/include",
        "/opt/cuda/targets/x86_64-linux/include",
        "/opt/cuda/include",
        "/usr/include",
    ]
    .into_iter()
    .map(str::to_string);
    from_env
        .chain(fixed)
        .find(|dir| std::path::Path::new(dir).join("cuda_fp16.h").exists())
        .into_iter()
        .collect()
}

/// Most activation rows one `matvec_bf16_rows` launch dots against each
/// weight row (must equal `MATVEC_BF16_MAX_T` in [`KERNEL_SOURCE`]).
pub const MATVEC_BF16_MAX_T: usize = 16;

/// Threads per block of `deltanet_recurrent` (they split a head's state rows).
const DELTANET_RECURRENT_THREADS: u32 = 128;

/// Warps per block of `flash_attention_rows`.
const FLASH_ROWS_WARPS: usize = 8;

/// Largest head size `flash_attention_rows` takes (32 lanes times
/// `FA_ROWS_MAX_PER_LANE` in [`KERNEL_SOURCE`]).
pub const FLASH_ROWS_MAX_HEAD_DIM: usize = 512;

/// Compiled CUDA kernels
#[allow(dead_code)]
pub struct CudaKernels {
    // Element-wise
    pub add_f32: CudaFunction,
    pub mul_f32: CudaFunction,
    pub scale_f32: CudaFunction,

    // Activations
    pub silu_f32: CudaFunction,
    pub gelu_f32: CudaFunction,

    // Normalization (fused single-pass)
    pub rms_norm_fused: CudaFunction,

    // Activations (in-place)
    pub gelu_inplace: CudaFunction,

    // Softmax (legacy three-pass)
    pub softmax_max: CudaFunction,
    pub softmax_exp_sum: CudaFunction,
    pub softmax_div: CudaFunction,
    // Softmax (fused single-pass)
    pub softmax_fused: CudaFunction,

    // Matrix ops
    pub vec_mat_f32: CudaFunction,

    // RoPE
    pub rope_single_pos: CudaFunction,

    // Quantized ops
    pub vec_mat_q4k: CudaFunction,
    pub vec_mat_q8_0: CudaFunction,
    pub vec_mat_q6k: CudaFunction,
    pub vec_mat_q5k: CudaFunction,
    pub vec_mat_qmxfp4: CudaFunction,
    pub v4_rope: CudaFunction,
    pub v4_scores: CudaFunction,
    pub v4_attn_weighted: CudaFunction,
    pub v4_pool: CudaFunction,
    pub v4_write_row: CudaFunction,
    pub v4_gather_rows: CudaFunction,
    pub v4_swiglu_clamp_mul: CudaFunction,

    // KV cache
    pub update_kv_cache: CudaFunction,
    pub attention_multihead: CudaFunction,
    pub vec_mat_q4_0: CudaFunction,

    // Attention
    pub attention_single_head: CudaFunction,
    pub attention_full: CudaFunction,

    // GPU attention support
    pub qk_norm_per_head: CudaFunction,
    pub partial_rope: CudaFunction,
    pub rope_leading: CudaFunction,
    pub attention_gate_sigmoid: CudaFunction,
    pub split_q_gate: CudaFunction,

    // FP16 compute
    pub f32_to_f16: CudaFunction,
    pub f16_to_f32: CudaFunction,
    pub vec_mat_f16: CudaFunction,
    pub add_f16: CudaFunction,
    pub silu_f16: CudaFunction,
    pub mul_f16: CudaFunction,
    pub rms_norm_f16: CudaFunction,

    // Flash Attention
    pub flash_attention_cached: CudaFunction,
    pub flash_attention_rows: CudaFunction,

    // TurboQuant
    pub turboquant_attention_2bit: CudaFunction,

    // Batched inference
    pub rope_batch: CudaFunction,
    pub update_kv_cache_batch: CudaFunction,
    pub batched_linear: CudaFunction,

    // DeltaNet
    pub deltanet_conv1d_silu: CudaFunction,
    pub deltanet_recurrent: CudaFunction,
    pub deltanet_ba_pack: CudaFunction,
    // DeepSeek MLA
    pub mla_rope_write: CudaFunction,
    pub mla_attn: CudaFunction,
    pub dsa_rope: CudaFunction,
    pub dsa_scores: CudaFunction,
    // GLM-5.2 phase 6d, Task 4: row-batched DSA indexer.
    pub dsa_rope_rows: CudaFunction,
    pub dsa_scores_rows: CudaFunction,
    pub mla_attn_sparse: CudaFunction,
    // GLM-5.2 phase 6d, Task 3: row-batched MLA attention.
    pub mla_rope_write_rows: CudaFunction,
    pub mla_attn_rows: CudaFunction,
    pub mla_attn_sparse_rows: CudaFunction,
    pub scale_add_f32: CudaFunction,
    // Mamba2
    pub mamba2_conv1d_silu: CudaFunction,
    pub mamba2_recurrent: CudaFunction,
    pub mamba2_group_norm: CudaFunction,

    // MoE accumulation
    pub scaled_add_f32: CudaFunction,

    // Row-batched variants (GLM-5.2 phase 6d, Task 2)
    pub add_f32_rows: CudaFunction,
    pub add_bias_rows: CudaFunction,
    pub mul_f32_rows: CudaFunction,
    pub silu_f32_rows: CudaFunction,
    pub rms_norm_fused_rows: CudaFunction,
    pub layer_norm_fused_rows: CudaFunction,
    pub vec_mat_f32_rows: CudaFunction,
    pub vec_mat_q4k_rows: CudaFunction,
    pub vec_mat_q8_0_rows: CudaFunction,
    pub vec_mat_q4_0_rows: CudaFunction,
    pub vec_mat_q6k_rows: CudaFunction,
    pub vec_mat_q5k_rows: CudaFunction,

    // bf16-resident weight matvec (single and batched, up to
    // `MATVEC_BF16_MAX_T` activation rows per weight read).
    pub matvec_bf16_rows: CudaFunction,

    // Qwen3.8-Flash-Next hyper-connection blocks.
    pub hc_mix_norm: CudaFunction,
    pub hc_mix_gate: CudaFunction,
    pub hc_mix_collapse: CudaFunction,
    pub hc_combine: CudaFunction,
}

impl CudaKernels {
    /// Compile and load all CUDA kernels
    pub fn new(ctx: Arc<CudaContext>) -> BackendResult<Self> {
        let include_paths = nvrtc_include_dirs(|k| std::env::var(k).ok());

        let opts = cudarc::nvrtc::CompileOptions {
            include_paths,
            ..Default::default()
        };

        let ptx = cudarc::nvrtc::compile_ptx_with_opts(KERNEL_SOURCE, opts).map_err(|e| {
            BackendError::InitializationFailed(format!("NVRTC compile failed: {}", e))
        })?;

        // Load the PTX into a module on the context.
        let module = ctx
            .load_module(ptx)
            .map_err(|e| BackendError::InitializationFailed(format!("PTX load failed: {}", e)))?;

        // Resolve a kernel function by name from the loaded module.
        let load = |name: &str| -> BackendResult<CudaFunction> {
            module.load_function(name).map_err(|e| {
                BackendError::InitializationFailed(format!("Kernel '{}' not found: {}", name, e))
            })
        };

        Ok(Self {
            add_f32: load("add_f32")?,
            mul_f32: load("mul_f32")?,
            scale_f32: load("scale_f32")?,
            silu_f32: load("silu_f32")?,
            gelu_f32: load("gelu_f32")?,
            rms_norm_fused: load("rms_norm_fused")?,
            gelu_inplace: load("gelu_inplace")?,
            softmax_max: load("softmax_max")?,
            softmax_exp_sum: load("softmax_exp_sum")?,
            softmax_div: load("softmax_div")?,
            softmax_fused: load("softmax_fused")?,
            vec_mat_f32: load("vec_mat_f32")?,
            rope_single_pos: load("rope_single_pos")?,
            vec_mat_q4k: load("vec_mat_q4k")?,
            vec_mat_q8_0: load("vec_mat_q8_0")?,
            vec_mat_q4_0: load("vec_mat_q4_0")?,
            vec_mat_q6k: load("vec_mat_q6k")?,
            vec_mat_q5k: load("vec_mat_q5k")?,
            vec_mat_qmxfp4: load("vec_mat_qmxfp4")?,
            v4_rope: load("v4_rope")?,
            v4_scores: load("v4_scores")?,
            v4_attn_weighted: load("v4_attn_weighted")?,
            v4_pool: load("v4_pool")?,
            v4_write_row: load("v4_write_row")?,
            v4_gather_rows: load("v4_gather_rows")?,
            v4_swiglu_clamp_mul: load("v4_swiglu_clamp_mul")?,
            attention_single_head: load("attention_single_head")?,
            attention_full: load("attention_full")?,
            qk_norm_per_head: load("qk_norm_per_head")?,
            partial_rope: load("partial_rope")?,
            rope_leading: load("rope_leading")?,
            attention_gate_sigmoid: load("attention_gate_sigmoid")?,
            split_q_gate: load("split_q_gate")?,
            f32_to_f16: load("f32_to_f16")?,
            f16_to_f32: load("f16_to_f32")?,
            vec_mat_f16: load("vec_mat_f16")?,
            add_f16: load("add_f16")?,
            silu_f16: load("silu_f16")?,
            mul_f16: load("mul_f16")?,
            rms_norm_f16: load("rms_norm_f16")?,
            flash_attention_cached: load("flash_attention_cached")?,
            flash_attention_rows: load("flash_attention_rows")?,
            turboquant_attention_2bit: load("turboquant_attention_2bit")?,
            rope_batch: load("rope_batch")?,
            update_kv_cache_batch: load("update_kv_cache_batch")?,
            batched_linear: load("batched_linear")?,
            update_kv_cache: load("update_kv_cache")?,
            attention_multihead: load("attention_multihead")?,
            scaled_add_f32: load("scaled_add_f32")?,
            deltanet_conv1d_silu: load("deltanet_conv1d_silu")?,
            deltanet_recurrent: load("deltanet_recurrent")?,
            deltanet_ba_pack: load("deltanet_ba_pack")?,
            mla_rope_write: load("mla_rope_write")?,
            mla_attn: load("mla_attn")?,
            dsa_rope: load("dsa_rope")?,
            dsa_scores: load("dsa_scores")?,
            dsa_rope_rows: load("dsa_rope_rows")?,
            dsa_scores_rows: load("dsa_scores_rows")?,
            mla_attn_sparse: load("mla_attn_sparse")?,
            mla_rope_write_rows: load("mla_rope_write_rows")?,
            mla_attn_rows: load("mla_attn_rows")?,
            mla_attn_sparse_rows: load("mla_attn_sparse_rows")?,
            scale_add_f32: load("scale_add_f32")?,
            mamba2_conv1d_silu: load("mamba2_conv1d_silu")?,
            mamba2_recurrent: load("mamba2_recurrent")?,
            mamba2_group_norm: load("mamba2_group_norm")?,
            add_f32_rows: load("add_f32_rows")?,
            add_bias_rows: load("add_bias_rows")?,
            mul_f32_rows: load("mul_f32_rows")?,
            silu_f32_rows: load("silu_f32_rows")?,
            rms_norm_fused_rows: load("rms_norm_fused_rows")?,
            layer_norm_fused_rows: load("layer_norm_fused_rows")?,
            vec_mat_f32_rows: load("vec_mat_f32_rows")?,
            matvec_bf16_rows: load("matvec_bf16_rows")?,
            vec_mat_q4k_rows: load("vec_mat_q4k_rows")?,
            vec_mat_q8_0_rows: load("vec_mat_q8_0_rows")?,
            vec_mat_q4_0_rows: load("vec_mat_q4_0_rows")?,
            vec_mat_q6k_rows: load("vec_mat_q6k_rows")?,
            vec_mat_q5k_rows: load("vec_mat_q5k_rows")?,
            hc_mix_norm: load("hc_mix_norm")?,
            hc_mix_gate: load("hc_mix_gate")?,
            hc_mix_collapse: load("hc_mix_collapse")?,
            hc_combine: load("hc_combine")?,
        })
    }
}

/// Whether `hc_matmul` has a row-batched GPU kernel for `dtype`.
///
/// Single source for the supported set the dispatch match below enumerates
/// (Q4K/Q6K/Q5K/Q4_0/Q8_0). The fused Qwen4Exp residency probe consults this
/// too, so a weight uploaded in a dtype `hc_matmul` cannot run is rejected at
/// init (engaging the degrade) rather than erroring on every forward token.
pub(crate) fn hc_matmul_supports_quant(dtype: DType) -> bool {
    matches!(
        dtype,
        DType::Q4K | DType::Q6K | DType::Q5K | DType::Q4_0 | DType::Q8_0
    )
}

/// Validate a quantized hyper-connection projection weight before its
/// `vec_mat_q*_rows` launch.
///
/// `vec_mat_q4k_rows`/`q5k`/`q6k` compute `num_blocks = k / 256` and
/// `vec_mat_q4_0_rows`/`q8_0_rows` `k / 32`, so a `k` that is not a multiple of
/// the dtype's block size silently truncates: the kernel reads fewer blocks
/// than the weight holds and produces a short dot product with no error. The
/// transposed byte length is checked too, which also catches an upload that
/// laid the tensor out for a different `k`/`n`.
///
/// `hc_matmul` is the only acceptor of [`HcWeight::Quant`]; rejecting the
/// malformed case at dispatch is cheaper to reason about than teaching every
/// kernel to clamp, and it cannot affect any other architecture because no
/// other caller passes a quantized `HcWeight`.
pub(crate) fn validate_hc_quant_weight(
    dtype: DType,
    k: usize,
    n: usize,
    byte_len: usize,
) -> BackendResult<()> {
    if !hc_matmul_supports_quant(dtype) {
        return Err(BackendError::OperationFailed(format!(
            "hc matmul: no GPU kernel for {dtype:?}"
        )));
    }
    let block_size = dtype.block_size();
    if block_size == 0 || !k.is_multiple_of(block_size) {
        return Err(BackendError::OperationFailed(format!(
            "hc matmul: quantized {dtype:?} weight needs k % block_size == 0 \
             (block_size {block_size}), got k={k}"
        )));
    }
    let expected = (k / block_size)
        .checked_mul(n)
        .and_then(|v| v.checked_mul(dtype.block_bytes()))
        .ok_or_else(|| {
            BackendError::OperationFailed("hc matmul: quantized weight size overflow".into())
        })?;
    if byte_len != expected {
        return Err(BackendError::OperationFailed(format!(
            "hc matmul: quantized {dtype:?} weight is {byte_len} bytes but \
             (k/block_size)*n*block_bytes = {expected} (k={k}, n={n}); the \
             weight was uploaded for a different geometry or truncated"
        )));
    }
    Ok(())
}

/// A projection weight on the device, resolved through the `hc_matmul` path.
///
/// Despite the name (historical: the hyper-connection mixer was the first
/// consumer) this is the weight type for **every** GDN, dense-attention and MoE
/// projection the fused Qwen4Exp engine runs — the shared `vec_mat_*_rows`
/// kernels are dtype-agnostic, so one type serves them all.
///
/// `F32` carries the GGUF column-major `[in, out]` layout `vec_mat_f32` reads.
/// `Quant` carries a quantized weight already in the transposed block layout
/// the `vec_mat_q*` kernels read, plus its dtype.
pub enum HcWeight<'a> {
    /// Dense F32 weight, GGUF column-major `[in_features, out_features]`.
    F32(CudaView<'a, f32>),
    /// Quantized weight (device bytes) and its block dtype.
    Quant(CudaView<'a, u8>, DType),
}

/// Zeroed device buffer (a 1-element placeholder for empty requests, which
/// cudarc refuses to allocate).
fn alloc_f32(stream: &Arc<CudaStream>, n: usize, what: &str) -> BackendResult<CudaSlice<f32>> {
    stream
        .alloc_zeros::<f32>(n.max(1))
        .map_err(|e| BackendError::AllocationFailed(format!("{what}: {e}")))
}

/// Persistent device scratch for the five intermediates [`CudaKernels::hc_mix`]
/// needs. The caller owns one and reuses it across calls — the fused engine
/// keeps a single arena for the whole forward — so the hyper-connection read
/// path performs no `cudaMalloc`/memset per call. Sized once for the largest
/// geometry that will be fed to it; a call whose buffers exceed the arena is
/// rejected instead of being allowed to overrun.
pub struct HcMixScratch {
    /// Token-major `[max_t, n_embd*hc]` grouped-norm output (the down
    /// projection's input).
    xn: CudaSlice<f32>,
    /// Token-major `[max_t, max_rank]` down projection.
    lo: CudaSlice<f32>,
    /// Token-major `[max_t, max_rank]` `silu(lo/hc)`.
    act: CudaSlice<f32>,
    /// Token-major `[max_t, n_embd*hc]` up projection.
    gate: CudaSlice<f32>,
    /// Token-major `[max_t, hc]` inject projection. Distinct from the
    /// column-major `inject_out` the collapse kernel writes.
    inj: CudaSlice<f32>,
}

impl HcMixScratch {
    /// Allocate the arena for `max_rank`-wide projections over `max_t` tokens,
    /// with `n_embd`/`hc` matching the model's residual geometry.
    pub fn new(
        stream: &Arc<CudaStream>,
        n_embd: usize,
        hc: usize,
        max_rank: usize,
        max_t: usize,
    ) -> BackendResult<Self> {
        let res_cap = n_embd
            .checked_mul(hc)
            .and_then(|v| v.checked_mul(max_t))
            .ok_or_else(|| BackendError::AllocationFailed("hc_mix scratch res overflow".into()))?;
        let rank_cap = max_rank
            .checked_mul(max_t)
            .ok_or_else(|| BackendError::AllocationFailed("hc_mix scratch rank overflow".into()))?;
        let inj_cap = hc
            .checked_mul(max_t)
            .ok_or_else(|| BackendError::AllocationFailed("hc_mix scratch inj overflow".into()))?;
        Ok(Self {
            xn: alloc_f32(stream, res_cap, "hc_mix scratch xn")?,
            lo: alloc_f32(stream, rank_cap, "hc_mix scratch lo")?,
            act: alloc_f32(stream, rank_cap, "hc_mix scratch act")?,
            gate: alloc_f32(stream, res_cap, "hc_mix scratch gate")?,
            inj: alloc_f32(stream, inj_cap, "hc_mix scratch inj")?,
        })
    }
}

impl CudaKernels {
    /// Run one projection `out = x @ W` on device, using the row-batched
    /// `vec_mat_*_rows` kernels so all `rows` tokens share one launch. `k`/`n`
    /// are the GGUF `[in, out]` dimensions. Used for every GDN,
    /// dense-attention and MoE projection the fused Qwen4Exp engine runs, not
    /// only the hyper-connection mixer.
    //
    // 8 args: kernels/stream/weight/x/out plus the three geometry scalars.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn hc_matmul(
        kernels: &CudaKernels,
        stream: &Arc<CudaStream>,
        weight: &HcWeight<'_>,
        x: &CudaView<'_, f32>,
        out: &mut CudaViewMut<'_, f32>,
        k: usize,
        n: usize,
        rows: usize,
    ) -> BackendResult<()> {
        if rows == 0 || n == 0 {
            return Ok(());
        }
        if k == 0 {
            return Err(BackendError::OperationFailed(
                "hc matmul: k must be nonzero".into(),
            ));
        }
        let config = LaunchConfig {
            grid_dim: (n.div_ceil(256) as u32, rows as u32, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        if let HcWeight::Quant(w, dtype) = weight {
            validate_hc_quant_weight(*dtype, k, n, w.len())?;
        }
        let result = match weight {
            HcWeight::F32(w) => {
                if w.len() != k * n {
                    return Err(BackendError::OperationFailed(format!(
                        "hc matmul: F32 weight len {} != k*n {}",
                        w.len(),
                        k * n
                    )));
                }
                crate::launch_kernel!(
                    stream,
                    kernels.vec_mat_f32_rows,
                    config,
                    x,
                    w,
                    out,
                    &(k as i32),
                    &(n as i32),
                    &(0i32),
                    &(0i32),
                    &(rows as i32)
                )
            }
            HcWeight::Quant(w, dtype) => match dtype {
                DType::Q4K => crate::launch_kernel!(
                    stream,
                    kernels.vec_mat_q4k_rows,
                    config,
                    w,
                    x,
                    out,
                    &(k as i32),
                    &(n as i32),
                    &(0i32),
                    &(0i32),
                    &(rows as i32)
                ),
                DType::Q6K => crate::launch_kernel!(
                    stream,
                    kernels.vec_mat_q6k_rows,
                    config,
                    w,
                    x,
                    out,
                    &(k as i32),
                    &(n as i32),
                    &(0i32),
                    &(0i32),
                    &(rows as i32)
                ),
                DType::Q5K => crate::launch_kernel!(
                    stream,
                    kernels.vec_mat_q5k_rows,
                    config,
                    w,
                    x,
                    out,
                    &(k as i32),
                    &(n as i32),
                    &(0i32),
                    &(0i32),
                    &(rows as i32)
                ),
                DType::Q4_0 => crate::launch_kernel!(
                    stream,
                    kernels.vec_mat_q4_0_rows,
                    config,
                    w,
                    x,
                    out,
                    &(k as i32),
                    &(n as i32),
                    &(0i32),
                    &(0i32),
                    &(rows as i32)
                ),
                DType::Q8_0 => crate::launch_kernel!(
                    stream,
                    kernels.vec_mat_q8_0_rows,
                    config,
                    w,
                    x,
                    out,
                    &(k as i32),
                    &(n as i32),
                    &(0i32),
                    &(0i32),
                    &(rows as i32)
                ),
                other => {
                    return Err(BackendError::OperationFailed(format!(
                        "hc matmul: no GPU kernel for {other:?}"
                    )));
                }
            },
        };
        result.map_err(|e| BackendError::OperationFailed(format!("hc matmul: {e}")))
    }

    /// Device twin of `HcBlock::mix_inner` (`crate::model::qwen4exp`).
    ///
    /// * `residual` — `[n_embd, hc, T]` row-major (token axis last): `(e*hc+c)*T+token`.
    /// * `gamma` — `[n_embd*hc]` at `c*n_embd + e` (GGUF column-major, NOT
    ///   `e*hc + c`).
    /// * `down`/`up`/`inject` — projections `[hc_dim, rank]`, `[rank, hc_dim]`,
    ///   `[hc_dim, hc]`; F32 layout is GGUF column-major.
    /// * `mixed` — out `[n_embd, T]` (`e*T+token`).
    /// * `inject_out` — out `[hc, T]` (`c*T+token`); all zeros when `inject`
    ///   is `None`, which makes [`Self::hc_combine`] a plain residual add.
    //
    // 15 parameters including `&self`: every device buffer is an independent
    // slice of the fused engine's arena, so grouping them into a struct would
    // only add a lifetime parameter without removing any coupling. The five
    // intermediate tensors are grouped in `HcMixScratch` so the hot path
    // allocates nothing.
    #[allow(clippy::too_many_arguments)]
    pub fn hc_mix(
        &self,
        stream: &Arc<CudaStream>,
        residual: &CudaView<'_, f32>,
        gamma: &CudaView<'_, f32>,
        down: &HcWeight<'_>,
        up: &HcWeight<'_>,
        inject: Option<&HcWeight<'_>>,
        mixed: &mut CudaViewMut<'_, f32>,
        inject_out: &mut CudaViewMut<'_, f32>,
        scratch: &mut HcMixScratch,
        n_embd: usize,
        hc: usize,
        rank: usize,
        t: usize,
        eps: f32,
    ) -> BackendResult<()> {
        if n_embd == 0 || hc == 0 || rank == 0 || t == 0 {
            return Err(BackendError::OperationFailed(
                "hc_mix: n_embd, hc, rank and t must all be nonzero".into(),
            ));
        }
        let hc_dim = n_embd.checked_mul(hc).ok_or_else(|| {
            BackendError::OperationFailed("hc_mix: n_embd * hc overflows usize".into())
        })?;
        let res_len = hc_dim.checked_mul(t).ok_or_else(|| {
            BackendError::OperationFailed("hc_mix: n_embd * hc * t overflows usize".into())
        })?;
        let rank_len = t.checked_mul(rank).ok_or_else(|| {
            BackendError::OperationFailed("hc_mix: t * rank overflows usize".into())
        })?;
        let inj_len = t.checked_mul(hc).ok_or_else(|| {
            BackendError::OperationFailed("hc_mix: t * hc overflows usize".into())
        })?;
        if residual.len() != res_len {
            return Err(BackendError::OperationFailed(format!(
                "hc_mix: residual len {} != n_embd*hc*t {res_len}",
                residual.len()
            )));
        }
        if gamma.len() != hc_dim {
            return Err(BackendError::OperationFailed(format!(
                "hc_mix: gamma len {} != n_embd*hc {hc_dim}",
                gamma.len()
            )));
        }
        if mixed.len() != n_embd * t {
            return Err(BackendError::OperationFailed(format!(
                "hc_mix: mixed len {} != n_embd*t {}",
                mixed.len(),
                n_embd * t
            )));
        }
        if inject_out.len() != inj_len {
            return Err(BackendError::OperationFailed(format!(
                "hc_mix: inject_out len {} != hc*t {inj_len}",
                inject_out.len()
            )));
        }

        if scratch.xn.len() < res_len
            || scratch.gate.len() < res_len
            || scratch.lo.len() < rank_len
            || scratch.act.len() < rank_len
            || scratch.inj.len() < inj_len
        {
            return Err(BackendError::OperationFailed(format!(
                "hc_mix: arena too small for n_embd*hc*t={res_len}, t*rank={rank_len}, t*hc={inj_len}"
            )));
        }

        // 1. grouped RMSNorm + gamma -> xn [t, hc_dim].
        let block = 1024usize.min(n_embd.next_power_of_two().max(1));
        let norm_cfg = LaunchConfig {
            grid_dim: (hc as u32, t as u32, 1),
            block_dim: (block as u32, 1, 1),
            shared_mem_bytes: (block * 4) as u32,
        };
        crate::launch_kernel!(
            stream,
            self.hc_mix_norm,
            norm_cfg,
            residual,
            gamma,
            &mut scratch.xn.slice_mut(..res_len),
            &(n_embd as i32),
            &(hc as i32),
            &(t as i32),
            &eps
        )
        .map_err(|e| BackendError::OperationFailed(format!("hc_mix norm: {e}")))?;

        // 2. down -> lo [t, rank].
        Self::hc_matmul(
            self,
            stream,
            down,
            &scratch.xn.slice(..),
            &mut scratch.lo.slice_mut(..rank_len),
            hc_dim,
            rank,
            t,
        )?;

        // 3. silu(lo / hc) -> act [t, rank].
        let inv_hc = 1.0f32 / hc as f32;
        crate::launch_kernel!(
            stream,
            self.hc_mix_gate,
            launch_config_1d(rank_len, 256),
            &scratch.lo.slice(..rank_len),
            &mut scratch.act.slice_mut(..rank_len),
            &inv_hc,
            &(rank_len as i32)
        )
        .map_err(|e| BackendError::OperationFailed(format!("hc_mix gate: {e}")))?;

        // 4. up -> gate [t, hc_dim].
        Self::hc_matmul(
            self,
            stream,
            up,
            &scratch.act.slice(..),
            &mut scratch.gate.slice_mut(..res_len),
            rank,
            hc_dim,
            t,
        )?;

        // 5. inject -> inj [t, hc] (skipped when the block has no projection).
        if let Some(w) = inject {
            Self::hc_matmul(
                self,
                stream,
                w,
                &scratch.xn.slice(..),
                &mut scratch.inj.slice_mut(..inj_len),
                hc_dim,
                hc,
                t,
            )?;
        }

        // 6. sigmoid mean collapse + inject scatter.
        let collapse_cfg = LaunchConfig {
            grid_dim: ((n_embd + hc).div_ceil(256) as u32, t as u32, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        crate::launch_kernel!(
            stream,
            self.hc_mix_collapse,
            collapse_cfg,
            &scratch.xn.slice(..),
            &scratch.gate.slice(..),
            &scratch.inj.slice(..),
            mixed,
            inject_out,
            &(n_embd as i32),
            &(hc as i32),
            &(t as i32),
            &(if inject.is_some() { 1i32 } else { 0i32 })
        )
        .map_err(|e| BackendError::OperationFailed(format!("hc_mix collapse: {e}")))?;

        Ok(())
    }

    /// Device twin of [`crate::model::qwen4exp::hc_combine`]:
    /// `out[(e*hc+c)*T+token] = residual[..] + block_out[e*T+token] *
    /// 2*sigmoid(inject[c*T+token] / hc)`.
    //
    // 9 parameters including `&self`: residual/block/inject/out are disjoint
    // slices, plus stream and the geometry scalars.
    #[allow(clippy::too_many_arguments)]
    pub fn hc_combine(
        &self,
        stream: &Arc<CudaStream>,
        residual: &CudaView<'_, f32>,
        block_out: &CudaView<'_, f32>,
        inject: &CudaView<'_, f32>,
        out: &mut CudaViewMut<'_, f32>,
        n_embd: usize,
        hc: usize,
        t: usize,
    ) -> BackendResult<()> {
        if n_embd == 0 || hc == 0 || t == 0 {
            return Err(BackendError::OperationFailed(
                "hc_combine: n_embd, hc and t must all be nonzero".into(),
            ));
        }
        let total = n_embd
            .checked_mul(hc)
            .and_then(|v| v.checked_mul(t))
            .ok_or_else(|| {
                BackendError::OperationFailed("hc_combine: n_embd*hc*t overflows usize".into())
            })?;
        if residual.len() != total || out.len() != total {
            return Err(BackendError::OperationFailed(format!(
                "hc_combine: residual/out len {}/{} != n_embd*hc*t {total}",
                residual.len(),
                out.len()
            )));
        }
        if block_out.len() != n_embd * t {
            return Err(BackendError::OperationFailed(format!(
                "hc_combine: block_out len {} != n_embd*t {}",
                block_out.len(),
                n_embd * t
            )));
        }
        if inject.len() != hc * t {
            return Err(BackendError::OperationFailed(format!(
                "hc_combine: inject len {} != hc*t {}",
                inject.len(),
                hc * t
            )));
        }
        crate::launch_kernel!(
            stream,
            self.hc_combine,
            launch_config_1d(total, 256),
            residual,
            block_out,
            inject,
            out,
            &(n_embd as i32),
            &(hc as i32),
            &(t as i32)
        )
        .map_err(|e| BackendError::OperationFailed(format!("hc_combine: {e}")))?;
        Ok(())
    }

    /// Device twin of the convolution step of `DeltaNetLayer::forward`
    /// (`crate::model::deltanet`): depthwise causal 1-D conv + SiLU over the
    /// QKV block, updating the ring-buffer state in place.
    ///
    /// * `conv_state` — `[(kernel_size-1), channels]` ring buffer (modified).
    /// * `qkv_in` — `[channels]` current input.
    /// * `conv_w` — `[channels * kernel_size]`, `w[ch*ks + ki]` layout.
    /// * `conv_out` — `[channels]` = `silu(conv(state, qkv))`.
    // 8 args: each is a distinct device slice of the caller's arena; grouping
    // them into a struct would only add a lifetime without removing coupling.
    #[allow(clippy::too_many_arguments)]
    pub fn deltanet_conv1d_silu(
        &self,
        stream: &Arc<CudaStream>,
        conv_state: &mut CudaViewMut<'_, f32>,
        qkv_in: &CudaView<'_, f32>,
        conv_w: &CudaView<'_, f32>,
        conv_out: &mut CudaViewMut<'_, f32>,
        channels: usize,
        kernel_size: usize,
    ) -> BackendResult<()> {
        // `kernel_size < 2` makes the ring buffer empty and the kernel's
        // `(buf_len - 1) * channels` state index negative; reject it here.
        if channels == 0 || kernel_size < 2 {
            return Err(BackendError::OperationFailed(
                "deltanet_conv1d_silu: channels must be nonzero and kernel_size >= 2".into(),
            ));
        }
        let state_len = (kernel_size - 1) * channels;
        if conv_state.len() < state_len
            || qkv_in.len() < channels
            || conv_out.len() < channels
            || conv_w.len() < channels * kernel_size
        {
            return Err(BackendError::OperationFailed(format!(
                "deltanet_conv1d_silu: short buffer (state {}, in {}, out {}, w {}; need {} / {} / {} / {})",
                conv_state.len(),
                qkv_in.len(),
                conv_out.len(),
                conv_w.len(),
                state_len,
                channels,
                channels,
                channels * kernel_size
            )));
        }
        crate::launch_kernel!(
            stream,
            self.deltanet_conv1d_silu,
            launch_config_1d(channels, 256),
            conv_state,
            qkv_in,
            conv_w,
            conv_out,
            &(channels as i32),
            &(kernel_size as i32)
        )
        .map_err(|e| BackendError::OperationFailed(format!("deltanet_conv1d_silu: {e}")))?;
        Ok(())
    }

    /// Device twin of the delta-rule recurrence + gated RMS norm
    /// (`DeltaNetLayer::forward` steps 6-9).
    ///
    /// `norm_eps` is the output gated RMS epsilon (`ssm_norm.eps`); `l2_eps` is
    /// the per-head Q/K L2 epsilon. `gate_activation` selects the output gate:
    /// `Silu` is the Qwen3Next/Qwen3.5 behaviour, `Sigmoid` is Qwen4Exp. The
    /// `ba_raw` buffer must use the group-interleaved beta/alpha layout the
    /// kernel expects (`[kh][beta_r..][alpha_r..]`), as `gpu_only.rs` builds.
    /// `config` is `[num_v_heads, num_k_heads, head_v_dim, head_k_dim, kv_ratio,
    /// d_inner, qkv_dim]` on the device; `num_v_heads` is passed separately
    /// only to size the launch grid (one block per value head, its threads
    /// splitting the head's state rows).
    #[allow(clippy::too_many_arguments)]
    pub fn deltanet_recurrent(
        &self,
        stream: &Arc<CudaStream>,
        ssm_state: &mut CudaViewMut<'_, f32>,
        conv_out: &CudaView<'_, f32>,
        gate_z: &CudaView<'_, f32>,
        ba_raw: &CudaView<'_, f32>,
        ssm_a: &CudaView<'_, f32>,
        dt_bias: &CudaView<'_, f32>,
        norm_w: &CudaView<'_, f32>,
        output: &mut CudaViewMut<'_, f32>,
        config: &CudaView<'_, i32>,
        num_v_heads: usize,
        norm_eps: f32,
        l2_eps: f32,
        gate_activation: DeltaNetGateActivation,
    ) -> BackendResult<()> {
        if num_v_heads == 0 {
            return Err(BackendError::OperationFailed(
                "deltanet_recurrent: num_v_heads must be nonzero".into(),
            ));
        }
        if config.len() < 7 {
            return Err(BackendError::OperationFailed(format!(
                "deltanet_recurrent: config len {} < 7",
                config.len()
            )));
        }
        if ssm_state.is_empty() || output.is_empty() {
            return Err(BackendError::OperationFailed(
                "deltanet_recurrent: ssm_state/output must be non-empty".into(),
            ));
        }
        let gate = match gate_activation {
            DeltaNetGateActivation::Silu => 0i32,
            DeltaNetGateActivation::Sigmoid => 1i32,
        };
        crate::launch_kernel!(
            stream,
            self.deltanet_recurrent,
            LaunchConfig {
                grid_dim: (num_v_heads as u32, 1, 1),
                block_dim: (DELTANET_RECURRENT_THREADS, 1, 1),
                shared_mem_bytes: 0,
            },
            ssm_state,
            conv_out,
            gate_z,
            ba_raw,
            ssm_a,
            dt_bias,
            norm_w,
            output,
            config,
            &norm_eps,
            &l2_eps,
            &gate
        )
        .map_err(|e| BackendError::OperationFailed(format!("deltanet_recurrent: {e}")))?;
        Ok(())
    }

    /// Pack beta/alpha into the group-interleaved layout
    /// [`Self::deltanet_recurrent`] reads (`[kh][beta_r..][alpha_r..]`) on
    /// device. `beta`/`alpha` are `[num_v_heads]`; `ba` is
    /// `[num_k_heads * 2 * kv_ratio]`. This replaces the host re-interleave
    /// (and its two synchronous transfers per GDN layer per token) for the
    /// separate- and combined-projection cases alike.
    // 8 args: kernels/stream plus the two in-views, the out-view and the three
    // geometry scalars; a struct would only move the argument list.
    #[allow(clippy::too_many_arguments)]
    pub fn deltanet_ba_pack(
        &self,
        stream: &Arc<CudaStream>,
        beta: &CudaView<'_, f32>,
        alpha: &CudaView<'_, f32>,
        ba: &mut CudaViewMut<'_, f32>,
        num_k_heads: usize,
        num_v_heads: usize,
        kv_ratio: usize,
    ) -> BackendResult<()> {
        self.deltanet_ba_pack_rows(
            stream,
            beta,
            alpha,
            ba,
            num_k_heads,
            num_v_heads,
            kv_ratio,
            1,
        )
    }

    /// [`Self::deltanet_ba_pack`] over `rows` consecutive tokens in one
    /// launch: `beta`/`alpha` are `[rows, num_v_heads]` and `ba` is
    /// `[rows, num_k_heads * 2 * kv_ratio]`.
    #[allow(clippy::too_many_arguments)]
    pub fn deltanet_ba_pack_rows(
        &self,
        stream: &Arc<CudaStream>,
        beta: &CudaView<'_, f32>,
        alpha: &CudaView<'_, f32>,
        ba: &mut CudaViewMut<'_, f32>,
        num_k_heads: usize,
        num_v_heads: usize,
        kv_ratio: usize,
        rows: usize,
    ) -> BackendResult<()> {
        if num_k_heads == 0 || num_v_heads == 0 || kv_ratio == 0 || rows == 0 {
            return Err(BackendError::OperationFailed(
                "deltanet_ba_pack: num_k_heads, num_v_heads, kv_ratio and rows must be nonzero"
                    .into(),
            ));
        }
        let overflow =
            || BackendError::OperationFailed("deltanet_ba_pack: geometry overflows usize".into());
        let in_need = rows.checked_mul(num_v_heads).ok_or_else(overflow)?;
        let ba_need = num_k_heads
            .checked_mul(2 * kv_ratio)
            .and_then(|l| l.checked_mul(rows))
            .ok_or_else(overflow)?;
        if beta.len() < in_need || alpha.len() < in_need || ba.len() < ba_need {
            return Err(BackendError::OperationFailed(format!(
                "deltanet_ba_pack: short buffer (beta {}, alpha {}, ba {}; need {} / {} / {})",
                beta.len(),
                alpha.len(),
                ba.len(),
                in_need,
                in_need,
                ba_need
            )));
        }
        let rows_u32 = u32::try_from(rows)
            .ok()
            .filter(|&r| r <= 65_535)
            .ok_or_else(|| {
                BackendError::OperationFailed(format!(
                    "deltanet_ba_pack: {rows} rows exceeds the grid's y limit (65535)"
                ))
            })?;
        let block = kv_ratio.clamp(1, 256) as u32;
        crate::launch_kernel!(
            stream,
            self.deltanet_ba_pack,
            LaunchConfig {
                grid_dim: (num_k_heads as u32, rows_u32, 1),
                block_dim: (block, 1, 1),
                shared_mem_bytes: 0,
            },
            beta,
            alpha,
            ba,
            &(num_k_heads as i32),
            &(num_v_heads as i32),
            &(kv_ratio as i32)
        )
        .map_err(|e| BackendError::OperationFailed(format!("deltanet_ba_pack: {e}")))?;
        Ok(())
    }

    /// Causal attention for `n_rows` query rows at consecutive positions:
    /// row `r` attends cache positions `0..first_kv_len + r` (its own K/V
    /// already written). `q` is `[n_rows, num_heads * head_dim]` and `out`
    /// `[n_rows, num_heads * v_dim]`; the K cache is `[num_kv_heads,
    /// max_seq_len, head_dim]` and the V cache `[num_kv_heads, max_seq_len,
    /// v_dim]` (a key width different from the value width is served). One
    /// block per (head, row).
    #[allow(clippy::too_many_arguments)]
    pub fn flash_attention_rows(
        &self,
        stream: &Arc<CudaStream>,
        q: &CudaView<'_, f32>,
        k_cache: &CudaView<'_, f32>,
        v_cache: &CudaView<'_, f32>,
        out: &mut CudaViewMut<'_, f32>,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        v_dim: usize,
        max_seq_len: usize,
        first_kv_len: usize,
        n_rows: usize,
        scale: f32,
    ) -> BackendResult<()> {
        if head_dim == 0
            || head_dim > FLASH_ROWS_MAX_HEAD_DIM
            || v_dim == 0
            || v_dim > FLASH_ROWS_MAX_HEAD_DIM
            || num_kv_heads == 0
            || !num_heads.is_multiple_of(num_kv_heads)
            || first_kv_len == 0
            || n_rows == 0
            // grid (heads, rows): CUDA caps grid y at 65535, grid x at 2^31-1.
            || n_rows > 65_535
            || num_heads > i32::MAX as usize
            || first_kv_len + n_rows - 1 > max_seq_len
        {
            return Err(BackendError::OperationFailed(format!(
                "flash_attention_rows: bad geometry (heads {num_heads}, kv heads {num_kv_heads}, \
                 head_dim {head_dim} / v_dim {v_dim} (max {FLASH_ROWS_MAX_HEAD_DIM}), \
                 first kv_len {first_kv_len}, rows {n_rows}, max_seq_len {max_seq_len})"
            )));
        }
        let q_len = n_rows * num_heads * head_dim;
        let out_len = n_rows * num_heads * v_dim;
        let k_len = num_kv_heads * max_seq_len * head_dim;
        let v_len = num_kv_heads * max_seq_len * v_dim;
        if q.len() < q_len || out.len() < out_len || k_cache.len() < k_len || v_cache.len() < v_len
        {
            return Err(BackendError::OperationFailed(format!(
                "flash_attention_rows: short buffer (q {}, out {}, k {}, v {}; need {} / {} / {} / {})",
                q.len(),
                out.len(),
                k_cache.len(),
                v_cache.len(),
                q_len,
                out_len,
                k_len,
                v_len
            )));
        }
        let shared = FLASH_ROWS_WARPS * (v_dim + 2) * std::mem::size_of::<f32>();
        crate::launch_kernel!(
            stream,
            self.flash_attention_rows,
            LaunchConfig {
                grid_dim: (num_heads as u32, n_rows as u32, 1),
                block_dim: ((32 * FLASH_ROWS_WARPS) as u32, 1, 1),
                shared_mem_bytes: shared as u32,
            },
            q,
            k_cache,
            v_cache,
            out,
            &(num_heads as i32),
            &(num_kv_heads as i32),
            &(head_dim as i32),
            &(v_dim as i32),
            &(max_seq_len as i32),
            &(first_kv_len as i32),
            &scale
        )
        .map_err(|e| BackendError::OperationFailed(format!("flash_attention_rows: {e}")))?;
        Ok(())
    }

    /// `y[o] = sum_i W[o, i] * x[i]` for a bf16-resident weight.
    ///
    /// `w` holds the HF `[out, inp]` row-major bf16 bits (the bytes an
    /// internal `[inp, out]` linear weight tensor carries); `x` is `[inp]`
    /// f32 and `y` receives `[out]` f32.
    pub fn matvec_bf16(
        &self,
        stream: &Arc<CudaStream>,
        w: &CudaSlice<u16>,
        x: &CudaSlice<f32>,
        y: &mut CudaSlice<f32>,
        out: usize,
        inp: usize,
    ) -> BackendResult<()> {
        self.matvec_bf16_rows(stream, w, x, y, out, inp, 0, 0, 1)
    }

    /// Batched [`Self::matvec_bf16`]: `x` is `[t, inp]`, `y` is `[t, out]`,
    /// and each weight row is read from memory once for all `t` rows
    /// (`1 <= t <=` [`MATVEC_BF16_MAX_T`]).
    #[allow(clippy::too_many_arguments)]
    pub fn matvec_bf16_batched(
        &self,
        stream: &Arc<CudaStream>,
        w: &CudaSlice<u16>,
        x: &CudaSlice<f32>,
        y: &mut CudaSlice<f32>,
        out: usize,
        inp: usize,
        t: usize,
    ) -> BackendResult<()> {
        self.matvec_bf16_rows(stream, w, x, y, out, inp, 0, 0, t)
    }

    /// Row-offset form of [`Self::matvec_bf16_batched`]: reads activation
    /// rows `x_row_offset..x_row_offset + t` of a `[_, inp]` buffer and
    /// writes rows `y_row_offset..y_row_offset + t` of a `[_, out]` buffer,
    /// matching the `vec_mat_*_rows` contract `linear_gpu_rows` dispatches.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn matvec_bf16_rows(
        &self,
        stream: &Arc<CudaStream>,
        w: &CudaSlice<u16>,
        x: &CudaSlice<f32>,
        y: &mut CudaSlice<f32>,
        out: usize,
        inp: usize,
        x_row_offset: usize,
        y_row_offset: usize,
        t: usize,
    ) -> BackendResult<()> {
        if t == 0 || t > MATVEC_BF16_MAX_T {
            return Err(BackendError::OperationFailed(format!(
                "matvec_bf16: t must be in 1..={MATVEC_BF16_MAX_T}, got {t}"
            )));
        }
        if out == 0 || inp == 0 {
            return Err(BackendError::OperationFailed(format!(
                "matvec_bf16: out and inp must be nonzero (out={out}, inp={inp})"
            )));
        }
        let overflow =
            || BackendError::OperationFailed("matvec_bf16: geometry overflows usize".into());
        let w_need = out.checked_mul(inp).ok_or_else(overflow)?;
        let x_need = x_row_offset
            .checked_add(t)
            .and_then(|rows| rows.checked_mul(inp))
            .ok_or_else(overflow)?;
        let y_need = y_row_offset
            .checked_add(t)
            .and_then(|rows| rows.checked_mul(out))
            .ok_or_else(overflow)?;
        if w.len() < w_need || x.len() < x_need || y.len() < y_need {
            return Err(BackendError::OperationFailed(format!(
                "matvec_bf16: short buffer (w {}, x {}, y {}; need {w_need} / {x_need} / {y_need})",
                w.len(),
                x.len(),
                y.len()
            )));
        }
        let fits = |v: usize| i32::try_from(v).is_ok();
        if !(fits(out) && fits(inp) && fits(x_row_offset) && fits(y_row_offset)) {
            return Err(BackendError::OperationFailed(format!(
                "matvec_bf16: dimension exceeds i32 (out={out}, inp={inp})"
            )));
        }
        // Eight warps (eight output rows) per 256-thread block.
        const ROWS_PER_BLOCK: usize = 8;
        crate::launch_kernel!(
            stream,
            self.matvec_bf16_rows,
            LaunchConfig {
                grid_dim: (out.div_ceil(ROWS_PER_BLOCK) as u32, 1, 1),
                block_dim: ((ROWS_PER_BLOCK * 32) as u32, 1, 1),
                shared_mem_bytes: 0,
            },
            w,
            x,
            y,
            &(out as i32),
            &(inp as i32),
            &(x_row_offset as i32),
            &(y_row_offset as i32),
            &(t as i32)
        )
        .map_err(|e| BackendError::OperationFailed(format!("matvec_bf16: {e}")))?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::Tensor;

    /// Open the default CUDA device, or skip (returning `None`) when none is
    /// present. `LLAMA_RS_REQUIRE_CUDA=1` turns the skip into a hard failure
    /// so a host that is supposed to have a GPU cannot go vacuously green.
    fn cuda_or_skip(what: &str) -> Option<(Arc<CudaContext>, Arc<CudaStream>, CudaKernels)> {
        match CudaContext::new(0) {
            Ok(ctx) => {
                let stream = ctx.new_stream().expect("cuda stream");
                let kernels = CudaKernels::new(Arc::clone(&ctx)).expect("cuda kernels");
                Some((ctx, stream, kernels))
            }
            Err(e) => {
                if std::env::var("LLAMA_RS_REQUIRE_CUDA").ok().as_deref() == Some("1") {
                    panic!("LLAMA_RS_REQUIRE_CUDA=1 but no CUDA device for {what}: {e}");
                }
                eprintln!("skipping {what} (no CUDA device): {e}");
                None
            }
        }
    }

    fn htod(stream: &Arc<CudaStream>, v: &[f32]) -> CudaSlice<f32> {
        stream.clone_htod(v).expect("htod")
    }

    fn dtoh(stream: &Arc<CudaStream>, v: &CudaView<'_, f32>) -> Vec<f32> {
        stream.clone_dtoh(v).expect("dtoh")
    }

    fn alloc(stream: &Arc<CudaStream>, n: usize) -> CudaSlice<f32> {
        stream.alloc_zeros::<f32>(n.max(1)).expect("alloc")
    }

    /// Deterministic pseudo-random fill in [-1, 1].
    fn rnd(n: usize, seed: u64) -> Vec<f32> {
        let mut x = seed
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            .wrapping_add(0xD1B5_4A32_D192_ED03);
        (0..n)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                ((x % 2001) as f32) / 1000.0 - 1.0
            })
            .collect()
    }

    fn max_diff(a: &[f32], b: &[f32]) -> f32 {
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    }

    /// Host reference transcribing `deltanet_recurrent` element-for-element,
    /// including the group-interleaved `ba_raw` layout and both output-gate
    /// activations. Returns the output; `ssm_state` is mutated in place.
    #[allow(clippy::too_many_arguments)]
    fn host_deltanet_recurrent(
        ssm_state: &mut [f32],
        conv_out: &[f32],
        gate_z: &[f32],
        ba_raw: &[f32],
        ssm_a: &[f32],
        dt_bias: &[f32],
        norm_w: &[f32],
        num_v_heads: usize,
        num_k_heads: usize,
        head_v_dim: usize,
        head_k_dim: usize,
        kv_ratio: usize,
        norm_eps: f32,
        l2_eps: f32,
        sigmoid_gate: bool,
    ) -> Vec<f32> {
        let mut output = vec![0.0f32; num_v_heads * head_v_dim];
        let q_dim = num_k_heads * head_k_dim;
        for vh in 0..num_v_heads {
            let ba_kh = vh / kv_ratio;
            let ba_r = vh % kv_ratio;
            let group_offset = ba_kh * 2 * kv_ratio;
            let beta_raw = ba_raw[group_offset + ba_r];
            let alpha_raw = ba_raw[group_offset + kv_ratio + ba_r];
            let beta = 1.0 / (1.0 + (-beta_raw).exp());
            let gate_val = alpha_raw + dt_bias[vh];
            let mut gate = if gate_val > 20.0 {
                gate_val
            } else {
                (1.0 + gate_val.exp()).ln()
            };
            gate *= ssm_a[vh];

            // Reference `repeat_interleave`: v-head `vh` reads k-head
            // `vh / kv_ratio` (not a modulo tiling).
            let qk_head = vh / kv_ratio;
            let q_offset = qk_head * head_k_dim;
            let k_offset = q_dim + qk_head * head_k_dim;
            let v_offset = q_dim + q_dim + vh * head_v_dim;

            let q_norm_sq: f32 = (0..head_k_dim)
                .map(|i| conv_out[q_offset + i] * conv_out[q_offset + i])
                .sum();
            let q_inv_norm = 1.0 / (q_norm_sq + l2_eps).sqrt();
            let q_scale = 1.0 / (head_k_dim as f32).sqrt();
            let k_norm_sq: f32 = (0..head_k_dim)
                .map(|i| conv_out[k_offset + i] * conv_out[k_offset + i])
                .sum();
            let k_inv_norm = 1.0 / (k_norm_sq + l2_eps).sqrt();

            let s_off = vh * head_v_dim * head_k_dim;
            let s = &mut ssm_state[s_off..s_off + head_v_dim * head_k_dim];
            let decay = gate.exp().min(1e10);
            for x in s.iter_mut() {
                *x *= decay;
            }
            for vi in 0..head_v_dim {
                let mut dot = 0.0f32;
                for ki in 0..head_k_dim {
                    dot += s[vi * head_k_dim + ki] * conv_out[k_offset + ki] * k_inv_norm;
                }
                let delta = (conv_out[v_offset + vi] - dot) * beta;
                for ki in 0..head_k_dim {
                    s[vi * head_k_dim + ki] += delta * conv_out[k_offset + ki] * k_inv_norm;
                }
            }
            let o_offset = vh * head_v_dim;
            for vi in 0..head_v_dim {
                let mut dot = 0.0f32;
                for ki in 0..head_k_dim {
                    dot += s[vi * head_k_dim + ki] * conv_out[q_offset + ki] * q_inv_norm * q_scale;
                }
                output[o_offset + vi] = dot;
            }
            let ss: f32 = output[o_offset..o_offset + head_v_dim]
                .iter()
                .map(|x| x * x)
                .sum();
            let rms_inv = 1.0 / (ss / head_v_dim as f32 + norm_eps).sqrt();
            for d in 0..head_v_dim {
                let normed = output[o_offset + d] * rms_inv * norm_w[d % head_v_dim];
                let z = gate_z[o_offset + d];
                let act = if sigmoid_gate {
                    1.0 / (1.0 + (-z).exp())
                } else {
                    z / (1.0 + (-z).exp())
                };
                output[o_offset + d] = normed * act;
            }
        }
        output
    }

    /// Device `deltanet_recurrent` against the host reference for both gate
    /// activations (silu and sigmoid) and a non-default eps pair, with a
    /// non-trivial head geometry (4 v-heads : 2 k-heads, so `kv_ratio != 1`
    /// exercises the `repeat_interleave` head grouping and the grouped ba
    /// layout).
    ///
    /// The same test doubles as the regression proof for the pre-existing
    /// callers: their `(Silu, l2_eps = 1e-6)` arm is compared to a host
    /// reference that hardcodes the historical silu/1e-6 algorithm, and the
    /// sigmoid / non-default-eps arms are asserted to *differ*, so a kernel
    /// that ignored the new arguments could not pass vacuously.
    #[test]
    fn device_deltanet_recurrent_matches_host_for_both_gates() {
        let Some((_ctx, stream, kernels)) = cuda_or_skip("deltanet_recurrent parity") else {
            return;
        };
        use crate::model::deltanet::DeltaNetGateActivation;

        let (num_v_heads, num_k_heads) = (4usize, 2usize);
        let (head_v_dim, head_k_dim) = (3usize, 5usize);
        let kv_ratio = num_v_heads / num_k_heads;
        let qkv_dim = 2 * num_k_heads * head_k_dim + num_v_heads * head_v_dim;
        let d_inner = num_v_heads * head_v_dim;
        let ba_len = num_k_heads * 2 * kv_ratio;
        let state_len = num_v_heads * head_v_dim * head_k_dim;

        let conv_out = rnd(qkv_dim, 21);
        let gate_z = rnd(d_inner, 22);
        let ba_raw = rnd(ba_len, 23);
        // Negative ssm_a makes the decay gate strictly decaying, so the state
        // scale drifts instead of staying at 1.
        let ssm_a: Vec<f32> = rnd(num_v_heads, 24)
            .iter()
            .map(|x| -0.5 - x.abs())
            .collect();
        let dt_bias = rnd(num_v_heads, 25);
        let norm_w = rnd(head_k_dim.max(head_v_dim), 26);
        let ssm0 = rnd(state_len, 27);

        let config = vec![
            num_v_heads as i32,
            num_k_heads as i32,
            head_v_dim as i32,
            head_k_dim as i32,
            kv_ratio as i32,
            d_inner as i32,
            qkv_dim as i32,
        ];
        let d_config = stream.clone_htod(&config).expect("config htod");
        let d_conv = htod(&stream, &conv_out);
        let d_gate = htod(&stream, &gate_z);
        let d_ba = htod(&stream, &ba_raw);
        let d_a = htod(&stream, &ssm_a);
        let d_dt = htod(&stream, &dt_bias);
        let d_norm = htod(&stream, &norm_w);

        let combos = [
            (DeltaNetGateActivation::Silu, false, 1e-6f32, 1e-6f32),
            (DeltaNetGateActivation::Sigmoid, true, 1e-6f32, 1e-6f32),
            (DeltaNetGateActivation::Silu, false, 1e-5f32, 1e-4f32),
            (DeltaNetGateActivation::Sigmoid, true, 1e-5f32, 1e-4f32),
        ];
        // (label, output) for the sensitivity checks at the end.
        let mut seen: Vec<(&str, Vec<f32>)> = Vec::new();

        for (idx, &(act, sig, norm_eps, l2_eps)) in combos.iter().enumerate() {
            let mut host_state = ssm0.clone();
            let expected = host_deltanet_recurrent(
                &mut host_state,
                &conv_out,
                &gate_z,
                &ba_raw,
                &ssm_a,
                &dt_bias,
                &norm_w,
                num_v_heads,
                num_k_heads,
                head_v_dim,
                head_k_dim,
                kv_ratio,
                norm_eps,
                l2_eps,
                sig,
            );

            let mut d_state = htod(&stream, &ssm0);
            let mut d_out = alloc(&stream, d_inner);
            kernels
                .deltanet_recurrent(
                    &stream,
                    &mut d_state.slice_mut(..),
                    &d_conv.slice(..),
                    &d_gate.slice(..),
                    &d_ba.slice(..),
                    &d_a.slice(..),
                    &d_dt.slice(..),
                    &d_norm.slice(..),
                    &mut d_out.slice_mut(..),
                    &d_config.slice(..),
                    num_v_heads,
                    norm_eps,
                    l2_eps,
                    act,
                )
                .expect("device deltanet_recurrent");

            let got_out = dtoh(&stream, &d_out.slice(..));
            let got_state = dtoh(&stream, &d_state.slice(..));
            assert!(
                got_out.iter().all(|v| v.is_finite()),
                "device output must be finite ({act:?}, l2_eps={l2_eps})"
            );
            let d_out_max = max_diff(&got_out, &expected);
            let d_state_max = max_diff(&got_state, &host_state);
            assert!(
                d_out_max < 1e-5,
                "deltanet_recurrent output mismatch for {act:?} norm_eps={norm_eps}                  l2_eps={l2_eps}: max diff {d_out_max}"
            );
            assert!(
                d_state_max < 1e-5,
                "deltanet_recurrent state mismatch for {act:?} norm_eps={norm_eps}                  l2_eps={l2_eps}: max diff {d_state_max}"
            );
            let label = match (idx, act) {
                (0, _) => "silu/1e-6",
                (1, _) => "sigmoid/1e-6",
                (2, _) => "silu/1e-4",
                _ => "sigmoid/1e-4",
            };
            seen.push((label, got_out));
        }

        // Sensitivity: the kernel must actually honour both new arguments, or
        // the "existing callers unchanged" claim above would be vacuous.
        let by = |want: &str| {
            seen.iter()
                .find(|(l, _)| *l == want)
                .map(|(_, v)| v.clone())
                .expect("combo present")
        };
        assert!(
            max_diff(&by("silu/1e-6"), &by("sigmoid/1e-6")) > 1e-4,
            "gate activation has no effect: silu and sigmoid agree"
        );
        assert!(
            max_diff(&by("silu/1e-6"), &by("silu/1e-4")) > 1e-4,
            "l2_eps has no effect: 1e-6 and 1e-4 agree"
        );
    }

    /// The block-parallel recurrence (threads over value rows) against the
    /// host reference with a value head wider than one block, so the row
    /// stride loop runs more than once.
    #[test]
    fn device_deltanet_recurrent_wide_head_matches_host() {
        let Some((_ctx, stream, kernels)) = cuda_or_skip("deltanet_recurrent wide head") else {
            return;
        };
        use crate::model::deltanet::DeltaNetGateActivation;

        let (num_v_heads, num_k_heads) = (4usize, 2usize);
        let (head_v_dim, head_k_dim) = (300usize, 16usize);
        let kv_ratio = num_v_heads / num_k_heads;
        let qkv_dim = 2 * num_k_heads * head_k_dim + num_v_heads * head_v_dim;
        let d_inner = num_v_heads * head_v_dim;
        let ba_len = num_k_heads * 2 * kv_ratio;
        let state_len = num_v_heads * head_v_dim * head_k_dim;
        let conv_out = rnd(qkv_dim, 31);
        let gate_z = rnd(d_inner, 32);
        let ba_raw = rnd(ba_len, 33);
        let ssm_a: Vec<f32> = rnd(num_v_heads, 34)
            .iter()
            .map(|x| -0.5 - x.abs())
            .collect();
        let dt_bias = rnd(num_v_heads, 35);
        let norm_w = rnd(head_v_dim, 36);
        let ssm0 = rnd(state_len, 37);
        let config = vec![
            num_v_heads as i32,
            num_k_heads as i32,
            head_v_dim as i32,
            head_k_dim as i32,
            kv_ratio as i32,
            d_inner as i32,
            qkv_dim as i32,
        ];
        let mut host_state = ssm0.clone();
        let expected = host_deltanet_recurrent(
            &mut host_state,
            &conv_out,
            &gate_z,
            &ba_raw,
            &ssm_a,
            &dt_bias,
            &norm_w,
            num_v_heads,
            num_k_heads,
            head_v_dim,
            head_k_dim,
            kv_ratio,
            1e-6,
            1e-6,
            false,
        );
        let d_config = stream.clone_htod(&config).expect("config htod");
        let mut d_state = htod(&stream, &ssm0);
        let mut d_out = alloc(&stream, d_inner);
        kernels
            .deltanet_recurrent(
                &stream,
                &mut d_state.slice_mut(..),
                &htod(&stream, &conv_out).slice(..),
                &htod(&stream, &gate_z).slice(..),
                &htod(&stream, &ba_raw).slice(..),
                &htod(&stream, &ssm_a).slice(..),
                &htod(&stream, &dt_bias).slice(..),
                &htod(&stream, &norm_w).slice(..),
                &mut d_out.slice_mut(..),
                &d_config.slice(..),
                num_v_heads,
                1e-6,
                1e-6,
                DeltaNetGateActivation::Silu,
            )
            .expect("device deltanet_recurrent");
        let got_out = dtoh(&stream, &d_out.slice(..));
        let got_state = dtoh(&stream, &d_state.slice(..));
        assert!(max_diff(&got_out, &expected) < 1e-5, "output mismatch");
        assert!(max_diff(&got_state, &host_state) < 1e-5, "state mismatch");
    }

    /// Host causal attention for `flash_attention_rows`: row `r` attends
    /// positions `0..first_kv_len + r`.
    #[allow(clippy::too_many_arguments)]
    fn host_attention_rows(
        q: &[f32],
        k_cache: &[f32],
        v_cache: &[f32],
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        v_dim: usize,
        max_seq_len: usize,
        first_kv_len: usize,
        n_rows: usize,
        scale: f32,
    ) -> Vec<f32> {
        let group = num_heads / num_kv_heads;
        let mut out = vec![0.0f32; n_rows * num_heads * v_dim];
        for r in 0..n_rows {
            let kv_len = first_kv_len + r;
            for h in 0..num_heads {
                let kvh = h / group;
                let qh = &q[(r * num_heads + h) * head_dim..][..head_dim];
                let scores: Vec<f32> = (0..kv_len)
                    .map(|p| {
                        let kr = &k_cache[(kvh * max_seq_len + p) * head_dim..][..head_dim];
                        qh.iter().zip(kr).map(|(a, b)| a * b).sum::<f32>() * scale
                    })
                    .collect();
                let m = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let w: Vec<f32> = scores.iter().map(|s| (s - m).exp()).collect();
                let l: f32 = w.iter().sum();
                let o = &mut out[(r * num_heads + h) * v_dim..][..v_dim];
                for (p, wp) in w.iter().enumerate() {
                    let vr = &v_cache[(kvh * max_seq_len + p) * v_dim..][..v_dim];
                    for (od, vd) in o.iter_mut().zip(vr) {
                        *od += wp / l * vd;
                    }
                }
            }
        }
        out
    }

    /// `flash_attention_rows` (one block per head and query row) against
    /// the host reference, at a head size that is not a multiple of 32, at
    /// the Qwen3.5 head size and with a value width unlike the key width;
    /// plus its geometry guards.
    #[test]
    fn device_flash_attention_rows_matches_host() {
        let Some((_ctx, stream, kernels)) = cuda_or_skip("flash_attention_rows parity") else {
            return;
        };
        for &(num_heads, num_kv_heads, head_dim, v_dim, first_kv_len, n_rows) in &[
            (4usize, 2usize, 72usize, 72usize, 20usize, 5usize),
            (16, 4, 256, 256, 1, 16),
            (4, 2, 96, 40, 7, 6),
        ] {
            let max_seq_len = 48usize;
            let scale = 1.0 / (head_dim as f32).sqrt();
            let q = rnd(n_rows * num_heads * head_dim, 41);
            let k_cache = rnd(num_kv_heads * max_seq_len * head_dim, 42);
            let v_cache = rnd(num_kv_heads * max_seq_len * v_dim, 43);
            let want = host_attention_rows(
                &q,
                &k_cache,
                &v_cache,
                num_heads,
                num_kv_heads,
                head_dim,
                v_dim,
                max_seq_len,
                first_kv_len,
                n_rows,
                scale,
            );
            let d_q = htod(&stream, &q);
            let d_k = htod(&stream, &k_cache);
            let d_v = htod(&stream, &v_cache);
            let mut d_out = alloc(&stream, want.len());
            kernels
                .flash_attention_rows(
                    &stream,
                    &d_q.slice(..),
                    &d_k.slice(..),
                    &d_v.slice(..),
                    &mut d_out.slice_mut(..),
                    num_heads,
                    num_kv_heads,
                    head_dim,
                    v_dim,
                    max_seq_len,
                    first_kv_len,
                    n_rows,
                    scale,
                )
                .expect("flash_attention_rows");
            let got = dtoh(&stream, &d_out.slice(..));
            let d = max_diff(&got, &want);
            assert!(d < 1e-5, "head_dim {head_dim} v_dim {v_dim}: max diff {d}");
        }

        let d_q = alloc(&stream, 4 * 600);
        let d_kv = alloc(&stream, 4 * 600);
        let mut d_out = alloc(&stream, 4 * 600);
        let mut bad = |hd: usize, nh: usize, nkv: usize, first: usize, rows: usize| {
            kernels
                .flash_attention_rows(
                    &stream,
                    &d_q.slice(..),
                    &d_kv.slice(..),
                    &d_kv.slice(..),
                    &mut d_out.slice_mut(..),
                    nh,
                    nkv,
                    hd,
                    hd,
                    1,
                    first,
                    rows,
                    1.0,
                )
                .is_err()
        };
        assert!(bad(513, 1, 1, 1, 1), "head_dim above the per-lane limit");
        assert!(bad(8, 3, 2, 1, 1), "heads not a multiple of kv heads");
        assert!(bad(8, 1, 1, 0, 1), "zero first kv_len");
        assert!(bad(8, 1, 1, 1, 2), "rows past max_seq_len");
        assert!(bad(8, 1, 1, 1, 65_536), "rows past the grid y limit");
    }

    /// Device `deltanet_ba_pack` against a host permute at the real
    /// checkpoint's `kv_ratio = 3`, plus its malformed-config guard.
    #[test]
    fn device_deltanet_ba_pack_matches_host() {
        let Some((_ctx, stream, kernels)) = cuda_or_skip("deltanet_ba_pack parity") else {
            return;
        };
        let (num_k_heads, num_v_heads) = (5usize, 15usize);
        let kv_ratio = num_v_heads / num_k_heads;
        let beta = rnd(num_v_heads, 31);
        let alpha = rnd(num_v_heads, 32);
        let ba_len = num_k_heads * 2 * kv_ratio;

        let mut expected = vec![0.0f32; ba_len];
        for kh in 0..num_k_heads {
            for r in 0..kv_ratio {
                let vh = kh * kv_ratio + r;
                let group = kh * 2 * kv_ratio;
                expected[group + r] = beta[vh];
                expected[group + kv_ratio + r] = alpha[vh];
            }
        }

        let d_beta = htod(&stream, &beta);
        let d_alpha = htod(&stream, &alpha);
        let mut d_ba = alloc(&stream, ba_len);
        kernels
            .deltanet_ba_pack(
                &stream,
                &d_beta.slice(..),
                &d_alpha.slice(..),
                &mut d_ba.slice_mut(..),
                num_k_heads,
                num_v_heads,
                kv_ratio,
            )
            .expect("device deltanet_ba_pack");
        let got = dtoh(&stream, &d_ba.slice(..));
        assert_eq!(
            max_diff(&got, &expected),
            0.0,
            "ba pack must be an exact permute"
        );

        // Row-strided form: one launch over several tokens equals packing
        // each token on its own.
        let rows = 4usize;
        let beta_rows = rnd(rows * num_v_heads, 33);
        let alpha_rows = rnd(rows * num_v_heads, 34);
        let mut expected_rows = vec![0.0f32; rows * ba_len];
        for t in 0..rows {
            for kh in 0..num_k_heads {
                for r in 0..kv_ratio {
                    let vh = kh * kv_ratio + r;
                    let group = t * ba_len + kh * 2 * kv_ratio;
                    expected_rows[group + r] = beta_rows[t * num_v_heads + vh];
                    expected_rows[group + kv_ratio + r] = alpha_rows[t * num_v_heads + vh];
                }
            }
        }
        let d_beta_rows = htod(&stream, &beta_rows);
        let d_alpha_rows = htod(&stream, &alpha_rows);
        let mut d_ba_rows = alloc(&stream, rows * ba_len);
        kernels
            .deltanet_ba_pack_rows(
                &stream,
                &d_beta_rows.slice(..),
                &d_alpha_rows.slice(..),
                &mut d_ba_rows.slice_mut(..),
                num_k_heads,
                num_v_heads,
                kv_ratio,
                rows,
            )
            .expect("device deltanet_ba_pack_rows");
        let got_rows = dtoh(&stream, &d_ba_rows.slice(..));
        assert_eq!(
            max_diff(&got_rows, &expected_rows),
            0.0,
            "row-strided ba pack must equal per-row packing"
        );
        assert!(
            kernels
                .deltanet_ba_pack_rows(
                    &stream,
                    &d_beta_rows.slice(..),
                    &d_alpha_rows.slice(..),
                    &mut d_ba_rows.slice_mut(..rows * ba_len - 1),
                    num_k_heads,
                    num_v_heads,
                    kv_ratio,
                    rows,
                )
                .is_err(),
            "a ba buffer short of rows * ba_len must be rejected"
        );

        // kv_ratio == 0 would divide by zero / size a zero grid.
        assert!(
            kernels
                .deltanet_ba_pack(
                    &stream,
                    &d_beta.slice(..),
                    &d_alpha.slice(..),
                    &mut d_ba.slice_mut(..),
                    num_k_heads,
                    num_v_heads,
                    0,
                )
                .is_err(),
            "kv_ratio == 0 must be rejected"
        );
    }

    /// Host reference transcribing `HcBlock::mix_inner`. `down`/`up`/`inject`
    /// are GGUF column-major `[in, out]` arrays, the gamma is at
    /// `c*n_embd + e` and the residual at `(e*hc + c)*t + token`.
    #[allow(clippy::too_many_arguments)]
    fn host_mix(
        res: &[f32],
        gamma: &[f32],
        down: &[f32],
        up: &[f32],
        inject_w: Option<&[f32]>,
        n_embd: usize,
        hc: usize,
        t: usize,
        rank: usize,
        eps: f32,
    ) -> (Vec<f32>, Vec<f32>) {
        let hc_dim = n_embd * hc;
        let inv_hc = 1.0f32 / hc as f32;
        let mut mixed = vec![0.0f32; n_embd * t];
        let mut inject_out = vec![0.0f32; hc * t];
        let mut xn = vec![0.0f32; hc_dim];
        for token in 0..t {
            for c in 0..hc {
                let mut sum_sq = 0.0f32;
                for e in 0..n_embd {
                    let v = res[(e * hc + c) * t + token];
                    sum_sq += v * v;
                }
                let inv_rms = 1.0 / (sum_sq / n_embd as f32 + eps).sqrt();
                for e in 0..n_embd {
                    let v = res[(e * hc + c) * t + token];
                    xn[c * n_embd + e] = v * inv_rms * gamma[c * n_embd + e];
                }
            }
            let mut lo = vec![0.0f32; rank];
            for o in 0..rank {
                let mut s = 0.0f32;
                for i in 0..hc_dim {
                    s += xn[i] * down[i + o * hc_dim];
                }
                lo[o] = s;
            }
            for v in lo.iter_mut() {
                let s = *v * inv_hc;
                *v = s / (1.0 + (-s).exp());
            }
            let mut gate = vec![0.0f32; hc_dim];
            for j in 0..hc_dim {
                let mut s = 0.0f32;
                for o in 0..rank {
                    s += lo[o] * up[o + j * rank];
                }
                gate[j] = s;
            }
            for e in 0..n_embd {
                let mut acc = 0.0f32;
                for c in 0..hc {
                    let g = gate[c * n_embd + e];
                    acc += xn[c * n_embd + e] * (1.0 / (1.0 + (-g).exp()));
                }
                mixed[e * t + token] = acc * inv_hc;
            }
            match inject_w {
                Some(w) => {
                    for c in 0..hc {
                        let mut s = 0.0f32;
                        for i in 0..hc_dim {
                            s += xn[i] * w[i + c * hc_dim];
                        }
                        inject_out[c * t + token] = s;
                    }
                }
                None => {
                    for c in 0..hc {
                        inject_out[c * t + token] = 0.0;
                    }
                }
            }
        }
        (mixed, inject_out)
    }

    /// Host reference transcribing `hc_combine`.
    fn host_combine(
        res: &[f32],
        block: &[f32],
        inject: &[f32],
        n_embd: usize,
        hc: usize,
        t: usize,
    ) -> Vec<f32> {
        let inv_hc = 1.0f32 / hc as f32;
        let mut out = vec![0.0f32; n_embd * hc * t];
        for c in 0..hc {
            for token in 0..t {
                let w = 2.0 / (1.0 + (-inject[c * t + token] * inv_hc).exp());
                for e in 0..n_embd {
                    let idx = (e * hc + c) * t + token;
                    out[idx] = res[idx] + block[e * t + token] * w;
                }
            }
        }
        out
    }

    /// The quantized HC path's alignment/length guard, exercised without a
    /// device: `hc_matmul` refuses a misaligned `k` or a truncated weight
    /// before launching a kernel.
    #[test]
    fn hc_quant_validation_rejects_misaligned_and_truncated_weights() {
        // Q4K: block 256, 144 bytes. k=512, n=4 => 2*4*144 = 1152 bytes.
        assert!(validate_hc_quant_weight(DType::Q4K, 512, 4, 1152).is_ok());
        // k=384 is not a multiple of 256: the kernel's k/256 would drop a block.
        assert!(validate_hc_quant_weight(DType::Q4K, 384, 4, 576).is_err());
        // Correct alignment but a byte length that does not match the geometry.
        assert!(validate_hc_quant_weight(DType::Q4K, 512, 4, 1008).is_err());
        // Q8_0 uses 32-element blocks: k=64 is aligned for Q8_0, not for Q4K.
        assert!(validate_hc_quant_weight(DType::Q8_0, 64, 2, 136).is_ok());
        assert!(validate_hc_quant_weight(DType::Q8_0, 64, 2, 68).is_err());
    }

    /// Build a quantized GGUF-layout `[k, n]` weight and dequantize it back to
    /// F32, returning `(quantized, f32 column-major [k, n])`. Blocks run along
    /// `k` (ne0), so the raw layout is `[n, blocks_per_col, block_bytes]` —
    /// exactly what `transpose_quantized_bytes` expects.
    fn quantize_weight(dtype: DType, k: usize, n: usize, seed: usize) -> (Tensor, Tensor) {
        use crate::tensor::quant::{
            quantize_q4_0, quantize_q4_k, quantize_q5_k, quantize_q6_k, quantize_q8_0,
        };
        let bs = dtype.block_size();
        let mut raw = Vec::with_capacity(n * (k / bs) * dtype.block_bytes());
        for col in 0..n {
            for b in 0..k / bs {
                let vals: Vec<f32> = (0..bs)
                    .map(|e| {
                        let i = b * bs + e;
                        ((((i * 7 + col * 13 + seed) % 199) as f32) / 100.0) - 1.0
                    })
                    .collect();
                match dtype {
                    DType::Q4K => {
                        let a: &[f32; 256] = vals.as_slice().try_into().unwrap();
                        raw.extend_from_slice(bytemuck::bytes_of(&quantize_q4_k(a)));
                    }
                    DType::Q6K => {
                        let a: &[f32; 256] = vals.as_slice().try_into().unwrap();
                        raw.extend_from_slice(bytemuck::bytes_of(&quantize_q6_k(a)));
                    }
                    DType::Q5K => {
                        let a: &[f32; 256] = vals.as_slice().try_into().unwrap();
                        raw.extend_from_slice(bytemuck::bytes_of(&quantize_q5_k(a)));
                    }
                    DType::Q4_0 => {
                        let a: &[f32; 32] = vals.as_slice().try_into().unwrap();
                        raw.extend_from_slice(bytemuck::bytes_of(&quantize_q4_0(a)));
                    }
                    DType::Q8_0 => {
                        let a: &[f32; 32] = vals.as_slice().try_into().unwrap();
                        raw.extend_from_slice(bytemuck::bytes_of(&quantize_q8_0(a)));
                    }
                    other => panic!("no quantizer for {other:?}"),
                }
            }
        }
        let q = Tensor::new(raw, vec![k, n], dtype).unwrap();
        let mut deq = Tensor::zeros(vec![k, n], DType::F32);
        {
            use crate::backend::Backend as _;
            crate::backend::cpu::CpuBackend::new()
                .dequantize(&q, &mut deq)
                .unwrap();
        }
        (q, deq)
    }

    /// The production fused HC path for a quantized weight: `hc_matmul` with
    /// `HcWeight::Quant` must dequantize the transposed bytes and match an F32
    /// matmul against the same dequantized weight, for **every supported
    /// dtype**. The default fused parity tests use an all-F32 fixture, so this
    /// is the only coverage of the real Q4_K_M path. Also pins that an
    /// unsupported dtype is refused rather than launched.
    #[test]
    fn device_hc_matmul_quantized_matches_dequantized_reference() {
        let Some((_ctx, stream, kernels)) = cuda_or_skip("hc_matmul quantized parity") else {
            return;
        };
        let (k, n, rows) = (512usize, 4usize, 2usize);
        // Neither the predicate nor this array alone is the source of truth:
        // the filtered set must equal the predicate's supported set, so a
        // predicate change the array does not mirror fails here instead of
        // silently shrinking the parity loop to nothing.
        let candidates = [
            DType::Q4K,
            DType::Q6K,
            DType::Q5K,
            DType::Q4_0,
            DType::Q8_0,
            DType::Q2K, // unsupported: must be filtered out below
        ];
        let supported: Vec<DType> = candidates
            .into_iter()
            .filter(|d| hc_matmul_supports_quant(*d))
            .collect();
        assert_eq!(
            supported,
            [DType::Q4K, DType::Q6K, DType::Q5K, DType::Q4_0, DType::Q8_0],
            "hc_matmul_supports_quant must support exactly these dtypes; a drift \
             here would silently empty the parity loop"
        );
        for dtype in supported {
            let (q, deq) = quantize_weight(dtype, k, n, 1);
            let (transposed, _, _, _) =
                crate::backend::cuda::dequant_weights::transpose_quantized_bytes("hc_quant", &q)
                    .expect("transpose");
            let d_w = stream.clone_htod(&transposed).expect("quant weight htod");
            let x = rnd(k * rows, 7);
            let d_x = htod(&stream, &x);
            let mut d_out = alloc(&stream, n * rows);
            CudaKernels::hc_matmul(
                &kernels,
                &stream,
                &HcWeight::Quant(d_w.slice(..), dtype),
                &d_x.slice(..),
                &mut d_out.slice_mut(..),
                k,
                n,
                rows,
            )
            .unwrap_or_else(|e| panic!("hc_matmul {dtype:?}: {e}"));

            let got = dtoh(&stream, &d_out.slice(..n * rows));
            let wd = deq.as_f32().unwrap();
            for r in 0..rows {
                for col in 0..n {
                    let mut want = 0.0f32;
                    for i in 0..k {
                        want += x[r * k + i] * wd[i + col * k];
                    }
                    let diff = (got[r * n + col] - want).abs();
                    assert!(
                        diff < 1e-3,
                        "{dtype:?} row {r} col {col}: {diff} (got {}, want {want})",
                        got[r * n + col]
                    );
                }
            }
        }

        // An unsupported dtype passes the length guard but has no kernel.
        let dummy = Tensor::new(
            vec![0u8; (k / 256) * n * DType::Q2K.block_bytes()],
            vec![k, n],
            DType::Q2K,
        )
        .unwrap();
        let (transposed, _, _, _) =
            crate::backend::cuda::dequant_weights::transpose_quantized_bytes(
                "hc_quant_bad",
                &dummy,
            )
            .unwrap();
        let d_w = stream.clone_htod(&transposed).unwrap();
        let d_x = htod(&stream, &rnd(k, 1));
        let mut d_out = alloc(&stream, n);
        let err = CudaKernels::hc_matmul(
            &kernels,
            &stream,
            &HcWeight::Quant(d_w.slice(..), DType::Q2K),
            &d_x.slice(..),
            &mut d_out.slice_mut(..),
            k,
            n,
            1,
        )
        .expect_err("Q2K must have no HC kernel");
        assert!(
            err.to_string().contains("no GPU kernel"),
            "unexpected error: {err}"
        );
        // The predicate the parity loop above derives its cases from must
        // agree with the dispatch: Q2K has no kernel, so it is not "supported".
        assert!(!hc_matmul_supports_quant(DType::Q2K));
    }

    /// Host reference transcribing `deltanet_conv1d_silu` element-for-element,
    /// so a kernel change cannot pass on a self-consistent mistake.
    fn host_deltanet_conv1d_silu(
        conv_state: &mut [f32],
        qkv_in: &[f32],
        conv_w: &[f32],
        channels: usize,
        kernel_size: usize,
    ) -> Vec<f32> {
        let buf_len = kernel_size - 1;
        let mut out = vec![0.0f32; channels];
        for ch in 0..channels {
            let mut sum = 0.0f32;
            for ki in 0..buf_len {
                sum += conv_state[ki * channels + ch] * conv_w[ch * kernel_size + ki];
            }
            sum += qkv_in[ch] * conv_w[ch * kernel_size + (kernel_size - 1)];
            out[ch] = sum / (1.0 + (-sum).exp());
            // Shift left, append current input.
            for ki in 0..buf_len.saturating_sub(1) {
                conv_state[ki * channels + ch] = conv_state[(ki + 1) * channels + ch];
            }
            conv_state[(buf_len - 1) * channels + ch] = qkv_in[ch];
        }
        out
    }

    /// Device `deltanet_conv1d_silu` against the host reference, plus its
    /// validation arms: the fused GDN conv had no device-vs-host parity test,
    /// so a ring-buffer or SiLU slip could hide behind the recurrent parity
    /// test (which consumes the conv output but never checks it). A
    /// non-symmetric geometry (`kernel_size != channels`) makes a
    /// transpose/stride slip visible.
    #[test]
    fn device_deltanet_conv1d_silu_matches_host() {
        let Some((_ctx, stream, kernels)) = cuda_or_skip("deltanet_conv1d_silu parity") else {
            return;
        };
        let (channels, kernel_size) = (5usize, 3usize);
        let state_len = (kernel_size - 1) * channels;

        let state0 = rnd(state_len, 41);
        let qkv = rnd(channels, 42);
        let conv_w = rnd(channels * kernel_size, 43);

        let mut host_state = state0.clone();
        let expected =
            host_deltanet_conv1d_silu(&mut host_state, &qkv, &conv_w, channels, kernel_size);

        let mut d_state = htod(&stream, &state0);
        let d_qkv = htod(&stream, &qkv);
        let d_w = htod(&stream, &conv_w);
        let mut d_out = alloc(&stream, channels);
        kernels
            .deltanet_conv1d_silu(
                &stream,
                &mut d_state.slice_mut(..),
                &d_qkv.slice(..),
                &d_w.slice(..),
                &mut d_out.slice_mut(..),
                channels,
                kernel_size,
            )
            .expect("device deltanet_conv1d_silu");

        let got = dtoh(&stream, &d_out.slice(..));
        let got_state = dtoh(&stream, &d_state.slice(..));
        assert!(
            got.iter().all(|v| v.is_finite()),
            "device conv output must be finite"
        );
        let out_diff = max_diff(&got, &expected);
        let state_diff = max_diff(&got_state, &host_state);
        assert!(
            out_diff < 1e-5,
            "deltanet_conv1d_silu output mismatch: max diff {out_diff}"
        );
        assert!(
            state_diff < 1e-5,
            "deltanet_conv1d_silu state mismatch: max diff {state_diff}"
        );

        // Validation arms, mirroring the host twin's guard: `kernel_size < 2`
        // would underflow the ring index, and zero channels has nothing to do.
        for (channels, kernel_size) in [(0usize, 3usize), (5usize, 1usize), (5usize, 0usize)] {
            let mut d_state = htod(&stream, &state0);
            let mut d_out = alloc(&stream, 5);
            let err = kernels
                .deltanet_conv1d_silu(
                    &stream,
                    &mut d_state.slice_mut(..),
                    &d_qkv.slice(..),
                    &d_w.slice(..),
                    &mut d_out.slice_mut(..),
                    channels,
                    kernel_size,
                )
                .expect_err("channels=0 / kernel_size<2 must be refused");
            assert!(
                err.to_string().contains("kernel_size >= 2"),
                "unexpected error: {err}"
            );
        }
    }

    #[test]
    fn device_hc_mix_matches_host() {
        let Some((_ctx, stream, kernels)) = cuda_or_skip("hc_mix parity") else {
            return;
        };
        // n_embd != hc != T, and a rank colliding with none of them, so a
        // transpose or gamma-order slip cannot hide behind a symmetric shape.
        let (n_embd, hc, t, rank) = (6usize, 3usize, 4usize, 5usize);
        let eps = 1e-6f32;
        let hc_dim = n_embd * hc;

        let res = rnd(hc_dim * t, 1);
        // Non-symmetric gamma: gamma(e, c) differs across the group.
        let gamma: Vec<f32> = (0..hc_dim).map(|i| 0.25 + i as f32 * 0.5).collect();
        let down = rnd(hc_dim * rank, 2);
        let up = rnd(rank * hc_dim, 3);
        let inject_w = rnd(hc_dim * hc, 4);

        let (exp_mixed, exp_inject) = host_mix(
            &res,
            &gamma,
            &down,
            &up,
            Some(&inject_w),
            n_embd,
            hc,
            t,
            rank,
            eps,
        );

        let d_res = htod(&stream, &res);
        let d_gamma = htod(&stream, &gamma);
        let d_down = htod(&stream, &down);
        let d_up = htod(&stream, &up);
        let d_inject = htod(&stream, &inject_w);
        let mut d_mixed = alloc(&stream, n_embd * t);
        let mut d_inject_out = alloc(&stream, hc * t);
        let mut scratch = HcMixScratch::new(&stream, n_embd, hc, rank, t).unwrap();

        kernels
            .hc_mix(
                &stream,
                &d_res.slice(..),
                &d_gamma.slice(..),
                &HcWeight::F32(d_down.slice(..)),
                &HcWeight::F32(d_up.slice(..)),
                Some(&HcWeight::F32(d_inject.slice(..))),
                &mut d_mixed.slice_mut(..),
                &mut d_inject_out.slice_mut(..),
                &mut scratch,
                n_embd,
                hc,
                rank,
                t,
                eps,
            )
            .expect("device hc_mix");

        let got_mixed = dtoh(&stream, &d_mixed.slice(..n_embd * t));
        let got_inject = dtoh(&stream, &d_inject_out.slice(..hc * t));

        assert!(
            got_mixed.iter().all(|v| v.is_finite()) && got_inject.iter().all(|v| v.is_finite()),
            "device hc_mix output must be finite"
        );
        let dm = max_diff(&got_mixed, &exp_mixed);
        let di = max_diff(&got_inject, &exp_inject);
        assert!(
            dm < 1e-5,
            "hc_mix mixed must match host within 1e-5, max diff {dm}"
        );
        assert!(
            di < 1e-5,
            "hc_mix inject must match host within 1e-5, max diff {di}"
        );

        // Sensitivity: if the gamma were read row-major (`e*hc+c`) instead of
        // GGUF column-major (`c*n_embd+e`), the norm would differ. Build the
        // array that emulates that bug and prove the device result does NOT
        // reproduce it -- otherwise this parity test could pass vacuously.
        let mut gamma_wrong = vec![0.0f32; hc_dim];
        for e in 0..n_embd {
            for c in 0..hc {
                gamma_wrong[c * n_embd + e] = gamma[e * hc + c];
            }
        }
        let (wrong_mixed, _) = host_mix(
            &res,
            &gamma_wrong,
            &down,
            &up,
            Some(&inject_w),
            n_embd,
            hc,
            t,
            rank,
            eps,
        );
        let wrong_diff = max_diff(&got_mixed, &wrong_mixed);
        assert!(
            wrong_diff > 1e-4,
            "gamma-order check is not sensitive: row-major gamma differs by only {wrong_diff}; \
             pick a more asymmetric gamma"
        );
    }

    #[test]
    fn device_hc_mix_without_inject_zeroes_injection() {
        let Some((_ctx, stream, kernels)) = cuda_or_skip("hc_mix no-inject parity") else {
            return;
        };
        let (n_embd, hc, t, rank) = (5usize, 2usize, 3usize, 4usize);
        let eps = 1e-6f32;
        let hc_dim = n_embd * hc;
        let res = rnd(hc_dim * t, 11);
        let gamma: Vec<f32> = (0..hc_dim).map(|i| 0.3 + i as f32 * 0.7).collect();
        let down = rnd(hc_dim * rank, 12);
        let up = rnd(rank * hc_dim, 13);
        let (exp_mixed, exp_inject) =
            host_mix(&res, &gamma, &down, &up, None, n_embd, hc, t, rank, eps);

        let d_res = htod(&stream, &res);
        let d_gamma = htod(&stream, &gamma);
        let d_down = htod(&stream, &down);
        let d_up = htod(&stream, &up);
        let mut d_mixed = alloc(&stream, n_embd * t);
        let mut d_inject_out = alloc(&stream, hc * t);
        let mut scratch = HcMixScratch::new(&stream, n_embd, hc, rank, t).unwrap();
        kernels
            .hc_mix(
                &stream,
                &d_res.slice(..),
                &d_gamma.slice(..),
                &HcWeight::F32(d_down.slice(..)),
                &HcWeight::F32(d_up.slice(..)),
                None,
                &mut d_mixed.slice_mut(..),
                &mut d_inject_out.slice_mut(..),
                &mut scratch,
                n_embd,
                hc,
                rank,
                t,
                eps,
            )
            .expect("device hc_mix (no inject)");
        let got_mixed = dtoh(&stream, &d_mixed.slice(..n_embd * t));
        let got_inject = dtoh(&stream, &d_inject_out.slice(..hc * t));
        assert_eq!(exp_inject, vec![0.0f32; hc * t]);
        assert!(
            max_diff(&got_inject, &exp_inject) < 1e-6,
            "inject_out must be zeroed when the block has no inject projection"
        );
        assert!(
            max_diff(&got_mixed, &exp_mixed) < 1e-5,
            "mixed (no inject) must match host"
        );
    }

    #[test]
    fn device_hc_combine_matches_host() {
        let Some((_ctx, stream, kernels)) = cuda_or_skip("hc_combine parity") else {
            return;
        };
        let (n_embd, hc, t) = (6usize, 3usize, 5usize);
        let res = rnd(n_embd * hc * t, 21);
        let block = rnd(n_embd * t, 22);
        let inject = rnd(hc * t, 23);
        let expected = host_combine(&res, &block, &inject, n_embd, hc, t);

        let d_res = htod(&stream, &res);
        let d_block = htod(&stream, &block);
        let d_inject = htod(&stream, &inject);
        let mut d_out = alloc(&stream, n_embd * hc * t);
        kernels
            .hc_combine(
                &stream,
                &d_res.slice(..),
                &d_block.slice(..),
                &d_inject.slice(..),
                &mut d_out.slice_mut(..),
                n_embd,
                hc,
                t,
            )
            .expect("device hc_combine");
        let got = dtoh(&stream, &d_out.slice(..n_embd * hc * t));
        assert!(
            got.iter().all(|v| v.is_finite()),
            "hc_combine output must be finite"
        );
        let diff = max_diff(&got, &expected);
        assert!(
            diff < 1e-5,
            "hc_combine must match host within 1e-5, max diff {diff}"
        );
    }

    /// Host reference transcribing `rope_leading_neox`: rotate the **leading**
    /// `rope_dims` of each `row_len`-wide row, NeoX pairing `(i, i+half)`.
    fn host_rope_leading(
        data: &mut [f32],
        rows: usize,
        row_len: usize,
        rope_dims: usize,
        pos: usize,
        inv_freq: &[f32],
    ) {
        let half = rope_dims / 2;
        for r in 0..rows {
            let base = r * row_len;
            for (i, &freq) in inv_freq.iter().enumerate().take(half) {
                let theta = pos as f32 * freq;
                let (cos_t, sin_t) = (theta.cos(), theta.sin());
                let x0 = data[base + i];
                let x1 = data[base + i + half];
                data[base + i] = x0 * cos_t - x1 * sin_t;
                data[base + i + half] = x0 * sin_t + x1 * cos_t;
            }
        }
    }

    /// `partial_rope` (the generic fused engine's partial RoPE) must rotate
    /// exactly the `rope_dims` starting at `rope_offset`: offset 0 is the
    /// leading section HF Qwen3Next / Qwen3.5 rotate, and must equal the
    /// host leading rotation; offset `head_dim - rope_dims` must equal the
    /// same rotation applied to the trailing section. The kernel previously
    /// had no offset and always rotated the trailing dims.
    #[test]
    fn device_partial_rope_honours_offset() {
        let Some((_ctx, stream, kernels)) = cuda_or_skip("partial_rope offset") else {
            return;
        };
        let (nh, nkv, head_dim, rope_dims) = (3usize, 2usize, 10usize, 4usize);
        let inv_freq: Vec<f32> = (0..rope_dims / 2)
            .map(|i| 1.0f32 / 10_000.0f32.powf((2 * i) as f32 / rope_dims as f32))
            .collect();
        for offset in [0usize, head_dim - rope_dims] {
            check_partial_rope(
                &stream,
                &kernels,
                PartialRopeCase {
                    nh,
                    nkv,
                    head_dim,
                    rope_dims,
                    offset,
                    freq_dim: rope_dims,
                    block: (rope_dims / 2) as u32,
                },
                &inv_freq,
            );
        }
    }

    /// The pair frequencies must follow the host forward's inline branch,
    /// with `rope_freq_dim` as the denominator (Gemma-4 global layers). Also
    /// covers a rotated section wider than the block (the pair loop must
    /// stride, not drop pairs past `blockDim.x`).
    #[test]
    fn device_partial_rope_freq_dim_and_wide_sections() {
        let Some((_ctx, stream, kernels)) = cuda_or_skip("partial_rope freqs") else {
            return;
        };
        let base = 10_000.0f32;

        // freq_dim != rope_dims.
        let (rope_dims, freq_dim) = (8usize, 32usize);
        let inv: Vec<f32> = (0..rope_dims / 2)
            .map(|i| 1.0 / base.powf((2 * i) as f32 / freq_dim as f32))
            .collect();
        check_partial_rope(
            &stream,
            &kernels,
            PartialRopeCase {
                nh: 2,
                nkv: 1,
                head_dim: 32,
                rope_dims,
                offset: 0,
                freq_dim,
                block: 4,
            },
            &inv,
        );

        // 600 pairs through a 256-thread block.
        let rope_dims = 1200usize;
        let inv: Vec<f32> = (0..rope_dims / 2)
            .map(|i| 1.0 / base.powf((2 * i) as f32 / rope_dims as f32))
            .collect();
        check_partial_rope(
            &stream,
            &kernels,
            PartialRopeCase {
                nh: 1,
                nkv: 1,
                head_dim: 1280,
                rope_dims,
                offset: 0,
                freq_dim: rope_dims,
                block: 256,
            },
            &inv,
        );
    }

    /// `flash_attention_cached` with a sliding window (`kv_start`) and a
    /// logit softcap must equal a host softmax over keys `kv_start..kv_len`
    /// of `cap * tanh(q.k * scale / cap)`; with both off it is plain causal
    /// attention.
    #[test]
    fn device_flash_attention_window_and_softcap() {
        let Some((_ctx, stream, kernels)) = cuda_or_skip("flash_attention window") else {
            return;
        };
        let (nh, nkv, hd, max_seq, kv_len) = (4usize, 2usize, 8usize, 16usize, 9usize);
        let scale = 0.7f32;
        let q = rnd(nh * hd, 51);
        let k = rnd(nkv * max_seq * hd, 52);
        let v = rnd(nkv * max_seq * hd, 53);
        for (kv_start, cap) in [(0usize, 0.0f32), (5, 0.0), (0, 0.5), (6, 0.5)] {
            let mut want = vec![0.0f32; nh * hd];
            for h in 0..nh {
                let kvh = h / (nh / nkv);
                let scores: Vec<f32> = (kv_start..kv_len)
                    .map(|p| {
                        let kb = kvh * max_seq * hd + p * hd;
                        let dot: f32 = (0..hd).map(|d| q[h * hd + d] * k[kb + d]).sum();
                        let s = dot * scale;
                        if cap > 0.0 { cap * (s / cap).tanh() } else { s }
                    })
                    .collect();
                let m = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let w: Vec<f32> = scores.iter().map(|s| (s - m).exp()).collect();
                let z: f32 = w.iter().sum();
                for (i, p) in (kv_start..kv_len).enumerate() {
                    let vb = kvh * max_seq * hd + p * hd;
                    for d in 0..hd {
                        want[h * hd + d] += w[i] / z * v[vb + d];
                    }
                }
            }
            let d_q = htod(&stream, &q);
            let d_k = htod(&stream, &k);
            let d_v = htod(&stream, &v);
            let mut d_out = alloc(&stream, nh * hd);
            let cfg = LaunchConfig {
                grid_dim: (nh as u32, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: ((hd + 256 + 4) * 4) as u32,
            };
            crate::launch_kernel!(
                stream,
                kernels.flash_attention_cached,
                cfg,
                &d_q,
                &d_k,
                &d_v,
                &mut d_out,
                &(nh as i32),
                &(nkv as i32),
                &(hd as i32),
                &(hd as i32),
                &(max_seq as i32),
                &(kv_len as i32),
                &scale,
                &(kv_start as i32),
                &cap
            )
            .expect("flash_attention_cached");
            let got = dtoh(&stream, &d_out.slice(..));
            let diff = max_diff(&got, &want);
            assert!(
                diff < 1e-5,
                "kv_start {kv_start} cap {cap}: max diff {diff}"
            );
        }
    }

    struct PartialRopeCase {
        nh: usize,
        nkv: usize,
        head_dim: usize,
        rope_dims: usize,
        offset: usize,
        freq_dim: usize,
        block: u32,
    }

    /// Launch NeoX `partial_rope` for `case` and compare against the host
    /// leading rotation with `inv_freq`, applied at `case.offset` per head.
    fn check_partial_rope(
        stream: &Arc<CudaStream>,
        kernels: &CudaKernels,
        case: PartialRopeCase,
        inv_freq: &[f32],
    ) {
        let PartialRopeCase {
            nh,
            nkv,
            head_dim,
            rope_dims,
            offset,
            freq_dim,
            block,
        } = case;
        let pos = 5usize;
        let q0 = rnd(nh * head_dim, 41);
        let k0 = rnd(nkv * head_dim, 42);
        let host = |src: &[f32], rows: usize| {
            let mut out = src.to_vec();
            for r in 0..rows {
                let start = r * head_dim + offset;
                let mut head = out[start..start + rope_dims].to_vec();
                host_rope_leading(&mut head, 1, rope_dims, rope_dims, pos, inv_freq);
                out[start..start + rope_dims].copy_from_slice(&head);
            }
            out
        };
        let (expect_q, expect_k) = (host(&q0, nh), host(&k0, nkv));

        let mut d_q = htod(stream, &q0);
        let mut d_k = htod(stream, &k0);
        let cfg = LaunchConfig {
            grid_dim: ((nh + nkv) as u32, 1, 1),
            block_dim: (block, 1, 1),
            shared_mem_bytes: 0,
        };
        crate::launch_kernel!(
            stream,
            kernels.partial_rope,
            cfg,
            &mut d_q,
            &mut d_k,
            &(nh as i32),
            &(nkv as i32),
            &(head_dim as i32),
            &(rope_dims as i32),
            &(offset as i32),
            &(pos as i32),
            &10_000.0f32,
            &1.0f32,
            &1i32,
            &(freq_dim as i32)
        )
        .expect("device partial_rope");
        let dq = max_diff(&dtoh(stream, &d_q.slice(..nh * head_dim)), &expect_q);
        let dk = max_diff(&dtoh(stream, &d_k.slice(..nkv * head_dim)), &expect_k);
        assert!(
            dq < 1e-4,
            "offset {offset} freq_dim {freq_dim}: Q max diff {dq}"
        );
        assert!(
            dk < 1e-4,
            "offset {offset} freq_dim {freq_dim}: K max diff {dk}"
        );
    }

    /// The new leading-section RoPE must match the host `rope_leading_neox`
    /// exactly, including when `rope_dims < head_dim` (the real checkpoint's
    /// 64-of-256 geometry). A trailing-section rotation (`partial_rope` with
    /// `rope_offset = head_dim - rope_dims`) must NOT reproduce it, so the
    /// test is sensitive to the leading-vs-trailing distinction.
    #[test]
    fn device_rope_leading_matches_host() {
        let Some((_ctx, stream, kernels)) = cuda_or_skip("rope_leading parity") else {
            return;
        };
        // n_q != n_kv and rope_dims < head_dim, so neither a swapped pair
        // layout nor a trailing offset can hide.
        let (nh, nkv, head_dim, rope_dims) = (3usize, 2usize, 10usize, 4usize);
        let rows = nh + nkv;
        let pos = 7usize;
        let half = rope_dims / 2;
        let inv_freq: Vec<f32> = (0..half)
            .map(|i| 1.0f32 / 10_000.0f32.powf((2 * i) as f32 / rope_dims as f32))
            .collect();

        let q0 = rnd(nh * head_dim, 31);
        let k0 = rnd(nkv * head_dim, 32);
        let mut expect_q = q0.clone();
        let mut expect_k = k0.clone();
        host_rope_leading(&mut expect_q, nh, head_dim, rope_dims, pos, &inv_freq);
        host_rope_leading(&mut expect_k, nkv, head_dim, rope_dims, pos, &inv_freq);

        let d_inv = htod(&stream, &inv_freq);
        let mut d_q = htod(&stream, &q0);
        let mut d_k = htod(&stream, &k0);
        let cfg = LaunchConfig {
            grid_dim: (rows as u32, 1, 1),
            block_dim: (half as u32, 1, 1),
            shared_mem_bytes: 0,
        };
        crate::launch_kernel!(
            stream,
            kernels.rope_leading,
            cfg,
            &d_inv,
            &mut d_q,
            &mut d_k,
            &(nh as i32),
            &(nkv as i32),
            &(head_dim as i32),
            &(rope_dims as i32),
            &(pos as i32)
        )
        .expect("device rope_leading");

        let got_q = dtoh(&stream, &d_q.slice(..nh * head_dim));
        let got_k = dtoh(&stream, &d_k.slice(..nkv * head_dim));
        let dq = max_diff(&got_q, &expect_q);
        let dk = max_diff(&got_k, &expect_k);
        assert!(dq < 1e-5, "rope_leading Q must match host, max diff {dq}");
        assert!(dk < 1e-5, "rope_leading K must match host, max diff {dk}");

        // Sensitivity: rotating the trailing rope_dims instead must differ.
        let mut trailing_q = q0.clone();
        let mut trailing_k = k0.clone();
        // Emulate the trailing offset by a manual transcription.
        let trailing = |data: &mut [f32], nrows: usize| {
            let off = head_dim - rope_dims;
            for r in 0..nrows {
                let base = r * head_dim + off;
                for (i, &freq) in inv_freq.iter().enumerate().take(half) {
                    let theta = pos as f32 * freq;
                    let (c, s) = (theta.cos(), theta.sin());
                    let x0 = data[base + i];
                    let x1 = data[base + i + half];
                    data[base + i] = x0 * c - x1 * s;
                    data[base + i + half] = x0 * s + x1 * c;
                }
            }
        };
        trailing(&mut trailing_q, nh);
        trailing(&mut trailing_k, nkv);
        let sens = max_diff(&got_q, &trailing_q).max(max_diff(&got_k, &trailing_k));
        assert!(
            sens > 1e-3,
            "leading-vs-trailing check is not sensitive: diff only {sens}"
        );
    }

    /// The block only has 256 threads, so `rope_dims/2 > 256` must grid-stride.
    /// Without the stride the pairs past thread 255 would stay un-rotated, so
    /// this pins the loop directly rather than only its small-`rope_dims` path.
    #[test]
    fn device_rope_leading_grid_strides_beyond_block_dim() {
        let Some((_ctx, stream, kernels)) = cuda_or_skip("rope_leading grid-stride") else {
            return;
        };
        let (nh, nkv, head_dim, rope_dims) = (2usize, 1usize, 1032usize, 1024usize);
        let rows = nh + nkv;
        let pos = 11usize;
        let half = rope_dims / 2; // 512 pairs > the 256-thread block.
        assert!(half > 256, "the test must exceed one block of threads");
        let inv_freq: Vec<f32> = (0..half)
            .map(|i| 1.0f32 / 10_000.0f32.powf((2 * i) as f32 / rope_dims as f32))
            .collect();

        let q0 = rnd(nh * head_dim, 41);
        let k0 = rnd(nkv * head_dim, 42);
        let mut expect_q = q0.clone();
        let mut expect_k = k0.clone();
        host_rope_leading(&mut expect_q, nh, head_dim, rope_dims, pos, &inv_freq);
        host_rope_leading(&mut expect_k, nkv, head_dim, rope_dims, pos, &inv_freq);

        let d_inv = htod(&stream, &inv_freq);
        let mut d_q = htod(&stream, &q0);
        let mut d_k = htod(&stream, &k0);
        let cfg = LaunchConfig {
            grid_dim: (rows as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        crate::launch_kernel!(
            stream,
            kernels.rope_leading,
            cfg,
            &d_inv,
            &mut d_q,
            &mut d_k,
            &(nh as i32),
            &(nkv as i32),
            &(head_dim as i32),
            &(rope_dims as i32),
            &(pos as i32)
        )
        .expect("device rope_leading grid-stride");

        let got_q = dtoh(&stream, &d_q.slice(..nh * head_dim));
        let got_k = dtoh(&stream, &d_k.slice(..nkv * head_dim));
        let dq = max_diff(&got_q, &expect_q);
        let dk = max_diff(&got_k, &expect_k);
        assert!(dq < 1e-5, "grid-stride Q must match host, max diff {dq}");
        assert!(dk < 1e-5, "grid-stride K must match host, max diff {dk}");
    }

    /// Round an f32 to the nearest bf16 (ties to even), returning the bits.
    fn f32_to_bf16_bits(v: f32) -> u16 {
        let bits = v.to_bits();
        let lsb = (bits >> 16) & 1;
        ((bits + 0x7fff + lsb) >> 16) as u16
    }

    fn bf16_bits_to_f32(b: u16) -> f32 {
        f32::from_bits(u32::from(b) << 16)
    }

    /// Deterministic bf16 weight matrix in HF `[out, in]` row-major order.
    fn rnd_bf16(n: usize, seed: u64) -> Vec<u16> {
        rnd(n, seed).into_iter().map(f32_to_bf16_bits).collect()
    }

    /// Host `y[o] = sum_i W[o, i] * x[i]` on the same bf16 values, accumulated
    /// in f64 so the reference carries no summation-order error of its own.
    fn host_matvec_bf16(w: &[u16], x: &[f32], out: usize, inp: usize) -> Vec<f32> {
        (0..out)
            .map(|o| {
                let row = &w[o * inp..(o + 1) * inp];
                row.iter()
                    .zip(x)
                    .map(|(&b, &xv)| f64::from(bf16_bits_to_f32(b)) * f64::from(xv))
                    .sum::<f64>() as f32
            })
            .collect()
    }

    /// Max absolute difference relative to the reference's largest magnitude.
    fn rel_err(got: &[f32], want: &[f32]) -> f32 {
        assert_eq!(got.len(), want.len(), "length mismatch");
        let scale = want.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-30);
        max_diff(got, want) / scale
    }

    /// `CUDA_HOME` wins over `CUDA_PATH`, which wins over the hardcoded
    /// candidates; an env dir without `cuda_fp16.h` is skipped, and the
    /// result holds only the first usable directory.
    #[test]
    fn nvrtc_include_dirs_prefers_cuda_home_then_cuda_path() {
        let home = tempfile::tempdir().expect("tempdir");
        let path = tempfile::tempdir().expect("tempdir");
        let bare = tempfile::tempdir().expect("tempdir");
        for d in [&home, &path] {
            std::fs::create_dir_all(d.path().join("include")).expect("mkdir");
            std::fs::write(d.path().join("include/cuda_fp16.h"), "").expect("header");
        }
        std::fs::create_dir_all(bare.path().join("include")).expect("mkdir");
        let inc = |d: &tempfile::TempDir| d.path().join("include").to_string_lossy().into_owned();
        let s = |d: &tempfile::TempDir| d.path().to_string_lossy().into_owned();

        let both = nvrtc_include_dirs(|k| match k {
            "CUDA_HOME" => Some(s(&home)),
            "CUDA_PATH" => Some(s(&path)),
            _ => None,
        });
        assert_eq!(both, vec![inc(&home)], "CUDA_HOME must win");

        let only_path = nvrtc_include_dirs(|k| match k {
            "CUDA_HOME" => Some(s(&bare)),
            "CUDA_PATH" => Some(s(&path)),
            _ => None,
        });
        assert_eq!(
            only_path,
            vec![inc(&path)],
            "a CUDA_HOME without cuda_fp16.h must fall through to CUDA_PATH"
        );

        // With neither env dir usable, the result is the hardcoded fallback,
        // which is at most one directory and never the env ones.
        let fallback = nvrtc_include_dirs(|k| match k {
            "CUDA_HOME" => Some(s(&bare)),
            _ => None,
        });
        assert!(fallback.len() <= 1);
        assert!(!fallback.contains(&inc(&bare)));
    }

    /// Host reference for `partial_rope`, written from the RoPE definition:
    /// rotate `rope_dims` of each `kl`-wide head (the leading section, or
    /// the trailing one when `at_end`), pair `(i, i + rope_dims/2)` for NeoX
    /// or `(2i, 2i + 1)` otherwise, angle `pos / freq_scale *
    /// freq_base^(-2i / rope_dims)`. Other dims are left untouched.
    #[allow(clippy::too_many_arguments)]
    fn host_partial_rope(
        x: &mut [f32],
        heads: usize,
        kl: usize,
        rope_dims: usize,
        pos: usize,
        freq_base: f32,
        freq_scale: f32,
        neox: bool,
        at_end: bool,
    ) {
        let half = rope_dims / 2;
        let off = if at_end { kl - rope_dims } else { 0 };
        for h in 0..heads {
            let head = &mut x[h * kl + off..h * kl + off + rope_dims];
            for i in 0..half {
                let freq = 1.0 / freq_base.powf((2 * i) as f32 / rope_dims as f32);
                let theta = pos as f32 / freq_scale * freq;
                let (sin, cos) = theta.sin_cos();
                let (a, b) = if neox {
                    (i, i + half)
                } else {
                    (2 * i, 2 * i + 1)
                };
                let (x0, x1) = (head[a], head[b]);
                head[a] = x0 * cos - x1 * sin;
                head[b] = x1 * cos + x0 * sin;
            }
        }
    }

    /// `partial_rope` matches the host reference for both section placements
    /// (`rotate_at_end` 0 and 1) and both pair layouts, on Q and K heads, and
    /// leaves the unrotated dims bit-identical.
    #[test]
    fn device_partial_rope_matches_host_both_ends() {
        let Some((_ctx, stream, kernels)) = cuda_or_skip("partial_rope parity") else {
            return;
        };
        let (nq, nkv, kl, rope_dims) = (4usize, 2usize, 32usize, 8usize);
        let (pos, freq_base, freq_scale) = (37usize, 10000.0f32, 1.0f32);
        for at_end in [false, true] {
            for neox in [false, true] {
                let q0 = rnd(nq * kl, 900 + at_end as u64 * 2 + neox as u64);
                let k0 = rnd(nkv * kl, 950 + at_end as u64 * 2 + neox as u64);
                let mut d_q = htod(&stream, &q0);
                let mut d_k = htod(&stream, &k0);
                crate::launch_kernel!(
                    stream,
                    kernels.partial_rope,
                    LaunchConfig {
                        grid_dim: ((nq + nkv) as u32, 1, 1),
                        block_dim: ((rope_dims / 2) as u32, 1, 1),
                        shared_mem_bytes: 0,
                    },
                    &mut d_q,
                    &mut d_k,
                    &(nq as i32),
                    &(nkv as i32),
                    &(kl as i32),
                    &(rope_dims as i32),
                    &(if at_end { kl - rope_dims } else { 0 } as i32),
                    &(pos as i32),
                    &freq_base,
                    &freq_scale,
                    &i32::from(neox),
                    &(rope_dims as i32)
                )
                .expect("partial_rope launch");
                let got_q = dtoh(&stream, &d_q.slice(..));
                let got_k = dtoh(&stream, &d_k.slice(..));

                let mut want_q = q0.clone();
                let mut want_k = k0.clone();
                host_partial_rope(
                    &mut want_q,
                    nq,
                    kl,
                    rope_dims,
                    pos,
                    freq_base,
                    freq_scale,
                    neox,
                    at_end,
                );
                host_partial_rope(
                    &mut want_k,
                    nkv,
                    kl,
                    rope_dims,
                    pos,
                    freq_base,
                    freq_scale,
                    neox,
                    at_end,
                );
                let what = format!("at_end={at_end} neox={neox}");
                assert!(max_diff(&got_q, &want_q) <= 1e-5, "{what}: q differs");
                assert!(max_diff(&got_k, &want_k) <= 1e-5, "{what}: k differs");

                // The section really moved: some rotated dim changed, and
                // every dim outside the section is untouched.
                let off = if at_end { kl - rope_dims } else { 0 };
                let section = |d: usize| d >= off && d < off + rope_dims;
                let mut rotated_changed = false;
                for (i, (&g, &o)) in got_q.iter().zip(&q0).enumerate() {
                    if section(i % kl) {
                        rotated_changed |= g != o;
                    } else {
                        assert_eq!(g, o, "{what}: q dim {} outside the section changed", i % kl);
                    }
                }
                assert!(
                    rotated_changed,
                    "{what}: nothing in the section was rotated"
                );
            }
        }
    }

    /// Shapes the bf16 matvec tests cover: a non-multiple-of-8 `in`
    /// (scalar tail path, row count not a multiple of the block's rows), a
    /// tiny odd `in` shorter than a warp's second stride (5 x 33), and the
    /// real Qwen3.5-9B MLP geometry (vectorised path).
    const BF16_SHAPES: [(usize, usize); 3] = [(37, 300), (5, 33), (8192, 4096)];

    #[test]
    fn device_matvec_bf16_matches_host() {
        let Some((_ctx, stream, kernels)) = cuda_or_skip("matvec_bf16 parity") else {
            return;
        };
        for (si, &(out, inp)) in BF16_SHAPES.iter().enumerate() {
            let w = rnd_bf16(out * inp, 100 + si as u64);
            let x = rnd(inp, 200 + si as u64);
            let want = host_matvec_bf16(&w, &x, out, inp);

            let d_w = stream.clone_htod(&w).expect("w htod");
            let d_x = htod(&stream, &x);
            let mut d_y = alloc(&stream, out);
            kernels
                .matvec_bf16(&stream, &d_w, &d_x, &mut d_y, out, inp)
                .expect("matvec_bf16 launch");
            let got = dtoh(&stream, &d_y.slice(..));

            let err = rel_err(&got, &want);
            assert!(
                err <= 1e-5,
                "matvec_bf16 out={out} in={inp}: rel err {err} > 1e-5"
            );
        }
    }

    #[test]
    fn device_matvec_bf16_batched_matches_host() {
        let Some((_ctx, stream, kernels)) = cuda_or_skip("matvec_bf16_batched parity") else {
            return;
        };
        for (si, &(out, inp)) in BF16_SHAPES.iter().enumerate() {
            let w = rnd_bf16(out * inp, 300 + si as u64);
            let d_w = stream.clone_htod(&w).expect("w htod");
            for &t in &[1usize, 5, 16] {
                let x = rnd(t * inp, 400 + (si * 31 + t) as u64);
                let mut want = Vec::with_capacity(t * out);
                for r in 0..t {
                    want.extend(host_matvec_bf16(&w, &x[r * inp..(r + 1) * inp], out, inp));
                }

                let d_x = htod(&stream, &x);
                let mut d_y = alloc(&stream, t * out);
                kernels
                    .matvec_bf16_batched(&stream, &d_w, &d_x, &mut d_y, out, inp, t)
                    .expect("matvec_bf16_batched launch");
                let got = dtoh(&stream, &d_y.slice(..));

                let err = rel_err(&got, &want);
                assert!(
                    err <= 1e-5,
                    "matvec_bf16_batched out={out} in={inp} t={t}: rel err {err} > 1e-5"
                );
                // Each row must also be its own matvec, not a smeared batch.
                for r in 0..t {
                    let row_err =
                        rel_err(&got[r * out..(r + 1) * out], &want[r * out..(r + 1) * out]);
                    assert!(
                        row_err <= 1e-5,
                        "matvec_bf16_batched t={t} row {r}: rel err {row_err}"
                    );
                }
            }
        }
    }

    #[test]
    fn matvec_bf16_batched_rejects_bad_geometry() {
        let Some((_ctx, stream, kernels)) = cuda_or_skip("matvec_bf16 geometry") else {
            return;
        };
        let (out, inp) = (4usize, 8usize);
        let d_w = stream.clone_htod(&vec![0u16; out * inp]).expect("w htod");
        let d_x = alloc(&stream, 17 * inp);
        let mut d_y = alloc(&stream, 17 * out);
        assert!(
            kernels
                .matvec_bf16_batched(&stream, &d_w, &d_x, &mut d_y, out, inp, 17)
                .is_err(),
            "t > 16 must be rejected"
        );
        assert!(
            kernels
                .matvec_bf16_batched(&stream, &d_w, &d_x, &mut d_y, out, inp, 0)
                .is_err(),
            "t == 0 must be rejected"
        );
        let short_w = stream
            .clone_htod(&vec![0u16; out * inp - 1])
            .expect("w htod");
        assert!(
            kernels
                .matvec_bf16(&stream, &short_w, &d_x, &mut d_y, out, inp)
                .is_err(),
            "a weight shorter than out*in must be rejected"
        );

        // Activations / outputs one element short of t rows.
        let short_x = alloc(&stream, 2 * inp - 1);
        assert!(
            kernels
                .matvec_bf16_batched(&stream, &d_w, &short_x, &mut d_y, out, inp, 2)
                .is_err(),
            "an x shorter than t*in must be rejected"
        );
        let mut short_y = alloc(&stream, 2 * out - 1);
        assert!(
            kernels
                .matvec_bf16_batched(&stream, &d_w, &d_x, &mut short_y, out, inp, 2)
                .is_err(),
            "a y shorter than t*out must be rejected"
        );

        // Row offsets: the last row in range is fine, one more is not.
        let x_rows = d_x.len() / inp;
        let y_rows = d_y.len() / out;
        assert!(
            kernels
                .matvec_bf16_rows(&stream, &d_w, &d_x, &mut d_y, out, inp, x_rows - 1, 0, 1)
                .is_ok(),
            "the last whole x row must be accepted"
        );
        assert!(
            kernels
                .matvec_bf16_rows(&stream, &d_w, &d_x, &mut d_y, out, inp, x_rows, 0, 1)
                .is_err(),
            "an x row offset past the buffer must be rejected"
        );
        assert!(
            kernels
                .matvec_bf16_rows(&stream, &d_w, &d_x, &mut d_y, out, inp, 0, y_rows, 1)
                .is_err(),
            "a y row offset past the buffer must be rejected"
        );
        // An offset so large that offset + t overflows usize must be an
        // error, not a wrap-around (or a debug-build panic).
        assert!(
            kernels
                .matvec_bf16_rows(&stream, &d_w, &d_x, &mut d_y, out, inp, usize::MAX, 0, 1)
                .is_err(),
            "an x row offset that overflows must be rejected"
        );
        assert!(
            kernels
                .matvec_bf16_rows(&stream, &d_w, &d_x, &mut d_y, out, inp, 0, usize::MAX, 1)
                .is_err(),
            "a y row offset that overflows must be rejected"
        );

        // Degenerate geometry.
        assert!(
            kernels
                .matvec_bf16(&stream, &d_w, &d_x, &mut d_y, 0, inp)
                .is_err(),
            "out == 0 must be rejected"
        );
        assert!(
            kernels
                .matvec_bf16(&stream, &d_w, &d_x, &mut d_y, out, 0)
                .is_err(),
            "in == 0 must be rejected"
        );
        stream.synchronize().expect("sync");
    }

    /// Timing probe for the decode-shaped bf16 matvec (out=8192, in=4096).
    /// Ignored by default; run with `--ignored --nocapture`.
    #[test]
    #[ignore = "timing probe, not a correctness test"]
    fn bench_matvec_bf16_8192x4096() {
        let Some((_ctx, stream, kernels)) = cuda_or_skip("matvec_bf16 timing") else {
            return;
        };
        let (out, inp) = (8192usize, 4096usize);
        let d_w = stream.clone_htod(&rnd_bf16(out * inp, 7)).expect("w htod");
        let d_x = htod(&stream, &rnd(16 * inp, 8));
        let mut d_y = alloc(&stream, 16 * out);
        let iters = 200;
        for &t in &[1usize, 16] {
            for _ in 0..10 {
                kernels
                    .matvec_bf16_batched(&stream, &d_w, &d_x, &mut d_y, out, inp, t)
                    .expect("warmup");
            }
            stream.synchronize().expect("sync");
            let start = std::time::Instant::now();
            for _ in 0..iters {
                kernels
                    .matvec_bf16_batched(&stream, &d_w, &d_x, &mut d_y, out, inp, t)
                    .expect("launch");
            }
            stream.synchronize().expect("sync");
            let us = start.elapsed().as_secs_f64() * 1e6 / f64::from(iters);
            let gbs = (out * inp * 2) as f64 / (us * 1e-6) / 1e9;
            eprintln!(
                "matvec_bf16 out={out} in={inp} t={t}: {us:.1} us/call ({gbs:.0} GB/s weight read)"
            );
        }
    }
}
