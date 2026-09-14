//! Step 0.2 — GPU performance baseline harness (backend-model-portability spec).
//!
//! Captures the current-state performance characteristics of the per-op CUDA
//! `Backend` path that Tier 2 of the spec sets out to fix.
//!
//! **Partial backport note:** this checkout is a partial backport of the
//! backend-portability work. Only `vec_mat_q`, `rope`, `attention`, and
//! `attention_cached` carry the Step 1.6 per-op accounting yet, so the counter
//! test below asserts the hit/fallback split for exactly those dispatches. Ops
//! that do not record a counter in this tree (`add`, `silu`, `softmax`,
//! `rms_norm`, `vec_mat`, `matmul`, `matvec`, `dequantize`, `matvec_q`) are
//! deliberately not asserted: they report a `(0, 0)` delta — no split — until
//! the rest of Step 1.6 lands.
//!
//! Requires a real device. Run with:
//!   `cargo test --release --features cuda --test backend_portability_gpu_baseline -- --nocapture`

#![cfg(feature = "cuda")]

use std::time::Instant;

use llama_rs::backend::Backend;
use llama_rs::backend::cuda::CudaBackend;
use llama_rs::tensor::{DType, Tensor};

fn seeded(n: usize, seed: u64) -> Vec<f32> {
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1);
    (0..n)
        .map(|_| {
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            let x = state.wrapping_mul(0x2545_F491_4F6C_DD1D);
            let u = ((x >> 40) as u32) as f32 / (1u32 << 24) as f32;
            (u * 4.0) - 2.0
        })
        .collect()
}

fn t1(data: &[f32]) -> Tensor {
    Tensor::from_f32(data, vec![data.len()]).unwrap()
}
fn t2(data: &[f32], r: usize, c: usize) -> Tensor {
    Tensor::from_f32(data, vec![r, c]).unwrap()
}
fn t3(data: &[f32], a: usize, b: usize, c: usize) -> Tensor {
    Tensor::from_f32(data, vec![a, b, c]).unwrap()
}

/// Run one op via `f`, returning the (hits_delta, fallbacks_delta) that the op
/// incurred according to `gpu_stats()`.
fn stat_delta(cuda: &CudaBackend, f: impl FnOnce()) -> (usize, usize) {
    let before = cuda.gpu_stats().unwrap_or((0, 0));
    f();
    let after = cuda.gpu_stats().unwrap_or((0, 0));
    (after.0 - before.0, after.1 - before.1)
}

#[test]
fn gpu_per_op_fallback_baseline() {
    let cuda = match CudaBackend::new() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("SKIP: CUDA backend unavailable: {e}");
            return;
        }
    };
    if !cuda.is_available() {
        eprintln!("SKIP: CUDA reports not available");
        return;
    }

    println!("\n=== Step 0.2 GPU per-op fallback baseline ===");
    println!("device: {}", cuda.device_name());
    println!(
        "vram: {} MiB free / {} MiB total",
        cuda.free_memory() / (1024 * 1024),
        cuda.total_memory() / (1024 * 1024)
    );

    // Ops that run on the GPU in this backport: each records exactly one hit.
    let mut gpu_ops: Vec<(&str, (usize, usize))> = Vec::new();
    {
        // rope: simple 2D [num_heads, head_dim] layout.
        let mut q = t2(&seeded(2 * 16, 1), 2, 16);
        let mut k = t2(&seeded(2 * 16, 2), 2, 16);
        gpu_ops.push((
            "rope",
            stat_delta(&cuda, || {
                cuda.rope(&mut q, &mut k, 0, 10_000.0, 1.0, false).unwrap();
            }),
        ));
    }
    {
        // attention: [num_heads, seq_len, head_dim] / [num_kv_heads, kv_len, head_dim].
        let (h, s, d, kv) = (2usize, 4usize, 16usize, 8usize);
        let q = t3(&seeded(h * s * d, 3), h, s, d);
        let k = t3(&seeded(h * kv * d, 4), h, kv, d);
        let v = t3(&seeded(h * kv * d, 5), h, kv, d);
        let mut o = Tensor::zeros(vec![h, s, d], DType::F32);
        gpu_ops.push((
            "attention",
            stat_delta(&cuda, || {
                cuda.attention(&q, &k, &v, &mut o, 1.0 / (d as f32).sqrt())
                    .unwrap();
            }),
        ));
    }
    {
        // attention_cached: q [num_heads, 1, head_dim], caches [num_kv_heads, max_seq_len, head_dim].
        let (h, d, max_len) = (2usize, 16usize, 32usize);
        let q = t3(&seeded(h * d, 6), h, 1, d);
        let kc = t3(&seeded(h * max_len * d, 7), h, max_len, d);
        let vc = t3(&seeded(h * max_len * d, 8), h, max_len, d);
        let mut o = Tensor::zeros(vec![h, 1, d], DType::F32);
        gpu_ops.push((
            "attention_cached",
            stat_delta(&cuda, || {
                cuda.attention_cached(&q, &kc, &vc, &mut o, 1.0 / (d as f32).sqrt(), 4)
                    .unwrap();
            }),
        ));
    }

    // Ops that still fall back to CPU in this backport: each records exactly
    // one fallback.
    let mut fallback_ops: Vec<(&str, (usize, usize))> = Vec::new();
    {
        // vec_mat_q with no GPU weights loaded falls straight through to CPU.
        let (k, n_out) = (64usize, 32usize);
        let x = t1(&seeded(k, 9));
        let w = t2(&seeded(k * n_out, 10), k, n_out);
        let mut o = Tensor::zeros(vec![n_out], DType::F32);
        fallback_ops.push((
            "vec_mat_q",
            stat_delta(&cuda, || {
                cuda.vec_mat_q(&x, &w, &mut o).unwrap();
            }),
        ));
    }
    {
        // rope with a 3D layout the kernel does not handle falls back to CPU.
        let mut q = t3(&seeded(2 * 2 * 16, 11), 2, 2, 16);
        let mut k = t3(&seeded(2 * 2 * 16, 12), 2, 2, 16);
        fallback_ops.push((
            "rope(complex)",
            stat_delta(&cuda, || {
                cuda.rope(&mut q, &mut k, 0, 10_000.0, 1.0, false).unwrap();
            }),
        ));
    }

    println!("\n-- ops running on GPU (expect hits=1, fallbacks=0) --");
    for (name, (hits, fb)) in &gpu_ops {
        println!("  {name:<16} hits+={hits} fallbacks+={fb}");
    }
    println!("\n-- ops falling back to CPU (expect hits=0, fallbacks=1) --");
    for (name, (hits, fb)) in &fallback_ops {
        println!("  {name:<16} hits+={hits} fallbacks+={fb}");
    }

    // Step 1.6 accounting: each GPU-executed op records exactly one hit and no
    // fallback; each CPU-fallback op records exactly one fallback and no hit.
    for (name, (hits, fb)) in &gpu_ops {
        assert_eq!(
            (*hits, *fb),
            (1, 0),
            "GPU op {name}: expected exactly one recorded hit and no fallback"
        );
    }
    for (name, (hits, fb)) in &fallback_ops {
        assert_eq!(
            (*hits, *fb),
            (0, 1),
            "CPU-fallback op {name}: expected exactly one recorded fallback and no \
             hit. If this failed with (1, 0), the op moved to GPU — update this \
             baseline assertion."
        );
    }
}

#[test]
fn gpu_per_op_roundtrip_timing() {
    let cuda = match CudaBackend::new() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("SKIP: CUDA backend unavailable: {e}");
            return;
        }
    };
    if !cuda.is_available() {
        eprintln!("SKIP: CUDA reports not available");
        return;
    }

    // Time a repeated single-op loop. Each iteration currently pays a full
    // host->device upload + kernel + device->host download. This is the
    // number Req 2.3 (resident intermediates) must beat.
    let n = 4096usize;
    let ta = t1(&seeded(n, 1));
    let w = t1(&seeded(n, 2));
    let iters = 2000usize;

    // warmup (kernel load, allocator warmup)
    {
        let mut o = Tensor::zeros(vec![n], DType::F32);
        for _ in 0..50 {
            cuda.rms_norm(&ta, &w, 1e-5, &mut o).unwrap();
        }
    }

    let mut o = Tensor::zeros(vec![n], DType::F32);
    let start = Instant::now();
    for _ in 0..iters {
        cuda.rms_norm(&ta, &w, 1e-5, &mut o).unwrap();
    }
    let elapsed = start.elapsed();
    let per_op_us = elapsed.as_secs_f64() * 1e6 / iters as f64;

    println!("\n=== Step 0.2 GPU per-op round-trip timing ===");
    println!("device: {}", cuda.device_name());
    println!(
        "rms_norm[n={n}] x{iters}: {:.3} ms total, {per_op_us:.2} us/op",
        elapsed.as_secs_f64() * 1e3
    );
    println!("(per-op includes host<->device round-trip; Req 2.3 target: reduce this)\n");

    // Sanity only — timing is hardware-dependent, not a gate.
    assert!(per_op_us > 0.0);
}
