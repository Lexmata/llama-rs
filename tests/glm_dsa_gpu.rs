//! CUDA tests for GLM-5.2 DSA (phase 6c): kernel-level numeric checks against
//! CPU references, then GPU DSA-on/DSA-off parity through the fused forward.
//!
//! Every test is `#[cfg(feature = "cuda")]` and needs a real device; run with
//! `cargo test --release --features cuda --test glm_dsa_gpu`.
//!
//! ## Selection-reuse coverage requires `--features diagnostics`
//!
//! `gpu_shared_layers_reuse_exactly_and_never_a_stale_selection` is the only
//! test here that can tell a `Shared` layer reusing the previous `Full`
//! layer's selection apart from one that recomputes, goes dense, or picks up
//! a selection left over from an earlier token — the logit vector moves in
//! all four cases, but not in a direction any assertion can name. It reads
//! `DSA_SELECTION_REUSE_COUNT`, a counter that does not exist in the
//! compiled lib unless `debug_assertions` or the `diagnostics` feature is
//! active (an integration test compiles the lib WITHOUT `cfg(test)`, so the
//! `#[cfg(any(debug_assertions, feature = "diagnostics"))]` gate on the test
//! is load-bearing for linking — do not remove it). Run this file as:
//!
//!   `cargo test --release --features cuda,diagnostics --test glm_dsa_gpu`
//!
//! A plain `--features cuda` run reports the rest of the file passing while
//! silently compiling out every check that the GPU reuses selections at all.
//!
//! ## `process_tokens` batching oracles (GLM-5.2 phase 6d)
//!
//! `gpu_batched_*` are the equivalence oracles (and the pass-count check)
//! for the multi-token batching refactor. Run just these with:
//!
//!   `cargo test --release --features cuda,diagnostics --test glm_dsa_gpu gpu_batched_`
//!
//! The pass-count test additionally needs `debug_assertions` or
//! `--features diagnostics` to exist at all (same gate as the DSA reuse
//! counter above).

#![cfg(feature = "cuda")]

mod common;

use llama_rs::backend::cuda::kernels::CudaKernels;
use std::sync::Arc;

/// ReLU-gated multi-head MQA score, the CPU formula from `model::dsa`:
/// `I_{t,s} = sum_j w_j * ReLU(q_j . k_s)`.
fn cpu_scores(
    q: &[f32],
    keys: &[f32],
    w: &[f32],
    kv_len: usize,
    h_i: usize,
    d_i: usize,
) -> Vec<f32> {
    (0..kv_len)
        .map(|s| {
            let k = &keys[s * d_i..s * d_i + d_i];
            (0..h_i)
                .map(|j| {
                    let qj = &q[j * d_i..j * d_i + d_i];
                    let dot: f32 = qj.iter().zip(k).map(|(a, b)| a * b).sum();
                    w[j] * dot.max(0.0)
                })
                .sum()
        })
        .collect()
}

#[test]
fn dsa_scores_kernel_matches_cpu_reference() {
    let ctx = cudarc::driver::CudaContext::new(0).expect("CUDA device required");
    let stream = ctx.default_stream();
    let kernels = CudaKernels::new(Arc::clone(&ctx)).unwrap();

    let (h_i, d_i, kv_len) = (4usize, 8usize, 37usize);
    let q: Vec<f32> = (0..h_i * d_i).map(|i| ((i as f32) * 0.37).sin()).collect();
    let keys: Vec<f32> = (0..kv_len * d_i)
        .map(|i| ((i as f32) * 0.11).cos())
        .collect();
    // Mixed-sign gates so the ReLU and the gate sign both matter.
    let w: Vec<f32> = (0..h_i)
        .map(|j| if j % 2 == 0 { 1.5 } else { -0.75 })
        .collect();

    let d_q = stream.clone_htod(&q).unwrap();
    let d_keys = stream.clone_htod(&keys).unwrap();
    let d_w = stream.clone_htod(&w).unwrap();
    let mut d_scores = stream.alloc_zeros::<f32>(kv_len).unwrap();

    let cfg = cudarc::driver::LaunchConfig::for_num_elems(kv_len as u32);
    llama_rs::launch_kernel!(
        stream,
        kernels.dsa_scores,
        cfg,
        &d_q,
        &d_keys,
        &d_w,
        &mut d_scores,
        &(kv_len as i32),
        &(h_i as i32),
        &(d_i as i32)
    )
    .unwrap();

    let got = stream.clone_dtoh(&d_scores).unwrap();
    let want = cpu_scores(&q, &keys, &w, kv_len, h_i, d_i);
    for (s, (g, e)) in got.iter().zip(want.iter()).enumerate() {
        assert!((g - e).abs() < 1e-4, "score[{s}]: gpu={g} cpu={e}");
    }
}

/// GLM-5.2 phase 6d, Task 2: byte-identity check for the `_rows` kernels at
/// `n_rows == 1`, launched directly against `CudaKernels` with no
/// `process_tokens` in between.
///
/// This is the enforcement mechanism the "every kernel is required to be
/// byte-identical to its single-row twin at n_rows == 1" doc comments
/// actually rest on — NOT `gpu_batched_t1_is_byte_identical_to_single_token`
/// below, whose two sides (`process_tokens(&[TOKEN], ..)` and
/// `GpuInference::forward(TOKEN)`) both bottom out in the exact same
/// `process_tokens` call. That test is a real (if weak) smoke check that the
/// public T=1 path doesn't panic or return the wrong shape, but it re-runs
/// identical code on both sides and so cannot detect a change to a kernel's
/// arithmetic — only a test that launches the plain and the `_rows` kernel
/// independently, as this one does, can.
#[test]
fn rms_norm_fused_rows_matches_rms_norm_fused_at_one_row() {
    let ctx = cudarc::driver::CudaContext::new(0).expect("CUDA device required");
    let stream = ctx.default_stream();
    let kernels = CudaKernels::new(Arc::clone(&ctx)).unwrap();

    let n = 37usize;
    let x: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.19).sin()).collect();
    let weight: Vec<f32> = (0..n).map(|i| 1.0 + (i as f32) * 0.01).collect();
    let eps = 1e-5f32;

    let d_x = stream.clone_htod(&x).unwrap();
    let d_weight = stream.clone_htod(&weight).unwrap();

    // The plain kernel: what `GpuOnlyInference` (Qwen3Next/Gemma/etc.) and
    // `mod.rs`'s CudaBackend still launch directly.
    let mut d_out_plain = stream.alloc_zeros::<f32>(n).unwrap();
    let cfg = cudarc::driver::LaunchConfig {
        grid_dim: (1, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 256 * 4,
    };
    llama_rs::launch_kernel!(
        stream,
        kernels.rms_norm_fused,
        cfg,
        &d_x,
        &d_weight,
        &mut d_out_plain,
        &eps,
        &(n as i32)
    )
    .unwrap();

    // The row-batched kernel at n_rows == 1, offsets 0 — the exact shape
    // `rms_norm_gpu` (the single-row wrapper) launches.
    let mut d_out_rows = stream.alloc_zeros::<f32>(n).unwrap();
    llama_rs::launch_kernel!(
        stream,
        kernels.rms_norm_fused_rows,
        cfg,
        &d_x,
        &d_weight,
        &mut d_out_rows,
        &eps,
        &(n as i32),
        &0i32,
        &0i32,
        &1i32
    )
    .unwrap();

    let plain = stream.clone_dtoh(&d_out_plain).unwrap();
    let rows = stream.clone_dtoh(&d_out_rows).unwrap();
    assert_eq!(
        plain, rows,
        "rms_norm_fused_rows(.., 0, 0, 1) must be byte-identical to rms_norm_fused"
    );
}

/// See [`rms_norm_fused_rows_matches_rms_norm_fused_at_one_row`] — same
/// direct kernel-vs-kernel check, for the matmul side of `linear_gpu_rows`.
#[test]
fn vec_mat_f32_rows_matches_vec_mat_f32_at_one_row() {
    let ctx = cudarc::driver::CudaContext::new(0).expect("CUDA device required");
    let stream = ctx.default_stream();
    let kernels = CudaKernels::new(Arc::clone(&ctx)).unwrap();

    let (k, n) = (23usize, 17usize);
    let vec: Vec<f32> = (0..k).map(|i| ((i as f32) * 0.31).cos()).collect();
    // Column-major [k, n], matching `vec_mat_f32`'s documented layout.
    let mat: Vec<f32> = (0..k * n).map(|i| ((i as f32) * 0.07).sin()).collect();

    let d_vec = stream.clone_htod(&vec).unwrap();
    let d_mat = stream.clone_htod(&mat).unwrap();

    let mut d_out_plain = stream.alloc_zeros::<f32>(n).unwrap();
    let cfg = cudarc::driver::LaunchConfig {
        grid_dim: (n.div_ceil(256) as u32, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    llama_rs::launch_kernel!(
        stream,
        kernels.vec_mat_f32,
        cfg,
        &d_vec,
        &d_mat,
        &mut d_out_plain,
        &(k as i32),
        &(n as i32)
    )
    .unwrap();

    let mut d_out_rows = stream.alloc_zeros::<f32>(n).unwrap();
    llama_rs::launch_kernel!(
        stream,
        kernels.vec_mat_f32_rows,
        cfg,
        &d_vec,
        &d_mat,
        &mut d_out_rows,
        &(k as i32),
        &(n as i32),
        &0i32,
        &0i32,
        &1i32
    )
    .unwrap();

    let plain = stream.clone_dtoh(&d_out_plain).unwrap();
    let rows = stream.clone_dtoh(&d_out_rows).unwrap();
    assert_eq!(
        plain, rows,
        "vec_mat_f32_rows(.., 0, 0, 1) must be byte-identical to vec_mat_f32"
    );
}

#[test]
fn dsa_rope_kernel_matches_cpu_interleaved_partial_rope() {
    let ctx = cudarc::driver::CudaContext::new(0).expect("CUDA device required");
    let stream = ctx.default_stream();
    let kernels = CudaKernels::new(Arc::clone(&ctx)).unwrap();

    let (rows, d_i, rope_dims, position) = (4usize, 8usize, 4usize, 5usize);
    let data: Vec<f32> = (0..rows * d_i).map(|i| ((i as f32) * 0.23).sin()).collect();
    let inv_freq: Vec<f32> = (0..rope_dims / 2)
        .map(|i| 1.0 / 10000f32.powf(2.0 * i as f32 / rope_dims as f32))
        .collect();

    // CPU reference: rotate interleaved pairs in the LAST rope_dims of each row.
    let mut want = data.clone();
    for r in 0..rows {
        let off = r * d_i + (d_i - rope_dims);
        for (i, &freq) in inv_freq.iter().enumerate() {
            let theta = position as f32 * freq;
            let (c, s) = (theta.cos(), theta.sin());
            let (x0, x1) = (want[off + 2 * i], want[off + 2 * i + 1]);
            want[off + 2 * i] = x0 * c - x1 * s;
            want[off + 2 * i + 1] = x0 * s + x1 * c;
        }
    }

    let mut d_data = stream.clone_htod(&data).unwrap();
    let d_inv = stream.clone_htod(&inv_freq).unwrap();
    let cfg = cudarc::driver::LaunchConfig {
        grid_dim: (rows as u32, 1, 1),
        block_dim: (1, 1, 1),
        shared_mem_bytes: 0,
    };
    llama_rs::launch_kernel!(
        stream,
        kernels.dsa_rope,
        cfg,
        &mut d_data,
        &d_inv,
        &(rows as i32),
        &(d_i as i32),
        &(rope_dims as i32),
        &(position as i32)
    )
    .unwrap();

    let got = stream.clone_dtoh(&d_data).unwrap();
    for (i, (g, e)) in got.iter().zip(want.iter()).enumerate() {
        assert!((g - e).abs() < 1e-5, "rope[{i}]: gpu={g} cpu={e}");
    }
}

/// `rope_dims > d_i` makes `dsa_rope`'s `(d_i - rope_dims)` offset negative in
/// `int` arithmetic, which would write *ahead* of `data` — out of bounds with no
/// fault. Host-side validation rejects that geometry (`validate_dsa_supported`),
/// and the kernel must additionally treat it as a no-op rather than corrupt
/// memory. Asserted by fencing the row buffer with sentinel padding on both
/// sides and requiring the whole allocation to come back untouched.
#[test]
fn dsa_rope_kernel_is_a_noop_when_rope_dims_exceeds_head_dim() {
    let ctx = cudarc::driver::CudaContext::new(0).expect("CUDA device required");
    let stream = ctx.default_stream();
    let kernels = CudaKernels::new(Arc::clone(&ctx)).unwrap();

    let (rows, d_i) = (3usize, 8usize);
    const PAD: usize = 16;
    // The kernel is handed a pointer PAD floats into the buffer, so a negative
    // offset lands inside the leading pad instead of outside the allocation —
    // which is what makes the corruption observable rather than UB.
    let buf: Vec<f32> = (0..PAD + rows * d_i + PAD)
        .map(|i| ((i as f32) * 0.31).sin())
        .collect();
    let inv_freq: Vec<f32> = (0..8).map(|i| 1.0 / (i as f32 + 1.0)).collect();

    let mut d_buf = stream.clone_htod(&buf).unwrap();
    let d_inv = stream.clone_htod(&inv_freq).unwrap();
    let cfg = cudarc::driver::LaunchConfig {
        grid_dim: (rows as u32, 1, 1),
        block_dim: (1, 1, 1),
        shared_mem_bytes: 0,
    };
    // rope_dims = d_i + 4: offset would be -4 floats per row. Scoped so the
    // mutable borrow of `d_buf` ends before the readback below.
    {
        let mut view = d_buf.slice_mut(PAD..PAD + rows * d_i);
        llama_rs::launch_kernel!(
            stream,
            kernels.dsa_rope,
            cfg,
            &mut view,
            &d_inv,
            &(rows as i32),
            &(d_i as i32),
            &((d_i + 4) as i32),
            &7i32
        )
        .unwrap();
    }

    let got = stream.clone_dtoh(&d_buf).unwrap();
    assert_eq!(
        got, buf,
        "rope_dims > d_i must leave the buffer (and its padding) completely untouched"
    );
}

/// An ODD `rope_dims` rotates `rope_dims / 2` interleaved pairs and leaves the
/// unpaired trailing dimension alone — the same thing `model::dsa`'s CPU twin
/// does (`inv_freq` is `rope_dims / 2` long), so parity is preserved. Pinned
/// here so the behavior is a checked contract rather than an accident of integer
/// division.
#[test]
fn dsa_rope_kernel_leaves_the_unpaired_dim_of_an_odd_rope_dims_alone() {
    let ctx = cudarc::driver::CudaContext::new(0).expect("CUDA device required");
    let stream = ctx.default_stream();
    let kernels = CudaKernels::new(Arc::clone(&ctx)).unwrap();

    let (rows, d_i, rope_dims, position) = (2usize, 8usize, 5usize, 3usize);
    let data: Vec<f32> = (0..rows * d_i).map(|i| ((i as f32) * 0.41).sin()).collect();
    let inv_freq: Vec<f32> = (0..rope_dims / 2)
        .map(|i| 1.0 / 10000f32.powf(2.0 * i as f32 / rope_dims as f32))
        .collect();

    // CPU reference: rotate the rope_dims/2 = 2 leading pairs of the rotary
    // slice; the 5th (unpaired) element stays as-is.
    let mut want = data.clone();
    for r in 0..rows {
        let off = r * d_i + (d_i - rope_dims);
        for (i, &freq) in inv_freq.iter().enumerate() {
            let theta = position as f32 * freq;
            let (c, s) = (theta.cos(), theta.sin());
            let (x0, x1) = (want[off + 2 * i], want[off + 2 * i + 1]);
            want[off + 2 * i] = x0 * c - x1 * s;
            want[off + 2 * i + 1] = x0 * s + x1 * c;
        }
    }

    let mut d_data = stream.clone_htod(&data).unwrap();
    let d_inv = stream.clone_htod(&inv_freq).unwrap();
    let cfg = cudarc::driver::LaunchConfig {
        grid_dim: (rows as u32, 1, 1),
        block_dim: (1, 1, 1),
        shared_mem_bytes: 0,
    };
    llama_rs::launch_kernel!(
        stream,
        kernels.dsa_rope,
        cfg,
        &mut d_data,
        &d_inv,
        &(rows as i32),
        &(d_i as i32),
        &(rope_dims as i32),
        &(position as i32)
    )
    .unwrap();

    let got = stream.clone_dtoh(&d_data).unwrap();
    for (i, (g, e)) in got.iter().zip(want.iter()).enumerate() {
        assert!((g - e).abs() < 1e-5, "rope[{i}]: gpu={g} cpu={e}");
    }
    // The unpaired trailing dim of each row must be bit-identical to the input.
    for r in 0..rows {
        let last = r * d_i + d_i - 1;
        assert_eq!(
            got[last], data[last],
            "row {r}: the unpaired trailing rope dim must be untouched"
        );
    }
}

#[test]
fn mla_attn_sparse_over_all_positions_equals_dense_mla_attn() {
    let ctx = cudarc::driver::CudaContext::new(0).expect("CUDA device required");
    let stream = ctx.default_stream();
    let kernels = CudaKernels::new(Arc::clone(&ctx)).unwrap();

    let (heads, qk_head, v_head, max_seq, position) = (2usize, 16usize, 16usize, 32usize, 9usize);
    let kv_len = position + 1;
    let q: Vec<f32> = (0..heads * qk_head)
        .map(|i| ((i as f32) * 0.13).sin())
        .collect();
    let k: Vec<f32> = (0..heads * max_seq * qk_head)
        .map(|i| ((i as f32) * 0.07).cos())
        .collect();
    let v: Vec<f32> = (0..heads * max_seq * v_head)
        .map(|i| ((i as f32) * 0.017).sin())
        .collect();
    let scale = 1.0f32 / (qk_head as f32).sqrt();

    let d_q = stream.clone_htod(&q).unwrap();
    let d_k = stream.clone_htod(&k).unwrap();
    let d_v = stream.clone_htod(&v).unwrap();
    let cfg = cudarc::driver::LaunchConfig {
        grid_dim: (heads as u32, 1, 1),
        block_dim: (1, 1, 1),
        shared_mem_bytes: 0,
    };

    let mut d_scores = stream.alloc_zeros::<f32>(heads * max_seq).unwrap();
    let mut d_dense = stream.alloc_zeros::<f32>(heads * v_head).unwrap();
    llama_rs::launch_kernel!(
        stream,
        kernels.mla_attn,
        cfg,
        &d_q,
        &d_k,
        &d_v,
        &mut d_scores,
        &mut d_dense,
        &scale,
        &(position as i32),
        &(heads as i32),
        &(qk_head as i32),
        &(v_head as i32),
        &(max_seq as i32)
    )
    .unwrap();
    let dense = stream.clone_dtoh(&d_dense).unwrap();

    // Selecting EVERY causal position must reproduce dense attention exactly
    // (same order, same arithmetic) — the transparency oracle for the kernel.
    let sel: Vec<i32> = (0..kv_len as i32).collect();
    let d_sel = stream.clone_htod(&sel).unwrap();
    let mut d_sparse = stream.alloc_zeros::<f32>(heads * v_head).unwrap();
    llama_rs::launch_kernel!(
        stream,
        kernels.mla_attn_sparse,
        cfg,
        &d_q,
        &d_k,
        &d_v,
        &mut d_scores,
        &mut d_sparse,
        &d_sel,
        &(kv_len as i32),
        &scale,
        &(heads as i32),
        &(qk_head as i32),
        &(v_head as i32),
        &(max_seq as i32)
    )
    .unwrap();
    let sparse = stream.clone_dtoh(&d_sparse).unwrap();
    assert_eq!(
        sparse, dense,
        "full selection must be bit-identical to dense"
    );

    // A strict subset must change the result (sparsity genuinely engages).
    let sub: Vec<i32> = (0..kv_len as i32).step_by(2).collect();
    let d_sub = stream.clone_htod(&sub).unwrap();
    let mut d_subset = stream.alloc_zeros::<f32>(heads * v_head).unwrap();
    llama_rs::launch_kernel!(
        stream,
        kernels.mla_attn_sparse,
        cfg,
        &d_q,
        &d_k,
        &d_v,
        &mut d_scores,
        &mut d_subset,
        &d_sub,
        &(sub.len() as i32),
        &scale,
        &(heads as i32),
        &(qk_head as i32),
        &(v_head as i32),
        &(max_seq as i32)
    )
    .unwrap();
    let subset = stream.clone_dtoh(&d_subset).unwrap();
    assert_ne!(
        subset, dense,
        "a strict subset must not equal dense attention"
    );
}

/// Degenerate selections must not produce NaN/garbage or read past the caches.
///
/// - `sel_len == 0` divided by a zero softmax denominator before the guard,
///   giving `inf * 0` per value dim.
/// - An out-of-range `sel[i]` indexed the key/value caches past `max_seq`
///   (silent garbage read, or a fault).
///
/// Neither is reachable through `dsa_select_rows` today, which is exactly why they
/// need a direct kernel-level test: nothing else would notice a regression.
#[test]
fn mla_attn_sparse_handles_empty_and_out_of_range_selections() {
    let ctx = cudarc::driver::CudaContext::new(0).expect("CUDA device required");
    let stream = ctx.default_stream();
    let kernels = CudaKernels::new(Arc::clone(&ctx)).unwrap();

    let (heads, qk_head, v_head, max_seq) = (2usize, 16usize, 16usize, 32usize);
    let q: Vec<f32> = (0..heads * qk_head)
        .map(|i| ((i as f32) * 0.13).sin())
        .collect();
    let k: Vec<f32> = (0..heads * max_seq * qk_head)
        .map(|i| ((i as f32) * 0.07).cos())
        .collect();
    let v: Vec<f32> = (0..heads * max_seq * v_head)
        .map(|i| ((i as f32) * 0.017).sin())
        .collect();
    let scale = 1.0f32 / (qk_head as f32).sqrt();

    let d_q = stream.clone_htod(&q).unwrap();
    let d_k = stream.clone_htod(&k).unwrap();
    let d_v = stream.clone_htod(&v).unwrap();
    let cfg = cudarc::driver::LaunchConfig {
        grid_dim: (heads as u32, 1, 1),
        block_dim: (1, 1, 1),
        shared_mem_bytes: 0,
    };
    let mut d_scores = stream.alloc_zeros::<f32>(heads * max_seq).unwrap();

    // `sel_len` is passed separately from the buffer so the empty case can hand
    // the kernel a real (non-zero-sized) allocation with a length of 0.
    let run =
        |sel: &[i32], sel_len: usize, d_scores: &mut cudarc::driver::CudaSlice<f32>| -> Vec<f32> {
            let d_sel = stream.clone_htod(&sel.to_vec()).unwrap();
            // Non-zero fill, so "output was zeroed" is a real observation rather
            // than the allocator's initial state.
            let mut d_out = stream.clone_htod(&vec![7.0f32; heads * v_head]).unwrap();
            llama_rs::launch_kernel!(
                stream,
                kernels.mla_attn_sparse,
                cfg,
                &d_q,
                &d_k,
                &d_v,
                d_scores,
                &mut d_out,
                &d_sel,
                &(sel_len as i32),
                &scale,
                &(heads as i32),
                &(qk_head as i32),
                &(v_head as i32),
                &(max_seq as i32)
            )
            .unwrap();
            stream.clone_dtoh(&d_out).unwrap()
        };

    // Empty selection: all-zero output, no NaN/inf. The buffer holds valid
    // indices the kernel must not look at, so a missing `sel_len <= 0` guard
    // shows up as a non-zero result rather than a crash.
    let empty = run(&[0, 1, 2], 0, &mut d_scores);
    assert!(
        empty.iter().all(|x| *x == 0.0),
        "an empty selection must zero the output, got {empty:?}"
    );

    // Every index out of range (negative and >= max_seq): also all-zero.
    let bad = [-1, max_seq as i32, max_seq as i32 + 100];
    let all_bad = run(&bad, bad.len(), &mut d_scores);
    assert!(
        all_bad.iter().all(|x| *x == 0.0),
        "a fully out-of-range selection must zero the output, got {all_bad:?}"
    );

    // Mixed: the out-of-range entries must be ignored entirely, leaving exactly
    // the result of the valid subset alone.
    let valid_only = run(&[0, 3, 5], 3, &mut d_scores);
    let mixed = [-1, 0, 3, max_seq as i32, 5, max_seq as i32 * 2];
    let padded = run(&mixed, mixed.len(), &mut d_scores);
    assert_eq!(
        padded, valid_only,
        "out-of-range selections must be dropped, not weighted"
    );
    assert!(
        valid_only.iter().all(|x| x.is_finite()),
        "valid subset output must be finite, got {valid_only:?}"
    );
}

/// GLM-5.2 phase 6d, Task 3: byte-identity check for `mla_rope_write_rows`
/// at `n_rows == 1`, launched directly with no `process_tokens` in between —
/// same enforcement mechanism as
/// `rms_norm_fused_rows_matches_rms_norm_fused_at_one_row` in Task 2. Fails
/// if `mla_rope_write_rows`'s per-row indexing (`actual_row = row_offset +
/// row`) drifts from the plain kernel's implicit row-0-only addressing, or
/// if the rotation/cache-write arithmetic itself changes.
#[test]
fn mla_rope_write_rows_matches_mla_rope_write_at_one_row() {
    let ctx = cudarc::driver::CudaContext::new(0).expect("CUDA device required");
    let stream = ctx.default_stream();
    let kernels = CudaKernels::new(Arc::clone(&ctx)).unwrap();

    let (heads, qk_nope, qk_rope, v_head, max_seq, kv_lora, position) =
        (3usize, 5usize, 4usize, 6usize, 16usize, 8usize, 7usize);
    let qk_head = qk_nope + qk_rope;
    let mscale = 1.07f32;

    let q0: Vec<f32> = (0..heads * qk_head)
        .map(|i| ((i as f32) * 0.11).sin())
        .collect();
    let kva: Vec<f32> = (0..kv_lora + qk_rope)
        .map(|i| ((i as f32) * 0.23).cos())
        .collect();
    let kvb: Vec<f32> = (0..heads * (qk_nope + v_head))
        .map(|i| ((i as f32) * 0.31).sin())
        .collect();
    let inv_freq: Vec<f32> = (0..qk_rope / 2)
        .map(|i| 1.0 / 10000f32.powf(2.0 * i as f32 / qk_rope as f32))
        .collect();

    let d_inv_freq = stream.clone_htod(&inv_freq).unwrap();

    // Plain kernel: what the per-row loop launched before Task 3.
    let mut d_q_plain = stream.clone_htod(&q0).unwrap();
    let d_kva = stream.clone_htod(&kva).unwrap();
    let d_kvb = stream.clone_htod(&kvb).unwrap();
    let mut d_kc_plain = stream
        .alloc_zeros::<f32>(heads * max_seq * qk_head)
        .unwrap();
    let mut d_vc_plain = stream.alloc_zeros::<f32>(heads * max_seq * v_head).unwrap();
    let cfg = cudarc::driver::LaunchConfig {
        grid_dim: (heads as u32, 1, 1),
        block_dim: (1, 1, 1),
        shared_mem_bytes: 0,
    };
    llama_rs::launch_kernel!(
        stream,
        kernels.mla_rope_write,
        cfg,
        &mut d_q_plain,
        &d_kva,
        &d_kvb,
        &mut d_kc_plain,
        &mut d_vc_plain,
        &d_inv_freq,
        &mscale,
        &(position as i32),
        &(heads as i32),
        &(qk_nope as i32),
        &(qk_rope as i32),
        &(v_head as i32),
        &(max_seq as i32),
        &(kv_lora as i32)
    )
    .unwrap();

    // Row-batched kernel at n_rows == 1, row_offset == 0, position from a
    // device array — the exact shape a real `process_tokens` call launches.
    let mut d_q_rows = stream.clone_htod(&q0).unwrap();
    let mut d_kc_rows = stream
        .alloc_zeros::<f32>(heads * max_seq * qk_head)
        .unwrap();
    let mut d_vc_rows = stream.alloc_zeros::<f32>(heads * max_seq * v_head).unwrap();
    let d_positions = stream.clone_htod(&[position as i32]).unwrap();
    llama_rs::launch_kernel!(
        stream,
        kernels.mla_rope_write_rows,
        cfg,
        &mut d_q_rows,
        &d_kva,
        &d_kvb,
        &mut d_kc_rows,
        &mut d_vc_rows,
        &d_inv_freq,
        &mscale,
        &d_positions,
        &(heads as i32),
        &(qk_nope as i32),
        &(qk_rope as i32),
        &(v_head as i32),
        &(max_seq as i32),
        &(kv_lora as i32),
        &0i32,
        &1i32
    )
    .unwrap();

    assert_eq!(
        stream.clone_dtoh(&d_q_plain).unwrap(),
        stream.clone_dtoh(&d_q_rows).unwrap(),
        "mla_rope_write_rows(.., 0, 1) must roundtrip q identically to mla_rope_write"
    );
    assert_eq!(
        stream.clone_dtoh(&d_kc_plain).unwrap(),
        stream.clone_dtoh(&d_kc_rows).unwrap(),
        "mla_rope_write_rows(.., 0, 1) must write the K cache identically to mla_rope_write"
    );
    assert_eq!(
        stream.clone_dtoh(&d_vc_plain).unwrap(),
        stream.clone_dtoh(&d_vc_rows).unwrap(),
        "mla_rope_write_rows(.., 0, 1) must write the V cache identically to mla_rope_write"
    );
}

/// See [`mla_rope_write_rows_matches_mla_rope_write_at_one_row`] — same
/// kernel-vs-kernel check, for `mla_attn_rows` against dense `mla_attn`.
#[test]
fn mla_attn_rows_matches_mla_attn_at_one_row() {
    let ctx = cudarc::driver::CudaContext::new(0).expect("CUDA device required");
    let stream = ctx.default_stream();
    let kernels = CudaKernels::new(Arc::clone(&ctx)).unwrap();

    let (heads, qk_head, v_head, max_seq, position) = (2usize, 16usize, 16usize, 32usize, 11usize);
    let q: Vec<f32> = (0..heads * qk_head)
        .map(|i| ((i as f32) * 0.13).sin())
        .collect();
    let k: Vec<f32> = (0..heads * max_seq * qk_head)
        .map(|i| ((i as f32) * 0.07).cos())
        .collect();
    let v: Vec<f32> = (0..heads * max_seq * v_head)
        .map(|i| ((i as f32) * 0.017).sin())
        .collect();
    let scale = 1.0f32 / (qk_head as f32).sqrt();

    let d_q = stream.clone_htod(&q).unwrap();
    let d_k = stream.clone_htod(&k).unwrap();
    let d_v = stream.clone_htod(&v).unwrap();
    let cfg = cudarc::driver::LaunchConfig {
        grid_dim: (heads as u32, 1, 1),
        block_dim: (1, 1, 1),
        shared_mem_bytes: 0,
    };

    let mut d_scores_plain = stream.alloc_zeros::<f32>(heads * max_seq).unwrap();
    let mut d_out_plain = stream.alloc_zeros::<f32>(heads * v_head).unwrap();
    llama_rs::launch_kernel!(
        stream,
        kernels.mla_attn,
        cfg,
        &d_q,
        &d_k,
        &d_v,
        &mut d_scores_plain,
        &mut d_out_plain,
        &scale,
        &(position as i32),
        &(heads as i32),
        &(qk_head as i32),
        &(v_head as i32),
        &(max_seq as i32)
    )
    .unwrap();

    let mut d_scores_rows = stream.alloc_zeros::<f32>(heads * max_seq).unwrap();
    let mut d_out_rows = stream.alloc_zeros::<f32>(heads * v_head).unwrap();
    let d_positions = stream.clone_htod(&[position as i32]).unwrap();
    llama_rs::launch_kernel!(
        stream,
        kernels.mla_attn_rows,
        cfg,
        &d_q,
        &d_k,
        &d_v,
        &mut d_scores_rows,
        &mut d_out_rows,
        &d_positions,
        &scale,
        &(heads as i32),
        &(qk_head as i32),
        &(v_head as i32),
        &(max_seq as i32),
        &0i32,
        &1i32
    )
    .unwrap();

    assert_eq!(
        stream.clone_dtoh(&d_out_plain).unwrap(),
        stream.clone_dtoh(&d_out_rows).unwrap(),
        "mla_attn_rows(.., 0, 1) must be byte-identical to mla_attn"
    );
}

/// See [`mla_rope_write_rows_matches_mla_rope_write_at_one_row`] — same
/// kernel-vs-kernel check, for `mla_attn_sparse_rows` against
/// `mla_attn_sparse`.
#[test]
fn mla_attn_sparse_rows_matches_mla_attn_sparse_at_one_row() {
    let ctx = cudarc::driver::CudaContext::new(0).expect("CUDA device required");
    let stream = ctx.default_stream();
    let kernels = CudaKernels::new(Arc::clone(&ctx)).unwrap();

    let (heads, qk_head, v_head, max_seq) = (2usize, 16usize, 16usize, 32usize);
    let q: Vec<f32> = (0..heads * qk_head)
        .map(|i| ((i as f32) * 0.13).sin())
        .collect();
    let k: Vec<f32> = (0..heads * max_seq * qk_head)
        .map(|i| ((i as f32) * 0.07).cos())
        .collect();
    let v: Vec<f32> = (0..heads * max_seq * v_head)
        .map(|i| ((i as f32) * 0.017).sin())
        .collect();
    let scale = 1.0f32 / (qk_head as f32).sqrt();
    let sel: Vec<i32> = vec![0, 2, 3, 5, 9];
    let sel_len = sel.len();

    let d_q = stream.clone_htod(&q).unwrap();
    let d_k = stream.clone_htod(&k).unwrap();
    let d_v = stream.clone_htod(&v).unwrap();
    let cfg = cudarc::driver::LaunchConfig {
        grid_dim: (heads as u32, 1, 1),
        block_dim: (1, 1, 1),
        shared_mem_bytes: 0,
    };

    // Plain kernel: `sel` sliced to exactly `sel_len` and passed as a scalar.
    let d_sel_plain = stream.clone_htod(&sel).unwrap();
    let mut d_scores_plain = stream.alloc_zeros::<f32>(heads * max_seq).unwrap();
    let mut d_out_plain = stream.alloc_zeros::<f32>(heads * v_head).unwrap();
    llama_rs::launch_kernel!(
        stream,
        kernels.mla_attn_sparse,
        cfg,
        &d_q,
        &d_k,
        &d_v,
        &mut d_scores_plain,
        &mut d_out_plain,
        &d_sel_plain,
        &(sel_len as i32),
        &scale,
        &(heads as i32),
        &(qk_head as i32),
        &(v_head as i32),
        &(max_seq as i32)
    )
    .unwrap();

    // Row-batched kernel: `sel` unsliced (row 0 at offset 0, same buffer
    // `DsaGpu::sel` uses), `sel_len` from a device array rather than a
    // scalar kernel argument.
    let mut sel_padded = vec![0i32; max_seq];
    sel_padded[..sel_len].copy_from_slice(&sel);
    let d_sel_rows = stream.clone_htod(&sel_padded).unwrap();
    let d_sel_lens = stream.clone_htod(&[sel_len as i32]).unwrap();
    let mut d_scores_rows = stream.alloc_zeros::<f32>(heads * max_seq).unwrap();
    let mut d_out_rows = stream.alloc_zeros::<f32>(heads * v_head).unwrap();
    llama_rs::launch_kernel!(
        stream,
        kernels.mla_attn_sparse_rows,
        cfg,
        &d_q,
        &d_k,
        &d_v,
        &mut d_scores_rows,
        &mut d_out_rows,
        &d_sel_rows,
        &d_sel_lens,
        &scale,
        &(heads as i32),
        &(qk_head as i32),
        &(v_head as i32),
        &(max_seq as i32),
        &0i32,
        &1i32
    )
    .unwrap();

    assert_eq!(
        stream.clone_dtoh(&d_out_plain).unwrap(),
        stream.clone_dtoh(&d_out_rows).unwrap(),
        "mla_attn_sparse_rows(.., 0, 1) must be byte-identical to mla_attn_sparse"
    );
}

/// GLM-5.2 phase 6d, Task 3 — the failure mode named in the task brief: a
/// batched `mla_attn_rows`/`mla_rope_write_rows` that attended using a
/// SHARED bound (e.g. every row using `positions[0]`, or `start_pos +
/// n_rows - 1`) instead of each row's OWN `positions[row_offset + row]`
/// would make every row but the last attend past its own position — finite,
/// plausible output, silently wrong. This only shows up with `n_rows > 1`
/// AND rows whose positions genuinely differ, which is exactly what this
/// test builds: two rows at far-apart positions (2 and 11), with the K/V
/// cache populated at every position up to 11 with clearly distinct,
/// nonzero values, so attending over the wrong number of positions changes
/// the softmax result rather than coincidentally matching.
///
/// The reference for each row is the plain single-row `mla_rope_write` +
/// `mla_attn` launched with THAT row's own position — the same per-row loop
/// `process_tokens` ran before Task 3 batched it. Confirmed to catch the
/// described bug: temporarily hardcoding `mla_attn_rows` to read
/// `positions[row_offset]` for every row (ignoring `row`) turns this test
/// red; reverting turns it back green.
#[test]
fn mla_rope_write_rows_and_mla_attn_rows_use_per_row_positions_not_a_shared_base() {
    let ctx = cudarc::driver::CudaContext::new(0).expect("CUDA device required");
    let stream = ctx.default_stream();
    let kernels = CudaKernels::new(Arc::clone(&ctx)).unwrap();

    let (heads, qk_nope, qk_rope, v_head, max_seq, kv_lora) =
        (2usize, 5usize, 4usize, 6usize, 32usize, 8usize);
    let qk_head = qk_nope + qk_rope;
    let mscale = 1.0f32;
    let positions = [2usize, 11usize];
    let scale = 1.0f32 / (qk_head as f32).sqrt();

    let inv_freq: Vec<f32> = (0..qk_rope / 2)
        .map(|i| 1.0 / 10000f32.powf(2.0 * i as f32 / qk_rope as f32))
        .collect();
    let d_inv_freq = stream.clone_htod(&inv_freq).unwrap();

    // Two rows' worth of q/kva/kvb inputs, deliberately distinct per row so a
    // row-index mixup (not just a position mixup) would also be caught.
    let q_rows: Vec<f32> = (0..2 * heads * qk_head)
        .map(|i| ((i as f32) * 0.11 + 0.4).sin())
        .collect();
    let kva_rows: Vec<f32> = (0..2 * (kv_lora + qk_rope))
        .map(|i| ((i as f32) * 0.23 + 1.1).cos())
        .collect();
    let kvb_rows: Vec<f32> = (0..2 * heads * (qk_nope + v_head))
        .map(|i| ((i as f32) * 0.31 + 0.7).sin())
        .collect();

    let rope_cfg = cudarc::driver::LaunchConfig {
        grid_dim: (heads as u32, 1, 1),
        block_dim: (1, 1, 1),
        shared_mem_bytes: 0,
    };

    // --- Reference: per-row loop with the plain scalar kernels, each row
    // using its OWN position — what process_tokens did before Task 3.
    let mut ref_q = stream.clone_htod(&q_rows).unwrap();
    let mut ref_kc = stream
        .alloc_zeros::<f32>(heads * max_seq * qk_head)
        .unwrap();
    let mut ref_vc = stream.alloc_zeros::<f32>(heads * max_seq * v_head).unwrap();
    // Seed the cache at every OTHER position too, so a wider-than-correct
    // causal window (the bug this test guards) reads real, nonzero, and
    // distinguishable data rather than the zero-initialized fill.
    let filler_k: Vec<f32> = (0..heads * max_seq * qk_head)
        .map(|i| ((i as f32) * 0.019 + 2.3).sin())
        .collect();
    let filler_v: Vec<f32> = (0..heads * max_seq * v_head)
        .map(|i| ((i as f32) * 0.029 + 3.1).cos())
        .collect();
    stream.memcpy_htod(&filler_k, &mut ref_kc).unwrap();
    stream.memcpy_htod(&filler_v, &mut ref_vc).unwrap();
    let ref_kva = stream.clone_htod(&kva_rows).unwrap();
    let ref_kvb = stream.clone_htod(&kvb_rows).unwrap();

    let mut ref_out = vec![0f32; 2 * heads * v_head];
    for (row, &position) in positions.iter().enumerate() {
        let q_off = row * heads * qk_head;
        let kva_off = row * (kv_lora + qk_rope);
        let kvb_off = row * heads * (qk_nope + v_head);
        llama_rs::launch_kernel!(
            stream,
            kernels.mla_rope_write,
            rope_cfg,
            &mut ref_q.slice_mut(q_off..q_off + heads * qk_head),
            &ref_kva.slice(kva_off..kva_off + kv_lora + qk_rope),
            &ref_kvb.slice(kvb_off..kvb_off + heads * (qk_nope + v_head)),
            &mut ref_kc,
            &mut ref_vc,
            &d_inv_freq,
            &mscale,
            &(position as i32),
            &(heads as i32),
            &(qk_nope as i32),
            &(qk_rope as i32),
            &(v_head as i32),
            &(max_seq as i32),
            &(kv_lora as i32)
        )
        .unwrap();

        let mut d_scores = stream.alloc_zeros::<f32>(heads * max_seq).unwrap();
        let mut d_out = stream.alloc_zeros::<f32>(heads * v_head).unwrap();
        llama_rs::launch_kernel!(
            stream,
            kernels.mla_attn,
            rope_cfg,
            &ref_q.slice(q_off..q_off + heads * qk_head),
            &ref_kc,
            &ref_vc,
            &mut d_scores,
            &mut d_out,
            &scale,
            &(position as i32),
            &(heads as i32),
            &(qk_head as i32),
            &(v_head as i32),
            &(max_seq as i32)
        )
        .unwrap();
        let out = stream.clone_dtoh(&d_out).unwrap();
        ref_out[row * heads * v_head..(row + 1) * heads * v_head].copy_from_slice(&out);
    }

    // --- Batched: ONE mla_rope_write_rows + ONE mla_attn_rows launch over
    // both rows, positions supplied as a device array.
    let mut batched_q = stream.clone_htod(&q_rows).unwrap();
    let d_kva_rows = stream.clone_htod(&kva_rows).unwrap();
    let d_kvb_rows = stream.clone_htod(&kvb_rows).unwrap();
    let mut batched_kc = stream
        .alloc_zeros::<f32>(heads * max_seq * qk_head)
        .unwrap();
    let mut batched_vc = stream.alloc_zeros::<f32>(heads * max_seq * v_head).unwrap();
    stream.memcpy_htod(&filler_k, &mut batched_kc).unwrap();
    stream.memcpy_htod(&filler_v, &mut batched_vc).unwrap();
    let d_positions = stream
        .clone_htod(&positions.iter().map(|&p| p as i32).collect::<Vec<_>>())
        .unwrap();

    let batched_rope_cfg = cudarc::driver::LaunchConfig {
        grid_dim: (heads as u32, 2, 1),
        block_dim: (1, 1, 1),
        shared_mem_bytes: 0,
    };
    llama_rs::launch_kernel!(
        stream,
        kernels.mla_rope_write_rows,
        batched_rope_cfg,
        &mut batched_q,
        &d_kva_rows,
        &d_kvb_rows,
        &mut batched_kc,
        &mut batched_vc,
        &d_inv_freq,
        &mscale,
        &d_positions,
        &(heads as i32),
        &(qk_nope as i32),
        &(qk_rope as i32),
        &(v_head as i32),
        &(max_seq as i32),
        &(kv_lora as i32),
        &0i32,
        &2i32
    )
    .unwrap();

    let mut batched_scores = stream.alloc_zeros::<f32>(2 * heads * max_seq).unwrap();
    let mut batched_out = stream.alloc_zeros::<f32>(2 * heads * v_head).unwrap();
    llama_rs::launch_kernel!(
        stream,
        kernels.mla_attn_rows,
        batched_rope_cfg,
        &batched_q,
        &batched_kc,
        &batched_vc,
        &mut batched_scores,
        &mut batched_out,
        &d_positions,
        &scale,
        &(heads as i32),
        &(qk_head as i32),
        &(v_head as i32),
        &(max_seq as i32),
        &0i32,
        &2i32
    )
    .unwrap();

    let batched = stream.clone_dtoh(&batched_out).unwrap();
    assert_eq!(
        batched, ref_out,
        "mla_attn_rows/mla_rope_write_rows must use each row's OWN position \
         from the device array, not a shared/derived bound — a row 0 result \
         that used row 1's (later) position would still be finite but wrong"
    );

    // GLM-5.2 phase 6d, Task 3 review finding I-1: the launch above always
    // uses `row_offset == 0`, at which `positions[row]` and
    // `positions[row_offset + row]` are the SAME formula for every row (row
    // == actual_row whenever row_offset == 0), so a `positions[row]` bug
    // would be indistinguishable from correct code no matter how many rows
    // that launch covers. Production reaches `row_offset != 0` whenever a
    // layer's attend splits into a dense run followed by a sparse run
    // (`process_tokens`'s run-grouping) — the second run starts at
    // `row_offset > 0`. This rebuilds the same two-row cache one row-write
    // call at a time — row 0 at `row_offset = 0` (already proven correct in
    // isolation by the `_at_one_row` oracle above), row 1 at
    // `row_offset = 1` (the one under test) — then attends row 1 ALONE at
    // `row_offset = 1, n_rows = 1`. There, `row` (blockIdx.y) is 0 while the
    // correct absolute row is 1: a kernel reading `positions[row]` would use
    // row 0's position (2) instead of row 1's (11).
    //
    // Output/scores buffers here are sized for TWO rows even though only
    // row 1 is launched: the kernel writes at `actual_row * stride`
    // (`actual_row == 1`), so a single-row-sized buffer would have the
    // write land past its end — a real bug in an earlier draft of this
    // test that produced an all-zero `row1_out` (the write missed the
    // buffer entirely) rather than a comparison failure.
    let mut row1_q = stream.clone_htod(&q_rows).unwrap();
    let mut row1_kc = stream
        .alloc_zeros::<f32>(heads * max_seq * qk_head)
        .unwrap();
    let mut row1_vc = stream.alloc_zeros::<f32>(heads * max_seq * v_head).unwrap();
    stream.memcpy_htod(&filler_k, &mut row1_kc).unwrap();
    stream.memcpy_htod(&filler_v, &mut row1_vc).unwrap();
    let row1_cfg = cudarc::driver::LaunchConfig {
        grid_dim: (heads as u32, 1, 1),
        block_dim: (1, 1, 1),
        shared_mem_bytes: 0,
    };
    for row_offset in 0..2usize {
        llama_rs::launch_kernel!(
            stream,
            kernels.mla_rope_write_rows,
            row1_cfg,
            &mut row1_q,
            &d_kva_rows,
            &d_kvb_rows,
            &mut row1_kc,
            &mut row1_vc,
            &d_inv_freq,
            &mscale,
            &d_positions,
            &(heads as i32),
            &(qk_nope as i32),
            &(qk_rope as i32),
            &(v_head as i32),
            &(max_seq as i32),
            &(kv_lora as i32),
            &(row_offset as i32),
            &1i32
        )
        .unwrap();
    }
    let mut row1_scores = stream.alloc_zeros::<f32>(2 * heads * max_seq).unwrap();
    let mut row1_out = stream.alloc_zeros::<f32>(2 * heads * v_head).unwrap();
    llama_rs::launch_kernel!(
        stream,
        kernels.mla_attn_rows,
        row1_cfg,
        &row1_q,
        &row1_kc,
        &row1_vc,
        &mut row1_scores,
        &mut row1_out,
        &d_positions,
        &scale,
        &(heads as i32),
        &(qk_head as i32),
        &(v_head as i32),
        &(max_seq as i32),
        &1i32,
        &1i32
    )
    .unwrap();
    let row1_result = stream.clone_dtoh(&row1_out).unwrap();
    assert_eq!(
        row1_result[heads * v_head..2 * heads * v_head],
        ref_out[heads * v_head..2 * heads * v_head],
        "mla_rope_write_rows/mla_attn_rows launched at row_offset = 1, \
         n_rows = 1 must reproduce row 1's reference output; a mismatch \
         means the kernel indexed by `row` (blockIdx.y) instead of \
         `row_offset + row` and silently read row 0's position/data instead"
    );
}

/// Same failure mode as
/// [`mla_rope_write_rows_and_mla_attn_rows_use_per_row_positions_not_a_shared_base`]
/// but for the sparse path: a batched `mla_attn_sparse_rows` that read a
/// single shared `sel_len` (or a single row's slice of `sel`) for every row
/// instead of `sel_lens[row_offset + row]` / row `row`'s own slice of `sel`
/// would make one row attend over the wrong selection — finite, plausible,
/// silently wrong. Two rows here carry deliberately different selections
/// (different lengths AND different indices) over a cache populated at
/// every position with distinct nonzero values, so a row using the other
/// row's selection changes the result rather than coincidentally matching.
#[test]
fn mla_attn_sparse_rows_uses_per_row_selections_not_a_shared_one() {
    let ctx = cudarc::driver::CudaContext::new(0).expect("CUDA device required");
    let stream = ctx.default_stream();
    let kernels = CudaKernels::new(Arc::clone(&ctx)).unwrap();

    let (heads, qk_head, v_head, max_seq) = (2usize, 16usize, 16usize, 32usize);
    let scale = 1.0f32 / (qk_head as f32).sqrt();
    let sels: [Vec<i32>; 2] = [vec![0, 2, 5], vec![1, 3, 4, 7, 9]];

    let q_rows: Vec<f32> = (0..2 * heads * qk_head)
        .map(|i| ((i as f32) * 0.13 + 0.4).sin())
        .collect();
    let k: Vec<f32> = (0..heads * max_seq * qk_head)
        .map(|i| ((i as f32) * 0.07).cos())
        .collect();
    let v: Vec<f32> = (0..heads * max_seq * v_head)
        .map(|i| ((i as f32) * 0.017).sin())
        .collect();

    let d_q = stream.clone_htod(&q_rows).unwrap();
    let d_k = stream.clone_htod(&k).unwrap();
    let d_v = stream.clone_htod(&v).unwrap();
    let cfg = cudarc::driver::LaunchConfig {
        grid_dim: (heads as u32, 1, 1),
        block_dim: (1, 1, 1),
        shared_mem_bytes: 0,
    };

    // --- Reference: per-row loop with the plain scalar kernel, each row
    // using its OWN selection.
    let mut ref_out = vec![0f32; 2 * heads * v_head];
    for (row, sel) in sels.iter().enumerate() {
        let q_off = row * heads * qk_head;
        let d_sel = stream.clone_htod(sel).unwrap();
        let mut d_scores = stream.alloc_zeros::<f32>(heads * max_seq).unwrap();
        let mut d_out = stream.alloc_zeros::<f32>(heads * v_head).unwrap();
        llama_rs::launch_kernel!(
            stream,
            kernels.mla_attn_sparse,
            cfg,
            &d_q.slice(q_off..q_off + heads * qk_head),
            &d_k,
            &d_v,
            &mut d_scores,
            &mut d_out,
            &d_sel,
            &(sel.len() as i32),
            &scale,
            &(heads as i32),
            &(qk_head as i32),
            &(v_head as i32),
            &(max_seq as i32)
        )
        .unwrap();
        let out = stream.clone_dtoh(&d_out).unwrap();
        ref_out[row * heads * v_head..(row + 1) * heads * v_head].copy_from_slice(&out);
    }

    // --- Batched: ONE mla_attn_sparse_rows launch over both rows. `sel` is
    // the unsliced [n_rows * max_seq] buffer (row r at r * max_seq, matching
    // `DsaGpu::sel`'s layout), `sel_lens` a device array of the two lengths.
    let mut sel_padded = vec![0i32; 2 * max_seq];
    for (row, sel) in sels.iter().enumerate() {
        sel_padded[row * max_seq..row * max_seq + sel.len()].copy_from_slice(sel);
    }
    let d_sel_rows = stream.clone_htod(&sel_padded).unwrap();
    let d_sel_lens = stream
        .clone_htod(&sels.iter().map(|s| s.len() as i32).collect::<Vec<_>>())
        .unwrap();
    let batched_cfg = cudarc::driver::LaunchConfig {
        grid_dim: (heads as u32, 2, 1),
        block_dim: (1, 1, 1),
        shared_mem_bytes: 0,
    };
    let mut batched_scores = stream.alloc_zeros::<f32>(2 * heads * max_seq).unwrap();
    let mut batched_out = stream.alloc_zeros::<f32>(2 * heads * v_head).unwrap();
    llama_rs::launch_kernel!(
        stream,
        kernels.mla_attn_sparse_rows,
        batched_cfg,
        &d_q,
        &d_k,
        &d_v,
        &mut batched_scores,
        &mut batched_out,
        &d_sel_rows,
        &d_sel_lens,
        &scale,
        &(heads as i32),
        &(qk_head as i32),
        &(v_head as i32),
        &(max_seq as i32),
        &0i32,
        &2i32
    )
    .unwrap();

    let batched = stream.clone_dtoh(&batched_out).unwrap();
    assert_eq!(
        batched, ref_out,
        "mla_attn_sparse_rows must use each row's OWN sel/sel_len, not a \
         shared one — a row using the other row's selection would still be \
         finite but wrong"
    );

    // GLM-5.2 phase 6d, Task 3 review finding I-1: the launch above always
    // uses `row_offset == 0`, so `sel_lens[row]`/`sel + row * max_seq`
    // (ignoring `row_offset`) would happen to equal the correct
    // `sel_lens[row_offset + row]`/`sel + (row_offset + row) * max_seq`
    // there and go undetected. Production reaches `row_offset != 0` for the
    // sparse run whenever a layer's attend splits into a dense run followed
    // by a sparse run. This launches row 1 ALONE at `row_offset = 1,
    // n_rows = 1`: `row` (blockIdx.y) is 0 while the correct absolute row
    // is 1, so a kernel reading `sel_lens[row]`/`sel[row * max_seq + i]`
    // would read row 0's (shorter, different-index) selection instead.
    let row1_cfg = cudarc::driver::LaunchConfig {
        grid_dim: (heads as u32, 1, 1),
        block_dim: (1, 1, 1),
        shared_mem_bytes: 0,
    };
    // Sized for TWO rows even though only row 1 is launched: the kernel
    // writes at `actual_row * stride` (`actual_row == 1` here), so a
    // single-row-sized buffer would have the write land past its end
    // rather than into `row1_out` — an earlier draft of this test had
    // exactly that bug and produced an all-zero result instead of a
    // comparison failure.
    let mut row1_scores = stream.alloc_zeros::<f32>(2 * heads * max_seq).unwrap();
    let mut row1_out = stream.alloc_zeros::<f32>(2 * heads * v_head).unwrap();
    llama_rs::launch_kernel!(
        stream,
        kernels.mla_attn_sparse_rows,
        row1_cfg,
        &d_q,
        &d_k,
        &d_v,
        &mut row1_scores,
        &mut row1_out,
        &d_sel_rows,
        &d_sel_lens,
        &scale,
        &(heads as i32),
        &(qk_head as i32),
        &(v_head as i32),
        &(max_seq as i32),
        &1i32,
        &1i32
    )
    .unwrap();
    let row1_result = stream.clone_dtoh(&row1_out).unwrap();
    assert_eq!(
        row1_result[heads * v_head..2 * heads * v_head],
        ref_out[heads * v_head..2 * heads * v_head],
        "mla_attn_sparse_rows launched at row_offset = 1, n_rows = 1 must \
         reproduce row 1's reference output; a mismatch means the kernel \
         indexed `sel`/`sel_lens` by `row` (blockIdx.y) instead of \
         `row_offset + row` and silently read row 0's selection instead"
    );
}

/// GLM-5.2 phase 6d, Task 4 — see
/// [`rms_norm_fused_rows_matches_rms_norm_fused_at_one_row`] for why a
/// kernel-vs-kernel check is the only thing that can pin a `_rows` kernel's
/// arithmetic to its single-row twin. This one covers `dsa_rope_rows`
/// against `dsa_rope`, with `rows_per_token > 1` so the two nested strides
/// (batch row, then head row within the token) both have to be right.
///
/// Run over three `(rope_dims, d_i)` geometries, because `dsa_rope_rows` is
/// the twin production launches and it carries two guards whose absence is
/// silent on a GPU:
///
/// * `(6, 8)` — the ordinary even case;
/// * `(5, 8)` — an ODD `rope_dims`, where the unpaired trailing dimension is
///   deliberately left unrotated (`inv_freq` is only `rope_dims / 2` long,
///   and `model::dsa`'s CPU twin does the same);
/// * `(10, 8)` — `rope_dims > d_i`, which the `if (rope_dims > d_i) return;`
///   guard turns into a no-op. Without it, `d_i - rope_dims` is negative and
///   the kernel writes AHEAD of `data` — out of bounds with no fault
///   reported. The scalar `dsa_rope` has dedicated tests for both degenerate
///   cases; before this loop existed, the `_rows` twin had none, and deleting
///   its guard would have been caught by nothing.
#[test]
fn dsa_rope_rows_matches_dsa_rope_at_one_row() {
    let ctx = cudarc::driver::CudaContext::new(0).expect("CUDA device required");
    let stream = ctx.default_stream();
    let kernels = CudaKernels::new(Arc::clone(&ctx)).unwrap();

    let (rows_per_token, position) = (3usize, 5usize);
    for (rope_dims, d_i) in [(6usize, 8usize), (5, 8), (10, 8)] {
        let data: Vec<f32> = (0..rows_per_token * d_i)
            .map(|i| ((i as f32) * 0.29).sin())
            .collect();
        let inv_freq: Vec<f32> = (0..rope_dims / 2)
            .map(|i| 1.0 / 10000f32.powf(2.0 * i as f32 / rope_dims as f32))
            .collect();
        let d_inv = stream.clone_htod(&inv_freq).unwrap();
        let cfg = cudarc::driver::LaunchConfig {
            grid_dim: (rows_per_token as u32, 1, 1),
            block_dim: (1, 1, 1),
            shared_mem_bytes: 0,
        };

        let mut d_plain = stream.clone_htod(&data).unwrap();
        llama_rs::launch_kernel!(
            stream,
            kernels.dsa_rope,
            cfg,
            &mut d_plain,
            &d_inv,
            &(rows_per_token as i32),
            &(d_i as i32),
            &(rope_dims as i32),
            &(position as i32)
        )
        .unwrap();

        // The batched twin takes the position from a DEVICE ARRAY indexed by
        // `row_offset + blockIdx.y`, never a scalar.
        let d_positions = stream.clone_htod(&[position as i32]).unwrap();
        let mut d_rows = stream.clone_htod(&data).unwrap();
        llama_rs::launch_kernel!(
            stream,
            kernels.dsa_rope_rows,
            cfg,
            &mut d_rows,
            &d_inv,
            &(rows_per_token as i32),
            &(d_i as i32),
            &(rope_dims as i32),
            &d_positions,
            &0i32,
            &1i32
        )
        .unwrap();

        let plain = stream.clone_dtoh(&d_plain).unwrap();
        let rows = stream.clone_dtoh(&d_rows).unwrap();
        assert_eq!(
            plain, rows,
            "dsa_rope_rows(.., 0, 1) must be byte-identical to dsa_rope at \
             rope_dims = {rope_dims}, d_i = {d_i}"
        );
        // Pin what each geometry is actually FOR, so a future edit that
        // makes one of them stop being degenerate fails loudly instead of
        // quietly turning into a third copy of the even case.
        if rope_dims > d_i {
            assert_eq!(
                rows, data,
                "rope_dims > d_i must be a no-op in dsa_rope_rows; anything \
                 else means the guard is gone and the kernel wrote at a \
                 negative offset, ahead of its own buffer"
            );
        } else {
            assert_ne!(
                rows, data,
                "rope_dims = {rope_dims}, d_i = {d_i} must actually rotate \
                 something, or this case proves nothing"
            );
            if rope_dims % 2 == 1 {
                assert_eq!(
                    rows[d_i - 1],
                    data[d_i - 1],
                    "an odd rope_dims must leave the unpaired trailing \
                     dimension of each row alone, matching model::dsa"
                );
            }
        }
    }
}

/// See [`dsa_rope_rows_matches_dsa_rope_at_one_row`] — same kernel-vs-kernel
/// check, for `dsa_scores_rows` against `dsa_scores`. The whole `max_seq`-wide
/// score row is compared, not just the live prefix: both buffers start zeroed,
/// so a batched kernel that wrote past its row's own `kv_len` would show up
/// here rather than being masked by the host slice.
#[test]
fn dsa_scores_rows_matches_dsa_scores_at_one_row() {
    let ctx = cudarc::driver::CudaContext::new(0).expect("CUDA device required");
    let stream = ctx.default_stream();
    let kernels = CudaKernels::new(Arc::clone(&ctx)).unwrap();

    let (h_i, d_i, max_seq, position) = (4usize, 8usize, 48usize, 20usize);
    let kv_len = position + 1;
    let q: Vec<f32> = (0..h_i * d_i).map(|i| ((i as f32) * 0.37).sin()).collect();
    let keys: Vec<f32> = (0..max_seq * d_i)
        .map(|i| ((i as f32) * 0.11).cos())
        .collect();
    // Mixed-sign gates so the ReLU and the gate sign both matter.
    let w: Vec<f32> = (0..h_i)
        .map(|j| if j % 2 == 0 { 1.5 } else { -0.75 })
        .collect();

    let d_q = stream.clone_htod(&q).unwrap();
    let d_keys = stream.clone_htod(&keys).unwrap();
    let d_w = stream.clone_htod(&w).unwrap();

    let mut d_plain = stream.alloc_zeros::<f32>(max_seq).unwrap();
    llama_rs::launch_kernel!(
        stream,
        kernels.dsa_scores,
        cudarc::driver::LaunchConfig::for_num_elems(kv_len as u32),
        &d_q,
        &d_keys,
        &d_w,
        &mut d_plain,
        &(kv_len as i32),
        &(h_i as i32),
        &(d_i as i32)
    )
    .unwrap();

    let d_positions = stream.clone_htod(&[position as i32]).unwrap();
    let mut d_rows = stream.alloc_zeros::<f32>(max_seq).unwrap();
    llama_rs::launch_kernel!(
        stream,
        kernels.dsa_scores_rows,
        cudarc::driver::LaunchConfig {
            grid_dim: (kv_len.div_ceil(256) as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        },
        &d_q,
        &d_keys,
        &d_w,
        &mut d_rows,
        &d_positions,
        &(h_i as i32),
        &(d_i as i32),
        &(max_seq as i32),
        &0i32,
        &1i32
    )
    .unwrap();

    assert_eq!(
        stream.clone_dtoh(&d_plain).unwrap(),
        stream.clone_dtoh(&d_rows).unwrap(),
        "dsa_scores_rows(.., 0, 1) must be byte-identical to dsa_scores"
    );
}

/// GLM-5.2 phase 6d, Task 4 — the failure mode the task brief names: in the
/// indexer, EVERY row of a batch has a different candidate-pool length
/// (`seq_len = position + 1`, and `position = start_pos + row`), so row `i`'s
/// pool is exactly one key longer than row `i-1`'s. A batched scorer that
/// used a shared `kv_len` (the last row's, say) would score keys an earlier
/// row cannot causally see and hand them to top-k; one that indexed
/// `q`/`w`/`scores`/`positions` by `blockIdx.y` instead of
/// `row_offset + blockIdx.y` would score row 1 with row 0's query. Both are
/// finite, plausible and silent.
///
/// Two rows at ADJACENT positions (7 and 8 — the MTP shape this refactor
/// exists for, and the tightest case: a one-key difference in pool length).
/// The reference for each row is the plain single-row `dsa_rope`/`dsa_scores`
/// launched with THAT row's own data and `kv_len` — the per-row loop
/// `dsa_select` ran before Task 4 batched it. Every buffer starts zeroed, so
/// "row 0 scored one key too many" shows up as a nonzero where the reference
/// has a zero, with no dependence on stale memory.
///
/// The `row_offset = 1, n_rows = 1` launches at the end are the complementary
/// half: a `[row]`-instead-of-`[row_offset + row]` bug is invisible at offset
/// 0 and only bites when a launch starts partway into the batch.
#[test]
fn dsa_rope_rows_and_dsa_scores_rows_use_per_row_pools_not_a_shared_one() {
    let ctx = cudarc::driver::CudaContext::new(0).expect("CUDA device required");
    let stream = ctx.default_stream();
    let kernels = CudaKernels::new(Arc::clone(&ctx)).unwrap();

    let (h_i, d_i, rope_dims, max_seq) = (3usize, 8usize, 6usize, 48usize);
    const POSITIONS: [usize; 2] = [7, 8];
    let n_rows = POSITIONS.len();

    let q: Vec<f32> = (0..n_rows * h_i * d_i)
        .map(|i| ((i as f32) * 0.23).sin())
        .collect();
    let w: Vec<f32> = (0..n_rows * h_i)
        .map(|i| if i % 2 == 0 { 1.25 } else { -0.6 })
        .collect();
    let keys: Vec<f32> = (0..max_seq * d_i)
        .map(|i| ((i as f32) * 0.09).cos())
        .collect();
    let inv_freq: Vec<f32> = (0..rope_dims / 2)
        .map(|i| 1.0 / 10000f32.powf(2.0 * i as f32 / rope_dims as f32))
        .collect();

    let d_keys = stream.clone_htod(&keys).unwrap();
    let d_w = stream.clone_htod(&w).unwrap();
    let d_inv = stream.clone_htod(&inv_freq).unwrap();
    let d_positions = stream.clone_htod(&POSITIONS.map(|p| p as i32)).unwrap();

    // --- Reference: one scalar launch pair per row, each with that row's own
    // query slice and its own position/kv_len.
    let mut ref_roped = vec![0.0f32; n_rows * h_i * d_i];
    let mut ref_scores = vec![0.0f32; n_rows * max_seq];
    for (row, &position) in POSITIONS.iter().enumerate() {
        let qlo = row * h_i * d_i;
        let mut d_q_row = stream.clone_htod(&q[qlo..qlo + h_i * d_i]).unwrap();
        llama_rs::launch_kernel!(
            stream,
            kernels.dsa_rope,
            cudarc::driver::LaunchConfig {
                grid_dim: (h_i as u32, 1, 1),
                block_dim: (1, 1, 1),
                shared_mem_bytes: 0,
            },
            &mut d_q_row,
            &d_inv,
            &(h_i as i32),
            &(d_i as i32),
            &(rope_dims as i32),
            &(position as i32)
        )
        .unwrap();
        ref_roped[qlo..qlo + h_i * d_i].copy_from_slice(&stream.clone_dtoh(&d_q_row).unwrap());

        let wlo = row * h_i;
        let d_w_row = stream.clone_htod(&w[wlo..wlo + h_i]).unwrap();
        let mut d_scores_row = stream.alloc_zeros::<f32>(max_seq).unwrap();
        llama_rs::launch_kernel!(
            stream,
            kernels.dsa_scores,
            cudarc::driver::LaunchConfig::for_num_elems((position + 1) as u32),
            &d_q_row,
            &d_keys,
            &d_w_row,
            &mut d_scores_row,
            &((position + 1) as i32),
            &(h_i as i32),
            &(d_i as i32)
        )
        .unwrap();
        ref_scores[row * max_seq..(row + 1) * max_seq]
            .copy_from_slice(&stream.clone_dtoh(&d_scores_row).unwrap());
    }

    // Precondition: the two rows must genuinely differ, otherwise every
    // assertion below would hold even for a kernel that scored both rows with
    // row 0's query over row 1's pool.
    assert_ne!(
        ref_scores[..max_seq],
        ref_scores[max_seq..],
        "the fixture's two rows must produce different score rows, otherwise \
         this test cannot tell per-row indexing from shared indexing"
    );
    assert_eq!(
        ref_scores[POSITIONS[0] + 1],
        0.0,
        "row 0 must leave the key at row 1's position unscored — that is the \
         one-key pool difference this test exists to police"
    );
    assert_ne!(
        ref_scores[max_seq + POSITIONS[1]],
        0.0,
        "row 1 must score its own newest key, or the pool-length difference \
         between the rows is not observable here"
    );

    // --- Batched: one launch pair covering both rows.
    let mut d_q_all = stream.clone_htod(&q).unwrap();
    llama_rs::launch_kernel!(
        stream,
        kernels.dsa_rope_rows,
        cudarc::driver::LaunchConfig {
            grid_dim: (h_i as u32, n_rows as u32, 1),
            block_dim: (1, 1, 1),
            shared_mem_bytes: 0,
        },
        &mut d_q_all,
        &d_inv,
        &(h_i as i32),
        &(d_i as i32),
        &(rope_dims as i32),
        &d_positions,
        &0i32,
        &(n_rows as i32)
    )
    .unwrap();
    assert_eq!(
        stream.clone_dtoh(&d_q_all).unwrap(),
        ref_roped,
        "dsa_rope_rows must rotate each row at its OWN position; a shared \
         position rotates row 0 by row 1's angle"
    );

    let mut d_scores_all = stream.alloc_zeros::<f32>(n_rows * max_seq).unwrap();
    llama_rs::launch_kernel!(
        stream,
        kernels.dsa_scores_rows,
        cudarc::driver::LaunchConfig {
            grid_dim: ((POSITIONS[1] + 1).div_ceil(256) as u32, n_rows as u32, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        },
        &d_q_all,
        &d_keys,
        &d_w,
        &mut d_scores_all,
        &d_positions,
        &(h_i as i32),
        &(d_i as i32),
        &(max_seq as i32),
        &0i32,
        &(n_rows as i32)
    )
    .unwrap();
    assert_eq!(
        stream.clone_dtoh(&d_scores_all).unwrap(),
        ref_scores,
        "dsa_scores_rows must score each row over its OWN candidate pool \
         (positions[row] + 1 keys) using its own query and gates"
    );

    // --- Complementary half: a launch that starts at row 1. At row_offset =
    // 0 a `[row]`-instead-of-`[row_offset + row]` bug is indistinguishable
    // from correct code, so the checks above cannot see it.
    let mut d_q_off = stream.clone_htod(&q).unwrap();
    llama_rs::launch_kernel!(
        stream,
        kernels.dsa_rope_rows,
        cudarc::driver::LaunchConfig {
            grid_dim: (h_i as u32, 1, 1),
            block_dim: (1, 1, 1),
            shared_mem_bytes: 0,
        },
        &mut d_q_off,
        &d_inv,
        &(h_i as i32),
        &(d_i as i32),
        &(rope_dims as i32),
        &d_positions,
        &1i32,
        &1i32
    )
    .unwrap();
    let roped_off = stream.clone_dtoh(&d_q_off).unwrap();
    assert_eq!(
        roped_off[..h_i * d_i],
        q[..h_i * d_i],
        "dsa_rope_rows at row_offset = 1 must leave row 0 untouched; writing \
         it means the kernel used `blockIdx.y` as the absolute row"
    );
    assert_eq!(
        roped_off[h_i * d_i..],
        ref_roped[h_i * d_i..],
        "dsa_rope_rows at row_offset = 1, n_rows = 1 must reproduce row 1's \
         reference — a mismatch means it rotated row 1's data by row 0's \
         position, or rotated row 0's data instead"
    );

    let mut d_scores_off = stream.alloc_zeros::<f32>(n_rows * max_seq).unwrap();
    llama_rs::launch_kernel!(
        stream,
        kernels.dsa_scores_rows,
        cudarc::driver::LaunchConfig {
            grid_dim: ((POSITIONS[1] + 1).div_ceil(256) as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        },
        &d_q_all,
        &d_keys,
        &d_w,
        &mut d_scores_off,
        &d_positions,
        &(h_i as i32),
        &(d_i as i32),
        &(max_seq as i32),
        &1i32,
        &1i32
    )
    .unwrap();
    let scores_off = stream.clone_dtoh(&d_scores_off).unwrap();
    assert!(
        scores_off[..max_seq].iter().all(|&v| v == 0.0),
        "dsa_scores_rows at row_offset = 1 must leave row 0's score row \
         untouched; writing it means the kernel indexed by `blockIdx.y`"
    );
    assert_eq!(
        scores_off[max_seq..],
        ref_scores[max_seq..],
        "dsa_scores_rows at row_offset = 1, n_rows = 1 must reproduce row 1's \
         reference — a mismatch means it read row 0's query/gates/position"
    );
}

/// The fused GPU path must find every DSA indexer tensor in the weight store.
/// Proven indirectly but decisively: with DSA enabled, a GPU forward on the
/// runnable GLM-DSA fixture must succeed and produce finite logits — a
/// missing `blk.N.indexer.*` entry makes `linear_gpu`/`norm_gpu` fail the
/// name lookup.
///
/// The fixture is deliberately built with `index_topk = 2` against a 3-token
/// prompt so `dsa_select_rows` runs past its `seq_len <= top_k` early return and
/// actually looks up all five names. With a large `index_topk` (the fixture's
/// other callers) selection covers everything, `dsa_select_rows` returns before
/// touching `idx_q_b`/`idx_proj`, and a missing entry for either of those two
/// would go unnoticed here.
#[test]
fn gpu_glm_dsa_forward_runs_with_indexer_weights_uploaded() {
    let _guard = DSA_RUN_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (_dir, path) = common::write_tiny_glm_dsa_gguf_full(2);

    // Sanity: the store must actually carry the indexer weights. Uses the
    // model-side view of the same tensors, so a rename on either side trips.
    let loader = llama_rs::model::ModelLoader::load(&path).unwrap();
    let model = llama_rs::model::build_glm_model(&loader).unwrap();
    assert!(
        model.layers().iter().all(|l| l.dsa.is_some()),
        "fixture must carry an indexer on every block"
    );
    assert_eq!(
        model.layers()[0].dsa.as_ref().unwrap().attn_k.weight.name(),
        Some("blk.0.indexer.attn_k.weight"),
        "GPU upload keys off this name; a rename breaks the fused path"
    );

    let out = llama_rs::Engine::load(llama_rs::EngineConfig {
        model_path: path.to_string_lossy().into_owned(),
        temperature: 0.0,
        max_tokens: 4,
        max_context_len: Some(64),
        use_gpu: true,
        dsa_enabled: true,
        ..Default::default()
    })
    .expect("tiny GLM-DSA must load on the fused GPU path")
    .generate("<tok3><tok4><tok5>", 4)
    .expect("GPU greedy decode must succeed with DSA enabled");
    assert!(!out.is_empty(), "GPU DSA decode produced no output");
}

/// Runs the tiny GLM-DSA GGUF fixture on the fused GPU path.
fn run_gpu_fixture(
    index_topk: usize,
    dsa_enabled: bool,
    dsa_top_k: Option<usize>,
    prompt: &str,
) -> String {
    let (_dir, path) = common::write_tiny_glm_dsa_gguf_full(index_topk);
    llama_rs::Engine::load(llama_rs::EngineConfig {
        model_path: path.to_string_lossy().into_owned(),
        temperature: 0.0,
        max_tokens: 6,
        max_context_len: Some(64),
        use_gpu: true,
        dsa_enabled,
        dsa_top_k,
        ..Default::default()
    })
    .expect("tiny GLM-DSA must load on the fused GPU path")
    .generate(prompt, 6)
    .expect("GPU greedy decode must succeed")
}

/// Serializes every test that runs a DSA forward on either backend.
/// `DSA_SELECTION_REUSE_COUNT` is process-global and
/// `gpu_shared_layers_reuse_exactly_and_never_a_stale_selection` asserts an
/// exact delta, so a concurrent forward in another test thread would make it
/// flaky. Same convention as `tests/glm_dsa.rs`'s `DSA_RUN_LOCK`.
static DSA_RUN_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

const GPU_PROMPT: &str = "<tok3><tok4><tok5><tok6><tok7><tok8><tok9><tok3>";

/// [`GPU_PROMPT`] as raw ids off the fixture's `<tok{i}>` vocab, for the
/// model-level oracles below (which consume ids, not text).
const GPU_PROMPT_IDS: &[u32] = &[3, 4, 5, 6, 7, 8, 9, 3];

/// Prompt logits for the tiny GLM-DSA fixture at `path`, at the model level.
///
/// `Engine` exposes no prompt-logits accessor and adding one purely for tests
/// would widen the public API, so both backends are driven directly: the CPU
/// side is `build_glm_model` + `Model::forward` (mirroring
/// `tests/glm_dsa.rs::glm_dsa_sparsifies_above_topk`), the GPU side is
/// `DeepSeekGpuInference::from_model` prefilled through every id but the last,
/// which is exactly how the engine drives the fused path.
///
/// `dsa_top_k` mirrors `EngineConfig`'s `--dsa`/`--dsa-topk` resolution:
/// `None` is the dense bypass (`--dsa off`), `Some(k)` the sparse path.
fn dsa_logits(
    path: &std::path::Path,
    prompt: &[u32],
    use_gpu: bool,
    dsa_top_k: Option<usize>,
) -> Vec<f32> {
    use llama_rs::backend::GpuInference;
    use llama_rs::backend::cuda::deepseek_gpu::DeepSeekGpuInference;
    use llama_rs::model::Model;

    let loader = llama_rs::model::ModelLoader::load(path).expect("fixture must load");
    let mut model = llama_rs::model::build_glm_model(&loader).expect("fixture must build");
    model.set_dsa_top_k(dsa_top_k);

    if use_gpu {
        let mut gpu = DeepSeekGpuInference::from_model(model, 64, None, None)
            .expect("fused GPU path must build from the fixture");
        let (last, prefix) = prompt.split_last().expect("prompt is non-empty");
        for &t in prefix {
            gpu.prefill_token(t).expect("GPU prefill must succeed");
        }
        gpu.forward(*last).expect("GPU forward must produce logits")
    } else {
        let backend: std::sync::Arc<dyn llama_rs::backend::Backend> =
            std::sync::Arc::new(llama_rs::backend::cpu::CpuBackend::default());
        let mut ctx = model.create_context(backend);
        model
            .forward(prompt, &mut ctx)
            .expect("CPU forward must succeed")
            .as_f32()
            .expect("logits are f32")
            .to_vec()
    }
}

fn l2(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "logit vectors must be the same width");
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y) * (x - y))
        .sum::<f32>()
        .sqrt()
}

/// Transparency oracle on the real forward: below top_k every cached position
/// is selected, so DSA-on must be identical to DSA-off on the same device.
///
/// Asserted on the prompt *logit vector*, not the decoded string. The fixture
/// plants a dominant `output.weight` column (see `tests/common/mod.rs`) to make
/// greedy argmax deterministic, and that same dominance makes the argmax
/// survive essentially any change to the attended set — a decoded-text oracle
/// here is not capable of failing. Below top_k both configurations launch the
/// identical dense `mla_attn` kernel with the same launch geometry, so exact
/// `assert_eq!` on the logits is valid and strictly stronger than a tolerance.
#[test]
fn gpu_dsa_matches_gpu_dense_below_topk() {
    let _guard = DSA_RUN_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (_dir, path) = common::write_tiny_glm_dsa_gguf_full(64);
    let dsa_on = dsa_logits(&path, GPU_PROMPT_IDS, true, Some(64));
    let dense = dsa_logits(&path, GPU_PROMPT_IDS, true, None);
    assert_eq!(dsa_on, dense, "below top_k, GPU DSA must equal GPU dense");
}

/// Above top_k the selection must actually prune, or the sparse path is not
/// engaged. Asserted on the prompt *logits* rather than the decoded string:
/// the tiny fixture's `output.weight` has a dominant column, so its greedy
/// argmax survives a selection change that moves the logits by ~0.2 — a
/// decoded-text oracle here would pass vacuously against a dense forward.
#[test]
fn gpu_dsa_sparsifies_above_topk() {
    let _guard = DSA_RUN_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (_dir, path) = common::write_tiny_glm_dsa_gguf_full(2);
    let dense = dsa_logits(&path, GPU_PROMPT_IDS, true, None);
    let sparse = dsa_logits(&path, GPU_PROMPT_IDS, true, Some(2));
    // 1e-3 is orders of magnitude above the GPU/CPU float-reduction noise
    // floor measured by `gpu_and_cpu_sparse_selection_agree` (~1e-5), so this
    // cannot be satisfied by anything but a genuinely different attention set.
    let gap = l2(&sparse, &dense);
    assert!(
        gap > 1e-3,
        "above top_k, GPU sparse must diverge from GPU dense (l2 gap {gap})"
    );

    // Exact `assert_eq!` on raw logits is sound here because this is a replay
    // of the same kernels on the same device with the same launch geometry, so
    // every reduction happens in the same order. It is deliberately the
    // strictest form of the check and would be the first assertion to go flaky
    // if the attention kernels ever gained non-deterministic reductions
    // (atomics, split-K); at that point this becomes a tolerance comparison.
    let again = dsa_logits(&path, GPU_PROMPT_IDS, true, Some(2));
    assert_eq!(sparse, again, "sparse GPU forward must be deterministic");

    // One end-to-end smoke test through `Engine`, because the assertions above
    // drive `DeepSeekGpuInference` directly. Every other Engine-level GPU DSA
    // test builds the fixture with `index_topk = 64` against a <= 8 token
    // prompt, so `seq_len <= top_k` and they all take the dense-equivalent
    // bypass — without this call `mla_attn_sparse` would never be launched via
    // `Engine` at all, and the `dsa_top_k: Some(k)` override in `engine.rs`
    // would be GPU-uncovered. Determinism is NOT re-checked here; the
    // model-level `assert_eq!` above already covers it.
    let decoded = run_gpu_fixture(2, true, Some(2), GPU_PROMPT);
    assert!(
        !decoded.is_empty(),
        "Engine must decode with the sparse GPU kernel engaged (topk override 2)"
    );
}

/// The host-side selection is shared with the CPU path, so both backends must
/// prune to the same positions. Identical selection + different float
/// reduction order means the outputs are close, not bit-equal: assert the
/// sparse GPU/CPU gap is no worse than the dense GPU/CPU gap (same prompt,
/// same weights) — a selection mismatch blows this out immediately.
#[test]
fn gpu_and_cpu_sparse_selection_agree() {
    let _guard = DSA_RUN_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (_dir, path) = common::write_tiny_glm_dsa_gguf_full(2);
    assert_shared_layers_present(&path);
    let dense_gap = l2(
        &dsa_logits(&path, GPU_PROMPT_IDS, true, None),
        &dsa_logits(&path, GPU_PROMPT_IDS, false, None),
    );
    // `assert_shared_layers_present` only proves the fixture SCHEDULES some
    // layers `Shared`; it would still pass if `top_k` exceeded the prompt
    // length, making every selection `None` and reuse a no-op. Bracket the
    // sparse forwards with the reuse counter so engagement, not just
    // scheduling, is pinned. Gated the same as the counter itself: an
    // integration test compiles the lib without `cfg(test)`, so this only
    // exists under `debug_assertions` or `--features diagnostics`.
    #[cfg(any(debug_assertions, feature = "diagnostics"))]
    let reuse_before =
        llama_rs::model::DSA_SELECTION_REUSE_COUNT.load(std::sync::atomic::Ordering::Relaxed);
    let sparse_gap = l2(
        &dsa_logits(&path, GPU_PROMPT_IDS, true, Some(2)),
        &dsa_logits(&path, GPU_PROMPT_IDS, false, Some(2)),
    );
    #[cfg(any(debug_assertions, feature = "diagnostics"))]
    {
        let reuse_after =
            llama_rs::model::DSA_SELECTION_REUSE_COUNT.load(std::sync::atomic::Ordering::Relaxed);
        assert!(
            reuse_after > reuse_before,
            "the fixture schedules Shared layers, but neither backend actually \
             reused a selection during these forwards — top_k may exceed the \
             prompt length, making every selection None with nothing to reuse"
        );
    }
    assert!(
        sparse_gap <= dense_gap * 10.0 + 1e-3,
        "sparse GPU/CPU gap {sparse_gap} vastly exceeds the dense gap {dense_gap}: \
         the two backends are selecting different positions"
    );
    // Guard against the comparison passing vacuously: if the sparse forward
    // were secretly dense on *both* backends the gaps would match trivially,
    // so require the sparse path to have actually changed the CPU logits too
    // (the same pruning `gpu_dsa_sparsifies_above_topk` asserts on the GPU).
    let cpu_prune = l2(
        &dsa_logits(&path, GPU_PROMPT_IDS, false, Some(2)),
        &dsa_logits(&path, GPU_PROMPT_IDS, false, None),
    );
    assert!(
        cpu_prune > 1e-3,
        "CPU sparse must differ from CPU dense for this comparison to mean anything (gap {cpu_prune})"
    );
}

/// Fails unless the fixture at `path` actually schedules some layers `Shared`.
///
/// `gpu_and_cpu_sparse_selection_agree` is the oracle for GPU/CPU selection
/// parity, and since CAI-41 the two backends can only disagree on a `Shared`
/// layer — a `Full` layer runs the same host `select_topk` on both. If the
/// fixture's schedule ever drifted to all-`Full` (a change to
/// `leading_dense_block_count`, or to the GGUF loader's pinned
/// freq/offset), that test would keep passing while covering none of the
/// reuse path. It is the schedule, not the tensor set, that decides: the
/// fixture ships `blk.N.indexer.*` for every layer.
///
/// This only proves the schedule HAS `Shared` layers, not that either
/// backend actually reused a selection at runtime (`top_k` could exceed the
/// prompt length and make every selection `None`) — the caller pairs this
/// with a `DSA_SELECTION_REUSE_COUNT` delta check for that.
fn assert_shared_layers_present(path: &std::path::Path) {
    let loader = llama_rs::model::ModelLoader::load(path).expect("fixture must load");
    let model = llama_rs::model::build_glm_model(&loader).expect("fixture must build");
    let cfg = model.config();
    let dsa = cfg.dsa.as_ref().expect("fixture must carry a DsaConfig");
    let shared: Vec<usize> = (0..cfg.num_layers)
        .filter(|&i| !dsa.layer_is_scheduled(i))
        .collect();
    assert!(
        !shared.is_empty(),
        "this fixture's schedule makes every layer Full, so nothing here \
         exercises the Shared-layer selection-reuse path the GPU/CPU parity \
         claim rests on; adjust the fixture or the pinned schedule"
    );
}

/// The GPU must REUSE the most recent `Full` layer's selection on `Shared`
/// layers — not recompute, not go dense — and must never carry a selection
/// from one token's position into the next. This is the GPU twin of
/// `tests/glm_dsa.rs::glm_dsa_shared_layers_reuse_exactly_and_never_a_stale_selection`,
/// and it exists because no logit-level oracle can name the difference.
///
/// The fixture's own pinned schedule puts the single `Full` layer at index 0,
/// which cannot detect a stale carry (nothing precedes it). So the loaded
/// `DsaConfig` is patched to `freq: 4, skip: 1, first_k_dense_replace: 0` —
/// `Full = {1}`, `Shared = {0, 2, 3}` over the fixture's 4 layers — putting a
/// `Shared` layer BEFORE the `Full` one. Layer 0 then has nothing to reuse at
/// any position unless a previous token's selection leaked.
///
/// With `top_k = 2` and an 8-token prompt, positions 0 and 1 are at or below
/// `top_k`, so layer 1 carries `None` there and layers 2/3 attend densely.
/// Positions 2..=7 — 6 of them — carry a real selection, giving 2 reuse
/// events each: **12**.
///
/// Each competing behavior lands on a different number, which is why this is
/// an exact equality and not a `> 0`:
/// * `Shared` layers routed to the dense kernel (the pre-CAI-41 GPU path): 0.
/// * A selection surviving into the next token: layer 0 also reuses at
///   positions 3..=7, for 17.
/// * `Shared` layers recomputing their own selection: 0 (they would take the
///   `Computes` branch, which never increments).
///
/// The same count is asserted on the CPU backend from the same patched
/// config, so the two backends are pinned to the same reuse schedule, not
/// merely each to a self-consistent one.
#[cfg(any(debug_assertions, feature = "diagnostics"))]
#[test]
fn gpu_shared_layers_reuse_exactly_and_never_a_stale_selection() {
    use llama_rs::backend::GpuInference;
    use llama_rs::backend::cuda::deepseek_gpu::DeepSeekGpuInference;
    use llama_rs::model::{DSA_SELECTION_REUSE_COUNT, Model};
    use std::sync::atomic::Ordering;

    let _guard = DSA_RUN_LOCK.lock().unwrap_or_else(|e| e.into_inner());

    const TOP_K: usize = 2;
    const EXPECTED_REUSE: usize = 12;

    let (_dir, path) = common::write_tiny_glm_dsa_gguf_full(TOP_K);

    // `Full = {1}` over the fixture's 4 layers, so a Shared layer precedes
    // the Full one and a stale carry is observable.
    let patched = || {
        let loader = llama_rs::model::ModelLoader::load(&path).expect("fixture must load");
        let mut model = llama_rs::model::build_glm_model(&loader).expect("fixture must build");
        let mut dsa = model
            .config()
            .dsa
            .clone()
            .expect("fixture must carry a DsaConfig");
        dsa.index_topk_freq = 4;
        dsa.index_skip_topk_offset = 1;
        dsa.first_k_dense_replace = 0;
        dsa.layer_types = None;
        model.set_dsa_config(Some(dsa));
        model.set_dsa_top_k(Some(TOP_K));
        model
    };

    {
        let model = patched();
        let cfg = model.config();
        let dsa = cfg.dsa.as_ref().unwrap();
        let full: Vec<usize> = (0..cfg.num_layers)
            .filter(|&i| dsa.layer_is_scheduled(i))
            .collect();
        assert_eq!(
            full,
            vec![1],
            "this test's expected reuse count is computed for Full = {{1}} over \
             {} layers",
            cfg.num_layers
        );
    }

    let before = DSA_SELECTION_REUSE_COUNT.load(Ordering::Relaxed);
    let mut gpu = DeepSeekGpuInference::from_model(patched(), 64, None, None)
        .expect("fused GPU path must build from the patched fixture");
    let (last, prefix) = GPU_PROMPT_IDS.split_last().expect("prompt is non-empty");
    for &t in prefix {
        gpu.prefill_token(t).expect("GPU prefill must succeed");
    }
    gpu.forward(*last).expect("GPU forward must produce logits");
    let gpu_reuse = DSA_SELECTION_REUSE_COUNT.load(Ordering::Relaxed) - before;
    assert_eq!(
        gpu_reuse, EXPECTED_REUSE,
        "GPU Shared layers must attend over the preceding Full layer's \
         selection at each of the 6 positions past top_k (0 means they went \
         dense; 17 means a selection leaked into the next token)"
    );

    let model = patched();
    let backend: std::sync::Arc<dyn llama_rs::backend::Backend> =
        std::sync::Arc::new(llama_rs::backend::cpu::CpuBackend::default());
    let mut ctx = model.create_context(backend);
    let before = DSA_SELECTION_REUSE_COUNT.load(Ordering::Relaxed);
    model
        .forward(GPU_PROMPT_IDS, &mut ctx)
        .expect("CPU forward must succeed");
    let cpu_reuse = DSA_SELECTION_REUSE_COUNT.load(Ordering::Relaxed) - before;
    assert_eq!(
        cpu_reuse, gpu_reuse,
        "the two backends must reuse selections on the same layers at the same \
         positions — that agreement is the entire premise of the fused DSA path"
    );
}

// ============================================================================
// GLM-5.2 phase 6d, Task 1: `process_tokens` equivalence oracles.
//
// These guard the whole T-row batching refactor (Tasks 2-6 rewrite every
// kernel launch site in `process_token` to process T rows instead of 1).
// Written FIRST, against today's loop-body `process_tokens`, when they are
// trivially true — that is the point: they must stay true as each stage of
// the refactor converts `process_token`'s internals, so a wrong row index
// shows up here as a byte-level mismatch rather than a silent quality
// regression. What proves batching actually happened is the pass-count test
// below, not these — see its doc comment.
// ============================================================================

/// Builds a fresh `DeepSeekGpuInference` from the tiny GLM-DSA fixture at
/// `path`, with `dsa_top_k` applied the same way `EngineConfig` resolves
/// `--dsa`/`--dsa-topk` (`None` = dense bypass). Each call reloads and
/// rebuilds the model from scratch, since `DeepSeekGpuInference::from_model`
/// takes ownership of it and every test below needs independent engine
/// instances starting from the same position-0 state.
fn build_gpu_fixture(
    path: &std::path::Path,
    dsa_top_k: Option<usize>,
) -> llama_rs::backend::cuda::deepseek_gpu::DeepSeekGpuInference {
    use llama_rs::backend::cuda::deepseek_gpu::DeepSeekGpuInference;

    let loader = llama_rs::model::ModelLoader::load(path).expect("fixture must load");
    let mut model = llama_rs::model::build_glm_model(&loader).expect("fixture must build");
    model.set_dsa_top_k(dsa_top_k);
    DeepSeekGpuInference::from_model(model, 64, None, None)
        .expect("fused GPU path must build from the fixture")
}

/// T=1 through the batched entry point must be byte-identical to the
/// single-token path. This is the regression net for the whole T-row
/// refactor: it is written before any batching exists (when it is
/// trivially true) and must stay true as each stage is converted.
///
/// Exact `assert_eq!` on the logits, not a tolerance: same kernels, same
/// order, same data — any difference is a bug, and a tolerance would hide
/// precisely the row-indexing errors this whole oracle suite exists to
/// catch.
#[test]
fn gpu_batched_t1_is_byte_identical_to_single_token() {
    use llama_rs::backend::GpuInference;
    use llama_rs::backend::cuda::deepseek_gpu::{RowMask, RowSelect};

    let _guard = DSA_RUN_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (_dir, path) = common::write_tiny_glm_dsa_gguf_full(64);
    const TOKEN: u32 = 3;

    let mut single = build_gpu_fixture(&path, None);
    let single_logits = single
        .forward(TOKEN)
        .expect("single-token forward must succeed");

    let mut batched = build_gpu_fixture(&path, None);
    let mask = RowMask {
        logits: RowSelect::All,
        hidden: RowSelect::None,
    };
    let mut rows = batched
        .process_tokens(&[TOKEN], mask)
        .expect("batched T=1 call must succeed");
    assert_eq!(rows.len(), 1);
    let batched_logits = rows
        .pop()
        .unwrap()
        .logits
        .expect("RowSelect::All must materialize row 0's logits");

    assert_eq!(
        batched_logits, single_logits,
        "T=1 batched must be byte-identical to the single-token path"
    );
}

/// T=2 must be byte-identical to two sequential single-token forwards over
/// the same tokens from the same starting position. If this breaks, the
/// batched attention's causal masking is wrong — row 1 must attend over row
/// 0's freshly written KV, exactly as the sequential path does.
///
/// Exact `assert_eq!` on the logits, not a tolerance — see the module doc
/// above.
#[test]
fn gpu_batched_t2_equals_two_sequential_forwards() {
    use llama_rs::backend::GpuInference;
    use llama_rs::backend::cuda::deepseek_gpu::{RowMask, RowSelect};

    let _guard = DSA_RUN_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (_dir, path) = common::write_tiny_glm_dsa_gguf_full(64);
    const PREFIX: &[u32] = &[3, 4];
    const PAIR: [u32; 2] = [5, 6];

    let mut sequential = build_gpu_fixture(&path, None);
    for &t in PREFIX {
        sequential.prefill_token(t).expect("prefill must succeed");
    }
    let seq_logits_0 = sequential
        .forward(PAIR[0])
        .expect("first sequential forward must succeed");
    let seq_logits_1 = sequential
        .forward(PAIR[1])
        .expect("second sequential forward must succeed");

    let mut batched = build_gpu_fixture(&path, None);
    for &t in PREFIX {
        batched.prefill_token(t).expect("prefill must succeed");
    }
    let mask = RowMask {
        logits: RowSelect::All,
        hidden: RowSelect::None,
    };
    let rows = batched
        .process_tokens(&PAIR, mask)
        .expect("batched T=2 call must succeed");
    assert_eq!(rows.len(), 2);
    let batched_logits_0 = rows[0].logits.clone().expect("row 0 logits");
    let batched_logits_1 = rows[1].logits.clone().expect("row 1 logits");

    assert_eq!(
        batched_logits_0, seq_logits_0,
        "row 0 of a T=2 batched call must match the first sequential forward"
    );
    assert_eq!(
        batched_logits_1, seq_logits_1,
        "row 1 of a T=2 batched call must match the second sequential forward; \
         a mismatch here means row 1 attended over the wrong (or missing) KV \
         for row 0"
    );
}

/// T=N prefill must be byte-identical to N sequential forwards. This is the
/// prefill correctness claim, and the reason the refactor has value
/// independent of MTP.
///
/// Neither prefill path materializes logits (that would defeat the point of
/// prefill), so equivalence is asserted indirectly: a probe token forwarded
/// after each prefill must produce identical logits, which is only possible
/// if both prefills left the KV cache and `pos` in the same state.
#[test]
fn gpu_batched_prefill_equals_sequential_prefill() {
    use llama_rs::backend::GpuInference;
    use llama_rs::backend::cuda::deepseek_gpu::{RowMask, RowSelect};

    let _guard = DSA_RUN_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (_dir, path) = common::write_tiny_glm_dsa_gguf_full(64);
    // 5 tokens: large enough that an off-by-one in a batched causal boundary
    // is actually visible (a reviewer of this oracle noted T=2 catches less
    // than T=4+ — too few rows and a wrong attend-range can coincide with
    // the right one).
    const PROMPT: &[u32] = &[3, 4, 5, 6, 7];
    const PROBE: u32 = 8;

    // Per-length probing, not just a single probe after the full N-token
    // prefill.
    //
    // WHY: a probe only after the full prefill is the cheapest check of the
    // common case (kept below, as the len == PROMPT.len() iteration), but
    // it has a blind spot for intermediate causal masking. Task 3 batches
    // attention by writing every row's KV first, then having each row
    // attend over 0..=pos+i; an off-by-one there (row 2 wrongly attending
    // over row 3's already-written, "future" KV, say) is the single most
    // likely bug in the whole milestone. That bug corrupts an
    // INTERMEDIATE row's own attention output while leaving the FINAL
    // row's KV content — and hence a full-prefix-only probe — completely
    // unaffected. Probing after every intermediate prefill length forces
    // each row's own KV write to be exercised and observed on its own, by
    // making that row the last (and only fully-visible) row of its own
    // batched call. Do not simplify this back to a single full-prefix
    // probe on the grounds that it looks redundant with the loop's last
    // iteration — it is not: it is the only thing here that would catch
    // Task 3's most likely failure mode.
    for len in 1..=PROMPT.len() {
        let prefix = &PROMPT[..len];

        let mut sequential = build_gpu_fixture(&path, None);
        for &t in prefix {
            sequential
                .prefill_token(t)
                .expect("sequential prefill must succeed");
        }
        let seq_probe_logits = sequential
            .forward(PROBE)
            .expect("probe forward after sequential prefill must succeed");

        let mut batched = build_gpu_fixture(&path, None);
        let mask = RowMask {
            logits: RowSelect::None,
            hidden: RowSelect::None,
        };
        batched
            .process_tokens(prefix, mask)
            .expect("batched prefill must succeed");
        let batched_probe_logits = batched
            .forward(PROBE)
            .expect("probe forward after batched prefill must succeed");

        assert_eq!(
            batched_probe_logits, seq_probe_logits,
            "prefill length {len}: a batched {len}-token prefill must leave \
             the model in the same state as {len} sequential forwards"
        );
    }
}

/// The other three `gpu_batched_*` oracles all build their fixture with
/// `dsa_top_k = None`, which makes `dsa_layer_role` return `ClearsCarried`
/// for every layer — so NONE of them ever exercise `DsaLayerRole::Computes`
/// followed by `DsaLayerRole::ReusesCarried` at T > 1. The one test that does
/// exercise Shared-layer reuse
/// (`gpu_shared_layers_reuse_exactly_and_never_a_stale_selection`) is
/// single-token. So nothing in this file caught `DsaGpu::sel` being left
/// single-row while every OTHER per-token DSA buffer was still (correctly,
/// at the time) single-row: `sel` is not scratch produced and consumed
/// within one `dsa_select_rows` call the way `k`/`k_norm`/`q`/`w`/`scores`
/// are — a `Computes` layer writes it, and a LATER `Shared` layer in the
/// same token's layer loop reads it back for that SAME row. (Task 4 widened
/// those five as well, but for a different reason: to run the indexer once
/// per layer instead of once per row. `sel` had to be T-wide even while they
/// did not.) At T > 1, if `sel` isn't itself T-wide (row `r`'s selection at
/// row `r`'s offset), the DSA loop overwrites the shared buffer once per row
/// per `Computes` layer, so by the time a `Shared` layer reads it every row
/// sees whichever row was processed LAST that layer — row 0 can end up
/// attending over row T-1's selected positions, which may not even be
/// visible yet (KV for later rows hasn't been written this iteration). Wrong
/// output, no crash.
///
/// Uses the same Full={1}/Shared={0,2,3} patch as
/// `gpu_shared_layers_reuse_exactly_and_never_a_stale_selection` (a Shared
/// layer precedes the Full one, so layers 2/3 attend over whatever layer 1
/// selected THIS token) and prefills past `top_k` so both rows of the T=2
/// pair carry a real (non-dense-equivalent) selection rather than the
/// `seq_len <= top_k` bypass.
///
/// Gated on `debug_assertions`/`diagnostics` for the same reason
/// `gpu_shared_layers_reuse_exactly_and_never_a_stale_selection` is: it reads
/// `DSA_SELECTION_REUSE_COUNT`, which is compiled out of the library
/// otherwise. Without the gate the whole test FILE fails to link under a
/// plain `--features cuda` run (E0425), taking every other test in it down —
/// which is what happened between Task 2 and Task 4.
#[cfg(any(debug_assertions, feature = "diagnostics"))]
#[test]
fn gpu_batched_shared_layer_reuse_at_t2_matches_sequential() {
    use llama_rs::backend::GpuInference;
    use llama_rs::backend::cuda::deepseek_gpu::{DeepSeekGpuInference, RowMask, RowSelect};

    let _guard = DSA_RUN_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    const TOP_K: usize = 1;
    let (_dir, path) = common::write_tiny_glm_dsa_gguf_full(TOP_K);

    let patched = || {
        let loader = llama_rs::model::ModelLoader::load(&path).expect("fixture must load");
        let mut model = llama_rs::model::build_glm_model(&loader).expect("fixture must build");
        let mut dsa = model
            .config()
            .dsa
            .clone()
            .expect("fixture must carry a DsaConfig");
        dsa.index_topk_freq = 4;
        dsa.index_skip_topk_offset = 1;
        dsa.first_k_dense_replace = 0;
        dsa.layer_types = None;
        model.set_dsa_config(Some(dsa));
        model.set_dsa_top_k(Some(TOP_K));
        model
    };

    // Positions 0..5 during prefill; the T=2 pair lands at positions 6 and
    // 7 — both strictly above TOP_K, so both rows compute (not skip) a real
    // selection at the `Computes` layer, over a wide enough candidate pool
    // (7 and 8 positions respectively) that TOP_K = 1 forces a single
    // highest-scoring pick per row, maximizing the chance the two rows'
    // selections genuinely differ.
    const PREFIX: &[u32] = &[3, 4, 5, 6, 7, 8];
    const PAIR: [u32; 2] = [9, 10];

    let mut sequential = DeepSeekGpuInference::from_model(patched(), 64, None, None)
        .expect("fused GPU path must build from the patched fixture");
    for &t in PREFIX {
        sequential.prefill_token(t).expect("prefill must succeed");
    }
    let seq_before =
        llama_rs::model::DSA_SELECTION_REUSE_COUNT.load(std::sync::atomic::Ordering::Relaxed);
    let seq_logits_0 = sequential
        .forward(PAIR[0])
        .expect("first sequential forward must succeed");
    let seq_logits_1 = sequential
        .forward(PAIR[1])
        .expect("second sequential forward must succeed");
    let seq_reuse = llama_rs::model::DSA_SELECTION_REUSE_COUNT
        .load(std::sync::atomic::Ordering::Relaxed)
        - seq_before;

    let mut batched = DeepSeekGpuInference::from_model(patched(), 64, None, None)
        .expect("fused GPU path must build from the patched fixture");
    for &t in PREFIX {
        batched.prefill_token(t).expect("prefill must succeed");
    }
    let mask = RowMask {
        logits: RowSelect::All,
        hidden: RowSelect::None,
    };
    let batched_before =
        llama_rs::model::DSA_SELECTION_REUSE_COUNT.load(std::sync::atomic::Ordering::Relaxed);
    let rows = batched
        .process_tokens(&PAIR, mask)
        .expect("batched T=2 call must succeed");
    let batched_reuse = llama_rs::model::DSA_SELECTION_REUSE_COUNT
        .load(std::sync::atomic::Ordering::Relaxed)
        - batched_before;
    assert_eq!(rows.len(), 2);
    let batched_logits_0 = rows[0].logits.clone().expect("row 0 logits");
    let batched_logits_1 = rows[1].logits.clone().expect("row 1 logits");

    // Guard the PRECONDITIONS, not just the conclusion. The equality
    // assertions below can only catch a stale `dsa.sel` if this fixture
    // actually exercises `Shared` layers that reuse a carried selection AND
    // the two rows' selections genuinely differ. Both are properties of the
    // fixture's numbers rather than of the code under test, so a later edit to
    // PREFIX, PAIR, TOP_K, the DsaConfig patch, or the fixture weights could
    // silently turn this test vacuous with nothing failing to warn anyone —
    // which is exactly how the first draft of it passed against buggy code.
    //
    // If you change any of those, re-verify by reverting `dsa.sel` to a single
    // `[max_seq]` buffer and confirming this test FAILS. Force a rebuild when
    // you do (`touch` the sources); cargo's mtime fingerprinting has already
    // produced one false pass here against a stale binary.
    assert!(
        seq_reuse > 0,
        "fixture must produce Shared layers that reuse a carried selection, \
         otherwise dsa.sel is never read back and this test proves nothing; \
         check the DsaConfig patch still yields a Shared layer after a Full one"
    );
    assert_eq!(
        batched_reuse, seq_reuse,
        "the batched path must reuse carried selections exactly as often as \
         the sequential path; a difference means the two paths disagree about \
         which layers are Shared, so the logit comparison below would not be \
         comparing like with like"
    );
    assert_ne!(
        seq_logits_0, seq_logits_1,
        "the two rows must produce different logits, otherwise row 0 reading \
         row 1's selection would be undetectable and the assertions below would \
         hold even with dsa.sel reverted to a single shared buffer"
    );

    assert_eq!(
        batched_logits_0, seq_logits_0,
        "row 0 of a T=2 batched call on a Shared-layer fixture must match the \
         first sequential forward; a mismatch means row 0's Shared layer \
         attended over a DIFFERENT row's DSA selection — dsa.sel is \
         cross-layer per-row state, not scratch, and must be indexed by row"
    );
    assert_eq!(
        batched_logits_1, seq_logits_1,
        "row 1 of a T=2 batched call on a Shared-layer fixture must match the \
         second sequential forward"
    );
}

/// GLM-5.2 phase 6d, Task 3 review finding I-1: the other `gpu_batched_*`
/// oracles all build fixtures where every row of a T=2 call takes the SAME
/// dense-vs-sparse branch (`dsa_top_k = None` -> every row dense;
/// `gpu_batched_shared_layer_reuse_at_t2_matches_sequential` puts both rows
/// above `top_k` -> both sparse). None of them exercise a layer where row 0
/// takes the `seq_len <= top_k` dense bypass while row 1 computes a real
/// selection in the SAME batched call — the one case where the run-grouping
/// logic in `process_tokens` has to split a layer's attend into a dense run
/// (row 0) and a sparse run (row 1, launched at `row_offset = 1`). A
/// `sel_lens`/`sel`/`positions` indexing bug that reads row 0's data for row
/// 1 (e.g. `sel_lens[row]` instead of `sel_lens[row_offset + row]`) would
/// only surface here, since every other oracle only ever launches runs at
/// `row_offset == 0`.
///
/// `TOP_K = 2`, `PREFIX = [3]` (one token, landing the pair at
/// `start_pos = 1`): row 0's `seq_len = position + 1 = 2 <= TOP_K` is the
/// documented dense-equivalent bypass in `dsa_select_rows`; row 1's
/// `seq_len = 3 > TOP_K` computes a real selection.
#[test]
fn gpu_batched_t2_mixed_dense_and_sparse_rows_matches_sequential() {
    use llama_rs::backend::GpuInference;
    use llama_rs::backend::cuda::deepseek_gpu::{RowMask, RowSelect};

    let _guard = DSA_RUN_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    const TOP_K: usize = 2;
    let (_dir, path) = common::write_tiny_glm_dsa_gguf_full(TOP_K);

    const PREFIX: &[u32] = &[3];
    const PAIR: [u32; 2] = [9, 10];

    // --- Control: DSA fully disabled, so both rows are unconditionally
    // dense. This is the ground truth for "what row 0's bypassed dense
    // attend should produce" and, separately, for proving row 1 genuinely
    // diverges once it stops being bypassed.
    let mut dense_control = build_gpu_fixture(&path, None);
    for &t in PREFIX {
        dense_control
            .prefill_token(t)
            .expect("prefill must succeed");
    }
    let dense_logits_0 = dense_control
        .forward(PAIR[0])
        .expect("dense control forward 0 must succeed");
    let dense_logits_1 = dense_control
        .forward(PAIR[1])
        .expect("dense control forward 1 must succeed");

    // --- Sequential, DSA engaged: row 0 must take the seq_len <= top_k
    // bypass (bit-identical to the dense control); row 1 must compute a
    // real, divergent selection.
    let mut sequential = build_gpu_fixture(&path, Some(TOP_K));
    for &t in PREFIX {
        sequential.prefill_token(t).expect("prefill must succeed");
    }
    let seq_logits_0 = sequential
        .forward(PAIR[0])
        .expect("sequential forward 0 must succeed");
    let seq_logits_1 = sequential
        .forward(PAIR[1])
        .expect("sequential forward 1 must succeed");

    // Guard the PRECONDITIONS, not just the conclusion below — see the
    // rationale in `gpu_batched_shared_layer_reuse_at_t2_matches_sequential`.
    // If either of these fails, PREFIX/PAIR/TOP_K no longer force row 0
    // dense and row 1 sparse in the same layer, and the batched-vs-
    // sequential comparison below would not be exercising a mixed run at
    // all.
    assert_eq!(
        seq_logits_0, dense_logits_0,
        "row 0 at seq_len == TOP_K must take the documented dense-equivalent \
         bypass in dsa_select_rows and be bit-identical to DSA fully disabled; \
         otherwise this test no longer forces row 0 dense"
    );
    let gap = l2(&seq_logits_1, &dense_logits_1);
    assert!(
        gap > 1e-3,
        "row 1 at seq_len > TOP_K must compute a real selection and diverge \
         from dense (l2 gap {gap}); otherwise this test no longer forces \
         row 1 sparse"
    );

    // --- Batched T=2: same fixture, same dsa_top_k, ONE process_tokens
    // call. Row 0 takes the dense run; row 1 the sparse run at
    // `row_offset = 1` — the exact split review finding I-1 flagged as
    // uncovered.
    let mut batched = build_gpu_fixture(&path, Some(TOP_K));
    for &t in PREFIX {
        batched.prefill_token(t).expect("prefill must succeed");
    }
    let mask = RowMask {
        logits: RowSelect::All,
        hidden: RowSelect::None,
    };
    let rows = batched
        .process_tokens(&PAIR, mask)
        .expect("batched T=2 call must succeed");
    assert_eq!(rows.len(), 2);
    let batched_logits_0 = rows[0].logits.clone().expect("row 0 logits");
    let batched_logits_1 = rows[1].logits.clone().expect("row 1 logits");

    assert_eq!(
        batched_logits_0, seq_logits_0,
        "row 0 (dense run) of a mixed-branch batched T=2 call must match the \
         sequential dense-bypass forward"
    );
    assert_eq!(
        batched_logits_1, seq_logits_1,
        "row 1 (sparse run, row_offset = 1) of a mixed-branch batched T=2 \
         call must match the sequential real-selection forward — a mismatch \
         here means the sparse run read row 0's sel/sel_len/position instead \
         of row 1's own"
    );
}

/// GLM-5.2 phase 6d, Task 4 — the host half of the per-row candidate pool.
/// `dsa_select_rows` downloads all T rows' indexer scores in ONE
/// `memcpy_dtoh` and then runs `select_topk_into` T times over slices of that
/// single host buffer. Because `seq_len = start_pos + row + 1`, those slices
/// have DIFFERENT lengths — row `i`'s pool is one key longer than row
/// `i-1`'s — and slicing them all at a common length is the mistake the
/// coalescing invites:
///
/// * too long (every row sliced at the last row's `seq_len`) lets an earlier
///   row select a position ahead of itself, over a score that row's scoring
///   launch never wrote;
/// * too short (every row sliced at row 0's `seq_len`) hides each later row's
///   own newest key from its own selection.
///
/// Both leave finite, plausible logits, and neither is visible at T = 1.
/// Worse, at T > 1 they are only visible if the wrong slice actually changes
/// which positions top-k returns, which is a property of the FIXTURE's
/// numbers, not of the code under test: the over-slice direction needs at
/// least two of the exposing row's real scores to be worse than the exposed
/// one, and nothing in the harness can assert that.
///
/// So [`dsa_row_pool_case`] is run TWICE, over differently-shaped fixtures:
/// pools of 7/8 keys and pools of 9/10, at different positions, with
/// different tokens. Two different score-sign patterns make a simultaneous
/// silent green less likely than one. Both directions were confirmed RED
/// for EACH case ON ITS OWN (with the other case removed) before being
/// trusted:
///
/// The two cases are NOT independent in the respect that decides the
/// over-slice direction: in both, the wrongly exposed slot is a fresh zero
/// (see the `alloc_zeros` note below), so both rely on the same underlying
/// mechanism — row 0's worst real score being negative. They differ in
/// pool size, position, and token, not in that mechanism. Genuine
/// independence would need a fixture where the exposed slot holds a stale
/// REAL score, which this harness cannot produce without a prior batched
/// call at a shorter length. The empirical RED confirmations are what makes
/// the coverage real; do not read "two cases" as "two mechanisms".
///
/// * slicing every row at `start_pos + t` fails the row 0 assertion;
/// * slicing every row at `start_pos + 1` fails the row 1 assertion.
///
/// **`top_k` must be exactly one less than row 0's pool length** in each
/// case, and that is not decoration. Top-k then keeps all but the single
/// worst of row 0's real candidates, so the one extra score an over-slice
/// exposes only has to beat that single worst pick to change the answer.
/// Measured, not assumed: a case with `top_k` two below the pool length
/// (pools of 5/6 at `top_k = 3`) passes against the over-slice mutation, and
/// a first draft at `top_k = 1` passed against BOTH. Do not change these
/// numbers without re-running both mutations, per case, with a forced rebuild
/// — cargo's mtime fingerprinting has produced a false pass in this work
/// before.
///
/// One more caveat, because it reads as general and is not: in the `top_k = 1`
/// draft the score an over-slice exposed was 0.0 and so never won an argmax.
/// *That zero is an artefact of these fixtures.* It holds only because every
/// prefill position here is at or below `top_k`, so `dsa_scores_rows` never
/// runs during prefill and the slot is still `alloc_zeros` fresh. In
/// production the score buffer is written on every call, so an over-slice
/// exposes a stale REAL score from an earlier, shorter call — non-zero,
/// plausible, and quite possibly likelier to displace a real candidate than a
/// zero is.
#[test]
fn gpu_batched_t2_dsa_rows_slice_their_own_candidate_pool() {
    let _guard = DSA_RUN_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // (top_k, prefix, pair): the pair always lands at positions
    // `prefix.len()` and `prefix.len() + 1`, so the two rows' candidate pools
    // are `prefix.len() + 1` and `prefix.len() + 2` keys long — and `top_k`
    // is one below the first of those in both cases, for the reason spelled
    // out above.
    dsa_row_pool_case(6, &[3, 4, 5, 6, 7, 8], [9, 10]);
    dsa_row_pool_case(8, &[3, 4, 5, 6, 7, 8, 9, 10], [11, 12]);
}

/// One `(top_k, prefix, pair)` case of
/// [`gpu_batched_t2_dsa_rows_slice_their_own_candidate_pool`]; see that
/// test's doc comment for what the numbers have to satisfy and why.
fn dsa_row_pool_case(top_k: usize, prefix: &[u32], pair: [u32; 2]) {
    use llama_rs::backend::GpuInference;
    use llama_rs::backend::cuda::deepseek_gpu::{RowMask, RowSelect};

    let (_dir, path) = common::write_tiny_glm_dsa_gguf_full(top_k);
    // Driven through BOTH engines after the pair, to compare the persistent
    // state the batch left behind — see the loop at the end.
    const TAIL: [u32; 4] = [13, 14, 15, 1];

    // --- Control: DSA disabled, both rows unconditionally dense. Used only
    // to prove the DSA-on rows really are sparse.
    let mut dense_control = build_gpu_fixture(&path, None);
    for &t in prefix {
        dense_control
            .prefill_token(t)
            .expect("prefill must succeed");
    }
    let dense_logits_0 = dense_control
        .forward(pair[0])
        .expect("dense control forward 0 must succeed");
    let dense_logits_1 = dense_control
        .forward(pair[1])
        .expect("dense control forward 1 must succeed");

    // --- Sequential reference: two single-token forwards, each with its own
    // score download and its own `seq_len` — the shape this task replaced.
    let mut sequential = build_gpu_fixture(&path, Some(top_k));
    for &t in prefix {
        sequential.prefill_token(t).expect("prefill must succeed");
    }
    let seq_logits_0 = sequential
        .forward(pair[0])
        .expect("sequential forward 0 must succeed");
    let seq_logits_1 = sequential
        .forward(pair[1])
        .expect("sequential forward 1 must succeed");

    // Guard the PRECONDITIONS, not just the conclusion — see the rationale in
    // `gpu_batched_shared_layer_reuse_at_t2_matches_sequential`. These are
    // necessary, not sufficient (the sign pattern of the raw scores is what
    // ultimately decides whether a wrong slice changes the answer, and that
    // is unobservable from here) — hence two cases rather than one.
    let gap_0 = l2(&seq_logits_0, &dense_logits_0);
    let gap_1 = l2(&seq_logits_1, &dense_logits_1);
    assert!(
        gap_0 > 1e-3,
        "top_k = {top_k}: row 0 must compute a real (non-bypass) selection \
         and diverge from dense (l2 gap {gap_0}); otherwise it never reaches \
         the per-row slice"
    );
    assert!(
        gap_1 > 1e-3,
        "top_k = {top_k}: row 1 must compute a real (non-bypass) selection \
         and diverge from dense (l2 gap {gap_1}); otherwise it never reaches \
         the per-row slice"
    );

    // --- Batched T=2: ONE score download for both rows, then two host top-k
    // calls over differently-sized slices of it.
    let mut batched = build_gpu_fixture(&path, Some(top_k));
    for &t in prefix {
        batched.prefill_token(t).expect("prefill must succeed");
    }
    let mask = RowMask {
        logits: RowSelect::All,
        hidden: RowSelect::None,
    };
    let rows = batched
        .process_tokens(&pair, mask)
        .expect("batched T=2 call must succeed");
    assert_eq!(rows.len(), 2);

    assert_eq!(
        rows[0].logits.clone().expect("row 0 logits"),
        seq_logits_0,
        "top_k = {top_k}: row 0 of a batched T=2 DSA call must match the \
         first sequential forward; a mismatch means row 0's top-k ran over \
         the wrong slice of the coalesced score download — most likely the \
         last row's seq_len, which lets row 0 select a position it cannot \
         causally see"
    );
    assert_eq!(
        rows[1].logits.clone().expect("row 1 logits"),
        seq_logits_1,
        "top_k = {top_k}: row 1 of a batched T=2 DSA call must match the \
         second sequential forward; a mismatch means row 1's top-k ran over \
         row 0's shorter slice and never saw its own newest key"
    );

    // --- The batched call must also leave the ENGINE in the same state as
    // the sequential pair did, not merely return the same logits. The DSA
    // indexer key cache is persistent, per-position device state written
    // inside `dsa_select_rows`: if row `r`'s cache slot got some other row's
    // key, nothing in this call's own logits need move (the corrupted slot
    // only has to cross a top-k boundary to matter), but every LATER token
    // scores against the corrupted key. Continuing both engines past the
    // batch and comparing token by token is what turns that from a
    // coin-flip into a standing check.
    for (i, &tok) in TAIL.iter().enumerate() {
        let seq_next = sequential
            .forward(tok)
            .expect("sequential tail forward must succeed");
        let batched_next = batched
            .forward(tok)
            .expect("batched tail forward must succeed");
        assert_eq!(
            batched_next, seq_next,
            "top_k = {top_k}: tail token {i} after a batched T=2 DSA call \
             must match the sequential run; a mismatch means the batch left \
             different persistent state behind — most likely an indexer key \
             written into the wrong row's (or another row's key into this \
             row's) cache slot"
        );
    }
}

/// [`llama_rs::model::FORWARD_BATCH_PASS_COUNT`] must advance by exactly 1
/// per `process_tokens` call, regardless of row count. The contract lives on
/// [`llama_rs::model::speculative::SpeculativeBackend::forward_batch`]: "a
/// correct batching implementation increments it once per call; a
/// loop-based implementation would increment once per token." The counter's
/// job is to separate a batched implementation from a loop-based one — NOT
/// to count kernel launches. `process_tokens` is one call handling T rows,
/// so a T=2 call must advance the counter by exactly 1, the same as the CPU
/// path's `forward_batch`.
#[cfg(any(debug_assertions, feature = "diagnostics"))]
#[test]
fn gpu_batched_pass_count_advances_once_per_call() {
    use llama_rs::backend::cuda::deepseek_gpu::{RowMask, RowSelect};
    use llama_rs::model::FORWARD_BATCH_PASS_COUNT;
    use std::sync::atomic::Ordering;

    let _guard = DSA_RUN_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (_dir, path) = common::write_tiny_glm_dsa_gguf_full(64);
    let mut gpu = build_gpu_fixture(&path, None);

    let before = FORWARD_BATCH_PASS_COUNT.load(Ordering::Relaxed);
    let mask = RowMask {
        logits: RowSelect::All,
        hidden: RowSelect::None,
    };
    gpu.process_tokens(&[3, 4], mask)
        .expect("T=2 batched call must succeed");
    let after = FORWARD_BATCH_PASS_COUNT.load(Ordering::Relaxed);

    assert_eq!(
        after - before,
        1,
        "process_tokens is one call handling T rows; the counter must \
         advance by exactly 1 regardless of T, matching the CPU path's \
         forward_batch and the trait contract on SpeculativeBackend"
    );
}

/// Task 6: prefill must actually route through `process_tokens` in chunks of
/// `MAX_BATCH_ROWS`, not the pre-Task-6 per-token loop.
///
/// Drives the fixture through `GpuModelWrapper::forward` (the real
/// `Model::forward` entry point `Engine` uses), not `process_tokens`
/// directly, so this exercises `GpuModelWrapper::forward`'s call into
/// `GpuInference::prefill_tokens` and `DeepSeekGpuInference`'s override of
/// it — the actual code path Task 6 changed.
///
/// N = 11 is deliberate: `N - 1 = 10` prefill rows is NOT a multiple of
/// `MAX_BATCH_ROWS` (8), so chunking is 8 + 2 (two chunks), which catches an
/// off-by-one in the chunking logic that an exact multiple (e.g. 16) would
/// hide. Expected delta on `FORWARD_BATCH_PASS_COUNT`:
/// `ceil((N - 1) / MAX_BATCH_ROWS) + 1` = `ceil(10 / 8) + 1` = `2 + 1` = `3`.
/// The trailing `+ 1` is the final `forward(tokens[last_idx])` call in
/// `GpuModelWrapper::forward`, which stays T=1 because the wrapper only
/// needs logits from the last row.
#[cfg(any(debug_assertions, feature = "diagnostics"))]
#[test]
fn gpu_prefill_batches_through_process_tokens() {
    use llama_rs::backend::GpuModelWrapper;
    use llama_rs::backend::cuda::deepseek_gpu::{DeepSeekGpuInference, MAX_BATCH_ROWS};
    use llama_rs::model::{FORWARD_BATCH_PASS_COUNT, Model};
    use std::sync::Arc;
    use std::sync::atomic::Ordering;

    let _guard = DSA_RUN_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (_dir, path) = common::write_tiny_glm_dsa_gguf_full(64);
    const PROMPT: &[u32] = &[3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 3];
    assert_eq!(PROMPT.len(), 11, "N must be 11 for this oracle's math");

    let loader = llama_rs::model::ModelLoader::load(&path).expect("fixture must load");
    let mut model = llama_rs::model::build_glm_model(&loader).expect("fixture must build");
    model.set_dsa_top_k(None);
    let config = model.config().clone();
    let architecture = model.architecture();
    let gpu = DeepSeekGpuInference::from_model(model, 64, None, None)
        .expect("fused GPU path must build from the fixture");
    let wrapper = GpuModelWrapper::new(gpu, config, architecture);

    let backend: Arc<dyn llama_rs::backend::Backend> =
        Arc::new(llama_rs::backend::cpu::CpuBackend::default());
    let mut ctx = wrapper.create_context(backend);

    let before = FORWARD_BATCH_PASS_COUNT.load(Ordering::Relaxed);
    wrapper
        .forward(PROMPT, &mut ctx)
        .expect("wrapper forward over the N-token prompt must succeed");
    let after = FORWARD_BATCH_PASS_COUNT.load(Ordering::Relaxed);

    let prefill_rows = PROMPT.len() - 1;
    let expected = prefill_rows.div_ceil(MAX_BATCH_ROWS) + 1;
    assert_eq!(
        after - before,
        expected,
        "prefill of {prefill_rows} rows must chunk through process_tokens in \
         groups of MAX_BATCH_ROWS ({MAX_BATCH_ROWS}), plus the final \
         single-row forward call; a per-token loop would advance the \
         counter by {} instead",
        PROMPT.len()
    );
}

/// Builds the tiny GLM-DSA fixture on the fused GPU path with expert
/// STREAMING enabled, returning the inference handle and the store whose
/// `stats()` counts fetches.
///
/// `build_gpu_fixture` above deliberately passes no store, so every existing
/// oracle in this file exercises the resident expert path. The union fetch
/// only exists on the streamed path, so it needs its own fixture.
fn build_streamed_gpu_fixture(
    path: &std::path::Path,
    budget_bytes: u64,
) -> (
    llama_rs::backend::cuda::deepseek_gpu::DeepSeekGpuInference,
    std::sync::Arc<llama_rs::model::streaming::ExpertStore>,
) {
    use llama_rs::backend::cuda::deepseek_gpu::DeepSeekGpuInference;
    use llama_rs::model::ModelSource;
    use llama_rs::model::streaming::{CacheMode, StreamingConfig};

    let mut loader = llama_rs::model::ModelLoader::load(path).expect("fixture must load");
    loader.set_streaming(StreamingConfig {
        enabled: true,
        cache: CacheMode::Lru,
        budget_bytes: Some(budget_bytes),
        ..Default::default()
    });
    let store = loader
        .expert_store()
        .expect("set_streaming(enabled) always constructs a store");
    let mut model = llama_rs::model::build_glm_model(&loader).expect("fixture must build");
    model.set_dsa_top_k(None);
    let gpu =
        DeepSeekGpuInference::from_model(model, 64, Some(std::sync::Arc::clone(&store)), None)
            .expect("fused GPU path must build from the streamed fixture");
    (gpu, store)
}

/// `hits + misses` is exactly the number of `get_many`-driven expert
/// accesses (see `StoreStats`).
fn store_fetches(store: &llama_rs::model::streaming::ExpertStore) -> u64 {
    let s = store.stats();
    s.hits + s.misses
}

/// Routed-expert accesses at the fused path's fetch layer: one per union
/// expert per MoE layer, whether it is served from VRAM (a cache hit, which
/// never reaches the RAM store) or fetched from the store and uploaded (a
/// miss). This is the fetch counter the union is supposed to move; the
/// store's own counters only see the VRAM misses.
fn expert_fetches(gpu: &llama_rs::backend::cuda::deepseek_gpu::DeepSeekGpuInference) -> u64 {
    let s = gpu.vram_cache_stats();
    s.hits + s.misses
}

/// The streamed MoE path must (a) fetch each routed expert ONCE per layer
/// per batch rather than once per row, and (b) still give every row its own
/// experts scaled by its own gate weights, in its own selection order.
///
/// What would have to break for this to fail:
///   - Dropping the union (fetching per row) makes the fetch-count assert
///     fail: it would read the per-row total (12) rather than the unioned
///     count (11).
///   - Crossing gate weights between rows — the dangerous mutation, e.g.
///     reducing row 1's slots with `routes[0]`'s weights — changes at least
///     one row's logits and trips the byte-identity assert.
///   - Indexing the expert-output slots by anything that collides across
///     rows or positions (e.g. `position` instead of `row * top_k +
///     position`) makes one row consume another's expert output and trips
///     byte-identity.
///
/// The asserted fetch counts are also the fixture PRECONDITION, per the
/// standing rule that a fixture must be shown to have the property the test
/// needs. This fixture has 4 experts and `top_k = 2`, so a single MoE
/// layer's two-row union is in [2, 4]: 2 iff the rows route identically, 4
/// iff they are disjoint, 3 iff they overlap in exactly one expert and
/// differ in the other. Across three MoE layers, 11 decomposes ONLY as
/// 3 + 4 + 4 — so asserting 11 proves that at least one MoE layer routes the
/// two rows to overlapping-but-not-identical expert sets, which is the only
/// shape in which dedup is exercised at all. A total of 6 (all layers
/// identical) or 12 (all layers disjoint) would leave dedup untested.
///
/// This fixture cannot be made to split a union across
/// `chunk_union_by_budget` chunks: `validate_budget` rejects any budget below
/// `top_k * largest_expert * 2` at build time, and that floor already buys
/// headroom for 4 experts — the entire expert count here — so one chunk
/// always suffices. The budget used is that exact floor, the tightest legal
/// setting and so the one under the most eviction pressure.
///
/// It also cannot catch an ARRIVAL-ORDER reduce, and no `top_k = 2` fixture
/// can: `ffn_accum` is zeroed at the top of every MoE layer, so a two-position
/// reduce computes `0 + a + b`, IEEE-754 addition is commutative for two
/// terms, and the shared expert is added last either way. Verified by running
/// the mutation, not by argument. That property is covered by
/// `gpu_streamed_t2_reduces_slots_in_selection_order_not_arrival_order`
/// below, on a `top_k = 3` fixture.
#[test]
fn gpu_streamed_t2_unions_the_fetch_and_keeps_per_row_gate_weights() {
    use llama_rs::backend::GpuInference;
    use llama_rs::backend::cuda::deepseek_gpu::{RowMask, RowSelect};

    let _guard = DSA_RUN_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (_dir, path) = common::write_tiny_glm_dsa_gguf_full(64);
    const PREFIX: &[u32] = &[3, 4];
    const PAIR: [u32; 2] = [5, 6];
    // 3 MoE layers x top_k 2. The fixture declares `block_count = 5` but the
    // last block is the MTP `nextn` head, so the main model runs 4 blocks, of
    // which `leading_dense_block_count = 1` is dense.
    const MOE_LAYERS: u64 = 3;
    const TOP_K: u64 = 2;
    const PER_ROW_FETCHES: u64 = MOE_LAYERS * TOP_K;
    /// Distinct experts fetched across all MoE layers once the two rows'
    /// selections are unioned. See the doc comment for why 11 pins the
    /// fixture's routing shape exactly.
    const UNION_FETCHES: u64 = 11;

    // `top_k (2) * largest expert (3 tensors x 32 hidden x 16 inter x 4
    // bytes = 6144) * 2`. If the fixture's shape ever drifts, `build_model`
    // rejects this budget with the exact required figure in the message.
    const BUDGET: u64 = 2 * 6144 * 2;

    let (mut sequential, _seq_store) = build_streamed_gpu_fixture(&path, BUDGET);
    for &t in PREFIX {
        sequential.prefill_token(t).expect("prefill must succeed");
    }
    let seq_before = expert_fetches(&sequential);
    let seq_logits_0 = sequential
        .forward(PAIR[0])
        .expect("first sequential streamed forward must succeed");
    let seq_logits_1 = sequential
        .forward(PAIR[1])
        .expect("second sequential streamed forward must succeed");
    let seq_fetches = expert_fetches(&sequential) - seq_before;

    // Cross-oracle against the RESIDENT path, so the streamed reference above
    // is not merely self-consistent. The resident path fetches nothing and
    // pre-dates this task entirely; the streamed path reaches the same swiglu
    // kernels with the same weights through a completely different sourcing
    // route. Byte-identity, not a tolerance: same kernels, same accumulation
    // order, same data.
    let mut resident = build_gpu_fixture(&path, None);
    for &t in PREFIX {
        resident.prefill_token(t).expect("prefill must succeed");
    }
    let resident_logits_0 = resident
        .forward(PAIR[0])
        .expect("resident forward must succeed");
    assert_eq!(
        seq_logits_0, resident_logits_0,
        "a single streamed forward must be byte-identical to the same forward \
         on the resident expert path — streaming only changes where an \
         expert's bytes come from, never the arithmetic"
    );

    let (mut batched, _bat_store) = build_streamed_gpu_fixture(&path, BUDGET);
    for &t in PREFIX {
        batched.prefill_token(t).expect("prefill must succeed");
    }
    let bat_before = expert_fetches(&batched);
    // Post-dedup union length, summed over the call's MoE layers. See
    // `MOE_UNION_EXPERT_TOTAL`: this is the only counter that sees the dedup
    // unconditionally, so it is what makes dropping `seen` a RED test.
    #[cfg(any(debug_assertions, feature = "diagnostics"))]
    let union_len_before = llama_rs::backend::cuda::deepseek_gpu::MOE_UNION_EXPERT_TOTAL
        .load(std::sync::atomic::Ordering::Relaxed);
    let rows = batched
        .process_tokens(
            &PAIR,
            RowMask {
                logits: RowSelect::All,
                hidden: RowSelect::None,
            },
        )
        .expect("batched T=2 streamed call must succeed");
    let union_fetches = expert_fetches(&batched) - bat_before;
    #[cfg(any(debug_assertions, feature = "diagnostics"))]
    {
        let union_len = llama_rs::backend::cuda::deepseek_gpu::MOE_UNION_EXPERT_TOTAL
            .load(std::sync::atomic::Ordering::Relaxed)
            - union_len_before;
        assert_eq!(
            union_len,
            UNION_FETCHES as usize,
            "the summed DEDUPED union length over the call's {MOE_LAYERS} MoE \
             layers must be {UNION_FETCHES}; dropping the `seen` dedup makes \
             it {}, the un-deduped per-row total, which is the mutation the \
             fetch-count assert below cannot always see",
            2 * PER_ROW_FETCHES
        );
    }

    assert_eq!(rows.len(), 2);
    assert_eq!(
        rows[0].logits.as_ref().expect("row 0 logits"),
        &seq_logits_0,
        "row 0 of a T=2 streamed batched call must be \
             byte-identical to the first sequential streamed forward"
    );
    assert_eq!(
        rows[1].logits.as_ref().expect("row 1 logits"),
        &seq_logits_1,
        "row 1 of a T=2 streamed batched call must be \
             byte-identical to the second sequential streamed forward; a \
             mismatch here means the union changed the math — most likely \
             row 1 was reduced with row 0's gate weights, or the two rows \
             collided in the expert-output slots"
    );

    assert_eq!(
        seq_fetches,
        2 * PER_ROW_FETCHES,
        "precondition — two sequential single-row \
             forwards must each fetch top_k experts at each of the three MoE \
             layers, with no dedup available across separate calls"
    );
    assert_eq!(
        union_fetches, UNION_FETCHES,
        "the T=2 union must fetch {UNION_FETCHES} \
             experts, not {seq_fetches}. That exact count also pins the \
             fixture precondition this oracle needs — see the doc comment: \
             a per-layer union of two rows of top_k 2 is in [2, 4], so 11 \
             across three MoE layers decomposes only as 3+4+4, which means \
             one layer routes the two rows to overlapping-but-different \
             expert sets. {seq_fetches} would mean the union was dropped"
    );
    assert!(
        union_fetches < seq_fetches,
        "the whole point of the union is fetching less"
    );
}

/// Each row's expert slots must be reduced in THAT ROW's selection order, not
/// in the order the union fetch happened to deliver the experts.
///
/// Separate fixture because the `top_k = 2` oracle above provably cannot see
/// this. `ffn_accum` is memset to zero at the top of every MoE layer, so a
/// two-position reduce is `0 + a + b`; IEEE-754 addition of two terms is
/// commutative bit-for-bit, and the shared expert is appended last in either
/// order, so an arrival-order reduce produces an identical bit pattern. Three
/// positions are associativity-sensitive — `(a + b) + c` and `(a + c) + b`
/// differ in the last bits for generic inputs — which is the entire reason
/// this fixture raises `expert_used_count` to 3.
///
/// The mutation this exists to catch: dropping the separate selection-order
/// reduce pass and instead calling `scale_add_slot` from inside the apply loop
/// as each expert arrives. Observed RED against this test (GLM-5.2 phase 6d,
/// Task 5 fix round); observed GREEN against the `top_k = 2` oracle above,
/// which is why that oracle's claim to cover arrival order was wrong and has
/// been corrected.
///
/// Why the mutation bites here and not at T=1: the union is built row-major,
/// so row 0's arrival order is always its own selection order and a
/// single-row call can never diverge. Row 1's experts arrive in union order —
/// the ones row 0 already introduced first, in ROW 0's order, then row 1's
/// new ones — which is a different permutation from row 1's selection order
/// unless the two happen to coincide. With 3 positions drawn from 4 experts
/// across 3 MoE layers, they do not.
///
/// Preconditions, asserted rather than assumed: the summed deduped union
/// length pins the routing shape. A per-layer two-row union of `top_k = 3`
/// over 4 experts is 3 (identical sets) or 4 (differing sets), so the
/// per-layer union is strictly smaller than the 6 a per-row fetch would pull
/// either way, and the total across 3 layers lands in [9, 12].
#[test]
fn gpu_streamed_t2_reduces_slots_in_selection_order_not_arrival_order() {
    use llama_rs::backend::GpuInference;
    use llama_rs::backend::cuda::deepseek_gpu::{RowMask, RowSelect};

    let _guard = DSA_RUN_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (_dir, path) = common::write_tiny_glm_dsa_gguf_full_expert_top_k(64, 3);
    const PREFIX: &[u32] = &[3, 4];
    const PAIR: [u32; 2] = [5, 6];
    const MOE_LAYERS: u64 = 3;
    const TOP_K: u64 = 3;
    // `top_k (3) * largest expert (3 tensors x 32 hidden x 16 inter x 4 bytes
    // = 6144) * 2` — `ExpertStore::validate_budget`'s floor, which scales with
    // `top_k` and so is larger here than in the oracle above.
    const BUDGET: u64 = TOP_K * 6144 * 2;

    let (mut sequential, _seq_store) = build_streamed_gpu_fixture(&path, BUDGET);
    for &t in PREFIX {
        sequential.prefill_token(t).expect("prefill must succeed");
    }
    let seq_before = expert_fetches(&sequential);
    let seq_logits_0 = sequential
        .forward(PAIR[0])
        .expect("first sequential streamed forward must succeed");
    let seq_logits_1 = sequential
        .forward(PAIR[1])
        .expect("second sequential streamed forward must succeed");
    let seq_fetches = expert_fetches(&sequential) - seq_before;
    assert_eq!(
        seq_fetches,
        2 * MOE_LAYERS * TOP_K,
        "precondition — each sequential single-row forward fetches top_k \
         experts at each MoE layer, with no dedup available across calls"
    );

    let (mut batched, _bat_store) = build_streamed_gpu_fixture(&path, BUDGET);
    for &t in PREFIX {
        batched.prefill_token(t).expect("prefill must succeed");
    }
    let bat_before = expert_fetches(&batched);
    #[cfg(any(debug_assertions, feature = "diagnostics"))]
    let union_len_before = llama_rs::backend::cuda::deepseek_gpu::MOE_UNION_EXPERT_TOTAL
        .load(std::sync::atomic::Ordering::Relaxed);
    let rows = batched
        .process_tokens(
            &PAIR,
            RowMask {
                logits: RowSelect::All,
                hidden: RowSelect::None,
            },
        )
        .expect("batched T=2 streamed call must succeed");
    let union_fetches = expert_fetches(&batched) - bat_before;
    #[cfg(any(debug_assertions, feature = "diagnostics"))]
    {
        let union_len = llama_rs::backend::cuda::deepseek_gpu::MOE_UNION_EXPERT_TOTAL
            .load(std::sync::atomic::Ordering::Relaxed)
            - union_len_before;
        assert!(
            (MOE_LAYERS * TOP_K..=MOE_LAYERS * (TOP_K + 1)).contains(&(union_len as u64)),
            "precondition — the summed deduped union length over {MOE_LAYERS} \
             MoE layers must land in [{}, {}] for a top-3-of-4 fixture; got \
             {union_len}",
            MOE_LAYERS * TOP_K,
            MOE_LAYERS * (TOP_K + 1)
        );
    }

    assert_eq!(rows.len(), 2);
    assert_eq!(
        rows[0].logits.as_ref().expect("row 0 logits"),
        &seq_logits_0,
        "row 0 of a T=2 streamed call must be byte-identical to the first \
         sequential streamed forward"
    );
    assert_eq!(
        rows[1].logits.as_ref().expect("row 1 logits"),
        &seq_logits_1,
        "row 1 of a T=2 streamed call must be byte-identical to the second \
         sequential streamed forward. At top_k 3 this assert is also the \
         arrival-order oracle: row 1's experts arrive in union order, which \
         is not row 1's selection order, so reducing them as they arrive \
         instead of through the indexed `expert_slots` changes row 1's last \
         bits"
    );
    assert!(
        union_fetches < seq_fetches,
        "the union must still fetch strictly fewer experts than two \
         per-row calls ({union_fetches} vs {seq_fetches})"
    );
}

// ============================================================================
// Real GLM-5.2 Q8_0 on a CUDA host (streamed GPU). ~747 GB / 17 shards; gated on
// every shard being present so this file stays green elsewhere.
// ============================================================================

fn glm52_gguf_path() -> Option<String> {
    let home = std::env::var("HOME").ok()?;
    let dir = format!("{home}/models/GLM-5.2-Q8_0/Q8_0");
    for shard in 1..=17u32 {
        let path = format!("{dir}/GLM-5.2-Q8_0-{shard:05}-of-00017.gguf");
        if !std::path::Path::new(&path).exists() {
            eprintln!("Skipping: real GLM-5.2 Q8_0 not fully present ({path} missing)");
            return None;
        }
    }
    Some(format!("{dir}/GLM-5.2-Q8_0-00001-of-00017.gguf"))
}

/// One streamed GPU load at a time (unified memory; budget set at runtime via `available_ram_bytes()`).
static GLM52_GPU_HEAVY: std::sync::Mutex<()> = std::sync::Mutex::new(());

const GLM52_PROMPT: &str = "The capital of France is";
const GLM52_MAX_TOKENS: usize = 6;

fn run_real_glm52_gpu(dsa_enabled: bool, dsa_top_k: Option<usize>) -> String {
    use llama_rs::model::streaming::{CacheMode, StreamingConfig};
    let path = glm52_gguf_path().expect("caller must check glm52_gguf_path() first");
    let available = llama_rs::model::streaming::available_ram_bytes();
    let engine = llama_rs::Engine::load(llama_rs::EngineConfig {
        model_path: path,
        temperature: 0.0,
        max_tokens: GLM52_MAX_TOKENS,
        max_context_len: Some(256),
        use_gpu: true,
        dsa_enabled,
        dsa_top_k,
        streaming: Some(StreamingConfig {
            enabled: true,
            cache: CacheMode::Lru,
            // `/4`, not the CLI's usual `/2`: on this unified-memory host the
            // MemAvailable figure `available_ram_bytes()` reports is the same
            // physical pool the GPU allocates from, so a half-of-available
            // expert budget stacks on top of the ~21.5 GB device-resident
            // dense core, the fused path's 12 GiB VRAM expert cache and the
            // mmap page cache, and OOMs. `/2` is fine on a discrete GPU, where
            // the device allocations come out of separate VRAM.
            budget_bytes: Some(available / 4),
            ..Default::default()
        }),
        ..Default::default()
    })
    .expect("real GLM-5.2 Q8_0 must load on the streamed GPU path");
    let out = engine
        .generate(GLM52_PROMPT, GLM52_MAX_TOKENS)
        .expect("streamed GPU greedy decode must succeed");
    eprintln!("[glm52-gpu] dsa={dsa_enabled} top_k={dsa_top_k:?} out={out:?}");
    out
}

/// The spec's phase-6c bar: streamed GPU, DSA-on == DSA-off below top_k
/// (`index_topk = 2048` from the checkpoint's own metadata vs. a 5-token
/// prompt), proving the whole device DSA path is transparent when selection
/// covers everything.
#[test]
#[ignore = "two streamed GPU loads of the real 747 GB checkpoint; run on a CUDA host with the full checkpoint present"]
fn glm52_real_gpu_dsa_on_matches_dense_below_topk() {
    let Some(_p) = glm52_gguf_path() else { return };
    let _guard = GLM52_GPU_HEAVY.lock().unwrap_or_else(|e| e.into_inner());

    let dense = run_real_glm52_gpu(false, None);
    let dsa_on = run_real_glm52_gpu(true, None);
    assert!(
        !dense.is_empty(),
        "streamed GPU dense decode produced no output"
    );
    assert_eq!(
        dsa_on, dense,
        "streamed GPU DSA-on (top_k=2048) must equal dense below top_k"
    );
}

/// Sparsity genuinely engaged on the real weights: force top_k down to 4 so
/// selection prunes, and require a deterministic, non-empty decode. Not
/// compared against dense (it legitimately differs) and not pinned to a
/// golden string (clean-room: no reference implementation to derive one from).
#[test]
#[ignore = "two more streamed GPU loads of the real 747 GB checkpoint; run on a CUDA host with the full checkpoint present"]
fn glm52_real_gpu_sparse_topk_is_deterministic() {
    let Some(_p) = glm52_gguf_path() else { return };
    let _guard = GLM52_GPU_HEAVY.lock().unwrap_or_else(|e| e.into_inner());

    let first = run_real_glm52_gpu(true, Some(4));
    let second = run_real_glm52_gpu(true, Some(4));
    assert!(
        !first.is_empty(),
        "sparse streamed GPU decode produced no output"
    );
    assert_eq!(
        first, second,
        "sparse streamed GPU decode must be deterministic"
    );
}

/// Prompt logits for the real GLM-5.2 checkpoint through a streamed load —
/// CPU or fused GPU — with DSA forced sparse at `dsa_top_k`, well under the
/// checkpoint's own `index_topk: 2048` metadata value, so selection actually
/// prunes and the `Shared`-layer reuse path in `forward_deepseek_layer` /
/// `DeepSeekGpuInference` engages across the real 78-layer schedule (`Full`
/// at 0,1,2,6,10,...,74 per `.notes/CAI-41-facts.md`), not just the 4-layer
/// synthetic fixture `gpu_and_cpu_sparse_selection_agree` exercises.
///
/// Uses `Engine::load` (not the direct `ModelLoader`/`build_glm_model` path
/// `dsa_logits` uses for the tiny fixture) because only `Engine` wires up
/// the streamed `ExpertStore` this checkpoint needs to fit in host/device
/// memory at all.
fn run_real_glm52_logits(use_gpu: bool, dsa_top_k: usize) -> Vec<f32> {
    use llama_rs::model::streaming::{CacheMode, StreamingConfig};
    let path = glm52_gguf_path().expect("caller must check glm52_gguf_path() first");
    let available = llama_rs::model::streaming::available_ram_bytes();
    let engine = llama_rs::Engine::load(llama_rs::EngineConfig {
        model_path: path,
        temperature: 0.0,
        max_tokens: 1,
        max_context_len: Some(256),
        use_gpu,
        dsa_enabled: true,
        dsa_top_k: Some(dsa_top_k),
        streaming: Some(StreamingConfig {
            enabled: true,
            cache: CacheMode::Lru,
            // Same `/4` budget as `run_real_glm52_gpu`, for the same reason:
            // on this unified-memory host `available_ram_bytes()` reports
            // the same physical pool the GPU allocates from, so this must
            // leave headroom under the CPU path too, not just the GPU one.
            budget_bytes: Some(available / 4),
            ..Default::default()
        }),
        ..Default::default()
    })
    .expect("real GLM-5.2 Q8_0 must load on the streamed path");

    let formatted = engine.chat_template().wrap_prompt(GLM52_PROMPT);
    let tokens = engine
        .tokenizer()
        .encode(&formatted, engine.add_bos())
        .expect("prompt must tokenize");
    assert!(
        tokens.len() > dsa_top_k,
        "prompt must tokenize to more than dsa_top_k ({dsa_top_k}) tokens for \
         sparsity to actually prune anything; got {} tokens",
        tokens.len()
    );

    let mut ctx = engine.create_inference_context();
    #[cfg(any(debug_assertions, feature = "diagnostics"))]
    let reuse_before =
        llama_rs::model::DSA_SELECTION_REUSE_COUNT.load(std::sync::atomic::Ordering::Relaxed);
    let logits = engine
        .model()
        .forward(&tokens, &mut ctx)
        .expect("prompt forward must produce logits");
    #[cfg(any(debug_assertions, feature = "diagnostics"))]
    {
        let reuse_after =
            llama_rs::model::DSA_SELECTION_REUSE_COUNT.load(std::sync::atomic::Ordering::Relaxed);
        assert!(
            reuse_after > reuse_before,
            "{} backend never reused a Full layer's selection on a Shared \
             layer at dsa_top_k={dsa_top_k} against the real schedule (57 of \
             78 layers are Shared) — the sparse/reuse path this test exists \
             to measure did not actually engage",
            if use_gpu { "GPU" } else { "CPU" }
        );
    }
    logits.as_f32().expect("logits are f32").to_vec()
}

/// Quantifies whether DSA index reuse amplifies CPU/fused-GPU selection
/// divergence at PRODUCTION depth — real GLM-5.2 weights, the real 78-layer
/// schedule (21 `Full` / 57 `Shared`) — rather than only the 4-layer
/// synthetic fixture `gpu_and_cpu_sparse_selection_agree` exercises there
/// (measured gap on that fixture: L2 ~4.8e-6 against a ~0.21 "mutation"
/// signal, i.e. a genuine selection difference reads more than five orders
/// of magnitude larger than the two score kernels' summation-order noise).
///
/// The open risk this closes: reuse means one `Full` layer's near-tied
/// top-k selection propagates UNCHANGED to every `Shared` layer that
/// inherits it, instead of each layer re-rolling its own selection
/// independently. A borderline CPU/GPU disagreement at a single `Full`
/// layer is therefore no longer a one-layer event — on the real schedule it
/// rides through however many `Shared` layers follow before the next `Full`
/// one (up to 3, at this cadence). If reuse AMPLIFIES rather than merely
/// propagates a disagreement, the real checkpoint's CPU/GPU gap should be
/// dramatically larger, relative to logit scale, than the fixture's.
///
/// This cannot pair a live dense-vs-dense reading from the real checkpoint
/// the way `gpu_and_cpu_sparse_selection_agree` does for the fixture: that
/// test reloads the (instant, tiny-fixture-sized) GGUF four times to get
/// `dense_gap` and `sparse_gap` from both backends, and neither the CPU nor
/// the fused-GPU model exposes a way to change `dsa_top_k` after
/// `Engine::load` (`DeepSeekGpuInference`'s `top_k` is fixed into `DsaGpu`
/// at construction), so a live dense pairing here would cost two MORE
/// streamed loads of a 747 GB checkpoint on top of the two this test
/// already spends. That is not a cost to add just to build the tolerance
/// this test asserts, so the bound below is reasoned from the fixture's
/// already-measured noise order and a plain float32-accumulation argument,
/// not from a paired live measurement — see the reasoning inline at the
/// assertion.
#[test]
#[ignore = "two streamed loads (CPU + fused GPU) of the real 747 GB checkpoint; run on a CUDA host with the full checkpoint present"]
fn glm52_real_cpu_gpu_sparse_selection_agree() {
    let Some(_p) = glm52_gguf_path() else { return };
    let _guard = GLM52_GPU_HEAVY.lock().unwrap_or_else(|e| e.into_inner());

    // Well under the checkpoint's own `index_topk: 2048`, so selection
    // genuinely prunes rather than degenerating to the dense-equivalent
    // `seq_len <= top_k` case (see `run_real_glm52_logits`'s length assert).
    const REAL_DSA_TOP_K: usize = 4;

    let cpu_logits = run_real_glm52_logits(false, REAL_DSA_TOP_K);
    let gpu_logits = run_real_glm52_logits(true, REAL_DSA_TOP_K);

    let gap = l2(&cpu_logits, &gpu_logits);
    let max_abs = cpu_logits
        .iter()
        .zip(&gpu_logits)
        .fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
    let norm = cpu_logits.iter().map(|x| x * x).sum::<f32>().sqrt();
    let rel_gap = gap / norm.max(1e-12);
    eprintln!(
        "[glm52-real-dsa-parity] top_k={REAL_DSA_TOP_K} vocab={} L2 gap={gap:.6e} \
         max_abs={max_abs:.6e} ||cpu logits||={norm:.6e} relative L2={rel_gap:.6e}",
        cpu_logits.len()
    );

    // Bound reasoning, no live dense floor available (see the doc comment
    // above for why): float32 summation-order noise across a reduction of
    // n terms accumulates roughly like sqrt(n) * f32::EPSILON under a
    // random-walk model of rounding error. The DSA score and MLA attention
    // reductions here sum at most a few thousand terms (index_topk = 2048,
    // hidden-size-scale dot products) per layer across 78 layers, which
    // puts a purely numerical relative gap many orders of magnitude below
    // 1% — consistent with the fixture's directly-measured ~1e-6-scale
    // dense_gap. A genuine selection DISAGREEMENT, by contrast, means the
    // two backends attended to a different subset of real tokens — an O(1)
    // relative change to that layer's attention output and everything
    // downstream of it, the same order the fixture's ~0.21 mutation signal
    // reflects. 5% relative L2 sits comfortably above any plausible
    // float-noise floor and comfortably below what a genuine
    // reuse-amplified disagreement would produce, without being tuned to a
    // number this test cannot independently measure on the real checkpoint.
    const REL_GAP_BOUND: f32 = 0.05;
    assert!(
        rel_gap <= REL_GAP_BOUND,
        "CPU/GPU relative logit L2 divergence {rel_gap:.6e} exceeds \
         {REL_GAP_BOUND}: index reuse across the real 78-layer schedule may \
         be amplifying a borderline top-k disagreement rather than merely \
         propagating it (read this against gpu_and_cpu_sparse_selection_agree's \
         fixture-level ~4.8e-6 noise floor / ~0.21 genuine-difference signal)"
    );
}

// ============================================================================
// Task 8 (phase 6d): real-model capstone. The whole batched-forward + GPU-MTP
// branch exists to earn two claims on the real 747 GB GLM-5.2 Q8_0 weights:
// greedy MTP is a pure speedup (token-identical to plain decode), and batched
// prefill is not slower than the per-token loop it replaced. Both are gated on
// the full checkpoint being present (`glm52_gguf_path`) and serialized by the
// `GLM52_GPU_HEAVY` mutex, like every other real-model test in this file.
// ============================================================================

/// The MTP-vs-plain comparison horizon. `max_tokens = 32` (not the existing
/// section's `GLM52_MAX_TOKENS = 6`): six tokens is too few for an acceptance
/// rate to mean anything, and the acceptance number is half the point of this
/// test. A separate constant so the phase-6c tests that depend on
/// `GLM52_MAX_TOKENS = 6` are untouched.
const GLM52_MTP_MAX_TOKENS: usize = 32;

/// Builds the streamed fused-GPU driver for the real checkpoint directly —
/// the same wiring `run_real_glm52_gpu` gets from `Engine::load`, but exposing
/// the concrete `DeepSeekGpuInference` so the prefill A/B below can call
/// `prefill_tokens` and `prefill_token` on it (neither is reachable through
/// `Engine`). `max_seq` sizes the KV cache for the caller's prompt plus
/// headroom; `budget_bytes` is the streaming expert-cache RAM budget the
/// caller picks (see the unified-memory note in `run_real_glm52_gpu` for why
/// it must stay a modest fraction of available RAM).
fn build_real_streamed_gpu(
    max_seq: usize,
    budget_bytes: u64,
    learning: bool,
) -> (
    llama_rs::backend::cuda::deepseek_gpu::DeepSeekGpuInference,
    std::sync::Arc<llama_rs::model::streaming::ExpertStore>,
    usize,
) {
    use llama_rs::backend::cuda::deepseek_gpu::DeepSeekGpuInference;
    use llama_rs::model::ModelSource;
    use llama_rs::model::streaming::{CacheMode, StreamingConfig};

    let path = glm52_gguf_path().expect("caller must check glm52_gguf_path() first");
    let mut loader = llama_rs::model::ModelLoader::load(std::path::Path::new(&path))
        .expect("real GLM-5.2 Q8_0 must load");
    loader.set_streaming(StreamingConfig {
        enabled: true,
        cache: CacheMode::Lru,
        budget_bytes: Some(budget_bytes),
        // `repin: 1` activates the learning cache (heat recording) without a
        // usage-file path; the phase-7 heat test needs heat to actually be
        // recorded for a committed fetch so it can prove a speculative one is
        // NOT. Off (0) for the timing tests, which don't touch heat.
        repin: usize::from(learning),
        ..Default::default()
    });
    let store = loader
        .expert_store()
        .expect("set_streaming(enabled) always constructs a store");
    let model = llama_rs::model::build_glm_model(&loader).expect("real GLM-5.2 model must build");
    let vocab = model.config().vocab_size;
    let gpu =
        DeepSeekGpuInference::from_model(model, max_seq, Some(std::sync::Arc::clone(&store)), None)
            .expect("fused GPU path must build from the real streamed checkpoint");
    (gpu, store, vocab)
}

/// Greedy plain decode of the same tokens through the same engine-wired model,
/// mirroring `Engine::generate`'s plain branch (prefill via the model's own
/// forward, then one `forward` per sampled token, the sampler seeing every
/// committed token). Returns the emitted ids so they can be compared against
/// the MTP run token-for-token.
fn real_glm52_plain_decode(
    engine: &llama_rs::Engine,
    tokens: &[u32],
    max_tokens: usize,
) -> Vec<u32> {
    let eos = engine.tokenizer().special_tokens.eos_token_id;
    let mut sampler = gpu_mtp_sampler(engine.model_config().vocab_size);
    let mut ctx = engine.create_inference_context();

    let mut all = tokens.to_vec();
    let logits = engine
        .model()
        .forward(tokens, &mut ctx)
        .expect("real GLM-5.2 prompt forward must succeed");
    let mut next = sampler.sample(&logits, &all);

    let mut generated = Vec::new();
    while generated.len() < max_tokens {
        generated.push(next);
        all.push(next);
        if next == eos {
            break;
        }
        let logits = engine
            .model()
            .forward(&[next], &mut ctx)
            .expect("real GLM-5.2 decode step must succeed");
        next = sampler.sample(&logits, &all);
    }
    generated
}

/// THE capstone assertion (spec oracle 7): on the real GLM-5.2 weights, greedy
/// MTP produces exactly the tokens plain greedy decode does. MTP is a pure
/// speedup — every emitted token is the main model's own sample; the draft
/// only ever proposes — so any divergence on the real checkpoint is a bug,
/// not a quality trade-off. This is the assertion the whole branch exists to
/// earn, and the tiny fixture (with its dominant `output.weight` column)
/// cannot: only the real weights exercise a genuine draft distribution.
///
/// Two streamed loads: one for the plain reference, one for MTP. They cannot
/// share a load — the MTP path resets and advances the GPU engine's position,
/// so a plain decode after it would attend over MTP's leftover KV.
///
/// Records `MtpStats` (drafted / accepted / acceptance rate / draft_time /
/// verify_time) via eprintln for the report; the acceptance rate is NOT
/// asserted — a low rate is a valid measured outcome, not a failure, and
/// whether MTP is a net win on this hardware is reported in the commit body.
#[test]
#[ignore = "two streamed GPU loads of the real 747 GB checkpoint; run on a CUDA host with the full checkpoint present"]
fn glm52_real_gpu_mtp_matches_plain_decode() {
    let Some(_p) = glm52_gguf_path() else { return };
    let _guard = GLM52_GPU_HEAVY.lock().unwrap_or_else(|e| e.into_inner());

    use llama_rs::model::streaming::{CacheMode, StreamingConfig};
    let path = glm52_gguf_path().expect("checked above");
    let available = llama_rs::model::streaming::available_ram_bytes();
    let engine_cfg = || llama_rs::EngineConfig {
        model_path: path.clone(),
        temperature: 0.0,
        max_tokens: GLM52_MTP_MAX_TOKENS,
        max_context_len: Some(256),
        use_gpu: true,
        use_mtp: true,
        dsa_enabled: true,
        dsa_top_k: None,
        streaming: Some(StreamingConfig {
            enabled: true,
            cache: CacheMode::Lru,
            budget_bytes: Some(available / 4),
            ..Default::default()
        }),
        ..Default::default()
    };

    // Load 1: plain greedy reference.
    let plain_engine =
        llama_rs::Engine::load(engine_cfg()).expect("real GLM-5.2 must load for plain decode");
    let formatted = plain_engine.chat_template().wrap_prompt(GLM52_PROMPT);
    let tokens = plain_engine
        .tokenizer()
        .encode(&formatted, plain_engine.add_bos())
        .expect("prompt must tokenize");
    let plain = real_glm52_plain_decode(&plain_engine, &tokens, GLM52_MTP_MAX_TOKENS);
    assert!(!plain.is_empty(), "plain decode produced no tokens");
    drop(plain_engine);

    // Load 2: MTP through the production hook (`Model::mtp_generate` ->
    // `as_speculative` -> `speculative::mtp_generate`), same tokens, same
    // greedy sampler, same EOS.
    let mtp_engine =
        llama_rs::Engine::load(engine_cfg()).expect("real GLM-5.2 must load for MTP decode");
    let eos = mtp_engine.tokenizer().special_tokens.eos_token_id;
    let mut sampler = gpu_mtp_sampler(mtp_engine.model_config().vocab_size);
    let mut ctx = mtp_engine.create_inference_context();
    let (mtp_tokens, stats) = mtp_engine
        .model()
        .mtp_generate(&tokens, &mut ctx, GLM52_MTP_MAX_TOKENS, eos, &mut sampler)
        .expect("--mtp --gpu on a GLM-5.2 checkpoint with an MTP head must run MTP, not fall back")
        .expect("MTP decode on the real checkpoint must succeed");

    let acceptance = 100.0 * stats.accepted as f32 / stats.drafted.max(1) as f32;
    eprintln!(
        "[glm52-real-mtp] tokens={} drafted={} accepted={} ({acceptance:.1}% acceptance) \
         draft_time={:.1}ms verify_time={:.1}ms",
        mtp_tokens.len(),
        stats.drafted,
        stats.accepted,
        stats.draft_time.as_secs_f64() * 1e3,
        stats.verify_time.as_secs_f64() * 1e3,
    );

    assert_eq!(
        mtp_tokens, plain,
        "greedy MTP on the real GLM-5.2 weights must be token-identical to plain \
         decode: MTP only ever proposes, the main model's sample is always what \
         is emitted, so a divergence is a bug in the draft/verify/rollback path, \
         not a sampling difference"
    );
}

/// Prefill A/B on the real checkpoint: the batched `prefill_tokens` (Task 6's
/// device path, `ceil(N / MAX_BATCH_ROWS)` `process_tokens` calls) against the
/// per-token `prefill_token` loop it replaced, on ONE load. Both trait methods
/// still exist, so this needs no revert build and no second 747 GB load — the
/// per-token loop's body IS the old wrapper's body verbatim, so timing the two
/// on the same loaded model isolates exactly the batching.
///
/// Asserts only `batched <= loop` (not slower); the magnitude is reported, not
/// asserted, because a fixed speedup threshold would be a flaky timing test on
/// a shared box. `PROMPT_LEN = 32` so `ceil(32 / 8) = 4` batched calls vs 32
/// sequential ones is a real ratio. (The plan suggested ~512, but the real
/// model is 747 GB and cannot be resident on this 121 GB box — it MUST stream,
/// and a streamed prefill re-reads routed experts from disk per position once
/// the working set exceeds the cache budget. At 512 the working set dwarfs the
/// budget and the loop re-reads terabytes, so the number measures NVMe
/// bandwidth, not batching, and takes over an hour. 32 keeps the working set
/// inside `available / 4` so the warm-up below actually makes the timed arms
/// cache-resident, the ratio stays real, and the run is tractable.)
///
/// Two things keep the comparison about batching rather than disk I/O:
/// (1) a warm-up `prefill_tokens` pass (its time discarded) before the timed
/// arms faults this 32-token span's routed experts into the cache, and
/// (2) the `available / 4` budget holds that (small) working set resident
/// across both timed arms, so the loop arm re-hits the cache rather than
/// re-reading from disk. What is left is the per-position kernel-launch and
/// dispatch overhead the batching collapses.
///
/// The prompt is a synthetic run of valid token ids (each `< vocab_size`), not
/// a tokenized sentence: `prefill_token`/`prefill_tokens` only advance KV per
/// position and never sample, so the ids' meaning is irrelevant and this keeps
/// the timing free of tokenizer variance.
#[test]
#[ignore = "one streamed GPU load of the real 747 GB checkpoint; run on a CUDA host with the full checkpoint present"]
fn glm52_real_gpu_batched_prefill_beats_the_token_loop() {
    use llama_rs::backend::GpuInference;

    let Some(_p) = glm52_gguf_path() else { return };
    let _guard = GLM52_GPU_HEAVY.lock().unwrap_or_else(|e| e.into_inner());

    const PROMPT_LEN: usize = 32;
    // Streaming budget = `available / 4`, the same fraction `run_real_glm52_gpu`
    // uses and for the same reason: on this UNIFIED-memory box the RAM expert
    // budget draws from the same physical pool as the ~21.5 GB device-resident
    // dense core and the fused path's VRAM expert cache, so a large fraction
    // (e.g. 3/4) OOMs. A 128-token span's routed-expert working set is far
    // smaller than this budget, so it still stays fully resident across both
    // timed arms once the warm-up below has faulted it in — residency here
    // comes from the warm-up, not from an oversized budget.
    let available = llama_rs::model::streaming::available_ram_bytes();
    let (mut gpu, _store, vocab) = build_real_streamed_gpu(PROMPT_LEN + 8, available / 4, false);
    // Valid ids, non-constant so successive positions differ (a constant id
    // would let a degenerate cache path look artificially cheap). Kept well
    // inside vocab.
    let prompt: Vec<u32> = (0..PROMPT_LEN as u32)
        .map(|i| (i * 7 + 13) % (vocab as u32))
        .collect();

    // Warm-up: fault every expert this span routes to into the cache, so the
    // two timed arms below measure batching, not first-touch disk reads. Its
    // own time is discarded.
    gpu.prefill_tokens(&prompt)
        .expect("warm-up prefill of the real checkpoint must succeed");
    gpu.reset();

    // Batched arm: Task 6's `prefill_tokens`.
    let batched_start = std::time::Instant::now();
    gpu.prefill_tokens(&prompt)
        .expect("batched prefill of the real checkpoint must succeed");
    let batched = batched_start.elapsed();

    // Same load, reset to position 0, then the per-token loop.
    gpu.reset();
    let loop_start = std::time::Instant::now();
    for &t in &prompt {
        gpu.prefill_token(t)
            .expect("per-token prefill of the real checkpoint must succeed");
    }
    let looped = loop_start.elapsed();

    eprintln!(
        "[glm52-real-prefill] prompt_len={PROMPT_LEN} MAX_BATCH_ROWS=8 \
         batched={:.1}ms loop={:.1}ms ratio={:.2}x",
        batched.as_secs_f64() * 1e3,
        looped.as_secs_f64() * 1e3,
        looped.as_secs_f64() / batched.as_secs_f64().max(1e-9),
    );

    assert!(
        batched <= looped,
        "batched prefill ({:.1}ms) must not be slower than the per-token loop \
         ({:.1}ms) it replaced — batching the T-row device forward is the point \
         of Tasks 1-6",
        batched.as_secs_f64() * 1e3,
        looped.as_secs_f64() * 1e3,
    );
}

/// Phase 7 (CAI-44) on the real weights: an MTP DRAFT's streamed expert
/// fetches must NOT accumulate routing heat, while a COMMITTED forward does.
/// A draft is speculative — a rejected draft's experts were only proposed —
/// so counting them would bias the persisted usage profile (and auto-pinning)
/// toward experts the main model never committed to.
///
/// Self-validating on one load: the committed `forward_batch` step is what
/// proves heat recording is actually live here (`repin: 1` activates it), so
/// the draft's zero-delta can't pass vacuously — if learning were off, the
/// committed step's delta would be zero too and the test fails its own
/// precondition.
///
/// Sequence on one streamed, learning-active load:
///   prefill → snapshot h0
///   draft(hidden, tok)      (speculative) → snapshot h1; assert h1 == h0
///   forward_batch(&[tok])   (committed)   → snapshot h2; assert h2 total > h1
#[test]
#[ignore = "one streamed GPU load of the real 747 GB checkpoint; run on a CUDA host with the full checkpoint present"]
fn glm52_real_gpu_mtp_draft_does_not_pollute_routing_heat() {
    use llama_rs::model::speculative::SpeculativeBackend;

    let Some(_p) = glm52_gguf_path() else { return };
    let _guard = GLM52_GPU_HEAVY.lock().unwrap_or_else(|e| e.into_inner());

    let available = llama_rs::model::streaming::available_ram_bytes();
    // learning = true so committed fetches record heat (the whole point).
    let (mut gpu, store, vocab) = build_real_streamed_gpu(64, available / 4, true);

    // Total routing heat across all (layer, expert) entries — a scalar the
    // draft must not move and the committed step must.
    let total_heat = |s: &std::sync::Arc<llama_rs::model::streaming::ExpertStore>| -> f32 {
        s.heat_snapshot().iter().map(|(_, h)| *h).sum()
    };

    // A short synthetic prompt of valid ids (the driver has no tokenizer;
    // prefill only advances KV/routes experts, so the ids' meaning is
    // irrelevant — see the prefill A/B test for the same rationale).
    let prompt: Vec<u32> = (0..8u32).map(|i| (i * 7 + 13) % (vocab as u32)).collect();
    let (_pl, prompt_hidden) = gpu.prefill(&prompt).expect("prefill must succeed");
    let h0 = total_heat(&store);

    // A speculative draft: fetches (warms the cache) but must NOT record heat.
    let draft_tok: u32 = 5 % vocab as u32;
    gpu.draft(&prompt_hidden, draft_tok)
        .expect("draft must succeed");
    let h1 = total_heat(&store);
    // Exact equality is valid, not fragile: heat is written only as integer
    // `+= 1.0` bumps (store.rs), so suppressing every bump leaves the sum
    // bit-identical. If heat ever becomes fractional (decay/weighting mid-run),
    // switch this to `(h1 - h0).abs() < 1e-6`.
    assert_eq!(
        h1, h0,
        "an MTP draft's streamed expert fetches must not change routing heat \
         (h0={h0}, h1={h1}); phase 7 regressed and speculative fetches are \
         polluting the learned usage profile"
    );

    // A committed step over the same token: this DOES record heat, proving
    // the store's learning cache is live so the draft's zero-delta above is
    // a real result, not a vacuous one from heat recording being off.
    gpu.forward_batch(&[draft_tok])
        .expect("committed forward_batch must succeed");
    let h2 = total_heat(&store);
    assert!(
        h2 > h1,
        "a COMMITTED forward must record routing heat (h1={h1}, h2={h2}); if it \
         doesn't, learning is inactive and the draft assertion above proved \
         nothing"
    );
}

// ============================================================================
// Task 7 (phase 6d): MTP speculative decoding on the fused GPU path.
//
// The acceptance policy is NOT under test here — it lives once, in
// `speculative::mtp_generate`, and the CPU half already pins it
// (`tests/glm_dsa.rs`). What is under test is this backend's five primitives:
// that `forward_batch` really is one pass, that `draft` produces a usable
// proposal from the draft block at `blk.{num_layers}`, and — the one the trait
// doc says a GPU implementor cannot inherit for free — that `rollback` leaves
// the device in a state a subsequent read cannot see through.
// ============================================================================

/// Long enough (well past the top_k these tests use) and non-repeating enough
/// that the indexer's selection is genuinely sparse, so the draft block's own
/// indexer and cache are actually exercised. Deliberately the same shape as
/// `tests/glm_dsa.rs`'s `MTP_DSA_PROMPT`, which the CPU half uses for the same
/// reason.
const GPU_MTP_PROMPT: &[u32] = &[3, 4, 5, 4, 3, 4, 5, 6, 7, 8, 9, 10, 3, 4, 5];
const GPU_MTP_MAX_TOKENS: usize = 8;
/// No EOS: the fixture's dominant `output.weight` column decides the argmax,
/// and an id the model can actually emit would end runs at unpredictable
/// lengths, making the sequence comparison depend on where EOS landed rather
/// than on whether speculation was exact.
const GPU_MTP_EOS: u32 = u32::MAX;
/// The token [`gpu_probe_logits`] forwards to READ the device state a
/// staged sequence left behind — never compared between the speculative and
/// plain end-to-end paths, which finish at different positions for the same
/// emitted tokens and so are not comparable at all (see
/// [`gpu_mtp_rollback_makes_the_rejected_position_unreachable`]'s second
/// bullet).
///
/// Its only consumer is that rollback test, which forwards it against two
/// runs staged to end at the SAME position and asserts the two logit vectors
/// are identical. The probe attends over every cached position at its own
/// absolute position, so it sees both the cache contents and `pos` — which is
/// what makes it a read of the rejected slot.
const GPU_MTP_PROBE: u32 = 11;

/// Greedy, no repetition penalty: MTP's exactness property is only checkable
/// under greedy decode (see the `--mtp` gate in `engine.rs`), and a
/// repetition penalty would make the two paths' sampler inputs differ in ways
/// unrelated to speculation.
fn gpu_mtp_sampler(vocab_size: usize) -> llama_rs::sampling::Sampler {
    llama_rs::sampling::Sampler::new(
        llama_rs::sampling::SamplerConfig {
            temperature: 0.0,
            repeat_penalty: 1.0,
            ..Default::default()
        },
        vocab_size,
    )
}

/// One more `forward_batch` after a run, returning the probe's logits — a
/// read of everything the run left on the device: the probe attends over
/// every cached position at its own absolute position, so both the KV
/// contents and `pos` itself feed into these numbers.
fn gpu_probe_logits(
    gpu: &mut llama_rs::backend::cuda::deepseek_gpu::DeepSeekGpuInference,
) -> Vec<f32> {
    use llama_rs::model::speculative::SpeculativeBackend;

    let (logits, _hidden) = gpu
        .forward_batch(&[GPU_MTP_PROBE])
        .expect("probe forward must succeed")
        .pop()
        .expect("one row for one probe token");
    logits.as_f32().expect("logits are f32").to_vec()
}

/// MTP speculative decode of [`GPU_MTP_PROMPT`] on the fused GPU path,
/// through the shared `mtp_generate` policy.
fn gpu_mtp_decode(
    path: &std::path::Path,
    top_k: Option<usize>,
) -> (Vec<u32>, llama_rs::model::speculative::MtpStats) {
    let mut gpu = build_gpu_fixture(path, top_k);
    let vocab = 16;
    let mut sampler = gpu_mtp_sampler(vocab);
    llama_rs::model::speculative::mtp_generate(
        &mut gpu,
        GPU_MTP_PROMPT,
        GPU_MTP_MAX_TOKENS,
        GPU_MTP_EOS,
        &mut sampler,
    )
    .expect("GPU MTP speculative decode must succeed")
}

/// Plain (non-speculative) greedy decode of [`GPU_MTP_PROMPT`] on the same
/// path.
///
/// Deliberately mirrors `mtp_generate`'s own no-room-to-speculate branch
/// step for step — prefill, sample, then one `forward_batch(&[next])` per
/// token with the sampler seeing `prompt + generated` — so a divergence from
/// the speculative run can only come from speculation itself, not from a
/// different prefill split or a different repetition-penalty context.
fn gpu_plain_decode(path: &std::path::Path, top_k: Option<usize>) -> Vec<u32> {
    use llama_rs::model::speculative::SpeculativeBackend;

    let mut gpu = build_gpu_fixture(path, top_k);
    let vocab = 16;
    let mut sampler = gpu_mtp_sampler(vocab);

    let mut all_tokens = GPU_MTP_PROMPT.to_vec();
    let (logits, _hidden) = gpu.prefill(GPU_MTP_PROMPT).expect("prefill must succeed");
    let mut next = sampler.sample(&logits, &all_tokens);

    let mut generated = Vec::with_capacity(GPU_MTP_MAX_TOKENS);
    while generated.len() < GPU_MTP_MAX_TOKENS {
        let steps = gpu
            .forward_batch(&[next])
            .expect("single-token forward_batch must succeed");
        generated.push(next);
        all_tokens.push(next);
        let (l, _h) = steps.into_iter().last().expect("one row for one token");
        next = sampler.sample(&l, &all_tokens);
    }
    generated
}

/// (a) + (b) + (c): greedy MTP on the fused GPU path must emit the exact
/// token sequence plain GPU decode emits, speculation must actually fire, and
/// at least one draft must actually be REJECTED so `rollback` runs.
///
/// `assert_eq!` on the ids, not a similarity check: greedy MTP is a pure
/// speedup — every emitted token is the main model's own sample at that
/// position, whether or not the draft agreed — so any divergence is a bug.
///
/// The `drafted > 0 && accepted > 0` pair is what stops that equality from
/// passing trivially with speculation never firing (this branch's
/// most-repeated failure mode), and `drafted > accepted` is what stops it from
/// passing with every draft accepted, which would leave `rollback` — the one
/// method the trait doc says a GPU implementor cannot inherit correctness for
/// — unexercised. No special fixture is needed to force the rejections: the
/// draft block has its own attention/FFN weights and its own private cache, so
/// its proposal disagrees with the main stack's own next-token choice on most
/// steps already (observed: 7 drafts, 2 accepted). That is asserted rather
/// than assumed, so a fixture change that made every draft land fails loudly
/// instead of silently dropping rollback coverage.
///
/// What this test does NOT cover is whether `rollback` actually cleaned up
/// after those rejections, and that is measured rather than assumed: with
/// `rollback` mutated to a no-op `Ok(())`, every assertion here still passed.
/// The fixture plants a dominant `output.weight` column (see
/// `tests/common/mod.rs`), so the greedy argmax turns only on the SIGN of one
/// component of the normed hidden state and survives a wrong attended set —
/// the same reason `gpu_dsa_matches_gpu_dense_below_topk` asserts on logits
/// rather than on decoded text. The rollback oracle is therefore its own test,
/// `gpu_mtp_rollback_makes_the_rejected_position_unreachable`, which stages a
/// rejection directly instead of hoping an end-to-end run surfaces one.
///
/// `top_k = Some(2)` against a 15-token prompt so selection is genuinely
/// sparse, which is the configuration in which the draft block runs its own
/// indexer against its own key cache (the fixture's GGUF schedule makes
/// `blk.4` a `Full` layer and leaves `index_share_for_mtp_iteration` false).
#[test]
fn gpu_mtp_is_token_identical_to_plain_gpu_decode() {
    let _guard = DSA_RUN_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    const TOP_K: usize = 2;
    let (_dir, path) = common::write_tiny_glm_dsa_gguf_full(TOP_K);

    let (speculative, stats) = gpu_mtp_decode(&path, Some(TOP_K));
    let plain = gpu_plain_decode(&path, Some(TOP_K));

    assert!(
        stats.drafted > 0,
        "MTP never drafted, so nothing below proves anything about speculation"
    );
    assert!(
        stats.accepted > 0,
        "MTP drafted {} times but accepted none, so the accept path never ran",
        stats.drafted
    );
    assert!(
        stats.drafted > stats.accepted,
        "every one of {} drafts was accepted, so `rollback` never ran — the \
         fixture no longer mispredicts and this test has stopped covering the \
         one method the trait doc says cannot be inherited for free",
        stats.drafted
    );
    assert_eq!(
        speculative, plain,
        "greedy MTP on the GPU must be token-identical to plain GPU decode"
    );
}

/// `--mtp --gpu` must reach the GPU driver through the engine, not fall back
/// to plain decode.
///
/// Output equality alone cannot be the oracle here: a fallback to plain
/// decode produces exactly the same text (that is MTP's exactness property),
/// so deleting the `as_speculative` override or the `Model::mtp_generate`
/// hook would leave an output-only assertion green and this test — the only
/// one covering the engine wiring — would pin nothing.
///
/// So the oracle is `FORWARD_BATCH_PASS_COUNT`. Both configurations run the
/// same prompt through the same engine to the same output, so the prefill
/// contributes the same number of passes to each; the decode loops then
/// differ exactly by whether speculation fired. Plain decode is one pass per
/// SAMPLED token; a speculative step verifies two tokens in one pass, so each
/// accepted draft removes a pass and the delta is exactly `accepted`. With
/// `accepted > 0` (asserted at the driver level by
/// `gpu_mtp_is_token_identical_to_plain_gpu_decode`) a real speculative run
/// is strictly cheaper; a silent fallback to plain decode lands on equality.
///
/// `ENGINE_MAX_TOKENS` is set well above where this fixture emits EOS on
/// purpose. `mtp_generate`'s accept branch pushes the drafted token only
/// while `generated.len() < max_tokens`, so a run cut short by TRUNCATION can
/// discard its last accept and tie the counts even though speculation worked
/// — measured: at `max_tokens = 6` both paths took 7 passes. Letting both
/// runs terminate on EOS removes that artifact; measured there, 7 passes
/// speculative against 8 plain, for `accepted = 1`.
///
/// Diagnostics-gated the same way `gpu_mtp_forward_batch_is_one_pass_per_call`
/// is: the counter only exists under `debug_assertions`/`diagnostics`. The
/// output equality below runs in both configurations regardless.
#[test]
fn gpu_mtp_routes_through_the_engine() {
    let _guard = DSA_RUN_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    const ENGINE_MAX_TOKENS: usize = 16;
    let (_dir, path) = common::write_tiny_glm_dsa_gguf_full(2);
    let cfg = |use_mtp: bool| llama_rs::EngineConfig {
        model_path: path.to_string_lossy().into_owned(),
        temperature: 0.0,
        max_tokens: ENGINE_MAX_TOKENS,
        max_context_len: Some(64),
        use_gpu: true,
        use_mtp,
        dsa_enabled: true,
        dsa_top_k: Some(2),
        ..Default::default()
    };

    #[cfg(any(debug_assertions, feature = "diagnostics"))]
    let plain_before =
        llama_rs::model::FORWARD_BATCH_PASS_COUNT.load(std::sync::atomic::Ordering::Relaxed);
    let plain = llama_rs::Engine::load(cfg(false))
        .expect("tiny GLM-DSA must load on the fused GPU path")
        .generate(GPU_PROMPT, ENGINE_MAX_TOKENS)
        .expect("plain GPU decode must succeed");
    #[cfg(any(debug_assertions, feature = "diagnostics"))]
    let plain_passes = llama_rs::model::FORWARD_BATCH_PASS_COUNT
        .load(std::sync::atomic::Ordering::Relaxed)
        - plain_before;

    #[cfg(any(debug_assertions, feature = "diagnostics"))]
    let spec_before =
        llama_rs::model::FORWARD_BATCH_PASS_COUNT.load(std::sync::atomic::Ordering::Relaxed);
    let speculative = llama_rs::Engine::load(cfg(true))
        .expect("tiny GLM-DSA must load on the fused GPU path with --mtp")
        .generate(GPU_PROMPT, ENGINE_MAX_TOKENS)
        .expect("GPU MTP decode must succeed");
    #[cfg(any(debug_assertions, feature = "diagnostics"))]
    let spec_passes = llama_rs::model::FORWARD_BATCH_PASS_COUNT
        .load(std::sync::atomic::Ordering::Relaxed)
        - spec_before;

    assert_eq!(
        speculative, plain,
        "--mtp --gpu must produce exactly what --gpu produces"
    );
    #[cfg(any(debug_assertions, feature = "diagnostics"))]
    assert!(
        spec_passes < plain_passes,
        "--mtp --gpu took {spec_passes} model passes for the same output plain          --gpu took {plain_passes} for. Equal counts mean the engine ran plain          decode under a --mtp config: `Model::mtp_generate` returned None, or          `GpuInference::as_speculative` did, and the output equality above          cannot tell the difference"
    );
}

/// `FORWARD_BATCH_PASS_COUNT` advances by exactly 1 per `forward_batch` call,
/// not by `tokens.len()` — the requirement
/// `SpeculativeBackend::forward_batch` states and asks every backend's suite
/// to check. A loop-over-single-tokens implementation would advance it by 2
/// on the two-token verify batch MTP actually issues.
///
/// Distinct from `gpu_batched_pass_count_advances_once_per_call`, which
/// measures `process_tokens` directly: this measures the trait method the
/// policy calls, so an implementation that satisfied the counter inside
/// `process_tokens` but looped OUTSIDE it in `forward_batch` would still be
/// caught.
#[cfg(any(debug_assertions, feature = "diagnostics"))]
#[test]
fn gpu_mtp_forward_batch_is_one_pass_per_call() {
    use llama_rs::model::FORWARD_BATCH_PASS_COUNT;
    use llama_rs::model::speculative::SpeculativeBackend;
    use std::sync::atomic::Ordering;

    let _guard = DSA_RUN_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (_dir, path) = common::write_tiny_glm_dsa_gguf_full(64);
    let mut gpu = build_gpu_fixture(&path, None);

    let before = FORWARD_BATCH_PASS_COUNT.load(Ordering::Relaxed);
    gpu.forward_batch(&[3, 4])
        .expect("two-token verify batch must succeed");
    let after = FORWARD_BATCH_PASS_COUNT.load(Ordering::Relaxed);

    assert_eq!(
        after - before,
        1,
        "a two-token forward_batch must be ONE pass; {} means it looped per token",
        after - before
    );
}

/// `rollback` past the start of the sequence is an error, not a silent
/// saturation to 0. A `saturating_sub` here would let a policy bug rewind
/// into a prompt the caller still believes is cached, and the next
/// `process_tokens` would overwrite prompt KV with generated tokens — wrong
/// output with nothing reported anywhere.
#[test]
fn gpu_mtp_rollback_past_the_start_is_an_error() {
    use llama_rs::backend::GpuInference;
    use llama_rs::model::speculative::SpeculativeBackend;

    let _guard = DSA_RUN_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (_dir, path) = common::write_tiny_glm_dsa_gguf_full(64);
    let mut gpu = build_gpu_fixture(&path, None);
    gpu.prefill_tokens(&[3, 4, 5])
        .expect("prefill must succeed");

    assert!(
        gpu.rollback(3).is_ok(),
        "rolling back exactly to the start must be allowed"
    );
    assert_eq!(gpu.position(), 0, "a full rollback must land at position 0");
    let err = gpu
        .rollback(1)
        .expect_err("rolling back below position 0 must be rejected");
    assert!(
        format!("{err}").contains("exceeds the current position"),
        "the error must name the overrun, got: {err}"
    );
}

/// `rollback(1)` must make the rejected speculative position unreachable to
/// every subsequent read — the requirement
/// [`llama_rs::model::speculative::SpeculativeBackend::rollback`] states, and
/// the one whose doc warns that the CPU implementor's free correctness "is a
/// fact about the CPU cache's layout, not a property every implementor gets
/// automatically".
///
/// Staged directly rather than harvested from a full speculative run, because
/// an end-to-end MTP-vs-plain comparison cannot serve as this oracle — both
/// reasons measured, not assumed:
///
///  * The tiny fixture's dominant `output.weight` column makes the greedy
///    argmax turn on the sign of a single component, so it survives a wrong
///    attended set: with `rollback` a no-op `Ok(())`,
///    `gpu_mtp_is_token_identical_to_plain_gpu_decode` still passed.
///  * `mtp_generate`'s `max_tokens` cut-off can COMMIT a position whose token
///    it never emits (the accept branch pushes `draft` only while
///    `generated.len() < max_tokens`), so the two paths legitimately finish at
///    different positions for the same emitted tokens — observed 24 vs 23 —
///    and their device states are then not comparable at all, rollback or no
///    rollback.
///
/// So the sequence is staged to be `mtp_generate`'s own reject path, step for
/// step: a `draft()` (which writes the draft block's private cache — item 4 of
/// `rollback`'s enumeration, and the one buffer no other test in this file
/// touches), one two-row verify batch whose second row is the "rejected"
/// draft, `rollback(1)`, then ANOTHER `draft()` and another T=2 verify batch —
/// because that is what `mtp_generate` actually issues after a rejection
/// (`speculative.rs`'s reject branch), not the T=1 continuation an
/// abbreviated staging would use. That T=2 continuation is what puts the
/// rolled-back slot under row 0's write while row 1 writes the slot ABOVE it,
/// the exact configuration a rollback bug corrupts.
///
/// The reference issues no drafts at all and only ever wrote the real tokens.
/// That asymmetry is deliberate and load-bearing twice over: it is the
/// reference for the rollback, and it also asserts that a draft is INVISIBLE
/// to the main stack — a draft that leaked into `positions_buf`, `self.pos`,
/// or a main-stack KV row would move the probe just as a failed rollback
/// would.
///
/// Both runs end at the same position, and one further token's logits are the
/// read: it attends over every cached position at its own absolute position,
/// so a `pos` left one too high, or a rejected row left where the probe can
/// still reach it, both move these numbers.
///
/// Exact `assert_eq!` is valid rather than merely strict here:
/// `gpu_batched_t2_equals_two_sequential_forwards` already pins that a T=2
/// batched write is byte-identical to two sequential ones, so under a correct
/// rollback the two caches hold bit-identical contents at every position — and
/// a tolerance would hide exactly the small perturbation a partially
/// overwritten row causes.
///
/// `top_k = Some(2)` against the 15-token prompt so selection is sparse, which
/// puts the DSA indexer key cache and `DsaGpu::sel` in the read path too, not
/// only the MLA KV.
#[test]
fn gpu_mtp_rollback_makes_the_rejected_position_unreachable() {
    use llama_rs::backend::GpuInference;
    use llama_rs::model::speculative::SpeculativeBackend;

    let _guard = DSA_RUN_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    const TOP_K: usize = 2;
    /// The token the main model accepted at the first speculative position.
    const KEPT: u32 = 6;
    /// The drafted token at the second position, which is then rejected.
    /// Deliberately far from `NEXT` in the fixture's embedding table so a
    /// surviving row is not numerically close to the correct one.
    const REJECTED: u32 = 13;
    /// The token that actually belongs at the rolled-back position.
    const NEXT: u32 = 7;
    /// The second row of the post-rollback T=2 continuation — the token that
    /// lands one slot ABOVE the rolled-back one while row 0 rewrites it.
    const AFTER: u32 = 9;
    let (_dir, path) = common::write_tiny_glm_dsa_gguf_full(TOP_K);

    let mut rolled_back = build_gpu_fixture(&path, Some(TOP_K));
    let (_prompt_logits, prompt_hidden) = rolled_back
        .prefill(GPU_MTP_PROMPT)
        .expect("prefill must succeed");
    rolled_back
        .draft(&prompt_hidden, KEPT)
        .expect("the draft preceding the first verify batch must succeed");
    let verified = rolled_back
        .forward_batch(&[KEPT, REJECTED])
        .expect("two-row verify batch must succeed");
    // Row 0's hidden state — the last ACCEPTED position, which is what
    // `mtp_generate` drafts from once the second row is rejected.
    let (_kept_logits, kept_hidden) = verified
        .into_iter()
        .next()
        .expect("a two-row verify batch returns two rows");
    rolled_back.rollback(1).expect("rollback must succeed");
    rolled_back
        .draft(&kept_hidden, NEXT)
        .expect("the post-rejection draft must succeed");
    rolled_back
        .forward_batch(&[NEXT, AFTER])
        .expect("post-rollback T=2 verify batch must succeed");

    let mut reference = build_gpu_fixture(&path, Some(TOP_K));
    reference
        .prefill(GPU_MTP_PROMPT)
        .expect("prefill must succeed");
    reference
        .forward_batch(&[KEPT])
        .expect("first step must succeed");
    reference
        .forward_batch(&[NEXT, AFTER])
        .expect("second step must succeed");

    assert_eq!(
        rolled_back.position(),
        reference.position(),
        "after rollback(1) the rejected position must be given back, so both \
         runs sit at the same position"
    );
    assert_eq!(
        gpu_probe_logits(&mut rolled_back),
        gpu_probe_logits(&mut reference),
        "the rejected draft must be invisible to a later read: identical \
         positions and identical cache contents are the only way these logits \
         can match"
    );
}

/// MTP on the STREAMED expert path: the draft block's routed experts must be
/// fetched from the `ExpertStore` under its own layer index and produce the
/// same greedy stream as plain streamed decode.
///
/// A distinct path from the tests above, not a variation of them. The draft
/// block registers its experts with the store at `layer_idx == num_layers`
/// (`build_deepseek_layer` does it for the MTP block exactly as for any
/// other), and `run_layer` fetches them with that same index — so a
/// mismatch between the two (say, clamping the index to the main stack)
/// would either error out of the store or, worse, silently apply layer 0's
/// experts to the draft block. Neither shows up in a non-streaming test,
/// where experts are resident and addressed by tensor NAME rather than by
/// layer index.
///
/// The store's fetch counter is asserted to have moved so this cannot pass
/// with the streamed path never engaged (the resident fallback would still
/// produce correct output).
///
/// Fetch-counter movement plus `drafted > 0` proves only that the draft
/// block's experts are REGISTERED and fetchable at index `num_layers` — a
/// missing registration errors out of `get_many` and panics. It does not
/// prove the index is the RIGHT one, and no end-to-end oracle can: a
/// wrong-but-valid index (the draft block clamped to `num_layers - 1`)
/// changes only the draft LOGITS, and MTP's exactness property keeps the
/// emitted tokens identical whatever the draft says.
///
/// Nor do the acceptance counters see it, which was measured rather than
/// assumed: under exactly that clamp the streamed run still drafted and
/// accepted the same number of times. The fixture's `output.weight` carries
/// a dominant column and the draft head SHARES that `lm_head`, so the draft's
/// argmax turns on the sign of one component of its normed hidden state and
/// survives a completely different expert's contribution.
///
/// So the oracle is the draft logits themselves, compared against the
/// RESIDENT path — the same cross-path byte-identity
/// `gpu_streamed_t2_unions_the_fetch_and_keeps_per_row_gate_weights` uses for
/// forward logits, for the same reason: streaming changes only where an
/// expert's bytes come from, never the arithmetic. Both drafts are fed the
/// resident run's hidden state at the same position so the main stack cancels
/// and only the draft block's expert sourcing is under test.
#[test]
fn gpu_mtp_streamed_experts_reach_the_draft_block() {
    use llama_rs::model::speculative::SpeculativeBackend;

    let _guard = DSA_RUN_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (_dir, path) = common::write_tiny_glm_dsa_gguf_full(2);
    // `ExpertStore::validate_budget`'s floor, `top_k * largest_expert * 2`
    // with `top_k = 2` and a 6144-byte expert — the same tightest-legal
    // setting the other streamed oracles use.
    const BUDGET: u64 = 2 * 6144 * 2;

    let (mut gpu, store) = build_streamed_gpu_fixture(&path, BUDGET);
    let before = store_fetches(&store);
    let mut sampler = gpu_mtp_sampler(16);
    let (speculative, stats) = llama_rs::model::speculative::mtp_generate(
        &mut gpu,
        GPU_MTP_PROMPT,
        GPU_MTP_MAX_TOKENS,
        GPU_MTP_EOS,
        &mut sampler,
    )
    .expect("streamed GPU MTP decode must succeed");
    let fetched = store_fetches(&store) - before;

    // `build_streamed_gpu_fixture` sets `dsa_top_k` to `None`, so the plain
    // reference must be built with the same setting or the two differ for a
    // reason that has nothing to do with streaming.
    let plain = gpu_plain_decode(&path, None);

    assert!(
        fetched > 0,
        "no experts were fetched from the store, so the streamed path never ran"
    );
    assert!(stats.drafted > 0, "the draft head must actually draft");
    assert!(
        stats.accepted > 0,
        "the streamed draft block drafted {} times and had every one rejected, \
         so the accept path never ran on this fixture",
        stats.drafted
    );
    assert_eq!(
        speculative, plain,
        "streamed MTP must be token-identical to plain decode"
    );

    // The index oracle. `DRAFT_FROM` is arbitrary; what matters is that both
    // engines draft from the SAME hidden state at the same position, so the
    // only thing left that can differ is where the draft block's routed
    // experts came from.
    const DRAFT_FROM: u32 = 12;
    let (mut streamed, _streamed_store) = build_streamed_gpu_fixture(&path, BUDGET);
    let mut resident = build_gpu_fixture(&path, None);
    let (_sl, _sh) = streamed
        .prefill(GPU_MTP_PROMPT)
        .expect("streamed prefill must succeed");
    let (_rl, resident_hidden) = resident
        .prefill(GPU_MTP_PROMPT)
        .expect("resident prefill must succeed");
    let streamed_draft = streamed
        .draft(&resident_hidden, DRAFT_FROM)
        .expect("streamed draft must succeed");
    let resident_draft = resident
        .draft(&resident_hidden, DRAFT_FROM)
        .expect("resident draft must succeed");
    assert_eq!(
        streamed_draft.as_f32().expect("draft logits are f32"),
        resident_draft.as_f32().expect("draft logits are f32"),
        "the streamed draft block must produce byte-identical logits to the \
         resident one: same weights, same kernels, same accumulation order, \
         only a different source for the expert bytes. A difference means the \
         streamed path fetched some OTHER layer's experts for the draft block \
         — which the emitted tokens and the acceptance counters both survive"
    );
}

/// A checkpoint whose MTP head carries its OWN `token_embd` must be rejected
/// at construction, not served with the main model's table substituted.
///
/// `draft_head_step` embeds through `model.embed_token_pub` — the main
/// model's table. That is correct for GLM-5.2, whose nextn block genuinely
/// shares it, and wrong for the full-MTP DeepSeek-V3/Kimi shape, whose head
/// ships `blk.<n>.nextn.token_embd`. The substitution is undetectable
/// downstream: MTP's exactness property means the emitted tokens are
/// identical either way and only the acceptance rate collapses, so `--mtp
/// --gpu` would silently become slower than plain decode. Erroring at
/// construction is a support boundary; serving it would be a silent
/// divergence.
///
/// The `SharedTables` half of the assertion is what stops this from passing
/// vacuously — if `from_model` rejected everything, or the fixture's
/// `OwnTables` arm failed to load for some unrelated reason, the paired
/// assertion catches it.
#[test]
fn gpu_rejects_an_mtp_head_with_its_own_token_embd() {
    use llama_rs::backend::cuda::deepseek_gpu::DeepSeekGpuInference;

    let _guard = DSA_RUN_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // The tempdir is returned, not dropped: the built engine keeps the loaded
    // `DeepSeekModel`, whose tensors are views into the fixture's mapping.
    let build = |shape: common::MtpShape| {
        let (dir, path) = common::write_tiny_glm_dsa_gguf_full_mtp_shape(2, 2, shape);
        let loader = llama_rs::model::ModelLoader::load(&path).expect("fixture must load");
        let mut model = llama_rs::model::build_glm_model(&loader).expect("fixture must build");
        model.set_dsa_top_k(Some(2));
        let head_shares = model
            .mtp()
            .map(|head| head.shares_main_token_embd)
            .expect("both shapes load an MTP head");
        (
            dir,
            head_shares,
            DeepSeekGpuInference::from_model(model, 64, None, None),
        )
    };

    let (_shared_dir, shared_flag, shared) = build(common::MtpShape::SharedTables);
    assert!(
        shared_flag,
        "the GLM-shaped fixture omits nextn.token_embd, so the loader must \
         report the head as sharing the main table"
    );
    assert!(
        shared.is_ok(),
        "the GLM-shaped (shared-table) fixture must still build on the fused \
         GPU path, or this test proves only that from_model rejects everything"
    );

    let (_own_dir, own_flag, own) = build(common::MtpShape::OwnTables);
    assert!(
        !own_flag,
        "the full-MTP fixture ships nextn.token_embd, so the loader must \
         report the head as carrying its own table — if this flips, the guard \
         below is unreachable and GPU MTP would silently draft from the wrong \
         embeddings"
    );
    let err = own.err().expect(
        "a head with its own token_embd must be REJECTED, not served with the \
         main model's table substituted: the substitution changes no emitted \
         token, only the acceptance rate, so nothing downstream could catch it",
    );
    let msg = format!("{err}");
    assert!(
        msg.contains("token_embd") && msg.contains("CPU path"),
        "the error must name the unsupported tensor and point at the path that \
         does support it, got: {msg}"
    );
}

/// The numerics oracle for `draft_head_step` — the only genuinely new
/// computation this task adds, and the one every other MTP test in this file
/// is blind to.
///
/// Why they are blind: `mtp_generate` is exact by construction (every emitted
/// token is the main model's own sample; a draft only ever proposes), so
/// `gpu_mtp_is_token_identical_to_plain_gpu_decode` and
/// `gpu_mtp_streamed_experts_reach_the_draft_block` hold whatever `draft`
/// returns. The acceptance counters are the only signal, and at vocab 16 a
/// wrong draft still lands by chance about 1 step in 16. Nothing in that
/// suite could distinguish a correct head from a scrambled one.
///
/// So: run `MtpHead::forward` on the CPU over the same fixture, from the SAME
/// hidden state, the same token, and the same position, and compare the draft
/// logits. Feeding the CPU's hidden state to both sides is deliberate — it
/// cancels the main stack's own CPU/GPU float divergence out of the
/// comparison, leaving only the head: `enorm`, `hnorm`, the concatenation
/// ORDER the two halves are written in, `eh_proj`, the draft block, and
/// `head_norm` + the head projection. Both drafts run at position
/// `GPU_MTP_PROMPT.len()` against an untouched draft cache, so the two are
/// comparable to float noise.
///
/// The half-swap this is aimed at is called out in `draft_head_step` itself:
/// writing `enorm(emb)` into row 1 and `hnorm(h)` into row 0 of `mtp_fused`
/// multiplies each half by the other's block of `eh_proj` and is otherwise
/// silent. Measured: this comparison reports a relative L2 of 5.4e-7 clean and
/// 4.3e-1 with the halves swapped, and every other MTP test in this file
/// stayed GREEN under that same mutation.
///
/// `top_k = Some(2)` against the 15-token prompt so the draft block runs its
/// own indexer over its own key cache rather than degenerating to dense —
/// the selection path is part of the head's computation too.
#[test]
fn gpu_mtp_draft_logits_match_the_cpu_mtp_head() {
    use llama_rs::model::deepseek::CpuMtpDriver;
    use llama_rs::model::speculative::SpeculativeBackend;

    let _guard = DSA_RUN_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    const TOP_K: usize = 2;
    /// The token the draft head is asked to predict FROM. Arbitrary, but not
    /// one of the prompt's own ids, so an implementation that ignored `token`
    /// and re-embedded the last prompt token would not accidentally agree.
    const DRAFT_FROM: u32 = 12;
    let (_dir, path) = common::write_tiny_glm_dsa_gguf_full(TOP_K);

    let loader = llama_rs::model::ModelLoader::load(&path).expect("fixture must load");
    let mut cpu_model = llama_rs::model::build_glm_model(&loader).expect("fixture must build");
    cpu_model.set_dsa_top_k(Some(TOP_K));
    let backend = llama_rs::backend::cpu::CpuBackend::default();
    let mut cache = cpu_model.create_mla_cache();
    let mut cpu = CpuMtpDriver::new(&cpu_model, &mut cache, &backend)
        .expect("the fixture carries an MTP head");
    let (_cpu_logits, cpu_hidden) = cpu
        .prefill(GPU_MTP_PROMPT)
        .expect("CPU prefill must succeed");

    let mut gpu = build_gpu_fixture(&path, Some(TOP_K));
    let (_gpu_logits, gpu_hidden) = gpu
        .prefill(GPU_MTP_PROMPT)
        .expect("GPU prefill must succeed");

    // Sanity: the two backends really are running the same model, so a
    // divergence below is the head and not a fixture mix-up. Loose on
    // purpose — this is not the oracle, and the main stack's own CPU/GPU
    // parity is pinned by `gpu_and_cpu_sparse_selection_agree`.
    let hidden_gap = l2(
        cpu_hidden.as_f32().expect("hidden is f32"),
        gpu_hidden.as_f32().expect("hidden is f32"),
    );
    assert!(
        hidden_gap < 1e-2,
        "CPU and GPU prefill produced different hidden states (l2 {hidden_gap}); \
         the draft comparison below would be measuring that instead of the head"
    );

    let cpu_draft = cpu
        .draft(&cpu_hidden, DRAFT_FROM)
        .expect("CPU draft must succeed");
    let gpu_draft = gpu
        .draft(&cpu_hidden, DRAFT_FROM)
        .expect("GPU draft must succeed");

    let cpu_draft = cpu_draft.as_f32().expect("draft logits are f32");
    let gpu_draft = gpu_draft.as_f32().expect("draft logits are f32");
    assert_eq!(
        cpu_draft.len(),
        gpu_draft.len(),
        "both drafts must be one logit per vocab entry"
    );
    let gap = l2(cpu_draft, gpu_draft);
    let norm = cpu_draft.iter().map(|x| x * x).sum::<f32>().sqrt();
    let rel_gap = gap / norm.max(1e-12);
    eprintln!(
        "[gpu-mtp-draft-parity] vocab={} L2 gap={gap:.6e} ||cpu draft||={norm:.6e} \
         relative L2={rel_gap:.6e}",
        cpu_draft.len()
    );

    // Measured floor 5.4e-7 (this comparison, clean), measured signal 4.3e-1
    // (the half-swap mutation). 1e-3 sits three orders above the floor and
    // two and a half below the signal, so it is not tuned to either.
    const REL_GAP_BOUND: f32 = 1e-3;
    assert!(
        rel_gap <= REL_GAP_BOUND,
        "GPU draft logits diverge from `MtpHead::forward` by relative L2 \
         {rel_gap:.6e} (bound {REL_GAP_BOUND}). The two ran from the same \
         hidden state at the same position, so this is the head itself: the \
         `[enorm(emb) | hnorm(h)]` concatenation order, `eh_proj`, the draft \
         block, or `head_norm`/head projection"
    );
}

/// Step 1's scope gate: a model with no MTP head allocates no extra block.
///
/// The draft block is appended to every per-block vector in `from_model`
/// (`layer_meta`, `k_caches`, `v_caches`, the DSA `scheduled`/`key_caches`),
/// so an allocation that ignored the gate would cost `heads * max_seq *
/// (qk_head + v_head)` floats per model and produce no wrong answer anywhere
/// — the one failure mode a logits oracle structurally cannot see.
///
/// Also pins the two user-visible consequences: no head means
/// `as_speculative` declines (so the engine prints its fallback note instead
/// of starting a run that dies on the first draft), and a direct `draft` call
/// errors rather than reading uninitialized state.
#[test]
fn gpu_without_an_mtp_head_allocates_no_draft_block() {
    use llama_rs::backend::GpuInference;
    use llama_rs::backend::cuda::deepseek_gpu::DeepSeekGpuInference;
    use llama_rs::model::speculative::SpeculativeBackend;

    let _guard = DSA_RUN_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // The tempdir is returned, not dropped: the built engine keeps the loaded
    // `DeepSeekModel`, whose tensors are views into the fixture's mapping.
    let load = |shape: common::MtpShape| {
        let (dir, path) = common::write_tiny_glm_dsa_gguf_full_mtp_shape(2, 2, shape);
        let loader = llama_rs::model::ModelLoader::load(&path).expect("fixture must load");
        let mut model = llama_rs::model::build_glm_model(&loader).expect("fixture must build");
        model.set_dsa_top_k(Some(2));
        let num_layers = model.config().num_layers;
        let hidden_size = model.config().hidden_size;
        let has_head = model.mtp().is_some();
        let gpu = DeepSeekGpuInference::from_model(model, 64, None, None)
            .expect("fused GPU path must build from the fixture");
        (dir, num_layers, hidden_size, has_head, gpu)
    };

    let (_with_dir, with_layers, _with_hidden, with_head, mut with_mtp) =
        load(common::MtpShape::SharedTables);
    assert!(with_head, "the default fixture must load an MTP head");
    assert_eq!(
        with_mtp.device_block_count(),
        with_layers + 1,
        "with a loaded head the draft block must occupy index num_layers"
    );
    assert!(
        with_mtp.as_speculative().is_some(),
        "a loaded head must be drafted through"
    );

    let (_no_dir, without_layers, hidden_size, without_head, mut no_mtp) =
        load(common::MtpShape::NoMtp);
    assert!(
        !without_head,
        "the nextn_predict_layers = 0 fixture must load NO MTP head, or the \
         allocation assertion below is not testing the gate"
    );
    assert_eq!(
        no_mtp.device_block_count(),
        without_layers,
        "a model with no MTP head must allocate per-block state for its main \
         stack only — no draft block, no extra KV pair, no extra indexer key \
         cache"
    );
    assert!(
        no_mtp.as_speculative().is_none(),
        "with no head to draft from, as_speculative must decline so the engine \
         falls back to plain decode with a note"
    );
    let hidden = llama_rs::tensor::Tensor::zeros(vec![hidden_size], llama_rs::tensor::DType::F32);
    let err = no_mtp
        .draft(&hidden, 3)
        .expect_err("drafting without a head must error, not read uninitialized state");
    assert!(
        format!("{err}").contains("no loaded MTP head"),
        "the error must name the missing head, got: {err}"
    );
}

// ---------------------------------------------------------------------------
// Layer-range (pipeline shard) mode of the fused path
// ---------------------------------------------------------------------------
//
// A distributed shard owns `layers[a..b)` of the stack and receives the hidden
// state from the previous stage instead of a token. Until now the shard ran
// those layers through the generic `Backend` trait, which on CUDA re-uploads
// every weight per op — slower than the CPU. `from_layer_range` +
// `process_hidden` give the shard the same fused, GPU-resident forward the
// single-node engine uses. These oracles pin that the range path IS the
// full path: same kernels, same order, so the hidden states must be
// bit-identical, including when the DSA selection has to cross a stage
// boundary as a host-side position list.

/// Per-token final hidden states of the full fused model over `prompt`.
fn full_model_hidden_per_token(
    path: &std::path::Path,
    prompt: &[u32],
) -> (Vec<Vec<f32>>, llama_rs::model::ModelConfig) {
    use llama_rs::backend::cuda::deepseek_gpu::{DeepSeekGpuInference, RowMask, RowSelect};
    let loader = llama_rs::model::ModelLoader::load(path).expect("fixture must load");
    let cfg = loader.config().clone();
    let model = llama_rs::model::build_glm_model(&loader).expect("fixture must build");
    let mut full = DeepSeekGpuInference::from_model(model, 64, None, None)
        .expect("fused GPU path must build from the fixture");
    let mask = RowMask {
        logits: RowSelect::None,
        hidden: RowSelect::All,
    };
    let mut out = Vec::with_capacity(prompt.len());
    for &tok in prompt {
        let row = full
            .process_tokens(&[tok], mask)
            .expect("full forward")
            .pop()
            .expect("one row per token");
        out.push(row.hidden.expect("RowSelect::All materializes hidden"));
    }
    (out, cfg)
}

/// Embeddings for `prompt` off the CPU model — what the coordinator hands the
/// first shard.
fn embeddings(path: &std::path::Path, prompt: &[u32]) -> Vec<Vec<f32>> {
    let loader = llama_rs::model::ModelLoader::load(path).expect("fixture must load");
    let model = llama_rs::model::build_glm_model(&loader).expect("fixture must build");
    prompt
        .iter()
        .map(|&t| {
            model
                .embed_token_pub(t)
                .expect("embed")
                .as_f32()
                .expect("f32 embedding")
                .to_vec()
        })
        .collect()
}

fn range_inference(
    path: &std::path::Path,
    range: std::ops::Range<usize>,
    cfg: &llama_rs::model::ModelConfig,
) -> llama_rs::backend::cuda::deepseek_gpu::DeepSeekGpuInference {
    let loader = llama_rs::model::ModelLoader::load(path).expect("fixture must load");
    let layers = llama_rs::model::deepseek::load_deepseek_layers_in(&loader, range.clone())
        .expect("range must build");
    llama_rs::backend::cuda::deepseek_gpu::DeepSeekGpuInference::from_layer_range(
        layers,
        range.start,
        cfg.clone(),
        64,
        None,
        None,
        cfg.dsa.as_ref().map(|d| d.index_topk),
    )
    .expect("layer-range fused path must build")
}

#[test]
fn gpu_layer_range_over_the_whole_stack_matches_the_full_model() {
    let _guard = DSA_RUN_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (_dir, path) = common::write_tiny_glm_dsa_gguf_full(2);
    let (want, cfg) = full_model_hidden_per_token(&path, GPU_PROMPT_IDS);
    let embs = embeddings(&path, GPU_PROMPT_IDS);
    let mut range = range_inference(&path, 0..cfg.num_layers, &cfg);

    for (pos, emb) in embs.iter().enumerate() {
        let (got, _carried) = range.process_hidden(emb, pos, None).expect("range forward");
        assert_eq!(
            got, want[pos],
            "position {pos}: a range covering every layer must be the full model, bit for bit"
        );
    }
}

#[test]
fn gpu_layer_range_split_anywhere_matches_the_full_model_with_carried_selection() {
    let _guard = DSA_RUN_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (_dir, path) = common::write_tiny_glm_dsa_gguf_full(2);
    let (want, cfg) = full_model_hidden_per_token(&path, GPU_PROMPT_IDS);
    let embs = embeddings(&path, GPU_PROMPT_IDS);
    let n = cfg.num_layers;
    assert!(n >= 2, "fixture needs at least two layers to split");

    // Every split point, so every kind of boundary (dense->MoE, Full->Shared
    // DSA layer, Shared->Shared) is exercised at least once.
    for split in 1..n {
        let mut a = range_inference(&path, 0..split, &cfg);
        let mut b = range_inference(&path, split..n, &cfg);
        for (pos, emb) in embs.iter().enumerate() {
            let (h1, carried) = a
                .process_hidden(emb, pos, None)
                .expect("first stage forward");
            let (h2, _) = b
                .process_hidden(&h1, pos, carried.as_deref())
                .expect("second stage forward");
            assert_eq!(
                h2, want[pos],
                "split {split}, position {pos}: two chained ranges must equal the full model"
            );
        }
    }
}

#[test]
fn gpu_layer_range_refuses_token_entry_points() {
    let _guard = DSA_RUN_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    use llama_rs::backend::GpuInference;
    let (_dir, path) = common::write_tiny_glm_dsa_gguf_full(2);
    let loader = llama_rs::model::ModelLoader::load(&path).expect("fixture must load");
    let cfg = loader.config().clone();
    let mut range = range_inference(&path, 1..cfg.num_layers, &cfg);
    let err = range
        .forward(3)
        .expect_err("a layer range has no embedding table; token entry must be refused");
    assert!(
        format!("{err}").contains("layer range"),
        "the error must say why: {err}"
    );
}
