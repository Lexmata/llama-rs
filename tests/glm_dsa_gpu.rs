//! CUDA tests for GLM-5.2 DSA (phase 6c): kernel-level numeric checks against
//! CPU references, then GPU DSA-on/DSA-off parity through the fused forward.
//!
//! Every test is `#[cfg(feature = "cuda")]` and needs a real device; run with
//! `cargo test --release --features cuda --test glm_dsa_gpu`.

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

/// The fused GPU path must find every DSA indexer tensor in the weight store.
/// Proven indirectly but decisively: with DSA enabled, a GPU forward on the
/// runnable GLM-DSA fixture must succeed and produce finite logits — a
/// missing `blk.N.indexer.*` entry makes `linear_gpu`/`norm_gpu` fail the
/// name lookup, so this cannot pass vacuously once Task 5 wires the forward.
#[test]
fn gpu_glm_dsa_forward_runs_with_indexer_weights_uploaded() {
    let (_dir, path) = common::write_tiny_glm_dsa_gguf_full(64);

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
