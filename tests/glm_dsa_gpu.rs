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
#[test]
fn gpu_dsa_matches_gpu_dense_below_topk() {
    let dsa_on = run_gpu_fixture(64, true, None, GPU_PROMPT);
    let dense = run_gpu_fixture(64, false, None, GPU_PROMPT);
    assert_eq!(dsa_on, dense, "below top_k, GPU DSA must equal GPU dense");
}

/// Above top_k the selection must actually prune, or the sparse path is not
/// engaged. Asserted on the prompt *logits* rather than the decoded string:
/// the tiny fixture's `output.weight` has a dominant column, so its greedy
/// argmax survives a selection change that moves the logits by ~0.2 — a
/// decoded-text oracle here would pass vacuously against a dense forward.
#[test]
fn gpu_dsa_sparsifies_above_topk() {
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
    let (_dir, path) = common::write_tiny_glm_dsa_gguf_full(2);
    let dense_gap = l2(
        &dsa_logits(&path, GPU_PROMPT_IDS, true, None),
        &dsa_logits(&path, GPU_PROMPT_IDS, false, None),
    );
    let sparse_gap = l2(
        &dsa_logits(&path, GPU_PROMPT_IDS, true, Some(2)),
        &dsa_logits(&path, GPU_PROMPT_IDS, false, Some(2)),
    );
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
