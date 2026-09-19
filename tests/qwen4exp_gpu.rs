//! CUDA parity for Qwen3.8-Flash-Next (`qwen4exp`).
//!
//! `select_qwen4exp_model` builds the CPU model and, when `--gpu` is passed,
//! tries the fused `qwen4exp_gpu.rs` engine first, then the per-op CUDA backend
//! (the CPU forward with every matmul dispatched to `CudaBackend`), then CPU;
//! no tier fails the load. These tests pin the device tier to the CPU reference:
//! the committed tiny synthetic fixture (same parameters the
//! `tests/fixtures/qwen4exp/` reference logits were generated from), and — when
//! `QWEN4EXP_REAL_MODEL` is set — the real Q4_K_M checkpoint. `--gpu` selects
//! the fused engine, so the per-op forward is built explicitly against a
//! `CudaBackend` and kept under its own tighter gate.
//!
//! Every test is `#[cfg(feature = "cuda")]` and needs a real device; run with:
//!
//!   cargo test --release --features cuda --test qwen4exp_gpu
//!
//! A host with no device skips cleanly (each test returns early). Set
//! `LLAMA_RS_REQUIRE_CUDA=1` on hosts that are supposed to have one (spark1):
//! then a missing or broken device fails these tests instead of skipping, so a
//! lost GPU (or a bad NVRTC include path) can never report the device path as
//! green. The real-checkpoint case is additionally opt-in via
//! `QWEN4EXP_REAL_MODEL` because the 28.4 GB file is not present everywhere
//! (set `QWEN4EXP_REQUIRE_REAL_MODEL=1` on hosts that are supposed to run it:
//! then an unset or missing file fails instead of skipping), and the two arms
//! load it resident one at a time (`LLAMA_RS_V41_E2E` precedent in
//! `deepseek_e2e.rs`).

#![cfg(feature = "cuda")]

mod common;

use std::sync::Arc;
use std::time::Instant;

use llama_rs::backend::Backend;
use llama_rs::backend::cuda::CudaBackend;
use llama_rs::model::{InferenceContext, Model, ModelLoader, qwen4exp::build_qwen4exp_model};
use llama_rs::{Engine, EngineConfig};

/// First-maximum argmax, matching `Engine`'s greedy harness and llama.cpp's
/// `>` scan (Rust's `max_by` returns the *last* maximum on a tie, which could
/// pick a different token than the reference).
fn argmax(v: &[f32]) -> u32 {
    let mut best = 0usize;
    for (i, &x) in v.iter().enumerate().skip(1) {
        if x > v[best] {
            best = i;
        }
    }
    best as u32
}

/// Whether a CUDA device is usable. On a host with none the device tests skip
/// (they `return` on `false`). `LLAMA_RS_REQUIRE_CUDA=1` turns that skip into a
/// failure, mirroring the fused-engine guard in
/// `src/backend/cuda/v41_gpu.rs`: a host that is supposed to have a GPU must
/// not report the device path as green when the device is gone. The init error
/// is logged on the skip path so a non-device failure (bad NVRTC include, driver
/// mismatch) is diagnosable rather than a bare "no CUDA".
fn cuda_available() -> bool {
    match CudaBackend::new() {
        Ok(_) => true,
        Err(e) => {
            assert!(
                std::env::var("LLAMA_RS_REQUIRE_CUDA").ok().as_deref() != Some("1"),
                "LLAMA_RS_REQUIRE_CUDA=1 but CudaBackend::new() failed, so the \
                 qwen4exp device tests would skip instead of running: {e}"
            );
            eprintln!("Skipping: no CUDA device available ({e})");
            false
        }
    }
}

fn load(path: &str, use_gpu: bool) -> Engine {
    Engine::load(EngineConfig {
        model_path: path.to_string(),
        use_gpu,
        temperature: 0.0,
        max_tokens: 8,
        max_context_len: Some(128),
        ..Default::default()
    })
    .unwrap_or_else(|e| panic!("qwen4exp load (use_gpu={use_gpu}) failed: {e}"))
}

/// Greedily decodes `n` tokens from `prompt` through `model`/`ctx`,
/// returning the token stream and both the prefill and post-stream logits
/// (compared with a tolerance).
fn greedy_model(
    model: &dyn Model,
    ctx: &mut InferenceContext,
    prompt: &[u32],
    n: usize,
) -> (Vec<u32>, Vec<f32>, Vec<f32>) {
    let mut logits = model
        .forward(prompt, ctx)
        .expect("qwen4exp prefill must forward");
    let prefill = logits.as_f32().unwrap().to_vec();
    let mut tokens = Vec::with_capacity(n);
    for _ in 0..n {
        let next = argmax(logits.as_f32().unwrap());
        tokens.push(next);
        logits = model
            .forward(&[next], ctx)
            .expect("qwen4exp greedy step must forward");
    }
    (tokens, prefill, logits.as_f32().unwrap().to_vec())
}

/// `greedy_model` through an [`Engine`]'s own context (CPU, or the fused
/// engine's trampoline).
fn greedy(engine: &Engine, prompt: &[u32], n: usize) -> (Vec<u32>, Vec<f32>, Vec<f32>) {
    let mut ctx = engine.create_inference_context();
    greedy_model(engine.model(), &mut ctx, prompt, n)
}

/// [`greedy`] plus in-process prefill/decode timing. Used by the opt-in
/// real-checkpoint test so its headline numbers are reproducible from the same
/// run that asserts parity, with model load excluded (timed outside) and no
/// cross-process load variance polluting the decode figure.
fn greedy_timed(
    engine: &Engine,
    prompt: &[u32],
    n: usize,
    label: &str,
) -> (Vec<u32>, Vec<f32>, Vec<f32>) {
    let mut ctx = engine.create_inference_context();
    let prefill_start = Instant::now();
    let mut logits = engine
        .model()
        .forward(prompt, &mut ctx)
        .expect("qwen4exp prefill must forward");
    let prefill_s = prefill_start.elapsed().as_secs_f64();
    let prefill = logits.as_f32().unwrap().to_vec();

    let decode_start = Instant::now();
    let mut tokens = Vec::with_capacity(n);
    for _ in 0..n {
        let next = argmax(logits.as_f32().unwrap());
        tokens.push(next);
        logits = engine
            .model()
            .forward(&[next], &mut ctx)
            .expect("qwen4exp greedy step must forward");
    }
    let decode_s = decode_start.elapsed().as_secs_f64();
    eprintln!(
        "{label}: prefill={prefill_s:.3}s decode{n}={decode_s:.3}s per_tok={:.4}s tokens={tokens:?}",
        decode_s / n as f64
    );
    (tokens, prefill, logits.as_f32().unwrap().to_vec())
}

/// The qwen4exp model driven through an explicit [`CudaBackend`] context: the
/// per-op CUDA forward. `Engine::load(use_gpu=true)` now prefers the fused
/// engine (Task 3), so this is what keeps the per-op path's tighter numeric
/// gate under test.
fn per_op_cuda_model(path: &str) -> (Box<dyn Model>, InferenceContext) {
    let loader = ModelLoader::load(path).expect("qwen4exp fixture must load");
    let model = build_qwen4exp_model(&loader).expect("qwen4exp model must build");
    let backend = Arc::new(CudaBackend::new().expect("a CUDA device")) as Arc<dyn Backend>;
    let ctx = model.create_context(backend);
    (Box::new(model), ctx)
}

/// Reports the worst absolute/relative logit deviation and asserts it stays
/// under `tol`. `tol` is a regression gate, not a bit-exactness claim: per-op
/// CUDA is expected to match CPU to f32 accumulation noise.
fn assert_logits_close(cpu: &[f32], gpu: &[f32], tol: f32, label: &str) {
    assert_eq!(cpu.len(), gpu.len(), "{label}: vocab width must match");
    let max_abs = cpu
        .iter()
        .zip(gpu)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let max_ref = cpu
        .iter()
        .fold(0.0f32, |m, v| m.max(v.abs()))
        .max(f32::MIN_POSITIVE);
    let rel = max_abs / max_ref;
    eprintln!("{label}: max_abs={max_abs} rel={rel}");
    assert!(
        rel < tol,
        "{label}: CPU/GPU logits diverged (max_abs {max_abs}, rel {rel}, tol {tol})"
    );
}

/// The committed tiny fixture on CPU, per-op CUDA and the fused engine:
/// identical greedy token streams and logits within f32 noise. The fixture
/// covers QSA dense attention, sigmoid-gated DeltaNet, hyper-connections, MoE
/// and PLE; the real checkpoint does not (dense attention, no PLE), so this is
/// the only path that exercises the QSA/PLE tensors at all.
///
/// The per-op arm is built explicitly against a [`CudaBackend`] context, so it
/// keeps the tight 1e-4 gate it had before Task 3's fused-tier dispatch; the
/// `Engine` arm pins that `--gpu` selects the fused engine (`--gpu` returns a
/// `GpuModelWrapper` whose trampoline is the CPU backend, hence the "cpu"
/// name) and matches CPU at the plan's 1e-3 fused gate.
#[test]
fn qwen4exp_tiny_fixture_cpu_and_gpu_greedy_streams_match() {
    if !cuda_available() {
        return; // cuda_available() already explained and (if required) panicked
    }
    let (_dir, path) = common::write_tiny_qwen4exp_gguf();
    let path = path.to_string_lossy().into_owned();

    let cpu = load(&path, false);
    let (cpu_tokens, cpu_prefill, cpu_final) = greedy(&cpu, &[1, 2, 3], 8);

    // Per-op CUDA, directly. `Engine::load(use_gpu=true)` now prefers the
    // fused engine, so the per-op forward must be selected explicitly to keep
    // this tighter gate meaningful.
    let (per_op, mut per_op_ctx) = per_op_cuda_model(&path);
    let (per_op_tokens, per_op_prefill, per_op_final) =
        greedy_model(per_op.as_ref(), &mut per_op_ctx, &[1, 2, 3], 8);
    eprintln!("qwen4exp fixture cpu={cpu_tokens:?} per_op_cuda={per_op_tokens:?}");
    assert_eq!(
        cpu_tokens, per_op_tokens,
        "qwen4exp CPU and per-op CUDA greedy token streams must match"
    );
    assert_logits_close(
        &cpu_prefill,
        &per_op_prefill,
        1e-4,
        "qwen4exp fixture per-op prefill",
    );
    assert_logits_close(
        &cpu_final,
        &per_op_final,
        1e-4,
        "qwen4exp fixture per-op final",
    );

    // `--gpu` selects the fused engine first (Task 3) and its trampoline is
    // the CPU backend (the engine owns its CUDA context internally), so a
    // "cpu" name here is the fused tier; selection is pinned by
    // `engine::tests::qwen4exp_dispatch_selects_fused_engine_when_device_present`
    // and the per-op fallback by its forced-failure sibling.
    let fused = load(&path, true);
    assert_eq!(
        fused.backend().name(),
        "cpu",
        "with a device, --gpu must select the fused engine (CPU trampoline)"
    );
    let (fused_tokens, fused_prefill, fused_final) = greedy(&fused, &[1, 2, 3], 8);
    eprintln!("qwen4exp fixture fused={fused_tokens:?}");
    assert_eq!(
        cpu_tokens, fused_tokens,
        "qwen4exp CPU and fused-engine greedy token streams must match"
    );
    assert_logits_close(
        &cpu_prefill,
        &fused_prefill,
        1e-3,
        "qwen4exp fixture fused prefill",
    );
    assert_logits_close(
        &cpu_final,
        &fused_final,
        1e-3,
        "qwen4exp fixture fused final",
    );
}

// Sanity bound for the real-checkpoint logit delta. Measured on spark1 (16
// tokens from the real-weight prompt): CPU and GPU streams byte-identical,
// prefill logit `max_abs` 1.1e-4 (rel 7.0e-6), final 9.8e-5 (rel 6.5e-6) —
// this gate is ~140x above that noise, not a bit-exactness claim.
const REAL_LOGIT_REL_TOL: f32 = 1e-3;

/// The real Q4_K_M checkpoint, opt-in via `QWEN4EXP_REAL_MODEL`. Loads the
/// same file resident on CPU, then on the GPU-forwarded engine (one at a
/// time), and asserts the greedy token streams match. Only the token stream is
/// required to match: the GPU path may differ from CPU in the last f32 bits,
/// and a near-tie would legitimately flip an argmax.
#[test]
fn qwen4exp_real_checkpoint_cpu_and_gpu_greedy_streams_match() {
    if !cuda_available() {
        return; // cuda_available() already explained and (if required) panicked
    }
    let required = std::env::var("QWEN4EXP_REQUIRE_REAL_MODEL").ok().as_deref() == Some("1");
    let path = match std::env::var("QWEN4EXP_REAL_MODEL") {
        Ok(path) => path,
        Err(_) => {
            assert!(
                !required,
                "QWEN4EXP_REQUIRE_REAL_MODEL=1 but QWEN4EXP_REAL_MODEL is unset, so the \
                 real-checkpoint parity test would skip instead of running"
            );
            eprintln!("Skipping: set QWEN4EXP_REAL_MODEL to the qwen4exp GGUF to run this");
            return;
        }
    };
    if !std::path::Path::new(&path).exists() {
        assert!(
            !required,
            "QWEN4EXP_REQUIRE_REAL_MODEL=1 but QWEN4EXP_REAL_MODEL={path} does not exist"
        );
        eprintln!("Skipping: QWEN4EXP_REAL_MODEL={path} does not exist");
        return;
    }
    // Raw token ids (no tokenizer path), the same prompt prefix the real-weight
    // oracle used: "The quick brown fox jumps over the lazy dog."
    let prompt = [760u32, 3841, 13477, 37550, 33075, 888, 279, 15217, 5388];

    let cpu_load_start = Instant::now();
    let cpu = load(&path, false);
    let cpu_load = cpu_load_start.elapsed().as_secs_f64();
    let (cpu_tokens, cpu_prefill, cpu_final) = greedy_timed(&cpu, &prompt, 16, "qwen4exp real cpu");
    eprintln!("qwen4exp real cpu load={cpu_load:.2}s");
    // Drop the ~28 GB CPU engine before the CUDA arm loads a second copy, so a
    // single 121 GB node never holds two resident copies.
    drop(cpu);

    let gpu_load_start = Instant::now();
    let gpu = load(&path, true);
    let gpu_load = gpu_load_start.elapsed().as_secs_f64();
    assert_eq!(
        gpu.backend().name(),
        "cpu",
        "with a device, --gpu selects the fused engine (CPU trampoline); a \"cuda\" \
         here would mean the fused engine regressed to the per-op tier"
    );
    let (gpu_tokens, gpu_prefill, gpu_final) =
        greedy_timed(&gpu, &prompt, 16, "qwen4exp real fused");
    eprintln!("qwen4exp real fused load={gpu_load:.2}s");

    eprintln!("qwen4exp real cpu={cpu_tokens:?}");
    eprintln!("qwen4exp real gpu={gpu_tokens:?}");
    assert_eq!(
        cpu_tokens, gpu_tokens,
        "qwen4exp real-checkpoint CPU and fused-engine greedy streams must match"
    );
    // Sanity: the two paths compute the same function, so they cannot differ
    // grossly even if they are not bit-identical.
    assert_logits_close(
        &cpu_prefill,
        &gpu_prefill,
        REAL_LOGIT_REL_TOL,
        "qwen4exp real prefill",
    );
    assert_logits_close(
        &cpu_final,
        &gpu_final,
        REAL_LOGIT_REL_TOL,
        "qwen4exp real final",
    );
}

/// A pipeline shard owns a contiguous layer range and must upload only that
/// range's matmul weights — not all 48, and not the head (the coordinator
/// holds `hc_head`/`output`). This pins `CudaBackend::load_qwen4exp_layer_weights`
/// against a regression to the whole-model upload, which on the real checkpoint
/// would double each stage's VRAM for no benefit.
#[test]
fn qwen4exp_range_upload_uploads_only_the_range() {
    if !cuda_available() {
        return;
    }
    let (_dir, path) = common::write_tiny_qwen4exp_gguf();
    let loader = llama_rs::model::ModelLoader::load(&path).unwrap();
    let config = loader.config().clone();
    let range = 0usize..2usize;
    let layers = llama_rs::model::qwen4exp::load_qwen4exp_layers_in(&loader, range, &config)
        .expect("the tiny fixture must build a two-layer qwen4exp range");
    assert_eq!(layers.len(), 2);

    let mut cuda = CudaBackend::new().unwrap();
    cuda.load_qwen4exp_layer_weights(&layers)
        .expect("a named-range qwen4exp upload must succeed");

    assert!(
        cuda.has_gpu_weight("blk.0.hc_attn_down.weight"),
        "a weight inside the uploaded range must resolve on the device"
    );
    assert!(
        cuda.has_gpu_weight("blk.1.hc_attn_down.weight"),
        "the range's last layer must resolve on the device"
    );
    assert!(
        !cuda.has_gpu_weight("blk.2.hc_attn_down.weight"),
        "a layer outside the range must NOT be uploaded"
    );
    assert!(
        !cuda.has_gpu_weight("output.weight"),
        "a shard does not own the head; output must not be uploaded"
    );
}
