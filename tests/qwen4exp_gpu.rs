//! CUDA parity for the `qwen4exp` architecture (Qwen3.8-Flash-Next, Qwen4-35B-A3B).
//!
//! `select_qwen4exp_model` builds the CPU model and, when `--gpu` is passed,
//! tries the fused `qwen4exp_gpu.rs` engine first, then the per-op CUDA backend
//! (the CPU forward with every matmul dispatched to `CudaBackend`), then CPU;
//! no tier fails the load. These tests pin the device tier to the CPU reference:
//! the in-process tiny synthetic fixture, and — when `QWEN4EXP_REAL_MODEL` is
//! set — the real Q4_K_M checkpoint. `--gpu` selects
//! the fused engine, so the per-op forward is built explicitly against a
//! `CudaBackend` and kept under its own tighter gate. The real checkpoint also
//! drives a per-op arm with its weights pre-uploaded, the only arm that
//! exercises the quantized device store and `vec_mat_q*` kernels (the tiny
//! fixture is all-F32 with `n_embd = 16`, below the 32-element quantization
//! block, so it cannot carry a quantized tensor).
//!
//! The whole file is gated on `#![cfg(feature = "cuda")]` and needs a real
//! device; run with:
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

/// First-maximum argmax, the engine's own (`sampling::argmax`).
fn argmax(v: &[f32]) -> u32 {
    llama_rs::sampling::argmax(v).unwrap_or(0) as u32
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

/// Free device bytes, or `None` if the device cannot report its memory. Used as
/// a device-only invariant: a load that entered a GPU tier consumed VRAM.
fn device_free_bytes() -> Option<usize> {
    CudaBackend::new().ok().map(|b| b.free_memory())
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
/// engine, so this is what keeps the per-op path's tighter numeric
/// gate under test.
///
/// `upload` selects whether the model's matmul weights are pre-uploaded
/// (`CudaBackend::load_qwen4exp_weights`). The all-F32 tiny fixture does not
/// need it — `vec_mat` falls back to a per-call weight upload — but a quantized
/// checkpoint does: quantized weights reach the device only through the store
/// and the `vec_mat_q*` kernels. The concrete backend is returned so callers can
/// assert against `has_gpu_weight`/`stats`, which is what makes the device leg
/// of a parity test self-sufficient rather than implied by `backend().name()`.
fn per_op_cuda_model(
    path: &str,
    upload: bool,
) -> (Box<dyn Model>, InferenceContext, Arc<CudaBackend>) {
    let loader = ModelLoader::load(path).expect("qwen4exp fixture must load");
    let model = build_qwen4exp_model(&loader).expect("qwen4exp model must build");
    let mut backend = CudaBackend::new().expect("a CUDA device");
    if upload {
        backend
            .load_qwen4exp_weights(&model)
            .expect("qwen4exp per-op weight upload must succeed");
    }
    let backend = Arc::new(backend);
    let ctx = model.create_context(Arc::clone(&backend) as Arc<dyn Backend>);
    (Box::new(model), ctx, backend)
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
/// covers QSA compressed attention (compress ratio 2), sigmoid-gated DeltaNet,
/// hyper-connections, MoE and PLE; the real checkpoint does not (full-attention
/// layers, no PLE), so this is
/// the only path that exercises the QSA/PLE tensors at all.
///
/// The per-op arm is built explicitly against a [`CudaBackend`] context, so it
/// keeps the tight 1e-4 gate it had before the fused tier existed; the
/// `Engine` arm pins that `--gpu` selects the fused engine (`--gpu` returns a
/// `GpuModelWrapper` whose trampoline is the CPU backend, hence the "cpu"
/// name) and matches CPU at the fused tier's 1e-3 gate.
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
    // this tighter gate meaningful. The weights are pre-uploaded so the device
    // store is populated; `has_gpu_weight` below is the device-only invariant
    // that keeps this leg from being a CUDA backend that never touched VRAM.
    let (per_op, mut per_op_ctx, per_op_backend) = per_op_cuda_model(&path, true);
    let (per_op_tokens, per_op_prefill, per_op_final) =
        greedy_model(per_op.as_ref(), &mut per_op_ctx, &[1, 2, 3], 8);
    assert!(
        per_op_backend.has_gpu_weight("blk.3.attn_q.weight"),
        "the per-op arm must have uploaded its matmul weights to the device store"
    );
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

    // `--gpu` selects the fused engine first and its trampoline is
    // the CPU backend (the engine owns its CUDA context internally), so a
    // "cpu" name here is the fused tier.
    let fused = load(&path, true);
    assert_eq!(
        fused.backend().name(),
        "cpu",
        "with a device, --gpu must select the fused engine (CPU trampoline)"
    );
    // The "cpu" name alone cannot tell the fused tier from a full CPU degrade
    // (`Qwen4ExpModel` + `CpuBackend` also reads "cpu"), which would make the
    // parity below CPU-vs-CPU. The per-op arm above closes that gap without a
    // test-only hook: it proved this fixture's weight upload succeeds
    // (`has_gpu_weight`). `select_qwen4exp_model` would then select per-op —
    // which reports "cuda" — before CPU, so a "cpu" backend here can only be
    // the fused `GpuModelWrapper`.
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
/// same file resident on CPU, then on the GPU-forwarded fused engine, then on
/// the per-op path with its quantized weights pre-uploaded (one at a time), and
/// asserts every greedy token stream matches. The per-op arm needs every
/// device-resident weight in VRAM at once and is skipped, with a message, when
/// the device cannot hold them (`QWEN4EXP_REQUIRE_PER_OP=1` makes that fail). Only the token stream is required
/// to match: the GPU paths may differ from CPU in the last f32 bits, and a
/// near-tie would legitimately flip an argmax.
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
    // Raw token ids (no tokenizer path) for the fixed real-checkpoint prompt
    // "The quick brown fox jumps over the lazy dog."
    let prompt = [760u32, 3841, 13477, 37550, 33075, 888, 279, 15217, 5388];

    let cpu_load_start = Instant::now();
    let cpu = load(&path, false);
    let cpu_load = cpu_load_start.elapsed().as_secs_f64();
    let (cpu_tokens, cpu_prefill, cpu_final) = greedy_timed(&cpu, &prompt, 16, "qwen4exp real cpu");
    eprintln!("qwen4exp real cpu load={cpu_load:.2}s");
    // Drop the CPU engine (~28-33 GB for the real checkpoints) before the CUDA
    // arm loads a second copy, so a node never holds two resident copies.
    drop(cpu);

    // Device-only cross-check that the fused tier was entered: "cpu" is also
    // what a full CPU degrade reports, so require the load to have consumed
    // device memory. The fused engine keeps its weights and scratch resident,
    // while a CPU degrade (or a failed per-op upload) releases its buffers
    // before `load` returns; a failed fused init that fell through to a working
    // per-op tier would report "cuda" and is caught by the name assertion.
    let free_before = device_free_bytes().expect("a present device must report free memory");
    let gpu_load_start = Instant::now();
    let gpu = load(&path, true);
    let gpu_load = gpu_load_start.elapsed().as_secs_f64();
    let free_after = device_free_bytes().expect("a present device must report free memory");
    assert_eq!(
        gpu.backend().name(),
        "cpu",
        "with a device, --gpu selects the fused engine (CPU trampoline); a \"cuda\" \
         here would mean the fused engine regressed to the per-op tier"
    );
    let consumed = free_before.saturating_sub(free_after);
    assert!(
        consumed > (1 << 30),
        "with a device, --gpu must enter the fused engine (which holds its \
         weights device-resident); free VRAM fell by only {consumed} bytes, which \
         is what a CPU degrade that released its device buffers would show"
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

    // Per-op quantized arm. The committed tiny fixture is all-F32 with
    // `n_embd = 16`, below the 32-element block every quantization format uses,
    // so it cannot carry a quantized tensor; this Q4_K_M checkpoint is the only
    // quantized source. Build the model again against an explicit `CudaBackend`
    // and pre-upload the checkpoint's weights so the quantized store and the
    // `vec_mat_q*` kernels are actually exercised. Loaded after the fused engine
    // is dropped so only one resident copy exists at a time.
    drop(gpu);
    // The per-op tier uploads a device copy of every matmul weight, so it needs
    // every device-resident weight (all but the host-only PLE table) in VRAM
    // at once, plus its scratch. Qwen4-35B-A3B's Q4_K_M cannot fit that on a
    // 24 GB card: say so and stop here rather than report an OOM as a parity
    // failure. The CPU-vs-fused arm above has already run.
    let checkpoint_bytes: usize = {
        let gguf = llama_rs::gguf::GgufFile::open(&path).expect("the real checkpoint must open");
        // The PLE table stays host-side (mmap-backed); the per-op tier never
        // uploads it.
        gguf.data
            .tensors
            .iter()
            .filter(|t| t.name != "per_layer_token_embd.weight")
            .map(|t| t.data_size())
            .sum()
    };
    let free = device_free_bytes().expect("a present device must report free memory");
    // Headroom for the per-op scratch and the KV cache.
    let needed = checkpoint_bytes + (1usize << 30);
    if free < needed {
        let per_op_required = std::env::var("QWEN4EXP_REQUIRE_PER_OP").ok().as_deref() == Some("1");
        assert!(
            !per_op_required,
            "QWEN4EXP_REQUIRE_PER_OP=1 but the device has {free} free bytes; the \
             per-op arm needs {needed} ({checkpoint_bytes} of weights + 1 GiB)"
        );
        eprintln!(
            "Skipping the per-op arm: {free} free device bytes, needs {needed} \
             ({checkpoint_bytes} of weights + 1 GiB)"
        );
        return;
    }
    let (per_op, mut per_op_ctx, per_op_backend) = per_op_cuda_model(&path, true);
    assert!(
        per_op_backend.has_gpu_weight("blk.0.attn_qkv.weight"),
        "the quantized per-op arm must have uploaded its matmul weights"
    );
    // The arm only proves the quantized store if the checkpoint actually
    // carries quantized weights AND the upload kept them quantized. Read the
    // GGUF header (no tensor data) for the file dtype, then read the uploaded
    // store entry's dtype through `gpu_weight_dtype`, so pointing
    // `QWEN4EXP_REAL_MODEL` at an F32 file -- or uploading a quantized file
    // through the host-dequantize-to-f32 fallback -- fails instead of silently
    // passing while exercising only the dense path.
    {
        let gguf = llama_rs::gguf::GgufFile::open(&path).expect("the real checkpoint must open");
        // The published Qwen4 layout stores the GDN qkv fused with z
        // (`attn_qkv_gate`); the loader splits it into `attn_qkv` at load.
        let info = gguf
            .data
            .tensors
            .iter()
            .find(|t| t.name == "blk.0.attn_qkv.weight" || t.name == "blk.0.attn_qkv_gate.weight")
            .expect("the real checkpoint must carry blk.0.attn_qkv(_gate).weight");
        assert!(
            info.dtype.block_size() > 1,
            "the quantized per-op arm needs a quantized checkpoint; \
             blk.0.attn_qkv.weight is {:?} (block size 1)",
            info.dtype
        );
        // The store entry is the thing the kernels actually read: it must
        // report a quantized dtype too, not `F32` from a host dequantize.
        let stored = per_op_backend
            .gpu_weight_dtype("blk.0.attn_qkv.weight")
            .expect("the uploaded matmul weight must be resident in the store");
        assert!(
            stored.block_size() > 1,
            "the uploaded blk.0.attn_qkv.weight must stay quantized in the store, \
             got {stored:?} (the host-dequantize-to-f32 fallback would exercise only \
             the dense kernels)"
        );
    }
    let (per_op_tokens, per_op_prefill, per_op_final) =
        greedy_model(per_op.as_ref(), &mut per_op_ctx, &prompt, 16);
    // `CudaBackend::stats` counts every dispatched op -- a hit for each op that
    // ran on the device and a fallback for each op delegated to `CpuBackend`,
    // not just `vec_mat_q`. A nonzero hit count with zero fallbacks proves the
    // op stream ran on the device rather than through `CpuBackend`; the
    // quantized kernels are covered because the pre-uploaded store is their
    // only weight source, not because the counter isolates them.
    let (per_op_hits, per_op_fallbacks) = per_op_backend.stats();
    eprintln!(
        "qwen4exp real per-op={per_op_tokens:?} gpu_hits={per_op_hits} cpu_fallbacks={per_op_fallbacks}"
    );
    assert!(
        per_op_hits > 0,
        "the quantized per-op arm must dispatch device kernels"
    );
    assert_eq!(
        per_op_fallbacks, 0,
        "the quantized per-op arm must not fall back to CPU matmuls"
    );
    assert_eq!(
        cpu_tokens, per_op_tokens,
        "qwen4exp real-checkpoint CPU and per-op (quantized) greedy streams must match"
    );
    assert_logits_close(
        &cpu_prefill,
        &per_op_prefill,
        REAL_LOGIT_REL_TOL,
        "qwen4exp real per-op prefill",
    );
    assert_logits_close(
        &cpu_final,
        &per_op_final,
        REAL_LOGIT_REL_TOL,
        "qwen4exp real per-op final",
    );
}

/// A pipeline shard owns a contiguous layer range and must upload only that
/// range's matmul weights, not the whole checkpoint. This runs on the 4-layer
/// tiny fixture; the function under test is handed the range's already-built
/// layers, so it can never see a name outside it, and a bare
/// `!has_gpu_weight("blk.2...")` probe is therefore structurally guaranteed and
/// pins nothing. Instead pin the store's exact byte size: the two-layer upload
/// must equal its two layers uploaded separately, so an upload that ignored
/// `layers` would fail the equality.
#[test]
fn qwen4exp_range_upload_uploads_only_the_range() {
    if !cuda_available() {
        return;
    }
    let (_dir, path) = common::write_tiny_qwen4exp_gguf();
    let loader = llama_rs::model::ModelLoader::load(&path).unwrap();
    let config = loader.config().clone();

    let upload = |range: std::ops::Range<usize>| {
        let layers = llama_rs::model::qwen4exp::load_qwen4exp_layers_in(&loader, range, &config)
            .expect("the tiny fixture must build a qwen4exp range");
        let mut cuda = CudaBackend::new().unwrap();
        cuda.load_qwen4exp_layer_weights(&layers)
            .expect("a named-range qwen4exp upload must succeed");
        cuda
    };

    let range = upload(0..2);
    assert!(
        range.has_gpu_weight("blk.0.hc_attn_down.weight"),
        "a weight inside the uploaded range must resolve on the device"
    );
    assert!(
        range.has_gpu_weight("blk.1.hc_attn_down.weight"),
        "the range's last layer must resolve on the device"
    );

    // The store's bytes are the sum of its layers' bytes, so a range that
    // pulled in any other layer (or the head) would not match.
    let layer0 = upload(0..1);
    let layer1 = upload(1..2);
    assert_eq!(
        range.gpu_weight_vram(),
        layer0.gpu_weight_vram() + layer1.gpu_weight_vram(),
        "the 0..2 store must hold exactly layers 0 and 1: a wider upload would \
         exceed the sum and a dropped layer would fall short"
    );
}
