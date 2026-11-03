//! Qwen3Next (`qwen3_next`) SafeTensors loading against the HuggingFace
//! reference.
//!
//! `tests/fixtures/qwen3next/hf_reference/` holds a tiny random
//! `Qwen3NextForCausalLM` (3 Gated DeltaNet layers + 1 gated full-attention
//! layer, MoE with a gated shared expert) and the logits transformers itself
//! produced for it (`make_hf_reference.py`). The checkpoint is loaded straight
//! from SafeTensors, with no GGUF in between, so this pins the name mapping,
//! the de-grouping of the fused DeltaNet projections, the zero-centred norm
//! and `A_log` transforms, partial RoPE and the expert layout against the
//! model's own reference implementation.
//!
//! Two layouts of the same weights are covered: the published hub layout
//! (one tensor per routed expert, as `Qwen/Qwen3-Coder-Next` ships) and the
//! fused `mlp.experts.gate_up_proj` layout transformers 5 saves.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use llama_rs::backend::Backend;
use llama_rs::backend::cpu::CpuBackend;
use llama_rs::model::{Architecture, Model, ModelSource, build_llama_model};
use llama_rs::safetensors::SafeTensorsLoader;
use serde_json::Value;

/// `f32::max` that propagates NaN, so a NaN logit fails `< TOL` instead of
/// being folded away as 0.
fn nan_max(acc: f32, d: f32) -> f32 {
    if d.is_nan() || d > acc { d } else { acc }
}

/// Worst `|port - HF|` tolerated on any logit. The fixture is f32 end to
/// end; the observed error is ~1.2e-5 on CPU and ~1.1e-5 on CUDA, which
/// leaves room for summation order without admitting a real layout,
/// transform or RoPE bug (rotating the trailing instead of the leading
/// partial-RoPE dims alone moves a logit by ~1e-1).
const TOL: f32 = 1e-4;

fn fixture_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/qwen3next/hf_reference")
}

fn reference() -> Value {
    let raw = std::fs::read_to_string(fixture_dir().join("reference.json")).unwrap();
    serde_json::from_str(&raw).unwrap()
}

fn as_f32s(v: &Value) -> Vec<f32> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap() as f32)
        .collect()
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, nan_max)
}

fn argmax(v: &[f32]) -> u32 {
    let mut best = 0;
    for (i, x) in v.iter().enumerate() {
        if *x > v[best] {
            best = i;
        }
    }
    best as u32
}

/// Every probe, token by token: the logits after feeding token `t` must
/// equal HF's logits at position `t` (full-sequence forward) — the same
/// numbers HF's cached incremental decode produces.
fn assert_matches_reference(dir: &Path) {
    let loader = SafeTensorsLoader::load(dir).unwrap();
    assert_eq!(loader.architecture(), Architecture::Qwen3Next);
    let model = build_llama_model(&loader).unwrap();
    let backend: Arc<dyn Backend> = Arc::new(CpuBackend::default());
    let reference = reference();

    let mut worst = 0.0f32;
    for probe in reference["probes"].as_array().unwrap() {
        let ids: Vec<u32> = probe["input_ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u32)
            .collect();
        let rows = probe["logits"].as_array().unwrap();
        let steps = probe["incremental_logits"].as_array().unwrap();
        let mut ctx = model.create_context(backend.clone());
        for (t, &tok) in ids.iter().enumerate() {
            let got = model.forward(&[tok], &mut ctx).unwrap();
            let got = got.as_f32().unwrap();
            let want = as_f32s(&rows[t]);
            let d = max_abs_diff(got, &want);
            assert!(
                d < TOL,
                "{}: probe {ids:?} position {t}: max |port - HF| = {d}",
                dir.display()
            );
            let inc = max_abs_diff(got, &as_f32s(&steps[t]));
            assert!(inc < TOL, "position {t}: incremental mismatch {inc}");
            worst = nan_max(worst, d);
        }

        // Whole-prompt prefill must land on the same last-position logits.
        let mut ctx = model.create_context(backend.clone());
        let got = model.forward(&ids, &mut ctx).unwrap();
        let d = max_abs_diff(got.as_f32().unwrap(), &as_f32s(rows.last().unwrap()));
        assert!(d < TOL, "probe {ids:?}: batched prefill max diff {d}");
    }
    eprintln!("{}: worst |port - HF| = {worst:e}", dir.display());

    // Greedy decode reproduces HF's token stream.
    let greedy = &reference["greedy"];
    let prompt: Vec<u32> = greedy["prompt"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as u32)
        .collect();
    let want: Vec<u32> = greedy["tokens"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as u32)
        .collect();
    let mut ctx = model.create_context(backend.clone());
    let mut logits = model.forward(&prompt, &mut ctx).unwrap();
    let mut got = Vec::new();
    for _ in 0..want.len() {
        let next = argmax(logits.as_f32().unwrap());
        got.push(next);
        logits = model.forward(&[next], &mut ctx).unwrap();
    }
    assert_eq!(got, want, "greedy stream diverges from HF");
}

#[test]
fn hub_layout_matches_hf_reference() {
    assert_matches_reference(&fixture_dir());
}

#[test]
fn transformers5_fused_expert_layout_matches_hf_reference() {
    assert_matches_reference(&fixture_dir().join("fused_experts"));
}

/// The config mapping the builder relies on, read from the fixture's
/// `config.json` (transformers 5 writes `rope_parameters`; the hub config
/// carries the same values as top-level `rope_theta` /
/// `partial_rotary_factor`, covered in `hf_config`'s unit tests).
#[test]
fn config_maps_deltanet_moe_and_partial_rope() {
    let loader = SafeTensorsLoader::load(&fixture_dir()).unwrap();
    let cfg = loader.config();
    assert_eq!(cfg.ssm_n_group, 2);
    assert_eq!(cfg.ssm_dt_rank, 6);
    assert_eq!(cfg.ssm_d_state, 4);
    assert_eq!(cfg.ssm_d_inner, 36);
    assert_eq!(cfg.expert_intermediate_size, 6);
    assert_eq!(cfg.ssm_conv_kernel, 4);
    assert_eq!(cfg.num_experts, 4);
    assert_eq!(cfg.num_experts_per_token, 2);
    assert_eq!(cfg.head_dim, 8);
    assert_eq!(cfg.rope_config.n_dims, 4);
    assert!(cfg.moe_renormalize_topk);
}

/// The fused CUDA engine (`GpuOnlyInference`, which runs Qwen3Next's DeltaNet,
/// gated attention and MoE on the device) must reproduce the same HF logits
/// from the SafeTensors-loaded model. Skips when no CUDA device is present.
#[cfg(feature = "cuda")]
#[test]
fn cuda_gpu_only_matches_hf_reference() {
    use llama_rs::backend::cuda::gpu_only::GpuOnlyInference;

    if let Err(e) = llama_rs::backend::cuda::CudaBackend::new() {
        assert!(
            std::env::var("LLAMA_RS_REQUIRE_CUDA").as_deref() != Ok("1"),
            "LLAMA_RS_REQUIRE_CUDA=1 but no usable CUDA device ({e})"
        );
        eprintln!("skipping: no usable CUDA device ({e})");
        return;
    }
    let reference = reference();
    for dir in [fixture_dir(), fixture_dir().join("fused_experts")] {
        let loader = SafeTensorsLoader::load(&dir).unwrap();
        let model = build_llama_model(&loader).unwrap();
        let mut gpu = GpuOnlyInference::from_model(model, 64).unwrap();
        let mut worst = 0.0f32;
        for probe in reference["probes"].as_array().unwrap() {
            gpu.reset();
            let rows = probe["logits"].as_array().unwrap();
            for (t, tok) in probe["input_ids"].as_array().unwrap().iter().enumerate() {
                let got = gpu.forward(tok.as_u64().unwrap() as u32).unwrap();
                let d = max_abs_diff(&got, &as_f32s(&rows[t]));
                assert!(
                    d < TOL,
                    "{}: CUDA position {t}: max |gpu - HF| = {d}",
                    dir.display()
                );
                worst = nan_max(worst, d);
            }
        }
        eprintln!("{}: CUDA worst |gpu - HF| = {worst:e}", dir.display());
    }
}

/// Expert streaming streams each routed expert's projections by byte range
/// from disk. The hub layout has one tensor per expert; the transformers-5
/// layout fuses them, but every per-expert slice is still contiguous, so both
/// must stream and still match HF.
#[test]
fn streaming_both_expert_layouts_match_hf_reference() {
    use llama_rs::model::streaming::{CacheMode, StreamingConfig};
    let reference = reference();
    let probe = &reference["probes"][2];
    let rows = probe["logits"].as_array().unwrap();
    for dir in [fixture_dir(), fixture_dir().join("fused_experts")] {
        let mut loader = SafeTensorsLoader::load(&dir).unwrap();
        loader
            .set_streaming(StreamingConfig {
                enabled: true,
                cache: CacheMode::ViewOnly,
                ..Default::default()
            })
            .unwrap();
        let store = loader.expert_store().expect("store constructed");
        let model = build_llama_model(&loader).unwrap();
        let backend: Arc<dyn Backend> = Arc::new(CpuBackend::default());
        let mut ctx = model.create_context(backend);
        for (t, tok) in probe["input_ids"].as_array().unwrap().iter().enumerate() {
            let got = model
                .forward(&[tok.as_u64().unwrap() as u32], &mut ctx)
                .unwrap();
            let d = max_abs_diff(got.as_f32().unwrap(), &as_f32s(&rows[t]));
            assert!(
                d < TOL,
                "{}: streamed position {t}: max |port - HF| = {d}",
                dir.display()
            );
        }
        assert!(
            store.stats().misses > 0,
            "{}: experts must actually stream",
            dir.display()
        );
    }
}

/// The published checkpoint is bf16. The `bf16/` fixture (fused-expert
/// layout, every tensor bf16) exercises the 2-byte DeltaNet row gather, the
/// bf16 `1 + w` / `-exp(A_log)` transforms and 2-byte fused-expert streaming
/// offsets, eagerly and streamed, against HF run on the same rounded weights.
#[test]
fn bf16_checkpoint_matches_hf_reference() {
    use llama_rs::model::streaming::{CacheMode, StreamingConfig};
    let dir = fixture_dir().join("bf16");
    let reference: Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("reference.json")).unwrap())
            .unwrap();
    for streaming in [false, true] {
        let mut loader = SafeTensorsLoader::load(&dir).unwrap();
        if streaming {
            loader
                .set_streaming(StreamingConfig {
                    enabled: true,
                    cache: CacheMode::ViewOnly,
                    ..Default::default()
                })
                .unwrap();
        }
        let store = loader.expert_store();
        let model = build_llama_model(&loader).unwrap();
        let backend: Arc<dyn Backend> = Arc::new(CpuBackend::default());
        let mut worst = 0.0f32;
        for probe in reference["probes"].as_array().unwrap() {
            let rows = probe["logits"].as_array().unwrap();
            let mut ctx = model.create_context(backend.clone());
            for (t, tok) in probe["input_ids"].as_array().unwrap().iter().enumerate() {
                let got = model
                    .forward(&[tok.as_u64().unwrap() as u32], &mut ctx)
                    .unwrap();
                let d = max_abs_diff(got.as_f32().unwrap(), &as_f32s(&rows[t]));
                assert!(
                    d < TOL,
                    "bf16 (streaming={streaming}) position {t}: max |port - HF| = {d}"
                );
                worst = nan_max(worst, d);
            }
        }
        if streaming {
            let store = store.expect("streaming constructs an expert store");
            assert!(
                store.stats().misses > 0,
                "bf16 experts must actually stream"
            );
        }
        eprintln!("bf16 (streaming={streaming}): worst |port - HF| = {worst:e}");
    }
}
