//! SafeTensors-path parity against HuggingFace for the generic attention
//! builder.
//!
//! `tests/fixtures/hf_parity/<arch>/` holds a tiny random transformers model
//! per architecture plus HF's own every-position logits
//! (`make_fixtures.py`). Each checkpoint is loaded straight from SafeTensors
//! and decoded token by token; every position must match.
//!
//! Position 0 is RoPE-free, so it cannot tell RoPE pairings apart; positions
//! 1+ can. These fixtures pin that HF checkpoints load with the half-split
//! (NeoX) pairing transformers uses for every one of them — an interleaved
//! pairing moved these logits by 0.3-2.4 — and that a transformers-5
//! Qwen3-MoE `config.json` (`num_local_experts`) still loads as MoE.

use std::path::Path;
use std::sync::Arc;

use llama_rs::backend::Backend;
use llama_rs::backend::cpu::CpuBackend;
use llama_rs::model::{Architecture, Model, ModelSource, RopeType, build_llama_model};
use llama_rs::safetensors::SafeTensorsLoader;
use serde_json::Value;

/// `f32::max` that propagates NaN, so a NaN logit fails `< TOL` instead of
/// being folded away as 0.
fn nan_max(acc: f32, d: f32) -> f32 {
    if d.is_nan() || d > acc { d } else { acc }
}

/// Observed error is ~1e-6 (f32 throughout).
const TOL: f32 = 1e-4;

fn check(arch_dir: &str, want_arch: Architecture, want_moe: bool) {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/hf_parity")
        .join(arch_dir);
    let reference: Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("reference.json")).unwrap())
            .unwrap();
    let loader = SafeTensorsLoader::load(&dir).unwrap();
    assert_eq!(loader.architecture(), want_arch);
    assert_eq!(loader.config().rope_config.rope_type, RopeType::NeoX);
    assert_eq!(
        loader.config().is_moe(),
        want_moe,
        "{arch_dir}: MoE detection"
    );
    let model = build_llama_model(&loader).unwrap();
    let backend: Arc<dyn Backend> = Arc::new(CpuBackend::default());
    let mut ctx = model.create_context(backend);

    let rows = reference["logits"].as_array().unwrap();
    for (t, tok) in reference["input_ids"]
        .as_array()
        .unwrap()
        .iter()
        .enumerate()
    {
        let got = model
            .forward(&[tok.as_u64().unwrap() as u32], &mut ctx)
            .unwrap();
        let want: Vec<f32> = rows[t]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap() as f32)
            .collect();
        let got = got.as_f32().unwrap();
        assert_eq!(
            got.len(),
            want.len(),
            "{arch_dir}: position {t}: logit count"
        );
        let d = got
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, nan_max);
        assert!(d < TOL, "{arch_dir}: position {t}: max |port - HF| = {d}");
    }
}

#[test]
fn llama_matches_hf() {
    check("llama", Architecture::Llama, false);
}

/// Gated-FFN biases (`mlp_bias`) are loaded and added on the host.
#[test]
fn llama_mlp_bias_matches_hf() {
    check("llama_mlp_bias", Architecture::Llama, false);
}

/// The fused GPU engines do not add gated-FFN biases, so they must refuse
/// such a model rather than compute different logits.
#[test]
fn fused_engines_refuse_gated_ffn_biases() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/hf_parity/llama_mlp_bias");
    let model = build_llama_model(&SafeTensorsLoader::load(&dir).unwrap()).unwrap();
    for caps in [
        llama_rs::backend::GenericGpuCaps::VULKAN,
        llama_rs::backend::GenericGpuCaps::METAL,
        llama_rs::backend::GenericGpuCaps::DX12,
        llama_rs::backend::GenericGpuCaps::HAILO,
    ] {
        let reason = llama_rs::backend::generic_gpu_unsupported(&model, "test", caps, 64)
            .expect("a biased gated FFN must be refused");
        assert!(reason.contains("gated feed-forward biases"), "{reason}");
    }
    #[cfg(feature = "cuda")]
    {
        let reason =
            llama_rs::backend::cuda::gpu_only::GpuOnlyInference::unsupported_reason(&model)
                .expect("the fused CUDA engine must refuse it too");
        assert!(reason.contains("gated feed-forward biases"), "{reason}");
    }
    // The bias-free llama fixture is accepted.
    let plain = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/hf_parity/llama");
    let plain = build_llama_model(&SafeTensorsLoader::load(&plain).unwrap()).unwrap();
    assert_eq!(
        llama_rs::backend::generic_gpu_unsupported(
            &plain,
            "test",
            llama_rs::backend::GenericGpuCaps::VULKAN,
            64
        ),
        None
    );
}

#[test]
fn qwen2_matches_hf() {
    check("qwen2", Architecture::Qwen2, false);
}

#[test]
fn qwen3_matches_hf() {
    check("qwen3", Architecture::Qwen3, false);
}

#[test]
fn qwen2_moe_matches_hf() {
    check("qwen2_moe", Architecture::Qwen2Moe, true);
}

#[test]
fn qwen3_moe_transformers5_config_matches_hf() {
    check("qwen3_moe", Architecture::Qwen3Moe, true);
}

#[test]
fn mistral_matches_hf() {
    check("mistral", Architecture::Mistral, false);
}

#[test]
fn gemma_matches_hf() {
    check("gemma", Architecture::Gemma, false);
}

#[test]
fn hunyuan_v1_dense_matches_hf() {
    check("hunyuan_v1_dense", Architecture::HunyuanDense, false);
}

/// The fused CUDA engine must reproduce the same HF logits as the host
/// forward for every fixture, notably the windowed `mistral` one (8 tokens
/// past a 3-key window), which pins that the engine turns `sliding_window`
/// into the same first attended key as the host mask. Skips when no CUDA
/// device is present.
#[cfg(feature = "cuda")]
#[test]
fn cuda_gpu_only_matches_hf() {
    use llama_rs::backend::cuda::gpu_only::GpuOnlyInference;

    if let Err(e) = llama_rs::backend::cuda::CudaBackend::new() {
        assert!(
            std::env::var("LLAMA_RS_REQUIRE_CUDA").as_deref() != Ok("1"),
            "LLAMA_RS_REQUIRE_CUDA=1 but no usable CUDA device ({e})"
        );
        eprintln!("skipping: no usable CUDA device ({e})");
        return;
    }
    for arch_dir in [
        "llama",
        "qwen2",
        "qwen3",
        "qwen2_moe",
        "qwen3_moe",
        "mistral",
        "gemma",
        "hunyuan_v1_dense",
    ] {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/hf_parity")
            .join(arch_dir);
        let reference: Value =
            serde_json::from_str(&std::fs::read_to_string(dir.join("reference.json")).unwrap())
                .unwrap();
        let loader = SafeTensorsLoader::load(&dir).unwrap();
        let model = build_llama_model(&loader).unwrap();
        assert!(
            GpuOnlyInference::unsupported_reason(&model).is_none(),
            "{arch_dir}: fused CUDA engine refused the fixture"
        );
        let mut gpu = GpuOnlyInference::from_model(model, 64).unwrap();
        let rows = reference["logits"].as_array().unwrap();
        for (t, tok) in reference["input_ids"]
            .as_array()
            .unwrap()
            .iter()
            .enumerate()
        {
            let got = gpu.forward(tok.as_u64().unwrap() as u32).unwrap();
            let want = rows[t].as_array().unwrap();
            assert_eq!(
                got.len(),
                want.len(),
                "{arch_dir}: CUDA position {t}: logit count"
            );
            let d = got
                .iter()
                .zip(want)
                .map(|(a, b)| (a - b.as_f64().unwrap() as f32).abs())
                .fold(0.0f32, nan_max);
            assert!(
                d < TOL,
                "{arch_dir}: CUDA position {t}: max |gpu - HF| = {d}"
            );
        }
    }
}

/// A HF checkpoint converted to GGUF by this crate's own converter must
/// decode like HF too: the GGUF loader gives LLaMA-family files `Normal`
/// (interleaved) RoPE, so the converter must hand it Q/K rows in that order.
/// Every fixture is converted at F32 and decoded token by token through the
/// GGUF path.
#[test]
fn converted_gguf_matches_hf() {
    use llama_rs::convert::run::{ConvertOptions, convert_directory};
    use llama_rs::gguf::GgmlType;
    use llama_rs::model::ModelLoader;

    for arch_dir in [
        "llama",
        "llama_mlp_bias",
        "qwen2",
        "qwen3",
        "qwen2_moe",
        "qwen3_moe",
        "mistral",
        "gemma",
        "hunyuan_v1_dense",
    ] {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/hf_parity")
            .join(arch_dir);
        let reference: Value =
            serde_json::from_str(&std::fs::read_to_string(dir.join("reference.json")).unwrap())
                .unwrap();
        let out_dir = tempfile::TempDir::new().unwrap();
        let out = out_dir.path().join("model.gguf");
        let opts = ConvertOptions {
            target: GgmlType::F32,
            resume: false,
            ..Default::default()
        };
        convert_directory(&dir, &out, &opts)
            .unwrap_or_else(|e| panic!("{arch_dir}: convert failed: {e}"));
        let model = ModelLoader::load(&out)
            .unwrap_or_else(|e| panic!("{arch_dir}: GGUF load failed: {e}"))
            .build_model()
            .unwrap_or_else(|e| panic!("{arch_dir}: GGUF build failed: {e}"));
        let backend: Arc<dyn Backend> = Arc::new(CpuBackend::default());
        let mut ctx = model.create_context(backend);
        let rows = reference["logits"].as_array().unwrap();
        let mut worst = 0.0f32;
        for (t, tok) in reference["input_ids"]
            .as_array()
            .unwrap()
            .iter()
            .enumerate()
        {
            let got = model
                .forward(&[tok.as_u64().unwrap() as u32], &mut ctx)
                .unwrap();
            let got = got.as_f32().unwrap();
            let want = rows[t].as_array().unwrap();
            assert_eq!(
                got.len(),
                want.len(),
                "{arch_dir}: position {t}: logit count"
            );
            let d = got
                .iter()
                .zip(want)
                .map(|(a, b)| (a - b.as_f64().unwrap() as f32).abs())
                .fold(0.0f32, nan_max);
            if std::env::var("PARITY_DEBUG").is_ok() {
                eprintln!("{arch_dir}: converted position {t}: {d:e}");
            }
            worst = nan_max(worst, d);
        }
        eprintln!("{arch_dir}: converted GGUF worst |port - HF| = {worst:e}");
        assert!(
            worst < TOL,
            "{arch_dir}: converted GGUF max |port - HF| = {worst}"
        );
    }
}
