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
        let d = got
            .as_f32()
            .unwrap()
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(d < TOL, "{arch_dir}: position {t}: max |port - HF| = {d}");
    }
}

#[test]
fn llama_matches_hf() {
    check("llama", Architecture::Llama, false);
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
