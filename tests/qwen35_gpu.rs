//! Streaming, hidden-only CUDA engine for Qwen3.5 (`GpuOnlyInference::from_source`).

#![cfg(feature = "cuda")]

mod common;

use std::path::PathBuf;
use std::sync::Arc;

use common::{Qwen35Dims, write_qwen35_safetensors_dir};
use llama_rs::backend::cpu::CpuBackend;
use llama_rs::backend::cuda::gpu_only::{GpuOnlyInference, GpuOnlyOptions};
use llama_rs::model::lora_merge::{LoraMergedSource, PeftLora};
use llama_rs::model::{Model, ModelSource, build_llama_model};
use llama_rs::safetensors::SafeTensorsLoader;

fn fixture() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/qwen35/hf_reference")
}

fn reference() -> serde_json::Value {
    let text = std::fs::read_to_string(fixture().join("reference.json")).unwrap();
    serde_json::from_str(&text).unwrap()
}

fn f32_list(v: &serde_json::Value) -> Vec<f32> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap() as f32)
        .collect()
}

fn opts() -> GpuOnlyOptions {
    GpuOnlyOptions {
        keep_bf16: true,
        hidden_only: true,
    }
}

/// `max |got - want| <= rel * max(max |want|, 1)`.
fn assert_close(got: &[f32], want: &[f32], rel: f32, what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    assert!(
        got.iter().all(|v| v.is_finite()),
        "{what}: non-finite output"
    );
    let ref_max = want.iter().fold(0f32, |m, v| m.max(v.abs()));
    let tol = rel * ref_max.max(1.0);
    let max_diff = got
        .iter()
        .zip(want)
        .fold(0f32, |m, (a, b)| m.max((a - b).abs()));
    assert!(
        max_diff <= tol,
        "{what}: max |cuda - ref| = {max_diff:e} exceeds {tol:e} (ref max {ref_max})"
    );
}

fn token_ids() -> Vec<u32> {
    reference()["token_ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_u64().unwrap() as u32)
        .collect()
}

#[test]
fn tiny_fixture_cuda_last_hidden_matches_hf_merged() {
    let want = f32_list(&reference()["merged_last_hidden"]);
    let loader = SafeTensorsLoader::load(&fixture()).unwrap();
    let lora = PeftLora::load(&fixture().join("adapter"), loader.architecture()).unwrap();
    let merged = LoraMergedSource::new(&loader, &lora).unwrap();
    let config = merged.config().clone();
    let mut engine = GpuOnlyInference::from_source(&merged, &config, 64, opts()).unwrap();
    let got = engine.last_hidden(&token_ids()).unwrap();
    assert_close(&got, &want, 1e-4, "tiny merged last hidden");
}

#[test]
fn cuda_last_hidden_is_repeatable() {
    let loader = SafeTensorsLoader::load(&fixture()).unwrap();
    let config = loader.config().clone();
    let mut engine = GpuOnlyInference::from_source(&loader, &config, 64, opts()).unwrap();
    let tokens = token_ids();
    let first = engine.last_hidden(&tokens).unwrap();
    let second = engine.last_hidden(&tokens).unwrap();
    assert_eq!(first, second, "two calls on the same tokens differ");
    let other: Vec<u32> = tokens.iter().rev().map(|t| (t + 1) % 256).collect();
    let between = engine.last_hidden(&other).unwrap();
    assert_ne!(
        between, first,
        "different tokens gave the same hidden state"
    );
    let third = engine.last_hidden(&tokens).unwrap();
    assert_eq!(first, third, "an intervening call changed the result");
}

#[test]
fn real_dims_two_layer_cpu_cuda_parity() {
    let dir = tempfile::tempdir().unwrap();
    let dims = Qwen35Dims {
        hidden: 4096,
        layers_linear_then_full: (1, 1),
        heads: 16,
        kv_heads: 4,
        head_dim: 256,
        lin_k_heads: 16,
        lin_v_heads: 32,
        lin_head_dim: 128,
        intermediate: 12288,
        vocab: 512,
    };
    write_qwen35_safetensors_dir(dir.path(), &dims, 0x5eed);
    let tokens: Vec<u32> = (0..40u32).map(|i| (i * 37 + 11) % 512).collect();

    let loader = SafeTensorsLoader::load(dir.path()).unwrap();
    let want = {
        let model = build_llama_model(&loader).unwrap();
        let mut ctx = model.create_context(Arc::new(CpuBackend::new()));
        let h = model.hidden_states(&tokens, &mut ctx).unwrap();
        h.as_f32().unwrap().to_vec()
    };

    let config = loader.config().clone();
    let mut engine = GpuOnlyInference::from_source(&loader, &config, 64, opts()).unwrap();
    tracing::info!(vram_bytes = engine.vram_usage(), "real-dims fixture");
    eprintln!(
        "real-dims fixture weight VRAM: {} bytes",
        engine.vram_usage()
    );
    let got = engine.last_hidden(&tokens).unwrap();
    assert_close(&got, &want, 1e-3, "real-dims last hidden");
}
