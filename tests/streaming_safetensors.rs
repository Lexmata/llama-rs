//! Phase-2 oracle: streamed SafeTensors CPU output is byte-identical to
//! the resident eager-loaded SafeTensors path. Greedy decoding only.

mod common;

use llama_rs::backend::Backend;
use llama_rs::model::streaming::{CacheMode, StreamingConfig};
use llama_rs::model::{Model, ModelSource};
use llama_rs::safetensors::SafeTensorsLoader;

#[test]
fn safetensors_streamed_generation_bit_identical_to_resident() {
    let (dir, path) = common::write_tiny_moe_safetensors(); // BF16 per-expert weights, 2 layers, 4 experts, top-2
    let _keep = dir;

    let run = |streaming: Option<StreamingConfig>| -> Vec<u8> {
        common::greedy_tokens_bytes_safetensors(&path, streaming, &[1, 2, 3], 8)
    };

    let resident = run(None);
    let view = run(Some(StreamingConfig {
        enabled: true,
        cache: CacheMode::ViewOnly,
        ..Default::default()
    }));
    let lru_tiny = run(Some(StreamingConfig {
        enabled: true,
        cache: CacheMode::Lru,
        budget_bytes: Some(common::safetensors_floor_budget()),
        ..Default::default()
    }));

    assert_eq!(resident, view, "SafeTensors ViewOnly must be bit-identical");
    assert_eq!(
        resident, lru_tiny,
        "SafeTensors LRU under eviction must be bit-identical"
    );
}

/// SafeTensors streaming must actually engage (not silently fall back to eager) —
/// verified via `ExpertStore::stats()` miss counters rather than adding new
/// test-only API surface.
#[test]
fn safetensors_streaming_engages_and_records_misses() {
    let (dir, path) = common::write_tiny_moe_safetensors();
    let _keep = dir;

    let mut loader = SafeTensorsLoader::load(&path).unwrap();
    loader.set_streaming(StreamingConfig {
        enabled: true,
        cache: CacheMode::Lru,
        budget_bytes: Some(common::safetensors_floor_budget()),
        ..Default::default()
    });
    // Grab the store before `build_deepseek_model` consumes the loader.
    let store = loader.expert_store().expect("store constructed");

    let model = llama_rs::model::deepseek::build_deepseek_model(&loader).unwrap();

    // Greedy-decode 8 tokens from a fixed prompt of token ids.
    let backend: std::sync::Arc<dyn Backend> =
        std::sync::Arc::new(llama_rs::backend::cpu::CpuBackend::default());
    let mut ctx = model.create_context(backend.clone());

    let argmax = |logits: &llama_rs::tensor::Tensor| -> u32 {
        let data = logits.as_f32().unwrap();
        data.iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .unwrap()
            .0 as u32
    };

    let mut logits = model.forward(&[1, 2, 3], &mut ctx).unwrap();
    let mut _next = argmax(&logits);

    for _ in 1..8 {
        logits = model.forward(&[_next], &mut ctx).unwrap();
        _next = argmax(&logits);
    }

    let stats = store.stats();
    assert!(stats.misses > 0, "expected cache misses under SafeTensors streaming");
    assert!(stats.evictions > 0, "tiny budget should force evictions");
}

/// Non-MLA MoE (Qwen3-MoE family) analogue of
/// `safetensors_streamed_generation_bit_identical_to_resident`: same
/// bit-identity oracle, but through `build_llama_model` (the engine's
/// non-MLA path) instead of `build_deepseek_model`.
#[test]
fn qwen3_moe_streamed_generation_bit_identical_to_resident() {
    let (dir, path) = common::write_tiny_qwen3_moe_safetensors();
    let _keep = dir;

    let run = |streaming: Option<StreamingConfig>| -> Vec<u8> {
        common::greedy_tokens_bytes_safetensors_llama(&path, streaming, &[1, 2, 3], 8)
    };

    let resident = run(None);
    let view = run(Some(StreamingConfig {
        enabled: true,
        cache: CacheMode::ViewOnly,
        ..Default::default()
    }));
    let lru_tiny = run(Some(StreamingConfig {
        enabled: true,
        cache: CacheMode::Lru,
        budget_bytes: Some(common::qwen3_moe_floor_budget()),
        ..Default::default()
    }));

    assert_eq!(
        resident, view,
        "Qwen3-MoE SafeTensors ViewOnly must be bit-identical"
    );
    assert_eq!(
        resident, lru_tiny,
        "Qwen3-MoE SafeTensors LRU under eviction must be bit-identical"
    );
}

/// Non-MLA MoE analogue of `safetensors_streaming_engages_and_records_misses`:
/// confirms streaming actually engages (not a silent eager fallback) through
/// the `build_llama_model` path used for Qwen3-MoE.
#[test]
fn qwen3_moe_streaming_engages_and_records_misses() {
    let (dir, path) = common::write_tiny_qwen3_moe_safetensors();
    let _keep = dir;

    let mut loader = SafeTensorsLoader::load(&path).unwrap();
    loader.set_streaming(StreamingConfig {
        enabled: true,
        cache: CacheMode::Lru,
        budget_bytes: Some(common::qwen3_moe_floor_budget()),
        ..Default::default()
    });
    // Grab the store before `build_llama_model` consumes the loader.
    let store = loader.expert_store().expect("store constructed");

    let model = llama_rs::model::build_llama_model(&loader).unwrap();

    let backend: std::sync::Arc<dyn Backend> =
        std::sync::Arc::new(llama_rs::backend::cpu::CpuBackend::default());
    let mut ctx = model.create_context(backend.clone());

    let argmax = |logits: &llama_rs::tensor::Tensor| -> u32 {
        let data = logits.as_f32().unwrap();
        data.iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .unwrap()
            .0 as u32
    };

    let mut logits = model.forward(&[1, 2, 3], &mut ctx).unwrap();
    let mut next = argmax(&logits);

    for _ in 1..8 {
        logits = model.forward(&[next], &mut ctx).unwrap();
        next = argmax(&logits);
    }

    let stats = store.stats();
    assert!(
        stats.misses > 0,
        "expected cache misses under Qwen3-MoE SafeTensors streaming"
    );
    assert!(stats.evictions > 0, "tiny budget should force evictions");
}

/// `--streaming-requant q8_0` is best-effort and lossy relative to the
/// resident path, so this does not assert bit-identity with resident
/// (impractical to arrange eagerly-quantized weights through the public
/// API — see Task 7 brief). Instead it asserts the documented weaker
/// property: requant ON is deterministic — identical inputs produce
/// identical token streams across repeated runs.
#[test]
fn safetensors_requant_is_deterministic() {
    let (dir, path) = common::write_tiny_moe_safetensors();
    let _keep = dir;
    let cfg = || StreamingConfig {
        enabled: true,
        cache: CacheMode::Lru,
        budget_bytes: Some(1 << 20),
        requant: Some(llama_rs::model::streaming::RequantMode::Q8_0),
        ..Default::default()
    };
    let a = common::greedy_tokens_bytes_safetensors(&path, Some(cfg()), &[1, 2, 3], 8);
    let b = common::greedy_tokens_bytes_safetensors(&path, Some(cfg()), &[1, 2, 3], 8);
    assert_eq!(a, b, "requant path must be deterministic");
}
