//! Spec §7 oracle: streamed CPU output is byte-identical to resident.
//! Greedy decoding only — byte identity is meaningless under sampling.

use llama_rs::model::streaming::{CacheMode, StreamingConfig};
use llama_rs::model::{ModelLoader, ModelSource};

mod common; // fixture builder shared with future streaming tests

#[test]
fn streamed_generation_bit_identical_to_resident() {
    let (dir, gguf_path) = common::write_tiny_moe_gguf(); // 2 layers, 4 experts, top-2, F32
    let _keep = dir;

    let run = |streaming: Option<StreamingConfig>| -> Vec<u8> {
        let mut loader = ModelLoader::load(&gguf_path).unwrap();
        if let Some(cfg) = streaming {
            loader.set_streaming(cfg);
        }
        let model = loader.build_model().unwrap();
        // Greedy-decode 8 tokens from a fixed prompt of token ids.
        common::greedy_tokens_bytes_from_model(&model, &[1, 2, 3], 8)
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
        // Pathologically tiny-but-valid budget: floor exactly (forces
        // eviction every layer). common computes it from the fixture.
        budget_bytes: Some(common::floor_budget()),
        ..Default::default()
    }));

    assert_eq!(resident, view, "ViewOnly must be bit-identical");
    assert_eq!(
        resident, lru_tiny,
        "LRU under eviction pressure must be bit-identical"
    );
}

/// Streaming must actually engage (not silently fall back to resident) —
/// verified via `ExpertStore::stats()` miss counters rather than adding new
/// test-only API surface.
#[test]
fn streaming_engages_and_records_misses() {
    let (dir, gguf_path) = common::write_tiny_moe_gguf();
    let _keep = dir;

    let mut loader = ModelLoader::load(&gguf_path).unwrap();
    loader.set_streaming(StreamingConfig {
        enabled: true,
        cache: CacheMode::Lru,
        budget_bytes: Some(common::floor_budget()),
        ..Default::default()
    });
    // Grab the store before `build_model` consumes the loader.
    let store = loader.expert_store().expect("store constructed");

    let model = loader.build_model().unwrap();
    let _ = common::greedy_tokens_bytes_from_model(&model, &[1, 2, 3], 8);

    let stats = store.stats();
    assert!(stats.misses > 0, "expected cache misses under streaming");
    assert!(stats.evictions > 0, "tiny budget should force evictions");
}
