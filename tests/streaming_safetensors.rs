//! Phase-2 oracle: streamed SafeTensors CPU output is byte-identical to
//! the resident eager-loaded SafeTensors path. Greedy decoding only.

mod common;

use llama_rs::model::streaming::{CacheMode, StreamingConfig};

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
