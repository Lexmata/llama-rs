//! Phase-3 oracle: a second run warm-starts from the usage file the first
//! run wrote, pins the hottest experts, serves them without misses, and
//! produces byte-identical output.

mod common;

use llama_rs::model::streaming::{CacheMode, StreamingConfig};

#[test]
fn warm_start_pins_hot_experts_and_stays_bit_identical() {
    let (dir, path) = common::write_tiny_moe_gguf();
    let _keep = &dir;
    let usage = dir.path().join("model.llrs-usage");

    let run = |cfg: Option<StreamingConfig>| -> (Vec<u8>, llama_rs::model::streaming::StoreStats) {
        common::greedy_run_with_store(&path, cfg, &[1, 2, 3], 8)
    };

    let resident = run(None).0;

    // Run 1: cold, records + persists heats.
    let cold_cfg = StreamingConfig {
        enabled: true,
        cache: CacheMode::Lru,
        budget_bytes: Some(common::floor_budget()),
        usage_file: Some(usage.clone()),
        pin_budget: Some(0), // no pinning yet — pure recording
        ..Default::default()
    };
    let (cold_out, cold_stats) = run(Some(cold_cfg));
    assert_eq!(resident, cold_out);
    assert!(usage.exists(), "run 1 must persist the usage file");
    assert!(cold_stats.misses > 0);

    // Run 2: warm — auto-pin from the file with a generous pin budget.
    let warm_cfg = StreamingConfig {
        enabled: true,
        cache: CacheMode::Lru,
        budget_bytes: Some(common::floor_budget()),
        usage_file: Some(usage.clone()),
        pin_budget: Some(1 << 20),
        repin: 0,
        ..Default::default()
    };
    let (warm_out, warm_stats) = run(Some(warm_cfg));
    assert_eq!(resident, warm_out, "pinned tier must stay bit-identical");
    assert!(warm_stats.pinned_bytes > 0, "auto-pin must engage");
    assert!(warm_stats.pin_hits > 0, "decode must be served from pins");
    assert!(
        warm_stats.misses < cold_stats.misses,
        "warm start must miss less than cold ({} vs {})",
        warm_stats.misses,
        cold_stats.misses
    );
}

#[test]
fn warm_start_pins_hot_experts_and_stays_bit_identical_safetensors() {
    let (dir, path) = common::write_tiny_qwen3_moe_safetensors();
    let _keep = &dir;
    let usage = dir.path().join("model.llrs-usage");

    let run = |cfg: Option<StreamingConfig>| -> (Vec<u8>, llama_rs::model::streaming::StoreStats) {
        common::greedy_run_with_store_safetensors_llama(&path, cfg, &[1, 2, 3], 8)
    };

    let resident = run(None).0;

    // Run 1: cold, records + persists heats.
    let cold_cfg = StreamingConfig {
        enabled: true,
        cache: CacheMode::Lru,
        budget_bytes: Some(common::qwen3_moe_floor_budget()),
        usage_file: Some(usage.clone()),
        pin_budget: Some(0), // no pinning yet — pure recording
        ..Default::default()
    };
    let (cold_out, cold_stats) = run(Some(cold_cfg));
    assert_eq!(resident, cold_out);
    assert!(usage.exists(), "run 1 must persist the usage file");
    assert!(cold_stats.misses > 0);

    // Run 2: warm — auto-pin from the file with a generous pin budget.
    let warm_cfg = StreamingConfig {
        enabled: true,
        cache: CacheMode::Lru,
        budget_bytes: Some(common::qwen3_moe_floor_budget()),
        usage_file: Some(usage.clone()),
        pin_budget: Some(1 << 20),
        repin: 0,
        ..Default::default()
    };
    let (warm_out, warm_stats) = run(Some(warm_cfg));
    assert_eq!(resident, warm_out, "pinned tier must stay bit-identical");
    assert!(warm_stats.pinned_bytes > 0, "auto-pin must engage");
    assert!(warm_stats.pin_hits > 0, "decode must be served from pins");
    assert!(
        warm_stats.misses < cold_stats.misses,
        "warm start must miss less than cold ({} vs {})",
        warm_stats.misses,
        cold_stats.misses
    );
}
