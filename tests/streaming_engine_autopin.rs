//! Phase-3 wiring oracle: proves `Engine::load` itself (not the loader
//! directly, as `tests/streaming_learning.rs` exercises) calls
//! `ExpertStore::auto_pin()` after building the model. The other streaming
//! tests all go through `ModelLoader`/`SafeTensorsLoader` and call
//! `store.auto_pin()` manually, which proves the store's logic but never
//! proves the `Engine::load_gguf`/`load_safetensors` call sites (engine.rs
//! ~506, ~695) are actually reached with a populated `expert_store`.

mod common;

use llama_rs::engine::{Engine, EngineConfig};
use llama_rs::model::streaming::{CacheMode, StreamingConfig, UsageFile};

/// `write_tiny_moe_gguf`'s fixed shape: 2 layers, 4 routed experts each
/// (see `tests/common/mod.rs`'s module constants). `ExpertStore::fingerprint`
/// returns `(layer_idx, expert_count)` pairs sorted by layer, so a
/// freshly-registered store over this fixture reports exactly this. This is
/// asserted directly against a real store below rather than trusted blind,
/// since a mismatch here is silently treated as a stale/foreign usage file
/// and `auto_pin` becomes a no-op (cold start) instead of a test failure —
/// exactly the failure mode this oracle exists to catch.
const EXPECTED_FINGERPRINT: [(u32, u32); 2] = [(0, 4), (1, 4)];

#[test]
fn engine_load_fingerprint_matches_fixture_shape() {
    // Verify `EXPECTED_FINGERPRINT` against a real `ExpertStore` built over
    // the same fixture via the loader path (not asserted from the fixture's
    // constants alone), so the hardcoded fingerprint above can't silently
    // drift from what `Engine::load`'s store actually computes.
    use llama_rs::model::{ModelLoader, ModelSource};

    let (_dir, path) = common::write_tiny_moe_gguf();
    let mut loader = ModelLoader::load(&path).unwrap();
    loader.set_streaming(StreamingConfig {
        enabled: true,
        cache: CacheMode::Lru,
        budget_bytes: Some(common::floor_budget()),
        ..Default::default()
    });
    let store = loader.expert_store();
    let _model = loader.build_model().unwrap();
    let store = store.expect("streaming enabled: store must exist");
    assert_eq!(store.fingerprint(), EXPECTED_FINGERPRINT.to_vec());
}

/// End-to-end: `Engine::load` on a GGUF path with `streaming.usage_file`
/// pointing at a pre-seeded usage file must itself invoke `auto_pin` (engine
/// wiring at `load_gguf`, ~line 506) and pin bytes from it — proven by
/// `expert_store().stats().pinned_bytes > 0` on the returned `Engine`,
/// without the test ever calling `auto_pin` itself.
#[test]
fn engine_load_auto_pins_hot_experts_from_usage_file() {
    let (_dir, path) = common::write_tiny_moe_gguf();
    let usage_path = _dir.path().join("model.llrs-usage");

    // Pre-seed a usage file naming every expert on layer 0 as hot and layer
    // 1 as cold, so a successful auto-pin has an unambiguous, nonzero
    // `pinned_bytes` signature to assert on.
    UsageFile {
        fingerprint: EXPECTED_FINGERPRINT.to_vec(),
        heats: vec![(0, 0, 9.0), (0, 1, 8.0), (0, 2, 7.0), (0, 3, 6.0)],
    }
    .save(&usage_path)
    .expect("seed usage file must save");
    assert!(usage_path.exists());

    let config = EngineConfig {
        model_path: path.to_string_lossy().into_owned(),
        streaming: Some(StreamingConfig {
            enabled: true,
            cache: CacheMode::Lru,
            budget_bytes: Some(common::floor_budget()),
            usage_file: Some(usage_path.clone()),
            pin_budget: Some(1 << 20), // generous: whole hot set fits
            ..Default::default()
        }),
        ..Default::default()
    };

    let engine = Engine::load(config).expect("Engine::load with streaming must succeed");

    let store = engine
        .expert_store()
        .expect("streaming enabled: Engine::load must populate expert_store()");
    assert_eq!(
        store.fingerprint(),
        EXPECTED_FINGERPRINT.to_vec(),
        "fixture fingerprint must match the usage file seeded above"
    );

    let stats = store.stats();
    assert!(
        stats.pinned_bytes > 0,
        "Engine::load must have called store.auto_pin() and pinned from the \
         pre-seeded usage file, but pinned_bytes was 0"
    );
}
