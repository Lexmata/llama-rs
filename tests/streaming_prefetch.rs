//! Phase-4 Task 9 oracle: prefetch + batch-union stay byte-identical to
//! resident, across a LONG (multi-position) prompt (exercises the batched
//! union path in `Model::forward`) and every `PrefetchMode`, and batch-union
//! actually unions fetches rather than re-fetching per token.
//!
//! Greedy decoding only — byte identity is meaningless under sampling.
//!
//! `prefetch_loads` is produced by background pool threads (see
//! `ExpertStore`'s own `prefetch_populates_cache_without_heat_and_demand_gets_prefetch_hit`
//! unit test in `src/model/streaming/store.rs`), so a strict `> 0` read
//! right after decode can race the pool landing its loads. We use the same
//! bounded-spin pattern that unit test uses instead of asserting immediately
//! or weakening the assertion.

mod common;

use std::sync::Arc;
use std::time::Duration;

use llama_rs::model::streaming::{CacheMode, PrefetchMode, StoreStats, StreamingConfig};
use llama_rs::model::{ModelLoader, ModelSource};
use llama_rs::safetensors::SafeTensorsLoader;

/// Bounded wait for the background prefetch pool to land at least one load,
/// mirroring `store.rs`'s own `prefetch_populates_cache_without_heat_and_demand_gets_prefetch_hit`
/// unit test (2000 x 1ms spin). Returns the final stats snapshot regardless
/// of whether the wait condition was met — callers assert on the result.
fn wait_for_prefetch_loads(
    store: &Arc<llama_rs::model::streaming::ExpertStore>,
) -> StoreStats {
    let mut waited = 0;
    while store.stats().prefetch_loads == 0 && waited < 2000 {
        std::thread::sleep(Duration::from_millis(1));
        waited += 1;
    }
    store.stats()
}

/// GGUF run: loader -> set_streaming -> grab store -> build_model -> greedy
/// decode -> (if streaming) auto_pin/on_generation_end -> bounded wait for
/// prefetch to land -> (bytes, stats). Generalizes
/// `common::greedy_run_with_store` with the bounded prefetch wait Task 9
/// needs that the phase-3 helper (written before prefetch existed) doesn't
/// perform.
fn greedy_run_gguf_waiting_for_prefetch(
    path: &std::path::Path,
    streaming: Option<StreamingConfig>,
    prompt: &[u32],
    n: usize,
) -> (Vec<u8>, StoreStats) {
    let mut loader = ModelLoader::load(path).unwrap();
    if let Some(cfg) = streaming {
        loader.set_streaming(cfg);
    }
    let store = loader.expert_store();
    let model = loader.build_model().unwrap();

    if let Some(s) = &store {
        let _ = s.auto_pin();
    }
    let bytes = common::greedy_tokens_bytes_from_model(&model, prompt, n);
    if let Some(s) = &store {
        s.on_generation_end();
    }

    let stats = match &store {
        Some(s) => wait_for_prefetch_loads(s),
        None => StoreStats::default(),
    };
    (bytes, stats)
}

/// SafeTensors (Qwen3-MoE, non-MLA `build_llama_model` path) twin of
/// `greedy_run_gguf_waiting_for_prefetch`.
fn greedy_run_safetensors_llama_waiting_for_prefetch(
    path: &std::path::Path,
    streaming: Option<StreamingConfig>,
    prompt: &[u32],
    n: usize,
) -> (Vec<u8>, StoreStats) {
    use llama_rs::model::build_llama_model;

    let mut loader = SafeTensorsLoader::load(path).unwrap();
    if let Some(cfg) = streaming {
        loader.set_streaming(cfg);
    }
    let store: Option<Arc<llama_rs::model::streaming::ExpertStore>> = loader.expert_store();
    let model = build_llama_model(&loader).unwrap();

    if let Some(s) = &store {
        let _ = s.auto_pin();
    }
    let bytes = common::greedy_tokens_bytes_from_model(&model, prompt, n);
    if let Some(s) = &store {
        s.on_generation_end();
    }

    let stats = match &store {
        Some(s) => wait_for_prefetch_loads(s),
        None => StoreStats::default(),
    };
    (bytes, stats)
}

/// A long-ish prompt so prefill is genuinely multi-position — this is what
/// exercises `Model::forward`'s batch-union path
/// (`hiddens.len() > 1 && layer.is_streamed_moe()`), not just the unchanged
/// single-token decode path. `write_tiny_moe_gguf`'s vocab is 48, so tokens
/// 1..=16 are all valid ids.
fn long_gguf_prompt() -> Vec<u32> {
    (1u32..=16).collect()
}

#[test]
fn prefetch_and_batch_union_bit_identical_all_modes() {
    let (dir, path) = common::write_tiny_moe_gguf();
    let _keep = &dir;
    let prompt = long_gguf_prompt();

    let (resident, _) = greedy_run_gguf_waiting_for_prefetch(&path, None, &prompt, 8);

    for mode in [
        PrefetchMode::Off,
        PrefetchMode::Deferred,
        PrefetchMode::Lookahead,
    ] {
        let cfg = StreamingConfig {
            enabled: true,
            cache: CacheMode::Lru,
            // Pathologically tiny-but-valid budget: forces real evictions
            // (same convention as `streaming_bit_identity.rs`).
            budget_bytes: Some(common::floor_budget()),
            prefetch: mode,
            ..Default::default()
        };
        let (out, stats) = greedy_run_gguf_waiting_for_prefetch(&path, Some(cfg), &prompt, 8);
        assert_eq!(
            resident, out,
            "prefetch mode {mode:?} must be byte-identical to resident under a long, \
             multi-position prompt (batch-union path)"
        );
        if mode != PrefetchMode::Off {
            assert!(
                stats.prefetch_loads > 0,
                "mode {mode:?} should engage the pool and land at least one prefetch \
                 load (waited up to 2s for background threads); got {}",
                stats.prefetch_loads
            );
        }
    }
}

/// Proves batch-union actually unions fetches: a wide (16-token) prefill
/// under a GENEROUS budget must fetch each of this fixture's experts about
/// ONCE across the whole run, not once per (token, top-k) pair.
///
/// Bound derivation: `write_tiny_moe_gguf` has `N_LAYERS = 2` streamed MoE
/// layers, each with `NUM_EXPERTS = 4` routed experts (top-2). With a budget
/// large enough to hold every expert in every layer simultaneously
/// (`1 << 20` bytes, far above the fixture's total expert footprint), once
/// an expert is loaded it is never evicted — so across the ENTIRE run
/// (16-position batched prefill + 0 further decode steps, since `n == 1`)
/// each of the `2 * 4 = 8` distinct (layer, expert) pairs can miss (be
/// fetched from the backing store) AT MOST once. Absent batch-union, a naive
/// per-token per-layer fetch would instead cost up to
/// `positions * top_k * layers = 16 * 2 * 2 = 64` misses. So
/// `stats.misses <= 8` (not merely `<= 64`) is the union-specific bound this
/// test asserts.
#[test]
fn batch_union_reduces_fetch_count() {
    const N_LAYERS: u64 = 2;
    const NUM_EXPERTS: u64 = 4;
    const DISTINCT_LAYER_EXPERT_PAIRS: u64 = N_LAYERS * NUM_EXPERTS; // 8

    let (dir, path) = common::write_tiny_moe_gguf();
    let _keep = &dir;
    let prompt = long_gguf_prompt();

    let cfg = StreamingConfig {
        enabled: true,
        cache: CacheMode::Lru,
        // Generous: the whole union (all experts, all layers) fits at once.
        budget_bytes: Some(1 << 20),
        ..Default::default()
    };
    let (_out, stats) = common::greedy_run_with_store(&path, Some(cfg), &prompt, 1);

    assert!(
        stats.misses <= DISTINCT_LAYER_EXPERT_PAIRS,
        "batch-union must fetch each of the {DISTINCT_LAYER_EXPERT_PAIRS} (layer, expert) \
         pairs at most once across the whole prefill, not per-token/per-top-k (got {} misses)",
        stats.misses
    );
    assert!(
        stats.misses > 0,
        "sanity: streaming must have actually engaged (got 0 misses)"
    );
}

/// SafeTensors (Qwen3-MoE, non-MLA `build_llama_model` path) twin of
/// `prefetch_and_batch_union_bit_identical_all_modes`. `QW_VOCAB` is 16
/// (smaller than the GGUF fixture's 48), so the long prompt here uses
/// 1..=12 to stay in-range while still being genuinely multi-position.
#[test]
fn safetensors_prefetch_and_batch_union_bit_identical_all_modes() {
    let (dir, path) = common::write_tiny_qwen3_moe_safetensors();
    let _keep = &dir;
    let prompt: Vec<u32> = (1u32..=12).collect();

    let (resident, _) =
        greedy_run_safetensors_llama_waiting_for_prefetch(&path, None, &prompt, 6);

    for mode in [
        PrefetchMode::Off,
        PrefetchMode::Deferred,
        PrefetchMode::Lookahead,
    ] {
        let cfg = StreamingConfig {
            enabled: true,
            cache: CacheMode::Lru,
            budget_bytes: Some(common::qwen3_moe_floor_budget()),
            prefetch: mode,
            ..Default::default()
        };
        let (out, stats) =
            greedy_run_safetensors_llama_waiting_for_prefetch(&path, Some(cfg), &prompt, 6);
        assert_eq!(
            resident, out,
            "SafeTensors prefetch mode {mode:?} must be byte-identical to resident under \
             a long, multi-position prompt (batch-union path)"
        );
        if mode != PrefetchMode::Off {
            assert!(
                stats.prefetch_loads > 0,
                "SafeTensors mode {mode:?} should engage the pool and land at least one \
                 prefetch load; got {}",
                stats.prefetch_loads
            );
        }
    }
}

// NOTE on heat-neutrality (Task 9 brief, "if cheap"): already covered by
// `streaming_prefetch_wiring.rs`'s `prefetch_wired_gated_bit_identical_and_heat_free`
// test, which asserts a Lookahead run's `heat_snapshot()` equals an Off run's
// under a learning-active config. Not duplicated here.

