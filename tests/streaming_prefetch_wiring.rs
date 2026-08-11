#![cfg(any(debug_assertions, feature = "diagnostics"))]
//! Gated to match the diagnostic counters this file asserts on, which live
//! behind `cfg(any(test, debug_assertions, feature = "diagnostics"))` in the
//! library. An integration test compiles the lib WITHOUT `cfg(test)`, so in a
//! default `--release` build the symbols do not exist and this file would fail
//! to compile at all (it used to break `cargo build --release --tests`).
//!
//! The `diagnostics` feature is how this coverage stays available in release:
//! `cargo test --release --features diagnostics --test ...` compiles the
//! counters in and runs these assertions for real, so a release CI job need not
//! settle for "0 tests".

//! Task 8 guard: the background-prefetch hooks in `LlamaModel::forward` are
//! actually wired into the forward loop, are gated on the streamed store's
//! prefetch mode, and never perturb correctness.
//!
//! Proven three ways, all inside ONE test (so the process-global diagnostic
//! counter `PREFETCH_INVOCATION_COUNT` is not raced by other streaming test
//! binaries — or by a second test in this binary — running concurrently):
//!   1. Invocation counting: `Off` issues ZERO prefetch submissions (no pool
//!      exists), `Deferred` issues some (the batched-prefill demand-prefetch
//!      seam), and `Lookahead` issues STRICTLY MORE (deferred seam PLUS the
//!      cross-layer router-lookahead speculative prefetch).
//!   2. Bit-identity: greedy output under every prefetch mode is byte-for-byte
//!      identical to the resident (non-streamed) reference — prefetch only
//!      moves fetches earlier; the demand `get_many` remains the correctness
//!      path.
//!   3. Heat-unchanged: with learning active, a `Lookahead` run's heat snapshot
//!      equals an `Off` run's — speculative loads are heat-free, so warming the
//!      cache ahead of demand must not bump routing heat.
//!
//! (The full cross-mode `prefetch_hits > 0` / `prefetch_loads > 0` stats oracle
//! is deferred to Task 9; this task proves the wiring, not the pool's landing.)
//!
//! Requires a DEBUG-profile test run: `PREFETCH_INVOCATION_COUNT` is only
//! incremented under `cfg(any(test, debug_assertions))`, and an integration
//! test compiles the lib WITHOUT `cfg(test)` — so under `cargo test --release`
//! the counter stays 0 and the invocation-counting assertions fail. Same
//! constraint as Task 7's `BATCHED_PREFILL_LAYER_COUNT`. Run with plain
//! `cargo test --test streaming_prefetch_wiring`.

use std::sync::atomic::Ordering;

use llama_rs::model::streaming::{CacheMode, PrefetchMode, StreamingConfig};
use llama_rs::model::{Model, ModelLoader, ModelSource, PREFETCH_INVOCATION_COUNT};

mod common;

fn lru_cfg(prefetch: PrefetchMode) -> StreamingConfig {
    StreamingConfig {
        enabled: true,
        cache: CacheMode::Lru,
        // Pathologically tiny-but-valid budget (floor) — forces eviction every
        // layer, so demand `get_many` really re-fetches and prefetch has work
        // to overlap. Same budget the bit-identity oracle uses.
        budget_bytes: Some(common::floor_budget()),
        prefetch,
        ..Default::default()
    }
}

/// A learning-active variant: a non-zero `pin_budget` flips the store's
/// `learning_active` flag on, so demand `get_many` accesses accumulate routing
/// heat. Used to prove speculative (lookahead) loads do NOT add heat.
fn lru_cfg_learning(prefetch: PrefetchMode) -> StreamingConfig {
    StreamingConfig {
        pin_budget: Some(1 << 30),
        ..lru_cfg(prefetch)
    }
}

#[test]
#[cfg_attr(
    not(any(debug_assertions, feature = "diagnostics")),
    ignore = "diagnostic counters need debug_assertions or --features diagnostics"
)]
fn prefetch_wired_gated_bit_identical_and_heat_free() {
    let (dir, gguf_path) = common::write_tiny_moe_gguf(); // 2 layers, both streamed MoE
    let _keep = dir;

    let backend: std::sync::Arc<dyn llama_rs::backend::Backend> =
        std::sync::Arc::new(llama_rs::backend::cpu::CpuBackend::default());

    // Resident (no streaming) reference bytes.
    let resident_bytes = {
        let model = ModelLoader::load(&gguf_path)
            .unwrap()
            .build_model()
            .unwrap();
        common::greedy_tokens_bytes_from_model(&model, &[1, 2, 3], 6)
    };

    // Build a streamed model with the given prefetch mode, then:
    //   - full greedy decode -> bytes (bit-identity check), and
    //   - a fresh model + a single controlled 3-token prefill under a reset
    //     counter -> invocation count.
    let run = |prefetch: PrefetchMode| -> (usize, Vec<u8>) {
        let bytes = {
            let mut loader = ModelLoader::load(&gguf_path).unwrap();
            loader.set_streaming(lru_cfg(prefetch));
            let model = loader.build_model().unwrap();
            common::greedy_tokens_bytes_from_model(&model, &[1, 2, 3], 6)
        };

        let mut loader = ModelLoader::load(&gguf_path).unwrap();
        loader.set_streaming(lru_cfg(prefetch));
        let model = loader.build_model().unwrap();
        let mut ctx = model.create_context(backend.clone());
        PREFETCH_INVOCATION_COUNT.store(0, Ordering::Relaxed);
        let _ = model.forward(&[1, 2, 3], &mut ctx).unwrap();
        let invocations = PREFETCH_INVOCATION_COUNT.load(Ordering::Relaxed);
        (invocations, bytes)
    };

    let (off_n, off_bytes) = run(PrefetchMode::Off);
    let (deferred_n, deferred_bytes) = run(PrefetchMode::Deferred);
    let (lookahead_n, lookahead_bytes) = run(PrefetchMode::Lookahead);

    // --- 1. Invocation gating ---
    assert_eq!(
        off_n, 0,
        "Off has no prefetch pool: the forward loop must issue zero prefetch \
         submissions"
    );
    assert!(
        deferred_n > 0,
        "Deferred must issue the batched-prefill demand-prefetch (got {deferred_n})"
    );
    assert!(
        lookahead_n > deferred_n,
        "Lookahead must issue additionally (deferred seam + cross-layer \
         lookahead): lookahead={lookahead_n} must exceed deferred={deferred_n}"
    );

    // --- 2. Bit-identity (prefetch never changes output) ---
    assert_eq!(
        off_bytes, resident_bytes,
        "streamed Off must be byte-identical to resident"
    );
    assert_eq!(
        deferred_bytes, resident_bytes,
        "Deferred prefetch must be byte-identical to resident"
    );
    assert_eq!(
        lookahead_bytes, resident_bytes,
        "Lookahead prefetch must be byte-identical to resident"
    );

    // --- 3. Heat-unchanged (speculative loads are heat-free) ---
    let heat_for = |prefetch: PrefetchMode| -> Vec<((usize, usize), f32)> {
        let mut loader = ModelLoader::load(&gguf_path).unwrap();
        loader.set_streaming(lru_cfg_learning(prefetch));
        let store = loader.expert_store().expect("streamed store");
        let model = loader.build_model().unwrap();
        let _ = common::greedy_tokens_bytes_from_model(&model, &[1, 2, 3], 6);
        store.heat_snapshot()
    };
    assert_eq!(
        heat_for(PrefetchMode::Lookahead),
        heat_for(PrefetchMode::Off),
        "a Lookahead run's heat snapshot must equal a no-prefetch run's — \
         speculative loads must never bump routing heat"
    );
}
