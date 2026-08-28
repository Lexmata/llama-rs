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

//! Task 7 guard: the batched-prefill branch in `LlamaModel::forward` is
//! actually TAKEN for a streamed-MoE multi-token prefill, and NOT taken for
//! single-token decode or a resident (non-streamed) model.
//!
//! This lives in its own test binary so the process-global diagnostic counter
//! (`llama_rs::model::BATCHED_PREFILL_LAYER_COUNT`) is not raced by streamed
//! prefills running concurrently in the other streaming test binaries. The
//! single test below runs its phases sequentially, so counter deltas are exact.

use std::sync::atomic::Ordering;

use llama_rs::model::streaming::{CacheMode, StreamingConfig};
use llama_rs::model::{BATCHED_PREFILL_LAYER_COUNT, Model, ModelLoader};

mod common;

#[test]
#[cfg_attr(
    not(any(debug_assertions, feature = "diagnostics")),
    ignore = "diagnostic counters need debug_assertions or --features diagnostics"
)]
fn batched_prefill_branch_taken_for_streamed_moe_only() {
    let (dir, gguf_path) = common::write_tiny_moe_gguf(); // 2 layers, both streamed MoE
    let _keep = dir;

    let backend: std::sync::Arc<dyn llama_rs::backend::Backend> =
        std::sync::Arc::new(llama_rs::backend::cpu::CpuBackend::default());

    // --- Phase 1: streamed model, 3-token prefill -> batched branch fires ---
    let mut loader = ModelLoader::load(&gguf_path).unwrap();
    loader.set_streaming(StreamingConfig {
        enabled: true,
        cache: CacheMode::ViewOnly,
        ..Default::default()
    });
    let streamed = loader.build_model().unwrap();
    let mut ctx = streamed.create_context(backend.clone());

    BATCHED_PREFILL_LAYER_COUNT.store(0, Ordering::Relaxed);
    let logits = streamed.forward(&[1, 2, 3], &mut ctx).unwrap();
    let after_prefill = BATCHED_PREFILL_LAYER_COUNT.load(Ordering::Relaxed);
    assert_eq!(
        after_prefill, 2,
        "3-token streamed-MoE prefill must take the batched branch once per \
         streamed layer (2 layers)"
    );

    // --- Phase 2: single-token decode -> batched branch NOT taken ---
    let next = {
        let data = logits.as_f32().unwrap();
        data.iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .unwrap()
            .0 as u32
    };
    let _ = streamed.forward(&[next], &mut ctx).unwrap();
    let after_decode = BATCHED_PREFILL_LAYER_COUNT.load(Ordering::Relaxed);
    assert_eq!(
        after_decode, after_prefill,
        "single-token decode (hiddens.len()==1) must stay on the default path"
    );

    // --- Phase 3: resident model, 3-token prefill -> batched branch NOT taken ---
    let resident = ModelLoader::load(&gguf_path)
        .unwrap()
        .build_model()
        .unwrap();
    let mut rctx = resident.create_context(backend.clone());
    BATCHED_PREFILL_LAYER_COUNT.store(0, Ordering::Relaxed);
    let _ = resident.forward(&[1, 2, 3], &mut rctx).unwrap();
    let after_resident = BATCHED_PREFILL_LAYER_COUNT.load(Ordering::Relaxed);
    assert_eq!(
        after_resident, 0,
        "resident (non-streamed) MoE must always take the default per-token path"
    );
}
