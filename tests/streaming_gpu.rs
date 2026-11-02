//! Expert streaming on the fused DeepSeek CUDA path, on the tiny GLM-DSA
//! fixture (4 routed experts, top-2), so it runs on any CUDA box without a
//! real checkpoint. Skips without a device unless `LLAMA_RS_REQUIRE_CUDA=1`.
#![cfg(feature = "cuda")]

mod common;

use llama_rs::backend::GpuInference;
use llama_rs::backend::cuda::deepseek_gpu::DeepSeekGpuInference;
use llama_rs::model::glm::build_glm_model;
use llama_rs::model::streaming::{CacheMode, StoreStats, StreamingConfig, VramCacheStats};
use llama_rs::model::{ModelLoader, ModelSource};

const PROMPT: &[u32] = &[1, 5, 3, 9, 2, 7];
const DECODE: usize = 8;

struct Run {
    tokens: Vec<u32>,
    logits: Vec<Vec<f32>>,
    store: Option<StoreStats>,
    vram: VramCacheStats,
    /// Sum of the store's routing heat after the decode.
    heat: f32,
}

/// Greedy-decode the fixture on the fused GPU engine. `None` = no CUDA device
/// (the test skips), unless `LLAMA_RS_REQUIRE_CUDA=1`.
fn run(
    path: &std::path::Path,
    streaming: Option<StreamingConfig>,
    vram_budget: Option<u64>,
) -> Option<Run> {
    let mut loader = ModelLoader::load(path).unwrap();
    if let Some(cfg) = streaming {
        loader.set_streaming(cfg);
    }
    let store = loader.expert_store();
    let model = build_glm_model(&loader).unwrap();
    let mut engine = match DeepSeekGpuInference::from_model(model, 64, store.clone(), vram_budget) {
        Ok(e) => e,
        Err(e) => {
            if std::env::var("LLAMA_RS_REQUIRE_CUDA").ok().as_deref() == Some("1") {
                panic!("LLAMA_RS_REQUIRE_CUDA=1 but the fused engine failed: {e}");
            }
            eprintln!("skipping: no usable CUDA device ({e})");
            return None;
        }
    };
    let argmax = |l: &[f32]| {
        l.iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0 as u32
    };
    engine.prefill_tokens(&PROMPT[..PROMPT.len() - 1]).unwrap();
    let mut next = *PROMPT.last().unwrap();
    let (mut tokens, mut logits) = (Vec::new(), Vec::new());
    for _ in 0..DECODE {
        let l = engine.forward(next).unwrap();
        next = argmax(&l);
        tokens.push(next);
        logits.push(l);
    }
    Some(Run {
        tokens,
        logits,
        heat: store
            .as_ref()
            .map_or(0.0, |s| s.heat_snapshot().iter().map(|(_, h)| h).sum()),
        store: store.map(|s| s.stats()),
        vram: engine.vram_cache_stats(),
    })
}

fn streaming() -> StreamingConfig {
    StreamingConfig {
        enabled: true,
        cache: CacheMode::Lru,
        budget_bytes: Some(4 << 20),
        ..Default::default()
    }
}

fn max_rel_diff(a: &[Vec<f32>], b: &[Vec<f32>]) -> f32 {
    a.iter()
        .flatten()
        .zip(b.iter().flatten())
        .map(|(x, y)| (x - y).abs() / x.abs().max(y.abs()).max(1e-3))
        .fold(0.0, f32::max)
}

/// Streamed-GPU decoding matches resident-GPU decoding, with a roomy VRAM
/// budget and with one tight enough to evict and re-upload every layer.
#[test]
fn streamed_gpu_matches_resident_gpu() {
    let (_dir, path) = common::write_tiny_glm_dsa_gguf_full(2);
    let Some(resident) = run(&path, None, None) else {
        return;
    };
    for vram in [64 << 20, 1] {
        let streamed = run(&path, Some(streaming()), Some(vram)).unwrap();
        assert_eq!(resident.tokens, streamed.tokens, "vram budget {vram}");
        let d = max_rel_diff(&resident.logits, &streamed.logits);
        assert!(d < 1e-4, "vram budget {vram}: logits differ by {d}");
        assert!(streamed.vram.uploads > 0, "streaming never engaged");
        if vram == 1 {
            assert!(
                streamed.vram.evictions > 0,
                "the 1-byte budget never evicted: {:?}",
                streamed.vram
            );
        }
    }
}

/// `release_device_caches` (what a server calls on the old model before
/// building a replacement) gives the expert cache's LRU tier back and
/// leaves the engine working: decoding afterwards re-uploads on demand and
/// produces the same tokens.
#[test]
fn releasing_device_caches_frees_experts_and_keeps_decoding() {
    let (_dir, path) = common::write_tiny_glm_dsa_gguf_full(2);
    let Some(reference) = run(&path, Some(streaming()), Some(64 << 20)) else {
        return;
    };
    let mut loader = ModelLoader::load(&path).unwrap();
    loader.set_streaming(streaming());
    let store = loader.expert_store();
    let model = build_glm_model(&loader).unwrap();
    let mut engine = DeepSeekGpuInference::from_model(model, 64, store, Some(64 << 20)).unwrap();
    engine.prefill_tokens(&PROMPT[..PROMPT.len() - 1]).unwrap();
    assert!(engine.vram_cache_stats().resident_bytes > 0);
    GpuInference::release_device_caches(&mut engine).unwrap();
    let s = engine.vram_cache_stats();
    assert_eq!(s.resident_bytes, 0, "the LRU tier was released: {s:?}");
    let argmax = |l: &[f32]| {
        l.iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0 as u32
    };
    let mut next = *PROMPT.last().unwrap();
    let mut tokens = Vec::new();
    for _ in 0..DECODE {
        next = argmax(&engine.forward(next).unwrap());
        tokens.push(next);
    }
    assert_eq!(
        tokens, reference.tokens,
        "decoding is unchanged after the release"
    );
    let held = engine.vram_cache_stats();
    assert!(held.uploads > s.uploads, "experts were re-uploaded");
    assert_eq!(
        engine.expert_vram_budget(),
        0,
        "a released cache is held at zero (keeps only the expert in use)"
    );
    // Starting a new sequence does not re-grow a released cache.
    GpuInference::reset(&mut engine);
    assert_eq!(engine.expert_vram_budget(), 0);
    GpuInference::restore_device_caches(&mut engine).unwrap();
    assert_eq!(
        engine.expert_vram_budget(),
        64 << 20,
        "restoring brings the explicit budget back"
    );
}

/// An expert already resident in VRAM is used from VRAM without going
/// through the RAM store: the store sees exactly one access per VRAM miss.
#[test]
fn vram_resident_experts_skip_the_ram_store() {
    let (_dir, path) = common::write_tiny_glm_dsa_gguf_full(2);
    let Some(r) = run(&path, Some(streaming()), Some(64 << 20)) else {
        return;
    };
    let store = r.store.expect("streaming store");
    assert!(
        r.vram.hits > 0,
        "the decode never reused a VRAM expert: {:?}",
        r.vram
    );
    assert_eq!(
        store.hits + store.misses,
        r.vram.misses,
        "store accesses must equal VRAM misses (store {store:?}, vram {:?})",
        r.vram
    );
}

/// Routing heat still sees every routed access when experts are served from
/// VRAM (they never reach the store's `get_many`): with learning on, the
/// heat recorded equals the number of routed expert accesses, VRAM hits
/// included. Losing the VRAM-hit `record_routed` call would leave the heat at
/// the VRAM-miss count only, starving the hot-pinned tier fed from it.
#[test]
fn vram_hits_still_record_routing_heat() {
    let (_dir, path) = common::write_tiny_glm_dsa_gguf_full(2);
    let cfg = StreamingConfig {
        repin: 1, // makes the store record heat
        ..streaming()
    };
    let Some(r) = run(&path, Some(cfg), Some(64 << 20)) else {
        return;
    };
    assert!(
        r.vram.hits > 0,
        "the decode never reused a VRAM expert: {:?}",
        r.vram
    );
    assert_eq!(
        r.heat,
        (r.vram.hits + r.vram.misses) as f32,
        "heat must count VRAM hits as well as misses ({:?})",
        r.vram
    );
}

/// A pipeline shard's later sequence needs its own K/V set. If that
/// allocation fails while experts fill the VRAM cache, the engine gives the
/// cache's LRU tier back and retries instead of failing the sequence. A
/// default budget is then re-derived from free VRAM plus what the cache
/// holds; the new set now occupies memory that was free, so it comes out no
/// higher than before and the cache does not refill into that memory.
#[test]
fn a_failed_sequence_cache_allocation_evicts_experts_and_retries() {
    let (_dir, path) = common::write_tiny_glm_dsa_gguf_full(2);
    let mut loader = ModelLoader::load(&path).unwrap();
    loader.set_streaming(streaming());
    let store = loader.expert_store();
    let model = build_glm_model(&loader).unwrap();
    let mut engine = match DeepSeekGpuInference::from_model(model, 64, store, None) {
        Ok(e) => e,
        Err(e) => {
            if std::env::var("LLAMA_RS_REQUIRE_CUDA").ok().as_deref() == Some("1") {
                panic!("LLAMA_RS_REQUIRE_CUDA=1 but the fused engine failed: {e}");
            }
            eprintln!("skipping: no usable CUDA device ({e})");
            return;
        }
    };
    engine.prefill_tokens(PROMPT).unwrap();
    let before = engine.vram_cache_stats();
    assert!(
        before.resident_bytes > 0,
        "the prefill cached no experts: {before:?}"
    );
    let budget_before = engine.expert_vram_budget();

    // The first set is the engine's own caches; the second is a fresh one.
    let _first = engine.take_sequence_cache().unwrap();
    engine.fail_next_sequence_cache_alloc();
    let _second = engine
        .take_sequence_cache()
        .expect("the retry after evicting cached experts must succeed");

    let after = engine.vram_cache_stats();
    assert!(
        after.evictions > before.evictions,
        "nothing was evicted: {after:?}"
    );
    assert_eq!(
        after.resident_bytes, 0,
        "the LRU tier was given back: {after:?}"
    );
    assert!(
        engine.expert_vram_budget() <= budget_before,
        "the default budget was re-derived with the new set resident"
    );

    // The re-derivation itself, observably: start the default budget at 1
    // byte, admit another sequence, and it must be re-derived from free
    // VRAM (far above 1 byte on any real device) with the pinned sub-tier
    // restored to a quarter of it.
    engine.set_default_expert_vram_budget_for_test(1);
    let _third = engine.take_sequence_cache().unwrap();
    let rederived = engine.expert_vram_budget();
    assert!(
        rederived > 1 << 20,
        "admission did not re-derive the budget: {rederived}"
    );
    assert_eq!(
        engine.expert_vram_pin_budget(),
        rederived / 4,
        "the pinned sub-tier was restored to a quarter of the new budget"
    );
}

/// An explicit `--streaming-vram-budget` is the user's: admitting more
/// sequences never re-derives it.
#[test]
fn an_explicit_vram_budget_is_kept_across_sequence_admissions() {
    const BUDGET: u64 = 48 << 20;
    let (_dir, path) = common::write_tiny_glm_dsa_gguf_full(2);
    let mut loader = ModelLoader::load(&path).unwrap();
    loader.set_streaming(streaming());
    let store = loader.expert_store();
    let model = build_glm_model(&loader).unwrap();
    let mut engine = match DeepSeekGpuInference::from_model(model, 64, store, Some(BUDGET)) {
        Ok(e) => e,
        Err(e) => {
            if std::env::var("LLAMA_RS_REQUIRE_CUDA").ok().as_deref() == Some("1") {
                panic!("LLAMA_RS_REQUIRE_CUDA=1 but the fused engine failed: {e}");
            }
            eprintln!("skipping: no usable CUDA device ({e})");
            return;
        }
    };
    let _first = engine.take_sequence_cache().unwrap();
    let _second = engine.take_sequence_cache().unwrap();
    let _third = engine.take_sequence_cache().unwrap();
    assert_eq!(engine.expert_vram_budget(), BUDGET);
}
