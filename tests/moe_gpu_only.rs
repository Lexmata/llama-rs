//! The general CUDA engine (`GpuOnlyInference`) on a tiny Qwen3-MoE
//! fixture: routed experts live in host RAM and are kept in a VRAM cache
//! between tokens. Skips without a device unless `LLAMA_RS_REQUIRE_CUDA=1`.
#![cfg(feature = "cuda")]

mod common;

use llama_rs::backend::GpuInference;
use llama_rs::backend::cuda::gpu_only::GpuOnlyInference;
use llama_rs::model::{Model, load_llama_model};

const PROMPT: &[u32] = &[1, 5, 3, 9, 2, 7];

fn argmax(l: &[f32]) -> u32 {
    l.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0 as u32
}

/// GPU logits for the prompt, step by step (one token at a time), with the
/// expert VRAM budget optionally overridden.
fn gpu_logits(
    path: &std::path::Path,
    budget: Option<u64>,
) -> Option<(Vec<Vec<f32>>, GpuOnlyInference)> {
    let model = load_llama_model(path).unwrap();
    let mut gpu = match GpuOnlyInference::from_model(model, 64) {
        Ok(g) => g,
        Err(e) => {
            if std::env::var("LLAMA_RS_REQUIRE_CUDA").ok().as_deref() == Some("1") {
                panic!("LLAMA_RS_REQUIRE_CUDA=1 but the CUDA engine failed: {e}");
            }
            eprintln!("skipping: no usable CUDA device ({e})");
            return None;
        }
    };
    if let Some(b) = budget {
        gpu.set_expert_vram_budget(b);
    }
    let logits = PROMPT.iter().map(|&t| gpu.forward(t).unwrap()).collect();
    Some((logits, gpu))
}

fn cpu_logits(path: &std::path::Path) -> Vec<Vec<f32>> {
    let model = load_llama_model(path).unwrap();
    let backend: std::sync::Arc<dyn llama_rs::backend::Backend> =
        std::sync::Arc::new(llama_rs::backend::cpu::CpuBackend::default());
    let mut ctx = model.create_context(backend);
    PROMPT
        .iter()
        .map(|&t| {
            model
                .forward(&[t], &mut ctx)
                .unwrap()
                .as_f32()
                .unwrap()
                .to_vec()
        })
        .collect()
}

fn assert_matches_cpu(cpu: &[Vec<f32>], gpu: &[Vec<f32>], what: &str) {
    for (i, (c, g)) in cpu.iter().zip(gpu).enumerate() {
        assert_eq!(argmax(c), argmax(g), "{what}: position {i}");
        let worst = c
            .iter()
            .zip(g)
            .map(|(a, b)| (a - b).abs() / a.abs().max(b.abs()).max(1e-2))
            .fold(0.0f32, f32::max);
        assert!(
            worst < 1e-3,
            "{what}: position {i}: GPU vs CPU logits differ by {worst}"
        );
    }
}

/// The cached-expert GPU forward matches the CPU forward on every prompt
/// position (argmax identical, logits within GPU-vs-CPU float noise), and
/// the cache really serves repeat experts from VRAM.
#[test]
fn moe_gpu_matches_cpu_and_reuses_vram_experts() {
    let (_dir, path) = common::write_tiny_moe_gguf();
    let Some((gpu, engine)) = gpu_logits(&path, None) else {
        return;
    };
    assert_matches_cpu(&cpu_logits(&path), &gpu, "default budget");
    let s = engine
        .vram_cache_stats()
        .expect("an MoE model reports cache stats");
    assert!(
        s.hits > 0,
        "no routed expert was ever reused from VRAM: {s:?}"
    );
    assert_eq!(
        s.misses, s.uploads,
        "every miss uploads exactly once: {s:?}"
    );
}

/// `release_device_caches` empties the routed-expert cache's LRU tier and
/// holds its budget at zero — a new sequence does not re-grow it — while the
/// engine keeps producing the same logits (experts upload on demand);
/// `restore_device_caches` re-derives the default budget from free VRAM.
#[test]
fn moe_gpu_release_device_caches_keeps_results() {
    let (_dir, path) = common::write_tiny_moe_gguf();
    let Some((before, mut engine)) = gpu_logits(&path, None) else {
        return;
    };
    assert!(engine.vram_cache_stats().unwrap().resident_bytes > 0);
    engine.release_device_caches().unwrap();
    assert_eq!(engine.vram_cache_stats().unwrap().resident_bytes, 0);
    engine.reset();
    assert_eq!(engine.expert_vram_budget(), 0, "the release is held");
    let after: Vec<Vec<f32>> = PROMPT.iter().map(|&t| engine.forward(t).unwrap()).collect();
    assert_eq!(after, before, "same logits after releasing the cache");
    engine.restore_device_caches().unwrap();
    assert!(
        engine.expert_vram_budget() > 0,
        "restoring re-derived the default budget"
    );
}

/// An explicit budget passed at construction (`--streaming-vram-budget`,
/// via `Engine::load`) is the cache's budget and survives new sequences,
/// which re-derive only a default budget.
#[test]
fn moe_gpu_explicit_budget_is_wired_and_kept() {
    const BUDGET: u64 = 40 << 20;
    let (_dir, path) = common::write_tiny_moe_gguf();
    let model = load_llama_model(&path).unwrap();
    let mut gpu =
        match GpuOnlyInference::from_model_with_expert_vram_budget(model, 64, Some(BUDGET)) {
            Ok(g) => g,
            Err(e) => {
                if std::env::var("LLAMA_RS_REQUIRE_CUDA").ok().as_deref() == Some("1") {
                    panic!("LLAMA_RS_REQUIRE_CUDA=1 but the CUDA engine failed: {e}");
                }
                eprintln!("skipping: no usable CUDA device ({e})");
                return;
            }
        };
    assert_eq!(gpu.expert_vram_budget(), BUDGET);
    for &t in PROMPT {
        gpu.forward(t).unwrap();
    }
    gpu.reset();
    assert_eq!(gpu.expert_vram_budget(), BUDGET, "a new sequence kept it");
    gpu.release_device_caches().unwrap();
    gpu.restore_device_caches().unwrap();
    assert_eq!(gpu.expert_vram_budget(), BUDGET, "restore brought it back");
}

/// With a budget too small to keep anything, every upload evicts the
/// previous expert (freeing its device copy) and the output is unchanged:
/// a freed expert is never used.
#[test]
fn moe_gpu_matches_cpu_under_eviction_every_upload() {
    let (_dir, path) = common::write_tiny_moe_gguf();
    let Some((gpu, engine)) = gpu_logits(&path, Some(1)) else {
        return;
    };
    assert_matches_cpu(&cpu_logits(&path), &gpu, "budget 1");
    let s = engine
        .vram_cache_stats()
        .expect("an MoE model reports cache stats");
    assert!(
        s.evictions > 0 && s.frees > 0,
        "the tiny budget never evicted: {s:?}"
    );
}

/// `Engine::load` hands `StreamingConfig::vram_budget`
/// (`--streaming-vram-budget`) to the general CUDA engine even with
/// streaming off: a 1-byte budget evicts on every upload, the default
/// budget keeps this tiny model's experts.
#[test]
fn engine_load_wires_the_vram_budget_into_the_general_cuda_engine() {
    let (_dir, path) = common::write_tiny_moe_gguf();
    let stats = |vram_budget: Option<u64>| {
        let engine = llama_rs::Engine::load(llama_rs::EngineConfig {
            model_path: path.to_string_lossy().into_owned(),
            temperature: 0.0,
            max_tokens: 4,
            max_context_len: Some(64),
            use_gpu: true,
            streaming: Some(llama_rs::model::streaming::StreamingConfig {
                vram_budget,
                ..Default::default()
            }),
            ..Default::default()
        })
        .unwrap();
        let mut left = 4;
        engine
            .generate_ids(
                PROMPT,
                llama_rs::engine::SamplingParams {
                    temperature: 0.0,
                    ..Default::default()
                },
                |_| {
                    left -= 1;
                    left > 0
                },
            )
            .unwrap();
        engine.vram_cache_stats()
    };
    let Some(tight) = stats(Some(1)) else {
        if std::env::var("LLAMA_RS_REQUIRE_CUDA").ok().as_deref() == Some("1") {
            panic!("LLAMA_RS_REQUIRE_CUDA=1 but the engine did not run on CUDA");
        }
        eprintln!("skipping: the engine did not run on CUDA");
        return;
    };
    assert!(
        tight.uploads > 0 && tight.evictions > 0,
        "a 1-byte budget must evict: {tight:?}"
    );
    let roomy = stats(None).expect("ran on CUDA above");
    assert_eq!(
        roomy.evictions, 0,
        "the default budget kept them: {roomy:?}"
    );
}
