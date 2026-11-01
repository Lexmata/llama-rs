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
/// the engine keeps producing the same logits (experts re-upload on demand).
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
    let after: Vec<Vec<f32>> = PROMPT.iter().map(|&t| engine.forward(t).unwrap()).collect();
    assert_eq!(after, before, "same logits after releasing the cache");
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
