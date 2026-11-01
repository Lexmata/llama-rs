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

/// GPU logits for the prompt, step by step (one token at a time).
fn gpu_logits(path: &std::path::Path) -> Option<(Vec<Vec<f32>>, GpuOnlyInference)> {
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
    let logits = PROMPT.iter().map(|&t| gpu.forward(t).unwrap()).collect();
    Some((logits, gpu))
}

/// The cached-expert GPU forward matches the CPU forward on every prompt
/// position (argmax identical, logits within GPU-vs-CPU float noise), and
/// the cache really serves repeat experts from VRAM.
#[test]
fn moe_gpu_matches_cpu_and_reuses_vram_experts() {
    let (_dir, path) = common::write_tiny_moe_gguf();
    let Some((gpu, engine)) = gpu_logits(&path) else {
        return;
    };
    let model = load_llama_model(&path).unwrap();
    let backend: std::sync::Arc<dyn llama_rs::backend::Backend> =
        std::sync::Arc::new(llama_rs::backend::cpu::CpuBackend::default());
    let mut ctx = model.create_context(backend);
    for (i, (&tok, g)) in PROMPT.iter().zip(&gpu).enumerate() {
        let c = model.forward(&[tok], &mut ctx).unwrap();
        let c = c.as_f32().unwrap();
        assert_eq!(argmax(c), argmax(g), "position {i}");
        let worst = c
            .iter()
            .zip(g)
            .map(|(a, b)| (a - b).abs() / a.abs().max(b.abs()).max(1e-2))
            .fold(0.0f32, f32::max);
        assert!(
            worst < 1e-3,
            "position {i}: GPU vs CPU logits differ by {worst}"
        );
    }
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
