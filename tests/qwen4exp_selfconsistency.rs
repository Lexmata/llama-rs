//! Oracle-free self-consistency checks for the `qwen4exp` port.
//!
//! The reference oracle is HuggingFace `transformers`' `Qwen4ExpForCausalLM`;
//! the parity test that consumes it lives in `src/model/qwen4exp.rs`
//! (`hf_reference_oracle_matches_logits_and_intermediates`) because it needs
//! the crate-internal per-layer trace hooks. This file pins a property that
//! needs no oracle: production generation decodes one token at a time on a
//! persistent context, while a causal prefill of each prefix is a fresh
//! left-to-right graph. The two must be bit-identical, because every position
//! depends only on the tokens at or before it and the PLE n-gram window, GDN
//! recurrence and QSA cache are all carried by `Qwen4ExpState`. A
//! chunk-boundary regression (a per-chunk reset, a reused base position, or a
//! left-aligned PLE conv history) fails here.

mod common;

use llama_rs::{Engine, EngineConfig};

fn load(path: &str) -> Engine {
    Engine::load(EngineConfig {
        model_path: path.to_string(),
        temperature: 0.0,
        max_tokens: 1,
        max_context_len: Some(64),
        ..Default::default()
    })
    .unwrap_or_else(|e| panic!("qwen4exp fixture load failed: {e}"))
}

#[test]
fn qwen4exp_incremental_decode_is_bit_identical_to_prefix_prefill() {
    let (_dir, path) = common::write_tiny_qwen4exp_gguf();
    let path = path.to_string_lossy().into_owned();
    let engine = load(&path);

    let mut prompts: Vec<Vec<u32>> = vec![
        vec![1, 2, 3],
        vec![1, 2, 3, 4],
        vec![5, 6, 7, 8],
        vec![20, 21, 22, 23, 24, 25, 26],
    ];
    prompts.push((0..12).collect());

    let mut checked = 0usize;
    for prompt in &prompts {
        // One causal prefill per prefix, a fresh context each time.
        let mut pre: Vec<Vec<f32>> = Vec::new();
        for p in 0..prompt.len() {
            let mut ctx = engine.create_inference_context();
            let logits = engine
                .model()
                .forward(&prompt[..=p], &mut ctx)
                .expect("qwen4exp prefix forward must not fail");
            pre.push(logits.as_f32().unwrap().to_vec());
        }
        // Incremental decode: one token per call on one persistent context.
        let mut inc: Vec<Vec<f32>> = Vec::new();
        let mut ctx = engine.create_inference_context();
        for &tok in prompt {
            let logits = engine
                .model()
                .forward(&[tok], &mut ctx)
                .expect("qwen4exp incremental forward must not fail");
            inc.push(logits.as_f32().unwrap().to_vec());
        }
        for p in 0..prompt.len() {
            assert_eq!(pre[p].len(), inc[p].len(), "logit width at position {p}");
            for (i, (a, b)) in pre[p].iter().zip(inc[p].iter()).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "prompt {prompt:?} position {p} logit {i} differs between \
                     prefix-prefill ({a}) and incremental decode ({b})"
                );
            }
            checked += 1;
        }
    }
    assert!(checked > 0, "at least one position must be checked");
    eprintln!("qwen4exp incremental decode: {checked} positions bit-identical to prefix-prefill");
}
