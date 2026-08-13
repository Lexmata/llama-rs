//! Forward-pass sanity checks against a real Qwen2.5-0.5B Q4_K_M GGUF.
//!
//! ## Provenance of the pinned constants
//!
//! The embedding min/max/mean constants below were recorded before the
//! v0.2.0 clean room policy (`.claude/CLAUDE.md`), when this file compared
//! against an external engine. They are retained as PINNED REGRESSION
//! VALUES, not as an external oracle: they detect a change in our own
//! dequantization and embedding lookup, and nothing here is derived from
//! another engine's source. Do not add new constants sourced that way; if
//! these ever need re-deriving, re-derive them from our own dequantizer.
//!
//! ## What each test actually asserts
//!
//! Only `test_embedding_lookup` checks specific numbers. The other two are
//! structural: layer 0 produces finite, non-extreme values, and a full
//! forward produces finite logits with a plausible top-10. That is weaker
//! than a numerical reference comparison, and is stated here rather than
//! implied.
//!
//! ## Running
//!
//! Requires a local model; set `MODEL_PATH` to a Qwen2.5-0.5B-Instruct
//! Q4_K_M GGUF (same env var as `dx12_integration.rs`). Without it the
//! tests skip — they cannot assert anything without weights, so a green run
//! on a machine with no model is NOT evidence the forward pass is correct.

use llama_rs::{
    backend::cpu::CpuBackend,
    model::load_llama_model,
    tensor::{DType, Tensor},
};

/// Resolves the test model from `MODEL_PATH`, falling back to the
/// conventional local checkout location. Returns `None` (test skips) when
/// neither exists.
fn model_path() -> Option<String> {
    let candidates = std::env::var("MODEL_PATH").into_iter().chain(
        std::env::var("HOME")
            .ok()
            .map(|home| format!("{home}/Models/qwen2.5-0.5b-instruct-q4_k_m.gguf")),
    );
    for path in candidates {
        if std::path::Path::new(&path).exists() {
            return Some(path);
        }
    }
    eprintln!(
        "Skipping: no test model. Set MODEL_PATH to a Qwen2.5-0.5B-Instruct \
         Q4_K_M GGUF, or place one at ~/Models/qwen2.5-0.5b-instruct-q4_k_m.gguf"
    );
    None
}

fn stats(data: &[f32]) -> (f32, f32, f32) {
    let min = data.iter().cloned().fold(f32::INFINITY, f32::min);
    let max = data.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mean = data.iter().sum::<f32>() / data.len() as f32;
    (min, max, mean)
}

#[test]
fn test_embedding_lookup() {
    let Some(model_path) = model_path() else {
        return;
    };

    let backend = CpuBackend::new();
    let model = load_llama_model(&model_path).expect("Failed to load model");

    // Test token 28 ('=')
    let embedding = model
        .embed_tokens(&[28], &backend)
        .expect("Failed to get embedding");

    let embedding = embedding
        .reshape(vec![model.config().hidden_size])
        .expect("Failed to reshape");

    let data = embedding.as_f32().expect("Failed to get f32 data");
    let (min, max, mean) = stats(data);

    // Pinned pre-v0.2.0 regression values for the '=' embedding row:
    // min=-0.0476, max=0.0532, mean=-0.0003. See the provenance note in the
    // module doc — these detect a change in our own dequantization.
    assert!(
        (min - (-0.0476)).abs() < 0.001,
        "Embedding min mismatch: {} vs -0.0476",
        min
    );
    assert!(
        (max - 0.0532).abs() < 0.001,
        "Embedding max mismatch: {} vs 0.0532",
        max
    );
    assert!(
        mean.abs() < 0.01,
        "Embedding mean should be near zero: {}",
        mean
    );
}

#[test]
fn test_layer0_forward() {
    let Some(model_path) = model_path() else {
        return;
    };

    let backend = CpuBackend::new();
    let model = load_llama_model(&model_path).expect("Failed to load model");

    let hidden_size = model.config().hidden_size;
    let num_kv_heads = model.config().num_kv_heads;
    let head_dim = model.config().head_dim;
    let max_seq_len = 512;
    let freq_base = model.config().rope_config.freq_base;
    let freq_scale = model.config().rope_config.freq_scale;

    // Get embedding for token 28 ('=')
    let embedding = model
        .embed_tokens(&[28], &backend)
        .expect("Failed to get embedding");
    let embedding = embedding
        .reshape(vec![hidden_size])
        .expect("Failed to reshape");

    // Initialize KV cache
    let mut k_cache = Tensor::zeros(vec![num_kv_heads, max_seq_len, head_dim], DType::F32);
    let mut v_cache = Tensor::zeros(vec![num_kv_heads, max_seq_len, head_dim], DType::F32);

    // Forward through layer 0
    let layer = &model.layers()[0];
    let hidden = layer
        .forward(
            &embedding,
            &mut k_cache,
            &mut v_cache,
            0,
            freq_base,
            freq_scale,
            &backend,
            None,
            None,
            false,
        )
        .expect("Failed to forward through layer 0");

    let data = hidden.as_f32().expect("Failed to get f32 data");
    let (min, max, _mean) = stats(data);

    // Structural check only: this pins that layer 0 stays finite and within
    // a sane magnitude, which catches a blown-up dequantization or a NaN
    // leak. It is NOT a numerical comparison against a reference — there is
    // no reference here, and claiming otherwise would overstate it.
    assert!(
        data.iter().all(|v| v.is_finite()),
        "Layer 0 output must be finite"
    );
    assert!(
        min > -100.0 && max < 100.0,
        "Layer 0 output has extreme values: min={}, max={}",
        min,
        max
    );
}

#[test]
fn test_full_forward_produces_valid_logits() {
    let Some(model_path) = model_path() else {
        return;
    };

    let backend = CpuBackend::new();
    let model = load_llama_model(&model_path).expect("Failed to load model");

    let hidden_size = model.config().hidden_size;
    let num_kv_heads = model.config().num_kv_heads;
    let head_dim = model.config().head_dim;
    let max_seq_len = 512;
    let freq_base = model.config().rope_config.freq_base;
    let freq_scale = model.config().rope_config.freq_scale;
    let num_layers = model.config().num_layers;

    // Get embedding for token 28 ('=')
    let embedding = model
        .embed_tokens(&[28], &backend)
        .expect("Failed to get embedding");
    let mut hidden = embedding
        .reshape(vec![hidden_size])
        .expect("Failed to reshape");

    // Initialize KV caches
    let mut k_caches: Vec<_> = (0..num_layers)
        .map(|_| Tensor::zeros(vec![num_kv_heads, max_seq_len, head_dim], DType::F32))
        .collect();
    let mut v_caches: Vec<_> = (0..num_layers)
        .map(|_| Tensor::zeros(vec![num_kv_heads, max_seq_len, head_dim], DType::F32))
        .collect();

    // Forward through all layers
    for (layer_idx, layer) in model.layers().iter().enumerate() {
        hidden = layer
            .forward(
                &hidden,
                &mut k_caches[layer_idx],
                &mut v_caches[layer_idx],
                0,
                freq_base,
                freq_scale,
                &backend,
                None,
                None,
                false,
            )
            .unwrap_or_else(|e| panic!("Failed to forward through layer {layer_idx}: {e:?}"));
    }

    // Final norm
    let mut normed = Tensor::zeros(vec![hidden_size], DType::F32);
    model
        .norm()
        .forward(&hidden, &mut normed, &backend)
        .expect("Failed to apply final norm");

    // Output projection
    let mut logits = Tensor::zeros(vec![model.config().vocab_size], DType::F32);
    model
        .output()
        .forward(&normed, &mut logits, &backend)
        .expect("Failed to compute logits");

    let logits_data = logits.as_f32().expect("Failed to get logits");

    // Verify logits are valid (no NaN or Inf)
    for (i, &logit) in logits_data.iter().enumerate() {
        assert!(logit.is_finite(), "Logit {} is not finite: {}", i, logit);
    }

    // For single token '=', token '2' (id 17) should be among top predictions
    let mut indexed: Vec<(usize, f32)> = logits_data.iter().cloned().enumerate().collect();
    indexed.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

    let top_10: Vec<usize> = indexed.iter().take(10).map(|(i, _)| *i).collect();
    let token_2_rank = indexed
        .iter()
        .position(|(i, _)| *i == 17)
        .expect("Token 17 not found");

    // Token '2' (17) should be in top 5 after single '='
    assert!(
        token_2_rank < 5,
        "Token '2' (17) should be in top 5, but ranked {}",
        token_2_rank
    );

    eprintln!(
        "Top 10 token IDs: {:?}, Token 17 ('2') rank: {}",
        top_10, token_2_rank
    );
}
