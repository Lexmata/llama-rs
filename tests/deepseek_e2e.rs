//! End-to-end tests for DeepSeek V2 (MLA + MoE) SafeTensors support.
//!
//! Model: deepseek-v2-lite-hf (SafeTensors, ~30 GB bf16) — lives on the
//! Spark host at ~/models/deepseek-v2-lite-hf; skipped when absent.

use llama_rs::model::ModelSource;

fn model_path() -> Option<String> {
    let home = std::env::var("HOME").ok()?;
    let path = format!("{home}/models/deepseek-v2-lite-hf");
    if std::path::Path::new(&path).join("config.json").exists() {
        Some(path)
    } else {
        eprintln!("Skipping: {path} not found");
        None
    }
}

#[test]
fn test_deepseek_v2_lite_config_parsing() {
    let Some(path) = model_path() else {
        return;
    };
    let loader =
        llama_rs::safetensors::SafeTensorsLoader::load(std::path::Path::new(&path)).unwrap();
    let config = loader.config();

    assert_eq!(config.hidden_size, 2048);
    assert_eq!(config.num_layers, 27);
    assert_eq!(config.num_heads, 16);
    assert_eq!(config.mla.kv_lora_rank, 512);
    assert_eq!(config.mla.qk_nope_head_dim, 128);
    assert_eq!(config.mla.qk_rope_head_dim, 64);
    assert_eq!(config.mla.v_head_dim, 128);
    assert_eq!(config.mla.q_lora_rank, None);
    assert_eq!(config.num_experts, 64);
    assert_eq!(config.num_experts_per_token, 6);
    assert_eq!(config.deepseek_moe.n_shared_experts, 2);
    assert_eq!(config.deepseek_moe.first_k_dense_replace, 1);
}

/// The spec's phase-1 verification gate: coherent greedy completion.
/// Requires ~35 GB free RAM (bf16 weights kept native).
#[test]
fn test_deepseek_v2_lite_greedy_decode() {
    let Some(path) = model_path() else {
        return;
    };
    let engine = llama_rs::Engine::load(llama_rs::EngineConfig {
        model_path: path,
        temperature: 0.0,
        max_tokens: 16,
        max_context_len: Some(512),
        ..Default::default()
    })
    .unwrap();
    let out = engine.generate("The capital of France is", 16).unwrap();
    eprintln!("generated: {out:?}");
    assert!(
        out.to_lowercase().contains("paris"),
        "V2-Lite should complete with Paris: {out:?}"
    );
}
