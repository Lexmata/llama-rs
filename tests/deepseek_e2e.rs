//! End-to-end tests for DeepSeek V2 (MLA + MoE) SafeTensors support.
//!
//! Model: deepseek-v2-lite-hf (SafeTensors, ~30 GB bf16) — lives on the
//! Spark host at ~/models/deepseek-v2-lite-hf; skipped when absent.

use llama_rs::model::ModelSource;

/// The decode tests each hold ~30 GB of weights; cargo's parallel test
/// threads would load both models at once and get OOM-killed on the 119 GB
/// Spark host. Heavy tests serialize on this lock (poisoning ignored — a
/// prior test's panic doesn't invalidate a fresh engine load).
static HEAVY_MODEL: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn model_dir(name: &str) -> Option<String> {
    let home = std::env::var("HOME").ok()?;
    let path = format!("{home}/models/{name}");
    if std::path::Path::new(&path).join("config.json").exists() {
        Some(path)
    } else {
        eprintln!("Skipping: {path} not found");
        None
    }
}

fn model_path() -> Option<String> {
    model_dir("deepseek-v2-lite-hf")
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
    let _guard = HEAVY_MODEL.lock().unwrap_or_else(|e| e.into_inner());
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

/// V3-architecture config parsing: Moonlight-16B-A3B is DeepseekV3ForCausalLM
/// with the full V3 routing (sigmoid + noaux_tc + correction bias +
/// norm_topk_prob + routed_scaling_factor).
#[test]
fn test_moonlight_v3_config_parsing() {
    let Some(path) = model_dir("moonlight-16b-a3b-instruct") else {
        return;
    };
    let loader =
        llama_rs::safetensors::SafeTensorsLoader::load(std::path::Path::new(&path)).unwrap();
    let config = loader.config();

    assert_eq!(config.num_layers, 27);
    assert_eq!(config.num_experts, 64);
    assert_eq!(config.num_experts_per_token, 6);
    assert_eq!(
        config.deepseek_moe.scoring_func,
        llama_rs::model::ScoringFunc::Sigmoid
    );
    assert_eq!(
        config.deepseek_moe.topk_method,
        llama_rs::model::TopkMethod::NoauxTc
    );
    assert!(config.deepseek_moe.norm_topk_prob);
    assert!((config.deepseek_moe.routed_scaling_factor - 2.446).abs() < 1e-3);
    // The noaux_tc bias tensor must be reachable through the name mapper.
    assert!(loader.try_load_tensor("blk.1.ffn_expert_bias").is_some());
}

/// V3 routing verification gate: coherent chat-templated greedy answer with
/// a clean stop on <|im_end|> (via generation_config eos override). Also
/// exercises the tiktoken tokenizer end-to-end.
#[test]
fn test_moonlight_v3_greedy_decode() {
    let _guard = HEAVY_MODEL.lock().unwrap_or_else(|e| e.into_inner());
    let Some(path) = model_dir("moonlight-16b-a3b-instruct") else {
        return;
    };
    let engine = llama_rs::Engine::load(llama_rs::EngineConfig {
        model_path: path,
        temperature: 0.0,
        max_tokens: 32,
        max_context_len: Some(256),
        ..Default::default()
    })
    .unwrap();
    let out = engine
        .generate("What is the capital of France? Answer in one sentence.", 32)
        .unwrap();
    eprintln!("generated: {out:?}");
    assert!(
        out.to_lowercase().contains("paris"),
        "Moonlight should answer Paris: {out:?}"
    );
}

/// Kimi wrapper-path config parsing: Kimi-VL-A3B shares K2.5's exact wrapper
/// shape (outer model_type + text_config + language_model.-prefixed tensors),
/// small enough to actually run. Full K2.5 (1 T) can only be config-tested.
#[test]
fn test_kimi_vl_wrapper_config_parsing() {
    let Some(path) = model_dir("kimi-vl-a3b-instruct") else {
        return;
    };
    let loader =
        llama_rs::safetensors::SafeTensorsLoader::load(std::path::Path::new(&path)).unwrap();
    let config = loader.config();

    assert_eq!(config.num_layers, 27);
    assert_eq!(config.mla.kv_lora_rank, 512);
    assert_eq!(
        config.deepseek_moe.topk_method,
        llama_rs::model::TopkMethod::NoauxTc
    );
    // Wrapped tensor names must resolve through the language_model. prefix.
    assert!(
        loader
            .try_load_tensor("blk.0.attn_kv_a_norm.weight")
            .is_some()
    );
    assert!(loader.try_load_tensor("blk.1.ffn_expert_bias").is_some());
}

/// Kimi wrapper E2E gate: coherent greedy answer from the wrapped text
/// backbone (vision tower present in the checkpoint but untouched).
#[test]
fn test_kimi_vl_greedy_decode() {
    let _guard = HEAVY_MODEL.lock().unwrap_or_else(|e| e.into_inner());
    let Some(path) = model_dir("kimi-vl-a3b-instruct") else {
        return;
    };
    let engine = llama_rs::Engine::load(llama_rs::EngineConfig {
        model_path: path,
        temperature: 0.0,
        max_tokens: 32,
        max_context_len: Some(256),
        ..Default::default()
    })
    .unwrap();
    let out = engine
        .generate("What is the capital of France? Answer in one sentence.", 32)
        .unwrap();
    eprintln!("generated: {out:?}");
    assert!(
        out.to_lowercase().contains("paris"),
        "Kimi-VL should answer Paris: {out:?}"
    );
}
