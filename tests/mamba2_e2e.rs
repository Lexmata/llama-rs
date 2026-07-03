//! End-to-end tests for Mamba2 architecture support.
//!
//! Models (downloaded to ~/models/mamba2/, skipped if absent):
//! - whiff-mamba2-50m-bf16.gguf — small pure-Mamba2, fast iteration
//! - mamba2-2.7b-q5_k_m.gguf — state-spaces/mamba2-2.7b conversion, coherence check

use llama_rs::model::ModelLoader;

fn model_path(name: &str) -> Option<String> {
    let home = std::env::var("HOME").ok()?;
    let path = format!("{home}/models/mamba2/{name}");
    if std::path::Path::new(&path).exists() {
        Some(path)
    } else {
        eprintln!("Skipping: {path} not found");
        None
    }
}

#[test]
fn test_mamba2_2_7b_config_parsing() {
    let Some(path) = model_path("mamba2-2.7b-q5_k_m.gguf") else {
        return;
    };
    let loader = ModelLoader::load(&path).unwrap();
    let config = loader.config();

    assert_eq!(config.num_layers, 64);
    assert_eq!(config.hidden_size, 2560);
    assert_eq!(config.ssm_d_inner, 5120);
    assert_eq!(config.ssm_d_state, 128);
    assert_eq!(config.ssm_dt_rank, 80); // = n_heads for mamba2
    assert_eq!(config.ssm_conv_kernel, 4);
    assert_eq!(config.ssm_n_group.max(1), 1);

    let rc = loader.recurrent_config().expect("recurrent config");
    match rc {
        llama_rs::model::deltanet::RecurrentConfig::Mamba2(c) => {
            assert_eq!(c.n_heads, 80);
            assert_eq!(c.head_dim, 64);
            assert_eq!(c.conv_channels(), 5376);
        }
        other => panic!("expected Mamba2 recurrent config, got {other:?}"),
    }
}

/// Greedy decode must produce coherent English, not garbage. A wrong scan,
/// conv layout, or in_proj split ordering produces repetitive or non-ASCII
/// output, which this catches.
fn assert_coherent(output: &str) {
    eprintln!("generated: {output:?}");
    let words: Vec<&str> = output
        .split_whitespace()
        .filter(|w| {
            w.chars()
                .all(|c| c.is_ascii_alphanumeric() || c.is_ascii_punctuation())
        })
        .collect();
    assert!(
        words.len() >= 4,
        "expected at least 4 clean words, got: {output:?}"
    );
    let distinct: std::collections::HashSet<&&str> = words.iter().collect();
    assert!(
        distinct.len() >= 3,
        "output is degenerate/repetitive: {output:?}"
    );
}

#[test]
fn test_mamba2_50m_greedy_decode() {
    let Some(path) = model_path("whiff-mamba2-50m-bf16.gguf") else {
        return;
    };
    let engine = llama_rs::Engine::load(llama_rs::EngineConfig {
        model_path: path,
        temperature: 0.0,
        max_tokens: 24,
        ..Default::default()
    })
    .unwrap();
    let out = engine.generate("The capital of France is", 24).unwrap();
    assert_coherent(&out);
}

/// CPU and CUDA must produce identical greedy decodes. Verified token-exact
/// on RTX 4090 for both the bf16 50M and the Q5_K 2.7b at implementation time.
#[cfg(feature = "cuda")]
#[test]
fn test_mamba2_cpu_cuda_parity() {
    let Some(path) = model_path("mamba2-2.7b-q5_k_m.gguf") else {
        return;
    };
    let prompt = "The capital of France is";
    let run_decode = |use_gpu: bool| {
        llama_rs::Engine::load(llama_rs::EngineConfig {
            model_path: path.clone(),
            temperature: 0.0,
            max_tokens: 16,
            use_gpu,
            ..Default::default()
        })
        .unwrap()
        .generate(prompt, 16)
        .unwrap()
    };
    let cpu = run_decode(false);
    let gpu = run_decode(true);
    assert_eq!(cpu, gpu, "CPU and CUDA greedy decodes diverged");
}

#[test]
fn test_mamba2_2_7b_greedy_decode() {
    let Some(path) = model_path("mamba2-2.7b-q5_k_m.gguf") else {
        return;
    };
    let engine = llama_rs::Engine::load(llama_rs::EngineConfig {
        model_path: path,
        temperature: 0.0,
        max_tokens: 24,
        ..Default::default()
    })
    .unwrap();
    let out = engine.generate("The capital of France is", 24).unwrap();
    assert_coherent(&out);
    assert!(
        out.to_lowercase().contains("paris"),
        "2.7b should know Paris: {out:?}"
    );
}
