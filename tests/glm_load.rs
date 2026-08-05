//! End-to-end test: GLM-5.2 loads through the full public `Engine::load`
//! path (not just the internal `build_deepseek_model`/`build_glm_model`
//! builder) and greedy-decodes deterministically, on a tiny synthetic
//! SafeTensors GLM fixture. DSA is off in this milestone (short context).
//!
//! The fixture itself is built by the shared
//! `common::write_tiny_glm_safetensors` helper (the same builder
//! `src/model/glm.rs`'s own `#[cfg(test)]` fixture mirrors, kept as a
//! separate lib-side copy since `tests/` is a distinct crate the lib's
//! `#[cfg(test)]` code cannot reach). This module only adds the minimal
//! synthetic `tokenizer.json` so the model can be reached via
//! `Engine::load` (which requires a tokenizer for the SafeTensors path).

mod common;

/// `common::write_tiny_glm_safetensors` plus a minimal `tokenizer.json`, so
/// the model is reachable through the public `Engine::load` SafeTensors
/// path.
fn build_tiny_glm_dir() -> (tempfile::TempDir, std::path::PathBuf) {
    // Large top_k relative to this fixture's short prompts keeps DSA
    // dense-equivalent here; sparsity itself is exercised by `glm_dsa.rs`.
    let (dir, dir_path) = common::write_tiny_glm_safetensors(64);

    // Minimal HF "fast" tokenizer: 12 single-character vocab entries (0..12)
    // matching the fixture's VOCAB=12 embedding/lm_head row count exactly,
    // so every token id produced by encoding stays in range. Ids 1/2 double
    // as the tokenizer's default bos/eos (unwrap_or(1)/unwrap_or(2)).
    let tokenizer_json = serde_json::json!({
        "version": "1.0",
        "model": {
            "type": "BPE",
            "vocab": {
                "<unk>": 0,
                "<s>": 1,
                "</s>": 2,
                "h": 3,
                "e": 4,
                "l": 5,
                "o": 6,
                "w": 7,
                "r": 8,
                "d": 9,
                " ": 10,
                "!": 11
            },
            "merges": []
        }
    });
    std::fs::write(
        dir_path.join("tokenizer.json"),
        serde_json::to_string_pretty(&tokenizer_json).unwrap(),
    )
    .unwrap();

    (dir, dir_path)
}

#[test]
fn glm_tiny_engine_load_greedy_is_deterministic() {
    let (_dir, path) = build_tiny_glm_dir();
    let engine = llama_rs::Engine::load(llama_rs::EngineConfig {
        model_path: path.to_string_lossy().into_owned(),
        temperature: 0.0,
        max_tokens: 8,
        use_gpu: false,
        ..Default::default()
    })
    .expect("GLM tiny model must load via Engine::load");

    let a = engine.generate("hello", 8).unwrap();
    let b = engine.generate("hello", 8).unwrap();
    eprintln!("generated: {a:?}");
    assert!(!a.is_empty(), "GLM decode produced no output");
    assert_eq!(a, b, "greedy GLM decode must be deterministic run-to-run");
}
