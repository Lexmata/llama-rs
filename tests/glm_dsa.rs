//! Tests wiring DSA (DeepSeek Sparse Attention) sparse selection into the
//! GLM-5.2 forward path, on the tiny synthetic GLM SafeTensors fixture.
//!
//! Two properties are pinned:
//! - Below `top_k` (selection covers every cached position), DSA-on must be
//!   bit-identical to DSA-off (dense) — the whole point of the
//!   `select_topk` dense-equivalence fast path. Exercised through the full
//!   public `Engine::load` path (proving the `--dsa`/`--dsa-topk` ->
//!   `EngineConfig` -> `DeepSeekModel::set_dsa_top_k` plumbing works
//!   end-to-end).
//! - Above `top_k` (a genuinely small top_k against a longer prompt),
//!   DSA-on must diverge from dense — proof the sparse selection is
//!   actually engaged, not silently bypassed. Checked directly against the
//!   model's own logits (not decoded greedy text): this tiny fixture's
//!   small-magnitude weights plus the deterministic dominant-lm_head-column
//!   trick (needed for greedy-decode determinism elsewhere) make the
//!   argmax token itself insensitive to the small numeric shift DSA
//!   produces at this scale, even though the underlying logits genuinely
//!   differ — so the direct numeric comparison is the sound assertion here.

mod common;

fn build_tiny_glm_dir(index_topk: usize) -> (tempfile::TempDir, std::path::PathBuf) {
    let (dir, dir_path) = common::write_tiny_glm_safetensors(index_topk);

    // Minimal HF "fast" tokenizer: 12 single-character vocab entries (0..12)
    // matching the fixture's VOCAB=12 embedding/lm_head row count exactly,
    // mirroring `glm_load.rs`'s fixture tokenizer.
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

/// Builds the tiny GLM fixture with `index_topk`, loads it through
/// `Engine::load` with DSA either on or off, and greedy-decodes `prompt`.
fn run_tiny_glm(dsa: bool, top_k: usize, prompt: &str) -> String {
    let (_dir, path) = build_tiny_glm_dir(top_k);

    let engine = llama_rs::Engine::load(llama_rs::EngineConfig {
        model_path: path.to_string_lossy().into_owned(),
        temperature: 0.0,
        max_tokens: 8,
        use_gpu: false,
        dsa_enabled: dsa,
        dsa_top_k: Some(top_k),
        ..Default::default()
    })
    .expect("GLM tiny model must load via Engine::load");

    engine
        .generate(prompt, 8)
        .expect("greedy decode must succeed")
}

#[test]
fn glm_dsa_matches_dense_when_seq_len_below_topk() {
    // top_k larger than the prompt => every position selected => must equal dense.
    let dsa = run_tiny_glm(true, 64, "hello world");
    let dense = run_tiny_glm(false, 64, "hello world");
    assert_eq!(dsa, dense, "below top_k, DSA must be identical to dense");
}

/// Loads the tiny GLM fixture directly (bypassing `Engine`/the tokenizer,
/// which this test doesn't need) with `index_topk` and returns a model
/// whose runtime DSA top_k is forced to `dsa_top_k` (`None` = dense).
fn load_tiny_glm_model(
    index_topk: usize,
    dsa_top_k: Option<usize>,
) -> llama_rs::model::deepseek::DeepSeekModel {
    let (_dir, path) = common::write_tiny_glm_safetensors(index_topk);
    let loader = llama_rs::safetensors::SafeTensorsLoader::load(&path).unwrap();
    let mut model = llama_rs::model::glm::build_glm_model(&loader).unwrap();
    model.set_dsa_top_k(dsa_top_k);
    model
}

#[test]
fn glm_dsa_sparsifies_above_topk() {
    use llama_rs::model::Model;

    let top_k = 2usize;
    // Long enough (well past top_k) and non-repeating enough that dense
    // attention's softmax over every position is not already dominated by
    // whichever 2 positions DSA would select on its own.
    let prompt: Vec<u32> = vec![3, 4, 5, 4, 3, 4, 5, 6, 7, 8, 9, 10, 3, 4, 5];

    let backend: std::sync::Arc<dyn llama_rs::backend::Backend> =
        std::sync::Arc::new(llama_rs::backend::cpu::CpuBackend::default());

    let sparse_model = load_tiny_glm_model(top_k, Some(top_k));
    let mut sparse_ctx = sparse_model.create_context(backend.clone());
    let sparse_logits = sparse_model.forward(&prompt, &mut sparse_ctx).unwrap();

    let dense_model = load_tiny_glm_model(top_k, None);
    let mut dense_ctx = dense_model.create_context(backend);
    let dense_logits = dense_model.forward(&prompt, &mut dense_ctx).unwrap();

    assert_ne!(
        sparse_logits.as_f32().unwrap(),
        dense_logits.as_f32().unwrap(),
        "above top_k, sparse attention must diverge from dense"
    );
}
