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
//!
//! ## Index-sharing and selection-reuse coverage requires `--features diagnostics`
//!
//! `glm_dsa_shared_layers_reuse_exactly_and_never_a_stale_selection` is the
//! only test here that can distinguish a `Shared` layer reusing the previous
//! `Full` layer's selection from one that recomputes a selection of its own,
//! and the only one that can catch a selection leaking across token
//! positions — it reads `DSA_SELECTION_REUSE_COUNT`, gated like the MTP
//! counter below.
//!
//! `mtp_index_share_on_skips_the_draft_block_indexer`,
//! `mtp_index_share_off_runs_the_draft_block_indexer`, and
//! `mtp_index_share_off_stays_dense_when_schedule_excludes_the_mtp_layer`
//! are the ONLY tests in this suite able to tell "sharing skips the draft
//! block's own indexer" apart from "sharing silently does nothing at all".
//! Every other MTP test in this file compares emitted tokens, and index
//! sharing is invisible to an output-based oracle by design: every emitted
//! token is the main model's own argmax regardless of what the draft
//! block's indexer did or didn't do, so a broken or deleted sharing path
//! only shows up as a (silently tolerated) change in `stats.accepted`, never
//! as a wrong token.
//!
//! These three tests are gated `#[cfg(any(debug_assertions, feature =
//! "diagnostics"))]` because they read `MTP_INDEXER_INVOCATION_COUNT`, a
//! counter that does not exist in the compiled lib at all unless one of
//! those cfgs is active (an integration test compiles the lib without
//! `cfg(test)`, so `cargo build --release --tests` would fail to link
//! against the symbol without this gate — do not remove it). The practical
//! consequence: a plain `cargo test --release` run compiles none of the
//! three, and index sharing has zero regression coverage in that
//! configuration. Always run this file as:
//!
//!   `cargo test --release --features diagnostics --test glm_dsa`
//!
//! A plain `cargo test --release --test glm_dsa` (no `diagnostics` feature)
//! will report other tests passing while silently skipping all coverage of
//! index sharing.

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
    #[cfg(any(debug_assertions, feature = "diagnostics"))]
    let _guard = DSA_RUN_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // top_k larger than the prompt => every position selected => must equal dense.
    let dsa = run_tiny_glm(true, 64, "hello world");
    let dense = run_tiny_glm(false, 64, "hello world");
    assert_eq!(dsa, dense, "below top_k, DSA must be identical to dense");
}

/// [`load_tiny_glm_model`] with the whole indexer schedule chosen by the
/// caller: frequency, offset, dense-prefix term, and (optionally) an
/// explicit per-layer `indexer_types` array.
///
/// Frequency and offset come from the fixture's own config.json;
/// `first_k_dense_replace` and `layer_types` are patched onto the loaded
/// `DsaConfig` afterwards, so a test can pick a dense-prefix term for the
/// SCHEDULE that differs from the fixture's FFN layout (the fixture's
/// leading dense-FFN layer count is baked into its tensor set and cannot be
/// varied per test).
fn load_tiny_glm_model_scheduled_full(
    index_topk: usize,
    dsa_top_k: Option<usize>,
    freq: usize,
    skip: usize,
    first_k_dense_replace: usize,
    layer_types: Option<Vec<llama_rs::model::IndexerType>>,
) -> llama_rs::model::deepseek::DeepSeekModel {
    let (_dir, path) = common::write_tiny_glm_safetensors_scheduled(index_topk, freq, skip);
    let loader = llama_rs::safetensors::SafeTensorsLoader::load(&path).unwrap();
    let mut model = llama_rs::model::glm::build_glm_model(&loader).unwrap();
    let mut dsa = model
        .config()
        .dsa
        .clone()
        .expect("the tiny GLM fixture must carry a DsaConfig");
    dsa.first_k_dense_replace = first_k_dense_replace;
    dsa.layer_types = layer_types;
    model.set_dsa_config(Some(dsa));
    model.set_dsa_top_k(dsa_top_k);
    model
}

/// [`load_tiny_glm_model_scheduled_full`] with no dense-indexer prefix and
/// no explicit array — a pure frequency/offset schedule.
fn load_tiny_glm_model_scheduled(
    index_topk: usize,
    dsa_top_k: Option<usize>,
    freq: usize,
    skip: usize,
) -> llama_rs::model::deepseek::DeepSeekModel {
    load_tiny_glm_model_scheduled_full(index_topk, dsa_top_k, freq, skip, 0, None)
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

// ============================================================================
// Task 7 (phase 6b capstone): real GLM-5.2 Q8_0 DSA parity on the actual
// ~800 GB / 744B-param checkpoint via expert weight streaming.
//
// This host has ~64 GB RAM — the model CANNOT be loaded resident. Every test
// below is gated on `glm52_gguf_path()`, which requires all 17 GGUF shards
// to be present, and is a no-op (early return + skip note) otherwise so this
// file stays green on machines without the model.
// ============================================================================

/// Mirrors `tests/glm_gguf_load.rs`'s guard, but additionally requires every
/// one of the 17 shards to exist (a partial download must not be treated as
/// "the model is here" — `ModelLoader`/`GgufFile::open` need every shard to
/// resolve the split correctly).
fn glm52_gguf_path() -> Option<String> {
    let home = std::env::var("HOME").ok()?;
    let dir = format!("{home}/models/GLM-5.2-Q8_0/Q8_0");
    for shard in 1..=17u32 {
        let path = format!("{dir}/GLM-5.2-Q8_0-{shard:05}-of-00017.gguf");
        if !std::path::Path::new(&path).exists() {
            eprintln!("Skipping: real GLM-5.2 Q8_0 not fully present ({path} missing)");
            return None;
        }
    }
    Some(format!("{dir}/GLM-5.2-Q8_0-00001-of-00017.gguf"))
}

/// This box has ~64 GB RAM total; the full checkpoint is ~800 GB. Only one
/// heavy load may be resident (streamed) at a time, and cargo runs tests in
/// this binary concurrently by default — serialize the real-model tests on
/// this lock (poisoning ignored: a prior panic doesn't invalidate a fresh
/// load).
static GLM52_HEAVY: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// The real prompt shared by tests A/B/C. Deliberately far shorter than the
/// model's `index_topk = 2048`, so DSA-on must select every cached position
/// and match dense exactly (test B's oracle property).
const GLM52_PROMPT: &str = "The capital of France is";
const GLM52_MAX_TOKENS: usize = 6;

/// Expert-weight-streaming config mirroring the CLI's own default resolution
/// (`--streaming` with no explicit `--streaming-budget` => 50% of available
/// RAM): `Lru` cache, no requant, no usage-file persistence (this is a test,
/// not a long-lived deployment learning expert heat).
fn glm52_streaming_config() -> llama_rs::model::streaming::StreamingConfig {
    use llama_rs::model::streaming::{CacheMode, StreamingConfig};
    let available = llama_rs::model::streaming::available_ram_bytes();
    StreamingConfig {
        enabled: true,
        cache: CacheMode::Lru,
        budget_bytes: Some(available / 2),
        ..Default::default()
    }
}

/// Loads the real GLM-5.2 Q8_0 checkpoint through the public `Engine::load`
/// path with streaming enabled, and greedy-decodes `prompt` for
/// `GLM52_MAX_TOKENS` tokens. `dsa_top_k` overrides the model's own
/// `index_topk = 2048` metadata default when `Some`.
fn run_real_glm52(dsa_enabled: bool, dsa_top_k: Option<usize>) -> String {
    let path = glm52_gguf_path().expect("caller must check glm52_gguf_path() first");

    let engine = llama_rs::Engine::load(llama_rs::EngineConfig {
        model_path: path,
        temperature: 0.0,
        max_tokens: GLM52_MAX_TOKENS,
        use_gpu: false,
        dsa_enabled,
        dsa_top_k,
        streaming: Some(glm52_streaming_config()),
        ..Default::default()
    })
    .expect("real GLM-5.2 Q8_0 must load via Engine::load with streaming enabled");

    let prompt_ids = engine
        .tokenizer()
        .encode(GLM52_PROMPT, true)
        .expect("prompt must tokenize");
    eprintln!(
        "[glm52] dsa_enabled={dsa_enabled} dsa_top_k={dsa_top_k:?} prompt_ids={prompt_ids:?}"
    );

    let out = engine
        .generate(GLM52_PROMPT, GLM52_MAX_TOKENS)
        .expect("greedy decode on the real GLM-5.2 checkpoint must succeed");
    eprintln!("[glm52] dsa_enabled={dsa_enabled} dsa_top_k={dsa_top_k:?} decoded={out:?}");
    out
}

/// Test A: DSA-off baseline. First real forward pass of GLM-5.2 on this
/// engine — closes phase 6a's parked Task 8 as well as being this task's
/// baseline half of the dense-equality oracle (test B).
#[test]
fn glm52_real_dsa_off_baseline_greedy_decode() {
    #[cfg(any(debug_assertions, feature = "diagnostics"))]
    let _guard = DSA_RUN_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(_path) = glm52_gguf_path() else {
        return;
    };
    let _guard = GLM52_HEAVY.lock().unwrap_or_else(|e| e.into_inner());

    let out = run_real_glm52(false, None);
    assert!(
        !out.is_empty(),
        "real GLM-5.2 DSA-off greedy decode produced no output"
    );
}

/// Test B: the real oracle. `index_topk = 2048` from the checkpoint's own
/// metadata vastly exceeds this short prompt's length, so every cached
/// position is selected under DSA and the output must be bit-identical to
/// the dense (DSA-off) baseline — the real-model proof that the indexer ->
/// top-k -> gathered-MLA-attention path is fully transparent when selection
/// covers everything.
#[test]
fn glm52_real_dsa_on_matches_dense_below_topk() {
    #[cfg(any(debug_assertions, feature = "diagnostics"))]
    let _guard = DSA_RUN_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(_path) = glm52_gguf_path() else {
        return;
    };
    let _guard = GLM52_HEAVY.lock().unwrap_or_else(|e| e.into_inner());

    let dense = run_real_glm52(false, None);
    let dsa_on = run_real_glm52(true, None); // None => use the metadata's own index_topk=2048
    assert_eq!(
        dsa_on, dense,
        "DSA-on with topk=2048 (metadata default) must be identical to dense \
         when the prompt is far shorter than topk"
    );
}

/// Test C (best-effort): force `--dsa-topk` down to 4 so selection actually
/// prunes positions on the real checkpoint. Only asserts the run succeeds
/// and is deterministic run-to-run — NOT that it equals the dense output
/// (it legitimately differs once selection prunes anything), and NOT a
/// golden string (real-model greedy output is not something to pin byte-for-
/// byte in a test that clean-room design didn't derive from a reference
/// implementation).
///
/// `#[ignore]`: three full streamed loads of an 800 GB checkpoint on a 64 GB
/// host is a lot of NVMe traffic on top of tests A/B's two loads already in
/// this file. Run manually with:
///   `cargo test --release --test glm_dsa glm52_real_dsa_sparse_topk_is_deterministic -- --ignored --nocapture`
#[test]
#[ignore = "best-effort: three full streamed loads of the real 800GB checkpoint; run manually, see doc comment"]
fn glm52_real_dsa_sparse_topk_is_deterministic() {
    #[cfg(any(debug_assertions, feature = "diagnostics"))]
    let _guard = DSA_RUN_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(_path) = glm52_gguf_path() else {
        return;
    };
    let _guard = GLM52_HEAVY.lock().unwrap_or_else(|e| e.into_inner());

    let small_top_k = Some(4usize);
    let first = run_real_glm52(true, small_top_k);
    let second = run_real_glm52(true, small_top_k);
    assert_eq!(
        first, second,
        "sparse DSA (forced small top_k) must still decode deterministically at temperature 0"
    );
}

#[test]
fn glm_dsa_sparsifies_above_topk() {
    #[cfg(any(debug_assertions, feature = "diagnostics"))]
    let _guard = DSA_RUN_LOCK.lock().unwrap_or_else(|e| e.into_inner());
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

/// Prompt ids off the GGUF fixture's `<tok{i}>` vocab (VOCAB = 16), long
/// enough to exercise several cached positions.
const GGUF_PROMPT_IDS: &[u32] = &[3, 4, 5, 6, 7, 8, 9, 3];

/// CPU prompt logits for the runnable tiny GLM-DSA GGUF fixture at `path`.
///
/// `dsa_top_k` mirrors `EngineConfig`'s `--dsa`/`--dsa-topk` resolution:
/// `None` is the dense bypass (`--dsa off`), `Some(k)` the sparse path. Driven
/// at the model level (`build_glm_model` + `Model::forward`) rather than through
/// `Engine`, because `Engine` exposes no prompt-logits accessor and adding one
/// purely for tests would widen the public API — the same approach
/// `tests/glm_dsa_gpu.rs::dsa_logits` takes for its CPU arm.
fn gguf_cpu_logits(path: &std::path::Path, prompt: &[u32], dsa_top_k: Option<usize>) -> Vec<f32> {
    use llama_rs::model::Model;

    let loader = llama_rs::model::ModelLoader::load(path).expect("fixture must load");
    let mut model = llama_rs::model::build_glm_model(&loader).expect("fixture must build");
    model.set_dsa_top_k(dsa_top_k);

    let backend: std::sync::Arc<dyn llama_rs::backend::Backend> =
        std::sync::Arc::new(llama_rs::backend::cpu::CpuBackend::default());
    let mut ctx = model.create_context(backend);
    model
        .forward(prompt, &mut ctx)
        .expect("CPU forward must succeed")
        .as_f32()
        .expect("logits are f32")
        .to_vec()
}

/// The runnable tiny GLM-DSA GGUF fixture must load and run on CPU, with a
/// live DSA config, and must be dense-equivalent below `top_k`. This is the
/// fixture the CUDA tests in `tests/glm_dsa_gpu.rs` reuse.
///
/// Asserted on the prompt *logit vector*, not decoded greedy text. The fixture
/// plants a dominant `output.weight` column (`tests/common/mod.rs`) so greedy
/// argmax is deterministic, and that dominance also makes the argmax survive
/// essentially any change to the attended set — a decoded-string oracle here
/// cannot fail. Below top_k the DSA path takes the dense-equivalent bypass and
/// runs the very same code, so exact `assert_eq!` on the logits is valid and
/// strictly stronger than a tolerance.
#[test]
fn tiny_glm_dsa_gguf_loads_and_matches_dense_below_topk() {
    #[cfg(any(debug_assertions, feature = "diagnostics"))]
    let _guard = DSA_RUN_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (_dir, path) = common::write_tiny_glm_dsa_gguf_full(64);

    let dsa_on = gguf_cpu_logits(&path, GGUF_PROMPT_IDS, Some(64));
    let dense = gguf_cpu_logits(&path, GGUF_PROMPT_IDS, None);
    assert_eq!(
        dsa_on, dense,
        "below top_k, DSA must be identical to dense on the GGUF fixture"
    );
}

/// The GGUF fixture must still load and greedy-decode through the full public
/// `Engine::load` path with DSA enabled — the plumbing the logit-level oracle
/// above deliberately bypasses (`EngineConfig` -> `set_dsa_top_k`, tokenizer,
/// sampler). Kept separate so the transparency assertion above is not diluted
/// by an oracle that can only ever check "something came out".
#[test]
fn tiny_glm_dsa_gguf_decodes_through_engine() {
    #[cfg(any(debug_assertions, feature = "diagnostics"))]
    let _guard = DSA_RUN_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (_dir, path) = common::write_tiny_glm_dsa_gguf_full(64);

    let out = llama_rs::Engine::load(llama_rs::EngineConfig {
        model_path: path.to_string_lossy().into_owned(),
        temperature: 0.0,
        max_tokens: 8,
        max_context_len: Some(64),
        dsa_enabled: true,
        ..Default::default()
    })
    .expect("tiny glm-dsa GGUF must load")
    .generate("<tok3><tok4><tok5>", 8)
    .expect("greedy decode must succeed");
    assert!(!out.is_empty(), "Engine DSA decode produced no output");
}

/// The indexer schedule an HF `config.json` declares is honored: with no
/// dense-indexer prefix and a skip offset past the layer count,
/// `DsaConfig::layer_is_scheduled` selects no layer, so no layer computes a
/// selection AND none is ever carried for a later layer to reuse — every
/// layer attends densely and the result must be numerically identical to
/// running with DSA off, even at a `top_k` small enough that an ungated
/// model provably diverges (that divergence is what
/// `glm_dsa_sparsifies_above_topk` pins).
///
/// The offset, not the frequency, is what empties the schedule: any
/// frequency still selects the first eligible layer, since
/// `(idx - start) % freq == 0` holds there for every `freq`. (And only with
/// `first_k_dense_replace: 0` — every leading dense-FFN layer carries a full
/// indexer regardless of the offset, which is what
/// `glm_dsa_schedule_dense_prefix_layers_always_index` covers.)
#[test]
fn glm_dsa_schedule_selecting_no_layer_is_identical_to_dense() {
    #[cfg(any(debug_assertions, feature = "diagnostics"))]
    let _guard = DSA_RUN_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    use llama_rs::model::Model;

    let top_k = 2usize;
    let prompt: Vec<u32> = vec![3, 4, 5, 4, 3, 4, 5, 6, 7, 8, 9, 10, 3, 4, 5];
    let backend: std::sync::Arc<dyn llama_rs::backend::Backend> =
        std::sync::Arc::new(llama_rs::backend::cpu::CpuBackend::default());

    // Offset far past the fixture's layer count => no layer is ever scheduled.
    let gated = load_tiny_glm_model_scheduled(top_k, Some(top_k), 1, 1000);
    let mut gated_ctx = gated.create_context(backend.clone());
    let gated_logits = gated.forward(&prompt, &mut gated_ctx).unwrap();

    let dense = load_tiny_glm_model_scheduled(top_k, None, 1, 1000);
    let mut dense_ctx = dense.create_context(backend);
    let dense_logits = dense.forward(&prompt, &mut dense_ctx).unwrap();

    assert_eq!(
        gated_logits.as_f32().unwrap(),
        dense_logits.as_f32().unwrap(),
        "a schedule that selects no layer must be indistinguishable from dense"
    );
}

/// The complement: a schedule that DOES select layers still sparsifies, so
/// the gate cannot be silently disabling DSA everywhere. `freq: 1, skip: 0,
/// first_k_dense_replace: 0` is the degenerate schedule where every layer
/// computes its own selection.
#[test]
fn glm_dsa_schedule_selecting_every_layer_still_sparsifies() {
    #[cfg(any(debug_assertions, feature = "diagnostics"))]
    let _guard = DSA_RUN_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    use llama_rs::model::Model;

    let top_k = 2usize;
    let prompt: Vec<u32> = vec![3, 4, 5, 4, 3, 4, 5, 6, 7, 8, 9, 10, 3, 4, 5];
    let backend: std::sync::Arc<dyn llama_rs::backend::Backend> =
        std::sync::Arc::new(llama_rs::backend::cpu::CpuBackend::default());

    let sparse = load_tiny_glm_model_scheduled(top_k, Some(top_k), 1, 0);
    let mut sparse_ctx = sparse.create_context(backend.clone());
    let sparse_logits = sparse.forward(&prompt, &mut sparse_ctx).unwrap();

    let dense = load_tiny_glm_model_scheduled(top_k, None, 1, 0);
    let mut dense_ctx = dense.create_context(backend);
    let dense_logits = dense.forward(&prompt, &mut dense_ctx).unwrap();

    assert_ne!(
        sparse_logits.as_f32().unwrap(),
        dense_logits.as_f32().unwrap(),
        "with every layer scheduled, sparse attention must diverge from dense"
    );
}

// ============================================================================
// CAI-41: `Shared` layers reuse the most recent `Full` layer's selection.
//
// The reference computes a selection only on `IndexerType::Full` layers;
// every `Shared` layer that follows attends over that same selection.
// Recomputing per layer would select different keys and diverge from the
// reference; attending densely (what this shipped as before CAI-41) diverges
// even further. Reuse ACROSS LAYERS is well-defined because a selection is a
// list of POSITIONS and every main-stack layer's K/V cache is indexed by that
// same position space — this is NOT the cross-CACHE transplant removed in
// CAI-31, which named rows of the MTP draft block's private cache that the
// main stack had never written.
// ============================================================================

/// The tiny SafeTensors fixture's transformer-layer count. The schedules in
/// the tests below are chosen against this number; if it changes they must
/// be recomputed, so assert it rather than letting a resized fixture quietly
/// turn these into vacuous runs.
const TINY_GLM_LAYERS: usize = 4;

/// A smoke check that a partial schedule (some layers `Full`, some
/// `Shared`) produces attention that is neither fully dense nor the
/// all-`Full` degenerate case.
///
/// Three models over the same fixture, prompt and `top_k`:
///
/// * `reuse` — `first_k_dense_replace: 1, offset: 1, freq: 4` on 4 layers,
///   so `Full` = {0, 2} and `Shared` = {1, 3}.
/// * `all_full` — every layer computes its own selection.
/// * `dense` — DSA off.
///
/// This does NOT pin *what* `Shared` layers do with their attention — under
/// the pre-CAI-41 behavior (`Shared` layers routed to dense attention),
/// layers 0 and 2 in `reuse` still run sparse selection, which is enough on
/// its own to make both comparisons hold. So this test would still pass with
/// the reuse feature entirely reverted; it is not evidence that reuse
/// happened. `glm_dsa_shared_layers_reuse_exactly_and_never_a_stale_selection`
/// below is the actual oracle for that — it pins an exact reuse count via
/// `DSA_SELECTION_REUSE_COUNT` and is the test to trust for the reuse claim.
#[test]
fn glm_dsa_partial_schedule_is_neither_dense_nor_all_full() {
    use llama_rs::model::Model;
    #[cfg(any(debug_assertions, feature = "diagnostics"))]
    let _guard = DSA_RUN_LOCK.lock().unwrap_or_else(|e| e.into_inner());

    let top_k = 2usize;
    let prompt: Vec<u32> = vec![3, 4, 5, 4, 3, 4, 5, 6, 7, 8, 9, 10, 3, 4, 5];
    let backend: std::sync::Arc<dyn llama_rs::backend::Backend> =
        std::sync::Arc::new(llama_rs::backend::cpu::CpuBackend::default());

    let logits = |model: llama_rs::model::deepseek::DeepSeekModel| {
        assert_eq!(
            model.config().num_layers,
            TINY_GLM_LAYERS,
            "the schedules in this test are computed for {TINY_GLM_LAYERS} layers"
        );
        let mut ctx = model.create_context(backend.clone());
        model
            .forward(&prompt, &mut ctx)
            .unwrap()
            .as_f32()
            .unwrap()
            .to_vec()
    };

    // Full = {0, 2} (layer 0 by the dense prefix, layer 2 by the cadence
    // starting at first_k_dense_replace + offset = 2); Shared = {1, 3}.
    let reuse = logits(load_tiny_glm_model_scheduled_full(
        top_k,
        Some(top_k),
        4,
        1,
        1,
        None,
    ));
    let all_full = logits(load_tiny_glm_model_scheduled(top_k, Some(top_k), 1, 0));
    let dense = logits(load_tiny_glm_model_scheduled(top_k, None, 1, 0));

    assert_ne!(
        reuse, dense,
        "Shared layers must attend over the carried selection, not densely"
    );
    assert_ne!(
        reuse, all_full,
        "Shared layers must reuse the previous Full layer's selection, not \
         compute one of their own"
    );
}

/// Every leading dense-FFN layer carries a full indexer regardless of the
/// skip offset — the `first_k_dense_replace` term the pre-CAI-41 rule
/// dropped. With an offset past the layer count, layer 0 is therefore still
/// `Full`, and layers 1..3 reuse its selection, so the run must NOT collapse
/// to dense (which is exactly what `glm_dsa_schedule_selecting_no_layer_is_identical_to_dense`
/// shows the same offset produces once the dense prefix is zero).
#[test]
fn glm_dsa_schedule_dense_prefix_layers_always_index() {
    use llama_rs::model::Model;
    #[cfg(any(debug_assertions, feature = "diagnostics"))]
    let _guard = DSA_RUN_LOCK.lock().unwrap_or_else(|e| e.into_inner());

    let top_k = 2usize;
    let prompt: Vec<u32> = vec![3, 4, 5, 4, 3, 4, 5, 6, 7, 8, 9, 10, 3, 4, 5];
    let backend: std::sync::Arc<dyn llama_rs::backend::Backend> =
        std::sync::Arc::new(llama_rs::backend::cpu::CpuBackend::default());

    let prefixed = load_tiny_glm_model_scheduled_full(top_k, Some(top_k), 4, 1000, 1, None);
    assert!(
        prefixed
            .config()
            .dsa
            .as_ref()
            .expect("fixture carries a DsaConfig")
            .layer_is_scheduled(0),
        "the leading dense-FFN layer must be scheduled despite the offset"
    );
    let mut prefixed_ctx = prefixed.create_context(backend.clone());
    let prefixed_logits = prefixed.forward(&prompt, &mut prefixed_ctx).unwrap();

    let dense = load_tiny_glm_model_scheduled_full(top_k, None, 4, 1000, 1, None);
    let mut dense_ctx = dense.create_context(backend);
    let dense_logits = dense.forward(&prompt, &mut dense_ctx).unwrap();

    assert_ne!(
        prefixed_logits.as_f32().unwrap(),
        dense_logits.as_f32().unwrap(),
        "layer 0 must be scheduled despite the offset (checked above); this \
         asserts that scheduling it actually changes attention"
    );
}

/// The explicit `indexer_types` array decides where it exists — the
/// closed-form freq/offset/dense-prefix rule is only the fallback. Pinned at
/// the forward-path level (not just on `DsaConfig`) so a regression that
/// reads the formula and ignores the array cannot pass.
///
/// Both directions are checked: an all-`Shared` array against a formula that
/// selects every layer must collapse to dense, and an all-`Full` array
/// against a formula that selects nothing must sparsify.
#[test]
fn glm_dsa_layer_types_array_overrides_the_formula_in_the_forward_path() {
    use llama_rs::model::{IndexerType, Model};
    #[cfg(any(debug_assertions, feature = "diagnostics"))]
    let _guard = DSA_RUN_LOCK.lock().unwrap_or_else(|e| e.into_inner());

    let top_k = 2usize;
    let prompt: Vec<u32> = vec![3, 4, 5, 4, 3, 4, 5, 6, 7, 8, 9, 10, 3, 4, 5];
    let backend: std::sync::Arc<dyn llama_rs::backend::Backend> =
        std::sync::Arc::new(llama_rs::backend::cpu::CpuBackend::default());

    let logits = |model: llama_rs::model::deepseek::DeepSeekModel| {
        let mut ctx = model.create_context(backend.clone());
        model
            .forward(&prompt, &mut ctx)
            .unwrap()
            .as_f32()
            .unwrap()
            .to_vec()
    };

    let dense = logits(load_tiny_glm_model_scheduled(top_k, None, 1, 0));

    // Formula says every layer is Full; the array says none is. No layer
    // computes a selection and none is ever carried => dense.
    let all_shared = logits(load_tiny_glm_model_scheduled_full(
        top_k,
        Some(top_k),
        1,
        0,
        0,
        Some(vec![IndexerType::Shared; TINY_GLM_LAYERS]),
    ));
    assert_eq!(
        all_shared, dense,
        "an all-Shared indexer_types array must override a formula that \
         selects every layer"
    );

    // Formula says no layer is Full (offset past the layer count); the array
    // says all of them are.
    let all_full = logits(load_tiny_glm_model_scheduled_full(
        top_k,
        Some(top_k),
        1,
        1000,
        0,
        Some(vec![IndexerType::Full; TINY_GLM_LAYERS]),
    ));
    assert_ne!(
        all_full, dense,
        "an all-Full indexer_types array must override a formula that selects \
         no layer"
    );
}

/// Exact reuse accounting: `Shared` layers reuse, and a selection NEVER
/// survives the position it was computed at.
///
/// Schedule: `first_k_dense_replace: 0, offset: 1, freq: 4` on 4 layers =>
/// `Full` = {1}, `Shared` = {0, 2, 3}. Layer 0 runs BEFORE any `Full` layer
/// of its own token, so it has nothing to reuse and must attend densely;
/// layers 2 and 3 must reuse layer 1's selection.
///
/// With `top_k = 2` and a 15-token prompt, positions 0 and 1 are at or below
/// `top_k` (selection covers everything, so the `Full` layer carries `None`)
/// and positions 2..=14 — 13 of them — carry a real selection. Expected
/// reuse events: 2 per such position (layers 2 and 3) = 26.
///
/// A stale selection leaking across tokens would show up as exactly 12 extra
/// events (layer 0 at positions 3..=14, where a previous position's
/// selection would still be lying around) for 38; `Shared` layers going
/// dense would show 0. The assertion is an exact equality precisely so that
/// neither failure mode can hide — a `> 0` check would pass on a stale leak.
#[cfg(any(debug_assertions, feature = "diagnostics"))]
#[test]
fn glm_dsa_shared_layers_reuse_exactly_and_never_a_stale_selection() {
    use llama_rs::model::{DSA_SELECTION_REUSE_COUNT, Model};
    use std::sync::atomic::Ordering;

    let _guard = DSA_RUN_LOCK.lock().unwrap_or_else(|e| e.into_inner());

    let top_k = 2usize;
    let prompt: Vec<u32> = vec![3, 4, 5, 4, 3, 4, 5, 6, 7, 8, 9, 10, 3, 4, 5];
    let positions_with_a_selection = prompt.len() - top_k;
    let shared_layers_after_the_full_one = 2usize;

    let model = load_tiny_glm_model_scheduled_full(top_k, Some(top_k), 4, 1, 0, None);
    assert_eq!(
        model.config().num_layers,
        TINY_GLM_LAYERS,
        "this test's schedule is computed for {TINY_GLM_LAYERS} layers"
    );
    let dsa = model
        .config()
        .dsa
        .as_ref()
        .expect("fixture carries a DsaConfig");
    let full: Vec<usize> = (0..TINY_GLM_LAYERS)
        .filter(|&i| dsa.layer_is_scheduled(i))
        .collect();
    assert_eq!(full, vec![1], "schedule must be Full = {{1}}");

    let backend: std::sync::Arc<dyn llama_rs::backend::Backend> =
        std::sync::Arc::new(llama_rs::backend::cpu::CpuBackend::default());
    let mut ctx = model.create_context(backend);

    let before = DSA_SELECTION_REUSE_COUNT.load(Ordering::Relaxed);
    model.forward(&prompt, &mut ctx).unwrap();
    let after = DSA_SELECTION_REUSE_COUNT.load(Ordering::Relaxed);

    assert_eq!(
        after - before,
        positions_with_a_selection * shared_layers_after_the_full_one,
        "expected layers 2 and 3 to reuse layer 1's selection at each of the \
         {positions_with_a_selection} positions past top_k, and layer 0 — \
         which precedes every Full layer of its own token — to reuse nothing"
    );
}

/// GLM-5.2's nextn block ships eh_proj/enorm/hnorm/shared_head_norm but no
/// nextn.token_embd and no nextn.shared_head — it reuses the main embedding
/// and lm_head. The loader used to treat that as an incomplete block and
/// return no MTP head at all, so GLM got no speculative decoding. It must
/// load by sharing the model's own tensors.
#[test]
fn glm_partial_nextn_block_loads_mtp_head_by_sharing() {
    let (_dir, path) = common::write_tiny_glm_dsa_gguf_full(64);
    let loader = llama_rs::model::ModelLoader::load(&path).expect("fixture must load");
    let model = llama_rs::model::build_glm_model(&loader).expect("fixture must build");
    assert!(
        model.has_mtp(),
        "a partial nextn block must load an MTP head by sharing the main \
         token_embd/lm_head, not be discarded as incomplete"
    );
}

// ============================================================================
// Task 4 (phase 6d): `index_share_for_mtp_iteration` skips the MTP draft
// block's own indexer (attending densely over its own cache) instead of
// running it. NOT a transplant of the main stack's selection — a DSA
// selection is a set of row indices into the specific KV cache the indexer
// scored, and the draft block's private, sparsely-populated cache holds
// different (mostly zero) rows at those same indices, so applying the main
// stack's selection there would gather zero V rows and produce degenerate
// uniform attention. See the doc comments on `DsaConfig::index_share_for_mtp_iteration`
// and `MtpHead::forward` for the full rationale.
// ============================================================================

/// Long enough (well past `top_k`) and non-repeating enough that the
/// indexer's selection is genuinely sparse — the same prompt
/// `glm_dsa_sparsifies_above_topk` uses for the same reason.
const MTP_DSA_PROMPT: &[u32] = &[3, 4, 5, 4, 3, 4, 5, 6, 7, 8, 9, 10, 3, 4, 5];
const MTP_DSA_MAX_TOKENS: usize = 6;

/// Loads the runnable tiny GLM-DSA GGUF fixture (which carries an indexer for
/// the MTP/nextn block too), forces `index_share_for_mtp_iteration` to
/// `share`, and speculatively decodes [`MTP_DSA_PROMPT`] via `generate_mtp`.
fn run_tiny_glm_mtp(share: bool, top_k: usize) -> (Vec<u32>, llama_rs::model::deepseek::MtpStats) {
    let (_dir, path) = common::write_tiny_glm_dsa_gguf_full(top_k);
    let loader = llama_rs::model::ModelLoader::load(&path).expect("fixture must load");
    let mut model = llama_rs::model::build_glm_model(&loader).expect("fixture must build");
    model.set_dsa_top_k(Some(top_k));
    let mut dsa = model
        .config()
        .dsa
        .clone()
        .expect("the glm-dsa fixture must carry a DsaConfig");
    dsa.index_share_for_mtp_iteration = share;
    model.set_dsa_config(Some(dsa));

    let backend: std::sync::Arc<dyn llama_rs::backend::Backend> =
        std::sync::Arc::new(llama_rs::backend::cpu::CpuBackend::default());
    let mut cache = model.create_mla_cache();
    let mut sampler = llama_rs::sampling::Sampler::new(
        llama_rs::sampling::SamplerConfig {
            temperature: 0.0,
            repeat_penalty: 1.0,
            ..Default::default()
        },
        model.config().vocab_size,
    );

    model
        .generate_mtp(
            MTP_DSA_PROMPT,
            &mut cache,
            backend.as_ref(),
            MTP_DSA_MAX_TOKENS,
            u32::MAX,
            &mut sampler,
        )
        .expect("MTP speculative decode must succeed")
}

/// Plain greedy decode of [`MTP_DSA_PROMPT`] for [`MTP_DSA_MAX_TOKENS`] tokens
/// against the same fixture/top_k, with no MTP speculation at all — the
/// exactness oracle `mtp_is_exact_under_both_index_share_settings` compares
/// against.
fn run_tiny_glm_plain(top_k: usize) -> Vec<u32> {
    use llama_rs::model::Model;

    let (_dir, path) = common::write_tiny_glm_dsa_gguf_full(top_k);
    let loader = llama_rs::model::ModelLoader::load(&path).expect("fixture must load");
    let mut model = llama_rs::model::build_glm_model(&loader).expect("fixture must build");
    model.set_dsa_top_k(Some(top_k));

    let backend: std::sync::Arc<dyn llama_rs::backend::Backend> =
        std::sync::Arc::new(llama_rs::backend::cpu::CpuBackend::default());
    let mut ctx = model.create_context(backend);
    let mut sampler = llama_rs::sampling::Sampler::new(
        llama_rs::sampling::SamplerConfig {
            temperature: 0.0,
            repeat_penalty: 1.0,
            ..Default::default()
        },
        model.config().vocab_size,
    );

    let mut all_tokens = MTP_DSA_PROMPT.to_vec();
    let mut logits = model
        .forward(MTP_DSA_PROMPT, &mut ctx)
        .expect("prompt forward must succeed");
    let mut out = Vec::with_capacity(MTP_DSA_MAX_TOKENS);
    for _ in 0..MTP_DSA_MAX_TOKENS {
        let next = sampler.sample(&logits, &all_tokens);
        out.push(next);
        all_tokens.push(next);
        logits = model
            .forward(&[next], &mut ctx)
            .expect("decode step must succeed");
    }
    out
}

/// Serializes every test in this file that runs a CPU forward pass with DSA
/// enabled — `generate_mtp` callers and plain `Model::forward` callers
/// alike.
///
/// `MTP_INDEXER_INVOCATION_COUNT` and `DSA_SELECTION_REUSE_COUNT` are
/// single process-global atomics, and cargo runs tests within one binary
/// concurrently by default — without this, any two tests that draft (or that
/// run a schedule with `Shared` layers) would race each other's counts. This
/// bit us in practice: the counter-only lock this replaced covered the three
/// counter-asserting tests but not `mtp_is_exact_under_both_index_share_settings`,
/// which also drafts with sharing off (and so also increments the counter)
/// but took no lock, letting its increments land inside another test's
/// before/after window.
///
/// **If you add a test to this file that runs a DSA-enabled forward, take
/// this guard** — the counter assertions are exact deltas, so a single
/// unlocked increment from a neighbouring test makes them flaky.
///
/// Gated like the counters themselves: an integration test compiles the lib
/// WITHOUT `cfg(test)`, so in a plain `--release` build (no
/// `debug_assertions`, no `diagnostics` feature) the counter symbols do not
/// exist at all and there is nothing left to race — tests that take the lock
/// only to protect someone else's count do so under `#[cfg(...)] let
/// _guard`, which compiles to nothing there.
#[cfg(any(debug_assertions, feature = "diagnostics"))]
static DSA_RUN_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// With sharing ON the draft block must not run its own indexer at all — it
/// goes dense over its own cache instead. Asserted on the invocation
/// counter, not on output equality: two independent indexer runs over the
/// same state would produce the same selection, so an output-only test
/// cannot tell sharing from not-sharing.
#[cfg(any(debug_assertions, feature = "diagnostics"))]
#[test]
fn mtp_index_share_on_skips_the_draft_block_indexer() {
    use llama_rs::model::MTP_INDEXER_INVOCATION_COUNT;
    use std::sync::atomic::Ordering;

    let _guard = DSA_RUN_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let before = MTP_INDEXER_INVOCATION_COUNT.load(Ordering::Relaxed);
    let (_out, stats) = run_tiny_glm_mtp(/* share */ true, /* top_k */ 2);
    let after = MTP_INDEXER_INVOCATION_COUNT.load(Ordering::Relaxed);

    assert!(stats.drafted > 0, "the head must actually draft");
    assert_eq!(
        after, before,
        "sharing on: the draft block must not invoke its own indexer"
    );
}

/// With sharing OFF the draft block runs its own indexer — the complement,
/// so the test above cannot pass by the indexer never running at all.
/// Asserts an EXACT count (one indexer invocation per drafted token, since
/// `MtpHead::forward` is called once per draft and increments at most once
/// per call), not just `after > before`: a `>` check would pass on residual
/// counter contamination from another test alone, even if the own-indexing
/// path were deleted entirely.
#[cfg(any(debug_assertions, feature = "diagnostics"))]
#[test]
fn mtp_index_share_off_runs_the_draft_block_indexer() {
    use llama_rs::model::MTP_INDEXER_INVOCATION_COUNT;
    use std::sync::atomic::Ordering;

    let _guard = DSA_RUN_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let before = MTP_INDEXER_INVOCATION_COUNT.load(Ordering::Relaxed);
    let (_out, stats) = run_tiny_glm_mtp(/* share */ false, /* top_k */ 2);
    let after = MTP_INDEXER_INVOCATION_COUNT.load(Ordering::Relaxed);

    assert!(stats.drafted > 0, "the head must actually draft");
    assert_eq!(
        after - before,
        stats.drafted,
        "sharing off: the draft block must invoke its own indexer exactly \
         once per drafted token"
    );
}

/// Sharing off means "index yourself, subject to the normal schedule" — not
/// "index yourself unconditionally". The MTP/`nextn` block is stored at
/// `blk.{num_layers}` (4 in this fixture), so that is its index into the
/// same schedule every other layer's own-indexing honors. A schedule that
/// does not select that index (here: `first_k_dense_replace: 0, offset: 1,
/// freq: 2` selects 1, 3, 5, ... — never 4, since 4 is even and
/// `(4-1) % 2 == 1`) must leave the draft block dense, exactly like a
/// main-stack layer that computes no selection, or "sharing off" would
/// silently mean "always index yourself" regardless of the schedule the
/// format declared. The dense-prefix term is zeroed explicitly: the fixture
/// declares `leading_dense_block_count: 1`, which would shift the cadence's
/// start to 2 and land right back on index 4. Pinned on the
/// invocation counter, the same oracle
/// `mtp_index_share_off_runs_the_draft_block_indexer` uses just above — an
/// output-equality check cannot tell "went dense" from "indexed and landed
/// on the same selection anyway".
#[cfg(any(debug_assertions, feature = "diagnostics"))]
#[test]
fn mtp_index_share_off_stays_dense_when_schedule_excludes_the_mtp_layer() {
    use llama_rs::model::MTP_INDEXER_INVOCATION_COUNT;
    use std::sync::atomic::Ordering;

    let _guard = DSA_RUN_LOCK.lock().unwrap_or_else(|e| e.into_inner());

    let top_k = 2usize;
    let (_dir, path) = common::write_tiny_glm_dsa_gguf_full(top_k);
    let loader = llama_rs::model::ModelLoader::load(&path).expect("fixture must load");
    let mut model = llama_rs::model::build_glm_model(&loader).expect("fixture must build");
    model.set_dsa_top_k(Some(top_k));
    assert_eq!(
        model.config().num_layers,
        4,
        "this test's freq/offset choice is picked specifically to exclude \
         index 4 — if the fixture's layer count ever changes, this must be \
         revisited"
    );
    {
        let mut dsa = model
            .config()
            .dsa
            .clone()
            .expect("the glm-dsa fixture must carry a DsaConfig");
        dsa.index_share_for_mtp_iteration = false;
        dsa.index_topk_freq = 2;
        dsa.index_skip_topk_offset = 1;
        dsa.first_k_dense_replace = 0;
        assert!(
            !dsa.layer_is_scheduled(4),
            "this test needs the MTP block's index excluded from the schedule"
        );
        model.set_dsa_config(Some(dsa));
    }

    let backend: std::sync::Arc<dyn llama_rs::backend::Backend> =
        std::sync::Arc::new(llama_rs::backend::cpu::CpuBackend::default());
    let mut cache = model.create_mla_cache();
    let mut sampler = llama_rs::sampling::Sampler::new(
        llama_rs::sampling::SamplerConfig {
            temperature: 0.0,
            repeat_penalty: 1.0,
            ..Default::default()
        },
        model.config().vocab_size,
    );

    let before = MTP_INDEXER_INVOCATION_COUNT.load(Ordering::Relaxed);
    let (_out, stats) = model
        .generate_mtp(
            MTP_DSA_PROMPT,
            &mut cache,
            backend.as_ref(),
            MTP_DSA_MAX_TOKENS,
            u32::MAX,
            &mut sampler,
        )
        .expect("MTP speculative decode must succeed");
    let after = MTP_INDEXER_INVOCATION_COUNT.load(Ordering::Relaxed);

    assert!(stats.drafted > 0, "the head must actually draft");
    assert_eq!(
        after, before,
        "sharing off but the schedule excludes the MTP block's own index: \
         the draft block must stay dense, not invoke its own indexer"
    );
}

/// Sharing changes whether the draft block indexes itself or goes dense,
/// never what the model emits: every emitted token is the MAIN model's own
/// argmax (the draft only proposes; a wrong draft just lowers
/// `stats.accepted`), so both settings must produce the identical token
/// sequence as plain decode regardless of draft quality. Run with a top_k
/// small enough that DSA genuinely sparsifies on the main stack, so this
/// isn't vacuously true from every position being selected anyway.
///
/// Takes `DSA_RUN_LOCK` too (not just the three counter tests above): this
/// test calls `run_tiny_glm_mtp(false, 2)`, which also increments
/// `MTP_INDEXER_INVOCATION_COUNT` under `debug_assertions`/`diagnostics`
/// builds, and running concurrently with a counter-asserting test would
/// contaminate its count.
#[test]
fn mtp_is_exact_under_both_index_share_settings() {
    #[cfg(any(debug_assertions, feature = "diagnostics"))]
    let _guard = DSA_RUN_LOCK.lock().unwrap_or_else(|e| e.into_inner());

    let plain = run_tiny_glm_plain(/* top_k */ 2);
    let (shared, _) = run_tiny_glm_mtp(true, 2);
    let (owned, _) = run_tiny_glm_mtp(false, 2);
    assert_eq!(shared, plain, "MTP with sharing on must match plain decode");
    assert_eq!(owned, plain, "MTP with sharing off must match plain decode");
}

/// The acceptance rule now lives in one place (`model::speculative::
/// mtp_generate`) for both backends, reached through `SpeculativeBackend`.
/// Pin the property it exists to guarantee: MTP emits exactly what plain
/// decode emits, and it actually drafted. The drafting assertion is what keeps
/// this non-vacuous — a head that never drafts satisfies exactness trivially,
/// so an extraction that accidentally disabled speculation (say, by inverting
/// the `positions_remaining() < 2` guard into an always-taken plain-step
/// fallback) would still pass the equality check alone.
///
/// Distinct from `mtp_is_exact_under_both_index_share_settings` above, which
/// discards the stats: that one pins sharing-invariance of the OUTPUT, this
/// one pins that speculation happened at all and that the counters stay
/// coherent (`accepted <= drafted` — the shared policy increments `accepted`
/// only inside the branch that already incremented `drafted`).
///
/// Takes `DSA_RUN_LOCK` per this file's convention for every
/// `generate_mtp`-calling test, even though `run_tiny_glm_mtp(true, ..)`
/// cannot itself increment `MTP_INDEXER_INVOCATION_COUNT` (sharing on skips
/// the draft block's indexer).
#[test]
fn mtp_generate_matches_plain_decode_and_actually_drafts() {
    #[cfg(any(debug_assertions, feature = "diagnostics"))]
    let _guard = DSA_RUN_LOCK.lock().unwrap_or_else(|e| e.into_inner());

    let plain = run_tiny_glm_plain(/* top_k */ 2);
    let (spec, stats) = run_tiny_glm_mtp(true, 2);
    assert_eq!(
        spec, plain,
        "the shared draft/verify policy must emit exactly what plain decode \
         emits"
    );
    assert!(
        stats.drafted > 0,
        "exactness is vacuous if the head never drafted"
    );
    assert!(
        stats.accepted <= stats.drafted,
        "accepted ({}) cannot exceed drafted ({})",
        stats.accepted,
        stats.drafted
    );
    assert!(
        stats.accepted > 0,
        "on this fixture/top_k the draft head is known to agree with the main \
         model at least once (drafted=5, accepted=1 observed empirically); an \
         accepted count of 0 here would mean the accept branch of \
         `mtp_generate` — pushing the drafted token, advancing `hidden` to \
         `h2`, re-sampling from `l2`, and leaving `cache.seq_len` advanced by \
         two instead of rolling back — went entirely unexercised by this \
         suite"
    );
}

/// `MtpStats::draft_time`/`verify_time` are wired to real spans inside
/// `mtp_generate`, not left at their zero default or overwritten instead of
/// accumulated. Not a performance assertion — no relationship between the
/// two durations or any absolute threshold is checked, since either would be
/// timing-dependent and flaky on shared/loaded hardware. Just: after a run
/// that actually drafted, both fields must be nonzero, which a bug that
/// swapped the two spans, or that overwrote one instead of accumulating
/// across drafts, would be unable to produce for both fields simultaneously
/// in the swap case, or would leave one field at zero in the overwrite case
/// if a single-draft run also has an unmeasured stage.
#[test]
fn mtp_generate_wires_draft_and_verify_time() {
    #[cfg(any(debug_assertions, feature = "diagnostics"))]
    let _guard = DSA_RUN_LOCK.lock().unwrap_or_else(|e| e.into_inner());

    let (_out, stats) = run_tiny_glm_mtp(true, 2);
    assert!(
        stats.drafted > 0,
        "the head must actually draft for the timing fields to be meaningful"
    );
    assert!(
        stats.draft_time > std::time::Duration::ZERO,
        "draft_time must be wired to a real span, not left at zero default"
    );
    assert!(
        stats.verify_time > std::time::Duration::ZERO,
        "verify_time must be wired to a real span, not left at zero default"
    );
}
