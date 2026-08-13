//! End-to-end test for GLM-5.2 (`glm-dsa`) GGUF metadata mapping.
//!
//! Model: unsloth/GLM-5.2-GGUF Q8_0 (17 shards, ~800 GB) — lives at
//! ~/models/GLM-5.2-Q8_0/Q8_0 on the Spark host; skipped when absent.

mod common;

/// Pins the `glm-dsa.*` GGUF metadata KEY STRINGS in CI. Unlike the tests
/// below (gated on the real 800GB checkpoint, so they never run on a
/// dev/CI host), this test builds a tiny synthetic metadata-only `glm-dsa`
/// GGUF (`common::write_tiny_glm_dsa_gguf`) and always runs — a wrong key
/// name in `src/model/loader.rs`'s glm-dsa mapping fails this immediately
/// instead of only surfacing on the real model.
#[test]
fn glm_dsa_synthetic_gguf_metadata_maps_correctly() {
    let (_dir, path) = common::write_tiny_glm_dsa_gguf();
    let loader = llama_rs::model::ModelLoader::load(&path).unwrap();
    let cfg = loader.config();

    assert_eq!(
        cfg.num_layers, 3,
        "block_count (4) - nextn_predict_layers (1) must equal 3"
    );

    let dsa = cfg
        .dsa
        .as_ref()
        .expect("glm-dsa GGUF must produce a DsaConfig");
    assert_eq!(
        (dsa.index_n_heads, dsa.index_head_dim, dsa.index_topk),
        (32, 128, 2048)
    );
}

/// `indexer.top_k == 0` must be rejected at load. It is not merely useless:
/// `select_topk(scores, 0)` returns an empty selection, so `MlaLayer`
/// attention runs with `kv_len == 0` and a `0.0` softmax denominator, and
/// every attention output is exactly zero — garbage logits with no error
/// anywhere. The CLI rejects `--dsa-topk 0` for this reason; a model file
/// must not be able to reintroduce the same value behind that guard.
#[test]
fn glm_dsa_gguf_rejects_zero_indexer_top_k() {
    let (_dir, path) = common::write_tiny_glm_dsa_gguf_full(0);
    let Err(err) = llama_rs::model::ModelLoader::load(&path) else {
        panic!("indexer.top_k == 0 must not load");
    };
    let msg = err.to_string();
    assert!(
        msg.contains("top_k") && msg.contains("at least 1"),
        "error must name the key and the minimum, got: {msg}"
    );
}

/// `nextn_predict_layers > block_count` inverts the subtraction that derives
/// GLM's transformer-layer count. Unchecked that panics in debug and yields a
/// near-`usize::MAX` count in release; it must surface as a metadata error
/// like every other malformed value in this path.
#[test]
fn glm_dsa_gguf_rejects_nextn_predict_layers_exceeding_block_count() {
    let (_dir, path) = common::write_tiny_glm_dsa_gguf_with_layer_counts(4, 5);
    let Err(err) = llama_rs::model::ModelLoader::load(&path) else {
        panic!("nextn_predict_layers > block_count must not load");
    };
    let msg = err.to_string();
    assert!(
        msg.contains("nextn_predict_layers") && msg.contains("block_count"),
        "error must name both counts, got: {msg}"
    );
}

/// The boundary case: equal counts subtract cleanly to zero, so `checked_sub`
/// alone would let a model with no transformer layers at all load.
#[test]
fn glm_dsa_gguf_rejects_zero_transformer_layers() {
    let (_dir, path) = common::write_tiny_glm_dsa_gguf_with_layer_counts(2, 2);
    let Err(err) = llama_rs::model::ModelLoader::load(&path) else {
        panic!("zero transformer layers must not load");
    };
    assert!(
        err.to_string().contains("no transformer layers"),
        "error must say the model has no layers, got: {err}"
    );
}

fn glm52_gguf_path() -> Option<String> {
    let home = std::env::var("HOME").ok()?;
    let path = format!("{home}/models/GLM-5.2-Q8_0/Q8_0/GLM-5.2-Q8_0-00001-of-00017.gguf");
    if std::path::Path::new(&path).exists() {
        Some(path)
    } else {
        eprintln!("Skipping: {path} not found");
        None
    }
}

#[test]
fn glm_gguf_metadata_maps_like_safetensors() {
    let Some(path) = glm52_gguf_path() else {
        return;
    };
    let loader = llama_rs::model::ModelLoader::load(&path).unwrap();
    let cfg = loader.config();

    assert_eq!(
        cfg.num_layers, 78,
        "MTP nextn block must not count as a transformer layer"
    );
    assert_eq!(cfg.hidden_size, 6144);
    assert_eq!(cfg.mla.q_lora_rank, Some(2048));
    assert_eq!(cfg.mla.kv_lora_rank, 512);
    assert_eq!(cfg.num_nextn_predict_layers, 1);
    assert_eq!(cfg.deepseek_moe.first_k_dense_replace, 3);
    assert_eq!(cfg.deepseek_moe.n_shared_experts, 1);
    assert_eq!(cfg.num_experts, 256);
    assert_eq!(cfg.num_experts_per_token, 8);
    assert_eq!(
        cfg.deepseek_moe.scoring_func,
        llama_rs::model::ScoringFunc::Sigmoid
    );
    assert_eq!(cfg.deepseek_moe.routed_scaling_factor, 2.5);
    assert!(cfg.deepseek_moe.norm_topk_prob);

    let dsa = cfg.dsa.as_ref().expect("GLM GGUF must produce DsaConfig");
    assert_eq!(
        (dsa.index_n_heads, dsa.index_head_dim, dsa.index_topk),
        (32, 128, 2048)
    );
    assert!(
        dsa.layer_types.is_none(),
        "GGUF carries no indexer sharing schedule; layer_types must be None"
    );
}

/// The real GLM-5.2 GGUF carries a complete indexer weight set
/// (`blk.N.indexer.*`) for every transformer layer (0..79, including the MTP
/// block) and no `indexer_types`/`topk_freq`/`skip_offset` metadata keys.
/// There is no full/shared sharing schedule to synthesize: every layer
/// computes its own index and attends sparsely.
#[test]
fn glm_gguf_every_layer_carries_its_own_indexer_and_no_schedule() {
    let Some(path) = glm52_gguf_path() else {
        return;
    };
    let gguf = llama_rs::gguf::GgufFile::open(&path).unwrap();
    let n = 79usize; // block_count incl. the MTP block
    for layer in 0..n {
        assert!(
            gguf.data
                .tensors
                .iter()
                .any(|t| t.name == format!("blk.{layer}.indexer.attn_k.weight")),
            "layer {layer} must carry its own indexer (GGUF has no sharing schedule)"
        );
    }

    let loader = llama_rs::model::ModelLoader::load(&path).unwrap();
    let cfg = loader.config();
    let dsa = cfg.dsa.as_ref().expect("GLM GGUF must produce DsaConfig");
    assert!(
        dsa.layer_types.is_none(),
        "GGUF carries no indexer schedule; layer_types must be None"
    );
}

/// A GGUF carries no index_share key and ships blk.N.indexer.* for every
/// layer INCLUDING the MTP block — the representation says the draft block
/// can index itself. The loader pins sharing off, mirroring how it pins
/// freq: 1 / offset: 0 for the schedule. HF and GGUF therefore differ for
/// the same model; that is deliberate (see DsaConfig::layer_is_scheduled).
#[test]
fn glm_dsa_gguf_pins_index_share_off() {
    let (_dir, path) = common::write_tiny_glm_dsa_gguf();
    let loader = llama_rs::model::ModelLoader::load(&path).unwrap();
    let dsa = loader.config().dsa.as_ref().unwrap();
    assert!(!dsa.index_share_for_mtp_iteration);
}
