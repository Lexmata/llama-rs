//! CAI-57 phase 4: router lookahead on the DeepSeek/GLM stack.
//!
//! `--streaming-prefetch lookahead` existed only in the Llama forward. On an
//! MLA model it was a no-op -- on one node and on every pipeline shard -- and
//! the three-Spark GLM-5.2 run showed the cost: GPUs at 0-5% waiting on expert
//! I/O. `lookahead_prefetch` is the DeepSeek counterpart; these tests pin the
//! two properties that make it safe to turn on.

mod common;

use llama_rs::model::glm::build_glm_model;
use llama_rs::model::streaming::{CacheMode, PrefetchMode, StoreStats, StreamingConfig};
use llama_rs::model::{ModelLoader, ModelSource};

fn run(path: &std::path::Path, streaming: Option<StreamingConfig>) -> (Vec<u8>, StoreStats) {
    let mut loader = ModelLoader::load(path).unwrap();
    if let Some(cfg) = streaming {
        loader.set_streaming(cfg);
    }
    let store = loader.expert_store();
    let model = build_glm_model(&loader).unwrap();
    let bytes = common::greedy_tokens_bytes_from_model(&model, &[1, 5, 3, 9, 2, 7], 6);
    let stats = store.map(|s| s.stats()).unwrap_or_default();
    (bytes, stats)
}

fn streaming(mode: PrefetchMode) -> StreamingConfig {
    StreamingConfig {
        enabled: true,
        cache: CacheMode::Lru,
        budget_bytes: Some(4 << 20),
        prefetch: mode,
        ..Default::default()
    }
}

/// Lookahead must actually SUBMIT speculative work on the DeepSeek stack.
///
/// Submission is the deterministic property: it happens synchronously inside
/// `ExpertStore::prefetch` on the calling thread. Whether a pool worker lands
/// the load before this assertion is scheduler-dependent and is not asserted
/// (see `streaming_prefetch.rs` for the history of that flake).
#[test]
fn lookahead_submits_prefetch_work_on_a_glm_model() {
    let (_dir, path) = common::write_tiny_glm_dsa_gguf_full(2);
    let (_, off) = run(&path, Some(streaming(PrefetchMode::Off)));
    let (_, ahead) = run(&path, Some(streaming(PrefetchMode::Lookahead)));
    assert_eq!(off.prefetch_submitted, 0, "Off must submit nothing");
    assert!(
        ahead.prefetch_submitted > 0,
        "Lookahead submitted no prefetch on the DeepSeek stack; the hook is not wired"
    );
}

/// Lookahead must not change a single output byte: mispredictions only warm
/// the cache, speculative inserts are heat-free, and the FFN's own fetch stays
/// the correctness path.
#[test]
fn lookahead_is_bit_identical_to_off_and_to_resident() {
    let (_dir, path) = common::write_tiny_glm_dsa_gguf_full(2);
    let (resident, _) = run(&path, None);
    let (off, _) = run(&path, Some(streaming(PrefetchMode::Off)));
    let (ahead, _) = run(&path, Some(streaming(PrefetchMode::Lookahead)));
    assert!(!resident.is_empty());
    assert_eq!(resident, off, "streaming Off must match resident");
    assert_eq!(
        resident, ahead,
        "Lookahead must match resident byte for byte"
    );
}

/// The positional-read path must return exactly the bytes the mmap holds, for
/// every expert tensor. `read_owned` is the streaming hot path; a wrong offset
/// or length here would load the wrong expert and produce plausible output.
#[test]
fn positional_reads_match_the_mmap_for_every_expert() {
    use llama_rs::gguf::GgufFile;
    use llama_rs::model::streaming::WeightSource;
    let (_dir, path) = common::write_tiny_moe_gguf();
    let gguf = std::sync::Arc::new(GgufFile::open(&path).unwrap());
    let source = WeightSource::Gguf(std::sync::Arc::clone(&gguf));
    let mut checked = 0;
    for t in &gguf.data.tensors {
        if !t.name.contains("_exps.") {
            continue;
        }
        let spec = gguf.tensor_spec(&t.name).expect("spec for every tensor");
        let via_mmap = source.bytes(&spec).unwrap().to_vec();
        let via_pread = source.read_owned(&spec).unwrap();
        assert_eq!(via_pread.len(), via_mmap.len(), "{}: length", t.name);
        assert!(
            via_pread == via_mmap,
            "{}: bytes differ between pread and mmap",
            t.name
        );
        checked += 1;
    }
    assert!(checked > 0, "fixture has no expert tensors");
}
