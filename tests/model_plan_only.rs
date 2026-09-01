//! CAI-53 phase 1: plan a model's partition without materializing it.
//!
//! `Coordinator::setup` calls `loader.build_model()` and then streams
//! per-layer tensors out to shards. That works for a dense model and cannot
//! work for the checkpoints this is aimed at: a 744 GB GGUF has to fit in
//! the coordinator's 121 GB before any shard sees a byte.
//!
//! `plan_only` is the fix in the same shape the converter already uses --
//! `convert::hub` plans a whole 756 GB output from SafeTensors headers
//! without downloading a shard. Here the metadata is already mmapped, so
//! the plan costs a header walk and no tensor reads at all.

mod common;

use llama_rs::model::ModelLoader;

/// The plan must describe every layer without reading any tensor data.
#[test]
fn a_plan_describes_every_layer_without_building_the_model() {
    let (_dir, path) = common::write_tiny_moe_gguf();

    let plan = ModelLoader::plan_only(&path).expect("a valid GGUF must plan");

    assert_eq!(
        plan.layers.len(),
        plan.config.num_layers,
        "the plan must cover every layer the config declares"
    );
    assert!(
        plan.layers.iter().all(|l| l.bytes > 0),
        "a layer with no bytes means its tensors were not attributed to it, \
         which would make any size-balanced partition meaningless: {:?}",
        plan.layers
    );
    assert!(
        plan.shared_bytes > 0,
        "token embedding, final norm and output projection stay on the \
         coordinator and must be accounted for"
    );
}

/// Every tensor must land somewhere. A tensor attributed to no layer and not
/// counted as shared is a tensor the partition will not plan for -- and the
/// failure mode is a shard that silently lacks a weight, which is exactly
/// how the existing `send_layers` drops MoE experts today.
#[test]
fn every_tensor_is_accounted_for_exactly_once() {
    let (_dir, path) = common::write_tiny_moe_gguf();

    let plan = ModelLoader::plan_only(&path).unwrap();
    let gguf = llama_rs::gguf::GgufFile::open(&path).unwrap();

    let total_on_disk: u64 = gguf.data.tensors.iter().map(|t| t.data_size() as u64).sum();
    let planned: u64 = plan.layers.iter().map(|l| l.bytes).sum::<u64>() + plan.shared_bytes;

    assert_eq!(
        planned, total_on_disk,
        "the plan's bytes must equal the file's bytes; a shortfall is a \
         tensor nobody will ship, a surplus is one counted twice"
    );

    let planned_count: usize =
        plan.layers.iter().map(|l| l.tensors).sum::<usize>() + plan.shared_tensors;
    assert_eq!(
        planned_count,
        gguf.data.tensors.len(),
        "every tensor must be attributed exactly once"
    );
}

/// MoE expert tensors must be attributed to their layer.
///
/// This is the property that makes the plan usable for the models this
/// exists for: experts are ~99% of a MoE layer's bytes, and a planner that
/// silently omitted them would partition on the ~1% that is attention and
/// produce wildly unbalanced shards.
#[test]
fn expert_tensors_count_toward_their_layer() {
    let (_dir, path) = common::write_tiny_moe_gguf();

    let plan = ModelLoader::plan_only(&path).unwrap();
    let gguf = llama_rs::gguf::GgufFile::open(&path).unwrap();

    let expert_bytes: u64 = gguf
        .data
        .tensors
        .iter()
        .filter(|t| t.name.contains("_exps.") || t.name.contains(".ffn_gate_inp"))
        .map(|t| t.data_size() as u64)
        .sum();
    assert!(
        expert_bytes > 0,
        "fixture has no MoE tensors; this test would prove nothing"
    );

    let layer_bytes: u64 = plan.layers.iter().map(|l| l.bytes).sum();
    assert!(
        layer_bytes >= expert_bytes,
        "layer bytes {layer_bytes} exclude the {expert_bytes} bytes of expert \
         weights; the partition would be planned on attention alone"
    );
}

/// The partition over a REAL model file is contiguous and covers every
/// layer.
///
/// Byte-balancing itself is checked as a unit test against synthetic skewed
/// sizes (`plan_tests::the_partition_follows_bytes_not_layer_count`): this
/// fixture's layers are near-uniform, so bytes and counts agree and nothing
/// here could tell a byte split from a count split.
#[test]
fn the_partition_of_a_real_model_is_contiguous_and_total() {
    let (_dir, path) = common::write_tiny_moe_gguf();
    let plan = ModelLoader::plan_only(&path).unwrap();

    let ranges = plan.partition(2);
    assert_eq!(ranges.len(), 2);
    assert_eq!(
        ranges[0].start, 0,
        "the partition must start at the first layer"
    );
    assert_eq!(
        ranges.last().unwrap().end,
        plan.config.num_layers,
        "the partition must end at the last layer"
    );
    for w in ranges.windows(2) {
        assert_eq!(
            w[0].end, w[1].start,
            "ranges must be contiguous and non-overlapping: {ranges:?}"
        );
    }

    // Asking for more parts than layers must not produce empty stages: a
    // shard assigned zero layers is a node that does nothing but add a
    // network hop.
    let over = plan.partition(plan.config.num_layers + 5);
    assert!(
        over.iter().all(|r| r.end > r.start),
        "empty stages in {over:?}"
    );
    assert!(
        over.len() <= plan.config.num_layers,
        "more stages than layers: {over:?}"
    );
}

/// A file the loader cannot understand must fail at plan time, not later.
#[test]
fn an_unreadable_model_fails_to_plan() {
    let dir = tempfile::TempDir::new().unwrap();
    let path = dir.path().join("not.gguf");
    std::fs::write(&path, b"definitely not a GGUF").unwrap();
    assert!(ModelLoader::plan_only(&path).is_err());
}

/// `kind_name` is what the distributed coordinator keys on to refuse a layer
/// it cannot carry. If a MoE layer reported itself as `dense-ffn`, the guard
/// would wave it through and its expert weights would be dropped -- the
/// failure the guard exists to prevent.
#[test]
fn a_real_moe_layer_reports_itself_as_moe() {
    let (_dir, path) = common::write_tiny_moe_gguf();
    let model = ModelLoader::load(&path).unwrap().build_model().unwrap();

    let kinds: Vec<(&str, &str)> = model.layers().iter().map(|l| l.kind_name()).collect();
    assert!(!kinds.is_empty(), "fixture has no layers");
    assert!(
        kinds.iter().any(|(_, ffn)| *ffn == "moe"),
        "the MoE fixture reported no MoE layer, so the coordinator's guard \
         would let it through: {kinds:?}"
    );
    assert!(
        kinds.iter().all(|(attn, _)| *attn == "full-attention"),
        "unexpected attention kind in the fixture: {kinds:?}"
    );

    // The guard permits exactly full-attention/dense-ffn. Anything this
    // fixture contains beyond that must be refused by it.
    let refused = kinds
        .iter()
        .filter(|(a, f)| *a != "full-attention" || *f != "dense-ffn")
        .count();
    assert!(
        refused > 0,
        "nothing in this fixture would be refused, so it cannot exercise the \
         guard at all"
    );
}

/// Loading a model in pieces must produce exactly what loading it whole does.
///
/// A shard loads `build_layers(range)`; the coordinator loads
/// `build_head_and_tail()`. If either diverged from `build_model`, a
/// distributed run would compute a different model than a single-node run,
/// and nothing structural would notice. So the pieces are compared against
/// the whole, byte for byte where the data is reachable.
#[test]
fn layers_and_head_tail_loaded_in_pieces_match_the_whole_model() {
    let (_dir, path) = common::write_tiny_moe_gguf();

    let whole = ModelLoader::load(&path).unwrap().build_model().unwrap();
    let loader = ModelLoader::load(&path).unwrap();
    let n = loader.config().num_layers;

    // Layers, in two halves, as a two-shard pipeline would take them.
    let mid = n / 2;
    let mut pieces = loader.build_layers(0..mid).unwrap();
    pieces.extend(loader.build_layers(mid..n).unwrap());
    assert_eq!(pieces.len(), whole.layers().len());
    for (a, b) in pieces.iter().zip(whole.layers()) {
        assert_eq!(a.layer_idx, b.layer_idx);
        assert_eq!(
            a.kind_name(),
            b.kind_name(),
            "layer {} differs in kind between piecewise and whole load",
            a.layer_idx
        );
    }

    // Head and tail.
    let ht = loader.build_head_and_tail().unwrap();
    assert_eq!(
        ht.token_embedding.data(),
        whole.token_embedding().data(),
        "token embedding differs"
    );
    assert_eq!(
        ht.output.weight.data(),
        whole.output().weight.data(),
        "output projection differs"
    );
}

/// A range past the end must be an error, not a partial success. A shard
/// configured for `26..52` of a 40-layer model must not quietly build 14
/// layers and report success.
#[test]
fn a_layer_range_past_the_end_is_refused() {
    let (_dir, path) = common::write_tiny_moe_gguf();
    let loader = ModelLoader::load(&path).unwrap();
    let n = loader.config().num_layers;
    let err = loader
        .build_layers(0..n + 1)
        .expect_err("a range past the last layer must be refused");
    assert!(
        err.to_string().contains("exceeds"),
        "the error must say the range exceeds the model: {err}"
    );
}
