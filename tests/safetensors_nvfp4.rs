//! CAI-61: NVFP4 (`U8` packed E2M1 + `*.weight_scale` + `*.weight_scale_2`)
//! weight loading end to end, from a real SafeTensors directory through
//! `SafeTensorsLoader`.
//!
//! The unit tests in `src/safetensors/nvfp4.rs` pin the arithmetic and the
//! nibble order; these pin the wiring — that a ModelOpt checkpoint opens at
//! all, that a packed weight lands as BF16 with the GGML-swapped shape and
//! the right values, that each fused MoE expert gets its OWN scale grid,
//! that a tensor in the `ignore` list still loads as plain BF16, that
//! streaming resolves NVFP4 experts lazily instead of silently falling back
//! to an eager dequantization of the whole checkpoint, and that the refusal
//! paths name what is wrong.

mod common;

use llama_rs::model::ModelSource;
use llama_rs::model::streaming::{CacheMode, StreamingConfig};
use llama_rs::safetensors::SafeTensorsLoader;
use llama_rs::tensor::DType;

use common::{
    ST_NVFP4_GROUP, StEntry, st_nvfp4_expert_params, st_nvfp4_packed, st_nvfp4_router_params,
    write_mixed_safetensors, write_tiny_nvfp4_moe_safetensors,
};

/// A 320x256 weight: 256 logical columns over group 16 gives 16 groups per
/// row and a [320, 16] scale grid. Deliberately not square, so a
/// transposed read of either the weight or the scale grid fails.
const DENSE_ROWS: usize = 320;
const DENSE_COLS: usize = 256;

/// Minimal single-layer llama-shaped directory carrying one NVFP4
/// attention projection. `quant` becomes `config.json`'s
/// `quantization_config` and `entries` is written verbatim, so each
/// refusal test perturbs exactly one thing.
fn write_dense_nvfp4_dir(dir: &std::path::Path, quant: serde_json::Value, entries: Vec<StEntry>) {
    let config = serde_json::json!({
        "model_type": "llama",
        "hidden_size": DENSE_COLS,
        "intermediate_size": DENSE_COLS * 2,
        "num_hidden_layers": 1,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "max_position_embeddings": 128,
        "rms_norm_eps": 1e-6,
        "vocab_size": 16,
        "quantization_config": quant,
    });
    std::fs::write(
        dir.join("config.json"),
        serde_json::to_string_pretty(&config).unwrap(),
    )
    .unwrap();
    write_mixed_safetensors(&dir.join("model.safetensors"), &entries);
}

/// The NVFP4 q_proj plus both companions, as `write_mixed_safetensors`
/// entries, with the exact expected dequantized values.
fn dense_nvfp4_entries(seed: u32) -> (Vec<StEntry>, Vec<f32>) {
    let fx = st_nvfp4_packed(DENSE_ROWS, DENSE_COLS, seed);
    assert_eq!(
        fx.block_scale_shape,
        vec![DENSE_ROWS, DENSE_COLS / ST_NVFP4_GROUP],
        "one scale per group of {ST_NVFP4_GROUP} along the input axis"
    );
    let entries = vec![
        (
            "model.layers.0.self_attn.q_proj.weight_scale".to_string(),
            fx.block_scale_shape,
            "F8_E4M3",
            fx.block_scales,
        ),
        (
            "model.layers.0.self_attn.q_proj.weight_scale_2".to_string(),
            vec![],
            "F32",
            fx.global_scale,
        ),
        (
            "model.layers.0.self_attn.q_proj.weight".to_string(),
            vec![DENSE_ROWS, DENSE_COLS / 2],
            "U8",
            fx.packed,
        ),
    ];
    (entries, fx.expected)
}

fn nvfp4_quant_config() -> serde_json::Value {
    serde_json::json!({
        "quant_method": "modelopt",
        "quant_algo": "NVFP4",
        "producer": {"name": "modelopt", "version": "0.45.0"},
        "config_groups": {
            "group_0": {
                "targets": ["Linear"],
                "weights": {
                    "num_bits": 4,
                    "type": "float",
                    "group_size": ST_NVFP4_GROUP,
                    "dynamic": false,
                    "symmetric": true
                },
                "input_activations": null,
                "output_activations": null
            }
        },
        "kv_cache_scheme": null,
        "ignore": ["lm_head"],
    })
}

fn bf16_bytes_to_f32(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| half::bf16::from_le_bytes([c[0], c[1]]).to_f32())
        .collect()
}

/// The load path: packed U8 in, BF16 out, GGML-swapped shape, exact values.
#[test]
fn dense_nvfp4_weight_loads_as_bf16_with_the_swapped_shape() {
    let dir = tempfile::TempDir::new().unwrap();
    let (entries, expected) = dense_nvfp4_entries(3);
    write_dense_nvfp4_dir(dir.path(), nvfp4_quant_config(), entries);

    let loader = SafeTensorsLoader::load(dir.path()).unwrap();
    let tensor = loader.load_tensor("blk.0.attn_q.weight").unwrap();

    assert_eq!(tensor.dtype(), DType::BF16);
    // Stored logical [out, in] = [320, 256] -> GGML [in, out] = [256, 320].
    // The scale grid is built from the UNSWAPPED shape; had the NVFP4
    // branch run after the 2-D swap, the [320, 16] companion would not
    // have matched and this load would have failed outright.
    assert_eq!(tensor.shape(), &[DENSE_COLS, DENSE_ROWS]);
    assert_eq!(tensor.data().len(), DENSE_ROWS * DENSE_COLS * 2);

    let got = bf16_bytes_to_f32(tensor.data());
    // Every E2M1 code point, block scale and the global scale in the
    // fixture is an exact binary fraction, so BF16 is lossless here and
    // this is exact equality rather than a tolerance.
    assert_eq!(got.len(), expected.len());
    for (i, (g, e)) in got.iter().zip(expected.iter()).enumerate() {
        assert_eq!(
            g,
            e,
            "element {i} (row {}, col {})",
            i / DENSE_COLS,
            i % DENSE_COLS
        );
    }
}

/// The smallest shape NVFP4 admits: ONE row of ONE group — 16 logical
/// columns, 8 packed bytes, a single block scale.
///
/// The test above already covers the 320x256 case, so repeating it here
/// would assert a strict subset of it. The degenerate shape is where an
/// off-by-one in the nibble loop is most likely and least likely to be
/// masked: there is no second row to average against, no second group to
/// make a stray scale index land somewhere plausible, and the last
/// high nibble of the last byte is simultaneously the first and last
/// element of the only group.
#[test]
fn a_single_group_row_decodes_exactly() {
    const ROWS: usize = 1;
    const COLS: usize = ST_NVFP4_GROUP;

    let dir = tempfile::TempDir::new().unwrap();
    let fx = st_nvfp4_packed(ROWS, COLS, 5);
    assert_eq!(fx.packed.len(), COLS / 2, "one packed byte per two columns");
    assert_eq!(fx.block_scale_shape, vec![ROWS, 1], "exactly one group");

    let entries: Vec<StEntry> = vec![
        (
            "model.layers.0.self_attn.q_proj.weight_scale".to_string(),
            fx.block_scale_shape,
            "F8_E4M3",
            fx.block_scales,
        ),
        (
            "model.layers.0.self_attn.q_proj.weight_scale_2".to_string(),
            vec![],
            "F32",
            fx.global_scale,
        ),
        (
            "model.layers.0.self_attn.q_proj.weight".to_string(),
            vec![ROWS, COLS / 2],
            "U8",
            fx.packed,
        ),
    ];
    write_dense_nvfp4_dir(dir.path(), nvfp4_quant_config(), entries);

    let loader = SafeTensorsLoader::load(dir.path()).unwrap();
    let tensor = loader.load_tensor("blk.0.attn_q.weight").unwrap();

    assert_eq!(tensor.dtype(), DType::BF16);
    assert_eq!(tensor.shape(), &[COLS, ROWS]);
    let got = bf16_bytes_to_f32(tensor.data());
    assert_eq!(
        got.len(),
        ROWS * COLS,
        "the decoded tensor must be twice as wide as the packed payload"
    );
    // Exact: every value in the fixture is a binary fraction, so a
    // dropped or duplicated nibble moves an element rather than rounding
    // it.
    assert_eq!(got, fx.expected);
}

/// A weight with the packed payload but no `_scale` is refused by name,
/// naming both tensors — never decoded as if the scale were 1.
#[test]
fn missing_block_scale_companion_is_refused() {
    let dir = tempfile::TempDir::new().unwrap();
    let (mut entries, _) = dense_nvfp4_entries(3);
    entries.retain(|(name, ..)| !name.ends_with("weight_scale"));
    write_dense_nvfp4_dir(dir.path(), nvfp4_quant_config(), entries);

    let loader = SafeTensorsLoader::load(dir.path()).unwrap();
    let err = loader.load_tensor("blk.0.attn_q.weight").unwrap_err();
    let msg = err.to_string();
    assert!(
        msg.contains("q_proj.weight") && msg.contains("q_proj.weight_scale"),
        "the error must name the weight and its missing companion: {msg}"
    );
}

/// Likewise for the per-tensor global scale.
#[test]
fn missing_global_scale_companion_is_refused() {
    let dir = tempfile::TempDir::new().unwrap();
    let (mut entries, _) = dense_nvfp4_entries(3);
    entries.retain(|(name, ..)| !name.ends_with("weight_scale_2"));
    write_dense_nvfp4_dir(dir.path(), nvfp4_quant_config(), entries);

    let loader = SafeTensorsLoader::load(dir.path()).unwrap();
    let err = loader.load_tensor("blk.0.attn_q.weight").unwrap_err();
    let msg = err.to_string();
    assert!(
        msg.contains("q_proj.weight_scale_2"),
        "the error must name the missing global scale: {msg}"
    );
}

/// A scale grid that does not match the weight's geometry is refused
/// rather than decoded against the wrong groups.
#[test]
fn a_mismatched_scale_grid_is_refused() {
    let dir = tempfile::TempDir::new().unwrap();
    let (mut entries, _) = dense_nvfp4_entries(3);
    for entry in &mut entries {
        if entry.0.ends_with("weight_scale") {
            // Transpose the grid: [320, 16] -> [16, 320], same element count.
            entry.1 = vec![DENSE_COLS / ST_NVFP4_GROUP, DENSE_ROWS];
        }
    }
    write_dense_nvfp4_dir(dir.path(), nvfp4_quant_config(), entries);

    let loader = SafeTensorsLoader::load(dir.path()).unwrap();
    let err = loader.load_tensor("blk.0.attn_q.weight").unwrap_err();
    let msg = err.to_string();
    // The message must be actionable: which tensor, what grid was needed,
    // what the companion actually declared.
    assert!(
        msg.contains("q_proj.weight") && msg.contains("[320, 16]") && msg.contains("[16, 320]"),
        "the error must name the tensor and both the expected and actual \
         scale-grid shapes: {msg}"
    );
}

/// A group size this module does not implement fails at load, by name,
/// rather than decoding into noise against 16-element groups.
#[test]
fn a_foreign_group_size_fails_fast_at_load() {
    let dir = tempfile::TempDir::new().unwrap();
    let (entries, _) = dense_nvfp4_entries(3);
    let mut quant = nvfp4_quant_config();
    quant["config_groups"]["group_0"]["weights"]["group_size"] = serde_json::json!(32);
    write_dense_nvfp4_dir(dir.path(), quant, entries);

    let msg = match SafeTensorsLoader::load(dir.path()) {
        Ok(_) => panic!("a group size other than {ST_NVFP4_GROUP} must be refused"),
        Err(e) => e.to_string(),
    };
    // Both numbers, not either-or: `contains("group")` alone passed on
    // any grouping-related message, including one raised before anything
    // looked at the group size at all.
    assert!(
        msg.contains("32"),
        "the error must name the unsupported group size it found: {msg}"
    );
    assert!(
        msg.contains(&ST_NVFP4_GROUP.to_string()),
        "the error must name the group size that IS supported: {msg}"
    );
}

/// A quantization algorithm this module does not implement fails at load
/// rather than being decoded as NVFP4.
#[test]
fn a_foreign_quant_algo_fails_fast_at_load() {
    let dir = tempfile::TempDir::new().unwrap();
    let (entries, _) = dense_nvfp4_entries(3);
    let mut quant = nvfp4_quant_config();
    quant["quant_algo"] = serde_json::json!("INT4_AWQ");
    write_dense_nvfp4_dir(dir.path(), quant, entries);

    let msg = match SafeTensorsLoader::load(dir.path()) {
        Ok(_) => panic!("a quant_algo this module does not implement must be refused"),
        Err(e) => e.to_string(),
    };
    assert!(
        msg.contains("INT4_AWQ") || msg.contains("NVFP4"),
        "the error must name the scheme it will not decode: {msg}"
    );
}

/// Each fused MoE expert must be decoded against its OWN scale grid and
/// global scale. One shared grid across the batch would still produce a
/// plausibly-shaped tensor, so this compares every expert's slice against
/// values recomputed per expert.
#[test]
fn fused_moe_experts_keep_their_own_scales() {
    let (dir, path) = write_tiny_nvfp4_moe_safetensors();
    let _keep = dir;

    let loader = SafeTensorsLoader::load(&path).unwrap();
    let fused = loader.load_tensor("blk.0.ffn_gate_exps.weight").unwrap();
    assert_eq!(fused.dtype(), DType::BF16);

    let got = bf16_bytes_to_f32(fused.data());
    let (rows, cols, _) = st_nvfp4_expert_params(0, 0, "gate");
    let per_expert = rows * cols;
    assert_eq!(
        got.len() % per_expert,
        0,
        "the fused tensor must be a whole number of experts"
    );
    let n_experts = got.len() / per_expert;
    assert!(
        n_experts >= 2,
        "need several experts to catch a shared grid"
    );

    for expert in 0..n_experts {
        let (r, c, seed) = st_nvfp4_expert_params(0, expert, "gate");
        let expected = st_nvfp4_packed(r, c, seed).expected;
        let slice = &got[expert * per_expert..(expert + 1) * per_expert];
        assert_eq!(
            slice,
            expected.as_slice(),
            "expert {expert} decoded against the wrong scales"
        );
    }
}

/// The fixture must actually distinguish experts and rows, or the tests
/// built on it cannot fail.
///
/// This is not hypothetical: with an 8-entry nibble table and a 4-entry
/// scale table, the per-expert seed stride of 1000 and the 256-wide row
/// both divided the table lengths, so every expert and every row came out
/// byte-identical. `fused_moe_experts_keep_their_own_scales` passed
/// against a loader that used expert 0's grid for all of them.
#[test]
fn the_fixture_generates_distinct_experts_and_rows() {
    let (r0, c0, s0) = st_nvfp4_expert_params(0, 0, "gate");
    let (_, _, s1) = st_nvfp4_expert_params(0, 1, "gate");
    let e0 = st_nvfp4_packed(r0, c0, s0);
    let e1 = st_nvfp4_packed(r0, c0, s1);
    assert_ne!(
        e0.packed, e1.packed,
        "adjacent experts must not share a packed payload"
    );
    assert_ne!(
        e0.block_scales, e1.block_scales,
        "adjacent experts must not share a scale grid"
    );

    // And rows within one tensor must differ, or a dequantizer that reads
    // row 0 for every row would pass.
    let fx = st_nvfp4_packed(DENSE_ROWS, DENSE_COLS, 3);
    let packed_row = DENSE_COLS / 2;
    assert_ne!(
        &fx.packed[..packed_row],
        &fx.packed[packed_row..2 * packed_row],
        "rows 0 and 1 must not be byte-identical"
    );
    let groups = DENSE_COLS / ST_NVFP4_GROUP;
    assert_ne!(
        &fx.block_scales[..groups],
        &fx.block_scales[groups..2 * groups],
        "rows 0 and 1 must not share a scale run"
    );
}

/// A tensor ModelOpt left unquantized (in `ignore`, no companions) must
/// load through the ordinary path. Quantization is decided per tensor from
/// the header dtype and the companions, never from the glob list.
#[test]
fn an_unquantized_tensor_in_the_same_checkpoint_still_loads() {
    let (dir, path) = write_tiny_nvfp4_moe_safetensors();
    let _keep = dir;

    let loader = SafeTensorsLoader::load(&path).unwrap();
    // The router is F32 in the fixture, as it is in the real export.
    let gate = loader.load_tensor("blk.0.ffn_gate_inp.weight").unwrap();

    // `assert_ne!(len, 0)` was the whole assertion here, and an F32
    // router mistakenly run through the NVFP4 decoder satisfies it too:
    // it would come back BF16, half as long, and full of nonsense.
    // Pin the dtype, the shape and the values instead.
    let (rows, cols, expected) = st_nvfp4_router_params(0);
    assert_eq!(
        gate.dtype(),
        DType::F32,
        "a tensor with no companions must not be routed through the NVFP4 decoder"
    );
    // Stored PyTorch [out=n_experts, in=hidden] -> GGML [in, out].
    assert_eq!(gate.shape(), &[cols, rows]);
    let got = gate.as_f32().unwrap();
    assert_eq!(got.len(), rows * cols);
    // Byte-for-byte the F32 the fixture wrote: the load path for an
    // unquantized tensor is a reinterpretation, not a conversion.
    assert_eq!(got, expected.as_slice());
}

/// A config declaring NVFP4 over an FP8 payload is a disagreement between
/// the config and the weights, and must be refused rather than decoded
/// against a guessed block size.
#[test]
fn an_nvfp4_config_over_an_fp8_payload_is_refused() {
    let dir = tempfile::TempDir::new().unwrap();
    // One F8_E4M3 weight with its FP8-style companion, and no U8 anywhere,
    // under a config that claims NVFP4.
    let rows = 8usize;
    let cols = 8usize;
    let entries: Vec<StEntry> = vec![
        (
            "model.layers.0.self_attn.q_proj.weight_scale_inv".to_string(),
            vec![1, 1],
            "F32",
            1.0f32.to_le_bytes().to_vec(),
        ),
        (
            "model.layers.0.self_attn.q_proj.weight".to_string(),
            vec![rows, cols],
            "F8_E4M3",
            vec![0x38u8; rows * cols],
        ),
    ];
    write_dense_nvfp4_dir(dir.path(), nvfp4_quant_config(), entries);

    let msg = match SafeTensorsLoader::load(dir.path()) {
        Ok(_) => panic!("an NVFP4 config over FP8 weights must be refused"),
        Err(e) => e.to_string(),
    };
    assert!(
        msg.contains("F8_E4M3") && msg.contains("NVFP4"),
        "the error must name both the payload and the declared scheme: {msg}"
    );
}

/// The whole point of the streaming path for NVFP4: experts resolve lazily
/// and are dequantized per fetch. Falling back to an eager BF16
/// dequantization of the whole checkpoint — what the FP8 path does — would
/// defeat streaming on a 182 GB model, so a build that quietly did that is
/// a bug, not a graceful degradation.
#[test]
fn streaming_resolves_nvfp4_experts_lazily() {
    let (dir, path) = write_tiny_nvfp4_moe_safetensors();
    let _keep = dir;

    let mut loader = SafeTensorsLoader::load(&path).unwrap();
    loader
        .set_streaming(StreamingConfig {
            enabled: true,
            // The LRU cache needs an explicit cap; the whole fixture is a
            // few KiB, so this never evicts and the fetch below is a hit.
            budget_bytes: Some(16 * 1024 * 1024),
            ..Default::default()
        })
        .expect("the tiny fixture fits in RAM, so the budget guard must not fire");

    let store = loader
        .expert_store()
        .expect("streaming an NVFP4 checkpoint must build an expert store, not fall back");

    // Building registers each layer's expert specs with the store.
    llama_rs::model::deepseek::build_deepseek_model(&loader)
        .expect("an NVFP4 checkpoint must build with streaming enabled");

    // A lazily fetched expert must dequantize to exactly the eager values.
    let (rows, cols, seed) = st_nvfp4_expert_params(0, 0, "gate");
    let expected = st_nvfp4_packed(rows, cols, seed).expected;
    let fetched = store
        .get_many(0, &[0])
        .expect("fetching a streamed NVFP4 expert");
    let gate = &fetched[0].expert.gate_proj;
    assert_eq!(
        gate.dtype(),
        DType::BF16,
        "a streamed NVFP4 expert must arrive dequantized"
    );
    assert_eq!(
        bf16_bytes_to_f32(gate.data()),
        expected,
        "a streamed expert must dequantize to the same values as the eager path"
    );
    // And it really was read from the packed payload, not a pre-expanded
    // BF16 copy of the whole checkpoint.
    assert_eq!(gate.data().len(), rows * cols * 2);
}

/// The positive twin of `ExpertStore`'s ViewOnly refusal: that refusal
/// calls itself "unreachable in practice" because `set_streaming`
/// upgrades the cache mode first. This is the test that makes the claim
/// true — without it, a regression turns an unreachable branch into the
/// error every NVFP4 user with `--streaming-cache off` hits.
#[test]
fn nvfp4_view_only_streaming_is_upgraded_to_lru() {
    let (dir, path) = write_tiny_nvfp4_moe_safetensors();
    let _keep = dir;

    let mut loader = SafeTensorsLoader::load(&path).unwrap();
    loader
        .set_streaming(StreamingConfig {
            enabled: true,
            cache: CacheMode::ViewOnly,
            // Explicitly none: the upgrade has to survive the absence of a
            // budget, which is exactly how `--streaming-cache off` is
            // spelled on the command line.
            budget_bytes: None,
            ..Default::default()
        })
        .expect("upgrading the cache mode is not a failure");

    assert_eq!(
        loader.streaming_config().cache,
        CacheMode::Lru,
        "packed NVFP4 experts cannot be handed out as zero-copy views, so \
         ViewOnly must be upgraded rather than accepted"
    );
    assert!(
        loader.streaming_config().enabled,
        "the upgrade must keep streaming on, not silently disable it the way \
         the FP8 fallback does"
    );
    let store = loader
        .expert_store()
        .expect("an upgraded config must still build a store");
    // And the upgraded mode is what the store actually validates against:
    // an LRU store with no budget refuses rather than streaming unbounded.
    assert!(
        store.validate_budget(1).is_err(),
        "the store must have been built in LRU mode, which requires a budget"
    );
}

/// A checkpoint that DECLARES NVFP4 yields no streaming spec for a packed
/// weight whose companion is damaged — unconditionally, not because
/// `SafeTensorsDtype::to_dtype()` happens to return `None` for `U8`.
///
/// The old code fell through to `ShardedSafeTensors::tensor_spec` when the
/// NVFP4 path declined, which was safe only by way of that dtype table in
/// another module. Were `U8` ever given a `to_dtype()` mapping, the
/// fallthrough would describe packed FP4 nibbles as a decoded dtype and
/// the streaming layer would serve silently wrong experts.
#[test]
fn a_declared_nvfp4_weight_with_a_damaged_companion_has_no_streaming_spec() {
    // Control: intact, and the spec that comes back is the NVFP4 one.
    let intact = tempfile::TempDir::new().unwrap();
    let (entries, _) = dense_nvfp4_entries(9);
    write_dense_nvfp4_dir(intact.path(), nvfp4_quant_config(), entries);
    let spec = SafeTensorsLoader::load(intact.path())
        .unwrap()
        .try_tensor_spec("blk.0.attn_q.weight")
        .expect("an intact NVFP4 weight is streamable");
    assert!(
        spec.nvfp4.is_some(),
        "a declared-NVFP4 weight must only ever be streamed through the NVFP4 \
         path, never as a plain tensor"
    );

    // Damaged: the scale grid is transposed, so `resolve_companion_headers`
    // refuses. There must be no spec at all — not a plain one.
    let damaged = tempfile::TempDir::new().unwrap();
    let (mut entries, _) = dense_nvfp4_entries(9);
    for entry in &mut entries {
        if entry.0.ends_with("weight_scale") {
            entry.1 = vec![DENSE_COLS / ST_NVFP4_GROUP, DENSE_ROWS];
        }
    }
    write_dense_nvfp4_dir(damaged.path(), nvfp4_quant_config(), entries);
    assert!(
        SafeTensorsLoader::load(damaged.path())
            .unwrap()
            .try_tensor_spec("blk.0.attn_q.weight")
            .is_none(),
        "a packed NVFP4 payload whose companion does not validate must not be \
         streamable by any route"
    );
}
