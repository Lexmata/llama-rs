//! CAI-46: block-scaled FP8 (`F8_E4M3` + `*.weight_scale_inv`) weight
//! loading end to end, from a real SafeTensors directory through
//! `SafeTensorsLoader`.
//!
//! The unit tests in `src/safetensors/fp8.rs` pin the arithmetic; these
//! pin the wiring — that a checkpoint containing FP8 tensors opens at all,
//! that the dequantized tensor lands as BF16 with the GGML-swapped shape,
//! that each fused MoE expert gets its OWN scale grid, and that the three
//! refusal paths (missing companion, foreign companion, foreign scheme)
//! produce messages that name what is wrong.

mod common;

use llama_rs::model::ModelSource;
use llama_rs::safetensors::SafeTensorsLoader;
use llama_rs::tensor::DType;

use common::{StEntry, st_fp8_block_scaled, write_mixed_safetensors};

/// A 320x256 weight over 128x128 blocks: a [3, 2] scale grid whose last
/// row-block is a genuine 64-row PARTIAL EDGE TILE (320 = 2*128 + 64), at
/// the real DeepSeek block geometry rather than the fixture's 3x3.
const DENSE_ROWS: usize = 320;
const DENSE_COLS: usize = 256;
const DENSE_BLOCK: [usize; 2] = [128, 128];

/// Minimal single-layer llama-shaped directory carrying one FP8 attention
/// projection. `quant` becomes `config.json`'s `quantization_config` and
/// `entries` is written verbatim, so each refusal test perturbs exactly
/// one thing.
fn write_dense_fp8_dir(dir: &std::path::Path, quant: serde_json::Value, entries: Vec<StEntry>) {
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

/// The FP8 q_proj plus its companion, as `write_mixed_safetensors` entries.
fn dense_fp8_entries(seed: u32) -> (Vec<StEntry>, Vec<f32>) {
    let (fp8, scale_bytes, scale_shape, expected) =
        st_fp8_block_scaled(DENSE_ROWS, DENSE_COLS, DENSE_BLOCK, seed);
    assert_eq!(scale_shape, vec![3, 2], "320x256 over 128x128 ceil-divides");
    let entries = vec![
        (
            "model.layers.0.self_attn.q_proj.weight".to_string(),
            vec![DENSE_ROWS, DENSE_COLS],
            "F8_E4M3",
            fp8,
        ),
        (
            "model.layers.0.self_attn.q_proj.weight_scale_inv".to_string(),
            scale_shape,
            "F32",
            scale_bytes,
        ),
    ];
    (entries, expected)
}

fn fp8_quant_config() -> serde_json::Value {
    serde_json::json!({
        "activation_scheme": "dynamic",
        "fmt": "e4m3",
        "quant_method": "fp8",
        "weight_block_size": DENSE_BLOCK,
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

/// The end-to-end happy path, including the partial edge tile: an FP8
/// weight loads as BF16, with the GGML `[in, out]` shape swap applied to
/// the metadata only, and every element bit-exactly equal to
/// `fp8_value * scale_inv[tile]`.
#[test]
fn dense_fp8_weight_loads_as_bf16_with_partial_tail_tile() {
    let dir = tempfile::TempDir::new().unwrap();
    let (entries, expected) = dense_fp8_entries(3);
    write_dense_fp8_dir(dir.path(), fp8_quant_config(), entries);

    let loader = SafeTensorsLoader::load(dir.path()).unwrap();
    let tensor = loader.load_tensor("blk.0.attn_q.weight").unwrap();

    assert_eq!(tensor.dtype(), DType::BF16);
    // Stored PyTorch [out, in] = [320, 256] -> GGML [in, out] = [256, 320].
    // If the scale grid had been built from the swapped shape instead, the
    // companion's [3, 2] shape would not have matched a [2, 3] grid and
    // this load would have failed outright.
    assert_eq!(tensor.shape(), &[DENSE_COLS, DENSE_ROWS]);
    assert_eq!(tensor.data().len(), DENSE_ROWS * DENSE_COLS * 2);

    let got = bf16_bytes_to_f32(tensor.data());
    // Every fixture value and scale is an exact binary fraction, so the
    // BF16 narrowing is lossless and this is exact equality.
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

    // Spot-check inside the 64-row tail tile specifically, so a regression
    // that only breaks the edge case still names it.
    let tail = (DENSE_ROWS - 1) * DENSE_COLS + (DENSE_COLS - 1);
    assert_eq!(got[tail], expected[tail], "last element of the tail tile");
}

/// A weight with no companion at all: refused by name, naming both
/// tensors.
#[test]
fn missing_scale_companion_is_refused() {
    let dir = tempfile::TempDir::new().unwrap();
    let (mut entries, _) = dense_fp8_entries(1);
    entries.retain(|(name, ..)| !name.ends_with("_scale_inv"));
    write_dense_fp8_dir(dir.path(), fp8_quant_config(), entries);

    let loader = SafeTensorsLoader::load(dir.path()).unwrap();
    let err = loader.load_tensor("blk.0.attn_q.weight").unwrap_err();
    let msg = err.to_string();
    assert!(
        msg.contains("model.layers.0.self_attn.q_proj.weight_scale_inv") && msg.contains("F8_E4M3"),
        "error must name the missing companion, got: {msg}"
    );
}

/// A 1-D F8_E4M3 tensor. Block-scale FP8 is a 2-D weight scheme, and the
/// `NotTwoDimensional` guard is the only `Fp8Error` variant with no other
/// coverage: deleting the rank check leaves every other test green, because
/// nothing else in the suite writes a non-2-D FP8 tensor. A norm weight is
/// the realistic shape for this — it is exactly what a checkpoint that
/// quantized too eagerly would produce.
#[test]
fn one_dimensional_fp8_tensor_is_refused() {
    let dir = tempfile::TempDir::new().unwrap();
    let (mut entries, _) = dense_fp8_entries(7);
    entries.push((
        "model.layers.0.input_layernorm.weight".to_string(),
        vec![DENSE_COLS],
        "F8_E4M3",
        vec![0x38u8; DENSE_COLS],
    ));
    write_dense_fp8_dir(dir.path(), fp8_quant_config(), entries);

    let loader = SafeTensorsLoader::load(dir.path()).unwrap();
    let msg = loader
        .load_tensor("blk.0.attn_norm.weight")
        .unwrap_err()
        .to_string();
    assert!(
        msg.contains("input_layernorm.weight") && msg.contains("2-D"),
        "error must name the tensor and say the scheme is 2-D, got: {msg}"
    );

    // The 2-D weights in the same checkpoint still load, so the rejection
    // above is specific to rank and not a blanket failure of the fixture.
    assert!(loader.load_tensor("blk.0.attn_q.weight").is_ok());
}

/// GLM-4.5-FP8 / GLM-4.6-FP8 ship channel-wise `weight_scale` companions
/// (llm-compressor / compressed-tensors) rather than `weight_scale_inv`.
/// A config that doesn't declare the scheme still has to be refused by
/// name at the tensor level, not as a shape mismatch.
#[test]
fn foreign_channel_wise_companion_is_named() {
    let dir = tempfile::TempDir::new().unwrap();
    let (mut entries, _) = dense_fp8_entries(2);
    entries.retain(|(name, ..)| !name.ends_with("_scale_inv"));
    entries.push((
        "model.layers.0.self_attn.q_proj.weight_scale".to_string(),
        vec![DENSE_ROWS, 1],
        "F32",
        vec![0u8; DENSE_ROWS * 4],
    ));
    write_dense_fp8_dir(dir.path(), fp8_quant_config(), entries);

    let loader = SafeTensorsLoader::load(dir.path()).unwrap();
    let msg = loader
        .load_tensor("blk.0.attn_q.weight")
        .unwrap_err()
        .to_string();
    assert!(
        msg.contains("compressed-tensors") && msg.contains("weight_scale"),
        "error must name the scheme it found, got: {msg}"
    );
}

/// A scale grid of the wrong shape (here: the ceiling division forgotten,
/// [2, 2] where [3, 2] is required) must be a clean, specific error.
#[test]
fn scale_grid_shape_mismatch_is_refused() {
    let dir = tempfile::TempDir::new().unwrap();
    let (mut entries, _) = dense_fp8_entries(4);
    entries.retain(|(name, ..)| !name.ends_with("_scale_inv"));
    entries.push((
        "model.layers.0.self_attn.q_proj.weight_scale_inv".to_string(),
        vec![2, 2],
        "F32",
        (0..4).flat_map(|_| 1.0f32.to_le_bytes()).collect(),
    ));
    write_dense_fp8_dir(dir.path(), fp8_quant_config(), entries);

    let loader = SafeTensorsLoader::load(dir.path()).unwrap();
    let msg = loader
        .load_tensor("blk.0.attn_q.weight")
        .unwrap_err()
        .to_string();
    assert!(
        msg.contains("[3, 2]") && msg.contains("[2, 2]"),
        "error must state both the required and the found grid, got: {msg}"
    );
}

/// A config declaring a scheme this loader does not implement is refused
/// before a single tensor is read, rather than tens of gigabytes in.
#[test]
fn foreign_quant_method_fails_fast_at_load() {
    let dir = tempfile::TempDir::new().unwrap();
    let (entries, _) = dense_fp8_entries(5);
    write_dense_fp8_dir(
        dir.path(),
        serde_json::json!({
            "quant_method": "compressed-tensors",
            "format": "float-quantized",
        }),
        entries,
    );

    let msg = SafeTensorsLoader::load(dir.path())
        .err()
        .expect("load must fail")
        .to_string();
    assert!(
        msg.contains("compressed-tensors") && msg.contains("quant_method"),
        "error must name the declared scheme, got: {msg}"
    );
}

#[test]
fn foreign_float_format_fails_fast_at_load() {
    let dir = tempfile::TempDir::new().unwrap();
    let (entries, _) = dense_fp8_entries(6);
    write_dense_fp8_dir(
        dir.path(),
        serde_json::json!({ "quant_method": "fp8", "fmt": "e5m2" }),
        entries,
    );

    let msg = SafeTensorsLoader::load(dir.path())
        .err()
        .expect("load must fail")
        .to_string();
    assert!(msg.contains("e5m2"), "error must name the format: {msg}");
}

/// Fused MoE: `load_batched_expert_tensor` concatenates raw bytes across
/// experts, so FP8 must be dequantized PER EXPERT — each expert has its
/// own independent scale grid. The fixture seeds every expert's scales
/// differently, so reusing one expert's grid for another would produce
/// wrong values here rather than passing by luck.
#[test]
fn fused_moe_experts_keep_their_own_scale_grids() {
    let (dir, path) = common::write_tiny_fp8_moe_safetensors();
    let _keep = dir;

    let loader = SafeTensorsLoader::load(&path).unwrap();
    let n_experts = loader.config().num_experts;
    assert!(n_experts >= 2, "need >1 expert to detect a scale bleed");

    for (proj, internal) in [
        ("gate", "blk.0.ffn_gate_exps.weight"),
        ("up", "blk.0.ffn_up_exps.weight"),
        ("down", "blk.0.ffn_down_exps.weight"),
    ] {
        let tensor = loader.load_tensor(internal).unwrap();
        assert_eq!(tensor.dtype(), DType::BF16, "{internal}");

        let (rows, cols, _) = common::st_fp8_expert_params(0, 0, proj);
        // GGML ne-order: [in_dim, out_dim, n_experts]; bytes stay
        // expert-major in stored row-major order.
        assert_eq!(tensor.shape(), &[cols, rows, n_experts], "{internal}");

        let got = bf16_bytes_to_f32(tensor.data());
        let per_expert = rows * cols;
        assert_eq!(got.len(), per_expert * n_experts, "{internal}");

        for e in 0..n_experts {
            let (r, c, seed) = common::st_fp8_expert_params(0, e, proj);
            let (_, _, _, expected) = st_fp8_block_scaled(r, c, common::ST_FP8_BLOCK, seed);
            assert_eq!(
                &got[e * per_expert..(e + 1) * per_expert],
                expected.as_slice(),
                "{internal}: expert {e} did not use its own scale grid"
            );
        }
    }

    // The other experts really are distinguishable, so the assertion above
    // could have failed on a bleed.
    let gate = loader.load_tensor("blk.0.ffn_gate_exps.weight").unwrap();
    let vals = bf16_bytes_to_f32(gate.data());
    let per_expert = vals.len() / n_experts;
    assert_ne!(
        &vals[0..per_expert],
        &vals[per_expert..2 * per_expert],
        "fixture experts must differ or this test proves nothing"
    );
}

/// Enabling `--streaming` on an FP8 checkpoint is the headline scenario for
/// this whole feature -- a 756 GB DeepSeek-V3 FP8 checkpoint is exactly what
/// a user turns streaming on for -- and nothing exercised it.
///
/// `set_streaming` logs that FP8 experts "are dequantized eagerly to BF16
/// instead", so the contract this pins is that the model BUILDS. If the
/// warning is going to promise a fallback, the fallback has to happen;
/// otherwise the load dies on a message that says the opposite of what
/// occurred.
#[test]
fn streaming_on_an_fp8_checkpoint_falls_back_instead_of_failing() {
    let (dir, path) = common::write_tiny_fp8_moe_safetensors();
    let _keep = dir;

    let mut loader = SafeTensorsLoader::load(&path).unwrap();
    loader
        .set_streaming(llama_rs::model::streaming::StreamingConfig {
            enabled: true,
            ..Default::default()
        })
        .expect("the tiny fixture fits in RAM, so the budget guard must not fire");

    match llama_rs::model::deepseek::build_deepseek_model(&loader) {
        Ok(_) => {}
        Err(e) => panic!(
            "FP8 + streaming must fall back to eager BF16 experts, as \
             set_streaming's own warning promises; instead the build failed: {e}"
        ),
    }
}

/// An FP8 checkpoint with no `quantization_config` at all must fall back to
/// FP8_DEFAULT_BLOCK. Every other fixture writes the block explicitly, so
/// the loader's `None => FP8_DEFAULT_BLOCK` arm -- the one written for
/// exactly this case -- was free to rot: changing it to [1, 1] left the
/// suite green.
#[test]
fn absent_quantization_config_falls_back_to_the_default_block() {
    let dir = tempfile::TempDir::new().unwrap();
    let (entries, expected) = dense_fp8_entries(8);
    write_dense_fp8_dir(dir.path(), serde_json::Value::Null, entries);

    let loader = SafeTensorsLoader::load(dir.path()).unwrap();
    let tensor = loader.load_tensor("blk.0.attn_q.weight").unwrap();
    assert_eq!(tensor.dtype(), DType::BF16);
    assert_eq!(bf16_bytes_to_f32(tensor.data()), expected);
}

/// A later expert with rank 1 must be an error, not a panic.
///
/// Only expert 0's rank was validated. The per-expert check is
/// `shape[0] != out_dim || shape[1] != in_dim`, and `||` short-circuits on
/// the left, so an expert shaped `[out_dim]` matched the first comparison
/// and then indexed `shape[1]` out of bounds -- a panic on file-controlled
/// data, three lines before the ConfigError that should have caught it.
#[test]
fn a_rank_one_later_expert_is_an_error_not_a_panic() {
    const OUT: usize = 4;
    const IN: usize = 6;

    let dir = tempfile::TempDir::new().unwrap();
    let entries: Vec<StEntry> = vec![
        // Expert 0 is well formed and sets out_dim/in_dim for the batch.
        (
            "model.layers.0.mlp.experts.0.gate_proj.weight".to_string(),
            vec![OUT, IN],
            "BF16",
            vec![0u8; OUT * IN * 2],
        ),
        // Expert 1 is rank 1, and its single dim equals out_dim so the
        // short-circuiting first comparison does NOT catch it.
        (
            "model.layers.0.mlp.experts.1.gate_proj.weight".to_string(),
            vec![OUT],
            "BF16",
            vec![0u8; OUT * 2],
        ),
    ];

    std::fs::write(
        dir.path().join("config.json"),
        serde_json::json!({
            "model_type": "deepseek_v2",
            "hidden_size": IN,
            "intermediate_size": IN * 2,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "vocab_size": 8,
            "moe_intermediate_size": OUT,
            "n_routed_experts": 2,
            "num_experts_per_tok": 1,
            "first_k_dense_replace": 0,
            "moe_layer_freq": 1,
        })
        .to_string(),
    )
    .unwrap();
    write_mixed_safetensors(&dir.path().join("model.safetensors"), &entries);

    let loader = SafeTensorsLoader::load(dir.path()).unwrap();
    let Err(err) = loader.load_tensor("blk.0.ffn_gate_exps.weight") else {
        panic!("a rank-1 expert must be refused, not panic");
    };
    let msg = err.to_string();
    assert!(
        msg.contains("expected 2D") && msg.contains("experts.1"),
        "error must name the rank problem and the offending expert, got: {msg}"
    );
}

/// A damaged FP8 tensor must propagate, not read as "absent".
///
/// `try_load_tensor` was `load_tensor(name).ok()`, so every structured
/// `Fp8Error` collapsed to `None` and callers -- which treat `None` as "the
/// checkpoint does not have this" -- silently built a DIFFERENT model. The
/// DSA indexer probe degraded the layer to dense attention, `attn_q_a`
/// surfaced as a MissingTensor for a tensor the checkpoint plainly had, and
/// the whole `Fp8Error` taxonomy was unreachable through that path.
#[test]
fn a_damaged_fp8_tensor_propagates_rather_than_reading_as_absent() {
    let dir = tempfile::TempDir::new().unwrap();
    let (mut entries, _) = dense_fp8_entries(9);
    // Truncate the companion so the tensor is present but undecodable.
    for e in entries.iter_mut() {
        if e.0.ends_with("_scale_inv") {
            e.1 = vec![1, 1];
            e.3 = vec![0u8; 4];
        }
    }
    write_dense_fp8_dir(dir.path(), fp8_quant_config(), entries);
    let loader = SafeTensorsLoader::load(dir.path()).unwrap();

    // Absent stays Ok(None) ...
    assert!(
        loader
            .try_load_tensor("blk.0.does_not_exist.weight")
            .unwrap()
            .is_none(),
        "a genuinely absent tensor must still be Ok(None)"
    );

    // ... but present-and-broken is an Err naming the problem.
    let Err(err) = loader.try_load_tensor("blk.0.attn_q.weight") else {
        panic!("a damaged FP8 companion must not be reported as absent");
    };
    let msg = err.to_string();
    assert!(
        msg.contains("q_proj"),
        "error must name the offending tensor, got: {msg}"
    );
}
