//! DeepSeek-V4.1-Flash SafeTensors: MXFP8 projections (CAI-69).
//!
//! V4.1 does not use DeepSeek-V3's block-FP8 convention. Measured on the real
//! release (`deepseek-ai/DeepSeek-V4.1-Flash`, 48 shards):
//!
//! ```text
//! layers.0.attn.wq_a.weight  [1280, 5120] F8_E4M3
//! layers.0.attn.wq_a.scale   [40, 160]    F8_E8M0   (1280/40 = 32, 5120/160 = 32)
//! ```
//!
//! So: the companion replaces the `.weight` suffix with `.scale` rather than
//! appending `_scale_inv`, the scales are UE8M0 exponents rather than F32
//! multipliers, and the tiling is 32x32. A loader that assumed the V3
//! convention refused the real checkpoint outright:
//!
//! ```text
//! layers.0.attn.wq_a.weight is stored F8_E4M3 but its block-scale companion
//! layers.0.attn.wq_a.weight_scale_inv is not present in this checkpoint
//! ```
//!
//! These tests pin the V4.1 arm against that geometry on a tiny fixture.

mod common;

use llama_rs::model::ModelSource;
use llama_rs::safetensors::SafeTensorsLoader;
use llama_rs::tensor::DType;

use common::{StEntry, write_mixed_safetensors};

/// 32x32 MXFP8 tiling, with more than one tile in each direction so a
/// transposed scale grid cannot pass by symmetry.
const ROWS: usize = 64;
const COLS: usize = 96;
const TILE: usize = 32;

/// UE8M0 byte for 2^0 == 1.0. The format stores a biased exponent with bias
/// 127, so 127 is unity and every element decodes to its raw E4M3 value.
const UE8M0_ONE: u8 = 127;

/// E4M3 byte for 1.0: sign 0, exponent 0b0111 (bias 7 -> 2^0), mantissa 0.
const E4M3_ONE: u8 = 0x38;
/// E4M3 byte for 2.0: exponent one step up.
const E4M3_TWO: u8 = 0x40;

/// A V4.1-shaped directory carrying one MXFP8 attention projection.
///
/// `model_type` is a parameter so the same fixture can be loaded as V4.1 (the
/// arm under test) or as something else (to prove the arm is arch-gated).
fn write_v41_mxfp8_dir(
    dir: &std::path::Path,
    model_type: &str,
    weight_bytes: Vec<u8>,
    scale_shape: Vec<usize>,
    scale_bytes: Vec<u8>,
) {
    let config = serde_json::json!({
        "model_type": model_type,
        "architectures": ["DeepseekV41ForCausalLM"],
        "text_config": {
            "model_type": "deepseek_v41_text",
            "num_hidden_layers": 4,
            "hidden_size": COLS,
            "num_attention_heads": 4,
            "vocab_size": 32,
            "sliding_window": 16,
            "q_lora_rank": 16,
            "kv_lora_rank": 16,
            "qk_nope_head_dim": 8,
            "qk_rope_head_dim": 8,
            "v_head_dim": 8,
            "compress_ratios": [0, 2, 1, 1],
            "kv_source_layer_ids": [1],
            "index_source_layer_ids": [1, 2],
            "candidate_source_layer_id": 1,
            "candidate_topk_blocks": 8,
            "candidate_block_size": 8,
            "index_n_heads": 4,
            "index_head_dim": 8,
            "index_topk": 8,
            "compress_rope_theta": 160000,
            "o_groups": 2,
            "o_lora_rank": 8,
            "engram_layer_ids": [],
            "dspark_target_layer_ids": []
        }
    });
    std::fs::write(
        dir.join("config.json"),
        serde_json::to_string_pretty(&config).unwrap(),
    )
    .unwrap();

    let entries: Vec<StEntry> = vec![
        (
            "layers.0.attn.wq_a.weight".to_string(),
            vec![ROWS, COLS],
            "F8_E4M3",
            weight_bytes,
        ),
        (
            "layers.0.attn.wq_a.scale".to_string(),
            scale_shape,
            "F8_E8M0",
            scale_bytes,
        ),
    ];
    write_mixed_safetensors(&dir.join("model.safetensors"), &entries);
}

fn bf16_to_f32(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| half::bf16::from_le_bytes([c[0], c[1]]).to_f32())
        .collect()
}

/// The whole point: a `.scale` companion with UE8M0 exponents and 32x32 tiles
/// loads, where the V3 `_scale_inv` assumption refused.
#[test]
fn v41_mxfp8_projection_loads_via_dot_scale_companion() {
    let dir = tempfile::TempDir::new().unwrap();
    // Every element 1.0, every scale unity -> every decoded value 1.0.
    let weight = vec![E4M3_ONE; ROWS * COLS];
    let scale_rows = ROWS / TILE;
    let scale_cols = COLS / TILE;
    let scales = vec![UE8M0_ONE; scale_rows * scale_cols];
    write_v41_mxfp8_dir(
        dir.path(),
        "deepseek_v41",
        weight,
        vec![scale_rows, scale_cols],
        scales,
    );

    let loader = SafeTensorsLoader::load(dir.path()).unwrap();
    let t = loader
        .load_tensor("blk.0.attn_q_a")
        .expect("bare internal name must resolve through the V4.1 mapping");

    // Narrowed to BF16, not F32: a 510 GB checkpoint's projections in F32
    // would double resident memory (same reason the V3 arm narrows).
    assert_eq!(t.dtype(), DType::BF16);
    // Metadata swap to [in, out].
    assert_eq!(t.shape(), &[COLS, ROWS]);

    let vals = bf16_to_f32(t.data());
    assert_eq!(vals.len(), ROWS * COLS);
    assert!(
        vals.iter().all(|v| (*v - 1.0).abs() < 1e-6),
        "unity scales over E4M3 1.0 must decode to 1.0; got e.g. {:?}",
        &vals[..4.min(vals.len())]
    );
}

/// Scales must actually be applied per tile, not ignored. A distinct exponent
/// in one tile has to show up in exactly that tile's elements — this is what
/// catches a decoder that reads the grid but drops the multiply, and a grid
/// indexed in the wrong orientation.
#[test]
fn v41_mxfp8_applies_each_tile_scale() {
    let dir = tempfile::TempDir::new().unwrap();
    let scale_rows = ROWS / TILE;
    let scale_cols = COLS / TILE;
    // Uniform E4M3 2.0 payload so any variation comes from the scales alone.
    let weight = vec![E4M3_TWO; ROWS * COLS];
    let mut scales = vec![UE8M0_ONE; scale_rows * scale_cols];
    // Tile (row 0, col 1) gets 2^1 = 2.0.
    scales[1] = UE8M0_ONE + 1;
    write_v41_mxfp8_dir(
        dir.path(),
        "deepseek_v41",
        weight,
        vec![scale_rows, scale_cols],
        scales,
    );

    let loader = SafeTensorsLoader::load(dir.path()).unwrap();
    let t = loader.load_tensor("blk.0.attn_q_a").unwrap();
    let vals = bf16_to_f32(t.data());

    // Values are stored [in, out] after the swap; index back through the
    // STORED [rows, cols] orientation the scale grid was built in.
    let at = |r: usize, c: usize| vals[c * ROWS + r];
    assert!(
        (at(0, 0) - 2.0).abs() < 1e-6,
        "unity-scaled tile keeps 2.0, got {}",
        at(0, 0)
    );
    assert!(
        (at(0, TILE) - 4.0).abs() < 1e-6,
        "the 2^1 tile must double to 4.0, got {} -- a dropped multiply or a \
         transposed grid shows up here",
        at(0, TILE)
    );
    // A row in the second row-tile of column-tile 1 is still scaled.
    assert!(
        (at(TILE, TILE) - 2.0).abs() < 1e-6,
        "only tile (0,1) was perturbed; got {}",
        at(TILE, TILE)
    );
}

/// A missing `.scale` companion is named explicitly, not reported as the V3
/// `_scale_inv` spelling (which is what made the real checkpoint's refusal
/// misleading).
#[test]
fn v41_missing_dot_scale_companion_is_named() {
    let dir = tempfile::TempDir::new().unwrap();
    let config = serde_json::json!({
        "model_type": "deepseek_v41",
        "text_config": {
            "model_type": "deepseek_v41_text",
            "num_hidden_layers": 4,
            "hidden_size": COLS,
            "num_attention_heads": 4,
            "vocab_size": 32,
            "sliding_window": 16,
            "q_lora_rank": 16,
            "kv_lora_rank": 16,
            "qk_nope_head_dim": 8,
            "qk_rope_head_dim": 8,
            "v_head_dim": 8,
            "compress_ratios": [0, 2, 1, 1],
            "kv_source_layer_ids": [1],
            "index_source_layer_ids": [1, 2],
            "candidate_source_layer_id": 1,
            "candidate_topk_blocks": 8,
            "candidate_block_size": 8,
            "index_n_heads": 4,
            "index_head_dim": 8,
            "index_topk": 8,
            "compress_rope_theta": 160000,
            "o_groups": 2,
            "o_lora_rank": 8,
            "engram_layer_ids": [],
            "dspark_target_layer_ids": []
        }
    });
    std::fs::write(
        dir.path().join("config.json"),
        serde_json::to_string_pretty(&config).unwrap(),
    )
    .unwrap();
    // Weight with no companion at all.
    let entries: Vec<StEntry> = vec![(
        "layers.0.attn.wq_a.weight".to_string(),
        vec![ROWS, COLS],
        "F8_E4M3",
        vec![E4M3_ONE; ROWS * COLS],
    )];
    write_mixed_safetensors(&dir.path().join("model.safetensors"), &entries);

    let loader = SafeTensorsLoader::load(dir.path()).unwrap();
    let err = loader
        .load_tensor("blk.0.attn_q_a")
        .expect_err("an MXFP8 weight without its scale must be refused");
    let msg = err.to_string();
    assert!(
        msg.contains("layers.0.attn.wq_a.scale"),
        "the refusal must name the V4.1 `.scale` companion it looked for, \
         not the V3 `_scale_inv` spelling; got: {msg}"
    );
}
