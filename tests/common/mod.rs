//! Shared fixture builder for streaming integration tests: a tiny
//! Qwen3-MoE-shaped GGUF small enough to load and generate from in
//! milliseconds, plus a greedy-decode helper with no sampling.

// This module is compiled independently into every `tests/*.rs` binary that
// declares `mod common;`, but each binary uses only the subset of fixtures it
// needs. The unused remainder trips `dead_code` per-binary even though every
// item is live in at least one consumer — the standard shared-test-module
// false positive, silenced here rather than sprinkled per item.
#![allow(dead_code)]

use llama_rs::gguf::{GgmlType, GgufBuilder, MetadataArray, MetadataValue, TensorToWrite};

/// Fixture shape (kept in sync with `write_tiny_moe_gguf`). Exposed so
/// `floor_budget` can replicate `ExpertStore::validate_budget`'s formula
/// without depending on crate-internal state.
const HIDDEN: usize = 32;
const N_HEADS: usize = 4;
const N_LAYERS: usize = 2;
const VOCAB: usize = 48;
const NUM_EXPERTS: usize = 4;
const TOP_K: usize = 2;
const EXPERT_FFN: usize = 16;

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|f| f.to_le_bytes()).collect()
}

/// Deterministic small-magnitude values so the forward pass stays finite
/// regardless of how many layers/tokens are chained. `seed` decorrelates
/// different tensors so weights aren't accidentally identical.
fn gen_vals(n: usize, seed: u32) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let x = (i as f32) * 0.7 + (seed as f32) * 1.3;
            0.02 * x.sin()
        })
        .collect()
}

/// Writes a tiny synthetic Qwen3-MoE-style GGUF: 2 layers, hidden=32,
/// 4 heads, 4 routed experts (top-2), F32 throughout. Exercises the generic
/// `load_moe_layer` path (not DeepSeek's MLA/shared-expert path).
///
/// Returns the owning `TempDir` (keep it alive for the file's lifetime) and
/// the GGUF path.
pub fn write_tiny_moe_gguf() -> (tempfile::TempDir, std::path::PathBuf) {
    write_moe_gguf_with_experts(NUM_EXPERTS)
}

/// Total routed experts registered by `write_tiny_moe_gguf_8experts`. Paired
/// with `FLOOR_BUDGET_CHUNK_CAPACITY` (4) this lets an integration test
/// assert `NUM_EXPERTS_8 > FLOOR_BUDGET_CHUNK_CAPACITY` — i.e. this fixture's
/// full expert set structurally cannot fit in one `chunk_union_by_budget`
/// group under `floor_budget()` — without needing `chunk_union_by_budget`
/// itself, which is `pub(crate)` and unreachable from `tests/`.
pub const NUM_EXPERTS_8: usize = 8;

/// Wider twin of `write_tiny_moe_gguf` with 8 routed experts (still top-2),
/// same shape/metadata/seed convention otherwise. Used by the Deferred
/// prefetch multi-chunk test: with 8 experts and `floor_budget()`'s LRU
/// headroom of `top_k * 2 == 4` experts, a multi-token prefill whose routed
/// UNION exceeds 4 experts splits into >= 2 budget chunks, so the deferred
/// seam's `chunk_union_by_budget(...).skip(1)` submissions are non-empty and
/// a background demand prefetch actually lands (`prefetch_loads > 0`). The
/// existing 4-expert fixture can't: its union (<= 4) always fits ONE chunk,
/// so `chunks.skip(1)` is empty and Deferred defers nothing.
///
/// Returns the owning `TempDir` (keep it alive for the file's lifetime) and
/// the GGUF path.
pub fn write_tiny_moe_gguf_8experts() -> (tempfile::TempDir, std::path::PathBuf) {
    write_moe_gguf_with_experts(NUM_EXPERTS_8)
}

/// Shared body of `write_tiny_moe_gguf` (4 experts) and
/// `write_tiny_moe_gguf_8experts` (8 experts): identical 2-layer, hidden=32,
/// 4-head, top-2, F32 Qwen3-MoE shape, differing only in `num_experts` (the
/// router width `ffn_gate_inp` and the fused expert tensors' expert axis).
/// `write_tiny_moe_gguf`'s byte output is unchanged: it forwards
/// `NUM_EXPERTS` (== 4) here, and every tensor's shape/seed is a function of
/// `num_experts` that reduces to the pre-refactor literals at 4.
fn write_moe_gguf_with_experts(num_experts: usize) -> (tempfile::TempDir, std::path::PathBuf) {
    let dir = tempfile::TempDir::new().unwrap();
    let path = dir.path().join("tiny_moe.gguf");

    let head_dim = HIDDEN / N_HEADS;
    let arch = "qwen3moe";

    let mut b = GgufBuilder::new()
        .version(3)
        .architecture(arch)
        .metadata(
            format!("{arch}.embedding_length"),
            MetadataValue::Uint32(HIDDEN as u32),
        )
        .metadata(
            format!("{arch}.block_count"),
            MetadataValue::Uint32(N_LAYERS as u32),
        )
        .metadata(
            format!("{arch}.attention.head_count"),
            MetadataValue::Uint32(N_HEADS as u32),
        )
        .metadata(
            format!("{arch}.attention.head_count_kv"),
            MetadataValue::Uint32(N_HEADS as u32),
        )
        .metadata(
            format!("{arch}.feed_forward_length"),
            MetadataValue::Uint32((HIDDEN * 2) as u32),
        )
        .metadata(
            format!("{arch}.expert_count"),
            MetadataValue::Uint32(num_experts as u32),
        )
        .metadata(
            format!("{arch}.expert_used_count"),
            MetadataValue::Uint32(TOP_K as u32),
        )
        .metadata(
            format!("{arch}.expert_feed_forward_length"),
            MetadataValue::Uint32(EXPERT_FFN as u32),
        )
        // Minimal vocab so `Tokenizer::from_gguf` (and thus `Engine::load`)
        // can build a tokenizer from this fixture directly, mirroring
        // `write_tiny_moe_gguf_for_engine_test` in `src/engine.rs`'s own
        // test module. Harmless for callers that only use the loader path
        // and never construct a `Tokenizer`.
        .metadata(
            "tokenizer.ggml.tokens",
            MetadataValue::Array(MetadataArray {
                values: (0..VOCAB)
                    .map(|i| MetadataValue::String(format!("<tok{i}>")))
                    .collect(),
            }),
        );

    // Global tensors.
    b = b.tensor(TensorToWrite::new(
        "token_embd.weight",
        vec![HIDDEN as u64, VOCAB as u64],
        GgmlType::F32,
        f32_bytes(&gen_vals(HIDDEN * VOCAB, 1)),
    ));
    b = b.tensor(TensorToWrite::new(
        "output_norm.weight",
        vec![HIDDEN as u64],
        GgmlType::F32,
        f32_bytes(&[1.0f32; HIDDEN]),
    ));
    b = b.tensor(TensorToWrite::new(
        "output.weight",
        vec![HIDDEN as u64, VOCAB as u64],
        GgmlType::F32,
        f32_bytes(&gen_vals(HIDDEN * VOCAB, 2)),
    ));

    for l in 0..N_LAYERS {
        let seed = 100 * (l as u32 + 1);
        b = b.tensor(TensorToWrite::new(
            format!("blk.{l}.attn_norm.weight"),
            vec![HIDDEN as u64],
            GgmlType::F32,
            f32_bytes(&[1.0f32; HIDDEN]),
        ));
        b = b.tensor(TensorToWrite::new(
            format!("blk.{l}.attn_q.weight"),
            vec![HIDDEN as u64, (N_HEADS * head_dim) as u64],
            GgmlType::F32,
            f32_bytes(&gen_vals(HIDDEN * N_HEADS * head_dim, seed + 1)),
        ));
        b = b.tensor(TensorToWrite::new(
            format!("blk.{l}.attn_k.weight"),
            vec![HIDDEN as u64, (N_HEADS * head_dim) as u64],
            GgmlType::F32,
            f32_bytes(&gen_vals(HIDDEN * N_HEADS * head_dim, seed + 2)),
        ));
        b = b.tensor(TensorToWrite::new(
            format!("blk.{l}.attn_v.weight"),
            vec![HIDDEN as u64, (N_HEADS * head_dim) as u64],
            GgmlType::F32,
            f32_bytes(&gen_vals(HIDDEN * N_HEADS * head_dim, seed + 3)),
        ));
        b = b.tensor(TensorToWrite::new(
            format!("blk.{l}.attn_output.weight"),
            vec![(N_HEADS * head_dim) as u64, HIDDEN as u64],
            GgmlType::F32,
            f32_bytes(&gen_vals(HIDDEN * N_HEADS * head_dim, seed + 4)),
        ));
        b = b.tensor(TensorToWrite::new(
            format!("blk.{l}.ffn_norm.weight"),
            vec![HIDDEN as u64],
            GgmlType::F32,
            f32_bytes(&[1.0f32; HIDDEN]),
        ));
        b = b.tensor(TensorToWrite::new(
            format!("blk.{l}.ffn_gate_inp.weight"),
            vec![HIDDEN as u64, num_experts as u64],
            GgmlType::F32,
            f32_bytes(&gen_vals(HIDDEN * num_experts, seed + 5)),
        ));

        // Fused batched expert tensors: expert-major contiguous layout
        // (byte math must match `TensorSpec::expert_slice` /
        // `extract_expert_tensor`).
        let gate_vals: Vec<f32> = (0..num_experts)
            .flat_map(|e| gen_vals(HIDDEN * EXPERT_FFN, seed + 10 + e as u32))
            .collect();
        let up_vals: Vec<f32> = (0..num_experts)
            .flat_map(|e| gen_vals(HIDDEN * EXPERT_FFN, seed + 20 + e as u32))
            .collect();
        let down_vals: Vec<f32> = (0..num_experts)
            .flat_map(|e| gen_vals(EXPERT_FFN * HIDDEN, seed + 30 + e as u32))
            .collect();

        b = b.tensor(TensorToWrite::new(
            format!("blk.{l}.ffn_gate_exps.weight"),
            vec![HIDDEN as u64, EXPERT_FFN as u64, num_experts as u64],
            GgmlType::F32,
            f32_bytes(&gate_vals),
        ));
        b = b.tensor(TensorToWrite::new(
            format!("blk.{l}.ffn_up_exps.weight"),
            vec![HIDDEN as u64, EXPERT_FFN as u64, num_experts as u64],
            GgmlType::F32,
            f32_bytes(&up_vals),
        ));
        b = b.tensor(TensorToWrite::new(
            format!("blk.{l}.ffn_down_exps.weight"),
            vec![EXPERT_FFN as u64, HIDDEN as u64, num_experts as u64],
            GgmlType::F32,
            f32_bytes(&down_vals),
        ));
    }

    b.write_to_file(&path).expect("write tiny MoE gguf");
    (dir, path)
}

/// The exact floor `ExpertStore::validate_budget(top_k)` computes for a
/// fixture with `top_k` routed experts, given each expert's per-projection
/// element count (`hidden * expert_ffn`, the same for gate/up/down here)
/// and its per-element byte width. Shared by every fixture's
/// `*_floor_budget` helper so the formula can't drift between them.
fn moe_floor_budget(hidden: usize, expert_ffn: usize, top_k: usize, elem_bytes: usize) -> u64 {
    let per_expert_bytes = 3 * hidden * expert_ffn * elem_bytes;
    (top_k as u64) * (per_expert_bytes as u64) * 2
}

/// The exact floor `ExpertStore::validate_budget(top_k)` computes for this
/// fixture: `top_k * largest_expert_bytes * 2`. Used to pick a
/// pathologically tiny-but-valid LRU budget that forces eviction on every
/// layer switch (2 layers x 4 experts compete for room for ~4 experts).
pub fn floor_budget() -> u64 {
    moe_floor_budget(HIDDEN, EXPERT_FFN, TOP_K, std::mem::size_of::<f32>())
}

/// Number of experts that fit in a single `ExpertStore::chunk_union_by_budget`
/// group under `floor_budget()` (`top_k * 2`, num_experts-independent — see
/// `floor_budget`'s doc and the `moe_floor_budget` formula above). Exposed so
/// integration tests — which cannot reach `chunk_union_by_budget` itself, it's
/// `pub(crate)` on `ExpertStore` and thus invisible from the `tests/` crate —
/// can still prove, structurally, that a fixture's full expert set overflows
/// one chunk under `floor_budget()`, rather than only asserting on downstream
/// behavior (`prefetch_loads > 0`) that conflates "fixture forces a split"
/// with "the Deferred path handles a split correctly".
pub const FLOOR_BUDGET_CHUNK_CAPACITY: usize = TOP_K * 2;

// ---------------------------------------------------------------------
// SafeTensors phase-2 oracle fixture.
//
// SafeTensors expert-weight streaming is currently wired only through the
// DeepSeek/MLA model path (`build_deepseek_model`): `HfConfig::to_model_config`
// only sets `num_experts` when `architecture.uses_mla()` is true, and
// `register_streamed_layer` is only called from `deepseek.rs`. So — unlike
// the GGUF oracle's plain `qwen3moe` MoE fixture — a real streamed-MoE
// SafeTensors fixture must be DeepSeek-V2-Lite-shaped (direct `q_proj`, no
// Q-LoRA, no shared experts, softmax/greedy routing) to actually exercise
// per-expert streaming during a forward pass.
// ---------------------------------------------------------------------

const ST_HIDDEN: usize = 8;
const ST_N_HEADS: usize = 2;
const ST_N_LAYERS: usize = 2;
const ST_VOCAB: usize = 16;
const ST_NUM_EXPERTS: usize = 4;
const ST_TOP_K: usize = 2;
const ST_EXPERT_FFN: usize = 8;
const ST_KV_LORA: usize = 4;
const ST_QK_NOPE: usize = 4;
const ST_QK_ROPE: usize = 2;
const ST_V_HEAD: usize = 4;

fn st_f32_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|f| f.to_le_bytes()).collect()
}

fn st_bf16_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter()
        .flat_map(|f| half::bf16::from_f32(*f).to_le_bytes())
        .collect()
}

/// Per-expert projection dtype for a SafeTensors MoE fixture.
///
/// An enum rather than two bools: "F32 and FP8 at once" is not a thing,
/// and the enum rules it out at compile time instead of needing a runtime
/// assert.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StExpertDtype {
    /// The original DeepSeek-V2-Lite / Qwen3-MoE fixture convention.
    Bf16,
    /// GLM fixture.
    F32,
    /// DeepSeek-style block-scaled `F8_E4M3` with `*.weight_scale_inv`
    /// companions, at [`ST_FP8_BLOCK`] geometry.
    Fp8,
    /// NVIDIA ModelOpt NVFP4: packed `U8` (two E2M1 per byte) with
    /// `*.weight_scale` (`F8_E4M3`, one per [`ST_NVFP4_GROUP`] elements)
    /// and scalar `*.weight_scale_2` (`F32`) companions.
    Nvfp4,
}

/// Group size for the NVFP4 fixture. NVFP4 is defined at 16 and
/// `SafeTensorsLoader` refuses anything else, so the fixture's tensors are
/// all a multiple of 16 wide (unlike the 8-wide FP8/BF16 fixtures).
pub const ST_NVFP4_GROUP: usize = 16;

/// E2M1 nibble/value pairs, each exact in f32 so expectations need no
/// tolerance.
///
/// SEVEN entries, not eight, for the same reason `ST_FP8_BLOCK` is 3x3 and
/// not 128x128: the table length must not divide the strides the fixture
/// indexes it by, or the generated data aliases and the tests stop being
/// able to fail. With eight entries and a per-expert seed stride of 1000
/// (`8 | 1000`) every expert in a layer came out byte-identical, so a
/// loader that decoded every expert against expert 0's scales passed; and
/// with a 256-wide row (`8 | 256`) every row came out identical, so a
/// dequantizer that read row 0 for every row passed too. Seven divides
/// neither.
const ST_NVFP4_NIBBLES: [(u8, f32); 7] = [
    (0x1, 0.5),
    (0x2, 1.0),
    (0x3, 1.5),
    (0x9, -0.5),
    (0xA, -1.0),
    (0xD, -3.0),
    (0x7, 6.0),
];

/// Non-negative E4M3 block scales for the NVFP4 fixture.
///
/// THREE entries, chosen against the coefficients the generator below
/// actually indexes this table by — `(r * 2 + g + seed) % 3`, not the
/// `groups_per_row` an earlier version of this comment claimed:
///
/// - adjacent EXPERTS differ because the per-expert seed stride is 1000
///   and `1000 % 3 == 1`, so consecutive experts start the sequence at
///   different phases;
/// - adjacent ROWS differ because the row coefficient is 2 and
///   `2 % 3 != 0`, so row `r + 1` is row `r`'s scale run rotated by two.
///   A rotation only matters if the run is long enough to notice it, and
///   it is: a length-`groups_per_row` window of a period-3 sequence
///   shifted by 2 is never equal to itself for any window length, since
///   equality would need `3 | 2`.
///
/// Change either coefficient and re-check both conditions — three
/// divides neither 1000 nor 2 today, and the tests built on this fixture
/// stop being able to fail if that ever ceases to hold.
///
/// They must be non-negative — a symmetric per-group quantizer's
/// scale is `amax / 6`, and the loader refuses a negative one.
const ST_NVFP4_SCALES: [(u8, f32); 3] = [(0x38, 1.0), (0x30, 0.5), (0x3C, 1.5)];

/// One synthetic NVFP4 tensor: the packed payload, both companions as
/// they are stored, and the exact values a correct decode must produce.
pub struct Nvfp4Fixture {
    /// Two E2M1 values per byte, row-major.
    pub packed: Vec<u8>,
    /// `_scale` payload: one E4M3 byte per group.
    pub block_scales: Vec<u8>,
    /// Shape the `_scale` companion declares, `[rows, groups_per_row]`.
    pub block_scale_shape: Vec<usize>,
    /// `_scale_2` payload: one little-endian f32.
    pub global_scale: Vec<u8>,
    /// Exact dequantized values, row-major over the LOGICAL shape.
    pub expected: Vec<f32>,
}

/// Build an NVFP4 tensor plus both scale companions.
///
/// `rows`/`cols` are the LOGICAL PyTorch `[out_features, in_features]`
/// dimensions; `cols` must be a multiple of `ST_NVFP4_GROUP`. The expected
/// values are exact, so an integration test recomputes them by calling
/// this with the same arguments rather than duplicating the decode rule.
///
/// The low nibble of byte `i` is logical column `2i` — the order
/// `llama_rs::safetensors::nvfp4` documents and verifies against the real
/// checkpoint.
pub fn st_nvfp4_packed(rows: usize, cols: usize, seed: u32) -> Nvfp4Fixture {
    assert!(rows > 0 && cols > 0);
    assert!(
        cols.is_multiple_of(ST_NVFP4_GROUP),
        "NVFP4 fixture columns must be a multiple of {ST_NVFP4_GROUP}"
    );
    let groups_per_row = cols / ST_NVFP4_GROUP;
    // A global scale that is a power of two, so every product stays exact.
    let global: f32 = 0.25;

    // Index by `r` and `g` with coefficients coprime to the table length,
    // so the row dependence survives and neither rows nor experts alias.
    let block: Vec<(u8, f32)> = (0..rows * groups_per_row)
        .map(|i| {
            let (r, g) = (i / groups_per_row, i % groups_per_row);
            ST_NVFP4_SCALES[(r * 2 + g + seed as usize) % ST_NVFP4_SCALES.len()]
        })
        .collect();

    let mut packed = Vec::with_capacity(rows * cols / 2);
    let mut expected = Vec::with_capacity(rows * cols);
    for r in 0..rows {
        for c in (0..cols).step_by(2) {
            // `r * 3` rather than `r * cols`: `cols` is a multiple of the
            // table length for every realistic width, which would erase the
            // row dependence entirely. 3 is coprime to 7.
            let n = ST_NVFP4_NIBBLES.len();
            let (lo_n, lo_v) = ST_NVFP4_NIBBLES[(r * 3 + c + seed as usize) % n];
            let (hi_n, hi_v) = ST_NVFP4_NIBBLES[(r * 3 + c + 1 + seed as usize) % n];
            packed.push((hi_n << 4) | lo_n);
            let scale = block[r * groups_per_row + c / ST_NVFP4_GROUP].1 * global;
            expected.push(lo_v * scale);
            expected.push(hi_v * scale);
        }
    }

    Nvfp4Fixture {
        packed,
        block_scales: block.iter().map(|(b, _)| *b).collect(),
        block_scale_shape: vec![rows, groups_per_row],
        global_scale: global.to_le_bytes().to_vec(),
        expected,
    }
}

/// Scale-block geometry for the FP8 fixture.
///
/// Deliberately NOT 128x128: the SafeTensors fixtures are hidden=8 /
/// expert_ffn=8, so a 128x128 block would give one degenerate 1x1 grid per
/// tensor and exercise neither multi-block row-major indexing nor partial
/// tail tiles. 3x3 over an 8-wide axis gives a 3x3 grid whose last row-
/// and column-block is a real 2-wide tail. The loader reads this from
/// `config.json`'s `quantization_config.weight_block_size`.
pub const ST_FP8_BLOCK: [usize; 2] = [3, 3];

/// E4M3 byte patterns whose decoded values are exact binary fractions.
///
/// Paired with the power-of-two scales below, every dequantized product is
/// exactly representable and survives the loader's BF16 narrowing
/// bit-for-bit — so FP8 fixture assertions can be exact equality rather
/// than a tolerance.
///
/// SEVEN entries, and seven scale variants, deliberately: consecutive
/// experts are seeded 1000 apart, and 1000 is 2^3 * 5^3, so a table length
/// of 8 (or 5 scale variants) would make every expert's payload IDENTICAL
/// to its neighbour's — which would quietly defeat the whole point of the
/// per-expert scale-grid test. 7 divides neither.
const ST_FP8_BYTES: [(u8, f32); 7] = [
    (0x00, 0.0),
    (0x38, 1.0),
    (0xB8, -1.0),
    (0x30, 0.5),
    (0xB0, -0.5),
    (0x3C, 1.5),
    (0x34, 0.75),
];

/// Number of distinct per-tile scales. See [`ST_FP8_BYTES`] for why 7.
const ST_FP8_SCALE_VARIANTS: usize = 7;

/// Build a block-scaled FP8 tensor plus its `_scale_inv` companion.
///
/// `rows`/`cols` are the STORED PyTorch `[out_features, in_features]`
/// dimensions. Returns `(fp8_bytes, scale_f32_le_bytes, scale_shape,
/// exact_expected_values)`, where the expected values are in the same
/// row-major order as the weight and are exact — an integration test can
/// recompute them by calling this with the same arguments, without
/// touching any crate-internal quantizer.
///
/// Scales are powers of two that vary with BOTH the tile index and
/// `seed`, so a cross-expert scale bleed or a transposed grid read changes
/// the values instead of going unnoticed. Magnitudes stay near the
/// `st_gen_vals` range so an FP8 fixture is still safe to run a forward
/// pass through.
pub fn st_fp8_block_scaled(
    rows: usize,
    cols: usize,
    block: [usize; 2],
    seed: u32,
) -> (Vec<u8>, Vec<u8>, Vec<usize>, Vec<f32>) {
    let [block_rows, block_cols] = block;
    assert!(block_rows > 0 && block_cols > 0 && rows > 0 && cols > 0);
    let grid_rows = rows.div_ceil(block_rows);
    let grid_cols = cols.div_ceil(block_cols);

    let scales: Vec<f32> = (0..grid_rows * grid_cols)
        .map(|i| 2f32.powi(-8 + ((i + seed as usize) % ST_FP8_SCALE_VARIANTS) as i32))
        .collect();

    let mut fp8 = Vec::with_capacity(rows * cols);
    let mut expected = Vec::with_capacity(rows * cols);
    for r in 0..rows {
        for c in 0..cols {
            let (byte, value) = ST_FP8_BYTES[(r * cols + c + seed as usize) % ST_FP8_BYTES.len()];
            fp8.push(byte);
            expected.push(value * scales[(r / block_rows) * grid_cols + (c / block_cols)]);
        }
    }

    let scale_bytes = scales.iter().flat_map(|s| s.to_le_bytes()).collect();
    (fp8, scale_bytes, vec![grid_rows, grid_cols], expected)
}

/// Emit one per-expert projection in `dtype`, plus its `_scale_inv`
/// companion when the dtype is FP8.
fn push_expert_projection(
    entries: &mut Vec<StEntry>,
    name: String,
    rows: usize,
    cols: usize,
    vals: &[f32],
    dtype: StExpertDtype,
    seed: u32,
) {
    let shape = vec![rows, cols];
    match dtype {
        StExpertDtype::Bf16 => entries.push((name, shape, "BF16", st_bf16_bytes(vals))),
        StExpertDtype::F32 => entries.push((name, shape, "F32", st_f32_bytes(vals))),
        StExpertDtype::Fp8 => {
            let (fp8_bytes, scale_bytes, scale_shape, _) =
                st_fp8_block_scaled(rows, cols, ST_FP8_BLOCK, seed);
            entries.push((format!("{name}_scale_inv"), scale_shape, "F32", scale_bytes));
            entries.push((name, shape, "F8_E4M3", fp8_bytes));
        }
        StExpertDtype::Nvfp4 => {
            let fx = st_nvfp4_packed(rows, cols, seed);
            entries.push((
                format!("{name}_scale"),
                fx.block_scale_shape,
                "F8_E4M3",
                fx.block_scales,
            ));
            // ModelOpt writes the global scale rank-0.
            entries.push((format!("{name}_scale_2"), vec![], "F32", fx.global_scale));
            // The payload is half as wide as the logical tensor.
            entries.push((name, vec![rows, cols / 2], "U8", fx.packed));
        }
    }
}

/// Deterministic small-magnitude values, decorrelated per tensor via `seed`
/// (same convention as `gen_vals` above) — keeps the forward pass finite
/// regardless of how many layers/experts/tokens are chained.
pub fn st_gen_vals(n: usize, seed: u32) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let x = (i as f32) * 0.7 + (seed as f32) * 1.3;
            0.02 * x.sin()
        })
        .collect()
}

/// One tensor entry destined for the SafeTensors file: HF name, shape
/// (as stored, PyTorch `[out, in]` convention for 2D weights), dtype tag,
/// and raw little-endian bytes.
pub type StEntry = (String, Vec<usize>, &'static str, Vec<u8>);

pub fn write_mixed_safetensors(path: &std::path::Path, entries: &[StEntry]) {
    let mut data_buf = Vec::new();
    let mut header = serde_json::Map::new();

    for (name, shape, dtype, bytes) in entries {
        let start = data_buf.len();
        data_buf.extend_from_slice(bytes);
        let end = data_buf.len();

        let shape_json: Vec<serde_json::Value> = shape
            .iter()
            .map(|&d| serde_json::Value::Number(serde_json::Number::from(d)))
            .collect();

        let mut obj = serde_json::Map::new();
        obj.insert("dtype".into(), (*dtype).into());
        obj.insert("shape".into(), serde_json::Value::Array(shape_json));
        obj.insert("data_offsets".into(), serde_json::json!([start, end]));
        header.insert(name.clone(), serde_json::Value::Object(obj));
    }

    let header_str = serde_json::to_string(&serde_json::Value::Object(header)).unwrap();
    let header_bytes = header_str.as_bytes();

    let mut f = std::fs::File::create(path).unwrap();
    std::io::Write::write_all(&mut f, &(header_bytes.len() as u64).to_le_bytes()).unwrap();
    std::io::Write::write_all(&mut f, header_bytes).unwrap();
    std::io::Write::write_all(&mut f, &data_buf).unwrap();
}

/// Which attention layout `write_moe_safetensors_common` should emit for a
/// layer — the one axis these two fixtures genuinely differ on. Everything
/// else (embeddings, norms, router, per-expert projections) is identical in
/// shape/seed pattern between the DeepSeek-MLA and Qwen3-direct fixtures.
enum AttnBlock {
    /// DeepSeek-style MLA: fused (or Q-LoRA-compressed) Q, compressed kv_a
    /// (+ its layernorm), decompressed kv_b, output projection. No qk-norm.
    Mla {
        /// `Some(rank)` emits GLM/DeepSeek-V3-style Q-LoRA (`q_a_proj` +
        /// `q_a_layernorm` + `q_b_proj`) instead of a direct `q_proj`.
        /// `None` (existing DeepSeek-V2-Lite fixture convention) keeps the
        /// direct, non-LoRA `q_proj`.
        q_lora: Option<usize>,
        kv_lora: usize,
        qk_nope: usize,
        qk_rope: usize,
        v_head: usize,
        /// `Some(dims)` additionally emits the five per-layer DSA "lightning
        /// indexer" tensors (`self_attn.indexer.*`, GLM-5.2 only). `None`
        /// (every pre-existing MLA fixture) emits none.
        indexer: Option<IndexerDims>,
    },
    /// Qwen3-style direct attention: separate q/k/v/o projections plus
    /// per-head qk-norm.
    Direct { head_dim: usize },
}

/// Shape parameters for the DSA "lightning indexer" tensors emitted by
/// `push_attn_entries`'s `AttnBlock::Mla { indexer: Some(..), .. }` arm.
#[derive(Clone, Copy)]
pub struct IndexerDims {
    pub n_heads: usize,
    pub head_dim: usize,
}

/// Appends one layer's attention-block tensor entries, matching
/// `write_tiny_moe_safetensors`'s (MLA) and `write_tiny_qwen3_moe_safetensors`'s
/// (direct) original entry order/seeds exactly.
fn push_attn_entries(
    entries: &mut Vec<StEntry>,
    attn: &AttnBlock,
    p: &str,
    hidden: usize,
    n_heads: usize,
    seed: u32,
) {
    match attn {
        AttnBlock::Mla {
            q_lora,
            kv_lora,
            qk_nope,
            qk_rope,
            v_head,
            indexer,
        } => {
            let (q_lora, kv_lora, qk_nope, qk_rope, v_head) =
                (*q_lora, *kv_lora, *qk_nope, *qk_rope, *v_head);
            let qk_head_dim = qk_nope + qk_rope;

            let kv_seed = match q_lora {
                Some(q_lora) => {
                    // Q-LoRA (GLM/DeepSeek-V3 style): compressed Q latent +
                    // its layernorm + decompressed Q-B projection.
                    entries.push((
                        format!("{p}.self_attn.q_a_proj.weight"),
                        vec![q_lora, hidden],
                        "F32",
                        st_f32_bytes(&st_gen_vals(q_lora * hidden, seed + 1)),
                    ));
                    entries.push((
                        format!("{p}.self_attn.q_a_layernorm.weight"),
                        vec![q_lora],
                        "F32",
                        st_f32_bytes(&vec![1.0f32; q_lora]),
                    ));
                    entries.push((
                        format!("{p}.self_attn.q_b_proj.weight"),
                        vec![n_heads * qk_head_dim, q_lora],
                        "F32",
                        st_f32_bytes(&st_gen_vals(n_heads * qk_head_dim * q_lora, seed + 2)),
                    ));
                    seed + 2
                }
                None => {
                    // Direct (non-LoRA) Q projection: HF [out, in] = [heads*qk_head_dim, hidden].
                    entries.push((
                        format!("{p}.self_attn.q_proj.weight"),
                        vec![n_heads * qk_head_dim, hidden],
                        "F32",
                        st_f32_bytes(&st_gen_vals(n_heads * qk_head_dim * hidden, seed + 1)),
                    ));
                    seed + 1
                }
            };

            // KV-A (compressed latent + rope) projection: [out, in] = [lora+qk_rope, hidden].
            entries.push((
                format!("{p}.self_attn.kv_a_proj_with_mqa.weight"),
                vec![kv_lora + qk_rope, hidden],
                "F32",
                st_f32_bytes(&st_gen_vals((kv_lora + qk_rope) * hidden, kv_seed + 1)),
            ));
            entries.push((
                format!("{p}.self_attn.kv_a_layernorm.weight"),
                vec![kv_lora],
                "F32",
                st_f32_bytes(&vec![1.0f32; kv_lora]),
            ));
            // KV-B (decompressed nope-K + V) projection: [out, in] = [heads*(nope+v), lora].
            entries.push((
                format!("{p}.self_attn.kv_b_proj.weight"),
                vec![n_heads * (qk_nope + v_head), kv_lora],
                "F32",
                st_f32_bytes(&st_gen_vals(
                    n_heads * (qk_nope + v_head) * kv_lora,
                    kv_seed + 2,
                )),
            ));
            // Output projection: [out, in] = [hidden, heads*v_head].
            entries.push((
                format!("{p}.self_attn.o_proj.weight"),
                vec![hidden, n_heads * v_head],
                "F32",
                st_f32_bytes(&st_gen_vals(hidden * n_heads * v_head, kv_seed + 3)),
            ));

            // DSA "lightning indexer" (GLM-5.2 only): five per-layer tensors,
            // HF [out, in] convention (transposed to internal [in, out] by
            // the SafeTensors loader like every other 2D weight here).
            // Requires the Q-LoRA path (`indexer.wq_b` maps from
            // `q_lora_rank`), matching the real checkpoint.
            if let Some(idx) = indexer {
                let q_lora = q_lora
                    .expect("DSA indexer fixture entries require Q-LoRA (q_lora: Some(rank))");
                let idx_seed = kv_seed + 4;
                entries.push((
                    format!("{p}.self_attn.indexer.wq_b.weight"),
                    vec![idx.n_heads * idx.head_dim, q_lora],
                    "F32",
                    st_f32_bytes(&st_gen_vals(idx.n_heads * idx.head_dim * q_lora, idx_seed)),
                ));
                entries.push((
                    format!("{p}.self_attn.indexer.wk.weight"),
                    vec![idx.head_dim, hidden],
                    "F32",
                    st_f32_bytes(&st_gen_vals(idx.head_dim * hidden, idx_seed + 1)),
                ));
                entries.push((
                    format!("{p}.self_attn.indexer.k_norm.weight"),
                    vec![idx.head_dim],
                    "F32",
                    st_f32_bytes(&vec![1.0f32; idx.head_dim]),
                ));
                entries.push((
                    format!("{p}.self_attn.indexer.k_norm.bias"),
                    vec![idx.head_dim],
                    "F32",
                    st_f32_bytes(&vec![0.0f32; idx.head_dim]),
                ));
                entries.push((
                    format!("{p}.self_attn.indexer.weights_proj.weight"),
                    vec![idx.n_heads, hidden],
                    "F32",
                    st_f32_bytes(&st_gen_vals(idx.n_heads * hidden, idx_seed + 2)),
                ));
            }
        }
        AttnBlock::Direct { head_dim } => {
            let head_dim = *head_dim;

            // Direct (non-LoRA) Q/K/V projections: HF [out, in] = [heads*head_dim, hidden].
            entries.push((
                format!("{p}.self_attn.q_proj.weight"),
                vec![n_heads * head_dim, hidden],
                "F32",
                st_f32_bytes(&st_gen_vals(n_heads * head_dim * hidden, seed + 1)),
            ));
            entries.push((
                format!("{p}.self_attn.k_proj.weight"),
                vec![n_heads * head_dim, hidden],
                "F32",
                st_f32_bytes(&st_gen_vals(n_heads * head_dim * hidden, seed + 2)),
            ));
            entries.push((
                format!("{p}.self_attn.v_proj.weight"),
                vec![n_heads * head_dim, hidden],
                "F32",
                st_f32_bytes(&st_gen_vals(n_heads * head_dim * hidden, seed + 3)),
            ));
            entries.push((
                format!("{p}.self_attn.o_proj.weight"),
                vec![hidden, n_heads * head_dim],
                "F32",
                st_f32_bytes(&st_gen_vals(hidden * n_heads * head_dim, seed + 4)),
            ));

            // Qwen3 per-head qk-norm: shape [head_dim].
            entries.push((
                format!("{p}.self_attn.q_norm.weight"),
                vec![head_dim],
                "F32",
                st_f32_bytes(&vec![1.0f32; head_dim]),
            ));
            entries.push((
                format!("{p}.self_attn.k_norm.weight"),
                vec![head_dim],
                "F32",
                st_f32_bytes(&vec![1.0f32; head_dim]),
            ));
        }
    }
}

/// Shape parameters for `write_moe_safetensors_common`, grouped into a
/// struct (rather than six-plus adjacent positional `usize` params) so a
/// caller can't accidentally transpose two of them at a call site — that
/// class of bug wouldn't be caught by the type checker with bare
/// positional args.
pub struct MoeFixtureDims {
    pub vocab: usize,
    pub hidden: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub num_experts: usize,
    pub expert_ffn: usize,
    /// C1: layer indices that get a plain dense FFN (`mlp.{gate,up,down}_proj.weight`,
    /// no router/experts) instead of the usual MoE router+experts block.
    /// Empty for the plain (non-dense) fixtures.
    pub dense_layers: Vec<usize>,
    /// `Some(size)` overrides the dense-layer FFN intermediate size (GLM's
    /// dense layer 0 uses a different width than its MoE layers). `None`
    /// (every pre-existing fixture) keeps the original `hidden * 2` default.
    pub dense_intermediate: Option<usize>,
    /// Number of shared experts fused into one
    /// `mlp.shared_experts.{gate,up,down}_proj` tensor block sized
    /// `n_shared_experts * expert_ffn`. `0` (default, every pre-existing
    /// fixture) emits no shared-experts block.
    pub n_shared_experts: usize,
    /// Whether to emit a zero-initialized `mlp.gate.e_score_correction_bias`
    /// tensor (GLM/DeepSeek-V3 aux-loss-free routing bias). `false` by
    /// default.
    pub score_correction_bias: bool,
    /// Per-expert projection dtype. `Bf16` is the original DeepSeek-V2-Lite
    /// / Qwen3-MoE convention, `F32` the GLM fixture, `Fp8` the
    /// block-scaled FP8 fixture (which additionally emits a
    /// `*.weight_scale_inv` companion per projection).
    pub expert_dtype: StExpertDtype,
    /// `Some(col)` biases `lm_head.weight` so column `col` dominates every
    /// row (`+= 5.0 + row * 0.01`), making greedy-argmax decode
    /// deterministic under any f32 reduction order — needed by fixtures
    /// that decode through `Engine::generate` (GLM's `Engine::load` e2e
    /// test). `None` (every pre-existing fixture) leaves `lm_head` as
    /// plain `st_gen_vals` output.
    pub lm_head_dominant_col: Option<usize>,
}

/// Shared body of `write_tiny_moe_safetensors` (DeepSeek-MLA),
/// `write_tiny_qwen3_moe_safetensors` (Qwen3-direct), and
/// `write_tiny_qwen3_moe_safetensors_dense_layer0` (Qwen3-direct with one
/// forced-dense layer): writes `config.json` (caller-supplied, since MLA
/// vs non-MLA config keys differ entirely) plus
/// embeddings/norms/lm_head/router/per-expert-projection tensor entries —
/// identical in shape/seed pattern across all three fixtures — with the
/// attention block carved out via `AttnBlock` and any `dims.dense_layers`
/// member getting a plain dense FFN instead of router+experts.
fn write_moe_safetensors_common(
    dir_path: &std::path::Path,
    config: serde_json::Value,
    dims: MoeFixtureDims,
    attn: AttnBlock,
) {
    let MoeFixtureDims {
        vocab,
        hidden,
        n_layers,
        n_heads,
        num_experts,
        expert_ffn,
        dense_layers,
        dense_intermediate,
        n_shared_experts,
        score_correction_bias,
        expert_dtype,
        lm_head_dominant_col,
    } = dims;
    std::fs::write(
        dir_path.join("config.json"),
        serde_json::to_string_pretty(&config).unwrap(),
    )
    .unwrap();

    let mut entries: Vec<StEntry> = Vec::new();

    entries.push((
        "model.embed_tokens.weight".into(),
        vec![vocab, hidden],
        "F32",
        st_f32_bytes(&st_gen_vals(vocab * hidden, 1)),
    ));
    entries.push((
        "model.norm.weight".into(),
        vec![hidden],
        "F32",
        st_f32_bytes(&vec![1.0f32; hidden]),
    ));
    {
        // Dominant column (when requested): avoids tied-logit argmax
        // nondeterminism that plain small-magnitude weights caused in a
        // phase-5 test — see `lm_head_dominant_col`'s doc comment.
        let mut lm_head = st_gen_vals(vocab * hidden, 2);
        if let Some(col) = lm_head_dominant_col {
            for row in 0..vocab {
                lm_head[row * hidden + col] += 5.0 + row as f32 * 0.01;
            }
        }
        entries.push((
            "lm_head.weight".into(),
            vec![vocab, hidden],
            "F32",
            st_f32_bytes(&lm_head),
        ));
    }

    // Dense-layer FFN intermediate size, matching this module's convention
    // of `intermediate_size: hidden * 2` in every fixture's config.json,
    // unless the caller overrides it (GLM's dense layer uses a different
    // width than its MoE layers).
    let dense_intermediate = dense_intermediate.unwrap_or(hidden * 2);

    for l in 0..n_layers {
        let seed = 100 * (l as u32 + 1);
        let p = format!("model.layers.{l}");

        entries.push((
            format!("{p}.input_layernorm.weight"),
            vec![hidden],
            "F32",
            st_f32_bytes(&vec![1.0f32; hidden]),
        ));
        entries.push((
            format!("{p}.post_attention_layernorm.weight"),
            vec![hidden],
            "F32",
            st_f32_bytes(&vec![1.0f32; hidden]),
        ));

        push_attn_entries(&mut entries, &attn, &p, hidden, n_heads, seed);

        if dense_layers.contains(&l) {
            // Forced-dense layer: plain gate/up/down FFN, no router/experts.
            entries.push((
                format!("{p}.mlp.gate_proj.weight"),
                vec![dense_intermediate, hidden],
                "F32",
                st_f32_bytes(&st_gen_vals(dense_intermediate * hidden, seed + 20)),
            ));
            entries.push((
                format!("{p}.mlp.up_proj.weight"),
                vec![dense_intermediate, hidden],
                "F32",
                st_f32_bytes(&st_gen_vals(dense_intermediate * hidden, seed + 21)),
            ));
            entries.push((
                format!("{p}.mlp.down_proj.weight"),
                vec![hidden, dense_intermediate],
                "F32",
                st_f32_bytes(&st_gen_vals(hidden * dense_intermediate, seed + 22)),
            ));
            continue;
        }

        // Router: HF [out, in] = [n_experts, hidden] (expert-major).
        entries.push((
            format!("{p}.mlp.gate.weight"),
            vec![num_experts, hidden],
            "F32",
            st_f32_bytes(&st_gen_vals(num_experts * hidden, seed + 5)),
        ));

        // GLM/DeepSeek-V3 aux-loss-free routing bias: zero-initialized so it
        // doesn't perturb which experts route to (only present, not zeroed
        // out by a real checkpoint, but a fixture only needs it to exist).
        if score_correction_bias {
            entries.push((
                format!("{p}.mlp.gate.e_score_correction_bias"),
                vec![num_experts],
                "F32",
                st_f32_bytes(&vec![0.0f32; num_experts]),
            ));
        }

        // Shared-experts block: one fused tensor per projection sized
        // `n_shared_experts * expert_ffn`, matching HF's convention of fusing
        // all shared experts into a single wider projection.
        if n_shared_experts > 0 {
            let shared_ffn = n_shared_experts * expert_ffn;
            entries.push((
                format!("{p}.mlp.shared_experts.gate_proj.weight"),
                vec![shared_ffn, hidden],
                "F32",
                st_f32_bytes(&st_gen_vals(shared_ffn * hidden, seed + 6)),
            ));
            entries.push((
                format!("{p}.mlp.shared_experts.up_proj.weight"),
                vec![shared_ffn, hidden],
                "F32",
                st_f32_bytes(&st_gen_vals(shared_ffn * hidden, seed + 7)),
            ));
            entries.push((
                format!("{p}.mlp.shared_experts.down_proj.weight"),
                vec![hidden, shared_ffn],
                "F32",
                st_f32_bytes(&st_gen_vals(hidden * shared_ffn, seed + 8)),
            ));
        }

        // Per-expert projections, distinct per-expert values (phase-1
        // fixture convention: seed the small-magnitude generator with
        // `e * 1000` so experts are distinguishable without blowing up the
        // forward pass with raw weight magnitudes of that size). See
        // `MoeFixtureDims::expert_dtype` for the dtype choice; the FP8 arm
        // ignores the generated values and uses exactly-representable
        // E4M3 patterns instead (see `st_fp8_block_scaled`), seeded the
        // same way so experts stay distinguishable.
        for e in 0..num_experts {
            let expert_seed = seed + 10 + (e as u32) * 1000;
            let (gate_vals, up_vals, down_vals) = (
                st_gen_vals(expert_ffn * hidden, expert_seed),
                st_gen_vals(expert_ffn * hidden, expert_seed + 1),
                st_gen_vals(hidden * expert_ffn, expert_seed + 2),
            );
            push_expert_projection(
                &mut entries,
                format!("{p}.mlp.experts.{e}.gate_proj.weight"),
                expert_ffn,
                hidden,
                &gate_vals,
                expert_dtype,
                expert_seed,
            );
            push_expert_projection(
                &mut entries,
                format!("{p}.mlp.experts.{e}.up_proj.weight"),
                expert_ffn,
                hidden,
                &up_vals,
                expert_dtype,
                expert_seed + 1,
            );
            push_expert_projection(
                &mut entries,
                format!("{p}.mlp.experts.{e}.down_proj.weight"),
                hidden,
                expert_ffn,
                &down_vals,
                expert_dtype,
                expert_seed + 2,
            );
        }
    }

    write_mixed_safetensors(&dir_path.join("model.safetensors"), &entries);
}

/// Writes a tiny synthetic DeepSeek-V2-Lite-shaped SafeTensors checkpoint:
/// 2 layers (both MoE — `first_k_dense_replace` defaults to 0), hidden=8,
/// 2 heads, MLA (kv_lora=4, qk_nope=4, qk_rope=2, v_head=4), 4 routed
/// experts (top-2, no shared experts), BF16 per-expert projections.
///
/// Returns the owning `TempDir` (keep it alive for the file's lifetime) and
/// the model directory path (an `Engine`/`SafeTensorsLoader`-style directory
/// containing `config.json` + `model.safetensors`).
pub fn write_tiny_moe_safetensors() -> (tempfile::TempDir, std::path::PathBuf) {
    let dir = tempfile::TempDir::new().unwrap();

    let config = serde_json::json!({
        "model_type": "deepseek_v2",
        "hidden_size": ST_HIDDEN,
        "intermediate_size": ST_HIDDEN * 2,
        "num_hidden_layers": ST_N_LAYERS,
        "num_attention_heads": ST_N_HEADS,
        "num_key_value_heads": ST_N_HEADS,
        "max_position_embeddings": 128,
        "rms_norm_eps": 1e-6,
        "vocab_size": ST_VOCAB,
        "kv_lora_rank": ST_KV_LORA,
        "qk_nope_head_dim": ST_QK_NOPE,
        "qk_rope_head_dim": ST_QK_ROPE,
        "v_head_dim": ST_V_HEAD,
        "moe_intermediate_size": ST_EXPERT_FFN,
        "n_routed_experts": ST_NUM_EXPERTS,
        "num_experts_per_tok": ST_TOP_K,
        "n_shared_experts": 0,
        "first_k_dense_replace": 0,
        "moe_layer_freq": 1,
        "scoring_func": "softmax",
        "topk_method": "greedy",
    });

    write_moe_safetensors_common(
        dir.path(),
        config,
        MoeFixtureDims {
            vocab: ST_VOCAB,
            hidden: ST_HIDDEN,
            n_layers: ST_N_LAYERS,
            n_heads: ST_N_HEADS,
            num_experts: ST_NUM_EXPERTS,
            expert_ffn: ST_EXPERT_FFN,
            dense_layers: Vec::new(),
            dense_intermediate: None,
            n_shared_experts: 0,
            score_correction_bias: false,
            expert_dtype: StExpertDtype::Bf16,
            lm_head_dominant_col: None,
        },
        AttnBlock::Mla {
            q_lora: None,
            kv_lora: ST_KV_LORA,
            qk_nope: ST_QK_NOPE,
            qk_rope: ST_QK_ROPE,
            v_head: ST_V_HEAD,
            indexer: None,
        },
    );
    let path = dir.path().to_path_buf();
    (dir, path)
}

/// The same DeepSeek-V2-Lite-shaped fixture as
/// [`write_tiny_moe_safetensors`], but with every per-expert projection
/// stored as block-scaled `F8_E4M3` plus a `*.weight_scale_inv` companion,
/// and a `quantization_config` declaring [`ST_FP8_BLOCK`].
///
/// Every expert carries its OWN scale grid (seeded distinctly), so a fused
/// load that reused one expert's scales for another produces wrong values
/// rather than passing by accident. Attention, norms, router and
/// embeddings stay F32/BF16 — exactly like a real DeepSeek-V3 shard, where
/// `embed_tokens` and the layernorms are BF16 alongside FP8 projections.
pub fn write_tiny_fp8_moe_safetensors() -> (tempfile::TempDir, std::path::PathBuf) {
    let dir = tempfile::TempDir::new().unwrap();

    let config = serde_json::json!({
        "model_type": "deepseek_v2",
        "hidden_size": ST_HIDDEN,
        "intermediate_size": ST_HIDDEN * 2,
        "num_hidden_layers": ST_N_LAYERS,
        "num_attention_heads": ST_N_HEADS,
        "num_key_value_heads": ST_N_HEADS,
        "max_position_embeddings": 128,
        "rms_norm_eps": 1e-6,
        "vocab_size": ST_VOCAB,
        "kv_lora_rank": ST_KV_LORA,
        "qk_nope_head_dim": ST_QK_NOPE,
        "qk_rope_head_dim": ST_QK_ROPE,
        "v_head_dim": ST_V_HEAD,
        "moe_intermediate_size": ST_EXPERT_FFN,
        "n_routed_experts": ST_NUM_EXPERTS,
        "num_experts_per_tok": ST_TOP_K,
        "n_shared_experts": 0,
        "first_k_dense_replace": 0,
        "moe_layer_freq": 1,
        "scoring_func": "softmax",
        "topk_method": "greedy",
        "quantization_config": {
            "activation_scheme": "dynamic",
            "fmt": "e4m3",
            "quant_method": "fp8",
            "weight_block_size": ST_FP8_BLOCK,
        },
    });

    write_moe_safetensors_common(
        dir.path(),
        config,
        MoeFixtureDims {
            vocab: ST_VOCAB,
            hidden: ST_HIDDEN,
            n_layers: ST_N_LAYERS,
            n_heads: ST_N_HEADS,
            num_experts: ST_NUM_EXPERTS,
            expert_ffn: ST_EXPERT_FFN,
            dense_layers: Vec::new(),
            dense_intermediate: None,
            n_shared_experts: 0,
            score_correction_bias: false,
            expert_dtype: StExpertDtype::Fp8,
            lm_head_dominant_col: None,
        },
        AttnBlock::Mla {
            q_lora: None,
            kv_lora: ST_KV_LORA,
            qk_nope: ST_QK_NOPE,
            qk_rope: ST_QK_ROPE,
            v_head: ST_V_HEAD,
            indexer: None,
        },
    );
    let path = dir.path().to_path_buf();
    (dir, path)
}

/// Dimensions for the NVFP4 fixture. Wider than the FP8/BF16 fixtures
/// because NVFP4's group size is 16 and every quantized axis must be a
/// multiple of it.
const ST_NVFP4_HIDDEN: usize = 16;
const ST_NVFP4_EXPERT_FFN: usize = 32;

/// A tiny MoE checkpoint whose expert projections are NVFP4, with a
/// ModelOpt-shaped `quantization_config`.
///
/// Attention and the router stay F32: they are in ModelOpt's `ignore` list
/// on the real export, and keeping them unquantized here is what makes the
/// fixture prove that quantization is decided per tensor from the header
/// dtype and the companions, not from the glob list.
pub fn write_tiny_nvfp4_moe_safetensors() -> (tempfile::TempDir, std::path::PathBuf) {
    let dir = tempfile::TempDir::new().unwrap();

    let config = serde_json::json!({
        "model_type": "deepseek_v2",
        "hidden_size": ST_NVFP4_HIDDEN,
        "intermediate_size": ST_NVFP4_HIDDEN * 2,
        "num_hidden_layers": ST_N_LAYERS,
        "num_attention_heads": ST_N_HEADS,
        "num_key_value_heads": ST_N_HEADS,
        "max_position_embeddings": 128,
        "rms_norm_eps": 1e-6,
        "vocab_size": ST_VOCAB,
        "kv_lora_rank": ST_KV_LORA,
        "qk_nope_head_dim": ST_QK_NOPE,
        "qk_rope_head_dim": ST_QK_ROPE,
        "v_head_dim": ST_V_HEAD,
        "moe_intermediate_size": ST_NVFP4_EXPERT_FFN,
        "n_routed_experts": ST_NUM_EXPERTS,
        "num_experts_per_tok": ST_TOP_K,
        "n_shared_experts": 0,
        "first_k_dense_replace": 0,
        "moe_layer_freq": 1,
        "scoring_func": "softmax",
        "topk_method": "greedy",
        "quantization_config": {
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
            "ignore": ["lm_head", "*.self_attn.q_proj", "*.mlp.gate"],
        },
    });

    write_moe_safetensors_common(
        dir.path(),
        config,
        MoeFixtureDims {
            vocab: ST_VOCAB,
            hidden: ST_NVFP4_HIDDEN,
            n_layers: ST_N_LAYERS,
            n_heads: ST_N_HEADS,
            num_experts: ST_NUM_EXPERTS,
            expert_ffn: ST_NVFP4_EXPERT_FFN,
            dense_layers: Vec::new(),
            dense_intermediate: None,
            n_shared_experts: 0,
            score_correction_bias: false,
            expert_dtype: StExpertDtype::Nvfp4,
            lm_head_dominant_col: None,
        },
        AttnBlock::Mla {
            q_lora: None,
            kv_lora: ST_KV_LORA,
            qk_nope: ST_QK_NOPE,
            qk_rope: ST_QK_ROPE,
            v_head: ST_V_HEAD,
            indexer: None,
        },
    );
    let path = dir.path().to_path_buf();
    (dir, path)
}

/// The router (`mlp.gate.weight`) `write_tiny_nvfp4_moe_safetensors`
/// wrote for `layer`: its stored `[out, in]` shape and its exact F32
/// values.
///
/// The router is in ModelOpt's `ignore` list, so it stays F32 with no
/// companions. Exposed as an oracle so a test can assert the loader
/// produced THESE values, rather than settling for "the buffer is not
/// empty" — which an F32 router mistakenly run through the NVFP4 decoder
/// would also satisfy. Mirrors `write_moe_safetensors_common`'s per-layer
/// seed (`100 * (layer + 1)`) and its `+ 5` router offset.
pub fn st_nvfp4_router_params(layer: usize) -> (usize, usize, Vec<f32>) {
    let seed = 100 * (layer as u32 + 1) + 5;
    (
        ST_NUM_EXPERTS,
        ST_NVFP4_HIDDEN,
        st_gen_vals(ST_NUM_EXPERTS * ST_NVFP4_HIDDEN, seed),
    )
}

/// The `(rows, cols, seed)` triple `write_tiny_nvfp4_moe_safetensors` used
/// for one expert projection, so a test recomputes the exact expected
/// values via `st_nvfp4_packed` without duplicating the seeding rule.
pub fn st_nvfp4_expert_params(layer: usize, expert: usize, proj: &str) -> (usize, usize, u32) {
    let expert_seed = 100 * (layer as u32 + 1) + 10 + (expert as u32) * 1000;
    match proj {
        "gate" => (ST_NVFP4_EXPERT_FFN, ST_NVFP4_HIDDEN, expert_seed),
        "up" => (ST_NVFP4_EXPERT_FFN, ST_NVFP4_HIDDEN, expert_seed + 1),
        "down" => (ST_NVFP4_HIDDEN, ST_NVFP4_EXPERT_FFN, expert_seed + 2),
        other => panic!("unknown projection {other}"),
    }
}

/// The `(rows, cols, seed)` triple `write_tiny_fp8_moe_safetensors` used
/// for one expert projection, so a test can recompute the exact expected
/// values via `st_fp8_block_scaled` without duplicating the seeding rule.
///
/// `proj` is `"gate"`, `"up"` or `"down"`; the seed offsets mirror
/// `write_moe_safetensors_common`'s per-expert loop.
pub fn st_fp8_expert_params(layer: usize, expert: usize, proj: &str) -> (usize, usize, u32) {
    // Mirrors `write_moe_safetensors_common`: per-layer seed
    // `100 * (layer + 1)`, then `+ 10 + expert * 1000` per expert.
    let expert_seed = 100 * (layer as u32 + 1) + 10 + (expert as u32) * 1000;
    match proj {
        "gate" => (ST_EXPERT_FFN, ST_HIDDEN, expert_seed),
        "up" => (ST_EXPERT_FFN, ST_HIDDEN, expert_seed + 1),
        "down" => (ST_HIDDEN, ST_EXPERT_FFN, expert_seed + 2),
        other => panic!("unknown projection {other}"),
    }
}

/// The exact floor `ExpertStore::validate_budget(top_k)` computes for this
/// fixture: `top_k * largest_expert_bytes * 2`, where `largest_expert_bytes`
/// sums gate+up+down BF16 byte lengths (2 bytes/element — per-expert
/// projections stay BF16 through the streaming path, never converted to F32).
pub fn safetensors_floor_budget() -> u64 {
    moe_floor_budget(ST_HIDDEN, ST_EXPERT_FFN, ST_TOP_K, 2)
}

/// Load `path` as a SafeTensors DeepSeek/MLA MoE model (optionally with
/// streaming enabled) and greedy-decode `n` tokens from `prompt`, mirroring
/// `greedy_tokens_bytes_from_model`'s approach but going through
/// `SafeTensorsLoader` + `build_deepseek_model` instead of the GGUF
/// `ModelLoader`.
pub fn greedy_tokens_bytes_safetensors(
    path: &std::path::Path,
    streaming: Option<llama_rs::model::streaming::StreamingConfig>,
    prompt: &[u32],
    n: usize,
) -> Vec<u8> {
    use llama_rs::safetensors::SafeTensorsLoader;

    let mut loader = SafeTensorsLoader::load(path).unwrap();
    if let Some(cfg) = streaming {
        loader.set_streaming(cfg).unwrap();
    }
    let model = llama_rs::model::deepseek::build_deepseek_model(&loader).unwrap();
    greedy_tokens_bytes_from_model(&model, prompt, n)
}

/// Load `path` as a SafeTensors non-MLA MoE model (Qwen2/Qwen3-MoE family,
/// optionally with streaming enabled) and greedy-decode `n` tokens from
/// `prompt`, going through `SafeTensorsLoader` + `build_llama_model` — the
/// same generic, name-driven path the engine uses for any non-MLA
/// architecture (`engine.rs`'s `architecture.uses_mla()` branch).
pub fn greedy_tokens_bytes_safetensors_llama(
    path: &std::path::Path,
    streaming: Option<llama_rs::model::streaming::StreamingConfig>,
    prompt: &[u32],
    n: usize,
) -> Vec<u8> {
    use llama_rs::model::build_llama_model;
    use llama_rs::safetensors::SafeTensorsLoader;

    let mut loader = SafeTensorsLoader::load(path).unwrap();
    if let Some(cfg) = streaming {
        loader.set_streaming(cfg).unwrap();
    }
    let model = build_llama_model(&loader).unwrap();
    greedy_tokens_bytes_from_model(&model, prompt, n)
}

/// Greedy-decode `n` tokens from `prompt` against an already-built model
/// (prefill + n-1 autoregressive steps, argmax only). Exposed (not just
/// used internally by `greedy_tokens_bytes_safetensors*`) so tests that
/// need to inspect the model/store after decoding — e.g. the streaming
/// engagement tests checking `ExpertStore::stats()` — can decode without
/// re-implementing the same argmax/loop.
pub fn greedy_tokens_bytes_from_model<M: llama_rs::model::Model + ?Sized>(
    model: &M,
    prompt: &[u32],
    n: usize,
) -> Vec<u8> {
    let backend: std::sync::Arc<dyn llama_rs::backend::Backend> =
        std::sync::Arc::new(llama_rs::backend::cpu::CpuBackend::default());
    let mut ctx = model.create_context(backend.clone());
    let mut out = Vec::with_capacity(n);

    let argmax = |logits: &llama_rs::tensor::Tensor| -> u32 {
        llama_rs::sampling::argmax(logits.as_f32().unwrap()).unwrap() as u32
    };

    let mut logits = model.forward(prompt, &mut ctx).unwrap();
    let mut next = argmax(&logits);
    out.push(next);

    for _ in 1..n {
        logits = model.forward(&[next], &mut ctx).unwrap();
        next = argmax(&logits);
        out.push(next);
    }

    let mut bytes = Vec::with_capacity(out.len() * 4);
    for t in out {
        bytes.extend_from_slice(&t.to_le_bytes());
    }
    bytes
}

/// Phase-3 (learning cache) helper: load a tiny GGUF MoE fixture through
/// `ModelLoader`, optionally enable streaming, grab the `ExpertStore` handle
/// before `build_model` consumes the loader (mirroring
/// `streaming_engages_and_records_misses` in `streaming_bit_identity.rs`),
/// then run `store.auto_pin()` — the same step `Engine::load` performs right
/// after `build_model` registers the layers (`engine.rs`) — before greedy
/// decoding. Finally calls `store.on_generation_end()` (repin + decay +
/// usage-file persist), mirroring the CLI's generation-end hook site since
/// there's no engine-level callback exercised by this loader-only path.
/// Returns the decoded bytes plus a stats snapshot taken after
/// `on_generation_end` so callers can assert on `pin_hits`/`misses`/
/// `pinned_bytes`.
pub fn greedy_run_with_store(
    path: &std::path::Path,
    streaming: Option<llama_rs::model::streaming::StreamingConfig>,
    prompt: &[u32],
    n: usize,
) -> (Vec<u8>, llama_rs::model::streaming::StoreStats) {
    use llama_rs::model::{ModelLoader, ModelSource};

    let mut loader = ModelLoader::load(path).unwrap();
    if let Some(cfg) = streaming {
        loader.set_streaming(cfg);
    }
    let store = loader.expert_store();
    let model = loader.build_model().unwrap();

    finish_greedy_run_with_store(store, &model, prompt, n)
}

/// Shared tail of `greedy_run_with_store`/`greedy_run_with_store_safetensors_llama`
/// (simplify: was duplicated verbatim in both): auto-pin, greedy-decode,
/// `on_generation_end`, snapshot stats. The two callers differ only in how
/// the loader/model get built (GGUF `ModelLoader` vs. SafeTensors +
/// `build_llama_model`).
fn finish_greedy_run_with_store<M: llama_rs::model::Model + ?Sized>(
    store: Option<std::sync::Arc<llama_rs::model::streaming::ExpertStore>>,
    model: &M,
    prompt: &[u32],
    n: usize,
) -> (Vec<u8>, llama_rs::model::streaming::StoreStats) {
    if let Some(store) = &store {
        let _ = store.auto_pin();
    }

    let bytes = greedy_tokens_bytes_from_model(model, prompt, n);

    if let Some(store) = &store {
        store.on_generation_end();
    }

    let stats = store.map(|s| s.stats()).unwrap_or_default();
    (bytes, stats)
}

/// SafeTensors twin of `greedy_run_with_store`, going through
/// `SafeTensorsLoader` + `build_llama_model` (the generic non-MLA path used
/// by Qwen3-MoE and other direct-attention MoE architectures), otherwise
/// identical: grab the store before `build_llama_model` consumes the
/// loader, `auto_pin()` after building (layers must be registered first),
/// greedy-decode, then `on_generation_end()`.
pub fn greedy_run_with_store_safetensors_llama(
    path: &std::path::Path,
    streaming: Option<llama_rs::model::streaming::StreamingConfig>,
    prompt: &[u32],
    n: usize,
) -> (Vec<u8>, llama_rs::model::streaming::StoreStats) {
    use llama_rs::model::{ModelSource, build_llama_model};
    use llama_rs::safetensors::SafeTensorsLoader;

    let mut loader = SafeTensorsLoader::load(path).unwrap();
    if let Some(cfg) = streaming {
        loader.set_streaming(cfg).unwrap();
    }
    let store: Option<std::sync::Arc<llama_rs::model::streaming::ExpertStore>> =
        loader.expert_store();
    let model = build_llama_model(&loader).unwrap();

    finish_greedy_run_with_store(store, &model, prompt, n)
}

// ---------------------------------------------------------------------
// Qwen3-MoE (non-MLA) SafeTensors oracle fixture.
//
// Unlike the DeepSeek-shaped fixture above, this exercises the generic
// `build_llama_model` path: direct (non-LoRA) Q/K/V/O projections, Qwen3
// qk-norm, and the same per-expert HF tensor layout
// (`mlp.experts.{E}.{gate,up,down}_proj.weight` + `mlp.gate.weight` router)
// that `map_deepseek_expert` now maps for any `Architecture::is_moe()`.
// ---------------------------------------------------------------------

const QW_HIDDEN: usize = 8;
const QW_N_HEADS: usize = 2;
const QW_HEAD_DIM: usize = QW_HIDDEN / QW_N_HEADS;
const QW_N_LAYERS: usize = 2;
const QW_VOCAB: usize = 16;
const QW_NUM_EXPERTS: usize = 4;
const QW_TOP_K: usize = 2;
// Deliberately non-square vs. QW_HIDDEN: a square expert-FFN fixture can't
// distinguish a correct [in, out] orientation from an accidentally
// transposed one (both read/write the same shape). B1.
const QW_EXPERT_FFN: usize = 16;

/// Writes a tiny synthetic Qwen3-MoE-shaped SafeTensors checkpoint: 2
/// layers (all MoE), hidden=8, 2 heads (no GQA), qk-norm, 4 routed experts
/// (top-2, no shared experts, plain softmax router), BF16 per-expert
/// projections. Mirrors `write_tiny_moe_safetensors`'s DeepSeek fixture but
/// with Qwen3's direct attention projections and no MLA/shared-expert
/// tensors.
///
/// Returns the owning `TempDir` (keep it alive for the file's lifetime) and
/// the model directory path.
pub fn write_tiny_qwen3_moe_safetensors() -> (tempfile::TempDir, std::path::PathBuf) {
    let dir = tempfile::TempDir::new().unwrap();

    let config = serde_json::json!({
        "model_type": "qwen3_moe",
        "hidden_size": QW_HIDDEN,
        "intermediate_size": QW_HIDDEN * 2,
        "num_hidden_layers": QW_N_LAYERS,
        "num_attention_heads": QW_N_HEADS,
        "num_key_value_heads": QW_N_HEADS,
        "head_dim": QW_HEAD_DIM,
        "max_position_embeddings": 128,
        "rms_norm_eps": 1e-6,
        "vocab_size": QW_VOCAB,
        "num_experts": QW_NUM_EXPERTS,
        "num_experts_per_tok": QW_TOP_K,
        "moe_intermediate_size": QW_EXPERT_FFN,
        "rope_theta": 1000000.0,
    });
    write_moe_safetensors_common(
        dir.path(),
        config,
        MoeFixtureDims {
            vocab: QW_VOCAB,
            hidden: QW_HIDDEN,
            n_layers: QW_N_LAYERS,
            n_heads: QW_N_HEADS,
            num_experts: QW_NUM_EXPERTS,
            expert_ffn: QW_EXPERT_FFN,
            dense_layers: Vec::new(),
            dense_intermediate: None,
            n_shared_experts: 0,
            score_correction_bias: false,
            expert_dtype: StExpertDtype::Bf16,
            lm_head_dominant_col: None,
        },
        AttnBlock::Direct {
            head_dim: QW_HEAD_DIM,
        },
    );
    let path = dir.path().to_path_buf();
    (dir, path)
}

/// The exact floor `ExpertStore::validate_budget(top_k)` computes for the
/// Qwen3-MoE fixture: `top_k * largest_expert_bytes * 2`, BF16 (2
/// bytes/element), mirroring `safetensors_floor_budget`.
pub fn qwen3_moe_floor_budget() -> u64 {
    moe_floor_budget(QW_HIDDEN, QW_EXPERT_FFN, QW_TOP_K, 2)
}

/// C6: variant of `write_tiny_qwen3_moe_safetensors` with `mlp_only_layers:
/// [0]` — layer 0 is forced dense (plain `mlp.{gate,up,down}_proj.weight`
/// tensors, no router/experts), layer 1 stays MoE. Exercises the
/// `ModelConfig::is_moe_layer` dense override end-to-end through the
/// generic `build_llama_model` path, including whether the dense
/// `mlp.*_proj` HF name mapping (`names.rs`) actually fires for a
/// Qwen2Moe/Qwen3Moe-architecture model (it's arch-agnostic per-layer
/// mapping, but this is the only test that loads a dense layer under a MoE
/// architecture to confirm that in practice).
///
/// C1: thin wrapper around `write_moe_safetensors_common` with
/// `dense_layers: vec![0]` — previously a ~100-line copy of that function's
/// body.
pub fn write_tiny_qwen3_moe_safetensors_dense_layer0() -> (tempfile::TempDir, std::path::PathBuf) {
    let dir = tempfile::TempDir::new().unwrap();

    let config = serde_json::json!({
        "model_type": "qwen3_moe",
        "hidden_size": QW_HIDDEN,
        "intermediate_size": QW_HIDDEN * 2,
        "num_hidden_layers": QW_N_LAYERS,
        "num_attention_heads": QW_N_HEADS,
        "num_key_value_heads": QW_N_HEADS,
        "head_dim": QW_HEAD_DIM,
        "max_position_embeddings": 128,
        "rms_norm_eps": 1e-6,
        "vocab_size": QW_VOCAB,
        "num_experts": QW_NUM_EXPERTS,
        "num_experts_per_tok": QW_TOP_K,
        "moe_intermediate_size": QW_EXPERT_FFN,
        "rope_theta": 1000000.0,
        "mlp_only_layers": [0],
    });
    write_moe_safetensors_common(
        dir.path(),
        config,
        MoeFixtureDims {
            vocab: QW_VOCAB,
            hidden: QW_HIDDEN,
            n_layers: QW_N_LAYERS,
            n_heads: QW_N_HEADS,
            num_experts: QW_NUM_EXPERTS,
            expert_ffn: QW_EXPERT_FFN,
            dense_layers: vec![0],
            dense_intermediate: None,
            n_shared_experts: 0,
            score_correction_bias: false,
            expert_dtype: StExpertDtype::Bf16,
            lm_head_dominant_col: None,
        },
        AttnBlock::Direct {
            head_dim: QW_HEAD_DIM,
        },
    );
    let path = dir.path().to_path_buf();
    (dir, path)
}

// ---------------------------------------------------------------------
// GLM-5.2 (`GlmMoeDsaForCausalLM`) SafeTensors oracle fixture.
//
// GLM-5.2 is DeepSeek-V3-shaped: Q-LoRA + compressed-KV MLA attention, plus
// DeepSeek-V3-style aux-loss-free routing (`e_score_correction_bias`) and a
// fused shared-experts block, on top of the same routed-expert tensor
// layout every other fixture in this module already uses. It only needs
// three additions over the shared helper: the shared-experts block +
// `e_score_correction_bias`, F32 (not BF16) per-expert projections, and the
// `lm_head` dominant-column trick (needed because this fixture is decoded
// through `Engine::generate`, not just loaded).
// ---------------------------------------------------------------------

const GLM_HIDDEN: usize = 32;
const GLM_N_LAYERS: usize = 4;
const GLM_N_HEADS: usize = 2;
const GLM_VOCAB: usize = 12;
const GLM_Q_LORA: usize = 16;
const GLM_KV_LORA: usize = 16;
const GLM_QK_NOPE: usize = 8;
const GLM_QK_ROPE: usize = 8;
const GLM_V_HEAD: usize = 16;
const GLM_N_ROUTED_EXPERTS: usize = 8;
const GLM_TOP_K: usize = 2;
const GLM_N_SHARED_EXPERTS: usize = 1;
const GLM_MOE_FFN: usize = 16;
const GLM_DENSE_FFN: usize = 24;
const GLM_FIRST_K_DENSE: usize = 1;
const GLM_INDEX_N_HEADS: usize = 4;
const GLM_INDEX_HEAD_DIM: usize = 8;

/// Writes a tiny synthetic GLM-5.2 (`glm_moe_dsa`)-shaped SafeTensors
/// checkpoint: 4 layers (1 dense + 3 MoE), hidden=32, 2 heads, Q-LoRA
/// (rank 16) + compressed-KV MLA (kv_lora=16, qk_nope=8, qk_rope=8,
/// v_head=16), 8 routed experts (top-2) + 1 shared expert, aux-loss-free
/// routing bias, F32 per-expert projections, plus the five per-layer DSA
/// "lightning indexer" tensors (`self_attn.indexer.*`, 4 indexer heads x
/// 8-dim). `index_topk` is a parameter (not a fixed constant) so tests can
/// force sparsity by passing a small value against a longer prompt, or pass
/// something >= the prompt length to force the dense-equivalence bypass.
///
/// Returns the owning `TempDir` (keep it alive for the file's lifetime) and
/// the model directory path. Callers that go through `Engine::load` (which
/// requires a tokenizer for the SafeTensors path) still need to write a
/// `tokenizer.json` into the returned directory themselves.
pub fn write_tiny_glm_safetensors(index_topk: usize) -> (tempfile::TempDir, std::path::PathBuf) {
    write_tiny_glm_safetensors_scheduled(index_topk, 4, 1)
}

/// [`write_tiny_glm_safetensors`] with the indexer schedule chosen by the
/// caller, so tests can pin which layers `DsaConfig::layer_is_scheduled`
/// selects — including a frequency high enough that no layer indexes at all,
/// which must be indistinguishable from running with DSA off.
pub fn write_tiny_glm_safetensors_scheduled(
    index_topk: usize,
    index_topk_freq: usize,
    index_skip_topk_offset: usize,
) -> (tempfile::TempDir, std::path::PathBuf) {
    let dir = tempfile::TempDir::new().unwrap();

    let config = serde_json::json!({
        "model_type": "glm_moe_dsa",
        "architectures": ["GlmMoeDsaForCausalLM"],
        "hidden_size": GLM_HIDDEN,
        "num_hidden_layers": GLM_N_LAYERS,
        "num_attention_heads": GLM_N_HEADS,
        "num_key_value_heads": GLM_N_HEADS,
        "q_lora_rank": GLM_Q_LORA,
        "kv_lora_rank": GLM_KV_LORA,
        "qk_nope_head_dim": GLM_QK_NOPE,
        "qk_rope_head_dim": GLM_QK_ROPE,
        "v_head_dim": GLM_V_HEAD,
        "head_dim": GLM_QK_NOPE + GLM_QK_ROPE,
        "n_routed_experts": GLM_N_ROUTED_EXPERTS,
        "num_experts_per_tok": GLM_TOP_K,
        "n_shared_experts": GLM_N_SHARED_EXPERTS,
        "moe_intermediate_size": GLM_MOE_FFN,
        "intermediate_size": GLM_DENSE_FFN,
        "first_k_dense_replace": GLM_FIRST_K_DENSE,
        "moe_layer_freq": 1,
        "scoring_func": "sigmoid",
        "topk_method": "noaux_tc",
        "norm_topk_prob": true,
        "routed_scaling_factor": 2.5,
        "n_group": 1,
        "topk_group": 1,
        "rms_norm_eps": 1e-5,
        "vocab_size": GLM_VOCAB,
        "max_position_embeddings": 128,
        "rope_interleave": true,
        "index_n_heads": GLM_INDEX_N_HEADS,
        "index_head_dim": GLM_INDEX_HEAD_DIM,
        "index_topk": index_topk,
        "index_topk_freq": index_topk_freq,
        "index_skip_topk_offset": index_skip_topk_offset,
    });

    write_moe_safetensors_common(
        dir.path(),
        config,
        MoeFixtureDims {
            vocab: GLM_VOCAB,
            hidden: GLM_HIDDEN,
            n_layers: GLM_N_LAYERS,
            n_heads: GLM_N_HEADS,
            num_experts: GLM_N_ROUTED_EXPERTS,
            expert_ffn: GLM_MOE_FFN,
            dense_layers: (0..GLM_FIRST_K_DENSE).collect(),
            dense_intermediate: Some(GLM_DENSE_FFN),
            n_shared_experts: GLM_N_SHARED_EXPERTS,
            score_correction_bias: true,
            expert_dtype: StExpertDtype::F32,
            lm_head_dominant_col: Some(3),
        },
        AttnBlock::Mla {
            q_lora: Some(GLM_Q_LORA),
            kv_lora: GLM_KV_LORA,
            qk_nope: GLM_QK_NOPE,
            qk_rope: GLM_QK_ROPE,
            v_head: GLM_V_HEAD,
            indexer: Some(IndexerDims {
                n_heads: GLM_INDEX_N_HEADS,
                head_dim: GLM_INDEX_HEAD_DIM,
            }),
        },
    );

    let path = dir.path().to_path_buf();
    (dir, path)
}

// ---------------------------------------------------------------------
// GLM-5.2 GGUF `glm-dsa` metadata fixture.
//
// `tests/glm_gguf_load.rs`'s real-checkpoint tests are gated on an ~800GB
// GGUF that only exists on one host, so on any other host (including CI)
// the `glm-dsa.*` GGUF key STRINGS this loader reads
// (`src/model/loader.rs`'s `parse_config`) are never exercised — a typo'd
// key name would silently fall back to its default and only surface once
// someone runs the real model. This synthetic fixture pins those key
// strings without the checkpoint: `ModelLoader::load` only needs
// `GgufFile::open` + the metadata -> `ModelConfig` mapping to succeed, not
// a full tensor set, so no `blk.N.*` tensors are written at all — the
// lightest path that still round-trips the real key names.
// ---------------------------------------------------------------------

/// Real GLM-5.2 indexer dims (pinned by inspecting unsloth/GLM-5.2-GGUF),
/// deliberately kept exact even though every other dim in this fixture is
/// tiny, so the test asserts the real numbers, not placeholders.
pub const GLM_DSA_INDEX_N_HEADS: u32 = 32;
pub const GLM_DSA_INDEX_HEAD_DIM: u32 = 128;
pub const GLM_DSA_INDEX_TOPK: u32 = 2048;

/// `block_count` for the synthetic fixture; combined with
/// `GLM_DSA_NEXTN_PREDICT_LAYERS` the expected `num_layers` is
/// `GLM_DSA_BLOCK_COUNT - GLM_DSA_NEXTN_PREDICT_LAYERS` (3).
pub const GLM_DSA_BLOCK_COUNT: u32 = 4;
pub const GLM_DSA_NEXTN_PREDICT_LAYERS: u32 = 1;

/// Writes a minimal synthetic `glm-dsa` GGUF: metadata only, no tensors.
/// Covers every key `ModelLoader::parse_config`'s glm-dsa path reads
/// (`src/model/loader.rs`), namespaced under the real GGUF arch string
/// `"glm-dsa"` (not `as_str()`'s HF-style `"glm_moe_dsa"` model_type) —
/// including the three DSA-specific `attention.indexer.*` keys, set to the
/// real pinned values rather than placeholders.
///
/// Returns the owning `TempDir` (keep it alive for the file's lifetime) and
/// the GGUF path.
pub fn write_tiny_glm_dsa_gguf() -> (tempfile::TempDir, std::path::PathBuf) {
    write_tiny_glm_dsa_gguf_with_layer_counts(GLM_DSA_BLOCK_COUNT, GLM_DSA_NEXTN_PREDICT_LAYERS)
}

/// [`write_tiny_glm_dsa_gguf`] with `block_count` and `nextn_predict_layers`
/// chosen by the caller, so tests can write the malformed combinations the
/// loader must reject (`nextn > block_count`, and the two equal, which leaves
/// zero transformer layers).
pub fn write_tiny_glm_dsa_gguf_with_layer_counts(
    block_count: u32,
    nextn_predict_layers: u32,
) -> (tempfile::TempDir, std::path::PathBuf) {
    let dir = tempfile::TempDir::new().unwrap();
    let path = dir.path().join("tiny_glm_dsa.gguf");

    let arch = "glm-dsa";
    const HIDDEN: u32 = 32;
    const N_HEADS: u32 = 2;
    const N_EXPERTS: u32 = 4;
    const TOP_K: u32 = 2;

    let b = GgufBuilder::new()
        .version(3)
        .architecture(arch)
        .metadata(
            format!("{arch}.embedding_length"),
            MetadataValue::Uint32(HIDDEN),
        )
        .metadata(
            format!("{arch}.block_count"),
            MetadataValue::Uint32(block_count),
        )
        .metadata(
            format!("{arch}.nextn_predict_layers"),
            MetadataValue::Uint32(nextn_predict_layers),
        )
        .metadata(
            format!("{arch}.attention.head_count"),
            MetadataValue::Uint32(N_HEADS),
        )
        .metadata(
            format!("{arch}.attention.head_count_kv"),
            MetadataValue::Uint32(N_HEADS),
        )
        .metadata(
            format!("{arch}.attention.key_length"),
            MetadataValue::Uint32(HIDDEN / N_HEADS),
        )
        .metadata(
            format!("{arch}.attention.value_length"),
            MetadataValue::Uint32(HIDDEN / N_HEADS),
        )
        .metadata(
            format!("{arch}.feed_forward_length"),
            MetadataValue::Uint32(HIDDEN * 2),
        )
        .metadata(format!("{arch}.vocab_size"), MetadataValue::Uint32(16))
        .metadata(
            format!("{arch}.attention.layer_norm_rms_epsilon"),
            MetadataValue::Float32(1e-5),
        )
        .metadata(
            format!("{arch}.rope.freq_base"),
            MetadataValue::Float32(10000.0),
        )
        .metadata(
            format!("{arch}.rope.dimension_count"),
            MetadataValue::Uint32(8),
        )
        // MLA (DeepSeek-V3-shaped) keys the glm-dsa path reuses.
        .metadata(
            format!("{arch}.attention.q_lora_rank"),
            MetadataValue::Uint32(16),
        )
        .metadata(
            format!("{arch}.attention.kv_lora_rank"),
            MetadataValue::Uint32(16),
        )
        .metadata(
            format!("{arch}.attention.key_length_mla"),
            MetadataValue::Uint32(16),
        )
        .metadata(
            format!("{arch}.attention.value_length_mla"),
            MetadataValue::Uint32(16),
        )
        // DeepSeek-V3-style MoE gating/expert keys.
        .metadata(
            format!("{arch}.expert_count"),
            MetadataValue::Uint32(N_EXPERTS),
        )
        .metadata(
            format!("{arch}.expert_used_count"),
            MetadataValue::Uint32(TOP_K),
        )
        .metadata(
            format!("{arch}.expert_shared_count"),
            MetadataValue::Uint32(1),
        )
        .metadata(
            format!("{arch}.expert_feed_forward_length"),
            MetadataValue::Uint32(16),
        )
        .metadata(
            format!("{arch}.leading_dense_block_count"),
            MetadataValue::Uint32(1),
        )
        .metadata(
            format!("{arch}.expert_gating_func"),
            MetadataValue::Uint32(2),
        )
        .metadata(
            format!("{arch}.expert_weights_scale"),
            MetadataValue::Float32(2.5),
        )
        .metadata(
            format!("{arch}.expert_weights_norm"),
            MetadataValue::Bool(true),
        )
        .metadata(
            format!("{arch}.expert_group_count"),
            MetadataValue::Uint32(1),
        )
        .metadata(
            format!("{arch}.expert_group_used_count"),
            MetadataValue::Uint32(1),
        )
        // DSA "lightning indexer" keys — the whole point of this fixture.
        .metadata(
            format!("{arch}.attention.indexer.head_count"),
            MetadataValue::Uint32(GLM_DSA_INDEX_N_HEADS),
        )
        .metadata(
            format!("{arch}.attention.indexer.key_length"),
            MetadataValue::Uint32(GLM_DSA_INDEX_HEAD_DIM),
        )
        .metadata(
            format!("{arch}.attention.indexer.top_k"),
            MetadataValue::Uint32(GLM_DSA_INDEX_TOPK),
        );

    b.write_to_file(&path).expect("write tiny glm-dsa gguf");
    (dir, path)
}

/// Runnable twin of [`write_tiny_glm_dsa_gguf`]: same `glm-dsa` metadata
/// shape, but every tensor the DeepSeek/GLM layer builder loads is written,
/// so the fixture can actually run a forward pass (CPU and the fused CUDA
/// path). `index_topk` becomes `glm-dsa.attention.indexer.top_k`, so callers
/// choose whether DSA is dense-equivalent (large) or genuinely sparse (small)
/// for their prompt length.
///
/// MoE routing is top-2 over 4 experts. Callers that need a different
/// `expert_used_count` — three positions per row is the smallest width at
/// which a routed-expert reduce is associativity-sensitive, and so the
/// smallest at which reduce ORDER is observable at all — use
/// [`write_tiny_glm_dsa_gguf_full_expert_top_k`] directly.
pub fn write_tiny_glm_dsa_gguf_full(index_topk: usize) -> (tempfile::TempDir, std::path::PathBuf) {
    write_tiny_glm_dsa_gguf_full_expert_top_k(index_topk, 2)
}

/// Which MTP/`nextn` shape [`write_tiny_glm_dsa_gguf_full_mtp_shape`] writes.
///
/// The three arms are not stylistic variants — they select three different
/// code paths in `build_deepseek_model`'s nextn probe, and only the loader
/// can tell them apart afterwards (the tables have identical dims and dtype;
/// see `MtpHead::shares_main_token_embd`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MtpShape {
    /// GLM-5.2's real partial-block shape: `enorm`/`hnorm`/`eh_proj`/
    /// `shared_head_norm` plus a full block, and NO `nextn.token_embd` /
    /// `nextn.shared_head`, so the head shares the main model's table and
    /// `lm_head`. The default for every fixture caller.
    SharedTables,
    /// The full-MTP DeepSeek-V3/Kimi shape: the same partial-block tensors
    /// PLUS the head's own `nextn.token_embd` and `nextn.shared_head`. Values
    /// deliberately differ from the main tensors, so a consumer that
    /// substitutes the main table computes something different — which is the
    /// silent divergence the fused GPU path refuses to perform.
    OwnTables,
    /// No MTP at all: `nextn_predict_layers = 0`, `block_count = N_LAYERS`,
    /// and no `blk.{N_LAYERS}` written. The scope gate every MTP allocation
    /// is supposed to sit behind.
    NoMtp,
}

/// [`write_tiny_glm_dsa_gguf_full`] with `glm-dsa.expert_used_count` under
/// caller control. `expert_top_k` must not exceed the fixture's 4 experts.
pub fn write_tiny_glm_dsa_gguf_full_expert_top_k(
    index_topk: usize,
    expert_top_k: usize,
) -> (tempfile::TempDir, std::path::PathBuf) {
    write_tiny_glm_dsa_gguf_full_mtp_shape(index_topk, expert_top_k, MtpShape::SharedTables)
}

/// [`write_tiny_glm_dsa_gguf_full_expert_top_k`] with the MTP/`nextn` block's
/// shape under caller control. See [`MtpShape`].
pub fn write_tiny_glm_dsa_gguf_full_mtp_shape(
    index_topk: usize,
    expert_top_k: usize,
    mtp_shape: MtpShape,
) -> (tempfile::TempDir, std::path::PathBuf) {
    write_tiny_glm_dsa_gguf_full_scheduled(index_topk, expert_top_k, mtp_shape, None)
}

/// [`write_tiny_glm_dsa_gguf_full_mtp_shape`] with an explicit DSA schedule.
///
/// `schedule` is `(index_topk_freq, index_skip_topk_offset)`. Without it the
/// GGUF carries neither key and the loader falls back to GLM-5.2's real
/// values (freq 4, skip 3) -- which, on a four-layer fixture, means NO layer
/// past the dense prefix ever runs the indexer. A test that needs a `Full`
/// layer followed by a `Shared` one (a DSA selection actually being carried)
/// has to say so here; `(2, 0)` gives Full at 1 and 3, Shared at 2.
pub fn write_tiny_glm_dsa_gguf_full_scheduled(
    index_topk: usize,
    expert_top_k: usize,
    mtp_shape: MtpShape,
    schedule: Option<(usize, usize)>,
) -> (tempfile::TempDir, std::path::PathBuf) {
    const HIDDEN: usize = 32;
    const N_LAYERS: usize = 4;
    const N_HEADS: usize = 2;
    const VOCAB: usize = 16;
    const Q_LORA: usize = 16;
    const KV_LORA: usize = 16;
    const QK_ROPE: usize = 8;
    const QK_NOPE: usize = 8; // key_length_mla (16) - rope.dimension_count (8)
    const V_HEAD: usize = 16;
    const N_EXPERTS: usize = 4;
    const EXPERT_FFN: usize = 16;
    const DENSE_FFN: usize = 24;
    const FIRST_K_DENSE: usize = 1;
    const IDX_HEADS: usize = 4;
    // Deliberately WIDER than the indexer's rope width (`rope_dims` comes from
    // `{arch}.rope.dimension_count` == QK_ROPE == 8), so the partial-rope
    // offset `IDX_DIM - rope_dims` is non-zero end to end — 8 of 16 rotated
    // here, mirroring the real model's 64 of 128. With IDX_DIM == QK_ROPE the
    // offset is always 0 and no fixture-based test can distinguish partial rope
    // from full rope.
    const IDX_DIM: usize = 16;

    assert!(
        (1..=N_EXPERTS).contains(&expert_top_k),
        "expert_top_k {expert_top_k} must be in 1..={N_EXPERTS}"
    );

    let dir = tempfile::TempDir::new().unwrap();
    let path = dir.path().join("tiny_glm_dsa_full.gguf");
    let arch = "glm-dsa";
    let qk_head = QK_NOPE + QK_ROPE;

    // Deterministic, non-uniform, small-magnitude values, decorrelated by
    // `seed` (uniform weights tie logits and make greedy argmax
    // nondeterministic under rayon reduction order).
    fn vals(n: usize, seed: u32) -> Vec<u8> {
        (0..n)
            .flat_map(|i| {
                let x = (i as f32) * 0.7 + (seed as f32) * 1.3;
                (0.02 * x.sin()).to_le_bytes()
            })
            .collect()
    }
    fn ones(n: usize) -> Vec<u8> {
        (0..n).flat_map(|_| 1.0f32.to_le_bytes()).collect()
    }
    fn zeros(n: usize) -> Vec<u8> {
        (0..n).flat_map(|_| 0.0f32.to_le_bytes()).collect()
    }
    let f32t = |name: String, dims: Vec<u64>, data: Vec<u8>| {
        TensorToWrite::new(name, dims, GgmlType::F32, data)
    };

    let mut b = GgufBuilder::new()
        .version(3)
        .architecture(arch)
        .metadata(
            format!("{arch}.embedding_length"),
            MetadataValue::Uint32(HIDDEN as u32),
        )
        .metadata(
            format!("{arch}.block_count"),
            MetadataValue::Uint32(match mtp_shape {
                MtpShape::NoMtp => N_LAYERS as u32,
                _ => (N_LAYERS + 1) as u32,
            }),
        )
        .metadata(
            format!("{arch}.nextn_predict_layers"),
            MetadataValue::Uint32(match mtp_shape {
                MtpShape::NoMtp => 0,
                _ => 1,
            }),
        )
        .metadata(
            format!("{arch}.attention.head_count"),
            MetadataValue::Uint32(N_HEADS as u32),
        )
        .metadata(
            format!("{arch}.attention.head_count_kv"),
            MetadataValue::Uint32(N_HEADS as u32),
        )
        .metadata(
            format!("{arch}.attention.key_length"),
            MetadataValue::Uint32((KV_LORA + QK_ROPE) as u32),
        )
        .metadata(
            format!("{arch}.attention.value_length"),
            MetadataValue::Uint32(KV_LORA as u32),
        )
        .metadata(
            format!("{arch}.attention.key_length_mla"),
            MetadataValue::Uint32((QK_NOPE + QK_ROPE) as u32),
        )
        .metadata(
            format!("{arch}.attention.value_length_mla"),
            MetadataValue::Uint32(V_HEAD as u32),
        )
        .metadata(
            format!("{arch}.attention.q_lora_rank"),
            MetadataValue::Uint32(Q_LORA as u32),
        )
        .metadata(
            format!("{arch}.attention.kv_lora_rank"),
            MetadataValue::Uint32(KV_LORA as u32),
        )
        .metadata(
            format!("{arch}.feed_forward_length"),
            MetadataValue::Uint32(DENSE_FFN as u32),
        )
        .metadata(
            format!("{arch}.vocab_size"),
            MetadataValue::Uint32(VOCAB as u32),
        )
        .metadata(
            format!("{arch}.attention.layer_norm_rms_epsilon"),
            MetadataValue::Float32(1e-5),
        )
        .metadata(
            format!("{arch}.rope.freq_base"),
            MetadataValue::Float32(10000.0),
        )
        .metadata(
            format!("{arch}.rope.dimension_count"),
            MetadataValue::Uint32(QK_ROPE as u32),
        )
        .metadata(
            format!("{arch}.expert_count"),
            MetadataValue::Uint32(N_EXPERTS as u32),
        )
        .metadata(
            format!("{arch}.expert_used_count"),
            MetadataValue::Uint32(expert_top_k as u32),
        )
        .metadata(
            format!("{arch}.expert_shared_count"),
            MetadataValue::Uint32(1),
        )
        .metadata(
            format!("{arch}.expert_feed_forward_length"),
            MetadataValue::Uint32(EXPERT_FFN as u32),
        )
        .metadata(
            format!("{arch}.leading_dense_block_count"),
            MetadataValue::Uint32(FIRST_K_DENSE as u32),
        )
        .metadata(
            format!("{arch}.expert_gating_func"),
            MetadataValue::Uint32(2),
        )
        .metadata(
            format!("{arch}.expert_weights_scale"),
            MetadataValue::Float32(2.5),
        )
        .metadata(
            format!("{arch}.expert_weights_norm"),
            MetadataValue::Bool(true),
        )
        .metadata(
            format!("{arch}.expert_group_count"),
            MetadataValue::Uint32(1),
        )
        .metadata(
            format!("{arch}.expert_group_used_count"),
            MetadataValue::Uint32(1),
        )
        .metadata(
            format!("{arch}.attention.indexer.head_count"),
            MetadataValue::Uint32(IDX_HEADS as u32),
        )
        .metadata(
            format!("{arch}.attention.indexer.key_length"),
            MetadataValue::Uint32(IDX_DIM as u32),
        )
        .metadata(
            format!("{arch}.attention.indexer.top_k"),
            MetadataValue::Uint32(index_topk as u32),
        )
        .metadata(
            "tokenizer.ggml.tokens",
            MetadataValue::Array(MetadataArray {
                values: (0..VOCAB)
                    .map(|i| MetadataValue::String(format!("<tok{i}>")))
                    .collect(),
            }),
        );
    if let Some((freq, skip)) = schedule {
        b = b
            .metadata(
                format!("{arch}.attention.indexer.topk_frequency"),
                MetadataValue::Uint32(freq as u32),
            )
            .metadata(
                format!("{arch}.attention.indexer.skip_topk_offset"),
                MetadataValue::Uint32(skip as u32),
            );
    }

    b = b.tensor(f32t(
        "token_embd.weight".into(),
        vec![HIDDEN as u64, VOCAB as u64],
        vals(HIDDEN * VOCAB, 1),
    ));
    b = b.tensor(f32t(
        "output_norm.weight".into(),
        vec![HIDDEN as u64],
        ones(HIDDEN),
    ));
    // Dominant column per output row keeps greedy argmax deterministic.
    //
    // Layout note: GGUF `Linear` weights declared `[in, out]` are COLUMN-MAJOR
    // in memory (element (i, j) lives at `i + j * in_features`, per
    // `backend::cpu::ops::vec_mat`). So `out[v * HIDDEN + 3]` below is element
    // (i=3, j=v): hidden dim 3's weight for vocab entry `v`. The buffer is
    // therefore written as VOCAB consecutive HIDDEN-wide columns — do NOT
    // transpose it into VOCAB-wide rows.
    {
        let mut out: Vec<f32> = (0..HIDDEN * VOCAB)
            .map(|i| 0.02 * ((i as f32) * 0.7 + 2.6).sin())
            .collect();
        for row in 0..VOCAB {
            out[row * HIDDEN + 3] += 5.0 + row as f32 * 0.01;
        }
        let bytes = out.iter().flat_map(|f| f.to_le_bytes()).collect();
        b = b.tensor(f32t(
            "output.weight".into(),
            vec![HIDDEN as u64, VOCAB as u64],
            bytes,
        ));
    }

    // Emits the full tensor set for transformer block `l` (attention, DSA
    // indexer, and either the dense or MoE FFN). Factored out so the GLM-5.2
    // MTP block at index `mtp` (below) can be emitted with the identical
    // tensor set the real GGUF carries for `blk.{mtp}` — including its own
    // `indexer.*`, which the real checkpoint has for every block, MTP
    // included.
    let emit_block = |mut b: GgufBuilder, l: usize| -> GgufBuilder {
        let p = format!("blk.{l}");
        let seed = 100 * (l as u32 + 1);
        b = b.tensor(f32t(
            format!("{p}.attn_norm.weight"),
            vec![HIDDEN as u64],
            ones(HIDDEN),
        ));
        b = b.tensor(f32t(
            format!("{p}.ffn_norm.weight"),
            vec![HIDDEN as u64],
            ones(HIDDEN),
        ));

        // MLA: Q-LoRA triple + compressed KV + output.
        b = b.tensor(f32t(
            format!("{p}.attn_q_a.weight"),
            vec![HIDDEN as u64, Q_LORA as u64],
            vals(HIDDEN * Q_LORA, seed + 1),
        ));
        b = b.tensor(f32t(
            format!("{p}.attn_q_a_norm.weight"),
            vec![Q_LORA as u64],
            ones(Q_LORA),
        ));
        b = b.tensor(f32t(
            format!("{p}.attn_q_b.weight"),
            vec![Q_LORA as u64, (N_HEADS * qk_head) as u64],
            vals(Q_LORA * N_HEADS * qk_head, seed + 2),
        ));
        b = b.tensor(f32t(
            format!("{p}.attn_kv_a_mqa.weight"),
            vec![HIDDEN as u64, (KV_LORA + QK_ROPE) as u64],
            vals(HIDDEN * (KV_LORA + QK_ROPE), seed + 3),
        ));
        b = b.tensor(f32t(
            format!("{p}.attn_kv_a_norm.weight"),
            vec![KV_LORA as u64],
            ones(KV_LORA),
        ));
        b = b.tensor(f32t(
            format!("{p}.attn_kv_b.weight"),
            vec![KV_LORA as u64, (N_HEADS * (QK_NOPE + V_HEAD)) as u64],
            vals(KV_LORA * N_HEADS * (QK_NOPE + V_HEAD), seed + 4),
        ));
        b = b.tensor(f32t(
            format!("{p}.attn_output.weight"),
            vec![(N_HEADS * V_HEAD) as u64, HIDDEN as u64],
            vals(N_HEADS * V_HEAD * HIDDEN, seed + 5),
        ));

        // DSA lightning indexer (every glm-dsa block owns one).
        let ip = format!("{p}.indexer");
        b = b.tensor(f32t(
            format!("{ip}.attn_q_b.weight"),
            vec![Q_LORA as u64, (IDX_HEADS * IDX_DIM) as u64],
            vals(Q_LORA * IDX_HEADS * IDX_DIM, seed + 10),
        ));
        b = b.tensor(f32t(
            format!("{ip}.attn_k.weight"),
            vec![HIDDEN as u64, IDX_DIM as u64],
            vals(HIDDEN * IDX_DIM, seed + 11),
        ));
        b = b.tensor(f32t(
            format!("{ip}.k_norm.weight"),
            vec![IDX_DIM as u64],
            ones(IDX_DIM),
        ));
        b = b.tensor(f32t(
            format!("{ip}.k_norm.bias"),
            vec![IDX_DIM as u64],
            zeros(IDX_DIM),
        ));
        b = b.tensor(f32t(
            format!("{ip}.proj.weight"),
            vec![HIDDEN as u64, IDX_HEADS as u64],
            vals(HIDDEN * IDX_HEADS, seed + 12),
        ));

        if l < FIRST_K_DENSE {
            b = b.tensor(f32t(
                format!("{p}.ffn_gate.weight"),
                vec![HIDDEN as u64, DENSE_FFN as u64],
                vals(HIDDEN * DENSE_FFN, seed + 20),
            ));
            b = b.tensor(f32t(
                format!("{p}.ffn_up.weight"),
                vec![HIDDEN as u64, DENSE_FFN as u64],
                vals(HIDDEN * DENSE_FFN, seed + 21),
            ));
            b = b.tensor(f32t(
                format!("{p}.ffn_down.weight"),
                vec![DENSE_FFN as u64, HIDDEN as u64],
                vals(DENSE_FFN * HIDDEN, seed + 22),
            ));
            return b;
        }

        // MoE: router (+ noaux_tc correction bias), shared expert, fused
        // 3D routed expert banks (the loader splits them per expert).
        b = b.tensor(f32t(
            format!("{p}.ffn_gate_inp.weight"),
            vec![HIDDEN as u64, N_EXPERTS as u64],
            vals(HIDDEN * N_EXPERTS, seed + 30),
        ));
        b = b.tensor(f32t(
            format!("{p}.exp_probs_b.bias"),
            vec![N_EXPERTS as u64],
            zeros(N_EXPERTS),
        ));
        b = b.tensor(f32t(
            format!("{p}.ffn_gate_shexp.weight"),
            vec![HIDDEN as u64, EXPERT_FFN as u64],
            vals(HIDDEN * EXPERT_FFN, seed + 40),
        ));
        b = b.tensor(f32t(
            format!("{p}.ffn_up_shexp.weight"),
            vec![HIDDEN as u64, EXPERT_FFN as u64],
            vals(HIDDEN * EXPERT_FFN, seed + 41),
        ));
        b = b.tensor(f32t(
            format!("{p}.ffn_down_shexp.weight"),
            vec![EXPERT_FFN as u64, HIDDEN as u64],
            vals(EXPERT_FFN * HIDDEN, seed + 42),
        ));
        b = b.tensor(f32t(
            format!("{p}.ffn_gate_exps.weight"),
            vec![HIDDEN as u64, EXPERT_FFN as u64, N_EXPERTS as u64],
            vals(HIDDEN * EXPERT_FFN * N_EXPERTS, seed + 50),
        ));
        b = b.tensor(f32t(
            format!("{p}.ffn_up_exps.weight"),
            vec![HIDDEN as u64, EXPERT_FFN as u64, N_EXPERTS as u64],
            vals(HIDDEN * EXPERT_FFN * N_EXPERTS, seed + 51),
        ));
        b = b.tensor(f32t(
            format!("{p}.ffn_down_exps.weight"),
            vec![EXPERT_FFN as u64, HIDDEN as u64, N_EXPERTS as u64],
            vals(EXPERT_FFN * HIDDEN * N_EXPERTS, seed + 52),
        ));
        b
    };

    for l in 0..N_LAYERS {
        b = emit_block(b, l);
    }

    // GLM-shaped PARTIAL nextn block: eh_proj/enorm/hnorm/shared_head_norm
    // plus a full block, but NO nextn.token_embd and NO nextn.shared_head.
    // GLM-5.2 reuses the main token_embd/lm_head, so omitting them here is
    // what exercises the sharing path rather than the own-tensor path. Do
    // NOT "fix" this by adding them for the default shape: a fixture that
    // supplies its own copies makes the shared and own-tensor paths
    // indistinguishable, which is the same class of mistake as
    // IDX_DIM == QK_ROPE masking partial rope. `MtpShape::OwnTables` adds
    // them deliberately, as a SEPARATE fixture, for the one test that needs
    // the full-MTP shape.
    if mtp_shape == MtpShape::NoMtp {
        b.write_to_file(&path)
            .expect("write runnable tiny glm-dsa gguf");
        return (dir, path);
    }
    let mtp = N_LAYERS;
    b = b.tensor(f32t(
        format!("blk.{mtp}.nextn.enorm.weight"),
        vec![HIDDEN as u64],
        ones(HIDDEN),
    ));
    b = b.tensor(f32t(
        format!("blk.{mtp}.nextn.hnorm.weight"),
        vec![HIDDEN as u64],
        ones(HIDDEN),
    ));
    b = b.tensor(f32t(
        format!("blk.{mtp}.nextn.shared_head_norm.weight"),
        vec![HIDDEN as u64],
        ones(HIDDEN),
    ));
    // eh_proj: [2*HIDDEN, HIDDEN] column-major (GGUF Linear is [in, out];
    // see the layout note at the top of this fixture).
    b = b.tensor(f32t(
        format!("blk.{mtp}.nextn.eh_proj.weight"),
        vec![(2 * HIDDEN) as u64, HIDDEN as u64],
        vals(2 * HIDDEN * HIDDEN, 900),
    ));
    if mtp_shape == MtpShape::OwnTables {
        // Full-MTP (DeepSeek-V3/Kimi) shape: the head brings its own
        // embedding table and its own output projection. Seeded differently
        // from the main `token_embd` (seed 1) and `output.weight` on purpose
        // — a consumer that silently substitutes the main tensors must
        // compute something OTHER than what the CPU `MtpHead::forward`
        // computes here, or the fixture proves nothing.
        b = b.tensor(f32t(
            format!("blk.{mtp}.nextn.token_embd.weight"),
            vec![HIDDEN as u64, VOCAB as u64],
            vals(HIDDEN * VOCAB, 901),
        ));
        b = b.tensor(f32t(
            format!("blk.{mtp}.nextn.shared_head.weight"),
            vec![HIDDEN as u64, VOCAB as u64],
            vals(HIDDEN * VOCAB, 902),
        ));
    }

    // The MTP block's own transformer block (attention, indexer, MoE FFN) —
    // the real GLM-5.2 GGUF carries `blk.78.indexer.*` for its MTP block too.
    b = emit_block(b, mtp);

    b.write_to_file(&path)
        .expect("write runnable tiny glm-dsa gguf");
    (dir, path)
}

// ---------------------------------------------------------------------
// qwen4exp tiny GGUF fixture.
//
// Port of `src/model/qwen4exp.rs`'s `write_qwen4exp_model_gguf` fixture
// (`ple_rows = 8`, `table_seed = 1`, `ratio = 2`, 2D `[n_embd, hc]` grouped
// gammas, no expert scale). It lives
// here because integration tests cannot reach the crate's `#[cfg(test)]`
// fixture module; the tensor set, shapes, order and seeds mirror that writer.
// ---------------------------------------------------------------------

const QE_N_EMBD: usize = 16;
const QE_VOCAB: usize = 32;
const QE_HC: usize = 3;
const QE_HC_LR: usize = 4;
const QE_N_HEAD: usize = 4;
const QE_N_KV: usize = 2;
const QE_HEAD_DIM: usize = 4;
const QE_IDX_HEAD: usize = 4;
const QE_IDX_N_HEAD: usize = 2;
const QE_IDX_TOP_K: usize = 4;
const QE_SSM_STATE: usize = 4;
const QE_SSM_INNER: usize = 8;
const QE_SSM_DT: usize = 2;
const QE_SSM_GROUP: usize = 1;
const QE_CONV: usize = 2;
const QE_N_EXPERTS: usize = 3;
const QE_FF_EXP: usize = 6;
const QE_FF_SHEXP: usize = 5;
const QE_PLE_HEADS: usize = 2;
const QE_PLE_ROWDIM: usize = QE_N_EMBD / QE_PLE_HEADS;

fn qe_fill(n: usize, seed: u32) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let x = (i as u32)
                .wrapping_mul(2_654_435_761)
                .wrapping_add(seed.wrapping_mul(97));
            0.1 + 0.9 * (x as f32 / u32::MAX as f32)
        })
        .collect()
}

fn qe_tensor_scaled(
    b: GgufBuilder,
    name: &str,
    dims: &[u64],
    seed: u32,
    scale: f32,
) -> GgufBuilder {
    let n: usize = dims.iter().map(|&d| d as usize).product();
    let bytes: Vec<u8> = qe_fill(n, seed)
        .iter()
        .flat_map(|v| (v * scale).to_le_bytes())
        .collect();
    b.tensor(TensorToWrite::new(
        name,
        dims.to_vec(),
        GgmlType::F32,
        bytes,
    ))
}

fn qe_tensor(b: GgufBuilder, name: &str, dims: &[u64], seed: u32) -> GgufBuilder {
    qe_tensor_scaled(b, name, dims, seed, 1.0)
}

/// Writes the tiny synthetic `qwen4exp` fixture (4 layers, asymmetries
/// deliberate: `n_embd != hc`, `n_head != n_kv`; layers 0-2 gated DeltaNet +
/// PLE on layer 2, layer 3 QSA compressed attention (compress ratio 2)).
///
/// Returns the owning `TempDir` (keep it alive) and the GGUF path.
pub fn write_tiny_qwen4exp_gguf() -> (tempfile::TempDir, std::path::PathBuf) {
    write_tiny_qwen4exp_gguf_inner(false)
}

/// [`write_tiny_qwen4exp_gguf`] plus an explicit BOS (`<tok1>`,
/// `add_bos_token = true`). The `<tokN>` vocabulary encodes no text, so a
/// rendered chat prompt is only non-empty through its BOS; the text-chat
/// (cluster gateway) tests use this one.
#[allow(dead_code)]
pub fn write_tiny_qwen4exp_chat_gguf() -> (tempfile::TempDir, std::path::PathBuf) {
    write_tiny_qwen4exp_gguf_inner(true)
}

fn write_tiny_qwen4exp_gguf_inner(chat_bos: bool) -> (tempfile::TempDir, std::path::PathBuf) {
    let dir = tempfile::TempDir::new().unwrap();
    let path = dir.path().join("tiny_qwen4exp.gguf");

    let u32_arr = |v: &[u32]| {
        MetadataValue::Array(MetadataArray {
            values: v.iter().map(|&x| MetadataValue::Uint32(x)).collect(),
        })
    };
    let u64_arr = |v: &[u64]| {
        MetadataValue::Array(MetadataArray {
            values: v.iter().map(|&x| MetadataValue::Uint64(x)).collect(),
        })
    };
    // `rope.dimension_sections` is read as an Int32 array.
    let i32_arr = |v: &[i32]| {
        MetadataValue::Array(MetadataArray {
            values: v.iter().map(|&x| MetadataValue::Int32(x)).collect(),
        })
    };

    let mut b = GgufBuilder::new()
        .version(3)
        .architecture("qwen4exp")
        .metadata(
            "qwen4exp.vocab_size",
            MetadataValue::Uint32(QE_VOCAB as u32),
        )
        .metadata(
            "qwen4exp.embedding_length",
            MetadataValue::Uint32(QE_N_EMBD as u32),
        )
        .metadata("qwen4exp.block_count", MetadataValue::Uint32(4))
        .metadata("qwen4exp.context_length", MetadataValue::Uint32(64))
        .metadata(
            "qwen4exp.attention.head_count",
            MetadataValue::Uint32(QE_N_HEAD as u32),
        )
        .metadata(
            "qwen4exp.attention.head_count_kv",
            MetadataValue::Uint32(QE_N_KV as u32),
        )
        .metadata(
            "qwen4exp.attention.key_length",
            MetadataValue::Uint32(QE_HEAD_DIM as u32),
        )
        .metadata(
            "qwen4exp.attention.value_length",
            MetadataValue::Uint32(QE_HEAD_DIM as u32),
        )
        .metadata(
            "qwen4exp.attention.layer_norm_rms_epsilon",
            MetadataValue::Float32(1e-5),
        )
        .metadata("qwen4exp.rope.freq_base", MetadataValue::Float32(10_000.0))
        .metadata(
            "qwen4exp.rope.dimension_count",
            MetadataValue::Uint32(QE_HEAD_DIM as u32),
        )
        .metadata("qwen4exp.rope.dimension_sections", i32_arr(&[1, 1, 1, 1]))
        .metadata(
            "qwen4exp.hyper_connection.count",
            MetadataValue::Uint32(QE_HC as u32),
        )
        .metadata(
            "qwen4exp.hyper_connection.low_rank",
            MetadataValue::Uint32(QE_HC_LR as u32),
        )
        .metadata(
            "qwen4exp.attention.indexer.head_count",
            MetadataValue::Uint32(QE_IDX_N_HEAD as u32),
        )
        .metadata(
            "qwen4exp.attention.indexer.key_length",
            MetadataValue::Uint32(QE_IDX_HEAD as u32),
        )
        .metadata(
            "qwen4exp.attention.indexer.top_k",
            MetadataValue::Uint32(QE_IDX_TOP_K as u32),
        )
        .metadata("qwen4exp.attention.compress_ratios", u32_arr(&[0, 0, 0, 2]))
        .metadata("qwen4exp.full_attention_interval", MetadataValue::Uint32(4))
        .metadata(
            "qwen4exp.expert_count",
            MetadataValue::Uint32(QE_N_EXPERTS as u32),
        )
        .metadata("qwen4exp.expert_used_count", MetadataValue::Uint32(1))
        .metadata(
            "qwen4exp.expert_feed_forward_length",
            MetadataValue::Uint32(QE_FF_EXP as u32),
        )
        .metadata(
            "qwen4exp.expert_shared_feed_forward_length",
            MetadataValue::Uint32(QE_FF_SHEXP as u32),
        )
        .metadata(
            "qwen4exp.ssm.conv_kernel",
            MetadataValue::Uint32(QE_CONV as u32),
        )
        .metadata(
            "qwen4exp.ssm.inner_size",
            MetadataValue::Uint32(QE_SSM_INNER as u32),
        )
        .metadata(
            "qwen4exp.ssm.state_size",
            MetadataValue::Uint32(QE_SSM_STATE as u32),
        )
        .metadata(
            "qwen4exp.ssm.time_step_rank",
            MetadataValue::Uint32(QE_SSM_DT as u32),
        )
        .metadata(
            "qwen4exp.ssm.group_count",
            MetadataValue::Uint32(QE_SSM_GROUP as u32),
        )
        .metadata("qwen4exp.ple.layers", u32_arr(&[2]))
        .metadata("qwen4exp.ple.ngram_size", MetadataValue::Uint32(3))
        .metadata("qwen4exp.ple.heads_per_ngram", MetadataValue::Uint32(1))
        .metadata(
            "qwen4exp.ple.conv_kernel",
            MetadataValue::Uint32(QE_CONV as u32),
        )
        .metadata("qwen4exp.ple.eos_token_id", MetadataValue::Uint32(2))
        .metadata("qwen4exp.ple.layer_multipliers", u64_arr(&[1, 2, 3]))
        .metadata("qwen4exp.ple.head_offsets", u64_arr(&[0, 4]))
        .metadata("qwen4exp.ple.head_vocab_sizes", u64_arr(&[4, 4]))
        .metadata(
            "qwen4exp.embedding_length_per_layer_input",
            MetadataValue::Uint32(QE_PLE_ROWDIM as u32),
        )
        .metadata(
            "tokenizer.ggml.model",
            MetadataValue::String("llama".into()),
        )
        .metadata(
            "tokenizer.ggml.tokens",
            MetadataValue::Array(MetadataArray {
                values: (0..QE_VOCAB)
                    .map(|i| MetadataValue::String(format!("<tok{i}>")))
                    .collect(),
            }),
        );
    if chat_bos {
        b = b
            .metadata("tokenizer.ggml.bos_token_id", MetadataValue::Uint32(1))
            .metadata("tokenizer.ggml.add_bos_token", MetadataValue::Bool(true));
    }

    let hc_dim = (QE_HC * QE_N_EMBD) as u64;
    b = qe_tensor(
        b,
        "token_embd.weight",
        &[QE_N_EMBD as u64, QE_VOCAB as u64],
        1,
    );
    b = qe_tensor(
        b,
        "output_hc_norm.weight",
        &[QE_N_EMBD as u64, QE_HC as u64],
        2,
    );
    b = qe_tensor(b, "output_hc_down.weight", &[hc_dim, QE_HC_LR as u64], 3);
    b = qe_tensor(b, "output_hc_up.weight", &[QE_HC_LR as u64, hc_dim], 4);

    for il in 0..4u32 {
        let s = 10 + il * 100;
        let p = format!("blk.{il}");
        b = qe_tensor(
            b,
            &format!("{p}.hc_attn_norm.weight"),
            &[QE_N_EMBD as u64, QE_HC as u64],
            s + 1,
        );
        b = qe_tensor(
            b,
            &format!("{p}.hc_attn_down.weight"),
            &[hc_dim, QE_HC_LR as u64],
            s + 2,
        );
        b = qe_tensor(
            b,
            &format!("{p}.hc_attn_up.weight"),
            &[QE_HC_LR as u64, hc_dim],
            s + 3,
        );
        b = qe_tensor(
            b,
            &format!("{p}.hc_attn_inject.weight"),
            &[hc_dim, QE_HC as u64],
            s + 4,
        );
        b = qe_tensor(
            b,
            &format!("{p}.hc_ffn_norm.weight"),
            &[QE_N_EMBD as u64, QE_HC as u64],
            s + 5,
        );
        b = qe_tensor(
            b,
            &format!("{p}.hc_ffn_down.weight"),
            &[hc_dim, QE_HC_LR as u64],
            s + 6,
        );
        b = qe_tensor(
            b,
            &format!("{p}.hc_ffn_up.weight"),
            &[QE_HC_LR as u64, hc_dim],
            s + 7,
        );
        b = qe_tensor(
            b,
            &format!("{p}.hc_ffn_inject.weight"),
            &[hc_dim, QE_HC as u64],
            s + 8,
        );

        b = qe_tensor(
            b,
            &format!("{p}.ffn_gate_inp.weight"),
            &[QE_N_EMBD as u64, QE_N_EXPERTS as u64],
            s + 10,
        );
        b = qe_tensor(
            b,
            &format!("{p}.ffn_gate_exps.weight"),
            &[QE_N_EMBD as u64, QE_FF_EXP as u64, QE_N_EXPERTS as u64],
            s + 11,
        );
        b = qe_tensor(
            b,
            &format!("{p}.ffn_up_exps.weight"),
            &[QE_N_EMBD as u64, QE_FF_EXP as u64, QE_N_EXPERTS as u64],
            s + 12,
        );
        b = qe_tensor(
            b,
            &format!("{p}.ffn_down_exps.weight"),
            &[QE_FF_EXP as u64, QE_N_EMBD as u64, QE_N_EXPERTS as u64],
            s + 13,
        );
        b = qe_tensor(
            b,
            &format!("{p}.ffn_gate_inp_shexp.weight"),
            &[QE_N_EMBD as u64],
            s + 14,
        );
        b = qe_tensor(
            b,
            &format!("{p}.ffn_gate_shexp.weight"),
            &[QE_N_EMBD as u64, QE_FF_SHEXP as u64],
            s + 15,
        );
        b = qe_tensor(
            b,
            &format!("{p}.ffn_up_shexp.weight"),
            &[QE_N_EMBD as u64, QE_FF_SHEXP as u64],
            s + 16,
        );
        b = qe_tensor(
            b,
            &format!("{p}.ffn_down_shexp.weight"),
            &[QE_FF_SHEXP as u64, QE_N_EMBD as u64],
            s + 17,
        );

        if il < 3 {
            let qkv_dim = (2 * QE_SSM_GROUP * QE_SSM_STATE + QE_SSM_INNER) as u64;
            b = qe_tensor(
                b,
                &format!("{p}.attn_qkv.weight"),
                &[QE_N_EMBD as u64, qkv_dim],
                s + 20,
            );
            b = qe_tensor(
                b,
                &format!("{p}.attn_gate.weight"),
                &[QE_N_EMBD as u64, QE_SSM_INNER as u64],
                s + 21,
            );
            b = qe_tensor(
                b,
                &format!("{p}.ssm_conv1d.weight"),
                &[QE_CONV as u64, qkv_dim],
                s + 22,
            );
            b = qe_tensor(b, &format!("{p}.ssm_dt.bias"), &[QE_SSM_DT as u64], s + 23);
            b = qe_tensor_scaled(b, &format!("{p}.ssm_a"), &[QE_SSM_DT as u64], s + 24, -1.0);
            b = qe_tensor(
                b,
                &format!("{p}.ssm_beta.weight"),
                &[QE_N_EMBD as u64, QE_SSM_DT as u64],
                s + 25,
            );
            b = qe_tensor(
                b,
                &format!("{p}.ssm_alpha.weight"),
                &[QE_N_EMBD as u64, QE_SSM_DT as u64],
                s + 26,
            );
            b = qe_tensor(
                b,
                &format!("{p}.ssm_norm.weight"),
                &[QE_SSM_STATE as u64],
                s + 27,
            );
            b = qe_tensor(
                b,
                &format!("{p}.ssm_out.weight"),
                &[QE_SSM_INNER as u64, QE_N_EMBD as u64],
                s + 28,
            );
        } else {
            b = qe_tensor(
                b,
                &format!("{p}.attn_q.weight"),
                &[QE_N_EMBD as u64, (2 * QE_N_HEAD * QE_HEAD_DIM) as u64],
                s + 30,
            );
            b = qe_tensor(
                b,
                &format!("{p}.attn_k.weight"),
                &[QE_N_EMBD as u64, (QE_N_KV * QE_HEAD_DIM) as u64],
                s + 31,
            );
            b = qe_tensor(
                b,
                &format!("{p}.attn_v.weight"),
                &[QE_N_EMBD as u64, (QE_N_KV * QE_HEAD_DIM) as u64],
                s + 32,
            );
            b = qe_tensor(
                b,
                &format!("{p}.attn_output.weight"),
                &[(QE_N_HEAD * QE_HEAD_DIM) as u64, QE_N_EMBD as u64],
                s + 33,
            );
            b = qe_tensor(
                b,
                &format!("{p}.attn_q_norm.weight"),
                &[QE_HEAD_DIM as u64],
                s + 34,
            );
            b = qe_tensor(
                b,
                &format!("{p}.attn_k_norm.weight"),
                &[QE_HEAD_DIM as u64],
                s + 35,
            );
            b = qe_tensor(
                b,
                &format!("{p}.indexer.q_proj.weight"),
                &[QE_N_EMBD as u64, (QE_IDX_N_HEAD * QE_IDX_HEAD) as u64],
                s + 36,
            );
            b = qe_tensor(
                b,
                &format!("{p}.indexer.k_proj.weight"),
                &[QE_N_EMBD as u64, QE_IDX_HEAD as u64],
                s + 37,
            );
            b = qe_tensor(
                b,
                &format!("{p}.indexer.q_norm.weight"),
                &[QE_IDX_HEAD as u64],
                s + 38,
            );
            b = qe_tensor(
                b,
                &format!("{p}.indexer.k_norm.weight"),
                &[QE_IDX_HEAD as u64],
                s + 39,
            );
        }
    }

    b = qe_tensor(b, "blk.2.ple_key.weight", &[QE_N_EMBD as u64, hc_dim], 500);
    b = qe_tensor(
        b,
        "blk.2.ple_value.weight",
        &[QE_N_EMBD as u64, QE_N_EMBD as u64],
        501,
    );
    b = qe_tensor(
        b,
        "blk.2.ple_norm_key.weight",
        &[QE_N_EMBD as u64, QE_HC as u64],
        502,
    );
    b = qe_tensor(
        b,
        "blk.2.ple_norm_query.weight",
        &[QE_N_EMBD as u64, QE_HC as u64],
        503,
    );
    b = qe_tensor(
        b,
        "blk.2.ple_norm_conv.weight",
        &[QE_N_EMBD as u64, QE_HC as u64],
        504,
    );
    b = qe_tensor(b, "blk.2.ple_conv1d.weight", &[QE_CONV as u64, hc_dim], 505);
    b = qe_tensor(
        b,
        "per_layer_token_embd.weight",
        &[QE_PLE_ROWDIM as u64, 8],
        1,
    );

    b.write_to_file(&path).expect("write tiny qwen4exp gguf");
    (dir, path)
}

/// Dimensions of a synthetic Qwen3.5 text model written by
/// [`write_qwen35_safetensors_dir`]. Layers are `layers_linear_then_full.0`
/// linear-attention (Gated DeltaNet) blocks followed by
/// `layers_linear_then_full.1` full-attention blocks.
#[derive(Clone, Debug)]
pub struct Qwen35Dims {
    pub hidden: usize,
    pub layers_linear_then_full: (usize, usize),
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub lin_k_heads: usize,
    pub lin_v_heads: usize,
    pub lin_head_dim: usize,
    pub intermediate: usize,
    pub vocab: usize,
}

/// SplitMix64 step: a tiny deterministic generator for fixture weights.
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// How a Qwen3.5 fixture tensor's values are drawn.
#[derive(Clone, Copy)]
enum Qwen35Init {
    /// Uniform with mean `mean` and standard deviation `std`.
    Uniform { mean: f32, std: f32 },
    /// `log(u)` with `u` uniform in `[0.5, 4.0)` (`A_log`).
    LogUniform,
}

/// Write a random Qwen3.5 text checkpoint (`config.json` + bf16
/// `model.safetensors`, HF tensor names, zero-centred decoder norms) into
/// `dir`. `linear_attn.A_log` and `linear_attn.norm.weight` are F32 as in the
/// real checkpoint. The safetensors file is streamed tensor by tensor, so the
/// real-size layers never sit in memory twice.
pub fn write_qwen35_safetensors_dir(dir: &std::path::Path, dims: &Qwen35Dims, seed: u64) {
    use std::io::Write;

    let (n_lin, n_full) = dims.layers_linear_then_full;
    let n_layers = n_lin + n_full;
    let h = dims.hidden;
    let lin_k = dims.lin_k_heads * dims.lin_head_dim;
    let lin_v = dims.lin_v_heads * dims.lin_head_dim;
    let conv_dim = 2 * lin_k + lin_v;
    let layer_types: Vec<&str> = (0..n_layers)
        .map(|i| {
            if i < n_lin {
                "linear_attention"
            } else {
                "full_attention"
            }
        })
        .collect();

    let config = serde_json::json!({
        "architectures": ["Qwen3_5ForCausalLM"],
        "model_type": "qwen3_5_text",
        "dtype": "bfloat16",
        "vocab_size": dims.vocab,
        "hidden_size": h,
        "intermediate_size": dims.intermediate,
        "num_hidden_layers": n_layers,
        "num_attention_heads": dims.heads,
        "num_key_value_heads": dims.kv_heads,
        "hidden_act": "silu",
        "max_position_embeddings": 32768,
        "rms_norm_eps": 1e-6,
        "tie_word_embeddings": false,
        "rope_parameters": {
            "rope_type": "default",
            "rope_theta": 10000000.0,
            "partial_rotary_factor": 0.25,
            "mrope_interleaved": true,
            "mrope_section": [11, 11, 10]
        },
        "attention_bias": false,
        "head_dim": dims.head_dim,
        "linear_conv_kernel_dim": 4,
        "linear_key_head_dim": dims.lin_head_dim,
        "linear_value_head_dim": dims.lin_head_dim,
        "linear_num_key_heads": dims.lin_k_heads,
        "linear_num_value_heads": dims.lin_v_heads,
        "layer_types": layer_types,
        "attn_output_gate": true
    });
    std::fs::write(
        dir.join("config.json"),
        serde_json::to_string_pretty(&config).unwrap(),
    )
    .unwrap();

    let w = Qwen35Init::Uniform {
        mean: 0.0,
        std: 0.02,
    };
    let zc_norm = Qwen35Init::Uniform {
        mean: 0.0,
        std: 0.05,
    };
    let mut specs: Vec<(String, Vec<usize>, &'static str, Qwen35Init)> = vec![
        (
            "model.embed_tokens.weight".into(),
            vec![dims.vocab, h],
            "BF16",
            w,
        ),
        ("lm_head.weight".into(), vec![dims.vocab, h], "BF16", w),
        ("model.norm.weight".into(), vec![h], "BF16", zc_norm),
    ];
    for i in 0..n_layers {
        let p = format!("model.layers.{i}");
        specs.push((
            format!("{p}.input_layernorm.weight"),
            vec![h],
            "BF16",
            zc_norm,
        ));
        specs.push((
            format!("{p}.post_attention_layernorm.weight"),
            vec![h],
            "BF16",
            zc_norm,
        ));
        specs.push((
            format!("{p}.mlp.gate_proj.weight"),
            vec![dims.intermediate, h],
            "BF16",
            w,
        ));
        specs.push((
            format!("{p}.mlp.up_proj.weight"),
            vec![dims.intermediate, h],
            "BF16",
            w,
        ));
        specs.push((
            format!("{p}.mlp.down_proj.weight"),
            vec![h, dims.intermediate],
            "BF16",
            w,
        ));
        if i < n_lin {
            let a = format!("{p}.linear_attn");
            specs.push((
                format!("{a}.A_log"),
                vec![dims.lin_v_heads],
                "F32",
                Qwen35Init::LogUniform,
            ));
            specs.push((
                format!("{a}.conv1d.weight"),
                vec![conv_dim, 1, 4],
                "BF16",
                Qwen35Init::Uniform {
                    mean: 0.0,
                    std: 0.3,
                },
            ));
            specs.push((
                format!("{a}.dt_bias"),
                vec![dims.lin_v_heads],
                "BF16",
                Qwen35Init::Uniform {
                    mean: 0.0,
                    std: 0.2,
                },
            ));
            specs.push((
                format!("{a}.in_proj_a.weight"),
                vec![dims.lin_v_heads, h],
                "BF16",
                w,
            ));
            specs.push((
                format!("{a}.in_proj_b.weight"),
                vec![dims.lin_v_heads, h],
                "BF16",
                w,
            ));
            specs.push((
                format!("{a}.in_proj_qkv.weight"),
                vec![conv_dim, h],
                "BF16",
                w,
            ));
            specs.push((format!("{a}.in_proj_z.weight"), vec![lin_v, h], "BF16", w));
            specs.push((
                format!("{a}.norm.weight"),
                vec![dims.lin_head_dim],
                "F32",
                Qwen35Init::Uniform {
                    mean: 0.9,
                    std: 0.05,
                },
            ));
            specs.push((format!("{a}.out_proj.weight"), vec![h, lin_v], "BF16", w));
        } else {
            let a = format!("{p}.self_attn");
            let q_out = dims.heads * dims.head_dim;
            let kv_out = dims.kv_heads * dims.head_dim;
            specs.push((format!("{a}.q_proj.weight"), vec![2 * q_out, h], "BF16", w));
            specs.push((format!("{a}.k_proj.weight"), vec![kv_out, h], "BF16", w));
            specs.push((format!("{a}.v_proj.weight"), vec![kv_out, h], "BF16", w));
            specs.push((format!("{a}.o_proj.weight"), vec![h, q_out], "BF16", w));
            specs.push((
                format!("{a}.q_norm.weight"),
                vec![dims.head_dim],
                "BF16",
                zc_norm,
            ));
            specs.push((
                format!("{a}.k_norm.weight"),
                vec![dims.head_dim],
                "BF16",
                zc_norm,
            ));
        }
    }

    // Header first (offsets are known from the shapes), then each tensor's
    // bytes generated and written in turn.
    let mut header = serde_json::Map::new();
    let mut offset = 0usize;
    for (name, shape, dtype, _) in &specs {
        let elem = if *dtype == "F32" { 4 } else { 2 };
        let len = shape.iter().product::<usize>() * elem;
        header.insert(
            name.clone(),
            serde_json::json!({"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + len]}),
        );
        offset += len;
    }
    let header_str = serde_json::to_string(&serde_json::Value::Object(header)).unwrap();
    let file = std::fs::File::create(dir.join("model.safetensors")).unwrap();
    let mut out = std::io::BufWriter::with_capacity(1 << 22, file);
    out.write_all(&(header_str.len() as u64).to_le_bytes())
        .unwrap();
    out.write_all(header_str.as_bytes()).unwrap();

    let mut state = seed;
    let mut buf: Vec<u8> = Vec::new();
    for (_, shape, dtype, init) in &specs {
        let n: usize = shape.iter().product();
        buf.clear();
        for _ in 0..n {
            let u = (splitmix64(&mut state) >> 40) as f32 / (1u64 << 24) as f32; // [0, 1)
            let v = match *init {
                Qwen35Init::Uniform { mean, std } => mean + std * 3f32.sqrt() * (2.0 * u - 1.0),
                Qwen35Init::LogUniform => (0.5 + 3.5 * u).ln(),
            };
            if *dtype == "F32" {
                // Round through bf16 like the real checkpoint's F32 tensors.
                let v = half::bf16::from_f32(v).to_f32();
                buf.extend_from_slice(&v.to_le_bytes());
            } else {
                buf.extend_from_slice(&half::bf16::from_f32(v).to_le_bytes());
            }
        }
        out.write_all(&buf).unwrap();
    }
    out.flush().unwrap();
}
