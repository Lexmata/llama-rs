//! Block-scaled FP8 weight dequantization (DeepSeek / Kimi / GLM scheme).
//!
//! DeepSeek-V3, V3.1, V3.2-Exp, Kimi-K2.x and GLM-5.2-FP8 all ship the
//! same layout, declared in `config.json` as
//! `{"quant_method":"fp8","fmt":"e4m3","weight_block_size":[128,128]}`:
//! each quantized 2-D weight is stored `F8_E4M3` at its natural PyTorch
//! `[out_features, in_features]` shape and paired with an `F32` companion
//! tensor named `<weight>_scale_inv` holding one scale per
//! `block_rows x block_cols` tile.
//!
//! # Direction: multiply
//!
//! `weight_scale_inv` holds `amax/448` — the INVERSE of the quantizer's
//! scale `s = 448/amax` — which is by construction the DEQUANTIZATION
//! MULTIPLIER, hence the `_scale_inv` suffix:
//!
//! ```text
//! value(r, c) = e4m3_to_f32(W[r * cols + c]) * scale_inv[scale_index(r, c)]
//! ```
//!
//! This is settled empirically, not inferred: every 128x128 tile of a real
//! DeepSeek-V3 `q_a_proj` has `max|fp8| == 448.0` exactly (`0x7E`, the
//! largest finite E4M3FN value), which is only possible if each tile was
//! independently scaled so its amax saturates the E4M3 range. Multiplying
//! reconstructs weight magnitudes around 0.06; dividing gives ~1e6.
//! `direction_is_multiply` below fails by five orders of magnitude if this
//! is ever inverted.
//!
//! # Layout
//!
//! SafeTensors payloads are C-contiguous, and the scale grid is stored in
//! the same axis order as the weight, so with
//! `grid_cols = cols.div_ceil(block_cols)`:
//!
//! ```text
//! scale_index(r, c) = (r / block_rows) * grid_cols + (c / block_cols)
//! ```
//!
//! Both divisions are integer divisions and both grid extents are ceiling
//! divisions. Neither tensor is padded: an edge tile is simply a smaller
//! tile carrying its own real scale (DeepSeek-V3's
//! `kv_a_proj_with_mqa.weight` is `[576, 7168]` with a `[5, 56]` scale
//! grid, whose row-block 4 covers only 64 rows).
//!
//! # `scale_fmt: "ue8m0"`
//!
//! V3.1/V3.2 add `"scale_fmt":"ue8m0"` to `quantization_config`. It needs
//! no code path here: the companion is still `F32` with the same grid
//! shape, every value merely happens to be an exact power of two. It is a
//! constraint on the payload's values, not on its storage format.
//!
//! # Output dtype
//!
//! Dequantization emits BF16, not F32. `SafeTensorsLoader::load_tensor`
//! already refuses to widen 2-D BF16 checkpoints to F32 because that
//! doubles resident memory; FP8 -> F32 would be a 4x blowup (~700 GB of
//! DeepSeek-V3 weights becoming ~2.8 TB). E4M3 carries 4 significant bits
//! and BF16 carries 8, so BF16 is lossless with respect to the source
//! mantissa — only the product rounds, and for `ue8m0` checkpoints (whose
//! scales are exact powers of two) not even that. BF16 also lands FP8 on
//! the same native 2-D fast path BF16 checkpoints already use, feeding the
//! existing half-capable `vec_mat_q` with no downstream changes.

use std::ops::Range;

use thiserror::Error;

use super::reader::{SafeTensorInfo, SafeTensorsDtype, ShardedSafeTensors};
use crate::tensor::quant::fp8::FP8_E4M3_LUT;

/// Suffix of the block-scale companion tensor.
///
/// Resolved by appending to the weight's own HuggingFace name rather than
/// through [`super::TensorNameMapper`]: the mapper's suffix arms are
/// exact-string matches ending in `_ => return None`, so
/// `*.weight_scale_inv` already falls through unmapped — which is correct,
/// because `internal_to_hf` is a 1:1 map and a scale entry would break
/// that invariant. It also means the 45,808 scale names a DeepSeek-V3
/// checkpoint hands `TensorNameMapper::from_tensor_names` are already
/// harmlessly ignored.
pub(crate) const SCALE_INV_SUFFIX: &str = "_scale_inv";

/// Suffix used by the llm-compressor / compressed-tensors family
/// (`float-quantized`, channel-wise strategy) as shipped by GLM-4.5-FP8
/// and GLM-4.6-FP8: `<weight>_scale`, shape `[out_features, 1]`.
///
/// Probed only so an unsupported-but-legitimate checkpoint is refused by
/// name instead of producing a baffling shape mismatch.
pub(crate) const FOREIGN_SCALE_SUFFIX: &str = "_scale";

/// Block geometry when `config.json` doesn't say. Every checkpoint
/// inspected declares `[128, 128]` explicitly; this is the fallback for a
/// config that omits `quantization_config` entirely while still carrying
/// F8_E4M3 tensors.
pub(crate) const FP8_DEFAULT_BLOCK: [usize; 2] = [128, 128];

/// The companion tensor name for a weight's HuggingFace name.
pub(crate) fn scale_tensor_name(hf_weight_name: &str) -> String {
    format!("{hf_weight_name}{SCALE_INV_SUFFIX}")
}

/// Everything that can go wrong pairing an F8_E4M3 weight with its scale
/// grid.
///
/// Structured rather than stringly-typed so tests can assert on variant
/// fields. Converted to [`crate::model::ModelError::ConfigError`] at the
/// loader boundary — `SafeTensorsError::InvalidFormat` would render as
/// "Invalid SafeTensors file", which is a false accusation against a
/// perfectly well-formed checkpoint that merely uses a different FP8
/// scheme.
// PartialEq is hand-written below rather than derived: `InvalidTileScale`
// carries an f32, and a derived impl compares it with float equality, so
// the NaN case -- the single most likely value to land there -- never
// equals itself and cannot be asserted with assert_eq!, which is precisely
// the capability this enum's doc promises.
#[derive(Debug, Clone, Error)]
pub(crate) enum Fp8Error {
    #[error("FP8 tensor {name} has shape {shape:?}; block-scaled FP8 weights are always 2-D")]
    NotTwoDimensional { name: String, shape: Vec<usize> },

    #[error("FP8 block size {block:?} for {name} must be positive in both dimensions")]
    InvalidBlockSize { name: String, block: [usize; 2] },

    #[error("FP8 tensor {name} has a zero-sized dimension ({rows} x {cols})")]
    EmptyWeight {
        name: String,
        rows: usize,
        cols: usize,
    },

    #[error(
        "{name} is stored F8_E4M3 but its block-scale companion {scale_name} \
         is not present in this checkpoint"
    )]
    MissingScale { name: String, scale_name: String },

    #[error(
        "{name} is F8_E4M3 with a channel-wise `{scale_name}` companion \
         (llm-compressor / compressed-tensors `float-quantized`, as used by \
         GLM-4.5-FP8 and GLM-4.6-FP8); only the DeepSeek-style block scheme \
         (`_scale_inv`) is supported"
    )]
    ForeignScaleScheme { name: String, scale_name: String },

    #[error("block-scale companion {scale_name} for {name} is {got:?}, expected F32")]
    ScaleDtype {
        name: String,
        scale_name: String,
        got: SafeTensorsDtype,
    },

    /// No `scale_name` field on purpose: it is always
    /// `{name}_scale_inv`, and dropping it keeps `Fp8Error` under
    /// clippy's 128-byte `result_large_err` threshold (this is the widest
    /// variant).
    #[error(
        "FP8 tensor {name} [{rows}, {cols}] with block size {block:?} needs a \
         `_scale_inv` grid of {expected:?}, but the companion has shape {got:?}"
    )]
    ScaleShape {
        name: String,
        rows: usize,
        cols: usize,
        block: [usize; 2],
        expected: [usize; 2],
        got: Vec<usize>,
    },

    #[error(
        "block-scale companion {scale_name} for {name} spans {got} bytes, \
         expected {expected}"
    )]
    ScaleByteLen {
        name: String,
        scale_name: String,
        expected: usize,
        got: usize,
    },

    #[error("FP8 tensor {name} [{rows}, {cols}] spans {got} bytes, expected {expected}")]
    WeightByteLen {
        name: String,
        rows: usize,
        cols: usize,
        expected: usize,
        got: usize,
    },

    #[error(
        "FP8 tensor {name}: block scale at grid ({block_row}, {block_col}) covering \
         rows {row_start}..{row_end} cols {col_start}..{col_end} is {scale}; \
         scale_inv must be finite, non-negative, and at most 1e30"
    )]
    InvalidTileScale {
        name: String,
        block_row: usize,
        block_col: usize,
        row_start: usize,
        row_end: usize,
        col_start: usize,
        col_end: usize,
        scale: f32,
    },
}

impl PartialEq for Fp8Error {
    /// Bit equality on the one float field, so `InvalidTileScale` carrying
    /// NaN compares equal to itself and `assert_eq!` works on every
    /// variant. Every other field compares structurally.
    fn eq(&self, other: &Self) -> bool {
        use Fp8Error::*;
        match (self, other) {
            (
                InvalidTileScale {
                    name: a_name,
                    block_row: a_br,
                    block_col: a_bc,
                    row_start: a_rs,
                    row_end: a_re,
                    col_start: a_cs,
                    col_end: a_ce,
                    scale: a_scale,
                },
                InvalidTileScale {
                    name: b_name,
                    block_row: b_br,
                    block_col: b_bc,
                    row_start: b_rs,
                    row_end: b_re,
                    col_start: b_cs,
                    col_end: b_ce,
                    scale: b_scale,
                },
            ) => {
                a_name == b_name
                    && a_br == b_br
                    && a_bc == b_bc
                    && a_rs == b_rs
                    && a_re == b_re
                    && a_cs == b_cs
                    && a_ce == b_ce
                    && a_scale.to_bits() == b_scale.to_bits()
            }
            // No other variant carries a float, so rendering is a faithful
            // structural comparison and avoids restating every field.
            (a, b) => {
                std::mem::discriminant(a) == std::mem::discriminant(b)
                    && a.to_string() == b.to_string()
            }
        }
    }
}

/// Pure tile geometry for one block-scaled weight — no bytes, no files.
///
/// `rows`/`cols` are the dimensions **as stored in the SafeTensors
/// header**, i.e. PyTorch `[out_features, in_features]`.
///
/// This matters more than anything else in this module.
/// `SafeTensorsLoader::load_tensor` swaps 2-D shape metadata from
/// `[out, in]` to GGML's `[in, out]` (metadata only — the bytes never
/// move). Building this grid from the *swapped* shape transposes the scale
/// grid and silently corrupts every weight without erroring. The FP8
/// branch in the loader is therefore placed physically before that swap,
/// and `scale_grid_rejects_transposed_grid` / `tail_tiles_and_grid_orientation`
/// fail loudly if the orientation is ever flipped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct BlockScaleGrid {
    pub rows: usize,
    pub cols: usize,
    pub block_rows: usize,
    pub block_cols: usize,
    pub grid_rows: usize,
    pub grid_cols: usize,
}

impl BlockScaleGrid {
    pub(crate) fn new(
        name: &str,
        rows: usize,
        cols: usize,
        block: [usize; 2],
    ) -> Result<Self, Fp8Error> {
        let [block_rows, block_cols] = block;
        if block_rows == 0 || block_cols == 0 {
            return Err(Fp8Error::InvalidBlockSize {
                name: name.to_string(),
                block,
            });
        }
        if rows == 0 || cols == 0 {
            return Err(Fp8Error::EmptyWeight {
                name: name.to_string(),
                rows,
                cols,
            });
        }
        Ok(Self {
            rows,
            cols,
            block_rows,
            block_cols,
            grid_rows: rows.div_ceil(block_rows),
            grid_cols: cols.div_ceil(block_cols),
        })
    }

    /// Number of scales the companion tensor must hold.
    pub(crate) const fn n_blocks(&self) -> usize {
        self.grid_rows * self.grid_cols
    }

    /// Shape the companion tensor must declare.
    pub(crate) const fn scale_shape(&self) -> [usize; 2] {
        [self.grid_rows, self.grid_cols]
    }

    /// Flat index into the row-major scale grid for weight element
    /// `(r, c)`. This is the one place the indexing formula is written;
    /// everything else, [`Self::row_base`] included, derives from it.
    pub(crate) const fn scale_index(&self, r: usize, c: usize) -> usize {
        (r / self.block_rows) * self.grid_cols + c / self.block_cols
    }

    /// Start of weight row `r`'s run of scales — lets the hot loop do one
    /// integer division per row instead of one per element.
    pub(crate) const fn row_base(&self, r: usize) -> usize {
        self.scale_index(r, 0)
    }

    /// Column range covered by block-column `bc`. The clamp against `cols`
    /// is the column-axis partial-tile handling; the row axis needs none,
    /// because `r` never exceeds `rows - 1` and `r / block_rows` therefore
    /// lands naturally on the final row-block.
    pub(crate) fn col_span(&self, bc: usize) -> Range<usize> {
        let start = bc * self.block_cols;
        start..(start + self.block_cols).min(self.cols)
    }

    /// Row range covered by block-row `br`. Only error reporting needs
    /// this; the dequant loop walks rows one at a time.
    pub(crate) fn row_span(&self, br: usize) -> Range<usize> {
        let start = br * self.block_rows;
        start..(start + self.block_rows).min(self.rows)
    }

    /// Element rectangle covered by tile `(br, bc)`, for error messages.
    pub(crate) fn tile_span(&self, br: usize, bc: usize) -> (Range<usize>, Range<usize>) {
        (self.row_span(br), self.col_span(bc))
    }
}

/// Validate that a companion tensor's *metadata* can pair with `grid`,
/// before any bytes are touched.
///
/// The exact-shape check is one assertion catching three distinct bugs: a
/// forgotten ceiling division (`[4, 56]` where `[5, 56]` is required), a
/// transposed grid (`[56, 5]` — the shape-swap trap documented on
/// [`BlockScaleGrid`]), and a foreign scheme whose `[out, 1]` channel-wise
/// companion slipped past the name check.
pub(crate) fn validate_scale_companion(
    weight_name: &str,
    scale_name: &str,
    grid: BlockScaleGrid,
    scale_dtype: SafeTensorsDtype,
    scale_shape: &[usize],
    scale_byte_len: usize,
) -> Result<(), Fp8Error> {
    if scale_dtype != SafeTensorsDtype::F32 {
        return Err(Fp8Error::ScaleDtype {
            name: weight_name.to_string(),
            scale_name: scale_name.to_string(),
            got: scale_dtype,
        });
    }

    let expected = grid.scale_shape();
    if scale_shape != expected.as_slice() {
        return Err(Fp8Error::ScaleShape {
            name: weight_name.to_string(),
            rows: grid.rows,
            cols: grid.cols,
            block: [grid.block_rows, grid.block_cols],
            expected,
            got: scale_shape.to_vec(),
        });
    }

    let expected_len = grid.n_blocks() * 4;
    if scale_byte_len != expected_len {
        return Err(Fp8Error::ScaleByteLen {
            name: weight_name.to_string(),
            scale_name: scale_name.to_string(),
            expected: expected_len,
            got: scale_byte_len,
        });
    }

    Ok(())
}

/// Decode the F32 scale payload and validate every entry once, up front.
///
/// Validating here rather than per tile per row leaves [`dequantize_rows`]
/// completely branch-free, and costs at most a few tens of kilobytes
/// (DeepSeek-V3's largest grid is `[144, 56]` = 8,064 scales = 32 KB).
///
/// Rejects NaN, infinity and negative scales. **Zero is legal** — a tile
/// whose weights are all zero has `amax == 0`.
///
/// A4: reads via `chunks_exact(4)` + `from_le_bytes`, never
/// `bytemuck::cast_slice`. A tensor's offset inside an mmap is an
/// arbitrary sum of preceding tensor sizes with no alignment guarantee.
pub(crate) fn decode_and_validate_scales(
    name: &str,
    scale_bytes: &[u8],
    grid: BlockScaleGrid,
) -> Result<Vec<f32>, Fp8Error> {
    let n_blocks = grid.n_blocks();
    let expected = n_blocks * 4;
    if scale_bytes.len() != expected {
        return Err(Fp8Error::ScaleByteLen {
            name: name.to_string(),
            scale_name: scale_tensor_name(name),
            expected,
            got: scale_bytes.len(),
        });
    }

    let mut scales = Vec::with_capacity(n_blocks);
    for (idx, chunk) in scale_bytes.as_chunks::<4>().0.iter().enumerate() {
        let scale = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        // `scale < 0.0` is false for -0.0, contradicting the documented
        // "finite and non-negative"; use the sign bit. The upper bound
        // matters because the up-front validation exists so the dequant
        // loop can stay branch-free: without it, FP8_E4M3_LUT[byte] * scale
        // still overflows to Inf for scale > f32::MAX/448 ~= 7.6e35, and the
        // Inf lands in the weights anyway. Real scales are amax/448, so this
        // ceiling is orders of magnitude above anything legitimate.
        const MAX_TILE_SCALE: f32 = 1e30;
        if !scale.is_finite() || scale.is_sign_negative() || scale > MAX_TILE_SCALE {
            let block_row = idx / grid.grid_cols;
            let block_col = idx % grid.grid_cols;
            let (row_span, col_span) = grid.tile_span(block_row, block_col);
            return Err(Fp8Error::InvalidTileScale {
                name: name.to_string(),
                block_row,
                block_col,
                row_start: row_span.start,
                row_end: row_span.end,
                col_start: col_span.start,
                col_end: col_span.end,
                scale,
            });
        }
        scales.push(scale);
    }
    Ok(scales)
}

/// Dequantize `weight` one stored row at a time, calling `emit` exactly
/// `grid.rows` times with a reused `&[f32]` of length `grid.cols`, in
/// stored row-major order.
///
/// `weight_scale_inv` holds `amax/448`, the DEQUANT MULTIPLIER (not the
/// quantizer's `448/amax`), so this multiplies — see the module doc and
/// `direction_is_multiply`.
///
/// Transient memory is one `Vec<f32>` of `cols` elements (73 KB at
/// DeepSeek-V3 scale), never a whole-tensor `Vec<f32>` — the same
/// discipline as `model::streaming::store::requant_bf16_to_q8_0`.
///
/// NaN weight bytes (`0x7F`/`0xFF`) are decoded to NaN and propagate
/// rather than being rejected: a per-element finite check is a branch per
/// element over hundreds of gigabytes, real checkpoints saturate at `0x7E`
/// so a NaN byte means corruption, and silently substituting 0.0 would
/// hide it.
pub(crate) fn dequantize_rows<F: FnMut(&[f32])>(
    name: &str,
    weight: &[u8],
    scales: &[f32],
    grid: BlockScaleGrid,
    mut emit: F,
) -> Result<(), Fp8Error> {
    let expected_weight =
        grid.rows
            .checked_mul(grid.cols)
            .ok_or_else(|| Fp8Error::WeightByteLen {
                name: name.to_string(),
                rows: grid.rows,
                cols: grid.cols,
                expected: usize::MAX,
                got: weight.len(),
            })?;
    if weight.len() != expected_weight {
        return Err(Fp8Error::WeightByteLen {
            name: name.to_string(),
            rows: grid.rows,
            cols: grid.cols,
            expected: expected_weight,
            got: weight.len(),
        });
    }
    if scales.len() != grid.n_blocks() {
        return Err(Fp8Error::ScaleByteLen {
            name: name.to_string(),
            scale_name: scale_tensor_name(name),
            expected: grid.n_blocks() * 4,
            got: scales.len() * 4,
        });
    }

    let cols = grid.cols;
    let mut row = vec![0f32; cols];
    // 0x7F/0xFF are the E4M3FN NaN code points. A checkpoint should not
    // contain them, but a flipped bit or a truncated download produces
    // them, and they decode straight into the weights: the first symptom is
    // all-NaN logits with no indication of where they came from. Testing
    // every element would cost a branch in the hot loop, so OR the raw
    // bytes per row -- grid.rows checks instead of rows*cols -- and report
    // once for the whole tensor.
    let mut nan_rows = 0usize;
    for r in 0..grid.rows {
        let base = grid.row_base(r);
        let w_row = &weight[r * cols..(r + 1) * cols];
        for bc in 0..grid.grid_cols {
            let scale = scales[base + bc];
            let Range { start, end } = grid.col_span(bc);
            for (dst, &byte) in row[start..end].iter_mut().zip(&w_row[start..end]) {
                *dst = FP8_E4M3_LUT[byte as usize] * scale;
            }
        }
        if w_row.iter().any(|&b| b & 0x7F == 0x7F) {
            nan_rows += 1;
        }
        emit(&row);
    }
    if nan_rows > 0 {
        // eprintln, not tracing: this crate installs no subscriber.
        eprintln!(
            "warning: FP8 tensor {name} decoded NaN weights in {nan_rows} of {} rows \
             (E4M3FN 0x7F/0xFF byte values). The checkpoint is damaged; inference \
             will produce NaN logits.",
            grid.rows
        );
    }
    Ok(())
}

/// [`dequantize_rows`] collected into little-endian BF16 bytes, in the
/// same row-major element order as the input.
pub(crate) fn dequantize_to_bf16(
    name: &str,
    weight: &[u8],
    scales: &[f32],
    grid: BlockScaleGrid,
) -> Result<Vec<u8>, Fp8Error> {
    let mut out: Vec<u8> = Vec::with_capacity(weight.len() * 2);
    dequantize_rows(name, weight, scales, grid, |row| {
        out.extend(
            row.iter()
                .flat_map(|v| half::bf16::from_f32(*v).to_le_bytes()),
        );
    })?;
    Ok(out)
}

/// Resolve `hf_name`'s block-scale companion, validate the pairing, and
/// return the weight dequantized to little-endian BF16 bytes.
///
/// `info` must be the tensor's header metadata with its **stored**
/// `[out_features, in_features]` shape — see [`BlockScaleGrid`].
pub(crate) fn load_fp8_tensor(
    files: &ShardedSafeTensors,
    hf_name: &str,
    info: &SafeTensorInfo,
    weight: &[u8],
    block: [usize; 2],
) -> Result<Vec<u8>, Fp8Error> {
    let (rows, cols) = match info.shape.as_slice() {
        [r, c] => (*r, *c),
        other => {
            return Err(Fp8Error::NotTwoDimensional {
                name: hf_name.to_string(),
                shape: other.to_vec(),
            });
        }
    };
    let grid = BlockScaleGrid::new(hf_name, rows, cols, block)?;

    // Bound `rows * cols` against the real payload before anything derived
    // from it (notably `n_blocks() * 4`) can overflow on a lying header.
    let expected_weight = rows
        .checked_mul(cols)
        .ok_or_else(|| Fp8Error::WeightByteLen {
            name: hf_name.to_string(),
            rows,
            cols,
            expected: usize::MAX,
            got: weight.len(),
        })?;
    if weight.len() != expected_weight {
        return Err(Fp8Error::WeightByteLen {
            name: hf_name.to_string(),
            rows,
            cols,
            expected: expected_weight,
            got: weight.len(),
        });
    }

    let scale_name = scale_tensor_name(hf_name);
    let Some(scale_info) = files.tensor_info(&scale_name) else {
        let foreign = format!("{hf_name}{FOREIGN_SCALE_SUFFIX}");
        if files.tensor_info(&foreign).is_some() {
            return Err(Fp8Error::ForeignScaleScheme {
                name: hf_name.to_string(),
                scale_name: foreign,
            });
        }
        return Err(Fp8Error::MissingScale {
            name: hf_name.to_string(),
            scale_name,
        });
    };
    let scale_bytes = files
        .tensor_data(&scale_name)
        .ok_or_else(|| Fp8Error::MissingScale {
            name: hf_name.to_string(),
            scale_name: scale_name.clone(),
        })?;

    validate_scale_companion(
        hf_name,
        &scale_name,
        grid,
        scale_info.dtype,
        &scale_info.shape,
        scale_bytes.len(),
    )?;
    let scales = decode_and_validate_scales(hf_name, scale_bytes, grid)?;
    dequantize_to_bf16(hf_name, weight, &scales, grid)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f32_le(vals: &[f32]) -> Vec<u8> {
        vals.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    /// Collect `dequantize_rows` into a flat `Vec<f32>` plus the emitted
    /// row lengths, so tests can assert on both the values and the row
    /// cadence.
    fn collect_rows(
        name: &str,
        weight: &[u8],
        scales: &[f32],
        grid: BlockScaleGrid,
    ) -> Result<(Vec<f32>, Vec<usize>), Fp8Error> {
        let mut out = Vec::new();
        let mut row_lens = Vec::new();
        dequantize_rows(name, weight, scales, grid, |row| {
            row_lens.push(row.len());
            out.extend_from_slice(row);
        })?;
        Ok((out, row_lens))
    }

    // ---------------- Layer 1: pure tile geometry ----------------

    #[test]
    fn grid_square_two_by_two() {
        let g = BlockScaleGrid::new("w", 256, 256, [128, 128]).unwrap();
        assert_eq!(g.scale_shape(), [2, 2]);
        assert_eq!(g.n_blocks(), 4);
        assert_eq!(g.scale_index(0, 0), 0);
        assert_eq!(g.scale_index(0, 255), 1);
        assert_eq!(g.scale_index(255, 0), 2);
        assert_eq!(g.scale_index(255, 255), 3);
    }

    /// The real DeepSeek-V3 `kv_a_proj_with_mqa.weight`: [576, 7168] with a
    /// [5, 56] companion. 576 = 4*128 + 64, so the last row-block is a
    /// genuine 64-row tail tile carrying its own scale.
    #[test]
    fn grid_matches_real_deepseek_partial_tile() {
        let g = BlockScaleGrid::new("kv_a_proj_with_mqa.weight", 576, 7168, [128, 128]).unwrap();
        assert_eq!(g.scale_shape(), [5, 56]);
        assert_eq!(g.n_blocks(), 280);
        // Row 575 lives in row-block 4 (the 64-row tail), column-block 0.
        assert_eq!(g.scale_index(575, 0), 4 * 56);
        // Last element of the tensor is the last scale.
        assert_eq!(g.scale_index(512, 7167), 279);
        assert_eq!(g.scale_index(575, 7167), g.n_blocks() - 1);
    }

    #[test]
    fn grid_ceil_divides_both_axes() {
        // 320 = 2*128 + 64 on both axes.
        let g = BlockScaleGrid::new("w", 320, 320, [128, 128]).unwrap();
        assert_eq!(g.scale_shape(), [3, 3]);
        assert_eq!(g.scale_index(319, 319), 8);
        // Tail block-column is 64 wide, not 128.
        assert_eq!(g.col_span(0), 0..128);
        assert_eq!(g.col_span(1), 128..256);
        assert_eq!(g.col_span(2), 256..320);
        // Tail row-block likewise.
        let (rows, cols) = g.tile_span(2, 2);
        assert_eq!(rows, 256..320);
        assert_eq!(cols, 256..320);
    }

    /// Every other geometry test uses a SQUARE block, which leaves a whole
    /// family of `block_rows`/`block_cols` transposition bugs invisible: with
    /// `[128, 128]` a swap is a no-op. This case is deliberately rectangular
    /// AND uses a rectangular tensor, so a swap of either the block dims or
    /// the grid dims changes the answer.
    ///
    /// 6 rows / 2-row blocks -> 3 grid rows; 6 cols / 3-col blocks -> 2 grid
    /// cols. Swapping the block pair yields [2, 3] instead of [3, 2]; swapping
    /// `grid_cols` for `grid_rows` in `scale_index` moves (2, 0) from 4 to 6.
    #[test]
    fn grid_rectangular_blocks_are_not_transposed() {
        let g = BlockScaleGrid::new("w", 6, 6, [2, 3]).unwrap();
        assert_eq!(g.scale_shape(), [3, 2]);
        assert_eq!(g.n_blocks(), 6);

        // Walking the columns crosses a block boundary at c == 3.
        assert_eq!(g.scale_index(0, 0), 0);
        assert_eq!(g.scale_index(0, 2), 0);
        assert_eq!(g.scale_index(0, 3), 1);
        // Walking the rows crosses a block boundary at r == 2, and each step
        // advances by grid_cols == 2, not by grid_rows == 3.
        assert_eq!(g.scale_index(2, 0), 2);
        assert_eq!(g.scale_index(4, 0), 4);
        assert_eq!(g.scale_index(5, 5), 5);

        // Spans must follow the same asymmetry.
        assert_eq!(g.row_span(0), 0..2);
        assert_eq!(g.col_span(0), 0..3);
        let (rows, cols) = g.tile_span(2, 1);
        assert_eq!(rows, 4..6);
        assert_eq!(cols, 3..6);
    }

    /// A rectangular block against a tensor whose axes both need ceiling
    /// division, so the tail tiles are also asymmetric.
    #[test]
    fn grid_rectangular_blocks_with_partial_tiles() {
        // 5 rows / 2 -> 3 row-blocks (tail 1 row); 7 cols / 3 -> 3 col-blocks
        // (tail 1 col).
        let g = BlockScaleGrid::new("w", 5, 7, [2, 3]).unwrap();
        assert_eq!(g.scale_shape(), [3, 3]);
        assert_eq!(g.row_span(2), 4..5);
        assert_eq!(g.col_span(2), 6..7);
        assert_eq!(g.scale_index(4, 6), 8);
    }

    /// `dequantize_rows`'s two entry guards are only ever reached with
    /// already-validated inputs from `load_fp8_tensor`, so deleting either
    /// leaves the whole suite green while turning a typed error into an
    /// index panic for any future caller. Reach them directly.
    #[test]
    fn overflowing_dimensions_are_refused_not_panicked() {
        let grid = BlockScaleGrid::new("w", usize::MAX, 3, [128, 128]).unwrap();
        let err = dequantize_rows("w", &[], &[0.0], grid, |_| {}).unwrap_err();
        assert!(
            matches!(
                err,
                Fp8Error::WeightByteLen {
                    expected: usize::MAX,
                    ..
                }
            ),
            "rows*cols overflow must surface as WeightByteLen, got: {err}"
        );
    }

    #[test]
    fn scale_count_mismatch_is_an_error_not_a_panic() {
        // 2x4 over [2, 2] blocks -> n_blocks == 2, but only one scale.
        let grid = BlockScaleGrid::new("w", 2, 4, [2, 2]).unwrap();
        assert_eq!(grid.n_blocks(), 2);
        let err = dequantize_rows("w", &[0u8; 8], &[1.0], grid, |_| {}).unwrap_err();
        assert!(
            matches!(
                err,
                Fp8Error::ScaleByteLen {
                    expected: 8,
                    got: 4,
                    ..
                }
            ),
            "short scale slice must surface as ScaleByteLen, got: {err}"
        );
    }

    #[test]
    fn grid_degenerate_single_block() {
        let g = BlockScaleGrid::new("w", 8, 8, [128, 128]).unwrap();
        assert_eq!(g.scale_shape(), [1, 1]);
        assert_eq!(g.n_blocks(), 1);
        for r in 0..8 {
            for c in 0..8 {
                assert_eq!(g.scale_index(r, c), 0);
            }
        }
    }

    #[test]
    fn grid_rejects_zero_dimensions() {
        assert_eq!(
            BlockScaleGrid::new("w", 128, 128, [0, 128]),
            Err(Fp8Error::InvalidBlockSize {
                name: "w".into(),
                block: [0, 128],
            })
        );
        assert_eq!(
            BlockScaleGrid::new("w", 128, 128, [128, 0]),
            Err(Fp8Error::InvalidBlockSize {
                name: "w".into(),
                block: [128, 0],
            })
        );
        assert_eq!(
            BlockScaleGrid::new("w", 0, 128, [128, 128]),
            Err(Fp8Error::EmptyWeight {
                name: "w".into(),
                rows: 0,
                cols: 128,
            })
        );
        assert_eq!(
            BlockScaleGrid::new("w", 128, 0, [128, 128]),
            Err(Fp8Error::EmptyWeight {
                name: "w".into(),
                rows: 128,
                cols: 0,
            })
        );
    }

    // ---------------- Layer 2: companion validation ----------------

    #[test]
    fn scale_companion_accepts_correct_pairing() {
        let g = BlockScaleGrid::new("w", 576, 7168, [128, 128]).unwrap();
        assert_eq!(
            validate_scale_companion(
                "w",
                "w_scale_inv",
                g,
                SafeTensorsDtype::F32,
                &[5, 56],
                280 * 4,
            ),
            Ok(())
        );
    }

    #[test]
    fn scale_companion_rejects_forgotten_ceiling() {
        let g = BlockScaleGrid::new("w", 576, 7168, [128, 128]).unwrap();
        let err = validate_scale_companion(
            "w",
            "w_scale_inv",
            g,
            SafeTensorsDtype::F32,
            &[4, 56],
            4 * 56 * 4,
        )
        .unwrap_err();
        assert!(
            matches!(&err, Fp8Error::ScaleShape { expected, got, .. }
                if *expected == [5, 56] && got == &vec![4, 56]),
            "{err}"
        );
    }

    /// The shape-swap trap: if the grid is ever built from the loader's
    /// GGML `[in, out]` metadata instead of the stored `[out, in]` header
    /// shape, the companion shape check is what catches it.
    #[test]
    fn scale_grid_rejects_transposed_grid() {
        let g = BlockScaleGrid::new("w", 576, 7168, [128, 128]).unwrap();
        let err = validate_scale_companion(
            "w",
            "w_scale_inv",
            g,
            SafeTensorsDtype::F32,
            &[56, 5],
            280 * 4,
        )
        .unwrap_err();
        assert!(
            matches!(&err, Fp8Error::ScaleShape { got, .. } if got == &vec![56, 5]),
            "{err}"
        );
    }

    /// GLM-4.5-FP8 / GLM-4.6-FP8 channel-wise companions are [out, 1].
    #[test]
    fn scale_companion_rejects_channel_wise_shape() {
        let g = BlockScaleGrid::new("w", 576, 7168, [128, 128]).unwrap();
        let err =
            validate_scale_companion("w", "w_scale_inv", g, SafeTensorsDtype::F32, &[576, 1], 4)
                .unwrap_err();
        assert!(matches!(err, Fp8Error::ScaleShape { .. }));
    }

    #[test]
    fn scale_companion_rejects_non_f32_dtype() {
        let g = BlockScaleGrid::new("w", 256, 256, [128, 128]).unwrap();
        assert_eq!(
            validate_scale_companion("w", "w_scale_inv", g, SafeTensorsDtype::BF16, &[2, 2], 16),
            Err(Fp8Error::ScaleDtype {
                name: "w".into(),
                scale_name: "w_scale_inv".into(),
                got: SafeTensorsDtype::BF16,
            })
        );
    }

    #[test]
    fn scale_companion_rejects_byte_length_mismatch() {
        let g = BlockScaleGrid::new("w", 256, 256, [128, 128]).unwrap();
        assert_eq!(
            validate_scale_companion("w", "w_scale_inv", g, SafeTensorsDtype::F32, &[2, 2], 12),
            Err(Fp8Error::ScaleByteLen {
                name: "w".into(),
                scale_name: "w_scale_inv".into(),
                expected: 16,
                got: 12,
            })
        );
    }

    // ---------------- Layer 3: the numeric core ----------------

    /// `weight_scale_inv` is the DEQUANT MULTIPLIER. 0x7E decodes to
    /// exactly 448.0, so a scale of 1/448 must give exactly 1.0. Under the
    /// inverted (divide) reading this yields 200704.0 — five orders of
    /// magnitude, not a drift.
    #[test]
    fn direction_is_multiply() {
        let grid = BlockScaleGrid::new("w", 1, 1, [128, 128]).unwrap();
        let scales = decode_and_validate_scales("w", &f32_le(&[1.0 / 448.0]), grid).unwrap();
        let (out, row_lens) = collect_rows("w", &[0x7E], &scales, grid).unwrap();
        assert_eq!(out, vec![1.0f32]);
        assert_eq!(row_lens, vec![1]);
    }

    /// Bit-exact known-input/known-output vector. 2x4 weight over [2, 2]
    /// blocks gives a [1, 2] grid; every fp8 byte and every scale is an
    /// exact binary fraction, so every product is exact.
    #[test]
    fn bit_exact_two_by_four() {
        let grid = BlockScaleGrid::new("w", 2, 4, [2, 2]).unwrap();
        assert_eq!(grid.scale_shape(), [1, 2]);

        // Row-major [2, 4]:
        //   row 0: 0x00 (0.0)   0x38 (1.0)  | 0xB8 (-1.0)  0x01 (2^-9)
        //   row 1: 0x7E (448.0) 0x3C (1.5)  | 0x00 (0.0)   0x38 (1.0)
        // Block-column 0 scales by 2.0, block-column 1 by 0.5.
        let weight = [0x00, 0x38, 0xB8, 0x01, 0x7E, 0x3C, 0x00, 0x38];
        let scales = decode_and_validate_scales("w", &f32_le(&[2.0, 0.5]), grid).unwrap();
        let (out, row_lens) = collect_rows("w", &weight, &scales, grid).unwrap();

        assert_eq!(row_lens, vec![4, 4]);
        assert_eq!(
            out,
            vec![0.0, 2.0, -0.5, 0.5 * 2f32.powi(-9), 896.0, 3.0, 0.0, 0.5,]
        );
    }

    /// 3x3 over [2, 2] blocks -> a [2, 2] grid with four distinct scales
    /// and a tail tile on both axes. Every fp8 byte is 0x38 (exactly 1.0),
    /// so each element reads back as its own tile's scale — any
    /// row/column-major mix-up or off-by-one lands on the wrong scale.
    #[test]
    fn tail_tiles_on_both_axes() {
        let grid = BlockScaleGrid::new("w", 3, 3, [2, 2]).unwrap();
        assert_eq!(grid.scale_shape(), [2, 2]);
        let weight = [0x38u8; 9];
        let scales = decode_and_validate_scales("w", &f32_le(&[1.0, 2.0, 4.0, 8.0]), grid).unwrap();
        let (out, _) = collect_rows("w", &weight, &scales, grid).unwrap();
        assert_eq!(
            out,
            vec![
                1.0, 1.0, 2.0, // row 0: tiles (0,0) (0,0) (0,1)
                1.0, 1.0, 2.0, // row 1
                4.0, 4.0, 8.0, // row 2: the 1-row tail block
            ]
        );
    }

    /// One assertion pinning row-major tile indexing, ceiling division,
    /// both tail tiles, and grid orientation at 128-block scale. 320 =
    /// 2*128 + 64 on both axes; every byte decodes to exactly 1.0 and
    /// scale[i][j] = i*3 + j + 1, so element (r, c) must equal
    /// (r/128)*3 + (c/128) + 1. A transposed read returns scale[j][i] and
    /// fails on every off-diagonal tile.
    #[test]
    fn tail_tiles_and_grid_orientation() {
        let grid = BlockScaleGrid::new("w", 320, 320, [128, 128]).unwrap();
        assert_eq!(grid.scale_shape(), [3, 3]);
        let weight = vec![0x38u8; 320 * 320];
        let scale_vals: Vec<f32> = (0..3)
            .flat_map(|i| (0..3).map(move |j| (i * 3 + j + 1) as f32))
            .collect();
        let scales = decode_and_validate_scales("w", &f32_le(&scale_vals), grid).unwrap();
        let (out, row_lens) = collect_rows("w", &weight, &scales, grid).unwrap();

        assert_eq!(row_lens.len(), 320);
        assert!(row_lens.iter().all(|&n| n == 320));
        for r in 0..320 {
            for c in 0..320 {
                let expected = ((r / 128) * 3 + (c / 128) + 1) as f32;
                assert_eq!(out[r * 320 + c], expected, "element ({r}, {c})");
            }
        }
    }

    /// NaN weight bytes propagate rather than being rejected or silently
    /// zeroed — see `dequantize_rows`'s doc comment.
    #[test]
    fn nan_weight_bytes_propagate() {
        let grid = BlockScaleGrid::new("w", 1, 2, [128, 128]).unwrap();
        let scales = decode_and_validate_scales("w", &f32_le(&[1.0]), grid).unwrap();
        let (out, _) = collect_rows("w", &[0x7F, 0x38], &scales, grid).unwrap();
        assert!(out[0].is_nan());
        assert_eq!(out[1], 1.0);
    }

    #[test]
    fn tile_scale_validation() {
        // NaN in the second row-block of a [2, 1] grid.
        let grid = BlockScaleGrid::new("w", 3, 1, [2, 2]).unwrap();
        assert_eq!(grid.scale_shape(), [2, 1]);
        let err = decode_and_validate_scales("w", &f32_le(&[1.0, f32::NAN]), grid).unwrap_err();
        assert!(
            matches!(
                err,
                Fp8Error::InvalidTileScale {
                    block_row: 1,
                    block_col: 0,
                    row_start: 2,
                    row_end: 3,
                    ..
                }
            ),
            "{err}"
        );

        // Infinity is rejected too.
        assert!(matches!(
            decode_and_validate_scales("w", &f32_le(&[1.0, f32::INFINITY]), grid).unwrap_err(),
            Fp8Error::InvalidTileScale { .. }
        ));

        // Negative is rejected: amax/448 is non-negative by construction.
        assert!(matches!(
            decode_and_validate_scales("w", &f32_le(&[1.0, -0.5]), grid).unwrap_err(),
            Fp8Error::InvalidTileScale { .. }
        ));

        // Zero is LEGAL: an all-zero tile has amax 0.
        let scales = decode_and_validate_scales("w", &f32_le(&[1.0, 0.0]), grid).unwrap();
        assert_eq!(scales, vec![1.0, 0.0]);
    }

    #[test]
    fn scale_payload_length_is_checked() {
        let grid = BlockScaleGrid::new("w", 4, 4, [2, 2]).unwrap();
        assert_eq!(
            decode_and_validate_scales("w", &f32_le(&[1.0, 2.0]), grid),
            Err(Fp8Error::ScaleByteLen {
                name: "w".into(),
                scale_name: "w_scale_inv".into(),
                expected: 16,
                got: 8,
            })
        );
    }

    #[test]
    fn weight_payload_length_is_checked() {
        let grid = BlockScaleGrid::new("w", 2, 4, [2, 2]).unwrap();
        let scales = vec![1.0f32, 1.0];
        let err = dequantize_rows("w", &[0u8; 7], &scales, grid, |_| {}).unwrap_err();
        assert_eq!(
            err,
            Fp8Error::WeightByteLen {
                name: "w".into(),
                rows: 2,
                cols: 4,
                expected: 8,
                got: 7,
            }
        );
    }

    /// The production BF16 narrowing must agree elementwise with the f32
    /// reference path.
    #[test]
    fn bf16_output_matches_reference_rows() {
        let grid = BlockScaleGrid::new("w", 3, 3, [2, 2]).unwrap();
        let weight: Vec<u8> = [0x00, 0x38, 0xB8, 0x3C, 0x7E, 0x30, 0x01, 0x34, 0x38].into();
        let scales =
            decode_and_validate_scales("w", &f32_le(&[0.25, 2.0, 0.5, 8.0]), grid).unwrap();

        let bytes = dequantize_to_bf16("w", &weight, &scales, grid).unwrap();
        assert_eq!(bytes.len(), weight.len() * 2);

        let decoded: Vec<f32> = bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| half::bf16::from_le_bytes([c[0], c[1]]).to_f32())
            .collect();

        // Hand-computed, NOT derived from `dequantize_rows`. Comparing
        // against `collect_rows` would be self-referential: `dequantize_to_bf16`
        // is `dequantize_rows` plus a BF16 cast, so dropping the scale
        // multiply or transposing the index moves both sides together and
        // the assertion holds regardless.
        //
        // 3x3 over [2, 2] blocks -> a [2, 2] grid, scales [0.25, 2.0, 0.5, 8.0]:
        //   row 0-1 take scale 0.25 for cols 0-1 and 2.0 for col 2
        //   row 2   takes scale 0.5  for cols 0-1 and 8.0 for col 2
        // E4M3: 0x00=0, 0x38=1, 0xB8=-1, 0x3C=1.5, 0x7E=448 (max finite),
        //       0x30=0.5, 0x01=2^-9 (subnormal), 0x34=0.75.
        // Every product is an exact binary fraction, so BF16 is lossless.
        // row 0: 0*0.25, 1*0.25, -1*2.0
        // row 1: 1.5*0.25, 448*0.25, 0.5*2.0
        // row 2: 2^-9*0.5, 0.75*0.5, 1*8.0
        let expected = [
            0.0,
            0.25,
            -2.0,
            0.375,
            112.0,
            1.0,
            0.000_976_562_5,
            0.375,
            8.0,
        ];
        assert_eq!(decoded, expected);
    }

    #[test]
    fn scale_name_is_the_weight_name_plus_suffix() {
        assert_eq!(
            scale_tensor_name("model.layers.0.self_attn.q_a_proj.weight"),
            "model.layers.0.self_attn.q_a_proj.weight_scale_inv"
        );
    }

    /// The derived PartialEq compared `scale` with float equality, so an
    /// `InvalidTileScale` carrying NaN -- the likeliest value to end up
    /// there -- did not equal itself, and the enum's promise that "tests
    /// can assert on variant fields" was false for the one variant with a
    /// field worth asserting on.
    #[test]
    fn invalid_tile_scale_equals_itself_even_for_nan() {
        let mk = |scale: f32| Fp8Error::InvalidTileScale {
            name: "w".to_string(),
            block_row: 1,
            block_col: 2,
            row_start: 0,
            row_end: 4,
            col_start: 4,
            col_end: 8,
            scale,
        };
        assert_eq!(mk(f32::NAN), mk(f32::NAN));
        assert_eq!(mk(1.5), mk(1.5));
        assert_ne!(mk(1.5), mk(f32::NAN));
        // -0.0 and 0.0 are distinct bit patterns and must not compare equal,
        // since the validator now treats the sign bit as meaningful.
        assert_ne!(mk(0.0), mk(-0.0));
    }

    /// A scale large enough to overflow the product must be refused
    /// up front, not silently produce Inf weights: the dequant loop is
    /// deliberately branch-free and cannot notice.
    #[test]
    fn an_overflowing_tile_scale_is_refused() {
        let grid = BlockScaleGrid::new("w", 2, 2, [2, 2]).unwrap();
        assert!(decode_and_validate_scales("w", &f32_le(&[1e35]), grid).is_err());
        // -0.0 is negative by sign bit even though `-0.0 < 0.0` is false.
        assert!(decode_and_validate_scales("w", &f32_le(&[-0.0]), grid).is_err());
        // A legitimate amax/448 scale is unaffected.
        assert!(decode_and_validate_scales("w", &f32_le(&[2.09e-4]), grid).is_ok());
    }
}
