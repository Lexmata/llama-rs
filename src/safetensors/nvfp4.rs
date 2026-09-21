//! NVFP4 weight dequantization (NVIDIA ModelOpt / TensorRT-LLM scheme).
//!
//! Checkpoints exported by NVIDIA ModelOpt (`GLM-5.3-Flash-NVFP4` and the
//! rest of the NVFP4 family) declare in `config.json`:
//!
//! ```json
//! "quantization_config": {
//!   "quant_method": "modelopt",
//!   "quant_algo": "NVFP4",
//!   "producer": {"name": "modelopt", "version": "0.45.0"},
//!   "config_groups": {"group_0": {"targets": ["Linear"], "weights": {
//!       "num_bits": 4, "type": "float", "group_size": 16,
//!       "dynamic": false, "symmetric": true}}},
//!   "ignore": ["lm_head", "*.mlp.gate", "model.visual.*", ...]
//! }
//! ```
//!
//! # Three tensors per weight
//!
//! A quantized 2-D weight `W` of logical shape `[rows, cols]` is stored as
//! three SafeTensors entries:
//!
//! | tensor | dtype | shape | meaning |
//! |---|---|---|---|
//! | `W.weight` | `U8` | `[rows, cols / 2]` | two FP4 E2M1 values packed per byte |
//! | `W.weight_scale` | `F8_E4M3` | `[rows, cols / 16]` | one scale per 16-element group along the INPUT dim |
//! | `W.weight_scale_2` | `F32` | `[]` | one global scale for the whole tensor |
//!
//! ```text
//! w[r][c] = e2m1(nibble(r, c)) * e4m3(weight_scale[r][c / 16]) * weight_scale_2
//! ```
//!
//! Both scale factors MULTIPLY: `weight_scale_2` is the per-tensor
//! `amax / (6 * 448)` and `weight_scale` is the per-group `amax / 6`
//! divided by it, i.e. both are dequantization multipliers, so a real
//! checkpoint reconstructs weight magnitudes around 1e-2. Dividing instead
//! yields ~1e4 and `real_checkpoint_expert_statistics_are_plausible` (the
//! `NVFP4_MODEL_PATH`-gated test) fails on the row RMS.
//!
//! Tensors listed in `ignore` are plain BF16 with no companions and load
//! through the ordinary path; quantization is decided strictly per tensor
//! from the header dtype and the presence of both companions, never from
//! the glob list — the same discipline `super::fp8` applies to
//! `modules_to_not_convert`.
//!
//! # E2M1
//!
//! One sign bit, two exponent bits, one mantissa bit, no infinity and no
//! NaN, so all 16 code points are finite and the eight magnitudes are
//! exactly `{0, 0.5, 1, 1.5, 2, 3, 4, 6}` (subnormal `0.5` for `exp == 0`,
//! then `(1 + m/2) * 2^(exp - 1)`). `-0.0` is representable (`0x8`) and is
//! decoded as `-0.0`; nothing downstream distinguishes it from `+0.0`.
//!
//! # Nibble order: low nibble is the EVEN column
//!
//! Byte `i` of a stored row covers logical columns `2i` and `2i + 1`, with
//! the LOW nibble holding column `2i` and the HIGH nibble column `2i + 1`.
//! That is the ModelOpt / TensorRT-LLM convention, and it is verified
//! against the real checkpoint rather than taken on faith.
//!
//! The verification cannot be statistical. Swapping the two nibbles
//! permutes columns `2i <-> 2i + 1`, and since `group_size == 16` is even
//! and groups are byte-aligned, a swapped pair never crosses a group
//! boundary: the same block scale applies either way, so the multiset of
//! values in every row, every group and the whole tensor is bit-identical
//! under both orders. Row means, row RMS, per-tensor histograms and
//! "does some element in each group hit 6.0" are all invariant and prove
//! nothing.
//!
//! What does distinguish the two orders is a structural correlation across
//! two DIFFERENT tensors, indexed by the same axis:
//!
//! - `gate_proj` / `up_proj` have logical shape `[intermediate, hidden]`,
//!   so the FFN's intermediate neuron `j` is a ROW. Packing runs along
//!   columns, so a nibble swap cannot move row `j` — `up_proj`'s per-row
//!   norms are order-invariant ground truth.
//! - `down_proj` has logical shape `[hidden, intermediate]`, so neuron `j`
//!   is a COLUMN, and a nibble swap exchanges the norms of columns `2j`
//!   and `2j + 1`.
//!
//! In a trained SwiGLU FFN a neuron's input-side and output-side weight
//! norms are correlated: a neuron that reads strongly writes strongly.
//! Correlating `down_proj`'s per-column norms against `up_proj`'s per-row
//! norms over the intermediate axis therefore scores the CORRECT order
//! strictly higher, and the wrong order pays exactly where
//! `norm(2j) != norm(2j + 1)`. On layer 3 expert 0 of
//! `GLM-5.3-Flash-NVFP4` (2048 intermediate neurons) the measured
//! Pearson correlations are:
//!
//! ```text
//! low nibble = even column (this implementation):  r = +0.7754
//! high nibble = even column (swapped):             r = +0.0290
//! ```
//!
//! Measured with L2 norms over the full 2048-neuron intermediate axis of
//! `model.language_model.layers.3.mlp.experts.0.{up,down}_proj`. The
//! correct order recovers a strong neuron-level correlation; the swapped
//! order destroys it almost completely, which is the signature expected
//! when `down_proj`'s columns are transposed within each adjacent pair.
//!
//! `real_checkpoint_nibble_order` re-runs that measurement and
//! `nibble_order_swap_is_statistically_invisible` pins the reason a
//! cheaper test would not have worked. See the test module for both.

use thiserror::Error;

use super::reader::{SafeTensorInfo, SafeTensorsDtype, ShardedSafeTensors};
use crate::model::streaming::{Nvfp4Spec, TensorSpec};
use crate::tensor::quant::fp8::FP8_E4M3_LUT;

/// Suffix of the per-group E4M3 block-scale companion.
pub(crate) const BLOCK_SCALE_SUFFIX: &str = "_scale";

/// Suffix of the per-tensor F32 global-scale companion.
pub(crate) const GLOBAL_SCALE_SUFFIX: &str = "_scale_2";

/// `quantization_config.quant_method` that selects this module.
pub(crate) const QUANT_METHOD: &str = "modelopt";

/// `quantization_config.quant_algo` that selects this module.
pub(crate) const QUANT_ALGO: &str = "NVFP4";

/// Elements per block scale. NVFP4 is defined at 16; the dequantizer is
/// general over any positive even group size that divides the logical
/// column count, but `SafeTensorsLoader` refuses anything else so a
/// checkpoint claiming a different `config_groups.*.weights.group_size`
/// fails by name instead of decoding into noise.
pub(crate) const NVFP4_GROUP_SIZE: usize = 16;

/// `config_groups.*.weights.num_bits` this module implements.
pub(crate) const NVFP4_NUM_BITS: u32 = 4;

/// Decode table for all 16 E2M1 code points, indexed by nibble.
///
/// Magnitudes `{0, 0.5, 1, 1.5, 2, 3, 4, 6}` for `nibble & 0x7`, negated
/// when the sign bit `0x8` is set. `e2m1_lut_matches_the_spec_formula`
/// derives the same 16 values from the bit fields.
pub(crate) const E2M1_LUT: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

/// Largest finite E2M1 magnitude. A symmetric per-group quantizer maps the
/// group's amax onto this value.
pub(crate) const E2M1_MAX: f32 = 6.0;

/// Upper bound on a combined (per-group x global) dequant multiplier.
///
/// The per-element product `E2M1_LUT[n] * scale` overflows to infinity for
/// `scale > f32::MAX / 6 ~= 5.7e37`, and an infinity in the weights is
/// indistinguishable from a decode bug once it has propagated. Real
/// multipliers are `amax / 6` and land near 1e-3, so this ceiling is many
/// orders of magnitude above anything legitimate — it exists purely so
/// [`dequantize_rows`] can stay branch-free per element.
const MAX_COMBINED_SCALE: f32 = 1e30;

/// The ceiling is only sound if the largest code point times it is still
/// finite — that is what lets [`dequantize_rows`] multiply without a
/// per-element finiteness check. Asserted at compile time so a later edit
/// to either constant cannot quietly reintroduce the overflow.
const _: () = assert!(MAX_COMBINED_SCALE < f32::MAX / E2M1_MAX);

/// The block-scale companion's name for a weight's HuggingFace name.
pub(crate) fn block_scale_name(hf_weight_name: &str) -> String {
    format!("{hf_weight_name}{BLOCK_SCALE_SUFFIX}")
}

/// The global-scale companion's name for a weight's HuggingFace name.
pub(crate) fn global_scale_name(hf_weight_name: &str) -> String {
    format!("{hf_weight_name}{GLOBAL_SCALE_SUFFIX}")
}

/// Decode one E2M1 nibble. Only the low four bits are read.
pub(crate) const fn e2m1_to_f32(nibble: u8) -> f32 {
    E2M1_LUT[(nibble & 0x0F) as usize]
}

/// Split a packed byte into `(even column value, odd column value)`.
///
/// Byte `i` of a row carries logical columns `2i` (LOW nibble) and
/// `2i + 1` (HIGH nibble) — see the module doc's nibble-order section for
/// how that was established.
pub(crate) const fn unpack_pair(byte: u8) -> (f32, f32) {
    (e2m1_to_f32(byte), e2m1_to_f32(byte >> 4))
}

/// Everything that can go wrong pairing an NVFP4 weight with its two
/// scale companions.
///
/// Structured rather than stringly-typed so tests assert on variant
/// fields, and converted to [`crate::model::ModelError::ConfigError`] at
/// the loader boundary: a well-formed checkpoint using a scheme this
/// module does not implement is a configuration problem, not a corrupt
/// SafeTensors file.
// PartialEq is hand-written for the same reason as `Fp8Error`'s: the
// `InvalidScale` variants carry an f32, and a derived impl compares it
// with float equality, so a NaN scale -- the likeliest value to land there
// -- would not equal itself and could not be asserted with assert_eq!.
#[derive(Debug, Clone, Error)]
pub(crate) enum Nvfp4Error {
    #[error(
        "NVFP4 tensor {name} is stored {got:?}; packed FP4 weights are always U8 \
         (two E2M1 values per byte)"
    )]
    WeightDtype { name: String, got: SafeTensorsDtype },

    #[error("NVFP4 tensor {name} has shape {shape:?}; NVFP4 weights are always 2-D")]
    NotTwoDimensional { name: String, shape: Vec<usize> },

    #[error("NVFP4 tensor {name} has a zero-sized dimension ({rows} x {packed_cols} packed)")]
    EmptyWeight {
        name: String,
        rows: usize,
        packed_cols: usize,
    },

    #[error(
        "NVFP4 group size {group_size} for {name} must be positive and even \
         (two FP4 values share a byte, so an odd group would straddle one)"
    )]
    InvalidGroupSize { name: String, group_size: usize },

    #[error(
        "NVFP4 tensor {name} has {cols} logical columns ({packed_cols} packed bytes), \
         which is not a multiple of the group size {group_size}; a partial trailing \
         group has no scale to decode it with"
    )]
    ColsNotDivisible {
        name: String,
        cols: usize,
        packed_cols: usize,
        group_size: usize,
    },

    #[error(
        "{name} is a packed NVFP4 weight but its per-group block-scale companion \
         {scale_name} is not present in this checkpoint"
    )]
    MissingBlockScale { name: String, scale_name: String },

    #[error(
        "{name} is a packed NVFP4 weight but its per-tensor global-scale companion \
         {scale_name} is not present in this checkpoint"
    )]
    MissingGlobalScale { name: String, scale_name: String },

    #[error("block-scale companion {scale_name} for {name} is {got:?}, expected F8_E4M3")]
    BlockScaleDtype {
        name: String,
        scale_name: String,
        got: SafeTensorsDtype,
    },

    #[error("global-scale companion {scale_name} for {name} is {got:?}, expected F32")]
    GlobalScaleDtype {
        name: String,
        scale_name: String,
        got: SafeTensorsDtype,
    },

    /// No `scale_name` field: it is always `{name}_scale`, and dropping it
    /// keeps the variant narrow (this is the widest one).
    #[error(
        "NVFP4 tensor {name} [{rows}, {cols}] with group size {group_size} needs a \
         `_scale` grid of {expected:?}, but the companion has shape {got:?}"
    )]
    BlockScaleShape {
        name: String,
        rows: usize,
        cols: usize,
        group_size: usize,
        expected: [usize; 2],
        got: Vec<usize>,
    },

    #[error(
        "global-scale companion {scale_name} for {name} has shape {got:?}; \
         `weight_scale_2` is a per-tensor scalar (shape [] or [1])"
    )]
    GlobalScaleShape {
        name: String,
        scale_name: String,
        got: Vec<usize>,
    },

    #[error("block-scale companion {scale_name} for {name} spans {got} bytes, expected {expected}")]
    BlockScaleByteLen {
        name: String,
        scale_name: String,
        expected: usize,
        got: usize,
    },

    #[error("global-scale companion {scale_name} for {name} spans {got} bytes, expected 4")]
    GlobalScaleByteLen {
        name: String,
        scale_name: String,
        got: usize,
    },

    #[error("NVFP4 tensor {name} [{rows}, {packed_cols}] spans {got} bytes, expected {expected}")]
    WeightByteLen {
        name: String,
        rows: usize,
        packed_cols: usize,
        expected: usize,
        got: usize,
    },

    #[error(
        "NVFP4 tensor {name}: the per-tensor global scale (`weight_scale_2`) is \
         {scale}; it must be finite, non-negative, and at most 1e30"
    )]
    InvalidGlobalScale { name: String, scale: f32 },

    #[error(
        "NVFP4 tensor {name}: block scale at row {row}, group {group} covering \
         columns {col_start}..{col_end} decodes to a combined multiplier of {scale} \
         (E4M3 block scale x global scale); it must be finite, non-negative, and \
         at most 1e30"
    )]
    InvalidBlockScale {
        name: String,
        row: usize,
        group: usize,
        col_start: usize,
        col_end: usize,
        scale: f32,
    },
}

impl PartialEq for Nvfp4Error {
    /// Bit equality on the float fields so a NaN scale compares equal to
    /// itself; every other variant compares structurally through its
    /// rendering, which is faithful because `Display` names every field.
    fn eq(&self, other: &Self) -> bool {
        use Nvfp4Error::*;
        match (self, other) {
            (
                InvalidGlobalScale {
                    name: a_name,
                    scale: a,
                },
                InvalidGlobalScale {
                    name: b_name,
                    scale: b,
                },
            ) => a_name == b_name && a.to_bits() == b.to_bits(),
            (
                InvalidBlockScale {
                    name: a_name,
                    row: a_row,
                    group: a_group,
                    col_start: a_cs,
                    col_end: a_ce,
                    scale: a,
                },
                InvalidBlockScale {
                    name: b_name,
                    row: b_row,
                    group: b_group,
                    col_start: b_cs,
                    col_end: b_ce,
                    scale: b,
                },
            ) => {
                a_name == b_name
                    && a_row == b_row
                    && a_group == b_group
                    && a_cs == b_cs
                    && a_ce == b_ce
                    && a.to_bits() == b.to_bits()
            }
            (a, b) => {
                std::mem::discriminant(a) == std::mem::discriminant(b)
                    && a.to_string() == b.to_string()
            }
        }
    }
}

/// Pure group geometry for one NVFP4 weight — no bytes, no files.
///
/// `rows` and `packed_cols` are the dimensions **as stored in the
/// SafeTensors header**, i.e. PyTorch `[out_features, in_features / 2]`.
/// `cols` is the logical `in_features`.
///
/// Orientation matters exactly as much as it does for
/// [`super::fp8::BlockScaleGrid`]: `SafeTensorsLoader::load_tensor` swaps
/// 2-D shape metadata from `[out, in]` to the internal `[in, out]`, and building
/// this geometry from the swapped shape would transpose the scale grid and
/// corrupt every weight without erroring. The NVFP4 branch therefore sits
/// physically before that swap, and
/// `grid_from_transposed_shape_is_rejected` fails loudly if that is ever
/// reordered.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Nvfp4Grid {
    /// `out_features`, unchanged by packing.
    pub rows: usize,
    /// Logical `in_features` — twice `packed_cols`.
    pub cols: usize,
    /// Stored bytes per row.
    pub packed_cols: usize,
    /// Elements sharing one block scale.
    pub group_size: usize,
    /// Block scales per row — `cols / group_size`.
    pub groups_per_row: usize,
}

impl Nvfp4Grid {
    /// Build the geometry for a weight stored `[rows, packed_cols]`.
    pub(crate) fn new(
        name: &str,
        rows: usize,
        packed_cols: usize,
        group_size: usize,
    ) -> Result<Self, Nvfp4Error> {
        if group_size == 0 || !group_size.is_multiple_of(2) {
            return Err(Nvfp4Error::InvalidGroupSize {
                name: name.to_string(),
                group_size,
            });
        }
        if rows == 0 || packed_cols == 0 {
            return Err(Nvfp4Error::EmptyWeight {
                name: name.to_string(),
                rows,
                packed_cols,
            });
        }
        let cols = packed_cols
            .checked_mul(2)
            .ok_or_else(|| Nvfp4Error::WeightByteLen {
                name: name.to_string(),
                rows,
                packed_cols,
                expected: usize::MAX,
                got: 0,
            })?;
        if !cols.is_multiple_of(group_size) {
            return Err(Nvfp4Error::ColsNotDivisible {
                name: name.to_string(),
                cols,
                packed_cols,
                group_size,
            });
        }
        Ok(Self {
            rows,
            cols,
            packed_cols,
            group_size,
            groups_per_row: cols / group_size,
        })
    }

    /// Total number of block scales the `_scale` companion must hold.
    pub(crate) const fn n_block_scales(&self) -> usize {
        self.rows * self.groups_per_row
    }

    /// Shape the `_scale` companion must declare.
    pub(crate) const fn block_scale_shape(&self) -> [usize; 2] {
        [self.rows, self.groups_per_row]
    }

    /// Stored payload length of the packed weight, in bytes.
    pub(crate) const fn packed_byte_len(&self) -> usize {
        self.rows * self.packed_cols
    }

    /// `[in_features, out_features]` shape — what the dequantized
    /// BF16 tensor is stamped with, mirroring `load_tensor`'s 2-D swap.
    pub(crate) const fn ggml_shape(&self) -> [usize; 2] {
        [self.cols, self.rows]
    }

    /// Flat index into the row-major block-scale grid for element
    /// `(r, c)`. The single place this formula is written.
    pub(crate) const fn scale_index(&self, r: usize, c: usize) -> usize {
        r * self.groups_per_row + c / self.group_size
    }

    /// Start of row `r`'s run of block scales, so the hot loop divides
    /// once per row rather than once per element.
    pub(crate) const fn row_base(&self, r: usize) -> usize {
        self.scale_index(r, 0)
    }

    /// Logical column range covered by group `g` of a row. No clamping:
    /// [`Self::new`] already refuses a `cols` that the group size does not
    /// divide, so every group is full.
    pub(crate) const fn col_span(&self, g: usize) -> std::ops::Range<usize> {
        let start = g * self.group_size;
        start..(start + self.group_size)
    }
}

/// Validate a scalar `weight_scale_2` payload and return its value.
///
/// Accepts shape `[]` (what ModelOpt writes) and `[1]` (what a re-export
/// through a framework that dislikes rank-0 tensors writes); both carry
/// exactly one f32.
pub(crate) fn decode_global_scale(
    weight_name: &str,
    scale_name: &str,
    dtype: SafeTensorsDtype,
    shape: &[usize],
    bytes: &[u8],
) -> Result<f32, Nvfp4Error> {
    if dtype != SafeTensorsDtype::F32 {
        return Err(Nvfp4Error::GlobalScaleDtype {
            name: weight_name.to_string(),
            scale_name: scale_name.to_string(),
            got: dtype,
        });
    }
    let numel: usize = shape.iter().product();
    if !shape.is_empty() && (shape.len() != 1 || numel != 1) {
        return Err(Nvfp4Error::GlobalScaleShape {
            name: weight_name.to_string(),
            scale_name: scale_name.to_string(),
            got: shape.to_vec(),
        });
    }
    // A4: `chunks`/`from_le_bytes`, never `bytemuck::cast_slice` — a
    // tensor's offset inside the mmap is an arbitrary sum of preceding
    // tensor sizes with no alignment guarantee.
    let [b0, b1, b2, b3] =
        *bytes
            .first_chunk::<4>()
            .ok_or_else(|| Nvfp4Error::GlobalScaleByteLen {
                name: weight_name.to_string(),
                scale_name: scale_name.to_string(),
                got: bytes.len(),
            })?;
    if bytes.len() != 4 {
        return Err(Nvfp4Error::GlobalScaleByteLen {
            name: weight_name.to_string(),
            scale_name: scale_name.to_string(),
            got: bytes.len(),
        });
    }
    let scale = f32::from_le_bytes([b0, b1, b2, b3]);
    // `scale < 0.0` is false for -0.0, which contradicts the documented
    // "non-negative"; test the sign bit instead.
    if !scale.is_finite() || scale.is_sign_negative() || scale > MAX_COMBINED_SCALE {
        return Err(Nvfp4Error::InvalidGlobalScale {
            name: weight_name.to_string(),
            scale,
        });
    }
    Ok(scale)
}

/// Validate the `_scale` companion's *metadata* against `grid` before any
/// bytes are touched.
///
/// The exact-shape check is one assertion catching several distinct bugs:
/// a grid built from the packed rather than the logical column count
/// (`[rows, packed_cols / 16]`), a transposed grid (`[groups, rows]` — the
/// shape-swap trap documented on [`Nvfp4Grid`]), and a per-tensor or
/// channel-wise `[rows, 1]` companion from a different scheme.
pub(crate) fn validate_block_scale_companion(
    weight_name: &str,
    scale_name: &str,
    grid: Nvfp4Grid,
    dtype: SafeTensorsDtype,
    shape: &[usize],
    byte_len: usize,
) -> Result<(), Nvfp4Error> {
    if dtype != SafeTensorsDtype::F8E4M3 {
        return Err(Nvfp4Error::BlockScaleDtype {
            name: weight_name.to_string(),
            scale_name: scale_name.to_string(),
            got: dtype,
        });
    }
    let expected = grid.block_scale_shape();
    if shape != expected.as_slice() {
        return Err(Nvfp4Error::BlockScaleShape {
            name: weight_name.to_string(),
            rows: grid.rows,
            cols: grid.cols,
            group_size: grid.group_size,
            expected,
            got: shape.to_vec(),
        });
    }
    // E4M3 is one byte per scale.
    let expected_len = grid.n_block_scales();
    if byte_len != expected_len {
        return Err(Nvfp4Error::BlockScaleByteLen {
            name: weight_name.to_string(),
            scale_name: scale_name.to_string(),
            expected: expected_len,
            got: byte_len,
        });
    }
    Ok(())
}

/// Decode the E4M3 block scales, fold the global scale into each, and
/// validate every entry once, up front.
///
/// Folding here rather than in the element loop turns two multiplies per
/// element into one, and validating here leaves [`dequantize_rows`]
/// completely branch-free. The cost is one `Vec<f32>` of
/// `rows * groups_per_row` entries — 2 MB for the widest expert projection
/// in `GLM-5.3-Flash-NVFP4` (`[4096, 128]` scales), against the 16 MB the
/// dequantized BF16 output of the same tensor occupies.
///
/// Rejects NaN (E4M3FN `0x7F`/`0xFF`), negative and absurdly large
/// multipliers. **Zero is legal**: a group whose weights are all zero has
/// `amax == 0`. Unlike `fp8`'s treatment of NaN *weight* bytes, a NaN here
/// is refused rather than propagated, because there are only
/// `rows * groups_per_row` of them and one poisons 16 elements — the
/// per-element branch that argument was about does not exist here.
pub(crate) fn decode_and_validate_block_scales(
    name: &str,
    scale_bytes: &[u8],
    global_scale: f32,
    grid: Nvfp4Grid,
) -> Result<Vec<f32>, Nvfp4Error> {
    let expected = grid.n_block_scales();
    if scale_bytes.len() != expected {
        return Err(Nvfp4Error::BlockScaleByteLen {
            name: name.to_string(),
            scale_name: block_scale_name(name),
            expected,
            got: scale_bytes.len(),
        });
    }
    let mut scales = Vec::with_capacity(expected);
    for (idx, &byte) in scale_bytes.iter().enumerate() {
        let combined = FP8_E4M3_LUT[byte as usize] * global_scale;
        if !combined.is_finite() || combined.is_sign_negative() || combined > MAX_COMBINED_SCALE {
            let row = idx / grid.groups_per_row;
            let group = idx % grid.groups_per_row;
            let span = grid.col_span(group);
            return Err(Nvfp4Error::InvalidBlockScale {
                name: name.to_string(),
                row,
                group,
                col_start: span.start,
                col_end: span.end,
                scale: combined,
            });
        }
        scales.push(combined);
    }
    Ok(scales)
}

/// Dequantize `packed` one stored row at a time, calling `emit` exactly
/// `grid.rows` times with a reused `&[f32]` of length `grid.cols`, in
/// stored row-major order.
///
/// `scales` must be the combined multipliers from
/// [`decode_and_validate_block_scales`] — per-group E4M3 times the
/// per-tensor global scale.
///
/// Transient memory is one `Vec<f32>` of `cols` elements (16 KB at
/// `GLM-5.3-Flash-NVFP4`'s widest expert), never a whole-tensor
/// `Vec<f32>`: the same discipline as `super::fp8::dequantize_rows` and
/// `model::streaming::store::requant_bf16_to_q8_0`.
pub(crate) fn dequantize_rows<F: FnMut(&[f32])>(
    name: &str,
    packed: &[u8],
    scales: &[f32],
    grid: Nvfp4Grid,
    mut emit: F,
) -> Result<(), Nvfp4Error> {
    let expected =
        grid.rows
            .checked_mul(grid.packed_cols)
            .ok_or_else(|| Nvfp4Error::WeightByteLen {
                name: name.to_string(),
                rows: grid.rows,
                packed_cols: grid.packed_cols,
                expected: usize::MAX,
                got: packed.len(),
            })?;
    if packed.len() != expected {
        return Err(Nvfp4Error::WeightByteLen {
            name: name.to_string(),
            rows: grid.rows,
            packed_cols: grid.packed_cols,
            expected,
            got: packed.len(),
        });
    }
    if scales.len() != grid.n_block_scales() {
        return Err(Nvfp4Error::BlockScaleByteLen {
            name: name.to_string(),
            scale_name: block_scale_name(name),
            expected: grid.n_block_scales(),
            got: scales.len(),
        });
    }

    // Bytes per group: the group size is even (enforced by `Nvfp4Grid`),
    // and groups are byte-aligned, so no group straddles a byte and the
    // nibble order never has to be reasoned about across a scale change.
    let bytes_per_group = grid.group_size / 2;
    let mut row = vec![0f32; grid.cols];
    for r in 0..grid.rows {
        let base = grid.row_base(r);
        let packed_row = &packed[r * grid.packed_cols..(r + 1) * grid.packed_cols];
        for (g, group_bytes) in packed_row.chunks_exact(bytes_per_group).enumerate() {
            let scale = scales[base + g];
            let out = &mut row[g * grid.group_size..(g + 1) * grid.group_size];
            for (pair, &byte) in out.as_chunks_mut::<2>().0.iter_mut().zip(group_bytes) {
                let (even, odd) = unpack_pair(byte);
                pair[0] = even * scale;
                pair[1] = odd * scale;
            }
        }
        emit(&row);
    }
    Ok(())
}

/// [`dequantize_rows`] collected into little-endian BF16 bytes, in the
/// same row-major element order as the input.
///
/// BF16, not F32, for exactly the reason `super::fp8` gives: E2M1 carries
/// one significant mantissa bit and BF16 carries eight, so BF16 is
/// lossless with respect to the source mantissa (only the product
/// rounds), it halves resident bytes against F32, and it lands NVFP4 on
/// the same native 2-D fast path BF16 checkpoints already use.
pub(crate) fn dequantize_to_bf16(
    name: &str,
    packed: &[u8],
    scales: &[f32],
    grid: Nvfp4Grid,
) -> Result<Vec<u8>, Nvfp4Error> {
    let mut out: Vec<u8> = Vec::with_capacity(grid.rows * grid.cols * 2);
    dequantize_rows(name, packed, scales, grid, |row| {
        out.extend(
            row.iter()
                .flat_map(|v| half::bf16::from_f32(*v).to_le_bytes()),
        );
    })?;
    Ok(out)
}

/// Whether `hf_name` has the full NVFP4 LAYOUT: stored `U8` and
/// accompanied by BOTH companions.
///
/// This is the shape-sniffing predicate, for deciding whether a checkpoint
/// that does NOT declare NVFP4 nevertheless looks like it. Requiring both
/// companions is what makes that inference safe: a `U8` tensor with no
/// companions is ordinary metadata, not a quantized weight.
///
/// It is deliberately NOT the predicate the load path uses — see
/// [`is_nvfp4_payload`].
pub(crate) fn is_nvfp4_weight(files: &ShardedSafeTensors, hf_name: &str) -> bool {
    is_nvfp4_payload(files, hf_name)
        && files.tensor_info(&block_scale_name(hf_name)).is_some()
        && files.tensor_info(&global_scale_name(hf_name)).is_some()
}

/// Whether `hf_name` is a packed payload, i.e. stored `U8`.
///
/// The predicate for a checkpoint that HAS declared NVFP4, where the
/// question is no longer "is this NVFP4?" but "is this the packed half of
/// an NVFP4 weight?". Companions are deliberately not required: a
/// declared-NVFP4 checkpoint whose weight has lost a companion must be
/// refused by [`resolve_companions`], which names the weight and the
/// missing tensor, rather than falling through to the generic
/// "unsupported dtype U8" that says nothing about what is actually wrong.
///
/// `U8` is not a loadable dtype on any other path, so nothing that would
/// otherwise have succeeded is captured by this.
pub(crate) fn is_nvfp4_payload(files: &ShardedSafeTensors, hf_name: &str) -> bool {
    files
        .tensor_info(hf_name)
        .is_some_and(|info| info.dtype == SafeTensorsDtype::U8)
}

/// Geometry plus decoded, validated combined scales for one NVFP4 weight,
/// resolved from the checkpoint's headers and scale payloads.
///
/// Split out from [`load_nvfp4_tensor`] because the streaming path needs
/// exactly this and NOT the weight bytes: an `ExpertStore` fetch resolves
/// the scales once when the expert's spec is built, then dequantizes the
/// packed payload on every (re)fetch.
pub(crate) struct Nvfp4Companions {
    pub grid: Nvfp4Grid,
    /// Per-group E4M3 scale times the per-tensor global scale.
    pub scales: Vec<f32>,
}

/// Everything about `hf_name`'s companions that can be established from
/// HEADERS alone: the geometry, the (four-byte) global scale, and where
/// the `_scale` payload lives.
///
/// Deliberately does not touch the `_scale` payload. Spec construction
/// runs once per streamable tensor -- ~38,880 of them on
/// `GLM-5.3-Flash-NVFP4` -- on a path whose entire purpose is NOT
/// faulting the checkpoint in eagerly, and decoding each grid there would
/// read `rows * cols / 16` bytes per projection just to throw the result
/// away.
pub(crate) struct Nvfp4Headers {
    pub grid: Nvfp4Grid,
    /// Decoded and validated `_scale_2`.
    pub global_scale: f32,
    /// Shard holding the `_scale` companion.
    pub scale_shard: usize,
    /// `_scale` offset within its shard's tensor-data section.
    pub scale_offset: u64,
    /// `_scale` byte length, from its `data_offsets` span.
    pub scale_len: usize,
}

/// Resolve and validate both companions of `hf_name` from their headers.
///
/// `info` must be the weight's header metadata with its **stored**
/// `[out_features, in_features / 2]` shape — see [`Nvfp4Grid`].
///
/// Everything [`resolve_companions`] validates about the `_scale`
/// companion except the block-scale VALUES is checked here: its presence,
/// dtype, declared shape and byte length. The values are a separate,
/// payload-reading step so the streaming path can skip them.
pub(crate) fn resolve_companion_headers(
    files: &ShardedSafeTensors,
    hf_name: &str,
    info: &SafeTensorInfo,
    group_size: usize,
) -> Result<Nvfp4Headers, Nvfp4Error> {
    if info.dtype != SafeTensorsDtype::U8 {
        return Err(Nvfp4Error::WeightDtype {
            name: hf_name.to_string(),
            got: info.dtype,
        });
    }
    let (rows, packed_cols) = match info.shape.as_slice() {
        [r, c] => (*r, *c),
        other => {
            return Err(Nvfp4Error::NotTwoDimensional {
                name: hf_name.to_string(),
                shape: other.to_vec(),
            });
        }
    };
    let grid = Nvfp4Grid::new(hf_name, rows, packed_cols, group_size)?;

    // The global scale IS decoded eagerly: it is one f32, and validating
    // it once here is how a corrupt `weight_scale_2` becomes a load error
    // rather than a fetch error thousands of tokens later.
    let global_name = global_scale_name(hf_name);
    let global_info =
        files
            .tensor_info(&global_name)
            .ok_or_else(|| Nvfp4Error::MissingGlobalScale {
                name: hf_name.to_string(),
                scale_name: global_name.clone(),
            })?;
    let global_bytes =
        files
            .tensor_data(&global_name)
            .ok_or_else(|| Nvfp4Error::MissingGlobalScale {
                name: hf_name.to_string(),
                scale_name: global_name.clone(),
            })?;
    let global_scale = decode_global_scale(
        hf_name,
        &global_name,
        global_info.dtype,
        &global_info.shape,
        global_bytes,
    )?;

    let scale_name = block_scale_name(hf_name);
    let (Some(scale_shard), Some(scale_info)) =
        (files.shard_of(&scale_name), files.tensor_info(&scale_name))
    else {
        return Err(Nvfp4Error::MissingBlockScale {
            name: hf_name.to_string(),
            scale_name,
        });
    };
    let scale_len = scale_info.data_end.saturating_sub(scale_info.data_start);
    validate_block_scale_companion(
        hf_name,
        &scale_name,
        grid,
        scale_info.dtype,
        &scale_info.shape,
        scale_len,
    )?;
    Ok(Nvfp4Headers {
        grid,
        global_scale,
        scale_shard,
        scale_offset: scale_info.data_start as u64,
        scale_len,
    })
}

/// Resolve and validate both companions of `hf_name`, decoding the block
/// scales.
///
/// The eager path's entry point: [`resolve_companion_headers`] plus the
/// `_scale` payload actually read and decoded. `info` must be the weight's
/// header metadata with its **stored** `[out_features, in_features / 2]`
/// shape — see [`Nvfp4Grid`].
pub(crate) fn resolve_companions(
    files: &ShardedSafeTensors,
    hf_name: &str,
    info: &SafeTensorInfo,
    group_size: usize,
) -> Result<Nvfp4Companions, Nvfp4Error> {
    let Nvfp4Headers {
        grid, global_scale, ..
    } = resolve_companion_headers(files, hf_name, info, group_size)?;
    let scale_name = block_scale_name(hf_name);
    let scale_bytes =
        files
            .tensor_data(&scale_name)
            .ok_or_else(|| Nvfp4Error::MissingBlockScale {
                name: hf_name.to_string(),
                scale_name: scale_name.clone(),
            })?;
    let scales = decode_and_validate_block_scales(hf_name, scale_bytes, global_scale, grid)?;
    Ok(Nvfp4Companions { grid, scales })
}

/// Resolve `hf_name`'s two scale companions, validate the pairing, and
/// return the weight dequantized to little-endian BF16 bytes in logical
/// row-major `[rows, cols]` element order.
pub(crate) fn load_nvfp4_tensor(
    files: &ShardedSafeTensors,
    hf_name: &str,
    info: &SafeTensorInfo,
    packed: &[u8],
    group_size: usize,
) -> Result<Vec<u8>, Nvfp4Error> {
    let Nvfp4Companions { grid, scales } = resolve_companions(files, hf_name, info, group_size)?;
    if packed.len() != grid.packed_byte_len() {
        return Err(Nvfp4Error::WeightByteLen {
            name: hf_name.to_string(),
            rows: grid.rows,
            packed_cols: grid.packed_cols,
            expected: grid.packed_byte_len(),
            got: packed.len(),
        });
    }
    dequantize_to_bf16(hf_name, packed, &scales, grid)
}

/// Build a streaming [`TensorSpec`] for a packed NVFP4 weight.
///
/// The returned spec's `offset`/`len` address the PACKED payload while its
/// `dtype`/`shape` describe the BF16 tensor a fetch materializes — see
/// [`Nvfp4Spec`]'s doc for why the two disagree on purpose. Both
/// companions are resolved and validated here, and the global scale is
/// decoded here, so a checkpoint whose companions are missing, misshapen
/// or damaged fails at model-build time with a name in the message rather
/// than mid-generation on the first fetch of some expert.
///
/// Returns `Err` for anything malformed and `Ok(None)` only when the
/// weight's own header cannot be located.
pub(crate) fn nvfp4_tensor_spec(
    files: &ShardedSafeTensors,
    hf_name: &str,
    group_size: usize,
) -> Result<Option<TensorSpec>, Nvfp4Error> {
    let (Some(shard), Some(info)) = (files.shard_of(hf_name), files.tensor_info(hf_name)) else {
        return Ok(None);
    };
    // Headers only: see `resolve_companion_headers`. Constructing a spec
    // must not fault in the `_scale` payload -- that is the whole point of
    // a lazy spec, and there are tens of thousands of them per checkpoint.
    let Nvfp4Headers {
        grid,
        global_scale,
        scale_shard,
        scale_offset,
        scale_len,
    } = resolve_companion_headers(files, hf_name, info, group_size)?;

    let len = info.data_end.saturating_sub(info.data_start);
    if len != grid.packed_byte_len() {
        return Err(Nvfp4Error::WeightByteLen {
            name: hf_name.to_string(),
            rows: grid.rows,
            packed_cols: grid.packed_cols,
            expected: grid.packed_byte_len(),
            got: len,
        });
    }

    Ok(Some(TensorSpec {
        shard,
        offset: info.data_start as u64,
        len,
        dtype: crate::tensor::DType::BF16,
        shape: grid.ggml_shape().to_vec(),
        name: hf_name.to_string(),
        nvfp4: Some(Box::new(Nvfp4Spec {
            scale_shard,
            scale_offset,
            scale_len,
            global_scale,
            rows: grid.rows,
            cols: grid.cols,
            group_size: grid.group_size,
        })),
    }))
}

/// Dequantize a streamed NVFP4 payload to little-endian BF16 bytes.
///
/// The `ExpertStore` fetch path's entry point: `packed` is the payload
/// `TensorSpec::{offset, len}` addressed and `scale_bytes` is the `_scale`
/// companion `Nvfp4Spec::{scale_offset, scale_len}` addressed. Geometry is
/// rebuilt from the spec rather than carried decoded, so a fetch costs one
/// pass over `rows * cols / 16` scale bytes on top of the dequant itself.
///
/// Errors are `String` (not [`Nvfp4Error`]) because that is what the
/// streaming layer's fetch path propagates; every message still names the
/// tensor.
pub(crate) fn dequantize_streamed(
    spec: &Nvfp4Spec,
    name: &str,
    packed: &[u8],
    scale_bytes: &[u8],
) -> Result<Vec<u8>, String> {
    let packed_cols = spec.cols / 2;
    let grid =
        Nvfp4Grid::new(name, spec.rows, packed_cols, spec.group_size).map_err(|e| e.to_string())?;
    if grid.cols != spec.cols {
        return Err(format!(
            "NVFP4 spec for {name} declares {} logical columns, which is not twice a \
             whole number of packed bytes",
            spec.cols
        ));
    }
    let scales = decode_and_validate_block_scales(name, scale_bytes, spec.global_scale, grid)
        .map_err(|e| e.to_string())?;
    dequantize_to_bf16(name, packed, &scales, grid).map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The byte whose FP8 E4M3 value is exactly 1.0, so a test can build a
    /// block-scale payload that leaves the E2M1 code points untouched.
    fn e4m3_byte_for_one() -> u8 {
        (0u8..=255)
            .find(|b| FP8_E4M3_LUT[*b as usize] == 1.0)
            .expect("E4M3 represents 1.0")
    }

    #[test]
    fn e2m1_lut_matches_the_spec_formula() {
        // E2M1: 1 sign bit, 2 exponent bits, 1 mantissa bit, bias 1.
        // Subnormal (exp == 0) encodes mantissa/2; normal encodes
        // (1 + mantissa/2) * 2^(exp - 1).
        for nibble in 0u8..16 {
            let sign = if nibble & 0x8 != 0 { -1.0 } else { 1.0 };
            let exp = (nibble >> 1) & 0x3;
            let mant = f32::from(nibble & 0x1);
            let magnitude = if exp == 0 {
                mant / 2.0
            } else {
                (1.0 + mant / 2.0) * 2f32.powi(i32::from(exp) - 1)
            };
            assert_eq!(
                e2m1_to_f32(nibble),
                sign * magnitude,
                "nibble {nibble:#x} disagrees with the bit-field formula"
            );
        }
        // The largest finite magnitude the table can express is the value a
        // symmetric per-group quantizer maps a group's amax onto.
        let max = E2M1_LUT
            .iter()
            .copied()
            .fold(0f32, |acc, v| acc.max(v.abs()));
        assert_eq!(max, E2M1_MAX);
    }

    #[test]
    fn e2m1_to_f32_ignores_the_high_bits() {
        for nibble in 0u8..16 {
            assert_eq!(e2m1_to_f32(nibble), e2m1_to_f32(nibble | 0xF0));
        }
    }

    #[test]
    fn combined_scale_ceiling_cannot_overflow_a_decoded_element() {
        // The compile-time `const _` next to MAX_COMBINED_SCALE pins the
        // headroom; this checks the property it exists for, at the widest
        // scale and code point a validated checkpoint can present.
        assert!((MAX_COMBINED_SCALE * E2M1_MAX).is_finite());
        for nibble in 0u8..16 {
            assert!((e2m1_to_f32(nibble) * MAX_COMBINED_SCALE).is_finite());
        }
    }

    #[test]
    fn unpack_pair_reads_the_low_nibble_as_the_even_column() {
        // 0x71: low nibble 0x1 -> +0.5 (even column), high nibble 0x7 -> +6.0.
        assert_eq!(unpack_pair(0x71), (0.5, 6.0));
        // Sign bit lives in the high bit of each nibble.
        assert_eq!(unpack_pair(0xF8), (-0.0, -6.0));
        for byte in 0u8..=255 {
            let (even, odd) = unpack_pair(byte);
            assert_eq!(even, e2m1_to_f32(byte & 0x0F));
            assert_eq!(odd, e2m1_to_f32(byte >> 4));
        }
    }

    #[test]
    fn companion_names_follow_the_modelopt_suffixes() {
        assert_eq!(block_scale_name("a.b.weight"), "a.b.weight_scale");
        assert_eq!(global_scale_name("a.b.weight"), "a.b.weight_scale_2");
    }

    #[test]
    fn grid_geometry_is_derived_from_the_packed_shape() {
        let grid = Nvfp4Grid::new("w", 4, 8, 16).unwrap();
        assert_eq!(grid.rows, 4);
        assert_eq!(grid.packed_cols, 8);
        assert_eq!(grid.cols, 16);
        assert_eq!(grid.groups_per_row, 1);
        assert_eq!(grid.n_block_scales(), 4);
        assert_eq!(grid.block_scale_shape(), [4, 1]);
        assert_eq!(grid.packed_byte_len(), 32);
        // Dequantized tensors are stamped [in, out], mirroring load_tensor.
        assert_eq!(grid.ggml_shape(), [16, 4]);
        assert_eq!(grid.col_span(0), 0..16);
        assert_eq!(grid.scale_index(2, 0), 2);
        assert_eq!(grid.row_base(3), 3);
    }

    #[test]
    fn grid_scale_index_walks_groups_within_a_row() {
        let grid = Nvfp4Grid::new("w", 2, 16, 16).unwrap();
        assert_eq!(grid.cols, 32);
        assert_eq!(grid.groups_per_row, 2);
        assert_eq!(grid.scale_index(0, 0), 0);
        assert_eq!(grid.scale_index(0, 15), 0);
        assert_eq!(grid.scale_index(0, 16), 1);
        assert_eq!(grid.scale_index(1, 0), 2);
        assert_eq!(grid.col_span(1), 16..32);
    }

    #[test]
    fn grid_rejects_an_odd_or_zero_group_size() {
        assert_eq!(
            Nvfp4Grid::new("w", 4, 8, 0).unwrap_err(),
            Nvfp4Error::InvalidGroupSize {
                name: "w".into(),
                group_size: 0
            }
        );
        assert_eq!(
            Nvfp4Grid::new("w", 4, 8, 15).unwrap_err(),
            Nvfp4Error::InvalidGroupSize {
                name: "w".into(),
                group_size: 15
            }
        );
    }

    #[test]
    fn grid_rejects_an_empty_weight() {
        assert_eq!(
            Nvfp4Grid::new("w", 0, 8, 16).unwrap_err(),
            Nvfp4Error::EmptyWeight {
                name: "w".into(),
                rows: 0,
                packed_cols: 8
            }
        );
        assert_eq!(
            Nvfp4Grid::new("w", 4, 0, 16).unwrap_err(),
            Nvfp4Error::EmptyWeight {
                name: "w".into(),
                rows: 4,
                packed_cols: 0
            }
        );
    }

    #[test]
    fn grid_rejects_columns_the_group_size_does_not_divide() {
        // 5 packed bytes -> 10 logical columns, not a multiple of 16.
        assert_eq!(
            Nvfp4Grid::new("w", 4, 5, 16).unwrap_err(),
            Nvfp4Error::ColsNotDivisible {
                name: "w".into(),
                cols: 10,
                packed_cols: 5,
                group_size: 16
            }
        );
    }

    #[test]
    fn grid_from_transposed_shape_is_rejected() {
        // A real GLM-5.3-Flash expert projection: logical [2048, 4096]
        // stored [2048, 2048] packed. Reading it after load_tensor's 2-D
        // shape swap would hand us [2048, 2048] transposed -- here the
        // damage is caught only because the swapped inner dimension stops
        // being a multiple of the group size. Pick a shape where it does:
        // logical [64, 24] is stored [64, 12]; transposed it is [12, 64],
        // whose 128 logical columns ARE divisible by 16, so geometry alone
        // cannot catch every transposition. What it does catch is that the
        // scale grid then has the wrong element count.
        let upright = Nvfp4Grid::new("w", 64, 12, 8).unwrap();
        let swapped = Nvfp4Grid::new("w", 12, 64, 8).unwrap();
        // The scale COUNT is not a reliable discriminator: here both grids
        // want 192 scales, so a byte-length check alone would wave the
        // transposition through.
        assert_eq!(upright.n_block_scales(), swapped.n_block_scales());
        // The scale SHAPE is: [64, 3] upright versus [12, 16] transposed.
        assert_ne!(upright.block_scale_shape(), swapped.block_scale_shape());
        // So a transposed read is refused by the companion validation, which
        // is why the NVFP4 branch must sit before load_tensor's shape swap.
        let err = validate_block_scale_companion(
            "w",
            "w_scale",
            swapped,
            SafeTensorsDtype::F8E4M3,
            &upright.block_scale_shape(),
            upright.n_block_scales(),
        )
        .unwrap_err();
        assert!(
            matches!(err, Nvfp4Error::BlockScaleShape { .. }),
            "expected a shape rejection, got {err}"
        );
    }

    #[test]
    fn global_scale_accepts_rank0_and_rank1() {
        let bytes = 2.5f32.to_le_bytes();
        for shape in [vec![], vec![1]] {
            let got = decode_global_scale("w", "w_scale_2", SafeTensorsDtype::F32, &shape, &bytes)
                .unwrap();
            assert_eq!(got, 2.5);
        }
    }

    #[test]
    fn global_scale_rejects_a_wrong_dtype_shape_or_length() {
        let bytes = 1.0f32.to_le_bytes();
        assert!(matches!(
            decode_global_scale("w", "w_scale_2", SafeTensorsDtype::BF16, &[], &bytes).unwrap_err(),
            Nvfp4Error::GlobalScaleDtype { .. }
        ));
        assert!(matches!(
            decode_global_scale("w", "w_scale_2", SafeTensorsDtype::F32, &[2], &bytes).unwrap_err(),
            Nvfp4Error::GlobalScaleShape { .. }
        ));
        assert!(matches!(
            decode_global_scale("w", "w_scale_2", SafeTensorsDtype::F32, &[], &bytes[..3])
                .unwrap_err(),
            Nvfp4Error::GlobalScaleByteLen { .. }
        ));
    }

    #[test]
    fn global_scale_rejects_a_non_finite_or_negative_value() {
        for bad in [f32::NAN, f32::INFINITY, -1.0, -0.5] {
            let bytes = bad.to_le_bytes();
            let err = decode_global_scale("w", "w_scale_2", SafeTensorsDtype::F32, &[], &bytes)
                .unwrap_err();
            assert!(
                matches!(err, Nvfp4Error::InvalidGlobalScale { .. }),
                "{bad} should be refused, got {err}"
            );
        }
    }

    #[test]
    fn block_scale_companion_dtype_and_shape_are_validated() {
        let grid = Nvfp4Grid::new("w", 4, 8, 16).unwrap();
        // Correct: F8_E4M3, [rows, groups_per_row], one byte per scale.
        validate_block_scale_companion(
            "w",
            "w_scale",
            grid,
            SafeTensorsDtype::F8E4M3,
            &grid.block_scale_shape(),
            grid.n_block_scales(),
        )
        .unwrap();
        assert!(matches!(
            validate_block_scale_companion(
                "w",
                "w_scale",
                grid,
                SafeTensorsDtype::F32,
                &grid.block_scale_shape(),
                grid.n_block_scales(),
            )
            .unwrap_err(),
            Nvfp4Error::BlockScaleDtype { .. }
        ));
        assert!(matches!(
            validate_block_scale_companion(
                "w",
                "w_scale",
                grid,
                SafeTensorsDtype::F8E4M3,
                &[grid.groups_per_row, grid.rows],
                grid.n_block_scales(),
            )
            .unwrap_err(),
            Nvfp4Error::BlockScaleShape { .. }
        ));
        assert!(matches!(
            validate_block_scale_companion(
                "w",
                "w_scale",
                grid,
                SafeTensorsDtype::F8E4M3,
                &grid.block_scale_shape(),
                grid.n_block_scales() - 1,
            )
            .unwrap_err(),
            Nvfp4Error::BlockScaleByteLen { .. }
        ));
    }

    #[test]
    fn block_scales_reject_a_short_payload() {
        let grid = Nvfp4Grid::new("w", 2, 8, 16).unwrap();
        let err =
            decode_and_validate_block_scales("w", &[e4m3_byte_for_one()], 1.0, grid).unwrap_err();
        assert!(
            matches!(err, Nvfp4Error::BlockScaleByteLen { .. }),
            "got {err}"
        );
    }

    #[test]
    fn dequantize_matches_a_hand_computed_reference() {
        // One row, one group of 16 elements = 8 packed bytes.
        let grid = Nvfp4Grid::new("w", 1, 8, 16).unwrap();
        // Every byte 0x71: even columns +0.5, odd columns +6.0.
        let packed = vec![0x71u8; 8];
        let scales = vec![2.0f32];
        let mut rows: Vec<Vec<f32>> = Vec::new();
        dequantize_rows("w", &packed, &scales, grid, |row| rows.push(row.to_vec())).unwrap();
        assert_eq!(rows.len(), 1);
        let expected: Vec<f32> = (0..16)
            .map(|c| if c % 2 == 0 { 0.5 } else { 6.0 } * 2.0)
            .collect();
        assert_eq!(rows[0], expected);

        // The BF16 collection is the same values, little-endian.
        let bf16 = dequantize_to_bf16("w", &packed, &scales, grid).unwrap();
        assert_eq!(bf16.len(), 16 * 2);
        let decoded: Vec<f32> = bf16
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| half::bf16::from_le_bytes([b[0], b[1]]).to_f32())
            .collect();
        assert_eq!(decoded, expected);
    }

    #[test]
    fn dequantize_applies_each_groups_own_scale() {
        // Two groups of 16 in one row: 16 packed bytes.
        let grid = Nvfp4Grid::new("w", 1, 16, 16).unwrap();
        // 0x22 -> both nibbles 0x2 -> +1.0 everywhere, so the output reads
        // back the scale itself and a mixed-up grid cannot hide.
        let packed = vec![0x22u8; 16];
        let scales = vec![3.0f32, 5.0f32];
        let mut row = Vec::new();
        dequantize_rows("w", &packed, &scales, grid, |r| row = r.to_vec()).unwrap();
        assert!(row[..16].iter().all(|v| *v == 3.0), "{row:?}");
        assert!(row[16..].iter().all(|v| *v == 5.0), "{row:?}");
    }

    #[test]
    fn dequantize_rejects_a_payload_that_is_not_rows_times_packed_cols() {
        let grid = Nvfp4Grid::new("w", 2, 8, 16).unwrap();
        let scales = vec![1.0f32; grid.n_block_scales()];
        let err = dequantize_rows("w", &[0u8; 8], &scales, grid, |_| {}).unwrap_err();
        assert!(matches!(err, Nvfp4Error::WeightByteLen { .. }), "got {err}");
    }

    #[test]
    fn nibble_order_swap_is_statistically_invisible() {
        // Why the nibble order needs a cross-tensor argument: swapping the
        // two nibbles permutes columns 2i <-> 2i+1, which never crosses a
        // group boundary (group_size is even and groups are byte-aligned).
        // So per-row and per-group value multisets -- and therefore means,
        // RMS, histograms and extrema -- are identical under both orders.
        let grid = Nvfp4Grid::new("w", 4, 8, 16).unwrap();
        let packed: Vec<u8> = (0..grid.packed_byte_len())
            .map(|i| ((i * 37 + 11) % 256) as u8)
            .collect();
        let scales: Vec<f32> = (0..grid.n_block_scales()).map(|i| 1.0 + i as f32).collect();

        let mut upright: Vec<Vec<f32>> = Vec::new();
        dequantize_rows("w", &packed, &scales, grid, |r| upright.push(r.to_vec())).unwrap();

        // The swapped order, computed directly.
        let swapped: Vec<Vec<f32>> = (0..grid.rows)
            .map(|r| {
                let base = grid.row_base(r);
                let row = &packed[r * grid.packed_cols..(r + 1) * grid.packed_cols];
                let mut out = vec![0f32; grid.cols];
                for (i, &byte) in row.iter().enumerate() {
                    let scale = scales[base + (2 * i) / grid.group_size];
                    let (low, high) = unpack_pair(byte);
                    out[2 * i] = high * scale;
                    out[2 * i + 1] = low * scale;
                }
                out
            })
            .collect();

        for (a, b) in upright.iter().zip(&swapped) {
            let sum_a: f32 = a.iter().sum();
            let sum_b: f32 = b.iter().sum();
            assert_eq!(sum_a, sum_b, "row sums must be swap-invariant");
            let mut sa: Vec<f32> = a.clone();
            let mut sb: Vec<f32> = b.clone();
            sa.sort_by(f32::total_cmp);
            sb.sort_by(f32::total_cmp);
            assert_eq!(sa, sb, "row multisets must be swap-invariant");
        }
        // ...and yet the two orders really do differ elementwise, which is
        // exactly why the order has to be settled against the checkpoint.
        assert_ne!(upright, swapped);
    }

    /// Re-runs the cross-tensor measurement documented at the top of this
    /// module against the real checkpoint. Gated because the checkpoint is
    /// 182 GB and lives only on the Spark nodes:
    ///
    /// ```text
    /// NVFP4_MODEL_PATH=~/models/GLM-5.3-Flash-NVFP4 cargo test --lib nvfp4
    /// ```
    // `#[ignore]`, not an early `return`: returning early reports "ok", so
    // a CI run without the checkpoint would show this verification as
    // passing when it never executed.
    #[test]
    #[ignore = "needs NVFP4_MODEL_PATH pointing at an NVFP4 checkpoint"]
    fn real_checkpoint_nibble_order() {
        let dir = std::env::var("NVFP4_MODEL_PATH")
            .expect("NVFP4_MODEL_PATH must be set to run this test");
        let files = ShardedSafeTensors::open(std::path::Path::new(&dir))
            .expect("open the NVFP4 checkpoint");
        let prefix = "model.language_model.layers.3.mlp.experts.0.";
        let load = |proj: &str| -> Vec<Vec<f32>> {
            let name = format!("{prefix}{proj}.weight");
            let info = files
                .tensor_info(&name)
                .unwrap_or_else(|| panic!("{name} missing from the checkpoint"));
            let packed = files.tensor_data(&name).expect("packed payload");
            let Nvfp4Companions { grid, scales } =
                resolve_companions(&files, &name, info, NVFP4_GROUP_SIZE)
                    .expect("companions resolve");
            let mut rows = Vec::with_capacity(grid.rows);
            dequantize_rows(&name, packed, &scales, grid, |r| rows.push(r.to_vec()))
                .expect("dequantize");
            rows
        };
        // up_proj is [intermediate, hidden]: neuron j is a ROW, and a nibble
        // swap (which permutes columns) cannot move it. Ground truth.
        let up = load("up_proj");
        // down_proj is [hidden, intermediate]: neuron j is a COLUMN, so a
        // nibble swap exchanges neurons 2j and 2j+1.
        let down = load("down_proj");
        let inter = up.len();
        assert_eq!(down[0].len(), inter, "intermediate axis must agree");

        let norm2 = |v: &[f32]| -> f64 { v.iter().map(|x| f64::from(*x) * f64::from(*x)).sum() };
        let up_norms: Vec<f64> = up.iter().map(|r| norm2(r).sqrt()).collect();
        let mut down_norms = vec![0f64; inter];
        for row in &down {
            for (j, v) in row.iter().enumerate() {
                down_norms[j] += f64::from(*v) * f64::from(*v);
            }
        }
        for d in &mut down_norms {
            *d = d.sqrt();
        }
        let pearson = |a: &[f64], b: &[f64]| -> f64 {
            let n = a.len() as f64;
            let ma = a.iter().sum::<f64>() / n;
            let mb = b.iter().sum::<f64>() / n;
            let cov: f64 = a.iter().zip(b).map(|(x, y)| (x - ma) * (y - mb)).sum();
            let va: f64 = a.iter().map(|x| (x - ma).powi(2)).sum::<f64>().sqrt();
            let vb: f64 = b.iter().map(|y| (y - mb).powi(2)).sum::<f64>().sqrt();
            cov / (va * vb)
        };
        let upright = pearson(&up_norms, &down_norms);
        // The swapped order exchanges adjacent down_proj columns.
        let mut swapped_norms = down_norms.clone();
        for pair in swapped_norms.as_chunks_mut::<2>().0 {
            pair.swap(0, 1);
        }
        let swapped = pearson(&up_norms, &swapped_norms);
        eprintln!("nibble order: upright r={upright:+.4}, swapped r={swapped:+.4}");
        assert!(
            upright > swapped,
            "low-nibble-is-even-column must score higher: \
             upright r={upright:+.4}, swapped r={swapped:+.4}"
        );
        assert!(
            upright > 0.5,
            "the correct order should show a strong neuron-level \
             correlation, got r={upright:+.4}"
        );
    }
}
