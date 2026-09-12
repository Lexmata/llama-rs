//! Tensor data types

use crate::gguf::GgmlType;

/// Data type for tensor elements
///
/// `#[non_exhaustive]`: new dtypes arrive whenever a checkpoint format
/// adds one (FP8E4M3 was the most recent), and each addition would
/// otherwise be a compile break for every downstream exhaustive match.
/// Consumers outside this crate need a wildcard arm. Matches *inside* the
/// crate are unaffected and stay exhaustively checked, which is what keeps
/// `block_size`, `block_bytes`, `name` and the wire tag table honest.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum DType {
    // Floating point types
    F32,
    F16,
    BF16,
    F64,
    // Integer types
    I8,
    I16,
    I32,
    I64,
    U8,
    // Legacy quantized types (block size 32)
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
    Q8_1,
    // K-quant types (block size 256)
    Q2K,
    Q3K,
    Q4K,
    Q5K,
    Q6K,
    Q8K,
    // IQ (importance-weighted) quant types
    IQ2XXS,
    IQ2XS,
    IQ2S,
    IQ3XXS,
    IQ3S,
    IQ4XS,
    IQ4NL,
    IQ1S,
    IQ1M,
    // Ternary quant types
    TQ1_0,
    TQ2_0,
    /// OCP microscaling MXFP4 (GGML type 39): 32 E2M1 values sharing one
    /// E8M0 scale byte, 17 bytes per block. Shipped by DeepSeek-V4
    /// checkpoints for routed-expert weights (`expert_dtype: fp4`).
    MXFP4,
    /// OCP microscaling MXFP8: 32 E4M3 values sharing one UE8M0 scale
    /// byte, 33 bytes per block. Shipped by DeepSeek-V4.1 checkpoints
    /// for engram memory tables. Unlike [`Self::FP8E4M3`], the scale
    /// rides inline in every block, so this variant is self-contained.
    ///
    /// There is no GGML type for MXFP8, so `From<GgmlType>` never yields
    /// this variant, exactly like `FP8E4M3`.
    MXFP8,
    /// 8-bit float, OCP E4M3FN (1 sign / 4 exponent / 3 mantissa, no
    /// infinities, `0x7F` = NaN).
    ///
    /// Unlike every other compressed type here, an FP8 element carries no
    /// scale of its own: DeepSeek-V3 / GLM-style checkpoints store one f32
    /// per 128x128 tile in a separate `*.weight_scale_inv` companion
    /// tensor. `block_size` is therefore 1 -- the block structure lives in
    /// the companion, not in the element stream -- and any consumer that
    /// wants real values needs the companion too. See
    /// [`crate::safetensors::fp8`].
    ///
    /// There is no GGML type for FP8, so `From<GgmlType>` never yields this
    /// variant; it only arrives from a SafeTensors header.
    FP8E4M3,
}

impl DType {
    /// Every variant, for exhaustive iteration where the type system cannot
    /// do it directly (wire-format round-trips, table completeness checks).
    ///
    /// Kept honest by `all_lists_every_variant`, whose match is exhaustive:
    /// adding a variant is a compile error there, and the arm you are forced
    /// to write says to add it here too.
    pub const ALL: &'static [Self] = &[
        Self::F32,
        Self::F16,
        Self::BF16,
        Self::F64,
        Self::I8,
        Self::I16,
        Self::I32,
        Self::I64,
        Self::U8,
        Self::Q4_0,
        Self::Q4_1,
        Self::Q5_0,
        Self::Q5_1,
        Self::Q8_0,
        Self::Q8_1,
        Self::Q2K,
        Self::Q3K,
        Self::Q4K,
        Self::Q5K,
        Self::Q6K,
        Self::Q8K,
        Self::IQ2XXS,
        Self::IQ2XS,
        Self::IQ2S,
        Self::IQ3XXS,
        Self::IQ3S,
        Self::IQ4XS,
        Self::IQ4NL,
        Self::IQ1S,
        Self::IQ1M,
        Self::TQ1_0,
        Self::TQ2_0,
        Self::FP8E4M3,
        Self::MXFP4,
        Self::MXFP8,
    ];

    /// Block size for this type (number of elements per block)
    pub const fn block_size(&self) -> usize {
        match self {
            // Non-quantized types have block size 1
            Self::F32 | Self::F16 | Self::BF16 | Self::F64 => 1,
            Self::I8 | Self::I16 | Self::I32 | Self::I64 | Self::U8 => 1,
            // FP8: one byte per element; the 128x128 block structure lives
            // in the companion scale tensor, not in the element stream.
            Self::FP8E4M3 => 1,
            // Legacy quants: 32 elements per block
            Self::Q4_0 | Self::Q4_1 | Self::Q5_0 | Self::Q5_1 | Self::Q8_0 | Self::Q8_1 => 32,
            // K-quants: 256 elements per block
            Self::Q2K | Self::Q3K | Self::Q4K | Self::Q5K | Self::Q6K | Self::Q8K => 256,
            // IQ types: 256 elements per block (except IQ4NL which uses 32)
            Self::IQ2XXS
            | Self::IQ2XS
            | Self::IQ2S
            | Self::IQ3XXS
            | Self::IQ3S
            | Self::IQ4XS
            | Self::IQ1S
            | Self::IQ1M => 256,
            Self::IQ4NL => 32,
            // Ternary quants: 256 elements per block
            Self::TQ1_0 | Self::TQ2_0 => 256,
            // MXFP4 microscaling: 32 elements per block
            Self::MXFP4 => 32,
            // MXFP8 microscaling: 32 elements per block
            Self::MXFP8 => 32,
        }
    }

    /// Bytes per block for this type
    pub const fn block_bytes(&self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 | Self::BF16 => 2,
            Self::F64 => 8,
            Self::I8 | Self::U8 | Self::FP8E4M3 => 1,
            Self::I16 => 2,
            Self::I32 => 4,
            Self::I64 => 8,
            Self::Q4_0 => 18,
            Self::Q4_1 => 20,
            Self::Q5_0 => 22,
            Self::Q5_1 => 24,
            Self::Q8_0 => 34,
            Self::Q8_1 => 36,
            Self::Q2K => 84,
            Self::Q3K => 110,
            Self::Q4K => 144,
            Self::Q5K => 176,
            Self::Q6K => 210,
            Self::Q8K => 292,
            Self::IQ2XXS => 66,
            Self::IQ2XS => 74,
            Self::IQ2S => 82,
            Self::IQ3XXS => 98,
            Self::IQ3S => 110,
            Self::IQ4XS => 136,
            Self::IQ4NL => 18,
            Self::IQ1S => 50,
            Self::IQ1M => 56,
            Self::TQ1_0 => 54,
            Self::TQ2_0 => 66,
            Self::MXFP4 => 17,
            Self::MXFP8 => 33,
        }
    }

    /// Whether values need decoding before arithmetic.
    ///
    /// This is a negative list, so [`Self::FP8E4M3`] falls through to
    /// `true` -- which is correct: an E4M3 byte is not directly usable and
    /// callers must decode it. Two consequences were checked when FP8 was
    /// added, and both are the wanted behaviour:
    /// `shard_weight`/`merge_shards` refuse it (FP8 sharding is not
    /// supported), and the streaming byte-size math takes the quantized
    /// branch, which with `block_size == 1` and `block_bytes == 1` computes
    /// exactly `numel` bytes.
    ///
    /// It does NOT make FP8 eligible for the CUDA quantized-upload path:
    /// that is gated by a positive allowlist (`has_quantized_kernel`), and
    /// there is no FP8 matmul kernel.
    pub const fn is_quantized(&self) -> bool {
        !matches!(
            self,
            Self::F32
                | Self::F16
                | Self::BF16
                | Self::F64
                | Self::I8
                | Self::I16
                | Self::I32
                | Self::I64
                | Self::U8
        )
    }

    /// Returns a human-readable name for the dtype
    pub const fn name(&self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::F16 => "F16",
            Self::BF16 => "BF16",
            Self::F64 => "F64",
            Self::I8 => "I8",
            Self::I16 => "I16",
            Self::I32 => "I32",
            Self::I64 => "I64",
            Self::U8 => "U8",
            Self::Q4_0 => "Q4_0",
            Self::Q4_1 => "Q4_1",
            Self::Q5_0 => "Q5_0",
            Self::Q5_1 => "Q5_1",
            Self::Q8_0 => "Q8_0",
            Self::Q8_1 => "Q8_1",
            Self::Q2K => "Q2_K",
            Self::Q3K => "Q3_K",
            Self::Q4K => "Q4_K",
            Self::Q5K => "Q5_K",
            Self::Q6K => "Q6_K",
            Self::Q8K => "Q8_K",
            Self::IQ2XXS => "IQ2_XXS",
            Self::IQ2XS => "IQ2_XS",
            Self::IQ2S => "IQ2_S",
            Self::IQ3XXS => "IQ3_XXS",
            Self::IQ3S => "IQ3_S",
            Self::IQ4XS => "IQ4_XS",
            Self::IQ4NL => "IQ4_NL",
            Self::IQ1S => "IQ1_S",
            Self::IQ1M => "IQ1_M",
            Self::TQ1_0 => "TQ1_0",
            Self::TQ2_0 => "TQ2_0",
            Self::MXFP4 => "MXFP4",
            Self::MXFP8 => "MXFP8",
            // Matches the SafeTensors header spelling so a dtype in a log
            // line can be grepped straight back to the checkpoint.
            Self::FP8E4M3 => "F8_E4M3",
        }
    }

    /// Average bits stored per weight. Derived from the block geometry rather
    /// than a hand-written table, so a newly added dtype cannot silently get
    /// the wrong answer here. Integer division truncates (Q8_0 is 8.5 bits
    /// per weight and reports 8), which is correct for a floor comparison.
    pub const fn bits_per_weight(&self) -> usize {
        self.block_bytes() * 8 / self.block_size()
    }

    /// Calculate the byte size needed for a given number of elements.
    ///
    /// `n_elements` frequently derives from untrusted model file metadata
    /// (GGUF/SafeTensors shapes, HuggingFace `config.json` fields) that
    /// isn't otherwise bounded before reaching here. A plain `n_blocks *
    /// block_bytes` wraps silently in a release build once the product
    /// exceeds `usize::MAX`, turning a huge logical size into a small one —
    /// the caller then allocates an undersized buffer and indexes it by the
    /// large logical shape (CWE-190, integer-overflow-to-out-of-bounds).
    ///
    /// This saturates at `usize::MAX` instead of wrapping. Saturation is
    /// safe here because every caller of this function uses the result
    /// either as an allocation size (which will fail loudly — abort/panic
    /// on an allocation request that large — rather than silently
    /// undersizing) or as an "expected size" compared against an actual
    /// buffer length (`data.len() != expected_size`,
    /// `offset + required_size > storage.len()`), and no real buffer is
    /// `usize::MAX` bytes long, so the comparison fails and surfaces as an
    /// error instead of an undersized allocation.
    pub const fn size_for_elements(&self, n_elements: usize) -> usize {
        let block_size = self.block_size();
        let block_bytes = self.block_bytes();
        // For quantized types, elements must be a multiple of block_size.
        // We round up to handle partial blocks.
        let n_blocks = n_elements.div_ceil(block_size);
        n_blocks.saturating_mul(block_bytes)
    }
}

impl From<GgmlType> for DType {
    fn from(ggml_type: GgmlType) -> Self {
        match ggml_type {
            GgmlType::F32 => DType::F32,
            GgmlType::F16 => DType::F16,
            GgmlType::BF16 => DType::BF16,
            GgmlType::F64 => DType::F64,
            GgmlType::I8 => DType::I8,
            GgmlType::I16 => DType::I16,
            GgmlType::I32 => DType::I32,
            GgmlType::I64 => DType::I64,
            GgmlType::Q4_0 => DType::Q4_0,
            GgmlType::Q4_1 => DType::Q4_1,
            GgmlType::Q5_0 => DType::Q5_0,
            GgmlType::Q5_1 => DType::Q5_1,
            GgmlType::Q8_0 => DType::Q8_0,
            GgmlType::Q8_1 => DType::Q8_1,
            GgmlType::Q2K => DType::Q2K,
            GgmlType::Q3K => DType::Q3K,
            GgmlType::Q4K => DType::Q4K,
            GgmlType::Q5K => DType::Q5K,
            GgmlType::Q6K => DType::Q6K,
            GgmlType::Q8K => DType::Q8K,
            GgmlType::IQ2XXS => DType::IQ2XXS,
            GgmlType::IQ2XS => DType::IQ2XS,
            GgmlType::IQ2S => DType::IQ2S,
            GgmlType::IQ3XXS => DType::IQ3XXS,
            GgmlType::IQ3S => DType::IQ3S,
            GgmlType::IQ4XS => DType::IQ4XS,
            GgmlType::IQ4NL => DType::IQ4NL,
            GgmlType::IQ1S => DType::IQ1S,
            GgmlType::IQ1M => DType::IQ1M,
            GgmlType::TQ1_0 => DType::TQ1_0,
            GgmlType::TQ2_0 => DType::TQ2_0,
            GgmlType::MXFP4 => DType::MXFP4,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dtype_size_for_elements() {
        // F32: 4 bytes per element
        assert_eq!(DType::F32.size_for_elements(10), 40);

        // Q4_0: 18 bytes per 32 elements
        assert_eq!(DType::Q4_0.size_for_elements(32), 18);
        assert_eq!(DType::Q4_0.size_for_elements(64), 36);

        // Q4K: 144 bytes per 256 elements
        assert_eq!(DType::Q4K.size_for_elements(256), 144);
        assert_eq!(DType::Q4K.size_for_elements(512), 288);
    }

    #[test]
    fn test_size_for_elements_saturates_on_overflow() {
        // `size_for_elements` is `n_blocks.saturating_mul(block_bytes)` where
        // `n_blocks == n_elements.div_ceil(block_size)`, so the result is
        // roughly `n_elements * (block_bytes / block_size)`.
        //
        // That ratio decides whether overflow is even reachable:
        //
        // * Non-quantized types have `block_size == 1` and `block_bytes` of 4
        //   or 8, so the ratio exceeds 1 and a large element count DOES
        //   overflow. Saturating is what stops it wrapping to a small value
        //   that would then under-allocate a buffer indexed by the full
        //   logical extent.
        // * Every quantized type stores FEWER bytes than it has elements
        //   (Q4_0 is 18 bytes per 32, Q4K is 144 per 256), so the ratio is
        //   below 1 and the product cannot overflow for any `usize` input.
        //
        // So the guard is load-bearing only for the non-quantized types. The
        // quantized cases are asserted here as exact values rather than as
        // saturation, because asserting saturation for them would be
        // asserting something that can never happen — a test that passes for
        // the wrong reason.
        assert_eq!(DType::F64.size_for_elements(usize::MAX), usize::MAX);
        assert_eq!(DType::F32.size_for_elements(usize::MAX), usize::MAX);

        // Quantized: no overflow, so the real (large but exact) value.
        assert_eq!(
            DType::Q4_0.size_for_elements(usize::MAX),
            usize::MAX.div_ceil(32) * 18
        );
        assert_eq!(
            DType::Q4K.size_for_elements(usize::MAX),
            usize::MAX.div_ceil(256) * 144
        );

        // And the ordinary path still computes what it always did.
        assert_eq!(DType::F32.size_for_elements(10), 40);
        assert_eq!(DType::Q4_0.size_for_elements(32), 18);
    }

    #[test]
    fn test_bits_per_weight() {
        // Non-quantized: block_size 1, so bits_per_weight == block_bytes * 8.
        assert_eq!(DType::F32.bits_per_weight(), 32);
        // Q8_0: 34 bytes / 32 elements = 8.5 bits/weight, truncates to 8.
        assert_eq!(DType::Q8_0.bits_per_weight(), 8);
        // Q4_0: 18 bytes / 32 elements = 4.5 bits/weight, truncates to 4.
        assert_eq!(DType::Q4_0.bits_per_weight(), 4);
    }

    #[test]
    fn test_is_quantized() {
        assert!(!DType::F32.is_quantized());
        assert!(!DType::F16.is_quantized());
        assert!(!DType::I32.is_quantized());
        assert!(DType::Q4_0.is_quantized());
        assert!(DType::Q4K.is_quantized());
        assert!(DType::IQ2XXS.is_quantized());
    }

    #[test]
    fn test_from_ggml_type() {
        assert_eq!(DType::from(GgmlType::F32), DType::F32);
        assert_eq!(DType::from(GgmlType::Q4_0), DType::Q4_0);
        assert_eq!(DType::from(GgmlType::Q4K), DType::Q4K);
    }

    /// FP8 is one byte per element with no self-contained block structure:
    /// the 128x128 tiling lives in a separate companion tensor, so the
    /// element stream is flat. If `block_size` ever became 128 (a tempting
    /// misreading of "128x128 block-scaled"), `size_for_elements` would
    /// under-report by 128x and every FP8 buffer would be allocated far too
    /// small.
    #[test]
    fn fp8_is_one_byte_per_element() {
        assert_eq!(DType::FP8E4M3.block_size(), 1);
        assert_eq!(DType::FP8E4M3.block_bytes(), 1);
        assert_eq!(DType::FP8E4M3.bits_per_weight(), 8);
        assert_eq!(DType::FP8E4M3.size_for_elements(0), 0);
        assert_eq!(DType::FP8E4M3.size_for_elements(1), 1);
        // A real DeepSeek-V3 shape, deliberately not a multiple of 128.
        assert_eq!(DType::FP8E4M3.size_for_elements(576 * 7168), 4_128_768);
    }

    /// `is_quantized` is a negative list, so FP8 inherits `true`. That is
    /// the intended answer -- an E4M3 byte needs decoding -- but it is
    /// inherited rather than stated, so pin it: flipping it would silently
    /// change which branch the streaming size math and the tensor-parallel
    /// guards take.
    #[test]
    fn fp8_counts_as_quantized() {
        assert!(DType::FP8E4M3.is_quantized());
        // ...and the quantized branch of the streaming size math, which
        // divides by block_size and multiplies by block_bytes, still yields
        // exactly one byte per element for FP8.
        let numel = 4096usize;
        assert_eq!(
            (numel / DType::FP8E4M3.block_size()) * DType::FP8E4M3.block_bytes(),
            numel
        );
    }

    #[test]
    fn fp8_name_matches_the_safetensors_spelling() {
        assert_eq!(DType::FP8E4M3.name(), "F8_E4M3");
    }

    /// `ALL` is hand-maintained, so pin it to the variant set. The match is
    /// exhaustive: a new variant fails to compile here, and fixing that arm
    /// is the prompt to extend `ALL`.
    #[test]
    fn all_lists_every_variant() {
        for d in DType::ALL {
            // Exhaustive on purpose -- do not add a `_` arm.
            match d {
                DType::F32
                | DType::F16
                | DType::BF16
                | DType::F64
                | DType::I8
                | DType::I16
                | DType::I32
                | DType::I64
                | DType::U8
                | DType::Q4_0
                | DType::Q4_1
                | DType::Q5_0
                | DType::Q5_1
                | DType::Q8_0
                | DType::Q8_1
                | DType::Q2K
                | DType::Q3K
                | DType::Q4K
                | DType::Q5K
                | DType::Q6K
                | DType::Q8K
                | DType::IQ2XXS
                | DType::IQ2XS
                | DType::IQ2S
                | DType::IQ3XXS
                | DType::IQ3S
                | DType::IQ4XS
                | DType::IQ4NL
                | DType::IQ1S
                | DType::IQ1M
                | DType::TQ1_0
                | DType::TQ2_0
                | DType::FP8E4M3
                | DType::MXFP4
                | DType::MXFP8 => {}
            }
        }
        // No duplicates: a copy-paste slip in ALL would otherwise hide a
        // genuinely missing variant behind a correct-looking length.
        for (i, a) in DType::ALL.iter().enumerate() {
            assert!(
                !DType::ALL[..i].contains(a),
                "DType::ALL lists {a:?} more than once"
            );
        }
    }
}
