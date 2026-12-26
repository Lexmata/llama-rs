//! OCP microscaling MXFP4 decoder (GGUF type 39).
//!
//! Layout matches the GGUF `block_mxfp4` block exactly: one E8M0 scale byte
//! `e` followed by 16 bytes of packed E2M1 nibbles, where byte `j` carries
//! element `j` in its low nibble and element `j + 16` in its high nibble.
//! 32 elements, 17 bytes per block.
//!
//! Decode convention follows the OCP MXFP4 dot-product definition: the E2M1
//! codebook is stored doubled (`kvalues_fp4`, shared with NVFP4) and the
//! scale is halved, so `value = KVALUES_FP4_DOUBLED[nibble] *
//! e8m0_to_fp32_half(e)`. The two factors of two cancel exactly, giving the
//! OCP value `E2M1(nibble) * 2^(e-127)`.
//!
//! Reference: <https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf>

use super::blocks::BlockMxfp4;

/// Doubled E2M1 codebook, identical to the OCP `kvalues_fp4`
/// (`kvalues_mxfp4` is a `#define` alias for it).
const KVALUES_FP4_DOUBLED: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];

/// Decode an E8M0 scale byte to `2^(e-127) / 2`, bit-for-bit identical to
/// the reference `e8m0_to_fp32_half` (which folds the codebook doubling into
/// the scale).
///
/// NaN is explicitly not handled (`e == 0xFF` falls through to the normalized
/// path and yields 2^127); this mirrors that quirk rather than diverging from
/// the reference.
fn e8m0_to_fp32_half(e: u8) -> f32 {
    let bits = if e < 2 {
        // 0x00200000 = 2^-128, 0x00400000 = 2^-127.
        0x0020_0000u32 << e
    } else {
        // 0.5 * 2^(e-127) = 2^(e-128): normalized f32 with exponent (e-1).
        ((e - 1) as u32) << 23
    };
    f32::from_bits(bits)
}

/// Dequantize an MXFP4 block to f32 (32 elements).
pub fn dequantize_mxfp4(block: &BlockMxfp4, output: &mut [f32; 32]) {
    let scale = e8m0_to_fp32_half(block.e);
    for j in 0..16 {
        let byte = block.qs[j];
        output[j] = KVALUES_FP4_DOUBLED[(byte & 0x0F) as usize] as f32 * scale;
        output[j + 16] = KVALUES_FP4_DOUBLED[(byte >> 4) as usize] as f32 * scale;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// E2M1 codebook spot checks at unit scale (`e = 127` -> full scale
    /// 2^0, halved to 2^-1, which un-doubles the table): nibble 7 is the
    /// max 6.0, nibble 15 the min -6.0, nibble 0/8 are zero.
    #[test]
    fn e2m1_known_vectors_at_unit_scale() {
        let mut block = BlockMxfp4 {
            e: 127,
            qs: [0u8; 16],
        };
        // Low nibbles: elements 0..16. High nibbles: elements 16..32.
        block.qs[0] = 0x70; // element 0 = 0, element 16 = 7
        block.qs[1] = 0xF6; // element 1 = 6, element 17 = 15
        let mut out = [0.0f32; 32];
        dequantize_mxfp4(&block, &mut out);
        assert_eq!(out[0], 0.0);
        assert_eq!(out[16], 6.0);
        assert_eq!(out[1], 4.0);
        assert_eq!(out[17], -6.0);
    }

    /// Every E2M1 nibble decodes to its OCP value at `e = 127` (full
    /// scale 2^0; the halved 2^-1 un-doubles the codebook).
    #[test]
    fn full_codebook_matches_ocp_e2m1() {
        // OCP E2M1 values in nibble order.
        let expected = [
            0.0f32, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0,
            -6.0,
        ];
        for (nibble, &want) in expected.iter().enumerate() {
            let mut block = BlockMxfp4 {
                e: 127,
                qs: [0u8; 16],
            };
            block.qs[0] = nibble as u8; // low nibble -> element 0
            let mut out = [0.0f32; 32];
            dequantize_mxfp4(&block, &mut out);
            assert_eq!(
                out[0].to_bits(),
                want.to_bits(),
                "nibble {nibble:#x}: got {}, want {want}",
                out[0]
            );
        }
    }

    /// Scale sweep: the halved scale is 2^(e-128), so `e = 127` is 2^-1,
    /// `e = 129` is 2^1.
    #[test]
    fn scale_byte_sweep() {
        for (e, scale) in [(127u8, 0.5f32), (128, 1.0), (129, 2.0), (130, 4.0)] {
            let block = BlockMxfp4 {
                e,
                qs: [0x77u8; 16],
            };
            let mut out = [0.0f32; 32];
            dequantize_mxfp4(&block, &mut out);
            // Nibble 7 is codebook value 12; times the halved scale.
            for &v in &out {
                assert_eq!(v, 12.0 * scale, "e={e}");
            }
        }
    }

    /// Subnormal E8M0 scales (`e = 0, 1`) decode to 2^-128 / 2^-127,
    /// matching the reference denormal bit patterns.
    #[test]
    fn subnormal_scales() {
        assert_eq!(e8m0_to_fp32_half(0).to_bits(), 0x0020_0000);
        assert_eq!(e8m0_to_fp32_half(1).to_bits(), 0x0040_0000);
        assert_eq!(e8m0_to_fp32_half(2).to_bits(), 1u32 << 23);
    }

    /// `e = 0xFF` is NaN per the OCP spec, but the half-scale decoder
    /// does not handle it and yields 2^127. Mirror the reference, pinned
    /// so any "fix" is a deliberate, reviewed change rather than drift.
    #[test]
    fn ff_scale_matches_the_quantized_scaling_convention() {
        assert_eq!(e8m0_to_fp32_half(0xFF).to_bits(), 0x7F00_0000);
    }

    /// Nibble layout: low nibbles are elements 0..16, high nibbles are
    /// elements 16..32 (the same split Q4_0 uses). Expectations are
    /// hard-coded OCP E2M1 values, NOT read back out of
    /// `KVALUES_FP4_DOUBLED` — deriving them from the table under test
    /// would let a wrong codebook pass.
    #[test]
    fn nibble_layout_low_first_half_high_second_half() {
        // e = 127 -> halved scale 2^-1, un-doubling the codebook.
        let mut qs = [0u8; 16];
        for (j, b) in qs.iter_mut().enumerate() {
            *b = (j as u8) | (((j as u8 + 8) % 16) << 4);
        }
        let block = BlockMxfp4 { e: 127, qs };
        let mut out = [0.0f32; 32];
        dequantize_mxfp4(&block, &mut out);
        // OCP E2M1 in nibble order.
        let e2m1 = [
            0.0f32, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0,
            -6.0,
        ];
        for j in 0..16 {
            assert_eq!(out[j], e2m1[j], "element {j}");
            assert_eq!(out[j + 16], e2m1[(j + 8) % 16], "element {}", j + 16);
        }
    }

    /// Full-block propagation through the real entry point (not just the
    /// scale helper): e = 130 -> halved scale 2^2, nibble 7 -> 12*4,
    /// nibble 5 -> 6*4.
    #[test]
    fn full_block_propagates_scale_and_codebook() {
        let block = BlockMxfp4 {
            e: 130,
            qs: [0x75u8; 16],
        };
        let mut out = [0.0f32; 32];
        dequantize_mxfp4(&block, &mut out);
        // 0x75: low nibble 5 -> codebook 6, high nibble 7 -> codebook 12.
        for j in 0..16 {
            assert_eq!(out[j], 24.0, "element {j}");
            assert_eq!(out[j + 16], 48.0, "element {}", j + 16);
        }
    }
}
