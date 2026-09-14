//! OCP microscaling MXFP8 decoder for V41 engram tables.
//!
//! Layout: 32 E4M3 bytes sharing one UE8M0 scale byte, 33 bytes per block.
//! Decode: `value = E4M3(byte) * 2^(e-127)`; a UE8M0 NaN scale (`0xFF`)
//! is an error, never silent.
//!
//! Reference: <https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf>

use super::fp8::FP8_E4M3_LUT;
use crate::tensor::TensorError;

/// Decode a UE8M0 scale byte to `2^(e-127)`.
///
/// UE8M0 is an unsigned 8-bit biased exponent (bias 127) with no
/// mantissa bits, so every byte except `0xFF` (NaN) is an exact power
/// of two. `e = 0` yields `2^-127`, an f32 subnormal pinned here by
/// bits (`0x0040_0000`); every other valid byte is a normalized f32
/// whose exponent field is `e` itself.
///
/// The NaN byte is NOT handled here: it is rejected in
/// [`dequantize_mxfp8_block`] before this is ever called (hence the
/// debug assert, not a silent decode).
fn ue8m0_to_fp32(e: u8) -> f32 {
    debug_assert!(e != 0xFF, "UE8M0 NaN must be rejected by the caller");
    ue8m0_scale(e).expect("ue8m0_to_fp32 called with the NaN byte")
}

/// Shared UE8M0 factor for MXFP8 decoders whose block geometry is not
/// the fixed 32-wide row: the engram embed rows (one scale per
/// contiguous group) and the 2D `wkv` blocks (`weight[o, i] *
/// scale[o / bh, i / bw]`). Bit-identical to the factor inside
/// [`dequantize_mxfp8_block`] (same bit construction, per-element
/// multiply), so a 32-wide group decodes exactly like the block entry
/// point. Returns `None` on the NaN byte (`0xFF`) — the caller must
/// fail loudly, never substitute a silent scale.
pub(crate) fn ue8m0_scale(e: u8) -> Option<f32> {
    if e == 0xFF {
        return None;
    }
    let bits = if e == 0 {
        // 2^-127: below the f32 normal floor, exact as a subnormal.
        0x0040_0000u32
    } else {
        // 2^(e-127): normalized f32 with exponent field e.
        (e as u32) << 23
    };
    Some(f32::from_bits(bits))
}

/// Dequantize one MXFP8 block (32 E4M3 values, one UE8M0 scale) to f32.
///
/// `out[i] = E4M3(values[i]) * 2^(scale_e8m0 - 127)`. E4M3 bytes decode
/// through the shared [`FP8_E4M3_LUT`] -- the single-copy E4M3 decoder
/// both the KV cache and the block-scaled FP8 path use -- so this
/// cannot drift from them.
///
/// A NaN scale byte (`0xFF`) returns
/// [`TensorError::InvalidMxfp8Scale`] and leaves `out` untouched. An
/// E4M3 NaN *value* (`0x7F`/`0xFF`) is not an error: it decodes to NaN
/// in its lane.
pub fn dequantize_mxfp8_block(
    values: &[u8; 32],
    scale_e8m0: u8,
    out: &mut [f32; 32],
) -> Result<(), TensorError> {
    if scale_e8m0 == 0xFF {
        return Err(TensorError::InvalidMxfp8Scale);
    }
    let scale = ue8m0_to_fp32(scale_e8m0);
    for (o, &b) in out.iter_mut().zip(values.iter()) {
        *o = FP8_E4M3_LUT[b as usize] * scale;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::{DType, TensorError};

    /// E4M3 spot checks at unit scale (`e = 127` -> `2^0`): max 448.0
    /// (`0x7E`), min -448.0 (`0xFE`), zero, and unit values. Expected
    /// vectors are OCP E4M3FN values, NOT read back out of any decoder.
    #[test]
    fn e4m3_known_vectors_at_unit_scale() {
        let mut values = [0u8; 32];
        values[0] = 0x00; // +0.0
        values[1] = 0x38; // 1.0
        values[2] = 0xB8; // -1.0
        values[3] = 0x7E; // 448.0 (max)
        values[4] = 0xFE; // -448.0 (min)
        values[5] = 0x30; // 0.5
        let mut out = [0.0f32; 32];
        dequantize_mxfp8_block(&values, 127, &mut out).unwrap();
        assert_eq!(out[0].to_bits(), 0.0f32.to_bits());
        assert_eq!(out[1], 1.0);
        assert_eq!(out[2], -1.0);
        assert_eq!(out[3], 448.0);
        assert_eq!(out[4], -448.0);
        assert_eq!(out[5], 0.5);
    }

    /// E4M3 subnormals decode to `m * 2^-9` for `m = 1..=7`, and `0x08`
    /// is the smallest normal `2^-6` (OCP MX spec, E4M3FN section).
    #[test]
    fn e4m3_subnormals() {
        let mut values = [0u8; 32];
        for m in 1u8..=7 {
            values[m as usize - 1] = m;
        }
        values[7] = 0x08;
        let mut out = [0.0f32; 32];
        dequantize_mxfp8_block(&values, 127, &mut out).unwrap();
        for m in 1u8..=7 {
            assert_eq!(
                out[m as usize - 1],
                (m as f32) * 2f32.powi(-9),
                "subnormal mantissa {m}"
            );
        }
        assert_eq!(out[7], 2f32.powi(-6));
    }

    /// UE8M0 scale sweep at a fixed E4M3 value of 1.0 (`0x38`):
    /// `e = 127` multiplies by 1.0, `e = 128` by 2.0, `e = 0` by
    /// `2^-127` (bit-pinned: 2^-127 is an f32 subnormal, so this also
    /// pins the subnormal scale encoding).
    #[test]
    fn scale_byte_sweep() {
        for (e, want) in [(127u8, 1.0f32), (128, 2.0), (129, 4.0)] {
            let values = [0x38u8; 32];
            let mut out = [0.0f32; 32];
            dequantize_mxfp8_block(&values, e, &mut out).unwrap();
            for &v in &out {
                assert_eq!(v, want, "e={e}");
            }
        }
        // e = 0 -> 2^-127, bits 0x00400000.
        assert_eq!(ue8m0_to_fp32(0).to_bits(), 0x0040_0000);
        let values = [0x38u8; 32];
        let mut out = [0.0f32; 32];
        dequantize_mxfp8_block(&values, 0, &mut out).unwrap();
        for &v in &out {
            assert_eq!(v.to_bits(), 0x0040_0000, "e=0 must scale 1.0 to 2^-127");
        }
    }

    /// UE8M0 NaN (`0xFF`) is an error, never silent: the block decodes
    /// to nothing (the output buffer is left untouched) and the caller
    /// must handle it.
    #[test]
    fn ff_scale_is_an_error() {
        let values = [0x38u8; 32];
        let mut out = [7.0f32; 32];
        let err = dequantize_mxfp8_block(&values, 0xFF, &mut out).unwrap_err();
        assert!(
            matches!(err, TensorError::InvalidMxfp8Scale),
            "unexpected error: {err:?}"
        );
        for &v in &out {
            assert_eq!(v, 7.0, "failed decode must not touch the output");
        }
    }

    /// Only the SCALE NaN errors: an E4M3 NaN value (`0x7F`) with a
    /// valid scale decodes to NaN and still returns Ok.
    #[test]
    fn value_nan_propagates_without_error() {
        let mut values = [0x38u8; 32];
        values[0] = 0x7F; // E4M3FN NaN
        let mut out = [0.0f32; 32];
        dequantize_mxfp8_block(&values, 127, &mut out).unwrap();
        assert!(out[0].is_nan());
        assert_eq!(out[1], 1.0);
    }

    /// Full-block propagation through the real entry point: `e = 130`
    /// scales by 8.0, applied element-wise to distinct E4M3 values.
    #[test]
    fn full_block_propagates_scale_and_values() {
        let mut values = [0x38u8; 32]; // 1.0
        values[0] = 0x7E; // 448.0
        values[31] = 0xB8; // -1.0
        let mut out = [0.0f32; 32];
        dequantize_mxfp8_block(&values, 130, &mut out).unwrap();
        assert_eq!(out[0], 448.0 * 8.0);
        assert_eq!(out[31], -8.0);
        for &v in &out[1..31] {
            assert_eq!(v, 8.0);
        }
    }

    /// DType geometry for the new variant: 32 elements, 33 bytes
    /// (32 E4M3 values + 1 UE8M0 scale), 8 bits per weight.
    #[test]
    fn mxfp8_dtype_geometry() {
        assert_eq!(DType::MXFP8.block_size(), 32);
        assert_eq!(DType::MXFP8.block_bytes(), 33);
        assert_eq!(DType::MXFP8.bits_per_weight(), 8);
        assert_eq!(DType::MXFP8.size_for_elements(32), 33);
        assert!(DType::MXFP8.is_quantized());
        assert_eq!(DType::MXFP8.name(), "MXFP8");
    }

    /// The shared UE8M0 factor the engram row/2D decoders use must agree
    /// bit-for-bit with the block decoder on a unit-value block, and must
    /// refuse the NaN byte instead of decoding it.
    #[test]
    fn ue8m0_scale_factor_matches_block_decoder() {
        for e in [0u8, 1, 126, 127, 128, 130, 200, 254] {
            let values = [0x38u8; 32]; // 1.0
            let mut out = [0.0f32; 32];
            dequantize_mxfp8_block(&values, e, &mut out).unwrap();
            let factor = super::ue8m0_scale(e).unwrap();
            for &v in &out {
                assert_eq!(v.to_bits(), factor.to_bits(), "e={e}");
            }
        }
        assert!(super::ue8m0_scale(0xFF).is_none());
    }
}
