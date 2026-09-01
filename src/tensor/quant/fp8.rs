//! OCP FP8 scalar codecs (E4M3FN and E5M2).
//!
//! Two unrelated subsystems decode the same byte patterns and must agree
//! bit-for-bit:
//!
//! - [`crate::model::kv_quantized`], which stores KV-cache entries as FP8
//!   instead of F32, and
//! - [`crate::safetensors::fp8`], which dequantizes the block-scaled
//!   `F8_E4M3` weights shipped by DeepSeek-V3/V3.1/V3.2, Kimi-K2.x and
//!   GLM-5.2-FP8.
//!
//! Keeping one copy is the whole point: the E4M3FN subnormal
//! reconstruction below is subtle enough that a second, independently
//! maintained decoder would be a silent-divergence hazard. These
//! functions were previously private to `model::kv_quantized`; they moved
//! here unchanged (only `fn` -> `pub(crate) fn`, plus `const` on the
//! E4M3 decoder so it can seed [`FP8_E4M3_LUT`]).

/// Decode table for every OCP E4M3FN byte pattern.
///
/// The weight-loading path decodes hundreds of gigabytes of FP8 bytes
/// (~700 GB for a DeepSeek-V3 checkpoint), so the hot loop takes one
/// indexed load per byte rather than re-running the ~10 integer ops in
/// [`dequantize_fp8_e4m3`]. `lut_matches_scalar_decoder` pins the two
/// together for all 256 inputs, so the table can never drift from the
/// scalar decoder the KV cache uses.
pub(crate) const FP8_E4M3_LUT: [f32; 256] = build_e4m3_lut();

const fn build_e4m3_lut() -> [f32; 256] {
    let mut table = [0f32; 256];
    let mut i = 0usize;
    while i < 256 {
        table[i] = dequantize_fp8_e4m3(i as u8);
        i += 1;
    }
    table
}

/// Convert f32 to FP8 E4M3 (1 sign + 4 exp + 3 mantissa, bias 7)
/// Largest finite E4M3FN magnitude (448.0). `0x7F` is NaN -- E4M3FN has no
/// infinity -- so nothing finite may encode above this.
const E4M3_MAX_FINITE: u8 = 0x7E;

/// Largest finite E5M2 magnitude (57344.0). `0x7C` is +Inf and
/// `0x7D`..=`0x7F` are NaN. E5M2 *does* have an infinity, but this codec
/// backs KV-cache quantization, where an Inf annihilates the softmax row
/// just as thoroughly as a NaN -- so an overflowing finite input saturates
/// here rather than being promoted to Inf.
const E5M2_MAX_FINITE: u8 = 0x7B;

pub(crate) fn quantize_fp8_e4m3(value: f32) -> u8 {
    if value.is_nan() {
        return 0xFF;
    }
    if value.is_infinite() {
        // E4M3FN has no infinity, and 0x7F/0xFF are NaN -- returning those
        // turned a non-NaN input into NaN while a merely huge finite input
        // saturated. Saturate both, so this function never manufactures a
        // NaN from something that was not already one.
        return (u8::from(value < 0.0) << 7) | E4M3_MAX_FINITE;
    }
    if value == 0.0 {
        return 0x00;
    }

    let bits = value.to_bits();
    let sign = ((bits >> 31) & 1) as u8;
    let exponent = ((bits >> 23) & 0xFF) as i32 - 127;
    let mut mantissa = bits & 0x7F_FFFF;
    if exponent != -127 {
        mantissa |= 0x800_000;
    }

    let e4m3_exp = exponent + 7;

    if e4m3_exp > 15 {
        return (sign << 7) | 0x7E;
    }
    if (e4m3_exp > -3) && (e4m3_exp <= 0) {
        let shift_bits = (3 + e4m3_exp) as u32;
        let mask = 0x7u32 >> (0i32.saturating_sub(e4m3_exp) as u32);
        let e4m3_mantissa = ((mantissa >> (24 - shift_bits)) & mask) as u8;
        return (sign << 7) | e4m3_mantissa;
    }
    if e4m3_exp <= -3 {
        return sign << 7;
    }

    let e4m3_mantissa = ((mantissa >> 20) & 0x7) as u8;
    // `e4m3_exp > 15` above catches overflow only one binade too late: at
    // e4m3_exp == 15 (values in [256, 512)) a mantissa of 0x7 lands on
    // 0b0_1111_111 == 0x7F, which is NaN in E4M3FN, not a number. That put
    // a NaN island inside the saturation region -- 479.9 clamped to 448 and
    // 512 clamped to 448, but everything in [480, 512) became NaN. Clamp to
    // the largest finite magnitude instead; overflow saturates, as it does
    // on either side of that window.
    let magnitude = (((e4m3_exp as u8) << 3) | e4m3_mantissa).min(E4M3_MAX_FINITE);
    (sign << 7) | magnitude
}

/// Convert FP8 E4M3 back to f32
///
/// `const` so [`FP8_E4M3_LUT`] can be built from it at compile time; the
/// body is pure integer bit manipulation terminating in `f32::from_bits`,
/// with no floating-point arithmetic.
pub(crate) const fn dequantize_fp8_e4m3(value: u8) -> f32 {
    let bits = value;
    // Zero: S.0000.000
    if (bits & 0x7F) == 0 {
        return 0.0;
    }
    // NaN: S.1111.111
    if (bits & 0x7F) == 0x7F {
        return f32::NAN;
    }

    let sign = (bits >> 7) & 1;
    let e4m3_exp = (bits >> 3) & 0xF;
    let e4m3_mantissa = bits & 0x7;
    let exponent = (e4m3_exp as i32) - 7;
    let float_exp = (exponent + 127) as u32;

    let result = if e4m3_exp > 0 {
        (sign as u32) << 31 | float_exp << 23 | (e4m3_mantissa as u32) << 20
    } else {
        match e4m3_mantissa {
            m if m >= 4 => (sign as u32) << 31 | float_exp << 23 | ((m & 3) as u32) << 21,
            m if m > 1 => (sign as u32) << 31 | (float_exp - 1) << 23 | ((m & 1) as u32) << 22,
            1 => (sign as u32) << 31 | (float_exp - 2) << 23,
            _ => return f32::NAN,
        }
    };

    f32::from_bits(result)
}

/// Convert f32 to FP8 E5M2 (1 sign + 5 exp + 2 mantissa, bias 15)
pub(crate) fn quantize_fp8_e5m2(value: f32) -> u8 {
    if value.is_nan() {
        return 0xFF;
    }
    if value.is_infinite() {
        return (u8::from(value < 0.0) << 7) | E5M2_MAX_FINITE;
    }
    if value == 0.0 {
        return 0x00;
    }

    let bits = value.to_bits();
    let sign = ((bits >> 31) & 1) as u8;
    let exponent = ((bits >> 23) & 0xFF) as i32 - 127;
    let mut mantissa = bits & 0x7F_FFFF;
    if exponent != -127 {
        mantissa |= 0x800_000;
    }

    let e5m2_exp = exponent + 15;

    if e5m2_exp > 31 {
        return (sign << 7) | E5M2_MAX_FINITE;
    }
    if (-1..=0).contains(&e5m2_exp) {
        let shift_bits = (2 + e5m2_exp) as u32;
        let mask = 0x3u32 >> (0i32.saturating_sub(e5m2_exp) as u32);
        let e5m2_mantissa = ((mantissa >> (24 - shift_bits)) & mask) as u8;
        return (sign << 7) | e5m2_mantissa;
    }
    if e5m2_exp < -1 {
        return sign << 7;
    }

    let e5m2_mantissa = ((mantissa >> 21) & 0x3) as u8;
    // Same off-by-one-binade as E4M3 above: `e5m2_exp > 31` misses
    // e5m2_exp == 31, where `(31 << 2) | m` is 0x7C for m == 0 but
    // 0x7D..0x7F -- all NaN in E5M2 -- for m == 1..3. Unlike E4M3FN, E5M2
    // does have an infinity, so overflow saturates there.
    let magnitude = (((e5m2_exp as u8) << 2) | e5m2_mantissa).min(E5M2_MAX_FINITE);
    (sign << 7) | magnitude
}

/// Convert FP8 E5M2 back to f32
pub(crate) fn dequantize_fp8_e5m2(value: u8) -> f32 {
    let bits = value;
    // Zero: S.00000.00
    if (bits & 0x7F) == 0 {
        return 0.0;
    }
    // Inf: S.11111.00
    if (bits & 0x7F) == 0x7C {
        return if (bits >> 7) != 0 {
            f32::NEG_INFINITY
        } else {
            f32::INFINITY
        };
    }
    // NaN: S.11111.{01,10,11}
    if (bits & 0x7F) >= 0x7D {
        return f32::NAN;
    }

    let sign = (bits >> 7) & 1;
    let e5m2_exp = (bits >> 2) & 0x1F;
    let e5m2_mantissa = bits & 0x3;
    let exponent = (e5m2_exp as i32) - 15;
    let float_exp = (exponent + 127) as u32;

    let result = if e5m2_exp > 0 {
        (sign as u32) << 31 | float_exp << 23 | (e5m2_mantissa as u32) << 21
    } else {
        match e5m2_mantissa {
            m if m >= 2 => (sign as u32) << 31 | float_exp << 23 | ((m & 1) as u32) << 22,
            1 => (sign as u32) << 31 | (float_exp - 1) << 23,
            _ => return f32::NAN,
        }
    };

    f32::from_bits(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Moved verbatim from `model::kv_quantized` along with the codec.
    #[test]
    fn test_fp8_e4m3_roundtrip() {
        let values = [
            0.0f32,
            1.0,
            -1.0,
            0.5,
            0.0136719,
            448.0,
            2f32.powi(-6),
            2f32.powi(-9),
        ];
        for &val in &values {
            let q = quantize_fp8_e4m3(val);
            let d = dequantize_fp8_e4m3(q);
            if val == 0.0 {
                assert_eq!(d, 0.0, "zero roundtrip");
            } else if val.abs() < 1e-5 {
                assert!(d.abs() < 0.01, "small value {val} -> {d}");
            } else {
                let rel_err = (val - d).abs() / val.abs();
                assert!(rel_err < 0.05, "val={val}, d={d}, rel_err={rel_err}");
            }
        }
    }

    /// Moved verbatim from `model::kv_quantized` along with the codec.
    #[test]
    fn test_fp8_e5m2_roundtrip() {
        let values = [0.0f32, 1.0, -1.0, 0.5, 57344.0, 2f32.powi(-14), 1.52588e-5];
        for &val in &values {
            let q = quantize_fp8_e5m2(val);
            let d = dequantize_fp8_e5m2(q);
            if val == 0.0 {
                assert_eq!(d, 0.0, "zero roundtrip");
            } else if val.abs() < 1e-5 {
                assert!(d.abs() < 0.01, "small value {val} -> {d}");
            } else {
                let rel_err = (val - d).abs() / val.abs();
                assert!(rel_err < 0.1, "val={val}, d={d}, rel_err={rel_err}");
            }
        }
    }

    /// Known-answer vectors for every OCP E4M3FN input class. These are
    /// the byte patterns the block-scale dequant path multiplies, so they
    /// are pinned exactly rather than to a tolerance.
    #[test]
    fn e4m3_known_vectors() {
        assert_eq!(dequantize_fp8_e4m3(0x00), 0.0);
        // 0x80 is E4M3FN negative zero. This decoder deliberately
        // collapses it to +0.0 (the zero test masks the sign bit off
        // before anything else), which is what both consumers want: a
        // zero weight times any scale is a zero weight, and -0.0 would
        // otherwise leak a sign into downstream reductions. Pinned by
        // bits so a future "preserve the sign" change is a test failure,
        // not a silent behavior swap.
        assert_eq!(dequantize_fp8_e4m3(0x80).to_bits(), 0.0f32.to_bits());
        assert_eq!(dequantize_fp8_e4m3(0x38), 1.0);
        assert_eq!(dequantize_fp8_e4m3(0xB8), -1.0);
        assert_eq!(dequantize_fp8_e4m3(0x3C), 1.5);
        assert_eq!(dequantize_fp8_e4m3(0x30), 0.5);
        assert_eq!(dequantize_fp8_e4m3(0x34), 0.75);
        // 0x7E is the largest finite E4M3FN value: (1 + 6/8) * 2^8 = 448.
        // Every 128x128 tile of a real DeepSeek-V3 weight saturates here,
        // which is what makes `weight_scale_inv` == amax/448.
        assert_eq!(dequantize_fp8_e4m3(0x7E), 448.0);
        assert_eq!(dequantize_fp8_e4m3(0xFE), -448.0);
        // Subnormals: m * 2^-9 for m = 1..7.
        for m in 1u8..=7 {
            assert_eq!(
                dequantize_fp8_e4m3(m),
                (m as f32) * 2f32.powi(-9),
                "subnormal mantissa {m}"
            );
        }
        // Smallest normal: 2^-6.
        assert_eq!(dequantize_fp8_e4m3(0x08), 2f32.powi(-6));
        // E4M3FN has no infinities; 0x7F/0xFF are the only NaNs.
        assert!(dequantize_fp8_e4m3(0x7F).is_nan());
        assert!(dequantize_fp8_e4m3(0xFF).is_nan());
    }

    /// The LUT is a compile-time projection of the scalar decoder; if
    /// const-eval ever diverged (or the table were hand-edited) the two
    /// consumers named in this module's doc comment would silently
    /// disagree.
    #[test]
    fn lut_matches_scalar_decoder() {
        for (i, &table) in FP8_E4M3_LUT.iter().enumerate() {
            let scalar = dequantize_fp8_e4m3(i as u8);
            if scalar.is_nan() {
                assert!(table.is_nan(), "byte {i:#04x}: LUT {table} != NaN");
            } else {
                assert_eq!(
                    table.to_bits(),
                    scalar.to_bits(),
                    "byte {i:#04x}: LUT {table} != scalar {scalar}"
                );
            }
        }
    }

    /// No finite input may encode to a NaN code point. This is swept, not
    /// spot-checked, because the bug it guards was invisible to spot checks:
    /// 479.9 clamped to 448 and 512 clamped to 448, but everything in
    /// [480, 512) encoded to 0x7F -- a NaN island strictly inside the
    /// saturation region, reachable only from one binade.
    #[test]
    fn no_finite_input_encodes_to_nan_e4m3() {
        // Every f32 whose exponent can reach the top E4M3 binades, swept
        // finely enough to hit every representable mantissa pattern.
        let mut offenders = vec![];
        for i in 0..200_000u32 {
            let v = 200.0 + (i as f32) * 0.01; // covers [200, 2200)
            for signed in [v, -v] {
                let enc = quantize_fp8_e4m3(signed);
                if dequantize_fp8_e4m3(enc).is_nan() {
                    offenders.push(signed);
                }
            }
        }
        assert!(
            offenders.is_empty(),
            "finite inputs encoded to NaN (first 5): {:?}",
            &offenders[..offenders.len().min(5)]
        );
    }

    /// The same sweep for E5M2. E5M2 does have an infinity, but this codec
    /// saturates to max-finite rather than promoting to Inf, so a finite
    /// input must come back finite.
    #[test]
    fn no_finite_input_encodes_to_nan_e5m2() {
        let mut offenders = vec![];
        for i in 0..200_000u32 {
            let v = 40_000.0 + (i as f32) * 2.0; // covers [40k, 440k)
            for signed in [v, -v] {
                let enc = quantize_fp8_e5m2(signed);
                if !dequantize_fp8_e5m2(enc).is_finite() {
                    offenders.push(signed);
                }
            }
        }
        assert!(
            offenders.is_empty(),
            "finite inputs encoded to NaN/Inf (first 5): {:?}",
            &offenders[..offenders.len().min(5)]
        );
    }

    /// Saturation must be monotone across the boundary: everything at or
    /// above the largest finite value clamps to it, with no island.
    #[test]
    fn e4m3_saturates_monotonically_past_max_finite() {
        for v in [448.0f32, 449.0, 479.9, 480.0, 500.0, 511.9, 512.0, 1e9] {
            let got = dequantize_fp8_e4m3(quantize_fp8_e4m3(v));
            assert_eq!(got, 448.0, "{v} must saturate to 448, got {got}");
        }
        assert!(dequantize_fp8_e4m3(quantize_fp8_e4m3(f32::NAN)).is_nan());

        // Infinity took a separate early return that produced 0x7F/0xFF --
        // both NaN -- so a non-NaN input became NaN while a merely huge
        // finite one saturated. It saturates now too.
        assert_eq!(dequantize_fp8_e4m3(quantize_fp8_e4m3(f32::INFINITY)), 448.0);
        assert_eq!(
            dequantize_fp8_e4m3(quantize_fp8_e4m3(f32::NEG_INFINITY)),
            -448.0
        );
    }
}
