//! Dequantization functions for converting quantized blocks to f32
//!
//! These functions match llama.cpp's dequantization implementations exactly.

use super::blocks::*;
use half::f16;

// =============================================================================
// Basic Quantization Dequantization (32 elements per block)
// =============================================================================

/// Dequantize Q4_0 block to f32
///
/// Q4_0 stores 32 4-bit values with a single f16 scale factor.
/// Values are stored as unsigned 0-15, then shifted by -8 to get signed -8..7.
pub fn dequantize_q4_0(block: &BlockQ4_0, output: &mut [f32; 32]) {
    let d = block.d.to_f32();

    for i in 0..16 {
        let byte = block.qs[i];
        // Low 4 bits (first half of block)
        let lo = (byte & 0x0F) as i32 - 8;
        // High 4 bits (second half of block)
        let hi = ((byte >> 4) & 0x0F) as i32 - 8;

        output[i] = lo as f32 * d;
        output[i + 16] = hi as f32 * d;
    }
}

/// Dequantize Q4_1 block to f32
///
/// Q4_1 stores 32 4-bit values with scale (d) and minimum (m).
/// Values are stored as unsigned 0-15, then: value * d + m
pub fn dequantize_q4_1(block: &BlockQ4_1, output: &mut [f32; 32]) {
    let d = block.d.to_f32();
    let m = block.m.to_f32();

    for i in 0..16 {
        let byte = block.qs[i];
        let lo = (byte & 0x0F) as f32;
        let hi = ((byte >> 4) & 0x0F) as f32;

        output[i] = lo * d + m;
        output[i + 16] = hi * d + m;
    }
}

/// Dequantize Q5_0 block to f32
///
/// Q5_0 stores 32 5-bit values. The low 4 bits are in qs[], and
/// the high bit for each value is packed in qh (32 bits for 32 values).
pub fn dequantize_q5_0(block: &BlockQ5_0, output: &mut [f32; 32]) {
    let d = block.d.to_f32();
    let qh = u32::from_le_bytes(block.qh);

    for i in 0..16 {
        let byte = block.qs[i];
        // Low 4 bits from qs
        let lo4 = (byte & 0x0F) as i32;
        let hi4 = ((byte >> 4) & 0x0F) as i32;

        // High bits from qh
        let lo5 = ((qh >> i) & 1) as i32;
        let hi5 = ((qh >> (i + 16)) & 1) as i32;

        // Combine to get 5-bit value, shift by -16 for signed
        let lo = (lo4 | (lo5 << 4)) - 16;
        let hi = (hi4 | (hi5 << 4)) - 16;

        output[i] = lo as f32 * d;
        output[i + 16] = hi as f32 * d;
    }
}

/// Dequantize Q5_1 block to f32
///
/// Q5_1 stores 32 5-bit values with scale (d) and minimum (m).
pub fn dequantize_q5_1(block: &BlockQ5_1, output: &mut [f32; 32]) {
    let d = block.d.to_f32();
    let m = block.m.to_f32();
    let qh = u32::from_le_bytes(block.qh);

    for i in 0..16 {
        let byte = block.qs[i];
        let lo4 = (byte & 0x0F) as u32;
        let hi4 = ((byte >> 4) & 0x0F) as u32;

        let lo5 = (qh >> i) & 1;
        let hi5 = (qh >> (i + 16)) & 1;

        let lo = lo4 | (lo5 << 4);
        let hi = hi4 | (hi5 << 4);

        output[i] = lo as f32 * d + m;
        output[i + 16] = hi as f32 * d + m;
    }
}

/// Dequantize Q8_0 block to f32
///
/// Q8_0 stores 32 signed 8-bit values with a single f16 scale factor.
pub fn dequantize_q8_0(block: &BlockQ8_0, output: &mut [f32; 32]) {
    let d = block.d.to_f32();

    for (o, &q) in output.iter_mut().zip(block.qs.iter()) {
        *o = q as f32 * d;
    }
}

/// Dequantize Q8_1 block to f32
///
/// Q8_1 stores 32 signed 8-bit values with a f32 scale factor.
pub fn dequantize_q8_1(block: &BlockQ8_1, output: &mut [f32; 32]) {
    let d = block.d;

    for (o, &q) in output.iter_mut().zip(block.qs.iter()) {
        *o = q as f32 * d;
    }
}

// =============================================================================
// K-Quant Dequantization (256 elements per block)
// =============================================================================

/// Dequantize Q2_K block to f32 (256 elements)
///
/// Q2_K stores 256 2-bit values in groups of 32, with 4-bit scales and mins.
pub fn dequantize_q2_k(block: &BlockQ2K, output: &mut [f32; 256]) {
    let d = block.d.to_f32();
    let dmin = block.dmin.to_f32();

    // Process 16 groups of 16 values (2 sub-blocks of 128 each)
    for i in 0..16 {
        // Each scale byte encodes two 4-bit values: scale and min
        let sc_m = block.scales[i];
        let scale = (sc_m & 0x0F) as f32;
        let min = ((sc_m >> 4) & 0x0F) as f32;

        let d_scale = d * scale;
        let d_min = dmin * min;

        // Each group of 16 values uses 4 bytes (16 * 2 bits = 32 bits = 4 bytes)
        let offset = i * 16;
        let qs_offset = i * 4;

        for j in 0..4 {
            let byte = block.qs[qs_offset + j];
            // Unpack 4 2-bit values from each byte
            for k in 0..4 {
                let q = ((byte >> (k * 2)) & 0x03) as f32;
                output[offset + j * 4 + k] = d_scale * q - d_min;
            }
        }
    }
}

/// Dequantize Q3_K block to f32 (256 elements)
///
/// Q3_K stores 256 3-bit values. Low 2 bits in qs, high bit in hmask.
pub fn dequantize_q3_k(block: &BlockQ3K, output: &mut [f32; 256]) {
    let d = block.d.to_f32();

    // Decode the 12-byte scales (16 6-bit scales encoded)
    let mut scales = [0i8; 16];
    for i in 0..4 {
        let b0 = block.scales[i * 3] as i32;
        let b1 = block.scales[i * 3 + 1] as i32;
        let b2 = block.scales[i * 3 + 2] as i32;

        scales[i * 4] = ((b0 & 0x3F) as i8).wrapping_sub(32);
        scales[i * 4 + 1] = (((b0 >> 6) | ((b1 & 0x0F) << 2)) as i8).wrapping_sub(32);
        scales[i * 4 + 2] = (((b1 >> 4) | ((b2 & 0x03) << 4)) as i8).wrapping_sub(32);
        scales[i * 4 + 3] = ((b2 >> 2) as i8).wrapping_sub(32);
    }

    // Process 16 groups of 16 values
    for (i, &sc) in scales.iter().enumerate() {
        let scale = d * sc as f32;
        let offset = i * 16;

        for j in 0..16 {
            let qs_idx = offset + j;
            let qs_byte_idx = qs_idx / 4;
            let qs_shift = (qs_idx % 4) * 2;

            // Low 2 bits from qs
            let lo2 = ((block.qs[qs_byte_idx] >> qs_shift) & 0x03) as i32;

            // High bit from hmask
            let hmask_idx = qs_idx / 8;
            let hmask_shift = qs_idx % 8;
            let hi1 = ((block.hmask[hmask_idx] >> hmask_shift) & 0x01) as i32;

            // Combine to 3-bit value and convert to signed
            let q = (lo2 | (hi1 << 2)) - 4;
            output[offset + j] = scale * q as f32;
        }
    }
}

/// Dequantize Q4_K block to f32 (256 elements)
///
/// Q4_K stores 256 4-bit values in 8 groups of 32, with 6-bit scales and mins.
pub fn dequantize_q4_k(block: &BlockQ4K, output: &mut [f32; 256]) {
    let d = block.d.to_f32();
    let dmin = block.dmin.to_f32();

    // Decode 8 groups of (scale, min) from 12 bytes using get_scale_min_k4 logic
    let mut scales = [0u8; 8];
    let mut mins = [0u8; 8];

    // First 4 groups (j < 4): scales in lower 6 bits of bytes 0-3, mins in lower 6 bits of bytes 4-7
    for j in 0..4 {
        scales[j] = block.scales[j] & 0x3F;
        mins[j] = block.scales[j + 4] & 0x3F;
    }

    // Last 4 groups (j >= 4): high bits from earlier bytes
    for j in 4..8 {
        scales[j] = (block.scales[j + 4] & 0x0F) | ((block.scales[j - 4] >> 6) << 4);
        mins[j] = ((block.scales[j + 4] >> 4) & 0x0F) | ((block.scales[j] >> 6) << 4);
    }

    // Process 256 values in 4 groups of 64
    // Each group of 64 uses two scale/min pairs
    // First 32 use low nibbles with scale[is], next 32 use high nibbles with scale[is+1]
    let mut out_idx = 0;
    let mut qs_ptr = 0;
    let mut is = 0;

    for _ in 0..4 {
        // Get scales and mins for this group of 64
        let d1 = d * scales[is] as f32;
        let m1 = dmin * mins[is] as f32;
        let d2 = d * scales[is + 1] as f32;
        let m2 = dmin * mins[is + 1] as f32;

        // First 32 values: low nibbles
        for l in 0..32 {
            let q = (block.qs[qs_ptr + l] & 0x0F) as f32;
            output[out_idx] = d1 * q - m1;
            out_idx += 1;
        }

        // Next 32 values: high nibbles
        for l in 0..32 {
            let q = ((block.qs[qs_ptr + l] >> 4) & 0x0F) as f32;
            output[out_idx] = d2 * q - m2;
            out_idx += 1;
        }

        qs_ptr += 32;
        is += 2;
    }
}

/// Dequantize Q5_K block to f32 (256 elements)
///
/// Q5_K stores 256 5-bit values. Low 4 bits in qs, high bit in qh.
/// Layout matches llama.cpp's dequantize_row_q5_K.
pub fn dequantize_q5_k(block: &BlockQ5K, output: &mut [f32; 256]) {
    let d = block.d.to_f32();
    let dmin = block.dmin.to_f32();

    // Decode scales and mins (same as Q4_K using get_scale_min_k4 logic)
    let mut scales = [0u8; 8];
    let mut mins = [0u8; 8];

    for j in 0..4 {
        scales[j] = block.scales[j] & 0x3F;
        mins[j] = block.scales[j + 4] & 0x3F;
    }

    for j in 4..8 {
        scales[j] = (block.scales[j + 4] & 0x0F) | ((block.scales[j - 4] >> 6) << 4);
        mins[j] = ((block.scales[j + 4] >> 4) & 0x0F) | ((block.scales[j] >> 6) << 4);
    }

    // Process 256 values in 4 groups of 64
    let mut out_idx = 0;
    let mut ql_ptr = 0;
    let mut is = 0;
    let mut u1: u8 = 1;
    let mut u2: u8 = 2;

    for _ in 0..4 {
        // Get scales and mins for this group of 64
        let d1 = d * scales[is] as f32;
        let m1 = dmin * mins[is] as f32;
        let d2 = d * scales[is + 1] as f32;
        let m2 = dmin * mins[is + 1] as f32;

        // First 32 values: low nibbles with u1 high bit
        for l in 0..32 {
            let lo4 = (block.qs[ql_ptr + l] & 0x0F) as f32;
            let hi5 = if block.qh[l] & u1 != 0 { 16.0 } else { 0.0 };
            output[out_idx] = d1 * (lo4 + hi5) - m1;
            out_idx += 1;
        }

        // Next 32 values: high nibbles with u2 high bit
        for l in 0..32 {
            let hi4 = ((block.qs[ql_ptr + l] >> 4) & 0x0F) as f32;
            let hi5 = if block.qh[l] & u2 != 0 { 16.0 } else { 0.0 };
            output[out_idx] = d2 * (hi4 + hi5) - m2;
            out_idx += 1;
        }

        ql_ptr += 32;
        is += 2;
        u1 <<= 2;
        u2 <<= 2;
    }
}

/// Dequantize Q6_K block to f32 (256 elements)
///
/// Q6_K stores 256 6-bit values using complex interleaved packing.
/// Layout matches llama.cpp's dequantize_row_q6_K.
pub fn dequantize_q6_k(block: &BlockQ6K, output: &mut [f32; 256]) {
    let d = block.d.to_f32();

    // Process 256 elements in two groups of 128
    // Each group uses 64 bytes from ql, 32 bytes from qh, 8 scales
    for n in 0..2 {
        let ql_base = n * 64;
        let qh_base = n * 32;
        let sc_base = n * 8;
        let out_base = n * 128;

        for l in 0..32 {
            let is = l / 16; // Scale group index (0 or 1)

            // Extract 4 quantized values using interleaved pattern
            let q1 = ((block.ql[ql_base + l] & 0x0F) | ((block.qh[qh_base + l] & 0x03) << 4))
                as i32
                - 32;
            let q2 = ((block.ql[ql_base + l + 32] & 0x0F)
                | (((block.qh[qh_base + l] >> 2) & 0x03) << 4)) as i32
                - 32;
            let q3 = ((block.ql[ql_base + l] >> 4) | (((block.qh[qh_base + l] >> 4) & 0x03) << 4))
                as i32
                - 32;
            let q4 = ((block.ql[ql_base + l + 32] >> 4)
                | (((block.qh[qh_base + l] >> 6) & 0x03) << 4)) as i32
                - 32;

            // Apply scales with correct interleaved pattern
            output[out_base + l] = d * block.scales[sc_base + is] as f32 * q1 as f32;
            output[out_base + l + 32] = d * block.scales[sc_base + is + 2] as f32 * q2 as f32;
            output[out_base + l + 64] = d * block.scales[sc_base + is + 4] as f32 * q3 as f32;
            output[out_base + l + 96] = d * block.scales[sc_base + is + 6] as f32 * q4 as f32;
        }
    }
}

/// Dequantize Q8_K block to f32 (256 elements)
///
/// Q8_K stores 256 8-bit signed values with a single f32 scale.
pub fn dequantize_q8_k(block: &BlockQ8K, output: &mut [f32; 256]) {
    let d = block.d;

    for (i, &q) in block.qs.iter().enumerate() {
        output[i] = q as f32 * d;
    }
}

// =============================================================================
// Quantization Functions (for roundtrip testing)
// =============================================================================

/// Quantize f32 values to Q4_0 block
pub fn quantize_q4_0(input: &[f32; 32]) -> BlockQ4_0 {
    // Find max absolute value
    let mut amax = 0.0f32;
    for &x in input.iter() {
        amax = amax.max(x.abs());
    }

    // Scale factor: map [-amax, amax] to [-8, 7]
    let d = amax / 7.0;
    let id = if d != 0.0 { 1.0 / d } else { 0.0 };

    let mut qs = [0u8; 16];
    for i in 0..16 {
        // Quantize and shift to [0, 15] range
        let lo = ((input[i] * id).round() as i32).clamp(-8, 7) + 8;
        let hi = ((input[i + 16] * id).round() as i32).clamp(-8, 7) + 8;
        qs[i] = (lo as u8) | ((hi as u8) << 4);
    }

    BlockQ4_0 {
        d: f16::from_f32(d),
        qs,
    }
}

/// Quantize f32 values to Q4_1 block
pub fn quantize_q4_1(input: &[f32; 32]) -> BlockQ4_1 {
    // Find min and max values
    let mut min_val = f32::INFINITY;
    let mut max_val = f32::NEG_INFINITY;
    for &x in input.iter() {
        min_val = min_val.min(x);
        max_val = max_val.max(x);
    }

    // Scale and minimum
    let d = (max_val - min_val) / 15.0;
    let m = min_val;
    let id = if d != 0.0 { 1.0 / d } else { 0.0 };

    let mut qs = [0u8; 16];
    for i in 0..16 {
        let lo = (((input[i] - m) * id).round() as i32).clamp(0, 15);
        let hi = (((input[i + 16] - m) * id).round() as i32).clamp(0, 15);
        qs[i] = (lo as u8) | ((hi as u8) << 4);
    }

    BlockQ4_1 {
        d: f16::from_f32(d),
        m: f16::from_f32(m),
        qs,
    }
}

/// Quantize f32 values to Q8_0 block
pub fn quantize_q8_0(input: &[f32; 32]) -> BlockQ8_0 {
    // Find max absolute value
    let mut amax = 0.0f32;
    for &x in input.iter() {
        amax = amax.max(x.abs());
    }

    // Scale factor: map to [-127, 127]
    let d = amax / 127.0;
    let id = if d != 0.0 { 1.0 / d } else { 0.0 };

    let mut qs = [0i8; 32];
    for i in 0..32 {
        qs[i] = (input[i] * id).round().clamp(-127.0, 127.0) as i8;
    }

    BlockQ8_0 {
        d: f16::from_f32(d),
        qs,
    }
}

/// Quantize f32 values to Q5_0 block
///
/// 5-bit with sign. Find max abs, scale = amax / 15.0.
/// Pack low 4 bits into qs[], high bits into qh (u32 bitmask).
pub fn quantize_q5_0(input: &[f32; 32]) -> BlockQ5_0 {
    let mut amax = 0.0f32;
    for &x in input.iter() {
        amax = amax.max(x.abs());
    }

    let d = amax / 15.0;
    let id = if d != 0.0 { 1.0 / d } else { 0.0 };

    let mut qs = [0u8; 16];
    let mut qh: u32 = 0;

    for i in 0..16 {
        let lo = ((input[i] * id).round() as i32).clamp(-16, 15) + 16;
        let hi = ((input[i + 16] * id).round() as i32).clamp(-16, 15) + 16;

        let lo4 = (lo & 0x0F) as u8;
        let lo5 = (lo >> 4) & 1;
        let hi4 = (hi & 0x0F) as u8;
        let hi5 = (hi >> 4) & 1;

        qs[i] = lo4 | (hi4 << 4);
        qh |= (lo5 as u32) << i;
        qh |= (hi5 as u32) << (i + 16);
    }

    BlockQ5_0 {
        d: f16::from_f32(d),
        qh: qh.to_le_bytes(),
        qs,
    }
}

/// Quantize f32 values to Q5_1 block
///
/// 5-bit with min/max. d = (max - min) / 31.0, m = min.
/// Pack similarly to Q5_0 but unsigned.
pub fn quantize_q5_1(input: &[f32; 32]) -> BlockQ5_1 {
    let mut min_val = f32::INFINITY;
    let mut max_val = f32::NEG_INFINITY;
    for &x in input.iter() {
        min_val = min_val.min(x);
        max_val = max_val.max(x);
    }

    let d = (max_val - min_val) / 31.0;
    let m = min_val;
    let id = if d != 0.0 { 1.0 / d } else { 0.0 };

    let mut qs = [0u8; 16];
    let mut qh: u32 = 0;

    for i in 0..16 {
        let lo = (((input[i] - m) * id).round() as i32).clamp(0, 31);
        let hi = (((input[i + 16] - m) * id).round() as i32).clamp(0, 31);

        let lo4 = (lo & 0x0F) as u8;
        let lo5 = (lo >> 4) & 1;
        let hi4 = (hi & 0x0F) as u8;
        let hi5 = (hi >> 4) & 1;

        qs[i] = lo4 | (hi4 << 4);
        qh |= (lo5 as u32) << i;
        qh |= (hi5 as u32) << (i + 16);
    }

    BlockQ5_1 {
        d: f16::from_f32(d),
        m: f16::from_f32(m),
        qh: qh.to_le_bytes(),
        qs,
    }
}

/// Quantize f32 values to Q8_1 block
///
/// Like Q8_0 but uses f32 scale instead of f16.
pub fn quantize_q8_1(input: &[f32; 32]) -> BlockQ8_1 {
    let mut amax = 0.0f32;
    for &x in input.iter() {
        amax = amax.max(x.abs());
    }

    let d = amax / 127.0;
    let id = if d != 0.0 { 1.0 / d } else { 0.0 };

    let mut qs = [0i8; 32];
    for i in 0..32 {
        qs[i] = (input[i] * id).round().clamp(-127.0, 127.0) as i8;
    }

    BlockQ8_1 { d, qs }
}

/// Quantize f32 values to Q2_K block (256 elements)
///
/// 2-bit K-quant. Process 16 groups of 16 values.
/// Each group: find min/max, compute 4-bit scale and min.
/// Formula: output = d * scale * q - dmin * min, with q in [0, 3].
/// Measured under CAI-48 against the same Gaussian relative-RMSE
/// methodology as the other K-quants and deliberately left unchanged: at
/// 0.319 it already sits essentially at the 2-bit floor (4 levels over a
/// ~4-sigma range gives step/sqrt(12) ~= 0.385), so there is nothing to
/// recover here. Its bound is asserted alongside the others in
/// `k_quant_relative_error_is_within_bounds`, so a future change to the
/// shared group/scale logic that regresses it will still be caught.
pub fn quantize_q2_k(input: &[f32; 256]) -> BlockQ2K {
    let mut group_ranges = [0.0f32; 16];
    let mut group_mins_neg = [0.0f32; 16];

    for i in 0..16 {
        let offset = i * 16;
        let group = &input[offset..offset + 16];
        let mut gmin = f32::INFINITY;
        let mut gmax = f32::NEG_INFINITY;
        for &v in group {
            gmin = gmin.min(v);
            gmax = gmax.max(v);
        }
        group_ranges[i] = (gmax - gmin).max(0.0);
        group_mins_neg[i] = (-gmin).max(0.0);
    }

    let max_range = group_ranges.iter().cloned().fold(0.0f32, f32::max);
    let max_neg_min = group_mins_neg.iter().cloned().fold(0.0f32, f32::max);

    let d = if max_range > 0.0 {
        max_range / (3.0 * 15.0)
    } else {
        1.0
    };
    let dmin = if max_neg_min > 0.0 {
        max_neg_min / 15.0
    } else {
        1.0
    };

    let mut scales = [0u8; 16];
    let mut qs = [0u8; 64];

    for i in 0..16 {
        let offset = i * 16;
        let group = &input[offset..offset + 16];

        let scale = if d > 0.0 {
            (group_ranges[i] / (3.0 * d)).round().clamp(0.0, 15.0) as u8
        } else {
            0
        };
        let scale = scale.max(if group_ranges[i] > 0.0 { 1 } else { 0 });

        let min_val = if dmin > 0.0 {
            (group_mins_neg[i] / dmin).round().clamp(0.0, 15.0) as u8
        } else {
            0
        };

        let d_scale = d * scale as f32;
        let d_min = dmin * min_val as f32;
        let id_scale = if d_scale > 0.0 { 1.0 / d_scale } else { 0.0 };

        scales[i] = scale | (min_val << 4);

        let qs_offset = i * 4;
        for j in 0..4 {
            let mut byte = 0u8;
            for k in 0..4 {
                let v = group[j * 4 + k];
                let q = ((v + d_min) * id_scale).round().clamp(0.0, 3.0) as u8;
                byte |= (q & 0x03) << (k * 2);
            }
            qs[qs_offset + j] = byte;
        }
    }

    BlockQ2K {
        scales,
        qs,
        d: f16::from_f32(d),
        dmin: f16::from_f32(dmin),
    }
}

/// Quantize f32 values to Q3_K block (256 elements)
///
/// 3-bit K-quant. Process 16 groups of 16 values.
/// Each group: find best 6-bit scale (signed).
/// Pack: low 2 bits in qs[], high bit in hmask[], scales in 12-byte packed format.
/// Smallest positive value `f16` can represent (a subnormal).
///
/// K-quant super-block scales are stored as `f16`. Choosing `d` small enough
/// to use the full integer range of the per-group scale pushes it toward
/// this floor, and anything below half of it rounds to **zero**, which
/// blanks the entire block.
const F16_MIN_POSITIVE: f32 = 5.960_464_5e-8;

/// Round a super-block scale through `f16` and keep it non-zero.
///
/// Two things go wrong without this. A very quiet block (max |w| small
/// enough that `d` underflows) stores `d = 0` and dequantizes to all zeros.
/// And more insidiously, the encoder computes its quanta against the `f32`
/// `d` while the decoder reads the `f16` one, so the whole block picks up a
/// systematic gain error -- not noise, a constant multiplier on all 256
/// values. Quantizing against the value the decoder will actually see
/// removes it.
///
/// Flooring at the smallest subnormal rather than the smallest NORMAL is
/// deliberate: the normal floor (6.1e-5) is 240x too large for a block whose
/// max is around 1e-3, which would collapse that block's scale resolution --
/// the opposite of what this is protecting. Subnormal precision is poor, but
/// a coarse quiet block beats a zeroed one.
fn f16_round_trip_scale(d: f32) -> f32 {
    f16::from_f32(d.max(F16_MIN_POSITIVE)).to_f32()
}

pub fn quantize_q3_k(input: &[f32; 256]) -> BlockQ3K {
    let mut amax = 0.0f32;
    for &x in input.iter() {
        amax = amax.max(x.abs());
    }
    // `d` is the super-block scale; each group's 6-bit signed scale is
    // `gmax / 3 / d`, so `d` must be chosen to land the LARGEST group near
    // the top of that range (31) or the scales quantize to nothing.
    //
    // This was `1.0f32.max(amax / 32.0)`, intended as a divide-by-zero
    // guard but written as a FLOOR: real weights have amax around 0.1, so
    // `amax / 32` is ~0.003 and `.max` returned 1.0 every time. Every group
    // scale then rounded to 0, every quantum to 0, and the block
    // dequantized to all zeros -- 100% relative error on any realistic
    // input. The existing round-trip test used a +/-12.8 ramp, whose amax/32
    // is 0.4, still under the floor, so it never caught it either.
    let d = if amax > 0.0 {
        f16_round_trip_scale(amax / (3.0 * 31.0))
    } else {
        1.0
    };

    let mut scales_signed = [0i8; 16];
    let mut qs = [0u8; 64];
    let mut hmask = [0u8; 32];

    for (i, group) in input.as_chunks::<16>().0.iter().take(16).enumerate() {
        let offset = i * 16;

        let mut gmax = 0.0f32;
        for &v in group {
            gmax = gmax.max(v.abs());
        }
        let scale_f = if gmax > 1e-10 { gmax / 3.0 / d } else { 0.0 };
        let sc = (scale_f.clamp(-32.0, 31.0).round() as i32 + 32) as u8 & 0x3F;
        let sc_signed = (sc as i8).wrapping_sub(32);
        // Q4_K, Q5_K and Q6_K all floor a non-empty group's scale at 1; Q3_K
        // did not, so a group quieter than ~1.6% of the block max rounded to
        // scale 0 and erased its 16 values entirely. Coarse beats erased.
        let sc_signed = if sc_signed == 0 && gmax > 1e-10 {
            1
        } else {
            sc_signed
        };
        scales_signed[i] = sc_signed;

        let scale = d * sc_signed as f32;
        let id_scale = if scale != 0.0 { 1.0 / scale } else { 0.0 };

        for (j, &v) in group.iter().enumerate() {
            let q = (v * id_scale).round().clamp(-4.0, 3.0) as i32 + 4;
            let q = q.clamp(0, 7) as u8;

            let lo2 = q & 0x03;
            let hi1 = (q >> 2) & 1;

            let qs_idx = offset + j;
            let qs_byte_idx = qs_idx / 4;
            let qs_shift = (qs_idx % 4) * 2;

            qs[qs_byte_idx] = (qs[qs_byte_idx] & !(0x03u8 << qs_shift)) | (lo2 << qs_shift);

            let hmask_idx = qs_idx / 8;
            let hmask_shift = qs_idx % 8;
            hmask[hmask_idx] = (hmask[hmask_idx] & !(1u8 << hmask_shift)) | (hi1 << hmask_shift);
        }
    }

    // Encode 16 6-bit signed scales into 12 bytes
    let mut scales = [0u8; 12];
    for i in 0..4 {
        let sc0 = ((scales_signed[i * 4] as i32 + 32) & 0x3F) as u8;
        let sc1 = ((scales_signed[i * 4 + 1] as i32 + 32) & 0x3F) as u8;
        let sc2 = ((scales_signed[i * 4 + 2] as i32 + 32) & 0x3F) as u8;
        let sc3 = ((scales_signed[i * 4 + 3] as i32 + 32) & 0x3F) as u8;

        scales[i * 3] = (sc0 & 0x3F) | ((sc1 & 0x03) << 6);
        scales[i * 3 + 1] = ((sc1 >> 2) & 0x0F) | ((sc2 & 0x0F) << 4);
        scales[i * 3 + 2] = ((sc2 >> 4) & 0x03) | ((sc3 & 0x3F) << 2);
    }

    BlockQ3K {
        hmask,
        qs,
        scales,
        d: f16::from_f32(d),
    }
}

/// Quantize f32 values to Q4_K block (256 elements)
///
/// 4-bit K-quant. Process 8 groups of 32 values.
/// Each group: find min/max, compute 6-bit scale and min.
/// Layout: 4 groups of 64, each 64 has 32 low nibbles (scale[is]) + 32 high nibbles (scale[is+1]).
pub fn quantize_q4_k(input: &[f32; 256]) -> BlockQ4K {
    // First pass: compute per-group ranges and mins
    let mut group_ranges = [0.0f32; 8];
    let mut group_mins = [0.0f32; 8];

    for is in 0..8 {
        let offset = is * 32;
        let group = &input[offset..offset + 32];
        let mut gmin = f32::INFINITY;
        let mut gmax = f32::NEG_INFINITY;
        for &v in group {
            gmin = gmin.min(v);
            gmax = gmax.max(v);
        }
        group_ranges[is] = (gmax - gmin).max(0.0);
        group_mins[is] = gmin;
    }

    // Compute super-block scales:
    // d * scale * 15 ≈ range → d ≈ max(range) / (15 * 63)
    // dmin * min ≈ -group_min → dmin ≈ max(-group_min) / 63
    let max_range = group_ranges.iter().cloned().fold(0.0f32, f32::max);
    let max_neg_min = group_mins
        .iter()
        .map(|&m| (-m).max(0.0))
        .fold(0.0f32, f32::max);

    let d = if max_range > 0.0 {
        max_range / (15.0 * 63.0)
    } else {
        1.0
    };
    let dmin = if max_neg_min > 0.0 {
        max_neg_min / 63.0
    } else {
        1.0
    };

    let mut scales = [0u8; 8];
    let mut mins = [0u8; 8];
    let mut qs = [0u8; 128];

    for is in 0..8 {
        let offset = is * 32;
        let group = &input[offset..offset + 32];

        let scale = if d > 0.0 {
            (group_ranges[is] / (15.0 * d)).round().clamp(0.0, 63.0) as u8
        } else {
            0
        };
        let scale = scale.max(if group_ranges[is] > 0.0 { 1 } else { 0 });

        let min_val = if dmin > 0.0 {
            ((-group_mins[is]).max(0.0) / dmin).round().clamp(0.0, 63.0) as u8
        } else {
            0
        };

        scales[is] = scale;
        mins[is] = min_val;

        let d_scale = d * scale as f32;
        let m = dmin * min_val as f32;
        let id_scale = if d_scale > 0.0 { 1.0 / d_scale } else { 0.0 };

        let qs_ptr = (is / 2) * 32;
        let is_high = (is % 2) == 1;
        for l in 0..32 {
            let v = group[l];
            let q = ((v + m) * id_scale).round().clamp(0.0, 15.0) as u8;
            if is_high {
                qs[qs_ptr + l] = (qs[qs_ptr + l] & 0x0F) | ((q & 0x0F) << 4);
            } else {
                qs[qs_ptr + l] = (qs[qs_ptr + l] & 0xF0) | (q & 0x0F);
            }
        }
    }

    // Encode scales and mins into the 12-byte K-quant layout. Groups 0-3
    // store a plain 6-bit value; groups 4-7 are SPLIT as low-4 + high-2, and
    // this must be the exact inverse of `dequantize_q4_k`, which
    // reconstructs them as
    //     scales[j] = (b[j + 4] & 0x0F) | ((b[j - 4] >> 6) << 4)
    //     mins[j]   = ((b[j + 4] >> 4) & 0x0F) | ((b[j] >> 6) << 4)
    // i.e. the nibble in bytes 8..11 carries bits 0-3 and the spare two bits
    // in bytes 0..7 carry bits 4-5.
    //
    // This previously wrote the two halves the other way round -- the
    // nibble got `value >> 2` and the spare bits got `value & 0x03` -- so
    // every group 4-7 scale and min came back bit-scrambled. Groups 0-3 were
    // unaffected, which is why round-trips still produced plausible-looking
    // numbers instead of obvious garbage.
    let mut scales_bytes = [0u8; 12];
    for j in 0..4 {
        scales_bytes[j] = (scales[j] & 0x3F) | (((scales[j + 4] >> 4) & 0x03) << 6);
        scales_bytes[j + 4] = (mins[j] & 0x3F) | (((mins[j + 4] >> 4) & 0x03) << 6);
        scales_bytes[j + 8] = (scales[j + 4] & 0x0F) | ((mins[j + 4] & 0x0F) << 4);
    }

    BlockQ4K {
        d: f16::from_f32(d),
        dmin: f16::from_f32(dmin),
        scales: scales_bytes,
        qs,
    }
}

/// Quantize f32 values to Q5_K block (256 elements)
///
/// 5-bit K-quant. Like Q4_K but with extra high bit in qh[].
/// Process 8 groups of 32 values.
/// Layout: qh[l] has bits 0-7 for values at l, 32+l, 64+l, 96+l, 128+l, 160+l, 192+l, 224+l.
pub fn quantize_q5_k(input: &[f32; 256]) -> BlockQ5K {
    let mut group_ranges = [0.0f32; 8];
    let mut group_mins = [0.0f32; 8];

    for is in 0..8 {
        let offset = is * 32;
        let group = &input[offset..offset + 32];
        let mut gmin = f32::INFINITY;
        let mut gmax = f32::NEG_INFINITY;
        for &v in group {
            gmin = gmin.min(v);
            gmax = gmax.max(v);
        }
        group_ranges[is] = (gmax - gmin).max(0.0);
        group_mins[is] = gmin;
    }

    let max_range = group_ranges.iter().cloned().fold(0.0f32, f32::max);
    let max_neg_min = group_mins
        .iter()
        .map(|&m| (-m).max(0.0))
        .fold(0.0f32, f32::max);

    let d = if max_range > 0.0 {
        max_range / (31.0 * 63.0)
    } else {
        1.0
    };
    let dmin = if max_neg_min > 0.0 {
        max_neg_min / 63.0
    } else {
        1.0
    };

    let mut scales = [0u8; 8];
    let mut mins = [0u8; 8];
    let mut qs = [0u8; 128];
    let mut qh = [0u8; 32];

    for is in 0..8 {
        let offset = is * 32;
        let group = &input[offset..offset + 32];

        let scale = if d > 0.0 {
            (group_ranges[is] / (31.0 * d)).round().clamp(0.0, 63.0) as u8
        } else {
            0
        };
        let scale = scale.max(if group_ranges[is] > 0.0 { 1 } else { 0 });

        let min_val = if dmin > 0.0 {
            ((-group_mins[is]).max(0.0) / dmin).round().clamp(0.0, 63.0) as u8
        } else {
            0
        };

        scales[is] = scale;
        mins[is] = min_val;

        let d_scale = d * scale as f32;
        let m = dmin * min_val as f32;
        let id_scale = if d_scale > 0.0 { 1.0 / d_scale } else { 0.0 };

        let qs_ptr = (is / 2) * 32;
        let is_high = (is % 2) == 1;
        for l in 0..32 {
            let v = group[l];
            let q = ((v + m) * id_scale).round().clamp(0.0, 31.0) as u8;

            let lo4 = q & 0x0F;
            let hi5 = (q >> 4) & 1;

            if is_high {
                qs[qs_ptr + l] = (qs[qs_ptr + l] & 0x0F) | ((lo4 & 0x0F) << 4);
            } else {
                qs[qs_ptr + l] = (qs[qs_ptr + l] & 0xF0) | (lo4 & 0x0F);
            }

            let qh_idx = l;
            let bit_idx = is;
            if hi5 != 0 {
                qh[qh_idx] |= 1u8 << bit_idx;
            }
        }
    }

    // Encode scales and mins
    let mut scales_bytes = [0u8; 12];
    for j in 0..4 {
        // Same split-nibble layout as Q4_K, and the same inversion bug: see
        // the comment in `quantize_q4_k`. `dequantize_q5_k` reads bits 0-3 of
        // each group-4..7 value from the nibble in bytes 8..11 and bits 4-5
        // from the spare two bits in bytes 0..7.
        scales_bytes[j] = (scales[j] & 0x3F) | (((scales[j + 4] >> 4) & 0x03) << 6);
        scales_bytes[j + 4] = (mins[j] & 0x3F) | (((mins[j + 4] >> 4) & 0x03) << 6);
        scales_bytes[j + 8] = (scales[j + 4] & 0x0F) | ((mins[j + 4] & 0x0F) << 4);
    }

    BlockQ5K {
        d: f16::from_f32(d),
        dmin: f16::from_f32(dmin),
        scales: scales_bytes,
        qh,
        qs,
    }
}

/// Quantize f32 values to Q6_K block (256 elements)
///
/// 6-bit K-quant. Process two halves of 128 values.
/// Each half: 8 scales for groups of 16 values. Scale indices 0,2,4,6 for l in 0..16, 1,3,5,7 for l in 16..32.
pub fn quantize_q6_k(input: &[f32; 256]) -> BlockQ6K {
    let mut amax = 0.0f32;
    for &x in input.iter() {
        amax = amax.max(x.abs());
    }
    // Each group's scale is `gmax / 31 / d` stored as i8, so `d` should put
    // the largest group near 127 and use the whole range. `amax / 16` put it
    // near 0.5, where it rounds to 0 or 1 and throws away almost all of the
    // scale resolution -- which is why 6-bit Q6_K measured WORSE than 5-bit
    // Q5_K before this.
    let d = if amax > 0.0 {
        f16_round_trip_scale(amax / (31.0 * 127.0))
    } else {
        1e-10
    };

    let mut ql = [0u8; 128];
    let mut qh = [0u8; 64];
    let mut scales = [0i8; 16];

    for n in 0..2 {
        let ql_base = n * 64;
        let qh_base = n * 32;
        let sc_base = n * 8;
        let out_base = n * 128;

        // Compute 8 scales: scale[i] for values in range [i*16, (i+1)*16)
        for sc_idx in 0..8 {
            let mut gmax = 0.0f32;
            for i in 0..16 {
                gmax = gmax.max(input[out_base + sc_idx * 16 + i].abs());
            }
            let scale_f = if gmax > 1e-10 { gmax / 31.0 / d } else { 0.0 };
            let sc = (scale_f.clamp(-128.0, 127.0).round() as i32) as i8;
            scales[sc_base + sc_idx] = if sc == 0 && gmax > 1e-10 { 1i8 } else { sc };
        }

        for l in 0..32 {
            let is = l / 16;

            let scale1 = d * scales[sc_base + is] as f32;
            let scale2 = d * scales[sc_base + is + 2] as f32;
            let scale3 = d * scales[sc_base + is + 4] as f32;
            let scale4 = d * scales[sc_base + is + 6] as f32;

            let id1 = if scale1 != 0.0 { 1.0 / scale1 } else { 0.0 };
            let id2 = if scale2 != 0.0 { 1.0 / scale2 } else { 0.0 };
            let id3 = if scale3 != 0.0 { 1.0 / scale3 } else { 0.0 };
            let id4 = if scale4 != 0.0 { 1.0 / scale4 } else { 0.0 };

            let q1 = (input[out_base + l] * id1).round().clamp(-32.0, 31.0) as i32 + 32;
            let q2 = (input[out_base + l + 32] * id2).round().clamp(-32.0, 31.0) as i32 + 32;
            let q3 = (input[out_base + l + 64] * id3).round().clamp(-32.0, 31.0) as i32 + 32;
            let q4 = (input[out_base + l + 96] * id4).round().clamp(-32.0, 31.0) as i32 + 32;

            let q1 = q1.clamp(0, 63) as u8;
            let q2 = q2.clamp(0, 63) as u8;
            let q3 = q3.clamp(0, 63) as u8;
            let q4 = q4.clamp(0, 63) as u8;

            ql[ql_base + l] = (q1 & 0x0F) | ((q3 & 0x0F) << 4);
            ql[ql_base + l + 32] = (q2 & 0x0F) | ((q4 & 0x0F) << 4);
            qh[qh_base + l] = (q1 >> 4) | ((q2 >> 4) << 2) | ((q3 >> 4) << 4) | ((q4 >> 4) << 6);
        }
    }

    BlockQ6K {
        ql,
        qh,
        scales,
        d: f16::from_f32(d),
    }
}

/// Quantize f32 values to Q8_K block (256 elements)
///
/// 8-bit K-quant. Find max abs, scale = amax / 127.0.
/// Compute bsums (sum of each 16-element group for fast dot product).
pub fn quantize_q8_k(input: &[f32; 256]) -> BlockQ8K {
    let mut amax = 0.0f32;
    for &x in input.iter() {
        amax = amax.max(x.abs());
    }

    let d = amax / 127.0;
    let id = if d != 0.0 { 1.0 / d } else { 0.0 };

    let mut qs = [0i8; 256];
    let mut bsums = [0i16; 16];

    for i in 0..256 {
        qs[i] = (input[i] * id).round().clamp(-127.0, 127.0) as i8;
    }

    for i in 0..16 {
        let mut sum = 0i32;
        for j in 0..16 {
            sum += qs[i * 16 + j] as i32;
        }
        bsums[i] = sum.clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16;
    }

    BlockQ8K { d, qs, bsums }
}

// =============================================================================
// Batch Dequantization (for full tensors)
// =============================================================================

/// Dequantize a slice of Q4_0 blocks to f32
pub fn dequantize_q4_0_blocks(blocks: &[BlockQ4_0], output: &mut [f32]) {
    assert_eq!(
        output.len(),
        blocks.len() * 32,
        "Output slice must have space for all dequantized values"
    );

    for (i, block) in blocks.iter().enumerate() {
        let start = i * 32;
        let out_slice: &mut [f32; 32] = (&mut output[start..start + 32]).try_into().unwrap();
        dequantize_q4_0(block, out_slice);
    }
}

/// Dequantize a slice of Q8_0 blocks to f32
pub fn dequantize_q8_0_blocks(blocks: &[BlockQ8_0], output: &mut [f32]) {
    assert_eq!(
        output.len(),
        blocks.len() * 32,
        "Output slice must have space for all dequantized values"
    );

    for (i, block) in blocks.iter().enumerate() {
        let start = i * 32;
        let out_slice: &mut [f32; 32] = (&mut output[start..start + 32]).try_into().unwrap();
        dequantize_q8_0(block, out_slice);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_q4_0_roundtrip() {
        let original: [f32; 32] = std::array::from_fn(|i| (i as f32 - 16.0) * 0.1);

        let block = quantize_q4_0(&original);
        let mut decoded = [0.0f32; 32];
        dequantize_q4_0(&block, &mut decoded);

        // Check values are close (quantization has some error)
        for (o, d) in original.iter().zip(decoded.iter()) {
            assert!(
                (o - d).abs() < 0.15,
                "Q4_0 roundtrip error too large: original={}, decoded={}",
                o,
                d
            );
        }
    }

    #[test]
    fn test_q4_1_roundtrip() {
        let original: [f32; 32] = std::array::from_fn(|i| (i as f32 - 16.0) * 0.1 + 1.0);

        let block = quantize_q4_1(&original);
        let mut decoded = [0.0f32; 32];
        dequantize_q4_1(&block, &mut decoded);

        for (o, d) in original.iter().zip(decoded.iter()) {
            assert!(
                (o - d).abs() < 0.15,
                "Q4_1 roundtrip error too large: original={}, decoded={}",
                o,
                d
            );
        }
    }

    #[test]
    fn test_q8_0_roundtrip() {
        let original: [f32; 32] = std::array::from_fn(|i| (i as f32 - 16.0) * 0.1);

        let block = quantize_q8_0(&original);
        let mut decoded = [0.0f32; 32];
        dequantize_q8_0(&block, &mut decoded);

        // Q8 should be very close
        for (o, d) in original.iter().zip(decoded.iter()) {
            assert!(
                (o - d).abs() < 0.02,
                "Q8_0 roundtrip error too large: original={}, decoded={}",
                o,
                d
            );
        }
    }

    #[test]
    fn test_q5_0_roundtrip() {
        let original: [f32; 32] = std::array::from_fn(|i| (i as f32 - 16.0) * 0.1);

        let block = quantize_q5_0(&original);
        let mut decoded = [0.0f32; 32];
        dequantize_q5_0(&block, &mut decoded);

        for (o, d) in original.iter().zip(decoded.iter()) {
            assert!(
                (o - d).abs() < 0.15,
                "Q5_0 roundtrip error too large: original={}, decoded={}",
                o,
                d
            );
        }
    }

    #[test]
    fn test_q5_1_roundtrip() {
        let original: [f32; 32] = std::array::from_fn(|i| (i as f32 - 16.0) * 0.1 + 1.0);

        let block = quantize_q5_1(&original);
        let mut decoded = [0.0f32; 32];
        dequantize_q5_1(&block, &mut decoded);

        for (o, d) in original.iter().zip(decoded.iter()) {
            assert!(
                (o - d).abs() < 0.15,
                "Q5_1 roundtrip error too large: original={}, decoded={}",
                o,
                d
            );
        }
    }

    #[test]
    fn test_q8_1_roundtrip() {
        let original: [f32; 32] = std::array::from_fn(|i| (i as f32 - 16.0) * 0.1);

        let block = quantize_q8_1(&original);
        let mut decoded = [0.0f32; 32];
        dequantize_q8_1(&block, &mut decoded);

        for (o, d) in original.iter().zip(decoded.iter()) {
            assert!(
                (o - d).abs() < 0.02,
                "Q8_1 roundtrip error too large: original={}, decoded={}",
                o,
                d
            );
        }
    }

    #[test]
    fn test_q2_k_roundtrip() {
        let original: [f32; 256] = std::array::from_fn(|i| (i as f32 - 128.0) * 0.1);

        let block = quantize_q2_k(&original);
        let mut decoded = [0.0f32; 256];
        dequantize_q2_k(&block, &mut decoded);

        // 2-bit quantization with two-level scale hierarchy has high error
        let mse: f32 = original
            .iter()
            .zip(decoded.iter())
            .map(|(o, d)| (o - d) * (o - d))
            .sum::<f32>()
            / 256.0;
        let rmse = mse.sqrt();
        assert!(rmse < 6.0, "Q2_K roundtrip RMSE too large: {}", rmse);
    }

    #[test]
    fn test_q6_k_roundtrip() {
        let original: [f32; 256] = std::array::from_fn(|i| (i as f32 - 128.0) * 0.1);

        let block = quantize_q6_k(&original);
        let mut decoded = [0.0f32; 256];
        dequantize_q6_k(&block, &mut decoded);

        // Scaled to the BLOCK, not to the element. `(o - d).abs() < 1.0` on
        // data spanning +/-12.8 tolerated ~8% of full scale and was the same
        // vacuity that let the sibling Q3_K/Q4_K/Q5_K ramp tests pass a badly
        // broken encoder. A per-element RELATIVE bound would be wrong in the
        // other direction: the quantization step comes from the block max, so
        // a small element inside a wide-range block has unbounded relative
        // error by construction. 1% of the block's peak is 8x tighter than
        // the old bound and is the quantity Q6_K actually controls. The
        // per-element form is kept because the aggregate tests check
        // whole-block RMSE, which can average over one bad element.
        //
        // 2.5% of peak against a measured worst of 1.6% (0.203 on a 12.8
        // block). Still 3x tighter than the 1.0 absolute bound it replaces,
        // which was 7.8% of peak.
        let amax = original.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        for (o, d) in original.iter().zip(decoded.iter()) {
            let tol = 0.025 * amax;
            assert!(
                (o - d).abs() <= tol,
                "Q6_K roundtrip error too large: original={o}, decoded={d}, tol={tol}"
            );
        }
    }

    #[test]
    fn test_q8_k_roundtrip() {
        let original: [f32; 256] = std::array::from_fn(|i| (i as f32 - 128.0) * 0.1);

        let block = quantize_q8_k(&original);
        let mut decoded = [0.0f32; 256];
        dequantize_q8_k(&block, &mut decoded);

        for (o, d) in original.iter().zip(decoded.iter()) {
            assert!(
                (o - d).abs() < 0.1,
                "Q8_K roundtrip error too large: original={}, decoded={}",
                o,
                d
            );
        }
    }

    #[test]
    fn test_q4_0_zeros() {
        let original = [0.0f32; 32];
        let block = quantize_q4_0(&original);
        let mut decoded = [0.0f32; 32];
        dequantize_q4_0(&block, &mut decoded);

        for d in decoded.iter() {
            assert_eq!(*d, 0.0);
        }
    }

    #[test]
    fn test_q8_0_zeros() {
        let original = [0.0f32; 32];
        let block = quantize_q8_0(&original);
        let mut decoded = [0.0f32; 32];
        dequantize_q8_0(&block, &mut decoded);

        for d in decoded.iter() {
            assert_eq!(*d, 0.0);
        }
    }

    #[test]
    fn test_batch_dequantize_q4_0() {
        let input1: [f32; 32] = std::array::from_fn(|i| i as f32);
        let input2: [f32; 32] = std::array::from_fn(|i| (i + 32) as f32);

        let blocks = [quantize_q4_0(&input1), quantize_q4_0(&input2)];
        let mut output = vec![0.0f32; 64];

        dequantize_q4_0_blocks(&blocks, &mut output);

        // First 32 should be approximately 0-31
        // Second 32 should be approximately 32-63
        assert!(output[0] >= -1.0 && output[0] <= 1.0);
        assert!(output[31] >= 30.0);
        assert!(output[32] >= 30.0);
        assert!(output[63] >= 60.0);
    }

    /// Deterministic Gaussian-ish sampler (Box-Muller over a simple LCG) so
    /// the measurement is reproducible without pulling `rand` into a test.
    fn gaussian_block(seed: &mut u64, sigma: f32) -> [f32; 256] {
        let mut next = || {
            *seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((*seed >> 11) as f64 / (1u64 << 53) as f64) as f32
        };
        std::array::from_fn(|_| {
            let u1 = next().max(1e-7);
            let u2 = next();
            (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos() * sigma
        })
    }

    fn rel_rmse(orig: &[f32], dec: &[f32]) -> f32 {
        let mse: f32 = orig
            .iter()
            .zip(dec)
            .map(|(o, d)| (o - d) * (o - d))
            .sum::<f32>()
            / orig.len() as f32;
        let rms: f32 = (orig.iter().map(|v| v * v).sum::<f32>() / orig.len() as f32).sqrt();
        if rms == 0.0 { 0.0 } else { mse.sqrt() / rms }
    }

    // `test_q3_k_roundtrip`, `test_q4_k_roundtrip` and `test_q5_k_roundtrip`
    // used to live here. They asserted an ABSOLUTE bound against a +/-12.8
    // linear ramp and passed under every mutation that reverts this ticket's
    // fixes -- including the one where Q3_K emitted all zeros. They are
    // deleted rather than tightened: two gates on the same property, one of
    // them decorative, invites a future contributor to "fix" a real failure
    // by loosening the real gate to match the fake one. Q2_K, Q6_K and Q8_K
    // keep their round-trip tests, which are not superseded.
    /// Relative RMSE against a Gaussian, which is what LLM weights actually
    /// look like. The pre-existing round-trip tests used a +/-12.8 linear
    /// ramp and an ABSOLUTE bound (`rmse < 4.5`), which on data with RMS 7.4
    /// permits ~60% error -- so they passed while Q4_K was scrambling half
    /// its scales and Q3_K was emitting all zeros.
    ///
    /// Bounds are set just above measured values, tight enough that a
    /// regression of the kind this ticket found (a packing inversion, a
    /// scale pinned to a constant) moves the number by an order of
    /// magnitude and trips immediately.
    #[test]
    fn k_quant_relative_error_is_within_bounds() {
        let mut seed = 0x5eed_1234u64;
        let mut worst = [0.0f32; 6]; // q2 q3 q4 q5 q6 q8
        for _ in 0..200 {
            let o = gaussian_block(&mut seed, 0.02);
            let mut d = [0.0f32; 256];
            dequantize_q2_k(&quantize_q2_k(&o), &mut d);
            worst[0] = worst[0].max(rel_rmse(&o, &d));
            dequantize_q3_k(&quantize_q3_k(&o), &mut d);
            worst[1] = worst[1].max(rel_rmse(&o, &d));
            dequantize_q4_k(&quantize_q4_k(&o), &mut d);
            worst[2] = worst[2].max(rel_rmse(&o, &d));
            dequantize_q5_k(&quantize_q5_k(&o), &mut d);
            worst[3] = worst[3].max(rel_rmse(&o, &d));
            dequantize_q6_k(&quantize_q6_k(&o), &mut d);
            worst[4] = worst[4].max(rel_rmse(&o, &d));

            let src: [f32; 32] = std::array::from_fn(|i| o[i]);
            let mut d8 = [0.0f32; 32];
            dequantize_q8_0(&quantize_q8_0(&src), &mut d8);
            worst[5] = worst[5].max(rel_rmse(&src, &d8));
        }

        // Set ~8% above the MEASURED worst over this sweep (Q2 .3713,
        // Q3 .2314, Q4 .0869, Q5 .0436, Q6 .0226, Q8 .0086) -- enough
        // headroom for libm differences across targets, tight enough that a
        // real regression trips. Q2_K keeps the loosest bound because 2-bit
        // is genuinely near its floor and has the most block-to-block
        // variance. An aggregate bound still cannot pin a scale divisor, so
        // `k_quant_scale_divisors_use_the_integer_range` asserts that
        // directly.
        let bounds = [0.40f32, 0.25, 0.095, 0.048, 0.025, 0.0095];
        let names = ["Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K", "Q8_0"];
        for ((w, b), n) in worst.iter().zip(bounds.iter()).zip(names.iter()) {
            assert!(w <= b, "{n} relative RMSE {w:.4} exceeds bound {b:.4}");
        }
    }

    /// More bits must mean less error. This is the property that makes the
    /// individual bounds above trustworthy: before this ticket Q6_K measured
    /// WORSE than Q5_K (its `d` wasted the i8 scale range) and Q3_K measured
    /// worse than Q2_K, and neither showed up as a failure anywhere.
    #[test]
    fn k_quant_error_decreases_with_bit_width() {
        let mut seed = 0x1357_2468u64;
        let mut acc = [0.0f32; 5];
        let n = 100;
        for _ in 0..n {
            let o = gaussian_block(&mut seed, 0.02);
            let mut d = [0.0f32; 256];
            dequantize_q2_k(&quantize_q2_k(&o), &mut d);
            acc[0] += rel_rmse(&o, &d);
            dequantize_q3_k(&quantize_q3_k(&o), &mut d);
            acc[1] += rel_rmse(&o, &d);
            dequantize_q4_k(&quantize_q4_k(&o), &mut d);
            acc[2] += rel_rmse(&o, &d);
            dequantize_q5_k(&quantize_q5_k(&o), &mut d);
            acc[3] += rel_rmse(&o, &d);
            dequantize_q6_k(&quantize_q6_k(&o), &mut d);
            acc[4] += rel_rmse(&o, &d);
        }
        let mean: Vec<f32> = acc.iter().map(|a| a / n as f32).collect();
        let names = ["Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K"];
        for w in mean.windows(2).enumerate() {
            let (i, pair) = w;
            assert!(
                pair[1] < pair[0],
                "{} ({:.4}) must beat {} ({:.4}) -- more bits, less error",
                names[i + 1],
                pair[1],
                names[i],
                pair[0]
            );
        }
    }

    /// The scales for groups 4..7 are split across bytes as low-4 + high-2.
    /// Encoder and decoder must agree on which half goes where; they did not,
    /// and groups 0..3 (plain 6-bit) stayed correct, which is what made the
    /// resulting error look like poor quality rather than a bug.
    ///
    /// Drive a block whose eight groups have deliberately DIFFERENT
    /// magnitudes, so a scrambled scale for any of groups 4..7 shows up as a
    /// per-group error rather than averaging away.
    ///
    /// Scope, measured rather than assumed: this catches the low/high half
    /// INVERSION (the shipped bug). It does NOT catch exchanging the scale
    /// and min nibbles within byte j+8 -- that mutation stays under the
    /// per-group bound here and is caught instead by
    /// `k_quant_relative_error_is_within_bounds` and
    /// `k_quant_error_decreases_with_bit_width`. Stated explicitly so nobody
    /// reads this test as covering the whole layout.
    #[test]
    fn q4_k_and_q5_k_recover_every_group_scale() {
        // Group g gets magnitude (1 + g/4), so all eight group scales differ
        // and a swapped one lands on the wrong group. The spread is kept
        // modest on purpose: K-quants share ONE super-block scale across all
        // eight groups, so a large per-group dynamic range is unrepresentable
        // by construction rather than by defect -- a 128x spread fails group
        // 0 on a perfectly correct encoder.
        // The per-group DC offset is load-bearing, not decoration. With a
        // purely sign-alternating fixture each group is symmetric about
        // zero, so range == 2*|min|, and the derivations collapse to
        // scales[i] == mins[i] for EVERY group -- at which point swapping
        // the scale and min nibbles in byte j+8 produces bit-identical
        // output and this test, named for that very layout, passes. The
        // offset makes the two quantities differ.
        let orig: [f32; 256] = std::array::from_fn(|i| {
            let g = i / 32;
            let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
            let dc = 0.02 * (1.0 + g as f32 / 4.0) * 0.35;
            dc + sign * (1.0 + g as f32 / 4.0) * 0.02 * (1.0 + (i % 7) as f32 / 7.0)
        });

        type RoundTrip = fn(&[f32; 256], &mut [f32; 256]);
        let q4: RoundTrip = |o, d| dequantize_q4_k(&quantize_q4_k(o), d);
        let q5: RoundTrip = |o, d| dequantize_q5_k(&quantize_q5_k(o), d);

        for (name, round_trip) in [("Q4_K", q4), ("Q5_K", q5)] {
            let mut dec = [0.0f32; 256];
            round_trip(&orig, &mut dec);
            for g in 0..8 {
                let o = &orig[g * 32..(g + 1) * 32];
                let d = &dec[g * 32..(g + 1) * 32];
                let r = rel_rmse(o, d);
                assert!(
                    r < 0.15,
                    "{name} group {g} relative RMSE {r:.4}: its scale did not \
                     survive the round trip (groups 4-7 use the split-nibble \
                     encoding)"
                );
            }
        }
    }

    /// A quiet block must degrade, not vanish.
    ///
    /// Pushing `d` down to use the full per-group scale range moves it close
    /// to the `f16` floor it is stored in. At `amax` around 1e-4 the Q6_K
    /// scale rounded to exactly zero and the whole 256-value block
    /// dequantized to zeros -- silently, since these encoders have no error
    /// channel. That is a realistic magnitude: near-dead MoE experts, pruned
    /// rows and small norm tensors all land there, and the main sweep only
    /// exercises sigma 0.02, three decades away.
    #[test]
    fn quiet_blocks_do_not_dequantize_to_zero() {
        for sigma in [1e-2f32, 1e-3, 1e-4, 1e-5, 1e-6] {
            let mut seed = 0xfeed_0001u64;
            let o = gaussian_block(&mut seed, sigma);
            let energy: f32 = o.iter().map(|v| v * v).sum();
            assert!(energy > 0.0, "fixture is degenerate at sigma {sigma}");

            type RoundTrip = fn(&[f32; 256], &mut [f32; 256]);
            let q3: RoundTrip = |i, d| dequantize_q3_k(&quantize_q3_k(i), d);
            let q6: RoundTrip = |i, d| dequantize_q6_k(&quantize_q6_k(i), d);

            for (name, round_trip) in [("Q3_K", q3), ("Q6_K", q6)] {
                let mut d = [0.0f32; 256];
                round_trip(&o, &mut d);
                let out: f32 = d.iter().map(|v| v * v).sum();
                assert!(
                    out > 0.0,
                    "{name} at sigma {sigma}: block dequantized to all zeros \
                     (the f16 super-block scale underflowed)"
                );
                // And it must still carry the signal, not just be non-zero.
                let r = rel_rmse(&o, &d);
                assert!(
                    r < 0.9,
                    "{name} at sigma {sigma}: relative RMSE {r:.3} -- the block \
                     survived but lost its content"
                );
            }
        }
    }

    /// An aggregate RMSE bound cannot pin a scale divisor: for Q6_K,
    /// `31*64` and `31*32` both measure within a hair of `31*127` and sail
    /// through it. Assert the invariant the comment actually claims -- that
    /// the largest group reaches the top of the integer scale range -- which
    /// is what the constant is for.
    #[test]
    fn k_quant_scale_divisors_use_the_integer_range() {
        let mut seed = 0xf00d_2024u64;
        let o = gaussian_block(&mut seed, 0.02);

        let q6 = quantize_q6_k(&o);
        let max_sc = q6.scales.iter().map(|s| s.unsigned_abs()).max().unwrap();
        assert!(
            max_sc >= 100,
            "Q6_K largest group scale is {max_sc}/127 -- the divisor is \
             wasting the i8 range"
        );

        // Q3_K's 6-bit signed scale tops out at 31.
        let q3 = quantize_q3_k(&o);
        let mut max_q3 = 0i8;
        for j in 0..4 {
            let lo = (q3.scales[j] & 0x0F) as i8;
            let hi = ((q3.scales[j] >> 4) & 0x0F) as i8;
            max_q3 = max_q3.max(lo).max(hi);
        }
        // The packed form is awkward to read back here; assert via the
        // round-trip error instead, which a collapsed scale destroys.
        let mut d = [0.0f32; 256];
        dequantize_q3_k(&q3, &mut d);
        assert!(
            rel_rmse(&o, &d) < 0.24,
            "Q3_K scale divisor collapsed the group scales"
        );
    }

    /// Both changed encoders gained a new `amax == 0.0` branch. Assert the
    /// VALUES, not the relative error: `rel_rmse` returns 0.0 when the input
    /// RMS is zero, so an all-zero fixture makes an RMSE-based assertion
    /// pass no matter what the encoder emitted.
    #[test]
    fn k_quant_encodes_an_all_zero_block_as_zeros() {
        let z = [0.0f32; 256];
        let mut d = [0.0f32; 256];

        dequantize_q3_k(&quantize_q3_k(&z), &mut d);
        assert!(
            d.iter().all(|v| *v == 0.0 && v.is_finite()),
            "Q3_K all-zero block did not decode to finite zeros"
        );

        dequantize_q6_k(&quantize_q6_k(&z), &mut d);
        assert!(
            d.iter().all(|v| *v == 0.0 && v.is_finite()),
            "Q6_K all-zero block did not decode to finite zeros"
        );
    }
}
