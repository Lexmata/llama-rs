// Dequantize Q5_0: 22-byte blocks, 32 elements each
// Block: [f16 d (2 bytes), u8 qh[4] (32 high bits), u8 qs[16] (low nibbles)]
// Value i (0..15)   = (((qs[i] & 0x0F) | (((qh >> i) & 1) << 4)) - 16) * d
// Value i+16        = (((qs[i] >> 4)   | (((qh >> (i+16)) & 1) << 4)) - 16) * d

cbuffer Params : register(b0) {
    int num_blocks;
};

ByteAddressBuffer raw : register(t0);
RWStructuredBuffer<float> result : register(u0);

#include "dequant_common.hlsli"

void dequant_block(uint block_idx, uint elem_idx) {
    uint base = block_idx * 22;

    float d = half_to_float_manual(read_u16(base));
    uint qh = read_u32(base + 2);

    uint i = elem_idx & 15u;
    uint byte = read_byte(base + 6 + i);
    uint nib = (elem_idx < 16u) ? (byte & 0x0F) : ((byte >> 4) & 0x0F);
    uint high = (elem_idx < 16u) ? ((qh >> i) & 1u) : ((qh >> (i + 16u)) & 1u);

    int val = (int)(nib | (high << 4)) - 16;
    result[block_idx * 32 + elem_idx] = (float)val * d;
}

DEQUANT_MAIN(32)
