// Dequantize Q8_0: 34-byte blocks, 32 elements each
// Block: [f16 d (2 bytes), i8 qs[32] (32 bytes)]

cbuffer Params : register(b0) {
    int num_blocks;
};

ByteAddressBuffer raw : register(t0);
RWStructuredBuffer<float> result : register(u0);

#include "dequant_common.hlsli"

void dequant_block(uint block_idx, uint elem_idx) {
    uint byte_base = block_idx * 34;

    uint d_raw = raw.Load(byte_base & ~3);
    uint d_shift = (byte_base & 3) * 8;
    uint d_bits = (d_raw >> d_shift) & 0xFFFF;
    float d = half_to_float_manual(d_bits);

    uint qs_byte = byte_base + 2 + elem_idx;
    uint qs_raw = raw.Load(qs_byte & ~3);
    uint qs_shift = (qs_byte & 3) * 8;
    int qs_val = (int)((qs_raw >> qs_shift) & 0xFF);
    if (qs_val >= 128) qs_val -= 256;

    result[block_idx * 32 + elem_idx] = d * (float)qs_val;
}

DEQUANT_MAIN(32)
