// Dequantize Q4_K: 144-byte blocks, 256 elements each
// Block: [f16 d, f16 dmin, u8 scales[12], u8 qs[128]]

cbuffer Params : register(b0) {
    int num_blocks;
};

ByteAddressBuffer raw : register(t0);
RWStructuredBuffer<float> result : register(u0);

#include "dequant_common.hlsli"

void dequant_block(uint block_idx, uint elem_idx) {
    uint base = block_idx * 144;

    float d = half_to_float_manual(read_u16(base));
    float dmin = half_to_float_manual(read_u16(base + 2));
    uint sc_base = base + 4;
    uint qs_base = base + 16;

    uint sc[12];
    for (int i = 0; i < 12; i++) {
        sc[i] = read_byte(sc_base + (uint)i);
    }

    float scl[8];
    float mn[8];
    for (int j = 0; j < 4; j++) {
        scl[j] = (float)(sc[j] & 0x3F);
        mn[j] = (float)(sc[j + 4] & 0x3F);
    }
    for (int j = 4; j < 8; j++) {
        scl[j] = (float)((sc[j + 4] & 0x0F) | ((sc[j - 4] >> 6) << 4));
        mn[j] = (float)(((sc[j + 4] >> 4) & 0x0F) | ((sc[j] >> 6) << 4));
    }

    uint grp = elem_idx / 64;
    uint within_group = elem_idx % 64;
    uint is = grp * 2;
    uint qs_ptr = qs_base + grp * 32;

    float sc_val, mn_val;
    uint q;

    if (within_group < 32) {
        sc_val = d * scl[is];
        mn_val = dmin * mn[is];
        q = read_byte(qs_ptr + within_group) & 0x0F;
    } else {
        sc_val = d * scl[is + 1];
        mn_val = dmin * mn[is + 1];
        q = (read_byte(qs_ptr + within_group - 32) >> 4) & 0x0F;
    }

    result[block_idx * 256 + elem_idx] = sc_val * (float)q - mn_val;
}

DEQUANT_MAIN(256)
