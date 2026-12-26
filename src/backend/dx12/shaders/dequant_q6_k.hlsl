// Dequantize Q6_K: 210-byte blocks, 256 elements each
// Block: [u8 ql[128], u8 qh[64], i8 scales[16], f16 d]

cbuffer Params : register(b0) {
    int num_blocks;
};

ByteAddressBuffer raw : register(t0);
RWStructuredBuffer<float> result : register(u0);

#include "dequant_common.hlsli"

void dequant_block(uint block_idx, uint elem_idx) {
    uint base = block_idx * 210;
    uint ql_base = base;
    uint qh_base = base + 128;
    uint sc_base = base + 192;
    float d = half_to_float_manual(read_u16(base + 208));

    uint half_idx = elem_idx / 128;
    uint within_half = elem_idx % 128;
    uint l = within_half % 32;
    uint quarter = within_half / 32;

    uint ql_off = half_idx * 64 + l;
    uint qh_off = half_idx * 32 + l;
    uint sc_off = half_idx * 8 + (l / 16);

    uint ql_val, qh_val;
    int scale;

    if (quarter == 0) {
        ql_val = read_byte(ql_base + ql_off) & 0x0F;
        qh_val = read_byte(qh_base + qh_off) & 0x03;
        scale = read_i8(sc_base + sc_off);
    } else if (quarter == 1) {
        ql_val = read_byte(ql_base + ql_off + 32) & 0x0F;
        qh_val = (read_byte(qh_base + qh_off) >> 2) & 0x03;
        scale = read_i8(sc_base + sc_off + 2);
    } else if (quarter == 2) {
        ql_val = (read_byte(ql_base + ql_off) >> 4) & 0x0F;
        qh_val = (read_byte(qh_base + qh_off) >> 4) & 0x03;
        scale = read_i8(sc_base + sc_off + 4);
    } else {
        ql_val = (read_byte(ql_base + ql_off + 32) >> 4) & 0x0F;
        qh_val = (read_byte(qh_base + qh_off) >> 6) & 0x03;
        scale = read_i8(sc_base + sc_off + 6);
    }

    int q = (int)(ql_val | (qh_val << 4)) - 32;
    result[block_idx * 256 + elem_idx] = d * (float)scale * (float)q;
}

DEQUANT_MAIN(256)
