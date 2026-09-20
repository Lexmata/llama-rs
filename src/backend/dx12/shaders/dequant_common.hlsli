// Shared helpers for the block dequantization shaders.
//
// Requires the including shader to declare, before this include:
//   ByteAddressBuffer raw : register(t0);
//   int num_blocks;   // total blocks to process (read by DEQUANT_MAIN)

// Grid stride for the block-per-workgroup dequant loops. Must match
// `Dx12Context::dequant_grid`'s MAX (65535, D3D12's per-dimension Dispatch cap).
#define DEQUANT_BLOCK_STRIDE 65535u


float half_to_float_manual(uint h) {
    uint sign = (h & 0x8000) << 16;
    uint expo = (h >> 10) & 0x1F;
    uint mant = h & 0x3FF;
    if (expo == 0) {
        if (mant == 0) return asfloat(sign);
        while ((mant & 0x400) == 0) { mant <<= 1; expo--; }
        expo++; mant &= 0x3FF;
    } else if (expo == 31) {
        return asfloat(sign | 0x7F800000 | (mant << 13));
    }
    return asfloat(sign | ((expo + 112) << 23) | (mant << 13));
}

// Byte reads are word-granular, so the raw buffer is padded to a 4-byte
// boundary by `create_buffer_with_raw_bytes`.
uint read_byte(uint byte_offset) {
    uint word = raw.Load(byte_offset & ~3);
    return (word >> ((byte_offset & 3) * 8)) & 0xFF;
}

uint read_u16(uint byte_offset) {
    return read_byte(byte_offset) | (read_byte(byte_offset + 1) << 8);
}

uint read_u32(uint byte_offset) {
    return read_byte(byte_offset)
        | (read_byte(byte_offset + 1) << 8)
        | (read_byte(byte_offset + 2) << 16)
        | (read_byte(byte_offset + 3) << 24);
}

int read_i8(uint byte_offset) {
    int v = (int)read_byte(byte_offset);
    if (v >= 128) v -= 256;
    return v;
}

// Emit the grid-stride entry point: one workgroup per block per iteration,
// striding by DEQUANT_BLOCK_STRIDE to stay within D3D12's 65535-per-dimension
// Dispatch limit. The including shader must define `dequant_block`.
#define DEQUANT_MAIN(NT)                                                                 \
    [numthreads(NT, 1, 1)]                                                               \
    void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {                   \
        for (uint block_idx = gid.x; block_idx < (uint)num_blocks;                       \
             block_idx += DEQUANT_BLOCK_STRIDE) {                                        \
            dequant_block(block_idx, gtid.x);                                            \
        }                                                                                \
    }
