// Rotary Position Embedding for single-position inference.
// q/k are [num_heads, head_dim] (head-major, contiguous), one token.
//
// Supports full and partial RoPE (rope_dims < head_dim), NeoX and normal
// pairing, and linear frequency scaling (positions divided by freq_scale) —
// matching `apply_rope_to_tensor` / the inline partial-RoPE path on the CPU.

cbuffer Params : register(b0) {
    int num_q_heads;
    int num_k_heads;
    int head_dim;
    int position;
    float freq_base;
    float freq_scale;
    int use_neox;      // 0 = normal (consecutive pairs), 1 = NeoX (split halves)
    int rope_dims;     // dimensions rotated per head (0 or >= head_dim = full)
    int rope_freq_dim; // frequency denominator (usually == rope_dims)
    int rope_offset;   // first rotated dimension within each head
};

RWStructuredBuffer<float> q : register(u0);
RWStructuredBuffer<float> kk : register(u1);

[numthreads(256, 1, 1)]
void main(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID) {
    uint head_idx = gid.x;

    int rot = (rope_dims > 0 && rope_dims < head_dim) ? rope_dims : head_dim;
    int fdim = (rope_freq_dim > 0) ? rope_freq_dim : rot;
    uint half = (uint)(rot / 2);
    uint base_off = head_idx * (uint)head_dim + (uint)rope_offset;

    // Strided over the pairs, so a head wider than 512 dims is fully rotated
    // by the 256-thread group.
    for (uint pair_idx = gtid.x; pair_idx < half; pair_idx += 256) {
        // Linear scaling: positions are divided by the scale factor.
        float freq = 1.0 / pow(freq_base, float(2 * pair_idx) / float(fdim));
        float angle = (float(position) / freq_scale) * freq;
        float cos_val = cos(angle);
        float sin_val = sin(angle);

        uint i0, i1;
        if (use_neox != 0) {
            // NeoX: first half paired with second half of the rotated slice.
            i0 = base_off + pair_idx;
            i1 = base_off + pair_idx + half;
        } else {
            // Normal: consecutive pairs.
            i0 = base_off + 2 * pair_idx;
            i1 = base_off + 2 * pair_idx + 1;
        }

        // Apply RoPE to query (if within q head count)
        if (head_idx < (uint)num_q_heads) {
            float q0 = q[i0];
            float q1 = q[i1];
            q[i0] = q0 * cos_val - q1 * sin_val;
            q[i1] = q0 * sin_val + q1 * cos_val;
        }

        // Apply RoPE to key (if within k head count)
        if (head_idx < (uint)num_k_heads) {
            float k0 = kk[i0];
            float k1 = kk[i1];
            kk[i0] = k0 * cos_val - k1 * sin_val;
            kk[i1] = k0 * sin_val + k1 * cos_val;
        }
    }
}
