#include <metal_stdlib>
using namespace metal;

struct RopeParams {
    int num_q_heads;
    int num_k_heads;
    int head_dim;
    int position;
    float freq_base;
    float freq_scale;
    int use_neox; // 0 = normal, 1 = NeoX style
    int rope_dims; // rotated leading dims per head (head_dim for full RoPE)
};

// Rotary Position Embedding for single-position inference, on the leading
// `rope_dims` of each head. Pair `i` turns by `(position / freq_scale) /
// freq_base^(2i / rope_dims)`, as the host forward computes it.
// q/k: [num_heads, head_dim]
// Dispatch: one threadgroup per head (max(num_q_heads, num_k_heads)); any
// threadgroup width, the pair loop strides over it.
kernel void rope_f32(
    device float* q [[buffer(0)]],
    device float* k [[buffer(1)]],
    constant RopeParams& params [[buffer(2)]],
    uint head_idx [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    uint rot = uint(params.rope_dims);
    uint half_rot = rot / 2;
    float position = float(params.position) / params.freq_scale;

    for (uint pair_idx = tid; pair_idx < half_rot; pair_idx += tg_size) {
        float freq = 1.0 / pow(params.freq_base, float(2 * pair_idx) / float(rot));
        float angle = position * freq;
        float cos_val = cos(angle);
        float sin_val = sin(angle);
        uint off0 = params.use_neox != 0 ? pair_idx : 2 * pair_idx;
        uint off1 = params.use_neox != 0 ? pair_idx + half_rot : 2 * pair_idx + 1;

        if (head_idx < uint(params.num_q_heads)) {
            uint base = head_idx * uint(params.head_dim);
            float q0 = q[base + off0];
            float q1 = q[base + off1];
            q[base + off0] = q0 * cos_val - q1 * sin_val;
            q[base + off1] = q0 * sin_val + q1 * cos_val;
        }

        if (head_idx < uint(params.num_k_heads)) {
            uint base = head_idx * uint(params.head_dim);
            float k0 = k[base + off0];
            float k1 = k[base + off1];
            k[base + off0] = k0 * cos_val - k1 * sin_val;
            k[base + off1] = k0 * sin_val + k1 * cos_val;
        }
    }
}
