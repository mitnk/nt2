// RMS norms and the randomized Hadamard rotations in front of every quantized matrix.
#include "common.h"

/// Hadamard butterflies over the 32 lanes of a SIMD group, for N independent columns.
template <uint N>
static void hadamard_lanes(thread float (&v)[N], uint lane) {
    for (ushort bit = 1; bit < 32; bit <<= 1) {
        const float sign = (lane & bit) ? -1.0f : 1.0f;
        for (uint i = 0; i < N; ++i) v[i] = v[i] * sign + simd_shuffle_xor(v[i], bit);
    }
}

struct RotateArgs {
    uint rows;
    uint norms; // distinct norm weights: one shared by every stream, or one per stream
};

/// For each (row, stream): y = rms_norm(x) * weight, then rotated = (Q9 x H256) signs y / 16.
kernel void norm_rotate(
    device const float* x [[buffer(0)]],
    device const float* weight0 [[buffer(1)]],
    device const float* weight1 [[buffer(2)]],
    device const float* weight2 [[buffer(3)]],
    device const float* signs [[buffer(4)]],
    constant float* q9 [[buffer(5)]],
    device float* normed [[buffer(6)]],
    device half* rotated [[buffer(7)]],
    constant RotateArgs& args [[buffer(8)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float buf[9][256];
    threadgroup float sums[8];
    const uint base = (group.y * args.rows + group.x) * HIDDEN;
    const uint which = args.norms == 1 ? 0 : group.y;
    device const float* weight = which == 0 ? weight0 : which == 1 ? weight1 : weight2;
    float v[9], ss = 0;
    for (uint b = 0; b < 9; ++b) {
        v[b] = x[base + b * 256 + tid];
        ss += v[b] * v[b];
    }
    ss = simd_sum(ss);
    if (lane == 0) sums[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ss = 0;
    for (uint g = 0; g < 8; ++g) ss += sums[g];
    const float scale = rsqrt(ss / HIDDEN + NORM_EPS);
    float mixed[9] = {};
    for (uint k = 0; k < 9; ++k) {
        const uint c = k * 256 + tid;
        const float y = v[k] * scale * weight[c];
        normed[base + c] = y;
        const float s = y * signs[c];
        for (uint b = 0; b < 9; ++b) mixed[b] += q9[b * 9 + k] * s;
    }
    hadamard_lanes(mixed, lane);
    for (uint b = 0; b < 9; ++b) buf[b][tid] = mixed[b];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint b = 0; b < 9; ++b) {
        float y = 0;
        for (uint j = 0; j < 8; ++j) {
            const float t = buf[b][j * 32 + lane];
            y += popcount(j & sg) & 1 ? -t : t;
        }
        rotated[base + b * 256 + tid] = half(y * 0.0625f);
    }
}

/// Rotation of the gated attention output: (Q3 x H1024) signs x / 32, one threadgroup per row.
kernel void rotate_attn_out(
    device const float* x [[buffer(0)]],
    device const float* signs [[buffer(1)]],
    constant float* q3 [[buffer(2)]],
    device half* rotated [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float buf[HEADS][128];
    float v[HEADS];
    for (uint h = 0; h < HEADS; ++h) v[h] = x[row * ATTN + h * 128 + tid] * signs[h * 128 + tid];
    for (uint bit = 1; bit < 8; bit <<= 1) {
        for (uint h = 0; h < HEADS; ++h) {
            if (h & bit) continue;
            const float a = v[h], b = v[h | bit];
            v[h] = a + b;
            v[h | bit] = a - b;
        }
    }
    float mixed[HEADS];
    for (uint b = 0; b < 3; ++b) {
        for (uint i = 0; i < 8; ++i) {
            mixed[b * 8 + i] = q3[b * 3] * v[i] + q3[b * 3 + 1] * v[8 + i] + q3[b * 3 + 2] * v[16 + i];
        }
    }
    hadamard_lanes(mixed, lane);
    for (uint h = 0; h < HEADS; ++h) buf[h][tid] = mixed[h];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint h = 0; h < HEADS; ++h) {
        float y = 0;
        for (uint j = 0; j < 4; ++j) {
            const float t = buf[h][j * 32 + lane];
            y += popcount(j & sg) & 1 ? -t : t;
        }
        rotated[row * ATTN + h * 128 + tid] = half(y * 0.03125f);
    }
}

/// Softcapped SwiGLU of one expert's gate/up output, then (Q9 x H128) signs y / sqrt(128).
kernel void swiglu_rotate(
    device const float* gate_up [[buffer(0)]],
    device const float* signs [[buffer(1)]],
    constant float* q9 [[buffer(2)]],
    device half* rotated [[buffer(3)]],
    uint entry [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float buf[9][128];
    gate_up += entry * 2 * FFN;
    float mixed[9] = {};
    for (uint k = 0; k < 9; ++k) {
        const uint c = k * 128 + tid;
        const float g = gate_up[c], u = gate_up[FFN + c];
        const float y =
            tanh(g * 0.25f) * 4.0f / (1.0f + exp(-g)) * tanh(u * 0.04f) * 25.0f * signs[c];
        for (uint b = 0; b < 9; ++b) mixed[b] += q9[b * 9 + k] * y;
    }
    hadamard_lanes(mixed, lane);
    for (uint b = 0; b < 9; ++b) buf[b][tid] = mixed[b];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint b = 0; b < 9; ++b) {
        float y = 0;
        for (uint j = 0; j < 4; ++j) {
            const float t = buf[b][j * 32 + lane];
            y += popcount(j & sg) & 1 ? -t : t;
        }
        rotated[entry * FFN + b * 128 + tid] = half(y * 0.08838834765f);
    }
}
