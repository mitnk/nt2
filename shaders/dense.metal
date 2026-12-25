// Small unquantized matrix products, residual mixing, message gates and convolutions.
#include "common.h"

struct MixArgs {
    uint states;   // number of mixed states
    uint queries;  // outputs per row
    uint rows;
    uint slots[5]; // state slot of each input, in `states` order
};

/// Attention of learned queries over RMS-normalised hidden states: out[q][row][HIDDEN].
kernel void mix_states(
    device const float4* states [[buffer(0)]],
    device const float4* queries [[buffer(1)]],
    device float4* out [[buffer(2)]],
    constant MixArgs& args [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr uint THREADS = 192, GROUPS = THREADS / 32;
    threadgroup float partial[GROUPS][5][5];
    float4 x[5][HIDDEN4 / THREADS];
    for (uint s = 0; s < args.states; ++s) {
        device const float4* src = states + (args.slots[s] * args.rows + row) * HIDDEN4;
        float ss = 0;
        float dots[4] = {0, 0, 0, 0};
        for (uint i = 0; i < HIDDEN4 / THREADS; ++i) {
            const uint c = tid + i * THREADS;
            x[s][i] = src[c];
            ss += dot(x[s][i], x[s][i]);
            for (uint q = 0; q < args.queries; ++q) dots[q] += dot(x[s][i], queries[q * HIDDEN4 + c]);
        }
        ss = simd_sum(ss);
        if (lane == 0) partial[sg][s][4] = ss;
        for (uint q = 0; q < args.queries; ++q) {
            const float d = simd_sum(dots[q]);
            if (lane == 0) partial[sg][s][q] = d;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv[5], score[5][4];
    for (uint s = 0; s < args.states; ++s) {
        float ss = 0;
        for (uint g = 0; g < GROUPS; ++g) ss += partial[g][s][4];
        inv[s] = rsqrt(ss / HIDDEN + NORM_EPS);
        for (uint q = 0; q < args.queries; ++q) {
            float d = 0;
            for (uint g = 0; g < GROUPS; ++g) d += partial[g][s][q];
            score[s][q] = d * inv[s] / 48.0f; // sqrt(HIDDEN)
        }
    }
    for (uint q = 0; q < args.queries; ++q) {
        float top = score[0][q], total = 0;
        for (uint s = 1; s < args.states; ++s) top = max(top, score[s][q]);
        float w[5];
        for (uint s = 0; s < args.states; ++s) {
            w[s] = exp(score[s][q] - top);
            total += w[s];
        }
        for (uint i = 0; i < HIDDEN4 / THREADS; ++i) {
            float4 y = 0;
            for (uint s = 0; s < args.states; ++s) y += x[s][i] * (w[s] * inv[s] / total);
            out[(q * args.rows + row) * HIDDEN4 + tid + i * THREADS] = y;
        }
    }
}

struct GateArgs {
    uint rows;
    uint shared_input; // 1 when all gated streams start from the same input
    uint code_rows;    // row stride between the gate codes of two streams
};

/// Gate input [norm(x); norm(message)], one threadgroup of 192 threads per (row, stream).
kernel void gate_input(
    device const float4* x [[buffer(0)]],
    device const float4* messages [[buffer(1)]],
    device half4* out [[buffer(2)]],
    constant GateArgs& args [[buffer(3)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr uint THREADS = 192, GROUPS = THREADS / 32, EACH = HIDDEN4 / THREADS;
    threadgroup float2 parts[GROUPS];
    const uint row = group.y * args.rows + group.x;
    x += (args.shared_input ? group.x : row) * HIDDEN4;
    messages += row * HIDDEN4;
    float4 xs[EACH], ms[EACH];
    float2 ss = 0;
    for (uint i = 0; i < EACH; ++i) {
        xs[i] = x[i * THREADS + tid];
        ms[i] = messages[i * THREADS + tid];
        ss += float2(dot(xs[i], xs[i]), dot(ms[i], ms[i]));
    }
    ss = simd_sum(ss);
    if (lane == 0) parts[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ss = 0;
    for (uint g = 0; g < GROUPS; ++g) ss += parts[g];
    const float2 inv = rsqrt(ss / HIDDEN + NORM_EPS);
    out += row * 2 * HIDDEN4;
    for (uint i = 0; i < EACH; ++i) {
        out[i * THREADS + tid] = half4(xs[i] * inv.x);
        out[HIDDEN4 + i * THREADS + tid] = half4(ms[i] * inv.y);
    }
}

/// out = (1 - tanh(F z)) x + tanh(M z) message, one thread per channel.
kernel void gate_up(
    device const float* x [[buffer(0)]],
    device const float* messages [[buffer(1)]],
    device const float4* z [[buffer(2)]],
    device const half4* forget0 [[buffer(3)]],
    device const half4* forget1 [[buffer(4)]],
    device const half4* forget2 [[buffer(5)]],
    device const half4* message0 [[buffer(6)]],
    device const half4* message1 [[buffer(7)]],
    device const half4* message2 [[buffer(8)]],
    device float* out [[buffer(9)]],
    constant GateArgs& args [[buffer(10)]],
    uint3 pos [[thread_position_in_grid]])
{
    const uint c = pos.x, row = pos.y, stream = pos.z;
    device const half4* forget = (stream == 0 ? forget0 : stream == 1 ? forget1 : forget2) + c * 16;
    device const half4* message =
        (stream == 0 ? message0 : stream == 1 ? message1 : message2) + c * 16;
    const uint base = stream * args.rows + row;
    float f = 0, m = 0;
    for (uint i = 0; i < 16; ++i) {
        const float4 zi = z[(stream * args.code_rows + row) * 16 + i];
        f += dot(float4(forget[i]), zi);
        m += dot(float4(message[i]), zi);
    }
    const float xc = x[((args.shared_input ? 0 : stream) * args.rows + row) * HIDDEN + c];
    out[base * HIDDEN + c] = (1 - tanh(f)) * xc + tanh(m) * messages[base * HIDDEN + c];
}

/// y[row][o] = W[o] . x[row]; one SIMD group per output.
template <typename W, typename X>
kernel void dense(
    device const vec<W, 4>* w [[buffer(0)]],
    device const vec<X, 4>* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant uint2& dims [[buffer(3)]], // (columns / 4, outputs)
    uint2 group [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint groups [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint cols4 = dims.x, o = group.x * groups + sg;
    if (o >= dims.y) return;
    float sum = 0;
    for (uint i = lane; i < cols4; i += 32) {
        sum += dot(float4(w[o * cols4 + i]), float4(x[group.y * cols4 + i]));
    }
    sum = simd_sum(sum);
    if (lane == 0) y[group.y * dims.y + o] = sum;
}

#define DENSE_KERNEL(NAME, W, X) \
    template [[host_name(NAME)]] kernel void dense<W, X>( \
        device const vec<W, 4>*, device const vec<X, 4>*, device float*, constant uint2&, uint2, \
        uint, uint, uint);
DENSE_KERNEL("dense_f32", float, float)
DENSE_KERNEL("dense_f16", half, float)
DENSE_KERNEL("dense_f16_half", half, half)

/// y = x W^T for blocks of 32 rows and 32 outputs, on the matrix units.
kernel void dense_block(
    device half* w [[buffer(0)]],
    device half* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant uint2& dims [[buffer(3)]], // (columns / 4, outputs)
    uint2 group [[threadgroup_position_in_grid]])
{
    constexpr int COLS = 64;
    using Matrix = metal::tensor<device half, dextents<int, 2>, tensor_inline>;
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        32, 32, COLS, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
    auto sums = op.get_destination_cooperative_tensor<Matrix, Matrix, float>();
    for (int i = 0; i < sums.get_capacity(); ++i) sums[i] = 0;
    const int cols = dims.x * 4;
    const dextents<int, 2> shape(COLS, 32);
    const array<int, 2> strides{1, cols};
    for (int c = 0; c < cols; c += COLS) {
        Matrix input(x + group.y * 32 * cols + c, shape, strides);
        Matrix weights(w + group.x * 32 * cols + c, shape, strides);
        op.run(input, weights, sums);
    }
    for (int i = 0; i < sums.get_capacity(); ++i) {
        if (!sums.is_valid_element(i)) continue;
        const auto at = sums.get_multidimensional_index(i);
        y[(group.y * 32 + at[1]) * dims.y + group.x * 32 + at[0]] = sums[i];
    }
}

struct ConvArgs {
    uint rows;
    uint channels;
    uint low_rank;  // add A u to the input first
    uint routed;    // the input is the weighted sum of a row's expert outputs in `x`
    uint boundary;  // write the output alone instead of adding it to the residual
    uint position;  // of row 0
};

/// Positions in a convolution history ring. Dropping up to HISTORY - 3 of the latest positions
/// needs no copy: the inputs before them are still there.
constant constexpr uint HISTORY = 16;

/// Causal kernel-4 convolution plus skip, over all rows of one channel, then the residual.
kernel void conv_residual(
    device const float* x [[buffer(0)]],
    device const float4* weight [[buffer(1)]],
    device float* history [[buffer(2)]],
    device const half4* low_a [[buffer(3)]],
    device const float4* low_u [[buffer(4)]],
    device const float* residual [[buffer(5)]],
    device float* out [[buffer(6)]],
    device const Route* routes [[buffer(7)]],
    constant ConvArgs& args [[buffer(8)]],
    uint c [[thread_position_in_grid]])
{
    const float4 w = weight[c];
    const uint n = args.channels;
    const uint at = args.position + HISTORY;
    float3 past = float3(history[(at - 3) % HISTORY * n + c], history[(at - 2) % HISTORY * n + c],
                         history[(at - 1) % HISTORY * n + c]); // oldest first
    for (uint r = 0; r < args.rows; ++r) {
        float v = 0;
        if (args.routed) {
            for (uint k = 0; k < TOP_K; ++k) {
                const Route route = routes[r * TOP_K + k];
                v += route.weight * x[route.position * n + c];
            }
        } else {
            v = x[r * n + c];
        }
        if (args.low_rank) {
            for (uint i = 0; i < 8; ++i) v += dot(float4(low_a[c * 8 + i]), low_u[r * 8 + i]);
        }
        const float y = (v + v * w.w + dot(past, w.xyz)) * 0.4472135955f; // 1 / sqrt(5)
        past = float3(past.yz, v);
        if (r + HISTORY >= args.rows) history[(at + r) % HISTORY * n + c] = v;
        out[r * n + c] = args.boundary ? y : residual[r * n + c] + y;
    }
}

/// Key/value convolution. `dynamic` selects taps = static[lag][c] + predicted[row][head][lag].
kernel void conv_kv(
    device const float* x [[buffer(0)]],
    device const float* weight [[buffer(1)]],
    device float* history [[buffer(2)]],
    device const float4* predicted [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant uint3& args [[buffer(5)]], // (rows, dynamic, position of row 0)
    uint c [[thread_position_in_grid]])
{
    const uint at = args.z + HISTORY;
    float3 past = float3(history[(at - 1) % HISTORY * KV_DIM + c],
                         history[(at - 2) % HISTORY * KV_DIM + c],
                         history[(at - 3) % HISTORY * KV_DIM + c]); // newest first
    float4 taps;
    if (args.y) {
        taps = float4(weight[c], weight[KV_DIM + c], weight[2 * KV_DIM + c], weight[3 * KV_DIM + c]);
    } else {
        taps = float4(weight[c * 4 + 3], weight[c * 4 + 2], weight[c * 4 + 1], weight[c * 4]);
    }
    const float scale = args.y ? 1.0f / 3.0f : 0.4472135955f;
    for (uint r = 0; r < args.x; ++r) {
        const float v = x[r * KV_DIM + c];
        const float4 w = args.y ? taps + predicted[r * KV_HEADS + c / HEAD_DIM] : taps;
        out[r * KV_DIM + c] = (v + v * w.x + dot(past, w.yzw)) * scale;
        past = float3(v, past.xy);
        if (r + HISTORY >= args.x) history[(at + r) % HISTORY * KV_DIM + c] = v;
    }
}
