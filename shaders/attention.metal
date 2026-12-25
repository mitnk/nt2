// Query/key/value preparation and attention with content-dependent relative bias and sinks.
#include "common.h"

struct QueryArgs {
    uint low_rank;
    uint position;   // absolute position of row 0
    uint log_scaled; // full-attention layers grow the logits with the position
    float threshold;
    float alpha;
    float n_floor;
};

static inline float log_scale(constant QueryArgs& args, uint row) {
    if (!args.log_scaled) return 1;
    return 1 + args.alpha * log(max((args.position + row + 1) / args.n_floor, 1.0f));
}

/// q = clip((raw + A u) * scale) * tau, one threadgroup of 32 threads per (head, row).
kernel void query_ready(
    device const float4* raw [[buffer(0)]],
    device const half4* low_a [[buffer(1)]],
    device const float4* low_u [[buffer(2)]],
    device const float4* scale [[buffer(3)]],
    device float4* out [[buffer(4)]],
    constant QueryArgs& args [[buffer(5)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]])
{
    const uint c = group.x * (HEAD_DIM / 4) + lane;
    const uint at = group.y * (ATTN / 4) + c;
    float4 v = raw[at];
    if (args.low_rank) {
        for (uint i = 0; i < 8; ++i) {
            const float4 u = low_u[group.y * 8 + i];
            for (uint k = 0; k < 4; ++k) v[k] += dot(float4(low_a[(c * 4 + k) * 8 + i]), u);
        }
    }
    v *= scale[c];
    out[at] = v * clip_scale(simd_sum(dot(v, v)), args.threshold) * log_scale(args, group.y);
}

/// bias[row][head][distance] = clip(rel * scale) * tau . profile[:, distance]
kernel void relative_bias(
    device const float* raw [[buffer(0)]],
    device const float* scale [[buffer(1)]],
    device const float* profile [[buffer(2)]],
    device float* bias [[buffer(3)]],
    constant QueryArgs& args [[buffer(4)]],
    uint3 pos [[thread_position_in_grid]]) // (distance / 4, head, row)
{
    const uint at = pos.z * HEADS + pos.y;
    float v[D_REL], ss = 0;
    for (uint i = 0; i < D_REL; ++i) {
        v[i] = raw[at * D_REL + i] * scale[pos.y * D_REL + i];
        ss += v[i] * v[i];
    }
    float4 sum = 0;
    for (uint i = 0; i < D_REL; ++i) {
        sum += v[i] * *(device const float4*)(profile + i * REL_EXTENT + pos.x * 4);
    }
    *(device float4*)(bias + at * REL_EXTENT + pos.x * 4) =
        sum * clip_scale(ss, args.threshold) * log_scale(args, pos.z);
}

struct StoreArgs {
    uint position;
    uint capacity; // ring size in positions
    float threshold;
};

/// Clips keys and RMS-normalises values, and writes both into the ring caches.
kernel void store_kv(
    device const float4* k [[buffer(0)]],
    device const float4* v [[buffer(1)]],
    device half4* k_cache [[buffer(2)]],
    device half4* v_cache [[buffer(3)]],
    constant StoreArgs& args [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]], // (kv head, row)
    uint lane [[thread_index_in_threadgroup]])
{
    const uint src = (group.y * KV_HEADS + group.x) * (HEAD_DIM / 4) + lane;
    const uint slot = (args.position + group.y) % args.capacity;
    const uint dst = (group.x * args.capacity + slot) * (HEAD_DIM / 4) + lane;
    const float4 kv = k[src], vv = v[src];
    const float2 ss = simd_sum(float2(dot(kv, kv), dot(vv, vv)));
    k_cache[dst] = half4(kv * clip_scale(ss.x, args.threshold));
    v_cache[dst] = half4(vv * rsqrt(ss.y / HEAD_DIM + NORM_EPS));
}

struct AttentionArgs {
    uint position;
    uint capacity;
    uint window; // visible positions; 0 means all
    uint rows;
};

/// One row and H heads that share keys and values: softmax over keys and a zero-valued sink, then
/// the sigmoid output gate.
template <uint H>
kernel void attention(
    device const float4* queries [[buffer(0)]],
    device const half4* k_cache [[buffer(1)]],
    device const half4* v_cache [[buffer(2)]],
    device const float* bias [[buffer(3)]],
    device const float* sinks [[buffer(4)]],
    device const float4* gate [[buffer(5)]],
    device float4* out [[buffer(6)]],
    constant AttentionArgs& args [[buffer(7)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint dispatched [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    FIXED_ORDER
    constexpr uint D4 = HEAD_DIM / 4, MAX_GROUPS = 20;
    threadgroup float4 parts[H][MAX_GROUPS][D4];
    threadgroup float2 stats[H][MAX_GROUPS]; // (max score, weight sum)
    const uint row = group.y;
    const uint position = args.position + row;
    const uint first =
        args.window && position + 1 > args.window ? position + 1 - args.window : 0;
    // The split must depend on this row alone, so that a row's result does not depend on its batch.
    const uint groups = clamp((position - first + 8) / 8, 1u, dispatched);
    const uint head = group.x * H;
    const uint kv_base = head / (HEADS / KV_HEADS) * args.capacity;
    float4 q[H], acc[H];
    float top[H], total[H];
    for (uint h = 0; h < H; ++h) {
        q[h] = queries[(row * HEADS + head + h) * D4 + lane] * 0.08838834765f; // 1/sqrt(128)
        acc[h] = 0;
        top[h] = -1e30f; // finite: fast-math assumes no infinities
        total[h] = 0;
    }
    // Four keys at a time, keeping a running softmax relative to the best score so far.
    uint4 slot = (first + sg * 4 + uint4(0, 1, 2, 3)) % args.capacity;
    for (uint p = first + sg * 4; sg < groups && p <= position; p += groups * 4) {
        const uint4 at4 = p + uint4(0, 1, 2, 3);
        const bool4 seen = at4 <= position;
        const uint4 at = (kv_base + slot) * D4 + lane;
        slot += groups * 4; // less than the capacity; a division per step would be slow
        slot -= select(uint4(0), uint4(args.capacity), slot >= args.capacity);
        const uint4 distance = position - at4; // wraps for unseen keys, which are masked below
        const float4 k[4] = {float4(k_cache[at.x]), float4(k_cache[at.y]), float4(k_cache[at.z]), float4(k_cache[at.w])};
        const float4 v[4] = {float4(v_cache[at.x]), float4(v_cache[at.y]), float4(v_cache[at.z]), float4(v_cache[at.w])};
        for (uint h = 0; h < H; ++h) {
            device const float* row_bias = bias + (row * HEADS + head + h) * REL_EXTENT;
            float4 score = simd_sum(float4(dot(q[h], k[0]), dot(q[h], k[1]), dot(q[h], k[2]), dot(q[h], k[3])));
            for (uint i = 0; i < 4; ++i) score[i] += distance[i] < REL_EXTENT ? row_bias[distance[i]] : 0.0f;
            score = select(float4(-1e30f), score, seen);
            const float new_top = max(top[h], max(max(score.x, score.y), max(score.z, score.w)));
            const float decay = exp(top[h] - new_top);
            const float4 w = exp(score - new_top);
            top[h] = new_top;
            total[h] = total[h] * decay + hsum(w);
            acc[h] = acc[h] * decay + w.x * v[0] + w.y * v[1] + w.z * v[2] + w.w * v[3];
        }
    }
    for (uint h = 0; h < H; ++h) {
        parts[h][sg][lane] = acc[h];
        if (lane == 0) stats[h][sg] = float2(top[h], total[h]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // SIMD group 0 merges all partial sums.
    if (sg != 0) return;
    for (uint h = 0; h < H; ++h) {
        const float sink = sinks[row * HEADS + head + h];
        float best = sink;
        for (uint g = 0; g < groups; ++g) best = max(best, stats[h][g].x);
        float sum = exp(sink - best);
        float4 y = 0;
        for (uint g = 0; g < groups; ++g) {
            const float f = exp(stats[h][g].x - best);
            sum += stats[h][g].y * f;
            y += parts[h][g][lane] * f;
        }
        const uint at = (row * HEADS + head + h) * D4 + lane;
        out[at] = y / sum / (1 + exp(-gate[at]));
    }
}

#define ATTENTION_KERNEL(H) \
    template [[host_name("attention_" #H)]] kernel void attention<H>( \
        device const float4*, device const half4*, device const half4*, device const float*, \
        device const float*, device const float4*, device float4*, constant AttentionArgs&, uint2, \
        uint, uint, uint);
ATTENTION_KERNEL(1) ATTENTION_KERNEL(3)

/// The same for blocks of 32 rows, on the matrix units: one SIMD group per (head, block). Each
/// lane keeps the softmax of one row. The ring capacity must be a multiple of KEYS.
kernel void attention_block(
    device const float* queries [[buffer(0)]],
    device half* k_cache [[buffer(1)]],
    device half* v_cache [[buffer(2)]],
    device const float* bias [[buffer(3)]],
    device const float* sinks [[buffer(4)]],
    device const float* gate [[buffer(5)]],
    device float* out [[buffer(6)]],
    constant AttentionArgs& args [[buffer(7)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr int ROWS = 32, KEYS = 64, DIM = HEAD_DIM;
    using Cache = metal::tensor<device half, dextents<int, 2>, tensor_inline>;
    using Local = metal::tensor<threadgroup half, dextents<int, 2>, tensor_inline>;
    using Mode = mpp::tensor_ops::matmul2d_descriptor::mode;
    constexpr auto score_desc = mpp::tensor_ops::matmul2d_descriptor(
        ROWS, KEYS, DIM, false, true, false, Mode::multiply);
    constexpr auto value_desc = mpp::tensor_ops::matmul2d_descriptor(
        ROWS, DIM, KEYS, false, false, false, Mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<score_desc, metal::execution_simdgroup> score_op;
    mpp::tensor_ops::matmul2d<value_desc, metal::execution_simdgroup> value_op;
    threadgroup half q[ROWS][DIM], weights[ROWS][KEYS];
    threadgroup float scores[ROWS][KEYS], factors[ROWS];

    const uint head = group.x, first_row = group.y * ROWS, row = first_row + lane;
    const bool valid = row < args.rows;
    const uint at = min(row, args.rows - 1) * HEADS + head;
    for (int i = 0; i < DIM; ++i) q[lane][i] = queries[at * DIM + i] * 0.08838834765f; // 1/sqrt(128)
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const uint window = args.window ? args.window : 0xFFFFFFFF;
    const uint position = args.position + row, block = args.position + first_row;
    const uint first = position + 1 > window ? position + 1 - window : 0;
    const uint block_first = block + 1 > window ? block + 1 - window : 0;
    const uint block_last = args.position + min(first_row + ROWS, args.rows) - 1;
    const uint base = head / (HEADS / KV_HEADS) * args.capacity;
    device const float* row_bias = bias + at * REL_EXTENT;
    Local q_tensor((threadgroup half*)q, dextents<int, 2>(DIM, ROWS), array<int, 2>{1, DIM});
    Local w_tensor((threadgroup half*)weights, dextents<int, 2>(KEYS, ROWS), array<int, 2>{1, KEYS});
    auto sums = value_op.get_destination_cooperative_tensor<Local, Cache, float>();
    for (int i = 0; i < sums.get_capacity(); ++i) sums[i] = 0;
    float top = -1e30f, total = 0; // finite: fast-math assumes no infinities
    for (uint p = block_first / KEYS * KEYS; p <= block_last; p += KEYS) {
        const uint slot = (base + p % args.capacity) * DIM;
        Cache keys(k_cache + slot, dextents<int, 2>(DIM, KEYS), array<int, 2>{1, DIM});
        auto products = score_op.get_destination_cooperative_tensor<Local, Cache, float>();
        score_op.run(q_tensor, keys, products);
        for (int i = 0; i < products.get_capacity(); ++i) {
            if (!products.is_valid_element(i)) continue;
            const auto index = products.get_multidimensional_index(i);
            scores[index[1]][index[0]] = products[i];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        float score[KEYS], new_top = top;
        for (uint k = 0; k < KEYS; ++k) {
            const uint distance = position - (p + k); // wraps for unseen keys
            const bool seen = p + k >= first && p + k <= position;
            const float b = distance < REL_EXTENT ? row_bias[distance] : 0.0f;
            score[k] = seen ? scores[lane][k] + b : -1e30f;
            new_top = max(new_top, score[k]);
        }
        const float decay = exp(top - new_top);
        total *= decay;
        for (uint k = 0; k < KEYS; ++k) {
            const float w = exp(score[k] - new_top);
            total += w;
            weights[lane][k] = w;
        }
        top = new_top;
        factors[lane] = decay;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (int i = 0; i < sums.get_capacity(); ++i) {
            if (sums.is_valid_element(i)) sums[i] *= factors[sums.get_multidimensional_index(i)[1]];
        }
        Cache values(v_cache + slot, dextents<int, 2>(DIM, KEYS), array<int, 2>{1, DIM});
        value_op.run(w_tensor, values, sums);
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float sink = sinks[at], best = max(top, sink), f = exp(top - best);
    factors[lane] = valid ? f / (total * f + exp(sink - best)) : 0;
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = 0; i < sums.get_capacity(); ++i) {
        if (!sums.is_valid_element(i)) continue;
        const auto index = sums.get_multidimensional_index(i);
        const uint r = first_row + index[1];
        if (r >= args.rows) continue;
        const uint to = (r * HEADS + head) * DIM + index[0];
        out[to] = sums[i] * factors[index[1]] / (1 + exp(-gate[to]));
    }
}
