// The draft head: three transformer layers that read four hidden states of the main model.
#include "common.h"

constant constexpr uint TAPS = 4;
constant constexpr uint DRAFT_FFN4 = 9216 / 4;
constant constexpr float ROPE_THETA = 1e6f;

/// Sums of N squares over a threadgroup of SIMD groups.
template <uint N, uint GROUPS>
static void group_sums(thread float (&ss)[N], threadgroup float (&parts)[GROUPS][N], uint sg, uint lane) {
    for (uint i = 0; i < N; ++i) {
        const float s = simd_sum(ss[i]);
        if (lane == 0) parts[sg][i] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = 0; i < N; ++i) {
        ss[i] = 0;
        for (uint g = 0; g < GROUPS; ++g) ss[i] += parts[g][i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

struct FuseArgs {
    uint rows;
    uint slots[3]; // hidden states in `states`
    uint stride;   // rows between two layers in `context`
};

/// Mixes the taps, channel by channel, into one normalised context vector per layer and one
/// vector for the draft's first input. One threadgroup of 192 threads per row.
kernel void draft_fuse(
    device const float4* states [[buffer(0)]],
    device const float4* last_tap [[buffer(1)]],
    device const float4* tap_norms [[buffer(2)]], // [tap][channel]
    device const float4* mix [[buffer(3)]],       // [output][tap][channel]
    device const float4* norms [[buffer(4)]],     // [output][channel]
    device half4* context [[buffer(5)]],
    device float4* first_input [[buffer(6)]],
    constant FuseArgs& args [[buffer(7)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr uint THREADS = 192, EACH = HIDDEN4 / THREADS;
    threadgroup float parts[THREADS / 32][TAPS];
    float4 taps[TAPS][EACH], fused[TAPS][EACH];
    float ss[TAPS] = {};
    for (uint t = 0; t < TAPS; ++t) {
        device const float4* src =
            t < 3 ? states + (args.slots[t] * args.rows + row) * HIDDEN4 : last_tap + row * HIDDEN4;
        for (uint i = 0; i < EACH; ++i) {
            taps[t][i] = src[i * THREADS + tid];
            ss[t] += dot(taps[t][i], taps[t][i]);
        }
    }
    group_sums(ss, parts, sg, lane);
    float inv[TAPS];
    for (uint t = 0; t < TAPS; ++t) {
        inv[t] = rsqrt(ss[t] / HIDDEN + NORM_EPS);
        ss[t] = 0;
    }
    for (uint o = 0; o < TAPS; ++o) {
        for (uint i = 0; i < EACH; ++i) {
            const uint c = i * THREADS + tid;
            float4 y = 0;
            for (uint t = 0; t < TAPS; ++t) {
                y += taps[t][i] * inv[t] * tap_norms[t * HIDDEN4 + c] * mix[(o * TAPS + t) * HIDDEN4 + c];
            }
            fused[o][i] = y;
            ss[o] += dot(y, y);
        }
    }
    group_sums(ss, parts, sg, lane);
    for (uint o = 0; o < TAPS; ++o) {
        const float scale = rsqrt(ss[o] / HIDDEN + NORM_EPS);
        for (uint i = 0; i < EACH; ++i) {
            const uint c = i * THREADS + tid;
            const float4 y = fused[o][i] * scale * norms[o * HIDDEN4 + c];
            if (o < 3) context[(o * args.stride + row) * HIDDEN4 + c] = half4(y);
            else first_input[row * HIDDEN4 + c] = y;
        }
    }
}

/// h += y (unless `skip`), then out = rms_norm(h) * weight.
kernel void draft_residual_norm(
    device float4* h [[buffer(0)]],
    device const float4* y [[buffer(1)]],
    device const float4* weight [[buffer(2)]],
    device half4* out [[buffer(3)]],
    constant uint& skip [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr uint THREADS = 192, EACH = HIDDEN4 / THREADS;
    threadgroup float parts[THREADS / 32][1];
    float4 v[EACH];
    float ss[1] = {};
    for (uint i = 0; i < EACH; ++i) {
        const uint c = i * THREADS + tid;
        v[i] = h[c];
        if (!skip) {
            v[i] += y[c];
            h[c] = v[i];
        }
        ss[0] += dot(v[i], v[i]);
    }
    group_sums(ss, parts, sg, lane);
    const float scale = rsqrt(ss[0] / HIDDEN + NORM_EPS);
    for (uint i = 0; i < EACH; ++i) {
        const uint c = i * THREADS + tid;
        out[c] = half4(v[i] * scale * weight[c]);
    }
}

/// Rotary embedding of one head; the lane holds dimensions (lane, lane + 32) of both halves.
static void rope(thread float2& a, thread float2& b, uint position, uint lane) {
    const float2 frequency = exp(float2(lane, lane + 32) * (-log(ROPE_THETA) / 64));
    const float2 angle = float(position) * frequency;
    const float2 c = precise::cos(angle), s = precise::sin(angle);
    const float2 x = a;
    a = x * c - b * s;
    b = b * c + x * s;
}

/// RMS norm of a 128-vector at `x`, then rotation, spread over the 32 lanes of a SIMD group.
static void norm_rope(
    device const float* x, device const float* weight, uint position, uint lane,
    thread float2& a, thread float2& b)
{
    a = float2(x[lane], x[lane + 32]);
    b = float2(x[lane + 64], x[lane + 96]);
    const float scale = rsqrt(simd_sum(dot(a, a) + dot(b, b)) / HEAD_DIM + NORM_EPS);
    a *= scale * float2(weight[lane], weight[lane + 32]);
    b *= scale * float2(weight[lane + 64], weight[lane + 96]);
    rope(a, b, position, lane);
}

struct RingArgs {
    uint position; // of row 0
    uint capacity;
};

/// Writes keys and values of (head, row) into the ring caches.
kernel void draft_store(
    device const float* k [[buffer(0)]],
    device const float* v [[buffer(1)]],
    device const float* weight [[buffer(2)]],
    device half* k_cache [[buffer(3)]],
    device half* v_cache [[buffer(4)]],
    constant RingArgs& args [[buffer(5)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]])
{
    const uint src = (group.y * KV_HEADS + group.x) * HEAD_DIM;
    const uint position = args.position + group.y;
    const uint dst = (group.x * args.capacity + position % args.capacity) * HEAD_DIM + lane;
    float2 a, b;
    norm_rope(k + src, weight, position, lane, a, b);
    k_cache[dst] = a.x;
    k_cache[dst + 32] = a.y;
    k_cache[dst + 64] = b.x;
    k_cache[dst + 96] = b.y;
    for (uint i = 0; i < 128; i += 32) v_cache[dst + i] = v[src + lane + i];
}

/// Normalises and rotates the queries of a single row.
kernel void draft_query(
    device const float* raw [[buffer(0)]],
    device const float* weight [[buffer(1)]],
    device float* q [[buffer(2)]],
    constant uint& position [[buffer(3)]],
    uint head [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]])
{
    float2 a, b;
    norm_rope(raw + head * HEAD_DIM, weight, position, lane, a, b);
    q += head * HEAD_DIM + lane;
    q[0] = a.x;
    q[32] = a.y;
    q[64] = b.x;
    q[96] = b.y;
}

struct DraftAttentionArgs {
    uint position;
    uint capacity;
    uint window;
};

/// One head of one query over the latest `window` positions.
kernel void draft_attention(
    device const float4* queries [[buffer(0)]],
    device const half4* k_cache [[buffer(1)]],
    device const half4* v_cache [[buffer(2)]],
    device half4* out [[buffer(3)]],
    constant DraftAttentionArgs& args [[buffer(4)]],
    uint head [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint groups [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr uint D4 = HEAD_DIM / 4, MAX_GROUPS = 32;
    threadgroup float4 parts[MAX_GROUPS][D4];
    threadgroup float2 stats[MAX_GROUPS]; // (max score, weight sum)
    const uint end = args.position + 1, first = end > args.window ? end - args.window : 0;
    const float4 q = queries[head * D4 + lane] * 0.08838834765f; // 1 / sqrt(128)
    const uint base = head / (HEADS / KV_HEADS) * args.capacity;
    float top = -1e30f, total = 0;
    float4 acc = 0;
    for (uint p = first + sg; p < end; p += groups) {
        const uint at = (base + p % args.capacity) * D4 + lane;
        const float score = simd_sum(dot(q, float4(k_cache[at])));
        const float new_top = max(top, score);
        const float decay = exp(top - new_top), w = exp(score - new_top);
        top = new_top;
        total = total * decay + w;
        acc = acc * decay + w * float4(v_cache[at]);
    }
    parts[sg][lane] = acc;
    if (lane == 0) stats[sg] = float2(top, total);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0) return;
    float best = -1e30f, sum = 0;
    for (uint g = 0; g < groups; ++g) best = max(best, stats[g].x);
    float4 y = 0;
    for (uint g = 0; g < groups; ++g) {
        const float f = exp(stats[g].x - best);
        sum += stats[g].y * f;
        y += parts[g][lane] * f;
    }
    out[head * D4 + lane] = half4(y / sum);
}

/// silu(gate) * up
kernel void draft_swiglu(
    device const float4* gate [[buffer(0)]],
    device const float4* up [[buffer(1)]],
    device half4* out [[buffer(2)]],
    uint i [[thread_position_in_grid]])
{
    out[i] = half4(gate[i] / (1 + exp(-gate[i])) * up[i]);
}

struct Choice {
    uint row;
    float probability;
    float second;
    float entropy;
};

/// Most likely head row, the two best probabilities and the entropy, over soft-capped logits.
kernel void draft_choose(
    device const float* logits [[buffer(0)]],
    device Choice& out [[buffer(1)]],
    constant uint& count [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]],
    uint threads [[threads_per_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint groups [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr float CAP = 30;
    threadgroup float4 parts[32];
    float top = -1e30f, second = -1e30f;
    uint row = 0;
    for (uint i = tid; i < count; i += threads) {
        const float z = logits[i];
        if (z > top) {
            second = top;
            top = z;
            row = i;
        } else {
            second = max(second, z);
        }
    }
    // Best two of the SIMD group, then of all groups.
    const float best = simd_max(top);
    const uint best_row = simd_min(top == best ? row : count);
    second = simd_max(top == best && row == best_row ? second : top);
    if (lane == 0) parts[sg] = float4(best, second, float(best_row), 0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float4 winner = parts[0];
    for (uint g = 1; g < groups; ++g) {
        const float4 other = parts[g];
        if (other.x > winner.x) winner = float4(other.x, max(winner.x, other.y), other.z, 0);
        else winner.y = max(winner.y, other.x);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float cap_top = tanh(winner.x / CAP) * CAP;
    float2 sums = 0; // of e^d and d e^d, for d = logit - best logit
    for (uint i = tid; i < count; i += threads) {
        const float d = tanh(logits[i] / CAP) * CAP - cap_top, e = exp(d);
        sums += float2(e, d * e);
    }
    sums = simd_sum(sums);
    if (lane == 0) parts[sg] = float4(sums, 0, 0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid != 0) return;
    sums = 0;
    for (uint g = 0; g < groups; ++g) sums += parts[g].xy;
    out.row = uint(winner.z);
    out.probability = 1 / sums.x;
    out.second = exp(tanh(winner.y / CAP) * CAP - cap_top) / sums.x;
    out.entropy = log(sums.x) - sums.y / sums.x;
}
