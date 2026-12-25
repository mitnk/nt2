// Mixture of experts: routing, and products with the trellis-coded expert and head matrices.
#include "common.h"

constant constexpr uint ITEM_ROWS = 64;
constant constexpr uint ITEM_CLASSES = 4; // up to 8, 16, 32 and 64 rows

/// Up to ITEM_ROWS consecutive positions that share an expert.
struct WorkItem {
    uint expert;
    uint first;
    uint count;
};

struct RouteArgs {
    float scale;
};

/// Router scores of one row, then the experts with the highest biased sigmoid score, with their
/// raw scores normalised. One threadgroup of 16 SIMD groups per row; each computes 8 scores.
kernel void route(
    device const float4* x [[buffer(0)]],
    device const half4* weights [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device Route* routes [[buffer(3)]],
    constant RouteArgs& args [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr uint EACH = 8;
    threadgroup float logits[EXPERTS];
    float sums[EACH] = {};
    for (uint i = lane; i < HIDDEN4; i += 32) {
        const float4 v = x[row * HIDDEN4 + i];
        for (uint k = 0; k < EACH; ++k) sums[k] += dot(float4(weights[(sg * EACH + k) * HIDDEN4 + i]), v);
    }
    for (uint k = 0; k < EACH; ++k) {
        const float sum = simd_sum(sums[k]);
        if (lane == 0) logits[sg * EACH + k] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0) return;
    float score[4], biased[4]; // each lane owns four experts
    for (uint i = 0; i < 4; ++i) {
        const uint e = i * 32 + lane;
        score[i] = 1 / (1 + exp(-logits[e]));
        biased[i] = score[i] + bias[e];
    }
    uint picked[TOP_K];
    float weight[TOP_K], total = 1e-20f;
    for (uint k = 0; k < TOP_K; ++k) {
        uint mine = 0;
        for (uint i = 1; i < 4; ++i) mine = biased[i] > biased[mine] ? i : mine;
        const float best = simd_max(biased[mine]);
        const uint expert = simd_min(biased[mine] == best ? mine * 32 + lane : EXPERTS);
        const bool owner = expert % 32 == lane;
        picked[k] = expert;
        weight[k] = simd_max(owner ? score[expert / 32] : 0.0f);
        total += weight[k];
        if (owner) biased[expert / 32] = -1e30f;
    }
    if (lane < TOP_K) {
        const uint entry = row * TOP_K + lane;
        routes[entry] = {picked[lane], weight[lane] / total * args.scale, entry};
    }
}

struct PlanArgs {
    uint entries;
    uint row_tiles; // 32-row tiles of the expert matrices
    uint stride;    // work items reserved per size class
};

/// Sorts entries by expert, cuts the runs into work items and sizes the indirect dispatch. A
/// counting sort on one SIMD group: every lane handles a share of consecutive entries.
kernel void plan_experts(
    device Route* routes [[buffer(0)]],
    device WorkItem* items [[buffer(1)]],
    device uint* dispatch [[buffer(2)]], // threadgroup counts per size class
    device uint* source_rows [[buffer(3)]], // input row of each position
    constant PlanArgs& args [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup ushort next[EXPERTS][32], counts[EXPERTS]; // [expert][lane]
    const uint share = (args.entries + 31) / 32;
    const uint begin = lane * share, end = min(begin + share, args.entries);
    for (uint e = 0; e < EXPERTS; ++e) next[e][lane] = 0;
    for (uint i = begin; i < end; ++i) ++next[routes[i].expert][lane];
    // Positions of each lane's first entry of each expert.
    uint start = 0;
    for (uint e = 0; e < EXPERTS; ++e) {
        const uint mine = next[e][lane], total = simd_sum(mine);
        next[e][lane] = start + simd_prefix_exclusive_sum(mine);
        if (lane == 0) counts[e] = total;
        start += total;
    }
    for (uint i = begin; i < end; ++i) {
        const uint position = next[routes[i].expert][lane]++;
        routes[i].position = position;
        source_rows[position] = i / TOP_K;
    }
    if (lane != 0) return;
    uint used[ITEM_CLASSES] = {}, first = 0;
    for (uint e = 0; e < EXPERTS; ++e) {
        const uint stop = first + counts[e];
        for (; first < stop; first += ITEM_ROWS) {
            const uint count = min(stop - first, ITEM_ROWS);
            const uint kind = count <= 8 ? 0 : count <= 16 ? 1 : count <= 32 ? 2 : 3;
            items[kind * args.stride + used[kind]++] = {e, first, count};
        }
        first = stop;
    }
    for (uint kind = 0; kind < ITEM_CLASSES; ++kind) {
        dispatch[kind * 3] = args.row_tiles;
        dispatch[kind * 3 + 1] = used[kind];
        dispatch[kind * 3 + 2] = 1;
    }
}

/// Copies each position's input row so that work items read contiguous blocks.
kernel void gather_rows(
    device const half4* x [[buffer(0)]],
    device const uint* source_rows [[buffer(1)]],
    device half4* out [[buffer(2)]],
    uint2 pos [[thread_position_in_grid]]) // (channel / 4, position)
{
    out[pos.y * HIDDEN4 + pos.x] = x[source_rows[pos.y] * HIDDEN4 + pos.x];
}

/// Codebook vectors of four trellis states.
static inline void lookup(device const half4* codebook, ushort4 s, thread half4 (&w)[4]) {
    s ^= s >> 8;
    s *= ushort(0x88B5);
    s ^= s >> 7;
    s *= ushort(0xDB2D);
    // The table is spread out so that the index needs no packing; see `spread_codebook`.
    const ushort4 index = (s ^ (s >> 9)) & ushort(0xCFFF);
    for (uint i = 0; i < 4; ++i) {
        const half4 v = codebook[index[i]];
        w[i] = half4(v.xy, select(v.z, -v.z, bool(s[i] & 0x1000)), select(v.w, -v.w, bool(s[i] & 0x2000)));
    }
}

/// Bits of one lane's 16 symbols, MSB first, in the top of `w`.
template <uint RATE>
static inline void load_chunk(device const uchar* c, uint lane, thread uint (&w)[4]) {
    if (RATE == 8) {
        const uint4 v = ((device const uint4*)c)[lane];
        w[0] = v.x; w[1] = v.y; w[2] = v.z; w[3] = v.w;
        return;
    }
    const uint2 v = ((device const uint2*)c)[lane];
    w[0] = v.x;
    w[1] = v.y;
    if (RATE == 5) w[2] = uint(((device const ushort*)(c + 256))[lane]) << 16;
    if (RATE >= 6) w[2] = ((device const uint*)(c + 256))[lane];
    if (RATE == 7) w[3] = uint(((device const ushort*)(c + 384))[lane]) << 16;
}

/// The last 32 bits of a chunk.
template <uint RATE>
static inline uint chunk_tail(thread const uint (&w)[4]) {
    if (RATE == 4) return w[1];
    if (RATE == 5) return (w[1] << 16) | (w[2] >> 16);
    if (RATE == 6) return w[2];
    if (RATE == 7) return (w[2] << 16) | (w[3] >> 16);
    return w[3];
}

/// The 16 bits ending with symbol `i`.
template <uint RATE>
static inline ushort trellis_state(uint before, thread const uint (&w)[4], uint i) {
    const uint end = (i + 1) * RATE, word = (end - 1) / 32, shift = (word + 1) * 32 - end;
    const uint high = word == 0 ? before : w[word - 1];
    return ushort(shift == 0 ? w[word] : (w[word] >> shift) | (high << (32 - shift)));
}

/// Next 64 columns of this lane's matrix row, passed to `use(group of 4 symbols, vectors)`.
template <uint RATE, typename Use>
static inline void decode_chunk(
    device const uchar* chunk, device const half4* codebook, uint lane, thread uint& before, Use use)
{
    uint w[4];
    load_chunk<RATE>(chunk, lane, w);
#pragma unroll
    for (uint i = 0; i < 16; i += 4) {
        half4 v[4];
        lookup(codebook,
               ushort4(trellis_state<RATE>(before, w, i), trellis_state<RATE>(before, w, i + 1),
                       trellis_state<RATE>(before, w, i + 2), trellis_state<RATE>(before, w, i + 3)),
               v);
        use(i, v);
    }
    before = chunk_tail<RATE>(w);
}

constant constexpr uint CHUNKS = 9; // 64-column chunks per column tile

/// Trellis history at the start of a column tile: the stream is tail-biting.
template <uint RATE>
static inline uint tile_history(device const uchar* tile, uint lane) {
    uint w[4];
    load_chunk<RATE>(tile + (CHUNKS - 1) * 64 * RATE, lane, w);
    return chunk_tail<RATE>(w);
}

/// This lane's matrix row times N inputs, over a single column tile.
template <uint RATE, uint N>
static void trellis_dot(
    device const uchar* tile, device const half4* codebook, uint lane,
    thread device const half4* (&x)[N], thread float (&sums)[N])
{
    FIXED_ORDER
    half4 acc[N] = {};
    uint before = tile_history<RATE>(tile, lane);
    for (uint c = 0; c < CHUNKS; ++c) {
        decode_chunk<RATE>(tile + c * 64 * RATE, codebook, lane, before,
                           [&](uint i, thread const half4 (&v)[4]) {
#pragma unroll
                               for (uint n = 0; n < N; ++n) {
                                   device const half4* xc = x[n] + c * 16;
#pragma unroll
                                   for (uint k = 0; k < 4; ++k) acc[n] = fma(v[k], xc[i + k], acc[n]);
                               }
                           });
    }
    for (uint n = 0; n < N; ++n) sums[n] = hsum(float4(acc[n]));
}

/// Adds up the per-column-tile sums of a threadgroup's SIMD groups; valid in SIMD group 0.
static float reduce_tiles(threadgroup float (&parts)[4][32], float sum, uint sg, uint groups, uint lane) {
    parts[sg][lane] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        for (uint g = 1; g < groups; ++g) sum += parts[g][lane];
    }
    return sum;
}

constant constexpr float TRELLIS_GAIN = 8.0f / 9.0f;

struct ExpertArgs {
    uint down;      // 0: gate/up matrices; 1: down matrices
    uint col_tiles; // 576-column tiles
};

#define FOR_RATE(rate, CALL) \
    switch (rate) { \
        case 4: CALL(4); break; \
        case 5: CALL(5); break; \
        case 6: CALL(6); break; \
        case 7: CALL(7); break; \
        default: CALL(8); break; \
    }

/// Expert products of a single row: one threadgroup per (32 outputs, entry), with one SIMD
/// group per column tile.
kernel void expert_product(
    device const uchar* payload [[buffer(0)]], device const uint4* meta [[buffer(1)]],
    device const half* scales [[buffer(2)]], device const half4* codebook [[buffer(3)]],
    device const half4* x [[buffer(4)]], device float* y [[buffer(5)]],
    constant ExpertArgs& args [[buffer(6)]], device const Route* routes [[buffer(7)]],
    uint2 group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    FIXED_ORDER
    threadgroup float parts[4][32];
    const uint expert = routes[group.y].expert;
    const uint4 m = meta[expert]; // rates, then byte offsets, of (gate/up, down)
    const uint rate = args.down ? m.y : m.x;
    device const uchar* tile =
        payload + (args.down ? m.w : m.z) + (group.x * args.col_tiles + sg) * 576 * rate;
    x += (args.down ? group.y * args.col_tiles * 144 : 0) + sg * 144;
    float sums[1];
    device const half4* inputs[1] = {x};
#define CALL(R) trellis_dot<R>(tile, codebook, lane, inputs, sums)
    FOR_RATE(rate, CALL)
#undef CALL
    const float sum = reduce_tiles(parts, sums[0], sg, args.col_tiles, lane);
    if (sg == 0) {
        y[(group.y * 72 + group.x) * 32 + lane] =
            sum * float(scales[(expert * 72 + group.x) * 32 + lane]) * TRELLIS_GAIN;
    }
}

constant constexpr uint CLASSES = 5;
constant constexpr uint MAX_SHARED = 8 * TOP_K; // entries of the largest batch that shares

/// Entries of a few rows that share an expert.
struct Shared {
    uint count;
    uint entries[8];
};

/// Empties the lists that `share_experts` fills. Runs alongside `route`.
kernel void clear_shared(
    device uint* dispatch [[buffer(0)]], constant uint& row_tiles [[buffer(1)]],
    uint i [[thread_position_in_grid]])
{
    dispatch[i] = i % 3 == 0 ? row_tiles : i % 3 == 1 ? 0 : 1;
}

/// Groups the entries of a few rows by expert, one thread per entry, and sorts the groups into
/// classes by size. Every class has its own kernel and indirect dispatch.
kernel void share_experts(
    device const Route* routes [[buffer(0)]], device Shared* shared [[buffer(1)]],
    device atomic_uint* dispatch [[buffer(2)]], // threadgroup counts [class][3]
    constant uint& entries [[buffer(3)]], uint entry [[thread_position_in_grid]])
{
    const uint expert = routes[entry].expert;
    Shared out = {};
    for (uint e = 0; e < entries; ++e) {
        if (routes[e].expert != expert) continue;
        if (e < entry) return; // the first entry does it
        out.entries[out.count++] = e; // a row picks an expert only once
    }
    const uint kind = out.count <= 4 ? out.count - 1 : 4;
    const uint slot = atomic_fetch_add_explicit(&dispatch[kind * 3 + 1], 1, memory_order_relaxed);
    shared[kind * MAX_SHARED + slot] = out;
}

/// Expert products of up to 8 rows, laid out as in `expert_product`; one threadgroup per (32
/// outputs, group of entries). There is one kernel per class of group sizes, because a kernel
/// that contains several variants is slower in all of them. N = 8 stands for 5 to 8.
template <uint N>
kernel void expert_product_shared(
    device const uchar* payload [[buffer(0)]], device const uint4* meta [[buffer(1)]],
    device const half* scales [[buffer(2)]], device const half4* codebook [[buffer(3)]],
    device const half4* x [[buffer(4)]], device float* y [[buffer(5)]],
    constant ExpertArgs& args [[buffer(6)]], device const Route* routes [[buffer(7)]],
    device const Shared* shared [[buffer(8)]],
    uint2 group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    FIXED_ORDER
    threadgroup float parts[N][4][32];
    shared += (N <= 4 ? N - 1 : 4) * MAX_SHARED + group.y;
    const uint count = shared->count;
    const uint expert = routes[shared->entries[0]].expert;
    const uint4 m = meta[expert];
    const uint rate = args.down ? m.y : m.x;
    device const uchar* tile =
        payload + (args.down ? m.w : m.z) + (group.x * args.col_tiles + sg) * 576 * rate;
    device const half4* inputs[N];
    for (uint n = 0; n < N; ++n) {
        const uint entry = shared->entries[min(n, count - 1)];
        inputs[n] = x + (args.down ? entry : entry / TOP_K) * args.col_tiles * 144 + sg * 144;
    }
    float sums[N];
#define CALL(R) trellis_dot<R>(tile, codebook, lane, inputs, sums)
    FOR_RATE(rate, CALL)
#undef CALL
    for (uint n = 0; n < N; ++n) parts[n][sg][lane] = sums[n];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0) return;
    const float scale = scales[(expert * 72 + group.x) * 32 + lane];
    for (uint n = 0; n < count; ++n) {
        float sum = sums[n];
        for (uint g = 1; g < args.col_tiles; ++g) sum += parts[n][g][lane];
        y[(shared->entries[n] * 72 + group.x) * 32 + lane] = sum * scale * TRELLIS_GAIN;
    }
}
#define SHARED_KERNEL(N) \
    template [[host_name("expert_product_shared_" #N)]] kernel void expert_product_shared<N>( \
        device const uchar*, device const uint4*, device const half*, device const half4*, \
        device const half4*, device float*, constant ExpertArgs&, device const Route*, \
        device const Shared*, uint2, uint, uint);
SHARED_KERNEL(1) SHARED_KERNEL(2) SHARED_KERNEL(3) SHARED_KERNEL(4) SHARED_KERNEL(8)

/// One 32-output tile of an expert times ROWS consecutive inputs, on the matrix units.
template <uint RATE, int ROWS>
static void trellis_block(
    device const uchar* tiles, device const half4* codebook, uint col_tiles, uint lane,
    device half* x, device float* y, uint count, float scale, threadgroup half4* weights,
    threadgroup float* row_scales)
{
    constexpr int COLS = 64;
    using Product = TileProduct<ROWS, COLS>;
    typename Product::Op op;
    auto sums = op.template get_destination_cooperative_tensor<
        typename Product::Input, typename Product::Weights, float>();
    for (int i = 0; i < sums.get_capacity(); ++i) sums[i] = 0;
    typename Product::Weights tile_weights((threadgroup half*)weights, dextents<int, 2>(COLS, 32),
                                           array<int, 2>{1, COLS});
    row_scales[lane] = scale;
    const int width = col_tiles * 576;
    for (uint t = 0; t < col_tiles; ++t) {
        device const uchar* tile = tiles + t * 64 * RATE * CHUNKS;
        uint before = tile_history<RATE>(tile, lane);
        for (uint c = 0; c < CHUNKS; ++c) {
            threadgroup half4* row = weights + lane * (COLS / 4);
            decode_chunk<RATE>(tile + c * 64 * RATE, codebook, lane, before,
                               [&](uint i, thread const half4 (&v)[4]) {
                                   for (uint k = 0; k < 4; ++k) row[i + k] = v[k];
                               });
            simdgroup_barrier(mem_flags::mem_threadgroup);
            typename Product::Input input(x + (t * CHUNKS + c) * COLS, dextents<int, 2>(COLS, ROWS),
                                          array<int, 2>{1, width});
            op.run(input, tile_weights, sums);
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    for (int i = 0; i < sums.get_capacity(); ++i) {
        if (!sums.is_valid_element(i)) continue;
        const auto at = sums.get_multidimensional_index(i);
        if (uint(at[1]) < count) y[at[1] * HIDDEN + at[0]] = sums[i] * row_scales[at[0]];
    }
}

/// Expert products of work items with up to ROWS rows: one threadgroup per (32 outputs, item).
template <int ROWS>
kernel void expert_product_block(
    device const uchar* payload [[buffer(0)]], device const uint4* meta [[buffer(1)]],
    device const half* scales [[buffer(2)]], device const half4* codebook [[buffer(3)]],
    device half* x [[buffer(4)]], device float* y [[buffer(5)]],
    constant ExpertArgs& args [[buffer(6)]], device const WorkItem* items [[buffer(7)]],
    uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup half4 weights[32 * 16];
    threadgroup float row_scales[32];
    const WorkItem item = items[group.y];
    const uint4 m = meta[item.expert];
    const uint rate = args.down ? m.y : m.x;
    device const uchar* tiles =
        payload + (args.down ? m.w : m.z) + group.x * args.col_tiles * 576 * rate;
    x += item.first * args.col_tiles * 576;
    y += item.first * HIDDEN + group.x * 32;
    const float scale = scales[(item.expert * 72 + group.x) * 32 + lane] * TRELLIS_GAIN;
#define CALL(R) \
    trellis_block<R, ROWS>(tiles, codebook, args.col_tiles, lane, x, y, item.count, scale, weights, \
                           row_scales)
    FOR_RATE(rate, CALL)
#undef CALL
}
#define ITEM_KERNEL(ROWS) \
    template [[host_name("expert_product_block_" #ROWS)]] kernel void expert_product_block<ROWS>( \
        device const uchar*, device const uint4*, device const half*, device const half4*, \
        device half*, device float*, constant ExpertArgs&, device const WorkItem*, uint2, uint);
ITEM_KERNEL(8) ITEM_KERNEL(16) ITEM_KERNEL(32) ITEM_KERNEL(64)

/// Rate-8 tail of the LM head for N rows.
template <uint N>
kernel void head_tail(
    device const uchar* payload [[buffer(0)]], device const half* scales [[buffer(1)]],
    device const half4* codebook [[buffer(2)]], device const half4* x [[buffer(3)]],
    device float* y [[buffer(4)]], constant uint& stride [[buffer(5)]],
    uint row_tile [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    FIXED_ORDER
    threadgroup float parts[N][4][32];
    device const half4* inputs[N];
    for (uint n = 0; n < N; ++n) inputs[n] = x + n * HIDDEN4 + sg * 144;
    float sums[N];
    trellis_dot<8>(payload + (row_tile * 4 + sg) * 4608, codebook, lane, inputs, sums);
    for (uint n = 0; n < N; ++n) parts[n][sg][lane] = sums[n];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0) return;
    const float scale = scales[row_tile * 32 + lane];
    for (uint n = 0; n < N; ++n) {
        float sum = sums[n];
        for (uint g = 1; g < 4; ++g) sum += parts[n][g][lane];
        y[n * stride + row_tile * 32 + lane] = sum * scale * TRELLIS_GAIN;
    }
}
#define TAIL_KERNEL(N) \
    template [[host_name("head_tail_" #N)]] kernel void head_tail<N>( \
        device const uchar*, device const half*, device const half4*, device const half4*, \
        device float*, constant uint&, uint, uint, uint);
TAIL_KERNEL(1) TAIL_KERNEL(2) TAIL_KERNEL(3) TAIL_KERNEL(4)
TAIL_KERNEL(5) TAIL_KERNEL(6) TAIL_KERNEL(7) TAIL_KERNEL(8)

struct GatherArgs {
    float cap;
    uint vocab;
    uint tier_ends[3]; // head rows are stored tier by tier, each tier for all inputs
    uint inputs;
};

/// Head rows to token order, with the final soft cap.
kernel void gather_logits(
    device const float* rows [[buffer(0)]], device const uint* row_of_token [[buffer(1)]],
    device float* logits [[buffer(2)]], constant GatherArgs& args [[buffer(3)]],
    uint2 pos [[thread_position_in_grid]]) // (token, input)
{
    const uint row = row_of_token[pos.x];
    uint first = 0, end = args.vocab;
    for (uint t = 0; t < 3; ++t) {
        if (row >= args.tier_ends[t]) first = args.tier_ends[t];
        else end = min(end, args.tier_ends[t]);
    }
    const uint at = first * args.inputs + pos.y * (end - first) + row - first;
    logits[pos.y * args.vocab + pos.x] = tanh(rows[at] / args.cap) * args.cap;
}
