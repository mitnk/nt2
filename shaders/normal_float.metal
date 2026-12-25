// Products with the scalar-quantized (NF3 / NF4 / NF5) matrices. See codec.rs for the layouts.
#include "common.h"

/// Two NF4 levels per byte, low nibble first.
struct Nf4Pairs {
    half2 pairs[256];
    constexpr Nf4Pairs() : pairs() {
        const half half_levels[8] = {0.12841796875h, 0.387939453125h, 0.65673828125h,
                                     0.9423828125h, 1.255859375h, 1.6181640625h,
                                     2.068359375h, 2.732421875h};
        for (int i = 0; i < 256; ++i) {
            const int a = i & 15, b = i >> 4;
            pairs[i] = half2(a < 8 ? -half_levels[7 - a] : half_levels[a - 8],
                             b < 8 ? -half_levels[7 - b] : half_levels[b - 8]);
        }
    }
};
constant constexpr Nf4Pairs NF4 = Nf4Pairs();
constant half NF3[8] = {-2.15234375h, -1.34375h, -0.755859375h, -0.2451171875h,
                        0.2451171875h, 0.755859375h, 1.34375h, 2.15234375h};
constant half NF5[32] = {
    -3.26171875h, -2.69140625h, -2.318359375h, -2.029296875h, -1.7880859375h, -1.5771484375h,
    -1.3876953125h, -1.212890625h, -1.0498046875h, -0.8955078125h, -0.748046875h, -0.60546875h,
    -0.46728515625h, -0.331787109375h, -0.1983642578125h, -0.06597900390625h,
    0.06597900390625h, 0.1983642578125h, 0.331787109375h, 0.46728515625h, 0.60546875h,
    0.748046875h, 0.8955078125h, 1.0498046875h, 1.212890625h, 1.3876953125h, 1.5771484375h,
    1.7880859375h, 2.029296875h, 2.318359375h, 2.69140625h, 3.26171875h};

struct Nf4 {
    static constant constexpr uint COLS = 128, TILE_BYTES = 2048;
    /// Columns [16 q, 16 q + 16) as four half4.
    static void load(device const uchar* tile, uint lane, uint q, thread half4 (&w)[8]) {
        const uint4 words = ((device const uint4*)tile)[q * 32 + lane];
        for (uint i = 0; i < 4; ++i) {
            const uchar4 v = as_type<uchar4>(words[i]);
            w[i * 2] = half4(NF4.pairs[v.x], NF4.pairs[v.y]);
            w[i * 2 + 1] = half4(NF4.pairs[v.z], NF4.pairs[v.w]);
        }
    }
};

struct Nf5 {
    static constant constexpr uint COLS = 64, TILE_BYTES = 1280;
    static void load(device const uchar* tile, uint lane, uint q, thread half4 (&w)[8]) {
        const uint4 words = ((device const uint4*)tile)[q * 32 + lane];
        const uint high = ((device const uint2*)(tile + 1024))[lane][q];
        for (uint i = 0; i < 4; ++i) {
            const uint v = words[i], h = high >> (i * 8);
            half t[8];
            for (uint n = 0; n < 8; ++n) t[n] = NF5[((v >> (4 * n)) & 15) | (((h >> n) & 1) << 4)];
            w[i * 2] = half4(t[0], t[1], t[2], t[3]);
            w[i * 2 + 1] = half4(t[4], t[5], t[6], t[7]);
        }
    }
};

struct Nf3 {
    static constant constexpr uint COLS = 128, TILE_BYTES = 1536;
    static void load(device const uchar* tile, uint lane, uint q, thread half4 (&w)[8]) {
        // 32 columns per call: half a uint4 of low pairs and one word of high bits.
        const uint4 words = ((device const uint4*)tile)[(q >> 1) * 32 + lane];
        const uint high = ((device const uint4*)(tile + 1024))[lane][q];
        for (uint i = 0; i < 2; ++i) {
            const uint v = words[(q & 1) * 2 + i], h = high >> (i * 16);
            half t[16];
            for (uint n = 0; n < 16; ++n) t[n] = NF3[((v >> (2 * n)) & 3) | (((h >> n) & 1) << 2)];
            for (uint j = 0; j < 4; ++j) {
                w[i * 4 + j] = half4(t[j * 4], t[j * 4 + 1], t[j * 4 + 2], t[j * 4 + 3]);
            }
        }
    }
};

/// y[row][o] = W[o] . x[row] for N rows. Each threadgroup covers 32 outputs; its SIMD groups
/// split the columns so that short matrices still fill the GPU. Weights are read once for all
/// rows, and every row gets exactly the result it would get alone.
template <typename F, uint N>
kernel void nf_product(
    device const uchar* payload [[buffer(0)]],
    device const half* scales [[buffer(1)]],
    device const half4* x [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant uint2& dims [[buffer(4)]], // (columns, outputs)
    uint row_tile [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint groups [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    FIXED_ORDER
    threadgroup float parts[8][N][32];
    const uint tiles = dims.x / F::COLS, cols4 = dims.x / 4;
    constexpr bool SHARE = N >= 3;
    float sum[N] = {};
    for (uint g = sg; g < tiles; g += groups) {
        const uint tile = row_tile * tiles + g;
        half4 acc[N] = {}, xs[N];
        // Every lane needs all of these inputs. For several rows, sharing them between the lanes
        // is faster than loading them in each.
        for (uint n = 0; n < N && SHARE; ++n) {
            const uint i = min(lane, F::COLS / 4 - 1);
            xs[n] = x[n * cols4 + g * (F::COLS / 4) + i];
        }
#pragma unroll
        for (uint q = 0; q < F::COLS / 32; ++q) {
            half4 w[8];
            F::load(payload + tile * F::TILE_BYTES, lane, q, w);
#pragma unroll
            for (uint n = 0; n < N; ++n) {
#pragma unroll
                for (uint i = 0; i < 8; ++i) {
                    const uint at = q * 8 + i;
                    const half4 xi = SHARE ? simd_broadcast(xs[n], ushort(at))
                                           : x[n * cols4 + g * (F::COLS / 4) + at];
                    acc[n] = fma(w[i], xi, acc[n]);
                }
            }
        }
        const half scale = scales[tile * 32 + lane];
        for (uint n = 0; n < N; ++n) sum[n] = fma(hsum(float4(acc[n])), float(scale), sum[n]);
    }
    if (groups > 1) {
        for (uint n = 0; n < N; ++n) parts[sg][n][lane] = sum[n];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg != 0) return;
        for (uint n = 0; n < N; ++n) {
            for (uint g = 1; g < groups; ++g) sum[n] += parts[g][n][lane];
        }
    }
    for (uint n = 0; n < N; ++n) y[n * dims.y + row_tile * 32 + lane] = sum[n];
}

/// Same product for blocks of 32 rows. A partial last block reads and writes whole scratch rows.
template <typename F>
kernel void nf_product_block(
    device const uchar* payload [[buffer(0)]],
    device const half* scales [[buffer(1)]],
    device half* x [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant uint2& dims [[buffer(4)]], // (columns, outputs)
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr int COLS = 64;
    using Product = TileProduct<32, COLS>;
    threadgroup half4 weights[32][COLS / 4];
    typename Product::Op op;
    auto sums = op.template get_destination_cooperative_tensor<
        typename Product::Input, typename Product::Weights, float>();
    for (int i = 0; i < sums.get_capacity(); ++i) sums[i] = 0;
    typename Product::Weights tile_weights((threadgroup half*)weights, dextents<int, 2>(COLS, 32),
                                           array<int, 2>{1, COLS});
    const uint tiles = dims.x / F::COLS;
    x += group.y * 32 * dims.x;
    for (uint c = 0; c < dims.x; c += COLS) {
        const uint tile = group.x * tiles + c / F::COLS;
        const half scale = scales[tile * 32 + lane];
        for (uint q = 0; q < 2; ++q) {
            half4 w[8];
            F::load(payload + tile * F::TILE_BYTES, lane, (c % F::COLS) / 32 + q, w);
            for (uint i = 0; i < 8; ++i) weights[lane][q * 8 + i] = w[i] * scale;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        typename Product::Input input(x + c, dextents<int, 2>(COLS, 32),
                                      array<int, 2>{1, int(dims.x)});
        op.run(input, tile_weights, sums);
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (int i = 0; i < sums.get_capacity(); ++i) {
        if (!sums.is_valid_element(i)) continue;
        const auto at = sums.get_multidimensional_index(i);
        y[(group.y * 32 + at[1]) * dims.y + group.x * 32 + at[0]] = sums[i];
    }
}

#define NF_KERNEL(F, N) \
    template [[host_name(#F "_" #N)]] kernel void nf_product<F, N>( \
        device const uchar*, device const half*, device const half4*, device float*, \
        constant uint2&, uint, uint, uint, uint);
#define NF_KERNELS(F) \
    NF_KERNEL(F, 1) NF_KERNEL(F, 2) NF_KERNEL(F, 3) NF_KERNEL(F, 4) \
    NF_KERNEL(F, 5) NF_KERNEL(F, 6) NF_KERNEL(F, 7) NF_KERNEL(F, 8)
#define NF_BLOCK_KERNEL(F) \
    template [[host_name(#F "_block")]] kernel void nf_product_block<F>( \
        device const uchar*, device const half*, device half*, device float*, \
        constant uint2&, uint2, uint);
NF_KERNELS(Nf3)
NF_KERNELS(Nf4)
NF_KERNELS(Nf5)
NF_BLOCK_KERNEL(Nf4)
NF_BLOCK_KERNEL(Nf5)
