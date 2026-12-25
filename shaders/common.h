#pragma once
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

constant constexpr uint HIDDEN = 2304;
constant constexpr uint HIDDEN4 = HIDDEN / 4;
constant constexpr uint HEADS = 24;
constant constexpr uint KV_HEADS = 8;
constant constexpr uint HEAD_DIM = 128;
constant constexpr uint ATTN = HEADS * HEAD_DIM;
constant constexpr uint KV_DIM = KV_HEADS * HEAD_DIM;
constant constexpr uint D_REL = 16;
constant constexpr uint REL_EXTENT = 1024;
constant constexpr uint FFN = 1152;
constant constexpr uint EXPERTS = 128;
constant constexpr uint TOP_K = 8;
constant constexpr float NORM_EPS = 1e-6f;

/// Goes first in functions whose result must not depend on how many rows they handle at once:
/// without it, the compiler may order the sums of each variant differently.
#define FIXED_ORDER _Pragma("METAL fp math_mode(safe)")

/// One routed expert of one row; entry index = row * TOP_K + rank.
struct Route {
    uint expert;
    float weight;
    uint position; // where the expert stage keeps this entry's vectors
};

static inline float hsum(float4 v) { return v.x + v.y + v.z + v.w; }

/// Factor that shrinks a vector of squared norm `ss` to at most `threshold`.
static inline float clip_scale(float ss, float threshold) {
    return min(threshold / (sqrt(ss) + 1e-6f), 1.0f);
}

/// Accumulates sums += X W^T on the GPU's matrix units, for ROWS inputs and the 32 matrix rows
/// whose current COLS columns sit in threadgroup memory. Runs on exactly one SIMD group.
template <int ROWS, int COLS>
struct TileProduct {
    using Input = metal::tensor<device half, dextents<int, 2>, tensor_inline>;
    using Weights = metal::tensor<threadgroup half, dextents<int, 2>, tensor_inline>;
    static constant constexpr auto DESC = mpp::tensor_ops::matmul2d_descriptor(
        ROWS, 32, COLS, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    using Op = mpp::tensor_ops::matmul2d<DESC, metal::execution_simdgroup>;
};
