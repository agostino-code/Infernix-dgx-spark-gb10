#pragma once

// Shared helpers for the fused and tensor-core routes of hyper_connection_mix. Private to the Op.

#include "ops/hyper_connection/hyper_connection_mix_fused.h"

#include "ops/common/math.cuh"
#include "ops/common/memory.cuh"

#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>
#include <stdexcept>
#include <string>

namespace infernix::ops::detail::hc_mix {

namespace cg = cooperative_groups;
using bf16   = __nv_bfloat16;

inline constexpr int kStreams = 4;
constexpr bool registered_hidden(int hidden) noexcept { return hidden == 2560 || hidden == 2048; }

inline void check_launch(cudaError_t error, const char* what) {
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string("hyper_connection_mix ") + what + ": " + cudaGetErrorString(error));
    }
}

__device__ __forceinline__ float sigmoidf(float x) { return 1.0F / (1.0F + expf(-x)); }

__device__ __forceinline__ float norm_value(bf16 w) { return __bfloat162float(w); }
__device__ __forceinline__ float norm_value(float w) { return w; }

__device__ __forceinline__ void bf16x8_bits_to_floats(const uint4& bits, float (&v)[8]) {
    const float2 a = bf16x2_bits_to_float2(bits.x), b = bf16x2_bits_to_float2(bits.y);
    const float2 c = bf16x2_bits_to_float2(bits.z), d = bf16x2_bits_to_float2(bits.w);
    v[0] = a.x, v[1] = a.y, v[2] = b.x, v[3] = b.y, v[4] = c.x, v[5] = c.y, v[6] = d.x, v[7] = d.y;
}

template <class Norm>
struct NormGroup;

template <>
struct NormGroup<bf16> {
    uint4 bits;
    __device__ static NormGroup load(const bf16* p) { return {load_ldg<uint4>(p)}; }
    __device__ static NormGroup zero() { return {make_uint4(0U, 0U, 0U, 0U)}; }
    __device__ void floats(float (&w)[8]) const { bf16x8_bits_to_floats(bits, w); }
};

template <>
struct NormGroup<float> {
    float4 low, high;
    __device__ static NormGroup load(const float* p) { return {load_ldg<float4>(p), load_ldg<float4>(p + 4)}; }
    __device__ static NormGroup zero() { return {make_float4(0.F, 0.F, 0.F, 0.F), make_float4(0.F, 0.F, 0.F, 0.F)}; }
    __device__ void floats(float (&w)[8]) const {
        w[0] = low.x, w[1] = low.y, w[2] = low.z, w[3] = low.w, w[4] = high.x, w[5] = high.y, w[6] = high.z,
        w[7] = high.w;
    }
};

__device__ __forceinline__ float half_bits_to_float(std::uint16_t bits) {
    return __half2float(__ushort_as_half(static_cast<unsigned short>(bits)));
}

inline bool q8_rowsplit(const Weight& w) noexcept {
    return w.qtype == QType::Q8_G32_FP16 && w.layout == QuantLayout::RowSplit && w.qdata != nullptr &&
           w.scales != nullptr && w.padded_shape[1] % 128 == 0 && w.padded_shape[1] >= w.k;
}

inline bool bf16_p12(const Weight& w) noexcept {
    return w.qtype == QType::BF16_P12 && w.layout == QuantLayout::P12Rows && w.qdata != nullptr && w.qhigh != nullptr &&
           w.scales != nullptr && w.escapes != nullptr && w.k % 8 == 0;
}

} // namespace infernix::ops::detail::hc_mix
