#pragma once

// infernix::ops - DeepSeek-V4.1 token embedding from a ggml_rows_v1 Q4_K table: the ggml Q4_K
// block decode (d_f16 * sub * code - dmin_f16 * min_sub) of the selected rows into BF16 columns.
// One block per token; a thread decodes one 8-value chunk of the block (chunk<GGML_Q4_K>).

#include "ops/ggml/ggml_exact.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>

namespace infernix::ops {

namespace embedding_q4k_detail {

__device__ __forceinline__ float f16_bits_to_float(std::uint16_t bits) {
    __half_raw h;
    h.x = bits;
    return __half2float(__half(h));
}

}  // namespace embedding_q4k_detail

__global__ void embedding_q4k_kernel(const std::int32_t* __restrict__ ids,
                                     const unsigned char* __restrict__ table,
                                     __nv_bfloat16* __restrict__ out, std::int32_t dim,
                                     std::int32_t columns) {
    constexpr int kBlockBytes = 144;   // one Q4_K block of 256 values
    const int t = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (t >= columns) return;
    const int blocks = dim / 256;
    const int chunks = blocks * 32;
    const unsigned char* row = table + static_cast<std::int64_t>(ids[t]) * blocks * kBlockBytes;
    for (int c = tid; c < chunks; c += static_cast<int>(blockDim.x)) {
        const int b = c / 32, part = c % 32;
        const infernix::ggml::Chunk ch =
            infernix::ggml::chunk<QType::GGML_Q4_K>(row + static_cast<std::int64_t>(b) * kBlockBytes, part);
        const float d = embedding_q4k_detail::f16_bits_to_float(ch.d);
        const float dmin = embedding_q4k_detail::f16_bits_to_float(ch.dmin);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float value = d * static_cast<float>(ch.sub) * static_cast<float>(ch.code[j]) -
                                dmin * static_cast<float>(ch.min_sub);
            out[static_cast<std::int64_t>(8 * c + j) + static_cast<std::int64_t>(dim) * t] =
                __float2bfloat16_rn(value);
        }
    }
}

}  // namespace infernix::ops
