#pragma once

// infernix::ops - DeepSeek-V4.1 Engram table-row decode kernel (ds41_ref.py Engram.rows):
// out[i, r, t] = bf16(e4m3(codes[gid, i]) * 2^(scales[gid, i/32] - 127)).
// One block (256 threads, i = threadIdx.x) per (row r, token t).

#include "ops/kernel/vq_ds41_common.cuh"

#include <cuda_bf16.h>

#include <cstdint>

namespace infernix::ops {

__global__ void engram_lookup_kernel(const std::int64_t* __restrict__ ids,
                                     const unsigned char* __restrict__ codes,
                                     const unsigned char* __restrict__ scales,
                                     __nv_bfloat16* __restrict__ out, std::int32_t rows,
                                     std::int32_t columns) {
    const int i = static_cast<int>(threadIdx.x);
    const int r = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    if (r >= rows || t >= columns) return;
    const std::int64_t gid = ids[static_cast<std::int64_t>(r) + static_cast<std::int64_t>(rows) * t];
    const unsigned char code = codes[gid * 256 + i];
    const unsigned char sc = scales[gid * 8 + (i >> 5)];
    const float scale = sc == 0xFF ? __int_as_float(0x7FC00000)
                                   : ldexpf(1.0f, static_cast<int>(sc) - 127);
    const float value = vq_ds41_detail::e4m3fn_decode(code) * scale;
    out[static_cast<std::int64_t>(i) +
        static_cast<std::int64_t>(256) * (static_cast<std::int64_t>(r) +
                                          static_cast<std::int64_t>(rows) * t)] =
        __float2bfloat16_rn(value);
}

}  // namespace infernix::ops
