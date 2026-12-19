#pragma once

// infernix::ops - DeepSeek-V4.1 DQVL v3 expert-matrix decode kernel (tools/artifact/codecs/
// vq_ds41.py, ds41_vq_format.py). One thread per (row r, index k): unpack the 12-bit index (and
// the 13th-bit plane bit), look the 8-byte E4M3 codeword up in the layer codebook, decode it,
// multiply by the row's f16 gain in f32 and round once to BF16.
// Layout: out [cols, rows]: out[8k + d + cols * r].

#include "ops/kernel/vq_ds41_common.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>

namespace infernix::ops {

// The E4M3FN decode and header reads live in ops/kernel/vq_ds41_common.cuh.

__global__ void vq_ds41_dequant_kernel(const unsigned char* __restrict__ blob,
                                       __nv_bfloat16* __restrict__ out, int expert, int matrix,
                                       int rows, int cols) {
    const int total = rows * (cols / 8);
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= total) return;
    const int r = i / (cols / 8);
    const int k = i - r * (cols / 8);

    // The payload offset of (expert, matrix) from the blob's slot table.
    const std::uint64_t payload_off =
        vq_ds41_detail::read_u64(blob + 16 + 24 * expert + 8 * matrix);
    const unsigned char* p = blob + payload_off;
    const int rows_h = static_cast<int>(vq_ds41_detail::read_u32(p + 8));
    const int cols_h = static_cast<int>(vq_ds41_detail::read_u32(p + 12));
    const std::uint32_t flags = vq_ds41_detail::read_u32(p + 16);
    const std::uint64_t cb_off = vq_ds41_detail::read_u64(p + 24);
    (void)rows_h;
    (void)cols_h;
    const int nidx = cols / 8;
    const int mrow = (12 * nidx + 7) / 8;
    const bool has_plane = (flags & 2U) != 0;
    const int prow = has_plane ? (nidx + 7) / 8 : 0;
    const unsigned char* gains = p + 32;
    const unsigned char* main = gains + 2 * rows;
    const unsigned char* plane = main + rows * mrow;

    // The 12-bit index k of row r (LSB-first bit stream: offset 12k).
    const int bit = 12 * k;
    const unsigned char* mrow_p = main + static_cast<std::int64_t>(r) * mrow;
    const std::uint32_t word = static_cast<std::uint32_t>(mrow_p[bit / 8]) |
                               (static_cast<std::uint32_t>(mrow_p[bit / 8 + 1]) << 8);
    std::uint32_t idx = (word >> (bit % 8)) & 0xFFFU;
    if (has_plane) {
        const unsigned char* prow_p = plane + static_cast<std::int64_t>(r) * prow;
        idx |= static_cast<std::uint32_t>((prow_p[k / 8] >> (k % 8)) & 1U) << 12;
    }
    const unsigned char* codeword = blob + cb_off + 8 * idx;
    __half_raw gh;
    gh.x = static_cast<unsigned short>(gains[2 * r] | (gains[2 * r + 1] << 8));
    const float gain = __half2float(__half(gh));
    for (int d = 0; d < 8; ++d) {
        const float v = vq_ds41_detail::e4m3fn_decode(codeword[d]) * gain;  // f32 multiply
        out[8 * k + d + static_cast<std::int64_t>(cols) * r] = __float2bfloat16_rn(v);
    }
}

}  // namespace infernix::ops
