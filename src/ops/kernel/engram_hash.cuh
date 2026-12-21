#pragma once

// infernix::ops - DeepSeek-V4.1 Engram n-gram hash kernel (ds41_ref.py EngramHash.__call__).
// One thread per token: the compressed token ids of the shifts, the I64 products, the running
// XOR and the per-head remainders, written at the offsets. Layouts: ids I32 [T]; token_map I32
// [vocab]; multipliers I64 [orders, layers] (j + orders*layer); primes I64 [heads, orders-1,
// layers] (h + heads*((i-1) + (orders-1)*layer)); offsets I64 [nb, layers] (k + nb*layer);
// out I64 [nb, T] (k + nb*t), nb = heads*(orders-1).

#include <cstdint>

namespace infernix::ops {

__global__ void engram_hash_kernel(const std::int32_t* __restrict__ ids,
                                   const std::int32_t* __restrict__ token_map,
                                   const std::int64_t* __restrict__ multipliers,
                                   const std::int64_t* __restrict__ primes,
                                   const std::int64_t* __restrict__ offsets,
                                   std::int64_t* __restrict__ out, std::int32_t columns,
                                   std::int32_t layer, std::int32_t orders, std::int32_t heads,
                                   std::int32_t layers, std::int64_t pad) {
    const int t = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (t >= columns) return;
    std::int64_t prod[16];
    for (int j = 0; j < orders; ++j) {
        const std::int64_t tok = t >= j ? static_cast<std::int64_t>(token_map[ids[t - j]]) : pad;
        const std::int64_t mult = multipliers[j + orders * layer];
        prod[j] = static_cast<std::int64_t>(
            static_cast<std::uint64_t>(tok) * static_cast<std::uint64_t>(mult));  // I64 wrap
    }
    const int nb = heads * (orders - 1);
    std::int64_t rolling = prod[0];
    for (int i = 1; i < orders; ++i) {
        rolling = static_cast<std::int64_t>(static_cast<std::uint64_t>(rolling) ^
                                            static_cast<std::uint64_t>(prod[i]));
        for (int h = 0; h < heads; ++h) {
            const std::int64_t p = primes[h + heads * ((i - 1) + (orders - 1) * layer)];
            std::int64_t r = p != 0 ? rolling % p : 0;
            if (r < 0) r += p;  // torch's remainder sign follows the positive divisor
            const int k = (i - 1) * heads + h;
            out[static_cast<std::int64_t>(k) + static_cast<std::int64_t>(nb) * t] =
                offsets[k + nb * layer] + r;
        }
    }
}

}  // namespace infernix::ops
