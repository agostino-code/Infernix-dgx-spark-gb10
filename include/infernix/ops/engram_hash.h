#pragma once

#include "core/tensor.h"

#include <cstdint>

namespace infernix::ops {

/**
 * DeepSeek-V4.1 Engram n-gram hash (design §4; ds41_ref.py `EngramHash.__call__`). With the
 * compressed token map c[i] = token_map[ids[i]] and, for token position t, the shift tokens
 *
 *     tok[j] = (t >= j) ? c[t - j] : pad,      prod[j] = tok[j] * multipliers[j, layer]   (I64 wrap)
 *     rolling_i = prod[0] ^ ... ^ prod[i]      (i = 1 .. orders-1)
 *     out[(i-1)*heads + h, t] = offsets[(i-1)*heads + h, layer]
 *                               + (rolling_i mod primes[h, i-1, layer])   // non-negative remainder
 *
 * ids is I32 [T] (raw token ids); token_map I32 [vocab]; multipliers I64 [orders, layers]; primes
 * I64 [heads, orders-1, layers]; offsets I64 [heads*(orders-1), layers]; out I64
 * [heads*(orders-1), T]. layer selects the Engram layer's row (0 or 1). orders >= 2; heads >= 1;
 * layers >= 1; layer in [0, layers). The arithmetic is exact integer arithmetic (I64 wraparound
 * as in torch), so the test is exact.
 */
void engram_hash(const Tensor& ids, const Tensor& token_map, const Tensor& multipliers,
                 const Tensor& primes, const Tensor& offsets, Tensor& out, std::int32_t layer,
                 std::int32_t orders, std::int32_t heads, std::int32_t layers,
                 std::int64_t pad);

}  // namespace infernix::ops
