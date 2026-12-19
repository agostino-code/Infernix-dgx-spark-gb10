#pragma once

#include "core/tensor.h"

#include <cstdint>

namespace infernix::ops {

enum class Fp4Scale : std::uint8_t {
    E8m0PerBlock = 0,  // indexer query/keys: scale = pow2_ceil(amax / 6)
    E4m3PerBlock = 1,  // compressed KV: scale = e4m3(amax / 6)
};

/**
 * DeepSeek-V4.1 FP4 activation quantize/dequantize (ds41_ref.py `fp4_quant`): a round-trip
 * e2m1 quantisation with one scale per contiguous block of K features.
 *
 *   amax        = max |x| over the block
 *   s           = e8m0: pow2_ceil(amax_clamped / 6);   e4m3: e4m3(amax_clamped / 6)
 *   out[k, t]   = fp4_round(clamp(x[k, t] / s, -6, 6), ties to even) * s     (BF16)
 *
 * x and out are BF16 [K, T] (K fastest; K is a multiple of block); block is 16 (compressed KV) or
 * 32 (indexer). The e8m0 amax floor is 6 * 2^-126, the e4m3 one 6 * 2^-9. The output is exact: the
 * E2M1 grid times a power-of-two or E4M3 scale is BF16-representable; the oracle is that grid in
 * exact arithmetic.
 */
void fp4_quant(const Tensor& x, Tensor& out, std::int32_t block, Fp4Scale scale);

}  // namespace infernix::ops
