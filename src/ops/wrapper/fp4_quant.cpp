// infernix::ops - DeepSeek-V4.1 FP4 activation quantize/dequantize wrapper (ds41_ref.py fp4_quant).
#include "infernix/ops/fp4_quant.h"

#include "ops/launcher/fp4_quant.h"

#include <cstdint>
#include <stdexcept>

namespace infernix::ops {

void fp4_quant(const Tensor& x, Tensor& out, std::int32_t block, Fp4Scale scale) {
    if (block != 16 && block != 32) {
        throw std::invalid_argument("fp4_quant: block must be 16 (compressed KV) or 32 (indexer)");
    }
    if (x.data == nullptr || x.dtype != DType::BF16 || x.ne[2] != 1 || x.ne[3] != 1 ||
        !x.is_contiguous() || x.ne[0] <= 0 || x.ne[1] <= 0) {
        throw std::invalid_argument("fp4_quant: x must be contiguous BF16 [K, T] with K, T > 0");
    }
    if (x.ne[0] % block != 0) {
        throw std::invalid_argument("fp4_quant: K must be a multiple of the block");
    }
    if (out.data == nullptr || out.dtype != DType::BF16 || out.ne[0] != x.ne[0] ||
        out.ne[1] != x.ne[1] || out.ne[2] != 1 || out.ne[3] != 1 || !out.is_contiguous()) {
        throw std::invalid_argument("fp4_quant: out must be contiguous BF16 [K, T] matching x");
    }
    detail::fp4_quant_launch(x, out, block, scale == Fp4Scale::E4m3PerBlock, 0, nullptr);
}

}  // namespace infernix::ops
