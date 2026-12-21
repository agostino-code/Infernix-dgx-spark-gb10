// infernix::ops - DeepSeek-V4.1 MX8 activation quantization wrapper: validation and launcher
// dispatch (ds41_ref.py `act_quant`).
#include "infernix/ops/act_quant.h"

#include "ops/launcher/act_quant.h"

#include <cstdint>
#include <stdexcept>

namespace infernix::ops {

void act_quant(const Tensor& x, Tensor& out, std::int32_t block) {
    if (block != 32) {
        throw std::invalid_argument("act_quant: block must be 32 (the DeepSeek-V4.1 MX8 geometry)");
    }
    if (x.data == nullptr || x.dtype != DType::BF16 || x.ne[2] != 1 || x.ne[3] != 1 ||
        !x.is_contiguous() || x.ne[0] <= 0 || x.ne[1] <= 0) {
        throw std::invalid_argument("act_quant: x must be contiguous BF16 [K, T] with K, T > 0");
    }
    if (x.ne[0] % block != 0) {
        throw std::invalid_argument("act_quant: x K must be a multiple of the block");
    }
    if (out.data == nullptr || out.dtype != DType::BF16 || out.ne[0] != x.ne[0] ||
        out.ne[1] != x.ne[1] || out.ne[2] != 1 || out.ne[3] != 1 || !out.is_contiguous()) {
        throw std::invalid_argument("act_quant: out must be contiguous BF16 [K, T] matching x");
    }
    detail::act_quant_launch(x, out, block, 0, nullptr);
}

}  // namespace infernix::ops
