// infernix::ops - DeepSeek-V4.1 MoE router wrapper: validation and launcher dispatch
// (ds41_ref.py Layer.moe).
#include "infernix/ops/moe_router.h"

#include "ops/launcher/moe_router.h"

#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace infernix::ops {

void moe_router(const Tensor& x, const Tensor& gate, const Tensor& bias, Tensor& idx, Tensor& wt,
                std::int32_t experts, std::int32_t topk, float route_scale, WorkspaceArena& workspace) {
    if (experts <= 0 || topk <= 0 || topk > experts) {
        throw std::invalid_argument("moe_router: experts/topk out of range");
    }
    if (experts % 32 != 0 || experts > 1024) {
        throw std::invalid_argument("moe_router: experts must be a multiple of 32 and <= 1024");
    }
    if (!std::isfinite(route_scale)) {
        throw std::invalid_argument("moe_router: route_scale must be finite");
    }
    if (x.data == nullptr || x.dtype != DType::BF16 || x.ne[2] != 1 || x.ne[3] != 1 ||
        !x.is_contiguous() || x.ne[0] <= 0 || x.ne[1] <= 0) {
        throw std::invalid_argument("moe_router: x must be contiguous BF16 [K, T]");
    }
    const std::int32_t k = x.ne[0];
    const std::int32_t columns = x.ne[1];
    if (gate.data == nullptr || gate.dtype != DType::BF16 || gate.ne[0] != k ||
        gate.ne[1] != experts || gate.ne[2] != 1 || gate.ne[3] != 1 || !gate.is_contiguous()) {
        throw std::invalid_argument("moe_router: gate must be contiguous BF16 [K, experts]");
    }
    if (bias.data == nullptr || bias.dtype != DType::FP32 || bias.ne[0] != experts ||
        bias.ne[1] != 1 || bias.ne[2] != 1 || bias.ne[3] != 1 || !bias.is_contiguous()) {
        throw std::invalid_argument("moe_router: bias must be contiguous FP32 [experts]");
    }
    if (idx.data == nullptr || idx.dtype != DType::I32 || idx.ne[0] != topk ||
        idx.ne[1] != columns || idx.ne[2] != 1 || idx.ne[3] != 1 || !idx.is_contiguous()) {
        throw std::invalid_argument("moe_router: idx must be contiguous I32 [topk, T]");
    }
    if (wt.data == nullptr || wt.dtype != DType::FP32 || wt.ne[0] != topk ||
        wt.ne[1] != columns || wt.ne[2] != 1 || wt.ne[3] != 1 || !wt.is_contiguous()) {
        throw std::invalid_argument("moe_router: wt must be contiguous FP32 [topk, T]");
    }
    auto scope = workspace.scope();
    Tensor scores = workspace.alloc(DType::FP32, {experts, x.ne[1]});
    detail::moe_router_launch(x, gate, bias, idx, wt, scores, experts, topk, route_scale, 0, nullptr);
}

}  // namespace infernix::ops
