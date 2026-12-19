// infernix::ops - DeepSeek-V4.1 routed-experts VQ wrapper: validation and launcher dispatch
// (ds41_ref.py Layer.moe).
#include "infernix/ops/moe_experts_vq.h"

#include "ops/launcher/moe_experts_vq.h"

#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace infernix::ops {
namespace {
constexpr std::int32_t kHidden = 5120;
constexpr std::int32_t kInter = 2304;
}  // namespace

void moe_experts_vq(const Tensor& xq, const Tensor& idx, const Tensor& wt, const Weight& blob,
                    Tensor& out, std::int32_t topk, float swiglu_limit, WorkspaceArena& workspace) {
    if (topk <= 0) {
        throw std::invalid_argument("moe_experts_vq: topk must be positive");
    }
    if (!(swiglu_limit > 0.0f) || !std::isfinite(swiglu_limit)) {
        throw std::invalid_argument("moe_experts_vq: swiglu_limit must be positive and finite");
    }
    if (xq.data == nullptr || xq.dtype != DType::BF16 || xq.ne[0] != kHidden || xq.ne[1] <= 0 ||
        xq.ne[2] != 1 || xq.ne[3] != 1 || !xq.is_contiguous()) {
        throw std::invalid_argument("moe_experts_vq: xq must be contiguous BF16 [5120, T]");
    }
    const std::int32_t columns = xq.ne[1];
    if (out.data == nullptr || out.dtype != DType::BF16 || out.ne[0] != kHidden ||
        out.ne[1] != columns || out.ne[2] != 1 || out.ne[3] != 1 || !out.is_contiguous()) {
        throw std::invalid_argument("moe_experts_vq: out must be contiguous BF16 [5120, T]");
    }
    if (idx.data == nullptr || idx.dtype != DType::I32 || idx.ne[0] != topk ||
        idx.ne[1] != columns || idx.ne[2] != 1 || idx.ne[3] != 1 || !idx.is_contiguous()) {
        throw std::invalid_argument("moe_experts_vq: idx must be contiguous I32 [topk, T]");
    }
    if (wt.data == nullptr || wt.dtype != DType::FP32 || wt.ne[0] != topk ||
        wt.ne[1] != columns || wt.ne[2] != 1 || wt.ne[3] != 1 || !wt.is_contiguous()) {
        throw std::invalid_argument("moe_experts_vq: wt must be contiguous FP32 [topk, T]");
    }
    if (blob.qtype != QType::VQ_DS41 || blob.layout != QuantLayout::VqBlob || blob.qdata == nullptr ||
        blob.payload_bytes == 0) {
        throw std::invalid_argument("moe_experts_vq: blob must be a VQ_DS41/VqBlob weight record");
    }
    const std::int32_t pairs = columns * topk;
    auto scope = workspace.scope();
    Tensor h = workspace.alloc(DType::BF16, {pairs, kInter});
    Tensor partial = workspace.alloc(DType::FP32, {pairs, kHidden});
    detail::moe_experts_vq_launch(xq, idx, wt, blob, out, h, partial, topk, swiglu_limit, 0, nullptr);
}

}  // namespace infernix::ops
