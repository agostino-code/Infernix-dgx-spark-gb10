// infernix::ops - DeepSeek-V4.1 Engram gate wrapper: validation and launcher dispatch
// (ds41_ref.py Engram.__call__).
#include "infernix/ops/engram_gate.h"

#include "ops/launcher/engram_gate.h"

#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace infernix::ops {

void engram_gate(const Tensor& h, const Tensor& kv, const Tensor& q_weight, const Tensor& k_weight,
                 Tensor& out, std::int32_t hc, std::int32_t dim, float eps) {
    if (hc <= 0 || dim <= 0) {
        throw std::invalid_argument("engram_gate: hc and dim must be positive");
    }
    if (!(eps > 0.0f) || !std::isfinite(eps)) {
        throw std::invalid_argument("engram_gate: eps must be positive and finite");
    }
    const std::int32_t hidden = hc * dim;
    if (h.data == nullptr || h.dtype != DType::BF16 || h.ne[0] != hidden || h.ne[1] <= 0 ||
        h.ne[2] != 1 || h.ne[3] != 1 || !h.is_contiguous()) {
        throw std::invalid_argument("engram_gate: h must be contiguous BF16 [hc*dim, T]");
    }
    const std::int32_t columns = h.ne[1];
    if (out.data == nullptr || out.dtype != DType::BF16 || out.ne[0] != hidden ||
        out.ne[1] != columns || out.ne[2] != 1 || out.ne[3] != 1 || !out.is_contiguous()) {
        throw std::invalid_argument("engram_gate: out must be contiguous BF16 [hc*dim, T]");
    }
    if (kv.data == nullptr || kv.dtype != DType::BF16 || kv.ne[0] != (hc + 1) * dim ||
        kv.ne[1] != columns || kv.ne[2] != 1 || kv.ne[3] != 1 || !kv.is_contiguous()) {
        throw std::invalid_argument("engram_gate: kv must be contiguous BF16 [(hc+1)*dim, T]");
    }
    for (const Tensor* w : {&q_weight, &k_weight}) {
        if (w->data == nullptr || w->dtype != DType::FP32 || w->ne[0] != dim || w->ne[1] != hc ||
            w->ne[2] != 1 || w->ne[3] != 1 || !w->is_contiguous()) {
            throw std::invalid_argument("engram_gate: q_weight/k_weight must be contiguous FP32 [dim, hc]");
        }
    }
    detail::engram_gate_launch(h, kv, q_weight, k_weight, out, hc, dim, eps, 0, nullptr);
}

}  // namespace infernix::ops
