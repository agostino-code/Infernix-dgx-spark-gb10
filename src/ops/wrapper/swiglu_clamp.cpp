// infernix::ops - DeepSeek-V4.1 clamped SwiGLU wrapper: validation and launcher dispatch
// (ds41_ref.py Layer.moe).
#include "infernix/ops/swiglu_clamp.h"

#include "ops/launcher/swiglu_clamp.h"

#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace infernix::ops {

void swiglu_clamp(const Tensor& gate, const Tensor& up, Tensor& out, float limit) {
    if (!(limit > 0.0f) || !std::isfinite(limit)) {
        throw std::invalid_argument("swiglu_clamp: limit must be positive and finite");
    }
    const Tensor* const tensors[3] = {&gate, &up, &out};
    for (const Tensor* t : tensors) {
        if (t->data == nullptr || t->dtype != DType::BF16 || t->ne[0] <= 0 || t->ne[1] <= 0 ||
            t->ne[2] != 1 || t->ne[3] != 1 || !t->is_contiguous()) {
            throw std::invalid_argument("swiglu_clamp: gate/up/out must be contiguous BF16 [I, T]");
        }
    }
    if (gate.ne[0] != up.ne[0] || gate.ne[1] != up.ne[1] || gate.ne[0] != out.ne[0] ||
        gate.ne[1] != out.ne[1]) {
        throw std::invalid_argument("swiglu_clamp: gate/up/out shapes must match");
    }
    if (out.data == gate.data || out.data == up.data) {
        throw std::invalid_argument("swiglu_clamp: out must not alias gate or up");
    }
    detail::swiglu_clamp_launch(gate, up, out, limit, 0, nullptr);
}

}  // namespace infernix::ops
