// infernix::ops - NemoChonk DSA sparse MQA attention wrapper.
#include "infernix/ops/dsa_attention.h"

#include "ops/launcher/dsa_attention.h"

#include <cmath>
#include <stdexcept>

namespace infernix::ops {

void dsa_attention(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& idx,
                   Tensor& out, float scale, cudaStream_t stream) {
    const Tensor* const bf16[4] = {&q, &k, &v, &out};
    for (const Tensor* t : bf16) {
        if (t->data == nullptr || t->dtype != DType::BF16 || !t->is_contiguous()) {
            throw std::invalid_argument("dsa_attention: q/k/v/out must be contiguous BF16");
        }
    }
    if (idx.data == nullptr || idx.dtype != DType::I32 || !idx.is_contiguous()) {
        throw std::invalid_argument("dsa_attention: idx must be contiguous I32");
    }
    const std::int32_t d = q.ne[0], heads = q.ne[1], tokens = q.ne[2];
    const std::int32_t n = k.ne[1], topk = idx.ne[0];
    if (d <= 0 || heads <= 0 || tokens <= 0 || n <= 0 || topk <= 0 || topk > 4096) {
        throw std::invalid_argument("dsa_attention: invalid shapes");
    }
    if (q.ne[3] != 1 || k.ne[0] != d || k.ne[2] != 1 || k.ne[3] != 1 || v.ne[0] != d ||
        v.ne[1] != n || v.ne[2] != 1 || v.ne[3] != 1 || idx.ne[1] != tokens || idx.ne[2] != 1 ||
        idx.ne[3] != 1 || out.ne[0] != d || out.ne[1] != heads || out.ne[2] != tokens ||
        out.ne[3] != 1) {
        throw std::invalid_argument("dsa_attention: expected q/out [D,H,T], k/v [D,n], idx [K,T]");
    }
    if (!std::isfinite(scale)) { throw std::invalid_argument("dsa_attention: scale must be finite"); }
    detail::dsa_attention_launch(q, k, v, idx, out, scale, stream);
}

} // namespace infernix::ops
