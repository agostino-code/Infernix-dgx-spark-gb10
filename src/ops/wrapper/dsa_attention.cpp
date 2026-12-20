// infernix::ops - NemoChonk DSA sparse MQA attention wrapper.
#include "infernix/ops/dsa_attention.h"

#include "ops/launcher/dsa_attention.h"

#include <cmath>
#include <stdexcept>

namespace infernix::ops {

void dsa_attention_maybe_sparse(const Tensor& q, const Tensor& k, const Tensor& v,
                                const Tensor* idx, std::int32_t start_position, Tensor& out,
                                float scale, cudaStream_t stream, WorkspaceArena* workspace) {
    const Tensor* const bf16[4] = {&q, &k, &v, &out};
    for (const Tensor* t : bf16) {
        if (t->data == nullptr || t->dtype != DType::BF16 || !t->is_contiguous()) {
            throw std::invalid_argument("dsa_attention: q/k/v/out must be contiguous BF16");
        }
    }
    const std::int32_t d = q.ne[0], heads = q.ne[1], tokens = q.ne[2];
    const std::int32_t n = k.ne[1];
    if (d <= 0 || heads <= 0 || tokens <= 0 || n <= 0) {
        throw std::invalid_argument("dsa_attention: invalid shapes");
    }
    if (idx != nullptr) {
        if (idx->data == nullptr || idx->dtype != DType::I32 || !idx->is_contiguous()) {
            throw std::invalid_argument("dsa_attention: idx must be contiguous I32");
        }
        const std::int32_t topk = idx->ne[0];
        if (topk <= 0 || topk > 4096 || idx->ne[1] != tokens || idx->ne[2] != 1 || idx->ne[3] != 1) {
            throw std::invalid_argument("dsa_attention: expected idx [K,T]");
        }
    } else if (n > 4096 || start_position < 0) {
        throw std::invalid_argument("dsa_attention: identity mode requires n <= 4096 and start_position >= 0");
    }
    if (q.ne[3] != 1 || k.ne[0] != d || k.ne[2] != 1 || k.ne[3] != 1 || v.ne[0] != d ||
        v.ne[1] != n || v.ne[2] != 1 || v.ne[3] != 1 || out.ne[0] != d || out.ne[1] != heads ||
        out.ne[2] != tokens || out.ne[3] != 1) {
        throw std::invalid_argument("dsa_attention: expected q/out [D,H,T], k/v [D,n], idx [K,T]");
    }
    if (!std::isfinite(scale)) { throw std::invalid_argument("dsa_attention: scale must be finite"); }
    detail::dsa_attention_launch(q, k, v, idx, start_position, out, scale, stream, workspace);
}

void dsa_attention(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& idx,
                   Tensor& out, float scale, cudaStream_t stream) {
    dsa_attention_maybe_sparse(q, k, v, &idx, 0, out, scale, stream);
}

void fill_causal_lens(Tensor& lens, std::int32_t start_value, cudaStream_t stream) {
    if (lens.data == nullptr || lens.dtype != DType::I32 || !lens.is_contiguous()) {
        throw std::invalid_argument("fill_causal_lens: lens must be contiguous I32");
    }
    if (lens.ne[0] <= 0 || lens.ne[1] != 1 || lens.ne[2] != 1 || lens.ne[3] != 1) {
        throw std::invalid_argument("fill_causal_lens: lens must be 1-D");
    }
    detail::fill_causal_lens_launch(lens, start_value, stream);
}

} // namespace infernix::ops
