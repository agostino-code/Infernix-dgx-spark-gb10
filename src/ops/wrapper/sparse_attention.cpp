// infernix::ops - DeepSeek-V4.1 sparse MLA attention wrapper (ds41_ref.py sparse_attn).
#include "infernix/ops/sparse_attention.h"

#include "ops/launcher/sparse_attention.h"

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace infernix::ops {
namespace {

constexpr std::int32_t kHeadDim = 512;
constexpr std::int32_t kHeads = 64;

void require_bf16_3d(const Tensor& t, std::int32_t d0, std::int32_t d1, std::int32_t d2,
                     const char* name) {
    if (t.data == nullptr || t.dtype != DType::BF16 || t.ne[0] != d0 || t.ne[1] != d1 ||
        t.ne[2] != d2 || t.ne[3] != 1 || !t.is_contiguous()) {
        throw std::invalid_argument(std::string("sparse_attention: ") + name +
                                    " has an invalid shape/dtype or is not contiguous");
    }
}

}  // namespace

void sparse_attention(const Tensor& q, const Tensor& kv, const Tensor& sink, const Tensor& idxs,
                      Tensor& out, float scale) {
    if (!std::isfinite(scale)) {
        throw std::invalid_argument("sparse_attention: scale must be finite");
    }
    if (q.data == nullptr || q.dtype != DType::BF16 || q.ne[0] != kHeadDim || q.ne[1] != kHeads ||
        q.ne[3] != 1 || !q.is_contiguous() || q.ne[2] <= 0) {
        throw std::invalid_argument("sparse_attention: q must be contiguous BF16 [512, 64, T]");
    }
    const std::int32_t columns = q.ne[2];
    require_bf16_3d(out, kHeadDim, kHeads, columns, "out");
    if (kv.data == nullptr || kv.dtype != DType::BF16 || kv.ne[0] != kHeadDim || kv.ne[1] <= 0 ||
        kv.ne[2] != 1 || kv.ne[3] != 1 || !kv.is_contiguous()) {
        throw std::invalid_argument("sparse_attention: kv must be contiguous BF16 [512, n]");
    }
    if (sink.data == nullptr || sink.dtype != DType::FP32 || sink.ne[0] != kHeads ||
        sink.ne[1] != 1 || sink.ne[2] != 1 || sink.ne[3] != 1 || !sink.is_contiguous()) {
        throw std::invalid_argument("sparse_attention: sink must be contiguous FP32 [64]");
    }
    if (idxs.data == nullptr || idxs.dtype != DType::I32 || idxs.ne[0] <= 0 ||
        idxs.ne[1] != columns || idxs.ne[2] != 1 || idxs.ne[3] != 1 || !idxs.is_contiguous()) {
        throw std::invalid_argument("sparse_attention: idxs must be contiguous I32 [k, T]");
    }
    detail::sparse_attention_launch(q, kv, sink, idxs, out, scale, 0, nullptr);
}

}  // namespace infernix::ops
