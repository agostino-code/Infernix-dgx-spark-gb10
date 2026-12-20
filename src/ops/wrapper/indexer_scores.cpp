// infernix::ops - DeepSeek-V4.1 indexer scores wrapper: validation and launcher dispatch
// (ds41_ref.py Layer.indexer).
#include "infernix/ops/indexer_scores.h"

#include "ops/launcher/indexer_scores.h"

#include <cstdint>
#include <cmath>
#include <stdexcept>
#include <string>

namespace infernix::ops {

void indexer_scores(const Tensor& q, const Tensor& k, const Tensor& wts, Tensor& out,
                    std::int32_t heads, std::int32_t head_dim, float wts_scale, cudaStream_t stream,
                    const Tensor* k_scales) {
    if (heads <= 0 || head_dim <= 0) {
        throw std::invalid_argument("indexer_scores: heads and head_dim must be positive");
    }
    if (q.data == nullptr || q.dtype != DType::BF16 || q.ne[0] != head_dim || q.ne[1] != heads ||
        q.ne[2] <= 0 || q.ne[3] != 1 || !q.is_contiguous()) {
        throw std::invalid_argument("indexer_scores: q must be contiguous BF16 [head_dim, heads, T]");
    }
    const std::int32_t columns = q.ne[2];
    const bool fp8_k = (k.dtype == DType::FP8_E4M3FN);
    if (k.data == nullptr || (!fp8_k && k.dtype != DType::BF16) || k.ne[0] != head_dim ||
        k.ne[1] <= 0 || k.ne[2] != 1 || k.ne[3] != 1 || !k.is_contiguous()) {
        throw std::invalid_argument("indexer_scores: k must be contiguous BF16 or FP8_E4M3FN [head_dim, n]");
    }
    if (fp8_k && (k_scales == nullptr || k_scales->data == nullptr ||
                  k_scales->dtype != DType::FP32 || !k_scales->is_contiguous() ||
                  k_scales->ne[0] != k.ne[1])) {
        throw std::invalid_argument("indexer_scores: FP8 k requires contiguous FP32 [n] k_scales");
    }
    if (wts.data == nullptr || wts.dtype != DType::BF16 || wts.ne[0] != heads ||
        wts.ne[1] != columns || wts.ne[2] != 1 || wts.ne[3] != 1 || !wts.is_contiguous()) {
        throw std::invalid_argument("indexer_scores: wts must be contiguous BF16 [heads, T]");
    }
    if (out.data == nullptr || out.dtype != DType::FP32 || out.ne[0] != k.ne[1] ||
        out.ne[1] != columns || out.ne[2] != 1 || out.ne[3] != 1 || !out.is_contiguous()) {
        throw std::invalid_argument("indexer_scores: out must be contiguous FP32 [n, T]");
    }
    if (!std::isfinite(wts_scale)) {
        throw std::invalid_argument("indexer_scores: wts_scale must be finite");
    }
    detail::indexer_scores_launch(q, k, wts, out, heads, head_dim, wts_scale, 0, stream, k_scales);
}

}  // namespace infernix::ops
