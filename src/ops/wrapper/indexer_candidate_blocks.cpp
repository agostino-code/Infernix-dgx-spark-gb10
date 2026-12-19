// infernix::ops - DeepSeek-V4.1 indexer candidate-block selection wrapper: validation and
// launcher dispatch (ds41_ref.py select_candidate_blocks).
#include "infernix/ops/indexer_candidate_blocks.h"

#include "ops/launcher/indexer_candidate_blocks.h"

#include <cstdint>
#include <stdexcept>

namespace infernix::ops {

void indexer_candidate_blocks(const Tensor& scores, const Tensor& lens, Tensor& out,
                              std::int32_t topk_blocks, std::int32_t block_size) {
    if (topk_blocks <= 0 || block_size <= 0) {
        throw std::invalid_argument("indexer_candidate_blocks: topk_blocks and block_size must be positive");
    }
    if (scores.data == nullptr || scores.dtype != DType::FP32 || scores.ne[0] <= 0 ||
        scores.ne[1] <= 0 || scores.ne[2] != 1 || scores.ne[3] != 1 || !scores.is_contiguous()) {
        throw std::invalid_argument("indexer_candidate_blocks: scores must be contiguous FP32 [clen, T]");
    }
    const std::int32_t clen = scores.ne[0];
    const std::int32_t columns = scores.ne[1];
    const std::int32_t nb = (clen + block_size - 1) / block_size;
    if (lens.data == nullptr || lens.dtype != DType::I32 || lens.ne[0] != columns ||
        lens.ne[1] != 1 || lens.ne[2] != 1 || lens.ne[3] != 1 || !lens.is_contiguous()) {
        throw std::invalid_argument("indexer_candidate_blocks: lens must be contiguous I32 [T]");
    }
    if (out.data == nullptr || out.dtype != DType::U8 || out.ne[0] != nb || out.ne[1] != columns ||
        out.ne[2] != 1 || out.ne[3] != 1 || !out.is_contiguous()) {
        throw std::invalid_argument("indexer_candidate_blocks: out must be contiguous U8 [ceil(clen/block_size), T]");
    }
    detail::indexer_candidate_blocks_launch(scores, lens, out, topk_blocks, block_size, 0, nullptr);
}

}  // namespace infernix::ops
