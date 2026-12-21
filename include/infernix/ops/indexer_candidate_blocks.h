#pragma once

#include "core/tensor.h"

#include <cstdint>

namespace infernix::ops {

/**
 * DeepSeek-V4.1 indexer candidate-block selection (design §4; ds41_ref.py
 * `select_candidate_blocks`). For every query position t the reachable compressed positions are
 * d < lens[t]; the compressed positions are grouped into blocks of `block_size` (8) and
 *
 *   block_score[b, t] = max over the block's reachable positions of scores[d, t]   (-inf if none)
 *   block_score[last, t] = +inf                     // last = floor((lens[t] - 1) / block_size)
 *   kept[b, t] = b in the top min(topk_blocks, nb) blocks && block_score[b, t] > -inf
 *
 * scores is FP32 [clen, T]; lens I32 [T] (0 <= lens[t] <= clen); out is U8 [ceil(clen /
 * block_size), T] (0/1). Ties select the lower block index (deterministic). The selection is
 * exact: it depends only on the FP32 scores and the integer masks. topk_blocks > 0;
 * block_size > 0.
 */
void indexer_candidate_blocks(const Tensor& scores, const Tensor& lens, Tensor& out,
                              std::int32_t topk_blocks, std::int32_t block_size);

}  // namespace infernix::ops
