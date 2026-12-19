#pragma once

// The DeepSeek-V4.1 DSpark drafter round (design §9; ds4-dfm-rs ds4_ds41_draft.inc
// `v41_draft_block`): the 3 tower blocks over the block [last token, noise x (B-1)] conditioned
// on the captured target-layer inputs (the main forward's draft_capture), the window-only
// attention over the confirmed main_x history + the block, the shared output head, the Markov
// head bias and argmax per position, and the confidence head.

#include "core/arena.h"
#include "models/deepseek_v41/execution/parameters.h"

#include <cuda_runtime.h>

namespace infernix::models::deepseek_v41::execution {

// One draft round. `main_hidden` is FP32 [blocks * H, rows] (the target layers' residual stream
// means for the confirmed positions [pos0 - rows, pos0), rows <= 128, the DSpark window);
// `last_token` the last confirmed token id, `pos0` the first draft position. Writes `tokens`
// I32 [B] (tokens[0] = last_token, tokens[1..B-1] the drafted ids) and `confidence` FP32 [1, B]
// (the confidence head over [h_i; markov_embd[tok_i]]).
void draft_round(const Parameters& p, const Config& c, const Tensor& main_hidden, std::int32_t rows,
                 std::int32_t last_token, std::int32_t pos0, Tensor& tokens, Tensor& confidence,
                 WorkspaceArena& arena, cudaStream_t stream);

}  // namespace infernix::models::deepseek_v41::execution
