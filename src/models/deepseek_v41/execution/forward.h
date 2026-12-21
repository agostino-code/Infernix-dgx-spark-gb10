#pragma once

// The DeepSeek-V4.1 prefill forward of one sequence (docs/maintainer/deepseek_v4_1-flash-design.md
// §7): the embedding (repeated into the 4 mHC streams), 40 layers of [Engram on the retrieval
// layers, mHC pre, MLA attention (window or compressed with the shared compressed-KV state), mHC
// post, mHC pre, MoE (router + the VQ routed experts + the shared expert + sum), mHC post], the
// final pre collapse, the final RMSNorm and the output head.

#include "core/arena.h"
#include "models/deepseek_v41/execution/parameters.h"

#include <cuda_runtime.h>

namespace infernix::models::deepseek_v41::execution {

struct SequenceState;  // execution/decode.h

// The Engram retrieval tables when loaded: codes U8 [256, rows] and scales U8 [8, rows] per
// retrieval layer (the ~202 GB sidecar volume, not resident on the GB10). With null tables the
// retrieval is skipped — an Op-qualification route, not the model's arithmetic.
struct EngramTables {
    const Tensor* codes[2] = {nullptr, nullptr};
    const Tensor* scales[2] = {nullptr, nullptr};
};

// One sequence prefill: ids I32 [T] (positions 0..T-1; T a multiple of 2 for the ratio-2
// compressed layers). Writes the final hidden state BF16 [H, T] (after the final RMSNorm) and,
// when `logits` is non-null, the vocab logits BF16 [vocab, T]. When `draft_capture` is non-null
// (FP32 [blocks * H, T]) it receives, for the DSpark target layers (37, 38, 39), the mean over
// the 4 mHC streams of the residual at the layer entry (after Engram) — the drafter's
// main_hidden (design §9; ds4-dfm-rs ds4_ds41_forward.inc `v41_layer`).
// With `state` non-null the prefill also seeds the sequence's decode state (the compressed rows
// and the indexer keys of each kv-source group, the window rings, the draft hidden ring), so the
// decode steps continue at position T. The state's capacity must cover T.
void prefill_forward(const Parameters& p, const Config& c, const Tensor& ids,
                     const EngramTables* engram, Tensor* draft_capture, Tensor& hidden,
                     Tensor* logits, WorkspaceArena& arena, cudaStream_t stream,
                     SequenceState* state = nullptr);

}  // namespace infernix::models::deepseek_v41::execution
