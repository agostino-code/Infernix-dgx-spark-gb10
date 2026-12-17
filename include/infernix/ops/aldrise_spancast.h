// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "core/weight.h"

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>

namespace infernix::ops::aldrise {

// Resident 3.1 MiB Spancast-v28 TC3 recurrent proposer weights (loaded from spancast_v28.tc3).
struct SpancastWeights {
    void* device_tiles = nullptr; // 3,194,880 bytes (7,680 x 416B Q3 Hadamard-32 tiles)
    std::size_t bytes  = 0;

    SpancastWeights() = default;
    ~SpancastWeights();
    SpancastWeights(const SpancastWeights&)            = delete;
    SpancastWeights& operator=(const SpancastWeights&) = delete;
    SpancastWeights(SpancastWeights&& other) noexcept;
    SpancastWeights& operator=(SpancastWeights&& other) noexcept;
};

[[nodiscard]] SpancastWeights load_spancast_weights(const std::filesystem::path& path);
[[nodiscard]] std::size_t spancast_workspace_bytes(std::int32_t max_depth);

// The proposer's inputs are Tensor-shaped planes in the engine's `Ne[0]`-fast order, so a
// `[width, depth]` plane holds one contiguous `width`-element row per depth column: element (i, d)
// is at `i + d * width`. `depth` here is the number of draft columns the call scores, i.e. the
// caller's `k_pass`, with column 0 the anchor the selector already decided.
struct SpancastRunArgs {
    const void* spancast_tiles   = nullptr; // SpancastWeights::device_tiles
    const std::uint16_t* z       = nullptr; // BF16 [2048, depth] pre-head hidden states
    const std::uint16_t* base_logits = nullptr; // BF16 [draft_vocab, depth] unary logits
    const float* hp              = nullptr; // FP32 [256, depth] selector hidden proj
    const float* q34             = nullptr; // FP32 [64, depth] engram q34
    const float* q56             = nullptr; // FP32 [64, depth] engram q56
    // [5] target token IDs, oldest to most recent: {t5,t4,t3,t2,t1}. t1 is the anchor the selector
    // committed before this call; the kernel extends the window with the root it proposes, so the
    // engram hashes {t4,t3,t2,t1,root} and then rolls one token per depth.
    const std::int32_t* history  = nullptr; // [5]
    const std::int32_t* slot0_cands = nullptr; // [16] slot-0 remapped target candidates
    const float* slot0_q         = nullptr; // [16] slot-0 proposal probabilities (root log-prior)
    const std::uint16_t* embedding = nullptr; // [vocab, 2048] BF16 target token embedding
    Weight lm_head{};                       // [draft_vocab, 2048] NVFP4 or Q8_G32_FP16
    const std::int32_t* sub_ids  = nullptr; // [draft_vocab] draft -> target ID
    const std::int32_t* markov_q8 = nullptr; // [markov_vocab, 64] packed 4xINT8
    const float* markov_scales   = nullptr; // [markov_vocab] FP32
    const std::uint16_t* pred_cb = nullptr; // [vocab, 256] BF16 predecessor codebook
    const std::uint16_t* engram_tables[8] = {}; // [524288, 256] BF16
    const std::uint16_t* engram_k[2]      = {}; // [64, 256] BF16
    float engram_gate[4]         = {};      // {scale34, bias34, scale56, bias56}
    std::int32_t draft_vocab     = 0;
    std::int32_t depth           = 0;       // 2..23 (K draft positions)
    // PoE blend on the log-softmaxes: (1 - alpha) * Spancast recurrent head + alpha * DSpark unary.
    // The reference's dual-pool launch requires alpha = 0 (the recurrent head alone).
    float alpha                  = 0.0F;
    // Beam gate: the best of a beam's children must reach probability tau for the beam to extend by
    // more than one child. At 1.0 (the reference default) every beam keeps exactly one child, i.e.
    // a four-wide tree of one token each.
    float tau                    = 1.0F;
    void* scratch                = nullptr; // >= spancast_workspace_bytes(depth)
    // In/out: overwrites drafts[0..depth-1], confidence[0..depth-1], and (for slots 1..depth-1)
    // writes exact 1-hot candidates/proposal_q so both T=0 and T>0 verification stay 0-TV exact.
    std::int32_t* drafts         = nullptr; // [depth]
    float* confidence            = nullptr; // [depth]
    std::int32_t* candidates     = nullptr; // [16, depth]
    float* proposal_q            = nullptr; // [16, depth]
    std::int32_t vocab_size      = 248320;
    // PoE Wave-32 tree ranker: the committed target history (oldest..newest, up to 4096 ids) and
    // the device index of its newest token. With these set the PoE path runs recall/rank_tree and
    // writes the chain selected from the ranked tree; otherwise it writes the best Outputs beam.
    const std::int32_t* full_history          = nullptr;
    const std::int32_t* full_history_position = nullptr;
    // PoE rank_tree side-branch output (batch 1): up to 8 direct children of the selected chain,
    // their main-chain parent columns, and the count. `*poe_tree_count` is 0 when the chain falls
    // back to the best Outputs beam.
    std::int32_t* poe_tree_tokens  = nullptr;
    std::int32_t* poe_tree_parents = nullptr;
    std::int32_t* poe_tree_count   = nullptr;
};

void dspark_spancast_propose(const SpancastRunArgs& args, cudaStream_t stream);

// The V8.0 Wave-32 Spancast product-of-experts proposer (spancast_poe_gb10.cuh): the same resident
// 3.1 MiB TC3 tiles, with per-depth lambda/gamma/tau weights (poe.f32) and the Wide-L2 tree ranker
// coefficients (wide.f32). `depth` is 10..23. The 3.1 MiB weight file is the v28 tc3 file.
[[nodiscard]] bool configure_spancast_poe(const std::filesystem::path& poe_path,
                                          const std::filesystem::path& wide_path);
[[nodiscard]] std::size_t spancast_poe_workspace_bytes(std::int32_t max_depth);
void dspark_spancast_poe_propose(const SpancastRunArgs& args, cudaStream_t stream);
// Debug-only dump of the experimental RC18 full-tree builder, valid after the stream sync.
void poe_w18_debug_dump();
// Read the last RC18 full-tree rows into host arrays (20 rows) after the stream sync.
[[nodiscard]] bool poe_w18_read(std::int32_t* tokens, std::int32_t* parents, std::int32_t* depths,
                                float* reach);
// Read the W17/W20 DFS tree after a stream sync: tokens, parents, depths, reach, eight side
// features per row, original Wide rank and the contiguous DFS primary length (20 rows).
[[nodiscard]] bool poe_w17_tree_read(std::int32_t* tokens, std::int32_t* parents, std::int32_t* depths,
                                     float* reach, float* side, std::int32_t* rank,
                                     std::int32_t* primary);

} // namespace infernix::ops::aldrise
