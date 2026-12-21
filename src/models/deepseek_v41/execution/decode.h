#pragma once

// The DeepSeek-V4.1 decode step and its per-sequence state (design §7 and §10): one token at an
// absolute position, continuing the state the prefill seeded (or the previous step wrote). The
// state is a flat device byte buffer with a fixed layout — the Program's prefix-cache image —
// whose valid extents are determined by the position alone (the reachable compressed positions
// are (pos + 1) / ratio), so no counters live outside it.

#include "core/arena.h"
#include "models/deepseek_v41/config.h"
#include "models/deepseek_v41/execution/forward.h"
#include "models/deepseek_v41/execution/parameters.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace infernix::models::deepseek_v41::execution {

struct SequenceState {
    std::vector<Tensor> ring;        // [L]: BF16 [kv_lora_rank, 128] (the layer's window ring)
    std::vector<Tensor> compressed;  // [L]: BF16 [kv_lora_rank, cap] (the layer group's rows)
    std::vector<Tensor> index_k;     // [L]: BF16 [index_head_dim, cap] (the group's index keys)
    std::vector<Tensor> prev_x;      // [L]: BF16 [hidden_size] (the ratio-2 groups' pending input)
    Tensor draft_h;                  // FP32 [blocks * H, 128] (the draft hidden ring)
    std::int32_t max_positions = 0;
};

// The state's byte size for a sequence of at most `max_positions` positions, and the view of an
// already allocated device buffer of that size (the caller zeroes it once for a fresh sequence).
[[nodiscard]] std::size_t sequence_state_bytes(const TextConfig& c, std::int32_t max_positions);
[[nodiscard]] SequenceState sequence_state_view(const TextConfig& c, std::int32_t max_positions,
                                                std::uint8_t* base);

// One decode step: the token `ids` (I32 [1]) at the absolute position `pos`, continuing the
// state (the prefill seeded positions 0 .. pos-1, or the previous step wrote pos-1). Writes
// `hidden` BF16 [H, 1] (the output-normed final hidden state) and, when non-null, `logits`
// BF16 [V, 1] (the output head).
void decode_forward(const Parameters& p, const Config& c, const Tensor& ids,
                    SequenceState& state, std::int32_t pos, const EngramTables* engram,
                    Tensor& hidden, Tensor* logits, WorkspaceArena& arena, cudaStream_t stream);

}  // namespace infernix::models::deepseek_v41::execution
