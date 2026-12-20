#pragma once

// NemoChonk per-sequence decode state and the one-token decode step. The state holds the DSA KV
// caches (k/v [256, capacity] and the indexer key cache [128, capacity] per DSA layer) and the GDP
// conv/SSM states ([width, 3] and [128, 128, 24] FP32 per GDP layer). The caller allocates and
// zero-initializes the tensors; a prefill with `state` seeds them at columns 0..T-1 and position T.

#include "core/arena.h"
#include "core/device.h"
#include "models/nemochonk/execution/parameters.h"

#include <cuda_runtime.h>
#include <vector>

namespace infernix::models::nemochonk::execution {

struct LayerDecodeState {
    Tensor k_cache, v_cache; // DSA layers: [256, capacity] BF16
    Tensor ik_cache;         // DSA layers: [128, capacity] BF16
    Tensor q_conv, k_conv, v_conv; // GDP layers: [width, 3] BF16
    Tensor ssm;                    // GDP layers: [128, value_head_dim (64), value_heads] FP32
};

struct SequenceState {
    std::int32_t position = 0; // tokens already processed
    std::int32_t capacity = 0; // cache columns (max position + 1)
    std::vector<LayerDecodeState> layers; // one per text block
    LayerDecodeState mtp;                 // the MTP layer's DSA caches
    std::int32_t mtp_position = 0;
};

// The state's byte size for a sequence of at most `capacity` positions, and the view of an
// already allocated device buffer of that size (the caller zeroes it once for a fresh sequence;
// every tensor is 256-byte aligned). The MTP caches are not part of the layout: the trunk
// execution does not run the MTP layer yet.
[[nodiscard]] std::size_t sequence_state_bytes(const TextConfig& t, std::int32_t capacity);
[[nodiscard]] SequenceState sequence_state_view(const TextConfig& t, std::int32_t capacity,
                                                std::uint8_t* base);

// Captured position-independent CUDA Graph segments of one lane's decode_forward (between the DSA
// layers' cache copy + indexer + attention steps). Owned by ProgramImpl and freed on destruction.
struct DecodeGraph {
    struct DsaRecord {
        std::int32_t layer = 0;
        Tensor q, k, v, iq, ik, iw, attn;
    };

    const void* params = nullptr;
    void* state_base   = nullptr;
    void* hidden       = nullptr;
    void* logits       = nullptr;
    std::int32_t* d_token  = nullptr;
    float* d_scores        = nullptr; // [capacity] FP32
    std::int32_t* d_lens   = nullptr; // [1] I32
    std::int32_t* d_idx    = nullptr; // [top_k] I32
    std::vector<cudaGraphExec_t> segments;
    std::vector<DsaRecord> dsa_records;

    DecodeGraph() = default;
    ~DecodeGraph() noexcept;
    DecodeGraph(const DecodeGraph&)            = delete;
    DecodeGraph& operator=(const DecodeGraph&) = delete;
};

// One decode token at `position = state.position`: writes hidden BF16 [H, 1] and, when `logits`
// is non-null, the vocab logits ([V, 1]; FP32 when the config records head_dtype float32), then
// advances state.position. When `graph` is non-null, captures/replays the position-independent
// segments between the DSA cache/indexer/attention steps.
void decode_forward(const Parameters& p, const Config& c, std::int32_t token, Tensor& hidden,
                    Tensor* logits, WorkspaceArena& arena, DeviceExecutionView execution,
                    SequenceState& state, DecodeGraph* graph = nullptr);

} // namespace infernix::models::nemochonk::execution
