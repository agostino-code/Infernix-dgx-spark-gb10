#pragma once

// The ALDRISE Q4-DSpark-16 drafter of Qwen4-35B-A3B (docs/tasks/20261211-aldrise-dspark-port-tasks.md):
// one masked block of 16 columns (the anchor and 15 masks) through the drafter's sliding-window layers
// with dynamic convolutions, conditioned on the target's tap5 features plus a hyper-connection
// 4-stream projection (tap5_hc4), then a 32,768-token sub-vocabulary head with an INT8 DP4A
// Markov table and an 8-table WideEngram-56 hashed memory. The Program owns the ring, the features
// and every io word; this class owns no state.

#include "core/arena.h"
#include "core/cyclic_kv_cache.h"
#include "core/device.h"
#include "core/tensor.h"
#include "infernix/ops/aldrise_spancast.h"
#include "infernix/ops/sampling.h"
#include "infernix/types.h"
#include "models/qwen4_exp/config.h"
#include "models/qwen4_exp/execution/parameters.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace infernix::models::qwen4_exp::execution {

// Committed target features into the ring: row b's first counts[b] columns (positions[i, b], a
// sequential prefix) are stored in lane slots[b]; the other columns have no effect.
struct DSparkContextCall {
    Tensor features;  // BF16 [taps * H, W, B]
    Tensor hc4;       // BF16 [4 * H, W, B]: the hyper-connection 4-stream means
    Tensor positions; // I32 [W, B]
    Tensor counts;    // I32 [B]
    Tensor slots;     // I32 [B]
    std::uint32_t min_count = 0, max_count = 0;
};

// One proposal per row: the block [anchor, mask x 15] at positions frontier .. frontier + 15,
// against the ring's committed context [frontier - window, frontier).
struct DSparkProposalCall {
    Tensor anchors;         // I32 [B]: each row's unprocessed anchor token
    Tensor frontiers;       // I32 [B]: the anchor's position (the ring holds every earlier one)
    Tensor valid_columns;   // I32 [B]: live block columns 1..W (the tail past them is inert)
    Tensor slots;           // I32 [B]: ring lanes
    Tensor history;         // I32 [5, B]: the Engram history {t5,t4,t3,t2,anchor} per batch row,
                            // program-filled from each lane's last 5 committed tokens
    Tensor full_history;     // I32 [4096]: committed target history tail (batch 1), oldest..newest
    Tensor full_history_position; // I32 [1]: index of the newest token in full_history
    Tensor poe_tree_tokens;  // I32 [8]: PoE rank_tree side-branch tokens (batch 1)
    Tensor poe_tree_parents; // I32 [8]: their main-chain parent columns
    Tensor poe_tree_count;   // I32 [1]: number of side branches, 0 when the chain is not from Tree
    const ops::SamplingConfig* configs = nullptr; // device [B]: temperature and seed of each row
    std::int32_t batch = 0, width = 0;            // width W = 16
    Tensor ids, positions;                        // I32 [W, B] scratch
    Tensor drafts;                                // I32 [15, B]
    Tensor candidates;                            // I32 [16, 15, B]: each draft position's candidates
    Tensor proposal_q;                            // FP32 [16, 15, B]: the law each draft was drawn from
    Tensor confidence;                            // FP32 [15, B]: each draft's selector probability (T 1)
};

class DSpark {
public:
    // `ring` holds one layer view per drafter layer (capacity = the window). max_context bounds
    // every frontier.
    DSpark(const Parameters& parameters, const DSparkParameters& dspark_params, const DsparkConfig& config,
             DeviceContext& device, WorkspaceArena& work, std::vector<CyclicKVCacheLayerView> ring,
             std::uint32_t max_context);

    void materialize(const DSparkContextCall& call);
    void propose(const DSparkProposalCall& call);

    // Workspace of materialize over up to `context_columns` columns per row and of propose at
    // width `max_width` and up to `max_batch` rows. From the configuration alone.
    [[nodiscard]] static std::size_t workspace_bytes(const TextConfig& text, const DsparkConfig& config,
                                                     std::int32_t max_batch, std::int32_t max_width,
                                                     std::int32_t context_columns, std::uint32_t max_context);

    static constexpr std::int32_t kBatchedContextColumns = 64;

private:
    const Parameters& parameters_;
    const DSparkParameters& p_;
    const DsparkConfig& config_;
    const TextConfig& text_;
    DeviceContext& device_;
    WorkspaceArena& work_;
    std::vector<CyclicKVCacheLayerView> ring_;
    std::uint32_t max_context_ = 0;
    ops::aldrise::SpancastWeights spancast_;
    bool spancast_poe_ = false;
    bool spancast_poe_tree_ = true;
    float spancast_alpha_ = 0.0F;
};

} // namespace infernix::models::qwen4_exp::execution
