#pragma once

// Logical parameter handles of a loaded DeepSeek-V4.1 model. Names follow the converter
// (tools/convert/deepseek_v41.py); handles index the frozen Model's bound weights.

#include "core/weight_view.h"

#include <cstddef>
#include <limits>
#include <optional>
#include <string>
#include <vector>

namespace infernix::models::deepseek_v41 {

struct WeightId {
    std::size_t index                          = std::numeric_limits<std::size_t>::max();
    friend bool operator==(WeightId, WeightId) = default;
    [[nodiscard]] bool valid() const noexcept { return index != std::numeric_limits<std::size_t>::max(); }
};

struct BoundWeight {
    std::string name;
    WeightView view;
};

// mHC mixer parameters of one sublayer: fn (FP32 [24, 20480]), scale (FP32 [3]), base (FP32 [24]).
struct MhcWeights {
    WeightId fn, scale, base;
};

// MLA attention of one layer (or DSpark tower): the Q/KV projections, the RRMS norms, the sink
// logits, the block-diagonal output projection (8 x [1024, 4096]) and its output projection.
struct AttentionWeights {
    WeightId q_a, q_a_norm, q_b, kv, kv_norm, sinks, output_a, output_b;
};

// Compressed-KV source: the ratio-2 layers carry a gate (softmax over the pair), the ratio-1
// layer (20) has no gate.
struct CompressorWeights {
    WeightId kv, gate, norm;  // gate invalid for the ratio-1 layer
};

// Sparse indexer: the query projection (q_b) and the per-head weights (proj) on every index
// source layer; the key projection (wk) and its norm only on the kv source layers.
struct IndexerWeights {
    WeightId q_b, proj, wk, k_norm;  // wk/k_norm invalid on the Reindex layers
};

struct MoeWeights {
    WeightId router, router_bias, shared_gate, shared_up, shared_down;
    WeightId experts_vq;  // vq_ds41 blob, one 4 KiB-aligned record
};

struct BlockWeights {
    WeightId attn_norm, ffn_norm;
    MhcWeights mhc_attn, mhc_ffn;
    AttentionWeights attention;
    bool has_compressor = false;
    CompressorWeights compressor;
    bool has_indexer = false;
    IndexerWeights indexer;
    MoeWeights moe;
};

// One DSpark/MTP drafter tower: MLA window attention, mHC, a 128-expert top-3 MoE.
struct MtpTowerWeights {
    WeightId attn_norm, ffn_norm;
    MhcWeights mhc_attn, mhc_ffn;
    AttentionWeights attention;
    MoeWeights moe;
};

struct MtpWeights {
    std::vector<MtpTowerWeights> towers;
    WeightId main_proj, main_norm;  // the layer 37-39 conditioning projection and norm
    WeightId markov_embd, markov_head;
    WeightId confidence;
    WeightId out_norm;
};

// One Engram retrieval layer: the wkv projection (FP8_32X32, bound as BF16), and the q/k gate
// vectors (FP32).
struct EngramWeights {
    WeightId wkv, q, k;
};

// The n-gram hash constants: the compressed token map (I32) and the multiplier/prime/offset
// tables (I64).
struct EngramHashTables {
    WeightId token_map, multipliers, primes, offsets;
};

struct TextWeights {
    WeightId token_embedding, output_head, output_norm;
    std::vector<BlockWeights> layers;
    std::vector<EngramWeights> engram;  // one per configured retrieval layer (L1, L14)
    EngramHashTables engram_hash;
    std::optional<MtpWeights> mtp;
};

}  // namespace infernix::models::deepseek_v41
