#pragma once

// Native execution parameters of a loaded DeepSeek-V4.1 model: one Weight (or one GGUF block
// segment list) per projection, BF16/FP32/INT32/INT64 tensors for the norms, mHC parameters,
// sinks, router biases, Engram gate vectors and hash tables, and the VQ expert blob records.
// Handles index the frozen Model's bound weights (models/deepseek_v41/weights.h).

#include "core/tensor.h"
#include "core/weight.h"
#include "infernix/ops/ggml_linear.h"
#include "infernix/ops/linear.h"
#include "models/deepseek_v41/model.h"

#include <optional>
#include <vector>

namespace infernix::models::deepseek_v41::execution {

// One projection: a native Weight, or (the ggml Q4_K skeleton) the stored block rows run by
// ops::ggml_linear (the Weight then names the format and holds no data).
struct LinearParameters {
    Weight weight;
    ops::LinearPolicy policy = ops::LinearPolicy::A16Only;
    std::vector<ops::GgmlSegment> ggml;
    [[nodiscard]] bool is_ggml() const noexcept { return !ggml.empty(); }
};

// mHC: fn FP32 [24, S*H] (ne {S*H, 24}), scale FP32 [3], base FP32 [24].
struct MhcParameters {
    Tensor fn, scale, base;
};

// MLA attention: the projections (Q4_K for the text layers, BF16 for the DSpark towers), the
// q/kv RRMS norms, the per-head sink logits FP32 [64].
struct AttentionParameters {
    LinearParameters q_a, q_b, kv, output_a, output_b;
    Tensor q_a_norm, kv_norm, sinks;
};

// Compressed-KV source: wkv/wgate BF16 [512, 5120] as Tensors (ne {5120, 512}), norm FP32 [512];
// the gate is absent on the ratio-1 layer (20).
struct CompressorParameters {
    Tensor kv, gate, norm;
    bool has_gate = false;
};

// Sparse indexer: the query projection q_b (Q4_K) and the per-head weights proj (BF16) on every
// index source layer; the key projection wk (BF16) and its norm only on the kv source layers.
struct IndexerParameters {
    LinearParameters q_b, proj, wk;
    Tensor k_norm;
    bool has_key = false;
};

struct MoeParameters {
    Tensor router;       // BF16 [E, H] (ne {H, E}): the router projection rows
    Tensor router_bias;  // FP32 [E]
    LinearParameters shared_gate, shared_up, shared_down;
    Weight experts_vq;   // VQ_DS41/VqBlob: the layer's DQVL v3 record
};

struct LayerParameters {
    Tensor attn_norm, ffn_norm;
    MhcParameters mhc_attn, mhc_ffn;
    AttentionParameters attention;
    CompressorParameters compressor;
    bool has_compressor = false;
    IndexerParameters indexer;
    bool has_indexer = false;
    MoeParameters moe;
};

// One Engram retrieval layer: the BF16 wkv projection [25600, 6144] and the FP32 q/k gate
// vectors [4, 5120] (ne {5120, 4}: stream s at s*5120 + d).
struct EngramParameters {
    LinearParameters wkv;
    Tensor q, k;
};

struct EngramHashParameters {
    Tensor token_map;    // I32 [vocab]
    Tensor multipliers;  // I64 [layers, orders] (ne {orders, layers})
    Tensor primes;       // I64 [layers, orders-1, heads] (ne {heads, orders-1, layers})
    Tensor offsets;      // I64 [layers, rows_per_token] (ne {rows_per_token, layers})
};

// One DSpark/MTP tower: the same MLA attention and MoE as a text layer (BF16 weights) with mHC.
struct MtpLayerParameters {
    Tensor attn_norm, ffn_norm;
    MhcParameters mhc_attn, mhc_ffn;
    AttentionParameters attention;
    MoeParameters moe;
};

struct MtpParameters {
    std::vector<MtpLayerParameters> towers;
    LinearParameters main_proj;  // BF16 [5120, 15360]
    Tensor main_norm, markov_embd, markov_head, confidence, out_norm;
    Weight markov_table;        // BF16 [vocab, rank]: the markov embedding table (ops::embedding)
    Weight markov_head_weight;  // BF16 [vocab, rank]: the markov head linear weight
    Weight confidence_weight;   // BF16 [1, hidden + rank]: the confidence head linear weight
};

struct Parameters {
    Weight token_embedding;  // ggml_rows_v1 Q4_K (ops::embedding_q4k_rows)
    LinearParameters output_head;
    Tensor output_norm;
    std::vector<LayerParameters> layers;
    std::vector<EngramParameters> engram;
    EngramHashParameters engram_hash;
    std::optional<MtpParameters> mtp;

    explicit Parameters(const Model& model);
    // The model's immutable configuration (the Program's state layout and capacity follow it).
    [[nodiscard]] const Config& config() const noexcept { return *config_; }

private:
    const Config* config_ = nullptr;
};

}  // namespace infernix::models::deepseek_v41::execution
