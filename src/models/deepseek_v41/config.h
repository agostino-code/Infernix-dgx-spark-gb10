#pragma once

// DeepSeek-V4.1-Flash (DeepseekV41ForCausalLM, model type deepseek_v41) instance configuration as
// recorded by the converter (tools/convert/deepseek_v41.py). The mathematics is fixed by this
// implementation; the config only supplies dimensions and the geometry of the mHC residual, the
// MLA+indexer attention, the 384-expert MoE, the Engram retrieval tables, the DSpark/MTP drafter
// and the vision tower (docs/maintainer/deepseek_v4_1-flash-design.md §4).
//
// The 1017 and 1214 checkpoints share this architecture byte-for-byte (config.json, tokenizer and
// the reference inference/ are identical); only the weights differ.

#include "models/load_options.h"

#include <array>
#include <cstdint>
#include <optional>
#include <vector>

namespace infernix::artifact {
struct Directory;
}

namespace infernix::models::deepseek_v41 {

// Multi-head hyper-connection residual: 4 streams of H, 24 mixing coefficients per sublayer from
// one projection, Sinkhorn normalisation, single pass (design §4, §2.2 hc_split_sinkhorn).
struct MhcConfig {
    std::uint32_t streams         = 0; // 4
    std::uint32_t width           = 0; // stream width, 20480 = 4 * H
    std::uint32_t coefficients    = 0; // mixing coefficients per sublayer, 24
    std::uint32_t sinkhorn_iters  = 0; // 20
    float          sinkhorn_eps   = 0; // 1e-6
};

// MLA attention: 64 query heads x 512 (last 64 dimensions rotated, interleaved pairs); one
// 512-wide KV entry per position used as key AND value; q_lora rank 1280; output low-rank in 8
// groups (8 heads x 512 -> 1024), then 8192 -> 5120; a learned sink logit per head; softmax scale
// 512^-1/2 (design §4).
struct AttentionConfig {
    std::uint32_t heads       = 0; // 64 query heads
    std::uint32_t head_dim    = 0; // 512
    std::uint32_t rotated_dim = 0; // last 64 dimensions rotated (interleaved pairs)
    std::uint32_t kv_lora_rank = 0; // 512-wide compressed KV entry
    std::uint32_t q_lora_rank = 0; // 1280
    std::uint32_t out_groups  = 0; // 8 output low-rank groups
    std::uint32_t o_lora      = 0; // 1024 per group before 8192 -> 5120
    bool          has_sink    = false; // learned sink logit per head

    [[nodiscard]] std::uint32_t query_width() const noexcept { return heads * head_dim; }
    [[nodiscard]] std::uint32_t kv_width() const noexcept { return kv_lora_rank; }
};

// Sparse-attention indexer: 32 heads x 128, top-512 compressed positions per query; the decoder is
// two-level (layer 20 keeps 2048 blocks of 8 positions = 16384 candidates; Reindex layers score
// only those) (design §4).
struct IndexerConfig {
    std::uint32_t heads         = 0; // 32
    std::uint32_t head_dim      = 0; // 128
    std::uint32_t top_k         = 0; // 512 compressed positions per query
    std::uint32_t block_size    = 0; // 8 positions per block (level-1)
    std::uint32_t level1_blocks = 0; // 2048 blocks kept at layer 20
};

// CSA2 (Compressed Sparse Attention 2): every attention layer is one of four static modes — window
// only, Full, Reindex or Reuse — fixed by compress_ratios (0 = window, 2 = encoder compression,
// 1 = decoder compression). Full layers publish the shared compressed KV and indexer keys; Reindex
// layers score only the candidate pool the Hierarchical Sparse Indexer builds at candidate_source
// (layer 20 keeps candidate_topk_blocks blocks of candidate_block_size positions). Every layer also
// reads its sliding_window tokens in full (design §4).
struct SparseAttentionConfig {
    std::vector<std::uint8_t>  compress_ratios;       // per layer: 0 window, 2 encoder, 1 decoder
    std::vector<std::uint32_t> kv_source_layers;      // Full-mode layers, e.g. [2, 8, 14, 20]
    std::vector<std::uint32_t> index_source_layers;   // Reindex layers, e.g. [2, 8, 14, 20, 24, 28, 32, 36]
    std::uint32_t candidate_source_layer = 0;         // 20
    std::uint32_t candidate_topk_blocks  = 0;         // 2048
    std::uint32_t candidate_block_size   = 0;         // 8
    std::uint32_t sliding_window         = 0;         // 128
};

// Mixture of experts: every layer has 384 routed experts (top-6) plus 1 shared expert; width 2304;
// SwiGLU clamp 10 (gate <= 10, up in [-10, 10]). Router: FP32 logits, score sqrt(softplus),
// selection on score + bias, weights = normalised(+1e-20) x 1.5 (design §4).
struct MoEConfig {
    std::uint32_t experts      = 0; // 384 routed
    std::uint32_t top_k        = 0; // 6
    std::uint32_t shared       = 1; // one shared expert per layer
    std::uint32_t intermediate = 0; // 2304
    float          clamp       = 0; // SwiGLU clamp 10
    // The routed experts are stored as VQ (iVQ/hVQ, DQVL v3) blobs: one E4M3 codebook per layer
    // shared by all experts and gate/up/down, per-row F16 gain, 12-bit main stream + a 13th-bit
    // plane on layers 0-13. The MoE GEMM decodes e4m3(cb[idx]) * gain fused in-kernel (design §4).
    std::uint32_t vq_codebook_layers_13bit = 0; // layers 0-13 use K=8192 (13-bit); rest K=4096
    std::uint32_t vq_k_13bit = 0;               // 8192
    std::uint32_t vq_k       = 0;               // 4096
};

// Engram n-gram retrieval: before layers 1 and 14, n-grams of orders 2-4 over a 99,092-id
// compressed vocabulary, 8 hash heads per order, 24 rows of 256 values per layer and token; the
// tables hold 384,006,168 and 384,016,682 rows and live on an SSD/host volume (design §4).
struct EngramConfig {
    std::array<std::uint32_t, 2> layers = {1, 14}; // zero-based layers the retrieval precedes
    std::uint32_t min_order   = 0; // 2
    std::uint32_t max_order   = 0; // 4
    std::uint32_t vocab       = 0; // 99092 compressed vocabulary
    std::uint32_t hash_heads  = 0; // 8 per order
    std::uint32_t rows_per_token = 0; // 24 rows per layer and token
    std::uint32_t values_per_row = 0; // 256
    std::uint64_t table_rows[2] = {0, 0}; // 384,006,168 and 384,016,682
};

// DSpark / MTP drafter: 3 blocks (indices 40-42, tensors mtp.0-2), window attention, mHC, a MoE of
// 128 experts top-3, conditioned on layers 37-39; 5 draft positions per pass (anchor + 4 noise,
// id 128799); Markov head of rank 256; confidence head (design §4).
struct DSparkConfig {
    std::uint32_t blocks        = 0; // 3
    std::uint32_t experts       = 0; // 128
    std::uint32_t top_k         = 0; // 3
    std::uint32_t draft_positions = 0; // 5
    std::uint32_t noise_token_id = 0; // 128799
    std::uint32_t markov_rank   = 0; // 256
    std::uint32_t condition_from = 0; // conditioned on layers 37-39
    bool          has_confidence_head = false;
};

// DeepSeek-ViT vision tower: 32 layers x 1024 plus an aligner (0.97 GB BF16) (design §4).
struct VisionConfig {
    std::uint32_t layers = 0; // 32
    std::uint32_t width  = 0; // 1024
    bool          has_aligner = false;
};

// RoPE: compressed layers use theta=160000 with YaRN (factor 16 over 65536, beta 32/1); layers 0-1
// and DSpark use theta=10000 without YaRN (design §4).
struct RopeConfig {
    float theta      = 0;
    float yarn_factor = 1.0F; // 1 = none
    std::uint32_t original_span = 0; // 65536 (YaRN base)
};

struct TextConfig {
    std::uint32_t hidden_size      = 0; // H = 5120
    std::uint32_t vocab_size       = 0; // 129280 (128000 BPE + 1283 added)
    std::uint32_t num_hidden_layers = 0; // 40 (0-19 encoder, 20-39 decoder)
    std::uint32_t max_position_embeddings = 0; // 1048576
    float          rms_norm_eps    = 0; // 1e-20, weight multiplies
    std::int32_t   eos_token_id    = 0;
    bool           untied_embedding = false; // untied embedding and head; final RMSNorm after last collapse

    MhcConfig      mhc;
    AttentionConfig attention;
    IndexerConfig  indexer;
    SparseAttentionConfig sparse;
    MoEConfig      moe;
    EngramConfig   engram;
    DSparkConfig   dspark;
    VisionConfig   vision;
    RopeConfig     rope;

    // The lossless route (LoadOptions::lossless): one scored window per call, every operation
    // correctly rounded. The design reference (LoadOptions::reference, with lossless).
    bool lossless = false;
    bool design_reference = false;
};

struct Config {
    TextConfig text;
};

// Parse the artifact's recorded configuration. Throws artifact::ArtifactError on a missing,
// ill-typed or out-of-range dimension, or an architecture/model_type mismatch.
[[nodiscard]] Config parse_config(const artifact::Directory& directory, const LoadOptions& options);

} // namespace infernix::models::deepseek_v41
