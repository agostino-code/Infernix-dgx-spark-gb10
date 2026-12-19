#pragma once

// The MLA attention sub-block of DeepSeek-V4.1 (docs/maintainer/deepseek_v4_1-flash-design.md §7).
// The window-only path serves the ratio-0 layers (0, 1) and the DSpark towers. The compressed
// path serves the ratio > 0 layers: the kv-source layers build the compressed KV (the compressor,
// the interleaved RoPE at the ratio positions, fp4_quant(16, e4m3 scale)) into the sequence's
// shared buffer; a sequence shorter than the indexer's top-512 selects every reachable
// compressed position (the reference's `need_scores == false` branch).

#include "core/arena.h"
#include "models/deepseek_v41/execution/parameters.h"

#include <cuda_runtime.h>

namespace infernix::models::deepseek_v41::execution {

// Prefill of one sequence (T tokens, positions[t] the absolute position of token t; the window
// entries of each query are its previous 127 positions and itself). x is the attention input
// BF16 [H, T] (rms_norm(hc_pre(...), attn_norm)); out is BF16 [H, T].
void attention_prefill_window(const AttentionParameters& a, const TextConfig& c, const Tensor& x,
                              const Tensor& positions, Tensor& out, WorkspaceArena& arena,
                              cudaStream_t stream, Tensor* ring = nullptr);

// The indexer of a compressed layer (design §4; ds41_ref.py `Layer.indexer`). The sequence's
// shared state (index_k, topk_idxs, candidate) lives in the forward; the kv-source layers build
// index_k from the compressed latent (wk linear, k_norm, RoPE at the compressed positions,
// fp4_quant(32, e8m0)); the index-source layers build topk_idxs; the candidate-source layer
// (20) publishes the candidate block mask when ceil(clen/8) > level1_blocks and the later
// Reindex layers mask their scores by it. A sequence with clen <= topk (or <= level1_blocks
// blocks) selects every reachable compressed position without scores.
struct IndexerLayer {
    const IndexerParameters* weights = nullptr;
    bool index_source  = false;
    bool builds_key    = false;  // the kv-source layers: index_k from the latent
    bool candidate_source = false;
    bool uses_candidate   = false;
    std::int32_t topk          = 0; // 512
    std::int32_t block_size    = 0; // 8
    std::int32_t level1_blocks = 0; // 2048
};

struct IndexerState {
    Tensor index_k;      // BF16 [128, T] (the prefix clen): the fp4-quantised index keys
    Tensor topk_idxs;    // I32 [topk_width, T]: the selected compressed positions (offset T, -1 none)
    Tensor candidate;    // U8 [ceil(clen / block_size), T]
    std::int32_t topk_width = 0;
    bool has_candidate = false;
};

// The indexer selection of one index-source layer: the q and wts projections, the scores, the
// candidate blocks (candidate-source layer when ceil(clen / block_size) > level1_blocks, published
// into state->candidate for the later Reindex layers) and the top-k into state->topk_idxs. `x` is
// the attention input BF16 [H, T]; `qr` the rms_norm'ed q_a output BF16 [q_lora_rank, T]
// (act_quant'ed before the q_b linear); `state->index_k` holds the index keys [128, clen].
void indexer_select(const IndexerLayer& indexer, IndexerState& state, const TextConfig& c,
                    std::int32_t ratio, const Tensor& x, const Tensor& qr, const Tensor& positions,
                    WorkspaceArena& arena, cudaStream_t stream);

// The window-only attention of a DSpark tower over the block (design §9; ds4-dfm-rs
// `v41_draft_attention`): the KV history `history` BF16 [512, rows] (the confirmed positions
// projected from main_x, already roped and MX8-quantised) plus the block's own KV; every block
// query sees every history row and every block row (non-causal full block). x is [H, B],
// positions [B] the block's absolute positions (theta 10000, no YaRN), out [H, B].
void attention_prefill_block(const AttentionParameters& a, const TextConfig& c, const Tensor& x,
                             const Tensor& positions, const Tensor& history, Tensor& out,
                             WorkspaceArena& arena, cudaStream_t stream);

// One compressed layer: ratio 2 (L2-19) or 1 (L20-39). `comp` is non-null on the kv-source
// layers (2, 8, 14, 20), which rebuild `compress_kv` ([512, T / ratio] BF16, the shared state) from
// the attention input; the other layers read it. `indexer` is non-null on the index-source
// layers (2, 8, 14, 20, 24, 28, 32, 36) when the top-k selection needs scores; `state` is the
// shared per-sequence indexer state (always passed on compressed layers). `positions` are the
// token positions and `pos_comp` the compressed entries' RoPE positions (i * ratio, length
// T / ratio).
void attention_prefill_compressed(const AttentionParameters& a, const CompressorParameters* comp,
                                  const IndexerLayer* indexer, IndexerState* state,
                                  const TextConfig& c, std::int32_t ratio, const Tensor& x,
                                  const Tensor& positions, const Tensor& pos_comp,
                                  Tensor& compress_kv, Tensor& out, WorkspaceArena& arena,
                                  cudaStream_t stream, Tensor* ring = nullptr);

// ---- Decode (T = 1) -------------------------------------------------------------------------
// The decode step continues a sequence whose state lives outside the forward: per layer the
// window ring [kv_lora_rank, 128] (slot = position % 128: the last 128 per-position KV rows),
// per kv-source group the compressed rows [kv_lora_rank, cap] and the indexer keys
// [index_head_dim, cap], and the compressor's pending attention input for the ratio-2 groups
// (design §7; the reference's win / comp_kv / index_k / cpre state). The position p determines
// the valid extents: the reachable compressed positions are (p + 1) / ratio.

// The per-step indexer selection of one decode token: the selected compressed positions as
// kv_all offsets (128 + position, the window rows precede the compressed rows), the top-k width
// (0 while no compressed position is reachable) and the token's candidate block mask.
struct DecodeIndexerStep {
    Tensor topk_idxs;      // I32 [topk] (or empty while topk_width == 0)
    Tensor candidate;      // U8 [ceil(clen / block_size)] (used by the candidate-source layer and later)
    std::int32_t topk_width = 0;
    bool has_candidate = false;
};

// The indexer selection of one decode token at `pos` over the `clen` reachable compressed
// positions (the group's index keys [128, clen]); the top-k must not exceed 512.
void indexer_select_step(const IndexerLayer& indexer, DecodeIndexerStep& step, const TextConfig& c,
                         const Tensor& x, const Tensor& qr, std::int32_t pos, std::int32_t clen,
                         const Tensor& index_k, WorkspaceArena& arena, cudaStream_t stream);

// The window-only decode layers (0, 1): the query and the per-position KV at `pos`, the new row
// stored into `ring` at slot pos % 128, the window = the previous 127 positions and itself.
void attention_decode_window(const AttentionParameters& a, const TextConfig& c, const Tensor& x,
                             std::int32_t pos, Tensor& ring, Tensor& out, WorkspaceArena& arena,
                             cudaStream_t stream);

// A compressed decode layer: the new per-position row into `ring`; on the kv-source layers the
// compressor appends the completed group's row to `comp_kv` (ratio 1: every position; ratio 2:
// every odd position, consuming the pending input `prev_x` from the previous step and storing the
// even position's input there); the indexer selection appends the keys into `index_k` and selects
// the token's top-k; the attention rows are [the ring | the clen compressed rows]. `comp`,
// `indexer` are non-null as in the prefill; `prev_x` is non-null only for the ratio-2 kv-source
// layers (BF16 [hidden_size]).
void attention_decode_compressed(const AttentionParameters& a, const CompressorParameters* comp,
                                 const IndexerLayer* indexer, const TextConfig& c, std::int32_t ratio,
                                 const Tensor& x, std::int32_t pos, Tensor& ring, Tensor& comp_kv,
                                 Tensor& index_k, Tensor* prev_x, DecodeIndexerStep& step,
                                 Tensor& out, WorkspaceArena& arena, cudaStream_t stream);

}  // namespace infernix::models::deepseek_v41::execution
