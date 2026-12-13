#pragma once

// The ALDRISE Q4-DSpark-16 drafter's Ops (docs/tasks/20261211-aldrise-dspark16-port-tasks.md): the
// block-diffusion drafter of Qwen4-35B-A3B. Unlike DFlash/DFlash2 (which propose over the target's
// full vocabulary through a candidate selector), this drafter proposes over a 32,768-token
// sub-vocabulary through an INT8 DP4A Markov table and an 8-table WideEngram-56 hashed memory,
// conditioned on the target's tap5 features plus a hyper-connection 4-stream projection.
//
// A drafter decides only which tokens are proposed: verification computes every output on the
// target's decode route, so these Ops are deterministic and each column's result depends on its own
// inputs alone, with the reference's rounding points; they are qualified against FP64 oracles, not
// against another engine's bits.
//
// Layouts. The conditioning projections (`hp`, `q34`, `q56`, the head logits `base`) are one
// contiguous vector per column: `hp[column * rank + r]`, `q34[column * gate_dim + g]`,
// `base[column * draft_vocab + v]`. This is exactly the head GEMM's `[N, T]` output (dimension zero
// stored fastest) and the layout the reference's per-slot kernels read (`d_hp[j * 256 + r]`,
// `base_bf16 + j * V_sub`). The quantized Engram vector is contiguous per column
// (`ei8[column * rank + r]`); the candidate plane is `cand_ids[k * pitch + column]` /
// `cand_lprobs[k * pitch + column]`, where `pitch` is that plane's row (`pitch == 0` means the
// plane's column count).
//
// A call processes `columns` batch rows. The drafter runs its head one draft slot at a time (the
// per-column loop in dspark16_propose, like the reference's `run_dspark_head`), so every operator
// resolves a row's global column as `column_offset + row * column_stride`: a Program that packs a
// request's block columns contiguously and runs slot j passes `column_stride = K`,
// `column_offset = j` and the full planes, while a call over contiguous columns leaves both zero.
// The Engram history is one {t5,t4,t3,t2,t1} row per batch row (`history[row * 5 + i]`), and
// `dspark16_select` rolls a row forward with the token it selected, so slot j is conditioned on the
// drafts [0,j).
//
// Shapes: H = 2048 (the target's hidden width), 16 query heads and 2 KV heads of 128, MLP 6144,
// a block of 16 rows (the anchor and 15 masks), Markov/Engram rank 256, Engram gate 64, Engram
// slots 524,288, sub-vocabulary 32,768.

#include "infernix/ops/sampling.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace infernix::ops::aldrise {

inline constexpr std::int32_t kDSpark16Block        = 16; // the anchor + 15 masks
inline constexpr std::int32_t kDSpark16Rank        = 256; // the selector / Markov / Engram rank
inline constexpr std::int32_t kDSpark16GateDim     = 64;  // the Engram q/k projection width
inline constexpr std::int32_t kDSpark16DraftVocab  = 32768; // the sub-vocabulary
inline constexpr std::int32_t kDSpark16EngramSlots = 524288; // the WideEngram-56 tables' slots
inline constexpr std::int32_t kDSpark16EngramOrders = 4;   // orders 3,4,5,6 (two hashes each = 8 tables)
inline constexpr std::int32_t kDSpark16History     = 5;    // the Engram's 5-token history {t5,t4,t3,t2,t1}
inline constexpr std::int32_t kDSpark16Candidates  = 16;   // top-k candidates per position

// The tap5_hc4 conditioning: the target's tap5 features (the stream means of the completed target
// layers) projected by fc, plus the hyper-connection 4-stream projected by fc_hc4, summed and
// RMSNormed. out = bf16((fc(tap5) + fc_hc4(hc4)) * rsqrt(sum((fc+hc4)^2) * (1/H) + eps) * w).
struct DSpark16ConditionArgs {
    const std::uint16_t* tap5   = nullptr; // BF16 [columns][taps * H]
    const std::uint16_t* hc4    = nullptr; // BF16 [columns][4 * H]
    std::int32_t columns        = 0;
    std::int32_t hidden         = 0;       // H: the target's hidden width
    const std::uint16_t* fc    = nullptr; // BF16 [H][taps * H]
    const std::uint16_t* fc_hc4 = nullptr; // BF16 [H][4 * H]
    const std::uint16_t* norm  = nullptr; // BF16 [H]
    std::uint16_t* out         = nullptr; // BF16 [columns][H]
    std::int32_t taps          = 0;
    float eps                  = 1e-6F;
};
void dspark16_condition(const DSpark16ConditionArgs& args, cudaStream_t stream);

// The WideEngram-56 hashed memory and the INT8 DP4A Markov modulation for one draft slot. The
// 5-token history {t5,t4,t3,t2,t1} hashes (62-bit, bit-exact to the reference) into eight tables
// (orders 3,4,5,6 x two hashes); the q/k projections and the gate scalars modulate the Engram
// vector, which is quantized symmetrically to INT8 with a per-column scale.
struct DSpark16EngramArgs {
    const float* hp        = nullptr; // FP32 [columns][rank]: dot(sel_hidden_proj[r], hidden)
    const float* q34       = nullptr; // FP32 [columns][gate_dim]: dot(eng_q_proj[g], hidden)
    const float* q56       = nullptr; // FP32 [columns][gate_dim]: dot(eng_q_proj_56[g], hidden)
    const std::uint16_t* sel_pred_cb = nullptr; // BF16 [vocab][rank]: the predecessor codebook
    const std::int32_t* history      = nullptr; // I32 [columns][5]: {t5,t4,t3,t2,t1} per batch row
    const std::uint16_t* engram_tables[8] = {}; // BF16 [slots_i][rank], i = 0..7
    const std::uint16_t* k_proj      = nullptr; // BF16 [gate_dim][rank]
    const std::uint16_t* k_proj_56   = nullptr; // BF16 [gate_dim][rank]
    float gate_scale   = 0;
    float gate_bias   = 0;
    float gate_scale_56 = 0;
    float gate_bias_56  = 0;
    std::int32_t slots_34 = 0; // the orders 3,4 tables' slot count
    std::int32_t slots_56 = 0; // the orders 5,6 tables' slot count
    std::int32_t columns   = 0; // the batch rows this call processes
    std::int32_t column_stride = 0; // a row's global-column stride (0 = 1)
    std::int32_t column_offset = 0; // the first row's global column
    std::int32_t rank      = 0;
    std::int32_t vocab     = 0; // the target vocabulary (the predecessor codebook's rows)
    std::int32_t gate_dim  = 0; // the Engram q/k projection width (64)
    std::int8_t* ei8       = nullptr; // out: INT8 [columns][rank] the modulated Engram vector
    float* esc              = nullptr; // out: FP32 [columns] the per-column scale
};
void dspark16_engram(const DSpark16EngramArgs& args, cudaStream_t stream);

// The INT8 DP4A Markov scoring and the exact top-k over the sub-vocabulary. For each draft slot
// and each sub-vocabulary row v: score = (base[v][column] + dp4a(ei8[column], markov_q8[v]) *
// markov_sc[v] * esc[column]) * inv_temp; rows beyond the Markov vocabulary take the extended-BPE
// prior (base[v][column] + ext_bias) * inv_temp. The top-k candidates are returned with their
// sub-vocabulary ids and their full-vocabulary log-probabilities.
struct DSpark16MarkovArgs {
    const std::uint16_t* base = nullptr; // BF16 [columns][draft_vocab]: the lm_head logits
    const std::int32_t* markov_q8 = nullptr; // INT32 [draft_vocab][rank/4]: 4x INT8 codes packed LE per INT32
    const float* markov_sc       = nullptr; // FP32 [draft_vocab]
    const std::int8_t* ei8       = nullptr; // INT8 [columns][rank] (dspark16_engram's output)
    const float* esc              = nullptr; // FP32 [columns] (dspark16_engram's output)
    std::int32_t columns   = 0; // the batch rows this call processes
    std::int32_t column_stride = 0; // a row's global-column stride (0 = 1)
    std::int32_t column_offset = 0; // the first row's global column
    std::int32_t draft_vocab = 0;
    std::int32_t markov_vocab = 0; // the rows with a Markov entry (<= draft_vocab)
    std::int32_t rank      = 0; // the Markov / Engram rank (256)
    std::int32_t pitch     = 0; // the candidate plane's row pitch (0 = its column count)
    float inv_temp = 1.0F;
    float ext_bias = -0.65F;
    float draft_temp_cap = 0.0F; // > 0: 0-TV proposal temp cap (T_draft = min(T, cap)) when configs != nullptr & !gumbel_max
    const SamplingConfig* configs = nullptr; // optional device [columns]: reads temperature per row
    void* scratch          = nullptr; // device scratch of dspark16_markov_scratch_bytes(columns, draft_vocab)
    std::int32_t* cand_ids = nullptr; // out: I32 [columns][kDSpark16Candidates] sub-vocab ids
    float* cand_lprobs    = nullptr; // out: FP32 [columns][kDSpark16Candidates] log-probs
};
[[nodiscard]] std::size_t dspark16_markov_scratch_bytes(std::int32_t columns, std::int32_t draft_vocab);
void dspark16_markov_score_topk(const DSpark16MarkovArgs& args, cudaStream_t stream);

// The sub-vocabulary selector: remap the top-k candidates to target ids, pick the draft (greedy
// when configs is null or temperature <= 0, else sampled from the renormalized top-k proposal law),
// write the [kDSpark16Candidates, pitch] (candidate-fastest) candidates and proposal_q planes and
// top-1 confidence, and roll the 5-token Engram history forward with the chosen token.
struct DSpark16SelectArgs {
    const float* cand_lprobs = nullptr;  // FP32 [C][pitch]: the full-vocabulary log-probabilities
    const std::int32_t* cand_ids = nullptr; // I32 [C][pitch]: the sub-vocabulary candidate ids
    const std::int32_t* sub_ids = nullptr;  // I32 [draft_vocab]: sub-vocabulary -> target id
    std::int32_t columns     = 0; // the batch rows this call processes
    std::int32_t column_stride = 0; // input global-column stride (0 = 1)
    std::int32_t column_offset = 0; // input first row's global column
    std::int32_t out_column_stride = 0; // output global-column stride (0 = use column_stride)
    std::int32_t out_column_offset = -1; // output first row's global column (<0 = use column_offset)
    std::int32_t pitch       = 0; // the input candidate row pitch (0 = its column count)
    const SamplingConfig* configs = nullptr; // optional device [columns]: temperature and seed
    const std::int32_t* frontiers = nullptr; // optional device [columns]: anchor position (for seed key)
    std::int32_t slot        = 0; // draft slot index within the block (0..K-1)
    std::int32_t* candidates = nullptr; // out: I32 [C, pitch] (candidate-fastest) remapped target ids
    std::int32_t* drafts     = nullptr; // out: I32 [columns] the chosen candidate's target id
    float* proposal_q       = nullptr;  // out: FP32 [C, pitch] (candidate-fastest) proposal law
    float* confidence       = nullptr;  // out: FP32 [columns]: the top-1 probability (T = 1)
    std::int32_t* history   = nullptr;  // I32 [columns][5], shifted in place (nullable)
};
void dspark16_select(const DSpark16SelectArgs& args, cudaStream_t stream);

// Unmask the first `unmasked` draft tokens of each row into block columns 1..unmasked of the
// [width][batch] ids plane (drafts are the [drafts_pitch][batch] draft tokens); the anchor
// column and the mask tail are untouched. The pass-2 trunk conditioning of the 2-pass head.
void dspark16_prep_pass2(std::int32_t* ids, const std::int32_t* drafts, std::int32_t width,
                         std::int32_t batch, std::int32_t drafts_pitch, std::int32_t unmasked,
                         cudaStream_t stream);

// Clamp each batch row's valid-column count to [0, max_valid] into `out` (used by two-pass
// proposal pass 1 when the causal trunk runs on a prefix width smaller than the full block).
void dspark16_clamp_valid(const std::int32_t* valid_in, std::int32_t* valid_out, std::int32_t batch,
                          std::int32_t max_valid, cudaStream_t stream);

} // namespace infernix::ops::aldrise
