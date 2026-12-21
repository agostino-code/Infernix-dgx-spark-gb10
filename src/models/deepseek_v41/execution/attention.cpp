// infernix::models::deepseek_v41 - the MLA attention sub-block: the Q/KV projections (the ggml
// Q4_K skeleton), the q/kv RRMS norms, the interleaved RoPE, the MX8 kv quantisation, the sparse
// attention, the inverse RoPE, the MX8 output quantisation, the 8-group output projection and
// output_b.

#include "models/deepseek_v41/execution/attention.h"

#include "infernix/ops/act_quant.h"
#include "infernix/ops/compressor.h"
#include "infernix/ops/fp4_quant.h"
#include "infernix/ops/ggml_linear.h"
#include "infernix/ops/indexer_candidate_blocks.h"
#include "infernix/ops/indexer_scores.h"
#include "infernix/ops/indexer_topk.h"
#include "infernix/ops/linear.h"
#include "infernix/ops/rope_interleaved.h"
#include "infernix/ops/rows.h"
#include "infernix/ops/rmsnorm.h"
#include "infernix/ops/sparse_attention.h"
#include "infernix/ops/window_indices.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace infernix::models::deepseek_v41::execution {
namespace {

// The base RoPE theta of the ratio-0 layers and the DSpark towers (the compressed theta is in the
// config; the 1214 release's base theta is fixed at 10000).
constexpr float kBaseRopeTheta = 10000.0F;

void project(const Tensor& x, const LinearParameters& p, Tensor& out, WorkspaceArena& arena,
             cudaStream_t stream) {
    if (p.is_ggml()) {
        ops::ggml_linear(x, p.ggml, out, nullptr, 0, arena, stream);
    } else {
        ops::linear(x, p.weight, out, p.policy, arena, stream);
    }
}

// The rotated query [512, 64, T] from the attention input (the q_a linear, q_a_norm, q_b linear,
// interleaved RoPE at `positions`).
void query(const AttentionParameters& a, const TextConfig& c, const Tensor& x, const Tensor& positions,
           float theta, float factor, std::int32_t original_span, Tensor& q, Tensor& qr,
           WorkspaceArena& arena, cudaStream_t stream) {
    const auto& at = c.attention;
    const std::int32_t heads = static_cast<std::int32_t>(at.heads), hd = static_cast<std::int32_t>(at.head_dim);
    const std::int32_t qw = static_cast<std::int32_t>(at.q_lora_rank);
    const std::int32_t rot = static_cast<std::int32_t>(at.rotated_dim);
    const std::int32_t T = x.ne[1];
    Tensor qr_raw = arena.alloc(DType::BF16, {qw, T});
    Tensor xq = arena.alloc(DType::BF16, {static_cast<std::int32_t>(c.hidden_size), T});
    ops::act_quant(x, xq, 32);
    project(xq, a.q_a, qr_raw, arena, stream);
    ops::rmsnorm(qr_raw, a.q_a_norm, c.rms_norm_eps, false, qr, stream);
    Tensor qrq = arena.alloc(DType::BF16, {qw, T});
    ops::act_quant(qr, qrq, 32);
    project(qrq, a.q_b, q, arena, stream);
    Tensor q3(q.data, DType::BF16, {hd, heads, T});
    ops::rope_interleaved(positions, q3, hd, heads, rot, theta, factor, original_span, 32.0F, 1.0F, false);
}

// The rotated, MX8-quantised per-position KV [512, T].
void per_position_kv(const AttentionParameters& a, const TextConfig& c, const Tensor& x,
                     const Tensor& positions, float theta, float factor, std::int32_t original_span,
                     Tensor& kvq, WorkspaceArena& arena, cudaStream_t stream) {
    const auto& at = c.attention;
    const std::int32_t kvw = static_cast<std::int32_t>(at.kv_lora_rank);
    const std::int32_t rot = static_cast<std::int32_t>(at.rotated_dim);
    const std::int32_t T = x.ne[1];
    Tensor kv = arena.alloc(DType::BF16, {kvw, T});
    Tensor kvn = arena.alloc(DType::BF16, {kvw, T});
    Tensor xq = arena.alloc(DType::BF16, {static_cast<std::int32_t>(c.hidden_size), T});
    ops::act_quant(x, xq, 32);
    project(xq, a.kv, kv, arena, stream);
    ops::rmsnorm(kv, a.kv_norm, c.rms_norm_eps, false, kvn, stream);
    Tensor kv3(kvn.data, DType::BF16, {kvw, 1, T});
    ops::rope_interleaved(positions, kv3, kvw, 1, rot, theta, factor, original_span, 32.0F, 1.0F, false);
    ops::act_quant(kvn, kvq, 32);
}

// sparse_attention(q, kv_rows, sinks, idxs) -> inverse RoPE -> act_quant -> the 8-group output_a
// (split_rows + one ggml linear per group + join_rows) -> output_b. `q` is [512, 64, T] - its
// memory is [32768, T]; `kv_rows` is [512, N] (the window rows, then the compressed rows).
void output(const AttentionParameters& a, const TextConfig& c, const Tensor& q, const Tensor& kv_rows,
            const Tensor& positions, const Tensor& idxs, float theta, float factor,
            std::int32_t original_span, Tensor& out, WorkspaceArena& arena, cudaStream_t stream) {
    const auto& at = c.attention;
    const std::int32_t heads = static_cast<std::int32_t>(at.heads), hd = static_cast<std::int32_t>(at.head_dim);
    const std::int32_t groups = static_cast<std::int32_t>(at.out_groups);
    const std::int32_t o_lora = static_cast<std::int32_t>(at.o_lora);
    const std::int32_t rot = static_cast<std::int32_t>(at.rotated_dim);
    const std::int32_t T = q.ne[1];
    const std::int32_t group_in = heads / groups * hd;
    Tensor o = arena.alloc(DType::BF16, {heads * hd, T});
    Tensor oc = arena.alloc(DType::BF16, {heads * hd, T});
    {
        Tensor q3(q.data, DType::BF16, {hd, heads, T});
        Tensor o3(o.data, DType::BF16, {hd, heads, T});
        ops::sparse_attention(q3, kv_rows, a.sinks, idxs, o3, 1.0F / std::sqrt(static_cast<float>(hd)));
        ops::rope_interleaved(positions, o3, hd, heads, rot, theta, factor, original_span, 32.0F, 1.0F, true);
    }
    ops::act_quant(o, oc, 32);
    std::vector<Tensor> group_in_tensors;
    for (std::int32_t g = 0; g < groups; ++g) {
        group_in_tensors.push_back(arena.alloc(DType::BF16, {group_in, T}));
    }
    {
        std::vector<Tensor*> outs;
        for (auto& t : group_in_tensors) outs.push_back(&t);
        ops::split_rows(oc, outs, stream);
    }
    std::vector<Tensor> group_out_tensors;
    for (std::int32_t g = 0; g < groups; ++g) {
        group_out_tensors.push_back(arena.alloc(DType::BF16, {o_lora, T}));
    }
    if (a.output_a.is_ggml()) {
        std::vector<std::int32_t> bounds;
        for (std::int32_t g = 0; g <= groups; ++g) bounds.push_back(g * o_lora);
        const auto split = ops::ggml_split_segments(a.output_a.ggml, group_in, bounds);
        for (std::int32_t g = 0; g < groups; ++g) {
            std::vector<ops::GgmlSegment> segs;
            for (auto seg : split) {
                if (seg.output == g) {
                    seg.output = 0;
                    segs.push_back(seg);
                }
            }
            ops::ggml_linear(group_in_tensors[static_cast<std::size_t>(g)], segs,
                             group_out_tensors[static_cast<std::size_t>(g)], nullptr, 0, arena, stream);
        }
    } else {
        // A native BF16 output_a (the DSpark towers import it as BF16): one sub-weight per
        // group's [o_lora, group_in] row block.
        const Weight& w = a.output_a.weight;
        if (w.qtype != QType::BF16 || w.n != static_cast<std::int32_t>(at.out_groups) * o_lora ||
            w.k != group_in) {
            throw std::invalid_argument(
                "deepseek_v41 attention: output_a must be the ggml Q4_K skeleton or BF16 [groups*o_lora, group_in]");
        }
        const auto* base = static_cast<const std::uint8_t*>(w.qdata);
        for (std::int32_t g = 0; g < groups; ++g) {
            Weight sub = w;
            sub.qdata = base + static_cast<std::size_t>(g) * o_lora * group_in * 2;
            if (w.payload == w.qdata) sub.payload = sub.qdata;
            sub.n = o_lora;
            ops::linear(group_in_tensors[static_cast<std::size_t>(g)], sub,
                        group_out_tensors[static_cast<std::size_t>(g)], ops::LinearPolicy::A16Only,
                        arena, stream);
        }
    }
    Tensor oa = arena.alloc(DType::BF16, {groups * o_lora, T});
    {
        std::vector<const Tensor*> ins;
        for (const auto& t : group_out_tensors) ins.push_back(&t);
        ops::join_rows(ins, oa, stream);
    }
    Tensor oaq = arena.alloc(DType::BF16, {groups * o_lora, T});
    ops::act_quant(oa, oaq, 32);
    project(oaq, a.output_b, out, arena, stream);
}

// The prefill's ring seed: the last min(T, 128) per-position KV rows into the window ring at
// their slots (position % 128). The prefill positions are 0 .. T-1.
void store_window_rows(const Tensor& kvq, Tensor& ring, cudaStream_t stream) {
    const std::int32_t kvw = kvq.ne[0], T = kvq.ne[1];
    const std::int32_t rows = std::min<std::int32_t>(T, 128);
    for (std::int32_t i = 0; i < rows; ++i) {
        const std::int32_t pos = T - rows + i;
        if (cudaMemcpyAsync(static_cast<std::uint8_t*>(ring.data) +
                                static_cast<std::size_t>(pos & 127) * kvw * 2,
                            static_cast<const std::uint8_t*>(kvq.data) +
                                static_cast<std::size_t>(pos) * kvw * 2,
                            static_cast<std::size_t>(kvw) * 2, cudaMemcpyDeviceToDevice,
                            stream) != cudaSuccess) {
            throw std::runtime_error("deepseek_v41 attention: the window ring copy failed");
        }
    }
}

}  // namespace

void indexer_select(const IndexerLayer& indexer, IndexerState& state, const TextConfig& c,
                    std::int32_t ratio, const Tensor& x, const Tensor& qr, const Tensor& positions,
                    WorkspaceArena& arena, cudaStream_t stream) {
    if (indexer.weights == nullptr || indexer.topk <= 0 || indexer.block_size <= 0) {
        throw std::invalid_argument("deepseek_v41 indexer: the weights, topk and block size are required");
    }
    const auto& at = c.attention;
    const auto& ic = c.indexer;
    const std::int32_t T = x.ne[1];
    const std::int32_t clen = T / ratio;
    const std::int32_t heads_idx = static_cast<std::int32_t>(ic.heads);
    const std::int32_t hd_idx = static_cast<std::int32_t>(ic.head_dim);
    const float theta = c.rope.theta, factor = c.rope.yarn_factor;
    const std::int32_t orig = c.rope.original_span;
    const std::int32_t topk = std::min(indexer.topk, clen);
    if (topk <= 0) {
        throw std::invalid_argument("deepseek_v41 indexer: the top-k must be positive");
    }
    const std::int32_t nb = (clen + indexer.block_size - 1) / indexer.block_size;
    const bool need_scores = topk < clen || (indexer.candidate_source && nb > indexer.level1_blocks);
    if (!need_scores) {
        std::vector<std::int32_t> host(static_cast<std::size_t>(topk) * T);
        for (std::int32_t t = 0; t < T; ++t) {
            const std::int32_t lens = (t + 1) / ratio;
            for (std::int32_t j = 0; j < topk; ++j)
                host[static_cast<std::size_t>(j) + static_cast<std::size_t>(topk) * t] =
                    j < lens ? j + T : -1;
        }
        if (cudaMemcpyAsync(state.topk_idxs.data, host.data(), host.size() * 4,
                            cudaMemcpyHostToDevice, stream) != cudaSuccess) {
            throw std::runtime_error("deepseek_v41 indexer: the top-k table copy failed");
        }
        state.topk_width = topk;
        if (indexer.candidate_source) state.has_candidate = false;
        return;
    }
    auto scope = arena.scope();
    Tensor qrq = arena.alloc(DType::BF16, {static_cast<std::int32_t>(at.q_lora_rank), T});
    ops::act_quant(qr, qrq, 32);
    Tensor qi = arena.alloc(DType::BF16, {heads_idx * hd_idx, T});
    project(qrq, indexer.weights->q_b, qi, arena, stream);
    Tensor qi3(qi.data, DType::BF16, {hd_idx, heads_idx, T});
    ops::rope_interleaved(positions, qi3, hd_idx, heads_idx,
                          static_cast<std::int32_t>(at.rotated_dim), theta, factor, orig, 32.0F,
                          1.0F, false);
    Tensor qiq = arena.alloc(DType::BF16, {heads_idx * hd_idx, T});
    ops::fp4_quant(qi, qiq, 32, ops::Fp4Scale::E8m0PerBlock);
    Tensor wts = arena.alloc(DType::BF16, {heads_idx, T});
    project(x, indexer.weights->proj, wts, arena, stream);
    Tensor scores = arena.alloc(DType::FP32, {clen, T});
    const float scale = 1.0F / std::sqrt(static_cast<float>(hd_idx * heads_idx));
    ops::indexer_scores(Tensor(qiq.data, DType::BF16, {hd_idx, heads_idx, T}),
                        Tensor(state.index_k.data, DType::BF16, {hd_idx, clen}), wts, scores,
                        heads_idx, hd_idx, scale);
    Tensor lens = arena.alloc(DType::I32, {T});
    {
        std::vector<std::int32_t> host(static_cast<std::size_t>(T));
        for (std::int32_t t = 0; t < T; ++t) host[static_cast<std::size_t>(t)] = (t + 1) / ratio;
        if (cudaMemcpyAsync(lens.data, host.data(), host.size() * 4, cudaMemcpyHostToDevice,
                            stream) != cudaSuccess) {
            throw std::runtime_error("deepseek_v41 indexer: the lens copy failed");
        }
    }
    Tensor cand_view(state.candidate.data, DType::U8, {nb, T});
    const bool publish = indexer.candidate_source && nb > indexer.level1_blocks;
    const Tensor* blocks = nullptr;
    if (publish) {
        ops::indexer_candidate_blocks(scores, lens, cand_view, indexer.level1_blocks,
                                      indexer.block_size);
        state.has_candidate = true;
    } else if (indexer.uses_candidate && state.has_candidate) {
        blocks = &cand_view;
    }
    Tensor topk_view(state.topk_idxs.data, DType::I32, {topk, T});
    ops::indexer_topk(scores, lens, blocks, topk_view, topk, T);
    state.topk_width = topk;
}

void attention_prefill_block(const AttentionParameters& a, const TextConfig& c, const Tensor& x,
                             const Tensor& positions, const Tensor& history, Tensor& out,
                             WorkspaceArena& arena, cudaStream_t stream) {
    const auto& at = c.attention;
    const std::int32_t B = x.ne[1];
    const std::int32_t rows = history.ne[1];
    const std::int32_t kvw = static_cast<std::int32_t>(at.kv_lora_rank);
    if (history.ne[0] != kvw) {
        throw std::invalid_argument("deepseek_v41 attention: the block history must be [kv_lora_rank, rows]");
    }
    auto scope = arena.scope();
    Tensor q = arena.alloc(DType::BF16, {static_cast<std::int32_t>(at.heads) * at.head_dim, B});
    Tensor qr = arena.alloc(DType::BF16, {static_cast<std::int32_t>(at.q_lora_rank), B});
    Tensor kvq = arena.alloc(DType::BF16, {kvw, B});
    query(a, c, x, positions, kBaseRopeTheta, 1.0F, 0, q, qr, arena, stream);
    per_position_kv(a, c, x, positions, kBaseRopeTheta, 1.0F, 0, kvq, arena, stream);
    // KV rows: the history, then the block's own rows.
    Tensor kv_all = arena.alloc(DType::BF16, {kvw, rows + B});
    if (cudaMemcpyAsync(kv_all.data, history.data, static_cast<std::size_t>(kvw) * rows * 2,
                        cudaMemcpyDeviceToDevice, stream) != cudaSuccess ||
        cudaMemcpyAsync(static_cast<std::uint8_t*>(kv_all.data) + static_cast<std::size_t>(kvw) * rows * 2,
                        kvq.data, static_cast<std::size_t>(kvw) * B * 2, cudaMemcpyDeviceToDevice,
                        stream) != cudaSuccess) {
        throw std::runtime_error("deepseek_v41 attention: the block KV assembly failed");
    }
    // Every block position sees every history row and every block row (full_block, non-causal).
    std::vector<std::int32_t> host(static_cast<std::size_t>(rows + B) * B);
    for (std::int32_t t = 0; t < B; ++t)
        for (std::int32_t j = 0; j < rows + B; ++j)
            host[static_cast<std::size_t>(j) + static_cast<std::size_t>(rows + B) * t] = j;
    Tensor idxs = arena.alloc(DType::I32, {rows + B, B});
    if (cudaMemcpyAsync(idxs.data, host.data(), host.size() * 4, cudaMemcpyHostToDevice, stream) !=
        cudaSuccess) {
        throw std::runtime_error("deepseek_v41 attention: the block index table copy failed");
    }
    output(a, c, q, kv_all, positions, idxs, kBaseRopeTheta, 1.0F, 0, out, arena, stream);
}

void attention_prefill_window(const AttentionParameters& a, const TextConfig& c, const Tensor& x,
                              const Tensor& positions, Tensor& out, WorkspaceArena& arena,
                              cudaStream_t stream, Tensor* ring) {
    const auto& at = c.attention;
    const std::int32_t T = x.ne[1];
    if (static_cast<std::int32_t>(c.sparse.sliding_window) != 128) {
        throw std::invalid_argument("deepseek_v41 attention: the sliding window must be 128");
    }
    auto scope = arena.scope();
    Tensor q = arena.alloc(DType::BF16, {static_cast<std::int32_t>(at.heads) * at.head_dim, T});
    Tensor qr = arena.alloc(DType::BF16, {static_cast<std::int32_t>(at.q_lora_rank), T});
    Tensor kvq = arena.alloc(DType::BF16, {static_cast<std::int32_t>(at.kv_lora_rank), T});
    Tensor idxs = arena.alloc(DType::I32, {128, T});
    query(a, c, x, positions, kBaseRopeTheta, 1.0F, 0, q, qr, arena, stream);
    per_position_kv(a, c, x, positions, kBaseRopeTheta, 1.0F, 0, kvq, arena, stream);
    if (ring != nullptr) store_window_rows(kvq, *ring, stream);
    ops::window_indices(positions, idxs, 128);
    output(a, c, q, kvq, positions, idxs, kBaseRopeTheta, 1.0F, 0, out, arena, stream);
}

void attention_prefill_compressed(const AttentionParameters& a, const CompressorParameters* comp,
                                  const IndexerLayer* indexer, IndexerState* state,
                                  const TextConfig& c, std::int32_t ratio, const Tensor& x,
                                  const Tensor& positions, const Tensor& pos_comp,
                                  Tensor& compress_kv, Tensor& out, WorkspaceArena& arena,
                                  cudaStream_t stream, Tensor* ring) {
    const auto& at = c.attention;
    const auto& ic = c.indexer;
    const std::int32_t T = x.ne[1];
    const std::int32_t kvw = static_cast<std::int32_t>(at.kv_lora_rank);
    const std::int32_t heads_idx = static_cast<std::int32_t>(ic.heads);
    const std::int32_t hd_idx = static_cast<std::int32_t>(ic.head_dim);
    if (ratio != 1 && ratio != 2) {
        throw std::invalid_argument("deepseek_v41 attention: the compression ratio must be 1 or 2");
    }
    if (T % ratio != 0) {
        throw std::invalid_argument("deepseek_v41 attention: the sequence length must be a multiple of the ratio");
    }
    if (state == nullptr) {
        throw std::invalid_argument("deepseek_v41 attention: the compressed layers need the indexer state");
    }
    const std::int32_t clen = T / ratio;
    const float theta = c.rope.theta, factor = c.rope.yarn_factor;
    const std::int32_t orig = c.rope.original_span;
    auto scope = arena.scope();
    Tensor q = arena.alloc(DType::BF16, {static_cast<std::int32_t>(at.heads) * at.head_dim, T});
    Tensor qr = arena.alloc(DType::BF16, {static_cast<std::int32_t>(at.q_lora_rank), T});
    Tensor kvq = arena.alloc(DType::BF16, {kvw, T});
    query(a, c, x, positions, theta, factor, orig, q, qr, arena, stream);
    per_position_kv(a, c, x, positions, theta, factor, orig, kvq, arena, stream);
    if (ring != nullptr) store_window_rows(kvq, *ring, stream);

    Tensor latent;
    if (comp != nullptr) {
        latent = arena.alloc(DType::BF16, {kvw, clen});
        ops::compressor(x, comp->kv, comp->has_gate ? &comp->gate : nullptr, comp->norm, latent, ratio,
                        c.rms_norm_eps, arena);
        // The indexer keys: rms_norm(linear(latent, wk), k_norm), the compressed-position RoPE, then
        // fp4_quant(32, e8m0) into the shared state (the kv-source layer has the indexer weights).
        if (indexer != nullptr && indexer->builds_key && indexer->weights != nullptr) {
            Tensor k = arena.alloc(DType::BF16, {hd_idx, clen});
            project(latent, indexer->weights->wk, k, arena, stream);
            Tensor kn = arena.alloc(DType::BF16, {hd_idx, clen});
            ops::rmsnorm(k, indexer->weights->k_norm, c.rms_norm_eps, false, kn, stream);
            Tensor kn3(kn.data, DType::BF16, {hd_idx, 1, clen});
            ops::rope_interleaved(pos_comp, kn3, hd_idx, 1, static_cast<std::int32_t>(at.rotated_dim),
                                  theta, factor, orig, 32.0F, 1.0F, false);
            Tensor ckv_view = Tensor(state->index_k.data, DType::BF16, {hd_idx, clen});
            ops::fp4_quant(kn, ckv_view, 32, ops::Fp4Scale::E8m0PerBlock);
        }
        Tensor latent3(latent.data, DType::BF16, {kvw, 1, clen});
        ops::rope_interleaved(pos_comp, latent3, kvw, 1, static_cast<std::int32_t>(at.rotated_dim),
                              theta, factor, orig, 32.0F, 1.0F, false);
        Tensor ckv_view(compress_kv.data, DType::BF16, {kvw, clen});
        ops::fp4_quant(latent, ckv_view, 16, ops::Fp4Scale::E4m3PerBlock);
    }

    if (indexer != nullptr && indexer->index_source && indexer->weights != nullptr) {
        indexer_select(*indexer, *state, c, ratio, x, qr, positions, arena, stream);
    }

    // The attention KV rows: the per-position rows, then the compressed rows.
    Tensor kv_all = arena.alloc(DType::BF16, {kvw, T + clen});
    cudaMemcpyAsync(kv_all.data, kvq.data, static_cast<std::size_t>(kvw) * T * 2, cudaMemcpyDeviceToDevice, stream);
    cudaMemcpyAsync(static_cast<std::uint8_t*>(kv_all.data) + static_cast<std::size_t>(kvw) * T * 2,
                    compress_kv.data, static_cast<std::size_t>(kvw) * clen * 2, cudaMemcpyDeviceToDevice, stream);

    // The indices: the 128-entry window (with -1 padding), then the selected compressed positions.
    const std::int32_t topk_width = state->topk_width;
    if (topk_width <= 0) {
        throw std::invalid_argument("deepseek_v41 attention: the compressed layer has no top-k selection");
    }
    Tensor idxs = arena.alloc(DType::I32, {128 + topk_width, T});
    Tensor win = arena.alloc(DType::I32, {128, T});
    ops::window_indices(positions, win, 128);
    {
        const std::size_t pitch = static_cast<std::size_t>(128 + topk_width) * 4;
        if (cudaMemcpy2DAsync(idxs.data, pitch, win.data, 128 * 4, 128 * 4, static_cast<std::size_t>(T),
                              cudaMemcpyDeviceToDevice, stream) != cudaSuccess ||
            cudaMemcpy2DAsync(static_cast<std::uint8_t*>(idxs.data) + 128 * 4, pitch,
                              state->topk_idxs.data, static_cast<std::size_t>(topk_width) * 4,
                              static_cast<std::size_t>(topk_width) * 4, static_cast<std::size_t>(T),
                              cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
            throw std::runtime_error("deepseek_v41 attention: the index table assembly failed");
        }
    }
    output(a, c, q, kv_all, positions, idxs, theta, factor, orig, out, arena, stream);
}

void indexer_select_step(const IndexerLayer& indexer, DecodeIndexerStep& step, const TextConfig& c,
                         const Tensor& x, const Tensor& qr, std::int32_t pos, std::int32_t clen,
                         const Tensor& index_k, WorkspaceArena& arena, cudaStream_t stream) {
    const auto& at = c.attention;
    const auto& ic = c.indexer;
    const std::int32_t heads_idx = static_cast<std::int32_t>(ic.heads);
    const std::int32_t hd_idx = static_cast<std::int32_t>(ic.head_dim);
    const float theta = c.rope.theta, factor = c.rope.yarn_factor;
    const std::int32_t orig = c.rope.original_span;
    const std::int32_t topk = std::min(indexer.topk, clen);
    const std::int32_t nb = (clen + indexer.block_size - 1) / indexer.block_size;
    step.topk_width = topk;
    if (indexer.candidate_source) step.has_candidate = false;
    if (topk <= 0) return;  // no reachable compressed position (the first ratio-2 position)
    if (topk == clen && !(indexer.candidate_source && nb > indexer.level1_blocks)) {
        std::vector<std::int32_t> host(static_cast<std::size_t>(topk));
        for (std::int32_t j = 0; j < topk; ++j) host[static_cast<std::size_t>(j)] = j + 128;
        if (cudaMemcpyAsync(step.topk_idxs.data, host.data(), host.size() * 4,
                            cudaMemcpyHostToDevice, stream) != cudaSuccess) {
            throw std::runtime_error("deepseek_v41 indexer: the top-k table copy failed");
        }
        return;
    }
    auto scope = arena.scope();
    Tensor positions = arena.alloc(DType::I32, {1});
    if (cudaMemcpyAsync(positions.data, &pos, 4, cudaMemcpyHostToDevice, stream) != cudaSuccess) {
        throw std::runtime_error("deepseek_v41 indexer: the position copy failed");
    }
    Tensor qrq = arena.alloc(DType::BF16, {static_cast<std::int32_t>(at.q_lora_rank), 1});
    ops::act_quant(qr, qrq, 32);
    Tensor qi = arena.alloc(DType::BF16, {heads_idx * hd_idx, 1});
    project(qrq, indexer.weights->q_b, qi, arena, stream);
    Tensor qi3(qi.data, DType::BF16, {hd_idx, heads_idx, 1});
    ops::rope_interleaved(positions, qi3, hd_idx, heads_idx,
                          static_cast<std::int32_t>(at.rotated_dim), theta, factor, orig, 32.0F,
                          1.0F, false);
    Tensor qiq = arena.alloc(DType::BF16, {heads_idx * hd_idx, 1});
    ops::fp4_quant(qi, qiq, 32, ops::Fp4Scale::E8m0PerBlock);
    Tensor wts = arena.alloc(DType::BF16, {heads_idx, 1});
    project(x, indexer.weights->proj, wts, arena, stream);
    Tensor scores = arena.alloc(DType::FP32, {clen, 1});
    const float scale = 1.0F / std::sqrt(static_cast<float>(hd_idx * heads_idx));
    ops::indexer_scores(Tensor(qiq.data, DType::BF16, {hd_idx, heads_idx, 1}),
                        Tensor(index_k.data, DType::BF16, {hd_idx, clen}), wts, scores, heads_idx,
                        hd_idx, scale);
    Tensor lens = arena.alloc(DType::I32, {1});
    if (cudaMemcpyAsync(lens.data, &clen, 4, cudaMemcpyHostToDevice, stream) != cudaSuccess) {
        throw std::runtime_error("deepseek_v41 indexer: the lens copy failed");
    }
    Tensor cand_view(step.candidate.data, DType::U8, {nb, 1});
    const bool publish = indexer.candidate_source && nb > indexer.level1_blocks;
    const Tensor* blocks = nullptr;
    if (publish) {
        ops::indexer_candidate_blocks(scores, lens, cand_view, indexer.level1_blocks,
                                      indexer.block_size);
        step.has_candidate = true;
    } else if (indexer.uses_candidate && step.has_candidate) {
        blocks = &cand_view;
    }
    Tensor topk_view(step.topk_idxs.data, DType::I32, {topk, 1});
    ops::indexer_topk(scores, lens, blocks, topk_view, topk, 128);
    step.topk_width = topk;
}

void attention_decode_window(const AttentionParameters& a, const TextConfig& c, const Tensor& x,
                             std::int32_t pos, Tensor& ring, Tensor& out, WorkspaceArena& arena,
                             cudaStream_t stream) {
    const auto& at = c.attention;
    const std::int32_t kvw = static_cast<std::int32_t>(at.kv_lora_rank);
    if (static_cast<std::int32_t>(c.sparse.sliding_window) != 128) {
        throw std::invalid_argument("deepseek_v41 attention: the sliding window must be 128");
    }
    auto scope = arena.scope();
    Tensor positions = arena.alloc(DType::I32, {1});
    if (cudaMemcpyAsync(positions.data, &pos, 4, cudaMemcpyHostToDevice, stream) != cudaSuccess) {
        throw std::runtime_error("deepseek_v41 attention: the position copy failed");
    }
    Tensor q = arena.alloc(DType::BF16, {static_cast<std::int32_t>(at.heads) * at.head_dim, 1});
    Tensor qr = arena.alloc(DType::BF16, {static_cast<std::int32_t>(at.q_lora_rank), 1});
    Tensor kvq = arena.alloc(DType::BF16, {kvw, 1});
    query(a, c, x, positions, kBaseRopeTheta, 1.0F, 0, q, qr, arena, stream);
    per_position_kv(a, c, x, positions, kBaseRopeTheta, 1.0F, 0, kvq, arena, stream);
    if (cudaMemcpyAsync(static_cast<std::uint8_t*>(ring.data) +
                            static_cast<std::size_t>(pos & 127) * kvw * 2,
                        kvq.data, static_cast<std::size_t>(kvw) * 2, cudaMemcpyDeviceToDevice,
                        stream) != cudaSuccess) {
        throw std::runtime_error("deepseek_v41 attention: the window ring write failed");
    }
    std::vector<std::int32_t> host(128, -1);
    for (std::int32_t j = 0; j < 128; ++j) {
        const std::int32_t pj = pos - 127 + j;
        if (pj >= 0) host[static_cast<std::size_t>(j)] = pj & 127;
    }
    Tensor idxs = arena.alloc(DType::I32, {128, 1});
    if (cudaMemcpyAsync(idxs.data, host.data(), host.size() * 4, cudaMemcpyHostToDevice,
                        stream) != cudaSuccess) {
        throw std::runtime_error("deepseek_v41 attention: the window index copy failed");
    }
    output(a, c, q, ring, positions, idxs, kBaseRopeTheta, 1.0F, 0, out, arena, stream);
}

void attention_decode_compressed(const AttentionParameters& a, const CompressorParameters* comp,
                                 const IndexerLayer* indexer, const TextConfig& c, std::int32_t ratio,
                                 const Tensor& x, std::int32_t pos, Tensor& ring, Tensor& comp_kv,
                                 Tensor& index_k, Tensor* prev_x, DecodeIndexerStep& step,
                                 Tensor& out, WorkspaceArena& arena, cudaStream_t stream) {
    const auto& at = c.attention;
    const auto& ic = c.indexer;
    const std::int32_t H = static_cast<std::int32_t>(c.hidden_size);
    const std::int32_t kvw = static_cast<std::int32_t>(at.kv_lora_rank);
    const std::int32_t heads_idx = static_cast<std::int32_t>(ic.heads);
    const std::int32_t hd_idx = static_cast<std::int32_t>(ic.head_dim);
    if (ratio != 1 && ratio != 2) {
        throw std::invalid_argument("deepseek_v41 attention: the compression ratio must be 1 or 2");
    }
    const float theta = c.rope.theta, factor = c.rope.yarn_factor;
    const std::int32_t orig = c.rope.original_span;
    auto scope = arena.scope();
    Tensor positions = arena.alloc(DType::I32, {1});
    if (cudaMemcpyAsync(positions.data, &pos, 4, cudaMemcpyHostToDevice, stream) != cudaSuccess) {
        throw std::runtime_error("deepseek_v41 attention: the position copy failed");
    }
    Tensor q = arena.alloc(DType::BF16, {static_cast<std::int32_t>(at.heads) * at.head_dim, 1});
    Tensor qr = arena.alloc(DType::BF16, {static_cast<std::int32_t>(at.q_lora_rank), 1});
    Tensor kvq = arena.alloc(DType::BF16, {kvw, 1});
    query(a, c, x, positions, theta, factor, orig, q, qr, arena, stream);
    per_position_kv(a, c, x, positions, theta, factor, orig, kvq, arena, stream);
    if (cudaMemcpyAsync(static_cast<std::uint8_t*>(ring.data) +
                            static_cast<std::size_t>(pos & 127) * kvw * 2,
                        kvq.data, static_cast<std::size_t>(kvw) * 2, cudaMemcpyDeviceToDevice,
                        stream) != cudaSuccess) {
        throw std::runtime_error("deepseek_v41 attention: the window ring write failed");
    }
    const std::int32_t clen = (pos + 1) / ratio;
    const auto index_key = [&](const Tensor& latent, const Tensor& pos_comp, std::int32_t k) {
        Tensor kk = arena.alloc(DType::BF16, {hd_idx, 1});
        project(latent, indexer->weights->wk, kk, arena, stream);
        Tensor kn = arena.alloc(DType::BF16, {hd_idx, 1});
        ops::rmsnorm(kk, indexer->weights->k_norm, c.rms_norm_eps, false, kn, stream);
        Tensor kn3(kn.data, DType::BF16, {hd_idx, 1, 1});
        ops::rope_interleaved(pos_comp, kn3, hd_idx, 1, static_cast<std::int32_t>(at.rotated_dim),
                              theta, factor, orig, 32.0F, 1.0F, false);
        Tensor view(static_cast<std::uint8_t*>(index_k.data) +
                        static_cast<std::size_t>(k) * hd_idx * 2,
                    DType::BF16, {hd_idx, 1});
        ops::fp4_quant(kn, view, 32, ops::Fp4Scale::E8m0PerBlock);
    };
    if (comp != nullptr) {
        if (ratio == 1) {
            Tensor latent = arena.alloc(DType::BF16, {kvw, 1});
            ops::compressor(x, comp->kv, comp->has_gate ? &comp->gate : nullptr, comp->norm, latent, 1,
                            c.rms_norm_eps, arena);
            Tensor latent3(latent.data, DType::BF16, {kvw, 1, 1});
            ops::rope_interleaved(positions, latent3, kvw, 1, static_cast<std::int32_t>(at.rotated_dim),
                                  theta, factor, orig, 32.0F, 1.0F, false);
            Tensor view(static_cast<std::uint8_t*>(comp_kv.data) +
                            static_cast<std::size_t>(pos) * kvw * 2,
                        DType::BF16, {kvw, 1});
            ops::fp4_quant(latent, view, 16, ops::Fp4Scale::E4m3PerBlock);
            if (indexer != nullptr && indexer->builds_key && indexer->weights != nullptr) {
                index_key(latent, positions, pos);
            }
        } else if ((pos & 1) == 1) {
            if (prev_x == nullptr) {
                throw std::invalid_argument("deepseek_v41 attention: the ratio-2 compressor needs the pending input");
            }
            Tensor xpair = arena.alloc(DType::BF16, {H, 2});
            if (cudaMemcpyAsync(xpair.data, prev_x->data, static_cast<std::size_t>(H) * 2,
                                cudaMemcpyDeviceToDevice, stream) != cudaSuccess ||
                cudaMemcpyAsync(static_cast<std::uint8_t*>(xpair.data) + static_cast<std::size_t>(H) * 2,
                                x.data, static_cast<std::size_t>(H) * 2, cudaMemcpyDeviceToDevice,
                                stream) != cudaSuccess) {
                throw std::runtime_error("deepseek_v41 attention: the pair copy failed");
            }
            Tensor latent = arena.alloc(DType::BF16, {kvw, 1});
            ops::compressor(xpair, comp->kv, comp->has_gate ? &comp->gate : nullptr, comp->norm, latent,
                            2, c.rms_norm_eps, arena);
            const std::int32_t k = pos / 2;
            Tensor pos_comp = arena.alloc(DType::I32, {1});
            const std::int32_t pc = pos - 1;
            if (cudaMemcpyAsync(pos_comp.data, &pc, 4, cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                throw std::runtime_error("deepseek_v41 attention: the compressed position copy failed");
            }
            Tensor latent3(latent.data, DType::BF16, {kvw, 1, 1});
            ops::rope_interleaved(pos_comp, latent3, kvw, 1, static_cast<std::int32_t>(at.rotated_dim),
                                  theta, factor, orig, 32.0F, 1.0F, false);
            Tensor view(static_cast<std::uint8_t*>(comp_kv.data) +
                            static_cast<std::size_t>(k) * kvw * 2,
                        DType::BF16, {kvw, 1});
            ops::fp4_quant(latent, view, 16, ops::Fp4Scale::E4m3PerBlock);
            if (indexer != nullptr && indexer->builds_key && indexer->weights != nullptr) {
                index_key(latent, pos_comp, k);
            }
        } else {
            if (prev_x == nullptr) {
                throw std::invalid_argument("deepseek_v41 attention: the ratio-2 compressor needs the pending input");
            }
            if (cudaMemcpyAsync(prev_x->data, x.data, static_cast<std::size_t>(H) * 2,
                                cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
                throw std::runtime_error("deepseek_v41 attention: the pending input copy failed");
            }
        }
    }
    if (indexer != nullptr && indexer->index_source && indexer->weights != nullptr) {
        indexer_select_step(*indexer, step, c, x, qr, pos, clen, index_k, arena, stream);
    }
    const std::int32_t topk_width = step.topk_width;
    // The attention rows: the ring (128 window rows, slot order) then the reachable compressed rows.
    Tensor kv_all = arena.alloc(DType::BF16, {kvw, 128 + clen});
    if (cudaMemcpyAsync(kv_all.data, ring.data, static_cast<std::size_t>(kvw) * 128 * 2,
                        cudaMemcpyDeviceToDevice, stream) != cudaSuccess ||
        cudaMemcpyAsync(static_cast<std::uint8_t*>(kv_all.data) + static_cast<std::size_t>(kvw) * 128 * 2,
                        comp_kv.data, static_cast<std::size_t>(kvw) * clen * 2,
                        cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
        throw std::runtime_error("deepseek_v41 attention: the KV row assembly failed");
    }
    Tensor idxs = arena.alloc(DType::I32, {128 + topk_width, 1});
    std::vector<std::int32_t> host(128, -1);
    for (std::int32_t j = 0; j < 128; ++j) {
        const std::int32_t pj = pos - 127 + j;
        if (pj >= 0) host[static_cast<std::size_t>(j)] = pj & 127;
    }
    if (cudaMemcpyAsync(idxs.data, host.data(), host.size() * 4, cudaMemcpyHostToDevice,
                        stream) != cudaSuccess) {
        throw std::runtime_error("deepseek_v41 attention: the window index copy failed");
    }
    if (topk_width > 0 &&
        cudaMemcpyAsync(static_cast<std::uint8_t*>(idxs.data) + 128 * 4, step.topk_idxs.data,
                        static_cast<std::size_t>(topk_width) * 4, cudaMemcpyDeviceToDevice,
                        stream) != cudaSuccess) {
        throw std::runtime_error("deepseek_v41 attention: the top-k index copy failed");
    }
    output(a, c, q, kv_all, positions, idxs, theta, factor, orig, out, arena, stream);
}

}  // namespace infernix::models::deepseek_v41::execution
