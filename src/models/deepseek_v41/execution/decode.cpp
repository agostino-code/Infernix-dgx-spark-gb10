// infernix::models::deepseek_v41 - the per-sequence decode state and the decode step.

#include "models/deepseek_v41/execution/decode.h"

#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace infernix::models::deepseek_v41::execution {
namespace {

// The kv-source layer of the layer's compression group (the largest kv-source layer <= the layer),
// or -1 for the ratio-0 window-only layers.
std::int32_t group_source(const TextConfig& t, std::int32_t layer) {
    std::int32_t source = -1;
    for (const std::uint32_t s : t.sparse.kv_source_layers)
        if (static_cast<std::int32_t>(s) <= layer) source = static_cast<std::int32_t>(s);
    return source;
}

std::size_t align_up(std::size_t value) { return (value + 255) & ~static_cast<std::size_t>(255); }

struct Offsets {
    std::size_t ring = 0;                    // L * kvw * 128 * 2
    std::vector<std::size_t> compressed;     // per kv-source layer (sorted ascending)
    std::vector<std::size_t> index_k;
    std::vector<std::size_t> prev_x;
    std::size_t draft_h = 0;
    std::size_t total = 0;
    std::vector<std::int32_t> sources;       // the kv-source layers, ascending
    std::vector<std::int32_t> caps;          // the compressed capacity per source
};

Offsets layout(const TextConfig& t, std::int32_t max_positions, bool with_bytes) {
    Offsets o;
    if (max_positions <= 0) throw std::invalid_argument("deepseek_v41 state: max_positions must be positive");
    const std::size_t kvw = t.attention.kv_lora_rank;
    const std::size_t H = t.hidden_size;
    const std::size_t idx_hd = t.indexer.head_dim;
    std::size_t cursor = 0;
    o.ring = 0;
    cursor += align_up(static_cast<std::size_t>(t.num_hidden_layers) * kvw * 128 * 2);
    for (const std::uint32_t s : t.sparse.kv_source_layers) o.sources.push_back(static_cast<std::int32_t>(s));
    std::sort(o.sources.begin(), o.sources.end());
    for (const std::int32_t s : o.sources) {
        const std::int32_t ratio = static_cast<std::int32_t>(t.sparse.compress_ratios[static_cast<std::size_t>(s)]);
        const std::int32_t cap = (max_positions + ratio - 1) / ratio;
        o.caps.push_back(cap);
        o.compressed.push_back(cursor);
        cursor += align_up(static_cast<std::size_t>(cap) * kvw * 2);
        o.index_k.push_back(cursor);
        cursor += align_up(static_cast<std::size_t>(cap) * idx_hd * 2);
        o.prev_x.push_back(ratio == 2 ? cursor : 0);
        if (ratio == 2) cursor += align_up(H * 2);
    }
    o.draft_h = cursor;
    cursor += align_up(static_cast<std::size_t>(t.dspark.blocks) * H * 128 * 4);
    o.total = cursor;
    (void)with_bytes;
    return o;
}

}  // namespace

std::size_t sequence_state_bytes(const TextConfig& c, std::int32_t max_positions) {
    return layout(c, max_positions, true).total;
}

SequenceState sequence_state_view(const TextConfig& c, std::int32_t max_positions, std::uint8_t* base) {
    if (base == nullptr) throw std::invalid_argument("deepseek_v41 state: the base buffer is null");
    const Offsets o = layout(c, max_positions, true);
    SequenceState st;
    st.max_positions = max_positions;
    const std::int32_t L = static_cast<std::int32_t>(c.num_hidden_layers);
    const std::int32_t kvw = static_cast<std::int32_t>(c.attention.kv_lora_rank);
    const std::int32_t idx_hd = static_cast<std::int32_t>(c.indexer.head_dim);
    const std::int32_t H = static_cast<std::int32_t>(c.hidden_size);
    st.ring.resize(static_cast<std::size_t>(L));
    st.compressed.resize(static_cast<std::size_t>(L));
    st.index_k.resize(static_cast<std::size_t>(L));
    st.prev_x.resize(static_cast<std::size_t>(L));
    for (std::int32_t l = 0; l < L; ++l) {
        st.ring[static_cast<std::size_t>(l)] =
            Tensor(base + o.ring + static_cast<std::size_t>(l) * kvw * 128 * 2, DType::BF16, {kvw, 128});
    }
    for (std::int32_t l = 0; l < L; ++l) {
        const std::int32_t source = group_source(c, l);
        if (source < 0) continue;
        const std::size_t g = static_cast<std::size_t>(
            std::find(o.sources.begin(), o.sources.end(), source) - o.sources.begin());
        const std::int32_t cap = o.caps[g];
        st.compressed[static_cast<std::size_t>(l)] =
            Tensor(base + o.compressed[g], DType::BF16, {kvw, cap});
        st.index_k[static_cast<std::size_t>(l)] =
            Tensor(base + o.index_k[g], DType::BF16, {idx_hd, cap});
        if (o.prev_x[g] != 0) {
            st.prev_x[static_cast<std::size_t>(l)] = Tensor(base + o.prev_x[g], DType::BF16, {H, 1});
        }
    }
    st.draft_h = Tensor(base + o.draft_h, DType::FP32,
                        {static_cast<std::int32_t>(c.dspark.blocks) * H, 128});
    return st;
}

}  // namespace infernix::models::deepseek_v41::execution

// ---------------------------------------------------------------------------- decode forward
#include "models/deepseek_v41/execution/attention.h"
#include "infernix/ops/act_quant.h"
#include "infernix/ops/embedding_q4k.h"
#include "infernix/ops/engram_gate.h"
#include "infernix/ops/engram_hash.h"
#include "infernix/ops/engram_lookup.h"
#include "infernix/ops/hc_mean.h"
#include "models/deepseek_v41/execution/moe.h"
#include "infernix/ops/ggml_linear.h"
#include "infernix/ops/linear.h"
#include "infernix/ops/mhc.h"
#include "infernix/ops/moe_router.h"
#include "infernix/ops/moe_experts_vq.h"
#include "infernix/ops/rmsnorm.h"

namespace infernix::models::deepseek_v41::execution {
namespace {

constexpr std::int64_t kEngramPad = 2;

void upload(cudaStream_t stream, void* dst, const void* src, std::size_t bytes) {
    if (cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, stream) != cudaSuccess) {
        throw std::runtime_error("deepseek_v41 decode: host-to-device copy failed");
    }
}

void project(const Tensor& x, const LinearParameters& p, Tensor& out, WorkspaceArena& arena,
             cudaStream_t stream) {
    if (p.is_ggml()) {
        ops::ggml_linear(x, p.ggml, out, nullptr, 0, arena, stream);
    } else {
        ops::linear(x, p.weight, out, p.policy, arena, stream);
    }
}

}  // namespace

void decode_forward(const Parameters& p, const Config& c, const Tensor& ids,
                    SequenceState& state, std::int32_t pos, const EngramTables* engram,
                    Tensor& hidden, Tensor* logits, WorkspaceArena& arena, cudaStream_t stream) {
    const TextConfig& t = c.text;
    const std::int32_t S = static_cast<std::int32_t>(t.mhc.streams);
    const std::int32_t H = static_cast<std::int32_t>(t.hidden_size);
    const std::int32_t W = S * H;
    const std::int32_t L = static_cast<std::int32_t>(t.num_hidden_layers);
    const std::int32_t kvw = static_cast<std::int32_t>(t.attention.kv_lora_rank);
    if (pos < 0 || pos >= state.max_positions) {
        throw std::invalid_argument("deepseek_v41 decode: position out of the state's capacity");
    }
    if (ids.data == nullptr || ids.ne[0] != 1) {
        throw std::invalid_argument("deepseek_v41 decode: ids must be I32 [1]");
    }
    auto scope = arena.scope();
    Tensor positions = arena.alloc(DType::I32, {1});
    upload(stream, positions.data, &pos, 4);

    // The embedding, repeated into all S mHC streams.
    Tensor emb = arena.alloc(DType::BF16, {H, 1});
    ops::embedding_q4k_rows(ids, p.token_embedding, emb);
    Tensor r0 = arena.alloc(DType::BF16, {W, 1});
    Tensor r1 = arena.alloc(DType::BF16, {W, 1});
    for (std::int32_t s = 0; s < S; ++s) {
        if (cudaMemcpyAsync(static_cast<std::uint8_t*>(r0.data) + static_cast<std::size_t>(s) * H * 2,
                            emb.data, static_cast<std::size_t>(H) * 2, cudaMemcpyDeviceToDevice,
                            stream) != cudaSuccess) {
            throw std::runtime_error("deepseek_v41 decode: the residual stream copy failed");
        }
    }
    Tensor* R = &r0;
    Tensor* Rn = &r1;

    Tensor premix = arena.alloc(DType::FP32, {S, 1});
    {
        std::vector<float> host(static_cast<std::size_t>(S), 0.0F);
        host[0] = 1.0F;
        upload(stream, premix.data, host.data(), host.size() * 4);
    }
    // The per-step indexer selection scratch (the candidate mask persists across the layers of
    // the token: published at the candidate-source layer, read by the later Reindex layers).
    const std::int32_t bs = static_cast<std::int32_t>(t.indexer.block_size);
    const std::int32_t nb_max = (state.max_positions + bs - 1) / bs;
    Tensor topk_buf = arena.alloc(DType::I32, {static_cast<std::int32_t>(t.indexer.top_k), 1});
    Tensor cand_buf = arena.alloc(DType::U8, {std::max(1, nb_max), 1});
    bool has_candidate = false;

    for (std::int32_t layer = 0; layer < L; ++layer) {
        auto lscope = arena.scope();
        const auto& lp = p.layers[static_cast<std::size_t>(layer)];
        const std::int32_t ratio =
            static_cast<std::int32_t>(t.sparse.compress_ratios[static_cast<std::size_t>(layer)]);
        const bool kv_source =
            std::find(t.sparse.kv_source_layers.begin(), t.sparse.kv_source_layers.end(),
                      static_cast<std::uint32_t>(layer)) != t.sparse.kv_source_layers.end();

        if (engram != nullptr) {
            for (std::size_t e = 0; e < t.engram.layers.size(); ++e) {
                if (t.engram.layers[e] != static_cast<std::uint32_t>(layer)) continue;
                if (engram->codes[e] == nullptr || engram->scales[e] == nullptr) continue;
                const std::int32_t rows = static_cast<std::int32_t>(t.engram.rows_per_token);
                const std::int32_t vals = static_cast<std::int32_t>(t.engram.values_per_row);
                Tensor ids_rows = arena.alloc(DType::I64, {rows, 1});
                ops::engram_hash(ids, p.engram_hash.token_map, p.engram_hash.multipliers,
                                 p.engram_hash.primes, p.engram_hash.offsets, ids_rows,
                                 static_cast<std::int32_t>(e), static_cast<std::int32_t>(t.engram.max_order),
                                 static_cast<std::int32_t>(t.engram.hash_heads),
                                 static_cast<std::int32_t>(t.engram.layers.size()), kEngramPad);
                Tensor emb_rows = arena.alloc(DType::BF16, {rows * vals, 1});
                {
                    Tensor lookup_view(emb_rows.data, DType::BF16, {vals, rows, 1});
                    ops::engram_lookup(ids_rows, *engram->codes[e], *engram->scales[e], lookup_view);
                }
                Tensor emb_q = arena.alloc(DType::BF16, {rows * vals, 1});
                ops::act_quant(emb_rows, emb_q, 32);
                Tensor kv_e = arena.alloc(DType::BF16, {(S + 1) * H, 1});
                project(emb_q, p.engram[e].wkv, kv_e, arena, stream);
                ops::engram_gate(*R, kv_e, p.engram[e].q, p.engram[e].k, *Rn, S, H, t.rms_norm_eps);
                std::swap(R, Rn);
            }
        }

        // The DSpark capture into the draft hidden ring at the token's column.
        {
            const std::int32_t first = static_cast<std::int32_t>(t.dspark.condition_from);
            const std::int32_t blocks = static_cast<std::int32_t>(t.dspark.blocks);
            if (state.draft_h.data != nullptr && layer >= first && layer < first + blocks) {
                Tensor mean = arena.alloc(DType::FP32, {H, 1});
                ops::hc_mean(*R, mean, static_cast<std::uint32_t>(S));
                const std::int32_t slot = layer - first;
                const std::size_t offset =
                    (static_cast<std::size_t>(slot) * H +
                     static_cast<std::size_t>(blocks) * H * static_cast<std::size_t>(pos & 127)) * 4;
                if (cudaMemcpyAsync(static_cast<std::uint8_t*>(state.draft_h.data) + offset,
                                    mean.data, static_cast<std::size_t>(H) * 4,
                                    cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
                    throw std::runtime_error("deepseek_v41 decode: the draft capture copy failed");
                }
            }
        }

        // attention sub-block
        Tensor att_pre = arena.alloc(DType::FP32, {S, 1});
        Tensor att_post = arena.alloc(DType::FP32, {S, 1});
        Tensor att_comb = arena.alloc(DType::FP32, {S * S, 1});
        ops::mhc_mixes(*R, lp.mhc_attn.fn, lp.mhc_attn.scale, lp.mhc_attn.base, att_pre, att_post,
                       att_comb, S, t.rms_norm_eps, t.mhc.sinkhorn_eps, 2.0F, t.mhc.sinkhorn_iters,
                       t.mhc.sinkhorn_eps, arena);
        Tensor hc = arena.alloc(DType::BF16, {H, 1});
        ops::mhc_pre_apply(*R, premix, hc, S);
        Tensor xin = arena.alloc(DType::BF16, {H, 1});
        ops::rmsnorm(hc, lp.attn_norm, t.rms_norm_eps, false, xin, stream);
        Tensor att = arena.alloc(DType::BF16, {H, 1});
        if (ratio == 0) {
            attention_decode_window(lp.attention, t, xin, pos, state.ring[static_cast<std::size_t>(layer)],
                                    att, arena, stream);
        } else {
            const bool index_source =
                std::find(t.sparse.index_source_layers.begin(), t.sparse.index_source_layers.end(),
                          static_cast<std::uint32_t>(layer)) != t.sparse.index_source_layers.end();
            IndexerLayer il;
            il.index_source = index_source;
            il.weights = &lp.indexer;
            il.builds_key = kv_source;
            il.candidate_source =
                layer == static_cast<std::int32_t>(t.sparse.candidate_source_layer);
            il.uses_candidate = static_cast<std::int32_t>(t.sparse.candidate_source_layer) < layer;
            il.topk = static_cast<std::int32_t>(t.indexer.top_k);
            il.block_size = bs;
            il.level1_blocks = static_cast<std::int32_t>(t.indexer.level1_blocks);
            const std::int32_t clen = (pos + 1) / ratio;
            const std::int32_t topk = std::min(il.topk, clen);
            const std::int32_t nb = (clen + bs - 1) / bs;
            DecodeIndexerStep step;
            step.topk_idxs = Tensor(topk_buf.data, DType::I32, {std::max(1, topk), 1});
            step.candidate = Tensor(cand_buf.data, DType::U8, {std::max(1, nb), 1});
            step.has_candidate = has_candidate;
            Tensor* prev = (kv_source && ratio == 2)
                               ? &state.prev_x[static_cast<std::size_t>(layer)]
                               : nullptr;
            attention_decode_compressed(
                lp.attention, kv_source ? &lp.compressor : nullptr, index_source ? &il : nullptr,
                t, ratio, xin, pos, state.ring[static_cast<std::size_t>(layer)],
                state.compressed[static_cast<std::size_t>(layer)],
                state.index_k[static_cast<std::size_t>(layer)], prev, step, att, arena, stream);
            has_candidate = step.has_candidate;
        }
        ops::mhc_post(att, *R, att_post, att_comb, *Rn, S);
        std::swap(R, Rn);

        // ffn sub-block
        Tensor ffn_pre = arena.alloc(DType::FP32, {S, 1});
        Tensor ffn_post = arena.alloc(DType::FP32, {S, 1});
        Tensor ffn_comb = arena.alloc(DType::FP32, {S * S, 1});
        ops::mhc_mixes(*R, lp.mhc_ffn.fn, lp.mhc_ffn.scale, lp.mhc_ffn.base, ffn_pre, ffn_post,
                       ffn_comb, S, t.rms_norm_eps, t.mhc.sinkhorn_eps, 2.0F, t.mhc.sinkhorn_iters,
                       t.mhc.sinkhorn_eps, arena);
        ops::mhc_pre_apply(*R, att_pre, hc, S);
        Tensor xf = arena.alloc(DType::BF16, {H, 1});
        ops::rmsnorm(hc, lp.ffn_norm, t.rms_norm_eps, false, xf, stream);
        Tensor y = moe_forward(lp.moe, xf, H, static_cast<std::int32_t>(t.moe.intermediate),
                               static_cast<std::int32_t>(t.moe.experts),
                               static_cast<std::int32_t>(t.moe.top_k), t.moe.clamp, arena, stream);
        ops::mhc_post(y, *R, ffn_post, ffn_comb, *Rn, S);
        std::swap(R, Rn);
        if (cudaMemcpyAsync(premix.data, ffn_pre.data, static_cast<std::size_t>(S) * 4,
                            cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
            throw std::runtime_error("deepseek_v41 decode: the pre-mix copy failed");
        }
        (void)kvw;
    }

    auto fscope = arena.scope();
    Tensor hc = arena.alloc(DType::BF16, {H, 1});
    ops::mhc_pre_apply(*R, premix, hc, S);
    ops::rmsnorm(hc, p.output_norm, t.rms_norm_eps, false, hidden, stream);
    if (logits != nullptr) {
        project(hidden, p.output_head, *logits, arena, stream);
    }
}

}  // namespace infernix::models::deepseek_v41::execution
