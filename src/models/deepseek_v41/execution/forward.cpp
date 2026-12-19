// infernix::models::deepseek_v41 - the prefill forward: mHC, MLA attention, MoE, Engram, head.

#include "models/deepseek_v41/execution/forward.h"

#include "models/deepseek_v41/execution/attention.h"
#include "models/deepseek_v41/execution/decode.h"
#include "infernix/ops/act_quant.h"
#include "infernix/ops/embedding_q4k.h"
#include "infernix/ops/engram_gate.h"
#include "infernix/ops/engram_hash.h"
#include "infernix/ops/engram_lookup.h"
#include "infernix/ops/hc_mean.h"
#include "models/deepseek_v41/execution/moe.h"
#include "models/deepseek_v41/execution/project.h"
#include "infernix/ops/linear.h"
#include "infernix/ops/mhc.h"
#include "infernix/ops/moe_experts_vq.h"
#include "infernix/ops/moe_router.h"
#include "infernix/ops/residual_add.h"
#include "infernix/ops/rmsnorm.h"
#include "infernix/ops/swiglu_clamp.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace infernix::models::deepseek_v41::execution {
namespace {

// The Engram hash pad id of the 1214 release (deepseek4.engram.pad_id_compressed = 2; the
// artifact config records no pad).
constexpr std::int64_t kEngramPad = 2;

void upload(cudaStream_t stream, void* dst, const void* src, std::size_t bytes) {
    if (cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, stream) != cudaSuccess) {
        throw std::runtime_error("deepseek_v41 forward: host-to-device copy failed");
    }
}

}  // namespace

void prefill_forward(const Parameters& p, const Config& c, const Tensor& ids,
                     const EngramTables* engram, Tensor* draft_capture, Tensor& hidden,
                     Tensor* logits, WorkspaceArena& arena, cudaStream_t stream,
                     SequenceState* state) {
    const TextConfig& t = c.text;
    const std::int32_t S = static_cast<std::int32_t>(t.mhc.streams);
    const std::int32_t H = static_cast<std::int32_t>(t.hidden_size);
    const std::int32_t W = S * H;
    const std::int32_t T = ids.ne[0];
    const std::int32_t L = static_cast<std::int32_t>(t.num_hidden_layers);
    const std::int32_t kvw = static_cast<std::int32_t>(t.attention.kv_lora_rank);
    if (T % 2 != 0) {
        throw std::invalid_argument("deepseek_v41 forward: T must be a multiple of the ratio-2 compression");
    }

    auto scope = arena.scope();
    Tensor positions = arena.alloc(DType::I32, {T});
    {
        std::vector<std::int32_t> host(static_cast<std::size_t>(T));
        for (std::int32_t i = 0; i < T; ++i) host[static_cast<std::size_t>(i)] = i;
        upload(stream, positions.data, host.data(), host.size() * 4);
    }

    // The embedding, repeated into all S mHC streams: R[s*H + d, t] = emb[ids[t], d].
    Tensor emb = arena.alloc(DType::BF16, {H, T});
    ops::embedding_q4k_rows(ids, p.token_embedding, emb);
    Tensor r0 = arena.alloc(DType::BF16, {W, T});
    Tensor r1 = arena.alloc(DType::BF16, {W, T});
    for (std::int32_t s = 0; s < S; ++s) {
        if (cudaMemcpy2DAsync(static_cast<std::uint8_t*>(r0.data) + static_cast<std::size_t>(s) * H * 2,
                              static_cast<std::size_t>(W) * 2, emb.data, static_cast<std::size_t>(H) * 2,
                              static_cast<std::size_t>(H) * 2, static_cast<std::size_t>(T),
                              cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
            throw std::runtime_error("deepseek_v41 forward: the residual stream copy failed");
        }
    }
    Tensor* R = &r0;
    Tensor* Rn = &r1;

    // The shifted mHC pre mix: the identity [1, 0, 0, 0] before the first layer.
    Tensor premix = arena.alloc(DType::FP32, {S, T});
    {
        std::vector<float> host(static_cast<std::size_t>(S) * T, 0.0F);
        for (std::int32_t col = 0; col < T; ++col) host[static_cast<std::size_t>(S) * col] = 1.0F;
        upload(stream, premix.data, host.data(), host.size() * 4);
    }
    // The shared compressed KV state ([kv_lora_rank, T: the ratio-1 maximum]; the ratio-2 layers
    // use the first T / 2 columns).
    Tensor ckv = arena.alloc(DType::BF16, {kvw, T});
    // The shared indexer state (design §7): the index keys [128, T], the top-k indices [topk, T]
    // and the candidate blocks [ceil(T / 8), T].
    IndexerState istate;
    istate.index_k = arena.alloc(DType::BF16, {static_cast<std::int32_t>(t.indexer.head_dim), T});
    istate.topk_idxs = arena.alloc(DType::I32, {static_cast<std::int32_t>(t.indexer.top_k), T});
    istate.candidate = arena.alloc(
        DType::U8, {(T + static_cast<std::int32_t>(t.indexer.block_size) - 1) /
                        static_cast<std::int32_t>(t.indexer.block_size),
                    T});

    for (std::int32_t layer = 0; layer < L; ++layer) {
        auto lscope = arena.scope();
        const auto& lp = p.layers[static_cast<std::size_t>(layer)];
        const std::int32_t ratio = static_cast<std::int32_t>(t.sparse.compress_ratios[static_cast<std::size_t>(layer)]);
        const bool kv_source = std::find(t.sparse.kv_source_layers.begin(), t.sparse.kv_source_layers.end(),
                                         static_cast<std::uint32_t>(layer)) != t.sparse.kv_source_layers.end();

        if (engram != nullptr) {
            for (std::size_t e = 0; e < t.engram.layers.size(); ++e) {
                if (t.engram.layers[e] != static_cast<std::uint32_t>(layer)) continue;
                if (engram->codes[e] == nullptr || engram->scales[e] == nullptr) continue;
                const std::int32_t rows = static_cast<std::int32_t>(t.engram.rows_per_token);
                const std::int32_t vals = static_cast<std::int32_t>(t.engram.values_per_row);
                Tensor ids_rows = arena.alloc(DType::I64, {rows, T});
                ops::engram_hash(ids, p.engram_hash.token_map, p.engram_hash.multipliers,
                                 p.engram_hash.primes, p.engram_hash.offsets, ids_rows,
                                 static_cast<std::int32_t>(e), static_cast<std::int32_t>(t.engram.max_order),
                                 static_cast<std::int32_t>(t.engram.hash_heads),
                                 static_cast<std::int32_t>(t.engram.layers.size()), kEngramPad);
                Tensor emb_rows = arena.alloc(DType::BF16, {rows * vals, T});
                {
                    Tensor lookup_view(emb_rows.data, DType::BF16, {vals, rows, T});
                    ops::engram_lookup(ids_rows, *engram->codes[e], *engram->scales[e], lookup_view);
                }
                Tensor emb_q = arena.alloc(DType::BF16, {rows * vals, T});
                ops::act_quant(emb_rows, emb_q, 32);
                Tensor kv_e = arena.alloc(DType::BF16, {(S + 1) * H, T});
                project(emb_q, p.engram[e].wkv, kv_e, arena, stream);
                ops::engram_gate(*R, kv_e, p.engram[e].q, p.engram[e].k, *Rn, S, H, t.rms_norm_eps);
                std::swap(R, Rn);
            }
        }

        // The DSpark capture: the target layers' residual mean over the mHC streams (after the
        // Engram, before the attention mixes) into draft_capture [blocks * H, T] (slot = layer -
        // condition_from).
        if (draft_capture != nullptr) {
            const std::int32_t first = static_cast<std::int32_t>(t.dspark.condition_from);
            const std::int32_t blocks = static_cast<std::int32_t>(t.dspark.blocks);
            if (layer >= first && layer < first + blocks) {
                Tensor mean = arena.alloc(DType::FP32, {H, T});
                ops::hc_mean(*R, mean, static_cast<std::uint32_t>(S));
                const std::int32_t slot = layer - first;
                if (cudaMemcpy2DAsync(
                        static_cast<std::uint8_t*>(draft_capture->data) +
                            static_cast<std::size_t>(slot) * H * 4,
                        static_cast<std::size_t>(blocks) * H * 4, mean.data,
                        static_cast<std::size_t>(H) * 4, static_cast<std::size_t>(H) * 4,
                        static_cast<std::size_t>(T), cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
                    throw std::runtime_error("deepseek_v41 forward: the draft capture copy failed");
                }
            }
        }

        // attention sub-block
        Tensor att_pre = arena.alloc(DType::FP32, {S, T});
        Tensor att_post = arena.alloc(DType::FP32, {S, T});
        Tensor att_comb = arena.alloc(DType::FP32, {S * S, T});
        ops::mhc_mixes(*R, lp.mhc_attn.fn, lp.mhc_attn.scale, lp.mhc_attn.base, att_pre, att_post,
                       att_comb, S, t.rms_norm_eps, t.mhc.sinkhorn_eps, 2.0F, t.mhc.sinkhorn_iters,
                       t.mhc.sinkhorn_eps, arena);
        Tensor hc = arena.alloc(DType::BF16, {H, T});
        ops::mhc_pre_apply(*R, premix, hc, S);
        Tensor xin = arena.alloc(DType::BF16, {H, T});
        ops::rmsnorm(hc, lp.attn_norm, t.rms_norm_eps, false, xin, stream);
        Tensor att = arena.alloc(DType::BF16, {H, T});
        if (ratio == 0) {
            attention_prefill_window(lp.attention, t, xin, positions, att, arena, stream,
                                     state != nullptr ? &state->ring[static_cast<std::size_t>(layer)]
                                                      : nullptr);
        } else {
            const std::int32_t clen = T / ratio;
            Tensor posc = arena.alloc(DType::I32, {clen});
            {
                std::vector<std::int32_t> host(static_cast<std::size_t>(clen));
                for (std::int32_t i = 0; i < clen; ++i) host[static_cast<std::size_t>(i)] = i * ratio;
                upload(stream, posc.data, host.data(), host.size() * 4);
            }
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
            il.block_size = static_cast<std::int32_t>(t.indexer.block_size);
            il.level1_blocks = static_cast<std::int32_t>(t.indexer.level1_blocks);
            Tensor* comp_target = &ckv;
            Tensor comp_view;
            if (state != nullptr) {
                comp_view = Tensor(state->compressed[static_cast<std::size_t>(layer)].data,
                                   DType::BF16, {kvw, clen});
                comp_target = &comp_view;
                istate.index_k = Tensor(state->index_k[static_cast<std::size_t>(layer)].data,
                                        DType::BF16, {static_cast<std::int32_t>(t.indexer.head_dim), clen});
            }
            attention_prefill_compressed(
                lp.attention, kv_source ? &lp.compressor : nullptr,
                index_source ? &il : nullptr, &istate, t, ratio, xin, positions, posc, *comp_target,
                att, arena, stream,
                state != nullptr ? &state->ring[static_cast<std::size_t>(layer)] : nullptr);
        }
        ops::mhc_post(att, *R, att_post, att_comb, *Rn, S);
        std::swap(R, Rn);

        // ffn sub-block
        Tensor ffn_pre = arena.alloc(DType::FP32, {S, T});
        Tensor ffn_post = arena.alloc(DType::FP32, {S, T});
        Tensor ffn_comb = arena.alloc(DType::FP32, {S * S, T});
        ops::mhc_mixes(*R, lp.mhc_ffn.fn, lp.mhc_ffn.scale, lp.mhc_ffn.base, ffn_pre, ffn_post,
                       ffn_comb, S, t.rms_norm_eps, t.mhc.sinkhorn_eps, 2.0F, t.mhc.sinkhorn_iters,
                       t.mhc.sinkhorn_eps, arena);
        ops::mhc_pre_apply(*R, att_pre, hc, S);
        Tensor xf = arena.alloc(DType::BF16, {H, T});
        ops::rmsnorm(hc, lp.ffn_norm, t.rms_norm_eps, false, xf, stream);
        Tensor y = moe_forward(lp.moe, xf, static_cast<std::int32_t>(t.hidden_size),
                               static_cast<std::int32_t>(t.moe.intermediate),
                               static_cast<std::int32_t>(t.moe.experts),
                               static_cast<std::int32_t>(t.moe.top_k), t.moe.clamp, arena, stream);
        ops::mhc_post(y, *R, ffn_post, ffn_comb, *Rn, S);
        std::swap(R, Rn);
        if (cudaMemcpyAsync(premix.data, ffn_pre.data, static_cast<std::size_t>(S) * T * 4,
                            cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
            throw std::runtime_error("deepseek_v41 forward: the pre-mix copy failed");
        }
    }

    // The draft hidden ring seed: the last min(T, 128) columns of the capture into the state.
    if (state != nullptr && draft_capture != nullptr) {
        const std::int32_t blocks = static_cast<std::int32_t>(t.dspark.blocks);
        const std::size_t column = static_cast<std::size_t>(blocks) * H * 4;
        const std::int32_t rows = std::min<std::int32_t>(T, 128);
        for (std::int32_t i = 0; i < rows; ++i) {
            const std::int32_t position = T - rows + i;
            if (cudaMemcpyAsync(
                    static_cast<std::uint8_t*>(state->draft_h.data) +
                        static_cast<std::size_t>(position & 127) * column,
                    static_cast<const std::uint8_t*>(draft_capture->data) +
                        static_cast<std::size_t>(position) * column,
                    column, cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
                throw std::runtime_error("deepseek_v41 forward: the draft ring seed failed");
            }
        }
    }

    // The final pre collapse and the output norm.
    auto fscope = arena.scope();
    Tensor hc = arena.alloc(DType::BF16, {H, T});
    ops::mhc_pre_apply(*R, premix, hc, S);
    ops::rmsnorm(hc, p.output_norm, t.rms_norm_eps, false, hidden, stream);
    if (logits != nullptr) {
        project(hidden, p.output_head, *logits, arena, stream);
    }
}

}  // namespace infernix::models::deepseek_v41::execution
