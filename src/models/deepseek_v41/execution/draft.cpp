// infernix::models::deepseek_v41 - the DSpark drafter round.

#include "models/deepseek_v41/execution/draft.h"

#include "models/deepseek_v41/execution/attention.h"
#include "models/deepseek_v41/execution/moe.h"
#include "models/deepseek_v41/execution/project.h"

#include "infernix/ops/act_quant.h"
#include "infernix/ops/argmax.h"
#include "infernix/ops/cast.h"
#include "infernix/ops/embedding.h"
#include "infernix/ops/embedding_q4k.h"
#include "infernix/ops/linear.h"
#include "infernix/ops/mhc.h"
#include "infernix/ops/residual_add.h"
#include "infernix/ops/rmsnorm.h"
#include "infernix/ops/rope_interleaved.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace infernix::models::deepseek_v41::execution {
namespace {

constexpr float kBaseRopeTheta = 10000.0F;

void upload(cudaStream_t stream, void* dst, const void* src, std::size_t bytes) {
    if (cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, stream) != cudaSuccess) {
        throw std::runtime_error("deepseek_v41 draft: host-to-device copy failed");
    }
}

void copy2d(cudaStream_t stream, void* dst, std::size_t dpitch, const void* src, std::size_t spitch,
            std::size_t width, std::size_t height) {
    if (cudaMemcpy2DAsync(dst, dpitch, src, spitch, width, height, cudaMemcpyDeviceToDevice, stream) !=
        cudaSuccess) {
        throw std::runtime_error("deepseek_v41 draft: device copy failed");
    }
}

}  // namespace

void draft_round(const Parameters& p, const Config& c, const Tensor& main_hidden, std::int32_t rows,
                 std::int32_t last_token, std::int32_t pos0, Tensor& tokens, Tensor& confidence,
                 WorkspaceArena& arena, cudaStream_t stream) {
    if (!p.mtp.has_value()) {
        throw std::invalid_argument("deepseek_v41 draft: the artifact has no DSpark drafter");
    }
    const TextConfig& t = c.text;
    const auto& mtp = *p.mtp;
    const std::int32_t S = 4;
    const std::int32_t H = static_cast<std::int32_t>(t.hidden_size);
    const std::int32_t B = static_cast<std::int32_t>(t.dspark.draft_positions);
    const std::int32_t towers = static_cast<std::int32_t>(t.dspark.blocks);
    const std::int32_t rank = static_cast<std::int32_t>(t.dspark.markov_rank);
    const std::int32_t vocab = static_cast<std::int32_t>(t.vocab_size);
    const std::int32_t kvw = static_cast<std::int32_t>(t.attention.kv_lora_rank);
    const std::int32_t inter = static_cast<std::int32_t>(t.moe.intermediate);
    if (rows < 0 || rows > 128) {
        throw std::invalid_argument("deepseek_v41 draft: the confirmed history must be 0..128 positions");
    }
    if (static_cast<std::int32_t>(mtp.towers.size()) != towers) {
        throw std::invalid_argument("deepseek_v41 draft: the tower count differs from the config");
    }
    auto scope = arena.scope();

    // History positions [pos0 - rows, pos0).
    Tensor hpos = arena.alloc(DType::I32, {rows});
    {
        std::vector<std::int32_t> host(static_cast<std::size_t>(rows));
        for (std::int32_t i = 0; i < rows; ++i) host[static_cast<std::size_t>(i)] = pos0 - rows + i;
        upload(stream, hpos.data, host.data(), host.size() * 4);
    }
    // The block: [last token, noise x (B - 1)] and its absolute positions.
    Tensor block_ids = arena.alloc(DType::I32, {B});
    Tensor bpos = arena.alloc(DType::I32, {B});
    {
        std::vector<std::int32_t> ids(static_cast<std::size_t>(B)), pos(static_cast<std::size_t>(B));
        ids[0] = last_token;
        for (std::int32_t i = 1; i < B; ++i) ids[static_cast<std::size_t>(i)] = static_cast<std::int32_t>(t.dspark.noise_token_id);
        for (std::int32_t i = 0; i < B; ++i) pos[static_cast<std::size_t>(i)] = pos0 + i;
        upload(stream, block_ids.data, ids.data(), ids.size() * 4);
        upload(stream, bpos.data, pos.data(), pos.size() * 4);
    }

    // main_x = rms_norm(linear(act_quant(bf16(main_hidden)), main_proj), main_norm).
    Tensor mh_bf = arena.alloc(DType::BF16, {towers * H, rows});
    ops::cast_fp32_to_bf16(main_hidden, mh_bf, stream);
    Tensor mh_q = arena.alloc(DType::BF16, {towers * H, rows});
    ops::act_quant(mh_bf, mh_q, 32);
    Tensor mainx = arena.alloc(DType::BF16, {H, rows});
    project(mh_q, mtp.main_proj, mainx, arena, stream);
    Tensor mainx_n = arena.alloc(DType::BF16, {H, rows});
    ops::rmsnorm(mainx, mtp.main_norm, t.rms_norm_eps, false, mainx_n, stream);
    Tensor mainx_q = arena.alloc(DType::BF16, {H, rows});
    ops::act_quant(mainx_n, mainx_q, 32);

    // The block embeddings, repeated into the 4 mHC streams.
    Tensor emb = arena.alloc(DType::BF16, {H, B});
    ops::embedding_q4k_rows(block_ids, p.token_embedding, emb);
    Tensor r0 = arena.alloc(DType::BF16, {S * H, B});
    Tensor r1 = arena.alloc(DType::BF16, {S * H, B});
    for (std::int32_t s = 0; s < S; ++s) {
        copy2d(stream, static_cast<std::uint8_t*>(r0.data) + static_cast<std::size_t>(s) * H * 2,
               static_cast<std::size_t>(S) * H * 2, emb.data, static_cast<std::size_t>(H) * 2,
               static_cast<std::size_t>(H) * 2, static_cast<std::size_t>(B));
    }
    Tensor* R = &r0;
    Tensor* Rn = &r1;
    Tensor premix = arena.alloc(DType::FP32, {S, B});
    {
        std::vector<float> host(static_cast<std::size_t>(S) * B, 0.0F);
        for (std::int32_t col = 0; col < B; ++col) host[static_cast<std::size_t>(S) * col] = 1.0F;
        upload(stream, premix.data, host.data(), host.size() * 4);
    }

    for (std::int32_t tower = 0; tower < towers; ++tower) {
        auto tscope = arena.scope();
        const auto& tw = mtp.towers[static_cast<std::size_t>(tower)];
        // The tower's history KV from main_x: rms_norm(linear(act_quant(main_x), attn_kv), kv_norm)
        // at the confirmed positions, then the MX8 quantisation.
        Tensor hkv = arena.alloc(DType::BF16, {kvw, rows});
        project(mainx_q, tw.attention.kv, hkv, arena, stream);
        Tensor hkv_n = arena.alloc(DType::BF16, {kvw, rows});
        ops::rmsnorm(hkv, tw.attention.kv_norm, t.rms_norm_eps, false, hkv_n, stream);
        Tensor hkv3(hkv_n.data, DType::BF16, {kvw, 1, rows});
        ops::rope_interleaved(hpos, hkv3, kvw, 1, static_cast<std::int32_t>(t.attention.rotated_dim),
                              kBaseRopeTheta, 1.0F, 0, 32.0F, 1.0F, false);
        Tensor hkv_q = arena.alloc(DType::BF16, {kvw, rows});
        ops::act_quant(hkv_n, hkv_q, 32);

        // Attention sub-block.
        Tensor att_pre = arena.alloc(DType::FP32, {S, B});
        Tensor att_post = arena.alloc(DType::FP32, {S, B});
        Tensor att_comb = arena.alloc(DType::FP32, {S * S, B});
        ops::mhc_mixes(*R, tw.mhc_attn.fn, tw.mhc_attn.scale, tw.mhc_attn.base, att_pre, att_post,
                       att_comb, S, t.rms_norm_eps, t.mhc.sinkhorn_eps, 2.0F, t.mhc.sinkhorn_iters,
                       t.mhc.sinkhorn_eps, arena);
        Tensor hc = arena.alloc(DType::BF16, {H, B});
        ops::mhc_pre_apply(*R, premix, hc, S);
        Tensor xin = arena.alloc(DType::BF16, {H, B});
        ops::rmsnorm(hc, tw.attn_norm, t.rms_norm_eps, false, xin, stream);
        Tensor att = arena.alloc(DType::BF16, {H, B});
        attention_prefill_block(tw.attention, t, xin, bpos, hkv_q, att, arena, stream);
        ops::mhc_post(att, *R, att_post, att_comb, *Rn, S);
        std::swap(R, Rn);

        // FFN sub-block.
        Tensor ffn_pre = arena.alloc(DType::FP32, {S, B});
        Tensor ffn_post = arena.alloc(DType::FP32, {S, B});
        Tensor ffn_comb = arena.alloc(DType::FP32, {S * S, B});
        ops::mhc_mixes(*R, tw.mhc_ffn.fn, tw.mhc_ffn.scale, tw.mhc_ffn.base, ffn_pre, ffn_post,
                       ffn_comb, S, t.rms_norm_eps, t.mhc.sinkhorn_eps, 2.0F, t.mhc.sinkhorn_iters,
                       t.mhc.sinkhorn_eps, arena);
        ops::mhc_pre_apply(*R, att_pre, hc, S);
        Tensor xf = arena.alloc(DType::BF16, {H, B});
        ops::rmsnorm(hc, tw.ffn_norm, t.rms_norm_eps, false, xf, stream);
        Tensor y = moe_forward(tw.moe, xf, H, inter, static_cast<std::int32_t>(t.dspark.experts),
                               static_cast<std::int32_t>(t.dspark.top_k), t.moe.clamp, arena, stream);
        ops::mhc_post(y, *R, ffn_post, ffn_comb, *Rn, S);
        std::swap(R, Rn);
        if (cudaMemcpyAsync(premix.data, ffn_pre.data, static_cast<std::size_t>(S) * B * 4,
                            cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
            throw std::runtime_error("deepseek_v41 draft: the pre-mix copy failed");
        }
    }

    // Exit: the final pre collapse, out_norm, the shared output head (BF16 logits).
    auto fscope = arena.scope();
    Tensor h = arena.alloc(DType::BF16, {H, B});
    ops::mhc_pre_apply(*R, premix, h, S);
    Tensor hn = arena.alloc(DType::BF16, {H, B});
    ops::rmsnorm(h, mtp.out_norm, t.rms_norm_eps, false, hn, stream);
    Tensor logits = arena.alloc(DType::BF16, {vocab, B});
    project(hn, p.output_head, logits, arena, stream);

    // The Markov chain: tokens[0] = last_token; per position i, bias = markov_head . markov_embd[tok_i]
    // added to the logits column, argmax -> tokens[i+1].
    upload(stream, tokens.data, &last_token, 4);
    for (std::int32_t i = 0; i < B; ++i) {
        Tensor tok_i(static_cast<std::uint8_t*>(tokens.data) + static_cast<std::size_t>(i) * 4, DType::I32, {1});
        Tensor row = arena.alloc(DType::BF16, {rank, 1});
        ops::embedding(tok_i, mtp.markov_table, row, stream);
        Tensor bias = arena.alloc(DType::BF16, {vocab, 1});
        ops::linear(row, mtp.markov_head_weight, bias, ops::LinearPolicy::A16Only, arena, stream);
        Tensor col(static_cast<std::uint8_t*>(logits.data) + static_cast<std::size_t>(vocab) * i * 2,
                   DType::BF16, {vocab, 1});
        ops::residual_add(bias, col, stream);
        if (i + 1 < B) {
            Tensor tok_next(static_cast<std::uint8_t*>(tokens.data) + static_cast<std::size_t>(i + 1) * 4,
                            DType::I32, {1});
            ops::argmax(col, tok_next, vocab, stream);
        }
    }

    // The confidence head over [h_i; markov_embd[tok_i]] in FP32.
    Tensor emb_rows = arena.alloc(DType::BF16, {rank, B});
    ops::embedding(tokens, mtp.markov_table, emb_rows, stream);
    Tensor cin = arena.alloc(DType::BF16, {H + rank, B});
    copy2d(stream, cin.data, static_cast<std::size_t>(H + rank) * 2, h.data,
           static_cast<std::size_t>(H) * 2, static_cast<std::size_t>(H) * 2, static_cast<std::size_t>(B));
    copy2d(stream, static_cast<std::uint8_t*>(cin.data) + static_cast<std::size_t>(H) * 2,
           static_cast<std::size_t>(H + rank) * 2, emb_rows.data, static_cast<std::size_t>(rank) * 2,
           static_cast<std::size_t>(rank) * 2, static_cast<std::size_t>(B));
    ops::linear(cin, mtp.confidence_weight, confidence, ops::LinearPolicy::A16Only, arena, stream);
}

}  // namespace infernix::models::deepseek_v41::execution
