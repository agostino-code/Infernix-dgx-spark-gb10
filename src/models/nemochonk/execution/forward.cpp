// infernix::models::nemochonk - the prefill forward: wide-residual streams, GDP / DSA mixers,
// dense clamped-ReLU2 FFN, latent shortcut MoE with MXFP4 experts, final readout and head.

#include "models/nemochonk/execution/forward.h"

#include "models/nemochonk/execution/decode.h"

#include "infernix/ops/causal_conv1d_silu.h"
#include "infernix/ops/cast.h"
#include "infernix/ops/clamped_relu2.h"
#include "infernix/ops/column_gather.h"
#include "infernix/ops/dsa_attention.h"
#include "infernix/ops/embedding.h"
#include "infernix/ops/gated_rmsnorm_groups.h"
#include "infernix/ops/gdp_scan.h"
#include "infernix/ops/indexer_scores.h"
#include "infernix/ops/indexer_topk.h"
#include "infernix/ops/layer_norm.h"
#include "infernix/ops/linear.h"
#include "infernix/ops/mxfp4_linear.h"
#include "infernix/ops/mxfp4_moe.h"
#include "infernix/ops/residual_add.h"
#include "infernix/ops/rmsnorm.h"
#include "infernix/ops/sigmoid_router.h"
#include "infernix/ops/wide_residual.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace infernix::models::nemochonk::execution {
namespace {

Tensor alloc_bf16(WorkspaceArena& arena, std::int32_t d0, std::int32_t d1) {
    return arena.alloc(DType::BF16, {d0, d1});
}
Tensor alloc_bf16(WorkspaceArena& arena, std::int32_t d0, std::int32_t d1, std::int32_t d2) {
    return arena.alloc(DType::BF16, {d0, d1, d2});
}

void project_into(const LinearParameters& w, const Tensor& x, Tensor& out, WorkspaceArena& arena,
                  cudaStream_t stream) {
    ops::linear(x, w.weight, out, w.policy, arena, stream);
}

Tensor project(const LinearParameters& w, const Tensor& x, std::int32_t tokens, WorkspaceArena& arena,
               cudaStream_t stream) {
    Tensor out = alloc_bf16(arena, w.weight.n, tokens);
    project_into(w, x, out, arena, stream);
    return out;
}

void zero(WorkspaceArena& arena, Tensor& t, cudaStream_t stream) {
    (void)arena;
    if (cudaMemsetAsync(t.data, 0, t.bytes(), stream) != cudaSuccess) {
        throw std::runtime_error("nemochonk forward: zeroing a state buffer failed");
    }
}

// GDP linear attention (reference `gdp.py` MastralGDPAttention.forward + gated delta rule).
// Native V=64, K=128 path (zero padding eliminated, compact decay/beta, single-launch replay).
void gdp_attention(const Config& c, const GdpParameters& g, const Tensor& x, Tensor& mixer,
                   WorkspaceArena& arena, DeviceExecutionView execution, LayerDecodeState* state,
                   GdpReplayRecord* replay = nullptr, std::int32_t gdp_idx = 0) {
    const cudaStream_t stream = execution.stream;
    const auto& gc = c.text.gdp;
    const std::int32_t tokens = x.ne[1];
    const std::int32_t heads = static_cast<std::int32_t>(gc.key_heads);
    const std::int32_t kd = static_cast<std::int32_t>(gc.key_head_dim);
    const std::int32_t vh = static_cast<std::int32_t>(gc.value_heads);
    const std::int32_t vd = static_cast<std::int32_t>(gc.value_head_dim);
    const std::int32_t h = static_cast<std::int32_t>(gc.householder);
    auto scope = arena.scope();

    const bool recording = (replay != nullptr && state != nullptr && tokens <= replay->window_stride);
    const std::int32_t q_w = heads * kd;
    const std::int32_t k_w = heads * h * kd;
    const std::int32_t v_w = vh * h * vd;

    Tensor q = project(g.wq, x, tokens, arena, stream);
    Tensor k = project(g.wk, x, tokens, arena, stream);
    Tensor v = project(g.wv, x, tokens, arena, stream);
    Tensor gate = project(g.wo_gate, x, tokens, arena, stream);
    Tensor a = project(g.w_decay, x, tokens, arena, stream);
    Tensor beta_logits = project(g.w_beta, x, tokens, arena, stream);

    Tensor q_state, k_state, v_state;
    if (recording) {
        const std::int64_t l_off = static_cast<std::int64_t>(gdp_idx) * replay->window_stride;
        if (cudaMemcpyAsync(replay->q_in_rec + l_off * q_w, q.data, q.bytes(),
                            cudaMemcpyDeviceToDevice, stream) != cudaSuccess ||
            cudaMemcpyAsync(replay->k_in_rec + l_off * k_w, k.data, k.bytes(),
                            cudaMemcpyDeviceToDevice, stream) != cudaSuccess ||
            cudaMemcpyAsync(replay->v_in_rec + l_off * v_w, v.data, v.bytes(),
                            cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
            throw std::runtime_error("nemochonk gdp: pre-conv record copy failed");
        }
        q_state = alloc_bf16(arena, q_w, 3);
        k_state = alloc_bf16(arena, k_w, 3);
        v_state = alloc_bf16(arena, v_w, 3);
        if (cudaMemcpyAsync(q_state.data, state->q_conv.data, state->q_conv.bytes(),
                            cudaMemcpyDeviceToDevice, stream) != cudaSuccess ||
            cudaMemcpyAsync(k_state.data, state->k_conv.data, state->k_conv.bytes(),
                            cudaMemcpyDeviceToDevice, stream) != cudaSuccess ||
            cudaMemcpyAsync(v_state.data, state->v_conv.data, state->v_conv.bytes(),
                            cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
            throw std::runtime_error("nemochonk gdp: temp conv state copy failed");
        }
    } else {
        q_state = state != nullptr && state->q_conv.data != nullptr ? state->q_conv
                                                                     : alloc_bf16(arena, q_w, 3);
        k_state = state != nullptr && state->k_conv.data != nullptr ? state->k_conv
                                                                     : alloc_bf16(arena, k_w, 3);
        v_state = state != nullptr && state->v_conv.data != nullptr ? state->v_conv
                                                                     : alloc_bf16(arena, v_w, 3);
        if (state == nullptr || state->q_conv.data == nullptr) {
            zero(arena, q_state, stream);
            zero(arena, k_state, stream);
            zero(arena, v_state, stream);
        }
    }
    Tensor qc = alloc_bf16(arena, q_w, tokens);
    Tensor kc = alloc_bf16(arena, k_w, tokens);
    Tensor vc = recording
                    ? Tensor(replay->v_out_rec +
                                 static_cast<std::int64_t>(gdp_idx) * replay->window_stride * v_w,
                             DType::BF16, {v_w, tokens})
                    : alloc_bf16(arena, v_w, tokens);
    ops::causal_conv1d_silu(q, g.q_conv1d, q_state, qc, stream);
    ops::causal_conv1d_silu(k, g.k_conv1d, k_state, kc, stream);
    ops::causal_conv1d_silu(v, g.v_conv1d, v_state, vc, stream);

    Tensor q_norm = arena.alloc(DType::FP32, {kd, heads, tokens});
    Tensor k_norm =
        recording
            ? Tensor(replay->k_norm_rec +
                         static_cast<std::int64_t>(gdp_idx) * replay->window_stride * heads * h * kd,
                     DType::FP32, {kd, heads * h, tokens})
            : arena.alloc(DType::FP32, {kd, heads * h, tokens});
    Tensor decay =
        recording
            ? Tensor(replay->decay_rec +
                         static_cast<std::int64_t>(gdp_idx) * replay->window_stride * heads,
                     DType::FP32, {heads, tokens})
            : arena.alloc(DType::FP32, {heads, tokens});
    Tensor beta =
        recording
            ? Tensor(replay->beta_rec +
                         static_cast<std::int64_t>(gdp_idx) * replay->window_stride * heads * h,
                     DType::FP32, {heads * h, tokens})
            : arena.alloc(DType::FP32, {heads * h, tokens});

    ops::GdpScanConfig scfg;
    scfg.heads                 = heads;
    scfg.key_dim               = kd;
    scfg.value_dim             = vd;
    scfg.householder           = h;
    scfg.decay_lower_bound     = gc.decay_lower_bound;
    scfg.has_decay_lower_bound = gc.decay_lower_bound_set;
    scfg.q_scale               = 1.0F / std::sqrt(static_cast<float>(kd));
    ops::gdp_prepare_native(scfg, qc.view({kd, heads, tokens}), kc.view({kd, heads * h, tokens}), a,
                            beta_logits, g.a_log, g.dt_bias, q_norm, k_norm, decay, beta, stream);

    Tensor ssm_in = state != nullptr && state->ssm.data != nullptr ? state->ssm
                                                                   : arena.alloc(DType::FP32, {kd, vd, vh});
    if (state == nullptr || state->ssm.data == nullptr) { zero(arena, ssm_in, stream); }
    Tensor ssm_out = recording ? arena.alloc(DType::FP32, {kd, vd, vh}) : ssm_in;
    Tensor compact = alloc_bf16(arena, vd, vh, tokens);
    ops::gdp_scan_native(scfg, q_norm, k_norm, vc.view({vd, vh * h, tokens}), decay, beta, ssm_in,
                         ssm_out, &compact, stream);

    Tensor flat = compact.view({vd * vh, tokens});
    Tensor y = alloc_bf16(arena, vd * vh, tokens);
    ops::gated_rmsnorm_groups(flat, g.o_norm, gate, c.text.rms_norm_eps, vd, y, stream);
    project_into(g.wo, y, mixer, arena, stream);
}

// DSA sparse MQA attention with its own indexer (reference `sparse_mqa.py` + `indexer.py`).
void dsa_attention_params(const Config& c, const DsaParameters& dsa, const IndexerParameters& ix_p,
                          const Tensor& x, Tensor& mixer, WorkspaceArena& arena,
                          DeviceExecutionView execution, LayerDecodeState* state,
                          std::int32_t position) {
    const cudaStream_t stream = execution.stream;
    const auto& t = c.text;
    const auto& ac = t.attention;
    const auto& ix = t.indexer;
    const std::int32_t tokens = x.ne[1];
    const std::int32_t hidden = static_cast<std::int32_t>(t.hidden_size);
    const std::int32_t qh = static_cast<std::int32_t>(ac.heads);
    const std::int32_t kh_dim = static_cast<std::int32_t>(ac.key_width());
    const std::int32_t kd = static_cast<std::int32_t>(ac.head_dim);
    const std::int32_t ih = static_cast<std::int32_t>(ix.heads);
    const std::int32_t id = static_cast<std::int32_t>(ix.head_dim);
    if (tokens <= 0) { throw std::invalid_argument("nemochonk forward: empty sequence"); }
    auto scope = arena.scope();

    Tensor q = project(dsa.wq, x, tokens, arena, stream);
    Tensor k = project(dsa.wk, x, tokens, arena, stream);
    Tensor v = project(dsa.wv, x, tokens, arena, stream);

    const std::int32_t n_total = position + tokens;
    const bool need_indexer = n_total > static_cast<std::int32_t>(ix.top_k);
    // Indexer: always compute & cache `ik` so the cache is valid past top_k; skip query/scores/
    // top-k when every causal key fits inside top_k.
    Tensor iq;
    Tensor iw;
    if (need_indexer) {
        Tensor qn = alloc_bf16(arena, hidden, tokens);
        ops::layer_norm(x, ix_p.q_input_norm, ix_p.q_input_norm_bias, ix.norm_eps, qn, stream);
        iq = project(ix_p.wq_b, qn, tokens, arena, stream);
        iw = project(ix_p.weights_proj, x, tokens, arena, stream);
    }
    Tensor ik_raw = project(ix_p.wk, x, tokens, arena, stream);
    Tensor ik = alloc_bf16(arena, id, tokens);
    ops::layer_norm(ik_raw, ix_p.k_norm, ix_p.k_norm_bias, ix.norm_eps, ik, stream);
    if (state != nullptr && state->k_cache.data != nullptr) {
        const std::int32_t cap = state->k_cache.ne[1];
        if (position + tokens > cap) { throw std::invalid_argument("nemochonk forward: DSA cache overflow"); }
        const std::size_t row = static_cast<std::size_t>(state->k_cache.ne[0]) * 2;
        for (const auto& pair : {std::pair<const Tensor*, Tensor*>{&k, &state->k_cache},
                                 std::pair<const Tensor*, Tensor*>{&v, &state->v_cache}}) {
            if (cudaMemcpyAsync(static_cast<std::uint8_t*>(pair.second->data) +
                                    static_cast<std::size_t>(position) * row,
                                pair.first->data, row * static_cast<std::size_t>(tokens),
                                cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
                throw std::runtime_error(std::string("nemochonk forward: DSA cache copy failed: ") +
                                         cudaGetErrorString(cudaGetLastError()));
            }
        }
        if (cudaMemcpyAsync(static_cast<std::uint8_t*>(state->ik_cache.data) +
                                static_cast<std::size_t>(position) * state->ik_cache.ne[0] * 2,
                            ik.data, static_cast<std::size_t>(id) * 2 * static_cast<std::size_t>(tokens),
                            cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
            throw std::runtime_error("nemochonk forward: indexer cache copy failed");
        }
    }

    const float attn_scale = 1.0F / std::sqrt(static_cast<float>(kd));
    const float wts_scale = 1.0F / (std::sqrt(static_cast<float>(id)) * std::sqrt(static_cast<float>(ih)));
    Tensor attn = alloc_bf16(arena, qh * kd, tokens);
    constexpr std::int64_t kScoreCapFloats = (64LL << 20) / sizeof(float);
    for (std::int32_t begin = 0; begin < tokens; ) {
        const std::int32_t n_est = position + begin + 1;
        const std::int32_t max_len_for_scores =
            need_indexer ? static_cast<std::int32_t>(std::max<std::int64_t>(1, kScoreCapFloats / n_est)) : 256;
        const std::int32_t chunk = std::clamp<std::int32_t>(max_len_for_scores, 1, 256);
        const std::int32_t len = std::min(chunk, tokens - begin);
        const std::int32_t n = position + begin + len; // keys 0..n-1 (causal)
        auto cscope = arena.scope();
        Tensor q_c = q.slice(1, begin, len);
        Tensor q3 = q_c.view({kd, qh, len});
        Tensor out_c = attn.slice(1, begin, len);
        Tensor out3 = out_c.view({kd, qh, len});
        Tensor k_c = state != nullptr && state->k_cache.data != nullptr ? state->k_cache.slice(1, 0, n)
                                                                         : k.slice(1, 0, n);
        Tensor v_c = state != nullptr && state->v_cache.data != nullptr ? state->v_cache.slice(1, 0, n)
                                                                         : v.slice(1, 0, n);
        if (n <= static_cast<std::int32_t>(ix.top_k)) {
            ops::dsa_attention_maybe_sparse(q3, k_c, v_c, nullptr, position + begin, out3,
                                            attn_scale, stream, &arena);
        } else {
            Tensor iq_c = iq.slice(1, begin, len);
            Tensor iq3 = iq_c.view({id, ih, len});
            Tensor iw_c = iw.slice(1, begin, len);
            Tensor ik_c = state != nullptr && state->ik_cache.data != nullptr ? state->ik_cache.slice(1, 0, n)
                                                                             : ik.slice(1, 0, n);
            Tensor scores = arena.alloc(DType::FP32, {n, len});
            ops::indexer_scores(iq3, ik_c, iw_c, scores, ih, id, wts_scale, stream);
            Tensor lens = arena.alloc(DType::I32, {len});
            ops::fill_causal_lens(lens, position + begin + 1, stream);
            const std::int32_t k_eff = std::min<std::int32_t>(static_cast<std::int32_t>(ix.top_k), n);
            Tensor idx = arena.alloc(DType::I32, {k_eff, len});
            ops::indexer_topk(scores, lens, nullptr, idx, k_eff, 0, stream);
            ops::dsa_attention_maybe_sparse(q3, k_c, v_c, &idx, position + begin, out3,
                                            attn_scale, stream, &arena);
        }
        begin += len;
    }
    project_into(dsa.wo, attn, mixer, arena, stream);
}

void dsa_attention(const Config& c, const LayerParameters& lp, const Tensor& x, Tensor& mixer,
                   WorkspaceArena& arena, DeviceExecutionView execution, LayerDecodeState* state,
                   std::int32_t position) {
    dsa_attention_params(c, lp.dsa, lp.indexer, x, mixer, arena, execution, state, position);
}

// Dense clamped-ReLU2 FFN (reference `mlp.py`).
void dense_ffn(const Config& c, const LayerParameters& lp, const Tensor& x, Tensor& update,
               WorkspaceArena& arena, cudaStream_t stream) {
    auto scope = arena.scope();
    Tensor h = project(lp.dense_w1, x, x.ne[1], arena, stream);
    Tensor a = alloc_bf16(arena, h.ne[0], h.ne[1]);
    ops::clamped_relu2(h, a, c.text.activation_tanh_clamp_scale, stream);
    project_into(lp.dense_w2, a, update, arena, stream);
}

// Latent shortcut MoE: router on the normed shortcut, MXFP4 experts on the down-projected
// shortcut, latent norm + up projection, shared expert on the FFN input. `shortcut` is the
// read+norm of the residual streams at the block entry (before the attention write), as the
// reference's block_input shortcut read is.
void moe_ffn_params(const Config& c, const MoeParameters& m, const Tensor& shortcut,
                    const Tensor& ffn_in, Tensor& update, WorkspaceArena& arena,
                    DeviceExecutionView execution) {
    const cudaStream_t stream = execution.stream;
    const auto& t = c.text;
    const std::int32_t tokens = ffn_in.ne[1];
    const std::int32_t hidden = static_cast<std::int32_t>(t.hidden_size);
    const std::int32_t inter = static_cast<std::int32_t>(t.moe.intermediate);
    const std::int32_t latent = static_cast<std::int32_t>(t.moe.latent);
    const std::int32_t experts = static_cast<std::int32_t>(t.moe.experts);
    const std::int32_t top_k = static_cast<std::int32_t>(t.moe.top_k);
    const float clamp = t.activation_tanh_clamp_scale;
    auto scope = arena.scope();

    Tensor idx = arena.alloc(DType::I32, {top_k, tokens});
    Tensor wt = arena.alloc(DType::FP32, {top_k, tokens});
    ops::sigmoid_router(shortcut, m.gate, m.router_biases, idx, wt, experts, top_k, t.moe.routed_scale, arena, stream);
    Tensor routed_in = project(m.routed_down_proj, shortcut, tokens, arena, stream);
    if (routed_in.ne[0] != latent) {
        throw std::invalid_argument("nemochonk forward: routed_down_proj width differs from the latent size");
    }

    Tensor acc = arena.alloc(DType::FP32, {latent, tokens});
    if (tokens <= 8) {
        // Device-dispatched MXFP4 MoE for decode (T=1) and expert-deduplicated verify (T<=8).
        Tensor act  = alloc_bf16(arena, inter, top_k * tokens);
        Tensor part = alloc_bf16(arena, latent, top_k * tokens);
        ops::mxfp4_moe_batch(routed_in, idx, wt, m.expert_table, experts, top_k, latent, inter,
                             clamp, act, part, acc, stream, &arena);
    } else {
        ops::mxfp4_moe_prefill(routed_in, idx, wt, m.expert_table, experts, top_k, latent, inter,
                               clamp, arena, acc, stream);
    }
    Tensor routed = alloc_bf16(arena, latent, tokens);
    ops::cast_fp32_to_bf16(acc, routed, stream);
    Tensor normed = alloc_bf16(arena, latent, tokens);
    ops::rmsnorm(routed, m.routed_norm, t.rms_norm_eps, false, normed, stream);
    Tensor routed_out = alloc_bf16(arena, hidden, tokens);
    project_into(m.routed_up_proj, normed, routed_out, arena, stream);
    Tensor shared_h = project(m.shared_w1, ffn_in, tokens, arena, stream);
    Tensor shared_a = alloc_bf16(arena, shared_h.ne[0], tokens);
    ops::clamped_relu2(shared_h, shared_a, clamp, stream);
    project_into(m.shared_w2, shared_a, update, arena, stream);
    ops::residual_add(routed_out, update, stream);
}

void moe_ffn(const Config& c, const LayerParameters& lp, const Tensor& shortcut, const Tensor& ffn_in,
             Tensor& update, WorkspaceArena& arena, DeviceExecutionView execution) {
    moe_ffn_params(c, lp.moe, shortcut, ffn_in, update, arena, execution);
}

void run_trunk_forward(const Parameters& p, const Config& c, const Tensor& ids, Tensor& hidden,
                       Tensor* logits, WorkspaceArena& arena, DeviceExecutionView execution,
                       SequenceState* state, std::int32_t start_position,
                       GdpReplayRecord* replay = nullptr) {
    const auto& t = c.text;
    const cudaStream_t stream = execution.stream;
    const std::int32_t tokens = ids.ne[0];
    if (state != nullptr && state->layers.size() != t.num_hidden_layers) {
        throw std::invalid_argument("nemochonk forward: the decode state does not match the layer plan");
    }
    const std::int32_t hidden_size = static_cast<std::int32_t>(t.hidden_size);
    const std::int32_t streams_count = static_cast<std::int32_t>(t.residual.streams);
    const std::int32_t layers = static_cast<std::int32_t>(t.num_hidden_layers);
    if (tokens <= 0) { throw std::invalid_argument("nemochonk forward: empty sequence"); }
    if (hidden.ne[0] != hidden_size || hidden.ne[1] != tokens || hidden.dtype != DType::BF16 ||
        !hidden.is_contiguous()) {
        throw std::invalid_argument("nemochonk forward: hidden must be contiguous BF16 [H, T]");
    }
    auto scope = arena.scope();

    Tensor emb = alloc_bf16(arena, hidden_size, tokens);
    ops::embedding(ids, p.token_embedding, emb, stream);
    Tensor streams_a = alloc_bf16(arena, hidden_size, streams_count, tokens);
    Tensor streams_b = alloc_bf16(arena, hidden_size, streams_count, tokens);
    for (std::int32_t s = 0; s < streams_count; ++s) {
        if (cudaMemcpy2DAsync(static_cast<std::uint8_t*>(streams_a.data) +
                                  static_cast<std::size_t>(s) * hidden_size * 2,
                              static_cast<std::size_t>(hidden_size * streams_count) * 2, emb.data,
                              static_cast<std::size_t>(hidden_size) * 2, static_cast<std::size_t>(hidden_size) * 2,
                              static_cast<std::size_t>(tokens), cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
            throw std::runtime_error("nemochonk forward: the stream copy failed");
        }
    }
    Tensor* in = &streams_a;
    Tensor* out = &streams_b;
    Tensor attn_in = alloc_bf16(arena, hidden_size, tokens);
    Tensor mixer = alloc_bf16(arena, hidden_size, tokens);
    Tensor ffn_in = alloc_bf16(arena, hidden_size, tokens);
    Tensor update = alloc_bf16(arena, hidden_size, tokens);

    std::int32_t gdp_idx = 0;
    for (std::int32_t layer = 0; layer < layers; ++layer) {
        auto lscope = arena.scope();
        const auto& lp = p.layers[static_cast<std::size_t>(layer)];
        ops::wide_residual_read(*in, lp.attention_connection.read, lp.attention_norm, t.rms_norm_eps,
                                streams_count, attn_in, stream);
        Tensor shortcut;
        if (lp.is_moe) {
            shortcut = alloc_bf16(arena, hidden_size, tokens);
            ops::wide_residual_read(*in, lp.moe.shortcut_reader, lp.moe.shortcut_norm, t.rms_norm_eps,
                                    streams_count, shortcut, stream);
        }
        LayerDecodeState* layer_state = state != nullptr ? &state->layers[static_cast<std::size_t>(layer)] : nullptr;
        if (lp.is_gdp) {
            gdp_attention(c, lp.gdp, attn_in, mixer, arena, execution, layer_state, replay, gdp_idx++);
        } else {
            dsa_attention(c, lp, attn_in, mixer, arena, execution, layer_state, start_position);
        }
        if (lp.has_ffn) {
            ops::wide_residual_write_read(*in, mixer, lp.attention_connection.write,
                                          lp.attention_connection.retention, t.residual.max_forget,
                                          lp.ffn_connection.read, lp.ffn_norm, t.rms_norm_eps,
                                          streams_count, *out, ffn_in, stream);
            std::swap(in, out);
            if (lp.is_moe) {
                moe_ffn(c, lp, shortcut, ffn_in, update, arena, execution);
            } else {
                dense_ffn(c, lp, ffn_in, update, arena, stream);
            }
            ops::wide_residual_write(*in, update, lp.ffn_connection.write, lp.ffn_connection.retention,
                                     t.residual.max_forget, streams_count, *out, stream);
            std::swap(in, out);
        } else {
            ops::wide_residual_write(*in, mixer, lp.attention_connection.write, lp.attention_connection.retention,
                                     t.residual.max_forget, streams_count, *out, stream);
            std::swap(in, out);
        }
    }

    ops::wide_residual_read(*in, p.wide_residual_readout, p.final_norm, t.rms_norm_eps, streams_count,
                            hidden, stream);
    if (logits != nullptr) {
        project_into(p.output_head, hidden, *logits, arena, stream);
    }
    if (state != nullptr) { state->position = start_position + tokens; }
}

} // namespace

void prefill_forward(const Parameters& p, const Config& c, const Tensor& ids, Tensor& hidden,
                     Tensor* logits, WorkspaceArena& arena, DeviceExecutionView execution,
                     SequenceState* state) {
    const std::int32_t start_position = state != nullptr ? state->position : 0;
    if (state != nullptr && (start_position < 0 || start_position + ids.ne[0] > state->capacity)) {
        throw std::invalid_argument("nemochonk prefill: sequence exceeds state capacity");
    }
    run_trunk_forward(p, c, ids, hidden, logits, arena, execution, state, start_position);
}

void verify_forward(const Parameters& p, const Config& c, const Tensor& ids, Tensor& hidden,
                    Tensor* logits, WorkspaceArena& arena, DeviceExecutionView execution,
                    SequenceState& state, GdpReplayRecord* replay) {
    if (state.position < 0 || state.position + ids.ne[0] > state.capacity) {
        throw std::invalid_argument("nemochonk verify: sequence exceeds state capacity");
    }
    run_trunk_forward(p, c, ids, hidden, logits, arena, execution, &state, state.position, replay);
}

void commit_gdp_replay(const GdpReplayRecord& replay, std::int32_t kept, cudaStream_t stream) {
    if (replay.gdp_layers <= 0 || kept <= 0) { return; }
    ops::gdp_conv_commit_multilayer(replay.gdp_layers, replay.q_width, 4, kept,
                                    replay.window_stride, replay.q_in_rec, replay.d_qc_ptrs,
                                    stream);
    ops::gdp_conv_commit_multilayer(replay.gdp_layers, replay.k_width, 4, kept,
                                    replay.window_stride, replay.k_in_rec, replay.d_kc_ptrs,
                                    stream);
    ops::gdp_conv_commit_multilayer(replay.gdp_layers, replay.v_width, 4, kept,
                                    replay.window_stride, replay.v_in_rec, replay.d_vc_ptrs,
                                    stream);
    ops::GdpScanConfig scfg;
    scfg.heads       = replay.heads;
    scfg.key_dim     = replay.key_dim;
    scfg.value_dim   = replay.value_dim;
    scfg.householder = replay.householder;
    scfg.q_scale     = 1.0F / std::sqrt(static_cast<float>(replay.key_dim));
    ops::gdp_commit_multilayer(scfg, replay.gdp_layers, kept, replay.window_stride,
                               replay.k_norm_rec, replay.v_out_rec, replay.decay_rec,
                               replay.beta_rec, replay.d_ssm_ptrs, stream);
}

void mtp_step(const Parameters& p, const Config& c, const Tensor& token, const Tensor& prev_hidden,
              Tensor& out_hidden, Tensor* logits, WorkspaceArena& arena,
              DeviceExecutionView execution, SequenceState& state) {
    if (!p.mtp.has_value() || p.mtp->layers.empty()) {
        throw std::invalid_argument("nemochonk mtp: MTP parameters are not loaded");
    }
    const auto& t             = c.text;
    const auto& mtp           = *p.mtp;
    const auto& ml            = mtp.layers[0];
    const cudaStream_t stream = execution.stream;
    const std::int32_t h      = static_cast<std::int32_t>(t.hidden_size);
    if (state.mtp_position < 0 || state.mtp_position >= state.capacity) {
        throw std::invalid_argument("nemochonk mtp: position outside state capacity");
    }
    if (prev_hidden.ne[0] != h || prev_hidden.ne[1] != 1 || out_hidden.ne[0] != h ||
        out_hidden.ne[1] != 1) {
        throw std::invalid_argument("nemochonk mtp: hidden must be BF16 [H, 1]");
    }
    auto scope = arena.scope();
    if (token.dtype != DType::I32 || token.ne[0] != 1 || token.ne[1] != 1 ||
        token.ne[2] != 1 || token.ne[3] != 1 || token.data == nullptr) {
        throw std::invalid_argument("nemochonk mtp: token must be I32 [1]");
    }
    Tensor emb = alloc_bf16(arena, h, 1);
    ops::embedding(token, p.token_embedding, emb, stream);

    // Concat [norm_e(emb), norm_h(prev_hidden)] -> mtp_linear -> x [H, 1].
    Tensor cat_in = alloc_bf16(arena, 2 * h, 1);
    Tensor emb_norm = Tensor(cat_in.data, DType::BF16, {h, 1});
    Tensor hid_norm = Tensor(static_cast<std::uint8_t*>(cat_in.data) + static_cast<std::size_t>(h) * 2,
                             DType::BF16, {h, 1});
    ops::rmsnorm(emb, mtp.embedding_norm, t.rms_norm_eps, false, emb_norm, stream);
    ops::rmsnorm(prev_hidden, mtp.hidden_norm, t.rms_norm_eps, false, hid_norm, stream);

    Tensor x = alloc_bf16(arena, h, 1);
    project_into(mtp.input_projection, cat_in, x, arena, stream);

    // Single-stream DSA + MoE decoder block (reference mtp.py MistralLarge5MTPDecoderLayer).
    Tensor attn_in = alloc_bf16(arena, h, 1);
    ops::rmsnorm(x, ml.attention_norm, t.rms_norm_eps, false, attn_in, stream);
    Tensor shortcut = alloc_bf16(arena, h, 1);
    ops::rmsnorm(x, ml.moe.shortcut_norm, t.rms_norm_eps, false, shortcut, stream);

    Tensor attn_out = alloc_bf16(arena, h, 1);
    dsa_attention_params(c, ml.attention, ml.indexer, attn_in, attn_out, arena, execution,
                         &state.mtp, state.mtp_position);

    // residual = x + attn_out
    ops::residual_add(x, attn_out, stream);

    Tensor ffn_in = alloc_bf16(arena, h, 1);
    ops::rmsnorm(attn_out, ml.ffn_norm, t.rms_norm_eps, false, ffn_in, stream);

    Tensor ffn_out = alloc_bf16(arena, h, 1);
    moe_ffn_params(c, ml.moe, shortcut, ffn_in, ffn_out, arena, execution);

    ops::residual_add(attn_out, ffn_out, stream);
    ops::rmsnorm(ffn_out, mtp.final_norm, t.rms_norm_eps, false, out_hidden, stream);
    if (logits != nullptr) { project_into(p.output_head, out_hidden, *logits, arena, stream); }
    state.mtp_position += 1;
}

void mtp_append_history(const Parameters& p, const Config& c, const Tensor& next_tokens,
                        const Tensor& prev_hiddens, WorkspaceArena& arena,
                        DeviceExecutionView execution, SequenceState& state,
                        std::int32_t start_pos) {
    if (!p.mtp.has_value() || p.mtp->layers.empty()) { return; }
    const std::int32_t tokens = next_tokens.ne[0];
    if (tokens <= 0) { return; }
    const auto& t             = c.text;
    const auto& mtp           = *p.mtp;
    const auto& ml            = mtp.layers[0];
    const auto& ix            = t.indexer;
    const cudaStream_t stream = execution.stream;
    const std::int32_t h      = static_cast<std::int32_t>(t.hidden_size);
    const std::int32_t id     = static_cast<std::int32_t>(ix.head_dim);
    const std::int32_t cap    = state.mtp.k_cache.ne[1];
    if (start_pos < 0 || start_pos + tokens > cap) {
        throw std::invalid_argument("nemochonk mtp_append_history: position outside state capacity");
    }
    if (next_tokens.dtype != DType::I32 || prev_hiddens.dtype != DType::BF16 ||
        prev_hiddens.ne[0] != h || prev_hiddens.ne[1] != tokens) {
        throw std::invalid_argument("nemochonk mtp_append_history: invalid tensor shapes or dtypes");
    }
    auto scope = arena.scope();
    Tensor emb = alloc_bf16(arena, h, tokens);
    ops::embedding(next_tokens, p.token_embedding, emb, stream);

    Tensor emb_norm = alloc_bf16(arena, h, tokens);
    Tensor hid_norm = alloc_bf16(arena, h, tokens);
    ops::rmsnorm(emb, mtp.embedding_norm, t.rms_norm_eps, false, emb_norm, stream);
    ops::rmsnorm(prev_hiddens, mtp.hidden_norm, t.rms_norm_eps, false, hid_norm, stream);

    // Pack [emb_norm[:, i]; hid_norm[:, i]] into [2H, T] for input_projection.
    Tensor cat_in = alloc_bf16(arena, 2 * h, tokens);
    const std::size_t row_bytes = static_cast<std::size_t>(h) * 2;
    const std::size_t pitch     = row_bytes * 2;
    if (cudaMemcpy2DAsync(cat_in.data, pitch, emb_norm.data, row_bytes, row_bytes,
                          static_cast<std::size_t>(tokens), cudaMemcpyDeviceToDevice, stream) != cudaSuccess ||
        cudaMemcpy2DAsync(static_cast<std::uint8_t*>(cat_in.data) + row_bytes, pitch, hid_norm.data,
                          row_bytes, row_bytes, static_cast<std::size_t>(tokens),
                          cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
        throw std::runtime_error("nemochonk mtp_append_history: concat copy failed");
    }

    Tensor x = alloc_bf16(arena, h, tokens);
    project_into(mtp.input_projection, cat_in, x, arena, stream);
    Tensor attn_in = alloc_bf16(arena, h, tokens);
    ops::rmsnorm(x, ml.attention_norm, t.rms_norm_eps, false, attn_in, stream);

    Tensor k = project(ml.attention.wk, attn_in, tokens, arena, stream);
    Tensor v = project(ml.attention.wv, attn_in, tokens, arena, stream);
    Tensor ik_raw = project(ml.indexer.wk, attn_in, tokens, arena, stream);
    Tensor ik = alloc_bf16(arena, id, tokens);
    ops::layer_norm(ik_raw, ml.indexer.k_norm, ml.indexer.k_norm_bias, ix.norm_eps, ik, stream);

    const std::size_t kv_row = static_cast<std::size_t>(state.mtp.k_cache.ne[0]) * 2;
    const std::size_t ik_row = static_cast<std::size_t>(state.mtp.ik_cache.ne[0]) * 2;
    if (cudaMemcpyAsync(static_cast<std::uint8_t*>(state.mtp.k_cache.data) +
                            static_cast<std::size_t>(start_pos) * kv_row,
                        k.data, kv_row * static_cast<std::size_t>(tokens),
                        cudaMemcpyDeviceToDevice, stream) != cudaSuccess ||
        cudaMemcpyAsync(static_cast<std::uint8_t*>(state.mtp.v_cache.data) +
                            static_cast<std::size_t>(start_pos) * kv_row,
                        v.data, kv_row * static_cast<std::size_t>(tokens),
                        cudaMemcpyDeviceToDevice, stream) != cudaSuccess ||
        cudaMemcpyAsync(static_cast<std::uint8_t*>(state.mtp.ik_cache.data) +
                            static_cast<std::size_t>(start_pos) * ik_row,
                        ik.data, ik_row * static_cast<std::size_t>(tokens),
                        cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
        throw std::runtime_error("nemochonk mtp_append_history: MTP cache copy failed");
    }
}

// Position-dependent middle of a single-token DSA layer: cache appends, indexer scores/top-k, and
// sparse MQA attention. Executed eagerly between the captured position-independent graph segments.
void dsa_decode_cache_and_attend(const Config& c, LayerDecodeState& layer_state,
                                 const DecodeGraph::DsaRecord& rec, std::int32_t position,
                                 float* d_scores, std::int32_t* d_lens, std::int32_t* d_idx,
                                 cudaStream_t stream) {
    const auto& ac = c.text.attention;
    const auto& ix = c.text.indexer;
    const std::int32_t qh = static_cast<std::int32_t>(ac.heads);
    const std::int32_t kd = static_cast<std::int32_t>(ac.head_dim);
    const std::int32_t ih = static_cast<std::int32_t>(ix.heads);
    const std::int32_t id = static_cast<std::int32_t>(ix.head_dim);
    const std::int32_t cap = layer_state.k_cache.ne[1];
    if (position + 1 > cap) { throw std::invalid_argument("nemochonk decode: DSA cache overflow"); }
    const std::size_t row = static_cast<std::size_t>(layer_state.k_cache.ne[0]) * 2;
    if (cudaMemcpyAsync(static_cast<std::uint8_t*>(layer_state.k_cache.data) +
                            static_cast<std::size_t>(position) * row,
                        rec.k.data, row, cudaMemcpyDeviceToDevice, stream) != cudaSuccess ||
        cudaMemcpyAsync(static_cast<std::uint8_t*>(layer_state.v_cache.data) +
                            static_cast<std::size_t>(position) * row,
                        rec.v.data, row, cudaMemcpyDeviceToDevice, stream) != cudaSuccess ||
        cudaMemcpyAsync(static_cast<std::uint8_t*>(layer_state.ik_cache.data) +
                            static_cast<std::size_t>(position) * layer_state.ik_cache.ne[0] * 2,
                        rec.ik.data, static_cast<std::size_t>(id) * 2, cudaMemcpyDeviceToDevice,
                        stream) != cudaSuccess) {
        throw std::runtime_error("nemochonk decode: DSA cache copy failed");
    }
    const std::int32_t n = position + 1;
    const float attn_scale = 1.0F / std::sqrt(static_cast<float>(kd));
    const float wts_scale = 1.0F / (std::sqrt(static_cast<float>(id)) * std::sqrt(static_cast<float>(ih)));
    Tensor q3(rec.q.data, DType::BF16, {kd, qh, 1});
    Tensor out3(rec.attn.data, DType::BF16, {kd, qh, 1});
    Tensor k_c = layer_state.k_cache.slice(1, 0, n);
    Tensor v_c = layer_state.v_cache.slice(1, 0, n);
    if (n <= static_cast<std::int32_t>(ix.top_k)) {
        ops::dsa_attention_maybe_sparse(q3, k_c, v_c, nullptr, position, out3, attn_scale, stream);
    } else {
        Tensor lens(d_lens, DType::I32, {1});
        ops::fill_causal_lens(lens, n, stream);
        Tensor iq3(rec.iq.data, DType::BF16, {id, ih, 1});
        Tensor ik_c = layer_state.ik_cache.slice(1, 0, n);
        Tensor scores(d_scores, DType::FP32, {n, 1});
        ops::indexer_scores(iq3, ik_c, rec.iw, scores, ih, id, wts_scale, stream);
        const std::int32_t k_eff = std::min<std::int32_t>(static_cast<std::int32_t>(ix.top_k), n);
        Tensor idx(d_idx, DType::I32, {k_eff, 1});
        ops::indexer_topk(scores, lens, nullptr, idx, k_eff, 0, stream);
        ops::dsa_attention_maybe_sparse(q3, k_c, v_c, &idx, position, out3, attn_scale, stream);
    }
}

void begin_segment(cudaStream_t stream) {
    const cudaError_t err = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("nemochonk decode graph: begin capture failed: ") +
                                 cudaGetErrorString(err));
    }
}

cudaGraphExec_t end_segment(cudaStream_t stream) {
    cudaGraph_t raw = nullptr;
    const cudaError_t end_err = cudaStreamEndCapture(stream, &raw);
    if (end_err != cudaSuccess || raw == nullptr) {
        throw std::runtime_error(std::string("nemochonk decode graph: end capture failed: ") +
                                 cudaGetErrorString(end_err));
    }
    cudaGraphExec_t exec = nullptr;
    const cudaError_t inst_err = cudaGraphInstantiate(&exec, raw, nullptr, nullptr, 0);
    (void)cudaGraphDestroy(raw);
    if (inst_err != cudaSuccess || exec == nullptr) {
        throw std::runtime_error(std::string("nemochonk decode graph: instantiate failed: ") +
                                 cudaGetErrorString(inst_err));
    }
    return exec;
}

void decode_forward(const Parameters& p, const Config& c, std::int32_t token, Tensor& hidden,
                    Tensor* logits, WorkspaceArena& arena, DeviceExecutionView execution,
                    SequenceState& state, DecodeGraph* graph) {
    const auto& t = c.text;
    const cudaStream_t stream = execution.stream;
    const std::int32_t hidden_size = static_cast<std::int32_t>(t.hidden_size);
    const std::int32_t streams_count = static_cast<std::int32_t>(t.residual.streams);
    const std::int32_t layers = static_cast<std::int32_t>(t.num_hidden_layers);
    if (state.position < 0 || state.position >= state.capacity) {
        throw std::invalid_argument("nemochonk decode: position outside the state capacity");
    }
    if (state.layers.size() != t.num_hidden_layers) {
        throw std::invalid_argument("nemochonk decode: the decode state does not match the layer plan");
    }
    if (hidden.ne[0] != hidden_size || hidden.ne[1] != 1 || hidden.dtype != DType::BF16 ||
        !hidden.is_contiguous()) {
        throw std::invalid_argument("nemochonk decode: hidden must be contiguous BF16 [H, 1]");
    }
    if (graph != nullptr) {
        void* state_key = state.layers.empty() ? nullptr
                                               : (state.layers[0].ssm.data != nullptr
                                                      ? state.layers[0].ssm.data
                                                      : state.layers[0].k_cache.data);
        void* logits_ptr = logits != nullptr ? logits->data : nullptr;
        const bool match = !graph->segments.empty() && graph->params == &p &&
                           graph->state_base == state_key && graph->hidden == hidden.data &&
                           graph->logits == logits_ptr;
        if (match) {
            // Replay captured segments around the eager position-dependent DSA steps.
            const std::int32_t host_token = token;
            if (cudaMemcpyAsync(graph->d_token, &host_token, sizeof(std::int32_t),
                                cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                throw std::runtime_error("nemochonk decode graph: token upload failed");
            }
            const std::size_t dsa_count = graph->dsa_records.size();
            for (std::size_t s = 0; s < dsa_count; ++s) {
                if (cudaGraphLaunch(graph->segments[s], stream) != cudaSuccess) {
                    throw std::runtime_error("nemochonk decode graph: segment launch failed");
                }
                const auto& rec = graph->dsa_records[s];
                dsa_decode_cache_and_attend(c, state.layers[static_cast<std::size_t>(rec.layer)],
                                            rec, state.position, graph->d_scores, graph->d_lens,
                                            graph->d_idx, stream);
            }
            if (cudaGraphLaunch(graph->segments[dsa_count], stream) != cudaSuccess) {
                throw std::runtime_error("nemochonk decode graph: final segment launch failed");
            }
            state.position += 1;
            return;
        }
        // First call (or pointer change): (re)initialize fixed scratch buffers and capture.
        for (cudaGraphExec_t exec : graph->segments) {
            if (exec != nullptr) { (void)cudaGraphExecDestroy(exec); }
        }
        graph->segments.clear();
        graph->dsa_records.clear();
        if (graph->d_token == nullptr) {
            if (cudaMalloc(&graph->d_token, sizeof(std::int32_t)) != cudaSuccess ||
                cudaMalloc(&graph->d_scores,
                           static_cast<std::size_t>(state.capacity) * sizeof(float)) != cudaSuccess ||
                cudaMalloc(&graph->d_lens, sizeof(std::int32_t)) != cudaSuccess ||
                cudaMalloc(&graph->d_idx,
                           static_cast<std::size_t>(t.indexer.top_k) * sizeof(std::int32_t)) !=
                    cudaSuccess) {
                throw std::runtime_error("nemochonk decode graph: scratch allocation failed");
            }
        }
        graph->params = &p;
        graph->state_base = state_key;
        graph->hidden = hidden.data;
        graph->logits = logits_ptr;

        const std::int32_t host_token = token;
        if (cudaMemcpyAsync(graph->d_token, &host_token, sizeof(std::int32_t),
                            cudaMemcpyHostToDevice, stream) != cudaSuccess) {
            throw std::runtime_error("nemochonk decode graph: token upload failed");
        }
        auto scope = arena.scope();
        Tensor ids(graph->d_token, DType::I32, {1});
        begin_segment(stream);
        bool capturing = true;
        try {
            Tensor emb = alloc_bf16(arena, hidden_size, 1);
            ops::embedding(ids, p.token_embedding, emb, stream);
            Tensor streams_a = alloc_bf16(arena, hidden_size, streams_count, 1);
            Tensor streams_b = alloc_bf16(arena, hidden_size, streams_count, 1);
            for (std::int32_t s = 0; s < streams_count; ++s) {
                if (cudaMemcpy2DAsync(static_cast<std::uint8_t*>(streams_a.data) +
                                          static_cast<std::size_t>(s) * hidden_size * 2,
                                      static_cast<std::size_t>(hidden_size * streams_count) * 2,
                                      emb.data, static_cast<std::size_t>(hidden_size) * 2,
                                      static_cast<std::size_t>(hidden_size) * 2, 1,
                                      cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
                    throw std::runtime_error("nemochonk decode: the stream copy failed");
                }
            }
            Tensor* in = &streams_a;
            Tensor* out = &streams_b;
            Tensor attn_in = alloc_bf16(arena, hidden_size, 1);
            Tensor mixer = alloc_bf16(arena, hidden_size, 1);
            Tensor ffn_in = alloc_bf16(arena, hidden_size, 1);
            Tensor update = alloc_bf16(arena, hidden_size, 1);
            for (std::int32_t layer = 0; layer < layers; ++layer) {
                auto lscope = arena.scope();
                const auto& lp = p.layers[static_cast<std::size_t>(layer)];
                auto* layer_state = &state.layers[static_cast<std::size_t>(layer)];
                ops::wide_residual_read(*in, lp.attention_connection.read, lp.attention_norm,
                                        t.rms_norm_eps, streams_count, attn_in, stream);
                Tensor shortcut;
                if (lp.is_moe) {
                    shortcut = alloc_bf16(arena, hidden_size, 1);
                    ops::wide_residual_read(*in, lp.moe.shortcut_reader, lp.moe.shortcut_norm,
                                            t.rms_norm_eps, streams_count, shortcut, stream);
                }
                if (lp.is_gdp) {
                    gdp_attention(c, lp.gdp, attn_in, mixer, arena, execution, layer_state);
                } else {
                    const auto& ac = t.attention;
                    const auto& ix = t.indexer;
                    const std::int32_t qh = static_cast<std::int32_t>(ac.heads);
                    const std::int32_t kd = static_cast<std::int32_t>(ac.head_dim);
                    const std::int32_t id = static_cast<std::int32_t>(ix.head_dim);
                    Tensor q = project(lp.dsa.wq, attn_in, 1, arena, stream);
                    Tensor k = project(lp.dsa.wk, attn_in, 1, arena, stream);
                    Tensor v = project(lp.dsa.wv, attn_in, 1, arena, stream);
                    Tensor qn = alloc_bf16(arena, hidden_size, 1);
                    ops::layer_norm(attn_in, lp.indexer.q_input_norm, lp.indexer.q_input_norm_bias,
                                    ix.norm_eps, qn, stream);
                    Tensor iq = project(lp.indexer.wq_b, qn, 1, arena, stream);
                    Tensor ik_raw = project(lp.indexer.wk, attn_in, 1, arena, stream);
                    Tensor iw = project(lp.indexer.weights_proj, attn_in, 1, arena, stream);
                    Tensor ik = alloc_bf16(arena, id, 1);
                    ops::layer_norm(ik_raw, lp.indexer.k_norm, lp.indexer.k_norm_bias, ix.norm_eps,
                                    ik, stream);
                    Tensor attn = alloc_bf16(arena, qh * kd, 1);
                    graph->segments.push_back(end_segment(stream));
                    capturing = false;
                    DecodeGraph::DsaRecord rec{layer, q, k, v, iq, ik, iw, attn};
                    graph->dsa_records.push_back(rec);
                    begin_segment(stream);
                    capturing = true;
                    project_into(lp.dsa.wo, attn, mixer, arena, stream);
                }
                ops::wide_residual_write(*in, mixer, lp.attention_connection.write,
                                         lp.attention_connection.retention, t.residual.max_forget,
                                         streams_count, *out, stream);
                std::swap(in, out);
                if (lp.has_ffn) {
                    ops::wide_residual_read(*in, lp.ffn_connection.read, lp.ffn_norm, t.rms_norm_eps,
                                            streams_count, ffn_in, stream);
                    if (lp.is_moe) {
                        moe_ffn(c, lp, shortcut, ffn_in, update, arena, execution);
                    } else {
                        dense_ffn(c, lp, ffn_in, update, arena, stream);
                    }
                    ops::wide_residual_write(*in, update, lp.ffn_connection.write,
                                             lp.ffn_connection.retention, t.residual.max_forget,
                                             streams_count, *out, stream);
                    std::swap(in, out);
                }
            }
            ops::wide_residual_read(*in, p.wide_residual_readout, p.final_norm, t.rms_norm_eps,
                                    streams_count, hidden, stream);
            if (logits != nullptr) { project_into(p.output_head, hidden, *logits, arena, stream); }
            graph->segments.push_back(end_segment(stream));
            capturing = false;
        } catch (...) {
            if (capturing) {
                cudaGraph_t discarded = nullptr;
                (void)cudaStreamEndCapture(stream, &discarded);
                if (discarded != nullptr) { (void)cudaGraphDestroy(discarded); }
            }
            for (cudaGraphExec_t exec : graph->segments) {
                if (exec != nullptr) { (void)cudaGraphExecDestroy(exec); }
            }
            graph->segments.clear();
            graph->dsa_records.clear();
            throw;
        }
        // Capture does not execute kernels, so replay once now to compute this token.
        const std::size_t dsa_count = graph->dsa_records.size();
        for (std::size_t s = 0; s < dsa_count; ++s) {
            if (cudaGraphLaunch(graph->segments[s], stream) != cudaSuccess) {
                throw std::runtime_error("nemochonk decode graph: initial segment launch failed");
            }
            const auto& rec = graph->dsa_records[s];
            dsa_decode_cache_and_attend(c, state.layers[static_cast<std::size_t>(rec.layer)], rec,
                                        state.position, graph->d_scores, graph->d_lens,
                                        graph->d_idx, stream);
        }
        if (cudaGraphLaunch(graph->segments[dsa_count], stream) != cudaSuccess) {
            throw std::runtime_error("nemochonk decode graph: initial final segment launch failed");
        }
        state.position += 1;
        return;
    }
    auto scope = arena.scope();
    std::int32_t host_token = token;
    Tensor ids = arena.alloc(DType::I32, {1});
    if (cudaMemcpyAsync(ids.data, &host_token, 4, cudaMemcpyHostToDevice, stream) != cudaSuccess) {
        throw std::runtime_error("nemochonk decode: the token upload failed");
    }
    Tensor emb = alloc_bf16(arena, hidden_size, 1);
    ops::embedding(ids, p.token_embedding, emb, stream);
    Tensor streams_a = alloc_bf16(arena, hidden_size, streams_count, 1);
    Tensor streams_b = alloc_bf16(arena, hidden_size, streams_count, 1);
    for (std::int32_t s = 0; s < streams_count; ++s) {
        if (cudaMemcpy2DAsync(static_cast<std::uint8_t*>(streams_a.data) +
                                  static_cast<std::size_t>(s) * hidden_size * 2,
                              static_cast<std::size_t>(hidden_size * streams_count) * 2, emb.data,
                              static_cast<std::size_t>(hidden_size) * 2, static_cast<std::size_t>(hidden_size) * 2,
                              1, cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
            throw std::runtime_error("nemochonk decode: the stream copy failed");
        }
    }
    Tensor* in = &streams_a;
    Tensor* out = &streams_b;
    Tensor attn_in = alloc_bf16(arena, hidden_size, 1);
    Tensor mixer = alloc_bf16(arena, hidden_size, 1);
    Tensor ffn_in = alloc_bf16(arena, hidden_size, 1);
    Tensor update = alloc_bf16(arena, hidden_size, 1);
    for (std::int32_t layer = 0; layer < layers; ++layer) {
        auto lscope = arena.scope();
        const auto& lp = p.layers[static_cast<std::size_t>(layer)];
        auto* layer_state = &state.layers[static_cast<std::size_t>(layer)];
        ops::wide_residual_read(*in, lp.attention_connection.read, lp.attention_norm, t.rms_norm_eps,
                                streams_count, attn_in, stream);
        Tensor shortcut;
        if (lp.is_moe) {
            shortcut = alloc_bf16(arena, hidden_size, 1);
            ops::wide_residual_read(*in, lp.moe.shortcut_reader, lp.moe.shortcut_norm, t.rms_norm_eps,
                                    streams_count, shortcut, stream);
        }
        if (lp.is_gdp) {
            gdp_attention(c, lp.gdp, attn_in, mixer, arena, execution, layer_state);
        } else {
            dsa_attention(c, lp, attn_in, mixer, arena, execution, layer_state, state.position);
        }
        if (lp.has_ffn) {
            ops::wide_residual_write_read(*in, mixer, lp.attention_connection.write,
                                          lp.attention_connection.retention, t.residual.max_forget,
                                          lp.ffn_connection.read, lp.ffn_norm, t.rms_norm_eps,
                                          streams_count, *out, ffn_in, stream);
            std::swap(in, out);
            if (lp.is_moe) {
                moe_ffn(c, lp, shortcut, ffn_in, update, arena, execution);
            } else {
                dense_ffn(c, lp, ffn_in, update, arena, stream);
            }
            ops::wide_residual_write(*in, update, lp.ffn_connection.write, lp.ffn_connection.retention,
                                     t.residual.max_forget, streams_count, *out, stream);
            std::swap(in, out);
        } else {
            ops::wide_residual_write(*in, mixer, lp.attention_connection.write, lp.attention_connection.retention,
                                     t.residual.max_forget, streams_count, *out, stream);
            std::swap(in, out);
        }
    }
    ops::wide_residual_read(*in, p.wide_residual_readout, p.final_norm, t.rms_norm_eps, streams_count,
                            hidden, stream);
    if (logits != nullptr) { project_into(p.output_head, hidden, *logits, arena, stream); }
    state.position += 1;
}

} // namespace infernix::models::nemochonk::execution
