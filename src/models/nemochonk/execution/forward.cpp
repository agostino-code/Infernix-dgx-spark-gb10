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
#include "infernix/ops/gated_delta_net.h"
#include "infernix/ops/gated_rmsnorm_groups.h"
#include "infernix/ops/gdp_prepare.h"
#include "infernix/ops/indexer_scores.h"
#include "infernix/ops/indexer_topk.h"
#include "infernix/ops/layer_norm.h"
#include "infernix/ops/linear.h"
#include "infernix/ops/mxfp4_dequant.h"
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

Weight bf16_weight(const Tensor& t, std::int32_t n, std::int32_t k) {
    Weight w;
    w.qtype = QType::BF16;
    w.layout = QuantLayout::Contiguous;
    w.payload = w.qdata = t.data;
    w.payload_bytes = t.bytes();
    w.ndim = 2;
    w.n = w.shape[0] = w.padded_shape[0] = n;
    w.k = w.shape[1] = w.padded_shape[1] = k;
    return w;
}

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
void gdp_attention(const Config& c, const GdpParameters& g, const Tensor& x, Tensor& mixer,
                   WorkspaceArena& arena, DeviceExecutionView execution, LayerDecodeState* state) {
    const cudaStream_t stream = execution.stream;
    const auto& gc = c.text.gdp;
    const std::int32_t tokens = x.ne[1];
    const std::int32_t heads = static_cast<std::int32_t>(gc.key_heads);
    const std::int32_t kd = static_cast<std::int32_t>(gc.key_head_dim);
    const std::int32_t vh = static_cast<std::int32_t>(gc.value_heads);
    const std::int32_t vd = static_cast<std::int32_t>(gc.value_head_dim);
    const std::int32_t h = static_cast<std::int32_t>(gc.householder);
    auto scope = arena.scope();

    Tensor q = project(g.wq, x, tokens, arena, stream);
    Tensor k = project(g.wk, x, tokens, arena, stream);
    Tensor v = project(g.wv, x, tokens, arena, stream);
    Tensor gate = project(g.wo_gate, x, tokens, arena, stream);
    Tensor a = project(g.w_decay, x, tokens, arena, stream);
    Tensor beta_logits = project(g.w_beta, x, tokens, arena, stream);

    Tensor q_state = state != nullptr && state->q_conv.data != nullptr ? state->q_conv
                                                                        : alloc_bf16(arena, heads * kd, 3);
    Tensor k_state = state != nullptr && state->k_conv.data != nullptr ? state->k_conv
                                                                        : alloc_bf16(arena, heads * h * kd, 3);
    Tensor v_state = state != nullptr && state->v_conv.data != nullptr ? state->v_conv
                                                                        : alloc_bf16(arena, vh * h * vd, 3);
    if (state == nullptr || state->q_conv.data == nullptr) {
        zero(arena, q_state, stream);
        zero(arena, k_state, stream);
        zero(arena, v_state, stream);
    }
    Tensor qc = alloc_bf16(arena, heads * kd, tokens);
    Tensor kc = alloc_bf16(arena, heads * h * kd, tokens);
    Tensor vc = alloc_bf16(arena, vh * h * vd, tokens);
    ops::causal_conv1d_silu(q, g.q_conv1d, q_state, qc, stream);
    ops::causal_conv1d_silu(k, g.k_conv1d, k_state, kc, stream);
    ops::causal_conv1d_silu(v, g.v_conv1d, v_state, vc, stream);

    Tensor q_out = alloc_bf16(arena, kd, heads, h * tokens);
    Tensor k_out = alloc_bf16(arena, kd, heads, h * tokens);
    Tensor v_out = alloc_bf16(arena, 128, vh, h * tokens);
    Tensor g_out = arena.alloc(DType::FP32, {vh, h * tokens});
    Tensor beta_out = arena.alloc(DType::FP32, {vh, h * tokens});
    ops::GdpPrepareConfig cfg;
    cfg.key_heads = heads;
    cfg.key_dim = kd;
    cfg.value_heads = vh;
    cfg.value_dim = vd;
    cfg.householder = h;
    cfg.state_dim = 128;
    cfg.decay_lower_bound = gc.decay_lower_bound;
    cfg.has_decay_lower_bound = gc.decay_lower_bound_set;
    ops::gdp_prepare(cfg, qc, kc, vc, a, beta_logits, g.a_log, g.dt_bias, q_out, k_out, v_out, g_out,
                     beta_out, stream);

    Tensor ssm = state != nullptr && state->ssm.data != nullptr ? state->ssm
                                                                 : arena.alloc(DType::FP32, {128, 128, vh});
    if (state == nullptr || state->ssm.data == nullptr) { zero(arena, ssm, stream); }
    Tensor rec = alloc_bf16(arena, 128, vh, h * tokens);
    const float scale = 1.0F / std::sqrt(static_cast<float>(kd));
    ops::gated_delta_net(q_out, k_out, v_out, g_out, beta_out, scale, true, arena, ssm, rec, execution);

    Tensor compact = alloc_bf16(arena, vd, vh, tokens);
    ops::gdp_compact(rec, compact, vd, h, stream);
    Tensor flat = compact.view({vd * vh, tokens});
    Tensor y = alloc_bf16(arena, vd * vh, tokens);
    ops::gated_rmsnorm_groups(flat, g.o_norm, gate, c.text.rms_norm_eps, vd, y, stream);
    project_into(g.wo, y, mixer, arena, stream);
}

// DSA sparse MQA attention with its own indexer (reference `sparse_mqa.py` + `indexer.py`).
void dsa_attention(const Config& c, const LayerParameters& lp, const Tensor& x, Tensor& mixer,
                   WorkspaceArena& arena, DeviceExecutionView execution, LayerDecodeState* state,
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

    Tensor q = project(lp.dsa.wq, x, tokens, arena, stream);
    Tensor k = project(lp.dsa.wk, x, tokens, arena, stream);
    Tensor v = project(lp.dsa.wv, x, tokens, arena, stream);

    // Indexer: LayerNorm(hidden) -> wq_b; k = LayerNorm(wk(x)); weights = weights_proj(x).
    Tensor qn = alloc_bf16(arena, hidden, tokens);
    ops::layer_norm(x, lp.indexer.q_input_norm, lp.indexer.q_input_norm_bias, ix.norm_eps, qn, stream);
    Tensor iq = project(lp.indexer.wq_b, qn, tokens, arena, stream);
    Tensor ik_raw = project(lp.indexer.wk, x, tokens, arena, stream);
    Tensor iw = project(lp.indexer.weights_proj, x, tokens, arena, stream);
    Tensor ik = alloc_bf16(arena, id, tokens);
    ops::layer_norm(ik_raw, lp.indexer.k_norm, lp.indexer.k_norm_bias, ix.norm_eps, ik, stream);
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
    const std::int32_t chunk = 256;
    for (std::int32_t begin = 0; begin < tokens; begin += chunk) {
        const std::int32_t len = std::min(chunk, tokens - begin);
        const std::int32_t n = position + begin + len; // keys 0..n-1 (causal)
        auto cscope = arena.scope();
        Tensor iq_c = iq.slice(1, begin, len);
        Tensor iq3 = iq_c.view({id, ih, len});
        Tensor iw_c = iw.slice(1, begin, len);
        Tensor ik_c = state != nullptr && state->ik_cache.data != nullptr ? state->ik_cache.slice(1, 0, n)
                                                                         : ik.slice(1, 0, n);
        Tensor scores = arena.alloc(DType::FP32, {n, len});
        ops::indexer_scores(iq3, ik_c, iw_c, scores, ih, id, wts_scale, stream);
        Tensor lens = arena.alloc(DType::I32, {len});
        std::vector<std::int32_t> host(static_cast<std::size_t>(len));
        for (std::int32_t i = 0; i < len; ++i) host[static_cast<std::size_t>(i)] = position + begin + i + 1;
        if (cudaMemcpyAsync(lens.data, host.data(), host.size() * 4, cudaMemcpyHostToDevice, stream) !=
            cudaSuccess) {
            throw std::runtime_error("nemochonk forward: lens upload failed");
        }
        const std::int32_t k_eff = std::min<std::int32_t>(static_cast<std::int32_t>(ix.top_k), n);
        Tensor idx = arena.alloc(DType::I32, {k_eff, len});
        ops::indexer_topk(scores, lens, nullptr, idx, k_eff, 0, stream);
        Tensor q_c = q.slice(1, begin, len);
        Tensor q3 = q_c.view({kd, qh, len});
        Tensor out_c = attn.slice(1, begin, len);
        Tensor out3 = out_c.view({kd, qh, len});
        Tensor k_c = state != nullptr && state->k_cache.data != nullptr ? state->k_cache.slice(1, 0, n)
                                                                         : k.slice(1, 0, n);
        Tensor v_c = state != nullptr && state->v_cache.data != nullptr ? state->v_cache.slice(1, 0, n)
                                                                         : v.slice(1, 0, n);
        ops::dsa_attention(q3, k_c, v_c, idx, out3, attn_scale, stream);
    }
    project_into(lp.dsa.wo, attn, mixer, arena, stream);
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
void moe_ffn(const Config& c, const LayerParameters& lp, const Tensor& shortcut, const Tensor& ffn_in,
             Tensor& update, WorkspaceArena& arena, DeviceExecutionView execution) {
    const cudaStream_t stream = execution.stream;
    const auto& t = c.text;
    const auto& m = lp.moe;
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

    // Host-side grouping of the selected experts (the reference's fused kernel groups by expert).
    const std::size_t total = static_cast<std::size_t>(top_k) * tokens;
    std::vector<std::int32_t> h_idx(total);
    std::vector<float> h_wt(total);
    if (cudaMemcpyAsync(h_idx.data(), idx.data, total * 4, cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
        cudaMemcpyAsync(h_wt.data(), wt.data, total * 4, cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
        cudaStreamSynchronize(stream) != cudaSuccess) {
        throw std::runtime_error("nemochonk forward: the router copy failed");
    }
    std::vector<std::vector<std::int32_t>> exp_ids(static_cast<std::size_t>(experts));
    std::vector<std::vector<float>> exp_wt(static_cast<std::size_t>(experts));
    for (std::int32_t pos = 0; pos < static_cast<std::int32_t>(total); ++pos) {
        const std::int32_t tcol = pos / top_k;
        const std::int32_t e = h_idx[static_cast<std::size_t>(pos)];
        if (e < 0 || e >= experts) {
            throw std::runtime_error("nemochonk forward: invalid router expert " + std::to_string(e) +
                                     " at position " + std::to_string(pos) + " (token " +
                                     std::to_string(tcol) + ", j " + std::to_string(pos % top_k) + ")");
        }
        exp_ids[static_cast<std::size_t>(e)].push_back(tcol);
        exp_wt[static_cast<std::size_t>(e)].push_back(h_wt[static_cast<std::size_t>(pos)]);
    }

    Tensor acc = arena.alloc(DType::FP32, {latent, tokens});
    zero(arena, acc, stream);
    for (std::int32_t e = 0; e < experts; ++e) {
        const auto& ids = exp_ids[static_cast<std::size_t>(e)];
        if (ids.empty()) continue;
        const auto& weights = exp_wt[static_cast<std::size_t>(e)];
        const std::int32_t n = static_cast<std::int32_t>(ids.size());
        auto escope = arena.scope();
        Tensor ids_e = arena.alloc(DType::I32, {n});
        Tensor wt_e = arena.alloc(DType::FP32, {n});
        if (cudaMemcpyAsync(ids_e.data, ids.data(), static_cast<std::size_t>(n) * 4, cudaMemcpyHostToDevice, stream) !=
                cudaSuccess ||
            cudaMemcpyAsync(wt_e.data, weights.data(), static_cast<std::size_t>(n) * 4, cudaMemcpyHostToDevice,
                            stream) != cudaSuccess) {
            throw std::runtime_error("nemochonk forward: expert index upload failed");
        }
        Tensor x_e = alloc_bf16(arena, latent, n);
        ops::column_gather(routed_in, ids_e, x_e, stream);
        Tensor w1 = alloc_bf16(arena, latent, inter); // ne {K=latent, N=inter}: row-major [N, K]
        ops::mxfp4_dequant(m.experts[static_cast<std::size_t>(e)].w1, w1, stream);
        Weight w1w = bf16_weight(w1, inter, latent);
        Tensor h = alloc_bf16(arena, inter, n);
        ops::linear(x_e, w1w, h, ops::LinearPolicy::A16Only, arena, stream);
        Tensor act = alloc_bf16(arena, inter, n);
        ops::clamped_relu2(h, act, clamp, stream);
        Tensor w2 = alloc_bf16(arena, inter, latent); // ne {K=inter, N=latent}
        ops::mxfp4_dequant(m.experts[static_cast<std::size_t>(e)].w2, w2, stream);
        Weight w2w = bf16_weight(w2, latent, inter);
        Tensor y = alloc_bf16(arena, latent, n);
        ops::linear(act, w2w, y, ops::LinearPolicy::A16Only, arena, stream);
        ops::column_accumulate(y, ids_e, wt_e, acc, stream);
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

} // namespace

void prefill_forward(const Parameters& p, const Config& c, const Tensor& ids, Tensor& hidden,
                     Tensor* logits, WorkspaceArena& arena, DeviceExecutionView execution,
                     SequenceState* state) {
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
            gdp_attention(c, lp.gdp, attn_in, mixer, arena, execution, layer_state);
        } else {
            dsa_attention(c, lp, attn_in, mixer, arena, execution, layer_state, 0);
        }
        ops::wide_residual_write(*in, mixer, lp.attention_connection.write, lp.attention_connection.retention,
                                 t.residual.max_forget, streams_count, *out, stream);
        std::swap(in, out);
        if (lp.has_ffn) {
            ops::wide_residual_read(*in, lp.ffn_connection.read, lp.ffn_norm, t.rms_norm_eps, streams_count,
                                    ffn_in, stream);
            if (lp.is_moe) {
                moe_ffn(c, lp, shortcut, ffn_in, update, arena, execution);
            } else {
                dense_ffn(c, lp, ffn_in, update, arena, stream);
            }
            ops::wide_residual_write(*in, update, lp.ffn_connection.write, lp.ffn_connection.retention,
                                     t.residual.max_forget, streams_count, *out, stream);
            std::swap(in, out);
        }
    }

    ops::wide_residual_read(*in, p.wide_residual_readout, p.final_norm, t.rms_norm_eps, streams_count,
                            hidden, stream);
    if (logits != nullptr) {
        project_into(p.output_head, hidden, *logits, arena, stream);
    }
    if (state != nullptr) { state->position = tokens; }
}

void decode_forward(const Parameters& p, const Config& c, std::int32_t token, Tensor& hidden,
                    Tensor* logits, WorkspaceArena& arena, DeviceExecutionView execution,
                    SequenceState& state) {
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
        ops::wide_residual_write(*in, mixer, lp.attention_connection.write, lp.attention_connection.retention,
                                 t.residual.max_forget, streams_count, *out, stream);
        std::swap(in, out);
        if (lp.has_ffn) {
            ops::wide_residual_read(*in, lp.ffn_connection.read, lp.ffn_norm, t.rms_norm_eps, streams_count,
                                    ffn_in, stream);
            if (lp.is_moe) {
                moe_ffn(c, lp, shortcut, ffn_in, update, arena, execution);
            } else {
                dense_ffn(c, lp, ffn_in, update, arena, stream);
            }
            ops::wide_residual_write(*in, update, lp.ffn_connection.write, lp.ffn_connection.retention,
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
