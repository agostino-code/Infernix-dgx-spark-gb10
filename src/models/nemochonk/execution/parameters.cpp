// infernix::models::nemochonk - native execution parameters of a loaded model.

#include "models/nemochonk/execution/parameters.h"

#include <stdexcept>
#include <string>

namespace infernix::models::nemochonk::execution {
namespace {

Tensor tensor(const Model& model, WeightId id, std::initializer_list<std::int32_t> shape) {
    return weight_tensor(model.weight(id).view, shape);
}

LinearParameters linear(const Model& model, WeightId id) {
    const auto& view = model.weight(id).view;
    if (view.shape.size() != 2) {
        throw std::invalid_argument(model.weight(id).name + ": a projection parameter must be a matrix");
    }
    LinearParameters out;
    try {
        out.weight = device_native_weight(view);
    } catch (const std::exception& error) {
        throw std::runtime_error(model.weight(id).name + ": " + error.what());
    }
    out.policy = ops::LinearPolicy::A16Only;
    return out;
}

Weight weight(const Model& model, WeightId id) {
    try {
        return device_native_weight(model.weight(id).view);
    } catch (const std::exception& error) {
        throw std::runtime_error(model.weight(id).name + ": " + error.what());
    }
}

ConnectionParameters connection(const Model& model, const ConnectionWeights& w, std::uint32_t streams) {
    ConnectionParameters out;
    out.read = tensor(model, w.read, {static_cast<std::int32_t>(streams)});
    out.write = tensor(model, w.write, {static_cast<std::int32_t>(streams)});
    out.retention = tensor(model, w.retention, {static_cast<std::int32_t>(streams)});
    return out;
}

IndexerParameters indexer(const Model& model, const Config& c, const IndexerWeights& w) {
    const auto& t = c.text;
    const auto& ix = t.indexer;
    IndexerParameters out;
    out.q_input_norm = tensor(model, w.q_input_norm, {static_cast<std::int32_t>(t.hidden_size)});
    out.q_input_norm_bias = tensor(model, w.q_input_norm_bias, {static_cast<std::int32_t>(t.hidden_size)});
    out.wq_b = linear(model, w.wq_b);
    out.wk = linear(model, w.wk);
    out.weights_proj = linear(model, w.weights_proj);
    out.k_norm = tensor(model, w.k_norm, {static_cast<std::int32_t>(ix.head_dim)});
    out.k_norm_bias = tensor(model, w.k_norm_bias, {static_cast<std::int32_t>(ix.head_dim)});
    return out;
}

GdpParameters gdp(const Model& model, const Config& c, const GdpWeights& w) {
    const auto& g = c.text.gdp;
    GdpParameters out;
    out.wq = linear(model, w.wq);
    out.wk = linear(model, w.wk);
    out.wv = linear(model, w.wv);
    out.wo = linear(model, w.wo);
    out.wo_gate = linear(model, w.wo_gate);
    out.w_beta = linear(model, w.w_beta);
    out.w_decay = linear(model, w.w_decay);
    out.a_log = tensor(model, w.a_log, {static_cast<std::int32_t>(g.value_heads)});
    out.dt_bias = tensor(model, w.dt_bias, {static_cast<std::int32_t>(g.value_heads)});
    out.q_conv1d = tensor(model, w.q_conv1d,
                          {static_cast<std::int32_t>(g.key_width()), static_cast<std::int32_t>(g.conv_kernel)});
    out.k_conv1d = tensor(model, w.k_conv1d,
                          {static_cast<std::int32_t>(g.k_width()), static_cast<std::int32_t>(g.conv_kernel)});
    out.v_conv1d = tensor(model, w.v_conv1d,
                          {static_cast<std::int32_t>(g.v_width()), static_cast<std::int32_t>(g.conv_kernel)});
    out.o_norm = tensor(model, w.o_norm, {static_cast<std::int32_t>(g.value_width())});
    return out;
}

MoeParameters moe(const Model& model, const Config& c, const MoeWeights& w, bool wide_reader) {
    const auto& t = c.text;
    const auto h = static_cast<std::int32_t>(t.hidden_size);
    const auto latent = static_cast<std::int32_t>(t.moe.latent);
    MoeParameters out;
    // gate: BF16 [experts, hidden] row-major = feature-major [hidden, experts].
    out.gate = tensor(model, w.gate, {h, static_cast<std::int32_t>(t.moe.experts)});
    out.router_biases = tensor(model, w.router_biases, {static_cast<std::int32_t>(t.moe.experts)});
    out.routed_up_proj = linear(model, w.routed_up_proj);
    out.routed_down_proj = linear(model, w.routed_down_proj);
    out.routed_norm = tensor(model, w.routed_norm, {latent});
    out.shared_w1 = linear(model, w.shared_w1);
    out.shared_w2 = linear(model, w.shared_w2);
    out.shortcut_norm = tensor(model, w.shortcut_norm, {h});
    if (wide_reader) {
        out.shortcut_reader = tensor(model, w.shortcut_reader, {static_cast<std::int32_t>(t.residual.streams)});
    }
    out.experts.resize(t.moe.experts);
    for (std::uint32_t e = 0; e < t.moe.experts; ++e) {
        out.experts[e].w1 = weight(model, w.experts[e].w1);
        out.experts[e].w2 = weight(model, w.experts[e].w2);
    }
    return out;
}

LayerParameters layer(const Model& model, const Config& c, std::uint32_t index, const BlockWeights& w) {
    const auto& t = c.text;
    LayerParameters out;
    out.is_gdp = w.is_gdp;
    out.attention_norm = tensor(model, w.attention_norm, {static_cast<std::int32_t>(t.hidden_size)});
    out.attention_connection = connection(model, w.attention_connection, t.residual.streams);
    if (w.has_ffn) {
        out.ffn_norm = tensor(model, w.ffn_norm, {static_cast<std::int32_t>(t.hidden_size)});
        out.ffn_connection = connection(model, w.ffn_connection, t.residual.streams);
    }
    if (w.is_gdp) {
        out.gdp = gdp(model, c, w.gdp);
    } else {
        out.dsa.wq = linear(model, w.dsa.wq);
        out.dsa.wk = linear(model, w.dsa.wk);
        out.dsa.wv = linear(model, w.dsa.wv);
        out.dsa.wo = linear(model, w.dsa.wo);
        out.has_indexer = w.has_indexer;
        if (w.has_indexer) { out.indexer = indexer(model, c, w.indexer); }
    }
    out.has_ffn = w.has_ffn;
    out.is_moe = w.is_moe;
    if (w.has_ffn && !w.is_moe) {
        out.dense_w1 = linear(model, w.dense.w1);
        out.dense_w2 = linear(model, w.dense.w2);
    } else if (w.is_moe) {
        out.moe = moe(model, c, w.moe, true);
    }
    return out;
}

} // namespace

Parameters::Parameters(const Model& model) : config_(&model.config()) {
    const auto& c = model.config();
    const auto& t = c.text;
    const auto& w = model.weights();
    token_embedding = weight(model, w.token_embedding);
    output_head = linear(model, w.output_head);
    final_norm = tensor(model, w.final_norm, {static_cast<std::int32_t>(t.hidden_size)});
    wide_residual_readout =
        tensor(model, w.wide_residual_readout, {static_cast<std::int32_t>(t.residual.streams)});
    layers.resize(t.num_hidden_layers);
    for (std::uint32_t i = 0; i < t.num_hidden_layers; ++i) {
        layers[i] = layer(model, c, i, w.layers[i]);
    }
    if (w.mtp) {
        MtpParameters mtp;
        mtp.layers.resize(w.mtp->layers.size());
        for (std::size_t i = 0; i < w.mtp->layers.size(); ++i) {
            const auto& mw = w.mtp->layers[i];
            auto& out = mtp.layers[i];
            out.attention_norm = tensor(model, mw.attention_norm, {static_cast<std::int32_t>(t.hidden_size)});
            out.ffn_norm = tensor(model, mw.ffn_norm, {static_cast<std::int32_t>(t.hidden_size)});
            out.has_indexer = mw.has_indexer;
            out.attention.wq = linear(model, mw.attention.wq);
            out.attention.wk = linear(model, mw.attention.wk);
            out.attention.wv = linear(model, mw.attention.wv);
            out.attention.wo = linear(model, mw.attention.wo);
            if (mw.has_indexer) { out.indexer = indexer(model, c, mw.indexer); }
            if (mw.moe.experts.size() != 0) { out.moe = moe(model, c, mw.moe, false); }
        }
        mtp.input_projection = linear(model, w.mtp->input_projection);
        mtp.embedding_norm = tensor(model, w.mtp->embedding_norm, {static_cast<std::int32_t>(t.hidden_size)});
        mtp.hidden_norm = tensor(model, w.mtp->hidden_norm, {static_cast<std::int32_t>(t.hidden_size)});
        mtp.final_norm = tensor(model, w.mtp->final_norm, {static_cast<std::int32_t>(t.hidden_size)});
        this->mtp = std::move(mtp);
    }
    if (w.vision && c.vision) {
        // The vision tower's parameters are bound but not yet composed (the 4-D patch conv is not
        // a 2-D native Weight); the trunk's execution does not read them.
        if (false) {
        const auto& v = *c.vision;
        const auto vh = static_cast<std::int32_t>(v.hidden_size);
        VisionParameters vision;
        vision.ln_pre = tensor(model, w.vision->ln_pre, {vh});
        vision.patch_conv = weight(model, w.vision->patch_conv);
        vision.layers.resize(v.num_hidden_layers);
        for (std::uint32_t i = 0; i < v.num_hidden_layers; ++i) {
            const auto& lw = w.vision->layers[i];
            auto& out = vision.layers[i];
            out.attention_wq = linear(model, lw.attention_wq);
            out.attention_wk = linear(model, lw.attention_wk);
            out.attention_wv = linear(model, lw.attention_wv);
            out.attention_wo = linear(model, lw.attention_wo);
            out.attention_norm = tensor(model, lw.attention_norm, {vh});
            out.ffn_norm = tensor(model, lw.ffn_norm, {vh});
            out.feed_forward_w1 = linear(model, lw.feed_forward_w1);
            out.feed_forward_w2 = linear(model, lw.feed_forward_w2);
            out.feed_forward_w3 = linear(model, lw.feed_forward_w3);
        }
        vision.patch_merger = linear(model, w.vision->patch_merger);
        vision.pre_mm_projector_norm = tensor(model, w.vision->pre_mm_projector_norm, {vh});
        vision.adapter_in = linear(model, w.vision->adapter_in);
        vision.adapter_out = linear(model, w.vision->adapter_out);
        this->vision = std::move(vision);
        }
    }
}

} // namespace infernix::models::nemochonk::execution
