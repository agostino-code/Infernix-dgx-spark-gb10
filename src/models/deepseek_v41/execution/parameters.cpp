// infernix::models::deepseek_v41 - native execution parameters of a loaded model: the ggml Q4_K
// skeleton becomes ops::GgmlSegment rows (or ops::Weight), the BF16/FP32/INT32/INT64 parameters
// become Tensors, and the VQ expert blobs become VQ_DS41/VqBlob Weight records.

#include "models/deepseek_v41/execution/parameters.h"

#include <stdexcept>
#include <string>

namespace infernix::models::deepseek_v41::execution {
namespace {

// A direct (BF16/FP32/INT32/INT64) parameter as a Tensor of the given engine shape (ne order).
Tensor tensor(const Model& model, WeightId id, std::initializer_list<std::int32_t> shape) {
    return weight_tensor(model.weight(id).view, shape);
}

// A projection: the ggml skeleton's stored rows as GgmlSegments (one per contiguous region), or
// the native Weight of a BF16/other direct matrix.
LinearParameters linear(const Model& model, WeightId id) {
    const auto& view = model.weight(id).view;
    if (view.shape.size() != 2) {
        throw std::invalid_argument(model.weight(id).name + ": a projection parameter must be a matrix");
    }
    const auto& parts = view.parts;
    bool ggml = !parts.empty();
    for (const auto& part : parts) {
        ggml = ggml && is_ggml_matrix_layout(part.parent->geometry.layout);
    }
    bool any_ggml = false;
    for (const auto& part : parts) any_ggml = any_ggml || is_ggml_matrix_layout(part.parent->geometry.layout);
    if (any_ggml && !ggml) {
        throw std::invalid_argument(model.weight(id).name + ": a projection mixes GGUF blocks with native formats");
    }
    LinearParameters out;
    if (!ggml) {
        out.weight = device_native_weight(view);
        out.policy = ops::LinearPolicy::A16Only;
        return out;
    }
    const std::uint64_t k = static_cast<std::uint64_t>(view.shape[1]);
    std::int32_t row = 0;
    for (const auto& part : parts) {
        const auto& parent = *part.parent;
        const auto& g = parent.geometry;
        if (g.shape.size() != 2 || static_cast<std::uint64_t>(g.shape[1]) != k || part.begin % k ||
            part.end % k) {
            throw std::invalid_argument(model.weight(id).name + ": a GGUF projection region must be whole rows");
        }
        const std::byte* base = parent.device != nullptr ? parent.device : parent.data;
        if (base == nullptr) {
            throw std::invalid_argument(model.weight(id).name + ": a GGUF projection needs device-visible weights");
        }
        const bool tiles = g.layout == QuantLayout::GgmlTiles16;
        if (tiles && (part.begin / k % 16 != 0 || (part.end != static_cast<std::uint64_t>(g.shape[0]) * k &&
                                                   part.end / k % 16 != 0))) {
            throw std::invalid_argument(model.weight(id).name + ": a Tiles16 projection region must be whole tiles");
        }
        ops::GgmlSegment segment;
        segment.format = g.format;
        segment.data = reinterpret_cast<const std::uint8_t*>(base + part.begin / k * g.code_bytes_per_row);
        segment.rows = static_cast<std::int32_t>((part.end - part.begin) / k);
        segment.out_offset = row;
        segment.layout = tiles ? ops::GgmlLayout::Tiles16 : ops::GgmlLayout::Rows;
        row += segment.rows;
        out.ggml.push_back(segment);
    }
    out.weight.qtype = out.ggml.front().format;
    out.weight.n = row;
    out.weight.k = static_cast<std::int32_t>(k);
    out.policy = ops::LinearPolicy::A16Only;
    return out;
}

// The VQ expert record of one layer: its bytes, a 4 KiB-aligned record (qdata is the device
// address, payload_bytes the aligned record length; the blob is larger than a Tensor dimension).
Weight vq_blob(const Model& model, WeightId id) {
    const auto& view = model.weight(id).view;
    if (view.parts.size() != 1) {
        throw std::invalid_argument(model.weight(id).name + ": a VQ blob must be one record");
    }
    const auto& parent = *view.parts.front().parent;
    if (parent.geometry.format != QType::VQ_DS41 || parent.geometry.layout != QuantLayout::VqBlob) {
        throw std::invalid_argument(model.weight(id).name + ": expected the vq_ds41/vq_blob_v1 record");
    }
    Weight out;
    out.qtype = QType::VQ_DS41;
    out.layout = QuantLayout::VqBlob;
    out.payload = parent.data;
    out.payload_bytes = parent.geometry.bytes;
    out.qdata = parent.device != nullptr ? parent.device : parent.data;
    return out;
}

MhcParameters mhc(const Model& model, const MhcWeights& w, std::uint64_t width) {
    MhcParameters out;
    out.fn = tensor(model, w.fn, {static_cast<std::int32_t>(width), 24});
    out.scale = tensor(model, w.scale, {3});
    out.base = tensor(model, w.base, {24});
    return out;
}

AttentionParameters attention(const Model& model, const AttentionWeights& w, const TextConfig& c) {
    const auto& a = c.attention;
    const std::int64_t h = c.hidden_size, qw = a.q_lora_rank;
    AttentionParameters out;
    out.q_a = linear(model, w.q_a);
    out.q_b = linear(model, w.q_b);
    out.kv = linear(model, w.kv);
    out.output_a = linear(model, w.output_a);
    out.output_b = linear(model, w.output_b);
    out.q_a_norm = tensor(model, w.q_a_norm, {static_cast<std::int32_t>(qw)});
    out.kv_norm = tensor(model, w.kv_norm, {static_cast<std::int32_t>(a.kv_lora_rank)});
    out.sinks = tensor(model, w.sinks, {static_cast<std::int32_t>(a.heads)});
    (void)h;
    return out;
}

MoeParameters moe(const Model& model, const MoeWeights& w, const TextConfig& c, std::uint32_t experts) {
    MoeParameters out;
    out.router = tensor(model, w.router, {static_cast<std::int32_t>(c.hidden_size),
                                          static_cast<std::int32_t>(experts)});
    out.router_bias = tensor(model, w.router_bias, {static_cast<std::int32_t>(experts)});
    out.shared_gate = linear(model, w.shared_gate);
    out.shared_up = linear(model, w.shared_up);
    out.shared_down = linear(model, w.shared_down);
    out.experts_vq = vq_blob(model, w.experts_vq);
    return out;
}

}  // namespace

Parameters::Parameters(const Model& model) : config_(&model.config()) {
    const auto& c = model.config();
    const auto& t = c.text;
    const auto& w = model.weights();

    // The token embedding is the stored ggml_rows_v1 Q4_K table itself (ops::embedding_q4k_rows).
    {
        const auto& view = model.weight(w.token_embedding).view;
        if (view.parts.size() != 1) {
            throw std::invalid_argument("deepseek_v41: the token embedding must be one Q4_K table");
        }
        const auto& parent = *view.parts.front().parent;
        if (parent.geometry.format != QType::GGML_Q4_K || parent.geometry.layout != QuantLayout::GgmlRows) {
            throw std::invalid_argument("deepseek_v41: the token embedding must be a ggml_rows_v1 Q4_K table");
        }
        token_embedding.qtype = QType::GGML_Q4_K;
        token_embedding.layout = QuantLayout::GgmlRows;
        token_embedding.qdata = parent.device != nullptr ? parent.device : parent.data;
        token_embedding.n = static_cast<std::int32_t>(t.vocab_size);
        token_embedding.k = static_cast<std::int32_t>(t.hidden_size);
    }
    output_head = linear(model, w.output_head);
    output_norm = tensor(model, w.output_norm, {static_cast<std::int32_t>(t.hidden_size)});

    layers.resize(t.num_hidden_layers);
    for (std::uint32_t i = 0; i < t.num_hidden_layers; ++i) {
        const auto& l = w.layers[i];
        auto& p = layers[i];
        p.attn_norm = tensor(model, l.attn_norm, {static_cast<std::int32_t>(t.hidden_size)});
        p.ffn_norm = tensor(model, l.ffn_norm, {static_cast<std::int32_t>(t.hidden_size)});
        p.mhc_attn = mhc(model, l.mhc_attn, t.mhc.width);
        p.mhc_ffn = mhc(model, l.mhc_ffn, t.mhc.width);
        p.attention = attention(model, l.attention, t);
        p.moe = moe(model, l.moe, t, t.moe.experts);
        p.has_compressor = l.has_compressor;
        if (l.has_compressor) {
            const auto kv = t.attention.kv_lora_rank;
            p.compressor.kv = tensor(model, l.compressor.kv, {static_cast<std::int32_t>(t.hidden_size),
                                                              static_cast<std::int32_t>(kv)});
            p.compressor.norm = tensor(model, l.compressor.norm, {static_cast<std::int32_t>(kv)});
            p.compressor.has_gate = l.compressor.gate.valid();
            if (p.compressor.has_gate) {
                p.compressor.gate = tensor(model, l.compressor.gate,
                                           {static_cast<std::int32_t>(t.hidden_size),
                                            static_cast<std::int32_t>(kv)});
            }
        }
        p.has_indexer = l.has_indexer;
        if (l.has_indexer) {
            p.indexer.q_b = linear(model, l.indexer.q_b);
            p.indexer.proj = linear(model, l.indexer.proj);
            p.indexer.has_key = l.indexer.wk.valid();
            if (p.indexer.has_key) {
                p.indexer.wk = linear(model, l.indexer.wk);
                p.indexer.k_norm = tensor(model, l.indexer.k_norm,
                                          {static_cast<std::int32_t>(t.indexer.head_dim)});
            }
        }
    }

    engram.resize(t.engram.layers.size());
    for (std::size_t i = 0; i < t.engram.layers.size(); ++i) {
        const auto& e = w.engram[i];
        engram[i].wkv = linear(model, e.wkv);
        engram[i].q = tensor(model, e.q, {static_cast<std::int32_t>(t.hidden_size),
                                          static_cast<std::int32_t>(t.mhc.streams)});
        engram[i].k = tensor(model, e.k, {static_cast<std::int32_t>(t.hidden_size),
                                          static_cast<std::int32_t>(t.mhc.streams)});
    }
    engram_hash.token_map = tensor(model, w.engram_hash.token_map, {static_cast<std::int32_t>(t.vocab_size)});
    engram_hash.multipliers = tensor(model, w.engram_hash.multipliers,
                                     {static_cast<std::int32_t>(t.engram.max_order),
                                      static_cast<std::int32_t>(t.engram.layers.size())});
    engram_hash.primes = tensor(model, w.engram_hash.primes,
                                {static_cast<std::int32_t>(t.engram.hash_heads),
                                 static_cast<std::int32_t>(t.engram.max_order - 1),
                                 static_cast<std::int32_t>(t.engram.layers.size())});
    engram_hash.offsets = tensor(model, w.engram_hash.offsets,
                                 {static_cast<std::int32_t>(t.engram.rows_per_token),
                                  static_cast<std::int32_t>(t.engram.layers.size())});

    if (w.mtp) {
        MtpParameters mtp;
        mtp.towers.resize(w.mtp->towers.size());
        for (std::size_t i = 0; i < w.mtp->towers.size(); ++i) {
            const auto& tw = w.mtp->towers[i];
            auto& p = mtp.towers[i];
            p.attn_norm = tensor(model, tw.attn_norm, {static_cast<std::int32_t>(t.hidden_size)});
            p.ffn_norm = tensor(model, tw.ffn_norm, {static_cast<std::int32_t>(t.hidden_size)});
            p.mhc_attn = mhc(model, tw.mhc_attn, t.mhc.width);
            p.mhc_ffn = mhc(model, tw.mhc_ffn, t.mhc.width);
            p.attention = attention(model, tw.attention, t);
            p.moe = moe(model, tw.moe, t, t.dspark.experts);
        }
        mtp.main_proj = linear(model, w.mtp->main_proj);
        mtp.main_norm = tensor(model, w.mtp->main_norm, {static_cast<std::int32_t>(t.hidden_size)});
        mtp.markov_embd = tensor(model, w.mtp->markov_embd, {static_cast<std::int32_t>(t.dspark.markov_rank),
                                                             static_cast<std::int32_t>(t.vocab_size)});
        mtp.markov_head = tensor(model, w.mtp->markov_head, {static_cast<std::int32_t>(t.dspark.markov_rank),
                                                             static_cast<std::int32_t>(t.vocab_size)});
        mtp.confidence = tensor(model, w.mtp->confidence,
                                {static_cast<std::int32_t>(t.hidden_size + t.dspark.markov_rank)});
        mtp.out_norm = tensor(model, w.mtp->out_norm, {static_cast<std::int32_t>(t.hidden_size)});
        mtp.markov_table = device_native_weight(model.weight(w.mtp->markov_embd).view);
        mtp.markov_head_weight = device_native_weight(model.weight(w.mtp->markov_head).view);
        mtp.confidence_weight = device_native_weight(model.weight(w.mtp->confidence).view);
        if (mtp.markov_table.n != static_cast<std::int32_t>(t.vocab_size) ||
            mtp.markov_table.k != static_cast<std::int32_t>(t.dspark.markov_rank) ||
            mtp.markov_head_weight.n != static_cast<std::int32_t>(t.vocab_size) ||
            mtp.markov_head_weight.k != static_cast<std::int32_t>(t.dspark.markov_rank) ||
            mtp.confidence_weight.n != 1 ||
            mtp.confidence_weight.k != static_cast<std::int32_t>(t.hidden_size + t.dspark.markov_rank)) {
            throw std::invalid_argument("deepseek_v41: the DSpark markov/confidence weights have unexpected shapes");
        }
        this->mtp = std::move(mtp);
    }
}

}  // namespace infernix::models::deepseek_v41::execution
