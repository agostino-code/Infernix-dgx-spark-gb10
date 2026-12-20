// NemoChonk decode: the one-token step lives beside the prefill forward (forward.cpp); this
// translation unit owns the per-sequence state layout the Program allocates.

#include "models/nemochonk/execution/decode.h"

#include <stdexcept>

namespace infernix::models::nemochonk::execution {

DecodeGraph::~DecodeGraph() noexcept {
    for (cudaGraphExec_t exec : segments) {
        if (exec != nullptr) { (void)cudaGraphExecDestroy(exec); }
    }
    if (d_idx != nullptr) { (void)cudaFree(d_idx); }
    if (d_lens != nullptr) { (void)cudaFree(d_lens); }
    if (d_scores != nullptr) { (void)cudaFree(d_scores); }
    if (d_token != nullptr) { (void)cudaFree(d_token); }
}

namespace {

constexpr std::size_t kAlignment = 256;

std::size_t aligned(std::size_t bytes) { return (bytes + kAlignment - 1) & ~(kAlignment - 1); }

} // namespace

std::size_t sequence_state_bytes(const TextConfig& t, std::int32_t capacity) {
    if (capacity <= 0) {
        throw std::invalid_argument("nemochonk state: the capacity must be positive");
    }
    const std::size_t cap = static_cast<std::size_t>(capacity);
    std::size_t bytes     = 0;
    for (std::uint32_t layer = 0; layer < t.num_hidden_layers; ++layer) {
        if (t.layer_types[layer] == MixerKind::Gdp) {
            const auto& g = t.gdp;
            bytes += aligned(std::size_t{g.key_width()} * 3 * 2);  // q_conv (the last 3 inputs)
            bytes += aligned(std::size_t{g.k_width()} * 3 * 2);    // k_conv
            bytes += aligned(std::size_t{g.v_width()} * 3 * 2);    // v_conv
            bytes += aligned(std::size_t{128} * g.value_head_dim * g.value_heads * 4); // ssm
        } else {
            bytes += aligned(std::size_t{t.attention.key_width()} * cap * 2);  // k_cache
            bytes += aligned(std::size_t{t.attention.key_width()} * cap * 2);  // v_cache
            bytes += aligned(std::size_t{t.indexer.head_dim} * cap * 2);       // ik_cache
        }
    }
    // MTP layer DSA caches (single-stream DSA + indexer).
    bytes += aligned(std::size_t{t.attention.key_width()} * cap * 2);
    bytes += aligned(std::size_t{t.attention.key_width()} * cap * 2);
    bytes += aligned(std::size_t{t.indexer.head_dim} * cap * 2);
    return aligned(bytes);
}

SequenceState sequence_state_view(const TextConfig& t, std::int32_t capacity, std::uint8_t* base) {
    if (base == nullptr) { throw std::invalid_argument("nemochonk state: null backing buffer"); }
    if (capacity <= 0) {
        throw std::invalid_argument("nemochonk state: the capacity must be positive");
    }
    SequenceState state;
    state.capacity = capacity;
    state.layers.resize(t.num_hidden_layers);
    std::size_t offset = 0;
    const auto next = [&](DType dtype, std::initializer_list<std::int32_t> shape) {
        offset = aligned(offset);
        Tensor tensor(base + offset, dtype, shape);
        offset += tensor.bytes();
        return tensor;
    };
    for (std::uint32_t layer = 0; layer < t.num_hidden_layers; ++layer) {
        LayerDecodeState& state_layer = state.layers[layer];
        if (t.layer_types[layer] == MixerKind::Gdp) {
            const auto& g = t.gdp;
            state_layer.q_conv = next(DType::BF16, {static_cast<std::int32_t>(g.key_width()), 3});
            state_layer.k_conv = next(DType::BF16, {static_cast<std::int32_t>(g.k_width()), 3});
            state_layer.v_conv = next(DType::BF16, {static_cast<std::int32_t>(g.v_width()), 3});
            state_layer.ssm = next(DType::FP32, {128, static_cast<std::int32_t>(g.value_head_dim),
                                                 static_cast<std::int32_t>(g.value_heads)});
        } else {
            state_layer.k_cache = next(DType::BF16, {static_cast<std::int32_t>(t.attention.key_width()),
                                                     capacity});
            state_layer.v_cache = next(DType::BF16, {static_cast<std::int32_t>(t.attention.key_width()),
                                                     capacity});
            state_layer.ik_cache = next(DType::BF16, {static_cast<std::int32_t>(t.indexer.head_dim),
                                                      capacity});
        }
    }
    state.mtp.k_cache  = next(DType::BF16, {static_cast<std::int32_t>(t.attention.key_width()), capacity});
    state.mtp.v_cache  = next(DType::BF16, {static_cast<std::int32_t>(t.attention.key_width()), capacity});
    state.mtp.ik_cache = next(DType::BF16, {static_cast<std::int32_t>(t.indexer.head_dim), capacity});
    return state;
}

} // namespace infernix::models::nemochonk::execution
