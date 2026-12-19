// DeepSeek-V4.1 indexer selection on the real 1214 artifact: execution::indexer_select with the
// layer-20 indexer weights (the exact ggml Q4_K q_b, the BF16 proj) and synthetic inputs generated
// by the same 32-bit LCG as tests/models/deepseek_v41/indexer_reference.py. The reference dump
// holds the top-k of the model's formula (the Ops' documented arithmetic, the FP64/FP32 exact
// linear sum, FP32 scores) with the reachability mask and the +T offset.
//
//   INFERNIX_DEEPSEEK_V41_ARTIFACT=out.infernix          the converted artifact (required)
//   INFERNIX_DEEPSEEK_V41_INDEXER_REFERENCE=ref.bin      indexer_reference.py output (required)
//
// Skips (77) without them. The selection is discrete: the reference's scores are FP64-derived FP32
// sums while the Op's dot products accumulate in FP32, so a tie at the selection boundary (the
// lowest scores of a query) can select a different position; the test requires exact equality and
// reports the first differing entries.
#include "core/arena.h"
#include "core/device.h"
#include "models/deepseek_v41/execution/attention.h"
#include "models/deepseek_v41/execution/parameters.h"
#include "models/deepseek_v41/load.h"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace infernix;
using namespace infernix::models::deepseek_v41;

namespace {

std::uint16_t bf16_bits(float v) {
    std::uint32_t bits;
    std::memcpy(&bits, &v, 4);
    const std::uint32_t rounded = (bits + 0x7FFFu + ((bits >> 16) & 1u)) & 0xFFFF0000u;
    return static_cast<std::uint16_t>(rounded >> 16);
}

// state = state * 1664525 + 1013904223; value = (u24 / 2^24 - 0.5) * 0.5 (the reference script's LCG).
float lcg_value(std::uint32_t& state) {
    state = state * 1664525u + 1013904223u;
    return (static_cast<float>(state >> 8) / 16777216.0F - 0.5F) * 0.5F;
}

void fill(std::vector<std::uint16_t>& out, std::uint32_t seed) {
    std::uint32_t state = seed;
    for (auto& v : out) v = bf16_bits(lcg_value(state));
}

}  // namespace

int main() {
    const char* artifact = std::getenv("INFERNIX_DEEPSEEK_V41_ARTIFACT");
    const char* reference = std::getenv("INFERNIX_DEEPSEEK_V41_INDEXER_REFERENCE");
    if (artifact == nullptr || *artifact == '\0' || reference == nullptr || *reference == '\0') {
        std::printf("SKIP: set INFERNIX_DEEPSEEK_V41_ARTIFACT and INFERNIX_DEEPSEEK_V41_INDEXER_REFERENCE\n");
        return 77;
    }
    std::FILE* file = std::fopen(reference, "rb");
    if (file == nullptr) {
        std::fprintf(stderr, "FAIL: cannot open %s\n", reference);
        return 1;
    }
    std::int32_t header[5];
    if (std::fread(header, 4, 5, file) != 5) {
        std::fprintf(stderr, "FAIL: truncated reference header\n");
        return 1;
    }
    const std::int32_t T = header[0], clen = header[1], topk = header[2], layer = header[3];
    const bool has_candidate = header[4] != 0;
    std::vector<std::int32_t> ref(static_cast<std::size_t>(topk) * T);
    if (std::fread(ref.data(), 4, ref.size(), file) != ref.size()) {
        std::fprintf(stderr, "FAIL: truncated reference table\n");
        return 1;
    }
    const std::int32_t cand_nb = (clen + 7) / 8;
    std::vector<std::uint8_t> ref_cand;
    std::vector<std::int32_t> ref_masked;
    if (has_candidate) {
        ref_cand.resize(static_cast<std::size_t>(cand_nb) * T);
        ref_masked.resize(ref.size());
        if (std::fread(ref_cand.data(), 1, ref_cand.size(), file) != ref_cand.size() ||
            std::fread(ref_masked.data(), 4, ref_masked.size(), file) != ref_masked.size()) {
            std::fprintf(stderr, "FAIL: truncated candidate reference\n");
            return 1;
        }
    }
    std::fclose(file);
    try {
        DeviceContext device(0);
        auto model = load_model(artifact, models::LoadOptions{}, device);
        const Config& c = model->config();
        execution::Parameters parameters(*model);
        if (layer < 0 || layer >= static_cast<std::int32_t>(c.text.num_hidden_layers)) {
            std::fprintf(stderr, "FAIL: layer %d out of range\n", layer);
            return 1;
        }
        const std::int32_t hidden = static_cast<std::int32_t>(c.text.hidden_size);
        const std::int32_t q_lora = static_cast<std::int32_t>(c.text.attention.q_lora_rank);
        const std::int32_t hd_idx = static_cast<std::int32_t>(c.text.indexer.head_dim);
        if (T % 1 != 0 || clen != T) {
            std::fprintf(stderr, "FAIL: this test uses ratio 1 (clen == T)\n");
            return 1;
        }
        std::vector<std::uint16_t> x(static_cast<std::size_t>(hidden) * T), qr(static_cast<std::size_t>(q_lora) * T),
            index_k(static_cast<std::size_t>(hd_idx) * T);
        fill(x, 0x1234567u);
        fill(qr, 0x7654321u);
        fill(index_k, 0x2468135u);
        void* d_x = nullptr;
        void* d_qr = nullptr;
        void* d_k = nullptr;
        void* d_pos = nullptr;
        void* d_topk = nullptr;
        void* d_cand = nullptr;
        const std::int32_t nb = (clen + static_cast<std::int32_t>(c.text.indexer.block_size) - 1) /
                                static_cast<std::int32_t>(c.text.indexer.block_size);
        if (cudaMalloc(&d_x, x.size() * 2) != cudaSuccess || cudaMalloc(&d_qr, qr.size() * 2) != cudaSuccess ||
            cudaMalloc(&d_k, index_k.size() * 2) != cudaSuccess || cudaMalloc(&d_pos, T * 4) != cudaSuccess ||
            cudaMalloc(&d_topk, ref.size() * 4) != cudaSuccess ||
            cudaMalloc(&d_cand, static_cast<std::size_t>(nb) * T) != cudaSuccess) {
            std::fprintf(stderr, "FAIL: cudaMalloc\n");
            return 1;
        }
        std::vector<std::int32_t> positions(static_cast<std::size_t>(T));
        for (std::int32_t t = 0; t < T; ++t) positions[static_cast<std::size_t>(t)] = t;
        if (cudaMemcpy(d_x, x.data(), x.size() * 2, cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(d_qr, qr.data(), qr.size() * 2, cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(d_k, index_k.data(), index_k.size() * 2, cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(d_pos, positions.data(), positions.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
            std::fprintf(stderr, "FAIL: cudaMemcpy inputs\n");
            return 1;
        }
        execution::IndexerState state;
        state.index_k = Tensor(d_k, DType::BF16, {hd_idx, clen});
        state.topk_idxs = Tensor(d_topk, DType::I32, {topk, T});
        state.candidate = Tensor(d_cand, DType::U8, {nb, T});
        execution::IndexerLayer il;
        il.weights = &parameters.layers[static_cast<std::size_t>(layer)].indexer;
        il.index_source = true;
        il.builds_key = false;
        il.candidate_source = layer == static_cast<std::int32_t>(c.text.sparse.candidate_source_layer);
        il.uses_candidate = false;
        il.topk = static_cast<std::int32_t>(c.text.indexer.top_k);
        il.block_size = static_cast<std::int32_t>(c.text.indexer.block_size);
        il.level1_blocks = static_cast<std::int32_t>(c.text.indexer.level1_blocks);
        WorkspaceArena arena(static_cast<std::size_t>(256) << 20);
        execution::indexer_select(il, state, c.text, 1, Tensor(d_x, DType::BF16, {hidden, T}),
                                  Tensor(d_qr, DType::BF16, {q_lora, T}),
                                  Tensor(d_pos, DType::I32, {T}), arena, nullptr);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            std::fprintf(stderr, "FAIL: cudaDeviceSynchronize: %s\n", cudaGetErrorString(cudaGetLastError()));
            return 1;
        }
        std::vector<std::int32_t> got(ref.size());
        if (cudaMemcpy(got.data(), d_topk, got.size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess) {
            std::fprintf(stderr, "FAIL: cudaMemcpy out\n");
            return 1;
        }
        std::size_t differing = 0;
        for (std::size_t i = 0; i < ref.size(); ++i) {
            if (got[i] != ref[i]) {
                if (differing < 8)
                    std::fprintf(stderr, "  index[%zu] (j=%zu t=%zu) got %d ref %d\n", i,
                                 i % static_cast<std::size_t>(topk), i / static_cast<std::size_t>(topk),
                                 got[i], ref[i]);
                ++differing;
            }
        }
        std::printf("deepseek_v41 indexer (layer %d, T=%d, clen=%d, topk=%d): %zu of %zu entries differ\n",
                    layer, T, clen, topk, differing, ref.size());
        if (differing != 0) {
            std::fprintf(stderr, "FAIL: the indexer selection differs from the reference\n");
            return 1;
        }
        if (has_candidate) {
            // The candidate-block path: the source call with level1_blocks = 4 publishes the
            // candidate mask; a Reindex call (uses_candidate) selects inside it.
            execution::IndexerLayer source = il;
            source.candidate_source = true;
            source.uses_candidate = false;
            source.level1_blocks = 4;
            execution::indexer_select(source, state, c.text, 1, Tensor(d_x, DType::BF16, {hidden, T}),
                                      Tensor(d_qr, DType::BF16, {q_lora, T}),
                                      Tensor(d_pos, DType::I32, {T}), arena, nullptr);
            if (cudaDeviceSynchronize() != cudaSuccess) {
                std::fprintf(stderr, "FAIL: candidate source call\n");
                return 1;
            }
            std::vector<std::uint8_t> got_cand(ref_cand.size());
            if (cudaMemcpy(got_cand.data(), d_cand, got_cand.size(), cudaMemcpyDeviceToHost) != cudaSuccess) {
                std::fprintf(stderr, "FAIL: cudaMemcpy candidate\n");
                return 1;
            }
            std::size_t cand_diff = 0;
            for (std::size_t i = 0; i < ref_cand.size(); ++i) {
                if ((got_cand[i] != 0) != (ref_cand[i] != 0)) ++cand_diff;
            }
            std::printf("deepseek_v41 indexer candidate blocks: %zu of %zu differ; has_candidate=%d\n",
                        cand_diff, ref_cand.size(), static_cast<int>(state.has_candidate));
            if (cand_diff != 0 || !state.has_candidate) {
                std::fprintf(stderr, "FAIL: the candidate blocks differ from the reference\n");
                return 1;
            }
            execution::IndexerLayer reindex = il;
            reindex.candidate_source = false;
            reindex.uses_candidate = true;
            reindex.level1_blocks = 4;
            execution::indexer_select(reindex, state, c.text, 1, Tensor(d_x, DType::BF16, {hidden, T}),
                                      Tensor(d_qr, DType::BF16, {q_lora, T}),
                                      Tensor(d_pos, DType::I32, {T}), arena, nullptr);
            if (cudaDeviceSynchronize() != cudaSuccess) {
                std::fprintf(stderr, "FAIL: reindex call\n");
                return 1;
            }
            std::vector<std::int32_t> got_masked(ref_masked.size());
            if (cudaMemcpy(got_masked.data(), d_topk, got_masked.size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess) {
                std::fprintf(stderr, "FAIL: cudaMemcpy reindex\n");
                return 1;
            }
            std::size_t masked_diff = 0;
            for (std::size_t i = 0; i < ref_masked.size(); ++i) {
                if (got_masked[i] != ref_masked[i]) {
                    if (masked_diff < 8)
                        std::fprintf(stderr, "  reindex[%zu] (j=%zu t=%zu) got %d ref %d\n", i,
                                     i % static_cast<std::size_t>(topk), i / static_cast<std::size_t>(topk),
                                     got_masked[i], ref_masked[i]);
                    ++masked_diff;
                }
            }
            std::printf("deepseek_v41 indexer masked selection: %zu of %zu entries differ\n", masked_diff,
                        ref_masked.size());
            if (masked_diff != 0) {
                std::fprintf(stderr, "FAIL: the masked selection differs from the reference\n");
                return 1;
            }
        }
        std::printf("deepseek_v41 indexer: PASS\n");
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        return 1;
    }
}
