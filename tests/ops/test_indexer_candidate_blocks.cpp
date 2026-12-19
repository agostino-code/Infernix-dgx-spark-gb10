// DeepSeek-V4.1 indexer candidate-block selection against an exact oracle (ds41_ref.py
// select_candidate_blocks; design §4):
//
//   block_score[b] = max over the reachable positions of the block of scores[d]   (-inf if none)
//   block_score[last] = +inf, last = floor((lens[t] - 1) / block_size)
//   kept[b] = b in the top min(topk_blocks, nb) blocks && block_score[b] > -inf
//
// Cases: block_size 8 (the model's candidate_block_size) at clen 33 (nb 5), 200 (nb 25) and 1024
// (nb 128) for T = 1 and 4; topk_blocks smaller than nb (partial selection) and the model's 2048
// (all reachable blocks); lens = (t+1)/2 patterns (including lens 0); all-equal scores (the tie
// rule selects the lower block index); wrapper validation (topk_blocks 0, block_size 0, a wrong
// out shape, a wrong out dtype).
//
// Criteria: the selection is exact (it depends only on the FP32 scores and the integer masks),
// so the keep mask is compared exactly.

#include "infernix/ops/indexer_candidate_blocks.h"
#include "indexer_candidate_blocks_oracle.h"

#include "core/tensor.h"
#include "ops/op_family.h"
#include "ops/op_tester.h"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
        ++failures;
    }
}

std::uint32_t next(std::uint32_t& state) { return state = state * 1664525U + 1013904223U; }
float uniform(std::uint32_t& state) {
    return static_cast<float>(static_cast<std::int32_t>(next(state) >> 8) - (1 << 23)) /
           static_cast<float>(1 << 23);
}

struct Device {
    void* p = nullptr;
    explicit Device(std::size_t bytes) {
        if (cudaMalloc(&p, bytes) != cudaSuccess) throw std::runtime_error("cudaMalloc");
    }
    ~Device() { cudaFree(p); }
    Device(const Device&)            = delete;
    Device& operator=(const Device&) = delete;
};

void run_case(std::uint32_t& state, int clen, int T, int topk_blocks, int block_size, int ratio,
              bool equal_scores, const std::string& tag) {
    std::vector<float> scores(static_cast<std::size_t>(clen) * T);
    for (auto& v : scores) v = equal_scores ? 1.0F : uniform(state) * 2.0F;
    std::vector<std::int32_t> lens(T);
    for (int t = 0; t < T; ++t) lens[t] = (t + 1) / ratio;
    const int nb = (clen + block_size - 1) / block_size;
    try {
        Device d_s(static_cast<std::size_t>(clen) * T * 4), d_l(static_cast<std::size_t>(T) * 4),
            d_o(static_cast<std::size_t>(nb) * T);
        if (cudaMemcpy(d_s.p, scores.data(), scores.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(d_l.p, lens.data(), lens.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
            check(false, tag + ": cudaMemcpy");
            return;
        }
        const infernix::Tensor S(d_s.p, infernix::DType::FP32, {clen, T});
        const infernix::Tensor L(d_l.p, infernix::DType::I32, {T, 1});
        infernix::Tensor O(d_o.p, infernix::DType::U8, {nb, T});
        infernix::ops::indexer_candidate_blocks(S, L, O, topk_blocks, block_size);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            check(false, tag + ": cudaDeviceSynchronize");
            return;
        }
        std::vector<std::uint8_t> got(static_cast<std::size_t>(nb) * T);
        if (cudaMemcpy(got.data(), d_o.p, got.size(), cudaMemcpyDeviceToHost) != cudaSuccess) {
            check(false, tag + ": cudaMemcpy out");
            return;
        }
        const auto ref = infernix::ops::test::indexer_candidate_blocks_oracle(scores, lens, clen, T,
                                                                             topk_blocks, block_size);
        std::size_t bad = 0;
        for (std::size_t i = 0; i < ref.size(); ++i)
            if (got[i] != ref[i]) {
                if (bad < 4)
                    std::fprintf(stderr, "  %s: element %zu got %u ref %u\n", tag.c_str(), i,
                                 static_cast<unsigned>(got[i]), static_cast<unsigned>(ref[i]));
                ++bad;
            }
        check(bad == 0, tag + ": exact keep mask (" + std::to_string(bad) + " differing)");
    } catch (const std::exception& e) {
        check(false, tag + ": " + e.what());
    }
}

void wrapper_validation() {
    Device d(1024 * 1024);
    const infernix::Tensor S(d.p, infernix::DType::FP32, {16, 1});
    const infernix::Tensor L(d.p, infernix::DType::I32, {1, 1});
    infernix::Tensor O(d.p, infernix::DType::U8, {2, 1});
    infernix::Tensor Obad(d.p, infernix::DType::U8, {3, 1});
    infernix::Tensor Of(d.p, infernix::DType::FP32, {2, 1});
    auto rejects = [&](auto&& call, const std::string& what) {
        bool threw = false;
        try {
            call();
        } catch (const std::exception&) {
            threw = true;
        }
        check(threw, "wrapper rejects " + what);
    };
    rejects([&] { infernix::ops::indexer_candidate_blocks(S, L, O, 0, 8); }, "topk_blocks 0");
    rejects([&] { infernix::ops::indexer_candidate_blocks(S, L, O, 4, 0); }, "block_size 0");
    rejects([&] { infernix::ops::indexer_candidate_blocks(S, L, O, 4, 16); }, "wrong out shape");
    rejects([&] { infernix::ops::indexer_candidate_blocks(S, L, Of, 4, 8); }, "wrong out dtype");
}

}  // namespace

INFERNIX_OP_TEST(indexer_candidate_blocks) {
    if (infernix::test::cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    std::uint32_t state = 0x1234567U;
    run_case(state, 33, 4, 2048, 8, 2, false, "clen=33 topk=2048");
    run_case(state, 200, 4, 2048, 8, 2, false, "clen=200 topk=2048");
    run_case(state, 1024, 4, 2048, 8, 2, false, "clen=1024 topk=2048");
    run_case(state, 200, 4, 4, 8, 2, false, "clen=200 topk=4");
    run_case(state, 1024, 4, 16, 8, 2, false, "clen=1024 topk=16");
    run_case(state, 33, 4, 3, 8, 2, true, "clen=33 equal scores");
    wrapper_validation();
    if (failures == 0) {
        std::printf("indexer_candidate_blocks: PASS\n");
        return 0;
    }
    std::fprintf(stderr, "indexer_candidate_blocks: %d failure(s)\n", failures);
    return 1;
}
