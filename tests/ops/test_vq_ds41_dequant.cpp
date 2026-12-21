// DeepSeek-V4.1 DQVL v3 expert-matrix decode against an exact host decoder (tools/artifact/
// codecs/vq_ds41.py; ds41_vq_format.py; design §4):
//
//   W[r, 8k + d] = bf16( e4m3(codebook[idx[r, k]][d]) * f32(gain[r]) )
//
// Cases: a small synthetic DQVL v3 blob (2 experts, w1/w3 [16, 128], w2 [128, 16]) with a 12-bit
// codebook (K = 16, no plane) and with the 13th-bit plane (K = 8192); the real expert geometry
// (w1/w3 [2304, 5120], w2 [5120, 2304]) with K = 4096 (no plane) and K = 8192 (plane), every
// expert and matrix decoded; wrapper validation (matrix 3, an expert out of range, an out shape
// mismatch, a non-U8 blob, cols not a multiple of 8).
//
// Criteria: e4m3 (4-bit significand) times f16 gain (11-bit significand) is exact in float32 and
// rounds once to BF16, so the output is compared bit for bit with the exact decoder.

#include "infernix/ops/vq_ds41_dequant.h"
#include "vq_ds41_blob.h"
#include "vq_ds41_dequant_oracle.h"

#include "core/tensor.h"
#include "ops/op_family.h"
#include "ops/op_tester.h"

#include <cuda_runtime.h>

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

void run_case(std::uint32_t& state, int nexp, const std::vector<infernix::ops::test::Shape>& shapes, int K,
              bool has_plane, const std::string& tag) {
    const auto blob = infernix::ops::test::build_blob(state, nexp, shapes, K, has_plane);
    for (int e = 0; e < nexp; ++e)
        for (int w = 0; w < 3; ++w) {
            const int rows = shapes[w].rows, cols = shapes[w].cols;
            const std::size_t n = static_cast<std::size_t>(cols) * rows;
            try {
                infernix::ops::test::Device d_blob(blob.size()), d_out(n * 2);
                if (cudaMemcpy(d_blob.p, blob.data(), blob.size(), cudaMemcpyHostToDevice) !=
                    cudaSuccess) {
                    check(false, tag + ": cudaMemcpy blob");
                    continue;
                }
                infernix::Weight B;
                B.qtype = infernix::QType::VQ_DS41;
                B.layout = infernix::QuantLayout::VqBlob;
                B.qdata = d_blob.p;
                B.payload_bytes = blob.size();
                infernix::Tensor O(d_out.p, infernix::DType::BF16, {cols, rows});
                infernix::ops::vq_ds41_dequant(B, O, e, w, nexp, rows, cols);
                if (cudaDeviceSynchronize() != cudaSuccess) {
                    check(false, tag + ": cudaDeviceSynchronize");
                    continue;
                }
                std::vector<std::uint16_t> got(n);
                if (cudaMemcpy(got.data(), d_out.p, n * 2, cudaMemcpyDeviceToHost) != cudaSuccess) {
                    check(false, tag + ": cudaMemcpy out");
                    continue;
                }
                const auto ref = infernix::ops::test::vq_ds41_dequant_oracle(blob, e, w, rows, cols);
                std::size_t bad = 0;
                for (std::size_t i = 0; i < n; ++i) {
                    if (got[i] != ref[i]) {
                        if (bad < 4)
                            std::fprintf(stderr, "  %s e=%d w=%d: elem %zu got 0x%04x ref 0x%04x\n",
                                         tag.c_str(), e, w, i, static_cast<unsigned>(got[i]),
                                         static_cast<unsigned>(ref[i]));
                        ++bad;
                    }
                }
                check(bad == 0, tag + " e=" + std::to_string(e) + " w=" + std::to_string(w) +
                                    ": bit-exact (" + std::to_string(bad) + " differing)");
            } catch (const std::exception& ex) {
                check(false, tag + ": " + ex.what());
            }
        }
}

void wrapper_validation() {
    infernix::ops::test::Device d(1024 * 1024);
    infernix::Weight B;
    B.qtype = infernix::QType::VQ_DS41;
    B.layout = infernix::QuantLayout::VqBlob;
    B.qdata = d.p;
    B.payload_bytes = 1024;
    infernix::Weight Bf = B;
    Bf.qtype = infernix::QType::BF16;
    infernix::Tensor O(d.p, infernix::DType::BF16, {128, 16});
    infernix::Tensor Obad(d.p, infernix::DType::BF16, {127, 16});
    auto rejects = [&](auto&& call, const std::string& what) {
        bool threw = false;
        try {
            call();
        } catch (const std::exception&) {
            threw = true;
        }
        check(threw, "wrapper rejects " + what);
    };
    rejects([&] { infernix::ops::vq_ds41_dequant(B, O, 0, 3, 1, 16, 128); }, "matrix 3");
    rejects([&] { infernix::ops::vq_ds41_dequant(B, O, 1, 0, 1, 16, 128); }, "expert out of range");
    rejects([&] { infernix::ops::vq_ds41_dequant(B, Obad, 0, 0, 1, 16, 128); }, "out shape");
    rejects([&] { infernix::ops::vq_ds41_dequant(Bf, O, 0, 0, 1, 16, 128); }, "non-VQ blob");
    rejects([&] { infernix::ops::vq_ds41_dequant(B, O, 0, 0, 1, 16, 124); }, "cols % 8 != 0");
}

}  // namespace

INFERNIX_OP_TEST(vq_ds41_dequant) {
    if (infernix::test::cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    std::uint32_t state = 0x1234567U;
    const std::vector<infernix::ops::test::Shape> small = {{16, 128}, {16, 128}, {128, 16}};
    const std::vector<infernix::ops::test::Shape> real = {{2304, 5120}, {2304, 5120}, {5120, 2304}};
    run_case(state, 2, small, 16, false, "small K=16 12-bit");
    run_case(state, 2, small, 8192, true, "small K=8192 plane");
    run_case(state, 1, real, 4096, false, "real K=4096 12-bit");
    run_case(state, 1, real, 8192, true, "real K=8192 plane");
    wrapper_validation();
    if (failures == 0) {
        std::printf("vq_ds41_dequant: PASS\n");
        return 0;
    }
    std::fprintf(stderr, "vq_ds41_dequant: %d failure(s)\n", failures);
    return 1;
}
