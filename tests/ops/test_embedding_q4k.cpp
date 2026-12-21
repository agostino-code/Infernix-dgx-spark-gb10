// DeepSeek-V4.1 Q4_K token-embedding against an exact host decoder (ops/ggml/ggml_exact.h
// chunk<GGML_Q4_K>):
//
//   out[d, t] = bf16( d_f16 * sub * code - dmin_f16 * min_sub )
//
// Cases: a synthetic ggml_rows_v1 Q4_K table of 8 rows x 512 columns (two 256-value blocks per
// row) at T = 1, 4, 8; wrapper validation (k not a multiple of 256, a wrong qtype, a wrong ids
// dtype, a wrong out shape). The decode is the ggml block arithmetic in FP32 from the stored f16
// scale words with one BF16 round, so the output is compared with 2^-8 |ref| + 2^-12 rms(ref).

#include "infernix/ops/embedding_q4k.h"
#include "embedding_q4k_oracle.h"

#include "core/tensor.h"
#include "core/weight.h"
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

using infernix::QType;
using infernix::QuantLayout;
using infernix::Weight;

constexpr int kVocab = 8, kDim = 512;

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
        ++failures;
    }
}

std::uint32_t lcg(std::uint32_t& state) { return state = state * 1664525U + 1013904223U; }

struct Device {
    void* p = nullptr;
    explicit Device(std::size_t bytes) {
        if (cudaMalloc(&p, bytes) != cudaSuccess) throw std::runtime_error("cudaMalloc");
    }
    ~Device() { cudaFree(p); }
    Device(const Device&)            = delete;
    Device& operator=(const Device&) = delete;
};

bool within_bound(const std::vector<double>& got, const std::vector<double>& ref, double& worst) {
    double ss = 0.0;
    for (double v : ref) ss += v * v;
    const double rms = std::sqrt(ss / static_cast<double>(ref.size()));
    bool ok = true;
    worst = 0.0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        const double tol = std::ldexp(1.0, -8) * std::fabs(ref[i]) + std::ldexp(1.0, -12) * rms;
        const double err = std::fabs(got[i] - ref[i]);
        if (!std::isfinite(got[i]) || !std::isfinite(err)) return false;
        const double ratio = tol > 0.0 ? err / tol : 0.0;
        if (ratio > worst) worst = ratio;
        if (err > tol) ok = false;
    }
    return ok;
}

void run_case(std::uint32_t& state, int T, const std::string& tag) {
    const int blocks = kDim / 256;
    const std::size_t row_bytes = static_cast<std::size_t>(blocks) * 144;
    std::vector<std::uint8_t> table(static_cast<std::size_t>(kVocab) * row_bytes);
    for (std::size_t i = 0; i < table.size(); ++i) table[i] = static_cast<std::uint8_t>(lcg(state) >> 24);
    // f16 scale words in a moderate range: exponent 12..15 (0.125..1 values), finite.
    for (int r = 0; r < kVocab; ++r)
        for (int b = 0; b < blocks; ++b) {
            std::uint8_t* p = table.data() + static_cast<std::size_t>(r) * row_bytes + b * 144;
            for (int s = 0; s < 2; ++s) {
                const std::uint16_t bits = static_cast<std::uint16_t>(
                    ((lcg(state) & 1U) << 15) | ((12u + (lcg(state) >> 8) % 4u) << 10) |
                    (lcg(state) & 0x3FFu));
                p[2 * s] = static_cast<std::uint8_t>(bits & 0xFF);
                p[2 * s + 1] = static_cast<std::uint8_t>(bits >> 8);
            }
        }
    std::vector<std::int32_t> ids(T);
    for (auto& id : ids) id = static_cast<std::int32_t>((lcg(state) >> 4) % kVocab);
    const auto ref = infernix::ops::test::embedding_q4k_oracle(table, ids, kDim, T);
    try {
        Device d_i(static_cast<std::size_t>(T) * 4), d_t(table.size()), d_o(ref.size() * 2);
        if (cudaMemcpy(d_i.p, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(d_t.p, table.data(), table.size(), cudaMemcpyHostToDevice) != cudaSuccess) {
            check(false, tag + ": cudaMemcpy");
            return;
        }
        Weight w;
        w.qtype = QType::GGML_Q4_K;
        w.layout = QuantLayout::GgmlRows;
        w.qdata = d_t.p;
        w.n = kVocab;
        w.k = kDim;
        w.shape[0] = kVocab;
        w.shape[1] = kDim;
        w.ndim = 2;
        const infernix::Tensor I(d_i.p, infernix::DType::I32, {T});
        infernix::Tensor O(d_o.p, infernix::DType::BF16, {kDim, T});
        infernix::ops::embedding_q4k_rows(I, w, O);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            check(false, tag + ": cudaDeviceSynchronize");
            return;
        }
        std::vector<std::uint16_t> got(ref.size());
        if (cudaMemcpy(got.data(), d_o.p, got.size() * 2, cudaMemcpyDeviceToHost) != cudaSuccess) {
            check(false, tag + ": cudaMemcpy out");
            return;
        }
        std::vector<double> gd(got.size()), rd(ref.size());
        for (std::size_t i = 0; i < got.size(); ++i) {
            const double g = infernix::ops::test::e4q_f16(got[i]);
            gd[i] = g;
            rd[i] = infernix::ops::test::e4q_f16(ref[i]);
        }
        double worst = 0.0;
        check(within_bound(gd, rd, worst),
              tag + ": within BF16 bound (worst " + std::to_string(worst) + ")");
    } catch (const std::exception& e) {
        check(false, tag + ": " + e.what());
    }
}

void wrapper_validation() {
    Device d(1 << 20);
    const infernix::Tensor I(d.p, infernix::DType::I32, {4});
    const infernix::Tensor If(d.p, infernix::DType::FP32, {4});
    const infernix::Tensor Ibad(d.p, infernix::DType::I32, {3});
    Weight w;
    w.qtype = QType::GGML_Q4_K;
    w.layout = QuantLayout::GgmlRows;
    w.qdata = d.p;
    w.n = kVocab;
    w.k = kDim;
    infernix::Tensor O(d.p, infernix::DType::BF16, {kDim, 4});
    Weight wbad = w;
    wbad.k = kDim - 1;
    Weight wtype = w;
    wtype.qtype = QType::BF16;
    infernix::Tensor Obad(d.p, infernix::DType::BF16, {kDim - 256, 4});
    auto rejects = [&](auto&& call, const std::string& what) {
        bool threw = false;
        try {
            call();
        } catch (const std::exception&) {
            threw = true;
        }
        check(threw, "wrapper rejects " + what);
    };
    rejects([&] { infernix::ops::embedding_q4k_rows(I, wbad, O); }, "k % 256");
    rejects([&] { infernix::ops::embedding_q4k_rows(I, wtype, O); }, "qtype");
    rejects([&] { infernix::ops::embedding_q4k_rows(If, w, O); }, "ids dtype");
    rejects([&] { infernix::ops::embedding_q4k_rows(Ibad, w, O); }, "T mismatch");
    rejects([&] { infernix::ops::embedding_q4k_rows(I, w, Obad); }, "out shape");
}

}  // namespace

INFERNIX_OP_TEST(embedding_q4k) {
    if (infernix::test::cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    std::uint32_t state = 0x1234567U;
    for (int T : {1, 4, 8}) run_case(state, T, "T=" + std::to_string(T));
    wrapper_validation();
    if (failures == 0) {
        std::printf("embedding_q4k: PASS\n");
        return 0;
    }
    std::fprintf(stderr, "embedding_q4k: %d failure(s)\n", failures);
    return 1;
}
