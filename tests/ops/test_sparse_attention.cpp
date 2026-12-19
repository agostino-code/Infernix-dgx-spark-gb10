// DeepSeek-V4.1 sparse MLA attention against an FP64 oracle (ds41_ref.py `sparse_attn`;
// design §4):
//
//   score[j]   = scale * sum_d q[d, h, t] * kv[d, idx[j, t]]        (idx < 0 selects nothing)
//   m          = max_j score[j], clamped from below at -1e30
//   p[j]       = exp(score[j] - m)
//   l          = sum_j p[j] + exp(sink[h] - m)
//   out[d,h,t] = bf16( (sum_j p[j] * kv[d, idx[j, t]]) / l )
//
// Cases: the DeepSeek geometry D = 512, H = 64 at T = 1, 4, 8 and the real index width k = 640
// (128 window + 512 top-k) over n = T + 64; small k at T = 4; masked rows (-1); an all-masked
// call (exactly zero output); column/query invariance bit for bit (each query's output of a
// multi-query call equals the same query called alone); wrapper validation (wrong q D, a wrong
// sink, index dtype, a non-finite scale).
//
// Criteria: the Op keeps q, the scores, the probabilities and the weighted sum in FP32 and rounds
// the output once to BF16, so |got - ref| <= 2^-8 |ref| + 2^-12 rms(ref).

#include "infernix/ops/sparse_attention.h"
#include "sparse_attention_oracle.h"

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

constexpr int kD = 512;
constexpr int kH = 64;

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

std::uint16_t to_bf16(float v) {
    std::uint32_t bits;
    std::memcpy(&bits, &v, 4);
    const std::uint32_t lsb = (bits >> 16) & 1U;
    bits += 0x7FFFU + lsb;
    return static_cast<std::uint16_t>(bits >> 16);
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

std::vector<double> decode(const std::vector<std::uint16_t>& b) {
    std::vector<double> d(b.size());
    for (std::size_t i = 0; i < b.size(); ++i)
        d[i] = infernix::ops::test::sparse_attention_bf16_to_double(b[i]);
    return d;
}

std::vector<std::uint16_t> run_device(const std::vector<std::uint16_t>& q,
                                      const std::vector<std::uint16_t>& kv,
                                      const std::vector<float>& sink,
                                      const std::vector<std::int32_t>& idxs, int T, int n, int k,
                                      const std::string& tag) {
    try {
        const std::size_t qn = static_cast<std::size_t>(kD) * kH * T;
        Device d_q(qn * 2), d_kv(static_cast<std::size_t>(kD) * n * 2),
            d_s(static_cast<std::size_t>(kH) * 4),
            d_i(static_cast<std::size_t>(k) * T * 4), d_o(qn * 2);
        if (cudaMemcpy(d_q.p, q.data(), qn * 2, cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(d_kv.p, kv.data(), static_cast<std::size_t>(kD) * n * 2,
                       cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(d_s.p, sink.data(), static_cast<std::size_t>(kH) * 4,
                       cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(d_i.p, idxs.data(), static_cast<std::size_t>(k) * T * 4,
                       cudaMemcpyHostToDevice) != cudaSuccess) {
            check(false, tag + ": cudaMemcpy");
            return {};
        }
        const infernix::Tensor Q(d_q.p, infernix::DType::BF16, {kD, kH, T});
        const infernix::Tensor KV(d_kv.p, infernix::DType::BF16, {kD, n});
        const infernix::Tensor S(d_s.p, infernix::DType::FP32, {kH});
        const infernix::Tensor I(d_i.p, infernix::DType::I32, {k, T});
        infernix::Tensor O(d_o.p, infernix::DType::BF16, {kD, kH, T});
        infernix::ops::sparse_attention(Q, KV, S, I, O, 1.0F / std::sqrt(static_cast<float>(kD)));
        if (cudaDeviceSynchronize() != cudaSuccess) {
            check(false, tag + ": cudaDeviceSynchronize");
            return {};
        }
        std::vector<std::uint16_t> got(qn);
        if (cudaMemcpy(got.data(), d_o.p, qn * 2, cudaMemcpyDeviceToHost) != cudaSuccess) {
            check(false, tag + ": cudaMemcpy out");
            return {};
        }
        return got;
    } catch (const std::exception& e) {
        check(false, tag + ": " + e.what());
        return {};
    }
}

void run_case(std::uint32_t& state, int T, int k, int n, bool all_masked, const std::string& tag) {
    const std::size_t qn = static_cast<std::size_t>(kD) * kH * T;
    std::vector<std::uint16_t> q(qn), kv(static_cast<std::size_t>(kD) * n);
    for (auto& v : q) v = to_bf16(uniform(state) * 0.5F);
    for (auto& v : kv) v = to_bf16(uniform(state) * 0.5F);
    std::vector<float> sink(kH);
    for (auto& v : sink) v = uniform(state) * 0.5F;
    std::vector<std::int32_t> idxs(static_cast<std::size_t>(k) * T);
    for (auto& v : idxs) {
        if (all_masked || (next(state) >> 5) % 8 == 0)
            v = -1;
        else
            v = static_cast<std::int32_t>((next(state) >> 3) % static_cast<std::uint32_t>(n));
    }
    const auto got = run_device(q, kv, sink, idxs, T, n, k, tag);
    if (got.empty()) return;
    const auto ref = infernix::ops::test::sparse_attention_oracle(
        q, kv, sink, idxs, kD, kH, T, n, k, 1.0 / std::sqrt(static_cast<double>(kD)));
    double worst = 0.0;
    check(within_bound(decode(got), ref, worst),
          tag + ": within BF16 bound (worst " + std::to_string(worst) + ")");
    if (all_masked) {
        bool all_zero = true;
        for (auto b : got) all_zero = all_zero && b == 0;
        check(all_zero, tag + ": all-masked output is exactly zero");
    }
}

void column_invariance(std::uint32_t& state) {
    const int T = 4, k = 64, n = 32;
    const std::size_t qn = static_cast<std::size_t>(kD) * kH * T;
    std::vector<std::uint16_t> q(qn), kv(static_cast<std::size_t>(kD) * n);
    for (auto& v : q) v = to_bf16(uniform(state) * 0.5F);
    for (auto& v : kv) v = to_bf16(uniform(state) * 0.5F);
    std::vector<float> sink(kH);
    for (auto& v : sink) v = uniform(state) * 0.5F;
    std::vector<std::int32_t> idxs(static_cast<std::size_t>(k) * T);
    for (auto& v : idxs) v = static_cast<std::int32_t>((next(state) >> 3) % static_cast<std::uint32_t>(n));
    const auto multi = run_device(q, kv, sink, idxs, T, n, k, "invariance multi");
    if (multi.empty()) return;
    for (int t = 0; t < T; ++t) {
        std::vector<std::uint16_t> q1(static_cast<std::size_t>(kD) * kH);
        for (int h = 0; h < kH; ++h)
            for (int d = 0; d < kD; ++d)
                q1[d + kD * h] = q[d + kD * (h + kH * t)];
        std::vector<std::int32_t> i1(k);
        for (int j = 0; j < k; ++j) i1[j] = idxs[j + k * t];
        const auto one = run_device(q1, kv, sink, i1, 1, n, k, "invariance single");
        for (std::size_t i = 0; i < q1.size() && i < one.size(); ++i) {
            if (one[i] != multi[i + q1.size() * t]) {
                check(false, "T=4 query " + std::to_string(t) +
                                 ": differs from the multi-query call");
                break;
            }
        }
    }
}

void wrapper_validation() {
    Device d(1024 * 1024 * 2);
    const infernix::Tensor Q(d.p, infernix::DType::BF16, {kD, kH, 1});
    const infernix::Tensor QBad(d.p, infernix::DType::BF16, {kD - 1, kH, 1});
    const infernix::Tensor KV(d.p, infernix::DType::BF16, {kD, 8});
    const infernix::Tensor S(d.p, infernix::DType::FP32, {kH});
    const infernix::Tensor SBad(d.p, infernix::DType::FP32, {kH - 1});
    const infernix::Tensor I(d.p, infernix::DType::I32, {4, 1});
    const infernix::Tensor Ibad(d.p, infernix::DType::FP32, {4, 1});
    infernix::Tensor O(d.p, infernix::DType::BF16, {kD, kH, 1});
    auto rejects = [&](auto&& call, const std::string& what) {
        bool threw = false;
        try {
            call();
        } catch (const std::exception&) {
            threw = true;
        }
        check(threw, "wrapper rejects " + what);
    };
    rejects([&] { infernix::ops::sparse_attention(QBad, KV, S, I, O, 1.0F); }, "wrong q D");
    rejects([&] { infernix::ops::sparse_attention(Q, KV, SBad, I, O, 1.0F); }, "wrong sink");
    rejects([&] { infernix::ops::sparse_attention(Q, KV, S, Ibad, O, 1.0F); }, "index dtype");
    rejects([&] { infernix::ops::sparse_attention(Q, KV, S, I, O, std::nanf("")); }, "NaN scale");
}

}  // namespace

INFERNIX_OP_TEST(sparse_attention) {
    if (infernix::test::cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    std::uint32_t state = 0x1234567U;
    run_case(state, 1, 8, 16, false, "T=1 k=8");
    run_case(state, 4, 64, 32, false, "T=4 k=64");
    run_case(state, 8, 640, 72, false, "T=8 k=640");
    run_case(state, 2, 16, 8, true, "T=2 all-masked");
    column_invariance(state);
    wrapper_validation();
    if (failures == 0) {
        std::printf("sparse_attention: PASS\n");
        return 0;
    }
    std::fprintf(stderr, "sparse_attention: %d failure(s)\n", failures);
    return 1;
}
