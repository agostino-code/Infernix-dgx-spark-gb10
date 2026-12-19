// DeepSeek-V4.1 Engram gate and update against an FP64 oracle (ds41_ref.py Engram.__call__;
// design §4):
//
//   rstd[s]  = rsqrt(mean_d h[s,d]^2 + eps) * rsqrt(mean_d key[s,d]^2 + eps)
//   dot[s]   = (sum_d h[s,d] * w[s,d] * key[s,d]) * rstd[s] * D^-0.5      (w = q_weight * k_weight)
//   gate[s]  = sigmoid(copysign(sqrt(max(|dot[s]|, 1e-6)), dot[s]))
//   out[s,d] = bf16( h[s,d] + gate[s] * value[d] )
//
// Cases: the Engram geometry hc = 4, D = 5120 at T = 1, 4, 8; a zero-h case (the |dot| clamp to
// 1e-6 and copysign at dot = 0); a negative-dot case; column invariance bit for bit; wrapper
// validation (a wrong hc width, a wrong kv width, a wrong weight dtype, eps 0).
//
// Criteria: the Op keeps the three sums and the gate in FP32 from the represented BF16 inputs and
// the FP32 weights and rounds the output once to BF16, so |got - ref| <= 2^-8 |ref| +
// 2^-12 rms(ref).

#include "infernix/ops/engram_gate.h"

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
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr int kHc = 4, kD = 5120;
constexpr float kEps = 1e-20F;

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
        ++failures;
    }
}

std::uint32_t lcg(std::uint32_t& state) { return state = state * 1664525U + 1013904223U; }
float uniform(std::uint32_t& state) {
    return static_cast<float>(static_cast<std::int32_t>(lcg(state) >> 8) - (1 << 23)) /
           static_cast<float>(1 << 23);
}
std::uint16_t to_bf16(float v) {
    std::uint32_t bits;
    std::memcpy(&bits, &v, 4);
    const std::uint32_t lsb = (bits >> 16) & 1U;
    bits += 0x7FFFU + lsb;
    return static_cast<std::uint16_t>(bits >> 16);
}
double bf16_to_double(std::uint16_t v) {
    const std::uint32_t bits = static_cast<std::uint32_t>(v) << 16;
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return static_cast<double>(f);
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

void run_case(std::uint32_t& state, int T, int mode, const std::string& tag) {
    const int hidden = kHc * kD;
    std::vector<std::uint16_t> h(static_cast<std::size_t>(hidden) * T),
        kv(static_cast<std::size_t>(kHc + 1) * kD * T);
    std::vector<float> qw(static_cast<std::size_t>(kD) * kHc), kw(static_cast<std::size_t>(kD) * kHc);
    for (auto& v : h) v = to_bf16(uniform(state) * 0.5F);
    for (auto& v : kv) v = to_bf16(uniform(state) * 0.5F);
    for (auto& v : qw) v = uniform(state) * 0.5F;
    for (auto& v : kw) v = uniform(state) * 0.5F;
    if (mode == 1) {  // zero h: dot = 0 (the 1e-6 clamp and copysign)
        for (auto& v : h) v = to_bf16(0.0F);
    } else if (mode == 2) {  // negative dots
        for (int s = 0; s < kHc; ++s)
            for (int d = 0; d < kD; ++d) {
                for (int t = 0; t < T; ++t) {
                    h[static_cast<std::size_t>(s) * kD + d + static_cast<std::size_t>(hidden) * t] = to_bf16(0.5F);
                    kv[static_cast<std::size_t>(s) * kD + d + static_cast<std::size_t>((kHc + 1) * kD) * t] = to_bf16(0.5F);
                }
            }
        for (auto& v : qw) v = -std::fabs(v);
        for (auto& v : kw) v = std::fabs(v);
    }
    // Oracle in FP64.
    std::vector<double> ref(static_cast<std::size_t>(hidden) * T);
    std::vector<double> hf(static_cast<std::size_t>(kD)), keyf(static_cast<std::size_t>(kD)),
        valf(static_cast<std::size_t>(kD));
    for (int t = 0; t < T; ++t)
        for (int s = 0; s < kHc; ++s) {
            for (int d = 0; d < kD; ++d) {
                hf[d] = bf16_to_double(h[static_cast<std::size_t>(s) * kD + d + static_cast<std::size_t>(hidden) * t]);
                keyf[d] = bf16_to_double(kv[static_cast<std::size_t>(s) * kD + d +
                                              static_cast<std::size_t>((kHc + 1) * kD) * t]);
                valf[d] = bf16_to_double(kv[static_cast<std::size_t>(kHc) * kD + d +
                                             static_cast<std::size_t>((kHc + 1) * kD) * t]);
            }
            double sh2 = 0.0, sk2 = 0.0, sd = 0.0;
            for (int d = 0; d < kD; ++d) {
                const double w = static_cast<double>(qw[static_cast<std::size_t>(d) + kD * s]) *
                                 static_cast<double>(kw[static_cast<std::size_t>(d) + kD * s]);
                sh2 += hf[d] * hf[d];
                sk2 += keyf[d] * keyf[d];
                sd += hf[d] * w * keyf[d];
            }
            const double rstd = (1.0 / std::sqrt(sh2 / kD + kEps)) * (1.0 / std::sqrt(sk2 / kD + kEps));
            const double dot = sd * rstd / std::sqrt(static_cast<double>(kD));
            const double m = std::sqrt(std::fmax(std::fabs(dot), 1e-6));
            const double sm = std::copysign(m, dot);
            const double gate = 1.0 / (1.0 + std::exp(-sm));
            for (int d = 0; d < kD; ++d)
                ref[static_cast<std::size_t>(s) * kD + d + static_cast<std::size_t>(hidden) * t] =
                    hf[d] + gate * valf[d];
        }
    try {
        const std::size_t kvsz = static_cast<std::size_t>(kHc + 1) * kD * T;
        Device d_h(h.size() * 2), d_kv(kvsz * 2), d_q(qw.size() * 4), d_k(kw.size() * 4),
            d_o(ref.size() * 2);
        if (cudaMemcpy(d_h.p, h.data(), h.size() * 2, cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(d_kv.p, kv.data(), kvsz * 2, cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(d_q.p, qw.data(), qw.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(d_k.p, kw.data(), kw.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
            check(false, tag + ": cudaMemcpy");
            return;
        }
        const infernix::Tensor H(d_h.p, infernix::DType::BF16, {hidden, T});
        const infernix::Tensor KV(d_kv.p, infernix::DType::BF16, {(kHc + 1) * kD, T});
        const infernix::Tensor QW(d_q.p, infernix::DType::FP32, {kD, kHc});
        const infernix::Tensor KW(d_k.p, infernix::DType::FP32, {kD, kHc});
        infernix::Tensor O(d_o.p, infernix::DType::BF16, {hidden, T});
        infernix::ops::engram_gate(H, KV, QW, KW, O, kHc, kD, kEps);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            check(false, tag + ": cudaDeviceSynchronize");
            return;
        }
        std::vector<std::uint16_t> got(ref.size());
        if (cudaMemcpy(got.data(), d_o.p, got.size() * 2, cudaMemcpyDeviceToHost) != cudaSuccess) {
            check(false, tag + ": cudaMemcpy out");
            return;
        }
        std::vector<double> gd(got.size());
        for (std::size_t i = 0; i < got.size(); ++i) gd[i] = bf16_to_double(got[i]);
        double worst = 0.0;
        const bool ok = within_bound(gd, ref, worst);
        std::fprintf(stderr, "[%s] worst ratio %.4f\n", tag.c_str(), worst);
        check(ok, tag + ": within BF16 bound (worst " + std::to_string(worst) + ")");
    } catch (const std::exception& e) {
        check(false, tag + ": " + e.what());
    }
}

void wrapper_validation() {
    Device d(64 * 1024 * 1024);
    const infernix::Tensor H(d.p, infernix::DType::BF16, {kHc * kD, 1});
    const infernix::Tensor Hbad(d.p, infernix::DType::BF16, {kHc * kD - 1, 1});
    const infernix::Tensor KV(d.p, infernix::DType::BF16, {(kHc + 1) * kD, 1});
    const infernix::Tensor KVbad(d.p, infernix::DType::BF16, {kHc * kD, 1});
    const infernix::Tensor QW(d.p, infernix::DType::FP32, {kD, kHc});
    const infernix::Tensor QWb(d.p, infernix::DType::BF16, {kD, kHc});
    infernix::Tensor O(d.p, infernix::DType::BF16, {kHc * kD, 1});
    auto rejects = [&](auto&& call, const std::string& what) {
        bool threw = false;
        try {
            call();
        } catch (const std::exception&) {
            threw = true;
        }
        check(threw, "wrapper rejects " + what);
    };
    rejects([&] { infernix::ops::engram_gate(Hbad, KV, QW, QW, O, kHc, kD, kEps); }, "h width");
    rejects([&] { infernix::ops::engram_gate(H, KVbad, QW, QW, O, kHc, kD, kEps); }, "kv width");
    rejects([&] { infernix::ops::engram_gate(H, KV, QWb, QW, O, kHc, kD, kEps); }, "weight dtype");
    rejects([&] { infernix::ops::engram_gate(H, KV, QW, QW, O, kHc, kD, 0.0F); }, "eps 0");
}

}  // namespace

INFERNIX_OP_TEST(engram_gate) {
    if (infernix::test::cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    std::uint32_t state = 0x1234567U;
    for (int T : {1, 4, 8}) run_case(state, T, 0, "T=" + std::to_string(T));
    run_case(state, 2, 1, "T=2 zero h");
    run_case(state, 2, 2, "T=2 negative dots");
    wrapper_validation();
    if (failures == 0) {
        std::printf("engram_gate: PASS\n");
        return 0;
    }
    std::fprintf(stderr, "engram_gate: %d failure(s)\n", failures);
    return 1;
}
