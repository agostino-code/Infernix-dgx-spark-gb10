// DeepSeek-V4.1 MoE router against an FP64 oracle (ds41_ref.py Layer.moe; design §4):
//
//   logit[n, t]   = sum_k gate[k, n] * x[k, t]
//   sc[n, t]      = sqrt(softplus(logit[n, t]))             // softplus threshold 20
//   selector[n,t] = sc[n, t] + bias[n]
//   idx[j, t]     = the top topk experts by selector (descending, ties: lower expert id)
//   wt[j, t]      = sc[idx[j, t], t] / (sum_j sc[idx[j, t], t] + 1e-20) * route_scale
//
// Cases: the DeepSeek router geometry (K = 5120, 384 experts, topk 6, route_scale 1.5) at T = 1,
// 4, 8; zero weights/bias (all selectors equal: ids 0..5); large weights (logits above the
// softplus threshold, the linear branch); a negative-logit case (small softplus); wrapper
// validation (topk > experts, experts not a multiple of 32, a wrong bias dtype, a wrong idx shape).
//
// Criteria: idx is compared exactly (it depends only on the FP32 selectors), the weights are FP32
// and use 2^-12 |ref| + 2^-12 rms(ref) + 1e-6.

#include "infernix/ops/moe_router.h"
#include "moe_router_oracle.h"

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

constexpr int kK = 5120, kN = 384, kTopk = 6;
constexpr float kRouteScale = 1.5F;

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
        const double tol = std::ldexp(1.0, -12) * std::fabs(ref[i]) + std::ldexp(1.0, -12) * rms + 1e-6;
        const double err = std::fabs(got[i] - ref[i]);
        if (!std::isfinite(got[i]) || !std::isfinite(err)) return false;
        const double ratio = tol > 0.0 ? err / tol : 0.0;
        if (ratio > worst) worst = ratio;
        if (err > tol) ok = false;
    }
    return ok;
}

void run_case(std::uint32_t& state, int T, float gate_amp, bool zeros, bool negative,
              const std::string& tag) {
    std::vector<std::uint16_t> x(static_cast<std::size_t>(kK) * T),
        gate(static_cast<std::size_t>(kK) * kN);
    std::vector<float> bias(kN);
    for (auto& v : x) v = to_bf16(uniform(state) * 0.5F);
    if (zeros) {
        for (auto& v : gate) v = to_bf16(0.0F);
        for (auto& v : bias) v = 0.0F;
    } else {
        if (negative) {
            for (auto& v : x) v = to_bf16(std::fabs(uniform(state)) * 0.5F);
            for (auto& v : gate) v = to_bf16(-std::fabs(uniform(state)) * gate_amp);
        } else {
            for (auto& v : gate) v = to_bf16(uniform(state) * gate_amp);
        }
        for (auto& v : bias) v = uniform(state) * 0.5F;
    }
    try {
        Device d_x(static_cast<std::size_t>(kK) * T * 2), d_g(static_cast<std::size_t>(kK) * kN * 2),
            d_b(static_cast<std::size_t>(kN) * 4), d_i(static_cast<std::size_t>(kTopk) * T * 4),
            d_w(static_cast<std::size_t>(kTopk) * T * 4);
        if (cudaMemcpy(d_x.p, x.data(), x.size() * 2, cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(d_g.p, gate.data(), gate.size() * 2, cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(d_b.p, bias.data(), bias.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
            check(false, tag + ": cudaMemcpy");
            return;
        }
        const infernix::Tensor X(d_x.p, infernix::DType::BF16, {kK, T});
        const infernix::Tensor G(d_g.p, infernix::DType::BF16, {kK, kN});
        const infernix::Tensor B(d_b.p, infernix::DType::FP32, {kN, 1});
        infernix::Tensor I(d_i.p, infernix::DType::I32, {kTopk, T});
        infernix::Tensor W(d_w.p, infernix::DType::FP32, {kTopk, T});
        infernix::WorkspaceArena workspace(static_cast<std::size_t>(4) << 20);
        infernix::ops::moe_router(X, G, B, I, W, kN, kTopk, kRouteScale, workspace);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            check(false, tag + ": cudaDeviceSynchronize");
            return;
        }
        std::vector<std::int32_t> idx(static_cast<std::size_t>(kTopk) * T);
        std::vector<float> wt(static_cast<std::size_t>(kTopk) * T);
        if (cudaMemcpy(idx.data(), d_i.p, idx.size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(wt.data(), d_w.p, wt.size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess) {
            check(false, tag + ": cudaMemcpy out");
            return;
        }
        std::vector<std::int32_t> ref_idx;
        std::vector<double> ref_wt;
        infernix::ops::test::moe_router_oracle(x, gate, bias, kK, kN, T, kTopk, kRouteScale, ref_idx,
                                               ref_wt);
        std::size_t bad = 0;
        for (std::size_t i = 0; i < ref_idx.size(); ++i)
            if (idx[i] != ref_idx[i]) {
                if (bad < 4)
                    std::fprintf(stderr, "  %s: idx %zu got %d ref %d\n", tag.c_str(), i, idx[i],
                                 ref_idx[i]);
                ++bad;
            }
        check(bad == 0, tag + ": exact expert indices (" + std::to_string(bad) + " differing)");
        const std::vector<double> wt_d(wt.begin(), wt.end());
        double worst = 0.0;
        check(within_bound(wt_d, ref_wt, worst),
              tag + ": weights within FP32 bound (worst " + std::to_string(worst) + ")");
        if (zeros) {
            bool first_ids = true;
            for (int j = 0; j < kTopk; ++j) first_ids = first_ids && idx[j] == j;
            check(first_ids, tag + ": equal selectors pick experts 0..5");
        }
    } catch (const std::exception& e) {
        check(false, tag + ": " + e.what());
    }
}

void wrapper_validation() {
    Device d(64 * 1024 * 1024);
    const infernix::Tensor X(d.p, infernix::DType::BF16, {kK, 1});
    const infernix::Tensor G(d.p, infernix::DType::BF16, {kK, kN});
    const infernix::Tensor B(d.p, infernix::DType::FP32, {kN, 1});
    infernix::Tensor I(d.p, infernix::DType::I32, {kTopk, 1});
    infernix::Tensor W(d.p, infernix::DType::FP32, {kTopk, 1});
    const infernix::Tensor Bbad(d.p, infernix::DType::BF16, {kN, 1});
    infernix::Tensor Ibad(d.p, infernix::DType::I32, {kTopk - 1, 1});
    auto rejects = [&](auto&& call, const std::string& what) {
        bool threw = false;
        try {
            call();
        } catch (const std::exception&) {
            threw = true;
        }
        check(threw, "wrapper rejects " + what);
    };
    infernix::WorkspaceArena ws(static_cast<std::size_t>(4) << 20);
    rejects([&] { infernix::ops::moe_router(X, G, B, I, W, kN, kN + 1, kRouteScale, ws); }, "topk > experts");
    rejects([&] { infernix::ops::moe_router(X, G, B, I, W, 48, 4, kRouteScale, ws); }, "experts K mismatch");
    rejects([&] { infernix::ops::moe_router(X, G, Bbad, I, W, kN, kTopk, kRouteScale, ws); }, "bias dtype");
    rejects([&] { infernix::ops::moe_router(X, G, B, Ibad, W, kN, kTopk, kRouteScale, ws); }, "idx shape");
}

}  // namespace

INFERNIX_OP_TEST(moe_router) {
    if (infernix::test::cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    std::uint32_t state = 0x1234567U;
    for (int T : {1, 4, 8}) run_case(state, T, 0.05F, false, false, "T=" + std::to_string(T));
    run_case(state, 4, 0.05F, true, false, "T=4 zero weights");
    run_case(state, 4, 0.5F, false, false, "T=4 large weights");
    run_case(state, 4, 0.05F, false, true, "T=4 negative logits");
    wrapper_validation();
    if (failures == 0) {
        std::printf("moe_router: PASS\n");
        return 0;
    }
    std::fprintf(stderr, "moe_router: %d failure(s)\n", failures);
    return 1;
}
