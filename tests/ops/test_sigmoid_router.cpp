// NemoChonk sigmoid router against an independent FP64 oracle (include/infernix/ops/sigmoid_router.h):
//
//   logit[n, t]   = sum_k gate[k, n] * x[k, t]
//   sc[n, t]      = sigmoid(logit[n, t])
//   selector[n,t] = sc[n, t] + bias[n]
//   idx[j, t]     = the top topk experts by selector (descending, ties: lower expert id)
//   wt[j, t]      = sc[idx[j, t], t] / sum_j sc[idx[j, t], t] * route_scale
//
// Geometry: the NemoChonk router (K = 3072, 512 experts, topk 10, route_scale 3.16). T covers the
// scalar/vector route (T < 16) and the BF16 Tensor Core route (T >= 16), including partial token
// tiles (T = 17, 100) and a full prefill chunk (T = 2048); a zero-weight case checks the tie rule.
//
// Criteria: the device accumulates the logits in FP32 in a different order than the FP64 oracle, so
// a selected expert is accepted when its oracle selector is within 1e-5 of the oracle's topk-th
// selector (a near-tie); every selected id is distinct. The weights use the oracle score of the
// selected id and 2^-12 |ref| + 1e-6. The zero-weight case (all selectors equal) is exact: ids 0..9.

#include "infernix/ops/sigmoid_router.h"

#include "core/tensor.h"
#include "ops/op_family.h"
#include "ops/op_tester.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <iostream>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr int kK = 3072, kN = 512, kTopk = 10;
constexpr float kRouteScale = 3.16F;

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

double from_bf16(std::uint16_t h) {
    const std::uint32_t bits = static_cast<std::uint32_t>(h) << 16;
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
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

void run_case(std::uint32_t& state, int T, bool zeros, const std::string& tag,
              bool unaligned_x = false) {
    std::vector<std::uint16_t> x(static_cast<std::size_t>(kK) * T),
        gate(static_cast<std::size_t>(kK) * kN);
    std::vector<float> bias(kN);
    for (auto& v : x) v = to_bf16(uniform(state));
    for (auto& v : gate) v = to_bf16(zeros ? 0.0F : uniform(state) * 0.05F);
    for (auto& v : bias) v = zeros ? 0.0F : uniform(state) * 0.05F;
    try {
        const std::size_t x_off = unaligned_x ? 2 : 0;
        Device d_x(x.size() * 2 + x_off), d_g(gate.size() * 2), d_b(bias.size() * 4),
            d_i(static_cast<std::size_t>(kTopk) * T * 4), d_w(static_cast<std::size_t>(kTopk) * T * 4);
        void* d_x_ptr = static_cast<std::uint8_t*>(d_x.p) + x_off;
        if (cudaMemcpy(d_x_ptr, x.data(), x.size() * 2, cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(d_g.p, gate.data(), gate.size() * 2, cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(d_b.p, bias.data(), bias.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
            check(false, tag + ": cudaMemcpy");
            return;
        }
        const infernix::Tensor X(d_x_ptr, infernix::DType::BF16, {kK, T});
        const infernix::Tensor G(d_g.p, infernix::DType::BF16, {kK, kN});
        const infernix::Tensor B(d_b.p, infernix::DType::FP32, {kN, 1});
        infernix::Tensor I(d_i.p, infernix::DType::I32, {kTopk, T});
        infernix::Tensor W(d_w.p, infernix::DType::FP32, {kTopk, T});
        infernix::WorkspaceArena workspace(static_cast<std::size_t>(16) << 20);
        infernix::ops::sigmoid_router(X, G, B, I, W, kN, kTopk, kRouteScale, workspace);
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
        std::size_t bad_idx = 0, bad_wt = 0;
        double worst_gap = 0.0, worst_ratio = 0.0;
        std::vector<double> sc(kN), sel(kN);
        std::vector<int> order(kN);
        for (int t = 0; t < T; ++t) {
            for (int n = 0; n < kN; ++n) {
                double acc = 0.0;
                for (int k = 0; k < kK; ++k)
                    acc += from_bf16(gate[static_cast<std::size_t>(n) * kK + k]) *
                           from_bf16(x[static_cast<std::size_t>(t) * kK + k]);
                sc[n]  = 1.0 / (1.0 + std::exp(-acc));
                sel[n] = sc[n] + static_cast<double>(bias[n]);
            }
            std::iota(order.begin(), order.end(), 0);
            std::stable_sort(order.begin(), order.end(),
                             [&](int a, int b) { return sel[a] > sel[b]; });
            const double kth = sel[order[kTopk - 1]];
            std::set<int> seen;
            double sum = 0.0;
            for (int j = 0; j < kTopk; ++j) {
                const int id = idx[static_cast<std::size_t>(t) * kTopk + j];
                if (id < 0 || id >= kN || !seen.insert(id).second) {
                    ++bad_idx;
                    continue;
                }
                const double gap = kth - sel[id];
                worst_gap        = std::max(worst_gap, gap);
                if (gap > 1e-5) ++bad_idx;
                if (zeros && id != j) ++bad_idx;
                sum += sc[id];
            }
            for (int j = 0; j < kTopk && sum > 0.0; ++j) {
                const int id = idx[static_cast<std::size_t>(t) * kTopk + j];
                if (id < 0 || id >= kN) continue;
                const double ref = sc[id] / sum * kRouteScale;
                const double tol = std::ldexp(1.0, -12) * std::fabs(ref) + 1e-6;
                const double err = std::fabs(wt[static_cast<std::size_t>(t) * kTopk + j] - ref);
                worst_ratio      = std::max(worst_ratio, err / tol);
                if (!(err <= tol)) ++bad_wt;
            }
        }
        std::printf("sigmoid_router %s: worst selector gap %.3g, worst weight err/tol %.3f\n",
                    tag.c_str(), worst_gap, worst_ratio);
        check(bad_idx == 0, tag + ": expert selection (" + std::to_string(bad_idx) + " bad)");
        check(bad_wt == 0, tag + ": weights within bound (" + std::to_string(bad_wt) + " bad)");
    } catch (const std::exception& e) {
        check(false, tag + ": " + e.what());
    }
}

void run_wide_experts_and_cap_checks(std::uint32_t& state) {
    // 1. Default mass_cap=0 must remain exact even if INFERNIX_*_MOE_MASS_CAP are exported.
    setenv("INFERNIX_PREFILL_MOE_MASS_CAP", "0.25", 1);
    setenv("INFERNIX_DECODE_MOE_MASS_CAP", "0.25", 1);
    run_case(state, 4, false, "T=4 env-ignored");
    run_case(state, 80, false, "T=80 env-ignored");
    unsetenv("INFERNIX_PREFILL_MOE_MASS_CAP");
    unsetenv("INFERNIX_DECODE_MOE_MASS_CAP");

    // 2. General experts > 512 selector (sigmoid_router_select_kernel): exact and out_topk < topk
    //    with mass_cap + canary guards proving zero OOB writes past [out_topk, T].
    constexpr int kWideE  = 640;
    constexpr int kWideK  = 256;
    constexpr int kWideT  = 7;
    constexpr int kOutTop = 6;
    std::vector<std::uint16_t> x(static_cast<std::size_t>(kWideK) * kWideT),
        gate(static_cast<std::size_t>(kWideK) * kWideE);
    std::vector<float> bias(kWideE);
    for (auto& v : x) v = to_bf16(uniform(state));
    for (auto& v : gate) v = to_bf16(uniform(state) * 0.25F);
    for (auto& v : bias) v = uniform(state) * 0.05F;

    constexpr std::int32_t kCanaryI = 0x5A5A5A5A;
    constexpr float kCanaryF        = -777.25F;
    constexpr int kPad              = 32;
    const std::size_t out_n         = static_cast<std::size_t>(kOutTop) * kWideT;
    std::vector<std::int32_t> init_i(out_n + kPad, kCanaryI);
    std::vector<float> init_w(out_n + kPad, kCanaryF);

    Device d_x(x.size() * 2), d_g(gate.size() * 2), d_b(bias.size() * 4),
        d_i(init_i.size() * 4), d_w(init_w.size() * 4);
    if (cudaMemcpy(d_x.p, x.data(), x.size() * 2, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_g.p, gate.data(), gate.size() * 2, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_b.p, bias.data(), bias.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_i.p, init_i.data(), init_i.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_w.p, init_w.data(), init_w.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
        check(false, "wide experts: cudaMemcpy H2D");
        return;
    }
    const infernix::Tensor X(d_x.p, infernix::DType::BF16, {kWideK, kWideT});
    const infernix::Tensor G(d_g.p, infernix::DType::BF16, {kWideK, kWideE});
    const infernix::Tensor B(d_b.p, infernix::DType::FP32, {kWideE, 1});
    infernix::Tensor I(d_i.p, infernix::DType::I32, {kOutTop, kWideT});
    infernix::Tensor W(d_w.p, infernix::DType::FP32, {kOutTop, kWideT});
    infernix::WorkspaceArena workspace(static_cast<std::size_t>(16) << 20);
    infernix::ops::sigmoid_router(X, G, B, I, W, kWideE, kTopk, kRouteScale, workspace, nullptr,
                                  true, 0.20F, kOutTop);
    if (cudaDeviceSynchronize() != cudaSuccess) {
        check(false, "wide experts: cudaDeviceSynchronize");
        return;
    }
    std::vector<std::int32_t> got_i(init_i.size());
    std::vector<float> got_w(init_w.size());
    if (cudaMemcpy(got_i.data(), d_i.p, got_i.size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(got_w.data(), d_w.p, got_w.size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess) {
        check(false, "wide experts: cudaMemcpy D2H");
        return;
    }
    for (int p = 0; p < kPad; ++p) {
        check(got_i[out_n + p] == kCanaryI && got_w[out_n + p] == kCanaryF,
              "wide experts out_topk<topk: OOB write into canary tail");
    }
    for (int t = 0; t < kWideT; ++t) {
        std::vector<double> sc(kWideE), sel(kWideE);
        for (int n = 0; n < kWideE; ++n) {
            double acc = 0.0;
            for (int k = 0; k < kWideK; ++k) {
                acc += from_bf16(gate[static_cast<std::size_t>(n) * kWideK + k]) *
                       from_bf16(x[static_cast<std::size_t>(t) * kWideK + k]);
            }
            sc[n]  = 1.0 / (1.0 + std::exp(-acc));
            sel[n] = sc[n] + static_cast<double>(bias[n]);
        }
        std::set<int> seen;
        double wt_sum = 0.0;
        double sc_sum = 0.0;
        int live      = 0;
        for (int j = 0; j < kOutTop; ++j) {
            const int id  = got_i[static_cast<std::size_t>(t) * kOutTop + j];
            const float w = got_w[static_cast<std::size_t>(t) * kOutTop + j];
            if (id < 0) {
                check(w == 0.0F, "wide experts: dropped slot has nonzero weight");
                continue;
            }
            check(id < kWideE && seen.insert(id).second, "wide experts: invalid/duplicate id");
            wt_sum += static_cast<double>(w);
            sc_sum += sc[id];
            ++live;
        }
        check(live >= 4 && live <= kOutTop, "wide experts: kept count outside [4, out_topk]");
        check(std::fabs(wt_sum - kRouteScale) <= 1e-4,
              "wide experts: renormalized weights must sum to route_scale");
        for (int j = 0; j < kOutTop && sc_sum > 0.0; ++j) {
            const int id = got_i[static_cast<std::size_t>(t) * kOutTop + j];
            if (id < 0) continue;
            const double ref = sc[id] / sc_sum * kRouteScale;
            const double tol = std::ldexp(1.0, -12) * std::fabs(ref) + 1e-5;
            check(std::fabs(got_w[static_cast<std::size_t>(t) * kOutTop + j] - ref) <= tol,
                  "wide experts: renormalized weight mismatch vs FP64 oracle");
        }
    }

    // 3. Negative wrapper validation for out-of-range mass_cap (must reject [0.85, 1.0) too).
    auto expect_invalid = [&](float bad_cap, const std::string& label) {
        try {
            infernix::ops::sigmoid_router(X, G, B, I, W, kWideE, kTopk, kRouteScale, workspace,
                                          nullptr, true, bad_cap, kOutTop);
            check(false, label + ": expected std::invalid_argument");
        } catch (const std::invalid_argument&) {}
    };
    expect_invalid(-0.1F, "negative mass_cap");
    expect_invalid(0.85F, "mass_cap=0.85");
    expect_invalid(0.95F, "mass_cap=0.95");
    expect_invalid(1.0F, "mass_cap=1.0");
    expect_invalid(NAN, "NaN mass_cap");

    // 4. General topk != 10 (e.g. topk=8, out_topk=5, mass_cap=0.20) on both fast512 (E=256)
    //    and general select_kernel (E=640): kept weights must renormalize to route_scale.
    for (const int test_e : {256, 640}) {
        constexpr int kGenTop = 8;
        constexpr int kGenOut = 5;
        constexpr int kGenT   = 4;
        std::vector<std::uint16_t> gx(static_cast<std::size_t>(kWideK) * kGenT),
            gg(static_cast<std::size_t>(kWideK) * test_e);
        std::vector<float> gb(test_e);
        for (auto& v : gx) v = to_bf16(uniform(state));
        for (auto& v : gg) v = to_bf16(uniform(state) * 0.25F);
        for (auto& v : gb) v = uniform(state) * 0.05F;
        const std::size_t gn = static_cast<std::size_t>(kGenOut) * kGenT;
        std::vector<std::int32_t> gi_init(gn + kPad, kCanaryI);
        std::vector<float> gw_init(gn + kPad, kCanaryF);
        Device d_gx(gx.size() * 2), d_gg(gg.size() * 2), d_gb(gb.size() * 4),
            d_gi(gi_init.size() * 4), d_gw(gw_init.size() * 4);
        cudaMemcpy(d_gx.p, gx.data(), gx.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_gg.p, gg.data(), gg.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_gb.p, gb.data(), gb.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_gi.p, gi_init.data(), gi_init.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_gw.p, gw_init.data(), gw_init.size() * 4, cudaMemcpyHostToDevice);
        const infernix::Tensor GX(d_gx.p, infernix::DType::BF16, {kWideK, kGenT});
        const infernix::Tensor GG(d_gg.p, infernix::DType::BF16, {kWideK, test_e});
        const infernix::Tensor GB(d_gb.p, infernix::DType::FP32, {test_e, 1});
        infernix::Tensor GI(d_gi.p, infernix::DType::I32, {kGenOut, kGenT});
        infernix::Tensor GW(d_gw.p, infernix::DType::FP32, {kGenOut, kGenT});
        infernix::ops::sigmoid_router(GX, GG, GB, GI, GW, test_e, kGenTop, kRouteScale, workspace,
                                      nullptr, true, 0.20F, kGenOut);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            check(false, "topk!=10 sync");
            return;
        }
        std::vector<std::int32_t> gi(gi_init.size());
        std::vector<float> gw(gw_init.size());
        cudaMemcpy(gi.data(), d_gi.p, gi.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(gw.data(), d_gw.p, gw.size() * 4, cudaMemcpyDeviceToHost);
        for (int p = 0; p < kPad; ++p) {
            check(gi[gn + p] == kCanaryI && gw[gn + p] == kCanaryF,
                  "topk!=10 out_topk<topk: OOB write into canary tail");
        }
        for (int t = 0; t < kGenT; ++t) {
            double wt_sum = 0.0;
            int live      = 0;
            std::set<int> seen;
            for (int j = 0; j < kGenOut; ++j) {
                const int id  = gi[static_cast<std::size_t>(t) * kGenOut + j];
                const float w = gw[static_cast<std::size_t>(t) * kGenOut + j];
                if (id < 0) {
                    check(w == 0.0F, "topk!=10 dropped slot nonzero weight");
                    continue;
                }
                check(id < test_e && seen.insert(id).second, "topk!=10 invalid/dup id");
                wt_sum += static_cast<double>(w);
                ++live;
            }
            check(live >= 4 && live <= kGenOut, "topk!=10 kept count outside [4, out_topk]");
            check(std::fabs(wt_sum - kRouteScale) <= 1e-4,
                  "topk!=10 renormalized weights must sum to route_scale");
        }
    }
}

}  // namespace

INFERNIX_OP_TEST(sigmoid_router) {
    if (infernix::test::cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    std::uint32_t state = 0x7654321U;
    for (int T : {1, 4, 15, 16, 17, 100, 2048}) run_case(state, T, false, "T=" + std::to_string(T));
    run_case(state, 32, true, "T=32 zero weights");
    run_case(state, 4, false, "T=4 unaligned", true);
    run_case(state, 16, false, "T=16 unaligned", true);
    run_wide_experts_and_cap_checks(state);
    if (failures == 0) {
        std::printf("sigmoid_router: PASS\n");
        return 0;
    }
    std::fprintf(stderr, "sigmoid_router: %d failure(s)\n", failures);
    return 1;
}
