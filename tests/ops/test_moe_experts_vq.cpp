// DeepSeek-V4.1 routed experts with the DQVL v3 VQ decode against an FP64 oracle (ds41_ref.py
// Layer.moe; design §4). For every token column t and router slot j (expert e = idx[j, t],
// weight we = wt[j, t]):
//
//   g[r]   = bf16( sum_k xq[k, t] * bf16(e4m3(cb[k]) * gain1[r]) )     // gate
//   u[r]   = bf16( sum_k xq[k, t] * bf16(e4m3(cb[k]) * gain3[r]) )     // up
//   g' = min(g, lim);  u' = clamp(u, -lim, lim);  act = silu(g') * u'
//   wact   = bf16(we * act)          // f32 multiply then the BF16 boundary
//   aq     = act_quant(wact)         // MX8 blocks of 32 over the 2304 features
//   y_j[d] = bf16( sum_r aq[r] * bf16(e4m3(cb[r]) * gain2[d]) )
//   out[d,t] = bf16( sum_j y_j[d] )
//
// Cases: the registered geometry (hidden 5120, intermediate 2304, topk 6) over a 4-expert
// synthetic DQVL v3 blob: topk 2 at T = 1 (K = 4096, no 13th-bit plane) and at T = 2 (K = 8192,
// with the plane), then the full topk 6 at T = 1 (K = 4096). Wrapper validation: topk 0, a wrong
// xq width, an idx shape mismatch, an out dtype mismatch, a non-positive limit.
//
// Criteria: the Op implements the reference's BF16 boundaries (gate/up, the weighted activation,
// the MX8 activation quantisation, the per-slot down output) and rounds the final sum once to
// BF16; the oracle evaluates the same formula in FP64 (dots, silu) with those boundaries. The
// final BF16 output is compared with 2^-8 |ref| + 2^-12 rms(ref).

#include "infernix/ops/moe_experts_vq.h"
#include "moe_experts_vq_oracle.h"
#include "vq_ds41_blob.h"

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

using infernix::ops::test::Device;

constexpr int kHidden = 5120, kInter = 2304;
constexpr float kLimit = 10.0F;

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

void run_case(std::uint32_t& state, int topk, int T, int K, bool has_plane, const std::string& tag) {
    const int nexp = 4;
    const std::vector<infernix::ops::test::Shape> shapes = {{kInter, kHidden}, {kInter, kHidden},
                                                            {kHidden, kInter}};
    const auto blob = infernix::ops::test::build_blob(state, nexp, shapes, K, has_plane);
    std::vector<std::uint16_t> xq(static_cast<std::size_t>(kHidden) * T);
    for (auto& v : xq) v = to_bf16(uniform(state) * 0.5F);
    std::vector<std::int32_t> idx(static_cast<std::size_t>(topk) * T);
    std::vector<float> wt(static_cast<std::size_t>(topk) * T);
    for (int t = 0; t < T; ++t) {
        int used[8];
        for (int j = 0; j < topk; ++j) {
            int e = static_cast<int>((lcg(state) >> 4) % static_cast<std::uint32_t>(nexp));
            if (topk <= nexp) {
                while ([&] {
                    for (int q = 0; q < j; ++q)
                        if (used[q] == e) return true;
                    return false;
                }())
                    e = static_cast<int>((lcg(state) >> 4) % static_cast<std::uint32_t>(nexp));
            }
            used[j] = e;
            idx[static_cast<std::size_t>(j + topk * t)] = e;
            wt[static_cast<std::size_t>(j + topk * t)] = uniform(state) * 0.4F;
        }
    }
    try {
        const int64_t out_elems = static_cast<int64_t>(kHidden) * T;
        Device d_x(static_cast<std::size_t>(kHidden) * T * 2), d_i(static_cast<std::size_t>(topk) * T * 4),
            d_w(static_cast<std::size_t>(topk) * T * 4), d_b(blob.size()), d_o(out_elems * 2);
        if (cudaMemcpy(d_x.p, xq.data(), xq.size() * 2, cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(d_i.p, idx.data(), idx.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(d_w.p, wt.data(), wt.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(d_b.p, blob.data(), blob.size(), cudaMemcpyHostToDevice) != cudaSuccess) {
            check(false, tag + ": cudaMemcpy");
            return;
        }
        const infernix::Tensor XQ(d_x.p, infernix::DType::BF16, {kHidden, T});
        const infernix::Tensor I(d_i.p, infernix::DType::I32, {topk, T});
        const infernix::Tensor W(d_w.p, infernix::DType::FP32, {topk, T});
        infernix::Weight B;
        B.qtype = infernix::QType::VQ_DS41;
        B.layout = infernix::QuantLayout::VqBlob;
        B.qdata = d_b.p;
        B.payload_bytes = blob.size();
        infernix::Tensor O(d_o.p, infernix::DType::BF16, {kHidden, T});
        infernix::WorkspaceArena workspace(static_cast<std::size_t>(64) << 20);
        infernix::ops::moe_experts_vq(XQ, I, W, B, O, topk, kLimit, workspace);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            check(false, tag + ": cudaDeviceSynchronize");
            return;
        }
        std::vector<std::uint16_t> got(static_cast<std::size_t>(out_elems));
        if (cudaMemcpy(got.data(), d_o.p, got.size() * 2, cudaMemcpyDeviceToHost) != cudaSuccess) {
            check(false, tag + ": cudaMemcpy out");
            return;
        }
        const auto ref = infernix::ops::test::moe_experts_vq_oracle(xq, idx, wt, blob, topk, T,
                                                                    kLimit, kHidden, kInter);
        std::vector<double> got_d(got.size()), ref_d(ref.size());
        for (std::size_t i = 0; i < got.size(); ++i) {
            got_d[i] = infernix::ops::test::act_quant_bf16_to_float(got[i]);
            ref_d[i] = infernix::ops::test::act_quant_bf16_to_float(ref[i]);
        }
        double worst = 0.0;
        const bool ok = within_bound(got_d, ref_d, worst);
        std::fprintf(stderr, "[%s] worst ratio %.4f\n", tag.c_str(), worst);
        check(ok, tag + ": within BF16 bound (worst " + std::to_string(worst) + ")");
    } catch (const std::exception& e) {
        check(false, tag + ": " + e.what());
    }
}

void wrapper_validation() {
    Device d(64 * 1024 * 1024);
    const infernix::Tensor XQ(d.p, infernix::DType::BF16, {kHidden, 1});
    const infernix::Tensor XQbad(d.p, infernix::DType::BF16, {kHidden - 1, 1});
    const infernix::Tensor I(d.p, infernix::DType::I32, {6, 1});
    const infernix::Tensor Ibad(d.p, infernix::DType::I32, {5, 1});
    const infernix::Tensor W(d.p, infernix::DType::FP32, {6, 1});
    infernix::Weight B;
    B.qtype = infernix::QType::VQ_DS41;
    B.layout = infernix::QuantLayout::VqBlob;
    B.qdata = d.p;
    B.payload_bytes = 64;
    infernix::Tensor O(d.p, infernix::DType::BF16, {kHidden, 1});
    infernix::Tensor Obad(d.p, infernix::DType::FP32, {kHidden, 1});
    auto rejects = [&](auto&& call, const std::string& what) {
        bool threw = false;
        try {
            call();
        } catch (const std::exception&) {
            threw = true;
        }
        check(threw, "wrapper rejects " + what);
    };
    infernix::WorkspaceArena ws(1 << 20);
    rejects([&] { infernix::ops::moe_experts_vq(XQ, I, W, B, O, 0, kLimit, ws); }, "topk 0");
    rejects([&] { infernix::ops::moe_experts_vq(XQbad, I, W, B, O, 6, kLimit, ws); }, "wrong xq width");
    rejects([&] { infernix::ops::moe_experts_vq(XQ, Ibad, W, B, O, 6, kLimit, ws); }, "idx shape");
    rejects([&] { infernix::ops::moe_experts_vq(XQ, I, W, B, Obad, 6, kLimit, ws); }, "out dtype");
    rejects([&] { infernix::ops::moe_experts_vq(XQ, I, W, B, O, 6, 0.0F, ws); }, "limit 0");
}

}  // namespace

INFERNIX_OP_TEST(moe_experts_vq) {
    if (infernix::test::cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    std::uint32_t state = 0x1234567U;
    run_case(state, 2, 1, 4096, false, "topk=2 T=1 K=4096");
    run_case(state, 2, 2, 4096, false, "topk=2 T=2 K=4096");
    run_case(state, 2, 1, 8192, true, "topk=2 T=1 K=8192 plane");
    run_case(state, 2, 2, 8192, true, "topk=2 T=2 K=8192 plane");
    run_case(state, 6, 1, 4096, false, "topk=6 T=1 K=4096");
    run_case(state, 6, 5, 4096, false, "topk=6 T=5 K=4096");
    run_case(state, 6, 5, 8192, true, "topk=6 T=5 K=8192 plane");
    wrapper_validation();
    if (failures == 0) {
        std::printf("moe_experts_vq: PASS\n");
        return 0;
    }
    std::fprintf(stderr, "moe_experts_vq: %d failure(s)\n", failures);
    return 1;
}
