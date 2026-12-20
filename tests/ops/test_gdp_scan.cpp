// Independent FP64 oracle test for native V=64, K=128 Gated DeltaProduct (gdp_scan).
#include "core/device.h"
#include "core/tensor.h"
#include "infernix/ops/gdp_scan.h"
#include "ops/op_family.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace {

using infernix::DType;
using infernix::Tensor;
using infernix::ops::GdpScanConfig;

__nv_bfloat16 to_bf16(float x) { return __float2bfloat16_rn(x); }
float from_bf16(__nv_bfloat16 x) { return __bfloat162float(x); }

template <class T>
T* dev_alloc(std::size_t count) {
    T* ptr = nullptr;
    if (cudaMalloc(&ptr, count * sizeof(T)) != cudaSuccess) {
        std::fprintf(stderr, "cudaMalloc failed\n");
        std::exit(1);
    }
    return ptr;
}

template <class T>
void dev_upload(T* dst, const std::vector<T>& src) {
    if (cudaMemcpy(dst, src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice) != cudaSuccess) {
        std::fprintf(stderr, "H2D failed\n");
        std::exit(1);
    }
}

template <class T>
std::vector<T> dev_download(const T* src, std::size_t count) {
    std::vector<T> out(count);
    if (cudaMemcpy(out.data(), src, count * sizeof(T), cudaMemcpyDeviceToHost) != cudaSuccess) {
        std::fprintf(stderr, "D2H failed\n");
        std::exit(1);
    }
    return out;
}

double softplus64(double x) {
    if (x > 20.0) return x;
    return std::log1p(std::exp(x));
}

void run_case(int tokens, int kept, bool has_lb) {
    constexpr int kHeads = 24;
    constexpr int kK     = 128;
    constexpr int kV     = 64;
    constexpr int kH     = 3;
    const float q_scale  = 1.0F / std::sqrt(static_cast<float>(kK));
    const float lb       = -4.0F;

    GdpScanConfig cfg;
    cfg.heads                 = kHeads;
    cfg.key_dim               = kK;
    cfg.value_dim             = kV;
    cfg.householder           = kH;
    cfg.decay_lower_bound     = lb;
    cfg.has_decay_lower_bound = has_lb;
    cfg.q_scale               = q_scale;

    std::mt19937 rng(42 + tokens * 13 + kept);
    std::normal_distribution<float> nd(0.0F, 0.35F);

    std::vector<__nv_bfloat16> h_q(static_cast<std::size_t>(kK) * kHeads * tokens);
    std::vector<__nv_bfloat16> h_k(static_cast<std::size_t>(kK) * kHeads * kH * tokens);
    std::vector<__nv_bfloat16> h_v(static_cast<std::size_t>(kV) * kHeads * kH * tokens);
    std::vector<__nv_bfloat16> h_a(static_cast<std::size_t>(kHeads) * tokens);
    std::vector<__nv_bfloat16> h_b(static_cast<std::size_t>(kHeads) * kH * tokens);
    std::vector<__nv_bfloat16> h_alog(kHeads), h_dt(kHeads);
    std::vector<float> h_s0(static_cast<std::size_t>(kK) * kV * kHeads);

    for (auto& x : h_q) x = to_bf16(nd(rng));
    for (auto& x : h_k) x = to_bf16(nd(rng));
    for (auto& x : h_v) x = to_bf16(nd(rng));
    for (auto& x : h_a) x = to_bf16(nd(rng));
    for (auto& x : h_b) x = to_bf16(nd(rng));
    for (auto& x : h_alog) x = to_bf16(-1.5F + 0.2F * nd(rng));
    for (auto& x : h_dt) x = to_bf16(0.5F * nd(rng));
    for (auto& x : h_s0) x = nd(rng) * 0.2F;

    // Independent FP64 oracle.
    std::vector<double> ref_s(h_s0.begin(), h_s0.end());
    std::vector<double> ref_s_kept;
    std::vector<double> ref_out(static_cast<std::size_t>(kV) * kHeads * tokens, 0.0);

    for (int t = 0; t < tokens; ++t) {
        for (int h = 0; h < kHeads; ++h) {
            const double x = static_cast<double>(from_bf16(h_a[t * kHeads + h])) +
                             static_cast<double>(from_bf16(h_dt[h]));
            double g = -std::exp(static_cast<double>(from_bf16(h_alog[h]))) * softplus64(x);
            if (has_lb && g < static_cast<double>(lb)) g = static_cast<double>(lb);
            const double decay = std::exp(g);

            for (int v = 0; v < kV; ++v) {
                double* srow = ref_s.data() + (static_cast<std::size_t>(h) * kV + v) * kK;
                for (int i = 0; i < kK; ++i) srow[i] *= decay;
            }
            for (int j = 0; j < kH; ++j) {
                const int hv = t * kHeads * kH + h * kH + j;
                double kvec[kK];
                double ss = 0.0;
                for (int i = 0; i < kK; ++i) {
                    const double val = static_cast<double>(from_bf16(h_k[hv * kK + i]));
                    kvec[i] = val;
                    ss += val * val;
                }
                const double inv = 1.0 / std::sqrt(ss + 1.0e-6);
                for (int i = 0; i < kK; ++i) kvec[i] *= inv;
                const double beta =
                    1.0 / (1.0 + std::exp(-static_cast<double>(from_bf16(h_b[hv]))));
                for (int v = 0; v < kV; ++v) {
                    double* srow = ref_s.data() + (static_cast<std::size_t>(h) * kV + v) * kK;
                    double dot = 0.0;
                    for (int i = 0; i < kK; ++i) dot += srow[i] * kvec[i];
                    const double vt = static_cast<double>(from_bf16(h_v[hv * kV + v]));
                    const double delta = beta * (vt - dot);
                    for (int i = 0; i < kK; ++i) srow[i] += delta * kvec[i];
                }
            }
            double qvec[kK];
            double qss = 0.0;
            for (int i = 0; i < kK; ++i) {
                const double val = static_cast<double>(from_bf16(h_q[(t * kHeads + h) * kK + i]));
                qvec[i] = val;
                qss += val * val;
            }
            const double qinv = 1.0 / std::sqrt(qss + 1.0e-6);
            for (int i = 0; i < kK; ++i) qvec[i] *= qinv;
            for (int v = 0; v < kV; ++v) {
                const double* srow = ref_s.data() + (static_cast<std::size_t>(h) * kV + v) * kK;
                double od = 0.0;
                for (int i = 0; i < kK; ++i) od += srow[i] * qvec[i];
                ref_out[(t * kHeads + h) * kV + v] = od * static_cast<double>(q_scale);
            }
        }
        if (t + 1 == kept) { ref_s_kept = ref_s; }
    }

    auto* d_q     = dev_alloc<__nv_bfloat16>(h_q.size());
    auto* d_k     = dev_alloc<__nv_bfloat16>(h_k.size());
    auto* d_v     = dev_alloc<__nv_bfloat16>(h_v.size());
    auto* d_a     = dev_alloc<__nv_bfloat16>(h_a.size());
    auto* d_b     = dev_alloc<__nv_bfloat16>(h_b.size());
    auto* d_alog  = dev_alloc<__nv_bfloat16>(h_alog.size());
    auto* d_dt    = dev_alloc<__nv_bfloat16>(h_dt.size());
    auto* d_s0    = dev_alloc<float>(h_s0.size());
    auto* d_s1    = dev_alloc<float>(h_s0.size());
    auto* d_s_rep = dev_alloc<float>(h_s0.size());
    auto* d_qn    = dev_alloc<float>(h_q.size());
    auto* d_kn    = dev_alloc<float>(h_k.size());
    auto* d_decay = dev_alloc<float>(h_a.size());
    auto* d_beta  = dev_alloc<float>(h_b.size());
    auto* d_out   = dev_alloc<__nv_bfloat16>(ref_out.size());
    auto* d_ptrs  = dev_alloc<std::uint64_t>(1);

    dev_upload(d_q, h_q);
    dev_upload(d_k, h_k);
    dev_upload(d_v, h_v);
    dev_upload(d_a, h_a);
    dev_upload(d_b, h_b);
    dev_upload(d_alog, h_alog);
    dev_upload(d_dt, h_dt);
    dev_upload(d_s0, h_s0);
    dev_upload(d_s_rep, h_s0);
    std::vector<std::uint64_t> ptr_vec{reinterpret_cast<std::uint64_t>(d_s_rep)};
    dev_upload(d_ptrs, ptr_vec);

    Tensor qc(d_q, DType::BF16, {kK, kHeads, tokens});
    Tensor kc(d_k, DType::BF16, {kK, kHeads * kH, tokens});
    Tensor vc(d_v, DType::BF16, {kV, kHeads * kH, tokens});
    Tensor ta(d_a, DType::BF16, {kHeads, tokens});
    Tensor tb(d_b, DType::BF16, {kHeads * kH, tokens});
    Tensor talog(d_alog, DType::BF16, {kHeads});
    Tensor tdt(d_dt, DType::BF16, {kHeads});
    Tensor tqn(d_qn, DType::FP32, {kK, kHeads, tokens});
    Tensor tkn(d_kn, DType::FP32, {kK, kHeads * kH, tokens});
    Tensor tdecay(d_decay, DType::FP32, {kHeads, tokens});
    Tensor tbeta(d_beta, DType::FP32, {kHeads * kH, tokens});
    Tensor ts0(d_s0, DType::FP32, {kK, kV, kHeads});
    Tensor ts1(d_s1, DType::FP32, {kK, kV, kHeads});
    Tensor tout(d_out, DType::BF16, {kV, kHeads, tokens});

    infernix::ops::gdp_prepare_native(cfg, qc, kc, ta, tb, talog, tdt, tqn, tkn, tdecay, tbeta);
    infernix::ops::gdp_scan_native(cfg, tqn, tkn, vc, tdecay, tbeta, ts0, ts1, &tout);
    infernix::ops::gdp_commit_multilayer(cfg, 1, kept, tokens, d_kn, d_v, d_decay, d_beta, d_ptrs);
    if (cudaDeviceSynchronize() != cudaSuccess) {
        std::fprintf(stderr, "CUDA sync failed\n");
        std::exit(1);
    }

    auto got_out = dev_download(d_out, ref_out.size());
    auto got_s1  = dev_download(d_s1, ref_s.size());
    auto got_rep = dev_download(d_s_rep, ref_s.size());

    double max_out_err = 0.0;
    for (std::size_t i = 0; i < ref_out.size(); ++i) {
        const double e = std::abs(static_cast<double>(from_bf16(got_out[i])) - ref_out[i]);
        if (e > max_out_err) max_out_err = e;
    }
    double max_s_err = 0.0;
    for (std::size_t i = 0; i < ref_s.size(); ++i) {
        const double e = std::abs(static_cast<double>(got_s1[i]) - ref_s[i]);
        if (e > max_s_err) max_s_err = e;
    }
    double max_rep_err = 0.0;
    for (std::size_t i = 0; i < ref_s_kept.size(); ++i) {
        const double e = std::abs(static_cast<double>(got_rep[i]) - ref_s_kept[i]);
        if (e > max_rep_err) max_rep_err = e;
    }

    std::printf("T=%d kept=%d lb=%d  max_out_err=%.3e  max_s_err=%.3e  max_rep_err=%.3e\n", tokens,
                kept, has_lb ? 1 : 0, max_out_err, max_s_err, max_rep_err);
    if (max_out_err > 5.0e-3 || max_s_err > 1.0e-5 || max_rep_err > 1.0e-5) {
        std::fprintf(stderr, "FAIL\n");
        std::exit(1);
    }

    cudaFree(d_q);
    cudaFree(d_k);
    cudaFree(d_v);
    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_alog);
    cudaFree(d_dt);
    cudaFree(d_s0);
    cudaFree(d_s1);
    cudaFree(d_s_rep);
    cudaFree(d_qn);
    cudaFree(d_kn);
    cudaFree(d_decay);
    cudaFree(d_beta);
    cudaFree(d_out);
    cudaFree(d_ptrs);
}

} // namespace

INFERNIX_OP_TEST(gdp_scan) {
    run_case(1, 1, false);
    run_case(5, 3, false);
    run_case(8, 5, true);
    run_case(16, 7, false);
    run_case(64, 7, false);
    std::printf("PASS: test_gdp_scan\n");
    return 0;
}
