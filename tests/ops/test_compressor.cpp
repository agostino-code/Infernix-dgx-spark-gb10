// DeepSeek-V4.1 compressed-KV compressor against an FP64 oracle (ds41_ref.py
// `Layer.compressor`; design §4):
//
//   ratio 1:  z[d, t]   = sum_k wkv[d, k] * x[k, t]
//             out[d, t] = norm[d] * z[d, t] * rsqrt(mean_d z[d, t]^2 + eps)
//   ratio 2:  z_kv[d, t] = sum_k wkv[d, k] * x[k, t];  z_sc[d, t] = sum_k wgate[d, k] * x[k, t]
//             sm[i, d]   = softmax_i(z_sc[d, g*2 + i])            // per feature d
//             z[d, g]    = sum_i sm[i, d] * z_kv[d, g*2 + i]
//             out[d, g]  = norm[d] * z[d, g] * rsqrt(mean_d z[d, g]^2 + eps)
//
// Cases: the real geometry (K = 5120, 512 features, eps = 1e-20): ratio 1 at s = 1, 4, 16, 64
// and ratio 2 at s = 2, 4, 16, 64; a saturated gate case (large wgate, s = 4 ratio 2); a zero
// input (the eps floor); column invariance bit for bit (each output column of a multi-column call
// equals the same column called alone, ratio 1 and 2); wrapper validation (ratio 3, s not a
// multiple of ratio, a missing gate at ratio 2, a wrong out shape).
//
// Criteria: the compressor is FP32 end to end (BF16 inputs widened to FP32 dot products, FP32
// mean square and norm) and rounds its output once to BF16, so the BF16 storage-rounding
// criterion applies: |got - ref| <= 2^-8 |ref| + 2^-12 rms(ref).

#include "infernix/ops/compressor.h"
#include "compressor_oracle.h"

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

constexpr int kK = 5120;
constexpr int kN = 512;
constexpr float kEps = 1e-20F;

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
    for (std::size_t i = 0; i < b.size(); ++i) d[i] = infernix::ops::test::compressor_bf16_to_double(b[i]);
    return d;
}

// One compressor call at `s` tokens and `ratio`, compared with the oracle.
void run_case(std::uint32_t& state, int ratio, int s, float weight_amp, bool zero_x,
              const std::string& tag) {
    const std::size_t xs = static_cast<std::size_t>(kK) * s;
    const std::size_t ws = static_cast<std::size_t>(kK) * kN;
    std::vector<std::uint16_t> x(xs);
    if (zero_x) {
        for (auto& v : x) v = to_bf16(0.0F);
    } else {
        for (auto& v : x) v = to_bf16(uniform(state) * 0.5F);
    }
    std::vector<std::uint16_t> wkv(ws), wgate(ratio == 2 ? ws : 0);
    for (auto& v : wkv) v = to_bf16(uniform(state) * weight_amp);
    for (auto& v : wgate) v = to_bf16(uniform(state) * weight_amp);
    std::vector<std::uint16_t> norm_bits(kN);
    for (auto& v : norm_bits) v = to_bf16(1.0F + uniform(state) * 0.5F);
    std::vector<float> norm(kN);
    for (std::size_t i = 0; i < norm_bits.size(); ++i) {
        const std::uint32_t b = static_cast<std::uint32_t>(norm_bits[i]) << 16;
        std::memcpy(&norm[i], &b, 4);
    }

    const std::vector<std::uint16_t>* gate_ptr = ratio == 2 ? &wgate : nullptr;
    const auto ref = infernix::ops::test::compressor_oracle(x, wkv, gate_ptr, norm, kK, s, ratio, kEps);

    try {
        Device d_x(xs * 2), d_w(ws * 2), d_g(wgate.size() * 2), d_n(static_cast<std::size_t>(kN) * 2),
            d_o(static_cast<std::size_t>(kN) * (s / ratio) * 2);
        if (cudaMemcpy(d_x.p, x.data(), xs * 2, cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(d_w.p, wkv.data(), ws * 2, cudaMemcpyHostToDevice) != cudaSuccess ||
            (ratio == 2 && cudaMemcpy(d_g.p, wgate.data(), ws * 2, cudaMemcpyHostToDevice) != cudaSuccess) ||
            cudaMemcpy(d_n.p, norm_bits.data(), static_cast<std::size_t>(kN) * 2, cudaMemcpyHostToDevice) !=
                cudaSuccess) {
            check(false, tag + ": cudaMemcpy");
            return;
        }
        const infernix::Tensor X(d_x.p, infernix::DType::BF16, {kK, s});
        const infernix::Tensor W(d_w.p, infernix::DType::BF16, {kK, kN});
        const infernix::Tensor G(d_g.p, infernix::DType::BF16, {kK, kN});
        const infernix::Tensor N(d_n.p, infernix::DType::BF16, {kN, 1});
        infernix::Tensor O(d_o.p, infernix::DType::BF16, {kN, s / ratio});
        infernix::WorkspaceArena workspace(static_cast<std::size_t>(16) << 20);
        infernix::ops::compressor(X, W, ratio == 2 ? &G : nullptr, N, O, ratio, kEps, workspace);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            check(false, tag + ": cudaDeviceSynchronize");
            return;
        }
        std::vector<std::uint16_t> got_bits(static_cast<std::size_t>(kN) * (s / ratio));
        if (cudaMemcpy(got_bits.data(), d_o.p, got_bits.size() * 2, cudaMemcpyDeviceToHost) != cudaSuccess) {
            check(false, tag + ": cudaMemcpy out");
            return;
        }
        const auto got = decode(got_bits);
        double worst = 0.0;
        check(within_bound(got, ref, worst),
              tag + ": within BF16 bound (worst " + std::to_string(worst) + ")");

        // Column invariance: one output column (ratio tokens) equals the same column alone.
        if (s > ratio) {
            for (int g = 0; g < s / ratio; ++g) {
                std::vector<std::uint16_t> x_col(static_cast<std::size_t>(kK) * ratio);
                for (int j = 0; j < ratio; ++j)
                    for (int i = 0; i < kK; ++i)
                        x_col[static_cast<std::size_t>(j) * kK + i] =
                            x[static_cast<std::size_t>(g * ratio + j) * kK + i];
                Device dc_x(x_col.size() * 2), dc_o(static_cast<std::size_t>(kN) * 2);
                if (cudaMemcpy(dc_x.p, x_col.data(), x_col.size() * 2, cudaMemcpyHostToDevice) !=
                    cudaSuccess) {
                    check(false, tag + ": column copy");
                    continue;
                }
                const infernix::Tensor Xc(dc_x.p, infernix::DType::BF16, {kK, ratio});
                infernix::Tensor Oc(dc_o.p, infernix::DType::BF16, {kN, 1});
                infernix::ops::compressor(Xc, W, ratio == 2 ? &G : nullptr, N, Oc, ratio, kEps, workspace);
                if (cudaDeviceSynchronize() != cudaSuccess) {
                    check(false, tag + ": column sync");
                    continue;
                }
                std::vector<std::uint16_t> col(kN);
                if (cudaMemcpy(col.data(), dc_o.p, kN * 2, cudaMemcpyDeviceToHost) != cudaSuccess)
                    continue;
                for (int d = 0; d < kN; ++d) {
                    if (col[static_cast<std::size_t>(d)] !=
                        got_bits[static_cast<std::size_t>(g) * kN + static_cast<std::size_t>(d)]) {
                        check(false, tag + ": column " + std::to_string(g) +
                                         " differs from the multi-column call");
                        break;
                    }
                }
            }
        }
    } catch (const std::exception& e) {
        check(false, tag + ": " + e.what());
    }
}

void wrapper_validation() {
    Device dx(static_cast<std::size_t>(kK) * 4 * 2), dw(static_cast<std::size_t>(kK) * kN * 2),
        dn(static_cast<std::size_t>(kN) * 4), dout(static_cast<std::size_t>(kN) * 2 * 2);
    const infernix::Tensor X(dx.p, infernix::DType::BF16, {kK, 4});
    const infernix::Tensor W(dw.p, infernix::DType::BF16, {kK, kN});
    const infernix::Tensor N(dn.p, infernix::DType::FP32, {kN, 1});
    infernix::Tensor O(dout.p, infernix::DType::BF16, {kN, 2});
    auto rejects = [&](auto&& call, const std::string& what) {
        bool threw = false;
        try {
            call();
        } catch (const std::exception&) {
            threw = true;
        }
        check(threw, "wrapper rejects " + what);
    };
    infernix::WorkspaceArena workspace(static_cast<std::size_t>(16) << 20);
    rejects([&] { infernix::ops::compressor(X, W, nullptr, N, O, 3, 1e-20F, workspace); }, "ratio 3");
    rejects([&] { infernix::ops::compressor(X, W, nullptr, N, O, 2, 1e-20F, workspace); }, "ratio 2 without a gate");
    const infernix::Tensor X3(dx.p, infernix::DType::BF16, {kK, 3});
    rejects([&] { infernix::ops::compressor(X3, W, nullptr, N, O, 2, 1e-20F, workspace); }, "s not a multiple of ratio");
    infernix::Tensor Obad(dout.p, infernix::DType::BF16, {kN, 1});
    rejects([&] { infernix::ops::compressor(X, W, nullptr, N, Obad, 1, 1e-20F, workspace); }, "wrong out shape");
}

}  // namespace

INFERNIX_OP_TEST(compressor) {
    if (infernix::test::cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    std::uint32_t state = 0x1234567U;
    for (int s : {1, 4, 16, 64}) run_case(state, 1, s, 0.03F, false, "ratio1 s=" + std::to_string(s));
    for (int s : {2, 4, 16, 64}) run_case(state, 2, s, 0.03F, false, "ratio2 s=" + std::to_string(s));
    run_case(state, 2, 4, 0.5F, false, "ratio2 saturated");
    run_case(state, 1, 4, 0.03F, true, "ratio1 zero");
    run_case(state, 2, 4, 0.03F, true, "ratio2 zero");
    wrapper_validation();
    if (failures == 0) {
        std::printf("compressor: PASS\n");
        return 0;
    }
    std::fprintf(stderr, "compressor: %d failure(s)\n", failures);
    return 1;
}
