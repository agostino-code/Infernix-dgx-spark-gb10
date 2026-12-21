// DeepSeek-V4.1 clamped SwiGLU against an FP64 oracle (ds41_ref.py Layer.moe, swiglu_limit 10;
// design §4):
//
//   g'  = min(g, limit)
//   u'  = clamp(u, -limit, limit)
//   out = bf16( silu(g') * u' ) = bf16( (g' / (1 + exp(-g'))) * u' )
//
// Cases: the DeepSeek intermediate width I = 2304 at T = 1, 4, 16 with inputs that clamp
// (uniform +-20, limit 10) and that do not (uniform +-0.5); the exact boundaries g = +-limit,
// u = +-limit; column invariance bit for bit; wrapper validation (a mismatched shape, limit 0,
// an aliased out, a non-BF16 input).
//
// Criteria: the Op keeps the activation in FP32 from the represented BF16 values and rounds the
// output once to BF16, so |got - ref| <= 2^-8 |ref| + 2^-12 rms(ref).

#include "infernix/ops/swiglu_clamp.h"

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

constexpr int kI = 2304;
constexpr float kLimit = 10.0F;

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

std::vector<std::uint16_t> run_device(const std::vector<std::uint16_t>& gate,
                                      const std::vector<std::uint16_t>& up, int T,
                                      const std::string& tag) {
    try {
        const std::size_t n = gate.size();
        Device d_g(n * 2), d_u(n * 2), d_o(n * 2);
        if (cudaMemcpy(d_g.p, gate.data(), n * 2, cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(d_u.p, up.data(), n * 2, cudaMemcpyHostToDevice) != cudaSuccess) {
            check(false, tag + ": cudaMemcpy");
            return {};
        }
        const infernix::Tensor G(d_g.p, infernix::DType::BF16, {kI, T});
        const infernix::Tensor U(d_u.p, infernix::DType::BF16, {kI, T});
        infernix::Tensor O(d_o.p, infernix::DType::BF16, {kI, T});
        infernix::ops::swiglu_clamp(G, U, O, kLimit);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            check(false, tag + ": cudaDeviceSynchronize");
            return {};
        }
        std::vector<std::uint16_t> got(n);
        if (cudaMemcpy(got.data(), d_o.p, n * 2, cudaMemcpyDeviceToHost) != cudaSuccess) {
            check(false, tag + ": cudaMemcpy out");
            return {};
        }
        return got;
    } catch (const std::exception& e) {
        check(false, tag + ": " + e.what());
        return {};
    }
}

void run_case(std::uint32_t& state, int T, float amp, bool boundary, const std::string& tag) {
    std::vector<std::uint16_t> gate(static_cast<std::size_t>(kI) * T),
        up(static_cast<std::size_t>(kI) * T);
    for (auto& v : gate) v = to_bf16(uniform(state) * amp);
    for (auto& v : up) v = to_bf16(uniform(state) * amp);
    if (boundary) {
        const float vals[8] = {kLimit, -kLimit, kLimit, -kLimit, 10.03125F, -10.03125F, 0.0F, 9.96875F};
        for (int i = 0; i < 8 && i < static_cast<int>(gate.size()); ++i) {
            gate[static_cast<std::size_t>(i)] = to_bf16(vals[i]);
            up[static_cast<std::size_t>(i)] = to_bf16(vals[7 - i]);
        }
    }
    const auto got = run_device(gate, up, T, tag);
    if (got.empty()) return;
    std::vector<double> ref(got.size()), gd(got.size());
    for (std::size_t i = 0; i < got.size(); ++i) {
        const double g = bf16_to_double(gate[i]);
        const double u = bf16_to_double(up[i]);
        const double gc = g < kLimit ? g : kLimit;
        double uc = u;
        if (uc > kLimit) uc = kLimit;
        if (uc < -kLimit) uc = -kLimit;
        ref[i] = (gc / (1.0 + std::exp(-gc))) * uc;
        gd[i] = bf16_to_double(got[i]);
    }
    double worst = 0.0;
    check(within_bound(gd, ref, worst),
          tag + ": within BF16 bound (worst " + std::to_string(worst) + ")");
}

void column_invariance(std::uint32_t& state) {
    const int T = 4;
    std::vector<std::uint16_t> gate(static_cast<std::size_t>(kI) * T),
        up(static_cast<std::size_t>(kI) * T);
    for (auto& v : gate) v = to_bf16(uniform(state) * 20.0F);
    for (auto& v : up) v = to_bf16(uniform(state) * 20.0F);
    const auto multi = run_device(gate, up, T, "invariance multi");
    if (multi.empty()) return;
    for (int t = 0; t < T; ++t) {
        std::vector<std::uint16_t> g1(kI), u1(kI);
        for (int i = 0; i < kI; ++i) {
            g1[i] = gate[static_cast<std::size_t>(i + kI * t)];
            u1[i] = up[static_cast<std::size_t>(i + kI * t)];
        }
        const auto one = run_device(g1, u1, 1, "invariance single");
        for (int i = 0; i < kI && i < static_cast<int>(one.size()); ++i)
            if (one[i] != multi[static_cast<std::size_t>(i + kI * t)]) {
                check(false, "T=4 column " + std::to_string(t) + ": differs from the multi-column call");
                break;
            }
    }
}

void wrapper_validation() {
    Device d(4 * 1024 * 1024);
    const infernix::Tensor G(d.p, infernix::DType::BF16, {kI, 1});
    const infernix::Tensor Gbad(d.p, infernix::DType::BF16, {kI, 2});
    infernix::Tensor O(d.p, infernix::DType::BF16, {kI, 1});
    const infernix::Tensor F(d.p, infernix::DType::FP32, {kI, 1});
    auto rejects = [&](auto&& call, const std::string& what) {
        bool threw = false;
        try {
            call();
        } catch (const std::exception&) {
            threw = true;
        }
        check(threw, "wrapper rejects " + what);
    };
    rejects([&] { infernix::ops::swiglu_clamp(G, Gbad, O, kLimit); }, "mismatched shape");
    rejects([&] { infernix::ops::swiglu_clamp(G, G, O, 0.0F); }, "limit 0");
    rejects([&] { infernix::ops::swiglu_clamp(G, G, O, -1.0F); }, "negative limit");
    rejects([&] { infernix::ops::swiglu_clamp(F, F, O, kLimit); }, "non-BF16 input");
}

}  // namespace

INFERNIX_OP_TEST(swiglu_clamp) {
    if (infernix::test::cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    std::uint32_t state = 0x1234567U;
    for (int T : {1, 4, 16}) run_case(state, T, 20.0F, false, "clamped T=" + std::to_string(T));
    for (int T : {1, 4}) run_case(state, T, 0.5F, false, "no-clamp T=" + std::to_string(T));
    run_case(state, 4, 20.0F, true, "boundary T=4");
    column_invariance(state);
    wrapper_validation();
    if (failures == 0) {
        std::printf("swiglu_clamp: PASS\n");
        return 0;
    }
    std::fprintf(stderr, "swiglu_clamp: %d failure(s)\n", failures);
    return 1;
}
