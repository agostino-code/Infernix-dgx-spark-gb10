// DeepSeek-V4.1 interleaved RoPE against an FP64 oracle (ds41_ref.py freqs_cis + rope_;
// design §4): the last rotary_dim dims of each head are rotated as (even, odd) pairs, plain
// theta or the compressed-layer YaRN (theta 160000, factor 16 over 65536), forward or inverse.
//
// Cases: the attention geometry head_dim 512, heads 64, rotary_dim 64 at T = 1, 4, 8, 16 plain
// (theta 10000, no YaRN); the compressed-layer YaRN at T = 8; the inverse (conjugate) at T = 4;
// the single-head geometry (heads 1, the KV / compressed latent) at T = 4; positions with an
// offset (8192+ with the YaRN) to exercise the ramp; the unrotated dimensions bit-exact; wrapper
// validation (odd rotary_dim, rotary_dim > head_dim, factor < 1, theta 0, a bad positions shape).
//
// Criteria: the rotation is FP32 from the represented BF16 values with FP64-computed angles and
// rounds the rotated values once to BF16, so |got - ref| <= 2^-8 |ref| + 2^-12 rms(ref) on the
// rotated dimensions; the unrotated dimensions are compared bit for bit with the input.

#include "infernix/ops/rope_interleaved.h"
#include "rope_interleaved_oracle.h"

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
#include <limits>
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

void run_case(std::uint32_t& state, int head_dim, int heads, int columns, int rotary_dim,
              float theta, float factor, int orig, float beta_fast, float beta_slow,
              bool inverse, bool offset_positions, const std::string& tag) {
    const std::size_t n = static_cast<std::size_t>(head_dim) * heads * columns;
    std::vector<std::uint16_t> x(n);
    for (auto& v : x) v = to_bf16(uniform(state) * 0.5F);
    std::vector<int> positions(columns);
    for (int t = 0; t < columns; ++t) positions[t] = (offset_positions ? 8192 : 0) + t;
    const auto ref = infernix::ops::test::rope_interleaved_oracle(
        x, positions, head_dim, heads, columns, rotary_dim, theta, factor, orig, beta_fast,
        beta_slow, inverse);
    try {
        Device d_x(n * 2), d_p(static_cast<std::size_t>(columns) * 4);
        if (cudaMemcpy(d_x.p, x.data(), n * 2, cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(d_p.p, positions.data(), static_cast<std::size_t>(columns) * 4,
                       cudaMemcpyHostToDevice) != cudaSuccess) {
            check(false, tag + ": cudaMemcpy");
            return;
        }
        infernix::Tensor X(d_x.p, infernix::DType::BF16, {head_dim, heads, columns});
        const infernix::Tensor P(d_p.p, infernix::DType::I32, {columns});
        infernix::ops::rope_interleaved(P, X, head_dim, heads, rotary_dim, theta, factor, orig,
                                        beta_fast, beta_slow, inverse);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            check(false, tag + ": cudaDeviceSynchronize");
            return;
        }
        std::vector<std::uint16_t> got_bits(n);
        if (cudaMemcpy(got_bits.data(), d_x.p, n * 2, cudaMemcpyDeviceToHost) != cudaSuccess) {
            check(false, tag + ": cudaMemcpy out");
            return;
        }
        // Unrotated dims: bit-exact with the input.
        std::size_t bad_unrot = 0;
        const int d_rot0 = head_dim - rotary_dim;
        for (int t = 0; t < columns; ++t)
            for (int h = 0; h < heads; ++h)
                for (int d = 0; d < d_rot0; ++d) {
                    const std::size_t i = static_cast<std::size_t>(d) +
                                          static_cast<std::size_t>(head_dim) *
                                              (static_cast<std::size_t>(h) +
                                               static_cast<std::size_t>(heads) * t);
                    if (got_bits[i] != x[i]) ++bad_unrot;
                }
        check(bad_unrot == 0, tag + ": unrotated dims unchanged (" + std::to_string(bad_unrot) +
                                  " differing)");
        // Rotated dims: FP64 oracle bound.
        std::vector<double> got, rref;
        for (int t = 0; t < columns; ++t)
            for (int h = 0; h < heads; ++h)
                for (int d = d_rot0; d < head_dim; ++d) {
                    const std::size_t i = static_cast<std::size_t>(d) +
                                          static_cast<std::size_t>(head_dim) *
                                              (static_cast<std::size_t>(h) +
                                               static_cast<std::size_t>(heads) * t);
                    got.push_back(infernix::ops::test::rope_interleaved_bf16_to_double(got_bits[i]));
                    rref.push_back(ref[i]);
                }
        double worst = 0.0;
        check(within_bound(got, rref, worst),
              tag + ": rotated dims within BF16 bound (worst " + std::to_string(worst) + ")");
    } catch (const std::exception& e) {
        check(false, tag + ": " + e.what());
    }
}

void wrapper_validation() {
    Device d(512 * 64 * 4 * 2), dp(4 * 4);
    infernix::Tensor X(d.p, infernix::DType::BF16, {512, 64, 4});
    const infernix::Tensor P(dp.p, infernix::DType::I32, {4});
    const infernix::Tensor Pbad(dp.p, infernix::DType::FP32, {4});
    auto rejects = [&](auto&& call, const std::string& what) {
        bool threw = false;
        try {
            call();
        } catch (const std::exception&) {
            threw = true;
        }
        check(threw, "wrapper rejects " + what);
    };
    rejects([&] { infernix::ops::rope_interleaved(P, X, 512, 64, 63, 10000.0F, 1.0F, 0, 32.0F, 1.0F, false); }, "odd rotary_dim");
    rejects([&] { infernix::ops::rope_interleaved(P, X, 512, 64, 514, 10000.0F, 1.0F, 0, 32.0F, 1.0F, false); }, "rotary_dim > head_dim");
    rejects([&] { infernix::ops::rope_interleaved(P, X, 512, 64, 64, 10000.0F, 0.5F, 0, 32.0F, 1.0F, false); }, "factor < 1");
    rejects([&] { infernix::ops::rope_interleaved(P, X, 512, 64, 64, 0.0F, 1.0F, 0, 32.0F, 1.0F, false); }, "theta 0");
    rejects([&] { infernix::ops::rope_interleaved(Pbad, X, 512, 64, 64, 10000.0F, 1.0F, 0, 32.0F, 1.0F, false); }, "positions dtype");
}

}  // namespace

INFERNIX_OP_TEST(rope_interleaved) {
    if (infernix::test::cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    std::uint32_t state = 0x1234567U;
    for (int T : {1, 4, 8, 16})
        run_case(state, 512, 64, T, 64, 10000.0F, 1.0F, 0, 32.0F, 1.0F, false, false,
                 "plain T=" + std::to_string(T));
    run_case(state, 512, 64, 8, 64, 160000.0F, 16.0F, 65536, 32.0F, 1.0F, false, false, "yarn T=8");
    run_case(state, 512, 64, 4, 64, 10000.0F, 1.0F, 0, 32.0F, 1.0F, true, false, "inverse T=4");
    run_case(state, 512, 1, 4, 64, 10000.0F, 1.0F, 0, 32.0F, 1.0F, false, false, "heads=1 T=4");
    run_case(state, 512, 64, 4, 64, 160000.0F, 16.0F, 65536, 32.0F, 1.0F, false, true, "yarn offset T=4");
    wrapper_validation();
    if (failures == 0) {
        std::printf("rope_interleaved: PASS\n");
        return 0;
    }
    std::fprintf(stderr, "rope_interleaved: %d failure(s)\n", failures);
    return 1;
}
