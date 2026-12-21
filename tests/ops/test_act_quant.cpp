// DeepSeek-V4.1 MX8 activation quantization against an exact oracle (ds41_ref.py `act_quant`):
//
//   amax = max(|x|) over the 32-feature block, clamped min 1e-4 (FP32)
//   s    = pow2_ceil(amax / 448)                     // smallest power of two >= amax / 448
//   y    = E4M3(clamp(x / s, -448, 448), nearest-even) * s, then BF16 (nearest-even)
//
// Cases: K = 20,480 (the mHC width) at T = 1, 4, 8, 16, 64 with uniform inputs; all-zero blocks (the
// amax clamp and the 1e-4 floor); E4M3 tie values (midpoints of adjacent grid values, s = 1); the
// power-of-two scale boundary (amax such that amax/448 is exactly a power of two, and its BF16
// neighbours above and below); the in-place call (out aliases x); column invariance bit for bit;
// the wrapper rejects block != 32, a K that is not a multiple of the block, a non-BF16 input and a
// mismatched output.
//
// Criteria: the transform is exact (E4M3 grid, power-of-two scale, one BF16 output rounding), so
// the output is compared bit for bit with the oracle.

#include "infernix/ops/act_quant.h"
#include "act_quant_oracle.h"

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

constexpr int kBlock = 32;
constexpr int kK = 20480;  // 4 * 5120, the deepseek head width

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

// Run the Op on host data and compare every output bit with the oracle.
void run_bits(std::vector<std::uint16_t>& got, const std::vector<std::uint16_t>& x, int cols,
              const std::string& tag, bool inplace = false) {
    const std::size_t n = x.size();
    try {
        Device d_x(n * 2), d_o(n * 2);
        if (cudaMemcpy(d_x.p, x.data(), n * 2, cudaMemcpyHostToDevice) != cudaSuccess)
            throw std::runtime_error("cudaMemcpy x");
        const infernix::Tensor X(d_x.p, infernix::DType::BF16, {kK, cols});
        infernix::Tensor O = inplace ? infernix::Tensor(d_x.p, infernix::DType::BF16, {kK, cols})
                                     : infernix::Tensor(d_o.p, infernix::DType::BF16, {kK, cols});
        infernix::ops::act_quant(X, O, kBlock);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            check(false, tag + ": cudaDeviceSynchronize");
            return;
        }
        got.assign(n, 0);
        if (cudaMemcpy(got.data(), O.data, n * 2, cudaMemcpyDeviceToHost) != cudaSuccess)
            throw std::runtime_error("cudaMemcpy out");
    } catch (const std::exception& e) {
        check(false, tag + ": " + e.what());
        got.clear();
        return;
    }
    const std::vector<std::uint16_t> ref = infernix::ops::test::act_quant_oracle(x, kK, cols, kBlock);
    std::size_t bad = 0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        if (got[i] != ref[i]) {
            if (bad < 4)
                std::fprintf(stderr, "  %s: element %zu got 0x%04x ref 0x%04x\n", tag.c_str(), i,
                             static_cast<unsigned>(got[i]), static_cast<unsigned>(ref[i]));
            ++bad;
        }
    }
    check(bad == 0, tag + ": bit-exact against the oracle (" + std::to_string(bad) + " differing)");
}

void wrapper_validation() {
    Device d(64 * 2);
    const infernix::Tensor X(d.p, infernix::DType::BF16, {64, 1});
    infernix::Tensor O(d.p, infernix::DType::BF16, {64, 1});
    const infernix::Tensor F(d.p, infernix::DType::FP32, {64, 1});
    const infernix::Tensor XBad(d.p, infernix::DType::BF16, {33, 1});
    infernix::Tensor XOther(d.p, infernix::DType::BF16, {64, 2});
    auto rejects = [&](auto&& call, const std::string& what) {
        bool threw = false;
        try {
            call();
        } catch (const std::exception&) {
            threw = true;
        }
        check(threw, "wrapper rejects " + what);
    };
    rejects([&] { infernix::ops::act_quant(X, O, 16); }, "block != 32");
    rejects([&] { infernix::ops::act_quant(XBad, O, kBlock); }, "K not a multiple of the block");
    rejects([&] { infernix::ops::act_quant(F, O, kBlock); }, "non-BF16 input");
    rejects([&] { infernix::ops::act_quant(X, XOther, kBlock); }, "mismatched output shape");
}

}  // namespace

INFERNIX_OP_TEST(act_quant) {
    if (infernix::test::cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    std::uint32_t state = 0x1234567U;

    // Uniform inputs across the real geometry and decode/prefill widths.
    for (int T : {1, 4, 8, 16, 64}) {
        std::vector<std::uint16_t> x(static_cast<std::size_t>(kK) * T);
        for (auto& v : x) v = to_bf16(uniform(state) * 0.5F);
        std::vector<std::uint16_t> got;
        run_bits(got, x, T, "uniform T=" + std::to_string(T));
    }

    // All-zero blocks: amax clamps to 1e-4, every value quantizes to +0.
    {
        std::vector<std::uint16_t> x(static_cast<std::size_t>(kK) * 2, to_bf16(0.0F));
        std::vector<std::uint16_t> got;
        run_bits(got, x, 2, "zero T=2");
    }

    // Crafted T=1: E4M3 tie values with s = 1 (each block carries 448 as its amax), and the
    // pow2_ceil boundary: amax with amax/448 exactly a power of two and its BF16 neighbours.
    {
        std::vector<std::uint16_t> x(static_cast<std::size_t>(kK), to_bf16(0.0F));
        const int blocks = kK / kBlock;
        std::vector<float> ties;
        for (int code = 0; code < 0x7E; ++code) {
            const float lo = static_cast<float>(infernix::ops::test::act_quant_e4m3_value(code));
            const float hi = static_cast<float>(infernix::ops::test::act_quant_e4m3_value(code + 1));
            ties.push_back(0.5F * (lo + hi));
            ties.push_back(-0.5F * (lo + hi));
        }
        std::size_t tie = 0;
        int g = 0;
        for (; g < blocks && tie < ties.size(); ++g) {
            const std::size_t base = static_cast<std::size_t>(g) * kBlock;
            x[base] = to_bf16(448.0F);  // fixes amax = 448, so s = 1
            for (int i = 1; i < kBlock && tie < ties.size(); ++i, ++tie)
                x[base + static_cast<std::size_t>(i)] = to_bf16(ties[tie]);
        }
        // pow2_ceil boundaries: 448*2^0, 448*2^1, 448*2^2 and their BF16 neighbours.
        for (int p = 0; p < 3 && g < blocks; ++p) {
            const std::uint16_t exact = to_bf16(448.0F * static_cast<float>(1 << p));
            for (int delta = -1; delta <= 1 && g < blocks; ++delta, ++g) {
                const std::size_t base = static_cast<std::size_t>(g) * kBlock;
                x[base] = static_cast<std::uint16_t>(static_cast<int>(exact) + delta);
            }
        }
        std::vector<std::uint16_t> got;
        run_bits(got, x, 1, "crafted ties/boundary T=1");
    }

    // In-place (out aliases x) and column invariance bit for bit.
    {
        std::vector<std::uint16_t> x(static_cast<std::size_t>(kK) * 4);
        for (auto& v : x) v = to_bf16(uniform(state) * 0.5F);
        std::vector<std::uint16_t> got;
        run_bits(got, x, 4, "in-place T=4", /*inplace=*/true);
        run_bits(got, x, 4, "out-of-place T=4");
        std::vector<std::uint16_t> col(static_cast<std::size_t>(kK));
        for (int t = 0; t < 4; ++t) {
            for (int k = 0; k < kK; ++k)
                col[static_cast<std::size_t>(k)] = x[static_cast<std::size_t>(k) + static_cast<std::size_t>(kK) * t];
            std::vector<std::uint16_t> got_col;
            run_bits(got_col, col, 1, "column T=4 t=" + std::to_string(t));
            for (int k = 0; k < kK; ++k) {
                if (got_col[static_cast<std::size_t>(k)] !=
                    got[static_cast<std::size_t>(k) + static_cast<std::size_t>(kK) * t]) {
                    check(false, "column T=4 t=" + std::to_string(t) +
                                     ": differs from the multi-column call");
                    break;
                }
            }
        }
    }

    wrapper_validation();
    if (failures == 0) {
        std::printf("act_quant: PASS\n");
        return 0;
    }
    std::fprintf(stderr, "act_quant: %d failure(s)\n", failures);
    return 1;
}
