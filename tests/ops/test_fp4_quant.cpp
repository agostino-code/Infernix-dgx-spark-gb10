// DeepSeek-V4.1 FP4 activation quantize/dequantize against an exact oracle (ds41_ref.py
// `fp4_quant`):
//
//   amax      = max |x| over the block
//   s         = e8m0: pow2_ceil(max(amax, 6 * 2^-126) / 6)
//               e4m3: e4m3(max(amax, 6 * 2^-9) / 6)
//   out[k, t] = E2M1(clamp(x[k, t] / s, -6, 6), midpoints to the even-code neighbour) * s -> BF16
//
// Cases: the compressed-KV geometry (e4m3 scale, block 16, K = 512) at T = 1, 4, 16, 64; the
// indexer geometry (e8m0 scale, block 32) at K = 128 (keys) T = 1, 4, 16 and K = 4096 (queries)
// T = 1, 4; the E2M1 midpoints at s = 1 (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, both signs); the
// scale boundaries (amax = 6 and its BF16 neighbours, the e4m3 step 1.125); a zero block (the
// scale floor); column invariance bit for bit; wrapper validation (block 8, K not a multiple of
// the block, a non-BF16 input, a mismatched output).
//
// Criteria: the E2M1 grid times the scale is BF16-representable (a power of two or an E4M3 value
// times an e2m1 value), so the transform is exact and every output bit is compared with the oracle.

#include "infernix/ops/fp4_quant.h"
#include "fp4_quant_oracle.h"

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
std::vector<std::uint16_t> run_bits(const std::vector<std::uint16_t>& x, int k, int cols,
                                    int block, bool e4m3, const std::string& tag) {
    const std::size_t n = x.size();
    try {
        Device d_x(n * 2), d_o(n * 2);
        if (cudaMemcpy(d_x.p, x.data(), n * 2, cudaMemcpyHostToDevice) != cudaSuccess)
            throw std::runtime_error("cudaMemcpy x");
        const infernix::Tensor X(d_x.p, infernix::DType::BF16, {k, cols});
        infernix::Tensor O(d_o.p, infernix::DType::BF16, {k, cols});
        infernix::ops::fp4_quant(X, O, block,
                                 e4m3 ? infernix::ops::Fp4Scale::E4m3PerBlock
                                      : infernix::ops::Fp4Scale::E8m0PerBlock);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            check(false, tag + ": cudaDeviceSynchronize");
            return {};
        }
        std::vector<std::uint16_t> got(n);
        if (cudaMemcpy(got.data(), d_o.p, n * 2, cudaMemcpyDeviceToHost) != cudaSuccess)
            throw std::runtime_error("cudaMemcpy out");
        const std::vector<std::uint16_t> ref =
            infernix::ops::test::fp4_quant_oracle(x, k, cols, block, e4m3);
        std::size_t bad = 0;
        for (std::size_t i = 0; i < n; ++i) {
            if (got[i] != ref[i]) {
                if (bad < 4)
                    std::fprintf(stderr, "  %s: element %zu got 0x%04x ref 0x%04x\n", tag.c_str(), i,
                                 static_cast<unsigned>(got[i]), static_cast<unsigned>(ref[i]));
                ++bad;
            }
        }
        check(bad == 0, tag + ": bit-exact against the oracle (" + std::to_string(bad) + " differing)");
        return got;
    } catch (const std::exception& e) {
        check(false, tag + ": " + e.what());
        return {};
    }
}

void wrapper_validation() {
    Device d(64 * 2);
    const infernix::Tensor X(d.p, infernix::DType::BF16, {64, 1});
    infernix::Tensor O(d.p, infernix::DType::BF16, {64, 1});
    const infernix::Tensor F(d.p, infernix::DType::FP32, {64, 1});
    const infernix::Tensor XBad(d.p, infernix::DType::BF16, {48, 1});
    infernix::Tensor OOther(d.p, infernix::DType::BF16, {64, 2});
    auto rejects = [&](auto&& call, const std::string& what) {
        bool threw = false;
        try {
            call();
        } catch (const std::exception&) {
            threw = true;
        }
        check(threw, "wrapper rejects " + what);
    };
    rejects([&] { infernix::ops::fp4_quant(X, O, 8, infernix::ops::Fp4Scale::E8m0PerBlock); }, "block 8");
    rejects([&] { infernix::ops::fp4_quant(XBad, O, 32, infernix::ops::Fp4Scale::E8m0PerBlock); },
            "K not a multiple of the block");
    rejects([&] { infernix::ops::fp4_quant(F, O, 32, infernix::ops::Fp4Scale::E8m0PerBlock); },
            "non-BF16 input");
    rejects([&] { infernix::ops::fp4_quant(X, OOther, 32, infernix::ops::Fp4Scale::E8m0PerBlock); },
            "mismatched output shape");
}

}  // namespace

INFERNIX_OP_TEST(fp4_quant) {
    if (infernix::test::cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    std::uint32_t state = 0x1234567U;

    // Compressed-KV geometry: e4m3 scale, block 16, K = 512.
    for (int T : {1, 4, 16, 64}) {
        std::vector<std::uint16_t> x(static_cast<std::size_t>(512) * T);
        for (auto& v : x) v = to_bf16(uniform(state) * 0.5F);
        run_bits(x, 512, T, 16, true, "e4m3 K=512 T=" + std::to_string(T));
    }
    // Indexer geometry: e8m0 scale, block 32, K = 128 (keys) and K = 4096 (queries).
    for (int T : {1, 4, 16}) {
        std::vector<std::uint16_t> x(static_cast<std::size_t>(128) * T);
        for (auto& v : x) v = to_bf16(uniform(state) * 0.5F);
        run_bits(x, 128, T, 32, false, "e8m0 K=128 T=" + std::to_string(T));
    }
    for (int T : {1, 4}) {
        std::vector<std::uint16_t> x(static_cast<std::size_t>(4096) * T);
        for (auto& v : x) v = to_bf16(uniform(state) * 0.5F);
        run_bits(x, 4096, T, 32, false, "e8m0 K=4096 T=" + std::to_string(T));
    }

    // Crafted K = 512, block 16: E2M1 midpoints at s = 1 and the scale boundaries.
    {
        std::vector<std::uint16_t> x(512);
        std::vector<float> fx(512, 0.0F);
        const float ties[16] = {6.0F,   0.25F,  -0.25F, 0.75F,  -0.75F, 1.25F,
                                -1.25F, 1.75F,  -1.75F, 2.5F,  -2.5F,  3.5F,
                                -3.5F,  5.0F,   -5.0F,  0.0F};
        for (int i = 0; i < 16; ++i) fx[i] = ties[i];
        // Blocks 1..6: amax at the e8m0/e4m3 scale boundaries (6 and its neighbours).
        const float amaxs[6] = {6.0F, 6.03125F, 5.96875F, 6.75F, 12.0F, 0.5F};
        for (int g = 0; g < 6; ++g) {
            for (int i = 0; i < 16; ++i)
                fx[16 * (g + 1) + i] = (i == 0) ? amaxs[g] : (i % 2 ? 0.37F * amaxs[g] : -0.81F * amaxs[g]);
        }
        // Remaining blocks: uniform.
        for (int i = 16 * 7; i < 512; ++i) fx[i] = uniform(state) * 0.5F;
        for (int i = 0; i < 512; ++i) x[i] = to_bf16(fx[i]);
        run_bits(x, 512, 1, 16, true, "crafted e4m3");
        run_bits(x, 512, 1, 32, false, "crafted e8m0 (block 32)");
    }

    // Zero blocks (the scale floor).
    {
        std::vector<std::uint16_t> x(512, 0);
        run_bits(x, 512, 1, 16, true, "zero e4m3");
        run_bits(x, 512, 1, 32, false, "zero e8m0");
    }

    // Column invariance (bit for bit): each column of the multi-column call equals the same
    // column called alone.
    {
        const int T = 8;
        std::vector<std::uint16_t> x(static_cast<std::size_t>(128) * T);
        for (auto& v : x) v = to_bf16(uniform(state) * 0.5F);
        const auto multi = run_bits(x, 128, T, 32, false, "column T=8 e8m0");
        std::vector<std::uint16_t> col(128);
        for (int t = 0; t < T && !multi.empty(); ++t) {
            for (int k = 0; k < 128; ++k) col[k] = x[k + 128 * t];
            const auto one = run_bits(col, 128, 1, 32, false,
                                      "column T=8 t=" + std::to_string(t) + " alone");
            for (int k = 0; k < 128 && k < static_cast<int>(one.size()); ++k) {
                if (one[k] != multi[k + 128 * t]) {
                    check(false, "column T=8 t=" + std::to_string(t) +
                                     ": differs from the multi-column call");
                    break;
                }
            }
        }
    }

    wrapper_validation();
    if (failures == 0) {
        std::printf("fp4_quant: PASS\n");
        return 0;
    }
    std::fprintf(stderr, "fp4_quant: %d failure(s)\n", failures);
    return 1;
}
