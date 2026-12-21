// DeepSeek-V4.1 Engram table-row decode against an exact oracle (ds41_ref.py `Engram.rows`;
// design §4):
//
//   out[i, r, t] = bf16( e4m3(codes[ids[r, t], i]) * 2^(scales[ids[r, t], i / 32] - 127) )
//
// Cases: 24 rows per token (the Engram geometry: 8 hash heads x 3 orders) at T = 1, 4, 8 over a
// synthetic 64-row table with random E4M3 codes (no 0x7F) and E8M0 scales (no 0xFF); an E8M0
// exponent sweep (scales 100..140: values below and above 1); wrapper validation (a wrong ids
// dtype, a wrong codes width, a wrong scales shape, a wrong out shape). The transform is exact
// (E4M3's 4-bit significand times a power of two), so the output is compared bit for bit.

#include "infernix/ops/engram_lookup.h"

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

constexpr int kValues = 256, kScales = 8;

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
        ++failures;
    }
}

std::uint32_t lcg(std::uint32_t& state) { return state = state * 1664525U + 1013904223U; }

struct Device {
    void* p = nullptr;
    explicit Device(std::size_t bytes) {
        if (cudaMalloc(&p, bytes) != cudaSuccess) throw std::runtime_error("cudaMalloc");
    }
    ~Device() { cudaFree(p); }
    Device(const Device&)            = delete;
    Device& operator=(const Device&) = delete;
};

double e4m3_value(int code) {
    const int magnitude = code & 0x7F;
    const double sign = (code & 0x80) ? -1.0 : 1.0;
    if (magnitude == 0) return 0.0;
    const int exponent = (magnitude >> 3) & 0xF, mantissa = magnitude & 7;
    if (exponent == 0) return sign * std::ldexp(static_cast<double>(mantissa), -9);
    return sign * std::ldexp(1.0 + mantissa / 8.0, exponent - 7);
}

std::uint16_t bf16_rn(double v) {
    const float f = static_cast<float>(v);
    std::uint32_t bits;
    std::memcpy(&bits, &f, 4);
    const std::uint32_t lsb = (bits >> 16) & 1U;
    bits += 0x7FFFU + lsb;
    return static_cast<std::uint16_t>(bits >> 16);
}

void run_case(std::uint32_t& state, int rows, int T, int total_rows, int scale_base,
              const std::string& tag) {
    std::vector<std::uint8_t> codes(static_cast<std::size_t>(total_rows) * kValues);
    for (auto& c : codes) {
        std::uint8_t b = static_cast<std::uint8_t>(lcg(state) >> 24);
        if ((b & 0x7F) == 0x7F) b = 0x3C;
        c = b;
    }
    std::vector<std::uint8_t> scales(static_cast<std::size_t>(total_rows) * kScales);
    for (auto& s : scales) s = static_cast<std::uint8_t>(scale_base + (lcg(state) % 16));
    std::vector<std::int64_t> ids(static_cast<std::size_t>(rows) * T);
    for (auto& id : ids) id = static_cast<std::int64_t>((lcg(state) >> 5) % static_cast<std::uint32_t>(total_rows));
    std::vector<std::uint16_t> ref(static_cast<std::size_t>(rows) * T * kValues);
    for (int t = 0; t < T; ++t)
        for (int r = 0; r < rows; ++r) {
            const std::int64_t gid = ids[static_cast<std::size_t>(r) + static_cast<std::size_t>(rows) * t];
            for (int i = 0; i < kValues; ++i) {
                const double scale = std::ldexp(1.0, static_cast<int>(scales[static_cast<std::size_t>(gid) * kScales + i / 32]) - 127);
                const double v = e4m3_value(codes[static_cast<std::size_t>(gid) * kValues + i]) * scale;
                ref[static_cast<std::size_t>(i) +
                    static_cast<std::size_t>(kValues) *
                        (static_cast<std::size_t>(r) + static_cast<std::size_t>(rows) * t)] = bf16_rn(v);
            }
        }
    try {
        Device d_i(ids.size() * 8), d_c(codes.size()), d_s(scales.size()), d_o(ref.size() * 2);
        if (cudaMemcpy(d_i.p, ids.data(), ids.size() * 8, cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(d_c.p, codes.data(), codes.size(), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(d_s.p, scales.data(), scales.size(), cudaMemcpyHostToDevice) != cudaSuccess) {
            check(false, tag + ": cudaMemcpy");
            return;
        }
        const infernix::Tensor I(d_i.p, infernix::DType::I64, {rows, T});
        const infernix::Tensor C(d_c.p, infernix::DType::U8, {kValues, total_rows});
        const infernix::Tensor S(d_s.p, infernix::DType::U8, {kScales, total_rows});
        infernix::Tensor O(d_o.p, infernix::DType::BF16, {kValues, rows, T});
        infernix::ops::engram_lookup(I, C, S, O);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            check(false, tag + ": cudaDeviceSynchronize");
            return;
        }
        std::vector<std::uint16_t> got(ref.size());
        if (cudaMemcpy(got.data(), d_o.p, got.size() * 2, cudaMemcpyDeviceToHost) != cudaSuccess) {
            check(false, tag + ": cudaMemcpy out");
            return;
        }
        std::size_t bad = 0;
        for (std::size_t i = 0; i < ref.size(); ++i)
            if (got[i] != ref[i]) {
                if (bad < 4)
                    std::fprintf(stderr, "  %s: element %zu got 0x%04x ref 0x%04x\n", tag.c_str(), i,
                                 static_cast<unsigned>(got[i]), static_cast<unsigned>(ref[i]));
                ++bad;
            }
        check(bad == 0, tag + ": bit-exact (" + std::to_string(bad) + " differing)");
    } catch (const std::exception& e) {
        check(false, tag + ": " + e.what());
    }
}

void wrapper_validation() {
    Device d(1 << 20);
    const infernix::Tensor I(d.p, infernix::DType::I64, {24, 1});
    const infernix::Tensor If(d.p, infernix::DType::I32, {24, 1});
    const infernix::Tensor C(d.p, infernix::DType::U8, {kValues, 64});
    const infernix::Tensor Cbad(d.p, infernix::DType::U8, {kValues - 1, 64});
    const infernix::Tensor S(d.p, infernix::DType::U8, {kScales, 64});
    const infernix::Tensor Sbad(d.p, infernix::DType::U8, {kScales - 1, 64});
    infernix::Tensor O(d.p, infernix::DType::BF16, {kValues, 24, 1});
    infernix::Tensor Obad(d.p, infernix::DType::BF16, {kValues, 23, 1});
    auto rejects = [&](auto&& call, const std::string& what) {
        bool threw = false;
        try {
            call();
        } catch (const std::exception&) {
            threw = true;
        }
        check(threw, "wrapper rejects " + what);
    };
    rejects([&] { infernix::ops::engram_lookup(If, C, S, O); }, "ids dtype");
    rejects([&] { infernix::ops::engram_lookup(I, Cbad, S, O); }, "codes width");
    rejects([&] { infernix::ops::engram_lookup(I, C, Sbad, O); }, "scales shape");
    rejects([&] { infernix::ops::engram_lookup(I, C, S, Obad); }, "out shape");
}

}  // namespace

INFERNIX_OP_TEST(engram_lookup) {
    if (infernix::test::cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    std::uint32_t state = 0x1234567U;
    for (int T : {1, 4, 8}) run_case(state, 24, T, 64, 120, "rows=24 T=" + std::to_string(T));
    run_case(state, 24, 2, 64, 100, "scales 100..115");
    run_case(state, 24, 2, 64, 140, "scales 140..155");
    wrapper_validation();
    if (failures == 0) {
        std::printf("engram_lookup: PASS\n");
        return 0;
    }
    std::fprintf(stderr, "engram_lookup: %d failure(s)\n", failures);
    return 1;
}
