// DeepSeek-V4.1 mHC stream mean (the DSpark capture) against an FP64 oracle:
//   out[d, t] = (1/4) * sum_s R[s*hidden + d, t]      (R BF16 [4*hidden, T], out FP32 [hidden, T])
// The oracle is the exact mean in FP64; the sequential FP32 sum of the four terms is within a few
// FP32 ulps of the largest term, so the criterion is |got - ref| <= 4 * 2^-24 * sum_i |term_i|.
// Also: the wrapper validation (dtype, shape, streams) and guard bytes around the buffers.
#include "infernix/ops/hc_mean.h"
#include "ops/op_family.h"
#include "ops/op_tester.h"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <vector>

using namespace infernix;
using namespace infernix::test;

namespace {

std::vector<std::uint16_t> encode(const std::vector<float>& values) {
    std::vector<std::uint16_t> bits(values.size());
    for (std::size_t i = 0; i < values.size(); ++i) bits[i] = f32_to_bf16(values[i]);
    return bits;
}

int run_case(const char* label, int hidden, int columns, std::uint32_t seed) {
    const std::size_t n = static_cast<std::size_t>(hidden) * 4 * columns;
    std::vector<float> r(n);
    fill_uniform(r, seed, -4.0F, 4.0F);
    round_to_bf16(r);
    std::vector<double> ref(static_cast<std::size_t>(hidden) * columns);
    std::vector<double> scale(ref.size());
    for (int t = 0; t < columns; ++t)
        for (int d = 0; d < hidden; ++d) {
            const std::size_t base = static_cast<std::size_t>(d) + static_cast<std::size_t>(hidden) * 4 * t;
            double s = 0.0, a = 0.0;
            for (int k = 0; k < 4; ++k) {
                const double v = r[base + static_cast<std::size_t>(hidden) * k];
                s += v;
                a += std::fabs(v);
            }
            ref[static_cast<std::size_t>(d) + static_cast<std::size_t>(hidden) * t] = s * 0.25;
            scale[static_cast<std::size_t>(d) + static_cast<std::size_t>(hidden) * t] = a * 0.25;
        }
    const auto bits = encode(r);
    GuardedDeviceBuffer device_r(bits.size() * 2);
    GuardedDeviceBuffer device_o(ref.size() * 4);
    device_r.copy_from_host(bits.data(), device_r.bytes());
    Tensor residual(device_r.data(), DType::BF16, {hidden * 4, columns});
    Tensor out(device_o.data(), DType::FP32, {hidden, columns});
    ops::hc_mean(residual, out, 4);
    cuda_synchronize();
    const auto got = from_device<float>(device_o.data(), ref.size());
    std::size_t bad = 0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        const double tol = 4.0 * std::ldexp(1.0, -24) * scale[i] + 1e-40;
        if (!std::isfinite(got[i]) || std::fabs(static_cast<double>(got[i]) - ref[i]) > tol) ++bad;
    }
    std::cout << label << ": " << (bad ? "FAIL" : "OK") << " (" << bad << " of " << ref.size()
              << " over the bound)\n";
    int failures = bad ? 1 : 0;
    failures += device_r.verify_guards("hc_mean residual");
    failures += device_o.verify_guards("hc_mean out");
    return failures;
}

int wrapper_validation() {
    GuardedDeviceBuffer buf(1 << 20);
    Tensor R(buf.data(), DType::BF16, {16, 2});
    Tensor O(buf.data(), DType::FP32, {4, 2});
    const Tensor Rbad(buf.data(), DType::FP32, {16, 2});
    Tensor Obad(buf.data(), DType::BF16, {4, 2});
    const Tensor Rshape(buf.data(), DType::BF16, {16, 2});
    Tensor Oshape(buf.data(), DType::FP32, {3, 2});
    auto rejects = [](auto&& call, const char* what) {
        bool threw = false;
        try {
            call();
        } catch (const std::exception&) {
            threw = true;
        }
        std::cout << (threw ? "OK" : "FAIL") << " wrapper rejects " << what << "\n";
        return threw ? 0 : 1;
    };
    int failures = 0;
    failures += rejects([&] { ops::hc_mean(R, O, 3); }, "streams != 4");
    failures += rejects([&] { ops::hc_mean(Rbad, O, 4); }, "residual dtype");
    failures += rejects([&] { ops::hc_mean(R, Obad, 4); }, "out dtype");
    failures += rejects([&] { ops::hc_mean(Rshape, Oshape, 4); }, "shape");
    return failures;
}

}  // namespace

INFERNIX_OP_TEST(hc_mean) {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    int failures = 0;
    failures += run_case("hc_mean [5120,1]", 5120, 1, 11u);
    failures += run_case("hc_mean [5120,48]", 5120, 48, 12u);
    failures += run_case("hc_mean [2048,17]", 2048, 17, 13u);
    failures += wrapper_validation();
    std::cout << (failures ? "FAIL" : "OK") << " hc_mean\n";
    return failures ? 1 : 0;
}
