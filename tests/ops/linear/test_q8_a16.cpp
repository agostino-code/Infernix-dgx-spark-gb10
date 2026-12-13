#include "ops/op_family.h"
#include "core/device.h"
#include "core/weight.h"
#include "ops/linear/linear_test_common.h"
#include "ops/op_tester.h"
#include "core/arena.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <exception>
#include <iostream>
#include <optional>
#include <utility>
#include <vector>

namespace {
using namespace infernix::test::linear;

struct Geometry {
    std::int32_t n;
    std::int32_t k;
    std::uint32_t seed;
};

constexpr std::array kGeometries{
    Geometry{1024, 2048, 257U},  Geometry{1024, 5120, 223U},  Geometry{2048, 4096, 251U},
    Geometry{2048, 4608, 271U},  Geometry{2048, 16384, 283U}, Geometry{2048, 10240, 397U},
    Geometry{4608, 4608, 277U},
    Geometry{5120, 4608, 281U},  Geometry{5120, 6144, 239U},  Geometry{5120, 10240, 211U},
    Geometry{5120, 17408, 241U}, Geometry{5120, 25600, 293U}, Geometry{6144, 5120, 227U},
    Geometry{9216, 2048, 263U},  Geometry{9856, 2048, 401U}, Geometry{12288, 2048, 269U}, Geometry{14336, 5120, 229U},
    Geometry{17408, 5120, 243U}, Geometry{34816, 5120, 233U}, Geometry{248320, 5120, 197U},
    // Qwen3.8-Flash-Next's dense Q8 classes on the register-streamed route: hyper-connection
    // down (+inject), final mixer down, hyper-connection up (K 320, padded to 384), GDN projection,
    // GDN and QSA output, shared expert gate/up and down, PLE projection, the MTP attention group
    // and the MTP embedding/hidden projections.
    Geometry{324, 10240, 301U},  Geometry{320, 10240, 307U},  Geometry{10240, 320, 311U},
    Geometry{16384, 2560, 313U}, Geometry{2560, 6144, 317U},  Geometry{1280, 2560, 337U},
    Geometry{2560, 640, 347U},   Geometry{12800, 2560, 349U}, Geometry{13952, 2560, 353U},
    Geometry{2560, 2560, 359U},
    // DFlash2's feature_projection.
    Geometry{2560, 12800, 383U},
    // Qwen4-35B-A3B hyper-connection down projections ([260, 8192] and [256, 8192]).
    Geometry{260, 8192, 405U},   Geometry{256, 8192, 407U},
    // Shapes NInfer tunes for its own 2560-wide groupings (not Flash-Next recipe B packings).
    Geometry{6144, 2560, 367U},  Geometry{10240, 2560, 373U}, Geometry{12288, 2560, 379U},
    Geometry{10240, 5120, 389U}, Geometry{25600, 5120, 397U},
    // An unregistered geometry on the runtime-shape route (predicated SIMT, then MMA tiles).
    Geometry{2560, 4096, 331U}};

// The problems registered for the W8A8 fast-path prefill route (ops/linear/q8/q8_a8.cu's table),
// restricted to the geometries above. The route is LOSSY (int8 activations) and only the A8/A4
// policies admit it, at prefill widths; below kQ8A8MinTokens = 128 the call keeps the exact route.
bool q8_a8_registered(std::int32_t n, std::int32_t k) {
    static constexpr std::pair<int, int> kProblems[]{
        {1024, 2048},   {1024, 5120},   {2048, 4096},   {2048, 4608},   {2048, 16384},
        {4608, 4608},   {5120, 4608},   {5120, 6144},   {5120, 10240},  {5120, 17408},
        {5120, 25600},  {6144, 5120},   {9216, 2048},   {9856, 2048},   {12288, 2048},
        {14336, 5120},  {17408, 5120},  {34816, 5120},  {16384, 2560},  {12800, 2560},
        {13952, 2560},  {1024, 2560},   {128, 2560},    {2560, 2560},   {1280, 2560},
        {2560, 6144},   {2560, 12800},  {2560, 640},    {6144, 2560},   {10240, 2560},
        {10240, 5120},  {12288, 2560},  {320, 10240},   {10240, 320},   {25600, 5120}};
    return std::any_of(std::begin(kProblems), std::end(kProblems),
                       [&](const auto& p) { return p.first == n && p.second == k; });
}

int q8_a16_conformance() {
    int failures = 0;
    for (const auto& shape : kGeometries) {
        std::vector<Invocation> calls;
        // Cover live-column tails and the transitions from K-split to tiled contractions.
        for (int t : {1,  2,  3,  4,  5,  7,  8,  9,  15,  16,  17,  23,  24,  25,
                      31, 32, 33, 39, 40, 41, 44, 47, 48,  49,  55,  56,  57,  63,
                      64, 65, 79, 80, 81, 95, 96, 97, 127, 128, 129, 256, 1024}) {
            calls.push_back({t});
        }
        if (shape.n == 2048 && shape.k == 4096) {
            for (int t : {895, 896, 897}) calls.push_back({t});
        }
        if (shape.n == 6144 && shape.k == 5120) {
            for (int t : {191, 192, 193}) calls.push_back({t});
        }
        if ((shape.n == 10240 && shape.k == 5120) || (shape.n == 6144 && shape.k == 2560)) {
            for (int t : {255, 257}) calls.push_back({t});
        }
        if (shape.k == 4608) {
            for (int t : {6, 11, 12, 13, 14, 19, 20, 21, 27, 28, 29}) calls.push_back({t});
            if (shape.n == 2048) {
                for (int t : {870, 871, 872}) calls.push_back({t});
            }
            if (shape.n == 4608) {
                for (int t : {255, 257}) calls.push_back({t});
            }
        }
        if (shape.n == 9216 && shape.k == 2048) {
            for (int t : {12, 13, 14}) calls.push_back({t});
        }
        if (shape.n == 248320) {
            calls.push_back({34});
            // The column-invariant route: one 8-K-warp family at every T, sliced beyond 32.
            for (int t : {1, 2, 5, 8, 9, 16, 17, 33, 40, 65, 129}) {
                calls.push_back(
                    {t, CallForm::Policy, infernix::ops::LinearPolicy::A16ColumnInvariant});
            }
        }
        if ((shape.k == 2560 &&
             (shape.n == 1280 || shape.n == 2560 || shape.n == 12800 || shape.n == 13952 ||
              shape.n == 16384)) ||
            (shape.n == 2560 && shape.k == 12800) ||
            (shape.n == 10240 && shape.k == 320) || (shape.n == 320 && shape.k == 10240) ||
            (shape.n == 2560 && shape.k == 640)) {
            // The Flash-Next shapes' fixed sliced-K column-invariant families, including the
            // token-slice seams of the capacity ladder.
            for (int t : {1, 2, 5, 8, 16, 33, 48, 64}) {
                calls.push_back(
                    {t, CallForm::Policy, infernix::ops::LinearPolicy::A16ColumnInvariant});
            }
        }
        if ((shape.n == 260 || shape.n == 256) && shape.k == 8192) {
            // Seam across the single-X-pass r260_t32_k64 kernel (T > 512, FullN=false and FullN=true).
            for (int t : {512, 513, 1055, 1056, 4096}) { calls.push_back({t}); }
        }
        if (shape.n == 2048 && shape.k == 16384) {
            for (int t : {383,  384,  385,  479,  480,  481,  639,  640,  641,  703,
                          704,  705,  959,  960,  961,  1343, 1344, 1345, 1679, 1680,
                          1681, 2015, 2016, 2017, 2111, 2112, 2113, 4096}) {
                calls.push_back({t});
            }
        }
        for (int t : {1, 8, 16, 32, 48, 64, 65, 128}) {
            calls.push_back({t, CallForm::Policy, infernix::ops::LinearPolicy::A16Only, true});
        }
        for (int t : {1, 16, 64, 128}) calls.push_back({t, CallForm::A16Convenience});
        calls.push_back({17, CallForm::Policy, infernix::ops::LinearPolicy::AllowA8});
        calls.push_back({64, CallForm::Policy, infernix::ops::LinearPolicy::AllowA4});
        // The q8-sliced-k fast routes (LinearRoutes::Q8SlicedK) meet the same criterion on every route and
        // at each seam of the fast tables; other shapes run their exact route under Fast.
        const bool fast_shape = (shape.n == 16384 && shape.k == 2560) || (shape.n == 2560 && shape.k == 6144) ||
                                (shape.n == 1280 && shape.k == 2560) || (shape.n == 2560 && shape.k == 12800);
        for (int t : fast_shape ? std::vector<int>{1,  2,  3,  5,  7,  8,  9,  15, 16, 17, 23,  24,  25,  31,
                                                   32, 33, 39, 40, 41, 47, 48, 49, 50, 51, 62,  63,  64,  65,
                                                   95, 96, 97, 127, 128, 129, 256, 511, 512, 513, 4096}
                                : std::vector<int>{1, 8, 64}) {
            calls.push_back({t, CallForm::Policy, infernix::ops::LinearPolicy::A16Only, false,
                             infernix::ops::LinearRoutes::Q8SlicedK});
        }
        for (int t : {1, 5, 40}) {
            calls.push_back({t, CallForm::Policy, infernix::ops::LinearPolicy::A16Only, true,
                             infernix::ops::LinearRoutes::Q8SlicedK});
        }
        failures += run_shape("Q8_A16", ActivationCompute::A16, make_q8_g32_fp16_weight,
                              {shape.n, shape.k, shape.seed, Comparison::Sampled, true, calls});
        // The W8A8 fast-path prefill route (AllowA8 from 128 columns) meets the A8 activation
        // criterion against the same FP64 oracle; the sub-128 probes below the admission gate run
        // the exact route and must stay within it too.
        if (q8_a8_registered(shape.n, shape.k)) {
            static const std::vector<Invocation> kA8Calls{
                {127, CallForm::Policy, infernix::ops::LinearPolicy::AllowA8},
                {128, CallForm::Policy, infernix::ops::LinearPolicy::AllowA8},
                {129, CallForm::Policy, infernix::ops::LinearPolicy::AllowA8},
                {255, CallForm::Policy, infernix::ops::LinearPolicy::AllowA8},
                {256, CallForm::Policy, infernix::ops::LinearPolicy::AllowA8},
                {257, CallForm::Policy, infernix::ops::LinearPolicy::AllowA8},
                {1024, CallForm::Policy, infernix::ops::LinearPolicy::AllowA8},
                {2048, CallForm::Policy, infernix::ops::LinearPolicy::AllowA8},
                {2049, CallForm::Policy, infernix::ops::LinearPolicy::AllowA8},
                {257, CallForm::Policy, infernix::ops::LinearPolicy::A16Only, false,
                 infernix::ops::LinearRoutes::Q8A8},
            };
            failures += run_shape("Q8_A8", ActivationCompute::A8, make_q8_g32_fp16_weight,
                                  {shape.n, shape.k, shape.seed, Comparison::Sampled, true, kA8Calls});
        }
    }
    return failures;
}

// Speculative verification relies on this for one row (design §11.3): an output column is
// bit-identical whether it is computed alone or beside other columns, up to 8 columns on every route
// (the register-streamed and SIMT routes reduce a column identically, so a shape may mix them by
// width), and as far as each Flash-Next shape keeps the register-streamed route beyond 8 (passes,
// token slices and K-split warps): 64 for the hyper-connection and final-mixer downs, 48 for the
// shared expert gate/up, 16 for its down.
// One shape's column invariance: every output column is bit-identical computed alone or beside
// other columns. Without a policy the call takes the shape's default (a16) route; otherwise the
// explicit policy's route.
int column_invariance_once(const Geometry& shape, int kColumns,
                           std::optional<infernix::ops::LinearPolicy> policy) {
    const auto host = make_q8_g32_fp16_weight(shape.n, shape.k, shape.seed);
        std::vector<std::uint16_t> activation(static_cast<std::size_t>(shape.k) * kColumns);
        std::uint32_t state = shape.seed;
        for (auto& bits : activation) {
            state = state * 1664525U + 1013904223U;
            bits  = infernix::test::f32_to_bf16(
                static_cast<float>(static_cast<std::int32_t>(state >> 8) - (1 << 23)) /
                static_cast<float>(1 << 23));
        }
        const std::size_t out_bytes = static_cast<std::size_t>(shape.n) * kColumns * 2;
        void *weight = nullptr, *x = nullptr, *y = nullptr;
        infernix::test::cuda_check(cudaMalloc(&weight, host.payload.size()), "weight");
        infernix::test::cuda_check(cudaMalloc(&x, activation.size() * 2), "activation");
        infernix::test::cuda_check(cudaMalloc(&y, out_bytes), "output");
        infernix::test::cuda_check(
            cudaMemcpy(weight, host.payload.data(), host.payload.size(), cudaMemcpyHostToDevice),
            "upload weight");
        infernix::test::cuda_check(
            cudaMemcpy(x, activation.data(), activation.size() * 2, cudaMemcpyHostToDevice),
            "upload activation");
        const infernix::Weight w = host.device_weight(weight);
        const std::size_t capacity = policy.has_value()
                                         ? infernix::ops::linear_workspace_capacity_bytes(
                                               w.qtype, shape.n, shape.k, *policy, 1, kColumns)
                                         : 0;
        infernix::DeviceArena workspace(capacity > 256 ? capacity : 256);
        const auto call = [&](const infernix::Tensor& input, infernix::Tensor& output) {
            if (policy.has_value())
                infernix::ops::linear(input, w, output, *policy, workspace, nullptr);
            else
                infernix::ops::linear(input, w, output, nullptr);
        };
        int failures = 0;
        std::vector<std::uint16_t> alone(static_cast<std::size_t>(shape.n) * kColumns);
        for (int column = 0; column < kColumns; ++column) {
            infernix::Tensor input(static_cast<std::uint16_t*>(x) +
                                     static_cast<std::size_t>(column) * shape.k,
                                 infernix::DType::BF16, {shape.k, 1});
            infernix::Tensor output(y, infernix::DType::BF16, {shape.n, 1});
            call(input, output);
            infernix::test::cuda_check(
                cudaMemcpy(alone.data() + static_cast<std::size_t>(column) * shape.n, y,
                           static_cast<std::size_t>(shape.n) * 2, cudaMemcpyDeviceToHost),
                "read single column");
        }
        for (int t = 2; t <= kColumns; ++t) {
            infernix::Tensor input(x, infernix::DType::BF16, {shape.k, t});
            infernix::Tensor output(y, infernix::DType::BF16, {shape.n, t});
            call(input, output);
            std::vector<std::uint16_t> together(static_cast<std::size_t>(shape.n) * t);
            infernix::test::cuda_check(
                cudaMemcpy(together.data(), y, together.size() * 2, cudaMemcpyDeviceToHost),
                "read columns");
            std::size_t differing = 0;
            for (std::size_t i = 0; i < together.size(); ++i) differing += together[i] != alone[i];
            if (differing != 0) {
                std::cerr << "Q8_A16 [" << shape.n << "," << shape.k << "] T=" << t
                          << (policy.has_value() ? " invariant" : "") << ": " << differing
                          << " outputs differ from the columns computed alone\n";
                ++failures;
            }
        }
        cudaFree(weight);
        cudaFree(x);
        cudaFree(y);
    return failures;
}

int q8_a16_column_invariance() {
    int failures = 0;
    for (const auto& [shape, kColumns] :
         {std::pair{Geometry{324, 10240, 401U}, 64},  std::pair{Geometry{320, 10240, 403U}, 64},
          std::pair{Geometry{10240, 320, 419U}, 8},   std::pair{Geometry{16384, 2560, 421U}, 8},
          std::pair{Geometry{2560, 6144, 431U}, 8},   std::pair{Geometry{1280, 2560, 433U}, 48},
          std::pair{Geometry{2560, 640, 439U}, 16},   std::pair{Geometry{12800, 2560, 443U}, 8},
          std::pair{Geometry{13952, 2560, 449U}, 8},  std::pair{Geometry{2560, 2560, 457U}, 8},
          std::pair{Geometry{2560, 12800, 461U}, 8},  std::pair{Geometry{2560, 4096, 409U}, 8}}) {
        failures += column_invariance_once(shape, kColumns, std::nullopt);
    }
    return failures;
}

// The explicit A16ColumnInvariant route: each Flash-Next shape's fixed sliced-K family (the SIMT
// pair where the rows are not 16-row multiples) must reproduce the single-column bits at every
// width the family serves.
int q8_a16_column_invariance_invariant() {
    int failures = 0;
    for (const auto& [shape, kColumns] :
         {std::pair{Geometry{324, 10240, 401U}, 64},  std::pair{Geometry{320, 10240, 403U}, 64},
          std::pair{Geometry{10240, 320, 419U}, 8},   std::pair{Geometry{16384, 2560, 421U}, 8},
          std::pair{Geometry{1280, 2560, 433U}, 48},  std::pair{Geometry{2560, 640, 439U}, 16},
          std::pair{Geometry{12800, 2560, 443U}, 8},  std::pair{Geometry{13952, 2560, 449U}, 8},
          std::pair{Geometry{2560, 2560, 457U}, 8},   std::pair{Geometry{2560, 12800, 461U}, 8}}) {
        failures += column_invariance_once(shape, kColumns, infernix::ops::LinearPolicy::A16ColumnInvariant);
    }
    return failures;
}
} // namespace

// TEMP BISECT: replay the engine's exact feature_projection call from its dumped bytes.
INFERNIX_OP_TEST(linear_q8_engine_replay) {
    if (!infernix::test::linear::cuda_available()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    const char* dir = std::getenv("INFERNIX_DS16_DUMP");
    if (dir == nullptr) {
        std::cout << "SKIP: INFERNIX_DS16_DUMP not set\n";
        return 77;
    }
    const auto load = [dir](const char* name) {
        std::FILE* f = std::fopen((std::string(dir) + name).c_str(), "rb");
        if (f == nullptr) { throw std::runtime_error(std::string("missing ") + name); }
        std::fseek(f, 0, SEEK_END);
        const long size = std::ftell(f);
        std::fseek(f, 0, SEEK_SET);
        std::vector<std::byte> bytes(static_cast<std::size_t>(size));
        if (size > 0) {
            if (std::fread(bytes.data(), 1, bytes.size(), f) != bytes.size()) {
                std::fclose(f);
                throw std::runtime_error(std::string("short read ") + name);
            }
        }
        std::fclose(f);
        return bytes;
    };
    static std::vector<std::byte> codes = load("/q8_codes.bin0.bin");
    static std::vector<std::byte> scales = load("/q8_scales.bin0.bin");
    static std::vector<std::byte> feat = load("/feat.bin");
    static std::vector<std::byte> prenorm = load("/prenorm0.bin");
    std::cout << "replay loads: codes=" << codes.size() << " scales=" << scales.size() << " feat=" << feat.size()
              << " prenorm=" << prenorm.size() << "\n";
    constexpr std::int32_t N = 2048, K = 10240, T = 23;
    if (codes.size() != static_cast<std::size_t>(N) * K || scales.size() != static_cast<std::size_t>(N) * (K / 32) * 2 ||
        feat.size() != static_cast<std::size_t>(K) * T * 2 || prenorm.size() != static_cast<std::size_t>(N) * T * 2) {
        throw std::runtime_error("dump sizes mismatch: codes=" + std::to_string(codes.size()) + " scales=" +
                                 std::to_string(scales.size()) + " feat=" + std::to_string(feat.size()) +
                                 " prenorm=" + std::to_string(prenorm.size()));
    }
    std::byte* codes_dev = nullptr;
    std::byte* scales_dev = nullptr;
    std::byte* feat_dev = nullptr;
    std::byte* out_dev = nullptr;
    CUDA_CHECK(cudaMalloc(&codes_dev, codes.size()));
    CUDA_CHECK(cudaMalloc(&scales_dev, scales.size()));
    CUDA_CHECK(cudaMalloc(&feat_dev, feat.size()));
    CUDA_CHECK(cudaMalloc(&out_dev, prenorm.size()));
    CUDA_CHECK(cudaMemcpy(codes_dev, codes.data(), codes.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(scales_dev, scales.data(), scales.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(feat_dev, feat.data(), feat.size(), cudaMemcpyHostToDevice));

    infernix::Weight w;
    w.qtype = infernix::QType::Q8_G32_FP16;
    w.layout = infernix::QuantLayout::RowSplit;
    w.payload = codes_dev;
    w.payload_bytes = codes.size() + scales.size();
    w.qdata = codes_dev;
    w.scales = scales_dev;
    w.n = N;
    w.k = K;
    w.padded_shape[1] = K;
    w.group = 32;
    w.group_size = 32;
    w.scale_dtype = infernix::DType::FP16;
    w.shape[0] = N;
    w.shape[1] = K;
    w.ndim = 2;

    infernix::Tensor x(feat_dev, infernix::DType::BF16, {K, T});
    infernix::Tensor out(out_dev, infernix::DType::BF16, {N, T});
    infernix::ops::linear(x, w, out, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());

    static std::vector<std::byte> got(prenorm.size());
    CUDA_CHECK(cudaMemcpy(got.data(), out_dev, got.size(), cudaMemcpyDeviceToHost));
    const auto* g = reinterpret_cast<const std::uint16_t*>(got.data());
    const auto* e = reinterpret_cast<const std::uint16_t*>(prenorm.data());
    std::size_t mismatches = 0;
    double max_abs = 0.0;
    for (std::size_t i = 0; i < prenorm.size() / 2; ++i) {
        const float gf = [&] {
            const std::uint32_t bits = static_cast<std::uint32_t>(g[i]) << 16;
            float f;
            std::memcpy(&f, &bits, 4);
            return f;
        }();
        const float ef = [&] {
            const std::uint32_t bits = static_cast<std::uint32_t>(e[i]) << 16;
            float f;
            std::memcpy(&f, &bits, 4);
            return f;
        }();
        if (g[i] != e[i]) { ++mismatches; }
        max_abs = std::max(max_abs, static_cast<double>(std::fabs(gf - ef)));
    }
    std::cout << (mismatches == 0 ? "REPLAY MATCHES the engine's output" : "REPLAY DIFFERS from the engine's output")
              << ": mismatched words " << mismatches << " / " << prenorm.size() / 2 << ", max abs " << max_abs << "\n";
    return mismatches == 0 ? 0 : 1;
}

INFERNIX_OP_TEST(linear_q8_a16) {
    if (!infernix::test::linear::cuda_available()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    try {
        const int failures = q8_a16_conformance() + q8_a16_column_invariance() +
                             q8_a16_column_invariance_invariant();
        std::cout << (failures == 0 ? "OK" : "FAIL") << " Q8_A16 Linear\n";
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "Q8_A16 Linear: " << error.what() << '\n';
        return 1;
    }
}
