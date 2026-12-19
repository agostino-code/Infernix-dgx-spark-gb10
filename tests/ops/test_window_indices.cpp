// DeepSeek-V4.1 sliding-window index generation against an exact oracle (ds41_ref.py
// window_idxs; design §4):
//
//   out[j, t] = (p - window + 1 + j >= 0) ? p - window + 1 + j : -1      (p = positions[t])
//
// Cases: the model's window 128 at T = 1, 4, 8, 16, 128 with sequential positions (including the
// prefix rows whose early entries are -1); positions with an offset (5000+); window 1 and 7;
// wrapper validation (window 0, a wrong out shape, a wrong positions dtype). The mapping is
// compared exactly.

#include "infernix/ops/window_indices.h"

#include "core/tensor.h"
#include "ops/op_family.h"
#include "ops/op_tester.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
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

struct Device {
    void* p = nullptr;
    explicit Device(std::size_t bytes) {
        if (cudaMalloc(&p, bytes) != cudaSuccess) throw std::runtime_error("cudaMalloc");
    }
    ~Device() { cudaFree(p); }
    Device(const Device&)            = delete;
    Device& operator=(const Device&) = delete;
};

void run_case(int T, int window, int position_base, const std::string& tag) {
    std::vector<std::int32_t> positions(T);
    for (int t = 0; t < T; ++t) positions[t] = position_base + t;
    std::vector<std::int32_t> ref(static_cast<std::size_t>(window) * T);
    for (int t = 0; t < T; ++t)
        for (int j = 0; j < window; ++j) {
            const int v = positions[t] - window + 1 + j;
            ref[static_cast<std::size_t>(j) + static_cast<std::size_t>(window) * t] = v >= 0 ? v : -1;
        }
    try {
        Device d_p(static_cast<std::size_t>(T) * 4), d_o(static_cast<std::size_t>(window) * T * 4);
        if (cudaMemcpy(d_p.p, positions.data(), positions.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
            check(false, tag + ": cudaMemcpy");
            return;
        }
        const infernix::Tensor P(d_p.p, infernix::DType::I32, {T});
        infernix::Tensor O(d_o.p, infernix::DType::I32, {window, T});
        infernix::ops::window_indices(P, O, window);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            check(false, tag + ": cudaDeviceSynchronize");
            return;
        }
        std::vector<std::int32_t> got(ref.size());
        if (cudaMemcpy(got.data(), d_o.p, got.size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess) {
            check(false, tag + ": cudaMemcpy out");
            return;
        }
        std::size_t bad = 0;
        for (std::size_t i = 0; i < ref.size(); ++i)
            if (got[i] != ref[i]) {
                if (bad < 4)
                    std::fprintf(stderr, "  %s: element %zu got %d ref %d\n", tag.c_str(), i, got[i], ref[i]);
                ++bad;
            }
        check(bad == 0, tag + ": exact indices (" + std::to_string(bad) + " differing)");
    } catch (const std::exception& e) {
        check(false, tag + ": " + e.what());
    }
}

void wrapper_validation() {
    Device d(1 << 20);
    const infernix::Tensor P(d.p, infernix::DType::I32, {4});
    const infernix::Tensor Pf(d.p, infernix::DType::FP32, {4});
    infernix::Tensor O(d.p, infernix::DType::I32, {8, 4});
    infernix::Tensor Obad(d.p, infernix::DType::I32, {7, 4});
    auto rejects = [&](auto&& call, const std::string& what) {
        bool threw = false;
        try {
            call();
        } catch (const std::exception&) {
            threw = true;
        }
        check(threw, "wrapper rejects " + what);
    };
    rejects([&] { infernix::ops::window_indices(P, O, 0); }, "window 0");
    rejects([&] { infernix::ops::window_indices(P, Obad, 8); }, "out shape");
    rejects([&] { infernix::ops::window_indices(Pf, O, 8); }, "positions dtype");
}

}  // namespace

INFERNIX_OP_TEST(window_indices) {
    if (infernix::test::cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    for (int T : {1, 4, 8, 16, 128}) run_case(T, 128, 0, "window=128 T=" + std::to_string(T));
    run_case(4, 128, 5000, "window=128 offset");
    run_case(4, 1, 0, "window=1");
    run_case(4, 7, 3, "window=7 offset 3");
    wrapper_validation();
    if (failures == 0) {
        std::printf("window_indices: PASS\n");
        return 0;
    }
    std::fprintf(stderr, "window_indices: %d failure(s)\n", failures);
    return 1;
}
