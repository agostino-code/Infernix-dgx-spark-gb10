// DeepSeek-V4.1 Engram n-gram hash against an exact oracle (ds41_ref.py EngramHash.__call__;
// design §4):
//
//   c[i] = token_map[ids[i]];  tok[j] = (t >= j) ? c[t-j] : pad;  prod[j] = tok[j] * mult[j, L]
//   rolling_i = prod[0] ^ ... ^ prod[i];  out[(i-1)*heads + h, t] =
//       offsets[(i-1)*heads + h, L] + rolling_i mod primes[h, i-1, L]      (non-negative remainder)
//
// Cases: Vocab 100, pad 2, 4 orders, 8 heads, 2 layers at T = 1, 4, 8 for both layers; large
// multipliers near the reference bound (int64 wraparound in the product and the XOR) and
// compressed ids up to 99091; wrapper validation (orders 1, a wrong primes shape, a wrong out
// dtype, a layer out of range). Exact integer arithmetic, compared exactly.
//
// Criteria: the mapping is deterministic integer arithmetic (I64 wraparound as torch's), so the
// output is compared for exact equality.

#include "infernix/ops/engram_hash.h"

#include "core/tensor.h"
#include "ops/op_family.h"
#include "ops/op_tester.h"

#include <cuda_runtime.h>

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

std::int64_t wrap_mul(std::int64_t a, std::int64_t b) {
    return static_cast<std::int64_t>(static_cast<std::uint64_t>(a) * static_cast<std::uint64_t>(b));
}
std::int64_t wrap_xor(std::int64_t a, std::int64_t b) {
    return static_cast<std::int64_t>(static_cast<std::uint64_t>(a) ^ static_cast<std::uint64_t>(b));
}

void run_case(std::uint32_t& state, int T, int orders, int heads, int layers, int max_map_value,
              bool large_mult, const std::string& tag) {
    const int vocab = 100;
    std::vector<std::int32_t> token_map(vocab), ids(T);
    for (auto& v : token_map) v = static_cast<std::int32_t>((lcg(state) >> 4) % static_cast<std::uint32_t>(max_map_value + 1));
    for (auto& v : ids) v = static_cast<std::int32_t>((lcg(state) >> 4) % static_cast<std::uint32_t>(vocab));
    std::vector<std::int64_t> multipliers(static_cast<std::size_t>(orders) * layers);
    const std::int64_t bound = (9223372036854775807LL / vocab) / 2;
    for (auto& m : multipliers) {
        std::uint32_t r = lcg(state);
        if (large_mult) m = static_cast<std::int64_t>(((r >> 3) * 2ULL + 1ULL) % static_cast<std::uint64_t>(bound * 2)) * 2 + 1;
        else m = static_cast<std::int64_t>((r >> 4) % 1000000u) * 2 + 1;
    }
    std::vector<std::int64_t> primes(static_cast<std::size_t>(heads) * (orders - 1) * layers);
    for (auto& p : primes) p = 97 + static_cast<std::int64_t>((lcg(state) >> 4) % 9000u);
    const int nb = heads * (orders - 1);
    std::vector<std::int64_t> offsets(static_cast<std::size_t>(nb) * layers);
    for (int l = 0; l < layers; ++l)
        for (int k = 0; k < nb; ++k)
            offsets[static_cast<std::size_t>(k) + static_cast<std::size_t>(nb) * l] =
                static_cast<std::int64_t>(k) * 1000000 + l * 500000;
    const std::int64_t pad = 2;
    for (int layer = 0; layer < layers; ++layer) {
        std::vector<std::int64_t> ref(static_cast<std::size_t>(nb) * T);
        for (int t = 0; t < T; ++t) {
            std::int64_t prod[16];
            for (int j = 0; j < orders; ++j) {
                const std::int64_t tok = t >= j ? token_map[static_cast<std::size_t>(ids[t - j])] : pad;
                prod[j] = wrap_mul(tok, multipliers[static_cast<std::size_t>(j) + static_cast<std::size_t>(orders) * layer]);
            }
            std::int64_t rolling = prod[0];
            for (int i = 1; i < orders; ++i) {
                rolling = wrap_xor(rolling, prod[i]);
                for (int h = 0; h < heads; ++h) {
                    const std::int64_t p = primes[static_cast<std::size_t>(h) +
                                                  static_cast<std::size_t>(heads) *
                                                      (static_cast<std::size_t>(i - 1) +
                                                       static_cast<std::size_t>(orders - 1) * layer)];
                    std::int64_t r = rolling % p;
                    if (r < 0) r += p;
                    const int k = (i - 1) * heads + h;
                    ref[static_cast<std::size_t>(k) + static_cast<std::size_t>(nb) * t] =
                        offsets[static_cast<std::size_t>(k) + static_cast<std::size_t>(nb) * layer] + r;
                }
            }
        }
        try {
            Device d_i(static_cast<std::size_t>(T) * 4), d_m(static_cast<std::size_t>(vocab) * 4),
                d_mu(multipliers.size() * 8), d_p(primes.size() * 8), d_o(offsets.size() * 8),
                d_r(ref.size() * 8);
            if (cudaMemcpy(d_i.p, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess ||
                cudaMemcpy(d_m.p, token_map.data(), token_map.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess ||
                cudaMemcpy(d_mu.p, multipliers.data(), multipliers.size() * 8, cudaMemcpyHostToDevice) != cudaSuccess ||
                cudaMemcpy(d_p.p, primes.data(), primes.size() * 8, cudaMemcpyHostToDevice) != cudaSuccess ||
                cudaMemcpy(d_o.p, offsets.data(), offsets.size() * 8, cudaMemcpyHostToDevice) != cudaSuccess) {
                check(false, tag + ": cudaMemcpy");
                return;
            }
            const infernix::Tensor I(d_i.p, infernix::DType::I32, {T});
            const infernix::Tensor M(d_m.p, infernix::DType::I32, {vocab});
            const infernix::Tensor MU(d_mu.p, infernix::DType::I64, {orders, layers});
            const infernix::Tensor P(d_p.p, infernix::DType::I64, {heads, orders - 1, layers});
            const infernix::Tensor O(d_o.p, infernix::DType::I64, {nb, layers});
            infernix::Tensor R(d_r.p, infernix::DType::I64, {nb, T});
            infernix::ops::engram_hash(I, M, MU, P, O, R, layer, orders, heads, layers, pad);
            if (cudaDeviceSynchronize() != cudaSuccess) {
                check(false, tag + ": cudaDeviceSynchronize");
                return;
            }
            std::vector<std::int64_t> got(ref.size());
            if (cudaMemcpy(got.data(), d_r.p, got.size() * 8, cudaMemcpyDeviceToHost) != cudaSuccess) {
                check(false, tag + ": cudaMemcpy out");
                return;
            }
            std::size_t bad = 0;
            for (std::size_t i = 0; i < ref.size(); ++i)
                if (got[i] != ref[i]) {
                    if (bad < 4)
                        std::fprintf(stderr, "  %s layer=%d: element %zu got %lld ref %lld\n", tag.c_str(),
                                     layer, i, static_cast<long long>(got[i]),
                                     static_cast<long long>(ref[i]));
                    ++bad;
                }
            check(bad == 0, tag + " layer=" + std::to_string(layer) + ": exact (" +
                                std::to_string(bad) + " differing)");
        } catch (const std::exception& e) {
            check(false, tag + ": " + e.what());
        }
    }
}

void wrapper_validation() {
    Device d(1 << 20);
    const infernix::Tensor I(d.p, infernix::DType::I32, {4});
    const infernix::Tensor M(d.p, infernix::DType::I32, {100});
    const infernix::Tensor MU(d.p, infernix::DType::I64, {4, 2});
    const infernix::Tensor P(d.p, infernix::DType::I64, {8, 3, 2});
    const infernix::Tensor O(d.p, infernix::DType::I64, {24, 2});
    infernix::Tensor R(d.p, infernix::DType::I64, {24, 4});
    infernix::Tensor Rbad(d.p, infernix::DType::I64, {24, 3});
    const infernix::Tensor Pf(d.p, infernix::DType::I64, {8, 2, 2});
    auto rejects = [&](auto&& call, const std::string& what) {
        bool threw = false;
        try {
            call();
        } catch (const std::exception&) {
            threw = true;
        }
        check(threw, "wrapper rejects " + what);
    };
    rejects([&] { infernix::ops::engram_hash(I, M, MU, P, O, R, 0, 1, 8, 2, 2); }, "orders 1");
    rejects([&] { infernix::ops::engram_hash(I, M, MU, Pf, O, R, 0, 4, 8, 2, 2); }, "primes shape");
    rejects([&] { infernix::ops::engram_hash(I, M, MU, P, O, Rbad, 0, 4, 8, 2, 2); }, "out shape");
    rejects([&] { infernix::ops::engram_hash(I, M, MU, P, O, R, 2, 4, 8, 2, 2); }, "layer out of range");
}

}  // namespace

INFERNIX_OP_TEST(engram_hash) {
    if (infernix::test::cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    std::uint32_t state = 0x1234567U;
    run_case(state, 1, 4, 8, 2, 31, false, "T=1");
    run_case(state, 4, 4, 8, 2, 31, false, "T=4");
    run_case(state, 8, 4, 8, 2, 31, false, "T=8");
    run_case(state, 8, 4, 8, 2, 99091, true, "T=8 large multipliers");
    wrapper_validation();
    if (failures == 0) {
        std::printf("engram_hash: PASS\n");
        return 0;
    }
    std::fprintf(stderr, "engram_hash: %d failure(s)\n", failures);
    return 1;
}
