// Independent FP64 oracle test for MXFP4 latent MoE (mxfp4_moe_batch + mxfp4_moe_prefill).
#include "core/arena.h"
#include "core/device.h"
#include "core/tensor.h"
#include "infernix/ops/mxfp4_moe.h"
#include "ops/op_family.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace {

using infernix::DType;
using infernix::Tensor;
using infernix::WorkspaceArena;

__nv_bfloat16 to_bf16(float x) { return __float2bfloat16_rn(x); }
float from_bf16(__nv_bfloat16 x) { return __bfloat162float(x); }

double e2m1_decode(std::uint8_t nibble) {
    static constexpr double kLut[16] = {
        0.0,  0.5,  1.0,  1.5,  2.0,  3.0,  4.0,  6.0,
        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    };
    return kLut[nibble & 0xFU];
}

double ue8m0_decode(std::uint8_t s) {
    if (s == 0U) return std::ldexp(1.0, -127);
    return std::ldexp(1.0, static_cast<int>(s) - 127);
}

double weight_at(const std::vector<std::uint8_t>& codes,
                 const std::vector<std::uint8_t>& scales,
                 std::int32_t row, std::int32_t col, std::int32_t k) {
    const std::int32_t groups = k / 32;
    const std::size_t c_idx = static_cast<std::size_t>(row) * (k / 2) + (col / 2);
    const std::uint8_t byte = codes[c_idx];
    const std::uint8_t nib = (col & 1) == 0 ? (byte & 0xFU) : ((byte >> 4) & 0xFU);
    const std::size_t s_idx = static_cast<std::size_t>(row >> 4) * groups * 16 +
                              static_cast<std::size_t>(col >> 5) * 16 + (row & 15);
    return e2m1_decode(nib) * ue8m0_decode(scales[s_idx]);
}

template <class T>
T* dev_alloc(std::size_t count) {
    T* ptr = nullptr;
    if (cudaMalloc(&ptr, count * sizeof(T)) != cudaSuccess) {
        std::fprintf(stderr, "cudaMalloc failed\n");
        std::exit(1);
    }
    return ptr;
}

template <class T>
void dev_upload(T* dst, const std::vector<T>& src) {
    if (cudaMemcpy(dst, src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice) != cudaSuccess) {
        std::fprintf(stderr, "H2D failed\n");
        std::exit(1);
    }
}

template <class T>
std::vector<T> dev_download(const T* src, std::size_t count) {
    std::vector<T> out(count);
    if (cudaMemcpy(out.data(), src, count * sizeof(T), cudaMemcpyDeviceToHost) != cudaSuccess) {
        std::fprintf(stderr, "D2H failed\n");
        std::exit(1);
    }
    return out;
}

struct ExpertHost {
    std::vector<std::uint8_t> w1_codes;
    std::vector<std::uint8_t> w1_scales;
    std::vector<std::uint8_t> w2_codes;
    std::vector<std::uint8_t> w2_scales;
    std::uint8_t* d_w1_c = nullptr;
    std::uint8_t* d_w1_s = nullptr;
    std::uint8_t* d_w2_c = nullptr;
    std::uint8_t* d_w2_s = nullptr;
};

int run_case(std::int32_t tokens, bool use_prefill, std::uint32_t seed) {
    constexpr std::int32_t kExperts = 16;
    constexpr std::int32_t kTopK    = 4;
    constexpr std::int32_t kLatent  = 64;
    constexpr std::int32_t kInter   = 128;
    constexpr float kClamp          = 3.0F;

    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> x_dist(-0.5F, 0.5F);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_int_distribution<int> scale_dist(122, 128);
    std::uniform_int_distribution<int> exp_dist(0, kExperts - 1);
    std::uniform_real_distribution<float> w_dist(0.05F, 0.5F);

    std::vector<ExpertHost> exps(kExperts);
    std::vector<std::uint64_t> h_table(kExperts * 4);
    for (std::int32_t e = 0; e < kExperts; ++e) {
        auto& eh = exps[e];
        eh.w1_codes.resize(static_cast<std::size_t>(kInter) * (kLatent / 2));
        eh.w1_scales.resize(static_cast<std::size_t>(kInter / 16) * (kLatent / 32) * 16);
        eh.w2_codes.resize(static_cast<std::size_t>(kLatent) * (kInter / 2));
        eh.w2_scales.resize(static_cast<std::size_t>(kLatent / 16) * (kInter / 32) * 16);
        for (auto& b : eh.w1_codes) b = static_cast<std::uint8_t>(byte_dist(rng));
        for (auto& b : eh.w1_scales) b = static_cast<std::uint8_t>(scale_dist(rng));
        for (auto& b : eh.w2_codes) b = static_cast<std::uint8_t>(byte_dist(rng));
        for (auto& b : eh.w2_scales) b = static_cast<std::uint8_t>(scale_dist(rng));

        eh.d_w1_c = dev_alloc<std::uint8_t>(eh.w1_codes.size());
        eh.d_w1_s = dev_alloc<std::uint8_t>(eh.w1_scales.size());
        eh.d_w2_c = dev_alloc<std::uint8_t>(eh.w2_codes.size());
        eh.d_w2_s = dev_alloc<std::uint8_t>(eh.w2_scales.size());
        dev_upload(eh.d_w1_c, eh.w1_codes);
        dev_upload(eh.d_w1_s, eh.w1_scales);
        dev_upload(eh.d_w2_c, eh.w2_codes);
        dev_upload(eh.d_w2_s, eh.w2_scales);
        h_table[e * 4 + 0] = reinterpret_cast<std::uint64_t>(eh.d_w1_c);
        h_table[e * 4 + 1] = reinterpret_cast<std::uint64_t>(eh.d_w1_s);
        h_table[e * 4 + 2] = reinterpret_cast<std::uint64_t>(eh.d_w2_c);
        h_table[e * 4 + 3] = reinterpret_cast<std::uint64_t>(eh.d_w2_s);
    }

    std::vector<__nv_bfloat16> h_x(static_cast<std::size_t>(kLatent) * tokens);
    for (auto& v : h_x) v = to_bf16(x_dist(rng));

    std::vector<std::int32_t> h_idx(static_cast<std::size_t>(kTopK) * tokens);
    std::vector<float> h_wt(static_cast<std::size_t>(kTopK) * tokens);
    for (std::int32_t t = 0; t < tokens; ++t) {
        std::vector<bool> used(kExperts, false);
        for (std::int32_t j = 0; j < kTopK; ++j) {
            int e = exp_dist(rng);
            while (used[e]) e = (e + 1) % kExperts;
            used[e] = true;
            h_idx[t * kTopK + j] = e;
            h_wt[t * kTopK + j] = w_dist(rng);
        }
    }

    // Independent FP64 oracle.
    std::vector<double> ref_acc(static_cast<std::size_t>(kLatent) * tokens, 0.0);
    for (std::int32_t t = 0; t < tokens; ++t) {
        for (std::int32_t j = 0; j < kTopK; ++j) {
            const std::int32_t e = h_idx[t * kTopK + j];
            const double wt = static_cast<double>(h_wt[t * kTopK + j]);
            const auto& eh = exps[e];
            std::vector<double> act(kInter, 0.0);
            for (std::int32_t r = 0; r < kInter; ++r) {
                double sum = 0.0;
                for (std::int32_t k = 0; k < kLatent; ++k) {
                    const double xv = static_cast<double>(from_bf16(h_x[t * kLatent + k]));
                    sum += weight_at(eh.w1_codes, eh.w1_scales, r, k, kLatent) * xv;
                }
                const double h = static_cast<double>(from_bf16(to_bf16(static_cast<float>(sum))));
                const double c = static_cast<double>(kClamp) * std::tanh(h / static_cast<double>(kClamp));
                const double rr = c > 0.0 ? c : 0.0;
                act[r] = static_cast<double>(from_bf16(to_bf16(static_cast<float>(rr * rr))));
            }
            for (std::int32_t r = 0; r < kLatent; ++r) {
                double sum = 0.0;
                for (std::int32_t k = 0; k < kInter; ++k) {
                    sum += weight_at(eh.w2_codes, eh.w2_scales, r, k, kInter) * act[k];
                }
                const double part = static_cast<double>(from_bf16(to_bf16(static_cast<float>(sum))));
                ref_acc[t * kLatent + r] += part * wt;
            }
        }
    }

    auto* d_x     = dev_alloc<__nv_bfloat16>(h_x.size());
    auto* d_idx   = dev_alloc<std::int32_t>(h_idx.size());
    auto* d_wt    = dev_alloc<float>(h_wt.size());
    auto* d_table = dev_alloc<std::uint64_t>(h_table.size());
    auto* d_acc   = dev_alloc<float>(static_cast<std::size_t>(kLatent) * tokens);
    dev_upload(d_x, h_x);
    dev_upload(d_idx, h_idx);
    dev_upload(d_wt, h_wt);
    dev_upload(d_table, h_table);

    Tensor tx(d_x, DType::BF16, {kLatent, tokens});
    Tensor tidx(d_idx, DType::I32, {kTopK, tokens});
    Tensor twt(d_wt, DType::FP32, {kTopK, tokens});
    Tensor ttable(d_table, DType::I64, {kExperts * 4});
    Tensor tacc(d_acc, DType::FP32, {kLatent, tokens});

    if (use_prefill) {
        std::size_t ws_bytes = 32ULL << 20;
        WorkspaceArena arena(ws_bytes);
        infernix::ops::mxfp4_moe_prefill(tx, tidx, twt, ttable, kExperts, kTopK, kLatent, kInter,
                                         kClamp, arena, tacc, nullptr);
        cudaDeviceSynchronize();
    } else {
        std::size_t ws_bytes = 4ULL << 20;
        WorkspaceArena arena(ws_bytes);
        auto* d_act = dev_alloc<__nv_bfloat16>(static_cast<std::size_t>(kInter) * kTopK * tokens);
        auto* d_part = dev_alloc<__nv_bfloat16>(static_cast<std::size_t>(kLatent) * kTopK * tokens);
        Tensor tact(d_act, DType::BF16, {kInter, kTopK * tokens});
        Tensor tpart(d_part, DType::BF16, {kLatent, kTopK * tokens});
        infernix::ops::mxfp4_moe_batch(tx, tidx, twt, ttable, kExperts, kTopK, kLatent, kInter,
                                       kClamp, tact, tpart, tacc, nullptr, &arena);
        cudaDeviceSynchronize();
        cudaFree(d_act);
        cudaFree(d_part);
    }

    auto err = cudaGetLastError();
    if (err != cudaSuccess) {
        std::fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(err));
        return 1;
    }

    auto got = dev_download(d_acc, static_cast<std::size_t>(kLatent) * tokens);
    double max_abs = 0.0;
    double sq_err  = 0.0;
    double sq_ref  = 0.0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        const double d = static_cast<double>(got[i]) - ref_acc[i];
        max_abs = std::max(max_abs, std::abs(d));
        sq_err += d * d;
        sq_ref += ref_acc[i] * ref_acc[i];
    }
    const double rel_rms = std::sqrt(sq_err / std::max(sq_ref, 1e-30));
    std::printf("mxfp4_moe %s T=%d: rel_rms=%.3e max_abs=%.3e\n",
                use_prefill ? "prefill" : "batch  ", tokens, rel_rms, max_abs);

    cudaFree(d_x);
    cudaFree(d_idx);
    cudaFree(d_wt);
    cudaFree(d_table);
    cudaFree(d_acc);
    for (auto& eh : exps) {
        cudaFree(eh.d_w1_c);
        cudaFree(eh.d_w1_s);
        cudaFree(eh.d_w2_c);
        cudaFree(eh.d_w2_s);
    }

    if (rel_rms > 2e-2 || !std::isfinite(rel_rms)) {
        std::fprintf(stderr, "FAIL: rel_rms too high\n");
        return 1;
    }
    return 0;
}

} // namespace

INFERNIX_OP_TEST(mxfp4_moe) {
    if (run_case(1, false, 11) != 0) return 1;
    if (run_case(5, false, 22) != 0) return 1;
    if (run_case(32, true, 33) != 0) return 1;
    if (run_case(128, true, 44) != 0) return 1;
    return 0;
}
