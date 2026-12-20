// NemoChonk FP8 E4M3FN DSA KV cache + FP8 indexer scores oracle test.
// Verifies dsa_quantize_fp8_rows, FP8 indexer_scores (TC d=128 + scalar fallback), and FP8
// dsa_attention_maybe_sparse (Flash-MQA D=256 H=16 split-K / non-split-K + general fallback)
// directly against independent FP64 oracles over the stored FP8 codes and scales.

#include "infernix/ops/dsa_attention.h"
#include "infernix/ops/indexer_scores.h"

#include "core/arena.h"
#include "core/tensor.h"
#include "ops/op_family.h"
#include "ops/op_tester.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <random>
#include <vector>

namespace {

using infernix::DType;
using infernix::Tensor;

__nv_bfloat16 to_bf16(float x) { return __float2bfloat16_rn(x); }
float from_bf16(__nv_bfloat16 x) { return __bfloat162float(x); }
float from_fp8(std::uint8_t code) {
    __nv_fp8_e4m3 f;
    f.__x = code;
    return static_cast<float>(f);
}

template <typename T>
T* dev_alloc(std::size_t n) {
    T* p = nullptr;
    if (cudaMalloc(&p, n * sizeof(T)) != cudaSuccess) {
        std::fprintf(stderr, "cudaMalloc failed\n");
        std::exit(1);
    }
    return p;
}

template <typename T>
void dev_up(T* dst, const std::vector<T>& src) {
    if (cudaMemcpy(dst, src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice) != cudaSuccess) {
        std::fprintf(stderr, "cudaMemcpy H2D failed\n");
        std::exit(1);
    }
}

template <typename T>
std::vector<T> dev_down(const T* src, std::size_t n) {
    std::vector<T> out(n);
    if (cudaMemcpy(out.data(), src, n * sizeof(T), cudaMemcpyDeviceToHost) != cudaSuccess) {
        std::fprintf(stderr, "cudaMemcpy D2H failed\n");
        std::exit(1);
    }
    return out;
}

void check_quantize(int d, int rows) {
    std::mt19937 rng(101 + d * 7 + rows);
    std::normal_distribution<float> nd(0.0F, 1.5F);
    std::vector<__nv_bfloat16> h_in(static_cast<std::size_t>(d) * rows);
    for (auto& v : h_in) v = to_bf16(nd(rng));

    auto* d_in  = dev_alloc<__nv_bfloat16>(h_in.size());
    auto* d_fp8 = dev_alloc<std::uint8_t>(h_in.size());
    auto* d_sc  = dev_alloc<float>(rows);
    dev_up(d_in, h_in);

    Tensor tin(d_in, DType::BF16, {d, rows});
    Tensor tfp8(d_fp8, DType::FP8_E4M3FN, {d, rows});
    Tensor tsc(d_sc, DType::FP32, {rows});
    infernix::ops::dsa_quantize_fp8_rows(tin, tfp8, tsc);
    if (cudaDeviceSynchronize() != cudaSuccess) {
        std::fprintf(stderr, "CUDA sync failed (quantize)\n");
        std::exit(1);
    }

    auto got_fp8 = dev_down(d_fp8, h_in.size());
    auto got_sc  = dev_down(d_sc, rows);
    double se = 0.0, sr = 0.0;
    for (int r = 0; r < rows; ++r) {
        if (!std::isfinite(got_sc[r]) || got_sc[r] <= 0.0F) {
            std::fprintf(stderr, "FAIL: non-positive/non-finite FP8 scale at row %d\n", r);
            std::exit(1);
        }
        for (int i = 0; i < d; ++i) {
            const std::size_t idx = static_cast<std::size_t>(r) * d + i;
            const double ref      = from_bf16(h_in[idx]);
            const double dec      = static_cast<double>(from_fp8(got_fp8[idx])) * got_sc[r];
            se += (dec - ref) * (dec - ref);
            sr += ref * ref;
        }
    }
    const double rel_rms = std::sqrt(se / std::max(sr, 1e-30));
    std::printf("dsa_quantize_fp8 [%d, %d]: rel_rms=%.3e\n", d, rows, rel_rms);
    if (!std::isfinite(rel_rms) || rel_rms > 3.5e-2) {
        std::fprintf(stderr, "FAIL: dsa_quantize_fp8 rel_rms=%.3e\n", rel_rms);
        std::exit(1);
    }
    cudaFree(d_in); cudaFree(d_fp8); cudaFree(d_sc);
}

void check_indexer_fp8(int heads, int d, int n, int T) {
    std::mt19937 rng(303 + heads * 13 + d * 5 + n + T);
    std::normal_distribution<float> nd(0.0F, 0.7F);
    std::vector<__nv_bfloat16> h_q(static_cast<std::size_t>(d) * heads * T);
    std::vector<__nv_bfloat16> h_k_bf16(static_cast<std::size_t>(d) * n);
    std::vector<__nv_bfloat16> h_w(static_cast<std::size_t>(heads) * T);
    for (auto& v : h_q) v = to_bf16(nd(rng));
    for (auto& v : h_k_bf16) v = to_bf16(nd(rng));
    for (auto& v : h_w) v = to_bf16(nd(rng));
    const float wts_scale = 1.0F / (std::sqrt(static_cast<float>(d)) * std::sqrt(static_cast<float>(heads)));

    auto* d_q   = dev_alloc<__nv_bfloat16>(h_q.size());
    auto* d_kb  = dev_alloc<__nv_bfloat16>(h_k_bf16.size());
    auto* d_k8  = dev_alloc<std::uint8_t>(h_k_bf16.size());
    auto* d_ks  = dev_alloc<float>(n);
    auto* d_w   = dev_alloc<__nv_bfloat16>(h_w.size());
    auto* d_out = dev_alloc<float>(static_cast<std::size_t>(n) * T);
    dev_up(d_q, h_q);
    dev_up(d_kb, h_k_bf16);
    dev_up(d_w, h_w);

    Tensor tq(d_q, DType::BF16, {d, heads, T});
    Tensor tkb(d_kb, DType::BF16, {d, n});
    Tensor tk8(d_k8, DType::FP8_E4M3FN, {d, n});
    Tensor tks(d_ks, DType::FP32, {n});
    Tensor tw(d_w, DType::BF16, {heads, T});
    Tensor tout(d_out, DType::FP32, {n, T});

    infernix::ops::dsa_quantize_fp8_rows(tkb, tk8, tks);
    infernix::ops::indexer_scores(tq, tk8, tw, tout, heads, d, wts_scale, nullptr, &tks);
    if (cudaDeviceSynchronize() != cudaSuccess) {
        std::fprintf(stderr, "CUDA sync failed (indexer_fp8)\n");
        std::exit(1);
    }

    auto h_k8  = dev_down(d_k8, h_k_bf16.size());
    auto h_ks  = dev_down(d_ks, n);
    auto h_out = dev_down(d_out, static_cast<std::size_t>(n) * T);

    // Independent FP64 oracle from stored FP8 codes & scales.
    double se = 0.0, sr = 0.0, max_abs = 0.0;
    for (int t = 0; t < T; ++t) {
        for (int ki = 0; ki < n; ++ki) {
            double acc = 0.0;
            for (int h = 0; h < heads; ++h) {
                double dot = 0.0;
                for (int i = 0; i < d; ++i) {
                    const double qv = from_bf16(h_q[(static_cast<std::size_t>(t) * heads + h) * d + i]);
                    const double kv = static_cast<double>(from_fp8(h_k8[static_cast<std::size_t>(ki) * d + i])) *
                                      static_cast<double>(h_ks[ki]);
                    dot += qv * kv;
                }
                const double w = from_bf16(to_bf16(from_bf16(h_w[h + heads * t]) * wts_scale));
                acc += std::max(dot, 0.0) * w;
            }
            const double got = h_out[static_cast<std::size_t>(t) * n + ki];
            const double diff = got - acc;
            max_abs = std::max(max_abs, std::abs(diff));
            se += diff * diff;
            sr += acc * acc;
        }
    }
    const double rel_rms = std::sqrt(se / std::max(sr, 1e-30));
    std::printf("indexer_scores_fp8 H=%d D=%d n=%d T=%d: rel_rms=%.3e max_abs=%.3e\n", heads, d, n,
                T, rel_rms, max_abs);
    if (!std::isfinite(rel_rms) || rel_rms > 2.0e-3) {
        std::fprintf(stderr, "FAIL: indexer_scores_fp8 rel_rms=%.3e\n", rel_rms);
        std::exit(1);
    }
    cudaFree(d_q); cudaFree(d_kb); cudaFree(d_k8); cudaFree(d_ks); cudaFree(d_w); cudaFree(d_out);
}

void check_dsa_attn_fp8(int d, int heads, int n, int T, int topk, bool sparse) {
    std::mt19937 rng(505 + d * 3 + heads * 7 + n + T * 11 + topk);
    std::normal_distribution<float> nd(0.0F, 0.6F);
    std::vector<__nv_bfloat16> h_q(static_cast<std::size_t>(d) * heads * T);
    std::vector<__nv_bfloat16> h_kb(static_cast<std::size_t>(d) * n);
    std::vector<__nv_bfloat16> h_vb(static_cast<std::size_t>(d) * n);
    for (auto& v : h_q) v = to_bf16(nd(rng));
    for (auto& v : h_kb) v = to_bf16(nd(rng));
    for (auto& v : h_vb) v = to_bf16(nd(rng));
    const float scale = 1.0F / std::sqrt(static_cast<float>(d));
    const int start_pos = n - T;

    std::vector<std::int32_t> h_idx;
    if (sparse) {
        h_idx.resize(static_cast<std::size_t>(topk) * T, -1);
        for (int t = 0; t < T; ++t) {
            const int lim = start_pos + t + 1;
            const int take = std::min(topk, lim);
            for (int j = 0; j < take; ++j) {
                h_idx[static_cast<std::size_t>(t) * topk + j] = (j * 7 + t * 3) % lim;
            }
        }
    }

    auto* d_q   = dev_alloc<__nv_bfloat16>(h_q.size());
    auto* d_kb  = dev_alloc<__nv_bfloat16>(h_kb.size());
    auto* d_vb  = dev_alloc<__nv_bfloat16>(h_vb.size());
    auto* d_k8  = dev_alloc<std::uint8_t>(h_kb.size());
    auto* d_v8  = dev_alloc<std::uint8_t>(h_vb.size());
    auto* d_ks  = dev_alloc<float>(n);
    auto* d_vs  = dev_alloc<float>(n);
    auto* d_out = dev_alloc<__nv_bfloat16>(h_q.size());
    std::int32_t* d_idx = sparse ? dev_alloc<std::int32_t>(h_idx.size()) : nullptr;

    dev_up(d_q, h_q); dev_up(d_kb, h_kb); dev_up(d_vb, h_vb);
    if (sparse) dev_up(d_idx, h_idx);

    Tensor tq(d_q, DType::BF16, {d, heads, T});
    Tensor tkb(d_kb, DType::BF16, {d, n});
    Tensor tvb(d_vb, DType::BF16, {d, n});
    Tensor tk8(d_k8, DType::FP8_E4M3FN, {d, n});
    Tensor tv8(d_v8, DType::FP8_E4M3FN, {d, n});
    Tensor tks(d_ks, DType::FP32, {n});
    Tensor tvs(d_vs, DType::FP32, {n});
    Tensor tout(d_out, DType::BF16, {d, heads, T});
    Tensor tidx;
    if (sparse) tidx = Tensor(d_idx, DType::I32, {topk, T});

    infernix::DeviceArena arena(32ULL << 20);
    infernix::ops::dsa_quantize_fp8_rows(tkb, tk8, tks);
    infernix::ops::dsa_quantize_fp8_rows(tvb, tv8, tvs);
    infernix::ops::dsa_attention_maybe_sparse(tq, tk8, tv8, sparse ? &tidx : nullptr, start_pos,
                                              tout, scale, nullptr, &arena, &tks, &tvs);
    if (cudaDeviceSynchronize() != cudaSuccess) {
        std::fprintf(stderr, "CUDA sync failed (dsa_attn_fp8)\n");
        std::exit(1);
    }

    auto h_k8  = dev_down(d_k8, h_kb.size());
    auto h_v8  = dev_down(d_v8, h_vb.size());
    auto h_ks  = dev_down(d_ks, n);
    auto h_vs  = dev_down(d_vs, n);
    auto h_out = dev_down(d_out, h_q.size());

    // Independent FP64 oracle from stored FP8 K/V codes & scales.
    double se = 0.0, sr = 0.0, max_abs = 0.0;
    const int k_cnt = sparse ? topk : n;
    std::vector<double> sc(k_cnt);
    for (int t = 0; t < T; ++t) {
        const int causal_len = std::min(n, start_pos + t + 1);
        for (int h = 0; h < heads; ++h) {
            double m = -1e300;
            for (int j = 0; j < k_cnt; ++j) {
                const int id = sparse ? h_idx[static_cast<std::size_t>(t) * topk + j]
                                      : (j < causal_len ? j : -1);
                if (id < 0 || id >= n) { sc[j] = -1e300; continue; }
                double dot = 0.0;
                for (int i = 0; i < d; ++i) {
                    const double qv = from_bf16(h_q[(static_cast<std::size_t>(t) * heads + h) * d + i]);
                    const double kv = static_cast<double>(from_fp8(h_k8[static_cast<std::size_t>(id) * d + i])) *
                                      static_cast<double>(h_ks[id]);
                    dot += qv * kv;
                }
                sc[j] = dot * scale;
                m = std::max(m, sc[j]);
            }
            double l = 0.0;
            for (int j = 0; j < k_cnt; ++j) {
                sc[j] = sc[j] > -1e200 ? std::exp(sc[j] - m) : 0.0;
                l += sc[j];
            }
            const double inv = l > 0.0 ? 1.0 / l : 0.0;
            for (int i = 0; i < d; ++i) {
                double acc = 0.0;
                for (int j = 0; j < k_cnt; ++j) {
                    if (sc[j] == 0.0) continue;
                    const int id = sparse ? h_idx[static_cast<std::size_t>(t) * topk + j] : j;
                    const double vv = static_cast<double>(from_fp8(h_v8[static_cast<std::size_t>(id) * d + i])) *
                                      static_cast<double>(h_vs[id]);
                    acc += sc[j] * vv;
                }
                const double ref  = acc * inv;
                const double got  = from_bf16(h_out[(static_cast<std::size_t>(t) * heads + h) * d + i]);
                const double diff = got - ref;
                max_abs = std::max(max_abs, std::abs(diff));
                se += diff * diff;
                sr += ref * ref;
            }
        }
    }
    const double rel_rms = std::sqrt(se / std::max(sr, 1e-30));
    std::printf("dsa_attn_fp8 D=%d H=%d n=%d T=%d sparse=%d: rel_rms=%.3e max_abs=%.3e\n", d, heads,
                n, T, sparse ? 1 : 0, rel_rms, max_abs);
    if (!std::isfinite(rel_rms) || rel_rms > 5.0e-3) {
        std::fprintf(stderr, "FAIL: dsa_attn_fp8 rel_rms=%.3e\n", rel_rms);
        std::exit(1);
    }

    cudaFree(d_q); cudaFree(d_kb); cudaFree(d_vb); cudaFree(d_k8); cudaFree(d_v8);
    cudaFree(d_ks); cudaFree(d_vs); cudaFree(d_out);
    if (d_idx != nullptr) cudaFree(d_idx);
}

} // namespace

INFERNIX_OP_TEST(dsa_fp8) {
    if (infernix::test::cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    check_quantize(128, 513);
    check_quantize(256, 513);
    check_indexer_fp8(4, 128, 513, 1);
    check_indexer_fp8(4, 128, 1029, 17);
    check_indexer_fp8(4, 64, 129, 5);
    check_dsa_attn_fp8(256, 16, 256, 4, 256, false);
    check_dsa_attn_fp8(256, 16, 513, 4, 128, true);
    check_dsa_attn_fp8(256, 16, 513, 16, 128, true);
    check_dsa_attn_fp8(64, 4, 65, 3, 32, true);
    std::printf("PASS: test_dsa_fp8\n");
    return 0;
}
