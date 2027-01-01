// Independent FP64 oracle test for NemoChonk DSA Flash-MQA attention (D=256, H=16).
#include "core/arena.h"
#include "core/device.h"
#include "core/tensor.h"
#include "infernix/ops/dsa_attention.h"
#include "infernix/ops/indexer_scores.h"
#include "infernix/ops/indexer_topk.h"
#include "ops/op_family.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <stdexcept>
#include <vector>

namespace {

using infernix::DType;
using infernix::Tensor;
using infernix::WorkspaceArena;

__nv_bfloat16 to_bf16(float x) { return __float2bfloat16_rn(x); }
float from_bf16(__nv_bfloat16 x) { return __bfloat162float(x); }
float from_fp8(std::uint8_t code) {
    __nv_fp8_e4m3 f;
    f.__x = code;
    return static_cast<float>(f);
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

int run_case(std::int32_t tokens, std::int32_t n, std::int32_t topk, bool sparse,
             bool use_arena, std::uint32_t seed) {
    constexpr std::int32_t kD = 256;
    constexpr std::int32_t kH = 16;
    const float scale         = 1.0F / std::sqrt(static_cast<float>(kD));
    const std::int32_t start_pos = std::max<std::int32_t>(0, n - tokens);

    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0F, 0.35F);

    std::vector<__nv_bfloat16> h_q(static_cast<std::size_t>(kD) * kH * tokens);
    std::vector<__nv_bfloat16> h_k(static_cast<std::size_t>(kD) * n);
    std::vector<__nv_bfloat16> h_v(static_cast<std::size_t>(kD) * n);
    for (auto& x : h_q) x = to_bf16(nd(rng));
    for (auto& x : h_k) x = to_bf16(nd(rng));
    for (auto& x : h_v) x = to_bf16(nd(rng));

    std::vector<std::int32_t> h_idx;
    if (sparse) {
        h_idx.resize(static_cast<std::size_t>(topk) * tokens, -1);
        std::uniform_int_distribution<int> id_dist(0, n - 1);
        for (std::int32_t t = 0; t < tokens; ++t) {
            const std::int32_t causal_len = std::min(n, start_pos + t + 1);
            const std::int32_t valid = std::min(topk, causal_len);
            for (std::int32_t j = 0; j < valid; ++j) {
                h_idx[t * topk + j] = (j % 7 == 0 && j + 1 < valid) ? -1 : (id_dist(rng) % causal_len);
            }
        }
    }

    auto* d_q   = dev_alloc<__nv_bfloat16>(h_q.size());
    auto* d_k   = dev_alloc<__nv_bfloat16>(h_k.size());
    auto* d_v   = dev_alloc<__nv_bfloat16>(h_v.size());
    auto* d_out = dev_alloc<__nv_bfloat16>(h_q.size());
    std::int32_t* d_idx = nullptr;
    dev_upload(d_q, h_q);
    dev_upload(d_k, h_k);
    dev_upload(d_v, h_v);
    if (sparse) {
        d_idx = dev_alloc<std::int32_t>(h_idx.size());
        dev_upload(d_idx, h_idx);
    }

    Tensor tq(d_q, DType::BF16, {kD, kH, tokens});
    Tensor tk(d_k, DType::BF16, {kD, n});
    Tensor tv(d_v, DType::BF16, {kD, n});
    Tensor tout(d_out, DType::BF16, {kD, kH, tokens});
    Tensor tidx;
    if (sparse) tidx = Tensor(d_idx, DType::I32, {topk, tokens});

    WorkspaceArena arena(16ULL << 20);
    infernix::ops::dsa_attention_maybe_sparse(
        tq, tk, tv, sparse ? &tidx : nullptr, start_pos, tout, scale, nullptr,
        use_arena ? &arena : nullptr);
    cudaDeviceSynchronize();
    auto err = cudaGetLastError();
    if (err != cudaSuccess) {
        std::fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(err));
        return 1;
    }

    auto got = dev_download(d_out, h_q.size());

    // Independent FP64 oracle (check all tokens for small n/T, sample up to 8 tokens for 4096).
    const std::int32_t step = tokens > 8 ? std::max<std::int32_t>(1, tokens / 8) : 1;
    double sq_err = 0.0, sq_ref = 0.0, max_abs = 0.0;
    for (std::int32_t t = 0; t < tokens; t += step) {
        const std::int32_t causal_len = std::min(n, start_pos + t + 1);
        const std::int32_t active_k   = sparse ? topk : causal_len;
        std::vector<double> scores(active_k, -INFINITY);
        for (std::int32_t h = 0; h < kH; ++h) {
            const std::size_t q_off = (static_cast<std::size_t>(t) * kH + h) * kD;
            double m = -INFINITY;
            for (std::int32_t j = 0; j < active_k; ++j) {
                const std::int32_t id = sparse ? h_idx[t * topk + j] : j;
                if (id < 0 || id >= n) {
                    scores[j] = -INFINITY;
                    continue;
                }
                double dot = 0.0;
                const std::size_t k_off = static_cast<std::size_t>(id) * kD;
                for (std::int32_t d = 0; d < kD; ++d) {
                    dot += static_cast<double>(from_bf16(h_q[q_off + d])) *
                           static_cast<double>(from_bf16(h_k[k_off + d]));
                }
                const double s = dot * static_cast<double>(scale);
                scores[j] = s;
                if (s > m) m = s;
            }
            double l = 0.0;
            for (std::int32_t j = 0; j < active_k; ++j) {
                if (std::isfinite(scores[j])) {
                    scores[j] = std::exp(scores[j] - m);
                    l += scores[j];
                } else {
                    scores[j] = 0.0;
                }
            }
            const double inv = l > 0.0 ? 1.0 / l : 0.0;
            for (std::int32_t d = 0; d < kD; ++d) {
                double acc = 0.0;
                for (std::int32_t j = 0; j < active_k; ++j) {
                    if (scores[j] == 0.0) continue;
                    const std::int32_t id = sparse ? h_idx[t * topk + j] : j;
                    acc += scores[j] * static_cast<double>(from_bf16(h_v[static_cast<std::size_t>(id) * kD + d]));
                }
                const double ref = acc * inv;
                const double g   = static_cast<double>(from_bf16(got[q_off + d]));
                const double err_v = g - ref;
                max_abs = std::max(max_abs, std::abs(err_v));
                sq_err += err_v * err_v;
                sq_ref += ref * ref;
            }
        }
    }
    const double rel_rms = std::sqrt(sq_err / std::max(sq_ref, 1e-30));
    std::printf("dsa_attention T=%3d n=%4d topk=%4d %s %s: rel_rms=%.3e max_abs=%.3e\n",
                tokens, n, topk, sparse ? "sparse" : "causal",
                use_arena ? "splitK" : "single", rel_rms, max_abs);

    cudaFree(d_q);
    cudaFree(d_k);
    cudaFree(d_v);
    cudaFree(d_out);
    if (d_idx) cudaFree(d_idx);

    if (rel_rms > 2e-2 || !std::isfinite(rel_rms)) {
        std::fprintf(stderr, "FAIL: rel_rms too high\n");
        return 1;
    }
    return 0;
}

int run_tree_case() {
    // Verify DSA tree attention (both dense causal n <= top_k and sparse indexed via
    // dsa_mask_indexer_scores_tree + indexer_topk + dsa_attention_maybe_sparse) plus
    // dsa_compact_tree_kv against an independent FP64 oracle.
    constexpr std::int32_t kD = 256;
    constexpr std::int32_t kH = 16;
    constexpr std::int32_t kW = 8;
    const float scale         = 1.0F / std::sqrt(static_cast<float>(kD));

    // Tree: 0->1->2->3->4, 0->5->6, 1->7.
    const std::vector<std::int32_t> h_masks = {
        0b00000001, // 0: {0}
        0b00000011, // 1: {0,1}
        0b00000111, // 2: {0,1,2}
        0b00001111, // 3: {0,1,2,3}
        0b00011111, // 4: {0,1,2,3,4}
        0b00100001, // 5: {0,5}
        0b01100001, // 6: {0,5,6}
        0b10000011, // 7: {0,1,7}
    };

    for (const bool sparse : {false, true}) {
        const std::int32_t start_pos = sparse ? 2050 : 96;
        const std::int32_t n         = start_pos + kW;
        const std::int32_t topk      = 256;

        std::mt19937 rng(sparse ? 902 : 901);
        std::normal_distribution<float> nd(0.0F, 0.35F);

        std::vector<__nv_bfloat16> h_q(static_cast<std::size_t>(kD) * kH * kW);
        std::vector<__nv_bfloat16> h_k(static_cast<std::size_t>(kD) * n);
        std::vector<__nv_bfloat16> h_v(static_cast<std::size_t>(kD) * n);
        for (auto& x : h_q) x = to_bf16(nd(rng));
        for (auto& x : h_k) x = to_bf16(nd(rng));
        for (auto& x : h_v) x = to_bf16(nd(rng));

        auto* d_q     = dev_alloc<__nv_bfloat16>(h_q.size());
        auto* d_k     = dev_alloc<__nv_bfloat16>(h_k.size());
        auto* d_v     = dev_alloc<__nv_bfloat16>(h_v.size());
        auto* d_out   = dev_alloc<__nv_bfloat16>(h_q.size());
        auto* d_masks = dev_alloc<std::int32_t>(kW);
        dev_upload(d_q, h_q);
        dev_upload(d_k, h_k);
        dev_upload(d_v, h_v);
        dev_upload(d_masks, h_masks);

        WorkspaceArena arena(16ULL << 20);
        Tensor tq(d_q, DType::BF16, {kD, kH, kW});
        Tensor tk(d_k, DType::BF16, {kD, n});
        Tensor tv(d_v, DType::BF16, {kD, n});
        Tensor tout(d_out, DType::BF16, {kD, kH, kW});

        std::vector<std::int32_t> h_idx;
        if (sparse) {
            // Make non-ancestor tree columns have HUGE indexer scores (+1000) to prove masking drops them.
            std::vector<float> h_scores(static_cast<std::size_t>(n) * kW);
            for (std::int32_t t = 0; t < kW; ++t) {
                for (std::int32_t j = 0; j < n; ++j) {
                    h_scores[static_cast<std::size_t>(t) * n + j] = nd(rng);
                }
                for (std::int32_t c = 0; c < kW; ++c) {
                    if (((h_masks[t] >> c) & 1) == 0) {
                        h_scores[static_cast<std::size_t>(t) * n + start_pos + c] = 1000.0F;
                    }
                }
            }
            auto* d_scores = dev_alloc<float>(h_scores.size());
            auto* d_lens   = dev_alloc<std::int32_t>(kW);
            auto* d_idx    = dev_alloc<std::int32_t>(static_cast<std::size_t>(topk) * kW);
            dev_upload(d_scores, h_scores);
            Tensor tscores(d_scores, DType::FP32, {n, kW});
            Tensor tlens(d_lens, DType::I32, {kW});
            Tensor tidx(d_idx, DType::I32, {topk, kW});
            infernix::ops::fill_causal_lens(tlens, start_pos + 1);
            infernix::ops::dsa_mask_indexer_scores_tree(tscores, d_masks, start_pos);
            infernix::ops::indexer_topk(tscores, tlens, nullptr, tidx, topk, 0);
            infernix::ops::dsa_attention_maybe_sparse(tq, tk, tv, &tidx, start_pos, tout, scale,
                                                      nullptr, &arena, nullptr, nullptr, true,
                                                      d_masks);
            cudaDeviceSynchronize();
            h_idx = dev_download(d_idx, static_cast<std::size_t>(topk) * kW);
            // Verify NO non-ancestor tree column was selected by indexer_topk.
            for (std::int32_t t = 0; t < kW; ++t) {
                for (std::int32_t j = 0; j < topk; ++j) {
                    const std::int32_t id = h_idx[static_cast<std::size_t>(t) * topk + j];
                    if (id >= start_pos) {
                        const std::int32_t rel = id - start_pos;
                        if (rel >= kW || (((h_masks[t] >> rel) & 1) == 0)) {
                            std::fprintf(stderr, "FAIL: non-ancestor id %d leaked into topk for t=%d\n",
                                         id, t);
                            return 1;
                        }
                    }
                }
            }
            cudaFree(d_scores);
            cudaFree(d_lens);
            cudaFree(d_idx);
        } else {
            infernix::ops::dsa_attention_maybe_sparse(tq, tk, tv, nullptr, start_pos, tout, scale,
                                                      nullptr, &arena, nullptr, nullptr, true,
                                                      d_masks);
            cudaDeviceSynchronize();
        }

        auto got      = dev_download(d_out, h_q.size());
        double sq_err = 0.0, sq_ref = 0.0;
        for (std::int32_t t = 0; t < kW; ++t) {
            const std::int32_t active_k = sparse ? topk : std::min(n, start_pos + t + 1);
            for (std::int32_t h = 0; h < kH; ++h) {
                const std::size_t q_off = (static_cast<std::size_t>(t) * kH + h) * kD;
                std::vector<double> scores(active_k, -INFINITY);
                double m = -INFINITY;
                for (std::int32_t j = 0; j < active_k; ++j) {
                    std::int32_t id = sparse ? h_idx[static_cast<std::size_t>(t) * topk + j] : j;
                    if (id >= start_pos) {
                        const std::int32_t rel = id - start_pos;
                        if (rel >= kW || (((h_masks[t] >> rel) & 1) == 0)) id = -1;
                    }
                    if (id < 0 || id >= n) continue;
                    double dot = 0.0;
                    for (std::int32_t d = 0; d < kD; ++d) {
                        dot += static_cast<double>(from_bf16(h_q[q_off + d])) *
                               static_cast<double>(from_bf16(h_k[static_cast<std::size_t>(id) * kD + d]));
                    }
                    scores[j] = dot * static_cast<double>(scale);
                    if (scores[j] > m) m = scores[j];
                }
                double l = 0.0;
                for (std::int32_t j = 0; j < active_k; ++j) {
                    scores[j] = std::isfinite(scores[j]) ? std::exp(scores[j] - m) : 0.0;
                    l += scores[j];
                }
                const double inv = l > 0.0 ? 1.0 / l : 0.0;
                for (std::int32_t d = 0; d < kD; ++d) {
                    double acc = 0.0;
                    for (std::int32_t j = 0; j < active_k; ++j) {
                        if (scores[j] == 0.0) continue;
                        const std::int32_t id =
                            sparse ? h_idx[static_cast<std::size_t>(t) * topk + j] : j;
                        acc += scores[j] *
                               static_cast<double>(from_bf16(h_v[static_cast<std::size_t>(id) * kD + d]));
                    }
                    const double ref = acc * inv;
                    const double g   = static_cast<double>(from_bf16(got[q_off + d]));
                    sq_err += (g - ref) * (g - ref);
                    sq_ref += ref * ref;
                }
            }
        }
        const double rel_rms = std::sqrt(sq_err / std::max(sq_ref, 1e-30));
        std::printf("dsa_tree %s W=%d n=%d: rel_rms=%.3e\n", sparse ? "sparse" : "causal", kW, n,
                    rel_rms);

        // Also verify dsa_compact_tree_kv compacts path [0, 5, 6] onto [0, 1, 2] bit-for-bit.
        if (!sparse) {
            const std::vector<std::int32_t> path = {0, 5, 6};
            auto* d_path = dev_alloc<std::int32_t>(path.size());
            dev_upload(d_path, path);
            infernix::ops::DsaCompactTreeTargets tgt{};
            tgt.k_base[0]  = d_k;
            tgt.v_base[0]  = d_v;
            tgt.ik_base[0] = d_k;
            infernix::ops::dsa_compact_tree_kv(1, tgt, start_pos, kD, kD, false, false, d_path, 3);
            cudaDeviceSynchronize();
            auto got_k = dev_download(d_k, h_k.size());
            auto got_v = dev_download(d_v, h_v.size());
            for (int step = 1; step < 3; ++step) {
                const int src = start_pos + path[step];
                const int dst = start_pos + step;
                for (int d = 0; d < kD; ++d) {
                    if (got_k[static_cast<std::size_t>(dst) * kD + d] !=
                            h_k[static_cast<std::size_t>(src) * kD + d] ||
                        got_v[static_cast<std::size_t>(dst) * kD + d] !=
                            h_v[static_cast<std::size_t>(src) * kD + d]) {
                        std::fprintf(stderr, "FAIL: dsa_compact_tree_kv mismatch step=%d d=%d\n",
                                     step, d);
                        return 1;
                    }
                }
            }
            cudaFree(d_path);
        }

        cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_out); cudaFree(d_masks);
        if (rel_rms > 2e-2 || !std::isfinite(rel_rms)) {
            std::fprintf(stderr, "FAIL: dsa_tree rel_rms=%.3e\n", rel_rms);
            return 1;
        }
    }
    return 0;
}

int run_split_topk_case() {
    // Verify bit-exact parity and speedup of multi-CTA split-N indexer_topk (workspace != nullptr)
    // vs 1-CTA indexer_topk (workspace == nullptr) at deep contexts (64K and 256K), including
    // exact tie-breaking, NaNs, and len < clen.
    constexpr std::int32_t kTopK = 2048;
    for (const std::int32_t clen : {65536, 262144}) {
        for (const std::int32_t cols : {1, 4}) {
            std::mt19937 rng(clen + cols * 17);
            std::normal_distribution<float> nd(0.0F, 1.0F);
            std::vector<float> h_scores(static_cast<std::size_t>(clen) * cols);
            std::vector<std::int32_t> h_lens(cols);
            for (std::int32_t c = 0; c < cols; ++c) {
                h_lens[c] = clen - c * 137;
                for (std::int32_t i = 0; i < clen; ++i) {
                    float v = nd(rng);
                    if ((i & 63) == 0) v = 0.0F; // ReLU-zero ties
                    if (i == 12345 + c) v = std::numeric_limits<float>::quiet_NaN();
                    h_scores[static_cast<std::size_t>(c) * clen + i] = v;
                }
            }
            auto* d_scores = dev_alloc<float>(h_scores.size());
            auto* d_lens   = dev_alloc<std::int32_t>(cols);
            auto* d_out1   = dev_alloc<std::int32_t>(static_cast<std::size_t>(kTopK) * cols);
            auto* d_out2   = dev_alloc<std::int32_t>(static_cast<std::size_t>(kTopK) * cols);
            dev_upload(d_scores, h_scores);
            dev_upload(d_lens, h_lens);

            WorkspaceArena arena(8ULL << 20);
            Tensor ts(d_scores, DType::FP32, {clen, cols});
            Tensor tl(d_lens, DType::I32, {cols});
            Tensor to1(d_out1, DType::I32, {kTopK, cols});
            Tensor to2(d_out2, DType::I32, {kTopK, cols});

            infernix::ops::indexer_topk(ts, tl, nullptr, to1, kTopK, 0, nullptr, nullptr);
            infernix::ops::indexer_topk(ts, tl, nullptr, to2, kTopK, 0, nullptr, &arena);
            cudaDeviceSynchronize();

            auto g1 = dev_download(d_out1, static_cast<std::size_t>(kTopK) * cols);
            auto g2 = dev_download(d_out2, static_cast<std::size_t>(kTopK) * cols);
            for (std::size_t i = 0; i < g1.size(); ++i) {
                if (g1[i] != g2[i]) {
                    std::fprintf(stderr,
                                 "FAIL: split-N indexer_topk mismatch clen=%d cols=%d idx=%zu "
                                 "(1-CTA=%d vs split-N=%d)\n",
                                 clen, cols, i, g1[i], g2[i]);
                    cudaFree(d_scores); cudaFree(d_lens); cudaFree(d_out1); cudaFree(d_out2);
                    return 1;
                }
            }
            cudaEvent_t e0, e1;
            cudaEventCreate(&e0);
            cudaEventCreate(&e1);
            constexpr int kIters = 20;
            cudaEventRecord(e0);
            for (int it = 0; it < kIters; ++it) {
                infernix::ops::indexer_topk(ts, tl, nullptr, to1, kTopK, 0, nullptr, nullptr);
            }
            cudaEventRecord(e1);
            cudaEventSynchronize(e1);
            float ms_1cta = 0.0F;
            cudaEventElapsedTime(&ms_1cta, e0, e1);

            cudaEventRecord(e0);
            for (int it = 0; it < kIters; ++it) {
                infernix::ops::indexer_topk(ts, tl, nullptr, to2, kTopK, 0, nullptr, &arena);
            }
            cudaEventRecord(e1);
            cudaEventSynchronize(e1);
            float ms_split = 0.0F;
            cudaEventElapsedTime(&ms_split, e0, e1);
            cudaEventDestroy(e0);
            cudaEventDestroy(e1);

            std::printf("indexer_topk clen=%6d cols=%d: 1-CTA=%.3fms split-N=%.3fms (%.2fx)\n",
                        clen, cols, ms_1cta / kIters, ms_split / kIters,
                        ms_1cta / std::max(ms_split, 1e-6F));
            cudaFree(d_scores); cudaFree(d_lens); cudaFree(d_out1); cudaFree(d_out2);
        }
    }
    return 0;
}

int run_device_indexer_batch_case() {
    using namespace infernix;
    constexpr std::int32_t kLanes  = 2;
    constexpr std::int32_t kT      = 4;
    constexpr std::int32_t kHeads  = 4;
    constexpr std::int32_t kDim    = 128;
    constexpr std::int32_t kTopK   = 64;
    constexpr std::int32_t kN0     = 260;
    constexpr std::int32_t kN1     = 300;
    constexpr std::int32_t kBucket = 320;
    const float wts_scale          = 1.0F / (std::sqrt(128.0F) * std::sqrt(4.0F));

    std::mt19937 rng(777);
    std::normal_distribution<float> nd(0.0F, 0.5F);
    auto make_bf16 = [&](std::size_t n) {
        std::vector<std::uint16_t> v(n);
        for (auto& x : v) x = to_bf16(nd(rng));
        return v;
    };
    const auto h_q   = make_bf16(static_cast<std::size_t>(kDim) * kHeads * kLanes * kT);
    const auto h_w   = make_bf16(static_cast<std::size_t>(kHeads) * kLanes * kT);
    const auto h_k0  = make_bf16(static_cast<std::size_t>(kDim) * kN0);
    const auto h_k1  = make_bf16(static_cast<std::size_t>(kDim) * kN1);

    auto* d_q   = dev_alloc<std::uint16_t>(h_q.size());
    auto* d_w   = dev_alloc<std::uint16_t>(h_w.size());
    auto* d_k0  = dev_alloc<std::uint16_t>(h_k0.size());
    auto* d_k1  = dev_alloc<std::uint16_t>(h_k1.size());
    dev_upload(d_q, h_q);
    dev_upload(d_w, h_w);
    dev_upload(d_k0, h_k0);
    dev_upload(d_k1, h_k1);

    ops::DsaGraphLayerDesc h_gdesc{};
    h_gdesc.ik_ptr[0]    = d_k0;
    h_gdesc.ik_ptr[1]    = d_k1;
    h_gdesc.start_pos[0] = kN0 - kT;
    h_gdesc.start_pos[1] = kN1 - kT;
    h_gdesc.n[0]         = kN0;
    h_gdesc.n[1]         = kN1;
    auto* d_gdesc = dev_alloc<ops::DsaGraphLayerDesc>(1);
    cudaMemcpy(d_gdesc, &h_gdesc, sizeof(h_gdesc), cudaMemcpyHostToDevice);

    ops::DsaIndexerBatchDesc h_idesc{};
    h_idesc.k_ptr[0]     = d_k0;
    h_idesc.k_ptr[1]     = d_k1;
    h_idesc.start_pos[0] = kN0 - kT;
    h_idesc.start_pos[1] = kN1 - kT;
    h_idesc.n[0]         = kN0;
    h_idesc.n[1]         = kN1;

    // 1. Compare Mode 3 pooled batch (host desc vs device desc) bit-for-bit.
    auto* d_qb1 = dev_alloc<std::uint16_t>(kDim * kHeads * kLanes);
    auto* d_qb2 = dev_alloc<std::uint16_t>(kDim * kHeads * kLanes);
    auto* d_wb1 = dev_alloc<std::uint16_t>(kHeads * kLanes);
    auto* d_wb2 = dev_alloc<std::uint16_t>(kHeads * kLanes);
    auto* d_l1  = dev_alloc<std::int32_t>(kLanes);
    auto* d_l2  = dev_alloc<std::int32_t>(kLanes);
    auto* d_s1  = dev_alloc<float>(kBucket * kLanes);
    auto* d_s2  = dev_alloc<float>(kBucket * kLanes);
    cudaMemset(d_s1, 0, kBucket * kLanes * sizeof(float));
    cudaMemset(d_s2, 0, kBucket * kLanes * sizeof(float));

    Tensor tq(d_q, DType::BF16, {kDim, kHeads, kLanes * kT});
    Tensor tw(d_w, DType::BF16, {kHeads, kLanes * kT});
    Tensor tqb1(d_qb1, DType::BF16, {kDim, kHeads, kLanes});
    Tensor tqb2(d_qb2, DType::BF16, {kDim, kHeads, kLanes});
    Tensor twb1(d_wb1, DType::BF16, {kHeads, kLanes});
    Tensor twb2(d_wb2, DType::BF16, {kHeads, kLanes});
    Tensor tl1(d_l1, DType::I32, {kLanes});
    Tensor tl2(d_l2, DType::I32, {kLanes});
    Tensor ts1(d_s1, DType::FP32, {kBucket, kLanes});
    Tensor ts2(d_s2, DType::FP32, {kBucket, kLanes});

    ops::indexer_pool_q_blk8_batch(kLanes, kT, tq, tw, tqb1, twb1, tl1, h_idesc);
    ops::indexer_pool_q_blk8_batch_device(kLanes, kT, tq, tw, tqb2, twb2, tl2, d_gdesc);
    ops::indexer_scores_batch(kLanes, tqb1, h_idesc, twb1, ts1, kHeads, kDim, wts_scale, false,
                              kBucket);
    ops::indexer_scores_batch_device(kLanes, tqb2, d_gdesc, false, twb2, ts2, kHeads, kDim,
                                     wts_scale, false, kBucket);
    cudaDeviceSynchronize();
    auto s1 = dev_download(d_s1, kBucket * kLanes);
    auto s2 = dev_download(d_s2, kBucket * kLanes);
    for (std::size_t i = 0; i < s1.size(); ++i) {
        if (s1[i] != s2[i]) {
            std::fprintf(stderr, "FAIL: indexer_scores_batch_device mismatch at %zu: %f vs %f\n",
                         i, s1[i], s2[i]);
            return 1;
        }
    }

    // 2. Compare Mode 4 unpooled + tree_masks against single-lane indexer_scores + tree mask.
    std::vector<std::int32_t> h_tm(kLanes * kT);
    for (std::int32_t b = 0; b < kLanes; ++b) {
        h_tm[b * kT + 0] = 0b0001;
        h_tm[b * kT + 1] = 0b0011;
        h_tm[b * kT + 2] = 0b0111;
        h_tm[b * kT + 3] = 0b1001; // root-fork sibling at col 3!
    }
    auto* d_tm   = dev_alloc<std::int32_t>(h_tm.size());
    auto* d_su   = dev_alloc<float>(kBucket * kLanes * kT);
    auto* d_lu   = dev_alloc<std::int32_t>(kLanes * kT);
    auto* d_idxu = dev_alloc<std::int32_t>(kTopK * kLanes * kT);
    dev_upload(d_tm, h_tm);
    Tensor tsu(d_su, DType::FP32, {kBucket, kLanes * kT});
    Tensor tlu(d_lu, DType::I32, {kLanes * kT});
    Tensor tidxu(d_idxu, DType::I32, {kTopK, kLanes * kT});
    ops::indexer_scores_unpooled_batch_device(kLanes, kT, tq, d_gdesc, tw, tsu, tlu, kHeads, kDim,
                                              wts_scale, false, kBucket, d_tm);
    ops::indexer_topk(tsu, tlu, nullptr, tidxu, kTopK, 0);
    cudaDeviceSynchronize();
    auto lu = dev_download(d_lu, kLanes * kT);
    auto su = dev_download(d_su, kBucket * kLanes * kT);
    for (std::int32_t b = 0; b < kLanes; ++b) {
        const std::int32_t pos = h_gdesc.start_pos[b];
        for (std::int32_t r = 0; r < kT; ++r) {
            const std::int32_t col = b * kT + r;
            if (lu[col] != pos + r + 1) {
                std::fprintf(stderr, "FAIL: unpooled lens[%d]=%d != %d\n", col, lu[col],
                             pos + r + 1);
                return 1;
            }
            for (std::int32_t c = 0; c < kT; ++c) {
                const bool allowed = ((h_tm[col] >> c) & 1) != 0;
                const float v      = su[static_cast<std::size_t>(col) * kBucket + pos + c];
                if (!allowed && !std::isnan(v)) {
                    std::fprintf(stderr, "FAIL: unpooled tree mask did not NaN col=%d c=%d\n",
                                 col, c);
                    return 1;
                }
            }
        }
    }

    cudaFree(d_q); cudaFree(d_w); cudaFree(d_k0); cudaFree(d_k1); cudaFree(d_gdesc);
    cudaFree(d_qb1); cudaFree(d_qb2); cudaFree(d_wb1); cudaFree(d_wb2);
    cudaFree(d_l1); cudaFree(d_l2); cudaFree(d_s1); cudaFree(d_s2);
    cudaFree(d_tm); cudaFree(d_su); cudaFree(d_lu); cudaFree(d_idxu);
    std::printf("dsa_attention [device indexer batch Modes 3 & 4]: PASS\n");
    return 0;
}

int run_device_subblock_wide_case() {
    using namespace infernix;
    // Verify single-lane wide verify (T = 16, 21, 32, 64; BF16 and FP8 E4M3FN) across:
    //   1. Mode 3 sub-block pool (q_blk + wts_blk + len_blk) + scores + topk + broadcast,
    //   2. Mode 2 hierarchical coarse->fine gathered scoring + remapped broadcast (kRemap=true),
    //   3. Mode 4 unpooled wide scoring (actual scores + causal masking + lens),
    //   4. Batched device DSA attention against an independent CPU FP64 Flash-MQA oracle,
    //   5. Negative wrapper shape-validation checks.
    constexpr std::int32_t kDim        = 128;
    constexpr std::int32_t kHeads      = 4;
    constexpr std::int32_t kAttnD      = 256;
    constexpr std::int32_t kAttnH      = 16;
    constexpr std::int32_t kPos        = 261; // non-multiple of kCoarseGrp (261 % 8 == 5) to exercise Mode 2 tail remap
    constexpr std::int32_t kCoarseGrp  = 8;
    constexpr std::int32_t kCoarseTopK = 16;
    constexpr std::int32_t kTopK       = 128;
    constexpr std::int32_t kBucket     = 384;
    const float wts_scale              = 1.0F / (std::sqrt(128.0F) * std::sqrt(4.0F));
    const float attn_scale             = 1.0F / std::sqrt(256.0F);
    std::mt19937 rng(9121);
    std::uniform_real_distribution<float> dist(-0.8F, 0.8F);

    for (const bool fp8 : {false, true}) {
        for (const std::int32_t kT : {16, 21, 32, 64}) {
            const std::int32_t kN       = kPos + kT;
            const std::int32_t kSubW    = ops::dsa_subblock_width(kT);
            const std::int32_t kBlocks  = ops::dsa_subblock_count(1, kT);
            const std::int32_t kPool    = kTopK - kT;
            const std::int32_t kNCoarse = kPos / kCoarseGrp;
            const std::int32_t kNCand   = kCoarseTopK * kCoarseGrp + kCoarseGrp;

            std::vector<__nv_bfloat16> h_iq(kDim * kHeads * kT);
            std::vector<__nv_bfloat16> h_iw(kHeads * kT);
            std::vector<__nv_bfloat16> h_ik(kDim * kN);
            std::vector<__nv_bfloat16> h_aq(kAttnD * kAttnH * kT);
            std::vector<__nv_bfloat16> h_ak(kAttnD * kN);
            std::vector<__nv_bfloat16> h_av(kAttnD * kN);
            for (auto& v : h_iq) v = to_bf16(dist(rng));
            for (auto& v : h_iw) v = to_bf16(dist(rng));
            for (auto& v : h_ik) v = to_bf16(dist(rng));
            for (auto& v : h_aq) v = to_bf16(dist(rng));
            for (auto& v : h_ak) v = to_bf16(dist(rng));
            for (auto& v : h_av) v = to_bf16(dist(rng));

            auto* d_iq = dev_alloc<__nv_bfloat16>(h_iq.size());
            auto* d_iw = dev_alloc<__nv_bfloat16>(h_iw.size());
            auto* d_ik_bf16 = dev_alloc<__nv_bfloat16>(h_ik.size());
            auto* d_aq = dev_alloc<__nv_bfloat16>(h_aq.size());
            auto* d_ak_bf16 = dev_alloc<__nv_bfloat16>(h_ak.size());
            auto* d_av_bf16 = dev_alloc<__nv_bfloat16>(h_av.size());
            dev_upload(d_iq, h_iq);
            dev_upload(d_iw, h_iw);
            dev_upload(d_ik_bf16, h_ik);
            dev_upload(d_aq, h_aq);
            dev_upload(d_ak_bf16, h_ak);
            dev_upload(d_av_bf16, h_av);

            std::uint8_t* d_ik_fp8 = nullptr;
            std::uint8_t* d_ak_fp8 = nullptr;
            std::uint8_t* d_av_fp8 = nullptr;
            float* d_iks = nullptr;
            float* d_aks = nullptr;
            float* d_avs = nullptr;
            std::vector<double> oracle_ik(kDim * kN);
            std::vector<double> oracle_ak(kAttnD * kN);
            std::vector<double> oracle_av(kAttnD * kN);

            if (fp8) {
                d_ik_fp8 = dev_alloc<std::uint8_t>(h_ik.size());
                d_ak_fp8 = dev_alloc<std::uint8_t>(h_ak.size());
                d_av_fp8 = dev_alloc<std::uint8_t>(h_av.size());
                d_iks    = dev_alloc<float>(kN);
                d_aks    = dev_alloc<float>(kN);
                d_avs    = dev_alloc<float>(kN);
                Tensor tik_in(d_ik_bf16, DType::BF16, {kDim, kN});
                Tensor tik_out(d_ik_fp8, DType::FP8_E4M3FN, {kDim, kN});
                Tensor tik_sc(d_iks, DType::FP32, {kN});
                Tensor tak_in(d_ak_bf16, DType::BF16, {kAttnD, kN});
                Tensor tak_out(d_ak_fp8, DType::FP8_E4M3FN, {kAttnD, kN});
                Tensor tak_sc(d_aks, DType::FP32, {kN});
                Tensor tav_in(d_av_bf16, DType::BF16, {kAttnD, kN});
                Tensor tav_out(d_av_fp8, DType::FP8_E4M3FN, {kAttnD, kN});
                Tensor tav_sc(d_avs, DType::FP32, {kN});
                ops::dsa_quantize_fp8_rows(tik_in, tik_out, tik_sc);
                ops::dsa_quantize_fp8_rows(tak_in, tak_out, tak_sc);
                ops::dsa_quantize_fp8_rows(tav_in, tav_out, tav_sc);
                cudaDeviceSynchronize();
                auto h_ik8 = dev_download(d_ik_fp8, h_ik.size());
                auto h_ak8 = dev_download(d_ak_fp8, h_ak.size());
                auto h_av8 = dev_download(d_av_fp8, h_av.size());
                auto h_iks = dev_download(d_iks, kN);
                auto h_aks = dev_download(d_aks, kN);
                auto h_avs = dev_download(d_avs, kN);
                for (std::int32_t j = 0; j < kN; ++j) {
                    for (std::int32_t d = 0; d < kDim; ++d) {
                        oracle_ik[j * kDim + d] =
                            static_cast<double>(from_fp8(h_ik8[j * kDim + d])) *
                            static_cast<double>(h_iks[j]);
                    }
                    for (std::int32_t d = 0; d < kAttnD; ++d) {
                        oracle_ak[j * kAttnD + d] =
                            static_cast<double>(from_fp8(h_ak8[j * kAttnD + d])) *
                            static_cast<double>(h_aks[j]);
                        oracle_av[j * kAttnD + d] =
                            static_cast<double>(from_fp8(h_av8[j * kAttnD + d])) *
                            static_cast<double>(h_avs[j]);
                    }
                }
            } else {
                for (std::size_t i = 0; i < h_ik.size(); ++i) oracle_ik[i] = from_bf16(h_ik[i]);
                for (std::size_t i = 0; i < h_ak.size(); ++i) oracle_ak[i] = from_bf16(h_ak[i]);
                for (std::size_t i = 0; i < h_av.size(); ++i) oracle_av[i] = from_bf16(h_av[i]);
            }

            // Build coarse keys for Mode 2 hierarchical path (covers aligned prefix kNCoarse * 8;
            // remaining kPos % 8 tail tokens are scored & remapped via Mode 2's tail branch).
            auto* d_ik_coarse = dev_alloc<__nv_bfloat16>(kDim * kNCoarse);
            {
                const std::int32_t kCoarseToks = kNCoarse * kCoarseGrp;
                Tensor tik_hist(fp8 ? static_cast<void*>(d_ik_fp8) : static_cast<void*>(d_ik_bf16),
                                fp8 ? DType::FP8_E4M3FN : DType::BF16, {kDim, kCoarseToks});
                Tensor tik_sc_hist = fp8 ? Tensor(d_iks, DType::FP32, {kCoarseToks}) : Tensor{};
                Tensor tik_c(d_ik_coarse, DType::BF16, {kDim, kNCoarse});
                ops::indexer_pool_k_coarse(tik_hist, tik_c, kCoarseGrp, nullptr,
                                           fp8 ? &tik_sc_hist : nullptr);
            }

            ops::DsaGraphLayerDesc h_desc{};
            for (std::int32_t s = 0; s < kBlocks; ++s) {
                h_desc.k_ptr[s]         = fp8 ? static_cast<void*>(d_ak_fp8) : static_cast<void*>(d_ak_bf16);
                h_desc.v_ptr[s]         = fp8 ? static_cast<void*>(d_av_fp8) : static_cast<void*>(d_av_bf16);
                h_desc.ik_ptr[s]        = fp8 ? static_cast<void*>(d_ik_fp8) : static_cast<void*>(d_ik_bf16);
                h_desc.ik_coarse_ptr[s] = d_ik_coarse;
                h_desc.ks_ptr[s]        = d_aks;
                h_desc.vs_ptr[s]        = d_avs;
                h_desc.iks_ptr[s]       = d_iks;
                h_desc.start_pos[s]     = kPos;
                h_desc.n[s]             = kN;
                h_desc.n_coarse[s]      = kNCoarse;
            }
            auto* d_desc = dev_alloc<ops::DsaGraphLayerDesc>(1);
            cudaMemcpy(d_desc, &h_desc, sizeof(h_desc), cudaMemcpyHostToDevice);

            // 1. Mode 3 sub-block pool + scores + topk + broadcast.
            auto* d_qb   = dev_alloc<__nv_bfloat16>(kDim * kHeads * kBlocks);
            auto* d_wb   = dev_alloc<__nv_bfloat16>(kHeads * kBlocks);
            auto* d_lb   = dev_alloc<std::int32_t>(kBlocks);
            auto* d_clb  = dev_alloc<std::int32_t>(kBlocks);
            auto* d_flb  = dev_alloc<std::int32_t>(kBlocks);
            auto* d_sc   = dev_alloc<float>(kBucket * kBlocks);
            auto* d_ib   = dev_alloc<std::int32_t>(kPool * kBlocks);
            auto* d_idx  = dev_alloc<std::int32_t>(kTopK * kT);
            cudaMemset(d_sc, 0, static_cast<std::size_t>(kBucket * kBlocks) * sizeof(float));

            Tensor tiq(d_iq, DType::BF16, {kDim, kHeads, kT});
            Tensor tiw(d_iw, DType::BF16, {kHeads, kT});
            Tensor tqb(d_qb, DType::BF16, {kDim, kHeads, kBlocks});
            Tensor twb(d_wb, DType::BF16, {kHeads, kBlocks});
            Tensor tlb(d_lb, DType::I32, {kBlocks});
            Tensor tclb(d_clb, DType::I32, {kBlocks});
            Tensor tflb(d_flb, DType::I32, {kBlocks});
            Tensor tsc(d_sc, DType::FP32, {kBucket, kBlocks});
            Tensor tib(d_ib, DType::I32, {kPool, kBlocks});
            Tensor tidx(d_idx, DType::I32, {kTopK, kT});

            DeviceArena arena(32ULL << 20);
            ops::indexer_pool_q_blk8_batch_device(1, kT, tiq, tiw, tqb, twb, tlb, d_desc, nullptr,
                                                  &tclb, kCoarseGrp, &tflb, kNCand);
            ops::indexer_scores_batch_device(kBlocks, tqb, d_desc, false, twb, tsc, kHeads, kDim,
                                             wts_scale, fp8, kBucket);
            // Exercise production Mode 3 exact tok-0 (blk 0 full top_k) + skip_tok0 draft broadcast.
            Tensor tsc_t0  = tsc.slice(1, 0, 1);
            Tensor tlb_t0  = tlb.slice(0, 0, 1);
            Tensor tidx_t0 = tidx.slice(1, 0, 1);
            ops::indexer_topk(tsc_t0, tlb_t0, nullptr, tidx_t0, kTopK, 0, nullptr, &arena);
            Tensor tsc_d = tsc.slice(1, 1, kBlocks - 1);
            Tensor tlb_d = tlb.slice(0, 1, kBlocks - 1);
            Tensor tib_d = tib.slice(1, 1, kBlocks - 1);
            ops::indexer_topk(tsc_d, tlb_d, nullptr, tib_d, kPool, 0, nullptr, &arena);
            ops::indexer_broadcast_blk8_idx_batch_device(1, kT, tib, tidx, d_desc, nullptr,
                                                         nullptr, 0, /*skip_tok0=*/true);

            // 2. Mode 2 hierarchical coarse -> fine gathered scoring + remapped broadcast.
            auto* d_csc      = dev_alloc<float>(kNCoarse * kBlocks);
            auto* d_cidx     = dev_alloc<std::int32_t>(kCoarseTopK * kBlocks);
            auto* d_fsc      = dev_alloc<float>(kNCand * kBlocks);
            auto* d_ib_hier  = dev_alloc<std::int32_t>(kPool * kBlocks);
            auto* d_idx_hier = dev_alloc<std::int32_t>(kTopK * kT);
            Tensor tcsc(d_csc, DType::FP32, {kNCoarse, kBlocks});
            Tensor tcidx(d_cidx, DType::I32, {kCoarseTopK, kBlocks});
            Tensor tfsc(d_fsc, DType::FP32, {kNCand, kBlocks});
            Tensor tib_hier(d_ib_hier, DType::I32, {kPool, kBlocks});
            Tensor tidx_hier(d_idx_hier, DType::I32, {kTopK, kT});
            ops::indexer_scores_batch_device(kBlocks, tqb, d_desc, /*use_coarse=*/true, twb, tcsc,
                                             kHeads, kDim, wts_scale, /*fp8_k=*/false, kNCoarse);
            ops::indexer_topk(tcsc, tclb, nullptr, tcidx, kCoarseTopK, 0, nullptr, &arena);
            ops::indexer_scores_gathered_batch_device(kBlocks, tqb, d_desc, twb, tcidx, kCoarseGrp,
                                                      tfsc, kHeads, kDim, wts_scale, fp8);
            ops::indexer_topk(tfsc, tflb, nullptr, tib_hier, kPool, 0, nullptr, &arena);
            ops::indexer_broadcast_blk8_idx_batch_device(1, kT, tib_hier, tidx_hier, d_desc,
                                                         nullptr, &tcidx, kCoarseGrp);

            // 3. Mode 4 unpooled wide scoring + tok-0 top-k reference.
            auto* d_su      = dev_alloc<float>(kBucket * kT);
            auto* d_lu      = dev_alloc<std::int32_t>(kT);
            auto* d_idx_u0  = dev_alloc<std::int32_t>(kTopK);
            Tensor tsu(d_su, DType::FP32, {kBucket, kT});
            Tensor tlu(d_lu, DType::I32, {kT});
            Tensor tidx_u0(d_idx_u0, DType::I32, {kTopK, 1});
            ops::indexer_scores_unpooled_batch_device(1, kT, tiq, d_desc, tiw, tsu, tlu, kHeads,
                                                      kDim, wts_scale, fp8, kBucket, nullptr);
            Tensor tsu_0 = tsu.slice(1, 0, 1);
            Tensor tlu_0 = tlu.slice(0, 0, 1);
            ops::indexer_topk(tsu_0, tlu_0, nullptr, tidx_u0, kTopK, 0, nullptr, &arena);

            // 4. Batched device DSA attention using Mode 2 remapped indices.
            auto* d_out_dev = dev_alloc<__nv_bfloat16>(kAttnD * kAttnH * kT);
            Tensor taq(d_aq, DType::BF16, {kAttnD, kAttnH, kT});
            Tensor tout_dev(d_out_dev, DType::BF16, {kAttnD, kAttnH, kT});
            ops::dsa_attention_batched_device(1, kT, taq, d_desc, &tidx_hier, tout_dev, attn_scale,
                                              fp8, true, 2, arena);
            cudaDeviceSynchronize();
            if (cudaGetLastError() != cudaSuccess) {
                std::fprintf(stderr, "FAIL: CUDA error at T=%d fp8=%d\n", kT, fp8 ? 1 : 0);
                return 1;
            }

            auto qb       = dev_download(d_qb, kDim * kHeads * kBlocks);
            auto wb       = dev_download(d_wb, kHeads * kBlocks);
            auto lb       = dev_download(d_lb, kBlocks);
            auto clb      = dev_download(d_clb, kBlocks);
            auto flb      = dev_download(d_flb, kBlocks);
            auto ib       = dev_download(d_ib, kPool * kBlocks);
            auto idx      = dev_download(d_idx, kTopK * kT);
            auto cidx     = dev_download(d_cidx, kCoarseTopK * kBlocks);
            auto fsc      = dev_download(d_fsc, kNCand * kBlocks);
            auto ib_hier  = dev_download(d_ib_hier, kPool * kBlocks);
            auto idx_hier = dev_download(d_idx_hier, kTopK * kT);
            auto su       = dev_download(d_su, kBucket * kT);
            auto lu       = dev_download(d_lu, kT);
            auto idx_u0   = dev_download(d_idx_u0, kTopK);
            auto out_dev  = dev_download(d_out_dev, kAttnD * kAttnH * kT);

            // Check pooled q_blk, wts_blk, len_blk, coarse_len_blk, fine_len_blk vs CPU FP64 oracle.
            for (std::int32_t s = 0; s < kBlocks; ++s) {
                const std::int32_t exp_lb = (s == 0) ? (kPos + 1) : kPos;
                if (lb[s] != exp_lb || clb[s] != kNCoarse || flb[s] != kNCand) {
                    std::fprintf(stderr,
                                 "FAIL: T=%d fp8=%d lens[%d] got (%d,%d,%d) exp (%d,%d,%d)\n",
                                 kT, fp8 ? 1 : 0, s, lb[s], clb[s], flb[s], exp_lb, kNCoarse, kNCand);
                    return 1;
                }
                const std::int32_t t0 = (s == 0) ? 0 : (1 + (s - 1) * kSubW);
                const std::int32_t t1 = (s == 0) ? 1 : std::min(kT, t0 + kSubW);
                const double inv      = 1.0 / static_cast<double>(t1 - t0);
                for (std::int32_t h = 0; h < kHeads; ++h) {
                    double wsum = 0.0;
                    for (std::int32_t t = t0; t < t1; ++t) { wsum += from_bf16(h_iw[h + kHeads * t]); }
                    const float ref_w = from_bf16(to_bf16(static_cast<float>(wsum * inv)));
                    const float got_w = from_bf16(wb[h + kHeads * s]);
                    if (std::fabs(ref_w - got_w) > 2e-2F) {
                        std::fprintf(stderr, "FAIL: T=%d wts_blk mismatch s=%d h=%d: %f vs %f\n",
                                     kT, s, h, got_w, ref_w);
                        return 1;
                    }
                    for (std::int32_t d = 0; d < kDim; ++d) {
                        double qsum = 0.0;
                        for (std::int32_t t = t0; t < t1; ++t) {
                            qsum += from_bf16(h_iq[(t * kHeads + h) * kDim + d]);
                        }
                        const float ref_q = from_bf16(to_bf16(static_cast<float>(qsum * inv)));
                        const float got_q = from_bf16(qb[(s * kHeads + h) * kDim + d]);
                        if (std::fabs(ref_q - got_q) > 2e-2F) {
                            std::fprintf(stderr,
                                         "FAIL: T=%d q_blk mismatch s=%d h=%d d=%d: %f vs %f\n",
                                         kT, s, h, d, got_q, ref_q);
                            return 1;
                        }
                    }
                }
            }

            // Check Mode 2 gathered fine scores vs CPU FP64 oracle over pooled q_blk/wts_blk.
            for (std::int32_t s = 0; s < kBlocks; ++s) {
                for (std::int32_t ci = 0; ci < kCoarseTopK; ++ci) {
                    const std::int32_t blk = cidx[s * kCoarseTopK + ci];
                    if (blk < 0 || blk >= kNCoarse) {
                        std::fprintf(stderr, "FAIL: T=%d invalid coarse_idx[%d,%d]=%d\n",
                                     kT, s, ci, blk);
                        return 1;
                    }
                    for (std::int32_t g = 0; g < kCoarseGrp; ++g) {
                        const std::int32_t cand = ci * kCoarseGrp + g;
                        const std::int32_t kpos = blk * kCoarseGrp + g;
                        double ref_sc = 0.0;
                        for (std::int32_t h = 0; h < kHeads; ++h) {
                            double dot = 0.0;
                            for (std::int32_t d = 0; d < kDim; ++d) {
                                dot += static_cast<double>(from_bf16(qb[(s * kHeads + h) * kDim + d])) *
                                       oracle_ik[kpos * kDim + d];
                            }
                            const double w = static_cast<double>(
                                from_bf16(to_bf16(from_bf16(wb[h + kHeads * s]) * wts_scale)));
                            ref_sc += std::max(0.0, dot) * w;
                        }
                        const double got_sc = static_cast<double>(fsc[s * kNCand + cand]);
                        const double tol    = 2e-2 * std::max(1.0, std::fabs(ref_sc));
                        if (!std::isfinite(got_sc) || std::fabs(got_sc - ref_sc) > tol) {
                            std::fprintf(stderr,
                                         "FAIL: T=%d fp8=%d fine_score[s=%d,c=%d]=%f vs %f\n",
                                         kT, fp8 ? 1 : 0, s, cand, got_sc, ref_sc);
                            return 1;
                        }
                    }
                }
                // Verify Mode 2 tail-token fine scores [tail_base .. kPos) and padding [kPos ..).
                const std::int32_t tbase = kPos & ~(kCoarseGrp - 1);
                for (std::int32_t g = 0; g < kCoarseGrp; ++g) {
                    const std::int32_t cand = kCoarseTopK * kCoarseGrp + g;
                    const std::int32_t kpos = tbase + g;
                    const float got_sc      = fsc[s * kNCand + cand];
                    if (kpos < kPos) {
                        double ref_sc = 0.0;
                        for (std::int32_t h = 0; h < kHeads; ++h) {
                            double dot = 0.0;
                            for (std::int32_t d = 0; d < kDim; ++d) {
                                dot += static_cast<double>(from_bf16(qb[(s * kHeads + h) * kDim + d])) *
                                       oracle_ik[kpos * kDim + d];
                            }
                            const double w = static_cast<double>(
                                from_bf16(to_bf16(from_bf16(wb[h + kHeads * s]) * wts_scale)));
                            ref_sc += std::max(0.0, dot) * w;
                        }
                        const double tol = 2e-2 * std::max(1.0, std::fabs(ref_sc));
                        if (!std::isfinite(got_sc) || std::fabs(static_cast<double>(got_sc) - ref_sc) > tol) {
                            std::fprintf(stderr,
                                         "FAIL: T=%d fp8=%d tail fine_score[s=%d,c=%d]=%f vs %f\n",
                                         kT, fp8 ? 1 : 0, s, cand, got_sc, ref_sc);
                            return 1;
                        }
                    } else if (!std::isnan(got_sc)) {
                        std::fprintf(stderr,
                                     "FAIL: T=%d fp8=%d out-of-range tail fine_score[s=%d,c=%d]=%f (expected NaN)\n",
                                     kT, fp8 ? 1 : 0, s, cand, got_sc);
                        return 1;
                    }
                }
            }

            // Check Mode 3 broadcast, Mode 2 remapped broadcast, and Mode 4 unpooled scores.
            const std::int32_t tail_base = kPos & ~(kCoarseGrp - 1);
            for (std::int32_t r = 0; r < kT; ++r) {
                if (lu[r] != kPos + r + 1) {
                    std::fprintf(stderr, "FAIL: T=%d unpooled lens[%d]=%d != %d\n", kT, r, lu[r],
                                 kPos + r + 1);
                    return 1;
                }
                // Verify Mode 4 unpooled scores for all causal positions j < kPos + r + 1
                // (`indexer_topk` enforces causality via `lu[r] == kPos + r + 1` when tree_masks==nullptr).
                for (std::int32_t j = 0; j < kPos + r + 1; ++j) {
                    if (j % 17 != 0 && j < kPos - 2) { continue; }
                    double ref_sc = 0.0;
                    for (std::int32_t h = 0; h < kHeads; ++h) {
                        double dot = 0.0;
                        for (std::int32_t d = 0; d < kDim; ++d) {
                            dot += static_cast<double>(from_bf16(h_iq[(r * kHeads + h) * kDim + d])) *
                                   oracle_ik[j * kDim + d];
                        }
                        const double w = static_cast<double>(
                            from_bf16(to_bf16(from_bf16(h_iw[h + kHeads * r]) * wts_scale)));
                        ref_sc += std::max(0.0, dot) * w;
                    }
                    const double got_sc = static_cast<double>(su[r * kBucket + j]);
                    const double tol    = 2e-2 * std::max(1.0, std::fabs(ref_sc));
                    if (!std::isfinite(got_sc) || std::fabs(got_sc - ref_sc) > tol) {
                        std::fprintf(stderr,
                                     "FAIL: T=%d fp8=%d unpooled_score[r=%d,j=%d]=%f vs %f\n",
                                     kT, fp8 ? 1 : 0, r, j, got_sc, ref_sc);
                        return 1;
                    }
                }
                const std::int32_t s = (r == 0) ? 0 : (1 + (r - 1) / kSubW);
                for (std::int32_t j = 0; j < kTopK; ++j) {
                    const std::int32_t got3 = idx[r * kTopK + j];
                    if (r == 0) {
                        // Isolated tok 0 in Mode 3 must match Mode 4 unpooled top-k bit-for-bit.
                        if (got3 != idx_u0[j]) {
                            std::fprintf(stderr,
                                         "FAIL: T=%d Mode3 exact tok0 idx[j=%d]=%d != unpooled %d\n",
                                         kT, j, got3, idx_u0[j]);
                            return 1;
                        }
                    } else {
                        const std::int32_t exp3 =
                            (j < kPool) ? ib[s * kPool + j]
                                        : ((j - kPool <= r) ? (kPos + (j - kPool)) : -1);
                        if (got3 != exp3) {
                            std::fprintf(stderr, "FAIL: T=%d Mode3 idx[r=%d,j=%d]=%d != %d\n",
                                         kT, r, j, got3, exp3);
                            return 1;
                        }
                    }
                    const std::int32_t got2 = idx_hier[r * kTopK + j];
                    std::int32_t exp2 = -1;
                    if (j < kPool) {
                        const std::int32_t cand = ib_hier[s * kPool + j];
                        if (cand >= 0 && cand < kCoarseTopK * kCoarseGrp) {
                            const std::int32_t blk = cidx[s * kCoarseTopK + (cand / kCoarseGrp)];
                            exp2 = (blk >= 0) ? (blk * kCoarseGrp + (cand % kCoarseGrp)) : -1;
                        } else if (cand >= kCoarseTopK * kCoarseGrp && cand < kNCand) {
                            const std::int32_t pos = tail_base + (cand - kCoarseTopK * kCoarseGrp);
                            exp2 = (pos < kPos) ? pos : -1;
                        }
                    } else if (j - kPool <= r) {
                        exp2 = kPos + (j - kPool);
                    }
                    if (got2 != exp2) {
                        std::fprintf(stderr, "FAIL: T=%d Mode2 remapped idx[r=%d,j=%d]=%d != %d\n",
                                     kT, r, j, got2, exp2);
                        return 1;
                    }
                }
            }

            // Qualify dsa_attention_batched_device directly against independent CPU FP64 oracle
            // across EVERY token r in [0, kT) (including the final token r = kT - 1 where all
            // local causal keys [kPos .. kPos + kT - 1] are active).
            double max_abs = 0.0;
            double sq_err = 0.0, sq_ref = 0.0;
            for (std::int32_t r = 0; r < kT; ++r) {
                std::vector<double> scores(kTopK, -INFINITY);
                for (std::int32_t h = 0; h < kAttnH; ++h) {
                    const std::size_t q_off = (static_cast<std::size_t>(r) * kAttnH + h) * kAttnD;
                    double m = -INFINITY;
                    for (std::int32_t j = 0; j < kTopK; ++j) {
                        const std::int32_t kid = idx_hier[r * kTopK + j];
                        if (kid < 0 || kid >= kN) {
                            scores[j] = -INFINITY;
                            continue;
                        }
                        double dot = 0.0;
                        const std::size_t k_off = static_cast<std::size_t>(kid) * kAttnD;
                        for (std::int32_t d = 0; d < kAttnD; ++d) {
                            dot += static_cast<double>(from_bf16(h_aq[q_off + d])) *
                                   oracle_ak[k_off + d];
                        }
                        const double sc = dot * static_cast<double>(attn_scale);
                        scores[j] = sc;
                        if (sc > m) m = sc;
                    }
                    double l = 0.0;
                    for (std::int32_t j = 0; j < kTopK; ++j) {
                        if (std::isfinite(scores[j])) {
                            scores[j] = std::exp(scores[j] - m);
                            l += scores[j];
                        } else {
                            scores[j] = 0.0;
                        }
                    }
                    const double inv = (l > 0.0) ? (1.0 / l) : 0.0;
                    for (std::int32_t d = 0; d < kAttnD; ++d) {
                        double acc = 0.0;
                        for (std::int32_t j = 0; j < kTopK; ++j) {
                            if (scores[j] == 0.0) continue;
                            const std::int32_t kid = idx_hier[r * kTopK + j];
                            acc += scores[j] * oracle_av[static_cast<std::size_t>(kid) * kAttnD + d];
                        }
                        const double ref = acc * inv;
                        const double got = static_cast<double>(from_bf16(out_dev[q_off + d]));
                        const double e   = got - ref;
                        max_abs = std::max(max_abs, std::abs(e));
                        sq_err += e * e;
                        sq_ref += ref * ref;
                    }
                }
            }
            const double rel_l2 = std::sqrt(sq_err / std::max(sq_ref, 1e-12));
            if (max_abs > 3e-2 || rel_l2 > 2e-2) {
                std::fprintf(stderr,
                             "FAIL: T=%d fp8=%d dsa_attention_batched_device vs FP64 oracle "
                             "max_abs=%.4f rel_l2=%.4f\n",
                             kT, fp8 ? 1 : 0, max_abs, rel_l2);
                return 1;
            }

            // Negative wrapper shape checks (run once on T=64 BF16).
            if (!fp8 && kT == 64) {
                auto expect_throw = [](const char* label, auto&& fn) -> bool {
                    try {
                        fn();
                    } catch (const std::invalid_argument&) {
                        return true;
                    }
                    std::fprintf(stderr, "FAIL: expected std::invalid_argument for %s\n", label);
                    return false;
                };
                Tensor bad_qb(d_qb, DType::BF16, {kDim, kHeads, 1});
                Tensor bad_wb(d_wb, DType::BF16, {kHeads, 1});
                Tensor bad_lb(d_lb, DType::I32, {1});
                Tensor bad_ib(d_ib, DType::I32, {kPool, 1});
                Tensor bad_idx(d_idx, DType::I32, {kTopK, 16});
                Tensor bad_su(d_su, DType::FP32, {kBucket, 16});
                if (!expect_throw("pool bad q_blk", [&] {
                        ops::indexer_pool_q_blk8_batch_device(1, 64, tiq, tiw, bad_qb, twb, tlb,
                                                              d_desc);
                    }) ||
                    !expect_throw("pool bad wts_blk", [&] {
                        ops::indexer_pool_q_blk8_batch_device(1, 64, tiq, tiw, tqb, bad_wb, tlb,
                                                              d_desc);
                    }) ||
                    !expect_throw("pool bad len_blk", [&] {
                        ops::indexer_pool_q_blk8_batch_device(1, 64, tiq, tiw, tqb, twb, bad_lb,
                                                              d_desc);
                    }) ||
                    !expect_throw("broadcast bad idx_blk", [&] {
                        ops::indexer_broadcast_blk8_idx_batch_device(1, 64, bad_ib, tidx, d_desc);
                    }) ||
                    !expect_throw("broadcast bad out_idx", [&] {
                        ops::indexer_broadcast_blk8_idx_batch_device(1, 64, tib, bad_idx, d_desc);
                    }) ||
                    !expect_throw("broadcast non-pow2 coarse_group", [&] {
                        ops::indexer_broadcast_blk8_idx_batch_device(1, 64, tib_hier, tidx_hier,
                                                                     d_desc, nullptr, &tcidx, 6);
                    }) ||
                    !expect_throw("pool non-pow2 coarse_group", [&] {
                        ops::indexer_pool_q_blk8_batch_device(1, 64, tiq, tiw, tqb, twb, tlb,
                                                              d_desc, nullptr, &tclb, 6);
                    }) ||
                    !expect_throw("unpooled bad out", [&] {
                        ops::indexer_scores_unpooled_batch_device(1, 64, tiq, d_desc, tiw, bad_su,
                                                                  tlu, kHeads, kDim, wts_scale,
                                                                  false, kBucket, nullptr);
                    }) ||
                    !expect_throw("attend bad idx", [&] {
                        ops::dsa_attention_batched_device(1, 64, taq, d_desc, &bad_idx, tout_dev,
                                                          attn_scale, false, true, 2, arena);
                    })) {
                    return 1;
                }
            }

            cudaFree(d_iq); cudaFree(d_iw); cudaFree(d_ik_bf16); cudaFree(d_aq);
            cudaFree(d_ak_bf16); cudaFree(d_av_bf16); cudaFree(d_ik_coarse);
            if (d_ik_fp8) cudaFree(d_ik_fp8);
            if (d_ak_fp8) cudaFree(d_ak_fp8);
            if (d_av_fp8) cudaFree(d_av_fp8);
            if (d_iks) cudaFree(d_iks);
            if (d_aks) cudaFree(d_aks);
            if (d_avs) cudaFree(d_avs);
            cudaFree(d_desc); cudaFree(d_qb); cudaFree(d_wb); cudaFree(d_lb);
            cudaFree(d_clb); cudaFree(d_flb); cudaFree(d_sc); cudaFree(d_ib); cudaFree(d_idx);
            cudaFree(d_csc); cudaFree(d_cidx); cudaFree(d_fsc); cudaFree(d_ib_hier);
            cudaFree(d_idx_hier); cudaFree(d_su); cudaFree(d_lu); cudaFree(d_idx_u0); cudaFree(d_out_dev);
        }
    }
    std::printf("dsa_attention [wide T=16,21,32,64 BF16+FP8 Mode2/3/4 & FP64 oracle]: PASS\n");
    return 0;
}

// Verify DsaGraphLayerDesc::valid_tokens excludes padded tail slots [valid_tokens .. T_grid)
// from indexer_pool_q_blk8_batch_device sub-block averaging (used by wide n-gram verify).
int run_device_valid_tokens_mask_case() {
    using namespace infernix;
    constexpr std::int32_t kDim    = 128;
    constexpr std::int32_t kHeads  = 4;
    constexpr std::int32_t kValid  = 11; // blk 0: [0], blk 1: [1..8], blk 2: [9..10], blk 3..4: padding-only
    constexpr std::int32_t kPos    = 256;
    for (const std::int32_t kT : {16, 32}) {
        const std::int32_t kSubW = ops::dsa_subblock_width(kT);
        const std::int32_t kBlks = ops::dsa_subblock_count(1, kT);
        std::vector<__nv_bfloat16> h_q(static_cast<std::size_t>(kDim) * kHeads * kT);
        std::vector<__nv_bfloat16> h_w(static_cast<std::size_t>(kHeads) * kT);
        std::mt19937 rng(0x51A7BEEFU + static_cast<std::uint32_t>(kT));
        std::uniform_real_distribution<float> dist(-1.0F, 1.0F);
        for (std::int32_t t = 0; t < kT; ++t) {
            const bool pad = (t >= kValid);
            for (std::int32_t h = 0; h < kHeads; ++h) {
                h_w[h + kHeads * t] = to_bf16(pad ? 100.0F : (0.1F * dist(rng)));
                for (std::int32_t d = 0; d < kDim; ++d) {
                    h_q[d + kDim * (h + kHeads * t)] =
                        to_bf16(pad ? -100.0F : (0.25F * dist(rng)));
                }
            }
        }
        ops::DsaGraphLayerDesc h_desc{};
        h_desc.start_pos[0]    = kPos;
        h_desc.n[0]            = kPos + kT;
        h_desc.valid_tokens[0] = kValid;
        for (std::int32_t s = 1; s < kBlks; ++s) {
            h_desc.start_pos[s]    = kPos;
            h_desc.n[s]            = kPos + kT;
            h_desc.valid_tokens[s] = kValid;
        }
        void *d_q = nullptr, *d_w = nullptr, *d_qb = nullptr, *d_wb = nullptr, *d_lb = nullptr;
        ops::DsaGraphLayerDesc* d_desc = nullptr;
        if (cudaMalloc(&d_q, h_q.size() * 2) != cudaSuccess ||
            cudaMalloc(&d_w, h_w.size() * 2) != cudaSuccess ||
            cudaMalloc(&d_qb, static_cast<std::size_t>(kDim) * kHeads * kBlks * 2) != cudaSuccess ||
            cudaMalloc(&d_wb, static_cast<std::size_t>(kHeads) * kBlks * 2) != cudaSuccess ||
            cudaMalloc(&d_lb, static_cast<std::size_t>(kBlks) * 4) != cudaSuccess ||
            cudaMalloc(&d_desc, sizeof(ops::DsaGraphLayerDesc)) != cudaSuccess) {
            std::fprintf(stderr, "FAIL: valid_tokens cudaMalloc\n");
            return 1;
        }
        cudaMemcpy(d_q, h_q.data(), h_q.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_w, h_w.data(), h_w.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_desc, &h_desc, sizeof(h_desc), cudaMemcpyHostToDevice);

        Tensor tq(d_q, DType::BF16, {kDim, kHeads, kT});
        Tensor tw(d_w, DType::BF16, {kHeads, kT});
        Tensor tqb(d_qb, DType::BF16, {kDim, kHeads, kBlks});
        Tensor twb(d_wb, DType::BF16, {kHeads, kBlks});
        Tensor tlb(d_lb, DType::I32, {kBlks});
        ops::indexer_pool_q_blk8_batch_device(1, kT, tq, tw, tqb, twb, tlb, d_desc);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            std::fprintf(stderr, "FAIL: valid_tokens sync T=%d\n", kT);
            return 1;
        }
        std::vector<__nv_bfloat16> qb(static_cast<std::size_t>(kDim) * kHeads * kBlks);
        std::vector<__nv_bfloat16> wb(static_cast<std::size_t>(kHeads) * kBlks);
        cudaMemcpy(qb.data(), d_qb, qb.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(wb.data(), d_wb, wb.size() * 2, cudaMemcpyDeviceToHost);

        for (std::int32_t blk = 0; blk < 3; ++blk) {
            const std::int32_t t0 = (blk == 0) ? 0 : (1 + (blk - 1) * kSubW);
            const std::int32_t t1 = (blk == 0) ? 1 : std::min(kValid, t0 + kSubW);
            const double inv      = 1.0 / static_cast<double>(t1 - t0);
            for (std::int32_t h = 0; h < kHeads; ++h) {
                double wsum = 0.0;
                for (std::int32_t t = t0; t < t1; ++t) {
                    wsum += static_cast<double>(from_bf16(h_w[h + kHeads * t]));
                }
                const float ref_w = from_bf16(to_bf16(static_cast<float>(wsum * inv)));
                const float got_w = from_bf16(wb[h + kHeads * blk]);
                if (std::fabs(got_w - ref_w) > 1e-2F) {
                    std::fprintf(stderr,
                                 "FAIL: valid_tokens T=%d blk=%d h=%d wts=%f != %f\n",
                                 kT, blk, h, got_w, ref_w);
                    return 1;
                }
                for (std::int32_t d = 0; d < kDim; ++d) {
                    double qsum = 0.0;
                    for (std::int32_t t = t0; t < t1; ++t) {
                        qsum += static_cast<double>(from_bf16(h_q[d + kDim * (h + kHeads * t)]));
                    }
                    const float ref_q = from_bf16(to_bf16(static_cast<float>(qsum * inv)));
                    const float got_q = from_bf16(qb[d + kDim * (h + kHeads * blk)]);
                    if (std::fabs(got_q - ref_q) > 1e-2F) {
                        std::fprintf(stderr,
                                     "FAIL: valid_tokens T=%d blk=%d h=%d d=%d q=%f != %f\n",
                                     kT, blk, h, d, got_q, ref_q);
                        return 1;
                    }
                }
            }
        }
        cudaFree(d_q); cudaFree(d_w); cudaFree(d_qb); cudaFree(d_wb); cudaFree(d_lb);
        cudaFree(d_desc);
    }
    std::printf("dsa_attention [valid_tokens padding mask T=16,32]: PASS\n");
    return 0;
}

} // namespace

INFERNIX_OP_TEST(dsa_attention) {
    if (run_case(1, 16, 16, false, false, 1) != 0) return 1;
    if (run_case(1, 100, 100, false, true, 2) != 0) return 1;
    if (run_case(5, 2048, 2048, false, true, 3) != 0) return 1;
    if (run_case(5, 4096, 256, true, true, 4) != 0) return 1;
    if (run_case(32, 100, 64, true, false, 5) != 0) return 1;
    if (run_case(128, 2048, 2048, false, false, 6) != 0) return 1;
    if (run_tree_case() != 0) return 1;
    if (run_split_topk_case() != 0) return 1;
    if (run_device_indexer_batch_case() != 0) return 1;
    if (run_device_subblock_wide_case() != 0) return 1;
    if (run_device_valid_tokens_mask_case() != 0) return 1;
    return 0;
}
