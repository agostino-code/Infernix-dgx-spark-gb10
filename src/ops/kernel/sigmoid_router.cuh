#pragma once

// infernix::ops - NemoChonk sigmoid router kernels.

#include <cuda_bf16.h>

#include <cstdint>

namespace infernix::ops {

// One warp per expert: the lanes read the expert's gate row (row-major [experts, k]) and the
// token column in coalesced 64-byte chunks, accumulate the dot product in FP32 and reduce across
// the warp; lane 0 stores sigmoid(logit) to scores[e, t] (FP32).
template <int kWarps>
__global__ void sigmoid_router_scores_kernel(const __nv_bfloat16* __restrict__ x,
                                             const __nv_bfloat16* __restrict__ gate,
                                             float* __restrict__ scores, std::int32_t k,
                                             std::int32_t experts, std::int32_t tokens) {
    const std::int32_t t    = static_cast<std::int32_t>(blockIdx.y);
    const std::int32_t lane = static_cast<std::int32_t>(threadIdx.x & 31);
    const std::int32_t warp = static_cast<std::int32_t>(threadIdx.x >> 5);
    const std::int32_t e    = static_cast<std::int32_t>(blockIdx.x) * kWarps + warp;
    if (t >= tokens || e >= experts) return;
    const __nv_bfloat16* row = gate + static_cast<std::int64_t>(e) * k;
    const __nv_bfloat16* col = x + static_cast<std::int64_t>(t) * k;
    float acc = 0.0F;
    for (std::int32_t i = lane; i < k; i += 32) {
        acc = fmaf(__bfloat162float(row[i]), __bfloat162float(col[i]), acc);
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFU, acc, offset);
    }
    if (lane == 0) {
        scores[e + static_cast<std::int64_t>(t) * experts] = 1.0F / (1.0F + expf(-acc));
    }
}

// Vectorized gate-reusing router scores kernel: each warp reads one expert's gate row via uint4
// and scores up to 4 tokens in a single pass.
template <int kWarps>
__global__ void __launch_bounds__(kWarps * 32)
    sigmoid_router_scores_vec_kernel(const __nv_bfloat16* __restrict__ x,
                                     const __nv_bfloat16* __restrict__ gate,
                                     float* __restrict__ scores, std::int32_t k,
                                     std::int32_t experts, std::int32_t tokens) {
    const std::int32_t t0   = static_cast<std::int32_t>(blockIdx.y) * 4;
    const std::int32_t lane = static_cast<std::int32_t>(threadIdx.x & 31);
    const std::int32_t warp = static_cast<std::int32_t>(threadIdx.x >> 5);
    const std::int32_t e    = static_cast<std::int32_t>(blockIdx.x) * kWarps + warp;
    if (t0 >= tokens || e >= experts) return;
    const std::int32_t k_u4 = k >> 3;
    const uint4* row = reinterpret_cast<const uint4*>(gate + static_cast<std::int64_t>(e) * k);
    const bool v1 = (t0 + 1) < tokens;
    const bool v2 = (t0 + 2) < tokens;
    const bool v3 = (t0 + 3) < tokens;
    const uint4* c0 = reinterpret_cast<const uint4*>(x + static_cast<std::int64_t>(t0) * k);
    const uint4* c1 = v1 ? reinterpret_cast<const uint4*>(x + static_cast<std::int64_t>(t0 + 1) * k) : c0;
    const uint4* c2 = v2 ? reinterpret_cast<const uint4*>(x + static_cast<std::int64_t>(t0 + 2) * k) : c0;
    const uint4* c3 = v3 ? reinterpret_cast<const uint4*>(x + static_cast<std::int64_t>(t0 + 3) * k) : c0;
    float a0 = 0.0F, a1 = 0.0F, a2 = 0.0F, a3 = 0.0F;
    for (std::int32_t i = lane; i < k_u4; i += 32) {
        const uint4 gv = row[i];
        const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&gv);
        const uint4 xv0 = c0[i];
        const __nv_bfloat162* x0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
        const uint4 xv1 = v1 ? c1[i] : xv0;
        const __nv_bfloat162* x1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
        const uint4 xv2 = v2 ? c2[i] : xv0;
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv2);
        const uint4 xv3 = v3 ? c3[i] : xv0;
        const __nv_bfloat162* x3 = reinterpret_cast<const __nv_bfloat162*>(&xv3);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 fg = __bfloat1622float2(g2[j]);
            const float2 f0 = __bfloat1622float2(x0[j]);
            a0 = fmaf(fg.x, f0.x, fmaf(fg.y, f0.y, a0));
            if (v1) {
                const float2 f1 = __bfloat1622float2(x1[j]);
                a1 = fmaf(fg.x, f1.x, fmaf(fg.y, f1.y, a1));
            }
            if (v2) {
                const float2 f2 = __bfloat1622float2(x2[j]);
                a2 = fmaf(fg.x, f2.x, fmaf(fg.y, f2.y, a2));
            }
            if (v3) {
                const float2 f3 = __bfloat1622float2(x3[j]);
                a3 = fmaf(fg.x, f3.x, fmaf(fg.y, f3.y, a3));
            }
        }
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        a0 += __shfl_down_sync(0xFFFFFFFFU, a0, offset);
        if (v1) a1 += __shfl_down_sync(0xFFFFFFFFU, a1, offset);
        if (v2) a2 += __shfl_down_sync(0xFFFFFFFFU, a2, offset);
        if (v3) a3 += __shfl_down_sync(0xFFFFFFFFU, a3, offset);
    }
    if (lane == 0) {
        scores[e + static_cast<std::int64_t>(t0) * experts] = 1.0F / (1.0F + expf(-a0));
        if (v1) scores[e + static_cast<std::int64_t>(t0 + 1) * experts] = 1.0F / (1.0F + expf(-a1));
        if (v2) scores[e + static_cast<std::int64_t>(t0 + 2) * experts] = 1.0F / (1.0F + expf(-a2));
        if (v3) scores[e + static_cast<std::int64_t>(t0 + 3) * experts] = 1.0F / (1.0F + expf(-a3));
    }
}

// BF16 Tensor Core MMA router scores kernel (m16n8k16, 64x128x32 tile, software-pipelined,
// ldmatrix.x4). Used for prefill (tokens >= 16, k % 32 == 0).
__global__ void __launch_bounds__(256)
    sigmoid_router_scores_mma_kernel(const __nv_bfloat16* __restrict__ x,
                                     const __nv_bfloat16* __restrict__ gate,
                                     float* __restrict__ scores, std::int32_t k,
                                     std::int32_t experts, std::int32_t tokens) {
    constexpr int kTileM  = 64;
    constexpr int kTileN  = 128;
    constexpr int kTileK  = 32;
    constexpr int kSmemLd = 40;
    constexpr int kWarpsN = 4;

    const std::int32_t m0 = static_cast<std::int32_t>(blockIdx.y) * kTileM;
    const std::int32_t n0 = static_cast<std::int32_t>(blockIdx.x) * kTileN;

    __shared__ __align__(16) __nv_bfloat16 smem_a[2][kTileM][kSmemLd];
    __shared__ __align__(16) __nv_bfloat16 smem_b[2][kTileN][kSmemLd];

    const std::int32_t tid  = static_cast<std::int32_t>(threadIdx.x);
    const std::int32_t warp = tid >> 5;
    const std::int32_t lane = tid & 31;
    const std::int32_t wm   = warp / kWarpsN; // 0..1
    const std::int32_t wn   = warp % kWarpsN; // 0..3

    const std::int32_t a_m   = tid >> 2;      // 0..63
    const std::int32_t a_k   = (tid & 3) * 8; // 0, 8, 16, 24
    const bool a_valid       = (m0 + a_m) < tokens;

    const std::int32_t b_n0  = (tid >> 2);      // 0..63
    const std::int32_t b_n1  = b_n0 + 64;       // 64..127
    const std::int32_t b_k   = (tid & 3) * 8;   // 0, 8, 16, 24
    const bool b0_valid      = (n0 + b_n0) < experts;
    const bool b1_valid      = (n0 + b_n1) < experts;

    uint4 a_reg  = make_uint4(0U, 0U, 0U, 0U);
    uint4 b0_reg = make_uint4(0U, 0U, 0U, 0U);
    uint4 b1_reg = make_uint4(0U, 0U, 0U, 0U);

    const auto prefetch = [&](int k0) {
        a_reg  = a_valid ? *reinterpret_cast<const uint4*>(
                              x + static_cast<std::int64_t>(m0 + a_m) * k + k0 + a_k)
                         : make_uint4(0U, 0U, 0U, 0U);
        b0_reg = b0_valid ? *reinterpret_cast<const uint4*>(
                               gate + static_cast<std::int64_t>(n0 + b_n0) * k + k0 + b_k)
                          : make_uint4(0U, 0U, 0U, 0U);
        b1_reg = b1_valid ? *reinterpret_cast<const uint4*>(
                               gate + static_cast<std::int64_t>(n0 + b_n1) * k + k0 + b_k)
                          : make_uint4(0U, 0U, 0U, 0U);
    };

    const auto commit = [&](int st) {
        *reinterpret_cast<uint4*>(&smem_a[st][a_m][a_k])  = a_reg;
        *reinterpret_cast<uint4*>(&smem_b[st][b_n0][b_k]) = b0_reg;
        *reinterpret_cast<uint4*>(&smem_b[st][b_n1][b_k]) = b1_reg;
    };

    const auto ldmatrix_x4 = [](std::uint32_t (&dst)[4], const void* ptr) {
        const std::uint32_t addr = static_cast<std::uint32_t>(__cvta_generic_to_shared(ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                     : "=r"(dst[0]), "=r"(dst[1]), "=r"(dst[2]), "=r"(dst[3])
                     : "r"(addr));
    };

    const auto mma = [](float (&c)[4], const std::uint32_t (&a)[4], std::uint32_t b0,
                        std::uint32_t b1) {
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
            : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
    };

    float acc[2][4][4] = {};
    const std::int32_t gid     = lane >> 2;
    const std::int32_t l4      = lane & 3;
    const std::int32_t ldm_a_m = lane & 15;
    const std::int32_t ldm_a_k = ((lane >> 4) & 1) * 8;
    const std::int32_t ldm_b_n = ((lane >> 4) * 8) + (lane & 7);
    const std::int32_t ldm_b_k = ((lane >> 3) & 1) * 8;

    const std::int32_t steps = k / kTileK;
    prefetch(0);
    commit(0);
    __syncthreads();

    for (std::int32_t s = 0; s < steps; ++s) {
        const int st = s & 1;
        if (s + 1 < steps) {
            prefetch((s + 1) * kTileK);
        }
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int k_base = ks * 16;
            std::uint32_t a_frag[2][4];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int m_base = wm * 32 + mi * 16;
                ldmatrix_x4(a_frag[mi], &smem_a[st][m_base + ldm_a_m][k_base + ldm_a_k]);
            }
#pragma unroll
            for (int np = 0; np < 2; ++np) {
                const int n_base = wn * 32 + np * 16;
                std::uint32_t b_frag[4];
                ldmatrix_x4(b_frag, &smem_b[st][n_base + ldm_b_n][k_base + ldm_b_k]);
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    mma(acc[mi][np * 2], a_frag[mi], b_frag[0], b_frag[1]);
                    mma(acc[mi][np * 2 + 1], a_frag[mi], b_frag[2], b_frag[3]);
                }
            }
        }
        if (s + 1 < steps) {
            commit(st ^ 1);
        }
        __syncthreads();
    }

#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const std::int32_t mr0 = m0 + wm * 32 + mi * 16 + gid;
        const std::int32_t mr1 = mr0 + 8;
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const std::int32_t nc0 = n0 + wn * 32 + ni * 8 + l4 * 2;
            const std::int32_t nc1 = nc0 + 1;
            const float* c         = acc[mi][ni];
            if (mr0 < tokens) {
                if (nc0 < experts)
                    scores[nc0 + static_cast<std::int64_t>(mr0) * experts] =
                        1.0F / (1.0F + expf(-c[0]));
                if (nc1 < experts)
                    scores[nc1 + static_cast<std::int64_t>(mr0) * experts] =
                        1.0F / (1.0F + expf(-c[1]));
            }
            if (mr1 < tokens) {
                if (nc0 < experts)
                    scores[nc0 + static_cast<std::int64_t>(mr1) * experts] =
                        1.0F / (1.0F + expf(-c[2]));
                if (nc1 < experts)
                    scores[nc1 + static_cast<std::int64_t>(mr1) * experts] =
                        1.0F / (1.0F + expf(-c[3]));
            }
        }
    }
}

// One block (256 threads) per token: parallel argmax reduction preserving exact tie-breaking
// (higher selector wins; ties pick the lower expert id).
__global__ void __launch_bounds__(256)
    sigmoid_router_select_kernel(const float* __restrict__ scores,
                                 const float* __restrict__ bias,
                                 std::int32_t* __restrict__ idx,
                                 float* __restrict__ wt, std::int32_t experts,
                                 std::int32_t topk, float route_scale) {
    extern __shared__ float selector[];
    __shared__ float w_val[8];
    __shared__ std::int32_t w_idx[8];
    const std::int32_t t    = static_cast<std::int32_t>(blockIdx.x);
    const std::int32_t tid  = static_cast<std::int32_t>(threadIdx.x);
    const std::int32_t lane = tid & 31;
    const std::int32_t warp = tid >> 5;
    for (std::int32_t e = tid; e < experts; e += 256) {
        selector[e] = scores[e + static_cast<std::int64_t>(t) * experts] + bias[e];
    }
    __syncthreads();
    std::int32_t* dst_idx = idx + static_cast<std::int64_t>(t) * topk;
    float* dst_wt         = wt + static_cast<std::int64_t>(t) * topk;
    float sum             = 0.0F;
    for (std::int32_t j = 0; j < topk; ++j) {
        float best_val        = -3.402823e38F;
        std::int32_t best_id  = -1;
        for (std::int32_t e = tid; e < experts; e += 256) {
            const float v = selector[e];
            if (v > best_val || (v == best_val && (best_id < 0 || e < best_id))) {
                best_val = v;
                best_id  = e;
            }
        }
        for (int off = 16; off > 0; off >>= 1) {
            const float ov       = __shfl_down_sync(0xFFFFFFFFU, best_val, off);
            const std::int32_t oi = __shfl_down_sync(0xFFFFFFFFU, best_id, off);
            if (ov > best_val || (ov == best_val && oi >= 0 && (best_id < 0 || oi < best_id))) {
                best_val = ov;
                best_id  = oi;
            }
        }
        if (lane == 0) {
            w_val[warp] = best_val;
            w_idx[warp] = best_id;
        }
        __syncthreads();
        if (tid == 0) {
            float bv = -3.402823e38F;
            std::int32_t bi = -1;
            for (int w = 0; w < 8; ++w) {
                const float ov = w_val[w];
                const std::int32_t oi = w_idx[w];
                if (oi >= 0 && (ov > bv || (ov == bv && (bi < 0 || oi < bi)))) {
                    bv = ov;
                    bi = oi;
                }
            }
            if (bi >= 0) {
                std::int32_t* slot = reinterpret_cast<std::int32_t*>(&selector[bi]);
                slot[0]            = -0x7F000000;
            }
            const float sc = bi >= 0 ? scores[bi + static_cast<std::int64_t>(t) * experts] : 0.0F;
            dst_idx[j]     = bi;
            dst_wt[j]      = sc;
            sum += sc;
        }
        __syncthreads();
    }
    if (tid == 0) {
        const float inv = sum > 0.0F ? route_scale / sum : 0.0F;
        for (std::int32_t j = 0; j < topk; ++j) dst_wt[j] *= inv;
    }
}

} // namespace infernix::ops
