#pragma once

// infernix::ops - GPU-side grouped MXFP4 latent MoE for prefill (T > 8) and small-batch
// expert-deduplicated grouping for decode/verify (T <= 8).
//
// Zero host synchronization, zero per-expert CPU loops, deterministic atomic-free reduction.
// Prefill uses Blackwell BF16 Tensor Core mma.sync.aligned.m16n8k16 with on-the-fly exact MXFP4
// (E2M1 + UE8M0 g32) dequantization into bank-conflict-free shared memory.

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>

namespace infernix::ops {

namespace mxfp4_moe_prefill_detail {

constexpr int kTileM     = 64;  // tokens per grouped tile
constexpr int kTileN     = 128; // output rows per CTA (2x reuse of A per CTA)
constexpr int kTileK     = 32;  // one MXFP4 group per SMEM stage
constexpr int kSmemLd    = 40;  // BF16 stride (80 B) to avoid bank conflicts on ldmatrix/MMA
constexpr int kWarpsM    = 2;
constexpr int kWarpsN    = 4;
constexpr int kThreads   = kWarpsM * kWarpsN * 32; // 256

__device__ __forceinline__ uint4 ld_global_cs_u4_pf(const void* ptr) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ float ue8m0_f32(std::uint8_t s) {
    if (s == 0U) { return __uint_as_float(0x00400000U); }
    if (s == 255U) { return __uint_as_float(0x7FC00000U); }
    return __uint_as_float(static_cast<std::uint32_t>(s) << 23);
}

__device__ __forceinline__ __nv_bfloat162 e2m1_pair_to_bf162(unsigned byte, float scale) {
    union {
        unsigned bits;
        __half2 h2;
    } tmp;
    asm("{\n"
        ".reg .b8 packed;\n"
        "mov.b32 {packed, _, _, _}, %1;\n"
        "cvt.rn.f16x2.e2m1x2 %0, packed;\n"
        "}\n"
        : "=r"(tmp.bits)
        : "r"(byte & 0xFFU));
    const float2 f = __half22float2(tmp.h2);
    return __floats2bfloat162_rn(f.x * scale, f.y * scale);
}

__device__ __forceinline__ void ldmatrix_x4_bf16(std::uint32_t (&dst)[4], const void* smem_ptr) {
    const std::uint32_t addr = static_cast<std::uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(dst[0]), "=r"(dst[1]), "=r"(dst[2]), "=r"(dst[3])
                 : "r"(addr));
}

__device__ __forceinline__ void mma_m16n8k16_bf16(float (&c)[4], const std::uint32_t (&a)[4],
                                                  std::uint32_t b0, std::uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ float fast_tanhf(float x) {
    float r;
    asm("tanh.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

} // namespace mxfp4_moe_prefill_detail

// Single-CTA GPU grouping over `idx [topk, tokens]` (experts <= 1024).
// Writes:
//   - expert_offsets[experts + 1]
//   - sorted_tok[total], tok_to_sorted[total]
//   - tile_expert[max_tiles], tile_start[max_tiles], tile_count[max_tiles], total_tiles[1]
__global__ void __launch_bounds__(512)
    mxfp4_moe_group_sort_kernel(const std::int32_t* __restrict__ idx,
                                std::int32_t* __restrict__ expert_offsets,
                                std::int32_t* __restrict__ sorted_tok,
                                std::int32_t* __restrict__ tok_to_sorted,
                                std::int32_t* __restrict__ tile_expert,
                                std::int32_t* __restrict__ tile_start,
                                std::int32_t* __restrict__ tile_count,
                                std::int32_t* __restrict__ total_tiles,
                                std::int32_t experts, std::int32_t topk, std::int32_t tokens,
                                std::int32_t max_tiles) {
    constexpr int kMaxExp = 1024;
    __shared__ std::int32_t counts[kMaxExp];
    __shared__ std::int32_t cursors[kMaxExp];
    __shared__ std::int32_t tiles[kMaxExp];
    const std::int32_t tid   = static_cast<std::int32_t>(threadIdx.x);
    const std::int32_t total = topk * tokens;

    for (std::int32_t e = tid; e < experts; e += 512) {
        counts[e] = 0;
    }
    __syncthreads();

    for (std::int32_t p = tid; p < total; p += 512) {
        const std::int32_t e = idx[p];
        if (e >= 0 && e < experts) { atomicAdd(&counts[e], 1); }
    }
    __syncthreads();

    // Exclusive prefix sums for offsets and tile counts (thread 0, experts <= 1024 is ~2 us).
    if (tid == 0) {
        std::int32_t off = 0;
        std::int32_t tl  = 0;
        for (std::int32_t e = 0; e < experts; ++e) {
            const std::int32_t c = counts[e];
            expert_offsets[e]    = off;
            cursors[e]           = off;
            tiles[e]             = tl;
            const std::int32_t nt =
                (c + mxfp4_moe_prefill_detail::kTileM - 1) / mxfp4_moe_prefill_detail::kTileM;
            off += c;
            tl += nt;
        }
        expert_offsets[experts] = off;
        *total_tiles            = tl;
    }
    __syncthreads();

    for (std::int32_t p = tid; p < total; p += 512) {
        const std::int32_t e = idx[p];
        if (e >= 0 && e < experts) {
            const std::int32_t dst = atomicAdd(&cursors[e], 1);
            sorted_tok[dst]        = p / topk;
            tok_to_sorted[p]       = dst;
        } else {
            tok_to_sorted[p] = -1;
        }
    }

    for (std::int32_t e = tid; e < experts; e += 512) {
        const std::int32_t c = counts[e];
        if (c == 0) continue;
        const std::int32_t off0 = expert_offsets[e];
        const std::int32_t tl0  = tiles[e];
        const std::int32_t nt =
            (c + mxfp4_moe_prefill_detail::kTileM - 1) / mxfp4_moe_prefill_detail::kTileM;
        for (std::int32_t t = 0; t < nt; ++t) {
            const std::int32_t dst_t = tl0 + t;
            if (dst_t < max_tiles) {
                const std::int32_t local_off = t * mxfp4_moe_prefill_detail::kTileM;
                tile_expert[dst_t]           = e;
                tile_start[dst_t]            = off0 + local_off;
                tile_count[dst_t] =
                    min(mxfp4_moe_prefill_detail::kTileM, c - local_off);
            }
        }
    }
}

// Grouped MXFP4 Tensor Core GEMM (m16n8k16 BF16 MMA) over sorted token tiles.
// `is_up == true`: reads w1 [N=inter, K=latent], applies bf16->clamped_relu2->bf16 epilogue.
// `is_up == false`: reads w2 [N=latent, K=inter], writes bf16 linear output.
template <bool kIsUp>
__global__ void __launch_bounds__(mxfp4_moe_prefill_detail::kThreads)
    mxfp4_grouped_mma_kernel(const __nv_bfloat16* __restrict__ x,
                             const std::uint64_t* __restrict__ table,
                             const std::int32_t* __restrict__ sorted_tok,
                             const std::int32_t* __restrict__ tile_expert,
                             const std::int32_t* __restrict__ tile_start,
                             const std::int32_t* __restrict__ tile_count,
                             const std::int32_t* __restrict__ total_tiles,
                             __nv_bfloat16* __restrict__ out, std::int32_t n_dim,
                             std::int32_t k_dim, float clamp_scale) {
    using namespace mxfp4_moe_prefill_detail;
    const std::int32_t t_idx = static_cast<std::int32_t>(blockIdx.y);
    if (t_idx >= *total_tiles) return;

    const std::int32_t e       = tile_expert[t_idx];
    const std::int32_t row0    = tile_start[t_idx];
    const std::int32_t m_valid = tile_count[t_idx];
    const std::int32_t n0      = static_cast<std::int32_t>(blockIdx.x) * kTileN;

    const std::uint8_t* codes = reinterpret_cast<const std::uint8_t*>(
        table[static_cast<std::int64_t>(e) * 4 + (kIsUp ? 0 : 2)]);
    const std::uint8_t* scales = reinterpret_cast<const std::uint8_t*>(
        table[static_cast<std::int64_t>(e) * 4 + (kIsUp ? 1 : 3)]);
    const std::int32_t groups = k_dim >> 5;

    __shared__ __align__(16) __nv_bfloat16 smem_a[2][kTileM][kSmemLd];
    __shared__ __align__(16) __nv_bfloat16 smem_b[2][kTileN][kSmemLd];
    __shared__ std::int32_t s_tok[kTileM];

    const std::int32_t tid  = static_cast<std::int32_t>(threadIdx.x);
    const std::int32_t warp = tid >> 5;
    const std::int32_t lane = tid & 31;
    const std::int32_t wm   = warp / kWarpsN; // 0..1 (32 tok each)
    const std::int32_t wn   = warp % kWarpsN; // 0..3 (16 rows each)

    if (tid < kTileM) {
        s_tok[tid] = tid < m_valid ? (kIsUp ? sorted_tok[row0 + tid] : (row0 + tid)) : -1;
    }
    __syncthreads();

    // All 256 threads participate in both A and B loads & dequant:
    //   A: 1 uint4 per thread (m = tid >> 2, k4 = (tid & 3) * 8)
    //   B: 1 uint2 per thread (rn = tid >> 1, half = tid & 1, 8 MXFP4 bytes = 16 weights)
    const std::int32_t a_m    = tid >> 2;
    const std::int32_t a_k4   = (tid & 3) * 8;
    const std::int32_t a_tok  = s_tok[a_m];
    const std::int32_t b_rn   = tid >> 1;
    const std::int32_t b_half = tid & 1;
    const std::int32_t b_nr   = n0 + b_rn;

    uint4 a_reg          = make_uint4(0U, 0U, 0U, 0U);
    uint4 b_w4_reg       = make_uint4(0U, 0U, 0U, 0U);
    std::uint8_t b_s_reg = 0U;

    const auto prefetch_a = [&](int g) {
        const std::int32_t k0 = g * kTileK;
        if (a_tok >= 0 && k0 + a_k4 < k_dim) {
            a_reg = *reinterpret_cast<const uint4*>(
                x + static_cast<std::int64_t>(a_tok) * k_dim + k0 + a_k4);
        } else {
            a_reg = make_uint4(0U, 0U, 0U, 0U);
        }
    };

    // b_half == 0 loads group g_pair (16B), b_half == 1 loads group g_pair + 1 (16B)
    // Together they form a contiguous 32-byte DRAM sector for row b_nr.
    const auto prefetch_b_pair = [&](int g_pair) {
        const std::int32_t g_mine = g_pair + b_half;
        if (b_nr < n_dim && g_mine < groups) {
            b_s_reg = scales[static_cast<std::int64_t>(b_nr >> 4) * groups * 16 + g_mine * 16 +
                             (b_nr & 15)];
            b_w4_reg = ld_global_cs_u4_pf(codes + static_cast<std::int64_t>(b_nr) * (k_dim >> 1) +
                                          static_cast<std::int64_t>(g_mine) * 16);
        } else {
            b_s_reg  = 0U;
            b_w4_reg = make_uint4(0U, 0U, 0U, 0U);
        }
    };

    const auto commit_a = [&](int st) {
        *reinterpret_cast<uint4*>(&smem_a[st][a_m][a_k4]) = a_reg;
    };

    const auto commit_b = [&](int st, int is_odd) {
        const std::uint32_t peer_x = __shfl_xor_sync(0xFFFFFFFFU, b_w4_reg.x, 1);
        const std::uint32_t peer_y = __shfl_xor_sync(0xFFFFFFFFU, b_w4_reg.y, 1);
        const std::uint32_t peer_z = __shfl_xor_sync(0xFFFFFFFFU, b_w4_reg.z, 1);
        const std::uint32_t peer_w = __shfl_xor_sync(0xFFFFFFFFU, b_w4_reg.w, 1);
        const std::uint32_t peer_s =
            __shfl_xor_sync(0xFFFFFFFFU, static_cast<std::uint32_t>(b_s_reg), 1);
        std::uint32_t w0, w1;
        std::uint8_t s_use;
        if (is_odd == 0) {
            w0    = (b_half == 0) ? b_w4_reg.x : peer_z;
            w1    = (b_half == 0) ? b_w4_reg.y : peer_w;
            s_use = (b_half == 0) ? b_s_reg : static_cast<std::uint8_t>(peer_s);
        } else {
            w0    = (b_half == 0) ? peer_x : b_w4_reg.z;
            w1    = (b_half == 0) ? peer_y : b_w4_reg.w;
            s_use = (b_half == 0) ? static_cast<std::uint8_t>(peer_s) : b_s_reg;
        }
        if (b_nr < n_dim) {
            const float sc               = ue8m0_f32(s_use);
            const std::uint32_t words[2] = {w0, w1};
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                const std::uint32_t word = words[c];
                __nv_bfloat162 out2[4];
                out2[0] = e2m1_pair_to_bf162(word, sc);
                out2[1] = e2m1_pair_to_bf162(word >> 8, sc);
                out2[2] = e2m1_pair_to_bf162(word >> 16, sc);
                out2[3] = e2m1_pair_to_bf162(word >> 24, sc);
                *reinterpret_cast<uint4*>(&smem_b[st][b_rn][b_half * 16 + c * 8]) =
                    *reinterpret_cast<const uint4*>(out2);
            }
        } else {
            const uint4 z = make_uint4(0U, 0U, 0U, 0U);
            *reinterpret_cast<uint4*>(&smem_b[st][b_rn][b_half * 16])     = z;
            *reinterpret_cast<uint4*>(&smem_b[st][b_rn][b_half * 16 + 8]) = z;
        }
    };

    float acc[2][4][4] = {};
    const std::int32_t gid = lane >> 2; // 0..7
    const std::int32_t l4  = lane & 3;  // 0..3

    // Exact ldmatrix.x4 lane offsets for A (16x16) and B (pair of 8x16 tiles).
    const std::int32_t ldm_a_m = lane & 15;
    const std::int32_t ldm_a_k = ((lane >> 4) & 1) * 8;
    const std::int32_t ldm_b_n = ((lane >> 4) * 8) + (lane & 7);
    const std::int32_t ldm_b_k = ((lane >> 3) & 1) * 8;

    prefetch_a(0);
    prefetch_b_pair(0);
    commit_a(0);
    commit_b(0, 0);
    __syncthreads();

    for (std::int32_t g = 0; g < groups; ++g) {
        const int st = g & 1;
        if (g + 1 < groups) {
            prefetch_a(g + 1);
            if (st == 1) {
                prefetch_b_pair(g + 1);
            }
        }
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int k_base = ks * 16;
            std::uint32_t a_frag[2][4];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int m_base = wm * 32 + mi * 16;
                ldmatrix_x4_bf16(a_frag[mi], &smem_a[st][m_base + ldm_a_m][k_base + ldm_a_k]);
            }
#pragma unroll
            for (int np = 0; np < 2; ++np) {
                const int n_base = wn * 32 + np * 16;
                std::uint32_t b_frag[4];
                ldmatrix_x4_bf16(b_frag, &smem_b[st][n_base + ldm_b_n][k_base + ldm_b_k]);
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    mma_m16n8k16_bf16(acc[mi][np * 2], a_frag[mi], b_frag[0], b_frag[1]);
                    mma_m16n8k16_bf16(acc[mi][np * 2 + 1], a_frag[mi], b_frag[2], b_frag[3]);
                }
            }
        }
        if (g + 1 < groups) {
            commit_a(st ^ 1);
            commit_b(st ^ 1, st ^ 1);
        }
        __syncthreads();
    }

    const float inv_clamp = kIsUp ? (1.0F / clamp_scale) : 0.0F;
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int mr0 = wm * 32 + mi * 16 + gid;
        const int mr1 = mr0 + 8;
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int nc0 = n0 + wn * 32 + ni * 8 + l4 * 2;
            if (nc0 >= n_dim) continue;
            const auto epilogue = [&](float v) -> __nv_bfloat16 {
                if constexpr (kIsUp) {
                    const float h = __bfloat162float(__float2bfloat16_rn(v));
                    const float c = clamp_scale * fast_tanhf(h * inv_clamp);
                    const float r = c > 0.0F ? c : 0.0F;
                    return __float2bfloat16_rn(r * r);
                } else {
                    return __float2bfloat16_rn(v);
                }
            };
            if (mr0 < m_valid) {
                __nv_bfloat16* dst = out + static_cast<std::int64_t>(row0 + mr0) * n_dim + nc0;
                dst[0]             = epilogue(acc[mi][ni][0]);
                if (nc0 + 1 < n_dim) dst[1] = epilogue(acc[mi][ni][1]);
            }
            if (mr1 < m_valid) {
                __nv_bfloat16* dst = out + static_cast<std::int64_t>(row0 + mr1) * n_dim + nc0;
                dst[0]             = epilogue(acc[mi][ni][2]);
                if (nc0 + 1 < n_dim) dst[1] = epilogue(acc[mi][ni][3]);
            }
        }
    }
}

// Atomic-free weighted scatter-reduce from sorted `part [latent, total]` into `acc [latent, tokens]`.
__global__ void __launch_bounds__(256)
    mxfp4_moe_sorted_reduce_kernel(const __nv_bfloat16* __restrict__ part,
                                   const float* __restrict__ wt,
                                   const std::int32_t* __restrict__ tok_to_sorted,
                                   float* __restrict__ acc, std::int32_t latent,
                                   std::int32_t topk) {
    const std::int32_t row =
        static_cast<std::int32_t>(blockIdx.x) * 256 + static_cast<std::int32_t>(threadIdx.x);
    if (row >= latent) return;
    const std::int32_t tok       = static_cast<std::int32_t>(blockIdx.y);
    const std::int64_t base_slot = static_cast<std::int64_t>(tok) * topk;
    float sum                    = 0.0F;
    for (std::int32_t j = 0; j < topk; ++j) {
        const std::int32_t sr = tok_to_sorted[base_slot + j];
        if (sr >= 0) {
            sum = fmaf(__bfloat162float(part[static_cast<std::int64_t>(sr) * latent + row]),
                       wt[base_slot + j], sum);
        }
    }
    acc[static_cast<std::int64_t>(tok) * latent + row] = sum;
}

} // namespace infernix::ops
