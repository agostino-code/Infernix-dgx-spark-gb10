#pragma once

// infernix::ops - one-token NemoChonk latent MoE: device-dispatched expert GEMVs over the packed
// MXFP4 weights, the clamped-ReLU2 in the up epilogue and the slot sum in the final kernel.

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>

namespace infernix::ops {

// Exact UE8M0 scale -> FP32 power of two without calling ldexpf().
__device__ __forceinline__ float ue8m0_to_fp32(std::uint8_t s) {
    if (s == 0U) { return __uint_as_float(0x00400000U); } // 2^-127 (subnormal)
    if (s == 255U) { return __uint_as_float(0x7FC00000U); } // NaN
    return __uint_as_float(static_cast<std::uint32_t>(s) << 23);
}

// Exact pair decode of two E2M1 nibbles packed in one byte (lo nibble -> .x, hi nibble -> .y).
__device__ __forceinline__ float2 mxfp4_pair_to_float2(unsigned byte) {
    union {
        unsigned bits;
        __half2 h2;
    } out;
    asm("{\n"
        ".reg .b8 packed;\n"
        "mov.b32 {packed, _, _, _}, %1;\n"
        "cvt.rn.f16x2.e2m1x2 %0, packed;\n"
        "}\n"
        : "=r"(out.bits)
        : "r"(byte & 0xFFU));
    return __half22float2(out.h2);
}

__device__ __forceinline__ uint4 ld_global_cs_u4(const void* ptr) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ float fast_tanhf_moe(float x) {
    float r;
    asm("tanh.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

// One warp computes two output rows (row0, row0+1) for one expert slot: each lane decodes one full
// MXFP4 group (32 E2M1 codes = 16 B uint4 ld.global.cs + 1 UE8M0 scale) per step, reading the
// BF16 activation vector `s_x` from shared memory.
__device__ __forceinline__ float2 mxfp4_row_dot2(const __nv_bfloat16* __restrict__ s_x,
                                                 const std::uint8_t* __restrict__ codes,
                                                 const std::uint8_t* __restrict__ scales,
                                                 std::int32_t row0, std::int32_t n_dim,
                                                 std::int32_t k) {
    const std::int32_t lane    = static_cast<std::int32_t>(threadIdx.x & 31);
    const std::int32_t groups  = k >> 5;
    const std::int32_t row_bytes = k >> 1;
    const bool has_r1          = (row0 + 1) < n_dim;
    const std::uint8_t* c0     = codes + static_cast<std::int64_t>(row0) * row_bytes;
    const std::uint8_t* c1     = c0 + row_bytes;
    const std::uint8_t* st0 =
        scales + static_cast<std::int64_t>(row0 >> 4) * groups * 16 + (row0 & 15);
    const std::uint8_t* st1 =
        scales + static_cast<std::int64_t>((row0 + 1) >> 4) * groups * 16 + ((row0 + 1) & 15);

    float acc0 = 0.0F;
    float acc1 = 0.0F;
    for (std::int32_t g = lane; g < groups; g += 32) {
        const float sc0 = ue8m0_to_fp32(st0[g * 16]);
        const uint4 w0  = ld_global_cs_u4(c0 + static_cast<std::int64_t>(g) * 16);
        const std::uint32_t w0_words[4] = {w0.x, w0.y, w0.z, w0.w};

        uint4 w1 = make_uint4(0U, 0U, 0U, 0U);
        float sc1 = 0.0F;
        if (has_r1) {
            sc1 = ue8m0_to_fp32(st1[g * 16]);
            w1  = ld_global_cs_u4(c1 + static_cast<std::int64_t>(g) * 16);
        }
        const std::uint32_t w1_words[4] = {w1.x, w1.y, w1.z, w1.w};

        const uint4* x4_ptr = reinterpret_cast<const uint4*>(s_x + static_cast<std::int64_t>(g) * 32);
        float gacc0 = 0.0F;
        float gacc1 = 0.0F;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const uint4 xv = x4_ptr[c];
            const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
            const std::uint32_t word0 = w0_words[c];
            const std::uint32_t word1 = w1_words[c];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 px  = __bfloat1622float2(xp[j]);
                const float2 q0  = mxfp4_pair_to_float2(word0 >> (8 * j));
                gacc0            = fmaf(q0.x, px.x, gacc0);
                gacc0            = fmaf(q0.y, px.y, gacc0);
                if (has_r1) {
                    const float2 q1 = mxfp4_pair_to_float2(word1 >> (8 * j));
                    gacc1           = fmaf(q1.x, px.x, gacc1);
                    gacc1           = fmaf(q1.y, px.y, gacc1);
                }
            }
        }
        acc0 = fmaf(gacc0, sc0, acc0);
        if (has_r1) {
            acc1 = fmaf(gacc1, sc1, acc1);
        }
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc0 += __shfl_down_sync(0xFFFFFFFFU, acc0, offset);
        acc1 += __shfl_down_sync(0xFFFFFFFFU, acc1, offset);
    }
    return make_float2(acc0, acc1);
}

struct ExpertPointers {
    const std::uint8_t* w1_codes;
    const std::uint8_t* w1_scales;
    const std::uint8_t* w2_codes;
    const std::uint8_t* w2_scales;
};

__device__ __forceinline__ ExpertPointers expert_pointers(const std::uint64_t* table,
                                                          std::int32_t e) {
    ExpertPointers out;
    out.w1_codes  = reinterpret_cast<const std::uint8_t*>(table[static_cast<std::int64_t>(e) * 4 + 0]);
    out.w1_scales = reinterpret_cast<const std::uint8_t*>(table[static_cast<std::int64_t>(e) * 4 + 1]);
    out.w2_codes  = reinterpret_cast<const std::uint8_t*>(table[static_cast<std::int64_t>(e) * 4 + 2]);
    out.w2_scales = reinterpret_cast<const std::uint8_t*>(table[static_cast<std::int64_t>(e) * 4 + 3]);
    return out;
}

// act[r, tok*topk + slot] = bf16(relu2(bf16(dot(w1[idx[tok,slot]], x[:, tok])))).
template <int kWarps>
__global__ void __launch_bounds__(kWarps * 32)
    mxfp4_moe_up_kernel(const __nv_bfloat16* __restrict__ x,
                        const std::int32_t* __restrict__ idx,
                        const std::uint64_t* __restrict__ table,
                        __nv_bfloat16* __restrict__ act, std::int32_t experts,
                        std::int32_t latent, std::int32_t inter, std::int32_t topk,
                        float clamp_scale) {
    extern __shared__ __nv_bfloat16 s_x[];
    const std::int32_t tid       = static_cast<std::int32_t>(threadIdx.x);
    const std::int32_t warp      = tid >> 5;
    const std::int32_t lane      = tid & 31;
    const std::int32_t row0      = (static_cast<std::int32_t>(blockIdx.x) * kWarps + warp) * 2;
    const std::int32_t slot      = static_cast<std::int32_t>(blockIdx.y);
    const std::int32_t tok       = static_cast<std::int32_t>(blockIdx.z);
    const std::int64_t flat_slot = static_cast<std::int64_t>(tok) * topk + slot;
    const std::int32_t e         = idx[flat_slot];

    const __nv_bfloat16* x_col = x + static_cast<std::int64_t>(tok) * latent;
    const std::int32_t latent_u4 = latent >> 3;
    const uint4* x_u4            = reinterpret_cast<const uint4*>(x_col);
    uint4* s_u4                  = reinterpret_cast<uint4*>(s_x);
    for (std::int32_t i = tid; i < latent_u4; i += kWarps * 32) {
        s_u4[i] = x_u4[i];
    }
    __syncthreads();

    if (row0 >= inter) return;
    float2 val = make_float2(0.0F, 0.0F);
    if (e >= 0 && e < experts) {
        const ExpertPointers p = expert_pointers(table, e);
        const float2 dots      = mxfp4_row_dot2(s_x, p.w1_codes, p.w1_scales, row0, inter, latent);
        const float inv_clamp  = 1.0F / clamp_scale;
        const auto ep = [&](float d) -> float {
            const float h       = __bfloat162float(__float2bfloat16_rn(d));
            const float clamped = clamp_scale * fast_tanhf_moe(h * inv_clamp);
            const float r       = clamped > 0.0F ? clamped : 0.0F;
            return r * r;
        };
        val.x = ep(dots.x);
        val.y = ep(dots.y);
    }
    if (lane == 0) {
        act[flat_slot * inter + row0] = __float2bfloat16_rn(val.x);
        if (row0 + 1 < inter) {
            act[flat_slot * inter + row0 + 1] = __float2bfloat16_rn(val.y);
        }
    }
}

// part[r, tok*topk + slot] = bf16(dot(w2[idx[tok,slot]], act[:, tok*topk + slot])).
template <int kWarps>
__global__ void __launch_bounds__(kWarps * 32)
    mxfp4_moe_down_kernel(const __nv_bfloat16* __restrict__ act,
                          const std::int32_t* __restrict__ idx,
                          const std::uint64_t* __restrict__ table,
                          __nv_bfloat16* __restrict__ part, std::int32_t experts,
                          std::int32_t latent, std::int32_t inter, std::int32_t topk) {
    extern __shared__ __nv_bfloat16 s_x[];
    const std::int32_t tid       = static_cast<std::int32_t>(threadIdx.x);
    const std::int32_t warp      = tid >> 5;
    const std::int32_t lane      = tid & 31;
    const std::int32_t row0      = (static_cast<std::int32_t>(blockIdx.x) * kWarps + warp) * 2;
    const std::int32_t slot      = static_cast<std::int32_t>(blockIdx.y);
    const std::int32_t tok       = static_cast<std::int32_t>(blockIdx.z);
    const std::int64_t flat_slot = static_cast<std::int64_t>(tok) * topk + slot;
    const std::int32_t e         = idx[flat_slot];

    const __nv_bfloat16* a_col = act + flat_slot * inter;
    const std::int32_t inter_u4 = inter >> 3;
    const uint4* a_u4           = reinterpret_cast<const uint4*>(a_col);
    uint4* s_u4                 = reinterpret_cast<uint4*>(s_x);
    for (std::int32_t i = tid; i < inter_u4; i += kWarps * 32) {
        s_u4[i] = a_u4[i];
    }
    __syncthreads();

    if (row0 >= latent) return;
    float2 val = make_float2(0.0F, 0.0F);
    if (e >= 0 && e < experts) {
        const ExpertPointers p = expert_pointers(table, e);
        val = mxfp4_row_dot2(s_x, p.w2_codes, p.w2_scales, row0, latent, inter);
    }
    if (lane == 0) {
        part[flat_slot * latent + row0] = __float2bfloat16_rn(val.x);
        if (row0 + 1 < latent) {
            part[flat_slot * latent + row0 + 1] = __float2bfloat16_rn(val.y);
        }
    }
}

__global__ void mxfp4_moe_reduce_kernel(const __nv_bfloat16* __restrict__ part,
                                        const float* __restrict__ wt,
                                        float* __restrict__ acc, std::int32_t latent,
                                        std::int32_t topk) {
    const std::int32_t row =
        static_cast<std::int32_t>(blockIdx.x) * static_cast<std::int32_t>(blockDim.x) + static_cast<std::int32_t>(threadIdx.x);
    const std::int32_t tok = static_cast<std::int32_t>(blockIdx.y);
    if (row >= latent) return;
    const std::int64_t base_slot = static_cast<std::int64_t>(tok) * topk;
    float sum = 0.0F;
    for (std::int32_t j = 0; j < topk; ++j) {
        sum = fmaf(__bfloat162float(part[(base_slot + j) * latent + row]), wt[base_slot + j], sum);
    }
    acc[static_cast<std::int64_t>(tok) * latent + row] = sum;
}

// Single-CTA GPU expert deduplication for small decode/verify batches (`total = topk * tokens <= 80`).
// Groups duplicate expert IDs so each unique expert's MXFP4 weights are streamed ONCE per chunk of
// up to 4 slots.
__global__ void __launch_bounds__(32)
    mxfp4_moe_group_small_kernel(const std::int32_t* __restrict__ idx,
                                 std::int32_t* __restrict__ u_expert,
                                 std::int32_t* __restrict__ u_count,
                                 std::int32_t* __restrict__ u_slots,
                                 std::int32_t* __restrict__ u_toks,
                                 std::int32_t* __restrict__ num_unique,
                                 std::int32_t experts, std::int32_t topk,
                                 std::int32_t tokens) {
    if (threadIdx.x != 0) return;
    const std::int32_t total = topk * tokens;
    std::int32_t nu = 0;
    for (std::int32_t flat = 0; flat < total; ++flat) {
        const std::int32_t e = idx[flat];
        if (e < 0 || e >= experts) continue;
        std::int32_t found = -1;
        for (std::int32_t u = 0; u < nu; ++u) {
            if (u_expert[u] == e) {
                found = u;
                break;
            }
        }
        if (found < 0) {
            found = nu++;
            u_expert[found] = e;
            u_count[found]  = 0;
        }
        const std::int32_t c = u_count[found];
        if (c < 8) {
            u_slots[found * 8 + c] = flat;
            u_toks[found * 8 + c]  = flat / topk;
            u_count[found]         = c + 1;
        }
    }
    *num_unique = nu;
}

// Compute up to 4 slots of one expert sharing the same loaded uint4 MXFP4 weight rows.
__device__ __forceinline__ void mxfp4_row_dot2_multi(
    const __nv_bfloat16* __restrict__ s_x, const std::uint8_t* __restrict__ codes,
    const std::uint8_t* __restrict__ scales, std::int32_t row0, std::int32_t n_dim,
    std::int32_t k, std::int32_t c_cnt, float (&acc0)[4], float (&acc1)[4]) {
    const std::int32_t lane      = static_cast<std::int32_t>(threadIdx.x & 31);
    const std::int32_t groups    = k >> 5;
    const std::int32_t row_bytes = k >> 1;
    const bool has_r1            = (row0 + 1) < n_dim;
    const std::uint8_t* c0       = codes + static_cast<std::int64_t>(row0) * row_bytes;
    const std::uint8_t* c1       = c0 + row_bytes;
    const std::uint8_t* st0 =
        scales + static_cast<std::int64_t>(row0 >> 4) * groups * 16 + (row0 & 15);
    const std::uint8_t* st1 =
        scales + static_cast<std::int64_t>((row0 + 1) >> 4) * groups * 16 + ((row0 + 1) & 15);

#pragma unroll
    for (int s = 0; s < 4; ++s) {
        acc0[s] = 0.0F;
        acc1[s] = 0.0F;
    }

    for (std::int32_t g = lane; g < groups; g += 32) {
        const float sc0 = ue8m0_to_fp32(st0[g * 16]);
        const uint4 w0  = ld_global_cs_u4(c0 + static_cast<std::int64_t>(g) * 16);
        const std::uint32_t w0_words[4] = {w0.x, w0.y, w0.z, w0.w};

        uint4 w1 = make_uint4(0U, 0U, 0U, 0U);
        float sc1 = 0.0F;
        if (has_r1) {
            sc1 = ue8m0_to_fp32(st1[g * 16]);
            w1  = ld_global_cs_u4(c1 + static_cast<std::int64_t>(g) * 16);
        }
        const std::uint32_t w1_words[4] = {w1.x, w1.y, w1.z, w1.w};

        float g0[4] = {0.0F, 0.0F, 0.0F, 0.0F};
        float g1[4] = {0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const std::uint32_t word0 = w0_words[c];
            const std::uint32_t word1 = w1_words[c];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 q0 = mxfp4_pair_to_float2(word0 >> (8 * j));
                const float2 q1 = has_r1 ? mxfp4_pair_to_float2(word1 >> (8 * j)) : make_float2(0.0F, 0.0F);
#pragma unroll
                for (int s = 0; s < 4; ++s) {
                    if (s < c_cnt) {
                        const __nv_bfloat162 xv = *reinterpret_cast<const __nv_bfloat162*>(
                            s_x + static_cast<std::int64_t>(s) * k + g * 32 + c * 8 + j * 2);
                        const float2 px = __bfloat1622float2(xv);
                        g0[s] = fmaf(q0.x, px.x, fmaf(q0.y, px.y, g0[s]));
                        if (has_r1) {
                            g1[s] = fmaf(q1.x, px.x, fmaf(q1.y, px.y, g1[s]));
                        }
                    }
                }
            }
        }
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            if (s < c_cnt) {
                acc0[s] = fmaf(g0[s], sc0, acc0[s]);
                if (has_r1) acc1[s] = fmaf(g1[s], sc1, acc1[s]);
            }
        }
    }
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        if (s < c_cnt) {
            for (int off = 16; off > 0; off >>= 1) {
                acc0[s] += __shfl_down_sync(0xFFFFFFFFU, acc0[s], off);
                if (has_r1) acc1[s] += __shfl_down_sync(0xFFFFFFFFU, acc1[s], off);
            }
        }
    }
}

template <int kWarps>
__global__ void __launch_bounds__(kWarps * 32)
    mxfp4_moe_up_dedup_kernel(const __nv_bfloat16* __restrict__ x,
                              const std::uint64_t* __restrict__ table,
                              const std::int32_t* __restrict__ u_expert,
                              const std::int32_t* __restrict__ u_count,
                              const std::int32_t* __restrict__ u_slots,
                              const std::int32_t* __restrict__ u_toks,
                              const std::int32_t* __restrict__ num_unique,
                              __nv_bfloat16* __restrict__ act,
                              std::int32_t latent, std::int32_t inter,
                              float clamp_scale) {
    extern __shared__ __nv_bfloat16 s_x[];
    const std::int32_t u = static_cast<std::int32_t>(blockIdx.y);
    if (u >= *num_unique) return;
    const std::int32_t e     = u_expert[u];
    const std::int32_t count = u_count[u];
    const ExpertPointers p   = expert_pointers(table, e);

    const std::int32_t tid       = static_cast<std::int32_t>(threadIdx.x);
    const std::int32_t warp      = tid >> 5;
    const std::int32_t lane      = tid & 31;
    const std::int32_t row0      = (static_cast<std::int32_t>(blockIdx.x) * kWarps + warp) * 2;
    const std::int32_t latent_u4 = latent >> 3;
    const float inv_clamp        = 1.0F / clamp_scale;

    for (std::int32_t c0 = 0; c0 < count; c0 += 4) {
        const std::int32_t c_cnt = min(4, count - c0);
        for (std::int32_t s = 0; s < c_cnt; ++s) {
            const std::int32_t tok = u_toks[u * 8 + c0 + s];
            const uint4* src = reinterpret_cast<const uint4*>(x + static_cast<std::int64_t>(tok) * latent);
            uint4* dst = reinterpret_cast<uint4*>(s_x + static_cast<std::int64_t>(s) * latent);
            for (std::int32_t i = tid; i < latent_u4; i += kWarps * 32) {
                dst[i] = src[i];
            }
        }
        __syncthreads();
        if (row0 < inter) {
            float acc0[4], acc1[4];
            mxfp4_row_dot2_multi(s_x, p.w1_codes, p.w1_scales, row0, inter, latent, c_cnt, acc0, acc1);
            if (lane == 0) {
                for (std::int32_t s = 0; s < c_cnt; ++s) {
                    const std::int64_t slot = u_slots[u * 8 + c0 + s];
                    const auto ep = [&](float d) -> __nv_bfloat16 {
                        const float h = __bfloat162float(__float2bfloat16_rn(d));
                        const float c = clamp_scale * fast_tanhf_moe(h * inv_clamp);
                        const float r = c > 0.0F ? c : 0.0F;
                        return __float2bfloat16_rn(r * r);
                    };
                    act[slot * inter + row0] = ep(acc0[s]);
                    if (row0 + 1 < inter) {
                        act[slot * inter + row0 + 1] = ep(acc1[s]);
                    }
                }
            }
        }
        __syncthreads();
    }
}

template <int kWarps>
__global__ void __launch_bounds__(kWarps * 32)
    mxfp4_moe_down_dedup_kernel(const __nv_bfloat16* __restrict__ act,
                                const std::uint64_t* __restrict__ table,
                                const std::int32_t* __restrict__ u_expert,
                                const std::int32_t* __restrict__ u_count,
                                const std::int32_t* __restrict__ u_slots,
                                const std::int32_t* __restrict__ num_unique,
                                __nv_bfloat16* __restrict__ part,
                                std::int32_t latent, std::int32_t inter) {
    extern __shared__ __nv_bfloat16 s_x[];
    const std::int32_t u = static_cast<std::int32_t>(blockIdx.y);
    if (u >= *num_unique) return;
    const std::int32_t e     = u_expert[u];
    const std::int32_t count = u_count[u];
    const ExpertPointers p   = expert_pointers(table, e);

    const std::int32_t tid      = static_cast<std::int32_t>(threadIdx.x);
    const std::int32_t warp     = tid >> 5;
    const std::int32_t lane     = tid & 31;
    const std::int32_t row0     = (static_cast<std::int32_t>(blockIdx.x) * kWarps + warp) * 2;
    const std::int32_t inter_u4 = inter >> 3;

    for (std::int32_t c0 = 0; c0 < count; c0 += 4) {
        const std::int32_t c_cnt = min(4, count - c0);
        for (std::int32_t s = 0; s < c_cnt; ++s) {
            const std::int64_t slot = u_slots[u * 8 + c0 + s];
            const uint4* src = reinterpret_cast<const uint4*>(act + slot * inter);
            uint4* dst = reinterpret_cast<uint4*>(s_x + static_cast<std::int64_t>(s) * inter);
            for (std::int32_t i = tid; i < inter_u4; i += kWarps * 32) {
                dst[i] = src[i];
            }
        }
        __syncthreads();
        if (row0 < latent) {
            float acc0[4], acc1[4];
            mxfp4_row_dot2_multi(s_x, p.w2_codes, p.w2_scales, row0, latent, inter, c_cnt, acc0, acc1);
            if (lane == 0) {
                for (std::int32_t s = 0; s < c_cnt; ++s) {
                    const std::int64_t slot = u_slots[u * 8 + c0 + s];
                    part[slot * latent + row0] = __float2bfloat16_rn(acc0[s]);
                    if (row0 + 1 < latent) {
                        part[slot * latent + row0 + 1] = __float2bfloat16_rn(acc1[s]);
                    }
                }
            }
        }
        __syncthreads();
    }
}

} // namespace infernix::ops
