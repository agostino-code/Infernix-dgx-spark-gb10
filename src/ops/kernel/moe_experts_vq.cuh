#pragma once

// infernix::ops - DeepSeek-V4.1 routed experts with in-kernel DQVL v3 decode ("decode is the
// multiply", after ds4-dfm-rs cuda/ds41_vq_decode.cuh):
//  - one warp per weight row; the 32 lanes split the row's codewords (one codeword = 8 weights);
//  - the bitstream is read in whole 256-index blocks (3 uint32 per lane, shuffles rebuild the
//    12-bit indices), plus the 13th-bit plane for the 8192-entry codebook layers;
//  - the per-blob E4M3 codebook is staged in shared memory and decoded with the hardware
//    cvt.rn.f16x2.e4m3x2; the weight is bf16(e4m3 * f16 gain) (the VQ student's arithmetic);
//  - the gate/up kernel fuses gate, up and the clamped SwiGLU (the result parked as BF16 in h),
//    the down kernel writes partial[pair][H] and the reduce kernel sums the top-k slots with the
//    router weights in FP32 and rounds once to BF16.
//
// Geometry: hidden 5120, intermediate 2304. Scratch: h [pairs, 2304] BF16, partial [pairs, 5120]
// FP32 (pairs = T * topk). Dynamic shared: the codebook, at most 64 KB (8192 entries, E4M3).

#include "ops/kernel/act_quant_common.cuh"
#include "ops/kernel/vq_ds41_common.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cmath>
#include <cstdint>
#include <cstring>

namespace infernix::ops {

namespace moe_experts_vq_detail {

constexpr int kHidden = 5120;
constexpr int kInter = 2304;
constexpr int kWarps = 32;
constexpr int kThreads = kWarps * 32;  // 1024
// Rows per warp: the block's rows are kWarps * kIters. The rows per block are a template parameter
// (kItersGU/DN below are the wide-block defaults): the launcher picks the small blocks while the
// pair count is low (a decode round: more blocks fill the 48 SMs' waves), the wide blocks with
// many pairs (the prefill: fewer codebook stagings).
constexpr int kItersGU = 4;            // rows per warp: 128 rows per block, gate/up
constexpr int kItersDN = 8;            // rows per warp: 256 rows per block, down
constexpr int kCodebookBytes = 8192 * 8;
constexpr int kBlockRounds = 8;        // 8 rounds = 256 indices per bitstream block
constexpr int kMainBits = 12;          // the main stream is always 12 bits (v3)

// One DQVL v3 payload (an expert matrix).
struct VqMat {
    const unsigned char* cb;
    const unsigned char* gains;
    const unsigned char* main;
    const unsigned char* plane;
    int nidx;       // cols / 8 codewords per row
    int mrow;       // main-stream bytes per row
    int prow;       // 13th-bit-plane bytes per row (0 without the plane)
    int nc;         // codebook entries
    bool plane_on;
    bool ok;
};

__device__ __forceinline__ VqMat vq_open(const unsigned char* blob, int expert, int matrix,
                                         int rows, int cols) {
    VqMat m{};
    m.ok = false;
    const std::uint64_t off = vq_ds41_detail::read_u64(blob + 16 + 24 * expert + 8 * matrix);
    if (off == 0) return m;
    const unsigned char* p = blob + off;
    const int r32 = static_cast<int>(vq_ds41_detail::read_u32(p + 8));
    const int c32 = static_cast<int>(vq_ds41_detail::read_u32(p + 12));
    const std::uint32_t flags = vq_ds41_detail::read_u32(p + 16);
    const std::uint64_t cb_off = vq_ds41_detail::read_u64(p + 24);
    m.nc = static_cast<int>(p[6]) | (static_cast<int>(p[7]) << 8);
    if (r32 != rows || c32 != cols || m.nc <= 0 || m.nc > 8192) return m;
    m.nidx = cols / 8;
    m.mrow = (kMainBits * m.nidx + 7) / 8;
    m.plane_on = (flags & 2u) != 0;
    m.prow = m.plane_on ? (m.nidx + 7) / 8 : 0;
    if (m.plane_on != (m.nc > 4096)) return m;  // the plane is exactly the 13-bit codebook layers
    m.gains = p + 32;
    m.main = m.gains + 2 * rows;
    m.plane = m.main + static_cast<std::int64_t>(rows) * m.mrow;
    m.cb = blob + cb_off;
    m.ok = true;
    return m;
}

// E4M3 pair -> half2 via the hardware conversion (exact for the e4m3 subset; sm_89+).
__device__ __forceinline__ __half2 vq_e4m3x2(unsigned int two) {
    unsigned int h;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h) : "h"(static_cast<unsigned short>(two & 0xFFFFu)));
    __half2 out;
    std::memcpy(&out, &h, 4);
    return out;
}

__device__ __forceinline__ float vq_bf16_round(float v) {
    return __bfloat162float(__float2bfloat16_rn(v));
}

// Compensated (Kahan) accumulation of one product: the Op's BF16 boundaries must match the FP64
// oracle, so the row sums are kept correctly rounded (a sloppy order flips the e4m3 quant
// boundaries of the activation and fails the BF16-bound criterion).
__device__ __forceinline__ void vq_kahan_add(float& acc, float& comp, float value) {
    const float y = value - comp;
    const float t = acc + y;
    comp = (t - acc) - y;
    acc = t;
}

// The 8 weights of one codeword as bf16(e4m3 * gain), accumulated with the 8 BF16 activations in
// xw (two bf16 per uint32 word).
__device__ __forceinline__ void vq_dot8(unsigned int v, uint4 xw, const unsigned char* cb,
                                        float gain, float& acc, float& comp) {
    const uint2 cw = *reinterpret_cast<const uint2*>(cb + 8u * v);
    const float2 e0 = __half22float2(vq_e4m3x2(cw.x));
    const float2 e1 = __half22float2(vq_e4m3x2(cw.x >> 16));
    const float2 e2 = __half22float2(vq_e4m3x2(cw.y));
    const float2 e3 = __half22float2(vq_e4m3x2(cw.y >> 16));
    const float c0 = vq_bf16_round(e0.x * gain), c1 = vq_bf16_round(e0.y * gain);
    const float c2 = vq_bf16_round(e1.x * gain), c3 = vq_bf16_round(e1.y * gain);
    const float c4 = vq_bf16_round(e2.x * gain), c5 = vq_bf16_round(e2.y * gain);
    const float c6 = vq_bf16_round(e3.x * gain), c7 = vq_bf16_round(e3.y * gain);
    const float x0 = __uint_as_float(xw.x << 16), x1 = __uint_as_float(xw.x & 0xFFFF0000u);
    const float x2 = __uint_as_float(xw.y << 16), x3 = __uint_as_float(xw.y & 0xFFFF0000u);
    const float x4 = __uint_as_float(xw.z << 16), x5 = __uint_as_float(xw.z & 0xFFFF0000u);
    const float x6 = __uint_as_float(xw.w << 16), x7 = __uint_as_float(xw.w & 0xFFFF0000u);
    // One compensated add per codeword: the eight products are summed in FP32 (two 4-deep chains)
    // first. The local rounding (a few ULP of the codeword's sum) is far inside the Op's criterion,
    // and this removes 28 arithmetic ops per codeword (the Kahan pass was ~40 % of the kernel's
    // lane instructions). Measured (op test, nsys, gate/up + down): T=1 topk=6 204+101 -> 163+85
    // us, T=5 topk=6 845+423 -> 669+347 us. The Op's criterion is unchanged (worst 0.80 of the
    // bound on the T=5 K=8192 plane case, 0.59 before).
    const float s0 = fmaf(c0, x0, fmaf(c1, x1, fmaf(c2, x2, c3 * x3)));
    const float s1 = fmaf(c4, x4, fmaf(c5, x5, fmaf(c6, x6, c7 * x7)));
    vq_kahan_add(acc, comp, s0 + s1);
}

struct VqBlock {
    unsigned int w0, w1, w2, ex;
};

__device__ __forceinline__ VqBlock vq_block_load(const unsigned int* blk, unsigned int nw,
                                                 const unsigned int* bex, unsigned int nwx) {
    const unsigned int lane = threadIdx.x & 31u;
    VqBlock b{0u, 0u, 0u, 0u};
    if (lane < nw) b.w0 = blk[lane];
    if (lane + 32u < nw) b.w1 = blk[lane + 32u];
    if (lane + 64u < nw) b.w2 = blk[lane + 64u];
    if (bex != nullptr && lane < nwx) b.ex = bex[lane];
    return b;
}

__device__ __forceinline__ unsigned int vq_sel3(unsigned int idx, unsigned int a, unsigned int b,
                                                unsigned int c) {
    return idx == 0u ? a : (idx == 1u ? b : c);
}

// One block of nr rounds (256 indices at nr = 8): round k, lane j takes index 32(b + k) + j.
__device__ __forceinline__ void vq_rounds(const VqBlock& cur, int nr, int a, int sh,
                                          const uint4* xblock, const unsigned char* cb,
                                          float gain, bool plane_on, float& acc, float& comp) {

    const unsigned int lane = threadIdx.x & 31u;
#pragma unroll
    for (int k = 0; k < kBlockRounds; ++k) {
        if (k < nr) {
        const unsigned int f = static_cast<unsigned int>(k * kMainBits);
        const unsigned int lo_r =
            ((f & 31u) > 32u - kMainBits) ? ((f + 31u - lane) >> 5) : (f >> 5);
        const unsigned int hi_r =
            (((f + 1u) & 31u) > 32u - kMainBits) ? ((f + 32u - lane) >> 5) : ((f + 1u) >> 5);
        const unsigned int lo = __shfl_sync(0xFFFFFFFFu, vq_sel3(lo_r, cur.w0, cur.w1, cur.w2),
                                            static_cast<int>(f + a));
        const unsigned int hi = __shfl_sync(0xFFFFFFFFu, vq_sel3(hi_r, cur.w0, cur.w1, cur.w2),
                                            static_cast<int>(f + a + 1u));
        unsigned int v = __funnelshift_r(lo, hi, static_cast<unsigned int>(sh)) & 0xFFFu;
        if (plane_on) {
            v |= ((__shfl_sync(0xFFFFFFFFu, cur.ex, k) >> lane) & 1u) << 12;
        }
        // One index holds its 8 BF16 activations in one uint4; the block base is round-aligned
        // (32 indices per round), so the index selects the vector directly.
        const uint4 xw = xblock[k * 32 + static_cast<int>(lane)];
        vq_dot8(v, xw, cb, gain, acc, comp);
        }
    }
}

// One warp dots one row r of m with the BF16 activation xs (uint32 words, two bf16 each). The
// row gain (f16) multiplies each decoded weight before its BF16 rounding.
__device__ __forceinline__ float vq_row_dot(const VqMat& m, int r, const uint4* xv,
                                            const unsigned char* cb) {
    const unsigned int lane = threadIdx.x & 31u;
    const int rounds = m.nidx / 32;
    const int a = static_cast<int>((lane * kMainBits) >> 5);
    const int sh = static_cast<int>((lane * kMainBits) & 31u);
    const unsigned int* row = reinterpret_cast<const unsigned int*>(
        m.main + static_cast<std::int64_t>(r) * m.mrow);
    const unsigned int* rex =
        m.plane_on ? reinterpret_cast<const unsigned int*>(m.plane + static_cast<std::int64_t>(r) * m.prow)
                   : nullptr;
    __half gh;
    std::memcpy(&gh, m.gains + 2 * r, 2);
    const float gain = __half2float(gh);
    float acc = 0.0f, comp = 0.0f;
    for (int b = 0; b < rounds; b += kBlockRounds) {
        const int nr = rounds - b < kBlockRounds ? rounds - b : kBlockRounds;
        const unsigned int nw = static_cast<unsigned int>(nr * kMainBits);
        const VqBlock cur = vq_block_load(row + static_cast<std::int64_t>(b) * kMainBits, nw,
                                          rex != nullptr ? rex + b : nullptr,
                                          static_cast<unsigned int>(nr));
        vq_rounds(cur, nr, a, sh, xv + static_cast<std::int64_t>(b) * 32, cb, gain, m.plane_on, acc,
                  comp);
    }
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, o);
    return acc;
}

__device__ __forceinline__ void vq_stage_codebook(unsigned char* sh, const VqMat& m) {
    const int bytes = m.nc * 8;
    const uint2* src = reinterpret_cast<const uint2*>(m.cb);
    uint2* dst = reinterpret_cast<uint2*>(sh);
    const int n = bytes / 8;
    for (int i = static_cast<int>(threadIdx.x); i < n; i += kThreads) dst[i] = src[i];
}

}  // namespace moe_experts_vq_detail

// gate/up: per (pair, row block): g = gate row, u = up row, act = silu(clamp(g)) * clamp(u) -> h.
template <int kIters>
__global__ __launch_bounds__(moe_experts_vq_detail::kThreads) void moe_experts_vq_gateup_kernel(
    const __nv_bfloat16* __restrict__ xq, const std::int32_t* __restrict__ idx,
    const float* __restrict__ wt, const unsigned char* __restrict__ blob,
    __nv_bfloat16* __restrict__ h, int topk, int pairs, float limit) {
    using namespace moe_experts_vq_detail;
    extern __shared__ __align__(16) unsigned char sh[];
    const int pair = static_cast<int>(blockIdx.x);
    const int t = pair / topk;
    const int e = idx[pair];
    const float we = wt[pair];
    VqMat mg = vq_open(blob, e, 0, kInter, kHidden);
    VqMat mu = vq_open(blob, e, 1, kInter, kHidden);
    const int r0 = static_cast<int>(blockIdx.y) * (kWarps * kIters) +
                   static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31u);
    __nv_bfloat16* hp = h + static_cast<std::int64_t>(pair) * kInter;
    if (!mg.ok || !mu.ok || mg.nc != mu.nc) {
        for (int i = 0; i < kIters; ++i) {
            const int r = r0 + i * kWarps;
            if (r >= kInter) break;
            if (lane == 0) hp[r] = __float2bfloat16_rn(0.0F);
        }
        return;
    }
    const bool staged = mg.nc * 8 <= kCodebookBytes;
    if (staged) {
        vq_stage_codebook(sh, mg);
        __syncthreads();
    }
    const unsigned char* cb = staged ? sh : mg.cb;
    const uint4* xv = reinterpret_cast<const uint4*>(xq + static_cast<std::int64_t>(t) * kHidden);
    for (int i = 0; i < kIters; ++i) {
        const int r = r0 + i * kWarps;
        if (r >= kInter) break;
        const float g = vq_bf16_round(vq_row_dot(mg, r, xv, cb));
        const float u = vq_bf16_round(vq_row_dot(mu, r, xv, cb));
        const float gc = fminf(g, limit);
        const float uc = fminf(fmaxf(u, -limit), limit);
        const float act = (gc / (1.0F + expf(-gc))) * uc;
        if (lane == 0) hp[r] = __float2bfloat16_rn(we * act);
    }
}

// The MX8 act_quant of the weighted activation (blocks of 32 over the 2304 features), in place
// over h: the down linear's input.
__global__ __launch_bounds__(256) void moe_experts_vq_quant_kernel(
    __nv_bfloat16* __restrict__ h, int pairs) {
    constexpr int kBlocks = moe_experts_vq_detail::kInter / 32;
    const int i = static_cast<int>(blockIdx.x * 256u + threadIdx.x);
    if (i >= pairs * kBlocks) return;
    const int pair = i / kBlocks;
    const int b = i - pair * kBlocks;
    __nv_bfloat16* hp = h + static_cast<std::int64_t>(pair) * moe_experts_vq_detail::kInter + b * 32;
    float v[32];
    float amax = 0.0F;
#pragma unroll
    for (int j = 0; j < 32; ++j) {
        v[j] = __bfloat162float(hp[j]);
        amax = fmaxf(amax, fabsf(v[j]));
    }
    amax = fmaxf(amax, 1e-4F);
    const float s = act_quant_pow2_ceil(amax / 448.0F);
#pragma unroll
    for (int j = 0; j < 32; ++j) {
        const float q = act_quant_e4m3_value(__fdiv_rn(v[j], s));
        hp[j] = __float2bfloat16_rn(__fmul_rn(q, s));
    }
}

// down: per (pair, row block): partial[pair][d] = bf16(down row d . h[pair]).
template <int kIters>
__global__ __launch_bounds__(moe_experts_vq_detail::kThreads) void moe_experts_vq_down_kernel(
    const __nv_bfloat16* __restrict__ h, const std::int32_t* __restrict__ idx,
    const unsigned char* __restrict__ blob, float* __restrict__ partial, int topk, int pairs) {
    using namespace moe_experts_vq_detail;
    extern __shared__ __align__(16) unsigned char sh[];
    const int pair = static_cast<int>(blockIdx.x);
    const int e = idx[pair];
    const VqMat md = vq_open(blob, e, 2, kHidden, kInter);
    const int r0 = static_cast<int>(blockIdx.y) * (kWarps * kIters) +
                   static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31u);
    float* pp = partial + static_cast<std::int64_t>(pair) * kHidden;
    if (!md.ok) {
        for (int i = 0; i < kIters; ++i) {
            const int r = r0 + i * kWarps;
            if (r >= kHidden) break;
            if (lane == 0) pp[r] = 0.0F;
        }
        return;
    }
    const bool staged = md.nc * 8 <= kCodebookBytes;
    if (staged) {
        vq_stage_codebook(sh, md);
        __syncthreads();
    }
    const unsigned char* cb = staged ? sh : md.cb;
    const uint4* hv =
        reinterpret_cast<const uint4*>(h + static_cast<std::int64_t>(pair) * kInter);
    for (int i = 0; i < kIters; ++i) {
        const int r = r0 + i * kWarps;
        if (r >= kHidden) break;
        const float y = vq_bf16_round(vq_row_dot(md, r, hv, cb));
        if (lane == 0) pp[r] = y;
    }
}

// out[d, t] = bf16(sum_j partial[t * topk + j][d]) (the router weight is folded into the
// activation before its act_quant, per the Op's formula).
__global__ __launch_bounds__(256) void moe_experts_vq_reduce_kernel(
    const float* __restrict__ partial, __nv_bfloat16* __restrict__ out, int topk, int columns) {
    const int t = static_cast<int>(blockIdx.y);
    const int o = static_cast<int>(blockIdx.x * 256u + threadIdx.x);
    if (t >= columns || o >= moe_experts_vq_detail::kHidden) return;
    float acc = 0.0F;
    for (int j = 0; j < topk; ++j) {
        acc += partial[static_cast<std::int64_t>(t * topk + j) * moe_experts_vq_detail::kHidden + o];
    }
    out[o + static_cast<std::int64_t>(moe_experts_vq_detail::kHidden) * t] =
        __float2bfloat16_rn(acc);
}

}  // namespace infernix::ops
