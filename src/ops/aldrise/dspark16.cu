// The ALDRISE Q4-DSpark-16 drafter's Ops (include/infernix/ops/aldrise_dspark16.h). The kernels
// reproduce the reference arithmetic of the ALDRISE engine (aldrise-qwen4-spark
// src/q4_arch_kernels.cuh, the q4_dspark_* kernels) at their rounding points:
//
//   - the conditioning projections round each BF16 GEMM result once before the add;
//   - the Engram's k_proj accumulation is the reference's right-nested fmaf chain, its gate is the
//     reference's sigmoid, and its INT8 code is __float2int_rn(e * (1/esc)) clamped to [-127, 127];
//   - the Markov score is (base + dp4a(ei8, q8) * scale * esc) * inv_temp over the full 32,768-row
//     sub-vocabulary, and a candidate's log-probability subtracts the full-vocabulary log-sum-exp
//     (not one over the top-k).
//
// The test (tests/ops/test_aldrise_dspark16.cu) qualifies each against an independent FP64 oracle.
#include "infernix/ops/aldrise_dspark16.h"
#include "ops/kernel/sampling_device.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>

namespace infernix::ops::aldrise {
namespace {

// BF16 word <-> float helpers (the reference's rounding points).
__device__ __forceinline__ float bf16_to_float(std::uint16_t word) {
    __nv_bfloat16 value;
    std::memcpy(&value, &word, sizeof(value));
    return __bfloat162float(value);
}

__device__ __forceinline__ std::uint16_t float_to_bf16(float value) {
    __nv_bfloat16 rounded = __float2bfloat16_rn(value);
    std::uint16_t word;
    std::memcpy(&word, &rounded, sizeof(word));
    return word;
}

// The 62-bit Dual-Gated 8-Table WideEngram-56 hashing (bit-exact to the reference).
__device__ __forceinline__ std::uint64_t eng_mix62(std::uint64_t x, std::uint64_t p1, std::uint64_t p2,
                                                    std::uint64_t slot_mask) {
    constexpr std::uint64_t MASK62 = 0x3FFFFFFFFFFFFFFFULL;
    x = (x * p1) & MASK62;
    x = (x ^ (x >> 29)) & MASK62;
    x = (x * p2) & MASK62;
    x = (x ^ (x >> 25)) & MASK62;
    return x & slot_mask;
}

__device__ __forceinline__ std::uint64_t eng_chain62(std::uint64_t prev_key, std::uint64_t tok18,
                                                      std::uint64_t seed, std::uint64_t mul) {
    constexpr std::uint64_t MASK62 = 0x3FFFFFFFFFFFFFFFULL;
    std::uint64_t x = ((prev_key ^ seed) * mul) & MASK62;
    x = (x ^ (x >> 29)) & MASK62;
    return (x ^ tok18) & MASK62;
}

__device__ __forceinline__ float eng_sigmoid(float x) { return 1.0F / (1.0F + expf(-x)); }

__device__ __forceinline__ float eng_warp_sum(float x) {
    for (int o = 16; o > 0; o >>= 1) { x += __shfl_xor_sync(0xffffffffU, x, o); }
    return x;
}

[[nodiscard]] cudaError_t check(cudaError_t error, const char* what) {
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(error));
    }
    return error;
}

// ---------------------------------------------------------------- conditioning

// One CTA per column. Phase 1 projects tap5 with fc and hc4 with fc_hc4 (FP32 accumulation, each
// rounded to BF16 once and added), phase 2 RMSNorms the sum over the hidden width, phase 3 applies
// the context norm weight.
__global__ void __launch_bounds__(256) condition_kernel(const DSpark16ConditionArgs a) {
    const std::int32_t column = blockIdx.x;
    if (column >= a.columns) { return; }
    const std::int32_t H         = a.hidden;
    const std::int32_t tap_width = a.taps * H;
    const std::int32_t hc4_width = 4 * H;
    const std::int32_t tid       = threadIdx.x;
    const std::int32_t slice     = (H + 255) / 256;
    extern __shared__ float s_sum[]; // [H]
    const std::int32_t begin = tid * slice;
    const std::int32_t end   = (begin + slice) < H ? begin + slice : H;
    const std::uint16_t* tap_row    = a.tap5 + static_cast<std::int64_t>(column) * tap_width;
    const std::uint16_t* hc4_row    = a.hc4 + static_cast<std::int64_t>(column) * hc4_width;
    for (std::int32_t i = begin; i < end; ++i) {
        const std::uint16_t* fc_row     = a.fc + static_cast<std::int64_t>(i) * tap_width;
        const std::uint16_t* fc_hc4_row = a.fc_hc4 + static_cast<std::int64_t>(i) * hc4_width;
        float fc_acc = 0.0F;
        for (std::int32_t j = 0; j < tap_width; ++j) {
            fc_acc = fmaf(bf16_to_float(fc_row[j]), bf16_to_float(tap_row[j]), fc_acc);
        }
        float hc4_acc = 0.0F;
        for (std::int32_t j = 0; j < hc4_width; ++j) {
            hc4_acc = fmaf(bf16_to_float(fc_hc4_row[j]), bf16_to_float(hc4_row[j]), hc4_acc);
        }
        s_sum[i] = bf16_to_float(float_to_bf16(fc_acc)) + bf16_to_float(float_to_bf16(hc4_acc));
    }
    __syncthreads();
    float local_sq = 0.0F;
    for (std::int32_t i = tid; i < H; i += 256) { local_sq = fmaf(s_sum[i], s_sum[i], local_sq); }
    local_sq = eng_warp_sum(local_sq);
    __shared__ float s_rms[8];
    if ((tid & 31) == 0) { s_rms[tid >> 5] = local_sq; }
    __syncthreads();
    if (tid == 0) {
        const float total = ((s_rms[0] + s_rms[1]) + (s_rms[2] + s_rms[3])) +
                            ((s_rms[4] + s_rms[5]) + (s_rms[6] + s_rms[7]));
        s_rms[0] = rsqrtf(total * (1.0F / static_cast<float>(H)) + a.eps);
    }
    __syncthreads();
    const float rms = s_rms[0];
    for (std::int32_t i = begin; i < end; ++i) {
        a.out[static_cast<std::int64_t>(column) * H + i] = float_to_bf16(s_sum[i] * rms * bf16_to_float(a.norm[i]));
    }
}

// ---------------------------------------------------------------- Engram

// Grid: one CTA per column, 256 threads = the rank. Shared: s_e34[rank], s_e56[rank], s_k34[gate],
// s_k56[gate], s_sw[10].
__global__ void __launch_bounds__(256) engram_kernel(const DSpark16EngramArgs a) {
    const std::int32_t column = blockIdx.x;
    if (column >= a.columns) { return; }
    // The batch row's global column in the [rank][columns] projection planes.
    const std::int32_t at    = a.column_offset + column * (a.column_stride > 0 ? a.column_stride : 1);
    const std::int32_t r     = threadIdx.x;
    const std::int32_t wid   = r >> 5;
    const std::int32_t lane  = r & 31;
    const std::int32_t rank  = a.rank;

    extern __shared__ float s_mem[];
    float* s_e34 = s_mem;
    float* s_e56 = s_mem + rank;
    float* s_k34 = s_mem + 2 * rank;
    float* s_k56 = s_mem + 2 * rank + a.gate_dim;
    float* s_sw  = s_mem + 2 * rank + 2 * a.gate_dim;

    // One {t5,t4,t3,t2,t1} history row per batch row, rolled by the selector after each slot.
    const std::int32_t* hist = a.history + static_cast<std::int64_t>(column) * 5;
    const std::int32_t t1 = hist[4], t2 = hist[3], t3 = hist[2], t4 = hist[1], t5 = hist[0];

    const std::int32_t t1_cl = t1 < 0 ? 0 : (t1 >= a.vocab ? a.vocab - 1 : t1);
    const float p1 = bf16_to_float(a.sel_pred_cb[static_cast<std::int64_t>(t1_cl) * rank + r]);
    // The projections are one contiguous vector per column (the layout the head's GEMM produces and
    // the reference's per-slot kernels read: hp[j * 256 + r]).
    const float hp = a.hp[static_cast<std::int64_t>(at) * rank + r];
    float e_r      = bf16_to_float(float_to_bf16(p1 * hp));

    const std::uint64_t sm34 = static_cast<std::uint64_t>(a.slots_34 - 1);
    const std::uint64_t sm56 = static_cast<std::uint64_t>(a.slots_56 - 1);
    const std::uint64_t a1   = static_cast<std::uint64_t>(t1) & 0x3FFFFULL;
    const std::uint64_t a2   = static_cast<std::uint64_t>(t2) & 0x3FFFFULL;
    const std::uint64_t a3   = static_cast<std::uint64_t>(t3) & 0x3FFFFULL;
    const std::uint64_t a4   = static_cast<std::uint64_t>(t4) & 0x3FFFFULL;
    const std::uint64_t a5   = static_cast<std::uint64_t>(t5) & 0x3FFFFULL;

    const std::uint64_t key2 = (a2 << 18) | a1;
    const std::uint64_t key3 = (a3 << 36) | key2;
    const std::uint64_t key4 = eng_chain62(key3, a4, 0x243F6A8885A308D3ULL, 0x13198A2E03707345ULL);
    const std::uint64_t key5 = eng_chain62(key4, a5, 0x2B7E151628AED2A7ULL, 0x3C6EF372FE94F82BULL);

    const std::uint64_t h3a = eng_mix62(key2 ^ 0x1A2B3C4D5E6F7081ULL, 0x2545F4914F6CDD1DULL, 0x369DEA0F31A53F85ULL, sm34);
    const std::uint64_t h3b = eng_mix62(key2 ^ 0x2938475610293847ULL, 0x1D8E4E27C47D124FULL, 0x27BB2EE687B0B0FDULL, sm34);
    const std::uint64_t h4a = eng_mix62(key3 ^ 0x3141592653589793ULL, 0x21F0AAAD1B873593ULL, 0x1E35A7BD29A5B7C5ULL, sm34);
    const std::uint64_t h4b = eng_mix62(key3 ^ 0x0F1E2D3C4B5A6978ULL, 0x3243F6A8885A308DULL, 0x13198A2E03707345ULL, sm34);
    const std::uint64_t h5a = eng_mix62(key4 ^ 0x1428571428571429ULL, 0x2A5B7C9D1E3F5071ULL, 0x3719283746556473ULL, sm56);
    const std::uint64_t h5b = eng_mix62(key4 ^ 0x2F1E0D9C8B7A6957ULL, 0x19B8A79685746351ULL, 0x2C3D4E5F60718293ULL, sm56);
    const std::uint64_t h6a = eng_mix62(key5 ^ 0x336699CCFF001123ULL, 0x2718281828459045ULL, 0x1618033988749895ULL, sm56);
    const std::uint64_t h6b = eng_mix62(key5 ^ 0x0D1E2F3A4B5C6D79ULL, 0x3579BDF13579BDF1ULL, 0x1F2E3D4C5B6A7987ULL, sm56);

    const std::uint16_t* const* t = a.engram_tables;
    const float v34 = 0.5F * ((bf16_to_float(t[0][h3a * rank + r]) + bf16_to_float(t[1][h3b * rank + r])) +
                              (bf16_to_float(t[2][h4a * rank + r]) + bf16_to_float(t[3][h4b * rank + r])));
    const float v56 = 0.5F * ((bf16_to_float(t[4][h5a * rank + r]) + bf16_to_float(t[5][h5b * rank + r])) +
                              (bf16_to_float(t[6][h6a * rank + r]) + bf16_to_float(t[7][h6b * rank + r])));
    s_e34[r] = v34;
    s_e56[r] = v56;
    __syncthreads();

    // k_proj: the reference's right-nested fmaf chain over pairs of the Engram vector.
    if (r < a.gate_dim) {
        const std::uint16_t* kr = a.k_proj + static_cast<std::int64_t>(r) * rank;
        float sum = 0.0F;
        for (std::int32_t c = 0; c < rank; c += 2) {
            const __nv_bfloat162 packed = *reinterpret_cast<const __nv_bfloat162*>(kr + c);
            const float2 kf             = __bfloat1622float2(packed);
            sum = fmaf(kf.x, s_e34[c], fmaf(kf.y, s_e34[c + 1], sum));
        }
        s_k34[r] = sum;
    } else if (r < 2 * a.gate_dim) {
        const std::int32_t g    = r - a.gate_dim;
        const std::uint16_t* kr = a.k_proj_56 + static_cast<std::int64_t>(g) * rank;
        float sum = 0.0F;
        for (std::int32_t c = 0; c < rank; c += 2) {
            const __nv_bfloat162 packed = *reinterpret_cast<const __nv_bfloat162*>(kr + c);
            const float2 kf             = __bfloat1622float2(packed);
            sum = fmaf(kf.x, s_e56[c], fmaf(kf.y, s_e56[c + 1], sum));
        }
        s_k56[g] = sum;
    }
    __syncthreads();

    if (wid == 0) {
        const float q0 = a.q34[static_cast<std::int64_t>(at) * a.gate_dim + lane];
        const float q1 = a.q34[static_cast<std::int64_t>(at) * a.gate_dim + lane + 32];
        const float k0 = s_k34[lane], k1 = s_k34[lane + 32];
        const float qsq = eng_warp_sum(q0 * q0 + q1 * q1);
        const float ksq = eng_warp_sum(k0 * k0 + k1 * k1);
        const float qr  = rsqrtf(qsq * (1.0F / 64.0F) + 1e-6F);
        const float kr  = rsqrtf(ksq * (1.0F / 64.0F) + 1e-6F);
        const float dot = eng_warp_sum((q0 * qr) * (k0 * kr) + (q1 * qr) * (k1 * kr));
        if (lane == 0) { s_sw[8] = eng_sigmoid((dot * (1.0F / 64.0F)) * a.gate_scale + a.gate_bias); }
    } else if (wid == 1) {
        const float q0 = a.q56[static_cast<std::int64_t>(at) * a.gate_dim + lane];
        const float q1 = a.q56[static_cast<std::int64_t>(at) * a.gate_dim + lane + 32];
        const float k0 = s_k56[lane], k1 = s_k56[lane + 32];
        const float qsq = eng_warp_sum(q0 * q0 + q1 * q1);
        const float ksq = eng_warp_sum(k0 * k0 + k1 * k1);
        const float qr  = rsqrtf(qsq * (1.0F / 64.0F) + 1e-6F);
        const float kr  = rsqrtf(ksq * (1.0F / 64.0F) + 1e-6F);
        const float dot = eng_warp_sum((q0 * qr) * (k0 * kr) + (q1 * qr) * (k1 * kr));
        if (lane == 0) { s_sw[9] = eng_sigmoid((dot * (1.0F / 64.0F)) * a.gate_scale_56 + a.gate_bias_56); }
    }
    __syncthreads();
    const float eng_r = bf16_to_float(float_to_bf16(s_sw[8] * v34 + s_sw[9] * v56));
    e_r               = bf16_to_float(float_to_bf16(e_r + eng_r));

    float am = fabsf(e_r);
    for (std::int32_t o = 16; o > 0; o >>= 1) { am = fmaxf(am, __shfl_xor_sync(0xffffffffU, am, o)); }
    if (lane == 0) { s_sw[wid] = am; }
    __syncthreads();
    if (wid == 0) {
        float mx = (lane < 8) ? s_sw[lane] : 0.0F;
        for (std::int32_t o = 4; o > 0; o >>= 1) { mx = fmaxf(mx, __shfl_xor_sync(0xffffffffU, mx, o)); }
        if (lane == 0) { s_sw[0] = fmaxf(mx * (1.0F / 127.0F), 1e-8F); }
    }
    __syncthreads();
    const float esc = s_sw[0];
    if (r == 0) { a.esc[at] = esc; }
    const std::int32_t rounded = __float2int_rn(e_r * (1.0F / esc));
    a.ei8[static_cast<std::int64_t>(at) * rank + r] =
        static_cast<std::int8_t>(rounded < -127 ? -127 : (rounded > 127 ? 127 : rounded));
}

// ---------------------------------------------------------------- Markov DP4A + top-k

// Two entries per float/id: the comparison is (value, then the larger id), the reference's
// pack_max_val_id order.
__device__ __forceinline__ bool better(float va, std::int32_t ia, float vb, std::int32_t ib) {
    return va > vb || (va == vb && ia > ib);
}

// Order-preserving float + uint32 id pack: higher float wins, larger id breaks ties (-0.0 == +0.0).
__device__ __forceinline__ std::uint64_t pack_max_val_id(float v, std::uint32_t id) {
    const std::uint32_t bits = (v == 0.0F) ? 0U : __float_as_uint(v);
    const std::uint32_t ord  = (bits & 0x80000000U) ? ~bits : (bits | 0x80000000U);
    return (static_cast<std::uint64_t>(ord) << 32) | static_cast<std::uint64_t>(id);
}

// Stage 1 of 2: Grid (n_blocks, columns), Block 256 (8 warps x 32 rows = 256 rows/CTA).
// Each CTA scores one 256-row sub-vocabulary block in parallel across all SMs, computes the
// block's exact max, sum(exp(score - max)), and sorted top-8 in registers.
__global__ void __launch_bounds__(256, 3)
markov_score_stage1_kernel(const DSpark16MarkovArgs a, std::int32_t n_blocks,
                           std::int32_t* __restrict__ blk_ids, float* __restrict__ blk_vals,
                           float* __restrict__ blk_max, float* __restrict__ blk_sum) {
    const std::int32_t blk    = blockIdx.x;
    const std::int32_t column = blockIdx.y;
    if (blk >= n_blocks || column >= a.columns) { return; }
    const std::int32_t at   = a.column_offset + column * (a.column_stride > 0 ? a.column_stride : 1);
    const std::int32_t tid  = threadIdx.x;
    const std::int32_t wid  = tid >> 5;
    const std::int32_t lane = tid & 31;

    constexpr std::int32_t kBlock = 256, kTopBlock = kDSpark16Candidates;
    const std::int32_t v_blk0 = blk * kBlock;
    const std::int32_t v_blk1 = min(a.draft_vocab, v_blk0 + kBlock);
    const std::int32_t n_loc  = max(0, v_blk1 - v_blk0);

    const float esc = a.esc[at];
    float inv_temp  = a.inv_temp;
    if (a.configs != nullptr) {
        const float t_req = a.configs[column].temperature;
        const bool couple = a.configs[column].gumbel_max;
        const float t_eff = (!couple && a.draft_temp_cap > 0.0F && t_req > a.draft_temp_cap) ? a.draft_temp_cap : t_req;
        inv_temp          = t_eff > 0.0F ? 1.0F / t_eff : 1.0F;
    }
    const std::uint16_t* base_row = a.base + static_cast<std::int64_t>(at) * a.draft_vocab;

    __shared__ float s_lg[kBlock];
    if (v_blk0 < a.markov_vocab) {
        const uint2 e2 = reinterpret_cast<const uint2*>(a.ei8 + static_cast<std::int64_t>(at) * a.rank)[lane];
        const std::int32_t e0 = static_cast<std::int32_t>(e2.x);
        const std::int32_t e1 = static_cast<std::int32_t>(e2.y);

        const std::int32_t v0 = v_blk0 + wid * 32;
        const std::int32_t v1 = min(min(v_blk1, a.markov_vocab), v0 + 32);
        const uint2* q8_u2    = reinterpret_cast<const uint2*>(a.markov_q8);
#pragma unroll 4
        for (std::int32_t v = v0; v < v1; ++v) {
            const uint2 w2 = q8_u2[static_cast<std::int64_t>(v) * (a.rank >> 3) + lane];
            int isum       = __dp4a(static_cast<int>(w2.x), e0, 0);
            isum           = __dp4a(static_cast<int>(w2.y), e1, isum);
#pragma unroll
            for (std::int32_t o = 16; o > 0; o >>= 1) { isum += __shfl_xor_sync(0xffffffffU, isum, o); }
            if (lane == 0) {
                const float raw = bf16_to_float(base_row[v]) + static_cast<float>(isum) * a.markov_sc[v] * esc;
                s_lg[v - v_blk0] = raw * inv_temp;
            }
        }
        if (v_blk0 + tid >= a.markov_vocab && tid < n_loc) {
            s_lg[tid] = (bf16_to_float(base_row[v_blk0 + tid]) + a.ext_bias) * inv_temp;
        }
        if (tid >= n_loc) { s_lg[tid] = -1e30F; }
    } else {
        s_lg[tid] = (tid < n_loc) ? ((bf16_to_float(base_row[v_blk0 + tid]) + a.ext_bias) * inv_temp) : -1e30F;
    }
    __syncthreads();

    float my_v = s_lg[tid];
    float lmax = my_v;
#pragma unroll
    for (std::int32_t o = 16; o > 0; o >>= 1) { lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffU, lmax, o)); }
    __shared__ float sw[8];
    if (lane == 0) { sw[wid] = lmax; }
    __syncthreads();
    if (wid == 0) {
        float mx = (lane < 8) ? sw[lane] : -1e30F;
#pragma unroll
        for (std::int32_t o = 4; o > 0; o >>= 1) { mx = fmaxf(mx, __shfl_xor_sync(0xffffffffU, mx, o)); }
        if (lane == 0) { sw[0] = mx; }
    }
    __syncthreads();
    const float cmax = sw[0];

    float lsum = (tid < n_loc) ? __expf(my_v - cmax) : 0.0F;
    lsum       = eng_warp_sum(lsum);
    if (lane == 0) { sw[wid] = lsum; }
    __syncthreads();
    const std::int64_t col_blk = static_cast<std::int64_t>(column) * n_blocks + blk;
    if (wid == 0) {
        float s = (lane < 8) ? sw[lane] : 0.0F;
#pragma unroll
        for (std::int32_t o = 4; o > 0; o >>= 1) { s += __shfl_xor_sync(0xffffffffU, s, o); }
        if (lane == 0) {
            blk_max[col_blk] = cmax;
            blk_sum[col_blk] = s;
        }
    }

    // Exact sorted block top-k in registers.
    __shared__ std::uint64_t sw_pk[8];
    const std::int64_t out_base = col_blk * kTopBlock;
#pragma unroll
    for (std::int32_t k = 0; k < kTopBlock; ++k) {
        std::uint64_t pk = pack_max_val_id(my_v, static_cast<std::uint32_t>(tid));
#pragma unroll
        for (std::int32_t o = 16; o > 0; o >>= 1) {
            const std::uint64_t o2 = __shfl_xor_sync(0xffffffffU, pk, o);
            if (o2 > pk) { pk = o2; }
        }
        if (lane == 0) { sw_pk[wid] = pk; }
        __syncthreads();
        std::uint64_t best = sw_pk[0];
#pragma unroll
        for (std::int32_t w = 1; w < 8; ++w) {
            if (sw_pk[w] > best) { best = sw_pk[w]; }
        }
        const std::int32_t best_loc = static_cast<std::int32_t>(best & 0xFFFFFFFFULL);
        if (tid == best_loc) {
            blk_ids[out_base + k]  = (best_loc < n_loc && my_v > -1e29F) ? (v_blk0 + best_loc) : -1;
            blk_vals[out_base + k] = my_v;
            my_v                   = -1e30F;
        }
        __syncthreads();
    }
}

// Stage 2 of 2: Grid (columns), Block ((n_blocks + 31) & ~31, up to 512).
// Parallel full-vocabulary log-sum-exp + O(1)-per-thread sorted-head global top-16 merge.
__global__ void markov_reduce_stage2_kernel(const DSpark16MarkovArgs a, std::int32_t n_blocks,
                                            const std::int32_t* __restrict__ blk_ids,
                                            const float* __restrict__ blk_vals,
                                            const float* __restrict__ blk_max,
                                            const float* __restrict__ blk_sum) {
    const std::int32_t column = blockIdx.x;
    if (column >= a.columns) { return; }
    constexpr std::int32_t kTopBlock = kDSpark16Candidates;
    const std::int32_t at      = a.column_offset + column * (a.column_stride > 0 ? a.column_stride : 1);
    const std::int32_t pitch   = a.pitch > 0 ? a.pitch : a.columns;
    const std::int32_t tid     = threadIdx.x;
    const std::int32_t wid     = tid >> 5;
    const std::int32_t lane    = tid & 31;
    const std::int32_t n_warps = (n_blocks + 31) >> 5;

    const std::int64_t col_blk0 = static_cast<std::int64_t>(column) * n_blocks;
    const float bmax            = (tid < n_blocks) ? blk_max[col_blk0 + tid] : -1e30F;
    const float bsum            = (tid < n_blocks) ? blk_sum[col_blk0 + tid] : 0.0F;

    float gmax = bmax;
#pragma unroll
    for (std::int32_t o = 16; o > 0; o >>= 1) { gmax = fmaxf(gmax, __shfl_xor_sync(0xffffffffU, gmax, o)); }
    __shared__ float sw[16];
    if (lane == 0) { sw[wid] = gmax; }
    __syncthreads();
    if (wid == 0) {
        float mx = (lane < n_warps) ? sw[lane] : -1e30F;
#pragma unroll
        for (std::int32_t o = 8; o > 0; o >>= 1) { mx = fmaxf(mx, __shfl_xor_sync(0xffffffffU, mx, o)); }
        if (lane == 0) { sw[0] = mx; }
    }
    __syncthreads();
    const float global_max = sw[0];

    float gsum = (tid < n_blocks) ? (bsum * __expf(bmax - global_max)) : 0.0F;
    gsum       = eng_warp_sum(gsum);
    if (lane == 0) { sw[wid] = gsum; }
    __syncthreads();
    if (wid == 0) {
        float s = (lane < n_warps) ? sw[lane] : 0.0F;
#pragma unroll
        for (std::int32_t o = 8; o > 0; o >>= 1) { s += __shfl_xor_sync(0xffffffffU, s, o); }
        if (lane == 0) { sw[0] = global_max + logf(fmaxf(s, 1e-30F)); }
    }
    __syncthreads();
    const float log_z = sw[0];

    __shared__ std::uint64_t sw_pk[16];
    __shared__ std::int32_t s_top_idx[kDSpark16Candidates];
    __shared__ float s_top_lp[kDSpark16Candidates];
    if (tid < kDSpark16Candidates) {
        s_top_idx[tid] = -1;
        s_top_lp[tid]  = -1e30F;
    }
    __syncthreads();
    const std::int64_t col_ent0 = col_blk0 * kTopBlock;
    std::int32_t ptr            = 0;
    float head_v                = (tid < n_blocks) ? blk_vals[col_ent0 + tid * kTopBlock] : -1e30F;

    for (std::int32_t k = 0; k < kDSpark16Candidates; ++k) {
        std::uint64_t pk = pack_max_val_id(head_v, static_cast<std::uint32_t>(tid));
#pragma unroll
        for (std::int32_t o = 16; o > 0; o >>= 1) {
            const std::uint64_t o2 = __shfl_xor_sync(0xffffffffU, pk, o);
            if (o2 > pk) { pk = o2; }
        }
        if (lane == 0) { sw_pk[wid] = pk; }
        __syncthreads();
        std::uint64_t best = sw_pk[0];
        for (std::int32_t w = 1; w < n_warps; ++w) {
            if (sw_pk[w] > best) { best = sw_pk[w]; }
        }
        const std::int32_t win_blk = static_cast<std::int32_t>(best & 0xFFFFFFFFULL);
        if (tid == win_blk && tid < n_blocks && ptr < kTopBlock) {
            s_top_idx[k] = tid * kTopBlock + ptr;
            s_top_lp[k]  = head_v - log_z;
            ++ptr;
            head_v = (ptr < kTopBlock) ? blk_vals[col_ent0 + tid * kTopBlock + ptr] : -1e30F;
        }
        __syncthreads();
    }
    if (tid < kDSpark16Candidates) {
        const std::int32_t idx = s_top_idx[tid];
        const std::int32_t v   = idx >= 0 ? blk_ids[col_ent0 + idx] : -1;
        const std::int64_t dst = static_cast<std::int64_t>(tid) * pitch + at;
        a.cand_ids[dst]        = v;
        a.cand_lprobs[dst]     = v < 0 ? -1e30F : s_top_lp[tid];
    }
}

// ---------------------------------------------------------------- selector

// One warp per column. Reads the top-k sub-vocabulary candidates, remaps them to target ids, picks
// the draft (greedy argmax when configs is null or temperature <= 0, else sampled from the top-k
// softmax proposal law), writes the candidate-fastest [C, pitch] candidates and proposal_q planes
// and top-1 confidence, and rolls the Engram history with the chosen token.
__global__ void __launch_bounds__(32) select_kernel(const DSpark16SelectArgs a) {
    const std::int32_t column = blockIdx.x;
    if (column >= a.columns) { return; }
    // The batch row's input global column in cand_ids/cand_lprobs and output global column in
    // candidates/drafts/proposal_q/confidence (may differ when a pass scores a slice of slots).
    const std::int32_t in_stride  = a.column_stride > 0 ? a.column_stride : 1;
    const std::int32_t in_global  = a.column_offset + column * in_stride;
    const std::int32_t out_stride = a.out_column_stride > 0 ? a.out_column_stride : in_stride;
    const std::int32_t out_offset = a.out_column_offset >= 0 ? a.out_column_offset : a.column_offset;
    const std::int32_t out_global = out_offset + column * out_stride;
    const std::int32_t lane  = threadIdx.x;
    const std::int32_t pitch = a.pitch > 0 ? a.pitch : a.columns;

    __shared__ float s_lp[kDSpark16Candidates];
    __shared__ float s_q[kDSpark16Candidates];
    __shared__ std::int32_t s_id[kDSpark16Candidates];
    __shared__ std::int32_t s_chosen;

    if (lane < kDSpark16Candidates) {
        const std::int64_t in_at  = static_cast<std::int64_t>(lane) * pitch + in_global;
        const std::int64_t out_at = static_cast<std::int64_t>(out_global) * kDSpark16Candidates + lane;
        s_lp[lane]                = a.cand_lprobs[in_at];
        const std::int32_t sub    = a.cand_ids[in_at];
        const std::int32_t full   = (a.sub_ids != nullptr && sub >= 0) ? a.sub_ids[sub] : sub;
        s_id[lane]                = full;
        if (a.candidates != nullptr) { a.candidates[out_at] = full; }
    }
    __syncwarp();
    if (lane == 0) {
        float best = s_lp[0];
        std::int32_t which = 0;
        for (std::int32_t k = 1; k < kDSpark16Candidates; ++k) {
            if (better(s_lp[k], -k, best, -which)) { best = s_lp[k]; which = k; }
        }
        const bool has_cfg   = a.configs != nullptr;
        const bool is_greedy = has_cfg && !(a.configs[column].temperature > 0.0F);
        std::int32_t chosen  = which;
        if (is_greedy) {
            for (std::int32_t k = 0; k < kDSpark16Candidates; ++k) { s_q[k] = (k == which) ? 1.0F : 0.0F; }
        } else {
            float sum = 0.0F;
            for (std::int32_t k = 0; k < kDSpark16Candidates; ++k) {
                const float w = __expf(s_lp[k] - best);
                s_q[k]        = w;
                sum += w;
            }
            const float inv = sum > 0.0F ? 1.0F / sum : 1.0F / static_cast<float>(kDSpark16Candidates);
            for (std::int32_t k = 0; k < kDSpark16Candidates; ++k) { s_q[k] *= inv; }
            if (has_cfg) {
                const std::int32_t pos =
                    (a.frontiers != nullptr ? a.frontiers[column] : 0) + a.slot;
                const float u = sampling_uniform(a.configs[column].seed, pos, kSamplePurposeDFlash2Proposal,
                                                 static_cast<unsigned int>(a.slot));
                float cumulative = 0.0F;
                chosen           = kDSpark16Candidates - 1;
                for (std::int32_t k = 0; k < kDSpark16Candidates; ++k) {
                    cumulative += s_q[k];
                    if (u < cumulative) {
                        chosen = k;
                        break;
                    }
                }
            }
        }
        s_chosen = chosen;
        if (a.drafts != nullptr) { a.drafts[out_global] = s_id[chosen]; }
        if (a.confidence != nullptr) {
            a.confidence[out_global] = fminf(1.0F, fmaxf(1e-4F, __expf(s_lp[chosen])));
        }
    }
    __syncwarp();
    if (lane < kDSpark16Candidates && a.proposal_q != nullptr) {
        a.proposal_q[static_cast<std::int64_t>(out_global) * kDSpark16Candidates + lane] = s_q[lane];
    }
    if (lane == 0 && a.history != nullptr) {
        // History is one row per batch row (columns == B in the per-slot loop).
        // The column parameter IS the batch row index, so history[column * 5 + r].
        std::int32_t* h = a.history + static_cast<std::int64_t>(column) * 5;
        h[0] = h[1];
        h[1] = h[2];
        h[2] = h[3];
        h[3] = h[4];
        h[4] = s_id[s_chosen];
    }
}

} // namespace

void dspark16_condition(const DSpark16ConditionArgs& args, cudaStream_t stream) {
    if (args.tap5 == nullptr || args.hc4 == nullptr || args.fc == nullptr || args.fc_hc4 == nullptr ||
        args.norm == nullptr || args.out == nullptr || args.columns <= 0 || args.taps <= 0 || args.hidden <= 0) {
        throw std::invalid_argument("aldrise dspark16_condition: missing inputs");
    }
    const std::size_t shared = static_cast<std::size_t>(args.hidden) * sizeof(float);
    condition_kernel<<<args.columns, 256, shared, stream>>>(args);
    (void) check(cudaGetLastError(), "aldrise dspark16_condition launch");
}

void dspark16_engram(const DSpark16EngramArgs& args, cudaStream_t stream) {
    if (args.hp == nullptr || args.q34 == nullptr || args.q56 == nullptr || args.sel_pred_cb == nullptr ||
        args.history == nullptr || args.k_proj == nullptr || args.k_proj_56 == nullptr ||
        args.ei8 == nullptr || args.esc == nullptr || args.columns <= 0 || args.rank != kDSpark16Rank ||
        args.gate_dim <= 0 || args.slots_34 <= 0 || args.slots_56 <= 0) {
        throw std::invalid_argument("aldrise dspark16_engram: missing or invalid inputs");
    }
    for (std::int32_t t = 0; t < 8; ++t) {
        if (args.engram_tables[t] == nullptr) {
            throw std::invalid_argument("aldrise dspark16_engram: missing engram table");
        }
    }
    const std::size_t shared =
        (2 * static_cast<std::size_t>(args.rank) + 2 * static_cast<std::size_t>(args.gate_dim) + 10) * sizeof(float);
    engram_kernel<<<args.columns, 256, shared, stream>>>(args);
    (void) check(cudaGetLastError(), "aldrise dspark16_engram launch");
}

std::size_t dspark16_markov_scratch_bytes(std::int32_t columns, std::int32_t draft_vocab) {
    if (columns <= 0 || draft_vocab <= 0) { return 0; }
    constexpr std::size_t kTopBlock = static_cast<std::size_t>(kDSpark16Candidates);
    const std::size_t n_blocks      = static_cast<std::size_t>((draft_vocab + 255) / 256);
    const std::size_t total         = static_cast<std::size_t>(columns) * n_blocks;
    auto align256 = [](std::size_t n) { return (n + 255U) & ~std::size_t{255}; };
    return align256(total * kTopBlock * sizeof(std::int32_t)) +
           align256(total * kTopBlock * sizeof(float)) +
           align256(total * sizeof(float)) + align256(total * sizeof(float));
}

void dspark16_markov_score_topk(const DSpark16MarkovArgs& args, cudaStream_t stream) {
    if (args.base == nullptr || args.markov_q8 == nullptr || args.markov_sc == nullptr ||
        args.ei8 == nullptr || args.esc == nullptr || args.cand_ids == nullptr ||
        args.cand_lprobs == nullptr || args.scratch == nullptr || args.columns <= 0 || args.draft_vocab <= 0 ||
        args.markov_vocab < 0 || args.markov_vocab > args.draft_vocab || args.rank != kDSpark16Rank ||
        !(args.draft_temp_cap >= 0.0F) || !std::isfinite(args.draft_temp_cap)) {
        throw std::invalid_argument("aldrise dspark16_markov_score_topk: missing or invalid inputs");
    }
    constexpr std::size_t kTopBlock = static_cast<std::size_t>(kDSpark16Candidates);
    const std::int32_t n_blocks = (args.draft_vocab + 255) / 256;
    if (n_blocks > 512) { throw std::invalid_argument("aldrise dspark16_markov_score_topk: draft_vocab too large"); }
    auto align256 = [](std::size_t n) { return (n + 255U) & ~std::size_t{255}; };
    const std::size_t total = static_cast<std::size_t>(args.columns) * static_cast<std::size_t>(n_blocks);
    auto* base              = static_cast<std::byte*>(args.scratch);
    auto* blk_ids           = reinterpret_cast<std::int32_t*>(base);
    base += align256(total * kTopBlock * sizeof(std::int32_t));
    auto* blk_vals = reinterpret_cast<float*>(base);
    base += align256(total * kTopBlock * sizeof(float));
    auto* blk_max = reinterpret_cast<float*>(base);
    base += align256(total * sizeof(float));
    auto* blk_sum = reinterpret_cast<float*>(base);

    const dim3 grid1(static_cast<unsigned int>(n_blocks), static_cast<unsigned int>(args.columns));
    markov_score_stage1_kernel<<<grid1, 256, 0, stream>>>(args, n_blocks, blk_ids, blk_vals, blk_max, blk_sum);
    (void) check(cudaGetLastError(), "aldrise dspark16_markov_score_topk stage1 launch");

    const std::int32_t red_threads = ((n_blocks + 31) / 32) * 32;
    markov_reduce_stage2_kernel<<<args.columns, red_threads, 0, stream>>>(
        args, n_blocks, blk_ids, blk_vals, blk_max, blk_sum);
    (void) check(cudaGetLastError(), "aldrise dspark16_markov_score_topk stage2 launch");
}

void dspark16_select(const DSpark16SelectArgs& args, cudaStream_t stream) {
    if (args.cand_lprobs == nullptr || args.cand_ids == nullptr || args.columns <= 0) {
        throw std::invalid_argument("aldrise dspark16_select: missing inputs");
    }
    select_kernel<<<args.columns, 32, 0, stream>>>(args);
    (void) check(cudaGetLastError(), "aldrise dspark16_select launch");
}

// Pass-2 block ids (the reference's q4_dspark_prep_pass2_k): unmask the first `unmasked` draft
// tokens of each row into block columns 1..unmasked; the anchor column and the mask tail are
// untouched (prepare_masked_block already wrote them).
__global__ void prep_pass2_kernel(std::int32_t* ids, const std::int32_t* drafts, std::int32_t width,
                                  std::int32_t drafts_pitch, std::int32_t unmasked) {
    const std::int32_t idx = threadIdx.x;
    const std::int32_t row = idx / unmasked;
    const std::int32_t col = idx % unmasked;
    ids[static_cast<std::int64_t>(row) * width + 1 + col] =
        drafts[static_cast<std::int64_t>(row) * drafts_pitch + col];
}

void dspark16_prep_pass2(std::int32_t* ids, const std::int32_t* drafts, std::int32_t width,
                         std::int32_t batch, std::int32_t drafts_pitch, std::int32_t unmasked,
                         cudaStream_t stream) {
    if (ids == nullptr || drafts == nullptr || width < 2 || batch <= 0 || drafts_pitch <= 0 ||
        unmasked <= 0 || unmasked >= width) {
        throw std::invalid_argument("aldrise dspark16_prep_pass2: missing or invalid inputs");
    }
    prep_pass2_kernel<<<1, batch * unmasked, 0, stream>>>(ids, drafts, width, drafts_pitch, unmasked);
    (void) check(cudaGetLastError(), "aldrise dspark16_prep_pass2 launch");
}

__global__ void clamp_valid_kernel(const std::int32_t* valid_in, std::int32_t* valid_out,
                                   std::int32_t batch, std::int32_t max_valid) {
    const std::int32_t b = threadIdx.x;
    if (b < batch) {
        const std::int32_t v = valid_in[b];
        valid_out[b]         = v < 0 ? 0 : (v > max_valid ? max_valid : v);
    }
}

void dspark16_clamp_valid(const std::int32_t* valid_in, std::int32_t* valid_out, std::int32_t batch,
                          std::int32_t max_valid, cudaStream_t stream) {
    if (valid_in == nullptr || valid_out == nullptr || batch <= 0 || max_valid < 0) {
        throw std::invalid_argument("aldrise dspark16_clamp_valid: missing or invalid inputs");
    }
    clamp_valid_kernel<<<1, batch, 0, stream>>>(valid_in, valid_out, batch, max_valid);
    (void) check(cudaGetLastError(), "aldrise dspark16_clamp_valid launch");
}

} // namespace infernix::ops::aldrise
