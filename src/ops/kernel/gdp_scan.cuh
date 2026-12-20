#pragma once

// infernix::ops - Native V=64, K=128 Gated DeltaProduct (GDP) kernels.

#include <cuda_bf16.h>

#include <cstdint>

namespace infernix::ops {

namespace gdp_scan_detail {

constexpr int kKeyDim    = 128;
constexpr int kScanWarps = 8;
constexpr float kL2Eps   = 1.0e-6F;

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFU, v, offset);
    }
    return v;
}

__device__ __forceinline__ float softplusf(float x) {
    return x > 20.0F ? x : log1pf(expf(x));
}

} // namespace gdp_scan_detail

// One block per token (256 threads = 8 warps):
//   - Warps cooperatively L2-normalize all q ([heads]) and k ([heads * H]) 128-wide vectors
//     from BF16 -> FP32.
//   - Threads compute decay = exp(max(lb, -exp(a_log) * softplus(a + dt_bias))) and beta = sigmoid(b).
__global__ void __launch_bounds__(256)
    gdp_prepare_native_kernel(const __nv_bfloat16* __restrict__ qc,
                              const __nv_bfloat16* __restrict__ kc,
                              const __nv_bfloat16* __restrict__ a,
                              const __nv_bfloat16* __restrict__ beta_logits,
                              const __nv_bfloat16* __restrict__ a_log,
                              const __nv_bfloat16* __restrict__ dt_bias,
                              float* __restrict__ q_norm, float* __restrict__ k_norm,
                              float* __restrict__ decay, float* __restrict__ beta,
                              std::int32_t heads, std::int32_t h_steps, float lower_bound,
                              bool has_lower_bound) {
    const std::int32_t t    = static_cast<std::int32_t>(blockIdx.x);
    const std::int32_t tid  = static_cast<std::int32_t>(threadIdx.x);
    const std::int32_t lane = tid & 31;
    const std::int32_t warp = tid >> 5;
    const std::int32_t n_qk = heads * (1 + h_steps);

    for (std::int32_t vec = warp; vec < n_qk; vec += 8) {
        const bool is_q = vec < heads;
        const std::int32_t local_v = is_q ? vec : (vec - heads);
        const std::int64_t q_base =
            (static_cast<std::int64_t>(t) * heads + local_v) * gdp_scan_detail::kKeyDim;
        const std::int64_t k_base =
            (static_cast<std::int64_t>(t) * heads * h_steps + local_v) * gdp_scan_detail::kKeyDim;
        const __nv_bfloat16* src = is_q ? (qc + q_base) : (kc + k_base);
        float* dst               = is_q ? (q_norm + q_base) : (k_norm + k_base);

        const uint2 raw = *reinterpret_cast<const uint2*>(src + lane * 4);
        const __nv_bfloat162* pairs = reinterpret_cast<const __nv_bfloat162*>(&raw);
        const float2 p0 = __bfloat1622float2(pairs[0]);
        const float2 p1 = __bfloat1622float2(pairs[1]);
        const float ss  = gdp_scan_detail::warp_sum(p0.x * p0.x + p0.y * p0.y + p1.x * p1.x + p1.y * p1.y);
        const float inv = rsqrtf(ss + gdp_scan_detail::kL2Eps);
        *reinterpret_cast<float4*>(dst + lane * 4) =
            make_float4(p0.x * inv, p0.y * inv, p1.x * inv, p1.y * inv);
    }

    for (std::int32_t i = tid; i < heads; i += 256) {
        const float x  = __bfloat162float(a[static_cast<std::int64_t>(t) * heads + i]) +
                         __bfloat162float(dt_bias[i]);
        const float sp = gdp_scan_detail::softplusf(x);
        float g        = -expf(__bfloat162float(a_log[i])) * sp;
        if (has_lower_bound && g < lower_bound) { g = lower_bound; }
        decay[static_cast<std::int64_t>(t) * heads + i] = expf(g);
    }
    const std::int32_t n_beta = heads * h_steps;
    for (std::int32_t i = tid; i < n_beta; i += 256) {
        const float x = __bfloat162float(beta_logits[static_cast<std::int64_t>(t) * n_beta + i]);
        beta[static_cast<std::int64_t>(t) * n_beta + i] = 1.0F / (1.0F + expf(-x));
    }
}

// One warp owns one (head, v_row) row of the FP32 state S[K=128, V, heads] (4 floats per lane).
// Executes all `tokens` steps with `kH` Householder reflections directly in registers.
template <int kH>
__device__ __forceinline__ void gdp_scan_warp(const float* __restrict__ q_norm,
                                              const float* __restrict__ k_norm,
                                              const __nv_bfloat16* __restrict__ v,
                                              const float* __restrict__ decay,
                                              const float* __restrict__ beta,
                                              const float* __restrict__ ssm_in,
                                              float* __restrict__ ssm_out,
                                              __nv_bfloat16* __restrict__ out,
                                              std::int32_t heads, std::int32_t v_dim,
                                              std::int32_t tokens, float q_scale) {
    const std::int32_t warp = static_cast<std::int32_t>(threadIdx.x >> 5);
    const std::int32_t lane = static_cast<std::int32_t>(threadIdx.x & 31);
    const std::int32_t row  = static_cast<std::int32_t>(blockIdx.x) * gdp_scan_detail::kScanWarps + warp;
    if (row >= heads * v_dim) return;
    const std::int32_t h     = row / v_dim;
    const std::int32_t v_row = row % v_dim;

    const std::int64_t s_off = static_cast<std::int64_t>(row) * gdp_scan_detail::kKeyDim + lane * 4;
    const float4 sv = *reinterpret_cast<const float4*>(ssm_in + s_off);
    float s0 = sv.x, s1 = sv.y, s2 = sv.z, s3 = sv.w;

    const std::int64_t kh_stride = static_cast<std::int64_t>(heads) * kH;
    for (std::int32_t t = 0; t < tokens; ++t) {
        const float d = decay[static_cast<std::int64_t>(t) * heads + h];
        s0 *= d;
        s1 *= d;
        s2 *= d;
        s3 *= d;

#pragma unroll
        for (int j = 0; j < kH; ++j) {
            const std::int64_t hv = static_cast<std::int64_t>(t) * kh_stride + h * kH + j;
            const float4 kv = *reinterpret_cast<const float4*>(
                k_norm + hv * gdp_scan_detail::kKeyDim + lane * 4);
            const float bt = beta[hv];
            const float vt = __bfloat162float(v[hv * v_dim + v_row]);
            float dot = fmaf(s0, kv.x, fmaf(s1, kv.y, fmaf(s2, kv.z, s3 * kv.w)));
            dot = gdp_scan_detail::warp_sum(dot);
            const float delta = bt * (vt - dot);
            s0 = fmaf(delta, kv.x, s0);
            s1 = fmaf(delta, kv.y, s1);
            s2 = fmaf(delta, kv.z, s2);
            s3 = fmaf(delta, kv.w, s3);
        }

        if (out != nullptr) {
            const std::int64_t qh = static_cast<std::int64_t>(t) * heads + h;
            const float4 qv = *reinterpret_cast<const float4*>(
                q_norm + qh * gdp_scan_detail::kKeyDim + lane * 4);
            float od = fmaf(s0, qv.x, fmaf(s1, qv.y, fmaf(s2, qv.z, s3 * qv.w)));
            od = gdp_scan_detail::warp_sum(od);
            if (lane == 0) {
                out[qh * v_dim + v_row] = __float2bfloat16_rn(od * q_scale);
            }
        }
    }

    *reinterpret_cast<float4*>(ssm_out + s_off) = make_float4(s0, s1, s2, s3);
}

template <int kH>
__global__ void __launch_bounds__(gdp_scan_detail::kScanWarps * 32)
    gdp_scan_native_kernel(const float* __restrict__ q_norm, const float* __restrict__ k_norm,
                           const __nv_bfloat16* __restrict__ v, const float* __restrict__ decay,
                           const float* __restrict__ beta, const float* __restrict__ ssm_in,
                           float* __restrict__ ssm_out, __nv_bfloat16* __restrict__ out,
                           std::int32_t heads, std::int32_t v_dim, std::int32_t tokens,
                           float q_scale) {
    gdp_scan_warp<kH>(q_norm, k_norm, v, decay, beta, ssm_in, ssm_out, out, heads, v_dim, tokens,
                      q_scale);
}

// Replay `kept` tokens across all GDP layers (`blockIdx.y`) in ONE launch (no output writes).
template <int kH>
__global__ void __launch_bounds__(gdp_scan_detail::kScanWarps * 32)
    gdp_commit_multilayer_kernel(const float* __restrict__ k_norm_rec,
                                 const __nv_bfloat16* __restrict__ v_rec,
                                 const float* __restrict__ decay_rec,
                                 const float* __restrict__ beta_rec,
                                 const std::uint64_t* __restrict__ ssm_ptrs,
                                 std::int32_t heads, std::int32_t v_dim, std::int32_t kept,
                                 std::int32_t window_stride) {
    const std::int32_t layer = static_cast<std::int32_t>(blockIdx.y);
    float* ssm = reinterpret_cast<float*>(ssm_ptrs[layer]);
    const std::int64_t layer_t = static_cast<std::int64_t>(layer) * window_stride;
    const std::int64_t kh_stride = static_cast<std::int64_t>(heads) * kH;
    gdp_scan_warp<kH>(nullptr,
                      k_norm_rec + layer_t * kh_stride * gdp_scan_detail::kKeyDim,
                      v_rec + layer_t * kh_stride * v_dim,
                      decay_rec + layer_t * heads,
                      beta_rec + layer_t * kh_stride,
                      ssm, ssm, nullptr, heads, v_dim, kept, 0.0F);
}

// Update the (taps - 1)-column conv state across `layers` GDP layers in one launch.
// `in_rec` holds pre-conv BF16 [width, window_stride, layers].
__global__ void __launch_bounds__(256)
    gdp_conv_commit_multilayer_kernel(const __nv_bfloat16* __restrict__ in_rec,
                                      const std::uint64_t* __restrict__ state_ptrs,
                                      std::int32_t width, std::int32_t taps, std::int32_t kept,
                                      std::int32_t window_stride) {
    const std::int32_t c = static_cast<std::int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (c >= width) return;
    const std::int32_t layer = static_cast<std::int32_t>(blockIdx.y);
    __nv_bfloat16* st = reinterpret_cast<__nv_bfloat16*>(state_ptrs[layer]);
    const __nv_bfloat16* src =
        in_rec + static_cast<std::int64_t>(layer) * window_stride * width;
    const std::int32_t n = taps - 1;
    for (std::int32_t i = 0; i < n; ++i) {
        const std::int32_t t = kept - n + i;
        st[static_cast<std::int64_t>(i) * width + c] =
            t >= 0 ? src[static_cast<std::int64_t>(t) * width + c]
                   : st[static_cast<std::int64_t>(n + t) * width + c];
    }
}

// SMEM-chunked 2-v_row/warp GDP prefill scan for V_dim % 16 == 0.
// Stages C=8 tokens of q_norm/k_norm/v/decay/beta in SMEM (~17 KiB), cutting global q/k reads
// by 16x vs gdp_scan_native_kernel while keeping exact FP32 recurrence state.
template <int kH>
__global__ void __launch_bounds__(256)
    gdp_scan_prefill_chunked_kernel(const float* __restrict__ q_norm,
                                    const float* __restrict__ k_norm,
                                    const __nv_bfloat16* __restrict__ v,
                                    const float* __restrict__ decay,
                                    const float* __restrict__ beta,
                                    const float* __restrict__ ssm_in,
                                    float* __restrict__ ssm_out,
                                    __nv_bfloat16* __restrict__ out,
                                    std::int32_t heads, std::int32_t v_dim,
                                    std::int32_t tokens, float q_scale) {
    constexpr int kChunk = 8;
    constexpr int kK     = gdp_scan_detail::kKeyDim; // 128
    constexpr int kVTile = 16;                       // 8 warps * 2 v_rows/warp

    const std::int32_t v_tiles = v_dim / kVTile;
    const std::int32_t head    = static_cast<std::int32_t>(blockIdx.x) / v_tiles;
    const std::int32_t v_tile  = static_cast<std::int32_t>(blockIdx.x) % v_tiles;
    if (head >= heads) return;

    const std::int32_t tid   = static_cast<std::int32_t>(threadIdx.x);
    const std::int32_t warp  = tid >> 5;
    const std::int32_t lane  = tid & 31;
    const std::int32_t v0    = v_tile * kVTile + warp * 2;
    const std::int32_t v1    = v0 + 1;
    const std::int32_t k_off = lane * 4;

    __shared__ float s_q[kChunk][kK];
    __shared__ float s_k[kChunk][kH][kK];
    __shared__ __nv_bfloat16 s_v[kChunk][kH][kVTile];
    __shared__ float s_decay[kChunk];
    __shared__ float s_beta[kChunk][kH];

    const std::int64_t kh_stride = static_cast<std::int64_t>(heads) * kH;
    const std::int64_t s_off0    = (static_cast<std::int64_t>(head) * v_dim + v0) * kK + k_off;
    const std::int64_t s_off1    = (static_cast<std::int64_t>(head) * v_dim + v1) * kK + k_off;
    float4 sv0 = *reinterpret_cast<const float4*>(ssm_in + s_off0);
    float4 sv1 = *reinterpret_cast<const float4*>(ssm_in + s_off1);

    for (std::int32_t t0 = 0; t0 < tokens; t0 += kChunk) {
        const std::int32_t c_len = min(kChunk, tokens - t0);
        // Load q_norm [c_len, 128] (c_len * 32 float4).
        for (std::int32_t u = tid; u < c_len * (kK / 4); u += 256) {
            const std::int32_t dt = u / (kK / 4);
            const std::int32_t kk = (u % (kK / 4)) * 4;
            const std::int64_t qh = static_cast<std::int64_t>(t0 + dt) * heads + head;
            *reinterpret_cast<float4*>(&s_q[dt][kk]) =
                *reinterpret_cast<const float4*>(q_norm + qh * kK + kk);
        }
        // Load k_norm [c_len, kH, 128].
        for (std::int32_t u = tid; u < c_len * kH * (kK / 4); u += 256) {
            const std::int32_t dt = u / (kH * (kK / 4));
            const std::int32_t rem = u % (kH * (kK / 4));
            const std::int32_t hh = rem / (kK / 4);
            const std::int32_t kk = (rem % (kK / 4)) * 4;
            const std::int64_t kh = (static_cast<std::int64_t>(t0 + dt) * heads + head) * kH + hh;
            *reinterpret_cast<float4*>(&s_k[dt][hh][kk]) =
                *reinterpret_cast<const float4*>(k_norm + kh * kK + kk);
        }
        // Load v [c_len, kH, 16].
        for (std::int32_t u = tid; u < c_len * kH * kVTile; u += 256) {
            const std::int32_t dt = u / (kH * kVTile);
            const std::int32_t rem = u % (kH * kVTile);
            const std::int32_t hh = rem / kVTile;
            const std::int32_t vi = rem % kVTile;
            const std::int64_t kh = (static_cast<std::int64_t>(t0 + dt) * heads + head) * kH + hh;
            s_v[dt][hh][vi] = v[kh * v_dim + v_tile * kVTile + vi];
        }
        if (tid < c_len) {
            s_decay[tid] = decay[static_cast<std::int64_t>(t0 + tid) * heads + head];
        }
        for (std::int32_t u = tid; u < c_len * kH; u += 256) {
            const std::int32_t dt = u / kH;
            const std::int32_t hh = u % kH;
            s_beta[dt][hh] = beta[static_cast<std::int64_t>(t0 + dt) * kh_stride + head * kH + hh];
        }
        __syncthreads();

        for (std::int32_t dt = 0; dt < c_len; ++dt) {
            const float d  = s_decay[dt];
            const float4 q = *reinterpret_cast<const float4*>(&s_q[dt][k_off]);
            sv0.x *= d; sv0.y *= d; sv0.z *= d; sv0.w *= d;
            sv1.x *= d; sv1.y *= d; sv1.z *= d; sv1.w *= d;
#pragma unroll
            for (int hh = 0; hh < kH; ++hh) {
                const float bt  = s_beta[dt][hh];
                const float4 kv = *reinterpret_cast<const float4*>(&s_k[dt][hh][k_off]);
                const float v0f = __bfloat162float(s_v[dt][hh][warp * 2]);
                const float v1f = __bfloat162float(s_v[dt][hh][warp * 2 + 1]);
                float dot0 = sv0.x * kv.x + sv0.y * kv.y + sv0.z * kv.z + sv0.w * kv.w;
                float dot1 = sv1.x * kv.x + sv1.y * kv.y + sv1.z * kv.z + sv1.w * kv.w;
                dot0 = gdp_scan_detail::warp_sum(dot0);
                dot1 = gdp_scan_detail::warp_sum(dot1);
                const float del0 = (v0f - dot0) * bt;
                const float del1 = (v1f - dot1) * bt;
                sv0.x = fmaf(kv.x, del0, sv0.x);
                sv0.y = fmaf(kv.y, del0, sv0.y);
                sv0.z = fmaf(kv.z, del0, sv0.z);
                sv0.w = fmaf(kv.w, del0, sv0.w);
                sv1.x = fmaf(kv.x, del1, sv1.x);
                sv1.y = fmaf(kv.y, del1, sv1.y);
                sv1.z = fmaf(kv.z, del1, sv1.z);
                sv1.w = fmaf(kv.w, del1, sv1.w);
            }
            if (out != nullptr) {
                float od0 = sv0.x * q.x + sv0.y * q.y + sv0.z * q.z + sv0.w * q.w;
                float od1 = sv1.x * q.x + sv1.y * q.y + sv1.z * q.z + sv1.w * q.w;
                od0 = gdp_scan_detail::warp_sum(od0);
                od1 = gdp_scan_detail::warp_sum(od1);
                if (lane == 0) {
                    const std::int64_t qh = static_cast<std::int64_t>(t0 + dt) * heads + head;
                    out[qh * v_dim + v0] = __float2bfloat16_rn(od0 * q_scale);
                    out[qh * v_dim + v1] = __float2bfloat16_rn(od1 * q_scale);
                }
            }
        }
        __syncthreads();
    }

    *reinterpret_cast<float4*>(ssm_out + s_off0) = sv0;
    *reinterpret_cast<float4*>(ssm_out + s_off1) = sv1;
}

} // namespace infernix::ops
