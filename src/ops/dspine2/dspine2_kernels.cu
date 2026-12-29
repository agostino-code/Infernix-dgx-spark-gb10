// The DSpine2 drafter's elementwise, norm, bridge and tail Ops (include/infernix/ops/dspine2.h).

#include "ops/dspine2/dspine2_common.cuh"
#include "ops/common/sincos_reduced.cuh"
#include "ops/kernel/sampling_device.cuh"

#include <climits>
#include <cmath>

namespace infernix::ops {
namespace {

using namespace dspine2_detail;
using namespace dspine2_host;

constexpr int H       = kDSpine2Hidden;
constexpr int S       = kDSpine2Rows;
constexpr int F       = kDSpine2FeatureRows;
constexpr int Threads = 256;

// Exact IEEE-754 float values for 1.0 / pow(1.0e7, 2*i / 64.0) (i = 0..31).
// Eliminates runtime powf() calls and the 32 B stack spill in qsa_prepare_kernel.
__constant__ float kQsaInvFreq[32] = {
    1.000000000e+00F, 6.042963902e-01F, 3.651741273e-01F, 2.206734069e-01F,
    1.333521432e-01F, 8.058421878e-02F, 4.869675252e-02F, 2.942727176e-02F,
    1.778279410e-02F, 1.074607828e-02F, 6.493816316e-03F, 3.924189758e-03F,
    2.371373706e-03F, 1.433012570e-03F, 8.659643234e-04F, 5.232991147e-04F,
    3.162277660e-04F, 1.910952975e-04F, 1.154781985e-04F, 6.978305849e-05F,
    4.216965034e-05F, 2.548296748e-05F, 1.539926526e-05F, 9.305720409e-06F,
    5.623413252e-06F, 3.398208329e-06F, 2.053525026e-06F, 1.240937761e-06F,
    7.498942093e-07F, 4.531583638e-07F, 2.738419634e-07F, 1.654817100e-07F,
};

// ---- the context ring --------------------------------------------------------------------------------------------

__device__ __forceinline__ bf16* ring_cell(const DSpine2Ring& r, int lane, int position, int row) {
    const int slot   = position % r.capacity;
    const int half   = F / 2;
    auto* plane      = static_cast<bf16*>(row < half ? r.k : r.v);
    const int offset = row < half ? row : row - half;
    return plane + (static_cast<std::int64_t>(lane) * r.padded_capacity + slot) * half + offset;
}

__global__ void store_context_kernel(const bf16* features, const std::int32_t* positions,
                                     const std::int32_t* counts, const std::int32_t* slots,
                                     DSpine2Ring ring, int width) {
    pdl::enter();
    const int j = static_cast<int>(blockIdx.x), b = static_cast<int>(blockIdx.y);
    if (j >= counts[b]) return;
    const int position = positions[b * width + j];
    if (position < 0) return;
    const int lane    = slots[b];
    const auto* src   = reinterpret_cast<const uint4*>(features + (static_cast<std::int64_t>(b) * width + j) * F);
    auto* k           = reinterpret_cast<uint4*>(ring_cell(ring, lane, position, 0));
    auto* v           = reinterpret_cast<uint4*>(ring_cell(ring, lane, position, F / 2));
    constexpr int Half = F / 2 / 8; // uint4 words a half
    for (int i = static_cast<int>(threadIdx.x); i < Half; i += Threads) {
        k[i] = src[i];
        v[i] = src[Half + i];
    }
}

// Rows of the feature column (dspine2.h): tap t at t H; hidden at 7 H; index query l at 8 H + l 512.
// Vectorized 16B uint4 copies; also writes optional h_prev (tap 7) to avoid a separate cudaMemcpy2DAsync graph node.
__global__ void gather_context_kernel(DSpine2Ring ring, const std::int32_t* frontiers,
                                      const std::int32_t* slots, bf16* __restrict__ taps6,
                                      bf16* __restrict__ boundary, std::int32_t* __restrict__ valid,
                                      bf16* __restrict__ index_q, std::int32_t* __restrict__ previous,
                                      bf16* __restrict__ h_prev, int lanes) {
    pdl::enter();
    const int t = static_cast<int>(blockIdx.x), b = static_cast<int>(blockIdx.y); // t: a - 3 + t
    const int c = static_cast<int>(threadIdx.x);                                   // 256 threads x 8 BF16 = 2048
    const int a = frontiers[b], position = a - 3 + t, lane = slots[b];
    const bool ok    = position >= 0;
    const uint4 zero = make_uint4(0, 0, 0, 0);
    if (c == 0) valid[b * 3 + t] = ok ? 1 : 0;
    if (c == 0 && t == 2) previous[b] = a - 1;
    // The boundary planes: layer 34 = tap 4 (row 4*H < F/2), layer 38 = tap 6 (row 6*H >= F/2).
    for (int p = 0; p < 2; ++p) {
        const int tap = p == 0 ? 4 : 6;
        auto* out = reinterpret_cast<uint4*>(boundary + (static_cast<std::int64_t>(p) * lanes * 3 + b * 3 + t) * H);
        out[c]    = ok ? *reinterpret_cast<const uint4*>(ring_cell(ring, lane, position, tap * H + 8 * c)) : zero;
    }
    if (t != 2) return;
    // taps6: aux taps 0, 1, 2, 3, 5 then the final hidden (row 7 H).
    constexpr int kTaps[6] = {0, 1, 2, 3, 5, 7};
    for (int i = 0; i < 6; ++i) {
        const uint4 w = ok ? *reinterpret_cast<const uint4*>(ring_cell(ring, lane, position, kTaps[i] * H + 8 * c)) : zero;
        reinterpret_cast<uint4*>(taps6 + static_cast<std::int64_t>(b) * 6 * H + i * H)[c] = w;
        if (i == 5 && h_prev != nullptr) {
            reinterpret_cast<uint4*>(h_prev + static_cast<std::int64_t>(b) * H)[c] = w;
        }
    }
    // 5 index queries x 512 BF16 = 5 x 64 uint4 = 320 uint4 words (all in V plane, rows 8*H + l*512).
    constexpr int kIqWords = kDSpine2QsaLayers * (kDSpine2IndexRows / 8); // 320
    for (int widx = c; widx < kIqWords; widx += Threads) {
        const int l = widx / (kDSpine2IndexRows / 8), r8 = widx % (kDSpine2IndexRows / 8);
        reinterpret_cast<uint4*>(index_q + (static_cast<std::int64_t>(l) * lanes + b) * kDSpine2IndexRows)[r8] =
            ok ? *reinterpret_cast<const uint4*>(ring_cell(ring, lane, position, 8 * H + widx * 8)) : zero;
    }
}

// ---- norms and elementwise -----------------------------------------------------------------------------------------

struct NormSegments {
    DSpine2NormSegment s[6];
    DSpine2NormOutput out[6];
    int count;
    float eps;
};

__global__ void norm_concat_kernel(NormSegments segs) {
    pdl::enter();
    __shared__ float shared[Threads / 32];
    const int column = static_cast<int>(blockIdx.x), i = static_cast<int>(blockIdx.y), c = static_cast<int>(threadIdx.x);
    const DSpine2NormSegment seg = segs.s[i];
    const bool live              = 8 * c < seg.rows;
    float v[8] = {}, w[8] = {};
    if (live) {
        ld8(static_cast<const bf16*>(seg.x) + static_cast<std::int64_t>(column) * seg.stride + 8 * c, v);
        ld8(static_cast<const bf16*>(seg.weight) + 8 * c, w);
    }
    float sum = 0.0F;
#pragma unroll
    for (int k = 0; k < 8; ++k) sum += v[k] * v[k];
    const float inv = rsqrtf(block_sum<Threads>(sum, shared) / static_cast<float>(seg.rows) + segs.eps);
    if (!live) return;
#pragma unroll
    for (int k = 0; k < 8; ++k) v[k] = v[k] * inv * w[k];
    st8(static_cast<bf16*>(segs.out[i].out) + static_cast<std::int64_t>(column) * segs.out[i].stride + 8 * c, v);
}

// 32-bit index arithmetic eliminates software 64-bit integer divisions (__cuda_sm20_div_u64/div_s64).
__global__ void silu_regroup_kernel(const bf16* x, int rows, int columns, int groups, bf16* __restrict__ out) {
    pdl::enter();
    const int total = rows * groups * columns;
    const int step  = static_cast<int>(gridDim.x * blockDim.x);
    for (int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); i < total; i += step) {
        const int d    = i % rows;
        const int rest = i / rows;
        const int g    = rest % groups;
        const int n    = rest / groups;
        out[(static_cast<std::int64_t>(g) * columns + n) * rows + d] = to_bf(silu(ld(x + i)));
    }
}

__global__ void context_kernel(const bf16* taps6, const bf16* base,
                               const float* __restrict__ fusion, const bf16* __restrict__ norm, float eps,
                               bf16* __restrict__ out, int lanes) {
    pdl::enter();
    __shared__ float shared[Threads / 32];
    __shared__ float probs[6];
    const int b = static_cast<int>(blockIdx.x), i = static_cast<int>(blockIdx.y), c = static_cast<int>(threadIdx.x);
    if (c == 0) {
        float m = -CUDART_INF_F;
        for (int t = 0; t < 6; ++t) m = fmaxf(m, fusion[i * 6 + t]);
        float e[6], sum = 0.0F;
        for (int t = 0; t < 6; ++t) {
            e[t] = expf(fusion[i * 6 + t] - m);
            sum += e[t];
        }
        const float inv_s = 1.0F / sum;
        for (int t = 0; t < 6; ++t) probs[t] = bfr(e[t] * inv_s);
    }
    __syncthreads();
    float res[8] = {}, bv[8], nw[8];
    for (int t = 0; t < 6; ++t) {
        float tv[8];
        ld8(taps6 + (static_cast<std::int64_t>(b) * 6 + t) * H + 8 * c, tv);
        const float pt = probs[t];
#pragma unroll
        for (int k = 0; k < 8; ++k) res[k] += pt * tv[k];
    }
    ld8(base + static_cast<std::int64_t>(b) * H + 8 * c, bv);
    ld8(norm + 8 * c, nw);
    float sq = 0.0F;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        res[k] = bfr(bv[k] + bfr(res[k]));
        sq += res[k] * res[k];
    }
    const float inv = rsqrtf(block_sum<Threads>(sq, shared) / H + eps);
#pragma unroll
    for (int k = 0; k < 8; ++k) res[k] = res[k] * inv * nw[k];
    st8(out + (static_cast<std::int64_t>(i) * lanes + b) * H + 8 * c, res);
}

__global__ void init_block_kernel(const bf16* e, const bf16* mtp, const bf16* tail,
                                  const bf16* __restrict__ slot_embed, const bf16* ctx0,
                                  const bf16* __restrict__ norm, float eps, bf16* __restrict__ h,
                                  bf16* __restrict__ hn, int lanes, int active_rows) {
    pdl::enter();
    __shared__ float shared[Threads / 32];
    const int b = static_cast<int>(blockIdx.x), s = static_cast<int>(blockIdx.y), c = static_cast<int>(threadIdx.x);
    float ev[8], cv[8], nw[8];
    ld8(e + static_cast<std::int64_t>(b) * H + 8 * c, ev);
    float sq_e = 0.0F;
#pragma unroll
    for (int k = 0; k < 8; ++k) sq_e += ev[k] * ev[k];
    const float mean = block_sum<Threads>(sq_e, shared) / H;
    const float r    = sqrtf(fmaxf(mean, 1e-6F));
    ld8(ctx0 + static_cast<std::int64_t>(b) * H + 8 * c, cv);
    ld8(norm + 8 * c, nw);
    float x[8];
    if (s == 0) {
        float mv[8];
        ld8(mtp + static_cast<std::int64_t>(b) * H + 8 * c, mv);
#pragma unroll
        for (int k = 0; k < 8; ++k) x[k] = bfr(bfr(ev[k] + mv[k]) + cv[k]);
    } else {
        float se[8], td[8];
        ld8(slot_embed + (s - 1) * H + 8 * c, se);
        ld8(tail + (static_cast<std::int64_t>(s - 1) * lanes + b) * H + 8 * c, td);
#pragma unroll
        for (int k = 0; k < 8; ++k) x[k] = bfr(bfr(r * (se[k] + td[k])) + cv[k]);
    }
    float sq = 0.0F;
#pragma unroll
    for (int k = 0; k < 8; ++k) sq += x[k] * x[k];
    const float inv        = rsqrtf(block_sum<Threads>(sq, shared) / H + eps);
    const std::int64_t col = (static_cast<std::int64_t>(b) * active_rows + s) * H + 8 * c;
    st8(h + col, x);
#pragma unroll
    for (int k = 0; k < 8; ++k) x[k] = x[k] * inv * nw[k];
    st8(hn + col, x);
}

// Vectorized 8-element dynamic 2-tap causal convolution: dims [8*c, 8*c + 8) share ONE group g = c >> 1.
__device__ __forceinline__ void conv_value8(const bf16* x, const bf16* coef, const bf16* base, int which,
                                            int column, int s, int c, float (&y)[8]) {
    const int g    = c >> 1; // 16 dims per group -> 8*c .. 8*c+7 all in group c/2
    const float c0 = ld(coef + static_cast<std::int64_t>(column) * 512 + which * 256 + g);
    float b0[8], x0[8];
    ld8(base + (which * 2 + 0) * H + 8 * c, b0);
    ld8(x + static_cast<std::int64_t>(column) * H + 8 * c, x0);
#pragma unroll
    for (int k = 0; k < 8; ++k) y[k] = (b0[k] + c0) * x0[k];
    if (s > 0) {
        const float c1 = ld(coef + static_cast<std::int64_t>(column) * 512 + which * 256 + 128 + g);
        float b1[8], x1[8];
        ld8(base + (which * 2 + 1) * H + 8 * c, b1);
        ld8(x + static_cast<std::int64_t>(column - 1) * H + 8 * c, x1);
#pragma unroll
        for (int k = 0; k < 8; ++k) y[k] += (b1[k] + c1) * x1[k];
    }
}

__global__ void conv_prepare_kernel(const bf16* x, const bf16* coef,
                                    const bf16* __restrict__ base, const bf16* steer,
                                    bf16* __restrict__ out, bf16* __restrict__ q, bf16* __restrict__ kv,
                                    int active_rows, int block_cols, const bf16* boundary_src) {
    pdl::enter();
    const int column = static_cast<int>(blockIdx.x), c = static_cast<int>(threadIdx.x);
    if (column >= block_cols) {
        const int j   = column - block_cols;
        const uint4 w = reinterpret_cast<const uint4*>(boundary_src + static_cast<std::int64_t>(j) * H)[c];
        reinterpret_cast<uint4*>(out + static_cast<std::int64_t>(column) * H)[c] = w;
        if (steer != nullptr) {
            reinterpret_cast<uint4*>(q + static_cast<std::int64_t>(column) * H)[c] = w;
        }
        return;
    }
    const int s = column % active_rows;
    float y[8];
    conv_value8(x, coef, base, 0, column, s, c, y);
#pragma unroll
    for (int k = 0; k < 8; ++k) y[k] = bfr(y[k]);
    const std::int64_t at = static_cast<std::int64_t>(column) * H + 8 * c;
    st8(out + at, y);
    if (steer != nullptr) {
        float st[8], qv[8], kvv[8];
        ld8(steer + at, st);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            qv[k]  = y[k] + st[k];
            kvv[k] = y[k] + 0.5F * st[k];
        }
        st8(q + at, qv);
        st8(kv + at, kvv);
    }
}

__global__ void conv_finish_kernel(const bf16* x, const bf16* coef,
                                   const bf16* __restrict__ base, bf16* __restrict__ residual,
                                   const bf16* __restrict__ norm, float eps, bf16* __restrict__ out,
                                   int active_rows) {
    pdl::enter();
    __shared__ float shared[Threads / 32];
    const int column = static_cast<int>(blockIdx.x), c = static_cast<int>(threadIdx.x);
    const int s           = column % active_rows;
    const std::int64_t at = static_cast<std::int64_t>(column) * H + 8 * c;
    float y[8], rv[8];
    conv_value8(x, coef, base, 1, column, s, c, y);
    ld8(residual + at, rv);
    float sq = 0.0F;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        rv[k] = bfr(rv[k] + bfr(y[k]));
        sq += rv[k] * rv[k];
    }
    st8(residual + at, rv);
    if (norm == nullptr) return;
    float w[8];
    ld8(norm + 8 * c, w);
    const float inv = rsqrtf(block_sum<Threads>(sq, shared) / H + eps);
#pragma unroll
    for (int k = 0; k < 8; ++k) rv[k] = rv[k] * inv * w[k];
    st8(out + at, rv);
}

// ---- the QSA reader's query/key preparation and selection ---------------------------------------------------------

// One CTA of 256 threads per (column, head): heads 0..15 queries, 16..17 keys.
// Uses constant kQsaInvFreq[32] -> zero powf calls, zero FP64, zero stack spills.
__global__ void qsa_prepare_kernel(const bf16* query, int query_rows, const bf16* key_value,
                                   const std::int32_t* frontiers, const bf16* __restrict__ q_norm,
                                   const bf16* __restrict__ k_norm, const bf16* __restrict__ q_scale, float eps,
                                   bf16* __restrict__ q_out, bf16* __restrict__ k_out, int active_rows) {
    pdl::enter();
    __shared__ float shared[Threads / 32];
    __shared__ float values[256];
    const int column = static_cast<int>(blockIdx.x), head = static_cast<int>(blockIdx.y), d = static_cast<int>(threadIdx.x);
    const int b     = column / active_rows, s = column % active_rows;
    const bool is_q = head < 16;
    const bf16* src = is_q ? query + static_cast<std::int64_t>(column) * query_rows + head * 512
                           : key_value + static_cast<std::int64_t>(column) * 1024 + (head - 16) * 256;
    const float x   = ld(src + d);
    const float inv = rsqrtf(block_sum<Threads>(x * x, shared) / 256.0F + eps);
    const float n   = bfr(x * inv * (1.0F + ld((is_q ? q_norm : k_norm) + d)));
    values[d]       = n;
    __syncthreads();
    float r = n;
    if (d < 64) {
        const int i        = d & 31;
        const double angle = static_cast<double>(frontiers[b] + s) * static_cast<double>(kQsaInvFreq[i]);
        float c, sn;
        sincos_turns(angle, &sn, &c);
        const float x1 = values[i], x2 = values[i + 32];
        r = d < 32 ? bfr(x1 * c - x2 * sn) : bfr(x2 * c + x1 * sn);
    }
    if (is_q) {
        const float scale = bfr(1.0F + ld(q_scale + head * 256 + d));
        q_out[(static_cast<std::int64_t>(column) * 16 + head) * 256 + d] = to_bf(r * scale);
    } else {
        k_out[(static_cast<std::int64_t>(column) * 2 + head - 16) * 256 + d] = to_bf(r);
    }
}

__global__ void qsa_positions_kernel(const std::int32_t* selected, const std::int32_t* counts,
                                     const std::int32_t* frontiers, std::int32_t* __restrict__ positions,
                                     std::int32_t* __restrict__ lengths) {
    pdl::enter();
    __shared__ int scan[Threads];
    const int b       = static_cast<int>(blockIdx.x), t = static_cast<int>(threadIdx.x);
    const int a       = frontiers[b];
    std::int32_t* out = positions + static_cast<std::int64_t>(b) * kDSpine2Selected;
    if (a <= kDSpine2Selected) {
        for (int i = t; i < kDSpine2Selected; i += Threads) out[i] = i < a ? i : -1;
        if (t == 0) lengths[b] = a;
        return;
    }
    const int tail_start = a - kDSpine2Window, cap = kDSpine2Selected - kDSpine2Window;
    const int count      = counts[b];
    const int blocks     = count < 0 ? a / 4 : count;
    const int idx0 = 2 * t, idx1 = idx0 + 1;
    const int b0 = idx0 < blocks ? (count < 0 ? idx0 : selected[static_cast<std::int64_t>(b) * 512 + idx0]) : -1;
    const int b1 = idx1 < blocks ? (count < 0 ? idx1 : selected[static_cast<std::int64_t>(b) * 512 + idx1]) : -1;
    const int n0 = b0 >= 0 ? max(0, min(4, tail_start - b0 * 4)) : 0;
    const int n1 = b1 >= 0 ? max(0, min(4, tail_start - b1 * 4)) : 0;
    const int n  = n0 + n1;
    scan[t]      = n;
    __syncthreads();
    for (int offset = 1; offset < Threads; offset <<= 1) {
        const int add = t >= offset ? scan[t - offset] : 0;
        __syncthreads();
        scan[t] += add;
        __syncthreads();
    }
    const int first = scan[t] - n, total = scan[Threads - 1];
    for (int p = 0; p < n0; ++p) {
        if (first + p < cap) out[first + p] = b0 * 4 + p;
    }
    for (int p = 0; p < n1; ++p) {
        if (first + n0 + p < cap) out[first + n0 + p] = b1 * 4 + p;
    }
    const int kept = total < cap ? total : cap;
    for (int i = t; i < kDSpine2Window; i += Threads) out[kept + i] = tail_start + i;
    for (int i = kept + kDSpine2Window + t; i < kDSpine2Selected; i += Threads) out[i] = -1;
    if (t == 0) lengths[b] = kept + kDSpine2Window;
}

// ---- the CLSM gate ------------------------------------------------------------------------------------------------

__global__ void clsm_latent_kernel(const bf16* gates, int gate_rows, int h_row, const float* stats,
                                   const float* __restrict__ s_down, const float* __restrict__ bias,
                                   bf16* __restrict__ lat) {
    pdl::enter();
    const int column = static_cast<int>(blockIdx.x), j = static_cast<int>(threadIdx.x); // 128 threads
    float s          = 0.0F;
    for (int i = 0; i < 32; ++i) s += stats[static_cast<std::int64_t>(column) * 32 + i] * s_down[j * 32 + i];
    s += bias[j];
    const float hd                                   = ld(gates + static_cast<std::int64_t>(column) * gate_rows + h_row + j);
    lat[static_cast<std::int64_t>(column) * 128 + j] = to_bf(silu(hd + s));
}

// Vectorized 8-element CLSM apply (H = 2048 = 256 x 8; 1 CTA per column, zero 64-bit integer divisions).
__global__ void clsm_apply_kernel(const bf16* go, const bf16* dyn,
                                  const float* __restrict__ base_scale, bf16* __restrict__ ao) {
    pdl::enter();
    const int column      = static_cast<int>(blockIdx.x), c = static_cast<int>(threadIdx.x);
    const std::int64_t at = static_cast<std::int64_t>(column) * H + 8 * c;
    float gv[8], dv[8], av[8];
    ld8(go + at, gv);
    ld8(dyn + at, dv);
    ld8(ao + at, av);
    const float4 bs0 = reinterpret_cast<const float4*>(base_scale + 8 * c)[0];
    const float4 bs1 = reinterpret_cast<const float4*>(base_scale + 8 * c)[1];
    const float bs[8] = {bs0.x, bs0.y, bs0.z, bs0.w, bs1.x, bs1.y, bs1.z, bs1.w};
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const float g = bfr(gv[k] * (bs[k] + 0.5F * tanhf(dv[k])));
        av[k]         = av[k] + g;
    }
    st8(ao + at, av);
}

__global__ void silu_mul_halves_kernel(const bf16* x, int rows, int total, bf16* __restrict__ out) {
    pdl::enter();
    const int step = static_cast<int>(gridDim.x * blockDim.x);
    for (int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); i < total; i += step) {
        const int d             = i % rows;
        const int n             = i / rows;
        const std::int64_t base = static_cast<std::int64_t>(n) * 2 * rows;
        out[i]                  = to_bf(silu(ld(x + base + d)) * ld(x + base + rows + d));
    }
}

__global__ void elementwise_add_kernel(const bf16* a, const bf16* b, bf16* __restrict__ x, std::int64_t total) {
    pdl::enter();
    for (std::int64_t i = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x; i < total;
         i += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        x[i] = to_bf(ld(a + i) + ld(b + i));
    }
}

__global__ void elementwise_add8_kernel(const bf16* a, const bf16* b, bf16* __restrict__ x, int vec_total) {
    pdl::enter();
    const int step = static_cast<int>(gridDim.x * blockDim.x);
    for (int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); i < vec_total; i += step) {
        float av[8], bv[8];
        ld8(a + static_cast<std::int64_t>(i) * 8, av);
        ld8(b + static_cast<std::int64_t>(i) * 8, bv);
#pragma unroll
        for (int k = 0; k < 8; ++k) av[k] += bv[k];
        st8(x + static_cast<std::int64_t>(i) * 8, av);
    }
}

// ---- the bridge -----------------------------------------------------------------------------------------------------

__global__ void norm_senders_kernel(const bf16* x, const bf16* __restrict__ w, float eps,
                                    bf16* __restrict__ out, int active_rows) {
    pdl::enter();
    __shared__ float shared[Threads / 32];
    const int senders = active_rows - 1;
    const int j       = static_cast<int>(blockIdx.x), c = static_cast<int>(threadIdx.x);
    const int b       = j / senders, s = j % senders;
    float v[8], wv[8];
    ld8(x + (static_cast<std::int64_t>(b) * active_rows + s) * H + 8 * c, v);
    ld8(w + 8 * c, wv);
    float sq = 0.0F;
#pragma unroll
    for (int k = 0; k < 8; ++k) sq += v[k] * v[k];
    const float inv = rsqrtf(block_sum<Threads>(sq, shared) / H + eps);
#pragma unroll
    for (int k = 0; k < 8; ++k) v[k] = v[k] * inv * wv[k];
    st8(out + static_cast<std::int64_t>(j) * H + 8 * c, v);
}

__global__ void bridge_clusters_kernel(const bf16* logits, const std::int32_t* __restrict__ ids,
                                       const std::int32_t* __restrict__ novel, std::int32_t* __restrict__ out) {
    pdl::enter();
    __shared__ float best_v[Threads / 32][2];
    __shared__ int best_i[Threads / 32][2];
    __shared__ int top[2];
    const int n = static_cast<int>(blockIdx.x), t = static_cast<int>(threadIdx.x);
    float v0 = -CUDART_INF_F, v1 = -CUDART_INF_F;
    int i0 = INT_MAX, i1 = INT_MAX;
    const auto better = [](float v, int i, float bv, int bi) { return v > bv || (v == bv && i < bi); };
    const auto insert = [&](float v, int i) {
        if (better(v, i, v0, i0)) {
            v1 = v0, i1 = i0, v0 = v, i0 = i;
        } else if (better(v, i, v1, i1)) {
            v1 = v, i1 = i;
        }
    };
    for (int c = t; c < 1024; c += Threads) insert(ld(logits + static_cast<std::int64_t>(n) * 1024 + c), c);
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float ov0 = __shfl_xor_sync(kFullWarpMask, v0, offset), ov1 = __shfl_xor_sync(kFullWarpMask, v1, offset);
        const int oi0   = __shfl_xor_sync(kFullWarpMask, i0, offset), oi1 = __shfl_xor_sync(kFullWarpMask, i1, offset);
        insert(ov0, oi0);
        insert(ov1, oi1);
    }
    if (t % 32 == 0) {
        best_v[t / 32][0] = v0, best_v[t / 32][1] = v1;
        best_i[t / 32][0] = i0, best_i[t / 32][1] = i1;
    }
    __syncthreads();
    if (t == 0) {
        v0 = v1 = -CUDART_INF_F;
        i0 = i1 = INT_MAX;
        for (int w = 0; w < Threads / 32; ++w) {
            insert(best_v[w][0], best_i[w][0]);
            insert(best_v[w][1], best_i[w][1]);
        }
        top[0] = i0, top[1] = i1;
    }
    __syncthreads();
    for (int k = t; k < 512; k += Threads) {
        const int cluster    = top[k >> 8], slot = k & 255;
        const std::int64_t at = static_cast<std::int64_t>(cluster) * 256 + slot;
        out[static_cast<std::int64_t>(n) * 512 + k] = novel[at] != 0 ? ids[at] : -1;
    }
}

// Templated on DSpine2RowFormat: kills 32 P12 ABI calls in Q8/BF16, caches x[:, n] once in SMEM, and streams
// 1 chunk at a time so register usage drops from 146 (1 blk/SM) to ~40 (4-6 blk/SM).
template <DSpine2RowFormat Fmt>
__global__ void __launch_bounds__(Threads, 4) row_dots_kernel(
    DSpine2TableRows rows, const std::int32_t* ids, std::int64_t stride, int m,
    const bf16* x, float* __restrict__ out, std::int64_t out_stride) {
    pdl::enter();
    constexpr int Chunks = H / 8 / 32; // 8
    __shared__ __align__(16) float x_smem[H];
    const int n    = static_cast<int>(blockIdx.x);
    const int t    = static_cast<int>(threadIdx.x);
    const int warp = t >> 5, lane = t & 31;
    // Cooperative 16B load of x[:, n] into SMEM once per CTA (replaces 8 redundant warp reloads from DRAM).
    {
        float xv[8];
        ld8(x + static_cast<std::int64_t>(n) * H + 8 * t, xv);
        *reinterpret_cast<float4*>(x_smem + 8 * t)     = make_float4(xv[0], xv[1], xv[2], xv[3]);
        *reinterpret_cast<float4*>(x_smem + 8 * t + 4) = make_float4(xv[4], xv[5], xv[6], xv[7]);
    }
    __syncthreads();
    const int i = static_cast<int>(blockIdx.y) * (Threads / 32) + warp;
    if (i >= m) return;
    const int id = ids[static_cast<std::int64_t>(n) * stride + i];
    float sum    = 0.0F;
    if (id >= 0) {
#pragma unroll
        for (int j = 0; j < Chunks; ++j) {
            const int c = lane + 32 * j;
            float rv[8];
            table_chunk_fmt<Fmt>(rows, id, c, rv);
            const float4 x0 = *reinterpret_cast<const float4*>(x_smem + 8 * c);
            const float4 x1 = *reinterpret_cast<const float4*>(x_smem + 8 * c + 4);
            sum += rv[0] * x0.x + rv[1] * x0.y + rv[2] * x0.z + rv[3] * x0.w +
                   rv[4] * x1.x + rv[5] * x1.y + rv[6] * x1.z + rv[7] * x1.w;
        }
        sum = warp_sum(sum);
    }
    if (lane == 0) out[static_cast<std::int64_t>(n) * out_stride + i] = id >= 0 ? sum : -CUDART_INF_F;
}

// Single-pass bridge softmax at 512 threads (100% GB10 occupancy vs 66.7% at 1024t):
// reads core (2x ld8 = 16 elements/thread) and dynamic (1 element/thread) ONCE into registers,
// computes expf ONCE, and multiplies by 1/sum (1 reciprocal vs 8,704 divisions).
__global__ void __launch_bounds__(512, 2) bridge_softmax_kernel(
    const bf16* core, const float* dynamic, const float* __restrict__ raw_inv_temp, int hop,
    bf16* __restrict__ p_core, bf16* __restrict__ p_dynamic) {
    pdl::enter();
    constexpr int Block = 512;
    __shared__ float shared[Block / 32];
    const int n      = static_cast<int>(blockIdx.x), t = static_cast<int>(threadIdx.x);
    const float beta = 0.5F + 11.5F * sigmoid(raw_inv_temp[hop]);
    const bf16* c    = core + static_cast<std::int64_t>(n) * 8192;
    const float* dy  = dynamic + static_cast<std::int64_t>(n) * 512;

    float v0[8], v1[8];
    ld8(c + 8 * t, v0);
    ld8(c + 4096 + 8 * t, v1);
    const float dy_raw = dy[t];
    const bool dy_live = dy_raw != -CUDART_INF_F;
    const float dy_val = dy_live ? dy_raw * beta : -CUDART_INF_F;

    float m = dy_val;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        v0[k] *= beta;
        v1[k] *= beta;
        m = fmaxf(m, fmaxf(v0[k], v1[k]));
    }
    m = block_max<Block>(m, shared);

    float e_dy = dy_live ? expf(dy_val - m) : 0.0F;
    float sum  = e_dy;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        v0[k] = expf(v0[k] - m);
        v1[k] = expf(v1[k] - m);
        sum += v0[k] + v1[k];
    }
    const float inv_sum = 1.0F / block_sum<Block>(sum, shared);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        v0[k] *= inv_sum;
        v1[k] *= inv_sum;
    }
    st8(p_core + static_cast<std::int64_t>(n) * 8192 + 8 * t, v0);
    st8(p_core + static_cast<std::int64_t>(n) * 8192 + 4096 + 8 * t, v1);
    p_dynamic[static_cast<std::int64_t>(n) * 512 + t] = to_bf(dy_live ? e_dy * inv_sum : 0.0F);
}

constexpr int kEmbedChunks = 32;

template <DSpine2RowFormat Fmt>
__global__ void bridge_embed_partial_kernel(const bf16* p_dynamic, const std::int32_t* ids,
                                            DSpine2TableRows embed, float* __restrict__ partial, int senders) {
    pdl::enter();
    constexpr int Rows = 512 / kEmbedChunks;
    const int n = static_cast<int>(blockIdx.x), chunk = static_cast<int>(blockIdx.y), t = static_cast<int>(threadIdx.x);
    float acc[8] = {};
    for (int i = chunk * Rows; i < chunk * Rows + Rows; ++i) {
        const int id  = ids[static_cast<std::int64_t>(n) * 512 + i];
        const float p = ld(p_dynamic + static_cast<std::int64_t>(n) * 512 + i);
        if (id < 0 || p == 0.0F) continue;
        float v[8];
        table_chunk_fmt<Fmt>(embed, id, t, v);
#pragma unroll
        for (int k = 0; k < 8; ++k) acc[k] += p * v[k];
    }
    auto* out = reinterpret_cast<float4*>(partial + (static_cast<std::int64_t>(chunk) * senders + n) * H + 8 * t);
    out[0]    = make_float4(acc[0], acc[1], acc[2], acc[3]);
    out[1]    = make_float4(acc[4], acc[5], acc[6], acc[7]);
}

__global__ void bridge_embed_finish_kernel(const bf16* embedded, const bf16* core,
                                           const float* partial, int senders, int active_rows,
                                           bf16* __restrict__ e_in) {
    pdl::enter();
    const int b           = static_cast<int>(blockIdx.x), s = static_cast<int>(blockIdx.y);
    const int d           = static_cast<int>(blockIdx.z) * Threads + static_cast<int>(threadIdx.x);
    const std::int64_t at = (static_cast<std::int64_t>(b) * active_rows + s) * H + d;
    if (s == 0) {
        e_in[at] = embedded[static_cast<std::int64_t>(b) * H + d];
        return;
    }
    const int n = b * (active_rows - 1) + s - 1;
    float dyn   = 0.0F;
#pragma unroll
    for (int c = 0; c < kEmbedChunks; ++c) dyn += partial[(static_cast<std::int64_t>(c) * senders + n) * H + d];
    const float base = ld(core + static_cast<std::int64_t>(n) * H + d);
    e_in[at]         = to_bf(base + dyn);
}

// Constant S unroll keeps all local arrays scalarized in registers (zero local-memory spills).
__global__ void spine_kernel(const bf16* en_all, const bf16* hn_all,
                             const float* __restrict__ gate_biases, const float* __restrict__ rec_biases, int hop,
                             float* __restrict__ u, bf16* __restrict__ u_mod, bf16* __restrict__ steer_in,
                             int active_rows) {
    pdl::enter();
    __shared__ float qs[S][64];
    __shared__ float ks[S][64];
    __shared__ float vs[S][64];
    __shared__ float probs[S][S];
    const int b = static_cast<int>(blockIdx.x), h = static_cast<int>(blockIdx.y), e = static_cast<int>(threadIdx.x);
    const int d = h * 64 + e;
    float adj[S], gate[S], cx[S], previous[S];
    bf16 steer[S];
    const float gate_bias = gate_biases[hop * 512 + d];
    const float decay     = hop > 0 ? sigmoid(rec_biases[(hop - 1) * 512 + d]) : 0.0F;
#pragma unroll
    for (int i = 0; i < S; ++i) {
        if (i < active_rows) {
            const std::int64_t col = static_cast<std::int64_t>(b) * active_rows + i;
            qs[i][e]    = ld(hn_all + col * 1536 + d);
            ks[i][e]    = ld(en_all + col * 2560 + d);
            vs[i][e]    = ld(en_all + col * 2560 + 512 + d);
            adj[i]      = ld(en_all + col * 2560 + 1024 + d);
            gate[i]     = ld(hn_all + col * 1536 + 512 + d) + ld(en_all + col * 2560 + 1536 + d);
            cx[i]       = ld(hn_all + col * 1536 + 1024 + d);
            previous[i] = hop > 0 ? u[col * 512 + d] : 0.0F;
            steer[i]    = en_all[col * 2560 + 2048 + d];
        }
    }
    __syncthreads();
    if (e < active_rows * active_rows) {
        const int i = e / active_rows, j = e % active_rows;
        float score = -CUDART_INF_F;
        if (j <= i) {
            float dot = 0.0F;
            for (int q = 0; q < 64; ++q) dot += qs[i][q] * ks[j][q];
            const float slope = -0.25F * exp2f(static_cast<float>(h) / 7.0F);
            score             = dot * 0.125F + slope * static_cast<float>(i - j);
        }
        probs[i][j] = score;
    }
    __syncthreads();
    if (e < active_rows) {
        const int i = e;
        float m     = -CUDART_INF_F;
        for (int j = 0; j <= i; ++j) m = fmaxf(m, probs[i][j]);
        float sum = 0.0F;
        for (int j = 0; j <= i; ++j) sum += expf(probs[i][j] - m);
        const float inv_s = 1.0F / sum;
        for (int j = 0; j < active_rows; ++j) probs[i][j] = j <= i ? expf(probs[i][j] - m) * inv_s : 0.0F;
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < S; ++i) {
        if (i < active_rows) {
            const std::int64_t col = static_cast<std::int64_t>(b) * active_rows + i;
            float agg              = 0.0F;
            for (int j = 0; j <= i; ++j) agg += probs[i][j] * vs[j][e];
            const float g                  = sigmoid(gate[i] + gate_bias);
            const float msg                = g * (agg + adj[i]);
            const float value              = hop > 0 ? decay * previous[i] + msg : msg;
            u[col * 512 + d]               = value;
            u_mod[col * 512 + d]           = to_bf(value * (1.0F + tanhf(cx[i])));
            steer_in[col * 1024 + d]       = steer[i];
            steer_in[col * 1024 + 512 + d] = to_bf(value);
        }
    }
}

__global__ void bridge_write_kernel(const bf16* wproj, const float* __restrict__ write_scales, int hop,
                                    const bf16* ctx, std::int64_t ctx_stride, const bf16* __restrict__ norm,
                                    float eps, bf16* __restrict__ h, bf16* __restrict__ hn, int active_rows) {
    pdl::enter();
    __shared__ float shared[Threads / 32];
    const int column        = static_cast<int>(blockIdx.x), c = static_cast<int>(threadIdx.x);
    const int b             = column / active_rows;
    const std::int64_t base = static_cast<std::int64_t>(column) * H + 8 * c;
    float v[8], wp[8], cv[8], nw[8];
    ld8(h + base, v);
    ld8(wproj + base, wp);
    ld8(ctx + static_cast<std::int64_t>(b) * ctx_stride + 8 * c, cv);
    ld8(norm + 8 * c, nw);
    float sq = 0.0F;
#pragma unroll
    for (int k = 0; k < 8; ++k) sq += v[k] * v[k];
    const float scale = sqrtf(fmaxf(block_sum<Threads>(sq, shared) / H, 1e-30F)) * write_scales[hop];
    float sq2         = 0.0F;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const float x = bfr(bfr(v[k] + scale * wp[k]) + cv[k]);
        v[k]          = x;
        sq2 += x * x;
    }
    const float inv = rsqrtf(block_sum<Threads>(sq2, shared) / H + eps);
    st8(h + base, v);
#pragma unroll
    for (int k = 0; k < 8; ++k) v[k] = v[k] * inv * nw[k];
    st8(hn + base, v);
}

// ---- the tail corrector ---------------------------------------------------------------------------------------------

template <DSpine2RowFormat Fmt>
__global__ void gather_rows_kernel(DSpine2TableRows rows, const std::int32_t* ids, bf16* __restrict__ out) {
    pdl::enter();
    const int n  = static_cast<int>(blockIdx.x), c = static_cast<int>(threadIdx.x);
    const int id = ids[n];
    float v[8]   = {};
    if (id >= 0 && id < rows.rows) table_chunk_fmt<Fmt>(rows, id, c, v);
    st8(out + static_cast<std::int64_t>(n) * H + 8 * c, v);
}

// One-launch Q8 RowSplit row gather (replaces 16,384 D2D cudaMemcpyAsync calls in derive_dspine2_tables).
__global__ void gather_q8_rows_kernel(const std::byte* __restrict__ src_codes, const std::byte* __restrict__ src_scales,
                                      int row_pad, const std::int32_t* __restrict__ ids,
                                      std::byte* __restrict__ dst_codes, std::byte* __restrict__ dst_scales) {
    const int i            = static_cast<int>(blockIdx.x);
    const int t            = static_cast<int>(threadIdx.x);
    const std::int64_t row = ids[i];
    const int code_vecs    = row_pad / 16; // 2048 / 16 = 128
    if (t < code_vecs) {
        reinterpret_cast<uint4*>(dst_codes + static_cast<std::int64_t>(i) * row_pad)[t] =
            reinterpret_cast<const uint4*>(src_codes + row * row_pad)[t];
    }
    const int scale_bytes = row_pad / 16;      // 128 bytes
    const int scale_vecs  = scale_bytes / 16;  // 8 uint4s
    if (t < scale_vecs) {
        reinterpret_cast<uint4*>(dst_scales + static_cast<std::int64_t>(i) * scale_bytes)[t] =
            reinterpret_cast<const uint4*>(src_scales + row * scale_bytes)[t];
    }
}

__global__ void tail_input_kernel(DSpine2TailRows rows, const std::int32_t* tokens,
                                  const bf16* e_in, const float* u, int step, int active_rows,
                                  const bf16* __restrict__ innov_norm, const bf16* __restrict__ spine_norm,
                                  const bf16* __restrict__ embed_norm, const bf16* __restrict__ lm_norm, float eps,
                                  bf16* __restrict__ innov, bf16* __restrict__ gu_in) {
    pdl::enter();
    __shared__ float shared[Threads / 32];
    const int b            = static_cast<int>(blockIdx.x), part = static_cast<int>(blockIdx.y), c = static_cast<int>(threadIdx.x);
    const std::int64_t col = static_cast<std::int64_t>(b) * active_rows + step;
    const int count        = part == 1 ? 512 : H;
    const bool live        = 8 * c < count;
    const bf16* weight     = part == 0 ? innov_norm : part == 1 ? spine_norm : part == 2 ? embed_norm : lm_norm;
    float x[8] = {}, w[8] = {};
    if (live) {
        ld8(weight + 8 * c, w);
        if (part == 1) {
            const float4* p   = reinterpret_cast<const float4*>(u + col * 512 + 8 * c);
            const float4 a    = p[0], q = p[1];
            const float uv[8] = {a.x, a.y, a.z, a.w, q.x, q.y, q.z, q.w};
#pragma unroll
            for (int k = 0; k < 8; ++k) x[k] = bfr(uv[k]);
        } else {
            const bool head    = part == 3;
            const bool by_lane = head ? rows.head_by_lane : rows.embed_by_lane;
            DSpine2TableRows t = rows.embed;
            if (head) t = rows.head;
            table_chunk(t, by_lane ? b : tokens[b], c, x);
#pragma unroll
            for (int k = 0; k < 8; ++k) x[k] = bfr(x[k]);
            if (part == 0) {
                float in[8];
                ld8(e_in + col * H + 8 * c, in);
#pragma unroll
                for (int k = 0; k < 8; ++k) x[k] = bfr(x[k] - in[k]);
            }
        }
    }
    float sq = 0.0F;
#pragma unroll
    for (int k = 0; k < 8; ++k) sq += x[k] * x[k];
    const float inv = rsqrtf(block_sum<Threads>(sq, shared) / static_cast<float>(count) + eps);
    if (!live) return;
#pragma unroll
    for (int k = 0; k < 8; ++k) x[k] = x[k] * inv * w[k];
    bf16* out = part == 0   ? innov + static_cast<std::int64_t>(b) * 2560
                : part == 1 ? innov + static_cast<std::int64_t>(b) * 2560 + H
                            : gu_in + static_cast<std::int64_t>(b) * 3 * H + (part - 1) * H;
    st8(out + 8 * c, x);
}

__global__ void add_norm_kernel(const bf16* x, int x_step, int active_rows, const bf16* delta,
                                const bf16* __restrict__ norm, float eps, bf16* __restrict__ m, bf16* __restrict__ out,
                                std::int64_t out_stride) {
    pdl::enter();
    __shared__ float shared[Threads / 32];
    const int b             = static_cast<int>(blockIdx.x), c = static_cast<int>(threadIdx.x);
    const std::int64_t xcol = x_step >= 0 ? static_cast<std::int64_t>(b) * active_rows + x_step : b;
    float xv[8], dv[8], w[8];
    ld8(x + xcol * H + 8 * c, xv);
    ld8(delta + static_cast<std::int64_t>(b) * H + 8 * c, dv);
    ld8(norm + 8 * c, w);
    float sq = 0.0F;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        xv[k] = bfr(xv[k] + dv[k]);
        sq += xv[k] * xv[k];
    }
    const float inv = rsqrtf(block_sum<Threads>(sq, shared) / H + eps);
    st8(m + static_cast<std::int64_t>(b) * H + 8 * c, xv);
#pragma unroll
    for (int k = 0; k < 8; ++k) xv[k] = xv[k] * inv * w[k];
    st8(out + static_cast<std::int64_t>(b) * out_stride + 8 * c, xv);
}

// Single-barrier tail attention: computes all j = 0..step warp sums into SMEM, then ONE __syncthreads() (down from 14).
__global__ void tail_attention_kernel(const bf16* qkv, int step, float* __restrict__ cache,
                                      bf16* __restrict__ ao, int lanes) {
    pdl::enter();
    __shared__ float warp_dots[S][4];
    const int h             = static_cast<int>(blockIdx.x), b = static_cast<int>(blockIdx.y), d = static_cast<int>(threadIdx.x);
    const int warp          = d >> 5, lane = d & 31;
    const std::int64_t qcol = static_cast<std::int64_t>(b) * 3 * H;
    const int r             = h * 128 + d;
    float* kc               = cache + (static_cast<std::int64_t>(b) * S) * H;
    float* vc               = cache + (static_cast<std::int64_t>(lanes) * S + b * S) * H;
    const float q = ld(qkv + qcol + r), k = ld(qkv + qcol + H + r), v = ld(qkv + qcol + 2 * H + r);
    kc[static_cast<std::int64_t>(step) * H + r] = k;
    vc[static_cast<std::int64_t>(step) * H + r] = v;
    if (step == 0) {
        ao[static_cast<std::int64_t>(b) * H + r] = to_bf(v);
        return;
    }
    for (int j = 0; j <= step; ++j) {
        const float kj = j == step ? k : kc[static_cast<std::int64_t>(j) * H + r];
        const float ws = warp_sum(q * kj);
        if (lane == 0) warp_dots[j][warp] = ws;
    }
    __syncthreads();
    const float slope = -0.25F * exp2f(static_cast<float>(h) / 15.0F);
    float sc[S];
#pragma unroll
    for (int j = 0; j < S; ++j) sc[j] = -CUDART_INF_F;
    float m = -CUDART_INF_F;
#pragma unroll
    for (int j = 0; j < S; ++j) {
        if (j <= step) {
            const float dot = warp_dots[j][0] + warp_dots[j][1] + warp_dots[j][2] + warp_dots[j][3];
            sc[j]           = dot * rsqrtf(128.0F) + slope * static_cast<float>(step - j);
            m               = fmaxf(m, sc[j]);
        }
    }
    float sum = 0.0F, acc = 0.0F;
#pragma unroll
    for (int j = 0; j < S; ++j) {
        if (j <= step) {
            const float p  = expf(sc[j] - m);
            const float vj = j == step ? v : vc[static_cast<std::int64_t>(j) * H + r];
            sum += p;
            acc += p * vj;
        }
    }
    ao[static_cast<std::int64_t>(b) * H + r] = to_bf(acc / sum);
}

template <int PerLane>
__global__ void pick_kernel(const float* scores, const std::int32_t* candidates,
                            int step, int active_rows, int drafts_out, const SamplingConfig* configs,
                            const std::int32_t* frontiers, std::int32_t* __restrict__ drafts,
                            std::int32_t* __restrict__ out_candidates, float* __restrict__ q_out,
                            float* __restrict__ confidence, std::int32_t* __restrict__ current,
                            float* __restrict__ lattice) {
    pdl::enter();
    constexpr int C = kDSpine2Candidates;
    constexpr int K = 32 * PerLane;
    __shared__ float slot_score[C];
    __shared__ int slot_id[C];
    const int b              = static_cast<int>(blockIdx.x), lane = static_cast<int>(threadIdx.x);
    const float* sc          = scores + static_cast<std::int64_t>(b) * K;
    const std::int32_t* cand = candidates + (static_cast<std::int64_t>(b) * active_rows + step) * K;
    float v[PerLane];
    int ids[PerLane], rank[PerLane];
#pragma unroll
    for (int j = 0; j < PerLane; ++j) {
        const float x = sc[lane + 32 * j];
        v[j]          = x == x ? x : -CUDART_INF_F;
        ids[j]        = cand[lane + 32 * j];
        rank[j]       = 0;
    }
#pragma unroll
    for (int jo = 0; jo < PerLane; ++jo) {
        for (int src = 0; src < 32; ++src) {
            const float o = __shfl_sync(kFullWarpMask, v[jo], src);
            const int oc  = src + 32 * jo;
#pragma unroll
            for (int j = 0; j < PerLane; ++j) {
                const int c = lane + 32 * j;
                rank[j] += (o > v[j] || (o == v[j] && oc < c)) ? 1 : 0;
            }
        }
    }
#pragma unroll
    for (int j = 0; j < PerLane; ++j) {
        if (rank[j] < C) {
            slot_score[rank[j]] = v[j];
            slot_id[rank[j]]    = ids[j];
        }
    }
    __syncwarp();
    float edge                  = lane < C ? slot_score[lane] : -CUDART_INF_F;
    const int id                = lane < C ? slot_id[lane] : INT_MAX;
    const bool slot             = lane < C;
    const SamplingConfig config = configs[b];
    const int top_k             = config.top_k > 0 && config.top_k < C ? config.top_k : C;
    if (!(edge == edge)) edge = -CUDART_INF_F;
    const float maximum = warp_max(edge);
    int selected        = 0;
    float q             = 0.0F;
    const int position  = frontiers[b] + step;
    if (config.temperature <= 0.0F || maximum == -CUDART_INF_F) {
        selected = 0;
        q        = lane == 0 ? 1.0F : 0.0F;
    } else {
        const float temperature = config.temperature;
        const float logit_max   = maximum / temperature;
        const bool centred      = !isfinite(logit_max);
        const float weight      = !(slot && edge > -CUDART_INF_F) ? 0.0F
                                  : centred ? expf((edge - maximum) / temperature)
                                            : expf(edge / temperature - logit_max);
        const float p = weight / warp_sum(weight);
        int r         = 0;
        float before  = 0.0F, p_max = 0.0F;
        for (int d = 0; d < C; ++d) {
            const float other = __shfl_sync(kFullWarpMask, p, d);
            p_max             = fmaxf(p_max, other);
            if (other > p || (other == p && d < lane)) {
                ++r;
                before += other;
            }
        }
        bool keep = r < top_k && (config.top_p >= 1.0F || before <= config.top_p);
        if (config.min_p > 0.0F) keep = keep && p >= config.min_p * p_max;
        keep             = slot && p > 0.0F && (keep || r == 0);
        const float kept = keep ? p : 0.0F;
        q                = kept / warp_sum(kept);
        float cumulative = slot ? q : 0.0F;
#pragma unroll
        for (int offset = 1; offset < 32; offset *= 2) {
            const float previous = __shfl_up_sync(kFullWarpMask, cumulative, offset);
            if (lane >= offset) cumulative += previous;
        }
        const float total = __shfl_sync(kFullWarpMask, cumulative, C - 1);
        if (config.gumbel_max) {
            const float score      = keep && q > 0.0F ? sampling_gumbel_score(q, config.seed, position + 1, id) : -CUDART_INF_F;
            const float best       = warp_max(score);
            const unsigned winners = __ballot_sync(kFullWarpMask, keep && q > 0.0F && score == best);
            selected               = winners == 0 ? 0 : __ffs(winners) - 1;
        } else {
            float uniform = lane == 0 ? sampling_uniform(config.seed, position, kSamplePurposeDSpine2Proposal,
                                                         static_cast<unsigned>(step))
                                      : 0.0F;
            uniform                   = __shfl_sync(kFullWarpMask, uniform, 0);
            const float threshold     = uniform * total;
            const unsigned below      = __ballot_sync(kFullWarpMask, slot && cumulative <= threshold);
            const unsigned kept_slots = __ballot_sync(kFullWarpMask, keep);
            const int last            = kept_slots == 0 ? 0 : 31 - __clz(kept_slots);
            selected                  = min(__popc(below), last);
        }
    }
    const std::int64_t row = static_cast<std::int64_t>(b) * drafts_out + step;
    const int drawn        = __shfl_sync(kFullWarpMask, id, selected);
    if (step < drafts_out) {
        if (slot) {
            out_candidates[row * C + lane] = id;
            q_out[row * C + lane]          = q;
            if (lattice != nullptr) lattice[row * C + lane] = edge;
        }
        if (lane == 0) drafts[row] = drawn;
        if (confidence != nullptr) {
            const float w      = slot && edge > -CUDART_INF_F && maximum > -CUDART_INF_F ? expf(edge - maximum)
                                 : (slot && maximum == -CUDART_INF_F ? 1.0F : 0.0F);
            const float total  = warp_sum(w);
            const float picked = __shfl_sync(kFullWarpMask, w, selected);
            if (lane == 0) confidence[row] = picked / total;
        }
    }
    if (lane == 0) current[b] = drawn;
}

__global__ void transpose_kernel(const bf16* __restrict__ in, int rows, int cols, bf16* __restrict__ out) {
    __shared__ bf16 tile[32][33];
    const int c = static_cast<int>(blockIdx.x) * 32 + static_cast<int>(threadIdx.x);
    for (int i = 0; i < 32; i += 8) {
        const int r = static_cast<int>(blockIdx.y) * 32 + static_cast<int>(threadIdx.y) + i;
        if (r < rows && c < cols) tile[threadIdx.y + i][threadIdx.x] = in[static_cast<std::int64_t>(r) * cols + c];
    }
    __syncthreads();
    const int r2 = static_cast<int>(blockIdx.y) * 32 + static_cast<int>(threadIdx.x);
    for (int i = 0; i < 32; i += 8) {
        const int c2 = static_cast<int>(blockIdx.x) * 32 + static_cast<int>(threadIdx.y) + i;
        if (r2 < rows && c2 < cols) out[static_cast<std::int64_t>(c2) * rows + r2] = tile[threadIdx.x][threadIdx.y + i];
    }
}

__global__ void gather_ids_kernel(const std::int32_t* ids, int m, std::int64_t stride, int columns,
                                  std::int32_t* __restrict__ gather, std::int32_t* __restrict__ local) {
    pdl::enter();
    const int total = m * columns;
    for (int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); i < total;
         i += static_cast<int>(gridDim.x * blockDim.x)) {
        const int n  = i / m, r = i % m;
        const int id = ids[static_cast<std::int64_t>(n) * stride + r];
        gather[i]    = id >= 0 ? id : 0;
        local[i]     = id >= 0 ? i : -1;
    }
}

unsigned grid_for(std::int64_t total) {
    return static_cast<unsigned>(std::min<std::int64_t>((total + Threads - 1) / Threads, 4096));
}

const bf16* cbf(const Tensor& t) { return static_cast<const bf16*>(t.data); }
bf16* mbf(Tensor& t) { return static_cast<bf16*>(t.data); }
const std::int32_t* ci(const Tensor& t) { return static_cast<const std::int32_t*>(t.data); }
std::int32_t* mi(Tensor& t) { return static_cast<std::int32_t*>(t.data); }
const float* cf(const Tensor& t) { return static_cast<const float*>(t.data); }
float* mf(Tensor& t) { return static_cast<float*>(t.data); }

} // namespace

DSpine2TableRows dspine2_table_rows(const Weight& table) {
    DSpine2TableRows rows;
    if (table.qtype == QType::Q8_G32_FP16 && table.layout == QuantLayout::RowSplit && table.k == kDSpine2Hidden) {
        rows.values = table.qdata, rows.scales = table.scales, rows.format = DSpine2RowFormat::Q8;
        rows.rows = table.n, rows.row_pad = table.padded_shape[1];
        return rows;
    }
    if (table.qtype == QType::BF16_P12 && table.layout == QuantLayout::P12Rows && table.k == kDSpine2Hidden &&
        table.qdata != nullptr && table.qhigh != nullptr && table.scales != nullptr) {
        rows.values = table.qdata, rows.nibbles = table.qhigh, rows.scales = table.scales, rows.escapes = table.escapes;
        rows.format = DSpine2RowFormat::P12, rows.rows = table.n, rows.row_pad = kDSpine2Hidden;
        return rows;
    }
    const void* values = table.qdata != nullptr ? table.qdata : table.payload;
    if (table.qtype == QType::BF16 && table.layout == QuantLayout::Contiguous && values != nullptr &&
        table.shape[1] == kDSpine2Hidden) {
        rows.values = values, rows.rows = table.shape[0], rows.row_pad = kDSpine2Hidden;
        return rows;
    }
    throw std::invalid_argument(
        "DSpine2: a table it reads by token must be BF16, BF16_P12 or Q8_G32_FP16 RowSplit [V, 2048] (qtype " +
        std::to_string(static_cast<int>(table.qtype)) + ", layout " + std::to_string(static_cast<int>(table.layout)) +
        ", " + std::to_string(table.shape[0]) + " x " + std::to_string(table.shape[1]) + ", k " +
        std::to_string(table.k) + ")");
}

DSpine2TableRows dspine2_table_rows(const Tensor& table) {
    need(table.dtype == DType::BF16 && table.is_contiguous() && table.ne[0] == kDSpine2Hidden && table.ne[2] == 1,
         "dspine2_table_rows", "a BF16 table must be contiguous [2048, V]");
    DSpine2TableRows rows;
    rows.values = table.data, rows.rows = table.ne[1], rows.row_pad = kDSpine2Hidden;
    return rows;
}

void dspine2_store_context(const Tensor& features, const Tensor& positions, const Tensor& counts, const Tensor& slots,
                           const DSpine2Ring& ring, cudaStream_t stream) {
    constexpr const char* op = "dspine2_store_context";
    const std::int32_t W = features.ne[1], B = features.ne[2];
    need(features.dtype == DType::BF16 && features.ne[0] == F && W >= 1 && B >= 1 && features.is_contiguous() &&
             (reinterpret_cast<std::uintptr_t>(features.data) & 15U) == 0,
         op, "features must be 16-byte aligned BF16 [F, W, B]");
    need(is(positions, DType::I32, static_cast<std::int64_t>(W) * B) && is(counts, DType::I32, B) &&
             is(slots, DType::I32, B),
         op, "positions I32 [W, B], counts and slots I32 [B]");
    need(ring.k != nullptr && ring.v != nullptr && ring.capacity >= 3 && ring.padded_capacity >= ring.capacity, op,
         "the ring is invalid");
    launch(store_context_kernel, dim3(static_cast<unsigned>(W), static_cast<unsigned>(B)), Threads, 0, stream,
           cbf(features), ci(positions), ci(counts), ci(slots), ring, W);
}

void dspine2_gather_context(const DSpine2Ring& ring, const Tensor& frontiers, const Tensor& slots, Tensor& taps6,
                            Tensor& boundary, Tensor& valid, Tensor& index_q, Tensor& previous, cudaStream_t stream,
                            Tensor* h_prev) {
    constexpr const char* op = "dspine2_gather_context";
    const std::int32_t B     = lanes_of(frontiers, op);
    need(is(slots, DType::I32, B) && is(taps6, DType::BF16, 6LL * H * B) && is(boundary, DType::BF16, 6LL * H * B) &&
             is(valid, DType::I32, 3LL * B) &&
             is(index_q, DType::BF16, static_cast<std::int64_t>(kDSpine2QsaLayers) * kDSpine2IndexRows * B) &&
             is(previous, DType::I32, B) &&
             (h_prev == nullptr || is(*h_prev, DType::BF16, static_cast<std::int64_t>(H) * B)),
         op, "the outputs do not match the lanes");
    launch(gather_context_kernel, dim3(3, static_cast<unsigned>(B)), Threads, 0, stream, ring, ci(frontiers), ci(slots),
           mbf(taps6), mbf(boundary), mi(valid), mbf(index_q), mi(previous), h_prev != nullptr ? mbf(*h_prev) : nullptr, B);
}

void dspine2_norm_concat(const DSpine2NormSegment* segments, std::int32_t count, std::int32_t columns, float eps,
                         Tensor& out, cudaStream_t stream) {
    constexpr const char* op = "dspine2_norm_concat";
    need(count >= 1 && count <= 6 && columns >= 1, op, "1..6 segments over positive columns");
    std::int64_t rows = 0;
    for (int i = 0; i < count; ++i) rows += segments[i].rows;
    need(is(out, DType::BF16, rows * columns), op, "out must be BF16 [sum D, N]");
    DSpine2NormOutput outputs[6];
    std::int64_t offset = 0;
    for (int i = 0; i < count; ++i) {
        outputs[i] = {static_cast<bf16*>(out.data) + offset, rows};
        offset += segments[i].rows;
    }
    dspine2_norms(segments, outputs, count, columns, eps, stream);
}

void dspine2_norms(const DSpine2NormSegment* segments, const DSpine2NormOutput* outputs, std::int32_t count,
                   std::int32_t columns, float eps, cudaStream_t stream) {
    constexpr const char* op = "dspine2_norms";
    need(count >= 1 && count <= 6 && columns >= 1, op, "1..6 segments over positive columns");
    const auto aligned = [](const void* p, std::int64_t stride) {
        return (reinterpret_cast<std::uintptr_t>(p) & 15U) == 0 && stride % 8 == 0;
    };
    NormSegments s{};
    for (int i = 0; i < count; ++i) {
        const DSpine2NormSegment& g = segments[i];
        need(g.x != nullptr && g.weight != nullptr && g.rows > 0 && g.rows % 8 == 0 && g.rows <= 8 * Threads &&
                 g.stride >= g.rows && aligned(g.x, g.stride) && aligned(g.weight, 0) && outputs[i].out != nullptr &&
                 outputs[i].stride >= g.rows && aligned(outputs[i].out, outputs[i].stride),
             op, "a segment is invalid (rows a multiple of 8 up to 2048; 16-byte aligned columns)");
        s.s[i]   = g;
        s.out[i] = outputs[i];
    }
    s.count = count, s.eps = eps;
    launch(norm_concat_kernel, dim3(static_cast<unsigned>(columns), static_cast<unsigned>(count)), Threads, 0, stream, s);
}

void dspine2_silu_regroup(const Tensor& x, std::int32_t groups, Tensor& out, cudaStream_t stream) {
    constexpr const char* op = "dspine2_silu_regroup";
    need(groups >= 1 && x.dtype == DType::BF16 && x.is_contiguous() && x.ne[0] % groups == 0 && x.ne[2] == 1 &&
             x.numel() <= INT_MAX,
         op, "x must be BF16 [G D, N]");
    const std::int32_t rows = x.ne[0] / groups, N = x.ne[1];
    need(is(out, DType::BF16, x.numel()), op, "out must be BF16 [D, N, G]");
    launch(silu_regroup_kernel, grid_for(x.numel()), Threads, 0, stream, cbf(x), rows, N, groups, mbf(out));
}

void dspine2_context(const Tensor& taps6, const Tensor& base, const Tensor& fusion, const Tensor& norm, float eps,
                     Tensor& out, cudaStream_t stream) {
    constexpr const char* op = "dspine2_context";
    const std::int32_t B     = taps6.ne[1];
    need(is(taps6, DType::BF16, 6LL * H * B) && is(base, DType::BF16, static_cast<std::int64_t>(H) * B) &&
             is(fusion, DType::FP32, 30) && is(norm, DType::BF16, H) && is(out, DType::BF16, 5LL * H * B),
         op, "taps6 [6H, B], base [H, B], fusion FP32 [5, 6], norm [H], out [H, B, 5]");
    launch(context_kernel, dim3(static_cast<unsigned>(B), 5), Threads, 0, stream, cbf(taps6), cbf(base), cf(fusion),
           cbf(norm), eps, mbf(out), B);
}

void dspine2_init_block(const Tensor& embedded, const Tensor& mtp_delta, const Tensor& tail_delta,
                        const Tensor& slot_embed, const Tensor& ctx0, const Tensor& norm, float eps, Tensor& h,
                        Tensor& hn, cudaStream_t stream) {
    constexpr const char* op = "dspine2_init_block";
    const std::int32_t B     = embedded.ne[1];
    const std::int64_t col   = static_cast<std::int64_t>(H) * B;
    const std::int32_t active_rows = h.ne[1];
    need(active_rows >= 1 && active_rows <= S && is(embedded, DType::BF16, col) && is(mtp_delta, DType::BF16, col) &&
             is(tail_delta, DType::BF16, 6 * col) && is(slot_embed, DType::BF16, 6LL * H) &&
             ctx0.dtype == DType::BF16 && ctx0.data != nullptr && is(norm, DType::BF16, H) &&
             is(h, DType::BF16, active_rows * col) && is(hn, DType::BF16, active_rows * col),
         op, "the block's inputs and outputs do not match the lanes");
    launch(init_block_kernel, dim3(static_cast<unsigned>(B), static_cast<unsigned>(active_rows)), Threads, 0, stream,
           cbf(embedded), cbf(mtp_delta), cbf(tail_delta), cbf(slot_embed), cbf(ctx0), cbf(norm), eps, mbf(h), mbf(hn),
           B, active_rows);
}

void dspine2_conv_prepare(const Tensor& x, const Tensor& coef, const Tensor& base, const Tensor* steer, Tensor& out,
                          Tensor* q, Tensor* kv, cudaStream_t stream, std::int32_t block_rows,
                          const void* boundary_src, std::int32_t boundary_cols) {
    constexpr const char* op = "dspine2_conv_prepare";
    const std::int32_t R     = x.ne[1];
    need(block_rows >= 1 && block_rows <= S && R % block_rows == 0 &&
             is(x, DType::BF16, static_cast<std::int64_t>(H) * R) && is(coef, DType::BF16, 512LL * R) &&
             is(base, DType::BF16, 4LL * H) && out.dtype == DType::BF16 && out.data != nullptr &&
             out.numel() >= static_cast<std::int64_t>(H) * (R + boundary_cols) &&
             (boundary_cols == 0 || boundary_src != nullptr),
         op, "x [H, R_act*B], coef [512, R_act*B], base [2, 2, H], out [H, >= R_act*B + boundary]");
    need((steer == nullptr) == (q == nullptr) && (q == nullptr) == (kv == nullptr), op, "steer, q and kv go together");
    launch(conv_prepare_kernel, static_cast<unsigned>(R + boundary_cols), Threads, 0, stream, cbf(x), cbf(coef),
           cbf(base), steer != nullptr ? cbf(*steer) : nullptr, mbf(out), q != nullptr ? mbf(*q) : nullptr,
           kv != nullptr ? mbf(*kv) : nullptr, block_rows, R, static_cast<const bf16*>(boundary_src));
}

void dspine2_conv_finish(const Tensor& x, const Tensor& coef, const Tensor& base, Tensor& residual, const Tensor* norm,
                         float eps, Tensor* out, cudaStream_t stream, std::int32_t block_rows) {
    constexpr const char* op = "dspine2_conv_finish";
    const std::int32_t R     = x.ne[1];
    need(block_rows >= 1 && block_rows <= S && R % block_rows == 0 &&
             is(x, DType::BF16, static_cast<std::int64_t>(H) * R) && is(coef, DType::BF16, 512LL * R) &&
             is(base, DType::BF16, 4LL * H) && is(residual, DType::BF16, static_cast<std::int64_t>(H) * R) &&
             (norm == nullptr) == (out == nullptr),
         op, "x and residual [H, R_act*B], coef [512, R_act*B], base [2, 2, H]; norm and out together");
    launch(conv_finish_kernel, static_cast<unsigned>(R), Threads, 0, stream, cbf(x), cbf(coef), cbf(base),
           mbf(residual), norm != nullptr ? cbf(*norm) : nullptr, eps, out != nullptr ? mbf(*out) : nullptr, block_rows);
}

void dspine2_qsa_prepare(const Tensor& query, const Tensor& key_value, const Tensor& frontiers, const Tensor& q_norm,
                         const Tensor& k_norm, const Tensor& q_scale, float eps, Tensor& q_out, Tensor& k_out,
                         cudaStream_t stream) {
    constexpr const char* op = "dspine2_qsa_prepare";
    const std::int32_t B     = lanes_of(frontiers, op);
    const std::int32_t R     = query.ne[1];
    need(R >= B && R % B == 0 && (R / B) <= S, op, "invalid lane/block row geometry");
    const std::int32_t active_rows = R / B;
    need(query.dtype == DType::BF16 && query.ne[0] >= 8192 && query.is_contiguous() &&
             is(key_value, DType::BF16, 1024LL * R) && is(q_norm, DType::BF16, 256) && is(k_norm, DType::BF16, 256) &&
             is(q_scale, DType::BF16, 4096) && is(q_out, DType::BF16, 4096LL * R) && is(k_out, DType::BF16, 512LL * R),
         op, "query [>= 8192, R_act*B], key_value [1024, R_act*B], q_out [256, 16, R_act*B], k_out [256, 2, R_act*B]");
    launch(qsa_prepare_kernel, dim3(static_cast<unsigned>(R), 18), Threads, 0, stream, cbf(query), query.ne[0],
           cbf(key_value), ci(frontiers), cbf(q_norm), cbf(k_norm), cbf(q_scale), eps, mbf(q_out), mbf(k_out),
           active_rows);
}

void dspine2_qsa_positions(const Tensor& selected, const Tensor& counts, const Tensor& frontiers, Tensor& positions,
                           Tensor& lengths, cudaStream_t stream) {
    constexpr const char* op = "dspine2_qsa_positions";
    const std::int32_t B     = lanes_of(frontiers, op);
    need(is(selected, DType::I32, 512LL * B) && is(counts, DType::I32, B) &&
             is(positions, DType::I32, static_cast<std::int64_t>(kDSpine2Selected) * B) && is(lengths, DType::I32, B),
         op, "selected I32 [512, B], counts [B], positions [2048, B], lengths [B]");
    launch(qsa_positions_kernel, static_cast<unsigned>(B), Threads, 0, stream, ci(selected), ci(counts), ci(frontiers),
           mi(positions), mi(lengths));
}

void dspine2_clsm_latent(const Tensor& gates, std::int32_t h_row, const Tensor& stats, const Tensor& s_down,
                         const Tensor& bias, Tensor& lat, cudaStream_t stream) {
    constexpr const char* op = "dspine2_clsm_latent";
    const std::int32_t R     = stats.ne[1];
    need(is(stats, DType::FP32, 32LL * R) && gates.dtype == DType::BF16 && gates.ne[1] >= R && gates.is_contiguous() &&
             h_row >= 0 && h_row + 128 <= gates.ne[0] && is(s_down, DType::FP32, 128 * 32) && is(bias, DType::FP32, 128) &&
             is(lat, DType::BF16, 128LL * R),
         op, "gates [P, >= R_act*B], stats FP32 [32, R_act*B], s_down FP32 [128, 32], bias [128], lat [128, R_act*B]");
    launch(clsm_latent_kernel, static_cast<unsigned>(R), 128, 0, stream, cbf(gates), gates.ne[0], h_row, cf(stats),
           cf(s_down), cf(bias), mbf(lat));
}

void dspine2_clsm_apply(const Tensor& go, const Tensor& dyn, const Tensor& base_scale, Tensor& ao, cudaStream_t stream) {
    constexpr const char* op = "dspine2_clsm_apply";
    need(ao.ne[0] == H && is(go, DType::BF16, ao.numel()) && is(dyn, DType::BF16, ao.numel()) &&
             is(base_scale, DType::FP32, H) && is(ao, DType::BF16, ao.numel()),
         op, "go, dyn and ao BF16 [H, R_act*B], base_scale FP32 [H]");
    const std::int32_t cols = static_cast<std::int32_t>(ao.numel() / H);
    launch(clsm_apply_kernel, static_cast<unsigned>(cols), Threads, 0, stream, cbf(go), cbf(dyn), cf(base_scale), mbf(ao));
}

void dspine2_silu_mul_halves(const Tensor& x, Tensor& out, cudaStream_t stream) {
    constexpr const char* op = "dspine2_silu_mul_halves";
    need(x.dtype == DType::BF16 && x.is_contiguous() && x.ne[0] % 2 == 0 && x.ne[2] == 1, op, "x must be BF16 [2D, N]");
    const std::int32_t rows = x.ne[0] / 2;
    need(is(out, DType::BF16, static_cast<std::int64_t>(rows) * x.ne[1]) && out.numel() <= INT_MAX, op,
         "out must be BF16 [D, N]");
    launch(silu_mul_halves_kernel, grid_for(out.numel()), Threads, 0, stream, cbf(x), rows,
           static_cast<int>(out.numel()), mbf(out));
}

void dspine2_add(const Tensor& a, const Tensor& b, Tensor& x, cudaStream_t stream) {
    need(is(a, DType::BF16, x.numel()) && is(b, DType::BF16, x.numel()) && is(x, DType::BF16, x.numel()), "dspine2_add",
         "a, b and x must be same-sized BF16");
    const bool aligned8 = x.numel() % 8 == 0 && x.numel() / 8 <= INT_MAX &&
                          ((reinterpret_cast<std::uintptr_t>(a.data) | reinterpret_cast<std::uintptr_t>(b.data) |
                            reinterpret_cast<std::uintptr_t>(x.data)) &
                           15U) == 0;
    if (aligned8) {
        const int vec = static_cast<int>(x.numel() / 8);
        launch(elementwise_add8_kernel, grid_for(vec), Threads, 0, stream, cbf(a), cbf(b), mbf(x), vec);
    } else {
        launch(elementwise_add_kernel, grid_for(x.numel()), Threads, 0, stream, cbf(a), cbf(b), mbf(x), x.numel());
    }
}

void dspine2_norm_senders(const Tensor& x, const Tensor& weight, float eps, Tensor& out, cudaStream_t stream,
                          std::int32_t block_rows) {
    constexpr const char* op = "dspine2_norm_senders";
    const std::int32_t R     = x.ne[1];
    need(block_rows >= 2 && block_rows <= S && R % block_rows == 0 &&
             is(x, DType::BF16, static_cast<std::int64_t>(H) * R) && is(weight, DType::BF16, H) &&
             is(out, DType::BF16, static_cast<std::int64_t>(H) * (R / block_rows) * (block_rows - 1)),
         op, "x [H, R_act*B], out [H, (R_act-1)*B]");
    launch(norm_senders_kernel, static_cast<unsigned>(R / block_rows * (block_rows - 1)), Threads, 0, stream, cbf(x),
           cbf(weight), eps, mbf(out), block_rows);
}

void dspine2_bridge_clusters(const Tensor& router_logits, const Tensor& cluster_ids, const Tensor& cluster_novel,
                             Tensor& dynamic_ids, cudaStream_t stream) {
    constexpr const char* op = "dspine2_bridge_clusters";
    const std::int32_t N     = router_logits.ne[1];
    need(is(router_logits, DType::BF16, 1024LL * N) && is(cluster_ids, DType::I32, 1024 * 256) &&
             is(cluster_novel, DType::I32, 1024 * 256) && is(dynamic_ids, DType::I32, 512LL * N),
         op, "router logits BF16 [1024, N], cluster tables I32 [1024, 256], out I32 [512, N]");
    launch(bridge_clusters_kernel, static_cast<unsigned>(N), Threads, 0, stream, cbf(router_logits), ci(cluster_ids),
           ci(cluster_novel), mi(dynamic_ids));
}

void dspine2_row_dots(const DSpine2TableRows& rows, const Tensor& ids, std::int32_t m, std::int64_t ids_stride,
                      const Tensor& x, Tensor& out, std::int64_t out_stride, cudaStream_t stream) {
    constexpr const char* op = "dspine2_row_dots";
    const std::int32_t N     = x.ne[1];
    need(rows.values != nullptr && m >= 1 && is(x, DType::BF16, static_cast<std::int64_t>(H) * N) &&
             (reinterpret_cast<std::uintptr_t>(x.data) & 15U) == 0 && ids.dtype == DType::I32 && ids.data != nullptr &&
             out.dtype == DType::FP32 && out.data != nullptr && ids_stride >= m && out_stride >= m,
         op, "ids I32 [M, N] and out FP32 [M, N] at their column strides, x BF16 [H, N]");
    const dim3 grid(static_cast<unsigned>(N), static_cast<unsigned>((m + 7) / 8));
    switch (rows.format) {
    case DSpine2RowFormat::Q8:
        launch(row_dots_kernel<DSpine2RowFormat::Q8>, grid, Threads, 0, stream, rows, ci(ids), ids_stride, m, cbf(x),
               mf(out), out_stride);
        break;
    case DSpine2RowFormat::P12:
        launch(row_dots_kernel<DSpine2RowFormat::P12>, grid, Threads, 0, stream, rows, ci(ids), ids_stride, m, cbf(x),
               mf(out), out_stride);
        break;
    default:
        launch(row_dots_kernel<DSpine2RowFormat::Bf16>, grid, Threads, 0, stream, rows, ci(ids), ids_stride, m, cbf(x),
               mf(out), out_stride);
        break;
    }
}

void dspine2_bridge_softmax(const Tensor& core_logits, const Tensor& dynamic_logits, const Tensor& raw_inv_temp,
                            std::int32_t hop, Tensor& p_core, Tensor& p_dynamic, cudaStream_t stream) {
    constexpr const char* op = "dspine2_bridge_softmax";
    const std::int32_t N     = core_logits.ne[1];
    need(hop >= 0 && hop < 4 && is(core_logits, DType::BF16, 8192LL * N) && is(dynamic_logits, DType::FP32, 512LL * N) &&
             is(raw_inv_temp, DType::FP32, 4) && is(p_core, DType::BF16, 8192LL * N) &&
             is(p_dynamic, DType::BF16, 512LL * N),
         op, "core BF16 [8192, N], dynamic FP32 [512, N], raw_inv_temp FP32 [4]");
    launch(bridge_softmax_kernel, static_cast<unsigned>(N), 512, 0, stream, cbf(core_logits), cf(dynamic_logits),
           cf(raw_inv_temp), hop, mbf(p_core), mbf(p_dynamic));
}

std::size_t dspine2_bridge_embed_scratch_bytes(std::int32_t lanes) {
    return static_cast<std::size_t>(kEmbedChunks) * H * 6 * lanes * 4;
}

void dspine2_bridge_embed(const Tensor& embedded, const Tensor& core, const Tensor& p_dynamic, const Tensor& dynamic_ids,
                          const DSpine2TableRows& embed, void* scratch, Tensor& e_in, cudaStream_t stream) {
    constexpr const char* op   = "dspine2_bridge_embed";
    const std::int32_t B       = embedded.ne[1];
    const std::int32_t active_rows = e_in.ne[1];
    const std::int32_t senders = (active_rows - 1) * B;
    need(active_rows >= 2 && active_rows <= S && scratch != nullptr && embed.values != nullptr &&
             is(embedded, DType::BF16, static_cast<std::int64_t>(H) * B) &&
             is(core, DType::BF16, static_cast<std::int64_t>(H) * senders) &&
             is(p_dynamic, DType::BF16, 512LL * senders) && is(dynamic_ids, DType::I32, 512LL * senders) &&
             is(e_in, DType::BF16, static_cast<std::int64_t>(H) * active_rows * B),
         op, "embedded [H, B], core [H, (R_act-1)B], p_dynamic and ids [512, (R_act-1)B], e_in [H, R_act, B]");
    auto* partial = static_cast<float*>(scratch);
    need(embed.row_pad % 32 == 0, op, "the embedding's rows must be padded to 32 values");
    const dim3 pgrid(static_cast<unsigned>(senders), kEmbedChunks);
    switch (embed.format) {
    case DSpine2RowFormat::Q8:
        launch(bridge_embed_partial_kernel<DSpine2RowFormat::Q8>, pgrid, Threads, 0, stream, cbf(p_dynamic),
               ci(dynamic_ids), embed, partial, senders);
        break;
    case DSpine2RowFormat::P12:
        launch(bridge_embed_partial_kernel<DSpine2RowFormat::P12>, pgrid, Threads, 0, stream, cbf(p_dynamic),
               ci(dynamic_ids), embed, partial, senders);
        break;
    default:
        launch(bridge_embed_partial_kernel<DSpine2RowFormat::Bf16>, pgrid, Threads, 0, stream, cbf(p_dynamic),
               ci(dynamic_ids), embed, partial, senders);
        break;
    }
    launch(bridge_embed_finish_kernel, dim3(static_cast<unsigned>(B), static_cast<unsigned>(active_rows), H / Threads),
           Threads, 0, stream, cbf(embedded), cbf(core), partial, senders, active_rows, mbf(e_in));
}

void dspine2_spine(const Tensor& en_all, const Tensor& hn_all, const Tensor& gate_biases, const Tensor& rec_biases,
                   std::int32_t hop, Tensor& u, Tensor& u_mod, Tensor& steer_in, cudaStream_t stream,
                   std::int32_t block_rows) {
    constexpr const char* op = "dspine2_spine";
    const std::int32_t R     = en_all.ne[1];
    need(block_rows >= 1 && block_rows <= S && R % block_rows == 0 && hop >= 0 && hop < 4 &&
             is(en_all, DType::BF16, 2560LL * R) && is(hn_all, DType::BF16, 1536LL * R) &&
             is(gate_biases, DType::FP32, 4 * 512) && is(rec_biases, DType::FP32, 3 * 512) &&
             is(u, DType::FP32, 512LL * R) && is(u_mod, DType::BF16, 512LL * R) &&
             is(steer_in, DType::BF16, 1024LL * R),
         op, "en_all [2560, R_act*B], hn_all [1536, R_act*B], u FP32 [512, R_act*B]");
    launch(spine_kernel, dim3(static_cast<unsigned>(R / block_rows), 8), 64, 0, stream, cbf(en_all), cbf(hn_all),
           cf(gate_biases), cf(rec_biases), hop, mf(u), mbf(u_mod), mbf(steer_in), block_rows);
}

void dspine2_bridge_write(const Tensor& wproj, const Tensor& write_scales, std::int32_t hop, const Tensor& ctx,
                          std::int64_t ctx_stride, const Tensor& norm, float eps, Tensor& h, Tensor& hn,
                          cudaStream_t stream, std::int32_t block_rows) {
    constexpr const char* op = "dspine2_bridge_write";
    const std::int32_t R     = h.ne[1];
    need(block_rows >= 1 && block_rows <= S && R % block_rows == 0 && hop >= 0 && hop < 4 &&
             is(wproj, DType::BF16, static_cast<std::int64_t>(H) * R) && is(write_scales, DType::FP32, 4) &&
             ctx.dtype == DType::BF16 && ctx.data != nullptr && ctx_stride >= H && is(norm, DType::BF16, H) &&
             is(h, DType::BF16, static_cast<std::int64_t>(H) * R) &&
             is(hn, DType::BF16, static_cast<std::int64_t>(H) * R),
         op, "wproj, h, hn [H, R_act*B], ctx [H, B] at its stride");
    launch(bridge_write_kernel, static_cast<unsigned>(R), Threads, 0, stream, cbf(wproj), cf(write_scales), hop,
           cbf(ctx), ctx_stride, cbf(norm), eps, mbf(h), mbf(hn), block_rows);
}

void dspine2_gather_ids(const Tensor& ids, std::int32_t m, std::int64_t ids_stride, std::int32_t columns,
                        Tensor& gather, Tensor& local, cudaStream_t stream) {
    const std::int64_t total = static_cast<std::int64_t>(m) * columns;
    need(m >= 1 && columns >= 1 && ids_stride >= m && ids.dtype == DType::I32 && ids.data != nullptr &&
             is(gather, DType::I32, total) && is(local, DType::I32, total),
         "dspine2_gather_ids", "ids I32 [M, N] at its column stride, gather and local I32 [M N]");
    launch(gather_ids_kernel, grid_for(total), Threads, 0, stream, ci(ids), m, ids_stride, columns, mi(gather), mi(local));
}

void dspine2_gather_rows(const DSpine2TableRows& rows, const Tensor& ids, Tensor& out, cudaStream_t stream) {
    const auto N = static_cast<std::int32_t>(ids.numel());
    need(rows.values != nullptr && ids.dtype == DType::I32 && N >= 1 && is(out, DType::BF16, static_cast<std::int64_t>(H) * N),
         "dspine2_gather_rows", "ids I32 [N], out BF16 [H, N]");
    switch (rows.format) {
    case DSpine2RowFormat::Q8:
        launch(gather_rows_kernel<DSpine2RowFormat::Q8>, static_cast<unsigned>(N), Threads, 0, stream, rows, ci(ids), mbf(out));
        break;
    case DSpine2RowFormat::P12:
        launch(gather_rows_kernel<DSpine2RowFormat::P12>, static_cast<unsigned>(N), Threads, 0, stream, rows, ci(ids), mbf(out));
        break;
    default:
        launch(gather_rows_kernel<DSpine2RowFormat::Bf16>, static_cast<unsigned>(N), Threads, 0, stream, rows, ci(ids), mbf(out));
        break;
    }
}

void dspine2_gather_q8_rows(const DSpine2TableRows& rows, const Tensor& ids, void* codes_out, void* scales_out,
                            cudaStream_t stream) {
    constexpr const char* op = "dspine2_gather_q8_rows";
    const auto N             = static_cast<std::int32_t>(ids.numel());
    need(rows.format == DSpine2RowFormat::Q8 && rows.values != nullptr && rows.scales != nullptr &&
             rows.row_pad > 0 && rows.row_pad % 128 == 0 && ids.dtype == DType::I32 && ids.data != nullptr &&
             N >= 1 && codes_out != nullptr && scales_out != nullptr,
         op, "Q8 RowSplit table (row_pad % 128 == 0), I32 ids [N], and device outputs");
    gather_q8_rows_kernel<<<static_cast<unsigned>(N), 128, 0, stream>>>(
        static_cast<const std::byte*>(rows.values), static_cast<const std::byte*>(rows.scales), rows.row_pad, ci(ids),
        static_cast<std::byte*>(codes_out), static_cast<std::byte*>(scales_out));
    CUDA_CHECK(cudaGetLastError());
}

void dspine2_tail_input(const DSpine2TailRows& rows, const Tensor& tokens, const Tensor& e_in, const Tensor& u,
                        std::int32_t step, const Tensor& innov_norm, const Tensor& spine_norm,
                        const Tensor& embed_norm, const Tensor& lm_norm, float eps, Tensor& innov, Tensor& gu_in,
                        cudaStream_t stream) {
    constexpr const char* op = "dspine2_tail_input";
    const auto B             = static_cast<std::int32_t>(tokens.numel());
    const std::int64_t col   = static_cast<std::int64_t>(H) * B;
    const std::int32_t active_rows = e_in.ne[1] / B;
    const auto table_ok            = [&](const DSpine2TableRows& t, bool by_lane) {
        return t.values != nullptr && t.row_pad >= H && (!by_lane || t.rows >= B);
    };
    need(B >= 1 && active_rows >= 1 && active_rows <= S && e_in.ne[1] == active_rows * B &&
             tokens.dtype == DType::I32 && tokens.data != nullptr && table_ok(rows.embed, rows.embed_by_lane) &&
             table_ok(rows.head, rows.head_by_lane),
         op, "tokens I32 [B] and the embedding's and head's rows (a lane's row each when gathered)");
    need(step >= 0 && step < active_rows && is(e_in, DType::BF16, active_rows * col) &&
             is(u, DType::FP32, 512LL * active_rows * B) && is(innov_norm, DType::BF16, H) &&
             is(spine_norm, DType::BF16, 512) && is(embed_norm, DType::BF16, H) && is(lm_norm, DType::BF16, H) &&
             is(innov, DType::BF16, 2560LL * B) && is(gu_in, DType::BF16, 3 * col),
         op, "the step's inputs and outputs do not match the lanes");
    launch(tail_input_kernel, dim3(static_cast<unsigned>(B), 4), Threads, 0, stream, rows, ci(tokens), cbf(e_in), cf(u),
           step, active_rows, cbf(innov_norm), cbf(spine_norm), cbf(embed_norm), cbf(lm_norm), eps, mbf(innov),
           mbf(gu_in));
}

void dspine2_add_norm(const Tensor& x, std::int32_t x_step, const Tensor& delta, const Tensor& norm, float eps,
                      Tensor& m, Tensor& out, std::int64_t out_stride, cudaStream_t stream) {
    constexpr const char* op = "dspine2_add_norm";
    const std::int32_t B     = delta.ne[1];
    const std::int64_t col   = static_cast<std::int64_t>(H) * B;
    const std::int32_t active_rows = x_step >= 0 ? x.ne[1] / B : 1;
    need(is(delta, DType::BF16, col) && is(m, DType::BF16, col) && is(norm, DType::BF16, H) &&
             active_rows >= 1 && active_rows <= S &&
             is(x, DType::BF16, x_step >= 0 ? active_rows * col : col) && x_step < active_rows &&
             out.dtype == DType::BF16 && out_stride >= H && out.numel() >= (B - 1) * out_stride + H,
         op, "x [H, R_act*B] or [H, B], delta and m [H, B], out [H, B] at its stride");
    launch(add_norm_kernel, static_cast<unsigned>(B), Threads, 0, stream, cbf(x), x_step, active_rows, cbf(delta),
           cbf(norm), eps, mbf(m), mbf(out), out_stride);
}

void dspine2_tail_attention(const Tensor& qkv, std::int32_t step, Tensor& cache, Tensor& ao, cudaStream_t stream) {
    constexpr const char* op = "dspine2_tail_attention";
    const std::int32_t B     = qkv.ne[1];
    need(step >= 0 && step < S && is(qkv, DType::BF16, 3LL * H * B) && is(cache, DType::FP32, 2LL * H * S * B) &&
             is(ao, DType::BF16, static_cast<std::int64_t>(H) * B),
         op, "qkv [3H, B], cache FP32 [2, H, 7, B], ao [H, B]");
    launch(tail_attention_kernel, dim3(16, static_cast<unsigned>(B)), 128, 0, stream, cbf(qkv), step, mf(cache), mbf(ao),
           B);
}

void dspine2_pick(const Tensor& scores, const Tensor& candidates, std::int32_t step, std::int32_t drafts_out,
                  const SamplingConfig* configs, const Tensor& frontiers, Tensor& drafts, Tensor& out_candidates,
                  Tensor& q, Tensor* confidence, Tensor& current, cudaStream_t stream, Tensor* lattice) {
    constexpr const char* op       = "dspine2_pick";
    const std::int32_t B           = lanes_of(frontiers, op);
    const std::int32_t K           = scores.ne[0];
    const std::int32_t active_rows = candidates.ne[1] / B;
    constexpr std::int32_t C       = kDSpine2Candidates;
    need((K == 64 || K == 128 || K == 256) && active_rows >= 1 && active_rows <= S &&
             is(scores, DType::FP32, static_cast<std::int64_t>(K) * B) &&
             is(candidates, DType::I32, static_cast<std::int64_t>(K) * active_rows * B) && configs != nullptr &&
             step >= 0 && step < active_rows && drafts_out >= 1 && drafts_out <= S &&
             is(drafts, DType::I32, static_cast<std::int64_t>(drafts_out) * B) &&
             is(out_candidates, DType::I32, static_cast<std::int64_t>(C) * drafts_out * B) &&
             is(q, DType::FP32, static_cast<std::int64_t>(C) * drafts_out * B) && is(current, DType::I32, B) &&
             (confidence == nullptr || is(*confidence, DType::FP32, static_cast<std::int64_t>(drafts_out) * B)) &&
             (lattice == nullptr || is(*lattice, DType::FP32, static_cast<std::int64_t>(C) * drafts_out * B)),
         op, "scores FP32 [K, B], candidates I32 [K, R_act*B], drafts [K_out, B], 16-candidate planes [16, K_out, B]");
    const auto kernel = K == 64 ? pick_kernel<2> : (K == 128 ? pick_kernel<4> : pick_kernel<8>);
    launch(kernel, static_cast<unsigned>(B), 32, 0, stream, cf(scores), ci(candidates), step, active_rows, drafts_out,
           configs, ci(frontiers), mi(drafts), mi(out_candidates), mf(q),
           confidence != nullptr ? mf(*confidence) : nullptr, mi(current),
           lattice != nullptr ? mf(*lattice) : nullptr);
}

void dspine2_transpose(const Tensor& in, Tensor& out, cudaStream_t stream) {
    const std::int32_t cols = in.ne[0], rows = in.ne[1];
    need(is(in, DType::BF16, in.numel()) && is(out, DType::BF16, in.numel()) && in.ne[2] == 1 && out.ne[0] == rows &&
             out.ne[1] == cols,
         "dspine2_transpose", "in BF16 [C, R] (C fastest), out [R, C]");
    transpose_kernel<<<dim3(static_cast<unsigned>((cols + 31) / 32), static_cast<unsigned>((rows + 31) / 32)), dim3(32, 8),
                       0, stream>>>(cbf(in), rows, cols, mbf(out));
    CUDA_CHECK(cudaGetLastError());
}

} // namespace infernix::ops
