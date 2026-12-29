// The DSpine2 drafter's readers of the target's state (include/infernix/ops/dspine2.h): the QSA reader's attention
// over the target's paged K/V, the GDN reader over its recurrent states, and the head's top-K candidates.

#include "ops/dspine2/dspine2_common.cuh"
#include "ops/common/fp_codec.cuh"
#include "ops/common/mma.cuh"
#include "ops/kv_cache/bf16p_codec.cuh"
#include "ops/kv_cache/hadamard_d256.cuh"

#include <climits>
#include <cmath>
#include <type_traits>

namespace infernix::ops {
namespace {

using namespace dspine2_detail;
using namespace dspine2_host;

constexpr int S = kDSpine2Rows;

// ---- async copy helpers ------------------------------------------------------------------------------------------------

__device__ __forceinline__ void cp_async16(void* smem, const void* global) {
    const auto s = static_cast<unsigned>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(global) : "memory");
}

__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }

template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}

// ---- the QSA reader ----------------------------------------------------------------------------------------------------
//
// Split attention over the target's keys: one CTA per (split, KV head, lane) covers ALL 8 Q heads of its
// KV head (kQGroup = 8 -> 2x fewer KV DRAM reads & decodes vs kQGroup = 4) and executes both Q @ K^T and P @ V
// on BF16->FP32 Tensor Cores (mma.sync.aligned.m16n8k16) with register-direct K/V dequantization and 2-stage
// cp.async pipelining.
//
// Grid (kSplits = 24, 2, B) = 48 * B CTAs -> exact 1.00 / 2.00 / 4.00 / 8.00 waves on GB10's 48 SMs
// (2 blocks/SM for MaxS = 4 [44 KiB SMEM]; full 48-SM wave for c = 1 [MaxS = 7]).

constexpr int kSplits      = 24;
constexpr int kQGroup      = 8;
constexpr int kTile        = 16;
constexpr int kDim         = 256;
constexpr int kAttnThreads = 256;

struct alignas(16) Partial {
    float o[S][kDim];
    float m[8];
    float l[8];
};

template <KvCacheStorage St>
struct KvMeta;

template <>
struct KvMeta<KvCacheStorage::BFloat16> {
    static constexpr bool kRotK = false, kRotV = false, kPacked = false;
    static constexpr int kKBytes = 2 * kDim, kVBytes = 2 * kDim;
    static constexpr int kKScales = 1, kVScales = 1;
    static constexpr bool kRawKScale = false, kRawVScale = false;
    static constexpr bool kFp16KScale = false, kFp16VScale = false;
    static constexpr int kStages = 1;
};

template <>
struct KvMeta<KvCacheStorage::Bf16Packed> : KvMeta<KvCacheStorage::BFloat16> {
    static constexpr bool kPacked = true;
};

template <>
struct KvMeta<KvCacheStorage::Int8Group64> {
    static constexpr bool kRotK = true, kRotV = false, kPacked = false;
    static constexpr int kKBytes = kDim, kVBytes = kDim;
    static constexpr int kKScales = 4, kVScales = 4;
    static constexpr bool kRawKScale = false, kRawVScale = false;
    static constexpr bool kFp16KScale = true, kFp16VScale = true;
    static constexpr int kStages = 2;
};

template <>
struct KvMeta<KvCacheStorage::Fp8E4M3Row256> {
    static constexpr bool kRotK = true, kRotV = false, kPacked = false;
    static constexpr int kKBytes = kDim, kVBytes = kDim;
    static constexpr int kKScales = 1, kVScales = 1;
    static constexpr bool kRawKScale = false, kRawVScale = false;
    static constexpr bool kFp16KScale = true, kFp16VScale = true;
    static constexpr int kStages = 2;
};

template <>
struct KvMeta<KvCacheStorage::Nvfp4Group16> {
    static constexpr bool kRotK = true, kRotV = true, kPacked = false;
    static constexpr int kKBytes = kDim / 2, kVBytes = kDim / 2;
    static constexpr int kKScales = 16, kVScales = 16;
    static constexpr bool kRawKScale = true, kRawVScale = true;
    static constexpr int kStages = 2;
};

template <>
struct KvMeta<KvCacheStorage::Fp8KeyNvfp4Value> {
    static constexpr bool kRotK = true, kRotV = true, kPacked = false;
    static constexpr int kKBytes = kDim, kVBytes = kDim / 2;
    static constexpr int kKScales = 1, kVScales = 16;
    static constexpr bool kRawKScale = false, kRawVScale = true;
    static constexpr bool kFp16KScale = true;
    static constexpr int kStages = 2;
};

__device__ __forceinline__ unsigned pack_f162(float x, float y) {
    const __half2 h = __floats2half2_rn(x, y);
    return *reinterpret_cast<const unsigned*>(&h);
}

template <KvCacheStorage St>
__device__ __forceinline__ float decode_val1(const unsigned char* row, const float* fscale,
                                             const unsigned char* rscale, int d) {
    if constexpr (St == KvCacheStorage::Nvfp4Group16 || St == KvCacheStorage::Fp8KeyNvfp4Value) {
        const float2 pair = e2m1x2_to_float2(row[d >> 1]);
        return ((d & 1) ? pair.y : pair.x) * e4m3_to_float(rscale[d >> 4]);
    } else if constexpr (St == KvCacheStorage::Int8Group64) {
        return static_cast<float>(reinterpret_cast<const std::int8_t*>(row)[d]) * fscale[d >> 6];
    } else if constexpr (St == KvCacheStorage::Fp8E4M3Row256) {
        return e4m3_to_float(row[d]) * fscale[0];
    } else {
        return __half2float(reinterpret_cast<const __half*>(row)[d]);
    }
}

template <KvCacheStorage St, int MaxS>
struct alignas(16) QsaSplitSmem {
    using M     = KvMeta<St>;
    using QElem = std::conditional_t<M::kRotK, __half, bf16>;
    static constexpr int kStages = M::kStages;
    static constexpr int kMqPad  = (MaxS <= 4) ? 32 : 64;
    static constexpr int kNWarps = (MaxS <= 4) ? 4 : 2;
    static constexpr int kKS     = M::kKScales;
    static constexpr int kVS     = M::kVScales;

    alignas(16) QElem q_smem[kMqPad][kDim]; // XOR-swizzled on 16B (8-elem) chunks; FP16 when rotated, BF16 raw
    alignas(16) unsigned char ks[kStages][kTile * M::kKBytes];
    alignas(16) unsigned char vs[kStages][kTile * M::kVBytes];
    alignas(16) float scores_part[kNWarps][kMqPad][kTile];
    alignas(16) __half p_f16[kMqPad][20]; // 10-bit FP16 softmax weights, 40B stride -> 0 bank conflicts
    alignas(16) float kscale_f[kStages][kTile][M::kRawKScale ? 1 : kKS];
    alignas(16) float vscale_f[kStages][kTile][M::kRawVScale ? 1 : kVS];
    alignas(16) unsigned char kscale_raw[kStages][kTile][M::kRawKScale ? 16 : 1];
    alignas(16) unsigned char vscale_raw[kStages][kTile][M::kRawVScale ? 16 : 1];
    float q_row_scale[M::kRotK ? kMqPad : 1];
    float m_run[kMqPad];
    float l_run[kMqPad];
    float alpha[kMqPad];
    std::int64_t rows_idx[kStages][kTile];
};

template <KvCacheStorage St, int MaxS>
__global__ void __launch_bounds__(kAttnThreads, 2) qsa_split_kernel(
    const void* k_pages, const void* v_pages, const void* k_scales,
    const void* v_scales, const bf16* q, int kv_heads, int active_rows,
    const std::int32_t* tables, int table_stride, const std::int32_t* table_rows,
    const std::int32_t* positions, const std::int32_t* lengths, Partial* __restrict__ partials) {
    pdl::enter();
    using M    = KvMeta<St>;
    using Smem = QsaSplitSmem<St, MaxS>;
    constexpr int Stages  = M::kStages;
    constexpr int KS      = M::kKScales;
    constexpr int VS      = M::kVScales;
    constexpr int kMqPad  = Smem::kMqPad;
    constexpr int kNWarps = Smem::kNWarps;
    constexpr int kKPerNw = kDim / kNWarps;       // 64 for MaxS=4, 128 for MaxS=7
    constexpr int kNTiles = (kDim / kNWarps) / 8; // 8 n8-tiles (64 cols) for MaxS=4, 16 (128 cols) for MaxS=7

    extern __shared__ __align__(16) unsigned char smem_raw[];
    auto& smem = *reinterpret_cast<Smem*>(smem_raw);

    const int split    = static_cast<int>(blockIdx.x);
    const int g        = static_cast<int>(blockIdx.y); // 0..1 -> 1 KV head = 8 Q heads per CTA
    const int b        = static_cast<int>(blockIdx.z);
    const int h_base   = g * kQGroup;
    const int t        = static_cast<int>(threadIdx.x);
    const int warp     = t >> 5, lane = t & 31;
    const int group    = lane >> 2, t4 = lane & 3;
    const int m_warp   = warp / kNWarps;
    const int n_warp   = warp % kNWarps;
    const int m_base   = m_warp * 16;
    const int n_base   = n_warp * (kDim / kNWarps);
    const int active_q = kQGroup * active_rows;

    const int length    = lengths[b];
    const int per_split = length > 0 ? (length + kSplits - 1) / kSplits : 1;
    const int first     = split * per_split;
    if (first >= length) {
        if (t < active_q) {
            const int qh = t / active_rows, s = t % active_rows;
            Partial* out = partials + (static_cast<std::int64_t>(b) * 16 + h_base + qh) * kSplits + split;
            out->m[s]    = -CUDART_INF_F;
            out->l[s]    = 0.0F;
        }
        return;
    }
    const int last      = min(first + per_split, length);
    const int num_tiles = (last - first + kTile - 1) / kTile;

    // Load (and Hadamard-rotate into 10-bit FP16 when quantized) all kQGroup * active_rows queries into swizzled SMEM.
    for (int r = warp; r < kMqPad; r += kAttnThreads / 32) {
        if (r < active_q) {
            const int qh      = r / active_rows;
            const int s       = r % active_rows;
            const int h       = h_base + qh;
            const bf16* q_row = q + ((static_cast<std::int64_t>(b) * active_rows + s) * 16 + h) * kDim;
            if constexpr (M::kRotK) {
                float qv[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) qv[i] = __bfloat162float(q_row[lane + 32 * i]);
                normalized_hadamard_d256_inplace(qv, lane);
                float amax = 0.0F;
#pragma unroll
                for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(qv[i]));
                amax = warp_max(amax);
                const float rscale = amax > 64.0F ? (amax * (1.0F / 64.0F)) : 1.0F;
                const float inv_rs = amax > 64.0F ? (64.0F / amax) : 1.0F;
                if (lane == 0) smem.q_row_scale[r] = rscale;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int d = lane + 32 * i;
                    smem.q_smem[r][(((d >> 3) ^ (r & 7)) << 3) | (d & 7)] = __float2half_rn(qv[i] * inv_rs);
                }
            } else {
                const uint4 w = reinterpret_cast<const uint4*>(q_row)[lane];
                reinterpret_cast<uint4*>(smem.q_smem[r])[lane ^ (r & 7)] = w;
            }
        } else {
            reinterpret_cast<uint4*>(smem.q_smem[r])[lane] = make_uint4(0U, 0U, 0U, 0U);
            if constexpr (M::kRotK) {
                if (lane == 0) smem.q_row_scale[r] = 1.0F;
            }
        }
    }
    if (t < kMqPad) {
        smem.m_run[t] = -CUDART_INF_F;
        smem.l_run[t] = 0.0F;
    }

    float acc[kNTiles][4];
#pragma unroll
    for (int nt = 0; nt < kNTiles; ++nt) {
        acc[nt][0] = 0.0F; acc[nt][1] = 0.0F; acc[nt][2] = 0.0F; acc[nt][3] = 0.0F;
    }

    const std::int32_t* table = tables + static_cast<std::int64_t>(table_rows[b]) * table_stride;
    const std::int32_t* pos_b = positions + static_cast<std::int64_t>(b) * kDSpine2Selected;

    const auto prepare_rows = [&](int tile, int stage) {
        const int base = first + tile * kTile;
        const int n    = min(kTile, last - base);
        if (t < n) {
            const int pos           = pos_b[base + t];
            const int page          = table[pos >> 6];
            smem.rows_idx[stage][t] = (static_cast<std::int64_t>(page) * kv_heads + g) * 64 + (pos & 63);
        }
    };

    const auto issue_tile = [&](int tile, int stage) {
        const int base = first + tile * kTile;
        const int n    = min(kTile, last - base);
        if constexpr (M::kPacked) {
            for (int j = warp; j < n; j += kAttnThreads / 32) {
                const std::int64_t row = smem.rows_idx[stage][j];
                const auto* kr         = static_cast<const unsigned char*>(k_pages) + row * kBf16pRowBytes;
                const auto* vr         = static_cast<const unsigned char*>(v_pages) + row * kBf16pRowBytes;
                const uint2 kside      = reinterpret_cast<const uint2*>(k_scales)[row];
                const uint2 vside      = reinterpret_cast<const uint2*>(v_scales)[row];
                reinterpret_cast<uint4*>(smem.ks[stage] + j * M::kKBytes)[lane] =
                    bf16p_decode_regs(reinterpret_cast<const uint2*>(kr)[lane],
                                      reinterpret_cast<const unsigned*>(kr + kBf16pNibbles)[lane], kside, lane);
                reinterpret_cast<uint4*>(smem.vs[stage] + j * M::kVBytes)[lane] =
                    bf16p_decode_regs_f16(reinterpret_cast<const uint2*>(vr)[lane],
                                          reinterpret_cast<const unsigned*>(vr + kBf16pNibbles)[lane], vside, lane);
            }
        } else {
            constexpr int KC = M::kKBytes / 16, VC = M::kVBytes / 16;
            if constexpr (KC == VC) {
                for (int e = t; e < n * KC; e += kAttnThreads) {
                    const int j = e / KC, c = e % KC;
                    const std::int64_t row = smem.rows_idx[stage][j];
                    cp_async16(smem.ks[stage] + j * M::kKBytes + 16 * c,
                               static_cast<const unsigned char*>(k_pages) + row * M::kKBytes + 16 * c);
                    cp_async16(smem.vs[stage] + j * M::kVBytes + 16 * c,
                               static_cast<const unsigned char*>(v_pages) + row * M::kVBytes + 16 * c);
                }
            } else {
                for (int e = t; e < n * (KC + VC); e += kAttnThreads) {
                    const int j    = e / (KC + VC), r = e % (KC + VC);
                    const bool key = r < KC;
                    const int c    = key ? r : r - KC;
                    const std::int64_t row = smem.rows_idx[stage][j];
                    if (key) {
                        cp_async16(smem.ks[stage] + j * M::kKBytes + 16 * c,
                                   static_cast<const unsigned char*>(k_pages) + row * M::kKBytes + 16 * c);
                    } else {
                        cp_async16(smem.vs[stage] + j * M::kVBytes + 16 * c,
                                   static_cast<const unsigned char*>(v_pages) + row * M::kVBytes + 16 * c);
                    }
                }
            }
            if constexpr (M::kRawKScale) {
                if (t < n) {
                    const std::int64_t row = smem.rows_idx[stage][t];
                    cp_async16(smem.kscale_raw[stage][t], static_cast<const unsigned char*>(k_scales) + row * 16);
                }
            } else if constexpr (M::kFp16KScale) {
                for (int e = t; e < n * KS; e += kAttnThreads) {
                    const int j = e / KS, r = e % KS;
                    const std::int64_t row     = smem.rows_idx[stage][j];
                    smem.kscale_f[stage][j][r] = __half2float(reinterpret_cast<const __half*>(k_scales)[row * KS + r]);
                }
            }
            if constexpr (M::kRawVScale) {
                if (t < n) {
                    const std::int64_t row = smem.rows_idx[stage][t];
                    cp_async16(smem.vscale_raw[stage][t], static_cast<const unsigned char*>(v_scales) + row * 16);
                }
            } else if constexpr (M::kFp16VScale) {
                for (int e = t; e < n * VS; e += kAttnThreads) {
                    const int j = e / VS, r = e % VS;
                    const std::int64_t row     = smem.rows_idx[stage][j];
                    smem.vscale_f[stage][j][r] = __half2float(reinterpret_cast<const __half*>(v_scales)[row * VS + r]);
                }
            }
            cp_async_commit();
        }
    };

    prepare_rows(0, 0);
    __syncthreads();
    issue_tile(0, 0);

    const int ld_r    = m_base + (lane & 15);
    const int k_start = n_warp * kKPerNw;

    for (int tile = 0; tile < num_tiles; ++tile) {
        const int cur  = Stages == 2 ? (tile & 1) : 0;
        const int nxt  = Stages == 2 ? (cur ^ 1) : 0;
        const int base = first + tile * kTile;
        const int n    = min(kTile, last - base);

        if constexpr (Stages == 2) {
            if (tile + 1 < num_tiles) {
                prepare_rows(tile + 1, nxt);
                __syncthreads();
                issue_tile(tile + 1, nxt);
                cp_async_wait<1>();
            } else {
                cp_async_wait<0>();
            }
            __syncthreads();
        } else {
            if constexpr (!M::kPacked) { cp_async_wait<0>(); }
            __syncthreads();
        }

        // GEMM 1: S = (Q @ K^T) / 16 via Tensor Cores (10-bit mma_f16 for quantized KV, mma_bf16 for BF16 KV).
#pragma unroll 1
        for (int jt = 0; jt < 2; ++jt) {
            const int j_base          = jt * 8;
            const int j_key           = j_base + group;
            const int j0              = j_base + 2 * t4;
            const int j1              = j0 + 1;
            const unsigned char* krow = smem.ks[cur] + j_key * M::kKBytes;
            float s0 = 0.0F, s1 = 0.0F, s2 = 0.0F, s3 = 0.0F;

            if constexpr (St == KvCacheStorage::Int8Group64) {
#pragma unroll
                for (int g64 = 0; g64 < kKPerNw / 64; ++g64) {
                    const int k64 = k_start + g64 * 64;
                    float g0 = 0.0F, g1 = 0.0F, g2 = 0.0F, g3 = 0.0F;
#pragma unroll
                    for (int k16 = 0; k16 < 64; k16 += 16) {
                        const int k_abs  = k64 + k16;
                        const int ld_c16 = (k_abs >> 3) + (lane >> 4);
                        const unsigned q_addr =
                            static_cast<unsigned>(__cvta_generic_to_shared(&smem.q_smem[ld_r][(ld_c16 ^ (ld_r & 7)) << 3]));
                        unsigned a0, a1, a2, a3;
                        ldmatrix_x4(a0, a1, a2, a3, q_addr);
                        unsigned b0 = 0U, b1 = 0U;
                        if (j_key < n) {
                            const int d0   = k_abs + 2 * t4, d1 = d0 + 8;
                            const auto* q8 = reinterpret_cast<const std::int8_t*>(krow);
                            b0             = pack_f162(static_cast<float>(q8[d0]), static_cast<float>(q8[d0 + 1]));
                            b1             = pack_f162(static_cast<float>(q8[d1]), static_cast<float>(q8[d1 + 1]));
                        }
                        mma_f16(g0, g1, g2, g3, a0, a1, a2, a3, b0, b1);
                    }
                    const int kg    = k64 >> 6;
                    const float sc0 = (j0 < n) ? smem.kscale_f[cur][j0][kg] * (1.0F / 16.0F) : 0.0F;
                    const float sc1 = (j1 < n) ? smem.kscale_f[cur][j1][kg] * (1.0F / 16.0F) : 0.0F;
                    s0 += g0 * sc0; s2 += g2 * sc0;
                    s1 += g1 * sc1; s3 += g3 * sc1;
                }
            } else {
#pragma unroll
                for (int k16 = 0; k16 < kKPerNw; k16 += 16) {
                    const int k_abs  = k_start + k16;
                    const int ld_c16 = (k_abs >> 3) + (lane >> 4);
                    const unsigned q_addr =
                        static_cast<unsigned>(__cvta_generic_to_shared(&smem.q_smem[ld_r][(ld_c16 ^ (ld_r & 7)) << 3]));
                    unsigned a0, a1, a2, a3;
                    ldmatrix_x4(a0, a1, a2, a3, q_addr);
                    unsigned b0 = 0U, b1 = 0U;
                    if (j_key < n) {
                        const int d0 = k_abs + 2 * t4, d1 = d0 + 8;
                        if constexpr (St == KvCacheStorage::Nvfp4Group16) {
                            const float sc  = e4m3_to_float(smem.kscale_raw[cur][j_key][k_abs >> 4]);
                            const float2 p0 = e2m1x2_to_float2(krow[d0 >> 1]);
                            const float2 p1 = e2m1x2_to_float2(krow[d1 >> 1]);
                            b0              = pack_f162(p0.x * sc, p0.y * sc);
                            b1              = pack_f162(p1.x * sc, p1.y * sc);
                        } else if constexpr (St == KvCacheStorage::Fp8E4M3Row256 ||
                                             St == KvCacheStorage::Fp8KeyNvfp4Value) {
                            const float2 p0 = e4m3x2_to_float2(*reinterpret_cast<const std::uint16_t*>(krow + d0));
                            const float2 p1 = e4m3x2_to_float2(*reinterpret_cast<const std::uint16_t*>(krow + d1));
                            b0              = pack_f162(p0.x, p0.y);
                            b1              = pack_f162(p1.x, p1.y);
                        } else {
                            b0 = *reinterpret_cast<const unsigned*>(krow + d0 * 2);
                            b1 = *reinterpret_cast<const unsigned*>(krow + d1 * 2);
                        }
                    }
                    if constexpr (M::kRotK) {
                        mma_f16(s0, s1, s2, s3, a0, a1, a2, a3, b0, b1);
                    } else {
                        mma_bf16(s0, s1, s2, s3, a0, a1, a2, a3, b0, b1);
                    }
                }
                if constexpr (St == KvCacheStorage::Fp8E4M3Row256 || St == KvCacheStorage::Fp8KeyNvfp4Value) {
                    const float sc0 = (j0 < n) ? smem.kscale_f[cur][j0][0] * (1.0F / 16.0F) : 0.0F;
                    const float sc1 = (j1 < n) ? smem.kscale_f[cur][j1][0] * (1.0F / 16.0F) : 0.0F;
                    s0 *= sc0; s2 *= sc0;
                    s1 *= sc1; s3 *= sc1;
                } else {
                    s0 *= (1.0F / 16.0F); s1 *= (1.0F / 16.0F);
                    s2 *= (1.0F / 16.0F); s3 *= (1.0F / 16.0F);
                }
            }
            smem.scores_part[n_warp][m_base + group][j0]     = s0;
            smem.scores_part[n_warp][m_base + group][j1]     = s1;
            smem.scores_part[n_warp][m_base + group + 8][j0] = s2;
            smem.scores_part[n_warp][m_base + group + 8][j1] = s3;
        }
        __syncthreads();

        // Online softmax over kTile = 16 keys: 16 half-warps of 16 lanes cover all kMqPad rows -> 10-bit FP16 p_f16.
        const int hw = t >> 4, hl = t & 15;
        for (int r = hw; r < kMqPad; r += kAttnThreads / 16) {
            if (r < active_q) {
                float score = -CUDART_INF_F;
                if (hl < n) {
                    score = 0.0F;
#pragma unroll
                    for (int nw = 0; nw < kNWarps; ++nw) score += smem.scores_part[nw][r][hl];
                    if constexpr (M::kRotK) score *= smem.q_row_scale[r];
                }
                float row_m = score;
#pragma unroll
                for (int offset = 8; offset > 0; offset >>= 1) {
                    row_m = fmaxf(row_m, __shfl_xor_sync(kFullWarpMask, row_m, offset));
                }
                const float run   = smem.m_run[r];
                const float m     = fmaxf(run, row_m);
                const float a     = run == -CUDART_INF_F ? 0.0F : expf(run - m);
                const float p     = hl < n ? expf(score - m) : 0.0F;
                smem.p_f16[r][hl] = __float2half_rn(p);
                float p_sum       = p;
#pragma unroll
                for (int offset = 8; offset > 0; offset >>= 1) {
                    p_sum += __shfl_xor_sync(kFullWarpMask, p_sum, offset);
                }
                if (hl == 0) {
                    smem.m_run[r] = m;
                    smem.l_run[r] = smem.l_run[r] * a + p_sum;
                    smem.alpha[r] = a;
                }
            } else {
                smem.p_f16[r][hl] = __float2half_rn(0.0F);
                if (hl == 0) smem.alpha[r] = 0.0F;
            }
        }
        __syncthreads();

        // GEMM 2: O = alpha * O + P @ V via 10-bit FP16->FP32 Tensor Cores (mma_f16).
        const float a0 = smem.alpha[m_base + group];
        const float a1 = smem.alpha[m_base + group + 8];
#pragma unroll
        for (int nt = 0; nt < kNTiles; ++nt) {
            acc[nt][0] *= a0; acc[nt][1] *= a0;
            acc[nt][2] *= a1; acc[nt][3] *= a1;
        }
        const unsigned pa0 = *reinterpret_cast<const unsigned*>(&smem.p_f16[m_base + group][2 * t4]);
        const unsigned pa1 = *reinterpret_cast<const unsigned*>(&smem.p_f16[m_base + group + 8][2 * t4]);
        const unsigned pa2 = *reinterpret_cast<const unsigned*>(&smem.p_f16[m_base + group][2 * t4 + 8]);
        const unsigned pa3 = *reinterpret_cast<const unsigned*>(&smem.p_f16[m_base + group + 8][2 * t4 + 8]);
        const int k0 = 2 * t4, k1 = k0 + 1, k2 = k0 + 8, k3 = k0 + 9;
#pragma unroll
        for (int nt = 0; nt < kNTiles; ++nt) {
            const int col = n_base + nt * 8 + group;
            unsigned b0, b1;
            if constexpr (St == KvCacheStorage::BFloat16 || St == KvCacheStorage::Bf16Packed) {
                const __half h0 = (k0 < n) ? reinterpret_cast<const __half*>(smem.vs[cur] + k0 * M::kVBytes)[col]
                                           : __float2half(0.0F);
                const __half h1 = (k1 < n) ? reinterpret_cast<const __half*>(smem.vs[cur] + k1 * M::kVBytes)[col]
                                           : __float2half(0.0F);
                const __half h2 = (k2 < n) ? reinterpret_cast<const __half*>(smem.vs[cur] + k2 * M::kVBytes)[col]
                                           : __float2half(0.0F);
                const __half h3 = (k3 < n) ? reinterpret_cast<const __half*>(smem.vs[cur] + k3 * M::kVBytes)[col]
                                           : __float2half(0.0F);
                const __half2 p0 = __halves2half2(h0, h1);
                const __half2 p1 = __halves2half2(h2, h3);
                b0               = *reinterpret_cast<const unsigned*>(&p0);
                b1               = *reinterpret_cast<const unsigned*>(&p1);
            } else {
                const float v0 = (k0 < n) ? decode_val1<St>(smem.vs[cur] + k0 * M::kVBytes, smem.vscale_f[cur][k0],
                                                            smem.vscale_raw[cur][k0], col)
                                          : 0.0F;
                const float v1 = (k1 < n) ? decode_val1<St>(smem.vs[cur] + k1 * M::kVBytes, smem.vscale_f[cur][k1],
                                                            smem.vscale_raw[cur][k1], col)
                                          : 0.0F;
                const float v2 = (k2 < n) ? decode_val1<St>(smem.vs[cur] + k2 * M::kVBytes, smem.vscale_f[cur][k2],
                                                            smem.vscale_raw[cur][k2], col)
                                          : 0.0F;
                const float v3 = (k3 < n) ? decode_val1<St>(smem.vs[cur] + k3 * M::kVBytes, smem.vscale_f[cur][k3],
                                                            smem.vscale_raw[cur][k3], col)
                                          : 0.0F;
                b0 = pack_f162(v0, v1);
                b1 = pack_f162(v2, v3);
            }
            mma_f16(acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3], pa0, pa1, pa2, pa3, b0, b1);
        }
        __syncthreads();
        if constexpr (Stages == 1) {
            if (tile + 1 < num_tiles) {
                prepare_rows(tile + 1, 0);
                __syncthreads();
                issue_tile(tile + 1, 0);
            }
        }
    }

    // Write register-resident O accumulators directly to partials (coalesced float2 stores).
    const int r0 = m_base + group, r1 = m_base + group + 8;
    if (r0 < active_q) {
        const int qh0 = r0 / active_rows, s0 = r0 % active_rows;
        Partial* out0 = partials + (static_cast<std::int64_t>(b) * 16 + h_base + qh0) * kSplits + split;
#pragma unroll
        for (int nt = 0; nt < kNTiles; ++nt) {
            const int d0 = n_base + nt * 8 + 2 * t4;
            *reinterpret_cast<float2*>(&out0->o[s0][d0]) = make_float2(acc[nt][0], acc[nt][1]);
        }
    }
    if (r1 < active_q) {
        const int qh1 = r1 / active_rows, s1 = r1 % active_rows;
        Partial* out1 = partials + (static_cast<std::int64_t>(b) * 16 + h_base + qh1) * kSplits + split;
#pragma unroll
        for (int nt = 0; nt < kNTiles; ++nt) {
            const int d0 = n_base + nt * 8 + 2 * t4;
            *reinterpret_cast<float2*>(&out1->o[s1][d0]) = make_float2(acc[nt][2], acc[nt][3]);
        }
    }
    if (t < active_q) {
        const int qh = t / active_rows, s = t % active_rows;
        Partial* out = partials + (static_cast<std::int64_t>(b) * 16 + h_base + qh) * kSplits + split;
        out->m[s]    = smem.m_run[t];
        out->l[s]    = smem.l_run[t];
    }
}

// One CTA of 256 threads (dimension t) per (head, column): active splits, the block's causal keys and the sink.
__global__ void qsa_combine_kernel(const bf16* q, const bf16* block_k,
                                   const bf16* key_value, const bf16* query, int query_rows,
                                   int active_rows, const std::int32_t* lengths,
                                   const float* __restrict__ sink, const Partial* partials,
                                   bool rotated_values, bf16* __restrict__ ao, float* __restrict__ stats) {
    pdl::enter();
    __shared__ float warp_dots[S][8];
    __shared__ float block_scores[S];
    const int h      = static_cast<int>(blockIdx.x);
    const int column = static_cast<int>(blockIdx.y);
    const int t      = static_cast<int>(threadIdx.x);
    const int warp   = t >> 5, lane = t & 31;
    const int b      = column / active_rows, s = column % active_rows, g = h >> 3;
    const float qd   = __bfloat162float(q[(static_cast<std::int64_t>(column) * 16 + h) * kDim + t]);

    // Single-barrier reduction for all s + 1 causal block-key dot products.
    for (int j = 0; j <= s; ++j) {
        const float kd = __bfloat162float(block_k[((static_cast<std::int64_t>(b) * active_rows + j) * 2 + g) * kDim + t]);
        const float ws = warp_sum(qd * kd);
        if (lane == 0) warp_dots[j][warp] = ws;
    }
    __syncthreads();
    if (t <= s) {
        float dot = 0.0F;
#pragma unroll
        for (int w = 0; w < 8; ++w) dot += warp_dots[t][w];
        block_scores[t] = dot * (1.0F / 16.0F);
    }
    __syncthreads();

    const int length        = lengths[b];
    const int per_split     = length > 0 ? (length + kSplits - 1) / kSplits : 1;
    const int active_splits = length > 0 ? min(kSplits, (length + per_split - 1) / per_split) : 0;
    const Partial* p        = partials + (static_cast<std::int64_t>(b) * 16 + h) * kSplits;
    float m_pre             = -CUDART_INF_F;
    for (int i = 0; i < active_splits; ++i) m_pre = fmaxf(m_pre, p[i].m[s]);
    float l_pre = 0.0F, o_pre = 0.0F;
    if (m_pre > -CUDART_INF_F) {
        for (int i = 0; i < active_splits; ++i) {
            const float mi = p[i].m[s];
            if (mi == -CUDART_INF_F) continue;
            const float w = expf(mi - m_pre);
            l_pre += p[i].l[s] * w;
            o_pre += p[i].o[s][t] * w;
        }
    }
    if (rotated_values) {
        __shared__ float rows[kDim];
        rows[t] = o_pre;
        __syncthreads();
        if (t < 32) {
            float v[8];
#pragma unroll
            for (int r = 0; r < 8; ++r) v[r] = rows[t + 32 * r];
            normalized_hadamard_d256_inplace(v, t);
#pragma unroll
            for (int r = 0; r < 8; ++r) rows[t + 32 * r] = v[r];
        }
        __syncthreads();
        o_pre = rows[t];
    }
    float m_blk = -CUDART_INF_F;
    for (int j = 0; j <= s; ++j) m_blk = fmaxf(m_blk, block_scores[j]);
    float l_blk = 0.0F, o_blk = 0.0F;
    for (int j = 0; j <= s; ++j) {
        const float w = expf(block_scores[j] - m_blk);
        l_blk += w;
        o_blk += w * __bfloat162float(key_value[(static_cast<std::int64_t>(b) * active_rows + j) * 1024 + 512 + g * kDim + t]);
    }
    const float lse_pre = l_pre > 0.0F ? m_pre + logf(l_pre) : -CUDART_INF_F;
    const float lse_blk = m_blk + logf(l_blk);
    const float hi      = fmaxf(lse_pre, lse_blk);
    const float lse_kv  = hi + logf(expf(lse_pre - hi) + expf(lse_blk - hi));
    const float sk      = sink[h];
    const float top     = fmaxf(lse_kv, sk);
    const float lse_all = top + logf(expf(lse_kv - top) + expf(sk - top));
    float o             = 0.0F;
    if (l_pre > 0.0F) o += expf(lse_pre - lse_all) * (o_pre / l_pre);
    o += expf(lse_blk - lse_all) * (o_blk / l_blk);
    const float gate = __bfloat162float(query[static_cast<std::int64_t>(column) * query_rows + h * 512 + 256 + t]);
    ao[(static_cast<std::int64_t>(column) * 16 + h) * kDim + t] = to_bf(o * dspine2_detail::sigmoid(gate));
    if (t == 0) {
        stats[static_cast<std::int64_t>(column) * 32 + h]      = dspine2_detail::sigmoid(sk - lse_kv);
        stats[static_cast<std::int64_t>(column) * 32 + 16 + h] = 2.0F * dspine2_detail::sigmoid(0.2F * lse_kv) - 1.0F;
    }
}

// ---- the GDN reader ----------------------------------------------------------------------------------------------------

// One CTA of 128 threads (channel) per (head, lane).
__global__ void gdn_conv_kernel(const bf16* proj, int proj_rows, int row, int lanes, int active_rows,
                                const std::int32_t* valid, const bf16* __restrict__ weight, bool l2,
                                float* __restrict__ out, int channels) {
    pdl::enter();
    __shared__ float shared[4];
    const int head = static_cast<int>(blockIdx.x), b = static_cast<int>(blockIdx.y), d = static_cast<int>(threadIdx.x);
    const int c    = head * 128 + d;
    float seq[3 + S];
    for (int t = 0; t < 3; ++t) {
        const std::int64_t column = static_cast<std::int64_t>(lanes) * active_rows + b * 3 + t;
        seq[t] = valid[b * 3 + t] != 0 ? __bfloat162float(proj[column * proj_rows + row + c]) : 0.0F;
    }
    for (int s = 0; s < active_rows; ++s) {
        seq[3 + s] = __bfloat162float(proj[(static_cast<std::int64_t>(b) * active_rows + s) * proj_rows + row + c]);
    }
    float w[4];
    for (int j = 0; j < 4; ++j) w[j] = __bfloat162float(weight[c * 4 + j]);
    for (int s = 0; s < active_rows; ++s) {
        float y = 0.0F;
        for (int j = 0; j < 4; ++j) y += seq[s + j] * w[j];
        y = dspine2_detail::silu(y);
        if (l2) {
            const float sum = block_sum<128>(y * y, shared);
            y *= rsqrtf(sum + 1e-6F);
        }
        out[(static_cast<std::int64_t>(b) * active_rows + s) * channels + c] = y;
    }
}

// Coalesced 4-lane sub-warp GDN state reader: one CTA of 512 threads (16 warps = 128 4-lane sub-warps)
// per (value head, lane). Sub-warp vd = t >> 2 owns one value row; lane qtr = t & 3 sweeps k_step = 0..7
// at k = k_step * 16 + qtr * 4, so the 4 lanes read 64 contiguous bytes (FP32) / 32 contiguous bytes (FP16)
// with 100% sector efficiency, 0 SMEM bank conflicts (8-way broadcast), 0 SMEM partials, and only 2 XOR
// shuffles per active row (vs 1,120 in 32-lane warp reduction). qtr == 0 then finishes WY solve in registers
// without an intervening barrier.
constexpr int kGdnThreads = 512;

template <class State>
__device__ __forceinline__ float4 state4(const State* row, int k4) {
    if constexpr (std::is_same_v<State, float>) {
        return reinterpret_cast<const float4*>(row)[k4];
    } else {
        const uint2 w = reinterpret_cast<const uint2*>(row)[k4];
        const auto* h = reinterpret_cast<const __half*>(&w);
        return make_float4(__half2float(h[0]), __half2float(h[1]), __half2float(h[2]), __half2float(h[3]));
    }
}

template <class State, bool Wy, int MaxS>
__global__ void __launch_bounds__(kGdnThreads, 2) gdn_read_kernel(
    const float* q, const float* k, const float* v, const bf16* gates,
    int gate_rows, int z_row, int a_row, int b_row, int active_rows,
    const float* __restrict__ a_log, const float* __restrict__ dt_bias,
    const State* states, std::int64_t slot_stride, const std::int32_t* slots,
    const bf16* __restrict__ norm, bf16* __restrict__ out) {
    pdl::enter();
    __shared__ __align__(16) float qs[MaxS][128];
    __shared__ __align__(16) float kf[Wy ? MaxS : 1][128];
    __shared__ float kk[Wy ? MaxS : 1][Wy ? MaxS : 1];
    __shared__ float qk[Wy ? MaxS : 1][Wy ? MaxS : 1];
    __shared__ float exp_cg[Wy ? MaxS : 1];
    __shared__ float decay[Wy ? MaxS : 1][Wy ? MaxS : 1];
    __shared__ float beta_s[Wy ? MaxS : 1];
    __shared__ float warp_sq[MaxS][16];

    const int h    = static_cast<int>(blockIdx.x);
    const int b    = static_cast<int>(blockIdx.y);
    const int t    = static_cast<int>(threadIdx.x);
    const int warp = t >> 5, lane = t & 31;
    const int vd   = t >> 2, qtr = t & 3;
    const int kh          = h >> 1;
    constexpr float scale = 0.08838834764831845F; // 1 / sqrt(128)

    // Load q (and k for Wy) cooperatively into SMEM.
    for (int idx = t; idx < active_rows * 128; idx += kGdnThreads) {
        const int s            = idx >> 7, e = idx & 127;
        const std::int64_t col = static_cast<std::int64_t>(b) * active_rows + s;
        const float qv         = q[col * 2048 + kh * 128 + e];
        qs[s][e]               = Wy ? qv : bfr(qv);
        if constexpr (Wy) { kf[s][e] = k[col * 2048 + kh * 128 + e]; }
    }
    __syncthreads();

    if constexpr (Wy) {
        // Compute unrounded kk = k k^T, qk = (q scale) k^T and per-step decay tables once before rounding qs/kf to BF16.
        if (t < active_rows * active_rows) {
            const int i = t / active_rows, j = t % active_rows;
            float a1 = 0.0F, a2 = 0.0F;
            for (int e = 0; e < 128; ++e) {
                a1 += kf[i][e] * kf[j][e];
                a2 += (qs[i][e] * scale) * kf[j][e];
            }
            kk[i][j] = a1;
            qk[i][j] = a2;
        }
        if (t == 64) {
            float cg[MaxS];
            float run      = 0.0F;
            const float al = -expf(a_log[h]);
            const float db = dt_bias[h];
#pragma unroll
            for (int s = 0; s < MaxS; ++s) {
                if (s < active_rows) {
                    const std::int64_t col = static_cast<std::int64_t>(b) * active_rows + s;
                    const float av         = __bfloat162float(gates[col * gate_rows + a_row + h]);
                    const float bv         = __bfloat162float(gates[col * gate_rows + b_row + h]);
                    const float x          = av + db;
                    const float sp         = x > 20.0F ? x : log1pf(expf(x));
                    run += al * sp;
                    cg[s]     = run;
                    exp_cg[s] = expf(run);
                    beta_s[s] = dspine2_detail::sigmoid(bv);
                } else {
                    cg[s] = 0.0F;
                }
            }
#pragma unroll
            for (int i = 0; i < MaxS; ++i) {
                if (i < active_rows) {
#pragma unroll
                    for (int j = 0; j < MaxS; ++j) {
                        if (j < active_rows) decay[i][j] = j < i ? expf(cg[i] - cg[j]) : 1.0F;
                    }
                }
            }
        }
        __syncthreads();
        for (int idx = t; idx < active_rows * 128; idx += kGdnThreads) {
            const int s = idx >> 7, e = idx & 127;
            qs[s][e] = bfr(qs[s][e]);
            kf[s][e] = bfr(kf[s][e]);
        }
        __syncthreads();
    }

    // 100% coalesced 4-lane state matvec: each sub-warp owns 1 vd row across all 8 k_steps (16 elements/step).
    const State* row =
        states + static_cast<std::int64_t>(slots[b]) * slot_stride +
        (static_cast<std::int64_t>(h) * 128 + vd) * 128;
    float rq[MaxS];
    float rk[Wy ? MaxS : 1];
#pragma unroll
    for (int s = 0; s < MaxS; ++s) {
        rq[s] = 0.0F;
        if constexpr (Wy) { rk[s] = 0.0F; }
    }
#pragma unroll 4
    for (int k_step = 0; k_step < 8; ++k_step) {
        const int k4    = k_step * 4 + qtr;
        const float4 w  = state4(row, k4);
        const float sv0 = bfr(w.x), sv1 = bfr(w.y), sv2 = bfr(w.z), sv3 = bfr(w.w);
#pragma unroll
        for (int s = 0; s < MaxS; ++s) {
            if (s < active_rows) {
                const float4 q4 = reinterpret_cast<const float4*>(qs[s])[k4];
                rq[s] += q4.x * sv0 + q4.y * sv1 + q4.z * sv2 + q4.w * sv3;
                if constexpr (Wy) {
                    const float4 k4v = reinterpret_cast<const float4*>(kf[s])[k4];
                    rk[s] += k4v.x * sv0 + k4v.y * sv1 + k4v.z * sv2 + k4v.w * sv3;
                }
            }
        }
    }

    // 4-lane sub-warp reduction (2 XOR shuffles per active row); qtr == 0 holds the full row dot in registers.
#pragma unroll
    for (int s = 0; s < MaxS; ++s) {
        if (s < active_rows) {
            rq[s] += __shfl_xor_sync(kFullWarpMask, rq[s], 2);
            rq[s] += __shfl_xor_sync(kFullWarpMask, rq[s], 1);
            if constexpr (Wy) {
                rk[s] += __shfl_xor_sync(kFullWarpMask, rk[s], 2);
                rk[s] += __shfl_xor_sync(kFullWarpMask, rk[s], 1);
            }
        }
    }

    // qtr == 0 (128 threads, one per vd) computes WY solve directly in registers, then reduces RMSNorm in 1 barrier.
    float o[MaxS];
#pragma unroll
    for (int s = 0; s < MaxS; ++s) o[s] = 0.0F;
    if (qtr == 0) {
        if constexpr (!Wy) {
#pragma unroll
            for (int s = 0; s < MaxS; ++s) {
                if (s < active_rows) o[s] = rq[s] * scale;
            }
        } else {
            float delta[MaxS];
#pragma unroll
            for (int i = 0; i < MaxS; ++i) delta[i] = 0.0F;
#pragma unroll
            for (int i = 0; i < MaxS; ++i) {
                if (i < active_rows) {
                    const float vi = v[(static_cast<std::int64_t>(b) * active_rows + i) * 4096 + h * 128 + vd];
                    const float bi = beta_s[i];
                    float x        = (vi - rk[i] * exp_cg[i]) * bi;
#pragma unroll
                    for (int j = 0; j < i; ++j) x -= kk[i][j] * bi * decay[i][j] * delta[j];
                    delta[i] = x;
                }
            }
#pragma unroll
            for (int i = 0; i < MaxS; ++i) {
                if (i < active_rows) {
                    float x = rq[i] * scale * exp_cg[i];
#pragma unroll
                    for (int j = 0; j <= i; ++j) x += qk[i][j] * decay[i][j] * delta[j];
                    o[i] = x;
                }
            }
        }
    }

    // Converged warp reduction across the 8 qtr == 0 lanes (0, 4, 8, ..., 28) via XOR 16, 8, 4.
#pragma unroll
    for (int s = 0; s < MaxS; ++s) {
        if (s < active_rows) {
            float sq = (qtr == 0) ? (o[s] * o[s]) : 0.0F;
            sq += __shfl_xor_sync(kFullWarpMask, sq, 16);
            sq += __shfl_xor_sync(kFullWarpMask, sq, 8);
            sq += __shfl_xor_sync(kFullWarpMask, sq, 4);
            if (lane == 0) warp_sq[s][warp] = sq;
        }
    }
    __syncthreads();
    if (qtr == 0) {
        const float nw = __bfloat162float(norm[vd]);
#pragma unroll
        for (int s = 0; s < MaxS; ++s) {
            if (s < active_rows) {
                float sum = 0.0F;
#pragma unroll
                for (int w = 0; w < 16; ++w) sum += warp_sq[s][w];
                const float inv        = rsqrtf(sum * (1.0F / 128.0F) + 1e-6F);
                const std::int64_t col = static_cast<std::int64_t>(b) * active_rows + s;
                const float z          = __bfloat162float(gates[col * gate_rows + z_row + h * 128 + vd]);
                out[col * 4096 + h * 128 + vd] = to_bf(o[s] * inv * nw * dspine2_detail::sigmoid(z));
            }
        }
    }
}

// ---- the head's top-K --------------------------------------------------------------------------------------------------
//
// Keys order a column's logits: higher value first, then lower row (key = orderable(value) << 32 | ~row, descending).
// Stage 1 sorts groups of 32 K logits (bitonic, in shared memory) and keeps each group's best K; stage 2 sorts the
// groups' survivors (at most 8192) and keeps the best K.

__device__ __forceinline__ unsigned long long sort_key(float value, int row) {
    unsigned bits = __float_as_uint(value);
    bits          = (bits & 0x80000000U) != 0 ? ~bits : bits | 0x80000000U;
    return (static_cast<unsigned long long>(bits) << 32) | static_cast<unsigned>(~static_cast<unsigned>(row));
}

template <int N, int Block>
__device__ void bitonic_descending(unsigned long long* keys) {
    for (int size = 2; size <= N; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            __syncthreads();
            for (int i = static_cast<int>(threadIdx.x); i < N / 2; i += Block) {
                const int lo          = 2 * i - (i & (stride - 1));
                const int hi          = lo + stride;
                const bool descending = (lo & size) == 0;
                const unsigned long long a = keys[lo], c = keys[hi];
                if ((a < c) == descending) {
                    keys[lo] = c;
                    keys[hi] = a;
                }
            }
        }
    }
    __syncthreads();
}

template <int K>
__global__ void topk_stage1_kernel(const float* logits, std::int64_t column_stride, int valid,
                                   unsigned long long* __restrict__ survivors, int groups) {
    pdl::enter();
    constexpr int G = 32 * K, Block = 1024;
    extern __shared__ __align__(16) unsigned char shared_bytes[];
    auto* keys      = reinterpret_cast<unsigned long long*>(shared_bytes);
    const int group = static_cast<int>(blockIdx.x), n = static_cast<int>(blockIdx.y);
    const float* x  = logits + static_cast<std::int64_t>(n) * column_stride;
    for (int i = static_cast<int>(threadIdx.x); i < G; i += Block) {
        const int row = group * G + i;
        keys[i]       = row < valid ? sort_key(x[row], row) : 0ULL;
    }
    bitonic_descending<G, Block>(keys);
    for (int i = static_cast<int>(threadIdx.x); i < K; i += Block) {
        survivors[(static_cast<std::int64_t>(n) * groups + group) * K + i] = keys[i];
    }
}

template <int K, bool Final>
__global__ void topk_merge_kernel(const unsigned long long* in, int count,
                                  unsigned long long* __restrict__ out, std::int32_t* __restrict__ ids) {
    pdl::enter();
    constexpr int G = 32 * K, Block = 1024;
    extern __shared__ __align__(16) unsigned char shared_bytes[];
    auto* keys       = reinterpret_cast<unsigned long long*>(shared_bytes);
    const int group  = static_cast<int>(blockIdx.x), n = static_cast<int>(blockIdx.y);
    const int groups = static_cast<int>(gridDim.x);
    for (int i = static_cast<int>(threadIdx.x); i < G; i += Block) {
        const int at = group * G + i;
        keys[i]      = at < count ? in[static_cast<std::int64_t>(n) * count + at] : 0ULL;
    }
    bitonic_descending<G, Block>(keys);
    for (int i = static_cast<int>(threadIdx.x); i < K; i += Block) {
        if constexpr (Final) {
            ids[static_cast<std::int64_t>(n) * K + i] =
                static_cast<std::int32_t>(~static_cast<unsigned>(keys[i] & 0xffffffffULL));
        } else {
            out[(static_cast<std::int64_t>(n) * groups + group) * K + i] = keys[i];
        }
    }
}

template <int K>
void topk_levels(const Tensor& logits, std::int32_t valid, void* scratch, Tensor& ids, cudaStream_t stream);

constexpr int kListedThreads = 256;

__global__ void __launch_bounds__(kListedThreads) topk_listed_kernel(const std::int32_t* rows,
                                                                     const float* logits,
                                                                     const std::int32_t* counts, int cap,
                                                                     int k, std::int32_t* __restrict__ ids) {
    pdl::enter();
    __shared__ unsigned long long keys[kListedThreads];
    const int n            = static_cast<int>(blockIdx.x), t = static_cast<int>(threadIdx.x);
    const int count        = min(counts[n], cap);
    unsigned long long key = 0;
    int row                = 0;
    if (t < count) {
        const float v = logits[static_cast<std::int64_t>(n) * cap + t];
        row           = rows[static_cast<std::int64_t>(n) * cap + t];
        key           = sort_key(v == v ? v : -CUDART_INF_F, row);
    }
    keys[t] = key;
    __syncthreads();
    std::int32_t* out = ids + static_cast<std::int64_t>(n) * k;
    if (t < count) {
        int rank = 0;
        for (int j = 0; j < count; ++j) rank += keys[j] > key ? 1 : 0;
        if (rank < k) out[rank] = row;
    }
    __syncthreads();
    if (t >= count && t < k) out[t] = count > 0 ? out[0] : 0;
}

template <class Kernel>
void allow_shared(Kernel kernel, std::size_t bytes) {
    CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(bytes)));
}

const bf16* cbf(const Tensor& t) { return static_cast<const bf16*>(t.data); }
const float* cf(const Tensor& t) { return static_cast<const float*>(t.data); }
const std::int32_t* ci(const Tensor& t) { return static_cast<const std::int32_t*>(t.data); }

} // namespace

std::size_t dspine2_qsa_attention_scratch_bytes(std::int32_t lanes) {
    return sizeof(Partial) * static_cast<std::size_t>(kSplits) * 16 * static_cast<std::size_t>(lanes);
}

void dspine2_qsa_attention(const Tensor& q, const Tensor& block_k, const Tensor& key_value, const Tensor& query,
                           const DSpine2TargetKV& target, const Tensor& positions, const Tensor& lengths,
                           const Tensor& sink, void* scratch, Tensor& ao, Tensor& stats, cudaStream_t stream) {
    constexpr const char* op = "dspine2_qsa_attention";
    const std::int32_t B     = static_cast<std::int32_t>(lengths.numel());
    const std::int32_t R     = ao.ne[1];
    need(B >= 1 && B <= 8 && R >= B && R % B == 0 && (R / B) <= S, op, "invalid lane/block row geometry");
    const std::int32_t active_rows = R / B;
    need(is(lengths, DType::I32, B) && is(q, DType::BF16, 4096LL * R) && is(block_k, DType::BF16, 512LL * R) &&
             is(key_value, DType::BF16, 1024LL * R) && query.dtype == DType::BF16 && query.ne[0] >= 8192 &&
             query.ne[1] == R && is(positions, DType::I32, static_cast<std::int64_t>(kDSpine2Selected) * B) &&
             is(sink, DType::FP32, 16) && is(ao, DType::BF16, 4096LL * R) && is(stats, DType::FP32, 32LL * R) &&
             scratch != nullptr,
         op, "the block's tensors do not match the lanes");
    const PagedKVLayerView& kv = target.kv;
    const KvCacheStorage st    = kv.storage;
    need(kv.head_dim == kDim && kv.num_kv_heads == 2 && kv.k_pages.ne[1] == 64 && kv.k_pages.ne[2] == 2, op,
         "the target's K/V must be page-major [256, 64, 2, pages] planes of two heads");
    need(target.block_tables.dtype == DType::I32 && is(target.table_rows, DType::I32, B), op,
         "block tables I32 [pages per row, rows], table rows I32 [B]");
    auto* partials = static_cast<Partial*>(scratch);
    const dim3 grid(kSplits, 16 / kQGroup, static_cast<unsigned>(B));
    bool rotated_values = false;
    const auto split = [&]<KvCacheStorage Storage>() {
        rotated_values = KvMeta<Storage>::kRotV;
        if (active_rows <= 4) {
            constexpr std::size_t kSmem = sizeof(QsaSplitSmem<Storage, 4>);
            static const bool ready     = (allow_shared(qsa_split_kernel<Storage, 4>, kSmem), true);
            (void)ready;
            launch(qsa_split_kernel<Storage, 4>, grid, kAttnThreads, kSmem, stream, kv.k_pages.data, kv.v_pages.data,
                   kv.k_scale_pages.data, kv.v_scale_pages.data, cbf(q), 2, active_rows, ci(target.block_tables),
                   target.block_tables.ne[0], ci(target.table_rows), ci(positions), ci(lengths), partials);
        } else {
            constexpr std::size_t kSmem = sizeof(QsaSplitSmem<Storage, S>);
            static const bool ready     = (allow_shared(qsa_split_kernel<Storage, S>, kSmem), true);
            (void)ready;
            launch(qsa_split_kernel<Storage, S>, grid, kAttnThreads, kSmem, stream, kv.k_pages.data, kv.v_pages.data,
                   kv.k_scale_pages.data, kv.v_scale_pages.data, cbf(q), 2, active_rows, ci(target.block_tables),
                   target.block_tables.ne[0], ci(target.table_rows), ci(positions), ci(lengths), partials);
        }
    };
    switch (st) {
    case KvCacheStorage::BFloat16: split.template operator()<KvCacheStorage::BFloat16>(); break;
    case KvCacheStorage::Bf16Packed: split.template operator()<KvCacheStorage::Bf16Packed>(); break;
    case KvCacheStorage::Int8Group64: split.template operator()<KvCacheStorage::Int8Group64>(); break;
    case KvCacheStorage::Fp8E4M3Row256: split.template operator()<KvCacheStorage::Fp8E4M3Row256>(); break;
    case KvCacheStorage::Nvfp4Group16: split.template operator()<KvCacheStorage::Nvfp4Group16>(); break;
    case KvCacheStorage::Fp8KeyNvfp4Value: split.template operator()<KvCacheStorage::Fp8KeyNvfp4Value>(); break;
    default: fail(op, "the vector-quantized KV storage (k4v2) is not read by the DSpine2 drafter");
    }
    CUDA_CHECK(cudaGetLastError());
    launch(qsa_combine_kernel, dim3(16, static_cast<unsigned>(R)), 256, 0, stream, cbf(q), cbf(block_k), cbf(key_value),
           cbf(query), query.ne[0], active_rows, ci(lengths), cf(sink), partials, rotated_values,
           static_cast<bf16*>(ao.data), static_cast<float*>(stats.data));
}

void dspine2_gdn_conv(const Tensor& proj, std::int32_t row, std::int32_t channels, const Tensor& valid,
                      const Tensor& weight, bool l2, Tensor& out, cudaStream_t stream) {
    constexpr const char* op = "dspine2_gdn_conv";
    const std::int32_t B     = static_cast<std::int32_t>(valid.numel() / 3);
    const std::int32_t R     = out.ne[1];
    need(B >= 1 && R >= B && R % B == 0 && (R / B) <= S, op, "invalid lane/block row geometry");
    const std::int32_t active_rows = R / B;
    need(is(valid, DType::I32, 3LL * B) && proj.dtype == DType::BF16 && proj.is_contiguous() &&
             proj.ne[1] == (active_rows + 3) * B && row >= 0 && channels % 128 == 0 && row + channels <= proj.ne[0] &&
             is(weight, DType::BF16, 4LL * channels) &&
             is(out, DType::FP32, static_cast<std::int64_t>(channels) * R),
         op, "proj BF16 [P, (R_act+3)B], channels a multiple of 128, weight [C, 4], out FP32 [C, R_act*B]");
    launch(gdn_conv_kernel, dim3(static_cast<unsigned>(channels / 128), static_cast<unsigned>(B)), 128, 0, stream,
           cbf(proj), proj.ne[0], row, B, active_rows, ci(valid), cbf(weight), l2, static_cast<float*>(out.data),
           channels);
}

void dspine2_gdn_read(const Tensor& q, const Tensor* k, const Tensor* v, const Tensor& gates, std::int32_t z_row,
                      std::int32_t a_row, std::int32_t b_row, const Tensor* a_log, const Tensor* dt_bias,
                      const DSpine2TargetState& state, const Tensor& norm, Tensor& out, cudaStream_t stream) {
    constexpr const char* op = "dspine2_gdn_read";
    const auto B             = static_cast<std::int32_t>(state.slots.numel());
    const std::int32_t R     = q.ne[1];
    need(B >= 1 && B <= 8 && R >= B && R % B == 0 && (R / B) <= S, op, "invalid lane/block row geometry");
    const std::int32_t active_rows = R / B;
    const bool wy                  = k != nullptr;
    need(is(state.slots, DType::I32, B) && state.base != nullptr && state.slot_stride >= 128LL * 128 * 32 &&
             is(q, DType::FP32, 2048LL * R) && is(norm, DType::BF16, 128) && is(out, DType::BF16, 4096LL * R) &&
             gates.dtype == DType::BF16 && gates.ne[1] >= R && z_row >= 0 && z_row + 4096 <= gates.ne[0],
         op, "q FP32 [2048, R_act*B], gates BF16 [P, >= R_act*B], norm [128], out [4096, R_act*B]");
    need(wy == (v != nullptr) && wy == (a_log != nullptr) && wy == (dt_bias != nullptr) && wy == (a_row >= 0) &&
             wy == (b_row >= 0),
         op, "inblock reads k, v, a, b, A_log and dt_bias; readonly none of them");
    if (wy) {
        need(is(*k, DType::FP32, 2048LL * R) && is(*v, DType::FP32, 4096LL * R) && is(*a_log, DType::FP32, 32) &&
                 is(*dt_bias, DType::FP32, 32) && a_row + 32 <= gates.ne[0] && b_row + 32 <= gates.ne[0],
             op, "k FP32 [2048, R_act*B], v FP32 [4096, R_act*B], A_log and dt_bias FP32 [32]");
    }
    const dim3 grid(32, static_cast<unsigned>(B));
    const auto dispatch = [&]<class State, int MaxS>() {
        if (wy) {
            launch(gdn_read_kernel<State, true, MaxS>, grid, kGdnThreads, 0, stream, cf(q), cf(*k), cf(*v), cbf(gates),
                   gates.ne[0], z_row, a_row, b_row, active_rows, cf(*a_log), cf(*dt_bias),
                   static_cast<const State*>(state.base), state.slot_stride, ci(state.slots), cbf(norm),
                   static_cast<bf16*>(out.data));
        } else {
            launch(gdn_read_kernel<State, false, MaxS>, grid, kGdnThreads, 0, stream, cf(q), nullptr, nullptr,
                   cbf(gates), gates.ne[0], z_row, a_row, b_row, active_rows, nullptr, nullptr,
                   static_cast<const State*>(state.base), state.slot_stride, ci(state.slots), cbf(norm),
                   static_cast<bf16*>(out.data));
        }
    };
    const auto dispatch_rows = [&]<class State>() {
        if (active_rows <= 4) {
            dispatch.template operator()<State, 4>();
        } else {
            dispatch.template operator()<State, S>();
        }
    };
    if (state.fp16) {
        dispatch_rows.template operator()<__half>();
    } else {
        dispatch_rows.template operator()<float>();
    }
    CUDA_CHECK(cudaGetLastError());
}

std::size_t dspine2_topk_scratch_bytes(std::int32_t valid, std::int32_t columns, std::int32_t k) {
    // Two ping-pong planes of the first level's survivors.
    const std::int32_t groups = (valid + 32 * k - 1) / (32 * k);
    return 2 * static_cast<std::size_t>(columns) * groups * k * sizeof(unsigned long long);
}

namespace {

template <int K>
void topk_levels(const Tensor& logits, std::int32_t valid, void* scratch, Tensor& ids, cudaStream_t stream) {
    constexpr int G          = 32 * K;
    const std::int32_t N     = logits.ne[1];
    const std::size_t shared = sizeof(unsigned long long) * G;
    static const bool ready  = [&] {
        allow_shared(topk_stage1_kernel<K>, shared);
        allow_shared(topk_merge_kernel<K, false>, shared);
        allow_shared(topk_merge_kernel<K, true>, shared);
        return true;
    }();
    (void)ready;
    std::int32_t groups          = (valid + G - 1) / G;
    auto* planes                 = static_cast<unsigned long long*>(scratch);
    unsigned long long* plane[2] = {planes, planes + static_cast<std::size_t>(N) * groups * K};
    launch(topk_stage1_kernel<K>, dim3(static_cast<unsigned>(groups), static_cast<unsigned>(N)), 1024, shared, stream,
           static_cast<const float*>(logits.data), logits.ne[0], valid, plane[0], groups);
    int from = 0;
    while (groups > 1) {
        const std::int32_t count = groups * K, next = (count + G - 1) / G;
        if (next == 1) { break; }
        launch(topk_merge_kernel<K, false>, dim3(static_cast<unsigned>(next), static_cast<unsigned>(N)), 1024, shared,
               stream, plane[from], count, plane[1 - from], nullptr);
        from   = 1 - from;
        groups = next;
    }
    launch(topk_merge_kernel<K, true>, dim3(1, static_cast<unsigned>(N)), 1024, shared, stream, plane[from], groups * K,
           nullptr, static_cast<std::int32_t*>(ids.data));
}

} // namespace

void dspine2_topk(const Tensor& logits, std::int32_t valid, std::int32_t k, void* scratch, Tensor& ids,
                  cudaStream_t stream) {
    constexpr const char* op = "dspine2_topk";
    const std::int32_t N     = logits.ne[1];
    need((k == 64 || k == 128) && logits.dtype == DType::FP32 && logits.is_contiguous() && valid >= k &&
             valid <= logits.ne[0] && N >= 1 && is(ids, DType::I32, static_cast<std::int64_t>(k) * N) && scratch != nullptr,
         op, "k 64 or 128 over FP32 logits [>= valid, N], ids I32 [k, N]");
    if (k == 64) {
        topk_levels<64>(logits, valid, scratch, ids, stream);
    } else {
        topk_levels<128>(logits, valid, scratch, ids, stream);
    }
}

void dspine2_topk_listed(const Tensor& rows, const Tensor& logits, const Tensor& counts, std::int32_t k, Tensor& ids,
                         cudaStream_t stream) {
    constexpr const char* op = "dspine2_topk_listed";
    const std::int32_t cap = rows.ne[0], N = rows.ne[1];
    need(cap >= 1 && cap <= kListedThreads && k >= 1 && k <= cap && N >= 1 &&
             is(rows, DType::I32, static_cast<std::int64_t>(cap) * N) &&
             is(logits, DType::FP32, static_cast<std::int64_t>(cap) * N) && is(counts, DType::I32, N) &&
             is(ids, DType::I32, static_cast<std::int64_t>(k) * N),
         op, "rows I32 and logits FP32 [cap, N] (cap <= 256), counts I32 [N], ids I32 [k, N] (k <= cap)");
    launch(topk_listed_kernel, static_cast<unsigned>(N), kListedThreads, 0, stream, ci(rows), cf(logits), ci(counts), cap,
           k, static_cast<std::int32_t*>(ids.data));
}

} // namespace infernix::ops
