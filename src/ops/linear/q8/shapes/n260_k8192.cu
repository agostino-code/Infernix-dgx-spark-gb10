// Qwen4-35B-A3B hyper-connection down projections ([260, 8192] fused down+inject, [256, 8192] down).
//
// Standard BM=128 MMA schedules launch gridX=3 for M=260, spending 33% of all CTAs (tile_m=2) on
// only 4 live rows (256..259) while re-reading x [8192, T] (67 MiB at T=4096) a third time.
//
// This tail-folded MMA kernel launches gridX=2 (tile_m=0 owns rows 0..127; tile_m=1 owns rows
// 128..255 plus the <=4 tail rows 256..259 folded onto the same 2-stage double-buffered BN=64
// activation tile Bs[2][64x64]). Total SMEM = 44,352 B (2 CTAs/SM on sm_121a), zero stack spills.

#include "ops/common/math.h"
#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"
#include "ops/linear/q8/q8_a16_mma.cuh"
#include "ops/linear/q8/q8_operands.h"
#include "ops/linear/q8/q8_shapes.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>
#include <stdexcept>

namespace infernix::ops::detail {
namespace {

constexpr int kTailFoldBM      = 128;
constexpr int kTailFoldMaxTail = 4;
constexpr int kTailFoldAsRows  = kTailFoldBM + 8;                // 136 rows (128 main + 8 tail for ldmatrix_x2)
constexpr int kTailFoldCrRows  = kTailFoldBM + kTailFoldMaxTail; // 132 rows
constexpr int kTailFoldBN      = 64;
constexpr int kTailFoldBK      = 64;
constexpr int kTailFoldThreads = 256; // 8 warps: 4 warp-M (WM=32) x 2 warp-N (WN=32)

template <bool FullN, bool HasTail>
__global__ __launch_bounds__(kTailFoldThreads, 2) void q8_a16_mma_r132_t64_k64_a2_kernel(
    Q8LinearOperands operands, __nv_bfloat16* __restrict__ out, std::int64_t out_stride) {
    const auto* __restrict__ x      = operands.x;
    const auto* __restrict__ codes  = operands.codes;
    const auto* __restrict__ scales = operands.scales;
    const int m                     = operands.rows;
    const int k                     = operands.k;
    const int tokens                = operands.tokens;
    const int kg                    = operands.padded_k / 32;
    const int nkt                   = k / kTailFoldBK;

    // 17,408 + 16,384 + 8,448 + 2,112 = 44,352 B (2 CTAs/SM on 100 KiB SMEM).
    __shared__ alignas(16) __nv_bfloat16 As[kTailFoldAsRows * kTailFoldBK];
    __shared__ alignas(16) __nv_bfloat16 Bs[2][kTailFoldBN * kTailFoldBK];
    __shared__ alignas(16) std::uint8_t Cr[kTailFoldCrRows * kTailFoldBK];
    __shared__ alignas(16) std::uint8_t Sr[kTailFoldCrRows * 16];

    const int tid    = static_cast<int>(threadIdx.x);
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int wm     = warp >> 1; // 0..3 (32 rows each)
    const int wn     = warp & 1;  // 0..1 (32 tokens each)
    const int gid    = lane >> 2;
    const int lid    = lane & 3;
    const int tile_m = static_cast<int>(blockIdx.x); // 0 or 1
    const int tile_n = static_cast<int>(blockIdx.y);
    const int m0     = tile_m * kTailFoldBM;
    const int n0     = tile_n * kTailFoldBN;

    const bool do_tail    = HasTail && (tile_m == 1);
    const int tail_rows   = do_tail ? (m - 256) : 0;
    const int active_rows = kTailFoldBM + tail_rows;

    // Zero unused tail rows [128 + tail_rows .. 135] in As once so ldmatrix_x2 reads clean zeros.
    if constexpr (HasTail) {
        if (do_tail) {
            for (int item = tid; item < 8 * (kTailFoldBK / 8); item += kTailFoldThreads) {
                const int r = item >> 3;
                const int c = (item & 7) << 3;
                if (r >= tail_rows) {
                    store_vec(&As[(kTailFoldBM + r) * kTailFoldBK + q8_g32_swz64(kTailFoldBM + r, c)],
                              uint4{0u, 0u, 0u, 0u});
                }
            }
        }
    }

    float acc[2][4][4];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            acc[mi][ni][0] = 0.0f;
            acc[mi][ni][1] = 0.0f;
            acc[mi][ni][2] = 0.0f;
            acc[mi][ni][3] = 0.0f;
        }
    }
    float tail_acc[4][4];
    if constexpr (HasTail) {
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            tail_acc[ni][0] = 0.0f;
            tail_acc[ni][1] = 0.0f;
            tail_acc[ni][2] = 0.0f;
            tail_acc[ni][3] = 0.0f;
        }
    }

    const int a_mat    = lane >> 3;
    const int a_rin    = lane & 7;
    const int a_rowoff = a_rin + ((a_mat & 1) << 3);
    const int a_coloff = (a_mat >> 1) << 3;
    const int b_rin    = lane & 7;
    const int b_koff   = ((lane >> 3) & 1) << 3;

    auto stage_x = [&](int stage, int kt) {
        const int k0 = kt * kTailFoldBK;
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int item = tid + s * kTailFoldThreads; // 512 items = 64 tokens x 8 chunks
            const int nl   = item >> 3;
            const int k8   = item & 7;
            const int nn   = n0 + nl;
            auto* dst      = &Bs[stage][nl * kTailFoldBK + q8_g32_swz64(nl, k8 * 8)];
            if constexpr (FullN) {
                cp_async<16, Cache::cg>(dst, &x[static_cast<std::int64_t>(nn) * k + k0 + k8 * 8]);
            } else {
                const bool ok = nn < tokens;
                cp_async_zfill<16, Cache::cg>(
                    dst, &x[static_cast<std::int64_t>(ok ? nn : 0) * k + k0 + k8 * 8], ok ? 16 : 0);
            }
        }
    };

    auto stage_w = [&](int kt) {
        const int g0 = kt * 2;
        const int n_items = active_rows * 4;
#pragma unroll 1
        for (int item = tid; item < n_items; item += kTailFoldThreads) {
            const int row         = item >> 2;
            const int chunk       = item & 3;
            const int grow        = m0 + row;
            const std::int64_t gi = static_cast<std::int64_t>(grow) * kg + g0;
            cp_async<16, Cache::ca>(&Cr[row * kTailFoldBK + chunk * 16], &codes[gi * 32 + chunk * 16]);
        }
        if ((kt & 3) == 0) {
            for (int row = tid; row < active_rows; row += kTailFoldThreads) {
                const int grow        = m0 + row;
                const std::int64_t gi = static_cast<std::int64_t>(grow) * kg + g0;
                cp_async<16, Cache::ca>(&Sr[row * 16], &scales[gi * 2]);
            }
        }
    };

    auto dequant_w = [&](int kt) {
        const int scale_tile_offset = (kt & 3) * 4;
        const int n_chunks          = active_rows * (kTailFoldBK / 8);
#pragma unroll 1
        for (int item = tid; item < n_chunks; item += kTailFoldThreads) {
            const int row   = item >> 3;
            const int chunk = item & 7;
            const int col   = chunk << 3;
            const int gg    = col >> 5;
            const float scale =
                __half2float(__ushort_as_half(*reinterpret_cast<const std::uint16_t*>(
                    &Sr[row * 16 + scale_tile_offset + gg * 2])));
            const uint2 packed = *reinterpret_cast<const uint2*>(&Cr[row * kTailFoldBK + col]);
            Q8Bf16x8Bits decoded;
#pragma unroll
            for (int pair = 0; pair < 4; ++pair) {
                const unsigned word = (pair < 2 ? packed.x : packed.y) >> ((pair & 1) * 16);
                const int q0        = static_cast<int>(static_cast<std::int8_t>(word & 0xffu));
                const int q1        = static_cast<int>(static_cast<std::int8_t>((word >> 8) & 0xffu));
                decoded.pair[pair]  = __floats2bfloat162_rn(static_cast<float>(q0) * scale,
                                                            static_cast<float>(q1) * scale);
            }
            store_vec(&As[row * kTailFoldBK + q8_g32_swz64(row, col)], decoded.raw);
        }
    };

    stage_x(0, 0);
    stage_w(0);
    cp_commit();

#pragma unroll 2
    for (int kt = 0; kt < nkt; ++kt) {
        const int stage = kt & 1;
        cp_wait<0>();
        __syncthreads();

        dequant_w(kt);
        __syncthreads();

        const int next = kt + 1;
        if (next < nkt) {
            stage_x(next & 1, next);
            stage_w(next);
            cp_commit();
        }

        unsigned af[2][4];
        unsigned bf[4][2];
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int ar = wm * 32 + mi * 16 + a_rowoff;
                const int ac = ks * 16 + a_coloff;
                ldmatrix_x4(af[mi][0], af[mi][1], af[mi][2], af[mi][3],
                            smem_addr(&As[ar * kTailFoldBK + q8_g32_swz64(ar, ac)]));
            }
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int br = wn * 32 + ni * 8 + b_rin;
                const int bc = ks * 16 + b_koff;
                ldmatrix_x2(bf[ni][0], bf[ni][1],
                            smem_addr(&Bs[stage][br * kTailFoldBK + q8_g32_swz64(br, bc)]));
            }
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    mma_bf16(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                             af[mi][0], af[mi][1], af[mi][2], af[mi][3], bf[ni][0], bf[ni][1]);
                }
            }
            if constexpr (HasTail) {
                if (do_tail && wm == 0) {
                    unsigned ta0, ta2;
                    const int tr = kTailFoldBM + b_rin;
                    const int tc = ks * 16 + b_koff;
                    ldmatrix_x2(ta0, ta2, smem_addr(&As[tr * kTailFoldBK + q8_g32_swz64(tr, tc)]));
#pragma unroll
                    for (int ni = 0; ni < 4; ++ni) {
                        mma_bf16(tail_acc[ni][0], tail_acc[ni][1], tail_acc[ni][2], tail_acc[ni][3],
                                 ta0, 0u, ta2, 0u, bf[ni][0], bf[ni][1]);
                    }
                }
            }
        }
    }

    auto store = [&](int row, int col, float val) {
        if (FullN || col < tokens) {
            out[static_cast<std::int64_t>(col) * out_stride + row] = __float2bfloat16_rn(val);
        }
    };

#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int r0 = m0 + wm * 32 + mi * 16 + gid;
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int c0 = n0 + wn * 32 + ni * 8 + 2 * lid;
            store(r0, c0, acc[mi][ni][0]);
            store(r0, c0 + 1, acc[mi][ni][1]);
            store(r0 + 8, c0, acc[mi][ni][2]);
            store(r0 + 8, c0 + 1, acc[mi][ni][3]);
        }
    }
    if constexpr (HasTail) {
        if (do_tail && wm == 0 && gid < tail_rows) {
            const int tr = 256 + gid;
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int c0 = n0 + wn * 32 + ni * 8 + 2 * lid;
                store(tr, c0, tail_acc[ni][0]);
                store(tr, c0 + 1, tail_acc[ni][1]);
            }
        }
    }
}

void launch_q8_a16_mma_r132_t64_k64_a2(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    const Q8LinearOperands operands = q8_linear_operands(x, w);
    validate_q8_operands(operands);
    if (out.dtype != DType::BF16) {
        throw std::invalid_argument("q8 r132_t64 linear: output must be BF16");
    }
    if (operands.rows < 256 || operands.rows > 260 || operands.k != operands.padded_k ||
        (operands.k % 256) != 0) {
        throw std::invalid_argument("q8 r132_t64 linear: requires 256 <= M <= 260 and padding-free K % 256 == 0");
    }
    const std::int64_t out_stride = out.nb[1] / 2;
    const dim3 grid(2, static_cast<unsigned>(div_up(operands.tokens, kTailFoldBN)));
    auto* dst         = static_cast<__nv_bfloat16*>(out.data);
    const bool full_n = (operands.tokens % kTailFoldBN) == 0;
    const bool tail   = operands.rows > 256;
    const auto launch = [&]<bool FullN, bool HasTail>() {
        constexpr auto kernel = q8_a16_mma_r132_t64_k64_a2_kernel<FullN, HasTail>;
        static const cudaError_t configured =
            cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        CUDA_CHECK(configured);
        kernel<<<grid, kTailFoldThreads, 0, stream>>>(operands, dst, out_stride);
    };
    if (full_n && tail) {
        launch.template operator()<true, true>();
    } else if (full_n) {
        launch.template operator()<true, false>();
    } else if (tail) {
        launch.template operator()<false, true>();
    } else {
        launch.template operator()<false, false>();
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

Q8Launch select_q8_n260_k8192(std::int32_t tokens) {
    if (tokens <= 16) return launch_q8_a16_sliced_r16_t8_w8_s2_m3;
    if (tokens <= 80) return launch_q8_a16_sliced_r16_t16_w8_s2_m1;
    if (tokens <= 129) return launch_q8_a16_sliced_r16_t48_w4_s1;
    if (tokens <= 512) return launch_q8_a16_mma_r64x32_t64_k128_a1;
    if (tokens <= 2048) return launch_q8_a16_mma_r132_t64_k64_a2;
    return launch_q8_a16_mma_r128x64_t128_k64_a1;
}

} // namespace infernix::ops::detail
