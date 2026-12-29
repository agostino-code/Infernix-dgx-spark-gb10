// The tensor-core route of projection_fp32 for BF16 vocabulary heads at 1..16 columns: the BF16 sliced-K
// MMA tile with an FP32 output. BF16 products are exact in FP32 and the MMA accumulates in FP32, so the
// Op's bound holds; one route serves every width, so a column's bits do not depend on the call's width
// (up to 16). The head's logits cost one read of its weights at every width: 701-708 us for
// [248320, 2560] against the narrow SIMT mapping's 1.05 ms at 8 columns and 1.5 ms at 9-16.

#include "ops/projection_fp32/projection_fp32_mma.h"

#include "ops/linear/bf16/bf16_instances.cuh"
#include "ops/linear/bf16/bf16_launch.cuh"
#include "ops/linear/bf16/bf16_a16_tma_mma.cuh"
#include "ops/linear/common/epilogue.cuh"

namespace infernix::ops::detail {
namespace {

struct ProjectionFp32Output {
    float* data;
    std::int32_t rows;

    __device__ __forceinline__ void store(int row, int token, float value) const {
        data[static_cast<std::int64_t>(token) * rows + row] = value;
    }
};

using HeadSchedule   = Bf16A16SlicedKMmaSchedule<32, 16, 4, 64, 2, Cache::cg, Cache::ca, 2>;
using HeadSchedule32 = Bf16A16SlicedKMmaSchedule<32, 32, 4, 64, 2, Cache::cg, Cache::ca, 2>;

using RouterR16T8K256  = Bf16A16SlicedKMmaSchedule<16, 8, 8, 32, 2, Cache::cg, Cache::ca, 2>;
using RouterR16T16K256 = Bf16A16SlicedKMmaSchedule<16, 16, 8, 32, 2, Cache::cg, Cache::ca, 2>;
using RouterR16T32K256 = Bf16A16SlicedKMmaSchedule<16, 32, 8, 32, 2, Cache::cg, Cache::ca, 2>;
using RouterR16T8K64   = Bf16A16SlicedKMmaSchedule<16, 8, 4, 16, 2, Cache::cg, Cache::ca, 2>;
using RouterR16T16K64  = Bf16A16SlicedKMmaSchedule<16, 16, 4, 16, 2, Cache::cg, Cache::ca, 2>;
using RouterR16T32K64  = Bf16A16SlicedKMmaSchedule<16, 32, 4, 16, 2, Cache::cg, Cache::ca, 2>;

// Fuses the sliced-K router MMA with a single trailing SIMT row (e.g. shared_score) into one
// launch: CTAs [0, mma_blocks) compute rows [0, rows) via bf16_a16_sliced_k_mma_body; CTAs
// [mma_blocks, mma_blocks + tail_blocks) compute row `rows` with projection_fp32's exact
// lane-chunk order and warp butterfly so its bits equal projection_fp32's.
template <class Schedule>
__global__ __launch_bounds__(
    Schedule::kThreads,
    gb10_bf16_clamp_min_blocks(Schedule::kMinBlocksPerSm,
                               bf16_mma_shared_bytes<Schedule, LinearIdentityEpilogue>)) void
projection_router_fused_tail_kernel(const __nv_bfloat16* x,
                                    const __nv_bfloat16* __restrict__ weight,
                                    const __nv_bfloat16* __restrict__ tail_weight,
                                    ProjectionFp32Output output, int rows, int input_rows,
                                    int tokens, int row_tiles, int mma_blocks) {
    extern __shared__ __align__(16) unsigned char shared_raw[];
    const int cta = static_cast<int>(blockIdx.x);
    if (cta >= mma_blocks) {
        constexpr int kTailWarps     = Schedule::kThreads / 32;
        constexpr int kMaxLaneChunks = 3072 / 8 / 32;
        auto* w_staged               = reinterpret_cast<uint4*>(shared_raw);
        const int chunks             = input_rows / 8;
        const int tid                = static_cast<int>(threadIdx.x);
        const int warp               = tid >> 5;
        const int lane               = tid & 31;
        const int column             = (cta - mma_blocks) * kTailWarps + warp;
        const auto* ws               = reinterpret_cast<const uint4*>(tail_weight);
        for (int c = tid; c < chunks; c += Schedule::kThreads) { w_staged[c] = ws[c]; }
        pdl::enter_streaming();
        __syncthreads();
        if (column < tokens) {
            const auto* xs = reinterpret_cast<const uint4*>(
                pdl::after_wait_restrict(x) + static_cast<std::size_t>(column) * input_rows);
            uint4 x_loaded[kMaxLaneChunks];
#pragma unroll
            for (int i = 0; i < kMaxLaneChunks; ++i) {
                const int chunk = lane + 32 * i;
                if (chunk < chunks) { x_loaded[i] = xs[chunk]; }
            }
            float sum = 0.0F;
#pragma unroll
            for (int i = 0; i < kMaxLaneChunks; ++i) {
                const int chunk = lane + 32 * i;
                if (chunk >= chunks) { break; }
                const uint4 wp = w_staged[chunk];
                const uint4 xp = x_loaded[i];
                const auto* wv = reinterpret_cast<const __nv_bfloat16*>(&wp);
                const auto* xv = reinterpret_cast<const __nv_bfloat16*>(&xp);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    sum = fmaf(__bfloat162float(wv[j]), __bfloat162float(xv[j]), sum);
                }
            }
            for (int offset = 16; offset > 0; offset >>= 1) {
                sum += __shfl_xor_sync(0xFFFFFFFFU, sum, offset);
            }
            if (lane == 0) { output.store(rows, column, sum); }
        }
        pdl::trigger_dependents();
        return;
    }
    pdl::enter_streaming();
    const int row_tile   = cta % row_tiles;
    const int token_tile = cta / row_tiles;
    bf16_a16_sliced_k_mma_body<Schedule>(x, weight, output, LinearIdentityEpilogue{}, rows,
                                         input_rows, tokens, row_tile,
                                         token_tile * Schedule::kBlockTokens, shared_raw);
}

template <class Schedule>
void launch_router_fused_tail(const Bf16A16Operands& p, const __nv_bfloat16* tail_weight,
                              ProjectionFp32Output output, cudaStream_t stream) {
    validate_bf16_operands<Schedule>(p);
    static constexpr auto kernel = projection_router_fused_tail_kernel<Schedule>;
    const int bytes = bf16_prepare_shared<bf16_mma_shared_bytes<Schedule, LinearIdentityEpilogue>, kernel>();
    const int row_tiles   = p.rows / Schedule::kBlockRows;
    const int token_tiles = div_up(p.tokens, Schedule::kBlockTokens);
    const int mma_blocks  = row_tiles * token_tiles;
    const int tail_warps  = Schedule::kThreads / 32;
    const int tail_blocks = div_up(p.tokens, tail_warps);
    CUDA_CHECK(pdl::launch_with(
        pdl::Dependency::Serialized,
        {dim3(static_cast<unsigned>(mma_blocks + tail_blocks)), dim3(Schedule::kThreads),
         static_cast<std::size_t>(bytes), stream},
        kernel, p.x, p.weight, tail_weight, output, p.rows, p.k, p.tokens, row_tiles, mma_blocks));
}

} // namespace

bool projection_fp32_bf16_wide_mma_supported(int rows, int k) noexcept {
    return rows > 0 && rows % Bf16A16TmaR64T64K64S3::kBlockRows == 0 && k % Bf16A16TmaR64T64K64S3::kBlockK == 0;
}

// Below 64 columns: the sliced-K BF16 tile on BlockRows = 16 (using BlockTokens = 8 for small
// row counts <= 512 so 256-row routers fill 48+ SMs on GB10 while keeping identical K-reduction
// bits across all widths 1..63); 64..8,192 columns: 64-token TMA tiles; above 8,192: 128-token TMA.
void projection_fp32_bf16_wide_mma(const Tensor& x, const void* weight, int rows, int out_rows, float* out,
                                   cudaStream_t stream) {
    const Bf16A16Operands p{static_cast<const __nv_bfloat16*>(x.data), static_cast<const __nv_bfloat16*>(weight),
                            rows, static_cast<int>(x.ne[0]), static_cast<int>(x.ne[1])};
    const ProjectionFp32Output output{out, out_rows};
    if (p.tokens < 64) {
        if (p.k % 256 == 0) {
            if (rows <= 512) {
                launch_bf16_a16_sliced_k_mma<RouterR16T8K256>(p, output, LinearIdentityEpilogue{}, stream);
            } else if (p.tokens <= 16) {
                launch_bf16_a16_sliced_k_mma<RouterR16T16K256>(p, output, LinearIdentityEpilogue{}, stream);
            } else {
                launch_bf16_a16_sliced_k_mma<RouterR16T32K256>(p, output, LinearIdentityEpilogue{}, stream);
            }
        } else {
            if (rows <= 512) {
                launch_bf16_a16_sliced_k_mma<RouterR16T8K64>(p, output, LinearIdentityEpilogue{}, stream);
            } else if (p.tokens <= 16) {
                launch_bf16_a16_sliced_k_mma<RouterR16T16K64>(p, output, LinearIdentityEpilogue{}, stream);
            } else {
                launch_bf16_a16_sliced_k_mma<RouterR16T32K64>(p, output, LinearIdentityEpilogue{}, stream);
            }
        }
        return;
    }
    if (p.tokens > 512 && rows <= 2048) {
        launch_bf16_a16_tma_mma<Bf16A16TmaR64T128K64S2Rows>(p, output, LinearIdentityEpilogue{}, stream);
    } else if (p.tokens <= 8192) {
        launch_bf16_a16_tma_mma<Bf16A16TmaR64T64K64S3>(p, output, LinearIdentityEpilogue{}, stream);
    } else {
        launch_bf16_a16_tma_mma<Bf16A16TmaR64T128K64S2>(p, output, LinearIdentityEpilogue{}, stream);
    }
}

void projection_fp32_bf16_wide_mma_with_tail(const Tensor& x, const void* weight, int rows,
                                             const void* tail_weight, int out_rows, float* out,
                                             cudaStream_t stream) {
    const Bf16A16Operands p{static_cast<const __nv_bfloat16*>(x.data), static_cast<const __nv_bfloat16*>(weight),
                            rows, static_cast<int>(x.ne[0]), static_cast<int>(x.ne[1])};
    const ProjectionFp32Output output{out, out_rows};
    const auto* tail = static_cast<const __nv_bfloat16*>(tail_weight);
    if (p.k % 256 == 0) {
        if (rows <= 512) {
            launch_router_fused_tail<RouterR16T8K256>(p, tail, output, stream);
        } else if (p.tokens <= 16) {
            launch_router_fused_tail<RouterR16T16K256>(p, tail, output, stream);
        } else {
            launch_router_fused_tail<RouterR16T32K256>(p, tail, output, stream);
        }
    } else {
        if (rows <= 512) {
            launch_router_fused_tail<RouterR16T8K64>(p, tail, output, stream);
        } else if (p.tokens <= 16) {
            launch_router_fused_tail<RouterR16T16K64>(p, tail, output, stream);
        } else {
            launch_router_fused_tail<RouterR16T32K64>(p, tail, output, stream);
        }
    }
}

bool projection_fp32_bf16_mma_supported(int rows, int k, int columns) noexcept {
    return columns >= 1 && columns <= kProjectionMmaMaxColumns && rows % HeadSchedule::kBlockRows == 0 &&
           k % HeadSchedule::kBlockK == 0;
}

void projection_fp32_bf16_mma(const Tensor& x, const void* weight, int rows, Tensor& out, cudaStream_t stream) {
    const Bf16A16Operands p{static_cast<const __nv_bfloat16*>(x.data), static_cast<const __nv_bfloat16*>(weight),
                            rows, static_cast<int>(x.ne[0]), static_cast<int>(x.ne[1])};
    const ProjectionFp32Output output{static_cast<float*>(out.data), rows};
    if (p.tokens <= 16) {
        launch_bf16_a16_sliced_k_mma<HeadSchedule>(p, output, LinearIdentityEpilogue{}, stream);
    } else {
        launch_bf16_a16_sliced_k_mma<HeadSchedule32>(p, output, LinearIdentityEpilogue{}, stream);
    }
}

} // namespace infernix::ops::detail
