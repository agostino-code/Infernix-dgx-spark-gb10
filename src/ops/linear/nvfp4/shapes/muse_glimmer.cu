#include "ops/linear/nvfp4/nvfp4_shapes.h"
#include "ops/linear/nvfp4/nvfp4_launch.cuh"
#include "ops/linear/nvfp4/nvfp4_instances.cuh"
#include "ops/linear/nvfp4/nvfp4_static_a4.h"

namespace infernix::ops::detail {
namespace {

template <int N, int K, bool A4>
struct MuseGlimmerNvfp4Shape {
    using Geometry = Nvfp4Geometry<N, K>;
    using Gemv = std::conditional_t<
        (K % 512) == 0,
        Nvfp4A16GemvSchedule<8, 2, 16, 4, Nvfp4ScaleAccess::StagedRaw, Nvfp4CodeCache::Default, 2>,
        Nvfp4A16GemvSchedule<8, 2, 8, 4, Nvfp4ScaleAccess::StagedRaw, Nvfp4CodeCache::Default, 2>>;

    static Nvfp4Launch select_a16(int tokens) {
        if (tokens == 1) return nvfp4_linear_a16_gemv<Geometry, Gemv>;
        if constexpr ((K % 512) == 0) {
            if (tokens <= 8) return nvfp4_linear_a16_sliced_k_dyn<Geometry, Nvfp4SlicedInstance<8, 8, 2>>;
            if (tokens <= 16) return nvfp4_linear_a16_sliced_k_dyn<Geometry, Nvfp4SlicedInstance<16, 8, 2, 2>>;
            if (tokens <= 24) return nvfp4_linear_a16_sliced_k_dyn<Geometry, Nvfp4SlicedInstance<24, 4, 2>>;
        } else {
            if (tokens <= 24) return nvfp4_linear_a16_mma<Geometry, Nvfp4A16MmaSchedule<32, 16, 128, 16, 8, 2, 3>>;
        }
        if (tokens <= 48) return nvfp4_linear_a16_mma<Geometry, Nvfp4A16MmaSchedule<32, 16, 128, 16, 8, 2, 3>>;
        if (tokens <= 64) return nvfp4_linear_a16_mma<Geometry, Nvfp4A16MmaSchedule<32, 32, 128, 16, 16, 2, 2>>;
        if (tokens <= 192) return nvfp4_linear_a16_mma<Geometry, Nvfp4A16MmaSchedule<64, 64, 128, 32, 16, 1, 2>>;
        if (tokens <= 256) return nvfp4_linear_a16_mma<Geometry, Nvfp4A16MmaSchedule<64, 96, 64, 64, 16, 2, 2>>;
        return nvfp4_linear_a16_mma<Geometry, Nvfp4A16MmaSchedule<64, 128, 64, 64, 16, 2, 2>>;
    }

    static void launch_a16(const Tensor& x, const Weight& w, Tensor& y, cudaStream_t stream) {
        refuse_nvfp4_static_a4_as_a16(w);
        select_a16(x.ne[1])(x, w, y, stream);
    }

    // Muse's calibrated MLP matrices use a static 4-bit activation scale at every width. The
    // drafter's uncalibrated matrices of the same shapes stay A16 (A4=false) and never use this
    // route; the A16 launch refuses a calibrated matrix instead of skipping its quantizer.
    static Nvfp4A4Route select_a4(std::int32_t tokens) {
        if constexpr (N == 39936 && K == 6656) {
            using T16R64            = Nvfp4A4MmaSchedule<16, 64, 256, 1, 4, 2, 2>;
            using T32R128           = Nvfp4A4MmaSchedule<32, 128, 256, 2, 4, 2, 1>;
            using T64R128           = Nvfp4A4MmaSchedule<64, 128, 256, 4, 4, 2, 1>;
            using T128R128Pipelined = Nvfp4A4MmaSchedule<128, 128, 256, 4, 2, 2, 1>;
            using T128R128Resident  = Nvfp4A4MmaSchedule<128, 128, 256, 4, 2, 1, 2>;
            if (tokens >= 256) return nvfp4_a4_tma_reciprocal_route<Nvfp4ScaleLayout::Tiled256>();
            if (tokens <= 16) return nvfp4_a4_mma_route<Geometry, T16R64>();
            if (tokens <= 32) return nvfp4_a4_mma_route<Geometry, T32R128>();
            if (tokens <= 64) return nvfp4_a4_mma_route<Geometry, T64R128>();
            if (tokens <= 128) return nvfp4_a4_mma_route<Geometry, T128R128Pipelined>();
            return nvfp4_a4_mma_route<Geometry, T128R128Resident>();
        } else if constexpr (N == 6656 && K == 19968) {
            using T16R64  = Nvfp4A4MmaSchedule<16, 64, 256, 1, 4, 2, 2>;
            using T32R64  = Nvfp4A4MmaSchedule<32, 64, 256, 2, 4, 2, 2>;
            using T32R128 = Nvfp4A4MmaSchedule<32, 128, 256, 2, 4, 2, 1>;
            using T64R128 = Nvfp4A4MmaSchedule<64, 128, 256, 4, 2, 2, 1>;
            if (tokens <= 16) return nvfp4_a4_mma_route<Geometry, T16R64>();
            if (tokens <= 64) return nvfp4_a4_mma_route<Geometry, T32R64>();
            if (tokens <= 128) return nvfp4_a4_mma_route<Geometry, T32R128>();
            if (tokens <= 192) return nvfp4_a4_mma_route<Geometry, T64R128>();
            if (nvfp4_n6656_k19968_tma_layout(tokens) == Nvfp4ScaleLayout::Tiled128) {
                return nvfp4_a4_tma_reciprocal_route<Nvfp4ScaleLayout::Tiled128>();
            }
            return nvfp4_a4_tma_reciprocal_route<Nvfp4ScaleLayout::Tiled256>();
        } else {
            (void)tokens;
            return nvfp4_a4_tma_route<Nvfp4ScaleLayout::Tiled256>();
        }
    }

    static void launch_a4(const Tensor& x, const Weight& w, Tensor& y, Nvfp4A4Workspace scratch,
                          cudaStream_t stream) {
        launch_nvfp4_a4<select_a4>(x, w, y, scratch, stream);
    }

    static void launch_invariant(const Tensor& x, const Weight& w, Tensor& y, cudaStream_t stream) {
        const int tokens = x.ne[1];
        if (tokens <= 8)
            return nvfp4_linear_a16_sliced_k_dyn<Geometry, Nvfp4SlicedInstance<8, 8, 2>>(x, w, y,
                                                                                         stream);
        if (tokens <= 16)
            return nvfp4_linear_a16_sliced_k_dyn<Geometry, Nvfp4SlicedInstance<16, 8, 2, 2>>(
                x, w, y, stream);
        nvfp4_linear_a16_sliced_k_dyn<Geometry, Nvfp4SlicedInstance<64, 8, 1>>(x, w, y, stream);
    }

    static bool uses_a4(std::int32_t, std::int32_t) { return A4; }
};

#define INFERNIX_MUSE_GLIMMER_NVFP4_SHAPE(SYM, N, K, A4)                                           \
    const Nvfp4LinearShape SYM{N,                                                                  \
                               K,                                                                  \
                               MuseGlimmerNvfp4Shape<N, K, A4>::launch_a16,                        \
                               A4 ? MuseGlimmerNvfp4Shape<N, K, A4>::launch_a4 : nullptr,          \
                               MuseGlimmerNvfp4Shape<N, K, A4>::uses_a4,                           \
                               nullptr,                                                            \
                               0,                                                                  \
                               nullptr,                                                            \
                               ((K % 512) == 0) ? MuseGlimmerNvfp4Shape<N, K, A4>::launch_invariant \
                                                : nullptr};

} // namespace

INFERNIX_MUSE_GLIMMER_NVFP4_SHAPE(kNvfp4N8704K6656, 8704, 6656, false)
INFERNIX_MUSE_GLIMMER_NVFP4_SHAPE(kNvfp4N6656K4096, 6656, 4096, false)
INFERNIX_MUSE_GLIMMER_NVFP4_SHAPE(kNvfp4N39936K6656, 39936, 6656, true)
INFERNIX_MUSE_GLIMMER_NVFP4_SHAPE(kNvfp4N6656K19968, 6656, 19968, true)
INFERNIX_MUSE_GLIMMER_NVFP4_SHAPE(kNvfp4N6656K33280, 6656, 33280, false)
INFERNIX_MUSE_GLIMMER_NVFP4_SHAPE(kNvfp4N8960K1536, 8960, 1536, false)

#undef INFERNIX_MUSE_GLIMMER_NVFP4_SHAPE

} // namespace infernix::ops::detail
