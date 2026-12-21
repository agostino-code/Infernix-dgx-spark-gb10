#include "ops/linear/nvfp4/nvfp4_shapes.h"
#include "ops/linear/nvfp4/nvfp4_launch.cuh"
#include "ops/linear/nvfp4/nvfp4_instances.cuh"

namespace infernix::ops::detail {
namespace {

template <int N, int K>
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
        select_a16(x.ne[1])(x, w, y, stream);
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

    static bool uses_a4(std::int32_t, std::int32_t) { return false; }
};

#define INFERNIX_MUSE_GLIMMER_NVFP4_SHAPE(SYM, N, K)                                               \
    const Nvfp4LinearShape SYM{N,                                                                  \
                               K,                                                                  \
                               MuseGlimmerNvfp4Shape<N, K>::launch_a16,                            \
                               nullptr,                                                            \
                               MuseGlimmerNvfp4Shape<N, K>::uses_a4,                               \
                               nullptr,                                                            \
                               0,                                                                  \
                               nullptr,                                                            \
                               ((K % 512) == 0) ? MuseGlimmerNvfp4Shape<N, K>::launch_invariant    \
                                                : nullptr};

} // namespace

INFERNIX_MUSE_GLIMMER_NVFP4_SHAPE(kNvfp4N8704K6656, 8704, 6656)
INFERNIX_MUSE_GLIMMER_NVFP4_SHAPE(kNvfp4N6656K4096, 6656, 4096)
INFERNIX_MUSE_GLIMMER_NVFP4_SHAPE(kNvfp4N39936K6656, 39936, 6656)
INFERNIX_MUSE_GLIMMER_NVFP4_SHAPE(kNvfp4N6656K19968, 6656, 19968)
INFERNIX_MUSE_GLIMMER_NVFP4_SHAPE(kNvfp4N6656K33280, 6656, 33280)
INFERNIX_MUSE_GLIMMER_NVFP4_SHAPE(kNvfp4N8960K1536, 8960, 1536)

#undef INFERNIX_MUSE_GLIMMER_NVFP4_SHAPE

} // namespace infernix::ops::detail
