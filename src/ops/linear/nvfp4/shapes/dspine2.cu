// Qwen4-35B-A3B DSpine2 drafter NVFP4 A16 shapes (block_scale_k16_m128x4_v1, A16Only).
#include "ops/linear/nvfp4/nvfp4_shapes.h"
#include "ops/linear/nvfp4/nvfp4_launch.cuh"
#include "ops/linear/nvfp4/nvfp4_instances.cuh"

namespace infernix::ops::detail {
namespace {

template <int N, int K>
struct DSpine2Nvfp4Shape {
    using Geometry = Nvfp4Geometry<N, K>;
    using Gemv =
        Nvfp4A16GemvSchedule<8, 2, 16, 4, Nvfp4ScaleAccess::StagedRaw, Nvfp4CodeCache::Default, 2>;
    using GemvR4Direct =
        Nvfp4A16GemvSchedule<4, 1, 16, 4, Nvfp4ScaleAccess::Direct, Nvfp4CodeCache::Default, 4>;
    using C2 = Nvfp4A16SimtSchedule<4, 1, 2, 16, 2, 1, Nvfp4SimtActivationAccess::TokenPacked,
                                    Nvfp4ScaleAccess::Direct, Nvfp4CodeCache::Default, 1,
                                    Nvfp4SimtBlockOrder::RowsContiguous, 1>;

    static Nvfp4Launch select_a16(int tokens) {
        if (tokens == 1) {
            if constexpr (N == 2048 && K == 2048) {
                return nvfp4_linear_a16_gemv<Geometry, GemvR4Direct>;
            } else {
                return nvfp4_linear_a16_gemv<Geometry, Gemv>;
            }
        }
        if constexpr (N == 4096 && K == 6144) {
            if (tokens <= 8) return nvfp4_linear_a16_sliced_k<Geometry, Nvfp4SlicedInstance<8, 16, 2>>;
        }
        if (tokens <= 2) return nvfp4_linear_a16_simt<Geometry, 2, C2, true>;
        if constexpr (N == 2048 && K == 6144) {
            // The layers' MLP down projection (GB10 cold-L2 route sweep).
            if (tokens <= 8) return nvfp4_linear_a16_sliced_k<Geometry, Nvfp4SlicedInstance<8, 8, 2>>;
            if (tokens <= 16) return nvfp4_linear_a16_sliced_k_dyn<Geometry, Nvfp4SlicedInstance<16, 8, 2, 2>>;
            if (tokens <= 24) return nvfp4_linear_a16_sliced_k_dyn<Geometry, Nvfp4SlicedInstance<24, 4, 2>>;
            if (tokens <= 32) return nvfp4_linear_a16_sliced_k_dyn<Geometry, Nvfp4SlicedInstance<32, 4, 2, 2>>;
            if (tokens <= 64) return nvfp4_linear_a16_mma<Geometry, Nvfp4A16MmaSchedule<32, 32, 128, 16, 16, 2, 2>>;
        } else if constexpr (N == 8192 && K == 2048) {
            // The GDN/attention query projection (GB10 cold-L2 route sweep).
            if (tokens <= 8) return nvfp4_linear_a16_sliced_k<Geometry, Nvfp4SlicedInstance<8, 8, 2>>;
            if (tokens <= 16) return nvfp4_linear_a16_sliced_k_dyn<Geometry, Nvfp4SlicedInstance<16, 16, 1>>;
            if (tokens <= 24) return nvfp4_linear_a16_sliced_k<Geometry, Nvfp4SlicedInstance<24, 8, 1>>;
            if (tokens <= 32) return nvfp4_linear_a16_mma<Geometry, Nvfp4A16MmaSchedule<32, 32, 128, 16, 16, 2, 2>>;
            if (tokens <= 64) return nvfp4_linear_a16_mma<Geometry, Nvfp4A16MmaSchedule<64, 64, 128, 32, 16, 2, 1>>;
        } else if constexpr (N == 10496 && K == 2048) {
            // The wide GDN/attention query projection (GB10 cold-L2 route sweep).
            if (tokens <= 8) return nvfp4_linear_a16_sliced_k_dyn<Geometry, Nvfp4SlicedInstance<8, 8, 2>>;
            if (tokens <= 16) return nvfp4_linear_a16_sliced_k<Geometry, Nvfp4SlicedInstance<16, 4, 2>>;
            if (tokens <= 24) return nvfp4_linear_a16_sliced_k_dyn<Geometry, Nvfp4SlicedInstance<24, 4, 1, 2>>;
            if (tokens <= 32) return nvfp4_linear_a16_sliced_k_dyn<Geometry, Nvfp4SlicedInstance<32, 4, 1, 2>>;
            if (tokens <= 64) return nvfp4_linear_a16_mma<Geometry, Nvfp4A16MmaSchedule<64, 64, 128, 32, 16, 2, 1>>;
            if (tokens <= 80) return nvfp4_linear_a16_mma<Geometry, Nvfp4A16MmaSchedule<64, 80, 128, 32, 16, 1, 2>>;
            if (tokens <= 96) return nvfp4_linear_a16_mma<Geometry, Nvfp4A16MmaSchedule<64, 96, 128, 32, 16, 1, 2>>;
        } else if constexpr (N == 4224 && K == 2048) {
            // The GDN reader projection (GB10 cold-L2 route sweep).
            if (tokens <= 8) return nvfp4_linear_a16_sliced_k<Geometry, Nvfp4SlicedInstance<8, 4, 2>>;
            if (tokens <= 16) return nvfp4_linear_a16_sliced_k_dyn<Geometry, Nvfp4SlicedInstance<16, 4, 1>>;
            if (tokens <= 24) return nvfp4_linear_a16_sliced_k<Geometry, Nvfp4SlicedInstance<24, 4, 2, 2>>;
            if (tokens <= 32) return nvfp4_linear_a16_mma<Geometry, Nvfp4A16MmaSchedule<32, 32, 128, 16, 16, 2, 2>>;
            if (tokens <= 64) return nvfp4_linear_a16_mma<Geometry, Nvfp4A16MmaSchedule<32, 64, 128, 16, 16, 1, 3>>;
        } else if constexpr (N == 2560 && K == 2048) {
            // Bridge embedding projection (GB10 cold-L2 route sweep: -14% to -50% over generic ladder).
            if (tokens <= 8) return nvfp4_linear_a16_sliced_k<Geometry, Nvfp4SlicedInstance<8, 4, 2>>;
            if (tokens <= 16) return nvfp4_linear_a16_sliced_k<Geometry, Nvfp4SlicedInstance<16, 4, 2>>;
            if (tokens <= 24) return nvfp4_linear_a16_sliced_k<Geometry, Nvfp4SlicedInstance<24, 4, 2, 2>>;
            if (tokens <= 32) return nvfp4_linear_a16_mma<Geometry, Nvfp4A16MmaSchedule<32, 16, 128, 16, 8, 2, 3>>;
            if (tokens <= 64) return nvfp4_linear_a16_mma<Geometry, Nvfp4A16MmaSchedule<64, 64, 128, 32, 16, 2, 1>>;
        } else if constexpr (N == 1536 && K == 2048) {
            // Bridge state projection (GB10 cold-L2 route sweep: -10% to -34% over generic ladder).
            if (tokens <= 8) return nvfp4_linear_a16_sliced_k<Geometry, Nvfp4SlicedInstance<8, 8, 2>>;
            if (tokens <= 16) return nvfp4_linear_a16_sliced_k_dyn<Geometry, Nvfp4SlicedInstance<16, 8, 2>>;
            if (tokens <= 24) return nvfp4_linear_a16_sliced_k<Geometry, Nvfp4SlicedInstance<24, 8, 1>>;
            if (tokens <= 32) return nvfp4_linear_a16_sliced_k_dyn<Geometry, Nvfp4SlicedInstance<32, 8, 1>>;
            if (tokens <= 64) return nvfp4_linear_a16_mma<Geometry, Nvfp4A16MmaSchedule<32, 32, 128, 16, 16, 2, 2>>;
        } else if constexpr (N == 6144 && K == 2048) {
            // Tail QKV projection (GB10 cold-L2 route sweep).
            if (tokens <= 8) return nvfp4_linear_a16_sliced_k_dyn<Geometry, Nvfp4SlicedInstance<8, 8, 2>>;
            if (tokens <= 16) return nvfp4_linear_a16_sliced_k_dyn<Geometry, Nvfp4SlicedInstance<16, 8, 2>>;
            if (tokens <= 32) return nvfp4_linear_a16_mma<Geometry, Nvfp4A16MmaSchedule<32, 32, 128, 16, 16, 2, 2>>;
            if (tokens <= 64) return nvfp4_linear_a16_mma<Geometry, Nvfp4A16MmaSchedule<64, 64, 128, 32, 16, 2, 1>>;
        } else if constexpr (N == 2048 && K == 2048) {
            // GDN output / tail down / tail output projection (GB10 cold-L2 route sweep).
            if (tokens <= 8) return nvfp4_linear_a16_sliced_k_dyn<Geometry, Nvfp4SlicedInstance<8, 8, 2>>;
            if (tokens <= 16) return nvfp4_linear_a16_sliced_k<Geometry, Nvfp4SlicedInstance<16, 4, 2>>;
            if (tokens <= 24) return nvfp4_linear_a16_sliced_k<Geometry, Nvfp4SlicedInstance<24, 8, 1>>;
            if (tokens <= 32) return nvfp4_linear_a16_mma<Geometry, Nvfp4A16MmaSchedule<32, 16, 128, 16, 8, 2, 3>>;
            if (tokens <= 64) return nvfp4_linear_a16_mma<Geometry, Nvfp4A16MmaSchedule<32, 32, 128, 16, 16, 2, 2>>;
        } else {
            if (tokens <= 8) return nvfp4_linear_a16_sliced_k_dyn<Geometry, Nvfp4SlicedInstance<8, 8, 2>>;
            if (tokens <= 16) return nvfp4_linear_a16_sliced_k_dyn<Geometry, Nvfp4SlicedInstance<16, 8, 2>>;
            if (tokens <= 24) return nvfp4_linear_a16_sliced_k_dyn<Geometry, Nvfp4SlicedInstance<32, 8, 1>>;
            if (tokens <= 32) return nvfp4_linear_a16_sliced_k_dyn<Geometry, Nvfp4SlicedInstance<32, 4, 2>>;
            if (tokens <= 48) return nvfp4_linear_a16_sliced_k_dyn<Geometry, Nvfp4SlicedInstance<32, 2, 2>>;
            if (tokens <= 64) return nvfp4_linear_a16_sliced_k_dyn<Geometry, Nvfp4SlicedInstance<64, 2, 2>>;
        }
        if (tokens <= 128)
            return nvfp4_linear_a16_mma<Geometry, Nvfp4A16MmaSchedule<64, 64, 128, 32, 16, 2, 1>>;
        return nvfp4_linear_a16_mma<Geometry, Nvfp4A16MmaSchedule<64, 128, 64, 64, 16, 2, 2>>;
    }

    static void launch_a16(const Tensor& x, const Weight& w, Tensor& y, cudaStream_t stream) {
        select_a16(x.ne[1])(x, w, y, stream);
    }

    static bool uses_a4(std::int32_t, std::int32_t) { return false; }
};

#define INFERNIX_DSPINE2_NVFP4_SHAPE(SYM, N, K)                                                    \
    const Nvfp4LinearShape SYM{N, K, DSpine2Nvfp4Shape<N, K>::launch_a16, nullptr,                 \
                               DSpine2Nvfp4Shape<N, K>::uses_a4};

} // namespace

INFERNIX_DSPINE2_NVFP4_SHAPE(kNvfp4N10496K2048, 10496, 2048)
INFERNIX_DSPINE2_NVFP4_SHAPE(kNvfp4N1536K2048, 1536, 2048)
INFERNIX_DSPINE2_NVFP4_SHAPE(kNvfp4N2048K12288, 2048, 12288)
INFERNIX_DSPINE2_NVFP4_SHAPE(kNvfp4N2048K2048, 2048, 2048)
INFERNIX_DSPINE2_NVFP4_SHAPE(kNvfp4N2048K6144, 2048, 6144)
INFERNIX_DSPINE2_NVFP4_SHAPE(kNvfp4N2560K2048, 2560, 2048)
// kNvfp4N3072K4096 is defined in shapes/nemochonk.cu (autotuned for GB10).
INFERNIX_DSPINE2_NVFP4_SHAPE(kNvfp4N4096K6144, 4096, 6144)
INFERNIX_DSPINE2_NVFP4_SHAPE(kNvfp4N4224K2048, 4224, 2048)
INFERNIX_DSPINE2_NVFP4_SHAPE(kNvfp4N6144K2048, 6144, 2048)
INFERNIX_DSPINE2_NVFP4_SHAPE(kNvfp4N8192K2048, 8192, 2048)

#undef INFERNIX_DSPINE2_NVFP4_SHAPE

} // namespace infernix::ops::detail
