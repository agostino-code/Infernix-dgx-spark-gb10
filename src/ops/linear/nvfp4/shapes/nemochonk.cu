#include "ops/linear/nvfp4/nvfp4_shapes.h"
#include "ops/linear/nvfp4/nvfp4_launch.cuh"
#include "ops/linear/nvfp4/nvfp4_instances.cuh"

namespace infernix::ops::detail {
namespace {

// GB10-swept schedule for K in {1536, 3072} (4-slice sliced-K for T<=32, r64 pair at T>=52).
template <int N, int K>
struct NemochonkNvfp4ShapeSmallK {
    using Geometry = Nvfp4Geometry<N, K>;
    using Gemv =
        Nvfp4A16GemvSchedule<8, 2, 16, 4, Nvfp4ScaleAccess::StagedRaw, Nvfp4CodeCache::Default, 2>;

    static Nvfp4Launch select_a16(int tokens) {
        if (tokens == 1) return nvfp4_linear_a16_gemv<Geometry, Gemv>;
        if (tokens <= 8) return nvfp4_linear_a16_sliced_k<Geometry, Nvfp4SlicedInstance<8, 4, 2>>;
        if (tokens <= 16) return nvfp4_linear_a16_sliced_k<Geometry, Nvfp4SlicedInstance<16, 4, 1, 2>>;
        if (tokens <= 24) return nvfp4_linear_a16_sliced_k<Geometry, Nvfp4SlicedInstance<24, 4, 1, 2>>;
        if (tokens <= 32) return nvfp4_linear_a16_sliced_k<Geometry, Nvfp4SlicedInstance<32, 4, 1, 2>>;
        if (tokens <= 48) return nvfp4_linear_a16_mma<Geometry, Nvfp4A16MmaSchedule<32, 64, 128, 16, 16, 1, 3>>;
        if (tokens <= 64) return nvfp4_linear_a16_mma<Geometry, Nvfp4A16MmaSchedule<64, 64, 128, 32, 16, 2, 1>>;
        if (tokens <= 96) return nvfp4_linear_a16_mma<Geometry, Nvfp4A16MmaSchedule<64, 96, 128, 64, 16, 1, 2>>;
        if (tokens <= 192) return nvfp4_linear_a16_mma<Geometry, Nvfp4A16MmaSchedule<128, 64, 64, 64, 16, 2, 2>>;
        return nvfp4_linear_a16_mma<Geometry, Nvfp4A16MmaSchedule<64, 128, 64, 64, 16, 2, 2>>;
    }

    static void launch_a16(const Tensor& x, const Weight& w, Tensor& y, cudaStream_t stream) {
        select_a16(x.ne[1])(x, w, y, stream);
    }

    static bool uses_a4(std::int32_t, std::int32_t) { return false; }
};

// GB10-swept schedule for large K in {4096, 6144, 12288} (8-slice sliced-K for T<=16, r64 pair at T>=52).
template <int N, int K>
struct NemochonkNvfp4ShapeLargeK {
    using Geometry = Nvfp4Geometry<N, K>;
    using Gemv =
        Nvfp4A16GemvSchedule<8, 2, 16, 4, Nvfp4ScaleAccess::StagedRaw, Nvfp4CodeCache::Default, 2>;

    static Nvfp4Launch select_a16(int tokens) {
        if (tokens == 1) return nvfp4_linear_a16_gemv<Geometry, Gemv>;
        if (tokens <= 8) return nvfp4_linear_a16_sliced_k_dyn<Geometry, Nvfp4SlicedInstance<8, 8, 2>>;
        if (tokens <= 16) return nvfp4_linear_a16_sliced_k<Geometry, Nvfp4SlicedInstance<16, 8, 2, 2>>;
        if (tokens <= 24) return nvfp4_linear_a16_sliced_k<Geometry, Nvfp4SlicedInstance<24, 4, 2>>;
        if (tokens <= 48) return nvfp4_linear_a16_mma<Geometry, Nvfp4A16MmaSchedule<32, 16, 128, 16, 8, 2, 3>>;
        if (tokens <= 64) return nvfp4_linear_a16_mma<Geometry, Nvfp4A16MmaSchedule<32, 32, 128, 16, 16, 2, 2>>;
        if (tokens <= 192) return nvfp4_linear_a16_mma<Geometry, Nvfp4A16MmaSchedule<64, 64, 128, 32, 16, 1, 2>>;
        if (tokens <= 256) return nvfp4_linear_a16_mma<Geometry, Nvfp4A16MmaSchedule<64, 96, 64, 64, 16, 2, 2>>;
        return nvfp4_linear_a16_mma<Geometry, Nvfp4A16MmaSchedule<64, 128, 64, 64, 16, 2, 2>>;
    }

    static void launch_a16(const Tensor& x, const Weight& w, Tensor& y, cudaStream_t stream) {
        select_a16(x.ne[1])(x, w, y, stream);
    }

    static bool uses_a4(std::int32_t, std::int32_t) { return false; }
};

// Schedule for K = 768 (not divisible by 512).
template <int N, int K>
struct NemochonkNvfp4ShapeK768 {
    using Geometry = Nvfp4Geometry<N, K>;
    using Gemv =
        Nvfp4A16GemvSchedule<8, 2, 8, 4, Nvfp4ScaleAccess::StagedRaw, Nvfp4CodeCache::Default, 2>;

    static Nvfp4Launch select_a16(int tokens) {
        if (tokens == 1) return nvfp4_linear_a16_gemv<Geometry, Gemv>;
        if (tokens <= 48) return nvfp4_linear_a16_mma<Geometry, Nvfp4A16MmaSchedule<32, 16, 128, 16, 8, 2, 3>>;
        if (tokens <= 64) return nvfp4_linear_a16_mma<Geometry, Nvfp4A16MmaSchedule<32, 32, 128, 16, 16, 2, 2>>;
        if (tokens <= 192) return nvfp4_linear_a16_mma<Geometry, Nvfp4A16MmaSchedule<64, 64, 128, 32, 16, 1, 2>>;
        if (tokens <= 256) return nvfp4_linear_a16_mma<Geometry, Nvfp4A16MmaSchedule<64, 96, 64, 64, 16, 2, 2>>;
        return nvfp4_linear_a16_mma<Geometry, Nvfp4A16MmaSchedule<64, 128, 64, 64, 16, 2, 2>>;
    }

    static void launch_a16(const Tensor& x, const Weight& w, Tensor& y, cudaStream_t stream) {
        select_a16(x.ne[1])(x, w, y, stream);
    }

    static bool uses_a4(std::int32_t, std::int32_t) { return false; }
};

#define INFERNIX_NEMOCHONK_NVFP4_SMALL_K(SYM, N, K)                                                 \
    const Nvfp4LinearShape SYM{                                                                     \
        N, K, NemochonkNvfp4ShapeSmallK<N, K>::launch_a16, nullptr,                                 \
        NemochonkNvfp4ShapeSmallK<N, K>::uses_a4, launch_nvfp4_a4_pair_r64, 52,                     \
        nvfp4_linear_a16_gemv_rht16<NemochonkNvfp4ShapeSmallK<N, K>::Geometry,                      \
                                    NemochonkNvfp4ShapeSmallK<N, K>::Gemv>};

#define INFERNIX_NEMOCHONK_NVFP4_LARGE_K(SYM, N, K)                                                 \
    const Nvfp4LinearShape SYM{                                                                     \
        N, K, NemochonkNvfp4ShapeLargeK<N, K>::launch_a16, nullptr,                                 \
        NemochonkNvfp4ShapeLargeK<N, K>::uses_a4, launch_nvfp4_a4_pair_r64, 52,                     \
        nvfp4_linear_a16_gemv_rht16<NemochonkNvfp4ShapeLargeK<N, K>::Geometry,                      \
                                    NemochonkNvfp4ShapeLargeK<N, K>::Gemv>};

#define INFERNIX_NEMOCHONK_NVFP4_K768(SYM, N, K)                                                    \
    const Nvfp4LinearShape SYM{                                                                     \
        N, K, NemochonkNvfp4ShapeK768<N, K>::launch_a16, nullptr,                                   \
        NemochonkNvfp4ShapeK768<N, K>::uses_a4, launch_nvfp4_a4_pair, 65};

} // namespace

INFERNIX_NEMOCHONK_NVFP4_SMALL_K(kNvfp4N3072K3072, 3072, 3072)
INFERNIX_NEMOCHONK_NVFP4_SMALL_K(kNvfp4N9216K3072, 9216, 3072)
INFERNIX_NEMOCHONK_NVFP4_SMALL_K(kNvfp4N4608K3072, 4608, 3072)
INFERNIX_NEMOCHONK_NVFP4_SMALL_K(kNvfp4N3072K1536, 3072, 1536)
INFERNIX_NEMOCHONK_NVFP4_SMALL_K(kNvfp4N1536K3072, 1536, 3072)
INFERNIX_NEMOCHONK_NVFP4_SMALL_K(kNvfp4N4096K3072, 4096, 3072)
INFERNIX_NEMOCHONK_NVFP4_SMALL_K(kNvfp4N256K3072, 256, 3072)
INFERNIX_NEMOCHONK_NVFP4_SMALL_K(kNvfp4N512K3072, 512, 3072)
INFERNIX_NEMOCHONK_NVFP4_SMALL_K(kNvfp4N768K3072, 768, 3072)
INFERNIX_NEMOCHONK_NVFP4_SMALL_K(kNvfp4N12288K3072, 12288, 3072)
INFERNIX_NEMOCHONK_NVFP4_LARGE_K(kNvfp4N3072K4096, 3072, 4096)
INFERNIX_NEMOCHONK_NVFP4_LARGE_K(kNvfp4N3072K12288, 3072, 12288)
INFERNIX_NEMOCHONK_NVFP4_LARGE_K(kNvfp4N3072K6144, 3072, 6144)
INFERNIX_NEMOCHONK_NVFP4_K768(kNvfp4N3072K768, 3072, 768)

#undef INFERNIX_NEMOCHONK_NVFP4_SMALL_K
#undef INFERNIX_NEMOCHONK_NVFP4_LARGE_K
#undef INFERNIX_NEMOCHONK_NVFP4_K768

} // namespace infernix::ops::detail
