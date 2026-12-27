#pragma once

#include "core/arena.h"
#include "core/tensor.h"
#include "core/weight.h"
#include "infernix/ops/direction_cut.h"
#include "models/muse_glimmer/geometry.h"

#include <cuda_runtime_api.h>

#include <cstdint>

namespace infernix::models::muse_glimmer::residual_rms {

enum class Route : std::uint8_t { Fused, ShapeFallback, DeviceFallback };
inline constexpr std::int32_t kMaxRows = static_cast<std::int32_t>(kTargetWindow);
inline constexpr float kPostEps = 1e-8F, kNextEps = 1e-5F;

struct Receipt {
    Route route;
    std::uint32_t rows = 0, launches = 0;
};

[[nodiscard]] constexpr Route select(std::int32_t features, std::int32_t rows, int capability) noexcept {
    if (features != static_cast<std::int32_t>(kTargetHiddenSize) || rows < 1 || rows > kMaxRows) {
        return Route::ShapeFallback;
    }
    return (capability == 120 || capability == 121) ? Route::Fused : Route::DeviceFallback;
}

// Private ModelOpt target glue, not an Engine route. For pinned dimensions:
// residual <- bf16(residual + bf16(RMSOffset(branch, post_gain, 1e-8)));
// next <- bf16(RMSOffset(residual, next_gain, 1e-5)).
// Separate BF16 buffers [6656,rows]; gains [6656]. Nothing is enqueued on fallback.
// Matching geometry with invalid views throws before touching outputs.
//
// An active `cut` (--ablate, docs/ablate.md) takes the direction's part out of the normed branch y before the add:
// residual <- bf16(residual + (y - fl32(alpha c) d)), c = d . y in FP32 in the norm's own order, the difference one FMA and
// unrounded. It is an instance of its own; a column whose lane is not cut (lane_on) keeps the plain instance's bits.
[[nodiscard]] Receipt try_fused(const Tensor& branch, const Tensor& post_gain, Tensor& residual,
                                const Tensor& next_gain, Tensor& next, int capability, cudaStream_t stream,
                                const ops::DirectionCut& cut = {});

struct PreencodedColumnTerms {
    void* codes               = nullptr;
    void* scales              = nullptr;
    float* inverse            = nullptr;
    std::int64_t code_plane   = 0;
    std::int64_t scale_plane  = 0;
};

// Bit-exact consumer fusion of post_residual_next with 2-term Tiled128 column-terms encoding for
// H = 6656 (qkvg prompt calls > 128 tokens): updates `residual` identically and writes the 2-term
// NVFP4 activation planes directly from shared memory without materializing `next` in DRAM.
[[nodiscard]] Receipt try_fused_column_terms(const Tensor& branch, const Tensor& post_gain,
                                             Tensor& residual, const Tensor& next_gain,
                                             WorkspaceArena& workspace, PreencodedColumnTerms& terms,
                                             int capability, cudaStream_t stream,
                                             const ops::DirectionCut& cut = {});

void launch_qkvg_column_terms(const Weight& qkvg, const PreencodedColumnTerms& terms, Tensor& out,
                              cudaStream_t stream);

} // namespace infernix::models::muse_glimmer::residual_rms
