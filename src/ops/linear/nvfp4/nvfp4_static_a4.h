#pragma once
#include "core/tensor.h"
#include "core/weight.h"
#include "ops/linear/nvfp4/nvfp4_layout.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <stdexcept>

namespace infernix::ops::detail {
// A shape whose matrix ModelOpt calibrated with a static 4-bit activation quantizer (Muse Glimmer 1.5's MLP). The
// quantizer is part of the model's represented arithmetic, so a calibrated matrix (Weight::input_scale set) runs 4-bit
// activations at every width, and a call whose policy does not admit them is refused instead of skipping the quantizer.
// The model's DFlash2 drafter has uncalibrated matrices of the same shapes, which run 16-bit activations.
//
// Every width encodes with the reciprocal quotient and every A4 tile sums K in one order, so a column's output bits
// depend on that column alone: one token decoded, a verification round and any prompt split agree.
inline void refuse_nvfp4_static_a4_as_a16(const Weight& w) {
    if (w.input_scale != 0.0F) {
        throw std::invalid_argument(
            "nvfp4 linear: a statically calibrated W4A4 matrix needs a policy that admits 4-bit activations");
    }
}

inline bool nvfp4_static_a4_every_width(std::int32_t, std::int32_t) { return true; }

// The down projection [6656,19968]'s tensor-map tile, of 128 tokens or 256. On GB10 (48 SMs),
// T <= 256 uses 64-row Tiled128 (2 blk/SM), and T = 257..512 uses 128-row 4-stage Tiled128 narrow
// (208 CTAs = 4.33 waves, eliminating Tiled256's 104-CTA 2.17-wave 38.5% tail while sharing each
// weight tile across all 4 token tiles); from T > 512 upward, Tiled256 avoids re-reading weights.
inline Nvfp4ScaleLayout nvfp4_n6656_k19968_tma_layout(std::int32_t tokens) {
    return tokens <= 512 ? Nvfp4ScaleLayout::Tiled128 : Nvfp4ScaleLayout::Tiled256;
}
} // namespace infernix::ops::detail
