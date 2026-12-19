#pragma once

#include "core/tensor.h"

#include <cstdint>

namespace infernix::ops {

/**
 * DeepSeek-V4.1 sliding-window index generation (design §4; ds41_ref.py `window_idxs`). For
 * every query position t with absolute position p = positions[t] and every window slot j in
 * [0, window):
 *
 *     out[j, t] = (p - window + 1 + j >= 0) ? p - window + 1 + j : -1
 *
 * The valid entries are the query's previous window-1 positions and itself, in ascending order
 * (the reference places the same set at the start of a row of min(s, window) entries; -1 selects
 * nothing and the sparse attention is order independent). positions is contiguous I32 [T] with
 * values >= 0; out is contiguous I32 [window, T]; window > 0. The mapping is exact.
 */
void window_indices(const Tensor& positions, Tensor& out, std::int32_t window);

}  // namespace infernix::ops
