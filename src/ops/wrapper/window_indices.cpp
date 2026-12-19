// infernix::ops - DeepSeek-V4.1 sliding-window index generation wrapper: validation and launcher
// dispatch (ds41_ref.py window_idxs).
#include "infernix/ops/window_indices.h"

#include "ops/launcher/window_indices.h"

#include <cstdint>
#include <stdexcept>

namespace infernix::ops {

void window_indices(const Tensor& positions, Tensor& out, std::int32_t window) {
    if (window <= 0) {
        throw std::invalid_argument("window_indices: window must be positive");
    }
    if (positions.data == nullptr || positions.dtype != DType::I32 || positions.ne[0] <= 0 ||
        positions.ne[1] != 1 || positions.ne[2] != 1 || positions.ne[3] != 1 ||
        !positions.is_contiguous()) {
        throw std::invalid_argument("window_indices: positions must be contiguous I32 [T]");
    }
    const std::int32_t columns = positions.ne[0];
    if (out.data == nullptr || out.dtype != DType::I32 || out.ne[0] != window ||
        out.ne[1] != columns || out.ne[2] != 1 || out.ne[3] != 1 || !out.is_contiguous()) {
        throw std::invalid_argument("window_indices: out must be contiguous I32 [window, T]");
    }
    detail::window_indices_launch(positions, out, window, 0, nullptr);
}

}  // namespace infernix::ops
