#pragma once

// The per-sublayer projection helper: the ggml Q4_K skeleton linear (the exact A16 route) or the
// native BF16 linear.

#include "infernix/ops/ggml_linear.h"
#include "infernix/ops/linear.h"
#include "models/deepseek_v41/execution/parameters.h"

#include <cuda_runtime.h>

namespace infernix::models::deepseek_v41::execution {

inline void project(const Tensor& x, const LinearParameters& p, Tensor& out, WorkspaceArena& arena,
                    cudaStream_t stream) {
    if (p.is_ggml()) {
        ops::ggml_linear(x, p.ggml, out, nullptr, 0, arena, stream);
    } else {
        ops::linear(x, p.weight, out, p.policy, arena, stream);
    }
}

}  // namespace infernix::models::deepseek_v41::execution
