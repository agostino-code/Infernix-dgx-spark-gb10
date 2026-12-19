#pragma once

// The DeepSeek-V4.1 MoE sub-block (design §7): the FP32 router (sqrt-softplus, top-k on
// score + bias, weights normalized x 1.5), act_quant(x), the VQ routed experts, the shared
// expert (gate/up, swiglu_clamp, act_quant, down) and the sum. Shared by the 40 text layers
// (384 experts, top-6) and the 3 DSpark towers (128, top-3).

#include "core/arena.h"
#include "models/deepseek_v41/execution/parameters.h"

#include <cuda_runtime.h>

namespace infernix::models::deepseek_v41::execution {

// x BF16 [hidden, T]; returns the BF16 output [hidden, T] (allocated in the caller's arena
// scope). `intermediate` is the expert width, `experts`/`topk` the routing, `clamp` the SwiGLU
// limit.
Tensor moe_forward(const MoeParameters& mp, const Tensor& x, std::int32_t hidden,
                   std::int32_t intermediate, std::int32_t experts, std::int32_t topk, float clamp,
                   WorkspaceArena& arena, cudaStream_t stream);

}  // namespace infernix::models::deepseek_v41::execution
