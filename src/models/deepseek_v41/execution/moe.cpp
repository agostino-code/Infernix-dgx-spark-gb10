// infernix::models::deepseek_v41 - the MoE sub-block composition.

#include "models/deepseek_v41/execution/moe.h"

#include "models/deepseek_v41/execution/project.h"

#include "infernix/ops/act_quant.h"
#include "infernix/ops/moe_experts_vq.h"
#include "infernix/ops/moe_router.h"
#include "infernix/ops/residual_add.h"
#include "infernix/ops/swiglu_clamp.h"

namespace infernix::models::deepseek_v41::execution {

namespace {
constexpr float kRouteScale = 1.5F;
}

Tensor moe_forward(const MoeParameters& mp, const Tensor& x, std::int32_t hidden,
                   std::int32_t intermediate, std::int32_t experts, std::int32_t topk, float clamp,
                   WorkspaceArena& arena, cudaStream_t stream) {
    const std::int32_t T = x.ne[1];
    Tensor idx = arena.alloc(DType::I32, {topk, T});
    Tensor wt = arena.alloc(DType::FP32, {topk, T});
    ops::moe_router(x, mp.router, mp.router_bias, idx, wt, experts, topk, kRouteScale, arena);
    Tensor xq = arena.alloc(DType::BF16, {hidden, T});
    ops::act_quant(x, xq, 32);
    Tensor y = arena.alloc(DType::BF16, {hidden, T});
    ops::moe_experts_vq(xq, idx, wt, mp.experts_vq, y, topk, clamp, arena);
    Tensor g = arena.alloc(DType::BF16, {intermediate, T});
    Tensor u = arena.alloc(DType::BF16, {intermediate, T});
    project(xq, mp.shared_gate, g, arena, stream);
    project(xq, mp.shared_up, u, arena, stream);
    Tensor act = arena.alloc(DType::BF16, {intermediate, T});
    ops::swiglu_clamp(g, u, act, clamp);
    Tensor aq = arena.alloc(DType::BF16, {intermediate, T});
    ops::act_quant(act, aq, 32);
    Tensor sh = arena.alloc(DType::BF16, {hidden, T});
    project(aq, mp.shared_down, sh, arena, stream);
    ops::residual_add(sh, y, stream);
    return y;
}

}  // namespace infernix::models::deepseek_v41::execution
