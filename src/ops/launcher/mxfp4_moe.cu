// infernix::ops - one-token NemoChonk latent MoE launcher.
#include "ops/launcher/mxfp4_moe.h"

#include "ops/kernel/mxfp4_moe.cuh"
#include "ops/kernel/mxfp4_moe_prefill.cuh"
#include "core/device.h"
#include "core/pdl.cuh"

#include <algorithm>
#include <cstdint>

namespace infernix::ops::detail {

void mxfp4_moe_batch_launch(const Tensor& x, const Tensor& idx, const Tensor& wt,
                            const Tensor& table, std::int32_t experts, std::int32_t topk,
                            std::int32_t latent, std::int32_t inter, float clamp_scale,
                            Tensor& act, Tensor& part, Tensor& acc, cudaStream_t stream,
                            WorkspaceArena* workspace) {
    constexpr std::int32_t kWarps       = 8;
    constexpr std::int32_t kRowsPerCta  = kWarps * 2;
    constexpr std::int32_t kThreads     = 32 * kWarps;
    const std::int32_t tokens           = x.ne[1];
    const std::int32_t total            = topk * tokens;

    const std::size_t up_dedup_smem   = static_cast<std::size_t>(4) * latent * sizeof(__nv_bfloat16);
    const std::size_t down_dedup_smem = static_cast<std::size_t>(4) * inter * sizeof(__nv_bfloat16);
    const bool use_dedup =
        (workspace != nullptr) && (tokens > 1) && (tokens <= 8) && (total <= 80) &&
        (up_dedup_smem <= 49152) && (down_dedup_smem <= 49152);

    if (use_dedup) {
        auto scope = workspace->scope();
        Tensor u_expert   = workspace->alloc(DType::I32, {total});
        Tensor u_count    = workspace->alloc(DType::I32, {total});
        Tensor u_slots    = workspace->alloc(DType::I32, {total * 8});
        Tensor u_toks     = workspace->alloc(DType::I32, {total * 8});
        Tensor num_unique = workspace->alloc(DType::I32, {1});

        const pdl::LaunchConfig grp_cfg{dim3(1), dim3(32), 0, stream};
        CUDA_CHECK(pdl::launch_with(
            pdl::Dependency::Serialized, grp_cfg, mxfp4_moe_group_small_kernel,
            static_cast<const std::int32_t*>(idx.data),
            static_cast<std::int32_t*>(u_expert.data),
            static_cast<std::int32_t*>(u_count.data),
            static_cast<std::int32_t*>(u_slots.data),
            static_cast<std::int32_t*>(u_toks.data),
            static_cast<std::int32_t*>(num_unique.data), experts, topk, tokens));

        const pdl::LaunchConfig up_cfg{
            dim3(static_cast<std::uint32_t>((inter + kRowsPerCta - 1) / kRowsPerCta),
                 static_cast<std::uint32_t>(total)),
            dim3(kThreads), up_dedup_smem, stream};
        CUDA_CHECK(pdl::launch_with(
            pdl::Dependency::Serialized, up_cfg, mxfp4_moe_up_dedup_kernel<kWarps>,
            static_cast<const __nv_bfloat16*>(x.data),
            static_cast<const std::uint64_t*>(table.data),
            static_cast<const std::int32_t*>(u_expert.data),
            static_cast<const std::int32_t*>(u_count.data),
            static_cast<const std::int32_t*>(u_slots.data),
            static_cast<const std::int32_t*>(u_toks.data),
            static_cast<const std::int32_t*>(num_unique.data),
            static_cast<__nv_bfloat16*>(act.data), latent, inter, clamp_scale));

        const pdl::LaunchConfig down_cfg{
            dim3(static_cast<std::uint32_t>((latent + kRowsPerCta - 1) / kRowsPerCta),
                 static_cast<std::uint32_t>(total)),
            dim3(kThreads), down_dedup_smem, stream};
        CUDA_CHECK(pdl::launch_with(
            pdl::Dependency::Serialized, down_cfg, mxfp4_moe_down_dedup_kernel<kWarps>,
            static_cast<const __nv_bfloat16*>(act.data),
            static_cast<const std::uint64_t*>(table.data),
            static_cast<const std::int32_t*>(u_expert.data),
            static_cast<const std::int32_t*>(u_count.data),
            static_cast<const std::int32_t*>(u_slots.data),
            static_cast<const std::int32_t*>(num_unique.data),
            static_cast<__nv_bfloat16*>(part.data), latent, inter));

        const pdl::LaunchConfig reduce_cfg{
            dim3(static_cast<std::uint32_t>((latent + 255) / 256),
                 static_cast<std::uint32_t>(tokens)),
            dim3(256), 0, stream};
        CUDA_CHECK(pdl::launch_with(
            pdl::Dependency::Serialized, reduce_cfg, mxfp4_moe_reduce_kernel,
            static_cast<const __nv_bfloat16*>(part.data),
            static_cast<const float*>(wt.data),
            static_cast<float*>(acc.data), latent, topk));
        return;
    }

    const std::size_t up_smem           = static_cast<std::size_t>(latent) * sizeof(__nv_bfloat16);
    const std::size_t down_smem         = static_cast<std::size_t>(inter) * sizeof(__nv_bfloat16);
    const pdl::LaunchConfig up_cfg{
        dim3(static_cast<std::uint32_t>((inter + kRowsPerCta - 1) / kRowsPerCta),
             static_cast<std::uint32_t>(topk), static_cast<std::uint32_t>(tokens)),
        dim3(kThreads), up_smem, stream};
    CUDA_CHECK(pdl::launch_with(pdl::Dependency::Serialized, up_cfg, mxfp4_moe_up_kernel<kWarps>,
                                static_cast<const __nv_bfloat16*>(x.data),
                                static_cast<const std::int32_t*>(idx.data),
                                static_cast<const std::uint64_t*>(table.data),
                                static_cast<__nv_bfloat16*>(act.data), experts, latent, inter,
                                topk, clamp_scale));
    const pdl::LaunchConfig down_cfg{
        dim3(static_cast<std::uint32_t>((latent + kRowsPerCta - 1) / kRowsPerCta),
             static_cast<std::uint32_t>(topk), static_cast<std::uint32_t>(tokens)),
        dim3(kThreads), down_smem, stream};
    CUDA_CHECK(pdl::launch_with(pdl::Dependency::Serialized, down_cfg, mxfp4_moe_down_kernel<kWarps>,
                                static_cast<const __nv_bfloat16*>(act.data),
                                static_cast<const std::int32_t*>(idx.data),
                                static_cast<const std::uint64_t*>(table.data),
                                static_cast<__nv_bfloat16*>(part.data), experts, latent, inter,
                                topk));
    const pdl::LaunchConfig reduce_cfg{
        dim3(static_cast<std::uint32_t>((latent + 255) / 256), static_cast<std::uint32_t>(tokens)),
        dim3(256), 0, stream};
    CUDA_CHECK(pdl::launch_with(pdl::Dependency::Serialized, reduce_cfg, mxfp4_moe_reduce_kernel,
                                static_cast<const __nv_bfloat16*>(part.data),
                                static_cast<const float*>(wt.data),
                                static_cast<float*>(acc.data), latent, topk));
}

void mxfp4_moe_prefill_launch(const Tensor& x, const Tensor& idx, const Tensor& wt,
                              const Tensor& table, std::int32_t experts, std::int32_t topk,
                              std::int32_t latent, std::int32_t inter, float clamp_scale,
                              WorkspaceArena& arena, Tensor& acc, cudaStream_t stream) {
    constexpr std::int32_t kMaxChunk = 2048;
    const std::int32_t tokens        = x.ne[1];
    const auto* x_base               = static_cast<const __nv_bfloat16*>(x.data);
    const auto* idx_base             = static_cast<const std::int32_t*>(idx.data);
    const auto* wt_base              = static_cast<const float*>(wt.data);
    const auto* tbl                  = static_cast<const std::uint64_t*>(table.data);
    auto* acc_base                   = static_cast<float*>(acc.data);

    for (std::int32_t off = 0; off < tokens; off += kMaxChunk) {
        const std::int32_t chunk     = std::min(kMaxChunk, tokens - off);
        const std::int32_t total     = topk * chunk;
        const std::int32_t max_tiles = (total + mxfp4_moe_prefill_detail::kTileM - 1) /
                                           mxfp4_moe_prefill_detail::kTileM +
                                       experts;
        auto scope = arena.scope();
        Tensor expert_offsets = arena.alloc(DType::I32, {experts + 1});
        Tensor sorted_tok     = arena.alloc(DType::I32, {total});
        Tensor tok_to_sorted  = arena.alloc(DType::I32, {total});
        Tensor tile_expert    = arena.alloc(DType::I32, {max_tiles});
        Tensor tile_start     = arena.alloc(DType::I32, {max_tiles});
        Tensor tile_count     = arena.alloc(DType::I32, {max_tiles});
        Tensor total_tiles    = arena.alloc(DType::I32, {1});
        Tensor act            = arena.alloc(DType::BF16, {inter, total});
        Tensor part           = arena.alloc(DType::BF16, {latent, total});

        const auto* x_c   = x_base + static_cast<std::int64_t>(off) * latent;
        const auto* idx_c = idx_base + static_cast<std::int64_t>(off) * topk;
        const auto* wt_c  = wt_base + static_cast<std::int64_t>(off) * topk;
        auto* acc_c       = acc_base + static_cast<std::int64_t>(off) * latent;

        const pdl::LaunchConfig sort_cfg{dim3(1), dim3(512), 0, stream};
        CUDA_CHECK(pdl::launch_with(
            pdl::Dependency::Serialized, sort_cfg, mxfp4_moe_group_sort_kernel, idx_c,
            static_cast<std::int32_t*>(expert_offsets.data),
            static_cast<std::int32_t*>(sorted_tok.data),
            static_cast<std::int32_t*>(tok_to_sorted.data),
            static_cast<std::int32_t*>(tile_expert.data),
            static_cast<std::int32_t*>(tile_start.data),
            static_cast<std::int32_t*>(tile_count.data),
            static_cast<std::int32_t*>(total_tiles.data), experts, topk, chunk, max_tiles));

        const pdl::LaunchConfig up_cfg{
            dim3(static_cast<std::uint32_t>((inter + mxfp4_moe_prefill_detail::kTileN - 1) /
                                            mxfp4_moe_prefill_detail::kTileN),
                 static_cast<std::uint32_t>(max_tiles)),
            dim3(mxfp4_moe_prefill_detail::kThreads), 0, stream};
        CUDA_CHECK(pdl::launch_with(
            pdl::Dependency::Serialized, up_cfg, mxfp4_grouped_mma_kernel<true>, x_c, tbl,
            static_cast<const std::int32_t*>(sorted_tok.data),
            static_cast<const std::int32_t*>(tile_expert.data),
            static_cast<const std::int32_t*>(tile_start.data),
            static_cast<const std::int32_t*>(tile_count.data),
            static_cast<const std::int32_t*>(total_tiles.data),
            static_cast<__nv_bfloat16*>(act.data), inter, latent, clamp_scale));

        const pdl::LaunchConfig down_cfg{
            dim3(static_cast<std::uint32_t>((latent + mxfp4_moe_prefill_detail::kTileN - 1) /
                                            mxfp4_moe_prefill_detail::kTileN),
                 static_cast<std::uint32_t>(max_tiles)),
            dim3(mxfp4_moe_prefill_detail::kThreads), 0, stream};
        CUDA_CHECK(pdl::launch_with(
            pdl::Dependency::Serialized, down_cfg, mxfp4_grouped_mma_kernel<false>,
            static_cast<const __nv_bfloat16*>(act.data), tbl,
            static_cast<const std::int32_t*>(sorted_tok.data),
            static_cast<const std::int32_t*>(tile_expert.data),
            static_cast<const std::int32_t*>(tile_start.data),
            static_cast<const std::int32_t*>(tile_count.data),
            static_cast<const std::int32_t*>(total_tiles.data),
            static_cast<__nv_bfloat16*>(part.data), latent, inter, clamp_scale));

        const pdl::LaunchConfig red_cfg{
            dim3(static_cast<std::uint32_t>((latent + 255) / 256),
                 static_cast<std::uint32_t>(chunk)),
            dim3(256), 0, stream};
        CUDA_CHECK(pdl::launch_with(
            pdl::Dependency::Serialized, red_cfg, mxfp4_moe_sorted_reduce_kernel,
            static_cast<const __nv_bfloat16*>(part.data), wt_c,
            static_cast<const std::int32_t*>(tok_to_sorted.data), acc_c, latent, topk));
    }
}

void mxfp4_moe_token_launch(const Tensor& x, const Tensor& idx, const Tensor& wt,
                            const Tensor& table, std::int32_t experts, std::int32_t topk,
                            std::int32_t latent, std::int32_t inter, float clamp_scale,
                            Tensor& act, Tensor& part, Tensor& acc, cudaStream_t stream) {
    mxfp4_moe_batch_launch(x, idx, wt, table, experts, topk, latent, inter, clamp_scale, act, part,
                           acc, stream, nullptr);
}

} // namespace infernix::ops::detail
