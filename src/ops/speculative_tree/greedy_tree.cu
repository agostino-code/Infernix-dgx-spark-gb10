// Greedy tree acceptance, ported from the reference gpu_verify_greedy_tree_k. At each tree node
// the target argmax is matched against the children; the first miss stops the next commit path.
#include "infernix/ops/speculative_tree.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <stdexcept>

namespace infernix::ops {
namespace {
__global__ void speculative_accept_greedy_tree_k(const std::int32_t* target, const std::int32_t* drafts,
                                                 const std::uint32_t* tree_words, std::int32_t width,
                                                 const std::uint32_t* keep_mask,
                                                 std::int32_t* licensed, std::int32_t* accepted_path,
                                                 std::int32_t* accepted_branch, std::int32_t* counts,
                                                 std::int32_t* accepted) {
    const int b = blockIdx.x;
    if (threadIdx.x != 0) { return; }
    const auto* tree = reinterpret_cast<const SpeculativeTreeRow*>(tree_words);
    const auto* row = tree + b;
    const std::uint32_t keep = keep_mask != nullptr ? keep_mask[b] : ~0u;
    const std::int32_t K = width - 1;
    for (std::int32_t i = 0; i < width; ++i) { accepted_path[i * gridDim.x + b] = -1; }
    accepted_path[b] = 0;
    std::int32_t n_acc = 0;
    std::int32_t cur = 0;
    std::int32_t branch = 0;
    std::int32_t bonus = 0;
    for (std::int32_t step = 0; step < width - 1; ++step) {
        const std::int32_t t = target[cur + width * b];
        std::int32_t match = -1;
        for (std::int32_t c = cur + 1; c < width; ++c) {
            if ((keep & (1u << c)) != 0 && row->parent[c] == cur && c - 1 < K &&
                drafts[(c - 1) + K * b] == t) {
                match = c;
                break;
            }
        }
        if (match < 0) { bonus = t; break; }
        licensed[n_acc + width * b] = t;
        ++n_acc;
        accepted_path[n_acc + width * b] = match;
        if (branch == 0 && match != n_acc) { branch = n_acc; }
        cur = match;
    }
    if (n_acc == width - 1) { bonus = target[cur + width * b]; }
    licensed[n_acc + width * b] = bonus;
    counts[b] = n_acc + 1;
    accepted[b] = n_acc;
    accepted_branch[b] = branch;
}
} // namespace

void speculative_accept_greedy_tree(const Tensor& target_tokens, const Tensor& drafts, const Tensor& tree_rows,
                                    Tensor& licensed_tokens, Tensor& accepted_path, Tensor& accepted_branch,
                                    Tensor& licensed_counts, Tensor& accepted_drafts, std::int32_t width,
                                    cudaStream_t stream, const Tensor* keep_mask) {
    if (target_tokens.data == nullptr || drafts.data == nullptr || tree_rows.data == nullptr ||
        width < 2 || tree_rows.dtype != DType::I32) {
        throw std::invalid_argument("speculative_accept_greedy_tree: invalid inputs");
    }
    const std::int32_t batch = drafts.ne[1];
    if (keep_mask != nullptr && (keep_mask->data == nullptr || keep_mask->dtype != DType::I32 ||
                                 keep_mask->ne[0] < batch)) {
        throw std::invalid_argument("speculative_accept_greedy_tree: keep mask must be I32 [B]");
    }
    speculative_accept_greedy_tree_k<<<batch, 1, 0, stream>>>(
        static_cast<const std::int32_t*>(target_tokens.data), static_cast<const std::int32_t*>(drafts.data),
        static_cast<const std::uint32_t*>(tree_rows.data), width,
        keep_mask != nullptr ? static_cast<const std::uint32_t*>(keep_mask->data) : nullptr,
        static_cast<std::int32_t*>(licensed_tokens.data),
        static_cast<std::int32_t*>(accepted_path.data), static_cast<std::int32_t*>(accepted_branch.data),
        static_cast<std::int32_t*>(licensed_counts.data), static_cast<std::int32_t*>(accepted_drafts.data));
}
} // namespace infernix::ops
