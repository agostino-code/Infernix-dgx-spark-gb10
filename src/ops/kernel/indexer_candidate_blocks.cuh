#pragma once

// infernix::ops - DeepSeek-V4.1 indexer candidate-block selection kernel (ds41_ref.py
// select_candidate_blocks). One block per query column: the block repeats an arg-max over the
// blocks (block score = max of the reachable positions; the last reachable block forced +inf),
// with the tie rule "lower block index first", and writes the keep mask.

#include <climits>
#include <cmath>
#include <cstdint>

namespace infernix::ops {

namespace indexer_candidate_detail {

__device__ __forceinline__ void better(float va, int pa, float vb, int pb, float& vo, int& po) {
    const bool b_better = (vb > va) || (vb == va && pb < pa);
    vo = b_better ? vb : va;
    po = b_better ? pb : pa;
}

// Max of the reachable positions of block b (positions >= clen or >= len are -inf).
__device__ __forceinline__ float block_score(const float* scores, int t, int b, int clen,
                                             int len, int block_size, int last) {
    if (b == last) return INFINITY;
    float m = -INFINITY;
    for (int i = 0; i < block_size; ++i) {
        const int d = b * block_size + i;
        if (d < clen && d < len) m = fmaxf(m, scores[d + clen * t]);
    }
    return m;
}

}  // namespace indexer_candidate_detail

// Blocks are 128 threads (4 warps).
__global__ void indexer_candidate_blocks_kernel(const float* __restrict__ scores,
                                                const std::int32_t* __restrict__ lens,
                                                std::uint8_t* __restrict__ out, std::int32_t clen,
                                                std::int32_t columns, std::int32_t nb,
                                                std::int32_t topk_blocks, std::int32_t block_size) {
    constexpr int kWarps = 4;
    __shared__ float sh_v[kWarps];
    __shared__ int sh_p[kWarps];
    __shared__ float win_v;
    __shared__ int win_p;

    const int t = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int bdim = static_cast<int>(blockDim.x);
    if (t >= columns) return;
    const int len = lens[t];
    const int last = (len == 0) ? -1 : (len - 1) / block_size;

    for (int b = tid; b < nb; b += bdim) out[b + nb * t] = 0;
    __syncthreads();

    const int picks = topk_blocks < nb ? topk_blocks : nb;
    float prev_v = INFINITY;
    int prev_p = -1;
    for (int i = 0; i < picks; ++i) {
        float best_v = -INFINITY;
        int best_p = INT_MAX;
        for (int b = tid; b < nb; b += bdim) {
            const float v =
                indexer_candidate_detail::block_score(scores, t, b, clen, len, block_size, last);
            const bool elig = (v < prev_v) || (v == prev_v && b > prev_p);
            if (elig && (v > best_v || (v == best_v && b < best_p))) {
                best_v = v;
                best_p = b;
            }
        }
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, off);
            const int op = __shfl_down_sync(0xFFFFFFFFu, best_p, off);
            float nv;
            int np;
            indexer_candidate_detail::better(best_v, best_p, ov, op, nv, np);
            best_v = nv;
            best_p = np;
        }
        const int lane = tid & 31, warp = tid >> 5;
        if (lane == 0) {
            sh_v[warp] = best_v;
            sh_p[warp] = best_p;
        }
        __syncthreads();
        if (tid == 0) {
            float v = sh_v[0];
            int p = sh_p[0];
            for (int w = 1; w < kWarps; ++w) {
                float nv;
                int np;
                indexer_candidate_detail::better(v, p, sh_v[w], sh_p[w], nv, np);
                v = nv;
                p = np;
            }
            win_v = v;
            win_p = p;
            if (p >= 0 && p < nb && v > -INFINITY) out[p + nb * t] = 1;
        }
        __syncthreads();
        prev_v = win_v;
        prev_p = win_p;
    }
}

}  // namespace infernix::ops
