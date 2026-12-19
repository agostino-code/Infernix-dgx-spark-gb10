#pragma once

// infernix::ops - DeepSeek-V4.1 indexer top-k selection kernel (ds41_ref.py Layer.indexer).
// One block per query column: the block repeats an arg-max over the (masked, not yet selected)
// positions (the next pick must be below the previous score, or at the same score with a larger
// position, which makes the tie rule "lower position first"), then sorts the picks ascending.

#include <cuda_bf16.h>

#include <climits>
#include <cmath>
#include <cstdint>

namespace infernix::ops {

namespace indexer_topk_detail {

__device__ __forceinline__ void better(float va, int pa, float vb, int pb, float& vo, int& po) {
    const bool b_better = (vb > va) || (vb == va && pb < pa);
    vo = b_better ? vb : va;
    po = b_better ? pb : pa;
}

}  // namespace indexer_topk_detail

// Blocks are 128 threads (4 warps); dynamic shared memory holds `topk` ints (the picks).
__global__ void indexer_topk_kernel(const float* __restrict__ scores,
                                    const std::int32_t* __restrict__ lens,
                                    const std::uint8_t* __restrict__ blocks,
                                    std::int32_t* __restrict__ out, std::int32_t clen,
                                    std::int32_t columns, std::int32_t topk, std::int32_t offset,
                                    std::int32_t nb) {
    constexpr int kWarps = 4;
    __shared__ float sh_v[kWarps];
    __shared__ int sh_p[kWarps];
    __shared__ float win_v;
    __shared__ int win_p;
    extern __shared__ int sel[];

    const int t = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int bdim = static_cast<int>(blockDim.x);
    if (t >= columns) return;
    const int len = lens[t];
    float prev_v = INFINITY;
    int prev_p = -1;

    for (int i = 0; i < topk; ++i) {
        float best_v = -INFINITY;
        int best_p = INT_MAX;
        for (int d = tid; d < clen; d += bdim) {
            float v = -INFINITY;
            if (d < len && (blocks == nullptr || blocks[(d >> 3) + nb * t] != 0))
                v = scores[d + clen * t];
            const bool elig = (v < prev_v) || (v == prev_v && d > prev_p);
            if (elig && (v > best_v || (v == best_v && d < best_p))) {
                best_v = v;
                best_p = d;
            }
        }
        // Warp reduction of the (value, position) pair.
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, off);
            const int op = __shfl_down_sync(0xFFFFFFFFu, best_p, off);
            float nv;
            int np;
            indexer_topk_detail::better(best_v, best_p, ov, op, nv, np);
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
                indexer_topk_detail::better(v, p, sh_v[w], sh_p[w], nv, np);
                v = nv;
                p = np;
            }
            win_v = v;
            win_p = p;
            sel[i] = p;
        }
        __syncthreads();
        prev_v = win_v;
        prev_p = win_p;
    }

    if (tid == 0) {
        // Ascending insertion sort of the selected positions (topk is small, 512 at most in the
        // model; the block has finished its reductions).
        for (int i = 1; i < topk; ++i) {
            const int v = sel[i];
            int j = i - 1;
            while (j >= 0 && sel[j] > v) {
                sel[j + 1] = sel[j];
                --j;
            }
            sel[j + 1] = v;
        }
        for (int i = 0; i < topk; ++i)
            out[i + topk * t] = (sel[i] < len) ? sel[i] + offset : -1;
    }
}

}  // namespace infernix::ops
