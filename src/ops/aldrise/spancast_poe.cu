// SPDX-License-Identifier: Apache-2.0
// The ALDRISE V8.0 Wave-32 Spancast product-of-experts proposer.
//
// The recurrent body is the vendor spancast_poe_gb10.cuh (a cooperative 96 x 256 grid over the
// 96 blocks of 40 Q3 Hadamard-32 tiles); this translation unit supplies the engine glue: the
// unary shortlist/BaseSlot preparation, the compact lm-head row restore (as in the v28 port), the
// transposed Engram key projection, the seed/cooperative launch and the chain writeback.
#include "infernix/ops/aldrise_spancast.h"

#include "ops/aldrise/poe_launch.cuh"
#include "ops/linear/nvfp4/nvfp4_codec.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math_constants.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace infernix::ops::aldrise {
namespace {

namespace Poe = spancast_poe;

constexpr std::size_t align256(std::size_t n) noexcept { return (n + 255ULL) & ~255ULL; }

inline void check_cuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("Spancast PoE CUDA error (") + what + "): " + cudaGetErrorString(err));
    }
}

struct PoeLayout {
    std::size_t scratch_off  = 0;
    std::size_t outputs_off  = 0;
    std::size_t pool_off     = 0;
    std::size_t slots_off    = 0;
    std::size_t sub_off      = 0;
    std::size_t base_off     = 0;
    std::size_t ctx_off      = 0;
    std::size_t proj_off     = 0;
    std::size_t lm_off       = 0;
    std::size_t tree_off     = 0;
    std::size_t total_bytes  = 0;
};

PoeLayout compute_layout(std::int32_t max_depth) {
    PoeLayout l;
    std::size_t off = 0;
    const auto take = [&](std::size_t bytes) {
        const std::size_t begin = off;
        off += align256(bytes);
        return begin;
    };
    const std::size_t depth =
        static_cast<std::size_t>(std::clamp<std::int32_t>(max_depth, 2, Poe::T));
    l.scratch_off = take(sizeof(Poe::Scratch));
    l.outputs_off = take(sizeof(Poe::Outputs));
    l.pool_off    = take(sizeof(Poe::BasePool));
    l.slots_off   = take(static_cast<std::size_t>(Poe::T) * sizeof(Poe::BaseSlot));
    l.sub_off     = take(static_cast<std::size_t>(Poe::T) * Poe::U * sizeof(std::int32_t));
    l.base_off    = take(static_cast<std::size_t>(Poe::T) * Poe::U * sizeof(float));
    l.ctx_off     = take(static_cast<std::size_t>(Poe::T) * 384ULL * sizeof(float));
    l.proj_off    = take(128ULL * 128ULL * sizeof(__nv_bfloat162));
    l.lm_off      = take(depth * 64ULL * Poe::F * sizeof(__nv_bfloat16));
    l.tree_off    = take(sizeof(Poe::Tree));
    l.total_bytes = off;
    return l;
}

__device__ __forceinline__ float warp_max(float v) {
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffU, v, off));
    }
    return v;
}

__device__ __forceinline__ float warp_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffU, v, off);
    }
    return v;
}

// Per-depth unary preparation (the W8/W9 shortlist of the reference):
//   * ctx = {hp[256], q34[64], q56[64]} in the recurrent head's T x 384 layout;
//   * sub/base = the top-64 draft-vocabulary logits at the same ranks;
//   * slots = the native 32-entry BaseSlot with the full-vocabulary max and the complement mass
//     (`tail = sum_v exp(l - mx) - sum_{top-32} exp(l - mx)`), which the seed/backbone pool uses.
// Grid T, block 256. The 192 unshortlisted entries of each 256-row are marked -inf (the PoE select
// reads exactly K=64 entries).
__global__ __launch_bounds__(256)
void poe_prep_kernel(const __nv_bfloat16* __restrict__ base_logits,
                     std::int32_t draft_vocab,
                     std::int32_t depth,
                     const float* __restrict__ hp,
                     const float* __restrict__ q34,
                     const float* __restrict__ q56,
                     std::int32_t* __restrict__ sub_out,
                     float* __restrict__ base_out,
                     float* __restrict__ ctx_out,
                     Poe::BaseSlot* __restrict__ slots_out) {
    const int d   = blockIdx.x;
    const int tid = threadIdx.x;
    float* ctx    = ctx_out + static_cast<std::size_t>(d) * 384;
    if (d < depth) {
        ctx[tid] = hp[static_cast<std::size_t>(d) * 256 + tid];
        if (tid < 64) {
            ctx[256 + tid] = q34[static_cast<std::size_t>(d) * 64 + tid];
            ctx[320 + tid] = q56[static_cast<std::size_t>(d) * 64 + tid];
        }
    } else {
        ctx[tid] = 0.0F;
        if (tid < 128) { ctx[256 + tid] = 0.0F; }
    }

    std::int32_t* sub = sub_out + static_cast<std::size_t>(d) * Poe::U;
    float* base       = base_out + static_cast<std::size_t>(d) * Poe::U;
    Poe::BaseSlot* slot = slots_out + d;
    if (d >= depth || draft_vocab <= 0) {
        if (tid < Poe::U) {
            sub[tid]  = 0;
            base[tid] = -1.0e30F;
        }
        if (tid < 32) {
            slot->sub[tid]   = 0;
            slot->score[tid] = -1.0e30F;
        }
        if (tid == 0) {
            slot->mx   = -1.0e30F;
            slot->tail = 0.0F;
        }
        return;
    }

    const __nv_bfloat16* logits = base_logits + static_cast<std::size_t>(d) * draft_vocab;
    // Full-vocabulary max and each thread's two best candidates.
    float v0 = -CUDART_INF_F, v1 = -CUDART_INF_F;
    int i0 = 0, i1 = 0;
    for (int r = tid; r < draft_vocab; r += 256) {
        const float v = __bfloat162float(logits[r]);
        if (v > v0) {
            v1 = v0;
            i1 = i0;
            v0 = v;
            i0 = r;
        } else if (v > v1) {
            v1 = v;
            i1 = r;
        }
    }
    __shared__ float s_warp[8];
    __shared__ float cand_val[512];
    __shared__ int cand_idx[512];
    __shared__ float warp_val[8];
    __shared__ int warp_pos[8];
    __shared__ float s_mx, s_total;
    const int warp = tid >> 5, lane = tid & 31;

    float mx = warp_max(v0);
    if (lane == 0) { s_warp[warp] = mx; }
    __syncthreads();
    if (warp == 0) {
        float x = lane < 8 ? s_warp[lane] : -CUDART_INF_F;
        x = warp_max(x);
        if (lane == 0) { s_mx = x; }
    }
    __syncthreads();
    const float full_max = s_mx;

    // Full-vocabulary partition mass relative to the max (the BaseSlot tail).
    float local_sum = 0.0F;
    for (int r = tid; r < draft_vocab; r += 256) {
        local_sum += __expf(__bfloat162float(logits[r]) - full_max);
    }
    float sum = warp_sum(local_sum);
    if (lane == 0) { s_warp[warp] = sum; }
    __syncthreads();
    if (warp == 0) {
        float x = lane < 8 ? s_warp[lane] : 0.0F;
        x = warp_sum(x);
        if (lane == 0) { s_total = x; }
    }
    __syncthreads();

    cand_val[tid]       = v0;
    cand_idx[tid]       = i0;
    cand_val[tid + 256] = v1;
    cand_idx[tid + 256] = i1;
    __syncthreads();

    float top32_mass = 0.0F;
    for (int k = 0; k < 64; ++k) {
        float a  = cand_val[tid];
        int pa   = tid;
        const float b = cand_val[tid + 256];
        const int pb  = tid + 256;
        if (b > a) {
            a  = b;
            pa = pb;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffU, a, off);
            const int op   = __shfl_xor_sync(0xffffffffU, pa, off);
            if (ov > a || (ov == a && op < pa)) {
                a  = ov;
                pa = op;
            }
        }
        if (lane == 0) {
            warp_val[warp] = a;
            warp_pos[warp] = pa;
        }
        __syncthreads();
        if (tid == 0) {
            float best_v = warp_val[0];
            int best_p   = warp_pos[0];
            #pragma unroll
            for (int w = 1; w < 8; ++w) {
                if (warp_val[w] > best_v || (warp_val[w] == best_v && warp_pos[w] < best_p)) {
                    best_v = warp_val[w];
                    best_p = warp_pos[w];
                }
            }
            sub[k]  = cand_idx[best_p];
            base[k] = best_v;
            if (k < 32) {
                slot->sub[k]   = cand_idx[best_p];
                slot->score[k] = best_v;
                top32_mass += __expf(best_v - full_max);
            }
            cand_val[best_p] = -CUDART_INF_F;
        }
        __syncthreads();
    }
    if (tid == 0) {
        slot->mx   = full_max;
        slot->tail = fmaxf(0.0F, s_total - top32_mass);
    }
    if (tid >= 64 && tid < Poe::U) {
        sub[tid]  = 0;
        base[tid] = -1.0e30F;
    }
}

// Restore the depth * 64 shortlisted lm_head rows to BF16 (NVFP4 in the draft head; Q8 as the
// alternative), indexed in the PoE kernel by their compact (depth, rank) row.
__global__ __launch_bounds__(256)
void poe_dequant_lm_nvfp4_kernel(const std::uint8_t* __restrict__ qdata,
                                 const std::uint8_t* __restrict__ scales,
                                 float global_scale,
                                 const std::int32_t* __restrict__ sub,
                                 __nv_bfloat16* __restrict__ out) {
    const int idx      = blockIdx.x;
    const int d        = idx >> 6;
    const int r        = idx & 63;
    const int row      = sub[d * Poe::U + r];
    const int tid      = threadIdx.x;
    const int col_base = tid * 8;
    const int group    = col_base >> 4;
    const int m_tile   = row >> 7;
    const int row_inner = row & 127;
    const int scale_tile = group >> 2;
    const int scale_lane = group & 3;
    const int row_mod32  = row_inner & 31;
    const int row_quartile = row_inner >> 5;
    const std::int64_t soff =
        static_cast<std::int64_t>(m_tile * 32 + scale_tile) * 512 + row_mod32 * 16 + row_quartile * 4 + scale_lane;
    const float sc = detail::decode_nvfp4_e4m3(scales[soff]) * global_scale;
    const std::uint8_t* row_q = qdata + static_cast<std::int64_t>(row) * 1024 + (col_base >> 1);
    __nv_bfloat16* dst = out + static_cast<std::int64_t>(idx) * Poe::F + col_base;
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        const float2 pair = detail::decode_nvfp4_e2m1x2(row_q[b]);
        dst[2 * b + 0]    = __float2bfloat16(pair.x * sc);
        dst[2 * b + 1]    = __float2bfloat16(pair.y * sc);
    }
}

__global__ __launch_bounds__(256)
void poe_dequant_lm_q8_kernel(const std::int8_t* __restrict__ qdata,
                              const __half* __restrict__ scales,
                              const std::int32_t* __restrict__ sub,
                              __nv_bfloat16* __restrict__ out) {
    const int idx      = blockIdx.x;
    const int d        = idx >> 6;
    const int r        = idx & 63;
    const int row      = sub[d * Poe::U + r];
    const int tid      = threadIdx.x;
    const int col_base = tid * 8;
    const int group    = col_base >> 5;
    const float sc     = __half2float(scales[static_cast<std::int64_t>(row) * 64 + group]);
    const std::int8_t* q = qdata + static_cast<std::int64_t>(row) * Poe::F + col_base;
    __nv_bfloat16* dst = out + static_cast<std::int64_t>(idx) * Poe::F + col_base;
    #pragma unroll
    for (int j = 0; j < 8; ++j) { dst[j] = __float2bfloat16(static_cast<float>(q[j]) * sc); }
}

// The transposed Engram key projection k[0:2] (128 pairs x 128 outputs) the backbone reads.
__global__ void poe_transpose_kernel(const __nv_bfloat16* a, const __nv_bfloat16* b, __nv_bfloat162* out) {
    const int i = threadIdx.x, j = blockIdx.x;
    const auto* src = reinterpret_cast<const __nv_bfloat162*>(i < 64 ? a : b);
    out[j * 128 + i] = src[(i % 64) * 128 + j];
}

// Walks backwards from the best beam at depth-1 (the v28 writeback), writing the chain's drafts,
// confidence and a one-hot proposal law over the top-16 remapped candidates.
__global__ __launch_bounds__(32)
void poe_extract_chain_kernel(const Poe::Outputs* __restrict__ out,
                              std::int32_t depth,
                              std::int32_t vocab_size,
                              std::int32_t* __restrict__ drafts,
                              float* __restrict__ confidence,
                              std::int32_t* __restrict__ candidates,
                              float* __restrict__ proposal_q) {
    if (threadIdx.x != 0) { return; }
    int b      = 0;
    float best = out->score[depth - 1][0];
    for (int l = 1; l < Poe::B; ++l) {
        if (out->score[depth - 1][l] > best) {
            best = out->score[depth - 1][l];
            b    = l;
        }
    }
    for (int d = depth - 1; d >= 0; --d) {
        const int tok  = out->token[d][b];
        const int p    = (d > 0) ? out->parent[d][b] : 0;
        const float lp = (d > 0) ? (out->score[d][b] - out->score[d - 1][p]) : out->score[0][b];
        drafts[d]      = tok;
        confidence[d]  = fminf(1.0F, fmaxf(0.0F, __expf(lp)));
        if (d >= 1 && candidates != nullptr && proposal_q != nullptr) {
            for (int c = 0; c < 16; ++c) {
                candidates[d * 16 + c] = (tok + c) % vocab_size;
                proposal_q[d * 16 + c] = (c == 0) ? 1.0F : 0.0F;
            }
        }
        b = p;
    }
}

// The PoE rank_tree's sorted prefix-closed 32-node tree. A full-depth path is selected when the
// ranker found one (the first rank at `depth` is its cheapest path); otherwise the best beam of
// `Outputs` is the chain. Per-depth confidences stay the Outputs log-prob steps (the tree's
// `cost` carries the Wide-L2 ranker features, not a proposal law).
__global__ void __launch_bounds__(32)
poe_extract_tree_chain_kernel(const Poe::Tree* __restrict__ tree, const Poe::Outputs* __restrict__ out,
                              std::int32_t depth, std::int32_t vocab_size,
                              std::int32_t* __restrict__ drafts, float* __restrict__ confidence,
                              std::int32_t* __restrict__ candidates, float* __restrict__ proposal_q,
                              std::int32_t* __restrict__ side_tokens, std::int32_t* __restrict__ side_parents,
                              std::int32_t* __restrict__ side_count) {
    __shared__ int main_rank[Poe::T + 1];
    if (threadIdx.x != 0) { return; }
    bool tree_path = false;
    for (int i = 0; i <= Poe::T; ++i) { main_rank[i] = -1; }
    if (side_count != nullptr) { *side_count = 0; }
    if (tree != nullptr) {
        int chosen = -1;
        for (int r = 0; r < 32; ++r) {
            if (tree->dep[r] == depth) {
                chosen = r;
                break;
            }
        }
        if (chosen >= 0) {
            int cur = chosen;
            bool ok = true;
            for (int d = depth; d >= 1; --d) {
                if (cur < 0 || cur >= 32 || tree->dep[cur] != d) {
                    ok = false;
                    break;
                }
                main_rank[d] = cur;
                drafts[d - 1] = tree->tok[cur];
                cur = tree->par[cur];
            }
            if (ok && cur >= 0 && cur < 32 && tree->dep[cur] == 0) {
                main_rank[0] = cur;
                tree_path = true;
            }
        }
    }
    if (tree_path && side_count != nullptr) {
        // The lite-tree verifier attaches sides to main-chain columns 0..depth-1. Select the
        // cheapest nodes that are direct children of that chain; deeper side branches are left to
        // the (still chain-only) verifier rather than mis-parented.
        int count = 0;
        for (int r = 0; r < 32 && count < 8; ++r) {
            const int dep = tree->dep[r];
            if (dep <= 0 || dep > depth) { continue; }
            bool on_main = false;
            for (int d = 0; d <= depth; ++d) {
                if (main_rank[d] == r) {
                    on_main = true;
                    break;
                }
            }
            if (on_main || tree->par[r] != main_rank[dep - 1]) { continue; }
            if (side_tokens != nullptr) { side_tokens[count] = tree->tok[r]; }
            if (side_parents != nullptr) { side_parents[count] = dep - 1; }
            ++count;
        }
        *side_count = count;
    }
    int b = 0;
    float best = out->score[depth - 1][0];
    for (int l = 1; l < Poe::B; ++l) {
        if (out->score[depth - 1][l] > best) {
            best = out->score[depth - 1][l];
            b = l;
        }
    }
    int path_b = b;
    for (int d = depth - 1; d >= 0; --d) {
        const int p = d > 0 ? out->parent[d][path_b] : 0;
        const float lp = d > 0 ? (out->score[d][path_b] - out->score[d - 1][p]) : out->score[0][path_b];
        confidence[d] = fminf(1.0F, fmaxf(0.0F, __expf(lp)));
        if (!tree_path) { drafts[d] = out->token[d][path_b]; }
        if (d >= 1 && candidates != nullptr && proposal_q != nullptr) {
            const int tok = drafts[d];
            for (int c = 0; c < 16; ++c) {
                candidates[d * 16 + c] = (tok + c) % vocab_size;
                proposal_q[d * 16 + c] = (c == 0) ? 1.0F : 0.0F;
            }
        }
        path_b = p;
    }
}

// Experimental port of the reference RC18 full-tree builder. It consumes the same pure and
// recurrent offer pools as the chain ranker and writes the first m rows of the DFS-ranked tree
// (parent/depth/ancestors/reach) that the reference W17 target verifies. Kept behind a debug
// switch until the target and W11 selection paths consume it.
struct W18Roots {
    std::int32_t length[2];
    std::int32_t match[2];
    std::int32_t literal[2][16];
};
struct W18TreeOutput {
    std::int32_t* draft;
    std::int32_t* parent;
    std::int32_t* depth;
    std::uint64_t* anc;
    std::int32_t* snap;
    std::int32_t* branch;
    float* reach;
    std::int32_t* tokens;
};

__global__ void poe_w18_tree_kernel(Poe::BasePool* pool, const Poe::Outputs* outputs, int m,
                                     int requested, W18TreeOutput out, W18Roots root,
                                     std::int32_t* rank_out, float* side_out) {
    constexpr int Pure = 121;
    constexpr int Rec  = Pure + Poe::T * Poe::B;
    constexpr int End  = Rec + 32;
    const int i = threadIdx.x;
    __shared__ int parent[256], token[256], depth[256], canon[256], index[256];
    __shared__ int children[256], source[256], seq[32];
    __shared__ float raw[256], rec[256], delta[256], cost[256];
    const Poe::BasePool& a = *pool;
    const Poe::Outputs& r = *outputs;
    __shared__ bool active;
    if (!i) {
        out.tokens[0] = a.root;
        active = a.n == Pure;
        pool->n = 0;
    }
    __syncthreads();
    if (!active) {
        if (i < m) {
            rank_out[i] = i;
            for (int j = 0; j < 8; ++j) { side_out[i * 8 + j] = float(j == 0); }
        }
        return;
    }
    int par = 0, tok = -1, d = 0;
    float lp = 0;
    if (i < Pure) {
        par = i ? a.par[i] : 0;
        tok = a.tok[i];
        d = a.dep[i];
        lp = a.lp[i];
    } else if (i < Rec) {
        const int j = (i - Pure) / Poe::B, b = (i - Pure) % Poe::B;
        par = j ? Pure + (j - 1) * Poe::B + r.parent[j][b] : 0;
        tok = r.token[j][b];
        d = j + 1;
        lp = r.score[j][b];
    } else if (i < End) {
        const int ch = (i - Rec) / 16, j = (i - Rec) % 16;
        if (j < root.length[ch]) {
            par = j ? i - 1 : 0;
            tok = root.literal[ch][j];
            d = j + 1;
        }
    }
    parent[i] = par; token[i] = tok; depth[i] = d; raw[i] = lp;
    children[i] = source[i] = 0; rec[i] = 0.f; index[i] = -1;
    __syncthreads();
    int id = i;
    if (d && i >= Pure) {
        for (int p = 0; p < 3 && id == i; ++p) {
            const int lo = p == 0 ? (d <= 1 ? 1 : d <= 5 ? 9 + (d - 2) * 20 : d == 6 ? 81 : 87 + (d - 7) * 2)
                                  : p == 1 ? Pure + 4 * (d - 1) : Rec + d - 1;
            const int hi = p == 0 ? (d <= 1 ? 9 : d <= 5 ? 9 + (d - 1) * 20 : d == 6 ? 87 : 87 + (d - 6) * 2)
                                  : p == 1 ? lo + 4 : lo + 1;
            if (i < (p == 0 ? Pure : p == 1 ? Rec : Rec + 16)) { break; }
            for (int j = lo; j < hi; ++j) {
                if (tok != token[j]) { continue; }
                int u = par, v = parent[j];
                while (u != v && token[u] == token[v]) { u = parent[u]; v = parent[v]; }
                if (u == v) { id = j; break; }
            }
        }
    }
    canon[i] = id;
    __syncthreads();
    if (d) {
        const int src = i < Pure ? 1 : i < Rec ? 2 : i < Rec + 16 ? 4 : 8;
        atomicOr(&children[canon[par]], src);
        atomicOr(&source[id], src);
        if (src == 2) { rec[id] = __expf(lp - raw[par]); }
    }
    __syncthreads();
    const int pr = canon[par];
    float q = 0.f;
    if (d && id == i) {
        const int c = children[pr], s = source[i];
        const float v = i < Pure ? __expf(lp - raw[par]) : 0.f;
        q = d == 1 && (c & 1) ? v : (v + rec[i]) * ((c & 3) == 3 ? .5f : 1.f);
        const float l = c & 4 ? (root.match[0] >= 8 ? .32f : root.match[0] >= 6 ? .18f : .08f) : 0.f;
        const float t = c & 8 ? (root.length[1] >= 8 ? .34f : .10f) : 0.f;
        q = (1.f - l - t) * q + (s & 4 ? l : 0.f) + (s & 8 ? t : 0.f);
        if (!(c & 3)) { q = (s & 8) ? .80f : (c & 8) ? .18f : .80f; }
    }
    delta[i] = d ? fmaxf(.0005f, -__logf(fmaxf(1.e-12f, q))) : 0.f;
    parent[i] = pr;
    __syncthreads();
    float sum = 0;
    if (id == i && d) {
        for (int j = i; j; j = parent[j]) { sum += delta[j]; }
    } else if (i) {
        sum = CUDART_INF_F;
    }
    cost[i] = sum;
    __syncthreads();
    if (i >= 32) { return; }
    const bool live_slot = m >= 24 && root.length[1] >= 8;
    const int forced = live_slot ? root.length[1] : requested;
    if (!i) {
        int last = 0;
        if (live_slot) {
            last = canon[Rec + 16 + forced - 1];
        } else if (forced) {
            const int begin = forced <= 1 ? 1 : forced <= 5 ? 9 + (forced - 2) * 20
                                                           : forced == 6 ? 81 : 87 + (forced - 7) * 2;
            last = begin;
            const int end = forced <= 1 ? 9 : forced <= 5 ? 9 + (forced - 1) * 20
                                                          : forced == 6 ? 87 : 87 + (forced - 6) * 2;
            for (int j = begin + 1; j < end; ++j) { if (cost[j] < cost[last]) { last = j; } }
            for (int j = Pure + 4 * (forced - 1); j < Pure + 4 * forced; ++j) {
                if (cost[j] < cost[last]) { last = j; }
            }
        }
        for (int j = forced; j >= 0; --j) {
            index[last] = j;
            seq[j] = last;
            last = parent[last];
        }
    }
    __syncwarp();
    float keys[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) { keys[k] = index[i + 32 * k] >= 0 ? CUDART_INF_F : cost[i + 32 * k]; }
    for (int j = forced + 1; j < m; ++j) {
        int winner = i;
        float x = keys[0];
        #pragma unroll
        for (int k = 1; k < 8; ++k) {
            if (keys[k] < x) { x = keys[k]; winner = i + k * 32; }
        }
        const unsigned best = __reduce_min_sync(~0u, __float_as_uint(x));
        winner = __reduce_min_sync(~0u, __float_as_uint(x) == best ? winner : 256);
        if (!i) { seq[j] = winner; index[winner] = j; }
        #pragma unroll
        for (int k = 0; k < 8; ++k) { if (i + 32 * k == winner) { keys[k] = CUDART_INF_F; } }
    }
    __syncwarp();
    const bool valid = i < m;
    const int key = valid ? seq[i] : 0;
    int pred = valid ? (i ? index[parent[key]] : -1) : -2;
    unsigned path = valid ? 1u << i : 0;
    int up = max(0, pred);
    #pragma unroll
    for (int k = 0; k < 5; ++k) {
        path |= __shfl_sync(~0u, path, up);
        up = __shfl_sync(~0u, up, up);
    }
    int row = 0;
    float cond = i && valid ? __expf(-delta[key]) : 0.f;
    float top = 0.f, mass = 0.f, ent = 0.f;
    for (int j = 0; j < m; ++j) {
        const unsigned b = __shfl_sync(~0u, path, j);
        const unsigned diff = path ^ b;
        row += ((path & b) == b && diff) || ((path & b) != path && (b & (diff & -diff)));
        const int p2 = __shfl_sync(~0u, pred, j);
        const float q2 = __shfl_sync(~0u, cond, j);
        if (p2 == pred) {
            mass += q2;
            top = fmaxf(top, q2);
            ent -= q2 * __logf(fmaxf(1.e-12f, q2));
        }
    }
    mass = fmaxf(1.e-12f, 1.f - mass);
    ent -= mass * __logf(mass);
    const int prow = __shfl_sync(~0u, row, max(0, pred));
    const unsigned siblings = __match_any_sync(~0u, pred);
    const unsigned side = __ballot_sync(~0u, valid && (siblings & ((1u << i) - 1u)));
    const unsigned forks = __reduce_or_sync(~0u, pred >= 0 && __popc(siblings) > 1 ? 1u << prow : 0u);
    unsigned mask = 0;
    for (int j = 0; j < m; ++j) {
        const int r2 = __shfl_sync(~0u, row, j);
        if (path & (1u << j)) { mask |= 1u << r2; }
    }
    const int src = source[key];
    const int literal = __popc(src & 12);
    const int ml = max(src & 4 ? root.match[0] : 0, src & 8 ? root.match[1] : 0);
    if (valid) {
        out.parent[row] = i ? prow : -1;
        out.depth[row] = depth[key];
        out.anc[row] = mask;
        out.snap[row] = (forks & (1u << row)) ? __popc(forks & ((1u << row) - 1u)) : -1;
        out.branch[row] = int(bool(path & side));
        out.reach[row] = __expf(-fminf(68.f, cost[key]));
        rank_out[row] = i;
        float* f = side_out + row * 8;
        f[0] = float(bool(src & 3));
        f[1] = (src & 3) ? -delta[key] : 0.f;
        f[2] = ent;
        f[3] = top;
        f[4] = ml * .125f;
        f[5] = 0.f;
        f[6] = __logf(float(1 + literal));
        f[7] = literal ? (depth[key] - 1) * .125f : 0.f;
        out.tokens[row] = token[key];
        if (i) { out.draft[row - 1] = token[key]; }
    }
}

// Reference w17span/w20_dfs.cuh: the ranker's ancestor-closed prefix mapped to DFS
// layout, preserving the original DFS indices for the W17 cuts.
__global__ void poe_w20_dfs_kernel(const Poe::Tree* t, int m, W18TreeOutput out,
                                   std::int32_t* rank_out, float* side_out,
                                   std::int32_t* primary_out) {
    const int i = threadIdx.x;
    if (i >= 32) { return; }
    const bool valid = i < m;
    const unsigned path = valid ? t->ancestors[i] : 0U;
    const int pred = valid ? t->par[i] : -2;
    int row = 0;
    for (int j = 0; j < m; ++j) {
        const unsigned b = __shfl_sync(~0u, path, j);
        const unsigned diff = path ^ b;
        row += ((path & b) == b && diff) ||
               ((path & b) != path && (b & (diff & -diff)));
    }
    const int prow = __shfl_sync(~0u, row, max(0, pred));
    const unsigned siblings = __match_any_sync(~0u, pred);
    const unsigned side = __ballot_sync(~0u, valid && (siblings & ((1u << i) - 1U)));
    const unsigned forks = __reduce_or_sync(~0u, pred >= 0 && __popc(siblings) > 1 ? 1u << prow : 0u);
    unsigned mask = 0;
    for (int j = 0; j < m; ++j) {
        const int r2 = __shfl_sync(~0u, row, j);
        if (path & (1u << j)) { mask |= 1u << r2; }
    }
    const int primary = min(17, __popc(__ballot_sync(~0u, valid && !(path & side))));
    if (!i && primary_out != nullptr) { *primary_out = primary; }
    if (!valid) { return; }
    out.parent[row] = i ? prow : -1;
    out.depth[row]  = t->dep[i];
    out.anc[row]    = mask;
    out.snap[row]   = (forks & (1u << row)) ? __popc(forks & ((1u << row) - 1U)) : -1;
    out.branch[row] = int(bool(path & side));
    out.reach[row]  = __expf(-fminf(68.0F, t->cost[i]));
    rank_out[row]   = i;
    for (int j = 0; j < 8; ++j) { side_out[row * 8 + j] = t->side[i][j]; }
    out.tokens[row] = t->tok[i];
    if (i) { out.draft[row - 1] = t->tok[i]; }
}

struct W18DebugBuffers {
    bool ready = false;
    std::int32_t* rank = nullptr;
    float* side = nullptr;
    std::int32_t primary = 0;
    W18TreeOutput out{};
};

W18DebugBuffers& w18_debug_buffers() {
    static W18DebugBuffers buffers;
    return buffers;
}

void w18_debug_allocate() {
    constexpr int M = 20;
    auto& d = w18_debug_buffers();
    if (d.ready) { return; }
    cudaError_t err = cudaMalloc(&d.rank, M * sizeof(std::int32_t));
    if (err == cudaSuccess) { err = cudaMalloc(&d.side, M * 8 * sizeof(float)); }
    if (err == cudaSuccess) { err = cudaMalloc(&d.out.draft, M * sizeof(std::int32_t)); }
    if (err == cudaSuccess) { err = cudaMalloc(&d.out.parent, M * sizeof(std::int32_t)); }
    if (err == cudaSuccess) { err = cudaMalloc(&d.out.depth, M * sizeof(std::int32_t)); }
    if (err == cudaSuccess) { err = cudaMalloc(&d.out.anc, M * sizeof(std::uint64_t)); }
    if (err == cudaSuccess) { err = cudaMalloc(&d.out.snap, M * sizeof(std::int32_t)); }
    if (err == cudaSuccess) { err = cudaMalloc(&d.out.branch, M * sizeof(std::int32_t)); }
    if (err == cudaSuccess) { err = cudaMalloc(&d.out.reach, M * sizeof(float)); }
    if (err == cudaSuccess) { err = cudaMalloc(&d.out.tokens, M * sizeof(std::int32_t)); }
    d.ready = err == cudaSuccess;
    if (!d.ready) {
        std::fprintf(stderr, "[w18] debug allocation failed: %s\n", cudaGetErrorString(err));
    }
}

void poe_w18_debug_launch(Poe::BasePool* pool, const Poe::Outputs* outputs, cudaStream_t stream) {
    auto& d = w18_debug_buffers();
    if (!d.ready) { return; }
    W18Roots roots{};
    poe_w18_tree_kernel<<<1, 256, 0, stream>>>(pool, outputs, 20, 0, d.out, roots, d.rank, d.side);
}

void poe_w20_dfs_launch(const Poe::Tree* tree, int m, cudaStream_t stream) {
    auto& d = w18_debug_buffers();
    if (!d.ready) { return; }
    poe_w20_dfs_kernel<<<1, 32, 0, stream>>>(tree, m, d.out, d.rank, d.side, &d.primary);
}

} // namespace

bool configure_spancast_poe(const std::filesystem::path& poe_path, const std::filesystem::path& wide_path) {
    std::ifstream poe(poe_path, std::ios::binary);
    std::ifstream wide(wide_path, std::ios::binary);
    if (!poe || !wide) { return false; }
    poe.seekg(0, std::ios::end);
    wide.seekg(0, std::ios::end);
    if (poe.tellg() != 39 * static_cast<std::streamoff>(sizeof(float)) ||
        wide.tellg() != 40 * static_cast<std::streamoff>(sizeof(float))) {
        return false;
    }
    poe.seekg(0);
    wide.seekg(0);
    Poe::Schedule schedule{};
    float coefficients[40]{};
    if (!poe.read(reinterpret_cast<char*>(&schedule), sizeof(schedule)) ||
        !wide.read(reinterpret_cast<char*>(coefficients), sizeof(coefficients))) {
        return false;
    }
    const cudaError_t err = Poe::configure_once(schedule, coefficients);
    if (err != cudaSuccess) {
        std::fprintf(stderr, "[dspark] Spancast PoE disabled: %s\n", cudaGetErrorString(err));
        return false;
    }
    w18_debug_allocate();
    return true;
}

std::size_t spancast_poe_workspace_bytes(std::int32_t max_depth) { return compute_layout(max_depth).total_bytes; }

void dspark_spancast_poe_propose(const SpancastRunArgs& args, cudaStream_t stream) {
    if (args.spancast_tiles == nullptr || args.scratch == nullptr || args.depth < 10 || args.depth > Poe::T) {
        throw std::invalid_argument("Spancast PoE: invalid propose arguments (depth must be 10..23)");
    }
    const PoeLayout lay = compute_layout(args.depth);
    auto* base          = static_cast<std::byte*>(args.scratch);
    auto* scratch_ptr   = reinterpret_cast<Poe::Scratch*>(base + lay.scratch_off);
    auto* outputs_ptr   = reinterpret_cast<Poe::Outputs*>(base + lay.outputs_off);
    auto* pool_ptr      = reinterpret_cast<Poe::BasePool*>(base + lay.pool_off);
    auto* slots_ptr     = reinterpret_cast<Poe::BaseSlot*>(base + lay.slots_off);
    auto* sub_ptr       = reinterpret_cast<std::int32_t*>(base + lay.sub_off);
    auto* base_ptr      = reinterpret_cast<float*>(base + lay.base_off);
    auto* ctx_ptr       = reinterpret_cast<float*>(base + lay.ctx_off);
    auto* proj_ptr      = reinterpret_cast<__nv_bfloat162*>(base + lay.proj_off);
    auto* lm_ptr        = reinterpret_cast<__nv_bfloat16*>(base + lay.lm_off);
    auto* tree_ptr      = reinterpret_cast<Poe::Tree*>(base + lay.tree_off);

    poe_prep_kernel<<<Poe::T, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(args.base_logits), args.draft_vocab, args.depth,
        args.hp, args.q34, args.q56, sub_ptr, base_ptr, ctx_ptr, slots_ptr);

    if (args.lm_head.qtype == QType::NVFP4) {
        const float global_scale = 1.0F / args.lm_head.weight_scale_divisor;
        poe_dequant_lm_nvfp4_kernel<<<args.depth * 64, 256, 0, stream>>>(
            static_cast<const std::uint8_t*>(args.lm_head.qdata),
            static_cast<const std::uint8_t*>(args.lm_head.scales), global_scale, sub_ptr, lm_ptr);
    } else if (args.lm_head.qtype == QType::Q8_G32_FP16) {
        poe_dequant_lm_q8_kernel<<<args.depth * 64, 256, 0, stream>>>(
            static_cast<const std::int8_t*>(args.lm_head.qdata),
            static_cast<const __half*>(args.lm_head.scales), sub_ptr, lm_ptr);
    } else {
        throw std::invalid_argument("Spancast PoE: lm_head must be NVFP4 or Q8_G32_FP16");
    }

    poe_transpose_kernel<<<128, 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(args.engram_k[0]),
        reinterpret_cast<const __nv_bfloat16*>(args.engram_k[1]), proj_ptr);

    Poe::Inputs inputs{};
    inputs.z      = reinterpret_cast<const __nv_bfloat16*>(args.z);
    inputs.root   = pool_ptr->tok + 1;
    inputs.prior  = pool_ptr->lp + 1;
    inputs.hist   = args.history;
    inputs.sub    = sub_ptr;
    inputs.ctx    = ctx_ptr;
    inputs.base   = base_ptr;
    Poe::Frozen frozen{};
    frozen.embedding = reinterpret_cast<const __nv_bfloat16*>(args.embedding);
    frozen.lm        = lm_ptr;
    frozen.vocab     = args.sub_ids;
    frozen.succ      = reinterpret_cast<const std::int8_t*>(args.markov_q8);
    frozen.scale     = args.markov_scales;
    frozen.pred      = reinterpret_cast<const __nv_bfloat16*>(args.pred_cb);
    for (int t = 0; t < 8; ++t) {
        frozen.e[t] = reinterpret_cast<const __nv_bfloat16*>(args.engram_tables[t]);
    }
    frozen.k[0] = reinterpret_cast<const __nv_bfloat16*>(args.engram_k[0]);
    frozen.k[1] = reinterpret_cast<const __nv_bfloat16*>(args.engram_k[1]);
    for (int g = 0; g < 4; ++g) { frozen.gate[g] = args.engram_gate[g]; }
    Poe::BaseInputs base_inputs{};
    base_inputs.slots = slots_ptr;
    base_inputs.hp    = args.hp;
    base_inputs.q34   = args.q34;
    base_inputs.q56   = args.q56;
    base_inputs.proj  = proj_ptr;

    Poe::seed<<<1, 256, 0, stream>>>(inputs, frozen, base_inputs, scratch_ptr, pool_ptr, nullptr);
    check_cuda(cudaGetLastError(), "seed");

    const Poe::Tile* weight = static_cast<const Poe::Tile*>(args.spancast_tiles);
    int K                   = 64;
    float alpha             = 0.0F;
    float tau               = 1.0F;
    int depth               = args.depth;
    float* trace            = nullptr;
    unsigned long long* ticks = nullptr;
    void* kargs[] = {&weight, &inputs, &frozen, &scratch_ptr, &outputs_ptr, &trace, &ticks,
                     &K, &alpha, &tau, &depth, &base_inputs, &pool_ptr};
    check_cuda(cudaLaunchCooperativeKernel(reinterpret_cast<const void*>(Poe::propose),
                                           dim3(Poe::blocks), dim3(Poe::NT), kargs, 0, stream),
               "cudaLaunchCooperativeKernel");

    bool tree_valid = false;
    if (args.full_history != nullptr && args.full_history_position != nullptr) {
        int* hits = &scratch_ptr->path[0][0];
        check_cuda(cudaMemsetAsync(tree_ptr, 0, sizeof(Poe::Tree), stream), "tree zero");
        Poe::recall<<<Poe::Neural, 128, 0, stream>>>(pool_ptr, outputs_ptr, args.full_history,
                                                    args.full_history_position, hits, args.depth);
        check_cuda(cudaGetLastError(), "recall");
        Poe::rank_tree<<<1, 512, 0, stream>>>(pool_ptr, outputs_ptr, args.full_history,
                                             args.full_history_position, hits, tree_ptr, args.depth);
        check_cuda(cudaGetLastError(), "rank_tree");
        poe_extract_tree_chain_kernel<<<1, 32, 0, stream>>>(
            tree_ptr, outputs_ptr, args.depth, args.vocab_size, args.drafts, args.confidence,
            args.candidates, args.proposal_q, args.poe_tree_tokens, args.poe_tree_parents,
            args.poe_tree_count);
        tree_valid = true;
    } else {
        poe_extract_chain_kernel<<<1, 32, 0, stream>>>(outputs_ptr, args.depth, args.vocab_size,
                                                       args.drafts, args.confidence, args.candidates,
                                                       args.proposal_q);
    }
    const char* w18_debug = std::getenv("INFERNIX_POE_W18_DEBUG");
    const char* w18_target = std::getenv("INFERNIX_POE_W18_TREE");
    const bool w18_debug_on = w18_debug != nullptr && *w18_debug != '\0' && *w18_debug != '0';
    const bool w18_target_on = w18_target != nullptr && *w18_target != '\0' && *w18_target != '0';
    const bool w20_dfs_on = tree_valid && w18_target_on;
    if (w20_dfs_on) {
        // W17 standard: rank_tree + the reference w20 DFS (instead of the RC18 builder).
        poe_w20_dfs_launch(tree_ptr, 20, stream);
    } else if (w18_debug_on) {
        poe_w18_debug_launch(pool_ptr, outputs_ptr, stream);
    }
    check_cuda(cudaGetLastError(), "chain extraction");
}

void poe_w18_debug_dump() {
    constexpr int M = 20;
    auto& d = w18_debug_buffers();
    if (!d.ready) { return; }
    std::int32_t parent[M]{}, depth[M]{}, tokens[M]{};
    float reach[M]{};
    cudaMemcpy(parent, d.out.parent, sizeof(parent), cudaMemcpyDeviceToHost);
    cudaMemcpy(depth, d.out.depth, sizeof(depth), cudaMemcpyDeviceToHost);
    cudaMemcpy(tokens, d.out.tokens, sizeof(tokens), cudaMemcpyDeviceToHost);
    cudaMemcpy(reach, d.out.reach, sizeof(reach), cudaMemcpyDeviceToHost);
    std::fprintf(stderr, "[w18] tree m=%d:", M);
    for (int i = 0; i < M; ++i) {
        std::fprintf(stderr, " %d(p=%d,d=%d,r=%.3g)", tokens[i], parent[i], depth[i], reach[i]);
    }
    std::fprintf(stderr, "\n");
}

bool poe_w18_read(std::int32_t* tokens, std::int32_t* parents, std::int32_t* depths, float* reach) {
    auto& d = w18_debug_buffers();
    if (!d.ready) { return false; }
    cudaMemcpy(tokens, d.out.tokens, 20 * sizeof(std::int32_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(parents, d.out.parent, 20 * sizeof(std::int32_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(depths, d.out.depth, 20 * sizeof(std::int32_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(reach, d.out.reach, 20 * sizeof(float), cudaMemcpyDeviceToHost);
    return true;
}

bool poe_w17_tree_read(std::int32_t* tokens, std::int32_t* parents, std::int32_t* depths, float* reach,
                       float* side, std::int32_t* rank, std::int32_t* primary) {
    auto& d = w18_debug_buffers();
    if (!d.ready) { return false; }
    cudaMemcpy(tokens, d.out.tokens, 20 * sizeof(std::int32_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(parents, d.out.parent, 20 * sizeof(std::int32_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(depths, d.out.depth, 20 * sizeof(std::int32_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(reach, d.out.reach, 20 * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(side, d.side, 20 * 8 * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(rank, d.rank, 20 * sizeof(std::int32_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(primary, &d.primary, sizeof(std::int32_t), cudaMemcpyDeviceToHost);
    return true;
}

} // namespace infernix::ops::aldrise
