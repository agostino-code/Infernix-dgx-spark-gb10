// SPDX-License-Identifier: Apache-2.0
#include "infernix/ops/aldrise_spancast.h"

#include "ops/aldrise/spancast_v28_gb10.cuh"
#include "ops/linear/nvfp4/nvfp4_codec.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace infernix::ops::aldrise {
namespace {

constexpr std::size_t align256(std::size_t n) noexcept { return (n + 255ULL) & ~255ULL; }

inline void check_cuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("Spancast CUDA error (") + what + "): " + cudaGetErrorString(err));
    }
}

struct SpancastLayout {
    std::size_t scratch_off      = 0;
    std::size_t outputs_off      = 0;
    std::size_t z_pad_off        = 0;
    std::size_t sub_off          = 0;
    std::size_t base_off         = 0;
    std::size_t ctx_off          = 0;
    std::size_t root_off         = 0;
    std::size_t prior_off        = 0;
    std::size_t lm_shortlist_off = 0;
    std::size_t total_bytes      = 0;
};

SpancastLayout compute_layout(std::int32_t max_depth) {
    SpancastLayout l;
    std::size_t off = 0;
    auto take       = [&](std::size_t bytes) {
        const std::size_t begin = off;
        off += align256(bytes);
        return begin;
    };
    const std::size_t depth = static_cast<std::size_t>(std::max<std::int32_t>(2, std::min<std::int32_t>(spancast::T, max_depth)));
    l.scratch_off      = take(sizeof(spancast::Scratch));
    l.outputs_off      = take(sizeof(spancast::Outputs));
    l.z_pad_off        = take(static_cast<std::size_t>(spancast::T) * spancast::F * sizeof(__nv_bfloat16));
    l.sub_off          = take(static_cast<std::size_t>(spancast::T) * spancast::U * sizeof(std::int32_t));
    l.base_off         = take(static_cast<std::size_t>(spancast::T) * spancast::U * sizeof(float));
    l.ctx_off          = take(static_cast<std::size_t>(spancast::T) * 384ULL * sizeof(float));
    l.root_off         = take(static_cast<std::size_t>(spancast::B) * sizeof(std::int32_t));
    l.prior_off        = take(static_cast<std::size_t>(spancast::B) * sizeof(float));
    l.lm_shortlist_off = take(depth * 64ULL * spancast::F * sizeof(__nv_bfloat16));
    l.total_bytes      = off;
    return l;
}

// Prepares z_pad [23, 2048], ctx [23, 384], root [4], prior [4], and top-64 shortlist sub/base [23, 128].
// Launch: grid = spancast::T (23), block = 256.
__global__ __launch_bounds__(256)
void spancast_prep_kernel(const __nv_bfloat16* __restrict__ z,
                          const __nv_bfloat16* __restrict__ base_logits,
                          const float* __restrict__ hp,
                          const float* __restrict__ q34,
                          const float* __restrict__ q56,
                          const std::int32_t* __restrict__ slot0_cands,
                          const float* __restrict__ slot0_q,
                          std::int32_t draft_vocab,
                          std::int32_t depth,
                          __nv_bfloat16* __restrict__ z_pad,
                          std::int32_t* __restrict__ sub_out,
                          float* __restrict__ base_out,
                          float* __restrict__ ctx_out,
                          std::int32_t* __restrict__ root_out,
                          float* __restrict__ prior_out) {
    const int d   = blockIdx.x;
    const int tid = threadIdx.x;

    // 1. Copy/zero-pad z_pad[d, 0..2047] and ctx[d, 0..383].
    if (d < depth) {
        const __nv_bfloat16* z_src = z + static_cast<std::size_t>(d) * spancast::F;
        __nv_bfloat16* z_dst       = z_pad + static_cast<std::size_t>(d) * spancast::F;
        for (int i = tid; i < spancast::F; i += 256) { z_dst[i] = z_src[i]; }

        float* ctx_dst = ctx_out + static_cast<std::size_t>(d) * 384;
        ctx_dst[tid]   = hp[static_cast<std::size_t>(d) * 256 + tid];
        if (tid < 64) {
            ctx_dst[256 + tid] = q34[static_cast<std::size_t>(d) * 64 + tid];
            ctx_dst[320 + tid] = q56[static_cast<std::size_t>(d) * 64 + tid];
        }
    } else {
        __nv_bfloat16* z_dst = z_pad + static_cast<std::size_t>(d) * spancast::F;
        for (int i = tid; i < spancast::F; i += 256) { z_dst[i] = __float2bfloat16(0.0F); }
        float* ctx_dst = ctx_out + static_cast<std::size_t>(d) * 384;
        ctx_dst[tid]   = 0.0F;
        if (tid < 128) { ctx_dst[256 + tid] = 0.0F; }
    }

    // 2. Root candidates and log-priors from slot 0.
    if (d == 0 && tid < spancast::B) {
        root_out[tid]  = slot0_cands[tid];
        const float qv = fmaxf(slot0_q[tid], 1.0e-30F);
        prior_out[tid] = __logf(qv);
    }

    // 3. Extract top-64 draft-vocab shortlist for depth d (zero-fill padded depths >= depth).
    std::int32_t* sub_dst = sub_out + static_cast<std::size_t>(d) * spancast::U;
    float* base_dst       = base_out + static_cast<std::size_t>(d) * spancast::U;
    if (d >= depth) {
        if (tid < spancast::U) {
            sub_dst[tid]  = 0;
            base_dst[tid] = -1.0e30F;
        }
        return;
    }

    // Each of the 256 threads keeps its top-2 (val, idx) over its strided slice -> 512 candidates in smem.
    float v0 = -CUDART_INF_F, v1 = -CUDART_INF_F;
    int i0 = 0, i1 = 0;
    const __nv_bfloat16* logits = base_logits + static_cast<std::size_t>(d) * draft_vocab;
    for (int r = tid; r < draft_vocab; r += 256) {
        const float val = __bfloat162float(logits[r]);
        if (val > v0) {
            v1 = v0;
            i1 = i0;
            v0 = val;
            i0 = r;
        } else if (val > v1) {
            v1 = val;
            i1 = r;
        }
    }

    __shared__ float cand_val[512];
    __shared__ int cand_idx[512];
    __shared__ float warp_max[8];
    __shared__ int warp_pos[8];
    cand_val[tid]       = v0;
    cand_idx[tid]       = i0;
    cand_val[tid + 256] = v1;
    cand_idx[tid + 256] = i1;
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    for (int k = 0; k < 64; ++k) {
        float a = cand_val[tid];
        int pa  = tid;
        float b = cand_val[tid + 256];
        int pb  = tid + 256;
        if (b > a) {
            a  = b;
            pa = pb;
        }
        // Warp reduction for max.
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, a, off);
            const int op   = __shfl_xor_sync(0xffffffffu, pa, off);
            if (ov > a || (ov == a && op < pa)) {
                a  = ov;
                pa = op;
            }
        }
        if (lane == 0) {
            warp_max[warp] = a;
            warp_pos[warp] = pa;
        }
        __syncthreads();
        if (tid == 0) {
            float best_v = warp_max[0];
            int best_p   = warp_pos[0];
            #pragma unroll
            for (int w = 1; w < 8; ++w) {
                if (warp_max[w] > best_v || (warp_max[w] == best_v && warp_pos[w] < best_p)) {
                    best_v = warp_max[w];
                    best_p = warp_pos[w];
                }
            }
            sub_dst[k]       = cand_idx[best_p];
            base_dst[k]      = best_v;
            cand_val[best_p] = -CUDART_INF_F;
        }
        __syncthreads();
    }
    if (tid >= 64 && tid < spancast::U) {
        sub_dst[tid]  = 0;
        base_dst[tid] = -1.0e30F;
    }
}

// Dequantizes the depth * 64 shortlisted rows of NVFP4 lm_head [draft_vocab, 2048] into BF16 [depth * 64, 2048].
// Launch: grid = depth * 64, block = 256 (each thread decodes 8 elements = 4 packed bytes).
__global__ __launch_bounds__(256)
void spancast_dequant_lm_nvfp4_kernel(const std::uint8_t* __restrict__ qdata,
                                      const std::uint8_t* __restrict__ scales,
                                      float global_scale,
                                      const std::int32_t* __restrict__ sub,
                                      __nv_bfloat16* __restrict__ out) {
    const int idx        = blockIdx.x; // 0 .. depth*64 - 1
    const int d          = idx >> 6;
    const int r          = idx & 63;
    const int parent_row = sub[d * spancast::U + r];
    const int tid        = threadIdx.x; // 0 .. 255 -> 8 cols = 4 bytes
    const int col_base   = tid * 8;
    const int group      = col_base >> 4; // 0 .. 127 (16 elements per group)

    // M128x4 scale offset for K=2048 (kScaleTilesPerRow = 2048 / 64 = 32).
    const int m_tile       = parent_row >> 7;
    const int row_inner    = parent_row & 127;
    const int scale_tile   = group >> 2;
    const int scale_lane   = group & 3;
    const int row_mod32    = row_inner & 31;
    const int row_quartile = row_inner >> 5;
    const std::int64_t soff =
        static_cast<std::int64_t>(m_tile * 32 + scale_tile) * 512 + row_mod32 * 16 + row_quartile * 4 + scale_lane;
    const float sc = detail::decode_nvfp4_e4m3(scales[soff]) * global_scale;

    const std::uint8_t* row_q = qdata + static_cast<std::int64_t>(parent_row) * 1024 + (col_base >> 1);
    __nv_bfloat16* dst        = out + static_cast<std::int64_t>(idx) * spancast::F + col_base;
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        const float2 pair = detail::decode_nvfp4_e2m1x2(row_q[b]);
        dst[2 * b + 0]    = __float2bfloat16(pair.x * sc);
        dst[2 * b + 1]    = __float2bfloat16(pair.y * sc);
    }
}

// Dequantizes the depth * 64 shortlisted rows of Q8_G32_FP16 RowSplit lm_head into BF16 [depth * 64, 2048].
__global__ __launch_bounds__(256)
void spancast_dequant_lm_q8_kernel(const std::int8_t* __restrict__ qdata,
                                   const __half* __restrict__ scales,
                                   const std::int32_t* __restrict__ sub,
                                   __nv_bfloat16* __restrict__ out) {
    const int idx        = blockIdx.x;
    const int d          = idx >> 6;
    const int r          = idx & 63;
    const int parent_row = sub[d * spancast::U + r];
    const int tid        = threadIdx.x;
    const int col_base   = tid * 8;
    const int group      = col_base >> 5; // 32 elements per group
    const float sc       = __half2float(scales[static_cast<std::int64_t>(parent_row) * 64 + group]);
    const std::int8_t* q = qdata + static_cast<std::int64_t>(parent_row) * spancast::F + col_base;
    __nv_bfloat16* dst   = out + static_cast<std::int64_t>(idx) * spancast::F + col_base;
    #pragma unroll
    for (int j = 0; j < 8; ++j) { dst[j] = __float2bfloat16(static_cast<float>(q[j]) * sc); }
}

// Walks backwards from best beam at depth - 1 to write recurrent-conditioned drafts[0..depth-1] and
// confidence[0..depth-1]. The slot-0 candidates/prior come from the selector, so slots 1..depth-1
// get a 1-hot distribution over 16 remapped IDs: exact at any T (the draft token carries all of the
// proposal mass, so sparse rejection is unchanged), but it forgoes the neural selector's 16-way
// proposal, which is what a T>0 request loses acceptance on.
__global__ __launch_bounds__(32)
void spancast_extract_chain_kernel(const spancast::Outputs* __restrict__ out,
                                   std::int32_t depth,
                                   std::int32_t vocab_size,
                                   std::int32_t* __restrict__ drafts,
                                   float* __restrict__ confidence,
                                   std::int32_t* __restrict__ candidates,
                                   float* __restrict__ proposal_q) {
    if (threadIdx.x != 0) { return; }
    int b      = 0;
    float best = out->score[depth - 1][0];
    for (int l = 1; l < spancast::B; ++l) {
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

// The v28 proposer is one cooperative grid of exactly spancast::blocks CTAs that synchronize
// through grid-wide barriers, so every CTA must be resident simultaneously. A device that cannot
// co-schedule all of them deadlocks or fails the launch, and the failure surfaces per round instead
// of at load. The reference refuses to install the weights on such a device; here the same check
// gates installation, so an unsupported device keeps the neural path and says why.
bool spancast_launch_supported(std::string* why) {
    int device = 0;
    if (const cudaError_t err = cudaGetDevice(&device); err != cudaSuccess) {
        *why = std::string("cudaGetDevice failed: ") + cudaGetErrorString(err);
        return false;
    }
    cudaDeviceProp prop{};
    if (const cudaError_t err = cudaGetDeviceProperties(&prop, device); err != cudaSuccess) {
        *why = std::string("cudaGetDeviceProperties failed: ") + cudaGetErrorString(err);
        return false;
    }
    if (prop.cooperativeLaunch == 0) {
        *why = "device does not support cooperative launch";
        return false;
    }
    int occupancy = 0;
    if (const cudaError_t err =
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occupancy, spancast::propose, spancast::NT, 0);
        err != cudaSuccess) {
        *why = std::string("cudaOccupancyMaxActiveBlocksPerMultiprocessor failed: ") + cudaGetErrorString(err);
        return false;
    }
    const int resident = occupancy * prop.multiProcessorCount;
    if (resident < spancast::blocks) {
        *why = "grid needs " + std::to_string(spancast::blocks) + " co-resident CTAs, " + std::to_string(occupancy) +
               " CTAs/SM x " + std::to_string(prop.multiProcessorCount) + " SMs fits " + std::to_string(resident);
        return false;
    }
    return true;
}

} // namespace

SpancastWeights::~SpancastWeights() {
    if (device_tiles != nullptr) { (void)cudaFree(device_tiles); }
}

SpancastWeights::SpancastWeights(SpancastWeights&& other) noexcept
    : device_tiles(other.device_tiles), bytes(other.bytes) {
    other.device_tiles = nullptr;
    other.bytes        = 0;
}

SpancastWeights& SpancastWeights::operator=(SpancastWeights&& other) noexcept {
    if (this != &other) {
        if (device_tiles != nullptr) { (void)cudaFree(device_tiles); }
        device_tiles       = other.device_tiles;
        bytes              = other.bytes;
        other.device_tiles = nullptr;
        other.bytes        = 0;
    }
    return *this;
}

SpancastWeights load_spancast_weights(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) { throw std::runtime_error("Spancast: cannot open " + path.string()); }
    const std::streamsize sz = in.tellg();
    if (sz != static_cast<std::streamsize>(spancast::weightBytes)) {
        throw std::runtime_error("Spancast: expected " + std::to_string(spancast::weightBytes) + " bytes in " +
                                 path.string() + ", got " + std::to_string(sz));
    }
    std::string why;
    if (!spancast_launch_supported(&why)) {
        std::fprintf(stderr, "[dspark] Spancast disabled: %s\n", why.c_str());
        return SpancastWeights{};
    }
    std::vector<std::byte> host(static_cast<std::size_t>(sz));
    in.seekg(0);
    if (!in.read(reinterpret_cast<char*>(host.data()), sz)) {
        throw std::runtime_error("Spancast: failed reading " + path.string());
    }
    SpancastWeights out;
    out.bytes = host.size();
    check_cuda(cudaMalloc(&out.device_tiles, out.bytes), "cudaMalloc");
    check_cuda(cudaMemcpy(out.device_tiles, host.data(), out.bytes, cudaMemcpyHostToDevice), "cudaMemcpy");
    return out;
}

std::size_t spancast_workspace_bytes(std::int32_t max_depth) { return compute_layout(max_depth).total_bytes; }

void dspark_spancast_propose(const SpancastRunArgs& args, cudaStream_t stream) {
    if (args.spancast_tiles == nullptr || args.scratch == nullptr || args.depth < 2 || args.depth > spancast::T) {
        throw std::invalid_argument("Spancast: invalid propose arguments");
    }
    const SpancastLayout lay = compute_layout(args.depth);
    auto* base               = static_cast<std::byte*>(args.scratch);
    auto* scratch_ptr        = reinterpret_cast<spancast::Scratch*>(base + lay.scratch_off);
    auto* outputs_ptr        = reinterpret_cast<spancast::Outputs*>(base + lay.outputs_off);
    auto* z_pad_ptr          = reinterpret_cast<__nv_bfloat16*>(base + lay.z_pad_off);
    auto* sub_ptr            = reinterpret_cast<std::int32_t*>(base + lay.sub_off);
    auto* base_ptr           = reinterpret_cast<float*>(base + lay.base_off);
    auto* ctx_ptr            = reinterpret_cast<float*>(base + lay.ctx_off);
    auto* root_ptr           = reinterpret_cast<std::int32_t*>(base + lay.root_off);
    auto* prior_ptr          = reinterpret_cast<float*>(base + lay.prior_off);
    auto* lm_short_ptr       = reinterpret_cast<__nv_bfloat16*>(base + lay.lm_shortlist_off);

    spancast_prep_kernel<<<spancast::T, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(args.z),
        reinterpret_cast<const __nv_bfloat16*>(args.base_logits), args.hp, args.q34, args.q56,
        args.slot0_cands, args.slot0_q, args.draft_vocab, args.depth, z_pad_ptr, sub_ptr, base_ptr, ctx_ptr,
        root_ptr, prior_ptr);

    if (args.lm_head.qtype == QType::NVFP4) {
        const float global_scale = 1.0F / args.lm_head.weight_scale_divisor;
        spancast_dequant_lm_nvfp4_kernel<<<args.depth * 64, 256, 0, stream>>>(
            static_cast<const std::uint8_t*>(args.lm_head.qdata),
            static_cast<const std::uint8_t*>(args.lm_head.scales), global_scale, sub_ptr, lm_short_ptr);
    } else if (args.lm_head.qtype == QType::Q8_G32_FP16) {
        spancast_dequant_lm_q8_kernel<<<args.depth * 64, 256, 0, stream>>>(
            static_cast<const std::int8_t*>(args.lm_head.qdata),
            static_cast<const __half*>(args.lm_head.scales), sub_ptr, lm_short_ptr);
    } else {
        throw std::invalid_argument("Spancast: lm_head must be NVFP4 or Q8_G32_FP16");
    }

    const auto* tiles = static_cast<const spancast::Tile*>(args.spancast_tiles);
    spancast::Inputs inputs{
        .z     = z_pad_ptr,
        .root  = root_ptr,
        .prior = prior_ptr,
        .hist  = args.history,
        .sub   = sub_ptr,
        .ctx   = ctx_ptr,
        .base  = base_ptr,
    };
    spancast::Frozen frozen{};
    frozen.embedding = reinterpret_cast<const __nv_bfloat16*>(args.embedding);
    frozen.lm        = lm_short_ptr;
    frozen.vocab     = args.sub_ids;
    frozen.succ      = reinterpret_cast<const std::int8_t*>(args.markov_q8);
    frozen.scale     = args.markov_scales;
    frozen.pred      = reinterpret_cast<const __nv_bfloat16*>(args.pred_cb);
    for (int t = 0; t < 8; ++t) { frozen.e[t] = reinterpret_cast<const __nv_bfloat16*>(args.engram_tables[t]); }
    frozen.k[0] = reinterpret_cast<const __nv_bfloat16*>(args.engram_k[0]);
    frozen.k[1] = reinterpret_cast<const __nv_bfloat16*>(args.engram_k[1]);
    for (int g = 0; g < 4; ++g) { frozen.gate[g] = args.engram_gate[g]; }

    float* trace              = nullptr;
    unsigned long long* ticks = nullptr;
    int K                     = 64;
    float alpha               = args.alpha;
    float tau                 = args.tau;
    int depth                 = args.depth;
    void* kargs[]             = {&tiles, &inputs, &frozen, &scratch_ptr, &outputs_ptr,
                                 &trace, &ticks,  &K,      &alpha,       &tau, &depth};
    check_cuda(cudaLaunchCooperativeKernel(reinterpret_cast<const void*>(spancast::propose),
                                           dim3(spancast::blocks), dim3(spancast::NT), kargs, 0, stream),
               "cudaLaunchCooperativeKernel");

    spancast_extract_chain_kernel<<<1, 32, 0, stream>>>(outputs_ptr, args.depth, args.vocab_size, args.drafts,
                                                        args.confidence, args.candidates, args.proposal_q);
}

} // namespace infernix::ops::aldrise
