#include "models/muse_glimmer/execution/residual_rms_fused.h"

#include "core/device.h"
#include "core/pdl.cuh"
#include "ops/kernel/rmsnorm.cuh"
#include "ops/linear/nvfp4/nvfp4_column_terms.cuh"

#include <array>
#include <cstddef>
#include <stdexcept>

namespace infernix::models::muse_glimmer::residual_rms {
namespace {

using BF = __nv_bfloat16;
constexpr int threads = 256;
constexpr int h = static_cast<int>(kTargetHiddenSize);
constexpr int features_per_thread = h / threads;
static_assert(h % threads == 0 && sizeof(BF) == 2);

// Preserve the production offset-RMS kernel's thread i, i+256, ... accumulation order,
// shared 256-float tree, runtime-width division, rsqrt, epilogue and BF16 casts. Separate
// scratch trees prevent a fast warp overwriting the first tree before a slow warp reads it.
//
// Cut (--ablate): the normed branch y loses fl32(alpha c) d before the add, c = d . y summed in the same order.
template <bool Cut>
__global__ __launch_bounds__(threads)
void post_residual_next(const BF* __restrict__ branch, const BF* __restrict__ post_gain,
                        BF* __restrict__ residual, const BF* __restrict__ next_gain,
                        BF* __restrict__ next, int d, float post_eps, float next_eps, ops::DirectionCut cut) {
    pdl::enter();
    const auto tid = static_cast<int>(threadIdx.x);
    const auto base = static_cast<std::size_t>(blockIdx.x) * h;
    __shared__ float post_tree[threads], next_tree[threads];
    BF hold[features_per_thread];
    float post_sq = 0.F;
#pragma unroll
    for (int j = 0; j < features_per_thread; ++j) {
        const BF b = branch[base + tid + j * threads];
        hold[j]    = b;
        const float x = __bfloat162float(b);
        post_sq += x * x;
    }
    const float post_inv = ops::rmsnorm_generic_inv(post_sq, post_tree, d, post_eps);
    float next_sq = 0.F;
    float removed = 0.F; // fl32(alpha c)
    if constexpr (Cut) {
        __shared__ float cut_tree[threads];
        if (cut.lane_on == nullptr || cut.lane_on[cut.slots[static_cast<int>(blockIdx.x) / cut.width]] != 0) {
            float dot = 0.F;
#pragma unroll
            for (int j = 0; j < features_per_thread; ++j) {
                const int feature = tid + j * threads;
                const BF post = __float2bfloat16_rn(ops::rmsnorm_epilogue<ops::RmsEpilogue::Offset>(
                    __bfloat162float(hold[j]), post_inv, __bfloat162float(post_gain[feature]), 0.F));
                dot += cut.direction[feature] * __bfloat162float(post);
            }
            cut_tree[tid] = dot;
            __syncthreads();
            for (int stride = threads / 2; stride > 0; stride >>= 1) {
                if (tid < stride) { cut_tree[tid] += cut_tree[tid + stride]; }
                __syncthreads();
            }
            removed = cut.alpha * cut_tree[0];
        }
    }
#pragma unroll
    for (int j = 0; j < features_per_thread; ++j) {
        const int feature = tid + j * threads;
        const auto i = base + feature;
        const BF post = __float2bfloat16_rn(ops::rmsnorm_epilogue<ops::RmsEpilogue::Offset>(
            __bfloat162float(hold[j]), post_inv, __bfloat162float(post_gain[feature]), 0.F));
        float added = __bfloat162float(post);
        if constexpr (Cut) {
            if (removed != 0.F) { added = fmaf(-removed, cut.direction[feature], added); }
        }
        const BF sum = __float2bfloat16_rn(__bfloat162float(residual[i]) + added);
        residual[i] = sum;
        hold[j] = sum;
        const float x = __bfloat162float(sum);
        next_sq += x * x;
    }
    const float next_inv = ops::rmsnorm_generic_inv(next_sq, next_tree, d, next_eps);
#pragma unroll
    for (int j = 0; j < features_per_thread; ++j) {
        const int feature = tid + j * threads;
        next[base + feature] = __float2bfloat16_rn(ops::rmsnorm_epilogue<ops::RmsEpilogue::Offset>(
            __bfloat162float(hold[j]), next_inv, __bfloat162float(next_gain[feature]), 0.F));
    }
}

bool shape(const Tensor& t, int width, int rows) {
    return t.data && t.dtype == DType::BF16 && t.ne[0] == width && t.ne[1] == rows &&
           t.ne[2] == 1 && t.ne[3] == 1 && t.is_contiguous() &&
           reinterpret_cast<std::uintptr_t>(t.data) % alignof(BF) == 0;
}

bool overlaps(const Tensor& a, const Tensor& b) {
    const auto x = reinterpret_cast<std::uintptr_t>(a.data), y = reinterpret_cast<std::uintptr_t>(b.data);
    return x <= y ? y - x < a.bytes() : x - y < b.bytes();
}

} // namespace

Receipt try_fused(const Tensor& branch, const Tensor& post_gain, Tensor& residual, const Tensor& next_gain,
                  Tensor& next, int capability, cudaStream_t stream, const ops::DirectionCut& cut) {
    const auto rows = branch.ne[1];
    const auto route = select(branch.ne[0], rows, capability);
    if (route != Route::Fused) { return {route}; }
    if (!shape(branch, h, rows) || !shape(post_gain, h, 1) || !shape(residual, h, rows) ||
        !shape(next_gain, h, 1) || !shape(next, h, rows)) {
        throw std::invalid_argument("Muse fused residual RMS requires exact packed BF16 tensor views");
    }
    // The two read-only gains may be shared (e.g. fixtures). Neither write view may
    // alias any source or the other write, including overlapping subviews.
    const std::array<const Tensor*, 3> read_only{&branch, &post_gain, &next_gain};
    if (overlaps(residual, next)) { throw std::invalid_argument("Muse fused residual RMS overlapping outputs"); }
    for (const auto* in : read_only) {
        if (overlaps(residual, *in) || overlaps(next, *in)) {
            throw std::invalid_argument("Muse fused residual RMS aliases input");
        }
    }
    if (cut.active() && (reinterpret_cast<std::uintptr_t>(cut.direction) % alignof(float) != 0 || !(cut.alpha > 0.F) ||
                         !(cut.alpha <= 4.F) || cut.width < 1 || (cut.lane_on != nullptr && cut.slots == nullptr))) {
        throw std::invalid_argument("Muse fused residual RMS: an invalid cut");
    }
    const auto kernel = cut.active() ? post_residual_next<true> : post_residual_next<false>;
    CUDA_CHECK(pdl::launch_consumer({dim3(rows), dim3(threads), 0, stream}, kernel,
        static_cast<const BF*>(branch.data), static_cast<const BF*>(post_gain.data),
        static_cast<BF*>(residual.data), static_cast<const BF*>(next_gain.data),
        static_cast<BF*>(next.data), static_cast<int>(branch.ne[0]), kPostEps, kNextEps, cut));
    return {Route::Fused, static_cast<std::uint32_t>(rows), 1};
}

namespace {

template <bool Cut>
__global__ __launch_bounds__(threads, 2) void post_residual_next_column_terms(
    const BF* __restrict__ branch, const BF* __restrict__ post_gain, BF* __restrict__ residual,
    const BF* __restrict__ next_gain, std::uint8_t* __restrict__ codes,
    std::uint8_t* __restrict__ scales, float* __restrict__ inverse, std::int64_t code_plane,
    std::int64_t scale_plane, int tokens, float post_eps, float next_eps, ops::DirectionCut cut) {
    using namespace ops::detail;
    constexpr int kTerms  = kNvfp4ColumnTerms;
    constexpr auto kLayout = kNvfp4ColumnTermsTiled;
    constexpr int kGroups = h / 16; // 416 = 13 * 32
    static_assert((kGroups % 32) == 0);

    pdl::enter();
    const int tid          = static_cast<int>(threadIdx.x);
    const int total_blocks = static_cast<int>(gridDim.x);
    const int token        = total_blocks > 256 ? (total_blocks - 1 - static_cast<int>(blockIdx.x))
                                                : static_cast<int>(blockIdx.x);
    if (token >= tokens) {
        for (int group = tid; group < kGroups; group += threads) {
            const std::int64_t code_at  = static_cast<std::int64_t>(token) * (h / 2) + group * 8;
            const std::int64_t scale_at = nvfp4_tiled_scale_offset<Nvfp4ColumnTermsRow<h>, kLayout>(token, group);
#pragma unroll
            for (int term = 0; term < kTerms; ++term) {
                ops::store_vec(codes + term * code_plane + code_at, make_uint2(0U, 0U));
                scales[term * scale_plane + scale_at] = 0;
            }
        }
        return;
    }

    const auto base = static_cast<std::size_t>(token) * h;
    __shared__ float post_tree[threads], next_tree[threads];
    __shared__ std::uint32_t tops[8];
    __shared__ alignas(16) BF smem_next[h];
    BF hold[features_per_thread];
    float post_sq = 0.F;
#pragma unroll
    for (int j = 0; j < features_per_thread; ++j) {
        const BF b    = branch[base + tid + j * threads];
        hold[j]       = b;
        const float x = __bfloat162float(b);
        post_sq += x * x;
    }
    const float post_inv = ops::rmsnorm_generic_inv(post_sq, post_tree, h, post_eps);
    float next_sq        = 0.F;
    float removed        = 0.F;
    if constexpr (Cut) {
        __shared__ float cut_tree[threads];
        if (cut.lane_on == nullptr || cut.lane_on[cut.slots[token / cut.width]] != 0) {
            float dot = 0.F;
#pragma unroll
            for (int j = 0; j < features_per_thread; ++j) {
                const int feature = tid + j * threads;
                const BF post     = __float2bfloat16_rn(ops::rmsnorm_epilogue<ops::RmsEpilogue::Offset>(
                    __bfloat162float(hold[j]), post_inv, __bfloat162float(post_gain[feature]), 0.F));
                dot += cut.direction[feature] * __bfloat162float(post);
            }
            cut_tree[tid] = dot;
            __syncthreads();
            for (int stride = threads / 2; stride > 0; stride >>= 1) {
                if (tid < stride) { cut_tree[tid] += cut_tree[tid + stride]; }
                __syncthreads();
            }
            removed = cut.alpha * cut_tree[0];
        }
    }
#pragma unroll
    for (int j = 0; j < features_per_thread; ++j) {
        const int feature = tid + j * threads;
        const auto i      = base + feature;
        const BF post     = __float2bfloat16_rn(ops::rmsnorm_epilogue<ops::RmsEpilogue::Offset>(
            __bfloat162float(hold[j]), post_inv, __bfloat162float(post_gain[feature]), 0.F));
        float added = __bfloat162float(post);
        if constexpr (Cut) {
            if (removed != 0.F) { added = fmaf(-removed, cut.direction[feature], added); }
        }
        const BF sum  = __float2bfloat16_rn(__bfloat162float(residual[i]) + added);
        residual[i]   = sum;
        hold[j]       = sum;
        const float x = __bfloat162float(sum);
        next_sq += x * x;
    }
    const float next_inv = ops::rmsnorm_generic_inv(next_sq, next_tree, h, next_eps);
    std::uint32_t top    = 0;
#pragma unroll
    for (int j = 0; j < features_per_thread; ++j) {
        const int feature = tid + j * threads;
        const BF nv       = __float2bfloat16_rn(ops::rmsnorm_epilogue<ops::RmsEpilogue::Offset>(
            __bfloat162float(hold[j]), next_inv, __bfloat162float(next_gain[feature]), 0.F));
        smem_next[feature] = nv;
        const std::uint16_t raw = *reinterpret_cast<const std::uint16_t*>(&nv);
        top = max(top, static_cast<std::uint32_t>(raw & 0x7FFFU));
    }
    const int lane = tid & 31, warp = tid >> 5;
#pragma unroll
    for (int stride = 16; stride > 0; stride >>= 1) {
        top = max(top, __shfl_xor_sync(0xFFFFFFFFU, top, stride));
    }
    if (lane == 0) { tops[warp] = top; }
    __syncthreads();
#pragma unroll
    for (int w = 0; w < 8; ++w) { top = max(top, tops[w]); }
    const std::uint32_t exponent = min(max(top >> 7, 11U), 254U);
    const float scale            = __uint_as_float((264U - exponent) << 23);
    if (tid == 0) { inverse[token] = __uint_as_float((exponent - 10U) << 23); }

#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int base_group = (warp + pass * 8) * 32;
        if (base_group >= kGroups) { break; }
        uint4 p0{}, p1{};
        load_nvfp4_warp_coalesced_k16(smem_next + base_group * 16, lane, p0, p1);
        const int group = base_group + (lane >> 1) + ((lane & 1) ? 16 : 0);
        const std::uint32_t words[8] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w};
        Nvfp4QuantizedK16 encoded[kTerms];
        quantize_nvfp4_terms_words<kTerms>(words, scale, encoded);
        const std::int64_t code_at = static_cast<std::int64_t>(token) * (h / 2) + group * 8;
        const std::int64_t scale_at =
            nvfp4_tiled_scale_offset<Nvfp4ColumnTermsRow<h>, kLayout>(token, group);
#pragma unroll
        for (int term = 0; term < kTerms; ++term) {
            ops::store_vec(codes + term * code_plane + code_at,
                           make_uint2(encoded[term].codes_lo, encoded[term].codes_hi));
            store_nvfp4_scale_quad<true>(scales + term * scale_plane, scale_at,
                                         encoded[term].scale, tid);
        }
    }
    pdl::trigger_dependents();
}

} // namespace

Receipt try_fused_column_terms(const Tensor& branch, const Tensor& post_gain, Tensor& residual,
                               const Tensor& next_gain, WorkspaceArena& workspace,
                               PreencodedColumnTerms& terms, int capability, cudaStream_t stream,
                               const ops::DirectionCut& cut) {
    const auto rows  = branch.ne[1];
    const auto route = select(branch.ne[0], rows, capability);
    if (route != Route::Fused) { return {route}; }
    if (!shape(branch, h, rows) || !shape(post_gain, h, 1) || !shape(residual, h, rows) ||
        !shape(next_gain, h, 1)) {
        throw std::invalid_argument("Muse fused residual column terms requires packed BF16 views");
    }
    const std::array<const Tensor*, 3> read_only{&branch, &post_gain, &next_gain};
    for (const auto* in : read_only) {
        if (overlaps(residual, *in)) {
            throw std::invalid_argument("Muse fused residual column terms aliases input");
        }
    }
    if (cut.active() && (reinterpret_cast<std::uintptr_t>(cut.direction) % alignof(float) != 0 ||
                         !(cut.alpha > 0.F) || !(cut.alpha <= 4.F) || cut.width < 1 ||
                         (cut.lane_on != nullptr && cut.slots == nullptr))) {
        throw std::invalid_argument("Muse fused residual column terms: an invalid cut");
    }
    const auto allocated =
        ops::detail::allocate_nvfp4_column_terms(workspace, rows, h, ops::detail::kNvfp4ColumnTerms);
    terms = {allocated.codes, allocated.scales, allocated.inverse, allocated.code_plane,
             allocated.scale_plane};
    const int columns = ops::detail::nvfp4_a4_padded_tokens(rows, ops::detail::kNvfp4ColumnTermsTiled);
    const auto kernel =
        cut.active() ? post_residual_next_column_terms<true> : post_residual_next_column_terms<false>;
    CUDA_CHECK(pdl::launch_consumer(
        {dim3(static_cast<unsigned>(columns)), dim3(threads), 0, stream}, kernel,
        static_cast<const BF*>(branch.data), static_cast<const BF*>(post_gain.data),
        static_cast<BF*>(residual.data), static_cast<const BF*>(next_gain.data), allocated.codes,
        allocated.scales, allocated.inverse, allocated.code_plane, allocated.scale_plane,
        static_cast<int>(rows), kPostEps, kNextEps, cut));
    return {Route::Fused, static_cast<std::uint32_t>(rows), 1};
}

void launch_qkvg_column_terms(const Weight& qkvg, const PreencodedColumnTerms& terms, Tensor& out,
                              cudaStream_t stream) {
    const ops::detail::Nvfp4ColumnTerms encoded{static_cast<std::uint8_t*>(terms.codes),
                                                static_cast<std::uint8_t*>(terms.scales),
                                                terms.inverse, terms.code_plane, terms.scale_plane};
    ops::detail::launch_nvfp4_column_terms_tma(qkvg, encoded, out, stream);
}

} // namespace infernix::models::muse_glimmer::residual_rms
