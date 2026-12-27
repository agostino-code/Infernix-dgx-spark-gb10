#pragma once

// The column-invariant NVFP4 A16 projection on the slice ring (nvfp4_a16_slice_ring_mma.cuh) from 17 columns: the bits of the
// sliced-K tiles of KSlices warps, which serve the narrower calls. The sliced tiles hold one or two K groups of 16 weight rows
// in flight and wait for them; the ring streams four stages ahead of its products.
#include "ops/linear/nvfp4/nvfp4_a16_slice_ring_mma.cuh"
#include "ops/linear/nvfp4/nvfp4_launch.h"

namespace infernix::ops::detail {

inline constexpr int kNvfp4RingMinTokens = 17;

template <class Geometry, int KSlices, int BlockRows, int BlockTokens, int WarpsRows, int WarpsTokens, int Stages = 4, int PerSm = 2, int ProducerWarps = 1>
void nvfp4_linear_a16_ring(const Tensor& x, const Weight& w, Tensor& y, cudaStream_t stream) {
    using Schedule = Nvfp4A16SliceRingSchedule<KSlices, BlockRows, BlockTokens, WarpsRows, WarpsTokens, Stages, PerSm, ProducerWarps>;
    launch_nvfp4_a16_slice_ring_mma<Nvfp4ScheduleInstance<Schedule, Geometry::kInputRows>>(
        nvfp4_a16_operands(x, w), LinearBf16Output{static_cast<__nv_bfloat16*>(y.data), w.n}, LinearIdentityEpilogue{}, stream);
}

// Column-invariant ring tiles: 64x64 (2 CTAs/SM) at T<=128 keeps 37.5% occupancy for 4-8 lane
// tree verification; 64x128 with Grouped CTA rasterization cuts large-T (T>128) latency by 17-44%.
template <class Geometry, int KSlices>
void nvfp4_linear_invariant_ring(const Tensor& x, const Weight& w, Tensor& y, cudaStream_t stream) {
    if (x.ne[1] <= 32) { return nvfp4_linear_a16_ring<Geometry, KSlices, 32, 32, 2, 2, 4, 2, 1>(x, w, y, stream); }
    if (x.ne[1] <= 64) { return nvfp4_linear_a16_ring<Geometry, KSlices, 32, 64, 2, 4, 4, 2, 1>(x, w, y, stream); }
    if (x.ne[1] <= 128) { return nvfp4_linear_a16_ring<Geometry, KSlices, 64, 64, 4, 2, 4, 2, 1>(x, w, y, stream); }
    nvfp4_linear_a16_ring<Geometry, KSlices, 64, 128, 4, 2, 3, 1, 2>(x, w, y, stream);
}

} // namespace infernix::ops::detail
