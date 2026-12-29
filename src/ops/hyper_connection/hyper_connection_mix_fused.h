#pragma once

// The fused route of hyper_connection_mix (docs/maintainer/qwen3_8-flash-next-design.md §8.3
// K1a/K1b, §19.3.3 Phase 1b) for Q8_G32_FP16 RowSplit and BF16 contiguous weights. Private to the Op.

#include "core/tensor.h"
#include "core/weight.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace infernix::ops::detail {

// Columns the fused route serves in one call, per weight codec. GB10 measurement (2026-10-30,
// infernix_hyper_connection_bench, interleaved against the composed route at every width): the fused
// SIMT mix wins while its per-column dot-product loop amortizes under the MMA linear - for Q8
// weights to 4 columns, for BF16 weights to 4. For Q4_G64_FP16 weights, T = 1..4 uses FP32 SIMT
// and T = 5..16 uses HMMA.16816 + cluster DSMEM. For Q8_G32_FP16 weights, T = 1..4 uses FP32 SIMT,
// T = 5..8 uses full-Rn fused HMMA.16816 + cluster DSMEM, and T = 9..48 uses norm_vec8 +
// hc_down_from_norm_q8_mma (single-pass Q8 down + fused gates, cp.async Rn) + hc_up_collapse.
inline constexpr std::int32_t kHcMixFusedMaxColumnsQ4      = 16;
inline constexpr std::int32_t kHcMixFusedMaxColumnsQ8      = 8;
inline constexpr std::int32_t kHcMixFusedMaxColumnsBf16    = 4;
inline constexpr std::int32_t kHcDownFromNormMaxColumnsQ8  = 48;

// Upper bound of the fused band across the codecs: sizes the fused workspace and dispatch
// bounds; SIMT-only arrays use kSimtMaxColumns internally.
inline constexpr std::int32_t kHcMixFusedMaxColumns = 16;

// Single-pass Q8 down + fused gates (SiLU(z/4), 2*sigmoid(v)) from pre-normalized BF16 Rn [S*H, T]
// for T = 9..48: reads down Q8 weights once across all columns via double-buffered cp.async +
// HMMA.16816 + cluster DSMEM without redundantly computing RMSNorm per row tile.
[[nodiscard]] bool hc_down_from_norm_q8_mma_supported(const Weight& down, std::int32_t hidden,
                                                      std::int32_t streams, std::int32_t rank,
                                                      std::int32_t columns) noexcept;
void hc_down_from_norm_q8_mma(const Tensor& normalized, const Weight& down, std::int32_t streams,
                              std::int32_t rank, Tensor& m, Tensor* inject, cudaStream_t stream);

// Whether the fused route serves this problem: both weights Q8_G32_FP16 RowSplit or both BF16
// contiguous, the registered geometry (4 streams of 2560, rank a multiple of 8 up to 512) and the
// codec's columns above.
[[nodiscard]] bool hc_mix_fused_supported(const Weight& down, const Weight& up, std::int32_t hidden,
                                          std::int32_t streams, std::int32_t rank, std::int32_t columns) noexcept;

// FP32 split-K partials [S][down rows][T] and per-stream inverse RMS [S][T].
[[nodiscard]] std::size_t hc_mix_fused_workspace_bytes(std::int32_t down_rows, std::int32_t streams,
                                                       std::int32_t columns) noexcept;

// The tensor-core route (hyper_connection_mix_mma.cu): bf16_p12 or Q8_G32_FP16 RowSplit matrices at
// rank = hidden / 8 (H = 2048 or 2560), 1..16 columns.
[[nodiscard]] bool hc_mix_mma_supported(const Tensor& norm_weight, const Weight& down, const Weight& up,
                                        std::int32_t hidden, std::int32_t rank,
                                        const Weight* inject_rows = nullptr) noexcept;
void hc_mix_mma(const Tensor& residual, const Tensor& norm_weight, const Weight& down, const Weight& up, float eps,
                Tensor& x, Tensor* inject, void* workspace, cudaStream_t stream, const Weight* inject_rows = nullptr);

// K1a then K1b. `partials` holds hc_mix_fused_workspace_bytes; inject (FP32 [S, T]) may be null.
void hc_mix_fused(const Tensor& residual, const Tensor& norm_weight, const Weight& down, const Weight& up,
                  std::int32_t streams, std::int32_t rank, float eps, Tensor& x, Tensor* inject, void* partials,
                  cudaStream_t stream);

// hyper_connection_inject(y, pending_inject, residual) folded into hc_mix_fused: K1a reads and K1b
// reads and writes back each residual value with the inject applied (hc_injected), so x, inject and
// the residual are those of the inject then the mix, bit for bit. `inject` must not be pending_inject.
void hc_inject_mix_fused(const Tensor& y, const Tensor& pending_inject, Tensor& residual, const Tensor& norm_weight,
                         const Weight& down, const Weight& up, std::int32_t streams, std::int32_t rank, float eps,
                         Tensor& x, Tensor* inject, void* partials, cudaStream_t stream);

} // namespace infernix::ops::detail
