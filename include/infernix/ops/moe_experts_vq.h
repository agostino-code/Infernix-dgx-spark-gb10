#pragma once

#include "core/arena.h"
#include "core/tensor.h"
#include "core/weight.h"

#include <cstdint>

namespace infernix::ops {

/**
 * DeepSeek-V4.1 routed experts with in-kernel DQVL v3 VQ decode (design §4; ds41_ref.py
 * `Layer.moe`). For every token column t, in router-slot order j = 0 .. topk-1 (expert id
 * e = idx[j, t], weight we = wt[j, t]):
 *
 *   xq            = the MX8 act_quant of the block input (the caller's `act_quant` output)
 *   g[r]          = bf16( sum_k xq[k, t] * bf16(e4m3(cb[k]) * gain1[r]) )     // gate
 *   u[r]          = bf16( sum_k xq[k, t] * bf16(e4m3(cb[k]) * gain3[r]) )     // up
 *   g' = min(g, lim);  u' = clamp(u, -lim, lim);  act = silu(g') * u'
 *   aq            = act_quant( bf16(we * act) )  (MX8 blocks of 32 over the 2304 features)
 *   y_j[d]        = bf16( sum_r aq[r] * bf16(e4m3(cb[r]) * gain2[d]) )        // down
 *   out[d, t]     = bf16( sum_j float(y_j[d]) )
 *
 * xq is BF16 [5120, T]; idx I32 [topk, T]; wt FP32 [topk, T]; blob is the layer's DQVL v3 blob as
 * a Weight (qtype VQ_DS41, layout VqBlob: qdata = the record's bytes, payload_bytes = its aligned
 * length — the blob of a layer is several GB, larger than a Tensor dimension); out is BF16
 * [5120, T] and is completely overwritten (it is the routed-experts contribution alone, not added
 * to a residual). The Op reads the slot / codebook / payload headers from the blob and evaluates
 * the formula above in FP32 from the represented BF16 values and the BF16 boundaries shown; its
 * oracle is the same formula in FP64. topk > 0; lim > 0 and finite. The geometry is the
 * registered 5120 x 2304 expert; xq, idx, wt and out are contiguous; blob reads the record.
 * `workspace` supplies the scratch: the weighted activation [T * topk, 2304] BF16 and the
 * per-slot down output [T * topk, 5120] FP32 (the kernels are the reference's warp-per-row
 * "decode is the multiply" layout: the per-blob E4M3 codebook staged in shared memory, the
 * bitstream read in whole 256-index blocks with the 13th-bit plane where the codebook has
 * 8192 entries, the hardware cvt.rn.f16x2.e4m3x2 decode, gate/up fused, then the top-k reduce).
 */
void moe_experts_vq(const Tensor& xq, const Tensor& idx, const Tensor& wt, const Weight& blob,
                    Tensor& out, std::int32_t topk, float swiglu_limit, WorkspaceArena& workspace);

}  // namespace infernix::ops
