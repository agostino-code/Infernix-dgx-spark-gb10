#pragma once

#include "core/tensor.h"
#include "core/weight.h"

#include <cstdint>

namespace infernix::ops {

/**
 * DeepSeek-V4.1 routed-expert VQ decode: one matrix of one expert from a YoungAi DQVL v3 blob
 * (design §4; tools/artifact/codecs/vq_ds41.py, ds41_vq_format.py).
 *
 * The blob layout: header (magic DQVL, ver 3, layer, nexp; u64 slot[nexp][3] payload offsets:
 * w = 0 gate, 1 up, 2 down), the per-layer E4M3 codebook [K][8] at cb_off, then the payloads
 * (magic DQV3, dim 8, nc K, rows, cols, flags; f16 gain[rows]; the rows x nidx 12-bit LSB-first
 * index stream; for the K = 8192 layers a rows x ceil(nidx/8) 13th-bit plane; 8 trailing zero
 * bytes). The decode is
 *
 *   W[r, 8k + d] = bf16( e4m3(codebook[idx[r, k]][d]) * f32(gain[r]) )      // f32 multiply
 *
 * (the VQ student's `(cb[idx] * gains).to(BF)`), with nidx = cols / 8. `out` is the matrix in the
 * engine's [cols, rows] layout (out[c + cols * r]); `blob` is the layer's DQVL v3 blob as a Weight
 * (qtype VQ_DS41, layout VqBlob: qdata = the record's bytes, payload_bytes its aligned length);
 * expert in [0, experts), matrix in {0, 1, 2}. The caller passes the geometry (experts, rows,
 * cols); the Op reads the slot, codebook and payload headers from the blob. The transform is
 * exact: e4m3 (4-bit significand) times f16 gain (11-bit significand) is exact in float32 and
 * rounds once to BF16, so the test is bit-exact against an exact decoder.
 */
void vq_ds41_dequant(const Weight& blob, Tensor& out, std::int32_t expert, std::int32_t matrix,
                     std::int32_t experts, std::int32_t rows, std::int32_t cols);

}  // namespace infernix::ops
