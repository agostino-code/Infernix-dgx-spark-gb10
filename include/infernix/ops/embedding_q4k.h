#pragma once

#include "core/tensor.h"
#include "core/weight.h"

#include <cstdint>

namespace infernix::ops {

/**
 * DeepSeek-V4.1 token embedding from a GGUF Q4_K table stored verbatim in `ggml_rows_v1` (the
 * converter's token_embd import; docs/maintainer/tensor-formats.md): `table` is qtype GGML_Q4_K,
 * layout GgmlRows, n = vocab, k = dim (a multiple of the 256-value Q4_K block), qdata = the
 * row-major stored blocks (row_bytes = (k / 256) * 144).
 *
 *   out[d, t] = bf16( d_f16 * sub * code - dmin_f16 * min_sub )      // the ggml Q4_K decode
 *
 * at value d of row ids[t] (`ops/ggml/ggml_exact.h`'s chunk<GGML_Q4_K>: get_scale_min_k4, the
 * nibble codes). ids is I32 [T]; out is BF16 [dim, T]. The decode is the ggml block arithmetic in
 * FP32 from the stored f16 scale words and the integer sub-scales/codes with one round to BF16;
 * the oracle is the same decode in FP64. The table is contiguous Q4_K rows, so a row is a whole
 * number of 144-byte blocks; k > 0 and k % 256 == 0; ids values are in [0, n).
 */
void embedding_q4k_rows(const Tensor& ids, const Weight& table, Tensor& out);

}  // namespace infernix::ops
