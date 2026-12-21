#pragma once

#include "core/tensor.h"

#include <cstdint>

namespace infernix::ops {

/**
 * DeepSeek-V4.1 Engram table-row decode (design §4; ds41_ref.py `Engram.rows`). The sidecar's
 * tables store, per global row id, 256 E4M3FN codes and 8 E8M0 scales (one per 32 values). For
 * every selected row r of token column t (gid = ids[r, t]) and value i in [0, 256):
 *
 *     out[i, r, t] = bf16( e4m3(codes[gid, i]) * 2^(scales[gid, i / 32] - 127) )
 *
 * ids is I64 [rows, T] (global row ids); codes is U8 [total_rows, 256]; scales is U8
 * [total_rows, 8]; out is BF16 [256, rows, T] (i + 256*(r + rows*t)), i.e. the flattened
 * [rows * 256, T] row the Engram wkv projection consumes. The E4M3 code 0x7F and the E8M0 byte
 * 0xFF decode to NaN, as in the reference. The transform is exact (E4M3 has a 4-bit significand
 * times a power of two, representable in BF16), so the test is bit-exact.
 */
void engram_lookup(const Tensor& ids, const Tensor& codes, const Tensor& scales, Tensor& out);

}  // namespace infernix::ops
