// infernix::ops - DeepSeek-V4.1 Engram table-row decode wrapper: validation and launcher
// dispatch (ds41_ref.py Engram.rows).
#include "infernix/ops/engram_lookup.h"

#include "ops/launcher/engram_lookup.h"

#include <cstdint>
#include <stdexcept>

namespace infernix::ops {

void engram_lookup(const Tensor& ids, const Tensor& codes, const Tensor& scales, Tensor& out) {
    if (ids.data == nullptr || ids.dtype != DType::I64 || ids.ne[0] <= 0 || ids.ne[1] <= 0 ||
        ids.ne[2] != 1 || ids.ne[3] != 1 || !ids.is_contiguous()) {
        throw std::invalid_argument("engram_lookup: ids must be contiguous I64 [rows, T]");
    }
    const std::int32_t rows = ids.ne[0];
    const std::int32_t columns = ids.ne[1];
    const std::int64_t total_rows = codes.ne[1];
    if (codes.data == nullptr || codes.dtype != DType::U8 || codes.ne[0] != 256 ||
        total_rows <= 0 || codes.ne[2] != 1 || codes.ne[3] != 1 || !codes.is_contiguous()) {
        throw std::invalid_argument("engram_lookup: codes must be contiguous U8 [total_rows, 256] "
                                    "(stored as [256, total_rows])");
    }
    if (scales.data == nullptr || scales.dtype != DType::U8 || scales.ne[0] != 8 ||
        scales.ne[1] != total_rows || scales.ne[2] != 1 || scales.ne[3] != 1 ||
        !scales.is_contiguous()) {
        throw std::invalid_argument("engram_lookup: scales must be contiguous U8 [8, total_rows]");
    }
    if (out.data == nullptr || out.dtype != DType::BF16 || out.ne[0] != 256 || out.ne[1] != rows ||
        out.ne[2] != columns || out.ne[3] != 1 || !out.is_contiguous()) {
        throw std::invalid_argument("engram_lookup: out must be contiguous BF16 [256, rows, T]");
    }
    detail::engram_lookup_launch(ids, codes, scales, out, 0, nullptr);
}

}  // namespace infernix::ops
