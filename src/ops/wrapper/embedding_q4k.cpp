// infernix::ops - DeepSeek-V4.1 Q4_K token-embedding wrapper: validation and launcher dispatch.
#include "infernix/ops/embedding_q4k.h"

#include "ops/launcher/embedding_q4k.h"

#include <cstdint>
#include <stdexcept>

namespace infernix::ops {

void embedding_q4k_rows(const Tensor& ids, const Weight& table, Tensor& out) {
    if (ids.data == nullptr || ids.dtype != DType::I32 || ids.ne[0] <= 0 || ids.ne[1] != 1 ||
        ids.ne[2] != 1 || ids.ne[3] != 1 || !ids.is_contiguous()) {
        throw std::invalid_argument("embedding_q4k_rows: ids must be contiguous I32 [T]");
    }
    if (table.qtype != QType::GGML_Q4_K || table.layout != QuantLayout::GgmlRows ||
        table.qdata == nullptr || table.n <= 0 || table.k <= 0 || table.k % 256 != 0) {
        throw std::invalid_argument("embedding_q4k_rows: table must be a ggml_rows_v1 Q4_K table "
                                    "with k a multiple of 256");
    }
    if (out.data == nullptr || out.dtype != DType::BF16 || out.ne[0] != table.k ||
        out.ne[1] != ids.ne[0] || out.ne[2] != 1 || out.ne[3] != 1 || !out.is_contiguous()) {
        throw std::invalid_argument("embedding_q4k_rows: out must be contiguous BF16 [dim, T]");
    }
    detail::embedding_q4k_launch(ids, table, out, 0, nullptr);
}

}  // namespace infernix::ops
