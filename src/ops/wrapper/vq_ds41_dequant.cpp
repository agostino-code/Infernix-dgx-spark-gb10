// infernix::ops - DeepSeek-V4.1 DQVL v3 expert-matrix decode wrapper: validation and launcher
// dispatch (tools/artifact/codecs/vq_ds41.py, ds41_vq_format.py).
#include "infernix/ops/vq_ds41_dequant.h"

#include "ops/launcher/vq_ds41_dequant.h"

#include <cstdint>
#include <stdexcept>

namespace infernix::ops {

void vq_ds41_dequant(const Weight& blob, Tensor& out, std::int32_t expert, std::int32_t matrix,
                     std::int32_t experts, std::int32_t rows, std::int32_t cols) {
    if (experts <= 0 || rows <= 0 || cols <= 0 || cols % 8 != 0) {
        throw std::invalid_argument("vq_ds41_dequant: experts/rows/cols out of range (cols % 8)");
    }
    if (expert < 0 || expert >= experts) {
        throw std::invalid_argument("vq_ds41_dequant: expert out of range");
    }
    if (matrix < 0 || matrix > 2) {
        throw std::invalid_argument("vq_ds41_dequant: matrix must be 0 (gate), 1 (up) or 2 (down)");
    }
    if (blob.qtype != QType::VQ_DS41 || blob.layout != QuantLayout::VqBlob || blob.qdata == nullptr ||
        blob.payload_bytes == 0) {
        throw std::invalid_argument("vq_ds41_dequant: blob must be a VQ_DS41/VqBlob weight record");
    }
    if (out.data == nullptr || out.dtype != DType::BF16 || out.ne[0] != cols ||
        out.ne[1] != rows || out.ne[2] != 1 || out.ne[3] != 1 || !out.is_contiguous()) {
        throw std::invalid_argument("vq_ds41_dequant: out must be contiguous BF16 [cols, rows]");
    }
    detail::vq_ds41_dequant_launch(blob, out, expert, matrix, experts, rows, cols, 0, nullptr);
}

}  // namespace infernix::ops
