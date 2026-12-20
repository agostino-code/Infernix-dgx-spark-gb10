// infernix::ops - NemoChonk wide-residual wrapper: validation and launcher dispatch.
#include "infernix/ops/wide_residual.h"

#include "ops/launcher/wide_residual.h"

#include <cmath>
#include <stdexcept>

namespace infernix::ops {

void wide_residual_read(const Tensor& streams, const Tensor& read_logit, const Tensor& weight,
                        float eps, std::int32_t streams_count, Tensor& out, cudaStream_t stream) {
    if (streams_count < 1 || streams_count > 8) {
        throw std::invalid_argument("wide_residual_read: streams_count must be in [1, 8]");
    }
    const Tensor* const bf16[4] = {&streams, &read_logit, &weight, &out};
    for (const Tensor* t : bf16) {
        if (t->data == nullptr || t->dtype != DType::BF16 || !t->is_contiguous()) {
            throw std::invalid_argument("wide_residual_read: all operands must be contiguous BF16");
        }
    }
    if (streams.ne[1] != streams_count || streams.ne[2] <= 0 || streams.ne[0] <= 0 ||
        out.ne[0] != streams.ne[0] || out.ne[1] != streams.ne[2] || out.ne[2] != 1 ||
        weight.ne[0] != streams.ne[0] || weight.ne[1] != 1 || read_logit.ne[0] != streams_count ||
        read_logit.ne[1] != 1) {
        throw std::invalid_argument("wide_residual_read: expected streams [H,S,T], read_logit [S], weight [H], out [H,T]");
    }
    if (!(eps > 0.0F) || !std::isfinite(eps)) {
        throw std::invalid_argument("wide_residual_read: eps must be positive and finite");
    }
    detail::wide_residual_read_launch(streams, read_logit, weight, eps, streams_count, out, stream);
}

void wide_residual_write(const Tensor& streams, const Tensor& update, const Tensor& write_logit,
                         const Tensor& retention_logit, float max_forget,
                         std::int32_t streams_count, Tensor& out, cudaStream_t stream) {
    if (streams_count < 1 || streams_count > 8) {
        throw std::invalid_argument("wide_residual_write: streams_count must be in [1, 8]");
    }
    const Tensor* const bf16[5] = {&streams, &update, &write_logit, &retention_logit, &out};
    for (const Tensor* t : bf16) {
        if (t->data == nullptr || t->dtype != DType::BF16 || !t->is_contiguous()) {
            throw std::invalid_argument("wide_residual_write: all operands must be contiguous BF16");
        }
    }
    if (streams.ne[1] != streams_count || streams.ne[2] <= 0 || streams.ne[0] <= 0 ||
        out.ne[0] != streams.ne[0] || out.ne[1] != streams_count || out.ne[2] != streams.ne[2] ||
        update.ne[0] != streams.ne[0] || update.ne[1] != streams.ne[2] || update.ne[2] != 1 ||
        write_logit.ne[0] != streams_count || write_logit.ne[1] != 1 ||
        retention_logit.ne[0] != streams_count || retention_logit.ne[1] != 1) {
        throw std::invalid_argument("wide_residual_write: expected streams/out [H,S,T], update [H,T], logits [S]");
    }
    if (!(max_forget > 0.0F) || !std::isfinite(max_forget)) {
        throw std::invalid_argument("wide_residual_write: max_forget must be positive and finite");
    }
    detail::wide_residual_write_launch(streams, update, write_logit, retention_logit, max_forget,
                                       streams_count, out, stream);
}

void wide_residual_write_read(const Tensor& streams, const Tensor& update,
                              const Tensor& write_logit, const Tensor& retention_logit,
                              float max_forget, const Tensor& read_logit, const Tensor& weight,
                              float eps, std::int32_t streams_count, Tensor& streams_out,
                              Tensor& read_out, cudaStream_t stream) {
    if (streams_count < 1 || streams_count > 8) {
        throw std::invalid_argument("wide_residual_write_read: streams_count must be in [1, 8]");
    }
    if (!(max_forget > 0.0F) || !std::isfinite(max_forget) || !(eps > 0.0F) || !std::isfinite(eps)) {
        throw std::invalid_argument("wide_residual_write_read: max_forget and eps must be positive and finite");
    }
    detail::wide_residual_write_read_launch(streams, update, write_logit, retention_logit,
                                            max_forget, read_logit, weight, eps, streams_count,
                                            streams_out, read_out, stream);
}

} // namespace infernix::ops
