// infernix::ops - hc_mean wrapper: validates parameters and dispatches to the launcher.
// Host-compiled; never includes the kernel header.
#include "infernix/ops/hc_mean.h"

#include "ops/launcher/hc_mean.h"

#include <cstdint>
#include <limits>
#include <stdexcept>

namespace infernix::ops {
namespace {

std::int64_t numel_allow_zero(const Tensor& t) {
    std::int64_t total = 1;
    for (int d = 0; d < 4; ++d) {
        if (t.ne[d] < 0) {
            throw std::invalid_argument("hc_mean: dimensions must be nonnegative");
        }
        if (t.ne[d] == 0) { return 0; }
        if (total > std::numeric_limits<std::int64_t>::max() / t.ne[d]) {
            throw std::overflow_error("hc_mean: tensor size overflows int64");
        }
        total *= t.ne[d];
    }
    return total;
}

}  // namespace

void hc_mean(const Tensor& residual, Tensor& out, std::uint32_t streams) {
    if (streams != 4) {
        throw std::invalid_argument("hc_mean: streams must be 4");
    }
    if (residual.dtype != DType::BF16 || out.dtype != DType::FP32) {
        throw std::invalid_argument("hc_mean: residual must be BF16 and out FP32");
    }
    if (residual.ne[0] <= 0 || residual.ne[1] <= 0 || residual.ne[2] != 1 || residual.ne[3] != 1 ||
        out.ne[2] != 1 || out.ne[3] != 1) {
        throw std::invalid_argument("hc_mean: residual [4*hidden, T] and out [hidden, T] are required");
    }
    if (residual.ne[0] % 4 != 0) {
        throw std::invalid_argument("hc_mean: residual rows must be a multiple of the streams");
    }
    const std::int32_t hidden = residual.ne[0] / 4;
    if (out.ne[0] != hidden || out.ne[1] != residual.ne[1]) {
        throw std::invalid_argument("hc_mean: out must be [hidden, T] of the residual");
    }
    if (numel_allow_zero(out) == 0) { return; }
    if (!residual.is_contiguous() || !out.is_contiguous()) {
        throw std::invalid_argument("hc_mean: residual/out must be contiguous");
    }
    if (residual.data == nullptr || out.data == nullptr) {
        throw std::invalid_argument("hc_mean: residual/out data must be non-null");
    }
    detail::hc_mean_launch(residual, out, hidden, residual.ne[1], 0, nullptr);
}

}  // namespace infernix::ops
