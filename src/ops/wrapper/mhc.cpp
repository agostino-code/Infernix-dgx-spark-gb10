// infernix::ops - mHC (multi-head hyper-connection) wrappers: public API validation and launcher
// dispatch (DeepSeek-V4.1; DeepInfer v4_modules/mhc_ops.py, TileKernels mhc/).
#include "infernix/ops/mhc.h"

#include "ops/launcher/mhc.h"

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace infernix::ops {
namespace {

constexpr std::int32_t kStreams = 4;
constexpr std::int32_t kCoefficients = 2 * kStreams + kStreams * kStreams;  // 24

void require_tensor(const Tensor& t, DType dtype, std::int32_t d0, std::int32_t d1,
                    const char* name) {
    if (t.data == nullptr || t.dtype != dtype || t.ne[0] != d0 || t.ne[1] != d1 ||
        t.ne[2] != 1 || t.ne[3] != 1 || !t.is_contiguous()) {
        throw std::invalid_argument(std::string("mhc: ") + name +
                                    " has an invalid shape/dtype or is not contiguous");
    }
}

void require_streams(std::uint32_t streams) {
    if (streams != static_cast<std::uint32_t>(kStreams)) {
        throw std::invalid_argument("mhc: streams must be 4 (the DeepSeek-V4.1 mHC geometry)");
    }
}

std::int32_t require_width(const Tensor& residual) {
    if (residual.ne[0] % static_cast<std::int32_t>(kStreams) != 0) {
        throw std::invalid_argument("mhc: residual width must be a multiple of the streams");
    }
    return residual.ne[0] / static_cast<std::int32_t>(kStreams);
}

}  // namespace

void mhc_mixes(const Tensor& residual, const Tensor& fn, const Tensor& scale, const Tensor& base,
               Tensor& pre, Tensor& post, Tensor& comb, std::uint32_t streams, float norm_eps,
               float pre_eps, float post_mult, std::uint32_t sinkhorn_iters, float sinkhorn_eps,
               WorkspaceArena& workspace) {
    require_streams(streams);
    if (residual.data == nullptr || residual.dtype != DType::BF16 || residual.ne[2] != 1 ||
        residual.ne[3] != 1 || !residual.is_contiguous() || residual.ne[1] <= 0) {
        throw std::invalid_argument("mhc: residual must be contiguous BF16 [S*H, T]");
    }
    const std::int32_t width = residual.ne[0];
    const std::int32_t hidden = require_width(residual);
    const std::int32_t columns = residual.ne[1];
    require_tensor(fn, DType::FP32, width, kCoefficients, "fn");
    require_tensor(scale, DType::FP32, 3, 1, "scale");
    require_tensor(base, DType::FP32, kCoefficients, 1, "base");
    require_tensor(pre, DType::FP32, kStreams, columns, "pre");
    require_tensor(post, DType::FP32, kStreams, columns, "post");
    require_tensor(comb, DType::FP32, kStreams * kStreams, columns, "comb");
    if (!(norm_eps > 0.0f) || !std::isfinite(norm_eps)) {
        throw std::invalid_argument("mhc: norm_eps must be positive and finite");
    }
    if (!(sinkhorn_eps > 0.0f) || !std::isfinite(sinkhorn_eps)) {
        throw std::invalid_argument("mhc: sinkhorn_eps must be positive and finite");
    }
    if (!std::isfinite(pre_eps) || !std::isfinite(post_mult)) {
        throw std::invalid_argument("mhc: pre_eps and post_mult must be finite");
    }
    if (sinkhorn_iters == 0) {
        throw std::invalid_argument("mhc: sinkhorn_iters must be positive");
    }
    constexpr std::int32_t split = 16;
    auto scope = workspace.scope();
    Tensor partial = workspace.alloc(DType::FP32, {split, columns, kCoefficients + 1});
    detail::mhc_mixes_launch(residual, fn, scale, base, pre, post, comb, partial, streams, norm_eps,
                             pre_eps, post_mult, sinkhorn_iters, sinkhorn_eps, 0, nullptr);
}

void mhc_pre_apply(const Tensor& residual, const Tensor& pre, Tensor& out, std::uint32_t streams) {
    require_streams(streams);
    if (residual.data == nullptr || residual.dtype != DType::BF16 || residual.ne[2] != 1 ||
        residual.ne[3] != 1 || !residual.is_contiguous() || residual.ne[1] <= 0) {
        throw std::invalid_argument("mhc_pre_apply: residual must be contiguous BF16 [S*H, T]");
    }
    const std::int32_t hidden = require_width(residual);
    const std::int32_t columns = residual.ne[1];
    require_tensor(pre, DType::FP32, kStreams, columns, "pre");
    require_tensor(out, DType::BF16, hidden, columns, "out");
    detail::mhc_pre_apply_launch(residual, pre, out, streams, 0, nullptr);
}

void mhc_post(const Tensor& f, const Tensor& residual, const Tensor& post, const Tensor& comb,
              Tensor& out, std::uint32_t streams) {
    require_streams(streams);
    if (residual.data == nullptr || residual.dtype != DType::BF16 || residual.ne[2] != 1 ||
        residual.ne[3] != 1 || !residual.is_contiguous() || residual.ne[1] <= 0) {
        throw std::invalid_argument("mhc_post: residual must be contiguous BF16 [S*H, T]");
    }
    const std::int32_t width = residual.ne[0];
    const std::int32_t hidden = require_width(residual);
    const std::int32_t columns = residual.ne[1];
    require_tensor(f, DType::BF16, hidden, columns, "f");
    require_tensor(post, DType::FP32, kStreams, columns, "post");
    require_tensor(comb, DType::FP32, kStreams * kStreams, columns, "comb");
    require_tensor(out, DType::BF16, width, columns, "out");
    if (out.data == f.data || out.data == residual.data || out.data == post.data ||
        out.data == comb.data) {
        throw std::invalid_argument("mhc_post: out must not alias f, residual, post or comb");
    }
    detail::mhc_post_launch(f, residual, post, comb, out, streams, 0, nullptr);
}

}  // namespace infernix::ops
