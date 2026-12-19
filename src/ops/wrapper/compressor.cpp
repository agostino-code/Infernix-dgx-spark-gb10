// infernix::ops - DeepSeek-V4.1 compressed-KV compressor wrapper: validation and launcher
// dispatch (ds41_ref.py Layer.compressor).
#include "infernix/ops/compressor.h"

#include "ops/launcher/compressor.h"

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace infernix::ops {
namespace {

constexpr std::int32_t kFeatures = 512;

void require_2d(const Tensor& t, DType dtype, std::int32_t d0, std::int32_t d1, const char* name) {
    if (t.data == nullptr || t.dtype != dtype || t.ne[0] != d0 || t.ne[1] != d1 || t.ne[2] != 1 ||
        t.ne[3] != 1 || !t.is_contiguous()) {
        throw std::invalid_argument(std::string("compressor: ") + name +
                                    " has an invalid shape/dtype or is not contiguous");
    }
}

}  // namespace

void compressor(const Tensor& x, const Tensor& wkv, const Tensor* wgate, const Tensor& norm,
                Tensor& out, std::int32_t ratio, float eps, WorkspaceArena& workspace) {
    if (ratio != 1 && ratio != 2) {
        throw std::invalid_argument("compressor: ratio must be 1 or 2 (design §4 compress ratios)");
    }
    if (!(eps > 0.0f) || !std::isfinite(eps)) {
        throw std::invalid_argument("compressor: eps must be positive and finite");
    }
    if (x.data == nullptr || x.dtype != DType::BF16 || x.ne[2] != 1 || x.ne[3] != 1 ||
        !x.is_contiguous() || x.ne[0] <= 0 || x.ne[1] <= 0) {
        throw std::invalid_argument("compressor: x must be contiguous BF16 [K, s]");
    }
    if (x.ne[1] % ratio != 0) {
        throw std::invalid_argument("compressor: s must be a multiple of ratio");
    }
    const std::int32_t k = x.ne[0];
    require_2d(wkv, DType::BF16, k, kFeatures, "wkv");
    if (ratio == 2) {
        if (wgate == nullptr) {
            throw std::invalid_argument("compressor: ratio 2 requires the gate projection");
        }
        require_2d(*wgate, DType::BF16, k, kFeatures, "wgate");
    } else if (wgate != nullptr) {
        require_2d(*wgate, DType::BF16, k, kFeatures, "wgate");
    }
    if (norm.data == nullptr || norm.dtype != DType::BF16 || norm.ne[0] != kFeatures ||
        norm.ne[1] != 1 || norm.ne[2] != 1 || norm.ne[3] != 1 || !norm.is_contiguous()) {
        throw std::invalid_argument("compressor: norm must be contiguous BF16 [512]");
    }
    require_2d(out, DType::BF16, kFeatures, x.ne[1] / ratio, "out");
    auto scope = workspace.scope();
    Tensor scratch = workspace.alloc(DType::FP32, {out.ne[1], 512, 2 * ratio});
    detail::compressor_launch(x, wkv, wgate, norm, scratch, out, ratio, eps, 0, nullptr);
}

}  // namespace infernix::ops
