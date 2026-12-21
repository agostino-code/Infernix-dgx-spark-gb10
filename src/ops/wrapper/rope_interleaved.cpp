// infernix::ops - DeepSeek-V4.1 interleaved RoPE wrapper: validation and launcher dispatch
// (ds41_ref.py freqs_cis + rope_).
#include "infernix/ops/rope_interleaved.h"

#include "ops/launcher/rope_interleaved.h"

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace infernix::ops {

void rope_interleaved(const Tensor& positions, Tensor& x, std::int32_t head_dim,
                      std::int32_t heads, std::int32_t rotary_dim, float theta, float factor,
                      std::int32_t original_max_positions, float beta_fast, float beta_slow,
                      bool inverse) {
    if (rotary_dim <= 0 || rotary_dim > head_dim || rotary_dim % 2 != 0) {
        throw std::invalid_argument("rope_interleaved: rotary_dim must be even and in (0, head_dim]");
    }
    if (!(theta > 0.0f) || !std::isfinite(theta)) {
        throw std::invalid_argument("rope_interleaved: theta must be positive and finite");
    }
    if (!(factor >= 1.0f) || !std::isfinite(factor)) {
        throw std::invalid_argument("rope_interleaved: factor must be finite and >= 1");
    }
    if (original_max_positions < 0) {
        throw std::invalid_argument("rope_interleaved: original_max_positions must be >= 0");
    }
    if (original_max_positions > 0 && !(theta > 1.0f)) {
        throw std::invalid_argument("rope_interleaved: YaRN needs theta > 1");
    }
    if (!(beta_fast > 0.0f) || !(beta_slow > 0.0f) || !std::isfinite(beta_fast) ||
        !std::isfinite(beta_slow)) {
        throw std::invalid_argument("rope_interleaved: beta_fast/beta_slow must be positive and finite");
    }
    if (x.data == nullptr || x.dtype != DType::BF16 || x.ne[0] != head_dim || x.ne[1] != heads ||
        x.ne[2] <= 0 || x.ne[3] != 1 || !x.is_contiguous()) {
        throw std::invalid_argument("rope_interleaved: x must be contiguous BF16 [head_dim, heads, T]");
    }
    if (positions.data == nullptr || positions.dtype != DType::I32 ||
        positions.ne[0] != x.ne[2] || positions.ne[1] != 1 || positions.ne[2] != 1 ||
        positions.ne[3] != 1 || !positions.is_contiguous()) {
        throw std::invalid_argument("rope_interleaved: positions must be contiguous I32 [T]");
    }
    detail::rope_interleaved_launch(positions, x, head_dim, heads, rotary_dim, theta, factor,
                                    original_max_positions, beta_fast, beta_slow, inverse, 0, nullptr);
}

}  // namespace infernix::ops
