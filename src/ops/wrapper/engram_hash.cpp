// infernix::ops - DeepSeek-V4.1 Engram n-gram hash wrapper: validation and launcher dispatch
// (ds41_ref.py EngramHash.__call__).
#include "infernix/ops/engram_hash.h"

#include "ops/launcher/engram_hash.h"

#include <cstdint>
#include <stdexcept>

namespace infernix::ops {

void engram_hash(const Tensor& ids, const Tensor& token_map, const Tensor& multipliers,
                 const Tensor& primes, const Tensor& offsets, Tensor& out, std::int32_t layer,
                 std::int32_t orders, std::int32_t heads, std::int32_t layers, std::int64_t pad) {
    if (orders < 2 || orders > 16 || heads <= 0 || layers <= 0) {
        throw std::invalid_argument("engram_hash: orders/heads/layers out of range");
    }
    if (layer < 0 || layer >= layers) {
        throw std::invalid_argument("engram_hash: layer out of range");
    }
    if (ids.data == nullptr || ids.dtype != DType::I32 || ids.ne[0] <= 0 || ids.ne[1] != 1 ||
        ids.ne[2] != 1 || ids.ne[3] != 1 || !ids.is_contiguous()) {
        throw std::invalid_argument("engram_hash: ids must be contiguous I32 [T]");
    }
    if (token_map.data == nullptr || token_map.dtype != DType::I32 || token_map.ne[0] <= 0 ||
        token_map.ne[1] != 1 || token_map.ne[2] != 1 || token_map.ne[3] != 1 ||
        !token_map.is_contiguous()) {
        throw std::invalid_argument("engram_hash: token_map must be contiguous I32 [vocab]");
    }
    if (multipliers.data == nullptr || multipliers.dtype != DType::I64 ||
        multipliers.ne[0] != orders || multipliers.ne[1] != layers || multipliers.ne[2] != 1 ||
        multipliers.ne[3] != 1 || !multipliers.is_contiguous()) {
        throw std::invalid_argument("engram_hash: multipliers must be contiguous I64 [orders, layers]");
    }
    if (primes.data == nullptr || primes.dtype != DType::I64 || primes.ne[0] != heads ||
        primes.ne[1] != orders - 1 || primes.ne[2] != layers || primes.ne[3] != 1 ||
        !primes.is_contiguous()) {
        throw std::invalid_argument("engram_hash: primes must be contiguous I64 [heads, orders-1, layers]");
    }
    const std::int32_t nb = heads * (orders - 1);
    if (offsets.data == nullptr || offsets.dtype != DType::I64 || offsets.ne[0] != nb ||
        offsets.ne[1] != layers || offsets.ne[2] != 1 || offsets.ne[3] != 1 ||
        !offsets.is_contiguous()) {
        throw std::invalid_argument("engram_hash: offsets must be contiguous I64 [heads*(orders-1), layers]");
    }
    const std::int32_t columns = ids.ne[0];
    if (out.data == nullptr || out.dtype != DType::I64 || out.ne[0] != nb || out.ne[1] != columns ||
        out.ne[2] != 1 || out.ne[3] != 1 || !out.is_contiguous()) {
        throw std::invalid_argument("engram_hash: out must be contiguous I64 [heads*(orders-1), T]");
    }
    detail::engram_hash_launch(ids, token_map, multipliers, primes, offsets, out, layer, orders,
                               heads, layers, pad, 0, nullptr);
}

}  // namespace infernix::ops
