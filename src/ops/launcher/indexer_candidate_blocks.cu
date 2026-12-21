// infernix::ops - DeepSeek-V4.1 indexer candidate-block selection launcher (ds41_ref.py
// select_candidate_blocks).
#include "ops/launcher/indexer_candidate_blocks.h"

#include "ops/kernel/indexer_candidate_blocks.cuh"
#include "core/device.h"
#include "core/pdl.cuh"

#include <cstdint>

namespace infernix::ops::detail {

void indexer_candidate_blocks_launch(const Tensor& scores, const Tensor& lens, Tensor& out,
                                     std::int32_t topk_blocks, std::int32_t block_size,
                                     std::int32_t multiprocessor_count, cudaStream_t stream) {
    (void)multiprocessor_count;
    const std::int32_t clen = scores.ne[0];
    const std::int32_t columns = scores.ne[1];
    const std::int32_t nb = (clen + block_size - 1) / block_size;
    const pdl::LaunchConfig cfg{dim3(static_cast<std::uint32_t>(columns)), dim3(128), 0, stream};
    CUDA_CHECK(pdl::launch_consumer(cfg, indexer_candidate_blocks_kernel,
                                    static_cast<const float*>(scores.data),
                                    static_cast<const std::int32_t*>(lens.data),
                                    static_cast<std::uint8_t*>(out.data), clen, columns, nb,
                                    topk_blocks, block_size));
}

}  // namespace infernix::ops::detail
