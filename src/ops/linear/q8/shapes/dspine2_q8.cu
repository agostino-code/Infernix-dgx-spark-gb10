// Qwen4-35B-A3B DSpine2 bridge Q8 shapes: core head [8192, 2048] and core embedding [2048, 8192].
#include "ops/linear/q8/q8_launch.h"
#include "ops/linear/q8/q8_shapes.h"

namespace infernix::ops::detail {

Q8Launch select_q8_n8192_k2048(std::int32_t tokens) {
    if (tokens <= 8) return launch_q8_a16_sliced_r16_t8_w8_s2_m3;
    if (tokens <= 16) return launch_q8_a16_sliced_r16_t16_w8_s2;
    if (tokens <= 64) return launch_q8_a16_mma_r32_t64;
    if (tokens <= 96) return launch_q8_a16_mma_r32_t96;
    return launch_q8_a16_mma_r32_t128;
}

Q8Launch select_q8_n2048_k8192(std::int32_t tokens) {
    if (tokens <= 8) return launch_q8_a16_sliced_r16_t8_w8_s2_m3;
    if (tokens <= 16) return launch_q8_a16_sliced_r16_t16_w8_s2;
    if (tokens <= 64) return launch_q8_a16_mma_r32_t64;
    if (tokens <= 96) return launch_q8_a16_mma_r32_t96;
    return launch_q8_a16_mma_r32_t128;
}

} // namespace infernix::ops::detail
