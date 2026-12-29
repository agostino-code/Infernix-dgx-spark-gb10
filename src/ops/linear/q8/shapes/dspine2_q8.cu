// Qwen4-35B-A3B DSpine2 drafter Q8 shapes (GB10 sm_121a cold-L2 route sweep).
#include "ops/linear/q8/q8_launch.h"
#include "ops/linear/q8/q8_shapes.h"

namespace infernix::ops::detail {

Q8Launch select_q8_n8192_k2048(std::int32_t tokens) {
    if (tokens <= 16) return launch_q8_a16_sliced_r16_t16_w16_s1_m2;
    if (tokens <= 32) return launch_q8_a16_sliced_r16_t32_w8_s1_m2;
    if (tokens <= 48) return launch_q8_a16_sliced_r32_t48_w4_s1;
    if (tokens <= 64) return launch_q8_a16_mma_r32_t64;
    if (tokens <= 96) return launch_q8_a16_mma_r32_t96;
    return launch_q8_a16_mma_r32_t128;
}

Q8Launch select_q8_n2048_k8192(std::int32_t tokens) {
    if (tokens <= 8) return launch_q8_a16_sliced_r16_t8_w16_s1;
    if (tokens <= 16) return launch_q8_a16_sliced_r16_t16_w16_s1_m2;
    if (tokens <= 32) return launch_q8_a16_sliced_r16_t32_w4_s1;
    if (tokens <= 48) return launch_q8_a16_mma_r16_t32_k128_a1;
    if (tokens <= 64) return launch_q8_a16_mma_r32_t64;
    if (tokens <= 96) return launch_q8_a16_mma_r32_t96;
    return launch_q8_a16_mma_r32_t128;
}

Q8Launch select_q8_n256_k2048(std::int32_t tokens) {
    if (tokens <= 16) return launch_q8_a16_sliced_r16_t16_w16_s1_m2;
    if (tokens <= 64) return launch_q8_a16_sliced_r16_t16_w8_s2;
    if (tokens <= 96) return launch_q8_a16_mma_r32_t96;
    return launch_q8_a16_mma_r32_t128;
}

Q8Launch select_q8_n512_k2048(std::int32_t tokens) {
    if (tokens <= 16) return launch_q8_a16_sliced_r16_t16_w16_s1_m2;
    if (tokens <= 42) return launch_q8_a16_sliced_r16_t16_w8_s2_m1;
    if (tokens <= 64) return launch_q8_a16_sliced_r16_t16_w4_s2;
    if (tokens <= 96) return launch_q8_a16_mma_r32_t96;
    return launch_q8_a16_mma_r32_t128;
}

Q8Launch select_q8_n768_k2048(std::int32_t tokens) {
    if (tokens <= 32) return launch_q8_a16_sliced_r16_t16_w8_s2;
    if (tokens <= 64) return launch_q8_a16_sliced_r16_t16_w4_s2;
    if (tokens <= 96) return launch_q8_a16_mma_r32_t96;
    return launch_q8_a16_mma_r32_t128;
}

Q8Launch select_q8_n384_k2560(std::int32_t tokens) {
    if (tokens <= 16) return launch_q8_a16_sliced_r16_t16_w8_s2_m1;
    if (tokens <= 64) return launch_q8_a16_sliced_r16_t16_w8_s2;
    if (tokens <= 96) return launch_q8_a16_mma_r32_t96;
    return launch_q8_a16_mma_r32_t128;
}

Q8Launch select_q8_n512_k10240(std::int32_t tokens) {
    if (tokens == 1) return launch_q8_a16_simt_r8_t4;
    if (tokens <= 16) return launch_q8_a16_sliced_r16_t16_w8_s2_m1;
    if (tokens <= 64) return launch_q8_a16_sliced_r16_t16_w8_s2;
    if (tokens <= 96) return launch_q8_a16_mma_r32_t96;
    return launch_q8_a16_mma_r32_t128;
}

Q8Launch select_q8_n2048_k1024(std::int32_t tokens) {
    if (tokens <= 16) return launch_q8_a16_sliced_r16_t16_w8_s2_m1;
    if (tokens <= 32) return launch_q8_a16_sliced_r16_t32_w4_s1;
    if (tokens <= 64) return launch_q8_a16_mma_r32_t32_k128_a1;
    if (tokens <= 96) return launch_q8_a16_mma_r32_t96;
    return launch_q8_a16_mma_r32_t128;
}

Q8Launch select_q8_n2048_k512(std::int32_t tokens) {
    if (tokens <= 16) return launch_q8_a16_sliced_r16_t16_w4_s2;
    if (tokens <= 32) return launch_q8_a16_sliced_r16_t32_w4_s1;
    if (tokens <= 64) return launch_q8_a16_mma_r16_t32_k128_a1;
    if (tokens <= 96) return launch_q8_a16_mma_r32_t96;
    return launch_q8_a16_mma_r32_t128;
}

Q8Launch select_q8_n2048_k384(std::int32_t tokens) {
    if (tokens <= 16) return launch_q8_a16_sliced_r16_t16_w4_s1;
    if (tokens <= 32) return launch_q8_a16_sliced_r16_t32_w8_s1_m2;
    if (tokens <= 64) return launch_q8_a16_mma_r32_t32_k128_a1;
    if (tokens <= 96) return launch_q8_a16_mma_r32_t96;
    return launch_q8_a16_mma_r32_t128;
}

Q8Launch select_q8_n2048_k256(std::int32_t tokens) {
    if (tokens <= 16) return launch_q8_a16_sliced_r16_t16_w4_s1;
    if (tokens <= 32) return launch_q8_a16_sliced_r16_t32_w4_s1;
    if (tokens <= 64) return launch_q8_a16_mma_r32_t64_k128_a1;
    if (tokens <= 96) return launch_q8_a16_mma_r32_t96;
    return launch_q8_a16_mma_r32_t128;
}

Q8Launch select_q8_n2048_k128(std::int32_t tokens) {
    if (tokens <= 7) return launch_q8_a16_sliced_r16_t16_w4_s1;
    if (tokens <= 64) return launch_q8_a16_mma_r32_t32_k128_a1;
    if (tokens <= 96) return launch_q8_a16_mma_r32_t96;
    return launch_q8_a16_mma_r32_t128;
}

} // namespace infernix::ops::detail
