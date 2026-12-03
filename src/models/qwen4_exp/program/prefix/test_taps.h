#pragma once

// A test seam of Qwen3.8-Flash-Next's prefill planner: an exact boundary tap at a chosen position, so a test can make a
// later request resume there (infernix_qwen4_exp_resume_width_real_test: the reproducible route's bits against a cold
// prefill for resumes off the chunk grid). Without free cache resume the tap moves to the 16-token grid at or before it.

#include <cstdint>
#include <optional>

namespace infernix::models::qwen4_exp::testing {

// Every prefill planned after the call (until it is reset with nullopt) taps at `position` when it lies inside the
// planned suffix. For tests only.
void set_forced_tap(std::optional<std::uint32_t> position) noexcept;
[[nodiscard]] std::optional<std::uint32_t> forced_tap() noexcept;

// The next KV pool growth (grow_kv) reads `bytes` more spare memory than there is, and the device refuses the chunk it
// maps there, as under WDDM at 85 MiB free with nothing running (2026-11-28: an idle Engine refused a request that fit,
// HTTP 503 in the agentic replay); 0: off. take_phantom_kv_spare is the growth's (it reads and clears the request). And
// the growths that went on from the expert frames after a refused chunk since the process started; count_kv_growth_retry
// counts one, kv_growth_retries reads the count.
void set_phantom_kv_spare(std::uint64_t bytes) noexcept;
[[nodiscard]] std::uint64_t take_phantom_kv_spare() noexcept;
void count_kv_growth_retry() noexcept;
[[nodiscard]] std::uint64_t kv_growth_retries() noexcept;

} // namespace infernix::models::qwen4_exp::testing
