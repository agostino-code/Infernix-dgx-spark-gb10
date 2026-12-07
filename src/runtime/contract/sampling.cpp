#include "runtime/contract/sampling.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace infernix::runtime {
namespace {

void validate(const ResolvedSamplingParameters& sampling, bool full_vocabulary) {
    if (!std::isfinite(sampling.temperature) || !std::isfinite(sampling.top_p) ||
        !std::isfinite(sampling.min_p) || !std::isfinite(sampling.presence_penalty) ||
        !std::isfinite(sampling.frequency_penalty)) {
        throw std::invalid_argument("sampling parameters must be finite");
    }
    if (sampling.temperature < 0.0F || sampling.temperature > 2.0F) {
        throw std::invalid_argument("temperature must be in [0,2]");
    }
    if (sampling.top_k < (full_vocabulary ? 0 : 1) || sampling.top_k > 20) {
        throw std::invalid_argument(full_vocabulary ? "resolved top_k must be in [0,20]"
                                                    : "resolved top_k must be in [1,20]");
    }
    if (sampling.top_p < 0.0F || sampling.top_p > 1.0F) {
        throw std::invalid_argument("top_p must be in [0,1]");
    }
    if (sampling.min_p < 0.0F || sampling.min_p > 1.0F) {
        throw std::invalid_argument("min_p must be in [0,1]");
    }
    if (sampling.presence_penalty < -2.0F || sampling.presence_penalty > 2.0F) {
        throw std::invalid_argument("presence_penalty must be in [-2,2]");
    }
    if (sampling.frequency_penalty < -2.0F || sampling.frequency_penalty > 2.0F) {
        throw std::invalid_argument("frequency_penalty must be in [-2,2]");
    }
    if (!std::isfinite(sampling.dry_multiplier) || sampling.dry_multiplier < 0.0F) {
        throw std::invalid_argument("dry_multiplier must be finite and >= 0");
    }
    if (!std::isfinite(sampling.dry_base) || sampling.dry_base <= 1.0F) {
        throw std::invalid_argument("dry_base must be finite and > 1");
    }
    if (sampling.dry_allowed_length < 1 || sampling.dry_allowed_length > 64) {
        throw std::invalid_argument("dry_allowed_length must be in [1,64]");
    }
    if (sampling.dry_penalty_last_n < -1) {
        throw std::invalid_argument("dry_penalty_last_n must be >= -1");
    }
}

} // namespace

std::vector<DryPenalty> dry_penalties(std::span<const TokenId> history, std::int32_t last_n,
                                      std::int32_t allowed_length, float base, float multiplier,
                                      std::span<const std::uint8_t> breakers) {
    std::vector<DryPenalty> out;
    const std::size_t n = history.size();
    if (multiplier <= 0.0F || n < 2) { return out; }
    // The look-back scan is O(window^2); bound the default whole-history window so one step stays
    // cheap (a loop repeats within a few hundred tokens, not the whole context).
    constexpr std::size_t kMaxWindow = 1024;
    const std::size_t window =
        last_n < 0 ? std::min(n, kMaxWindow) : std::min(n, static_cast<std::size_t>(last_n));
    const std::size_t begin   = n - window;
    const std::size_t allowed = static_cast<std::size_t>(std::max(allowed_length, 1));
    std::size_t best           = 0;
    std::vector<TokenId> continuations;
    const auto is_breaker = [&](TokenId token) {
        return !breakers.empty() && static_cast<std::size_t>(token) < breakers.size() && breakers[token];
    };
    // e ends an earlier occurrence of the current suffix: h[e-m..e) == h[n-m..n); its continuation
    // is h[e]. The longest match wins; every occurrence of that length contributes its token. A
    // sequence breaker on either side ends the match (as llama.cpp's DRY does).
    for (std::size_t e = begin + 1; e < n; ++e) {
        std::size_t m = 0;
        while (m < e && m < n && !is_breaker(history[e - 1 - m]) && !is_breaker(history[n - 1 - m]) &&
               history[e - 1 - m] == history[n - 1 - m]) {
            ++m;
        }
        if (m < allowed) { continue; }
        if (m > best) {
            best = m;
            continuations.assign(1, history[e]);
        } else if (m == best) {
            continuations.push_back(history[e]);
        }
    }
    if (best < allowed) { return out; }
    const float penalty = multiplier * std::pow(base, static_cast<float>(best - allowed));
    for (const TokenId token : continuations) {
        const auto it = std::find_if(out.begin(), out.end(), [&](const DryPenalty& p) { return p.token == token; });
        if (it == out.end()) {
            out.push_back({token, penalty});
        } else {
            it->penalty = std::max(it->penalty, penalty);
        }
    }
    return out;
}

ResolvedSamplingParameters resolve_sampling(const ModelSamplingDefaults& defaults,
                                            SamplingMode mode, const SamplingOverrides& overrides,
                                            bool constrained_output) {
    SamplingPreset preset = defaults.for_mode(mode);
    if (constrained_output || overrides.temperature.value_or(preset.temperature) <= 0.0F) {
        preset.presence_penalty  = 0.0F;
        preset.frequency_penalty = 0.0F;
        preset.dry_multiplier    = 0.0F;
    }
    ResolvedSamplingParameters resolved{
        .temperature       = overrides.temperature.value_or(preset.temperature),
        .top_k             = overrides.top_k.value_or(preset.top_k),
        .top_p             = overrides.top_p.value_or(preset.top_p),
        .min_p             = overrides.min_p.value_or(preset.min_p),
        .presence_penalty  = overrides.presence_penalty.value_or(preset.presence_penalty),
        .frequency_penalty = overrides.frequency_penalty.value_or(preset.frequency_penalty),
        .dry_multiplier    = overrides.dry_multiplier.value_or(preset.dry_multiplier),
        .dry_base          = overrides.dry_base.value_or(preset.dry_base),
        .dry_allowed_length = overrides.dry_allowed_length.value_or(preset.dry_allowed_length),
        .dry_penalty_last_n = overrides.dry_penalty_last_n.value_or(preset.dry_penalty_last_n),
        .seed              = overrides.seed.value_or(0),
    };
    // The registered sampling pipeline has an exact top-20 candidate domain. Preserve the
    // existing public meaning of zero (use the target cap), then expose only concrete values to
    // runtimes.
    if (resolved.top_k == 0 && !defaults.full_vocabulary) { resolved.top_k = 20; }
    validate(resolved, defaults.full_vocabulary);
    return resolved;
}

} // namespace infernix::runtime
