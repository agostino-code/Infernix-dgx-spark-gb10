// Inkling 2's option normalization with the prefix cache disabled: the hybrid cache fields the serve side reads
// unconditionally (metrics.cpp's device_state_capacity_slots gauge, request_log.cpp's write_server_start,
// operational_log.cpp's context line) must stay resolved. A disabled cache must leave device_snapshot_slots at 0,
// as the Qwen families' normalization does (model_instance.cpp), not empty: an empty optional throws (or is
// undefined behaviour through *) in those readers for a valid start (prefix reuse off, or causal scoring).
#include "runtime/engine/inkling2_instance.h"

#include <iostream>

namespace {

int check(bool condition, const char* message) {
    if (condition) { return 0; }
    std::cerr << message << '\n';
    return 1;
}

} // namespace

int main() {
    using namespace infernix;
    int failures = 0;

    // A generation start with the cache disabled: the slots resolve to 0 and no Host tier is kept.
    {
        EngineOptions options;
        options.context_cache.enabled = false;
        const ContextCacheOptions out = runtime::normalize_inkling2_options(options, false).context_cache;
        failures += check(!out.enabled && out.host_capacity_bytes == 0U,
                          "a disabled prefix cache kept the cache on or a Host capacity");
        failures += check(out.hybrid.device_snapshot_slots.has_value() && *out.hybrid.device_snapshot_slots == 0U,
                          "a disabled Inkling 2 prefix cache left device_snapshot_slots unresolved "
                          "(metrics, the request log and the operational log read it unconditionally)");
    }

    // Causal scoring forces the cache off: the same resolution.
    {
        EngineOptions options;
        options.purpose               = EnginePurpose::CausalScoring;
        options.context_cache.enabled = true;
        const ContextCacheOptions out = runtime::normalize_inkling2_options(options, false).context_cache;
        failures += check(!out.enabled && out.host_capacity_bytes == 0U,
                          "causal scoring did not disable the prefix cache");
        failures += check(out.hybrid.device_snapshot_slots.has_value() && *out.hybrid.device_snapshot_slots == 0U,
                          "causal scoring left device_snapshot_slots unresolved");
    }

    // An enabled cache resolves the slots to 0 as before (Inkling 2 has no Device snapshot slots).
    {
        EngineOptions options;
        options.context_cache.enabled = true;
        const ContextCacheOptions out = runtime::normalize_inkling2_options(options, false).context_cache;
        failures += check(out.enabled && out.hybrid.device_snapshot_slots.has_value() &&
                              *out.hybrid.device_snapshot_slots == 0U,
                          "an enabled Inkling 2 prefix cache did not resolve device_snapshot_slots to 0");
    }

    // The disabled cache refuses Device snapshot slots and zeroes a given Host capacity (Inkling 2's contract:
    // the Qwen families refuse both).
    {
        EngineOptions options;
        options.context_cache.enabled                        = false;
        options.context_cache.host_capacity_bytes             = 1ULL << 30;
        const ContextCacheOptions out = runtime::normalize_inkling2_options(options, false).context_cache;
        failures += check(out.host_capacity_bytes == 0U, "a disabled Inkling 2 cache kept a given Host capacity");
    }
    {
        EngineOptions options;
        options.context_cache.enabled                           = false;
        options.context_cache.hybrid.device_snapshot_slots      = 2;
        bool rejected = false;
        try {
            (void)runtime::normalize_inkling2_options(options, false);
        } catch (const std::invalid_argument&) { rejected = true; }
        failures += check(rejected, "a disabled Inkling 2 prefix cache accepted Device snapshot slots");
    }

    return failures == 0 ? 0 : 1;
}
