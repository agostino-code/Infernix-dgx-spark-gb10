// WideEngram sharing in the DSpark-24 specialist pool: the default sharing path
// (or INFERNIX_DSPARK_SHARE_ENGRAM=0 for the duplicate-table path) must load the
// pool and produce the same deterministic tokens.
//
// The test constructs two Engines with the same artifact, drafter, pool and
// reproducible options, once without sharing and once with it. It skips (77)
// unless INFERNIX_QWEN4_ARTIFACT, INFERNIX_QWEN4_DSPARK and a pool are given.
//
//   INFERNIX_QWEN4_ARTIFACT=out.infernix [INFERNIX_QWEN4_NGRAM=out.ngram] \
//   INFERNIX_QWEN4_DSPARK=dspark.infernix INFERNIX_QWEN4_DSPARK_POOL=... \
//   infernix_qwen4_exp_engram_share_real_test

#include "infernix/engine.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <string>
#include <vector>

namespace {

struct Setup {
    const char* artifact = nullptr;
    const char* ngram    = nullptr;
    const char* dspark   = nullptr;
};

infernix::PromptInput prompt_input(const char* text) {
    infernix::PromptInput input;
    infernix::ChatMessage message;
    message.role = infernix::ChatRole::User;
    message.parts.push_back({.kind = infernix::MessagePartKind::Text, .text = text});
    input.messages.push_back(std::move(message));
    input.options.enable_thinking = false;
    return input;
}

infernix::RequestOptions request_options() {
    infernix::RequestOptions request;
    request.execution.requested_output_tokens = 48;
    request.execution.sampling.temperature    = 0.0F;
    request.execution.allow_prefix_reuse      = false;
    return request;
}

struct Result {
    std::vector<infernix::TokenId> tokens;
    double model_vram_gib = 0.0;
};

Result run_one(const Setup& setup, bool share) {
    if (share) {
        setenv("INFERNIX_DSPARK_SHARE_ENGRAM", "1", 1);
    } else {
        setenv("INFERNIX_DSPARK_SHARE_ENGRAM", "0", 1);
    }
    infernix::EngineOptions options;
    options.artifact_path = setup.artifact;
    if (setup.ngram != nullptr) { options.ngram_volume_path = setup.ngram; }
    options.max_context           = 4096;
    options.kv_capacity           = infernix::KvCapacityPolicy::explicit_capacity(4096);
    options.max_concurrency       = 1;
    options.max_pending_requests  = 1;
    options.prefill_chunk         = 512;
    options.context_cache.enabled = false;
    options.fast_paths            = false;
    options.speculative.backend       = infernix::SpeculativeBackend::DSpark;
    options.speculative.draft_model   = setup.dspark;
    options.speculative.draft_tokens  = 4;
    options.speculative.draft_tokens_auto = false;
    Result result;
    options.diagnostic_observer.callback = [&](const infernix::Diagnostic& diagnostic) {
        const auto at = diagnostic.message.find("VRAM: model ");
        if (at != std::string::npos) {
            result.model_vram_gib = std::strtod(diagnostic.message.c_str() + at + 12, nullptr);
        }
    };

    infernix::Engine engine(options);
    const char* const text =
        "Write a short C++ function that returns the sum of a vector of integers, then explain it in one sentence.";
    result.tokens = engine.generate(engine.prepare(prompt_input(text)), request_options()).generated_token_ids;
    return result;
}

} // namespace

int main() {
    Setup setup;
    setup.artifact = std::getenv("INFERNIX_QWEN4_ARTIFACT");
    setup.ngram    = std::getenv("INFERNIX_QWEN4_NGRAM");
    setup.dspark   = std::getenv("INFERNIX_QWEN4_DSPARK");
    const char* pool = std::getenv("INFERNIX_QWEN4_DSPARK_POOL");
    if (pool != nullptr && *pool != '\0') { setenv("INFERNIX_DSPARK_POOL", pool, 1); }
    if (setup.artifact == nullptr || *setup.artifact == '\0' || setup.dspark == nullptr ||
        *setup.dspark == '\0' || std::getenv("INFERNIX_DSPARK_POOL") == nullptr) {
        std::printf("SKIP: set INFERNIX_QWEN4_ARTIFACT, INFERNIX_QWEN4_DSPARK and INFERNIX_QWEN4_DSPARK_POOL\n");
        return 77;
    }
    try {
        const auto without = run_one(setup, false);
        const auto with    = run_one(setup, true);
        const bool ids_match = !without.tokens.empty() && without.tokens == with.tokens;
        const bool memory_lower = without.model_vram_gib > 0.0 && with.model_vram_gib > 0.0 &&
                                  with.model_vram_gib < without.model_vram_gib - 1.0;
        if (ids_match && memory_lower) {
            std::printf("WideEngram sharing deterministic ids match (%zu tokens), model %.2f -> %.2f GiB\n",
                        with.tokens.size(), without.model_vram_gib, with.model_vram_gib);
            return 0;
        }
        std::fprintf(stderr,
                     "FAIL: sharing ids_match=%d memory_lower=%d; model %.2f -> %.2f GiB (%zu vs %zu tokens)\n",
                     int(ids_match), int(memory_lower), without.model_vram_gib, with.model_vram_gib,
                     without.tokens.size(), with.tokens.size());
        const std::size_t n = std::min(without.tokens.size(), with.tokens.size());
        for (std::size_t i = 0; i < n; ++i) {
            if (without.tokens[i] != with.tokens[i]) {
                std::fprintf(stderr, "first difference at %zu: %d vs %d\n", i, int(without.tokens[i]),
                             int(with.tokens[i]));
                break;
            }
        }
        return 1;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        return 1;
    }
}
