// DeepSeek-V4.1-Flash's cold load plan on the real 1214 artifact (tools/convert/deepseek_v41.py):
// the artifact is recognized, the config parses, every one of the 1000 GGUF tensors binds (the
// 40 layers' Q4_K/BF16/FP32 parameters, the 43 VQ expert blobs, the Engram weights and hash
// tables, the 3 DSpark towers and its shared heads) and the device arena the plan reserves is the
// artifact's payload. Skips without INFERNIX_DEEPSEEK_V41_ARTIFACT.

#include "artifact/reader.h"
#include "models/deepseek_v41/load.h"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>

using namespace infernix;
using namespace infernix::models::deepseek_v41;

int main() {
    const char* artifact = std::getenv("INFERNIX_DEEPSEEK_V41_ARTIFACT");
    if (artifact == nullptr || *artifact == '\0') {
        std::printf("SKIP: INFERNIX_DEEPSEEK_V41_ARTIFACT is not set\n");
        return 77;
    }
    try {
        artifact::Reader reader{std::filesystem::path(artifact)};
        if (!is_deepseek_v41(reader)) {
            std::fprintf(stderr, "FAIL: the artifact is not recognized as DeepSeek-V4.1\n");
            return 1;
        }
        const LoadPlan plan = plan_load(reader, models::LoadOptions{});
        const Config& c     = plan.config();
        const bool dims = c.text.hidden_size == 5120 && c.text.num_hidden_layers == 40 &&
                          c.text.vocab_size == 129280 && c.text.moe.experts == 384 &&
                          c.text.moe.top_k == 6 && c.text.moe.intermediate == 2304 &&
                          c.text.engram.layers == std::array<std::uint32_t, 2>{1, 14} &&
                          c.text.engram.hash_heads == 8 && c.text.dspark.blocks == 3 &&
                          c.text.dspark.experts == 128;
        if (!dims) {
            std::fprintf(stderr, "FAIL: parsed config differs from the release\n");
            return 1;
        }
        if (plan.parameter_count() != 1000) {
            std::fprintf(stderr, "FAIL: %zu parameters bound, expected 1000\n", plan.parameter_count());
            return 1;
        }
        // The text tokenizer from the artifact's resources (reconstructed from the GGUF).
        const FrontendResources& resources = plan.resources();
        if (!resources.tokenizer || resources.public_token_count != 129280) {
            std::fprintf(stderr, "FAIL: the tokenizer did not load (public domain %u)\n",
                         resources.public_token_count);
            return 1;
        }
        {
            const std::string text = "hello world";
            const auto ids = resources.tokenizer->encode(
                text, frontend::EncodeOptions{.parse_added_tokens = false});
            const std::string back = resources.tokenizer->decode(ids, frontend::DecodeOptions{});
            if (ids.empty() || back != text) {
                std::fprintf(stderr, "FAIL: tokenizer encode/decode round trip differs\n");
                return 1;
            }
        }
        std::printf("deepseek_v41 load plan: %zu parameters, %.2f GiB device arena, tokenizer %u tokens\n",
                    plan.parameter_count(), static_cast<double>(plan.device_bytes()) / (1ULL << 30),
                    resources.public_token_count);
        if (plan.device_bytes() < 114000000000ULL) {
            std::fprintf(stderr, "FAIL: device arena is smaller than the artifact payload\n");
            return 1;
        }
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        return 1;
    }
}
