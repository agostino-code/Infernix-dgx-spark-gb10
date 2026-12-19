// infernix::models::deepseek_v41 - the frontend resources: build the tokenizer from the text
// resources and validate its public token domain.

#include "models/deepseek_v41/frontend/resources.h"

#include "artifact/schema.h"

namespace infernix::models::deepseek_v41 {

void parse_resources(FrontendResources& resources, const Config& config) {
    // No generation_config.json: the DeepSeek tokenizer takes its stop set from the
    // tokenizer_config's eos_token_id (the DeepSeek4 family stops at EOS only).
    resources.tokenizer = std::make_shared<const frontend::Tokenizer>(
        frontend::TokenizerResources{resources.tokenizer_json, resources.tokenizer_config_json, {}});
    const auto count = resources.tokenizer->vocab_size();
    if (!count || count > config.text.vocab_size ||
        !resources.tokenizer->has_exact_token_domain(count)) {
        throw artifact::ArtifactError(
            "tokenizer must expose a contiguous public domain within embedding rows");
    }
    resources.public_token_count = static_cast<std::uint32_t>(count);
    for (const auto token : resources.tokenizer->default_stop_token_ids()) {
        if (!resources.tokenizer->is_valid_token(token)) {
            throw artifact::ArtifactError("stop token is outside the public token domain");
        }
    }
}

}  // namespace infernix::models::deepseek_v41
