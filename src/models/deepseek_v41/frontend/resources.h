#pragma once

// The DeepSeek-V4.1 frontend resources: the text tokenizer resources the converter reconstructed
// from the VQ GGUF metadata (tokenizer.json: the 129,280-token byte-level BPE vocabulary and
// merges plus the added special tokens; tokenizer_config.json: BOS/EOS/PAD). The byte views
// borrow the model's Host backing; Tokenizer owns its decoded vocabulary and tables.

#include "models/deepseek_v41/config.h"
#include "models/deepseek_v41/frontend/tokenizer.h"

#include <memory>
#include <string_view>

namespace infernix::models::deepseek_v41 {

struct FrontendResources {
    std::string_view tokenizer_json;
    std::string_view tokenizer_config_json;
    std::shared_ptr<const frontend::Tokenizer> tokenizer;
    std::uint32_t public_token_count = 0;
};

void parse_resources(FrontendResources& resources, const Config& config);

}  // namespace infernix::models::deepseek_v41
