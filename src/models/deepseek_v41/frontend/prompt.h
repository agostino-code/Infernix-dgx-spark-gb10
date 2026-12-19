#pragma once

// The DeepSeek-V4.1 DSML chat encoding (ds4-dfm-rs tests/ds41_ref/oracle/encoding_1214.py
// `encode_messages`): the prompt text rendered from chat messages with the template-control
// spans kept apart, so the prompt tokenizes with the control tokens' ids and ordinary text
// (parse_added_tokens=false) for the caller's content.

#include "models/deepseek_v41/frontend/tokenizer.h"

#include <nlohmann/json.hpp>

#include <cstddef>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace infernix::models::deepseek_v41::frontend {

using Json = nlohmann::ordered_json;

// A rendered prompt with its control-token spans (the oracle's _Prompt).
struct Prompt {
    std::string text;
    std::vector<std::pair<std::size_t, std::size_t>> special_spans;
};

// The DSML control tokens and tag names.
inline constexpr std::string_view kSystemToken = "<｜System｜>";
inline constexpr std::string_view kUserToken   = "<｜User｜>";
inline constexpr std::string_view kAssistantToken = "<｜Assistant｜>";
inline constexpr std::string_view kLatestReminderToken = "<｜latest_reminder｜>";
inline constexpr std::string_view kImagePlaceholder = "<｜deepseek_image｜>";
inline constexpr std::string_view kThinkingStart = "<think>";
inline constexpr std::string_view kThinkingEnd   = "</think>";
inline constexpr std::string_view kDsmlToken     = "｜DSML｜";

struct ChatEncodingOptions {
    std::string thinking_mode        = "chat";  // "chat" | "thinking"
    bool drop_thinking               = true;
    bool add_default_bos_token       = true;
    int reasoning_effort             = 0;       // 0 = default (high); 1..100 rendered
};

struct ChatEncoding {
    Prompt prompt;
    Json images;  // the collected image records in prompt order
};

// Render the messages (roles system/user/assistant, tool messages merged into user content
// blocks and ordered by the preceding calls, image blocks replaced by the placeholder, the
// thinking/reasoning content, the reasoning-effort prefix, the tools preamble and the DSML tool
// calls). Throws std::invalid_argument on the oracle's validation errors.
ChatEncoding encode_chat(const Json& messages, const ChatEncodingOptions& options);

// The token ids of a rendered prompt (the oracle's tokenize_prompt): each special span is its
// control token's id, the ordinary spans are encoded as plain text.
std::vector<int> tokenize_prompt(const Prompt& prompt, const Tokenizer& tokenizer);

}  // namespace infernix::models::deepseek_v41::frontend
