// infernix::models::deepseek_v41 - the frontend: PromptInput through the DSML chat encoding
// (frontend/prompt.cpp) and the tokenizer, producing the prompt's token ids.

#include "models/deepseek_v41/frontend/frontend.h"

#include <algorithm>
#include <chrono>
#include <stdexcept>

namespace infernix::models::deepseek_v41 {

struct Frontend::Impl {
    std::shared_ptr<const frontend::Tokenizer> tokenizer;
    FrontendOptions options;
};

PromptSummary PreparedPrompt::summary() const {
    PromptSummary out;
    if (data_) {
        out.prompt_tokens = static_cast<std::uint32_t>(data_->token_ids.size());
        out.opens_reasoning = data_->opens_reasoning;
    }
    return out;
}

PromptPreparationStats PreparedPrompt::preparation_stats() const noexcept { return {}; }

namespace {

frontend::Json role_json(ChatRole role) {
    switch (role) {
    case ChatRole::System:
    case ChatRole::Developer: return "system";
    case ChatRole::User: return "user";
    case ChatRole::Assistant: return "assistant";
    case ChatRole::Tool: return "tool";
    }
    throw std::invalid_argument("deepseek_v41 frontend: unknown role");
}

std::string join_text_parts(const ChatMessage& m) {
    std::string out;
    for (const auto& part : m.parts) {
        if (part.kind == MessagePartKind::Text) {
            if (!out.empty()) out += "\n\n";
            out += part.text;
        } else if (part.kind == MessagePartKind::Media) {
            throw std::invalid_argument("deepseek_v41 frontend: image inputs are not supported yet");
        } else {
            throw std::invalid_argument("deepseek_v41 frontend: unsupported message part");
        }
    }
    return out;
}

// The DSML messages of the request (the oracle's message dicts): the roles, the content or the
// text content blocks, the assistant reasoning and tool calls, the tool results, and the tools
// attached to the first message (the oracle's `messages[0]["tools"]` convention).
frontend::Json build_messages(const PromptInput& input) {
    frontend::Json messages = frontend::Json::array();
    for (const ChatMessage& m : input.messages) {
        frontend::Json msg = frontend::Json::object();
        msg["role"] = role_json(m.role);
        if (m.role == ChatRole::Assistant) {
            msg["content"] = join_text_parts(m);
            if (!m.reasoning_content.empty()) msg["reasoning_content"] = m.reasoning_content;
            if (!m.tool_calls.empty()) {
                frontend::Json calls = frontend::Json::array();
                for (const ToolCall& call : m.tool_calls) {
                    frontend::Json tc = frontend::Json::object();
                    tc["id"] = call.id;
                    tc["type"] = "function";
                    frontend::Json fn = frontend::Json::object();
                    fn["name"] = call.name;
                    fn["arguments"] = call.arguments_json;
                    tc["function"] = std::move(fn);
                    calls.push_back(std::move(tc));
                }
                msg["tool_calls"] = std::move(calls);
            }
        } else if (m.role == ChatRole::Tool) {
            msg["tool_call_id"] = m.tool_call_id;
            msg["content"] = join_text_parts(m);
        } else {
            // system / developer / user: a single text part is the content; several are content
            // blocks (the DSML joins blocks with a blank line).
            if (m.parts.size() <= 1) {
                msg["content"] = join_text_parts(m);
            } else {
                frontend::Json blocks = frontend::Json::array();
                for (const MessagePart& part : m.parts) {
                    if (part.kind != MessagePartKind::Text) {
                        throw std::invalid_argument(
                            "deepseek_v41 frontend: image inputs are not supported yet");
                    }
                    frontend::Json block = frontend::Json::object();
                    block["type"] = "text";
                    block["text"] = part.text;
                    blocks.push_back(std::move(block));
                }
                msg["content_blocks"] = std::move(blocks);
            }
        }
        messages.push_back(std::move(msg));
    }
    if (messages.empty()) {
        throw std::invalid_argument("deepseek_v41 frontend: the prompt has no messages");
    }
    if (!input.options.tool_jsons.empty()) {
        frontend::Json tools = frontend::Json::array();
        for (const std::string& json : input.options.tool_jsons) {
            frontend::Json tool = frontend::Json::parse(json);
            if (!tool.contains("function")) {
                frontend::Json wrapped = frontend::Json::object();
                wrapped["type"] = "function";
                wrapped["function"] = std::move(tool);
                tool = std::move(wrapped);
            }
            tools.push_back(std::move(tool));
        }
        messages[0]["tools"] = std::move(tools);
    }
    return messages;
}

// The numeric budget the DSML effort line writes (the reference's mapping: minimal/low/medium ->
// 50, high/xhigh -> 75, max -> 100; none -> no thinking and no line).
int effort_budget(ReasoningEffort effort) {
    switch (effort) {
    case ReasoningEffort::Minimal:
    case ReasoningEffort::Low:
    case ReasoningEffort::Medium: return 50;
    case ReasoningEffort::High:
    case ReasoningEffort::XHigh: return 75;
    case ReasoningEffort::Max: return 100;
    case ReasoningEffort::None: return 0;
    }
    return 0;
}

bool thinking_enabled(const PromptInput& input) {
    if (input.options.reasoning_effort.has_value() &&
        *input.options.reasoning_effort == ReasoningEffort::None) {
        return false;
    }
    return input.options.enable_thinking.value_or(true);
}

frontend::ChatEncodingOptions encoding_options(const PromptInput& input) {
    frontend::ChatEncodingOptions options;
    options.thinking_mode = thinking_enabled(input) ? "thinking" : "chat";
    options.drop_thinking = !input.options.preserve_thinking.value_or(false);
    options.reasoning_effort =
        input.options.reasoning_effort.has_value() ? effort_budget(*input.options.reasoning_effort) : 0;
    return options;
}

}  // namespace

Frontend::Frontend(const FrontendResources& resources, FrontendOptions options) {
    if (!resources.tokenizer) {
        throw std::invalid_argument("deepseek_v41 frontend: the tokenizer resource is missing");
    }
    auto impl = std::make_shared<Impl>();
    impl->tokenizer = resources.tokenizer;
    impl->options = options;
    impl_ = std::move(impl);
    stop_policy_.include_model_defaults = true;
    stop_policy_.token_ids = resources.tokenizer->default_stop_token_ids();
    // No sampling.json in the artifact; the reference's server defaults to greedy when the
    // request names no sampler.
    sampling_defaults_.thinking = SamplingPreset{};
    sampling_defaults_.non_thinking = SamplingPreset{};
}

PreparedPrompt Frontend::prepare(PromptInput input, const PreparationControl& control) const {
    (void)control;
    const auto start = std::chrono::steady_clock::now();
    const frontend::Json messages = build_messages(input);
    const frontend::ChatEncodingOptions options = encoding_options(input);
    frontend::ChatEncoding encoded = frontend::encode_chat(messages, options);
    auto data = std::make_unique<PreparedPromptData>();
    data->token_ids = frontend::tokenize_prompt(encoded.prompt, *impl_->tokenizer);
    data->opens_reasoning = encoded.prompt.text.size() >= 7 &&
                            encoded.prompt.text.compare(encoded.prompt.text.size() - 7, 7, "<think>") == 0;
    data->reusable = true;
    (void)start;
    return PreparedPrompt(std::move(data));
}

std::uint32_t Frontend::count_tokens(PromptInput input, const PreparationControl& control) const {
    return static_cast<std::uint32_t>(prepare(std::move(input), control).token_ids().size());
}

PreparedPrompt Frontend::prepare_tokens(std::vector<TokenId> token_ids, bool allow_prefix_identity) const {
    auto data = std::make_unique<PreparedPromptData>();
    data->token_ids = std::move(token_ids);
    data->reusable = allow_prefix_identity;
    return PreparedPrompt(std::move(data));
}

std::vector<TokenId> Frontend::tokenize_text(std::string_view text) const {
    return impl_->tokenizer->encode(text, frontend::EncodeOptions{.parse_added_tokens = false});
}

std::string Frontend::detokenize(std::span<const TokenId> token_ids) const {
    return impl_->tokenizer->decode(token_ids, frontend::DecodeOptions{});
}

std::string Frontend::detokenize_bytes(std::span<const TokenId> token_ids) const {
    return impl_->tokenizer->decode(token_ids, frontend::DecodeOptions{.skip_special_tokens = false});
}

ChatTokens Frontend::tokenize_chat(PromptInput input) const {
    const frontend::Json messages = build_messages(input);
    const frontend::ChatEncodingOptions options = encoding_options(input);
    frontend::ChatEncoding encoded = frontend::encode_chat(messages, options);
    ChatTokens out;
    out.ids = frontend::tokenize_prompt(encoded.prompt, *impl_->tokenizer);
    // The model writes each assistant message: from after its <｜Assistant｜> header through its
    // end-of-sentence token; the header itself is the template's.
    out.generated.assign(out.ids.size(), 0);
    const std::string& text = encoded.prompt.text;
    std::size_t id = 0;
    std::size_t cursor = 0;
    bool in_assistant = false;
    bool pending_opener = false;
    const auto role_ends = [&](std::string_view control) {
        return control == "<｜User｜>" || control == "<｜System｜>" || control == "<｜latest_reminder｜>" ||
               control == "<｜begin▁of▁sentence｜>";
    };
    auto consume_plain = [&](std::size_t begin, std::size_t end) {
        const auto part = impl_->tokenizer->encode(std::string_view(text).substr(begin, end - begin),
                                                    frontend::EncodeOptions{.parse_added_tokens = false});
        for (std::size_t i = 0; i < part.size(); ++i) out.generated[id + i] = in_assistant ? 1 : 0;
        id += part.size();
    };
    for (const auto& [begin, end] : encoded.prompt.special_spans) {
        if (begin > cursor) consume_plain(cursor, begin);
        const std::string_view control(text.data() + begin, end - begin);
        if (control == "<｜Assistant｜>") {
            out.generated[id] = 0;
            in_assistant = true;
            pending_opener = true;  // the template's <think> / </think> opener is not the model's
        } else if (role_ends(control)) {
            out.generated[id] = 0;
            in_assistant = false;
            pending_opener = false;
        } else if (pending_opener) {
            out.generated[id] = 0;
            pending_opener = false;
        } else {
            out.generated[id] = in_assistant ? 1 : 0;
        }
        ++id;
        cursor = end;
    }
    if (cursor < text.size()) consume_plain(cursor, text.size());
    return out;
}

OutputSession Frontend::make_output_session(const PreparedPrompt& prompt, const StopPolicy& caller_stop,
                                            const OutputOptions& output,
                                            const ThinkingControlOptions& thinking,
                                            const std::optional<OutputConstraint>& constraint,
                                            const ToolChoice& tool_choice) const {
    (void)tool_choice;
    if (constraint.has_value()) {
        throw std::invalid_argument("deepseek_v41 frontend: output constraints are not supported yet");
    }
    OutputSession::Settings settings;
    settings.tokenizer = impl_->tokenizer;
    settings.output = output;
    settings.thinking = thinking;
    settings.opens_reasoning = prompt.summary().opens_reasoning;
    settings.answer_opened = false;
    settings.policy = caller_stop;
    if (caller_stop.include_model_defaults) {
        for (const TokenId token : stop_policy_.token_ids) {
            if (std::find(settings.policy.token_ids.begin(), settings.policy.token_ids.end(), token) ==
                settings.policy.token_ids.end()) {
                settings.policy.token_ids.push_back(token);
            }
        }
    }
    auto control = std::make_shared<std::vector<TokenId>>();
    if (!impl_->options.thinking_budget_message.empty()) {
        const auto message = tokenize_text(impl_->options.thinking_budget_message);
        control->insert(control->end(), message.begin(), message.end());
    }
    const TokenId close = impl_->tokenizer->token_id("</think>");
    if (close < 0) throw std::invalid_argument("deepseek_v41 frontend: the tokenizer lacks </think>");
    control->push_back(close);
    settings.thinking_control = std::move(control);
    return OutputSession(std::move(settings));
}

}  // namespace infernix::models::deepseek_v41
