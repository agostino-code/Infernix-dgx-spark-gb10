// infernix::models::nemochonk - the frontend: PromptInput through the Mistral V15 chat encoding
// (frontend/prompt.cpp) and the Tekken tokenizer, producing the prompt's token ids.

#include "models/nemochonk/frontend/frontend.h"

#include <algorithm>
#include <chrono>
#include <stdexcept>

namespace infernix::models::nemochonk {

struct Frontend::Impl {
    FrontendResources resources;
    FrontendOptions options;
};

PromptSummary PreparedPrompt::summary() const {
    PromptSummary out;
    if (data_) {
        out.prompt_tokens = static_cast<std::uint32_t>(data_->token_ids.size());
        out.opens_reasoning = data_->opens_reasoning;
        out.starts_in_reasoning = false;
    }
    return out;
}

PromptPreparationStats PreparedPrompt::preparation_stats() const noexcept {
    PromptPreparationStats out;
    if (data_) {
        out.seconds = data_->tokenize_seconds;
        out.tokenize_seconds = data_->tokenize_seconds;
    }
    return out;
}

namespace {

// The [MODEL_SETTINGS] reasoning_effort value. The checkpoint's model_settings_builder accepts
// low, high and max, defaulting high when the request leaves the effort unset.
std::string reasoning_effort_value(const std::optional<ReasoningEffort>& effort) {
    if (!effort.has_value()) { return "high"; }
    switch (*effort) {
    case ReasoningEffort::Low: return "low";
    case ReasoningEffort::High: return "high";
    case ReasoningEffort::Max: return "max";
    case ReasoningEffort::None:
    case ReasoningEffort::Minimal:
    case ReasoningEffort::Medium:
    case ReasoningEffort::XHigh: break;
    }
    throw std::invalid_argument("nemochonk frontend: reasoning_effort must be low, high or max");
}

frontend::PromptEncodingOptions encoding_options(const PromptInput& input) {
    frontend::PromptEncodingOptions options;
    options.preserve_thinking = input.options.preserve_thinking.value_or(false);
    options.reasoning_effort  = reasoning_effort_value(input.options.reasoning_effort);
    return options;
}

} // namespace

Frontend::Frontend(const FrontendResources& resources, FrontendOptions options) {
    if (!resources.tokenizer) {
        throw std::invalid_argument("nemochonk frontend: the tokenizer resource is missing");
    }
    auto impl = std::make_shared<Impl>();
    impl->resources = resources;
    impl->options   = options;
    impl_           = std::move(impl);
    stop_policy_.include_model_defaults = true;
    stop_policy_.token_ids = resources.tokenizer->default_stop_token_ids();
    // The model card's recommended sampling (temperature 1.0, top_p 1.0, min_p 0.005) for both
    // modes: the Mistral format has no separate thinking/non-thinking preset.
    sampling_defaults_.thinking = SamplingPreset{.temperature = 1.0F, .top_k = 0, .top_p = 1.0F, .min_p = 0.005F};
    sampling_defaults_.non_thinking = sampling_defaults_.thinking;
}

PreparedPrompt Frontend::prepare(PromptInput input, const PreparationControl& control) const {
    (void)control;
    const auto start = std::chrono::steady_clock::now();
    const frontend::PromptEncodingOptions options = encoding_options(input);
    frontend::EncodedPrompt encoded = frontend::encode_prompt(input, impl_->resources, options);
    auto data = std::make_unique<PreparedPromptData>();
    data->token_ids = std::move(encoded.ids);
    data->opens_reasoning = false;
    data->reusable = true;
    data->tokenize_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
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
    return impl_->resources.tokenizer->encode(text, {.parse_added_tokens = false});
}

std::string Frontend::detokenize(std::span<const TokenId> token_ids) const {
    return impl_->resources.tokenizer->decode(token_ids, {});
}

std::string Frontend::detokenize_bytes(std::span<const TokenId> token_ids) const {
    return impl_->resources.tokenizer->decode(token_ids, {.skip_special_tokens = false});
}

ChatTokens Frontend::tokenize_chat(PromptInput input) const {
    const frontend::PromptEncodingOptions options = encoding_options(input);
    frontend::EncodedPrompt encoded = frontend::encode_prompt(input, impl_->resources, options);
    ChatTokens out;
    out.ids = std::move(encoded.ids);
    out.generated = std::move(encoded.generated);
    return out;
}

OutputSession Frontend::make_output_session(const PreparedPrompt& prompt, const StopPolicy& caller_stop,
                                            const OutputOptions& output,
                                            const ThinkingControlOptions& thinking,
                                            const std::optional<OutputConstraint>& constraint,
                                            const ToolChoice& tool_choice) const {
    (void)tool_choice;
    if (constraint.has_value()) {
        throw std::invalid_argument("nemochonk frontend: output constraints are not supported yet");
    }
    OutputSession::Settings settings;
    settings.tokenizer = impl_->resources.tokenizer;
    settings.controls  = impl_->resources.controls;
    settings.output    = output;
    settings.thinking  = thinking;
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
    control->push_back(impl_->resources.controls.end_think);
    settings.thinking_control = std::move(control);
    return OutputSession(std::move(settings));
}

} // namespace infernix::models::nemochonk
