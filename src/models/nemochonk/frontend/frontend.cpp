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
        out.has_media = !data_->images.empty();
        for (const PreparedVisionImage& img : data_->images) {
            out.media.push_back(MediaGeometry{img.source_width, img.source_height});
        }
    }
    return out;
}

PromptPreparationStats PreparedPrompt::preparation_stats() const noexcept {
    PromptPreparationStats out;
    if (data_) {
        out.seconds = data_->tokenize_seconds;
        out.tokenize_seconds = std::max(0.0, data_->tokenize_seconds - data_->media_preprocess_seconds);
        out.media_preprocess_seconds = data_->media_preprocess_seconds;
        out.media_preprocess_work_seconds = data_->media_preprocess_seconds;
        out.media_items = data_->images.size();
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

frontend::PromptEncodingOptions encoding_options(const PromptInput& input,
                                                 const FrontendOptions& fopt,
                                                 const PreparationControl& control = {},
                                                 bool inspect_only = false) {
    frontend::PromptEncodingOptions options;
    options.preserve_thinking        = input.options.preserve_thinking.value_or(false);
    options.reasoning_effort         = reasoning_effort_value(input.options.reasoning_effort);
    options.vision                   = fopt.vision;
    options.vision_max_merged_tokens = fopt.vision_max_merged_tokens;
    options.inspect_media_only       = inspect_only;
    const auto cancellation = control.cancellation;
    const auto deadline     = control.deadline;
    options.checkpoint      = [cancellation, deadline]() {
        if (cancellation.requested()) {
            throw RequestError(RequestErrorKind::Cancelled, "nemochonk frontend: request cancelled");
        }
        if (deadline != std::chrono::steady_clock::time_point{} &&
            std::chrono::steady_clock::now() >= deadline) {
            throw RequestError(RequestErrorKind::QueueTimeout, "nemochonk frontend: preparation timed out");
        }
    };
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
    const auto start = std::chrono::steady_clock::now();
    const frontend::PromptEncodingOptions options = encoding_options(input, impl_->options, control, false);
    frontend::EncodedPrompt encoded = frontend::encode_prompt(input, impl_->resources, options);
    auto data = std::make_unique<PreparedPromptData>();
    data->token_ids = std::move(encoded.ids);
    data->images    = std::move(encoded.images);
    data->opens_reasoning = false;
    data->reusable = true;
    data->media_preprocess_seconds = encoded.media_preprocess_seconds;
    data->tokenize_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    return PreparedPrompt(std::move(data));
}

std::uint32_t Frontend::count_tokens(PromptInput input, const PreparationControl& control) const {
    const frontend::PromptEncodingOptions options = encoding_options(input, impl_->options, control, true);
    frontend::EncodedPrompt encoded = frontend::encode_prompt(input, impl_->resources, options);
    return static_cast<std::uint32_t>(encoded.ids.size());
}

VisionImageBudget Frontend::vision_image_budget() const noexcept {
    if (!impl_->options.vision.has_value()) { return {}; }
    const VisionConfig& vc    = *impl_->options.vision;
    const std::uint64_t cell  = static_cast<std::uint64_t>(vc.patch_size) * vc.spatial_merge_size;
    const std::uint64_t max_m = impl_->options.vision_max_merged_tokens;
    return {.prompt_tokens = impl_->options.max_context,
            .token_edge    = static_cast<std::uint32_t>(cell),
            .min_pixels    = cell * cell,
            .max_pixels    = max_m * cell * cell};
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
    const frontend::PromptEncodingOptions options = encoding_options(input, impl_->options);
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
