#pragma once

// The DeepSeek-V4.1 frontend: the chat prompt through the DSML encoding (frontend/prompt.h,
// ported from the official oracle) and the tokenizer from the artifact resources
// (frontend/resources.h), producing the prompt ids the Engine plans and prefills.

#include "infernix/types.h"
#include "models/deepseek_v41/frontend/output_session.h"
#include "models/deepseek_v41/frontend/prompt.h"
#include "models/deepseek_v41/frontend/resources.h"
#include "models/deepseek_v41/ngram.h"

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace infernix::models::deepseek_v41 {

struct FrontendOptions {
    std::uint32_t max_context = 8192;
    // The message injected before </think> when a request's thinking budget is reached.
    std::string thinking_budget_message;
};

struct PreparedPromptData {
    std::vector<TokenId> token_ids;
    bool reusable = true;
    bool opens_reasoning = false;
};

class PreparedPrompt {
public:
    PreparedPrompt() noexcept = default;
    explicit PreparedPrompt(std::unique_ptr<PreparedPromptData> data) noexcept : data_(std::move(data)) {}

    [[nodiscard]] PromptSummary summary() const;
    [[nodiscard]] PromptPreparationStats preparation_stats() const noexcept;
    [[nodiscard]] std::span<const TokenId> token_ids() const noexcept {
        return data_ ? std::span<const TokenId>(data_->token_ids) : std::span<const TokenId>{};
    }
    [[nodiscard]] explicit operator bool() const noexcept { return data_ != nullptr; }
    [[nodiscard]] const PreparedPromptData& data() const { return *data_; }
    [[nodiscard]] std::unique_ptr<PreparedPromptData> take() && noexcept { return std::move(data_); }
    // No n-gram archive: nothing to bind.
    [[nodiscard]] std::unique_ptr<NgramArchive::Request> bind_ngram(NgramArchive&, const NgramSessionHints&) const {
        return nullptr;
    }

private:
    std::unique_ptr<PreparedPromptData> data_;
};

class Frontend {
public:
    Frontend(const FrontendResources& resources, FrontendOptions options);

    [[nodiscard]] PreparedPrompt prepare(PromptInput input, const PreparationControl& control = {}) const;
    [[nodiscard]] std::uint32_t count_tokens(PromptInput input, const PreparationControl& control = {}) const;
    [[nodiscard]] PreparedPrompt prepare_tokens(std::vector<TokenId> token_ids,
                                                bool allow_prefix_identity = true) const;
    [[nodiscard]] std::vector<TokenId> tokenize_text(std::string_view text) const;
    [[nodiscard]] std::string detokenize(std::span<const TokenId> token_ids) const;
    [[nodiscard]] std::string detokenize_bytes(std::span<const TokenId> token_ids) const;
    // The chat's ids and which of them the model writes: the assistant messages' content and
    // reasoning spans.
    [[nodiscard]] ChatTokens tokenize_chat(PromptInput input) const;
    // The output session of the turn: the prompt's thinking state, the caller's stop strings merged with
    // the model's default (the EOS), the thinking budget's injected close (the configured message, then
    // </think>). Constraints are refused until the constrained route exists.
    [[nodiscard]] OutputSession make_output_session(const PreparedPrompt& prompt, const StopPolicy& caller_stop,
                                                    const OutputOptions& output                       = {},
                                                    const ThinkingControlOptions& thinking            = {},
                                                    const std::optional<OutputConstraint>& constraint = {},
                                                    const ToolChoice& tool_choice                     = {}) const;
    [[nodiscard]] const StopPolicy& default_stop_policy() const noexcept { return stop_policy_; }
    [[nodiscard]] const ModelSamplingDefaults& sampling_defaults() const noexcept { return sampling_defaults_; }
    [[nodiscard]] ChatTemplateRoleSupport chat_template_role_support() const noexcept { return {}; }
    [[nodiscard]] VisionImageBudget vision_image_budget() const noexcept { return {}; }
    [[nodiscard]] MediaCacheSummary media_cache_summary() const noexcept { return {}; }
    void warm_constraints() const {}

private:
    struct Impl;
    std::shared_ptr<const Impl> impl_;
    StopPolicy stop_policy_;
    ModelSamplingDefaults sampling_defaults_;
};

}  // namespace infernix::models::deepseek_v41
