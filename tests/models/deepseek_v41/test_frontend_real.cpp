// DeepSeek-V4.1 frontend: the PromptInput -> DSML chat encoding -> token ids path with the
// tokenizer from the artifact's resources (INFERNIX_TEST_TOKENIZER_DIR: tokenizer.json and
// tokenizer_config.json). The DSML rendering itself is qualified byte-exact against the official
// oracle by test_prompt_golden; this test checks the PromptInput conversion (roles, parts, tool
// declarations, thinking mode, the numeric effort), the tokenization and the stop policy.
//
// Skips (77) without INFERNIX_TEST_TOKENIZER_DIR.

#include "models/deepseek_v41/frontend/frontend.h"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>

using namespace infernix;
using namespace infernix::models::deepseek_v41;

namespace {

std::string read_file(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error("cannot open " + path.string());
    std::ostringstream contents;
    contents << file.rdbuf();
    return contents.str();
}

ChatMessage text_message(ChatRole role, std::string text) {
    ChatMessage m;
    m.role = role;
    MessagePart part;
    part.kind = MessagePartKind::Text;
    part.text = std::move(text);
    m.parts.push_back(std::move(part));
    return m;
}

PromptInput single_user() {
    PromptInput input;
    input.messages.push_back(text_message(ChatRole::User, "Hi"));
    return input;
}

}  // namespace

int main() {
    const char* dir = std::getenv("INFERNIX_TEST_TOKENIZER_DIR");
    if (dir == nullptr || *dir == '\0') {
        std::printf("SKIP: INFERNIX_TEST_TOKENIZER_DIR is not set\n");
        return 77;
    }
    try {
        const std::filesystem::path root(dir);
        const std::string tok_json = read_file(root / "tokenizer.json");
        const std::string cfg_json = read_file(root / "tokenizer_config.json");
        FrontendResources resources;
        resources.tokenizer_json = tok_json;
        resources.tokenizer_config_json = cfg_json;
        Config config;
        config.text.vocab_size = 129280;
        parse_resources(resources, config);
        Frontend frontend(resources, FrontendOptions{.max_context = 8192});
        int failures = 0;
        const auto check = [&](bool ok, const char* what) {
            if (!ok) {
                std::fprintf(stderr, "FAIL: %s\n", what);
                ++failures;
            }
        };
        // Chat mode: BOS, the user token, the text, the assistant header and the thinking close.
        {
            PromptInput input = single_user();
            input.options.enable_thinking = false;
            const PreparedPrompt prompt = frontend.prepare(input);
            const std::string text = frontend.detokenize(prompt.token_ids());
            check(text == "<｜begin▁of▁sentence｜><｜User｜>Hi<｜Assistant｜></think>",
                  "chat-mode prompt differs");
            check(prompt.token_ids().front() == 0, "the prompt does not start with BOS");
            check(frontend.count_tokens(input) == prompt.token_ids().size(), "count_tokens differs");
            check(prompt.summary().prompt_tokens == prompt.token_ids().size(), "summary size");
            check(!prompt.summary().opens_reasoning, "chat mode opens reasoning");
        }
        // Thinking mode is the default: the effort line 75 and the thinking opener.
        {
            const PreparedPrompt prompt = frontend.prepare(single_user());
            const std::string text = frontend.detokenize(prompt.token_ids());
            check(text.find("Reasoning Effort: 75 (range 1-100, the higher the value, the more thorough the reasoning)\n\n") != std::string::npos,
                  "the default effort line (75) is missing");
            check(text.rfind("<｜Assistant｜><think>") != std::string::npos && text.size() > 20 &&
                      text.substr(text.size() - 24) == "<｜Assistant｜><think>",
                  "the thinking opener is missing");
            check(prompt.summary().opens_reasoning, "thinking mode does not open reasoning");
        }
        // The effort names map to the oracle's budgets; none turns thinking off.
        {
            PromptInput low = single_user();
            low.options.reasoning_effort = ReasoningEffort::Low;
            const std::string low_text = frontend.detokenize(frontend.prepare(low).token_ids());
            check(low_text.find("Reasoning Effort: 50 ") != std::string::npos, "low effort is not 50");
            PromptInput max = single_user();
            max.options.reasoning_effort = ReasoningEffort::Max;
            const std::string max_text = frontend.detokenize(frontend.prepare(max).token_ids());
            check(max_text.find("Reasoning Effort: 100 ") != std::string::npos, "max effort is not 100");
            PromptInput none = single_user();
            none.options.reasoning_effort = ReasoningEffort::None;
            const std::string none_text = frontend.detokenize(frontend.prepare(none).token_ids());
            check(none_text.find("Reasoning Effort") == std::string::npos, "none still writes an effort line");
            check(none_text.size() > 20 && none_text.compare(none_text.size() - 25, 25, "<｜Assistant｜></think>") == 0,
                  "none does not close thinking");
        }
        // Tools: the declarations render into the system message's preamble.
        {
            PromptInput input;
            input.messages.push_back(text_message(ChatRole::System, "sys"));
            input.messages.push_back(text_message(ChatRole::User, "Weather?"));
            input.options.enable_thinking = false;
            input.options.tool_jsons.push_back(
                R"({"type":"function","function":{"name":"get_weather","description":"Weather","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}})");
            const std::string text = frontend.detokenize(frontend.prepare(input).token_ids());
            check(text.find("<｜System｜>sys\n\n## Tools\n\n") == 0 ||
                      text.find("<｜System｜>sys\n\n## Tools\n\n") != std::string::npos,
                  "the tools preamble is missing");
            check(text.find("<｜DSML｜ invoke name=\"$TOOL_NAME\">") != std::string::npos,
                  "the DSML example is missing");
            check(text.find("\"name\": \"get_weather\"") != std::string::npos, "the tool name is missing");
            check(text.find("### Available Tool Schemas") != std::string::npos, "the schemas are missing");
        }
        // The raw text path and the prepared-token path.
        {
            const std::vector<TokenId> ids = frontend.tokenize_text("hello world");
            check(frontend.detokenize(ids) == "hello world", "tokenize_text round trip");
            const PreparedPrompt prompt = frontend.prepare_tokens(ids, false);
            check(prompt.data().reusable == false, "prepare_tokens identity flag");
        }
        // tokenize_chat: the assistant's span is the model's, the user's is not.
        {
            PromptInput input;
            input.messages.push_back(text_message(ChatRole::User, "question one"));
            input.messages.push_back(text_message(ChatRole::Assistant, "answer one"));
            input.messages.push_back(text_message(ChatRole::User, "question two"));
            input.options.enable_thinking = false;
            const ChatTokens tokens = frontend.tokenize_chat(input);
            std::size_t generated = 0;
            for (std::uint8_t g : tokens.generated) generated += g;
            check(generated > 0 && generated < tokens.ids.size(), "tokenize_chat generated span");
            check(tokens.generated.back() == 0, "the trailing assistant header is marked generated");
        }
        // The stop policy: the DeepSeek tokenizer's EOS (1) and no strings.
        {
            const StopPolicy& stop = frontend.default_stop_policy();
            check(stop.token_ids.size() == 1 && stop.token_ids.front() == 1, "the stop policy is not the EOS alone");
            check(stop.strings.empty(), "the default stop policy has strings");
        }
        std::printf("deepseek_v41 frontend: %s (%d failures)\n", failures == 0 ? "PASS" : "FAIL", failures);
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        return 1;
    }
}
