// NemoChonk frontend: the PromptInput -> Mistral V15 prompt -> token ids path over the real
// Tekken resources (INFERNIX_TEST_NEMOCHONK_TOKENIZER_DIR). The encoding itself is qualified
// byte-exact against mistral-common by test_prompt_golden; this test checks the PromptInput
// conversion, the reasoning sentinel, the stop policy, the sampling defaults and the error paths.
//
// Skips (77) without INFERNIX_TEST_NEMOCHONK_TOKENIZER_DIR.

#include "models/nemochonk/frontend/frontend.h"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>

using namespace infernix;
using namespace infernix::models::nemochonk;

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

PromptInput single_user(std::string text = "Hi") {
    PromptInput input;
    input.messages.push_back(text_message(ChatRole::User, std::move(text)));
    return input;
}

} // namespace

int main() {
    const char* directory = std::getenv("INFERNIX_TEST_NEMOCHONK_TOKENIZER_DIR");
    if (directory == nullptr || *directory == '\0') {
        std::cout << "skip: INFERNIX_TEST_NEMOCHONK_TOKENIZER_DIR is not set\n";
        return 77;
    }
    try {
        const std::filesystem::path root(directory);
        FrontendResources resources;
        const std::string tokenizer_json   = read_file(root / "tokenizer.json");
        const std::string tokenizer_config = read_file(root / "tokenizer_config.json");
        const std::string generation       = read_file(root / "generation_config.json");
        resources.tokenizer_json         = tokenizer_json;
        resources.tokenizer_config_json  = tokenizer_config;
        resources.generation_config_json = generation;
        Config config;
        config.text.vocab_size = 262144;
        parse_resources(resources, config);
        const Frontend frontend(resources, FrontendOptions{.max_context = 8192});
        int failures = 0;
        const auto check = [&](bool ok, const char* what) {
            if (!ok) {
                std::fprintf(stderr, "FAIL: %s\n", what);
                ++failures;
            }
        };

        // The default prompt: BOS, the model settings (effort high), [INST] ... [/INST].
        {
            const PreparedPrompt prompt = frontend.prepare(single_user());
            const std::string text = frontend.detokenize(prompt.token_ids());
            check(text == "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST]Hi[/INST]",
                  "default prompt differs");
            check(prompt.token_ids().front() == resources.controls.bos, "the prompt does not start with BOS");
            check(prompt.summary().prompt_tokens == prompt.token_ids().size(), "summary size");
            check(!prompt.summary().starts_in_reasoning && !prompt.summary().opens_reasoning,
                  "the Mistral prompt never starts in reasoning");
            check(frontend.count_tokens(single_user()) == prompt.token_ids().size(), "count_tokens differs");
            check(prompt.data().reusable, "a chat prompt is reusable");
            check(prompt.token_ids().size() > 0 && prompt.token_ids().back() == resources.controls.end_inst,
                  "the prompt does not end with [/INST]");
        }
        // The effort goes into the settings block; the model's accepted values are low/high/max.
        {
            PromptInput low = single_user();
            low.options.reasoning_effort = ReasoningEffort::Low;
            check(frontend.detokenize(frontend.prepare(low).token_ids()).find("\"reasoning_effort\": \"low\"") !=
                      std::string::npos,
                  "low effort is not in the settings");
            PromptInput max = single_user();
            max.options.reasoning_effort = ReasoningEffort::Max;
            check(frontend.detokenize(frontend.prepare(max).token_ids()).find("\"reasoning_effort\": \"max\"") !=
                      std::string::npos,
                  "max effort is not in the settings");
            bool threw = false;
            try {
                PromptInput medium = single_user();
                medium.options.reasoning_effort = ReasoningEffort::Medium;
                (void)frontend.prepare(medium);
            } catch (const std::invalid_argument&) { threw = true; }
            check(threw, "an unsupported reasoning effort is accepted");
        }
        // Tools at the first user message; the function member ordering and defaults follow the
        // reference; unknown members are dropped.
        {
            PromptInput input = single_user("weather?");
            input.options.tool_jsons.push_back(
                "{\"type\":\"function\",\"function\":{\"description\":\"w\",\"name\":\"get\",\"strict\":true,"
                "\"extra\":1,\"parameters\":{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\"}}}}}");
            const std::string text = frontend.detokenize(frontend.prepare(input).token_ids());
            check(text.find("[AVAILABLE_TOOLS][{\"type\": \"function\", \"function\": {\"name\": \"get\", "
                            "\"description\": \"w\", \"parameters\": {\"type\": \"object\", \"properties\": "
                            "{\"city\": {\"type\": \"string\"}}}}}][/AVAILABLE_TOOLS][MODEL_SETTINGS]") !=
                      std::string::npos,
                  "the tool block differs");
        }
        // Reasoning history: dropped by default, kept as a closed [THINK] chunk when asked for.
        {
            PromptInput input;
            input.messages.push_back(text_message(ChatRole::User, "Q1"));
            ChatMessage assistant = text_message(ChatRole::Assistant, "A1");
            assistant.reasoning_content = "a thought";
            input.messages.push_back(assistant);
            input.messages.push_back(text_message(ChatRole::User, "Q2"));
            const std::string dropped = frontend.detokenize(frontend.prepare(input).token_ids());
            check(dropped.find("a thought") == std::string::npos, "reasoning is kept by default");
            check(dropped.find("[/INST]A1</s>") != std::string::npos, "the assistant turn is not encoded");
            input.options.preserve_thinking = true;
            const std::string kept = frontend.detokenize(frontend.prepare(input).token_ids());
            check(kept.find("[/INST][THINK]a thought[/THINK]A1</s>") != std::string::npos,
                  "preserved reasoning is not a closed think chunk");
        }
        // tokenize_chat marks the assistant content and its EOS as generated, the template not.
        {
            PromptInput input = single_user("Hi");
            input.messages.push_back(text_message(ChatRole::Assistant, "Hello"));
            input.messages.push_back(text_message(ChatRole::User, "Bye"));
            const ChatTokens chat = frontend.tokenize_chat(input);
            check(chat.ids.size() == chat.generated.size(), "the generated mask length differs");
            std::size_t generated = 0;
            for (const std::uint8_t bit : chat.generated) generated += bit;
            // "Hello" is one token, "</s>" one: exactly two generated tokens in this prompt.
            check(generated == 2, "the generated mask does not mark the assistant turn");
            const std::string text = frontend.detokenize(chat.ids);
            check(text.find("[/INST]Hello</s>[INST]Bye[/INST]") != std::string::npos, "chat ids differ");
        }
        // The default stop policy and the model card's sampling defaults.
        {
            const StopPolicy& stop = frontend.default_stop_policy();
            check(stop.include_model_defaults, "the model defaults are not in the stop policy");
            check(stop.token_ids.size() == 1 && stop.token_ids.front() == resources.controls.eos,
                  "the default stop token is not EOS");
            const ModelSamplingDefaults& sampling = frontend.sampling_defaults();
            check(sampling.thinking.temperature == 1.0F && sampling.thinking.top_p == 1.0F &&
                      sampling.thinking.min_p == 0.005F,
                  "the thinking sampling defaults differ");
            check(sampling.non_thinking.temperature == sampling.thinking.temperature,
                  "the non-thinking sampling defaults differ");
        }
        // Text round-trip through the tokenizer and forced token ids.
        {
            const std::string text = "Caff\u00e8 \u2615";
            check(frontend.detokenize(frontend.tokenize_text(text)) == text, "tokenize_text round-trip");
            const PreparedPrompt prepared = frontend.prepare_tokens({1, 2, 3}, false);
            check(prepared.token_ids().size() == 3 && !prepared.data().reusable, "prepare_tokens differs");
        }
        // Inputs the format does not accept fail loudly.
        {
            bool image_threw = false;
            try {
                PromptInput input = single_user();
                MessagePart media;
                media.kind = MessagePartKind::Media;
                input.messages.front().parts.push_back(media);
                (void)frontend.prepare(input);
            } catch (const std::invalid_argument&) { image_threw = true; }
            check(image_threw, "an image part is accepted");
            bool empty_assistant_threw = false;
            try {
                PromptInput input;
                input.messages.push_back(text_message(ChatRole::User, "Hi"));
                ChatMessage assistant;
                assistant.role = ChatRole::Assistant;
                input.messages.push_back(assistant);
                (void)frontend.prepare(input);
            } catch (const std::invalid_argument&) { empty_assistant_threw = true; }
            check(empty_assistant_threw, "an empty assistant message is accepted");
        }
        std::cout << (failures == 0 ? "nemochonk frontend: ok\n" : "nemochonk frontend: FAIL\n");
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
