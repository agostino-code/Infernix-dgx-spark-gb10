// The DeepSeek-V4.1 DSML prompt renderer (frontend/prompt.cpp) against the official encoding
// oracle goldens (generate_prompt_golden.py -> tests/fixtures/deepseek_v41/prompt_golden.json,
// 21 cases: plain chat, thinking modes with the pre-last-user reasoning drop, reasoning effort,
// the tools preamble, DSML tool calls and arguments, tool-result ordering, mid-conversation
// system messages, latest_reminder, task tokens, wo_eos, consecutive assistants, content
// blocks, grounding markers, no BOS).
//
// With INFERNIX_TEST_TOKENIZER_DIR set, each prompt also tokenizes (tokenize_prompt: control
// spans to their token ids, ordinary text plain) and decodes back to the prompt bytes.
#include "models/deepseek_v41/frontend/prompt.h"

#include <nlohmann/json.hpp>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>

namespace {

namespace fi = infernix::models::deepseek_v41::frontend;
using Json   = fi::Json;

std::string read_file(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) { throw std::runtime_error("cannot open " + path.string()); }
    std::ostringstream contents;
    contents << file.rdbuf();
    return contents.str();
}

} // namespace

int main() {
    try {
        const Json golden = Json::parse(read_file(std::filesystem::path(INFERNIX_SOURCE_DIR) / "tests" /
                                                  "fixtures" / "deepseek_v41" / "prompt_golden.json"));
        const char* tokenizer_dir = std::getenv("INFERNIX_TEST_TOKENIZER_DIR");
        std::shared_ptr<fi::Tokenizer> tokenizer;
        if (tokenizer_dir != nullptr && *tokenizer_dir != '\0') {
            const std::filesystem::path root(tokenizer_dir);
            tokenizer = std::make_shared<fi::Tokenizer>(fi::TokenizerResources{
                read_file(root / "tokenizer.json"), read_file(root / "tokenizer_config.json"), {}});
        }
        int failures = 0;
        int compared = 0;
        int tokenized = 0;
        for (const Json& item : golden.at("cases")) {
            ++compared;
            fi::ChatEncodingOptions options;
            if (item.contains("thinking_mode")) {
                options.thinking_mode = item.at("thinking_mode").get<std::string>();
            }
            if (item.contains("drop_thinking")) {
                options.drop_thinking = item.at("drop_thinking").get<bool>();
            }
            if (item.contains("add_default_bos_token")) {
                options.add_default_bos_token = item.at("add_default_bos_token").get<bool>();
            }
            if (item.contains("reasoning_effort") && !item.at("reasoning_effort").is_null()) {
                options.reasoning_effort = item.at("reasoning_effort").get<int>();
            }
            const fi::ChatEncoding encoded = fi::encode_chat(item.at("messages"), options);
            const std::string expected = item.at("prompt").get<std::string>();
            if (encoded.prompt.text != expected) {
                if (!failures) {
                    const auto at = encoded.prompt.text.find_first_not_of(expected);
                    const auto pos = (at == std::string::npos) ? expected.size() : at;
                    std::cerr << "FAIL: prompt differs in case " << item.at("name").get<std::string>()
                              << " at byte " << pos << "\n  expected: "
                              << Json(expected.substr(pos, 120)).dump() << "\n  actual:   "
                              << Json(encoded.prompt.text.substr(pos, 120)).dump() << '\n';
                }
                ++failures;
                continue;
            }
            if (tokenizer) {
                const std::vector<int> ids = fi::tokenize_prompt(encoded.prompt, *tokenizer);
                const std::string back = tokenizer->decode(ids, fi::DecodeOptions{});
                ++tokenized;
                if (back != expected) {
                    if (!failures) {
                        std::cerr << "FAIL: decoded ids differ in case "
                                  << item.at("name").get<std::string>() << '\n';
                    }
                    ++failures;
                }
            }
        }
        std::cout << "deepseek_v41 prompt: " << compared << " cases compared, " << failures
                  << " differ";
        if (tokenizer) { std::cout << " (" << tokenized << " tokenized)"; }
        std::cout << '\n';
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
