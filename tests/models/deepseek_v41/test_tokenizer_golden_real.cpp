// The DeepSeek-V4.1 tokenizer (frontend/tokenizer.cpp: the JoyAI byte-level split ported from
// ds4-dfm-rs crates/ds4-core/src/tok.rs and the byte-level BPE) against the reference tokenizer
// ids (generate_tokenizer_golden.py -> tests/fixtures/deepseek_v41/tokenizer_golden.json, 69
// adversarial strings: contractions, digit runs, CJK/Japanese, combining marks, zero-width and
// NBSP, emoji, full-width digits, punctuation runs, newlines/tabs, special-token spellings as
// ordinary text). Each case also round-trips through decode.
//
//   INFERNIX_TEST_TOKENIZER_DIR   a directory holding tokenizer.json and tokenizer_config.json
//                                 (generate_tokenizer_golden.py --dir writes it)
//
// The golden belongs to one tokenizer.json (its byte size is recorded); another tokenizer skips.
#include "models/deepseek_v41/frontend/tokenizer.h"

#include <nlohmann/json.hpp>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {

namespace fi = infernix::models::deepseek_v41::frontend;
using Json   = nlohmann::json;

std::string read_file(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) { throw std::runtime_error("cannot open " + path.string()); }
    std::ostringstream contents;
    contents << file.rdbuf();
    return contents.str();
}

} // namespace

int main() {
    const char* directory = std::getenv("INFERNIX_TEST_TOKENIZER_DIR");
    if (directory == nullptr || *directory == '\0') {
        std::cout << "skip: INFERNIX_TEST_TOKENIZER_DIR is not set\n";
        return 77;
    }
    try {
        const std::filesystem::path root(directory);
        const std::string tokenizer_json   = read_file(root / "tokenizer.json");
        const std::string tokenizer_config = read_file(root / "tokenizer_config.json");
        const Json golden = Json::parse(read_file(std::filesystem::path(INFERNIX_SOURCE_DIR) / "tests" /
                                                  "fixtures" / "deepseek_v41" / "tokenizer_golden.json"));
        if (golden.at("tokenizer_json_bytes").get<std::size_t>() != tokenizer_json.size()) {
            std::cout << "skip: the tokenizer.json is not the one the golden ids were made with\n";
            return 77;
        }
        const fi::Tokenizer tokenizer({.tokenizer_json         = tokenizer_json,
                                       .tokenizer_config_json  = tokenizer_config,
                                       .generation_config_json = {}});
        int failures = 0;
        std::size_t compared = 0;
        for (const Json& item : golden.at("cases")) {
            const std::string text          = item.at("text").get<std::string>();
            const std::vector<int> expected = item.at("ids").get<std::vector<int>>();
            const std::vector<int> actual =
                tokenizer.encode(text, fi::EncodeOptions{.parse_added_tokens = false});
            ++compared;
            if (actual != expected) {
                if (!failures) {
                    std::cerr << "FAIL: ids differ for " << Json(text).dump() << "\n  expected "
                              << Json(expected).dump() << "\n  actual   " << Json(actual).dump() << '\n';
                }
                ++failures;
                continue;
            }
            const std::string decoded = tokenizer.decode(actual, fi::DecodeOptions{});
            if (decoded != text) {
                if (!failures) {
                    std::cerr << "FAIL: decode differs for " << Json(text).dump() << "\n  decoded "
                              << Json(decoded).dump() << '\n';
                }
                ++failures;
            }
        }
        std::cout << "deepseek_v41 tokenizer: " << compared << " strings compared, " << failures
                  << " differ\n";
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
