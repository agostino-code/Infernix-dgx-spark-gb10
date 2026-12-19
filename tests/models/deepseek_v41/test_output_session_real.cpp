// DeepSeek-V4.1 output session (frontend/output_session.cpp): the reasoning/content channels,
// the EOS and stop-string finishes, the thinking budget's injected close, the DSML tool calls
// parsed from the content, and the preview/commit/discard protocol. The tokenizer comes from
// INFERNIX_TEST_TOKENIZER_DIR; the DSML call format is the oracle's (encoding_1214.py).
//
// Skips (77) without INFERNIX_TEST_TOKENIZER_DIR.

#include "models/deepseek_v41/frontend/output_session.h"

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

std::vector<TokenId> encode_text(const frontend::Tokenizer& tok, const std::string& text, bool added) {
    return tok.encode(text, frontend::EncodeOptions{.parse_added_tokens = added});
}

std::string text_of(const PublishedOutput& out, OutputChannel channel) {
    std::string text;
    for (const auto& delta : out) {
        if (delta.channel == channel) text += delta.text;
    }
    return text;
}

// The whole generator: feed tokens one at a time, commit each preview, accumulate the channels.
struct Run {
    std::string reasoning;
    std::string content;
    FinishReason finish = FinishReason::None;
};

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
        frontend::Tokenizer tokenizer(frontend::TokenizerResources{tok_json, cfg_json, {}});
        const TokenId eos = tokenizer.token_id("<｜end▁of▁sentence｜>");
        const TokenId think_end = tokenizer.token_id("</think>");
        if (eos != 1 || think_end < 0) {
            std::fprintf(stderr, "FAIL: the tokenizer lacks the control tokens\n");
            return 1;
        }
        int failures = 0;
        const auto check = [&](bool ok, const char* what) {
            if (!ok) {
                std::fprintf(stderr, "FAIL: %s\n", what);
                ++failures;
            }
        };
        const auto run_tokens = [&](OutputSession& session, const std::vector<TokenId>& tokens, Run& run) {
            for (const TokenId token : tokens) {
                const auto decision = session.preview_model(std::span<const TokenId>(&token, 1), 1024, FinishReason::OutputLimit);
                const PublishedOutput out = session.commit_preview();
                run.reasoning += text_of(out, OutputChannel::Reasoning);
                run.content += text_of(out, OutputChannel::Content);
                if (decision.finished()) {
                    run.finish = decision.finish_reason;
                    return;
                }
            }
        };
        // 1. Chat mode: the content stream and the EOS finish.
        {
            OutputSession::Settings s;
            s.tokenizer = std::make_shared<frontend::Tokenizer>(tokenizer);
            s.policy.token_ids = {eos};
            s.policy.include_model_defaults = true;
            s.opens_reasoning = false;
            OutputSession session(s);
            Run run;
            auto tokens = encode_text(tokenizer, "Hello world", false);
            tokens.push_back(eos);
            run_tokens(session, tokens, run);
            check(run.content == "Hello world", "chat content differs");
            check(run.reasoning.empty(), "chat reasoning is not empty");
            check(run.finish == FinishReason::StopToken, "chat does not finish on the EOS");
            check(session.reasoning_tokens() == 0, "chat reasoning token count");
        }
        // 2. Thinking mode: reasoning, </think>, content, EOS.
        {
            OutputSession::Settings s;
            s.tokenizer = std::make_shared<frontend::Tokenizer>(tokenizer);
            s.policy.token_ids = {eos};
            s.opens_reasoning = true;
            OutputSession session(s);
            Run run;
            auto tokens = encode_text(tokenizer, "Let me think.", false);
            tokens.push_back(think_end);
            const auto content = encode_text(tokenizer, "The answer is 2.", false);
            tokens.insert(tokens.end(), content.begin(), content.end());
            tokens.push_back(eos);
            run_tokens(session, tokens, run);
            check(run.reasoning == "Let me think.", "thinking reasoning differs");
            check(run.content == "The answer is 2.", "thinking content differs");
            check(run.finish == FinishReason::StopToken, "thinking does not finish on the EOS");
            check(session.reasoning_tokens() == static_cast<std::uint32_t>(encode_text(tokenizer, "Let me think.", false).size()),
                  "thinking reasoning token count");
        }
        // 3. A stop string truncates the content and finishes the turn.
        {
            OutputSession::Settings s;
            s.tokenizer = std::make_shared<frontend::Tokenizer>(tokenizer);
            s.policy.token_ids = {eos};
            s.opens_reasoning = false;
            s.policy.strings.push_back(StopString{"END", OutputChannel::Content, false});
            OutputSession session(s);
            Run run;
            auto tokens = encode_text(tokenizer, "abcENDtail", false);
            run_tokens(session, tokens, run);
            check(run.content == "abc", "the stop string did not truncate the content");
            check(run.finish == FinishReason::StopString, "the stop string did not finish the turn");
            check(session.matched_stop_string() == std::optional<std::string>("END"), "the matched stop string differs");
        }
        // 4. The DSML tool calls: the block is withheld from the content and parsed.
        {
            OutputSession::Settings s;
            s.tokenizer = std::make_shared<frontend::Tokenizer>(tokenizer);
            s.policy.token_ids = {eos};
            s.opens_reasoning = false;
            OutputSession session(s);
            Run run;
            const std::string call =
                "Let me check.\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"get_weather\">\n"
                "<｜DSML｜ parameter name=\"city\" string=\"true\">Paris</｜DSML｜ parameter>\n"
                "<｜DSML｜ parameter name=\"days\" string=\"false\">3</｜DSML｜ parameter>\n"
                "</｜DSML｜ invoke>\n<｜DSML｜ invoke name=\"other_tool\">\n"
                "<｜DSML｜ parameter name=\"flag\" string=\"false\">true</｜DSML｜ parameter>\n"
                "</｜DSML｜ invoke>\n</｜DSML｜ calls>";
            auto tokens = encode_text(tokenizer, call, true);
            tokens.push_back(eos);
            run_tokens(session, tokens, run);
            check(run.content == "Let me check.", "the DSML block leaked into the content");
            check(run.finish == FinishReason::StopToken, "the tool-call turn did not finish on the EOS");
            check(session.has_tool_calls(), "the DSML calls were not parsed");
            const auto calls = session.take_tool_calls();
            check(calls.size() == 2, "the call count differs");
            if (calls.size() == 2) {
                check(calls[0].name == "get_weather", "the first call name differs");
                check(calls[0].arguments_json == "{\"city\": \"Paris\", \"days\": 3}",
                      "the first call arguments differ");
                check(calls[1].name == "other_tool", "the second call name differs");
                check(calls[1].arguments_json == "{\"flag\": true}", "the second call arguments differ");
            }
            check(session.tool_call_parse_diagnostics().structured_call_count == 2, "the diagnostics count differs");
        }
        // 5. The thinking budget injects the close control and ends the reasoning.
        {
            OutputSession::Settings s;
            s.tokenizer = std::make_shared<frontend::Tokenizer>(tokenizer);
            s.policy.token_ids = {eos};
            s.opens_reasoning = true;
            s.thinking.budget = 3;
            s.thinking_control = std::make_shared<const std::vector<TokenId>>(std::vector<TokenId>{think_end});
            OutputSession session(s);
            const auto reasoning = encode_text(tokenizer, "one two three", false);
            check(reasoning.size() == 3, "the budget test expects three tokens");
            runtime::OutputDecision decision;
            for (std::size_t i = 0; i < reasoning.size(); ++i) {
                const TokenId token = reasoning[i];
                decision = session.preview_model(std::span<const TokenId>(&token, 1), 100, FinishReason::OutputLimit);
                (void)session.commit_preview();
            }
            check(decision.continuation == runtime::ContinuationAction::ApplyTargetControl, "the budget did not request the control");
            const auto pending = session.pending_control_tokens();
            check(pending.size() == 1 && pending[0] == think_end, "the pending control differs");
            check(session.preview_control(pending, 100).accepted_tokens == 1, "the control was not accepted");
            (void)session.commit_preview();
            check(session.thinking_stats().applied, "the thinking stats do not record the control");
            const TokenId x = encode_text(tokenizer, " done", false)[0];
            const auto after = session.preview_model(std::span<const TokenId>(&x, 1), 50, FinishReason::OutputLimit);
            const PublishedOutput out = session.commit_preview();
            check(after.finished() == false, "the content after the control finished the turn");
            check(text_of(out, OutputChannel::Content) == " done", "the content after the control differs");
        }
        // 6. preview_terminal flushes the held-back text; discard rolls the preview back.
        {
            OutputSession::Settings s;
            s.tokenizer = std::make_shared<frontend::Tokenizer>(tokenizer);
            s.policy.token_ids = {eos};
            s.opens_reasoning = false;
            OutputSession session(s);
            const auto tokens = encode_text(tokenizer, "abc", false);
            const TokenId first = tokens[0];
            const std::string first_text = tokenizer.decode(std::span<const TokenId>(&first, 1), frontend::DecodeOptions{});
            (void)session.preview_model(std::span<const TokenId>(&first, 1), 100, FinishReason::OutputLimit);
            const auto before = session.commit_preview();
            check(text_of(before, OutputChannel::Content) == first_text, "the first delta differs");
            const TokenId second = tokens[1];
            (void)session.preview_model(std::span<const TokenId>(&second, 1), 100, FinishReason::OutputLimit);
            session.discard_preview();
            const auto terminal = session.preview_terminal(FinishReason::Cancelled);
            check(terminal.accepted_tokens == 0, "the terminal accepted tokens");
            const auto flushed = session.commit_preview();
            check(text_of(flushed, OutputChannel::Content).empty(), "the discarded preview leaked into the terminal flush");
            // A held-back suffix (here a prefix of the stop string) is flushed at the terminal.
            OutputSession::Settings h;
            h.tokenizer = std::make_shared<frontend::Tokenizer>(tokenizer);
            h.policy.token_ids = {eos};
            h.opens_reasoning = false;
            h.policy.strings.push_back(StopString{"END", OutputChannel::Content, false});
            OutputSession held(h);
            const auto abc = encode_text(tokenizer, "abE", false);
            Run run;
            for (const TokenId token : abc) {
                const auto d = held.preview_model(std::span<const TokenId>(&token, 1), 100, FinishReason::OutputLimit);
                const auto out = held.commit_preview();
                run.content += text_of(out, OutputChannel::Content);
                if (d.finished()) break;
            }
            check(run.content == "ab", "the held-back content published early");
            (void)held.preview_terminal(FinishReason::Cancelled);
            const auto rest = held.commit_preview();
            check(run.content + text_of(rest, OutputChannel::Content) == "abE", "the terminal flush dropped the held suffix");
        }
        std::printf("deepseek_v41 output session: %s (%d failures)\n", failures == 0 ? "PASS" : "FAIL", failures);
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        return 1;
    }
}
