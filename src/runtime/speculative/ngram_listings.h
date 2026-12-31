#pragma once

// A file read through an agent's tool usually comes back with its lines numbered, and what the model then writes (an edit's
// old and new text) copies the lines without the numbers: a copy from the prompt ends at every line. The listings without
// their numbers are copy sources of their own, never part of the prompt. Where a call's arguments are JSON, the text of a
// plain result (cat, grep, a diff) is spelled otherwise in them, a line break as `\n`: it is a source in that spelling.

#include "infernix/types.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace infernix::runtime::speculative {

// Called only for tool-result text. Recognize consecutive numbered runs, never
// rewrite target messages. Preserve code indentation after exactly one separator.
// `plain`, when given, receives the lines outside those runs, as they stand.
inline std::vector<std::string> ngram_numbered_sources(std::string_view text, std::string* plain = nullptr) {
    struct Line {
        std::uint64_t number;
        std::string_view body;
        std::string_view style;
    };

    const auto parse = [](std::string_view line) -> std::optional<Line> {
        while (!line.empty() && line.front() == ' ') { line.remove_prefix(1); }
        if (!line.empty() && line.front() == 'L') { line.remove_prefix(1); }
        std::uint64_t number = 0;
        const auto parsed    = std::from_chars(line.data(), line.data() + line.size(), number);
        if (parsed.ec != std::errc{} || parsed.ptr == line.data()) { return std::nullopt; }
        auto rest = line.substr(static_cast<std::size_t>(parsed.ptr - line.data()));
        for (std::string_view delimiter : {": ", "\t", "\xe2\x86\x92", " | ", "| "}) {
            if (rest.starts_with(delimiter)) {
                return Line{number, rest.substr(delimiter.size()), delimiter};
            }
        }
        return std::nullopt;
    };
    std::vector<std::string> sources;
    std::string run;
    std::string_view lines; // the run's lines as they stand
    std::uint64_t previous = 0;
    std::string_view style;
    std::size_t count = 0;
    const auto flush  = [&] {
        if (count >= 3) {
            sources.push_back(std::move(run));
        } else if (count != 0 && plain != nullptr) {
            plain->append(lines);
        }
        run.clear();
        lines = {};
        count = 0;
    };
    while (!text.empty()) {
        auto length        = text.find('\n');
        const bool newline = length != std::string_view::npos;
        if (!newline) { length = text.size(); }
        const auto parsed           = parse(text.substr(0, length));
        const std::string_view line = text.substr(0, length + (newline ? 1 : 0));
        if (!parsed) {
            flush();
            if (plain != nullptr) { plain->append(line); }
        } else {
            if (count != 0 && (previous == std::numeric_limits<std::uint64_t>::max() ||
                               parsed->number != previous + 1 || parsed->style != style)) {
                flush();
            }
            run.append(parsed->body);
            if (newline) { run.push_back('\n'); }
            previous = parsed->number;
            style    = parsed->style;
            lines    = count == 0 ? line : std::string_view(lines.data(), lines.size() + line.size());
            ++count;
        }
        text.remove_prefix(length + (newline ? 1 : 0));
    }
    flush();
    return sources;
}

// Extract copy sources from a completed reasoning block: consecutive runs (>= 3 lines) of numbered
// (`1. `, `1) `, `1: `) or bulleted (`- `, `* `, `• `) list items with their list prefixes stripped.
// Reasoning models frequently enumerate items in a list while thinking and then emit the same items
// unnumbered in the final answer; indexing the prefix-stripped bodies lets n-gram drafting copy
// across line boundaries without rewriting target output.
inline std::vector<std::string> ngram_reasoning_list_sources(std::string_view text) {
    struct Item {
        bool numbered = false;
        std::uint64_t number = 0;
        std::string_view style; // indentation + bullet, or delimiter for numbered items
        std::string_view body;
    };

    const auto parse = [](std::string_view line) -> std::optional<Item> {
        if (!line.empty() && line.back() == '\r') { line.remove_suffix(1); }
        std::size_t indent = 0;
        while (indent < line.size() && (line[indent] == ' ' || line[indent] == '\t')) { ++indent; }
        const std::string_view rest_raw = line.substr(indent);
        if (rest_raw.empty()) { return std::nullopt; }
        // Bulleted items: identical leading indentation + bullet marker ("- ", "* ", "• ").
        for (std::string_view marker : {"- ", "* ", "\xe2\x80\xa2 "}) {
            if (rest_raw.starts_with(marker)) {
                const std::string_view body = rest_raw.substr(marker.size());
                if (body.empty()) { return std::nullopt; }
                return Item{false, 0, line.substr(0, indent + marker.size()), body};
            }
        }
        // Consecutive numbered items: optional leading whitespace + integer + ". " / ") " / ": ".
        std::uint64_t number = 0;
        const auto parsed    = std::from_chars(rest_raw.data(), rest_raw.data() + rest_raw.size(), number);
        if (parsed.ec != std::errc{} || parsed.ptr == rest_raw.data()) { return std::nullopt; }
        const std::string_view after = rest_raw.substr(static_cast<std::size_t>(parsed.ptr - rest_raw.data()));
        for (std::string_view delimiter : {". ", ") ", ": "}) {
            if (after.starts_with(delimiter)) {
                const std::string_view body = after.substr(delimiter.size());
                if (body.empty()) { return std::nullopt; }
                return Item{true, number, delimiter, body};
            }
        }
        return std::nullopt;
    };

    std::vector<std::string> sources;
    std::string run;
    bool run_numbered      = false;
    bool pending_blank     = false;
    std::uint64_t previous = 0;
    std::string_view style;
    std::size_t count = 0;
    const auto flush  = [&] {
        if (count >= 3) { sources.push_back(std::move(run)); }
        run.clear();
        run_numbered  = false;
        pending_blank = false;
        previous      = 0;
        style         = {};
        count         = 0;
    };
    const auto is_blank_line = [](std::string_view line) noexcept {
        for (char c : line) {
            if (c != ' ' && c != '\t' && c != '\r') { return false; }
        }
        return true;
    };
    while (!text.empty()) {
        auto length        = text.find('\n');
        const bool newline = length != std::string_view::npos;
        if (!newline) { length = text.size(); }
        const std::string_view line = text.substr(0, length);
        const auto parsed = parse(line);
        if (!parsed) {
            // Tolerate a single blank line between consecutive double-spaced list items
            // (e.g. `1. a\n\n2. b\n\n3. c`), but flush on a second blank line or prose.
            if (count > 0 && !pending_blank && is_blank_line(line)) {
                pending_blank = true;
            } else {
                flush();
            }
        } else {
            const bool continues =
                count == 0 ||
                (parsed->numbered == run_numbered && parsed->style == style &&
                 (!run_numbered ||
                  (previous != std::numeric_limits<std::uint64_t>::max() && parsed->number == previous + 1)));
            if (!continues) { flush(); }
            pending_blank = false;
            run.append(parsed->body);
            if (newline) { run.push_back('\n'); }
            run_numbered = parsed->numbered;
            previous     = parsed->number;
            style        = parsed->style;
            ++count;
        }
        text.remove_prefix(length + (newline ? 1 : 0));
    }
    flush();
    return sources;
}

// How the model writes a tool call's text arguments, which the sources must spell alike.
enum class ListingText : std::uint8_t { Raw, JsonString };

// The copy sources of a conversation's tool messages: the numbered listings and, for JsonString, the rest of each result
// where its spelling differs. Tokenized by `encode(text, most)` (at most `most` tokens), at most `most` tokens in all.
template <class Encode>
[[nodiscard]] std::vector<std::vector<TokenId>> tool_listings(std::span<const ChatMessage> messages, std::size_t most,
                                                              ListingText spelling, Encode&& encode) {
    std::vector<std::vector<TokenId>> out;
    for (const ChatMessage& message : messages) {
        if (message.role != ChatRole::Tool) { continue; }
        for (const MessagePart& part : message.parts) {
            if (part.kind != MessagePartKind::Text) { continue; }
            std::string plain;
            std::vector<std::string> sources =
                ngram_numbered_sources(part.text, spelling == ListingText::JsonString ? &plain : nullptr);
            // A copy starts behind a match of some tokens: a listing's heading or a one-line answer is too short for one.
            constexpr std::size_t kPlainSource = 64;
            if (plain.size() >= kPlainSource && plain.find_first_of("\n\"\\\t") != std::string::npos) {
                sources.insert(sources.begin(), std::move(plain));
            }
            for (std::string& text : sources) {
                if (most == 0) { return out; }
                if (spelling == ListingText::JsonString) {
                    // The string's inside; bytes that are not UTF-8 have no JSON spelling to copy.
                    text = nlohmann::json(std::move(text)).dump(-1, ' ', false, nlohmann::json::error_handler_t::ignore);
                    text = text.substr(1, text.size() - 2);
                }
                std::vector<TokenId> tokens = encode(std::string_view(text), most);
                if (tokens.empty()) { continue; }
                most -= std::min(most, tokens.size());
                out.push_back(std::move(tokens));
            }
        }
    }
    return out;
}

} // namespace infernix::runtime::speculative
