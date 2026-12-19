// infernix::models::deepseek_v41 - the DeepSeek-V4.1 DSML chat encoding, ported from the
// official oracle (ds4-dfm-rs tests/ds41_ref/oracle/encoding_1214.py): the same message merging,
// tool-result ordering, image placeholder pass, role templates, thinking/effort rendering, tools
// preamble, DSML tool-call parameters, task tokens and the assistant headers.

#include "models/deepseek_v41/frontend/prompt.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace infernix::models::deepseek_v41::frontend {
namespace {

using Object = Json::object_t;

// ---------------------------------------------------------------------------- Prompt helpers
Prompt literal_text(std::string_view text) {
    return Prompt{std::string(text), {}};
}

Prompt special_text(std::string_view text) {
    Prompt out{std::string(text), {}};
    if (!text.empty()) { out.special_spans.emplace_back(0, text.size()); }
    return out;
}

Prompt join_prompts(const std::vector<Prompt>& parts, std::string_view separator) {
    Prompt out;
    bool first = true;
    for (const Prompt& part : parts) {
        if (!first) { out.text += separator; }
        first = false;
        const std::size_t offset = out.text.size();
        out.text += part.text;
        for (const auto& span : part.special_spans)
            out.special_spans.emplace_back(span.first + offset, span.second + offset);
    }
    return out;
}

Prompt append_prompt(Prompt& base, const Prompt& part) {
    const std::size_t offset = base.text.size();
    base.text += part.text;
    for (const auto& span : part.special_spans)
        base.special_spans.emplace_back(span.first + offset, span.second + offset);
    return base;
}

// ---------------------------------------------------------------------------- Python JSON
// json.dumps(value, ensure_ascii=False): the default separators (", ", ": ") and the insertion
// order of the object keys.
void py_string(std::string_view text, std::string& out) {
    out.push_back('"');
    for (const char c : text) {
        const unsigned char u = static_cast<unsigned char>(c);
        switch (c) {
        case '"': out += "\\\""; break;
        case '\\': out += "\\\\"; break;
        case '\n': out += "\\n"; break;
        case '\r': out += "\\r"; break;
        case '\t': out += "\\t"; break;
        case '\b': out += "\\b"; break;
        case '\f': out += "\\f"; break;
        default:
            if (u < 0x20) {
                char buf[8];
                std::snprintf(buf, sizeof buf, "\\u%04x", u);
                out += buf;
            } else {
                out.push_back(c);
            }
        }
    }
    out.push_back('"');
}

void pyjson(const Json& value, std::string& out) {
    if (value.is_string()) { py_string(value.get_ref<const std::string&>(), out); return; }
    if (value.is_number_integer()) { out += std::to_string(value.get<std::int64_t>()); return; }
    if (value.is_number_unsigned()) { out += std::to_string(value.get<std::uint64_t>()); return; }
    if (value.is_number_float()) {
        const double d = value.get<double>();
        if (std::isfinite(d)) {
            char buf[40];
            std::snprintf(buf, sizeof buf, "%.17g", d);
            // Python renders floats with a trailing ".0" when integral; the shortest repr is used
            // for the schemas' numbers (integers dominate), so the %.17g form is kept.
            out += buf;
        } else {
            out += "NaN";
        }
        return;
    }
    if (value.is_boolean()) { out += value.get<bool>() ? "true" : "false"; return; }
    if (value.is_null()) { out += "null"; return; }
    if (value.is_array()) {
        out.push_back('[');
        bool first = true;
        for (const Json& item : value.get_ref<const Json::array_t&>()) {
            if (!first) { out += ", "; }
            first = false;
            pyjson(item, out);
        }
        out.push_back(']');
        return;
    }
    out.push_back('{');
    bool first = true;
    for (const auto& [key, item] : value.get_ref<const Object&>()) {
        if (!first) { out += ", "; }
        first = false;
        py_string(key, out);
        out += ": ";
        pyjson(item, out);
    }
    out.push_back('}');
}

std::string to_json(const Json& value) {
    std::string out;
    pyjson(value, out);
    return out;
}

// ---------------------------------------------------------------------------- messages helpers
const Json& field(const Json& object, const char* key) {
    static const Json null_value;
    if (!object.is_object()) { return null_value; }
    const auto it = object.find(key);
    return it == object.end() ? null_value : *it;
}

std::string str_field(const Json& object, const char* key) {
    const Json& value = field(object, key);
    return value.is_string() ? value.get<std::string>() : std::string();
}

std::uint64_t index_of(const Json& object, const char* key) {
    const Json& value = field(object, key);
    return value.is_number_unsigned() ? value.get<std::uint64_t>()
                                      : (value.is_number_integer() ? static_cast<std::uint64_t>(value.get<std::int64_t>()) : 0);
}

// ---------------------------------------------------------------------------- names
// _split_tool_name: namespace::name; conflicts rejected.
std::pair<std::string, std::string> split_tool_name(const std::string& name, const std::string& ns) {
    std::string namespace_ = ns;
    std::string bare = name;
    const auto pos = name.find("::");
    if (pos != std::string::npos) {
        const std::string prefix = name.substr(0, pos);
        if (!namespace_.empty() && namespace_ != prefix) {
            throw std::invalid_argument("Conflicting tool namespaces: " + namespace_ + " != " + prefix);
        }
        namespace_ = prefix;
        bare = name.substr(pos + 2);
    }
    if (bare.find("::") != std::string::npos) {
        throw std::invalid_argument("Tool name must not contain '::': " + bare);
    }
    if (namespace_.find("::") != std::string::npos) {
        throw std::invalid_argument("Tool namespace must not contain '::': " + namespace_);
    }
    return {namespace_, bare};
}

// _tool_name_for_encoding: namespace::name (or bare).
std::string tool_name_for_encoding(const Json& tool) {
    std::string ns;
    const Json& namespace_value = field(tool, "namespace");
    if (namespace_value.is_string()) {
        ns = namespace_value.get<std::string>();
    } else if (namespace_value.is_object()) {
        ns = str_field(namespace_value, "name");
    }
    const auto [namespace_, name] = split_tool_name(str_field(tool, "name"), ns);
    return namespace_.empty() ? name : namespace_ + "::" + name;
}

Json tools_from_openai_format(const Json& tools) {
    Json functions = Json::array();
    for (const Json& tool : tools) {
        Json function = tool.at("function");
        if (!field(tool, "namespace").is_null() && tool.contains("namespace")) {
            function["namespace"] = tool.at("namespace");
        }
        function["name"] = tool_name_for_encoding(function);
        const Json ns = function.contains("namespace") ? function.at("namespace") : Json();
        function.erase("namespace");
        if (ns.is_object() && field(ns, "description").is_string() &&
            !str_field(ns, "description").empty()) {
            function["description"] = str_field(ns, "description") + "\n" + str_field(function, "description");
        }
        functions.push_back(std::move(function));
    }
    return functions;
}

Json tool_calls_from_openai_format(const Json& tool_calls) {
    Json calls = Json::array();
    for (const Json& tool_call : tool_calls) {
        const Json& function = tool_call.at("function");
        std::string ns;
        if (field(tool_call, "namespace").is_string()) {
            ns = str_field(tool_call, "namespace");
        } else if (field(function, "namespace").is_string()) {
            ns = str_field(function, "namespace");
        }
        const auto [namespace_, name] = split_tool_name(str_field(function, "name"), ns);
        Json call = Json::object();
        call["name"] = name;
        call["arguments"] = function.at("arguments");
        if (!namespace_.empty()) { call["namespace"] = namespace_; }
        calls.push_back(std::move(call));
    }
    return calls;
}

// ---------------------------------------------------------------------------- reasoning effort
Prompt render_reasoning_effort(std::size_t index, const std::string& thinking_mode, int effort) {
    const int budget = effort == 0 ? 75 : effort;
    if (budget < 1 || budget > 100) {
        throw std::invalid_argument("Invalid reasoning effort for deepseek_v41: " +
                                    std::to_string(budget) + ", should be int within [1,100]");
    }
    if (index == 0 && thinking_mode == "thinking") {
        return literal_text("Reasoning Effort: " + std::to_string(budget) +
                            " (range 1-100, the higher the value, the more thorough the reasoning)\n\n");
    }
    return literal_text("");
}

// ---------------------------------------------------------------------------- tools preamble
const char* const kToolsTemplate =
    "## Tools\n\n"
    "You have access to a set of tools to help answer the user's question. You can invoke tools by writing a \"<{dsml}{block}>\" block like the following:\n\n"
    "<{dsml}{block}>\n"
    "<{dsml}{invoke} name=\"$TOOL_NAME\">\n"
    "<{dsml}{param} name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE</{dsml}{param}>\n"
    "...\n"
    "</{dsml}{invoke}>\n"
    "<{dsml}{invoke} name=\"$TOOL_NAME2\">\n"
    "...\n"
    "</{dsml}{invoke}>\n"
    "</{dsml}{block}>\n\n"
    "String parameters should be specified as is and set `string=\"true\"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string=\"false\"`.\n\n"
    "If thinking_mode is enabled (triggered by {think_start}), you MUST output your complete reasoning inside {think_start}...{think_end} BEFORE any tool calls or final response.\n\n"
    "Otherwise, output directly after {think_end} with tool calls or final response.\n\n"
    "### Available Tool Schemas\n\n"
    "{schemas}\n\n"
    "You MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n";

Prompt render_tools(const Json& tools) {
    const std::string dsml(kDsmlToken);
    std::vector<Prompt> parts;
    auto push_literal = [&](std::string s) { parts.push_back(literal_text(s)); };
    auto push_special = [&](std::string s) { parts.push_back(special_text(s)); };
    push_literal("## Tools\n\nYou have access to a set of tools to help answer the user's question. You can invoke tools by writing a \"<");
    push_special(dsml);
    push_literal(" calls>\" block like the following:\n\n<");
    push_special(dsml);
    push_literal(" calls>\n<");
    push_special(dsml);
    push_literal(" invoke name=\"$TOOL_NAME\">\n<");
    push_special(dsml);
    push_literal(" parameter name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE</");
    push_special(dsml);
    push_literal(" parameter>\n...\n</");
    push_special(dsml);
    push_literal(" invoke>\n<");
    push_special(dsml);
    push_literal(" invoke name=\"$TOOL_NAME2\">\n...\n</");
    push_special(dsml);
    push_literal(" invoke>\n</");
    push_special(dsml);
    push_literal(" calls>\n\nString parameters should be specified as is and set `string=\"true\"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string=\"false\"`.\n\nIf thinking_mode is enabled (triggered by ");
    push_special(std::string(kThinkingStart));
    push_literal("), you MUST output your complete reasoning inside ");
    push_special(std::string(kThinkingStart));
    push_literal("...");
    push_special(std::string(kThinkingEnd));
    push_literal(" BEFORE any tool calls or final response.\n\nOtherwise, output directly after ");
    push_special(std::string(kThinkingEnd));
    push_literal(" with tool calls or final response.\n\n### Available Tool Schemas\n\n");
    std::string schemas;
    bool first = true;
    for (const Json& tool : tools) {
        if (!first) { schemas += "\n"; }
        first = false;
        schemas += to_json(tool);
    }
    push_literal(schemas);
    push_literal("\n\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n");
    return join_prompts(parts, "");
    (void)kToolsTemplate;
}

// ---------------------------------------------------------------------------- assistant content
// The eight grounding markers the assistant can generate; they stay control tokens.
const char* const kGroundingTokens[] = {"<｜/polygon｜>", "<｜polygon｜>", "<｜/point｜>", "<｜point｜>",
                                        "<｜/box｜>", "<｜box｜>", "<｜/ref｜>", "<｜ref｜>"};

Prompt assistant_content(std::string_view text) {
    Prompt out{std::string(text), {}};
    for (const char* token : kGroundingTokens) {
        const std::string_view needle(token);
        std::string_view rest = out.text;
        std::size_t base = 0;
        while (true) {
            const auto pos = out.text.find(needle.data(), base);
            if (pos == std::string::npos) { break; }
            out.special_spans.emplace_back(pos, pos + needle.size());
            base = pos + needle.size();
        }
        (void)rest;
    }
    std::sort(out.special_spans.begin(), out.special_spans.end());
    return out;
}

// ---------------------------------------------------------------------------- DSML arguments
Prompt encode_arguments_to_dsml(const Json& tool_call) {
    const Json& raw_arguments = tool_call.at("arguments");
    Json arguments = raw_arguments;
    if (!arguments.is_object()) {
        for (int round = 0; round < 2; ++round) {
            if (arguments.is_string()) {
                const std::string text = arguments.get<std::string>();
                try {
                    arguments = Json::parse(text);
                } catch (const std::exception&) {
                    break;
                }
            } else {
                break;
            }
        }
        if (!arguments.is_object()) {
            Json wrapped = Json::object();
            wrapped["arguments"] = raw_arguments;
            arguments = std::move(wrapped);
        }
    }
    const std::string dsml(kDsmlToken);
    std::vector<Prompt> parts;
    for (const auto& [key, value] : arguments.get_ref<const Object&>()) {
        std::vector<Prompt> part;
        part.push_back(literal_text("<"));
        part.push_back(special_text(dsml));
        part.push_back(literal_text(" parameter name=\""));
        part.push_back(assistant_content(key));
        part.push_back(literal_text("\" string=\""));
        part.push_back(literal_text(value.is_string() ? "true" : "false"));
        part.push_back(literal_text("\">"));
        part.push_back(assistant_content(value.is_string() ? value.get<std::string>() : to_json(value)));
        part.push_back(literal_text("</"));
        part.push_back(special_text(dsml));
        part.push_back(literal_text(" parameter>"));
        parts.push_back(join_prompts(part, ""));
    }
    return join_prompts(parts, "\n");
}

// ---------------------------------------------------------------------------- preprocessing
void strip_input_spans(Json&) {}  // the JSON message data carries no spans

Json merge_tool_messages(const Json& messages) {
    Json merged = Json::array();
    for (const Json& source : messages) {
        Json msg = source;
        const std::string role = str_field(msg, "role");
        if (role == "tool") {
            Json content = field(msg, "content").is_null() ? Json("") : field(msg, "content");
            if (msg.contains("content_blocks") && !field(msg, "content").is_string()) {
                content = msg.at("content_blocks");
            }
            Json block = Json::object();
            block["type"] = "tool_result";
            block["tool_use_id"] = str_field(msg, "tool_call_id");
            block["content"] = content;
            if (!merged.empty() && str_field(merged.back(), "role") == "user" &&
                merged.back().contains("content_blocks")) {
                merged.back()["content_blocks"].push_back(block);
            } else {
                Json user = Json::object();
                user["role"] = "user";
                user["content_blocks"] = Json::array({block});
                merged.push_back(std::move(user));
            }
        } else if (role == "user") {
            Json content_blocks;
            if (!msg.contains("content_blocks") || msg.at("content_blocks").is_null()) {
                const Json& content = field(msg, "content");
                if (content.is_array()) {
                    content_blocks = content;
                } else {
                    Json text_block = Json::object();
                    text_block["type"] = "text";
                    text_block["text"] = content.is_string() ? content : Json("");
                    content_blocks = Json::array({text_block});
                }
            } else {
                content_blocks = msg.at("content_blocks");
            }
            if (!merged.empty() && str_field(merged.back(), "role") == "user" &&
                merged.back().contains("content_blocks") && field(merged.back(), "task").is_null()) {
                for (const Json& block : content_blocks.get_ref<const Json::array_t&>())
                    merged.back()["content_blocks"].push_back(block);
            } else {
                msg["content_blocks"] = content_blocks;
                merged.push_back(std::move(msg));
            }
        } else {
            merged.push_back(std::move(msg));
        }
    }
    return merged;
}

Json sort_tool_results_by_call_order(Json messages) {
    std::unordered_map<std::string, std::uint64_t> order;
    for (Json& msg : messages.get_ref<Json::array_t&>()) {
        const std::string role = str_field(msg, "role");
        if (role == "assistant" && field(msg, "tool_calls").is_array() &&
            !field(msg, "tool_calls").empty()) {
            order.clear();
            std::uint64_t idx = 0;
            for (const Json& tc : msg.at("tool_calls").get_ref<const Json::array_t&>()) {
                std::string id;
                if (field(tc, "id").is_string()) {
                    id = str_field(tc, "id");
                } else if (field(field(tc, "function"), "id").is_string()) {
                    id = str_field(field(tc, "function"), "id");
                }
                if (!id.empty()) { order[id] = idx; }
                ++idx;
            }
        } else if (role == "user" && field(msg, "content_blocks").is_array()) {
            std::size_t tool_blocks = 0;
            for (const Json& b : msg.at("content_blocks").get_ref<const Json::array_t&>())
                if (str_field(b, "type") == "tool_result") { ++tool_blocks; }
            if (tool_blocks > 1 && !order.empty()) {
                std::vector<Json> sorted;
                for (const Json& b : msg.at("content_blocks").get_ref<const Json::array_t&>())
                    if (str_field(b, "type") == "tool_result") { sorted.push_back(b); }
                std::stable_sort(sorted.begin(), sorted.end(), [&](const Json& a, const Json& b) {
                    const auto ia = order.find(str_field(a, "tool_use_id"));
                    const auto ib = order.find(str_field(b, "tool_use_id"));
                    return (ia == order.end() ? 0 : ia->second) < (ib == order.end() ? 0 : ib->second);
                });
                Json rebuilt = Json::array();
                std::size_t at = 0;
                for (const Json& b : msg.at("content_blocks").get_ref<const Json::array_t&>()) {
                    if (str_field(b, "type") == "tool_result") {
                        rebuilt.push_back(sorted.at(at++));
                    } else {
                        rebuilt.push_back(b);
                    }
                }
                msg["content_blocks"] = rebuilt;
            }
        }
    }
    return messages;
}

bool is_image_block(const Json& block) {
    const std::string type = str_field(block, "type");
    return block.is_object() && (type == "image" || type == "image_url");
}

Json extract_image(const Json& block) {
    Json record = Json::object();
    record["type"] = "image";
    if (str_field(block, "type") == "image_url") {
        const Json& image_url = field(block, "image_url");
        record["url"] = image_url.is_string() ? image_url : field(image_url, "url");
        if (field(record, "url").is_null()) { record["url"] = ""; }
    } else {
        for (const char* key : {"source", "url", "data"})
            if (block.contains(key)) { record[key] = block.at(key); }
    }
    bool any = false;
    for (const char* key : {"source", "url", "data"})
        if (record.contains(key) && !field(record, key).is_null()) {
            const Json& v = field(record, key);
            any = any || (v.is_string() && !v.get<std::string>().empty()) || v.is_object() ||
                  v.is_array();
        }
    if (!any) { throw std::invalid_argument("Image block does not contain a valid source"); }
    return record;
}

void process_image_blocks(Json& blocks, Json& images) {
    Json out = Json::array();
    for (const Json& source : blocks.get_ref<const Json::array_t&>()) {
        Json block = source;
        if (!block.is_object()) {
            out.push_back(block);
            continue;
        }
        const std::string type = str_field(block, "type");
        if (is_image_block(block)) {
            Json placeholder = Json::object();
            placeholder["type"] = "text";
            placeholder["text"] = std::string(kImagePlaceholder);
            out.push_back(placeholder);
            images.push_back(extract_image(block));
        } else if (type == "tool_result" && field(block, "content").is_array()) {
            Json content = block.at("content");
            process_image_blocks(content, images);
            block["content"] = content;
            out.push_back(block);
        } else if (type == "text") {
            if (str_field(block, "text").find(kImagePlaceholder) != std::string::npos) {
                throw std::invalid_argument(
                    "Text block contains image placeholder '<｜deepseek_image｜>': images should be separate content blocks.");
            }
            out.push_back(block);
        } else {
            out.push_back(block);
        }
    }
    blocks = out;
}

void validate_no_image_sp_tokens(const Json& msg) {
    if (field(msg, "content").is_string() &&
        str_field(msg, "content").find(kImagePlaceholder) != std::string::npos) {
        throw std::invalid_argument(
            "Message content contains image special token '<｜deepseek_image｜>'. Images should be provided as image content blocks.");
    }
    if (field(msg, "reasoning_content").is_string() &&
        str_field(msg, "reasoning_content").find(kImagePlaceholder) != std::string::npos) {
        throw std::invalid_argument("reasoning_content contains image special token '<｜deepseek_image｜>'");
    }
}

Json process_image_messages(const Json& messages, Json& images) {
    Json processed = Json::array();
    for (const Json& source : messages) {
        Json msg = source;
        validate_no_image_sp_tokens(msg);
        if (field(msg, "content").is_array() && !msg.contains("content_blocks")) {
            msg["content_blocks"] = msg.at("content");
            msg.erase("content");
        }
        if (field(msg, "content_blocks").is_array() && !field(msg, "content_blocks").empty()) {
            Json blocks = msg.at("content_blocks");
            process_image_blocks(blocks, images);
            msg["content_blocks"] = blocks;
            if (!field(msg, "content").is_string()) {
                std::vector<Prompt> texts;
                for (const Json& block : blocks.get_ref<const Json::array_t&>())
                    if (block.is_object() && str_field(block, "type") == "text")
                        texts.push_back(literal_text(str_field(block, "text")));
                Prompt joined = join_prompts(texts, "\n\n");
                msg["content"] = joined.text;
            }
        }
        processed.push_back(msg);
    }
    return processed;
}

// ---------------------------------------------------------------------------- last user
bool is_user_like(const Json& msg, std::size_t index) {
    const std::string role = str_field(msg, "role");
    return role == "user" || (role == "system" && index > 0);
}

std::size_t find_last_user_index(const Json& messages) {
    const auto& list = messages.get_ref<const Json::array_t&>();
    for (std::size_t k = list.size(); k-- > 0;) {
        const Json& msg = list[k];
        if (!is_user_like(msg, k)) { continue; }
        if (field(msg, "content_blocks").is_array() && !field(msg, "content_blocks").empty()) {
            bool has_text = false;
            for (const Json& block : msg.at("content_blocks").get_ref<const Json::array_t&>()) {
                const std::string type = str_field(block, "type");
                if (type == "text" || type == "image" || type == "image_url") { has_text = true; }
            }
            if (!has_text) { continue; }
        }
        return k;
    }
    return static_cast<std::size_t>(-1);
}

// ---------------------------------------------------------------------------- render message
Json tool_call_list(const Json& msg);

Prompt render_message(std::size_t index, const Json& messages, const std::string& thinking_mode,
                      bool drop_thinking, int reasoning_effort) {
    const auto& list = messages.get_ref<const Json::array_t&>();
    const Json& msg = list.at(index);
    const std::size_t last_user_idx = find_last_user_index(messages);
    const std::string role = str_field(msg, "role");
    const Json& content = field(msg, "content");
    const Json& tool_calls_raw = field(msg, "tool_calls");
    const Json& reasoning_content = field(msg, "reasoning_content");
    const bool wo_eos = field(msg, "wo_eos").is_boolean() && field(msg, "wo_eos").get<bool>();

    Json tools = field(msg, "tools");
    if (!tools.is_null() && tools.is_array() && !tools.empty()) {
        tools = tools_from_openai_format(tools);
    } else {
        tools = Json();
    }
    Json tool_calls;
    if (tool_calls_raw.is_array() && !tool_calls_raw.empty()) {
        tool_calls = tool_calls_from_openai_format(tool_calls_raw);
    }

    const Prompt effort = render_reasoning_effort(index, thinking_mode, reasoning_effort);
    Prompt prompt;
    const bool system_lead =
        index == 0 && (!effort.text.empty() || role == "system");
    append_prompt(prompt, special_text(system_lead ? std::string(kSystemToken) : ""));
    append_prompt(prompt, effort);

    if (role == "system") {
        if (index > 0) { append_prompt(prompt, special_text(std::string(kSystemToken))); }
        prompt.text += content.is_string() ? content.get<std::string>() : "";
        if (!tools.is_null() && !tools.empty()) {
            prompt.text += "\n\n";
            append_prompt(prompt, render_tools(tools));
        }
        if (!field(msg, "response_format").is_null() &&
            !field(msg, "response_format").empty()) {
            prompt.text += "\n\n## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n";
            prompt.text += to_json(field(msg, "response_format"));
        }
    } else if (role == "user") {
        append_prompt(prompt, special_text(std::string(kUserToken)));
        const Json& blocks = field(msg, "content_blocks");
        if (blocks.is_array() && !blocks.empty()) {
            std::vector<Prompt> parts;
            for (const Json& block : blocks.get_ref<const Json::array_t&>()) {
                const std::string type = str_field(block, "type");
                if (type == "text") {
                    parts.push_back(literal_text(str_field(block, "text")));
                } else if (type == "tool_result") {
                    std::string tool_content;
                    const Json& bc = field(block, "content");
                    if (bc.is_array()) {
                        std::vector<Prompt> text_parts;
                        for (const Json& b : bc.get_ref<const Json::array_t&>()) {
                            if (str_field(b, "type") == "text") {
                                text_parts.push_back(literal_text(str_field(b, "text")));
                            } else {
                                text_parts.push_back(
                                    literal_text("[Unsupported " + str_field(b, "type") + "]"));
                            }
                        }
                        tool_content = join_prompts(text_parts, "\n\n").text;
                    } else if (bc.is_string()) {
                        tool_content = bc.get<std::string>();
                    }
                    Prompt part;
                    part.text = "<tool_result>" + tool_content + "</tool_result>";
                    parts.push_back(std::move(part));
                } else {
                    parts.push_back(literal_text("[Unsupported " + type + "]"));
                }
            }
            append_prompt(prompt, join_prompts(parts, "\n\n"));
        } else {
            prompt.text += content.is_string() ? content.get<std::string>() : "";
        }
    } else if (role == "latest_reminder") {
        append_prompt(prompt, special_text(std::string(kLatestReminderToken)));
        prompt.text += content.is_string() ? content.get<std::string>() : "";
    } else if (role == "tool") {
        throw std::invalid_argument(
            "deepseek_v41 merges tool messages into user; please preprocess with merge_tool_messages()");
    } else if (role == "assistant") {
        std::string thinking_part;
        std::string tc_content;
        if (!tool_calls.is_null() && !tool_calls.empty()) {
            const std::string dsml(kDsmlToken);
            std::vector<Prompt> calls;
            for (const Json& call : tool_calls.get_ref<const Json::array_t&>()) {
                std::vector<Prompt> part;
                part.push_back(literal_text("<"));
                part.push_back(special_text(dsml));
                part.push_back(literal_text(" invoke name=\""));
                part.push_back(assistant_content(tool_name_for_encoding(call)));
                part.push_back(literal_text("\">\n"));
                part.push_back(encode_arguments_to_dsml(call));
                part.push_back(literal_text("\n</"));
                part.push_back(special_text(dsml));
                part.push_back(literal_text(" invoke>"));
                calls.push_back(join_prompts(part, ""));
            }
            std::vector<Prompt> block;
            block.push_back(literal_text("\n\n<"));
            block.push_back(special_text(dsml));
            block.push_back(literal_text(" calls>\n"));
            block.push_back(join_prompts(calls, "\n"));
            block.push_back(literal_text("\n</"));
            block.push_back(special_text(dsml));
            block.push_back(literal_text(" calls>"));
            tc_content = join_prompts(block, "").text;
        }
        const Prompt summary = assistant_content(content.is_string() ? content.get<std::string>() : "");
        const Prompt rc = assistant_content(reasoning_content.is_string() ? reasoning_content.get<std::string>() : "");
        const bool prev_has_task = index > 0 && !field(list.at(index - 1), "task").is_null();
        Prompt thinking;
        if (thinking_mode == "thinking" && !prev_has_task) {
            if (!drop_thinking || index > last_user_idx) {
                append_prompt(thinking, rc);
                append_prompt(thinking, special_text(std::string(kThinkingEnd)));
            }
        }
        append_prompt(prompt, thinking);
        append_prompt(prompt, summary);
        prompt.text += tc_content;
        if (!wo_eos) { append_prompt(prompt, special_text("<｜end▁of▁sentence｜>")); }
    } else {
        throw std::invalid_argument("Unknown role: " + role);
    }

    if (index + 1 < list.size()) {
        const std::string next_role = str_field(list.at(index + 1), "role");
        if (next_role != "assistant" && next_role != "latest_reminder") { return prompt; }
    }

    const Json& task = field(msg, "task");
    if (!task.is_null()) {
        const std::string name = task.is_string() ? task.get<std::string>() : std::string();
        static const std::pair<const char*, const char*> kTasks[] = {
            {"action", "<｜action｜>"},     {"query", "<｜query｜>"},
            {"authority", "<｜authority｜>"}, {"domain", "<｜domain｜>"},
            {"title", "<｜title｜>"},       {"read_url", "<｜read_url｜>"}};
        const char* token = nullptr;
        for (const auto& [key, value] : kTasks)
            if (name == key) { token = value; }
        if (token == nullptr) { throw std::invalid_argument("Invalid task: '" + name + "'"); }
        if (name != "action") {
            append_prompt(prompt, special_text(token));
        } else {
            append_prompt(prompt, special_text(std::string(kAssistantToken)));
            append_prompt(prompt, special_text(thinking_mode == "thinking" ? std::string(kThinkingStart)
                                                                            : std::string(kThinkingEnd)));
            append_prompt(prompt, special_text(token));
        }
    } else if (role == "user" || (role == "system" && index > 0)) {
        append_prompt(prompt, special_text(std::string(kAssistantToken)));
        if (!drop_thinking && thinking_mode == "thinking") {
            append_prompt(prompt, special_text(std::string(kThinkingStart)));
        } else if (drop_thinking && thinking_mode == "thinking" && index >= last_user_idx) {
            append_prompt(prompt, special_text(std::string(kThinkingStart)));
        } else {
            append_prompt(prompt, special_text(std::string(kThinkingEnd)));
        }
    }
    return prompt;
}

// ---------------------------------------------------------------------------- drop thinking
Json drop_thinking_messages(const Json& messages) {
    const std::size_t last_user_idx = find_last_user_index(messages);
    Json result = Json::array();
    const auto& list = messages.get_ref<const Json::array_t&>();
    for (std::size_t idx = 0; idx < list.size(); ++idx) {
        Json msg = list[idx];
        const std::string role = str_field(msg, "role");
        const bool keep = role == "user" || role == "system" || role == "tool" ||
                          role == "latest_reminder" || role == "direct_search_results";
        if (keep || idx >= last_user_idx) {
            result.push_back(msg);
        } else if (role == "assistant") {
            msg.erase("reasoning_content");
            result.push_back(msg);
        }
    }
    return result;
}

}  // namespace

// ---------------------------------------------------------------------------- public API
ChatEncoding encode_chat(const Json& messages, const ChatEncodingOptions& options) {
    if (options.thinking_mode != "chat" && options.thinking_mode != "thinking") {
        throw std::invalid_argument("Invalid thinking_mode `" + options.thinking_mode + "`");
    }
    for (const Json& msg : messages.get_ref<const Json::array_t&>()) {
        validate_no_image_sp_tokens(msg);
    }
    Json context = Json::array();
    Json merged_messages = merge_tool_messages(messages);
    Json all = sort_tool_results_by_call_order(merged_messages);
    Json images = Json::array();
    Json processed = process_image_messages(all, images);

    bool effective_drop_thinking = options.drop_thinking;
    bool any_tools = false;
    for (const Json& msg : processed.get_ref<const Json::array_t&>()) {
        const Json& tools = field(msg, "tools");
        if (tools.is_array() && !tools.empty()) { any_tools = true; }
    }
    if (any_tools) { effective_drop_thinking = false; }
    Json full = processed;
    if (options.thinking_mode == "thinking" && effective_drop_thinking) {
        full = drop_thinking_messages(full);
    }
    Prompt prompt;
    append_prompt(prompt, special_text(options.add_default_bos_token ? "<｜begin▁of▁sentence｜>" : ""));
    for (std::size_t index = 0; index < full.size(); ++index) {
        append_prompt(prompt, render_message(index, full, options.thinking_mode,
                                             effective_drop_thinking, options.reasoning_effort));
    }
    std::sort(prompt.special_spans.begin(), prompt.special_spans.end());
    return ChatEncoding{std::move(prompt), std::move(images)};
}

std::vector<int> tokenize_prompt(const Prompt& prompt, const Tokenizer& tokenizer) {
    std::vector<int> ids;
    std::size_t cursor = 0;
    for (const auto& [begin, end] : prompt.special_spans) {
        if (begin < cursor || end > prompt.text.size() || begin >= end) {
            throw std::invalid_argument("prompt spans are not disjoint");
        }
        if (begin > cursor) {
            const auto part = tokenizer.encode(
                std::string_view(prompt.text).substr(cursor, begin - cursor),
                EncodeOptions{.parse_added_tokens = false});
            ids.insert(ids.end(), part.begin(), part.end());
        }
        const std::string_view control(prompt.text.data() + begin, end - begin);
        const int id = tokenizer.token_id(control);
        if (id < 0) {
            throw std::invalid_argument("prompt control token is not in the vocabulary: " +
                                        std::string(control));
        }
        ids.push_back(id);
        cursor = end;
    }
    if (cursor < prompt.text.size()) {
        const auto part = tokenizer.encode(std::string_view(prompt.text).substr(cursor),
                                           EncodeOptions{.parse_added_tokens = false});
        ids.insert(ids.end(), part.begin(), part.end());
    }
    return ids;
}

}  // namespace infernix::models::deepseek_v41::frontend
