#pragma once

// The NemoChonk chat encoding: the Mistral V15 instruct format (mistral-common
// `InstructTokenizerV15.encode_instruct` and its normalizer): BOS, `[SYSTEM_PROMPT]` system
// turns, `[AVAILABLE_TOOLS]` and `[MODEL_SETTINGS]` at the first user turn, `[INST]...[/INST]`
// user turns, assistant text and `[THINK]...[/THINK]` reasoning chunks with `[TOOL_CALLS]` /
// `[ARGS]` tool calls, `[TOOL_RESULTS]` tool turns, and the assistant `</s>`.

#include "infernix/types.h"
#include "models/nemochonk/config.h"
#include "models/nemochonk/frontend/image.h"
#include "models/nemochonk/frontend/resources.h"

#include <nlohmann/json.hpp>

#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace infernix::models::nemochonk::frontend {

using Json = nlohmann::ordered_json;

struct EncodedPrompt {
    std::vector<TokenId> ids;
    // 1 for the tokens the model writes (assistant content, tool calls and the EOS), 0 for the
    // template and the user/system/tool text.
    std::vector<std::uint8_t> generated;
    std::vector<PreparedVisionImage> images;
    double media_preprocess_seconds = 0.0;
};

struct PromptEncodingOptions {
    // Whether an assistant turn's recorded reasoning is encoded as a closed [THINK] chunk.
    bool preserve_thinking = false;
    // The [MODEL_SETTINGS] reasoning_effort value: the request's (low/high/max) or the model's
    // default "high".
    std::string reasoning_effort = "high";
    // When set (--vision), image media parts are decoded, resized, normalized, and expanded into
    // Mistral V15 [IMG] / [IMG_BREAK] / [IMG_END] token grids.
    std::optional<VisionConfig> vision;
    std::uint32_t vision_max_merged_tokens = 3025;
    // When true (count_tokens), inspect image geometry without pixel decode/resize/patchify.
    bool inspect_media_only = false;
    std::function<void()> checkpoint;
};

// Render and tokenize the prompt. The message sequence is normalized as the reference does:
// consecutive same-role user/assistant messages are merged (text joined by a blank line across
// messages, adjacent text chunks inside a message kept contiguous), a block of tool results is
// ordered by the preceding assistant tool-call ids, and tool-call arguments are normalized as
// Python's json.dumps renders the parsed value.
EncodedPrompt encode_prompt(const PromptInput& input, const FrontendResources& resources,
                            const PromptEncodingOptions& options);

// The textual form Python's json.dumps(value, ensure_ascii=False) produces (", " and ": "
// separators, no ASCII escaping): the reference's tools, model-settings and tool-argument form.
[[nodiscard]] std::string python_json_dump(const Json& value);

} // namespace infernix::models::nemochonk::frontend
