// DeepSeek-V4.1-Flash through the public Engine on the real 1214 artifact: the Engine construction
// (the DeepSeek instance and Program behind the common EngineCore), the frontend's prompt, a
// buffered generation and the result's content. The CLI's same route (apps/cli): the generated
// text is a real completion of the DSML chat prompt.
//
//   INFERNIX_DEEPSEEK_V41_ARTIFACT=out.infernix   the converted artifact (required)
//
// Skips (77) without the artifact.

#include "infernix/engine.h"

#include <cstdio>
#include <cstdlib>
#include <string>

using namespace infernix;

int main() {
    const char* artifact = std::getenv("INFERNIX_DEEPSEEK_V41_ARTIFACT");
    if (artifact == nullptr || *artifact == '\0') {
        std::printf("SKIP: set INFERNIX_DEEPSEEK_V41_ARTIFACT\n");
        return 77;
    }
    try {
        EngineOptions options;
        options.artifact_path = artifact;
        options.max_context = 128;
        options.prefill_chunk = 64;
        options.context_cache.enabled = false;
        Engine engine(std::move(options));
        PromptInput input;
        ChatMessage message;
        message.role = ChatRole::User;
        MessagePart part;
        part.kind = MessagePartKind::Text;
        part.text = "Hello";
        message.parts.push_back(std::move(part));
        input.messages.push_back(std::move(message));
        input.options.enable_thinking = false;
        PreparedPrompt prompt = engine.prepare(std::move(input));
        if (prompt.token_ids().empty()) {
            std::fprintf(stderr, "FAIL: the prepared prompt is empty\n");
            return 1;
        }
        RequestOptions request;
        request.execution.requested_output_tokens = 16;
        request.execution.sampling.temperature = 0.0F;  // greedy
        request.execution.allow_prefix_reuse = false;
        request.stop.include_model_defaults = true;
        GenerationHandle handle = engine.submit(std::move(prompt), std::move(request), OutputConsumerMode::Aggregate);
        GenerationResult result = handle.wait(nullptr);
        std::printf("deepseek_v41 engine: %zu generated tokens, finish %d, content: %s\n",
                    result.generated_token_ids.size(), static_cast<int>(result.finish_reason), result.content.c_str());
        if (result.content.empty()) {
            std::fprintf(stderr, "FAIL: the generation produced no content\n");
            return 1;
        }
        if (result.finish_reason != FinishReason::StopToken && result.finish_reason != FinishReason::OutputLimit) {
            std::fprintf(stderr, "FAIL: unexpected finish reason\n");
            return 1;
        }
        std::printf("deepseek_v41 engine: PASS\n");
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        return 1;
    }
}
