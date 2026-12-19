#pragma once

// The DeepSeek-V4.1-Flash model instance behind the public Engine: its resident model, native
// parameters, its own frontend (the DSML chat encoding and the tokenizer) and its Program. The
// Engine drives it with the common EngineCore.

#include "artifact/reader.h"
#include "infernix/types.h"
#include "models/deepseek_v41/execution/parameters.h"
#include "models/deepseek_v41/frontend/frontend.h"
#include "models/deepseek_v41/model.h"
#include "models/deepseek_v41/program/program.h"
#include "runtime/engine/kv_capacity.h"

#include <filesystem>
#include <memory>

namespace infernix {
struct DeviceContext;
}

namespace infernix::runtime {

struct DeepSeekV41Instance {
    using ModelContract = models::deepseek_v41::RuntimeTypes;

    std::unique_ptr<models::deepseek_v41::Model> model;
    const models::deepseek_v41::execution::Parameters parameters;
    models::deepseek_v41::Frontend frontend;
    KvCapacityResolution kv_capacity_resolution;
    const std::uint32_t capacity;
    std::unique_ptr<models::deepseek_v41::Program> program;

    DeepSeekV41Instance(std::unique_ptr<models::deepseek_v41::Model> model, const EngineOptions& options);
    ~DeepSeekV41Instance();
    DeepSeekV41Instance(const DeepSeekV41Instance&)            = delete;
    DeepSeekV41Instance& operator=(const DeepSeekV41Instance&) = delete;
};

struct ConstructedDeepSeekV41 {
    std::unique_ptr<DeepSeekV41Instance> instance;
    LoadSummary load;
    ModelMetadata model_metadata;
    EngineOptions options;
};

// True when the artifact's text component is DeepseekV41ForCausalLM.
[[nodiscard]] bool artifact_is_deepseek_v41(const artifact::Reader& reader);

// The options this slice runs: no speculative drafting, no lossless route, no vision yet; the
// defaults of max_context (the Engine's), prefill_chunk (256 columns) and max_concurrency.
[[nodiscard]] EngineOptions normalize_deepseek_v41_options(EngineOptions options);

[[nodiscard]] ConstructedDeepSeekV41 construct_deepseek_v41(const EngineOptions& options, DeviceContext& device,
                                                            EnginePlan* plan = nullptr);

}  // namespace infernix::runtime
