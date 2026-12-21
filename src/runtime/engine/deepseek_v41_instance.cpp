#include "runtime/engine/deepseek_v41_instance.h"

#include "core/device.h"
#include "core/startup.h"
#include "models/deepseek_v41/load.h"
#include "runtime/engine/diagnostics.h"
#include "runtime/engine/engine_plan.h"

#include <chrono>
#include <stdexcept>
#include <string>

namespace infernix::runtime {
namespace {

void refuse(bool condition, const char* what) {
    if (condition) { throw std::invalid_argument(std::string("DeepSeek-V4.1: ") + what); }
}

}  // namespace

bool artifact_is_deepseek_v41(const artifact::Reader& reader) { return models::deepseek_v41::is_deepseek_v41(reader); }

EngineOptions normalize_deepseek_v41_options(EngineOptions options) {
    refuse(options.purpose == EnginePurpose::CausalScoring, "causal scoring is not supported yet");
    if (options.speculative.backend_auto) { options.speculative.backend = SpeculativeBackend::DSpark; }
    refuse(options.speculative.backend != SpeculativeBackend::None &&
               options.speculative.backend != SpeculativeBackend::DSpark &&
               options.speculative.backend != SpeculativeBackend::Mtp,
           "only the DSpark (MTP) drafter runs on DeepSeek-V4.1");
    refuse(options.lossless || options.reference, "the lossless route is not supported yet");
    refuse(options.enable_vision, "vision inputs are not supported yet");
    if (options.prefill_chunk == 0) { options.prefill_chunk = 256; }
    if (options.max_concurrency == 0) { options.max_concurrency = 1; }
    return options;
}

DeepSeekV41Instance::DeepSeekV41Instance(std::unique_ptr<models::deepseek_v41::Model> source,
                                         const EngineOptions& options)
    : model(std::move(source)), parameters(*model),
      frontend(model->resources(), models::deepseek_v41::FrontendOptions{
                                       .max_context = options.max_context,
                                       .thinking_budget_message = options.thinking_budget_message}),
      capacity(options.max_context) {}

DeepSeekV41Instance::~DeepSeekV41Instance() = default;

ConstructedDeepSeekV41 construct_deepseek_v41(const EngineOptions& requested, DeviceContext& device, EnginePlan* planned) {
    const auto start = std::chrono::steady_clock::now();
    const artifact::Reader reader(requested.artifact_path);
    if (!models::deepseek_v41::is_deepseek_v41(reader)) {
        throw std::invalid_argument("artifact is not DeepseekV41ForCausalLM");
    }
    const EngineOptions options = normalize_deepseek_v41_options(requested);
    models::LoadOptions load_options = models::load_options(options, models::Architecture::DeepseekV41);
    auto plan = models::deepseek_v41::plan_load(reader, load_options);
    const std::uint32_t concurrency =
        std::max<std::uint32_t>(1, std::min<std::uint32_t>(options.max_concurrency,
                                                            models::deepseek_v41::kMaximumConcurrency));
    models::deepseek_v41::ProgramOptions program_options;
    program_options.max_context = options.max_context;
    program_options.max_concurrency = concurrency;
    program_options.prefill_chunk = options.prefill_chunk;
    program_options.dspark = (options.speculative.backend == SpeculativeBackend::DSpark ||
                              options.speculative.backend == SpeculativeBackend::Mtp) &&
                             options.purpose == EnginePurpose::Generation;
    program_options.draft_tokens = options.speculative.draft_tokens;
    const models::deepseek_v41::ProgramDevicePlan device_plan =
        models::deepseek_v41::Program::plan_device(program_options, plan.config());
    if (planned != nullptr) {
        const VramSnapshot vram = open_vram_budget_source(device.device, options.vram_past_budget)->query();
        const HostMemorySnapshot host = host_memory_snapshot();
        plan_readings(*planned, device.props.name, vram, host, options);
        planned->architecture = std::string(models::architecture_name(models::Architecture::DeepseekV41));
        planned->max_context = options.max_context;
        planned->vram.weights_bytes = plan.device_bytes();
        planned->vram.state_bytes = device_plan.state;
        planned->vram.workspace_bytes = device_plan.workspace + device_plan.io;
        planned->vram.kv_bytes = 0;
        planned->vram.minimum_reservation_bytes = device_plan.fixed_bytes();
        planned->vram.planned_bytes = plan.device_bytes() + device_plan.fixed_bytes();
        planned->vram.left_bytes = planned->vram.planned_bytes <= vram.device_free
                                       ? vram.device_free - planned->vram.planned_bytes
                                       : 0;
        if (planned->vram.planned_bytes > vram.device_free) {
            plan_refuse(*planned, "DeepSeek-V4.1: the model and the Program's fixed buffers exceed the free device memory");
        }
        return {nullptr, LoadSummary{}, ModelMetadata{}, options};
    }
    auto model = models::deepseek_v41::materialize_model(std::move(plan), device, &options.startup_observer);
    auto instance = std::make_unique<DeepSeekV41Instance>(std::move(model), options);
    instance->program = std::make_unique<models::deepseek_v41::Program>(instance->parameters, device, program_options);
    // The state capacity resolution (the Program's own fixed buffers; no paged pool).
    KvCapacityResolution& resolution = instance->kv_capacity_resolution;
    resolution.mode = KvCapacityMode::Explicit;
    resolution.main_page_groups = 1;
    resolution.maximum_main_page_groups = 1;
    resolution.resolved_tokens = instance->capacity;
    resolution.minimum_runtime_reservation_bytes = device_plan.fixed_bytes();
    resolution.runtime_reservation_bytes = device_plan.fixed_bytes();
    resolution.bytes_per_additional_main_page_group = 0;
    resolution.available_after_weights_bytes = 0;
    resolution.available_after_startup_bytes = 0;
    resolution.automatic_headroom_bytes = 0;
    resolution.planned_slack_bytes = 0;

    const auto& stats = instance->model->storage_stats();
    const auto& text = instance->model->config().text;
    LoadSummary summary;
    summary.architecture = std::string(models::architecture_name(models::Architecture::DeepseekV41));
    summary.model_name = instance->model->info().name;
    summary.load_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    summary.upload_seconds = stats.upload_seconds;
    summary.artifact_bytes_read = stats.read_bytes;
    summary.host_to_device_bytes = stats.h2d_bytes;
    summary.peak_staging_bytes = stats.peak_staging_bytes;
    summary.device_object_count = stats.device_object_count;
    summary.host_object_count = stats.host_object_count;
    summary.weight_formats = {"ggml_q4_k", "bf16", "fp32", "vq_ds41"};
    summary.request_invariant = true;
    ModelMetadata metadata;
    metadata.model_id = instance->model->info().name;
    metadata.vocab_size = text.vocab_size;
    metadata.embedding_size = text.hidden_size;
    metadata.native_context = text.max_position_embeddings;
    metadata.weights_id = "vq_ds41";
    metadata.weight_bytes = stats.h2d_bytes;
    return {std::move(instance), std::move(summary), std::move(metadata), options};
}

}  // namespace infernix::runtime
