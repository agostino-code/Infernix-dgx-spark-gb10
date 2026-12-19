#pragma once

#include "models/deepseek_v41/config.h"
#include "models/deepseek_v41/model.h"

#include <cstdint>
#include <filesystem>
#include <memory>

namespace infernix {
struct DeviceContext;
struct StartupObserver;
namespace artifact { class Reader; }
}

namespace infernix::models::deepseek_v41 {

// True when the artifact's text component is DeepSeek-V4.1-Flash (DeepseekV41ForCausalLM /
// deepseek_v41). The Engine identifies the model with this before plan_load; it mirrors
// qwen4_exp::is_qwen4_exp — a non-matching artifact simply returns false.
[[nodiscard]] bool is_deepseek_v41(const artifact::Reader& reader);

// The cold load plan for a DeepSeek-V4.1 artifact. It carries the parsed configuration and the
// options the load was planned with; weight binding, the materialization plan and the resident
// byte counts join it as the loader grows (the Qwen4Exp plan carries those today). It borrows its
// Reader until materialization, exactly as the other families' plans do.
class LoadPlan {
public:
    ~LoadPlan();
    LoadPlan(LoadPlan&&) noexcept;
    LoadPlan& operator=(LoadPlan&&) noexcept;
    LoadPlan(const LoadPlan&)            = delete;
    LoadPlan& operator=(const LoadPlan&) = delete;

    [[nodiscard]] const Config& config() const;
    [[nodiscard]] const LoadOptions& options() const;
    // The number of bound logical parameters and the device arena the plan reserves for them.
    [[nodiscard]] std::size_t parameter_count() const;
    [[nodiscard]] std::uint64_t device_bytes() const;
    // The text frontend resources bound at plan time (the tokenizer built from the artifact's
    // tokenizer.json / tokenizer_config.json).
    [[nodiscard]] const FrontendResources& resources() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    explicit LoadPlan(std::unique_ptr<Impl> impl);
    friend LoadPlan plan_load(const artifact::Reader&, LoadOptions);
    friend std::unique_ptr<Model> materialize_model(LoadPlan&&, DeviceContext&,
                                                    const StartupObserver*);
};

// Plan the load of a DeepSeek-V4.1 artifact: parse and validate its configuration. (Weight
// binding and the materialization plan are added as the loader grows.)
[[nodiscard]] LoadPlan plan_load(const artifact::Reader& reader, LoadOptions options = {});

// Materialize a planned load into a resident Model. The weight binding, the materialization plan
// and the residency accounting join materialize_model as the loader grows; for now the model
// carries its parsed configuration.
[[nodiscard]] std::unique_ptr<Model> materialize_model(LoadPlan&& plan, DeviceContext& device,
                                                       const StartupObserver* observer = nullptr);

// Open the artifact, plan and materialize in one call (the public load entry point).
[[nodiscard]] std::unique_ptr<Model> load_model(const std::filesystem::path& path, LoadOptions options,
                                                DeviceContext& device,
                                                const StartupObserver* observer = nullptr);

} // namespace infernix::models::deepseek_v41
