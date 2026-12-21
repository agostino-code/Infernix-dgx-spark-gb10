#include "models/deepseek_v41/load.h"

#include "artifact/binder.h"
#include "artifact/materializer.h"
#include "artifact/reader.h"
#include "artifact/views.h"
#include "models/deepseek_v41/weights.h"
#include "models/registry.h"

#include <algorithm>
#include <map>
#include <optional>

#include <stdexcept>
#include <string>
#include <utility>

namespace infernix::models::deepseek_v41 {

using artifact::ArtifactError;
using artifact::Residency;
using artifact::Shape;

bool is_deepseek_v41(const artifact::Reader& reader) {
    const auto& config = reader.directory().component("text").config;
    if (!config.contains("architectures") || !config.contains("model_type")) { return false; }
    const auto& names = config.at("architectures");
    if (!names.is_array() || names.size() != 1 || !names[0].is_string() ||
        !config.at("model_type").is_string()) {
        return false;
    }
    try {
        return resolve_architecture(names[0].get<std::string>(),
                                    config.at("model_type").get<std::string>()) ==
               Architecture::DeepseekV41;
    } catch (const std::invalid_argument&) {
        return false;
    }
}

struct PendingWeight {
    artifact::ParameterReference reference;
};

// Logical demands of the selected model; each parameter is declared exactly once.
class Bindings {
public:
    explicit Bindings(artifact::Binder& binder) : binder_(binder) {}

    WeightId parameter(std::string name, Shape shape, std::optional<QType> exact_format = {}) {
        if (ids_.contains(name)) { throw ArtifactError(name + ": duplicate parameter declaration"); }
        PendingWeight pending;
        pending.reference = binder_.parameter(name, std::move(shape), Residency::Device, exact_format);
        const WeightId id{weights.size()};
        ids_.emplace(std::move(name), id);
        weights.push_back(std::move(pending));
        return id;
    }

    // A stored-format weight (the ggml Q4_K skeleton): the artifact's format must be the expected one.
    WeightId stored(std::string name, Shape shape, QType format) {
        return parameter(std::move(name), std::move(shape), format);
    }

    // A direct BF16/FP32/INT32/INT64 parameter (norms, mHC params, sinks, routers, tables).
    WeightId direct(std::string name, Shape shape, QType format) {
        return parameter(std::move(name), std::move(shape), format);
    }

    // The routed-expert VQ blob: its element count is the artifact's binding (one 4 KiB-aligned
    // record per layer).
    WeightId blob(std::string name) {
        const auto& bindings = binder_.reader().directory().bindings;
        const auto found     = bindings.find(name);
        if (found == bindings.end()) { throw ArtifactError(name + ": missing VQ blob binding"); }
        return parameter(std::move(name), {found->second.elements}, QType::VQ_DS41);
    }

    std::vector<PendingWeight> weights;

private:
    artifact::Binder& binder_;
    std::map<std::string, WeightId, std::less<>> ids_;
};

MhcWeights bind_mhc(Bindings& b, const Config& c, const std::string& p) {
    MhcWeights out;
    out.fn    = b.direct(p + "fn", {c.text.mhc.coefficients, c.text.mhc.width}, QType::FP32);
    out.scale = b.direct(p + "scale", {3}, QType::FP32);
    out.base  = b.direct(p + "base", {c.text.mhc.coefficients}, QType::FP32);
    return out;
}

AttentionWeights bind_attention(Bindings& b, const Config& c, const std::string& p,
                                QType weight_format) {
    const auto& a    = c.text.attention;
    const std::uint64_t h = c.text.hidden_size, qw = a.q_lora_rank;
    AttentionWeights out;
    out.q_a      = b.stored(p + "q_a", {qw, h}, weight_format);
    out.q_a_norm = b.direct(p + "q_a_norm", {qw}, QType::BF16);
    out.q_b      = b.stored(p + "q_b", {a.query_width(), qw}, weight_format);
    out.kv       = b.stored(p + "kv", {a.kv_lora_rank, h}, weight_format);
    out.kv_norm  = b.direct(p + "kv_norm", {a.kv_lora_rank}, QType::BF16);
    out.sinks    = b.direct(p + "sinks", {a.heads}, QType::FP32);
    out.output_a = b.stored(p + "output_a", {std::uint64_t(a.out_groups) * a.o_lora,
                                             std::uint64_t(a.out_groups) * a.head_dim},
                            weight_format);
    out.output_b = b.stored(p + "output_b", {h, std::uint64_t(a.out_groups) * a.o_lora},
                            weight_format);
    return out;
}

CompressorWeights bind_compressor(Bindings& b, const Config& c, const std::string& p, bool gate) {
    const std::uint64_t h = c.text.hidden_size, kv = c.text.attention.kv_lora_rank;
    CompressorWeights out;
    out.kv   = b.direct(p + "kv", {kv, h}, QType::BF16);
    out.norm = b.direct(p + "norm", {kv}, QType::BF16);
    if (gate) { out.gate = b.direct(p + "gate", {kv, h}, QType::BF16); }
    return out;
}

IndexerWeights bind_indexer(Bindings& b, const Config& c, const std::string& p, bool key) {
    const auto& ix        = c.text.indexer;
    const std::uint64_t h = c.text.hidden_size;
    IndexerWeights out;
    out.q_b  = b.stored(p + "q_b", {std::uint64_t(ix.heads) * ix.head_dim, c.text.attention.q_lora_rank},
                        QType::GGML_Q4_K);
    out.proj = b.direct(p + "proj", {ix.heads, h}, QType::BF16);
    if (key) {
        out.wk     = b.direct(p + "wk", {ix.head_dim, c.text.attention.kv_lora_rank}, QType::BF16);
        out.k_norm = b.direct(p + "k_norm", {ix.head_dim}, QType::BF16);
    }
    return out;
}

MoeWeights bind_moe(Bindings& b, const Config& c, const std::string& p, std::uint32_t experts,
                    QType weight_format) {
    const std::uint64_t h = c.text.hidden_size, inter = c.text.moe.intermediate;
    MoeWeights out;
    out.router      = b.direct(p + "router", {experts, h}, QType::BF16);
    out.router_bias = b.direct(p + "router_bias", {experts}, QType::FP32);
    out.shared_gate = b.stored(p + "shared/gate", {inter, h}, weight_format);
    out.shared_up   = b.stored(p + "shared/up", {inter, h}, weight_format);
    out.shared_down = b.stored(p + "shared/down", {h, inter}, weight_format);
    out.experts_vq  = b.blob(p + "experts_vq");
    return out;
}

EngramWeights bind_engram(Bindings& b, const Config& c, const std::string& p) {
    const std::uint64_t h = c.text.hidden_size, streams = c.text.mhc.streams;
    const std::uint64_t values = c.text.engram.values_per_row;
    EngramWeights out;
    out.wkv = b.direct(p + "wkv", {(streams + 1) * h, c.text.engram.rows_per_token * values},
                       QType::BF16);
    out.q   = b.direct(p + "q", {streams, h}, QType::FP32);
    out.k   = b.direct(p + "k", {streams, h}, QType::FP32);
    return out;
}

TextWeights bind_text(Bindings& b, const Config& c) {
    const auto& t = c.text;
    TextWeights out;
    out.token_embedding = b.stored("token_embd", {t.vocab_size, t.hidden_size}, QType::GGML_Q4_K);
    out.output_norm     = b.direct("output_norm", {t.hidden_size}, QType::BF16);
    out.output_head     = b.stored("output", {t.vocab_size, t.hidden_size}, QType::GGML_Q4_K);

    out.layers.resize(t.num_hidden_layers);
    for (std::uint32_t layer = 0; layer < t.num_hidden_layers; ++layer) {
        const std::string p = "blk." + std::to_string(layer) + ".";
        const bool kv_source =
            std::find(t.sparse.kv_source_layers.begin(), t.sparse.kv_source_layers.end(), layer) !=
            t.sparse.kv_source_layers.end();
        const bool index = std::find(t.sparse.index_source_layers.begin(),
                                     t.sparse.index_source_layers.end(), layer) !=
                           t.sparse.index_source_layers.end();
        auto& l = out.layers[layer];
        l.attn_norm    = b.direct(p + "attn_norm", {t.hidden_size}, QType::BF16);
        l.mhc_attn     = bind_mhc(b, c, p + "mhc/attn_");
        l.attention    = bind_attention(b, c, p + "attention/", QType::GGML_Q4_K);
        l.ffn_norm     = b.direct(p + "ffn_norm", {t.hidden_size}, QType::BF16);
        l.mhc_ffn      = bind_mhc(b, c, p + "mhc/ffn_");
        l.moe          = bind_moe(b, c, p + "moe/", t.moe.experts, QType::GGML_Q4_K);
        if (kv_source) {
            l.has_compressor = true;
            const bool gate  = t.sparse.compress_ratios.at(layer) == 2;
            l.compressor     = bind_compressor(b, c, p + "compressor/", gate);
        }
        if (index) {
            l.has_indexer = true;
            l.indexer     = bind_indexer(b, c, p + "indexer/", kv_source);
        }
    }

    out.engram.resize(t.engram.layers.size());
    for (std::size_t i = 0; i < t.engram.layers.size(); ++i)
        out.engram[i] = bind_engram(b, c, "blk." + std::to_string(t.engram.layers[i]) + ".engram/");
    out.engram_hash.token_map   = b.direct("engram/token_map", {t.vocab_size}, QType::INT32);
    out.engram_hash.multipliers = b.direct("engram/multipliers",
                                           {t.engram.layers.size(), t.engram.max_order}, QType::INT64);
    out.engram_hash.primes      = b.direct("engram/primes",
                                           {t.engram.layers.size(), t.engram.max_order - 1, t.engram.hash_heads},
                                           QType::INT64);
    out.engram_hash.offsets     = b.direct("engram/offsets",
                                           {t.engram.layers.size(), t.engram.rows_per_token}, QType::INT64);

    if (t.dspark.blocks > 0) {
        MtpWeights mtp;
        mtp.towers.resize(t.dspark.blocks);
        for (std::uint32_t tower = 0; tower < t.dspark.blocks; ++tower) {
            const std::string p = "mtp." + std::to_string(tower) + ".";
            auto& w = mtp.towers[tower];
            w.mhc_attn = bind_mhc(b, c, p + "mhc/attn_");
            w.attn_norm = b.direct(p + "attn_norm", {t.hidden_size}, QType::BF16);
            w.attention = bind_attention(b, c, p + "attention/", QType::BF16);
            w.mhc_ffn   = bind_mhc(b, c, p + "mhc/ffn_");
            w.ffn_norm  = b.direct(p + "ffn_norm", {t.hidden_size}, QType::BF16);
            w.moe       = bind_moe(b, c, p + "moe/", t.dspark.experts, QType::BF16);
        }
        mtp.main_proj   = b.stored("mtp/main_proj",
                                   {t.hidden_size, std::uint64_t(t.dspark.blocks) * t.hidden_size},
                                   QType::BF16);  // the FP8_32X32 dequant imported as BF16
        mtp.main_norm   = b.direct("mtp/main_norm", {t.hidden_size}, QType::BF16);
        mtp.markov_embd = b.direct("mtp/markov_embd", {t.vocab_size, t.dspark.markov_rank}, QType::BF16);
        mtp.markov_head = b.direct("mtp/markov_head", {t.vocab_size, t.dspark.markov_rank}, QType::BF16);
        mtp.confidence  = b.direct("mtp/confidence", {1, t.hidden_size + t.dspark.markov_rank}, QType::BF16);
        mtp.out_norm    = b.direct("mtp/out_norm", {t.hidden_size}, QType::BF16);
        out.mtp = std::move(mtp);
    }
    return out;
}

struct LoadPlan::Impl {
    Config config;
    LoadOptions options;
    TextWeights weights;
    FrontendResources resources;
    std::vector<PendingWeight> pending;
    artifact::MaterializationPlan materialization;
    InstanceInfo info;
};

LoadPlan::LoadPlan(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
LoadPlan::~LoadPlan()                              = default;
LoadPlan::LoadPlan(LoadPlan&&) noexcept            = default;
LoadPlan& LoadPlan::operator=(LoadPlan&&) noexcept = default;

const Config& LoadPlan::config() const { return impl_->config; }
const LoadOptions& LoadPlan::options() const { return impl_->options; }
std::size_t LoadPlan::parameter_count() const { return impl_->pending.size(); }
std::uint64_t LoadPlan::device_bytes() const { return impl_->materialization.device_capacity_bytes; }
const FrontendResources& LoadPlan::resources() const { return impl_->resources; }

namespace {

// The text frontend resources bound from the artifact (the converter packed tokenizer.json and
// tokenizer_config.json reconstructed from the GGUF metadata).
FrontendResources bind_resources(artifact::Binder& binder, const Config& config) {
    const auto resource = [&](std::string_view role) {
        const auto bytes = binder.host_object(binder.resource("text", role));
        return std::string_view(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    };
    FrontendResources out;
    out.tokenizer_json        = resource("tokenizer.json");
    out.tokenizer_config_json = resource("tokenizer_config.json");
    parse_resources(out, config);
    return out;
}

}  // namespace

LoadPlan plan_load(const artifact::Reader& reader, LoadOptions options) {
    auto out     = std::make_unique<LoadPlan::Impl>();
    out->options = options;
    out->config  = parse_config(reader.directory(), options);
    artifact::Binder binder(reader);
    Bindings bindings(binder);
    out->weights = bind_text(bindings, out->config);
    out->pending = std::move(bindings.weights);
    out->resources = bind_resources(binder, out->config);
    out->materialization = std::move(binder).finish();
    out->info.name = reader.directory().metadata.value(
        "name", std::string(architecture_name(Architecture::DeepseekV41)));
    out->info.metadata_json   = reader.directory().metadata.dump();
    out->info.provenance_json = reader.directory().provenance.dump();
    out->info.artifact_id     = reader.artifact_id();
    return LoadPlan(std::move(out));
}

Model::Model(Config config, LoadOptions options, TextWeights weights, FrontendResources resources,
             std::vector<BoundWeight> bound, InstanceInfo info, artifact::MaterializedArtifact backing)
    : backing_(std::move(backing)), config_(std::move(config)), options_(options),
      weights_(std::move(weights)), resources_(std::move(resources)), bound_(std::move(bound)),
      info_(std::move(info)) {}
Model::~Model() = default;

std::unique_ptr<Model> materialize_model(LoadPlan&& plan, DeviceContext& device,
                                         const StartupObserver* observer) {
    if (!plan.impl_) { throw ArtifactError("load plan was already consumed"); }
    auto data                      = std::move(plan.impl_);
    const artifact::Reader& reader = *data->materialization.source;
    auto backing = artifact::materialize(reader, std::move(data->materialization), device, observer);
    std::vector<BoundWeight> bound;
    bound.reserve(data->pending.size());
    for (std::size_t i = 0; i < data->pending.size(); ++i) {
        auto& item = data->pending[i];
        BoundWeight weight;
        weight.name = item.reference.name;
        weight.view = artifact::bind_view(item.reference, backing);
        bound.push_back(std::move(weight));
    }
    return std::unique_ptr<Model>(new Model(std::move(data->config), std::move(data->options),
                                            std::move(data->weights), std::move(data->resources),
                                            std::move(bound), std::move(data->info),
                                            std::move(backing)));
}

std::unique_ptr<Model> load_model(const std::filesystem::path& path, LoadOptions options,
                                  DeviceContext& device, const StartupObserver* observer) {
    artifact::Reader reader(path);
    return materialize_model(plan_load(reader, options), device, observer);
}

}  // namespace infernix::models::deepseek_v41
