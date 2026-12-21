#include "models/deepseek_v41/config.h"

#include "artifact/schema.h"
#include "models/registry.h"

#include <cmath>
#include <cstdint>
#include <limits>
#include <string>

namespace infernix::models::deepseek_v41 {
namespace {

using artifact::ArtifactError;
using artifact::Json;
using artifact::require_members;
using artifact::require_u64;

std::uint32_t integer(const Json& value, std::string_view label, bool positive = true) {
    const auto n = require_u64(value, label, positive);
    if (n > static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max())) {
        throw ArtifactError(std::string(label) + ": config dimension exceeds int32 range");
    }
    return static_cast<std::uint32_t>(n);
}

std::uint32_t dimension(const Json& config, const char* name) {
    return integer(config.at(name), name);
}

float positive_float(const Json& config, const char* name) {
    const auto& value = config.at(name);
    if (!value.is_number()) { throw ArtifactError(std::string(name) + " must be a real value"); }
    const float result = value.get<float>();
    if (!std::isfinite(result) || result <= 0) {
        throw ArtifactError(std::string(name) + " must be positive finite FP32");
    }
    return result;
}

MhcConfig mhc(const Json& value) {
    require_members(value, {"streams", "width", "coefficients", "sinkhorn_iterations", "sinkhorn_epsilon"}, {},
                    "mHC residual");
    MhcConfig out;
    out.streams        = dimension(value, "streams");
    out.width          = dimension(value, "width");
    out.coefficients   = dimension(value, "coefficients");
    out.sinkhorn_iters = dimension(value, "sinkhorn_iterations");
    out.sinkhorn_eps   = positive_float(value, "sinkhorn_epsilon");
    if (out.streams != 4) { throw ArtifactError("DeepSeek-V4.1 mHC has exactly 4 residual streams"); }
    if (out.width % out.streams != 0) { throw ArtifactError("mHC stream width must be a multiple of the stream count"); }
    return out;
}

AttentionConfig attention(const Json& value) {
    require_members(value,
                    {"heads", "head_dim", "rotated_dim", "kv_lora_rank", "q_lora_rank", "out_groups", "o_lora",
                     "has_sink"},
                    {}, "MLA attention");
    AttentionConfig out;
    out.heads        = dimension(value, "heads");
    out.head_dim     = dimension(value, "head_dim");
    out.rotated_dim  = dimension(value, "rotated_dim");
    out.kv_lora_rank = dimension(value, "kv_lora_rank");
    out.q_lora_rank  = dimension(value, "q_lora_rank");
    out.out_groups   = dimension(value, "out_groups");
    out.o_lora       = dimension(value, "o_lora");
    out.has_sink     = value.at("has_sink").get<bool>();
    if (out.rotated_dim > out.head_dim || out.rotated_dim % 2) {
        throw ArtifactError("MLA rotated dimension must be even and within the head");
    }
    return out;
}

IndexerConfig indexer(const Json& value) {
    require_members(value, {"heads", "head_dim", "top_k", "block_size", "level1_blocks"}, {}, "indexer");
    IndexerConfig out;
    out.heads         = dimension(value, "heads");
    out.head_dim      = dimension(value, "head_dim");
    out.top_k         = dimension(value, "top_k");
    out.block_size    = dimension(value, "block_size");
    out.level1_blocks = dimension(value, "level1_blocks");
    return out;
}

SparseAttentionConfig sparse(const Json& value) {
    require_members(value,
                    {"compress_ratios", "kv_source_layers", "index_source_layers",
                     "candidate_source_layer", "candidate_topk_blocks", "candidate_block_size",
                     "sliding_window"},
                    {}, "CSA2 sparse attention");
    SparseAttentionConfig out;
    const auto& ratios = value.at("compress_ratios");
    if (!ratios.is_array() || ratios.empty()) {
        throw ArtifactError("CSA2 compress_ratios must be a non-empty per-layer array");
    }
    for (const auto& r : ratios) {
        const std::uint32_t ratio = integer(r, "compress_ratios", false);
        if (ratio > 2) { throw ArtifactError("CSA2 compress ratio must be 0 (window), 1 (decoder) or 2 (encoder)"); }
        out.compress_ratios.push_back(static_cast<std::uint8_t>(ratio));
    }
    const auto& kv = value.at("kv_source_layers");
    if (!kv.is_array()) { throw ArtifactError("CSA2 kv_source_layers must be an array"); }
    for (const auto& l : kv) { out.kv_source_layers.push_back(integer(l, "kv_source_layers")); }
    const auto& idx = value.at("index_source_layers");
    if (!idx.is_array()) { throw ArtifactError("CSA2 index_source_layers must be an array"); }
    for (const auto& l : idx) { out.index_source_layers.push_back(integer(l, "index_source_layers")); }
    out.candidate_source_layer = dimension(value, "candidate_source_layer");
    out.candidate_topk_blocks  = dimension(value, "candidate_topk_blocks");
    out.candidate_block_size   = dimension(value, "candidate_block_size");
    out.sliding_window         = dimension(value, "sliding_window");
    return out;
}

MoEConfig moe(const Json& value) {
    require_members(value,
                    {"experts", "top_k", "shared", "intermediate", "swiglu_clamp", "vq_k", "vq_k_13bit",
                     "vq_codebook_layers_13bit"},
                    {}, "MoE");
    MoEConfig out;
    out.experts      = dimension(value, "experts");
    out.top_k        = dimension(value, "top_k");
    out.shared       = dimension(value, "shared");
    out.intermediate = dimension(value, "intermediate");
    out.clamp        = positive_float(value, "swiglu_clamp");
    out.vq_k         = dimension(value, "vq_k");
    out.vq_k_13bit   = dimension(value, "vq_k_13bit");
    out.vq_codebook_layers_13bit = dimension(value, "vq_codebook_layers_13bit");
    if (out.top_k > out.experts) { throw ArtifactError("MoE top_k cannot exceed the routed expert count"); }
    if (out.vq_k_13bit <= out.vq_k) {
        throw ArtifactError("the 13-bit VQ codebook must be larger than the base VQ codebook");
    }
    return out;
}

EngramConfig engram(const Json& value) {
    require_members(value,
                    {"layers", "min_order", "max_order", "vocab", "hash_heads", "rows_per_token",
                     "values_per_row", "table_rows"},
                    {}, "Engram");
    EngramConfig out;
    const auto& layers = value.at("layers");
    if (!layers.is_array() || layers.size() != 2) { throw ArtifactError("Engram needs exactly two injection layers"); }
    out.layers[0] = integer(layers[0], "engram.layers[0]");
    out.layers[1] = integer(layers[1], "engram.layers[1]");
    out.min_order     = dimension(value, "min_order");
    out.max_order     = dimension(value, "max_order");
    out.vocab         = dimension(value, "vocab");
    out.hash_heads    = dimension(value, "hash_heads");
    out.rows_per_token = dimension(value, "rows_per_token");
    out.values_per_row = dimension(value, "values_per_row");
    const auto& rows = value.at("table_rows");
    if (!rows.is_array() || rows.size() != 2) { throw ArtifactError("Engram needs two table row counts"); }
    out.table_rows[0] = require_u64(rows[0], "engram.table_rows[0]", true);
    out.table_rows[1] = require_u64(rows[1], "engram.table_rows[1]", true);
    if (out.min_order < 2 || out.max_order < out.min_order) {
        throw ArtifactError("Engram n-gram orders must satisfy 2 <= min_order <= max_order");
    }
    return out;
}

DSparkConfig dspark(const Json& value) {
    require_members(value,
                    {"blocks", "experts", "top_k", "draft_positions", "noise_token_id", "markov_rank",
                     "condition_from", "has_confidence_head"},
                    {}, "DSpark");
    DSparkConfig out;
    out.blocks        = dimension(value, "blocks");
    out.experts       = dimension(value, "experts");
    out.top_k         = dimension(value, "top_k");
    out.draft_positions = dimension(value, "draft_positions");
    out.noise_token_id = integer(value.at("noise_token_id"), "noise_token_id", false);
    out.markov_rank   = dimension(value, "markov_rank");
    out.condition_from = dimension(value, "condition_from");
    out.has_confidence_head = value.at("has_confidence_head").get<bool>();
    if (out.top_k > out.experts) { throw ArtifactError("DSpark top_k cannot exceed its expert count"); }
    return out;
}

VisionConfig vision(const Json& value) {
    require_members(value, {"layers", "width", "has_aligner"}, {}, "vision");
    VisionConfig out;
    out.layers = dimension(value, "layers");
    out.width  = dimension(value, "width");
    out.has_aligner = value.at("has_aligner").get<bool>();
    return out;
}

RopeConfig rope(const Json& value) {
    require_members(value, {"theta", "yarn_factor", "original_span"}, {}, "RoPE");
    RopeConfig out;
    out.theta = positive_float(value, "theta");
    out.yarn_factor = value.at("yarn_factor").get<float>();
    out.original_span = dimension(value, "original_span");
    if (out.yarn_factor < 1.0F) { throw ArtifactError("YaRN factor must be at least 1"); }
    return out;
}

TextConfig text(const Json& value) {
    require_members(value,
                    {"hidden_size", "vocab_size", "num_hidden_layers", "max_position_embeddings",
                     "rms_norm_eps", "eos_token_id", "untied_embedding", "mhc", "attention", "indexer",
                     "moe", "engram", "dspark", "vision", "rope", "sparse"},
                    {"architectures", "model_type"}, "DeepSeek-V4.1 text config");
    TextConfig out;
    out.hidden_size       = dimension(value, "hidden_size");
    out.vocab_size        = dimension(value, "vocab_size");
    out.num_hidden_layers = dimension(value, "num_hidden_layers");
    out.max_position_embeddings = dimension(value, "max_position_embeddings");
    out.rms_norm_eps = positive_float(value, "rms_norm_eps");
    out.eos_token_id = static_cast<std::int32_t>(require_u64(value.at("eos_token_id"), "eos_token_id"));
    out.untied_embedding = value.at("untied_embedding").get<bool>();
    out.mhc      = mhc(value.at("mhc"));
    out.attention = attention(value.at("attention"));
    out.indexer  = indexer(value.at("indexer"));
    out.sparse   = sparse(value.at("sparse"));
    out.moe      = moe(value.at("moe"));
    out.engram   = engram(value.at("engram"));
    out.dspark   = dspark(value.at("dspark"));
    out.vision   = vision(value.at("vision"));
    out.rope     = rope(value.at("rope"));
    // mHC carries `streams` residual streams of the model width each (4 x 5120 = 20480). The MLA
    // query width (heads x head_dim) is NOT the model width: the query is low-rank projected
    // through q_lora_rank, so no equality between the two is asserted here.
    if (out.mhc.width != out.hidden_size * out.mhc.streams) {
        throw ArtifactError("mHC width must equal hidden_size * streams");
    }
    if (out.attention.q_lora_rank >= out.attention.query_width()) {
        throw ArtifactError("MLA q_lora_rank must be below the expanded query width");
    }
    return out;
}

} // namespace

Config parse_config(const artifact::Directory& directory, const LoadOptions& options) {
    try {
        if (options.purpose != EnginePurpose::Generation &&
            options.purpose != EnginePurpose::CausalScoring) {
            throw ArtifactError("unknown loading purpose");
        }
        const auto& component = directory.component("text");
        const auto& value = component.config;
        const auto& architectures = value.at("architectures");
        if (!architectures.is_array() || architectures.empty()) {
            throw ArtifactError("the artifact names no architecture");
        }
        if (resolve_architecture(artifact::require_id(architectures[0], "architecture"),
                                 artifact::require_id(value.at("model_type"), "model_type")) !=
            Architecture::DeepseekV41) {
            throw ArtifactError("this build expects DeepseekV41ForCausalLM / deepseek_v41");
        }
        Config out;
        out.text = text(value);
        out.text.lossless         = options.lossless;
        out.text.design_reference = options.lossless && options.reference;
        return out;
    } catch (const std::exception& error) {
        throw ArtifactError(std::string("DeepSeek-V4.1 config: ") + error.what());
    }
}

} // namespace infernix::models::deepseek_v41
