#include "artifact/formats.h"

#include "artifact/schema.h"

#include <array>

namespace infernix::artifact {
namespace {

template <typename Enum, std::size_t N, std::size_t M>
consteval bool has_unique_entries(const std::array<std::pair<Enum, std::string_view>, N>& table,
                                  const std::array<Enum, M>& non_artifact) {
    for (std::size_t i = 0; i < N; ++i) {
        if (table[i].second.empty()) { return false; }
        for (std::size_t j = i + 1; j < N; ++j) {
            if (table[i].first == table[j].first || table[i].second == table[j].second) {
                return false;
            }
        }
        for (std::size_t k = 0; k < M; ++k) {
            if (table[i].first == non_artifact[k]) { return false; }
        }
    }
    for (std::size_t i = 0; i < M; ++i) {
        for (std::size_t j = i + 1; j < M; ++j) {
            if (non_artifact[i] == non_artifact[j]) { return false; }
        }
    }
    return true;
}

constexpr std::array kFormats = {
    std::pair{QType::BF16, std::string_view{"bf16"}},
    std::pair{QType::FP32, std::string_view{"fp32"}},
    std::pair{QType::INT32, std::string_view{"int32"}},
    std::pair{QType::INT64, std::string_view{"int64"}},
    std::pair{QType::VQ_DS41, std::string_view{"vq_ds41"}},
    std::pair{QType::Q2_G64_FP16, std::string_view{"q2_g64_fp16"}},
    std::pair{QType::Q4_G64_FP16, std::string_view{"q4_g64_fp16"}},
    std::pair{QType::Q5_G64_FP16, std::string_view{"q5_g64_fp16"}},
    std::pair{QType::Q6_G64_FP16, std::string_view{"q6_g64_fp16"}},
    std::pair{QType::Q8_G32_FP16, std::string_view{"q8_g32_fp16"}},
    std::pair{QType::NVFP4, std::string_view{"nvfp4"}},
    std::pair{QType::FP8_E4M3FN_ROW_BF16, std::string_view{"fp8_e4m3fn_row_bf16"}},
    std::pair{QType::NVFP4_MUL, std::string_view{"nvfp4_mul"}},
    std::pair{QType::GGML_Q2_0, std::string_view{"ggml_q2_0"}},
    std::pair{QType::GGML_Q4_K, std::string_view{"ggml_q4_k"}},
    std::pair{QType::GGML_Q5_K, std::string_view{"ggml_q5_k"}},
    std::pair{QType::GGML_Q6_K, std::string_view{"ggml_q6_k"}},
    std::pair{QType::GGML_IQ2_S, std::string_view{"ggml_iq2_s"}},
    std::pair{QType::GGML_IQ3_XXS, std::string_view{"ggml_iq3_xxs"}},
    std::pair{QType::GGML_IQ3_S, std::string_view{"ggml_iq3_s"}},
    std::pair{QType::GGML_IQ4_XS, std::string_view{"ggml_iq4_xs"}},
    std::pair{QType::GGML_IQ4_NL, std::string_view{"ggml_iq4_nl"}},
    std::pair{QType::FP8_E4M3FN_B128, std::string_view{"fp8_e4m3fn_b128"}},
    std::pair{QType::FP8_E4M3FN_G32_E8M0, std::string_view{"fp8_e4m3fn_g32_e8m0"}},
    std::pair{QType::FP8_E4M3FN_ROW_F32, std::string_view{"fp8_e4m3fn_row_f32"}},
    std::pair{QType::MXFP6_E3M2_G32_E8M0, std::string_view{"mxfp6_e3m2_g32_e8m0"}},
    std::pair{QType::MXFP6_E2M3_G32_E8M0, std::string_view{"mxfp6_e2m3_g32_e8m0"}},
    std::pair{QType::MXFP4_E2M1_G32_E8M0, std::string_view{"mxfp4_e2m1_g32_e8m0"}},
};
constexpr std::array kNonArtifactFormats = {
    QType::BF16_P12,
    QType::GGML_Q8_0,
};
static_assert(has_unique_entries(kFormats, kNonArtifactFormats),
              "kFormats and non-artifact QType values must have unique enum values and names");
constexpr std::array kLayouts = {
    std::pair{QuantLayout::Contiguous, std::string_view{"contiguous_le_v1"}},
    std::pair{QuantLayout::RowSplit, std::string_view{"row_split_k128_v1"}},
    std::pair{QuantLayout::RowScale, std::string_view{"row_scale_v1"}},
    std::pair{QuantLayout::BlockScaleK16M128x4, std::string_view{"block_scale_k16_m128x4_v1"}},
    std::pair{QuantLayout::BlockScaleK16M128x4Rht16,
              std::string_view{"block_scale_k16_m128x4_rht16_v1"}},
    std::pair{QuantLayout::ExpertRg16, std::string_view{"nvfp4_expert_rg16_v1"}},
    std::pair{QuantLayout::GgmlRows, std::string_view{"ggml_rows_v1"}},
    std::pair{QuantLayout::GgmlExpertIq4Nl, std::string_view{"ggml_expert_iq4_nl_v1"}},
    std::pair{QuantLayout::GgmlExpertQ2_0, std::string_view{"ggml_expert_q2_0_v1"}},
    std::pair{QuantLayout::Fp8ExpertB128, std::string_view{"fp8_expert_b128_v1"}},
    std::pair{QuantLayout::GgmlTiles16, std::string_view{"ggml_tiles16_v1"}},
    std::pair{QuantLayout::G32ScaleRows16, std::string_view{"g32_scale_rows16_v1"}},
    std::pair{QuantLayout::Rg16, std::string_view{"nvfp4_rg16_v1"}},
    std::pair{QuantLayout::Mxfp8ExpertRg16, std::string_view{"mxfp8_expert_rg16_v1"}},
    std::pair{QuantLayout::VqBlob, std::string_view{"vq_blob_v1"}},
};
constexpr std::array kNonArtifactLayouts = {
    QuantLayout::P12Rows,
};
static_assert(has_unique_entries(kLayouts, kNonArtifactLayouts),
              "kLayouts and non-artifact QuantLayout values must have unique enum values and names");

} // namespace

QType parse_format(std::string_view name) {
    for (const auto& [format, spelling] : kFormats) {
        if (spelling == name) { return format; }
    }
    throw ArtifactError("unknown tensor format: " + std::string(name));
}

QuantLayout parse_layout(std::string_view name) {
    for (const auto& [layout, spelling] : kLayouts) {
        if (spelling == name) { return layout; }
    }
    throw ArtifactError("unknown tensor layout: " + std::string(name));
}

std::string_view format_name(QType format) noexcept {
    for (const auto& [value, spelling] : kFormats) {
        if (value == format) { return spelling; }
    }
    return {};
}

std::string_view layout_name(QuantLayout layout) noexcept {
    for (const auto& [value, spelling] : kLayouts) {
        if (value == layout) { return spelling; }
    }
    return {};
}

} // namespace infernix::artifact
