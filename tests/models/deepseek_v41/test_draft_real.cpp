// DeepSeek-V4.1 DSpark drafter round on the real 1214 artifact: execution::draft_round with a
// synthetic captured main_hidden (FP32 [3*H, rows]) and last token, checking the structural
// contract — tokens[0] is the last token, every drafted id is in the vocabulary, the confidence
// head is finite, and the round is deterministic.
//
//   INFERNIX_DEEPSEEK_V41_ARTIFACT=out.infernix   the converted artifact (required)
//
// Skips (77) without them. The numerical reference for the drafter is the ds4-dfm-rs C
// implementation (design §9); this test verifies the composed route runs and is deterministic.
#include "core/arena.h"
#include "core/device.h"
#include "models/deepseek_v41/execution/draft.h"
#include "models/deepseek_v41/execution/parameters.h"
#include "models/deepseek_v41/load.h"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace infernix;
using namespace infernix::models::deepseek_v41;

namespace {

float lcg(std::uint32_t& state) {
    state = state * 1664525u + 1013904223u;
    return (static_cast<float>(state >> 8) / 16777216.0F - 0.5F) * 0.2F;
}

}  // namespace

int main() {
    const char* artifact = std::getenv("INFERNIX_DEEPSEEK_V41_ARTIFACT");
    if (artifact == nullptr || *artifact == '\0') {
        std::printf("SKIP: set INFERNIX_DEEPSEEK_V41_ARTIFACT\n");
        return 77;
    }
    try {
        DeviceContext device(0);
        auto model = load_model(artifact, models::LoadOptions{}, device);
        const Config& c = model->config();
        execution::Parameters parameters(*model);
        const std::int32_t H = static_cast<std::int32_t>(c.text.hidden_size);
        const std::int32_t blocks = static_cast<std::int32_t>(c.text.dspark.blocks);
        const std::int32_t B = static_cast<std::int32_t>(c.text.dspark.draft_positions);
        const std::int32_t vocab = static_cast<std::int32_t>(c.text.vocab_size);
        const std::int32_t rows = 8;
        std::vector<float> host(static_cast<std::size_t>(blocks) * H * rows);
        std::uint32_t state = 0xABCDEFu;
        for (auto& v : host) v = lcg(state);
        void* d_mh = nullptr;
        void* d_tokens = nullptr;
        void* d_conf = nullptr;
        if (cudaMalloc(&d_mh, host.size() * 4) != cudaSuccess ||
            cudaMalloc(&d_tokens, static_cast<std::size_t>(B) * 4) != cudaSuccess ||
            cudaMalloc(&d_conf, static_cast<std::size_t>(B) * 4) != cudaSuccess) {
            std::fprintf(stderr, "FAIL: cudaMalloc\n");
            return 1;
        }
        if (cudaMemcpy(d_mh, host.data(), host.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
            std::fprintf(stderr, "FAIL: cudaMemcpy main_hidden\n");
            return 1;
        }
        Tensor mh(d_mh, DType::FP32, {blocks * H, rows});
        Tensor tokens(d_tokens, DType::I32, {B});
        Tensor confidence(d_conf, DType::FP32, {1, B});
        WorkspaceArena arena(static_cast<std::size_t>(512) << 20);
        execution::draft_round(parameters, c, mh, rows, 100, rows, tokens, confidence, arena, nullptr);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            std::fprintf(stderr, "FAIL: draft_round: %s\n", cudaGetErrorString(cudaGetLastError()));
            return 1;
        }
        std::vector<std::int32_t> tok(static_cast<std::size_t>(B));
        std::vector<float> conf(static_cast<std::size_t>(B));
        if (cudaMemcpy(tok.data(), d_tokens, tok.size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(conf.data(), d_conf, conf.size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess) {
            std::fprintf(stderr, "FAIL: cudaMemcpy outputs\n");
            return 1;
        }
        bool ok = tok[0] == 100;
        for (std::int32_t i = 0; i < B; ++i) {
            if (tok[static_cast<std::size_t>(i)] < 0 || tok[static_cast<std::size_t>(i)] >= vocab) ok = false;
            if (!std::isfinite(conf[static_cast<std::size_t>(i)])) ok = false;
        }
        std::printf("deepseek_v41 draft: tokens [%d %d %d %d %d], confidence %.4g %.4g %.4g %.4g %.4g\n",
                    tok[0], tok[1], tok[2], tok[3], tok[4], conf[0], conf[1], conf[2], conf[3], conf[4]);
        if (!ok) {
            std::fprintf(stderr, "FAIL: the draft outputs violate the structural contract\n");
            return 1;
        }
        // Determinism: a second round with the same inputs gives the same tokens.
        execution::draft_round(parameters, c, mh, rows, 100, rows, tokens, confidence, arena, nullptr);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            std::fprintf(stderr, "FAIL: second draft_round\n");
            return 1;
        }
        std::vector<std::int32_t> tok2(static_cast<std::size_t>(B));
        if (cudaMemcpy(tok2.data(), d_tokens, tok2.size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess) {
            std::fprintf(stderr, "FAIL: cudaMemcpy second tokens\n");
            return 1;
        }
        if (tok2 != tok) {
            std::fprintf(stderr, "FAIL: the draft round is not deterministic\n");
            return 1;
        }
        std::printf("deepseek_v41 draft: PASS\n");
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        return 1;
    }
}
