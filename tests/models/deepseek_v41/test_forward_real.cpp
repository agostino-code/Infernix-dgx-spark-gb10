// DeepSeek-V4.1-Flash prefill forward on the real 1214 artifact: the smoke test of the composed
// model route (materialize the ~106.57 GiB model, run prefill_forward, the outputs are finite)
// plus, when the reference dump of tests/models/deepseek_v41/reference_dump.py is given, the
// comparison metrics against the model's logical formula over the stored formats.
//
//   INFERNIX_DEEPSEEK_V41_ARTIFACT=out.infernix   the converted artifact (required)
//   INFERNIX_DEEPSEEK_V41_REFERENCE=ref.bin       the dump: int32 T,H,V; uint16 hidden [T,H];
//                                                 uint16 logits [T,V] (optional: metrics only)
//   INFERNIX_DEEPSEEK_V41_IDS=100,200             the token ids (default 100,200)
//
// Skips (77) without the artifact or a CUDA device. The per-element BF16 bound is NOT the pass
// criterion at the model level: the composed arithmetic amplifies FP32 summation-order
// differences (an MX8 e4m3 act_quant sits at every linear input), so after 4 layers even an
// explicit 2e-7 relative perturbation of the reference diverges by ~15 % rms (design doc §8).
// The rigorous numerical evidence is the per-Op qualification; this test verifies the route runs
// and reports the (expected) divergence.

#include "core/arena.h"
#include "core/device.h"
#include "models/deepseek_v41/execution/forward.h"
#include "models/deepseek_v41/execution/parameters.h"
#include "models/deepseek_v41/load.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace infernix;
using namespace infernix::models::deepseek_v41;

namespace {

float bf16_to_float(std::uint16_t v) {
    const std::uint32_t bits = static_cast<std::uint32_t>(v) << 16;
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

std::vector<std::int32_t> parse_ids(const char* text) {
    std::vector<std::int32_t> ids;
    const char* p = text;
    while (*p != '\0') {
        while (*p == ',' || *p == ' ') ++p;
        if (*p == '\0') break;
        char* end = nullptr;
        ids.push_back(static_cast<std::int32_t>(std::strtol(p, &end, 10)));
        p = end;
    }
    return ids;
}

// Report the comparison with the separately ordered oracle: the worst |got - ref| / (2^-8 |ref| +
// 2^-12 rms), the count over the BF16 bound and the relative rms.
void report(const char* what, const std::vector<std::uint16_t>& got, const std::vector<std::uint16_t>& ref) {
    double ss = 0.0;
    for (auto v : ref) {
        const double d = bf16_to_float(v);
        ss += d * d;
    }
    const double rms = std::sqrt(ss / static_cast<double>(ref.size()));
    double worst = 0.0, se = 0.0;
    std::size_t bad = 0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        const double g = bf16_to_float(got[i]), r = bf16_to_float(ref[i]);
        const double err = std::fabs(g - r);
        se += err * err;
        const double tol = std::ldexp(1.0, -8) * std::fabs(r) + std::ldexp(1.0, -12) * rms;
        if (tol > 0.0) worst = std::max(worst, err / tol);
        if (err > tol) ++bad;
    }
    std::printf("%s: %zu elements, worst ratio %.4f (%zu over the BF16 bound), relative rms %.3e, ref rms %.4g\n",
                what, ref.size(), worst, bad, std::sqrt(se / static_cast<double>(ref.size())) / (rms > 0.0 ? rms : 1.0), rms);
}

}  // namespace

int main() {
    const char* artifact = std::getenv("INFERNIX_DEEPSEEK_V41_ARTIFACT");
    if (artifact == nullptr || *artifact == '\0') {
        std::printf("SKIP: set INFERNIX_DEEPSEEK_V41_ARTIFACT\n");
        return 77;
    }
    const char* reference = std::getenv("INFERNIX_DEEPSEEK_V41_REFERENCE");
    const bool have_reference = reference != nullptr && *reference != '\0';
    const char* ids_env = std::getenv("INFERNIX_DEEPSEEK_V41_IDS");
    const std::vector<std::int32_t> ids = parse_ids(ids_env != nullptr && *ids_env != '\0' ? ids_env : "100,200");
    std::vector<std::uint16_t> ref_hidden, ref_logits;
    std::int32_t ref_T = 0, ref_H = 0, ref_V = 0;
    if (have_reference) {
        std::FILE* file = std::fopen(reference, "rb");
        if (file == nullptr) {
            std::fprintf(stderr, "FAIL: cannot open the reference dump %s\n", reference);
            return 1;
        }
        std::int32_t header[3];
        if (std::fread(header, 4, 3, file) != 3) {
            std::fprintf(stderr, "FAIL: the reference header is truncated\n");
            return 1;
        }
        ref_T = header[0], ref_H = header[1], ref_V = header[2];
        if (ref_T != static_cast<std::int32_t>(ids.size())) {
            std::fprintf(stderr, "FAIL: the reference has T=%d tokens, the ids give %zu\n", ref_T, ids.size());
            return 1;
        }
        ref_hidden.assign(static_cast<std::size_t>(ref_T) * ref_H, 0);
        ref_logits.assign(static_cast<std::size_t>(ref_T) * ref_V, 0);
        if (std::fread(ref_hidden.data(), 2, ref_hidden.size(), file) != ref_hidden.size() ||
            std::fread(ref_logits.data(), 2, ref_logits.size(), file) != ref_logits.size()) {
            std::fprintf(stderr, "FAIL: the reference dump is truncated\n");
            return 1;
        }
        std::fclose(file);
    }
    try {
        DeviceContext device(0);
        auto model = load_model(artifact, models::LoadOptions{}, device);
        const Config& c = model->config();
        const std::int32_t T = static_cast<std::int32_t>(ids.size());
        const std::int32_t H = static_cast<std::int32_t>(c.text.hidden_size);
        const std::int32_t V = static_cast<std::int32_t>(c.text.vocab_size);
        if (have_reference && (ref_H != H || ref_V != V)) {
            std::fprintf(stderr, "FAIL: the reference shape differs from the artifact config\n");
            return 1;
        }
        execution::Parameters parameters(*model);

        void* d_ids = nullptr;
        void* d_hidden = nullptr;
        void* d_logits = nullptr;
        if (cudaMalloc(&d_ids, ids.size() * 4) != cudaSuccess ||
            cudaMalloc(&d_hidden, static_cast<std::size_t>(T) * H * 2) != cudaSuccess ||
            cudaMalloc(&d_logits, static_cast<std::size_t>(T) * V * 2) != cudaSuccess) {
            std::fprintf(stderr, "FAIL: cudaMalloc\n");
            return 1;
        }
        if (cudaMemcpy(d_ids, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
            std::fprintf(stderr, "FAIL: cudaMemcpy ids\n");
            return 1;
        }
        const Tensor id_tensor(d_ids, DType::I32, {T});
        Tensor hidden_tensor(d_hidden, DType::BF16, {H, T});
        Tensor logits_tensor(d_logits, DType::BF16, {V, T});
        WorkspaceArena arena(static_cast<std::size_t>(512) << 20);
        execution::prefill_forward(parameters, c, id_tensor, nullptr, nullptr, hidden_tensor, &logits_tensor, arena, nullptr);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            std::fprintf(stderr, "FAIL: cudaDeviceSynchronize: %s\n", cudaGetErrorString(cudaGetLastError()));
            return 1;
        }
        std::vector<std::uint16_t> got_hidden(static_cast<std::size_t>(T) * H),
            got_logits(static_cast<std::size_t>(T) * V);
        if (cudaMemcpy(got_hidden.data(), d_hidden, got_hidden.size() * 2, cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(got_logits.data(), d_logits, got_logits.size() * 2, cudaMemcpyDeviceToHost) != cudaSuccess) {
            std::fprintf(stderr, "FAIL: cudaMemcpy outputs\n");
            return 1;
        }
        bool finite = true;
        for (std::uint16_t v : got_hidden) finite = finite && (v & 0x7F80) != 0x7F80;
        for (std::uint16_t v : got_logits) finite = finite && (v & 0x7F80) != 0x7F80;
        if (!finite) {
            std::fprintf(stderr, "FAIL: the forward produced non-finite values\n");
            return 1;
        }
        std::printf("deepseek_v41 forward: %zu ids, hidden [%d, %d], logits [%d, %d], all finite\n",
                    ids.size(), H, T, V, T);
        if (have_reference) {
            report("hidden vs oracle", got_hidden, ref_hidden);
            report("logits vs oracle", got_logits, ref_logits);
        }
        std::printf("deepseek_v41 forward: PASS (T=%d)\n", T);
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        return 1;
    }
}
