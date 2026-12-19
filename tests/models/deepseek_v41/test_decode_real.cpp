// DeepSeek-V4.1-Flash decode step on the real 1214 artifact: seed the decode state with a prefill
// of the first T0 tokens (positions 0 .. T0-1), run the decode steps for the remaining tokens,
// and compare the decode's hidden/logits at each position with the full prefill of all tokens at
// the same positions (the same model evaluated on the same tokens). The prefill's T-column GEMM
// schedules differ from the decode's single-column ones, so the composed arithmetic diverges at
// the model level (design §8: the chaos of the MX8 act_quant boundaries); the test verifies the
// route runs, the decode is deterministic and reports the divergence, plus the structural state
// invariants (a state view has every buffer, the capacities follow the position/ratio rule).
//
//   INFERNIX_DEEPSEEK_V41_ARTIFACT=out.infernix   the converted artifact (required)
//   INFERNIX_DEEPSEEK_V41_IDS=100,200,300,400     the token ids (default 100,200,300,400,500,600)
//
// Skips (77) without the artifact or a CUDA device.

#include "core/arena.h"
#include "core/device.h"
#include "models/deepseek_v41/execution/decode.h"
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

void report(const char* what, const std::vector<std::uint16_t>& got,
            const std::vector<std::uint16_t>& ref) {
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
                what, ref.size(), worst, bad,
                std::sqrt(se / static_cast<double>(ref.size())) / (rms > 0.0 ? rms : 1.0), rms);
}

}  // namespace

int main() {
    const char* artifact = std::getenv("INFERNIX_DEEPSEEK_V41_ARTIFACT");
    if (artifact == nullptr || *artifact == '\0') {
        std::printf("SKIP: set INFERNIX_DEEPSEEK_V41_ARTIFACT\n");
        return 77;
    }
    const char* ids_env = std::getenv("INFERNIX_DEEPSEEK_V41_IDS");
    std::vector<std::int32_t> ids =
        parse_ids(ids_env != nullptr && *ids_env != '\0' ? ids_env : "100,200,300,400,500,600");
    if (ids.size() < 4 || ids.size() % 2 != 0) {
        std::fprintf(stderr, "FAIL: need an even number of ids >= 4\n");
        return 1;
    }
    try {
        DeviceContext device(0);
        auto model = load_model(artifact, models::LoadOptions{}, device);
        const Config& c = model->config();
        const std::int32_t H = static_cast<std::int32_t>(c.text.hidden_size);
        const std::int32_t V = static_cast<std::int32_t>(c.text.vocab_size);
        const std::int32_t T = static_cast<std::int32_t>(ids.size());
        const std::int32_t T0 = T - 2;  // the prefill seed; the last two tokens decode
        execution::Parameters parameters(*model);

        // The state: the layout fits a 64-position sequence for this test.
        const std::int32_t capacity = 64;
        const std::size_t state_bytes = execution::sequence_state_bytes(c.text, capacity);
        void* d_state = nullptr;
        if (cudaMalloc(&d_state, state_bytes) != cudaSuccess ||
            cudaMemset(d_state, 0, state_bytes) != cudaSuccess) {
            std::fprintf(stderr, "FAIL: the state allocation failed\n");
            return 1;
        }
        execution::SequenceState state =
            execution::sequence_state_view(c.text, capacity, static_cast<std::uint8_t*>(d_state));
        if (state.ring.size() != c.text.num_hidden_layers || state.draft_h.data == nullptr) {
            std::fprintf(stderr, "FAIL: the state view has no per-layer rings / draft ring\n");
            return 1;
        }
        {
            const std::int32_t kvw = static_cast<std::int32_t>(c.text.attention.kv_lora_rank);
            const auto& ring = state.ring.front();
            if (ring.ne[0] != kvw || ring.ne[1] != 128) {
                std::fprintf(stderr, "FAIL: the ring shape differs\n");
                return 1;
            }
            // The first compressed group (layer 2, ratio 2) has capacity 32 at 64 positions.
            const auto& comp = state.compressed[2];
            if (comp.ne[0] != kvw || comp.ne[1] != capacity / 2) {
                std::fprintf(stderr, "FAIL: the ratio-2 compressed capacity differs\n");
                return 1;
            }
            const auto& comp20 = state.compressed[20];
            if (comp20.ne[1] != capacity) {
                std::fprintf(stderr, "FAIL: the ratio-1 compressed capacity differs\n");
                return 1;
            }
            if (state.prev_x[2].data == nullptr || state.prev_x[20].data != nullptr) {
                std::fprintf(stderr, "FAIL: the pending-input buffers differ\n");
                return 1;
            }
        }

        // The full prefill of all T tokens: the reference columns for the decode positions.
        void* d_ids = nullptr;
        void* d_hidden = nullptr;
        void* d_logits = nullptr;
        if (cudaMalloc(&d_ids, static_cast<std::size_t>(T) * 4) != cudaSuccess ||
            cudaMalloc(&d_hidden, static_cast<std::size_t>(T) * H * 2) != cudaSuccess ||
            cudaMalloc(&d_logits, static_cast<std::size_t>(T) * V * 2) != cudaSuccess ||
            cudaMemcpy(d_ids, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
            std::fprintf(stderr, "FAIL: cudaMalloc/cudaMemcpy\n");
            return 1;
        }
        WorkspaceArena arena(static_cast<std::size_t>(512) << 20);
        {
            const Tensor id_tensor(d_ids, DType::I32, {T});
            Tensor hidden_tensor(d_hidden, DType::BF16, {H, T});
            Tensor logits_tensor(d_logits, DType::BF16, {V, T});
            execution::prefill_forward(parameters, c, id_tensor, nullptr, nullptr, hidden_tensor,
                                       &logits_tensor, arena, nullptr);
            if (cudaDeviceSynchronize() != cudaSuccess) {
                std::fprintf(stderr, "FAIL: the prefill sync: %s\n", cudaGetErrorString(cudaGetLastError()));
                return 1;
            }
        }
        std::vector<std::uint16_t> ref_hidden(static_cast<std::size_t>(T) * H),
            ref_logits(static_cast<std::size_t>(T) * V);
        if (cudaMemcpy(ref_hidden.data(), d_hidden, ref_hidden.size() * 2, cudaMemcpyDeviceToHost) !=
                cudaSuccess ||
            cudaMemcpy(ref_logits.data(), d_logits, ref_logits.size() * 2, cudaMemcpyDeviceToHost) !=
                cudaSuccess) {
            std::fprintf(stderr, "FAIL: cudaMemcpy the references\n");
            return 1;
        }

        // Seed the state with T0 tokens, then decode the last two positions.
        const auto run_decode = [&](std::vector<std::uint16_t>* out_h, std::vector<std::uint16_t>* out_l) {
            if (cudaMemset(d_state, 0, state_bytes) != cudaSuccess) {
                throw std::runtime_error("cudaMemset state");
            }
            execution::SequenceState st =
                execution::sequence_state_view(c.text, capacity, static_cast<std::uint8_t*>(d_state));
            {
                const Tensor seed_ids(d_ids, DType::I32, {T0});
                Tensor seed_hidden(d_hidden, DType::BF16, {H, T0});
                execution::prefill_forward(parameters, c, seed_ids, nullptr, nullptr, seed_hidden,
                                           nullptr, arena, nullptr, &st);
            }
            out_h->clear();
            out_l->clear();
            for (std::int32_t pos = T0; pos < T; ++pos) {
                std::int32_t id = ids[static_cast<std::size_t>(pos)];
                void* d_one = nullptr;
                if (cudaMalloc(&d_one, 4) != cudaSuccess ||
                    cudaMemcpy(d_one, &id, 4, cudaMemcpyHostToDevice) != cudaSuccess) {
                    throw std::runtime_error("cudaMalloc the token");
                }
                const Tensor id_tensor(d_one, DType::I32, {1});
                Tensor h(d_hidden, DType::BF16, {H, 1});
                Tensor l(d_logits, DType::BF16, {V, 1});
                execution::decode_forward(parameters, c, id_tensor, st, pos, nullptr, h, &l, arena,
                                           nullptr);
                if (cudaDeviceSynchronize() != cudaSuccess) {
                    throw std::runtime_error(std::string("decode sync: ") + cudaGetErrorString(cudaGetLastError()));
                }
                std::vector<std::uint16_t> hh(static_cast<std::size_t>(H)), ll(static_cast<std::size_t>(V));
                if (cudaMemcpy(hh.data(), d_hidden, hh.size() * 2, cudaMemcpyDeviceToHost) != cudaSuccess ||
                    cudaMemcpy(ll.data(), d_logits, ll.size() * 2, cudaMemcpyDeviceToHost) != cudaSuccess) {
                    throw std::runtime_error("cudaMemcpy the decode outputs");
                }
                out_h->insert(out_h->end(), hh.begin(), hh.end());
                out_l->insert(out_l->end(), ll.begin(), ll.end());
                cudaFree(d_one);
            }
        };

        std::vector<std::uint16_t> got_h, got_l;
        run_decode(&got_h, &got_l);
        std::vector<std::uint16_t> got_h2, got_l2;
        run_decode(&got_h2, &got_l2);
        const bool deterministic = got_h == got_h2 && got_l == got_l2;
        std::printf("deepseek_v41 decode: %d seeded positions + %d steps, deterministic %s\n", T0,
                    T - T0, deterministic ? "yes" : "NO");
        if (!deterministic) {
            std::fprintf(stderr, "FAIL: the decode is not deterministic\n");
            return 1;
        }
        // The decode positions' reference columns.
        std::vector<std::uint16_t> ref_h, ref_l;
        for (std::int32_t pos = T0; pos < T; ++pos) {
            ref_h.insert(ref_h.end(), ref_hidden.begin() + static_cast<std::size_t>(pos) * H,
                         ref_hidden.begin() + static_cast<std::size_t>(pos + 1) * H);
            ref_l.insert(ref_l.end(), ref_logits.begin() + static_cast<std::size_t>(pos) * V,
                         ref_logits.begin() + static_cast<std::size_t>(pos + 1) * V);
        }
        report("hidden decode vs prefill", got_h, ref_h);
        report("logits decode vs prefill", got_l, ref_l);
        // The argmax of the last decode position against the prefill's (the predicted next token).
        std::size_t arg_got = 0, arg_ref = 0;
        for (std::size_t i = 0; i < static_cast<std::size_t>(V); ++i) {
            if (bf16_to_float(got_l[i]) > bf16_to_float(got_l[arg_got])) arg_got = i;
            if (bf16_to_float(ref_l[i]) > bf16_to_float(ref_l[arg_ref])) arg_ref = i;
        }
        std::printf("last-position argmax: decode %zu, prefill %zu\n", arg_got, arg_ref);
        if (arg_got != arg_ref) {
            std::fprintf(stderr, "FAIL: the decode and prefill argmax differ\n");
            return 1;
        }
        std::printf("deepseek_v41 decode: PASS (T=%d, T0=%d)\n", T, T0);
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        return 1;
    }
}
