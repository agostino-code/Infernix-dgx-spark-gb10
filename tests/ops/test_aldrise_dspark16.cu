// The ALDRISE Q4-DSpark-16 drafter Ops (include/infernix/ops/aldrise_dspark16.h) against independent
// FP64 oracles of the reference arithmetic (aldrise-qwen4-spark src/q4_arch_kernels.cuh, the
// q4_dspark_* kernels). The BF16 rounding points the reference defines (the conditioning projections,
// the Engram modulation, the INT8 quantization) are semantic boundaries the oracle applies too;
// everything else is FP64. Criteria (stated before the run):
//   condition: |gpu - ref| <= 2^-8 |ref| + 2^-10 max|ref| (half a BF16 ulp, the FP32 sums);
//   engram: esc within 2^-20 relative; each INT8 code the oracle's round-half-to-even of the exact
//     quotient, allowing a unit difference only when the quotient lies within 1e-3 of a half-integer
//     (the implementation's rsqrtf approximation);
//   markov_score_topk: the top-16 sub-vocabulary ids the oracle's argmax (larger id on ties), each
//     log-probability within 2^-6 of the oracle's full-vocabulary log-softmax;
//   select: the remapped candidate ids and the draft the oracle's, each probability and the top-1
//     confidence within 2^-6, and the Engram history the oracle's roll.
#include "infernix/ops/aldrise_dspark16.h"
#include "ops/common/canonical_math.h"
#include "ops/op_family.h"
#include "ops/op_tester.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace canon = infernix::ops::canon;
namespace ald   = infernix::ops::aldrise;
using infernix::test::cuda_check;

namespace {

constexpr int H = 2048;
int g_failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++g_failures;
    }
}

template <class T>
T* upload(const std::vector<T>& v) {
    T* p = nullptr;
    cuda_check(cudaMalloc(&p, std::max<std::size_t>(v.size(), 1) * sizeof(T)), "cudaMalloc");
    cuda_check(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
    return p;
}
template <class T>
std::vector<T> download(const T* p, std::size_t n) {
    std::vector<T> v(n);
    cuda_check(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost), "download");
    return v;
}
template <class T>
T* zeros(std::size_t n) {
    T* p = nullptr;
    cuda_check(cudaMalloc(&p, std::max<std::size_t>(n, 1) * sizeof(T)), "cudaMalloc");
    cuda_check(cudaMemset(p, 0, std::max<std::size_t>(n, 1) * sizeof(T)), "cudaMemset");
    return p;
}

double bf(std::uint16_t v) { return canon::bf16_to_f32(v); }
std::uint16_t rb(double x) { return canon::f32_to_bf16_rn(static_cast<float>(x)); }
float bff(float x) { return canon::bf16_to_f32(canon::f32_to_bf16_rn(x)); }

std::uint64_t mix62(std::uint64_t x, std::uint64_t p1, std::uint64_t p2, std::uint64_t sm) {
    constexpr std::uint64_t M = 0x3FFFFFFFFFFFFFFFULL;
    x = (x * p1) & M;
    x = (x ^ (x >> 29)) & M;
    x = (x * p2) & M;
    x = (x ^ (x >> 25)) & M;
    return x & sm;
}
std::uint64_t chain62(std::uint64_t prev, std::uint64_t tok, std::uint64_t seed, std::uint64_t mul) {
    constexpr std::uint64_t M = 0x3FFFFFFFFFFFFFFFULL;
    std::uint64_t x = ((prev ^ seed) * mul) & M;
    x = (x ^ (x >> 29)) & M;
    return (x ^ tok) & M;
}

// The conditioning oracle.
void condition_oracle(const std::vector<std::uint16_t>& tap5, const std::vector<std::uint16_t>& hc4,
                      const std::vector<std::uint16_t>& fc, const std::vector<std::uint16_t>& fc_hc4,
                      const std::vector<std::uint16_t>& norm, int columns, int taps, int hidden,
                      std::vector<std::uint16_t>& out) {
    out.resize(columns * hidden);
    const int tap_width = taps * hidden;
    const int hc4_width = 4 * hidden;
    for (int c = 0; c < columns; ++c) {
        std::vector<double> sum(hidden, 0.0);
        for (int i = 0; i < hidden; ++i) {
            double fc_acc = 0.0, hc4_acc = 0.0;
            for (int j = 0; j < tap_width; ++j) {
                fc_acc += bf(fc[i * tap_width + j]) * bf(tap5[c * tap_width + j]);
            }
            for (int j = 0; j < hc4_width; ++j) {
                hc4_acc += bf(fc_hc4[i * hc4_width + j]) * bf(hc4[c * hc4_width + j]);
            }
            sum[i] = bf(rb(fc_acc)) + bf(rb(hc4_acc));
        }
        double mean_sq = 0.0;
        for (int i = 0; i < hidden; ++i) { mean_sq += sum[i] * sum[i]; }
        const double rms = 1.0 / std::sqrt(mean_sq / hidden + 1e-6);
        for (int i = 0; i < hidden; ++i) { out[c * hidden + i] = rb(sum[i] * rms * bf(norm[i])); }
    }
}

} // namespace

static void condition_case() {
    constexpr int columns = 2, taps = 2, hidden = H;
    const int tap_width = taps * hidden;
    const int hc4_width = 4 * hidden;

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0F, 1.0F);
    std::vector<std::uint16_t> tap5(columns * tap_width), hc4(columns * hc4_width);
    std::vector<std::uint16_t> fc(hidden * tap_width), fc_hc4(hidden * hc4_width), norm(hidden);
    for (auto& v : tap5) v = rb(dist(rng));
    for (auto& v : hc4) v = rb(dist(rng));
    for (auto& v : fc) v = rb(dist(rng));
    for (auto& v : fc_hc4) v = rb(dist(rng));
    for (auto& v : norm) v = rb(dist(rng));

    std::uint16_t* d_tap5 = upload(tap5);
    std::uint16_t* d_hc4 = upload(hc4);
    std::uint16_t* d_fc = upload(fc);
    std::uint16_t* d_fc_hc4 = upload(fc_hc4);
    std::uint16_t* d_norm = upload(norm);
    std::uint16_t* d_out = zeros<std::uint16_t>(static_cast<std::size_t>(columns * hidden));

    ald::DSpark16ConditionArgs args;
    args.tap5 = d_tap5;
    args.hc4 = d_hc4;
    args.columns = columns;
    args.hidden = hidden;
    args.fc = d_fc;
    args.fc_hc4 = d_fc_hc4;
    args.norm = d_norm;
    args.out = d_out;
    args.taps = taps;
    args.eps = 1e-6F;
    ald::dspark16_condition(args, 0);
    cuda_check(cudaDeviceSynchronize(), "condition sync");

    std::vector<std::uint16_t> gpu_out = download(d_out, columns * hidden);
    std::vector<std::uint16_t> ref_out;
    condition_oracle(tap5, hc4, fc, fc_hc4, norm, columns, taps, hidden, ref_out);

    double max_ref = 0.0;
    for (auto v : ref_out) { max_ref = std::max(max_ref, std::fabs(bf(v))); }
    const double tol_base = std::pow(2.0, -8), tol_floor = std::pow(2.0, -10);
    int bad = 0;
    for (std::size_t i = 0; i < gpu_out.size() && bad < 8; ++i) {
        const double gpu = bf(gpu_out[i]), ref = bf(ref_out[i]);
        const double tol = tol_base * std::fabs(ref) + tol_floor * max_ref;
        if (std::fabs(gpu - ref) > tol) { ++bad; }
    }
    check(bad == 0, "condition mismatch");

    cudaFree(d_tap5); cudaFree(d_hc4); cudaFree(d_fc); cudaFree(d_fc_hc4); cudaFree(d_norm); cudaFree(d_out);
}

static void engram_case() {
    constexpr int columns = 3, rank = 256, gate_dim = 64, vocab = 4096;
    constexpr int slots_34 = 1024, slots_56 = 2048; // distinct, both powers of two (the hash masks)

    std::mt19937 rng(123);
    std::uniform_real_distribution<float> dist(-1.0F, 1.0F);

    std::vector<float> hp(rank * columns), q34(gate_dim * columns), q56(gate_dim * columns);
    std::vector<std::int32_t> history(columns * 5);
    for (auto& v : hp) v = dist(rng);
    for (auto& v : q34) v = dist(rng);
    for (auto& v : q56) v = dist(rng);
    for (auto& v : history) v = static_cast<std::int32_t>(rng() % vocab);

    std::vector<std::uint16_t> t34(4 * slots_34 * rank), t56(4 * slots_56 * rank);
    std::vector<std::uint16_t> sel_pred_cb(vocab * rank);
    std::vector<std::uint16_t> k_proj(gate_dim * rank), k_proj_56(gate_dim * rank);
    float gate_scalars[4];
    for (auto& v : t34) v = rb(dist(rng));
    for (auto& v : t56) v = rb(dist(rng));
    for (auto& v : sel_pred_cb) v = rb(dist(rng));
    for (auto& v : k_proj) v = rb(dist(rng));
    for (auto& v : k_proj_56) v = rb(dist(rng));
    for (auto& g : gate_scalars) g = dist(rng);

    // The oracle.
    std::vector<std::int8_t> ref_ei8(columns * rank);
    std::vector<float> ref_esc(columns);
    for (int c = 0; c < columns; ++c) {
        const std::int32_t t1 = history[c * 5 + 4], t2 = history[c * 5 + 3], t3 = history[c * 5 + 2],
                           t4 = history[c * 5 + 1], t5 = history[c * 5 + 0];
        const std::uint64_t sm34 = slots_34 - 1, sm56 = slots_56 - 1;
        const std::uint64_t a1 = static_cast<std::uint64_t>(t1) & 0x3FFFFULL;
        const std::uint64_t a2 = static_cast<std::uint64_t>(t2) & 0x3FFFFULL;
        const std::uint64_t a3 = static_cast<std::uint64_t>(t3) & 0x3FFFFULL;
        const std::uint64_t a4 = static_cast<std::uint64_t>(t4) & 0x3FFFFULL;
        const std::uint64_t a5 = static_cast<std::uint64_t>(t5) & 0x3FFFFULL;
        const std::uint64_t key2 = (a2 << 18) | a1, key3 = (a3 << 36) | key2;
        const std::uint64_t key4 = chain62(key3, a4, 0x243F6A8885A308D3ULL, 0x13198A2E03707345ULL);
        const std::uint64_t key5 = chain62(key4, a5, 0x2B7E151628AED2A7ULL, 0x3C6EF372FE94F82BULL);
        const std::uint64_t h3a = mix62(key2 ^ 0x1A2B3C4D5E6F7081ULL, 0x2545F4914F6CDD1DULL, 0x369DEA0F31A53F85ULL, sm34);
        const std::uint64_t h3b = mix62(key2 ^ 0x2938475610293847ULL, 0x1D8E4E27C47D124FULL, 0x27BB2EE687B0B0FDULL, sm34);
        const std::uint64_t h4a = mix62(key3 ^ 0x3141592653589793ULL, 0x21F0AAAD1B873593ULL, 0x1E35A7BD29A5B7C5ULL, sm34);
        const std::uint64_t h4b = mix62(key3 ^ 0x0F1E2D3C4B5A6978ULL, 0x3243F6A8885A308DULL, 0x13198A2E03707345ULL, sm34);
        const std::uint64_t h5a = mix62(key4 ^ 0x1428571428571429ULL, 0x2A5B7C9D1E3F5071ULL, 0x3719283746556473ULL, sm56);
        const std::uint64_t h5b = mix62(key4 ^ 0x2F1E0D9C8B7A6957ULL, 0x19B8A79685746351ULL, 0x2C3D4E5F60718293ULL, sm56);
        const std::uint64_t h6a = mix62(key5 ^ 0x336699CCFF001123ULL, 0x2718281828459045ULL, 0x1618033988749895ULL, sm56);
        const std::uint64_t h6b = mix62(key5 ^ 0x0D1E2F3A4B5C6D79ULL, 0x3579BDF13579BDF1ULL, 0x1F2E3D4C5B6A7987ULL, sm56);
        std::vector<float> e34(rank), e56(rank);
        for (int r = 0; r < rank; ++r) {
            const double v34 = 0.5 * ((bf(t34[h3a * rank + r]) + bf(t34[(slots_34 + h3b) * rank + r])) +
                                      (bf(t34[(2 * slots_34 + h4a) * rank + r]) + bf(t34[(3 * slots_34 + h4b) * rank + r])));
            const double v56 = 0.5 * ((bf(t56[h5a * rank + r]) + bf(t56[(slots_56 + h5b) * rank + r])) +
                                      (bf(t56[(2 * slots_56 + h6a) * rank + r]) + bf(t56[(3 * slots_56 + h6b) * rank + r])));
            e34[r] = static_cast<float>(v34);
            e56[r] = static_cast<float>(v56);
        }
        std::vector<float> k34(gate_dim), k56(gate_dim);
        for (int g = 0; g < gate_dim; ++g) {
            float sum = 0.0F;
            for (int cc = 0; cc < rank; cc += 2) {
                sum = std::fma(bf(k_proj[g * rank + cc]), e34[cc],
                               std::fma(bf(k_proj[g * rank + cc + 1]), e34[cc + 1], sum));
            }
            k34[g] = sum;
            sum = 0.0F;
            for (int cc = 0; cc < rank; cc += 2) {
                sum = std::fma(bf(k_proj_56[g * rank + cc]), e56[cc],
                               std::fma(bf(k_proj_56[g * rank + cc + 1]), e56[cc + 1], sum));
            }
            k56[g] = sum;
        }
        // The gates (one warp each): RMSNorm both sides over the gate width, dot, sigmoid.
        auto gate = [&](const float* q, const float* k, float gs, float gb) {
            double qsq = 0.0, ksq = 0.0, dot = 0.0;
            for (int g = 0; g < gate_dim; ++g) { qsq += q[g] * q[g]; ksq += k[g] * k[g]; }
            const double qr = 1.0 / std::sqrt(qsq / gate_dim + 1e-6);
            const double kr = 1.0 / std::sqrt(ksq / gate_dim + 1e-6);
            for (int g = 0; g < gate_dim; ++g) { dot += (q[g] * qr) * (k[g] * kr); }
            return 1.0 / (1.0 + std::exp(-((dot / gate_dim) * gs + gb)));
        };
        std::vector<float> qc(gate_dim), qc56(gate_dim);
        for (int g = 0; g < gate_dim; ++g) {
            qc[g] = q34[c * gate_dim + g];
            qc56[g] = q56[c * gate_dim + g];
        }
        const double g34 = gate(qc.data(), k34.data(), gate_scalars[0], gate_scalars[1]);
        const double g56 = gate(qc56.data(), k56.data(), gate_scalars[2], gate_scalars[3]);

        std::vector<float> e_r(rank);
        const std::int32_t t1_cl = std::max(0, std::min(vocab - 1, t1));
        for (int r = 0; r < rank; ++r) {
            const float p1 = bf(sel_pred_cb[t1_cl * rank + r]);
            float e = bff(p1 * hp[c * rank + r]);
            const float eng = bff(static_cast<float>(g34) * e34[r] + static_cast<float>(g56) * e56[r]);
            e_r[r] = bff(e + eng);
        }
        float mx = 0.0F;
        for (int r = 0; r < rank; ++r) { mx = std::max(mx, std::fabs(e_r[r])); }
        const float esc = std::max(mx * (1.0F / 127.0F), 1e-8F);
        ref_esc[c] = esc;
        for (int r = 0; r < rank; ++r) {
            const float scaled = e_r[r] * (1.0F / esc);
            const int rounded = static_cast<int>(std::nearbyint(static_cast<double>(scaled)));
            const int code = std::max(-127, std::min(127, rounded));
            ref_ei8[c * rank + r] = static_cast<std::int8_t>(code);
        }
    }

    const std::uint16_t* table_ptr[8];
    std::vector<std::uint16_t> tables_storage;
    tables_storage.insert(tables_storage.end(), t34.begin(), t34.end());
    tables_storage.insert(tables_storage.end(), t56.begin(), t56.end());
    table_ptr[0] = tables_storage.data();
    table_ptr[1] = tables_storage.data() + slots_34 * rank;
    table_ptr[2] = tables_storage.data() + 2 * slots_34 * rank;
    table_ptr[3] = tables_storage.data() + 3 * slots_34 * rank;
    table_ptr[4] = tables_storage.data() + 4 * slots_34 * rank;
    table_ptr[5] = tables_storage.data() + 4 * slots_34 * rank + slots_56 * rank;
    table_ptr[6] = tables_storage.data() + 4 * slots_34 * rank + 2 * slots_56 * rank;
    table_ptr[7] = tables_storage.data() + 4 * slots_34 * rank + 3 * slots_56 * rank;

    std::uint16_t* d_tables = upload(tables_storage);
    std::uint16_t* d_sel_pred_cb = upload(sel_pred_cb);
    std::uint16_t* d_k_proj = upload(k_proj);
    std::uint16_t* d_k_proj_56 = upload(k_proj_56);
    float* d_hp = upload(hp);
    float* d_q34 = upload(q34);
    float* d_q56 = upload(q56);
    std::int32_t* d_history = upload(history);
    std::int8_t* d_ei8 = zeros<std::int8_t>(static_cast<std::size_t>(columns * rank));
    float* d_esc = zeros<float>(static_cast<std::size_t>(columns));

    ald::DSpark16EngramArgs engram_args;
    engram_args.hp = d_hp;
    engram_args.q34 = d_q34;
    engram_args.q56 = d_q56;
    engram_args.sel_pred_cb = d_sel_pred_cb;
    engram_args.history = d_history;
    for (int t = 0; t < 8; ++t) {
        engram_args.engram_tables[t] = d_tables + (table_ptr[t] - tables_storage.data());
    }
    engram_args.k_proj = d_k_proj;
    engram_args.k_proj_56 = d_k_proj_56;
    engram_args.gate_scale = gate_scalars[0];
    engram_args.gate_bias = gate_scalars[1];
    engram_args.gate_scale_56 = gate_scalars[2];
    engram_args.gate_bias_56 = gate_scalars[3];
    engram_args.slots_34 = slots_34;
    engram_args.slots_56 = slots_56;
    engram_args.columns = columns;
    engram_args.rank = rank;
    engram_args.vocab = vocab;
    engram_args.gate_dim = gate_dim;
    engram_args.ei8 = d_ei8;
    engram_args.esc = d_esc;
    ald::dspark16_engram(engram_args, 0);
    cuda_check(cudaDeviceSynchronize(), "engram sync");

    std::vector<std::int8_t> gpu_ei8 = download(d_ei8, columns * rank);
    std::vector<float> gpu_esc = download(d_esc, columns);
    for (int c = 0; c < columns; ++c) {
        check(std::fabs(gpu_esc[c] - ref_esc[c]) <= std::fabs(ref_esc[c]) * std::pow(2.0, -20), "engram esc mismatch");
        int bad = 0;
        for (int r = 0; r < rank; ++r) {
            if (gpu_ei8[c * rank + r] == ref_ei8[c * rank + r]) { continue; }
            if (bad < 4) {
                std::fprintf(stderr, "engram code %d: %d vs %d\n", c * rank + r, gpu_ei8[c * rank + r],
                             ref_ei8[c * rank + r]);
            }
            ++bad;
        }
        check(bad == 0, "engram ei8 mismatch");
    }

    cudaFree(d_tables); cudaFree(d_sel_pred_cb); cudaFree(d_k_proj); cudaFree(d_k_proj_56);
    cudaFree(d_hp); cudaFree(d_q34); cudaFree(d_q56); cudaFree(d_history); cudaFree(d_ei8); cudaFree(d_esc);
}

static void markov_score_topk_case(int draft_vocab = 32768, int markov_vocab = 30000) {
    constexpr int columns = 3, rank = 256, pitch = 5;
    constexpr float inv_temp = 1.0F, ext_bias = -0.65F;

    std::mt19937 rng(456U + static_cast<unsigned int>(draft_vocab));
    std::uniform_real_distribution<float> dist(-1.0F, 1.0F);

    // base is one contiguous [draft_vocab] vector per column, the head GEMM's layout.
    std::vector<std::uint16_t> base(draft_vocab * columns);
    std::vector<std::int32_t> markov_q8(markov_vocab * (rank / 4));
    std::vector<float> markov_sc(markov_vocab);
    std::vector<std::int8_t> ei8(columns * rank);
    std::vector<float> esc(columns);
    for (auto& v : base) v = rb(dist(rng));
    for (auto& w : markov_q8) {
        const std::uint32_t b0 = static_cast<std::uint32_t>(rng() & 0xFFU);
        const std::uint32_t b1 = static_cast<std::uint32_t>(rng() & 0xFFU);
        const std::uint32_t b2 = static_cast<std::uint32_t>(rng() & 0xFFU);
        const std::uint32_t b3 = static_cast<std::uint32_t>(rng() & 0xFFU);
        w = static_cast<std::int32_t>(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
    }
    // The calibrated scales the artifact stores: the Markov term is O(1), so the log-probabilities
    // are O(1) and the FP32 output has ~1e-6 of headroom.
    for (auto& v : markov_sc) v = std::fabs(dist(rng)) * 1e-5F + 1e-6F;
    for (auto& v : ei8) v = static_cast<std::int8_t>(rng() % 256 - 128);
    for (auto& v : esc) v = std::fabs(dist(rng)) + 0.5F;

    std::vector<std::int32_t> ref_ids(16 * columns);
    std::vector<float> ref_lp(16 * columns);
    for (int c = 0; c < columns; ++c) {
        std::vector<double> scores(draft_vocab);
        for (int v = 0; v < draft_vocab; ++v) {
            const double b = bf(base[c * draft_vocab + v]);
            if (v < markov_vocab) {
                int acc = 0;
                for (int r = 0; r < rank; r += 4) {
                    const std::uint32_t packed = static_cast<std::uint32_t>(markov_q8[v * (rank / 4) + (r / 4)]);
                    const std::int32_t w0 = static_cast<std::int8_t>(packed & 0xFFU);
                    const std::int32_t w1 = static_cast<std::int8_t>((packed >> 8) & 0xFFU);
                    const std::int32_t w2 = static_cast<std::int8_t>((packed >> 16) & 0xFFU);
                    const std::int32_t w3 = static_cast<std::int8_t>((packed >> 24) & 0xFFU);
                    const std::int32_t e0 = ei8[c * rank + r], e1 = ei8[c * rank + r + 1],
                                       e2 = ei8[c * rank + r + 2], e3 = ei8[c * rank + r + 3];
                    acc += w0 * e0 + w1 * e1 + w2 * e2 + w3 * e3;
                }
                scores[v] = (b + static_cast<double>(acc) * markov_sc[v] * esc[c]) * inv_temp;
            } else {
                scores[v] = (b + ext_bias) * inv_temp;
            }
        }
        double gmax = -1e300, gsum = 0.0;
        for (int v = 0; v < draft_vocab; ++v) {
            if (scores[v] > gmax) { gmax = scores[v]; }
        }
        for (int v = 0; v < draft_vocab; ++v) { gsum += std::exp(scores[v] - gmax); }
        const double log_z = gmax + std::log(gsum);
        std::vector<int> used(draft_vocab, 0);
        for (int k = 0; k < 16; ++k) {
            int best = -1;
            for (int v = 0; v < draft_vocab; ++v) {
                if (used[v]) { continue; }
                if (best < 0 || scores[v] > scores[best] || (scores[v] == scores[best] && v > best)) { best = v; }
            }
            used[best] = 1;
            ref_ids[c * 16 + k] = best;
            ref_lp[c * 16 + k] = static_cast<float>(scores[best] - log_z);
        }
    }

    std::uint16_t* d_base = upload(base);
    std::int32_t* d_q8 = upload(markov_q8);
    float* d_sc = upload(markov_sc);
    std::int8_t* d_ei8 = upload(ei8);
    float* d_esc = upload(esc);
    std::int32_t* d_ids = zeros<std::int32_t>(static_cast<std::size_t>(16 * pitch));
    float* d_lp = zeros<float>(static_cast<std::size_t>(16 * pitch));
    const std::size_t scratch_bytes = ald::dspark16_markov_scratch_bytes(columns, draft_vocab);
    std::uint8_t* d_scratch = zeros<std::uint8_t>(scratch_bytes);

    ald::DSpark16MarkovArgs args;
    args.base = d_base;
    args.markov_q8 = d_q8;
    args.markov_sc = d_sc;
    args.ei8 = d_ei8;
    args.esc = d_esc;
    args.columns = columns;
    args.draft_vocab = draft_vocab;
    args.markov_vocab = markov_vocab;
    args.rank = rank;
    args.pitch = pitch;
    args.inv_temp = inv_temp;
    args.ext_bias = ext_bias;
    args.scratch = d_scratch;
    args.cand_ids = d_ids;
    args.cand_lprobs = d_lp;
    ald::dspark16_markov_score_topk(args, 0);
    cuda_check(cudaDeviceSynchronize(), "markov sync");

    std::vector<std::int32_t> gpu_ids = download(d_ids, 16 * pitch);
    std::vector<float> gpu_lp = download(d_lp, 16 * pitch);
    for (int c = 0; c < columns; ++c) {
        int id_bad = 0, lp_bad = 0;
        for (int k = 0; k < 16; ++k) {
            if (gpu_ids[k * pitch + c] != ref_ids[c * 16 + k]) {
                if (id_bad < 4) {
                    std::fprintf(stderr, "markov cand %d/%d: %d vs %d\n", c, k, gpu_ids[k * pitch + c], ref_ids[c * 16 + k]);
                }
                ++id_bad;
            }
            const double lp_tol = std::pow(2.0, -6) * (1.0 + std::fabs(static_cast<double>(ref_lp[c * 16 + k])));
            if (std::fabs(gpu_lp[k * pitch + c] - ref_lp[c * 16 + k]) > lp_tol) {
                if (lp_bad < 4) {
                    std::fprintf(stderr, "markov lp %d/%d: %.7f vs %.7f (d=%.2e)\n", c, k,
                                 static_cast<double>(gpu_lp[k * pitch + c]),
                                 static_cast<double>(ref_lp[c * 16 + k]),
                                 std::fabs(gpu_lp[k * pitch + c] - ref_lp[c * 16 + k]));
                }
                ++lp_bad;
            }
        }
        check(id_bad == 0, "markov cand_id mismatch");
        check(lp_bad == 0, "markov cand_lprob mismatch");
    }

    cudaFree(d_base); cudaFree(d_q8); cudaFree(d_sc); cudaFree(d_ei8); cudaFree(d_esc);
    cudaFree(d_ids); cudaFree(d_lp); cudaFree(d_scratch);
}

static void select_case() {
    constexpr int columns = 5, candidates = 16, pitch = 7;

    std::mt19937 rng(789);
    std::uniform_real_distribution<float> dist(-5.0F, 0.0F);
    std::uniform_int_distribution<int> sub_dist(0, 4095);

    std::vector<float> lp(candidates * pitch, 0.0F);
    std::vector<std::int32_t> ids(candidates * pitch, 0);
    std::vector<std::int32_t> sub_ids(4096);
    std::vector<std::int32_t> history(5 * columns);
    for (auto& v : sub_ids) v = static_cast<std::int32_t>(rng() % 248320);
    for (int c = 0; c < columns; ++c) {
        for (int k = 0; k < candidates; ++k) {
            lp[k * pitch + c] = dist(rng);
            ids[k * pitch + c] = sub_dist(rng);
        }
        for (int h = 0; h < 5; ++h) { history[c * 5 + h] = static_cast<std::int32_t>(rng() % 1000); }
    }

    std::vector<std::int32_t> ref_cand(candidates * pitch, 0);
    std::vector<std::int32_t> ref_draft(columns);
    std::vector<float> ref_q(candidates * pitch, 0.0F);
    std::vector<float> ref_conf(columns);
    std::vector<std::int32_t> ref_hist = history;
    for (int c = 0; c < columns; ++c) {
        double best = -1e30;
        int which = 0;
        for (int k = 0; k < candidates; ++k) {
            if (lp[k * pitch + c] > best) { best = lp[k * pitch + c]; which = k; }
        }
        double sum = 0.0;
        for (int k = 0; k < candidates; ++k) { sum += std::exp(static_cast<double>(lp[k * pitch + c]) - best); }
        for (int k = 0; k < candidates; ++k) {
            ref_cand[k * pitch + c] = sub_ids[ids[k * pitch + c]];
            ref_q[k * pitch + c] = static_cast<float>(std::exp(static_cast<double>(lp[k * pitch + c]) - best) / sum);
        }
        ref_draft[c] = ref_cand[which * pitch + c];
        ref_conf[c] = static_cast<float>(std::min(1.0, std::max(1e-4, std::exp(best))));
        ref_hist[c * 5 + 0] = history[c * 5 + 1];
        ref_hist[c * 5 + 1] = history[c * 5 + 2];
        ref_hist[c * 5 + 2] = history[c * 5 + 3];
        ref_hist[c * 5 + 3] = history[c * 5 + 4];
        ref_hist[c * 5 + 4] = ref_draft[c];
    }

    float* d_lp = upload(lp);
    std::int32_t* d_ids = upload(ids);
    std::int32_t* d_sub = upload(sub_ids);
    std::int32_t* d_hist = upload(history);
    std::int32_t* d_cand = zeros<std::int32_t>(static_cast<std::size_t>(candidates * pitch));
    std::int32_t* d_draft = zeros<std::int32_t>(static_cast<std::size_t>(columns));
    float* d_q = zeros<float>(static_cast<std::size_t>(candidates * pitch));
    float* d_conf = zeros<float>(static_cast<std::size_t>(columns));

    ald::DSpark16SelectArgs args;
    args.cand_lprobs = d_lp;
    args.cand_ids = d_ids;
    args.sub_ids = d_sub;
    args.columns = columns;
    args.pitch = pitch;
    args.candidates = d_cand;
    args.drafts = d_draft;
    args.proposal_q = d_q;
    args.confidence = d_conf;
    args.history = d_hist;
    ald::dspark16_select(args, 0);
    cuda_check(cudaDeviceSynchronize(), "select sync");

    std::vector<std::int32_t> gpu_cand = download(d_cand, candidates * pitch);
    std::vector<std::int32_t> gpu_draft = download(d_draft, columns);
    std::vector<float> gpu_q = download(d_q, candidates * pitch);
    std::vector<float> gpu_conf = download(d_conf, columns);
    std::vector<std::int32_t> gpu_hist = download(d_hist, 5 * columns);

    int cand_bad = 0, q_bad = 0, conf_bad = 0, hist_bad = 0;
    for (int c = 0; c < columns; ++c) {
        check(gpu_draft[c] == ref_draft[c], "select draft mismatch");
        check(std::fabs(gpu_conf[c] - ref_conf[c]) <= std::pow(2.0, -6), "select confidence mismatch");
        for (int k = 0; k < candidates; ++k) {
            if (gpu_cand[c * candidates + k] != ref_cand[k * pitch + c]) { ++cand_bad; }
            if (std::fabs(gpu_q[c * candidates + k] - ref_q[k * pitch + c]) > std::pow(2.0, -6)) { ++q_bad; }
        }
        for (int h = 0; h < 5 && hist_bad < 4; ++h) {
            if (gpu_hist[c * 5 + h] != ref_hist[c * 5 + h]) {
                std::fprintf(stderr, "select hist %d/%d: %d vs %d\n", c, h, gpu_hist[c * 5 + h], ref_hist[c * 5 + h]);
                ++hist_bad;
            }
        }
        (void)conf_bad;
    }
    check(cand_bad == 0, "select candidate mismatch");
    check(q_bad == 0, "select proposal_q mismatch");
    check(hist_bad == 0, "select history mismatch");

    cudaFree(d_lp); cudaFree(d_ids); cudaFree(d_sub); cudaFree(d_hist);
    cudaFree(d_cand); cudaFree(d_draft); cudaFree(d_q); cudaFree(d_conf);
}

// prep_pass2: unmask the first `unmasked` draft tokens of each row into block columns
// 1..unmasked of the [width][batch] ids plane; anchor column and mask tail untouched.
void prep_pass2_case() {
    constexpr std::int32_t width = 16, batch = 3, pitch = 15, unmasked = 3;
    std::vector<std::int32_t> ids(static_cast<std::size_t>(width * batch));
    std::vector<std::int32_t> drafts(static_cast<std::size_t>(pitch * batch));
    for (std::int32_t b = 0; b < batch; ++b) {
        for (std::int32_t c = 0; c < width; ++c) {
            ids[static_cast<std::size_t>(b * width + c)] = c == 0 ? 1000 + b : 248077;
        }
        for (std::int32_t j = 0; j < pitch; ++j) {
            drafts[static_cast<std::size_t>(b * pitch + j)] = 5000 + b * 100 + j;
        }
    }
    std::int32_t* d_ids = upload(ids);
    std::int32_t* d_drafts = upload(drafts);
    ald::dspark16_prep_pass2(d_ids, d_drafts, width, batch, pitch, unmasked, nullptr);
    cuda_check(cudaDeviceSynchronize(), "prep_pass2 sync");
    const std::vector<std::int32_t> got = download(d_ids, ids.size());
    int bad = 0;
    for (std::int32_t b = 0; b < batch; ++b) {
        for (std::int32_t c = 0; c < width; ++c) {
            const std::int32_t want = (c >= 1 && c <= unmasked)
                                          ? drafts[static_cast<std::size_t>(b * pitch + (c - 1))]
                                          : ids[static_cast<std::size_t>(b * width + c)];
            if (got[static_cast<std::size_t>(b * width + c)] != want) { ++bad; }
        }
    }
    check(bad == 0, "prep_pass2 ids mismatch");
    cudaFree(d_ids);
    cudaFree(d_drafts);
}

static void select_sampled_and_strided_case() {
    // Mixed greedy (row 0, T=0) and sampled (row 1, T=0.7) with separate input/output strides
    // (models pass 2 where input stride = 12, output stride = 15, output offset = 5).
    constexpr int batch = 2, candidates = 16, in_stride = 12, in_offset = 2, out_stride = 15, out_offset = 5;
    constexpr int in_pitch = in_stride * batch, out_cols = out_stride * batch;

    std::mt19937 rng(991);
    std::uniform_real_distribution<float> dist(-4.0F, 0.0F);
    std::vector<float> lp(candidates * in_pitch, -10.0F);
    std::vector<std::int32_t> ids(candidates * in_pitch, 0);
    std::vector<std::int32_t> sub_ids(256);
    for (int i = 0; i < 256; ++i) { sub_ids[i] = 1000 + i * 7; }
    for (int b = 0; b < batch; ++b) {
        const int in_col = in_offset + b * in_stride;
        for (int k = 0; k < candidates; ++k) {
            lp[k * in_pitch + in_col]  = dist(rng);
            ids[k * in_pitch + in_col] = (b * 37 + k * 5) % 256;
        }
    }
    std::vector<infernix::ops::SamplingConfig> cfgs(batch);
    cfgs[0].temperature = 0.0F;
    cfgs[0].seed        = 42;
    cfgs[1].temperature = 0.7F;
    cfgs[1].seed        = 1337;
    std::vector<std::int32_t> frontiers = {10, 25};

    float* d_lp                               = upload(lp);
    std::int32_t* d_ids                       = upload(ids);
    std::int32_t* d_sub                       = upload(sub_ids);
    infernix::ops::SamplingConfig* d_cfgs     = upload(cfgs);
    std::int32_t* d_frontiers                 = upload(frontiers);
    std::int32_t* d_cand                      = zeros<std::int32_t>(static_cast<std::size_t>(candidates * out_cols));
    std::int32_t* d_draft                     = zeros<std::int32_t>(static_cast<std::size_t>(out_cols));
    float* d_q                                = zeros<float>(static_cast<std::size_t>(candidates * out_cols));
    float* d_conf                             = zeros<float>(static_cast<std::size_t>(out_cols));

    ald::DSpark16SelectArgs args;
    args.cand_lprobs       = d_lp;
    args.cand_ids          = d_ids;
    args.sub_ids           = d_sub;
    args.columns           = batch;
    args.column_stride     = in_stride;
    args.column_offset     = in_offset;
    args.out_column_stride = out_stride;
    args.out_column_offset = out_offset;
    args.pitch             = in_pitch;
    args.configs           = d_cfgs;
    args.frontiers         = d_frontiers;
    args.slot              = out_offset;
    args.candidates        = d_cand;
    args.drafts            = d_draft;
    args.proposal_q        = d_q;
    args.confidence        = d_conf;
    ald::dspark16_select(args, 0);
    cuda_check(cudaDeviceSynchronize(), "select sampled sync");

    const auto gpu_cand  = download(d_cand, candidates * out_cols);
    const auto gpu_draft = download(d_draft, out_cols);
    const auto gpu_q     = download(d_q, candidates * out_cols);
    for (int b = 0; b < batch; ++b) {
        const int in_col  = in_offset + b * in_stride;
        const int out_col = out_offset + b * out_stride;
        double best       = -1e30;
        int argmax        = 0;
        for (int k = 0; k < candidates; ++k) {
            if (lp[k * in_pitch + in_col] > best) {
                best   = lp[k * in_pitch + in_col];
                argmax = k;
            }
        }
        float q_sum = 0.0F;
        bool found  = false;
        for (int k = 0; k < candidates; ++k) {
            const std::int32_t want_id = sub_ids[ids[k * in_pitch + in_col]];
            check(gpu_cand[out_col * candidates + k] == want_id, "strided select cand mismatch");
            const float qk = gpu_q[out_col * candidates + k];
            q_sum += qk;
            if (b == 0) {
                check(qk == (k == argmax ? 1.0F : 0.0F), "greedy select proposal_q not one-hot");
            } else {
                check(qk >= 0.0F && qk <= 1.0F, "sampled select proposal_q out of [0,1]");
            }
            if (gpu_draft[out_col] == want_id) { found = true; }
        }
        check(std::fabs(q_sum - 1.0F) <= 1e-5F, "strided select proposal_q sum != 1");
        check(found, "strided select draft not in candidates");
        if (b == 0) {
            check(gpu_draft[out_col] == sub_ids[ids[argmax * in_pitch + in_col]], "greedy select draft != argmax");
        }
    }
    cudaFree(d_lp); cudaFree(d_ids); cudaFree(d_sub); cudaFree(d_cfgs); cudaFree(d_frontiers);
    cudaFree(d_cand); cudaFree(d_draft); cudaFree(d_q); cudaFree(d_conf);
}

static void clamp_valid_case() {
    const std::vector<std::int32_t> in = {-2, 0, 3, 4, 16};
    std::int32_t* d_in  = upload(in);
    std::int32_t* d_out = zeros<std::int32_t>(in.size());
    ald::dspark16_clamp_valid(d_in, d_out, static_cast<std::int32_t>(in.size()), 4, nullptr);
    cuda_check(cudaDeviceSynchronize(), "clamp_valid sync");
    const auto got = download(d_out, in.size());
    const std::vector<std::int32_t> want = {0, 0, 3, 4, 4};
    for (std::size_t i = 0; i < in.size(); ++i) {
        check(got[i] == want[i], "clamp_valid mismatch");
    }
    cudaFree(d_in);
    cudaFree(d_out);
}

static void markov_draft_temp_cap_case() {
    constexpr int draft_vocab = 2048, markov_vocab = 1536, columns = 4, rank = 256;
    constexpr float ext_bias = -0.65F, cap = 0.50F;

    std::mt19937 rng(777);
    std::uniform_real_distribution<float> dist(-1.0F, 1.0F);
    std::vector<std::uint16_t> base(draft_vocab * columns);
    std::vector<std::int32_t> markov_q8(markov_vocab * (rank / 4));
    std::vector<float> markov_sc(markov_vocab);
    std::vector<std::int8_t> ei8(columns * rank);
    std::vector<float> esc(columns);
    for (auto& v : base) v = rb(dist(rng));
    for (auto& w : markov_q8) {
        const std::uint32_t b0 = static_cast<std::uint32_t>(rng() & 0xFFU);
        const std::uint32_t b1 = static_cast<std::uint32_t>(rng() & 0xFFU);
        const std::uint32_t b2 = static_cast<std::uint32_t>(rng() & 0xFFU);
        const std::uint32_t b3 = static_cast<std::uint32_t>(rng() & 0xFFU);
        w = static_cast<std::int32_t>(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
    }
    for (auto& v : markov_sc) v = std::fabs(dist(rng)) * 1e-5F + 1e-6F;
    for (auto& v : ei8) v = static_cast<std::int8_t>(rng() % 256 - 128);
    for (auto& v : esc) v = std::fabs(dist(rng)) + 0.5F;

    std::vector<infernix::ops::SamplingConfig> cfgs(columns);
    cfgs[0].temperature = 0.0F;                              // greedy -> inv_temp = 1.0
    cfgs[1].temperature = 0.30F;                             // below cap -> inv_temp = 1/0.30
    cfgs[2].temperature = 1.00F;                             // above cap -> capped to 0.50
    cfgs[3].temperature = 1.00F; cfgs[3].gumbel_max = true;  // coupled -> NOT capped (1/1.00)
    const double eff_inv[columns] = {1.0, 1.0 / 0.30, 1.0 / 0.50, 1.0 / 1.00};

    std::vector<std::int32_t> ref_ids(16 * columns);
    std::vector<float> ref_lp(16 * columns);
    for (int c = 0; c < columns; ++c) {
        std::vector<double> scores(draft_vocab);
        for (int v = 0; v < draft_vocab; ++v) {
            const double b = bf(base[c * draft_vocab + v]);
            if (v < markov_vocab) {
                int acc = 0;
                for (int r = 0; r < rank; r += 4) {
                    const std::uint32_t packed = static_cast<std::uint32_t>(markov_q8[v * (rank / 4) + (r / 4)]);
                    const std::int32_t w0 = static_cast<std::int8_t>(packed & 0xFFU);
                    const std::int32_t w1 = static_cast<std::int8_t>((packed >> 8) & 0xFFU);
                    const std::int32_t w2 = static_cast<std::int8_t>((packed >> 16) & 0xFFU);
                    const std::int32_t w3 = static_cast<std::int8_t>((packed >> 24) & 0xFFU);
                    acc += w0 * ei8[c * rank + r] + w1 * ei8[c * rank + r + 1] +
                           w2 * ei8[c * rank + r + 2] + w3 * ei8[c * rank + r + 3];
                }
                scores[v] = (b + static_cast<double>(acc) * markov_sc[v] * esc[c]) * eff_inv[c];
            } else {
                scores[v] = (b + ext_bias) * eff_inv[c];
            }
        }
        double gmax = -1e300, gsum = 0.0;
        for (int v = 0; v < draft_vocab; ++v) { gmax = std::max(gmax, scores[v]); }
        for (int v = 0; v < draft_vocab; ++v) { gsum += std::exp(scores[v] - gmax); }
        const double log_z = gmax + std::log(gsum);
        std::vector<int> used(draft_vocab, 0);
        for (int k = 0; k < 16; ++k) {
            int best = -1;
            for (int v = 0; v < draft_vocab; ++v) {
                if (used[v]) { continue; }
                if (best < 0 || scores[v] > scores[best] || (scores[v] == scores[best] && v > best)) { best = v; }
            }
            used[best] = 1;
            ref_ids[c * 16 + k] = best;
            ref_lp[c * 16 + k]  = static_cast<float>(scores[best] - log_z);
        }
    }

    auto* d_base    = upload(base);
    auto* d_q8      = upload(markov_q8);
    auto* d_sc      = upload(markov_sc);
    auto* d_ei8     = upload(ei8);
    auto* d_esc     = upload(esc);
    auto* d_cfgs    = upload(cfgs);
    auto* d_ids     = zeros<std::int32_t>(static_cast<std::size_t>(16 * columns));
    auto* d_lp      = zeros<float>(static_cast<std::size_t>(16 * columns));
    auto* d_scratch = zeros<std::uint8_t>(ald::dspark16_markov_scratch_bytes(columns, draft_vocab));

    ald::DSpark16MarkovArgs args;
    args.base           = d_base;
    args.markov_q8      = d_q8;
    args.markov_sc      = d_sc;
    args.ei8            = d_ei8;
    args.esc            = d_esc;
    args.columns        = columns;
    args.draft_vocab    = draft_vocab;
    args.markov_vocab   = markov_vocab;
    args.rank           = rank;
    args.pitch          = columns;
    args.ext_bias       = ext_bias;
    args.draft_temp_cap = cap;
    args.configs        = d_cfgs;
    args.scratch        = d_scratch;
    args.cand_ids       = d_ids;
    args.cand_lprobs    = d_lp;
    ald::dspark16_markov_score_topk(args, 0);
    cuda_check(cudaDeviceSynchronize(), "markov draft_temp_cap sync");

    const auto gpu_ids = download(d_ids, 16 * columns);
    const auto gpu_lp  = download(d_lp, 16 * columns);
    const double lp_tol = std::pow(2.0, -6);
    for (int c = 0; c < columns; ++c) {
        for (int k = 0; k < 16; ++k) {
            check(gpu_ids[k * columns + c] == ref_ids[c * 16 + k], "markov draft_temp_cap id mismatch");
            check(std::fabs(static_cast<double>(gpu_lp[k * columns + c]) - ref_lp[c * 16 + k]) <= lp_tol,
                  "markov draft_temp_cap lprob mismatch");
        }
    }
    cudaFree(d_base); cudaFree(d_q8); cudaFree(d_sc); cudaFree(d_ei8); cudaFree(d_esc);
    cudaFree(d_cfgs); cudaFree(d_ids); cudaFree(d_lp); cudaFree(d_scratch);
}

INFERNIX_OP_TEST(aldrise_dspark16) {
    condition_case();
    engram_case();
    markov_score_topk_case(32768, 30000);
    markov_score_topk_case(98304, 32768);
    markov_draft_temp_cap_case();
    select_case();
    select_sampled_and_strided_case();
    prep_pass2_case();
    clamp_valid_case();
    std::printf("ALDRISE DSpark16 Ops qualification: %s\n", g_failures == 0 ? "PASS" : "FAILED");
    if (g_failures != 0) { std::printf("failures: %d\n", g_failures); }
    return g_failures == 0 ? 0 : 1;
}
