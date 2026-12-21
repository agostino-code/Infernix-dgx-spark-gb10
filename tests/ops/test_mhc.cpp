// mHC (multi-head hyper-connection) mixing against an FP64 oracle
// (docs/maintainer/deepseek_v4_1-flash-design.md; DeepInfer v4_modules/mhc_ops.py + mhc_modeling.py,
// TileKernels mhc/). The oracle evaluates the closed formula in FP64 from the represented BF16
// residual/f and the FP32 parameters (tests/ops/mhc_oracle.h):
//
//   xf[t, w]      = R[w, t]                                  // decoded BF16, FP64
//   rms[t]        = rsqrt(mean_w(xf[t, w]^2) + norm_eps)
//   mixes[i, t]   = (sum_w fn[i, w] * xf[t, w]) * rms[t]     // [24, T], i < 24 = 2*S + S*S
//   pre[s, t]     = sigmoid(mixes[s, t] * scale[0] + base[s]) + pre_eps
//   post[s, t]    = sigmoid(mixes[S + s, t] * scale[1] + base[S + s]) * post_mult
//   comb[j, k, t] = mixes[2*S + j*S + k, t] * scale[2] + base[2*S + j*S + k]
//   P             = sinkhorn_single_pass(comb, sinkhorn_iters, sinkhorn_eps)
//   hc_pre:   out[d, t]       = sum_s pre[s, t] * R[s*H + d, t]
//   hc_post:  out[k*H + d, t] = post[k, t] * f[d, t] + sum_j P[j, k, t] * R[j*H + d, t]
//
// Cases: the DeepSeek-V4.1 geometry (S = 4, H = 5120, C = 24, iters = 20, eps = 1e-6,
// norm_eps = 1e-20, pre_eps = 1e-6, post_mult = 2) at T = 1, 4, 8, 16, 64; a saturated mix case
// (large fn/scale, T = 4) where the sigmoids and the comb softmax sit at their limits; a zero
// residual (T = 2, the norm_eps floor); column invariance bit for bit: each column of a
// multi-column call equals the same column alone for all three Ops; the wrapper rejects invalid
// shapes/geometry and an aliased mhc_post output.
//
// Criteria: the mix outputs (pre, post, comb) are FP32 from an FP32 projection over K = 20,480 and
// the FP32 norm, so |got - ref| <= 2^-12 |ref| + 2^-12 rms(ref) + 1e-6 (a pointwise bound as a
// fraction of the output scale). hc_pre/hc_post round their output once to BF16 from an FP32
// accumulation, so the BF16 storage-rounding criterion applies: |got - ref| <= 2^-8 |ref| +
// 2^-12 rms(ref).

#include "infernix/ops/mhc.h"
#include "mhc_oracle.h"

#include "core/tensor.h"
#include "ops/op_family.h"
#include "ops/op_tester.h"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr int kS = 4, kH = 5120, kC = 24;
constexpr float kNormEps = 1e-20F;
constexpr float kPreEps = 1e-6F;
constexpr float kPostMult = 2.0F;
constexpr float kSinkhornEps = 1e-6F;
constexpr std::uint32_t kIters = 20;
constexpr int kWidth = kS * kH;

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
        ++failures;
    }
}

std::uint32_t next(std::uint32_t& state) { return state = state * 1664525U + 1013904223U; }
float uniform(std::uint32_t& state) {
    return static_cast<float>(static_cast<std::int32_t>(next(state) >> 8) - (1 << 23)) /
           static_cast<float>(1 << 23);
}

// Round a float to its nearest BF16 value (what the kernel reads from the residual/f).
std::uint16_t to_bf16(float v) {
    std::uint32_t bits;
    std::memcpy(&bits, &v, 4);
    const std::uint32_t lsb = (bits >> 16) & 1U;
    bits += 0x7FFFU + lsb;
    std::uint16_t out;
    std::memcpy(&out, reinterpret_cast<char*>(&bits) + 2, 2);
    return out;
}

struct Device {
    void* p = nullptr;
    explicit Device(std::size_t bytes) {
        if (cudaMalloc(&p, bytes) != cudaSuccess) throw std::runtime_error("cudaMalloc");
    }
    ~Device() { cudaFree(p); }
    Device(const Device&)            = delete;
    Device& operator=(const Device&) = delete;
};

// Pointwise bound |got - ref| <= rel |ref| + rmscoef rms(ref) + floor.
bool within_bound(const std::vector<double>& got, const std::vector<double>& ref, double rel,
                  double rmscoef, double floor, double& worst_ratio) {
    double ss = 0.0;
    for (double v : ref) ss += v * v;
    const double rms = std::sqrt(ss / static_cast<double>(ref.size()));
    bool ok = true;
    worst_ratio = 0.0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        const double tol = rel * std::fabs(ref[i]) + rmscoef * rms + floor;
        const double err = std::fabs(got[i] - ref[i]);
        if (!std::isfinite(got[i]) || !std::isfinite(err)) return false;
        const double ratio =
            tol > 0.0 ? err / tol : (err == 0.0 ? 0.0 : std::numeric_limits<double>::infinity());
        if (ratio > worst_ratio) worst_ratio = ratio;
        if (err > tol) ok = false;
    }
    return ok;
}

std::vector<double> to_double(const std::vector<float>& v) {
    return std::vector<double>(v.begin(), v.end());
}

std::vector<float> host_f32(const Device& d, std::size_t n) {
    std::vector<float> out(n);
    if (cudaMemcpy(out.data(), d.p, n * 4, cudaMemcpyDeviceToHost) != cudaSuccess)
        throw std::runtime_error("cudaMemcpy f32");
    return out;
}

std::vector<double> decode_bf16(const std::vector<std::uint16_t>& bits) {
    std::vector<double> out(bits.size());
    for (std::size_t i = 0; i < bits.size(); ++i)
        out[i] = infernix::ops::test::mhc_bf16_to_double(bits[i]);
    return out;
}

std::vector<std::uint16_t> host_bf16(const Device& d, std::size_t n) {
    std::vector<std::uint16_t> bits(n);
    if (cudaMemcpy(bits.data(), d.p, n * 2, cudaMemcpyDeviceToHost) != cudaSuccess)
        throw std::runtime_error("cudaMemcpy bf16");
    return bits;
}

void copy_to(Device& d, const void* src, std::size_t bytes, const std::string& tag) {
    if (cudaMemcpy(d.p, src, bytes, cudaMemcpyHostToDevice) != cudaSuccess)
        throw std::runtime_error(tag + ": cudaMemcpy");
}

// One call of all three Ops at `cols` columns, compared against the FP64 oracle.
void run_case(std::uint32_t& state, int cols, float fn_amp, bool zero_residual,
              const std::string& tag) {
    const std::size_t T = static_cast<std::size_t>(cols);
    const std::size_t width = static_cast<std::size_t>(kWidth);

    std::vector<std::uint16_t> residual(width * T);
    if (zero_residual) {
        for (auto& v : residual) v = to_bf16(0.0F);
    } else {
        for (auto& v : residual) v = to_bf16(uniform(state) * 0.5F);
    }
    std::vector<float> fn(static_cast<std::size_t>(kC) * width);
    for (auto& v : fn) v = uniform(state) * fn_amp;
    const std::vector<float> scale = {uniform(state) * 0.5F, uniform(state) * 0.5F,
                                      uniform(state) * 0.5F};
    std::vector<float> base(kC);
    for (auto& v : base) v = uniform(state) * 0.5F;
    std::vector<std::uint16_t> f(static_cast<std::size_t>(kH) * T);
    for (auto& v : f) v = to_bf16(uniform(state) * 0.5F);

    const auto om = infernix::ops::test::mhc_mixes_oracle(residual, fn, scale, base, kS, kH, T,
                                                         kNormEps, kPreEps, kPostMult, kIters,
                                                         kSinkhornEps);

    try {
        Device d_r(width * T * 2), d_fn(fn.size() * 4), d_scale(3 * 4), d_base(kC * 4),
            d_pre(static_cast<std::size_t>(kS) * T * 4),
            d_post(static_cast<std::size_t>(kS) * T * 4),
            d_comb(static_cast<std::size_t>(kS * kS) * T * 4),
            d_f(static_cast<std::size_t>(kH) * T * 2),
            d_pre_out(static_cast<std::size_t>(kH) * T * 2),
            d_post_out(width * T * 2);
        copy_to(d_r, residual.data(), width * T * 2, tag + " residual");
        copy_to(d_fn, fn.data(), fn.size() * 4, tag + " fn");
        copy_to(d_scale, scale.data(), 12, tag + " scale");
        copy_to(d_base, base.data(), kC * 4, tag + " base");
        copy_to(d_f, f.data(), static_cast<std::size_t>(kH) * T * 2, tag + " f");

        const infernix::Tensor R(d_r.p, infernix::DType::BF16, {kWidth, cols});
        const infernix::Tensor Fn(d_fn.p, infernix::DType::FP32, {kWidth, kC});
        const infernix::Tensor Scale(d_scale.p, infernix::DType::FP32, {3, 1});
        const infernix::Tensor Base(d_base.p, infernix::DType::FP32, {kC, 1});
        infernix::Tensor Pre(d_pre.p, infernix::DType::FP32, {kS, cols});
        infernix::Tensor Post(d_post.p, infernix::DType::FP32, {kS, cols});
        infernix::Tensor Comb(d_comb.p, infernix::DType::FP32, {kS * kS, cols});
        const infernix::Tensor F(d_f.p, infernix::DType::BF16, {kH, cols});
        infernix::Tensor PreOut(d_pre_out.p, infernix::DType::BF16, {kH, cols});
        infernix::Tensor PostOut(d_post_out.p, infernix::DType::BF16, {kWidth, cols});

        infernix::WorkspaceArena workspace(static_cast<std::size_t>(8) << 20);
        infernix::ops::mhc_mixes(R, Fn, Scale, Base, Pre, Post, Comb, kS, kNormEps, kPreEps,
                                 kPostMult, kIters, kSinkhornEps, workspace);
        infernix::ops::mhc_pre_apply(R, Pre, PreOut, kS);
        infernix::ops::mhc_post(F, R, Post, Comb, PostOut, kS);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            check(false, tag + ": cudaDeviceSynchronize");
            return;
        }

        const std::vector<float> pre_got = host_f32(d_pre, static_cast<std::size_t>(kS) * T);
        const std::vector<float> post_got = host_f32(d_post, static_cast<std::size_t>(kS) * T);
        const std::vector<float> comb_got =
            host_f32(d_comb, static_cast<std::size_t>(kS * kS) * T);

        double r_pre = 0, r_post = 0, r_comb = 0, r_preo = 0, r_posto = 0;
        const auto pre_ref = om.pre;
        const auto post_ref = om.post;
        const auto comb_ref = om.comb;
        const bool ok_pre = within_bound(to_double(pre_got), pre_ref, std::ldexp(1.0, -12), std::ldexp(1.0, -12), 1e-6, r_pre);
        check(ok_pre, tag + ": pre within bound (worst " + std::to_string(r_pre) + ")");
        const bool ok_post = within_bound(to_double(post_got), post_ref, std::ldexp(1.0, -12), std::ldexp(1.0, -12), 1e-6, r_post);
        check(ok_post, tag + ": post within bound (worst " + std::to_string(r_post) + ")");
        const bool ok_comb = within_bound(to_double(comb_got), comb_ref, std::ldexp(1.0, -12), std::ldexp(1.0, -12), 1e-6, r_comb);
        check(ok_comb, tag + ": comb within bound (worst " + std::to_string(r_comb) + ")");

        // hc_pre against the oracle from the same FP32 `pre` the Op receives.
        const auto pre_out_ref =
            infernix::ops::test::mhc_pre_apply_oracle(residual, pre_got, kS, kH, T);
        const bool ok_preo = within_bound(decode_bf16(host_bf16(d_pre_out, static_cast<std::size_t>(kH) * T)), pre_out_ref, std::ldexp(1.0, -8), std::ldexp(1.0, -12), 0.0, r_preo);
        check(ok_preo, tag + ": hc_pre within BF16 bound (worst " + std::to_string(r_preo) + ")");

        // hc_post against the oracle from the same FP32 `post`/`comb` the Op receives.
        const auto post_out_ref =
            infernix::ops::test::mhc_post_oracle(f, residual, post_got, comb_got, kS, kH, T);
        const bool ok_posto = within_bound(decode_bf16(host_bf16(d_post_out, width * T)), post_out_ref, std::ldexp(1.0, -8), std::ldexp(1.0, -12), 0.0, r_posto);
        check(ok_posto, tag + ": hc_post within BF16 bound (worst " + std::to_string(r_posto) + ")");

        // Column invariance: each column of the multi-column call equals the same column alone,
        // bit for bit, for all three Ops.
        if (cols > 1) {
            for (int t = 0; t < cols; ++t) {
                std::vector<std::uint16_t> r_col(width);
                for (std::size_t w = 0; w < width; ++w)
                    r_col[w] = residual[w + width * static_cast<std::size_t>(t)];
                std::vector<std::uint16_t> f_col(kH);
                for (std::size_t d = 0; d < kH; ++d)
                    f_col[d] = f[d + static_cast<std::size_t>(kH) * static_cast<std::size_t>(t)];
                std::vector<float> pre_col(kS), post_col(kS), comb_col(kS * kS);
                for (int s = 0; s < kS; ++s) {
                    pre_col[s] = pre_got[s + kS * static_cast<std::size_t>(t)];
                    post_col[s] = post_got[s + kS * static_cast<std::size_t>(t)];
                    for (int k = 0; k < kS; ++k)
                        comb_col[s * kS + k] =
                            comb_got[s * kS + k + kS * kS * static_cast<std::size_t>(t)];
                }

                Device d_rc(width * 2), d_fc(static_cast<std::size_t>(kH) * 2),
                    d_pc(static_cast<std::size_t>(kS) * 4), d_qc(static_cast<std::size_t>(kS) * 4),
                    d_cc(static_cast<std::size_t>(kS * kS) * 4),
                    d_pro(static_cast<std::size_t>(kH) * 2),
                    d_puo(width * 2);
                copy_to(d_rc, r_col.data(), width * 2, tag + " r_col");
                copy_to(d_fc, f_col.data(), static_cast<std::size_t>(kH) * 2, tag + " f_col");
                copy_to(d_pc, pre_col.data(), kS * 4, tag + " pre_col");
                copy_to(d_qc, post_col.data(), kS * 4, tag + " post_col");
                copy_to(d_cc, comb_col.data(), kS * kS * 4, tag + " comb_col");

                const infernix::Tensor Rc(d_rc.p, infernix::DType::BF16, {kWidth, 1});
                const infernix::Tensor Fc(d_fc.p, infernix::DType::BF16, {kH, 1});
                infernix::Tensor Pro(d_pro.p, infernix::DType::BF16, {kH, 1});
                infernix::Tensor Puo(d_puo.p, infernix::DType::BF16, {kWidth, 1});

                // The per-column mix buffers hold the column's input pre/post/comb and receive the
                // single-column call's outputs (the wrapper rejects aliasing only for mhc_post).
                infernix::Tensor PreCol(d_pc.p, infernix::DType::FP32, {kS, 1});
                infernix::Tensor PostCol(d_qc.p, infernix::DType::FP32, {kS, 1});
                infernix::Tensor CombCol(d_cc.p, infernix::DType::FP32, {kS * kS, 1});
                infernix::ops::mhc_mixes(Rc, Fn, Scale, Base, PreCol, PostCol, CombCol, kS,
                                         kNormEps, kPreEps, kPostMult, kIters, kSinkhornEps, workspace);
                if (cudaDeviceSynchronize() != cudaSuccess) {
                    check(false, tag + ": column sync");
                    continue;
                }
                const std::vector<float> pre_c = host_f32(d_pc, kS);
                const std::vector<float> post_c = host_f32(d_qc, kS);
                const std::vector<float> comb_c = host_f32(d_cc, kS * kS);
                for (int s = 0; s < kS; ++s) {
                    if (pre_c[s] != pre_col[s] || post_c[s] != post_col[s])
                        check(false, tag + ": column " + std::to_string(t) +
                                         " mix differs from the single-column call");
                }
                for (int j = 0; j < kS * kS; ++j) {
                    if (comb_c[j] != comb_col[j])
                        check(false, tag + ": column " + std::to_string(t) +
                                         " comb differs from the single-column call");
                }

                infernix::ops::mhc_pre_apply(Rc, PreCol, Pro, kS);
                infernix::ops::mhc_post(Fc, Rc, PostCol, CombCol, Puo, kS);
                if (cudaDeviceSynchronize() != cudaSuccess) {
                    check(false, tag + ": column apply sync");
                    continue;
                }
                const auto pre_out_c = decode_bf16(host_bf16(d_pro, kH));
                const auto post_out_c = decode_bf16(host_bf16(d_puo, width));
                const auto pre_out_multi = decode_bf16(host_bf16(d_pre_out, static_cast<std::size_t>(kH) * T));
                const auto post_out_multi = decode_bf16(host_bf16(d_post_out, width * T));
                for (std::size_t d = 0; d < kH; ++d) {
                    if (pre_out_c[d] != pre_out_multi[d + kH * static_cast<std::size_t>(t)]) {
                        check(false, tag + ": column " + std::to_string(t) +
                                         " hc_pre differs from the multi-column call");
                        break;
                    }
                }
                for (std::size_t w = 0; w < width; ++w) {
                    if (post_out_c[w] != post_out_multi[w + width * static_cast<std::size_t>(t)]) {
                        check(false, tag + ": column " + std::to_string(t) +
                                         " hc_post differs from the multi-column call");
                        break;
                    }
                }
                (void)Fc;
            }
        }
    } catch (const std::exception& e) {
        check(false, tag + ": " + e.what());
    }
}

// The wrapper rejects invalid geometry/shapes/epsilon and an aliased mhc_post output.
void wrapper_validation() {
    const std::vector<float> fn(kC * kWidth, 0.0F), scale(3, 1.0F), base(kC, 0.0F);
    Device d_r(kWidth * 2), d_fn(fn.size() * 4), d_scale(12), d_base(kC * 4), d_f(kH * 2),
        d_pre(kS * 4), d_post(kS * 4), d_comb(kS * kS * 4), d_pre_out(kH * 2), d_post_out(kWidth * 2);
    const infernix::Tensor R(d_r.p, infernix::DType::BF16, {kWidth, 1});
    const infernix::Tensor Fn(d_fn.p, infernix::DType::FP32, {kWidth, kC});
    const infernix::Tensor Scale(d_scale.p, infernix::DType::FP32, {3, 1});
    const infernix::Tensor Base(d_base.p, infernix::DType::FP32, {kC, 1});
    infernix::Tensor Pre(d_pre.p, infernix::DType::FP32, {kS, 1});
    infernix::Tensor Post(d_post.p, infernix::DType::FP32, {kS, 1});
    infernix::Tensor Comb(d_comb.p, infernix::DType::FP32, {kS * kS, 1});
    const infernix::Tensor F(d_f.p, infernix::DType::BF16, {kH, 1});
    infernix::Tensor PreOut(d_pre_out.p, infernix::DType::BF16, {kH, 1});
    infernix::Tensor PostOut(d_post_out.p, infernix::DType::BF16, {kWidth, 1});

    auto rejects = [&](auto&& call, const std::string& what) {
        bool threw = false;
        try {
            call();
        } catch (const std::invalid_argument&) {
            threw = true;
        } catch (const std::exception&) {
            threw = true;
        }
        check(threw, "wrapper rejects " + what);
    };
    infernix::WorkspaceArena ws(static_cast<std::size_t>(8) << 20);
    rejects([&] { infernix::ops::mhc_mixes(R, Fn, Scale, Base, Pre, Post, Comb, 3, kNormEps, kPreEps, kPostMult, kIters, kSinkhornEps, ws); },
            "streams != 4 (mixes)");
    rejects([&] { infernix::ops::mhc_mixes(R, Fn, Scale, Base, Pre, Post, Comb, kS, 0.0F, kPreEps, kPostMult, kIters, kSinkhornEps, ws); },
            "zero norm_eps");
    rejects([&] { infernix::ops::mhc_mixes(R, Fn, Scale, Base, Pre, Post, Comb, kS, kNormEps, kPreEps, kPostMult, 0, kSinkhornEps, ws); },
            "zero sinkhorn_iters");
    infernix::Tensor PreWrong(d_pre.p, infernix::DType::FP32, {kS * 2, 1});
    rejects([&] { infernix::ops::mhc_mixes(R, Fn, Scale, Base, PreWrong, Post, Comb, kS, kNormEps, kPreEps, kPostMult, kIters, kSinkhornEps, ws); },
            "wrong pre shape (mixes)");
    rejects([&] { infernix::ops::mhc_pre_apply(R, Pre, PostOut, kS); },
            "wrong out shape (pre_apply)");
    rejects([&] { infernix::ops::mhc_post(F, R, Post, Comb, Post, kS); },
            "mhc_post out aliasing post");
}

}  // namespace

INFERNIX_OP_TEST(mhc) {
    if (infernix::test::cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    std::uint32_t state = 0x1234567U;
    for (int T : {1, 4, 8, 16, 64}) {
        run_case(state, T, 0.02F, false, "T=" + std::to_string(T));
    }
    // Saturated mixes (large fn/scale) and the norm_eps floor at zero residual.
    run_case(state, 4, 0.2F, false, "T=4 saturated");
    run_case(state, 2, 0.02F, true, "T=2 zero residual");
    wrapper_validation();
    if (failures == 0) {
        std::printf("mhc: PASS\n");
        return 0;
    }
    std::fprintf(stderr, "mhc: %d failure(s)\n", failures);
    return 1;
}
