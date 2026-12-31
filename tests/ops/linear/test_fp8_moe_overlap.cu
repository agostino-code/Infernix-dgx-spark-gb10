// Qwen3.8-Flash-Next recipe C's shared expert (row-scaled FP8 [1280, 2560] gate/up and [2560, 640] down,
// 16-bit activations) on its own stream while offloaded_sparse_moe's routed experts run beside it, as
// the Qwen4Exp Forward overlaps them in decode: resident jobs on the compute stream, the misses staged
// and computed on the fork stream, the shared expert beside both passes. Every output must equal a
// serialized run's bits, over many repeats, eager and graph-replayed, at decode widths 1-8 with W4A16
// and W4A4 banks. With TMA staging and no proxy fence before its consumers released a stage, the FP8
// A16 kernel's outputs came out wrong in such overlaps (2026-10-20: written but corrupted, a warp's
// MMA fragment at a time).

#include "ops/op_family.h"
#include "infernix/ops/linear.h"
#include "infernix/ops/offloaded_sparse_moe.h"
#include "ops/linear/linear_test_common.h"
#include "ops/offloaded_moe_fixtures.h"
#include "ops/op_tester.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <random>
#include <stdexcept>
#include <vector>

namespace {

namespace moe      = infernix::ops::offloaded_moe;
namespace fixtures = infernix::test::offloaded_moe;
using infernix::DeviceBuffer;
using infernix::DType;
using infernix::PinnedHostBuffer;
using infernix::Tensor;
using infernix::Weight;
using infernix::test::cuda_check;
using infernix::test::from_device;
using infernix::test::to_device;

constexpr int kExperts = 128;
constexpr int kTopK    = 10;
constexpr int kMaxT    = 8;
constexpr int kSharedI = 640;
constexpr int kRepeats = 150;

struct DeviceWeight {
    Weight weight;
    DeviceBuffer payload;
    explicit DeviceWeight(const infernix::test::quantized_weight::PackedWeight& host)
        : payload(host.payload.size()) {
        payload.copy_from_host(host.payload.data(), host.payload.size());
        weight = host.device_weight(payload.p);
    }
};

// One bank, its routing and the buffers of a decode call of T columns; every third expert resident.
struct Case {
    moe::ExpertActivation activation;
    int columns;
    PinnedHostBuffer host;
    DeviceBuffer frame_base;
    DeviceBuffer frames;
    DeviceBuffer scales;
    DeviceBuffer staging;
    DeviceBuffer logits;
    DeviceBuffer ids;
    DeviceBuffer weights;
    DeviceBuffer shared_gate;
    DeviceBuffer dispatch_bytes;
    infernix::ops::MoeDispatch dispatch;
    DeviceBuffer x;       // [kHidden, T]
    DeviceBuffer h;       // [kSharedI, T]: the down projection's input
    DeviceBuffer workspace;
    DeviceBuffer out;     // [kHidden, K * T]
    DeviceBuffer gate_up; // [1280, T]
    DeviceBuffer down;    // [kHidden, T]
    DeviceBuffer error;
    int max_jobs = 0;

    Case(moe::ExpertActivation activation_in, int columns_in, std::uint32_t seed)
        : activation(activation_in), columns(columns_in), host(moe::kRecordBytes * kExperts) {
        if (host.device_data() == nullptr) { throw std::runtime_error("cudaHostGetDevicePointer failed"); }
        std::mt19937 rng(seed);
        const bool a16           = activation == moe::ExpertActivation::kA16;
        const std::size_t stride = moe::kRecordBytes;
        std::vector<fixtures::Expert> bank;
        std::vector<moe::ExpertScales> host_scales;
        for (int e = 0; e < kExperts; ++e) {
            bank.push_back(a16 ? fixtures::random_a16_expert(rng) : fixtures::random_expert(rng, e % 3 == 0));
            host_scales.push_back(bank.back().scales);
        }
        auto* host_bytes = static_cast<std::uint8_t*>(host.data());
        for (int e = 0; e < kExperts; ++e) { std::memcpy(host_bytes + stride * e, bank[e].record.data(), stride); }
        std::vector<std::int32_t> host_frames(kExperts, -1);
        std::vector<std::uint8_t> frame_bytes;
        for (int e = 0, f = 0; e < kExperts; e += 3, ++f) {
            host_frames[e] = f;
            frame_bytes.insert(frame_bytes.end(), bank[e].record.begin(), bank[e].record.end());
        }
        frame_base = to_device(frame_bytes);
        frames     = to_device(host_frames);
        scales     = to_device(host_scales);
        staging    = DeviceBuffer(stride * kTopK * kMaxT);

        std::normal_distribution<float> n(0.0F, 1.0F);
        std::vector<float> host_logits(static_cast<std::size_t>(kExperts + 1) * columns);
        for (auto& v : host_logits) { v = n(rng); }
        logits      = to_device(host_logits);
        ids         = DeviceBuffer(sizeof(std::int32_t) * kTopK * columns);
        weights     = DeviceBuffer(sizeof(float) * kTopK * columns);
        shared_gate = DeviceBuffer(sizeof(float) * columns);
        infernix::ops::MoeRouting routing{Tensor(ids.p, DType::I32, {kTopK, columns}),
                                          Tensor(weights.p, DType::FP32, {kTopK, columns}),
                                          Tensor(shared_gate.p, DType::FP32, {columns})};
        infernix::ops::moe_route(Tensor(logits.p, DType::FP32, {kExperts + 1, columns}), kTopK, routing, nullptr);
        dispatch_bytes = DeviceBuffer(infernix::ops::moe_dispatch_bytes(kExperts, kTopK * columns));
        dispatch       = infernix::ops::carve_moe_dispatch(dispatch_bytes.p, kExperts, kTopK * columns);
        infernix::ops::moe_dispatch(routing, kExperts, dispatch, nullptr, nullptr);

        x = to_device(a16 ? fixtures::wide_range_activations(rng, columns) : fixtures::random_activations(rng, columns));
        std::vector<std::uint16_t> host_h(static_cast<std::size_t>(kSharedI) * columns);
        for (auto& v : host_h) { v = fixtures::to_bf16(n(rng)); }
        h         = to_device(host_h);
        max_jobs  = std::min(kExperts, kTopK * columns);
        workspace = DeviceBuffer(infernix::ops::moe_experts_workspace_bytes(
            infernix::ops::offloaded_moe::kFlashNextShape, max_jobs, kTopK * columns, columns, activation));
        out     = DeviceBuffer(sizeof(std::uint16_t) * moe::kHidden * kTopK * columns);
        gate_up = DeviceBuffer(sizeof(std::uint16_t) * 1280 * columns);
        down    = DeviceBuffer(sizeof(std::uint16_t) * moe::kHidden * columns);
        error   = DeviceBuffer(sizeof(std::uint32_t));
        error.fill(0);
        cuda_check(cudaDeviceSynchronize(), "setup");
    }
    Case(const Case&)            = delete;
    Case& operator=(const Case&) = delete;
    Case(Case&&)                 = delete;
    Case& operator=(Case&&)      = delete;
};

struct Streams {
    cudaStream_t main = nullptr, fork = nullptr, side = nullptr;
    cudaEvent_t fork_events[2] = {};
    cudaEvent_t start = nullptr, join = nullptr;
    Streams() {
        try {
            for (cudaStream_t* s : {&main, &fork, &side}) {
                cuda_check(cudaStreamCreateWithFlags(s, cudaStreamNonBlocking), "cudaStreamCreate");
            }
            for (cudaEvent_t* e : {&fork_events[0], &fork_events[1], &start, &join}) {
                cuda_check(cudaEventCreateWithFlags(e, cudaEventDisableTiming), "cudaEventCreate");
            }
        } catch (...) {
            destroy();
            throw;
        }
    }
    ~Streams() { destroy(); }
    Streams(const Streams&)            = delete;
    Streams& operator=(const Streams&) = delete;

private:
    void destroy() noexcept {
        for (cudaStream_t s : {main, fork, side}) {
            if (s != nullptr) { (void)cudaStreamSynchronize(s); }
        }
        for (cudaEvent_t e : {fork_events[0], fork_events[1], start, join}) {
            if (e != nullptr) { (void)cudaEventDestroy(e); }
        }
        for (cudaStream_t s : {main, fork, side}) {
            if (s != nullptr) { (void)cudaStreamDestroy(s); }
        }
    }
};

struct CapturedGraph {
    cudaStream_t capturing = nullptr;
    cudaGraph_t graph      = nullptr;
    cudaGraphExec_t exec   = nullptr;
    CapturedGraph() = default;
    CapturedGraph(const CapturedGraph&)            = delete;
    CapturedGraph& operator=(const CapturedGraph&) = delete;
    void begin(cudaStream_t stream) {
        if (capturing != nullptr || graph != nullptr || exec != nullptr) {
            throw std::logic_error("CapturedGraph already in use");
        }
        cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "cudaStreamBeginCapture");
        capturing = stream;
    }
    void instantiate() {
        if (capturing == nullptr) { throw std::logic_error("CapturedGraph not capturing"); }
        cudaStream_t stream = capturing;
        capturing           = nullptr;
        cuda_check(cudaStreamEndCapture(stream, &graph), "cudaStreamEndCapture");
        cuda_check(cudaGraphInstantiate(&exec, graph, 0), "cudaGraphInstantiate");
    }
    ~CapturedGraph() {
        if (capturing != nullptr) {
            cudaGraph_t abandoned = nullptr;
            (void)cudaStreamEndCapture(capturing, &abandoned);
            if (abandoned != nullptr) { (void)cudaGraphDestroy(abandoned); }
        }
        if (exec != nullptr) { (void)cudaGraphExecDestroy(exec); }
        if (graph != nullptr) { (void)cudaGraphDestroy(graph); }
    }
};

// One decode MoE as the Forward issues it: the routed experts on the compute stream, their misses
// staged and computed on the fork stream, and the shared expert after them on the compute stream
// (serialized) or on the side stream from the start (overlapped).
void issue(const Case& c, const Streams& s, const DeviceWeight& gate_up, const DeviceWeight& down, bool serialized) {
    const int T = c.columns;
    infernix::ops::MoeExpertSource source{.frame_base    = static_cast<const std::uint8_t*>(c.frame_base.p),
                                          .frames        = static_cast<const std::int32_t*>(c.frames.p),
                                          .host_records  = static_cast<const std::uint8_t*>(c.host.device_data()),
                                          .record_stride = moe::kRecordBytes,
                                          .scales        = static_cast<const moe::ExpertScales*>(c.scales.p),
                                          .staging_base  = static_cast<std::uint8_t*>(c.staging.p),
                                          .staging_slots = kTopK * kMaxT};
    source.activation     = c.activation;
    source.error          = static_cast<std::uint32_t*>(c.error.p);
    source.fork_stream    = s.fork;
    source.fork_events[0] = s.fork_events[0];
    source.fork_events[1] = s.fork_events[1];
    const cudaStream_t shared = serialized ? s.main : s.side;
    if (!serialized) {
        cuda_check(cudaEventRecord(s.start, s.main), "cudaEventRecord");
        cuda_check(cudaStreamWaitEvent(s.side, s.start, 0), "cudaStreamWaitEvent");
    }
    Tensor tx(c.x.p, DType::BF16, {moe::kHidden, T});
    Tensor out(c.out.p, DType::BF16, {moe::kHidden, kTopK * T});
    infernix::ops::moe_experts(tx, c.dispatch, source, kTopK, c.max_jobs, c.workspace.p, out, s.main);
    Tensor y1(c.gate_up.p, DType::BF16, {1280, T});
    infernix::ops::linear(tx, gate_up.weight, y1, shared);
    Tensor th(c.h.p, DType::BF16, {kSharedI, T});
    Tensor y2(c.down.p, DType::BF16, {moe::kHidden, T});
    infernix::ops::linear(th, down.weight, y2, shared);
    if (!serialized) {
        cuda_check(cudaEventRecord(s.join, s.side), "cudaEventRecord");
        cuda_check(cudaStreamWaitEvent(s.main, s.join, 0), "cudaStreamWaitEvent");
    }
}

struct Outputs {
    std::vector<std::uint16_t> routed, gate_up, down;
    bool operator==(const Outputs&) const = default;
};

Outputs read(const Case& c) {
    const auto T = static_cast<std::size_t>(c.columns);
    return {from_device<std::uint16_t>(c.out, moe::kHidden * kTopK * T), from_device<std::uint16_t>(c.gate_up, 1280 * T),
            from_device<std::uint16_t>(c.down, moe::kHidden * T)};
}

void poison(const Case& c, cudaStream_t s) {
    const auto T = static_cast<std::size_t>(c.columns);
    cuda_check(cudaMemsetAsync(c.out.p, 0xFF, sizeof(std::uint16_t) * moe::kHidden * kTopK * T, s), "cudaMemsetAsync");
    cuda_check(cudaMemsetAsync(c.gate_up.p, 0xFF, sizeof(std::uint16_t) * 1280 * T, s), "cudaMemsetAsync");
    cuda_check(cudaMemsetAsync(c.down.p, 0xFF, sizeof(std::uint16_t) * moe::kHidden * T, s), "cudaMemsetAsync");
}

// Which outputs differ from the reference: bit 0 routed, 1 gate/up, 2 down.
int differing(const Outputs& got, const Outputs& want) {
    return (got.routed != want.routed ? 1 : 0) | (got.gate_up != want.gate_up ? 2 : 0) | (got.down != want.down ? 4 : 0);
}

int run(moe::ExpertActivation activation, int columns, const DeviceWeight& gate_up, const DeviceWeight& down,
        std::uint32_t seed) {
    const Case c(activation, columns, seed);
    Streams s;
    poison(c, s.main);
    issue(c, s, gate_up, down, /*serialized=*/true);
    cuda_check(cudaStreamSynchronize(s.main), "reference");
    const Outputs reference = read(c);
    const char* name = activation == moe::ExpertActivation::kA16 ? "W4A16" : "W4A4";
    int eager_bad = 0, kinds = 0;
    for (int r = 0; r < kRepeats; ++r) {
        poison(c, s.main);
        issue(c, s, gate_up, down, false);
        cuda_check(cudaStreamSynchronize(s.main), "eager");
        const int d = differing(read(c), reference);
        eager_bad += d != 0 ? 1 : 0;
        kinds |= d;
    }
    CapturedGraph captured;
    captured.begin(s.main);
    poison(c, s.main);
    issue(c, s, gate_up, down, false);
    captured.instantiate();
    int graph_bad = 0;
    for (int r = 0; r < kRepeats; ++r) {
        cuda_check(cudaGraphLaunch(captured.exec, s.main), "cudaGraphLaunch");
        cuda_check(cudaStreamSynchronize(s.main), "replay");
        const int d = differing(read(c), reference);
        graph_bad += d != 0 ? 1 : 0;
        kinds |= d;
    }
    std::uint32_t error = 0;
    c.error.copy_to_host(&error, sizeof(error));
    const int failures = (eager_bad + graph_bad != 0 ? 1 : 0) + (error != 0 ? 1 : 0);
    std::printf("%s%s T=%d: eager %d of %d, graph %d of %d overlapped calls differ from the serialized run%s%s%s%s\n",
                failures != 0 ? "FAIL: " : "", name, columns, eager_bad, kRepeats, graph_bad, kRepeats,
                kinds & 1 ? " [routed]" : "", kinds & 2 ? " [gate/up]" : "", kinds & 4 ? " [down]" : "",
                error != 0 ? " [error word set]" : "");
    return failures;
}

} // namespace

INFERNIX_OP_TEST(fp8_moe_overlap) {
    try {
        namespace lt = infernix::test::linear;
        const DeviceWeight gate_up(lt::make_fp8_weight(1280, moe::kHidden, 7101U));
        const DeviceWeight down(lt::make_fp8_weight(moe::kHidden, kSharedI, 7102U));
        int failures = 0;
        std::uint32_t seed = 1;
        for (const auto activation : {moe::ExpertActivation::kA16, moe::ExpertActivation::kA4}) {
            for (int columns = 1; columns <= kMaxT; ++columns) { failures += run(activation, columns, gate_up, down, seed++); }
        }
        if (failures != 0) {
            std::printf("%d failure(s)\n", failures);
            return 1;
        }
        std::printf("fp8 shared expert beside the routed experts: all overlapped calls equal the serialized ones\n");
        return 0;
    } catch (const std::exception& e) {
        std::printf("FAIL: %s\n", e.what());
        return 1;
    }
}
