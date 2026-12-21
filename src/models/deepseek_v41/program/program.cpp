// infernix::models::deepseek_v41 - the Program: lanes, their decode states, the prefill and decode
// calls, sampling and the commit of each round.

#include "models/deepseek_v41/program/program.h"

#include "core/arena.h"
#include "core/device.h"
#include "infernix/ops/ggml_linear.h"
#include "infernix/ops/linear.h"
#include "infernix/ops/sampling.h"
#include "models/deepseek_v41/execution/decode.h"
#include "models/deepseek_v41/execution/draft.h"
#include "models/deepseek_v41/execution/forward.h"

#include <algorithm>
#include <cstring>
#include <cstdio>
#include <cstdio>
#include <cstdio>
#include <stdexcept>

#include <cuda_runtime.h>

namespace infernix::models::deepseek_v41 {
namespace detail {

struct QuoteImpl {};
struct ResumeStateImpl {};

struct BasePlanImpl {
    std::vector<TokenId> tokens;
    runtime::ResolvedExecutionOptions options;
    runtime::RequestPlanSummary summary;
};

struct ContractAccess {
    static SequenceHandle handle(const void* owner, std::uint32_t lane, std::uint64_t epoch) {
        SequenceHandle h;
        h.owner_ = owner;
        h.lane_ = lane;
        h.epoch_ = epoch;
        return h;
    }
    static const void* owner(SequenceHandle h) noexcept { return h.owner_; }
    static std::uint32_t lane(SequenceHandle h) noexcept { return h.lane_; }
    static std::uint64_t epoch(SequenceHandle h) noexcept { return h.epoch_; }
    static ResumeStateImpl* resume(ResumeState* r) noexcept { return r != nullptr ? r->impl_.get() : nullptr; }
    static void set_pending(PendingBatch& p, const void* owner, std::uint64_t transaction,
                            std::span<const SequenceHandle> rows, std::span<const TokenId> tokens,
                            std::span<const std::int32_t> counts, std::uint32_t stride,
                            runtime::ExecutionTiming timing) {
        p.owner_ = owner;
        p.transaction_ = transaction;
        p.row_count_ = rows.size();
        for (std::size_t i = 0; i < rows.size() && i < kMaximumConcurrency; ++i) p.rows_[i] = rows[i];
        p.tokens_ = tokens;
        p.row_counts_ = counts;
        p.row_stride_ = stride;
        p.timing_ = timing;
    }
};

}  // namespace detail

ResumeState::ResumeState(std::unique_ptr<detail::ResumeStateImpl> impl, std::uint32_t frontier) noexcept
    : impl_(std::move(impl)), frontier_(frontier) {}
ResumeState::ResumeState(ResumeState&&) noexcept            = default;
ResumeState& ResumeState::operator=(ResumeState&&) noexcept = default;
ResumeState::~ResumeState()                                 = default;

RequestBasePlan::RequestBasePlan(std::unique_ptr<detail::BasePlanImpl> impl) noexcept : impl_(std::move(impl)) {}
RequestBasePlan::RequestBasePlan(RequestBasePlan&&) noexcept            = default;
RequestBasePlan& RequestBasePlan::operator=(RequestBasePlan&&) noexcept = default;
RequestBasePlan::~RequestBasePlan()                                     = default;
const runtime::RequestPlanSummary& RequestBasePlan::summary() const noexcept { return impl_->summary; }

namespace {

// The forward's workspace for a prefill of `T` columns: the per-column allocations of the
// prefill_forward (the arena peak is one layer's scope) plus a margin.
std::uint64_t forward_workspace_bytes(std::uint32_t T, std::uint32_t V, std::uint32_t H, std::uint32_t S,
                                      std::uint32_t intermediate, std::uint32_t topk) {
    const std::uint64_t hb = static_cast<std::uint64_t>(H) * T * 2;            // one [H, T] BF16
    const std::uint64_t wb = static_cast<std::uint64_t>(S) * H * T * 2;        // one [S*H, T] BF16
    const std::uint64_t pairs = static_cast<std::uint64_t>(T) * topk;
    const std::uint64_t moe = pairs * (static_cast<std::uint64_t>(intermediate) * 2 + static_cast<std::uint64_t>(H) * 4);
    const std::uint64_t attn = static_cast<std::uint64_t>(64) * 512 * T * 2 * 3 + hb * 4;  // q, o, oc + the rest
    const std::uint64_t per_column = 2 * wb + 6 * hb + moe + attn + 4096;
    return per_column + 64ULL * 1024 * 1024;
}

// The io layout's byte total: every section 16-byte aligned (the sampling configs and the ops'
// vector reads need it), the per-lane arrays contiguous.
std::uint64_t io_bytes(std::uint32_t concurrency, std::uint32_t vocab, std::uint32_t H) {
    const auto align = [](std::uint64_t x) { return (x + 15) & ~15ULL; };
    std::uint64_t off = 0;
    off += align(std::uint64_t{concurrency} * sizeof(ops::SamplingConfig));  // d_configs
    off += align(std::uint64_t{concurrency} * vocab * 4);                    // counts
    off += align(std::uint64_t{concurrency} * H * 2);                        // hidden
    off += align(std::uint64_t{concurrency} * vocab * 2);                    // logits
    off += align(std::uint64_t{concurrency} * 4);                            // ids
    off += align(std::uint64_t{concurrency} * 4);                            // positions
    off += align(std::uint64_t{concurrency} * 4);                            // sampled
    off += align(32);                                                        // draft tokens [B] I32
    off += align(32);                                                        // draft confidence [1, B] FP32
    return off + 16;
}

void check_cuda(cudaError_t status, const char* what) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string("deepseek_v41 program: ") + what + ": " + cudaGetErrorString(status));
    }
}

}  // namespace

namespace detail {

class ProgramImpl {
public:
    ProgramImpl(const execution::Parameters& parameters, DeviceContext& device, ProgramOptions o)
        : params(parameters), config(parameters.config()), text(params.config().text), options(std::move(o)) {
        (void)device;
        vocab = static_cast<std::int32_t>(text.vocab_size);
        H = static_cast<std::int32_t>(text.hidden_size);
        S = static_cast<std::int32_t>(text.mhc.streams);
        W = S * H;
        max_context = options.max_context;
        concurrency = std::max<std::uint32_t>(1, std::min<std::uint32_t>(options.max_concurrency, kMaximumConcurrency));
        dspark = options.dspark;
        if (dspark) {
            if (!parameters.mtp.has_value()) {
                throw std::invalid_argument("deepseek_v41 program: the DSpark drafter needs the artifact's MTP parameters");
            }
            const std::uint32_t max_drafts = static_cast<std::uint32_t>(text.dspark.draft_positions) - 1;
            drafts = options.draft_tokens == 0 ? max_drafts : std::min(options.draft_tokens, max_drafts);
            if (drafts == 0) dspark = false;
        }
        // The prefill processes the whole (even) prompt in one call, so the forward workspace is
        // sized for the largest prompt the Program admits — max_context — not a fixed chunk.
        prefill_chunk = std::max<std::uint32_t>(2, options.prefill_chunk & ~1u);
        state_bytes = execution::sequence_state_bytes(text, static_cast<std::int32_t>(max_context));
        lanes.resize(concurrency);
        h_configs.resize(concurrency);

        // The states: one decode state image per lane.
        check_cuda(cudaMalloc(&state_base, state_bytes * concurrency), "the state allocation");
        states.reserve(concurrency);
        for (std::uint32_t i = 0; i < concurrency; ++i) {
            states.push_back(execution::sequence_state_view(text, static_cast<std::int32_t>(max_context),
                                                           state_base + state_bytes * i));
        }
        // The workspace: the forward's arena (sized for the largest admitted prompt, max_context,
        // since the prefill runs the whole even prompt in one call) and the sampling workspace.
        const std::uint64_t forward_bytes =
            forward_workspace_bytes(max_context, static_cast<std::uint32_t>(vocab), static_cast<std::uint32_t>(H),
                                    static_cast<std::uint32_t>(S),
                                    static_cast<std::uint32_t>(text.moe.intermediate),
                                    static_cast<std::uint32_t>(text.moe.top_k));
        const std::uint64_t sample_bytes = ops::sampling_workspace_capacity_bytes(
            vocab, 1, static_cast<std::int32_t>(concurrency));
        plan.state = state_bytes * concurrency;
        plan.workspace = forward_bytes + sample_bytes;
        plan.io = io_bytes(concurrency, static_cast<std::uint32_t>(vocab), static_cast<std::uint32_t>(H));
        arena = std::make_unique<DeviceArena>(static_cast<std::size_t>(plan.workspace));
        check_cuda(cudaMalloc(&io, static_cast<std::size_t>(plan.io)), "the io allocation");
        std::uint8_t* cursor = static_cast<std::uint8_t*>(io);
        const auto align = [&](std::uint64_t x) {
            cursor = reinterpret_cast<std::uint8_t*>((reinterpret_cast<std::uintptr_t>(cursor) + 15) & ~std::uintptr_t{15});
            (void)x;
        };
        align(0);
        d_configs = cursor;
        cursor += concurrency * sizeof(ops::SamplingConfig);
        align(0);
        counts = reinterpret_cast<std::int32_t*>(cursor);
        cursor += static_cast<std::size_t>(concurrency) * vocab * 4;
        align(0);
        hidden = cursor;
        cursor += static_cast<std::size_t>(concurrency) * H * 2;
        align(0);
        logits = cursor;
        cursor += static_cast<std::size_t>(concurrency) * vocab * 2;
        align(0);
        ids = reinterpret_cast<TokenId*>(cursor);
        cursor += concurrency * sizeof(TokenId);
        align(0);
        positions = reinterpret_cast<std::int32_t*>(cursor);
        cursor += concurrency * 4;
        align(0);
        sampled = reinterpret_cast<TokenId*>(cursor);
        cursor += concurrency * sizeof(TokenId);
        align(0);
        draft_tokens_io = reinterpret_cast<TokenId*>(cursor);
        cursor += 32;
        align(0);
        draft_confidence_io = reinterpret_cast<float*>(cursor);
        cursor += 32;
        check_cuda(cudaMemset(io, 0, static_cast<std::size_t>(plan.io)), "the io zero");
    }

    ~ProgramImpl() {
        if (io != nullptr) cudaFree(io);
        if (state_base != nullptr) cudaFree(state_base);
        arena.reset();
    }

    struct Lane {
        bool bound = false;
        std::uint64_t epoch = 0;
        std::vector<TokenId> prompt;
        std::uint32_t processed = 0;  // prompt tokens consumed (prefill + decode steps)
        std::int32_t pos = 0;         // the next position the state will consume
        TokenId last = -1;            // the token the next decode consumes (the last accepted output)
        TokenId pending = -1;         // the sampled token of the open pending batch
        bool logits_pending = false;  // the logits of d_logits[lane] hold the next sample
        std::uint64_t seed = 0;
        std::uint32_t generated = 0;
        std::optional<runtime::ResolvedExecutionOptions> options;
        std::int32_t round_start = 0;  // the position the open pending round consumed from
        std::uint32_t round_count = 0; // the tokens the open pending round produced
        std::uint64_t prefill_ns = 0;  // the prompt calls' wall time
        std::uint64_t decode_ns = 0;   // the decode rounds' wall time
        std::uint64_t speculative_drafted = 0;
        std::uint64_t speculative_accepted = 0;
        std::uint32_t speculative_rounds = 0;
        bool terminal = false;
        std::uint64_t transaction = 0;
        std::uint32_t logical_position = 0;
    };

    const execution::Parameters& params;
    const Config& config;
    const TextConfig& text;
    ProgramOptions options;
    ProgramDevicePlan plan;
    std::int32_t vocab = 0, H = 0, S = 0, W = 0;
    std::uint32_t max_context = 0, concurrency = 1, prefill_chunk = 256;
    std::size_t state_bytes = 0;
    std::uint8_t* state_base = nullptr;
    std::vector<execution::SequenceState> states;
    std::unique_ptr<DeviceArena> arena;
    void* io = nullptr;
    TokenId* ids = nullptr;
    std::int32_t* positions = nullptr;
    TokenId* sampled = nullptr;
    std::vector<ops::SamplingConfig> h_configs;
    void* d_configs = nullptr;
    std::int32_t* counts = nullptr;
    std::uint8_t* hidden = nullptr;
    std::uint8_t* logits = nullptr;
    std::vector<Lane> lanes;
    bool binding = false;
    std::uint32_t binding_lane = 0;
    bool binding_ready = false;
    std::uint64_t next_transaction = 1;
    std::uint64_t pending_transaction = 0;
    // the pending batch's host storage
    std::array<TokenId, kMaximumConcurrency * 8> batch_tokens{};
    std::array<std::int32_t, kMaximumConcurrency> batch_counts{};
    std::array<SequenceHandle, kMaximumConcurrency> batch_rows{};
    std::size_t batch_row_count = 0;
    std::uint64_t reserved_bytes = 0;
    std::function<void()> waker;
    bool dspark = false;
    std::uint32_t drafts = 0;  // the configured draft count (draft_positions - 1 or options.draft_tokens)
    TokenId* draft_tokens_io = nullptr;
    float* draft_confidence_io = nullptr;
    std::uint32_t batch_stride = 1;

    // ---- helpers ----
    Lane& lane_for(SequenceHandle h) {
        if (ContractAccess::owner(h) != this || ContractAccess::lane(h) >= lanes.size()) {
            throw std::invalid_argument("deepseek_v41 program: the sequence handle does not belong to this Program");
        }
        Lane& lane = lanes[ContractAccess::lane(h)];
        if (!lane.bound || lane.epoch != ContractAccess::epoch(h)) {
            throw std::invalid_argument("deepseek_v41 program: stale sequence handle");
        }
        return lane;
    }
    SequenceHandle handle_for(std::uint32_t idx) const {
        return ContractAccess::handle(this, idx, lanes[idx].epoch);
    }
    const execution::SequenceState& state_for(std::uint32_t idx) const { return states[idx]; }
    execution::SequenceState& state_for(std::uint32_t idx) { return states[idx]; }

    void project_head(const std::uint8_t* hidden_row, std::uint32_t lane) {
        const execution::Parameters& p = params;
        Tensor x(const_cast<std::uint8_t*>(hidden_row), DType::BF16, {H, 1});
        Tensor out(logits + static_cast<std::size_t>(lane) * vocab * 2, DType::BF16, {vocab, 1});
        if (p.output_head.is_ggml()) {
            ops::ggml_linear(x, p.output_head.ggml, out, nullptr, 0, *arena, nullptr);
        } else {
            ops::linear(x, p.output_head.weight, out, p.output_head.policy, *arena, nullptr);
        }
    }

    void sample_lane(std::uint32_t lane_index) {
        Lane& lane = lanes[lane_index];
        const auto& ro = *lane.options;
        ops::SamplingConfig& cfg = h_configs[lane_index];
        cfg = ops::SamplingConfig{};
        cfg.temperature = ro.sampling.temperature;
        cfg.top_k = ro.sampling.top_k;
        cfg.top_p = ro.sampling.top_p;
        cfg.min_p = ro.sampling.min_p;
        cfg.presence_penalty = ro.sampling.presence_penalty;
        cfg.frequency_penalty = ro.sampling.frequency_penalty;
        cfg.seed = ro.sampling.seed;
        cfg.token_counts = counts + static_cast<std::size_t>(lane_index) * vocab;
        cfg.nonfinite = nullptr;
        check_cuda(cudaMemcpyAsync(static_cast<std::uint8_t*>(d_configs) +
                                       static_cast<std::size_t>(lane_index) * sizeof(ops::SamplingConfig),
                                   &cfg, sizeof(ops::SamplingConfig), cudaMemcpyHostToDevice, nullptr),
                   "the sampling config copy");
        // One row: the lane's logits column; the RNG key's logical position is the produced
        // token's position (the lane's next position after the forward).
        const std::int32_t logical = lane.pos;
        check_cuda(cudaMemcpy(positions + lane_index, &logical, 4, cudaMemcpyHostToDevice),
                   "the sampling position copy");
        Tensor lg(logits + static_cast<std::size_t>(lane_index) * vocab * 2, DType::BF16, {vocab, 1});
        Tensor out(sampled + lane_index, DType::I32, {1});
        Tensor pos(positions + lane_index, DType::I32, {1});
        ops::sample(lg, out, vocab, reinterpret_cast<const ops::SamplingConfig*>(d_configs) + lane_index, pos,
                    ops::kSamplePurposeDecode, *arena, nullptr);
        TokenId value = 0;
        check_cuda(cudaMemcpy(&value, sampled + lane_index, sizeof(TokenId), cudaMemcpyDeviceToHost),
                   "the sampled token copy");
        lane.pending = value;
    }

    // ---- prefill/decode ----
    void run_decode_step(std::uint32_t lane_index) {
        Lane& lane = lanes[lane_index];
        std::int32_t pos = lane.pos;
        TokenId id = lane.last;
        check_cuda(cudaMemcpy(ids + lane_index, &id, 4, cudaMemcpyHostToDevice), "the token copy");
        Tensor id_tensor(ids + lane_index, DType::I32, {1});
        Tensor hidden_tensor(hidden + static_cast<std::size_t>(lane_index) * H * 2, DType::BF16, {H, 1});
        Tensor logits_tensor(logits + static_cast<std::size_t>(lane_index) * vocab * 2, DType::BF16, {vocab, 1});
        execution::decode_forward(params, config, id_tensor, state_for(lane_index), pos, nullptr,
                                  hidden_tensor, &logits_tensor, *arena, nullptr);
        lane.pos = pos + 1;
    }

    // The lane's output logits for the next sample: either decode the last token or project the
    // prefill's last hidden column.
    void prepare_logits(std::uint32_t lane_index) {
        run_decode_step(lane_index);
        sample_lane(lane_index);
    }

    // One verify step: consume `id` at `pos` (the target forward), sample the target's token for
    // the next position; the lane's next position follows the produced token's position.
    TokenId verify_one(std::uint32_t idx, TokenId id, std::int32_t pos) {
        Lane& lane = lanes[idx];
        check_cuda(cudaMemcpy(ids + idx, &id, 4, cudaMemcpyHostToDevice), "the verify token copy");
        Tensor id_tensor(ids + idx, DType::I32, {1});
        Tensor h_tensor(hidden + static_cast<std::size_t>(idx) * H * 2, DType::BF16, {H, 1});
        Tensor l_tensor(logits + static_cast<std::size_t>(idx) * vocab * 2, DType::BF16, {vocab, 1});
        execution::decode_forward(params, config, id_tensor, state_for(idx), pos, nullptr, h_tensor,
                                  &l_tensor, *arena, nullptr);
        lane.pos = pos + 1;
        sample_lane(idx);
        return lane.pending;
    }

    // One DSpark speculative round: the draft block from the confirmed hidden ring, then the
    // target's verify on the matching prefix (the first target sample that differs is the
    // correction; the block's last draft, when all match, yields the bonus token). Returns the
    // round's tokens (the accepted and the correction/bonus); 0 means "no draft ran, decode the
    // plain way".
    std::uint32_t spec_round(std::uint32_t idx, std::uint32_t budget, std::vector<TokenId>& out) {
        out.clear();
        Lane& lane = lanes[idx];
        const std::int32_t P = lane.pos;
        const std::int32_t blocks = static_cast<std::int32_t>(text.dspark.blocks);
        const std::int32_t rows = std::min<std::int32_t>(128, P);
        const std::int32_t B = static_cast<std::int32_t>(text.dspark.draft_positions);
        if (rows <= 0 || budget < 2 || B < 2) return 0;
        auto scope = arena->scope();
        Tensor main_hidden = arena->alloc(DType::FP32, {blocks * H, rows});
        const std::uint8_t* ring = static_cast<const std::uint8_t*>(state_for(idx).draft_h.data);
        for (std::int32_t i = 0; i < rows; ++i) {
            const std::int32_t pos = P - rows + i;
            check_cuda(cudaMemcpyAsync(static_cast<std::uint8_t*>(main_hidden.data) +
                                           static_cast<std::size_t>(i) * blocks * H * 4,
                                       ring + static_cast<std::size_t>(pos & 127) * blocks * H * 4,
                                       static_cast<std::size_t>(blocks) * H * 4, cudaMemcpyDeviceToDevice,
                                       nullptr), "the hidden ring copy");
        }
        Tensor draft_t(draft_tokens_io, DType::I32, {B});
        Tensor conf_t(draft_confidence_io, DType::FP32, {1, B});
        execution::draft_round(params, config, main_hidden, rows, lane.last, P, draft_t, conf_t,
                               *arena, nullptr);
        std::vector<TokenId> draft(static_cast<std::size_t>(B));
        check_cuda(cudaMemcpy(draft.data(), draft_tokens_io, static_cast<std::size_t>(B) * 4,
                              cudaMemcpyDeviceToHost), "the draft copy");
        const int k = std::min<int>(static_cast<int>(drafts),
                                    std::min<int>(B - 1, static_cast<int>(budget) - 1));
        if (k <= 0) return 0;
        int accepted = 0;
        int fed = 0;
        while (true) {
            const TokenId in = draft[static_cast<std::size_t>(fed)];
            const TokenId c = verify_one(idx, in, P + fed);
            ++fed;
            if (accepted < k && c == draft[static_cast<std::size_t>(accepted + 1)]) {
                out.push_back(c);
                ++accepted;
                if (accepted == k) {
                    // All drafts accepted: the next target token is the bonus.
                    out.push_back(verify_one(idx, draft[static_cast<std::size_t>(k)], P + k));
                    ++fed;
                    break;
                }
                continue;
            }
            out.push_back(c);
            break;
        }
        return static_cast<std::uint32_t>(out.size());
    }

    void increment_counts(std::uint32_t lane_index, TokenId token) {
        if (token < 0 || token >= vocab) return;
        std::int32_t c = 0;
        check_cuda(cudaMemcpy(&c, counts + static_cast<std::size_t>(lane_index) * vocab + token, 4,
                              cudaMemcpyDeviceToHost), "the count read");
        c += 1;
        check_cuda(cudaMemcpy(counts + static_cast<std::size_t>(lane_index) * vocab + token, &c, 4,
                              cudaMemcpyHostToDevice), "the count write");
    }

    // ---- the contract methods ----
    RequestBasePlan plan_request(PreparedPrompt&& prompt, const runtime::ResolvedExecutionOptions& ro) {
        if (!prompt) throw std::invalid_argument("deepseek_v41: an empty prepared prompt");
        std::unique_ptr<PreparedPromptData> data = std::move(prompt).take();
        const auto n = static_cast<std::uint32_t>(data->token_ids.size());
        if (n == 0 || n > max_context) {
            throw std::invalid_argument("deepseek_v41: the prompt is empty or exceeds max_context");
        }
        auto base = std::make_unique<BasePlanImpl>();
        base->tokens = std::move(data->token_ids);
        base->options = ro;
        base->summary.prompt_tokens = n;
        base->summary.requested_output_tokens = ro.requested_output_tokens;
        const std::uint32_t capacity_output = max_context - n + 1U;
        base->summary.effective_output_tokens = std::min(ro.requested_output_tokens, capacity_output);
        base->summary.effective_limit_reason =
            ro.requested_output_tokens <= capacity_output ? FinishReason::OutputLimit : FinishReason::ContextCapacity;
        base->summary.publish_continuation = false;
        return RequestBasePlan(std::move(base));
    }

    std::vector<SourceCandidate> sources() {
        SourceCandidate root;
        root.reused_tokens = 0;
        root.reuse_path = PrefixReusePath::Root;
        return {root};
    }

    BindingReservation start_binding(const RequestBasePlan& base, runtime::LaneId lane_id, const SourceCandidate&) {
        if (binding) throw std::logic_error("deepseek_v41: a context transaction is already open");
        if (lane_id.value >= lanes.size() || lanes[lane_id.value].bound) {
            throw std::logic_error("deepseek_v41: the binding's lane is not free");
        }
        const BasePlanImpl& b = *base.impl_;
        Lane& lane = lanes[lane_id.value];
        lane = Lane{};
        lane.bound = true;
        lane.epoch += 1;
        lane.prompt = b.tokens;
        lane.options = b.options;
        lane.seed = b.options.sampling.seed;
        check_cuda(cudaMemset(state_base + state_bytes * lane_id.value, 0, state_bytes), "the state zero");
        check_cuda(cudaMemset(counts + static_cast<std::size_t>(lane_id.value) * vocab, 0,
                              static_cast<std::size_t>(vocab) * 4), "the counts zero");
        binding = true;
        binding_lane = lane_id.value;
        binding_ready = false;
        BindingReservation out;
        out.reserved = true;
        return out;
    }

    ContextProgress poll_context() {
        ContextProgress p;
        p.kind = ContextOperationKind::Bind;
        if (!binding) {
            p.complete = true;
            return p;
        }
        binding = false;
        p.advanced = true;
        p.complete = true;
        p.published = true;
        p.sequence = handle_for(binding_lane);
        return p;
    }

    bool has_context_transaction() const noexcept { return binding; }
    bool context_blocks(SequenceHandle) const noexcept { return false; }

    runtime::ResourceReservation reserve_units(std::span<const ExecutionUnit> units) {
        for (const ExecutionUnit& u : units) {
            const std::uint32_t ln = ContractAccess::lane(u.sequence);
            if (ContractAccess::owner(u.sequence) != this || ln >= lanes.size() || !lanes[ln].bound ||
                lanes[ln].epoch != ContractAccess::epoch(u.sequence)) {
                runtime::ResourceReservation out;
                out.reserved = false;
                out.shortage = runtime::ContextResourceUsage{};
                return out;
            }
        }
        runtime::ResourceReservation out;
        out.reserved = true;
        return out;
    }

    PrefillProgress advance_prefill(SequenceHandle sequence) {
        PrefillProgress progress;
        Lane& lane = lane_for(sequence);
        const auto prefill_start = std::chrono::steady_clock::now();
        const auto& ro = *lane.options;
        progress.summary.prompt_tokens = static_cast<std::uint32_t>(lane.prompt.size());
        progress.summary.reused_prompt_tokens = 0;
        progress.summary.prefix_reuse_path = PrefixReusePath::Root;
        const auto n = static_cast<std::uint32_t>(lane.prompt.size());
        const std::uint32_t processed_before = lane.processed;
        const std::uint32_t even = n & ~1U;
        // The prefill: the whole even prompt in one call (the forward workspace is sized for
        // max_context, the largest prompt the Program admits), so a long prompt is not pushed
        // onto the slow per-token decode path.
        if (lane.processed == 0 && even >= 2) {
            const std::uint32_t T = even;
            auto scope = arena->scope();
            Tensor ids_tensor = arena->alloc(DType::I32, {static_cast<std::int32_t>(T)});
            check_cuda(cudaMemcpyAsync(ids_tensor.data, lane.prompt.data(), T * 4, cudaMemcpyHostToDevice, nullptr),
                       "the prompt ids copy");
            Tensor hidden_tensor = arena->alloc(DType::BF16, {H, static_cast<std::int32_t>(T)});
            Tensor capture = arena->alloc(DType::FP32, {static_cast<std::int32_t>(text.dspark.blocks) * H,
                                                        static_cast<std::int32_t>(T)});
            execution::prefill_forward(params, config, ids_tensor, nullptr, &capture, hidden_tensor, nullptr,
                                       *arena, nullptr, &state_for(lane_index_of(lane)));
            lane.processed = T;
            lane.pos = static_cast<std::int32_t>(T);
            progress.processed_prompt_tokens = lane.processed - processed_before;
            if (T == n) {
                // The whole prompt was prefilled: the last hidden column's logits.
                project_head(static_cast<const std::uint8_t*>(hidden_tensor.data) +
                                 static_cast<std::size_t>(T - 1) * H * 2,
                             lane_index_of(lane));
                sample_lane(lane_index_of(lane));
            }
            progress.complete = lane.processed == n;
            if (progress.complete) {
                progress.pending.emplace(make_pending(sequence, lane, 1));
            }
            lane.prefill_ns += static_cast<std::uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - prefill_start).count());
            return progress;
        }
        // The remaining prompt tokens (the odd tail and any tokens past the first chunk): decode steps.
        while (lane.processed < n) {
            const TokenId id = lane.prompt[lane.processed];
            std::int32_t pos = static_cast<std::int32_t>(lane.processed);
            check_cuda(cudaMemcpy(ids + lane_index_of(lane), &id, 4, cudaMemcpyHostToDevice), "the prompt token copy");
            Tensor id_tensor(ids + lane_index_of(lane), DType::I32, {1});
            Tensor h_tensor(hidden + static_cast<std::size_t>(lane_index_of(lane)) * H * 2, DType::BF16, {H, 1});
            Tensor l_tensor(logits + static_cast<std::size_t>(lane_index_of(lane)) * vocab * 2, DType::BF16, {vocab, 1});
            execution::decode_forward(params, config, id_tensor, state_for(lane_index_of(lane)), pos, nullptr,
                                      h_tensor, &l_tensor, *arena, nullptr);
            lane.pos = pos + 1;
            lane.processed += 1;
            if (lane.processed == n) {
                sample_lane(lane_index_of(lane));
            }
        }
        progress.processed_prompt_tokens = lane.processed - processed_before;
        progress.complete = true;
        progress.pending.emplace(make_pending(sequence, lane, 1));
        lane.prefill_ns += static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - prefill_start).count());
        return progress;
    }

    std::uint32_t lane_index_of(const Lane& lane) const {
        return static_cast<std::uint32_t>(&lane - lanes.data());
    }

    PendingBatch make_pending(SequenceHandle sequence, Lane& lane, std::size_t rows) {
        (void)rows;
        batch_tokens[0] = lane.pending;
        batch_counts[0] = 1;
        batch_rows[0] = sequence;
        lane.round_start = lane.pos - 1;
        lane.round_count = 1;
        batch_stride = 1;
        batch_row_count = 1;
        pending_transaction = next_transaction++;
        lane.transaction = pending_transaction;
        PendingBatch batch;
        ContractAccess::set_pending(batch, this, pending_transaction,
                                    std::span<const SequenceHandle>(batch_rows.data(), 1),
                                    std::span<const TokenId>(batch_tokens.data(), 1),
                                    std::span<const std::int32_t>(batch_counts.data(), 1), 1,
                                    runtime::ExecutionTiming{});
        return batch;
    }

    PendingBatch decode(std::span<const SequenceHandle> sequences,
                        std::span<const runtime::RoundBudget> budgets) {
        const std::size_t rows = std::min(sequences.size(), kMaximumConcurrency);
        const auto decode_start = std::chrono::steady_clock::now();
        batch_row_count = rows;
        batch_stride = dspark ? (drafts + 1) : 1;
        for (std::size_t i = 0; i < rows; ++i) {
            Lane& lane = lane_for(sequences[i]);
            const std::uint32_t idx = static_cast<std::uint32_t>(ContractAccess::lane(sequences[i]));
            const std::uint32_t budget =
                i < budgets.size() ? budgets[i].generated_tokens_remaining : 1;
            std::uint32_t count = 0;
            if (dspark) {
                std::vector<TokenId> out;
                count = spec_round(idx, budget, out);
                for (std::uint32_t j = 0; j < count; ++j)
                    batch_tokens[i * batch_stride + j] = out[j];
            }
            if (count == 0) {
                const std::int32_t start = lane.pos;
                prepare_logits(idx);
                lane.round_start = start;
                batch_tokens[i * batch_stride] = lane.pending;
                count = 1;
            } else {
                lane.round_start = lane.pos - static_cast<std::int32_t>(count);
            }
            lane.round_count = count;
            batch_counts[i] = static_cast<std::int32_t>(count);
            batch_rows[i] = sequences[i];
            lane.pending = batch_tokens[i * batch_stride + count - 1];
            lane.transaction = 0;
        }
        const std::uint64_t decode_elapsed = static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - decode_start).count());
        for (std::size_t i = 0; i < rows; ++i) {
            lane_for(sequences[i]).decode_ns += decode_elapsed;
            lane_for(sequences[i]).transaction = next_transaction;
        }
        pending_transaction = next_transaction++;
        PendingBatch batch;
        ContractAccess::set_pending(batch, this, pending_transaction,
                                    std::span<const SequenceHandle>(batch_rows.data(), rows),
                                    std::span<const TokenId>(batch_tokens.data(), rows * batch_stride),
                                    std::span<const std::int32_t>(batch_counts.data(), rows),
                                    batch_stride, runtime::ExecutionTiming{});
        return batch;
    }

    runtime::ExecutionTiming append_forced(std::span<const SequenceHandle> sequences,
                                           std::span<const TokenId> row_major, std::uint32_t row_stride) {
        for (std::size_t i = 0; i < sequences.size() && i < kMaximumConcurrency; ++i) {
            Lane& lane = lane_for(sequences[i]);
            const std::uint32_t idx = static_cast<std::uint32_t>(ContractAccess::lane(sequences[i]));
            for (std::uint32_t j = 0; j < row_stride; ++j) {
                const TokenId id = row_major[i * row_stride + j];
                std::int32_t pos = lane.pos;
                check_cuda(cudaMemcpy(ids + idx, &id, 4, cudaMemcpyHostToDevice), "the forced token copy");
                Tensor id_tensor(ids + idx, DType::I32, {1});
                Tensor h_tensor(hidden + static_cast<std::size_t>(idx) * H * 2, DType::BF16, {H, 1});
                Tensor l_tensor(logits + static_cast<std::size_t>(idx) * vocab * 2, DType::BF16, {vocab, 1});
                execution::decode_forward(params, config, id_tensor, state_for(idx), pos, nullptr, h_tensor,
                                          &l_tensor, *arena, nullptr);
                lane.pos = pos + 1;
                lane.generated += 1;
            }
            lane.last = row_major[i * row_stride + row_stride - 1];
        }
        return runtime::ExecutionTiming{};
    }

    CommitResult commit(std::span<const runtime::CommitDecision> decisions) {
        CommitResult result;
        result.row_count = batch_row_count;
        for (std::size_t i = 0; i < batch_row_count; ++i) {
            CommitRowResult& row = result.rows[i];
            const runtime::CommitDecision& d = decisions[i];
            Lane& lane = lane_for(batch_rows[i]);
            const std::uint32_t idx = static_cast<std::uint32_t>(ContractAccess::lane(batch_rows[i]));
            if (d.cancelled) {
                row.disposition = runtime::CommitDisposition::CancelledReleased;
                lane.bound = false;
                continue;
            }
            if (d.failed) {
                row.disposition = runtime::CommitDisposition::FailedReleased;
                lane.bound = false;
                continue;
            }
            if (d.accepted_tokens > 0) {
                const std::uint32_t take =
                    std::min<std::uint32_t>(d.accepted_tokens, lane.round_count ? lane.round_count : 1);
                for (std::uint32_t j = 0; j < take; ++j)
                    increment_counts(idx, batch_tokens[i * batch_stride + j]);
                lane.generated += take;
                lane.last = batch_tokens[i * batch_stride + take - 1];
                lane.pos = lane.round_start + static_cast<std::int32_t>(take);
                if (dspark) {
                    const std::uint32_t drafted = lane.round_count > 1 ? lane.round_count - 1 : 0;
                    const std::uint32_t accepted_drafts = take > 1 ? take - 1 : 0;
                    row.speculative_counters.rounds = 1;
                    row.speculative_counters.drafted_tokens = drafted;
                    row.speculative_counters.accepted_tokens = accepted_drafts;
                    lane.speculative_rounds += 1;
                    lane.speculative_drafted += drafted;
                    lane.speculative_accepted += accepted_drafts;
                }
            }
            row.timings.prefill_seconds = static_cast<double>(lane.prefill_ns) * 1e-9;
            row.timings.decode_seconds = static_cast<double>(lane.decode_ns) * 1e-9;
            row.timings.decode_share_seconds = static_cast<double>(lane.decode_ns) * 1e-9;
            if (dspark) {
                row.speculative.backend = SpeculativeBackend::DSpark;
                row.speculative.enabled = true;
                row.speculative.draft_window = drafts;
                row.speculative.rounds = lane.speculative_rounds;
                row.speculative.drafted_tokens = lane.speculative_drafted;
                row.speculative.accepted_tokens = lane.speculative_accepted;
            }
            if (d.terminal) {
                row.disposition = runtime::CommitDisposition::Finishable;
            } else {
                row.disposition = runtime::CommitDisposition::Active;
            }
            lane.transaction = 0;
        }
        pending_transaction = 0;
        batch_row_count = 0;
        return result;
    }

    DiscardResult discard(PendingBatch&&) noexcept {
        DiscardResult out;
        out.status = runtime::ConsumeStatus::Consumed;
        out.row_count = batch_row_count;
        for (std::size_t i = 0; i < batch_row_count; ++i) {
            const std::uint32_t ln = ContractAccess::lane(batch_rows[i]);
            if (ContractAccess::owner(batch_rows[i]) == this && ln < lanes.size()) {
                lanes[ln].transaction = 0;
            }
        }
        batch_row_count = 0;
        pending_transaction = 0;
        return out;
    }

    void lane_timings(const Lane& lane, GenerationTimings& timings, SpeculativeStats* speculative) const {
        timings.prefill_seconds = static_cast<double>(lane.prefill_ns) * 1e-9;
        timings.decode_seconds = static_cast<double>(lane.decode_ns) * 1e-9;
        timings.decode_share_seconds = static_cast<double>(lane.decode_ns) * 1e-9;
        if (speculative != nullptr && dspark) {
            speculative->backend = SpeculativeBackend::DSpark;
            speculative->enabled = true;
            speculative->draft_window = drafts;
            speculative->rounds = lane.speculative_rounds;
            speculative->drafted_tokens = lane.speculative_drafted;
            speculative->accepted_tokens = lane.speculative_accepted;
        }
    }
    FinishResult finish(SequenceHandle sequence) noexcept {
        FinishResult out;
        try {
            Lane& lane = lane_for(sequence);
            lane_timings(lane, out.timings, &out.speculative);
            lane.bound = false;
            lane.terminal = true;
            out.status = runtime::ConsumeStatus::Consumed;
        } catch (...) {
            out.status = runtime::ConsumeStatus::InvariantMismatch;
        }
        return out;
    }
    AbortResult abort(SequenceHandle sequence) noexcept {
        AbortResult out;
        try {
            Lane& lane = lane_for(sequence);
            lane_timings(lane, out.timings, &out.speculative);
            lane.bound = false;
            out.status = runtime::ConsumeStatus::Consumed;
        } catch (...) {
            out.status = runtime::ConsumeStatus::InvariantMismatch;
        }
        return out;
    }
    void release_all() noexcept {
        for (Lane& lane : lanes) lane.bound = false;
        binding = false;
        batch_row_count = 0;
    }
    bool recover() noexcept { return false; }

    MemoryUsage memory_usage() const noexcept {
        MemoryUsage out;
        out.device.state = plan.state;
        out.device.workspace = plan.workspace + plan.io;
        out.device.reserved = reserved_bytes;
        return out;
    }
    void set_reserved_bytes(std::uint64_t bytes) noexcept { reserved_bytes = bytes; }
    MemorySummary memory_summary() const noexcept {
        MemorySummary out;
        out.max_context = max_context;
        out.kv_capacity = max_context;
        out.sequence.capacity_bytes = plan.state;
        out.sequence.used_bytes = plan.state;
        out.workspace.capacity_bytes = plan.workspace + plan.io;
        out.workspace.used_bytes = plan.workspace + plan.io;
        out.workspace_logical_peak_bytes = plan.workspace + plan.io;
        return out;
    }
    HybridPrefixCacheStats prefix_stats() const noexcept { return {}; }
    PhysicalUsageSnapshot physical_usage() const noexcept {
        PhysicalUsageSnapshot out;
        std::uint32_t bound = 0;
        for (const Lane& lane : lanes) bound += lane.bound ? 1 : 0;
        out.occupied.state_slots = bound;
        out.capacity.state_slots = concurrency;
        return out;
    }
    bool reclaim(runtime::ContextResourceUsage) { return false; }
    void hold_queue(std::span<const RequestBasePlan* const>, std::span<const ResumeState* const>) {}
    std::uint32_t pause_replay_tokens(SequenceHandle) const noexcept { return 0; }
    bool start_pause(SequenceHandle) { return false; }
    ReplayProgress advance_replay(SequenceHandle) noexcept { return ReplayProgress{}; }
    void set_waker(std::function<void()> w) { waker = std::move(w); }
};

}  // namespace detail

Program::Program(const execution::Parameters& parameters, DeviceContext& device, ProgramOptions options)
    : impl_(std::make_unique<detail::ProgramImpl>(parameters, device, std::move(options))) {}
Program::~Program() noexcept = default;

ProgramDevicePlan Program::plan_device(const ProgramOptions& options, const Config& config) {
    const TextConfig& text = config.text;
    ProgramDevicePlan plan;
    const std::uint32_t concurrency =
        std::max<std::uint32_t>(1, std::min<std::uint32_t>(options.max_concurrency, kMaximumConcurrency));
    plan.state = execution::sequence_state_bytes(text, static_cast<std::int32_t>(options.max_context)) * concurrency;
    const std::uint64_t forward = forward_workspace_bytes(
        static_cast<std::uint32_t>(options.max_context), static_cast<std::uint32_t>(text.vocab_size),
        static_cast<std::uint32_t>(text.hidden_size),
        static_cast<std::uint32_t>(text.mhc.streams), static_cast<std::uint32_t>(text.moe.intermediate),
        static_cast<std::uint32_t>(text.moe.top_k));
    plan.workspace = forward + ops::sampling_workspace_capacity_bytes(
                                   static_cast<std::int32_t>(text.vocab_size), 1,
                                   static_cast<std::int32_t>(concurrency));
    plan.io = io_bytes(concurrency, static_cast<std::uint32_t>(text.vocab_size),
                       static_cast<std::uint32_t>(text.hidden_size));
    return plan;
}

const ProgramDevicePlan& Program::device_plan() const noexcept { return impl_->plan; }

RequestBasePlan Program::plan_request(PreparedPrompt&& prompt, const runtime::ResolvedExecutionOptions& options) {
    return impl_->plan_request(std::move(prompt), options);
}
std::vector<SourceCandidate> Program::hybrid_sources(const RequestBasePlan& base, const ResumeState*) {
    (void)base;
    return impl_->sources();
}
BindingReservation Program::start_binding(const RequestBasePlan& base, runtime::LaneId lane,
                                          const SourceCandidate& source, ResumeState*, ExecutionUnitKind,
                                          std::uint32_t) {
    return impl_->start_binding(base, lane, source);
}
ContextProgress Program::poll_context(runtime::CancellationFlagView) { return impl_->poll_context(); }
bool Program::has_context_transaction() const noexcept { return impl_->has_context_transaction(); }
bool Program::context_blocks(SequenceHandle sequence) const noexcept {
    (void)sequence;
    return impl_->context_blocks(sequence);
}
runtime::ResourceReservation Program::reserve_units(std::span<const ExecutionUnit> units) {
    return impl_->reserve_units(units);
}
PrefillProgress Program::advance_prefill(SequenceHandle sequence, runtime::ExecutionTiming*,
                                         runtime::TokenMaskProvider*) {
    return impl_->advance_prefill(sequence);
}
PrefillGroupProgress Program::advance_prefill_group(std::span<const SequenceHandle> sequences,
                                                    runtime::ExecutionTiming*, runtime::TokenMaskProvider*) {
    PrefillGroupProgress out;
    for (const SequenceHandle& s : sequences) {
        out.lanes.push_back(impl_->advance_prefill(s));
        out.lanes.back().pending.reset();
        out.completed.push_back(static_cast<std::uint32_t>(out.lanes.size() - 1));
    }
    if (!sequences.empty()) out.pending.emplace(impl_->make_pending(sequences.front(), impl_->lane_for(sequences.front()), 1));
    return out;
}
PendingBatch Program::decode(std::span<const SequenceHandle> sequences, std::span<const runtime::RoundBudget> budgets,
                             runtime::ExecutionTiming*, runtime::TokenMaskProvider*) {
    return impl_->decode(sequences, budgets);
}
runtime::ExecutionTiming Program::append_forced_tokens(std::span<const SequenceHandle> sequences,
                                                       std::span<const TokenId> row_major_tokens,
                                                       std::uint32_t row_stride,
                                                       std::span<const std::optional<std::uint32_t>>,
                                                       runtime::ExecutionTiming*) {
    return impl_->append_forced(sequences, row_major_tokens, row_stride);
}
CommitResult Program::commit(PendingBatch&&, std::span<const runtime::CommitDecision> decisions,
                             runtime::CommitObservation, runtime::ExecutionTiming*) {
    return impl_->commit(decisions);
}
DiscardResult Program::abort_pending(PendingBatch&& pending) noexcept { return impl_->discard(std::move(pending)); }
FinishResult Program::finish(SequenceHandle sequence) noexcept { return impl_->finish(sequence); }
AbortResult Program::abort(SequenceHandle sequence) noexcept { return impl_->abort(sequence); }
void Program::fail_all_cleanup() noexcept { impl_->release_all(); }
bool Program::recover_after_failure() noexcept { return impl_->recover(); }
void Program::shutdown_cleanup() noexcept { impl_->release_all(); }
void Program::set_maintenance_waker(std::function<void()> waker) { impl_->set_waker(std::move(waker)); }
HybridPrefixCacheStats Program::hybrid_stats() const noexcept { return impl_->prefix_stats(); }
PhysicalUsageSnapshot Program::physical_usage() const noexcept { return impl_->physical_usage(); }
bool Program::hybrid_reclaim(runtime::ContextResourceUsage shortage) { return impl_->reclaim(shortage); }
void Program::hybrid_hold_queue(std::span<const RequestBasePlan* const> q, std::span<const ResumeState* const> r) {
    impl_->hold_queue(q, r);
}
std::uint32_t Program::pause_replay_tokens(SequenceHandle sequence) const noexcept {
    return impl_->pause_replay_tokens(sequence);
}
bool Program::start_pause(SequenceHandle sequence, runtime::ExecutionTiming*) {
    return impl_->start_pause(sequence);
}
ReplayProgress Program::advance_replay(SequenceHandle sequence, runtime::ExecutionTiming*) {
    return impl_->advance_replay(sequence);
}
MemoryUsage Program::memory_usage() const noexcept { return impl_->memory_usage(); }
void Program::set_reserved_bytes(std::uint64_t bytes) noexcept { impl_->set_reserved_bytes(bytes); }
MemorySummary Program::memory_summary() const noexcept { return impl_->memory_summary(); }

}  // namespace infernix::models::deepseek_v41
