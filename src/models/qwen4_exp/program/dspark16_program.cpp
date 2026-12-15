// The ALDRISE Q4-DSpark-16 drafter in Qwen4Exp's Program: the block-diffusion drafter's context
// ring, tap5/hc4 conditioning features and io. The spec round and the context materialization ride
// with the drafter's execution; this file owns the device allocation and the drafter's creation.

#include "models/qwen4_exp/program/program_impl.h"

#include "infernix/ops/hyper_connection.h"

#include <memory>
#include <vector>

namespace infernix::models::qwen4_exp::detail {

void ProgramImpl::allocate_dspark16(std::int32_t lanes, std::uint64_t& allocated) {
    dspark16_io_ = plan_.dspark16_io;
    allocate(dspark16_features_, plan_.dspark16_features, allocated);
    // A zero ring: every slot a proposal may read before its context lands holds finite values.
    allocate(dspark16_ring_backing_, plan_.dspark16_ring, allocated);
    dspark16_ring_backing_.fill(0);
    dspark16_ring_ = std::make_unique<CyclicKVCache>(DeviceSpan{dspark16_ring_backing_.p, dspark16_ring_backing_.bytes},
                                                     plan_.dspark16_ring_layout);
    allocate(dspark16_device_, 4ULL * dspark16_io_.words, allocated);
    dspark16_device_.fill(0);
    dspark16_host_ = PinnedHostBuffer(4ULL * dspark16_io_.words);
    for (auto& drafts : dspark16_drafts_) { drafts.assign(static_cast<std::size_t>(dspark16_k_), 0); }
    dspark16_propose_graphs_.resize(2ULL * static_cast<std::size_t>(lanes));
    dspark16_context_graphs_.resize(static_cast<std::size_t>(lanes) * max_width_);
    dspark16_alt_propose_graphs_.resize(2ULL * static_cast<std::size_t>(lanes));
    dspark16_alt_context_graphs_.resize(static_cast<std::size_t>(lanes) * max_width_);
}

namespace {
// Lightweight prompt domain router for the resident 2-specialist DSpark16/24 pool:
// returns 0 (primary = deep/code/math) or 1 (alt = prose/general).
std::uint8_t classify_dspark16_specialist(const std::vector<std::int32_t>& history,
                                          const qwen3_5::FrontendResources& resources) {
    if (history.empty() || !resources.tokenizer) { return 0; }
    const std::size_t n     = std::min<std::size_t>(history.size(), 256);
    const std::size_t start = history.size() - n;
    std::string lower       = resources.tokenizer->decode(
        std::span<const int>(history.data() + start, n));
    for (char& ch : lower) {
        if (ch >= 'A' && ch <= 'Z') { ch = static_cast<char>(ch - 'A' + 'a'); }
    }
    static constexpr const char* kDeepMarkers[] = {
        "c++", "python", "rust", "golang", "struct ", "class ", "def ", "func ", "std::",
        "include", "implement", "lock-free", "algorithm", "function", "buffer", "atomic",
        "solve", "prove", "divisible", "integer", "equation", "theorem", "polynomial",
        "n^2", "$$", "\\equiv", "->", "::", "();", "```",
    };
    for (const char* marker : kDeepMarkers) {
        if (lower.find(marker) != std::string::npos) { return 0; }
    }
    return 1;
}
} // namespace

void ProgramImpl::create_dspark16_drafter() {
    std::vector<CyclicKVCacheLayerView> ring;
    for (std::uint32_t l = 0; l < dspark16_ring_->layer_count(); ++l) { ring.push_back(dspark16_ring_->layer_view(l)); }
    // The DSpark16 drafter scores with its own sub-vocabulary lm_head; it reads no target head.
    dspark16_drafter_ = std::make_unique<execution::DSpark16>(
        parameters_, *parameters_.dspark16, *parameters_.model.config().dspark16, device_, *work_, ring,
        options_.max_context);
    if (parameters_.dspark16_alt && parameters_.model.config().dspark16_alt) {
        dspark16_alt_drafter_ = std::make_unique<execution::DSpark16>(
            parameters_, *parameters_.dspark16_alt, *parameters_.model.config().dspark16_alt, device_, *work_,
            std::move(ring), options_.max_context);
    }
}

std::pair<std::size_t, std::size_t> ProgramImpl::dspark16_verify_planes(std::int32_t batch, std::int32_t K, bool tree_round) {
    const cudaStream_t s = device_.stream;
    constexpr std::int32_t C = ops::aldrise::kDSpark16Candidates;
    if (batch <= 0 || K < 0 || K >= max_width_) {
        throw std::invalid_argument("Qwen4Exp DSpark16: invalid verification candidate geometry");
    }
    bool copies   = false;
    bool stitched = false;
    for (std::int32_t b = 0; b < batch; ++b) {
        copies   = copies || (from_ngram_[b] && !drafts_[b].empty());
        stitched = stitched || (!from_ngram_[b] && stitched_ngram_[b] && !drafts_[b].empty());
    }
    // Candidates and q are stored candidate-fastest [C, K, batch]: when there are no n-gram copy
    // or stitched rows, no tree round, and either batch == 1 or K == dspark16_k_, the proposal
    // buffers already match.
    if (!tree_round && !copies && !stitched && (batch == 1 || K == dspark16_k_)) {
        return {dspark16_io_.candidates, dspark16_io_.q};
    }
    if (!tree_round && !copies && !stitched) {
        const std::size_t source_pitch = 4ULL * C * static_cast<std::size_t>(dspark16_k_);
        const std::size_t target_pitch = 4ULL * C * static_cast<std::size_t>(K);
        for (const auto [from, to] : {std::pair{dspark16_io_.candidates, dspark16_io_.verify_candidates},
                                      std::pair{dspark16_io_.q, dspark16_io_.verify_q}}) {
            CUDA_CHECK(cudaMemcpy2DAsync(dspark16_device(to), target_pitch, dspark16_device(from), source_pitch,
                                         target_pitch, static_cast<std::size_t>(batch), cudaMemcpyDeviceToDevice, s));
        }
        return {dspark16_io_.verify_candidates, dspark16_io_.verify_q};
    }
    std::int32_t* host_candidates = dspark16_host(dspark16_io_.verify_candidates);
    auto* host_q                  = reinterpret_cast<float*>(dspark16_host(dspark16_io_.verify_q));
    for (std::int32_t b = 0; b < batch; ++b) {
        const auto n = static_cast<std::int32_t>(drafts_[b].size());
        if (n == 0) { continue; }
        const std::size_t row = static_cast<std::size_t>(b) * K * C;
        const std::int32_t neural_n =
            from_ngram_[b] ? 0 : (stitched_ngram_[b] ? neural_draft_count_[b] : n);
        if (neural_n > 0) {
            const std::size_t from = static_cast<std::size_t>(b) * dspark16_k_ * C;
            CUDA_CHECK(cudaMemcpyAsync(dspark16_device(dspark16_io_.verify_candidates + row),
                                       dspark16_device(dspark16_io_.candidates + from), 4ULL * C * neural_n,
                                       cudaMemcpyDeviceToDevice, s));
            CUDA_CHECK(cudaMemcpyAsync(dspark16_device(dspark16_io_.verify_q + row),
                                       dspark16_device(dspark16_io_.q + from), 4ULL * C * neural_n,
                                       cudaMemcpyDeviceToDevice, s));
            if (tree_round && row_is_tree_[b] && n < K) {
                const std::int32_t sides = std::min(tree_side_count_[b], K - n);
                for (std::int32_t s_i = 0; s_i < sides; ++s_i) {
                    const std::int32_t parent =
                        std::clamp<std::int32_t>(tree_side_parents_[b][static_cast<std::size_t>(s_i)], 0,
                                                 std::max<std::int32_t>(0, neural_n - 1));
                    CUDA_CHECK(cudaMemcpyAsync(
                        dspark16_device(dspark16_io_.verify_candidates + row + static_cast<std::size_t>(n + s_i) * C),
                        dspark16_device(dspark16_io_.candidates + from + static_cast<std::size_t>(parent) * C),
                        4ULL * C, cudaMemcpyDeviceToDevice, s));
                    CUDA_CHECK(cudaMemcpyAsync(
                        dspark16_device(dspark16_io_.verify_q + row + static_cast<std::size_t>(n + s_i) * C),
                        dspark16_device(dspark16_io_.q + from + static_cast<std::size_t>(parent) * C),
                        4ULL * C, cudaMemcpyDeviceToDevice, s));
                }
            }
        }
        if (neural_n < n) {
            for (std::int32_t j = neural_n; j < n; ++j) {
                const std::int32_t token = drafts_[b][static_cast<std::size_t>(j)];
                for (std::int32_t c = 0; c < C; ++c) {
                    host_candidates[row + j * C + c] = (token + c) % token_domain_;
                    host_q[row + j * C + c]          = c == 0 ? 1.0F : 0.0F;
                }
            }
            const std::size_t offset = row + static_cast<std::size_t>(neural_n) * C;
            const std::size_t bytes  = 4ULL * C * static_cast<std::size_t>(n - neural_n);
            upload_pinned(dspark16_device(dspark16_io_.verify_candidates + offset), host_candidates + offset, bytes, s);
            upload_pinned(dspark16_device(dspark16_io_.verify_q + offset), host_q + offset, bytes, s);
        }
    }
    return {dspark16_io_.verify_candidates, dspark16_io_.verify_q};
}

execution::DSpark16ProposalCall ProgramImpl::dspark16_proposal_call(std::int32_t batch, std::int32_t active_k) {
    const std::int32_t K = (active_k > 0 && active_k <= dspark16_k_) ? active_k : dspark16_k_;
    const std::int32_t W = K + 1;
    constexpr std::int32_t C = ops::aldrise::kDSpark16Candidates;
    return {.anchors         = Tensor(dspark16_device(dspark16_io_.anchors), DType::I32, {batch}),
            .frontiers       = Tensor(dspark16_device(dspark16_io_.frontiers), DType::I32, {batch}),
            .valid_columns   = Tensor(dspark16_device(dspark16_io_.valid), DType::I32, {batch}),
            .slots           = Tensor(dspark16_device(dspark16_io_.slots), DType::I32, {batch}),
            .history         = Tensor(dspark16_device(dspark16_io_.history), DType::I32, {5, batch}),
            .configs         = static_cast<const ops::SamplingConfig*>(configs_.p),
            .batch           = batch,
            .width           = W,
            .ids             = Tensor(dspark16_device(dspark16_io_.ids), DType::I32, {W, batch}),
            .positions       = Tensor(dspark16_device(dspark16_io_.positions), DType::I32, {W, batch}),
            .drafts          = Tensor(dspark16_device(dspark16_io_.drafts), DType::I32, {K, batch}),
            .candidates      = Tensor(dspark16_device(dspark16_io_.candidates), DType::I32, {C, K, batch}),
            .proposal_q      = Tensor(dspark16_device(dspark16_io_.q), DType::FP32, {C, K, batch}),
            .confidence      = Tensor(dspark16_device(dspark16_io_.confidence), DType::FP32, {K, batch})};
}

void ProgramImpl::dspark16_propose(std::span<const std::uint32_t> lanes, const std::function<void()>& while_drafting) {
    const cudaStream_t s = device_.stream;
    const auto batch     = static_cast<std::int32_t>(lanes.size());
    // Adaptive proposal depth on GB10 (ALDRISE V8.0 Table 4): use K=10 on normal Code/Prose rounds
    // (EMA accepted < 4.2) to save 33% of Markov/Engram/trunk work, and switch to full K=15 when
    // acceptance climbs (e.g. Math, AL ~ 7-8).
    const bool use_alt = (batch == 1 && dspark16_alt_drafter_ != nullptr && lanes_[lanes[0]].dspark16_specialist == 1);
    const std::int32_t spec_max_k =
        use_alt ? static_cast<std::int32_t>(parameters_.model.config().dspark16_alt->block_size - 1) : dspark16_k_;
    const bool use_short_k =
        batch == 1 && spec_max_k > 10 && lanes_[lanes[0]].dspark16_accept_ema < 4.2;
    const std::int32_t K = use_short_k ? 10 : spec_max_k, W = K + 1;
    // Each row's block starts at its unprocessed anchor; the ring holds every earlier position.
    auto* configs = static_cast<ops::SamplingConfig*>(host_configs_.data());
    for (std::int32_t b = 0; b < batch; ++b) {
        const Lane& lane                       = lanes_[lanes[b]];
        dspark16_host(dspark16_io_.anchors)[b]   = lane.history.back();
        // The Engram history {t5,t4,t3,t2,anchor} = the lane's last 5 committed tokens (one row per
        // batch row). The drafter's select rolls it forward after each column, so column j is
        // conditioned on the drafts [0,j) exactly as the reference's d_hist_cur. r=0 -> t5 (oldest)
        // ... r=4 -> anchor (newest = history.back()); zero-pad when history < 5.
        const std::size_t hs = lane.history.size();
        std::int32_t* hist = dspark16_host(dspark16_io_.history) + static_cast<std::size_t>(b) * 5;
        for (std::int32_t r = 0; r < 5; ++r) {
            const std::int64_t index = static_cast<std::int64_t>(hs) - 5 + r;
            hist[r] = index >= 0 ? lane.history[static_cast<std::size_t>(index)] : 0;
        }
        dspark16_host(dspark16_io_.frontiers)[b] = static_cast<std::int32_t>(lane.state_tokens);
        dspark16_host(dspark16_io_.valid)[b]     = W;
        dspark16_host(dspark16_io_.slots)[b]     = static_cast<std::int32_t>(lanes[b]);
        configs[b]                              = lane.sampling;
        configs[b].mask                         = {};
        configs[b].nonfinite                    = nullptr; // a draft's selection never fails the request
    }
    upload_pinned(dspark16_device_.p, dspark16_host_.data(), 4ULL * dspark16_io_.ids, s);
    upload_pinned(configs_.p, configs, sizeof(ops::SamplingConfig) * batch, s);
    const execution::DSpark16ProposalCall call = dspark16_proposal_call(batch, K);
    const std::size_t graph_idx =
        (use_short_k ? static_cast<std::size_t>(options_.max_concurrency) : std::size_t{0}) +
        static_cast<std::size_t>(batch - 1);
    auto& graph   = use_alt ? dspark16_alt_propose_graphs_[graph_idx] : dspark16_propose_graphs_[graph_idx];
    auto& drafter = use_alt ? *dspark16_alt_drafter_ : *dspark16_drafter_;
    replay(graph, [&] { drafter.propose(call); });
    // The drafts and their probabilities (adjacent regions) in one copy.
    CUDA_CHECK(cudaMemcpyAsync(dspark16_host(dspark16_io_.drafts), dspark16_device(dspark16_io_.drafts),
                               4ULL * (dspark16_io_.confidence - dspark16_io_.drafts + static_cast<std::size_t>(K) * batch),
                               cudaMemcpyDeviceToHost, s));
    // Each row's slot-0 candidates (remapped, candidate-fastest) on the host: the root-fork tree's
    // side tokens.
    if (batch == 1 && (options_.univer_trees || options_.dspark16_trees)) {
        constexpr std::int32_t C    = ops::aldrise::kDSpark16Candidates;
        const std::size_t law_bytes = 4ULL * C * static_cast<std::size_t>(K) * static_cast<std::size_t>(batch);
        CUDA_CHECK(cudaMemcpyAsync(dspark16_host(dspark16_io_.candidates), dspark16_device(dspark16_io_.candidates),
                                   law_bytes, cudaMemcpyDeviceToHost, s));
        CUDA_CHECK(cudaMemcpyAsync(dspark16_host(dspark16_io_.q), dspark16_device(dspark16_io_.q),
                                   law_bytes, cudaMemcpyDeviceToHost, s));
    }
    if (while_drafting) {
        device_.flush();
        while_drafting();
    }
    device_.synchronize();
    const auto* confidence = reinterpret_cast<const float*>(dspark16_host(dspark16_io_.confidence));
    for (std::int32_t b = 0; b < batch; ++b) {
        dspark16_confident_[b] = K;
        for (std::int32_t j = 0; j < K; ++j) {
            dspark16_drafts_[b][static_cast<std::size_t>(j)] = dspark16_host(dspark16_io_.drafts)[b * K + j];
            dspark16_confidence_[b][static_cast<std::size_t>(j)] = confidence[b * K + j];
            if (dspark16_confident_[b] == K && static_cast<double>(confidence[b * K + j]) < options_.draft_min_p) {
                dspark16_confident_[b] = j;
            }
        }
    }
}

execution::DSpark16ContextCall ProgramImpl::dspark16_context_call(std::int32_t batch, std::int32_t W) {
    auto* io = static_cast<std::byte*>(io_device_.p);
    // The round's contiguous tap5 [taps*H, W, batch] and HC4 [4*H, W, batch] conditioning features,
    // positions [W, batch] and lanes, and each row's committed column count.
    return {.features  = dspark16_feature_columns(0, W * batch).view({dspark16_feature_rows(), W, batch}),
            .hc4       = dspark16_hc4_columns(0, W * batch).view({dspark16_hc4_rows(), W, batch}),
            .positions = Tensor(io + io_layout_.positions, DType::I32, {W, batch}),
            .counts    = Tensor(spec_device(spec_layout_.commit), DType::I32, {batch}),
            .slots     = Tensor(io + io_layout_.slots, DType::I32, {batch}),
            .min_count = 0,
            .max_count = static_cast<std::uint32_t>(W)};
}

void ProgramImpl::dspark16_settle_frontiers(std::span<const SequenceHandle> rows, const std::int32_t* commit) {
    for (std::size_t b = 0; b < rows.size(); ++b) {
        Lane& lane = lanes_[ContractAccess::lane(rows[b])];
        if (commit[b] > 0) {
            lane.dspark16_frontier   = lane.state_tokens;
            lane.dspark16_accept_ema = 0.75 * lane.dspark16_accept_ema + 0.25 * static_cast<double>(commit[b]);
        }
    }
}

void ProgramImpl::dspark16_catch_up(std::span<const SequenceHandle> rows, std::int32_t W, const std::int32_t* commit) {
    const auto batch                          = static_cast<std::int32_t>(rows.size());
    const execution::DSpark16ContextCall call = dspark16_context_call(batch, W);
    const bool use_alt = (batch == 1 && dspark16_alt_drafter_ != nullptr &&
                          lanes_[ContractAccess::lane(rows[0])].dspark16_specialist == 1);
    const std::size_t idx = static_cast<std::size_t>(batch - 1) * max_width_ + (W - 1);
    auto& graph           = use_alt ? dspark16_alt_context_graphs_[idx] : dspark16_context_graphs_[idx];
    auto& drafter         = use_alt ? *dspark16_alt_drafter_ : *dspark16_drafter_;
    replay(graph, [&] { drafter.materialize(call); });
    dspark16_settle_frontiers(rows, commit);
}

void ProgramImpl::dspark16_call_context(std::int32_t batch, std::int32_t width) {
    if (batch != 1) { throw std::logic_error("Qwen4Exp DSpark16: a prefill call or forced tokens of several rows"); }
    const auto* positions = reinterpret_cast<const std::int32_t*>(host_io() + io_layout_.positions);
    const auto* slots     = reinterpret_cast<const std::int32_t*>(host_io() + io_layout_.slots);
    const std::int32_t column = plan_.dspark16_round_columns;
    const std::int32_t n      = std::min(width, dim(plan_.dspark16_config->window));
    if (n <= 0) { return; }
    // A restore into the lane's ring or a copy-out of it lands first.
    dspark16_wait_copies(lanes_.at(static_cast<std::size_t>(slots[0])));
    const cudaStream_t s            = device_.stream;
    std::int32_t* context_positions = dspark16_host(dspark16_io_.context_positions);
    for (std::int32_t i = 0; i < n; ++i) { context_positions[i] = positions[width - n + i]; }
    *dspark16_host(dspark16_io_.context_count) = n;
    *dspark16_host(dspark16_io_.context_slot)  = slots[0];
    upload_pinned(dspark16_device(dspark16_io_.context_positions), context_positions,
                  4ULL * (dspark16_io_.context_slot + 1 - dspark16_io_.context_positions), s);
    execution::DSpark16ContextCall call{
        .features  = dspark16_feature_columns(column, n).view({dspark16_feature_rows(), n, 1}),
        .hc4       = dspark16_hc4_columns(column, n).view({dspark16_hc4_rows(), n, 1}),
        .positions = Tensor(dspark16_device(dspark16_io_.context_positions), DType::I32, {n, 1}),
        .counts    = Tensor(dspark16_device(dspark16_io_.context_count), DType::I32, {1}),
        .slots     = Tensor(dspark16_device(dspark16_io_.context_slot), DType::I32, {1}),
        .min_count = static_cast<std::uint32_t>(n),
        .max_count = static_cast<std::uint32_t>(n)};
    Lane& lane = lanes_.at(static_cast<std::size_t>(slots[0]));
    if (dspark16_alt_drafter_ != nullptr && !lane.dspark16_routed) {
        lane.dspark16_specialist = classify_dspark16_specialist(lane.history, parameters_.model.resources());
        lane.dspark16_routed     = true;
    }
    const bool use_alt = (dspark16_alt_drafter_ != nullptr && lane.dspark16_specialist == 1);
    (use_alt ? *dspark16_alt_drafter_ : *dspark16_drafter_).materialize(call);
    lane.dspark16_frontier = lane.state_tokens;
}

void ProgramImpl::dspark16_context(std::int32_t column, std::int32_t n,
                                   std::int32_t first, std::int32_t slot) {
    if (n <= 0) { return; }
    const cudaStream_t s = device_.stream;
    // A restore into the lane's ring or a copy-out of it lands first.
    dspark16_wait_copies(lanes_.at(static_cast<std::size_t>(slot)));
    std::int32_t* positions = dspark16_host(dspark16_io_.context_positions);
    for (std::int32_t i = 0; i < n; ++i) { positions[i] = first + i; }
    *dspark16_host(dspark16_io_.context_count) = n;
    *dspark16_host(dspark16_io_.context_slot)  = slot;
    upload_pinned(dspark16_device(dspark16_io_.context_positions), positions,
                  4ULL * (dspark16_io_.context_slot + 1 - dspark16_io_.context_positions), s);
    const execution::DSpark16ContextCall call{
        .features  = dspark16_feature_columns(column, n).view({dspark16_feature_rows(), n, 1}),
        .hc4       = dspark16_hc4_columns(column, n).view({dspark16_hc4_rows(), n, 1}),
        .positions = Tensor(dspark16_device(dspark16_io_.context_positions), DType::I32, {n, 1}),
        .counts    = Tensor(dspark16_device(dspark16_io_.context_count), DType::I32, {1}),
        .slots     = Tensor(dspark16_device(dspark16_io_.context_slot), DType::I32, {1}),
        .min_count = static_cast<std::uint32_t>(n),
        .max_count = static_cast<std::uint32_t>(n)};
    Lane& lane = lanes_.at(static_cast<std::size_t>(slot));
    if (dspark16_alt_drafter_ != nullptr && !lane.dspark16_routed) {
        lane.dspark16_specialist = classify_dspark16_specialist(lane.history, parameters_.model.resources());
        lane.dspark16_routed     = true;
    }
    const bool use_alt = (dspark16_alt_drafter_ != nullptr && lane.dspark16_specialist == 1);
    (use_alt ? *dspark16_alt_drafter_ : *dspark16_drafter_).materialize(call);
}

void ProgramImpl::dspark16_walk_hc4(std::size_t first, std::size_t end, const Tensor& residual) {
    // The walk counterpart of the forward's hc4 capture: at the last layer, the final mixer's
    // hyper-connection stream norms of the completed residual over the call region's window span,
    // into the contiguous hc4 plane of the same (column, n) the span's tap5 capture used.
    const std::int32_t T    = walk_.offsets.back() + walk_.widths.back();
    const std::int32_t from = T - std::min(T, dim(plan_.dspark16_config->window));
    const std::int32_t lo   = walk_.offsets[first], hi = walk_.offsets[end - 1] + walk_.widths[end - 1];
    const std::int32_t a    = std::max(lo, from);
    if (a >= hi) { return; }
    const std::int32_t n = hi - a;
    const cudaStream_t s = device_.stream;
    auto scope           = work_->scope();
    Tensor hn            = work_->alloc(DType::BF16, {residual.ne[0], n});
    ops::hyper_connection_norm(residual.slice(1, a - lo, n), parameters_.final_mixer.norm,
                               dim(c_.hc.streams), c_.rms_norm_eps, hn, s);
    const Tensor dst = dspark16_hc4_columns(plan_.dspark16_round_columns + (a - from), n);
    CUDA_CHECK(cudaMemcpyAsync(dst.data, hn.data, dst.bytes(), cudaMemcpyDeviceToDevice, s));
}

void ProgramImpl::dspark16_walk_context(Lane& lane, std::uint32_t index) {
    const std::int32_t T = walk_.offsets.back() + walk_.widths.back();
    const std::int32_t n = std::min(T, dim(plan_.dspark16_config->window));
    dspark16_wait_copies(lane);
    for (const LayerWalk::Tap& tap : walk_.taps) {
        if (tap.staged == 0) { continue; }
        if (const auto events = prefix_->staged_events(tap.staged); !events.empty()) {
            CUDA_CHECK(cudaStreamWaitEvent(device_.stream, events.back(), 0));
        }
    }
    dspark16_context(plan_.dspark16_round_columns, n, walk_.begins.front() + T - n,
                     static_cast<std::int32_t>(index));
    lane.dspark16_frontier = lane.state_tokens;
}

void ProgramImpl::dspark16_wait_copies(const Lane& lane) {
    for (const std::span<const cudaEvent_t> events : prefix_waits(lane)) {
        if (!events.empty()) { CUDA_CHECK(cudaStreamWaitEvent(device_.stream, events.back(), 0)); }
    }
}

} // namespace infernix::models::qwen4_exp::detail
