// The ALDRISE Q4-DSpark-16 drafter in Qwen4Exp's Program: the block-diffusion drafter's context
// ring, tap5/hc4 conditioning features and io. The spec round and the context materialization ride
// with the drafter's execution; this file owns the device allocation and the drafter's creation.

#include "models/qwen4_exp/program/program_impl.h"

#include "models/qwen3_5/frontend/tokenizer.h"
#include "infernix/ops/hyper_connection.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string_view>
#include <vector>

namespace infernix::models::qwen4_exp::detail {

// The V8.0 tokenizer-derived specialist table (see make_dspark_router below).
struct DsparkSpecialistRouter {
    std::vector<std::uint8_t> flags;
    std::vector<std::uint8_t> domains;
    std::int32_t im_start = -1, im_end = -1, system_role = -1, user_role = -1;
    std::int32_t think_open = -1, think_close = -1;
    bool table = false;
};

void ProgramImpl::allocate_dspark(std::int32_t lanes, std::uint64_t& allocated) {
    dspark_io_ = plan_.dspark_io;
    allocate(dspark_features_, plan_.dspark_features, allocated);
    // A zero ring: every slot a proposal may read before its context lands holds finite values.
    allocate(dspark_ring_backing_, plan_.dspark_ring, allocated);
    dspark_ring_backing_.fill(0);
    dspark_ring_ = std::make_unique<CyclicKVCache>(DeviceSpan{dspark_ring_backing_.p, dspark_ring_backing_.bytes},
                                                     plan_.dspark_ring_layout);
    allocate(dspark_device_, 4ULL * dspark_io_.words, allocated);
    dspark_device_.fill(0);
    dspark_host_ = PinnedHostBuffer(4ULL * dspark_io_.words);
    for (auto& drafts : dspark_drafts_) { drafts.assign(static_cast<std::size_t>(dspark_k_), 0); }
    dspark_propose_graphs_.resize(2ULL * static_cast<std::size_t>(lanes));
    dspark_context_graphs_.resize(static_cast<std::size_t>(lanes) * max_width_);
    for (auto& graphs : dspark_specialist_propose_graphs_) {
        graphs.resize(2ULL * static_cast<std::size_t>(lanes));
    }
    dspark_router_ = std::make_shared<const DsparkSpecialistRouter>(
        make_dspark_router(parameters_.model.resources()));
}

namespace {

bool router_contains(std::string_view text, std::string_view pattern) {
    return text.find(pattern) != std::string_view::npos;
}

bool router_starts_trimmed(std::string_view text, std::string_view keyword) {
    std::size_t i = 0;
    while (i < text.size() && (text[i] == ' ' || text[i] == '\t' || text[i] == '\n' || text[i] == '\r')) {
        ++i;
    }
    if (text.size() - i < keyword.size() || text.substr(i, keyword.size()) != keyword) { return false; }
    if (i + keyword.size() == text.size()) { return true; }
    const char next = text[i + keyword.size()];
    const char last = keyword.back();
    const bool keyword_word = (last >= 'a' && last <= 'z') || (last >= 'A' && last <= 'Z') || last == '_';
    if (!keyword_word) { return true; }
    const bool next_word = (next >= 'a' && next <= 'z') || (next >= 'A' && next <= 'Z') ||
                           (next >= '0' && next <= '9') || next == '_';
    return !next_word;
}
} // namespace

DsparkSpecialistRouter make_dspark_router(const qwen3_5::FrontendResources& resources) {
    // The V8.0 tokenizer-derived domain table (src/v8_regime_tracker.h in the reference): the token
    // text converted once into regime flags and specialist domain masks. Built from the live
    // tokenizer's decoded token bytes rather than the reference's tiktoken.model ids, so the table
    // follows this artifact's tokenizer; the ids the prompt parser needs are found by content.
    DsparkSpecialistRouter out;
    const auto* tokenizer = resources.tokenizer.get();
    if (tokenizer == nullptr) { return out; }
    const std::size_t vocab = tokenizer->vocab_size();
    out.flags.assign(vocab, 0);
    out.domains.assign(vocab, 0);
    static constexpr const char* kRawCodeStarts[] = {
        "#include", "#pragma", "#define", "#ifndef", "#ifdef", "#endif",
        "template", "constexpr", "consteval", "namespace", "struct", "class",
        "inline", "static", "virtual", "explicit", "noexcept", "typedef", "using",
        "public:", "private:", "protected:", "std::", "uint64_t", "uint32_t",
        "int64_t", "int32_t", "size_t", "auto", "void", "bool", "return",
        "__global__", "__device__", "__host__", "__forceinline__",
        "def", "async", "import", "from", "elif", "except", "finally",
        "self.", "@dataclass", "@staticmethod", "@classmethod", "if __name__",
        "package", "func", "type", "chan", "defer", "go", "fallthrough",
        "fn", "pub", "impl", "trait", "mod", "crate", "let", "mut", "match",
        "function", "export", "interface", "const", "//", "/*", "*/",
    };
    std::size_t decoded = 0;
    for (std::size_t id = 0; id < vocab; ++id) {
        const std::string_view text = tokenizer->decoded_token(static_cast<int>(id)).bytes;
        if (text.empty()) { continue; }
        ++decoded;
        std::uint8_t flags = 0;
        if (router_contains(text, "```")) {
            flags |= 0x80U;
        } else if (text.find('`') != std::string_view::npos) {
            flags |= 0x40U;
        }
        if (text.find('\n') != std::string_view::npos) {
            flags |= 0x20U;
            if (router_contains(text, "\n\n") || router_contains(text, "\r\n\r\n")) { flags |= 0x08U; }
        }
        if (router_contains(text, "    ") || router_contains(text, "\n  ") ||
            text.find('\t') != std::string_view::npos) {
            flags |= 0x04U;
        }
        if (router_contains(text, "::") || router_contains(text, "->") || router_contains(text, "==") ||
            router_contains(text, "!=") || router_contains(text, "<=") || router_contains(text, ">=") ||
            router_contains(text, ":=") || router_contains(text, "=>") || router_contains(text, "();") ||
            text.find('{') != std::string_view::npos || text.find('}') != std::string_view::npos ||
            text.find(';') != std::string_view::npos) {
            flags |= 0x01U;
        }
        for (const char* keyword : kRawCodeStarts) {
            if (router_starts_trimmed(text, keyword)) {
                flags |= 0x10U;
                break;
            }
        }
        if ((flags & 0x04U) && (flags & 0x01U)) { flags |= 0x10U; }
        bool has_alpha = false, prose_chars = true;
        for (std::size_t i = 0; i < text.size(); ++i) {
            const unsigned char c = static_cast<unsigned char>(text[i]);
            if (i == 0 && c == ' ') { continue; }
            if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')) {
                has_alpha = true;
            } else if (c == '\'' || c == '-' || c == ',' || c == '.') {
                // Prose punctuation.
            } else {
                prose_chars = false;
                break;
            }
        }
        if (has_alpha && prose_chars && !(flags & 0xD5U)) { flags |= 0x02U; }
        out.flags[id] = flags;

        std::uint8_t domain = 0;
        if (router_contains(text, "C++") || router_contains(text, "c++") || router_contains(text, "std::") ||
            router_contains(text, "#include") || router_contains(text, "constexpr") ||
            router_contains(text, "template") || router_contains(text, "nullptr") ||
            router_contains(text, "uint64_t") || router_contains(text, "uint32_t") ||
            router_contains(text, "size_t") || router_contains(text, "noexcept") ||
            router_contains(text, "__global__") || router_contains(text, "CUDA") ||
            router_contains(text, ".cpp") || router_contains(text, ".hpp") || router_contains(text, "atomic") ||
            router_contains(text, "mutex") || router_contains(text, "unique_ptr") ||
            router_contains(text, "vector<") || router_contains(text, "Rust") ||
            router_starts_trimmed(text, "impl") || router_starts_trimmed(text, "fn")) {
            domain |= 0x01U | 0x10U;
        }
        if (router_contains(text, "golang") || router_contains(text, "Golang") ||
            router_contains(text, "goroutine") || router_contains(text, ".go") ||
            router_starts_trimmed(text, "Go") || router_starts_trimmed(text, "func") ||
            router_starts_trimmed(text, "package") || router_starts_trimmed(text, "chan") ||
            router_starts_trimmed(text, "defer")) {
            domain |= 0x20U | 0x10U;
        }
        if (router_contains(text, "Python") || router_contains(text, "python") ||
            router_contains(text, "pytest") || router_contains(text, "asyncio") ||
            router_contains(text, "numpy") || router_contains(text, "torch") ||
            router_contains(text, "__init__") || router_contains(text, "self.") ||
            router_contains(text, "dataclass") || router_contains(text, ".py") ||
            router_starts_trimmed(text, "def") || router_starts_trimmed(text, "elif") ||
            router_starts_trimmed(text, "import")) {
            domain |= 0x02U | 0x10U;
        }
        if (router_contains(text, "JavaScript") || router_contains(text, "TypeScript") ||
            router_contains(text, "Three.js") || router_contains(text, "three.js") ||
            router_contains(text, "WebGL") || router_contains(text, "React") ||
            router_contains(text, "<html") || router_contains(text, "<div") ||
            router_contains(text, "<script") || router_contains(text, "document.") ||
            router_contains(text, "requestAnimationFrame") || router_contains(text, "JSON") ||
            router_contains(text, "json_schema") || router_contains(text, "tool_call")) {
            domain |= 0x04U | 0x10U;
        }
        if (router_contains(text, "essay") || router_contains(text, "poem") ||
            router_contains(text, "story") || router_contains(text, "philosoph") ||
            router_contains(text, "histor") || router_contains(text, "literature")) {
            domain |= 0x08U;
        }
        out.domains[id] = domain;
        if (text == "system") { out.system_role = static_cast<std::int32_t>(id); }
        if (text == "user") { out.user_role = static_cast<std::int32_t>(id); }
    }
    const auto added_id = [&](std::string_view content) -> std::int32_t {
        const auto* added = tokenizer->find_added_token(content);
        return added != nullptr ? added->id : -1;
    };
    out.im_start    = added_id("<|im_start|>");
    out.im_end      = added_id("<|im_end|>");
    out.think_open  = added_id("<think>");
    out.think_close = added_id("</think>");
    out.table       = decoded >= 1000;
    return out;
}

namespace {

// 0=cpp/systems, 1=py, 2=web, 3=prose, 4=go (the reference v8_regime_tracker's classify_specialist).
std::uint8_t classify_dspark_domain(const DsparkSpecialistRouter& router,
                                      const std::vector<std::int32_t>& history, bool has_go) {
    if (!router.table || history.empty()) { return 0; }
    constexpr std::int32_t window = 1536;
    const std::int32_t n = static_cast<std::int32_t>(history.size());
    std::int32_t first = 0, user_begin = 0, user_end = 0;
    if (router.im_start >= 0 && router.im_end >= 0 && router.system_role >= 0 && router.user_role >= 0) {
        // Qwen4 may prepend separate effort and tool/system turns: keep those instructions out of
        // the classifier evidence (never out of the model input or the cache key).
        for (std::int32_t i = 0; i + 1 < n; ++i) {
            if (history[static_cast<std::size_t>(i)] != router.im_start) { continue; }
            const std::int32_t role = history[static_cast<std::size_t>(i + 1)];
            if (role != router.system_role && role != router.user_role) { continue; }
            const std::int32_t begin = i + 2;
            for (i = begin; i < n && history[static_cast<std::size_t>(i)] != router.im_end; ++i) {}
            if (role == router.system_role) {
                if (user_end == 0 && i < n) { first = i + 1; }
            } else {
                user_begin = std::max(begin, i - window);
                user_end   = i;
            }
        }
    }
    const std::int32_t tail = std::max(first, n - window);
    std::int32_t scores[5] = {0, 0, 0, 0, 0};
    std::int32_t code_ops  = 0;
    const auto add = [&](std::int32_t token) {
        if (token < 0 || static_cast<std::size_t>(token) >= router.domains.size()) { return; }
        const std::uint8_t domain = router.domains[static_cast<std::size_t>(token)];
        const std::int32_t weight = (domain & 0x10U) ? 3 : 1;
        if (domain & 0x01U) { scores[0] += weight; }
        if (domain & 0x02U) { scores[1] += weight; }
        if (domain & 0x04U) { scores[2] += weight; }
        if (domain & 0x08U) { scores[3] += 1; }
        if (domain & 0x20U) {
            if (has_go) { scores[4] += weight; } else { scores[0] += weight; }
        }
        if (router.flags[static_cast<std::size_t>(token)] & (0x10U | 0x01U)) { ++code_ops; }
    };
    for (std::int32_t i = tail; i < n; ++i) {
        if (i < user_begin || i >= user_end) { add(history[static_cast<std::size_t>(i)]); }
    }
    // Score the last user turn twice, even when a long tool reply pushed it out of the tail.
    for (int copy = 0; copy < 2; ++copy) {
        for (std::int32_t i = user_begin; i < user_end; ++i) { add(history[static_cast<std::size_t>(i)]); }
    }
    std::int32_t best_code = -1, best_code_score = 0;
    for (const int domain : {0, 1, 2, 4}) {
        if (scores[domain] > best_code_score) {
            best_code_score = scores[domain];
            best_code       = domain;
        }
    }
    if (best_code >= 0 && best_code_score >= 3 && best_code_score >= scores[3]) {
        return static_cast<std::uint8_t>(best_code);
    }
    if (best_code < 0 && code_ops >= 12) { return 0; }
    if (scores[3] >= 2 && best_code_score < 3 && code_ops < 8) { return 3; }
    return 0;
}

// The reference's domain -> resident specialist slot: cpp/systems -> deep (primary), py and web ->
// webpy, prose/think -> think, go -> go. The optional specialists fall back to the primary.
std::uint8_t dspark_slot_for_domain(std::uint8_t domain) {
    switch (domain) {
    case 0: return 0;
    case 1:
    case 2: return 3;
    case 3: return 1;
    case 4: return 2;
    default: return 0;
    }
}
} // namespace

std::uint8_t ProgramImpl::dspark_resolve_slot(std::uint8_t domain) const {
    const std::uint8_t slot = dspark_slot_for_domain(domain);
    return slot == 0 || dspark_slot_loaded(slot) ? slot : 0;
}

std::uint8_t ProgramImpl::dspark_classify_prompt(const std::vector<std::int32_t>& history) const {
    if (!dspark_router_ || !dspark_router_->table) { return 0; }
    const std::uint8_t domain =
        classify_dspark_domain(*dspark_router_, history, dspark_slot_loaded(2));
    return dspark_resolve_slot(domain);
}

std::uint8_t ProgramImpl::dspark_step_slot(const Lane& lane) const {
    // V8.0 per-step <think>/prose <-> code specialist swap: inside thinking or outside code use the
    // prose/think specialist; while a code fence or raw code is active restore the request's own
    // code specialist. The context ring stays valid across the swap because every specialist is the
    // same stored context projections (the loader binds them like the primary).
    if (!dspark_slot_loaded(1) || !dspark_router_ || !dspark_router_->table) {
        return lane.dspark_prompt_specialist;
    }
    const auto& history = lane.history;
    const auto& router  = *dspark_router_;
    const std::int32_t n = static_cast<std::int32_t>(history.size());
    bool in_think = false, found_boundary = false;
    for (std::int32_t i = n - 1; i >= 0 && i >= n - 4096; --i) {
        const std::int32_t token = history[static_cast<std::size_t>(i)];
        if (router.think_close >= 0 && token == router.think_close) {
            found_boundary = true;
            break;
        }
        if (router.think_open >= 0 && token == router.think_open) {
            in_think      = true;
            found_boundary = true;
            break;
        }
    }
    if (!found_boundary && router.think_open >= 0) {
        // No explicit marker in the window: the tokenizer may encode "<think>" as several tokens, so
        // this lane keeps the request's specialist rather than guessing.
        return lane.dspark_prompt_specialist;
    }
    if (in_think) { return dspark_resolve_slot(3); }
    bool fence = false;
    std::int32_t strong = 0;
    for (std::int32_t i = n - 1; i >= 0 && i >= n - 2048; --i) {
        const std::int32_t token = history[static_cast<std::size_t>(i)];
        if (router.im_start >= 0 && token == router.im_start) { break; }
        const std::uint8_t flags =
            static_cast<std::size_t>(token) < router.flags.size() ? router.flags[static_cast<std::size_t>(token)] : 0;
        if (flags & 0x80U) { fence = !fence; }
        if (flags & 0x10U) { ++strong; }
        if (strong >= 2) { break; }
    }
    return (fence || strong >= 2) ? lane.dspark_prompt_specialist : dspark_resolve_slot(3);
}

void ProgramImpl::create_dspark_drafter() {
    const auto ring_views = [&] {
        std::vector<CyclicKVCacheLayerView> ring;
        for (std::uint32_t l = 0; l < dspark_ring_->layer_count(); ++l) {
            ring.push_back(dspark_ring_->layer_view(l));
        }
        return ring;
    };
    // The DSpark drafter scores with its own sub-vocabulary lm_head; it reads no target head.
    dspark_drafter_ = std::make_unique<execution::DSpark>(
        parameters_, *parameters_.dspark, *parameters_.model.config().dspark, device_, *work_, ring_views(),
        options_.max_context);
    for (std::size_t i = 0; i < dspark_specialist_drafters_.size(); ++i) {
        if (!parameters_.dspark_specialists[i] || !parameters_.model.config().dspark_specialists[i]) {
            continue;
        }
        dspark_specialist_drafters_[i] = std::make_unique<execution::DSpark>(
            parameters_, *parameters_.dspark_specialists[i], *parameters_.model.config().dspark_specialists[i],
            device_, *work_, ring_views(), options_.max_context);
    }
}

std::pair<std::size_t, std::size_t> ProgramImpl::dspark_verify_planes(std::int32_t batch, std::int32_t K, bool tree_round) {
    const cudaStream_t s = device_.stream;
    constexpr std::int32_t C = ops::aldrise::kDSparkCandidates;
    if (batch <= 0 || K < 0 || K >= max_width_) {
        throw std::invalid_argument("Qwen4Exp DSpark: invalid verification candidate geometry");
    }
    bool copies   = false;
    bool stitched = false;
    for (std::int32_t b = 0; b < batch; ++b) {
        copies   = copies || (from_ngram_[b] && !drafts_[b].empty());
        stitched = stitched || (!from_ngram_[b] && stitched_ngram_[b] && !drafts_[b].empty());
    }
    // Candidates and q are stored candidate-fastest [C, K, batch]: when there are no n-gram copy
    // or stitched rows, no tree round, and either batch == 1 or K == dspark_k_, the proposal
    // buffers already match.
    if (!tree_round && !copies && !stitched && (batch == 1 || K == dspark_k_)) {
        return {dspark_io_.candidates, dspark_io_.q};
    }
    if (!tree_round && !copies && !stitched) {
        const std::size_t source_pitch = 4ULL * C * static_cast<std::size_t>(dspark_k_);
        const std::size_t target_pitch = 4ULL * C * static_cast<std::size_t>(K);
        for (const auto [from, to] : {std::pair{dspark_io_.candidates, dspark_io_.verify_candidates},
                                      std::pair{dspark_io_.q, dspark_io_.verify_q}}) {
            CUDA_CHECK(cudaMemcpy2DAsync(dspark_device(to), target_pitch, dspark_device(from), source_pitch,
                                         target_pitch, static_cast<std::size_t>(batch), cudaMemcpyDeviceToDevice, s));
        }
        return {dspark_io_.verify_candidates, dspark_io_.verify_q};
    }
    std::int32_t* host_candidates = dspark_host(dspark_io_.verify_candidates);
    auto* host_q                  = reinterpret_cast<float*>(dspark_host(dspark_io_.verify_q));
    for (std::int32_t b = 0; b < batch; ++b) {
        const auto n = static_cast<std::int32_t>(drafts_[b].size());
        if (n == 0) { continue; }
        const std::size_t row = static_cast<std::size_t>(b) * K * C;
        const std::int32_t neural_n =
            from_ngram_[b] ? 0 : (stitched_ngram_[b] ? neural_draft_count_[b] : n);
        if (neural_n > 0) {
            const std::size_t from = static_cast<std::size_t>(b) * dspark_k_ * C;
            CUDA_CHECK(cudaMemcpyAsync(dspark_device(dspark_io_.verify_candidates + row),
                                       dspark_device(dspark_io_.candidates + from), 4ULL * C * neural_n,
                                       cudaMemcpyDeviceToDevice, s));
            CUDA_CHECK(cudaMemcpyAsync(dspark_device(dspark_io_.verify_q + row),
                                       dspark_device(dspark_io_.q + from), 4ULL * C * neural_n,
                                       cudaMemcpyDeviceToDevice, s));
            if (tree_round && row_is_tree_[b] && n < K) {
                const std::int32_t sides = std::min(tree_side_count_[b], K - n);
                for (std::int32_t s_i = 0; s_i < sides; ++s_i) {
                    const std::int32_t parent =
                        std::clamp<std::int32_t>(tree_side_parents_[b][static_cast<std::size_t>(s_i)], 0,
                                                 std::max<std::int32_t>(0, neural_n - 1));
                    CUDA_CHECK(cudaMemcpyAsync(
                        dspark_device(dspark_io_.verify_candidates + row + static_cast<std::size_t>(n + s_i) * C),
                        dspark_device(dspark_io_.candidates + from + static_cast<std::size_t>(parent) * C),
                        4ULL * C, cudaMemcpyDeviceToDevice, s));
                    CUDA_CHECK(cudaMemcpyAsync(
                        dspark_device(dspark_io_.verify_q + row + static_cast<std::size_t>(n + s_i) * C),
                        dspark_device(dspark_io_.q + from + static_cast<std::size_t>(parent) * C),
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
            upload_pinned(dspark_device(dspark_io_.verify_candidates + offset), host_candidates + offset, bytes, s);
            upload_pinned(dspark_device(dspark_io_.verify_q + offset), host_q + offset, bytes, s);
        }
    }
    return {dspark_io_.verify_candidates, dspark_io_.verify_q};
}

execution::DSparkProposalCall ProgramImpl::dspark_proposal_call(std::int32_t batch, std::int32_t active_k) {
    const std::int32_t K = (active_k > 0 && active_k <= dspark_k_) ? active_k : dspark_k_;
    const std::int32_t W = K + 1;
    constexpr std::int32_t C = ops::aldrise::kDSparkCandidates;
    return {.anchors         = Tensor(dspark_device(dspark_io_.anchors), DType::I32, {batch}),
            .frontiers       = Tensor(dspark_device(dspark_io_.frontiers), DType::I32, {batch}),
            .valid_columns   = Tensor(dspark_device(dspark_io_.valid), DType::I32, {batch}),
            .slots           = Tensor(dspark_device(dspark_io_.slots), DType::I32, {batch}),
            .history         = Tensor(dspark_device(dspark_io_.history), DType::I32, {5, batch}),
            .full_history    = Tensor(dspark_device(dspark_io_.full_history), DType::I32, {4096}),
            .full_history_position = Tensor(dspark_device(dspark_io_.full_history_position), DType::I32, {1}),
            .poe_tree_tokens = Tensor(dspark_device(dspark_io_.poe_tree_tokens), DType::I32, {8}),
            .poe_tree_parents = Tensor(dspark_device(dspark_io_.poe_tree_parents), DType::I32, {8}),
            .poe_tree_count = Tensor(dspark_device(dspark_io_.poe_tree_count), DType::I32, {1}),
            .configs         = static_cast<const ops::SamplingConfig*>(configs_.p),
            .batch           = batch,
            .width           = W,
            .ids             = Tensor(dspark_device(dspark_io_.ids), DType::I32, {W, batch}),
            .positions       = Tensor(dspark_device(dspark_io_.positions), DType::I32, {W, batch}),
            .drafts          = Tensor(dspark_device(dspark_io_.drafts), DType::I32, {K, batch}),
            .candidates      = Tensor(dspark_device(dspark_io_.candidates), DType::I32, {C, K, batch}),
            .proposal_q      = Tensor(dspark_device(dspark_io_.q), DType::FP32, {C, K, batch}),
            .confidence      = Tensor(dspark_device(dspark_io_.confidence), DType::FP32, {K, batch})};
}

void ProgramImpl::dspark_propose(std::span<const std::uint32_t> lanes, const std::function<void()>& while_drafting) {
    const cudaStream_t s = device_.stream;
    const auto batch     = static_cast<std::int32_t>(lanes.size());
    // Route each lane once per request (the V8.0 prompt classifier), then the single-stream step
    // router chooses the active specialist from the committed tokens (think/prose vs code). A packed
    // batch shares one specialist: the prompt specialist most lanes chose.
    for (const std::uint32_t lane_id : lanes) {
        Lane& lane = lanes_[lane_id];
        if (!lane.dspark_routed) {
            lane.dspark_prompt_specialist = dspark_classify_prompt(lane.history);
            lane.dspark_specialist        = lane.dspark_prompt_specialist;
            lane.dspark_routed            = true;
            static const bool log_pool = [] {
                const char* raw = std::getenv("INFERNIX_DSPARK_POOL_LOG");
                return raw != nullptr && *raw != '\0' && *raw != '0';
            }();
            if (log_pool) {
                std::fprintf(stderr, "[dspark] lane=%u prompt specialist slot=%u\n", lane_id,
                             static_cast<unsigned>(lane.dspark_prompt_specialist));
            }
        }
    }
    std::uint8_t shared_slot = 0;
    if (batch == 1) {
        shared_slot            = dspark_step_slot(lanes_[lanes[0]]);
        lanes_[lanes[0]].dspark_specialist = shared_slot;
    } else {
        std::array<int, 4> counts{};
        for (const std::uint32_t lane_id : lanes) {
            ++counts[lanes_[lane_id].dspark_prompt_specialist];
        }
        shared_slot = static_cast<std::uint8_t>(
            std::max_element(counts.begin(), counts.end()) - counts.begin());
        if (!dspark_slot_loaded(shared_slot)) { shared_slot = 0; }
        for (const std::uint32_t lane_id : lanes) { lanes_[lane_id].dspark_specialist = shared_slot; }
    }
    static const bool log_pool = [] {
        const char* raw = std::getenv("INFERNIX_DSPARK_POOL_LOG");
        return raw != nullptr && *raw != '\0' && *raw != '0';
    }();
    if (log_pool) {
        std::fprintf(stderr, "[dspark] batch=%d active specialist slot=%u\n", batch,
                     static_cast<unsigned>(shared_slot));
    }
    // Adaptive proposal depth on GB10 (ALDRISE V8.0 Table 4): use K=10 on normal Code/Prose rounds
    // (EMA accepted < 4.2) to save trunk/head work, and switch to the artifact's full block (15 or
    // 23 masks) when acceptance climbs (e.g. Math, AL ~ 7-8).
    static const bool short_k_enabled = [] {
        const char* raw = std::getenv("INFERNIX_DSPARK_SHORT_K");
        return raw == nullptr || *raw == '\0' || *raw != '0';
    }();
    const bool use_short_k =
        short_k_enabled && batch == 1 && dspark_k_ > 10 && lanes_[lanes[0]].dspark_accept_ema < 4.2;
    const std::int32_t K = use_short_k ? 10 : dspark_k_, W = K + 1;
    // Each row's block starts at its unprocessed anchor; the ring holds every earlier position.
    auto* configs = static_cast<ops::SamplingConfig*>(host_configs_.data());
    for (std::int32_t b = 0; b < batch; ++b) {
        const Lane& lane                       = lanes_[lanes[b]];
        dspark_host(dspark_io_.anchors)[b]   = lane.history.back();
        // The Engram history {t5,t4,t3,t2,anchor} = the lane's last 5 committed tokens (one row per
        // batch row). The drafter's select rolls it forward after each column, so column j is
        // conditioned on the drafts [0,j) exactly as the reference's d_hist_cur. r=0 -> t5 (oldest)
        // ... r=4 -> anchor (newest = history.back()); zero-pad when history < 5.
        const std::size_t hs = lane.history.size();
        std::int32_t* hist = dspark_host(dspark_io_.history) + static_cast<std::size_t>(b) * 5;
        for (std::int32_t r = 0; r < 5; ++r) {
            const std::int64_t index = static_cast<std::int64_t>(hs) - 5 + r;
            hist[r] = index >= 0 ? lane.history[static_cast<std::size_t>(index)] : 0;
        }
        dspark_host(dspark_io_.frontiers)[b] = static_cast<std::int32_t>(lane.state_tokens);
        dspark_host(dspark_io_.valid)[b]     = W;
        dspark_host(dspark_io_.slots)[b]     = static_cast<std::int32_t>(lanes[b]);
        configs[b]                              = lane.sampling;
        configs[b].mask                         = {};
        configs[b].nonfinite                    = nullptr; // a draft's selection never fails the request
    }
    upload_pinned(dspark_device_.p, dspark_host_.data(), 4ULL * dspark_io_.ids, s);
    if (batch == 1) {
        // The PoE rank_tree's recall scans up to 4096 committed tokens; its inputs are the lane's
        // history tail (oldest..newest) and the newest token's index.
        const auto& history = lanes_[lanes[0]].history;
        const std::size_t n = std::min<std::size_t>(history.size(), 4096);
        std::int32_t* full = dspark_host(dspark_io_.full_history);
        std::copy(history.end() - static_cast<std::ptrdiff_t>(n), history.end(), full);
        *dspark_host(dspark_io_.full_history_position) = static_cast<std::int32_t>(n - 1);
        upload_pinned(dspark_device(dspark_io_.full_history), full, 4ULL * 4096, s);
        upload_pinned(dspark_device(dspark_io_.full_history_position),
                      dspark_host(dspark_io_.full_history_position), 4ULL, s);
    }
    upload_pinned(configs_.p, configs, sizeof(ops::SamplingConfig) * batch, s);
    const execution::DSparkProposalCall call = dspark_proposal_call(batch, K);
    const std::size_t graph_idx =
        (use_short_k ? static_cast<std::size_t>(options_.max_concurrency) : std::size_t{0}) +
        static_cast<std::size_t>(batch - 1);
    auto& graph   = dspark_propose_graphs_at(shared_slot)[graph_idx];
    auto& drafter = dspark_drafter_at(shared_slot);
    if (batch == 1) {
        // The PoE chain kernel writes the side count; zero it first so the v28 path and the
        // Outputs-beam fallback leave an explicit empty tree.
        CUDA_CHECK(cudaMemsetAsync(dspark_device(dspark_io_.poe_tree_count), 0, sizeof(std::int32_t), s));
    }
    replay(graph, [&] { drafter.propose(call); });
    // The drafts and their probabilities (adjacent regions) in one copy.
    CUDA_CHECK(cudaMemcpyAsync(dspark_host(dspark_io_.drafts), dspark_device(dspark_io_.drafts),
                               4ULL * (dspark_io_.confidence - dspark_io_.drafts + static_cast<std::size_t>(K) * batch),
                               cudaMemcpyDeviceToHost, s));
    // Each row's slot-0 candidates (remapped, candidate-fastest) on the host: the root-fork tree's
    // side tokens.
    if (batch == 1 && (options_.univer_trees || options_.dspark_trees)) {
        constexpr std::int32_t C    = ops::aldrise::kDSparkCandidates;
        const std::size_t law_bytes = 4ULL * C * static_cast<std::size_t>(K) * static_cast<std::size_t>(batch);
        CUDA_CHECK(cudaMemcpyAsync(dspark_host(dspark_io_.candidates), dspark_device(dspark_io_.candidates),
                                   law_bytes, cudaMemcpyDeviceToHost, s));
        CUDA_CHECK(cudaMemcpyAsync(dspark_host(dspark_io_.q), dspark_device(dspark_io_.q),
                                   law_bytes, cudaMemcpyDeviceToHost, s));
    }
    if (batch == 1) {
        CUDA_CHECK(cudaMemcpyAsync(dspark_host(dspark_io_.poe_tree_tokens),
                                   dspark_device(dspark_io_.poe_tree_tokens), 8ULL * sizeof(std::int32_t),
                                   cudaMemcpyDeviceToHost, s));
        CUDA_CHECK(cudaMemcpyAsync(dspark_host(dspark_io_.poe_tree_parents),
                                   dspark_device(dspark_io_.poe_tree_parents), 8ULL * sizeof(std::int32_t),
                                   cudaMemcpyDeviceToHost, s));
        CUDA_CHECK(cudaMemcpyAsync(dspark_host(dspark_io_.poe_tree_count),
                                   dspark_device(dspark_io_.poe_tree_count), sizeof(std::int32_t),
                                   cudaMemcpyDeviceToHost, s));
    }
    if (while_drafting) {
        device_.flush();
        while_drafting();
    }
    device_.synchronize();
    if (const char* dbg = std::getenv("INFERNIX_POE_W18_DEBUG"); dbg != nullptr && *dbg != '\0' && *dbg != '0') {
        ops::aldrise::poe_w18_debug_dump();
    }
    if (const char* tree = std::getenv("INFERNIX_POE_W18_TREE"); tree != nullptr && *tree != '\0' && *tree != '0') {
        w18_valid_.fill(false);
        std::int32_t tokens[32]{}, parents[32]{}, depths[32]{};
        float reach[32]{};
        float side[160]{};
        std::int32_t rank[32]{}, primary = 0;
        if (batch == 1 && ops::aldrise::poe_w17_tree_read(tokens, parents, depths, reach, side, rank, &primary)) {
            for (int j = 0; j < 20; ++j) {
                w18_tokens_[0][static_cast<std::size_t>(j)] = tokens[j];
                w18_parents_[0][static_cast<std::size_t>(j)] = parents[j];
                w18_depths_[0][static_cast<std::size_t>(j)] = depths[j];
                w18_reach_[0][static_cast<std::size_t>(j)] = reach[j];
                w18_rank_[0][static_cast<std::size_t>(j)] = rank[j];
            }
            for (int j = 0; j < 160; ++j) {
                w18_side_[0][static_cast<std::size_t>(j)] = side[j];
            }
            w18_primary_[0] = primary;
            w18_count_[0] = 20;
            w18_valid_[0] = true;
        }
    }
    const auto* confidence = reinterpret_cast<const float*>(dspark_host(dspark_io_.confidence));
    for (std::int32_t b = 0; b < batch; ++b) {
        dspark_confident_[b] = K;
        for (std::int32_t j = 0; j < K; ++j) {
            dspark_drafts_[b][static_cast<std::size_t>(j)] = dspark_host(dspark_io_.drafts)[b * K + j];
            dspark_confidence_[b][static_cast<std::size_t>(j)] = confidence[b * K + j];
            if (dspark_confident_[b] == K && static_cast<double>(confidence[b * K + j]) < options_.draft_min_p) {
                dspark_confident_[b] = j;
            }
        }
    }
}

execution::DSparkContextCall ProgramImpl::dspark_context_call(std::int32_t batch, std::int32_t W) {
    auto* io = static_cast<std::byte*>(io_device_.p);
    // The round's contiguous tap5 [taps*H, W, batch] and HC4 [4*H, W, batch] conditioning features,
    // positions [W, batch] and lanes, and each row's committed column count.
    return {.features  = dspark_feature_columns(0, W * batch).view({dspark_feature_rows(), W, batch}),
            .hc4       = dspark_hc4_columns(0, W * batch).view({dspark_hc4_rows(), W, batch}),
            .positions = Tensor(io + io_layout_.positions, DType::I32, {W, batch}),
            .counts    = Tensor(spec_device(spec_layout_.commit), DType::I32, {batch}),
            .slots     = Tensor(io + io_layout_.slots, DType::I32, {batch}),
            .min_count = 0,
            .max_count = static_cast<std::uint32_t>(W)};
}

void ProgramImpl::dspark_settle_frontiers(std::span<const SequenceHandle> rows, const std::int32_t* commit) {
    for (std::size_t b = 0; b < rows.size(); ++b) {
        Lane& lane = lanes_[ContractAccess::lane(rows[b])];
        if (commit[b] > 0) {
            lane.dspark_frontier   = lane.state_tokens;
            lane.dspark_accept_ema = 0.75 * lane.dspark_accept_ema + 0.25 * static_cast<double>(commit[b]);
        }
    }
}

void ProgramImpl::dspark_catch_up(std::span<const SequenceHandle> rows, std::int32_t W, const std::int32_t* commit) {
    const auto batch                          = static_cast<std::int32_t>(rows.size());
    const execution::DSparkContextCall call = dspark_context_call(batch, W);
    const std::size_t idx = static_cast<std::size_t>(batch - 1) * max_width_ + (W - 1);
    // Every specialist stores the same context projections (feature/hc4 projection, context norm and
    // context K/V), so one materialization serves the ring for any specialist the proposal selects.
    replay(dspark_context_graphs_[idx], [&] { dspark_drafter_->materialize(call); });
    dspark_settle_frontiers(rows, commit);
}

void ProgramImpl::dspark_call_context(std::int32_t batch, std::int32_t width) {
    if (batch != 1) { throw std::logic_error("Qwen4Exp DSpark: a prefill call or forced tokens of several rows"); }
    const auto* positions = reinterpret_cast<const std::int32_t*>(host_io() + io_layout_.positions);
    const auto* slots     = reinterpret_cast<const std::int32_t*>(host_io() + io_layout_.slots);
    const std::int32_t column = plan_.dspark_round_columns;
    const std::int32_t n      = std::min(width, dim(plan_.dspark_config->window));
    if (n <= 0) { return; }
    // A restore into the lane's ring or a copy-out of it lands first.
    dspark_wait_copies(lanes_.at(static_cast<std::size_t>(slots[0])));
    const cudaStream_t s            = device_.stream;
    std::int32_t* context_positions = dspark_host(dspark_io_.context_positions);
    for (std::int32_t i = 0; i < n; ++i) { context_positions[i] = positions[width - n + i]; }
    *dspark_host(dspark_io_.context_count) = n;
    *dspark_host(dspark_io_.context_slot)  = slots[0];
    upload_pinned(dspark_device(dspark_io_.context_positions), context_positions,
                  4ULL * (dspark_io_.context_slot + 1 - dspark_io_.context_positions), s);
    execution::DSparkContextCall call{
        .features  = dspark_feature_columns(column, n).view({dspark_feature_rows(), n, 1}),
        .hc4       = dspark_hc4_columns(column, n).view({dspark_hc4_rows(), n, 1}),
        .positions = Tensor(dspark_device(dspark_io_.context_positions), DType::I32, {n, 1}),
        .counts    = Tensor(dspark_device(dspark_io_.context_count), DType::I32, {1}),
        .slots     = Tensor(dspark_device(dspark_io_.context_slot), DType::I32, {1}),
        .min_count = static_cast<std::uint32_t>(n),
        .max_count = static_cast<std::uint32_t>(n)};
    Lane& lane = lanes_.at(static_cast<std::size_t>(slots[0]));
    dspark_drafter_->materialize(call);
    lane.dspark_frontier = lane.state_tokens;
}

void ProgramImpl::dspark_context(std::int32_t column, std::int32_t n,
                                   std::int32_t first, std::int32_t slot) {
    if (n <= 0) { return; }
    const cudaStream_t s = device_.stream;
    // A restore into the lane's ring or a copy-out of it lands first.
    dspark_wait_copies(lanes_.at(static_cast<std::size_t>(slot)));
    std::int32_t* positions = dspark_host(dspark_io_.context_positions);
    for (std::int32_t i = 0; i < n; ++i) { positions[i] = first + i; }
    *dspark_host(dspark_io_.context_count) = n;
    *dspark_host(dspark_io_.context_slot)  = slot;
    upload_pinned(dspark_device(dspark_io_.context_positions), positions,
                  4ULL * (dspark_io_.context_slot + 1 - dspark_io_.context_positions), s);
    const execution::DSparkContextCall call{
        .features  = dspark_feature_columns(column, n).view({dspark_feature_rows(), n, 1}),
        .hc4       = dspark_hc4_columns(column, n).view({dspark_hc4_rows(), n, 1}),
        .positions = Tensor(dspark_device(dspark_io_.context_positions), DType::I32, {n, 1}),
        .counts    = Tensor(dspark_device(dspark_io_.context_count), DType::I32, {1}),
        .slots     = Tensor(dspark_device(dspark_io_.context_slot), DType::I32, {1}),
        .min_count = static_cast<std::uint32_t>(n),
        .max_count = static_cast<std::uint32_t>(n)};
    dspark_drafter_->materialize(call);
}

void ProgramImpl::dspark_walk_hc4(std::size_t first, std::size_t end, const Tensor& residual) {
    // The walk counterpart of the forward's hc4 capture: at the last layer, the final mixer's
    // hyper-connection stream norms of the completed residual over the call region's window span,
    // into the contiguous hc4 plane of the same (column, n) the span's tap5 capture used.
    const std::int32_t T    = walk_.offsets.back() + walk_.widths.back();
    const std::int32_t from = T - std::min(T, dim(plan_.dspark_config->window));
    const std::int32_t lo   = walk_.offsets[first], hi = walk_.offsets[end - 1] + walk_.widths[end - 1];
    const std::int32_t a    = std::max(lo, from);
    if (a >= hi) { return; }
    const std::int32_t n = hi - a;
    const cudaStream_t s = device_.stream;
    auto scope           = work_->scope();
    Tensor hn            = work_->alloc(DType::BF16, {residual.ne[0], n});
    ops::hyper_connection_norm(residual.slice(1, a - lo, n), parameters_.final_mixer.norm,
                               dim(c_.hc.streams), c_.rms_norm_eps, hn, s);
    const Tensor dst = dspark_hc4_columns(plan_.dspark_round_columns + (a - from), n);
    CUDA_CHECK(cudaMemcpyAsync(dst.data, hn.data, dst.bytes(), cudaMemcpyDeviceToDevice, s));
}

void ProgramImpl::dspark_walk_context(Lane& lane, std::uint32_t index) {
    const std::int32_t T = walk_.offsets.back() + walk_.widths.back();
    const std::int32_t n = std::min(T, dim(plan_.dspark_config->window));
    dspark_wait_copies(lane);
    for (const LayerWalk::Tap& tap : walk_.taps) {
        if (tap.staged == 0) { continue; }
        if (const auto events = prefix_->staged_events(tap.staged); !events.empty()) {
            CUDA_CHECK(cudaStreamWaitEvent(device_.stream, events.back(), 0));
        }
    }
    dspark_context(plan_.dspark_round_columns, n, walk_.begins.front() + T - n,
                     static_cast<std::int32_t>(index));
    lane.dspark_frontier = lane.state_tokens;
}

void ProgramImpl::dspark_wait_copies(const Lane& lane) {
    for (const std::span<const cudaEvent_t> events : prefix_waits(lane)) {
        if (!events.empty()) { CUDA_CHECK(cudaStreamWaitEvent(device_.stream, events.back(), 0)); }
    }
}

} // namespace infernix::models::qwen4_exp::detail
