// Rows of several rows drafting together (decode_dspark_rows) whose sampling paths split, through the public Engine
// on a real artifact.
//
// A multi-row DFlash2 verify round splits its rows: rows sparse-eligible (temperature > 0, no ban or constraint)
// verify through the block-acceptance path, every other row's verify columns are gathered for plain sampling (only
// DFlash2 computes the split: the bundled DSpark drafter's rounds never sparse a row). The gather keeps the call's
// column order minus the verified rows', so a split round gathers a non-contiguous subset -- and launch_sample used
// to refuse more than 8 gathered rows ("Inkling 2: a gathered sample of more than 8 rows"), though only its gather
// buffer was sized for 8. The server's warmup hit it (four concurrent requests at the default max-concurrency, their
// reasoning-ban states splitting the rows mid-round); the same split arises from mixed sampling here,
// deterministically: one sampled request (sparse) beside three greedy ones (gathered) at a fixed 7 drafts gathers
// 3 x 8 = 24 rows out of order. The gathered rows must keep plain decoding's tokens and the sampled one its solo
// draw.
//
//   INFERNIX_INKLING2_ARTIFACT  an artifact converted with the inkling2_mini recipe
//   INFERNIX_INKLING2_DFLASH2   the DFlash2 drafter companion (--spec dflash2's --draft-model); unset: the
//                               artifact directory's drafter/ companion, else skip

#include "infernix/engine.h"
#include "models/inkling2/program/test_taps.h"

#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Tokens = std::vector<infernix::TokenId>;

void require(bool condition, const std::string& message) {
    if (!condition) { throw std::runtime_error(message); }
}

void require_same(const std::string& label, const Tokens& a, const Tokens& b) {
    std::size_t at = 0;
    while (at < a.size() && at < b.size() && a[at] == b[at]) { ++at; }
    require(!a.empty() && a == b,
            label + ": tokens differ at " + std::to_string(at) + " of " + std::to_string(a.size()) + "/" +
                std::to_string(b.size()));
    std::cout << label << ": " << a.size() << " tokens identical\n";
}

infernix::RequestOptions sampling(float temperature) {
    infernix::RequestOptions options;
    options.execution.requested_output_tokens = 48;
    options.execution.sampling.temperature    = temperature;
    options.execution.sampling.seed           = 0;
    return options;
}

infernix::PromptInput chat(const std::string& text) {
    infernix::PromptInput input;
    input.messages.push_back({.role = infernix::ChatRole::User, .parts = {{.text = text}}});
    return input;
}

} // namespace

int main() {
    const char* artifact = std::getenv("INFERNIX_INKLING2_ARTIFACT");
    if (artifact == nullptr || *artifact == '\0') {
        std::cout << "skip: set INFERNIX_INKLING2_ARTIFAC\n";
        return 77;
    }
    const std::filesystem::path path(artifact);
    // The DFlash2 companion: INFERNIX_INKLING2_DFLASH2, else the artifact directory's drafter/ one.
    std::filesystem::path companion;
    if (const char* named = std::getenv("INFERNIX_INKLING2_DFLASH2"); named != nullptr && *named != '\0') {
        companion = named;
    } else {
        const std::filesystem::path drafts = path.parent_path() / "drafter";
        std::vector<std::filesystem::path> found;
        if (std::filesystem::is_directory(drafts)) {
            for (const auto& entry : std::filesystem::directory_iterator(drafts)) {
                if (entry.is_regular_file() && entry.path().extension() == ".infernix") { found.push_back(entry.path()); }
            }
        }
        if (found.size() != 1) {
            std::cout << "skip: no single DFlash2 companion beside " << path << " (set INFERNIX_INKLING2_DFLASH2)\n";
            return 77;
        }
        companion = found.front();
    }

    infernix::EngineOptions options;
    options.artifact_path        = path;
    options.max_context          = 2048;
    options.kv_capacity          = infernix::KvCapacityPolicy::explicit_capacity(4 * 2048);
    options.max_concurrency      = 4;
    options.max_pending_requests = 16;
    options.context_cache.host_capacity_bytes = std::size_t{2} << 30U;
    options.use_cuda_graph       = true;
    // The split needs DFlash2 (only it computes the rows' sparse eligibility). A fixed 7 drafts: every multi-row
    // round deals each row 7, so the three greedy rows gather 3 x 8 = 24 rows. (The server's warmup drafted with
    // --draft-tokens auto; the gather is the drafter's width's only bearing.)
    options.speculative.backend           = infernix::SpeculativeBackend::DFlash2;
    options.speculative.draft_model       = companion;
    options.speculative.draft_tokens_auto = false;
    options.speculative.draft_tokens      = 7;
    options.diagnostic_observer.callback  = [](const infernix::Diagnostic& d) {
        if (d.level >= infernix::DiagnosticLevel::Warning) { std::cerr << "[engine] " << d.message << '\n'; }
    };

    infernix::Engine engine(options);
    // The references, one at a time: the greedy continuation and the sampled request's own draw.
    const Tokens greedy_solo  = engine.generate(engine.prepare(chat("hi")), sampling(0.0F)).generated_token_ids;
    const Tokens sampled_solo = engine.generate(engine.prepare(chat("hi")), sampling(1.0F)).generated_token_ids;
    std::cout << "solo references: greedy " << greedy_solo.size() << ", sampled " << sampled_solo.size() << " tokens\n";
    require(greedy_solo.size() >= 8 && sampled_solo.size() >= 8, "a solo reply is too short to exercise drafted rounds");

    // The split round: request 0 samples (temperature 1, its sparse row's columns verified by block acceptance),
    // requests 1-3 decode greedily (their 24 columns gathered out of order). All four must give their solo tokens.
    const std::uint64_t before = infernix::models::inkling2::testing::rows_drafted_together();
    std::vector<infernix::GenerationHandle> handles;
    handles.push_back(engine.submit(engine.prepare(chat("hi")), sampling(1.0F)));
    for (std::size_t i = 0; i < 3; ++i) { handles.push_back(engine.submit(engine.prepare(chat("hi")), sampling(0.0F))); }
    require_same("split round: the sampled request", sampled_solo, handles[0].wait().generated_token_ids);
    for (std::size_t i = 1; i < handles.size(); ++i) {
        require_same("split round: greedy request " + std::to_string(i), greedy_solo,
                     handles[i].wait().generated_token_ids);
    }
    const std::uint64_t after = infernix::models::inkling2::testing::rows_drafted_together();
    const auto dealing        = infernix::models::inkling2::testing::dealing();
    std::cout << "multi-row rounds drafted " << after - before << " more rows (unequal rounds " << dealing.unequal_rounds
              << ", empty rows " << dealing.empty_rows << ", full rows " << dealing.full_rows << ")\n";
    require(after > before, "no multi-row round drafted: the gathered-sample path was not exercised");
    std::cout << "ok\n";
    return 0;
}
