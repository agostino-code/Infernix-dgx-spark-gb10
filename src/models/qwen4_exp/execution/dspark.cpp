// The ALDRISE Q4-DSpark-16 drafter's execution (src/models/qwen4_exp/execution/dspark.h). The
// forward pass runs the drafter's 5 sliding-window layers with dynamic convolutions, then the
// sub-vocabulary head with the WideEngram-56 and INT8 DP4A Markov modulation.
#include "models/qwen4_exp/execution/dspark.h"

#include "core/nvtx.h"
#include "infernix/ops/attn_input_proj.h"
#include "infernix/ops/context_kv_materialize.h"
#include "infernix/ops/dynamic_grouped_conv.h"
#include "infernix/ops/embedding.h"
#include "infernix/ops/linear_swiglu.h"
#include "infernix/ops/prepare_masked_block.h"
#include "infernix/ops/projection_fp32.h"
#include "infernix/ops/residual_add.h"
#include "infernix/ops/rmsnorm.h"
#include "infernix/ops/rmsnorm_pack_tail.h"
#include "infernix/ops/rmsnorm_rope.h"
#include "infernix/ops/silu_mul.h"
#include "infernix/ops/sliding_window_attention.h"
#include "infernix/ops/aldrise_dspark.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <stdexcept>
#include <string>

namespace infernix::models::qwen4_exp::execution {
namespace {

std::int32_t dim(std::uint64_t v) { return static_cast<std::int32_t>(v); }

void embed_tokens(const Tensor& ids, const Weight& table, Tensor& out, cudaStream_t s) {
    ops::embedding(ids, table, out, s);
}

void project(const Tensor& x, const LinearParameters& p, Tensor& out, WorkspaceArena& work, cudaStream_t s) {
    ops::linear(x, p.weight, out, p.policy, work, s);
}

// Optional 0-TV proposal-temperature cap (T_draft = min(T_target, cap); "0-TV" is the proposal-law
// sense, not equality across verify widths or tree shapes): sharpens the
// sub-vocab Markov proposal distribution at higher sampling temperatures while passing the exact
// sharpened proposal_q to sparse rejection/block verification so the target law is unchanged.
// Off by default (0.0F) so calibrated Q8 drafters match T_target on general prose; set
// INFERNIX_DRAFT_TEMP_CAP (e.g. 0.30-0.50) to opt in on coding workloads.
float draft_temp_cap() {
    static const float cap = []() {
        const char* raw = std::getenv("INFERNIX_DRAFT_TEMP_CAP");
        if (raw == nullptr || *raw == '\0') { return 0.0F; }
        char* end       = nullptr;
        const float val = std::strtof(raw, &end);
        if (end == raw || !std::isfinite(val)) { return 0.0F; }
        return val > 0.0F ? val : 0.0F;
    }();
    return cap;
}

} // namespace

DSpark::DSpark(const Parameters& parameters, const DSparkParameters& dspark_params, const DsparkConfig& config,
                   DeviceContext& device, WorkspaceArena& work, std::vector<CyclicKVCacheLayerView> ring,
                   std::uint32_t max_context)
    : parameters_(parameters), p_(dspark_params), config_(config),
      text_(parameters.model.config().text), device_(device), work_(work),
      ring_(std::move(ring)), max_context_(max_context) {
    if (ring_.size() != config_.layers || p_.layers.size() != config_.layers) {
        throw std::invalid_argument("ALDRISE DSpark: one context ring layer per drafter layer");
    }
    if (const char* sp_path = std::getenv("INFERNIX_SPANCAST_PATH"); sp_path != nullptr && *sp_path != '\0') {
        spancast_ = ops::aldrise::load_spancast_weights(sp_path);
        if (const char* alpha_s = std::getenv("INFERNIX_SPANCAST_ALPHA"); alpha_s != nullptr && *alpha_s != '\0') {
            spancast_alpha_ = std::clamp(std::strtof(alpha_s, nullptr), 0.0F, 1.0F);
        }
        if (spancast_.device_tiles != nullptr) {
            std::fprintf(stderr, "[dspark] Spancast v28 enabled: %s (alpha=%.3f)\n", sp_path,
                         static_cast<double>(spancast_alpha_));
            const std::filesystem::path tc3(sp_path);
            std::filesystem::path poe_path, wide_path;
            if (const char* p = std::getenv("INFERNIX_SPANCAST_POE_PATH"); p != nullptr && *p != '\0') {
                poe_path = p;
            }
            if (const char* w = std::getenv("INFERNIX_SPANCAST_WIDE_PATH"); w != nullptr && *w != '\0') {
                wide_path = w;
            }
            const auto dir = tc3.parent_path();
            if (poe_path.empty() && std::filesystem::exists(dir / "poe.f32")) { poe_path = dir / "poe.f32"; }
            if (wide_path.empty() && std::filesystem::exists(dir / "wide.f32")) { wide_path = dir / "wide.f32"; }
            if (const char* home = std::getenv("HOME"); (poe_path.empty() || wide_path.empty()) &&
                                    home != nullptr && *home != '\0') {
                const std::filesystem::path quant_cal =
                    std::filesystem::path(home) / ".cache" / "aldrise" / "v8" / "quant_cal";
                if (poe_path.empty() && std::filesystem::exists(quant_cal / "poe.f32")) {
                    poe_path = quant_cal / "poe.f32";
                }
                if (wide_path.empty() && std::filesystem::exists(quant_cal / "wide.f32")) {
                    wide_path = quant_cal / "wide.f32";
                }
            }
            const char* poe_env = std::getenv("INFERNIX_SPANCAST_POE");
            if (!poe_path.empty() && !wide_path.empty() && !(poe_env != nullptr && *poe_env == '0') &&
                ops::aldrise::configure_spancast_poe(poe_path, wide_path)) {
                spancast_poe_ = true;
                std::fprintf(stderr, "[dspark] Spancast PoE Wave-32 enabled: %s, %s\n",
                             poe_path.string().c_str(), wide_path.string().c_str());
                if (const char* tree = std::getenv("INFERNIX_SPANCAST_POE_TREE"); tree != nullptr && *tree == '0') {
                    spancast_poe_tree_ = false;
                }
                std::fprintf(stderr, "[dspark] Spancast PoE chain: %s\n",
                             spancast_poe_tree_ ? "rank_tree" : "Outputs beam");
            }
        }
    }
}

void DSpark::materialize(const DSparkContextCall& call) {
    const cudaStream_t s = device_.stream;
    const std::int32_t H = dim(text_.hidden_size), W = call.features.ne[1], B = call.features.ne[2];
    const std::int32_t tap_rows = dim(config_.feature_width(text_.hidden_size));
    const std::int32_t hc4_rows = dim(config_.hc4_width(text_.hidden_size));
    if (call.features.dtype != DType::BF16 || call.features.ne[0] != tap_rows || !call.features.is_contiguous() ||
        W <= 0 || B <= 0 || call.max_count > static_cast<std::uint32_t>(W) || call.min_count > call.max_count) {
        throw std::invalid_argument("ALDRISE DSpark: context call geometry invalid");
    }
    if (call.hc4.data != nullptr &&
        (call.hc4.dtype != DType::BF16 || call.hc4.ne[0] != hc4_rows || call.hc4.ne[1] != W || call.hc4.ne[2] != B ||
         !call.hc4.is_contiguous())) {
        throw std::invalid_argument("ALDRISE DSpark: context hc4 geometry invalid");
    }
    const nvtx::ScopedRange range(nvtx::Name::DFlashContextAppend, nvtx::Category::DFlash, static_cast<std::uint64_t>(W * B));
    auto scope = work_.scope();
    // The tap5_hc4 conditioning: project the tap5 features with fc, project the HC4 features with
    // fc_hc4, sum them, then RMSNorm.
    Tensor context = work_.alloc(DType::BF16, {H, W, B});
    Tensor flat    = context.view({H, W * B});
    // Project the tap5 features.
    project(call.features.view({call.features.ne[0], W * B}), p_.feature_projection, flat, work_, s);
    // Project the HC4 features and add.
    if (call.hc4.data != nullptr) {
        Tensor hc4_proj = work_.alloc(DType::BF16, {H, W * B});
        project(call.hc4.view({call.hc4.ne[0], W * B}), p_.hc4_projection, hc4_proj, work_, s);
        // fc(tap5) + fc_hc4(hc4): the reference adds the two BF16 projections in place
        // (aldrise q4_dspark_add_bf16_k), so flat accumulates hc4_proj elementwise.
        ops::residual_add(hc4_proj, flat, s);
    }
    ops::rmsnorm(flat, p_.context_norm, config_.rms_norm_eps, false, flat, s);
    std::array<ops::ContextKVMaterializeLayerView, ops::kContextKVMaterializeMaxLayers> layers;
    for (std::size_t l = 0; l < config_.layers; ++l) {
        const auto& layer = p_.layers[l];
        layers[l]         = {layer.context_key.weight, layer.context_value.weight, layer.key_norm, ring_[l]};
    }
    ops::context_kv_materialize(context, call.positions, call.counts, call.slots,
                                std::span(layers.data(), config_.layers), config_.rope_theta,
                                {call.min_count, call.max_count}, work_, s);

}

void DSpark::propose(const DSparkProposalCall& call) {
    const cudaStream_t s = device_.stream;
    const std::int32_t H = dim(text_.hidden_size), W = call.width, B = call.batch, K = W - 1;
    const std::int32_t D = dim(config_.attention.head_dim), Hq = dim(config_.attention.heads),
                       Hk = dim(config_.attention.kv_heads), I = dim(config_.intermediate);
    const std::int32_t G = H / 16; // conv_group is 16
    const std::int32_t columns = W * B;
    if (W < 2 || W > ops::aldrise::kDSparkMaxDepth || B < 1 ||
        B > static_cast<std::int32_t>(kMaximumConcurrency) || call.configs == nullptr) {
        throw std::invalid_argument("ALDRISE DSpark: proposal geometry invalid");
    }
    // Validate input tensors have correct shapes and non-null data
    if (call.anchors.data == nullptr || call.frontiers.data == nullptr ||
        call.valid_columns.data == nullptr || call.slots.data == nullptr ||
        call.history.data == nullptr || call.ids.data == nullptr ||
        call.positions.data == nullptr || call.drafts.data == nullptr ||
        call.candidates.data == nullptr || call.proposal_q.data == nullptr ||
        call.confidence.data == nullptr) {
        throw std::invalid_argument("ALDRISE DSpark: null tensor data in propose call");
    }
    if (call.history.ne[0] != 5 || call.history.ne[1] != B) {
        throw std::invalid_argument("ALDRISE DSpark: history tensor shape mismatch");
    }
    const nvtx::ScopedRange range(nvtx::Name::DFlashProposal, nvtx::Category::DFlash, static_cast<std::uint64_t>(columns));
    auto scope = work_.scope();
    Tensor ids       = call.ids;
    Tensor positions = call.positions;
    ops::prepare_masked_block(call.anchors, call.frontiers, call.valid_columns, dim(config_.mask_token_id), ids,
                              positions, s);
    // One block pass: optionally unmask the first slots' drafts into the block ids (the
    // reference's pass 2, q4_dspark_prep_pass2_k), run the 5-layer trunk (shrunk to slot_end + 1
    // columns on a causal pass 1), then the sequential head over only [slot_begin, slot_end).
    // The selector rolls call.history in place, so pass 2 continues from pass 1's rolled history.
    const auto run_pass = [&](std::int32_t slot_begin, std::int32_t slot_end, bool patch_ids) {
    auto pass_scope = work_.scope();
    const std::int32_t k_pass    = slot_end - slot_begin;
    const bool shrink_trunk      = !patch_ids && config_.causal && slot_begin == 0 && slot_end < K;
    const std::int32_t W_pass    = shrink_trunk ? (slot_end + 1) : W;
    const std::int32_t K_trunk   = W_pass - 1;
    const std::int32_t cols_pass = W_pass * B;
    Tensor valid_pass            = call.valid_columns;
    Tensor ids_pass              = ids;
    Tensor pos_pass              = positions;
    if (shrink_trunk) {
        valid_pass = work_.alloc(DType::I32, {B});
        ops::aldrise::dspark_clamp_valid(static_cast<const std::int32_t*>(call.valid_columns.data),
                                           static_cast<std::int32_t*>(valid_pass.data), B, W_pass, s);
        ids_pass = work_.alloc(DType::I32, {W_pass, B});
        pos_pass = work_.alloc(DType::I32, {W_pass, B});
        ops::prepare_masked_block(call.anchors, call.frontiers, valid_pass, dim(config_.mask_token_id),
                                  ids_pass, pos_pass, s);
    } else if (patch_ids) {
        ops::aldrise::dspark_prep_pass2(static_cast<std::int32_t*>(ids_pass.data),
                                          static_cast<const std::int32_t*>(call.drafts.data), W, B, K,
                                          slot_begin, s);
    }
    const ops::SlidingWindowAttentionExecutionEnvelope envelope{0, max_context_};
    const float scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(D)));
    Tensor residual = work_.alloc(DType::BF16, {H, W_pass, B});
    {
        Tensor flat = residual.view({H, cols_pass});
        embed_tokens(ids_pass.view({cols_pass}), parameters_.token_embedding, flat, s);
    }
    // The 5 sliding-window layers with dynamic convolutions (same structure as DFlash2).
    for (std::size_t l = 0; l < config_.layers; ++l) {
        const auto& layer = p_.layers[l];
        const nvtx::ScopedRange layer_range(nvtx::Name::DFlashLayer, nvtx::Category::DFlash, l);
        {
            // Attention: prepare (norm, dynamic conv), Q/K/V, Q/K norm and RoPE, attention over the
            // ring and the block, then the output projection, conv finish and residual add.
            auto scope       = work_.scope();
            Tensor prepared  = work_.alloc(DType::BF16, {H, W_pass, B});
            Tensor delta     = work_.alloc(DType::BF16, {G, 2, W_pass, B});
            Tensor q         = work_.alloc(DType::BF16, {D, Hq, W_pass, B});
            Tensor k         = work_.alloc(DType::BF16, {D, Hk, W_pass, B});
            Tensor v         = work_.alloc(DType::BF16, {D, Hk, W_pass, B});
            Tensor attention = work_.alloc(DType::BF16, {D, Hq, W_pass, B});
            {
                auto scratch_scope = work_.scope();
                WorkspaceArena scratch(work_.alloc_bytes(
                    ops::rmsnorm_dynamic_grouped_conv_prepare_workspace_capacity_bytes(H, W_pass, W_pass, B, B)));
                ops::rmsnorm_dynamic_grouped_conv_prepare(residual, layer.input_norm, config_.rms_norm_eps,
                                                          layer.attention_base, layer.attention_projection.weight,
                                                          prepared, delta, scratch, s);
            }
            {
                Tensor qf = q.view({D * Hq, cols_pass}), kf = k.view({D * Hk, cols_pass}),
                       vf = v.view({D * Hk, cols_pass});
                ops::attn_input_proj(prepared.view({H, cols_pass}), layer.query_key_value, qf, kf, vf, s);
            }
            ops::rmsnorm_rope(pos_pass, layer.query_norm, layer.key_norm, p_.rope, q, k, s);
            ops::sliding_window_attention(
                q, k, v, pos_pass, valid_pass, call.slots, {D, Hq, Hk}, config_.window,
                config_.causal ? ops::SlidingWindowMask::Causal : ops::SlidingWindowMask::Symmetric, scale,
                ring_[l], envelope, work_, attention, s);
            {
                auto scratch_scope = work_.scope();
                WorkspaceArena scratch(work_.alloc_bytes(
                    ops::linear_dynamic_grouped_conv_add_workspace_capacity_bytes(
                        H, D * Hq, W_pass, W_pass, B, B, layer.output.weight.qtype)));
                ops::linear_dynamic_grouped_conv_add(attention.view({D * Hq, W_pass, B}), layer.output.weight,
                                                     layer.attention_base, delta, residual, scratch, s);
            }
        }
        {
            // MLP: prepare, SwiGLU(gate, up), then down, conv finish and residual add.
            auto scope      = work_.scope();
            Tensor prepared = work_.alloc(DType::BF16, {H, W_pass, B});
            Tensor delta    = work_.alloc(DType::BF16, {G, 2, W_pass, B});
            Tensor product  = work_.alloc(DType::BF16, {I, W_pass, B});
            {
                auto scratch_scope = work_.scope();
                WorkspaceArena scratch(work_.alloc_bytes(
                    ops::rmsnorm_dynamic_grouped_conv_prepare_workspace_capacity_bytes(H, W_pass, W_pass, B, B)));
                ops::rmsnorm_dynamic_grouped_conv_prepare(residual, layer.post_attention_norm, config_.rms_norm_eps,
                                                          layer.mlp_base, layer.mlp_projection.weight, prepared, delta,
                                                          scratch, s);
            }
            {
                Tensor flat = product.view({I, cols_pass});
                if (layer.gate_up.weight.qtype == QType::NVFP4) {
                    auto gu_scope  = work_.scope();
                    Tensor gate_up = work_.alloc(DType::BF16, {2 * I, cols_pass});
                    project(prepared.view({H, cols_pass}), layer.gate_up, gate_up, work_, s);
                    ops::silu_mul(gate_up.slice(0, 0, I), gate_up.slice(0, I, I), flat, s);
                } else {
                    ops::linear_swiglu(prepared.view({H, cols_pass}), layer.gate_up.weight, flat,
                                       layer.gate_up.policy, work_, s);
                }
            }
            {
                auto scratch_scope = work_.scope();
                WorkspaceArena scratch(work_.alloc_bytes(
                    ops::linear_dynamic_grouped_conv_add_workspace_capacity_bytes(
                        H, I, W_pass, W_pass, B, B, layer.down.weight.qtype)));
                ops::linear_dynamic_grouped_conv_add(product, layer.down.weight, layer.mlp_base, delta, residual,
                                                     scratch, s);
            }
        }
    }
    // The mask columns' final hidden; slice to the [slot_begin, slot_end) columns this pass scores.
    Tensor hidden_trunk = work_.alloc(DType::BF16, {H, K_trunk * B});
    ops::rmsnorm_pack_tail(residual, p_.final_norm, hidden_trunk, s);
    const std::int32_t n_cols = k_pass * B;
    Tensor hidden             = hidden_trunk;
    if (slot_begin != 0 || k_pass != K_trunk) {
        if (B == 1) {
            hidden = hidden_trunk.view({H, K_trunk}).slice(1, slot_begin, k_pass);
        } else {
            hidden = work_.alloc(DType::BF16, {H, n_cols});
            const std::size_t col_bytes = static_cast<std::size_t>(H) * sizeof(std::uint16_t);
            const auto* src = static_cast<const std::byte*>(hidden_trunk.data) +
                              static_cast<std::size_t>(slot_begin) * col_bytes;
            CUDA_CHECK(cudaMemcpy2DAsync(hidden.data, static_cast<std::size_t>(k_pass) * col_bytes, src,
                                         static_cast<std::size_t>(K_trunk) * col_bytes,
                                         static_cast<std::size_t>(k_pass) * col_bytes,
                                         static_cast<std::size_t>(B), cudaMemcpyDeviceToDevice, s));
        }
    }
    // The sub-vocabulary head: lm_head over 32,768 draft tokens for this pass's k_pass columns.
    const std::int32_t draft_vocab = dim(config_.draft_vocab);
    Tensor base_logits = work_.alloc(DType::BF16, {draft_vocab, n_cols});
    Tensor base_flat = base_logits.view({draft_vocab, n_cols});
    // The Markov op reads `base` as BF16, so the lm_head projection is a BF16-output linear (not
    // projection_fp32, whose out must be FP32). The exact bits need not match the reference: this is
    // a drafter proposal path and verification recomputes every token.
    project(hidden, p_.lm_head, base_flat, work_, s);
    // The Engram modulation: compute hp (dot with sel_hidden_proj), q34/q56 (dot with engram q_proj),
    // then hash the 5-token history into 8 tables and modulate with the gates.
    const std::int32_t rank = dim(config_.selector_rank);
    const std::int32_t gate_dim = dim(config_.engram_gate_dim);
    Tensor hp = work_.alloc(DType::FP32, {rank, n_cols});
    Tensor hp_flat = hp.view({rank, n_cols});
    // These selector/Engram projections have BF16 weights and FP32 outs, so they run through
    // ops::linear (project); projection_fp32 admits only row-split q8_g32_fp16/q4_g64_fp16 weights.
    project(hidden, p_.selector_hidden, hp_flat, work_, s);
    Tensor q34 = work_.alloc(DType::FP32, {gate_dim, n_cols});
    Tensor q34_flat = q34.view({gate_dim, n_cols});
    project(hidden, p_.engram_q_proj, q34_flat, work_, s);
    Tensor q56 = work_.alloc(DType::FP32, {gate_dim, n_cols});
    Tensor q56_flat = q56.view({gate_dim, n_cols});
    project(hidden, p_.engram_q_proj_56, q56_flat, work_, s);
    // The 5-token Engram history {t5,t4,t3,t2,anchor}, one row per batch row. The Program fills
    // call.history from each lane's last 5 committed tokens; the selector rolls each row forward
    // with the token it selected (below), so slot j's Engram conditions on the drafts [0, j).
    const Tensor& history = call.history;
    Tensor ei8 = work_.alloc(DType::I8, {rank, n_cols});
    Tensor esc = work_.alloc(DType::FP32, {n_cols});
    ops::aldrise::DSparkEngramArgs engram_args;
    engram_args.hp = static_cast<const float*>(hp.data);
    engram_args.q34 = static_cast<const float*>(q34.data);
    engram_args.q56 = static_cast<const float*>(q56.data);
    engram_args.sel_pred_cb = static_cast<const std::uint16_t*>(p_.predecessor_codebook.data);
    engram_args.history = static_cast<const std::int32_t*>(history.data);
    // The 8 WideEngram-56 tables (orders 3,4,5,6 x two hashes), each [slots_i, rank] BF16, stored in
    // p_.engram_tables[0..7]. The anchor reaches the kernel through the history's t1 = hist[4]; there
    // is no separate anchor_token field.
    for (std::size_t t = 0; t < p_.engram_tables.size(); ++t) {
        engram_args.engram_tables[t] = static_cast<const std::uint16_t*>(p_.engram_tables[t].data);
    }
    // The kernel takes the q projections pre-computed as q34/q56 (FP32, above) and reads the k
    // projections here; DSparkEngramArgs has no q_proj/q_proj_56 fields.
    engram_args.k_proj = static_cast<const std::uint16_t*>(p_.engram_k_proj.weight.payload);
    engram_args.k_proj_56 = static_cast<const std::uint16_t*>(p_.engram_k_proj_56.weight.payload);
    // Set the gate scalars from the stored values.
    engram_args.gate_scale = static_cast<const float*>(p_.engram_gate_scale.data)[0];
    engram_args.gate_bias = static_cast<const float*>(p_.engram_gate_bias.data)[0];
    engram_args.gate_scale_56 = static_cast<const float*>(p_.engram_gate_scale_56.data)[0];
    engram_args.gate_bias_56 = static_cast<const float*>(p_.engram_gate_bias_56.data)[0];
    engram_args.slots_34 = dim(config_.engram_slots);
    engram_args.slots_56 = dim(config_.engram_slots_56);
    engram_args.rank = rank;
    engram_args.vocab = dim(text_.vocab_size);
    engram_args.gate_dim = gate_dim;
    engram_args.ei8 = static_cast<std::int8_t*>(ei8.data);
    engram_args.esc = static_cast<float*>(esc.data);
    // The Markov scoring and top-k.
    Tensor cand_ids = work_.alloc(DType::I32, {ops::aldrise::kDSparkCandidates, n_cols});
    Tensor cand_lprobs = work_.alloc(DType::FP32, {ops::aldrise::kDSparkCandidates, n_cols});
    const auto markov_scratch = work_.alloc_bytes(ops::aldrise::dspark_markov_scratch_bytes(B, draft_vocab));
    ops::aldrise::DSparkMarkovArgs markov_args;
    markov_args.base = static_cast<const std::uint16_t*>(base_logits.data);
    markov_args.markov_q8 = static_cast<const std::int32_t*>(p_.markov_q8.data); // 4x INT8 packed LE per INT32
    markov_args.markov_sc = static_cast<const float*>(p_.markov_scales.data);
    markov_args.ei8 = static_cast<const std::int8_t*>(ei8.data);
    markov_args.esc = static_cast<const float*>(esc.data);
    markov_args.draft_vocab = draft_vocab;
    // Rows [0, markov_vocab) score with the INT8 DP4A Markov table; extended BPE prose rows
    // [markov_vocab, draft_vocab) take the extended-BPE prior (base + ext_bias). On GB10 (24 MiB
    // L2), capping markov_vocab to 32768 keeps markov_q8 (8.4 MiB) L2-resident across all slots.
    static const std::int32_t env_markov_vocab = []() {
        const char* raw = std::getenv("INFERNIX_DSPARK_MARKOV_VOCAB");
        return (raw != nullptr && *raw != '\0') ? std::atoi(raw) : 32768;
    }();
    const std::int32_t cfg_markov_vocab = dim(config_.markov_vocab);
    markov_args.markov_vocab =
        (env_markov_vocab > 0 && env_markov_vocab < cfg_markov_vocab) ? env_markov_vocab : cfg_markov_vocab;
    markov_args.rank = rank;
    // Device-side per-row temperature (configs[column].temperature): keeps captured CUDA graphs
    // temperature-independent and supports mixed-temperature batches.
    markov_args.inv_temp       = 1.0F;
    markov_args.ext_bias       = (markov_args.markov_vocab < cfg_markov_vocab) ? 0.0F : -0.65F;
    markov_args.draft_temp_cap = draft_temp_cap();
    markov_args.configs        = call.configs;
    markov_args.scratch  = markov_scratch.data;
    markov_args.cand_ids = static_cast<std::int32_t*>(cand_ids.data);
    markov_args.cand_lprobs = static_cast<float*>(cand_lprobs.data);
    // The selector remaps the sub-vocabulary candidates to target ids (sub_ids), picks each
    // row's draft (greedy when temperature <= 0, sampled from the top-k softmax law when > 0),
    // writes the candidate-fastest [16, K, B] planes, top-1 confidence and rolls call.history.
    ops::aldrise::DSparkSelectArgs select_args;
    select_args.cand_lprobs = static_cast<const float*>(cand_lprobs.data);
    select_args.cand_ids    = static_cast<const std::int32_t*>(cand_ids.data);
    select_args.sub_ids     = static_cast<const std::int32_t*>(p_.sub_ids.data);
    select_args.configs     = call.configs;
    select_args.frontiers   = static_cast<const std::int32_t*>(call.frontiers.data);
    select_args.candidates  = static_cast<std::int32_t*>(call.candidates.data);
    select_args.drafts      = static_cast<std::int32_t*>(call.drafts.data);
    select_args.proposal_q  = static_cast<float*>(call.proposal_q.data);
    select_args.confidence  = static_cast<float*>(call.confidence.data);
    select_args.history     = static_cast<std::int32_t*>(call.history.data);
    const bool use_spancast =
        spancast_.device_tiles != nullptr && B == 1 && !patch_ids && slot_begin == 0 && k_pass >= 2 &&
        parameters_.token_embedding.qtype == QType::BF16 &&
        (p_.lm_head.weight.qtype == QType::NVFP4 || p_.lm_head.weight.qtype == QType::Q8_G32_FP16);
    Tensor orig_hist;
    if (use_spancast) {
        orig_hist = work_.alloc(DType::I32, {5});
        CUDA_CHECK(cudaMemcpyAsync(orig_hist.data, call.history.data, 5 * sizeof(std::int32_t),
                                   cudaMemcpyDeviceToDevice, s));
    }
    const std::int32_t loop_end = use_spancast ? (slot_begin + 1) : slot_end;
    // The head runs one draft slot at a time on stream s (stream order serializes the in-place
    // history roll between slots without creating events during CUDA graph capture).
    for (std::int32_t slot = slot_begin; slot < loop_end; ++slot) {
        const std::int32_t s_idx = slot - slot_begin;
        engram_args.columns       = B;
        engram_args.column_stride = k_pass;
        engram_args.column_offset = s_idx;
        ops::aldrise::dspark_engram(engram_args, s);
        markov_args.columns       = B;
        markov_args.column_stride = k_pass;
        markov_args.column_offset = s_idx;
        markov_args.pitch         = n_cols;
        ops::aldrise::dspark_markov_score_topk(markov_args, s);
        select_args.columns           = B;
        select_args.column_stride     = k_pass;
        select_args.column_offset     = s_idx;
        select_args.out_column_stride = K;
        select_args.out_column_offset = slot;
        select_args.pitch             = n_cols;
        select_args.slot              = slot;
        ops::aldrise::dspark_select(select_args, s);
    }
    if (use_spancast) {
        const std::size_t poe_bytes =
            (spancast_poe_ && k_pass >= 10) ? ops::aldrise::spancast_poe_workspace_bytes(k_pass) : 0;
        const auto sp_scratch = work_.alloc_bytes(
            std::max(ops::aldrise::spancast_workspace_bytes(k_pass), poe_bytes));
        ops::aldrise::SpancastRunArgs sp{};
        sp.spancast_tiles = spancast_.device_tiles;
        sp.z              = static_cast<const std::uint16_t*>(hidden.data);
        sp.base_logits    = static_cast<const std::uint16_t*>(base_logits.data);
        sp.hp             = static_cast<const float*>(hp.data);
        sp.q34            = static_cast<const float*>(q34.data);
        sp.q56            = static_cast<const float*>(q56.data);
        sp.history        = static_cast<const std::int32_t*>(orig_hist.data);
        sp.slot0_cands    = static_cast<const std::int32_t*>(call.candidates.data);
        sp.slot0_q        = static_cast<const float*>(call.proposal_q.data);
        sp.embedding      = static_cast<const std::uint16_t*>(parameters_.token_embedding.payload);
        sp.lm_head        = p_.lm_head.weight;
        sp.sub_ids        = static_cast<const std::int32_t*>(p_.sub_ids.data);
        sp.markov_q8      = static_cast<const std::int32_t*>(p_.markov_q8.data);
        sp.markov_scales  = static_cast<const float*>(p_.markov_scales.data);
        sp.pred_cb        = static_cast<const std::uint16_t*>(p_.predecessor_codebook.data);
        for (int t = 0; t < 8; ++t) {
            sp.engram_tables[t] = static_cast<const std::uint16_t*>(p_.engram_tables[t].data);
        }
        sp.engram_k[0]    = static_cast<const std::uint16_t*>(p_.engram_k_proj.weight.payload);
        sp.engram_k[1]    = static_cast<const std::uint16_t*>(p_.engram_k_proj_56.weight.payload);
        sp.engram_gate[0] = engram_args.gate_scale;
        sp.engram_gate[1] = engram_args.gate_bias;
        sp.engram_gate[2] = engram_args.gate_scale_56;
        sp.engram_gate[3] = engram_args.gate_bias_56;
        sp.draft_vocab    = draft_vocab;
        sp.depth          = k_pass;
        sp.alpha          = spancast_alpha_;
        sp.tau            = 1.0F;
        sp.scratch        = sp_scratch.data;
        sp.drafts         = static_cast<std::int32_t*>(call.drafts.data);
        sp.confidence     = static_cast<float*>(call.confidence.data);
        sp.candidates     = static_cast<std::int32_t*>(call.candidates.data);
        sp.proposal_q     = static_cast<float*>(call.proposal_q.data);
        sp.vocab_size     = dim(text_.vocab_size);
        sp.full_history = spancast_poe_tree_
                              ? static_cast<const std::int32_t*>(call.full_history.data)
                              : nullptr;
        sp.full_history_position = spancast_poe_tree_
                                       ? static_cast<const std::int32_t*>(call.full_history_position.data)
                                       : nullptr;
        sp.poe_tree_tokens  = static_cast<std::int32_t*>(call.poe_tree_tokens.data);
        sp.poe_tree_parents = static_cast<std::int32_t*>(call.poe_tree_parents.data);
        sp.poe_tree_count   = static_cast<std::int32_t*>(call.poe_tree_count.data);
        if (spancast_poe_ && k_pass >= 10) {
            ops::aldrise::dspark_spancast_poe_propose(sp, s);
        } else {
            ops::aldrise::dspark_spancast_propose(sp, s);
        }
    }
    };
    // Single-pass (two_pass=0) is faster on GB10 across Code, Prose, and Math; override with
    // INFERNIX_DSPARK_TWO_PASS=3 if evaluating two-pass unmasking.
    static const int env_two_pass = []() {
        const char* raw = std::getenv("INFERNIX_DSPARK_TWO_PASS");
        if (raw == nullptr || *raw == '\0') { return 0; }
        return std::atoi(raw);
    }();
    const std::int32_t two_pass = std::max(0, std::min(3, env_two_pass));
    const std::int32_t unmasked = std::min(two_pass, std::min(3, K - 1));
    if (unmasked > 0) {
        run_pass(0, unmasked, false);
        run_pass(unmasked, K, true);
    } else {
        run_pass(0, K, false);
    }
}

std::size_t DSpark::workspace_bytes(const TextConfig& text, const DsparkConfig& config,
                                     std::int32_t max_batch, std::int32_t max_width,
                                     std::int32_t context_columns, std::uint32_t max_context) {
    constexpr auto kQ8           = QType::Q8_G32_FP16;
    constexpr auto kA16          = ops::LinearPolicy::A16Only;
    constexpr std::size_t kSlack = 256;
    const std::size_t H = text.hidden_size, I = config.intermediate, D = config.attention.head_dim;
    const std::size_t q = config.attention.query_width(), kv = config.attention.key_width();
    const std::size_t G = H / 16, F = config.feature_width(text.hidden_size), HC4 = config.hc4_width(text.hidden_size);
    // materialize: context, hc4_proj, feature/hc4 linear scratch, and K/V materializer.
    std::size_t context = 0;
    for (const std::int32_t columns : {std::min(context_columns, kBatchedContextColumns), context_columns}) {
        const std::int32_t rows = columns <= kBatchedContextColumns ? max_batch : 1;
        const std::size_t cells = static_cast<std::size_t>(columns) * static_cast<std::size_t>(rows);
        const std::size_t proj = std::max({
            ops::linear_workspace_capacity_bytes(kQ8, dim(H), dim(F), kA16, 1, dim(cells)),
            ops::linear_workspace_capacity_bytes(kQ8, dim(H), dim(HC4), kA16, 1, dim(cells)),
            ops::linear_workspace_capacity_bytes(QType::NVFP4, dim(H), dim(F), kA16, 1, dim(cells)),
            ops::linear_workspace_capacity_bytes(QType::NVFP4, dim(H), dim(HC4), kA16, 1, dim(cells)),
        });
        context = std::max(context, (H * cells * 2 + kSlack) * 2 + proj +
                                        ops::context_kv_materialize_workspace_capacity_bytes(
                                            static_cast<std::int32_t>(config.layers), rows, 1, columns));
    }
    // propose at widest block (W x B): trunk + head (lm_head [draft_vocab, K*B] + Engram/Markov).
    const std::size_t W = static_cast<std::size_t>(max_width), B = static_cast<std::size_t>(max_batch);
    const std::size_t cells = W * B, masks = (W - 1) * B;
    const std::size_t branch = (H * cells * 2 + kSlack) + (G * 2 * cells * 2 + kSlack);
    const std::size_t prepare =
        ops::rmsnorm_dynamic_grouped_conv_prepare_workspace_capacity_bytes(dim(H), 2, max_width, 1, max_batch);
    const std::size_t add_attention = std::max(
        ops::linear_dynamic_grouped_conv_add_workspace_capacity_bytes(dim(H), dim(q), 2, max_width, 1, max_batch, kQ8),
        ops::linear_dynamic_grouped_conv_add_workspace_capacity_bytes(dim(H), dim(q), 2, max_width, 1, max_batch,
                                                                      QType::NVFP4));
    const std::size_t add_mlp = std::max(
        ops::linear_dynamic_grouped_conv_add_workspace_capacity_bytes(dim(H), dim(I), 2, max_width, 1, max_batch, kQ8),
        ops::linear_dynamic_grouped_conv_add_workspace_capacity_bytes(dim(H), dim(I), 2, max_width, 1, max_batch,
                                                                      QType::NVFP4));
    const std::size_t window =
        ops::sliding_window_attention_workspace_capacity_bytes(
            {dim(D), dim(config.attention.heads), dim(config.attention.kv_heads)},
            config.window, {0, max_context}, 2, max_width, max_batch);
    const std::size_t swiglu = std::max(
        ops::linear_swiglu_workspace_capacity_bytes(kQ8, dim(2 * I), dim(H), kA16, 1, dim(cells)),
        (2 * I * cells * 2 + kSlack) +
            ops::linear_workspace_capacity_bytes(QType::NVFP4, dim(2 * I), dim(H), kA16, 1, dim(cells)));
    const std::size_t attention = branch + (q + 2 * kv) * cells * 2 + 3 * kSlack + (q * cells * 2 + kSlack) +
                                  std::max(prepare, window) + add_attention + 2 * kSlack;
    const std::size_t mlp = branch + (I * cells * 2 + kSlack) + std::max(prepare, swiglu) + add_mlp + 2 * kSlack;
    const std::size_t head_proj = std::max({
        ops::linear_workspace_capacity_bytes(kQ8, dim(config.draft_vocab), dim(H), kA16, 1, dim(masks)),
        (config.draft_vocab == 32768 || config.draft_vocab == 98304)
            ? ops::linear_workspace_capacity_bytes(QType::NVFP4, dim(config.draft_vocab), dim(H), kA16, 1, dim(masks))
            : std::size_t{0},
        ops::linear_workspace_capacity_bytes(QType::BF16, dim(config.selector_rank), dim(H), kA16, 1, dim(masks)),
        ops::linear_workspace_capacity_bytes(QType::BF16, dim(config.engram_gate_dim), dim(H), kA16, 1, dim(masks)),
    });
    const std::size_t head_tensors =
        (H * masks * 2 + kSlack) * 2 + (config.draft_vocab * masks * 2 + kSlack) +
        (config.selector_rank * masks * 4 + kSlack) + (2 * config.engram_gate_dim * masks * 4 + 2 * kSlack) +
        (config.selector_rank * masks + kSlack) + (masks * 4 + kSlack) +
        (ops::aldrise::kDSparkCandidates * masks * 8 + 2 * kSlack) +
        (ops::aldrise::dspark_markov_scratch_bytes(max_batch, dim(config.draft_vocab)) + kSlack) +
        (std::max(ops::aldrise::spancast_workspace_bytes(max_width - 1),
                  ops::aldrise::spancast_poe_workspace_bytes(max_width - 1)) + kSlack) +
        head_proj;
    const std::size_t propose = (H * cells * 2 + kSlack) + std::max({attention, mlp, head_tensors});
    return std::max(context, propose) + (1ULL << 20);
}

} // namespace infernix::models::qwen4_exp::execution
