#pragma once

// NemoChonk prefill forward of one sequence from position 0: the embedding repeated into the
// S wide-residual streams, 40 blocks of [wide read + (GDP linear attention | DSA sparse MQA with
// the indexer) + wide write, wide read + (dense clamped-ReLU2 FFN | latent shortcut MoE) + wide
// write], the final readout + RMSNorm and the output head.

#include "core/arena.h"
#include "core/device.h"
#include "models/nemochonk/execution/parameters.h"

#include <cuda_runtime.h>

namespace infernix::models::nemochonk::execution {

// One sequence's decode state (defined in decode.h); null for a stateless prefill.
struct SequenceState;

// Recorded per-layer GDP window for single-launch multi-layer replay after MTP verify.
// All pointers are caller-owned device buffers; `window_stride` is the max verify tokens (<= 8).
struct GdpReplayRecord {
    std::int32_t gdp_layers    = 0;
    std::int32_t window_stride = 0;
    std::int32_t q_width       = 0;
    std::int32_t k_width       = 0;
    std::int32_t v_width       = 0;
    std::int32_t heads         = 0;
    std::int32_t householder   = 0;
    std::int32_t key_dim       = 0;
    std::int32_t value_dim     = 0;
    std::uint16_t* q_in_rec    = nullptr; // [q_width, window_stride, gdp_layers] BF16
    std::uint16_t* k_in_rec    = nullptr; // [k_width, window_stride, gdp_layers] BF16
    std::uint16_t* v_in_rec    = nullptr; // [v_width, window_stride, gdp_layers] BF16
    float* k_norm_rec          = nullptr; // [key_dim, heads*H, window_stride, gdp_layers]
    std::uint16_t* v_out_rec   = nullptr; // [v_width, window_stride, gdp_layers] BF16
    float* decay_rec           = nullptr; // [heads, window_stride, gdp_layers]
    float* beta_rec            = nullptr; // [heads*H, window_stride, gdp_layers]
    std::uint64_t* d_ssm_ptrs  = nullptr; // [gdp_layers]
    std::uint64_t* d_qc_ptrs   = nullptr; // [gdp_layers]
    std::uint64_t* d_kc_ptrs   = nullptr; // [gdp_layers]
    std::uint64_t* d_vc_ptrs   = nullptr; // [gdp_layers]
};

// `ids` I32 [T] beginning at position 0 for a stateless call, or at `state.position` otherwise.
// Writes the final hidden state BF16 [H, T] (after the final RMSNorm) into `hidden` and, when
// `logits` is non-null, the vocab logits (FP32 when the config records head_dtype float32, else
// BF16) [V, T] into `logits`. A stateful call advances `state.position` and can continue a prefill
// from an earlier chunk.
void prefill_forward(const Parameters& p, const Config& c, const Tensor& ids, Tensor& hidden,
                     Tensor* logits, WorkspaceArena& arena, DeviceExecutionView execution,
                     SequenceState* state = nullptr);

// Verifies `T` tokens (`ids` I32 [T]) starting at `state.position`: writes final hidden BF16
// [H, T] and (when non-null) vocab logits [V, T], then advances `state.position` by T.
// When `replay` is non-null, the live GDP conv/SSM states are left unchanged and the window's
// inputs are recorded into `*replay` so `commit_gdp_replay` can advance them by `accepted` tokens
// in a single multi-layer launch.
void verify_forward(const Parameters& p, const Config& c, const Tensor& ids, Tensor& hidden,
                    Tensor* logits, WorkspaceArena& arena, DeviceExecutionView execution,
                    SequenceState& state, GdpReplayRecord* replay = nullptr);

// Commit `kept` verified tokens from `*replay` onto all GDP layers' live states in one batch.
void commit_gdp_replay(const GdpReplayRecord& replay, std::int32_t kept, cudaStream_t stream);

// One MTP (Multi-Token Prediction) draft step at `state.mtp_position`: consumes `token` and
// `prev_hidden` BF16 [H, 1], writes `out_hidden` BF16 [H, 1] and (when non-null) vocab logits
// [V, 1], then advances `state.mtp_position` by 1.
void mtp_step(const Parameters& p, const Config& c, const Tensor& token, const Tensor& prev_hidden,
              Tensor& out_hidden, Tensor* logits, WorkspaceArena& arena,
              DeviceExecutionView execution, SequenceState& state);

// Populate `state.mtp.{k_cache, v_cache, ik_cache}` for positions `[start_pos, start_pos + T)`
// from `next_tokens` (I32 [T]) and `prev_hiddens` (BF16 [H, T]) without running attention, MoE,
// or the output head. Used to seed MTP KV during prefill and refresh accepted verify positions.
void mtp_append_history(const Parameters& p, const Config& c, const Tensor& next_tokens,
                        const Tensor& prev_hiddens, WorkspaceArena& arena,
                        DeviceExecutionView execution, SequenceState& state,
                        std::int32_t start_pos);

} // namespace infernix::models::nemochonk::execution
