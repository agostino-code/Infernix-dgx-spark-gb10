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

// One sequence's decode state (defined in decode.h); null for a fresh prefill that seeds nothing.
struct SequenceState;

// `ids` I32 [T] (positions 0..T-1). Writes the final hidden state BF16 [H, T] (after the final
// RMSNorm) into `hidden` and, when `logits` is non-null, the vocab logits (FP32 when the config
// records head_dtype float32, else BF16) [V, T] into `logits`.
void prefill_forward(const Parameters& p, const Config& c, const Tensor& ids, Tensor& hidden,
                     Tensor* logits, WorkspaceArena& arena, DeviceExecutionView execution,
                     SequenceState* state = nullptr);

} // namespace infernix::models::nemochonk::execution
