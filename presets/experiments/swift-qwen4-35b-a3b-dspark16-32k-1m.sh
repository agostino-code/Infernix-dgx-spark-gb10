#!/usr/bin/env bash
# Experiment: Swift-Qwen4-35B-A3B NVFP4A16 FastQ-RHT16 + DSpark16-32K chain + BlockVerification (1M, 1 lane).
# Inherits GB10 decode + prefill optimizations from presets/_qwen4_35b_common.sh (all env-overridable):
#   - INFERNIX_ADAPTIVE_GAMMA=1         (0-TV hysteresis verify-width downshift: +11.9% prose, +26.6% code)
#   - INFERNIX_TIERED_LM_HEAD=1         (79 MiB 3-bit hot + 1-bit cold Hadamard-32 + exact Top-64 refine)
#   - INFERNIX_PREFILL_MOE_A4_TERMS=1   (1-term dynamic NVFP4 A4 MoE prefill; =2 for 2-term default)
#   - INFERNIX_PREFILL_NVFP4_A4_TERMS=1 (1-term dynamic NVFP4 A4 dense prefill; =2 for 2-term default)
# Recipe: recipes/experiments/swift-qwen4-35b-a3b-dspark16-32k-1m.toml
set -euo pipefail
_repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export MODEL_DIR="${MODEL_DIR:-${_repo_root}/models/Swift-Qwen4-35B-A3B-NVFP4A16-FastQ-RHT16-Infernix}"
export MODEL="${MODEL:-${MODEL_DIR}/Swift-Qwen4-35B-A3B-NVFP4A16-FastQ-RHT16-Infernix.infernix}"
export NGRAM="${NGRAM:-${MODEL_DIR}/Swift-Qwen4-35B-A3B-NVFP4A16-FastQ-RHT16-Infernix.infernix.ngram}"
exec "${_repo_root}/presets/_qwen4_35b_common.sh" experiments/swift-qwen4-35b-a3b-dspark16-32k-1m "$@"
