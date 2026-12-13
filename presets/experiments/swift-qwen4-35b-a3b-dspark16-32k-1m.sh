#!/usr/bin/env bash
# Experiment: Swift-Qwen4-35B-A3B NVFP4A16 FastQ-RHT16 + DSpark16-32K chain + BlockVerification (1M, 1 lane).
# Recipe: recipes/experiments/swift-qwen4-35b-a3b-dspark16-32k-1m.toml
set -euo pipefail
_repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export MODEL_DIR="${MODEL_DIR:-${_repo_root}/models/Swift-Qwen4-35B-A3B-NVFP4A16-FastQ-RHT16-Infernix}"
export MODEL="${MODEL:-${MODEL_DIR}/Swift-Qwen4-35B-A3B-NVFP4A16-FastQ-RHT16-Infernix.infernix}"
export NGRAM="${NGRAM:-${MODEL_DIR}/Swift-Qwen4-35B-A3B-NVFP4A16-FastQ-RHT16-Infernix.infernix.ngram}"
exec "${_repo_root}/presets/_qwen4_35b_common.sh" experiments/swift-qwen4-35b-a3b-dspark16-32k-1m "$@"
