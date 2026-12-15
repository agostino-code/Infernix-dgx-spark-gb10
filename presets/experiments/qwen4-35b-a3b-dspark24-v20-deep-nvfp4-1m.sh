#!/usr/bin/env bash
# Experiment: Qwen4-35B-A3B NVFP4 FastQ-RHT16 + ALDRISE DSpark-24 v20 Deep NVFP4
# (98K sub-vocab, Adaptive K=10/15, single-pass two_pass=0, L2-resident markov_vocab=32K, 1M context).
# Recipe: recipes/experiments/qwen4-35b-a3b-dspark24-v20-deep-nvfp4-1m.toml
set -euo pipefail
export INFERNIX_DSPARK16_TWO_PASS="${INFERNIX_DSPARK16_TWO_PASS:-0}"
export INFERNIX_DSPARK16_MARKOV_VOCAB="${INFERNIX_DSPARK16_MARKOV_VOCAB:-32768}"
exec "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/_qwen4_35b_common.sh" experiments/qwen4-35b-a3b-dspark24-v20-deep-nvfp4-1m "$@"
