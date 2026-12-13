#!/usr/bin/env bash
# Experiment: Qwen4-35B-A3B NVFP4 FastQ-RHT16 + ALDRISE Q4-DSpark-16 (96K BPE prose extension, tree, ngram=31).
# Recipe: recipes/experiments/qwen4-35b-a3b-dspark16-96k-tree.toml
set -euo pipefail
exec "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/_qwen4_35b_common.sh" experiments/qwen4-35b-a3b-dspark16-96k-tree "$@"
