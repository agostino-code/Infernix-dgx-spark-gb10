#!/usr/bin/env bash
# Experiment: Qwen4-35B-A3B NVFP4 FastQ-RHT16 + ALDRISE DSpark-24 v20 Deep NVFP4
# (98K sub-vocab, Deep base + 4-specialist Think/Go/WebPy pool, Adaptive K=10/15, single-pass
# two_pass=0, L2-resident markov_vocab=32K, 1M context). This is the global agentic preset; the
# top-level presets/qwen4-35b-a3b-dspark24-v20-deep-nvfp4-1m.sh wrapper points here.
# Recipe: recipes/experiments/qwen4-35b-a3b-dspark24-v20-deep-nvfp4-1m.toml
set -euo pipefail
export INFERNIX_DSPARK_TWO_PASS="${INFERNIX_DSPARK_TWO_PASS:-0}"
export INFERNIX_DSPARK_MARKOV_VOCAB="${INFERNIX_DSPARK_MARKOV_VOCAB:-32768}"
# 4-specialist pool (INFERNIX_DSPARK_POOL="think=...,go=...,webpy=...") in the preset-equivalent
# config: Go prompt 122.5 -> 162.6 tok/s (+32.7 %), acceptance 58.8 -> 73.8 %, AL 2.57 -> 3.43;
# FNV C++ prompt 163.95 -> 162.2 tok/s (-1.1 %), acceptance 63.4 -> 65.7 %, AL 3.63 -> 3.43.
# Router logs: Go prompt slot 2 (go) -> active slot 1 (think); C++ prompt slot 0 (deep) -> active
# slot 1 (think). The global preset enables the pool by default (Agentic preset, chosen after the
# A/B): Go/WebPy +32.7 %, C++ short -1.1 %; loads four drafters. Set an empty
# INFERNIX_DSPARK_POOL to run Deep only, or override the paths explicitly.
# Fixed K=23 beats fixed K=15 (+13.4 % on FNV), but draft-tokens=auto is as fast as K=23 and has much
# higher acceptance (58.7 % vs 27.8 %); this preset keeps auto.
_repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
_pool_dir="${MODELS_DIR:-${_repo_root}/models}/Qwen4-35B-A3B-DSpark-Infernix"
if [[ -z "${INFERNIX_DSPARK_POOL+x}" ]]; then
    _pool_think="${_pool_dir}/Qwen4-35B-A3B-DSpark24-v20-Think-NVFP4.infernix"
    _pool_go="${_pool_dir}/Qwen4-35B-A3B-DSpark24-v20-Go-NVFP4.infernix"
    _pool_webpy="${_pool_dir}/Qwen4-35B-A3B-DSpark24-v20-WebPy-NVFP4.infernix"
    if [[ -f "${_pool_think}" && -f "${_pool_go}" && -f "${_pool_webpy}" ]]; then
        export INFERNIX_DSPARK_POOL="think=${_pool_think},go=${_pool_go},webpy=${_pool_webpy}"
    else
        echo "presets: 4-specialist pool models missing under ${_pool_dir}; running Deep only (set INFERNIX_DSPARK_POOL to override)" >&2
    fi
fi
exec "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/_qwen4_35b_common.sh" experiments/qwen4-35b-a3b-dspark24-v20-deep-nvfp4-1m "$@"
