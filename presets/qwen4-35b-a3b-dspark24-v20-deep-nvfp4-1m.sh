#!/usr/bin/env bash
# Best Qwen4-35B-A3B preset: NVFP4 FastQ-RHT16 + ALDRISE DSpark-24 v20 Deep NVFP4
# (98K sub-vocab, Deep base + 4-specialist Think/Go/WebPy pool, Adaptive K=10/full depth, single-pass
# two_pass=0, L2-resident markov_vocab=32K, 1M context). This is the global agentic preset.
# Recipe: recipes/qwen4-35b-a3b-dspark24-v20-deep-nvfp4-1m.toml
set -euo pipefail

export INFERNIX_DSPARK_TWO_PASS="${INFERNIX_DSPARK_TWO_PASS:-0}"
export INFERNIX_DSPARK_MARKOV_VOCAB="${INFERNIX_DSPARK_MARKOV_VOCAB:-32768}"

_repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODELS_DIR="${MODELS_DIR:-${_repo_root}/models}"
# 4-specialist pool (INFERNIX_DSPARK_POOL="think=...,go=...,webpy=...") in the preset-equivalent
# config: Go prompt 122.5 -> 162.6 tok/s (+32.7 %), acceptance 58.8 -> 73.8 %, AL 2.57 -> 3.43;
# FNV C++ prompt 163.95 -> 162.2 tok/s (-1.1 %), acceptance 63.4 -> 65.7 %, AL 3.63 -> 3.43.
# The preset enables the pool by default; set an empty INFERNIX_DSPARK_POOL to run Deep only, or
# override the paths explicitly.
_pool_dir="${MODELS_DIR}/Qwen4-35B-A3B-DSpark-Infernix"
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

MODEL_DIR="${MODEL_DIR:-${MODELS_DIR}/Qwen4-35B-A3B-NVFP4-FastQ-RHT16-Infernix}"
MODEL="${MODEL:-${MODEL_DIR}/Qwen4-35B-A3B-NVFP4-FastQ-RHT16-Infernix.infernix}"
NGRAM="${NGRAM:-${MODEL_DIR}/Qwen4-35B-A3B-NVFP4-Infernix.infernix.ngram}"
BINARY="${BINARY:-${_repo_root}/build-native/apps/infernix-serve}"
RECIPE="${RECIPE:-${_repo_root}/recipes/qwen4-35b-a3b-dspark24-v20-deep-nvfp4-1m.toml}"

# The Qwen4 target and all four DSpark drafters stay resident in GB10's unified LPDDR5X pool.
export INFERNIX_EXPERTS_ON_GPU=1
export INFERNIX_DRAFT_EXPERT_PRUNE="${INFERNIX_DRAFT_EXPERT_PRUNE:-0.10}"
export INFERNIX_ADAPTIVE_GAMMA="${INFERNIX_ADAPTIVE_GAMMA:-1}"
export INFERNIX_TIERED_LM_HEAD="${INFERNIX_TIERED_LM_HEAD:-1}"
export INFERNIX_TMP_SCREENED_VERIFY="${INFERNIX_TMP_SCREENED_VERIFY:-0}"
export INFERNIX_PREFILL_MOE_A4_TERMS="${INFERNIX_PREFILL_MOE_A4_TERMS:-1}"
export INFERNIX_PREFILL_NVFP4_A4_TERMS="${INFERNIX_PREFILL_NVFP4_A4_TERMS:-1}"
EXPERT_TAIL_SKIP="${EXPERT_TAIL_SKIP:-0}"

if [[ ! -x "${BINARY}" ]]; then
    echo "presets: missing executable ${BINARY}" >&2
    echo "presets: run ./install.sh from ${_repo_root}" >&2
    exit 1
fi
if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
    exec "${BINARY}" --help
fi
if [[ ! -f "${MODEL}" ]]; then
    echo "presets: missing Qwen4 artifact ${MODEL}" >&2
    echo "presets: run ./install.sh (or set MODEL=...)" >&2
    exit 1
fi
if [[ ! -f "${NGRAM}" ]]; then
    echo "presets: missing Qwen4 n-gram volume ${NGRAM}" >&2
    echo "presets: run ./install.sh (or set NGRAM=...)" >&2
    exit 1
fi
if [[ ! -f "${RECIPE}" ]]; then
    echo "presets: missing recipe ${RECIPE}" >&2
    exit 1
fi

# The recipe names the target/model paths repository-relative; run from the repository root.
cd "${_repo_root}"

args=()
if [[ -n "${HOST:-}" ]]; then args+=(--host "${HOST}"); fi
if [[ -n "${PORT:-}" ]]; then args+=(--port "${PORT}"); fi
if [[ "${EXPERT_TAIL_SKIP}" != "0" ]]; then args+=(--expert-tail-skip "${EXPERT_TAIL_SKIP}"); fi
if [[ "${INFERNIX_TIERED_LM_HEAD}" != "0" ]]; then
    args+=(--fast-path screened-lm-head)
fi

exec "${BINARY}" "${MODEL}" \
    --ngram-volume "${NGRAM}" \
    --config "${RECIPE}" \
    "${args[@]}" \
    "$@"
