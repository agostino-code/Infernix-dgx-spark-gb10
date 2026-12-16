#!/usr/bin/env bash
# Shared launcher for the Qwen4 presets. Not meant to be run on its own.
set -euo pipefail

_presets_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${_presets_dir}/.." && pwd)"
_recipe="${1:?usage: <qwen4-35b-a3b preset script> [infernix-serve options...]}"
shift

MODELS_DIR="${MODELS_DIR:-${REPO_ROOT}/models}"
MODEL_DIR="${MODEL_DIR:-${MODELS_DIR}/Qwen4-35B-A3B-NVFP4-FastQ-RHT16-Infernix}"
MODEL="${MODEL:-${MODEL_DIR}/Qwen4-35B-A3B-NVFP4-FastQ-RHT16-Infernix.infernix}"
NGRAM="${NGRAM:-${MODEL_DIR}/Qwen4-35B-A3B-NVFP4-Infernix.infernix.ngram}"
BINARY="${BINARY:-${REPO_ROOT}/build-native/apps/infernix-serve}"
RECIPE="${RECIPE:-${REPO_ROOT}/recipes/${_recipe}.toml}"

# The Qwen4 target (and, when used, its drafters) stay in GB10's unified LPDDR5X pool.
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
    echo "presets: run ./install.sh from ${REPO_ROOT}" >&2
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

# The recipes name the target/model paths repository-relative; run from the repository root.
cd "${REPO_ROOT}"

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
