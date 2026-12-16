#!/usr/bin/env bash
# Shared DSpark launcher for the Qwen4 global and speed presets. Not meant to be run on its own.
set -euo pipefail

_presets_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
_repo_root="$(cd "${_presets_dir}/.." && pwd)"
_recipe="${1:?usage: <qwen4-35b-a3b dspark preset script> [infernix-serve options...]}"
shift

export INFERNIX_DSPARK_TWO_PASS="${INFERNIX_DSPARK_TWO_PASS:-0}"
export INFERNIX_DSPARK_MARKOV_VOCAB="${INFERNIX_DSPARK_MARKOV_VOCAB:-32768}"

MODELS_DIR="${MODELS_DIR:-${_repo_root}/models}"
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

exec "${_presets_dir}/_qwen4_35b_common.sh" "${_recipe}" "$@"
