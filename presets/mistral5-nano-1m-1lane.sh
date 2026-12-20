#!/usr/bin/env bash
# Mistral 5 Nano (NemoChonk), native 1,048,576-token context, one GB10 lane, greedy MTP K=4.
set -euo pipefail

_preset_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${_preset_dir}/.." && pwd)"
MODEL="${REPO_ROOT}/models/NemoChonk-Nano-95B-A7B-Preview-NVFP4-Infernix/NemoChonk-Nano-95B-A7B-Preview-NVFP4-Infernix.infernix"
BINARY="${BINARY:-${REPO_ROOT}/build-native/apps/infernix-serve}"
RECIPE="${RECIPE:-${REPO_ROOT}/recipes/mistral5-nano-1m-1lane.toml}"

if [[ ! -x "${BINARY}" ]]; then
    echo "preset: missing executable ${BINARY}" >&2
    echo "preset: build it with: ninja -C ${REPO_ROOT}/build-native infernix-serve" >&2
    exit 1
fi
if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
    exec "${BINARY}" --help
fi
if [[ "${RECIPE}" == "${REPO_ROOT}/recipes/mistral5-nano-1m-1lane.toml" && ! -f "${MODEL}" ]]; then
    echo "preset: missing Mistral 5 Nano artifact ${MODEL}" >&2
    echo "preset: set RECIPE to a TOML file whose model key names the artifact" >&2
    exit 1
fi
if [[ ! -f "${RECIPE}" ]]; then
    echo "preset: missing recipe ${RECIPE}" >&2
    exit 1
fi

cd "${REPO_ROOT}"
exec "${BINARY}" --config "${RECIPE}" "$@"
