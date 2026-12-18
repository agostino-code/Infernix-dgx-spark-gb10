#!/usr/bin/env bash
# Infernix one-command install for the Qwen4-35B-A3B presets (DFlash2 single-lane and multilane).
#
#   ./install.sh                 # build infernix-serve and download Qwen4 target + DFlash2 drafters
#   ./install.sh --models-only   # download/verify only
#   ./install.sh --build-only    # build infernix-serve only
#   ./install.sh --check         # verify the binary and all required artifacts, then exit
#   ./install.sh --dest DIR      # download into DIR (default: <repo>/models)
#   ./install.sh --jobs N        # parallel build jobs (default: nproc)
#
# The download is public; `hf` from huggingface_hub is required. HF_HUB_DISABLE_XET defaults to 1
# here for reliable HTTPS transfers; export HF_HUB_DISABLE_XET=0 to use xet when available.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${BUILD_DIR:-${REPO_ROOT}/build-native}"
BINARY="${BINARY:-${BUILD_DIR}/apps/infernix-serve}"
MODELS_DIR="${MODELS_DIR:-${REPO_ROOT}/models}"
JOBS="${JOBS:-$(nproc)}"
DO_BUILD=1
DO_MODELS=1
CHECK=0
export HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}"

usage() { awk 'NR>1 { if ($0 ~ /^#/) { sub(/^# ?/, ""); print } else exit }' "$0"; }

while [[ $# -gt 0 ]]; do
    case "$1" in
        --models-only) DO_BUILD=0; shift ;;
        --build-only)  DO_MODELS=0; shift ;;
        --check)       CHECK=1; shift ;;
        --dest)        MODELS_DIR="${2:?--dest needs a directory}"; shift 2 ;;
        --jobs)        JOBS="${2:?--jobs needs a number}"; shift 2 ;;
        -h|--help)     usage; exit 0 ;;
        *) echo "install: unknown argument '$1' (try --help)" >&2; exit 2 ;;
    esac
done

if [[ "${MODELS_DIR}" != /* ]]; then
    MODELS_DIR="${PWD}/${MODELS_DIR}"
fi

build() {
    command -v cmake >/dev/null 2>&1 || {
        echo "install: cmake is required (see README.md prerequisites)" >&2
        return 1
    }
    command -v ninja >/dev/null 2>&1 || {
        echo "install: ninja is required (see README.md prerequisites)" >&2
        return 1
    }
    command -v nvcc >/dev/null 2>&1 || {
        echo "install: nvcc (CUDA 13) is required; see README.md prerequisites" >&2
        return 1
    }
    echo "== configure ${BUILD_DIR}"
    cmake -S "${REPO_ROOT}" -B "${BUILD_DIR}" -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_CUDA_ARCHITECTURES=121a
    echo "== build infernix-serve"
    cmake --build "${BUILD_DIR}" --target infernix-serve -j "${JOBS}"
}

download_models() {
    if bash "${REPO_ROOT}/tools/download_models.sh" --qwen4 --check --dest "${MODELS_DIR}" >/dev/null 2>&1; then
        echo "== Qwen4 models already present in ${MODELS_DIR}"
        return 0
    fi
    command -v hf >/dev/null 2>&1 || {
        echo "install: the 'hf' CLI is required (python3 -m pip install huggingface_hub)" >&2
        return 1
    }
    bash "${REPO_ROOT}/tools/download_models.sh" --qwen4 --dest "${MODELS_DIR}"
}

verify() {
    local ok=0
    if [[ ! -x "${BINARY}" ]]; then
        echo "MISSING  build-native/apps/infernix-serve (run ./install.sh)" >&2
        ok=1
    fi
    bash "${REPO_ROOT}/tools/download_models.sh" --qwen4 --check --dest "${MODELS_DIR}" || ok=1
    return "${ok}"
}

if [[ "${CHECK}" -eq 1 ]]; then
    verify
    exit $?
fi

if [[ "${DO_BUILD}" -eq 1 ]]; then
    build
fi
if [[ "${DO_MODELS}" -eq 1 ]]; then
    download_models
fi

echo
status=0
if [[ "${DO_BUILD}" -eq 1 && ! -x "${BINARY}" ]]; then
    echo "ERROR: ${BINARY} was not produced" >&2
    status=1
fi
if [[ "${DO_MODELS}" -eq 1 ]]; then
    bash "${REPO_ROOT}/tools/download_models.sh" --qwen4 --check --dest "${MODELS_DIR}" || status=1
fi
if [[ "${status}" -ne 0 ]]; then
    exit "${status}"
fi
if [[ "${DO_BUILD}" -eq 1 && "${DO_MODELS}" -eq 0 ]]; then
    echo "Build complete: ${BINARY}"
elif [[ "${DO_BUILD}" -eq 0 && "${DO_MODELS}" -eq 1 ]]; then
    echo "Models ready in ${MODELS_DIR}"
else
    echo "Install complete."
    if [[ "${MODELS_DIR}" == "${REPO_ROOT}/models" ]]; then
        echo "Start: ${REPO_ROOT}/presets/qwen4-35b-a3b-global.sh"
        echo "Start (DFlash2-Infernix): ${REPO_ROOT}/presets/qwen4-35b-a3b-dflash2-infernix.sh"
    else
        echo "Start: MODELS_DIR=${MODELS_DIR} ${REPO_ROOT}/presets/qwen4-35b-a3b-global.sh"
        echo "Start (DFlash2-Infernix): MODELS_DIR=${MODELS_DIR} ${REPO_ROOT}/presets/qwen4-35b-a3b-dflash2-infernix.sh"
    fi
fi
