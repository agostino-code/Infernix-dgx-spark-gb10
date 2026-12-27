#!/usr/bin/env bash
# NemoChonk-Nano-95B-A7B-Preview NVFP4/MXFP4 launcher — native 1M window on a shared CUDA VMM KV pool:
# 4 lanes at the native 1,048,576 max context (`kv-capacity = "auto"`, prefix cache bounded separately
# by INFERNIX_NEMOCHONK_PREFIX_CACHE_MIB, default 16384 MiB on >=64 GiB UMA), 20,480-token prefill
# chunks, Pixtral + Mistral3 patch_merge vision, FP8 KV + indexer, FP16 GDP, INT8 wide residual, and
# native adaptive MTP + SuffixAutomaton n-gram (`--spec dflash2` and `--spec off` override MTP).
# Usage: ./presets/nemochonk-nano.sh [infernix-serve options...]
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODELS_DIR="${MODELS_DIR:-${ROOT}/models}"
MODEL_DIR="${MODEL_DIR:-${MODELS_DIR}/NemoChonk-Nano-95B-A7B-Preview-NVFP4-Infernix}"
MODEL="${MODEL:-${MODEL_DIR}/NemoChonk-Nano-95B-A7B-Preview-NVFP4-Infernix.infernix}"
DRAFT_MODEL="${DRAFT_MODEL:-${MODELS_DIR}/NemoChonk-Nano-95B-A7B-DFlash2-Infernix/NemoChonk-Nano-95B-A7B-DFlash2-Infernix.infernix}"
BINARY="${BINARY:-${ROOT}/build-native/apps/infernix-serve}"
_recipe_explicit="${RECIPE:+1}"
RECIPE="${RECIPE:-${ROOT}/recipes/nemochonk-nano.toml}"

# Qualified GB10 fast-path env defaults (all env-overridable; verified 2026-12-26 on this 1M/4-lane
# recipe: 8/8 Italian probe PASS, 0/60 Han contamination, 4/4 CJK controls, 105.5/173.1/262.5 tok/s
# at d0 c=1/2/4 and 97.6/168.7/254.8 tok/s at d8192 c=1/2/4).
# Set INFERNIX_DRAFT_EXPERT_PRUNE=0 INFERNIX_DECODE_MOE_MASS_CAP=0 INFERNIX_PREFILL_MOE_MASS_CAP=0
# INFERNIX_PREFILL_NVFP4_A4_TERMS=2 INFERNIX_TIERED_LM_HEAD=0 for strictly unpruned exact mode.
export INFERNIX_PREFILL_NVFP4_A4_TERMS="${INFERNIX_PREFILL_NVFP4_A4_TERMS:-1}"
export INFERNIX_PREFILL_MOE_MASS_CAP="${INFERNIX_PREFILL_MOE_MASS_CAP:-0.20}"
export INFERNIX_DECODE_MOE_MASS_CAP="${INFERNIX_DECODE_MOE_MASS_CAP:-0.20}"
export INFERNIX_DRAFT_EXPERT_PRUNE="${INFERNIX_DRAFT_EXPERT_PRUNE:-0.12}"
export INFERNIX_DRAFT_LEAD_EXPERTS="${INFERNIX_DRAFT_LEAD_EXPERTS:-6}"
export INFERNIX_DRAFT_EXPERT_BUDGET="${INFERNIX_DRAFT_EXPERT_BUDGET:-}"
export INFERNIX_TIERED_LM_HEAD="${INFERNIX_TIERED_LM_HEAD:-1}"
export INFERNIX_DFLASH_DRAFT_SHORTLIST="${INFERNIX_DFLASH_DRAFT_SHORTLIST:-65536}"
export INFERNIX_MTP_MOE_TOPK="${INFERNIX_MTP_MOE_TOPK:-6}"
export INFERNIX_MTP_MOE_MASS_CAP="${INFERNIX_MTP_MOE_MASS_CAP:-0.28}"
export INFERNIX_MTP_DRAFT_SHORTLIST="${INFERNIX_MTP_DRAFT_SHORTLIST:-65536}"

if [[ ! -x "${BINARY}" ]]; then
    echo "presets: missing executable ${BINARY}" >&2
    echo "presets: build it first with: ninja -C \"${ROOT}/build-native\" infernix-serve" >&2
    exit 1
fi
if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
    exec "${BINARY}" --help
fi
if [[ ! -f "${MODEL}" ]]; then
    echo "presets: missing model artifact ${MODEL}" >&2
    echo "presets: ${ROOT}/tools/download_models.sh --nemochonk-nano (or set MODEL=/path/to/model.infernix)" >&2
    exit 1
fi
if [[ ! -f "${RECIPE}" ]]; then
    echo "presets: missing recipe ${RECIPE}" >&2
    exit 1
fi

cd "${ROOT}"
_spec_arg=""
_has_draft_arg=0
_expect_spec_val=0
for _arg in "$@"; do
    if [[ "${_expect_spec_val}" -eq 1 ]]; then
        _spec_arg="${_arg}"
        _expect_spec_val=0
        continue
    fi
    case "${_arg}" in
        --spec)          _expect_spec_val=1 ;;
        --spec=*)        _spec_arg="${_arg#--spec=}" ;;
        --draft-model|--draft-model=*) _has_draft_arg=1 ;;
    esac
done

args=()
if [[ -n "${HOST:-}" ]]; then args+=(--host "${HOST}"); fi
if [[ -n "${PORT:-}" ]]; then args+=(--port "${PORT}"); fi

if [[ -z "${_recipe_explicit}" ]]; then
    if [[ "${_spec_arg}" == "off" ]]; then
        args+=(--spec off --draft-model "" --draft-tokens 0 --ngram-draft-tokens 0 --draft-tree-nodes 0)
    elif [[ "${_spec_arg}" == "dflash2" || "${_has_draft_arg}" -eq 1 ]]; then
        if [[ "${_has_draft_arg}" -eq 0 && -f "${DRAFT_MODEL}" ]]; then
            args+=(--spec dflash2 --draft-model "${DRAFT_MODEL}" --draft-tree-nodes auto)
        fi
    fi
fi

exec "${BINARY}" "${MODEL}" --config "${RECIPE}" "${args[@]}" "$@"
