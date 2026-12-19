#!/usr/bin/env bash
# Download the Infernix model artifacts this fork serves into models/ (or --dest).
#
#   ./tools/download_models.sh                 # every model (Qwen3.8 FastQ, Qwen4-35B-A3B + DFlash2 drafters, Qwen3.8-Flash-Next uncensored, Inkling 2 Mini + drafter)
#   ./tools/download_models.sh --qwen          # Qwen3.8-Flash-Next FastQ-RHT16 and its n-gram volume
#   ./tools/download_models.sh --qwen4         # Qwen4-35B-A3B NVFP4 FastQ-RHT16, its n-gram volume, and the DFlash2-IncoAI and DFlash2-Infernix drafters
#   ./tools/download_models.sh --qwen38fn-uncensored    # Qwen3.8-Flash-Next uncensored (Huihui) and the shared n-gram volume
#   ./tools/download_models.sh --inkling2      # Inkling 2 Mini and its DFlash2 drafter
#   ./tools/download_models.sh --all           # Qwen3.8 + Qwen4 best set + Inkling 2
#   ./tools/download_models.sh --check         # verify what is present (names and sizes); download nothing
#   DEST=/data/models ./tools/download_models.sh --qwen4
#
# Environment:
#   DEST              destination directory (default: <repo>/models)
#   HF_HUB_DISABLE_XET=1   use plain HTTPS: set it if the xet transfer stalls or its cache is not writable
#   HF_TOKEN          forwarded to `hf` for a gated/private copy
#
# The repositories are public; nothing is downloaded twice (`hf` resumes an interrupted file).
# `./install.sh` is the one-command entry point (build + this download + verification).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="${DEST:-${REPO_ROOT}/models}"
WANT_QWEN=0
WANT_QWEN4=1
WANT_QWEN38FN_UNCENSORED=1
WANT_INKLING2=1
CHECK=0

usage() { awk 'NR>1 { if ($0 ~ /^#/) { sub(/^# ?/, ""); print } else exit }' "$0"; }

while [[ $# -gt 0 ]]; do
    case "$1" in
        --qwen)        WANT_QWEN=1; WANT_QWEN4=0; WANT_QWEN38FN_UNCENSORED=0; WANT_INKLING2=0; shift ;;
        --qwen4)       WANT_QWEN=0; WANT_QWEN4=1; WANT_QWEN38FN_UNCENSORED=0; WANT_INKLING2=0; shift ;;
        --qwen38fn-uncensored)  WANT_QWEN=0; WANT_QWEN4=0; WANT_QWEN38FN_UNCENSORED=1; WANT_INKLING2=0; shift ;;
        --inkling2)    WANT_QWEN=0; WANT_QWEN4=0; WANT_QWEN38FN_UNCENSORED=0; WANT_INKLING2=1; shift ;;
        --all)         WANT_QWEN=1; WANT_QWEN4=1; WANT_QWEN38FN_UNCENSORED=1; WANT_INKLING2=1; shift ;;
        --check)     CHECK=1; shift ;;
        --dest)      DEST="${2:?--dest needs a directory}"; shift 2 ;;
        -h|--help)   usage; exit 0 ;;
        *) echo "download_models: unknown argument '$1' (try --help)" >&2; exit 2 ;;
    esac
done

QWEN_REPO="eugene-kamenev/Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix-FastQ"
QWEN4_REPO="eugene-kamenev/Qwen4-35B-A3B-NVFP4-FastQ-RHT16-Infernix"
QWEN4_DFLASH2_REPO="agostino-code/Qwen4-35B-A3B-DFlash2-IncoAI-Infernix"
QWEN4_DFLASH2_BASE_REPO="eugene-kamenev/Qwen4-35B-A3B-Dflash2-Infernix"
QWEN4_LORA_REPO="LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA"
QWEN38FN_UNCENSORED_REPO="wallawalla47/Huihui-Qwen3.8-Flash-Next-abliterated-FP4-Local-Infernix"
INKLING_REPO="wallawalla47/Inkling-2-Mini-Infernix"
QWEN_DIR="$DEST/Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix-FastQ-Infernix"
QWEN4_DIR="$DEST/Qwen4-35B-A3B-NVFP4-FastQ-RHT16-Infernix"
DFLASH2_DIR="$DEST/Qwen4-35B-A3B-Dflash2-IncoAI-Infernix"
DFLASH2_BASE_DIR="$DEST/Qwen4-35B-A3B-Dflash2-Infernix"
LORA_DIR="$DEST/Qwen4-35B-A3B-Multilingual-Fix-LoRA"
QWEN38FN_UNCENSORED_DIR="$DEST/Huihui-Qwen3.8-Flash-Next-abliterated-FP4-Local-Infernix"
INKLING_DIR="$DEST/Inkling-2-Mini-Infernix"

check_file() { # path expected-bytes label
    local path=$1 expected=$2 label=$3
    if [[ ! -f "$path" ]]; then
        echo "MISSING  $label ($path)" >&2
        return 1
    fi
    local got
    got=$(stat -c%s "$path")
    if [[ -n "$expected" && "$got" -ne "$expected" ]]; then
        echo "SIZE     $label: $got bytes, expected $expected" >&2
        return 1
    fi
    printf 'OK       %-55s %s bytes\n' "$label" "$got"
}

check_qwen() {
    local ok=0
    check_file "$QWEN_DIR/Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix-FastQ-RHT16.infernix" 32000000000 "Qwen FastQ-RHT16 shard 0" || ok=1
    check_file "$QWEN_DIR/Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix-FastQ-RHT16.infernix.part-0001" 32000000000 "Qwen FastQ-RHT16 shard 1" || ok=1
    check_file "$QWEN_DIR/Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix-FastQ-RHT16.infernix.part-0002" 11161672960 "Qwen FastQ-RHT16 shard 2" || ok=1
    check_file "$QWEN_DIR/Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix-FastQ-RHT16.infernix.conversion.json" 856337 "Qwen FastQ-RHT16 conversion report" || ok=1
    check_file "$QWEN_DIR/Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix.ngram" 29127258112 "Qwen n-gram volume (shared)" || ok=1
    return $ok
}

check_qwen4() {
    local ok=0
    check_file "$QWEN4_DIR/Qwen4-35B-A3B-NVFP4-FastQ-RHT16-Infernix.infernix" 22827107584 "Qwen4-35B-A3B target artifact" || ok=1
    check_file "$QWEN4_DIR/Qwen4-35B-A3B-NVFP4-Infernix.infernix.ngram" 20480462848 "Qwen4-35B-A3B n-gram volume" || ok=1
    check_file "$QWEN4_DIR/Qwen4-35B-A3B-NVFP4-FastQ-RHT16-Infernix.infernix.conversion.json" 645576 "Qwen4-35B-A3B conversion report" || ok=1
    check_file "$DFLASH2_DIR/Qwen4-35B-A3B-DFlash2-IncoAI-Infernix.infernix" 549501440 "Qwen4 DFlash2-IncoAI drafter" || ok=1
    check_file "$DFLASH2_BASE_DIR/Qwen4-35B-A3B-DFlash2-Infernix.infernix" 549497344 "Qwen4 DFlash2-Infernix drafter" || ok=1
    return $ok
}

# The Multilingual-Fix LoRA the Qwen4 presets apply by default (lm_head adapter, ~23 MiB). Kept out
# of check_qwen4 so a missing adapter never re-triggers the multi-gigabyte model download.
check_lora() {
    local ok=0
    check_file "$LORA_DIR/peft/adapter_config.json" "" "Qwen4 Multilingual-Fix LoRA config" || ok=1
    check_file "$LORA_DIR/peft/adapter_model.safetensors" "" "Qwen4 Multilingual-Fix LoRA weights" || ok=1
    return $ok
}

check_qwen38fn_uncensored() {
    local ok=0
    check_file "$QWEN38FN_UNCENSORED_DIR/Huihui-Qwen3.8-Flash-Next-abliterated-FP4-Local-Infernix-00001-of-00003.infernix" 32000000000 "Uncensored Flash-Next shard 0" || ok=1
    check_file "$QWEN38FN_UNCENSORED_DIR/Huihui-Qwen3.8-Flash-Next-abliterated-FP4-Local-Infernix-00002-of-00003.infernix" 32000000000 "Uncensored Flash-Next shard 1" || ok=1
    check_file "$QWEN38FN_UNCENSORED_DIR/Huihui-Qwen3.8-Flash-Next-abliterated-FP4-Local-Infernix-00003-of-00003.infernix" 13375558912 "Uncensored Flash-Next shard 2" || ok=1
    check_file "$QWEN38FN_UNCENSORED_DIR/Huihui-Qwen3.8-Flash-Next-abliterated-FP4-Local-Infernix-00001-of-00003.infernix.conversion.json" 945710 "Uncensored Flash-Next conversion report" || ok=1
    check_file "$QWEN_DIR/Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix.ngram" 29127258112 "Qwen n-gram volume (shared)" || ok=1
    return $ok
}

check_inkling2() {
    local ok=0
    check_file "$INKLING_DIR/Inkling-2-Mini-Infernix.infernix" 20287047912 "Inkling 2 Mini" || ok=1
    check_file "$INKLING_DIR/drafter/Inkling-2-Mini-DFlash2-NVFP4-MLP-Infernix.infernix" 515118080 "Inkling 2 Mini DFlash2 drafter" || ok=1
    return $ok
}

if [[ $CHECK -eq 1 ]]; then
    status=0
    if [[ $WANT_QWEN -eq 1 ]]; then check_qwen || status=1; fi
    if [[ $WANT_QWEN4 -eq 1 ]]; then check_qwen4 || status=1; check_lora || status=1; fi
    if [[ $WANT_QWEN38FN_UNCENSORED -eq 1 ]]; then check_qwen38fn_uncensored || status=1; fi
    if [[ $WANT_INKLING2 -eq 1 ]]; then check_inkling2 || status=1; fi
    exit $status
fi

command -v hf >/dev/null 2>&1 || {
    echo "download_models: the 'hf' CLI is required (python3 -m pip install huggingface_hub)" >&2
    exit 1
}
mkdir -p "$DEST"

ensure_ngram() {
    [[ -f "$QWEN_DIR/Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix.ngram" ]] && return 0
    mkdir -p "$QWEN_DIR"
    echo "== shared n-gram volume -> $QWEN_DIR"
    hf download "$QWEN_REPO" Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix.ngram --local-dir "$QWEN_DIR"
}

ensure_lora() {
    check_lora >/dev/null 2>&1 && return 0
    mkdir -p "$LORA_DIR"
    echo "== $QWEN4_LORA_REPO -> $LORA_DIR"
    hf download "$QWEN4_LORA_REPO" peft --local-dir "$LORA_DIR"
}

if [[ $WANT_QWEN -eq 1 ]]; then
    if check_qwen >/dev/null 2>&1; then
        echo "== Qwen3.8 models already present in $QWEN_DIR"
    else
        echo "== $QWEN_REPO -> $QWEN_DIR"
        hf download "$QWEN_REPO" --local-dir "$QWEN_DIR"
        ensure_ngram
    fi
fi
if [[ $WANT_QWEN4 -eq 1 ]]; then
    if check_qwen4 >/dev/null 2>&1; then
        echo "== Qwen4 models already present in $QWEN4_DIR, $DFLASH2_DIR and $DFLASH2_BASE_DIR"
    else
        echo "== $QWEN4_REPO -> $QWEN4_DIR"
        hf download "$QWEN4_REPO" --local-dir "$QWEN4_DIR"
        echo "== $QWEN4_DFLASH2_REPO -> $DFLASH2_DIR"
        hf download "$QWEN4_DFLASH2_REPO" --local-dir "$DFLASH2_DIR"
        echo "== $QWEN4_DFLASH2_BASE_REPO -> $DFLASH2_BASE_DIR"
        hf download "$QWEN4_DFLASH2_BASE_REPO" --local-dir "$DFLASH2_BASE_DIR"
    fi
    ensure_lora
fi
if [[ $WANT_QWEN38FN_UNCENSORED -eq 1 ]]; then
    if check_qwen38fn_uncensored >/dev/null 2>&1; then
        echo "== uncensored Flash-Next already present in $QWEN38FN_UNCENSORED_DIR"
    else
        echo "== $QWEN38FN_UNCENSORED_REPO -> $QWEN38FN_UNCENSORED_DIR"
        hf download "$QWEN38FN_UNCENSORED_REPO" --local-dir "$QWEN38FN_UNCENSORED_DIR"
        ensure_ngram
    fi
fi
if [[ $WANT_INKLING2 -eq 1 ]]; then
    if check_inkling2 >/dev/null 2>&1; then
        echo "== Inkling 2 Mini already present in $INKLING_DIR"
    else
        echo "== $INKLING_REPO -> $INKLING_DIR"
        hf download "$INKLING_REPO" --local-dir "$INKLING_DIR"
    fi
fi

echo
status=0
if [[ $WANT_QWEN -eq 1 ]]; then check_qwen || status=1; fi
if [[ $WANT_QWEN4 -eq 1 ]]; then check_qwen4 || status=1; check_lora || status=1; fi
if [[ $WANT_QWEN38FN_UNCENSORED -eq 1 ]]; then check_qwen38fn_uncensored || status=1; fi
if [[ $WANT_INKLING2 -eq 1 ]]; then check_inkling2 || status=1; fi
exit $status
