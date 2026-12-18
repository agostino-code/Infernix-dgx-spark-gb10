#!/usr/bin/env bash
# Single-lane global Qwen4 preset with the DFlash2-Infernix drafter: Qwen4-35B-A3B FastQ-RHT16,
# 1M context, fp8 KV, T=1.0, DRY 0.8, ngram 31, lm-head draft.
# Recipe: recipes/qwen4-35b-a3b-dflash2-infernix.toml
set -euo pipefail
exec "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_qwen4_35b_common.sh" \
    qwen4-35b-a3b-dflash2-infernix "$@"
