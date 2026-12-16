#!/usr/bin/env bash
# Best measured Qwen4 multilane configuration: DFlash2-IncoAI, 8 lanes, 262144-token context per
# lane, 524288-token shared KV pool, nvfp4 KV, aggregate-serving decode share off.
# Recipe: recipes/qwen4-35b-a3b-multilane.toml
set -euo pipefail
exec "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_qwen4_35b_common.sh" \
    qwen4-35b-a3b-multilane "$@"
