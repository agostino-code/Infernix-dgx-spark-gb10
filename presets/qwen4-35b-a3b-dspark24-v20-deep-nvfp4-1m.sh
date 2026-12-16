#!/usr/bin/env bash
# Global Qwen4 preset: Qwen4-35B-A3B FastQ-RHT16 + DSpark24 v20 Deep + 4-specialist pool.
# Recipe: recipes/qwen4-35b-a3b-dspark24-v20-deep-nvfp4-1m.toml
set -euo pipefail
exec "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_qwen4_35b_dspark_common.sh" \
    qwen4-35b-a3b-dspark24-v20-deep-nvfp4-1m "$@"
