#!/usr/bin/env bash
# Speed-first single-lane Qwen4 preset: the global DSpark24 configuration with DRY disabled and
# temperature 0.6 (the low end of the supported 0.6..1.0 window; never 0). It changes the
# generation behavior (no repetition penalty, less sampling randomness); use the global preset
# when agentic sampling with DRY matters.
# Recipe: recipes/qwen4-35b-a3b-speed-single.toml
set -euo pipefail
exec "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_qwen4_35b_dspark_common.sh" \
    qwen4-35b-a3b-speed-single "$@"
