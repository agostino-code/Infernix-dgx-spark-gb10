#!/usr/bin/env bash
# Speed-first single-lane Qwen4 preset: the global DSpark24 configuration with greedy decoding
# and DRY disabled. It changes the generation behavior (greedy, no repetition penalty); use the
# global preset when agentic sampling with DRY matters.
# Recipe: recipes/qwen4-35b-a3b-speed-single.toml
set -euo pipefail
exec "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_qwen4_35b_dspark_common.sh" \
    qwen4-35b-a3b-speed-single "$@"
