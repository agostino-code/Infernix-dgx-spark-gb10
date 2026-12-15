#!/usr/bin/env bash
# Global agentic preset: Qwen4-35B-A3B NVFP4 FastQ-RHT16 + ALDRISE DSpark-24 v20 Deep with the
# 4-specialist Think/Go/WebPy pool enabled by default.
# Recipe: recipes/experiments/qwen4-35b-a3b-dspark24-v20-deep-nvfp4-1m.toml
# A/B (greedy, fp8 KV, preset-equivalent): Go +32.7 % tok/s, acceptance 58.8 -> 73.8 %, AL 2.57 -> 3.43;
# C++ FNV short -1.1 % (163.95 -> 162.2 tok/s). The pool loads four drafters.
set -euo pipefail
exec "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/experiments/qwen4-35b-a3b-dspark24-v20-deep-nvfp4-1m.sh" "$@"
