#!/usr/bin/env bash
# Qwen3.8-Flash-Next FastQ-RHT16, qwen3.8-fastq-512k-4lane (recipes/qwen3.8-fastq-512k-4lane.toml): four lanes sharing a 512K-token KV pool, for general mixed serving.
set -euo pipefail
exec "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_qwen3_8_common.sh" qwen3.8-fastq-512k-4lane "$@"
