# Qwen4 Presets

Main ships three Qwen4-35B-A3B presets. All use the public FastQ-RHT16 target (21.2 GiB plus its
n-gram volume) and the companion artifacts installed by [`../install.sh`](../install.sh):

| Preset | Drafter | Decode configuration | llama-benchy (aggregate tg tok/s) |
|---|---|---|---:|
| [`qwen4-35b-a3b-dspark24-v20-deep-nvfp4-1m.sh`](qwen4-35b-a3b-dspark24-v20-deep-nvfp4-1m.sh) | DSpark24-v20 Deep + 4-specialist pool | 1 lane, 1,048,576 window, fp8 KV, auto K, T=1.0, DRY 0.8 | c1 **130.27** |
| [`qwen4-35b-a3b-speed-single.sh`](qwen4-35b-a3b-speed-single.sh) | DSpark24-v20 Deep + 4-specialist pool | same, but **greedy (T=0) and DRY off** | c1 **146.13** (+12.2% vs global) |
| [`qwen4-35b-a3b-multilane.sh`](qwen4-35b-a3b-multilane.sh) | DFlash2-IncoAI | **8 lanes**, 262,144 per lane, 524,288 KV pool, **nvfp4 KV**, T=1.0, DRY 0.8, decode-share 0 | c1 **120.66** · c2 **174.98** · c4 **239.14** · c8 **278.70** |

The multilane choice was measured against the DSpark24 8-lane alternative at the same
262,144/524,288 setting: DSpark reached c8 **234.91** tok/s (c1 112.46, c2 104.87, c4 156.21),
so DFlash2-IncoAI is the concurrency winner. DFlash2's nvfp4 KV is lossy; a one-run fp8 screen
reached c8 267.56 but was lower than nvfp4 at c4/c8. For single-stream quality-sensitive work use
the global preset; the speed preset trades sampling behavior for decode speed (greedy, no DRY),
and the multilane preset trades KV precision for aggregate throughput.

## Install

```bash
./install.sh
```

The installer builds `build-native/apps/infernix-serve` and downloads the target, its n-gram volume,
the four DSpark24 companions, and the DFlash2-IncoAI companion into `models/`. `./install.sh --check`
verifies every file. Then:

```bash
./presets/qwen4-35b-a3b-dspark24-v20-deep-nvfp4-1m.sh   # global agentic
./presets/qwen4-35b-a3b-speed-single.sh                  # single-lane speed-first (greedy, DRY off)
./presets/qwen4-35b-a3b-multilane.sh                     # best concurrency (DFlash2, 8 lanes, nvfp4 KV)
```

Each accepts `infernix-serve` options after the script (for example `--host`, `--port`), and the
environment overrides below. Set `INFERNIX_DSPARK_POOL=""` on the DSpark presets to run Deep only.

## Benchmark method

The figures above are `llama-benchy` 0.4.0 `tg_throughput` means, server started from the named
preset on the GB10, `pp=2048`, `tg=128`, `depth=0`, `--no-cache`, `--exact-tg`, 3 runs per
concurrency, with the Qwen4 tokenizer-compat tokenizer. The single-lane speed and global rows use
three runs at c=1. These are aggregate-server numbers; per-request decode at c=8 is lower. The
measurements were taken on the current target/DSpark/DFlash2 artifacts; no new quality/KL gate was
run for the greedy/no-DRY or nvfp4-KV variants.

## Environment

| Variable | Default |
|---|---|
| `MODELS_DIR` | `models/` (repository root) |
| `MODEL_DIR` | `${MODELS_DIR}/Qwen4-35B-A3B-NVFP4-FastQ-RHT16-Infernix` |
| `MODEL` | `${MODEL_DIR}/Qwen4-35B-A3B-NVFP4-FastQ-RHT16-Infernix.infernix` |
| `NGRAM` | `${MODEL_DIR}/Qwen4-35B-A3B-NVFP4-Infernix.infernix.ngram` |
| `BINARY` | `build-native/apps/infernix-serve` |
| `RECIPE` | the preset's `recipes/<name>.toml` |
| `HOST` / `PORT` | the binary's default (`127.0.0.1` / `8080`) |
| `INFERNIX_DSPARK_POOL` | Deep base plus Think/Go/WebPy when their files exist (DSpark presets) |
| `INFERNIX_DSPARK_TWO_PASS` | `0` (DSpark presets) |
| `INFERNIX_DSPARK_MARKOV_VOCAB` | `32768` (DSpark presets) |
| `INFERNIX_DRAFT_EXPERT_PRUNE` | `0.10` |
| `INFERNIX_ADAPTIVE_GAMMA` | `1` |
| `INFERNIX_TIERED_LM_HEAD` | `1` (`--fast-path screened-lm-head`) |
| `INFERNIX_PREFILL_MOE_A4_TERMS` / `INFERNIX_PREFILL_NVFP4_A4_TERMS` | `1` / `1` |

The two `_qwen4_35b_*.sh` helpers are internal launcher code, not user-facing presets. The
`qwen3.8`, uncensored, Inkling 2 and experimental preset launchers remain removed from Main.
