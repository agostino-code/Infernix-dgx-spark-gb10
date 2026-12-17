# Qwen4 Presets

Main ships four Qwen4-35B-A3B presets. All use the public FastQ-RHT16 target (21.2 GiB plus its
n-gram volume) and the companion artifacts installed by [`../install.sh`](../install.sh):

| Preset | Drafter | Decode configuration | llama-benchy (aggregate tg tok/s) |
|---|---|---|---:|
| [`qwen4-35b-a3b-dspark24-v20-deep-nvfp4-1m.sh`](qwen4-35b-a3b-dspark24-v20-deep-nvfp4-1m.sh) | DSpark24-v20 Deep + 4-specialist pool | 1 lane, 1,048,576 window, fp8 KV, auto K, T=1.0, DRY 0.8 | c1 130.9 (112.4 / 137.6 / 142.6) |
| [`qwen4-35b-a3b-speed-single.sh`](qwen4-35b-a3b-speed-single.sh) | DSpark24-v20 Deep + 4-specialist pool | same, but **T=0.6** (never 0) and DRY off | c1 133.3 |
| [`qwen4-35b-a3b-multilane.sh`](qwen4-35b-a3b-multilane.sh) | DFlash2-IncoAI | **8 lanes**, 262,144 per lane, 524,288 KV pool, **fp8 KV**, T=1.0, DRY 0.8, decode-share 0 | c1 155.2 · c2 183.4 · c4 237.6 · c8 304.9–333.6 |
| [`qwen4-35b-a3b-fast.sh`](qwen4-35b-a3b-fast.sh) | DFlash2-IncoAI | **8 lanes**, 262,144 per lane, 524,288 KV pool, fp8 KV, T=1.0, DRY 0.8, decode-share 0.5, n-gram 63, `hc-i8-residual` + `qsa-blk8-pool` fast paths, prefill MoE mass cap 0.10 | c1 134.3 · c2 195.5 · c4 262.6 · c8 319.2 |

`qwen4-35b-a3b-fast.sh` is the upstream fast preset: same lanes and KV plan as `multilane`, plus the
FP8 Hyper-Connection residual and pooled-QSA prefill fast paths and a 63-token n-gram draft cap. It
serves the model id `qwen4-35b-a3b` instead of `Qwen4ExpForCausalLM`.

Sampling is never greedy: every preset runs a temperature inside the supported 0.6–1.0 window. The
speed-first preset used to run `temperature = 0` and measured 146.13 tok/s at c1; at T=0.6 the same
configuration measures 133.3, because non-zero sampling lowers DSpark/ngram draft acceptance. The
three temperatures that are allowed measured 133.3 (T=0.6, 10 runs), 133.9 (T=0.8, 4 runs) and 132.2
(T=1.0, 10 runs) at c1 — identical inside the 11–13 tok/s run deviation — so the preset keeps 0.6,
the closest to greedy, and its only remaining difference from the global preset is DRY off. The
`fast` preset's own 2026-12-15 record (158.4 / 236.8 / 335.2 at c1/2/4) was taken at T=0.0; at its
T=1.0 default it measures 134.3 / 195.5 / 262.6 / 319.2, which is why its earlier figure is not
comparable with the table above.

The multilane choice was measured against the DSpark24 8-lane alternative at the same
262,144/524,288 setting: DSpark reached c8 **234.91** tok/s (c1 112.46, c2 104.87, c4 156.21), so
DFlash2-IncoAI is the concurrency winner. Its KV dtype was re-measured on the current build in five
interleaved repetitions per arm at c8: nvfp4 318.9 ± 13.4 tok/s, fp8 304.9 ± 12.4 — inside run
variance, with fp8 also higher at c1 in the same table (155.2 vs 141.1). fp8 E4M3 KV is therefore the
default because it keeps more precision at no measurable throughput cost; nvfp4 remains a one-flag
alternative (`--kv-dtype nvfp4`) for an artifact that ever reopens the gap.

## Install

```bash
./install.sh
```

The installer builds `build-native/apps/infernix-serve` and downloads the target, its n-gram volume,
the four DSpark24 companions, and the DFlash2-IncoAI companion into `models/`. `./install.sh --check`
verifies every file. Then:

```bash
./presets/qwen4-35b-a3b-dspark24-v20-deep-nvfp4-1m.sh   # global agentic
./presets/qwen4-35b-a3b-speed-single.sh                  # single-lane speed-first (T=0.6, DRY off)
./presets/qwen4-35b-a3b-multilane.sh                     # best concurrency (DFlash2, 8 lanes, fp8 KV)
./presets/qwen4-35b-a3b-fast.sh                          # upstream fast profile (same plan, extra prefill fast paths)
```

Each accepts `infernix-serve` options after the script (for example `--host`, `--port`), and the
environment overrides below. Set `INFERNIX_DSPARK_POOL=""` on the DSpark presets to run Deep only.

Every preset accepts the optional LoRA adapter through the environment: set `LORA` to the
adapter's Hugging Face PEFT folder (or its `adapter_model.safetensors`) and `LORA_SCALE` to
its strength (default `0.8`, the measured minimum for the Multilingual Fix). The shared
launcher then passes `--lora`/`--lora-scale` to `infernix-serve` and turns the tiered/screened
LM head off automatically, because a `lm_head` adapter cannot be combined with the
`--fast-path screened-lm-head` that `INFERNIX_TIERED_LM_HEAD=1` selects:

```bash
hf download LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA peft \
  --local-dir models/Qwen4-35B-A3B-Multilingual-Fix-LoRA
LORA=models/Qwen4-35B-A3B-Multilingual-Fix-LoRA/peft ./presets/qwen4-35b-a3b-dspark24-v20-deep-nvfp4-1m.sh
```

## Benchmark method

The figures above are `llama-benchy` 0.4.0 `tg_throughput` means, server started from the named
preset on the GB10, `pp=2048`, `tg=128`, `depth=0`, `--no-cache`, `--exact-tg`, 3 runs per
concurrency, with the Qwen4 tokenizer-compat tokenizer. The single-lane global row reports three
separate c=1 measurements (112.4 / 137.6 / 142.6, mean 130.9) because single-stream runs scatter by
more than 20%; the speed row pools ten c=1 runs at T=0.6. These are aggregate-server numbers;
per-request decode at c=8 is lower. The measurements were taken on the current target/DSpark/DFlash2
artifacts; no new quality/KL gate was run for the T=0.6/no-DRY or fp8-KV variants.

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
| `INFERNIX_TIERED_LM_HEAD` | `1` (`--fast-path screened-lm-head`; set `0` with `--lora`) |
| `LORA` / `LORA_SCALE` | unset / `0.8` (adapter PEFT folder or safetensors; setting `LORA` disables the tiered LM head) |
| `INFERNIX_PREFILL_MOE_A4_TERMS` / `INFERNIX_PREFILL_NVFP4_A4_TERMS` | `1` / `1` |

The two `_qwen4_35b_*.sh` helpers are internal launcher code, not user-facing presets. The
`qwen3.8`, uncensored, Inkling 2 and experimental preset launchers remain removed from Main — the
Qwen4-35B-A3B `fast` launcher is an upstream Qwen3.8/Qwen4 speed preset that runs its own recipe and
is not one of the three documented here.
