# Qwen4 Global Preset

The single supported preset is
[`qwen4-35b-a3b-dspark24-v20-deep-nvfp4-1m.sh`](qwen4-35b-a3b-dspark24-v20-deep-nvfp4-1m.sh):
**Qwen4-35B-A3B FastQ-RHT16 + ALDRISE DSpark-24 v20 Deep + the resident 4-specialist
Think/Go/WebPy pool**, 1,048,576-token window, fp8 KV, auto K, n-gram 31, `lm-head-draft`, and the
GB10 decode/prefill defaults. It uses
[`recipes/qwen4-35b-a3b-dspark24-v20-deep-nvfp4-1m.toml`](../recipes/qwen4-35b-a3b-dspark24-v20-deep-nvfp4-1m.toml).

```bash
./install.sh
./presets/qwen4-35b-a3b-dspark24-v20-deep-nvfp4-1m.sh
```

`./install.sh` builds `build-native/apps/infernix-serve` and downloads the Qwen4 target, its n-gram
volume, and the four DSpark24 companions (Deep/Think/Go/WebPy) into `models/`. On this branch the
Qwen4 DSpark pool measured Go +32.7 % tok/s over DFlash2 (acceptance 58.8 → 73.8 %, AL 2.57 → 3.43)
and C++ short-prompt −1.1 %; the pool is enabled by default.

Every script argument is passed through to `infernix-serve`:

```bash
PORT=8000 ./presets/qwen4-35b-a3b-dspark24-v20-deep-nvfp4-1m.sh --reasoning-effort medium
MODELS_DIR=/data/models ./presets/qwen4-35b-a3b-dspark24-v20-deep-nvfp4-1m.sh
```

Set `INFERNIX_DSPARK_POOL=""` to run the Deep drafter only, or override the pool paths explicitly.
The other Qwen4 recipes remain available for manual `infernix-serve --config` use; this is the only
preset launcher kept on Main.

| Variable | Default |
|---|---|
| `MODELS_DIR` | `models/` (repository root) |
| `MODEL_DIR` | `${MODELS_DIR}/Qwen4-35B-A3B-NVFP4-FastQ-RHT16-Infernix` |
| `MODEL` | `${MODEL_DIR}/Qwen4-35B-A3B-NVFP4-FastQ-RHT16-Infernix.infernix` |
| `NGRAM` | `${MODEL_DIR}/Qwen4-35B-A3B-NVFP4-Infernix.infernix.ngram` |
| `BINARY` | `build-native/apps/infernix-serve` |
| `RECIPE` | `recipes/qwen4-35b-a3b-dspark24-v20-deep-nvfp4-1m.toml` |
| `HOST` / `PORT` | the binary's default (`127.0.0.1` / `8080`) |
| `INFERNIX_DSPARK_POOL` | Deep base plus Think/Go/WebPy when their files exist |
| `INFERNIX_DSPARK_TWO_PASS` | `0` |
| `INFERNIX_DSPARK_MARKOV_VOCAB` | `32768` |
| `INFERNIX_DRAFT_EXPERT_PRUNE` | `0.10` |
| `INFERNIX_ADAPTIVE_GAMMA` | `1` |
| `INFERNIX_TIERED_LM_HEAD` | `1` (`--fast-path screened-lm-head`) |
| `INFERNIX_PREFILL_MOE_A4_TERMS` / `INFERNIX_PREFILL_NVFP4_A4_TERMS` | `1` / `1` |
