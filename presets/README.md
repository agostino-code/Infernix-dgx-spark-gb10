# Qwen4 Presets

For Mistral 5 Nano / NemoChonk on GB10, see the [native 1M-context, single-lane preset](#mistral-5-nano).
Unlike the Qwen4 launchers, that preset uses a standalone recipe whose `model` key names the local
artifact; set `RECIPE` to use a different model/configuration.

Main ships five Qwen4-35B-A3B presets. All use the public FastQ-RHT16 target (21.2 GiB plus its
n-gram volume) and a DFlash2 companion installed by [`../install.sh`](../install.sh):

| Preset | Drafter | Decode configuration | llama-benchy (aggregate tg tok/s) |
|---|---|---|---:|
| [`qwen4-35b-a3b-global.sh`](qwen4-35b-a3b-global.sh) | DFlash2-IncoAI | 1 lane, 1,048,576 window, fp8 KV, T=1.0, DRY 0.8, n-gram 31, chunk 8192 | c1 113.7–123.0 (two blocks) |
| [`qwen4-35b-a3b-dflash2-infernix.sh`](qwen4-35b-a3b-dflash2-infernix.sh) | DFlash2-Infernix | same as `global` (T=1.0, DRY 0.8), with the DFlash2-Infernix drafter | c1 120.1 (one block) |
| [`qwen4-35b-a3b-speed-single.sh`](qwen4-35b-a3b-speed-single.sh) | DFlash2-IncoAI | same, but **T=0.6** (never 0) and DRY off | c1 115.5–136.6 (two blocks) |
| [`qwen4-35b-a3b-multilane.sh`](qwen4-35b-a3b-multilane.sh) | DFlash2-IncoAI | **8 lanes**, 262,144 per lane, 524,288 KV pool, **fp8 KV**, T=1.0, DRY 0.8, decode-share 0 | c1 116.3 · c2 165.7 · c4 200.0 · c8 259.7 |
| [`qwen4-35b-a3b-fast.sh`](qwen4-35b-a3b-fast.sh) | DFlash2-IncoAI | **8 lanes**, 262,144 per lane, 524,288 KV pool, fp8 KV, T=1.0, DRY 0.8, decode-share 0.5, n-gram 63, `hc-i8-residual` + `qsa-blk8-pool` fast paths, prefill MoE mass cap 0.10 | c1 115.4 · c2 175.3 · c4 227.4 · c8 295.3 |

`qwen4-35b-a3b-fast.sh` is the upstream fast profile: same lanes and KV plan as `multilane`, plus
the FP8 Hyper-Connection residual and pooled-QSA prefill fast paths and a 63-token n-gram draft
cap. It serves the model id `qwen4-35b-a3b` instead of `Qwen4ExpForCausalLM`.

Sampling is never greedy: every preset runs a temperature inside the supported 0.6–1.0 window.
The speed-first preset uses T=0.6 with DRY off; the global preset uses T=1.0 with DRY 0.8. The
Qwen4 DSpark presets were retired; main now runs DFlash2 for both the single-lane and the
multilane profiles. `qwen4-35b-a3b-dflash2-infernix.sh` is the single-lane global profile with
the DFlash2-Infernix drafter instead of DFlash2-IncoAI, for short-context A/Bs and as an
alternative drafter.

The multilane and fast profiles are the two DFlash2 concurrency choices: `multilane` keeps
`decode-share=0` and no extra prefill fast paths; `fast` uses `decode-share=0.5`, n-gram 63,
4,096-token prefill chunks and the additional HC/QSA prefill routes. The `fast` profile is the
higher-throughput choice at c2/c4/c8; `multilane` is the conservative alternative.

## Install

```bash
./install.sh
```

The installer builds `build-native/apps/infernix-serve` and downloads the target, its n-gram volume,
and both DFlash2 companions into `models/`. `./install.sh --check` verifies every file. Then:

```bash
./presets/qwen4-35b-a3b-global.sh       # global single-lane (T=1.0, DRY 0.8)
./presets/qwen4-35b-a3b-dflash2-infernix.sh # global single-lane with DFlash2-Infernix
./presets/qwen4-35b-a3b-speed-single.sh # single-lane speed-first (T=0.6, DRY off)
./presets/qwen4-35b-a3b-multilane.sh    # 8-lane conservative DFlash2 profile
./presets/qwen4-35b-a3b-fast.sh         # 8-lane higher-throughput profile
```

Each accepts `infernix-serve` options after the script (for example `--host`, `--port`), and the
environment overrides below.

Every preset applies the Multilingual-Fix LoRA adapter **by default**: `./install.sh` (through
`tools/download_models.sh --qwen4`) downloads it into `models/`, and the shared launcher passes
`--lora`/`--lora-scale` to `infernix-serve` (`LORA_SCALE` defaults to `0.8`, the measured minimum
for the Multilingual Fix) and turns the tiered/screened LM head off automatically, because a
`lm_head` adapter cannot be combined with the `--fast-path screened-lm-head` that
`INFERNIX_TIERED_LM_HEAD=1` selects. Opt out with `LORA=` (empty), or point `LORA` at a different
adapter (its PEFT folder or `adapter_model.safetensors`):

```bash
./presets/qwen4-35b-a3b-global.sh                            # Multilingual-Fix LoRA on (default)
LORA= ./presets/qwen4-35b-a3b-global.sh                      # opt out: run without the adapter
LORA=models/other/peft ./presets/qwen4-35b-a3b-global.sh     # a different adapter
```

## Benchmark method

The figures above are `llama-benchy` 0.4.1-dev `tg_throughput` means on the current GB10 build, with
the server started from the named preset, `pp=2048`, `tg=128`, `depth=0`, `--no-cache`,
`--exact-tg`, 3 runs per concurrency and the Qwen4 tokenizer-compat tokenizer. Single-stream runs
scatter by up to about 15%, so the single-lane rows are the range of two 3-run blocks; the
multilane/fast rows are one 3-run block each. These are aggregate-server numbers; per-request decode
at c=8 is lower. No new quality/KL gate was run for the T=0.6/no-DRY or fp8-KV variants.

## Environment

| Variable | Default |
|---|---|---|
| `MODELS_DIR` | `models/` (repository root) |
| `MODEL_DIR` | `${MODELS_DIR}/Qwen4-35B-A3B-NVFP4-FastQ-RHT16-Infernix` |
| `MODEL` | `${MODEL_DIR}/Qwen4-35B-A3B-NVFP4-FastQ-RHT16-Infernix.infernix` |
| `NGRAM` | `${MODEL_DIR}/Qwen4-35B-A3B-NVFP4-Infernix.infernix.ngram` |
| `BINARY` | `build-native/apps/infernix-serve` |
| `RECIPE` | the preset's `recipes/<name>.toml` |
| `HOST` / `PORT` | the binary's default (`127.0.0.1` / `8080`) |
| `INFERNIX_DRAFT_EXPERT_PRUNE` | `0.10` |
| `INFERNIX_ADAPTIVE_GAMMA` | `1` |
| `INFERNIX_TIERED_LM_HEAD` | `1` (`--fast-path screened-lm-head`; set `0` with `--lora`) |
| `LORA` / `LORA_SCALE` | unset / `0.8` (adapter PEFT folder or safetensors; setting `LORA` disables the tiered LM head) |
| `INFERNIX_PREFILL_MOE_A4_TERMS` / `INFERNIX_PREFILL_NVFP4_A4_TERMS` | `1` / `1` |

The `_qwen4_35b_common.sh` helper is internal launcher code, not a user-facing preset. The
`qwen3.8`, uncensored, Inkling 2 and experimental preset launchers remain removed from Main;
`qwen4-35b-a3b-fast.sh` runs the upstream Qwen3.8/Qwen4 speed recipe.

## Mistral 5 Nano

[`mistral5-nano-1m-1lane.sh`](mistral5-nano-1m-1lane.sh) starts the local
`NemoChonk-Nano-95B-A7B-Preview-NVFP4-Infernix` artifact with a native 1,048,576-token request
window, one lane, 16,384-token prefill chunks and greedy MTP K=4. Greedy is explicit because the
current NemoChonk MTP path only runs for temperature zero; a request that overrides sampling falls
back to ordinary decode. K=4 is the fastest fixed draft measured on the local artifact. Image input
is not supported by this Engine route yet.

```bash
./presets/mistral5-nano-1m-1lane.sh --plan
./presets/mistral5-nano-1m-1lane.sh
```

The recipe targets
`models/NemoChonk-Nano-95B-A7B-Preview-NVFP4-Infernix/NemoChonk-Nano-95B-A7B-Preview-NVFP4-Infernix.infernix`.
Override `BINARY` or `RECIPE` in the environment; custom recipes must include their `model` path.
On the idle GB10 used for validation, `--plan` reports 51.7 GiB weights, 11.3 GiB lane state,
3.19 GiB workspace, and 74.2 GiB total required including the 8 GiB OS reserve; 32.2 GiB remained
in the unified pool. The real Program test processed a 16-token prompt over multiple chunks and
completed MTP generation. A full 1M-token prefill has not yet been run, so this preset has a passing
memory plan and chunk-state test, not a measured full-window throughput or quality result.
