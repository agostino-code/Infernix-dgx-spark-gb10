# 2026-12-16 — Qwen4 Main installer, single preset, HF-hosted DSpark24 companions

Base: `feat/dspark` `16bfc152c` (the DSpark-24 / pool / global-preset commit); `origin/main` `7257f5e5f`.
This follow-up commit: 41 files, +389 / -627 (excluding `cuda-kernel-toolkit/`).

## What changed

- **Single Main preset.** `presets/` now contains only the best Qwen4 configuration:
  `qwen4-35b-a3b-dspark24-v20-deep-nvfp4-1m.sh` (Qwen4-35B-A3B FastQ-RHT16 + DSpark-24 v20 Deep +
  the resident Think/Go/WebPy pool, auto K, n-gram 31, `lm-head-draft`, 1M window, fp8 KV). The
  experiment wrappers, Qwen3.8 FastQ/uncensored launchers, Inkling 2 launchers, and the Qwen4
  DFlash2/MTP/lane profiles were removed from `presets/`. The preset is self-contained (the former
  `_qwen4_35b_common.sh` indirection is gone) and its recipe moved to
  `recipes/qwen4-35b-a3b-dspark24-v20-deep-nvfp4-1m.toml`.
- **Uncensored workflow removed.** No `presets/qwen3.8-uncensored-*.sh` remain, and
  `tools/download_models.sh` no longer has an uncensored repository/directory/download mode.
- **One-command installer.** New `install.sh` builds `infernix-serve` (Manual CMake/Ninja path
  remains available) and downloads the Qwen4 target, its n-gram volume, and the four DSpark24-v20
  companions. It supports `--models-only`, `--build-only`, `--check`, `--dest DIR` and `--jobs N`;
  it verifies exact byte sizes. `tools/download_models.sh` now defaults to the Qwen4 set, skips a
  set that is already complete, downloads the DSpark repo with the target, and still offers
  `--qwen` / `--inkling2` / `--all` for the remaining manual recipes.
- **Hugging Face hosting.** The four DSpark24-v20 companions and their conversion reports are
  published at [agostino-code/Qwen4-35B-A3B-DSpark24-v20-Infernix](https://huggingface.co/agostino-code/Qwen4-35B-A3B-DSpark24-v20-Infernix)
  (2,654,461,952 bytes each). The Qwen4 target and n-gram volume stay at the upstream public
  [eugene-kamenev/Qwen4-35B-A3B-NVFP4-FastQ-RHT16-Infernix](https://huggingface.co/eugene-kamenev/Qwen4-35B-A3B-NVFP4-FastQ-RHT16-Infernix).
  The installer uses both. The DSpark repo is public on the user's HF account (`agostino-code`),
  with a model card plus the four companions and their reports.
- **Documentation.** README quick start now goes through `./install.sh` and the single preset;
  `presets/README.md` documents only that preset; `recipes/README.md` lists the resolved recipe and
  no longer points at removed preset wrappers; `bench/README.md` reproducible commands use the
  exact recipe directly. Historical GB10 changelogs and the uncensored model-card documentation
  remain as history; there is no uncensored preset or download mode on Main. Other recipes and the
  legacy `tools/run_*.sh` launchers remain for advanced/manual use, not as user-facing presets.
- **Approval/account.** Uploads used the authenticated HF account `agostino-code`
  (`hf auth whoami`); no credentials are stored in the repository.

## Verification (GB10)

- `./install.sh --check`: all seven model checks pass (target 22,827,107,584; n-gram
  20,480,462,848; conversion report 645,576; four DSpark files 2,654,461,952 each).
- `./install.sh --models-only`: skips the already-complete sets and reports all checks OK.
- `./install.sh --build-only`: CMake configure + `infernix-serve` build pass.
- `./install.sh`: full one-command path (build, skip already-present models, checks) passes and
  prints the preset command.
- Promoted preset smoke on GB10: starts the server and `/v1/models` returns HTTP 200 with
  `Qwen4ExpForCausalLM`, `max_model_len` 1,048,576, and the DSpark24 companions loaded; the server
  was then stopped.
- Remote repo verified with `huggingface_hub`: the four `.infernix` files, four `.conversion.json`
  reports, README and `.gitattributes` are present with the expected sizes.
- `bash -n` passes for `install.sh`, `tools/download_models.sh` and the preset.

## Boundaries

The downloader still reads the target from the upstream `eugene-kamenev` repo; only the DSpark24
companions are new on `agostino-code`. The installer targets the GB10 (`sm_121a`, CUDA 13, aarch64)
build. Full quality/KL and long-context performance of the current Main DSpark24 configuration
remain the previously recorded pre-refactor measurements; this follow-up changes installation and
presets, not the model arithmetic.

## Addendum — speed-first single-lane and best multilane presets (llama-benchy)

Base: `feat/dspark` `40567b857`; this follow-up commit: 13 files, +303 / -122 (excluding `cuda-kernel-toolkit/`).

- **Preset** `qwen4-35b-a3b-speed-single.sh` / `recipes/qwen4-35b-a3b-speed-single.toml`:
  the global DSpark24-v20 Deep + 4-specialist, 1M/fp8 configuration with **greedy decoding
  (`temperature=0`) and DRY disabled** (`dry-multiplier=0`). This changes the generation
  behavior; the global preset remains the agentic T=1.0/DRY-0.8 configuration.
- **Preset** `qwen4-35b-a3b-multilane.sh` / `recipes/qwen4-35b-a3b-multilane.toml`:
  DFlash2-IncoAI, **8 lanes**, 262,144-token window per lane, 524,288-token shared KV pool,
  **nvfp4 KV**, `decode-share=0`, T=1.0/DRY 0.8. A DSpark24 8-lane candidate with the same
  262,144/524,288 layout was slower at every concurrency.
- **Launchers**: `_qwen4_35b_common.sh` (generic Qwen4 helper), `_qwen4_35b_dspark_common.sh`
  (DSpark env + 4-specialist pool), and the global preset refactored onto the DSpark helper.
  `install.sh` / `tools/download_models.sh` now also download and verify the DFlash2-IncoAI
  companion (`agostino-code/Qwen4-35B-A3B-DFlash2-IncoAI-Infernix`, 549,501,440 bytes).

### llama-benchy results (GB10, 3 runs, `pp=2048 tg=128 depth=0`, `--no-cache --exact-tg`)

`llama-benchy` 0.4.0, server started from the named preset, Qwen4 tokenizer-compat tokenizer;
numbers are aggregate `tg_throughput` means in tok/s.

| Configuration | c=1 | c=2 | c=4 | c=8 |
|---|---:|---:|---:|---:|
| Global DSpark24, 1 lane, T=1.0, DRY 0.8 | **130.27** | — | — | — |
| Speed-first DSpark24, 1 lane, T=0, DRY off | **146.13** (+12.2%) | — | — | — |
| DFlash2-IncoAI, 8 lanes, 262K/524K, nvfp4 KV | 120.66 | **174.98** | **239.14** | **278.70** |
| DSpark24, 8 lanes, 262K/524K, fp8 KV | 112.46 | 104.87 | 156.21 | 234.91 |

A one-run DFlash2-IncoAI fp8 arm at the same 8-lane layout measured 137.46 / 176.21 / 233.46 /
267.56; nvfp4 was chosen for the multilane high-concurrency configuration, but fp8 was faster at
c1/c2 in that screen and is the quality-preserving alternative. Full quality/KL is not measured
for the nvfp4-KV multilane configuration or the greedy/no-DRY speed preset.

Rejected single-lane candidates on the current target (same harness, 3 runs): expert tail-skip 1
110.74 (the target's experts are resident; tail-skip cannot help and adds overhead), no pool
116.94, nvfp4 KV 124.24, DFlash2-IncoAI fp8 125.74, fixed K=23 108.27, DSpark draft tree 118.28,
ngram min-match 4 112.89. `--spec-min-p` is refused for Qwen4 DSpark; the offloaded-expert path
cannot run this NVFP4 geometry (`CpuExpertTeam`), so tail-skip is not a usable speed-first lever
on GB10. A preliminary speed-first screen showed a higher number; the final 3-run measurement
above is the reported result.

The global/speed presets keep DSpark24 and fp8 KV; the multilane preset intentionally changes the
drafter (DFlash2-IncoAI), KV precision (nvfp4) and lane/window/KV-pool plan. No model arithmetic
changed; the measured decode deltas come from the preset configuration. The DSpark and DFlash2
companions are downloaded from the user's `agostino-code` Hugging Face repos; the target remains
on `eugene-kamenev`; no new HF upload was needed for this follow-up.
