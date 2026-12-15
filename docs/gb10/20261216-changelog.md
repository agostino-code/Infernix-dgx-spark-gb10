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
