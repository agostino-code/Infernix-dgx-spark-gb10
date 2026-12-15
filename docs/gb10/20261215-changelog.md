# 2026-12-15 — DSpark-24 v20 Main integration: 4-specialist pool, global preset, `dspark` name

Base: `origin/main` `7257f5e5f`; this branch is based on `ad28609d7` (the DSpark/24 restore).
Clean branch: `feat/dspark` (this commit, 86 files, +1747 / -1638, excluding `cuda-kernel-toolkit/`).
Experiment branch: `test/aldrise-v8-experiments` at `8a2d76003` (QSA page-summary, Top-12 Eq.4,
Slot-SAM, Spancast/PoE, PoE tree, PCA, DSpark-16/32K/96K recipes and the experimental task log).
Hardware / toolchain: NVIDIA DGX Spark GB10 (`sm_121a`, 48 SMs, 128 GiB unified), CUDA 13, aarch64.

## Architectural rationale (GB10)

On the GB10 the DSpark drafter and target share the unified LPDDR5X pool; the 24-position drafter
is kept resident and the optional Think/Go/WebPy drafters share the primary's context ring, so a
specialist swap costs no context rematerialization. The global agentic preset keeps the V8.0
DSpark-24 v20 Deep model as the materializer and enables the three resident specialists by default.
The backend is one `SpeculativeBackend::DSpark`: the Qwen4 ALDRISE drafter and Inkling 2's DSpark
are selected by the loaded model family, not by a separate `dspark16` CLI/artifact name.

## What ships on Main

- **DSpark-24 v20**: block clamp 24, draft tokens 1..23, adaptive K=10/full depth, NVFP4 weights,
  L2-resident Markov-vocab 32K, and the `--spec dspark --draft-model` route for Qwen4.
- **4-specialist resident pool**: Deep (primary) + Think/Go/WebPy, tokenizer-derived 5-label
  router, per-step think/prose-to-code specialist swap (INFERNIX_DSPARK_POOL / LOG).
- **Global agentic preset**: top-level `presets/qwen4-35b-a3b-dspark24-v20-deep-nvfp4-1m.sh`
  wraps the DSpark24-v20 Deep recipe and enables the pool when all three specialists exist; an
  empty `INFERNIX_DSPARK_POOL` runs Deep only.
- **Naming unification**: `dspark16` is removed from the Infernix backend, CLI, env vars, CMake,
  tests, recipes, presets, and converter. The external ALDRISE source identifiers
  (`aldrise_q4_dspark16`, `AldriseQ4DSpark16Model`, `q4_dspark16_*` files) are source contracts
  and remain accepted by the converter.
- **Artifact migration**: the seven DSpark companions under
  `models/Qwen4-35B-A3B-DSpark-Infernix/` now carry the `dspark` component and `dspark/...`
  parameter bindings; the previous `...DSpark16-Infernix` directory has been retired. Weights and
  payloads are unchanged (a directory/binding re-key migration; the conversion venv and the old
  DSpark16 source checkpoints were not present for a full re-quantization). The renamed converter
  (`tools/convert/aldrise_dspark.py`, recipe `aldrise_dspark_nvfp4`) is the forward path.

## Subsystem breakdown

- `include/infernix/ops/aldrise_dspark.h`, `src/ops/aldrise/dspark.cu`,
  `include/infernix/ops/{dynamic_grouped_conv,prepare_masked_block,sliding_window_attention}.h`,
  `src/ops/{softmax_attention,dynamic_grouped_conv,rmsnorm_rope,wrapper}/**`: M — T/W domains,
  block-24 ops, adaptive depths, zero-spill kernels.
- `src/models/qwen4_exp/execution/dspark.{h,cpp}`, `program/dspark_program.cpp`,
  `program/program_impl.h`, `load.cpp`, `config.{h,cpp}`, `weights.h`, `model.h`,
  `execution/parameters.{h,cpp}`: M — DSpark-24, pool loader/router, shared ring, auto K,
  pool-only specialist materialization.
- `src/runtime/engine/qwen4_exp_instance.cpp`, `model_instance.cpp`, `apps/cli/options.cpp`,
  `src/product/speculative_options.h`, `src/models/load_options.h`, `include/infernix/types.h`:
  M — one DSpark backend, `--spec dspark`, pool help, Inkling 2 + Qwen4 unification.
- `tools/convert/{aldrise_dspark.py,__main__.py,official_recipes.py}`: R/M — component, parameter
  prefixes, recipes and converter entry point are `dspark`; ALDRISE source checks preserved.
- `presets/qwen4-35b-a3b-dspark24-v20-deep-nvfp4-1m.sh`,
  `presets/experiments/qwen4-35b-a3b-dspark24-v20-deep-nvfp4-1m.sh`,
  `recipes/experiments/qwen4-35b-a3b-dspark24-v20-deep-nvfp4-1m.toml`, preset/recipe READMEs:
  M/A — global agentic preset and pool paths.
- Tests: `tests/ops/test_aldrise_dspark.cu` (R), widened DSpark op-domain tests, DSpark/QSA base
  tests, and `infernix_cuda_stack_check`: M/R.
- `docs/gb10/20261215-changelog.md`: this record.

## Verification on GB10

- `ninja -C build-native infernix infernix-serve` and the renamed DSpark op test target build.
- `infernix_aldrise_dspark_test`, base `infernix_qsa_index_test`/`infernix_qsa_select_test`, and
  `infernix_cuda_stack_check` pass on `feat/dspark`.
- Artifact smoke on the migrated Deep companion: `--spec dspark` startup and greedy generation
  succeed (dspark draft window 23, accepted tokens reported by the runtime).
- Pre-refactor A/B evidence (same drafter weights/arithmetic; no full A/B re-run after the
  migration): pool on vs off, Go prompt 122.5 → 162.6 tok/s (+32.7 %, acceptance 58.8 → 73.8 %,
  AL 2.57 → 3.43); FNV C++ 163.95 → 162.2 tok/s (-1.1 %, acceptance 63.4 → 65.7 %, AL 3.63 →
  3.43). K=23 vs K=15: +13.4 % on FNV; auto is as fast as K=23 with higher acceptance.

## Excluded from Main / remaining

QSA page-summary NVFP4 (implemented and tested on the experiment branch), Top-12 Eq.4 + active
Top-8 (measured ~3.2 % slower and mixed quality; opt-in test branch), Slot-SAM, Spancast v28/PoE
Wave-32, PoE-tree side verification, PCA certified head, GDN Chunk-64, prefill-8192 graph and
QTIP/OSAQ remain outside Main. Full re-quantization of the DSpark companions and recovery of the
DSpark16-32K/96K source checkpoints are open; the migrated artifacts preserve the existing
weights. Rebase onto `origin/main` still needs the DSpark branch's existing LiteTree/DFlash2
prerequisites.
