# GB10 Changelog — `feat/dspine2` (2026-12-21)

## 1. Commit Range & Accounting

- **Base commit (`origin/main`)**: `4daeedeb55e9c0e3d574af92d428add82958336a`
- **Upstream reference**: `wallawalla47/infernix` DSpine2 commit series (`d1289d7e6~1..85e09f3f2`)
- **Branch**: `feat/dspine2`
- **Files changed**: 66 files (65 code/test/tool/doc files, `+8,607 / -131`, plus this changelog)
- **Excluded**: `cuda-kernel-toolkit/` (unchanged integrated toolkit; excluded from file-by-file enumeration)

## 2. Architectural Rationale ("Why")

1. **48-SM wave sizing in `screened_head` (`screen_grid`, `screen_grid_gmem_x`)**: On RTX 5090 (`170` SMs), `per_sm = 1` launches `170` CTAs (`170 * 8 = 1,360` candidate slots across `kListLength = 8`), so a flat top-256 selection averages `1.51` kept rows/CTA. On GB10 (`48` SMs), `sms * per_sm = 48` CTAs averages `5.33` rows/CTA and overflows `kListLength = 8` on flat distributions (`Q8 head rows ranks=64 flat T=16` dropped 2 rows above the cut). Rounding exact SM waves up to at least `170` CTAs capped at `kMaxGrid = 256` launches `192` CTAs (`4` exact waves at `per_sm = 1`, `2` exact waves at `per_sm = 2`) on GB10 while keeping `170` CTAs unchanged on RTX 5090.
2. **Zero-spill `qsa_positions_kernel`**: Replaced the `int mine[8]` local array with direct `(b0, n0)` / `(b1, n1)` register tracking for the two consecutive ascending blocks each thread handles, eliminating the 32 B local stack frame on CUDA 13.0 / `sm_121a`. Only `qsa_prepare_kernel` (32 B stack, matching upstream `85e09f3f2`) required an allowlist entry (`__nv_static__dspine2_kernels_cu...` normalized key).
3. **GB10 `tail/gate_up` (`4096x6144`, `T=1`) schedule**: Upstream used `Simt1` (`Direct` scale loads, `gx=512`), tuned for RTX 5090 (`-10 us` there). On GB10's 48 SMs and unified LPDDR5X UMA, `Simt1` averaged `83.8 us` globally (`91.2 us` inside proposal `cid=49947`). Switching `p.tokens == 1` uniformly to `Gemv` (`StagedRaw`, `gx=256`) lowered `tail/gate_up` to `77.3 us` avg (-7.8%) and median post-warmup proposal wall time from `3.78 ms` to `3.76 ms` (avg `3.79 ms` → `3.81 ms`).
4. **GB10 `qwen4_exp` integration + `UniverTrees`**: Adapted upstream's `models/qwen4` DSpine2 port onto GB10's `src/models/qwen4_exp/` (keeping device-resident MoE on unified memory, prefill CUDA graphs, FP8 HC prefill, pooled/FP8-TC QSA, `--ban-cjk`, 4096 default prefill chunk). Enabled `sampled_dflash_drafts` for `SpeculativeBackend::DSpine` under `BlockVerification` so DSpine2 participates in both sparse rejection sampling (`temperature > 0`) and GB10 `UniverTrees` (LiteTree), plus accurate `SpeculativeBackend::DSpine` telemetry.
5. **NVFP4 & Q8 drafter shape coverage**: Registered all 11 new NVFP4 A16 shapes required by `Qwen4-35B-A3B-DSpine2-NVFP4-Infernix` (including `kNvfp4N2048K6144`, caught during startup capture of `DFlash2 proposal 1x1`) alongside GB10-tuned Q8 bridge shapes (`8192x2048`, `2048x8192`). The remaining 10 smaller Q8 shapes run through `q8_dispatch.cpp`'s generic runtime fallback and totaled < 3.2 ms across 50 profiled rounds (< 0.06 ms/round).
6. **Host/runtime boundary**: Preserved GB10's 4-arg `ops::embedding` and `output_head_q8` naming; adapted `--spec dspine`, `--spec auto --draft-model`, `--draft-tokens auto`, `--spec-min-p`, `--lm-head-draft`, and `dspine2_table_bytes()` VRAM accounting.

## 3. Subsystem Breakdown

- **Core & runtime (`M`)**: `src/core/decode_graph.h`, `src/core/decode_graph_gate.cu` (`GraphGateDraftLength` conditional graph gate); `src/models/load_options.h`; `src/product/speculative_options.h`; `src/runtime/engine/{engine.cpp,model_instance.h,model_instance.cpp,qwen4_exp_instance.cpp}`; `apps/cli/options.cpp`; `src/serve/serve_options.cpp`.
- **Ops & quantization (`A`/`M`)**: `include/infernix/ops/{dspine2.h,sampling.h,screened_head.h}`; `src/ops/CMakeLists.txt`; `src/ops/common/fp_codec.cuh`; `src/ops/dspine2/{dspine2_common.cuh,dspine2_kernels.cu,dspine2_linear.cu,dspine2_readers.cu,sources.cmake}`; `src/ops/linear/nvfp4/{nvfp4_dispatch.cpp,nvfp4_shapes.h,sources.cmake,shapes/dspine2.cu}` (11 shapes incl. `2048x6144`); `src/ops/linear/q8/{q8_dispatch.cpp,q8_shapes.h,sources.cmake,shapes/dspine2_q8.cu}` (`8192x2048`, `2048x8192`); `src/ops/screened_head/screened_head.cu` (48-SM wave rounding in `screen_grid` / `screen_grid_gmem_x`).
- **Model `qwen4_exp` (`A`/`M`)**: `src/models/qwen4_exp/{config.h,config.cpp,weights.h,load.h,load.cpp,program_sources.cmake}`; `src/models/qwen4_exp/execution/{dspine2_operands.h,dspine2.h,dspine2.cpp,parameters.h,parameters.cpp,forward.h,forward.cpp}`; `src/models/qwen4_exp/program/{program_impl.h,dflash2_program.cpp,graph_set.cpp,prefill_walk.cpp,fast_paths.cpp,prefix/prefix_program.cpp}`.
- **Converter, tools, allowlist & docs (`A`/`M`)**: `docs/maintainer/dspine2.md`; `docs/gb10/20261221-changelog.md`; `tools/dspine2/{__init__.py,accept.py,quantize.py,reference.py}`; `tools/convert/{__main__.py,dspine2.py,official_recipes.py,sources/safetensors.py}`; `tools/cuda_stack/cuda_stack_allowlist.json` (+1 entry: `qsa_prepare_kernel`, 32 B stack).
- **Tests (`A`/`M`)**: `tests/ops/{test_dspine2.cpp,test_screened_head.cpp,tests.cmake}`; `tests/ops/linear/{test_dspine2_linear.cpp,tests.cmake}`; `tests/test_decode_graph_gated.cu`; `tests/convert/test_dspine2.py`.

## 4. Verification & GB10 Benchmark Results

- **Hardware / toolchain**: NVIDIA DGX Spark GB10 (`sm_121a`, 48 SMs, 128 GiB unified LPDDR5X), CUDA 13.0, Release (`build-native`).
- **Target & drafter artifacts**:
  - Target: `Qwen4-35B-A3B-NVFP4-FastQ-RHT16-Infernix.infernix` (`--ngram-volume Qwen4-35B-A3B-NVFP4-Infernix.infernix.ngram`, INT8 KV)
  - DSpine2: `Qwen4-35B-A3B-DSpine2-NVFP4-Infernix.infernix` (`370.8 MiB`)
  - DFlash2 baseline: `Qwen4-35B-A3B-DFlash2-IncoAI-Infernix.infernix` (`524.0 MiB`)
- **Tests**:
  - `infernix_ops_sampling_test screened_head`: PASS (incl. `Q8 head rows ranks=64 flat T=16`, 0 dropped/bad rows)
  - `infernix_ops_sampling_test dspine2`: PASS
  - `infernix_ops_linear_test dspine2_linear`: PASS
  - `infernix_ops_linear_test linear_nvfp4_a16 --shape 2048 6144`: PASS
  - `infernix_decode_graph_gated_test`: PASS (192 length-gated chains, 0 mismatch)
  - `infernix_cli_options_test`, `infernix_serve_options_test`: PASS
  - `infernix_cuda_stack_check`: PASS (10,766 kernels, 0 regressions; `qsa_positions_kernel` at 0 B stack)
  - `tests/convert/test_dspine2.py`: `py_compile` passed; runtime skipped (`torch` not installed in host Python environment)
- **End-to-end determinism (`--reproducible --greedy --seed 42 --max-new 128`)**:
  - `dspine2 --draft-tokens 7` Run 1 == Run 2 (`86.4 tok/s`, `2.74 tok/round`, `25.2%`), byte-for-byte & token-for-token identical.
  - `dspine2 --reproducible` == `dflash2 --reproducible` (`84.6 tok/s`), byte-for-byte & token-for-token identical. Both differ identically from `--spec off --reproducible` (`77.4 tok/s`) at line 5 (target `W=8` vs `W=1` FP tie-break).
- **A/B benchmark (technical prompt, `--max-new 256 --kv-dtype int8 --no-thinking`)**:
  - Greedy (`--greedy --seed 42`):
    - `plain` (`--spec off`): `84.8 tok/s` (`pp 1.12k`)
    - `mtp_auto`: `103.8 tok/s` (`pp 1.15k`, `2.51 tok/round`, `67.3%`)
    - `dflash2_auto` (IncoAI, 46 tree rounds): `124.8 tok/s` (`pp 1.20k`, `2.65 tok/round`, `58.3%`)
    - `dspine2_d7` (fixed 7): `87.3 tok/s` (`pp 1.20k`, `2.40 tok/round`, `20.3%`, 728 drafted — unfavorable fixed-length overhead)
    - `dspine2_auto` (before UniverTrees → with UniverTrees): `113.4 tok/s` → `123.3 tok/s` (`2.99 tok/round`, `54.9%`, 37 tree rounds, 9 side drafts)
    - `dspine2_auto_lmhead` (before UniverTrees/Gemv → after): `122.4 tok/s` → **`132.2 tok/s`** (`pp 1.23k`, `2.83 tok/round`, `55.9%`, 40 tree rounds, 12 side drafts; **+5.9% vs DFlash2-IncoAI, +55.9% vs plain**)
  - Sampled (`--temperature 0.7 --top-p 0.9 --seed 42`):
    - `plain_sampled`: `84.6 tok/s` (`pp 1.14k`)
    - `dflash2_auto_sampled`: `113.1 tok/s` (`pp 1.15k`, `2.40 tok/round`, `47.1%`, 48 tree rounds)
    - `dspine2_auto_lmhead_sampled`: **`116.0 tok/s`** (`pp 1.16k`, `2.47 tok/round`, `45.3%`, 36 tree rounds, 3 side drafts; **+2.6% vs DFlash2-IncoAI, +37.1% vs plain**)
- **Known caveats / unverified**:
  - `nsys` proposal average was `3.81 ms` (`Gemv`) vs `3.79 ms` (`Simt1`) despite lower median (`3.76 ms` vs `3.78 ms`) and lower kernel avg (`77.3 us` vs `83.8 us`); `qwen4-dspine2-opt` had 41 proposals vs 50 baseline.
  - RTX 5090 proposal/tail cost priors (`kResidentDSpine2ProposalCost = 0.37`, `kDSpine2TailStepCost = 0.0145`, `kTailGates = {3, 4}`) were kept unmodified; dedicated GB10 calibration remains open follow-up.
  - `outputs` across non-`--reproducible` fast-path arms differ due to batch/verify-width fast paths.
  - `vq2` / `k4v2` KV dtypes are explicitly rejected for DSpine2, matching upstream.

## 5. Rebase Conflict Resolution Policy

- **`src/ops/screened_head/`**: Preserve GB10 exact full-wave `>= 170` CTA rounding in `screen_grid` / `screen_grid_gmem_x` over upstream's bare `sms * per_sm`.
- **`src/ops/dspine2/`**: Preserve zero-spill `qsa_positions_kernel` register pairs and `Gemv` on `tail/gate_up` `T=1` over upstream `Simt1`.
- **`src/models/qwen4_exp/`**: Keep GB10 `qwen4_exp` directory and unified-memory/device-resident MoE defaults (`device_experts`, `UniverTrees`, prefill CUDA graphs, FP8 HC prefill, pooled/FP8-TC QSA, 4096 default prefill chunk) when adapting upstream `models/qwen4` changes.
- **`src/runtime/engine/`**: Preserve `sampled_dflash_drafts` inclusion for `SpeculativeBackend::DSpine` and `dspine2_table_bytes()` accounting.
- **`tools/cuda_stack/cuda_stack_allowlist.json`**: Preserve `__nv_static__dspine2_kernels_cu` normalized prefix required by the GB10 stack-check script.
