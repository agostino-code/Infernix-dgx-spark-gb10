# GB10 Changelog — 2026-12-21 (Muse Glimmer 1.5 30B Port + DFlash2 + Async Upload Staging)

## 1. Commit range & accounting

- **Branch**: `feat/muse-glimmer`
- **Base commit**: `434e474ae` (`fork/pr/nemochonk-engine`, plus PR #33 `--ban-cjk` compatibility)
- **Upstream reference**: `wallawalla47/infernix` (`upstream/main` @ `47f03175e`)
- **Working-tree diff vs base (`HEAD`)**: `307` tracked files changed (`+55,150 / -2,164`), plus `2` new files (`src/ops/linear/nvfp4/shapes/muse_glimmer.cu`, `src/runtime/engine/muse_glimmer_link_shim.cpp`) and this changelog. `cuda-kernel-toolkit/` is intentionally excluded from file-by-file enumeration.
- **Note**: `src/ops/dynamic_grouped_conv/bf16/bf16_dynamic_grouped_conv_prepare_fused.cu` was removed from the working tree after reverting to the local `HEAD` `dynamic_grouped_conv` API and adding `H = 6656` + NVFP4 `(6656, 4096|19968)` support directly.

## 2. Architectural rationale ("Why")

1. **DGX Spark GB10 (`sm_121a`, 48 SMs, 128 GiB unified LPDDR5X UMA)**:
   - Enabled `compute_capability() == 121` alongside `120` in `src/runtime/engine/muse_glimmer_instance.cpp` and adapted `src/ops/linear/nvfp4/shapes/muse_glimmer.cu` for GB10's NVFP4 A16 `Gemv` / `Nvfp4SlicedInstance` / `Nvfp4A16MmaSchedule` templates.
   - Preserved GB10 persisting-L2 reservation (`9.0 MiB` = 3/8 of 24 MiB L2) and `wait_pinned_word` / `integrated_uma()` helpers in `src/core/device.{h,cu}`.
   - Preserved GB10 `ScreenedHeadCounters` and FP8 screened-head APIs alongside upstream `screened_head_wide`.
2. **Async `cudaErrorIllegalAddress` fix (`UploadStaging` ring + AArch64 release fence)**:
   - Muse Glimmer calls `upload_pinned()` with short-lived stack/`std::vector` host buffers (e.g. `added` in `generation.cpp::map_pages`, `host`/`at`/`penalties` in `generation.cpp::draw`, `&extent` in `dflash2_drafter.cpp`).
   - Our local `upload_pinned()` previously launched `upload_pinned_kernel` directly against the raw caller pointer without staging; under async execution the CPU freed/overwrote those buffers before the GPU kernel read them, triggering `cudaErrorIllegalAddress` (masked under `CUDA_LAUNCH_BLOCKING=1` and `compute-sanitizer`).
   - Restored the upstream `UploadStaging` 32 MiB mapped pinned FIFO ring (`cudaHostAllocPortable | cudaHostAllocMapped`, `cudaHostGetDevicePointer` with fallback, `cudaStreamCaptureModeRelaxed` around `reserve()`), added `__ldcv` loads in `upload_pinned_kernel` for wrap/replay coherence, and invoked `publish_pinned_memory()` (AArch64 `DMB ISHST` release fence) before launching the upload kernel.
3. **Eliminating the `A16ColumnInvariant` per-column GEMV fallback (1.90x faster DFlash2 rounds)**:
   - `nsys` profiling (`profiles/nsys/muse-glimmer-dflash2-baseline.nsys-rep`) showed `nvfp4_a16_gemv_kernel` consuming **2,387.7 ms (77% of decode time)**: `14,976` calls on `[8704, 6656]` (`130.7 us` avg) and `14,977` calls on `[6656, 4096]` (`28.7 us` avg).
   - Root cause: `trunk.cpp` passes `LinearPolicy::A16ColumnInvariant` for `qkvg` and `output`, while `linear_column_invariant_route(QType::NVFP4, ...)` returned `false`, triggering `linear.cpp`'s 1-column-at-a-time fallback loop (re-reading the entire 28.9 MB and 13.9 MB weight matrices up to 16x per DFlash2 round).
   - Wired `nvfp4_linear_column_invariant_route`, `Nvfp4LinearShape::invariant`, and `launch_invariant` (8 K-warps over identical K slices via `Nvfp4SlicedInstance`) for `K % 512 == 0` shapes.
   - Effective LPDDR5X bandwidth in `nsys` post-fix reached **191–202 GB/s** on `nvfp4_a16_sliced_k_mma_kernel`.
4. **DFlash2 `H = 6656` NVFP4 drafter integration**:
   - Enabled `H = 6656` and NVFP4 `(6656, 4096|19968)` in `dynamic_grouped_conv` while preserving GB10 schedule ladders.
   - Added `nvfp4_dflash2_attn_input_launch` for the drafter's `[6144, 6656]` NVFP4 Q/K/V parent (`q=4096, k=1024, v=1024`).
5. **Op/link boundary cleanup**:
   - Moved `linear_swiglu(..., const LoraAddend*)` forwarding and `rounded_mlp_fused_nvfp4` stubs from `src/runtime/engine/muse_glimmer_link_shim.cpp` into `src/ops/wrapper/linear_swiglu.cpp` so standalone op tests (`infernix_ops_linear_test`) link cleanly against `libinfernix_ops.a`.

## 3. Subsystem breakdown

| Subsystem | Action | Key files & mechanisms |
|---|---|---|
| `src/core/` | `M` | `device.{h,cu}` (`UploadStaging` 32 MiB mapped pinned FIFO ring, `__ldcv`, `publish_pinned_memory()` AArch64 fence, `cudaStreamCaptureModeRelaxed`), `paged_kv_cache.h` (`page_number`, `copy_pages`). |
| `src/ops/` & `include/infernix/ops/` | `A`/`M` | `linear/nvfp4/shapes/muse_glimmer.cu` (6 shapes + `launch_invariant`), `linear/nvfp4/nvfp4_dispatch.{h,cpp}` & `linear/linear.cpp` (NVFP4 `A16ColumnInvariant` dispatch), `attn_input_proj/nvfp4/nvfp4_attn_input_{plan.h,a16.cu}` & `wrapper/attn_input_proj.cpp` (`[6144, 6656]` DFlash2 Q/K/V), `dynamic_grouped_conv/**` & `wrapper/dynamic_grouped_conv.cpp` (`H = 6656`, NVFP4 `(6656, 4096|19968)`), `context_kv_materialize/materialize_nvfp4.cu`, `screened_head/screened_head_wide.cu`, `wrapper/linear_swiglu.cpp` (`LoraAddend` + `rounded_mlp_fused_nvfp4` stubs), sampling/readout/lossless/lora/rmsnorm_rope/bf16 `n256_k6656` ops. |
| `src/models/` | `A`/`M` | `muse_glimmer/**` (config, trunk, attention, DFlash2 drafter, frontend, program, vision), `dflash2/backbone.{h,cpp}`, `ablate/**`, `reasoning_loop.{h,cpp}`. |
| `src/runtime/` & `src/serve/` | `A`/`M` | `engine/muse_glimmer_instance.{h,cpp}`, `engine/muse_glimmer_link_shim.cpp`, `engine/instance_common.h`, `engine/engine.cpp`, `prefix_cache/paged_cache.{h,cpp}`, `prefix_cache/periodic_save.h`, `speculative/ngram*`, `expert_offload/prefix_pressure.{h,cpp}`, `serve_options.{h,cpp}`. |
| `src/text/` & `third_party/` | `A`/`M` | `tokenizer.{h,cpp}` (`MuseGlimmer` pipeline, `ignore_merges`), `jinja.{h,cpp}`, `json_input.{h,cpp}`, `script_ban.h`, `llama-jinja`, `xgrammar` (`atem.cc`). |
| `tools/`, `tests/`, `docs/` | `A`/`M` | `tools/cuda_stack/cuda_stack_allowlist.json` (+22 reviewed Muse Glimmer entries matching upstream `846464dbe`, 0 spills in modified NVFP4/device kernels), `tools/muse_glimmer/**`, `docs/muse-glimmer.md`, `docs/maintainer/muse-*`, `model-cards/Muse-Glimmer-1.5-30B-NVFP4-Infernix/**`. |

## 4. Verification & benchmarks on GB10

- **Model**: `Muse-Glimmer-1.5-30B-NVFP4-Infernix.infernix` (14.6 GiB target + 1.74 GiB DFlash2 drafter), `--kv-dtype int8 --greedy --top-k 0`, prompt `"Write a concise Python function to check if a number is prime, then explain its time complexity."`.
- **Short async matrix (no `CUDA_LAUNCH_BLOCKING=1`, `--prompt "Hello" --max-new 4`)**:
  - `int8` plain: PASS (`14.7 tok/s`, prefill `846.9 tok/s`)
  - `bf16` plain: PASS (`14.8 tok/s`, prefill `854.9 tok/s`)
  - `int8 --reproducible` plain: PASS (`14.9 tok/s`, prefill `664.5 tok/s`)

| Configuration | Mode | Prefill | Decode | Round time | Acceptance |
|---|---|---:|---:|---:|---:|
| Plain (`--spec off`, `max-new 128`) | `CUDA_LAUNCH_BLOCKING=1` | 939.3 tok/s | 14.1 tok/s | — | — |
| Plain (`--spec off`, `max-new 128`) | Async | 923.8 tok/s | **15.0 tok/s** | — | — |
| DFlash2 pre-invariant (`max-new 128`) | `CUDA_LAUNCH_BLOCKING=1` | 925.0 tok/s | 41.9 tok/s | 150.0 ms/round | 61.8% (6.25 tok/round) |
| DFlash2 post-invariant (`max-new 128`) | `CUDA_LAUNCH_BLOCKING=1` | 917.7 tok/s | 42.9 tok/s | 78.9 ms/round | 23.5% (3.34 tok/round) |
| DFlash2 post-invariant (`max-new 128`) | Async | 937.9 tok/s | **42.4 tok/s** | **78.9 ms/round** | 22.5% (3.34 tok/round) |
| DFlash2 post-invariant (`max-new 256`) | `CUDA_LAUNCH_BLOCKING=1` | 911.3 tok/s | 55.9 tok/s | 79.3 ms/round | 32.2% (4.40 tok/round) |
| DFlash2 post-invariant (`max-new 256`) | Async | 932.6 tok/s | **55.8 tok/s** | **79.3 ms/round** | 32.7% (4.40 tok/round) |

*(Per-round DFlash2 latency dropped from `150.0 ms` to `78.9–79.3 ms`, a **1.90x** speedup; switching `qkvg`/`output` from `gemv` to `sliced_k_mma` altered the greedy trajectory on this single prompt, reducing acceptance from 6.25 to 3.34 tok/round at 128 tokens and 4.40 tok/round at 256 tokens. Top async `nsys` kernels in `profiles/nsys/muse-glimmer-dflash2-async.nsys-rep`: `nvfp4_a16_sliced_k_mma_kernel` 56% + 27% = 83%, `rg16_linear::tile_kernel<Dense<202048, 6656>>` 4%, prefill `nvfp4_a16_mma_kernel` 1%, `wide_screen_kernel<6656, 2>` 1%, `bf16_a16_sliced_k_mma_kernel` 1%.)*

- **Oracle verification (`infernix_ops_linear_test linear_nvfp4_a16 --shape <N> <K>`)**: PASS for all 6 Muse Glimmer shapes (`8704 6656`, `6656 4096`, `39936 6656`, `6656 19968`, `6656 33280`, `8960 1536`).
- **CUDA stack-spill gate (`ctest -R infernix_cuda_stack_check`)**: **PASS** (`11,348` kernels checked on `infernix-serve`; 22 Muse Glimmer entries added to `tools/cuda_stack/cuda_stack_allowlist.json`, 0 new spills in `device.cu` or NVFP4 linear kernels).

## 5. Rebase conflict resolution policy

- `src/core/device.{h,cu}`: **Keep GB10** persisting-L2 (`9.0 MiB`), `integrated_uma()`, and `wait_pinned_word`, while **retaining** `UploadStaging` + `__ldcv` + `publish_pinned_memory()` AArch64 release fence.
- `src/ops/linear/nvfp4/**`: **Keep GB10** `/shapes/` schedules and `nvfp4_linear_column_invariant_route` + `shape.invariant`.
- `src/ops/dynamic_grouped_conv/**` & `src/ops/attn_input_proj/**`: **Keep GB10** schedule ladders and add Muse Glimmer `H = 6656` / NVFP4 routes.
- `include/infernix/ops/screened_head.h`: **Keep GB10** `ScreenedHeadCounters` and FP8 screened-head APIs alongside `screened_head_wide`.
- `tools/cuda_stack/cuda_stack_allowlist.json`: **Never** blindly overwrite with upstream Windows/RTX 5090 lists; audit and re-run `check_cuda_stack.py check/update` on `sm_121a`.
