# GB10 Changelog — 2026-12-21 (Unified Integration: Muse Glimmer, Review Fixes, DSpine2, Presets & Installer)

---

## Part A: Muse Glimmer 1.5 30B Port + DFlash2 + Async Upload Staging (`feat/muse-glimmer` @ `3608cbde5`)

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
---

## Part B: Upstream Review Fixes Port (`fix/upstream-review-fixes` @ `a0f7634b1`)

## 1. Commit range & accounting

- **Branch**: `fix/upstream-review-fixes`
- **Base commit**: `4daeedeb5` (`origin/main`)
- **Upstream references**: `wallawalla47/infernix` (`upstream/main`: `3608cbde5` / `UploadStaging`, `e885a946d`, `9ab720921`, `c1ec38d94`, `c95f9d093`, `5e3e74b30`)
- **Scope**: `24` tracked files changed (`+592 / -167`) plus `tests/test_http_thread_pool.cpp` and this changelog (`cuda-kernel-toolkit/` excluded).

## 2. Architectural rationale ("Why")

1. **Async mapped-host upload safety (`src/core/device.{h,cu}`)**:
   - Restored the upstream `UploadStaging` 32 MiB mapped pinned FIFO ring (`cudaHostAllocPortable | cudaHostAllocMapped`, `cudaHostGetDevicePointer` with fallback, `cudaStreamCaptureModeRelaxed` around `reserve()`), `__ldcv` loads in `upload_pinned_kernel`, and `publish_pinned_memory()` (AArch64 `DMB ISHST` release fence). Prevents `cudaErrorIllegalAddress` when callers pass stack/`std::vector` buffers to `upload_pinned()` under async execution while preserving GB10 persisting-L2 (`9.0 MiB`), `integrated_uma()`, and `wait_pinned_word`.
2. **Cluster barrier synchronization (`src/ops/lora/lora_shrink.cu`, `e885a946d`)**:
   - Added `barrier.cluster.arrive.relaxed.aligned` / `barrier.cluster.wait.aligned` strictly in `lora_shrink_split_kernel` before rank-remote shared-memory writes (`*cluster.map_shared_rank(group_sum + ..., 0)`), eliminating the intermittent cluster launch fault when rank 0 has not yet started.
3. **Per-device CUDA launch caches & serialized QSA shared-memory opt-in (`9ab720921`)**:
   - Serialized `reserve_shared()` per device (`ReservedMarks[16]` + `g_reserve_mutex`) in `src/ops/qsa/qsa_select.cu` while checking `bytes + attributes.sharedSizeBytes > 48 KiB` and preserving all three GB10 marks (`g_global_reserved`, `g_wide_reserved`, `g_refine_reserved`).
   - Added per-device `id` caching in `src/ops/ggml/ggml_linear_a8.cuh` (`Device`, `allow_shared`, `resident`).
4. **VQ2 encoder negative-entry parity fix (`c1ec38d94` / DR-501)**:
   - Updated `vq2_codec.cuh`, `vq2_codebook.cu`, `vq2_kernel.cuh`, `inkling2/kv_codec.cuh`, and `tools/kv_codebook/make_vq2_codebook.py` so VQ2 encoders account for each pattern's own negative entries (`odd(p)`, scan-ordered `KVCacheVq2EncoderTables`), fixing suboptimal codeword selection.
   - Reproducible outputs on VQ2/K4V2 KV formats intentionally change (mathematical bug fix).
5. **Artifact, continuation-path, and adapter validation fixes (`c95f9d093`)**:
   - Checked `pinned_reserve` for `later_pinned_bytes` (`RX-1097`), resolved continuation parts strictly as UTF-8 (`RX-1031`), rejected duplicate safetensors header declarations (`RX-942`), retained adapter config text for warm-model keys (`RX-1234`), and used `kBf16P12MaxEscapes` (`RX-1052`).
6. **HTTP `ThreadPool` survival under allocation failure (`5e3e74b30` / RX-1014)**:
   - Patched `third_party/cpp-httplib/httplib.h` (`finished_threads_` switched to `std::list` with `splice`, guarded `jobs_.push_back`, in-place `dynamic_threads_.emplace_back`, and `scope_exit` queue shutdown) and registered `infernix_http_thread_pool_test`.

## 3. Subsystem breakdown

| Subsystem | Action | Key files |
|---|---|---|
| `src/core/` | `M` | `device.{h,cu}`, `weight_view.{h,cpp}` |
| `src/artifact/` & `src/models/` | `M` | `materializer.cpp`, `peft_lora.{h,cpp}`, `reader.cpp`, `safetensors.cpp`, `schema.cpp`, `bf16_packing.cpp` |
| `src/ops/` | `M` | `ggml/ggml_linear_a8.cuh`, `inkling2/kv_codec.cuh`, `kv_cache/{vq2_codec.cuh,vq2_codebook.cu,append/vq2_kernel.cuh}`, `lora/lora_shrink.cu`, `qsa/qsa_select.cu` |
| `third_party/` | `M` | `cpp-httplib/httplib.h` |
| `tests/` & `tools/` | `A`/`M` | `test_http_thread_pool.cpp`, `cmake/ProductTests.cmake`, `ops/{kv_cache_vq_reference.h,test_inkling2_attention.cu,test_kv_cache_vq.cu}`, `tools/kv_codebook/make_vq2_codebook.py` |

## 4. Verification on GB10 (`sm_121a`)

- **Build**: `infernix`, `infernix-serve`, `infernix_artifact_reader_test`, `infernix_artifact_materialization_test`, `infernix_http_thread_pool_test`, `infernix_ops_attention_test`, `infernix_ops_inkling2_test`, `infernix_ops_linear_test`, `infernix_inkling2_lora_binding_test` — all compiled & linked cleanly.
- **CTest (9/9 PASS)**:
  - `infernix_cuda_stack_check`: **PASS** (`1.98s`, zero new stack spills; no allowlist update required).
  - `infernix_artifact_reader_test`: **PASS** (`0.07s`).
  - `infernix_artifact_materialization_test`: **PASS** (`3.34s`).
  - `infernix_http_thread_pool_test`: **PASS** (`1.77s`).
  - `infernix_inkling2_lora_binding_test`: **PASS** (`0.02s`).
  - `infernix_kv_cache_vq_test`: **PASS** (`24.12s`).
  - `infernix_qsa_select_test`: **PASS** (`5.37s`).
  - `infernix_inkling2_lora_test`: **PASS** (`3.22s`).
  - `infernix_inkling2_attention_test`: **PASS** (`71.64s`).
- **Python syntax**: `python3 -m py_compile tools/kv_codebook/make_vq2_codebook.py` — **PASS**.
- **Skipped/not ported from upstream commits**: `hyper_connection_mix_fused.cu` (no pre-`cluster.sync()` remote writes on `origin/main`), `hyper_connection_prefill.cu` / `src/media/decode/png_decode.cpp` (absent on `origin/main`), `third_party/cpp-httplib/LOCAL_CHANGES.md` (absent), and `tests/artifact/test_peft_lora.cpp` (absent on `origin/main`).

## 5. Rebase conflict resolution policy

- `src/core/device.{h,cu}`: preserve GB10 persisting-L2 (`9.0 MiB`), `integrated_uma()`, and `wait_pinned_word`, alongside `UploadStaging` + `__ldcv` + AArch64 release fence.
- `src/ops/qsa/qsa_select.cu` & `src/ops/lora/lora_shrink.cu`: preserve GB10 schedules and wave sizing while retaining per-device `reserve_shared` serialization and `lora_shrink_split_kernel` cluster barriers.
- `src/ops/kv_cache/**` & `src/ops/inkling2/kv_codec.cuh`: retain DR-501 sign-parity logic and GB10 `__vsub4` comment/constraints.
- `third_party/cpp-httplib/httplib.h`: retain RX-1014 `ThreadPool` allocation-failure safety.

---

## Part C: Qwen4-35B-A3B DSpine2 Drafter Port (`feat/dspine2` @ `79820025b`)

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
