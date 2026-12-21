# GB10 Changelog — 2026-12-21 (Upstream Review Fixes Port)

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
