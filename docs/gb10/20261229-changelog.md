# GB10 (`sm_121a`) Changelog — 2026-12-29 (DSpine2 Drafter & Qwen4-35B-A3B Target-Engine Optimization Waves 1–5)

## 1. Commit Range & Accounting

- **Branch**: `feat/dspine2-clean`
- **Upstream Base (`origin/main` merge-base)**: `649f1199f`
- **Parent Commit (`HEAD~1`)**: `83116cb8f`
- **Commit Delta (excluding `cuda-kernel-toolkit/`)**: `54` modified tracked files (`+3,991` / `-1,297` lines) plus this changelog (`docs/gb10/20261229-changelog.md`).
- **Excluded**: `cuda-kernel-toolkit/` is intentionally excluded from file-by-file enumeration as an integrated GPU engineering toolkit.

---

## 2. Architectural Rationale ("Why")

Profiling `Qwen4-35B-A3B-NVFP4-FastQ-RHT16` with the new **DSpine2** drafter (and shared target-engine verification paths used by DFlash2 and MTP) on NVIDIA DGX Spark GB10 (`sm_121a`, 48 SMs, 128 GiB unified LPDDR5X UMA, 20-core Grace ARMv9.2 CPU) identified five optimization waves across both the DSpine2 proposal graph and the shared Qwen4-35B-A3B target verify engine:

1. **Wave 1 — DSpine2 kernel & drafter-graph remediation (`src/ops/dspine2/*`, `src/ops/linear/{nvfp4,q8}/shapes/dspine2*.cu`, `src/models/qwen4_exp/execution/dspine2.cpp`, `src/core/decode_graph*.cu`)**:
   - Eliminated the `32 B` stack spill in `qsa_prepare_kernel` (removing its allowlist entry from `tools/cuda_stack/cuda_stack_allowlist.json`), vectorized and fused DSpine2 elementwise/reader/attention/bridge/pick kernels (`dspine2_common.cuh`, `dspine2_kernels.cu`, `dspine2_readers.cu`, `dspine2_linear.cu`) with Programmatic Dependent Launch (`pdl`) and `bf16x8` loads.
   - Added GB10-tuned NVFP4 and Q8 linear shapes (`shapes/dspine2.cu`, `shapes/dspine2_q8.cu`, `q8_dispatch.cpp`, `n1024_k2048.cpp`) for DSpine2's draft projections, removed redundant `cudaDeviceSynchronize`/gate overhead in `decode_graph.cpp` / `decode_graph_gate.cu`, and decoupled DSpine2 Pass-1 `screen/output_head` loading from target-verify `FastPath::ScreenedLmHead` in `qwen4_exp_instance.cpp` & `load_options.h`.
2. **Wave 2 — DSpine2 kernel fusion, shared-ring gather & batched proposal dispatch (`dspine2.cpp`, `dspine2_kernels.cu`, `dspine2_readers.cu`, `program_impl.h`)**:
   - Added optional `h_prev` fusion in `dspine2_gather_context`, fused `dspine2_init_block` / `dspine2_qsa_prepare` / `dspine2_wy_state` / `dspine2_bridge_write` / `dspine2_tail_attention` / `dspine2_pick` micro-launches, and expanded oracle tests in `tests/ops/test_dspine2.cpp`.
3. **Wave 3 — Shared target-engine decode kernels (`hyper_connection_mix_fused`, `projection_fp32_mma`, `nvfp4_a16_gemv`, `bf16_general`, `speculative_round`, `qsa_select`)**:
   - Extended fused hyper-connection mix (`hyper_connection_mix_fused.{h,cu}`, `hyper_connection.cu`) and FP32 router MMA (`projection_fp32.{cu,mma.cu,mma.h}`) for wide speculative verify widths, tightened `nvfp4_a16_gemv.cuh` / `nvfp4_a16_simt.cuh` / `n10240_k2048.cu` & `bf16_general.cu` / `bf16_skinny.cuh` GB10 launch schedules, reduced `qsa_select.cu` dispatch overhead, and tightened `speculative_round` verification/sampling kernels.
4. **Wave 4 — Target-engine speculative & verification efficiency (`wide_expert.{cuh,cu}`, `dspine2.cpp`, `program_impl.h`, `fast_paths.cpp`)**:
   - Tuned wide-expert MoE schedules and speculative tree/round integration; audited and reverted an unprofitable `narrow_a4_omma` experiment (`w4b3`) that regressed bandwidth-bound narrow batches.
5. **Wave 5 — `c=4` MoE dispatch bubble elimination & GDN register/tree-walk fusion (`device.cu`, `forward.cpp`, `wide_expert.cu`, `gated_delta_net/*`)**:
   - **Item 5A**: Assigned `DeviceContext::stream` priority `compute_priority = std::max(greatest, least - 1)` (`-1` on GB10 where `least=0, greatest=-5`) so main compute strictly preempts device-resident `shared_stream` (`0`) while keeping `overlap`/`commit`/`split` (`-5`) highest. Moved the `early_shared` event fork in `forward.cpp` immediately after `projection_fp32_router_mma` (ahead of `moe_route_dispatch`), cutting NSYS `c=4` `router_end -> route_dispatch_start` wait from `9.66 us` (`387 us/rd`) to `0.22 us` (`9 us/rd`) and `router_start -> gate_up_omma_start` from `39.09 us` to `13.05 us` (`-1,042 us/rd`, `0.00 us` `shared_end` overhang). Replaced `wide_expert.cu` `plan_kernel`'s 40-barrier Hillis-Steele scans with a 2-barrier packed warp-shuffle scan + PDL, capped `quantize_x_terms_kernel` grid (`19` vs `192` CTAs at `T=20`), and added early `tile_count <= 0` exit in `quantize_h_terms_kernel`.
   - **Item 5B**: Reused `vec` sequentially for `key` then `query`, rescoped `history`/`dv_base`/`sub_mask`, and added a register barrier in `recurrent.cuh` so all 12 `recurrent_record_conv_wide_kernel` instantiations compile at `REG=64, STACK=0, LOCAL=0` under `__launch_bounds__(256, 4)` (4 blocks/SM; NSYS `c=4`: `44.12 -> 41.07 us/layer`). Added fused `recurrent_tree_walk_conv_wide_kernel` (`<8,1,3>`, `<12,1,3>`, `<16,1,2>`, `STACK=0`) across `gated_delta_net.h`, `launch.h`, `replay.cpp`, `recurrent.cu`, and `forward.cpp`, eliminating `600x` `gdn_gating` + `600x` `causal_conv1d_from_states` launches in NSYS `c=1` and cutting tree-layer GDN verify from `24.42` to `17.13 us/layer` (`-30%`).

---

## 3. Subsystem Breakdown

### Core Runtime & Graph Infrastructure (`src/core/`, `src/product/`, `src/runtime/`, `src/models/`)
- `M` `src/core/device.cu`: Set `DeviceContext::stream` to `compute_priority = std::max(greatest, least - 1)` (`-1` on GB10) above `shared_stream` (`0`) and below `overlap`/`commit`/`split` (`-5`).
- `M` `src/core/decode_graph.cpp`, `src/core/decode_graph_gate.cu`: Streamlined gated CUDA Graph chain capture and removed redundant gate launch overhead.
- `M` `src/models/load_options.h`, `src/product/speculative_options.h`, `src/runtime/engine/qwen4_exp_instance.cpp`: Decoupled DSpine2 Pass-1 `screen/output_head` binding from target-verify `FastPath::ScreenedLmHead` graph/buffer allocation and updated speculative option handling.

### DSpine2 Ops & Execution (`include/infernix/ops/dspine2.h`, `src/ops/dspine2/`, `src/models/qwen4_exp/execution/dspine2.*`)
- `M` `include/infernix/ops/dspine2.h`, `src/models/qwen4_exp/execution/dspine2.{h,cpp}`, `src/models/qwen4_exp/execution/parameters.cpp`: Added fused `h_prev` context gather, consolidated DSpine2 proposal graph stages, and tuned workspace/launch composition.
- `M` `src/ops/dspine2/{dspine2_common.cuh,dspine2_kernels.cu,dspine2_linear.cu,dspine2_readers.cu}`: Eliminated `qsa_prepare_kernel` 32 B stack spill, vectorized/fused DSpine2 kernels with PDL, and optimized table/tail reader and attention paths.
- `M` `src/ops/linear/nvfp4/shapes/dspine2.cu`, `src/ops/linear/q8/{q8_dispatch.cpp,q8_shapes.h,shapes/dspine2_q8.cu,shapes/n1024_k2048.cpp}`: Added/tuned GB10 NVFP4 and Q8 shapes for DSpine2 projections.

### Shared Target-Engine Ops (`include/infernix/ops/`, `src/ops/`)
- `M` `include/infernix/ops/gated_delta_net.h`, `src/ops/linear_attention/gated_delta_net/{launch.h,recurrent.cu,recurrent.cuh,replay.cpp}`: Packed `recurrent_record_conv_wide_kernel` to `REG=64, STACK=0` (4 blk/SM) and added fused `recurrent_tree_walk_conv_wide_kernel` with validated tree overload.
- `M` `src/ops/offloaded_sparse_moe/cuda/wide_expert.{cu,cuh}`: Replaced 40-barrier `plan_kernel` scans with 2-barrier warp-shuffle scan + PDL, capped `quantize_x_terms_kernel` grid, and added early `tile_count <= 0` exit in `quantize_h_terms_kernel`.
- `M` `src/ops/hyper_connection/{hyper_connection.cu,hyper_connection_mix_fused.{h,cu}}`: Extended fused hyper-connection mix across decode/verify widths.
- `M` `src/ops/projection_fp32/{projection_fp32.cu,projection_fp32_mma.{h,cu}}`: Tuned FP32 MMA router projection for wider verify batches.
- `M` `src/ops/linear/nvfp4/{nvfp4_a16_gemv.cuh,nvfp4_a16_simt.cuh,nvfp4_schedule.cuh,shapes/n10240_k2048.cu}`, `src/ops/linear/bf16/{bf16_general.cu,bf16_skinny.cuh}`, `src/ops/qsa/qsa_select.cu`: Tuned GB10 GEMV/skinny schedules and QSA select dispatch.
- `M` `include/infernix/ops/{speculative_round.h,speculative_tree.h}`, `src/ops/kernel/speculative_round.cuh`, `src/ops/launcher/speculative_round.{h,cu}`, `src/ops/wrapper/speculative_round.cpp`: Streamlined speculative verification/sampling round dispatch.

### Model Execution, Program, Tests & Gates (`src/models/qwen4_exp/`, `tests/`, `tools/cuda_stack/`)
- `M` `src/models/qwen4_exp/execution/forward.cpp`, `src/models/qwen4_exp/program/{fast_paths.cpp,program_impl.h}`: Moved `early_shared` event fork before `moe_route_dispatch`, wired fused GDN tree-walk conv-wide verification, and updated DSpine2/fast-path program scheduling.
- `M` `tests/ops/{test_dspine2.cpp,test_gated_delta_net_replay_record_conv.cpp,test_hyper_connection.cpp,linear/test_dspine2_linear.cpp}`, `tests/models/qwen4_exp/test_fast_paths.cpp`: Added bit-exact oracle coverage for fused GDN tree-walk conv-wide, new DSpine2 fused ops/shapes, fused hyper-connection paths, and fast-path qualification.
- `M` `tools/cuda_stack/cuda_stack_allowlist.json`: Removed retired `qsa_prepare_kernel` 32 B stack-spill allowlist entry.

---

## 4. Rebase Conflict Resolution Policy

- **`src/core/device.cu` & `src/models/qwen4_exp/execution/forward.cpp`**: Preserve GB10 `compute_priority` (`least - 1`) stream priority separation and `early_shared` fork ahead of `moe_route_dispatch`, plus fused `recurrent_tree_walk_conv_wide` routing.
- **`src/ops/linear_attention/gated_delta_net/recurrent.cuh` & `src/ops/offloaded_sparse_moe/cuda/wide_expert.cu`**: Preserve GB10 `REG=64, STACK=0` 4-block/SM register packing (`asm("" : "+r"(v_sub_base))`), fused tree-walk conv-wide kernel, 2-barrier warp-shuffle `plan_kernel` + PDL, and capped `quantize_x_terms_kernel` grid.
- **`src/ops/dspine2/*`, `src/ops/linear/{nvfp4,q8}/shapes/dspine2*.cu`, `tools/cuda_stack/cuda_stack_allowlist.json`**: Preserve zero-spill `qsa_prepare_kernel`, fused/PDL DSpine2 kernels, and GB10-tuned shapes; accept upstream math/config fixes with adaptations.

---

## 5. Verification & Benchmark Summary (2026-12-29, GB10 `sm_121a`)

- **CTest & Stack-Spill Gate**:
  - `infernix_cuda_stack_check`: **PASS** (`0` spills across `11,764` kernels; retired `qsa_prepare_kernel` allowlist entry).
  - All 11 affected CTest suites (`infernix_dspine2_test`, `infernix_dspine2_linear_test`, `infernix_gated_delta_net_replay_record_conv_test`, `infernix_hyper_connection_test`, `infernix_projection_fp32_test`, `infernix_offloaded_moe_{cuda,wide}_test`, `infernix_qwen4_exp_{fast_paths,speculative}_test`, `infernix_ops_sampling_test`, `infernix_decode_graph_test`): **11/11 PASS**.
- **Unprofiled Controlled A/B (`bench_corpus`, identical round counts)**:
  - `c=4` (`312/0` rounds): `109.85` (W3) -> `111.48` (W4) -> **`113.13 ± 0.16 tok/s`** (W5, `+3.0%` vs W3).
  - `c=8` (`624/0` rounds): `71.96` (W3) -> `72.50` (W4) -> **`72.98 ± 0.18 tok/s`** (W5).
- **Live Server `ms/rd` Progression (`138`-req `llama-benchy` suite, `presets/qwen4-35b-a3b-fast.sh`)**:
  - **DSpine2**: `34.79` (W1) -> `34.02` (W3) -> `33.52` (W4) -> **`33.07 ms/rd`** (W5).
  - **DFlash2**: `31.23` (Base) -> `30.65` (W4) -> **`30.48 ms/rd`** (W5).
- **262K NIAH Gate on DSpine2 (`presets/qwen4-35b-a3b-fast.sh --spec dspine --draft-model ...`, `niah_gate.py --max-context 262144 --needles 2048 --runs 1 --seed 1234 --reasoning-effort medium`)**:
  - **PASS (`2048/2048`, `100.0%`, `dup=0`, `wrong=0`, `finish=stop`)**; cold 171K calibration prefill **`17.3s` (`9.91k tok/s`)**; Run 1 hybrid-snapshot TTFT `126 ms`, `65,277` output tokens (`38,703` reasoning + `26,574` answer) in **`3m 1.5s`** at **`360.3 tok/s`** overall (`91.0%` mixed speculation acceptance: `99.6%` n-gram, `78.1%` non-ngram DSpine2).
