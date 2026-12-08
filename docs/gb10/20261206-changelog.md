# GB10 (`sm_121a`) Changelog — 2026-12-06 (Qwen4-35B-A3B Non-Speculative Decode Headroom & Kernel/Runtime Optimization)

## 1. Commit Range & Accounting

- **Branch & Base Commit:** Working tree delta on `main_gb10` (base `HEAD` `e9491f24e`).
- **Total Working Tree Delta:** 22 modified tracked files (`1408` insertions, `585` deletions) + this changelog (`docs/gb10/20261206-changelog.md`); `cuda-kernel-toolkit/` unchanged/excluded; unrelated untracked workspace files untouched.
- **Affected Subsystems:** `include/infernix/ops/`, `src/models/qwen4_exp/`, `src/ops/linear_attention/gated_delta_net/`, `src/ops/offloaded_sparse_moe/cuda/`, `src/ops/hyper_connection/`, `src/ops/qsa/`, `src/ops/linear/{q8,nvfp4,bf16}/`, `src/ops/{kernel,launcher}/`, `tests/ops/`, `bench/ops/`, `tools/quality/`, `tests/quality/`, `tools/run_qwen4_35b.sh`.
- **Ratchet Gate Status:** `infernix_cuda_stack_check` passed (`1.82s`, `0` over allowed `STACK` / `LOCAL`), plus linked `infernix-serve` SASS audit confirming `0` pre-`ACQBULK` producer-dependent loads in `hc_*`, `qsa.cu`, `sampling.cuh`, and `wide_expert.cu`.
- **Oracle & Behavioral Qualification:** All affected CTest targets passed, including the 13 Turn-2 suites plus `infernix_gated_delta_net_replay_record_conv_test` (with new `Hv = 32` eager + PDL graph cases, `4.37s`), `infernix_gated_delta_net_test` (`24.69s`), `infernix_hyper_connection_test` (`29.54s`), `linear_q8_a16 --shape 9856 2048`, and `linear_nvfp4_a16 --shape 2048 4096`, plus Python `py_compile` & `tests/quality/test_han_contamination_gate.py`.

---

## 2. Architectural Rationale ("Why")

Targeting maximum non-speculative (`spec=none`, `ngram_draft_tokens=0`, no MTP or DFlash2) decode throughput for `Qwen4ExpForCausalLM` (`Qwen4-35B-A3B-NVFP4-FastQ-RHT16-Infernix`, `H=2048`) on NVIDIA DGX Spark GB10 (`sm_121a`, 48 SMs, 24 MiB L2, 128 GiB unified LPDDR5X at `243.1 GB/s` sustained read / `220.3 GB/s` copy RW):

1. **48-SM PDL Early-Trigger Sizing (`<= 24` CTAs in `moe_layer.cu`, `bf16_general.cu`, `sampling.cuh`):**
   - `pdl::enter()` calls `trigger_dependents()` before `wait_for_dependencies()` only when `2 * grid <= sm_count()` (`<= 24` CTAs on GB10).
   - `combine_inject_vec8_kernel` (`!fused_next_norm`) now spreads across `8..24` CTAs (`threads = 32 / 64 / 128` when evenly dividing `vec_elems`) instead of `(1, 1)` on 1 SM, keeping `<= 24` CTAs so the downstream HyperConnection mixer starts preloading immediately.
   - `bf16_skinny_gemv_kernel` on `N <= 96, K <= 2048` (e.g., 30x GDN control `[64, 2048]`) uses `Warps=4, RowsPerWarp=1, Preload=8` (`grid = 16 <= 24` CTAs), letting `recurrent_batch_update_kernel` preload FP32 recurrent state concurrently while keeping pre-wait weight loads.
   - `sampling_partial_topk_body` uses `pdl::wait_for_dependencies()` (never early-triggering) and zeroes `workspace.group_done[col]` strictly after `pdl::wait_for_dependencies()` to prevent back-to-back `ops::sample` races on `group_done[col]`.
   - **Coherent non-`.nc` PDL consumer loads:** Producer-written inputs in PDL consumer kernels (`hyper_connection_mix_fused.cu`, `qsa.cu`, `sampling.cuh`, `wide_expert.cu`) avoid `load_ldg` / `__ldg` (which lower to `ld.global.nc` and are hoisted ahead of `ACQBULK` by `ptxas 13.2` even through `pdl::after_wait_restrict`) and remove `const __restrict__` from producer-written pointer parameters, using coherent `load_vec` / direct dereference on `pdl::after_wait_restrict` aliases (or mutable `asm volatile("" : "+l"(...) :: "memory")` on intra-grid read-modify-write buffers) scoped tightly to point-of-use.

2. **7-Blocks/SM L1 Cache Preservation & OMMA Vectorization (`narrow_a4_omma.cuh`, `wide_expert.cu`, `forward.cpp`):**
   - `kOmmaMinBlocks = 7` (`336` persistent CTAs across 48 SMs) retains `16 KiB` of L1 data cache per SM (`102,400 - 7 * 12,672`); `8` blocks/SM was tested and reverted because it shrank L1 to `1 KiB` and regressed warm-L2 `T=2,8` MoE microbenches.
   - At `n_cols == 1` (`!UseXPlane`), `gate_up_omma_tile_compute` performs upfront full-CTA (`128`-thread) `x` quantization while stage-0/1 bulk weight transfers are in flight, paired with a 16-lane parallel per-column `h` quantization epilogue (`col = tid >> 4`, `j = tid & 15`). `gate_up_omma_slice` uses a generic `#pragma unroll for (int pass = 1; pass < kXPasses; ++pass)` (`static_assert(kXPasses >= 1 && kXPasses <= 4)`).
   - `plan_map_xplane_kernel` (`1x128t` warp-ballot scan, guarded on `tokens <= kMaxColumns && passes * pass_jobs <= 128`) populates `entry_map` in-place, eliminating 40 `map_entries_kernel` launches/step at `T=2..8`. `quantize_token_small_kernel` guards out-of-bounds lanes before loading and defers `x` reads past `pdl::wait_for_dependencies()`.
   - `forward.cpp` forks `early_shared` (`shared_stream`) before `projection_fp32` so `shared_swiglu + shared_down` overlap with router projection and 1-CTA `route_dispatch` instead of contending with `gate_up_omma`.

3. **1-Wave `H=2048` HyperConnection & Warp-Broadcast Scale Loads (`hyper_connection_mix_fused.cu`):**
   - `Q8Codec::load_warp` / `Q4Codec::load_warp` load 1 scale per 4 / 8 lanes via `__shfl_sync` broadcast (with `static_assert` alignment guards for `32`/`64`).
   - `hc_up_collapse_c1_kernel` (`H <= 2048 && rank <= 256`) uses `256` threads (`128` CTAs = `1.0` wave at 3 blk/SM, `REG:80 STACK:0`, with dead `valid1 > 0` branch removed) and preloads all `8` `(r, s)` `W_up` chunks before `pdl::wait_for_dependencies()`.
   - `hc_up_collapse_kernel` (`Columns == 1`) uses single-stream `Codec::load_warp` staging to hold `REG:64 STACK:0` at 2 blk/SM.
   - `hc_down_partials_v4_kernel` (`ExactColumns > 0 && kHidden <= 2048`, `!Bf16Codec`) software-pipelines `m + 1` weight loads and uses coherent `load_vec<uint4>` after `ACQBULK`.

4. **QSA `16/2` Tensor-Core Fast Path, Q8 `[9856, 2048]`, NVFP4 `[2048, 4096]`, & Pre-Staged Decode Sampling:**
   - `qsa.cu` parameterizes `sparse_gqa_columns_kernel` on `GroupHeads` (`8` for `16/2`, `12` for `24/2`), gated on `allow_fast_paths` (`--reproducible` preserves exact FP32 SIMT `attention_kernel`).
   - `q8/shapes/n9856_k2048.cu` keeps `FastSliced8`'s bit-exact `KWarps=4` reduction order while enabling `Stages=2` double-buffered `cp.async` (`Q8A16SlicedKMmaSchedule<8, 4, 2, 4, ..., 2048>`) for `T=2..8` (`Stream<4, 4>` at `T=1`), and adds `FastSliced16` (`<16, 8, 2, 2>`) and `FastSliced32` (`<32, 8, 1, 2>`) with programmatic dependency for `T=9..32` across both `select_q8_n9856_k2048_fast` and segmented `q8_qsa_group_n9856_k2048`.
   - `nvfp4/shapes/n2048_k4096.cu` switches `T=2..8` to 1-wave `RowTiles=1` `nvfp4_linear_a16_sliced_k_dyn<Geometry, Nvfp4SlicedInstance<8, 8, 2>>` (`128` CTAs at `3` blk/SM = `144` CTAs/wave) with identical K-reduction order.
   - `gated_delta_net_replay_record_conv` (`include/infernix/ops/gated_delta_net.h`, `src/ops/linear_attention/gated_delta_net/replay.cpp`, `src/models/qwen4_exp/execution/forward.cpp`) opens fused conv+gating+replay-record execution to `Hv = 32` (`Qwen4-35B-A3B`, `C = 8192`) for speculative MTP verify (`W <= 32`), verified bit-exact against the composed 3-kernel path.
   - `program_impl.h` pre-stages `SamplingConfig` before `run_decode` on non-gated, non-grammar-constrained (`!any_grammar_constrained`) decode rounds and reuses `io_device_.p + io_layout_.positions`, preserving XGrammar mask CPU overlap on constrained rounds while removing post-`lm_head` `upload_pinned` barriers on unconstrained decode.

---

## 3. Subsystem Breakdown

- `M include/infernix/ops/gated_delta_net.h`, `M src/ops/linear_attention/gated_delta_net/replay.cpp`, `M tests/ops/test_gated_delta_net_replay_record_conv.cpp`: Enable and oracle-verify `Hv = 32` (`C = 8192`) `gated_delta_net_replay_record_conv` eager + PDL graph execution.
- `M src/models/qwen4_exp/execution/forward.cpp`: Early `shared_stream` fork (`early_shared`) ahead of router `projection_fp32`, and `(NV == 32 || NV == 48)` gate on `replay_conv`.
- `M src/models/qwen4_exp/program/program_impl.h`: Pre-staged `SamplingConfig` upload before `run_decode` (`SampleCall` parameter struct, guarded on `!gated && !any_grammar_constrained`) and reused `io_device_.p + io_layout_.positions` logical positions.
- `M src/ops/offloaded_sparse_moe/cuda/narrow_a4_omma.cuh`: Upfront full-CTA `n_cols == 1` `x` quantization, 16-lane `h` epilogue, unified `kOmmaMinBlocks = 7` constant, deduplicated `!split_in` K-loop, `#pragma unroll` `kXPasses` loop (`1..4`), `pdl::after_wait_restrict` barriers on `gate_up_omma_persistent_kernel`, and documented `down_omma_persistent_kernel` ordering invariant.
- `M src/ops/offloaded_sparse_moe/cuda/moe_layer.cu`: Multi-SM `combine_inject_vec8_kernel` launch sizing (`<= 24` CTAs, `vec_elems` divisibility checks) and `pdl::after_wait_restrict` input aliases.
- `M src/ops/offloaded_sparse_moe/cuda/wide_expert.cu`: Fused `plan_map_xplane_kernel` guarded by `tokens <= kMaxColumns && passes * pass_jobs <= 128`, plus post-wait guarded `x` load via `pdl::after_wait_restrict` in `quantize_token_small_kernel`.
- `M src/ops/hyper_connection/hyper_connection_mix_fused.cu`: Warp-broadcast `Codec::load_warp` with `kHidden` alignment `static_assert`s, `hc_up_collapse_c1_kernel` (`kHidden <= 2048`, dead `valid1 > 0` branch removed), `hc_down_partials_v4_kernel` weight pipelining, single-stream `Codec::load_warp` staging in `hc_up_collapse_kernel` (`STACK:0`), and coherent non-`.nc` `load_vec` / direct-dereference reads on `pdl::after_wait_restrict` producer-written inputs.
- `M src/ops/qsa/qsa.cu`: `GroupHeads=8` specialization for `sparse_gqa_columns_kernel` gated on `allow_fast_paths`, and removed `const __restrict__` + point-of-use `pdl::after_wait_restrict` on producer-written pointers.
- `M src/ops/linear/q8/shapes/n9856_k2048.cu`, `M src/ops/linear/q8/q8_shapes.h`, `M src/ops/linear/q8/q8_dispatch.cpp`: Double-buffered `FastSliced8` (`<8, 4, 2, 4>`) at `T=2..8` plus `FastSliced16` (`<16, 8, 2, 2>`) / `FastSliced32` (`<32, 8, 1, 2>`) at `T=9..32` across `select_q8_n9856_k2048_fast` and segmented `q8_qsa_group_n9856_k2048`.
- `M src/ops/linear/nvfp4/shapes/n2048_k4096.cu`: `RowTiles=1` `Nvfp4SlicedInstance<8, 8, 2>` (`nvfp4_linear_a16_sliced_k_dyn`) at `tokens <= 8`.
- `M bench/ops/hc_mix_fused_bench.cu`: Added `--hidden 2048|2560` benchmark support (`rank = 256|320`).
- `M src/ops/linear/bf16/bf16_skinny.cuh`, `M src/ops/linear/bf16/bf16_general.cu`: Programmatic PDL consumer launch + weight preload and `Warps=4, Preload=8` (`16 <= 24` CTAs) for `N <= 96, K <= 2048`.
- `M src/ops/launcher/sampling.cu`, `M src/ops/kernel/sampling.cuh`: `pdl::launch_consumer` in `sample_batch` with `pdl::wait_for_dependencies()`, post-wait `SamplingConfig` read, post-wait `group_done[col] = 0` initialization, and coherent `pdl::after_wait_restrict` / mutable asm barriers on producer-written buffers and intra-grid workspace.
- `M tools/quality/han_contamination_gate.py`, `M tests/quality/test_han_contamination_gate.py`, `M tools/run_qwen4_35b.sh`: Contamination-gate fixes/tests and launcher `--help` header + `--default-max-tokens` sync.

---

## 4. Verified Results & Rebase Conflict Resolution Policy

- **Verified Op Microbenchmark Improvements (`infernix_linear_bench --routes fast --flush-mib 32`, Before `<8,4,1,4>` / `RowTiles=2` -> After `<8,4,2,4>` + `FastSliced16/32` / `RowTiles=1` on idle GB10):**
  - `Q8 [9856, 2048]` Graph (`--graph-calls 16`): `T=2..8`: `32.24–32.95 µs` -> **`26.29–30.26 µs`** (`-8.2% to -18.5%`, up to `817.5 GB/s` warm graph; MTP `T=5`: `32.52 -> 28.45 µs`, `-12.5%`); `T=9..16`: `36.65–39.99 µs` -> `36.46–40.94 µs` (and `q8_qsa_group_n9856_k2048` accelerated from `MmaR64x16T48K128A1`); `T=17..32`: parity (`45.57–62.40` vs `45.56–64.31 µs`). Eager cold `T=2..8`: `99.04–101.44 µs` -> **`97.12–99.97 µs`**.
  - `NVFP4 [2048, 4096]` Graph (`--graph-calls 16`): `T=2..8`: `18.29–18.69 µs` -> **`16.63–17.08 µs`** (`-6.7% to -10.0%`, up to `286.5 GB/s`). Eager cold: parity (`24.38 µs`).
- **Verified End-to-End `infernix_bench` (`HEAD` -> Post-Fix Before -> Final Speedup After, `INFERNIX_EXPERTS_ON_GPU=1 --kv-dtype int8 --expert-a4-activations --ngram-residency ram` on idle GB10):**
  - `c1 tg128` (`5` reps): `82.96 ± 0.07` (`HEAD`) -> `85.30 ± 0.07` (Post-Fix) -> **`85.94 ± 0.25 tok/s`** (`batch out 85.60 ± 0.25`, **`+0.75%`** vs Post-Fix / **`+3.59%`** vs `HEAD`).
  - `c1 pp4096+tg128` (`5` reps): prefill **`6183.27 ± 12.87 tok/s`** (`6192.90 ± 23.20` Post-Fix), decode `80.49 ± 0.08` (`HEAD`) -> `83.04 ± 0.08` (Post-Fix) -> **`83.78 ± 0.07 tok/s`** (`+0.89%` vs Post-Fix / `+4.09%` vs `HEAD`).
  - `c2 tg128` (`3` reps, `cuda_graph`): `129.84 ± 0.17` (Post-Fix, `65.53`/row) -> **`131.95 ± 0.02 tok/s`** batch out (**`66.63 ± 0.01`/row**, `+1.63%`).
  - `c4 tg128` (`3` reps, `cuda_graph`): `183.58 ± 0.16` (`HEAD`) -> `189.22 ± 0.16` (Post-Fix, `48.16`/row) -> **`189.85 ± 0.13 tok/s`** batch out (**`48.29 ± 0.03`/row**, `+0.33%` vs Post-Fix / `+3.42%` vs `HEAD`).
  - `c1 --spec mtp --draft-tokens 4 --lm-head-draft tg256` (`5` reps): `123.80 ± 0.05` (Post-Fix, `spec acc = 0.3994910941`, `495/0`) -> **`124.29 ± 0.10 tok/s`** (`batch out 123.64 ± 0.10`, **`spec acc = 0.3994910941`**, `495/0` — bit-exact acceptance, `+0.40%` speedup).
  - `c1 --spec mtp --draft-tokens auto --ngram-draft-tokens 31 --ngram-min-match 8 --lm-head-draft tg256` (`5` reps): `159.46 ± 8.76` (`spec acc 0.7606`, `407/63`) -> **`163.14 ± 9.78 tok/s`** (`batch out 161.84 ± 9.58`, `spec acc 0.7098`, `398/60`, `+2.31%`).
  - `infernix_bench` `c1 --json-object tg128` (`3` reps, Turn-2 check): **`84.75 ± 0.82 tok/s`** (`batch out 74.65 ± 1.14`, grammar constraint overlapped).
  - Rejected & pruned sub-candidates during tuning: `hc_down_partials_v4_kernel` `ExactColumns=1` (`H=2560` `Q8Codec` `STACK:8..16` spill, eager warm regression `21.98 -> 25.95 µs`), `hc_up_collapse_v4_kernel` `SingleChunk=true` (`Q4Codec` `STACK:8` spill + `T=2..4` eager/graph regression), `Q8 [9856, 2048]` `FastSliced8 <8, 16, 1, 1>` (`KWarps=16` altered MTP verify `spec acc` `0.39949 -> 0.37073`) and `FastSliced16 <16, 16, 2, 1>` (graph regression `36.65–39.99 -> 40.68–51.50 µs`), and `NVFP4 [2048, 4096]` `<32, 4, 2, 2>` at `T=25..32` (`22.00–22.65 -> 24.43–25.08 µs` graph regression).
- **Rebase Conflict Resolution Policy:**
  - Preserve GB10 `48`-SM wave and PDL early-trigger thresholds (`<= 24` CTAs in `moe_layer.cu` / `bf16_general.cu`, `128`-CTA single-wave `hc_up_collapse_c1_kernel`, `128`-CTA `RowTiles=1` in `n2048_k4096.cu`, `kOmmaMinBlocks = 7` in `narrow_a4_omma.cuh`) over upstream `170`-SM RTX 5090 constants.
  - Preserve `--reproducible` (`allow_fast_paths`) gating on `GroupHeads=8` in `qsa.cu` and `tokens <= kMaxColumns` guard in `wide_expert.cu`.
  - Preserve coherent non-`.nc` loads on `pdl::after_wait_restrict` producer-written buffers (`hyper_connection_mix_fused.cu`, `qsa.cu`, `sampling.cuh`, `wide_expert.cu`), `!any_grammar_constrained` prestage guard in `program_impl.h`, `pdl::wait_for_dependencies()` + post-wait `group_done[col] = 0` ordering in `sampling.cuh`, and `infernix_cuda_stack_check` `0`-spill invariants.
