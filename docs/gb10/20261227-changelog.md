# GB10 (`sm_121a`) Post-Rebase Campaign Changelog — 2026-12-27

## 1. Commit Range & Accounting

- **Upstream base (`origin/main`)**: `fa09c9ef0` (`eugene-kamenev/Infernix-dgx-spark-gb10`)
- **Prior GB10 HEAD**: `d705baacd` (`feat/muse-dspine`, `fork/main`)
- **Upstream reference inspected (`upstream/main`)**: `94d81ae0b` (`wallawalla47/infernix`)
- **Excluded toolkit**: `cuda-kernel-toolkit/` (intentionally excluded integrated tooling)

## 2. Architectural Rationale ("Why")

On NVIDIA DGX Spark GB10 (`sm_121a`, 48 SMs, 128 GiB unified LPDDR5X UMA, ~256 GB/s memory bandwidth, 100 KiB SMEM/SM, 20-core Grace ARMv9.2 CPU):

1. **48-SM tree-decode saturation (`Muse Glimmer 1.5`)**: In `target_attention_mma.cu`, the tree-decode (`Nodes=true`) split calculation `max(slots - own, slots / 2) / (blocks * kKvHeads)` assumed RTX 5090's 340 CTA slots (`170 SMs * 2`). On GB10's 96 slots (`48 SMs * 2`), `own = blocks * 4 * 2` exceeds `slots` for 48–64 node trees (`blocks = 12..16`), collapsing `splits` to `1` (`32` shared CTAs = 33% SM utilization) even though `own` CTAs execute only 1 frontier unit and exit immediately. Saturating `slots = 2 * sms` on global layers (`!call.window`) lifts global `Int8G64` tree-decode to 96 shared CTAs (100% SM occupancy) across all tree widths (`-25.2%` kernel time at `d36k`, up to `1.85x` on 32-node trees, 100% bit-exact).
2. **Zero-spill `Int8G64` `expand_unit` (`Split=true`)**: In `target_attention_mma.cu`, staging `raw[8]` (16 regs) + `scale[8]` (8 regs) across `__syncthreads()` inside the 64-key unit loop caused 6 `STL` + 6 `LDL` local-memory spills per unit on `Split=1` decode (`STACK: 16B` chain, `STACK: 24B` tree). Expanding keys `40..63` (`[10240, 16384)`, disjoint from codes `[0, 8192)` and scales `[8192, 8448)`) before `__syncthreads()` and packing the remaining 5 `__half` scales into `__half2` eliminates 100% of spills on all production `Split=1` `Int8G64` decode kernels (`STACK: 0`, zero extra SMEM, bit-exact).
3. **LPDDR5X partials traffic (rejected prefill tail cut)**: Raising `kTargetTailRows` from `8` to `64` to split `pp2048` tail blocks (`512 % 48 = 32`) regressed prefill by `+190.1 ms` (`3.61k -> 3.52k tok/s`) on GB10 because `combine_kernel` FP32 partial read/write traffic hit LPDDR5X bandwidth (`+108.6 ms` in `combine_kernel`). Reverted `kTargetTailRows` to `8`.
4. **Hyper-connection Tensor Core decode (`bf16_p12` + `Q8` `T=5..16`)**: Porting upstream `646297779`'s 8-CTA cluster BF16-pair MMA kernels (`hyper_connection_mix_mma.cu`) delivers up to `4.72x` speedup on `bf16_p12` (`H=2048, T=16`: `213.4 -> 45.2 us`) and `-14.5% .. -38.3%` on `Q8_G32_FP16` (`H=2048, T=5..16`: `26.9->23.0 us`, `28.3->23.4 us`, `42.8->26.4 us`) while keeping GB10's 222–230 GB/s SIMT fused route at `T=1..4`. Eliminating runtime-indexed `inv[r]` and setting `kMinBlocks<8, true> = 1` achieved `STACK: 0` across all 12,062 kernels in `infernix-serve`.

## 3. Subsystem Breakdown

### Track 1 — Targeted Verifications & Live GB10 Benchmarks
- `infernix_muse_glimmer_lossless_real_test`: **PASS** (`456.25 s`, real 19.3 GB artifact).
- NemoChonk 1M MTP (`./presets/nemochonk-nano.sh`, Arm C) NIAH gate:
  - `64k` (`in=43691`, 32 needles): **PASS `32/32`** (`dup=0`, `wrong=0`, `out=677`, `reas=360`, `finish=stop`).
  - `128k` (`in=87395`, 32 needles): **PASS `32/32`** (`dup=0`, `wrong=0`, `out=826`, `reas=509`, `finish=stop`).
- `Qwen4-35B-A3B` live GB10 `llama-benchy` (`pp=2048, tg=128, runs=2, d0/d8192, c=1/2/4`, post-PR #43):
  - `DFlash2-IncoAI` (default) beat `DSpine2` across every cell: `d0` `162.8/226.5/284.8` vs `139.0/188.4/260.2 tok/s` (`+9.5%..+20.2%`); `d8192` `148.8/211.8/254.1` vs `138.5/190.9/239.6 tok/s` (`+6.1%..+11.0%`).
  - `DSpine2` `INFERNIX_DSPINE_MULTIROW_WIDTH ∈ {0, 2, 3, 4, 5}` sweep confirmed default `4` (`W=3` within variance, `W=2`/`W=5` regress).

### Track 2 — Upstream `94d81ae0b` Feature Ports
- **`M`/`A` Serving (`b4fa313b0`)**: Added `src/serve/output_overlap.h`, `tests/test_output_overlap.cpp`; updated `src/serve/generation_service.{h,cpp}` to index the shorter output post-reply instead of sorting all prompt 4-grams before TTFT.
- **`A`/`M` Speculative N-gram (`343ec083d`)**: Added `src/runtime/speculative/ngram_listings.h` (`ngram_numbered_sources` `plain` extraction + `ListingText::JsonString` / `tool_listings`), delegated `src/models/qwen3_5/frontend/ngram_sources.h`, extended `tests/models/qwen3_5/test_ngram_proposer.cpp`.
- **`A`/`M` Tool-Call Argument Streaming (`6a5bfaee5`)**: Added `src/models/json_argument_stream.{h,cpp}`, `tests/models/test_json_argument_stream.cpp`; wired live constrained `ToolCallDelta` argument streaming into Inkling 2 (`src/models/inkling2/frontend/`), NemoChonk (`src/models/nemochonk/frontend/`), and Muse Glimmer (`src/models/muse_glimmer/frontend/`, ATEM `CallStream`) with unit tests.
- **`A`/`M` Hyper-Connection Tensor Core Decode (`646297779`)**: Added `src/ops/hyper_connection/hyper_connection_mix_common.cuh` and `src/ops/hyper_connection/hyper_connection_mix_mma.cu` (zero-spill `STACK:0`), wired `bf16_p12` (`T=1..16`, combined + split) and `Q8_G32_FP16` (`T=5..16`) in `hyper_connection.cu`, extended `tests/ops/test_hyper_connection.cpp` (FP64 oracle, column invariance, split, CUDA Graph) and `bench/ops/hyper_connection_bench.cu`.
- **Deferred (structurally coupled to upstream refactors)**: `aacf298a2` (interleaved vision encoding across refactored `engine_core.h`/`mistral5` programs), `3bda73b83`/`ba3137df3` (Muse 8-bit/BF16 class replies requiring split NVFP4 shape files + `nvfp4_column_encode.cuh`).

### Track 3 — Muse Glimmer GB10 Long-Context Kernel Optimizations
- **`M` `src/models/muse_glimmer/execution/target_attention_mma.cu`**:
  - Zero-spill `expand_unit<Split=true>` eliminating `STACK: 16B/24B -> 0B` on all production `Split=1` `Int8G64` decode/tree kernels.
  - Global-layer (`!call.window`) `Nodes=true` split sizing targeting all `2 * sms = 96` GB10 slots (`-25.2%` global `Int8G64` tree-decode attention at `d36k`, `201.8 -> 148.4 ms`, `36.1 -> 37.1 tok/s`, bit-exact greedy output, `infernix_muse_glimmer_target_attention_mma_test` + `infernix_muse_glimmer_text_forward_real_test` + `infernix_cuda_stack_check` PASS).

## 4. Rebase Conflict Resolution Policy

- Preserve GB10 UMA defaults, `INFERNIX_EXPERTS_ON_GPU=1`, `hc_mix_fused` SIMT at `T=1..4` paired with `hc_mix_mma` at `T=5..16` (and `bf16_p12` at `T=1..16`), zero-spill `expand_unit<Split=true>`, and global `!call.window` full-SM `nodes` splits.
- Preserve `sm_120` + `sm_121a` multi-target compatibility and upstream legacy presets/recipes in all upstream-facing PRs.
