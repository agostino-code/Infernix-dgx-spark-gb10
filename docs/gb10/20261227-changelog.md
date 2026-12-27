# GB10 (`sm_121a`) Post-Rebase Campaign Changelog — 2026-12-27

## 1. Commit Range & Accounting

- **Upstream base (`origin/main`)**: `fa09c9ef0` → `cdb0b6a2b` (`eugene-kamenev/Infernix-dgx-spark-gb10`), plus `origin/muse-dspine-rebased` (`a6f802524`)
- **Prior GB10 HEAD**: `d705baacd` → `415a46acb` → `fa3a10b7a` (`feat/muse-dspine`, `fork/main`)
- **Delta (`415a46acb..fa3a10b7a`)**: `78` files changed, `+3,578` / `-831` lines (`0` new CUDA stack/local spills)
- **Upstream reference inspected (`upstream/main`)**: `94d81ae0b` → `8c5ab1eee` (`wallawalla47/infernix`)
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

### Track 4 — Upstream Fixes (PR #49), Muse Video Decoding & `origin/muse-dspine-rebased` Integration
- **PR hygiene**: Closed umbrella PR #40 on `eugene-kamenev/Infernix-dgx-spark-gb10` (indexed merged PRs #43/#44/#45 and open `MERGEABLE` split PRs #46/#47/#48/#49). Fixed C++20 dangling-temporary UB and constrained ATEM assertions in `tests/models/muse_glimmer/test_frontend.cpp` (also pushed to PR #48).
- **Upstream `8c5ab1eee` bugfix ports (`PR #49` -> `origin:main` + cherry-picked onto `feat/muse-dspine`)**:
  - **`M` Qwen4Exp prefix cache (`7e334a9ad` / `89813faf8`)**: `src/models/qwen4_exp/program/prefix/{call_plan.h,call_plan.cpp,prefix_program.cpp}` & `tests/models/qwen4_exp/{test_call_plan.cpp,test_prefix_cache_real.cpp}` — leave a snapshot where a prompt from the root parts from cached blocks.
  - **`A`/`M` Vision `HostRows` pageable fallback (`e86077649` / `1a1018674`)**: `src/models/host_rows.{h,cpp}`, `tests/models/test_host_rows.cpp`, `src/models/qwen3_5/execution/{vision.cpp,vision_overlay.{h,cpp}}`, `src/models/inkling2/program/program.cpp`, `src/models/muse_glimmer/program/program.cpp`, `src/models/nemochonk/program/program.cpp` — keep serving when waiting picture rows cannot be page-locked while preserving GB10 UMA `device_buffer` zero-staging.
  - **N/A**: `upstream/main` `afa0254b0` (`stop_token_ids` 256-entry cap) does not apply because `src/serve/openai_chat_request.cpp` does not expose `stop_token_ids`.
- **`A`/`M` Muse Glimmer video decoding (`b59cfbdca`)**: Wired `decode_selected_video` and `VideoFit` (`src/media/decode/{decode.{h,cpp},jpeg_decode.cpp,resize.{h,cpp},round_even.h}` and `src/models/muse_glimmer/vision/{media_cpu.{h,cpp},video_codec.cpp}`). `infernix_media_decode_test` and `infernix_muse_glimmer_frontend_test` (with real Muse tokenizer metadata) pass 100%.
- **`M` `origin/main` (`ef5c6c827`, `cdb0b6a2b`) + `origin/muse-dspine-rebased` (`3ccff0dc3`, `a6f802524`) synthesis (`b2e9ea79d..fa3a10b7a`)**:
  - NemoChonk hardened loop-guard / special-token accounting & CJK gate (`b2e9ea79d`, `c4429661d`, `fa3a10b7a` aligning regression tests to `models::kLoop*` thresholds while preserving constrained tool streaming).
  - Qwen4Exp batch-aware post-DFlash2 n-gram pricing (`adf692eb5`, preserving `kDSpineMultiRowWidth`).
  - Token constraint `log_mass`, ablation gate, and runtime wiring (`f90c0950f`, removing redundant `muse_glimmer_link_shim.cpp` since `prefix_pressure.cpp` defines `HostPressure`).
  - Combined Muse GB10 prefill/decode kernels (`050f142b0`): Eugene's `rounded_mlp_fused_nvfp4_from_residual` (`live >= 64`), `try_fused_column_terms` + `launch_qkvg_column_terms` (`rows > 128`), TMA `rg16_linear.cu` `tile_kernel` from `T=1`, double-buffered `T24R32S2A1`/`T32R32S2A1`/`T64R64S2A1` sliced-K, `64x128` Grouped-raster ring (`T > 128`), `nvfp4_scaled_two_pairs_bf16_f16scale`, `nvfp4_div_e4m3_rn`, and `T <= 512` `Tiled128` down layout synthesized cleanly alongside our `GroupMajor=true, SlicesPerStage=4` quad-slice ring (`T <= 128`), zero-spill `Wide<6656, 4>` screened head, zero-spill `expand_unit<Split=true>`, and global `!call.window` full-SM tree-decode.
- **Verification (GB10 `sm_121a`, CUDA 13 aarch64)**:
  - `18/18` CTest PASS (`infernix_cuda_stack_check` **0 new spills**, `infernix_muse_glimmer_residual_rms_fused_test`, `infernix_linear_nvfp4_muse_test`, `infernix_nvfp4_a16_slice_ring_test`, `infernix_linear_nvfp4_a4_test`, `infernix_linear_nvfp4_a16_test`, `infernix_linear_swiglu_nvfp4_test`, `infernix_rg16_linear_test`, `infernix_screened_head_test`, `infernix_token_constraint_test`, `infernix_muse_glimmer_target_attention_mma_test`, `infernix_muse_glimmer_draft_policy_test`, `infernix_qwen4_exp_speculative_test`, `infernix_qwen4_exp_call_plan_test`, `infernix_host_rows_test`, `infernix_media_decode_test`, `infernix_serve_options_test`, `infernix_nemochonk_fast_paths_test`).
  - Tokenizer/quality tests PASS: `infernix_muse_glimmer_frontend_test`, `infernix_nemochonk_output_session_test`, `tests/quality/test_han_contamination_gate.py` (`13/13`).
  - Real 19.3 GB artifact GPU test: `infernix_muse_glimmer_text_forward_real_test` **PASS (`76.49 s`)**; `./presets/muse-glimmer.sh --plan` **PASS** (`1,048,576` tokens/lane, `41.8 GiB` remaining).
- **Combined Muse Glimmer 1.5 30B E2E `llama-benchy` (`./presets/muse-glimmer.sh`, `--tokenizer gpt2 --pp 2048 --tg 128 --runs 2 --no-cache`, R2 `724bf6e06` → Combined `fa3a10b7a`, Coherence PASS)**:
  - `pp2048` (`+4.4%` to `+7.7%` across every cell):
    - `d0`: `c1` `3,386 → 3,536.6` (`+4.4%`), `c2` `3,286 → 3,538.5` (`+7.7%`), `c4` `3,336 → 3,541.6` (`+6.2%`)
    - `d8192`: `c1` `3,886 → 4,113.0` (`+5.8%`), `c2` `3,860 → 4,108.2` (`+6.4%`), `c4` `3,835 → 4,106.2` (`+7.1%`)
    - `d16384` `c1`: `3,799 → 3,993.2` (`+5.1%`); `d32768` `c1`: `3,764.8` tok/s (`TTFT 8,295.5 ms`)
  - `tg128` (unseeded `temperature=1.0`, subject to corpus acceptance variance):
    - `d0`: `c1` `65.4 ± 17.9`, `c2` `147.5 ± 60.3` (`190.5` peak), `c4` `135.5 ± 10.2` (`240.0` peak)
    - `d8192`: `c1` `143.1 ± 26.4`, `c2` `110.3 ± 11.1` (`173.5` peak), `c4` `111.1 ± 13.3` (`192.0` peak)
    - `d16384` `c1`: `81.4 ± 23.9`; `d32768` `c1`: `46.2 ± 3.9`
  - Deterministic greedy probe (`temperature=0.0, seed=42, max_tokens=192`, `cache_prompt=false`): `d0` (`223` tok) **`83.7 tok/s`** decode; `d8k` (`8,154` tok) **`4,180.4 pp t/s`** / `43.1 tg t/s`; `d32k` (`32,059` tok) **`3,794.8 pp t/s`** / **`49.3 tg t/s`**. Session aggregate across 57 requests: `4.12k` prefill, `108.0 tok/s` decode (`5.81 acc/rnd`, `23.2%` DFlash2).

## 4. Rebase Conflict Resolution Policy

- Preserve GB10 UMA defaults, `INFERNIX_EXPERTS_ON_GPU=1`, `hc_mix_fused` SIMT at `T=1..4` paired with `hc_mix_mma` at `T=5..16` (and `bf16_p12` at `T=1..16`), zero-spill `expand_unit<Split=true>`, global `!call.window` full-SM `nodes` splits, hybrid `nvfp4_invariant_ring` (`GroupMajor=true, SP=4` for `T<=128` + `64x128` Grouped-raster for `T>128`), and `HostRows` UMA zero-staging with pageable fallback.
- Preserve `sm_120` + `sm_121a` multi-target compatibility and upstream legacy presets/recipes in all upstream-facing PRs.
