# GB10 Changelog — 2026-12-26

## Commit range & accounting

- **Upstream sync base (`origin/main`)**: `eec44a906` (incorporating `7c4178afd`, `29fddce4c`, `2aded7b93`, `81cb19f8b`, and `eec44a906` on top of `82500f473`).
- **PR #40 branch**: `feat/muse-dspine` (merged `origin/main` at `c0b84c22b`, preserving the one-preset/one-recipe-per-model structure).
- **Excluded toolkit**: `cuda-kernel-toolkit/` is intentionally excluded from file-by-file enumeration.
- **Discarded experiments (not merged)**: per-row MXFP4 W1 bit-plane repack (`88.9–94.8` vs `97.3 tok/s` raw W1 on NemoChonk DFlash2) and streaming top-2048 DSA indexer (`-2.3%` to `-4.5%` vs `QsaBlk8Pool` at 16K–64K).

## Architectural rationale ("Why")

- **Unified 128 GiB GB10 (`sm_121a`) UMA & quality-preserving defaults**: NemoChonk-Nano uses `max-context = 1048576` with `max-concurrency = 4` and `kv-capacity = "auto"` over `origin/main`'s dynamic shared CUDA VMM KV pool (`2 MiB` granularity), keeping GDP state, FP8 scales, indexer `cached_idx`, and DFlash2 cyclic rings statically resident for CUDA Graph pointer stability.
- **Exact target LM head vs 3-bit hot drafter**: Unlike `origin/main` `eec44a906` (which defaults `INFERNIX_TIERED_LM_HEAD=1` on the target), NemoChonk defaults `INFERNIX_TIERED_LM_HEAD=0` on target verification to prevent multilingual degradation while still building the 32K 3-bit hot + 1-bit cold Had-32 index strictly for DFlash2 draft proposals (`+2.58%` geometric-mean `tg128`, winning `7/9` cells in same-binary `llama-benchy runs=3` A/B).
- **Always-thinking Mistral V15 contract**: NemoChonk maps `enable_thinking=false` / `reasoning_effort="none"` to `"low"` effort and always opens `[THINK]` in its own output (`starts_in_reasoning == false`), so both `PromptSummary::allows_reasoning` (from `origin/main` `81cb19f8b`) and `translate.cpp` keep `thinking.budget`, `thinking_answer_room`, and `thinking.loop` active.
- **Official Mistral 5 sampling**: `temperature = 1.0`, `top-p = 1.0`, `top-k = 0`, `min-p = 0.005` avoids the loop risk and lower DFlash2 acceptance seen with `top-p = 0.95` (`28.5% / 1.93 tok/rnd / 65.3 tok/s` vs `25.4% / 1.77 / 61.4 tok/s` on Italian prose).

## Subsystem breakdown

| Subsystem | Action | Files & changes |
|---|---|---|
| Core runtime & serving | `M` | `src/serve/translate.cpp` (keep `thinking.budget` / `thinking.loop` active on `NemoChonkForCausalLM` even if `enable_thinking=false`); `origin/main` `81cb19f8b` provides `PromptSummary::allows_reasoning` in `include/infernix/types.h` and `src/serve/generation_service.cpp`. |
| NemoChonk model & frontend | `M` | `src/models/nemochonk/frontend/output_session.cpp` (reasoning-loop guard + drop unhandled Tekken control tokens such as `<SPECIAL_...>`, `[INST]`); `src/models/nemochonk/execution/{parameters.h,parameters.cpp,forward.cpp}` (decouple `tiered_head_for_target` default `false` from DFlash2 32K 3-bit hot drafter index; retain `origin/main` tiered MTP path). |
| Tests & quality tools | `M` | `tests/models/nemochonk/test_output_session.cpp` (loop-guard and special-token tests); `tests/ops/test_mxfp4_moe.cpp` (align `do_budget` oracle in both `run_draft_prune_case` and `run_prefill_draft_prune_case` with kernel top-1 non-base protection); `tools/quality/han_contamination_gate.py` (probe `reasoning_effort=none` and size always-thinking CJK controls to `max(max_tokens, 1024)`). |
| Presets, recipes & docs | `M` | `presets/nemochonk-nano.sh`, `recipes/nemochonk-nano.toml` (clean lossless env defaults, official `1.0 / 1.0 / 0.005` sampling, `reasoning-loop = "conclude"`, `thinking_answer_room` enabled, `max-context = 1048576`, `kv-capacity = "auto"` over shared VMM KV pool); `README.md`, `docs/{installation,inkling2-mini,muse-glimmer}.md`, `presets/README.md`, `recipes/README.md`, and updated lane/1M preset recipes. |

## Verification evidence (GB10 `sm_121a`, CUDA 13 aarch64)

- Pre-merge NemoChonk validation: `infernix_nemochonk_{decode,program,engine,vision}_real_test` PASS, `infernix_mxfp4_moe_{test,a4_test,budget_test}` PASS (after oracle fix), `italian_quality_probe` 8/8 PASS (0 loops, 0 leaks, 0 Han, 0 empty replies), `han_contamination_gate` 0/60 Han (60/60 visible `content`, 4/4 CJK positive controls PASS), NIAH 32K & 128K 32/32 PASS (`finish=stop`).
- Post-merge full build & 17-target CTest gate + `--plan` checks recorded in the PR #40 update.

## Rebase conflict resolution policy

- **One preset/recipe per model**: keep `presets/nemochonk-nano.sh` and `recipes/nemochonk-nano.toml` (delete upstream `presets/nemochonk-nano-fast.sh` and `recipes/nemochonk-nano-mtp.toml` on sync).
- **LM head policy**: preserve `tiered_head_for_target = false` default on NemoChonk target with 32K 3-bit hot rows on DFlash2 draft proposals, while accepting upstream `tiered_lm_head.cu` kernel fixes and VMM KV pool hardening.
- **Serving & reasoning**: prefer model-neutral `PromptSummary::allows_reasoning` from `origin/main` over hardcoded architecture checks where equivalent.

## Muse Glimmer 1.5 30B GB10 optimization campaign (M0 → M5)

### Changes kept (`10` files, `+200 / -92`, `0` new stack/local spills)

| Subsystem | Action | Files & changes |
|---|---|---|
| NVFP4 shapes & TMA cutoff | `M` | `src/ops/linear/nvfp4/shapes/muse_glimmer.cu` (`down [6656,19968]` A4: `T<=16 -> T16R64`, `T<=32 -> T32R64`, `T<=128 -> T128R128Resident`, `T>128 -> TMA`; `qkvg [8704,6656]` & `output [6656,4096]` `launch_invariant`: `w8` `sliced_k` through `T=32`, `nvfp4_linear_invariant_ring<Geometry, 8>` for all `T>32` removing the `T>128 -> sliced<64,8,1>` cliff); `src/ops/linear/nvfp4/nvfp4_static_a4.h` (`nvfp4_n6656_k19968_tma_layout` threshold `1152 -> 256`). |
| Fused decode/verify MLP | `M` | `include/infernix/ops/linear_swiglu.h` (`kRoundedMlpFusedMinTokens = 1`); `src/ops/linear_swiglu/nvfp4/nvfp4_rounded_mlp_fused.cu` (extend `rounded_mlp_fused_nvfp4` to `T=1..255` via MMA + `SwiGluA4PlanesEpilogue<1, ..., RoundedSwiGluProduct>`, using `T128R128Pipelined` at `T=129..255` for `0` spills); `src/models/muse_glimmer/execution/trunk.cpp` (guard `apart` with `if constexpr (ops::kRoundedMlpFusedMinTokens > 1)`); `tests/ops/linear/test_nvfp4_muse.cpp` (expand fused MLP test widths to `1..1160`). |
| Prefill chunk & elementwise | `M` | `src/models/muse_glimmer/execution/text_kernels.cu` (vectorize `qkv_rows_kernel` to 4 heads/CTA, 1 warp/head, `uint2` loads/stores, warp-local RoPE and INT8-G64 reduction with zero `__syncthreads()`, preserving `block_sum` order; drop unused `qk_feature`); `src/models/muse_glimmer/execution/residual_rms_fused.cu` (reuse `hold[]` so `branch` is read once in `post_residual_next`, preserving exact BF16 order); `recipes/muse-glimmer-1.5-30b.toml` (`prefill-chunk = 2048`, max supported Muse chunk; drop stale unlinked comment); `docs/installation.md`. |

### Rejected / reverted experiments (not left in tree)

- **`Wide<6656>::kPassTiles = 4` (`src/ops/screened_head/screened_head_wide.cu`)**: spilled `REG:254 STACK:72` in `infernix_cuda_stack_check` (`xr[13][4]` takes 208 regs/thread); immediately reverted (`Tiles=3` stays `REG:244 STACK:0`).
- **`T128R128Resident` fused MLP epilogue at `T=129..255`**: spilled `STACK:16/24`; replaced with `T128R128Pipelined` (`0` spills).
- **`ngram-draft-tokens = "auto"` default**: `+0.5%` on `muse_2k.json` (`78.8` vs `78.4 tok/s`, same `36` rounds / `219` accepted); left opt-in.

### Measured results (GB10 `sm_121a`, CUDA 13 aarch64)

- **Cold-L2 microbenchmarks (`infernix_linear_bench --flush-mib 32`)**:
  - `down [6656,19968] A4`: `T=40..64` `544.6–562.0 -> 362.3–367.6 us` (`-33.5%` to `-34.6%`); `T=96` `695.7 -> 372.5 us` (`-46.5%`); `T=128` `809.8 -> 383.8 us` (`-52.6%`); `T=192` `1072.2 -> 473.9 us` (`-55.8%`); `T=512..1152` `-5.3%` to `-24.4%`.
  - `qkvg [8704,6656] A16-invariant`: `T=20..32` `273–274 -> 173.9–223.0 us` (`-18.4%` to `-36.6%`); `T=256..2048` `1691.6–13591.6 -> 554.8–5312.3 us` (`-60.9%` to `-68.0%`).
  - `output [6656,4096] A16-invariant`: `T=16` `77.7 -> 73.5 us` (`-5.4%`); `T=20..32` `138.1–147.3 -> 81.7–106.5 us` (`-27.7%` to `-40.8%`); `T=256..2048` `788.3–6393.6 -> 264.0–1971.3 us` (`-66.5%` to `-69.2%`).
- **Deterministic CLI (`muse_2k.json`, `max-new=256, seed=42, temp=0.0`)**: prefill `3.06k` (`chunk=512`) / `3.83k` (`chunk=2048`) → `4.11–4.15k tok/s` (`+35%` vs `chunk=512`); decode `74.7 -> 78.4–79.4 tok/s` (`+5.0%` to `+6.3%`, `37 -> 36` rounds, `217 -> 219` accepted). 8K prompt prefill: `3.50k` (`chunk=512`) → `4.14k tok/s` (`+18.3%`).
- **`llama-benchy` M0 → M5 (`--tokenizer gpt2 --pp 2048 --tg 128 --runs 2`, exact coherence match `EXACT_MATCH_M0=True`)**:
  - `pp2048`: `c1 d0` `2902 -> 3377` (`+16.4%`), `c1 d8192` `3050 -> 3889` (`+27.5%`), `c1 d16384` `2959 -> 3783` (`+27.9%`), `c2 d0` `2879 -> 3350` (`+16.4%`), `c4 d0` `2765 -> 3290` (`+19.0%`), `c2 d8192` `3052 -> 3847` (`+26.1%`), `c4 d8192` `3019 -> 3800` (`+25.9%`).
  - `tg128`: dominated by unseeded `temperature=1.0` acceptance variance across random text slices (`mean_acc` `49.3%` in M0 vs `39.4%` in M5); server-side `d0` mean `ms/round` `97.6 -> 95.6 ms` (`-2.0%`), `d8k` `97.5 -> 98.5 ms` (`+1.0%`), `req#4` coherence `55.5 -> 62.0 tok/s` (`+11.7%`), `req#1` `49.2 -> 48.9 tok/s` (M5 auto-widened trees from `1,444` to `2,441` drafted cols after faster wide `down`).
- **Verification**: `infernix_cuda_stack_check` PASS (`0` spills, `11,936` kernels), `infernix_muse_glimmer_text_kernels_test` PASS, `infernix_screened_head_test` PASS, `infernix_linear_nvfp4_muse_test` PASS (`T=1..1160`), `infernix_muse_glimmer_text_forward_real_test` PASS (`82.45s`), `infernix_muse_glimmer_lossless_real_test` PASS (`456.35s`), `./presets/muse-glimmer.sh --plan` PASS (`1,048,576` tokens/lane, `42.2 GiB` remaining). Skipped: `infernix_muse_glimmer_residual_rms_fused_test` (`cc == 120` guard) and `infernix_muse_glimmer_program_real_test` (separate DFlash2 artifact env var unset).
