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
