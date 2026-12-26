# GB10 (`sm_121a`) Changelog — 2026-12-26 (Long-Context Prefill/Decode Scheduling, `QsaHier64_16` Qualification, Guarded Constrained Compact Head, Pixtral Media Cache & Telemetry Fixes)

## 1. Commit Range & Accounting

- **Branch**: `nemochonk-performance`
- **Upstream Base (`origin/main` merge-base)**: `649f1199f`
- **Parent Commit (`HEAD~1`)**: `4100643f6`
- **Commit Delta (excluding `cuda-kernel-toolkit/`)**: `25` modified tracked files (`+1838` / `-361` lines) plus this changelog (`docs/gb10/20261226-changelog.md`).
- **Excluded**: `cuda-kernel-toolkit/` is intentionally excluded from file-by-file enumeration as an integrated GPU engineering toolkit.

---

## 2. Architectural Rationale ("Why")

Live production telemetry on NVIDIA DGX Spark GB10 (`sm_121a`, 48 SMs, 128 GiB unified LPDDR5X UMA, 20-core Grace ARMv9.2 CPU) running `NemoChonk-Nano-95B-A7B-Preview-NVFP4` (`recipes/nemochonk-nano-mtp.toml`, 512 routed experts, `top_k = 10`) exposed five concrete long-context and multi-lane serving bottlenecks:

1. **Strict `decode-share` separation & concurrent 512-expert MoE prefill chunk sizing (`engine_core.h`, `program.cpp`, `nemochonk_instance.cpp`)**: `decode-share = 0.0` stays strict prefill-first (`engine_core.h` `has_tail_prefill_ready(exclude_lane_mask)` defers decode/first-output across all single-chunk, multi-chunk, and exact-reuse prefills, masking out all completing lanes of a grouped prefill batch in `commit_pending()`), and `program.cpp` gates `IdleWidePrefill` concurrent chunk shrinking and `cap_chunk_for_vision_share()` on `options.decode_share > 0.0` so `decode-share = 0.0` never leaks decode rounds or shrinks prefill chunks. When `decode-share > 0.0` is enabled for interactive sharing, `IdleWidePrefill` raises the concurrent multi-chunk cap from `2,048` to `8,192` (~1.1–1.25 s/chunk at `~6.4–7.2k tok/s` vs `3.7–4.1k tok/s` at `2,048`), preserving MoE batching while bounding decode interleaving gaps.
2. **Incremental `ik_coarse` + crossover-tuned `QsaHier64_16` qualification (`decode.h`, `forward.cpp`, `fast_paths.cpp`)**: `dsa_attention_params()` previously re-pooled `0..n_total` into a temporary arena buffer on every prefill chunk and discarded `ik_coarse_count` via `invalidate_indexer_cache()`. Incremental pooling into `state->ik_coarse` and tuning crossover thresholds (`kCoarseWarmMinN = 32768`, `kPrefillHierMinN = 49152`, shared `dsa_decode_hier_min_n() = 32768` and `dsa_decode_hier_topk()`) removes the `-0.79% / -0.66%` overhead at 16k while winning `+1.0%..+3.4%` decode and `+0.8%..+2.3%` prefill at 64k–175k (`c=1` and `c=2`). Qualified with NIAH 64k `32/32` (at 55.8k tokens) & `256/256` (`0` dup, `0` wrong) and `tool-eval-bench --short` `100/100`.
3. **Guarded `tiered_lm_head_compact` for constrained/reasoning-banned sampled decode (`sampling.h`, `sampling_device.cuh`, `sampling.cuh`, `speculative_round.cuh`, `program.cpp`)**: Tool-enabled Mistral V15 requests (84% of live traffic) ban only 2–4 control tokens during `[THINK]` and prose (`99.999%` of vocab open), yet `!any_constrained && !any_banned` forced full 262,144-vocab FP8 `output_head` projection (`805 MB` weight read/round). Checking `mask_nearly_open(..., max_banned = 8)` keeps the tiered compact head on open prose columns while separating `SamplingConfig::compact_masked_top` from per-row `SamplingConfig::nonfinite` (`d_compact_masked_top[kMaximumConcurrency]` and `d_compact_nonfinite[kMaximumConcurrency]`): any masked candidate with raw logit `>= best_legal` triggers exact full-vocab fallback on already-computed `hid_t` (restoring `d_spec_extents/lengths/anchors` before sparse fallback), while genuine `NaN`/`Inf` logits fail only the affected row(s) (`NonFiniteLogits`) without distorting masked distributions or failing healthy sibling rows at `B > 1`. XGrammar CPU/GPU overlap is preserved via `lane.last_mask_tight`.
4. **UMA prefix cache capacity, exact-length reuse & Pixtral media cache (`program.{h,cpp}`, `frontend/*`, `nemochonk_instance.cpp`)**: Raised `kMaxPrefixEntries` from `48` to `128`, raised default UMA prefix-cache budget on `>= 64 GiB` unified memory from `8 GiB` to `16 GiB`, enabled exact-length prompt reuse (`slen == req.size()`, initializing `lane.pos` accurately across `restore_prefix_snapshot()`, `start_binding()`, and `advance_prefill()` to reduce 43.7k–55.8k repeat TTFT to `~23 ms` while staying bit-identical to cold prefill), and added a thread-safe 128-bit content-hashed LRU `PixtralMediaCache` (`1 GiB` default via `FrontendOptions::media_cache_bytes`).
5. **Metrics, telemetry & speculative verification quality (`nemochonk_instance.cpp`, `program.cpp`, `presets/*`)**: Fixed hardcoded `main_page_groups = 1` (`device_kv_capacity_pages` now reports real VMM chunk capacity `6272`), fixed `speculative_fallbacks` (incremented only on true plain-decode fallback instead of partial acceptance), aligned `prefix_stats().nodes = res_blks`, routed small D2H copies through a pinned `mtp_io_host` slab, wired `ExecutionTimingRecorder` + `sync_stream()` across `advance_prefill`, `decode`, `advance_replay`, `commit`, `append_forced`, and `start_pause` (fixing `device_wait_seconds_total = 0` and bogus `host 100.1%`), and protected all linear MTP verify draft columns (`t = 1 .. T_per - 1`) in `lead_mask` so `INFERNIX_DRAFT_EXPERT_PRUNE=0.12` + `INFERNIX_DRAFT_LEAD_EXPERTS=6` matches unpruned `PRUNE=0` tool-calling accuracy (`96/100`) without losing throughput.

---

## 3. Subsystem Breakdown

### Sampling & Speculative Kernels (`include/infernix/ops/`, `src/ops/kernel/`)
- `M` `include/infernix/ops/sampling.h`: Added `int* compact_masked_top = nullptr;` to `SamplingConfig` to distinguish compact-shortlist masked-top fallback from genuine `NaN`/`Inf` (`nonfinite`).
- `M` `src/ops/kernel/sampling_device.cuh`: Added `sampling_token_masked()` and `sampling_compact_check_masked_and_nonfinite()` helpers to detect non-finite logits independently of masked candidates whose raw logit meets or exceeds the best legal shortlist logit.
- `M` `src/ops/kernel/sampling.cuh`: Wired `compact_masked_top` alongside `nonfinite` in `sample_compact_kernel` so masked-top hits trigger exact full-vocab fallback without corrupting `nonfinite` fault detection.
- `M` `src/ops/kernel/speculative_round.cuh`: Wired `compact_masked_top` alongside `nonfinite` across `speculative_accept_compact_kernel` (greedy, token-wise sampled, and block-verification) and `speculative_accept_tree_compact_kernel`.

### Runtime & Engine (`src/runtime/engine/`)
- `M` `src/runtime/engine/engine_core.h`: Updated `has_tail_prefill_ready(std::uint32_t exclude_lane_mask = 0U)` so `decode_share == 0.0` strictly defers decode/first-output across single-chunk, multi-chunk, and exact-reuse prefills while excluding all completing lanes in grouped `commit_pending()` batches.
- `M` `src/runtime/engine/nemochonk_instance.cpp`: Wired `kMaxPrefixEntries` (`128`), `media_cache_bytes` / `media_preprocess_threads`, `decode_share`, and real `vmm_kv_pool` page capacity into `KvCapacityResolution`.

### Model Execution, Frontend & Program (`src/models/nemochonk/`)
- `M` `src/models/nemochonk/execution/decode.h`: Split `invalidate_cached_idx()` from `invalidate_indexer_cache()` so incremental `ik_coarse_count` survives prefill chunks and prefill->decode handoff; added `sampled_conf` and `sampled_prior` fields to `MtpStepGraph`.
- `M` `src/models/nemochonk/execution/forward.cpp`: Incremental `ik_coarse` population in `dsa_attention_params()`, shared `dsa_decode_hier_min_n()` (`32768`) / `dsa_decode_hier_topk()` helpers across `plan_batch_dsa_graph_mode()` and `dsa_batch_cache_and_attend()`, `48k` prefill crossover threshold, preserved `ik_coarse_count` across chunks, and wired `sampled_conf`/`sampled_prior` in `MtpStepGraph` key construction.
- `M` `src/models/nemochonk/frontend/image.{h,cpp}`, `prompt.{h,cpp}`, `frontend.{h,cpp}`: Implemented thread-safe LRU `PixtralMediaCache` with 128-bit content hashing, zero-copy `std::shared_ptr<const std::vector<std::uint16_t>>` patch sharing, concurrent miss deduplication, disabled-cache zero-miss accounting, `preprocess_threads = 0`, and `MediaCacheSummary` / `PreparationStats` integration.
- `M` `src/models/nemochonk/program/fast_paths.cpp`: Promoted `FastPath::QsaHier64_16` and `FastPath::MtpRows` to `fast_path_qualified()` (leaving `--reproducible` untouched).
- `M` `src/models/nemochonk/program/program.{h,cpp}`: Raised `kMaxPrefixEntries` to `128`, 16 GiB UMA prefix-cache default, exact-length reuse with accurate `lane.pos` initialization across restore/start/prefill, `decode_share > 0`-gated `8,192`-token concurrent `IdleWidePrefill` & vision chunk sharing, guarded `tiered_lm_head_compact` with per-row `d_compact_nonfinite[kMaximumConcurrency]` and `d_compact_masked_top[kMaximumConcurrency]` (plus `sample_lane_from()` `NonFiniteLogits` check, `lane.last_mask_tight` XGrammar overlap, aligned MTP penalty guards, and `MtpStepGraph` `sampled_conf`/`sampled_prior` dispatch), GB10-calibrated MTP (`use_sampled_pair_gate` with 1-sync `d=1`, `K <= 3`, `K = 1` recovery probe; `c_draft = 0.08/0.14`), `lead_mask` protection on all linear MTP verify draft columns (`t = 1 .. T_per - 1`), pinned host I/O slab (`mtp_io_host`), true `speculative_fallbacks`, `prefix_stats().nodes = res_blks`, and `ExecutionTimingRecorder` + `sync_stream()` across all execution entrypoints.

### Recipes, Presets & Tests (`recipes/`, `presets/`, `tests/`)
- `M` `presets/nemochonk-nano-fast.sh`, `presets/README.md`: Updated GB10 default speculative pruning to `INFERNIX_DRAFT_EXPERT_PRUNE=0.12` + `INFERNIX_DRAFT_LEAD_EXPERTS=6` (paired with `lead_mask` across all linear MTP verify columns: `96/100` full `tool-eval-bench` matching `PRUNE=0`, `0` safety warnings, `114–120 / 186 / 260 / 359 t/s` on MTP `c=1/2/4/8`, preserving DFlash2 `max_total_cols=32`; `MASS_CAP=0` override for `98/100`).
- `M` `recipes/nemochonk-nano-mtp.toml`: Updated header comments for 16 GiB UMA prefix cache default, 128 snapshot slots, `8,192` concurrent chunks when `decode-share > 0`, `1 GiB` media cache, `MtpRows`, `PRUNE=0.12 / LEAD=6` with full linear verify `lead_mask`, qualified `QsaHier64_16`, and verified `llama-benchy` (`d0..d64000`, `c=1..8`) + `96/100` `tool-eval-bench` numbers.
- `M` `tests/ops/test_speculative_round.cpp`: Added tests `1c` (multi-column `speculative_accept_compact_drafts` `compact_masked_top` detection + `B = 2` per-row `nonfinite` fault isolation across greedy, token-wise sampled, and block-verification) and `1d` (reasoning-ban lift across speculative verify columns).
- `M` `tests/runtime/test_engine_output_error.cpp`: Added `test_decode_share_zero_defers_decode_across_multichunk_prefill` (verifies `decode_share=0` leaks zero decode rounds during multi-chunk prefill) and `test_decode_share_positive_interleaves_decode_during_multichunk_prefill` (verifies `decode_share>0` interleaves decode without starvation).
- `M` `tests/models/nemochonk/test_program_real.cpp`: Added test #7 verifying exact-length prefix reuse (`mtp_draft_tokens=2`, `reproducible=true`, `free_cache_resume=true`, `allow_prefix_reuse=true`: 8/8 sampled tokens bit-identical to cold prefill, `endpoints 1->1`).
- `M` `tests/models/nemochonk/test_vision_real.cpp`: Added `PixtralMediaCache` hit/miss, zero-copy patch sharing, LRU eviction, oversize bypass, disabled-cache zero-miss, `count_tokens()`, `preprocess_threads == 0`, and `MediaCacheSummary` checks.
- `M` `tests/models/nemochonk/test_fast_paths.cpp`: Updated default qualified fast-path expectations for `FastPath::QsaHier64_16` and `FastPath::MtpRows`.

---

## 4. Rebase Conflict Resolution Policy

- **`include/infernix/ops/sampling.h` & `src/ops/kernel/{sampling,sampling_device,speculative_round}.cuh`**: Preserve `compact_masked_top` separation from `nonfinite` for compact-shortlist constrained/banned decode; accept upstream sampling math fixes with adaptations.
- **`src/runtime/engine/engine_core.h`**: Preserve GB10 `decode_share == 0.0` strict prefill-first deferral (`has_tail_prefill_ready(exclude_lane_mask)`) vs `decode_share > 0.0` interleaving; accept upstream fault-containment and scheduling fixes with adaptations.
- **`src/models/nemochonk/execution/forward.cpp` & `program/*`**: Preserve GB10 UMA prefix-cache defaults (`16 GiB`, `128` slots), exact-length reuse `lane.pos` handling, `decode_share > 0`-gated `8,192`-token concurrent MoE prefill chunks, `32k`/`48k` `QsaHier64_16` crossover thresholds, guarded compact masked LM head with per-row `nonfinite`/`compact_masked_top` arrays, `lead_mask` protection on linear MTP verify columns, pinned host I/O slab, and `ExecutionTimingRecorder` wiring; accept upstream math/correctness fixes with adaptations.
- **`src/models/nemochonk/frontend/*`**: Preserve `PixtralMediaCache` and `MediaCacheSummary` integration.

---

## 5. Verification & Benchmark Summary (2026-12-26, GB10 `sm_121a`)

- **Build & CTests (verified on final Round-2 binary)**:
  - `infernix_cuda_stack_check`: PASS (`0` new `STACK`/`LOCAL` spills).
  - Non-artifact unit/regression suite: PASS — `infernix_ops_sampling_test speculative_round` (including new `1c` compact masked-top / `B = 2` per-row `nonfinite` isolation & `1d` reasoning-ban lift), `infernix_engine_output_error_test` (including `decode_share=0` zero-leak & `decode_share>0` interleaving), `infernix_scheduler_test`, `infernix_nemochonk_fast_paths_test` (plus prior passes on `infernix_nemochonk_vmm_kv_test`, `infernix_metrics_test`, `infernix_metrics_contract_test`, `infernix_dsa_fp8_test`, `infernix_dsa_attention_test`).
  - Real-artifact GPU suite (`3/3` PASS on final Round-2 binary): `infernix_nemochonk_program_real_test` (including exact-length reuse test #7: 8/8 sampled tokens bit-identical, `endpoints 1->1`), `infernix_nemochonk_vision_real_test` (including full `PixtralMediaCache` suite), `infernix_nemochonk_engine_real_test`.
- **`QsaHier64_16` vs `QsaBlk8Pool` A/B (`infernix_bench`, `--spec none`, fp8 KV, `prefill-chunk=20480`, `warmup=1, reps=2`)**:
  - `c=1 16,384`: `5,658.32 -> 5,683.77` pp (`+0.45%`), `67.16 -> 66.91` tg (`-0.37%`, noise; identical flat path after threshold tuning vs `-0.79% / -0.66%` before).
  - `c=1 65,536`: `5,553.98 -> 5,548.76` pp (`-0.09%`), `65.41 -> 66.05` tg (`+0.98%`).
  - `c=1 131,072`: `5,458.06 -> 5,501.74` pp (`+0.80%`), `63.30 -> 65.07` tg (`+2.80%`).
  - `c=1 175,000`: `5,340.28 -> 5,463.32` pp (`+2.30%`), `62.30 -> 64.43` tg (`+3.42%`).
  - `c=2 65,536`: `5,557.61 -> 5,559.17` pp (`+0.03%`), `58.71 -> 60.50` tg (`+3.05%`).
  - `c=2 131,072`: `5,451.93 -> 5,505.48` pp (`+0.98%`), `52.02 -> 53.07` tg (`+2.02%`).
- **Quality & Serving Gates (`presets/nemochonk-nano-mtp.sh`)**:
  - **NIAH 64k**: `32/32` PASS (`55,800` prompt tokens, `0` dup, `0` wrong, `100%` exact prefix reuse) & `256/256` PASS (`43,575` prompt tokens, `0` dup, `0` wrong, `--default-thinking-budget 7000`).
  - **`tool-eval-bench --short`**: `100/100` (`15/15` PASS) both greedy (`62.5 s`) and sampled `temperature=1.0, seed=1` (`57.4 s`, `constraint_draft_wait_seconds_total = 0.0104 s` confirming guarded compact masked head execution).
  - **Exact-length prefix reuse**: `43,691 / 43,691` (`100.0%`) hit at `23.2 ms` TTFT (`decode-share = 0.0` remains strict prefill-first; interactive interleaving uses `--decode-share > 0`).
  - **Live `/metrics` on port 8000**: `device_kv_capacity_pages 6272`, `device_state_capacity_slots 136`, `prefix_cache_blocks == prefix_cache_device_blocks`, `prefix_cache_snapshots 50` (> old 48 cap), `device_wait_seconds_total 42.97 s` (`host 1.3%–27.0%` vs old `100.1%`).

---

## 6. MTP Diagnostic & Optimal Configuration Sweep (2026-12-26)

### Findings & Root Cause
- Measured GB10 single-lane round latency vs draft length: `K=0` plain `14.89 ms`, `K=2` `17.13 ms`, `K=3` `18.45 ms`, `K=4` `19.56 ms` (**`~1.17 ms/draft`**, i.e., true `c_draft ≈ 0.08`, vs hardcoded `0.18` in `AdaptiveMtp`). `K=4` (`tokens=5`) also crosses `mxfp4_moe_batch_launch`'s `tokens <= 4` fast dedup kernel threshold (`max_chunk=4 -> 8`).
- Prior `MtpCumGate` (`kGreedyRates` + `kSampledBase=0.42/Floor=0.34`) synchronized after every draft step and aborted `17.8%–27.0%` of `T=1.0` decode steps at `d=0`, throwing away already-drafted tokens whenever `p_top1 < 50%`.
- Ablations confirmed existing GB10 drafter/verify defaults are optimal: `INFERNIX_MTP_MOE_TOPK=6` + `MASS_CAP=0.28` (`10/0` regressed `-3.8%`, `4/0.35` hurt greedy & `c=2`), `INFERNIX_MTP_DRAFT_SHORTLIST=65536` (`32768` regressed `-7.7%`, `0` regressed `-2.7%`), `INFERNIX_MTP_ROOT_FORK=0` (`1` regressed `T=1.0 c=1` `-2.2%`), and `--ngram-draft-tokens auto` (`0` regressed `-1.0%..-2.1%`).

### Optimal MTP Implementation (`src/models/nemochonk/program/program.cpp`)
- **Single-lane `T=1.0` (`use_sampled_pair_gate`)**: Cap `K <= 3` (fast `tokens <= 4` MoE dedup kernel); pre-draft `K=0` guard when `expected_tokens(1) / 1.08 < 1.0` (with 1-in-16 `K=1` probe); draft `d=0` & `d=1` back-to-back with zero sync between them; perform **one** 8-byte D2H sync after `d=1` and cut to `K=2` iff `sampled_rate_for(lp0) * sampled_rate_for(lp1) < 0.26`, else draft `d=2` with zero final-step sync (`K=3`).
- **Single-lane Greedy & Multi-lane `AdaptiveMtp`**: GB10-calibrated `c_draft = 0.08` (`B=1`) and `0.14` (`B=2`), with 1-in-16 `K=1` recovery probe if `best_k == 0`.

### Controlled 6-Domain Sweep Summary (`m0_baseline` -> `m6_1sync_026`, `PRUNE=0.15` pre-audit)
- `T=1.0 c=1`: `106.50` -> **`117.46 tok/s`** (**`+10.29%`**, worst domain `creative` `96.12 -> 102.77`, all 6 domains `>102.7 tok/s`: `prose +13.0%`, `code +11.1%`, `math +4.2%`, `tools +22.6%`, `creative +6.9%`, `long16k +8.2%`).
- `Greedy c=1`: `110.90` -> **`115.58 tok/s`** (**`+4.22%`**).
- `T=1.0 c=2 / c=4`: `175.19 -> 176.84 tok/s` (`+0.94%`), `225.28 -> 225.88 tok/s` (`+0.27%`).
- `tool-eval-bench(T=1.0)` weighted decode: `108.53` -> **`115.55 tok/s`** (`+6.47%`, median `107.8 -> 117.6 tok/s`).

---

## 7. Speculative Quality Audit, `MtpRows` Promotion, Mode 2 Threshold Alignment, Pinned-D2H Telemetry & Code-Review Hardening (2026-12-26)

### Root Cause & Final Configuration
1. **Speculative draft-pruning root cause & final `PRUNE=0.12, LEAD=6` + full linear verify `lead_mask` default (`program.cpp`, `presets/nemochonk-nano-fast.sh`, `presets/README.md`, `recipes/nemochonk-nano-mtp.toml`)**:
   - Full 69-scenario `tool-eval-bench` diagnosis traced `TC-42`/`TC-51`/`TC-60` regressions under `K = 3` (`c_draft = 0.08`) to `INFERNIX_DRAFT_EXPERT_PRUNE=0.15` combined with `lead_mask` only covering `t = 1`: verify columns `tok 2` and `tok 3` fell back to `k_floor = 1` out of 10 routed experts (causing a `7.7×` renormalization distortion on flat sigmoid routing and committing corrupted KV/GDP states whenever `draft 1` or `draft 2` was accepted).
   - Controlled A/B across pruning and `lead_mask` settings (`presets/nemochonk-nano-mtp.sh`, `llama-benchy pp2048 tg128 --no-cache --runs 3` + `tool-eval-bench` `T=0.0`):
     - `PRUNE=0.15, LEAD=4` (old `lead_mask` on `t = 1` only): `TC-42/43/51/60` **1/8** (score `12`, safety-capped); `c=1/2/4` `125.5–124.2 / 183.9–183.3 / 265.5–261.8` tg t/s.
     - `PRUNE=0, CAP=0.20` (unpruned verify baseline): full 69-scenario **`96/100`** (`133/138`, `0` safety warnings; `TC-42` & `TC-60` PASS; `TC-43` fail + 3 partials `TC-14/51/53`); `c=1/2/4` `107.9–112.0 / 154.6–165.1 / 231.8–239.2` tg t/s (`-10.5%` to `-12.2%`), `c=8` `325–330` tg t/s.
     - `PRUNE=0, CAP=0` (full 10/10 experts override): full 69-scenario **`98/100`** (`135/138`, `0` safety warnings; `TC-42`, `TC-51`, `TC-60` all PASS; `TC-43` fail + 1 partial `TC-35`); `c=1/2/4` `93.9–100.9 / 133.0–137.1 / 189.0–196.1` tg t/s (`-21.3%` to `-26.5%`).
     - `PRUNE=0.12, LEAD=6` (old `lead_mask` on `t = 1` only): full 69-scenario `94/100` (`130/138`, `0` safety warnings).
     - **Final default (`PRUNE=0.12, LEAD=6` + `lead_mask` protecting ALL linear MTP verify columns `t = 1 .. T_per - 1`)**: eliminates `k_floor = 1` collapse on `tok 2..K` at `B = 1` (leaving `B >= 2, K = 1` unchanged and keeping DFlash2 `max_total_cols = 32` intact), lifting full 69-scenario `tool-eval-bench` to **`96/100`** (**`133/138`**, `★★★★★ Excellent`, **`0` safety warnings**, `65` pass, `3` partial `TC-35/51/53`, `1` fail `TC-43`; `TC-42` & `TC-60` PASS — matching unpruned `PRUNE=0`!) while recovering full multi-lane throughput:
       - `pp2048 tg128 @ d0`: `c=1` `114.4 ± 8.6` (`4,099` pp), `c=2` **`185.5 ± 2.8`** (`4,210` pp), `c=4` **`259.8 ± 4.7`** (`4,301` pp).
       - `pp2048 tg128 @ d8192`: `c=1` **`120.1 ± 5.9`** (`6,336` pp), `c=2` `178.6 ± 8.3` (`6,371` pp), `c=4` **`260.0 ± 5.0`** (`6,400` pp).
       - `pp2048 tg128 @ d16384`: `c=1` `110.6 ± 5.4` (`6,737` pp), `c=2` `177.2 ± 8.5` (`6,768` pp), `c=4` `251.2 ± 6.1` (`6,765` pp).
       - `pp2048 tg128 @ d64000`: `c=1` `111.8 ± 7.1` (`6,727` pp), `c=2` **`176.5 ± 6.7`** (`6,734` pp), `c=4` **`247.0 ± 4.4`** (`6,739` pp) (recovered from `56.3 / 46.0` after removing the `decode-share == 0.0` sharing leak).
       - `pp512 tg128 @ d0 / d8192` (`MtpRows K=1`): `c=5` `287.6 / 272.1`, `c=6` `304.9 / 308.0`, `c=8` **`359.3 / 359.1`** tg t/s.
2. **`FastPath::MtpRows` promoted to default qualified (`src/models/nemochonk/program/fast_paths.cpp`, `tests/models/nemochonk/test_fast_paths.cpp`)**:
   - Controlled `B = 5, 6, 8` A/B (`prune0`, `llama-benchy pp512 tg128 d0/8k --no-cache --runs 3`): `K = 1` MTP beat plain batched decode across every cell by **`+10.9%` to `+18.0%`** (`65.8%` acceptance, `7,562 / 11,492`):
     - `c=5`: `223.6 -> 263.9` (`+18.0%`) at `d0`; `220.9 -> 256.2` (`+16.0%`) at `d8192`.
     - `c=6`: `247.0 -> 282.6` (`+14.4%`) at `d0`; `244.7 -> 277.5` (`+13.4%`) at `d8192`.
     - `c=8`: `292.3 -> 329.8` (`+12.8%`) at `d0`; `293.1 -> 325.1` (`+10.9%`) at `d8192`.
3. **Mode 2 `QsaHier64_16` threshold alignment (`src/models/nemochonk/execution/forward.cpp`)**:
   - Shared `dsa_decode_hier_min_n()` (`32768`) and `dsa_decode_hier_topk()` between `plan_batch_dsa_graph_mode()` and `dsa_batch_cache_and_attend()`, aligning Mode 2 with `kCoarseWarmMinN` so 16k–32k decode stays exact-indexed without early coarse pooling.
4. **Pinned host I/O slab for plain decode, prefill, n-gram & `sample_lane_from` (`src/models/nemochonk/program/program.cpp`)**:
   - Allocated `mtp_io_host` unconditionally and routed small D2H token/nonfinite/masked-top copies through pinned host memory, eliminating synchronous pageable-D2H stalls and fixing `host 99–100%` / `program_submit` distortion during `B = 5..8` plain decode (verified `B = 8` plain decode dropped from `~100%` to `~0%` host wait).
5. **Strict `decode-share = 0.0` enforcement & code-review hardening (`engine_core.h`, `sampling.h`, `sampling_device.cuh`, `sampling.cuh`, `speculative_round.cuh`, `decode.h`, `forward.cpp`, `program.cpp`, `frontend/*`, `tests/*`)**:
   - Restored strict `decode-share == 0.0` prefill-first batching (`has_tail_prefill_ready(exclude_lane_mask)` covers all lanes of grouped prefill batches in `commit_pending()`; `decode_share > 0.0` enables sharing) and gated `advance_prefill()`'s `8,192`-token `IdleWidePrefill` cap and `cap_chunk_for_vision_share()` on `options.decode_share > 0.0`.
   - Fixed exact-length prefix reuse `lane.pos` initialization in `restore_prefix_snapshot()`, `start_binding()`, and `advance_prefill()` so RNG positions, MTP/DFlash2 sync, and terminal endpoint snapshot saving stay bit-exact with cold prefill (verified by real-artifact test #7).
   - Separated `SamplingConfig::compact_masked_top` from `SamplingConfig::nonfinite` across `sample_compact_kernel`, `speculative_accept_compact_kernel`, and compact tree verify; sized `d_compact_nonfinite` / `d_compact_masked_top` and `MtpHostIo` flags to `[kMaximumConcurrency]` for per-row `B > 1` fault containment in both `run_mtp_batch()` and `run_plain_decode_batch()`; wired per-lane `d_compact_nonfinite + lane_index` into `sample_lane_from()` so `NonFiniteLogits` is returned ahead of `ConstraintDeadEnd` and propagated `sample_masked_column_fallback()` failures into `batch_failures[0]` on both DFlash2 and MTP screened-greedy fallback paths; aligned MTP penalty guards with plain decode; restored XGrammar CPU/GPU overlap via `lane.last_mask_tight`.
   - Added `sampled_conf` and `sampled_prior` to `MtpStepGraph` and `select_mtp_graph()`, clamped `use_sampled_pair_gate` recovery probes to `K = 1`, removed dead `intra_reuse_win` locals, wired `ExecutionTimingRecorder` on `commit`/`append_forced`/`start_pause`, and hardened `PixtralMediaCache` (`preprocess_threads = 0`, disabled-cache zero misses, concurrent miss deduplication, expanded unit coverage).

---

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
