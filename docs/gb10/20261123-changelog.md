# GB10 (`sm_121a`) Changelog — 2026-11-23 (Serving decode share: first-class policy, QW1)

## 1. Commit Range & Accounting

- **Base commit:** `ad1f9f94` (`origin/main`, `chore: README.md correct ngram cache size`). Changes are
  in the working tree; no commit was created.
- **Combined working-tree delta** (source, tests, docs; `cuda-kernel-toolkit/` untouched and excluded):
  `11` files, `+84 / -32` counting the changes against `ad1f9f94` before this changelog and the
  audit/roadmap document (untracked: `docs/tasks/20261123-gb10-competitive-audit-and-roadmap-tasks.md`
  and this file). The pre-existing unstaged `tools/run_server.sh` edit is not part of this change.
- **Ratchet gate:** no CUDA source or kernel changed; `infernix_cuda_stack_check` is not affected.

## 2. Architectural Rationale ("Why")

The GB10 target determines why this belongs in the engine rather than in a deployment wrapper:

1. **Decode starvation is a measured serving failure.** With one worker, one stream and one prefill
   call per round, any lane's prompt prefill suppresses the decode batch entirely
   (`engine_core.h` `has_tail_prefill_ready`). On GB10 (48 SMs, ~247.6 GB/s sustained LPDDR5X) a
   22,063-token prompt prefills in ~5.7–6.2 s at 3.6–3.9 k tok/s, so every resident stream froze for
   that whole window before this change.
2. **The fix must stay bit-invariant.** The scheduler's decode share interleaves whole execution units
   only, so the chunk grid, speculative acceptance and every output bit are unchanged; it moves wall
   time between a long prompt and the resident decoders, nothing else. That is why it can be a default
   rather than a fast path.
3. **The trade is explicit and small.** Measured on this host: serve default `0.5` cuts the resident
   stream's maximum gap from 5.73 s to 3.30 s (+50 % resident output during ingestion) at +2.0 s
   new-request TTFT, with identical output; `--decode-share 0` restores the old behaviour.
4. **Serving has 4 lanes by default**, so a decode share default of 0.5 matters for real deployments;
   the previous help/`docs/serving.md` text claiming a default of 1 was stale (the parse default was
   always 4).
5. **`--prefill-chunk 4096` remains documented, not defaulted:** it bounds the worst gap further
   (3.30 s → 1.28 s in the earlier sweep) but costs ~8 % prefill throughput; that is a per-deployment
   product choice, not an engine invariant.

## 3. Subsystem Breakdown

### Core / runtime (`include/`, `src/runtime/`, `src/core/`)

- `M include/infernix/types.h`: `EngineOptions::decode_share` and
  `decode_share_min_remaining_tokens` with the unit-whole bit-invariance contract in the comment.
- `M src/runtime/engine/engine_core.h`: `decode_share_from_environment()` replaced by
  `decode_share_from_options(const EngineOptions&)`; constructor installs the option; the environment
  is no longer read.
- `M src/runtime/engine/model_instance.cpp`: `validate_engine_options` rejects a share outside [0,1]
  with `Engine decode_share must be in [0,1]`.
- `M src/runtime/engine/scheduler.h`: comment now names the option and the serve flag instead of the
  temporary switches (behaviour unchanged).
- `M src/core/temporary_switches.cpp`: removed the `INFERNIX_TMP_DECODE_SHARE` and
  `INFERNIX_TMP_DECODE_SHARE_MIN_TOKENS` registrations; the decision is made, so the switches are
  gone. `INFERNIX_TMP_DECODE_SHARE_WALK_TOKENS` (a different Qwen4Exp walk experiment) stays.

### Serving (`src/serve/`)

- `M src/serve/serve_options.h`: `std::optional<double> decode_share` (unset keeps the policy
  default).
- `M src/serve/serve_options.cpp`: `--decode-share S` arity, parsing with `[0,1]` validation, a
  `--config` key, the serve default (`0.5` when `max_concurrency > 1`, else `0`), help text, and the
  corrected `--max-concurrency` default (`4`).
- `M src/serve/generation_service.cpp`: maps the serve option into `EngineOptions::decode_share`.

### Tests

- `M tests/test_serve_options.cpp`: serve default 0.5 / single-lane 0 / explicit 0, 1, 0.25 /
  rejection of 1.5 / `--config` key. The existing "every help option is a `--config` key with the
  command line's arity" check covers the new flag automatically.

### Documentation

- `M docs/serving.md`: `--max-concurrency` default corrected to 4; new `--decode-share` row with the
  measured trade and the mixed-traffic preset.
- `M docs/maintainer/resource-scheduling-and-context-cache.md`: the decode-share paragraph now names
  `EngineOptions::decode_share` / `infernix-serve --decode-share` and records the GB10 measurement.
- `A docs/tasks/20261123-gb10-competitive-audit-and-roadmap-tasks.md`: the competitive audit, gap
  matrix, prioritized roadmap and measurement campaign this change implements (QW1).

## 4. Verification & Benchmark Summary

- **Unit:** `infernix_serve_options_test` ok (including the new decode-share cases),
  `infernix_scheduler_test` ok, `infernix_cli_options_test` exit 0; the help/`--config` arity check
  passes with the new option.
- **Serving A/B on GB10** (22,063-token prompt inserted beside a 68-token-prompt resident decoder;
  `max_concurrency 4`, chunk 12,288, INT8 KV, MTP+ngram, greedy seed fixed):

  | Arm | resident max gap | resident output during ingestion | new-request TTFT | output SHA |
  |---|---|---|---|---|
  | new default (`decode_share = 0.5`) | 3.30 s | 809 chars | 7.71 s | `d2bb7e45…` |
  | `--decode-share 0` | 5.73 s | 541 chars | 5.72 s | `d2bb7e45…` |

- **Engine benchmarks, unrelated workload unchanged** (`-pg 2048,128`, c1): plain 49.3 tok/s and
  20.29 ms/round (previous session 46.4 / 21.57); MTP auto+ngram 236.4 tok/s, 77.54 ms/round,
  acceptance 0.945 (previous session 217 tok/s, 84.5 ms, acceptance 0.945). The acceptance and round
  counts are identical; the small tok/s differences are run-to-run clock variance across sessions, and
  the engine default (`EngineOptions::decode_share = 0`) leaves the benchmark path unchanged.
- **Known gaps:** no `ncu`/GPU-metrics DRAM counters were available in this environment
  (`ERR_NVGPUCTRPERM`); the ITL figures are SSE-event gaps (MTP commits 1–3 tokens per event), so they
  are lower bounds on token-level gaps. The measurements are single-host, one artifact.

## 5. Rebase Conflict Resolution Policy

- **Preserve** `EngineOptions::decode_share` / `decode_share_min_remaining_tokens`, the
  `decode_share_from_options` wiring, and the serve default `0.5` when `max_concurrency > 1`;
  do not reintroduce `INFERNIX_TMP_DECODE_SHARE*`.
- **Preserve** the unit-whole invariant: any upstream change that would split a prefill unit to honour
  the share changes output bits and must not be merged as an equivalent.
- **Accept** upstream scheduler/HTTP refactors around the call sites, re-running
  `infernix_scheduler_test` and `infernix_serve_options_test`; keep the corrected
  `--max-concurrency` default (4) in help and docs over stale text.
- **Keep** `--prefill-chunk` at the model default; a deployment that wants the 1.28 s worst case uses
  the documented `--prefill-chunk 4096` preset.
