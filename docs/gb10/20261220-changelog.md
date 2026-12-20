# GB10 NemoChonk benchmark and top-k milestone — 2026-12-20

## Range and accounting

- Rebase base: `origin/main` `c6065921b6b1e824bd0ff71050474a47e7ca78da`.
- HEAD: `68b8d1e77bb55bcc7558080227a8bfa42a85d4f8` (worktree changes are not committed).
- Tracked range from base: 489 files, +44,366/-3,819. The integrated
  `cuda-kernel-toolkit/` is intentionally excluded from file-by-file enumeration.
- Current tracked worktree delta: 36 files, +1,581/-269; 15 additional paths are untracked.
  This includes the ongoing NemoChonk port and prior branch work. No commit was created.

## GB10 architectural rationale

The engine targets one sm_121 GB10 GPU with 48 SMs and 128 GiB unified LPDDR5X UMA, keeping MoE
weights device resident without staging. The Grace 20-core big.LITTLE ARMv9.2 CPU owns host
orchestration. GB10's 1:1 FP32 accumulation Tensor Core parity, `__vsub4` emulation and FMA
contraction behavior remain relevant to numerical kernels. Single-stream decode is
memory-bandwidth-bound, so speculative token count and each context-dependent DSA operation affect
amortization. This milestone shortens exact index selection to the live causal range; it does not
change selected scores, tie order, masks or sentinel behavior.

## Subsystem changes and rebase policy

| Subsystem | Action / mechanism | Default conflict resolution |
|---|---|---|
| `src/ops/kernel/indexer_topk.cuh` | M: general exact selection scans only live positions `[0, min(lens, clen))`, excluding padded score columns from every repeated selection pass. | Preserve exact score order, lowest-position tie behavior, mask/NaN semantics and `-1` padding; accept upstream math fixes with GB10 adaptations. |
| `src/models/nemochonk/frontend/output_session.cpp` | M: EOS honors the request's model-default-stop policy, matching the other default stop tokens. | Preserve public stop-policy semantics and streaming protocol contracts. |
| `bench/inference/infernix_bench.cpp` | M: failed exact-token runs report produced/expected counts and finish reason. | Keep benchmark workload completion checks explicit. |
| `tests/ops/test_indexer_topk.cpp`, `tests/models/nemochonk/test_output_session.cpp` | M: add near-full/top-k boundary and raw EOS-policy coverage. | Keep index selection against an independent exact oracle. |
| `docs/tasks/`, `docs/gb10/` | M/A: record the stale-binary diagnosis, corrected benchmark conditions, profile evidence and outstanding failures. | Maintain one active task record and dated GB10 changelog. |
| Other changed paths | A/M: ongoing port and preset work, grouped in the active task record by runtime, model, ops, converter, tests and docs. | Preserve unified-memory defaults and device-resident MoE; preserve 1:1 FP32 accumulation, GB10 sliced-K/launch bounds, and accept upstream math/config fixes with adaptations. |

## Evidence and open work

The previous `infernix_bench` max-context allocation failure was caused by a stale binary. Rebuilding
the target made the 1M-cap benchmark run; the current short workload does not test a 1M-token prompt.
An EOS-policy mismatch also made raw exact-token benchmarks stop early; the frontend now applies EOS
only when model defaults are enabled. The output-session test was added, but could not execute
because `INFERNIX_TEST_NEMOCHONK_TOKENIZER_DIR` is unset.

On GB10 / CUDA 13, with the local Mistral5 Nano artifact, BF16 KV, one lane, `pp2048+tg16`, and
1,048,576 context cap, the `indexer_topk` exact oracle passed. NSYS 2025.3.2 / CKT single-run
profiles recorded 9.09 s top-k / 21.77 s total kernel busy before live-range scanning and 8.28 s /
20.01 s after. This is a 9.0% top-k and 8.0% total profiled-kernel reduction in single runs.
Unprofiled three-repetition measurements were 126.85 prefill tok/s and 2.116 decode tok/s before,
then 137.11 prefill tok/s and 2.368 decode tok/s after. Prefill rose 8.1%; decode fell 10.6% in
these runs, and the decode regression has no established attribution. An earlier same-workload
measurement was 2.304 decode tok/s. The benchmark series therefore does not establish a stable
decode gain. The 1M context cap, 2048-token prompt and 16-token generation must not be described as
a full-window performance result. CPU sampling and context-switch tracing are unavailable in this
Nsight environment.

The previously reported server HTTP 500 and fatal engine shutdown have not been reproduced or
diagnosed. Full-window prefill throughput/quality also remain unverified. No commit was made.

## Serving baseline with llama-benchy

The rebuilt one-lane preset was started on loopback port 8080. It loaded 51.7 GiB of weights and
reported 1,048,576 tokens of configured context; the `/v1/models` endpoint advertised the same
capacity. llama-benchy 0.4.1.dev1+ge9be34457 passed its coherence check and ran concurrency 1,
depth 0, `pp2048`, `tg128`, one warmup and three measured repetitions, using the official
Hugging Face tokenizer. The report measured prefill at 121.40 ± 3.57 tok/s and decode at
2.25 ± 0.27 tok/s; TTFR was 17.356 ± 0.501 s and estimated prompt processing was
16.885 ± 0.501 s. Each measured generation returned 128 tokens. Server logs reported MTP draft
acceptance of 44.5%, 63.2% and 55.4% for the three repetitions.

This is the serving baseline at a 1M context **cap**, with zero pre-existing context depth. It is
not a 1M-token context-depth result. These llama-benchy prompt-processing and token-generation
metrics are the serving baseline; earlier `infernix_bench` metrics use another route and should
not be compared as if they were the same measurements. The report is local at
`profiles/benchy/mistral5-nano-c1-1m-depth0-pp2048-tg128-20261220.md`. The preset remains running
on loopback port 8080.

## Decode discrepancy investigation

With the same API/artifact and `pp256+tg32`, llama-benchy measured 1.09 tok/s at
`max-context=1048576`; after restarting with `max-context=2048`, it measured 16.85 tok/s (one run
each). Both commands used `--no-cache`, which randomizes the corpus start and request suffix, so
the prompts and MTP acceptance differed. These values do not isolate context-cap cost. At cap
2048, three llama-benchy runs
of `pp256+tg128` measured 14.54 ± 1.88 stream-observable TG tok/s. Server logs showed 16.7–22.5
engine tok/s and draft acceptance 12.1–22.5% (156 accepted / 892 proposed tokens).

The older direct Engine report at the same pp/tg and cap measured 56.80 tok/s with 75% acceptance
on the synthetic benchmark token corpus. Its prompt distribution and timing route differ from
llama-benchy; llama-benchy excludes tokens received in the first content chunk from TG timing.
Thus 56.8 tok/s is a favorable synthetic-input Engine result, not a representative serving
baseline. The cause of the gap between the 1M-cap and 2048-cap serving rates remains unresolved;
attribute it only after a fixed-prompt, equal-acceptance cap A/B. The diagnostic reports are
retained under `profiles/benchy/`, and the one-lane 1M preset was restored on loopback port 8080.

## NemoChonk (Mistral 5 Nano) Optimization Campaign (Stages 1–6)

- **Branch / Base**: `feat/nemochonk`, HEAD `68b8d1e77` (uncommitted worktree, no commits requested).
  `cuda-kernel-toolkit/` was not modified.
- **GB10 (`sm_121a`) Hardware Rationale**:
  - 48 SMs: decode `mxfp4_moe_{up,down}` uses 2 rows/warp (16 rows/CTA -> 48 CTAs = 1 exact wave at
    `latent=768`); Flash-MQA DSA attention adds split-K (`splits <= 16`) for `T<=8, active_keys>64`.
  - 128 GiB unified LPDDR5X UMA: full model + MXFP4 experts + 2-bit draft screen (~226 MiB) stay
    device-resident; zero-staging single-launch 32-layer GDP replay eliminates rollback copies.
  - Bandwidth-bound decode: 2-bit `q2_g64_fp16` screened draft head cuts MTP draft `output_head`
    DRAM reads ~4× (439.9 ms → 143.8 ms, `3.06×`); GPU expert deduplication across verify tokens cuts
    redundant MXFP4 `w2` streaming (`down_dedup` 323.9 ms → 215.1 ms, `-33.6%`).
  - Reverted `mxfp4_grouped_mma_kernel` `kTileK=64` back to `kTileK=32`: 36 KiB SMEM + `tid<128`
    dequant halved occupancy and regressed prefill MoE from 379.8 ms → 464.5 ms (`-7.4%` `pp2048`).
- **Subsystem Summary**:
  - `include/infernix/ops/` & `src/ops/`: added `gdp_scan` (`A`), `mxfp4_moe_prefill` + dedup decode
    (`A`/`M`), Flash-MQA `dsa_attention` (`M`), tiled `indexer_scores` (`M`), vectorized/parallel
    `sigmoid_router` (`M`, removed unused `chosen_idx`), single-read `wide_residual_read_3072` + 2D
    `wide_residual_write` (`M`), `Hidden=3072` + `build_fp8_screen_q2_g64` +
    `screened_head_argmax_fp8` (`M`), generic TMA+MMA `fp8_generic` (`M`).
  - `src/models/nemochonk/`: wired `mxfp4_moe_prefill`, `Arena*` for DSA split-K and MoE dedup,
    `output_head_screen` build at load, screened draft argmax in `run_mtp_greedy_round`, eliminated
    mid-round MTP host sync & penalty-free `increment_counts` sync (`M`).
  - `tests/ops/`: added independent FP64 oracle tests `test_gdp_scan.cpp`, `test_mxfp4_moe.cpp`,
    `test_dsa_attention.cpp` (`A`); registered in `tests/ops/tests.cmake` (`M`).
  - `profiles/benchy/`: saved `nemochonk_gb10_pp2048_tg128.json` and
    `nemochonk_gb10_pp16384_tg128.json`.
- **Headline Results (`pp2048+tg128`, cap 1,048,576, BF16 KV, MTP K=4)**:
  - `infernix_bench`: `pp = 2,601.8 tok/s` (12.9× vs 201.2 baseline), `tg_out = 100.33 tok/s`
    (4.48× vs 22.37 baseline), `tg_eng = 101.12 tok/s`.
  - `llama-benchy` (`depth=0, runs=3, --exact-tg`): `pp = 2,215.2 ± 36.6 tok/s` (18.2× vs 121.40
    serving baseline), `tg = 46.22 ± 2.64 tok/s` (20.5× vs 2.25 baseline), `ttfr = 875.6 ms`
    (19.8× faster than 17,356 ms). `depth=4096`: `pp = 2,242.4 tok/s`, `tg = 45.79 tok/s`.
    `pp16384`: `pp = 2,110.0 tok/s`, `tg = 48.21 tok/s`.
  - `infernix_cuda_stack_check`: 10,841 kernels checked, 0 new spills (3 pre-existing untouched
    symbols remain: `engram_hash_kernel`, `rope_interleaved_kernel`, `rows_cu::join_kernel`).
- **Rebase Conflict Policy**: preserve GB10 1:1 FP32 accumulation, unified-memory device residency,
  `Hidden=3072` screened draft head, `kTileK=32` prefill MoE tile sizing, and native `V=64,K=128,H=3`
  GDP scan over upstream host-offload / RTX 5090 constants.
