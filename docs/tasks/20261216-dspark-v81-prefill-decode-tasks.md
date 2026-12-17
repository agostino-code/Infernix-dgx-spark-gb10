# ALDRISE all-release audit and Qwen4 prefill/decode port/test plan (2026-12-16)

Directive (user): porting the ALDRISE prefill/decode logic has paid off, but several things in the
release notes and in the earlier campaign plan are not coherent. Read every published release note
and produce a plan of what is worth porting and testing.

This document is a **plan only**. It authorizes no engine, kernel, recipe, preset or artifact
change; implementation starts after the specific items are selected. Previous claims in this file
are kept where still valid and corrected where the evidence contradicts them.

## Measurement workflow (prerequisite)

The test workflow is [bench/qwen4/README.md](../../bench/qwen4/README.md) with the named
configurations in `bench/qwen4/cases.json` and the runner `bench/qwen4/workflow.py`. It measures
every selected configuration for cold prefill, decode, greedy decode quality, prefill KL, weight
load/upload time and the functionality gate, and reports the best prefill and decode route per
workload among quality-complete cases. The screen profile uses a common workload-sized context
cap; the full profile adds 128K and full CTest. No item below is implemented before its
configuration has a screen result and the baseline is re-run on the same tier.

Two limits are recorded rather than hidden. The current Qwen4 FastQ-RHT16 and Swift-A16
artifacts do not implement the lossless route (`infernix-perplexity --lossless` fails with
`lossless_linear: unsupported weight format`), so the workflow's prefill screen uses the
artifact's reproducible exact route (`--reproducible`, BF16 KV) as its reference and the decode
judge uses `--stored-activations`; the report records the reference mode. The absolute distance
from a faithful base still needs a separate baseline artifact conversion, and the formal
fast-path promotion gate remains the one in `docs/maintainer/model-quality.md`.

Workflow status (2026-12-16): the runner and manifest are implemented under `bench/qwen4/`.
Validated on GB10 with a real `global_agentic` smoke benchmark, a screen quality run (reproducible
prefill reference + DSpark decode quality), the cold/warm load probe, the quick CTest gate, and
the aggregated report. The quality tools gained the options the presets need (`--a8-activations`
for perplexity/certify, `dspark`/`expert-a4`/`chunk=` for the decode generator). The full CTest
gate still excludes the two Qwen4 lossless real tests until a lossless-capable base artifact
exists.

## Sources read

- ALDRISE release archive <https://aldrise.com/releases/> and all four published notes:
  [V5.8.5](https://aldrise.com/releases/v5-8-5/), [V5.9.2](https://aldrise.com/releases/v5-9/),
  [V8.0](https://aldrise.com/releases/v8-0/), [V8.1](https://aldrise.com/releases/v8-1/).
- GitHub tags `v5.9.0`, `v5.9.1`, `v8.0.0`, `v8.0.1`, `v8.1.0` exist, but only `v8.1.0` has a
  GitHub release entry; the site notes above are the full published release-note set.
- This tree: `docs/gb10/20261213-changelog.md` through `20261216-changelog.md`,
  `docs/tasks/20261213-qwen4-35b-prefill-tasks.md`, the experiment record on
  `test/aldrise-v8-experiments` (`docs/tasks/20261211-aldrise-dspark-port-tasks.md`), and a code
  check of `tools/convert/official_recipes.py`,
  `src/models/qwen4_exp/program/dspark_program.cpp`,
  `src/models/qwen4_exp/program/program_impl.h`,
  `src/ops/offloaded_sparse_moe/cuda/moe_layer.cu`, and the presets.
- The separate [Wallawalla47 upstream audit](20261216-wallawalla47-upstream-audit.md) lists the
  upstream commits worth considering before the Stage C/Top-12 work; it does not change this
  plan's measurement rules.

## Release summary

| Notes | Headline mechanisms | Relevance to this tree |
|---|---|---|
| V5.8.5 | FP8 spine + 3.25-bpw Hadamard-64 QTIP experts + 4-bit PLE; DSpark-16 + Dual-SAM; 512-token prefix snapshots; proposal-temperature decoupling; 2-phase sampling; optional loop-T3, QAT-LoRA, TP2. Claims speculative verification is 0-TV w.r.t. the loaded quantized target. | DSpark-16/24, engram/Markov, SAM, an in-memory prefix cache and the draft-temperature cap are already in this tree; the `.asnap` disk form and QTIP are not. The 0-TV claim is later qualified by V8.0. |
| V5.9.2 | Disaggregated NVFP4 expert prefill sidecar at `M >= 3072` with 4,096-row chunks; FP8 HC/QSA/GDN prefill; single-wave GDN WY; `.asnap` NVMe prefix persistence; Anthropic API; 64-stream serving, `M_TILE=16` tail drain, drafter L1 early exit, Det4 quick verification. | NVFP4 expert prefill and equivalent HC/QSA fast paths are already in this tree; the GDN chunk-64 WY kernel is not (the experiment record already judged it a standalone prototype, not an immediate port). QTIP decode and `.asnap` are absent; 64-stream is outside this product's 1–8 lane limit. |
| V8.0 | 8,192-row prefill graph; 4x DSpark-24 specialists (5 router labels); Spancast/PoE tree; OSAQ-295 / OSAQ-10 / MIP-1 experts; certified rank-32 PCA LM head; 64-row prefix boundaries; `standard` vs `precision` profiles. §4.4 explicitly retracts any universal no-TV/no-KL claim when width changes accumulation order. | DSpark-24 pool, 64-row prefix blocks, vision preload and an alternative certified LM head are already here. PoE, Slot-SAM, PCA and the full PoE tree are experiment-only and were mixed/negative in this tree. |
| V8.1 | One binary with phase-routed verify width (Top-12 Eq. 4 inside `<think>`, Top-8 answer); NVFP4 experts for prompt blocks `M >= 128`; GDN QKVZ NVFP4 with an 8/8 outer-FP8 schedule; deferred shared gate; BF16 KV with a bounded 3.125 GiB E4M3 VMM mirror; startup page-cache release; 0 GB new sidecars. | Phase detection exists here for the specialist swap but verify width is not phase-routed. Several listed "gaps" are already covered by different implementations (see R7). |

### ALDRISE release study and V8.0-standard focus (2026-12-16)

The public release record ([releases](https://aldrise.com/releases/), [V8.0](https://aldrise.com/releases/v8-0/),
[V8.1](https://aldrise.com/releases/v8-1/)) makes V8.0 **standard** the decode winner of the
three published profiles: 284.97 tok/s RigMark code, 158.33 prose, 455.33 structured and 498.29
across eight streams, against V8.1's 276.14 / 134.69 / 412.71 / 423.57. V8.1 wins cold prefill
(15,663 at 32K) and SparkIndex (92.8), and V8.0 precision wins quality (11/12 tasks); neither is
the decode target. V8.1's phase-routed Top-12 reasoning / Top-8 answer lowers decode on every
listed workload, so it stays a quality-policy option rather than the decode focus.

V8.0 standard's decode-relevant mechanisms are the four-specialist DSpark-24 pool (shared
WideEngram-56 and pinned KV ring, about 381 MiB per extra specialist), Spancast/PoE proposal
tree (3.1 MiB, 0.34 ms rollout), an all-phase 20→10 tree with a mid-target cut, depth-10
drafting, OSAQ-295 experts, FP8 KV and the compressed LM head. This tree has the pool, DSpark-24,
WideEngram and root-fork tree, but lacks Spancast/PoE, the 20→10 mid-target cut and shared pool
weights.

**Measurement confound found first.** The DSpark geometry ABBA with `--ngram-draft-tokens 31`
showed `ngram_rounds` 36/37, `tree_rounds` 0 and acceptance 0.94 on the benchmark corpus: it
measured n-gram copy proposals, not the neural drafter/tree. Any V8.0-standard decode experiment
must therefore disable n-gram (`--ngram-draft-tokens 0`) or use a low-overlap workload. The
first geometry result above is retained only as a diagnostic of that confound; the neural
geometry rerun uses n-gram off.

## Incoherences to settle before copying anything

**R1 — "0-TV exact" does not survive V8.0/V8.1.** V5.8.5 and V5.9.2 describe speculative
verification as exact and `.asnap` restore as bit-exact w.r.t. the quantized target. V8.0 §4.4
shows that changing verifier width changes expert tile grouping and FP32 accumulation order: in a
20-row tree vs `M=1` control with a shared algorithm table, the first hidden-state difference
appeared at position 471 and the token streams diverged at 512. LM-head agreement with the same
hidden row does not cover a changed hidden row. V8.1 states that equality of distributions across
batch/verify widths is open. Consequences here:

- A per-row LM-head certificate (the tiered-head `row_radius` certificate in this tree) is valid
  only for its own hidden vector; it is not a certificate for the whole route.
- Changing verify width, tree width or reduction order changes numeric behavior and must enter as
  a registered fast path with the numerical-quality gate, not as an "exact" change.
- Existing `0-TV` / "bit-identical" labels in this tree's changelogs and preset comments need to be
  scoped to what was actually tested (greedy replay on a workload, Monte-Carlo TVD bound, proposal
  law vs target law) or corrected.

**R2 — V8.1 is a third operating point, not the union of V8.0 standard and precision.** V8.1
decode is lower than V8.0 standard on every listed single-stream workload (code 276.1 vs 284.97,
prose 134.7 vs 158.3, structured 412.7 vs 455.3) and at eight streams (423.6 vs 498.3); 1M prefill
is lower than standard (11,154 vs 11,396 tok/s). V8.1 also carries one fewer executable quality
task than V8.0 precision (10/12 vs 11/12), while short-mix NLL is slightly better than both. It
does not reproduce precision's quality or standard's throughput. Treat phase routing as a new
quality/speed policy, not as a free speedup.

**R3 — Scores and metrics are not comparable across releases.** V8.0 says the older 96.7
SparkIndex used different reference anchors; V8.1's 92.8 uses an updated preview reference set and
the same V8.0 run scores 92.3 under it. Cross-release SparkIndex deltas are not a basis for
priority. Other non-comparable figures: 7-lane medians vs batch-1, `0.34 ms` rollout-only vs full
draft cost, NLL vs executable quality, 1M precision run using swap vs V8.1's 0 KiB swap, 0.08 s
byte preflight vs full hash check, and "free memory" from `POSIX_FADV_DONTNEED` not being new
capacity.

**R4 — Policy and constants drifted between releases without a single contract.** Examples:
V8.0 precision uses Top-12 for short prompts and verification and Top-8 for large prefills, while
V8.1 always uses Top-8 on prompts and Top-12 only inside `<think>`; V8.1 says V8.0's build fixed
the width, which omits V8.0's prompt-size policy. NVFP4 prefill threshold went from
`M >= 3072` (V5.9.2) to `M >= 128` (V8.1); chunk size from 4,096 to 8,192; dense GDN exclusions
from 14/14 to 8/8; tree from 24→14→10 to 20→10; prefix snapshot granularity from 512 tokens to
64-row blocks; BF16 scratch from about 10 GiB to a bounded 3.125 GiB VMM mirror. Do not port any
of these constants; re-derive each on this tree's artifact and workloads.

**R5 — Different weights and memory accounting.** The release target is a different artifact
(FP8 dense/OSAQ-QTIP experts/4-bit PLE, plus a different drafter). This tree's FastQ-RHT16 target
is Q8 dense + NVFP4 experts (`A16Only`) and a separate n-gram volume; its DSpark companions are
NVFP4 conversions. Release tok/s, memory and quality numbers are reference points only, never
acceptance targets.

**R6 — Scope of the claimed mechanism matters.** "Disaggregated" in the release means two expert
representations (NVFP4 prefill, QTIP decode) on one device. This tree already uses NVFP4 experts
for both; adding a second representation only helps if the decode representation is smaller
(QTIP/OSAQ), which is a codec/converter project. "Deferred shared gate" in V8.1 is not a missing
gate here (see R7). "Prefill 8,192 graph" already exists here, but measurements often favored
4,096. Port the mechanism that is actually missing, not the label.

**R7 — Corrections to this tree's earlier gap table (previous version of this file).**

- **G1 (phase-routed verify width)** is partially present, not missing: `dspark_step_slot`
  (`dspark_program.cpp`) already scans each lane's history for `<think>`/`</think>` and switches
  the specialist; per-sequence phase detection exists for that purpose. What is absent from Main
  is using phase to choose verify width and stopping acceptance at the `</think>` boundary. The
  Top-12 Eq. 4 route and active Top-8 dispatch are on `test/aldrise-v8-experiments`. The boundary
  stop is only needed if a wider verification policy is actually adopted.
- **G2 (disaggregated NVFP4/QTIP)** is mis-stated: NVFP4 expert prefill is already this tree's
  only expert format and A4 prefill is already available. There is no second representation to
  add on the prefill side; the missing capability is a QTIP/OSAQ decode codec, converter and
  calibrated artifact. The release's `M >= 128` threshold is not a requirement here.
- **G3 (GDN QKVZ NVFP4)** is not missing: the FastQ-RHT16 recipe already quantizes
  `/gdn/{query,key,value,z}` to NVFP4 on layers 12–27 (plain `nvfp4_mse`) and to rotated NVFP4 on
  the outer layers; RHT16-All does all layers. What is different is V8.1's outer-FP8/interior-NVFP4
  *schedule* and its activation regime — a converter ablation and KL question, not a new kernel.
- **G4 (deferred shared gate)** is already partly covered: the combine kernels apply
  `shared_gate * shared` in the same pass that reduces the routed outputs (`combine_kernel`,
  `combine_vec8_kernel`, `combine_inject_*`); the shared output is materialized once by the shared
  expert, not re-gated in a separate pass. V8.1's remaining delta is the fixed four-pair BF16
  rounding order and chunk eligibility. That is a numeric-order experiment, not an obvious
  speed win; drop it from the plan unless an oracle/A-B shows a benefit.
- **G5 (BF16 KV + E4M3 mirror)** is real, but scope it to V8.1's bounded mirror (blocks of at
  least 8,192 rows ending within the first 327,680 tokens, `<= 3.125 GiB`, rebuild on slot change
  or restore), not V8.0's roughly 10 GiB temporary copy.
- **G6 (page-cache reclamation)** is real but only frees clean page cache; it adds no physical
  capacity and is not a prefill/decode throughput lever. Low priority.
- **"Eq. 4 pruning merged"** in the earlier table refers to the prefill MoE mass-cap/tail-slot
  pruning (`INFERNIX_PREFILL_MOE_MASS_CAP`, keeps the `S_8` denominator, `k_min = 4`,
  `columns >= 256`). It is not V8.1's Top-12 residual-energy verification weighting. Keep the two
  distinct.
- **Pool default contradicts its own evidence.** The experiment record concluded the pool should be
  opt-in/per-domain (clear win on Go, small loss on short C++), while the global preset enables the
  four-specialist pool by default. This is a pending decision, not settled "already merged" policy.
- **Prefill default contradicts some measurements.** The global recipe uses
  `prefill-chunk = 8192`, while several cache-measured comparisons found 4,096 faster on this tree;
  the number needs a current A/B before the preset stays as is.
- **The only large release decode lever already implemented here but off** is V5.8.5's proposal
  temperature cap (`INFERNIX_DRAFT_TEMP_CAP`, `T_draft = min(T_target, cap)`): it is in
  `dspark.cpp`/`dflash2.cpp` and no preset sets it. That should be tested before new ports.
- The previous status list had P3/P4 numbering swapped relative to the body; this plan replaces
  that list.

## Feature disposition

| Release feature | State in this tree | Decision |
|---|---|---|
| DSpark-24, engram/Markov, 4-specialist pool, auto K, n-gram, LM-head draft | Implemented and merged | Keep; settle pool default with an A/B (A3) |
| Proposal-temperature cap | Implemented, env-off | Test now (A1) |
| Draft L1 early exit (`vl1-tau`), Det4 | L1 early exit absent; adaptive width (`GammaDownshift`), bucketed verify widths present and preset-enabled | Test existing adaptive policies; consider L1 exit only as a small draft-cost experiment (B5) |
| Phase-routed verify width, `<think>` boundary stop | Phase detection for specialist swap exists; verify width not phase-routed; Top-12 experiment on test branch | Quality-policy option only (C2); not a default speed port |
| Disaggregated NVFP4 prefill / QTIP decode | NVFP4 already used for prefill; no QTIP/OSAQ codec | No prefill port; QTIP codec feasibility only (C1) |
| GDN QKVZ NVFP4 8/8 schedule | NVFP4 weights already on all/middle layers via recipe | Converter layer-schedule ablation (B2) |
| Deferred shared gate, four-pair BF16 order | Gate already applied in the combine pass; pair order differs | Drop unless oracle/A-B shows a win |
| BF16 KV + bounded E4M3 VMM mirror | VMM and BF16/FP8 KV exist; mirror absent | Bounded port + quality/A-B (B3) |
| QSA page-summary NVFP4, Union-16 | Block-pooled/blk8/blk16/hier64 fast paths on Main; page-summary codec core on test branch, not wired | Wire only page-summary and gate it (B1); Union-16 only if it pays after that |
| Prefill 8,192 graph / chunk threshold | Graphs exist for 4,096/8,192; both chunks selectable | A/B chunk/graph on current artifact (A2); no threshold port |
| `.asnap` NVMe prefix persistence | Absent; 64-row hybrid prefix cache present | Optional product capability (C3), not throughput |
| Runtime `KV_DTYPE` switch, byte-size preflight/hash check | KV dtype is selectable at launch; installer checks sizes; no runtime switch | No port needed for a single-owner local service; a full hash preflight is optional, not a speed feature |
| 64-stream serving, `M_TILE=16` tail drain | Out of scope: product is 1–8 resident lanes | Skip unless the product limit changes |
| Anthropic `/v1/messages`, 64-row prefix boundaries, vision preload | Present / present / present by load-time binding | No port |
| `title_fast` utility slot | No title role in this server | Not applicable |
| PoE/Spancast, PoE tree, Slot-SAM/Dual-SAM, PCA-32 head | Experiment branch; mixed/negative or alternative (tiered head certificate already exists) | Keep out of Main; no investment in this campaign |
| Loop-T3, QAT-LoRA 2-bit, TP2, 2-phase sampling schedule | Out of tree/product scope (architecture, multi-GPU, or sampling behavior) | Skip; separate product decision if ever requested |

## Prioritized plan

Every item fixes its baseline first: current `main` build, named artifact and preset, GB10
(`sm_121a`), CUDA 13, and the same workload. Release figures remain reference only.

### Stage A — settle what is already in the tree (no new kernels or artifacts)

- **A1 — Draft-temperature cap A/B.** Run `INFERNIX_DRAFT_TEMP_CAP` off vs 0.3 vs 0.5 on the
  current DSpark-24 global and speed presets, and on DFlash2 where applicable, at the presets'
  sampling temperatures (1.0 and 0.6). Workloads: code, prose, Go, math. Metrics: post-TTFT decode
  tok/s, acceptance/AL, round count, and unchanged target law (proposal-only change). V5.8.5
  reported +24.5% at target T=1.0 from cap 0.5 with exact rejection; this tree's cap is off in
  every preset. Adopt it by preset only if the A/B is positive; otherwise record why it stays off.
- **A2 — Prefill chunk and graph A/B.** 4,096 vs 8,192 chunk, graph on/off, current target/fast
  paths at 16K/32K/64K (and 128K if quick); cold zero-cache TTFT and prefill tok/s, needle recall.
  Fix the preset default from the result rather than from the release's 8,192.
- **A3 — Pool default A/B.** Global preset pool on/off on C++/code, Go, prose and math; move
  decode tok/s, acceptance, startup load time and resident memory. The prior result was Go
  +32.7%, short C++ −1.1% (same workload family). Either keep it global with the tradeoff
  documented, route it by domain, or leave it opt-in; do not describe it as universally better.
- **A4 — Exactness/certificate cleanup.** Audit every "0-TV"/"bit-identical" label in docs,
  presets and code comments; state whether it means same-hidden LM-head certificate, proposal-only
  equivalence, greedy replay on a named workload, or a Monte-Carlo bound. Register any width/tree
  change under the numerical acceptance policy. No numerical change in this item.

### Stage B — bounded ports with a clear gate

- **B1 — QSA page-summary NVFP4 (long context).** The codec core exists on the test branch
  (`QsaPooledFormat` BF16/NVFP4-group-16, 72 B per block inside the existing slot) but is not
  wired to Program/Forward/FastPath/state/prefix. Wire it behind a fast path, run its oracle and
  `infernix_cuda_stack_check`, then quality-gate (KL) and A/B prefill at 128K/256K/1M against the
  current block-pooled route. Keep only if long-context prefill improves without recall/quality
  loss. Union-16 shared-tile attention is a separate, riskier experiment (4/8/12-query variants
  previously regressed).
- **B2 — GDN QKVZ layer-schedule ablation (artifact, no kernel).** Convert one variant matching
  V8.1's outer-8-FP8/interior-NVFP4 schedule and compare with current FastQ-RHT16 and RHT16-All
  under the KL gate, then prefill A/B at 16K/32K/64K. This tests the actual V8.1 delta; it does
  not change the engine.
- **B3 — BF16 KV bounded E4M3 mirror (quality route).** Reuse the existing VMM KV infrastructure:
  mirror blocks of at least 8,192 rows that end within the first 327,680 tokens, cap 3.125 GiB,
  rebuild from BF16 on slot change/prefix restore, keep decode/snapshot authoritative in BF16.
  Oracle for the mirror transform, then BF16-vs-FP8-KV sparse-attention A/B and long-context
  recall. Only pursue if BF16 KV is a wanted quality configuration.
- **B4 — Pool weight sharing (memory/load).** The release claims roughly 381 MiB per additional
  specialist via shared WideEngram/backbone and a pinned KV ring; this tree's pool loads full
  ~2.5 GiB companions per specialist. Audit whether weights can be shared across the four
  companions, and measure load time and resident bytes. Value depends on A3's outcome.
- **B5 — Drafter L1 early exit / adaptive verification.** Measure the drafter's share of a decode
  round first; only if it is material should an early-exit or further adaptive-width policy be
  tried. Acceptance and `--reproducible`/`--lossless` behavior must be unchanged; expected benefit
  is small compared with A1.

### Stage C — large or product-level decisions

- **C1 — QTIP/OSAQ decode-codec feasibility (go/no-go).** The only remaining path to materially
  lower decode weight traffic in this tree: the release's decode experts are about 2.96 bpw
  (OSAQ-295) vs this tree's NVFP4 expert format. There is no QTIP codec, converter or calibration
  here, and the release sidecars/calibration are not compatible. Scope a spike: per-shape codec
  oracle, one converted layer (or a byte-accounting/roofline estimate using `ckt`), and an expert
  kernel prototype; estimate bytes read per decode step and expected end-to-end wall time before
  committing to a full conversion and kernel campaign. Stop at the spike if the byte saving does
  not survive the arithmetic/quality gate.
- **C2 — Phase-routed Top-12 verification (quality option).** Only if the product wants the
  reasoning-phase behavior: use the experiment branch's Eq. 4 implementation (Top-12, theta),
  add per-sequence phase width selection and `</think>` boundary stop, then measure KL/quality and
  decode on the current preset. Prior evidence on a narrow workload: +8.3 pp acceptance but about
  −3.2% decode, KL 0.048, code domain slightly worse. It must show a defined quality benefit at an
  acceptable throughput cost to enter Main; it is not a performance default.
- **C3 — `.asnap`-style NVMe prefix persistence (optional).** Long-context cold restart only;
  coupled GDN/KV/QSA snapshot keyed by prefix hash, bit-exact restore test. Not a prefill or
  decode steady-state improvement; schedule only if restart latency is a real requirement.

## Acceptance and evidence protocol

- For each item record baseline, artifact/preset, workload, metric, aggregation and the acceptance
  condition before measuring; use interleaved A/B where timing is the metric and report variance.
- Prefill claims use cold zero-cache TTFT/tok/s at 16K/32K/64K/128K as applicable. Decode claims
  use post-TTFT tok/s at c=1 (and c=8 for multi-lane candidates), with code/prose/Go/math and the
  preset's real sampling mode; greedy-only results are labelled as such.
- Any changed kernel, tile order, verify/tree width, KV/mirror transform or artifact requires its
  oracle, `infernix_cuda_stack_check`, and the quality gate (`infernix-perplexity --kl-reference`
  or the registered fast-path criterion). Reuse microbenchmarks only after the route is qualified;
  the final claim is end-to-end.
- `--reproducible` must stay deterministic and request-invariant; `--lossless` bits must not change
  silently. State any bit change where it lands.
- Do not use release numbers as pass/fail thresholds. Do not promote a change on one workload when
  another measured workload regresses; report the regression with the gain.

## Out of scope / not worth porting

- 64-stream continuous batching and `M_TILE=16` tail-drain: requires an explicit product change
  beyond the current 1–8 resident lanes.
- PoE/Spancast, the full PoE tree, Slot-SAM/Dual-SAM, PCA-32 certified LM head, v28-only: already
  measured mixed/negative in this tree, or an alternative certified design already exists.
- QSA Union-16 exact shared-tile attention as a default: riskier and previously regressed;
  revisit only as a consequence of B1.
- Any direct reuse of ALDRISE weights/sidecars/sidecar formats; this tree needs its own conversion.
- `title_fast`, two-phase target-temperature sampling, loop-T3, QAT-LoRA 2-bit, TP2: product,
  sampling-policy or multi-GPU features outside this single-GPU engine campaign.

## Open decisions (user)

1. Priority: single-stream decode (global/speed presets), c8 multi-lane throughput, or long-context
   prefill? This changes the order of Stage B.
2. Is a BF16-KV quality route required (B3), or is FP8 KV the accepted default?
3. Is the QTIP/OSAQ feasibility spike (C1) worth authorizing given its artifact/converter scope?
4. Is the Top-12-think quality behavior (C2) wanted at its measured decode cost?
5. Should the specialist pool stay global by default, become domain-routed, or remain opt-in (A3)?

Recommended first tranche: **A1–A4**, then **B1/B2** as the only new prefill work, with **C1**
decided only after those results. No Stage B/C item is to be started on this plan alone.

## Stage A status (2026-12-16)

The workflow now has candidate cases for the three code-level Stage A levers:
`global_draft_temp_050` (A1), `global_chunk_4096` (A2) and `global_no_pool` (A3). The first
single-run smoke (`pp1024+tg32`, DSpark-24, FastQ-RHT16, fp8 KV) measured:

| case | prefill tok/s | decode tok/s | acceptance | load s |
|---|---:|---:|---:|---:|
| `global_agentic` | 5,744.7 | 75.0 | 0.238 | 18.27 |
| `global_draft_temp_050` | 5,834.2 | 76.7 | 0.171 | 18.43 |
| `global_chunk_4096` | 5,784.7 | 83.0 | 0.381 | 17.97 |
| `global_no_pool` | 5,839.9 | 79.2 | 0.280 | 16.12 |

These are **not acceptance results**: one run each, short decode, synthetic corpus, and the
DSpark specialist pool/draft widths make acceptance vary strongly between arms. A four-case
screen tier is running; A1 still needs the plan's code/prose/Go/math workload and A4 is a
documentation/contract audit with no numerical change.

The screen tier completed (2 repetitions + warmup, same FastQ-RHT16/DSpark-24 route). The base
`global_agentic` measured 8,149.6 / 7,937.1 / 7,804.2 tok/s prefill at 8K / 32K / 64K; its
prefill+decode arms measured 327.1 / 385.2 / 368.1 tok/s decode.

| candidate | 8K pp | 32K pp | 64K pp | 8K decode | 32K decode | 64K decode |
|---|---:|---:|---:|---:|---:|---:|
| `global_draft_temp_050` | −0.24% | −0.21% | −0.24% | −1.69% | −0.50% | −0.66% |
| `global_chunk_4096` | +0.18% | −0.35% | −0.38% | +0.12% | +0.16% | +0.30% |
| `global_no_pool` | −0.72% | −0.90% | −0.92% | +11.27% | −0.78% | −0.72% |

The acceptance in the 8K decode arm was 0.9435 for the base, 0.9432 for the temperature cap and
0.9955 for pool-off; all arms were 1.0000 at 32K and 64K. In that first screen the cap did
not pay, chunk 4096 was level/slightly negative on prefill, and pool-off gave a large short-context
decode gain with a small prefill loss but no clear gain at 32K/64K. These are not the plan's
code/prose/Go/math workload; no preset/default change is adopted from them. Stage A1-A3 remain
open for the domain-specific A/B, and A3's 8K signal should be checked against its reported
domain tradeoff (Go positive, short C++ negative).

A second sequential screen on the final build (after reverting the attention stack-spill change)
measured a much lower baseline — 6,745.4 / 6,439.1 / 6,292.5 tok/s prefill and 261.2 / 301.9 /
296.7 tok/s decode — while individual candidates moved by up to +20% in the same direction the
first screen did not. The run-to-run variance is larger than the effects being tested, so neither
screen is decision evidence. A sequential `screen` run is not an interleaved A/B; A1-A3 need
ABBA-style interleaved arms (and the domain workloads for acceptance) before any preset change.

An interleaved `tools/bench/abba.py` run (4 blocks, `pp8192+tg128`, base plus the three candidates
and the base-again noise arm) resolves none of the candidates against base:

| arm | prefill median ratio | prefill p | decode median ratio | decode p | decode better/pairs |
|---|---:|---:|---:|---:|---:|
| `draft_cap_050` | 1.0647 | 0.625 | 1.0640 | 1.0 | 2/4 |
| `chunk_4096` | 1.0139 | 0.875 | 0.8969 | 0.125 | 0/4 |
| `no_pool` | 1.0111 | 0.875 | 0.9966 | 0.875 | 2/4 |
| `base-again` (noise) | 0.9963 | 0.875 | 1.0001 | 1.0 | 2/4 |

The noise arm resolved no difference. The only consistent signal is `chunk_4096`'s decode
regression (0/4 pairs better, pooled ratio 0.886), which argues for keeping 8192; the cap's
median gain is not significant, and pool-off is level in this interleaved 8K test. None of these
is an adoption result; A1/A3 still need the code/prose/Go/math runs and A2 needs the same arms at
32K/64K.

The first domain-specific decode runs used `infernix_decode_quality_gen` (DSpark-24 Deep,
8,192-token prompts, 128 new tokens, temperature 1.0, fp8 KV, `path=screened-lm-head`, A8 +
expert-A4, 3 interleaved blocks per arm, raw IQS-1 code/prose/mathematics text:
`eval/corpora/iqs-1/data/{code/long-code,english_long_form/long-en-book,mathematics/*}`). No Go
corpus is committed in this tree; the Go run below uses a temporary Go stdlib source file.

| domain | arm | prefill tok/s | decode tok/s | acceptance |
|---|---|---:|---:|---:|
| code | base | 6,673 | 98.1 | 0.707 |
| code | cap 0.5 | 6,477 | 124.3 | 0.509 |
| code | no pool | 6,488 | 130.0 | 0.771 |
| prose | base | 6,392 | 82.2 | 0.532 |
| prose | cap 0.5 | 3,986 | 76.1 | 0.338 |
| prose | no pool | 6,629 | 72.5 | 0.449 |
| math | base | 6,461 | 115.3 | 0.632 |
| math | cap 0.5 | 6,562 | 114.2 | 0.486 |
| math | no pool | 7,076 | 124.7 | 0.636 |

The cap lowers draft acceptance in all three domains and has no consistent decode gain. Pool-off
helps code and math medians in these runs and loses on prose, but the per-process scatter is large
(for example code base 92.6–155.2 tok/s decode); these are directional domain observations, not
the interleaved acceptance result required to change a default. No preset change is made.

The Go domain used `/tmp/go_server.go` (the Go standard library `net/http/server.go`, a real Go
source file fetched as a temporary corpus; the tree still has no committed Go corpus), same
8,192-token prompts, 128 new tokens, temperature 1.0, 3 interleaved blocks, adding cap 0.3:

| arm | prefill tok/s | decode tok/s | acceptance |
|---|---:|---:|---:|
| base (pool on) | 6,589 | 152.2 | 0.714 |
| cap 0.3 | 6,731 | 125.2 | 0.441 |
| cap 0.5 | 6,743 | 99.9 | 0.423 |
| no pool | 6,730 | 124.4 | 0.684 |

This reproduces the prior domain direction: the pool helps Go decode substantially (base 152.2
against no-pool 124.4, acceptance 0.714 against 0.684) and both temperature caps lower acceptance
and decode throughput. It also confirms the pool tradeoff is domain-dependent (code/math medians
favored no-pool, prose and Go did not). The global preset's pool remains, the caps remain off, and
the chunk remains 8192; no default changes without the full interleaved domain campaign.

The A2 interleaved check at 32K (`pp32768+tg128`, 4 blocks, max-context 49,152, same arms) found
chunk 4096 at prefill median ratio 1.0200 (3/4 pairs better, pooled 1.0261, p 0.25) and decode
0.9995 (level); the noise arm was at 1.0117 / 1.0010 and resolved no difference. This is a small,
unresolved prefill signal at 32K.

At 64K (`pp65536+tg128`, 4 blocks, max-context 81,920) chunk 4096 measured prefill median ratio
1.0194 (4/4, p 0.125) and decode 1.0076 (3/4, p 0.375), but the base-again noise arm measured
1.0286 prefill (4/4, p 0.125) and 0.9985 decode. The apparent +2 % prefill signal is therefore
not distinguishable from drift; A2 resolves no change and the 8K decode evidence continues to
favor keeping 8192.

16K (`pp16384+tg128`, 4 blocks, max-context 24,576) measured chunk 4096 prefill median ratio
1.0250 (3/4, p 0.875) and decode 1.0005 (level); the noise arm was 0.9971 / 0.9931. 128K
(`pp131072+tg128`, 4 blocks, max-context 131,200, the 64K corpus repeated four times) measured
prefill 1.0071 (p 0.25) and decode 1.0101 (p 0.625); its noise arm was 0.9942 / 0.9889. Neither
resolved a difference. A2 therefore has no adoption result across 8K/16K/32K/64K/128K; the
chunk remains 8192.

### Stage A dispositions after these runs

- **A1**: no adoption. Cap 0.3/0.5 lower acceptance in Go, and cap 0.5 lowers it in code/prose/math
  without a consistent decode gain; `INFERNIX_DRAFT_TEMP_CAP` stays off by default.
- **A2**: no adoption. No depth resolves a chunk-4096 benefit; the 8K decode regression and the
  noise-arm-sized 32K/64K prefill movement favor keeping 8192.
- **A3**: the pool is clearly domain-dependent. Go favors the pool (152.2 vs 124.4 tok/s decode in
  this corpus), matching the earlier Go result; code/math medians in the smaller runs favored
  no-pool, prose did not. The global preset keeps the pool; no universal claim is made.
- **A4**: the `0-TV`/`bit-identical` scope is documented centrally and in the strongest historical
  claims, and the active draft-cap/gamma comments are scoped; the active-label audit is closed
  without a numerical guarantee being widened.

### DSpark geometry sweep (first pass, 2026-12-16)

ABBA on the global DSpark-24/pool preset at `pp8192+tg128`, 4 blocks, max-context 49.152; arms
base (adaptive K=10/full 23), `INFERNIX_DSPARK_MAX_DEPTH` 10, 15, 23, and `--draft-tree-nodes 0`
(chain), plus the base-again noise arm. No candidate resolved a difference:

| arm | prefill median ratio | decode median ratio | decode better/pairs | p |
|---|---:|---:|---:|---:|
| depth10 | 0.9991 | 0.9691 | 2/4 | 0.625 |
| depth15 | 1.0084 | 1.0205 | 4/4 | 0.125 |
| depth23 | 1.0017 | 1.0230 | 3/4 | 0.875 |
| chain | 1.0129 | 0.9514 | 2/4 | 1.0 |
| base-again (noise) | 0.9917 | 0.9385 | 0/4 | 0.125 |

The noise arm's all-pairs decode loss (about 6 %) shows the run still has drift larger than the
candidate differences; depth15 and depth23 are only directional. A focused base-vs-depth15 ABBA
with more blocks is needed before changing the K threshold or default geometry. The chain arm
does not support dropping the root-fork tree.

The same geometry with **n-gram drafting disabled** (`--ngram-draft-tokens 0`) is the first
neural-only run. The base report records `ngram_rounds = 0`, `tree_rounds = 10`, 59 rounds and
acceptance 0.869 on the 8K workload. Decode median ratios against the adaptive base were:
depth10 1.1197 (3/4 pairs better, pooled 1.1244, p 0.25), depth15 0.9948, depth23 0.9631
(0/4, pooled 0.9638, p 0.125), chain 0.9791 and base-again 0.9700. The direction now matches
the release's depth-10 choice: shallow K is faster and the full K=23 is worse in every pair,
while the noise arm lost about 3 % and depth10's significance is still weak (4 blocks). The
focused six-block base-vs-depth10 rerun then did not confirm it:
depth10 decode median ratio 0.9111 (3/6 pairs, pooled 0.9786, p 0.844), base-again 1.0044
(4/6, p 1.0). The release's depth-10 choice is therefore not a decode win on this artifact and
current adaptive geometry; the default K policy stays unchanged.

### V8.0-standard Spancast/PoE resumed (2026-12-16)

Because V8.0 standard is the best-decode release profile, the experiment branch's Spancast and
Spancast-PoE path was brought onto the current tree: `include/infernix/ops/aldrise_spancast.h`,
`spancast.cu`, `spancast_poe.cu`, the v28/Wave-32 kernels, `poe_selector.cuh`, `poe_launch.cuh`,
the `DSparkProposalCall` history/tree fields, the DSpark io buffers and the `sources.cmake` entry.
The three small ALDRISE sidecars (`spancast_v28.tc3`, `poe.f32`, `wide.f32`) were downloaded to
`/tmp/aldrise_spancast` and matched the release `SHA256SUMS.sidecars`; they are temporary and not
committed.

The smoke run activated four specialist drafters with `Spancast PoE chain: rank_tree`, and the
report had `ngram_rounds = 0`, `tree_rounds = 4`, 30 rounds, acceptance 0.784 and 168.6 tok/s
decode on the 8K neural-only control. That is a load/activation check, not a comparison.

The ABBA (4 blocks, depth-10 via `INFERNIX_DSPARK_MAX_DEPTH=10`, n-gram off, `pp8192+tg128`)
compared off, v28, PoE rank_tree and PoE Outputs beam:

| arm | decode median ratio | better/pairs | pooled ratio | p |
|---|---:|---:|---:|---:|
| v28 | 0.9830 | 1/4 | 1.0473 | 0.875 |
| poe (rank_tree) | **1.1477** | 3/4 | 1.1220 | 0.25 |
| poe_beam | 0.9859 | 1/4 | 0.9829 | 0.625 |
| base-again (noise) | 1.0370 | 2/4 | 1.0690 | 0.625 |

Prefill was level for every arm. PoE rank_tree is the only directional decode gain
(+14.8 % median, 3/4 pairs), and it is larger than the noise arm; v28 alone and the Outputs-beam
fallback do not pay. With only four blocks the result is not statistically resolved. Next:
more blocks for the focused base-vs-PoE arm, then greedy/quality equality and the stack gate.
This port covers the Spancast/PoE chain selection; the release's 20→10 target-verification tree
and PoE side-branch verification are still not ported.

The new workflow quality screen (`bench/qwen4/workflow.py quality --tier screen`, temporary
manifest, reproducible reference, candidates `spancast_off_depth10` and `spancast_poe_depth10`)
ran the target quality comparison:

| route | mean KL | top1 agreement | mean delta NLL | greedy agreement | mean regret |
|---|---:|---:|---:|---:|---:|
| off (depth 10) | 0.079145 | 0.895670 | 0.019497 | 0.917969 | 0.069726 |
| PoE rank_tree | 0.078968 | 0.895026 | 0.021004 | **0.942383** | **0.027404** |

Prefill is essentially unchanged (the drafter is not used for causal scoring). On decode, PoE
improves agreement and lowers regret on the judged 1,024-token screen. The greedy token streams
are not identical between routes (first divergence after the first few dozen tokens on the code
probe): changing the accepted/verified width changes accumulation order, exactly the V8.0 §4.4
caveat, so this is a numerical sampling route and not a proof of proposal-only token identity.

`infernix_cuda_stack_check`, `infernix_qwen4_exp_speculative_test` and
`infernix_qwen4_exp_fast_paths_test` pass with the ported kernels. The result is still a screen:
the 4-block ABBA is unresolved, the sidecars are temporary, and the 20→10 target tree is missing.

A focused six-block rerun of base vs PoE then failed to reproduce the decode gain: PoE median
ratio 1.0760 (4/6 pairs, pooled 1.0352, p 0.562), while the base-again noise arm was 1.1121
(3/6, pooled 1.0392). Prefill was level. The earlier four-block +14.8% was therefore not a stable
effect at this scope; PoE cannot be promoted as a decode optimization from this evidence. Its
quality screen still showed better agreement and lower regret, so it remains a possible quality
option, not a decode default. The next decode work is the missing 20→10 mid-target tree and the
pool sharing/management, not more PoE rollout tuning without a low-overlap workload.

The branch's optional PoE side-branch verification (`INFERNIX_SPANCAST_POE_TREE_VERIFY`) was also
ported as an opt-in path. Its smoke activated the option but the 8K neural corpus produced
`poe_tree_count = 0`, so no side-branch target-verification effect was measured yet; the default
root-fork/heuristic tree remains unchanged.

### WideEngram sharing: default with content fallback

Sharing of the eight WideEngram-56 tables is now the default for a DSpark pool;
`INFERNIX_DSPARK_SHARE_ENGRAM=0` disables it. At load planning the specialist table bindings use
`Residency::Values` (so they are not uploaded), their WeightIds are repointed to the primary's
tables, and the specialist q/k projections remain private. The content hashes of the primary and
each specialist are compared before aliasing; a mismatching specialist is left with its own
device copies and sharing continues for the matching ones.

Measured on the same 8K neural smoke: model VRAM 28.70 GiB without sharing vs **22.70 GiB** with
sharing (-6 GiB), and `available_after_startup_bytes` 6.08 GiB vs **12.79 GiB**. A deterministic
4-draft chain run (`--reproducible`) produced byte-identical generated tokens with sharing on and
off. One fast-path smoke showed different stochastic acceptance (0.793 vs 0.818); the route is
not the deterministic one, while the deterministic comparison confirms the substituted tables
are the same weights.

The content-identity check is in the loader: it hashes the eight
WideEngram bindings of the primary and each specialist and falls back per specialist on a
mismatch. In one
measured run the check plus no-upload sharing loaded in 28.3 s, against about 19.7 s for the
pool without sharing. VRAM remained 22.70 GiB in that run
(the machine had other VRAM in use, so `available_after_startup` was not comparable). A
second deterministic 4-draft chain run with the no-upload path matched the earlier off/on
token files byte for byte.

The content hash is now folded over 64-bit words rather than byte by byte. In the latest
measurement the checked no-upload load was **20.0 s** (against 19.7 s for the pool without
sharing), with model VRAM still **22.70 GiB** and the deterministic test unchanged. The
check is therefore cheap enough for the default with the mismatch fallback.

The workflow manifest now has candidate case `global_share_engram` (the global route plus
explicit `INFERNIX_DSPARK_SHARE_ENGRAM=1`); `workflow.py run --tier smoke` on it exits 0.

The fallback was exercised with a temporary copy of WebPy whose first WideEngram table byte was
changed: the pool loaded, logged `[dspark] sharing disabled for specialist 2: WideEngram tables
differ`, and model VRAM rose from 22.70 GiB (all three shared) to 24.70 GiB, as expected for one
specialist keeping its duplicate tables.

The fast-path decode-quality screen is not run-to-run deterministic in this build: two runs with
sharing off produced different generated files, as did two runs with sharing on. A quality-screen
off/on difference is therefore not evidence of a sharing effect; the relevant evidence is the
deterministic `--reproducible` comparison, which matches.

The built-in regression test is `infernix_qwen4_exp_engram_share_real_test` (labeled `gpu;real`,
skips without `INFERNIX_QWEN4_ARTIFACT`, `INFERNIX_QWEN4_DSPARK` and
`INFERNIX_QWEN4_DSPARK_POOL`). It constructs two reproducible DSpark-4 Engines, one with sharing
and one without, and checks both token identity and the model VRAM drop; the real run reports
`28.57 -> 22.57 GiB` with matching 48-token ids. The environment toggle is read per model load,
so the test can exercise both paths in one process. The second Engine uses explicit `=1`; the
first uses explicit `=0`.

### Pool management measurements (2026-12-16)

The same new pipeline `load` command measured the pool cost on the current artifact: cold load
median 19.68 s with the four-specialist pool against 17.17 s without it (+2.51 s), and
`available_after_weights_bytes` 37.71 GiB against 48.58 GiB (-10.87 GiB for three additional
specialists, about 3.62 GiB each). The release's shared-pool claim is roughly 381 MiB per extra
specialist, so the local pool still has the larger part of the management win available.

Artifact inspection verified that all eight WideEngram-56 tables are byte-identical across
Deep/Think/Go/WebPy; the engram q/k projections differ by specialist. Sharing only those eight
tables removes about 2.1 GiB per additional specialist (about 6.4 GiB for the three extra
specialists). The opt-in loader path above now does this without uploading the specialist
tables; the remaining work is a built-in regression test and deciding whether the hash-read
cost can be avoided at load time.

### Target tree 20→10 gap

The release's "all phases 20→10" is a **target-verification** tree with a mid-target cut: 20 rows
run through the first 13 layers, then 10 selected rows run through the remaining 27. The current
tree support is narrower: DSpark lite trees have at most 7 side tokens, root-fork at most 3,
dual-chain at most 8 (`kMaxLiteTreeSides`, `kMaxRootForkSides`, `kMaxDualChainSideLen`), and
`Forward::run_range` processes a fixed W-column batch without a per-layer active-row mask or
compaction. A faithful 20→10 port therefore needs a wider tree plus target row mask/compaction
and graph widths for the two phases; the ALDRISE source implements the cut with a learned
`w11::Probe` at the cut layer, a `d_keep_mask` consumed by every later layer, and `w8c_prune_k`
to remap parents/ancestors/side tokens. It is not the same as the ported PoE proposal tree. This
is the main remaining V8.0-standard decode feature and remains outstanding.

### Target tree 20→10 port: work in progress

The port was reopened after the first campaign. The first prerequisite is now available as an
experimental switch: `INFERNIX_VERIFY_SPLIT_LAYER` moves the existing verification head/tail
split (default layer 3) to the release's cut layer. A reproducible DSpark-4 run with the split
at layer 3 and at layer 13 produced identical generated tokens, and the layer-13 split smoke
completed without errors. This validates the head/tail boundary only; it does **not** yet
perform the 20→10 width cut.

Still required for the feature: a 20-row target tree (the current lite/root-fork path limits
are 7/3, and the DSpark tree arrays are 8), the learned W11 probe or an equivalent selection,
row compaction/remap after the cut, and the verification/commit path at the reduced width.
The 20→10 feature is therefore still not implemented or validated end to end.

For the next step, `INFERNIX_DSPARK_SHORT_K=0` was added as a debugging switch to keep the
DSpark proposal at the artifact depth instead of the adaptive K=10 shortcut. With it,
`--draft-tokens 19 --draft-tree-nodes 0` and the layer-13 split ran a 20-row target chain smoke
(36 rounds, 349 drafted, 92 accepted, no tree rounds). This exercises the 20-row width and the
layer-13 boundary, but it is a chain and does **not** perform the 20→10 width cut.

The first width-cut prototype is now in place behind
`INFERNIX_DSPARK_TARGET_PRUNE=13` / `INFERNIX_DSPARK_TARGET_PRUNE_WIDTH=10`: the head runs
20 rows through layers 0..12, then the tail runs the first 10 columns through layers 13..39 with
the same residual, using a no-pre-norm tail and the existing workspace-address reuse. It is
chain-only (requires no tree), logs `W=20 -> 10 at layer 13`, and completes a bench run; greedy
output differs from the unpruned 20-row chain at token 21, expected because the verifier width
changes, so it is a numerical fast path and still needs a quality/acceptance gate. The 20-row
target tree, W11 probe/row selection and parent compaction/remap remain unimplemented.

The prototype now has a pipeline case, `dspark_chain20_prune` in
`bench/qwen4/cases.json`; `workflow.py run --tier smoke --case dspark_chain20_prune` exits 0 and
its log shows `[target prune] W=20 -> 10 at layer 13`. Attempts to trigger the same path with
current root-fork trees (K=16/17 plus sides) did not reach a 20-column tree width; the tree
construction/selection remains the outstanding part.

A same-command bench A/B (20-row chain, `-r 1`, no screened-head fast path) measured the
unpruned control at 98.35 decode tok/s and the pruned route at 97.18 decode tok/s (acceptance
0.2196 vs 0.2843). The pruned route currently bypasses the captured verification graphs, so this
is a correctness/mechanism result, not a performance win; graph capture and a quality gate are
still required. A forced-side tree experiment was also tried and removed: it did not reach a
20-row tree consistently and one forced configuration crashed, so no such switch remains in the
tree.

Round-5 tree investigation: with the real DSpark lite-tree selector the tree rows observed were
small (e.g. W=16 n=14 sides=1 with K=15; the adaptive gamma path produces n=5 and W<=12), and
the PoE rank_tree reported `PoE tree count=0` with the temporary sidecars. Forcing K=12 + 7
side tokens produced a W=19 tree whose captured graph failed with
`cudaErrorInvalidValue` at `cudaGraphLaunch`; the force switch was removed. The local target-tree
graph path therefore does not yet support the required 20-row geometry; this is the concrete
blocker for the tree half of 20→10.

Round-6 breakthrough: the earlier W=19 failure was caused by setting `INFERNIX_DSPARK_MAX_DEPTH`
to the active K, which shrank the plan's `max_width` below the tree width. Keeping the plan at
its 24-column maximum (`INFERNIX_DSPARK_MAX_DEPTH=23`, `--draft-tokens 12`) and clamping the
forced lite-tree sides to `avail_lite` produced a real W=20 tree. The target then ran the
20-row tree through layers 0..12, cut to the first 10 columns, and completed the pipeline case
`dspark_tree20_prune` (exit 0, `[target prune] W=20 -> 10 at layer 13`). The tree side tokens are
still selected by the experimental `INFERNIX_DSPARK_FORCE_TREE_SIDES=7` switch (seven candidates
from the first step), and the 10-row tail is the main-chain prefix, so this is not yet the
release's W11-probe selection or a 10-row branched tree.

Round-7 prototype: the tree tail is now branched. `kSpeculativeTreeMaxPaths` and
`kMaxDualChainSideLen` were raised from 8 to 12, and `SpeculativeTreeRow` gained an alignment
pad for the larger path table. With K=8 and 11 forced side tokens the head is a W=20 tree;
layer 13 keeps the first 10 nodes (the 8-deep main chain plus one side node), rebuilds the
10-row tree row and runs the tail as a tree. The updated `dspark_tree20_prune` pipeline case
exits 0 with `[target prune] W=20 -> 10 at layer 13`; the bench run reports 51 tree rounds and
2 tree-side rounds. This is still a prototype: the side tokens are forced candidates rather
than ALDRISE's Spancast/W11 selection, and the 10-row subset is the first prefix, not a probe
selection with parent compaction/remap. The larger tree-row layout is covered by the updated
`infernix_qwen4_exp_speculative_test`; stack, serve-options and tree-width tests pass.

Round-8 testing: the `dspark_tree20_prune` decode quality screen ran to completion
(`workflow.py quality --tier screen --case dspark_tree20_prune --decode-only`), with
agreement 0.9229, mean logprob -0.4233 and mean regret 0.0522 over the eight 128-token
segments. This is a screen, not the formal IQS gate, and it still uses the forced wide tree
and the first-10-node prefix cut; the result does not substitute for the missing W11 probe
selection or a release-faithful tree.

Round-9 correction: the tree-tail route had a severe acceptance collapse (one-rep bench:
40.57 decode tok/s, acceptance 0.0717) because the tail still saw the head's 20-column
`valid_columns` value. Setting `valid` to the tail width before the tail forward fixed it:
the same one-rep bench measured 85.70 decode tok/s and acceptance 0.2970 versus the unpruned
tree control's 76.88 tok/s and 0.3262. The decode figure is a single-rep result, not an ABBA
promotion, and the tolerance for the lower acceptance is not established. The quality screen
was rerun after the fix and improved to agreement 0.9346, mean logprob -0.3960, mean regret
0.0291. The route is still the forced wide tree with first-10 prefix cut; W11 selection and
parent remap remain missing.

Round-10 investigation: with the Spancast sidecars explicitly wired
(`INFERNIX_SPANCAST_PATH`, `INFERNIX_SPANCAST_POE_PATH`, `INFERNIX_SPANCAST_WIDE_PATH`),
the PoE rank_tree still reported `PoE tree count=0` on the bench history, so the local
`poe_extract_tree_chain_kernel` does not supply the 20-row tree's side branches. The wide
tree side tokens therefore remain the experimental forced candidates. This is the specific
source of the missing Spancast tree selection; W11 probe weights/selection and target-record
remap are also still absent.

Round-11 validation: a three-rep A/B (same tree-20 configuration, one warmup off) measured the
unpruned control at 74.83 decode tok/s (std 3.34, acceptance 0.3066) and the pruned route at
74.80 tok/s (std 48.97, acceptance 0.1490). The earlier one-rep 85.70 gain was not reproduced.
A one-rep chain-tail variant measured 41.44 tok/s and acceptance 0.0569, confirming that the
tail must keep the selected tree structure. The route is therefore not promotable; the forced
11-side tree and first-10 prefix cut do not match the release's selected 10-row tree.

### Target tree 20→10 status at round 12

Implemented and exercised: a mid-target width cut (head 20 rows, cut at layer 13, tail 10
rows), including a branched 10-row tree tail; `INFERNIX_DSPARK_TARGET_PRUNE` /
`INFERNIX_DSPARK_TARGET_PRUNE_WIDTH`, `INFERNIX_DSPARK_SHORT_K`, and the
`INFERNIX_DSPARK_PRUNE_TAIL_TREE` isolation switch; pipeline case `dspark_tree20_prune`.

Evidence: pipeline smoke exits 0 with `[target prune] W=20 -> 10 at layer 13`; the corrected
quality screen reports agreement 0.9346 / regret 0.0291; the three-rep tree A/B shows no
decode gain (74.80 vs 74.83 tok/s) and lower acceptance (0.1490 vs 0.3066); relevant C++ tests
pass and `git diff --check` is clean.

Not implemented, so the objective is not complete: real Spancast/PoE side-branch selection
(rank_tree count is 0), W11 probe selection with parent-closure/record remap, verification
graph capture for the pruned route, and a formal IQS promotion. The tree side tokens are still
forced candidates and the 10-row selection is still the first-10 prefix.

### Geometry port requirement found after round 12

The local `poe::rank_tree` really is chain-only on the tested history: a diagnostic that
counted every off-main node of the returned 32-node tree also found zero. The release's
20-row geometry is built by the later `rc18gpu::w18_pctree_k` (`rc18_selector.cuh`) from the
pure and recurrent offer pools, which writes DFS `parent/depth/ancestors/reach/side` rows for
the W17 target; that builder is not present in the local port. Local `Poe::Tree` also lacks
the `reach` field used by `install_poe` and the W11 probe. Making the geometry faithful
therefore requires porting that full-tree builder plus the W11 probe and target-record
remap, not changing the forced-side count. The diagnostic was reverted; the working tree
still contains only the stage switches and forced-side prototype.

### RC18 full-tree builder port (tested in isolation)

The reference `rc18gpu::w18_pctree_k` builder was ported into
`src/ops/aldrise/spancast_poe.cu` behind `INFERNIX_POE_W18_DEBUG` (debug-only; the target does
not consume it yet). It consumes the existing PoE pure and recurrent offer pools and emits the
first 20 DFS rows with nested parents, depths and reach. A debug run printed a real branched
tree: e.g. root depth 0, children at depth 1, grandchildren at depth 2, and deeper rows, rather
than the chain-only `rank_tree` result. This validates the full-tree builder against the local
PoE pools; the remaining work is to feed these 20 rows into target staging/tree rows, port the
W11 probe/row selection and parent/record remap, then remove the forced-side prototype.

### W18 full-tree target integration (experimental)

`INFERNIX_POE_W18_TREE` now lets the target consume the W18 rows: the 20 DFS rows are copied to
the Program, a general `SpeculativeTreeRow` is built with nested parent/depth/paths, the target
stages `ids/positions/rope` from the W18 `tokens/depths`, and the 20→10 cut keeps the first 10
rows of that same tree. The pipeline run with
`INFERNIX_DSPARK_TARGET_PRUNE=13 INFERNIX_DSPARK_TARGET_PRUNE_WIDTH=10` completed, but its
acceptance was very low (one-rep 0.0623, decode 41.97 tok/s) because local DSpark acceptance
still uses the chain candidate laws, not the W18 target-tree candidate/acceptance data. Running
the full W18 target without the cut also hits an existing output-budget error
("generated-token round exceeds the remaining budget") when a tree round commits more tokens
than the remaining output budget. So the geometry is now wired, but target acceptance and
W11 selection are not faithful yet.

### Campaign conclusion

The release study selects V8.0 standard as the decode profile; V8.1's phase routing is a
quality/prefill option, not a decode default. The resumed Spancast/PoE experiment, the depth-10
geometry check and the draft-temperature cap all failed to produce a stable decode gain in the
current tree/artifact; PoE keeps a quality-screen signal only. WideEngram sharing is now the
default for the DSpark pool (with content-hash fallback), reducing model VRAM by 6 GiB; its
deterministic route is token-identical and has a real CTest regression. The fast-path quality
decode is run-to-run nondeterministic, so only the deterministic route supports an off/on
quality comparison. The V8.0-standard 20→10 target tree is the remaining decode feature; it
requires the absent learned `w11::Probe`, a per-layer live mask and parent compaction, and is
not implemented in this tree. No decode default was changed and no commit was created.

A4 (the `0-TV`/`bit-identical` label audit) is closed without a numerical change: the three
ALDRISE historical changelogs that carry the strongest `0-TV` claims now state the terminology
scope above the entries (proposal-law/named workload/same-hidden certificate, not universal
width equality), and `docs/maintainer/model-quality.md` §6 now has a central terminology paragraph
with the V8.0 §4.4 width caveat. The presets carry no `0-TV`/`bit-identical` labels. Active
`bit-identical` uses reviewed in the Qwen4/ALDRISE route are Op, kernel, hidden-vector or named-test
comparisons; no route-wide claim across widths/tree shapes remains. The `gamma-downshift` and
draft-temperature-cap comments now state the proposal-law scope explicitly; no label claims a new
guarantee.

### W11 probe port and target mask (post-conclusion)

The W11 Mix12 probe kernels (`w11_probe_norm/project/edges/select`) and sidecar loader were
ported into `src/ops/aldrise/w11_probe.cu` (`include/infernix/ops/aldrise_probe.h`) with the
real `models/mix12.bin`. The synthetic 20-node test `infernix_aldrise_probe_test
aldrise_probe_mask` (with `INFERNIX_W11_WEIGHTS`) checks the 10-survivor size, anchor bit and
predecessor closure; it passed (`mask=0000fe07`).

The target captures the layer-12 attention input (`ForwardBatch::probe_x`), copies the W18
parent/reach rows and runs the probe when `INFERNIX_W11_SELECT=1` and `INFERNIX_W11_WEIGHTS`
are set. With the W18 target, real masks are logged (`00079d03`, `000dc263`, `000f5027`, ...).
The mask is not applied to the tail yet: residual/io gather, compacted tree-row parent remap
and the GDN/QSA/PLE record remap remain to be written. The target still takes the first 10 rows,
so W11 selection is not yet active end to end.

### W11 selection application (partial)

With `INFERNIX_W11_SELECT=1` the W11 mask is now applied to the tail path: the custom
head/tail walk copies selected residual columns, gathers the staged ids/positions/rope and
n-gram/PLE fields, rebuilds a compacted 10-row W18 tree row with remapped parents, and writes
the selected tokens into the tail drafts. The selected mask is checked for anchor/parent
closure; non-closed masks fall back to the first ten rows. A W18 target run with pruning and
W11 selection completed many rounds (masks such as `00038557`, `00077207`, `000e0477`), then
stopped at the existing output-budget error at the end of the requested generation.

Still missing: the GDN/QSA/PLE record remap, the W17/W11 target acceptance and candidate-law
path, and the output-budget cap. The local acceptance still uses the DSpark chain candidate
planes, so the W11-selected route is not yet numerically faithful.

### Record remap, greedy tree acceptance, budget cap

- `w11_remap_record_columns` now gathers selected columns of the GDN record planes
  (conv/key/value/gate), QSA records and PLE records in place, ascending; the selected W11 tail
  runs through the remapped width-10 views.
- Ported `speculative_accept_greedy_tree` (the reference `gpu_verify_greedy_tree_k` tree
  acceptance) and routed greedy W18 tree rounds through it instead of the DSpark chain
  candidate planes.
- The W18 target now caps its width by the round's generated-token budget
  (`min(20, remaining)`), so the full-width W18 route completes: one-rep 86.17 tok/s,
  acceptance 0.155, 33 tree rounds.

The W18+W11 pruned route now also completes without the budget error (one-rep 52.09 tok/s,
acceptance 0.1049 with sampling; 55.51 tok/s, acceptance 0.1007 greedy). The low acceptance
still reflects the unported W17/W19 sampled candidate-law path and the W17 probe. The W11
selection, residual/io gather, compacted tree row and GDN/QSA/PLE record remap are in place;
W17 target-row selection and target acceptance still need the reference probe/acceptance work.

### W11 faithful completion (2026-12-17)

The W11 path is now the reference's width-preserving route rather than the stopgap compaction:

- **Probe/cut fidelity.** `w11::Probe` remains one instance per Program (never a process-global
  probe) and still validates the sidecar header, layer, FNV-1a hash and exact cut. Both real
  sidecars were checked against the release digests: `mix12.bin` (cut 12, Mix12 hash) and
  `mix16.bin` (cut 16, Mix16 hash). The probe input is now the attention input of the **cut
  layer** (`Forward::attention_input`), not the last head layer: the head runs layers `0..cut-1`,
  the probe runs on a copy of that residual at the cut layer, and the tail starts at the cut
  layer. The copy prevents the PLE injection performed for the probe from leaking into the tail.
- **Head.** `Forward::final_hidden` exports the final hidden after the final mixer, and
  `Forward::head_logits_from_hidden` runs the exact text head on already-mixed rows. The W11
  route gathers the retained rows through `w11::lm_gather` into the per-instance `w11::Head`,
  runs the LM head only on the survivor width, and scatters the result back to the original DFS
  columns (`w11_scatter_columns`). The hidden width is still the full tree width; only the
  row-independent final head changes width. The old physical column/record compaction remains
  available only for the non-W11 target-prune prototype.
- **Audit.** `INFERNIX_W11_CHECK=1` still compares the full-width LM head and the survivor-width
  Head logits word for word at every retained column via `w11::compare`; the report is
  `[W11 audit] keep=... cut=... lm_head_word_diffs=N`. Per-layer routed-expert audit capture is
  still open; the audit currently covers the head width change (the only width-changing step of
  this route).
- **Acceptance.** The greedy tree Op takes the device keep mask (`speculative_accept_greedy_tree`
  keep argument) and the W11 route passes it. Discarded rows are also detached from the
  verification tree on the device (`w11_detach_tree`), so the stochastic tree walk cannot enter
  them. The detach is applied after the full-width tail and before acceptance.
- **Graph-safe workspace.** The remap/scatter/detach translation unit uses only caller-owned
  device buffers and the supplied stream: no allocation, host copy, stream synchronization or
  free per call; the synthetic capture test captures selection + in-place remap in one graph and
  passes. The W11 buffers (probe input/scratch, parents/reach, mask/selection, residuals, final
  hidden, Head, logits) are planned in `DeviceLayout::w11` and allocated once with the Program;
  the probe mask is read on the host only for optional logging/audit, not on the normal path.

Measured smoke (GB10, FastQ-RHT16 target + DSpark-24 Deep, n-gram drafting off, `pp512+tg16`,
one rep): cut 12/keep 10 and cut 16/keep 12 both completed with the W11 route, logged a valid
closure mask (`000003ff` and `00000fff`), and the audit reported `lm_head_word_diffs=0`. The
decode acceptance stayed low (0.009–0.07 across these short runs) because the W18 tree's
stochastic proposal law is still the unported W19/W17 target-law path; the greedy tree accept
rate therefore remains a mechanism result, not a promotion.

Checks: `infernix_aldrise_probe_test` (synthetic head/scatter/remap/detach plus real Mix12 and
Mix16 probe runs), `infernix_qwen4_exp_speculative_test`, `infernix_qwen4_exp_fast_paths_test`,
`infernix_aldrise_dspark_test`, and `infernix_cuda_stack_check` pass. The next ordered work is
the faithful W17 two-cut cascade and W19 target-law verification; these are not implemented yet.

### W17 standard preparation: W20 DFS and the two-cut probe (2026-12-17, continuation)

The target tree builder for `INFERNIX_POE_W18_TREE` now follows the reference W17 standard
sequence: the existing `Poe::rank_tree` (Wide-L2 ranker over the pure and recurrent pools) feeds
the ported `w20_dfs_k` mapping instead of the RC18 selector. The W20 DFS preserves the original
DFS row indices and writes the same 20-row `tokens/parents/depths/ancestors/reach`, plus the
eight proposal side features, the original Wide rank permutation and the primary prefix length.
The host staging reads all of them through `poe_w17_tree_read`; the old RC18 builder remains
only behind `INFERNIX_POE_W18_DEBUG`. The W11 smoke on this tree still passes and now produces
varied survivor masks (e.g. `000e5217`, `000ecb03`, ...), i.e. it consumes a real branched tree.

The two-cut probe was ported verbatim from the reference `w17_probe.cuh` into
`src/ops/aldrise/w17_probe.cu` (`include/infernix/ops/aldrise_w17.h`): `Decision`, `Tree`,
`Weights`, `Tmp` and the per-instance `Cascade` with the Mix5 and Mix13 MIX2 sidecars
(`0xb257f42c` / `0xce88bf3b` headers, exact size and FNV-1a validation). `score()` runs the Wave
16 projection/edges MLP on the attention HC input; `select()` runs only after the router's Top-8
ids and applies the beta cold-expert cost and the primary prefix pinning. The real sidecars
`models/mix5_fp16.bin` and `models/mix13_fp16.bin` were exercised by
`infernix_aldrise_w17_test` on a synthetic 20-row tree: first cut `000f91ef` (14 rows), second
cut `0007806f` (10 rows, subset of the first cut), deterministic and predecessor-closed.

At the preparation stage the cascade forward was not active yet. The target integration below
now applies the two Decisions, compacts the hidden/router state and GDN/QSA/PLE records, and
passes the compact tree to attention, acceptance and commit. The cuts are currently after the
whole layer rather than between the router and the expert compute; W16 wide and W8 adaptive
remain after it.

### W17 cascade target integration (2026-12-17)

`INFERNIX_W17_CASCADE=1` now activates a two-cut verification forward in the Program when the W20
DFS tree is present (batch 1, Top-8 router, tree round). The two trained sidecars are loaded once
per Program (`INFERNIX_W17_MIX5`, `INFERNIX_W17_MIX13`), and the route runs:

1. layers 0..5 at full width 20 with the layer-5 attention input scored by Mix5; the real Top-8
   router ids of layer 5 are captured through `ForwardTap::routes`, then `select()` produces the
   first `Decision` (default `INFERNIX_W17_KEEP1=12`);
2. the hidden residual, GDN/QSA/PLE record planes, staged ids/positions/RoPE/PLE windows (and
   n-gram rows or the mapped cache slot columns) are compacted in place by the Decision; the
   compact tree row is rebuilt from the Decision's parent mapping and the original W20 depths and
   uploaded for layers 6..13;
3. the layer-13 attention input is scored by Mix13 with the first Decision as prior, the layer-13
   Top-8 router ids drive the second `select()` (default `INFERNIX_W17_KEEP2=10`), and the same
   compaction produces the final tree width and the final `drafts_` token list;
4. layers 14..39 and the final LM head run at the final compact width, and acceptance/commit see
   the compact tree row, records and extents.

The cut now happens inside the layer: `Forward::layer_mixer` runs the attention/GDN half and the
MLP hyper-connection input, `Forward::route_topk` reads the real Top-8 router ids from the
full-width MoE input (`ops::moe_route` with the same router projection), `select()` runs, the
residual/xm/inject columns, GDN/QSA/PLE records, staged io and tree row are compacted, and then
`Forward::layer_moe` runs the experts on the compact rows. The compact MoE re-routes its rows
(the router is row-local); the router op path, tile/reduction order and the exact bits can still
differ from the reference, so this remains a fast path requiring the numerical/quality gate.
The alpha/beta, core and keep widths remain environment-selected for the measurement phase.
Smoke with the W20 DFS tree, keep1=12, keep2=10, greedy `pp256+tg8` after the mid-layer change:
exit 0, cuts logged, decode 74.9 tok/s and acceptance 0.111 in the short run (a prior post-layer
smoke measured 0.091). W16 wide and W8 adaptive were added later in this record.

### Target-law sampled tree verification (2026-12-17)

The W17/W18 target tree rows now carry `SpeculativeTreeRow::reserved[0] =
kSpeculativeTreeTargetWalk`. Sampled tree acceptance no longer uses the DSpark chain candidate
planes: both the sparse-tree and the compact-screened kernels dispatch these rows to a new
`speculative_tree_warp_target` walk (the reference W19 `q.n == 0` fixed-child walk). At every
node the target distribution over its support is sampled once; the walk follows the matching
child if one exists and otherwise emits the sample as the terminal bonus. No proposal law,
candidate plane or rejection correction is read for those rows. Greedy rows keep the tree
greedy walk and the W11 keep-mask path; the chain rows of non-target rounds keep their existing
proposal-law rejection sampling.

The op test `tests/ops/test_speculative_tree.cpp` gained `target_tree_walk_case`: a synthetic tree
with a sharply peaked target and deliberately unrelated proposal candidates follows the target's
child path `[0,1,3]` and emits the target bonus, checking licensed tokens, accepted path and
counters. The sampling family test passes (including its `--fp32-logits` variant), and a sampled
W17 cascade smoke (`--temperature 0.6 --top-p 0.95`, keep1=12/keep2=10) completes. This closes
the tree-sampling half of item 3; W19's certified LM bank for the top-k target rows, the
precision-profile work (RC16–RC20), W16 wide, W8 adaptive and the profile ABBA/KL/quality
retests are still open.

### W8 adaptive width (2026-12-17)

`INFERNIX_W8_ADAPT_M=1` enables the reference W8 host width policy on the W20 DFS tree. The
policy sums the tree's per-node reach (expected accepted length including the bonus) and chooses
12, 16 or 24 rows using the reference thresholds (`mass <= 3.5` or `n < 16` -> 12; `mass < 6`
or `n < 24` -> 16; otherwise 24), retains the highest-reach nodes with DFS tie-breaking,
re-applies the ancestor-closure fallback and rebuilds the compact host rows (tokens, parents,
depths, reach, eight side features, and a rank permutation over the retained rows). The policy
is in `src/models/qwen4_exp/program/w8_adapt.h` and the Program applies it to the staged W18 tree
before building the verification row; W17 cascade/W11 target-prune branches are intentionally
not combined with this width mode.

Smoke `INFERNIX_W8_ADAPT_M=1`, greedy `pp512+tg16`: every round logged a mass around 1.7–2.4
and chose `m=12` (e.g. `[W8] W=20 mass=1.90796 keep=000e5637 m=12`), with the round completing
and decode 102.9 tok/s / acceptance 0.20 in the short run. The policy checks were added to
`infernix_qwen4_exp_fast_paths_test` (thresholds, closure/anchor and invalid-root rejection);
the test passes. W16 wide was ported later in this record (see below).

### Phase-routed W17 verify width (optional quality policy, 2026-12-17)

`INFERNIX_W17_PHASE_TOP12=1` adds the V8.1-style phase-routed width policy to the W17 cascade
only as an opt-in quality option (never a decode default). The Program detects the lane's
`<think>`/`</think>` phase from the DSpark router markers and uses
`keep1=14, keep2=12` inside thinking and `keep1=10, keep2=8` in the answer phase; without this
switch the explicit `INFERNIX_W17_KEEP1/KEEP2` values remain in force. The smoke on the
answer-phase bench corpus (`--temperature 0`, `pp256+tg8`) logged
`[W17 phase] think=0 keep1=10 keep2=8` and completed (`cut1 mask=000c5297 rows=10`,
`cut2 mask=00045217 rows=8`). The think branch was exercised with a temporary corpus starting
with token 248068 (`<think>`) plus the bench prompt: it logged
`[W17 phase] think=1 keep1=14 keep2=12` and completed (acceptance 0.047, decode 60.1 tok/s in
the short run, versus 0.032/54.5 for the answer-phase run at the same `pp256+tg16`). This is a
mechanism check of the optional policy, not a speed or quality promotion.

### W17 target walk on the certified top-k LM head (2026-12-17)

The reference W19 PCA32 LM bank is not ported. The tree already has the certified tiered
3-bit/1-bit LM head with exact rescoring and a `row_radius` certificate
(`include/infernix/ops/tiered_lm_head.h`, enabled by `INFERNIX_TIERED_LM_HEAD=1`); the W17
cascade now accepts a screened-head round (`--fast-path screened-lm-head`, with
`INFERNIX_TMP_SCREENED_VERIFY=0` so a multi-column verification may use it). In that path the
tail completes through `screened_text_head_compact`, the acceptance Op is the compact sparse
tree with the target-law walk, and the target distribution is the certified top-64 candidate
rows with their exact rescored logits instead of the full-vocabulary logits. This is the local
precision-profile target bank; it is a different certificate/implementation from the release's
W19 bank and is not claimed as its equivalent.

Smoke with W17 cascade (keep1=12/keep2=10), `INFERNIX_TIERED_LM_HEAD=1`,
`INFERNIX_TMP_SCREENED_VERIFY=0`, `--fast-path screened-lm-head`, sampled
`--temperature 0.6 --top-p 1.0 --top-k 20 --min-p 0.05`: exit 0, W17 cuts logged, clean
`screened tree verify` shapes and compact rescore counters, acceptance 0.038 in the short run.
The unscreened target walk remains the default; the reference RC16–RC20 and the full W19 bank
remain open.

### W16 wide host proposal builder (2026-12-17)

The host-side W16 wide model was ported (`src/models/qwen4_exp/program/w16_wide.h`): the
reference `w14wide` SAM / Beam / Builder and the fitted 40-feature Wide-L2 scorer. With
`INFERNIX_W16_WIDE=1` the Program builds a 20-row beam from the DSpark candidate planes, runs
the ported Wide builder and stages the resulting `tokens/parents/depths/reach`, the full-Wide
reach `rank` and the eight reference side features into the W18 target arrays. W17 cascade can
run on a W16-wide tree when both `INFERNIX_W16_WIDE` and `INFERNIX_W17_CASCADE` are set. The
W16 host build is synchronous inside `dspark_propose`; it is not graph-captured and it does not
own the reference's separate restore/tc3 cache (that cache is now owned by the DSpark instance;
see the full restored LM-head section below).

The W16 path bypasses Spancast and takes its neural candidates from the DSpark selector, because
Spancast overwrites the candidate plane with a one-hot chain law. The selector still picks the
greedy draft but writes the top-16 softmax `proposal_q` for W16 (`soft_proposal`), and the host
beam follows the reference's child limits (8 root children, 4 at depths 2..5, 2 afterwards) with
the greedy chain forced into the beam. These are local adaptations of the W9 neural beam, not
the reference beam's full conditional expansion.

Smoke (`INFERNIX_W16_WIDE=1`, greedy `pp256+tg8`, W16 log on): every round logged a 20-row W16
tree and completed; the proper selector-backed W16 route measured acceptance 0.045 (decode
64.0 tok/s) in this short run. W16 plus W17 cascade completed with non-prefix cuts, acceptance
0.111 and decode 76.2 tok/s. The earlier 0.111 value for W16 alone came from the degenerate
Spancast one-hot chain and is no longer representative. `infernix_qwen4_exp_fast_paths_test`
builds a 4-row beam through the host builder and checks the 4-row predecessor-closed tree; it
passes. The beam is still not the reference's internal `w9_draft` wide beam, so W16 remains an
opt-in experimental route, not a promoted profile.

### Restore/tc3: transposed Engram and full restored draft LM head (2026-12-17)

The per-call Engram key transpose in the Spancast-PoE path is now cached once per DSpark
instance: `SpancastRunArgs` carries an optional `transposed_engram` buffer and a
`restore_transposed` flag, the DSpark class owns the 64 KiB device buffer and fills it on the
first PoE call, and later calls skip `poe_transpose_kernel`. The 3.1 MiB TC3 weights were
already loaded once per resident specialist.

The full restored draft LM head is now ported as well. `poe_restore_lm_head` dequantizes all
`draft_vocab` rows once per DSpark specialist into a `[draft_vocab, 2048]` BF16 buffer at
construction (outside the captured proposal graph); the proposer then indexes it by the draft
vocab id (`f.full_lm`) instead of per-depth compact rows, and skips the per-call shortlist
dequant. It is enabled by default; `INFERNIX_W17_FULL_LM=0` selects the compact path. A direct
device comparison of the full rows against the compact dequant over the proposal's
`depth x 64` shortlist (depth 23 and 10) measured **0 mismatched BF16 values**, and the first
W17 round's probe decision matched the compact route (`000c56d7/000c5257`).

ABBA of the default full restored head against the compact fallback
(`tools/bench/abba.py`, 3 blocks, fresh processes, `pp1024+tg32`, greedy W17 cascade,
`--ngram-draft-tokens 0`): decode median ratio 1.0092 (worst 0.9629, pooled 1.0185, p 0.75) and
prefill median 0.9886 (pooled 0.9943, p 0.5); the `compact-again` noise arm had decode median
1.0879 (p 0.5). No difference was resolved, so enabling the restored head by default does not
show a measurable throughput regression at this scope.

### Profile-aligned retest: W17 standard vs full W20 (2026-12-17)

Both arms use the same FastQ-RHT16 artifact, DSpark-24 Deep drafter, full restored LM head,
exact target head (`INFERNIX_TIERED_LM_HEAD=0`, `INFERNIX_TMP_SCREENED_VERIFY=1`), n-gram
drafting off and greedy decode. `standard` is the W17 two-cut cascade (`keep1=12`, `keep2=10`);
`precision_full20` is the full W20 target tree with no cuts.

- ABBA (3 blocks, fresh processes, `pp1024+tg32`): `precision_full20` was better in every
  decode pair — median ratio 1.1025, worst 1.0790, pooled 1.1114, p 0.25 (Holm 0.5), not
  statistically resolved at three blocks. Prefill median 1.0169 (pooled 1.0257, p 0.75). The
  `standard-again` noise arm had decode median 1.0461 (p 0.5).
- Quality screen: standard W17 had prefill KL 0.078714 (full20 0.079217), decode greedy
  agreement 0.739258 (full20 0.714844), mean logprob -1.2928 (full20 -1.5557) and mean regret
  0.8438 (full20 1.0624) over 1,024 tokens. The W17 arm is therefore slower in this short
  comparison but slightly better on these quality measures; the difference is small and the
  W17 route is not round-to-round reproducible, so it is not a promotion result.

This is the profile-aligned local retest for the exact-head W17 vs full-tree choice. The
reference W19/LM-bank precision profile could not be built for this artifact (see item 4).

Smoke with the W17 cascade after the change (`keep1=12`, `keep2=10`, greedy `pp256+tg8`):
exit 0, cuts logged, decode 70.7 tok/s and acceptance 0.091 in the short run. The transposed
projection is numerically identical to the previous per-call form and does not change the
proposal law; only the redundant device work is removed.

## Final status of the ordered plan (2026-12-17)

This is the completion accounting for the five ordered items; it is deliberately not a promotion
claim.

1. **W11 faithful — mostly complete.** Probe per Program with real Mix12/Mix12-LongCode/Mix16
   validation, cut-layer attention-input scoring, full-width head/tail with `Head` LM gather and
   scatter, greedy keep-mask acceptance, tree detach for sampled trees, LM-head audit, and
   graph-safe caller-owned record remap/scatter/selection. Open: the audit covers the LM-head
   width change, not per-layer routed-expert outputs; the decode round as a whole is still
   host-driven, not one CUDA Graph; only the remap/selection primitives are capture-safe.
2. **W17 standard — partial.** W20 DFS target tree (`rank_tree` + `w20_dfs`), two-cut Mix5/Mix13
   probe, mid-layer cuts after the real Top-8 router and before expert compute, GDN/QSA/PLE
   record and io compaction, compact tree acceptance/commit, W8 adaptive width and a local
   host-side W16 wide builder are present. The full restored draft LM head and the transposed
   Engram projection are now cached once per specialist and used by default. Open: the W16 wide
   beam is derived from DSpark candidate planes instead of the reference `w9_draft` wide beam,
   the W16 host build is not graph-safe, W16 alone measured acceptance 0.045 while W16+W17
   reached 0.111 with non-prefix cuts in the short smoke, and W8 remains separate from W17
   cascade. Repeated identical W17 runs
   produced the same first-round cut but different later-round cuts; the W17 proposal route is
   not round-to-round reproducible in this engine and needs investigation before promotion.
3. **Acceptance target alignment — tree half complete.** Greedy tree acceptance takes the W11
   keep mask; W18/W20 tree rows with `reserved[0] == kSpeculativeTreeTargetWalk` use the exact
   target fixed-child walk and ignore DSpark candidate planes in both sparse and compact
   acceptance. Chain rows still use the proposal-law rejection path, and the reference W19
   target rows/bank are not the source of this walk (it uses full logits or the local
   certified/screened top-64 rows).
4. **W19/LM bank and RC16–RC20 — partial / not ported.** The reference W19 PCA32 certified LM
   bank is not ported; the local tree's certified tiered/screened LM head was wired into the W17
   target path and tested, but its quality screen was worse than the full-vocab exact head
   (KL 0.07953 vs 0.07900, decode agreement 0.790 vs 0.814), so it is not qualified. The reference
   PCA32 sidecar describes the base artifact's BF16 head against its NVFP4 Pass-1 proxy
   (`q4_lm_cert_pca32.bin`, ~17 MB, consumed by a 575 MB in-memory bank); this tree's FastQ-RHT16
   artifact stores `text/output_head` as `q8_g32_fp16`, and the reference tree contains only the
   bank consumer, not a certificate generator for a different head. That sidecar therefore
   cannot certify this artifact; the same applies to the W17 hot PCA32 sidecar. The core
   RC16/RC17/RC18 dual-pool ranking is present in the W18 PoE route: `rank_tree` consumes the
   pure `BasePool`, the recurrent `Outputs` and literal spans, then W20 DFS emits the target
   tree; the RC18 full-tree builder is also ported behind the debug switch. What is not ported
   is the reference `rc16span::Pools` + `w16tree` host-session packaging and the exact W9 neural
   beam export. RC20's practical role — W11 with the canonical BF16 KV rows — is already
   supported natively by this engine's target KV path; the reference QSA mirror kernel itself is
   not ported. Phase-routed Top-12 is implemented as an opt-in policy
   (`INFERNIX_W17_PHASE_TOP12=1`); both the think (`think=1 keep1=14 keep2=12`) and answer
   branches have now been exercised and complete, with no promotion claim.
5. **Retest — partial.** ABBA (3 blocks, fresh processes) of the standard full-vocab W17 route
   vs the screened-bank candidate found no resolved performance difference (decode median ratio
   1.1180, pooled 1.0875, p 0.5; noise arm median 1.0487, p 0.5) and the quality screen showed
   the screened-bank arm worse (above). A second profile-aligned retest of W17 standard vs the
   full W20 exact tree found full20 faster in every decode pair (median ratio 1.1025, pooled
   1.1114, p 0.25, not resolved at three blocks) with prefill parity, while the W17 arm had
   slightly better decode agreement (0.739 vs 0.715) in the screen. The release's true
   standard/precision artifact/profile matrix, full-tier runs, formal certify/IQS evidence and
   the remaining route comparisons are not complete.

Final verification run for this record: `infernix_qwen4_exp_speculative_test`,
`infernix_qwen4_exp_fast_paths_test`, `infernix_speculative_tree_test` (incl. the target-walk
case), `infernix_aldrise_dspark_test`, `infernix_aldrise_probe_test` and
`infernix_aldrise_w17_test` pass; the real Mix12/Mix16/Mix5/Mix13 sidecars pass those probe
tests; `infernix_cuda_stack_check` passes; `git diff --check` is clean. No commit was created.
`infernix_aldrise_dspark_test` now also checks the W16 `soft_proposal` path: a greedy selector
keeps its argmax draft but returns the top-16 candidate softmax instead of the one-hot law, and
the sampled columns are unchanged; it passes.
The W11 target-prune path with canonical BF16 KV (`cut=12`, width 20→10) also completed with
exit 0 and `lm_head_word_diffs=0`; the native BF16 KV path therefore covers RC20's practical use,
while the reference mirror kernel remains unported.

### Profile retest of the W17 route: standard vs screened-bank candidate (2026-12-17)

This is a first measured slice of item 5, not the complete release-profile retest. Both arms use
the same FastQ-RHT16 artifact, the same DSpark-24 Deep drafter, n-gram drafting disabled
(`--ngram-draft-tokens 0`), W17 cascade keep1=12/keep2=10 and greedy `pp1024+tg32`. The
**standard** arm uses the full-vocabulary exact LM head; the **precision** candidate uses the
certified tiered/screened head (`INFERNIX_TIERED_LM_HEAD=1`,
`INFERNIX_TMP_SCREENED_VERIFY=0`, `--fast-path screened-lm-head`).

- ABBA (`tools/bench/abba.py`, 3 blocks, fresh process per sample): decode median ratio 1.1180
  (worst 0.9836, pooled 1.0875, exact p 0.5, Holm 1) and prefill median ratio 1.0102 (pooled
  1.0069, p 0.5). The noise arm (`standard-again`) had decode median 1.0487 (p 0.5) and prefill
  0.9959 (p 1). No performance difference was resolved, and the noise arm is comparable to the
  candidate; there is no adoption result.
- Quality screen (`bench/qwen4/workflow.py quality --tier screen`): the screened-bank arm is
  **worse**, not better. Prefill KL 0.0795253 vs 0.0789977 for standard (top-1 agreement
  0.894203 vs 0.895363; mean NLL 1.587146 vs 1.584535 over 261,161 tokens). Greedy decode
  agreement 0.790039 vs 0.814453 over 1,024 tokens; mean logprob -1.122982 vs -1.043165; mean
  regret 0.736000 vs 0.668425. The quality degradation is real in this comparison and the
  screened-bank arm does not pass the quality gate.
- `infernix_cuda_stack_check` passes for the current build. The retest still lacks the release's
  true standard/precision artifacts/configurations, the complete profile matrix and the formal
  certify/IQS evidence; the screened-bank result must not be used to promote that route.
