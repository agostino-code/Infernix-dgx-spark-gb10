# Upstream sync, 2026-12-03 (GB10 fork ↔ `wallawalla47/infernix`)

Status: continuing on branch `sync/upstream-20261203`, based on `main` at `205e3717c`; upstream
remote `https://github.com/wallawalla47/infernix.git`, `upstream/main` at `6abd9f41` (2026-12-03).
Common base `68c54356` (2026-10-05). `main` is untouched and nothing is pushed.

This round follows the 2026-11-24 campaign ([tasks](20261124-upstream-sync-campaign-tasks.md)): a
single merge is still a re-port campaign, and the fork stays on the selective fix port.

## 1. Why not a merge (re-measured)

`git merge-tree --write-tree HEAD upstream/main` (working tree untouched) reports **1,252 conflicted
files**: 624 add/add, 625 content, 6 rename. The 2026-11-24 campaign measured 1,168 at `f9c2e42c`
with a slightly different fork tip, so the window has not shrunk. Divergence from the base: 1,771
upstream commits against 995 local ones.

## 2. Ported

The first eight were already on the branch when this round started (started by the maintainer); the
last eight landed in this round.

| Local | Upstream | What landed |
|---|---|---|
| `c84a3ea9a` | `43ae5751f` | `verify_gguf_artifact` compares a padded Q8_0 matrix by its blocks |
| `fd75747e6` | `2a250d4b3` | a plain hyper-connection inject beside a Q8_0 down shares its parent |
| `daa855c84` | `27e6099c3` | a GGUF import's Q8_0 GDN output projection runs as a native projection |
| `5416a24ad` | `ec970cfcb` | the release build's three compiler warnings |
| `ece256c4f` | `90a12aad2` | every native GDN output projection of a GGUF import moves to Hugging Face order |
| `e3a0ab19c` | `97c216b9e` | grow the KV pool from the expert frames when the device refuses spare memory |
| `eddb89507` | `0d26ab816` | charge the FIFO allowance at admission, by arrival (fork's decision-lane-less variant) |
| `ade979126` | `62ea7fe31` | check the Inkling 2 KV pool against what it was sized in |
| `dde7673fa` | `963a42fcb` | prefix-cache: a supersession that does not happen passes no endpoint (clean, test included) |
| `71f78afe1` | `34b8e43c3` | qwen4_exp: a capture forgotten in flight keeps no result (adapted; upstream test needs the page-reuse path) |
| `4bcb03618` | `238117aa5` | Inkling 2: recovery forgets a drafted round and an open pause |
| `524544f93` | `5cd52267a` | Inkling 2: a pause's own endpoint creates no cached prompt tokens |
| `52cb5f372` | `8915317e7` | Inkling 2: a draft id outside the vocabulary never reaches the verify call |
| `4e2db71ad` | `d82b38114` | offloaded-moe: a silent fetch host past both bounds is reported silent (product only) |
| `4f48ffc0a` | `645b4762d` | artifact loader: safetensors member types, PEFT rank, sidecar sizes (the Windows sibling-name hunk is not ported) |
| `4725fd9ce` | `b41fde82d` | a plain hyper-connection inject beside a Q8_0 down is stored exactly (split mix; feature port through the fork's composed route) |

Two upstream fixes were already in the fork and needed no port: `029db6d0a` (Inkling 2 forgets a
cancelled pause's captures and a capture that lands after release) and `e08f327c6` (an undone
supersession restores every endpoint it displaced; `passed_by`/`passed_tick` are present).

## 3. Aborted or not applicable (this round)

- `905c9abd5` — the fork has no `--cpu-rates` option.
- `4aca6fa06` — needs the decision-lane scheduling feature and `AdmissionDecision::charges`; the
  fork's `0d26ab816` port is the id-based variant without decision lanes.
- `a2c496ced` — needs `ExpertResidency::shrink_bytes` and `program/elastic_kv.cpp`; this fork keeps
  `grow_kv` inline in `program_impl.h`.
- `0349b667e` — needs the HostExpertTier RAM-resize layer (`shrink_unpinned`, `shrink_pinned`,
  `begin_growth`), absent here.
- `1cf3fcd99` — needs `is_ggml_expert_only` and the IQ2_XXS/IQ2_XS/Q5_0 `QType`s, absent here.
- `220a55678` — per-message `output_config` is not a feature of this fork's Anthropic lowering (only the
  top-level form exists).
- `677876b8f` — needs the newer tolerant value-region reader (`find_unbalanced_parameter_close`,
  `lost_closer_before`); this fork's unclosed-value code is the older structure.
- `6bbd62ff4` — `src/serve/prefix_miss` here has no picture/content identification to extend.
- `3a043e77d` — needs the lossless noise-twin arithmetic (`bf16_noise`, `f32_noise`, `sqrt_noise`,
  `over_gap`); this fork's `noise.cuh` does not carry it.
- `d7249f3f5` — the fork's auto-context path has no such diagnostic line to reword.
- `bdad53517` — the fix guards a `std::length_error` this fork's constrained decoder never throws
  (the depth-bound predicate is upstream-only), and `test_argument_nesting_bound`, where its test
  lives, is absent.
- `9d9dd9710`, `d7b290c44`, `521eceaa1` — DSpine sources absent.
- `737949440` + `0b54f5acf` (the newest upstream) — need the RE-01 stage-1c `CallMarkers` refactor.
- `31fb96eef` — quality harness/configs absent.
- Launcher/ablate commits (`2caf06d9f`, `d5b89470a`, `0893fbac1`, `75458a81d`, `0cd2ad082`) — their
  files are absent.
- `645b4762d`'s A4 hunk (drive-qualified sibling part names) — Windows-only; this fork targets Linux
  aarch64, so only the loader's platform-neutral hunks were ported.

## 4. Verification (2026-12-03)

- `ninja -C build-native -j 20` green: server, tests and benches link.
- `infernix_cuda_stack_check` passes.
- Host tests pass: `infernix_scheduler_test`, `infernix_prefix_cache_index_test`,
  `infernix_serve_options_test`, `infernix_inkling2_chat_template_test`,
  `infernix_inkling2_dspark_config_test`, `infernix_tool_call_parser_test` (6/6).
- GPU tests, run outside the sandbox on the GB10 (`NVIDIA GB10` visible):
  `infernix_inkling2_kv_fit_test` and `infernix_qwen4_exp_prefix_state_test` pass.
- The KV-growth refusal test (`infernix_qwen4_exp_kv_growth_refusal_real_test`) was **removed as not
  suitable for GB10**: its scenario assumes a populated expert cache whose frames the growth can take (the
  WDDM 24 GiB case). On GB10 the expert cache holds 0 frames in both expert modes, so the fallback the test
  asserts is unreachable (experts on the GPU: the request completes but with 0 retries; offload: one retry,
  then the growth is refused for lack of frames). The product fix remains; it is compile-checked and has no
  real test on GB10.
- `infernix_inkling2_prefix_cache_real_test` (`INFERNIX_INKLING2_ARTIFACT`) fails at scenario 11 (SSD
  tier, 4096-token pool, 500 MiB Host tier) with the same admission message. Reproduced identically on
  `main` at `205e3717c` without any of these ports, so it is **pre-existing**, not a regression from
  this branch; scenarios 1-10 pass.
- `infernix_artifact_reader_test` passes with the new malformed-header refusals (`4f48ffc0a`).
- `infernix_hyper_connection_test` passes on the GB10, including the new split-mix oracle at
  T = 1, 5, 16, 17, 97 and 129 and the x equality with the composed mix over down alone.
- `infernix_cuda_stack_check` passes after the split-mix port.
- `tests/convert/test_ggml_import.py` could not run here (no converter Python environment with
  torch/gguf); the converter changes are `py_compile`-checked only.
- Not run: the qwen4 prefix-cache real test, the preemption real tests and the other real-artifact
  suites.

## 4b. GB10 fix found while verifying (not an upstream port)

The Inkling 2 `1m-single` preset refused its own 16.5 GiB KV pool on this GB10 with "4345 MiB of VRAM is
free" while ~90 GiB was allocatable: on unified memory `cudaMemGetInfo` reports only `MemFree`, and tens of
GiB of reclaimable file cache sit in the same LPDDR5X pool (an allocation there succeeds by evicting it).
`inkling2_kv_fit_bytes` now adds the snapshot's reclaimable pool on integrated GPUs, as the Qwen4Exp start
already does, and the refusals say "allocatable". Verified: the preset starts (KV pool 1,048,640 tokens,
engine ready, listening on 127.0.0.1:8099) and `infernix_inkling2_kv_fit_test` covers the integrated and
discrete cases.

## 5. Next (not done)

No GB10-relevant upstream fix from the triaged set remains unported: `b41fde82d` landed as
`4725fd9ce`, composed through the fork's GB10 hyper-connection route (no bf16_p12 decode, no a8-encoded
mix, both absent here) with its ops oracle and the exact-inject convert case.

Feature-scale, not a cherry-pick: `737949440`/`0b54f5acf` (RE-01 stage 1c `CallMarkers`, the newest
upstream).

Left out as not GB10-specific: `b04106804` (the exact NVIDIA 27B conversion recipe), the launcher and
ablation CLIs, and the Windows-only hunk above.

Gated by features/layers absent here: `130b112be` (thinking budget; serve features), `220a55678`,
`677876b8f`, `6bbd62ff4`, `3a043e77d`, `0349b667e`/`a2c496ced` (Host-tier resize, `shrink_bytes`),
`905c9abd5`, `4aca6fa06`, DSpine/ablate/launcher/quality.

The layer ports (prefix-cache Host/SSD, offload RAM resize, `CallShape`/`memoized`) remain the
prerequisites for the gated fixes, as recorded in the 2026-11-24 campaign (§6).

## 6. Sync workflow for the coming rounds (agreed 2026-12-03)

1. `wallawalla47/infernix` advances: fetch `upstream`, triage its commits (fix vs feature/layer), port
   the applicable fixes onto the fork's `main` (cherry-pick, adapt the tests, build and run the
   affected gates).
2. `eugene-kamenev/Infernix-dgx-spark-gb10` is the PR target: the PR branch is based on
   `origin/main` (eugene) and carries only the fixes eugene does not have yet — no presets,
   launchers, campaign docs or test scaffolding. It is pushed to `agostino-code` and opened as a PR.
3. `eugene-kamenev` advances (its own work or a merged PR): fetch `origin`, merge `origin/main` into
   the fork's `main` (bringing eugene's work in), then rebase the next PR branch on `origin/main`,
   dropping the fixes eugene already carries.
4. Keep the fork's refs minimal: `main` (integration) plus the current PR branch.
