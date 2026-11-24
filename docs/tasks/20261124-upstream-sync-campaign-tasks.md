# Upstream sync campaign (GB10 fork ↔ `wallawalla47/infernix`)

Status: started 2026-11-24. Branch `sync/upstream-20261124`, based on `main` at
`3e9bdb60`; upstream remote `https://github.com/wallawalla47/infernix.git`, `upstream/main`
at `f9c2e42c` (2026-11-24). Common base `68c54356` (2026-10-05).

## 1. Why a plain merge is not the first step

A single merge of `upstream/main` into this fork has **1.168 conflicted files** (simulated with
`git merge-tree`; the working tree is untouched). The conflict count is a property of the fork's
divergence, not of the upstream window: even the first upstream week already conflicts heavily.

| Upstream frontier | Upstream commits since base | Conflicted files vs fork |
|---|---:|---:|
| 2026-10-08 `c2e3735b` | 274 | 796 |
| 2026-10-12 `8e216bec` | 394 | 840 |
| 2026-10-19 `344a6a29` | 484 | 895 |
| 2026-10-26 `a7ceed90` | 600 | 782 |
| 2026-11-02 `8be60d4d` | 758 | 696 |
| 2026-11-09 `cc1ca419` | 944 | 887 |
| 2026-11-16 `2aca67f7` | 1.040 | 1.003 |
| 2026-11-22 `877d1246` | 1.371 | 1.132 |
| 2026-11-24 `f9c2e42c` | 1.520 | 1.168 |

Of the fork's 2.753 changed files (excluding `cuda-kernel-toolkit/`), **2.418 were also changed
upstream**; 557 of the conflicts are **add/add** (both sides independently created the same path,
e.g. tests, tools and shape tables), so they are semantic choices, not text merges. Conflict
buckets: `src/ops` 386, `tests` 189, `src/models` 121, `shapes/` 92, `bench` 53, `tools` 52,
`src/serve` 48, `src/runtime` 46, `src/core` 43, `docs` 28, `include` 27, other 63.

A full merge is therefore a re-port campaign (freeze + weeks), not a sync step. It stays open;
it is not attempted here.

## 2. Policy for this campaign

- Port **upstream fixes relevant to Qwen4Exp/serve/runtime**, one per commit, on the sync branch.
  Upstream features and Inkling 2 work are out of scope.
- `git cherry-pick -x` when the patch is structurally compatible (small text conflicts may be
  adapted by hand).
- **Abort** when the fix depends on an upstream-only layer (the `CallShape`/`memoized` planning
  layer, citations, Inkling 2); record it here instead of forcing it.
- Each ported fix: compile the touched TU, build `infernix-serve` plus the qwen4 test targets,
  and run the non-real tests. Real-artifact tests skip without their environment variables and
  are noted as unverified.

## 3. Ported (branch `sync/upstream-20261124`)

| Commit | Upstream | What landed |
|---|---|---|
| `22452546` | `02e5bf06` | The activation scan skips the MTP block's K/V-only attention call. Adapted to this fork's `attention(...)` signature: the guard is `call.kv_only`, not upstream's `shape.kv_only`. |
| `98fcf814` | `a88da128` | A replay lane reports every call's tokens; the prompt rule still applies to a prompt resumed below its counted frontier. Clean 3-way merge with one context hunk. |
| `49fc52c1` | `7aa1b85a` (partial) | The two independent call-validation items: `run_mtp` checks `residuals.ne[0]` (the residual width), and `ple_embedding_impl` checks the BF16 n-gram rows' width before enqueuing the gated upload. The `begin_call`/`check_call`/`run_split` refactor and the `memoized` eager-scope change are not portable: this fork has no upstream `call_shape`/`memoized`/`plan_walk_*` layer. |

Verification: `ninja -C build-native infernix-serve infernix_qwen4_exp_forward_real_test
infernix_qwen4_exp_expert_activations_test infernix_qwen4_exp_call_plan_test
infernix_qwen4_exp_fast_paths_test infernix_qwen4_exp_memory_plan_test
infernix_qwen4_exp_ngram_volume_test` succeeds. `ctest` on those targets: 5 passed,
`infernix_qwen4_exp_forward_real_test` skipped (no artifact environment), 0 failed. The fixes are
therefore compile- and plan-tested, not exercised on a real artifact yet.

## 4. Aborted ports (structural conflicts)

- `cbeac70b` `fix(prefix-cache): keep a conversation's resume state on a small Host tier` —
  7 conflicting sources plus one delete/modify (`prefix_index_host.cpp`), across
  `prefix_program.cpp`, `program_impl.h`, `prefix_index*`, `prefill_walk.cpp` and
  `hybrid_cache.cpp`. Needs a manual port against this fork's prefix cache.
- `6c8db709` `fix(serve): stream reasoning that follows answer content` — 3 conflicts; upstream's
  `anthropic_messages.h` carries `CitationRegistry`/`CiteParser` state this fork does not have,
  and the test conflict is a large block. Needs the citations feature first.
- `7aa1b85a` as a whole — the cherry-pick inserted upstream's `CallShape`/`memoized`/`plan_*`
  layer into `forward.cpp`; reverted, its two tail items landed as `49fc52c1`.

## 5. Backlog (upstream fixes since the base)

`src/models/qwen4_exp` has 91 non-Inkling `fix` commits, `src/serve` 77, `src/runtime` 80. Priority
candidates, in order:

1. `1f53d4e5`, `824d757c` — a trimmed last layer runs its experts / keeps its dense shared
   expert's routes (MTP/tree correctness).
2. `cbeac70b` — prefix-cache resume state on a small Host tier (manual port).
3. `91182eab` — forced tokens count toward a request's presence and frequency penalties (sampling).
4. `1a9532ba`, `fa8020ca` — `/v1/decide` and scoring-server correctness.
5. `cda3dcae`, `d443333c`, `da29fb52`, `6aee83ad` — n-gram volume, KV growth and lease recovery.

Do not bulk cherry-pick the 91: each must be checked against this fork's divergent implementation;
the three ports above show the hit rate and the failure mode.

## 6. Full-merge campaign (deferred)

If the full merge is wanted, it needs: a feature freeze, a dedicated worktree, a per-subsystem
triage (ours for `shapes/` and GB10 launch geometry, upstream for shared tests/tools/docs, manual
for `src`), a build/test gate per subsystem, and the CUDA 13.0 (this host) vs 13.4 (upstream's
minimum) reconciliation. The measured 1.168 conflicts bound the work; stage it over weeks.
