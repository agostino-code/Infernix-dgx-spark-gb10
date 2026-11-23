# Preset configurations

Ready-to-use `infernix-serve --config` files for the Qwen3.8-Flash-Next HC4/G4 artifact on DGX Spark
GB10 (128 GB unified LPDDR5X). They are TOML objects whose keys are the long option names without the
leading `--`; the artifact path and the n-gram volume stay on the command line.

```bash
MODEL=models/Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix-HC4-W4Dense.infernix
VOLUME=models/Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix.ngram

./build-native/apps/infernix-serve "$MODEL" \
    --ngram-volume "$VOLUME" \
    --config presets/subagents-4x262144.toml
```

The binary listens on `127.0.0.1:8080` by default (`tools/run_server.sh` passes `--port 8000`); pass
`--host`/`--port` on the command line (or add them to a copy of a preset) to choose. Command-line options
override the file; relative paths in the file resolve against the launch directory. A flag set in the
file cannot be turned off from the command line.

Check that it is exposed before sending work:

```bash
curl -s http://127.0.0.1:8080/v1/models           # 200 + max_model_len (e.g. 262144)
curl -s -X POST http://127.0.0.1:8080/v1/chat/completions \
    -H 'Content-Type: application/json' \
    -d '{"model":"Qwen4ExpForCausalLM","messages":[{"role":"user","content":"hi"}],"max_tokens":8}'
```

A 404 on `/` is normal: only the API routes (`/v1/...`, `/health`, `/metrics`) are served. If the port
was never printed as `listening on http://127.0.0.1:<port>` the server did not start; if it says
`listening on` but connections are refused, check the `--host`/`--port` you launched with and any
firewall between the client and the host.

## The two requested configurations

| File | Guarantee | Window |
|---|---|---|
| `max-context-single-262144.toml` | **one session at the full native context: 262,144 tokens** (2^18), one lane | prompt + generated tokens share the 262,144-token request window; KV capacity 262,208 tokens (3.28 GiB) |
| `subagents-4x262144.toml` | **four subagent sessions, each at the full native 262,144 tokens at the same time** (4 × 262,144 = 1,048,576 tokens resident) | 262,144-token window per lane; KV capacity 1,048,832 tokens (4 × 262,208; 13.13 GiB) |

`max-context` is the whole request window, not a prompt-only limit: a session can spend all 262,144
tokens on prompt, answer or any split. The KV pool is sized to 262,208 tokens per lane, so it never
runs short of the 262,144 a lane may ask for. `subagents-8x262144-nvfp4.toml` extends the same
guarantee to eight lanes (8 × 262,144 = 2,097,152 tokens; KV capacity 2,097,664 = 8 × 262,208) and is
the only one of these that needs a quantized KV, because INT8 at that size does not fit.

## Maximum decode speed (single stream)

Decode is bandwidth-bound on the weights (plain greedy measured 46.4 tok/s = 231 GB/s, 93 % of the
GB10 roofline), so the fastest configuration is the one that lets speculative decoding buy the most
tokens per weight pass:

- **one lane** (`max-concurrency = 1`): every extra lane splits the same bandwidth, so the per-request
  rate falls (plain decode at c=4: 116.7 tok/s MTP aggregate = ~29 tok/s per request against 71.8 tok/s
  for one lane);
- **MTP + n-gram drafts, adaptive width** (`spec = "mtp"`, `draft-tokens = "auto"`,
  `ngram-draft-tokens = 31`, `ngram-min-match = 8`, `lm-head-draft`): fixed draft widths measured worse
  (W1 59.9 → W7 32.2 tok/s against 66.3 with `auto`), and n-gram drafting is what turns repeated or
  structured text into long accepted runs (measured 217 tok/s on repeated text against 46.4 plain);
- **fast paths on** (do not pass `--reproducible`): the qualified fast paths are where the speed is;
- **INT8 KV**: measured decode rates are flat across KV formats (45.4–46.2 tok/s at 32K, bf16 43.5 vs
  int8 43.8 at 128K), so a quantized KV gains no decode speed and INT8 keeps the quality;
- **stay at the native window**: with the extended 1M preset decode measured 33.9 tok/s against 42.0
  tok/s with the native 262,144-token preset (both with MTP), because a deeper context means more KV
  per token.

That is exactly [`max-context-single-262144.toml`](max-context-single-262144.toml) — no extra decode
preset is needed. Measured with that profile: **71.8 tok/s** on real prose (5-run mean, MTP + n-gram,
single lane), **217 tok/s** on repeated/structured text, **42.0 tok/s** with a session at the full
262,144-token window. For several simultaneous users, `serving-balanced.toml` or
`subagents-4x262144.toml` give the best aggregate (MTP at c=4: 116.7 tok/s aggregate vs 93.6 plain),
each stream slower than the single-lane case.

## Other presets

| File | Window per lane | Lanes | KV dtype | KV capacity | Use for |
|---|---|---|---|---|---|
| `max-context-single-1048576.toml` | 1,048,576 (YaRN ×4, **extended**) | 1 | int8 | 1,048,640 tokens (13.13 GiB) | when 262,144 tokens are not enough; not the native window |
| `subagents-8x262144-nvfp4.toml` | 262,144 | 8 | nvfp4 | 2,097,664 tokens (15.00 GiB) | eight subagents, each at the full native window |
| `serving-balanced.toml` | 262,144 | 4 | int8 | 524,544 tokens (7.63 GiB) | general mixed serving; 512K shared tokens, more decode headroom |
| `exact-reproducible.toml` | 262,144 | 1 | bf16 | 262,208 tokens (7.2 GiB) | deterministic reference comparisons; no fast paths, no speculation |

All presets keep the fast-path MTP + n-gram draft profile (`spec = "mtp"`, `draft-tokens = "auto"`,
`ngram-draft-tokens = 31`, `ngram-min-match = 8`, `lm-head-draft`) that measured best on real serving
text, the 12,288-token prefill chunk, a 2 GiB n-gram row cache, a 4 GiB Host prefix-cache tier and
`decode-share = 0.5` on multi-lane servers. `--prefill-layer-steps` is deliberately absent (left at 0):
it is opt-in in this build because a rare resident-output divergence is still unexplained (roadmap
§4.7).

## Full-window guarantee runs (GB10, 2026-11-23, this artifact)

Each run used `infernix_bench --prompt-ids` with a 262,000-token prompt and 144 generated tokens, i.e.
**exactly 262,144 tokens per session**, and completed successfully:

| Configuration | Sessions | Wall | Prefill | Decode | KV |
|---|---|---|---|---|---|
| `max-context-single-262144` (int8) | 1 × 262,144 | 104 s | 80.9 s (3,238 tok/s) | 42.0 tok/s | 3.28 GiB |
| `subagents-4x262144` (int8) | 4 × 262,144 (1,048,576) | 352 s | 81.8 s each (3,204 tok/s) | 31.0 tok/s | 13.13 GiB |
| `subagents-8x262144-nvfp4` (nvfp4) | 8 × 262,144 (2,097,152) | 661 s | 79.2 s each (3,310 tok/s) | 23.0 tok/s | 15.00 GiB |

The extended preset was validated separately: a 1,048,000-token prompt prefills in 438.6 s
(2,390 tok/s) and decodes at 33.9 tok/s with a 1,048,640-token capacity (13.13 GiB of KV). All six
presets also start cleanly through `--config` and report their capacity at startup.

## Caveats

- **Eight lanes need a quantized KV.** The same 8 × 262,144 layout with INT8 KV asks for 100,732 MiB
  and does not fit (97,414 MiB allocatable after the Host-side claim); NVFP4 KV fits with capacity
  2,097,664 tokens. NVFP4 KV changes output bits, so validate with the fast-path quality gate before
  using it for scored work. A measured KV-depth campaign (roadmap §4.4) found decode throughput flat
  across KV formats at 32K/128K, so the quantized KV costs no measured decode speed.
- **1,048,576 tokens are YaRN-extended** (`rope-yarn-factor = 4`) beyond the model's native 262,144.
  The engine runs and prefills it (measured), but quality beyond the native window is outside the
  artifact's qualified range; treat it as an extension and validate on your workload. The first token
  of a full 1M window costs ~7 minutes.
- **The multi-window presets reserve their full theoretical capacity.** Four full windows are 13.13 GiB
  of KV plus 66.1 GiB of weights, and the display holds ~13 GiB; if you do not need every lane at
  262,144 tokens simultaneously, prefer `serving-balanced` (512K shared tokens) or a smaller
  `--max-context` per lane.
- Prefill at these window sizes is minutes: size client timeouts accordingly (the measured numbers
  above include the full 262,000-token prefill).
- The presets set `chat-template` to the repository's `tools/chat_templates/qwen3_8.jinja` (relative to
  the launch directory) so system/developer messages keep their roles; add the same `--chat-template`
  if you launch from another directory.
- Presets are starting points, not a benchmark harness: `--context-cost-presets`, `--vram-headroom-mib`
  and `--ram-free-mib` still describe your machine, and the launcher script `tools/run_server.sh` keeps
  its own argument set (add `--config presets/<file>.toml` to a direct binary invocation instead).
