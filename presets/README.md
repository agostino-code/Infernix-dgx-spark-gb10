# Preset configurations

Ready-to-use `infernix-serve --config` files for the Qwen3.8-Flash-Next HC4/G4 artifact on DGX Spark
GB10 (128 GB unified LPDDR5X). They are TOML objects whose keys are the long option names without the
leading `--`; the artifact path and the n-gram volume stay on the command line.

```bash
MODEL=models/Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix-HC4-W4Dense.infernix
VOLUME=models/Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix.ngram

./build-native/apps/infernix-serve "$MODEL" \
    --ngram-volume "$VOLUME" \
    --config presets/subagents-4x256k.toml
```

Set `--host`/`--port` on the command line (or add them to a copy of a preset). Command-line options
override the file; relative paths in the file resolve against the launch directory. A flag set in the
file cannot be turned off from the command line.

## Which preset

| File | Window per lane | Lanes | KV dtype | KV capacity | Use for |
|---|---|---|---|---|---|
| `max-context-single.toml` | 262,144 | 1 | int8 | 262,208 tokens (3.28 GiB) | One long session that needs the model's full native window. |
| `max-context-single-1m.toml` | 1,048,576 (YaRN ×4) | 1 | int8 | 1,048,640 tokens (13.13 GiB) | One session with the runtime-extended window (see caveat). |
| `subagents-4x256k.toml` | 262,144 | 4 | int8 | 1,048,832 tokens (13.13 GiB) | Four subagents that each keep a full 256K window resident. |
| `subagents-8x256k-nvfp4.toml` | 262,144 | 8 | nvfp4 | 2,097,664 tokens | Eight subagents with a full 256K window each (quality caveat). |
| `serving-balanced.toml` | 262,144 | 4 | int8 | 524,544 tokens (7.63 GiB) | General mixed serving when total demand fits 512K tokens. |
| `exact-reproducible.toml` | 262,144 | 1 | bf16 | 262,208 tokens (7.2 GiB) | Deterministic reference comparisons; no fast paths, no speculation. |

All presets keep the fast-path MTP + n-gram draft profile (`spec = "mtp"`, `draft-tokens = "auto"`,
`ngram-draft-tokens = 31`, `ngram-min-match = 8`, `lm-head-draft`) that measured best on real serving
text, the 12,288-token prefill chunk, a 2 GiB n-gram row cache, a 4 GiB Host prefix-cache tier and
`decode-share = 0.5` on multi-lane servers. `--prefill-layer-steps` is deliberately absent (left at 0):
it is opt-in in this build because a rare resident-output divergence is still unexplained (roadmap
§4.7).

## Measured evidence (GB10, 2026-11-23, this artifact)

Startup capacity was read from each preset through `--config`; the full-context runs used
`infernix_bench --prompt-ids` with the same engine options:

| Preset | Startup | Full-context run |
|---|---|---|
| `max-context-single` | capacity 262,208; KV 3.28 GiB | 262,000-token prompt: prefill 81.9 s (3,198 tok/s), decode 40.7 tok/s |
| `max-context-single-1m` | capacity 1,048,640; KV 13.13 GiB | 1,048,000-token prompt: prefill 438.6 s (2,390 tok/s), decode 33.9 tok/s |
| `subagents-4x256k` | capacity 1,048,832; KV 13.13 GiB, 17.0 GiB free after startup | four concurrent 262,000-token prefills complete: 358 s wall for the four (84.4 s each, 3,103 tok/s) |
| `subagents-8x256k-nvfp4` | capacity 2,097,664; engine ready | not run at full 8×256K (memory-sizing probe only) |
| `serving-balanced` | capacity 524,544 | (capacity probe only) |
| `exact-reproducible` | capacity 262,208 (bf16 KV) | (startup probe only) |

Notes on the capacity numbers: the extra 64 tokens are the context-cost margin the engine keeps; a
request's prompt and its generated tokens share the window. A 262,144-token prompt plus any answer
exceeds a 262,144-token window, so the full-window tests use 262,000-prompt tokens and a few generated
tokens.

## Caveats

- **Eight lanes need a quantized KV.** The same 8×256K layout with INT8 KV asks for 100,732 MiB and
  does not fit (97,414 MiB allocatable after the Host-side claim); NVFP4 KV fits with capacity
  2,097,664 tokens. NVFP4 KV changes output bits, so validate with the fast-path quality gate before
  using it for scored work. A measured KV-depth campaign (roadmap §4.4) found decode throughput flat
  across KV formats at 32K/128K, so the quantized KV costs no measured decode speed.
- **1M context is YaRN-extended** (`rope-yarn-factor = 4`) beyond the model's native 256K window.
  The engine runs it and prefills it (measured), but quality beyond the native window is outside the
  artifact's qualified range; treat it as an extension and validate on your workload. The first token
  of a full 1M window costs ~7 minutes.
- **`subagents-4x256k` / `subagents-8x256k-*` reserve their full theoretical capacity.** Four full
  windows are 13.13 GiB of KV plus 66.1 GiB of weights; the display holds about 13 GiB, which is why
  the 8-lane INT8 layout does not fit. If you do not need every lane at 256K simultaneously, prefer
  `serving-balanced` (512K shared tokens) or a smaller `--max-context` per lane.
- Presets are starting points, not a benchmark harness: `--context-cost-presets`, `--vram-headroom-mib`
  and `--ram-free-mib` still describe your machine, and the launcher script `tools/run_server.sh` keeps
  its own argument set (add `--config presets/<file>.toml` to a direct binary invocation instead).
