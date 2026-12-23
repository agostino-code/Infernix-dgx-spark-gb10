# Recipe configurations

Each supported model has one TOML recipe and one launcher in [`../presets/`](../presets/README.md).
The artifact path and n-gram volume stay on the command line; TOML keys are the long option names
without the leading `--`. Build `infernix-serve`, download the model, then use its launcher; the
launchers accept extra server options and `MODELS_DIR`/`MODEL`/`NGRAM`/`DRAFT`/`RECIPE`/`BINARY`
overrides.

| Recipe | Model | Download selection | Launcher |
|---|---|---|---|
| `qwen3.8-fastq.toml` | Qwen3.8-Flash-Next FastQ-RHT16 | `--qwen` | `presets/qwen3.8-fastq.sh` |
| `qwen4-35b-a3b.toml` | Qwen4-35B-A3B NVFP4 FastQ-RHT16 | `--qwen4` | `presets/qwen4-35b-a3b.sh` |
| `inkling2-mini.toml` | Inkling 2 Mini | `--inkling2` | `presets/inkling2-mini.sh` |
| `nemochonk-nano.toml` | NemoChonk-Nano-95B-A7B-Preview NVFP4/MXFP4 | `--nemochonk-nano` | `presets/nemochonk-nano.sh` |
| `muse-glimmer-1.5-30b.toml` | Muse Glimmer 1.5 30B NVFP4 | `--muse-glimmer` | `presets/muse-glimmer.sh` |

## Selected profiles

- **Qwen3.8-Flash-Next (`qwen3.8-fastq.toml`)**: the fastest measured GB10 profile — four lanes at
  the native 262,144-token window sharing a 524,288-token FP8 KV pool, DFlash2 drafting, 63-token
  n-gram proposals, A4 routed experts and A8 activations. The upstream-launcher measurement
  (T=0.0, pp2k/tg128) recorded 3.48k tok/s prefill at pp2k and 4.06k at pp16k, with decode
  c1 93.0–111.1, c2 146.8 and c4 204.3 tok/s. The target artifact is
  `eugene-kamenev/Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix-FastQ`; `--qwen` also fetches the
  matching DFlash2 drafter.
- **Qwen4-35B-A3B (`qwen4-35b-a3b.toml`)**: eight lanes at 262,144 tokens sharing a 524,288-token
  FP8 KV pool, DFlash2-IncoAI drafting with `lm-head-draft`, 63-token n-gram proposals, A4 routed
  experts, A8 activations, 4,096-token prefill chunks, vision and `content-guard = "stop"`.
  `ban-cjk = true` keeps CJK, kana, hangul and fullwidth tokens out of the Qwen4 sampler. The
  measured best `llama-benchy` profile recorded 158.4/236.8/335.2 decode tok/s at c1/c2/c4
  (2026-12-15, T=0, pp2k/tg128 @ d0). `QWEN4_SPEC=dspine` selects the downloaded DSpine2 drafter
  for its accepted-length policy; the optional Multilingual-Fix `lm_head` LoRA is off unless
  `QWEN4_LORA=1` (or a PEFT path) is set, and the launcher drops `--fast-path screened-lm-head`
  when that adapter is active.
- **Inkling 2 Mini (`inkling2-mini.toml`)**: the validated single-window profile — one lane at the
  native 1,048,576-token context, INT8 KV (~16.5 GiB), W4 weights, vision, the DFlash2 drafter,
  n-gram copy drafts 7/4, reasoning loop off and thinking preserved. No current `llama-benchy`
  result exists for this artifact in this checkout; this is the validated configuration and is not
  claimed as a measured throughput winner.
- **NemoChonk-Nano-95B-A7B-Preview (`nemochonk-nano.toml`)**: eight lanes at 262,144 max context
  with a 524,288-token shared block-paged FP8 prefix KV pool, 20,480-token prefill chunks, Pixtral +
  Mistral3 `patch_merge` vision, FP16 GDP state, FP8 KV and indexer, DFlash2 companion drafter +
  SuffixAutomaton n-gram and the GB10 fast-path environment defaults. `--nemochonk-nano` downloads
  the target and the `NemoChonk-Nano-95B-A7B-DFlash2-Infernix` companion; the launcher passes
  `--draft-model` and the recipe uses `spec = "dflash2"`. See the recipe and launcher for the
  measured prefill/decode numbers and sampling alignment.
- **Muse Glimmer 1.5 30B (`muse-glimmer-1.5-30b.toml`)**: four lanes at the native 1,048,576-token
  context, INT8 KV, vision (images and video) and the bundled DFlash2 drafter with automatic draft
  length. CLI prefill on the 2,370-token prompt at `prefill-chunk = 512` measured about 2.02k tok/s
  with the A4 fast path versus 1.03k with the old A16 fallback; the artifact card's sampling stays
  the default.

The artifact and n-gram paths in the recipes are resolved by the launchers under `models/`; a direct
invocation passes them explicitly:

```bash
./build-native/apps/infernix-serve \
  models/Qwen4-35B-A3B-NVFP4-FastQ-RHT16-Infernix/Qwen4-35B-A3B-NVFP4-FastQ-RHT16-Infernix.infernix \
  --ngram-volume \
  models/Qwen4-35B-A3B-NVFP4-FastQ-RHT16-Infernix/Qwen4-35B-A3B-NVFP4-Infernix.infernix.ngram \
  --config recipes/qwen4-35b-a3b.toml
```
