# Launcher presets

There is one launcher per supported model, and each launcher reads the matching TOML recipe in
[`../recipes/`](../recipes/README.md). The scripts select the artifact, its companion drafter and the
published model settings, then start `infernix-serve`; extra server options after the script name are
passed through.

| Model | Launcher | Recipe | Selected profile |
|---|---|---|---|
| Qwen3.8-Flash-Next | [`qwen3.8-fastq.sh`](qwen3.8-fastq.sh) | [`qwen3.8-fastq.toml`](../recipes/qwen3.8-fastq.toml) | 4 lanes at the native 262,144-token window, shared 524K FP8 KV pool, DFlash2 + 63-token n-gram drafts, A4 experts, A8 activations |
| Qwen4-35B-A3B | [`qwen4-35b-a3b.sh`](qwen4-35b-a3b.sh) | [`qwen4-35b-a3b.toml`](../recipes/qwen4-35b-a3b.toml) | 8 lanes at 262,144 tokens, shared 524K FP8 KV pool, DFlash2-IncoAI + 63-token n-gram drafts, A4 experts, A8 prefill, `--ban-cjk`, vision |
| Inkling 2 Mini | [`inkling2-mini.sh`](inkling2-mini.sh) | [`inkling2-mini.toml`](../recipes/inkling2-mini.toml) | one lane at the native 1,048,576-token window, INT8 KV, W4 weights, vision, DFlash2 drafter |
| NemoChonk-Nano-95B-A7B-Preview | [`nemochonk-nano.sh`](nemochonk-nano.sh) | [`nemochonk-nano.toml`](../recipes/nemochonk-nano.toml) | one session at 1,048,576 max context, FP8 KV with the fixed 512K shared block-paged prefix pool, vision, 16,384-token prefill chunks, adaptive MTP + SuffixAutomaton n-gram |
| Muse Glimmer 1.5 30B | [`muse-glimmer.sh`](muse-glimmer.sh) | [`muse-glimmer-1.5-30b.toml`](../recipes/muse-glimmer-1.5-30b.toml) | 4 lanes at the native 1,048,576-token window, INT8 KV, vision, bundled DFlash2 drafter |

Build `infernix-serve` first, download the matching artifact with
[`../tools/download_models.sh`](../tools/download_models.sh), then start the launcher:

```bash
ninja -C build-native infernix-serve

./tools/download_models.sh --qwen
./presets/qwen3.8-fastq.sh

./tools/download_models.sh --qwen4
./presets/qwen4-35b-a3b.sh

./tools/download_models.sh --inkling2
./presets/inkling2-mini.sh

./tools/download_models.sh --nemochonk-nano
./presets/nemochonk-nano.sh

./tools/download_models.sh --muse-glimmer
./presets/muse-glimmer.sh
```

`--qwen` downloads the Qwen3.8 target, its n-gram volume and its DFlash2 drafter; `--qwen4` downloads
the Qwen4 target, its n-gram volume, the DFlash2-IncoAI and DSpine2 drafters and the optional
Multilingual-Fix LoRA. The Inkling 2 Mini download includes its drafter; the Muse Glimmer artifact
contains its vision tower and drafter.

The launchers resolve files under `models/` by default. Set `MODELS_DIR`, or override `MODEL`,
`NGRAM`, `DRAFT`, `RECIPE` and `BINARY`; `HOST`/`PORT` (or explicit server options) choose the
listening address. The Qwen4 launcher also supports `QWEN4_SPEC=dspine`, `QWEN4_LORA=1` (or a PEFT
path), `QWEN4_LORA_SCALE`, `QWEN4_DRAFT_TOKENS`, `QWEN4_NGRAM_DRAFT_TOKENS` and
`QWEN4_DSPINE_CANDIDATES`; all fast-path environment defaults are overridable.

The selected profiles and their measurement evidence are documented in
[`../recipes/README.md`](../recipes/README.md).
