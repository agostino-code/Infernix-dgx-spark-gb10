# Infernix

A from-scratch C++20/CUDA single-GPU inference engine retuned for the **NVIDIA DGX Spark** (`NVIDIA GB10`, `sm_121a`, 128 GB unified LPDDR5X, 64-bit Linux `aarch64`), based on [Infernix](https://github.com/Wallawalla47) and [NInfer](https://github.com/Neroued/ninfer).

## Features

- **Native `sm_121a` Execution**: Retuned CUDA kernels (`NVFP4 A4` TMA, `1:1` FP32 Tensor Core accumulation, 24 MiB L2 CTA rasterization) with unified-memory MoE residency and streaming Per-Layer Embedding (PLE) n-gram tables.
- **OpenAI & Anthropic HTTP Server**: `/v1/chat/completions`, `/v1/responses`, `/v1/messages`, and `/v1/decide` with streaming, reasoning controls, tolerant tool-call recovery, and constrained decoding (JSON Schema, regex, GBNF, choice grammars).
- **Multimodal Vision**: Built-in vision encoder support via `--vision`.
- **Speculative Decoding**: Multi-Token Prediction (`--spec mtp`), DFlash2 companion drafting (`--spec dflash2 --draft-model`), and n-gram copy drafting.
- **LoRA Adapters**: Runtime Hugging Face PEFT LoRA loading via `--lora <dir|adapter_model.safetensors>` with adjustable strength via `--lora-scale <float>` (supports `Qwen4ExpForCausalLM` `lm_head` adapters and Inkling 2).
- **Hybrid Prefix Cache & Quantized KV**: Content-addressed 64-token KV + GDN/conv state snapshots across GPU, host RAM, and disk, with 7 KV cache formats (`bf16`, `fp8`, `int8`, `k8v4`, `nvfp4`, `k4v2`, `vq2`).

## Supported Models

| Model | Architecture | Artifact / Download | Notes |
|---|---|---|---|
| **Qwen3.8-Flash-Next** | `Qwen4ExpForCausalLM` | [eugene-kamenev/Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix-FastQ](https://huggingface.co/eugene-kamenev/Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix-FastQ) | `FastQ-RHT16` (`69.999 GiB`), `--vision`, `--expert-a4-activations`, PLE n-gram volume, MTP. |
| **Qwen4-35B-A3B** | `Qwen4ExpForCausalLM` | [eugene-kamenev/Qwen4-35B-A3B-NVFP4-FastQ-RHT16-Infernix](https://huggingface.co/eugene-kamenev/Qwen4-35B-A3B-NVFP4-FastQ-RHT16-Infernix) | `FastQ-RHT16` (`21.2 GiB`), `--vision`, `--expert-a4-activations`, `--ban-cjk`, PLE n-gram volume, DFlash2-IncoAI drafter (`./presets/qwen4-35b-a3b.sh`; DSpine2 selectable with `QWEN4_SPEC=dspine`); optional Multilingual-Fix LoRA (`QWEN4_LORA=1`). |
| **Qwen4-35B-A3B (Dense8)** | `Qwen4ExpForCausalLM` | [eugene-kamenev/Qwen4-35B-A3B-NVFP4-Dense8-Infernix](https://huggingface.co/eugene-kamenev/Qwen4-35B-A3B-NVFP4-Dense8-Infernix) | `Dense8` (`21.8 GiB`), `--vision`, W4A16 two-term A4R experts, PLE n-gram volume, MTP, DFlash2. |
| **Qwen4-35B-A3B drafters** | `Qwen4ExpForCausalLM` (draft) | [agostino-code/Qwen4-35B-A3B-DFlash2-IncoAI-Infernix](https://huggingface.co/agostino-code/Qwen4-35B-A3B-DFlash2-IncoAI-Infernix), [wallawalla47/Qwen4-35B-A3B-DSpine2-NVFP4-Infernix](https://huggingface.co/wallawalla47/Qwen4-35B-A3B-DSpine2-NVFP4-Infernix) | Companion draft artifacts for `Qwen4-35B-A3B` via `--spec dflash2 --draft-model` (default) / `--spec dspine --draft-model`; both fetched by `./tools/download_models.sh --qwen4`. |
| **Qwen4-35B-A3B Multilingual-Fix LoRA** | PEFT adapter (`lm_head`) | [LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA](https://huggingface.co/LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA) | Optional `peft/` adapter (`peft/adapter_config.json` + `peft/adapter_model.safetensors`) fetched by `--qwen4`; off by default, enable with `QWEN4_LORA=1` (preset scale `0.8`). |
| **Muse Glimmer 1.5 30B** | Muse Glimmer | [wallawalla47/Muse-Glimmer-1.5-30B-NVFP4-Infernix](https://huggingface.co/wallawalla47/Muse-Glimmer-1.5-30B-NVFP4-Infernix) | NVFP4 single-file artifact (`19.3 GB`) with text, vision tower and DFlash2 drafter; 1M-token context, INT8 KV (`./presets/muse-glimmer.sh`). |
| **Inkling 2 Mini** | — | [wallawalla47/Inkling-2-Mini-Infernix](https://huggingface.co/wallawalla47/Inkling-2-Mini-Infernix) | Pre-converted `.infernix` artifact plus DFlash2 drafter. |
| **NemoChonk-Nano-95B-A7B-Preview** | `NemoChonkForCausalLM` | [agostino-code/NemoChonk-Nano-95B-A7B-Preview-NVFP4-Infernix](https://huggingface.co/agostino-code/NemoChonk-Nano-95B-A7B-Preview-NVFP4-Infernix) | NVFP4 / MXFP4 MoE (`53.5 GiB`, 2 parts), `--vision` (Pixtral + Mistral3 `patch_merge`), FP8 KV & indexer (`PromptPv8`), FP16 GDP, MTP + SuffixAutomaton n-gram, `262K` context (`./presets/nemochonk-nano.sh`). |
| **Qwen3.5 / Qwen3.6 / Qwen3.8** | `Qwen3_5ForCausalLM`, `Qwen3_5MoeForCausalLM` | [huggingface.co/wallawalla47](https://huggingface.co/wallawalla47) | Dense and MoE checkpoints. |

Other `.infernix` artifacts for **Qwen3.5**, **Qwen3.6**, and **Qwen3.8** can be found at [https://huggingface.co/wallawalla47](https://huggingface.co/wallawalla47).

### Download

[`tools/download_models.sh`](tools/download_models.sh) fetches the artifacts above into `models/` (or `--dest`):

```bash
./tools/download_models.sh                            # every artifact
./tools/download_models.sh --qwen                     # Qwen3.8-Flash-Next FastQ-RHT16 + its n-gram volume
./tools/download_models.sh --qwen4                    # Qwen4-35B-A3B NVFP4 FastQ-RHT16 + n-gram volume + DFlash2-IncoAI and DFlash2-Infernix drafters
./tools/download_models.sh --qwen38fn-uncensored      # Qwen3.8-Flash-Next abliterated (Huihui)
./tools/download_models.sh --inkling2                 # Inkling 2 Mini + its DFlash2 drafter
./tools/download_models.sh --check                    # verify what is present; download nothing
DEST=/data/models ./tools/download_models.sh --qwen4   # another destination
```

Each flag names the model it fetches. The uncensored flag names its base model (`--qwen38fn-uncensored`)
on purpose: another uncensored model gets a flag of its own rather than widening this one, so a
download never mixes artifacts from different models.

## Quick Start

### Prerequisites

Ubuntu 24.04 LTS (`aarch64`), CUDA 13.0, GCC 13.3:

```bash
sudo apt-get update && sudo apt-get install -y \
  build-essential cmake ninja-build pkg-config \
  libavformat-dev libavcodec-dev libavutil-dev libswscale-dev \
  libcurl4-openssl-dev
python3 -m pip install --user huggingface_hub
```

Install the model downloader once with `python3 -m pip install huggingface_hub` (provides `hf`).

### One-command install (server + models)

```bash
./install.sh                         # build infernix-serve and download all models into models/
./install.sh --model qwen4           # build + download one model selection
./install.sh --models muse-glimmer,nemochonk-nano
./install.sh --build-only            # build infernix-serve only
./install.sh --models-only           # download/verify only
./install.sh --check --model qwen4   # verify the binary and selected artifacts, then exit
./install.sh --dest /data/models --jobs 16
```

`install.sh` accepts `--model`/`--models` with `qwen38fn`, `qwen4`, `inkling2`,
`nemochonk-nano`, `muse-glimmer`, or `all` (the default). It configures `build-native` for
`sm_121a`, builds `infernix-serve`, downloads the selected artifacts with
[`tools/download_models.sh`](tools/download_models.sh), and verifies their sizes. See the
[installation and model download guide](docs/installation.md) for the artifact table, resume/HTTPS
options, and per-model launch commands.

### Build

```bash
cmake -B build-native -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=121a
ninja -C build-native -j "$(nproc)" infernix-serve infernix_bench
```

> [`Dockerfile`](Dockerfile) is untested; native host builds are recommended.

### Run

Start a Qwen4 preset:

```bash
./presets/qwen4-35b-a3b-global.sh
./presets/qwen4-35b-a3b-dflash2-infernix.sh
./presets/qwen4-35b-a3b-speed-single.sh
./presets/qwen4-35b-a3b-multilane.sh
./presets/qwen4-35b-a3b-fast.sh
```

The first is the global single-lane agentic preset: Qwen4-35B-A3B FastQ-RHT16 with DFlash2-IncoAI,
n-gram 31, `lm-head-draft`, a 1,048,576-token window and fp8 KV. `qwen4-35b-a3b-speed-single.sh`
is the single-lane speed-first variant (T=0.6, DRY off), `qwen4-35b-a3b-multilane.sh` is the
8-lane concurrency configuration and `qwen4-35b-a3b-fast.sh` the faster 8-lane profile.
`qwen4-35b-a3b-dflash2-infernix.sh` is the same global single-lane profile with the
DFlash2-Infernix drafter. Set
`HOST`/`PORT`, `MODELS_DIR`, or pass `infernix-serve` options after the script. See
[`presets/README.md`](presets/README.md) for the caveats and llama-benchy results.

See [HTTP Serving](docs/serving.md) for concurrency queueing (`--pending-timeout-ms`,
`--max-pending-requests`), PLE cache sizing (`--ngram-cache-mib`), and
`INFERNIX_DRAFT_EXPERT_PRUNE`.

### Serving Recipes & Launch Presets

Ready-to-use server configurations live in [`recipes/`](recipes/README.md): TOML files read by
`infernix-serve --config`. The scripts in [`presets/`](presets/README.md) start the server with one
recipe and its matching artifact. There is one launcher per downloadable model; Qwen3.8-Flash-Next
uses the download name `qwen38fn` and keeps Eugene's 4-lane native-window profile:

| Model | Launch preset | Recipe |
|---|---|---|
| Qwen4-35B-A3B (FastQ-RHT16 + DFlash2-IncoAI; DSpine2 optional) | `presets/qwen4-35b-a3b.sh` | `recipes/qwen4-35b-a3b.toml` |
| Muse Glimmer 1.5 30B (NVFP4, text + vision + DFlash2) | `presets/muse-glimmer.sh` | `recipes/muse-glimmer-1.5-30b.toml` |
| NemoChonk-Nano-95B-A7B-Preview (NVFP4/MXFP4) | `presets/nemochonk-nano.sh` | `recipes/nemochonk-nano.toml` |
| Qwen3.8-Flash-Next FastQ-RHT16 (`qwen38fn`) | `presets/qwen38fn.sh` | `recipes/qwen38fn.toml` |
| Inkling 2 Mini | `presets/inkling2-mini.sh` | `recipes/inkling2-mini.toml` |

```bash
# Qwen4-35B-A3B: 8 lanes, 262K context, 524K shared FP8 KV pool, DFlash2-IncoAI, --ban-cjk
./presets/qwen4-35b-a3b.sh

# Same, with the optional Multilingual-Fix lm_head LoRA (off by default)
QWEN4_LORA=1 ./presets/qwen4-35b-a3b.sh

# DSpine2 alternative to the default DFlash2-IncoAI drafter
QWEN4_SPEC=dspine ./presets/qwen4-35b-a3b.sh

# Muse Glimmer 1.5 30B: 4 lanes, 1M context, INT8 KV, DFlash2, vision
./presets/muse-glimmer.sh

# NemoChonk-Nano-95B-A7B-Preview: 8 lanes, 262K context, 524K shared FP8 KV pool, vision, MTP + n-gram
./presets/nemochonk-nano.sh

# Qwen3.8-Flash-Next (FastQ-RHT16): four sessions sharing a 524K-token INT8 KV pool, on port 8000
PORT=8000 ./presets/qwen38fn.sh
```

The presets resolve artifacts from `<repo>/models` by default. To serve from a shared model
directory, set `MODELS_DIR`, or point `MODEL`/`NGRAM`/`DRAFT` at the artifact files directly:

```bash
MODELS_DIR=/opt/etc/models ./presets/qwen4-35b-a3b.sh
```

Recipes can also be invoked without a preset. The artifact and n-gram volume always go on the
command line; the TOML keys are the long option names without the leading `--`:

```bash
INFERNIX_EXPERTS_ON_GPU=1 \
./build-native/apps/infernix-serve /path/to/Qwen4-35B-A3B-NVFP4-FastQ-RHT16-Infernix.infernix \
  --ngram-volume /path/to/Qwen4-35B-A3B-NVFP4-Infernix.infernix.ngram \
  --config recipes/qwen4-35b-a3b.toml
```

Command-line options override the recipe file, but a flag set in the file cannot be turned off
from the command line. Add `--plan` to print the resolved startup memory plan (weights, KV pool,
workspace) before any weights load — useful for multi-lane plans near the unified-memory limit.

### LoRA Adapters (`Qwen4-35B-A3B` Multilingual Fix)

Infernix supports loading a single Hugging Face PEFT LoRA adapter at startup via `--lora` and scaling its strength with `--lora-scale` (default `1.0`).

For `Qwen4-35B-A3B`, the [LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA](https://huggingface.co/LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA) adapter (`lm_head`, rank 37 per its `adapter_config.json`, ~18 MB weights) eliminates Simplified Chinese Hanzi leakage in non-Chinese languages (such as Thai, Korean, Japanese, and European languages) and works alongside DSpine2/DFlash2 speculative decoding without decode slowdown. The preset leaves it **off by default**; `./tools/download_models.sh --qwen4` fetches the two `peft/` files into `models/Qwen4-35B-A3B-Multilingual-Fix-LoRA/peft/`:

```bash
# Preset: uses the downloaded peft/ folder at scale 0.8
QWEN4_LORA=1 ./presets/qwen4-35b-a3b.sh

# Or pass another adapter folder and scale
QWEN4_LORA=/path/to/peft QWEN4_LORA_SCALE=0.8 ./presets/qwen4-35b-a3b.sh
```

`--ban-cjk` stays enabled either way (it is set in the Qwen4 recipe/preset). With an `lm_head` adapter the preset omits `--fast-path screened-lm-head`, which cannot combine with a `--lora` adapter on `lm_head` (`INFERNIX_TIERED_LM_HEAD` also backs off automatically). Direct binary invocation works the same way:

```bash
./build-native/apps/infernix-serve /path/to/Qwen4-35B-A3B-NVFP4-FastQ-RHT16-Infernix.infernix \
  --ngram-volume /path/to/Qwen4-35B-A3B-NVFP4-Infernix.infernix.ngram \
  --config recipes/qwen4-35b-a3b.toml \
  --draft-model /path/to/Qwen4-35B-A3B-DFlash2-IncoAI-Infernix.infernix \
  --ban-cjk \
  --lora /path/to/Qwen4-35B-A3B-Multilingual-Fix-LoRA/peft \
  --lora-scale 0.8 \
  --host 127.0.0.1 --port 8080
```

> **Tip:** `--lora-scale 0.8` was measured as the lowest scale that eliminates Simplified Chinese Hanzi leakage on multilingual prompts while minimizing logit perturbation relative to the unadapted base model. Both `infernix` and `infernix-serve` accept `--lora` and `--lora-scale`.

`lm_head` adapters cannot combine with the tiered/screened LM head: startup refuses
`--fast-path screened-lm-head` with a `--lora` adapter. **The Qwen4 presets apply this adapter by
default**: `./install.sh` (through `tools/download_models.sh --qwen4`) downloads it into `models/`,
and every preset launcher runs with the Multilingual-Fix LoRA unless you opt out. `LORA` names the
PEFT folder (or the safetensors file), `LORA_SCALE` its strength (default `0.8`), and a non-empty
`LORA` turns the tiered head off automatically. Set `LORA=` (empty) to run a preset without the
adapter, or `LORA=/path` to point at a different one:

```bash
./presets/qwen4-35b-a3b-global.sh                            # Multilingual-Fix LoRA on (default)
LORA= ./presets/qwen4-35b-a3b-global.sh                      # opt out: run without the adapter
LORA=models/other/peft ./presets/qwen4-35b-a3b-global.sh     # a different adapter
```

To fetch the adapter manually: `hf download LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA peft
--local-dir models/Qwen4-35B-A3B-Multilingual-Fix-LoRA`.

### RTX 5090 (`sm_120a`, x86-64)

The same sources build and run on a single GeForce RTX 5090 (32 GB). Kernels and route tables are
the GB10 ones: a cold-cache sweep found faster bit-exact 5090 routes for a few Qwen4 projections, but
they lost 3.5% in end-to-end decode, so they are not used. CPU experts take the AVX2 / AVX-VNNI /
AVX-512 VNNI routes on x86-64 hosts. Ubuntu 26.04 `x86_64`, CUDA 13.4:

```bash
sudo apt-get install -y libjpeg-turbo8-dev   # the repository pins the aarch64 libjpeg-turbo only
cmake -B build-native -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120a
ninja -C build-native -j "$(nproc)" infernix-serve
```

On a discrete GPU the Qwen4 routed experts are uploaded to VRAM when they all fit with 4 GiB to
spare (`INFERNIX_EXPERTS_ON_GPU=0` keeps them in pinned host memory instead). The defaults of
`run_qwen4_35b.sh` size the KV cache for GB10's 128 GB; on 32 GB use one 262K request:

```bash
KV_CAPACITY=262144 MAX_CONCURRENCY=1 ./tools/run_qwen4_35b.sh
```

Measured with `Qwen4-35B-A3B` `FastQ-RHT16` (converted with `--components text,vision,mtp
--screen-heads --proposal` from `RadixArk/Qwen4-35B-A3B-NVFP4`), int8 KV, MTP + LM-head draft, `c1`:
11.5 s startup, 20.3 GiB weights + 3.0 GiB KV in VRAM, n-gram table in RAM (19.1 GiB);
greedy decode 425-602 tok/s on 600-700 token answers (prose / code / summary / French);
138K-token prompt prefill 6.0 s cold, 0.1 s from the prefix cache.

## Performance Snapshot (`NVIDIA GB10`)

Measured on `Qwen3.8-Flash-Next` (`FastQ-RHT16`, `int8` KV cache, `68.8 GiB` GPU weights, `~14–16s` startup):

| Benchmark | Result |
|---|---|
| **`llama-benchy` (`pp2048 tg128 @ d0`, `c1 / c2 / c4`)** | `107.2` / `155.1` / `220.0 tok/s` |
| **Greedy decode (`c1`, real prompts, MTP)** | `101.6–122.5 tok/s` (`76.9–82.0%` acceptance) |
| **`262K` NIAH Gate (`2048` needles)** | **PASS (`2048/2048`)** at `163.4–365.6 tok/s` |
| **`tool-eval-bench` (`HC4-W4Dense`)** | **99 / 100** (`68` passed, `0` partial, `1` failed) |

## Documentation

> **Note:** Documentation for the DGX Spark build is in progress. Join the [Discord channel](https://discord.gg/4c5ZJ8rjtw) with any questions.

**User Guides**
- [Installation & Model Downloads](docs/installation.md)
- [CLI Guide](docs/cli.md)
- [HTTP Serving & API Reference](docs/serving.md)
- [Serving Recipes](recipes/README.md)
- [Launch Presets](presets/README.md)
- [Qwen3.8-Flash-Next Guide](docs/qwen3_8-flash-next.md)
- [Muse Glimmer 1.5 30B Guide](docs/muse-glimmer.md)
- [Weight Conversion Guide](docs/weight-conversion.md)
- [Perplexity & Quality Evaluation](docs/perplexity.md)

**Engineering & Architecture**
- [Performance Overview](docs/performance.md)
- [GB10 Optimization Roadmap](docs/gb10_roadmap.md)
- [Engine Architecture](docs/maintainer/engine-architecture.md)
- [Numerical Acceptance Policy](docs/maintainer/model-quality.md)
- [Documentation Map](docs/README.md)

## Credits

- **[Infernix](https://github.com/Wallawalla47)** ([Wallawalla47](https://github.com/Wallawalla47)) — base engine, `.infernix` v3 container, hybrid prefix cache, and `Qwen3.8-Flash-Next`
- **[NInfer](https://github.com/Neroued/ninfer)** ([Neroued](https://github.com/Neroued)) — original C++/CUDA engine and artifact architecture
- **[Strata](https://github.com/Niko1221/Strata)** ([Niko1221](https://github.com/Niko1221)) — single-GPU `Qwen3.8-Flash-Next` execution
- [IST-DASLab](https://github.com/IST-DASLab) (`llmq`), HyperQuant, Four Over Six, the Qwen team, and NVIDIA
