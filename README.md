# Infernix — GB10 / DGX Spark (`sm_121a`) fork

Infernix is a from-scratch C++/CUDA inference engine for the Qwen3.5/3.6/3.8 family
(`Qwen3_5ForCausalLM`, `Qwen3_5MoeForCausalLM`, `Qwen4ExpForCausalLM`) and Inkling 2
(`Inkling2LoopForCausalLM`). This fork targets the **NVIDIA DGX Spark GB10** and adds GB10-specific
throughput and memory work on top of [upstream Infernix](https://github.com/wallawalla47/infernix).
The upstream README (architecture, upstream benchmarks) is preserved as
[README.upstream.md](README.upstream.md).

## What this fork adds

- **`sm_121a` build and GB10 tuning**: kernel schedules and launch shapes for the GB10's 48 SMs and
  24 MiB L2, plus unified-memory (UMA) policies for the integrated SoC.
- **FastQ-RHT16**: NVFP4 RHT-16 kernels, converter support and the default serving artifact.
- **`--decode-share`** mixed-load scheduling and **layer-stepped prefill** (opt-in).
- **Inkling 2 Mini on GB10** (W4 weights, DFlash2 drafter, batched draft-expert pruning).
- Serving recipes and launchers (this repository's `recipes/` and `presets/`), the GB10 benchmark and
  quality tooling (`bench/gb10_*`, `tools/kernel_ab`, `cuda-kernel-toolkit/`).

## Requirements

- NVIDIA DGX Spark / GB10 (compute capability 12.1, `sm_121a`), 128 GB unified LPDDR5X, 20-core Grace.
- CUDA 13.0, Ubuntu 24.04 (aarch64), GCC 13.3, CMake and Ninja.
- Disk: FastQ-RHT16 is ~70 GiB plus a ~27 GiB n-gram volume; Qwen4-35B-A3B ~21 GiB plus a ~19 GiB
  n-gram volume; Inkling 2 Mini ~19 GiB (plus its ~0.5 GiB drafter).

## Build

```bash
cmake -S . -B build-native -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=121a
ninja -C build-native -j "$(nproc)" infernix-serve infernix_bench
```

`infernix_ops` is built with relocatable device code, so the device link (`nvlink`) runs once per
invocation and takes ~1 minute; build the server and the bench together to amortize it. If the links
run out of memory, set `-DINFERNIX_LINK_JOBS=1`.

## Models

| Model | Architecture | Artifact / Download | Notes |
|---|---|---|---|
| **Qwen3.8-Flash-Next** | `Qwen4ExpForCausalLM` | [eugene-kamenev/Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix-FastQ](https://huggingface.co/eugene-kamenev/Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix-FastQ) | `FastQ-RHT16` (`69.999 GiB`), `--vision`, `--expert-a4-activations`, PLE n-gram volume, MTP. |
| **Qwen4-35B-A3B** | `Qwen4ExpForCausalLM` | [eugene-kamenev/Qwen4-35B-A3B-NVFP4-FastQ-RHT16-Infernix](https://huggingface.co/eugene-kamenev/Qwen4-35B-A3B-NVFP4-FastQ-RHT16-Infernix) | `FastQ-RHT16` (`21.2 GiB`), `--vision`, `--expert-a4-activations`, PLE n-gram volume, MTP. |
| **Inkling 2 Mini** | — | [wallawalla47/Inkling-2-Mini-Infernix](https://huggingface.co/wallawalla47/Inkling-2-Mini-Infernix) | Pre-converted `.infernix` artifact. |
| **Qwen3.5 / Qwen3.6 / Qwen3.8** | `Qwen3_5ForCausalLM`, `Qwen3_5MoeForCausalLM` | [huggingface.co/wallawalla47](https://huggingface.co/wallawalla47) | Dense and MoE checkpoints. |

[`tools/download_models.sh`](tools/download_models.sh) fetches every artifact this fork serves and
verifies the file sizes:

```bash
./tools/download_models.sh              # every artifact: Qwen3.8 FastQ-RHT16 + n-gram, Qwen4-35B-A3B + n-gram, uncensored Flash-Next, Inkling 2 Mini + drafter
./tools/download_models.sh --qwen       # only Qwen3.8-Flash-Next FastQ-RHT16 (and the shared n-gram volume)
./tools/download_models.sh --qwen4      # only Qwen4-35B-A3B NVFP4 FastQ-RHT16 (and its n-gram volume)
./tools/download_models.sh --uncensored # only the uncensored (Huihui) Qwen3.8-Flash-Next (shared n-gram volume)
./tools/download_models.sh --inkling2   # only Inkling 2 Mini
./tools/download_models.sh --check      # verify what is present, download nothing
DEST=/data/models ./tools/download_models.sh
```

If the `hf` transfer stalls, retry with `HF_HUB_DISABLE_XET=1 ./tools/download_models.sh`. The same
files can be fetched by hand (on a host whose IPv6 is down, `hf` can stall before the CDN:
`curl -4 -L -C -` the three `.infernix` parts instead):

```bash
hf download eugene-kamenev/Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix-FastQ --local-dir models/Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix-FastQ-Infernix
hf download eugene-kamenev/Qwen4-35B-A3B-NVFP4-FastQ-RHT16-Infernix --local-dir models/Qwen4-35B-A3B-NVFP4-FastQ-RHT16-Infernix
hf download wallawalla47/Huihui-Qwen3.8-Flash-Next-abliterated-FP4-Local-Infernix --local-dir models/Huihui-Qwen3.8-Flash-Next-abliterated-FP4-Local-Infernix
hf download wallawalla47/Inkling-2-Mini-Infernix --local-dir models/Inkling-2-Mini-Infernix
```

The Qwen artifact is `models/Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix-FastQ-Infernix/Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix-FastQ-RHT16.infernix`
(three shards plus `.conversion.json`) with its n-gram volume in the same directory,
`models/Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix-FastQ-Infernix/Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix.ngram`.
The uncensored Huihui artifact reuses this Qwen3.8 n-gram. Qwen4-35B-A3B is
`models/Qwen4-35B-A3B-NVFP4-FastQ-RHT16-Infernix/Qwen4-35B-A3B-NVFP4-FastQ-RHT16-Infernix.infernix`
(one file plus `.conversion.json`) with its own n-gram volume
`Qwen4-35B-A3B-NVFP4-Infernix.infernix.ngram` in the same directory. The uncensored launchers use
`models/Huihui-Qwen3.8-Flash-Next-abliterated-FP4-Local-Infernix/` (three parts plus its
`.conversion.json`), which shares the Qwen3.8 n-gram volume; Inkling 2 Mini is
`models/Inkling-2-Mini-Infernix/Inkling-2-Mini-Infernix.infernix` with
`models/Inkling-2-Mini-Infernix/drafter/Inkling-2-Mini-DFlash2-NVFP4-MLP-Infernix.infernix`.

## Run the server

The launchers in `presets/` start the server with one of the recipes in `recipes/`:

```bash
./presets/qwen3.8-fastq-262k-1lane.sh            # FastQ, one lane at the full native 262,144-token window
./presets/qwen3.8-fastq-524k-2lane.sh            # FastQ, two lanes at the extended 524,288-token window
./presets/qwen3.8-fastq-262k-4lane-524k-pool.sh  # FastQ, four 262,144-token lanes sharing one 524K-token pool
./presets/qwen3.8-uncensored-262k-1lane.sh       # uncensored (Huihui), one lane at the native window
./presets/qwen4-35b-a3b-1m-1lane.sh              # Qwen4-35B-A3B, one lane at the full native 1,048,576-token window
./presets/qwen4-35b-a3b-1m-2lane.sh              # Qwen4-35B-A3B, two lanes at the full native 1,048,576-token window
./presets/qwen4-35b-a3b-262k-4lane-524k-pool.sh  # Qwen4-35B-A3B, four 262,144-token lanes sharing one 524K-token pool
./presets/inkling2-mini-1m-single.sh             # Inkling 2, one lane at the native 1,048,576-token window
./presets/inkling2-mini-1m-4lane.sh              # Inkling 2, four lanes at 1M
```

`HOST`/`PORT` change the listen address; `MODEL`, `NGRAM` (Qwen), `DRAFT` (Inkling 2) and `BINARY`
point the launchers elsewhere; extra arguments pass through to `infernix-serve`. Check the result with
`curl -s http://127.0.0.1:8080/v1/models`.

Or launch the binary directly:

```bash
# Qwen FastQ
INFERNIX_EXPERTS_ON_GPU=1 INFERNIX_DRAFT_EXPERT_PRUNE=0.10 \
./build-native/apps/infernix-serve \
  models/Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix-FastQ-Infernix/Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix-FastQ-RHT16.infernix \
  --ngram-volume models/Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix-FastQ-Infernix/Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix.ngram \
  --config recipes/qwen3.8-fastq-262k-1lane.toml --host 0.0.0.0 --port 8000

# Qwen4-35B-A3B
INFERNIX_EXPERTS_ON_GPU=1 INFERNIX_DRAFT_EXPERT_PRUNE=0.10 \
./build-native/apps/infernix-serve \
  models/Qwen4-35B-A3B-NVFP4-FastQ-RHT16-Infernix/Qwen4-35B-A3B-NVFP4-FastQ-RHT16-Infernix.infernix \
  --ngram-volume models/Qwen4-35B-A3B-NVFP4-FastQ-RHT16-Infernix/Qwen4-35B-A3B-NVFP4-Infernix.infernix.ngram \
  --config recipes/qwen4-35b-a3b-262k-1lane.toml --host 0.0.0.0 --port 8000

# Inkling 2 Mini
./build-native/apps/infernix-serve \
  models/Inkling-2-Mini-Infernix/Inkling-2-Mini-Infernix.infernix \
  --config recipes/inkling2-mini-1m-single.toml \
  --draft-model models/Inkling-2-Mini-Infernix/drafter/Inkling-2-Mini-DFlash2-NVFP4-MLP-Infernix.infernix \
  --host 0.0.0.0 --port 8000
```

## Configurations

Recipes are TOML files under `recipes/` whose keys are the long options without the leading `--`;
the artifact (and the drafter) stay on the command line. `kv-capacity` and each option are documented
in [recipes/README.md](recipes/README.md); the launchers are in [presets/README.md](presets/README.md).

### Qwen3.8-Flash-Next (FastQ-RHT16, A4, `reasoning-effort medium`, INT8 KV)

| Recipe / launcher | Lanes | Window per lane | KV pool | Use for |
|---|---:|---:|---|---|
| `qwen3.8-fastq-262k-1lane` | 1 | 262,144 | 262,208 (3.56 GiB) | one full native window, the fastest single stream (16,384 chunk, 16 GiB n-gram cache) |
| `qwen3.8-fastq-1m-1lane` | 1 | 1,048,576 (YaRN ×4) | 1,048,640 (14.22 GiB) | one long extended window; not re-qualified beyond the native 262,144 |
| `qwen3.8-fastq-524k-2lane` | 2 | 524,288 (YaRN ×2) | 1,048,704 (14.22 GiB) | two sessions at the extended 524,288-token window (12,288 chunk, 2 GiB cache) |
| `qwen3.8-fastq-262k-4lane-524k-pool` | 4 | 262,144 | 524,544 (7.11 GiB) | four lanes at the native window sharing one 524K-token pool, general mixed serving |
| `qwen3.8-fastq-262k-4lane` | 4 | 262,144 | 1,048,832 (14.22 GiB) | four lanes each at the full native window (12,288 chunk, 2 GiB cache) |
| `qwen3.8-fastq-262k-8lane-nvfp4` | 8 | 262,144 | 2,097,664 (16.26 GiB) | eight full windows, NVFP4 KV (changes the output bits) |
| `qwen3.8-fastq-exact` | 1 | 262,144 | 262,208 (6.19 GiB) | deterministic reference route: A16, BF16 KV, no fast paths, no speculation |

### Qwen4-35B-A3B (NVFP4 FastQ-RHT16, native 1,048,576-token context, A4, `reasoning-effort high`, INT8 KV)

The artifact keeps KV only for its 10 full-attention layers; the other 30 are linear attention with a
fixed-size state, so the whole native window fits even at BF16 (these recipes keep INT8 KV for speed and
headroom; the exact route uses BF16). `kv-capacity = "auto"`
sizes the pool to the window, and the server prints the resolved capacity at startup. The recipes keep
the n-gram table in RAM (`ngram-residency = "ram"`) and use the chat template bundled in the artifact.

| Recipe / launcher | Lanes | Window per lane | KV pool | Use for |
|---|---:|---:|---|---|
| `qwen4-35b-a3b-262k-1lane` | 1 | 262,144 | auto | the artifact launcher's default window; fastest single stream |
| `qwen4-35b-a3b-1m-1lane` | 1 | 1,048,576 (native) | auto | one full native window, no YaRN |
| `qwen4-35b-a3b-1m-2lane` | 2 | 1,048,576 (native) | auto | two full native windows, no YaRN |
| `qwen4-35b-a3b-524k-2lane` | 2 | 524,288 | auto | two long sessions |
| `qwen4-35b-a3b-262k-4lane-524k-pool` | 4 | 262,144 | 524,288 | four lanes sharing one pool, general mixed serving |
| `qwen4-35b-a3b-262k-8lane-524k-pool` | 8 | 262,144 | 524,288 | eight short agent sessions (the artifact launcher's `--max-concurrency 8` profile) |
| `qwen4-35b-a3b-exact` | 1 | 262,144 | auto (BF16) | deterministic reference route: A16, BF16 KV, no fast paths, no speculation |

### Inkling 2 Mini (native 1,048,576-token context, W4 weights, DFlash2 drafter)

| Recipe / launcher | Lanes | Window per lane | KV pool | Use for |
|---|---:|---:|---|---|
| `inkling2-mini-1m-4lane` | 4 | 1,048,576 | 4,194,304 (66.0 GiB) | four full native windows |
| `inkling2-mini-524k-8lane` | 8 | 524,288 | 4,194,304 (66.0 GiB) | eight half-window sessions |
| `inkling2-mini-1m-single` | 1 | 1,048,576 | 1,048,640 (16.5 GiB) | one full window, leaves the rest of the unified memory free |

The model's n-gram drafting is documented as single-request in `tools/run_inkling2_mini.sh`; the lanes
themselves start with the engine's concurrency.

## Benchmarks

Two levels: the public **Engine** (`infernix_bench`) and the **server** (llama-benchy over HTTP).

### Engine benchmark

```bash
INFERNIX_EXPERTS_ON_GPU=1 INFERNIX_DRAFT_EXPERT_PRUNE=0.10 \
./build-native/bench/infernix_bench \
  --weights models/Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix-FastQ-Infernix/Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix-FastQ-RHT16.infernix \
  --ngram-volume models/Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix-FastQ-Infernix/Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix.ngram \
  --ngram-residency volume --prefill-chunk 16384 --kv-dtype int8 --expert-a4-activations \
  --spec mtp --draft-tokens auto --ngram-draft-tokens 31 --ngram-min-match 8 --lm-head-draft \
  -p 512,2048 -n 128 -r 3 --warmup 1 -o table
```

`-p` is the prefill length(s), `-n` the generated tokens, `-r` the measured runs and `--warmup` the
discarded ones; `--corpus`/`--prompt-ids` choose the prompts, `--max-ctx` pins the window, `--max-ctx`
plus `-pg` measures a full-window prefill, and `--help` lists the rest. For Inkling 2 use
`--spec dflash2 --draft-model <drafter> --draft-tokens auto --prefill-chunk 4096`;
the bench does not expose the serve's `--w4-weights`.

### Server benchmark (llama-benchy)

```bash
python3 -m venv /tmp/benchvenv && /tmp/benchvenv/bin/pip install tool-eval-bench
/tmp/benchvenv/bin/tool-eval-bench bench --perf-only \
  --base-url http://127.0.0.1:8000 --model Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix-FastQ-RHT16 \
  --format openai --temperature 1.0 --pp 2048 --tg 128 --depth 0 --concurrency 1,2,4 \
  --benchy-runs 3 --tokenizer /path/to/Qwen3.8-Flash-Next/tokenizer.json
```

For aggregate multi-lane comparisons, start the server with `--decode-share 0`: the default `0.5`
interleaves decode with a lane's prefill, which protects decoder latency but lowers burst throughput.

### Measured on this fork

FastQ-RHT16, A4, INT8 KV, 16,384 chunk, MTP `auto` + n-gram 31/8 + `lm-head-draft`,
`INFERNIX_DRAFT_EXPERT_PRUNE=0.10`, greedy, real prose (GB10, single request unless stated):

| Case | Prefill | Decode |
|---|---:|---:|
| single stream, 2,048-token prompt, 512 generated | 2,694 tok/s | 73.3 ± 1.8 tok/s |
| full native window, 262,000-token prompt, 128 generated | 2,912 tok/s (90.0 s) | 51.1 ± 3.4 tok/s |
| four lanes, 2,048-token prompts, 128 generated | 2,740 tok/s | 103.3 aggregate / 28.4 per stream |
| repeated text, 262,000-token prompt | 3,065 tok/s | 237 tok/s (n-gram copy) |

These are measurements of this build on this host, not published maxima; the llama-benchy cross-check
against the repository's benchmark table (and why `--decode-share` and the tokenizer matter) is in
[recipes/README.md](recipes/README.md#cross-check-with-the-repositorys-own-harness). Inkling 2 presets
are startup-validated (capacities in the table above) but have no throughput benchmark yet.

## Tests

```bash
ctest --test-dir build-native --output-on-failure --parallel "$(nproc)"
```

CUDA tests need the GPU; the `*_real` tests skip when their artifact environment variables are unset.

## Documentation

- Recipes: [recipes/README.md](recipes/README.md) · launchers: [presets/README.md](presets/README.md)
- Serving, API and protocols: [docs/serving.md](docs/serving.md) · CLI: [docs/cli.md](docs/cli.md)
- Engine architecture and ownership: [docs/maintainer/engine-architecture.md](docs/maintainer/engine-architecture.md)
- GB10 changelogs and rebase tracking: [docs/gb10/](docs/gb10/)
- Upstream README (architecture, upstream benchmarks): [README.upstream.md](README.upstream.md)

## Layout

`include/infernix/` public headers · `src/core` primitives · `src/artifact` container · `src/ops` kernels ·
`src/models` architectures and programmes · `src/runtime` engine · `src/serve` HTTP/API · `apps/` binaries ·
`bench/` benchmarks · `tests/` suites · `recipes/` configurations · `presets/` launchers ·
`tools/` tooling · `cuda-kernel-toolkit/` kernel profiling and A/B toolkit · `docs/` documentation.
