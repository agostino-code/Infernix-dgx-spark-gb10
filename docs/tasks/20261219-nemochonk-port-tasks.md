# NemoChonk (Mistral 5 Nano) port tasks — 2026-12-19

Goal: add support for `mistralai/NemoChonk-Nano-95B-A7B-Preview` ("Mistral 5 Nano Preview", the
NemoChonk family) on the `feat/nemochonk` fork of `main`. The checkpoint is a consolidated
Mistral-NVIDIA model: 95.2B total / 6.7B active parameters, MXFP4 routed experts, FP8 trunk in the
reference, 1M context, multimodal input (text + image), 3-token MTP.

Reference implementation (authoritative mathematics): the Mistral vLLM fork
`mistral/Mistral5-NemoChonk-Preview`, `vllm/models/mistral/mistral_large5/` (model.py, gdp.py,
indexer.py, moe.py, mtp.py, wide_residual.py) and `vllm/models/mistral/common/layer_pattern.py`
+ `vllm/transformers_utils/configs/mistral.py` (`_remap_mistral_large5_args`). The checkpoint ships
`params.json` (no `config.json`) and a Tekken tokenizer (`tekken.json`).

## Architecture facts established from `params.json` and the safetensors index

- 72 numbered sublayers map to **40 decoder blocks** through `hybrid_layer_pattern`
  (`M-M-M*...`, 72 characters): mixers `M` = GDP linear attention (32 blocks), `*` = DSA
  full/sparse attention (8 blocks); feed-forward `-` = dense (4 blocks, squared-ReLU clamp 16),
  `E` = MoE (28 blocks), or none (8 blocks). Attention weights live at the mixer position, MoE
  weights at the block position (the `E` sublayer slot is empty), dense FFN weights at the `-`
  position.
- GDP (Gated DeltaProduct): 24 qk heads x 128, 24 v heads x 64, conv kernel 4, 3 householder
  vectors (the `3x` widths of wk/wv/w_beta), mamba2 output gate, softplus decay, A_log/dt_bias.
- DSA: 16 q heads x 256, 1 KV head (MQA), FP8 indexer (4 heads x 128, top-2048, own indexer on
  all 8 full-attention blocks via `dsa.sharing` = `full` at the `*` positions), FP8 KV cache.
  `head_dtype` float32 (`unemb_logits_in_fp32`).
- MoE: 512 routed experts (top-10), sigmoid routing with load-balancing bias in score space,
  top-k renormalized; latent shortcut MoE: routed_expert_{up,down}_proj around a 768-wide latent
  with RMS norm (`expert_latent_dim`, `shortcut_moe_pos1`), shared expert (w1/w2, intermediate
  4096), `routed_scale` 3.16. Routed expert matrices are **pre-packed MXFP4** (E2M1, 2 codes/byte
  along K, one UE8M0 scale per 32 K elements): w1 U8 [4096, 384] + scale [4096, 24], w2 U8
  [768, 2048] + scale [768, 128].
- Wide residual: 3 streams, per-branch reader/writer/retention logits (`attention_connection`,
  `ffn_connection`, `moe.shortcut_reader`, global `wide_residual_readout`).
- MTP: 1 layer (DSA + MoE, same geometry), depth 3, `mtp_linear` [3072, 6144], three norms.
- Vision tower: 30 layers (hidden 2048, 16 heads, ffn 6144, GELU-tanh), patch_conv 14x14,
  patch-merge projector (spatial merge 2, merging_layer [2048, 8192]), adapter in/out 3072,
  pre-projector norm. Image token ids 10/12/13.
- Other weights: BF16 trunk beside derived FP32 block scales (`qscale_weight`, one per 32 K
  elements) and FP32 `router_biases`; embeddings/output untied (262144 x 3072).

## Phase 1 (done in this session): artifact infrastructure + converter path

- MXFP4 artifact format `mxfp4_e2m1_g32_e8m0` in `g32_scale_rows16_v1`:
  `tools/artifact/codecs/mxfp4_g32.py`, `tools/convert/quantization/mxfp4.py`, format/layout/
  TensorOutput/methods/recipe registration, C++ `QType::MXFP4_E2M1_G32_E8M0` + geometry
  (`src/core/weight.h`, `src/core/weight_view.cpp`, `src/artifact/formats.cpp`); tests
  `tests/convert/quantization/test_mxfp4.py`, `tests/artifact/test_codecs.py`,
  `tests/artifact/test_reader.cpp`. (WIP present at session start; verified: 6/6 Python, C++
  reader test.)
- Adapter `tools/convert/nemochonk.py`: `params.json` detection/validation, hybrid pattern and
  sublayer->block mapping, text/vision/MTP config records, closed name mapping (sublayer weights,
  MoE grouping, expert code+scale consolidation, `qscale_weight` dropped), unselected-component
  skipping, shape cross-checks for the core geometry, expert source (packed MXFP4 import with an
  independent decode oracle).
- Recipe `nemochonk_nanobf16` in `tools/convert/official_recipes.py` (faithful BF16 + verbatim
  MXFP4 experts; router biases FP32) and `__main__.py` dispatch for `--model <snapshot>`.
- C++ registry: `Architecture::NemoChonk` / `NemoChonkForCausalLM` + `nemochonk_text`
  (`src/models/registry.*`), syntax-checked standalone.
- Tests `tests/convert/test_nemochonk.py` (21): pattern, real `params.json` fixture
  (`tests/convert/data/nemochonk/params.json`), validation corruptions, closed name mapping,
  synthetic checkpoint build, synthetic end-to-end conversion (6 MXFP4 + 3 FP32 + 127 BF16 jobs).
- Validated against the real checkpoint metadata (no weight reads): 60,861 tensors map to 31,053
  logical parameters (29,696 MXFP4 experts, 1,328 BF16, 29 FP32) + 112 dropped derived scales;
  40 text blocks, 30 vision layers, MTP layer 0.

Reproduce (converter environment; CPU conversion does not need the GPU):

```bash
SNAP=~/.cache/huggingface/hub/models--mistralai--NemoChonk-Nano-95B-A7B-Preview/snapshots/<rev>
/tmp/vqvenv/bin/python -m tools.convert --model "$SNAP" --recipe nemochonk_nanobf16 \
  --components text,vision,mtp --device cpu --out /path/to/nemochonk.infernix
```

(The real-weight conversion/loading is the user's to run; it reads ~59 GiB of weights.)

## Phase 2 (open): engine execution — the actual model support

Needed for the fork to serve the model; none of it exists yet on `feat/nemochonk`:

1. `src/models/nemochonk/` — `config.h/.cpp` (`parse_config` from the artifact config records:
   block plan, GDP/DSA/MoE/wide-residual/vision/MTP geometry), `load.h/.cpp` (bind the 31,053
   logical parameters: the block plan, expert banks or per-expert MXFP4 matrices, vision, MTP),
   `model.h`, `weights.h`, `execution/` (mathematics: GDP attention with conv/householder/decay,
   DSA sparse MQA with FP8 indexer and top-k, wide residual streams, squared-ReLU clamp FFN,
   latent shortcut MoE with sigmoid routing/renorm/bias, MTP steps, vision tower), `program/`
   (KV/conv state, graphs, prefill/decode).
2. Ops: check reuse of Qwen4Exp's GDN/QSA/hyper-connection/MoE ops for semantics that differ;
   new arithmetic needs FP32/FP64 naive oracles and lossless/fast-path qualification per
   `docs/maintainer/op-development.md` (FP8 indexer, DSA sparse attention, squared-ReLU clamp,
   sigmoid router with score-space bias, latent shortcut MoE, GDP decay/householder).
3. Engine integration: `src/runtime/engine/engine.cpp` (`normalize_options` artifact detection,
   `Engine::plan` dispatch) + a `nemochonk_instance.cpp` like `qwen4_exp_instance.cpp`; the
   converter's config records must be read by the new `parse_config` (architecture
   `NemoChonkForCausalLM` / `nemochonk_text`).
4. Frontend: tokenizer `tekken.json` (Mistral "n4-v6", ~262k vocab), image preprocessing (patch
   14x14, image 1540, image token ids), reasoning-effort/tool-call protocol if in scope.
5. Tests: synthetic op oracles, engine config/load tests; real-weight artifact tests are the
   user's to run (they load ~59 GiB into RAM).

## Progress log

- 2026-12-19 (round 2): text trunk execution live. New ops `mxfp4_dequant`,
  `wide_residual_read/write`, `clamped_relu2`, `gated_rmsnorm_groups`, `sigmoid_router`,
  `dsa_attention`, `gdp_prepare`/`gdp_compact`, `column_gather`/`column_accumulate`; stream
  parameters on `indexer_scores`/`indexer_topk` (the DeviceContext compute stream is
  non-blocking — ops launching on the legacy default stream were unordered). Execution:
  `execution/parameters`, `execution/forward` (chunked indexer+attention, host-side MoE expert
  grouping, per-active-expert MXFP4 dequant to BF16). Tests: `test_forward_real` (PASS on the
  57 GiB artifact: 4 ids, hidden [3072,4], logits [262144,4] FP32, last argmax 172826).
- 2026-12-19 (round 3/4): decode state `SequenceState` (DSA k/v + indexer k caches, GDP conv/SSM
  states) with state-seeded prefill and `decode_forward` (T=1); `test_decode_real`: T=2 exact
  against the full prefill; T>=3 differs by the `gated_delta_net` chunked route (T'=3T >= 8,
  kMinTokens=8) vs the recurrent decode route (3 steps) — the same chunked-prefill /
  recurrent-decode split as the reference. Open: Program (EngineCore contract), Frontend (Tekken
  resources + Mistral chat template + output session), engine instance + wiring, nsys.

- 2026-12-19 (round 5, Engine path + numerical bugs): the whole Engine route is live and the
  trunk is numerically checked. Frontend resources (`tokenizer.json` / `tokenizer_config.json` /
  `generation_config.json` from tekken.json) are wired into the converter's `build_model` and the
  C++ loader (`Model::resources`; `FrontendResources` carries the V15 control token ids);
  the artifact was re-converted with the resources (31,056 objects). The generic
  `text::Tokenizer` gained the Tekken pipeline (`kTekkenSplitPattern`, digit runs grouped from the
  right, no contraction suffix; 68-case golden vs mistral-common). The Mistral V15 chat encoding
  (`frontend/prompt.cpp`: normalizer's consecutive-role merging, tool-result ordering, Python
  json.dumps tool/settings/argument form, `[SYSTEM_PROMPT]`, `[AVAILABLE_TOOLS]`,
  `[MODEL_SETTINGS]`, `[INST]`, `[THINK]`, `[TOOL_CALLS]`/`[ARGS]`, `[TOOL_RESULTS]`) matches
  mistral-common on 20 prompt cases (tokenizer.json match too). The output session implements the
  `[THINK]` reasoning channel, EOS/stop strings, the thinking budget's injected `[/THINK]` and
  the Mistral tool-call parser; `Frontend`, `Program` (flat per-lane decode state, whole-prompt
  prefill, per-lane decode, sampling, commit) and `NemoChonkInstance` + Engine dispatch are wired.
  Real artifact: forward, decode, Program and Engine tests pass; the Engine generates
  `Hello! How can I help you today?` after the reasoning turn.
  Numerical verification: block 0 (GDP + dense FFN) was compared against a torch reference over
  the HF weights. That found and fixed three bugs: the causal-conv weights were read in the
  checkpoint's `[channels, taps]` order instead of the runtime's tap-major Tensor (converter now
  transposes them to `[taps, channels]`, loader binds that shape); the MoE shortcut read+norm is
  taken from the block-entry streams (not the post-attention streams, as the reference's
  `block_input` is); `clamped_relu2` rounds the squared activation once (not the clamped value),
  and `wide_residual_write` rounds the write/retention factors to BF16 like the reference. The
  model now answers `The capital of France is` with ` Paris` (argmax 13125, logit 18.3) and the
  chat prompt with the expected `[THINK]` first token (argmax 34, logit 35.5). Open: MTP/vision
  and constraints are not wired, and the new ops still lack permanent naive-oracle tests (the
  block-0 torch reference was a one-off); nsys profiling not started.
