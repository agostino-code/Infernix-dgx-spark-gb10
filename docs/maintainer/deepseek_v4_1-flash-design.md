# DeepSeek-V4.1-Flash-1214 on Infernix (GB10, sm_121a): design

**Status: implementation in progress** on branch `feat/deepseek-v41`. This is the current authority
for the DeepSeek track and the explicit product-change declaration AGENTS.md requires for a new
mathematical architecture. The earlier upstream track (`deepseek_v4_1-flash-design.md`, RTX 5090,
1017) was abandoned (issue #39 "not planned") and removed; this re-implements the model natively in
Infernix for GB10. Numbers labelled *upstream* are read from the 1017/1214 reference
(`config.json`, `inference/model.py`, `kernel.py`, `engram.py`, safetensors headers); the 1214
`config.json` and reference `inference/` are byte-identical to 1017, only the weights differ.

## 1. Product change

Infernix gains a fourth model family: **`DeepseekV41ForCausalLM`** (model type `deepseek_v41`).
It is a new mathematical architecture, so per AGENTS.md it requires this explicit product change.
No generic model graph, family base class, plugin discovery or string-driven execution is added;
the implementation is explicit, like the existing families.

## 2. Scope

The full model on GB10 (sm_121a, 48 SM, 128 GiB unified LPDDR5X):

- **Text**: 40 layers — 0–19 causal encoder, 20–39 decoder (CED). mHC residual, MLA+indexer
  attention, MoE (384 routed experts, top-6, + 1 shared), Engram n-gram retrieval.
- **DSpark / MTP**: 3 drafter blocks (indices 40–42, `mtp.0-2`), Markov head rank 256, confidence
  head, 5 draft positions per pass.
- **Vision**: DeepSeek-ViT (32 layers × 1,024) + aligner (0.97 GB BF16).
- **Weights**: routed + DSpark experts as **VQ** (iVQ/hVQ, DQVL v3) in the 1214 release; dense
  tensors FP8 E4M3 / BF16 / FP32 as stored.
- **Residency**: GB10 exposes ~121.7 GiB of unified memory (128 GB LPDDR5X). The 1214 release is
  the quantized one and the artifact keeps its stored representations: routed/DSpark VQ experts
  107.75 GB, the Q4_K dense skeleton 4.41 GB (330 tensors imported verbatim — never dequantized to
  BF16, which would add ~11 GB), F32 params 0.16 GB, norms/vectors BF16 0.20 GB → **112.52 GB
  (104.79 GiB)** over 921 text parameters (only the Engram 10 and the MTP dense 69 remain for
  Phase 3), leaving ~16.9 GiB for KV, workspace, activations and the OS. The **Engram tables**
  are not in the artifact: two FP8 E4M3+UE8M0 sidecar tables of 384,006,168 and 384,016,682 rows
  (256 value bytes + 8 scale bytes per row) = **~202.8 GB on SSD**, read per token (2 layers x 24
  rows x 264 B). Compressed KV at BF16 is ~29.7 KB/token (18 ratio-2 + 20 ratio-1 layers, one
  512-wide entry per compressed position), so the full 1M context (~31 GB plus the indexer keys)
  does not fit the ~17 GiB headroom beside the resident model: long context needs a compressed or
  quantized KV store (the engine's KV codecs) or paged/offloaded KV, and the context budget must be
  sized against the measured free memory. This reuses the Qwen4Exp expert-offload tiers rather than
  inventing new ones.

Non-goals: a second execution platform, large-scale continuous batching, priority/QoS.

## 3. Boundaries (AGENTS.md)

- **Core** physical primitives; **artifact** framing/materialization; **Ops** closed math/state.
- **Models** (`deepseek_v41`) own fixed mathematics, config interpretation, logical parameter
  binding, frontend semantics and finite execution composition. Immutable Model data owns selected
  weights; native Parameters supply operands to planning and Program execution.
- **Program** owns mutable state, workspace, context stores and CUDA Graphs; Programs share no
  mutable state.
- **Runtime** owns execution contracts and Engine publication; **product/serving** own input
  acquisition and protocol. Model code does not acquire media or own transport.

## 4. Architecture (upstream reference)

| Quantity | Value |
|---|---|
| Layers | 40 + 3 DSpark blocks; 0–19 encoder, 20–39 decoder (CED) |
| Hidden | H = 5,120; RMSNorm eps 1e-20, weight multiplies |
| Residual | mHC, 4 streams (20,480 wide), 24 mixing coefficients/sublayer from one projection, Sinkhorn 20 iter, eps 1e-6, single pass |
| Attention | MLA: 64 query heads × 512 (last 64 rotated, interleaved pairs); one 512-wide KV entry per position used as key **and** value; q_lora rank 1,280; output low-rank in 8 groups (8 heads × 512 → 1,024), then 8,192 → 5,120; learned sink logit/head; softmax scale 512^−½ |
| Attention sources | L0–1: window 128 only. L2–19: window + compressed entries ratio 2 (Full at 2, 8, 14). L20–39: window + compressed ratio 1 (Full at 20; Reindex at 24, 28, 32, 36). DSpark: window only |
| Indexer | 32 heads × 128, top-512 compressed positions/query; decoder two levels (L20 keeps 2,048 blocks × 8 positions = 16,384 candidates) |
| RoPE | compressed layers θ=160,000 + YaRN (factor 16 over 65,536, β 32/1); L0–1 + DSpark θ=10,000 no YaRN |
| MoE | every layer: 384 routed experts, top-6, + 1 shared; width 2,304; SwiGLU clamp 10 (gate ≤ 10, up ∈ [−10, 10]) |
| Router | FP32 logits; score √softplus; selection on score + `bias` (text) / + `bias_vl` (image spans); weights = normalized(+1e-20) × 1.5 |
| Engram | before L1 and L14: n-grams orders 2–4 over a 99,092-id compressed vocab, 8 hash heads/order, 24 rows × 256 values per layer+token; tables of 384,006,168 and 384,016,682 rows |
| DSpark | 3 blocks (window attention, mHC, MoE 128 experts top-3), conditioned on L37–39; 5 draft positions (anchor + 4 noise, id 128,799); Markov head rank 256; confidence head |
| Vocabulary | 129,280 (128,000 BPE + 1,283 added); untied embedding/head; final RMSNorm after last collapse |
| Context | 1,048,576 |
| Stored formats | **1214 VQ GGUF** (the imported release): routed+DSpark experts VQ iVQ-hVQ (107.75 GB, ggml type 42 VQBLOB); dense skeleton Q4_K (4.41 GB — attention q_a/q_b/kv/output_a/output_b, shared experts, embeddings, output head, indexer q_b); routers/compressors/indexer BF16 (0.33 GB); Engram `wkv` + MTP dense FP8 E4M3 (UE8M0 per 32×32, 0.88 GB); norms, mHC params, sinks, router biases FP32 (0.16 GB); Engram tables FP8 E4M3 (UE8M0 per 32) sidecar on SSD. Official MXFP4 release: attention/shared FP8 E4M3 (UE8M0 per 32×32). |
| Vision | DeepSeek-ViT, 32 × 1,024 + aligner (0.97 GB BF16) |

Activation quantization **MX8** (`act_quant`, ue8m0 scale) feeds every FP8/FP4 linear, the window
entries and the attention output before `wo_a`; FP4 weights take the same MX8 input (the reference
casts them to FP8 and runs an FP8 GEMM — part of the trained forward, not a shortcut).

**mHC reference semantics** (DeepInfer `v4_modules/mhc_ops.py`, `mhc_modeling.py`; TileKernels
`mhc/`). The 24 mixing coefficients are 4 pre + 4 post + 16 comb, not a 24-way softmax:
`mixes = (fn · flatten(R)) · rsqrt(mean(R²) + norm_eps)`;
`pre = sigmoid(mixes[:4]·scale[0] + base[:4]) + pre_eps`;
`post = post_mult · sigmoid(mixes[4:8]·scale[1] + base[4:8])`;
`comb = mixes[8:24]·scale[2] + base[8:24]` reshaped 4×4; `comb` is softmaxed over its last dim,
`+eps`, column-normalised over the first dim `+eps`, then 20 total passes alternating row/column.
`hc_pre` = `Σ_s pre[s]·R[s]`; `hc_post` = `post[k]·f + Σ_j P[j,k]·R[j]`, each one BF16 rounding.
`hc_shifted` is **true** for this release (DeepInfer's default; the 1214 config does not set it):
each sublayer's pre mix works on the next sublayer's trunk (the first sublayer uses pre
[1, 0, 0, 0]), the last sublayer's pre collapses the trunk, and there is no HC head.
`norm_eps` = the text RMSNorm eps (1e-20), `pre_eps` = `sinkhorn_eps` = `hc_eps` (1e-6),
`post_mult` = 2. The `mhc_mixes` / `mhc_pre_apply` / `mhc_post` Ops implement this arithmetic and
qualify against an FP64 oracle in `tests/ops/test_mhc.cpp`.

**VQ expert storage is forced, not optional.** The 40 `blk.{L}.ffn_exps_vq.blob` + 3
`mtp.{T}.ffn_exps_vq.blob` tensors are DQVL v3 blobs at ~1.6 bits/weight (per-layer E4M3 codebook,
per-row F16 gain, 12-bit main stream + 13th-bit plane on L0–13). Decoding them to a standard
Infernix expert record (nvfp4 4-bit, fp8 8-bit) would enlarge the routed banks several-fold and
push the artifact far past the 106 GB the VQ release occupies, so the experts stay stored as VQ
records and the MoE GEMM decodes `e4m3(cb[idx])·gain` fused in-kernel on SM121. The converter
imports the blobs bit-exactly (no re-quantization); the existing `tools/artifact/codecs/` have no
VQ codec, so a new one is added. This mirrors how the Qwen4Exp NVFP4 banks are imported exactly.

**The VQ blobs carry a non-standard ggml type id that collides with an existing Infernix type.** In
the 1214 GGUF the `ffn_exps_vq.blob` tensors are ggml type **42**, which the YoungAi `v41_quantize`
exporter names `VQBLOB` — but `tools/artifact/codecs/ggml.py` already binds id 42 to `Q2_0`
(`GgmlType("ggml_q2_0", 42, 64, 18, 1.0)`), and `GgufStore`/`block_geometry` resolve a type purely by
id. A naive read would therefore misdecode every VQ blob as Q2_0. The DeepSeek converter must read
the blobs through a dedicated VQBLOB path — the raw byte span at the tensor's offset, length
`nbytes` — and never through `BY_GGML_ID`/`block_geometry`. The rest of the 1214 GGUF uses standard
ids (F32=0, Q4_K=12, I32=26, I64=27, BF16=30, FP8_32X32=44), so only the VQ blobs need the special
case. This is recorded here so the weight import (Phase 1c) does not trip on it.

## 5. Plan (phases)

0. **Design** (this doc) + product change. *(this commit)*
1. **Converter**: VQ (iVQ/hVQ, DQVL v3) codec + recipe → `.infernix` artifact; dense/Engram/MTP/vision import.
2. **Scaffold**: `Architecture::DeepseekV41`, registry, `src/models/deepseek_v41/` config + Model/Program skeleton + `sources.cmake`.
3. **Core Ops**: mHC (Sinkhorn single-pass), MLA+indexer, MoE-384/top-6, MX8 act-quant — each qualified against an independent FP32/FP64 oracle.
4. **Engram** volume + lookup; **DSpark/MTP** drafter; **DeepSeek-ViT** vision.
5. **Instance + Engine dispatch** (`deepseek_v41_instance.cpp`); serving/frontend (tokenizer 129,280, chat template, tool calls).
6. **Real-artifact tests** + prefill/decode/MTP-acceptance benchmarks at the claimed scope.

## 6. Acceptance

- Every new Op qualified against an independent oracle (AGENTS.md `op-development.md`); packed
  inputs independently decoded with their stored scales.
- The reproducible route (`--reproducible`) stays deterministic and request-invariant on the
  artifact; the lossless route's bits are unchanged by this track.
- Real-artifact forward / score / lossless tests pass on GB10; prefill, decode and MTP
  acceptance are benchmarked with `bench/run_kv_matrix_bench.sh`-class whole-inference evidence.
- A throughput number is admitted only when the same work is verified computed.
## 7. Execution semantics (the Program's contract)

Derived from `tools/ds41_ref.py` (`SeqState`, `Layer.attention`, `Layer.forward`); the Program must
reproduce this state machine per sequence.

**Per-sequence state, shared down the stack** (`SeqState`): `compress_kv` (BF16 after
`fp4_quant(latent, 16, e4m3)`: `[clen, 512]`, `clen = s / r`), `index_k` (BF16 after
`fp4_quant(k, 32, e8m0)`: `[clen, 128]`), `topk_idxs` (`I32`, `[<=512, T]`, sorted, offset by the
window count, -1 for none), `cand` (`U8`, `[ceil(clen/8), T]`, set by the candidate source layer).
A source layer publishes its state entry; the following layers of the same ratio read it.

**Layer modes** by `compress_ratios[L]`: 0 (L0-1, window only), 2 (L2-19, ratio-2 entries),
1 (L20-39, ratio-1 entries). `kv_source` = {2, 8, 14, 20} publish `compress_kv` (and, for the
indexer, `index_k`); `index_source` = {2, 8, 14, 20, 24, 28, 32, 36} publish `topk_idxs`;
`cand_source` = L20 publishes `cand` when `ceil(clen/8) > 2048`; layers after L20 (`uses_cand`)
mask their scores by it.

**Attention sub-block flow** (x = `rms_norm(hc_pre(...), attn_norm)`, one sequence `s` tokens):
1. `qr = rms_norm(x * q_a^T, q_a_norm)` (BF16 linear, FP32 accumulate); `q = (qr * q_b^T).view(s, 64, 512)`;
   interleaved RoPE on the last 64 dims (theta 160000 + YaRN for ratio > 0, theta 10000 for
   L0-1 and DSpark); `act_quant(q, 32)` only inside the indexer path — the attention query stays
   unquantized (`rope(q)` then straight to `sparse_attn`; the reference does not `act_quant(q)`).
2. `kv = act_quant(rope(rms_norm(x * kv^T, kv_norm)), 32)` — the per-position KV entries [s, 512].
3. compressed path (ratio > 0): `latent = compressor(x)` on kv-source layers (ratio-2:
   per-pair softmax gate + RMSNorm; ratio-1: linear + RMSNorm); at the index source,
   `index_k = fp4_quant(rope(rms_norm(latent * wk, k_norm)), 32)`; the indexer scores
   `relu(q_idx·index_k)` per head, times `proj(x)/sqrt(128*32)`, masks `d >= floor((t+1)/r)`
   (and by `cand` for Reindex layers, or computes `cand` at L20), top-512 with ties to the lower
   position; at kv-source layers `compress_kv = fp4_quant(rope(latent), 16, e4m3)`.
4. KV rows for `sparse_attn`: `[per-position kv (s rows) | compress_kv (clen rows)]`;
   `idxs = [window_idxs(128) | topk_idxs]`; the Op gathers those rows with the sink in the
   softmax denominator, scale `512^-0.5`.
5. inverse interleaved RoPE on the output's last 64 dims, `act_quant(o, 32)` over the 8 groups
   (each `[1024, 4096]` unit), the block-diagonal `wo_a` (8 independent `[1024, 4096]` GEMMs),
   flatten to 8192, then the `wo_b` `[5120, 8192]` linear.
6. mHC post update; then the FFN sub-block: FFN mHC mixes, `ffn_norm` + `hc_pre`, the MoE
   (`moe_router` → `act_quant(x)` → `moe_experts_vq` over the top-6 + the shared expert through
   `linear`/`swiglu_clamp`/`linear` → sum), mHC post. Engram runs before L1 and L14 on the
   residual streams (`engram_hash` on the compressed ids, `engram_lookup` of the 24 table rows,
   `engram_wkv` linear to key+value, `engram_gate`).

The reference's BF16 boundaries (gate/up after the linear, the weighted activation `to(BF)`, the
per-slot down output, the final sum, mHC's `hc_post` output) belong to the Ops' contracts; the
Program composes the Ops, it does not re-round between them.

## 8. Numerical sensitivity of the composed arithmetic

A real-artifact comparison of `prefill_forward` against the Python oracle
(`tests/models/deepseek_v41/reference_dump.py`) measured the model's sensitivity to
representation-level differences:

- Layer 0, T = 2: the attention output (`att`) and its input (`xin`) are bit-exact between the
  C++ forward and the oracle; `hc_post` differs in 11 of 40960 elements by one BF16 ulp (the
  FP32 summation order / FMA contraction of the 4-term hyper-connection sum), `xf` in 0.11 %.
- The MoE then amplifies that: `act_quant` (MX8, e4m3, 12.5 % steps) is applied to every linear
  input, so a one-ulp difference flips an e4m3 code and the linear output moves by a step/√K.
  The relative rms of the hidden state grows 2.6e-3 → 2.5e-2 → 8.6e-2 after 1, 2, 3 layers and
  0.73 after 40; the logits' top-1 agrees through layer 3 and disagrees at layer 40.
- Probing the oracle itself with an explicit ~3 FP32 ulp (2e-7 relative) perturbation of the
  `hc_post` output gives 15.3 % hidden relative rms after 4 layers (10114/10240 elements
  differ): the amplification is a property of the model (quantised activations at every linear
  input), not of Infernix's arithmetic.

Consequences: a full 40-layer comparison against an independently ordered implementation cannot
use a per-element BF16 bound (any legitimate FP32 summation-order change diverges within a few
layers); the per-Op qualification stands as the rigorous evidence and the model-level route is
qualified per stage (attention bit-exact; each Op within its BF16 bound against its oracle).
A model-quality gate (KL against the reference route) cannot be derived from a 40-layer
bitwise/difference comparison — it needs a statistical criterion on generated text/logits.

## 9. DSpark drafter semantics

`tools/ds41_ref.py` has no drafter; the reference is ds4-dfm-rs (`ds4_ds41_draft.inc`,
`v41_draft_block`, `v41_draft_attention`, `v41_draft_push_main`, `v41_draft_fill`, and the
capture in `ds4_ds41_forward.inc` `v41_layer`).

- **Capture**: at the entry of layers 37, 38, 39 (after Engram, before the attention mixes) the
  mean over the 4 mHC streams of the residual `R` — FP32, `main_hidden[slot][E, rows]` with slot
  in the `dspark_target_layer_ids` order (37, 38, 39), the last 128 positions kept.
- **Conditioning**: `main_x = rms_norm(linear(main_hidden, main_proj), main_norm)` with
  `main_proj` [5120, 3*5120]; the confirmed positions enter the tower windows as
  `act_quant(rope(rms_norm(linear(main_x, tower.attn_kv), tower.kv_norm), positions), 32)`.
- **Block**: `block_size` = 5 positions at the absolute positions `pos0 .. pos0+4` (pos0 = the
  next position after the last main position); the input ids are `[last real token, noise id
  128799 x 4]`; `x = embedding(ids)`; the 4 mHC streams repeat `x`; the pre mix is the identity
  [1,0,0,0] per position.
- **Towers**: the 3 towers run sequentially, each the ordinary layer body with the tower's
  weights and **window-only** attention (no compressor/indexer, θ = 10000, no YaRN): the block's
  own KV (q_a/q_a_norm/q_b, kv, kv_norm, rope, act_quant(32)) is appended after the SWA = 128
  history rows and the attention lets all 5 block positions see each other (non-causal) and the
  history; sinks, 8-group output_a, output_b; then the FFN half with the MoE of 128 experts,
  top-3, route scale 1.5, SwiGLU clamp 10, plus the shared expert; `pre_mix <- ffn_pre`.
- **Exit**: `h = hc_pre(hc, pre_mix)`, `xn = rms_norm(h, out_norm)`, `logits = linear(xn,
  output_head)` (the main model's head, FP32 logits in the reference).
- **Markov head**: per position i, `bias = markov_head · markov_embd[tok_i]` ([V] from the
  markov rank 256 row), `logits[i] += bias`, `argmax` → `tok_{i+1}`; `tok_0` is the last real
  token, so the drafted tokens are `ids[1..4]`. The draft tokens are verified by the main model;
  the draft KV must not enter the history.
- **Confidence**: `conf_in[i] = [h_i (E), markov_embd[tok_i] (R)]`, `conf = confidence · conf_in`
  (confidence [1, 5376]); the scheduler applies the sigmoid.

## 10. The routed-experts VQ kernel (`moe_experts_vq`)

The Op's arithmetic is fixed by §7 (the VQ student's weights `bf16(e4m3(cb) * f16 gain)`, the
weighted activation `act_quant(bf16(we * act))`, the per-slot down BF16 boundary, the plain sum
over the slots). The implementation follows the reference C engine's "decode is the multiply"
layout (`ds4-dfm-rs cuda/ds41_vq_decode.cuh`), adapted to the GB10:

- **Warp per row**: a warp dots one weight row with the BF16 activation and the 32 lanes split
  the row's codewords (a codeword = 8 weights = one 8-element activation vector, read as one
  `uint4`). The row gain (f16) multiplies each decoded E4M3 value before its BF16 rounding.
- **Whole-block bitstream reads**: a 256-index block is 96 uint32 words (3 per lane), loaded
  once and rebuilt into the 12-bit indices by shuffles; the 13-bit layers (the 8192-entry
  codebook, layers 0..13) read the bit plane (one word per 32-index group, one shuffle +
  shift/and). The per-blob E4M3 codebook is staged in shared memory (64 KB max) and decoded
  with the hardware `cvt.rn.f16x2.e4m3x2`.
- **Fused gate/up, down, reduce**: one kernel computes gate, up and the clamped SwiGLU
  (`bf16(we * act)`) per row into the BF16 scratch `h[pair][2304]`; a small kernel applies
  `act_quant` over its 32-blocks in place; the down kernel writes `partial[pair][5120]`; the
  reduce kernel sums the top-k slots in FP32 and rounds once. Scratch lives in the Op's
  workspace (`pairs = T * topk`: 4.6 KB + 20 KB per pair).
- **Accumulation**: the BF16 boundaries (and the e4m3 activation quant boundaries) must match
  the FP64 oracle, so every product is Kahan-accumulated (as in the earlier kernel); a plain
  FP32 order flips a handful of boundaries at T=5 and fails the BF16-bound criterion (worst
  ratio 1.0-2.0 vs 0.0-0.4 with the compensated sum).
- **Compiler note**: nvcc miscompiled the unrolled round loop with a `break` (an out-of-bounds
  128-bit activation load at the tail block, illegal address without a debug print); the
  unrolled `if (k < nr)` form is correct, `#pragma unroll 1` also is.

Measured (GB10, op test, nsys; per Op call = per MoE layer):
`T=1 topk=2` 150 us, `T=2 topk=2` 253 us, `T=1 topk=6` 361 us (decode per layer, with the
Kahan), `T=5 topk=6` 1.3 ms; the earlier kernel was ~74 ms/layer at T=32 (one block per token).
Remaining levers: rows per block (the 64 KB codebook is re-staged per block: 128/256 rows per
block trade waves against codebook traffic on 48 SMs) and expert grouping for T >= 2 (the
reference's group variant shares one expert's decode across its pairs; at T=32 the pairs are
mostly distinct experts, at T >= 512 the reuse is ~8x).

## 11. The decode step and the per-sequence state

`decode_forward` (execution/decode.cpp) evaluates one token at an absolute position `pos` on the
state the prefill seeded at positions 0..pos-1 (or the previous step wrote). The state is a flat
device buffer (`sequence_state_bytes` / `sequence_state_view`), the Program's copyable prefix
image; the position alone determines the valid extents (`clen = (pos + 1) / ratio`):

- `ring[L]`: BF16 [512, 128] per layer — the last 128 per-position KV rows, slot = pos % 128;
  the decode writes the new row and indexes the window in ascending-position order (the ring
  slots), the same row order the prefill's `window_indices` produces.
- `comp[r]` per kv-source layer group (2, 8, 14 at ratio 2; 20 at ratio 1): BF16 [512, cap],
  cap = ceil(capacity / ratio) — the compressed rows appended at the group's source layer.
- `indexk[r]`: BF16 [128, cap] — the indexer keys of the group's source layer, appended at the
  same step the compressed row is; the later index-source layers (24..36) read the layer-20 group.
- `prevx[r]`: BF16 [5120] for the ratio-2 groups — the compressor's pending attention input.
  A ratio-2 group completes at odd positions: the compressor runs on [prev, x] as one 2-column
  call (every group is independent, so the group call equals the prefill's chunk call up to the
  GEMM schedule), the compressed row's RoPE position is `pos - 1`; the even position stores x.
  Ratio 1 runs the compressor on the single column. The e4m3/e8m0 quantisation and the RoPE are
  the same Ops as the prefill.
- `draft_h`: FP32 [blocks * H, 128] — the DSpark capture ring (slot = pos % 128).
- per step (not state): the indexer top-k `[min(512, clen)]` with offset 128 (the window rows
  precede the compressed rows in the decode's KV assembly) and the token's candidate mask,
  published at the candidate-source layer and read by the later Reindex layers.

The state is written by the prefill when `prefill_forward(..., SequenceState* state)` is called
(the compressed rows / index keys of each group, the window rings from the last min(T,128)
per-position rows, the draft ring from the last min(T,128) capture columns); the prefill is the
whole prompt at positions 0..T-1 (T even).

Test (`infernix_deepseek_v41_decode_real_test`): prefill T0 tokens into the state, decode the
last tokens, compare each decode position with the full prefill's column at that position. The
prefill's T-column GEMM schedules differ from the decode's single-column ones, so the composed
arithmetic diverges at the model level exactly like the forward-vs-oracle comparison (§8):
measured T=6/T0=4 hidden relative rms 5.4e-1, logits 4.8e-1, the last-position argmax equal
(200); two decode runs are bit-identical.

## 12. The frontend (PromptInput to token ids)

`models/deepseek_v41/frontend/frontend.cpp`: `Frontend::prepare(PromptInput)` converts the request's
messages (roles system/developer -> the DSML system turn, user text parts as the content or the
text content blocks, assistant reasoning_content and tool calls, tool results, the tool
declarations on the first message — the oracle's `messages[0]["tools"]` convention), applies the
request's thinking mode (`enable_thinking`, `reasoning_effort` none = chat mode; the effort names
map to the oracle's budgets through the reference's table: minimal/low/medium 50, high/xhigh 75,
max 100; `preserve_thinking` = drop_thinking false) and the fixed DSML encoding
(frontend/prompt.cpp, qualified byte-exact against the oracle), then tokenizes it (the tokenizer
from the artifact resources, 129,280 tokens). `tokenize_chat` returns the ids with the generated
flags (the assistant spans after the template's `<｜Assistant｜>` and its `<think>`/`</think>`
opener, through the end-of-sentence token). The stop policy is the tokenizer's EOS (DeepSeek stops
at EOS only); the sampling defaults are greedy (the reference server's defaults when a request
names no sampler). Image parts are refused until the vision tower is imported.

Still missing before the Engine can run the model: the output session (`OutputSession`: the
generated-token stream, the stop strings, the thinking spans, the DSML tool-call parsing), the
Program together with its `RuntimeTypes` (the contract the EngineCore drives: planning, the
lanes/state, KV reservation, prefill/decode units, commit/abort/finish), and the instance,
`construct_deepseek_v41` and the `engine.cpp` dispatch.

## 13. The output session

`frontend/output_session.cpp` implements the Engine's preview/commit protocol for one turn
(`preview_model`, `preview_control`, `preview_terminal`, `commit_preview`, `discard_preview`, the
stop and thinking-budget contracts):
- **Channels**: the reply starts in the reasoning channel when the prompt ends with the
  template's `<think>` opener; the `</think>` token (128822) closes it and the content begins.
  The template's opener tokens are not published; the control tokens (`<think>`, `</think>`) are
  never text.
- **Stops**: the tokenizer's EOS (1, the DeepSeek stop), the caller's stop strings per channel
  (the longest suffix that could complete a stop string or the DSML marker is held back until it
  resolves, so the stream never publishes a partial marker) and the round limits (`OutputLimit`,
  `ContextCapacity`); a terminal preview flushes the held text.
- **Thinking budget**: when the model's reasoning tokens reach `ThinkingControlOptions::budget`
  the session requests `ApplyTargetControl` with the pending control tokens (the configured
  message, then `</think>`); `preview_control` accepts exactly that span and closes the thinking;
  afterwards the reasoning ban forbids another `<think>` opener. `validate_generation_capacity`
  requires the output capacity to fit the budget + control + one token.
- **DSML tool calls**: a content `\n\n<｜DSML｜ calls>` block (the oracle's parse_tool_calls) is
  withheld from the content deltas and parsed at its close into `GeneratedToolCall`s: the
  `<｜DSML｜ invoke name="NAME">` calls, the `<｜DSML｜ parameter name="KEY" string="true|false">`
  parameters (string values JSON-quoted, others literal JSON, `"key": value` joined with ", "),
  the diagnostics (`marker_seen`, `structured_call_count`, the fallback reason on a malformed
  block).
Test `infernix_deepseek_v41_output_session_test`: the chat/thinking streams, the stop string, the
two DSML calls (`get_weather {"city": "Paris", "days": 3}`, `other_tool {"flag": true}`), the
thinking budget control, the terminal flush and the discarded preview — PASS.

## 14. The Program

`program/program.{h,cpp}`: the model's Program behind the common EngineCore, with the contract
types the EngineCore drives (`RuntimeTypes`: SequenceHandle, SourceCandidate, BindingReservation,
ResumeState, ExecutionUnit(+Kind), PendingBatch, RequestBasePlan, PrefillProgress(+Group),
CommitResult, DiscardResult, FinishResult, AbortResult, ReplayProgress, ContextProgress).
What it does today:

- `plan_device`: the lane states (`max_concurrency` images of `sequence_state_bytes(max_context)`)
  and the workspace (the prefill forward's arena for `prefill_chunk` columns plus the sampling
  workspace) and the io (per lane the token ids, the sampling positions, the sampled token, the
  device sampling config, the token-count array `[vocab]`, the hidden row and the logits row).
- `plan_request`: the RequestPlanSummary (prompt tokens, effective output = min(requested,
  max_context - prompt + 1), the limit reason), keeping the resolved execution options.
- `hybrid_sources` / `start_binding` / `poll_context`: one root source (the Program has no prefix
  cache: no saved state, no pause); the binding zeroes the lane's state and token counts and
  installs the prompt and options; polling completes it with the sequence handle.
- `advance_prefill`: the longest even prefix of at most `prefill_chunk` columns is prefilled in
  one `prefill_forward` call seeded into the lane's state; the remaining prompt tokens (the odd
  tail and anything past the chunk) are decode steps of `decode_forward`; on completion the
  first output token is sampled (greedy or stochastic per the request's resolved sampling, the
  RNG keyed by the produced token's position), the logits of a prefilled tail coming from the
  output head on the last hidden column.
- `decode`: per lane one `decode_forward` of the last accepted token at its position and one
  `sample`; the rows share one pending batch.
- `commit`: the accepted rows advance (the token counts, the last accepted token), terminal rows
  become Finishable, cancelled/failed rows release the lane; `abort_pending`, `finish`, `abort`
  and the bind transaction are the other lifecycle edges. `append_forced_tokens` runs the forced
  tokens through the decode forward without sampling.

Missing for the Engine route: the instance (Model + Parameters + Frontend + Program, the
`construct_deepseek_v41`) and the `engine.cpp` dispatch (`artifact_is_deepseek_v41`); then the
serve/CLI wiring. Also absent: the stateful chunked prefill (the prompt past `prefill_chunk` is
decode-speed), the prefix cache, pause/replay, CausalScoring, DSpark drafting, MTP, vision.

Test `infernix_deepseek_v41_program_real_test`: the real artifact, prompt "Hello" (5 tokens, chat
mode) → plan/bind/reserve/prefill/decode/commit driven as the EngineCore drives them with the
output session decoding the sampled tokens → 10 rounds, "Hello! How can I help you today?"
(EOS at round 9) — PASS.

## 15. The Engine instance and dispatch

`runtime/engine/deepseek_v41_instance.{h,cpp}`: `DeepSeekV41Instance` (Model, const Parameters,
Frontend, KvCapacityResolution, capacity = max_context, Program) and `construct_deepseek_v41`
(plan_load → materialize → the instance → the Program; the EnginePlan path fills weights/sizes
and refuses when they exceed the free device memory), `artifact_is_deepseek_v41` and
`normalize_deepseek_v41_options` (refuses causal scoring, speculative drafting, lossless/reference
(`reference` needs the lossless route) and vision until those exist; prefill_chunk default 256).
`engine.cpp`: `normalize_options` recognizes the artifact (`Artitecture::DeepseekV41`), the
`Core` variant gains `EngineCore<DeepSeekV41Instance>`, the `PreparedPrompt` variant gains the
DeepSeek prompt, the Impl builds the instance and core, and the frontend/capacity accessors and
`Engine::plan` handle the family. No other family's switch needed a case (all others go through
`with_frontend`/the visited Core).

The CLI (`infernix <artifact> --prompt "Hello" --max-new 16 --no-thinking --greedy`) runs the
model end to end: engine ready | DeepseekV41ForCausalLM | total 25.5 s | GPU weights 106.6 GiB,
then "Hello! How can I help you today?" (10 tokens, EOS). `infernix-serve` builds; a request
driver for the serve protocols is not yet exercised. Test `infernix_deepseek_v41_engine_real_test`:
the public Engine (options, prepare, submit, wait) → 10 tokens, finish StopToken, the same
content.

Open: the Engine test of `--messages` + tools/DSML streaming, the serve protocol tests, the
stateful chunked prefill (prompts past prefill_chunk decode slowly), the prefix cache,
CausalScoring, DSpark/MTP drafting, vision, the Engram tables, performance tuning.

## 16. The Nsight profile of the end-to-end route and its optimizations

`nsys profile --trace=cuda ./build/apps/infernix <artifact> --prompt "Hello" --max-new 32
--no-thinking --greedy` (10 decode tokens + the 4-token prefill, the 25 s start excluded): the
initial profile (GPU kernel total ~1.0 s):

| kernel | total | share | per call |
|---|---|---|---|
| `moe_router_kernel` | 363.6 ms | 36.2 % | 826 us (440) |
| `tiled_mma_kernel<GGML_Q4_K>` (dense linears) | 216.7 ms | 21.6 % | 32.8 us (6610) |
| `moe_experts_vq_gateup_kernel` | 124.1 ms | 12.4 % | 282 us (440) |
| `compressor_kernel<2>` | 80.7 ms | 8.0 % | 4.49 ms (18) |
| `moe_experts_vq_down_kernel` | 61.1 ms | 6.1 % | 139 us (440) |
| `mhc_mixes_kernel` | 59.4 ms | 5.9 % | 67.5 us (880) |
| `sparse_attention_kernel` | 30.4 ms | 3.0 % | 69 us (440) |
| `compressor_kernel<1>` | 12.6 ms | 1.3 % | 1.14 ms (11) |

Two measured optimizations (both keep their Op contracts; their tests pass — the router's exact
top-k selection and the compressor's BF16 bound):

- **`moe_router`**: one block per token with 384 threads, each thread a sequential scalar dot
  over one expert row (one SM per token, strided bf16 loads) → `moe_router_scores_kernel` (one
  warp per expert row, grid 12 x T, 1024 threads, coalesced bf16x2 loads along K, the warp tree)
  and `moe_router_topk_kernel` (the unchanged selection reading the scores scratch). The Op takes
  the workspace for the `[N, T]` FP32 scores. 363.6 → 11.5 ms (826 → 26 us/layer, 31x).
- **`compressor`**: one block per output column, 512 threads each a sequential scalar dot over
  K with strided loads → `compressor_dot_kernel` (one warp per feature row, grid 16 x groups,
  coalesced bf16x2) and `compressor_final_kernel` (the same per-feature softmax, the block's
  mean-square reduction and the norm). The Op takes the workspace for the
  `[columns, 512, 2*ratio]` FP32 projections. 93.4 → 1.3 ms (4.49 ms → 56 us per ratio-2 pair,
  72x).

After: total GPU ~560 ms for the 10 tokens + the prefill (about 55 ms per decode token, ~18 t/s
on GB10). The breakdown: `tiled_mma` 218.7 ms (39 %, the Q4_K dense linears streaming their
weights, at the bandwidth bound), the VQ experts 184 ms (33 %, ~2.5x the bandwidth bound: the
rows-per-block and expert-grouping tuning remain), `mhc_mixes` ~59, `sparse_attention` ~30,
`rope` 14, `act_quant` 10.5, the router 11, the compressor 1.3. The next levers are the VQ
experts' schedule, the attention kernels and the mHC mixes; the prefill's own profile follows
when a stateful chunked prefill exists.

## 17. DSpark drafting and the long prompts

The DSpark drafter is wired into the Program (`ProgramOptions::dspark`, `--spec mtp|auto` with a
`--draft-tokens` of 1..4): the prefill now passes the DSpark capture (the target layers'
residual means) so the decode state's hidden ring is seeded; each speculative decode round runs
`draft_round` over the confirmed ring positions (reordered into position order when the ring
wraps), then verifies the block with the target's own samples: the target token that matches the
next draft is accepted (a point-mass proposal: exact for greedy and for the stochastic sampler),
the first mismatch is the correction, and after all drafts the block's last draft yields the
bonus. The PendingBatch rows carry the accepted tokens plus the correction/bonus (multi-token
rows), and `commit` accepts the row's prefix (counts, last token, the lane's position from the
round's start), filling the speculative counters; `finish`/`abort` fill the cumulative timings
(`prefill_seconds`, `decode_seconds`) and the speculative stats, and the commit rows carry the
cumulative timings too (the Engine replaces the request's timings with the last committed row's
and the finish's). Tests: with and without `--spec` the generated token ids are identical
(greedy): "Hello" 10 tokens, and a ~300-token prompt 8 tokens; the acceptance: 85.7 % / 2.50
tok/round on "Hello", 100 % / 2.67 on the long prompt. The verify runs one decode step per
position, so the round costs the same weight streaming as plain decode plus the draft: the
speedup needs the stateful multi-token verify (the same forward as the chunked stateful prefill),
still missing.

Long prompts (the stateful decode path past the prefill chunk): 204, 464 and 704 tokens ran
(the first even prefill of up to 256 columns, then per-token decode steps), exercising the
window ring's wrap past 128, the compressed rows across it, and at 704 tokens the ratio-1
indexer's score/top-k path past 512 compressed positions (`indexer_select_step`'s scores against
the state's accumulated index keys). All returned sensible completions with no errors; the
generation summary now reports the speeds (e.g. "Hello": prefill 58.3 tok/s, decode 15.9 tok/s
with DSpark) — the prompt past `prefill_chunk` still runs at decode speed (the stateful chunked
prefill is the remaining enabler for fast long prompts).

## 18. The last kernel optimizations (VQ rows per block, mHC split)

After §16 the profile was: the Q4_K dense linears ~39 % (at ~74 % of the bandwidth bound),
the VQ MoE ~33 % (instruction-bound: ~116–123 GB/s), `mhc_mixes` ~11 % (one block per column: a
decode round's one column leaves 47 of 48 SMs idle reading the 2 MB FP32 `fn` from one SM).

- `moe_experts_vq`: the rows per block are now template parameters. The launcher picks 64 rows
  (gate/up) / 128 rows (down) while the pair count is <= 16 — a decode round's 6 pairs give 108 /
  120 blocks: 2.25 / 2.5 waves fill the 48 SMs' waves better — and keeps the 128 / 256 rows with
  more pairs (a prefill: fewer codebook stagings). The Op test at T=1 topk=6: gate/up 228 -> 204
  us (-10 %), down 108 -> 101 us (-6 %); the T=5 pairs=30 cases regressed +3–6 % with the small
  blocks alone, which is why the wide blocks are kept there. End to end: the VQ kernels 184 ->
  178 ms (-3 %); the op test's numerical criteria unchanged (Kahan, worst 0.59).
- `mhc_mixes`: the dot products are split into a fixed 16 slices per column (one block each,
  grid (columns, 16)), a second kernel reduces the partials and runs the existing finalise. The
  fixed slice count keeps the summation order — and so the bits — independent of the column
  count (the Op's bit-for-bit column invariance test passes). The Op takes a workspace for the
  `[16, T, 25]` FP32 partials. End to end: `mhc_mixes` 60.5 -> 26.4 ms (2.3x; 2 calls per layer
  per token, 2 MB `fn` read per call); the column invariance and the BF16/FP32 oracle checks pass.

Total GPU for the 10-token "Hello" generation: ~1.0 s (before §16) -> ~513 ms (after): the Q4_K
dense linears 217 ms (42 %), the VQ experts 171 ms (33 %), the mhc mixes 26 ms (5 %), the sparse
attention 30 ms, the f16acc activation encode 16 ms, rope 14 ms, act_quant 11 ms, the router 11 ms,
the compressor 1.3 ms. The decode speed reported by the CLI with DSpark: 17.1 tok/s (15.9 before
the two changes). Remaining levers: a dedicated GEMV for the GGML_Q4_K dense linears at T=1 (the
tiled GEMM wastes its M tile and is ~74 % of the bandwidth bound), the VQ kernel's per-weight
instruction count (the Kahan accumulation and the bf16 rounding are ~60 % of the lane-instruction
ceiling), fusing the f16acc encode, the sparse attention and the rope small-kernel latency, and
the stateful chunked prefill / multi-token verify (the long-prompt and DSpark speedups).

## 19. The decode floor and the VQ codeword Kahan

Measured (ckt env): the GB10's read bandwidth 244.7 GB/s. The weights the decode reads per
token, from the GGUF shapes and the conversion formats: the dense parameters 4.40 GB (GGML Q4_K
4.04, BF16 0.20, FP32 0.16; the embedding reads one row only), the MoE 6/384 experts 1.64 GB;
the Engram wkv (0.63 GB) is not read while the tables are absent and the MTP towers (1.28 GB)
only when drafting. 6.04 GB/token -> a 24.7 ms/token floor at the measured bandwidth (40.5
tok/s). Before the change the kernels took ~51 ms/token (~20 tok/s, 48 % of the read bandwidth);
the wall matches the kernel sum (the asynchronous queue hides the launches).
- The dense Q4_K linears 217 ms per 10 tokens (the tiled GEMM at ~76 % of its 16.5 ms/token
  floor).
- The VQ experts 171 -> 150.5 ms (15.0 ms/token, 96 GB/s; instruction-bound: the per-product
  Kahan was ~40 % of the lane instructions).
- The small ops (sparse attention 30.5, f16acc encode 16.4, rope 14, act_quant 10.6, router 11,
  rmsnorm/mhc_post/join ~6 ms per 10 tokens) are latency-bound: a few ms/token.

The VQ dot now sums each codeword's eight products in FP32 (two FMA chains) and does one
compensated add per codeword instead of eight: the Kahan pass drops from 32 to 4 ops per
codeword. Measured (op test, nsys): T=1 topk=6 gate/up 204 -> 163 us (-20 %), down 101 -> 85 us
(-16 %); T=5 topk=6 845 -> 669 us and 423 -> 347 us (-21 %, -18 %). End to end the VQ 171 -> 150.5
ms, the total for the 10-token generation 513 -> 499 ms; the CLI's plain decode 20.7 tok/s
(prefill 63.8 tok/s). The Op's criterion still passes: the worst ratio 0.80 of the BF16 bound on
the T=5 K=8192 plane case (0.59 before) — the codeword-level rounding costs a little accuracy
but stays under the bound (the other cases 0.00).

The remaining margin is ~2x (24.7 vs ~50 ms/token): the VQ's remaining instruction count (the
weight preparation: the e4m3->f16->f32, the gain multiply and the bf16 round; the bitstream
unpack), the dense Q4_K at T=1 (a dedicated GEMV or a dequant-into-shared + mma route; the mma's
accumulation order would have to meet the Op's criterion), the latency-bound small kernels
(fusion or a better parallelisation), and the mhc_mixes (~2 ms/token over its 0.64 ms floor).

## 20. The sparse attention rewrite and the decode target

The exact per-token weight traffic (GGUF shapes + conversion methods): the dense parameters
4.40 GB (GGML Q4_K 4.04, BF16 0.20, FP32 0.16; the embedding reads one row), the MoE 6/384
experts 1.64 GB → 6.04 GB/token. At the measured 244.7 GB/s read bandwidth that is a
24.7 ms/token floor = 40.5 tok/s: 40 t/s is 99 % of the measured bandwidth, i.e. the hardware
ceiling, not a reachable target with a mixed workload. The decode now runs at 22.1 tok/s
(463.9 ms of GPU kernels for the 10-token "Hello" generation, 46.4 ms/token, 53 % of the read
bandwidth); the remaining gap per token: the VQ experts +8.3 ms (instruction-bound: the weight
preparation, e4m3→f16→f32, the gain multiply, the bf16 round, and the bitstream unpack), the
dense GGML Q4_K linears +5.2 ms (the a8 encode + the tiled GEMM at ~76 % of its bandwidth
floor), the small ops ~4 ms (rope, act_quant, the f16acc encode, the router, the norms), the
mhc_mixes +2 ms.

The sparse attention kernel now uses the 16 warps of the block as a stripe of the k selected
rows (each warp a row's dot with the head's 512-dim query over its 32 lanes, a shuffle tree per
row — no block barrier per row), computes the softmax max/sum over the block (the k threads,
then a warp/block reduction) and the weighted gather per warp into 16 dim pairs, merging the 16
warps' 512-dim partials in shared memory. The per-call time 69 → 6.7 us (10x; 440 calls per 10
tokens: 30.5 → 2.9 ms), the total 499 → 463.9 ms, the CLI decode 20.7 → 22.1 tok/s. The Op's
criterion holds (the column invariance and the BF16/FP32 oracle bound). Fixed during the
rewrite: the query pointer double `+d` offset, an odd-k float2 misalignment in the shared q
buffer (the sticky CUDA error surfaced in the next linear), and a barrier between the max read
and the sum reduction's rewrite of the shared slot. A two-chain Kahan variant of the VQ dot
failed the Op's criterion (worst 1.02–1.45) and was reverted (the single chain: 0.00 on the
non-plane cases, 0.80 on the T=5 K=8192 plane case).
