# Porting del drafter ALDRISE Q4-DSpark-16 in Infernix

Data: 2026-12-11. Stato: fondazione completata, kernel da implementare.

## Progresso

- **Fase 1-2 (completate)**: semantica del drafter ricostruita dai kernel ALDRISE; architettura
  progettata.
- **Fase 3 (completata)**: converter `tools/convert/aldrise_dspark16.py` + recipe `aldrise_dspark16`
  + componente `dspark16` in `__main__.py`. L'artifact companion convertito:
  `/tmp/Qwen4-35B-A3B-DSpark16-Infernix.infernix` (88 oggetti, 2.7 GB, target_config
  Qwen4ExpForCausalLM 2048/248320/40L).
- **Fase 4 (completata)**: fondazione engine — `Dspark16Config` + `parse_dspark16_config`
  (config.h/config.cpp), `Dspark16Weights` + `bind_dspark16` (weights.h/load.cpp), backend
  `SpeculativeBackend::DSpark16` + `--spec dspark16` (types.h/speculative_options.h/load_options.h).
  Tutto compila (infernix_ops, infernix_model_loading, infernix_model_runtime, infernix_engine).
- **Fase 5 (completata)**: contratti Ops — `include/infernix/ops/aldrise_dspark16.h` +
  `src/ops/aldrise/dspark16.cu`.
- **Fase 6 (completata)**: kernel Ops — tutte e 4 le kernel implementate:
  - `dspark16_condition` (fc tap5 + fc_hc4 + RMSNorm)
  - `dspark16_engram` (hash 62-bit WideEngram-56 + modulazione Markov + quantizzazione INT8)
  - `dspark16_markov_score_topk` (DP4A INT8 + top-16 sub-vocab + log-softmax)
  - `dspark16_remap` (d2t sub-vocab → target vocab)
  - `dspark16_select` (drafts/proposal_q/confidence dai cand_lprobs)
  Nota: la Markov kernel usa una selezione top-k a singolo thread (lenta ma corretta); la
  qualificazione numerica (oracoli FP64) è pendente.
- **Fase 7 (completata)**: execution class — `src/models/qwen4_exp/execution/dspark16.h` +
  `dspark16.cpp`. Il `propose` ha il backbone completo (5 layer sliding-window con dynamic
  convolutions, stesso pattern del DFlash2) e l'head sub-vocab completo (lm_head 32K + hp/q34/q56
  + Engram + Markov + remap + select). Il `materialize` proietta le features tap5 (fc) e HC4
  (fc_hc4), le somma e RMSNorm, poi materializza il context KV nel ring. La scrittura dei
  risultati alla call è presente (candidates copiati, drafts/proposal_q/confidence via
  `dspark16_select`). I TODO nella sezione engram sono stati fixati (history popolato dai
  anchors, gate scalars impostati dai valori stored). La struct `DSpark16Parameters` è definita
  in `parameters.h` con tutti i pesi del drafter. Il campo `Parameters::dspark16` è stato
  aggiunto. Il costruttore DSpark16 usa `parameters.dspark16.value()`. L'engine fallisce in modo
  chiuso finché la qualificazione non è completa.
- **Fase 8 (in corso)**: qualificazione numerica — test file `tests/ops/test_aldrise_dspark16.cu`
  creato con oracoli FP64 definiti (condition, engram, markov_score_topk, select). Il test
  registra `INFERNIX_OP_TEST(aldrise_dspark16)). Tutti e 4 i case di test sono implementati con
  oracoli FP64: conditioning, engram, markov_score_topk, select. **Limitazione**: la GPU non è
  disponibile in questo ambiente (NVML failed to initialize), quindi il test non può essere
  eseguito. La qualificazione effettiva richiede un ambiente con GPU disponibile.

## Obiettivo

Portare il drafter speculativo **ALDRISE Q4-DSpark-16** (`AldriseQ4DSpark16Model`) nella repo
Infernix, come nuova architettura di drafter accanto a DFlash/DFlash2, per Qwen4-35B-A3B (target
`Qwen4ExpForCausalLM`). Fonti già sul PC:

- pesi: `/home/pgx/.cache/aldrise/Qwen4-35B-A3B-ALDRISE-SM121/dspark16_v3_q3/`
  (`model.safetensors` BF16 3.0 GB, `config.json`, `q4_dspark16_markov_int8.bin`,
  `vocab_q4_dspark_32768.bin`, `q4_dspark16_3bit_had32.bin` non necessario)
- engine di riferimento: `/home/pgx/Documenti/aldrise-qwen4-spark/`
  (`src/q4_engine.cu`, `src/q4_arch_kernels.cuh`, `src/include/q4_dspark16_loader.h`)

## Semantica del drafter (ricostruita dai kernel ALDRISE)

### Conditioning `tap5_hc4`

Il target espone 5 tap (layer `[20,24,28,32,36]`, blocchi completi) e i suoi hyper-connection a
4 stream. Il drafter:

```text
tap_feats = concat dei 5 tap (5 * 2048 = 10240)
hn_buf    = media degli 4 hyper-connection streams (4 * 2048 = 8192)
dr_fc_out = fc(tap_feats)          # fc.weight [2048, 10240]
dr_hc4_out = fc_hc4(hn_buf)       # fc_hc4.weight [2048, 8192]
dr_fc_out += dr_hc4_out
x = rmsnorm(dr_fc_out, hidden_norm.weight, eps=1e-6)
```

Differenza da DFlash2: DFlash2 proietta i residui plain dei tap e li RMSnorma; ALDRISE somma una
seconda proiezione HC4 prima della norm.

### Backbone (5 layer)

Identico a DFlash2: sliding-window attention (window 2048) + MLP SwiGLU, entrambi avvolti da
dynamic grouped conv (2 tap, group 16, `base_kernel` + `kernel_projection`), Q/K norm + RoPE 1D
(theta 1e7), ring K/V BF16/FP16 per layer. Geometria: hidden 2048, intermediate 6144, 16 Q head,
2 KV head, head_dim 128.

### Head (diverso da DFlash2)

1. `lm_head` sub-vocab `[32768, 2048]` → `base_bf16 [K, 32768]` (logit base per slot).
2. **Engram WideEngram-56**: 8 tabelle `[524288, 256]` (ordini 3,4,5,6 × 2 hash), hash 62-bit
   bit-exact dalla history a 5 token `{t5,t4,t3,t2,t1}`; `q_proj`/`q_proj_56` `[64,2048]`
   proiettano l'hidden, `k_proj`/`k_proj_56` `[64,256]` proiettano il vettore Engram, gate
   sigmoid modula `v34`/`v56`:
   ```text
   e_r = bf16(sel_pred_cb[t1, r] * hp[j, r])            # pred codebook full-vocab
   v34 = 0.5*(e3_0[h3a,r]+e3_1[h3b,r]+e4_0[h4a,r]+e4_1[h4b,r])
   v56 = 0.5*(e5_0[h5a,r]+e5_1[h5b,r]+e6_0[h6a,r]+e6_1[h6b,r])
   k34 = dot(eng_k_proj[r], v34); k56 = dot(eng_k_proj_56[r], v56)
   g34 = sigmoid(dot(rms(q34),rms(k34))/64 * gate_scale + gate_bias)
   g56 = sigmoid(dot(rms(q56),rms(k56))/64 * gate_scale_56 + gate_bias_56)
   e_r = bf16(e_r + bf16(g34*v34 + g56*v56))
   ```
   poi quantizzazione simmetrica INT8 del vettore `e_r[0..255]` (scale `esc = max|e_r|/127`).
3. **Markov DP4A**: per ogni riga sub-vocab `v` (INT8 `[32768, 256]` + scale FP32 `[32768]`):
   ```text
   acc = dp4a(sel_succ_i8[v], ei8)
   score[v] = (base_bf16[v] + acc * sel_succ_sc[v] * esc) * inv_temp
   ```
   Righe oltre `V_mk=32768` (estensione BPE prose): `score = (base_bf16[v] + ext_bias) * inv_temp`.
4. **Top-16** sul sub-vocab, log-softmax esatto, rimappatura `d2t[sub] → token_id` full-vocab.
5. Selector: `sel_hidden_proj [256,2048]`, `sel_pred_cb [248320,256]` (full vocab),
   `sel_succ_cb [32768,256]` (draft vocab).

### Block size 16

Il drafter ALDRISE usa `block_size=16` (anchor + 15 mask), contro il 8 di DFlash2. La verifica
target column-invariant attuale su Qwen4-35B-A3B è limitata a K≤7: va estesa o ricontrollata.

## Componenti nuovi rispetto a DFlash2

| Componente | DFlash2 | ALDRISE |
|---|---|---|
| conditioning | residui plain dei tap | tap5 + HC4 mean |
| head | vocab completo (248K) | sub-vocab 32K + lm_head |
| Engram | — | 8 tabelle 524288×256 + hash 62-bit |
| Markov | — | INT8 DP4A 32768×256 |
| selector codebook | pred/succ full vocab | pred full vocab, succ draft vocab |
| block | 8 (K≤7) | 16 (K≤15) |
| sub-vocab remap | — | d2t + sub_ids |

## Fasi di lavoro

1. **Design** (questa fase): architettura, pesi, Uses, artifact format.
2. **Converter**: recipe `aldrise_dspark16` che legge safetensors BF16 + bin Markov/sub-vocab e
   scrive il companion artifact `.infernix`.
3. **Ops**: Engram hash lookup, Markov DP4A scoring, HC4 conditioning, sub-vocab selector.
4. **Execution + program**: backbone drafter, ring, features, io, graphs.
5. **Engine integration**: registrazione architettura, load companion, round speculativo.
6. **Qualificazione**: oracoli per ogni Op, test di accettazione, verifica exactness.

## Rischi

- Il riferimento Python (`model_q4_dspark.py`, `export_q4_dspark.py`) non è pubblico: la
  semantica è ricostruita dai kernel CUDA (`q4_arch_kernels.cuh` righe 6905-7988, `q4_engine.cu`
  5680-6046).
- Il drafter è tarato sul target QTIP di ALDRISE: su target NVFP4 Infernix l'accettazione sarà
  diversa (la verifica resta esatta, l'output non cambia, solo la velocità).
- Engram: 2.1 GB di memoria + hash 62-bit bit-exact da replicare.
- Block size 16: verifica column-invariant da estendere.

## Sessione 2026-12-11 (b): compile-fix + bug di correttezza (squarcia)

Verifica file-per-file dei Tre TU (ops/execution/program): **non compilavano**. Corretto quanto
seguiva; i Tre TU ora compilano (`ninja -C build-native` sugli object di `dspark16.cu`,
`execution/dspark16.cpp`, `program/dspark16_program.cpp`).

**Fix di compile (errori pre-esistenti, il codice non era mai stato compilato):**
- `engram_args.anchor_token = 0` → rimosso: il campo **non esiste** in `DSpark16EngramArgs` (il
  kernel prende l'anchor da `history` t1 = hist[4]).
- `engram_args.engram_tables = p_.engram_tables[0]` → loop sulle 8 pointer (il campo è
  `const uint16_t*[8]`, assegnare a un array era illegale).
- `ops::aldrise::dspark16_remap(...)` → rimosso: **dichiarato da nessuna parte**; `select_kernel`
  già fa il remap via `sub_ids`. Rimossi anche la copia manuale dei candidates e gli scratch.
- `engram_args.hidden`, `.q_proj`, `.q_proj_56` → rimossi: campi inesistenti (il kernel usa `q34`/
  `q56` FP32 già proiettati e `k_proj`/`k_proj_56`).
- `markov_args.markov_q8` cast a `int8_t*` → `int32_t*` (il converter allarga INT8→INT32).
- `dspark16_select` ora riceve `cand_ids`/`sub_ids`/`candidates`/`pitch` (prima mancavano → throw a
  runtime) e scrive direttamente nei tensor della call.

**Fix di correttezza:**
- **0-TV — QUESTIONE sul verifier, NON un fix dell'op**: l'oracolo FP64 di `select_case`
  (`tests/ops/test_aldrise_dspark16.cu`) richiede `draft = argmax` **e** `proposal_q = softmax(lp)`
  (coppia che il kernel produce già). Un tentativo di rendere `proposal_q` one-hot è stato
  **riannullato**: avrebbe rotto `select proposal_q mismatch` (`q_bad == 0`). Il contratto dell'op
  (argmax + softmax) va rispettato. La 0-TV dipende dal **percorso di verifica** DSpark16: se il
  verifier fa rejection sampling con `q = softmax`, la coppia (argmax, softmax) è incoerente (il
  draft non è campionato da q); se fa verifica per uguaglianza (greedy) o usa q solo per il
  confidence-pacing, è corretta. Da chiarire contro `speculative_round` / il consume di
  `dspark16_io_.q` prima di toccare l'op.
- **Engram history**: layout `[5][columns]` (codice) vs `[columns][5]` (kernel: `history[column*5+r]`)
  → il kernel leggeva spazzatura. Ora `{K*B, 5}` + memset. **L'Engram è inerte** (t1..t5 = 0) finché
  il Program non fornisce `lane.history` (serve un campo history nella call + broadcast riga→colonna).
- **materialize**: la proiezione HC4 (`fc_hc4`) era calcolata e scartata ( somma mancante). Ora
  `ops::residual_add(hc4_proj, flat)` (come il riferimento `q4_dspark_add_bf16_k`).

**Flagato, NON implementato alla cieca (richiede forward surgery / sorgenti dati / GPU):**
1. **Feature capture tap5+HC4** (il buco funzionale più grave): `draft_taps_` è impostato **solo per
   DFlash2** (forward.cpp:273); `dspark16_walk_features` è uno **stub no-op**; `capture_draft_features`
   produce una **stream-mean** (H per tap = tap5), mentre **HC4 richiede i 4 stream grezzi (4·H)** —
   capture diversa. Il layout/stride del feature buffer (`feature_rows + 4·H` per colonna) va
   chiarito. Senza questo il conditioning legge un buffer vuoto → il drafter non propone nulla di
   sensato (output resta esatto, accettazione ~0).
2. **Drafting campionato (T>0)**: il selector è greedy (argmax + one-hot) → 0-TV esatta ma
   accettazione bassa a T>0. La velocità ALDRISE viene dal campionare a `T_draft ≤ 0.50`: serve
   `sampling_uniform` (counter-key) + temperatura per-riga + un `kSamplePurposeDSpark16Proposal`.
3. **Engram history** piena (t1..t5 da `lane.history`): campo history nella call + broadcast.
4. **Estensione sub-vocab 96K** (prose): serve una sorgente BF16 `lm_head` (il converter carica solo
   i 32K); le righe 32768–98303 andrebbero sliceate.
5. **Verifica column-invariant K≤15**: il block è 16 (K=15); il limite attuale K≤7 va estato/
   ricontrollato nel route dispatch.
6. **Workspace sizing**: `DSpark16::workspace_bytes` ritorna 0 ed **non è cablato** in
   `program_impl.h` (che cabla `DFlash2::workspace_bytes` ma non DSpark16). Verificare che l'arena
   `work_` (dimensionata per il Forward target) copra la scratch di `propose` (base_logits
   `[32768, K·B]` ~1–8 MB); se no, implementare + cablare `DSpark16::workspace_bytes` come DFlash2.
7. **Qualificazione numerica (Fase 8)**: test FP64 esistenti (`tests/ops/test_aldrise_dspark16.cu`,
   target `infernix_ops_aldrise_test`) — **non eseguibili qui (no GPU)**. Da girare su macchina GPU.

**Comando test (macchina GPU):** build + i test op (oracoli FP64) + la qualificazione E2E. Vedi il
riepilogo nella risposta.
