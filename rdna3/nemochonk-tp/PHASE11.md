# Phase 11 — native MTP / EAGLE-3 with BF16 KV

Status: **native MTP math is implemented and independently verified, but the available heads
do not justify enabling MTP on this Uncensored target. Recommendation: keep MTP off**
(`--mtp 0`) for both profile A and profile C with BF16 KV. The Phase 10 baseline stays the
production setting; the engine repairs and diagnostics below remain opt-in.

## 1. Provenance inventory

Read-only inventory and SHA-256 verification are in `results-opt/phase11/checkpoint_inventory.json`
and `checkpoint_hashes_gguf.json`; tool `tools/phase11/inventory_checkpoints.py`.

| Artifact | Size | SHA-256 / provenance |
|---|---|---|
| `NemoChonk-...-MXFP4_MOE-00001-of-00002.gguf` | 53 GB total ×2 | shard1 `c296cdb86fd5d716f8d8b3948c21e526bc4c326cd5f23e5318da2e5e67955be3`, shard2 `cd05d8342b09d34f0eb03f5513ca5424a123a56a9d0f4c090cb3b828f8406942`; 40 physical blocks, 512 routed experts top-10, `expert_weights_scale=3.16`, no built-in MTP tensors |
| `NemoChonk-MTP-EAGLE3-v10.gguf` | 1.79 GiB | `fc15a78c24b652acb60aed52e87fa593ccf26bcf8e52c60c83b722059aff4c38`; 28 tensors: BF16/F32 dense + MXFP4_BLK routed experts; dense tensors match `Mistral-5-Nano-EAGLE3-3Tap/eagle3_v10_crown.safetensors` (later v10 stock head, has router biases and full `mtp_fc_3tap.weight`, norm 26.14); routed experts/indexers from `mtp_fixed` |
| `NemoChonk-MTP-EAGLE3-rawbf16.gguf` | 1.79 GiB | `0fef85b2fb3306120a795326856f21c10de0b716c73f6a50e6e910b07b75b415`; dense tensors match `eagle3_v9_stock_20k.safetensors`, fuse is 0.5× v9 fuse (norm 11.37); alternate v9 stock export, not v10 |
| `NemoChonk-MTP-sf/mtp_fixed.safetensors` | ~1.88 GB | `b2ac5c6f…`; original Uncensored MTP extraction, 2081 tensors, 512 experts each packed U8 MXFP4 + U8 scales |
| donor `eagle3_v9_stock_20k.safetensors` | 219,652,592 B | `832b1e55…`; trained stock v9 dense 3-tap head, no experts |
| donor `eagle3_v10_crown.safetensors` | 219,654,880 B | `760af9a9…`; trained stock v10 dense 3-tap head, no experts |

The three MTP containers share routed experts/indexers from `mtp_fixed` but their dense heads
differ. The v10/v9 EAGLE-3 dense heads were trained against the stock base hidden distribution;
this deployment's base is the Uncensored fine-tune. Initial Phase 3 notes that reported ~18–21%
acceptance were measured on the correct row-major target; later "80–85%" observations were an
artifact of the profile-C short-prefill bug below (the corrupted target repeated itself).

## 2. Engine fixes

1. **Profile C / spill short prefill corruption.** `nc_mxfp4_experts_gpu_grouped` chose the
   column-aware W2 WMMA kernels only when `wmma_mtiles > 0`, i.e. T≥192. Short prefill chunks
   (T<192) fell through to row-major accumulators reading column-cell weights, corrupting target
   logits. Fix in `nc_kernels.cu` gates the WMMA branch on `wmma_mtiles > 0 || w2_col` and routes
   deterministic validation through `launch_mxfp4_wmma_grouped<1>`. Verified: profile C
   spill40/stage10/ring1 MTP off now produces the same coherent greedy answer as resident C
   ("Ready to continue…") on raw64.
2. **Plain-MTP cache maintenance after verify.** After a partially or fully accepted verify, all
   accepted MTP cache entries are refreshed from committed target hidden/token before the next
   round, for plain MTP and EAGLE-3. Previously plain MTP refreshed only the last entry on full
   acceptance and none on partial acceptance, leaving stale hidden/token rows for depth>1.
3. **Phase-resident verify rows.** `tp_phase_resize_scratch` now reserves
   `verify_cap = max(1,min(6,min(max_chunk,max_ctx)))` target rows when MTP is loaded; verify
   T=2..6 stays in the decode phase (`phase_verify = verify_lm_mode >= 2`) without a reverse
   transition; ordinary T>1 forwards still transition back to prefill. The evidence for this
   path in Phase 11 is build + CPU policy tests only (long-context phase/MTP benchmarks were not
   run; see §7).
4. **Observability / test tooling.** `[nc][cache]` reports target/draft KV, layer counts, draft
   kind, draft dense format, and actual target/draft W2 layouts. `STRATA_NC_MTP_TRACE=1` logs
   each MTP round. `STRATA_NC_MTP_BF16=1` forces MTP dense weights BF16 for diagnostics.
   New `--mtp-probe-out`, `--ids-out`, `--prompt-file`, `--chat-turns-file`; CPU test
   `hip/nc_spec_sampling_test.cpp` linked into CTest. Diagnostic dump hooks are env-gated and
   inert by default.

## 3. Independent verification (not merely engine self-consistency)

`tools/phase11/mtp_independent_reference.py` implements the one-layer MTP block in NumPy from the
GGUF dense weights and GGUF MXFP4_BLK experts (including routed weights = normalized sigmoid ×
3.16 from the base model's `expert_weights_scale`, matching Krater's `routed_scale`), driven by
target final hidden/taps dumped from the engine at raw64 prefix position 2.

| Comparison (profile C, BF16 MTP dense via diagnostic switch) | threshold/stage | cosine | mean abs | max abs |
|---|---|---|---|---|
| plain MTP | concat | 1.0000000 | 0 | 0 |
| plain MTP | eh_proj output `x` | 1.0000000 | 0 | 0 |
| plain MTP | DSA mixer output | 0.9999936 | 0.00496 | 0.25 |
| plain MTP | shared expert | 0.9999760 | 0.00507 | 0.25 |
| plain MTP | routed `latent_accum` | 0.9999986 | 0.0397 | 0.34 |
| plain MTP | routed output | 0.9999931 | 0.00858 | 0.125 |
| plain MTP | final hidden | 0.9999866 | 0.00930 | 0.25 |
| EAGLE-3 3-tap | fused target hidden (tap0/tap1/rms(h)) | 0.9999954 / 0.9999987 | 0.0032 / 0.0016 | 0.5 / 0.125 |
| EAGLE-3 3-tap | eh_proj output `x` | 0.9999984 | 0.00469 | 0.0625 |
| EAGLE-3 3-tap | DSA mixer output | 0.9999640 | 0.0120 | 0.219 |
| EAGLE-3 3-tap | routed output | 0.9999839 | 0.01186 | 0.125 |
| EAGLE-3 3-tap | final hidden | 0.9999766 | 0.01039 | 0.5 |

Top-k expert IDs and normalized routed weights matched exactly in both modes; independent plain
greedy token 1266 equals Strata's draft token, while the Uncensored target prefers 48075 at that
prefix. Residual differences are explained by profile C's approximate Q8 intermediate/column-W2
path vs exact MXFP4 math; using BF16 MTP dense does not recover acceptance. Conclusion:
**conversion, fill-in, 3-tap indices (blocks 3 and 21), fuse, RMS norms, concat order, DSA, router,
experts, recursive draft and final norm are correct**. The low acceptance is genuine
checkpoint/target mismatch, not a loader or kernel arithmetic bug.

## 4. Acceptance and quality diagnostics

Teacher-forced probe (`--mtp-probe-out`, depth up to 3, EAGLE-3 v10, profile C, BF16 KV) on
target-generated continuations; `draft=target` is greedy draft top-1 agreement with the T=1
teacher target top-1. Full CSVs: `results-opt/phase11/diagnostic/{raw64,english,russian,json,multi}_eagle_probe.csv`.

| Workload (prompt + 48 target tokens) | tokens | target(T=1)=actual continuation | draft=target d1 | d2 | d3 | top-5 overlap d1 | KL d1 |
|---|---|---|---|---|---|---|---|
| raw64 degenerate prompt | 66 | 98.4% | 20.6% | 4.8% | 1.6% | 0.76 | 4.70 |
| English chat | 79 | 73.7% | 55.3% | 21.3% | 6.8% | 2.30 | 2.74 |
| Russian chat | 99 | 71.9% | 34.4% | 16.8% | 6.4% | 1.63 | 3.59 |
| JSON-only structured | 84 | 74.1% | 69.1% | 40.0% | 26.6% | 2.53 | 1.29 |
| 2-turn chat | 84 | 65.4% | 64.2% | 32.5% | 19.0% | 2.53 | 1.80 |

Raw64 plain MTP v10 d1 = 15.9%, d2/d3 = 0%. Raw64 EAGLE-3 d4/d5 = 0/60, 0/59. Even on the most
favourable structured workload the one-step agreement is well below a healthy EAGLE-3 head on
its own target, and deeper drafts fall off sharply. `target(T=1)=actual continuation` below
100% on natural prompts also exposes that **profile C is not batch-shape invariant**: the
prefill-generated sequence and the T=1 teacher target disagree at 26–35% of positions on natural
prompts. Independent engine-vs-engine MTP-off checks: profile A resident C/spill matches itself
with MTP off; profile C spill now matches its coherent C resident behavior, with approximate
logit differences expected between resident and spill kernels.

**Greedy parity check:** same prompt/profile/spill config, MTP-off vs EAGLE-3 greedy output
diverges (profile C first differing byte 204 of 243; profile A first differing byte 159 of 239).
T=1 vs T>1 verify rows therefore do not preserve greedy tokens. This alone blocks enabling MTP
as an exact greedy optimization; sampling exactness is covered at distribution level by CPU tests
but does not repair the target arithmetic mismatch.

Native greedy acceptance on raw64 (`[nc] MTP:` stats):

| Config | accepted/drafted | acceptance | tokens/round | decode tok/s |
|---|---|---|---|---|
| C spill40/stage10/ring1 MTP off | — | — | 1.00 | 159.65 |
| C EAGLE-3 v10 d1 | 11/52 | 21.2% | 1.21 | 83.50 |
| C EAGLE-3 v10 d3 fixed | 11/156 | 7.1% | 1.21 | 66.77 |
| C plain MTP v10 d1 | 10/53 | 18.9% | 1.19 | — |
| C EAGLE-3 BF16 draft dense d1 | 9/54 | 16.7% | 1.17 | 80.14 |
| A EAGLE-3 v10 d1 | 11/52 | 21.2% | 1.21 | 97.14 |

## 5. End-to-end timings (2×RX 7900 XTX, RX 7900 XTX gfx1100, one process at a time)

Raw64 (`--ids 1,21424 --gen 64 --chunk 192 --kv bf16 --temp 0 --seed 42 --cuda-graph 0`,
profile C unless noted, `STRATA_NC_TP_SPILL=40 STAGE=10 SPILL_DECODE_RING=1`):

| Mode | load s | CLI decode tok/s | wall decode for 64 tokens | MTP stats |
|---|---|---|---|---|
| MTP off | 32.10 | 159.65 | 0.395 s | — |
| EAGLE-3 v10 d1 | 32.78 | 83.50 | 0.754 s | 11/52 |
| EAGLE-3 v10 d3 fixed | 32.34 | 66.77 | 0.943 s | 11/156 |
| A profile EAGLE-3 d1 | 30.32 | 97.14 | 0.649 s | 11/52 |

Natural English chat (`--chat <english.txt> --gen 128 --reasoning none`, same C spill config,
warm weights not cached across separate CLI processes; load ~32 s excluded from decode):

| Mode | CLI decode tok/s | 128-token tg time | accepted/drafted | acceptance | tokens/round | relative |
|---|---|---|---|---|---|---|
| MTP off | 149.89 | 0.847 s | — | — | 1.00 | 1.00× |
| EAGLE-3 v10 d1 | 94.01 | 1.351 s | 49/78 | 62.8% | 1.63 | 0.63× |
| EAGLE-3 v10 d2 | 98.35 | 1.291 s | 61/132 | 46.2% | 1.92 | 0.66× |
| EAGLE-3 v10 d3 | 97.30 | 1.305 s | 66/183 | 36.1% | 2.08 | 0.65× |
| EAGLE-3 adaptive (max depth 3) | 97.69 | 1.300 s | 59/125 | 47.2% | 1.87 | 0.65× |

For MTP rounds the CLI `[nc][timing] steady_steps=0` (it only timestamps non-MTP single steps);
use the `[nc] pp: … tg: …` line for end-to-end decode tok/s. Even at 2.08 tokens/round the
verification batch + draft overhead makes d3 slower than MTP off on natural English. Raw64 is
even worse (last tokens/round 1.21). Dense MTP weights Q4/S8_K vs BF16 did not change the
conclusion. The net break-even condition is `tokens_per_round > (verify_round_ms / baseline_token_ms)`;
measured verify+draft round cost is roughly 18 ms at depth 3 vs baseline ~6.6 ms/token, so
~2.7 tokens/round would be needed, while English achieves 2.08.

JSON-only structured (`--chat <json.txt> --gen 128`, most favourable head case, one-step
agreement 69% in the probe):

| Mode | CLI decode tok/s | 128-token tg time | accepted/drafted | acceptance | tokens/round | relative |
|---|---|---|---|---|---|---|
| MTP off | 149.44 | 0.850 s | — | — | 1.00 | 1.00× |
| EAGLE-3 v10 d1 | 104.19 | 1.219 s | 54/73 | 74.0% | 1.74 | 0.70× |
| EAGLE-3 v10 d2 | 128.81 | 0.986 s | 75/104 | 72.1% | 2.44 | 0.86× |
| EAGLE-3 v10 d3 | 133.31 | 0.953 s | 81/138 | 58.7% | 2.76 | 0.89× |
| EAGLE-3 adaptive (max depth 3) | 135.58 | 0.937 s | 80/122 | 65.6% | 2.70 | 0.91× |

Thus even the best measured case (adaptive structured JSON) is ~9% slower than MTP off while
failing greedy parity; English and raw64 are much slower. Logs are in
`results-opt/phase11/diagnostic/{raw64,engbench,jsonbench}_*.{out,err}`.

## 6. Launch commands and fallback

Recommended production (MTP off; matches frozen Phase 10 reference):

```bash
export LD_LIBRARY_PATH=/opt/rocm/core-10.2/lib:/opt/rocm/lib
export HIP_VISIBLE_DEVICES=0,1
export STRATA_NC_TP_SPILL=40 STRATA_NC_TP_SPILL_STAGE=10 STRATA_NC_SPILL_DECODE_RING=1
BIN=/home/decode/AI/strata-rdna3/build-nemochonk-phase-compact/strata-nemochonk-pr
MODEL=/home/decode/AI/models/NemoChonk-Nano-95B-A7B-Preview-Uncensored-GGUF/MXFP4_MOE
EPROF=/home/decode/AI/strata-rdna3/src-nemochonk/rdna3/nemochonk-tp/tools/nemochonk.eprof.mixed
"$BIN" --model "$MODEL" --gpus 2 --tp 2 --ctx 8192 --chunk 192 --kv bf16 \
  --profile C --expert-profile "$EPROF" --cpu-threads 32 --cuda-graph 0 \
  --mtp 0 --chat "Explain speculative decoding…" --gen 128 --reasoning none --temp 0 --seed 42
```

For exact-quality reference use `--profile A` (scalar BF16 attention, row-major W2). For Q8 KV
use the unchanged Phase 10 Q8 command/knobs; Phase 11 did not tune or alter Q8 kernels.

Opt-in diagnostic only (not recommended for production): load the EAGLE-3 v10 head with
`STRATA_NC_EAGLE3=1 --mtp 1 --mtp-gguf /home/decode/AI/models/NemoChonk-MTP-EAGLE3-v10.gguf
--mtp-depth 1..5 --mtp-adaptive 0|1` plus the same spill env. Do not enable `--mtp` with
`--kv q8_0` for headline use; the MTP cache format is logged by `[nc][cache]`. To fall back,
simply omit the MTP flags (`--mtp 0`); the repaired target kernels are safe with MTP off.

## 7. Validation, limits and next steps

- Passed: full CTest suite **13/13** with `LD_LIBRARY_PATH=/opt/rocm/core-10.2/lib:/opt/rocm/lib`
  (the first invocation without that runtime path failed four binaries at dynamic link time with
  `libhipblas.so.3` missing, not a code failure; rerun with the path passed all 13). Includes the
  new `nc_spec_sampling_test` plus existing `nc_tier_policy_test`, phase policy, `nc_idx8_test`,
  sparse attention, top-k, AR stress, W2 column/prefill, FP16 prefill, MoE plan, adaptive
  dispatch and dense Q4 tests. Independent NumPy vs engine at raw64 position 2 for plain and
  EAGLE-3 (table §3); target C
  spill fix A/B; MTP acceptance/timing matrix above; CPU sampling test covers filters, greedy
  boundaries, exact single-draft distribution over 40k seeds, chain joint distribution over
  200k trials, and filtered speculative exactness.
- Not completed in this pass (do not claim as verified): exhaustive Phase 10 workload matrix
  (Hamburg 24,287, Krater six write/edit, 32K/64K BF16 long-context, sustained 256+), repeated
  alternating finalist rounds, nvidia-smi/rocm fault journal sweep, GPU hardware rollback replay
  at every accepted count/depth/EOS/stop boundary, and phase-resident + MTP long-context
  benchmarks. The phase scratch reservation compiles and CPU policy tests pass, but a hardware
  smoke of the Phase 10 32K profile-C config (`--ctx 32768 --chunk 8192 --kv bf16`, spill46/stage16,
  phase resident/krater/fast-reload/GPU-plan, MTP d1) **failed**: the phase expert pool hit
  `hipMemCreate(base) failed: out of memory` at layer 27 rank 0, the loader retried at chunk128
  instead of 8192, and MTP decode then failed with `CUDA error ... nc_engine_tp.inc:4420:
  invalid argument`. MTP resident experts + long-context phase scratch therefore has no working
  32K configuration in this pass; keep MTP off for phase-resident long context. A bounded draft
  staging design or a higher trunk-spill/lower-stage fit would be required before retrying.
- Rollback safety in code: verify uses saved target hidden before catch-up; `saved_mtp_pos+1`
  refresh runs only for accepted rows; GDP rollback descriptors, prefix tracker invalidation, and
  speculative sampling logic are unchanged apart from the plain-MTP and phase fixes above.
  CPU sampling exactness passes; full GPU state-replay evidence remains a next-phase task.
- GPU/process hygiene: all runs sequential, one process at a time, no background production
  service started. Final `rocm-smi` shows both GPUs 0% use / 0% VRAM allocated, no leftover
  `strata-nemochonk` or test process, 117 GiB RAM available, and no `amdgpu` fault/reset/GPUVM
  message in the kernel journal since 03:40 UTC (saved `results-opt/phase11/final_health.txt`).

## 8. Краткое резюме (Russian)

Нативный MTP/EAGLE-3 для NemoChonk реализован: исправлена порча короткого prefill при
column-W2 (`T<192`), обновление MTP-кэша после частичного/полного принятия для обычного MTP,
и размер scratch для verify-строк T=2..6. Независимый NumPy-эталон подтвердил правильность
математики (косинус финального скрытого состояния 0.99999 для plain и EAGLE-3, веса и top-k
экспертов совпадают), поэтому низкий acceptance — несуответствие обученной на stock-модели
головы (`eagle3_v10_crown`/v9) данному Uncensored fine-tune, а не ошибка конвертации.

На естественном английском чате MTP off даёт ~150 tok/s, EAGLE-3 d1 — ~94 tok/s (62.8%
acceptance, 1.63 токена/раунд), d2 — ~98 tok/s (1.92), d3 — ~97 tok/s (2.08); на вырожденном
raw64 — 83.5/66.8 против 159.65 tok/s. Дополнительно жадный вывод MTP расходится с MTP off
(профили A и C: T=1 и T>1 дают разные токены), поэтому включать MTP как «точное ускорение»
нельзя. **Рекомендация: `--mtp 0` для профилей A и C с BF16 KV; Q8 не трогали.** Не
выполнены полный long-context/Hamburg/Krater бенчмарк-матрикс, аппаратная проверка rollback на
всех границах и проверка памяти phase-resident + MTP; они перечислены как следующие шаги.
