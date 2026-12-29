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
3. **Phase-resident verify rows and MTP scratch.** `tp_phase_resize_scratch` reserves
   `verify_cap = max(1,min(6,min(max_chunk,max_ctx)))` target rows whenever per-rank MTP weights
   are loaded. Critical detail: verify temporarily clears `impl_->mtp.loaded` so the target
   forward does not recurse into MTP catch-up; the first version keyed the reservation on that
   transient flag, so verify allocated only one row and failed. The durable condition is now
   `!impl_->tp_mtp.empty()`, which also shrinks/restores MTP scratch (`d_mtp_concat/x/res`,
   `d_fuse_in/d_fused_h`) with the rest of the phase scratch. Verify T=2..6 stays in the decode
   phase (`phase_verify = verify_lm_mode >= 2`) without reverse transition; ordinary T>1 forwards
   still return to prefill. Hardware result: **32K BF16, chunk8192, profile C, spill64/stage16,
   phase resident/krater/fast-reload/GPU-plan, EAGLE-3 d1 loads and decodes successfully**:
   rank0/1 dense1.76 GiB, kv+scratch2.68 GiB, EP18.93 GiB; transition `eff_T=6`, 194.891 ms;
   raw64 gen32 60.44 tok/s, accepted9/22=40.9%, 1.41 tok/step. The Phase 10 spill46/stage16
   setting goes OOM with the extra resident MTP experts (`hipMemCreate(base) failed: out of
   memory`), so the phase-resident MTP launch needs spill64/stage16. Two earlier failures were
   the transient-flag scratch bug plus the spill46 memory shortfall; both are resolved for this
   config. Long-context prefill through 8K–32K with MTP still needs a full benchmark (see §7).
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

**Greedy parity check (default):** same prompt/profile/spill config, MTP-off vs EAGLE-3 greedy
output diverges (profile C first differing byte 204 of 243; profile A first differing byte 159 of
239). The T=1 decode takes T1-only fused GDP / producer-fused AR / direct-MoE (and Q4 fused prep)
paths; verify T>1 takes the non-direct batch path, so logits differ near ties. This blocks enabling
default MTP as an exact greedy optimization.

**Strict parity mode verified:** `STRATA_NC_T1_CONSISTENT=1` makes T=1 use the same non-direct
MoE, non-producer-AR, non-fused-GDP and unfused-Q4-prep path as verify rows. With that env on
raw64 (`--gen 64`):
- profile C spill40/stage10/ring1: MTP-off output and EAGLE-3 d1 output are **byte-identical**
  (239 bytes, SHA-256 prefix `d45d03daf117f84a`); MTP accepted 11/52 = 21.2%, 1.21 tok/step;
  decode 84.60 tok/s off vs 83.63 tok/s MTP (~1.2% slower).
- profile A spill40/stage10/ring1: MTP-off and EAGLE-3 d1 outputs are **byte-identical**
  (234 bytes, SHA-256 prefix `044d35ee052d9dec`); accepted 11/52 = 21.2%, 1.21 tok/step;
  decode 100.79 tok/s off vs 96.77 tok/s MTP (~4.0% slower).
Sampling exactness is additionally covered at distribution level by CPU tests. Strict parity
therefore exists as an opt-in mode: it slows the target T=1 baseline because T=1 uses the slower
batch MoE path, while MTP verify keeps its speed.

Natural English chat with strict parity (`--gen 128`, `STRATA_NC_T1_CONSISTENT=1`, same C spill):

| Mode | decode tok/s | tg time | accepted/drafted | tokens/round | vs parity baseline |
|---|---:|---:|---|---:|---:|
| MTP off | 70.09 | 1.812 s | — | 1.00 | 1.00× |
| EAGLE-3 d1 | 93.79 | 1.354 s | 49/78 = 62.8% | 1.63 | 1.34× |
| EAGLE-3 d2 | 97.95 | 1.297 s | 61/132 = 46.2% | 1.92 | 1.40× |
| EAGLE-3 d3 | 96.65 | 1.314 s | 66/183 = 36.1% | 2.08 | 1.38× |
| EAGLE-3 adaptive max3 | 97.45 | 1.303 s | 59/125 = 47.2% | 1.87 | 1.39× |

All five outputs are byte-identical (673 bytes, SHA-256 prefix `fa168e7455eee4a5`); the default
MTP verify output was the same hash, while default MTP-off T=1 took a different fast path and
produced a different continuation. Thus strict parity mode gives MTP a ~1.4× gain over its parity
baseline on English, but its absolute ~98 tok/s is still below the unconstrained default MTP-off
~150 tok/s; raw64 remains slightly slower even against the parity baseline.

JSON-only structured with strict parity (`--gen 128`, same env; all five outputs byte-identical
550 bytes, SHA-256 `8d37640413a444651b68db1dec8eafca4f131cfff40ff63787a6b024622e1616`):

| Mode | decode tok/s | tg time | accepted/drafted | tokens/round | vs parity baseline |
|---|---:|---:|---|---:|---:|
| MTP off | 72.02 | 1.763 s | — | 1.00 | 1.00× |
| EAGLE-3 d1 | 103.74 | 1.224 s | 54/73 = 74.0% | 1.74 | 1.44× |
| EAGLE-3 d2 | 127.78 | 0.994 s | 75/104 = 72.1% | 2.44 | 1.77× |
| EAGLE-3 d3 | 132.82 | 0.956 s | 81/138 = 58.7% | 2.76 | 1.84× |
| EAGLE-3 adaptive max3 | 134.63 | 0.943 s | 80/122 = 65.6% | 2.70 | 1.87× |

Best strict-parity MTP is **134.63 tok/s** vs its parity baseline 72.02 tok/s (+87%), but still
**below the unconstrained default MTP-off 149.44 tok/s** by ~10%. Recommendation therefore stays:
default `--mtp 0`; optional strict-parity mode `STRATA_NC_T1_CONSISTENT=1` + EAGLE-3 adaptive/max3
is the only configuration where native MTP gives a real measured gain over a matched parity
baseline, on structured and natural (not raw64) workloads.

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
For an opt-in strict greedy token parity run (greedy/speculative equivalence on the measured
raw64 case), add `STRATA_NC_T1_CONSISTENT=1` to both the MTP-off and MTP-on invocations; keep it
unset for headline Phase 10 speed. It trades baseline speed for matching T=1 and T>1 arithmetic
(profile C raw64 off 84.60 tok/s vs default 159.65 tok/s).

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
  (Hamburg 24,287 high reasoning, Krater six write/edit, 64K BF16 long-context, sustained 256+
  decoded tokens / ITL percentiles / client HTTP TTFT), repeated alternating finalist rounds,
  explicit logit/tensor snapshot replay after each rollback and at EOS/stop/context/HTTP
  boundaries. Phase-resident 32K chunk8192 BF16 with MTP is verified to load, transition and
  decode at spill64/stage16 (§2.3); the Phase 10 spill46/stage16 setting does not fit with the
  extra ~0.8 GiB/GPU resident MTP experts. Full 8K–32K long-context prefill/decode with MTP was
  not benchmarked, so no long-context MTP performance claim is made; MTP off remains the
  production long-context setting.
- Rollback safety in code: verify uses saved target hidden before catch-up; `saved_mtp_pos+1`
  refresh runs only for accepted rows; GDP rollback descriptors, prefix tracker invalidation, and
  speculative sampling logic are unchanged apart from the plain-MTP and phase fixes above.
  CPU sampling exactness passes. Functional GPU rollback evidence: strict-parity English
  `--mtp-depth 5 --mtp-adaptive 0 --mtp-trace 1` ran 57 speculative rounds covering **every
  accepted count 0..5** — histogram `{0:19, 1:21, 2:7, 3:6, 4:3, 5:1}` — with each trace output
  list length exactly `accepted+1` (all rejected rows rolled back, full acceptance emitted bonus);
  the 128-token output is byte-identical to MTP-off (`fa168e7455eee4a5…`, 673 bytes). Raw64 and
  natural English/JSON strict-parity runs at depths 1–3/adaptive are also byte-identical to their
  matched MTP-off baselines. This exercises zero/partial/full acceptance and consecutive-round
  rollback on real weights, though not yet an explicit logit/tensor snapshot replay at every
  EOS/stop/context boundary or the HTTP loop.
- GPU/process hygiene: all benchmark runs sequential, one process at a time, no production
  service started. Final `rocm-smi` shows both GPUs 0% use / 0% VRAM allocated, no leftover
  `strata-nemochonk` or test process, and 117 GiB RAM available (`final_health.txt`). Kernel
  journal honesty: `health_detail.txt` records `amdgpu` page faults at 04:37:42 and 04:41:31 UTC
  caused by two intentionally exercised failing T=1 diagnostic toggles during development (the
  first T1-consistent attempt before T=1 was switched to the non-direct MoE path, and an
  experimental producer-AR-only toggle that was removed from the source). There are **no** reset,
  ring-timeout or device-lost lines; all subsequent strict-parity raw64/English/JSON/depth5,
  phase-resident 32K MTP and CTest 13/13 runs completed rc0 with both GPUs idle at the end.

## 8. Краткое резюме (Russian)

Нативный MTP/EAGLE-3 для NemoChonk реализован: исправлена порча короткого prefill при
column-W2 (`T<192`), обновление MTP-кэша после частичного/полного принятия для обычного MTP,
и размер scratch для verify-строк T=2..6. Независимый NumPy-эталон подтвердил правильность
математики (косинус финального скрытого состояния 0.99999 для plain и EAGLE-3, веса и top-k
экспертов совпадают), поэтому низкий acceptance — несуответствие обученной на stock-модели
головы (`eagle3_v10_crown`/v9) данному Uncensored fine-tune, а не ошибка конвертации.

На естественном английском чате в обычном режиме MTP off даёт ~150 tok/s, EAGLE-3 d1 — ~94
tok/s (62.8% acceptance, 1.63 токена/раунд), d2 — ~98 tok/s (1.92), d3 — ~97 tok/s (2.08);
на вырожденном raw64 — 83.5/66.8 против 159.65 tok/s. Обычный жадный вывод MTP расходится с
MTP off (профили A и C: T=1 использует fused-пути, а verify T>1 — batch-путь). Добавлен
режим строгой эквивалентности `STRATA_NC_T1_CONSISTENT=1`: на raw64 вывод MTP off и EAGLE-3
побайтно совпадает для обоих профилей; на английском и JSON все пять режимов (off/d1/d2/d3/
adaptive) дают одинаковые файлы. В этом режиме MTP реально ускоряет относительно согласованного
parity-базиса: английский 97.95 против 70.09 tok/s (×1.40), JSON adaptive 134.63 против 72.02
tok/s (×1.87). Однако абсолютно это всё равно медленнее обычного MTP-off (~150 tok/s), а raw64
на parity-базисе чуть медленнее (83.63 против 84.60). Для phase-resident 32K подтверждены
загрузка и декодирование MTP при BF16/chunk8192/spill64/stage16: переход 194.891 мс, 60.44
tok/s на gen32, 9/22 accepted; spill46 со штатным MTP не помещается (OOM). Полный
long-context/Hamburg/Krater бенчмарк-матрикс и явная проверка снапшотов логитов/состояния на
всех границах (EOS/stop/context/HTTP) ещё не выполнены; функциональный rollback проверен на
реальных весах: глубина5, 57 раундов, все значения accepted 0..5, вывод байт-в-байт совпал с
MTP off, длины выходов равны accepted+1. **Рекомендация по умолчанию: `--mtp 0` для профилей A и C
с BF16 KV; Q8 не трогали. Если нужна строгая побайтная эквивалентность жадного вывода, включайте
`STRATA_NC_T1_CONSISTENT=1` и EAGLE-3 adaptive/max3 — это даёт измеренное ускорение против
parity-базиса, но не против обычного максимально быстрого MTP-off.**
