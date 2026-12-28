# Phase 7 — Final report: long-context correctness and RDNA3 sparse optimizations

Repository: branch `perf/nemochonk-phase` of `DecoderCoder/Strata-rdna3`, base
`9c403cb3`. Hardware: 2× Radeon RX 7900 XTX (gfx1100), ROCm 10.2 / HIP 7.17,
TP2/EP2. Model: frozen NemoChonk-Nano-95B-A7B-Preview-Uncensored GGUF with
Krater mixed expert profile (`tools/nemochonk.eprof.mixed`). Production services
and GGUF were untouched. Diagnostics/results live on the server under
`results-opt/phase7/` and `/tmp/phase7/`.

Detailed companion files: [LONG_CONTEXT_CORRECTNESS.md](LONG_CONTEXT_CORRECTNESS.md),
[SPARSE_ATTENTION_PROFILE.md](SPARSE_ATTENTION_PROFILE.md),
[PHASE7_PROGRESS.md](PHASE7_PROGRESS.md),
[KRATER_OPTIMIZATION_MATRIX.md](KRATER_OPTIMIZATION_MATRIX.md),
[OPTIMIZATION_INVENTORY.md](OPTIMIZATION_INVENTORY.md).

## 1. Confirmed causes of the long-context failure

1. **Primary correctness defect (fixed in `3ef7b6a5`)**: deterministic routed W2
   partial accumulation shared `token_task_ids[0]` between the resident MoE
   batch and the first spill batch. In the GPU-plan path the spill stream's
   plan overwrote the device token→task map while the resident W2 reduction on
   the main stream was still reading it. In the CPU-plan path the reusable
   pinned host map was overwritten before the resident asynchronous H2D copy
   finished. Result: silently corrupted/substituted resident W2 partial sums,
   dependent on spill grouping, chunk profile and timing. Fixed with
   `d_token_task_ids[3]`/`h_token_task_ids[3]`: slots 0/1 double-buffer spill
   batches, slot 2 is reserved for the resident batch. Deterministic T=1 routed
   W2 accumulation is now default (`STRATA_NC_DET_W2=0` opt-out).
2. **Model/tokenizer/chat template were not the cause**: an independent
   llama.cpp b13445 native NemoChonk server returned `34236` on the identical
   24,287-token high-reasoning greedy Hamburg chat request; Strata and llama.cpp
   both tokenize the short chat to 22 tokens with the same opening response.
   The original Krater Mistral benchmark defaults to reasoning `high` and
   samples `temp=1.0, top_p=0.95`; historical Phase 5 probe hardcoded `low`,
   and Phase 6's greedy run was added later, so earlier comparisons mixed
   requests. Phase 7 records exact reasoning effort, temperature, top-p, seed,
   prompt SHA-256 and token count.
3. **Phase-decode VMM headroom (fixed in `6fc69442`)**: repeated tight-VRAM
   phase-resident runs intermittently failed at decode entry:
   `phase decode rank 1 layer 27: phase pool hipMemCreate(ext) failed: out of
   memory`. With 64 MiB safety, `chosen_ext_slots=25` overcommitted cumulative
   per-layer granularity rounding on the rank with less free memory. Raising
   safety to 256 MiB selects `chosen_ext_slots=23` (Tmax=4096): phase decode
   maps 33/40 cold experts resident and routes the remaining 7 through the
   existing mapped-host fallback. Repeated transitions and all final benchmark
   runs succeeded; transition time fell from ~390 to ~250 ms.

### Corrected frozen reference

`build-nemochonk-phase-compact/results-opt/phase7/ref-phase7-3ef7b6a5`
(SHA-256 `f0d6610a8f44a455e43263dff699cce2c7b993eb2e62653cf32a58d000e78412`),
built from correctness commit `3ef7b6a5` before the Phase 7 performance kernels.
Config: `--chunk 4096 --ctx 32768 --kv bf16 --temp 0 --top-p 1.0 --seed 42
--reasoning high`, `STRATA_NC_TP_SPILL=40`, `STRATA_NC_TP_SPILL_STAGE=12`,
`STRATA_NC_TP_PHASE_RESIDENT=1`, `STRATA_NC_TP_PHASE_POLICY=krater`,
`STRATA_NC_TP_FAST_RELOAD=1`, `STRATA_NC_SPILL_DECODE_RING=1`,
`STRATA_NC_GPU_PLAN=1`, dense Q8/Q4 enabled, Q4 WMMA decode disabled. Measured
optimized candidate binary SHA-256
`de9146aa50f7abe369e980c3061959a90b7207125297b2ba316c4922e6b22e37`; final
opt-in build (identical kernels, WMMA env default kept off per repo policy)
`8ea57eb976407dda012ef2cc4f69c47d0f5a9e44012585f697bd5fc7f5da11aa`.

## 2. Retrieval correctness: before/after and repeatability

| Test | Before fix (frozen Phase 5/6) | After fix (corrected reference) | Optimized candidate |
|---|---|---|---|
| Hamburg 24,287 tok, greedy high, gen256 | Fail / unrelated fragments, nondeterministic | Strict `34236`, byte-identical repeats (277 B, sha prefix `741804b8ae7f94dc`) | Strict `34236`, output byte-identical across all 3 A/B pairs (239 B) |
| Hamburg greedy low | Fail in Phase 6 candidate | Strict `34236` | Strict `34236` |
| Synthetic 3,326 tok answer `48371`, mixed profile, chunk512 CPU-plan | Fail | Pass | Pass (`48371`) |
| Same, chunk1024 GPU-plan | Fail | Pass | Pass (`48371`) |
| Independent llama.cpp NemoChonk oracle | Returns `34236` | — | — |
| 890-pos teacher-forced repeat | Top-1 99.44%, mean KL 0.004545, max 0.581 | **Top-1 100%, KL 0.0, abs error 0.0** | WMMA hi+lo: top-1 99.78%, mean KL 0.00279, max symmetric KL 0.324 |

Root-cause ablations before the fix: disabling private W2 partials
(`STRATA_NC_PREFILL_W2_PARTIALS=0`) or enabling the deterministic validation
path restored the answer; disabling adaptive dispatch or prefill cache did not;
forcing dense attention (`STRATA_NC_DSA_DENSE=1`) did not; default model-dir
profile masked timing dependence. After the slot-2 fix both CPU-plan and
GPU-plan paths retrieve correctly.

### Reproducible retrieval suite

`tools/phase7/retrieval_suite.py`: 10 families (`hamburg`, `numeric_id`,
`key_value`, `json`, `source_code`, `english`, `russian`, `sensor`,
`multi_fact`, `distractor`), fixed deterministic seeds, recorded prompt
SHA-256 + exact engine token count, lengths 512/1024/2048/4096/8192/16384/
24000/32000 and placements 5/25/50/75/95%. Metrics: strict exact-match after
last `[/THINK]`, answer-present, prompt echo, invalid/empty, repetition ratio,
generated tokens, prefill timing. Staged 12-case run (gen128, greedy high,
chunk4096, `STRATA_NC_ATTN_WMMA=1`): before the safety-margin fix **11/12
exact strict answers**; the sole failure was the phase-pool OOM at Hamburg
decode (`rc=1`, output `[THINK]`), not a retrieval mismatch. After commit
`6fc69442`, the Hamburg case was rerun with the final binary and passed
strict `34236` at 3818.6 tok/s: **12/12 exact-match, 12/12 answer-present,
0 invalid, 0 empty, 0 timeout** (mean repeat ratio 0.072). Final `result.json`:
numeric_id 34409 at 475/1682/3297 tok (25/50/5% placements), key_value 83093,
JSON 85816, source_code 29344, english 48966, russian 22766, sensor 66028,
multi_fact 17592, distractor 99891, hamburg 34236. Russian echo metric true
(question wording recurs in reasoning), strict answer exact. Artifacts:
`results-opt/phase7/retrieval_staged_wmma/` and `bench_final_v2/`.

### Long-prefill numerical status

Teacher-forced extension beyond 4096 positions was not run as a full
8k–32k logit-capture suite in this pass; long-prefix validation consists of the
24,287-token Hamburg retrieval (strict answer, byte-identical repeats across
3 alternating pairs) plus chunk8192/16384 single-run retrieval and the
890-position 4096-chunk teacher-forced suite. This gap is listed for Phase 8.

## 3. Kernel optimization results

- **Exact BF16 indexer score kernel**: 64 keys/256-thread CTA, shared Q reused
  across 4 keys per 16-lane group; per-key arithmetic order unchanged. First
  token logits bitwise identical to reference on synthetic sparse prompt.
  Profile raw both GPUs: 1037.7 → 979.1 ms (−5.6%). Reference retained via
  `STRATA_NC_IDX_REF=1`.
- **Top-k/sort**: causal-padding output rewritten in final sorted layout and
  redundant 2048-key prefill bitonic sort skipped (`k_dsa_radix_topk` already
  emits ascending ids); first-token logits bitwise identical.
  `STRATA_NC_TOPK_KEEP_SORT=1` restores old pass. Profile sort 484.2 → 1.0 ms
  (−99.8%); radix top-k unchanged 482→492 ms (noise).
- **Native gfx1100 WMMA sparse attention**: `k_mqa_attn_wmma_bf16<2>` ports
  Krater `sdsa_attend_mx.cuh` geometry to 8 local TP2 heads (active columns
  0..7), BF16 KV, FP32 online softmax, two-pass hi+lo BF16 probability
  residual. Opt-in via `STRATA_NC_ATTN_WMMA=1`; default stays scalar and
  byte-identical to the corrected reference (repo policy for new features).
  Profile attention 1258.4 → 528.8 ms
  both GPUs (−58.0%); microbenchmark T64/topk2048 scalar 0.991–1.000 ms vs WMMA
  0.221–0.225 ms/call (4.5×). Isolated max abs diff 2.4e-4 (dense partial) and
  1.2e-4 (sparse irregular/repeated). 890-pos hi-only: top-1 99.55%, mean KL
  0.00256; hi+lo shipped: top-1 99.78%, mean KL 0.00279, CE delta +0.0055.
- **Test coverage**: `nc_sparse_attention_test` in CTest (ties/-inf/causal/
  padding; indexer exact selected ids vs CPU double with max score error
  1.07e-7; dense partial T17, sparse irregular repeated-id T32, fallback T8;
  deterministic repeat; timing). Full CTest **9/9 passed**.

## 4. End-to-end performance (Hamburg 24,287 tokens, greedy high)

3 alternating A/B pairs, chunk4096/spill40/stage12, phase Krater resident +
fast reload + ring, GPU plan; `results-opt/phase7/bench_final_v2/results.json`.
All 6 pair runs rc=0 found `34236`.

| Variant | Prefill s | Prefill tok/s | Change vs ref | Phase→decode ms | Decode tok/s (64 tok) |
|---|---:|---:|---:|---:|---:|
| Corrected reference (3 pairs median) | 6.998 | 3470.6 | — | ~392 | ~74.5 |
| Indexer only (`IDX_REF` off; old sort, scalar attn) | 6.938 | 3500.6 | +0.9% | 252.9 | 88.3 |
| Top-k/sort skip only (old indexer, scalar attn) | 6.760 | 3592.7 | +3.5% | 254.8 | 88.2 |
| Attention only (WMMA; old indexer, old sort) | 6.627 | 3664.9 | +5.6% | 254.7 | 88.1 |
| **Combined (3 pairs median)** | **6.346** | **3827.2** | **+10.3%** | **~253** | **~88.8** |
| Reference chunk8192/spill46/stage16 (3 pairs median) | 6.641 | 3656.9 | — | ~294 | ~92 |
| **Combined chunk8192/spill46/stage16 (3 pairs median)** | **5.999** | **4048.3** | **+10.7%** | **~260** | **~95.9** |
| Combined chunk16384/spill72/stage16 (single run) | 6.089 | 3989.0 | — | 348.2 | 77.9 |

Chunk4096 pairs: reference 7.001/6.997/6.998 s (3469.1/3470.9/3470.6 tok/s);
combined 6.348/6.346/6.341 s (3825.7/3827.2/3830.2 tok/s). Prefill gain
−0.652 s (−9.3%), throughput +10.3%; total wall includes ~31 s load and remains
~40.2 vs 41.3 s. Attribution single runs are consistent with the profile:
~0.9% indexer + 3.5% sort skip + 5.6% attention ≈ 10% combined. Chunk8192
3-pair results (`results-opt/phase7/bench_chunk8192/results.json`):
reference 6.645/6.641/6.641 s (3655.2/3657.3/3656.9 tok/s), combined
6.000/5.999/5.994 s (4047.8/4048.3/4052.1 tok/s); all 6 runs strict `34236`
and byte-identical per variant. Chunk8192 is the fastest verified config and
exceeds 4000 tok/s. Chunk16384 is a single exploratory run (3989 tok/s, gen64;
response found `34236` inside reasoning before closing `[/THINK]`, so strict
post-think final was not evaluated for that run). Phase decode transition
improvement is partly from the safety-margin fix (fewer forced extension
allocations); not counted in prefill throughput. Resident 1K/4K/8K, raw
decode/chat, and full Krater six-task rerun were not repeated in this pass;
Phase 6 reference numbers remain in PHASE6 docs and Phase 7 decode short chat
still produces the same 22-token prompt and canonical opening at 170 tok/s
decode.

## 5. Updated GPU critical path (corrected reference → combined)

Full table and launch/resource details in
[SPARSE_ATTENTION_PROFILE.md](SPARSE_ATTENTION_PROFILE.md). Summary from
`results-opt/phase7/profiles/phase7_{reference,combined}/summary.json`
(rocprofv3, gen2, raw kernel sums both GPUs):

| Category | Reference ms | Combined ms | Delta |
|---|---:|---:|---:|
| Profile window | 7751.0 | 7078.8 | −672.2 (−8.7%) |
| Attention | 1258.4 | 528.8 | −729.6 |
| Sparse index sort | 484.2 | 1.0 | −483.2 |
| Sparse indexer scores | 1037.7 | 979.1 | −58.6 |
| Sparse index top-k | 482.0 | 492.5 | +10.5 |
| Dense Q4 WMMA | 2498.7 | 2497.3 | −1.4 |
| Expert W2 / W1 WMMA | 1674.3 / 987.8 | 1675.9 / 988.6 | flat |
| GDP | 1128.0 | 1116.4 | −11.6 |
| Dense BF16 hipBLAS | 708.2 | 705.7 | −2.5 |
| Norm / wide | 656.1 | 656.8 | +0.7 |
| Routing plan | 605.8 | 580.8 | −25.0 |

Per-GPU union dropped GPU0 5736.0→5078.6 ms and GPU1 5566.4→4947.4 ms;
per-GPU attribution matches attention+sort+indexer savings. Remaining top raw
categories after Phase 7: dense Q4 WMMA 2.50 s, expert W2 1.68 s, GDP 1.12 s,
expert W1 0.99 s, indexer scores 0.98 s, BF16 hipBLAS 0.71 s, norm 0.66 s,
routing 0.58 s, attention 0.53 s, top-k 0.49 s.

## 6. Memory / host RSS / VRAM

- WMMA attention adds **no persistent global VRAM**; static LDS 16,896 B/CTA,
  128 threads, 256 VGPRs/thread (occupancy limiter; still net win). Scalar
  reference uses 48 VGPRs and 8,192 B LDS.
- Safety fix reduces decode phase extension slots 25→23 at Tmax=4096 (and
  38/46 at chunk8192, 64/72 at chunk16384), leaving 256 MiB headroom and using
  existing mapped-host fallback for the missing tail; no new host/device pool.
- Token-map fix adds one `Tmax*K*4` bytes device and pinned-host per GPU
  (~160 KiB each at Tmax=4096,K=10); negligible vs ~19.87 GiB EP pool and
  ~2.7 GiB dense+KV per rank. Model load logging shows dense 1.23 GiB +
  kv/scratch 1.48 GiB + EP 19.87 GiB (100% VRAM) at chunk4096; host RSS was not
  separately re-measured in this pass (Phase 6 ~6 GiB; no large new host
  allocations were added).
- No GGUF/model changes; services remained stopped.

## 7. Commits and repository state

- `3ef7b6a5` — correctness root cause (`token_task_ids[3]`, deterministic T=1
  W2 default, opt-in dense-attention diagnostic).
- `6fc69442` — phase decode 256 MiB VVMem headroom fix.
- `8654686d` — exact indexer CTA, top-k sort skip, gfx1100 WMMA attention,
  standalone test, Phase 7 retrieval/benchmark tools.
- Follow-up commit — keep WMMA opt-in by default (`8ea57eb9...` build) so the
  default path stays byte-identical to the corrected reference per repo
  policy.
- Documentation commit: `PHASE7.md`, `PHASE7_PROGRESS.md`,
  `LONG_CONTEXT_CORRECTNESS.md`, `SPARSE_ATTENTION_PROFILE.md`, matrix and
  inventory updates (see `git log`/final message for hash). Pushed to fork
  `DecoderCoder/Strata-rdna3`, branch `perf/nemochonk-phase`.
- Server worktree dirty/stale HEAD as before; authoritative commits are local
  repo. CTest final: 9/9 passed.

## 8. Rejected/neutral experiments and caveats

- Hi-only BF16 probabilities: slightly faster numerically similar but lower
  top-1 (99.55% vs 99.78%) and larger max KL; hi+lo kept despite higher mean KL
  (0.00279 vs 0.00256) for better worst-case/top-1 behavior. Both are recorded,
  not hidden.
- Disabling private W2 partials fixes correctness but is slower and atomic;
  rejected as production fix.
- Disabling adaptive dispatch/stage cache or forcing dense attention before
  fix did not restore retrieval — rejected as causes.
- Non-power-of-two top-k sort-skip path? Guard still only sorts multi-block
  decode emitter; CTest covers topk32/2048 ties and padding; hi-only WMMA
  remains selectable only by rebuild in this commit (no env toggle).
- Remaining risks: WMMA arithmetic-order drift (top-1 99.78%, KL small but
  nonzero); phase-pool tight-VRAM reliability should be stress-tested over
  many requests (safety margin fixed observed OOM); long-prefill 8k–32k
  teacher-forced extension still pending.

## 9. Phase 8 recommendations

1. Hierarchical/register merge top-k to remove remaining ~0.49 s; keep exact
   tie semantics and deterministic selection; extend microbench.
2. WMMA/FP16 indexer scorer with strict candidate-set validation; indexer
   scores remain ~0.98 s.
3. Reduce WMMA attention VGPR pressure (PAIRS=1/2, probability residual
   alternatives) and re-profile occupancy/LDS; current 256 VGPRs limits
   occupancy.
4. Dense Q4 WMMA (2.5 s) and GDP (1.12 s) / expert W2 (1.68 s) are now larger
   than sparse triplet; optimize those for whole-prefill target >4.6k tok/s.
5. Extend numerical suite teacher-forced to 8k/16k/24k/32k and gate WMMA
   default on strict retrieval across full 10-family × length matrix.
6. Run complete resident 1K/4K/8K, raw decode/chat and Krater six-task matrix
   on final commit binary; record RSS/VRAM/temps per workload.
