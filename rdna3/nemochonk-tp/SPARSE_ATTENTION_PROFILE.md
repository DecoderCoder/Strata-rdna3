# Phase 7 — Sparse attention / indexer / top-k profile and RDNA3 kernels

Hardware: 2× Radeon RX 7900 XTX (gfx1100), ROCm 10.2 / HIP 7.17, TP2/EP2,
BF16 KV. Frozen prompt: Hamburg 24,287 tokens. Config:
`chunk4096 spill40 stage12`, phase residency + Krater policy + fast reload +
spill decode ring, GPU plan enabled, `gen=2` for the phase transition.
Traces captured with `rocprofv3 --kernel-trace --memory-copy-trace
--output-format csv` by `tools/phase6/profile_final.py`; analyzer
`tools/analyze_prefill_profile.py`. Artifacts:
`build-nemochonk-phase-compact/results-opt/phase7/profiles/phase7_reference/`
and `.../phase7_combined/` (each ~19 MB kernel + 2.4 MB copy trace).
Times below are **raw kernel sums across both GPUs** unless marked per-agent;
overlap between streams is ~0.35–0.43 s per agent. Profiler inflates wall time;
unprofiled alternating A/B timings are in PHASE7.md.

## 1. Critical-path result (corrected reference → combined optimized)

| Metric | Corrected reference (`ref-phase7-3ef7b6a5`) | Combined (indexer + sort-skip + WMMA) | Delta |
|---|---:|---:|---:|
| Profile window (ms) | 7,751.0 | 7,078.8 | **−672.2 (−8.7%)** |
| GPU0 kernel union / busy | 5,736.0 ms / 74.0% | 5,078.6 ms / 71.7% | −657.4 ms |
| GPU1 kernel union / busy | 5,566.4 ms / 71.8% | 4,947.4 ms / 69.9% | −619.0 ms |
| GPU0 raw kernel sum | 6,086.6 ms | 5,420.6 ms | −666.0 ms |
| GPU1 raw kernel sum | 5,995.8 ms | 5,358.6 ms | −637.2 ms |
| Attention (both GPUs) | 1,258.4 ms (128 calls) | 528.8 ms (128 calls) | **−729.6 ms (−58.0%)** |
| Sparse indexer scores | 1,037.7 ms (12,160 calls) | 979.1 ms (12,160 calls) | −58.6 ms (−5.6%) |
| Sparse index top-k (radix) | 482.0 ms (12,144 calls) | 492.5 ms (12,144 calls) | +10.5 ms (noise) |
| Sparse index sort (bitonic) | 484.2 ms (12,160 calls) | 1.0 ms (16 calls) | **−483.2 ms (−99.8%)** |
| Dense Q4 WMMA | 2,498.7 ms (2,832 calls) | 2,497.3 ms (2,832 calls) | −1.4 ms |
| Expert W2 WMMA | 1,674.3 ms (3,943 calls) | 1,675.9 ms (3,932 calls) | +1.6 ms |
| Expert W1 WMMA | 987.8 ms (3,943 calls) | 988.6 ms (3,932 calls) | +0.8 ms |
| GDP | 1,128.0 ms (3,648 calls) | 1,116.4 ms (3,648 calls) | −11.6 ms |
| Dense BF16 hipBLAS | 708.2 ms (1,536 calls) | 705.7 ms (1,536 calls) | −2.5 ms |
| Norm / wide | 656.1 ms (2,974 calls) | 656.8 ms (2,974 calls) | +0.7 ms |
| Routing plan | 605.8 ms (5,962 calls) | 580.8 ms (5,972 calls) | −25.0 ms |
| All-reduce | 150.1 ms (1,200 calls) | 147.2 ms (1,200 calls) | −2.9 ms |
| Runtime memop entries | 90.5 ms (8,417) | 91.1 ms (8,432) | +0.6 ms |

Per-GPU attribution: GPU0 attention 636.0→263.4 ms, sort 243.8→0 ms, indexer
517.1→488.3 ms (sum −645 ms) exactly tracks its −657 ms kernel-union drop;
GPU1 attention 622.4→265.3 ms, sort 240.4→0 ms, indexer 520.6→490.8 ms
(sum −628 ms) tracks its −619 ms union drop. No measurable regression in
dense/expert/GDP/communication categories.

Kernel launch/resource sample (from rocprof fields):
- Reference scalar `k_mqa_attn_mqa_nh<8>`: 56 calls/agent, 24,576 threads? grid
  reports 1,048,576 blocks*something normalized by profiler; VGPR 48, LDS 8,192 B.
- Combined `k_mqa_attn_wmma_bf16<2>`: 48 calls/agent (plus fallback for small
  T), 128 workgroup threads, VGPR **256**, LDS **16,896 B**, no global scratch.
- Reference `k_dsa_indexer_scores_vec`: 6,080 calls/agent, block 128, grid
  `(max_kv+7)/8 × T`, VGPR 32, LDS 2,560 B.
- Combined exact scorer `k_dsa_indexer_scores_vec`: same calls, block 256,
  grid `(max_kv+63)/64 × T`, VGPR 32, LDS 2,560 B.
- `k_dsa_radix_topk`: 6,072 calls/agent, 256 threads, VGPR 32, LDS 13,824 B.
- Reference `k_dsa_sort_topk_asc`: 6,080 calls/agent, 256 threads, LDS 8,192 B;
  combined retains only 16 decode-path calls.

## 2. Implemented kernels / selectors

- **Exact BF16 indexer score reuse**: 256-thread CTA, 16 subwarps × 4 keys
  (64 keys/CTA), shared Q loaded once per 64 keys instead of 8. Each key retains
  the original 16-lane × 8-dim sequential BF16→FP32 dot, shfl-xor tree and
  weighted fmaf order. Validated bitwise-identical first-token logits on the
  3,326-token sparse synthetic prompt. Reference retained as
  `STRATA_NC_IDX_REF=1`. Raw indexer time −5.6%; test
  `nc_sparse_attention_test` verifies scores vs CPU double reference and exact
  selected index ordering.
- **Top-k/sort elimination**: `k_dsa_radix_topk` already emits valid ids in
  ascending key-index order while scanning candidates in ascending order.
  Early causal rows (kv_len ≤ topk) now write padded `-1` entries first followed
  by `0..kv_len-1`, matching the old post-sort layout byte-for-byte, and prefill
  skips `k_dsa_sort_topk_asc` entirely. Multi-block atomic decode emitter still
  sorts. `STRATA_NC_TOPK_KEEP_SORT=1` forces the old pass for ablation; raw
  sort disappears (484 ms → 0) with bitwise-identical logits.
- **WMMA sparse attention**: `k_mqa_attn_wmma_bf16<PAIRS=2>` ports the Krater
  gfx1100 WMMA attention geometry (`sdsa_attend_mx.cuh`): keys are 16 WMMA rows,
  query heads are 16 columns, two waves split 256 head dims into 128-dim halves
  and combine scores through shared memory. TP2 has 8 local query heads, so
  columns 0..7 are active and 8..15 use zero Q fragments; two pairs stream 32
  keys per step with online softmax. Value accumulation uses two BF16 WMMA
  probability passes (hi + lo residual) over BF16 KV into FP32 accumulators.
  Opt-in with `STRATA_NC_ATTN_WMMA=1`; default remains scalar/byte-identical
  to the corrected reference. Supports dense causal
  and sparse top-k modes, partial tiles, causal padding, repeated KV ids,
  output BF16, no persistent VRAM/global workspace.
- **Standalone test/microbench** (`nc_sparse_attention_test`): top-k tie/-inf/
  causal/padding 64 rows; BF16 indexer N=4008 T=8 topk=2048 scores vs CPU double
  (max |err| 1.07e-7) and selected ids exact; dense partial T=17, sparse
  irregular/repeated T=32, small fallback T=8; WMMA deterministic repeat;
  timing T=64/topk=2048 **scalar 0.991–1.000 ms vs WMMA 0.221–0.225 ms/call
  (4.5x)**. CTest 9/9 passes.

## 3. Numerical/retrieval validation of WMMA attention

- 890-position teacher-forced suite against frozen corrected reference:
  - hi-only BF16 probabilities: top-1 99.55%, mean KL 0.00256, max KL 0.136
    (A→B)/0.337 (B→A), CE delta mean −0.00013.
  - hi+lo residual (shipped): top-1 99.78%, mean KL 0.00279, max symmetric KL
    0.324, CE delta mean +0.00550, perplexity delta +0.0079.
  - The remaining small drift is arithmetic-order (WMMA tile reduction vs
    scalar lane reduction); top-1/5/10, KL and retrieval behavior are tracked.
- Isolated kernel output difference vs scalar reference: max abs 2.4e-4
  (dense partial) / 1.2e-4 (sparse), mean 8e-8/2e-8; deterministic repeat exact.
- Hamburg greedy high reasoning: strict final `34236`, output byte-identical
  across repeats with the fixed engine. Staged retrieval: 11/12 cases exact
  before the safety-margin fix; Russian answer `22766` exact (echo metric true
  because question wording recurs in reasoning); the one failure was the
  tight-VRAM phase-pool `hipMemCreate(ext)` OOM at Hamburg decode layer 27,
  fixed in `6fc69442` (256 MiB headroom, 23 instead of 25 extension slots), then
  verified by repeated transitions and the 3-pair final benchmark (all strict
  `34236`). Final staged rerun after the safety fix: **12/12 strict exact**,
  0 invalid/empty/timeout.

## 4. Memory / resource impact

- WMMA attention: **no persistent global VRAM** added; static LDS 16,896 B per
  128-thread CTA and 256 VGPRs/thread. High VGPR count limits occupancy; still
  2.4x faster in full Hamburg profile (kernel time −58%). Future Phase 8 tuning
  can test PAIRS=1 / register-pressure-reduced variants.
- Exact indexer/top-k changes: no extra allocation, same LDS 2,560 B for
  scorer; test helper adds only test-process buffers.
- Correctness token-map fix: one extra `Tmax*K*4` bytes host + device per GPU
  (at Tmax=4096,K=10: 160 KiB each; ~0.31 MiB/GPU), negligible vs 24 GiB.
- Deterministic T=1 W2 uses existing `d_expert_partials` (already allocated in
  Phase 6, ~30 KiB/GPU), not a new pool.

## 5. Remaining bottlenecks / Phase 8 candidates

After Phase 7 the largest raw categories are dense Q4 WMMA (2.50 s both),
expert W2 (1.68 s), GDP (1.12 s), expert W1 (0.99 s), indexer scores (0.98 s),
BF16 hipBLAS (0.71 s), norm/wide (0.66 s), routing plan (0.58 s), attention
(0.53 s), indexer top-k (0.49 s). The next high-leverage sparse work is:
replace single-CTA-per-row radix top-k with Krater-style register/hierarchical
merge top-k (top-k remains 0.49 s); WMMA/FP16 indexer scoring preserving exact
candidate sets (indexer 0.98 s, Krater uses FP16 WMMA with per-row dot layout);
reduce WMMA attention VGPR pressure/PAIRS; and dense Q4/GDP/W2 for whole-prefill
throughput toward 4.6k tok/s.
