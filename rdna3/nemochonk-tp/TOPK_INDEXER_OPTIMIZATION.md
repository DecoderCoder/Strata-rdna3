# Phase 9 — Top-K and sparse indexer optimization

All measurements on 2× RX 7900 XTX (gfx1100, 96 CU, ROCm 10.2), TP2/EP2,
NemoChonk MXFP4_MOE, BF16 KV, MTP off, Hamburg 24,287-token prompt, chunk 8192,
spill 46, stage 16. Unless noted, kernel times are **raw summed durations across
both GPUs from rocprofv3**, not wall-clock latency.

## 1. Critical-path evidence (fresh Phase 8 profiles)

Fresh profiles were captured on frozen Phase 8 binary
`ref-phase8-38515dc2` (SHA-256 `70103cc0…d8f99e`) at both chunk 4096 and the
actual fastest chunk 8192. Chunk 8192 profile artifacts:
`results-opt/phase9/profiles/phase8_hamburg_c8192/`.

| Category (raw both GPUs) | Phase 8 c8192 | Phase 9 c8192 (IDX128 intermediate) | Delta |
|---|---:|---:|---:|
| Sparse indexer scores | 980.4 ms | 583.3 ms | **−397.1 ms (−40.5%)** |
| Sparse index top-k | 498.1 ms | 159.1 ms | **−339.0 ms (−68.1%)** |
| GDP total | 1007.5 ms | 963.2 ms | −44.3 ms |
| Dense Q4 WMMA | 2005.5 ms | 2006.0 ms | ~0 |
| Expert W1 WMMA | 998.4 ms | 996.9 ms | ~0 |
| Expert W2 WMMA | 907.3 ms | 906.7 ms | ~0 |
| Norm / wide | 663.0 ms | 661.3 ms | ~0 |
| Attention | 538.4 ms | 559.4 ms | noise (+21) |

Profiler window fell 6006.8 → 5578.1 ms (−428.7 ms, −7.1%); GPU union busy
4293.3/4307.1 → 3907.2/3925.5 ms per GPU. Unprofiled strict Hamburg C improved
5.537 s → 5.161 s (4386 → 4706 tok/s) before subsequent KPG32, factor1024,
hi-only attention and FP16 W1 options. Profiling inflates latencies.

## 2. Implemented: IDX_TILE 32 → 384 (largest single Top-K win)

Phase 8 used `GpuCtx::IDX_TILE = 32`. Each call launched one 256-thread Top-K
CTA per query, i.e. only 32 CTAs on a 96-CU dual-GPU partition, with average
kernel duration 40.6 µs and 12,144 launches in the chunk8192 profile. The
scratch is `min(Tmax, IDX_TILE) * max_ctx * 4 B`.

Phase 9 raises `IDX_TILE` to **384** (48 MiB at 32K context; the decode phase
shrinks scratch to `Tmax=1` as before). 384 CTAs fill four resident 256-thread
CTAs on each of 96 CUs (VGPR 32, LDS 13,824 B per CTA). The same prologue/epilogue
and exact key arithmetic are retained, so selected IDs and ordering are
unchanged except for launch grouping. At ctx 32K the prefill phase scratch
grows by 32 MiB over the 16 MiB IDX128 checkpoint (+48 MiB over Phase 8's
4 MiB IDX32 tile); resident/raw-decode Tmax=192 uses min(192,384)×131072 =
24 MiB (+20 MiB over Phase 8) and all raw-decode runs retained 100% expert
VRAM hits. `d_idx_scores`
allocation owner selection was changed so GDP WY still prefers the much larger
`d_moe_inter` workspace instead of the newly enlarged score tile.

Result at chunk8192: top-k raw 498.1 → 159.1 ms at IDX128 (−68%); further
IDX128→384 improved unprofiled Hamburg C from ~4736 to 4755 tok/s (+~20 ms
wall saved, calls 1520→~507). Top-k exactness was verified in
`nc_topk_test` against both legacy and independent CPU reference.

## 3. Implemented: exact H4 indexer scorer with hoisted Q and KPG32

Phase 8 `k_dsa_indexer_scores_vec` loaded shared Q as BF16 and converted Q to
FP32 again for every key inside every head loop. For the production indexer
geometry `idx_heads=4`, `idx_dim=128`, the new exact kernel
`k_dsa_indexer_scores_vec_h4`:

1. loads Q BF16 once into shared memory per CTA;
2. converts each thread's 8 Q dims × 4 heads to FP32 registers once;
3. scores `KPG` keys per 16-lane group sequentially (KPG raised 8→16→32 during
   tuning, grid `ceil(max_kv/512) × T`);
4. keeps the exact per-head dot expression order, the four shfl-xor steps
   (8/4/2/1), ReLU and weighted `fmaf` order, and writes the same score layout.

A two-query-per-CTA exact variant (`STRATA_NC_IDX_Q2=1`) was implemented and
verified bitwise but rejected: it cut key loads 2× yet doubled register
pressure/occupancy pressure and measured 4707.6 tok/s vs 4717.0 for the
single-query binary on the same configuration. It remains opt-in only.

`STRATA_NC_IDX_REF=1` retains the old 8-key/128-thread reference scorer.
Correctness evidence:
- `nc_sparse_attention_test`: H4 and Q2 score arrays **0 bit mismatches**
  against the old scorer over all causal positions; max error vs FP64
  reference 1.069e-07; exact selected IDs.
- `nc_topk_test`: exact selected-ID/order parity across 13 cases from short
  prompts through 32K, ties, −∞, ±0, unaligned strides, topk=32 and 2048.

Full model at chunk8192: indexer raw 980.4 → 583.3 ms with H4/KPG8
(−40.5%). KPG32 added ~8 tok/s over KPG16 in single strict runs; final
allocation keeps KPG32 (+~18 ms wall over KPG8 at fixed H4).

## 4. Rejected: adaptive-range hierarchical Top-K (kept opt-in)

Hypothesis: indexer scores cluster in a few FP32 exponent bins, causing shared
atomic contention in the legacy fixed 11-bit high-key histogram. Implemented
`k_dsa_radix_topk_adaptive`:
- exact min/max order-key pass without atomics;
- adaptive width histogram with ≤2048 bins per pass, 3–4 passes;
- warp-hierarchical ordered emission using two coalesced passes and ≤64
  chunk counts, replacing per-1024-key CTA barriers;
- tie rule (higher ordered key, lower index), −1 causal padding and ascending
  output index preserved; fixed inverse-bin ordering bug and unsigned bounds.

Correctness: all 13 CPU-reference cases in `nc_topk_test` pass with the
adaptive kernel forced via `STRATA_NC_TOPK_ADAPTIVE=1`, including repeated
scores, all-equal, all −∞, signed zero, 32K, unaligned stride and topk 32.
Performance was **worse than legacy**: isolated T=32 calls at 12K/24K/32K:
legacy 84.8–110.0/107.5–112.9/111.4–111.8 µs vs adaptive 125–126/159–160/
181–183 µs (roughly 1.3–1.6× slower). Extra passes and atomics outweighed
reduced barrier count. Therefore legacy `k_dsa_radix_topk` remains default and
the adaptive path is an explicit opt-in/reference experiment only. No default
regression is enabled.

## 5. Krater comparison and remaining work

Original Krater's GLM5-next selector (`idx_select.cu`) is a single-block
per-token 4-pass 8-bit radix over float keys with serial top-bin scan and
bitonic sort of selected IDs; its GLM5-next scorer is one warp per pooled key.
Our production indexer is a 4-head × 128-dim BF16 Lightning scorer with
different geometry/packing (MXFP4 weights, BF16 KV, TP2), so those kernels
were studied as algorithmic references, not copied. The useful RDNA3 lesson
was reducing Q/key traffic and keeping CTAs resident rather than adding more
histogram passes.

Residual opportunities: WMMA/FP16 approximate scorer with an exact boundary
refinement stage; multi-query CTA with lower register footprint; top-k
short-row specialization; and capturing decode-path top-k at long context
where the multi-block 11-bit path is used.
