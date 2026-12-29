# Phase 9 progress checkpoint

Updated: 2026-12-29 (initial state, before code changes)

## Verified starting state

- Branch `perf/nemochonk-phase`, local commit `38515dc21bb8215df4eb430a13efb37960817ffd`, clean worktree.
- Server source `src-nemochonk` files byte-identical to local commit though its local
  git branch is `contribution/perf/nemochonk-phase` at old `4fdb3674` with
  uncommitted Phase 6-8 changes. No server-side work was discarded.
- Phase 8 binary `build-nemochonk-phase-compact/strata-nemochonk-pr` SHA-256
  `70103cc003efddd835f1fff74fa84273d7bf98bd4b9c16dedd38be7f62d8f99e` matches
  expected. Frozen to `results-opt/phase9/reference/ref-phase8-38515dc2` with
  identical SHA-256.
- Frozen Phase 7 reference still present: `results-opt/phase8/reference/ref-phase7-c259-8ea57eb9`
  SHA-256 `8ea57eb976407dda012ef2cc4f69c47d0f5a9e44012585f697bd5fc7f5da11aa`.
- Server disk: `/home/decode/AI/strata-rdna3` filesystem 203G used, 242G free (46%).
  RAM 125 GiB, about 117 GiB available. Both RX 7900 XTX visible; idle 26-62 C
  edge / 33-69 C junction, 0% GPU use, no production service listening. Journal
  faults found only from Dec 28 20:19 (before Phase 8 final validation), none on
  current date. No driver/firmware/system changes made.
- Production services remain stopped. MTP/EAGLE-3/speculative decoding off.

## Evidence read

- README, PHASE5, PHASE6, PHASE7, PHASE8, progress/checkpoints, dense Q4 and W2
  layout designs, sparse attention/prefill bottleneck reports, optimization
  inventory, long-context report, GPU bus-loss incident report.
- Key Phase 8 profile (chunk4096, raw two-GPU sums): dense Q4 v2 1995.7 ms,
  expert W2 1241.5, GDP 1043.3, expert W1 1003.0, indexer 967.1, norm 656.8,
  dense BF16 632.3, attention 524.1, radix top-k 485.2, routing 347.5. Window
  6364.7 ms profiled. Actual fastest config uses chunk8192; fresh Phase 9
  profiles required.

## Baselines / experiments in flight

- `tools/phase9/bench_phase9.py`: frozen Phase 8 binary A/B/C strict Hamburg
  alternating benchmark (A scalar row W2, B WMMA row W2, C WMMA column W2).
- `tools/phase9/profile_phase9.py`: bounded rocprofv3 wrapper for Hamburg
  chunk8192/4096, raw decode, resident and chat profiles.

## Initial technical hypotheses

1. Indexer scorer `k_dsa_indexer_scores_vec` reconverts identical Q BF16 values
   to FP32 inside every key/head iteration; register-hoisting Q per CTA and
   reducing per-key instruction/shuffle overhead is exact and should cut the
   967 ms raw category.
2. `k_dsa_radix_topk` runs one 32-CTA launch per 32-query tile and scans the
   score row up to three times with contended 2048-bin shared atomics. A
   hierarchical/block-local selection pass with warp aggregation and fewer
   full-row passes can cut 485 ms raw, preserving exact tie/id ordering.
3. `k_mxfp4_w2_wmma_col` uses 38.4 KiB LDS, 224 VGPR and two CTA barriers per
   K64; reducing the staged footprint / barrier count and improving unpack is
   a large remaining prefill lever (1241 ms raw at chunk4096).
4. Column W2 decode is currently Q8-approximate; exact BF16 activation path and
   zero-block statistics are needed separately from lossless layout.

## Next concrete steps

1. Collect fresh Phase 8 A/B/C baseline (3 pairs, chunk8192) and fresh profiles
   for chunk8192, raw decode, resident 1K/4K, Hamburg chunk4096.
2. Implement exact hoisted-Q/WMMA-assisted indexer path behind validated flag.
3. Implement hierarchical/warp-aggregated top-k with standalone CPU+GPU tests.
4. Optimize column W2 prefill; validate bitwise parity; benchmark full model.
5. Evaluate exact BF16 column decode, phase transition and decode fusions.
6. Complete correctness/retrieval/benchmark matrix, docs, commits and push.
