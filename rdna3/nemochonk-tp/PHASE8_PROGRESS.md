# Phase 8 progress checkpoint

Updated: 2026-12-28 23:25 UTC+1

## Reference and strict validation

- Frozen Phase 7 final reference binary: `results-opt/phase8/reference/ref-phase7-c259-8ea57eb9`
  SHA-256 `8ea57eb976407dda012ef2cc4f69c47d0f5a9e44012585f697bd5fc7f5da11aa`.
  Reference A: scalar attention (`STRATA_NC_ATTN_WMMA=0`); Reference B: WMMA (`=1`).
- Strict benchmark verification fixed in `tools/phase7/bench_phase7.py` and
  `retrieval_suite.py`; 5 parser unit tests pass. Default gen=256; strict only
  accepts expected answer after completed `[/THINK]`; records answer-anywhere,
  answer-in-reasoning, completed final, strict match, reasoning completed,
  generation-limit truncation, prompt echo, invalid output and timeout separately.
- Strict smoke: A 3736.25 tok/s, B 3983.85 tok/s, 3/3 strict `34236`, no truncation.

## Dense Q4 v2 (bitwise exact)

- `k_q4_prefill_wmma_v2<OutT,N_TILE,M_WARPS,MTW>` 256-thread rectangular tiles
  (64x32, 64x64, 128x32, 128x64, 128x128, 64x128), register prefetch of next
  K128 block, same exact arithmetic order as Phase 7. Original 64x32 kept as
  variant 0 / `STRATA_NC_Q4_TILE=old`; auto static dispatch now default
  (64x128 long M, 64x64/64x32 small resident M). Offline data: `results-opt/phase8/dense_q4/`.
- CTest `nc_dense_q4_test` PASS bitwise against old on partial and production shapes.
- Microbench actual shapes M=4096: 1.453x-2.309x; M=8192 1.26-2.54x; M=1024
  1.09-2.75x; M=256 1.04-2.99x (old kernel preserved for tiny shapes via dispatch).
- Decode achieved-bandwidth: read peak 901.9 GB/s; Q4 GEMV 63.7-739.2 GB/s
  depending shape; large GDP projection 82% of peak, small K/N overhead-bound.
- Full-model strict Hamburg chunk8192/spill46/stage16 one pair
  (`results-opt/phase8/bench_dense_v2`): Reference A 3754.5, Reference B 3980.0,
  candidate Dense v2+WMMA 4185.0 tok/s (5.803 s, +5.2% vs B, +11.5% vs A), strict
  `34236`, byte-identical output vs B.

## Column-Major W2 (full-model experimental path working)

- Env `STRATA_NC_W2_COL=1`; lossless same-size 128x32 striped column cells
  repacked on-load from OCP row-major W2; no VRAM or host-spill growth.
- `nc_w2_col_test` PASS: all 3,145,728 nibbles + 98,304 scales roundtrip;
  column-aware prefill WMMA kernel bitwise identical to row-major warp-private
  on 28,416 outputs; all-zero activations exact zero.
- Full-model strict Hamburg with Dense v2 + W2 column
  (`results-opt/phase8/bench_w2col_dense`): Reference A 3819.2, B 4050.1,
  candidate **4387.72 tok/s** (5.535 s prefill), strict `34236`, reasoning complete.
  Load 33.26 s vs 31.44 s (+1.8 s CPU repack), phase transition ~261 ms.
  Output hash differs from exact reference because opt-in T=1 column W2 uses
  Q8 activation quantization; prefill arithmetic is bitwise exact.
- W1 may still use opt-in FP16 selector while W2 stays column-aware; next test
  candidate with `STRATA_NC_PREFILL_KERNEL=fp16_tile128` for extra prefill gain.

## Next actions

1. Relink engine with auto Dense dispatch and W1 FP16 allowed under W2 col.
2. Benchmark W2 col + W1 FP16 tile128 and row-major FP16 variants against 4610 target.
3. Run numerical suite for default dense v2 (expect bitwise identical) and W2 col
   (expect small KL from Q8 decode), strict retrieval staged suite, CTest including
   phase reentry.
4. Measure raw decode baseline vs W2 col, resident 1K/4K/8K or selected, phase reload,
   VRAM/RSS/load overhead, collect profile for docs, update docs and commit/push.

## Latest results (2026-12-28 23:32 UTC+1)

- Profile `results-opt/phase8/profiles/phase8_dense_w2col` (chunk4096/spill40/stage12, Dense v2 auto + W2 col):
  profiler window 6364.7 ms vs Phase 7 7078.8 ms (-10.1%); GPU union busy
  4484.5/4450.8 ms vs 5078.6/4947.4 ms.
  Raw two-GPU sums: dense Q4 v2 1995.7 ms (vs Phase 7 2497.3, -20.1%),
  column W2 prefill 1243.3 ms (vs 1675.9, -25.8%), GDP 1043.3, W1 1003.0,
  indexer 967.1, norm 656.8, dense BF16 632.3, WMMA attention 524.1,
  radix top-k 485.2, routing plan 347.5 ms. New kernels resource:
  Dense v2 64x128: 256 threads, 144 VGPR, 25,600 B LDS; W2 col MT8: 256
  threads, 224 VGPR, 38,400 B LDS (MT4: 176 VGPR, 29,696 B LDS).
- Min-blocks-2 Dense variants 7/8/9 bitwise exact but slower than min-blocks-1
  on most large shapes (rejected; kept benchmark-selectable only).
- W2 col + W1 FP16 tile128 single run 4372.8 tok/s vs W2 col 4387.7 (no gain;
  FP16 W1 remains optional, not used in best config).
- W2 col chunk16384/spill72/stage16 single run 4274.7 tok/s (worse than chunk8192).
- Raw decode resident chunk192 spill0 (`results-opt/phase8/decode`):
  Ref A raw256 169.86 / raw1024 168.52 tok/s; Ref B 169.77 /168.11;
  Phase 8 row-major candidate 169.66 /168.89; Phase 8 W2_COL **179.86 /178.79**
  tok/s (+6.0% / +5.9%). Full-model target 185-200 not yet reached.

- Final rebuilt binary SHA-256 `70103cc003efddd835f1fff74fa84273d7bf98bd4b9c16dedd38be7f62d8f99e`.
- CTest all 11/11 pass (including `nc_dense_q4_test` and `nc_w2_col_test`), GPU label 9 tests.
- 890-position default Dense v2 numerical suite running; W2 column numerical and
  3-pair final strict benchmark next.

- 890-position teacher-forced suite, phase settings chunk4096/spill40/stage12 (reference frozen Phase 7 c259, candidate final 70103c):
  * Default Dense v2 (scalar attention, row-major W2): **100% top-1/5/10, all KL/abs/CE/perplexity errors exactly 0** (`results-opt/phase8/numerics_dense_v2.json`).
  * `STRATA_NC_W2_COL=1`: top-1 99.8876%; top-5/10 overlap score 0.9097/0.8992 (suite's exact-set score, same definition as Phase 7 WMMA 0.8804/0.8720); mean KL 0.001928, p95 0.007763, p99 0.03041, max KL_AB 0.1915, max symmetric KL 0.2954, mean abs 0.2278, max abs 8.652, CE delta +0.00195, perplexity 1.42624 -> 1.42903 (+0.00278). Compare Phase 7 WMMA hi+lo: top1 99.7753%, mean KL 0.00279, max sym KL 0.324. W2 col opt-in approximate Q8 decode; prefill W2 path bitwise exact.
- Final 3 alternating pair strict benchmark running; then phase-reentry regression and staged retrieval if time.

- Final 3 alternating pairs A/B/C (`results-opt/phase8/bench_final_3pairs/results.json`):
  Reference A median 3815.68 tok/s (6.365 s), Reference B 4045.74 tok/s
  (6.003 s), Phase 8 Dense v2 auto + WMMA + W2_COL median **4378.32 tok/s**
  (5.547 s, +8.2% vs B, +14.7% vs A). All 9 runs strict exact `34236`,
  reasoning completed, 0 truncation/timeout. Implementation code committed
  `ebb24234`; strict benchmark tools `d913176d`.
- Phase 6 phase-reentry regression on final binary running.

- Phase 6 phase-reentry regression on final binary 70103c PASS:
  2 prefill->decode transitions, 1 decode->prefill restore, stderr GPU fault
  markers 0; 890-position phase-residency suite 100% top-1/5/10, all KL/abs/CE
  errors exactly 0; journal GPUVM/fault check clean since 23:43:11 UTC.
- Final staged 12-case strict retrieval suite (gen256, W2_COL+WMMA) running.

- Final staged 12-case strict retrieval suite (gen256, WMMA+W2_COL, chunk4096)
  PASS: 12/12 strict final exact, completed_final=1.0, reasoning_completed=1.0,
  truncated=0, invalid=0, timeouts=0, prompt_echo 1/12 (russian, final still exact).
  Results: `results-opt/phase8/retrieval_staged_w2col/summary.json` and `results.json`.
- Phase 8 validation complete; docs commit/push next.
