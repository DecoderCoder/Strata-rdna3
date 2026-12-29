# Phase 10 progress log

Updated: 2026-12-29 (active)

## 0. Frozen starting point

- Local repo `D:\LLM\Strata\Strata-rdna3`, branch `perf/nemochonk-phase`,
  starting commit `65048b239a8ef606510db499c2b978d504a8bfcd` (clean).
- Server source `Z:\AI\strata-rdna3\src-nemochonk` matched local for the five
  edited engine files at start (SHA-256 compared).
- Frozen Phase 9 binary copied to server
  `build-nemochonk-phase-compact/results-opt/phase10/reference/ref-phase9-aab05988`;
  SHA-256
  `aab05988a3d515044200864a8b581a916f81afa0513fdaefcc542f85fbd3d615`
  (matches requested Phase 9 hash). Frozen Phase 8 reference remains
  `results-opt/phase9/reference/ref-phase8-38515dc2`,
  SHA-256 `70103cc003efddd835f1fff74fa84273d7bf98bd4b9c16dedd38be7f62d8f99e`.
- Server `/home/decode/AI/strata-rdna3`, 2x RX 7900 XTX present, no KFD
  compute processes at start, root disk 242 GiB free, RAM 125 GiB. SSH as
  `decode@192.168.178.65`; production services stayed stopped.

## 1. Instrumentation and profile selection (implemented)

- `nc_main.cpp`: `--profile A|C` sets Phase 10 supported defaults
  (`DENSE_Q8=1`, `DENSE_Q4=1`, BF16 W1, BF16 KV baseline; A scalar attention +
  row W2, C WMMA hi+lo + column W2). Advanced `STRATA_NC_*` experiments stay
  available without `--profile`.
- `nc_main.cpp`: `[nc][timing]` summary always emitted for CLI requests:
  internal prefill, first-token ready/delivery relative to prefill start,
  phase transition inside decode, first decode step (with/without transition),
  steady steps/seconds/tps and ITL p50/p95/p99/min/max, request and process
  wall time, observed load/tokenizer/tokenization ms. Optional
  `STRATA_NC_TIMING_STEPS=1` emits per-step `[nc][step]` lines.
- `nc_engine.hpp` / `nc_engine_tp.inc`: `NcStats` tracks phase transitions and
  transition ms so the CLI excludes a phase-transition step from steady ITL.
- No GPU synchronization was added to the timing path; timestamps are host
  `steady_clock` around existing token-producing calls.

## 2. Phase transition: fixed 100 ms settle replaced by tracked polling

Sources: `nc_engine.cu`, `nc_engine_tp.inc`.

- Phase 9 `tp_phase_enter_decode` slept a fixed 100 ms because ROCm reported
  stale free VRAM after shrinking scratch. `GpuCtx::dev_alloc/phase_free` now
  tracks allocation bytes and per-resize net freed bytes; decode-entry polls
  each rank (1 ms, 100 ms ceiling) until free memory reflects the tracked net
  scratch release (16 MiB tolerance), then computes the same VMM extension
  budget with the same 256 MiB safety margin.
- First attempt polled only for +4 MiB and exited after 0.002 ms; rank 1 saw
  0.664 GiB instead of 2.344 GiB, reducing resident-cold from 38/46 to 19/46
  and slowing steady decode to 133.8 tok/s. **Rejected** as incomplete
  reclaim; tracked net-bytes polling fixes it.
- Fixed candidate single run (`trans_c_new2`, low reasoning gen96, Hamburg
  24,287, chunk8192/spill46/stage16, C): transition **111.647 ms**, shrink
  7.914 ms, rank0 free 2.357 GiB, rank1 free 2.344 GiB, resident_cold 38/46,
  mapped fallback 8, reload bytes 4,512,153,600, strict final `34236`.
  Phase 9 frozen reference same workload: 213.242 ms, same resident/cold and
  bytes. Saved transition >100 ms, target <200 and stretch <150 achieved on
  this workload (repeat validation pending).

## 3. Exact indexer dispatch for T=1 (implemented, validated isolated)

Sources: `nc_kernels.cu`, `hip/nc_sparse_attention_test.cpp`.

- H4 score kernel templated on KPG keys per 16-lane group; one CTA covers
  `KPG*16` keys. Supports 32/64/128/256/512 keys per CTA (`STRATA_NC_IDX_KPG=2/4/8/16/32`);
  default `T==1 && max_kv>8192` -> 64 keys/CTA, `T<=4 && max_kv>16384` ->128,
  batched prefill remains512. Arithmetic per key unchanged.
- Fixed opt-in Q2 env read (was `static`, so the unit test never exercised Q2
  after toggling the env; now re-read per call).
- `nc_sparse_attention_test` T=1 N=9001 scores vs original reference scorer:
  **0 bit mismatches for all five KPG shapes**; Q2 also 0 mismatches.
  Isolated score latency: KPG2 9.69 us, KPG4 (64 keys/CTA) 9.68 us, KPG8
  11.93 us, KPG16 16.46 us, KPG32 (512 keys/CTA) **26.10 us/call**.
- Full 24K low-reasoning decode single runs on same new binary (gen58):
  KPG4 steady **143.04 tok/s** (ITL p50 6.938 ms) vs KPG32 steady
  **142.26 tok/s** (p50 6.967 ms). Small +0.55% end-to-end improvement;
  isolated 2.7x score win mostly hidden behind other decode work. Alternating
  multi-round measurement pending.
- Earlier potential 4.5% Phase 9 regression check (same low gen96 C workload):
  frozen Phase8 C tg 0.656 s, transition 259.474 ms -> ~396.5 ms decode span;
  frozen Phase9 C tg 0.611 s, transition 213.242 ms -> ~397.8 ms span
  (approx +0.3%, within single-run variation, not 4.5%). Reported earlier
  estimates mixed aggregate CLI timer/token counts; dedicated per-step
  alternating runs still to be recorded.

## 4. Memory: compact split-attention scratch (implemented, validation pending)

Source: `nc_engine_tp.inc`.

- `d_attn_split_o/ml` were sized `max(Tmax,256)` at prefill. Dense BF16/Q8
  attention uses split partials only for small T (`T*n_splits <=256`); large-T
  direct/WMMA paths do not use them. Host-backed paged KV reuses the buffer as
  FP32 online-softmax state over all T rows, so that path keeps the old size.
- For production geometry (head_dim256, local heads 4/8/multiple16, host KV
  off), Tmax8192 scratch shrinks from 64.5 MiB to ~2.02 MiB per GPU
  (**~62.5 MiB/GPU recovered**). Phase decode target T=1 already had the
  256-slot size; decode memory is unchanged. Build/test pending.

## 5. Q8_0 WMMA attention prototype (implemented, validation pending)

Source: `nc_kernels.cu`, `hip/nc_sparse_attention_test.cpp`.

- `k_mqa_attn_wmma_bf16<PAIRS,HILO,Q8>` gained Q8_0 K/V loading/dequantization
  directly into BF16 registers (`nc_q8x8_to_bf16_u4`), avoiding a second BF16
  KV cache. Dispatch enables Q8_0 for T>=16 on native gfx1100 WMMA path;
  scalar Q8 remains decode path and reference. Unit Q8 sparse parity test and
  build pending.

## 6. Build/test and memory verification

- `nc_sparse_attention_test`: PASS including Q8 sparse WMMA parity
  (`q8_wmma_sparse`, maxabs 0.0004883, meanabs 1.857e-05, nondet 0) and
  indexer exact shapes (all KPG bit_mismatches=0, Q2/H4 0).
- Full CTest: **12/12 passed** (`results-opt/phase10/ctest1.log`).
- Memory reduction confirmed on full model: BF16 C Hamburg load log
  `kv+scratch=2.62 GiB/GPU` (was 2.68); Q8_0 load log `2.52 GiB/GPU`.
  `memcheck_c` strict Hamburg passed (`34236`); ITL p50 6.915 ms, p95
  7.328 ms, p99 14.747 ms (one outlier; max 34.7 ms), steady 136.25 tok/s
  over 74 steps, prefill 5.079 s (4781.61 tok/s), transition 110.749 ms.
- Q8 scalar full-model single run (`q8check_c`): strict Hamburg passed
  (`34236`); prefill **6.456 s (Q8 slow vs 5.079 s BF16)**; steady ITL p50
  6.986 ms/p95 7.266 ms/p99 11.591 ms, 138.63 tok/s over 68 steps (decode
  roughly equal within run-to-run drift); allocation saves ~120 MiB KV
  theoretical / 0.10 GiB logged. BF16 remains preferred where it fits;
  Q8 is a memory option with documented prefill cost until better Q8
  attention path exists.

## 7. Q8_0 WMMA attention prototype: implemented, rejected as default

Source: `k_mqa_attn_wmma_bf16<PAIRS,HILO,Q8>`, `nc_q8x8_to_bf16_u4`.
- Q8 K/V loaded and dequantized locally to BF16 WMMA operands, no second
  BF16 cache. Correctness test passes (maxabs 0.0004883, meanabs 1.857e-5,
  nondet0).
- Isolated T64 topk2048 single GPU: scalar BF16 1.009 ms, WMMA BF16
  0.217 ms, scalar Q8 1.101 ms, **WMMA Q8 1.507 ms**. Software dequant/
  conversion overhead dominates; Q8 WMMA is ~37% slower than scalar Q8.
- Kept behind opt-in `STRATA_NC_ATTN_WMMA_Q8=1`; default `--kv q8_0` uses
  the faster scalar path. This is a negative result with a preserved kernel
  for future conversion optimization.

## 7b. Long-context teacher-forced captures complete

- New tool `tools/phase10/longctx_teacher10.py`; workdir
  `results-opt/phase10/longctx_num2`; 4 deterministic prompts totaling
  [8193,16385,24299,32752] tokens with prefixes [8176,16368,24272,32720],
  89 forced positions near 8K/16K/24K/32K boundaries (chunk4096,
  phase-resident spill40/stage12, ctx32768). Captures: p9_A, p10_A, p9_C,
  p10_C, p10_C_q8.
- Phase10 A == frozen Phase9 A: top1/5/10 100%, KL/abs/CE/perplexity delta
  exactly0.0. Phase10 C == frozen Phase9 C: same bitwise exact.
- Phase10 A vs C: top1 100%, KL sym mean0.004998 p99 0.123705 max0.177884,
  abs mean0.2817 max9.221, CE -0.008594, ppl2.235968->2.216835.
- Phase10 C BF16 vs Q8: top1 100%, KL BF16->Q8 mean0.002842 p95 0.005910
  p99 0.072455 max0.130713, Q8->BF16 mean0.002548 max0.089550, sym mean
  0.005390 max0.220264, abs mean0.3047 max7.745, CE +0.001604, ppl
  2.216835->2.220394. Reports in same dir.

## 7c. Final Hamburg strict matrix (3 alternating pairs, high reasoning gen256)

Artifacts `results-opt/phase10/final_hamburg/`; final binary SHA-256 recorded
in results. All 12 runs strict `34236`, reasoning completed, truncation0:
- A BF16: prefill median **4336.90 tok/s / 5.600 s**, transition110.195 ms,
  steady median132.89 tok/s, ITL p50/p95/p99 7.278/7.762/10.961 ms.
- A Q8_0: prefill3670.71 tok/s /6.616 s, transition114.128 ms, steady132.98,
  ITL 7.272/7.666/11.958 ms; strict same hash across3 runs, different from
  BF16 reasoning stream hash.
- C BF16: prefill **4793.13 tok/s /5.067 s**, transition111.115 ms, steady
  median136.24, ITL p50/p95/p99 6.915/7.362/14.759 ms (one scheduling
  outlier; p50 ~144.6 tok/s instantaneous).
- C Q8_0: prefill3759.81 tok/s /6.460 s, transition113.291 ms, steady
  median138.77, ITL 6.988/7.263/11.636 ms.
A/C BF16 output hashes match frozen Phase9; performance within run range;
Q8 prefill slower (scalar attention), decode p50 ~1% slower/equal.

## 7d. Raw decode, client TTFT, retrieval and capacity (final runs)

- Raw decode resident chunk192/spill0: C BF16 3 pairs raw64/256/1024 median
  **179.19/180.07/178.93 tok/s** (CLI179.10/179.99/178.85; ITL p50 raw256
  5.547ms); A BF16 one pair raw256/1024 169.87/168.55; C Q8 raw64/256/1024
  179.00/179.56/178.70; A Q8 raw256 169.30. Target raw190+ not reached.
- Client HTTP/SSE TTFT (`client_ttft/`): A BF16 none5.678s; C BF16 none
  5.146s cold, same-prompt warm119.8ms; C BF16 low first content5.290s
  (completed34236,40 events); C Q8 none6.535s.
- Persistent HTTP retrieval (`retrieval_http/all_c_bf16`, C BF16 high gen256):
  **106/109 HTTP200 strict completed-final exact**, 106/106 valid; 3 requests
  HTTP400 prompt exceeds32768 ctx due approximate char-budget generator
  (sensor L24000 P95, source_code L32000 P75, sensor L32000 P25), not model
  errors. All10 families, lengths512–32000, placements5–95%; Hamburg34236.
  Median client TTFT by length: 5120.411s,10240.498,20480.673,40960.903,
  81921.538,163842.917,240004.236,320005.723 s.
- Capacity real retrieval profile C phase chunk4096/spill40/stage12:
  64K BF16 prompt64,886 tokens exact `83093` (prefill15.566s/4168.4 tok/s,
  clientTTFT15.718s, kv+scratch1.85GiB, EP19.87GiB); 64K Q8 prompt51,910
  exact (15.102s/3437.3); 128K Q8 ctx131072 prompt**125,667** tokens+70
  completion exact `83093` (prefill42.573s/2951.8 tok/s, clientTTFT42.740s,
  kv+scratch2.10GiB). Max practically verified: 125,667 tokens Q8/128K
  config, 64,886 tokens BF16/64K config. Near-limit tests confirm real depth,
  not allocation-only claim.

## 7e. 890-position numerical suite re-run (final binary)

`tools/phase10/run_phase10_numerics.sh` against frozen Phase9 ref, chunk4096,
phase-resident spill40/stage12, `--skip-generation --no-reference-repeat`:
- A: 890 positions, top1/top5/top10 100%, KL sym mean/max0.0, abs max0.0,
  CE delta0.0, ppl delta0.0 (`numerics_A.json`).
- C (WMMA hi+lo+W2 col+BF16 W1): same 890/890, all deltas exactly0.0
  (`numerics_C.json`).
Together with 89 long-context checkpoints (8K–32K) Phase10 exact A/C paths
are bitwise unchanged from frozen Phase9.

## 7f. Krater six-write, final CTest and hardware state

- Krater local probe `write` on final C env (temp1.0/top_p0.95/seed42,
  resident chunk192/spill0, reasoning low, fresh process/task): all6 rc0;
  decode165.81–168.37 tok/s (mean167.4/median167.6), wall29.28–31.83s includes
  ~28.4s load; max RSS6.045GiB, VRAM peak23.957GiB. Not semantic strict
  checker for creative outputs. Artifacts `krater_probe/results_write.json`.
- Final full rebuild + CTest: **12/12 passed** (`ctest_final.log`). Final
  binary SHA-256 `456c935ccdfbd662b5868f03a132ba711504e4ff4ddf9d50c0bb93a8e015f0cc`.
- Final hardware snapshot (`final_hardware_state.txt`): disk241GiB free, RAM
  125GiB total/117GiB available, both RX7900XTX present, idle30–47°C edge,
  37–55°C junction,47–68°C memory, power16/36W, no listening production
  services, journal since02:09Z zero GPUVM/fault/reset/timeout/AER. Stray
  diagnostic grep from an earlier malformed shell command was cleaned up.
  No GPU incident occurred in Phase10.
- All deliverables (15 docs listed in task + README) created/updated; tools
  phase10 include bench_phase10, bench_client_ttft, retrieval_http10,
  longctx_teacher10, run_longctx_captures, run_phase10_numerics,
  run_phase10_final, collect_final_state.
- Remaining after Phase10: only documented stretch limitations and Phase11
  MTP/EAGLE-3 work. Commits `0509346a` (engine/tools) and `ce5d8c5b` (docs)
  pushed to `fork/perf/nemochonk-phase`; local/server source synchronized.

## 8. Immediate next steps

1. Finish long-context teacher-forced captures 8K/16K/24K/32K (Phase9 A/C vs
   Phase10 A/C, C vs Q8) and analyze.
2. Benchmark raw decode A/C BF16/Q8, Hamburg A/C BF16/Q8 (alternating pairs),
   long-context decode with new timing, HTTP client TTFT, retrieval matrix,
   capacity 64K, Krater comparison tasks, hardware/fault state.
3. Finalize all Phase10 docs, update README/inventory/matrix, commit/push,
   verify local/server sync and report in Russian; Phase11 next.
