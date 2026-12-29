# NemoChonk RDNA3 optimization inventory

Status of Krater-reference ideas and Strata-specific work on `perf/nemochonk-phase`.
Hardware: 2x Radeon RX 7900 XTX (gfx1100), ROCm 7.17, TP=2/EP=2, BF16 KV,
MTP/CUDA graphs off. Original GGUF files are read-only.

## Implemented before Phase 2 (preserved)

- gfx1100 BF16 WMMA MXFP4 expert prefill with XOR-8 LDS staging (`f686b994`).
- Signed-INT4 x INT8 WMMA dense prefill with 64x64 LDS tiles (`915da6b4`).
- Exact FP32 GDP WY workspace reuse over routed-expert scratch (`84bc3cbe`).
- Shape-specific cuBLAS WY warmup at load (`329a550e`).
- Krater adaptive expert placement, parallel expert reload, coalesced transfers,
  dynamic TP2 all-reduce staging, fused producer all-reduce, experimental paged
  host KV and compact INT8 indexer (earlier commits on the branch).

## Implemented in Phase 2

- Teacher-forced numerical regression CLI modes (`--teacher-force-file`,
  `--prefill-prefix`, `--batch-generate-file`) and reusable
  `tools/numerical_suite.py`: 890 positions, six prompts (English, Russian,
  programming, mathematics, structured data, long context), top-1/5/10,
  KL in both directions, logit errors, cross-entropy/perplexity, greedy and
  same-seed sampled continuations, reference-repeat noise.
- Bounded, reusable on-load quantization staging (<=64 MiB instead of up to
  768 MiB temporary BF16 for the vocabulary shard), released before the expert
  pools are allocated.
- Reliable CLI fallback to chunk 128 or 64 on cudaMalloc OOM; expert pools are
  never partially committed to production state.
- Q4 GEMV decode tile change: 32 warps (1024 threads) per CTA for M=1 when
  N>2048 (and for the M=1 producer-AR / FP32 head paths), keeping the exact
  per-row dp4a and FP32 scale accumulation order. Measured raw256 ~159 ->
  ~166 tok/s (+4.3%).

## Implemented in Phase 3

- **Default auto-load fix** (`5dde0bd1`): no-`--chunk` auto heuristic chose
  Tmax=1024 on tight 2x24 GiB (allow_1024 without headroom), OOM at816 MiB
  slab, then fallback retries in-process also failed (WALL102.59 s rc1).
  Require headroom>=1GiB for1024 and choose192 directly for tight multi-GPU.
  Verified default no-chunk: loaded192 in26.34 s (WALL27.60 s), raw128
  171.11 tok/s, no OOM. Startup fix only, no math change.
- **Round-14 resident chunk256 re-measurement**: explicit `--chunk 256`
  loaded cleanly three consecutive times in the current runtime state
  (26.38/26.26 s load), prefill 2066.02/2034.28 tok/s at 1K/4K (single run)
  vs chunk192 1730/1715 = +19.4%/+18.6%; raw128 decode 171.13 tok/s equal.
  Earlier chunk256 OOMs on same server/binary confirm VRAM-state sensitivity
  at ~22.39 GiB free; auto stays on reliable192, explicit256 optional when
  measured stable.
- **OOM fallback hardening** (`6e7e3620`): after `eng.unload()` reset HIP
  device contexts via `hipDeviceReset()` before retry, and explicit oversized
  fallback skips borderline192 to {128,64}. Verified `--chunk 384`: first
  OOM on816 MiB, reset, chunk128 loaded25.53 s, WALL52.36 s rc0 (previously
  fallback chain could fail even at64). Auto path unchanged.
- **TP2 large all-reduce race fix** (`988725e3`): per-rank copy-done events;
  add stream waits on peer copy-done before overwriting either source. Removed
  the source-overwrite race hidden by validation host sync. Independent
  `STRATA_NC_AR_SYNC=1` diagnostic and `nc_tp_ar_stress` GPU test (`bad=0`).
- **Independent deterministic W2 diagnostic** (`13cafa6a`):
  `STRATA_NC_DET_W2=1` orders T1 routed W2 accumulation via per-task FP32
  partials (~30 KiB scratch/GPU), separate from deterministic-validation and
  AR sync switches. With fixed AR: default self-repeat KL mean 4.6e-4,
  top-1 99.78–99.89%; with DET_W2 two independent 890-position runs are
  bit-identical (KL 0, max abs diff 0). First default top-1 flip: structured
  prompt position 360; remaining noise isolated to W2 atomic order.
- **First divergent layer/token measured** (round 10, env
  `STRATA_NC_T1_TAP[_AT|_ALL]` in `nc_engine_tp.inc`): two default raw64
  runs, 63 T1 steps x40 layers; steps0..38 identical; first diff step39
  (0-based), layer24 (ffn=2 MoE, mixer=0 GDP), 2106/9216 floats,
  maxabs0.0342941, rms0.00134023, layers0..23 identical at step39 (same
  input token). Step50 large layer0 diffs are downstream greedy-token
  divergence. Default off, raw128 170.94 tok/s unchanged within noise.
- **Critical-path and communication profile** (`13cafa6a`,
  `tools/analyze_decode_profile.py`): current raw64 trace, per-agent union
  busy/overlap/gaps and kernel categories; isolated mapped-host, peer-DMA,
  direct peer-read and Q4 AR microbenchmarks. Mapped-host fast AR 13.45 us
  (6 KiB), direct peer read 8.58 us; peer-DMA+add 32.86 us. No engine
  communication redesign merged.
- **VRAM/staging improvement** (`de47afec`): resident chunk 192 loads cleanly
  (post-scratch free 22.39/22.38 GiB, expert pool 22.31 GiB/GPU), prefill
  1730/1715 tok/s 1K/4K vs 1528/1485 at chunk 128; raw256 decode median
  165.79 vs 165.75 tok/s in 3 alternating pairs (neutral +0.02%). Fallback ladder now 192 -> 128 -> 64. Minimal cold
  spill 16/stage 10 with mixed profile frees ~535 MiB/GPU and enables chunk
  256 (prefill 1861/1897 tok/s), chunk384 (2279/2493 tok/s) and chunk512
  (2683/2746 tok/s) at chunk192 decode cost 153.47 vs 165.86 raw256 (decode
  measured at chunk128 with spill, not re-measured at 384/512). Adaptive
  recipe is env-selected; no silent precision/context reduction.
- **Fused M=1 Q4 activation prep** (`25438c96` BF16 output; `a6159dd1` float
  output extension): `k_q4_gemv_256_prep<NW,OutT,FusedAr>` quantizes BF16
  activation into dynamic shared memory inside each GEMV CTA with the exact
  `quant128_warp<false>`, removing separate `k_s8k_act_prep` launches for
  plain, FusedAr and float-output M=1 projections (router gate + LM head).
  Bit-identical on 890 positions under `STRATA_NC_DET_W2=1` (KL 0, max abs
  0), re-verified after the float extension. BF16-only raw256 3 alternating
  pairs median 165.67 -> 168.89 tok/s (+1.94%); combined BF16+float 3 pairs
  median 165.74 -> 170.90 tok/s (+3.11%, all pairs +3.06..+3.30%).
  `STRATA_NC_Q4_FUSED_PREP=0` restores old path. Prefill untouched. Post-BF16
  profile (`decode_profile_p4.json`): Agent 1 busy 352.10 ms vs 387.17 ms,
  remaining 12.26 ms both-agent act_prep was float output, now fused.
  Chat1032+256 single final run at chunk192: prefill 1825.16 tok/s (0.565 s),
  decode 167.41 tok/s (1.523 s); Phase2 chunk128 ~1542/163.35, ~6.6% lower
  total request latency from these components (single run, not A/B).
- **Krater methodology/source comparison**: author 4,610 tok/s prompt is
  single-card Windows hybrid CPU/GPU Mistral at ~25K via streamed bench.py
  read task; 160 tok/s generation includes MTP/EAGLE-3. Round-9 local probe
  (`tools/krater_local_probe.py`, exact six write prompts + Hamburg read
  fixture, CLI timers, MTP off): six-task write average 2,394 tokens / 14.930 s
  =160.35 tok/s (tasks 157.86–161.22); read 24,287 tokens prefill 10.218 s =
  2,376.80 tok/s, TTFT10.218 s, code found, decode121.85 tok/s. Author
  prefill gap 1.94x, TTFT1.93x slower locally; engines/OS/model variant differ,
  measured on same prompt construction. Column-major Krater W2 source
  analysed (768x4096, 128x32 cells, 2176 B, 32 waves, sudot4, zero-column
  mask); migration open.
- **Direct peer multi-CTA producer test** (`nc_tp_peer_bench`): 96 CTA ring
  epilogue 17.9–20.0 us vs mapped host 13.45 us; rejected producer-side
  replacement. Single-CTA peer read 8.58 us remains candidate for future
  publish-only + consumer-fused reduction.

## Rejected in Phase 3 (measured)

- **Fused wide-RMSNorm + first Q4 dense projection**
  (`k_q4_gemv_256_wideprep`, round 3): every CTA redundantly ran the two-pass
  3-stream norm over 36 KiB; raw256 single 169.45 tok/s vs 170.60 baseline
  single / 170.90 median with it off (~0.7% slower). Fully reverted, no env
  switch shipped. Needs cross-CTA sharing/new hypothesis before retry.
- **Column-major W2 prototype** (rounds 5–6, `nc_w2_col_bench`, 5 local
  active experts/rank): naive scalar column is 10–27x slower (131.7 us vs row
  19.64 at75% zeros). Krater-style optimized prototype (32 waves/CTA,
  Q8_0 activation cells, packed `sudot4`, `ldexpf` E8M0) gives 19.39/18.27/
  15.47/11.94/10.68 us vs row 19.75/19.62/19.68/19.64/19.67 at 0/25/50/75/90%
  exact zeros = 1.02/1.07/1.27/1.65/1.84x. Krater notes squared ReLU leaves
  ~1/6 values, so isolated potential ~1.65–1.84x on W2 (~5–7% decode busy),
  but Q8_0 math has 0.3–0.5% RMS error on synthetic dot and requires full
  model validation + all-consumer migration + real sparsity capture. No
  production code changed; single-expert-per-CTA prototype occupancy low.
- **Real ReLU2 sparsity measurement** (`74225d5a`, env
  `STRATA_NC_MOE_ZERO_STATS=1`): T1 W2 inputs, local routed tasks only,
  raw128 chunk192: 72,900,608 values, 91.333% exact BF16 zeros; 2,278,144
  blocks32, 13.98% all-zero. Diagnostic has one extra counting kernel only
  when enabled; default unchanged. Confirms column-major W2 high-end payoff
  (~1.84x isolated at 90% synthetic zeros); migration still open.
- **Row-major Q8+sudot4 W2 benchmark** (`k_w2_row_q8`): same Q8 RMS as
  `col_opt`, no layout change; 17.15/16.21/18.13/18.14/18.15 us vs BF16 row
  19.76/19.66/19.71/19.72/19.71 = only 1.09–1.21x (1.09x at 91% zeros).
  Not integrated: numerics change for ~0.9% decode at best; column zero-skip
  is the real lever.
- **Direct peer multi-CTA producer epilogue**: 96-CTA ring 17.9–20.0 us vs
  mapped-host 13.45 us; not integrated. Single-CTA peer read 8.58 us stays a
  candidate for publish-only producer + consumer fusion.
- **Q4 plain activation `__ldg`** (round 23): single raw256 173.01 tok/s vs
  fused baseline median173.10 (neutral, within noise); reverted, no change.
  Q4 plain micro-load change not a lever.
- **CUDA/HIP graph replay** (round 12): `--cuda-graph 1` raw256 chunk192
  142.38 tok/s vs ~170.9 with graphs off (-17%); keep graph off, no change.
- **Router top-k width variants** (round 4): existing warp opt-in 168.75
  tok/s raw256 vs 170.60 baseline single; new 64/128/512-thread block
  templates 170.31/170.08/170.07 vs 256-thread 170.60. No gain, reverted.
- **Selective dense replication** analysed and deferred: K-sharded output
  projection replication replaces one 6 KiB reduce with a smaller input
  all-gather, same sync count; full dense FFN replication only removes 4 of
  72 reductions for ~19 MiB/GPU extra and doubled dense compute.

## Final regression gate (round 17)

- Final binary tree `b6c3831d`: ctest 4/4 passed; default no-`--chunk` auto
  load chunk192 in 26.40 s, raw128 170.89 tok/s, WALL27.63 s, no OOM; final
  theoretical deterministic suite `STRATA_NC_DET_W2=1` on 890 positions
  final-vs-itself: KL0.0, max abs0.0, top1/5/10 1.0, CE/perplexity equal
  (`results-opt/phase3/final_detw2_self.json`). Production defaults unchanged
  by rejected experiments.

- **Fused T1 mixer `wide_write` + FFN input norm** (`39d307db`,
  `nc_wide_write_read_norm` / `k_wide_write_read_norm_v4`): for T1 fused-AR
  dense/MoE blocks (R=3,H<=6144), one 256-thread CTA updates the three FP32
  wide streams exactly like `k_wide_write_v4`, writes them back, and computes
  the following `wide_read_rmsnorm_v4` mix/sumsq/reduction/optional S8K act
  image in registers with identical arithmetic/reduction order. Removes one
  launch + one 36 KiB stream reread per block (40 blocks/token).
  `STRATA_NC_WIDE_FUSE_WR=0` restores old path (default on).
  Validation: `STRATA_NC_DET_W2=1` off-vs-on 890 positions bit-identical
  (KL0, maxabs0, top1/5/10 1.0); ctest4/4. Raw256 chunk192 alternating 3
  pairs: off 170.89/170.47/170.77 (median170.77) vs on
  173.06/173.10/173.15 (median173.10) => **+1.36%** (+2.33 tok/s), every on
  run faster than every off run. No accuracy change. Chat1032+256 single run:
  prefill1825.77 tok/s, decode170.15 tok/s (+1.64% vs prior167.41).
  Round-21 fused-ON self-repeat `DET_W2=1` 890 positions deterministic
  (KL0,maxabs0; `fused_self_detw2.json`).

- Final profile after both fused kernels (round 22):
  `results-opt/phase3/decode_profile_final_fused.json`; profiled window
  527.54 ms/63 (inflated vs ~374 ms unprofiled), Agent1 union busy405.25 ms
  (76.8%), Agent2 328.03 ms(62.2%). Both-agent category sums: Q4 fused-AR
  270.15, Q4 plain245.43, wide110.77, W2 76.07, W1 56.24, GDP40.96, router
  36.07, attention25.78, misc20.66 ms. Fused write+norm2014 calls avg
  9.56/9.70 us; old write_v4 still2517 calls. Profiler per-kernel asymmetry
  noted; wall claims from unprofiled A/B only.

## Partially implemented / experimental

- Paged host KV and compact INT8 indexer are implemented and unit-tested but
  not validated on real 64K/128K retrieval; BF16 KV resident capacity remains
  the production default.
- EAGLE-3/MTP draft path stays experimental and disabled. Round-11 measured
  with `NemoChonk-MTP-EAGLE3-v10.gguf`: resident OOM (extra 816 MiB slab;
  dense1.37 GiB), spill16 still OOM, only spill40 loads (EP20.49 GiB,31.08s).
  Same spill40 MTP-off raw64 159.74 tok/s. MTP depth3 adaptive: 96.59 tok/s,
  11/61=18.0% accepted,1.21 tok/step (-39.5%); fixed depth1:99.33 tok/s,
  11/52=21.2%,1.21 tok/step (-37.8%). Overhead dominates; remains off.
- Expert column-major down projection was investigated in detail but not
  enabled: W2 in the existing pool is consumed by seven kernels (batched,
  grouped scalar, grouped small, direct M=1/2..6, WMMA prefill and MTP) and
  the model leaves no VRAM for a second layout. A safe migration needs all
  consumers adapted to the same striped 128-row/32-column cell format at once;
  putting it only in T1 decode would break prefill. This remains the highest
  value Phase 3 layout project.

## Benchmark and rejected in Phase 2

- Q4 GEMV NW16 (512 threads) raw256: ~163.4 tok/s, +2.7% over baseline.
- Q4 GEMV NW32 (1024 threads): ~165.9-166.2 tok/s; adopted for M=1.
- NW4 and NW8: slower (~150 and ~158 tok/s).
- `__launch_bounds__(...,3)` for NW16: no gain (~162.9 vs ~163.4).
- Software prefetch of next Q4 weight/scale chunk: slower (~161.0).
- Shared-memory activation staging for Q4 GEMV: slower (~157.0); L1 already
  serves the 3 KiB activation image and the barrier cost dominated.
- Coalescing small device allocations into 32 MiB arena slabs: reduced
  pre-scratch free VRAM by ~60-80 MiB because slab tail waste exceeded the
  allocation metadata savings; reverted.
- HIP all-reduce polling changes (removing per-iteration system fence and
  adding nanosleep / removing the redundant store fence): neutral within
  ~163.3-163.8 tok/s; reverted to keep the validated path.
- Larger resident chunk 256/384/512: cudaMalloc OOM on one rank at the 816 MiB
  expert pool allocation with the full 22.31 GiB/GPU expert set; the reference
  binary failed the same allocation today, and automatic fallback to 128 works.
  The 256-512 MiB headroom target cannot be met by scratch aliasing alone: the
  app's live dense+scratch+KV is already ~1.2-1.3 GiB/GPU and ROCm
  code/page-table/runtime overhead accounts for the remaining gap. This is
  recorded as a hard capacity limit, not a throughput/precision trade.

## Remaining Krater ideas

- Column-major expert W2 with exact zero-column skipping (must migrate every
  W2 consumer, including WMMA prefill and phase reload, together).
- WMMA sparse attention/indexer for 64K+ contexts and real retrieval tests.
- Fused producer/consumer cross-rank reductions beyond the existing fused
  producer epilogue: direct peer-VRAM reads measured at 8.58 us vs 13.45 us
  mapped host for 6 KiB; consumer fusion with partial rings is the next
  proposed change, not integrated. Selective dense replication was analysed
  and deferred (does not cut sync count without doubling compute and VRAM).
- Chunk 192 resident is the measured default sweet spot today (prefill +13%
  vs 128, decode unchanged); chunk 256 resident still hits the 816 MiB slab
  OOM. Spill16/stage10 enables 256 with ~22% prefill gain but ~7.5% decode
  loss; choose per request mix, do not silently enable.
- Still open: production column-major W2 migration/optimized multi-expert
  kernel, native gfx1100 layouts beyond current WMMA. Done: Krater six-task/
  25K probe measured; single-GPU TP1 hybrid raw64 measured 78.88 tok/s
  (41.4% VRAM expert slots, 85.6% hits, host experts44.62GiB; TP2 ~170.9 =
  2.17x); first hidden divergence measured raw64 step39 layer24 MoE.
- Additional grouped-GEMM tile scheduling for uneven expert distributions.
- AVX-512 CPU experts are not prioritized: GPU-side profiled expert kernels
  account for a small fraction of decode and no CPU expert execution is active
  in the resident path.
- Windows-specific fixes are out of scope for the Linux server.

## Implemented and validated in Phase 4

Full report: [PHASE4.md](PHASE4.md); trace breakdown:
[PREFILL_BOTTLENECK_ANALYSIS.md](PREFILL_BOTTLENECK_ANALYSIS.md); source matrix:
[KRATER_OPTIMIZATION_MATRIX.md](KRATER_OPTIMIZATION_MATRIX.md).

- **Warp-private, order-preserving W2 prefill** (`2067d782`, fence fix
  `afa811e3`, default `27ade982`): each of four warps owns 16 output rows with
  private XOR-8 LDS staging and explicit block memory fence plus warp sync.
  Removes CTA-wide K-loop barriers that made generic W2 3.1-3.2x slower than
  equal-work W1. Isolated W2 1,600 ->926 us/call (1.73x); 1K trace raw kernel
  sum per GPU 418.05 ->338.83 ms. Default-on gfx1100; opt-out
  `STRATA_NC_W2_WARP_PRIVATE=0`.
- **Deterministic private W2 prefill combine** (`f7c07a2b`, default `27ade982`):
  weighted per-task FP32 rows in unused tail of `d_moe_inter`, inverse token/task
  slots, fixed-order `k_mxfp4_w2_partial_reduce`. 890 positions bit-identical vs
  generic private reference (top-1/5/10=1.0, KL=0, max abs=0); repeated runs
  deterministic. Cost ~0.5% vs atomic. `STRATA_NC_PREFILL_W2_PARTIALS=0` opt-out.
- **Dense Q4 MT=2 default** (`272056d9`, default/cleanup `27ade982`): lower
  VGPR152/LDS vs MT4 VGPR200, ~+1.3-1.6% resident prefill; exact integer math
  order unchanged. Selector `STRATA_NC_Q4_MT=1|2|4`.
- **Three alternating A/B resident pairs vs frozen `2744be6a`** chunk256:
  1K 2,077.17 ->2,506.21 tok/s (+20.65%); 4K 2,032.09 ->2,468.81 (+21.49%);
  8K 1,983.22 ->2,398.65 (+20.95%). Candidate decode raw256 ~172.5 vs ref173.03
  (noise), raw1024 170.62, chat256 prefill2,240.01 (+~22.7% vs Phase3 chat) /
  decode168.87 tok/s.
- **Phase long prompts** candidate 16K/28.65K/32.7K medians 3,014.65/2,944.37/
  2,930.07 tok/s vs same-session ref 2,978.66/2,856.26/2,826.77 (+1.2/+3.1/
  +3.7%, candidate twice/ref once scouting, not 3 pairs).
- **Experimental selectable K-sliced W2** (`b5a0df8f`):
  `STRATA_NC_W2_SLICED=1` ~2,638-2,642 tok/s at1K (final-selector smoke 2,654.64 single run), but not bit-exact vs old
  order (top1 0.997753, KL mean0.00173/0.00181; top5 overlap0.891). Opt-in only,
  not production default, not claimed parity. `nc_w2_prefill_test` (`07580f0a`)
  added analytic GPU regression; ctest5/5 pass. Final report documents rejected
  atomic-only generic, Q4 W8, W1 private, GDP one-row/warp and forced WY.

## Phase 5 (implemented experimental; see PHASE5.md / LONG_PREFILL_PROFILE.md)

- **Native FP16 WMMA expert kernels** (`6f5d4aa8`): Krater d0ad0d8-style
  128x128 tile and equivalent tile64, OCP MXFP4 bit-permute unpack, scale16
  folded FP16 operands, FP32 accumulation, fused clamped-ReLU2, BF16 or FP16
  intermediate in existing `d_moe_inter` (no extra permanent pool), selectors
  above; deterministic W2 partial task rows/preserve combine. New CTest
  `nc_fp16_prefill_test` passes all five modes (100 tokens x768, deterministic);
  `nc_expert_prefill_bench` provides W1/W2 shape-scenario microbenchmark
  (tile128 ~75-77 TFLOPS at 128-token groups vs ~43-47 BF16; loses at small
  groups). Real Hamburg greedy: tile128 mode3 3,263 tok/s (+7.3%); mode4
  unrounded tile128 rejected on retrieval/output.
- **Phase 4 warp-private W2 OOB fix**: MT>1 activation staging corrected with
  one CTA shared activation tile (LDS 26,112B at MT8) while MT1 retains original
  private staging; frozen `ref-fdce685c` remains reference artifact.
- **Real long-prompt profiling** (both GPUs, rocprofv3) supersedes 1K
  extrapolation: fastest valid chunk4096/spill40/stage12 =3,042 tok/s, 8.745s
  profiled window, 5.41s kernel union/GPU, 1.45-1.97s exposed copy/GPU, 14-22%
  residual idle; dense Q4 (1.23s/GPU), sparse indexer/topk/sort (~1.04s),
  attention0.63s, experts1.12s, GDP0.53s, norm/hipblas/copy major. Full final
  A/B matrix and long-prefill numeric suite remain pending; see PHASE5.md.

## Phase 6 (implemented, validated; see PHASE6.md / PHASE6_PROGRESS.md)

- **GPU-resident MoE routing plan** (`nc_moe_plan_*`): local-expert histogram,
  prefix, chunk-histogram stable counting scatter, deterministic compact
  per-category descriptors/tasks, parallel token→task mapper; runs on dedicated
  plan stream overlapping attention/shared FFN for T≥1024; legacy CPU plan
  selected by `STRATA_NC_GPU_PLAN=0` and used below threshold. `nc_moe_plan_test`
  verifies bitwise equality with CPU plan (11 scenarios incl. spill batches).
- **Adaptive per-group dispatch**: BF16 MT1≤16, MT4 17–64, MT8 65–128 (W2 MT8
  ≤16), FP16 tile128 mode3 per-group threshold; opt-out
  `STRATA_NC_ADAPTIVE_DISPATCH=0`. `nc_adaptive_dispatch_test` proves bitwise
  parity vs rank-wide MT8. Hamburg padding efficiency 81.77% vs ~52.9% MT8.
- **Prefill stage cache/slot remap** with safe invalidation; modest measured
  transfer saving (0.55%, 190.5 MB on Hamburg because spilled set varies by
  chunk). Plan scratch allocated after pools/lazy stream, freed during decode
  and restored safely on reverse phase transition (~0.7 MiB chunk4096).
- **Final measured**: BF16 Hamburg 3-pair median 2990.33→3485.58 tok/s (+16.6%),
  8.122→6.968 s (−14.2%); mode3 +12.4%; chunk8192 +30.8%; phase16K/28.65K/32.7K
  3785.96/3604.23/3527.39 tok/s; resident1K/4K/8K preserved ±0.3%; raw
  256/1024 171.57/169.86, chat prefill2231.58/decode167.80. CTest 8/8.
- **Correctness gap recorded**: frozen baseline long-chunk greedy retrieval is
  nondeterministic (same binary/config false on repeat); teacher captures show
  failed c2048/mode4 close to baseline on synthetic prompt, within comparable
  drift on real prompt. No memory-corruption evidence; mode4 stays rejected.
- **Remaining**: deterministic long-chunk prefill, dense Q4/attention/sparse
  indexer/GDP/W2 bottlenecks; TP2 all-reduce race fix preserved (raw~139 ms in
  final trace); phase transition overhead +~70 ms candidate; Phase 7 should
  target determinism, dense/attention/indexer kernels and better spill cache.

## Phase 7 (implemented, validated; see PHASE7.md / PHASE7_PROGRESS.md)

- **Correctness (`3ef7b6a5`)**: fixed resident/first-spill `token_task_ids`
  overwrite by reserving slot 2 for resident (host + device), kept spill
  double buffers 0/1; made deterministic T=1 W2 partial accumulation default.
  Frozen corrected Phase 7 reference:
  `results-opt/phase7/ref-phase7-3ef7b6a5`, SHA-256
  `f0d6610a8f44a455e43263dff699cce2c7b993eb2e62653cf32a58d000e78412`.
  Hamburg high/low greedy return strict `34236`; llama.cpp b13445 oracle
  returns `34236` on the same 24,287-token chat prompt (short-chat 22 tokens
  and response opening match). Repeated 890-position teacher-forced suite is
  bitwise identical (100% top-1/5/10, KL 0).
- **Retrieval suite**: `tools/phase7/retrieval_suite.py` with 10 families,
  fixed seeds/SHA-256 prompt hashes, lengths 512..32000, placements 5/25/50/
  75/95%, strict exact-match + present/echo/invalid/empty/repeat metrics and
  staged 12-case run.
- **Indexer**: exact-arithmetic 64-key/256-thread BF16 scorer with Q reuse;
  old 8-key/128-thread scorer selectable via `STRATA_NC_IDX_REF=1`.
  Standalone test shows exact selected indices vs CPU double reference
  (N=4008, T=8, topk=2048).
- **Top-k/sort**: causal padding rewritten in final sorted layout and the
  redundant 2048-key prefill bitonic sort skipped; bitwise first-token parity;
  `STRATA_NC_TOPK_KEEP_SORT=1` restores old pass for ablation.
- **RDNA3 WMMA attention**: `k_mqa_attn_wmma_bf16<2>` adapted from Krater
  `sdsa_attend_mx.cuh` for 8 local heads, BF16 KV, FP32 accumulation and hi+lo
  probability residual; opt-in `STRATA_NC_ATTN_WMMA=1` (default remains
  byte-identical scalar). Isolated microbench 4.5x faster than scalar
  reference; 890-pos hi+lo top-1 99.78%, mean KL 0.00279; retrieval correct.
  Added `nc_sparse_attention_test` to CTest (9/9 total).
- **Phase decode safety (`6fc69442`)**: 256 MiB extension headroom prevents
  intermittent layer-27 `hipMemCreate(ext)` OOM on tight VRAM; 23 extension
  slots with 7 mapped-host fallback at chunk4096; repeated runs pass.
- **Final Hamburg A/B (3 alternating pairs)**: ref median 3470.6 tok/s
  (6.998 s) → combined 3827.2 tok/s (6.346 s), +10.3%; all strict `34236`,
  byte-identical output. Attribution: indexer +0.9%, sort skip +3.5%, WMMA
  +5.6%. Chunk8192 3-pair median 4048.3 vs 3656.9 tok/s (+10.7%), all strict
  `34236`; chunk16384 single run 3989 tok/s (gen64, answer in reasoning).
  Staged retrieval after safety fix: 12/12 strict exact. Profile window
  −8.7%, attention −58%, sort −99.8%. Docs: PHASE7.md,
  PHASE7_PROGRESS.md, LONG_CONTEXT_CORRECTNESS.md,
  SPARSE_ATTENTION_PROFILE.md.

## Phase 8 additions (implementation/validation in progress)

- **Dense Q4 v2**: `k_q4_prefill_wmma_v2` 256-thread rectangular tiles with
  register K-prefetch; bitwise identical to Phase 7; standalone 1.45-2.31x
  faster at M=4096; full-model strict Hamburg 4185.0 tok/s vs Phase 7 WMMA
  3980.0 / scalar 3754.5 tok/s with byte-identical output. Original kernel
  selectable (`STRATA_NC_Q4_TILE=old`); static shape dispatch default.
- **Column-Major W2 path**: `ExpertW2Layout::ColumnCell128x32`, opt-in
  `STRATA_NC_W2_COL=1`, lossless same-size on-load repack, host spill/phase
  copy compatible, column-aware prefill W2 bitwise equal to row-major
  warp-private, T=1 exact-zero column skip kernel over Q8 activation cells
  with deterministic reduction. Full-model strict Hamburg Dense v2 + W2
  column: **4387.7 tok/s** (5.535 s), strict `34236`; +0.0 GiB VRAM/spill;
  load +~1.8 s CPU repack. Opt-in due approximate Q8 decode activation.
- **Validation**: `nc_dense_q4_test` bitwise check; `nc_w2_col_test` layout
  roundtrip, prefill bitwise parity, exact-zero activation; strict benchmark
  parser tests; profiles and standalone benchmark artifacts under
  `results-opt/phase8/`. See PHASE8_PROGRESS.md, DENSE_Q4_PROFILE.md,
  W2_LAYOUT_DESIGN.md and PHASE8.md.

## Phase 9 additions (implemented, validated; final benchmarks captured)

- **IDX_TILE 32→384**: `GpuCtx::IDX_TILE` now groups 384 queries per
  indexer/top-k launch; 48 MiB score scratch at ctx32K (decode shrinks with
  Tmax); WY alias prefers `d_moe_inter`. Top-k raw both GPUs 498.1→159.1 ms
  in c8192 profile at IDX128 checkpoint (−68%); final single run +~20 ms
  wall over IDX128. `nc_topk_test` exact vs CPU/legacy (13 cases).
- **Exact H4/KPG32 indexer**: `k_dsa_indexer_scores_vec_h4` hoists Q FP32
  conversion to registers, loads shared Q once per CTA, 32 keys per 16-lane
  group; bitwise identical scores to old scorer (0 mismatches in
  `nc_sparse_attention_test`). Raw indexer 980.4→583.3 ms at H4/KPG8 in
  chunk8192 profile (−40.5%); KPG32 −~18 ms wall vs KPG8.
- **GDP WY factor<1024>**: 1024-thread CTA on existing 96×96 triangular
  inverse; same arithmetic order, exact suite 0 diff; factor path default
  1024 (512/256 env fallback), raw GDP 1007.5→963.2 ms in profile.
- **Phase-transition stage-slot reuse**: keep verified prefill ring-stage cold
  experts in place, sort remaining spill IDs for contiguous extension DMA,
  skip H2D. Transition260→212–213 ms; reload7.30→4.51 GB (−38%); all
  correctness/strict checks pass.
- **Exact BF16 column W2 T=1**: `k_mxfp4_w2_col_exact_t1_bf16`
  (`STRATA_NC_W2_COL_EXACT=1`) reads lossless column cells, no Q8
  quantisation, same per-block dot and 32-wave reduce tree; bitwise identical
  to row-major deterministic (768/768). Microbench row31.2 / col exact52.3 /
  col Q8~30.3 µs; exact path opt-in (slower).
- **Opt-in approximations**: hi-only WMMA attention (`STRATA_NC_ATTN_HILO=0`)
  and FP16 tile128 expert prefill (`STRATA_NC_PREFILL_KERNEL=fp16_tile128`).
  Defaults keep hi+lo WMMA/BF16 W1 and scalar default. Combined fast config
  validated on 890 positions (top-1 99.4382%, mean KL0.003145, ppl delta
  +0.00606) and strict Hamburg; not production default.
- **Rejected/disabled-by-default**: adaptive hierarchical top-k (exact but
  1.3–1.6× slower isolated; opt-in), Q2 indexer (exact, neutral/slower;
  opt-in), W2 split-K (slower raw decode; opt-in), GDP seq JW4 (neutral;
  opt-in), Dense Q4 dispatch variant (no profile gain; reverted).
- **Validation**: CTest 12/12; exact 890-pos suite bitwise 100% identical;
  W2 layout/prefill/exact decode tests; strict Hamburg; staged retrieval and
  long-context captures tracked in PHASE9_BENCHMARKS.md. See PHASE9.md,
  PHASE9_PROGRESS.md, TOPK_INDEXER_OPTIMIZATION.md, W2_EXACT_DECODE.md,
  PHASE_TRANSITION_PROFILE.md, KRATER_COMPARISON.md.

## Phase 10 status (final base-engine optimization phase)

- **Supported profiles A/C**: `--profile A` exact scalar BF16/row-major W2,
  `--profile C` WMMA hi+lo BF16/column W2, both Dense Q4 WMMA v2 and BF16 W1/KV
  baseline. B/F retired as recommended presets; diagnostic env overrides kept.
- **Per-step instrumentation**: `[nc][timing]` host timestamps/histograms,
  optional `STRATA_NC_TIMING_STEPS=1` per-step lines; phase transition excluded
  from steady ITL; HTTP/SSE client TTFT tool added.
- **Phase transition**: tracked scratch-release polling replaces fixed 100 ms
  sleep; 213 -> ~111 ms (rank free/cold residency/H2D bytes preserved,
  resident_cold38/46, cold_H2D4.202GiB, safety256MiB). First +4MiB polling
  attempt rejected because rank1 reclaimed only0.566GiB and cold residency
  fell to19/46.
- **Exact T=1 indexer dispatch**: H4 scorer templated KPG 2/4/8/16/32 (32..512
  keys/CTA), zero bit mismatch each vs reference; isolated N=9001 T=1 score
  26.10us at512 -> 9.68us at64 (2.69x); full 24K steady +0.55% (143.04 vs
  142.26 tok/s). Default T=1 sparse uses64 keys/CTA; prefill512; verify128.
- **Memory**: compact split-attention scratch for production geometry saves
  62.48 MiB/GPU at prefill (kv+scratch2.68->2.62GiB BF16); Q8 KV2.52GiB.
  Allocation audit in MEMORY_ALLOCATION_AUDIT.md. 256MiB headroom unchanged.
- **Q8_0 KV**: scalar vectorized existing path validated and measured; keeps
  ~equal decode, prefill ~5.079->6.456s, saves120MiB/GPU at32K, strict
  Hamburg and 8K-32K quality measured. Q8 WMMA prototype bit-close
  (maxabs4.88e-4) but slower isolated (1.507 vs1.101ms scalar Q8); opt-in
  only, not default.
- **Long-context numerical validation**: Phase10 A vs Phase9 A and C vs
  Phase9 C bitwise identical (0 KL/abs/CE) across 89 checkpoints at
  8K/16K/24K/32K; A vs C and BF16 vs Q8 metrics in LONG_CONTEXT_DECODE.md.
- **Rejected/negative**: Q8 WMMA default; +4MiB poll; CUDA graphs remain
  rejected from prior phase; no TP2 communication change promoted (rank
  imbalance documented, needs isolated profiling build).
- **Still below stretch**: raw decode190/200, 24K steady160-175, prefill
  5500. These do not block Phase11 MTP/EAGLE-3; base engine is frozen after
  Phase10.
