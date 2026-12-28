# NemoChonk RDNA3 — Phase 3 correctness, profile and VRAM

Base commit: `48e3a96b` on `perf/nemochonk-phase`. Hardware and environment are
unchanged from Phase 2: 2x Radeon RX 7900 XTX (gfx1100), ROCm runtime under
`/opt/rocm/core-10.2`, Release build, TP=2/EP=2, BF16 KV, MTP and CUDA graphs
off, `STRATA_NC_DENSE_Q4=1 STRATA_NC_DENSE_Q8=1`, model GGUF read-only.
Runtime library path: `LD_LIBRARY_PATH=/opt/rocm/core-10.2/lib:/opt/rocm/lib`.

Phase 3 commits:

- `988725e3` fix TP2 large all-reduce peer-copy / in-place-add synchronization
  and add `nc_tp_ar_stress` (ctest GPU label).
- `13cafa6a` add independent `STRATA_NC_DET_W2` deterministic routed-W2
  accumulation, suite repeat/first-divergence reporting, decode profile parser
  and isolated communication/Q4 microbenchmarks.
- `de47afec` add chunk 192 to the OOM fallback ladder before 128.
- `25438c96` fuse M=1 Q4 activation prep into the GEMV kernel for BF16 output
  (bit-identical; +1.94% raw decode in 3 alternating pairs).
- `a6159dd1` extend the fused-prep kernel to float output (router gate and LM
  head; removes the remaining 29 prep launches/token; bit-identical; combined
  3-pair median +3.11% raw decode).
- This document and inventory update.

## 1. Priority 0: the TP2 large-payload all-reduce race

`nc_ar_large_impl` (TP=2 branch in `nc_tp_allreduce.cuh`) launched two peer
copies on `streams[0]`/`streams[1]`, each copying the peer's source slot into
local scratch, then immediately launched the in-place add on the same streams.
Nothing ordered stream 1's read of `ptrs[1]` before stream 0's add overwrote
`ptrs[0]` (and symmetrically the other direction). The optional validation
host sync hid this in validation mode. Normal decode/prefill runs could read a
source slot after it had been replaced by a partial sum or a final sum.

Fix: allocate one extra event per rank (`ev_copy_done[MAX_RANKS]`, timing
disabled, created/destroyed with `ev_ready`). Each rank records the event after
its peer copy; the add on stream `r` waits on the **peer's** copy-done event,
which proves both peer-copy reads have completed before either source is
overwritten. No host sync is added in the default fast path. The independent
diagnostic env `STRATA_NC_AR_SYNC=1` still forces host synchronization after
copies and after adds in this TP2 large path; default event synchronization is
correct without it.

Diagnostic switch for the other nondeterministic source:
`STRATA_NC_DET_W2=1` makes T1 routed-expert W2 accumulation write per-task FP32
partials and reduce them in fixed task order (`k_mxfp4_w2_accum_direct_t1_det`
plus `k_mxfp4_reduce_t1_partials`, ~30 KiB scratch per rank). Default remains
the existing atomic FP32 accumulation; the switch is independent of both
`STRATA_NC_DETERMINISTIC_VALIDATE` and `STRATA_NC_AR_SYNC`.

### Measured effect (890 teacher-forced positions, chunk 128, 6 prompts)

All runs used the fixed binary, same model, `STRATA_NC_GDP_WY_MIN_T=128`,
`STRATA_NC_GDP_SCAN=0`, generation skipped, logit captures under `/tmp`.
Reports are retained in `results-opt/phase3/arfix_self.json` and
`results-opt/phase3/detw2_self.json`.

| Comparison | Top-1 agreement | Top-5 overlap | KL(a||b) mean | KL(a||b) max | Max abs logit |
|---|---:|---:|---:|---:|---:|
| Fixed default vs itself (independent repeat) | 0.998876 | 0.95640 | 0.000457 | 0.02738 | 6.755 |
| Fixed default vs itself (second reference repeat) | 0.997753 | 0.95843 | 0.000456 | 0.02896 | 7.039 |
| Fixed + `STRATA_NC_DET_W2=1` vs itself | **1.000000** | **1.000000** | **0.000000** | **0.000000** | **0.000** |

The fixed default residual KL mean (~4.6e-4) is ~23x lower than the Phase 2
same-binary reference-repeat noise (~1.08e-2, top-1 ~98.5–99.1%). The earlier
noise was therefore dominated by the all-reduce race, not by atomicAdd.
`STRATA_NC_DET_W2=1` makes two independent runs bit-identical, confirming the
remaining small nondeterminism comes only from the atomic routed-W2 order.
`detw2_self.json` has non-zero absolute cross-entropy (~0.3589) because it is
compared against the default-atomic reference; its *delta* and every logit
difference are zero.

First logged top-1 flip in the fixed default repeats: prompt index 4
(`structured`), position 360, target 1050, top-1 1588 vs 1980, symmetric KL
0.00677. Worst KL positions were 847/851 near the end of that prompt (KL sym
0.0641/0.0541).

Round-10 per-layer hidden taps (`STRATA_NC_T1_TAP=<file>` plus
`STRATA_NC_T1_TAP_AT=N` for one decode step or `STRATA_NC_T1_TAP_ALL=1` for
all steps; rank0 wide-residual streams R*H floats appended after every block,
plus stderr `ffn=`/`mixer=` block types; default off, no extra copy/launch).
Two independent default-atomic raw64 runs (`--ids 1,21424`, gen64, chunk192)
were byte-compared: 63 T1 steps x40 layers. Steps 0..38 were bit-identical
across all 40 layers. **First differing step: 39 (0-based T1 decode forward);
first differing layer: 24 (0-based, ffn=2 MoE, mixer=0 GDP)**; at that point
2106/9216 stream floats differed, max abs 0.0342941, RMS diff 0.00134023,
while layers 0..23 at step39 were still identical (same input token). The
divergence is therefore in layer24's routed MoE path, consistent with T1
routed W2 atomic accumulation order isolated by `DET_W2` bit-exactness (and
not the mixer/GDP or all-reduce path). A later step50 tap showed large
layer0 differences (max abs ~15.9) because by then the greedy token
trajectories had diverged; that is downstream token divergence, not the
first hidden divergence. The structured-prompt top-1 logit flip at position
360 remains the earliest observed logit-surface symptom, on a different,
longer prompt trajectory; first hidden divergence is now measured directly
on raw64 step39 layer24. Diagnostic hook is env-gated in
`nc_engine_tp.inc`; default run after adding it was 170.94 tok/s raw128 on
this binary (no tap env) and the tap env writes exact binary dumps for
offline comparison.

Standalone test (`nc_tp_ar_stress`, 60 iterations in ctest; direct runs 100 and
40 with `STRATA_NC_AR_SYNC=1`): 6 KiB F32 slices (N=196608 floats, 768 KiB)
with known sums, both ranks verified exact, `bad=0`. `ctest` result: 4/4
passed (`nc_tier_policy_test`, `nc_tp_phase_policy_test`, `nc_idx8_test`,
`nc_tp_ar_stress`).

## 1b. Fused M=1 Q4 activation prep (decode win)

Trace category `act_prep` had 7,869 calls over 63 decode forwards (~125 per
token on each GPU, avg 2.34 us GPU time). Plain Q4 `M=1` projections launched
`k_s8k_act_prep` immediately before `k_q4_gemv_256`. New
`k_q4_gemv_256_prep<NW,OutT,FusedAr>` quantizes the BF16 activation into
dynamic shared memory inside each GEMV CTA: the first `K/128` warps run the
exact `quant128_warp<false>` code used by the standalone prep kernel, then all
warps execute the unchanged per-row SWAR nibble unpack, `dp4a` chain and FP32
scale accumulation. One kernel launch replaces two. `M>1` and
already-prepared activation paths are unchanged. Env
`STRATA_NC_Q4_FUSED_PREP=0` restores the old two-launch path for A/B. Shared
footprint is `align16(K) + (K/128)*4` bytes (K<=3072, ~3.1 KiB max), well
below the 32 KiB guard.

First commit `25438c96` covered BF16 output (4,530 plain + 2,516 FusedAr
calls over the trace). The post-change profile (`prof-decode-p4`,
`decode_profile_p4.json`) still showed 1,826 `act_prep` calls (29/token) for
float-output Q4 router gate and LM head. Commit `a6159dd1` templated the same
kernel on `OutT`; `STRATA_NC_Q4_FUSED_PREP=1` now fuses the float path too.
The two profiles (profiled raw64, decode window): old 531.32 ms / Agent 1
busy 387.17 ms / 105,990 kernel rows; after BF16 fused prep 481.36 ms /
Agent 1 busy 352.10 ms / 93,902 rows. Post-BF16-prep category sums both
agents: plain Q4 227.77 ms, fused-Q4 AR 212.60 ms, wide norm/write 132.03 ms,
routed W2 80.73 ms, W1 55.50 ms, GDP 40.52 ms, router top-k 35.36 ms,
attention/KV 19.06 ms, remaining act_prep 12.26 ms (the float calls removed
by `a6159dd1`).

Validation: `results-opt/phase3/fusedprep_bitexact.json` (re-run after the
float extension) compares `STRATA_NC_DET_W2=1` with
`STRATA_NC_Q4_FUSED_PREP=0` against `=1` on the full 890-position suite:
top-1/top-5/top-10 all 1.0, KL both directions 0.0, max abs logit difference
0.0, cross-entropy/perplexity identical. Plain, FusedAr and float-output
paths are exercised. The earlier BF16-only round was also bit-identical.

Three alternating raw256 pairs, final binary, resident chunk192, same env as
the chunk A/B (`results-opt/phase3/fusedprep_ab/`, `run_fusedprep_ab.sh`;
A = prep off, B = prep on; BF16-only round logs preserved in
`fusedprep_ab_bf16/`):

| Pair | Order | Off tok/s | On tok/s | Delta |
|---:|---|---:|---:|---:|
| 1 | A then B | 165.41 | 170.47 | +3.06% |
| 2 | B then A | 165.81 | 170.90 | +3.07% |
| 3 | A then B | 165.74 | 171.21 | +3.30% |
| **Median** | | **165.74** | **170.90** | **+3.11%** |

The BF16-only round was +1.94% (median 165.67 -> 168.89); the float
extension adds another ~1.0%, consistent with confirming 170.60 tok/s in the
first single run. Prefill is untouched (`M>1` uses WMMA/S8K paths). `ctest`
after the kernel change: 4/4 passed.

Chat1032+256 single run on the final binary at chunk192
(`results-opt/phase3/chat256_final.*`): prefill 1032 tokens in 0.565 s
(1825.16 tok/s), decode 256 tokens in 1.523 s (**167.41 tok/s**), 100% VRAM
expert hits. Phase 2 chunk128 chat was ~1542 tok/s prefill and 163.35 tok/s
decode (prefill 0.669 s + decode 1.567 s = 2.236 s vs 2.088 s here, ~6.6%
lower request latency). This is a single run, not an alternating pair.

Rejected experiment (round 3): `k_q4_gemv_256_wideprep` fused the whole
3-stream `wide_read_rmsnorm` + first Q4 dense projection (mixer w_fused_in,
dense/shared w1) into one kernel. Only warps 0..7 recomputed the norm in two
passes and quantized into shared memory; every one of the 64–96 CTAs repeated
the 36 KiB stream reads and norm arithmetic. Raw256 single run with it on was
169.45 tok/s versus 170.60 baseline single / 170.90 three-pair median with it
off (~0.7% slower). Source changes were fully reverted (`git reset`/checkout),
the env switch was not shipped, and the final binary rebuild was verified.
Do not retry this shape without sharing the norm across CTAs or another new
hypothesis. A final-binary profile (`decode_profile_final.json`) was noisy on
GPU 0 barrier kernels (window 562.9 ms) but showed the new float prep kernel
on GPU 1 at 12.45 us avg versus the old float Q4 12.0 us + separate act_prep
3.58 us, matching the measured ~1% float-extension gain; the earlier
`decode_profile_p4_bf16.json` is the stable profiling reference.

Rejected experiment (round 4, router top-k): the existing opt-in warp kernel
(`NCX_TOPK_WARP=1`) gave 168.75 tok/s raw256 versus 170.60 baseline single
(~1.1% slower on gfx1100, matching the earlier PRO 6000 opt-in note). New
template variants of the block kernel with 64/128/512 threads (same total
order `(key, id)` and same sequential weight sum) gave 170.31 / 170.08 /
170.07 tok/s versus the 256-thread reference 170.60 on single runs: no win,
so the template was reverted and no new switch shipped. Top-k is only ~9.8 us
per MoE layer and largely hidden on the aux stream; reducing its block width
does not move the critical path.

## 2. Critical-path profile at the fixed tree

`rocprofv3 --kernel-trace --memory-copy-trace` on raw64 (`--ids 1,21424 --gen
64`, chunk 128). Raw data is in `results-opt/prof-decode-p3/`; summary in
`results-opt/phase3/decode_profile.json`, produced by
`tools/analyze_decode_profile.py`. Profiling adds host dispatch gaps; use
kernel times and ratios, not the profiled wall rate. Unprofiled Phase 2
raw64 median is 165.12 tok/s (63 decode forwards, ~6.2 ms/token).

- Trace window 531.32 ms, 63 decode steps inferred (1,764 routed W1 calls/rank
  = 28 MoE layers x 63), 105,990 kernel rows in window.
- Agent 1 (GPU 0): union busy 387.17 ms, raw kernel sum 475.10 ms, same-GPU
  multi-stream overlap 87.93 ms, idle/profiler gap 144.15 ms, 72.87% of the
  profiled window. Agent 2 (GPU 1): union busy 329.52 ms, raw sum 404.89 ms,
  overlap 75.37 ms, gap 201.80 ms, 62.02%. The ~58 ms extra gap on GPU 1 is
  real imbalance; the rest of both gaps matches the ~144 ms profiler overhead.
  GPU 0 is the critical path and is effectively saturated in unprofiled runs.

Category sums across both agents (overlapping streams on one GPU are counted
in the sum, so they add to raw kernel sum, not wall):

| Category (both agents) | Sum ms | Share of raw kernel sum |
|---|---:|---:|
| Q4 GEMV producer-fused all-reduce (`<...,true>`) | 242.273 | 27.5% |
| Q4 GEMV plain (`<...,false>`) | 229.036 | 26.0% |
| Wide residual RMSNorm / write | 118.939 | 13.5% |
| Routed expert W2 (`direct_t1`) | 73.844 | 8.4% |
| Routed expert W1 (`direct_t1`) | 54.597 | 6.2% |
| GDP recurrence/conv/norm | 39.168 | 4.4% |
| Activation prep | 36.292 | 4.1% |
| Router top-k | 35.471 | 4.0% |
| Small/misc | 20.321 | 2.3% |
| Attention/KV/indexer | 19.648 | 2.2% |

GPU 0's fused Q4 kernel total is 163.33 ms over 4,531 calls (36.05 us avg)
versus GPU 1's ~78.94 ms (17.4 us avg); plain Q4 is ~11.2 us avg on GPU 0.
The long GPU 0 producer kernels are barrier wait time, not slower arithmetic:
GPU 0 reaches the 72 producer reductions per token earlier and waits for
GPU 1's per-layer expert imbalance / serial work. On GPU 1 the fused kernel is
only ~6 us longer than plain; the standalone mapped-host protocol is ~13.5 us,
partly overlapped by the last CTA's compute.

### Isolated communication microbenchmarks

`nc_tp_ar_bench` (warmed, 500 iterations; per-call GPU event elapsed):

| Path | GPU0 us | GPU1 us |
|---|---:|---:|
| Fast mapped-host BF16 H=3072 (6 KiB) | 13.45 | 13.46 |
| Fast mapped-host packed F32 L=768 + BF16 H=3072 (7.5 KiB) | 14.23 | 14.24 |
| Raw bidirectional `cudaMemcpyPeerAsync` 6 KiB | 4.43 | 4.44 |
| Large path peer-DMA + add kernel, 6 KiB BF16 | 32.86 | 32.86 |
| Large path packed F32+BF16 (two sequential calls) | 60.47 | 60.47 |

`nc_tp_peer_bench`: direct peer-VRAM kernel reads of the peer's local 6 KiB
buffer with mapped host flags, one CTA, separate output, 300 iterations:
8.58/8.59 us, `bad=0` (fails if expected values changed). Raw peer reads are
correct and ~4.9 us faster than the mapped-host path, but in-place overwrite
needs a second handshake or partial-buffer ring; the integrated producer path
is not changed in Phase 3. `nc_tp_peer_bench` now also tests a producer-style
multi-CTA epilogue (96 CTAs x 1024 threads, every CTA writes a slice of a
4-slot partial ring, fences, bumps the counter; last CTA waits the peer flag
and reads peer VRAM directly to a separate final buffer): device fence
20.04/20.22 us, system fence 17.90/17.95 us for 6 KiB, `bad=0` with both.
That is slower than the mapped-host fast protocol (13.45 us) and no better
than the current fused-kernel average (~17.4 us on GPU1), so a direct-peer
producer epilogue was rejected. The 8.58 us single-CTA peer read remains
interesting only for a publish-only producer plus consumer-fused reduction
with partial rings. `nc_q4_ar_bench` is CPU-enqueue limited at these tiny
shapes, so its wall numbers are not used as GPU compute times; the trace
above is authoritative for Q4.

Ceiling estimate: 72 producer reductions/token x 13.5 us = ~0.97 ms/token,
about 16% of the ~6.0 ms/token decode wall, if arithmetic were free and only
mapped-host latency remained. Moving reductions into consumers with peer-VRAM
reads (8.6 us protocol) is the most credible next communication win (~0.35 ms
or ~6% before consumer-fusion overhead). Selective dense replication was
analysed and rejected as a standalone win: mixer/FFN/mixer-output projections
are K-sharded, so replicating only the output projection replaces a 6 KiB
output reduce with a smaller input all-gather and does not reduce the 72
synchronization points; full dense-FFN replication removes only 4 of 72
reductions while doubling dense compute and adding ~19 MiB/GPU.

Round-12 single-GPU equivalent (one RX 7900 XTX, `--gpus 1 --tp 1
--vram-experts-gb 20 --cpu-threads 32 --expert-profile mixed`, raw64 gen64
chunk192, MTP off): loaded in 8.41 s; dense 4.69 GiB, KV+scratch 0.10 GiB,
experts 18.48 GiB = 212/512 slots per MoE layer = 41.4% (5936/14336 overall);
host RAM experts 44.62 GiB; VRAM expert hits 85.6% (15099/17640, promos311);
pp 2 tokens 56.53 tok/s, **raw64 decode 78.88 tok/s**. TP2 resident raw128/
raw256 ~170.9 tok/s is **2.17x** the single-GPU hybrid result. This is not a
pure single-GPU arithmetic ceiling (it is a VRAM/CPU hybrid with a different
dense path and 44.62 GiB host expert tier), but it is the measured
single-GPU equivalent on this server. Exclusive-GPU/kernel-interleaved
timeline was not separately measured; the profiler trace above is dual-GPU
concurrent with union-busy/overlap accounting.

## 3. VRAM, chunk 192 and minimal cold-expert spill

Stage logs from the final binary explain the wall: at chunk 192, dense weights
are accounted at 1.23 GiB/GPU and free VRAM after scratch is 22.39/22.38 GiB
on GPU 0/1 (`[nc-tp] pre-scratch ... free`, `post-scratch ... free`). Resident
expert pools are 28 layers x 816 MiB = 22.31 GiB/GPU, leaving only ~60–90 MiB
of headroom after dense+KV+scratch. Allocation of the 816 MiB/layer slabs is
then sensitive to fragmentation/runtime reservation; chunk 256 fails on both
the reference `3f04ce37`+validation binary and the current binary, while
chunk 192 succeeds cleanly and decodes at the same speed as chunk 128.
The fallback ladder is now 192 -> 128 -> 64, so a failed 256/384/512 request
lands on the fastest currently fitting resident chunk instead of 128.

Chunk 128 vs 192 decode A/B, three alternating raw256 pairs on the final
binary (`results-opt/phase3/chunk_ab/`, script `run_chunk_ab.sh`; order A=128,
B=192): pair 1 165.47 vs 165.82; pair 2 (B then A) 165.78 vs 165.75; pair 3
166.00 vs 165.79 tok/s. Medians **165.75 vs 165.79 tok/s (+0.02%, neutral)**.
All six loads reported chunk 128 or 192 as requested, 100% VRAM expert hits.

| Config | Loaded chunk | Prefill 1K tok/s | Prefill 4K tok/s | Raw256 decode tok/s | Expert VRAM/GPU |
|---|---:|---:|---:|---:|---:|
| Resident, Phase 2 baseline | 128 | 1527.57 | 1485.31 | 163.35 chat / 165.97 raw | 22.31 GiB |
| Resident, Phase 3 | **192** | **1730.02** | **1715.14** | **165.79** (median, 3 alternating pairs) | 22.31 GiB |
| Resident request 256 | fallback 192/128 | — | — | OOM in 816 MiB slab (ref and cand) | — |
| Spill 16, stage 10, profile mixed, chunk 128 | 128 | — | — | 153.47 | 21.79 GiB |
| Spill 16, stage 10, profile mixed, chunk 256 | **256** | **1860.80** | **1896.86** | not re-measured at 256 | 21.79 GiB |
| Spill 16, stage 10, profile mixed, chunk 384 | **384** | **2278.61** | **2492.91** | not re-measured at 384 | 21.79 GiB |
| Spill 16, stage 10, profile mixed, chunk 512 | **512** | **2683.42** | **2745.82** | not re-measured at 512 | 21.79 GiB |

`STRATA_NC_TP_SPILL=16 STRATA_NC_TP_SPILL_STAGE=10
STRATA_NC_SPILL_DECODE_RING=1` with `--expert-profile
tools/nemochonk.eprof.mixed` keeps 240 experts + 10 stage slots per layer
(250 vs 256 slots) and frees 6 x 3.188 MiB x 28 = ~535 MiB/GPU. Stage 10 is
>= top-k 10, so even a token selecting only spilled experts fits the stage ring
without overflow. Profile hot coverage of top 240/256 per rank per layer is
99.9626% (mixed profile); raw256 trial reported 100% VRAM hits with 0
promotes, but decode still costs ~7.5% (153.47 vs 165.86 tok/s) from ring
checks/rare host traffic/extra copy-stream work. This is a trade, not a decode
win: for prompt-heavy requests the chunk256 prefill gain (+7.6% at 1K,
+10.6% at 4K over resident chunk192), chunk384 gain (+31.7% at 1K, +45.3% at
4K) and chunk512 gain (+55.1% at 1K, +60.1% at 4K) can outweigh the decode
loss; for raw short-prompt decode stay resident at 192. These chunk sweep cells
are single benchmark runs (1K and 4K each measured once); they should be
treated as scouting numbers until repeated in alternating pairs. At chunk512
dense accounted was 1.21/1.23 GiB and kv+scratch 0.25 GiB/GPU; expert pools
remained 21.79 GiB/GPU (spill16 keeps 240 + stage 10 slots per layer). Rate-based break-even (not a measured
chat run): gen/prompt tokens ~0.36 for spill256 versus resident chunk128 with
decode 153.47 vs 165.97; using chunk192 resident raises the bar further.

Round-14 VRAM state re-measurement: after the auto-heuristic fix, explicit
`--chunk 256` (resident, no spill, same binary) loaded cleanly **three
consecutive times** in the current driver/runtime state: load 26.38/26.26 s,
prefill bench **2,066.02 tok/s at 1K / 2,034.28 tok/s at 4K** (single
`--repeats 1` run, chunk256 resident) versus chunk192's 1,730/1,715 single
runs: **+19.4% / +18.6% prefill**; raw128 decode **171.13 tok/s**, same as
chunk192 ~171.1, 100% VRAM expert hits. This does not invalidate the earlier
observed OOMs: chunk256 failed in 816 MiB slab earlier on this same server
for both current and `ref-3f04-numval` binaries, and the allocator/runtime
reservation can vary by tens of MiB while all stage logs still round to
22.39 GiB free. The default auto branch therefore stays on the reliable 192
(avoiding a first-attempt OOM that can also poison in-process fallback);
operators with measured stable state may pass `--chunk 256` explicitly for
~19% higher prefill and equal decode. Round-15 log check confirms free bytes
alone are not a usable auto threshold: the successful resident256 runs
logged `pre-scratch free 22.37 GiB` (pool22.3125 GiB, only ~59 MiB slack)
while a failed retry192 after the earlier first-attempt OOM logged
`free 22.39 GiB`; fragmentation/driver reservations after the failed load
matter more than the rounded reported free. Keeping auto on192 (stable
~86 MiB slack) is deliberate; explicit256 remains an operator choice. Chunk384/512 resident still require
spill or fail; spill16 numbers above remain the reliable route for larger
prefill chunks.

Round-13 default-load fix (`5dde0bd1`): with no `--chunk`, the auto heuristic
in `nc_engine.cu` used `allow_1024 = n_gpus > 1` without requiring positive
headroom. For this 2x24 GiB host, `headroom` is zero (raw GGUF `model_bytes`
exceeds summed free VRAM), yet auto selected Tmax=1024, the first load OOM'd
on the 816 MiB expert slab, and the fallback retry ladder (192/128/64 in the
same process after the failed allocations) also failed on 816 MiB; measured
before fix: WALL 102.59 s, rc=1, no load (`autochunk_before.err`). Fix:
1024 is allowed only with `headroom >= 1 GiB`, and the tight multi-GPU final
branch selects **192 directly** instead of 256. Verified after fix with no
`--chunk`: loaded `chunk=192` in **26.34 s**, WALL **27.60 s**, raw128 decode
**171.11 tok/s**, zero OOM lines (`autochunk_after2.err`), explicit
`--chunk 192` still loads in 26.39 s. This is a startup reliability and
latency fix; no math/precision change. (Explicit chunk256/smaller forced
fallbacks were not re-benchmarked after tightening the auto branch.)

Round-16 OOM fallback hardening (`6e7e3620`): a failed load can leave the
primary HIP context fragmented/reserved so an in-process retry at a tight
chunk fails even after `eng.unload()` (observed earlier: 256→192→128→64 all
failed on 816 MiB slab). CLI fallback now calls `hipDeviceReset()` on every
engine device (and peer device) after `eng.unload()` before reloading, and
the explicit-request fallback ladder skips the borderline 192: candidates
are {128, 64} below the previous chunk (auto-load already starts at192 when
it fits). Verified explicit `--chunk 384`, gen1, chunk192-capable current
state: first load OOM on 816 MiB slab, context reset, retry **chunk128 loaded
in 25.53 s**, total **WALL 52.36 s, rc=0** (`fallback384_final.err`).
Intermediate run without skipping192 showed 384→192 fail→128 success, so the
skip removes one futile ~26 s retry. Successful auto-load path is unchanged
(round-13 default loaded192 in26.34 s, raw128 171.11 tok/s); this fix makes
explicit oversized chunk requests fail over cleanly instead of aborting.
Note `hipDeviceReset` destroys only the primary contexts after the engine is
fully unloaded; tokenizer/CPU state is unaffected.

## 3b. Final profile after both fused production kernels (round 22)

Raw64 greedy decode, chunk192, final binary with fused Q4 activation prep and
fused mixer write+FFN norm default ON; rocprofv3 kernel+copy trace
(`results-opt/prof-decode-final/`, analysis
`results-opt/phase3/decode_profile_final_fused.json`, script
`run_prof_final.sh`). Profiling perturbs the run and inflates the window:
reported window **527.54 ms** /63 forwards, while the same unfused-by-profiler
raw64 wall is ~0.37 s; use these numbers for relative kernel mix, not as wall
time.

- Agent1 (GPU0): union busy **405.25 ms (76.8%)**, raw kernel sum496.41 ms,
  overlap91.16 ms, idle gaps122.29 ms (max gap0.619 ms).
- Agent2 (GPU1): union busy **328.03 ms (62.2%)**, raw kernel sum394.56 ms,
  overlap66.53 ms, idle gaps199.51 ms (max gap0.641 ms).
- Both-agent category sums (ms): Q4 fused-AR **270.15**, Q4 plain
  **245.43**, wide norm/write **110.77**, routed W2 **76.07**, routed W1
  **56.24**, GDP40.96, router top-k36.07, attention/KV25.78, small misc
  20.66. Q4 GEMV remains the largest class (~58% of raw kernel time);
  routed W1+W2 ~15%; wide norm/write ~12% after the fused kernel.
- Fused `k_wide_write_read_norm_v4`: **2014 calls**, avg **9.56 us** on
  Agent1 / **9.70 us** on Agent2 (sum19.25/19.53 ms); old
  `k_wide_write_v4` still runs **2517 calls** (FFN writes and branches not
  eligible for the within-block mixer+FFN-norm fusion). `k_wide_read_rmsnorm_v4`
  has 4342 calls (shortcut/attention/final/etc.).
- Per-kernel averages vary asymmetrically under profiling (e.g. Agent1
  `k_q4_gemv_256_prep<32,bf16,true>` avg62.3 us vs Agent2 avg15.7 us, and
  union busy differs by77 ms), so use the unprofiled A/B wall measurements
  for performance claims: fused Q4 prep +3.11% raw256 and fused wide_write
  norm +1.36% raw256; fused default path bit-identical on 890 positions.
  Next largest actionable decode categories after this update:
  Q4 dense GEMV (~58% raw kernel time), routed W2 (column-major prototype
  ready, not migrated), router top-k (~4%).

## 4. Krater prefill / methodology comparison (source study)

The authoritative Krater copy is `analysis/krater` (full Windows engine);
`src-krater` is the earlier Strata TP2 prototype, not the benchmarked engine.
`analysis/krater/README.md` reports on one RX 7900 XTX, Ryzen 7 9800X3D,
64 GB DDR5-6400, Windows 11, Adrenalin 26.12.1, ROCm 7.10, one streamed
request at 128K context: Mistral 5 Nano 95B-A7B MXFP4 **160 tok/s generation
with MTP/EAGLE-3 on**, **4,610 tok/s prompt at about 25K tokens**, TTFT 5.3 s.
Those are author-reported figures from `docs/krater/benchmarks.md`, not ours.
Mistral does not fit 24 GB VRAM with the dense weights, so Krater runs it as
a hybrid: hot experts on the card, remaining experts in system RAM (README
features), on a faster single-core desktop CPU than the server's Threadripper
3970X; that is a different execution model from our dual-GPU TP2/EP2 all-VRAM
resident/phase path.

The prompt number uses `krater/bench.py` `read` task: concatenate
`src/program/serve/{session_engine.cpp,batch_round.cpp,protocol.cpp}` x6,
take `int(read*1.9)` characters on each side of a random 5-digit storage code
in the middle, ask only for the number (max 500 new tokens, temperature 1.0,
top_p 0.95 for Mistral), and report `prompt_tokens / time_to_first_streamed_
token`; the write task is six prompts (two reasoning, new C++, edit a run's
embedded C++ snippet which changes prefix, JSON, prose), 400 tokens each,
temperature 1.0/top_p 0.95, client-timed from first to last streamed text
chunk with `completion_tokens-1` divided by that span, averaged over total
tokens/total seconds. The six tasks are therefore streamed-server and
spec-decode numbers (160 includes the drafter), not raw64 greedy CLI decode.
Round-9 local reproduction: `tools/krater_local_probe.py` uses those exact
six write prompts (including the 4,500-char `dflash2_vocab_map.hpp` edit
fixture copied from `analysis/krater`) and the exact read construction with
the three Krater server source files x6 and a random 5-digit Hamburg code.
It runs our final CLI once per task (not streamed; CLI `pp`/`tg` timers),
MTP off, temperature 1.0/top_p 0.95, `--reasoning low` for all tasks; write
tasks use resident chunk192 ctx8192, read uses spill16/stage10 chunk512
ctx32768 with `--expert-profile nemochonk.eprof.mixed`. Raw logs/JSON are in
server `results-opt/phase3/krater_probe/`. Write tasks (prompt tok / prefill
tok/s / decode tok/s): reasoning1 60/918.32/160.71; reasoning2
55/884.83/160.74; new code 46/804.59/160.80; edit a file
1273/1782.43/157.86; json 60/933.51/161.22; prose 38/716.18/160.85.
Total 2,394 counted output tokens (399 per task) over 14.930 s of decode =
**160.35 tok/s average**, essentially the author-reported 160 tok/s but with
**MTP/EAGLE off** and our fine-tuned model/sampling; this is a response-rate
match on the same prompts, not proof about the drafter. Read task:
**24,287 prompt tokens**, prefill 10.218 s = **2,376.80 tok/s**, TTFT 10.218 s,
first streamed/local output found code 34236 (`found=true`), decode 37 tokens
at 121.85 tok/s after the long prompt (24% below short-prompt rate).
Author-reported 4,610 tok/s / 5.3 s is **1.94x faster** prefill / 1.93x lower
TTFT than our measured local 2,376.8 tok/s / 10.218 s on this read fixture.
The gap is across engine build (Krater native Windows/ROCm7.10 single-card
hybrid CPU/GPU on Ryzen 9800X3D vs our Linux ROCm7.17 dual-card TP2/EP2 with
cold-spill chunk512), model variant/tokenizer, and prompt routing; same
prompts and code methodology, different engines/hardware configuration. No
claim that our engine is faster than Krater at prefill; the measured gap is
now concrete instead of only estimated. Earlier local raw measurements:
resident 1K/4K 1,528/1,485 (chunk128) or 1,730/1,715 (chunk192) tok/s;
Phase 1 phase-mode 16K/28K/32K prefill 2,972/2,820/2,798 tok/s.

Column-major W2 source detail from `analysis/krater/src/kernels/cuda/mxfp4_col.cu`:
the gfx11 kernel is guarded to rows=768, cols=4096 (our expert latent rows
768, intermediate 4096), 32 waves/CTA, 128-row x 32-column cells of 2,176
bytes (128 scale bytes + 32 columns x 64 packed bytes with rows j and j+64
paired), one even share of 32-column cells per wave, activation-code byte
nonzero mask per wave to skip whole empty cells, AMD `sudot4` and `ldexpf`
with E8M0 exponents, partials [2 stripes x rows x 32 waves] reduced in shared.
The host converter `mxfp4_rows_to_cols` requires 128-row stripes and the same
row/scale source bytes. Our existing Strata row format is used by all seven
W2 consumers; migrating it is still required as one change and was not done.

Round-5/6 isolated prototype (`nc_w2_col_bench`, target not in ctest;
synthetic random MXFP4 E2M1 weights/scales, K=10 top-k with **5 local active
experts** — the typical split across 2 ranks — latent=768, inter=4096, same
1,671,168 bytes per expert in both layouts). The row kernel is a copy of the
current direct_t1 W2 row kernel. Three column paths share the 128x32 cell
geometry (128 scale bytes + 32 columns x64 row-pair packed bytes =2,176 B):

- `col_naive`: CTA per (task,128-row stripe), 128 threads one row each,
  shared activation bits, scalar E2M1 decode and uniform zero-column skip.
- `col_opt`: Krater-style 32 waves/CTA (1024 threads), Q8_0 activation cells
  (FP16 scale + 32 nonnegative int8 codes in 36 B), packed 4-column
  `sudot4`, E8M0 weight exponents via `ldexpf`, zero-column skip by cell.
  This prototype uses one expert per CTA (`n_groups` grouping is not built),
  so occupancy is lower than an integrated version.
- Both `col_naive` and `row` keep BF16 activations and agree to max abs
  <=7.6e-6; `col_opt` changes activation math to Q8_0 and is compared by RMS.

Mean of 120 launches including atomic result update, exact activation zero
fraction 0/0.25/0.50/0.75/0.90:

| zeros | row us | col_naive us | col_opt us | col_opt speedup | opt RMS rel | opt max abs |
|---:|---:|---:|---:|---:|---:|---:|
| 0% | 19.75 | 529.74 | 19.39 | 1.02x | 0.00474 | 0.270 |
| 25% | 19.62 | 474.97 | 18.27 | 1.07x | 0.00457 | 0.220 |
| 50% | 19.68 | 315.34 | 15.47 | 1.27x | 0.00431 | 0.163 |
| 75% | 19.64 | 131.70 | 11.94 | 1.65x | 0.00397 | 0.134 |
| 90% | 19.67 | 78.86 | 10.68 | 1.84x | 0.00283 | 0.0575 |

Krater's `mxfp4_col.hpp` notes squared ReLU "leaves one value in six"
(~83% zeros), between the 75% and 90% rows, so an optimized packed column
kernel has an isolated potential of roughly **1.65–1.84x on W2**, about
5–7% of decode GPU busy if integrated without overhead. At zero sparsity it
is only neutral (1.02x). The naive scalar column kernel is 10–27x slower and
must not be integrated. Q8_0 activation math introduces ~0.3–0.5% RMS error
on this synthetic dot product; before any production switch it must be
validated on the full model teacher-forced suite.

Round-7 real-activation measurement: env-gated diagnostic
`STRATA_NC_MOE_ZERO_STATS=1` (`nc_moe_zero_stats_dump` called at CLI exit;
one extra counting kernel on the copy stream only when enabled, default
binary has no extra launch and prints nothing). It scans T1 W1 outputs for
**local** routed tasks only (`topk_ids` inside `[exp_start, exp_end)`);
non-local task scratch is excluded. Raw128 greedy decode, chunk192, fp16/var
env as above: 72,900,608 values, 66,582,440 exact zeros = **91.333% zeros**;
2,278,144 blocks of32 values, 318,477 all-zero = **13.98% all-zero blocks**.
This is at the high end of the synthetic curve (90% row: col_opt 1.84x on
W2), so the column potential is real and not an artifact of optimistic
synthetic sparsity. The diagnostic run itself was slower (165.87 tok/s vs
~170.9 normal) because of the added counting kernel, as expected; env off is
unchanged. No production matmul was switched: Q8_0 activation error, full
teacher-forced validation, and migration of all W2 consumers/upload/phase/
CPU fallback plus multi-expert grouping remain required.

Round-8 benchmark addition (`k_w2_row_q8` in `nc_w2_col_bench`): keeps the
current row-major weight layout, uses the same Q8_0 activation cells and
packed `sudot4` math as `col_opt` (identical RMS error to `col_opt`), no
zero-column skipping. With 5 local active experts, mean of 120 launches:
row BF16 19.76/19.66/19.71/19.72/19.71 us; row Q8 17.15/16.21/18.13/18.14/
18.15 us at 0/25/50/75/90% zeros => only 1.09–1.21x on W2 (1.09x at real
91% sparsity). `col_opt` at the same points is 19.42/18.26/15.34/11.93/
10.67 us (1.02–1.85x). So packed INT8 math alone is a small gain and not
worth changing activation numerics; the column zero-skip is the main lever.
Row-Q8 is benchmark-only, not integrated.

Round-23 Q4 plain activation-load experiment: replacing the plain
`k_q4_gemv_256` activation `uint4/uint2` loads with `__ldg` gave **173.01
tok/s** on a single raw256 run versus fused-kernel baseline median
**173.10 tok/s** (range173.06–173.15): neutral within noise on this build
(10.23 GiB? no change to bandwidth; compiler/cache behavior already near
optimal for read-only activations). Reverted, no code shipped; Q4 plain
remains the largest kernel class (~58% raw kernel time), but this micro-change
is not a lever.

Round-12 dispatch experiment: `--cuda-graph 1` (existing whole/segment graph
replay path) on raw256 chunk192 gave **142.38 tok/s** versus ~170.9 with
`--cuda-graph 0`, about **-17%**. Graph replay adds overhead/breaks the eager
PDL/fused path on this build; rejected, default stays graph off, no code
change shipped.

## 5. Not completed in Phase 3 / explicit follow-ups

- Column-major expert W2 striped 128-row x 32-column cell format with exact
  zero-column skipping: isolated benchmark and Krater-style optimized
  prototype ARE done (`nc_w2_col_bench`: 1.65–1.84x on W2 at 75–90% exact
  zeros; real ReLU2 measured 91.333% zeros) and row-Q8 comparison done, but
  **production migration is not done**. All consumers (direct M=1, grouped
  small/batched, grouped scalar, WMMA prefill, MTP, phase reload, CPU
  fallback) still use the existing row layout. Remaining: multi-expert
  grouping for the optimized kernel, full-model validation of Q8_0 activation
  numerics, migration of upload/phase/CPU/all consumers, and validation that
  the W2-only speedup survives aux-stream overlap; no production matmul was
  switched and no second weight pool was added.
- Native gfx1100 M=1/prefill shared layouts beyond existing Phase 1/2 WMMA:
  not started; no second pool was added.
- Krater gap: round 9 DID rerun the exact six write fixtures and the ~25K
  Hamburg-code read fixture (`tools/krater_local_probe.py`, results in
  section 4 and `results-opt/phase3/krater_probe/`): local write average
  160.35 tok/s MTP-off, read 2,376.80 tok/s / TTFT10.218 s versus author
  4,610 / 5.3 s => local prefill 1.94x slower on that fixture. Further
  prefill-gap engineering (Krater-style optimized column/INT8 prefill, layout
  fusion) remains open.
- MTP/EAGLE-3: round-11 probe with `NemoChonk-MTP-EAGLE3-v10.gguf`
  (`/home/decode/AI/models/NemoChonk-MTP-EAGLE3-v10.gguf`) on the final
  binary. Resident load with MTP fails `cudaMalloc(816 MiB)` on GPU 0:
  MTP raises dense_accounted from 1.23 to 1.37 GiB/GPU and needs an extra
  expert slab; spill16/stage10 still fails at the same allocation. Only
  spill40/stage10 (`keep=216`, mixed profile, EP 20.49 GiB/GPU, loaded
  31.08 s) loads MTP. Same spill40 recipe MTP off raw64 = 159.74 tok/s
  (vs 170.9 resident MTP off; spill itself ~-6.5%). MTP depth3 (adaptive
  default1), greedy raw64: 96.59 tok/s, accepted 11/61 = **18.0%**,
  **1.21 tok/step** => -39.5% vs same-recipe baseline. Fixed depth1
  `--mtp-adaptive 0`: 99.33 tok/s, accepted 11/52 = **21.2%**, 1.21 tok/step
  => -37.8% vs baseline. Acceptance is low and drafter/verify overhead
  dominates; keep MTP/EAGLE off by default. No blend optimization or
  Krater EAGLE tuning was ported; weights were not modified.
- Consumer-fused direct-peer all-reduce + decoder ring: protocol measured,
  engine integration not done. Needs partial rings, publish-only epilogue and
  consumer kernels for BF16 wide_write and F32 latent RMSNorm.
- Single-GPU hybrid equivalent (78.88 tok/s raw64) and first per-layer hidden
  divergence (step39 layer24) are measured (see sections 1 and 2);
  exclusive-GPU/kernel-interleaved timeline remains not separately measured,
  and the profile is dual-GPU concurrent.

## Round-19 production win: fused mixer wide_write + FFN norm

`k_wide_write_read_norm_v4` (`nc_wide_write_read_norm`): for T1 fused-AR
blocks with R=3, H<=6144, DENSE or MOE FFN, a single 256-thread CTA executes
the mixer residual `wide_write` for all three FP32 wide streams, stores the
updated streams back to global, and then computes the immediately following
FFN `wide_read_rmsnorm_v4` mix, sum of squares, reduction, normalized BF16
output and optional S8K activation image in registers, preserving the exact
operation order. Before: separate `k_wide_write_v4` launch plus
`k_wide_read_rmsnorm_v4` launch and a reread of 36 KiB streams per block;
after: one launch per block (40 blocks/token). Env
`STRATA_NC_WIDE_FUSE_WR=0` restores the old two-kernel path; default on.

Validation:
- `STRATA_NC_DET_W2=1`, off vs on, final binary, 890 teacher-forced
  positions: top1/5/10=1.0, KL both dirs 0.0, max abs logit diff 0.0,
  CE/perplexity identical (`results-opt/phase3/widefuse_bitexact.json`).
- Three alternating raw256 pairs, chunk192 (A=off, B=on):
  A 170.89/170.47/170.77 tok/s (median **170.77**),
  B 173.06/173.10/173.15 tok/s (median **173.10**) => **+2.33 tok/s /
  +1.36%**; every on run above every off run (`results-opt/phase3/widefuse_ab/`).
- Round-21 default-path self-repeat (`STRATA_NC_DET_W2=1`, fused ON in both
  runs, final binary, 890 positions): bit-identical, top1/5/10=1.0, KL0,
  max abs logit diff0, CE/perplexity equal (`fused_self_detw2.json`).
- `ctest`: 4/4 passed after the change.
- End-to-end chat scenario (prompt1032+gen256, chunk192, MTP off, same fixture
  as `run_chat_final.sh`), single run with fused kernel:
  prefill **1825.77 tok/s** (1032 tok/0.565s), decode **170.15 tok/s**
  (256 tok/1.499s), 100% VRAM hits (`chat256_widefuse.*`) versus earlier
  round single run prefill1825.16/decode167.41: decode +1.64% end-to-end,
  prefill unchanged within noise.
This is production default ON, no precision change; the opt-out is the env
var above. Combined with fused Q4 prep, decode improves on both paths.
Cross-block fusion (FFN wide_write + next block mixer norm) was considered
and left unfused: the next MoE block's auxiliary shortcut-norm/router on
copy_stream can only start after streams are updated, so moving mixer norm
into the preceding FFN write kernel would delay the overlapped router launch
by the norm duration on 28 MoE layers per token; the measured win above is
kept within-block only.

## 6. Final regression gate (round 17)

On the final pushed binary (`b6c3831d` tree; source clean on server):

- `ctest --output-on-failure` (HIP_VISIBLE_DEVICES=0,1): **4/4 passed**
  (`nc_tier_policy_test`, `nc_tp_phase_policy_test`, `nc_idx8_test`,
  `nc_tp_ar_stress`; GPU label 0.80 s).
- Default no-`--chunk` auto load: `Loaded TP=2+EP=2 in 26.40s ... chunk=192`;
  raw128 greedy decode `pp 2 tok ... tg 128 tok in 0.743s (170.89 tok/s)`,
  100% VRAM expert hits, `WALL=27.63 s`, no OOM/fallback lines
  (`results-opt/phase3/final_default_raw128.*`).
- Numerical suite with `STRATA_NC_DET_W2=1`, final binary vs itself,
  `--no-reference-repeat --skip-generation --chunk 128`, 890 positions:
  top-1/top-5/top-10 = **1.0**, KL both directions **0.0**, max abs logit
  diff **0.0**, CE/perplexity identical (`final_detw2_self.json`, capture
  wall 37.2/37.1 s). This confirms fused activation prep, float extension,
  auto-load/fallback changes and diagnostics did not perturb the validated
  deterministic math path.

Remaining open work is unchanged: production optimized column-major W2
migration (prototype/high-sparsity validation done, not integrated), native
gfx1100 layouts beyond current WMMA, and further prefill/Krater gap work.
MTP/EAGLE, graph replay, naive/row-Q8/wide-norm experiments were measured
and rejected; defaults stay unchanged.

## 7. Reproduction commands

Build (server, source tree synced at the fixed commit):

```
cmake --build /home/decode/AI/strata-rdna3/build-nemochonk-phase-compact --target strata-nemochonk-pr nc_tp_ar_stress -j 16
cd /home/decode/AI/strata-rdna3/build-nemochonk-phase-compact
LD_LIBRARY_PATH=/opt/rocm/core-10.2/lib:/opt/rocm/lib HIP_VISIBLE_DEVICES=0,1 ctest --output-on-failure
./nc_tp_ar_stress 100 196608
STRATA_NC_AR_SYNC=1 ./nc_tp_ar_stress 40 196608
./nc_tp_ar_bench 500
./nc_tp_peer_bench 300
./nc_q4_ar_bench 1500
```

Fused-prep bit-exactness (reference and candidate are the same binary with
different per-side env):

```
.venv/bin/python rdna3/nemochonk-tp/tools/numerical_suite.py \
  --reference build-nemochonk-phase-compact/strata-nemochonk-pr \
  --candidate build-nemochonk-phase-compact/strata-nemochonk-pr \
  --no-reference-repeat --skip-generation --chunk 128 \
  --env STRATA_NC_DET_W2=1 \
  --reference-env STRATA_NC_Q4_FUSED_PREP=0 --candidate-env STRATA_NC_Q4_FUSED_PREP=1 \
  --workdir /tmp/ncsuite_fusedprep --report .../results-opt/phase3/fusedprep_bitexact.json
```

Fused-prep raw256 A/B pairs: script `run_fusedprep_ab.sh` in the server build
`results-opt/` (env as chunk A/B, `STRATA_NC_Q4_FUSED_PREP=0|1`, chunk192,
`--ids 1,21424 --gen 256`); logs in `results-opt/phase3/fusedprep_ab/`.

Numerical suite (fixed default repeats and exact W2):

```
.venv/bin/python rdna3/nemochonk-tp/tools/numerical_suite.py \
  --reference build-nemochonk-phase-compact/strata-nemochonk-pr \
  --candidate build-nemochonk-phase-compact/strata-nemochonk-pr \
  --extra-reference-repeats 1 --chunk 128 --skip-generation \
  --workdir /tmp/ncsuite_arfix --report .../results-opt/phase3/arfix_self.json

.venv/bin/python rdna3/nemochonk-tp/tools/numerical_suite.py \
  --reference build-nemochonk-phase-compact/strata-nemochonk-pr \
  --candidate build-nemochonk-phase-compact/strata-nemochonk-pr \
  --no-reference-repeat --skip-generation --chunk 128 \
  --env STRATA_NC_DET_W2=1 --workdir /tmp/ncsuite_detw2 \
  --report .../results-opt/phase3/detw2_self.json
```

Profile raw64 (env matches Phase 2; script retained on server as
`results-opt/run_prof_phase3.sh`):

```
rocprofv3 --kernel-trace --memory-copy-trace --output-format csv \
  --output-directory results-opt/prof-decode-p3 -o raw64 -- \
  ./strata-nemochonk-pr --model "$MODEL" --ids 1,21424 --gen 64 \
  --gpus 2 --tp 2 --ctx 8192 --chunk 128 --mtp 0 --cuda-graph 0 \
  --cpu-threads 32 --reasoning low --temp 0 --kv bf16
.venv/bin/python .../tools/analyze_decode_profile.py \
  --kernel-csv results-opt/prof-decode-p3/raw64_kernel_trace.csv \
  --copy-csv results-opt/prof-decode-p3/raw64_memory_copy_trace.csv \
  --json results-opt/phase3/decode_profile.json
```

Chunk192 bench/raw256 and spill commands: use `--chunk 192` with
`STRATA_NC_TP_SPILL=0 STRATA_NC_TP_SPILL_STAGE=20`; for spill256 set
`STRATA_NC_TP_SPILL=16 STRATA_NC_TP_SPILL_STAGE=10
STRATA_NC_SPILL_DECODE_RING=1` and pass
`--expert-profile tools/nemochonk.eprof.mixed`. Scripts/raw `.out/.err` remain
in `results-opt/` and `results-opt/phase3/` on the server build share.
