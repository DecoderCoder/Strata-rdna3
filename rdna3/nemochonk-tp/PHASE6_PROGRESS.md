# Phase 6 progress checkpoint

Updated: 2026-12-28 (final validation)

## Git / artifacts / binary

- Branch `perf/nemochonk-phase`; preserved base `4fdb3674` plus existing docs
  commits `b2277de7` and `21760f4c`; Phase 6 implementation commit
  **`9018e0764b8821aa8bba0600a513f07348c7f5cf`** (pushed to fork
  `DecoderCoder/Strata-rdna3`). A final docs-only commit records the completed
  validation/hashes on top of it; implementation binary hash is
  `ce3c0048123e47aec20d9f5c57508322bc87a487c8dd598b13f78ea3a1ce9604`.
- Frozen corrected Phase 5 reference: `results-opt/phase6/ref-phase5-4fdb3674`
  SHA-256 `69f2c534f4a4a24d98dbaf8e6dfae85d7c7122210560701125ac233f9c6c5b81`
  (Release, ROCm 10.2, gfx1100, clean `4fdb3674` source).
- Final candidate binary `build-nemochonk-phase-compact/strata-nemochonk-pr`
  built from this commit; default GPU routing plan is active for chunk rows
  `T >= 1024`; `STRATA_NC_GPU_PLAN=0` forces the CPU plan.
- Production services stayed stopped; model GGUF untouched; server source
  synced with local tree.

## Hardware

- Both RX 7900 XTX gfx1100 present (`0000:23:00.0` PowerColor,
  `0000:4a:00.0` Sapphire), 25.75 GB each; kernel `7.0.0-48-generic`, amdgpu
  `7.2.3.31700000`, srcversion `E2D5B1AADC9CCDF8C90B651`. VFCT Sapphire bus
  mismatch (35 vs 74) remains and was not modified. No bus-loss/AER/ring
  timeout during runs; temperatures ~26–72 °C; root disk ~7.9–8.0 GiB free.

## Completed implementation

- GPU-resident MoE routing plan kernels: local-expert histogram, exclusive
  prefix, per-256-route chunk histogram/prefix, deterministic stable scatter
  with reverse route map, deterministic per-category resident/batch descriptor
  and compact task builder, parallel deterministic token→task mapper.
  `nc_moe_plan_test` (11 scenarios) verifies bitwise equivalence with legacy
  CPU plan; `nc_adaptive_dispatch_test` verifies bitwise parity of adaptive
  MT1/4/8 vs MT8 (CTest **8/8 passed**).
- Adaptive per-group dispatch (BF16 MT1 ≤16, MT4 17–64, MT8 65–128; W2 MT8
  for ≤16; FP16 tile128 mode3 per-group threshold; `STRATA_NC_ADAPTIVE_DISPATCH=0`
  disables). Microbench 256-group CSV under
  `results-opt/phase6/adaptive_bench_g256.csv`; Hamburg distribution padded
  efficiency 81.77% useful vs ~52.9% uniform MT8.
- Planner executes on dedicated plan stream after router event, overlapping
  attention/shared FFN; host descriptor uploads eliminated. Plan scratch
  (~0.7 MiB chunk4096, ~1.6 MiB chunk16384) is allocated only after expert
  pools, only for Tmax≥1024, released during phase decode and restored on
  return to prefill (spill-group restore bug fixed).
- Prefill spilled-expert stage cache with slot remapping and safe invalidation;
  measured reuse on Hamburg 57 hits / 190.5 MB saved (~0.55% H2D).
  `STRATA_NC_PREFILL_STAGE_CACHE=0` restores always-copy.
- Instrumentation `STRATA_NC_PLAN_PROFILE=1` (+ GPU plan work event timing) and
  `STRATA_NC_ROUTE_STATS_PATH` distribution CSV; reproducible phase6 scripts
  under `tools/phase6/`.

## Priority-0 phase-reentry GPUVM fault (root cause fixed)

- Frozen reference/candidate numerics with phase residency enabled crashed
  after 631 positions immediately before 4096-token `long_context_amber`
  prefill; AMDGPU permission faults / GPUVM page faults on one/both GPUs.
- Root cause: GDP WY chose `g.d_gdp_wy = g.d_moe_inter` (owner 3; dense_q8
  leaves d_fp8_deq null and d_idx_scores < wy_min). `tp_phase_resize_scratch`
  freed/reallocated `d_moe_inter` for decode T=1 and restore T=4096 without
  rebinding `d_gdp_wy` or updating `gdp_wy_bytes`/`moe_inter_bytes`. Next long
  prefill wrote through released VRAM.
- Fix: `GpuCtx::gdp_wy_owner` + `idx_scores_bytes`; after every reallocation
  pass refresh `moe_inter_bytes=target_T*K*I*2` and rebind `d_gdp_wy` for
  owners 1/2/3 (owner3 to new `d_moe_inter` with new bytes). Audited all Ctx
  pointer aliases: only d_gdp_wy aliases; d_fp8_deq/d_idx_scores stable for
  process lifetime. Plan scratch restore ownership also fixed
  (`phase_has_spill_groups`) and lazy plan stream/scratch/events for T<1024.
- Regression `tools/phase6/phase_reentry_regression.sh`: custom two-prompt
  >4160-token run in one process -> `enter_decode=2 restore_prefill=1`,
  stderr_bad=0; 890-position suite with chunk4096/spill40/stage12/phase
  residency enabled -> rc0, 890/890 positions both sides, journal GPUVM/fault
  check clean since test start. Corrected reference
  `results-opt/phase6/ref-phase5-corrected-aliasfix` SHA-256
  `ce3c0048123e47aec20d9f5c57508322bc87a487c8dd598b13f78ea3a1ce9604`
  (= final candidate; use STRATA_NC_GPU_PLAN=0 for CPU-plan path). Frozen
  reference not overwritten; do not rerun it with phase residency enabled.
- TP correctness: GPU plan ranks>0 broadcast rank0 top-k via peer copy after
  rank0 router event (pinned-host fallback), matching CPU plan semantics.

## Correctness findings (Priority 0)

- Frozen baseline reproduced: 3025.02 tok/s, 8.029 s, retrieval true; repeat
  of same frozen binary/config returned retrieval false 3050.47 tok/s, 7.962 s.
- `chunk2048/spill20/stage10` false 3280.83 tok/s/7.403 s and `tile128_unrounded`
  mode4 false 3299.35 tok/s/7.361 s; no OOM/fallback.
- Teacher-forced synthetic 211 positions: c2048 vs baseline top1 0.9953,
  KL 3.62e-4; mode3 top1 1.0 KL1.94e-4; mode4 top1 1.0 KL1.89e-4. Real
  Hamburg first-token baseline self-repeat KL≈1.77/top1 mismatch/max≈7.49;
  failures within comparable drift (KL2.3–3.4). Conclusion: baseline
  long-chunk prefill/retrieval is nondeterministic/chaotic; no evidence of
  OOB/corruption; mode4 remains rejected/opt-in; deterministic prefill fix
  remains open for Phase 7.

## Scheduling profile (Hamburg fastest, 168 dispatches)

- CPU plan: host total7924.1 ms; router wait1724.3 ms; clear+buckets28.2 ms;
  resident plan/upload/launch56.4 ms; spill plan/prefetch/upload/launch61.7 ms;
  spill descriptor sync wait6050.7 ms; uploads9060 calls/425.3 MB; active host
  excluding waits≈149 ms (~0.89 ms/dispatch).
- GPU plan: total6756.7–6940.1 ms, wait6683–6855 ms (GPU backpressure);
  active host excluding wait**73.0 ms** (~0.43 ms/dispatch); zero descriptor
  upload calls/bytes. Plan stream elapsed 3326.7 ms total (both ranks, includes
  contention), mean19.8 ms/dispatch median21.1 ms; pure routing_plan kernels
  679.1 ms raw-sum both agents (5.8% of trace raw kernel sum; builders
  ~0.18–0.41 ms/call after parallel token mapper).

## Profiling before/after (rocprofv3, profiled wall)

- Frozen ref `phase6_ref`: window8818.4 ms; union busy5437.4/5423.9 ms
  (61.66/61.51%); idle gaps3381/3394 ms; raw sum5458.5/5425.2 ms.
- Candidate `phase6_gpu2`: window7545.6 ms; union busy5495.4/5508.7 ms
  (72.83/73.00%); overlap366/438 ms; idle gaps2050/2037 ms; routing_plan679 ms;
  dense Q4 WMMA2499, expert W21577, attention1248, GDP1045, sparse indexer1030,
  expert W1989, norm655, hipblas649, sparse top-k/sort479/478, all-reduce139 ms.
  Copy/exposed transfer details in trace summary JSONs.

## Final measurements (unprofiled unless noted)

- BF16 Hamburg chunk4096/spill40/stage12 3 alternating pairs: ref median
  **2990.33 tok/s / 8.122 s**, candidate **3485.58 tok/s / 6.968 s**
  (**+16.6%**, **−14.2% duration**); first token latency38.70→37.71 s;
  VRAM23.976→23.965 GiB; RSS8.895→8.996 GiB; phase transition331.8→403.0 ms.
- Mode3 experimental 2 pairs (before mapper speedup): ref3217.8→cand3617.9
  tok/s (**+12.4%**), duration7.55→6.71 s; chunk8192 one pair ref2797.4→
  cand3658.0 tok/s (**+30.8%**), 8.682→6.639 s.
- Resident chunk256/spill0 final: ref2509.90/2464.06/2393.31 vs cand
  **2503.55/2468.92/2396.34** tok/s at1K/4K/8K (actual chunk256, ±0.3%).
- Raw256 **171.57** tok/s, raw1024 **169.86** (actual chunk192); chat
  1032+256 prefill **2231.58** tok/s/decode**167.80** tok/s (actual chunk192).
- Phase synthetic chunk16384/spill72/stage16: 16K **3785.96**, 28.65K
  **3604.23**, 32.7K **3527.39** tok/s vs Phase5 2905.9/2781.4/2754.9
  (~+28–30%); actual chunk16384.
- Transfer volume (spill stats): frozen baseline H2D 36.0438 GB/10784 copies
  +6.7381 GB phase reload; final candidate with cache 34.1787 GB/10226 copies
  +6.7381 GB reload; candidate cache-off34.3692 GB/10283 copies; cache saved
  190.5 MB (0.55%) / 57 hits. Prefill copy span baseline2421.7 ms vs candidate
  ~1908–1969 ms under stats. TP2 all-reduce preserved Phase 3 fix, stress test
  pass, raw~139 ms both agents in final trace.

## Validation status / pending

- CTest 8/8 pass; structural/bitwise plan and adaptive dispatch tests pass.
- 890-position teacher-forced suite final results: `phase_reentry` with
  phase residency enabled passed 890/890 both sides, top1 98.88%, mean KL_ab
  0.01976, max|Δlogit|14.20 (worst long_context pos4097); corrected CPU-plan
  self-repeat top1 99.44%, mean KL_ab0.004545, max|Δlogit|11.13 (first
  divergence pos4341) shows pre-existing long-chunk drift. Phase-off vs old
  frozen ref (`numerics_phase6.json`) top1 97.64%, mean KL0.0446. Kernel journal
  clean since final regression start; custom reentry enter_decode=2,
  restore_prefill=1, stderr_bad=0. Long-prefill position labels beyond this
  890-position run remain Phase 7 work.
- Post-correctness final binary Hamburg single run 3482.29 tok/s/6.974 s
  (within 0.1% of 3-pair median); final CTest **8/8 passed** on final build;
  final binary/corrected-reference SHA-256
  `ce3c0048123e47aec20d9f5c57508322bc87a487c8dd598b13f78ea3a1ce9604`
  (`results-opt/phase6/final_binary_sha256.txt`). Also fixed plan-buffer reuse
  event (`ev_plan_reuse`) between layers and synchronized rank0 top-k broadcast
  for TP correctness.
- Retrieval predicate unstable even on frozen baseline; repeated-run/logit
  parity criterion documented in PHASE6.md.
- Remaining bottlenecks/Phase 7: dense Q4 WMMA, attention, sparse indexer/
  top-k/sort, GDP, W2 geometry; deterministic long-chunk reduction; more
  effective frequency-aware spill cache/admission; phase transition overhead
  (~70 ms); no unsafe communication sync removal attempted.
