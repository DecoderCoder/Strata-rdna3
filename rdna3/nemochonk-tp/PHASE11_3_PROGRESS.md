# Phase 11.3 progress — fast multi-token verification

Status: opt-in spill-aware batched verification MoE is implemented, tested
(14/14 CTest) and beats fast MTP-off on English, JSON, multi-turn and Profile
A real generation with byte-identical greedy outputs. Final report
`PHASE11_3.md` is written. GPU work stopped early on 2026-12-29 ~14:15 UTC
after a hardware `device lost from bus` fault on GPU 0000:23:00.0 during an
MTP-off write task; evidence is preserved and remaining runs were cancelled
per the Phase 11.3 stop rule.

## Baseline freeze

- Local branch `perf/nemochonk-phase`, revision `b089021f`.
- Frozen executable:
  `results-opt/phase11_3/baseline/strata-nemochonk-pr.baseline-927e0b6a`
  (SHA-256 `927e0b6a9aa436cabef929cb327d6fc4466a3f4da9b97b66187b9df436907cfc`).
- Build directory `/home/decode/AI/strata-rdna3/build-nemochonk-phase-compact`
  (Release, HIP compiler `/opt/rocm/core-10.2/lib/llvm/bin/clang++`, gfx1100).
- Frozen source SHA-256 recorded in
  `results-opt/phase11_3/baseline/metadata.txt`; commands/environment scripts
  under `tools/phase11/phase11_3_*`.
- Fresh frozen-binary oracle controls (English C spill40/stage10/ring1):
  O1 d1 120.01 tok/s (128 tok/1.058 s), O1 d3 202.28 tok/s (0.628 s),
  O2 d1 113.20 tok/s (1.122 s), O2 d3 180.26 tok/s (0.705 s), all outputs
  hash `fa168e7455eee4a5…`. Stored in
  `results-opt/phase11_3/baseline/oracle/summary.txt`.

## Implementation

Commit `f989cf12` (`perf(nemochonk-tp): add batched spill-aware verify MoE`):

- New `nc_mxfp4_experts_gpu_verify_direct` behind reversible
  `STRATA_NC_VERIFY_DIRECT=1`, active only for actual verify windows
  `verify_lm_mode>=2`, `T=2..6`, spill ring/phase-resident config, profiles
  A/C. Disabled under `STRATA_NC_T1_CONSISTENT=1` and `STRATA_NC_DET_W2=0` so
  existing strict-parity oracle/fallback evidence stays intact.
- GPU-only bounded planner (`T*K<=60`, `stage<=64`): keeps logical IDs
  untouched, resolves physical slots through `d_tp_slot_map`, deduplicates
  resident/cold experts across positions, pins every referenced ring hit and
  pending transfer before any LRU eviction, copies each unique cold miss once,
  and routes overflow to the existing pinned mapped-host pointer (no eviction
  of live slots). No router metadata D2H copy in the normal fast path.
- Batched W1 and W2 verification kernels reuse decoded weight loads/scales
  across rows of the same local physical expert. Profile C column W2 uses a
  two-row union-mask kernel with per-row masks and exact same integer sum /
  per-block FP32 scale order; profile A row-major W2 reuses weights with the
  same `dot32_mxfp4_bf16` / warp tree as T1. Both write independent per-task
  FP32 partials and use fixed-order K reduction (no cross-token atomics).
- Execution is launched on `copy_stream` from the mixer stage and overlaps
  attention/mixer + shared FFN; main stream waits `ev_routed_done` before
  the packed f32+bf16 all-reduce. Ring state and compute share the same
  ordered stream, so next-layer planner cannot overwrite a live slot.
- Fixed per-rank verify scratch (`~470 KiB/rank`, independent of Tmax):
  groups/subgroups/task arrays 64 entries, copy descriptors 64, meta 16,
  partials `6*K*L` fp32, column hq `6*K*128*36` bytes, plus existing T1
  `d_expert_partials` unchanged. Allocated in `tp_load` on both ranks and
  tracked in `allocs` so phase shrink/restore does not alias it.

## Correctness evidence so far

- New `nc_verify_moe_test` (CTest GPU): 29 PASS cases — CPU-mapped planner
  for empty/remote, resident repeated, distinct, skew T2..T6, all misses,
  stage-1/stage/stage+1 cold counts, T*K>stage few unique, all rows same cold
  experts, overflow, pin-before-LRU, phase extension/host, LRU wrap/repeated
  reuse/alternating ring+phase sequence; plus kernel partials/latent vs
  deterministic `direct_t1` for profile C column W2, profile A row W2, ring
  hit+miss+overflow mapped-host, phase extension+host+remote, and T2..T6.
- Full CTest: **14/14 passed** (`results-opt/phase11_3/ctest_verify_direct_3.log`).
- Whole-demo greedy hash matches fast MTP-off exactly:
  - English C `0709357fb25b7591…` for off, new d1..d5.
  - JSON C `f2b7b40fc129af86…` for off, new d1..d5.
  - English A `3a4dd151690c9e9a…` for off, new d2/d3.

## Measured so far (single fresh-process runs, profiled off; headline
interleaved rounds pending)

English C spill40/stage10/ring1, gen128, temp0 seed42, 2xRX7900XTX:

| Mode | tok/s | tg_s | accepted/drafted | tok/round | hash match off |
|---|---:|---:|---|---:|---|
| MTP off | 150.19 | 0.846 | — | 1.00 | — |
| new d1 | 159.92 | 0.794 | 50/78 | 1.64 | yes |
| new d2 | 167.91 | 0.756 | 64/128 | 2.00 | yes |
| new d3 | 157.09 | 0.808 | 67/183 | 2.10 | yes |
| new d4 | 152.54 | 0.833 | 72/224 | 2.29 | yes |
| new d5 | 136.40 | 0.931 | 72/280 | 2.29 | yes |

Old fallback d3 was 97.12 tok/s (1.308 s) with hash `fa168e74…`; new path is
157.09 tok/s (+61.7% vs old MTP, +4.6% vs fast off) and matches fast-off hash.

JSON C gen128:

| Mode | tok/s | tg_s | accepted/drafted | tok/round | hash match off |
|---|---:|---:|---|---:|---|
| MTP off | 149.86 | 0.847 | — | 1.00 | — |
| new d1 | 170.20 | 0.746 | 55/73 | 1.75 | yes |
| new d2 | 194.41 | 0.653 | 72/110 | 2.31 | yes |
| new d3 | 196.37 | 0.647 | 81/144 | 2.69 | yes |
| new d4 | 187.80 | 0.676 | 82/180 | 2.82 | yes |
| new d5 | 170.85 | 0.743 | 83/220 | 2.89 | yes |

Profile A English gen128:

| Mode | tok/s | tg_s | accepted/drafted | tok/round | hash match off |
|---|---:|---:|---|---:|---|
| MTP off | 142.41 | 0.892 | — | 1.00 | — |
| new d2 | 156.39 | 0.812 | 61/134 | 1.91 | yes |
| new d3 | 144.08 | 0.881 | 64/195 | 1.98 | yes |

Traced English C d3 (`STRATA_NC_MTP_ROUND_TIMING=1`): round median nearby
12.7 ms (draft ~1.8, target_submit ~4.0, verify_wait ~6.5-7.1,
rollback/refresh 0.08 or 0.44 ms), versus old 21.6 ms round
(draft 1.916, submit 18.302, wait 1.100, rollback 0.306). Host submit now
returns early and the device wait dominates; whole-round break-even at
observed 2.10 tok/round vs 150.19 off is ~13.98 ms, so new round is below
break-even.

## Interleaved headline rounds (fresh process per run, 3 pairs, all switches cleared)

English C spill40/stage10/ring1, gen128 (`bench_english_C/results.json`):

| Tag | median tok/s [min,max] | tg_s | acceptance | tok/round | output hash |
|---|---:|---:|---:|---:|---|
| off | 149.95 [149.58,150.08] | 0.85 | — | 1.00 | e3d1ec6ded36070b |
| d2_verify | 167.60 [167.21,168.18] | 0.76 | 50.0% (64/128) | 2.00 | e3d1ec6ded36070b |
| d3_verify | 164.52 [164.45,164.73] | 0.77 | 40.2% (70/174) | 2.21 | e3d1ec6ded36070b |
| d4_verify | 150.23 [149.62,150.37] | 0.84 | 31.1% | 2.25 | e3d1ec6ded36070b |

JSON C gen128 (`bench_json_C/results.json`):

| Tag | median tok/s [min,max] | tg_s | acceptance | tok/round | output hash |
|---|---:|---:|---:|---:|---|
| off | 149.62 [149.59,149.89] | 0.85 | — | 1.00 | f2b7b40fc129af86 |
| d2_verify | 190.62 [190.47,191.10] | 0.67 | 65.2% (72/110) | 2.30 | f2b7b40fc129af86 |
| d3_verify | 197.60 [197.54,197.89] | 0.64 | 56.2% (81/144) | 2.69 | f2b7b40fc129af86 |

All three headline C configs use the same fresh-process CLI prompt bytes
(for bench script the prompt file read includes its trailing newline, hence
English acceptance 50.0% vs stripped-prompt 50.0/2.00 for d2 and 40.2/2.21
for d3; hashes match exactly within each prompt).

## New fast-arithmetic oracle controls (C, stripped English prompt)

Clean trajectory generated from fast MTP-off gen320:
`results-opt/phase11_3/oracle_C/english_fast_C_320.ids` (1283 bytes); off gen128
output hash `0709357fb25b7591…`. Every O1/O2 output hash matches it and every
acceptance is 100%:

| T | depth | O1 target-only round ms (tok/s) | O2 full round ms (tok/s) | O1 submit/wait ms | O2 draft/rollback ms |
|---:|---:|---:|---:|---|---|
| 2 | 1 | 9.209 (210.73) | 10.209 (190.84) | 4.145 / 4.899 | 0.571 / 0.344 |
| 3 | 2 | 10.306 (277.31) | 11.975 (240.45) | 3.929 / 6.195 | 1.172 / 0.431 |
| 4 | 3 | 11.358 (338.53) | 13.590 (284.31) | 4.155 / 6.974 | 1.756 / 0.468 |
| 5 | 4 | 12.492 (378.23) | 15.361 (309.43) | 4.549 / 7.694 | 2.357 / 0.505 |
| 6 | 5 | 13.797 (404.09) | 17.416 (323.54) | 5.197 / 9.202 | 2.951 / 0.554 |

Previous baseline O1/O2 ideal tok/s (from Phase 11 report): T2 113.19/16.52 ms,
T3 148.21/18.16, T4 180.79/19.50, T5 203.74/20.86, T6 221.09/22.34 ms O1;
whole-round O2 17.52/19.90/21.93/23.95/26.08 ms. New O1 target-only stretch
milestones met: T2 9.21<10, T4 11.36<11.5, T6 13.80<16 ms.

## Long context (control only — requested phase-resident rerun blocked by fault)

A 24,277-token Hamburg control ran with `ctx32768 chunk8192` and spill64/stage10
ring1 (the attempted phase-resident env block did not propagate through the
remote quoting, so this was NOT the requested phase-resident configuration):
load 36.7 s, prefill 5.47 s (4441.8 tok/s), off/new-d3 both hash
`f6806da99e3199bd…`, EOS after 3 tokens; layout dense 1.76 GiB, kv+scratch
2.68 GiB, EP 18.40 GiB per rank, RSS 13.8 GB. Phase-resident planner/kernel
mapping is covered by CTest, but the full engine 32K phase-resident MTP run
was not completed before the GPU bus-loss stop.

## Broad coverage before fault

- Russian: off 152.34, d2 153.71, d3 141.45 tok/s; off/d2/d3 hash equal
  `daeba17a…`.
- Multi-turn: off 142.54, d2 182.65, d3 190.88 tok/s; hashes equal
  `cbb09138…`.
- English 208-token sustained (to EOS): off 151.93, d3 144.30 tok/s
  (1.87 tok/round); hashes equal `9bfab97a…`.
- JSON old fallback d3 negative control: 133.70 tok/s, hash `8d376404…`.
- Profile A interleaved (3 pairs): off 142.10 median, d2 165.62 median;
  hashes equal `95d00b25…`.
- Sampled Krater write tasks (temp1.0 top_p0.95 gen400 reasoning low):
  reasoning1 off146.23 / d2 141.97 (35.0%,1.70); reasoning2 off145.79 /
  d2 149.12 (40.7%,1.81); new_code off146.64 / d2 144.58 (36.0%,1.72).
  Hashes differ under sampling as expected; acceptance recorded.

## Hardware fault and stop

At 2026-12-29 ~14:15 UTC, during the MTP-off `write_edit_a_file` task,
kernel logs reported `amdgpu 0000:23:00.0: device lost from bus!`,
SMU bus errors, `GPU reset begin`, `GPU reset end with ret = -19`,
`GPU Recovery Failed: -19`; lspci showed `Unknown header type 7f`. The
process was stuck in D state with ~21 GiB VRAM held, timed out at 300 s.
Per the Phase 11.3 stop rule, all GPU tests were stopped immediately; no
reboot, driver, firmware or model change was attempted. Evidence preserved
under `results-opt/phase11_3/faults/` (kernel log, timestamp, rocm-smi,
lspci, stalled write log). O3 repetition, remaining write tasks, English
256 d2, 64K probe and a correctly-env phase-resident engine run were not
executed after the fault; existing Phase 11 O3/Phase 10 evidence is
preserved untouched.
