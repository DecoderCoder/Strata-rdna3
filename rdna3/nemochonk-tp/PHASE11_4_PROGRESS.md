# Phase 11.4 progress — adaptive MTP/EAGLE-3 and suffix policy

Status: in progress. Server fresh health check passed on the new boot; implementation built and
CPU/GPU smoke-verified; full CTest 15/15 passed. Long alternating benchmark matrix is running.
No GPU workload is started unless the fresh PCI/kernel check is clean; production services remain stopped.

## Fresh server health before any GPU work (read-only evidence)

- 2026-12-29T16:29Z, boot `73e71653-2f5e-4a7e-8ea0-f59e6c1d14db`, uptime 3 min,
  Linux `7.0.0-48-generic`, load ~1.6 (3 min average).
- Running and on-disk AMDGPU srcversion `F7075501F3E1157C040AC50` (the strict-bus VFCT trial
  driver). Both cards enumerate and their PCI config first 64 bytes read normal (`0x1002:0x744c`):
  - `0000:23:00.0` PowerColor `148c:2422`, VBIOS `113-APM6238-100`
  - `0000:4a:00.0` Sapphire `1da2:e471`, VBIOS `113-4E4710U-T96`
  Journal showed no `device lost from bus`, ring timeout, GPU reset/recovery, PCIe AER/DPC
  events on this boot. No D-state tasks, no open `/dev/kfd` or render nodes, no running jobs.
  `rocminfo` reports two `gfx1100` agents (96 CU each); `rocm-smi` reports both RX 7900 XTX
  with the two distinct VBIOS images; 125 GiB RAM, 118 GiB available, 0 swap used.
- Evidence saved under server `results-opt/phase11_4/health/{health_initial.txt,smoke_off,smoke_direct}`.
  Short MTP-off smoke (gen8) and short `STRATA_NC_VERIFY_DIRECT=1` d2 smoke (gen16) both rc0;
  fresh kernel journal after each had no fault entries. All subsequent GPU runs are sequential.

## Baseline freeze and source provenance

- Local checkout `D:\LLM\Strata\Strata-rdna3`, branch `perf/nemochonk-phase`; starting HEAD
  `cb356d22` (expected Phase 11.3 implementation `f989cf12`; docs/tools commit `4cd056ea`;
  three later non-engine VFCT installer/documentation commits `3904bf64`, `09e449bf`, `cb356d22`
  preserved). Second worktree `Strata-rdna3-tp2` untouched at `2d75f80c`.
- Pre-change executable frozen byte-for-byte before rebuild at server
  `results-opt/phase11_4/baseline/strata-nemochonk-pr.baseline-3c5281e5`,
  SHA-256 `3c5281e5367b851d227c7cfa41417c467d5f22854afacf227f7cc8e5e0aff9a7`
  (matches expected Phase 11.3 final). Source hashes/flags in
  `results-opt/phase11_4/baseline/initial_provenance.txt`.
- Build `/home/decode/AI/strata-rdna3/build-nemochonk-phase-compact`, Release `-O3 -DNDEBUG`,
  HIP clang `/opt/rocm/core-10.2/lib/llvm/bin/clang++`, gfx1100, `LD_LIBRARY_PATH=/opt/rocm/core-10.2/lib:/opt/rocm/lib`,
  `HIP_VISIBLE_DEVICES=0,1`. No new downloads/checkpoint conversion/training; weights frozen.

## Implemented (committed `2fd94bc0`, `feat(nemochonk-tp): add adaptive MTP and suffix policy`)

- `nc_mtp_policy.hpp`: deterministic bounded CPU-testable controller. Actions: loaded single-token
  off (depth 0), neural EAGLE-3 depth 1..cap, or suffix proposal length 1..cap. Chooses highest
  predicted committed tokens/ms from conditional prefix survival probabilities, capped depth by
  requested `--mtp-depth`, context capacity and remaining output budget. Cost cells are bounded by
  source/depth/greedy-vs-sampled/coarse context regime; full round time includes draft, verify,
  sync, rollback, refresh and suffix catch-up. Winsorized EMA, conservative priors, minimum
  evidence, 4% hysteresis, 2-round immediate loss cooldown, bounded neural/suffix re-probes,
  suffix match-length/available-length buckets, optional forced schedule for diagnostics, and
  compact optional trace/summary. No workload/prompt/language/token-id keyed decisions.
- `nc_engine_tp.inc`: opt-in `--mtp-policy auto` integration; legacy path preserved when absent.
  Loaded zero still runs target forward with drafter loaded so hidden taps/MTP KV catch-up stay
  current (switching back is valid; measured separately from unloaded `--mtp 0`). Real suffix
  proposal with EAGLE-3 three taps now reconstructs committed MTP cache slots from verified
  target rows: saved previous hidden in `d_mtp_x` for the anchor, then `d_fused_h` rows for
  accepted draft tokens (plain MTP uses `d_final_h`); rejected proposals never enter state.
  One proposal source per round; suffix selected skips the neural draft. Added one-time
  verify-direct dispatch/fallback log, and an end-of-round stream sync only in opt-in auto mode
  so measured round cost includes rollback/refresh/state catch-up; controller overhead ~0.0002-0.001 ms/round
  in smokes.
- CLI/HTTP: `--mtp-policy legacy|auto` parsed and documented; `--mtp-policy` wins over legacy
  `--mtp-adaptive`; `--mtp-depth` is the max neural/suffix verification depth cap in auto;
  `--lookup` enables suffix candidates; `--mtp-sample 0` bypasses MTP/lookup for sampled decode;
  `--mtp 0` stays unloaded default. Added exact output-budget + emitted-token hooks in CLI/HTTP
  (EOS/excess/stop tokens not counted as emitted). No prompt contents in normal logs.
- CPU tests: new `nc_mtp_policy_test` (synthetic profitable/unprofitable histories, low/high
  switches, partial observations, all accepted counts 0..5 for depths 1..5, caps/short requests,
  forced `off -> d2 -> suffix -> d3 -> off -> d1`, suffix match/avail buckets, noisy timers,
  cooldown/re-probes, reset, and replay of the real 61-round Phase 11.3 d3 timing trace).
  Extended `nc_spec_sampling_test` with exact all-accepted-counts 0..5 + replacement/bonus checks
  under filtered point-mass proposals. CTest: **15/15 passed** (14 prior + new policy test).

## Verified so far

- Greedy forced mixed schedule `off,d2,suffix,d3,off,d1`, raw repeating prompt gen64, profile C,
  EAGLE-3 three-tap + suffix real hits (match 28/32, accepted prefix 4/4 etc), output byte-identical
  to unloaded MTP-off (`6d2d388c...` vs off). No kernel fault entries.
- Greedy auto + suffix (`--mtp-policy auto --lookup 3`, depth cap 5), raw repeating prompt gen64,
  profile C: policy moved into suffix at round 3 and spent 10 rounds at suffix (50/50 accepted,
  time ~153 ms), output byte-identical to off (`6f6dd426...`). Earlier auto without suffix on the
  same prompt climbed d1->d4 on 100% acceptance and matched off. No faults.
- Forced/raw tests exercised full acceptance, partial rejection, off/neural/suffix consecutive
  rounds, rollback, and output-budget truncation at generation end.
- Policy tuning note: first auto run displayed 150.7 tok/s because a single rejected round
  triggered backoff on every zero-accept round (47/91 rounds off). Tuned generic economic-loss
  detection uses posterior expected tokens/ms and a 3-round zero-accept streak, plus bounded
  off re-probes; synthetic CPU test updated but still requires immediate backoff when a loss is
  detected. Single fresh-process check on C English gen128 stripped prompt: auto5 166.56 tok/s,
  57 neural rounds / 13 off / 70 total, 2 backoffs, 51.4% draft acceptance, hash `0709357f...`
  matching fast off; fixed d2 ~168 tok/s. Invalid script/partial benchmark runs (missing
  `STRATA_NC_EAGLE3=1`, then pre-tuning policy) were stopped/moved under `discarded_*` and are
  not used as results. Also fixed multi-token CLI `[nc][timing]` which previously reported
  `steady_steps=0` for MTP rounds; now reports round/token counts and effective per-token ITL
  plus round percentiles (verified: d3 run `steady_rounds=58 steady_tokens=127`, nonzero ITL).
- Benchmark commands no longer use `/usr/bin/time -v`, whose wrapper echoed prompt bytes in
  stderr; prompt bytes remain only in local command metadata/raw stdout, not engine logs.
- **C English gen128, 3 alternating pairs complete** (`results-opt/phase11_4/bench_english_C`,
  all 24 runs rc0, output hash `e3d1ec6d…`, 3/3 each equal to unloaded off):
  off median 149.81 [149.45,150.10] tok/s (aggregate 150.94); loaded0 142.92
  [142.65,142.96] (agg 143.98); fixed direct d2 168.16 [165.38,168.17] (agg 168.57,
  50.0% acceptance); d3 164.76 [164.53,165.03] (agg 166.02, 40.2%); legacy adaptive 171.94
  [171.85,172.12] (agg 173.29, 51.6%); new auto5 169.57 [169.31,169.87] (agg 170.89, 53.2%,
  11/68 off rounds, 1 backoff, 0.032 ms total controller overhead over 68 rounds); suffix-only
  lookup 148.87 [148.84,148.95] (no suffix hits on this natural English output, slightly slower);
  combined auto5s 169.23 [168.86,169.63] (agg 170.59, 53.2%, also no suffix hits). Auto5 is
  +13.2% vs unloaded off and within ~1.5% of best fixed d2 (and > d2 median). Loaded-zero gap
  vs unloaded off is -4.6% (unloaded off stays faster when no speculation is used).

## Final measured status

- Final binary SHA-256 `07ccd9ab95803c60ff9466030fce8c438afa91c45301eca5ee836e7d2826db10`;
  final CTest **15/15 passed** (`logs/ctest_final2.log`; the immediately preceding rerun
  omitted `LD_LIBRARY_PATH` and failed 4 GPU tests on runtime loader, not code, then
  passed with the established ROCm env).
- C English 3-pair all 8 modes done: auto5 median **169.57** vs off149.81, d2 168.16
  (+13.2% vs unloaded off, within 1.4% of legacy adaptive/best fixed). Loaded0 142.92
  (-4.6% vs off). All greedy hashes identical.
- C JSON 3-pair all 8 modes done: off149.64, loaded0 142.51, d2 190.89, d3 197.55,
  adapt199.09, auto5 187.12, suffix-only166.24, auto5s186.91; all hashes identical.
  Suffix-only 20/35 accepted, 3.86 tok/step, +11% vs off. Auto5 is 5.3% below best
  fixed d3 (misses 5% goal narrowly, reported honestly).
- Broad: Russian off152.16/loaded0 144.94/d2 153.16/d3 141.64/auto149.97/auto5s151.90
  (auto5s -0.2% vs off, all hashes `daeba17a…`); multi-turn (31 tok EOS) off142.34/
  loaded0 135.78/d2 182.09/d3 189.83/auto170.51/auto5s170.63 (auto misses 5% goal on
  short predictable request); sustained English 256→208 EOS off151.73/loaded0 144.76/
  **d2 156.83** (missing Phase11.3 point filled)/d3 144.18/auto156.60/auto5s154.07.
- Profile A 3 pairs all hashes `3a4dd151…`: off142.77, d2 156.58, auto5 153.06 (-2.25%
  vs d2, +7.2% vs off), auto5s150.80. C parity preserved.
- Writes sampled seed42 all six: aggregate off145.89, d2 145.31, auto5s152.03 (2400
  tokens each column); edit auto204.11 vs off145.11, json149.38, reasoning1 151.17,
  reasoning2 141.89, new_code140.67, prose138.90. Extra seeds43/44 on edit and JSON
  done (edit auto201.93/205.15, json180.86/153.57).
- Phase resident: off/auto5s/forced runs rc0 on Hamburg 24,287 high reasoning,
  `ctx32768/chunk8192/bf16/spill64/stage16/ring1`, phase-resident/krater/fast_reload/
  GPU_plan env verified. Prefill 24287, transition153.880 ms auto (off210.006), no
  reverse transitions, layout dense1.76/kv+scratch2.68/EP18.93 GiB per rank, 256 MiB
  safety; output final strict `...34236`; forced d1..d5 exercised T=2..6 verify under
  phase-resident decode with identical off hash `9586210f…`.
- Near32K prompt30,734 tokens (`f6806da9…`) and 64K BF16 cap64k_off rc0 prefill6.944s.
- HTTP/SSE: prefix hit cached28/30 (TTFT95.12→51.12 ms), cancellation recovered,
  stop no leak, max length exact8, server stopped no listener. O3 actual tested
  fractions 0/45.45/65.77/84.47/97.94/100% (requested 0/45/69/86/95/100), round
  p50 10.7–11.4 ms; diagnostic only.
- Final health `health/health_final.txt` clean; no GPU processes/fd/listener/jobs,
  no kernel fault entries, boot73e71653, candidate srcversion retained. All artifacts
  under server `results-opt/phase11_4/`; report `PHASE11_4.md`. Final git push pending
  for documentation commit.
