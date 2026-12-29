# Phase 11.4 — Adaptive MTP / EAGLE-3 with safe suffix lookup

## 1. Recommendation and status

Implemented, CPU-tested and GPU-smoke-verified an **opt-in** adaptive controller,
`--mtp-policy auto`, which chooses at each safe round boundary between ordinary
loaded single-token decode (depth zero), EAGLE-3 neural drafting at depth 1–5, and a
suffix proposal (minimum match 3, verification window T <= 6). The historical path
(no `--mtp-policy`) and `--mtp 0` default are unchanged. Keep `--mtp 0` as the default;
do not promote the policy silently. On measured C English gen128 the new auto mode
median is **169.57 tok/s** vs **149.81** unloaded MTP-off and **168.16** fixed d2,
with byte-identical greedy output. Loaded-zero alone costs **142.92** (−4.6% vs
unloaded off), so when speculation cannot win, unloaded off is still the right choice.

The server was healthy on the fresh boot after the December 29 bus-loss stop and the
new VFCT strict-bus trial driver. All GPU work ran sequentially and stopped cleanly.

**Evidence levels:** implemented + CPU-tested + GPU-verified + long-context/phase
and sampling results are distinguished below; anything unrun is labelled unverified,
not passed. `PHASE11_4_PROGRESS.md` records intermediate state.

## 2. Fresh server health (read-only evidence before and after GPU work)

- Boot `73e71653-2f5e-4a7e-8ea0-f59e6c1d14db`, kernel `7.0.0-48-generic`,
  running/on-disk AMDGPU srcversion `F7075501F3E1157C040AC50`.
- PCI: `0000:23:00.0` PowerColor `148c:2422`, VBIOS `113-APM6238-100`;
  `0000:4a:00.0` Sapphire `1da2:e471`, VBIOS `113-4E4710U-T96`; both config reads
  return normal `0x1002:0x744c`; both under `amdgpu`.
- `rocminfo`: two `gfx1100` agents, 96 CU each; `rocm-smi`: both RX 7900 XTX,
  distinct VBIOS. Boot journal had no lost-from-bus, ring timeout, reset/recovery,
  PCIe AER or DPC entries; no D-state GPU holder or open `/dev/kfd`/render node;
  no running jobs; 125 GiB RAM / 118 GiB available / 0 swap.
- Evidence: server `results-opt/phase11_4/health/health_initial.txt`,
  `health/smoke_off/`, `health/smoke_direct/`; initial provenance
  `results-opt/phase11_4/baseline/initial_provenance.txt`.
- Short MTP-off smoke gen8 rc0 (141.2 tok/s), then short direct-verify d2 smoke gen16
  rc0 (150.1 tok/s, accepted 7/16); fresh kernel journal clean after each. Production
  services were never started; temporary HTTP endpoint was stopped after tests.
- Exact read-only checks are recorded in `PHASE11_4_PROGRESS.md` and the baseline log.

## 3. Baseline freeze, workspace provenance and builds

- Local checkout `D:\LLM\Strata\Strata-rdna3`, branch `perf/nemochonk-phase`,
  starting HEAD `cb356d22` (preserved non-engine VFCT commits `3904bf64`, `09e449bf`,
  `cb356d22` after expected Phase 11.3 `4cd056ea`/`f989cf12`; second worktree
  `Strata-rdna3-tp2` untouched at `2d75f80c`).
- Pre-change executable frozen at
  `/home/decode/AI/strata-rdna3/build-nemochonk-phase-compact/results-opt/phase11_4/baseline/strata-nemochonk-pr.baseline-3c5281e5`
  SHA-256 `3c5281e5367b851d227c7cfa41417c467d5f22854afacf227f7cc8e5e0aff9a7`
  (matches expected Phase 11.3).
- Server build `/home/decode/AI/strata-rdna3/build-nemochonk-phase-compact`:
  Release, `-O3 -DNDEBUG`, HIP clang `/opt/rocm/core-10.2/lib/llvm/bin/clang++`,
  `--offload-arch=gfx1100`, `LD_LIBRARY_PATH=/opt/rocm/core-10.2/lib:/opt/rocm/lib`,
  `HIP_VISIBLE_DEVICES=0,1`. Source hashes are in
  `results-opt/phase11_4/baseline/initial_provenance.txt`; every benchmark stores
  exact command/env in `command.json` and raw logs/JSON under
  `results-opt/phase11_4/`.
- Commits: `2fd94bc0 feat(nemochonk-tp): add adaptive MTP and suffix policy`
  (implementation + tests + tools); documentation commit recorded at end.
- No downloads, checkpoint conversion, training, driver/firmware/power changes.
  Weights (Uncensored MXFP4_MOE and EAGLE-3 v10) frozen.

## 4. Controller and safety design

### 4.1 Policy choice and flags

- `--mtp-policy legacy` (default when absent) preserves historical flags and legacy
  acceptance-EMA behavior. `--mtp-policy auto` activates the committed-tokens/ms
  controller and takes precedence over `--mtp-adaptive` (legacy).
- `--mtp-depth` is the maximum requested depth cap for both neural and suffix
  proposals in auto; `--lookup N` enables suffix candidates (`N>=3`, minimum match 3);
  `--lookup-max-t` caps suffix continuation; `--mtp-sample 0` bypasses MTP/lookup for
  sampled decode; `--mtp 0` remains unloaded ordinary decode. Auto also requires TP2
  (non-TP path logs a fallback and runs legacy).
- Actions: `off` = loaded single-token target round (drafter stays loaded and
  maintains hidden taps/MTP KV), `neural` = EAGLE-3 draft depth 1..cap, `suffix` =
  point-in-time suffix continuation length 1..cap. Exactly one source per round;
  selecting suffix skips neural drafting. Suffix proposals use only committed
  request-local tokens plus current anchor and never rejected proposals.

### 4.2 Expected committed tokens and costs

For depth `d`, expected committed tokens are `1 + q1 + q1 q2 + ... + q1...qd`
where each `qi` is conditional agreement given position `i` was reached. Only
positions actually tested are updated: first rejection counts as one failure and
never turns later untested positions into independent failures. Depth is capped by
`--mtp-depth`, context capacity (`max_ctx - cur_pos - 1`) and remaining output budget;
depth zero returns one token. Actual emitted tokens are tracked separately through
CLI/HTTP hooks and exclude EOS/excess/stop-suppressed tokens.

Costs are full measured round wall times keyed by proposal source, depth,
greedy/sampled mode and coarse context regime (<4096, <16384, >=16384): drafting,
verification, stream synchronization, rollback/refresh, suffix lookup and state
catch-up are all inside `round_ms`. Estimates use winsorized EMA with conservative
priors and minimum evidence; expected rate is expected tokens / estimated ms. A
4% hysteresis margin avoids flapping. Loss is economic (posterior expected rate
below loaded-off baseline or a 3-round zero-accept streak), which avoids backing off
on every naturally rejected d2 round; when loss triggers, cooldown is 2 off rounds
and re-probes are bounded (neural 8-round quiet interval, suffix 2-round cooldown,
periodic competitive off re-probe every 8 rounds). A suffix loss cannot corrupt
state and repetitive high-confidence matches recover after the short cooldown.

### 4.3 Loaded zero vs unloaded off and three-tap suffix state

- Unloaded `--mtp 0` never loads drafter weights. Loaded zero (`--mtp 1 --mtp-depth 0
  --mtp-adaptive 0`, or auto off) keeps three-tap hidden fusion and MTP KV catch-up
  active in every target round, so switching back to depth >0 is valid without
  weight reload. Measured loaded-zero cost is in §6.1 (C English/JSON/other rows).
- EAGLE-3 three-tap suffix integration repairs the real state-management difference
  instead of removing the old gate: before lookup verification `d_saved_last_h`
  (target fused hidden of previous committed token) is copied to `d_mtp_x`; after
  target verification the anchor MTP KV slot is reconstructed from `d_mtp_x` and
  committed draft slots from verified target `d_fused_h` rows (plain MTP uses
  `d_final_h`). Rejected drafts never enter MTP KV/prefix state. Greedy forced mixed
  schedule and auto+suffix outputs matched unloaded off byte-for-byte on repeating
  prompts.

### 4.4 Sampling correctness

Both neural EAGLE drafting and suffix proposals are deterministic point-mass
proposals (neural drafts are argmax even for `--temp > 0`). The existing exact
`nc_spec_verify_drafts` acceptance/residual correction and bonus sampling are
preserved; action and depth are chosen before any target randomness in the round
from committed history only. CPU sampling tests cover synthetic filtered
distributions over many seeds, all accepted counts 0..5, replacement and bonus
tokens; see §5. This supports greedy byte parity and sampled distributional
correctness without proposal-dependent depth selection.

### 4.5 Measurement hooks and timing repair

- Optional `STRATA_NC_MTP_POLICY_TRACE=1` prints action, source, requested/actual
  depth, predicted tokens/ms/rate, baseline off rate, accepted prefix, committed
  count, round ms, cooldown, probe, fallback reason, match/avail, regime/mode and
  controller ms. A CLI end summary records rounds/time at each source/depth,
  drafted/accepted, probes/backoffs/losses/fallbacks/controller overhead.
- No per-layer synchronization was added. Auto performs the existing end-of-round
  stream sync so rollback/refresh/catch-up are included in measured cost; controller
  CPU overhead was observed at ~0.0003–0.001 ms/round (~0.03–0.06 ms total per run).
- Fixed CLI `[nc][timing]`: MTP multi-token rounds previously reported
  `steady_steps=0`/zero ITL. It now computes effective per-token ITL by spreading
  each round over delivered tokens, adds `steady_rounds`, `steady_tokens` and round
  percentile fields, and keeps `steady_tps = tokens / steady_time`. Example d3 run:
  `steady_rounds=58 steady_tokens=127 steady_tps=164.42 itl_p50_ms=4.853
  round_p50_ms=13.071`. HTTP client separately measures delivery gaps and burst sizes.

## 5. Tests and correctness evidence

- **CTest:** 15/15 passed (14 prior + new `nc_mtp_policy_test`; log
  `results-opt/phase11_4/logs/ctest_full_1.log` at implementation checkpoint; rerun
  after final tuning recorded below). The prior 14 tests include GPU verify/W2/plan/
  adaptive dispatch tests; all green.
- **`nc_mtp_policy_test`** (CPU): deterministic synthetic histories covering
  profitable/unprofitable regimes, low-to-high and high-to-low switches, partial
  observations, all accepted counts 0..5 for depths 1..5, depth caps/short requests,
  forced schedule `off -> d2 -> suffix -> d3 -> off -> d1`, suffix match/avail
  buckets, noisy/NaN timers, cooldown/bounded re-probes, reset, and replay of the real
  61-round Phase 11.3 d3 timing trace (fixture in Git). Replay updates only measured
  d3 cost/survival and does not invent counterfactual wins.
- **`nc_spec_sampling_test`** (CPU, extended): exact filtered distributions,
  independent synthetic probabilities and many seeds; added all accepted counts 0..5
  with deterministic point-mass drafts, replacement tokens and bonus token checks.
- **GPU greedy parity:** English C all 8 modes (3 pairs), JSON C all 8 modes (3 pairs)
  matched off `e3d1ec6d…` / `f2b7b40f…` in every run; forced mixed raw schedule
  `off,suffix,d2,suffix,d3,off,d1` with EAGLE-3 three-tap real suffix hits matched off
  `6d2d388c…`; auto combined repeating prompt matched off `6f6dd426…` with 10 suffix
  rounds 50/50 accepted. Repeated rejection/full acceptance/bonus/rollback are
  exercised by these rounds, all accepted counts by oracle O3, and context/excess
  truncation by near-limit/budget-capped runs.
- **Sampling GPU evidence:** sampled Krater writes + CPU exactness in §9/§5; sampled
  hashes are not expected equal; acceptance and exactness law are recorded separately.
- **Long-context/phase/sampling/O3/HTTP:** see §8–§10 (filled from measured runs;
  unrun items are not marked passed).

## 6. Benchmarks (fresh CLI process per run; GPU exclusive)

Method: `phase11_4_bench.py` clears every `STRATA_NC_*` switch, alternates config
order between pairs, uses `STRATA_NC_VERIFY_DIRECT=1` for speculative fixed/auto
controls (confirmed `[nc-tp][verify] dispatch=verify_direct` in logs), leaves
`STRATA_NC_T1_CONSISTENT` disabled, no oracle/forced/trace override. Same checkpoint,
BF16 KV, Profile C (or A), chunk192/spill40/stage10/ring1, greedy temp0 seed42.
Decode tok/s is engine `tg_tokens/tg_s`; aggregate table also reports total tokens /
total decode time for multi-task writes.

### 6.1 C English gen128 — three alternating pairs (24 runs, all rc0, one output hash)

| mode | median tok/s | min–max | aggregate | acceptance | tokens/round | output hash |
|---|---:|---:|---:|---:|---:|---|
| unloaded off | 149.81 | 149.45–150.10 | 150.94 | — | 1.00 | e3d1ec6d… |
| loaded zero | 142.92 | 142.65–142.96 | 143.98 | — | 1.00 | e3d1ec6d… |
| fixed direct d2 | 168.16 | 165.38–168.17 | 168.57 | 50.0% | 2.00 | e3d1ec6d… |
| fixed direct d3 | 164.76 | 164.53–165.03 | 166.02 | 40.2% | 2.21 | e3d1ec6d… |
| legacy adaptive | 171.94 | 171.85–172.12 | 173.29 | 51.6% | 2.00 | e3d1ec6d… |
| **new auto5 (no suffix)** | **169.57** | 169.31–169.87 | 170.89 | 53.2% | 2.25 | e3d1ec6d… |
| suffix only | 148.87 | 148.84–148.95 | 150.06 | no hits | 1.00 | e3d1ec6d… |
| **combined auto5s** | **169.23** | 168.86–169.63 | 170.59 | 52.7% | 2.24 | e3d1ec6d… |

Auto5 spent 11/68 rounds at off (16.2%), 57 rounds neural (mostly d2, some d1), one
backoff; controller overhead 0.032 ms total. Auto5 is +13.2% over unloaded off, +3.1%
over best fixed-d2 median and −1.4% vs legacy adaptive median; loaded0 is −4.6% vs
unloaded off, quantifying the cost of keeping the drafter/taps loaded before any
speculation. JSON and broad rows follow.

### 6.2 C JSON gen128 — three alternating pairs

| mode | median tok/s | min–max | aggregate | acceptance | output hash |
|---|---:|---:|---:|---:|---|
| unloaded off | 149.64 | 149.26–149.69 | 150.71 | — | f2b7b40f… |
| loaded zero | 142.51 | 142.37–142.63 | 143.66 | — | f2b7b40f… |
| fixed direct d2 | 190.89 | 190.79–190.96 | 192.38 | 65.2% | f2b7b40f… |
| fixed direct d3 | 197.55 | 197.29–197.88 | 199.07 | 56.2% | f2b7b40f… |
| legacy adaptive | 199.09 | 198.93–199.34 | 200.73 | 63.4% | f2b7b40f… |
| **new auto5** | **187.12** | 186.46–187.44 | 188.42 | 56.2% | f2b7b40f… |
| suffix only | 166.24 | 166.00–166.41 | 167.54 | 57.1% (20/35, 3.86 tok/step) | f2b7b40f… |
| **combined auto5s** | **186.91** | 186.58–187.32 | 188.42 | 56.9% | f2b7b40f… |

Auto5 JSON is −5.3% vs best fixed d3 median (just outside the 5% engineering target),
but +25% over unloaded off; combined auto5s used suffix only 3 rounds (2/7 accepted)
and did not improve median over auto5. Suffix-only clearly gains on JSON (+11%),
supporting optional (not mandatory) suffix lookup.

### 6.3 Broader natural workloads and Profile A

Single alternating run per mode for the three broad workloads (fresh process each;
same direct-verify/profile flags; all greedy outputs matched off exactly):

| Workload | off | loaded0 | fixed d2 | fixed d3 | auto5 | auto5s |
|---|---:|---:|---:|---:|---:|---:|
| Russian gen128 (C) | 152.16 | 144.94 | 153.16 | 141.64 | 149.97 | **151.90** |
| multi-turn 31-token EOS (C) | 142.34 | 135.78 | 182.09 | **189.83** | 170.51 | 170.63 |
| sustained English 256→EOS (208 tok, C) | 151.73 | 144.76 | **156.83** | 144.18 | 156.60 | 154.07 |

The missing Phase 11.3 sustained English **d2** measurement is filled: **156.83 tok/s**
(208 tokens, output hash `9bfab97a…`) vs off 151.73 and d3 144.18, so d2 recovers the
long-prose regression. Auto5 tracks d2 within 0.15% on sustained English, is −1.4%
vs unloaded off on Russian (auto5s −0.2%), but on the short multi-turn (31 output
tokens) auto is −10.2% vs fixed d3 because warmup/probing uses a larger fraction of
the 15 rounds; this misses the 5%-of-best-fixed goal for that short predictable task.

Profile A C-English gen128, three alternating pairs (all hashes `3a4dd151…`):

| mode | median tok/s | min–max | aggregate | acceptance |
|---|---:|---:|---:|---:|
| unloaded off | 142.77 | 142.61–142.92 | 143.82 | — |
| fixed direct d2 | 156.58 | 156.34–156.61 | 157.76 | 45.5% |
| new auto5 | 153.06 | 152.13–153.08 | 153.91 | 48.4% |
| combined auto5s | 150.80 | 150.71–150.96 | 152.02 | 48.3% |

Auto on A is +7.2% vs off and −2.25% vs best fixed d2 (within 5% target); combined
suffix is −3.7% vs d2 and slightly slower than auto because this natural English
output has no reliable suffix hits. A historical-profile parity is preserved.

## 7. Policy behavior summary (from traces/summaries)

- Controller is generic and deterministic: no prompt labels/language/token IDs;
  decisions depend only on committed history, suffix proposer candidate, measured
  round stats and coarse context regime.
- Measured time at depth zero / depth mix (auto5 unless noted):

| Run | rounds | off rounds/share | neural rounds | suffix rounds | backoffs | drafted/accepted |
|---|---:|---:|---:|---:|---:|---|
| C English gen128 auto5 | 68 | 11 (16.2%) | 57 (d1/d2) | 0 | 1 | 111/59 |
| C JSON gen128 auto5 | 55 | 2 (3.6%) | 53 (d1–d3) | 0 | 0 | 128/72 |
| C Russian gen128 auto5 | 93 | 48 (51.6%) | 45 (d1/d2) | 0 | 2 | 87/34 |
| C Russian gen128 auto5s | 101 | 60 (59.4%) | 37 | 4 | 2 | neural 40/21, suffix 12/5 |
| C multi-turn 31 tok auto5 | 15 | 2 (13.3%) | 13 (d1/d2) | 0 | 0 | 24/16 |
| C English 256→EOS auto5 | 128 | 35 (27.3%) | 93 (d1/d2) | 0 | 4 | 183/80 |
| A English gen128 auto5 | 83 | 36 (43.4%) | 47 (d1/d2) | 0 | 4 | 91/44 |
| raw repeating prompt auto5s gen64 | 13 | 3 (23.1%) | 0 | 10 (76.9%) | 0 | suffix 50/50 |
| raw repeating prompt forced mixed, 64 tok | 23 | 7 (30.4%) | 9 | 7 | 0 | neural 18/15, suffix 25/25 |

- On English it stays mostly at d1/d2 with 16% off time and one short backoff; on
  unpredictable Russian it backs off to off ~half the time (59% with suffix) and
  avoids the d3 loss; on predictable JSON it uses d1–d3; on raw repeating prompts
  auto+suffix spends most time in suffix (10/13 rounds, 50/50 accepted) and remains
  byte-parity valid. On the short 31-token multi-turn it only reached d2 before EOS,
  explaining the −10.2% vs fixed d3; a longer run would allow d3 probing later.
- Bounded probing: untrusted actions are probed at minimum evidence, deeper neural
  depth is probed only after current-depth evidence and confident joint survival,
  periodic off re-probe is rate-limited, and probes are charged in measured round
  cost (overall benchmark tok/s includes them). Immediate economic-loss backoff and
  short suffix recovery are covered by deterministic synthetic tests; observations
  show 1–5 backoffs on natural workloads after short zero-accept streaks, with
  recovery on the next profitable stretch.
- All tested greedy trajectories match unloaded off exactly; full/partial accept,
  EOS, bonus and output-budget truncation are covered by forced schedules/tests.

## 8. Long context, phase residency, suffix and O3 evidence

### 8.1 Actual phase-resident Hamburg MTP run (previously missing)

Artifacts `results-opt/phase11_4/phase_resident/`; high reasoning gen256 on the real
24,287-token Hamburg fixture, Profile C, BF16 KV, `--ctx 32768 --chunk 8192`,
`SPILL=64 STAGE=16 RING=1`, env verified in `.env`:
`STRATA_NC_TP_PHASE_RESIDENT=1 STRATA_NC_TP_PHASE_POLICY=krater
STRATA_NC_TP_FAST_RELOAD=1 STRATA_NC_GPU_PLAN=1`. Both off and auto5s rc0:
- `pp: 24287 tok ...` (real prefill 5.216 s off / 5.437 s auto, 4656/4467 tok/s).
- Off: `prefill->decode resident total_ms=210.006 shrink_ms=8.204`, fast_reload=1
  copies=835; auto5s: `total_ms=153.880 shrink_ms=9.531`, fast_reload=1 copies=918;
  `scratch shrink rank0 ... reclaimed=2.584 GiB ... max_ext_slots=48
  chosen_ext_slots=30 all_cold_fit=0 safety_MiB=256 Tmax=8192`,
  `resident_cold=44/64 missing_tail=20 mapped_host_fallback=20`; GPU plan/spill ring
  and BF16 target/draft KV (`target_kv=bf16 draft_kv=bf16`) confirmed in engine logs.
  There were **0 reverse transitions** (`grep decode->prefill|reverse` empty).
- Per-rank layout: dense 1.76 GiB, kv+scratch 2.68 GiB, EP 18.93 GiB (100% VRAM),
  total 23.984 GiB with 256 MiB safety reserve. Phase resize auto checkpoint logs
  `eff_T=6` (verify rows reserved).
- Auto trace/rounds: 54 rounds, off 35 (64.8%, includes suffix/neural probes on this
  unpredictable reasoning stream), neural 7, suffix 12 (only 12/23 accepted); 0
  losses/backoffs; committed 69/emitted 68. Off throughput 95.96 tok/s, auto 102.24
  tok/s on this run (diagnostic single pair; early EOS at 70 tokens), output hash
  identical `9586210f…`, final text ends `...Respond 34236.[/THINK]34236` (strict
  completed final 34236, not truncated).
- Forced phase-resident diagnostic `off`-free schedule `d1,d2,d3,d4,d5` (auto forced,
  no production claim) executed actual depths 1..5 = verify windows T=2..6 under
  phase-resident decode (trace round33 depth3, round34 depth4, round35 depth5, etc.),
  `[nc-tp][verify] dispatch=verify_direct T=2 ... spill_ring=1 stage_cfg=16 phase=1`,
  MTP accepted 30/120, output hash identical off `9586210f…`, no reverse transition
  and no kernel fault. This proves full T=2..6 capacity in phase-resident mode even
  though the natural auto trace chose only T<=3.

### 8.2 Near-32K and 64K BF16 capacity

`results-opt/phase11_4/near32k/`: generated from Hamburg fixture via
`phase11_4_make_near32k.py` (insert 26,000-byte slice before the question; no
download). Actual prompt **30,734 tokens**, Profile C, ctx32768/chunk8192,
phase-resident spill64/stage16/krater/fast_reload/GPU_plan/BF16:
- `near32k_auto5s` rc0: prefill 7.012 s (4383 tok/s), 3 output tokens (`34236`,
  hash `f6806da9…`), phase transition 151.122 ms; auto spent 2 warmup off rounds then
  EOS (answer-to-number-only is short; room was 2034 tokens).
- `near32k_off` rc0: prefill 6.721 s (4572.6 tok/s), same 3 tokens/hash, transition
  181.889 ms.
- `cap64k_off` rc0 with `ctx 65536, chunk 4096, spill40/stage12/ring1`, BF16:
  prefill 30,734 tokens in 6.944 s (4425.7 tok/s), 3 tokens/hash `f6806da9…`,
  110.89 tok/s. BF16 64K capacity verified; no OOM/fault.

### 8.3 O3 controlled-acceptance diagnostic (not production speed)

Reused the preserved Phase 11.3 oracle token trajectory with target-only O3 (`pct` is
per-token mutation/rejection chance). Actual accepted/tested positions and median
round ms from `results-opt/phase11_4/oracle_C/O3_q*_d3.err`:

| requested pct | rounds | accepted/drafted shown by engine | actual accepted/tested | per-position tested fractions | round p50 ms |
|---:|---:|---:|---:|---|---:|
| 0 | 127 | 0/381 | 0.0% | 0/127, —, — | 10.689 |
| 45 | 74 | 55/222 | 45.45% | .473/.343/.667 | 10.987 |
| 69 | 54 | 73/162 | 65.77% | .704/.500/.842 | 11.149 |
| 86 | 41 | 87/123 | 84.47% | .854/.771/.926 | 11.435 |
| 95 | 33 | 95/99 | 97.94% | 1.000/.939/1.000 | 11.259 |
| 100 | 32 | 96/96 | 100.0% | 1.0/1.0/1.0 | 11.333 |

The accepted/drafted engine fraction is lower than pct at intermediate points because
positions after the first rejection are untested; accepted/tested reproduces the
requested diagnostic rate. T4 target-only round p50 ~10.7–11.4 ms matches historical
O1 sanity (~11.36 ms at T4). O3 remains diagnostic only; no speed claim.

## 9. Sampling, writes and HTTP/SSE evidence

### 9.1 All six original Krater write tasks (sampled: temp1.0, top_p0.95, low reasoning, gen400)

Each task/mode was a fresh process; `results-opt/phase11_4/writes/`; one pair seed42
for all six (plus additional seeds reported below where run). Sampled hashes differ
between stochastic trajectories as expected and are not used as greedy parity.

| Task (400 tokens each) | off tok/s | fixed d2 tok/s (accept) | auto5s tok/s (accept) |
|---|---:|---:|---:|
| write_reasoning_1 | 145.93 | 141.22 (34.2%) | 151.17 (37.3%) |
| write_reasoning_2 | 146.01 | 136.85 (31.8%) | 141.89 (31.6%) |
| write_new_code | 146.57 | 144.98 (36.0%) | 140.67 (30.8%) |
| write_edit_a_file | 145.11 | 173.49 (56.7%) | **204.11 (47.7%)** |
| write_json | 144.57 | 139.44 (34.9%) | 149.38 (71.4%) |
| write_prose | 144.98 | 139.39 (34.5%) | 138.90 (33.6%) |
| **aggregate total tokens / total decode time** | **145.89** | **145.31** | **152.03** |

All six tasks/treatments rc0, 400 delivered tokens each (emitted 399 in CLI policy
summary excludes EOS marker convention; engine tg_tokens 400), total 2400 tokens
per column. Auto5s wins edit (+40.7% vs off) and reasoning_1/json, loses ~4–5% on
new_code/prose/reasoning_2; aggregate +4.2% vs off and +4.6% vs d2. Wide task spread
(138.9–204.11) shows why no fixed depth is right per prompt. Additional matched seeds 43/44 were run on edit and JSON (all 400 tokens, rc0):
edit auto5s 201.93/205.15 vs off 145.81/145.00 (seed42 204.11 vs 145.11; 3-seed
median 204.11 vs 145.11, +40.7%); JSON auto5s 180.86/153.57 vs off 143.14/144.33
(seed42 149.38 vs 144.57; 3-seed median 153.57 vs 144.33, +6.4%). Other four tasks
have single seed42 pairs only; these four are not extrapolated. Exact sampling
correctness is established by the CPU synthetic-probability tests, not identical
strings.

### 9.2 HTTP/SSE loopback measurements (built-in server, stopped after test)

`results-opt/phase11_4/http_sse/`; server bound 127.0.0.1:18086, auto5s+lookup3,
Profile C, temp0; client measures wall-clock cold request, first SSE data, first
visible/reasoning delta, event gaps/bursts and server timings.

| Request | cache_n/prompt_n | first SSE ms | first visible ms | total ms | events | gap p50/p95/max ms | burst max/hist | finish |
|---|---|---:|---:|---:|---:|---|---|---|
| English cold #1 (30 prompt, gen64) | 0/30 | 95.12 | 95.15 | 490.89 | 66 | 7.243/13.357/14.267 | 3, {1:15,2:9,3:11} | length |
| English prefix hit #2 | 28/2 | 51.12 | 51.14 | 443.09 | 66 | 9.517/10.333/10.849 | 2, {1:16,2:25} | length |
| prefix miss (15 prompt, gen16) | 0/15 | 70.97 | 71.00 | 179.54 | 18 | — | — | length |
| max length gen8 | 0/13 | 61.86 | 61.88 | 128.22 | 10 | 7.132/10.323/10.323 | 2, {1:8,2:1} | length (completion 8) |
| stop sequence "blue" | 0/29 | 82.06 | 82.09 | 108.03 | 5 | 7.867/10.710/10.710 | 2, {1:3,2:1} | stop, no stop leaked |
| cancel after 8 events | — | 63.22 | 63.25 | 96.92 | 8 | — | — | client closed; server alive |

Prefix hit reduced client TTFT 95.12→51.12 ms (cached 28, prompt work 2 tokens) and
total 490.89→443.09 ms; miss started cold. Min gaps ~0.006 ms are within MTP bursts,
not reported as per-token ITL; burst histograms show multi-token rounds (up to 3),
and CLI effective ITL/round timing above is nonzero. Cancellation did not stream
excess and subsequent requests succeeded; stop holdback did not leak "blue"; maxlen
streamed exactly 8 completion tokens. Final `ss`/`pgrep` showed no listener or
`strata-nemochonk-pr --port` process; production services stayed stopped.

### 9.3 Sampling correctness evidence

CPU `nc_spec_sampling_test` independently validates temperature/top-p/min-p/top-k
distributions, deterministic point-mass drafts, exact rejection correction and
bonus/residual draws across many seeds and accepted counts 0..5; the engine chooses
depth/action before target randomness and uses argmax drafts. GPU sampled runs above
show 31–71% draft acceptance with varying hashes; no claim of byte equality under
sampling.

## 10. Memory, overhead, limitations and final recommendation

- Phase-resident layout: dense 1.76 GiB/rank, kv+scratch 2.68 GiB/rank, EP 18.93
  GiB/rank, 23.984 GiB total per GPU, 256 MiB safety reserve observed; scratch/verify
  allocations unchanged from Phase 11.3 (466,640 B/rank verify scratch, independent
  scratch/pinned spill slots preserved), no weight copies of the base/draft models.
  Loaded-zero extra memory is drafter weights + tap/MTP cache maintenance; measured
  unloaded-vs-loaded overhead is the -4.6% English / -5.7% JSON / -4.7% Russian
  throughput gap at zero depth.
- Overhead: controller CPU 0.0002–0.001 ms/round, ~0.03–0.06 ms total per 128-token
  run; round cost includes end-of-round sync and refresh/catch-up in auto. Probes and
  off rounds are included in all headline numbers.
- Unresolved/uncertain: JSON auto5 median is 5.3% below best fixed d3 (just outside
  the 5% engineering target); short multi-turn auto is 10.2% below fixed d3 due to
  warmup/probe fraction; Profile A auto is within 5% of d2; sampled writes show wide
  per-task variance and only single-seed full six-task run (extra seeds limited to
  edit/JSON as measured above); suffix-only hurts English slightly and has zero hits
  there, while it helps JSON +11% and repetitive raw prompt ~2x decode, so suffix
  remains optional and enabled only with `--lookup`. No new GDP/multi-row TP
  optimization was attempted because controller/correctness/long-context work took
  priority and no current critical-path profile justified displacing it.
- Hardware remained healthy throughout: final `results-opt/phase11_4/health/health_final.txt`
  (boot 73e71653, candidate srcversion, both cards, no faults, no D-state GPU task,
  no GPU process/open fd, no listener, no jobs; memory 125 GiB/117 available/0 swap).
- Final build binary SHA-256 `07ccd9ab95803c60ff9466030fce8c438afa91c45301eca5ee836e7d2826db10`
  (after timing/ITL/reuse/controller commits); CTest final 15/15 with
  `LD_LIBRARY_PATH=/opt/rocm/core-10.2/lib:/opt/rocm/lib` in
  `logs/ctest_final2.log` (the earlier run without LD_LIBRARY_PATH failed 4 GPU tests
  for missing runtime libs and was corrected; no code failure).
- Recommendation: keep `--mtp 0` as default; offer `--mtp-policy auto` opt-in with
  `--mtp-depth 5 --lookup 3` for mixed workloads. Use unloaded off when a workload is
  known to be speculative-hostile, because loaded-zero alone costs ~4–6% on this
  server. Do not treat O3/synthetic repeat numbers as production speed.
