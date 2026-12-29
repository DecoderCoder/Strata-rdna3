# Phase 11.3 — Fast multi-token verification (2–6 positions)

## Recommendation

Enable the new spill-aware batched verification path for native MTP on
profile C (`STRATA_NC_VERIFY_DIRECT=1`) with fixed depth 2 or 3, chosen by
workload; keep `--mtp 0` as the default. On the measured RX 7900 XTX pair:

- English gen128 (C, spill40/stage10/ring1): **d2 = 167.60 tok/s**
  (off 149.95, **+11.8%**), **d3 = 164.52** (+9.7%), d4 = 150.23 (tie);
  all four use byte-identical greedy output hash `e3d1ec6d…`.
- JSON gen128: **d3 = 197.60 tok/s** (off 149.62, **+32.1%**),
  d2 = 190.62 (+27.4%); outputs byte-identical to off (`f2b7b40f…`).
- Multi-turn: d3 = 190.88 vs off 142.54 (**+33.9%**); d2 = 182.65 (+28.2%),
  hashes identical (`cbb09138…`).
- Profile A interleaved (3 pairs): d2 = **165.62** vs off 142.10
  (**+16.5%**), hash identical (`95d00b25…`); single stripped-prompt run
  d2 = 156.39 vs off 142.41 (+9.8%, hash `3a4dd151…`).
- Russian: d2 = 153.71 vs off 152.34 (+0.9%), d3 = 141.45 (slower);
  low acceptance is the limit on Russian/code-like prose.
- Sustained English 256-token prompt: d3 acceptance fell to 1.87 tok/round,
  making d3 144.30 vs off 151.93; a workload-conditioned adaptive gate or
  d2 is required for long natural prose. `--mtp 0` remains the safe default.
- The new path beats the frozen old MTP path by **+61.7%** on English d3
  (157.09 vs 97.12 tok/s) and **+47.8%** on JSON d3 (197.60 vs old fallback
  133.70 tok/s) with the fast-T1 greedy trajectory preserved.

The default path is unchanged: the new dispatch is opt-in behind
`STRATA_NC_VERIFY_DIRECT=1`, and strict-parity mode (`STRATA_NC_T1_CONSISTENT=1`)
and `STRATA_NC_DET_W2=0` still use the existing grouped fallback.

## Provenance, baseline freeze and commits

- Fork branch `perf/nemochonk-phase`, starting revision `b089021f`.
- Frozen baseline executable (`results-opt/phase11_3/baseline/`):
  `strata-nemochonk-pr.baseline-927e0b6a`, SHA-256
  `927e0b6a9aa436cabef929cb327d6fc4466a3f4da9b97b66187b9df436907cfc`.
- Build directory `/home/decode/AI/strata-rdna3/build-nemochonk-phase-compact`;
  Linux 7.0.0-48-generic, gfx1100, HIP compiler
  `/opt/rocm/core-10.2/lib/llvm/bin/clang++`, Release `-O3 -DNDEBUG`, ROCm
  runtime `/opt/rocm/core-10.2/lib:/opt/rocm/lib`; flags and source hashes in
  `results-opt/phase11_3/baseline/{metadata.txt,cmake_flags.txt,SHA256SUMS}`.
- Implementation commit `f989cf12` (`perf(nemochonk-tp): add batched
  spill-aware verify MoE`), followed by the docs/tools commit at branch
  HEAD (no engine code change). Final verification/benchmark executable
  SHA-256 `3c5281e5367b851d227c7cfa41417c467d5f22854afacf227f7cc8e5e0aff9a7`.
- Frozen-baseline reproduction (before edits), English C:
  O1 d1 120.01 tok/s / 1.058 s, O1 d3 202.28 / 0.628 s, O2 d1 113.20 /
  1.122 s, O2 d3 180.26 / 0.705 s, all output hashes `fa168e74…`
  (`results-opt/phase11_3/baseline/oracle/summary.txt`).
- Server source synchronized to local tree before every build; baseline
  source hashes recorded before rebuild. Phase 10/11 files and old oracle
  evidence were left untouched; new evidence is under `results-opt/phase11_3`.

## What changed (commit f989cf12)

1. **Reversible verify-only dispatch** (`nc_engine_tp.inc`): when
   `STRATA_NC_VERIFY_DIRECT=1`, `verify_lm_mode>=2`, `T=2..6`, spill
   ring/phase-resident config, profile A or C, K<=10, and geometry 768/4096,
   the target routed MoE path uses the new batched verify function. Conditions
   `STRATA_NC_T1_CONSISTENT=1` and `STRATA_NC_DET_W2=0` force the old path.
   T=1, plain decode, ordinary prefill, draft forwards, phase switches and
   rollback logic are unchanged.
2. **GPU-only bounded planner** (`k_verify_moe_plan`, ≤60 assignments,
   stage≤64): keeps logical IDs in `d_topk_ids`, resolves each local expert
   through `d_tp_slot_map`, deduplicates cold experts across all positions,
   **pins every ring hit before evicting any unpinned LRU victim**, deduplicates
   ring misses so each unique cold expert is fetched once, and routes entries
   that do not fit into the existing mapped pinned-host pointer rather than
   evicting a live slot. Emits compact per-expert groups, per-assignment
   token/slot/weight arrays, and per-ring-slot copy descriptors. No router
   metadata is copied to host in the normal path.
3. **Batched W1/W2 weight reuse** (`nc_kernels.cu`):
   - `k_mxfp4_w1_act_verify_batch` loads/decodes W1 weight words and scales
     once per expert block and applies `dot32_mxfp4_bf16` to all assignments
     of that expert (same per-row arithmetic order as fast direct_t1).
   - Profile C `k_mxfp4_w2_accum_col_verify2` processes two rows per
     subgroup over the striped column-cell W2 layout, forms union cell masks
     but per-row activation masks/scales and exact-zero semantics, reuses
     loaded weight cells/permutes, and reproduces the same per-block integer
     sum and FP32 scale accumulation order as T1 column W2. A two-row
     subgroup bounds VGPR pressure; profiles with more assignments reuse
     weights across pairs (all rows for repeated selection via one copy per
     pair, no cross-token atomics).
   - Profile A `k_mxfp4_w2_accum_row_verify` reuses W2 weights/scales across
     up to six rows with the existing deterministic dot32/warp tree.
   - Both write independent FP32 partials per `(token,top-k)` assignment;
     `k_verify_reduce_partials` sums the K partials per token in fixed order
     k=0..K-1 (matching deterministic fast T1). Remote-rank slots remain
     zero until the existing TP2 f32+bf16 all-reduce.
   - Column activation quantization reuses the exact T1 `hq` 36-byte block
     encoding (`FP16 scale + 32 int32 codes`), indexed by original task slot.
4. **Overlap/safe lifetimes** (`nc_engine_tp.inc`): in the mixer stage the
   planner/copy/W1/W2/reduce run on `copy_stream` after the router event,
   overlapping attention/mixer and shared FFN on the main stream. The main
   stream waits `ev_routed_done` before the packed all-reduce. Ring state and
   compute use the same ordered stream, so the next layer's planner cannot
   overwrite any slot until the previous layer's final W2 has completed.
5. **Bounded independent scratch** (both ranks, fixed ~456 KiB/rank, plus
   unchanged T1 `d_expert_partials`): 2×60 `GpuExpertGroup` (4800 B),
   task token/weight/slot 3×60 entries (720 B), 64 copy descriptors (256 B),
   16 meta ints (64 B), partials 60×768 fp32 (184,320 B), column hq
   60×128×36 B (276,480 B) = **466,640 bytes (455.7 KiB) per rank**. It is
   allocated in `tp_load` on both ranks and tracked in `allocs`; it is
   independent of `Tmax`, not aliased to activation scratch, and remains
   valid across phase shrink/restore. No model weights, drivers or firmware
   were changed.

### Work removed from the verify path

For T=2..6 with spill enabled the old target path skipped direct MoE and ran
`tp_dispatch_and_run_moe_prefill`: host event sync + router top-k D2H copy,
host bucket clear/scatter, CPU sorting/group construction, per-layer
double-buffered H2D refill of spilled selections, host descriptor/group
uploads, and grouped W1/W2 launches per category/batch (plus optional
per-token `direct_t1` loops with atomics in `direct_small`). The new path has
**7 launches per MoE layer per rank** on profile C (planner, copy, W1, memset
partials, column quant, column W2, reduce; 6 on profile A) and **zero normal
path host syncs/router D2H copies**. Per-token weight reads for repeated
experts are coalesced into one grouped launch and one load per weight block.

## Explicit per-T before/after (English C, spill40/stage10/ring1)

New fast-arithmetic oracle: clean fast-MTP-off trajectory generated with
`--ids-out` from the unchanged T1 path (`english_fast_C_320.ids`, 1283 B);
fast-off gen128 output hash `0709357f…`. All new O1/O2 runs accept 100% and
produce the same hash. O1 skips draft/refresh; O2 includes the real draft
chain + refresh. Times below are medians of all round `[nc-tp][mtp-time]`
records (round total includes submit + wait + rollback; O1 target-only has
draft=0, rollback≈0.001 ms).

| T (depth) | Old O1 target-only round ms | New O1 round ms (tok/s) | Old O2 full round ms | New O2 round ms (tok/s) | New O1 submit / wait ms |
|---:|---:|---:|---:|---:|---|
| 2 (d1) | 16.52 | **9.209 (210.73)** | 17.52 | **10.209 (190.84)** | 4.145 / 4.899 |
| 3 (d2) | 18.16 | **10.306 (277.31)** | 19.90 | **11.975 (240.45)** | 3.929 / 6.195 |
| 4 (d3) | 19.50 | **11.358 (338.53)** | 21.93 | **13.590 (284.31)** | 4.155 / 6.974 |
| 5 (d4) | 20.86 | **12.492 (378.23)** | 23.95 | **15.361 (309.43)** | 4.549 / 7.694 |
| 6 (d5) | 22.34 | **13.797 (404.09)** | 26.08 | **17.416 (323.54)** | 5.197 / 9.202 |

Old O1 ideal tok/s was 113.19/148.21/180.79/203.74/221.09; new O1 target-only
rounds meet the stretch milestones T2 9.21<10, T4 11.36<11.5, T6 13.80<16 ms.
The serial T=1 fast path was not modified; T=2..6 select the planner +
batched verify path (for C: column W2 subgroups; A: row W2 groups).

Traced real d3 English (`STRATA_NC_MTP_ROUND_TIMING=1`, stripped prompt):
old baseline round 21.624 ms (draft 1.916, target submit 18.302, wait 1.100,
rollback 0.306); new round ~12.7 ms (draft ~1.8, submit ~4.0, wait
~6.5–7.1, rollback 0.08–0.44). Host submit now returns after enqueuing the
device work; `verify_wait` contains most of the target device time, so submit
and wait must be summed before attributing cost to MoE. Real headline d3
(gen128, prompt read with trailing newline) acceptance 40.2% (70/174),
2.21 tok/round, 164.52 tok/s median; d2 50.0% (64/128), 2.00 tok/round,
167.60 tok/s median.

## Real off vs MTP results (three fresh-process rounds each, GPU exclusive)

`tools/phase11/phase11_3_bench.py` alternates config order every pair, clears
every `STRATA_NC_*` switch unless the config explicitly sets it, and waits for
each fresh CLI process (full model load excluded from decode). Medians
[min,max]; RSS ~8.9 GiB; layouts dense 1.39 GiB + kv+scratch 0.16 GiB +
EP 20.49 GiB per rank (spill40/stage10/ring1).

| Workload / profile | Config | tok/s median [min,max] | tg_s | acceptance | tok/round | output hash |
|---|---|---:|---:|---:|---:|---|
| English C gen128 | off | 149.95 [149.58,150.08] | 0.85 | — | 1.00 | e3d1ec6d |
| | new d2 | **167.60 [167.21,168.18]** | 0.76 | 50.0% (64/128) | 2.00 | e3d1ec6d |
| | new d3 | 164.52 [164.45,164.73] | 0.77 | 40.2% (70/174) | 2.21 | e3d1ec6d |
| | new d4 | 150.23 [149.62,150.37] | 0.84 | 31.1% (71/228) | 2.25 | e3d1ec6d |
| JSON C gen128 | off | 149.62 [149.59,149.89] | 0.85 | — | 1.00 | f2b7b40f |
| | new d2 | 190.62 [190.47,191.10] | 0.67 | 65.2% (72/110) | 2.30 | f2b7b40f |
| | new d3 | **197.60 [197.54,197.89]** | 0.64 | 56.2% (81/144) | 2.69 | f2b7b40f |

Single fresh-process covering runs (same spill config):

| Workload | Mode | tok/s | tg_s | accepted/drafted | tok/round | hash vs off |
|---|---|---:|---:|---|---:|---|
| English d1 | new | 159.92 | 0.794 | 50/78 | 1.64 | equal |
| English d5 | new | 136.40 | 0.931 | 72/280 | 2.29 | equal |
| JSON d1 | new | 170.20 | 0.746 | 55/73 | 1.75 | equal |
| JSON d5 | new | 170.85 | 0.743 | 83/220 | 2.89 | equal |
| Russian | off / d2 / d3 | 152.34 / 153.71 / 141.45 | — | d2 55/144 (1.76), d3 57/210 (1.81) | — | equal |
| Multi-turn | off / d2 / d3 | 142.54 / 182.65 / 190.88 | — | d2 18/26 (2.38), d3 20/33 (2.82) | — | equal (`cbb09138`) |
| English 256 (208 to EOS) | off / d3 | 151.93 / 144.30 | 1.362 / 1.435 | d3 97/333 (1.87) | — | equal (`9bfab97a`) |
| JSON old fallback d3 | old path | 133.70 | 0.950 | 81/138 (2.76) | — | `8d376404` (old parity trajectory) |

Profile A interleaved English C (3 pairs): off median 142.10
[141.88,142.21] with tg 0.89 s; new d2 median **165.62** [165.22,165.75]
with tg 0.77 s, acceptance 50.8%, 2.02 tok/round, both hash `95d00b25…`.
All values from headline runs include full process load excluded; RSS
~8.9 GiB.

Sampled Krater write tasks (`temp=1.0 top_p=0.95 gen=400 reasoning=low`,
original frozen prompts; sampled hashes differ as expected, so acceptance and
speed are the comparison):

| Task | off tok/s | new d2 tok/s | d2 accepted/drafted | d2 tok/round | hashes off/d2 |
|---|---:|---:|---|---:|---|
| reasoning_1 | 146.23 | 141.97 | 165/472 (35.0%) | 1.70 | 1483f4fb / 015bde8b |
| reasoning_2 | 145.79 | 149.12 | 179/440 (40.7%) | 1.81 | 244921e6 / 44b8927f |
| new_code | 146.64 | 144.58 | 167/464 (36.0%) | 1.72 | f992cb07 / 0dac348f |

`write_edit_a_file`, `write_json` and `write_prose` were not completed: the
`write_edit_a_file` MTP-off process stalled at the hardware bus loss (see
Faults section), after which all GPU testing stopped.

## Break-even at measured acceptance

Recompute per run as `round_budget = tokens_per_round × (1000 / off_tok_s)`.

- English C off 149.95 tok/s => 6.669 ms/token. Round count derives from
  drafted/depth (fixed depth); round ms = tg_s / rounds. d2: 2.00 tok/round,
  budget **13.34 ms**, actual 0.76 s / 64 rounds = **11.88 ms** (margin
  1.46 ms). d3: 2.21 tok/round, budget **14.74 ms**, actual 0.772/58 =
  **13.31 ms** (margin 1.43 ms). d4: 2.25 tok/round, budget 15.01 ms,
  actual 0.84/57 = 14.74 ms (essentially tie, +0.2%). d1: 1.64 tok/round,
  budget 10.94 ms, actual 0.794/78 = 10.18 ms (+6.5%). d5: 2.29 tok/round,
  budget 15.27 ms, actual 0.931/56 = 16.63 ms (loses). Old round 21.624 ms
  was far above the ~13.9 ms break-even at old acceptance 2.08.
  At sustained English 208-token d3 acceptance fell to 1.87 tok/round
  (97 accepted, 111 rounds) => budget **12.33 ms**; actual 1.435/111 =
  **12.93 ms** (loses ~5%). Long English prose needs depth 2/adaptive or
  MTP off until acceptance is better.
- JSON C off 149.62 => 6.684 ms/token. d2: 2.30 tok/round, budget
  **15.37 ms**, actual 0.666/55 = **12.11 ms** (margin 3.26 ms). d3:
  2.69 tok/round, budget **17.98 ms**, actual 0.642/48 = **13.38 ms**
  (margin 4.60 ms).
- Multi-turn: off 142.54 (7.016 ms/token). d2 2.38 tok/round => budget
  **16.70 ms**, actual 0.164/13 = **12.62 ms**; d3 2.82 tok/round => budget
  **19.79 ms**, actual 0.157/11 = **14.27 ms**.
- Russian: off 152.34 (6.564 ms/token). d2 1.76 tok/round => budget
  **11.55 ms**, actual 0.826/72 = **11.47 ms** (marginal +0.9%); d3
  1.81 tok/round => budget 11.88 ms, actual 0.898/70 = 12.83 ms (loses).
  This quantifies the remaining gap for adaptive depth: acceptance, not
  verify speed, is now the bottleneck.

## Correctness, quality and rollback evidence

- Full CTest: **14/14 passed** (`results-opt/phase11_3/ctest_verify_direct_3.log`).
- New `nc_verify_moe_test`: all 29 cases PASS (`results-opt/phase11_3/nc_verify_moe_test.log`):
  CPU-mapped planner for empty/remote selection, all hits, all misses,
  repeated IDs across rows, all rows selecting the same experts, distinct
  experts, skew and partial T=2..6 batches, remote-rank assignments,
  stage-1/stage/stage+1 cold counts, T*K>stage few unique misses, stage=1
  overflow, hit-pinning against LRU eviction, LRU wrap, repeated slot reuse,
  alternating ring/phase mappings, row/column layout subgroup rules; and
  batched partials/latent outputs vs deterministic `direct_t1` for profile C
  column W2, profile A row W2, ring hit+cold miss+overflow mapped-host,
  phase extension+host+remote, empty local selection, and T=2..6. Required
  input validation at trust boundaries (bounds, T*K/stage caps, pointer
  ownership) is enforced in the engine dispatch and kernel entry guards.
- Byte-identical greedy trajectories for all tested real workloads:
  English C off/new d1..d5 (`0709357f` stripped prompt; `e3d1ec6d` headline
  prompt); JSON off/new d1..d5 (`f2b7b40f`); Profile A off/new d2/d3
  (`3a4dd151`); multi-turn off/new d2/d3 (`cbb09138`); sustained English
  off/new d3 (`9bfab97a`); 24,277-token Hamburg spill64/stage10 control
  off/new d3 (`f6806da9`, see Long-context note below).
- New fast oracle O1/O2 all depths: 100% accepted, outputs identical to fast
  off; target-only T2..T6 9.21/10.31/11.36/12.49/13.80 ms (table above).
  O3 mutation controls with the new path were not repeated because the GPU
  bus loss forced an immediate stop; the original Phase 11 O3 evidence and
  negative controls are preserved unchanged. The O3 mechanism itself is in
  unchanged code and was exercised on existing paths before the fault; the
  new path passed 100% acceptance (O1/O2) and rejection/rollback paths
  indirectly through real d1..d5 runs with partial acceptance.
- Long-context note: a 24,277-token Hamburg control with
  `ctx32768 chunk8192 spill64/stage10 ring1` (not phase-resident; the remote
  env-quoted block did not propagate) loaded/prefilled in 5.47 s and matched
  off hash `f6806da9…` (EOS after 3 tokens), with layout dense 1.76 GiB +
  kv+scratch 2.68 GiB + EP 18.40 GiB per rank. The requested 32K BF16
  phase-resident `spill64/stage16` MTP rerun was not completed before the
  bus-loss stop; phase extension/host slot mapping for the new path is
  covered by `nc_verify_moe_test` CTest, but the full-engine phase-resident
  run remains unverified in Phase 11.3.
- Rollback/state: no target state/rollback/KV/GDP/draft-cache code was
  changed; the existing rollback path is preserved and exercised by oracle
  full/partial rejects and multi-turn runs. Outputs are committed only by
  the existing MTP verification/rollback code; unaccepted draft tokens are
  never exposed in the CLI output. EOS/stop/output-limit paths were exercised
  by the 3-token Hamburg EOS and 208-token sustained runs, and existing
  Phase 11 CTest (sampling distribution tests + GPU tests) remains green.
- Sampling: existing CPU distribution tests pass; the completed Krater write
  tasks use original `temp=1.0 top_p=0.95 gen400` and the existing
  speculative sampler, with hashes/speeds recorded below (sampled hashes are
  not asserted equal across independent speculative algorithms; target
  acceptance is recorded per task). Three remaining write tasks were
  cancelled by the hardware fault stop.

## Memory, faults and environment

- Bounded verify scratch: 466,640 B/rank (see above); no new model/weight
  copies; single active weight layout preserved. Normal fast path adds zero
  router metadata D2H copies and only copies unique ring misses
  (`3,342,336 B` per expert) on `copy_stream`.
- 24,277-token Hamburg control ranks each: dense 1.76 GiB, kv+scratch
  2.68 GiB, EP 18.40 GiB (100% VRAM); RSS 13.8 GB CLI. The 256 MiB safety
  margin and phase scratch shrink/restore were left intact. Requested
  phase-resident `spill64/stage16` full-engine run was blocked by the fault
  below.
- **Hardware fault and stop:** at 2026-12-29 ~14:15 UTC, during the MTP-off
  `write_edit_a_file` write task, kernel logs recorded
  `amdgpu 0000:23:00.0: device lost from bus!`, SMU bus errors,
  `GPU reset begin! Source: 1`, `GPU reset end with ret = -19`, and
  `GPU Recovery Failed: -19`; `lspci -s 23:00.0` showed
  `Unknown header type 7f`. The engine process entered D state with ~21 GiB
  VRAM held and timed out at 300 s (log `faults/kernel_since_1415.log`,
  `faults/lspci_23_00_0.log`, `faults/rocm_smi_after.log`, timestamp
  `2026-12-29T14:19:19Z`, plus `writes/write_edit_a_file_off.err`). This is
  the same dual-7900XTX bus-loss class documented in
  `GPU_BUS_LOSS_2026-12-28.md`; it occurred in an MTP-off run of unchanged
  code, not inside the new verify path. Per the Phase 11.3 rule all GPU
  tests were stopped immediately; no reboot, reset, driver, firmware or
  model changes were attempted. No new GPUVM fault report beyond the
  lost-from-bus SMU/reset messages was found; remaining GPU runs (O3,
  write_json/prose/edit, 64K, phase-resident rerun, English 256 d2) were
  cancelled.

## Rejected experiments / what remains

- Simply removing the spill guard and calling existing `direct_small` per
  token was rejected during implementation review: on profile C it launches
  T serial `direct_t1` calls and uses atomic W2 accumulation, breaking exact
  T1 deterministic reduction order and losing shared weight reads (static
  analysis; not used). The chosen batched kernels remove both limitations.
- Routing all spilled experts directly from pinned host (no ring) or
  multiplying K by T / enlarging stage buffers to 60 were rejected as
  unsafe/slow; overflow uses mapped-host only for entries that do not fit
  unpinned ring capacity, preserving live slots.
- Keeping the CPU grouped fallback on JSON measured 133.70 tok/s (old
  trajectory `8d376404`), worse than off and new 197.60; English old d3
  97.12 tok/s. Keeping old path as default avoids regressions for strict
  parity and unsupported geometry.
- d5 on English was slower than off (136.40); d4 tied; Russian d3 lost
  despite faster verify because acceptance fell. Recommended runtime choice:
  MTP off default; opt-in C `STRATA_NC_VERIFY_DIRECT=1` with d2 for English/
  natural prose, d3 for JSON/multi-turn structured workloads (or adaptive
  max3 with a real-acceptance gate). Profile A d2 is the A finalist.
- Remaining measured bottleneck after verification speedup: acceptance and
  whole-round overhead (draft + rollback + wait) on lower-acceptance natural
  prose; verify target-only is now ~9–14 ms (T2..T6), below budget thresholds
  at observed acceptance. Further work should improve acceptance/adaptive
  policy or reduce rollback/draft cost, not just MoE throughput.

## Commands and artifacts

Key commands (scripts under `rdna3/nemochonk-tp/tools/phase11/`):

```bash
# baseline freeze (server source / build)
bash phase11_3_freeze_baseline.sh
# baseline oracle reproduction (frozen binary)
bash phase11_3_baseline_oracle.sh

# build (server, after syncing source)
cd /home/decode/AI/strata-rdna3/build-nemochonk-phase-compact
cmake --build . -j 8 --target strata-nemochonk-pr nc_verify_moe_test
LD_LIBRARY_PATH=/opt/rocm/core-10.2/lib:/opt/rocm/lib ctest --output-on-failure

# new fast-arithmetic oracle (gen trajectory, O1/O2/O3)
PROFILE=C bash phase11_3_oracle.sh gen
PROFILE=C bash phase11_3_oracle.sh o1o2

# headline interleaved benchmark example
python3 phase11_3_bench.py --out-dir .../bench_english_C --workload english \
  --gen 128 --profile C --pairs 3 \
  --config off:off:0 --config d2_verify:d2:0:STRATA_NC_VERIFY_DIRECT=1 \
  --config d3_verify:d3:0:STRATA_NC_VERIFY_DIRECT=1 \
  --config d4_verify:d4:0:STRATA_NC_VERIFY_DIRECT=1
```

Artifacts: baseline under `results-opt/phase11_3/baseline/`; oracle fast runs
under `oracle_C/`; headline under `bench_english_C/`, `bench_json_C/`,
`bench_english_A/`; broad under `broad/`; long context under `longctx/`;
test logs under `results-opt/phase11_3/{ctest_verify_direct_3.log,nc_verify_moe_test.log}`.
Production services were not started or restarted; only CLI benchmark
processes ran sequentially and exited.
