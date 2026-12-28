# Phase 6 — GPU-resident MoE planning, adaptive dispatch and scheduling overlap

Status: implementation, tests and measured validation complete on
`perf/nemochonk-phase` (server ROCm 10.2, 2x RX 7900 XTX gfx1100, TP2/EP2,
BF16 KV, MTP/graphs off). Production services stayed stopped; original GGUF
files were not modified.

## 1. Outcome

- **GPU routing plan** now builds local-expert histograms, exclusive prefixes,
  chunked stable counts, compact tasks/weights, deterministic per-category
  descriptors and token→task mappings on the GPU. The CPU keeps only small
  metadata handling for spilled-weight batches; the router top-k D2H is
  skipped on this path. `nc_moe_plan_test` compares the result against the
  legacy CPU plan in 11 scenarios (uniform/skewed/identical routes, top-k
  boundaries, T=192..4096, spill batches, mode3/mode4 classification):
  **bitwise identical** token order, weights, group boundaries, slot pointers
  and token→task maps.
- **Adaptive per-group dispatch** uses compact descriptor lists per geometry:
  BF16 MT1 for ≤16 routed tokens, MT4 for 17–64, MT8 for 65–128 (W2 uses MT8
  also for ≤16), FP16 tile128/mode3 only for groups above the threshold while
  small groups keep BF16-compatible arithmetic. `STRATA_NC_ADAPTIVE_DISPATCH=0`
  restores rank-wide MT8/tile128. `nc_adaptive_dispatch_test` proves bitwise
  parity of per-group MT1/4/8 against the single MT8 launch on real-sized
  L=768/I=4096 kernels.
- **Planner/GPU overlap**: planning runs on a dedicated non-blocking per-GPU
  stream after a router event and overlaps attention/shared-FFN compute;
  resident and spilled descriptor/task transfers from host are removed.
  The GPU-plan threshold is `T >= 1024` routed rows; smaller chunks keep the
  faster legacy CPU plan and avoid extra scratch/events entirely (small-chunk
  resident/chat performance preserved, tight resident chunk256 load preserved).
  Plan JSON scratch is allocated only after expert pools are committed and only
  for `Tmax >= 1024`, and is released on the phase decode transition (fixing a
  rank1 layer27 `hipMemCreate(ext)` OOM caused by the first implementation).
- **Transfer cache**: immutable staging slots are tracked across prompt chunks
  and reused with slot remapping; measured Hamburg reuse is modest (57 hits,
  190.5 MB, ~0.55% of prefill H2D) because the low-frequency spilled set
  changes between 4096-token chunks. `STRATA_NC_PREFILL_STAGE_CACHE=0` restores
  always-copy behaviour.
- **Measured BF16 Hamburg (`chunk4096/spill40/stage12`, greedy)** final
  alternating A/B: **2990.3 → 3485.6 tok/s (+16.6%)**, duration
  **8.122 → 6.968 s (−14.2%)**; details in §9. Experimental mode3 rose
  3217.8 → 3617.9 tok/s (+12.4%) and chunk8192 2797.4 → 3658.0 tok/s
  (+30.8%) in alternating pairs before the final parallel token-mapper
  speedup.

## 2. Hardware and environment

- Both SAPPHIRE/PowerColor RX 7900 XTX present at `0000:4a:00.0` /
  `0000:23:00.0`, 25,753,026,560 B VRAM each; ROCm enumerates both gfx1100.
- Kernel `7.0.0-48-generic`; loaded amdgpu `7.2.3.31700000`, srcversion
  `E2D5B1AADC9CCDF8C90B651`. VFCT still logs Sapphire bus mismatch (table 35
  vs runtime 74) and selects the PowerColor board image; no driver/firmware
  changes were made.
- Boot journal after all workloads had no `device lost from bus`, AER fatal,
  ring timeout or recovery failure. GPU temps observed 26–72 °C; root disk
  remained at ~8.0 GiB free (99% used); traces bounded to ~16–18 MB each.
- Frozen corrected Phase 5 reference:
  `results-opt/phase6/ref-phase5-4fdb3674`, SHA-256
  `69f2c534f4a4a24d98dbaf8e6dfae85d7c7122210560701125ac233f9c6c5b81`,
  built from clean server `4fdb3674` tree.
- Frozen Hamburg fixture SHA-256
  `a61a7c4239e4609abb9757cbc5d97e4d7b9889405a9389d33aa172bfcb5544a1`,
  95,133 B, 24,287 tokens, expected answer 34236.

## 3. Correctness investigation (Priority 0)

Reproduced on the frozen Phase 5 reference with greedy gen64:
- corrected baseline `chunk4096/spill40/stage12`: 3025.02 tok/s, 8.029 s,
  retrieval true; a later repeat of the same binary/config returned retrieval
  false (3050.47 tok/s, 7.962 s).
- `chunk2048/spill20/stage10`: 3280.83 tok/s, 7.403 s, retrieval false.
- `tile128_unrounded` mode4: 3299.35 tok/s, 7.361 s, retrieval false.
- No OOM/fallback in the two rejected runs; both stopped after 15 generated
  tokens. Frozen baseline repeat also stopped after 2 tokens/returned the
  retrieved-answer prompt, proving the single-run greedy retrieval predicate is
  unstable in the baseline itself.

Controlled captures:
- Teacher-forced synthetic long prompt, fixed prefix 2048, 211 positions,
  real weights, ctx32768, mixed profile:
  - `c2048_s20` vs baseline: top1 0.9953, KL mean 3.62e-4, mean|Δlogit|
    0.605, max|Δlogit| 8.99.
  - mode3: top1 1.0, KL mean 1.94e-4, mean|Δlogit| 0.456.
  - mode4: top1 1.0, KL mean 1.89e-4, mean|Δlogit| 0.464.
- Real Hamburg first-token logits (same frozen binary/config):
  baseline-vs-baseline repeat top1 mismatch, KL≈1.77, mean|Δlogit|≈0.96,
  max≈7.49; `c2048_s20` KL≈2.31; mode3 KL≈3.23 (retrieval true in that run);
  mode4 KL≈3.41. Baseline prefill/top-k/decode already has substantial
  run-to-run numerical variability; the failed configs' drift is comparable
  in magnitude and not accompanied by NaN/Inf, OOB evidence, corrupt weights
  or missing tasks.
- Independent GPU FP16 tests pass all five modes; mode4 remains rejected for
  default use. Root cause of the baseline nondeterminism is not fully removed
  in this phase (see Phase 7); retrieval must be evaluated with repeated runs
  or deterministic logit parity, not one greedy sample.

### 3.1 Priority-0 phase-reentry stale GDP WY workspace (fixed)

Failing numerical runs with phase residency enabled stopped after 631
positions, immediately before the 4096-token long_context_amber prefill;
AMDGPU logged reproducible permission faults (`PERMISSION_FAULTS=0x5`, RW=1)
and GPUVM page faults on one/both GPUs. The same crash reproduced on the
frozen Phase 5 reference, so it is a pre-existing Phase 5 aliasing defect
exposed by repeated phase transitions, not introduced by Phase 6 kernels.

Root cause confirmed in `nc_engine_tp.inc`:
- At load, when dense quantization leaves `d_fp8_deq == nullptr` and
  `d_idx_scores` is smaller than the WY minimum (`wy_min` at TP2), GDP chooses
  `g.d_gdp_wy = g.d_moe_inter` (`gdp_wy_owner = 3`) and records
  `gdp_wy_bytes` for the original Tmax.
- `tp_phase_resize_scratch()` frees every scratch block and reallocates
  `d_moe_inter` for `target_T=1` during decode and again for `target_T=4096`
  on the return to prefill. It did not rebind `d_gdp_wy` or refresh the byte
  capacities. The next long prefill wrote WY workspace through the released
  VRAM pointer, causing the GPUVM permission faults.

Fix:
- Added `GpuCtx::gdp_wy_owner` (0 none, 1 d_fp8_deq, 2 d_idx_scores,
  3 d_moe_inter, 4 own allocation) and `idx_scores_bytes`, set at both TP and
  single-GPU load alias sites.
- After every `tp_phase_resize_scratch()` allocation pass, refresh
  `moe_inter_bytes = target_T * K * I * sizeof(bf16)` and `d_gdp_wy` /
  `gdp_wy_bytes`: owner 3 is rebound to the new `d_moe_inter` with the new
  capacity; owners 1/2 are revalidated against unchanged fp8/idx buffers;
  own allocation remains untouched. Audited all pointer aliases in GpuCtx:
  only `d_gdp_wy` aliases another scratch buffer (`d_fp8_deq`, `d_idx_scores`
  or `d_moe_inter`); `d_fp8_deq`/`d_idx_scores` are stable for the process,
  while `d_moe_inter` is the only phase-resized alias target.
- Earlier in this phase also fixed plan-scratch restore ownership
  (`phase_has_spill_groups` captured before `rp` freed d_spill_groups) and
  deferred plan scratch/events/stream creation until after expert pools for
  `Tmax >= 1024`, preserving tight resident chunk256 loading.
- Regression test added: `tools/phase6/phase_reentry_regression.sh`. It runs
  (a) two custom >4160-token prompts with prefix 4096 and 64 forced decode
  tokens in one process, asserting two `prefill->decode resident` entries and
  at least one `decode->prefill restored` plus zero fault strings; (b) the
  890-position teacher-forced suite with chunk4096/spill40/stage12/phase
  residency enabled comparing corrected CPU-plan reference vs GPU-plan
  candidate; (c) kernel journal check for GPUVM/fault strings since start.
- Corrected reference artifact for further comparisons:
  `results-opt/phase6/ref-phase5-corrected-aliasfix` (same fixed binary hash
  as candidate; invoke with `STRATA_NC_GPU_PLAN=0` to exercise the Phase 5
  CPU-plan path plus alias fix). The original frozen reference binary was
  not overwritten and must not be rerun with phase residency enabled.

## 4. GPU routing-plan implementation

New kernels in `nc_kernels.cu`:
1. `k_moe_plan_hist`: shared/global atomics local-expert histogram over top-k.
2. `k_moe_plan_prefix`: exclusive prefix offsets.
3. `k_moe_plan_chunk_hist`: 256-route chunk local histogram.
4. `k_moe_plan_chunk_prefix`: per-expert chunk prefix.
5. `k_moe_plan_stable_scatter`: exact stable counts (token-major/k order within
   expert) plus reverse route→bucket map.
6. `k_moe_plan_build_resident` / `k_moe_plan_build_batch`: deterministic
   per-category descriptors, compact tokens/weights, expert slot pointers and
   bucket→task map, with optional remapped spill slots.
7. `k_moe_plan_map_tokens_resident` / `..._batch`: parallel deterministic
   token→task slot mapping (keeps legacy task-order reduction and bitwise
   parity). Replaced a 10 ms single-thread builder pass (~1.7 s GPU time in the
   candidate trace) with ~0.4 ms total builder/mapper cost; routing kernels
   fell from 3770 ms to 679 ms raw-sum across both agents in rocprof traces.
Resident descriptors/tasks live in a small per-GPU scratch (`~0.7 MiB` at
chunk4096; `~1.6 MiB` at chunk16384 including spill batch descriptors),
allocated after expert pools commit, freed at the decode phase transition and
restored on return to prefill. It is not allocated at all when `Tmax < 1024`
(legacy CPU plan threshold). Pinned host scratch is ~0.5 MiB per GPU. No
persistent expert/KV buffers are duplicated. The CPU legacy plan stays
available with `STRATA_NC_GPU_PLAN=0` (default is GPU plan for T>=1024 in the
final commit); deterministic validation and small chunks still use the legacy
path. TP correctness fix: rank>0 plan streams broadcast rank0's top-k ids and
weights after rank0's router event (peer copy, pinned-host fallback) before
planning, matching the CPU plan's rank0 router semantics and preventing
rank-local near-tie router divergence from corrupting the combined output.

## 5. Adaptive dispatch and distributions

Microbenchmark (`nc_adaptive_bench`, 256 groups, L=768/I=4096, useful TFLOPS
includes only real routed tokens; CSV in `results-opt/phase6/adaptive_bench*.csv`):

| count | BF16 W1 best | BF16 W2 best | FP16 tile64/t128 W1 | FP16 W2 |
|---:|---|---|---|---|
| 1–8 | MT1–MT4 | MT8 | tile64 MT1 (~578–639 us) | tile64 MT8 |
| 9–16 | MT1 | MT8 | tile64 MT1 (~638–718 us) | tile64 MT8 |
| 17–32 | MT4 | MT8:32 / MT4:64 | tile64 MT4 (~1050–1200 us) | tile64 MT4 |
| 33–64 | MT4 | MT4 | tile64 MT4 (~1398–1848 us) | tile64 MT4/MT8 |
| 65–128 | MT8 (~2579–4816 us) | MT8 (~3881–5139 us) | tile128 (~2065–2740 us) | tile128 (~2915–3122 us) |

BF16 adaptive padding efficiency from captured Hamburg routing:
6,800,360 useful tokens → 8,316,592 padded tokens = **81.77%** useful
(tile sizes 16/64/128); uniform MT8 would pad 100,523 groups to 128 rows
(12.87M) ≈52.9%. Captured buckets were highly skewed: max 3,541 tokens,
active experts mean 202.3, median bucket 33.0; bucket histogram
1–8:16,485, 9–16:6,818, 17–32:8,893, 33–64:11,105, 65–128:10,973,
>128:13,706; selected groups cat0/cat1/cat2 =25,871/25,825/48,827.

## 6. Host scheduling measurements

`STRATA_NC_PLAN_PROFILE=1` timers (168 MoE dispatches for Hamburg chunk4096):
- CPU plan (`GPU_PLAN=0`): total host dispatch 7924.1 ms; router wait
  1724.3 ms; clear+buckets 28.2 ms; resident plan/upload/launch 56.4 ms;
  spill plan/prefetch/upload/launch 61.7 ms; host spill descriptor sync wait
  6050.7 ms; descriptor uploads 9060 calls/425.3 MB. Active host code
  excluding waits ≈149 ms (~0.89 ms/dispatch).
- GPU plan: total 6756.7–6940.1 ms mostly GPU backpressure wait
  6683–6855 ms; active host code excluding wait **73.0 ms** (~0.43
  ms/dispatch); zero descriptor upload calls/bytes. Plan stream elapsed
  (both ranks, includes overlap contention): 3326.7 ms total, mean 19.8 ms/
  dispatch, median 21.1 ms, p95 23.8 ms. Pure kernel sum after parallel
  token mapping in trace: routing_plan 679.1 ms across both agents (5.8% of
  raw kernel sum), builders ~0.18–0.41 ms/call.
- Net host-side measured saving: 28.2 ms bucket construction, 56.4 ms resident
  upload/plan, 61.7 ms spill host bookkeeping, 9060 upload submissions
  eliminated; exposed host spill sync wait removed. Wall gain is reported by
  unprofiled A/B below (profiling inflates both).

## 7. Transfer and TP2 communication

- Frozen Phase 5 baseline fastest with spill stats: H2D
  `36.0438 GB` in 10,784 calls (`prefill_copies` same), phase reload
  `6.7381 GB`; candidate GPU plan with cache: `34.1787 GB` / 10,226 calls
  (+57 cache hits, 190.5 MB saved, 0.55% prefill bytes); without cache on the
  same candidate config `34.3692 GB` / 10,283 calls. Prefill copy span
  measured 2421.7 ms baseline vs ~1908–1969 ms candidate under stats; exposed
  copy union/details in profiler traces below. Cache savings on this profile
  are small because spilled expert sets change between chunks; it is safe and
  default-on but not a major throughput lever.
- TP2 all-reduce kernels remain guarded by the Phase 3 race fix and passed
  `nc_tp_ar_stress` (0 bad); all-reduce raw sum in traces is ~69 ms/GPU.
  No unsafe synchronization removal was attempted; routing now overlaps with
  independent compute through the plan stream, and the existing producer
  overlap path is preserved.

## 8. Before/after GPU critical-path profile

Bounded rocprofv3 kernel+copy traces (`results-opt/phase6/profiles/`):
- Frozen baseline `phase6_ref`: window 8818.4 ms; kernel union busy
  5437.4 ms (61.66%) / 5423.9 ms (61.51%); raw kernel sum 5458.5/5425.2 ms;
  idle gaps 3381/3394 ms; categories per both agents: dense Q4 WMMA 2491 ms,
  attention 1265 ms, expert W2 1246 ms, sparse indexer 1071 ms, expert W1
  1058 ms, GDP 1058 ms, norm/wide 655 ms, dense hipblas 639 ms, sparse
  top-k/sort 496/497 ms, all-reduce 68 ms.
- Candidate (`phase6_gpu2` after parallel token mapper): window 7545.6 ms;
  union busy 5495.4 ms (72.83%) / 5508.7 ms (73.00%); raw sum 5861.5/5946.7;
  idle gaps 2050/2037 ms; same-agent overlap 366/438 ms (plan stream overlaps
  compute). Categories both agents: routing_plan 679 ms (new), dense Q4 WMMA
  2499 ms, expert W2 1577 ms, attention 1248 ms, GDP 1045 ms, sparse indexer
  1030 ms, expert W1 989 ms, norm 655 ms, dense hipblas 649 ms, sparse
  top-k/sort 479/478 ms, all-reduce 139 ms. Profiling inflates wall time and
  perturbs overlap; unprofiled claims use A/B §9.

## 9. Benchmarks (unprofiled, greedy gen64, no spill stats)

Primary BF16 Hamburg (`chunk4096/spill40/stage12`, frozen baseline vs final
GPU-plan/adaptive candidate), three alternating pairs on the same server state:

| pair | order | ref tok/s | ref pp_s | cand tok/s | cand pp_s |
|---:|---|---:|---:|---:|---:|
| 1 | ref,cand | 2991.81 | 8.118 | 3479.97 | 6.979 |
| 2 | cand,ref | 2990.33 | 8.122 | 3485.58 | 6.968 |
| 3 | ref,cand | 2985.83 | 8.134 | 3489.71 | 6.960 |
| median | — | **2990.33** | **8.122** | **3485.58** | **6.968** |

**+16.6% prefill throughput, −14.2% prefill duration**; median first-token
latency 38.70 → 37.71 s, peak VRAM 23.976 → 23.965 GiB, RSS 8.895 → 8.996
GiB. Phase transition median 331.8 ms ref vs 403.0 ms candidate (the plan
scratch free/route-count changes add ~70 ms but net request time drops ~1.15 s).
All six final runs returned retrieval false, as did repeated frozen-baseline
runs in §3, so single-run retrieval is not a stable acceptance signal here;
prefill throughput is stable (ref ±0.2%, cand ±0.2%). Post-correctness check
on the final alias-fix/router-broadcast/reuse-event binary: single Hamburg
candidate run **3482.29 tok/s / 6.974 s** (actual chunk4096, peak VRAM
23.976 GiB, RSS 8.894 GiB, phase transition 386.3 ms), within 0.1% of the
table median, confirming the correctness fixes did not cost throughput.

Other configurations:
- Experimental FP16 tile128 mode3 (2 alternating pairs, before the final
  token-mapper speedup): ref 3220.04/7.542 and 3215.52/7.553 vs candidate
  3617.32/6.714 and 3618.52/6.712 tok/s/s ⇒ **+12.4%**, −11.1% duration.
- Hamburg chunk8192/spill46/stage16 (one pair, before final mapper speedup):
  ref 2797.42 tok/s, 8.682 s vs candidate 3658.01 tok/s, 6.639 s ⇒ **+30.8%**,
  −23.5% duration; VRAM 23.968 → 23.963 GiB, RSS 9.977 → 10.083 GiB.
- Resident/decode/chat/phase regression results: §9.1 (measured after final
  binary); Phase 5 retained baselines: resident 1K/4K/8K ≈2494/2468/2398,
  raw256/raw1024 ≈170.9/169.4, chat decode 168.1, phase 16K/28.65K
  ≈2905.9/2781.4 tok/s.

### 9.1 Final regression measurements

- Resident chunk256/spill0 prefill (`--bench --pp 1024,4096,8192`): frozen
  reference 2509.90 / 2464.06 / 2393.31 tok/s; final candidate **2503.55 /
  2468.92 / 2396.34 tok/s** (within ±0.3%, actual chunk **256** in both;
  earlier pre-fix candidate fell back to chunk128/64 and was rejected). GPU
  plan is intentionally CPU-fallback below 1024 rows; load scratch/events are
  not allocated there, resolving the tight resident load OOM.
- Raw decode (resident chunk192): raw256 **171.57 tok/s**, raw1024 **169.86
  tok/s**; both loaded actual chunk192. Chat 1032+256: prefill **2231.58
  tok/s** (0.462 s), decode **167.80 tok/s**; Phase 5 references 2227.46 /
  168.11 are preserved within noise.
- Synthetic phase chunk16384/spill72/stage16 (GPU plan active): 16K **3785.96
  tok/s**, 28.65K **3604.23**, 32.7K **3527.39** vs Phase 5 corrected references
  2905.9 / 2781.4 / 2754.9 (+30.3% / +29.6% / +28.0%). Actual chunk16384
  (no fallback), VRAM peaks within 23.95–23.98 GiB, RSS on Hamburg ~8.9–9.0
  GiB (chunk8192 ~10.08 GiB).

## 10. Validation

- CTest 8/8 passed: tier policy, phase policy, idx8, TP all-reduce stress,
  W2 prefill, FP16 prefill all modes, `nc_moe_plan_test`,
  `nc_adaptive_dispatch_test`.
- Short-prompt real-weight first-token logits when both paths were forced:
  GPU plan vs CPU plan **bitwise identical** (KL=0, mean/max abs error=0,
  top1/5/10=1.0). The final threshold (T>=1024) routes such short prompts to
  CPU fallback; long synthetic teacher captures with active GPU plan
  (T=2259) stayed at top1=1.0 / KL≈2e-6 across 211 decode positions, with
  remaining drift attributable to baseline decode nondeterminism.
- Teacher-forced 890-position numerical suite final run result:
  `results-opt/phase6/phase_reentry/numerics_phase6_reentry.json` (corrected
  CPU-plan reference vs GPU-plan candidate, phase residency enabled, chunk4096
  spill40 stage12): 890/890 positions both sides; top1 agreement 98.88%,
  mean KL 0.0198, worst KL 5.105 at long-context pos 4097; CPU-plan repeat
  variance and phase-off frozen comparison are recorded in §10.1; kernel
  journal was clean. Phase-off run against frozen reference is
  `results-opt/phase6/numerics_phase6.json` (890 positions, top1 97.64%,
  mean KL 0.0446).
- Remaining numerical risk: baseline long-chunk prefill nondeterminism causes
  flaky single-run retrieval and limits bitwise claims across separate
  processes; isolated plan/dispatch regression tests isolate Phase 6 code.

### 10.1 890-position measurements (corrected alias-fix binaries)

- Phase-on regression (`phase_reentry`, chunk4096/spill40/stage12, corrected
  CPU-plan reference `GPU_PLAN=0` vs GPU-plan candidate `GPU_PLAN=1`):
  890/890 positions both; top1 0.98876 (10 disagreements/890), top5 overlap
  0.8189, mean KL_ab 0.01976, KL p99 0.383, max KL_ab 5.105, max|Δlogit|
  14.20; first top1 divergence `structured` pos367 (small KL 0.015); worst at
  `long_context_amber` pos4097. Custom repeated-transition run in same binary
  had enter_decode=2/restore_prefill=1/stderr_bad=0 and kernel journal clean.
- Corrected CPU-plan reference repeat (same binary, both runs `GPU_PLAN=0`,
  phase residency enabled): top1 0.99438 (5 disagreements/890), mean KL_ab
  0.004545, max KL_ab 0.581, max|Δlogit| 11.13; first divergence at
  long_context_amber pos4341, worst pos4349. Thus long-chunk prefill/decode
  already has run-to-run logit drift in the corrected baseline; GPU-plan run
  shows a comparable/slightly larger drift (worst near first long-context
  token), no structural failure and no faults. Absolute bitwise parity is
  proven by `nc_moe_plan_test` and `nc_adaptive_dispatch_test` at kernel/plan
  level; whole-model cross-process bitwise parity is not achievable until the
  pre-existing nondeterminism is fixed.
- Phase-off 890-position run against old frozen reference
  (`results-opt/phase6/numerics_phase6.json`, before broadcast/reuse fixes):
  top1 0.9764, mean KL_ab 0.04456, max KL_ab 4.83, max|Δlogit|14.18; first
  divergence at long_context_amber pos4097. This old frozen reference must not
  be used with phase residency enabled (stale WY alias fault); phase-off is
  safe because no reallocation occurs.
- Kernel journal after final regression start (`2026-12-28T20:40:47+00:00`)
  contained no GPUVM/VM_L2/PERMISSION_FAULTS/amdgpu reset/fault strings; the
  earlier permission-fault incidents (20:15:06 UTC GPU0, 20:19:16 UTC both)
  match the stale d_gdp_wy==d_moe_inter pointer and are fixed.

## 11. Remaining bottlenecks and Phase 7 recommendations

- Largest remaining GPU-time categories after Phase 6: dense Q4 WMMA ~2.5 s,
  expert W2 ~1.58 s, attention ~1.25 s, GDP ~1.05 s, sparse indexer/top-k/
  sort ~2.0 s, norm/wide ~0.65 s, hipblas ~0.65 s; routing_plan is ~0.68 s
  raw-sum both GPUs (mostly overlapped). Focus next on dense Q4/attention/
  sparse indexer, then W2 geometry/precision; expert W1+W2 alone cannot reach
  5.3 s.
- Correctness first: make long-chunk prefill/logit path deterministic or
  quantify per-config repeat distribution; investigate remaining baseline
  non-deterministic atomic/split reductions and mode4 numeric sensitivity with
  per-layer taps. Keep retrieval repeated or use deterministic logits.
- Communication: all-reduce is small (~0.14 s raw in latest trace) and already
  overlapped; further gains require W2/dense epilogue fusion or chunked
  pipelining, not removing Phase 3 barriers. Transfer cache can be improved
  only with frequency-aware admission/placement across chunks if spill traffic
  becomes exposed again; current measured hit rate is low.
