# Phase 11.9 — Native Strata TP2/EP2/EAGLE-3 performance and correctness

## 1. Executive summary

This phase targeted the native NemoChonk Uncensored MXFP4_MOE engine on two RX 7900 XTX cards (gfx1100, TP2/EP2, Profile C, BF16 KV, shared stock EAGLE-3 v9 sidecar). It froze the Phase 11.8 release binary (`683c43f1...`) and measured all reported work against that release or against controlled diagnostics.

Implemented and validated:

- Pinned, batched speculative-logit D2H transfer in the TP2 path.
- Opt-in producer-fused all-reduce for T=2..6 direct verification (`STRATA_NC_FUSED_AR_VERIFY=1`).
- Sampled short-context adaptive policy: calibrated D2 vs Off with posterior expected-rate backoff; no prior-only D1/D3 detours.
- T=1 MoE spill-ring copy grid reduced from K*32=256 CTAs to 32 CTAs looping over all K tasks, ring-stats D2H gated by export, and deterministic W2 non-participating partials zero-filled in-kernel so caller memsets are removed.

Measured headline results (six Krater write tasks, seeds 42-44, 400 tokens each, Profile C BF16, spill46/stage16/ring, sampled temp 1.0/top-p .95/min-p .005/top-k 0, low reasoning, MTP with shared v9 sidecar):

| Configuration | Phase 11.8 release | Phase 11.9 final | Change |
|---|---:|---:|---:|
| Sampled decode, MTP OFF | 150.14 tok/s | 154.73 tok/s | +3.1% |
| Sampled decode, fixed D2, fused AR verify | 189.35 tok/s | 195.74 tok/s | +3.4% |
| Sampled decode, auto policy (max depth 5), fused AR verify | 179.78 tok/s | 197.21 tok/s | +9.7% |
| Total request time, 18 requests, OFF | 51.216 s | 49.797 s | -2.8% |
| Total request time, fixed D2 | 41.326 s | 40.089 s | -3.0% |
| Total request time, auto | 43.353 s | 39.815 s | -8.2% |

Correctness: controlled fixed-D2 seed 42 replay matched the baseline on 6/6 responses and `1143/2506` accepted/drafted counters; fixed D5 matched 1/1 on T=6 (`83/330`); OFF matched the pre-integration optimized build on 6/6; full CTest passed 16/16.

Targets not fully reached: OFF 165 tok/s, MTP 210 tok/s, adaptive 205 tok/s, verify T=3 <7.5 ms / T=6 <9.5 ms, and prefill 5200 tok/s remain open. The long-context prefill was ~4780 tok/s on both the frozen release and the tested prefill path; no prefill optimization was promoted this phase. Details and exact numbers are below.

## 2. Agent investigations and contributions

- **Agent F — independent architecture research (read-only).** Compared current native source and Krater, inspected recent docs and the Phase 11.9 T=1 trace. Produced ranked backlog in `PHASE11_9_AGENT_F_RESEARCH.md`: pinned/GPU-filtered sampling, producer-fused verify AR, draft-head cost, T=1 launch-chain reduction, verify ring copy serialization, prefill host/copy overlap. Corrected the assumption that `STRATA_NC_DRAFT_HEAD=q4` is a no-op; measurement showed it runs but is not faster.
- **Agent D — sampling and speculative policy.** Analyzed Phase 11.8 artifacts and round timing, wrote controller changes and CPU tests, and documented replay analysis in `PHASE11_9_AGENT_D_POLICY.md`. Lead added sampled short-context hold-incumbent and D2-only/Off candidate rules after observing real trace detours into D1/D3. CPU policy tests pass.
- **Agent B — multi-GPU communication.** Static analysis identified the T=1-only `fused_ar_on` gate, the multi-row Q4 launcher dropping the producer descriptor, the need for T=1-only guard separation, and the Q4 eligibility requirement. No files were modified by the agent; the lead implemented its plan and validated T=3/T=6 exact parity.
- **Agent C — MTP/EAGLE-3.** Implemented register-blocked multi-row Q4/Q8 draft-head GEMV kernels (4 rows/warp, activation reuse, identical arithmetic order). Lead tested 8-warp/256-thread and 16-warp/512-thread variants; draft median stayed 1.186-1.187 ms versus ~1.12 ms default, so the change was reverted. This established that the draft LM head is not the dominant part of the 1.12 ms draft cost.
- **Agent E — MoE and memory systems.** Implemented ring-copy 32-CTA task loop, conditional ring-stats D2H, and deterministic W2 zero-fill eliminating 56 memsets per step across both ranks. Static review found the W2 memset was required only for remote-rank task slots; kernel now writes `+0.0f` there explicitly. Prefill investigation reported no safe in-scope quick win; bottlenecks remain dense Q4/indexer/copy overlap.
- **Agent A — dense GPU kernels.** Implemented a fused T=1 clamp-ReLU2 + Q4 W2 prep path. It preserved exact outputs (6/6 parity OFF and D2) but regressed measured throughput (OFF 152.95 vs 154.72; D2+far 194.88 vs 195.61), so it was fully reverted before final build.
- **Agent G — independent correctness review.** Reviewed final diff statically. No confirmed bug in pinned logits, multi-row FusedAr, ring copy, or W2 zero-fill. Raised two release-policy/behavior notes and one eligibility guard gap. Lead added the missing `R == 3 && H <= 6144 && (H & 127) == 0` guard to fused AR verify, corrected policy comments/documentation, and disclosed that sampled short-context auto is intentionally D2/Off only. G also noted round-summary counts cover speculative `[mtp-time]` rounds only; headline throughput uses complete request rows and is unaffected.

## 3. Changes implemented

### 3.1 Pinned batched speculative logits

- `Impl` in `nc_engine.cu` allocates `6 * vocab_size * sizeof(float)` bytes of pinned host memory (~6 MiB at V=262144), freed in unload and destructor.
- `tp_read_logit_rows()` copies the full bounded verification window once per rank with `cudaMemcpy2DAsync` into row-major pinned storage and syncs each rank once.
- `tp_step_mtp_impl()` passes pointers into pinned rows to the unchanged exact `nc_spec_verify_drafts()`.
- The target model, sampling math, RNG order, acceptance/residual correction and target logits are unchanged.

### 3.2 Producer-fused all-reduce for T=2..6 direct verification

- Env-gated `STRATA_NC_FUSED_AR_VERIFY=1`; default off keeps the established path.
- `launch_q4_decode_impl()` in `nc_s8k_kernels.cuh` now invokes `k_q4_gemv_256<M, bf16, NW, true>` for M=2..6 when a producer descriptor is enabled.
- `nc_engine_tp.inc` separates `fused_ar_t1` from `fused_ar_verify`, keeps T=1-only auxiliary branches guarded by `fused_ar_t1`, and checks all eligibility conditions: TP2 producer support, direct-verify request, geometry `L=768, I=4096, K<=10`, all mixer `wo` / dense `w2` / MoE `shared_w2` Q4 with valid dimensions, direct verify on all MoE blocks, packed sizes/alignment within the fast ring, Q4 WMMA decode off, and `R==3, H<=6144, H%128==0`.
- Producer kernels call the existing `nc_tp_producer_epilogue` once per CTA after output stores: device fence, per-descriptor completion counter, last-CTA host-ring copy, system-scope publish/acquire, identical FP32/BF16 addition order. No new communication buffer or fence semantics were introduced.

### 3.3 Adaptive MTP policy

- Sampled short-context neural cost prior uses the measured calibrated slope `base * (1.10 + 0.20*depth)` instead of generic `1 + 0.4*depth`.
- Removed the short zero-accept-streak hard-loss trigger; backoff is driven by posterior expected committed tokens/ms versus loaded Off with hysteresis.
- For sampled short contexts (`mode==1, regime==0`) with cap >=2, candidates are calibrated D2 and Off only. This intentionally avoids prior-only D1/D3+ detours; greedy and long-context policies retain their broader search. Off remains the posterior fallback.
- Tests cover sampled D2 startup, depth-1 cap behavior, short zero streak, sustained rejection backoff, and existing policy suites.

### 3.4 T=1 MoE ring and deterministic W2 launch reductions

- `k_tp_spill_ring_copy` launches 32 CTAs × 256 threads instead of `K*32` (256 CTAs) and loops over all K tasks; each active task is copied cooperatively with the same thread mapping, uint4 path and byte tail. Plan/copy ordering and slot ownership are unchanged.
- The per-layer ring-stats 32-byte D2H copy on the copy stream is gated by `STRATA_NC_ENABLE_SPILL_STATS`, the only consumer of those stats.
- `k_mxfp4_w2_accum_col_t1<SPLITS>` explicitly writes `0.0f` to every owned partial slot for non-participating tasks. Caller `cudaMemsetAsync` calls are removed for the w2col `SPLITS=1` and split>1 branches; participating partial values and reduction order are unchanged. Non-w2col/det paths retain their memsets.

### 3.5 Tooling

- `tools/phase11/phase11_9_bench.py` — persistent six-write runner for off/d1-d5/auto/adapt, optional round timing, exact fixed-schedule comparison.
- `tools/phase11/phase11_9_holdout.py` — held-out sampled prompts (Russian, code, CSV, planning, prose, JavaScript fix).
- `tools/phase11/phase11_9_hamburg.py` — reproducible Hamburg prefill check.
- `tools/phase11/phase11_7_verify.py` — allows `STRATA_NC_FUSED_AR_VERIFY` override.
- `tools/phase11/bench_phase11_final.py` — pre-existing user file preserved and committed unchanged.

## 4. Git commits and final binary

Final binary: `Z:\AI\strata-rdna3\build-nemochonk-phase-compact\strata-nemochonk-pr`
SHA-256: `da55514ae0b609cdbb14568a5535784f13cf05029fe58cd229d8d2fcd7b22cd3`

Frozen baseline SHA-256: `683c43f1789ae26a117fa1807c1242f1a10f61f4562516c3baa61f7967de013c`

Commits on `perf/nemochonk-phase` above `aa519360`:

- `d712be0e` `perf(nemochonk-tp): calibrate sampled adaptive MTP policy`
- `f3600c6b` `perf(nemochonk-tp): fuse verify all-reduce and cut MoE and logit overhead`
- `18bd601a` `test(nemochonk-tp): add Phase 11.9 benchmark and verification tools`
- `45898d18` `chore(nemochonk-tp): preserve final alternating benchmark helper`
- Documentation commit for this report and Phase 11.9 records follows.

## 5. Before/after performance

Workload and accounting match Phase 11.8: six original Krater write prompts, three seeds 42/43/44, 400 generated tokens per request, 18 requests per configuration, 7182 emitted decode tokens counted (`gen_tokens - 1`); throughput = emitted decode tokens / sum of engine decode seconds. Prefill, weight loading and rejected proposals are excluded. All GPU work was serial.

| Mode | Emitted tokens | Decode ms | Decode tok/s | 18-request total ms | Accepted/drafted |
|---|---:|---:|---:|---:|---:|
| 11.8 OFF | 7182 | 47836.2 | 150.14 | 51216.2 | — |
| 11.9 OFF | 7182 | 46415.7 | 154.73 | 49796.5 | — |
| 11.8 fixed D2 | 7182 | 37930.2 | 189.35 | 41326.3 | 3440/7510 |
| 11.9 fixed D2 + fused AR | 7182 | 36692.2 | 195.74 | 40088.5 | 3440/7510 |
| 11.8 auto5 | 7182 | 39949.3 | 179.78 | 43353.4 | 2783/6065 |
| 11.9 auto5 + fused AR | 7182 | 36417.3 | 197.21 | 39814.8 | 3447/7343 |

Internal prefill for the 18 short requests stayed ~3.35-3.37 s total (not a target of these changes).

## 6. Sampled decode with MTP OFF versus MTP ON

- OFF improved from 150.14 to 154.73 tok/s (+3.1%), driven by the ring-copy/W2 launch reductions.
- Fixed D2 with producer-fused verify AR improved from 189.35 to 195.74 tok/s (+3.4%; +2.6% over baseline with matching trajectory). Request total fell 41.326 s -> 40.089 s.
- Auto5 with the calibrated policy and fused AR improved from 179.78 to 197.21 tok/s (+9.7%) and beat fixed D2 in aggregate on this sampled workload by +0.75% (197.21 vs 195.74), while fixed D2 was faster on reasoning1 (192.48 vs 182.43). Adaptive request total improved 43.353 s -> 39.815 s (-8.2%).
- The four-stage gain on fixed D2 was: pinned batch logits ~+0.9% seed 42; producer-fused verify AR further ~+1.9% seed 42; ring/W2 reductions ~+1.0% seed 42. Seed-level and aggregate values are not additive due noise/trajectory.

## 7. Fixed depth 1–5 and adaptive

Fixed depths other than D2 were measured on seed 42 only; full three-seed values exist for D2 and auto5.

| Depth / policy | Seed 42 decode tok/s | 3-seed aggregate tok/s | Accepted/drafted (seed42) |
|---|---:|---:|---:|
| D1 + fused AR | 188.46 | not measured | 871/1527 |
| D2 + fused AR | 195.61 | 195.74 | 1143/2506 |
| D3 + fused AR | 200.67 | 192.98 | 1317/3240 |
| D4 + fused AR | 177.82 | not measured | 1317/4376 |
| D5 + fused AR | 162.47 | not measured | 1311/5445 |
| Auto5 + fused AR | 196.57 | 197.21 | 1147/2455 (seed 42) |

D3 exceeded D2 on seed 42 (200.67 vs 195.61) but its full three-seed aggregate was lower (192.98 vs 195.74): acceptance fell on seeds 43/44 (3819/10119 drafted across tasks). D4/D5 regressed further as extra rejected proposals outweighed acceptance. D2 remains the recommended fixed depth; D3 is only a workload-specific option on acceptance-rich contexts.

## 8. Per-workload results

All values are decode tok/s across three seeds unless noted.

| Workload | 11.8 OFF | 11.9 OFF | 11.8 D2 | 11.9 D2 + far | 11.8 auto5 | 11.9 auto5 + far |
|---|---:|---:|---:|---:|---:|---:|
| Reasoning 1 | 151.06 | 155.94 | 186.31 | 192.48 | 163.98 | 182.43 |
| Reasoning 2 | 150.35 | 154.97 | 185.83 | 192.25 | 171.81 | 188.16 |
| New code | 150.79 | 155.71 | 180.65 | 186.98 | 175.02 | 192.17 |
| Edit a file | 149.67 | 153.39 | 204.54 | 211.62 | 218.62 | 221.23 |
| JSON | 149.05 | 153.93 | 207.66 | 214.15 | 188.65 | 227.80 |
| Prose | 149.92 | 154.48 | 175.48 | 181.37 | 170.43 | 181.36 |
| **Aggregate** | **150.14** | **154.73** | **189.35** | **195.74** | **179.78** | **197.21** |

No workload regressed versus its same-mode Phase 11.8 counterpart. Edit/JSON favor the adaptive policy; reasoning1 favors fixed D2.

## 9. T=1..6 verification latency

Controlled target-only diagnostic: forced d1..d5 cycle, existing English continuation, target verification only, excluded warmup, four repeats × ten cycles; median round ms. Frozen baseline `683c43f1` and final `da55514a` with `STRATA_NC_FUSED_AR_VERIFY=1` were measured in the same session.

| T (anchor + drafts) | Baseline median ms | Final + fused AR median ms | Change |
|---:|---:|---:|---:|
| 2 | 7.798 | 7.591 | -2.7% |
| 3 | 8.452 | 8.219 | -2.8% |
| 4 | 9.546 | 9.480 | -0.7% |
| 5 | 10.090 | 10.071 | -0.2% |
| 6 | 10.600 | 10.635 | +0.3% (noise/regression) |

All measured windows accepted the complete forced prefix. T=3 <7.5 ms and T=6 <9.5 ms targets were not reached. Final D2 round timing previously showed draft ~1.12 ms, target submit ~3.1-3.2 ms, verify wait ~5.2 ms, rollback/refresh ~0.15 ms, round median ~9.7-9.9 ms.

## 10. Draft cost breakdown

Controlled Phase 11.8 history (unchanged draft path): D1 0.543 ms, D2 1.094 ms, D3 1.651 ms, D4 2.187 ms, D5 2.732 ms; D2 refresh 0.133 ms. Fresh Phase 11.9 round timing measured D2 draft median ~1.12 ms (host+device). Experiments in this phase showed:

- Custom Q4 draft head (`STRATA_NC_DRAFT_HEAD=q4`) with the old kernel: draft 1.1695 ms, aggregate neutral (~188.95-190.56 tok/s seed 42 due changed proposals).
- Register-blocked multi-row Q4/Q8 kernels reusing activation loads fourfold and reducing CTAs to 2048-4096: draft remained 1.186-1.187 ms, slower than the default head. Reverted.
- Therefore the ~1.12 ms draft cost is dominated by draft-layer computation/submission, not the draft LM head; device-side chaining/device proposal buffers or further layer-kernel fusions are the remaining levers.

## 11. Multi-GPU synchronization improvements

- Producer-fused AR was added to T=2..6 direct verify: mixer `wo`, dense `w2`, and deferred MoE `shared_w2` (which also sums latent f32 + shared bf16) now publish and exchange inside the producer epilogue, removing standalone fast AR kernels from those windows. This matches the T=1 protocol and arithmetic order.
- Controlled T=3 median improved 8.452 -> 8.219 ms and verify wait in D2 round timing improved ~5.41 -> ~5.21 ms; aggregate fixed D2 improved 189.35 -> 195.74 with the other changes.
- A standalone D2 seed42 timing after fused AR showed exact acceptance histogram and lower round median (9.675 ms vs 9.891 ms) with verify wait 5.209 vs 5.443 ms.
- No direct peer-VRAM path, no removal of fences, no change to timeout/watchdog, and no change to ring slot safety were made. T=1 producer wait imbalance remains a bottleneck in the T=1 profile.

## 12. Correctness and numerical validation

- Full CTest on final build `da55514a`: **16/16 passed**, including `nc_mtp_policy_test`, `nc_spec_sampling_test`, `nc_tp_ar_stress`, `nc_verify_moe_test`, `nc_w2_col_test`, `nc_adaptive_dispatch_test`, `nc_dense_q4_test`; log `results-opt/phase11_9/ctest_final.log`.
- Fixed D2 seed42 sampled response + acceptance parity versus frozen baseline (`ref_d2_rt_s42`): 6/6 equal, accepted/drafted 1143/2506, identical accepted histogram.
- Fixed D5 (T=6) single-task sampled parity: 1/1 equal, accepted/drafted 83/330.
- OFF seed42 final parity versus the pre-integration optimized build: 6/6 equal.
- Fusion experiments (Agent A, Agent C) were validated for parity where applicable and reverted when neutral/slower.
- Held-out prompts, Hamburg strict output and Profile A smoke results are recorded in Section 12.1; no model files were changed and no training/fine-tuning was performed.

### 12.1 Held-out, long-context and Profile A checks

Held-out sampled prompts (six previously unseen prompts: Russian explanation, Python merge, CSV table, planning, prose, JavaScript fix; seed 45, up to 160 tokens, Profile C BF16, same engine settings):

| Prompt | OFF tok/s | Fixed D2 + far tok/s | Auto5 + far tok/s |
|---|---:|---:|---:|
| Russian explain | 156.00 | 166.69 | 173.43 |
| Python merge | 149.12 | 243.67 | 239.07 |
| CSV table | 150.45 | 249.45 | 245.94 |
| Planning | 146.66 | 204.46 | 171.71 |
| Prose | 148.27 | 165.48 | 142.97 |
| JavaScript fix | 147.07 | 214.39 | 200.43 |
| **Aggregate** | **149.61** | **204.87** | **193.63** |

Emitted decode tokens differ slightly between modes because sampling trajectories reach EOS at different points (OFF 800, D2 787, auto 758 tokens; token totals are emitted tokens only). On this unseen set fixed D2 beat OFF by +36.9%, but the sampled auto policy was 5.5% below fixed D2 because posterior backoff/off periods hurt planning and prose despite winning on Russian. This is an honest generalization limitation of the D2/Off sampled policy; fixed D2 remains the recommended MTP mode for unseen workloads.

Hamburg 24,287-token prompt, Profile C BF16, ctx32768/chunk8192, phase-resident spill46/stage16/ring, high reasoning, gen256:

- Frozen baseline `683c43f1`: prefill 5.081 s = 4780.32 tok/s; strict final `34236`; stdout SHA-256 `a7aa15e4...`.
- Final `da55514a`: prefill 5.076 s = 4784.80 tok/s (+0.1%, within noise); strict final `34236`; identical stdout SHA-256 `a7aa15e4...`. Prefill target 5200/6000 was not reached; no promoted prefill change.

Profile A smoke (`--profile A`, greedy, `--ids 1,21424 --gen 32`): frozen baseline and final both rc=0 with identical stdout SHA-256 `07f873c0508bd666493563914863ff01dd11a1598dab475d6419377983946f7a` (132 bytes); `profileA_smoke.json` reports `equal: true`. This confirms the Profile A independent quality reference remained byte-identical on the smoke workload.

## 13. Memory overhead

- Pinned speculative logits: `6 * V * 4` bytes = 6 MiB at V=262144, host only; no extra VRAM allocation. Freed on unload/destructor.
- Fused AR verify uses existing mapped-host bridge slots and descriptor counters; no new communication buffer.
- Ring/W2 changes add no buffers; ring copy uses the same 32*256 thread workgroup budget per task and fewer CTAs.
- No persistent duplicate weight copies were added. Model weights and KV format were not modified.

## 14. Rejected experiments and reasons

- **A: clamp-ReLU2 + Q4 W2 prep fusion** — exact parity but OFF 152.95 vs 154.72 and D2+far 194.88 vs 195.61; reverted (lower launch count did not translate to wall time, likely occupancy/prep balance).
- **C: multi-row Q4/Q8 draft head** — draft 1.186-1.187 ms vs ~1.12 ms default; no throughput benefit; reverted.
- **Existing `STRATA_NC_DRAFT_HEAD=q4`** — draft 1.1695 ms; aggregate ~neutral; not recommended.
- **`NCX_TOPK_WARP=1`** — OFF 149.91 vs 154.72 tok/s; warp-per-token router slower on gfx1100 despite lower isolated kernel time; rejected.
- **Prior-only sampled exploration (auto5 first policy)** — 182.64 tok/s seed42, spent 899 rounds at D1 and 226 at D3, losing to fixed D2; replaced by D2/Off sampled-short policy.
- **Whole-pass CUDA graph replay** — previously measured -17% on Strata; outside this phase's changes, kept off by configuration.
- **Direct peer-VRAM AR** — historically slower/less coherent on gfx1100 than mapped-host; not enabled.

## 15. Remaining architectural bottlenecks

1. **T=1 launch chain and rank imbalance.** Baseline T=1 trace (inflated wall, relative shares) showed ~848 kernel launches per rank per step, 79,711 kernel rows over 47 steps, rank0 union busy 74.5% vs rank1 62.7%, and `k_q4_gemv_256_prep<32,bf16,true>` 100.2 ms on agent0 vs 29.0 ms on agent1 (producer-AR wait asymmetry). Host launch/submission and GPU inter-kernel gaps remain major.
2. **MTP round cost.** Fixed D2 round ~9.7-10 ms consists of ~5.2 ms verify wait, ~3.1-3.2 ms target submission, ~1.1 ms draft, ~0.15 ms rollback/refresh; draft layers, target verify T=3, and host submission dominate. Removing the draft entirely (theoretical, not achievable) would only give ~11-13% on the round; reaching 220+ requires simultaneous verify and launch/submission reductions.
3. **Prefill.** Hamburg 24,287 ~4780 tok/s internal prefill (5.08 s) remains far from 5200/6000; prior profiling attributes cost to dense Q4 WMMA/indexer/attention/GDP and exposed copy/idle, not a single kernel change in this phase's scope.
4. **Depth acceptance sensitivity.** D3 seed42 reached 200.67 tok/s but its three-seed aggregate fell to 192.98 (acceptance 3819/10119), below D2; acceptance-aware D2/D3 selection could still help on high-survival contexts, but a simple deeper default is not justified.
5. **Sampling CPU/D2H.** Pinned batch helped speculative rounds; OFF still copies full 262k vocab per token pageable and scans on CPU. GPU candidate screening / pinned OFF row could recover further percent-level OFF time without changing the distribution.

## 16. Recommended runtime configuration

Keep the Phase 11.8 profile C setup and shared original EAGLE-3 v9 sidecar, BF16 KV, graphs off, mixed expert placement:

```bash
export STRATA_NC_DRAFT_TP=3
export STRATA_NC_EAGLE3=1
export STRATA_NC_VERIFY_DIRECT=1
export STRATA_NC_TP_SPILL=46
export STRATA_NC_TP_SPILL_STAGE=16
export STRATA_NC_SPILL_DECODE_RING=1
export STRATA_NC_FUSED_AR_VERIFY=1
```

Fixed depth 2 (recommended default):

```bash
--mtp 1 --mtp-gguf "$STOCK_MTP" --mtp-depth 2 --mtp-adaptive 0 --mtp-sample 1
```

Adaptive alternative (sampled short-context D2/Off policy; best measured aggregate 197.21 tok/s):

```bash
--mtp 1 --mtp-gguf "$STOCK_MTP" --mtp-depth 5 --mtp-policy auto --mtp-adaptive 0 --mtp-sample 1
```

D3 (`--mtp-depth 3`) was faster only on seed 42; its three-seed aggregate was below D2, so keep D2 as the generic default. Keep MTP off for deterministic unloaded baseline. Do not use `STRATA_NC_DRAFT_HEAD=q4` or `NCX_TOPK_WARP=1` for speed.

## 17. Gap to 200, 220 and 250 tok/s

Using measured final values (sampled decode, emitted tokens only):

| Target | Fixed D2 195.74 | Auto5 197.21 | Required gain vs D2 |
|---:|---:|---:|---:|
| 200 | +4.26 tok/s (+2.2%) | +2.79 tok/s (+1.4%) | 2.2% |
| 220 | +24.26 tok/s (+12.4%) | +22.79 tok/s (+11.6%) | 12.4% |
| 250 | +54.26 tok/s (+27.7%) | +52.79 tok/s (+26.8%) | 27.7% |

These are arithmetic gaps, not predictions. A 220 tok/s round requires either ~8.8 ms at current 1.93 committed tokens/round or higher acceptance/committed tokens per round. With current D2 histogram, average accepted/round ≈0.92 and committed ≈1.92. Even ideal zero-cost drafting cannot reach 250 without also reducing target verify time per round; 250 requires roughly 1.7-1.8× current effective round rate.

## 18. Additional optimizations likely to deliver material improvements without training

Ranked by estimated leverage on this hardware (estimates, not measured promises):

1. **T=1/T=3 launch and synchronization reduction** — fuse remaining elementwise/norm/copy/router sequences and reduce rank0 producer-AR wait via balanced rank scheduling or publish-only + consumer fusion. T=1 trace shows ~848 launches/rank/step and 113-166 ms idle gaps over 47 traced steps; even a 10-15% cut can move OFF and MTP materially.
2. **Verify T=3..6 kernel and schedule cost** — target round remains dominated by ~3.1 ms host submission + ~5.2 ms wait; investigate fewer launches, grouped/unrolled verify windows, or consumer-side fusion. Controlled T=3 is 8.219 ms vs target <7.5 ms.
3. **Draft layer host/device chain** — ~1.1 ms per D2 round now known to be layer/host dominated, not LM-head dominated. Device-side chained proposals/argmax or fusing draft norm/add/attention/expert steps is needed; removing most of this would be a ~10% MTP lever but requires resolving embedding lookup on device.
4. **Acceptance-aware D2/D3 selection** — D3 helped seed 42 (200.67) but full three-seed aggregate was 192.98 vs D2 195.74; only selective use on high-survival contexts is promising, and requires held-out gating.
5. **OFF GPU candidate screening / pinned logits** — full-vocab 262k D2H per OFF token and CPU filtering remain; transferring only min-p/top-p survivors from both TP shards while preserving sorted candidate weights could recover 1-3% OFF without changing the distribution.
6. **Prefill long-context pipeline** — Hamburg 24,287 needs 5200+ (8.8% over measured baseline) and 6000+ (+25%). Prior profile points to dense Q4/indexer/attention/GDP plus exposed copy/idle; overlapping H2D/D2D expert staging with independent SM work and reducing dense Q4/indexer cost are the likely paths, with 256 MiB safety policy preserved.
7. **T=1 deterministic W2 reduction fusion** — remove the last `k_mxfp4_reduce_t1_partials` launch with a completion-counter epilogue while preserving fixed FP32 tree order; smaller (~1%) expected gain.

## 19. Artifacts and reproduction

Server build root: `Z:\AI\strata-rdna3\build-nemochonk-phase-compact`
Results: `results-opt/phase11_9/` (not committed, on server/Z): `baseline/`, `final_off/`, `final_d2_far/`, `final_auto5_far/`, `final_d1_far_s42/`, `final_d3_far/`, `final_d4_far_s42/`, `final_d5_far_s42/`, `final_holdout_{off,d2,auto}/`, `final_d3_far/`, `verify_base/`, `verify_final_far/`, `profileA_smoke.json`, `final_hamburg.log`, `ctest_final.log`, `profile_t1_base/`.

Reproduction commands require the server paths and fixtures described in `PHASE11_6.md` / `PHASE11_8.md`; examples:

```bash
export LD_LIBRARY_PATH=/opt/rocm/core-10.2/lib:/opt/rocm/lib
T=../src-nemochonk/rdna3/nemochonk-tp/tools/phase11
B=results-opt/phase11_9
python3 "$T/phase11_9_bench.py" "$B/repro_off" --variant off --seeds 42 43 44
python3 "$T/phase11_9_bench.py" "$B/repro_d2" --variant d2 --seeds 42 43 44 \
  --env STRATA_NC_DRAFT_TP=3 --env STRATA_NC_FUSED_AR_VERIFY=1
python3 "$T/phase11_9_bench.py" "$B/repro_auto" --variant auto5 --seeds 42 43 44 \
  --env STRATA_NC_DRAFT_TP=3 --env STRATA_NC_FUSED_AR_VERIFY=1
python3 "$T/phase11_7_verify.py" "$B/repro_verify" --mode target_only --repeats 4 \
  --env STRATA_NC_FUSED_AR_VERIFY=1
python3 "$T/phase11_9_holdout.py" "$B/repro_holdout" --variant auto5 --seeds 45 \
  --env STRATA_NC_DRAFT_TP=3 --env STRATA_NC_FUSED_AR_VERIFY=1
python3 "$T/phase11_9_hamburg.py" repro_hamburg
```
