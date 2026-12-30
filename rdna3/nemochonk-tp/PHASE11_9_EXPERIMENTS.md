# Phase 11.9 experiments

All timings are measured on 2 × RX 7900 XTX, TP2/EP2, profile C, BF16 KV, same six-write sampled workload unless stated. Diagnostic timings (`MTP_ROUND_TIMING=1`, oracle) are excluded from headline throughput.

## Baseline references

- Frozen binary `683c43f1...`; release artifacts under `results-opt/phase11_8/{release_off,release_on,d2_fixed,d2_safe}`.
- Aggregate sampled decode: OFF 150.14 tok/s; AUTO5 179.78; FIXED D2 189.35.
- Request total (18): OFF 51.216 s; AUTO5 43.353 s; D2 41.326 s.
- Controlled verify: T2 7.791, T3 8.408, T4 9.521, T5 10.130, T6 10.609 ms.
- Controlled draft: D1 .543, D2 1.094, D3 1.651, D4 2.187, D5 2.732 ms; refresh D2 .133 ms.

## Experiment log

### E0 — baseline freeze (2026-12-30)

- Confirmed frozen binary SHA-256 matches Phase 11.8 release.
- Recomputed aggregates from Phase 11.8 rows: 7182 timed tokens, 47836.24/39949.33/37930.20 decode ms (OFF/AUTO5/D2).
- No code changes.

### E1 — DRAFT_HEAD=q4 (baseline binary + q4 env, seed 42, 6 tasks)

- `results-opt/phase11_9/d2_q4_s42`: 188.95 tok/s vs baseline seed42 189.12, accepted 1157/2488 vs 1143/2506. Draft-head mode changed trajectories; aggregate neutral.
- `results-opt/phase11_9/d2_q4_rt_s42` (round timing): draft median **1.1695 ms** vs baseline ref rounds **1.119 ms**; round 9.945 ms. Q4 custom head is *slower* than the default S8_K `nc_linear` head, despite half the weight bytes. Static cause: `k_draft_q4_gemv_m1` assigns one warp per output row and reloads ~3 KB activation image per row (96 blocks x 2 int4 loads) vs ~1.5 KB weights; 128-thread CTAs and 32k blocks. Candidate: register-blocked multi-row Q4/Q8 head reusing activation block loads across 4-8 rows. Hypothesis draft_ms 1.12 -> ~0.85-0.90.

### E2 — H1 pinned batched speculative logits (prototype)

- Code: local `nc_engine.cu` adds pinned 6*V host staging + `tp_read_logit_rows` (one `cudaMemcpy2DAsync` per rank + one sync per rank); `nc_engine_tp.inc` copies full verify window once and passes pinned row pointers to unchanged `nc_spec_verify_drafts`.
- Build SHA `fcbeb12f...`; exact parity: 6/6 responses and acceptance counters vs baseline `ref_d2_rt_s42` (1143/2506).
- Seed 42: **190.01 tok/s** vs baseline same-session 188.28 (+0.9%); round median **9.891 ms** vs 9.994 ms; mean 10.044 vs 10.152 ms. Draft unchanged (1.12). Still copies all rows up front (extra tail rows on rejection); compare with progressive pinned rows before finalizing. Memory overhead ~6.3 MB pinned host.

### E3 — T=1 sampled decode kernel profile (baseline binary, 47 decode steps)

- Command: `rocprofv3 --kernel-trace --memory-copy-trace` on frozen Phase 11.8 binary, one short sampled chat, gen48, profile C, spill46/stage16/ring, MTP off. Artifacts: `results-opt/phase11_9/profile_t1_base/` + `decode_report.json`.
- Trace inflates wall (window 444.7 ms / 47 steps = 9.46 ms/step vs actual ~6.64 ms sampled token); use relative shares, not absolute throughput.
- Rank imbalance: agent0 union busy 331.2 ms (74.5%), agent1 278.7 ms (62.7%). `k_q4_gemv_256_prep<32,bf16,true>` (producer-AR fused) agent0 100.2 ms vs agent1 29.0 ms; `k_q4_gemv_256<...,true>` 44.4 vs 40.2 ms. Matches historical producer-fused wait asymmetry.
- Launch count: 79,711 kernel rows for 47 steps (~848 launches per rank per step). Massive small-kernel overhead/idle gaps (agent0 113.5 ms gap, agent1 166.0 ms).
- Hot kernels in decode window (both agents raw sum): Q4 prep fused 129.4 ms; Q4 GEMV plain 105.8 ms; Q4 GEMV fused 84.7 ms; `k_tp_spill_ring_copy` 59.5 ms (2632 calls, 22.6 us avg); `k_mxfp4_w1_act_direct_t1` 38.9 ms; `k_wide_read_rmsnorm_v4` 39.3 ms; router 27.1 ms; `k_mxfp4_w2_accum_col_t1` 21.4 ms; `k_gdp_recurrence` 18.4 ms; `k_tp_spill_ring_plan` 12.8 ms; runtime fill/copy kernels `__amd_rocclr_fillBufferUnAligned` 12.2 ms / `__amd_rocclr_copyBuffer` 23.4 ms.
- Per-MoE-layer deterministic W2 path currently issues memset + quant + accum + reduce launches (`nc_kernels.cu:10347-10394`); ring copy launches K*32=256 CTAs even on hits (`nc_kernels.cu:9795-9807`). Both are launch-count reduction candidates.

### E4 — Agent D policy (calibrated sampled prior + posterior backoff) and hold-incumbent tweak

- Agent D changes in `nc_mtp_policy.hpp`: sampled short-context prior `base*(1.10+0.20*depth)`, remove zero-accept streak hard loss, hysteresis only immediate to Off; tests pass.
- First GPU auto5 seed42 (H1 + D): 182.64 tok/s; trace run 184.38. Trace action mix: D1 899 rounds, D2 255, D3 226, D4 27, D5 2, off 17; policy switched to D1 on edit/json and over-probed D3, losing vs fixed D2.
- Lead tweak: in sampled short context disallow untrusted-depth override of incumbent neural unless clear win, and disable prior deeper-depth probe. `nc_mtp_policy_test` PASS.
- Re-run auto5 seed42: **190.10 tok/s**, accepted 1067/2191, decode 12593.34 ms vs baseline auto5 seed42 181.53; matches/beats fixed D2 baseline 189.12 and H1 D2 190.01 on this seed. Per-task: edit 210.57, JSON 232.47, new code 183.65, prose 178.81, reasoning1 174.50 (regression vs D2 188.10), reasoning2 174.11. Needs seeds 43/44 and held-out validation.

### E5 — Opt-in producer-fused all-reduce for T=2..6 verify (`STRATA_NC_FUSED_AR_VERIFY=1`)

- Lead implemented from Agent B findings (B: static analysis, no edits): `launch_q4_decode_impl` now dispatches `k_q4_gemv_256<M, bf16, NW, true>` for M=2..6 when `ar->enabled`; `nc_engine_tp.inc` adds `fused_ar_t1` and env-gated `fused_ar_verify` with full eligibility check (all mixer wo, dense w2, MoE shared_w2 are Q4; verify_direct_for active; packed bytes/alignment valid; Q4 WMMA decode off). T=1-only aux branches remain guarded by `fused_ar_t1`; default env off is byte-identical Phase 11.8 path.
- Build `08c69679...`; D2 seed42 with env on: **193.66 tok/s** vs H1 env-off 190.01 and frozen baseline 189.12. Round median **9.675 ms** (mean 9.853) vs H1 9.891 (10.044); verify_wait median 5.209 vs 5.443. Exact parity: 6/6 responses and acceptance counters `1143/2506` vs baseline `ref_d2_rt_s42`; accepted histogram identical (0:535,1:293,2:425). Targets still pending C/A/E improvements.

### E6 — Register-blocked multi-row draft head (Agent C, rejected)

- Agent C implemented Q4/Q8 draft head GEMV with 4 rows/warp and reused activation image per block; lead tried 8-warp/256-thread and then 16-warp/512-thread CTA variants, pointer-base addressing. Arithmetic order preserved.
- Measured with `STRATA_NC_DRAFT_HEAD=q4` + fused AR on D2 seed42: draft_ms median 1.186 ms (8 warps) / 1.187 ms (16 warps) vs old q4 1.1695 and default Q0 ~1.121 ms. Throughput 194.72 / 194.20 tok/s vs default-head+fused-AR 193.66 (trajectory differs: q4 accepted 1157/2488 vs 1143/2506).
- Conclusion: draft head is not ~0.5 ms; changing head kernel does not move total draft_ms. Most D2 draft cost is draft-layer compute/host submission. Experiment reverted to keep tree clean; q4 draft-head mode remains opt-in only and is not recommended.

### E7 — MoE ring copy grid, stats gating, W2 partial zero-fill (Agent E, integrated)

- Changes: `k_tp_spill_ring_copy` launches 32 CTAs (not K*32=256) and loops all K tasks with identical per-task thread mapping/uint4/byte copy; ring stats D2H copy gated by `nc_export_spill_stats_enabled()`; `k_mxfp4_w2_accum_col_t1<SPLITS>` writes `+0.0f` for non-participating tasks so caller memsets removed for w2col splits path; exact deterministic FP32 partial/reduction order preserved.
- Build `a6c66118...` (then policy restriction build `e26b3743...`). Seed42 results vs baseline seed42 / prior:
  - OFF: **154.72 tok/s** (2394 tokens / 15473.4 ms) vs baseline seed42 150.03 (+3.1%).
  - Fixed D2 + `FUSED_AR_VERIFY=1`: **195.61 tok/s** (12238.48 ms), exact 6/6 parity with `ref_d2_rt_s42` accepted 1143/2506; prior fused-AR 193.66, H1 190.01, baseline 189.12.
  - Adaptive auto5 + `FUSED_AR_VERIFY=1`: **194.77 tok/s** after restricting sampled short-context candidates to trusted D2/off (prior 191.18, first policy 182.64); accepted 1135/2484. Fixed D2 on same seed is 195.61.
- Rejected: `NCX_TOPK_WARP=1` OFF seed42 = **149.91 tok/s** vs 154.72 block-router (slower, matches old PRO 6000 warning); keep block router.

### E8 — Agent A clamp-ReLU2 + Q4 W2 prep fusion (rejected, reverted)

- Agent A added template `ClampRelu2` to `k_q4_gemv_256_prep` and fused BF16->clamp/tanh/ReLU2->BF16 round into W2 activation prep; lead integrated dense/shared T=1 call sites, including opt-in producer-AR epilogue. Exact parity matched 6/6 for OFF and fixed D2 (`1143/2506`).
- Performance regressed: OFF seed42 **152.95 tok/s** vs 154.72 before; D2+far seed42 **194.88** vs 195.61 before. Reverted completely (engine call sites, helper, header declaration, template changes); rebuilt binary returns to SHA `e26b3743...` matching the pre-A build.
- Training: no model training/fine-tuning performed.

### E9 — Final integrated build `da55514a` (Agent G guard + comment fixes)

- Agent G static review: no confirmed bug in pinned logits, multi-row FusedAr, ring copy, W2 zero-fill. Added missing eligibility guard `R==3 && H<=6144 && (H&127)==0` to `STRATA_NC_FUSED_AR_VERIFY`; corrected sampled-short policy comments/docs (intentional D2/Off only); no env gate on auto policy because `--mtp-policy auto` is opt-in and Phase 11.8 auto is the experimental baseline. Round summary counts speculative `[mtp-time]` only; throughput accounting uses full rows.
- Final CTest 16/16 PASS (`results-opt/phase11_9/ctest_final.log`).
- Final 3-seed six-write results: OFF **154.73 tok/s** (46415.7 ms, 7182 tokens), fixed D2+far **195.74** (36692.2 ms, 3440/7510), auto5+far **197.21** (36417.3 ms, 3447/7343). Request totals 49.7965 / 40.0885 / 39.8148 s.
- Controlled target-only verify medians baseline -> final+far: T2 7.798->7.591, T3 8.452->8.219, T4 9.546->9.480, T5 10.090->10.071, T6 10.600->10.635 ms. All prescribed prefixes accepted. Targets T3<7.5/T6<9.5 not reached.
- Fixed depths seed42 with far: D1 188.46 (871/1527), D2 195.61 (1143/2506), D3 200.67 (1317/3240), D4 177.82 (1317/4376), D5 162.47 (1311/5445). D3 full 3-seed aggregate **192.98** (3819/10119), below D2 195.74; D2 stays default.
- Baseline Hamburg frozen `683c43f1`: 24,287 tok, prefill 5.081 s = 4780.32 tok/s, strict 34236, stdout SHA `a7aa15e4...`. Final `da55514a`: 5.076 s = 4784.80 tok/s, strict 34236, same stdout SHA.
- Held-out six unfamiliar prompts seed45: OFF 149.61 tok/s, fixed D2+far 204.87, auto5+far 193.63 (auto below D2 on planning/prose; fixed D2 remains recommended for unseen workloads).
- Profile A smoke stdout identical base/final SHA `07f873c0...`, rc0.

### Final state (stop request)

- Final engine binary SHA `da55514ae0b609cdbb14568a5535784f13cf05029fe58cd229d8d2fcd7b22cd3`; server workspace synchronized.
- Commits: `d712be0e`, `f3600c6b`, `18bd601a`, `45898d18`, plus documentation commit; pushed to `fork` (`DecoderCoder/Strata-rdna3`) branch `perf/nemochonk-phase`.
- Remaining goals not met: OFF 165, MTP 210+, adaptive 205+, verify T3<7.5/T6<9.5, prefill 5200+. Auto policy beats fixed D2 on training write set (197.21 vs 195.74) but loses on held-out (193.63 vs 204.87); fixed D2 is recommended.

### Candidate queue

| ID | Hypothesis | Owner | Status | Decision criterion |
|---|---|---|---|---|
| H1 | Pinned/batched speculative logits D2H removes per-row sync and pageable staging | D/lead | proposed | fixed-seed exact parity; round ms down |
| H2 | GPU min-p/top-p candidate reduction transfers only candidates | D | proposed | exact distribution; sampling ms down |
| H3 | Register-blocked multi-row Q4/Q8 draft head reuses activation image; existing Q4 kernel measured slower | C | proposed | draft_ms <0.90; aggregate; target sampling exact |
| H4 | Device-side/fewer-sync draft chaining | C | proposed | draft_ms down; cache/rollback parity |
| H5 | Adaptive controller defaults to D2-like schedule on sampled decode | D | proposed | >= fixed D2 aggregate and held-out |
| H6 | Verify T=2..6 kernel fusion/specialization | A | proposed | T3 <7.5, T6 <9.5 ms; numerical parity |
| H7 | TP2 communication/schedule balance | B | proposed | critical-path round ms down; stress pass |
| H8 | MoE reuse/spill/prefill improvements | E | proposed | prefill >=5200; decode not regressed |
| H9 | Adaptive use of depth 1/2 based on online acceptance | D | proposed | >= fixed D2 and better low-acceptance cases |

## Rejected experiments

(none yet)
