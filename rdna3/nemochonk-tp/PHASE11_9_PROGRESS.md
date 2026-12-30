# Phase 11.9 progress

Status: active. Branch `perf/nemochonk-phase`, start HEAD `aa519360`.

## Frozen baseline

- Release binary: `/home/decode/AI/strata-rdna3/build-nemochonk-phase-compact/strata-nemochonk-pr`
- SHA-256: `683c43f1789ae26a117fa1807c1242f1a10f61f4562516c3baa61f7967de013c`
- Frozen copy: `Z:\AI\strata-rdna3\build-nemochonk-phase-compact\results-opt\phase11_9\baseline\strata-nemochonk-pr-683c43f1`
- Server source mirror is `/home/decode/AI/strata-rdna3/src-nemochonk` (SMB: `Z:\AI\strata-rdna3\src-nemochonk`). Engine files match local repo after LF normalization.
- Local working tree is clean except untracked user file `rdna3/nemochonk-tp/tools/phase11/bench_phase11_final.py`; preserve it untouched.
- GPU benchmarking is serialized by the lead only.

## Baseline measurements (Phase 11.8 release, same SHA)

Configuration: Uncensored GGUF, profile C, BF16 KV, ctx8192, chunk192, spill46/stage16/ring, mixed placement, graphs off, shared stock v9 EAGLE-3, sampled temp 1/top-p .95/min-p .005/top-k 0, reasoning low, six Krater write tasks, seeds 42-44, 400 generated tokens. Environment: `STRATA_NC_DRAFT_TP=3 STRATA_NC_EAGLE3=1 STRATA_NC_VERIFY_DIRECT=1 STRATA_NC_TP_SPILL=46 STRATA_NC_TP_SPILL_STAGE=16 STRATA_NC_SPILL_DECODE_RING=1`.

| Mode | Emitted decode tok/s | Decode ms | Request total ms | Accepted/drafted |
|---|---:|---:|---:|---:|
| OFF | 150.14 | 47836.24 | 51216.17 | - |
| AUTO5 | 179.78 | 39949.33 | 43353.39 | 2783/6065 |
| FIXED D2 | 189.35 | 37930.20 | 41326.35 | 3440/7510 |

Historical controlled diagnostics from Phase 11.7/11.8: verify T2 7.791, T3 8.408, T4 9.521, T5 10.130, T6 10.609 ms; draft D1-D5 0.543/1.094/1.651/2.187/2.732 ms; refresh D2 0.133 ms. Hamburg 24,287-token prefill reference ~4793 tok/s must be remeasured.

## Agent assignments

- Agent F (architecture/Krater): Wave 1 complete. Report: `PHASE11_9_AGENT_F_RESEARCH.md`. Top findings: pinned/GPU-candidate sampling; producer-fused AR only T=1 (potential ~0.8-1.1 ms in T3); draft head cost; T1 launch-chain fusion; verify ring copy serialization before W1; prefill staging/host-driven MoE. Corrected: DRAFT_HEAD=q4 is not a no-op (verified log DraftHead=Q4) but custom kernel is slower than default head, see E1.
- Agent D (sampling/speculative policy): Wave 1 complete. Report: `PHASE11_9_AGENT_D_POLICY.md`; policy + tests implemented; lead added hold-incumbent and no-deep-probe guard for sampled short contexts. GPU seed42 auto5 190.10 tok/s.
- Agent C (MTP/EAGLE-3): Wave 1/2: draft cost breakdown, device-side/batched host round-trip candidates, draft head.
- Agent A (GPU kernels/dense compute): verify T=2..6, dense Q4, small-batch, LM head, fused norm/residual.
- Agent B (multi-GPU communication): TP2 sync, producer-fused AR, rank balance, stream/event scheduling.
- Agent E (MoE/memory): MXFP4 W1/W2, spill ring, expert reuse/placement, prefill.
- Agent G (independent correctness review): final integrated diff, races/lifetimes/deadlocks, sampling distribution, rollback.

Subagent edits are isolated by file/section or read-only; lead owns integration, server sync, builds, GPU runs, commits.

## Candidate backlog (initial)

1. Speculative sampling D2H: replace per-row pageable copy+sync in `tp_read_logit_row` with pinned batch transfer and/or GPU candidate filtering. Target: remove ~0.5-1.0 ms/round.
2. Draft head: measure existing `STRATA_NC_DRAFT_HEAD=q4` and q8; validate acceptance/throughput and exact speculative distribution. Target D2 draft <0.90 ms.
3. Draft host round trips: device-side chained proposal/argmax or fewer syncs; preserve cache/refresh/rollback and embedding lifetime fix.
4. Verify T=2..6 kernels: profile critical path, fused/specialized small-batch dense Q4, MoE scheduling, LM head.
5. Adaptive policy: sampled-decode cost prior / D2 default, immediate fallback, held-out validation. Match or beat fixed D2 and avoid auto5 exploration loss.
6. TP2 balance/communication: diagnose rank wait/idle, producer AR wait, reduce sync boundaries safely.
7. Prefill: profile Hamburg; prefill expert/dense throughput improvements.
8. MoE: spill ring hit rate, expert dedup/reuse T=2..6, placement critical path.

## Integration state

- Local uncommitted H1: pinned batched speculative logits (`nc_engine.cu`, `nc_engine_tp.inc`), exact parity on seed42, +0.9% seed42. Server build hash `fcbeb12f...`; not committed yet.
- Agent D policy + lead hold-incumbent tweak in `nc_mtp_policy.hpp`, test update in `hip/nc_mtp_policy_test.cpp`; CPU test PASS. Latest server build hash `6b98fe71...`.
- Auto5 seed42 now 190.10 tok/s (H1 + policy) vs baseline auto5 181.53 and fixed D2 baseline 189.12.
- New benchmark `tools/phase11/phase11_9_bench.py` (off/d1-d5/auto/adapt, round timing, exact compare) and `tools/phase11/phase11_9_holdout.py` (new unseen sampled prompts, Russian included).
- Baseline frozen binary and artifacts unchanged.
- Agent B (communication): completed static analysis; no edits. Lead implemented its plan: opt-in `STRATA_NC_FUSED_AR_VERIFY=1` fuse producer AR for T=2..6 verify via multi-row Q4 FusedAr kernels; exact parity validated at T=3 (D2, 6/6) and T=6 (D5, 1/1 accepted 83/330). Build includes this.
- Agent C (MTP/draft head): implemented multi-row Q4/Q8 draft head; tested 8/16 warp variants, draft_ms did not improve (1.187 ms vs 1.12 default), reverted. Draft cost is layer/host dominated.
- Agent E (MoE/ring): implemented and synced ring-copy 32-CTA grid loop, stats D2H gating, W2 zero-fill/memset removal. Seed42 OFF 154.72 (+3.1%), D2+far 195.61 exact parity, auto5+far 194.77; NCX_TOPK_WARP rejected slower.
- Agent A (GPU kernels): implemented clamp-ReLU2 + Q4 W2 prep fusion; exact parity but slower (OFF 152.95 vs 154.72; D2+far 194.88 vs 195.61); reverted. Current binary restored to SHA `e26b3743...`.
- Agent G (independent correctness review): running final integrated diff review.
- Next: final 3-seed benchmarks (in progress), fixed depths, controlled verify T=1..6, held-out, Hamburg, full CTest, Profile A smoke, Agent G findings, commits, GitHub push, PHASE11_9.md.

## Next actions

- Collect Agent F audit.
- Launch Agent D analysis; verify baseline timing breakdown with `STRATA_NC_MTP_ROUND_TIMING=1`/microprobes.
- Prepare pinned/batched sampling experiment and DRAFT_HEAD q4 measurement.
