# Phase 11.8 — TP2 draft, synchronization and sampled decode

## Workload

Baseline `66893e6c`, native HIP, 2 × RX 7900 XTX, TP2/EP2. NemoChonk Uncensored MXFP4_MOE, profile C, BF16 KV, ctx8192, chunk192, spill46/stage16/ring, mixed expert placement, graphs off. Both MTP configurations use the shared stock EAGLE-3 v9 overlay with its sibling Basalt pack, direct verify, auto depth cap 5, no suffix. Unloaded off uses the same placement.

The persistent runner renders the six original Krater write prompts with low reasoning and supplies the token IDs to the native serve loop. Each GEN request overrides the process defaults with temperature 1, top-p 0.95, min-p 0.005, top-k 0 and seed 42, 43 or 44. One excluded 64-token warmup, RESET and fresh=1 before each request, one load per condition. The runner checks actual sampling counters, token counts, completion reason and prefix isolation.

Each measured response produced 400 tokens. Decode throughput = sum of (emitted count − 1) / sum of engine decode seconds. The first token comes from prefill. Rejected proposals, prefill and weight loading do not count toward throughput. Each cell covers 1197 timed tokens and each total covers 7182. Totals are time-weighted. These are sequential runs and timing-dependent auto decisions can change trajectories even with identical seeds.

## Measured sampled decode

Implementation `2a7b1b7b` with staging fix `c1d914f3`. All rates in emitted tokens/s.

| Task | 11.7 off | 11.7 auto5 | 11.8 off | 11.8 auto5 | 11.8 fixed d2 | d2 vs off |
|---|---:|---:|---:|---:|---:|---:|
| Reasoning 1 | 145.81 | 152.80 | 151.06 | 163.98 | 186.31 | +23.3% |
| Reasoning 2 | 144.86 | 162.28 | 150.35 | 171.81 | 185.83 | +23.6% |
| New code | 145.14 | 162.10 | 150.79 | 175.02 | 180.65 | +19.8% |
| Edit a file | 144.24 | 202.25 | 149.67 | 218.62 | 204.54 | +36.7% |
| JSON | 144.11 | 186.60 | 149.05 | 188.65 | 207.66 | +39.3% |
| Prose | 144.54 | 151.38 | 149.92 | 170.43 | 175.48 | +17.0% |
| **Aggregate** | 144.78 | 167.67 | 150.14 | 179.78 | 189.35 | +26.1% |

Without MTP, throughput rose 3.7% from 11.7. Auto5 improved 7.2% over 11.7 auto5 and 19.7% over 11.8 off. Fixed d2 checks up to three target rows per step including the anchor. It was 5.3% faster than auto5 in aggregate. The edit task favored auto5. These comparisons use the same release binary for all three 11.8 modes. The older intermediate draft-only build measured 171.90 tok/s with auto5. The pre-fix sampler build measured 177.63 with auto5. Both are development measurements only.

| Release mode | Seed 42 | Seed 43 | Seed 44 | GEN to DONE total incl. prefill | Accepted / drafted |
|---|---:|---:|---:|---:|---:|
| Off | 150.03 | 150.04 | 150.34 | 51.216 s | — |
| Auto5 | 181.53 | 181.45 | 176.45 | 43.353 s | 2783 / 6065 |
| Fixed d2 | 189.12 | 190.57 | 188.37 | 41.326 s | 3440 / 7510 |

D2 reduced total request time by 19.3% against unloaded off. The proposal count includes untested tails. Off and speculative decoding consume random numbers differently. Auto5 schedules also depend on timings. 9/18 auto5 responses were identical to the earlier auto5 build. The fixed-depth validation below holds proposal depth constant.

For this workload, use the profile C setup with the shared v9 sidecar. Omit the auto policy flag for fixed d2. Use `--mtp-depth 5 --mtp-policy auto` in place of `--mtp-depth 2` for the auto comparison.


```bash
export STRATA_NC_DRAFT_TP=3 STRATA_NC_EAGLE3=1 STRATA_NC_VERIFY_DIRECT=1
export STRATA_NC_TP_SPILL=46 STRATA_NC_TP_SPILL_STAGE=16 STRATA_NC_SPILL_DECODE_RING=1
# --gpus 2 --tp 2 --profile C --kv bf16 --ctx 8192 --chunk 192 --cuda-graph 0
# --mtp 1 --mtp-gguf "$STOCK_MTP" --mtp-depth 2 --mtp-adaptive 0 --mtp-sample 1
# --reasoning low --temp 1 --top-p 0.95 --min-p 0.005 --top-k 0
```

## Validation

- Release build and CTest 16/16 passed, including 11 GPU tests. The CPU speculative sampling test checks the optimized scan against the scalar maximum and ordered candidate list on unaligned data, vector boundaries, ties, negative infinity and a full 262144-entry vocabulary. The existing suite exercises sampling distributions and rejection correction.
- Fixed-seed unloaded off replay matched 18/18 outputs and counters across builds.

## Implementation

- `STRATA_NC_DRAFT_TP=1` limits non-predicting catch-up to the input projections and the attention KV and index key writes of the one-layer draft model. This eliminates the unused attention output, router, shared and routed experts and both all-reduces in this pass. Position, prefix tracking and rollback remain active. Skipped experts do not increment the expert counters.
- Bit 2 runs one-token draft submissions on the existing per-rank workers. Each queues attention, expert and head work in order on its own stream. Both ranks reach their collectives without serial host submission. The host waits for both local argmax results before choosing the proposal. The device all-reduce protocol and its fences are unchanged.
- `STRATA_NC_DRAFT_TP=3` combines these changes. The default 0 keeps the previous draft schedule. Eligibility requires TP2, graphs off, no host-paged drafter KV. This experiment used BF16 KV.
- Both sampled modes now reuse the host logit buffer and fetch the two vocabulary shards concurrently into disjoint slices. Speculative verification only requests rows through the first rejection or bonus. The SSE2 host path scans logits for the maximum and skips four-wide groups below the min-p threshold while preserving candidate order. Scalar tails and non-SSE2 fallback are retained. Distribution construction after filtering, RNG order, acceptance and residual correction are unchanged.

## Controlled draft timing

Phase 11.7 full oracle, identical continuation and d1–d5 cycle, real draft and state refresh, forced correct proposals. After warmup, 40 rounds per T per binary. Median milliseconds measured by the existing host timers. Refresh includes rollback bookkeeping and submission, so some asynchronous device work can appear in the next round. These runs isolate the draft changes before adding the shared sampling optimizations. A build overlapped part of the diagnostic runs. Use the independent sampled measurements for actual throughput.

| T | Draft before | Draft after | Refresh before | Refresh after | Full round before | Full round after |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 0.586 | 0.543 | 0.352 | 0.133 | 8.749 | 8.522 |
| 3 | 1.179 | 1.094 | 0.427 | 0.164 | 10.127 | 9.779 |
| 4 | 1.793 | 1.651 | 0.466 | 0.169 | 11.935 | 11.502 |
| 5 | 2.374 | 2.187 | 0.506 | 0.172 | 13.114 | 12.613 |
| 6 | 2.976 | 2.732 | 0.548 | 0.183 | 14.396 | 13.759 |

All 400 measured windows accepted their full prescribed prefixes. The diagnostic runner also checked every emitted token against the continuation.

## Fixed-depth regression and correction

A replay at fixed depth 2 with seed 42 exposed a timing-dependent problem that auto mode masks by waiting for the end of each round. The intermediate `sample1` build with both draft optimizations diverged from the untimed 11.7 replay on all six tasks. Those fixed-depth speed numbers were discarded. Turning off the cache shortcut reproduced identical proposal/acceptance traces for the serial and parallel paths (`d2_m0`, `d2_m2`). Even the frozen 11.7 executable had two output mismatches between untimed and fully synchronized runs.

The eager catch-up code submitted asynchronous embedding uploads from the shared host slot without advancing the slot or waiting for the reads. The next call could overwrite that slot. Faster submission shortened the time available for the uploads. The fix records a per-rank event immediately after each non-predicting upload and waits for both reads before returning the host buffer. The attention and expert kernels may still be in flight. Predicting steps already wait for argmax. This is separate from changing the device all-reduce algorithm.

For a reproducible control, `d2_sync` uses the 11.7 reference with `STRATA_NC_MTP_ROUND_TIMING=1` (which explicitly synchronizes both streams at round end) and trace enabled. Reference timing with these diagnostics is excluded from headline speed comparisons. The candidate runs with diagnostics off. Both use 3 seeds × 6 tasks × 400 tokens.

With the upload fence, 17/18 token sequences matched that old synchronized run. The two discrepancies counting acceptance counters were both on the only multi-chunk prompt (edit, 1273 tokens). Round timing does not synchronize the old prefill catch-ups at chunk boundaries. For seed 42 the output first differed at token index 20. For seed 43 only proposal and acceptance counts differed. This evidence does not establish exact parity to the earlier binary on multi-chunk input.

For the decisive mode comparison, we replayed the same prompts on the corrected executable with full catch-up, serial draft submission, explicit end-of-round synchronization and tracing (`d2_safe`). The optimized path (`d2_fixed`, mode 3, tracing and round timing off) matched this control on **18/18** complete token sequences, finish reasons and accepted/drafted counters. Both accepted 3440/7510 proposals. The control checks the output of the full draft path while retaining the fix for the shared host slot. We do not use the broken intermediate fixed-depth runs for speed claims.

## Reproduction

The same model paths, renderer, mixed expert profile and fixtures used by Phase 11.6 are required. Run in the native build directory. Use a fresh output directory for each variant. Keep the frozen Phase 11.7 executable separate.

```bash
export LD_LIBRARY_PATH=/opt/rocm/core-10.2/lib:/opt/rocm/lib
r=../src-nemochonk/rdna3/nemochonk-tp/tools/phase11
o=results-opt/phase11_8
ref=$o/ref-66893e6c
bench=$r/phase11_8_sample.py
draft=STRATA_NC_DRAFT_TP=3
python3 "$bench" "$o/replay_ref" --binary "$ref"
python3 "$bench" "$o/replay_off" --binary "$ref" --variant off
python3 "$bench" "$o/replay_final_on" --env "$draft"
python3 "$bench" "$o/replay_final_off" --variant off --compare "$o/replay_off"
python3 "$bench" "$o/replay_d2_ref" --variant d2 --env STRATA_NC_DRAFT_TP=0 --env STRATA_NC_MTP_ROUND_TIMING=1 --env STRATA_NC_MTP_TRACE=1
python3 "$bench" "$o/replay_d2_final" --variant d2 --env "$draft" --compare "$o/replay_d2_ref"
python3 "$r/phase11_7_verify.py" "$o/replay_ref_o2" --binary "$ref" --mode full
python3 "$r/phase11_7_verify.py" "$o/replay_draft_o2" --binary "$o/draft1" --mode full --env "$draft"
```

Measured binaries and result directories under `Z:\AI\strata-rdna3\build-nemochonk-phase-compact\results-opt\phase11_8`:

| Binary | SHA-256 | Directories |
|---|---|---|
| ref-66893e6c | `0db7083adc1356b3be28b4d8fa0312e95919e4d11c00d6a056566a78091b336a` | ref, off, ref_o2, d2_ref, d2_sync |
| draft1 (intermediate) | `6c6a541c04cbe6123baf32dd07227a88a1f8e62d70421c697fe08fb088019eed` | draft_only, draft_o2a |
| sample1 (pre-fix diagnostic) | `0794f156a4e6d42d878050ef6298ff343e9aa8748efe17f09976940797cc7897` | final_on, final_off, d2_final, d2_m0, d2_m2 |
| sample2 (release) | `683c43f1789ae26a117fa1807c1242f1a10f61f4562516c3baa61f7967de013c` | d2_safe, d2_fixed, release_on, release_off |

The last binary is also the native `strata-nemochonk-pr` build. The MTP default stays off. No service changes, model conversion, training or system tuning were needed. Scope is short single-stream writes on the Uncensored target. Long prompts, the stock target, HTTP latency, sampled text quality and sustained multi-user performance were outside this test.
