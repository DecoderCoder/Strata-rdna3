# Phase 10 long-context decode investigation and instrumentation

Hardware: 2x RX 7900 XTX gfx1100, ROCm 10.2 / HIP 7.17, TP2/EP2, BF16 KV
unless stated, MTP off. Hamburg prompt 24,287 tokens, chunk8192, spill46,
stage16, phase residency + Krater policy + fast reload + spill decode ring.

## 1. Instrumentation (reliable per-step, no added GPU sync)

`nc_main.cpp` now emits an always-on `[nc][timing]` summary for normal CLI
requests. Host `steady_clock` timestamps surround existing token-producing
calls; no new GPU synchronization is introduced.

Fields:
- `internal_prefill_s` — `forward_tokens` prefill interval (also `[nc] pp`).
- `first_token_ready_ms` / `first_token_delivery_ms` — measured from prefill
  start to first token availability (after sampling) and after write/flush.
- `phase_in_decode_ms` — transition executed inside the first decode call,
  obtained from new `NcStats.tp_phase_transitions/tp_phase_transition_ms`.
- `first_step_ms`, `first_step_excl_phase_ms` — first actual decode step and
  the same step with transition span subtracted.
- `steady_steps`, `steady_s`, `steady_tps` — all decode steps **excluding any
  step that executed a phase transition** (so the phase transition is never
  counted as steady decode; the first token produced during prefill is not
  counted as a decode step).
- `itl_p50_ms/p95_ms/p99_ms/min/max` — steady inter-token latencies
  (linear-interpolated percentiles).
- `request_ms` from prefill start, `load_observed_ms`,
  `tokenizer_load_ms`, `tokenization_ms`, `process_wall_ms`.
- `STRATA_NC_TIMING_STEPS=1` emits `[nc][step] idx=... ms=... phase=...`.

HTTP client-observed TTFT is measured separately by
`tools/phase10/bench_client_ttft.py` (see client results in
`PHASE10_BENCHMARKS.md`): HTTP headers, role chunk, first real token event,
inter-token intervals. The server sends the SSE role chunk after prefill and
the first token event immediately after prefill's first token; the first
actual *decode* call includes the phase transition, so client TTFT to first
token and first-decode-step latency are reported separately.

## 2. Resolution of the apparent ~4.5% Phase 9 long-context regression

Controlled equal workload: Hamburg 24,287, reasoning low, gen limit96, greedy
temp0, chunk8192/spill46/stage16, profile C (`ATTN_WMMA=1 W2_COL=1` BF16).
All three binaries produced 58 tokens, strict final `34236`, identical
output SHA-256, full 38/46 resident cold/mapped fallback8.

| Binary | Prefill s | Phase transition ms | CLI `tg` span ms | Decode span excluding transition ms | Effective steady-ish tok/s |
|---|---:|---:|---:|---:|---:|
| Frozen Phase8 `ref-phase8-38515dc2` | 5.548 | 259.474 | 656 (57/86.88) | 396.5 | ~143.8 |
| Frozen Phase9 `ref-phase9-aab05988` | 5.063 | 213.242 | 611 (57/93.26) | 397.8 | ~143.3 |
| Phase10 C new (`trans_c_new2`) | 5.078 | 111.647 | 501 (57/113.77) | **398.6** (steady0.39149 + first step excl phase0.00707) | **143.04** measured steady |

Phase 8 vs Phase 9 real decode difference is ~+1.3 ms over 57 steps (~0.3%),
inside single-run variation, **not** a 4.5% regression. The earlier aggregate
CLI-derived ~142.12 vs ~135.78 estimate mixed timer spans/token counts and
phase transition subtraction; it is not reproduced with identical prompt,
reasoning, gen limit and per-step timing. Phase10 also removes ~101 ms of
transition latency, raising CLI-reported `tg` to ~113.8 tok/s on this sample,
while true steady decode remains ~143 tok/s at 24K vs ~180 raw resident.

Per-step Phase10 C distribution (56 steady steps after transition step):
ITL p50 **6.938 ms**, p95 **7.384 ms**, p99 **7.496 ms**, min6.696 ms,
max7.567 ms, steady **143.04 tok/s**; first step excluding transition
7.070 ms; phase 111.647 ms. KPG32 control on same binary: p50 6.967 ms,
p95 7.362 ms, p99 7.571 ms, steady142.26 tok/s.

## 3. Indexer dispatch hypothesis: isolated confirmed, end-to-end small

At 24K/T=1 the old H4 scorer uses 512 keys/CTA -> ~48 CTAs; each GPU has 96
CUs. Phase10 templates the exact H4 scorer on `KPG` keys per 16-lane group
(32/64/128/256/512 keys/CTA), preserving per-key dot/shfl/fmaf order.

Isolated `nc_sparse_attention_test` T=1 N=9001 exact scores vs original
reference scorer (bit mismatches) and latency:

| Keys/CTA | KPG | grid keys | bit mismatches | latency us/call |
|---:|---:|---:|---:|---:|
| 32 | 2 | 32 | 0 | 9.69 |
| **64** | **4** | **64** | **0** | **9.68** |
| 128 | 8 | 128 | 0 | 11.93 |
| 256 | 16 | 256 | 0 | 16.46 |
| 512 | 32 | 512 | 0 | 26.10 |

64 keys/CTA is **2.69x** faster than 512 in the isolated score kernel. The
full-model steady gain in one alternating control pair was +0.78 tok/s
(+0.55%, 143.04 vs142.26). Other decode work (dense GEMV/norm/attention,
etc.) hides most of the indexer saving, so the hypothesis explains an isolated
indexer inefficiency but not a multi-percent end-to-end regression. Phase10
uses KPG=4 (64 keys/CTA) for every T=1 sparse decode, KPG=8 for T<=4 long
prefill/verify, KPG=32 (512) for batched prefill; `STRATA_NC_IDX_KPG` forces
any shape for A/B. Q2 env toggle was also fixed to be re-read (unit test now
really exercises Q2; bit mismatches0).

Other regression candidates checked: scratch allocation changes
(`IDX_TILE384` score scratch 48 MiB at32K; decode phase resizes to 1 row),
expert placement (same 38/46 resident, 8 fallback in controlled runs),
cache replacement (policy unchanged), mapped-host access (full reload bytes
same 4,512,153,600 in Phase9/10), top-k small-batch dispatch (unchanged
multi-block at >8192), synchronization/phase policy (only polling change).
No other multi-percent regression found in the equal-workload comparison.

## 4. Residual long-context gap and future work

At24K steady decode ~143 tok/s vs ~180 raw resident (~20% gap) and target
160–175 not reached. Contributors include sparse indexer/top-k+attention at
long context and phase-resident spawn/profile; attention/indexer profile
breakdown at T=1 long context remains a next-step measurement (Phase9 raw
profile covers short resident context). Any Phase11/base maintenance work
should profile the steady decode kernels at 24K with per-phase markers before
changing fusion or communication; do not assume indexer is the whole gap.

## 5. Numerical long-context checkpoints

Teacher-forced 8K/16K/24K/32K captures (chunk4096, phase-resident spill40/
stage12, ctx32768, 89 positions total) compared:
- Phase10 A vs frozen Phase9 A: **top1/5/10=100%, all KL/abs/CE/perplexity
  deltas 0.0** (bitwise identical).
- Phase10 C vs frozen Phase9 C: **100%, all deltas 0.0** (bitwise identical).
- Phase10 A vs C: top1 100%, top5 overlap0.8809; KL A->B mean0.002468,
  p95 0.004691, p99 0.050656, max0.084435; B->A mean0.002530, max0.093449;
  symmetric mean0.004998, max0.177884; mean abs0.2817, max9.221;
  CE delta -0.008594, perplexity 2.23597 ->2.21684 (-0.01913).
- Phase10 C BF16 vs C Q8_0: top1 100%, top5 overlap0.8989; KL BF16->Q8
  mean0.002842, p95 0.005910, p99 0.072455, max0.130713; Q8->BF16 mean
  0.002548, max0.089550; symmetric mean0.005390, max0.220264; mean abs
  0.3047, max7.745; CE delta +0.001604; perplexity 2.21684 ->2.22039
  (+0.00356).

Artifacts: `results-opt/phase10/longctx_num2/` (captures and compare JSON);
exact same token IDs verified for all four prompt lengths. Existing 890
position Phase9 suite still 12/12 CTest and exact A path preserved.
