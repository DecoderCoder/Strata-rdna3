# Phase 11 progress — native MTP / EAGLE-3 with BF16 KV

Updated: 2026-12-29 (UTC). Baseline for comparison: frozen Phase 10 build
`5c855a15` (SHA-256 `456c935c…f0cc`) and original NemoChonk checkpoints, never modified.

## Completed

- Checkpoint inventory and SHA-256 verification (`tools/phase11/inventory_checkpoints.py`,
  results outside git under `results-opt/phase11/`): base GGUF ×2, `mtp_fixed.safetensors`,
  `NemoChonk-MTP-EAGLE3-v10.gguf`, rawbf16 v9 GGUF, and the two donor safetensors files.
- Root cause of the Phase 10 profile C + spill failure: `nc_mxfp4_experts_gpu_grouped`
  entered the row-major WMMA/accumulator path for short prefill chunks (T<192) even when the
  weights were stored as Phase 8 column cells. The fix gates the WMMA path on `wmma_mtiles>0 || w2_col`
  and routes the deterministic validation branch through the column-aware kernel.
  Verified: profile C spill40/stage10/ring1 with MTP off now matches the resident C greedy output
  ("Ready to continue…" prompt) instead of the corrupt degenerate text.
- Fixed plain-MTP multi-depth cache maintenance: after a partially or fully accepted verify,
  every accepted MTP cache row is recomputed from the committed target hidden/token before the
  next draft round (EAGLE-3 and plain MTP share the path).
- Phase-resident scratch sizing now reserves `verify_cap = max(1,min(6,min(max_chunk,max_ctx)))`
  rows and accepts verify T=2..6 without forcing a reverse prefill transition; normal non-verify
  forwards still trigger the reverse transition. (Compiled; full long-context phase/MTP hardware
  validation is listed under remaining work.)
- Added `[nc][cache]` format/layout observability, optional `STRATA_NC_MTP_TRACE=1` per-round trace,
  `STRATA_NC_MTP_BF16=1` diagnostic switch (forces MTP dense weights BF16 instead of Q4/S8_K),
  `--mtp-probe-out`, `--ids-out`, `--prompt-file`, `--chat-turns-file`, and CPU regression
  `nc_spec_sampling_test` (filters, greedy/boundaries, exact single-draft and chain speculative
  sampling). Full CTest suite with ROCm `LD_LIBRARY_PATH`: **13/13 pass** (initial run without
  the path failed 4 binaries at library load, `libhipblas.so.3` missing; rerun with path all pass).
- Independent NumPy reference of the complete one-layer MTP block (GGUF dense weights, GGUF
  MXFP4_BLK experts, target hidden/taps dumped from the engine) run on raw64 at prefix position 2:
  - plain MTP: every stage through final hidden matches Strata profile C with BF16 MTP dense:
    final hidden cosine 0.9999866, mean abs 0.0093, max abs 0.25 (normalized hidden norm 164.6);
    independently predicted greedy token 1266 equals Strata's draft token; top-k expert ids match.
  - EAGLE-3 3-tap: fuse cosine 0.999995/0.999999, draft final hidden cosine 0.9999766,
    mean abs 0.0104, max abs 0.5; top-k expert ids/weights match.
  - Conclusion: conversion, tap selection, fuse, concat/norm, DSA, router, MXFP4 experts,
    residual and final norm implement the checkpoint. Low acceptance is a checkpoint/target
    mismatch (v10_crown / v9 stock dense head against the Uncensored fine-tune), not a math bug.
- Teacher-forced probe on raw64 target trajectory (262k vocab, greedy): draft top-1 agreement
  with the Uncensored target is **13/63 = 20.6%** at depth 1, **3/62 = 4.8%** at depth 2,
  **1/61 = 1.6%** at depth 3, 0/60 and 0/59 at depths 4 and 5 (EAGLE-3 v10, profile C, BF16 KV,
  Q4/S8_K draft dense). Plain MTP v10: 10/63 = 15.9% at depth 1, 0/62 at depth 2. Mean
  target-to-draft KL ≈ 4.70 nats at depth 1 and logit MAE ≈ 2.10; most draft top-5 sets do not
  contain the target top-1.
- MTP greedy acceptance on raw64 (`[nc] MTP:` stats):
  - profile C spill40/stage10/ring1, EAGLE-3 v10 depth 1: 11/52 = 21.2%, 1.21 tok/step;
  - same config depth 3: 11/156 = 7.1%, 1.21 tok/step (all accepting rounds are depth-1);
  - profile A depth 1: 11/52 = 21.2%, 1.21 tok/step;
  - plain MTP v10 depth 1, profile C: 10/53 = 18.9%, 1.19 tok/step;
  - BF16 MTP dense EAGLE-3 depth 1: 9/54 = 16.7%, 1.17 tok/step (no recovery from dequantization).
- Natural-workload teacher-forced probes (profile C spill40/stage10/ring1, BF16 KV,
  EAGLE-3 v10 depth up to 3, shared target-forced prefix; `target_eq_actual` is the
  fraction where the T=1 probe target top-1 equals the target-generated continuation token):
  | Workload (prompt + 48 target tokens) | tokens | T=1 target=actual | draft=target d1 | d2 | d3 |
  |---|---|---|---|---|---|
  | raw64 degenerate prompt | 66 | 98.4% | 20.6% | 4.8% | 1.6% |
  | English chat | 79 | 73.7% | 55.3% | 21.3% | 6.8% |
  | Russian chat | 99 | 71.9% | 34.4% | 16.8% | 6.4% |
  | JSON-only structured | 84 | 74.1% | 69.1% | 40.0% | 26.6% |
  | 2-turn chat | 84 | 65.4% | 64.2% | 32.5% | 19.0% |
  Plain-MTP raw64 probe: d1 15.9%, d2 0%, d3 0%. Full CSVs are in
  `results-opt/phase11/diagnostic/*_eagle_probe.csv`; summary script `tools/phase11/summarize_probes.py`.
- **Greedy parity blocker found:** MTP greedy output differs from MTP-off greedy output under the
  same profile/config on raw64: profile C first divergence at byte 204 (159 for A), so the T>1
  verify rows do not reproduce the profile's T=1 target arithmetic. Also the T=1 probe target
  matches the profile-C prefill-generated continuation only 65–74% of the time on natural prompts
  (profile C is approximate and not batch-shape invariant). Therefore native greedy MTP cannot be
  presented as an exact-performance preservation mode, independent of its speed.
- Timing on raw64, profile C spill40/stage10/ring1, BF16 KV, 2×RX 7900 XTX, one process at a time:
  - MTP off: 159.65 tok/s CLI decode (64 tok in 0.395 s);
  - EAGLE-3 v10 depth 1: 83.50 tok/s (64 tok in 0.754 s), net ≈ 0.52× baseline;
  - EAGLE-3 v10 depth 3 fixed: 66.77 tok/s (64 tok in 0.943 s), net ≈ 0.42× baseline;
  - profile A EAGLE-3 depth 1: 97.14 tok/s (net ≈ 0.61× baseline A resident).
  Native MTP is a clear loss on this Uncensored target; recommend MTP off.
- Natural end-to-end English chat (`--chat english.txt --gen 128`, profile C spill, BF16 KV):
  MTP off 149.89 tok/s (0.847 s); EAGLE-3 d1 94.01 (1.351 s, 49/78=62.8%, 1.63 tok/round);
  d2 98.35 (1.291 s, 61/132=46.2%, 1.92); d3 97.30 (1.305 s, 66/183=36.1%, 2.08);
  adaptive(max3) 97.69 (1.300 s, 59/125=47.2%, 1.87).
- Structured JSON (`--chat json.txt --gen 128`): MTP off 149.44 tok/s (0.850 s);
  d1 104.19 (1.219 s, 54/73=74.0%, 1.74); d2 128.81 (0.986 s, 75/104=72.1%, 2.44);
  d3 133.31 (0.953 s, 81/138=58.7%, 2.76); adaptive(max3) 135.58 (0.937 s, 80/122=65.6%, 2.70).
  Best case still ~9% slower and greedy parity fails.
- Phase-resident 32K + MTP smoke (`ctx32768/chunk8192/bf16`, spill46/stage16, krater/fast-reload/
  GPU-plan, EAGLE-3 d1): **failed on hardware**. `hipMemCreate(base) failed: out of memory` for
  the phase expert pool at layer 27 rank 0; loader fell back to chunk128 (not 8192), then MTP
  decode failed `CUDA error ... nc_engine_tp.inc:4420: invalid argument`. MTP off remains the
  supported phase-resident long-context setting; log `diagnostic/phase32k_mtp.err`.

## Remaining before final report

- Finish natural English/Russian/JSON/multi-turn teacher-forced probes.
- Run remaining CTest binaries that are CPU-safe and leave services stopped.
- Try phase-resident load/decode with MTP to record actual memory/fit (or report measured failure).
- Write `PHASE11.md` with exact launch commands, fallback notes and Russian summary; commit and push.
