# Phase 11 readiness: MTP and EAGLE-3 speculative decoding

Status: Phase 10 ends base-engine optimization. Phase 11 is the next
development phase and is reserved for native MTP/EAGLE-3. Speculative
decoding stayed disabled (`--mtp 0`) in every Phase 10 benchmark and profile.

## 1. Existing native implementation (preserved, disabled)

- CLI: `--mtp 0|1`, `--mtp-dir PATH`, `--mtp-gguf PATH`, `--mtp-depth 1..5`,
  `--mtp-adaptive 0|1`, `--mtp-sample 0|1`. External head only; base GGUF has
  `mtp: none`.
- Structures/paths: `MtpWeights`, `DsaCache cache`, `tp_run_mtp_batch`,
  `NcEngine::step_mtp_greedy`, `step_mtp_sample`, `tp_step_mtp_impl`
  (`nc_engine_tp.inc:5190`). TP verification builds
  `[last_token, draft_0..k-1]`, calls the target trunk with `lm_mode=2/3`
  hiding the MTP layer (`impl_->mtp.loaded=false`), compares target argmax or
  runs exact speculative sampling, appends target/catch-up tokens, and rolls
  back.
- Sampling verification: `nc_spec_verify_drafts` in `nc_sampling.hpp`; greedy
  path compares TP2 vocab-sharded argmax IDs, sampled path uses exact
  speculative accept/reject against target distribution.
- GDP rollback: `record_gdp_hist` + on-device history descriptors and
  `nc_rollback_copy` (one launch per GPU; `nc_kernels.cu:11281`). MTP cache
  catch-up and `cur_pos_`/prefix tracker updates follow accepted count.
  KV rollback correctness for arbitrary partial acceptance still needs an
  explicit test matrix in Phase11; do not assume it from one draft depth.
- EAGLE-3 three-tap mode: `STRATA_NC_EAGLE3=1` + `--mtp-gguf` loads
  `fuse.weight`; target copies hidden states from blocks 3 and 21 and
  final/RMS-normalized hidden, then fuses `h + fuse_weight*[tap0|tap1|rms(h)]`
  (`k_tap_store_bf16`, `tp_run_mtp_batch`, `nc_engine_tp.inc:840-875,3275+`).
  Draft MoE experts currently have **no staging/host-cache path** and must
  remain resident.
- Phase residency and MTP are currently mutually exclusive: load rejects
  `--mtp 1` with `STRATA_NC_TP_PHASE_RESIDENT=1` because scratch is resized to
  one row while verification needs T=2..6 plus draft buffers. Phase11 must
  make scratch capacity = max(Vlen, required draft T) and adjust phase
  entry/exit for verify batches, or explicitly retain the spill40 non-phase
  configuration for MTP experiments.

## 2. Available draft model artifacts on server

`/home/decode/AI/models/` contains:

- `NemoChonk-MTP-EAGLE3-v10.gguf`
- `NemoChonk-MTP-EAGLE3-rawbf16.gguf`
- `NemoChonk-MTP-sf/`
- `Mistral-5-Nano-EAGLE3-3Tap/`
- `nc_mtp_sf_tmp/`

Original GGUF base files remain untouched. No training or conversion was
performed in Phase10; these are candidate heads only.

## 3. Previous acceptance and baseline numbers

From Phase3/Phase9 records (2x RX 7900 XTX, spill40/stage20 non-phase):

| Mode | Raw64 tok/s | Acceptance | tok/step |
|---|---:|---:|---:|
| MTP off, same spill40 recipe | 159.74 | — | 1.0 |
| MTP off, resident reference | 170.9 (Phase3) / 180.38 (Phase9 final C raw256) | — | 1.0 |
| EAGLE-3 depth 1, fixed (`--mtp-adaptive 0`) | 99.33 | 11/52 = **21.2%** | 1.21 |
| EAGLE-3 depth 3 adaptive | 96.59 | 11/61 = **18.0%** | 1.21 |

Resident MTP load failed `cudaMalloc(816 MiB)` on GPU0; only spill40/stage10
loaded (dense accounted +~140 MiB/GPU, extra expert slab). Even with draft
enabled, throughput was ~38-40% below same-recipe MTP-off baseline.

## 4. Likely causes to test (hypotheses, not proven root causes)

1. **Draft target mismatch / checkpoint alignment**: head may not match this
   Uncensored checkpoint's hidden distribution, or EAGLE3-v10 was trained
   for a different chat/pretraining target. Measure draft top-1 vs target on
   identical prompts/tokens and compare logit KL for v10 vs rawbf16 vs sf.
2. **Tap/fusion semantics**: verify which trunk layers Krater's EAGLE3 uses,
   normalization epsilon/order, fusion weight broadcasting (per-dim vs
   scalar), concat order `[tap0|tap1|rms(h)]`, and whether final hidden is
   pre- or post-final-norm. Current taps are blocks 3 and 21; confirm against
   the donor `session_mtp.cpp` / `mistral_drafter.py`. A subtle layout/RMS
   mismatch would cap acceptance near 20%.
3. **Draft recursion/state update**: depth1 already only 21%, so baseline
   draft step itself is weak or mis-fed. Check token embedding + previous
   hidden state mode (`prev_h_mode` 0/1/2/3), MTP internal KV/position update,
   router/slot updates, and whether the draft target token is shifted exactly
   by one position.
4. **Precision/format**: rawbf16 vs v10 quantization, linear/head BF16 vs
   Q8/Q4 draft, and whether draft experts use MXFP4 correctly. Compare same
   head loaded through a trusted reference (llama.cpp/Krater oracle) on
   teacher-forced tokens.
5. **Cost model/overlap**: even at 21% acceptance, 1.21 tok/step cannot beat
   base if draft + verify adds >~35% latency. Measure per-step draft time,
   verification time, rollback time, and phase-residency reload cost for each
   depth. Adaptive depth starting at 1 and cooling after mispredicts may be
   ignoring the only prompt segments where draft helps; tune after fixing
   acceptance, not instead of it.
6. **Memory-forced spill baseline**: MTP load raises dense +140 MiB and needs
   an extra expert slab; forcing spill40 reduces base decode from ~180 to
   ~160 before drafting. Phase10 recovered 62.5 MiB prefill scratch per GPU
   and Q8 KV frees ~120 MiB at32K, plus decode VMM extension headroom; these
   may allow a smaller spill or draft-expert staging. Do not judge MTP speed
   against resident base without reporting the different spill config.

## 5. Phase 11 implementation plan (concrete)

1. **Isolated draft correctness harness**: load each available draft head
   with `--mtp 1 --mtp-adaptive 0 --mtp-depth 1` on short raw prompts; capture
   per-step draft token, target token, accepted flag, hidden taps if possible.
   Compare against `Mistral-5-Nano-EAGLE3-3Tap` / original Krater donor
   reference for identical token IDs. Acceptance >50% on natural prompts is
   the gate before performance work. Add a small unit test for tap fusion
   (`k_tap_store_bf16`/fusion) and token-shift semantics.
2. **Fix the highest-signal mismatch first** (tap layer indices/order, final
   norm, fusion weight shape, draft state update, or head precision). Repeat
   acceptance measurement on fixed fixtures at depths1..5, multiple prompts
   (raw, chat low/high, long context). Record acceptance per depth and
   position; stop tuning depth before acceptance is healthy.
3. **Verification/rollback correctness**: add mixed accept/reject tests for
   T=2..6 across greedy and sampled (`nc_spec_verify_drafts`), validating
   KV/prefix tracker, GDP state, saved last hidden, `cur_pos_`, and phase
   residency. Stress repeated transitions and long contexts.
4. **Memory enablement**: size phase scratch for verify Vlen; either allow
   per-layer MTP resident hot pool with base spill, or implement staging for
   draft MoE experts using the existing pinned-host spill path. Keep the
   256 MiB VMM headroom; target fitting MTP without lowering base residency
   below validated policy. Measure max context with MTP enabled.
5. **Performance engineering after acceptance gate**: overlap draft forwards
   with target-independent work where safe, reduce verify launch overhead,
   tune per-depth cost on native gfx1100, and add dynamic depth policy driven
   by measured acceptance by context/token regime. Keep speculative decoding
   opt-in until it beats matched MTP-off baseline by a repeatable margin on
   real prompts (not only raw64), with no quality regression.
6. **Deliverables**: Phase11 benchmark matrix MTP off vs EAGLE3/MTP depth1..5,
   acceptance/latency breakdown, quality checks (greedy + seeded sampling),
   memory table, and production decision. Phase10 leaves native base engine,
   profiles A/C, instrumentation and validation as the stable baseline for
   this work; no additional base-engine prerequisite phase is planned.
