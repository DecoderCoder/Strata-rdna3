# Phase 7 progress checkpoint

Updated: 2026-12-28 (initial correctness milestone)

## Hardware / safety

- Both RX 7900 XTX gfx1100 present, ROCm 10.2 / HIP 7.17, kernel `7.0.0-48-generic`,
  amdgpu `7.2.3.31700000`; no VRAM compute processes at checks; no GPUVM/PCIe/ring
  errors in the current boot journal during the runs below.
- Root filesystem ~4.6 GiB free; all diagnostic logs placed under server `/tmp/phase7`.
- Production services remained stopped; GGUF files untouched.

## Git / builds

- Branch `perf/nemochonk-phase`, base `9c403cb3`; Phase 7 correctness commit pending
  documentation commit (see next checkpoint for hash).
- Server binary built from local/synced source with:
  `cd /home/decode/AI/strata-rdna3/build-nemochonk-phase-compact && ninja strata-nemochonk-pr`
  (Release, ROCm 10.2).
- No new dependency, no change to model loader weights or model layout.

## Confirmed root cause: resident/spill W2 token-map overwrite

- Failure reproduced on the frozen Phase 5 binary and on the Phase 6 candidate:
  Hamburg 24,287-token retrieval failed independent of sparse vs dense attention
  (`STRATA_NC_DSA_DENSE=1` also failed before the fix). An independent llama.cpp
  oracle (NemoChonk architecture, same 24,287-token chat prompt, `reasoning=high`,
  greedy, seed 42) returned `34236`.
- Minimal synthetic 3,326-token retrieval test with `chunk512/spill16/stage10`
  (CPU-plan path) and `chunk1024/spill16/stage10` (GPU-plan path):
  - with `--expert-profile nemochonk.eprof.mixed`: failed, output unrelated prose;
  - with `--expert-profile auto` (model-dir default profile): answered `48371`;
  - with `STRATA_NC_PREFILL_W2_PARTIALS=0`: answered `48371`;
  - with `STRATA_NC_DETERMINISTIC_VALIDATE=1` (no partials, synchronous staged
    experts): answered `48371`;
  - with adaptive dispatch/stage cache disabled: still failed, narrowing fault to
    private W2 partial path.
- Root cause: `d_token_task_ids[0]`/`h_token_task_ids[0]` was used for the resident
  batch and again for spill batch 0. GPU-plan: spill plan stream rewrote device
  slot 0 while the resident W2 partial reduction on the main stream still read it.
  CPU-plan: host pinned buffer was refilled for spill batch 0 before the async
  resident H2D copy finished. Corrupted token->task maps silently dropped/substituted
  W2 contributions. Profile-dependent timing explained why default profile could
  mask the fault.
- Fix: added a third host/device token-task map slot (`[3]`), reserved slot 2 for
  resident batches; spill double buffers keep slots 0/1. Also made deterministic
  T=1 routed W2 partial accumulation default (`STRATA_NC_DET_W2=0` opt-out) and
  added `STRATA_NC_DSA_DENSE=1` diagnostic dense-attention control.

## Verified correctness after fix

- Failing synthetic 3,326-token case at `chunk512` and `chunk1024` with mixed
  profile now returns `48371`.
- Hamburg `chunk4096/spill40/stage12/phase-krater/GPU-plan`, `reasoning=high`,
  greedy, `gen=256`: both repeated runs returned final answer `34236`; output
  bytes identical (`sha256` prefix `741804b8ae7f94dc`, 277 bytes), prefill
  ~3456–3474 tok/s.
- Hamburg same config `reasoning=low`, greedy `gen=64`: returns final `34236`.
- Independent oracle comparison established that tokenization (24,287 tokens),
  Mistral v15 chat wrapper, and greedy next-token/output extraction match on the
  same prompt; short-chat output matched word-for-word.

## Benchmark-format correction notes

- Original Krater `bench.py` for Mistral does not send `reasoning_effort`; the
  model template defaults to `high`. The historical probe hardcoded
  `--reasoning low --temp 1.0 --top-p 0.95`; only later commit `6f5d4aa8` exposed
  `--temp/--top-p` for greedy runs. Phase 6 measured greedy with low reasoning,
  which is not the original Krater request. Preserve both greedy and sampling
  in the Phase 7 suite and record exact template/effort/seed.

## Milestone 2 — corrected reference, repeatability, RDNA3 kernels

- Committed correctness + diagnostic change as **`3ef7b6a5`**
  (`fix(nemochonk-tp): isolate resident and spill W2 token maps`).
  Frozen corrected reference binary:
  `results-opt/phase7/ref-phase7-3ef7b6a5`, SHA-256
  `f0d6610a8f44a455e43263dff699cce2c7b993eb2e62653cf32a58d000e78412`.
  CTest on that build: **8/8 passed**.
- **890-position repeatability**: two fresh processes of the corrected
  reference under `chunk4096/spill40/stage12`, phase residency + Krater policy
  + fast reload + spill decode ring + GPU plan produced **bitwise identical**
  logits at all 890 positions: top-1 100%, top-5/10 100%, KL mean/max 0,
  logit abs error 0 (`results-opt/phase7/numerics_repeat.json`).
  This replaces Phase 6's drift (99.44% top-1 / mean KL 0.004545 / max 0.581).
- **Independent oracle check**: llama.cpp b13445 (native NemoChonk model)
  returns `34236` on the exact 24,287-token high-reasoning greedy Hamburg
  chat request; short-chat prompt (22 tokens) and response opening match
  Strata. Benchmark-format finding: original Krater Mistral requests default
  to reasoning `high` and sampling `temp=1.0/top_p=0.95`; historical probe
  hardcoded low, and Phase 6's greedy option was added later. New suite records
  exact effort/temp/seed.
- **Retrieval suite**: `tools/phase7/retrieval_suite.py` (fixed deterministic
  seeds, prompt SHA-256, strict final-answer + answer-present + echo + invalid +
  empty + repetition metrics, 10 families, lengths 512..32000, placements
  5/25/50/75/95%, staged 12-case profile). Runs stored under
  `results-opt/phase7/retrieval_staged_wmma`.
- **Exact BF16 indexer optimization**: 8-key/128-thread CTA scorer replaced by
  64-key/256-thread CTA with shared Q reuse; per-key arithmetic order kept
  identical. Kept original scorer as `STRATA_NC_IDX_REF=1`. First-token logits
  on the 3,326-token sparse synthetic case are bitwise identical to reference.
- **Top-k sort elimination**: `k_dsa_radix_topk` already emits ascending key
  indices; modified the causal-padding path to write padded `-1` entries in the
  same order as the old post-sort and skip the 2048-element bitonic sort on
  prefill. `STRATA_NC_TOPK_KEEP_SORT=1` restores the extra pass for A/B.
  First-token logits remain bitwise identical.
- **Native RDNA3 WMMA sparse attention prototype** (Krater
  `sdsa_attend_mx.cuh` geometry adapted to 8 local TP2 heads via active WMMA
  columns 0..7, BF16 KV, FP32 accumulation, online softmax, two-pass hi+lo
  BF16 probability residual): `k_mqa_attn_wmma_bf16<2>`, opt-in
  `STRATA_NC_ATTN_WMMA=1` (default stays scalar and byte-identical to the
  corrected reference per repo policy).
  Microbenchmark `T=64 topk=2048`: scalar 1.000 ms/call vs WMMA 0.221 ms/call
  (4.5x); isolated dense/sparse output max abs difference <= 2.4e-4 vs
  reference, repeat WMMA deterministic. 890-position numerical suite vs
  corrected reference: hi-only top-1 99.55%, mean KL 0.00256; hi+lo top-1
  99.78%, mean KL 0.00279, max symmetric KL 0.324 (reports
  `results-opt/phase7/numerics_wmma*.json`). Hamburg hi+lo greedy returns
  strict `34236` at 3,826 tok/s (6.347 s prefill) with indexer/sort/WMMA active.
- **CTest coverage**: added `nc_sparse_attention_test.cpp` (top-k ties/-inf/
  causal/padding; indexer scores vs CPU double + selected ids exact ordering;
  dense partial tile, sparse irregular/repeated KV ids, small fallback; WMMA
  vs scalar output tolerances; deterministic repeat; timing microbench).

## Final Phase 7 state (verified)

- Staged retrieval suite (`--staged --resume`, candidate `STRATA_NC_ATTN_WMMA=1`):
  **12/12 exact strict answers**, 12/12 answer-present, 0 invalid/empty/timeout;
  Hamburg `34236` at 3818.61 tok/s. Pre-fix single Hamburg OOM was the phase
  pool headroom defect fixed by `6fc69442` (256 MiB safety, 23 ext slots,
  33/40 cold resident, 7 mapped-host fallback; two consecutive validation runs
  succeeded at ~3812-3818 tok/s).
- Final CTest: **9/9 passed**; `nc_sparse_attention_test` logs in
  `/tmp/phase7/sparse_attention_test.log` (WMMA 0.225 vs scalar 0.991 ms/call,
  max abs dense 2.44e-4 / sparse 1.22e-4, deterministic).
- Corrected reference profile window 7751.0 ms → combined 7078.8 ms (−672.2 ms);
  attention 1258.4→528.8 ms, sort 484.2→1.0 ms, indexer 1037.7→979.1 ms,
  top-k 482.0→492.5 ms (noise), dense/expert/GDP flat. Full details in
  SPARSE_ATTENTION_PROFILE.md.
- Final alternating A/B (`bench_final_v2/results.json`, 3 pairs, chunk4096):
  reference median 3470.6 tok/s (6.998 s) → combined 3827.2 tok/s (6.346 s),
  +10.3%, all strict `34236`, byte-identical output. Attribution single runs:
  indexer-only +0.9% (3500.6), topk-only +3.5% (3592.7), attention-only
  +5.6% (3664.9). Phase transition median ~253 vs ~392 ms (safety fix).
- Chunk8192 3 alternating pairs (`bench_chunk8192/results.json`): reference
  median 3656.9 tok/s (6.641 s) → combined 4048.3 tok/s (5.999 s), +10.7%;
  all 6 runs strict `34236`; pair combined 4047.8/4048.3/4052.1. Chunk16384
  single run 3989.0 tok/s (gen64, answer `34236` appears in reasoning before
  `[/THINK]`; strict final not reached in 64 tokens). Short chat default smoke:
  22-token prompt, canonical opening, 170 tok/s decode.
- WMMA attention kept opt-in (`STRATA_NC_ATTN_WMMA=1`) by default-off follow-up
  commit so default path remains byte-identical per repo policy. Measured
  candidate binary SHA `de9146aa...`; final opt-in build SHA `8ea57eb9...`.
- Docs: PHASE7.md, LONG_CONTEXT_CORRECTNESS.md, SPARSE_ATTENTION_PROFILE.md,
  matrix/inventory updated. Commits: `3ef7b6a5` fix, `6fc69442` safety,
  `8654686d` perf, opt-in-default follow-up, docs commit; push to fork
  `DecoderCoder/Strata-rdna3` branch `perf/nemochonk-phase`.

## Remaining gaps (explicitly not done)

- Full teacher-forced 890+ positions extended to 8k/16k/24k/32k captures.
- Full 10-family × all lengths/placements retrieval matrix (staged 12 cases run).
- Resident 1K/4K/8K, raw decode/chat, full Krater six-task rerun on final binary;
  host RSS/temps not re-measured in this pass (profile showed no GPU memory
  growth; safety margin changed only extension slots).
- Hierarchical top-k and WMMA indexer (recommended Phase 8).
