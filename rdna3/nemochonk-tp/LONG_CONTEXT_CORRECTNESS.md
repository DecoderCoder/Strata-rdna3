# Phase 7 — Long-context correctness and deterministic inference

Status: root cause confirmed and fixed in commit **`3ef7b6a5`** on
`perf/nemochonk-phase`. Corrected Phase 7 reference:
`build-nemochonk-phase-compact/results-opt/phase7/ref-phase7-3ef7b6a5`,
SHA-256 `f0d6610a8f44a455e43263dff699cce2c7b993eb2e62653cf32a58d000e78412`.

## 1. Outcome

- Hamburg 24,287-token retrieval was genuinely broken in the optimized engine:
  both frozen Phase 5 and Phase 6 candidates failed with unrelated source code,
  reasoning fragments or the echoed question.
- An **independent llama.cpp b13445 oracle** (native NemoChonk model
  implementation, separate binary/source) received the identical 24,287-token
  chat-formatted request (`reasoning_effort=high`, greedy, seed 42) and returned
  `34236`. Short-chat prompt tokens (22) and generated text were identical
  between Strata and the oracle.
- Root cause was **not** the model, tokenizer, chat template, sparse indexer or
  attention: the deterministic W2-partial combine shared `token_task_ids[0]`
  between the resident MoE batch and the first host-spilled batch. On the
  GPU-plan path the spill plan stream overwrote the resident device token map
  while resident W2 reduction still read it; on the CPU-plan path the reusable
  pinned host map was rewritten before the asynchronous resident H2D copy
  completed. Corrupted token→task maps silently dropped/substituted routed W2
  contributions only when private W2 partials were active.
- Fix: host/device `token_task_ids` grew from two to three slots; slots 0/1 are
  double-buffered spill batches, slot 2 is reserved for the resident batch.
  Deterministic T=1 routed W2 partial accumulation is now the default
  (`STRATA_NC_DET_W2=0` disables it).
- After the fix Hamburg greedy (high and low reasoning effort) returns the
  strict final answer `34236`; two independent high-reasoning `gen=256` runs are
  byte-identical (277 bytes, output SHA-256 prefix `741804b8ae7f94dc`) at
  ~3456–3474 tok/s prefill.
- Repeatability on the 890-position teacher-forced suite is **bitwise exact**:
  top-1 100%, top-5/10 100%, mean/max KL 0, mean/max logit error 0.

## 2. Benchmark / tokenizer / generation path validation

| Check | Result |
|---|---|
| Raw frozen Hamburg prompt SHA-256 | `a61a7c4239e4609abb9757cbc5d97e4d7b9889405a9389d33aa172bfcb5544a1` (95,133 bytes) |
| Strata `--chat` prompt tokens | 24,287 |
| llama.cpp `/v1/chat/completions` prompt tokens | 24,287 |
| Mistral v15 chat wrapper | `<s>` + optional system + `[MODEL_SETTINGS]{"reasoning_effort": "high"}` + `[/MODEL_SETTINGS]` + `[INST]...[/INST]`; low omits `[THINK][/THINK]` exactly as Krater's template test expects |
| Short chat token IDs/content | Strata and llama.cpp tokenize to 22 tokens and generate the same opening `[THINK]I need respond to user "Say hello in one short sentence."...` |
| Greedy first-token logits | Strata full logits top-1 token 1923 / `" //"` matched engine argmax path; after fix top-1 token is `[THINK]` and output is canonical |
| Special tokens / EOS | `ID_BOS=1` added once, `ID_EOS=2` stops generation; `[THINK]=34`, `[/THINK]=35`, `[MODEL_SETTINGS]=36/37`; final answer extraction takes text after the last `[/THINK]` |
| Prompt truncation | Hamburg 24,287 < ctx 32,768; expected token count matches manifest; no truncation |
| Output extraction | Strict final answer equals `34236`; `found` substring check also sees reasoning, so Phase 7 records both strict exact-match and answer-present metrics |

### Original Krater benchmark semantics

Krater's `krater/bench.py` for Mistral does **not** send `reasoning_effort`; the
Mistral template defaults to **`high`**. It samples with `temperature=1.0,
top_p=0.95`. The historical Strata probe hardcoded `--reasoning low --temp 1.0
--top-p 0.95`; commit `6f5d4aa8` later added `--temp/--top-p` so Phase 6 could
run greedy `temp=0`. Thus Phase 6's greedy/low runs were a different request
from the original Krater benchmark. Phase 7 records reasoning effort, sampling
parameters and seeds for every case and validates both greedy and sampling paths.

## 3. Minimal reproduction and ablation

Synthetic 3,326-token retrieval with a single explicit answer (`48371`) in the
middle, `chunk512/spill16/stage10` (CPU-plan) and `chunk1024/...` (GPU-plan),
mixed expert profile:

| Variant | Result |
|---|---|
| Frozen Phase 5 / Phase 6 candidate, mixed profile | FAIL (unrelated prose) |
| Candidate after fix, chunk512 CPU-plan, mixed profile | PASS `48371` |
| Candidate after fix, chunk1024 GPU-plan, mixed profile | PASS `48371` |
| `--expert-profile auto` (model-dir default profile) | PASS (masked by timing/spill set) |
| `STRATA_NC_PREFILL_W2_PARTIALS=0` (atomic fallback) | PASS |
| `STRATA_NC_DETERMINISTIC_VALIDATE=1` (ordered/synchronous) | PASS |
| Adaptive dispatch off | still FAIL before fix |
| Prefill stage cache off | still FAIL before fix |
| Dense attention forced (`STRATA_NC_DSA_DENSE=1`) | still FAIL before fix (rules out indexer/attention) |

The fact that disabling only private W2 partials (or forcing the validation
path) restored the answer isolated the fault to token-map ownership in the W2
partial path. After the fix, the 890-position suite and all staged retrieval
cases pass with the optimized path enabled.

## 4. Determinism results

Configuration: corrected Phase 7 reference, `chunk4096 spill40 stage12`,
Krater phase residency + fast reload + spill decode ring, GPU plan enabled,
teacher-forced 890 positions across six prompt families (greedy + sampled
modes recorded by `tools/numerical_suite.py`).

| Comparison | Top-1 | Mean KL | Max KL | Max abs logit |
|---|---:|---:|---:|---:|
| Phase 6 pre-fix baseline repeat (recorded) | 99.44% | 0.004545 | 0.581 | large drift |
| Phase 6 pre-fix GPU-plan vs CPU-plan | 98.88% | 0.01976 | 5.105 | — |
| **Phase 7 corrected ref vs itself (repeat)** | **100%** | **0.0** | **0.0** | **0.0** |
| WMMA attention hi-only vs corrected ref | 99.55% | 0.002556 | 0.136 (A→B) / 0.337 (B→A) | 9.86 |
| WMMA attention hi+lo vs corrected ref | 99.78% | 0.002791 | 0.175 (A→B) / 0.149 (B→A) | 9.16 |

Reports: `results-opt/phase7/numerics_repeat.json`,
`numerics_wmma.json`, `numerics_wmma_hilo.json`.

Deterministic controls now default on only for the confirmed decode W2 atomic
path and the token-map fix; optimized geometry/indexer/attention remain
independently selectable (`STRATA_NC_ADAPTIVE_DISPATCH=0`, `GPU_PLAN=0`,
`IDX_REF=1`, `TOPK_KEEP_SORT=1`, `ATTN_WMMA=1` opt-in; default scalar is
byte-identical to the corrected reference).

## 5b. Phase-pool OOM reliability fix and final retrieval result

During the staged suite, tight-VRAM phase-resident Hamburg hit
`phase decode rank 1 layer 27: phase pool hipMemCreate(ext) failed: out of
memory`. Commit `6fc69442` raises decode pool headroom from 64 to 256 MiB:
`chosen_ext_slots` becomes 23 instead of 25 at Tmax=4096, mapping 33/40 cold
experts resident and the remaining 7 via the existing mapped-host fallback.
Two consecutive transition checks, all final alternating pairs, and the final
12-case staged rerun succeeded with no OOM. Final staged suite (with
`STRATA_NC_ATTN_WMMA=1`): **12/12 strict exact answers, 12/12 answer present,
0 invalid/empty/timeout**, including Hamburg `34236` at 3818.6 tok/s.

## 5. Chunk-boundary checks

The 890-position suite uses chunk4096 prefill followed by teacher-forced
positions across 4096+; repeat comparison is exact. Long-context staged
retrieval includes 512/1024/2048/4096/8192/16384/24000/32768 targets with
placements 5/25/50/75/95% (fixed seeds and prompt hashes recorded in
`results-opt/phase7/retrieval*/results.json`). Chunk-size sweeps for identical
tokens are staged through the same script (`--chunk` plus per-run logs). The
first confirmed root cause was independent of chunk size: both chunk512 CPU
plan and chunk1024/4096 GPU plan failed identically before the token-map fix.
