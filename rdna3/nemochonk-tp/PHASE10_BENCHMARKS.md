# Phase 10 benchmarks, validation and hardware record

All headline numbers are unprofiled runs on the final Phase 10 binary
`build-nemochonk-phase-compact/strata-nemochonk-pr` unless labeled frozen.
Frozen Phase 9 reference:
`results-opt/phase10/reference/ref-phase9-aab05988`, SHA-256
`aab05988a3d515044200864a8b581a916f81afa0513fdaefcc542f85fbd3d615`;
frozen Phase 8 reference `results-opt/phase9/reference/ref-phase8-38515dc2`,
SHA-256 `70103cc003efddd835f1fff74fa84273d7bf98bd4b9c16dedd38be7f62d8f99e`.
Hardware: 2x RX 7900 XTX (96 CU, 24 GiB), Threadripper 3970X, 125 GiB RAM,
Ubuntu kernel 7.0.0-48-generic, ROCm/HIP 10.2/7.17, TP2/EP2, MTP off,
CUDA graphs off, greedy temp0 unless noted.

## 1. Final Hamburg strict matrix (3 alternating pairs each)

Artifacts `results-opt/phase10/final_hamburg/results.json`; prompt 24,287 tokens,
high reasoning, gen256, chunk8192, spill46, stage16, strict final `34236`.

| Config | Prefill tok/s median (range) | Prefill s median | Transition ms median | Steady decode tok/s median | ITL p50/p95/p99 ms median | Strict |
|---|---:|---:|---:|---:|---|---:|
| Phase10 A BF16 | **4336.90** (4336.02–4339.12) | 5.600 | 110.195 | 132.89 | 7.278 / 7.762 / 10.961 | 3/3 |
| Phase10 A Q8_0 | **3670.71** (3669.49–3671.47) | 6.616 | 114.128 | 132.98 | 7.272 / 7.666 / 11.958 | 3/3 |
| Phase10 C BF16 | **4793.13** (4792.92–4796.82) | 5.067 | 111.115 | 136.24 | 6.915 / 7.362 / 14.759 | 3/3 |
| Phase10 C Q8_0 | **3759.81** (3759.69–3763.08) | 6.460 | 113.291 | 138.77 | 6.988 / 7.263 / 11.636 | 3/3 |

Output SHA-256: A BF16 `e4d94893…` identical to frozen Phase9 A; C BF16
`a7aa15e4…` identical to frozen Phase9 C; A Q8/C Q8 both `485120c6…`
(approximate KV stream, still strict final34236). Phase9 frozen medians were
A4338.90/C4794.59; Phase10 differences are within range (A -2.0, C -1.46
tok/s) with transition improved ~102 ms. Note median steady tok/s is the mean
rate over steps excluding the transition; BF16 C one run had a ~35 ms
scheduling outlier (p99 14.76 ms) while Q8 p99 11.64 ms, so per-step p50 is
the cleaner steady comparison (~144.6 BF16 vs ~143.1 Q8 tok/s instantaneous).

## 2. Raw decode matrix

Artifacts `final_raw_c_bf16`, `final_raw_a_bf16`, `final_raw_c_q8`,
`final_raw_a_q8`. Resident chunk192, ctx8192, spill0, stage20, raw ids
`1,21424`, MTP off, greedy. Primary C BF16 3 pairs; other configs one pair.

| Config | raw64 tok/s median | raw256 tok/s median | raw1024 tok/s median | ITL p50 raw256 ms |
|---|---:|---:|---:|---:|
| A BF16 | not run | **169.87** (1 run; CLI169.80) | **168.55** (1 run; CLI168.49) | 5.886 |
| A Q8_0 | not run | **169.30** (1 run; CLI169.24) | not run | 5.901 |
| **C BF16** | **179.19** (179.10–179.81; CLI179.10) | **180.07** (179.77–180.44; CLI179.99) | **178.93** (178.91–178.96; CLI178.85) | 5.547 |
| C Q8_0 | **179.00** (1 run; CLI178.90) | **179.56** (1 run; CLI179.47) | **178.70** (1 run; CLI178.63) | 5.565 |

Frozen Phase9 C earlier medians: raw64 180.23, raw256 180.38, raw1024
179.31; Phase10 differences -1.13/-0.31/-0.38 tok/s (≤0.6%, within same-day
clock/run variation). Target190+ not reached; Q8 is ~0.5 tok/s lower than BF16
C. ITL p95/p99 raw256 C BF16 5.589/5.615 ms (narrow, no phase outlier).
Raw runs had `rc=0`, coherent output hashes repeatable per config and 100%
expert VRAM hits.

## 3. Long-context decode and transition (new instrumentation)

Artifacts `longctx_ref_p8`, `longctx_ref_p9`, `trans_c_new2`,
`trans_c_kpg32_new2`, `memcheck_c`, `q8check_c`.

- Controlled low-reasoning gen96 Hamburg on frozen Phase8/9 and Phase10 C:
  strict `34236` all, prefill5.548/5.063/5.078 s, transition259.474/213.242/
  **111.647 ms**, decode span excluding transition ~396.5/397.8/398.6 ms for
  57 steps (~143.8/143.3/143.0 tok/s). No ~4.5% Phase9 decode regression in
  matched workload.
- Phase10 C KPG64 vs KPG32 (old dispatch) same binary: steady143.04 vs
  142.26 tok/s, ITL p50 6.938 vs6.967 ms; isolated indexer T=1 N=9001 score
  latency9.68 vs26.10 us, 0 bit mismatch.
- Transition fixed candidate full reload bytes4,512,153,600, cold_H2D4.202GiB,
  resident_cold38/46, mapped-host fallback8, rank free2.357/2.344GiB.
  First rejected +4MiB poll produced only rank1 free0.664GiB and cold19/46;
  never promoted.
- High-reasoning gen256 steady in §1: C BF16 p50 6.915 ms (~144.6 tok/s
  instantaneous), transition median111.1 ms. Target160–175 tok/s at24K not
  reached; raw resident in §2 is the upper reference.

## 4. Client-observed HTTP/SSE TTFT

Isolated native HTTP/SSE server on 127.0.0.1 (temporary, terminated after each
run; production services stopped), Hamburg 24,287 prompt, chunk8192/spill46/
stage16. Client measured from POST send; artifacts `results-opt/phase10/client_ttft/`.

| Config / request | HTTP headers ms | First token (content/reasoning) TTFT ms | Total ms | Client-observed ITL p50/p95/p99 ms |
|---|---:|---:|---:|---|
| A BF16, reasoning none, cold | 5678.0 | **5678.1** | 5850.7 | n/a (2 tokens: `34236`) |
| C BF16, reasoning none, cold | 5145.6 | **5145.7** | 5464.8 | 6.997 / 7.233 / 100.43* |
| C BF16, reasoning none, same-prompt repeat (prefix cached) | 119.8 | **119.8** | 496.1 | 7.022 / 7.197 / 153.08* |
| C BF16, reasoning low, cold (user-facing) | 5130.2 | **5290.4** | 5604.4 | 6.998 / 7.313 / 11.636 |
| C Q8_0, reasoning none, cold | 6535.4 | **6535.4** | 6885.5 | 7.004 / 7.227 / 124.00* |

*The first interval after the prefill-emitted token includes the first actual
decode step and phase transition (~159 ms for none, ~111–160 ms); subsequent
steady ITL p50 ~7.0 ms. The low-reasoning row has 40 token events, completed
with final `34236`; first content is delayed by suppressed `[THINK]` tokens
and transition, hence TTFT5290 ms vs headers5130 ms. Cold TTFT differences
A/C/Q8 track prefill timings (A5678, C5146, C Q8 6535 ms). Same-prompt repeat
shows prefix-cache reuse; it is not a cold TTFT. Client overhead beyond
internal prefill is ~70–100 ms (HTTP/startup/TCP/formatting).

## 5. Q8_0 KV details and numerical validation

- Allocation per GPU at32K: BF16 256 MiB, Q8_0 136 MiB (verified expected);
  engine load `kv+scratch` 2.62 vs2.52 GiB after scratch saving. 64K/128K
  theoretical table in `KV_CACHE_COMPARISON.md`.
- Prefill Q8 penalty (scalar Q8 path) ~15% A (4336.9->3670.7) and ~21.6% C
  (4793.1->3759.8). Decode per-step p50 approximately equal (~1% slower);
  strict output34236 both.
- Q8 WMMA prototype opt-in only: isolated T64 scalar Q81.101ms vs WMMA Q8
  1.507ms (slower); unit parity maxabs4.88e-4/nondet0.
- 8K/16K/24K/32K teacher-forced 89 positions: Phase10 A==Phase9 A and
  Phase10 C==Phase9 C bitwise; A vs C and BF16 vs Q8 full KL/abs/CE/ppl
  metrics in `LONG_CONTEXT_DECODE.md` §5 and `LONG_CONTEXT_CORRECTNESS.md` §7.
- CTest final: **12/12 PASS** after Q8/memory/indexer changes and final
  rebuild (`results-opt/phase10/ctest_final.log`).
- Existing 890-position suite re-run on final binary vs frozen Phase9 with
  phase-resident chunk4096/spill40/stage12: **A and C each 890/890 positions,
  top1/top5/top10 100%, KL both directions/abs/CE/perplexity deltas exactly
  0.0** (`numerics_A.json`, `numerics_C.json`). This complements the 89
  long-context checkpoints above.

## 6. Retrieval matrix (persistent HTTP model process)

Persistent native HTTP server (one model load, one temporary localhost port,
stopped after run), profile C BF16, chunk8192/spill46/stage16, ctx32768,
high reasoning, gen limit256, greedy, fixed retrieval_suite seeds/families.
Artifacts `results-opt/phase10/retrieval_http/all_c_bf16/results.json`
(109 cases: broad 10 families x lengths512/1024/2048/4096/8192/16384/24000/
32000 placements cycled across5, plus all5 placements at4096 for 9 non-
Hamburg families and Hamburg24287 P50).

- **106/109 HTTP200 strict completed-final exact**; of HTTP200 valid cases
  **106/106 exact**, invalid0, empty0, prompt_echo0, truncated_length0,
  reasoning_present106. Completed final answers only; none accepted from
  reasoning.
- The remaining3 requests were rejected by the server with HTTP400
  `Prompt exceeds configured max_ctx` because the prompt builder's length is
  an approximate character budget (not token count): `sensor L24000 P95`,
  `source_code L32000 P75`, `sensor L32000 P25` exceed32768 engine tokens.
  They are context-capacity rejections, not wrong answers; not counted as
  passes. Hamburg24287 P50 exact`34236`.
- Valid cases by family: numeric_id/key_value/json/english/russian/
  multi_fact/distractor 12 each, sensor10, source_code11, hamburg1; all
  exact. Lengths512–32000 placements5/25/50/75/95 covered as scheduled.
- Client-observed TTFT medians from the same persistent server (includes
  phase transition when it occurs before first content token): L512 410.6 ms
  (n9), L1024 497.5, L2048 673.3, L4096 903.4 (n45), L8192 1538.0,
  L16384 2916.9, L24000 4236.2 (n8), L24287 5248.5 (n1), L32000 5723.4
  (n7). Median client wall L5120.72s, L4096 1.26s, L16384 3.30s,
  L32000 6.17s. (Prompt token counts come from server usage in results.)
- State isolation: unrelated prompts had no matching checkpoint; engine reset
  GDP/KV position per request and all answers matched fresh deterministic
  expectations. Same-prompt prefix-cache warm TTFT in §4 is marked separately.

## 7. Capacity tests: 64K and 128K

Real retrieval requests through persistent HTTP server (same strict checker;
actual engine usage prompt_tokens recorded), profile C, phase resident,
chunk4096/spill40/stage12 for context headroom:

| Context config | KV | Actual prompt tokens | Completion tokens | Strict answer | Client TTFT ms | Prefill s / tok/s | Load kv+scratch GiB/GPU | EP GiB/GPU |
|---|---:|---:|---:|---|---:|---|---:|---:|
| 64K BF16 | bf16 | **51,910** | 58 | exact `83093` | 12,206.8 | 12.07 / 4300.93 | 1.85 | 19.87 |
| 64K BF16 near-limit | bf16 | **64,886** | 55 | exact `83093` | 15,717.6 | 15.57 / 4168.40 | 1.85 | 19.87 |
| 64K Q8_0 | q8_0 | 51,910 | 59 | exact `83093` | 15,238.2 | 15.10 / 3437.27 | 1.63 | 19.87 |
| 128K Q8_0 | q8_0 | **97,329** | 59 | exact `83093` | 31,325.6 | 31.17 / 3122.67 | 2.10 | 19.87 |
| 128K Q8_0 near-limit | q8_0 | **125,667** | 70 | exact `83093` | 42,739.8 | 42.57 / 2951.81 | 2.10 | 19.87 |

So **64K BF16 is practical** with chunk4096/spill40 (preferred quality/cache
choice where memory allows; Q8 is 240 MiB lighter KV at64K but ~25% slower
prefill on scalar Q8 attention). **128K Q8_0 loads and completes a real
125,667-token retrieval with exact final answer** at ctx131072/chunk4096/
spill40; maximum practically verified prompt in Phase10 is **125,667 tokens
(Q8_0, ctx131072 config)**, with **64,886 tokens for BF16 (ctx65536)** —
close to the configured limits, reserving 5,405 and 650 tokens respectively
for generation. Actual allocations match the formula: at ctx65536 BF16
KV512MiB vs Q8 272MiB; at ctx131072 Q8 544MiB; logged kv+scratch includes
indexer key cache and T-scaled scratch. All 256MiB safety policy remains;
phase transition/reverse and persistent request state reset worked across
these runs.

## 8. Krater-compatible six-task write probe

`krater_local_probe.py write` on final Phase10 binary with profile C env
(`ATTN_WMMA=1 W2_COL=1 ATTN_HILO=1`), original-compatible sampling temp1.0/
top_p0.95/seed42, MTP off, resident chunk192/spill0, fresh CLI process per
request; probe uses reasoning low (documented difference from Krater default
high). Artifacts `results-opt/phase10/krater_probe/results_write.json`.
All six tasks rc0; generated tokens decode rates: reasoning1 400tok/167.63
tok/s, reasoning2 400/167.60, new code 11(EOS)/168.37, edit a file
400/165.81 (prompt1273 prefill2456.28 tok/s), json400/167.70, prose400/167.26.
Median decode ~167.4 tok/s; wall per task29.28–31.83s includes ~28.4s model
load; max RSS6.045GiB, VRAM peak23.957GiB. This is not a strict semantic
correctness suite (creative writes have no expected string); it measures the
original editing/writing workload timing. See `KRATER_COMPARISON.md` for the
honest comparison against published single-GPU/MTP-on figures.

## 9. Hardware / stability / memory

Snapshot `results-opt/phase10/final_hardware_state.txt` (2026-12-29T03:21:50Z):
root disk241GiB free (46% used); host RAM125GiB total,117GiB available,
8.1GiB used; both RX 7900 XTX (gfx1100, GUID24876/46263) enumerated; idle
GPU0 edge31/junction37/memory47C, GPU1 edge47/junction55/memory68C, power
16/36W, GPU use0%; no listening Strata/NemoChonk/production services; no
strata-nemochonk compute processes after cleanup (only pre-existing desktop
tools). Kernel journal since Phase10 start 02:09Z: **zero amdgpu fault/reset/
GPUVM/ring timeout/device lost/AER matches**; no GPU incident occurred.
Repeated clean loads (~28–34s; chunk4096/8192, phase and resident, Q8/BF16,
up to ctx131072 Q8) and transitions passed; no OOM at documented configs.
Resident Krater probe measured max RSS **6.045 GiB**, VRAM peak **23.957 GiB**;
phase load accounting dense1.23GiB/GPU, kv+scratch2.62GiB BF16 or2.52 Q8
(32K chunk8192), EP19.70GiB, remaining prefill headroom ~0.4GiB, decode
frees ~2.24GiB scratch and retains256MiB safety. 64K/128K tests use chunk4096/
spill40: EP19.87GiB, kv+scratch1.85GiB (64K BF16)/1.63 (64K Q8)/2.10
(128K Q8). Final binary SHA-256
`456c935ccdfbd662b5868f03a132ba711504e4ff4ddf9d50c0bb93a8e015f0cc`.
Final CTest: **12/12 passed** (`results-opt/phase10/ctest_final.log`).

## 10. Reproduction

Tools `tools/phase10/`: `bench_phase10.py`, `bench_client_ttft.py`,
`retrieval_http10.py`, `longctx_teacher10.py`, `run_longctx_captures.sh`,
`run_phase10_final.sh`. Server artifacts under
`build-nemochonk-phase-compact/results-opt/phase10/`; large profiler traces
and captures are not committed. All production services remained stopped.
