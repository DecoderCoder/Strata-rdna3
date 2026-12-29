# Phase 9 — Benchmarks, profiles and validation matrix

All headline numbers are unprofiled runs on the final binary
`aab05988a3d515044200864a8b581a916f81afa0513fdaefcc542f85fbd3d615`
unless labeled baseline/intermediate. Baseline binary frozen at
`results-opt/phase9/reference/ref-phase8-38515dc2`
(`70103cc003efddd835f1fff74fa84273d7bf98bd4b9c16dedd38be7f62d8f99e`).
Hardware: 2× RX 7900 XTX gfx1100, Threadripper 3970X, 125 GiB RAM, ROCm
10.2 / HIP 7.17, Ubuntu kernel 7.0.0-48-generic, TP2/EP2, BF16 KV, MTP off.

## 1. Frozen Phase 8 baseline (3 alternating pairs, chunk8192)

Strict Hamburg 24,287 tokens, gen256, high reasoning, temp0, seed42, spill46,
stage16. Artifacts: `results-opt/phase9/bench_baseline/results.json`.

| Ref | Config | Prefill median tok/s | Range | Prefill median s | Transition median ms | Strict |
|---|---|---:|---|---:|---:|---:|
| A | scalar attention, row-major W2, Dense Q4 v2 | 4000.13 | 3985.1–4001.4 | 6.072 | 260.54 | 3/3 |
| B | WMMA hi+lo attention, row-major W2 | 4250.46 | 4244.62–4255.65 | 5.714 | 260.91 | 3/3 |
| C | WMMA hi+lo attention, column W2 | 4386.17 | 4382.14–4387.21 | 5.537 | 259.85 | 3/3 |

Phase 8 raw decode verified earlier on frozen binary: A raw256 169.86/raw1024
168.89; C column Q8 raw256 179.86/raw1024 178.79 tok/s.

## 2. Fresh Phase 8 profiles (rocprofv3, frozen binary)

Artifacts `results-opt/phase9/profiles/phase8_*`. All kernel sums are raw
two-GPU sums; profiler window inflates wall time.

| Workload | Chunk / config | Window ms | GPU union busy ms (rank0/rank1) |
|---|---|---:|---|
| Resident 1K | chunk192/spill0 phase off | 446.7 | 342.1 / 352.8 |
| Resident 4K | chunk192/spill0 phase off | 1711.5 | 1330.3 / 1335.9 |
| Raw decode | chunk192/spill0 gen128 | 1046.7 | 795.0 / 650.1 |
| Hamburg chunk4096 | spill40/stage12 gen4 | 6374.0 | 4500.5 / 4466.0 |
| Hamburg chunk8192 | spill46/stage16 gen4 | 6006.8 | 4293.3 / 4307.1 |
| Hamburg longctx decode | chunk8192 gen16 | 6111.2 | 4374.4 / 4384.7 |

Chunk8192 categories (raw both GPUs): dense_q4_wmma 2005.5 ms (1416 calls),
gdp 1007.5 (2304), expert_w1 998.4 (2089), sparse_indexer 980.4 (12192),
expert_w2 907.3 (2089), norm_wide 663.0 (2412), dense_bf16_hipblas 584.4
(768), attention 538.4 (144), sparse_index_topk 498.1 (12144), routing_plan
294.8 (2882), elementwise109.2, allreduce77.5, expert_w2_reduce77.4,
dense_s8k77.2, runtime_memop68.9. Top kernels: `k_q4_prefill_wmma_v2<bf16,64,2,4,1>`
978.8 ms Agent1 avg1568.6 µs VGPR144 LDS25600; `k_mxfp4_wmma_grouped<8,true>`
439.4 ms avg1509.9 µs VGPR248 LDS25600; `k_mxfp4_w2_wmma_col<8>` 373.6 ms
avg540.7 µs VGPR224 LDS38400; `k_dsa_indexer_scores_vec` 484.3 ms avg79.45 µs
VGPR32 LDS2560; `k_mqa_attn_wmma_bf16<2>` 265.8 ms avg11072.9 µs VGPR256
LDS16896; `k_dsa_radix_topk` 246.4 ms avg40.58 µs VGPR32 LDS13824;
`k_gdp_wy_factor` 208.5 ms avg1086 µs VGPR48 LDS41472; `k_gdp_wy_seq2`
206.3 ms avg1074.6 µs VGPR56 LDS8704.

## 3. Phase 9 profile after first optimization wave (binary 4313518c, IDX128/H4/factor512)

Artifacts `results-opt/phase9/profiles/phase9_opt_c_c8192/`.
Window **5578.1 ms** vs6006.8 (−428.7 ms, −7.1% profiled); GPU union busy
3907.2/3925.5 ms vs4293.3/4307.1. Category raw both: dense_q4 2006.0,
expert_w1 996.9, gdp963.2, expert_w2 906.7, norm661.3, hipblas584.2,
indexer583.3 (−40.5%), attention559.4, routing294.3, **topk159.1 (−68.1%)**.
`k_dsa_indexer_scores_vec_h4` VGPR56 LDS1536, avg187.7 µs,1544 calls;
`k_dsa_radix_topk` avg52.25 µs,1520 calls grid32768 (IDX128).
### Final fastest-config profile (final binary aab05988, C + hi-only attention + FP16 W1)

Artifacts `results-opt/phase9/profiles/phase9_final_fast_c8192/`.
Profiler window **5341.8 ms** vs baseline6006.8 (−665.0 ms, −11.1%); GPU
union busy **3686.1 / 3703.2 ms** vs4293.3/4307.1 (−607/−604 ms); raw kernel
sum3871.4/3913.9 vs4479.1/4510.7. Categories raw both GPUs:
dense_q4 2013.1 ms (1416), expert_w2 947.2 (2087), gdp945.9 (2304),
expert_w1 705.3 (2087; FP16 tile128 293.9 ms Agent1 VGPR176 LDS32768),
norm_wide660.9, hipblas587.5, sparse_indexer542.1 (1088 calls; H4 KPG32
270.0 ms Agent1 grid256×384 VGPR56), attention495.5 (144 calls; hi-only
`k_mqa_attn_wmma_bf16<2,false>` 242.9 ms Agent1 VGPR248 vs hi+lo VGPR256),
routing294.6, **sparse_index_topk75.4 (1040 calls, 37.7 ms/agent, −84.9%
vs baseline498.1)**, allreduce85.3, expert_w2_reduce77.8, dense_s8k76.8.
`k_gdp_wy_factor<1024>` VGPR32 LDS41472 avg944.5 µs vs baseline256-thread
VPR48/1086 µs. Max idle gap110/120 ms vs162/152 baseline.

## 4. Final binary prefill benchmark (3 alternating pairs)

### Final A/B/C (same binary aab05988, chunk8192, 3 alternating pairs)

Artifacts `results-opt/phase9/final_abc/results.json`.

| Config | Prefill median tok/s | Range | Prefill median s | Transition median ms | Strict | Output SHA-256 |
|---|---:|---|---:|---:|---:|---|
| A scalar row W2 | **4338.90** | 4337.34–4343.14 | 5.598 | 212.47 | 3/3 | `e4d94893…` (same as baseline A) |
| B WMMA hi+lo row W2 | **4640.20** | 4635.69–4642.08 | 5.234 | 213.07 | 3/3 | `dd0a9f8c…` (same as baseline B) |
| C WMMA hi+lo col W2 | **4794.59** | 4791.75–4797.19 | 5.066 | 212.81 | 3/3 | `a7aa15e4…` (same as baseline C) |

A/B/C preserve byte-identical final outputs and completed reasoning on all 9
runs (strict `34236`). Gain vs frozen Phase 8: A +8.47%, B +9.17%, C +9.31%;
C internal prefill 5.537→5.066 s (−471 ms, −8.5%).

### Final C vs experimental fastest F (3 alternating pairs)

F = C + `STRATA_NC_ATTN_HILO=0` + `STRATA_NC_PREFILL_KERNEL=fp16_tile128`.
Artifacts `results-opt/phase9/final_cf/results.json`.

| Config | Prefill median tok/s | Range | Prefill median s | Transition median ms | Strict |
|---|---:|---|---:|---:|---:|
| C hi+lo attention, BF16 W1 | 4791.24 | 4791.17–4794.62 | 5.069 | 213.64 | 3/3 |
| F hi-only attention, FP16 tile128 W1 | **4938.50** | 4936.90–4938.96 | **4.918** | 212.18 | 3/3 |

F crosses both 4610 primary and 4800–5000 strong target on internal timer
(+4.9% over C), latency 4.918 s (<5.0 strong, >4.5 stretch). Its final output
on Hamburg happened to equal C (`a7aa15e4…`, strict `34236`) but it is an
approximate path: 890-position validation shows 99.4382% top-1 and mean KL
0.003145; not an exact default.

## 5. Final raw decode / long-context / chat

### Raw decode (resident chunk192, MTP off, greedy raw ids `1,21424`)

Artifacts `results-opt/phase9/final_decode_c|a|b/results.json` (C three pairs;
A/B one pair each on final binary).

| Config | raw64 tok/s | raw256 tok/s | raw1024 tok/s |
|---|---:|---:|---:|
| A scalar row W2 | not run | 170.25 | 168.86 |
| B WMMA hi+lo row W2 | not run | 170.14 | 168.71 |
| C WMMA + column W2 (Q8 decode) | **180.23** (179.96–180.27) | **180.38** (180.34–180.85) | **179.31** (179.23–179.34) |
| Phase 8 frozen C | — | 179.86 | 178.79 |

C gain on raw decode is only +0.2–0.5 tok/s (within run-to-run/clock drift),
so raw decode target 185+ is **not achieved**; strong190/stretch200 also open.
Exact column `STRATA_NC_W2_COL_EXACT=1` is bitwise-correct but slower
(52.3 vs30.3 µs microbench) and is not for throughput default. Chat CLI decode
on Hamburg with transition included ~98–100 tok/s final vs95.2 baseline;
steady-state after subtracting212 ms transition is ~130–135 tok/s at 24K,
below160–175 target. All decode runs rc=0, VRAM expert hits100%, coherent text.

### Long-context decode final capture (Hamburg 24,287, low reasoning, gen96)

`results-opt/phase9/longctx_decode_final/single.json`: rc0 strict final
`34236`, reasoning completed, gen42 tokens, internal prefill **4.917 s /
4939.77 tok/s**, phase transition **212.945 ms**, CLI `tg` included transition:
42 tok in ~0.511 s =82.26 tok/s. Subtracting transition gives ~0.298 s for the
remaining generated span ≈141 tok/s steady-state estimate. This is a short
42-token sample with CLI timer/startup; target160–175 tok/s is **not
demonstrated** and a dedicated per-step timer (p50/p95/p99) remains Phase 10.
Baseline Phase8 longctx profile gen16 had transition279 ms and prefill5.713 s
(profiled); same engine timer caveat applies.

### Memory, host RSS and telemetry observed

- Final chunk8192 load log: each GPU dense1.23 GiB, kv+scratch2.68 GiB
  (IDX384 adds48 MiB over Phase8 scratch), expert pool19.70 GiB, ~0.37 GiB
  free during prefill; decode scratch shrink reclaims2.244 GiB, free minimum
  2.344–2.357 GiB per GPU (256 MiB decode headroom preserved).
- `/usr/bin/time -v` on resident raw256 validation: max RSS **6,340,528 kB
  (6.04 GiB)** Q8-column run and **6,341,248 kB** exact-BF16-column run;
  wall30.4/30.6 s including model load; 100% routed-expert VRAM hits.
- Hardware monitor sampled every second during both raw validations
  (`results-opt/phase9/hw_monitor.log`): GPU use up to99/98%, package power
  up to246/261 W, VRAM allocated99%, edge max36/55 °C, junction max50/71 °C,
  memory max54/70 °C. Final idle state (`hw_final_state.log`): GPU0 edge32
  junction37 memory46; GPU1 edge51 junction58 memory68; 0% use, no compute
  processes. Journal check after all work: no new GPUVM/permission/ring
  fault/device-lost lines for Phase 9 (earlier Dec 28 20:19 entries predate
  this phase; see PHASE9.md §16).

## 6. Numerical and unit validation

- CTest final: **12/12 passed** (`ctest_final.log`): dense_q4, w2_col,
  w2_prefill, fp16_prefill, sparse_attention, topk, moe_plan, adaptive_dispatch,
  TP AR stress/bench, etc.
- Exact teacher-forced 890 positions (`numerics_exact.json`): top-1/5/10
  100%; mean/p95/p99/max KL=0, abs=0, CE/perplexity delta=0.
- Experimental F (`numerics_fast_experimental.json`): top-1 99.4382%, top-5
  0.8854, top-10 0.8807, KL A→B mean0.003145/p95 0.01513/p99 0.06117/max
  0.40718, KL B→A mean0.003179/max0.39064, sym KL mean0.006324/p95 0.02986/
  p99 0.10539/max0.79782, mean abs0.2615/max9.993, CE delta+0.004241,
  perplexity delta+0.006062. First top-1 divergence structured pos349.
- W2 exact BF16 column: bitwise identical to row-major deterministic T=1
  (768/768); layout roundtrip PASS; column prefill vs row bitwise PASS.
- Top-K `nc_topk_test`: 13/13 PASS vs CPU and legacy; exact ties/ordering.
- Sparse indexer exact score bitwise: h4=0, q2=0 mismatches.

## 6b. Final staged retrieval (experimental F, 12 cases, strict gen256)

Artifacts `results-opt/phase9/retrieval_staged_fast/`. Chunk8192/spill46/stage16,
high reasoning, greedy, fixed seeds. **12/12 strict final exact**,
completed_final 100%, reasoning_completed 100%, truncated0, invalid0, empty0,
timeouts0, prompt_echo1/12 (russian, final still exact).
Families/lengths/placements and prefill tok/s: numeric_id512/P25 2298.1,
numeric_id2048/P50 3789.3, numeric_id4096/P5 4750.3, key_value4096/P50 4716.3,
json8192/P75 5093.4, source_code4096/P95 4870.0, english8192/P50 5097.4,
russian4096/P50 4653.0, sensor8192/P5 4983.9, multi_fact8192/P95 5089.2,
distractor4096/P50 4731.8, hamburg24287/P50 4940.9.
Full 10-family × lengths512–32K × placements5–95% matrix was not run; only
representative staged12 + prior Phase7/8 probes exist. Honest status: partial
coverage, no claim of full comprehensive matrix completion.

## 6c. Final hardware/fault snapshot

`results-opt/phase9/final_hardware_state.txt` at 2026-12-29T01:50:36Z:
disk242 GiB free; RAM125GiB available117GiB; both 7900XTX enumerated;
idle GPU0 edge30/junction35/memory44°C, GPU1 edge48/junction55/memory66°C;
no compute processes, no listening production/strata ports; kernel journal
since 00:15Z has zero amdgpu fault/reset/GPUVM/ring-timeout/device-lost/AER
lines. No GPU loss or VM fault occurred during Phase 9 workloads.

## 7. Commands / reproducibility

All tools are in `tools/phase9/`:
- `run_baseline.sh` — frozen Phase 8 A/B/C 3-pair benchmark;
- `run_phase8_profiles.sh` — six fresh rocprofv3 profiles;
- `profile_phase9.py` — bounded profile wrapper (Hamburg/resident/raw/chat);
- `bench_phase9.py --variants ABC|CF --pairs N` — strict alternating benchmark;
- `bench_decode_phase9.py` — raw decode matrix;
- `run_phase9_numerics.sh` — exact and experimental 890-pos suites;
- `run_phase9_final_bench.sh` — final binary matrix;
- `run_phase9_final_extra.sh` — final profile, longctx, zero stats, retrieval.
Raw captures under server `build-nemochonk-phase-compact/results-opt/phase9/`;
large traces are not committed. Build command:
`ninja -j16 strata-nemochonk-pr nc_topk_test nc_sparse_attention_test nc_w2_col_test`
in `build-nemochonk-phase-compact`; Release, ROCm10.2, gfx1100.
