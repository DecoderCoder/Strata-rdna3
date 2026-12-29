# Phase 9 progress checkpoint

Updated: 2026-12-29 (implementation + validation + final benchmarks + retrieval complete)

## Repo / build / artifacts

- Branch `perf/nemochonk-phase`; starting commit `38515dc21bb8215df4eb430a13efb37960817ffd`.
- Implementation commit: `2474965b` (`perf(nemochonk-tp): optimize Phase 9 prefill
  indexer, GDP and transition`). Documentation/final benchmark commit follows.
- Frozen Phase 8 binary: `results-opt/phase9/reference/ref-phase8-38515dc2`,
  SHA-256 `70103cc003efddd835f1fff74fa84273d7bf98bd4b9c16dedd38be7f62d8f99e`.
- Final Phase 9 binary: `build-nemochonk-phase-compact/strata-nemochonk-pr`,
  SHA-256 `aab05988a3d515044200864a8b581a916f81afa0513fdaefcc542f85fbd3d615`.
- Server root free space 242 GiB (46%); RAM 125 GiB. Both RX 7900 XTX present.
- Production services stayed stopped; GGUF and system configuration untouched.

## Frozen Phase 8 baseline (3 alternating pairs, strict Hamburg chunk8192)

- A scalar row W2: median 4000.13 tok/s (6.072 s), range 3985.1–4001.4.
- B WMMA hi+lo row W2: median 4250.46 tok/s (5.714 s), 4244.62–4255.65.
- C WMMA hi+lo column W2: median 4386.17 tok/s (5.537 s), 4382.14–4387.21.
- Phase transition ~260.5 ms; all 9 runs strict `34236`.
Artifacts: `results-opt/phase9/bench_baseline/results.json`.

Fresh Phase 8 profiles (frozen binary): resident1K/4K, raw decode, Hamburg
chunk4096/8192, longctx decode under `results-opt/phase9/profiles/`.
Chunk8192 window6006.8 ms; GPU union busy4293.3/4307.1 ms; raw categories
dense_q4 2005.5, gdp1007.5, w1 998.4, indexer980.4, w2 907.3, norm663.0,
hipblas584.4, attention538.4, topk498.1, routing294.8 ms.

## Implemented optimizations (commit 2474965b)

1. **IDX_TILE 32 -> 384**: 384-CTA top-k grid fills 4 resident CTAs on 96 CUs;
   48 MiB score scratch at ctx32K (24 MiB at raw Tmax192, +20 MiB vs Phase8);
   WY alias prefers `d_moe_inter`. Exact selection unchanged. Topk raw
   498.1 -> 75.4 ms final F profile (-84.9%).
2. **Exact H4/KPG32 indexer** (`k_dsa_indexer_scores_vec_h4`): Q converted
   once to FP32 registers, 32 keys per 16-lane group. 0 bit mismatches vs old
   scorer; raw indexer 980.4 -> 542.1 ms final F profile.
3. **GDP WY factor<1024>** (`k_gdp_wy_factor<1024>`): 1024 threads / 32 warps,
   VGPR32 LDS41472, avg944.5 us vs baseline1086 us; exact suite 0 diff;
   raw GDP1007.5 -> 945.9 ms. Env fallback 512/256.
4. **Phase transition stage-slot reuse** (`nc_engine_tp.inc`): keep verified
   prefill ring-stage experts in physical slots, sort remaining spill IDs for
   contiguous extension DMA, skip H2D. Transition260 -> 212-213 ms; reload
   bytes7.30 -> 4.51 GB (-38.2%); 256 MiB margin and resident set unchanged.
5. **Exact BF16 column W2 T=1** (`k_mxfp4_w2_col_exact_t1_bf16`, opt-in
   `STRATA_NC_W2_COL_EXACT=1`): bitwise identical to row-major deterministic
   (768/768); microbench52.3 us vs Q8column30.3 us, opt-in only.
6. **Opt-in approximate F flags**: `STRATA_NC_ATTN_HILO=0` (hi-only WMMA
   attention; default hi+lo) and `STRATA_NC_PREFILL_KERNEL=fp16_tile128`
   (default BF16 W1). Final F medians below.

## Rejected/disabled-by-default experiments

- Adaptive hierarchical top-k: exact (13 CPU cases pass) but slower 12K
  125-126 vs legacy85-93 us, 24K159-161 vs108-113, 32K182 vs112. Opt-in only.
- Q2 indexer (`STRATA_NC_IDX_Q2=1`): bitwise exact, 4707.6 vs4717.0 tok/s,
  higher reg pressure; opt-in only.
- GDP seq JW4 (`STRATA_NC_GDP_SEQ_JW=4`): bitwise exact, neutral4709.7 vs
  4717.0; default JW8.
- W2 column split-K (`STRATA_NC_W2_COL_SPLITS=2/4`): raw256 180.46/178.41 vs
  180.95 split1; rejected default.
- Dense Q4 dispatch for dense W2/gate: profile total unchanged; reverted.
- None of these are enabled by default; exact default outputs byte-identical.

## Final benchmarks on binary `aab05988...`

- Final A/B/C 3 alternating pairs (`final_abc/results.json`):
  A median **4338.90** tok/s /5.598 s, B **4640.20** /5.234 s,
  C **4794.59** /5.066 s. Strict 9/9 `34236`; output SHA-256 identical to
  frozen Phase8 A/B/C. Transitions212.5/213.1/212.8 ms.
- Final C vs F 3 pairs (`final_cf/results.json`): C4791.24 /5.069 s,
  F **4938.50** /4.918 s (range4936.90-4938.96), transition212.2 ms.
  F crosses4610 primary and4800-5000 strong internal target; stretch5500
  and <4.5 s unmet. F is approximate, opt-in, not default.
- Final profile F (`phase9_final_fast_c8192`): window5341.8 ms vs6006.8;
  GPU busy3686.1/3703.2 ms; categories dense_q4 2013.1, w2 947.2, gdp945.9,
  w1 705.3, norm660.9, hipblas587.5, indexer542.1, attention495.5,
  topk75.4, routing294.6 ms.
- Raw decode final C (3 pairs): raw64 **180.23**, raw256 **180.38**,
  raw1024 **179.31** tok/s (ranges179.96-180.27/180.34-180.85/179.23-179.34).
  A raw256/1024 170.25/168.86; B170.14/168.71 (1 pair). Target185+ unmet.
- Longctx F gen96: rc0 strict `34236`, prefill4.917 s/4939.77 tok/s,
  transition212.945 ms, CLI41/42 tok~0.511 s incl transition; steady estimate
  ~141 tok/s (short sample; target160-175 not demonstrated).
- Final profile/minimal RSS6.34GiB; raw zero stats: q8 90.863% exact zeros /
  13.273% all-zero32 blocks, exact-BF16col91.174%/14.236%; exact col with
  stats170.41->157.95 tok/s relative (~7.3% penalty).

## Final validation

- CTest **12/12 passed** (`results-opt/phase9/ctest_final.log`), including
  new `nc_topk_test`, `nc_sparse_attention_test`, `nc_w2_col_test`.
- Exact teacher-forced 890 positions vs frozen Phase8 (`numerics_exact.json`):
  top-1/5/10 **100%**, all KL/abs/CE/perplexity deltas **0.0**.
- Combined F 890 positions (`numerics_fast_experimental.json`): top-1
  **99.4382%**, top-5 0.8854, top-10 0.8807, KL A->B mean0.003145/p95
  0.01513/p99 0.06117/max0.40718, B->A mean0.003179/max0.39064, sym mean
  0.006324/max0.79782, mean abs0.2615/max9.993, CE+0.004241,
  perplexity1.42624->1.43231(+0.00606); first top-1 divergence structured
  pos349.
- W2 exact BF16 column bitwise identical; W2 layout roundtrip + prefill
  bitwise PASS; zero activation exact zero.
- Final staged retrieval (F, 12 cases, gen256, chunk8192): **12/12 strict
  final exact**, completed/reasoning100%, truncated0, invalid0, empty0,
  timeouts0, prompt_echo1/12 (russian final exact); Hamburg24287 4940.93
  tok/s. Full 10-family x lengths x placements matrix not run (partial).
- Hardware snapshot `final_hardware_state.txt`: disk242GiB free, RAM117GiB
  available, both GPUs enumerated, idle30-48 edge/35-66 junction C, no
  compute/listening services; journal since00:15Z zero GPUVM/fault/reset/
  timeout/AER. Monitor during raw runs: use<=99%, power<=246/261W, edge max
  36/55C, junction max50/71C. No GPU incident in Phase 9.

## Remaining Phase 10 work

Full 8K/16K/24K/32K teacher-forced checkpoints, comprehensive retrieval
matrix, dedicated client-observed TTFT + per-step p50/p95/p99 timer, matched
Krater six-task/user-facing run, raw decode >=185 tok/s, phase transition
<200 ms, GDP/W2-prefill/attention/indexer deeper redesigns, per-layer/expert
zero-block histograms. See PHASE9.md sections 17/21 and PHASE9_BENCHMARKS.md.
