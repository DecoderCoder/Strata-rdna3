# Phase 10 KV cache comparison: BF16 vs Q8_0

Hardware: 2x RX 7900 XTX 24 GiB, gfx1100, TP2/EP2, ROCm 10.2, NemoChonk
Nano MXFP4_MOE, MTP off. DSA layers: 8, MQA head_dim256, indexer dimension128,
sparse top-k2048. KV format is independent from expert activation quantization
and weight quantization; comparisons below use identical profile/flags except
`--kv`.

## 1. Allocation verification

Per GPU K/V bytes = `num_dsa_layers * max_ctx * 2 (K,V) * row_bytes`.
Q8_0 row = 8 blocks x (FP16 scale +32 int8) =8*34=272 B; BF16 row=256*2=512 B.

| Context | BF16 per GPU | Q8_0 per GPU | Saving |
|---:|---:|---:|---:|
| 32K (32768) | **256.0 MiB** | **136.0 MiB** | 120.0 MiB |
| 64K (65536) | 512.0 MiB | 272.0 MiB | 240.0 MiB |
| 128K (131072) | 1024.0 MiB | 544.0 MiB | 480.0 MiB |

These match the prompt's expected calculations and the engine's actual load
accounting: BF16 chunk8192 ctx32K  `kv+scratch=2.62 GiB/GPU` after Phase10
scratch reduction; Q8_0 same geometry `2.52 GiB/GPU` (logged two-decimal
difference 0.10 GiB; expected KV-only saving 120 MiB). Indexer BF16 key cache
(64 MiB/GPU at32K) is **separate** and unchanged by `--kv`; indexer INT8
experiments are separate and not enabled in profiles A/C.

## 2. Attention paths and implementation status

- BF16 scalar (`profile A`, and scalar reference): `k_mqa_attn_mqa_nh<BF16>`
  decode/split and `k_mqa_attn_split<BF16>` fallback. Exact quality profile.
- BF16 WMMA (`profile C`): `k_mqa_attn_wmma_bf16<PAIRS=2,HILO=true,Q8=false>`
  for T>=16 native gfx1100; hi+lo residual; decode T=1 uses scalar split
  `k_mqa_attn_mqa_nh` with BF16. WMMA full path is approximate relative to
  scalar reference (documented Phase7-9 KL/top1).
- Q8_0 scalar (`--kv q8_0` default): `k_mqa_attn_mqa_nh<Q8_0>` for T=1 and
  T>=16 when WMMA Q8 disabled; `k_mqa_attn_split<Q8_0>` fallback. Vector
  uint4 staging of 272B rows to shared, on-the-fly per-block scale/int8
  unpack in registers. Decode uses 32 splits for T=1 long state.
- Q8_0 WMMA prototype (opt-in `STRATA_NC_ATTN_WMMA_Q8=1`):
  `k_mqa_attn_wmma_bf16<...,Q8=true>` loads 272B Q8 rows, unpacks local
  8-value slices via `nc_q8x8_to_bf16_u4` into BF16 WMMA operands; no second
  complete BF16 KV cache is allocated. Correctness matches scalar Q8 closely
  (max abs0.000488, mean1.857e-5, nondeterminism0 on sparse32 test), but
  **performance is worse**: isolated T64/topk2048 single GPU scalar BF16
  1.009 ms, WMMA BF16 0.217 ms, scalar Q8 1.101 ms, WMMA Q8 1.507 ms.
  Therefore production dispatch keeps Q8 on the faster scalar path; the WMMA
  kernel remains opt-in for future conversion optimization. Do not claim
  Q8 WMMA speedup.
- Q4_0 optional: existing scalar support remains (`--kv q4_0`, row144 B) but
  was not promoted or quality-validated in Phase10.

## 3. Full-model performance (measured)

Final 3-pair alternating medians, Hamburg 24,287 high reasoning gen256
chunk8192/spill46/stage16 ctx32K, strict final34236 on all12 runs:

| Metric | A BF16 | A Q8_0 | C BF16 | C Q8_0 |
|---|---:|---:|---:|---:|
| Internal prefill tok/s | **4336.90** | 3670.71 | **4793.13** | 3759.81 |
| Internal prefill s | 5.600 | 6.616 | 5.067 | 6.460 |
| Phase transition ms | 110.195 | 114.128 | 111.115 | 113.291 |
| Steady tok/s median (mean over steps) | 132.89 | 132.98 | 136.24 | 138.77 |
| ITL p50 ms | 7.278 | 7.272 | 6.915 | 6.988 |
| ITL p95 ms | 7.762 | 7.666 | 7.362 | 7.263 |
| ITL p99 ms | 10.961 | 11.958 | 14.759 | 11.636 |
| Load kv+scratch GiB/GPU | 2.62 | 2.52 | 2.62 | 2.52 |

Q8 prefill penalty is ~15% in A and ~21.6% in C (Q8 uses scalar attention
instead of the BF16 WMMA prefill path; the isolated Q8 WMMA prototype was
slower). Decode per-step p50 is ~equal (~1% slower Q8); mean steady rate is
affected by one BF16 scheduling outlier (p99 14.8ms), so p50 is more reliable.
No claim of Q8 prefill parity is made.

## 4. Numerical quality: Q8 vs BF16 under identical C settings

Long-context teacher-forced checkpoints (8K/16K/24K/32K, chunk4096,
phase-resident spill40/stage12, ctx32768, 89 positions total), Phase10 C
BF16 vs C Q8_0 (all IDs identical):
- top-1 agreement **100%** (89/89), top-5 overlap mean 0.8989, top-10 0.8955.
- KL BF16->Q8 mean **0.002842**, p95 0.005910, p99 0.072455, max0.130713.
- KL Q8->BF16 mean **0.002548**, max0.089550.
- symmetric KL mean0.005390, p95 0.010231, p99 0.144424, max0.220264.
- mean abs logit diff0.3047, p95 abs0.9127, max7.745.
- CE delta +0.001604; perplexity2.21684 ->2.22039 (+0.00356).
Q8 is an approximate cache format; it is close but not the exact reference.
Exact quality profile A keeps BF16. More retrieval correctness (strict final
answers) for Q8 is recorded in `PHASE10_BENCHMARKS.md`.

## 5. Recommendation

- **32K and below, VRAM fits:** BF16 is preferred for both A and C. It is
  the exact reference for A and avoids the ~27% prefill penalty on C.
- **Need memory headroom / 64K practical use:** Q8_0 is the recommended
  memory-saving option (saves 120 MiB at32K and 240 MiB at64K per GPU) with
  ~equal decode and documented small KL/perplexity delta. On this engine it
  still incurs scalar-attention prefill cost; wait for a faster Q8 attention
  path before making it the headline performance default.
- **128K:** only worth considering with Q8_0 and smaller chunk/host-backed
  policy; feasibility is bounded by actual load/retrieval tests in
  `PHASE10_BENCHMARKS.md`, not by allocation arithmetic alone.
- Keep Q8_0 independent of indexer INT8, expert activation Q8, and W2 layout
  choices; all can be selected separately.
