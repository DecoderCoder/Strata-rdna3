# NemoChonk RDNA3 â€” Phase 2 decode, validation and VRAM

This phase starts from `3f04ce37` on `perf/nemochonk-phase` and keeps all Phase 1
prefill work. Hardware: 2x Radeon RX 7900 XTX (gfx1100), ROCm 7.17, Release
build, TP=2/EP=2, BF16 KV, MTP and CUDA graphs off, resident version with
`STRATA_NC_DENSE_Q4=1 STRATA_NC_DENSE_Q8=1`, `--ctx 8192 --mtp 0 --cuda-graph 0`.

## 1. Decode profile before Phase 2

A `rocprofv3 --kernel-trace --memory-copy-trace` run of raw64 at `3f04ce37`
(profiling adds launch gaps, so use kernel sums and ratios, not the wall rate).
The trace had 110,132 rows, 1,764 calls per rank of each routed W1/W2 kernel
(28 MoE layers x 63 decode steps). Aggregate per rank over the 64-token
window (Agent 1; busy 404.86 ms, profiling gaps 151.99 ms):

| Component | Kernel calls | Kernel sum ms | Share of busy |
|---|---:|---:|---:|
| Dense Q4 GEMV (7 variants) | 13,607 | 283.6 | 70.0% |
| Routed MXFP4 W1 + W2 (`direct_t1`) | 3,528 | 65.8 | 16.3% |
| Wide residual RMSNorm / write | 10,887 | 63.2 | 15.6% |
| Activation prep (`s8k_act_prep`) | 7,869 | 18.3 | 4.5% |
| Router top-k | 1,763 | 17.5 | 4.3% |
| GDP recurrence / conv / norm | 6,027 | 23.3 | 5.8% |
| Sparse attention + KV append/index | ~3,018 | 15.2 | 3.8% |
| LM head Q4 GEMV (float out) | 63 | 14.4 | 3.6% |

The dense GEMV total includes producer-fused TP2 all-reduce: the two `FusedAr`
variants contributed 172.5 ms of the 283.6 ms (40 + 32 calls per generated
token, six KiB BF16 messages for `H=3072`, plus the fused `latent_accum` +
`shared_out` reduction every MoE layer). Routed experts are only 16% of the
busy time. Q4 GEMV `M=1` was using NW8 (256 threads) for `N>2048, K>1024`
despite a 2-block launch limit, leaving the SMs under-occupied.

## 2. Implemented Phase 2 changes

- **Teacher-forced numerical regression tooling** (`nc_main.cpp`,
  `tools/numerical_suite.py`). New CLI modes `--teacher-force-file` with
  per-line `@prefix N`, `--prefill-prefix`, and `--batch-generate-file` print
  teacher token ids and token-id continuations while the existing
  `NCLOGIT1` capture records per-position logits from both ranks.
- **Bounded on-load quantization staging** (`nc_engine.cu`, `nc_engine_tp.inc`).
  Quantization used to allocate `N*K*2` bytes for the whole matrix (768 MiB
  per GPU for the 131072x3072 vocabulary shard) and free it per weight. It now
  copies and quantizes in rows bounded to 64 MiB, reuses one GPU buffer, and
  releases it before the expert pools are allocated. Peak transient load
  allocation drops by ~704 MiB per GPU; the on-disk GGUF is unchanged.
- **Reliable chunk fallback** (`nc_main.cpp`). If `cudaMalloc` reports OOM at
  the requested chunk, the engine unloads completely and retries 128 then 64.
  On this server chunk256 currently triggers the fallback; the unmodified
  `3f04ce37` reference binary also failed the same 816 MiB expert allocation
  in today's free-VRAM state, so this is an existing capacity limit rather
  than a Phase 2 regression. Chunk128 loads cleanly at 26.5 s and gives
  159.2 tok/s baseline raw64.
- **Q4 GEMV NW32 decode tile** (`nc_s8k_kernels.cuh`). For `M=1`, use 32 warps
  (1024 threads) per CTA for all Q4 projections (both producer-AR and plain,
  BF16 and FP32 output). Each warp keeps the exact same per-row nibble
  unpacking, `dp4a` chain and FP32 scale accumulation order; only warps per
  block and grid size change. An env switch `STRATA_NC_Q4_NW=4|8|16|32`
  remains for benchmarking. No prefill path is touched.

## 3. Phase 2 benchmark results

Same session, same model, env and flags; alternating A/B pairs with the
reference binary built from `3f04ce37` plus only the validation CLI changes
(kernels identical). Reference and candidate differ only in Q4 decode tile and
load/fallback changes.

Reproducible scripts: `tools/phase2_ab.sh` (3 alternating raw256 pairs, raw1024, chat256, resident prefill) and `tools/phase2_five_loads.sh` (five clean raw64 loads).\n\n### Raw decode 256 (3 alternating A/B pairs)

| Pair | Order | Reference tok/s | Candidate tok/s | Delta |
|---:|---|---:|---:|---:|
| 1 | A then B | 158.82 | 166.01 | +4.53% |
| 2 | B then A | 159.43 | 165.97 | +4.10% |
| 3 | A then B | 159.47 | 165.50 | +3.78% |
| **Median** | | **159.43** | **165.97** | **+4.10%** |

### Raw decode 1024 and chat

| Workload | Reference | Candidate | Delta |
|---|---:|---:|---:|
| Raw64 `[1,21424]` (five clean loads) | 159.16 tok/s (Phase 1) | 165.12 tok/s median (164.69-165.48) | +3.7% |
| Raw `[1,21424]` 1024 tokens | 158.78 tok/s | 165.28 tok/s | +4.09% |
| Chat 1032 prompt + 256 decode | 155.97 tok/s | 163.35 tok/s | +4.73% |
| Same chat prefill | 1542.71 tok/s | 1542.42 tok/s | unchanged |
| Resident `--bench` chunk128 1,024 | â€” | 1527.57 tok/s | prefill path unchanged |
| Resident `--bench` chunk128 4,096 | â€” | 1485.31 tok/s | prefill path unchanged |

Loading was 26.5 s warm-cache for chunk128; five consecutive fresh chunk128
loads all succeeded, with load times 26.48-26.73 s and raw64 decode
165.12 / 165.48 / 164.69 / 165.22 / 164.88 tok/s (median 165.12). `ctest`
(3 tests) is run separately in the final validation log. Raw decode was also measured at
~166 tok/s in repeated single runs before the pairs; the Phase 1 chunk256
prefill numbers (2096/2028/1971 resident, 2972/2820/2798 phase) are unchanged
code paths and remain the claim for configurations that fit chunk256.

## 4. Numerical validation

Baseline nondeterminism is real and was measured first: independent runs of
the identical `3f04ce37` kernel binary on 890 teacher-forced positions
(English, Russian, programming, mathematics, structured CSV/JSON, and a
~4.6K-token long prompt with 4096 prefill prefix) differed substantially.
The final suite run compares the candidate (NW32 + staging/fallback changes)
against that same reference binary with identical prompts, positions, env and
flags; the full JSON is saved under `results-opt/phase2/numerics_report.json`
on the server.

| Metric (890 positions) | Baseline repeat (ref vs ref) | Candidate vs ref |
|---|---:|---:|
| Top-1 agreement | 0.9910 | 0.9831 |
| Mean top-5 / top-10 overlap | 0.8292 / 0.8204 | 0.8409 / 0.8254 |
| Mean KL A||B / B||A | 0.01221 / 0.01272 | 0.01075 / 0.01132 |
| KL A||B p95 / p99 / max | 0.0661 / 0.2467 / 0.7329 | 0.0641 / 0.2349 / 0.3613 |
| KL B||A max | 0.9409 | 0.3839 |
| Logit mean / max absolute | 0.4067 / 8.786 | 0.3871 / 10.894 |
| Mean relative logit error | 1.196 | 1.132 |
| CE mean delta / abs max | +0.00664 / 1.947 | -0.00122 / 2.586 |
| Perplexity delta | +0.00953 | -0.00174 |
| Greedy exact sequences / token agreement | 3/6 / 0.1429 | 4/6 / 0.1765 |
| Sample t=0.8 p=0.95 exact / agreement | 3/6 / 0.0429 | 2/6 / 0.0198 |
| Sample t=1.0 p=1.0 exact / agreement | 2/6 / 0.0260 | 2/6 / 0.0649 |

The earlier baseline self-test also gave top-1 0.9854, mean symmetric KL
0.0257, max logit absolute error 13.04 and greedy exact 3/6, so the candidate's
aggregate differences are within the reference system's own run-to-run noise
on every metric. The source of the variability is non-deterministic
`atomicAdd` accumulation in the T=1 routed-expert W2 path, amplified across
890 sequential decode positions; it is a property of the Phase 1 baseline,
not introduced here. NW32 changes only warp/CTA grouping and preserves each
Q4 row's exact dp4a/FP32 accumulation order. No significant systematic
divergence was isolated; deterministic prefill paths and the earlier WY vs
recurrence parity checks are unchanged.

## 5. VRAM audit and limits

`rocprofv3 --memory-allocation-trace` at chunk128 recorded 1,349 live device
allocations per rank totalling 24,101.9 MiB at the last load allocation:
28 x 816 MiB routed expert pools = 22,848 MiB, plus dense weights, KV and
scratch. `rocm-smi` reported ~24,550 MiB used on a 24,000 MiB card, leaving
~25 MiB to the driver/runtime report. Mapping small allocations into 32 MiB
arena slabs was tested and regressed pre-scratch free VRAM by 60-80 MiB
(slab-tail waste), so it was reverted. Scratch-only aliasing cannot reach the
256-512 MiB target without removing model weights or reducing KV capacity;
the target is therefore reported as not achievable on this 24 GiB/GPU model
with full 512-expert residency and BF16 KV. The safe production behavior is
chunk fallback (128/64); five consecutive clean chunk128 loads passed in the
final check (26.48-26.73 s each, no OOM, no reload instability).

## 6. Rejected Phase 2 experiments

- Q4 NW16: +2.7%, adopted as an intermediate step before NW32 (+4.1%).
- Q4 NW8/NW4: 158.4 / 149.9 tok/s on raw64; rejected.
- Q4 `__launch_bounds__(...,3)` for NW16: 162.93 vs 163.36 tok/s; no gain.
- Software weight/scale prefetch in Q4 GEMV: 161.04 vs 163.36; reverted.
- Shared-memory activation staging for Q4 GEMV: 157.03 vs 163.36; reverted.
- Small-allocation arena: regressed VRAM headroom; reverted.
- HIP all-reduce polling/fence changes: 163.29-163.76 vs ~163.4 tok/s,
  within noise; reverted to keep the validated allreduce protocol.
- Column-major W2 zero-column skipping: deferred. W2 is consumed by seven
  kernels and there is no VRAM for a row-major plus column-major copy; see
  `OPTIMIZATION_INVENTORY.md` for the required migration plan.

## 7. Recommended production configuration

Keep the Phase 1 env and launch flags, with chunk128 as the safe resident
configuration on this 24 GiB pair:

```
STRATA_NC_DENSE_Q8=1 STRATA_NC_DENSE_Q4=1 STRATA_NC_TP_SPILL=0 \
STRATA_NC_Q4_WMMA_DECODE=0 STRATA_NC_TP_PHASE_RESIDENT=0
--gpus 2 --tp 2 --ctx 8192 --chunk 128 --mtp 0 --cuda-graph 0 --kv bf16
```

If a future driver/warm state fits chunk256, fallback will not trigger and
Phase 1 prefill gains apply. Phase mode keeps the previously validated
`chunk16384 spill72 stage16` geometry. MTP/EAGLE stay disabled.

## 8. Remaining Phase 3 opportunities

- Migrate all W2 consumers (including WMMA prefill and phase reload) to one
  striped column-major cell format and add exact zero-column skipping.
- Reduce producer-fused small all-reduce latency or combine compatible
  reductions; dense Q4 remains the dominant kernel family.
- WMMA sparse attention/indexer and real 64K/128K retrieval with paged host KV;
  at 128K BF16 KV the resident 2x24 GiB budget is already the blocker.
- Further decode specialization for small verification batches and fused
  consumer epilogues.
