# Phase 5 — real long-prompt profile (Hamburg 24,287 tokens)

Captured on `decode@192.168.178.65` after the GPU0 PCIe recovery, with ROCm
`/opt/rocm/core-10.2`, both RX 7900 XTX visible (TP2/EP2), BF16 KV, MTP/graphs
off, release candidate `build-nemochonk-phase-compact/strata-nemochonk-pr`.
Artifacts are under
`build-nemochonk-phase-compact/results-opt/phase5/profiles/` on the server:
`trace_kernel_trace.csv`, `trace_memory_copy_trace.csv`, `summary.json`,
`summary.txt`, `command.json`. Traces are bounded (~11–45 MB each; disk was
monitored, 8.1 GB free before capture).

Commands:
`python tools/phase5/profile_long_prompt.py hamburg --config {original|fastest|chunk16384}`
and `... synthetic28650 --config chunk16384`, wrapped by `rocprofv3 --kernel-trace
--memory-copy-trace --output-format csv`. Each trace is an isolated CLI process
with `--gen 2` for Hamburg (prefill plus two decode steps, enough to execute the
phase transition) and `--bench --pp 28650 --tg 0` for the synthetic prompt.
The profile window is from the first embedding kernel through the final argmax;
the tiny decode tail is included and reported separately below. Profiling
inflates wall time (profiled 8.745 s versus unprofiled 7.984 s for the same
chunk4096/spill40/stage12 configuration), so attribution uses trace durations
and wall-clock claims use unprofiled alternating runs.

## Trace windows and GPU activity

| Run | Config | Window ms | GPU0 kernel union ms (busy %) | GPU1 kernel union ms (busy %) | Raw kernel sum GPU0/GPU1 ms |
|---|---|---:|---:|---:|---:|
| Hamburg original | chunk512 spill16 stage10, phase off | 10,572.0 | 7,733.3 (73.1%) | 7,841.5 (74.2%) | 7,769.5 / 7,875.2 |
| Hamburg fastest baseline | chunk4096 spill40 stage12, phase on | 8,745.0 | 5,410.5 (61.9%) | 5,418.0 (62.0%) | 5,431.2 / 5,419.5 |
| Hamburg chunk16384 | chunk16384 spill72 stage16, phase on | 9,500.0 | 5,422.3 (57.1%) | 5,621.5 (59.2%) | 5,427.2 / 5,622.9 |
| Synthetic 28,650 | chunk16384 spill72 stage16, phase on | 10,583.1 | 6,454.2 (61.0%) | 6,756.3 (63.8%) | 6,457.7 / 6,756.3 |

Same-agent multi-stream kernel overlap is <37 ms (0.3–0.7% of raw sum), so
per-agent kernel sums are a useful critical-path denominator. Kernel-only idle
gaps are 2.8 s (original) to 4.1 s (fastest/chunk16384) but include copy-engine
activity and profiler/launch inflation; the copy table below separates the
measured copy engine time from the residual idle.

## Kernel categories (both GPUs, raw-sum ms and share)

The two GPUs mostly run the same TP stages concurrently; per-agent values are
in each `summary.json`. Categories are exclusive kernel sums, not additive wall
cost across overlapping streams/agents.

| Category | Original ms (share) | Fastest ms (share) | chunk16384 ms (share) | Synthetic28K ms (share) |
|---|---:|---:|---:|---:|
| Expert W2 WMMA | 3,291.6 (21.0%) | 1,232.1 (11.4%) | 1,013.7 (9.2%) | 1,151.2 (8.7%) |
| GDP recurrence/conv/WY/scan | 3,182.5 (20.3%) | 1,061.8 (9.8%) | 1,046.7 (9.5%) | 1,238.4 (9.4%) |
| Dense Q4 WMMA | 2,912.7 (18.6%) | 2,487.4 (22.9%) | 2,732.1 (24.7%) | 3,201.4 (24.2%) |
| Expert W1 WMMA | 1,795.9 (11.5%) | 1,048.7 (9.7%) | 1,161.2 (10.5%) | 1,345.3 (10.2%) |
| Sparse attention | 1,410.8 (9.0%) | 1,268.1 (11.7%) | 1,283.2 (11.6%) | 1,509.8 (11.4%) |
| Sparse indexer scores | 1,042.5 (6.7%) | 1,072.8 (9.9%) | 1,094.5 (9.9%) | 1,522.0 (11.5%) |
| Dense BF16 hipblas GEMMs | — | 630.4 (5.8%) | 614.7 (5.6%) | 725.5 (5.5%) |
| Norm / wide read/write | 408.7 (2.6%) | 655.1 (6.0%) | 652.8 (5.9%) | 763.7 (5.8%) |
| Sparse index top-k | 458.8 (2.9%) | 496.1 (4.6%) | 505.0 (4.6%) | 656.4 (4.9%) |
| Sparse index sort | 441.7 (2.8%) | 494.2 (4.6%) | 504.7 (4.6%) | 602.1 (4.5%) |
| All-reduce kernels | 148.6 (0.9%) | 67.9 (0.6%) | 60.4 (0.5%) | 70.8 (0.5%) |
| Dense S8K activation/quant | 138.6 (0.9%) | 64.6 (0.6%) | 87.7 (0.8%) | 108.4 (0.8%) |
| Elementwise/misc | 85.5 (0.5%) | 93.6 (0.9%) | 108.6 (1.0%) | 124.4 (0.9%) |
| Router top-k | 63.1 (0.4%) | 49.2 (0.5%) | 54.2 (0.5%) | 63.6 (0.5%) |
| Expert W2 partial reduce | 40.3 (0.3%) | 64.3 (0.6%) | 80.4 (0.8%) | 87.5 (0.7%) |
| Relu2 standalone | 23.1 (0.1%) | 18.3 (0.2%) | 20.3 (0.2%) | 24.1 (0.2%) |

Total raw kernel sums include profiler-inflated kernel durations. The dominant
real long-context costs at the fastest baseline are therefore dense Q4 WMMA
(1.23 s per GPU), sparse attention (0.63 s per GPU), expert W2+W1 (~1.12 s per
GPU), GDP (~0.53 s per GPU), and the sparse index triplet (scores+top-k+sort
~1.04 s per GPU). Original chunk512 paid roughly 2.5 s extra per GPU across
expert W-loop and GDP categories because it executed many small chunk launches
(7,206 W1/W2 calls versus 2,094 at chunk4096).

## Actual tensor shapes, calls and per-invocation time (fastest trace)

Representative launch metadata from the trace CSV (demangled):
`k_q4_prefill_wmma_lds<bf16, 2>`: 1,248 calls/GPU, 12,800 B LDS, grid
18,560×128, 0.961 ms avg GPU0 / 0.979 ms GPU1; `k_mxfp4_w2_wmma_warp_private<8>`:
1,046 calls/GPU, LDS 26,112 B, 0.566–0.611 ms avg; `k_mxfp4_wmma_grouped<8,true>`:
1,046 calls/GPU, LDS 25,600 B, 0.493–0.509 ms avg; `k_mqa_attn_mqa_nh`: 56
calls/GPU, 11.33 ms avg; `k_dsa_indexer_scores_vec`: 6,080 calls/GPU, 88 µs;
`k_dsa_radix_topk`: 6,072 calls/GPU, ~41 µs; `k_dsa_sort_topk_asc`: 6,080
calls/GPU, ~41 µs; `k_gdp_wy_seq2`: 384 calls/GPU, ~0.62 ms; `k_gdp_wy_factor`:
384 calls/GPU, ~0.56 ms; `Cijk_*` MFMA GEMMs: 384 calls/GPU, 0.38–0.45 ms.
NemoChonk expert shapes are L=768, I=4096, 512 routed experts, top-k 8,
28 MoE layers; the retained group counts at chunk4096 are up to 128 tasks per
group, and W1/W2 use 1,046 launches per GPU per request. W1/W2 throughput on
the trace window is not comparable to the isolated microbenchmark because each
launch is one expert group and includes H2D-exposed waits.

## Copy engine and idle separation

Copy intervals where a GPU is source or destination were unioned per agent
(D2D is counted on both endpoint GPUs; durations are not summed as wall cost):

| Run | H2D ms GPU0/GPU1 | D2D ms direction1/direction2 | Copy union ms/agent | Exposed copy outside kernel ms/agent | Residual idle ms/agent (%) |
|---|---:|---:|---:|---:|---:|
| Original | 1,107 / 1,057 | 1,515 / 1,525 | 2,648 / 2,587 | 1,259 / 1,307 | 1,580 / 1,424 (14.9/13.5%) |
| Fastest | 742 / 739 | 1,488 / 1,554 | 2,285 / 2,286 | 1,447 / 1,970 | 1,888 / 1,357 (21.6/15.5%) |
| chunk16384 | 647 / 676 | 1,598 / 1,632 | 2,277 / 2,303 | 2,013 / 2,136 | 2,065 / 1,742 (21.7/18.3%) |
| Synthetic28K | 364 / 404 | 1,868 / 1,939 | 2,299 / 2,337 | 2,074 / 2,180 | 2,055 / 1,647 (19.4/15.6%) |

Copy engine activity is substantial: H2D expert staging plus TP all-reduce D2D
copies dominate the measured copy intervals. In the fastest trace, copy work
overlaps kernels for ~0.84 s (GPU0) and ~0.32 s (GPU1), but 1.45–1.97 s is
exposed outside compute kernels; the remaining residual idle is ~1.36–1.89 s
per agent after accounting for both kernels and copies, partly profiler/host
launch overhead. Per-request expert H2D bytes observed by the engine spill
stats are also large (e.g. chunk8192/spill46 request ~21.9 GiB total over both
ranks; original chunk512 ~54.9 GiB H2D including decode), confirming that
reducing spill-required cold expert reloads is a first-order long-prompt lever.

CPU-side bucket construction/sorting/routing planning is on the host and is
not a separate GPU kernel in the trace; its cost manifests in the residual
gaps (plus `k_tp_spill_*` planning/runtime memops where present). A dedicated
host timer around bucket construction/grouping/prefetch submission is the next
instrumentation step; it is not claimed as separately measured here.

## Time budget and path to 5.3 s

At the fastest unprofiled baseline, 24,287 tokens take 7.984 s (3,042 tok/s,
`chunk4096 spill40 stage12`), versus the historical 2444 tok/s chunk512 result
and 9.883 s frozen-original rerun. The profiled fastest window is 8.745 s.
Per-GPU critical-path categories sum to ~5.41 s of kernel busy, with 1.45–1.97 s
exposed copy and ~1.36–1.89 s residual/profiler/host gap. Consequently:

- Even an *infinite-speed* expert W1+W2 kernel only removes ~1.12 s per GPU from
  8.745 s (ceiling ~7.6 s). The measured tile128 FP16 path (mode 3, BF16
  intermediate) improves real Hamburg prefill 7.443 s = 3,263 tok/s (+7.3%
  over 3,042), consistent with a ~0.5 s kernel+overhead win and far from 5.3 s.
- To approach 5.3 s, work must reduce dense Q4 WMMA (~1.23 s/GPU), sparse
  indexer scores+top-k+sort (~1.04 s/GPU), sparse attention (~0.63 s/GPU),
  GDP (~0.53 s/GPU), and exposed H2D/D2D copy plus host launch gaps. The
  realistic next-phase ceiling from removing only expert kernels is ~6.5–7.0 s;
  ~5.3 s requires cross-component changes (dense FP16/tile work, sparse indexer
  fusion/sort reduction, copy overlap, fewer host synchronizations).
- Tile128 shape dispatch is justified by measured microbenchmark group sizes:
  at 128-token groups FP16 tile128 delivers ~75–77 TFLOPS useful on W1/W2
  versus ~43–47 TFLOPS BF16 reference, while at 4–32 token groups it loses to
  tile64/reference because of 16-row padding and warp underutilization. The
  engine therefore keeps the BF16 reference for small groups/ranks below the
  configurable threshold (`STRATA_NC_MOE_TILE128_MIN_COUNT`, default 64).

## Profile limitations

- Traces include two greedy decode tokens for phase-transition coverage; their
  cost is below ~0.5 s total and is not attributed to prefill categories.
- Copy-trace timestamps are SM clock-domain values; per-agent copy sums include
  both endpoints of D2D transfers, while exposed/union numbers are per endpoint.
- `rocprofv3` adds serialization/launch perturbation; wall-throughput claims in
  `PHASE5.md` use unprofiled isolated CLI runs.
- The historical frozen Phase 4 binary had a real `warp-private` W2 OOB bug for
  MT>1; profiles above use the fixed BF16 reference default in the Phase 5
  candidate so that the baseline profile reflects a valid engine, not the old
  invalid long-chunk path. The original chunk512 run is included for comparison.
