# NemoChonk RDNA3 — Phase 4 prefill bottleneck analysis

All numbers in this file are local measurements on the server unless explicitly
marked PUBLISHED (Krater author figure). Trace artifacts are under
`build-nemochonk-phase-compact/results-opt/phase4/` on the server; the analysis
script used for these tables is retained as `tools/analyze_prefill_profile.py`.

## Measurement setup

- 2x Radeon RX 7900 XTX (gfx1100, 96 CU each), 24 GiB each, Linux, ROCm runtime
  `/opt/rocm/core-10.2`, Release build, TP=2 / EP=2, BF16 KV, MTP off, graphs off.
- Host: AMD Ryzen Threadripper 3970X 32 cores, 125 GiB RAM, one NUMA node.
- Model: `NemoChonk-Nano-95B-A7B-Preview-Uncensored-GGUF/MXFP4_MOE`; engine log:
  40 blocks = 32 GDP, 8 DSA, 28 MoE, 4 Dense, H=3072, local 12 GDP heads,
  512 routed experts of 3,188,736 B each, expert latent 768, intermediate 4096.
- Resident chunk 256 prefill, `--bench --pp 1024 --tg 0 --repeats 1`. The model is
  loaded before the measured window; load-time quantisation kernels are excluded.
- Reference binary `results-opt/phase4/ref-2744be6a` SHA-256
  `e44604d87efcf5ae3a1fd932854cecce4b5df9e8d6e69c203bcfa20e063cf6da`.
- Traces: `rocprofv3 --kernel-trace --memory-copy-trace --output-format csv`.
  The profiled 1K run took 2021.19 tok/s on the reference (unprofiled same-session
  baseline 2077.71 tok/s) and 2399.03 tok/s on the final configuration
  (unprofiled final median 2506.21 tok/s). Use trace shares for attribution and
  unprofiled alternating runs for wall-clock claims.

## Baseline critical path: 1K prompt, 4 chunks of 256 tokens

Window = first `k_embed_to_wide_streams` through final argmax, 503.25 ms
(profiled). Raw kernel sums are not wall times: the two GPUs mostly run the same
TP stages concurrently and within a GPU almost no kernels overlap.

| Quantity | Agent 1 / GPU 0 | Agent 2 / GPU 1 |
|---|---:|---:|
| Kernel rows in window | 10,172 | 9,906 |
| Raw kernel sum | 418.05 ms | 416.36 ms |
| Union busy | 416.24 ms | 414.53 ms |
| Same-agent multi-stream overlap | 1.80 ms | 1.83 ms |
| Idle / non-kernel gap | 87.00 ms | 88.72 ms |
| Busy fraction of profiled window | 82.71% | 82.37% |

The 87-89 ms non-kernel time includes DMA copies, launch spacing, host dispatch,
and profiler inflation. It is not all CPU overhead. Inference from the baseline:
the KV trace also shows 576 large device-to-device copies (288 per direction)
whose durations are another manifestation of inter-GPU traffic, partly inside
these gaps. A kernel-only union therefore understates useful device work.

### Baseline kernel categories (sum of both agents)

| Category | Sum ms | Calls | Share of raw kernel sum | Agent 1 / Agent 2 ms |
|---|---:|---:|---:|---:|
| Routed expert W2 (`k_mxfp4_wmma_grouped<1,false>`) | 352.76 | 224 | 42.3% | 179.19 / 173.57 |
| Dense Q4 WMMA BF16 + FP32 | 151.51 | 1,824 | 18.2% | 74.78 / 76.73 |
| GDP recurrence / conv / norm / WY | 131.84 | 1,024 | 15.8% | 65.14 / 66.70 |
| Routed expert W1 (`k_mxfp4_wmma_grouped<1,true>`) | 110.88 | 224 | 13.3% | 55.46 / 55.43 |
| Runtime memory ops (`__amd_rocclr_copyBuffer/fill`) | 25.82 | 1,574 | 3.1% | 12.96 / 12.86 |
| Wide residual norm/write | 20.27 | 1,672 | 2.4% | 10.01 / 10.26 |
| Sparse attention BF16, 8 local heads | 18.14 | 64 | 2.2% | 9.02 / 9.12 |
| All-reduce add kernels | 9.05 | 800 | 1.1% | 4.49 / 4.56 |
| S8K activation prep (mostly Q4 input images) | 4.46 | 1,824 | 0.5% | 2.20 / 2.26 |
| Elementwise/split/rmsnorm/misc | 5.41 | 588 | 0.6% | 2.68 / 2.73 |
| Router top-k | 3.43 | 224 | 0.4% | 1.70 / 1.73 |
| ReLU2 separate kernels | 1.26 | 256 | 0.2% | 0.62 / 0.63 |

Counts: 112 W1 and 112 W2 launches per agent = 28 MoE layers x 4 chunks; 128 GDP
recurrence launches = 32 layers x 4; 32 attention launches = 8 DSA x 4. The 1K
prompt never exceeds the 2048-token DSA dense threshold, so no indexer kernels
run. Dense Q4 has 800 BF16-output calls and 112 FP32-output calls per agent
(router gates); Q4 float was 5.76 ms/agent versus 4.0-4.1 ms after MT=2.

### Why W2 dominated: measured, not assumed

W1 and W2 do the same number of multiply-accumulates per expert (4096x768 versus
768x4096), use the same group list and the same 112 launches per agent. Baseline
W1 averaged 495 us/call (both agents; 55.5 ms/agent). Baseline W2 averaged
1,600 us on Agent 1 and 1,550 us on Agent 2: 3.1-3.2x slower for equal work.
The generic kernel stages a 64-output-row tile for all 128 CTA threads and issues
two CTA-wide barriers per K64 block. W1 has only K/64=12 such blocks; W2 has 64,
so it repeatedly synchronises and streams a much deeper K with a working set
whose 2048-byte row stride also stresses the small cache. Its grid has only
N/64=12 CTAs per expert group, each long-running, versus 64 short CTAs for W1.

Hypothesis tested first: global `atomicAdd` in the W2 epilogue. The private
per-task FP32 scatter + combine was implemented and measured alone (no other
kernel change): W2 stayed 1,552 us/call; end-to-end lost 1-2% from the extra
combine. Atomics were therefore not the cause and are not credited with the win.

The winning change is structural: `k_mxfp4_w2_wmma_warp_private` gives each warp
its own 16-row weight tile and private activation view. It keeps the original
K-block order, uses `__threadfence_block()` + `__syncwarp()` for correct LDS
visibility, and eliminates CTA-wide barriers from the K loop. The same private
task rows plus `k_mxfp4_w2_partial_reduce` provide deterministic accumulation.

## Final critical path: same 1K workload, default candidate

Trace `results-opt/phase4/prof-prefill-1k-c256-w2wp/`, profiled runtime 423.44 ms.
This trace was taken with the final kernel settings (warp-private W2, private
partials on, Q4 MT=2).

| Quantity | Agent 1 | Agent 2 |
|---|---:|---:|
| Raw kernel sum | 338.83 ms | 345.97 ms |
| Union busy | 337.10 ms | 344.20 ms |
| Same-agent overlap | 1.73 ms | 1.77 ms |
| Non-kernel gap | 86.34 ms | 79.24 ms |
| Busy fraction | 79.61% | 81.29% |

Profiled span fell 503.25 -> 423.44 ms (-15.9%). Raw kernel sum on Agent 1 fell
418.05 -> 338.83 ms (-79.22 ms); W2 alone fell 179.19 -> 103.74 ms/agent
(-75.45 ms) because 1,600 -> 926 us/call. Other kernel sums changed only by
noise and the small Q4 MT=2 win; no work was removed, context/precision/model are
unchanged. Unprofiled end-to-end gain is larger (+21.0% median at 4K) because
the profiler inflates the shorter run relatively more.

### Final kernel categories (both agents, profiled)

| Category | Sum ms | Calls | Share | Agent 1 / Agent 2 ms |
|---|---:|---:|---:|---:|
| Routed expert W2 warp-private | 207.93 | 224 | 30.3% | 103.74 / 104.19 |
| Dense Q4 WMMA MT=2 BF16 + FP32 | 139.91 | 1,824 | 20.4% | 68.64 / 71.27 |
| GDP recurrence / conv / norm | 134.70 | 1,024 | 19.7% | 66.17 / 68.53 |
| Routed expert W1 generic | 109.95 | 224 | 16.1% | 54.74 / 55.21 |
| Runtime memory ops | 28.40 | 1,798 | 4.2% | 14.04 / 14.37 |
| Wide residual norm/write | 20.67 | 1,672 | 3.0% | 10.16 / 10.51 |
| Sparse attention | 17.76 | 64 | 2.6% | 8.77 / 8.99 |
| All-reduce add | 8.98 | 800 | 1.3% | 4.43 / 4.54 |
| S8K activation prep | 4.38 | 1,824 | 0.6% | 2.15 / 2.22 |
| Elementwise/split/misc | 4.23 | 332 | 0.6% | 2.08 / 2.15 |
| Router top-k | 3.49 | 224 | 0.5% | 1.72 / 1.77 |
| ReLU2 separate | 1.27 | 256 | 0.2% | 0.63 / 0.64 |
| W2 partial reduce | 2.29 | 224 | 0.3% | 1.15 / 1.14 |

The W2 partial reduce is only ~10 us per MoE layer per GPU; its wall cost is
about 0.5%, the price of deterministic prefill in the default configuration.

### Kernel resource evidence from the trace

- Generic baseline W1/W2: 128 threads, VGPR 112, SGPR 128, LDS 10,752 B reported.
  W2 grid `(12, n_groups)` (report shows thread-normalised X=1,536); W1 grid
  `(64, n_groups)` (8,192).
- Warp-private W2: 128 threads, VGPR 200, LDS 16,896 B reported. Higher register
  and LDS use did not hurt because the CTA now does independent per-warp work;
  observed throughput gain is the direct A/B result above.
- Dense Q4 MT=4 baseline: 128 threads, VGPR 200, LDS 16,896 B, grid Y=4 at M=256.
  MT=2: VGPR 152, LDS 12,800 B, grid Y=8. Lower register pressure improved
  occupancy enough to outweigh extra weight re-reads.
- GDP recurrence: 128 threads, VGPR 48, grid `(12,8)=96` CTAs, one CTA per CU and
  only four warps per CU. A 256-thread one-row-per-warp variant doubled resident
  warps but duplicated key normalisation; it was neutral and removed.
- Attention: 256 threads, VGPR 48, LDS 8,192 B, 274-281 us/call at 1K. Its 2.6%
  share does not justify porting Krater's 16-head WMMA attention first; TP2 runs
  8 local heads, while Krater's attend kernel gates on 16 heads.
- K-sliced W2 experimental: 128 threads, four independent K-quarter warps per
  16 output rows, private LDS fences. It reaches ~2640 tok/s at 1K (+5% over
  warp-private) but changes FP32 reduction order; see PHASE4 numerics.

## Inter-GPU communication and residual gaps

`nc_tp_allreduce.cuh` TP2 large path performs bidirectional `cudaMemcpyPeerAsync`
copies followed by in-place add kernels. In the 1K prompt there are 288 peer
copies per direction (72 per forward per rank), median ~186 us, total ~56 ms per
direction across four chunks. This traffic explains most of the ~20% non-kernel
time; only a small part is pure CPU launch overhead. Shared-FFN output reduction
is already issued on the copy stream and overlapped with routed experts. The
remaining mixer and dense reductions are serialised around dependent compute.
No P2P/kernel redesign was merged in Phase 4; Phase 3 isolated microbenchmarks
still stand (mapped-host fast 6 KiB reduce 13.45 us, direct peer read 8.58 us,
producer-style multi-CTA ring 17.9-20.0 us, rejected as slower).

The final 1K resident prompt still spends about 30% on W2, 20% dense Q4, 20% GDP
and 16% W1. Further large gains require attacking those kernels, not another
small tuning of W2 atomics. Host-side MoE bucket construction and descriptor
copies also remain (no GPU-side expert plan was implemented).

## Coverage of requested profile families

- Actual profiled resident prompts: 1,024 tokens; the 4K/8K end-to-end runs use
  the same chunk-256 kernel mix for 16/32 chunks. Larger phase-mode chunks switch
  warp-private W2 from MT=1 to MT=4/8 and spill staging dominates differently;
  their results are reported in PHASE4 benchmarks but not extrapolated from the
  1K trace.
- Both GPUs were captured in every trace. Exclusive critical-path wall time is
  estimated by the unprofiled end-to-end counter, not by adding raw kernel sums
  across both agents. Kernel sums on one agent are a valid denominator because
  same-agent overlap is <0.5%.
- All required launch families (dense Q4/S8K/act prep, expert W1/W2/router/sort,
  norm/wide write/ReLU2, GDP conv/recurrence/o-norm, attention/KV/indexer,
  vocabulary projection, all-reduce copy/add, activation prep) were inspected in
  the trace. At 1K the indexer and paged/host KV paths do not execute; they are
  not claimed to be profiled by this trace. Memory allocation and copy streams
  were recorded with rocprofv3 memory-copy/allocation instrumentation where used.
