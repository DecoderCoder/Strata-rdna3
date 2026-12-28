# Phase 8 Dense Q4 profile and implementation

## Hardware and baseline

Two RX 7900 XTX (gfx1100, 96 CU each), ROCm 10.2 / HIP 7.17, Release `-O3`.
NemoChonk-Nano-95B-A7B per-rank production dimensions (`TP=2`):

| Projection | N | K | Planned variant |
|---|---:|---:|---|
| GDP fused input | 9264 | 3072 | 64x128 |
| DSA fused input | 2692 | 3072 | 64x128 |
| Dense W1 | 6144 | 3072 | 64x128 |
| Dense W2 | 3072 | 6144 | 64x128 |
| Shared W1 | 2048 | 3072 | 64x128 (64x64 for small M) |
| Shared W2 | 3072 | 2048 | 64x128 (64x64 for small M) |
| MoE latent down_proj | 768 | 3072 | 64x128 (64x32 small M) |
| MoE latent up_proj | 3072 | 768 | 64x128 (64x64 small M) |
| Router gate | 512 | 3072 | 64x128 (64x64/64x32 small M) |

Phase 7 trace (`results-opt/phase7/profiles/phase7_combined`,
chunk4096, Hamburg 24,287 tokens) disagrees with a stale reading of
`Grid_Size_X` as workgroups: rocprofv3 reports `Grid_Size_X` as total
work-items, so dividing by 128 gives `ceil(N/64)`.  Dense Q4 WMMA raw sum
across both GPUs was **2,497.3 ms / 2,832 calls** (23.2% of kernel sum;
GPU0 1,209.7 ms, GPU1 1,287.6 ms).  Resource sample: 128 threads, 152 VGPR,
128 SGPR, 12,800 B static LDS.  Largest sub-shape was the GDP fused input
N=9264/K=3072 (about 1,272 ms of the dense total across both GPUs), followed
by N=3072 projections (~612 ms).

The kernel was limited by single-buffered global weight/activation reads,
SWAR unpack into LDS, 2 CTA barriers per K128 block, and repeated weight
reads for M tiles of only 32 rows (MT=2).  Arithmetic is exact signed-int4 x
signed-int8 WMMA per K128 block, followed by one FP32 scale FMA per output
element.

## Phase 8 v2 kernel

`k_q4_prefill_wmma_v2<OutT,N_TILE,M_WARPS,MTW>` (nc_s8k_kernels.cuh):

- 256 threads / 8 warps, rectangular tiles 64x32, 64x64, 128x32, 128x64,
  128x128, 64x128 (M x N).
- Weights are prefetched for the next K128 block into registers while the
  current tile's WMMA chain executes; pack/unpack stays SWAR
  (`q4_unpack_lo/hi`) into XOR-8 swizzled LDS.
- Each warp keeps the same `wmma_i32_16x16x16_iu8` fragment layout and exact
  per-block integer accumulation plus FP32 scale `fmaf` order as Phase 7.
  All variants were verified **bitwise identical** on partial shapes and
  production shapes.
- `STRATA_NC_Q4_TILE` selects `0/old`, `64x32`, `64x64`, `128x32`,
  `128x64`, `128x128`, `64x128`; default auto uses static offline-tuned
  shape dispatch (64x128 for long prompts, 64x64/64x32 for small resident
  M) with no startup benchmarking.  The original 64x32 kernel remains
  selectable and the frozen Phase 7 binary is Reference A/B.

## Standalone benchmark (GPU0, synthetic production-shaped data, bitwise checked)

`nc_dense_q4_bench` (CTest `nc_dense_q4_test` runs `--check`) and artifacts
in `results-opt/phase8/dense_q4/`.  M=4096 micro-seconds and useful TFLOPS:

| Shape | Phase 7 us | Best v2 us | Speedup | Best tile | Useful TFLOPS |
|---|---:|---:|---:|---|---:|
| GDP fused N9264 K3072 | 3857.3 | 2639.0 | 1.462x | 64x128 | 88.3 |
| DSA fused N2692 K3072 | 1328.1 | 858.5 | 1.547x | 64x128 | 78.9 |
| Dense W1 N6144 K3072 | 2566.5 | 1766.6 | 1.453x | 64x128 | 87.5 |
| Dense W2 N3072 K6144 | 2797.4 | 1813.0 | 1.543x | 64x128 | 85.3 |
| Shared W1 N2048 K3072 | 1099.6 | 674.0 | 1.631x | 64x128 | 76.5 |
| Shared W2 N3072 K2048 | 997.2 | 644.6 | 1.547x | 64x128 | 80.0 |
| Down proj N768 K3072 | 601.9 | 277.7 | 2.167x | 64x128 | 69.6 |
| Up proj N3072 K768 | 311.0 | 258.4 | 1.203x | 64x128 | 74.8 |
| Gate N512 K3072 | 474.6 | 205.5 | 2.309x | 128x128 | 62.7 |

At M=8192 the best speedups are 1.260-2.542x (64x128 wins except dense W2
and gate prefer 128x64 by ~3-7%); M=1024 1.087-2.745x; M=256 1.041-2.987x
(64x64/64x32 wins tiny shapes; raw 64x128 regresses on the 50 us
down_proj/gate shapes, hence the static small-M dispatch).

## Decode bandwidth analysis

Read-only 512 MiB microbenchmark on GPU0: **901.9 GB/s**.  T=1 Q4 GEMV
(production fused activation prep path) on synthetic production bytes:

| Shape | us | Weight bytes | Achieved GB/s | % read peak |
|---|---:|---:|---:|---:|
| GDP fused N9264 K3072 | 19.85 | 14.674 MB | 739.2 | 82.0% |
| DSA fused N2692 K3072 | 9.68 | 4.264 MB | 440.7 | 48.9% |
| Dense W1 N6144 K3072 | 26.20 | 9.732 MB | 371.4 | 41.2% |
| Dense W2 N3072 K6144 | 18.50 | 9.732 MB | 526.1 | 58.3% |
| Shared W1 N2048 K3072 | 11.24 | 3.244 MB | 288.7 | 32.0% |
| Shared W2 N3072 K2048 | 18.24 | 3.244 MB | 177.9 | 19.7% |
| Down proj N768 K3072 | 8.83 | 1.217 MB | 137.7 | 15.3% |
| Up proj N3072 K768 | 19.10 | 1.217 MB | 63.7 | 7.1% |
| Gate N512 K3072 | 8.77 | 0.811 MB | 92.4 | 10.2% |

Large GDP fused projection is near the fundamental read-bandwidth ceiling.
Small-N/small-K shapes sustain only 7-32% of peak because per-launch and
per-row fixed overhead dominates, not DRAM bandwidth; Phase 8 therefore keeps
the validated NW32 GEMV and does not enable the previously rejected sliced
WMMA decode path by default.

## End-to-end integration

Full-model strict Hamburg chunk8192/spill46/stage16 gen256, one alternating
pair with Reference A scalar and Reference B WMMA (`results-opt/phase8/bench_dense_v2`):
Phase 7 A 3754.5 tok/s, Phase 7 B 3980.0 tok/s, Phase 8 Dense v2+WMMA
**4185.0 tok/s** (6.003 -> 5.803 s prefill, +5.2% over B / +11.5% over A);
final answer `34236` strict, output hash byte-identical to Reference B.
Final 3 alternating pairs including Column-Major W2 (`bench_final_3pairs`)
measured median A 3815.7 / B 4045.7 / Phase 8 best 4378.3 tok/s (5.547 s),
9/9 strict `34236`.  Phase 8 raw profile: dense Q4 2497.3 -> 1995.7 ms across
both GPUs (-20.1%); W2 column 1675.9 -> 1241.5 ms (-25.9%); 64x128 kernel
resources 256 threads, 144 VGPR, 25,600 B LDS.  Min-blocks-2 variants were rejected (slower on most large
shapes).  The dense microbenchmark speedup is larger than end-to-end because
dense Q4 is ~23% of raw two-GPU kernel time and partially overlaps copy/other
work.
