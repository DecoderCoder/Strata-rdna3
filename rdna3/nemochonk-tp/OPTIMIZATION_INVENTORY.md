# NemoChonk RDNA3 optimization inventory

Status of Krater-reference ideas and Strata-specific work on `perf/nemochonk-phase`.
Hardware: 2x Radeon RX 7900 XTX (gfx1100), ROCm 7.17, TP=2/EP=2, BF16 KV,
MTP/CUDA graphs off. Original GGUF files are read-only.

## Implemented before Phase 2 (preserved)

- gfx1100 BF16 WMMA MXFP4 expert prefill with XOR-8 LDS staging (`f686b994`).
- Signed-INT4 x INT8 WMMA dense prefill with 64x64 LDS tiles (`915da6b4`).
- Exact FP32 GDP WY workspace reuse over routed-expert scratch (`84bc3cbe`).
- Shape-specific cuBLAS WY warmup at load (`329a550e`).
- Krater adaptive expert placement, parallel expert reload, coalesced transfers,
  dynamic TP2 all-reduce staging, fused producer all-reduce, experimental paged
  host KV and compact INT8 indexer (earlier commits on the branch).

## Implemented in Phase 2

- Teacher-forced numerical regression CLI modes (`--teacher-force-file`,
  `--prefill-prefix`, `--batch-generate-file`) and reusable
  `tools/numerical_suite.py`: 890 positions, six prompts (English, Russian,
  programming, mathematics, structured data, long context), top-1/5/10,
  KL in both directions, logit errors, cross-entropy/perplexity, greedy and
  same-seed sampled continuations, reference-repeat noise.
- Bounded, reusable on-load quantization staging (<=64 MiB instead of up to
  768 MiB temporary BF16 for the vocabulary shard), released before the expert
  pools are allocated.
- Reliable CLI fallback to chunk 128 or 64 on cudaMalloc OOM; expert pools are
  never partially committed to production state.
- Q4 GEMV decode tile change: 32 warps (1024 threads) per CTA for M=1 when
  N>2048 (and for the M=1 producer-AR / FP32 head paths), keeping the exact
  per-row dp4a and FP32 scale accumulation order. Measured raw256 ~159 ->
  ~166 tok/s (+4.3%).

## Partially implemented / experimental

- Paged host KV and compact INT8 indexer are implemented and unit-tested but
  not validated on real 64K/128K retrieval; BF16 KV resident capacity remains
  the production default.
- EAGLE-3/MTP draft path stays experimental and disabled.
- Expert column-major down projection was investigated in detail but not
  enabled: W2 in the existing pool is consumed by seven kernels (batched,
  grouped scalar, grouped small, direct M=1/2..6, WMMA prefill and MTP) and
  the model leaves no VRAM for a second layout. A safe migration needs all
  consumers adapted to the same striped 128-row/32-column cell format at once;
  putting it only in T1 decode would break prefill. This remains the highest
  value Phase 3 layout project.

## Benchmark and rejected in Phase 2

- Q4 GEMV NW16 (512 threads) raw256: ~163.4 tok/s, +2.7% over baseline.
- Q4 GEMV NW32 (1024 threads): ~165.9-166.2 tok/s; adopted for M=1.
- NW4 and NW8: slower (~150 and ~158 tok/s).
- `__launch_bounds__(...,3)` for NW16: no gain (~162.9 vs ~163.4).
- Software prefetch of next Q4 weight/scale chunk: slower (~161.0).
- Shared-memory activation staging for Q4 GEMV: slower (~157.0); L1 already
  serves the 3 KiB activation image and the barrier cost dominated.
- Coalescing small device allocations into 32 MiB arena slabs: reduced
  pre-scratch free VRAM by ~60-80 MiB because slab tail waste exceeded the
  allocation metadata savings; reverted.
- HIP all-reduce polling changes (removing per-iteration system fence and
  adding nanosleep / removing the redundant store fence): neutral within
  ~163.3-163.8 tok/s; reverted to keep the validated path.
- Larger resident chunk 256/384/512: cudaMalloc OOM on one rank at the 816 MiB
  expert pool allocation with the full 22.31 GiB/GPU expert set; the reference
  binary failed the same allocation today, and automatic fallback to 128 works.
  The 256-512 MiB headroom target cannot be met by scratch aliasing alone: the
  app's live dense+scratch+KV is already ~1.2-1.3 GiB/GPU and ROCm
  code/page-table/runtime overhead accounts for the remaining gap. This is
  recorded as a hard capacity limit, not a throughput/precision trade.

## Remaining Krater ideas

- Column-major expert W2 with exact zero-column skipping (must migrate every
  W2 consumer, including WMMA prefill and phase reload, together).
- WMMA sparse attention/indexer for 64K+ contexts and real retrieval tests.
- Fused producer/consumer cross-rank reductions beyond the existing fused
  producer epilogue; more aggressive overlap of small TP2 messages.
- Additional grouped-GEMM tile scheduling for uneven expert distributions.
- AVX-512 CPU experts are not prioritized: GPU-side profiled expert kernels
  account for a small fraction of decode and no CPU expert execution is active
  in the resident path.
- Windows-specific fixes are out of scope for the Linux server.
