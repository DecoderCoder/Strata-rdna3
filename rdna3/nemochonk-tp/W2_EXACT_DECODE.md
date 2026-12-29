# Phase 9 — Column-major W2 and exact BF16 decode

## 1. Three independent properties

Phase 8 intentionally separated:
1. **Lossless weight layout**: `ColumnCell128x32` is a pure permutation of the
   same 1,671,168 bytes (768×4096 OCP MXFP4 packed nibbles + UE8M0 scales),
   verified for all 3,145,728 nibbles and 98,304 scales in `nc_w2_col_test`.
2. **Zero skipping**: exact BF16 zero activations can be skipped with zero
   contribution. Phase 8 instead quantized the activation row to Q8 blocks and
   built a nonzero mask from quantized codes; Q8 rounding introduces extra
   zeros/blocks and changes arithmetic.
3. **Activation quantisation**: Q8 (FP16 scale + nonnegative int8 codes) in
   the Phase 8 column decode path is approximate and remains experimental.

One physical W2 layout is active per loaded model; no second W2 copy is
allocated. The loader keeps `ExpertW2Layout` on the layer and the layout is
copied through resident pools, pinned host spill, phase VMM extension,
replacement and reload.

## 2. Phase 8 baseline column decode

`STRATA_NC_W2_COL=1`, non-exact T=1 path:
- `k_mxfp4_w2_col_quant` makes 36-byte Q8 cells (1280 warp CTAs per layer);
- `k_mxfp4_w2_accum_col_t1<1>` (60 CTAs ×1024 threads, one per stripe×task)
  gathers active columns, skips all-zero 32-column blocks, packs active columns
  in groups of 8, uses packed `sudot4` int8 operations and applies UE8M0 weight
  scales;
- FP32 partials are reduced over 32 waves in fixed tree order, then over tasks
  in fixed order (`k_mxfp4_reduce_t1_partials`).
This gave Phase 8 raw decode 179.86 tok/s raw256 /178.79 raw1024 vs row-major
exact 169.66/168.89 (+6%).

## 3. Implemented: exact BF16 column-major T=1 decode

New kernel `k_mxfp4_w2_col_exact_t1_bf16` (opt-in
`STRATA_NC_W2_COL_EXACT=1` when `STRATA_NC_W2_COL=1`):
- grid `(latent_dim/128=6) × K`, block 1024 (32 waves), shared
  `part[128][32]` 16 KiB;
- wave `w` computes the same four block partials as lane `w` of the row-major
  deterministic kernel, for blocks `w, w+32, w+64, w+96` in that exact order;
- each lane owns four output rows. For each 32-column block it loads 32
  aligned uint32 column words; each word yields one E2M1 nibble for each of
  the four rows. Nibbles are packed into four uint4 words per row and fed to
  `dot32_mxfp4_bf16` with the activation BF16 row and the exact UE8M0 block
  scale (`0.5 * 2^(scale-127)`), with no Q8 quantisation;
- `part[row][wave]` is reduced with the same binary tree as
  `warp_reduce_sum` (`xor16,8,4,2,1`) and multiplied by the router weight;
- deterministic partials are written per task and reduced over tasks in fixed
  order (`k_mxfp4_reduce_t1_partials`). Atomic path remains for non-deterministic
  callers/small-batch `T=2..6`, which reuses the T=1 kernel per token through
  `nc_mxfp4_experts_gpu_direct_small`.

Fallbacks: `STRATA_NC_W2_COL_EXACT=0` (default) keeps the Phase 8 Q8 column
kernel; disabling `STRATA_NC_W2_COL` keeps the row-major exact path. The exact
column kernel does not read the unused row-major scale tail at `off_s2`; the
cell region already contains the scale bytes.

## 4. Validation

`nc_w2_col_test`:
- CPU layout roundtrip: PASS, 1,671,168 B, all nibbles/scales exact;
- column prefill vs row-major warp-private: PASS bitwise identical (28,416
  outputs, T=37 MT=8);
- all-zero activation: PASS exact zero (28,416 outputs);
- **exact BF16 column T=1 vs row-major deterministic: PASS bitwise identical
  (768/768 outputs)** on random production-shaped weights/activations.
End-to-end raw decode with `STRATA_NC_W2_COL=1 STRATA_NC_W2_COL_EXACT=1` is
supported for resident, spilled and phase paths because it consumes the same
expert pool/slot map and scratch; it is slower than Q8 column (see below), so
it is an exact opt-in path rather than the default.

## 5. Isolated and end-to-end measurements

`nc_w2_col_test` microbenchmark (includes W1 + W2 + task reduce, T=1 K=1):
| Path | µs/call |
|---|---:|
| row-major deterministic BF16 | 31.24 |
| column exact BF16 | 52.31 |
| column Q8 approximate | 30.31 |

The exact column path is ~1.67× slower than row-major deterministic in this
microbench (32-byte column gather/unpack and lower effective CTA occupancy),
while Q8 column is ~1.03× faster than row exact. End-to-end raw decode with
Phase 8 binary measured C column Q8 ~179.9 tok/s vs row ~169.7; Phase 9 final
raw decode measurements are in PHASE9_BENCHMARKS.md.

## 6. Rejected / remaining W2 experiments

- **W2 column split across K (`STRATA_NC_W2_COL_SPLITS=2/4`)**: tested on raw
  decode. Raw256: split1 180.95 tok/s, split2 180.46, split4 178.41 tok/s
  (single runs, same binary). Extra CTA parallelism did not help; the kernel
  is already bandwidth-latency balanced and extra partial reduction/overhead
  dominated. Default split=1; split path remains opt-in experimental only.
- Exact zero-activation statistics are available via
  `STRATA_NC_MOE_ZERO_STATS=1` (global values/blocks32 counters dumped at
  exit). Final raw256 captures (`results-opt/phase9/raw_w2col_*_zero/`):
  Q8-column run values=148,574,208, exact BF16 zero=134,999,094 (**90.863%**),
  blocks32=4,642,944, all-zero blocks=616,271 (**13.273%**);
  exact-BF16-column run values=147,636,224, exact zero=134,605,898
  (**91.174%**), blocks32=4,613,632, all-zero blocks=656,815 (**14.236%**).
  Counts differ slightly between runs because approximate routing changes the
  sampled/greedy token stream. All-zero 32-column block fraction is the upper
  bound on exact block-level weight bytes avoidable by skipping; Q8 rounding
  introduces additional zeros not present in BF16. Per-layer / per-expert /
  per-prompt histograms are a Phase 10 instrumentation item (currently only
  aggregate counters), so actual avoided bytes per expert are not claimed.
  With the stats kernel enabled (adds a launch per MoE layer, not for headline
  timing) raw256 was Q8-column 170.41 tok/s vs exact-BF16-column 157.95 tok/s
  (~7.3% exact penalty); unprofiled headline Q8-column is 180.38 tok/s.
  Max host RSS in these resident raw runs was ~6.34 GiB (`/usr/bin/time -v`).
- A plausible Phase 10 path is a sparse exact BF16 gather that skips all-zero
  BF16 blocks before unpack while preserving the same block-partial tree;
  this needs a shared-memory transposition different from the 32-word gather
  above to avoid the 1.67× exact-column penalty.
