# Phase 8 Column-Major W2 Layout Design

## Scope and geometry

NemoChonk routed expert down-projection (W2) has per-rank shape
`W2[latent=768, inter=4096]` with 32-value MXFP4 blocks.  The original Phase 7
GPU representation is row-major OCP MXFP4:

- packed nibbles: `768 * 4096 / 2 = 1,572,864` bytes, row stride 2048 B
- UE8M0 scales: `768 * (4096/32) = 98,304` bytes, one byte per 32 values
- combined region `w2_packed + w2_scale = 1,671,168` bytes per expert

Phase 8 adds `ExpertW2Layout` carried in `MoeLayerWeights`:

- `RowMajorOcp` — unchanged Phase 7 default.
- `ColumnCell128x32` — opt-in via `STRATA_NC_W2_COL=1` (only when the exact
  768x4096 geometry and size check pass; otherwise the loader stays row-major).

## Cell format (lossless, same byte size)

Each expert is a sequence of 6 row stripes (128 rows) x 128 column blocks
(32 columns) = 768 cells.  Every cell is **2,176 bytes**:

```
offset 0..127       : 128 UE8M0 scale bytes, one per row in the stripe
offset 128..2175    : 32 columns * 64 bytes
                      byte j of column c:
                        low  nibble = E2M1 value at (row = stripe*128 + j)
                        high nibble = E2M1 value at (row = stripe*128 + j + 64)
                      for j = 0..63
```

Total size = `6 * 128 * 2176 = 1,671,168` bytes, exactly the combined
row-major `w2_packed + w2_scale` size.  Conversion is a pure permutation of
the same nibbles and scale bytes (`nc_dq::convert_mxfp4_ocp_to_col_cells`,
called during on-load expert conversion before any GPU/host-spill copy).
There is no second quantization and no duplicated W2 copy.

## Propagation through the engine

The combined W2 region is overwritten in the bounded per-expert staging buffer
inside `Impl::gguf_read_one_expert`.  Everything downstream copies complete
expert slots (`eb_total`) without interpreting W2:

- resident GPU pool and `all_vram_identity`
- TP spill pinned host representation (`tp_host_spill`)
- stage-slot uploads / prefetch ring
- phase VMM pool extension and reload (decode entry / reverse restore)
- expert replacement and phase policy slot maps
- unload/reload (no layout cache survives engine destruction)

`GpuExpertGroup.w2_packed` points at the first cell of the expert's W2 region;
`w2_scale` remains populated for descriptor compatibility but is not read by
column-layout kernels.  Kernel dispatch carries an explicit `w2_col` boolean
from the layer's `w2_layout` field rather than guessing from pointers.

## Consumers

- **T=1 direct decode** (`k_mxfp4_w2_accum_col_t1`): 1024-thread CTA,
  32 waves/CTA, one 128-row stripe per CTA and one task per grid Y.  A
  separate warp-per-32-col kernel quantizes W1's BF16 ReLU2 output into
  36-byte Q8 cells (FP16 scale, sum=0, 32 nonnegative int8 codes).  Inside
  the W2 kernel each wave owns 4 of 128 column blocks, builds a 128-bit
  nonzero mask with a byte-ballot helper, and skips every completely zero
  32-column block; active columns are compacted and gathered in groups of 8
  before AMD packed `sudot4` + `ldexpf` weight-scale application.  FP32
  partials are reduced over 32 waves in fixed order and written to the
  private per-task partial row then reduced in task order (deterministic
  default).  This Q8 activation step is intentionally **approximate** and is
  kept opt-in behind `STRATA_NC_W2_COL=1`; the weight layout is exact.
- **T=2..6 small batches** (`nc_mxfp4_experts_gpu_direct_small`): when W2
  column layout is selected, each token's K-task slice runs the same
  deterministic-aware T=1 column path over its latent row; accumulation uses
  the existing small-batch atomic semantics.
- **Grouped prefill** (`k_mxfp4_w2_wmma_col<MT>`): 256 threads, CTA covers
  128 output rows (one stripe), loads the two adjacent 32-column cells for a
  K64 block vectorially into LDS, gathers each row's 64 nibbles into the same
  XOR-8 swizzled BF16 staging layout used by the Phase 7 row-major
  warp-private kernel, then runs the identical K64/half WMMA + FP32 scale
  order.  Verified **bitwise identical** to the row-major warp-private path
  on 28,416 outputs (T=37, MT=8) and all-zero activation returns exact zero.
  When column layout is active, FP16-prefill modes are bypassed in favor of
  this BF16 WMMA path so there is no row-major consumer left unhandled.
- **GPU/CPU resident plan builders**: `k_moe_plan_build_*` merely stores
  `base + off_w2`; layout-independent and unchanged.
- **Non-TP loader** `gguf_load_moe_dense_only`: stays row-major; the
  experimental flag applies only to the TP loader path validated here.
- **Qualification/deterministic validation mode**: the slow one-group
  scalar path still assumes row-major; keep `STRATA_NC_W2_COL` off when
  `STRATA_NC_DETERMINISTIC_VALIDATE=1`.

## Memory, loading and fallback

- Persistent VRAM impact: **0 bytes** (same slot size and VMM mapping).
- Host spill impact: **0 bytes** (same `eb_total` per slot).
- Loading impact: bounded per-thread 1,671,168 B temporary during conversion
  (32 CPU loader threads => ~51 MiB transient host RSS), released before
  expert-pool allocation.  Measured strict-pair load 33.26-34.05 s vs
  row-major 31.44-31.77 s (+~1.8-2.3 s CPU repack), phase transition
  ~260-261 ms unchanged.  Full-model strict Hamburg result (3 alternating
  pairs with Dense v2 auto, WMMA attention and W2 column, gen256): median
  **4378.3 tok/s / 5.547 s** vs Reference B 4045.7 / 6.003 s and Reference A
  3815.7 / 6.365 s; 9/9 strict final `34236`, 0 truncation/timeout.  Raw
  profile: expert W2 1675.9 -> 1241.5 ms across both GPUs (-25.9%).
  Raw decode chunk192/spill0: 169.66/168.89 tok/s row-major candidate ->
  **179.86/178.79** tok/s W2 column for raw256/raw1024 (+6.0%/+5.9%).
- Safe fallback: default `STRATA_NC_W2_COL=0` leaves every row-major kernel
  unchanged; setting the flag for an unsupported shape keeps the layer
  row-major (`ExpertW2Layout::RowMajorOcp`) and existing kernels run.
- Original GGUF files are never modified.

## Regression coverage

`nc_w2_col_test` (CTest, GPU label):

1. all 3,145,728 E2M1 nibbles and 98,304 scale bytes survive 768x4096
   row-major -> column-cell conversion, including scale bytes 0 and 255;
2. row-major vs column-major grouped prefill outputs are bitwise identical;
3. all-zero activations produce exact zero in the column path;
4. `nc_w2_col_bench` remains the isolated sparse/zero-fraction microbench
   (row-major baseline, naive/optimized column, row Q8 reference).
