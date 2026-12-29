# Phase 10 memory allocation and lifetime audit

Hardware/configuration: 2x RX 7900 XTX 24 GiB (23.984 GiB usable), TP2/EP2,
NemoChonk Nano MXFP4_MOE (H=3072, 40 blocks = 32 GDP + 8 DSA, 28 MoE layers,
K=10, I=4096, latent=768, vocab=262144, DSA head_dim=256, 8 DSA layers).
Measurements are per GPU. Values marked *estimated formula* come directly
from the allocation expressions in `nc_engine_tp.inc`; totals are checked
against the engine's `cudaMemGetInfo` accounting log.

## 1. Persistent and load-time accounting

| Item | Size per GPU | Lifetime | Owner / notes |
|---|---:|---|---|
| Dense weights (Q4 packed + scales + selected BF16) | ~1.23 GiB | load until unload | `GpuCtx` dense allocations, `placement_.dense_gib` |
| Routed expert base pool | 19.70 GiB | load until unload | 256 local experts/rank at spill46 stage16; base slots fixed |
| DSA K/V cache BF16, 32K | 256.0 MiB | load until unload | 8 layers x 2 (K,V) x 32768 x 256 x 2 B |
| DSA K/V cache Q8_0, 32K | 136.0 MiB | load until unload | 8 layers x 2 x 32768 x 272 B (8 blocks x34 B) |
| DSA BF16 indexer key cache | 64.0 MiB at 32K | load until unload | 8 DSA layers x 32768 x 128 x2 B (`c.idx_k_cache`); independent of KV format |
| Dense prefill dequant scratch | up to ~54 MiB | load/decode | `d_fp8_deq` sized from max dense linear geometry |
| Phase expert extension | 0..4.49 GB mapped at decode | prefill->decode only | VMM extension, released on reverse transition |
| Decode safety headroom | 256 MiB | always reserved by planner | unchanged Phase10 |

Note on KV: the two DSA caches per layer are K and V each one MQA head of
256 dims. BF16 row=512 B; Q8_0 row=8 blocks x34 B=272 B. Observed engine
load line `kv+scratch`: BF16 chunk8192 **2.62 GiB** after Phase10 scratch
reduction (was 2.68 GiB); Q8_0 same geometry **2.52 GiB**. The expected KV
saving is 120 MiB/GPU (2.62-2.52=0.10 GiB rounded log, consistent within
MiB rounding).

## 2. Activation and scratch inventory at prefill chunk8192, ctx32768

All below are per rank, resized/freed by `tp_phase_resize_scratch(1)` at
phase decode entry and restored in reverse. Sizes are binary MiB.

| Buffer | Formula / count | Size (MiB) | Lifetime / reuse |
|---|---|---:|---|
| `d_streams` | T*R*H*4 (T=8192,R=3,H=3072) | 288.00 | wide residual FP32 streams, live across block |
| `H`-sized BF16 activations | 10 buffers x T*H*2 (`emb_in`, `normed`, `shortcut`, `mixer_out`, `ffn_in`, `ffn_out`, `shared_out`, `routed_out`, `idx_qin`, `final_h`) | 480.00 | per-stage; some could be aliased in a future redesign |
| `d_gdp_fused` | T*9264*2 (q,k,v,gate,decay,beta fused) | 144.75 | GDP mixer stage |
| `d_dsa_fused` | T*2692*2 (q,k,v,idx_k,idx_w fused) | 42.06 | DSA mixer stage |
| GDP Q/K/V + shadow copies + small heads | q/q_c 2x, k/k_c 2x, v/v_c 2x, gate/o/onorm/decay/beta | 300.75 | GDP convolution/recurrence scratch; live only mixer |
| DSA q/k/v/o + indexer q/k/kn/w | T-scaled | ~88 | DSA mixer stage |
| `d_moe_inter` | T*K*I*2 =8192*10*4096*2 | 640.00 | routed W1 intermediate; also aliased by GDP WY (owner=3) |
| `d_dense_inter` | T*l_dense_I*2 (6144) | 96.00 | dense FFN stage |
| `d_shared_inter` | T*l_sh_I*2 (2048) | 32.00 | shared expert stage |
| `d_latent_in/accum/normed` | T*(L*2 + L*4 + L*2) | 48.00 | MoE latent shortcut stage |
| `d_act_q8` | max(act_b, q4_pf_b) at max_act=6144 | 49.50 | Q8 activation images/S8K/Q4 prep; reused per linear |
| `d_idx_scores` | min(T,384)*ctx*4 =384*32768*4 | 48.00 | indexer score tile, current layer |
| `d_idx_topk`/scratch/iota | T*2048*4 (64.0) + (2052+ctx)*4 (0.14) | 64.14 | top-k output for current layer |
| `d_router_logits` | T*E*4 | 16.00 | MoE routing |
| `d_attn_split_o/ml` **before** | max(T,256)*8*256*4 + ml | 64.50 | was allocated at full Tmax despite only small-T splits |
| `d_attn_split_o/ml` **Phase10** | 256*8*256*4 (~2.0 MiB) + ml | 2.02 | **saves 62.48 MiB/GPU** on production geometry |
| Expert groups/task maps/plan scratch | T*K scaled, phase plan ~? | ~20-30 | routing plan dropped at decode target_T<=1 |
| KV BF16 | see above | 256.00 | persistent |

The large formula-derived buffers dominate; with KV, indexer-key cache and
smaller plan/group buffers the logged total is `kv+scratch=2.62 GiB/GPU`
BF16 after Phase10. Persistent `cudaMalloc` pool rounding/allocator metadata
and a few driver allocations make an exact byte-sum differ from the rounded
`cudaMemGetInfo` report; individual large entries above are formula-exact.
After the Phase10 split-scratch reduction, 62.48 MiB per GPU is recovered at
prefill (config A/C). Decode scratch already used the 256-slot split size, so
decode resident free memory is unchanged.

## 3. Implemented reduction: compact split-attention scratch

`d_attn_split_o/ml` only receive split partials for small-T decode/verify:
the dispatch uses `T<=8 -> n_splits=32`, `T<=16 -> n_splits=4`, `T>16 ->
n_splits=1` (direct output, no partials) on the supported head_dim=256,
local-head 4/8/16-multiple geometry. Therefore `T*n_splits <= 256`.
Host-backed paged KV reuses this buffer as FP32 online-softmax accumulators
for all T rows, so `nc_kv_host_enabled()` keeps the old `max(Tmax,256)` size.
The resize path uses the same condition and already rebinds aliases after
reallocation (`d_gdp_wy` owner=3 to `d_moe_inter`); no ownership changed.

Measured: load log `kv+scratch` 2.68 -> **2.62 GiB/GPU** BF16; Q8_0 equals
2.52 GiB; `memcheck_c` strict Hamburg run passed; all 12 CTest tests pass;
`nc_sparse_attention_test` covers small/large T paths.

## 4. KV format effect on capacity (verified numbers / projections)

At ctx32768 observed aggregate per GPU: dense1.23 + kv/scratch2.62 + experts
19.70 =23.55 GiB; free ~0.43 GiB at load (engine log ~0.37 GiB after
allocator overhead). Q8_0 frees 120 MiB -> ~0.49 GiB free at same geometry.

Projected incremental KV for context sizes (per GPU, excluding other
buffers): 64K BF16 +256 MiB over 32K; 64K Q8_0 +136 MiB over 32K Q8_0;
128K BF16 +768 MiB over 32K; 128K Q8_0 +408 MiB over 32K Q8_0. Real
32K/64K load, retrieval and sustained decode tests are recorded in
`PHASE10_BENCHMARKS.md`; no capacity claim is made from arithmetic alone.

## 5. Remaining temporary memory opportunities (not rushed)

- `d_streams` 288 MiB and the 10 H-sized activations 480 MiB are the largest
  non-expert scratch consumers. Safe aliasing would require formal per-layer
  live-range analysis across GDP/DSA/MoE and graph/phase transitions; not
  changed in Phase10.
- GDP Q/K/V shadow copies (300.75 MiB total including heads) are live across recurrence
  stages and not safely non-overlapping with convolution history.
- `d_dense_inter` 96 MiB and `d_shared_inter` 32 MiB are mutually exclusive
  with routed MoE intermediate in a given block but routed W1 can overlap
  shared/dense stages; an alias needs stream/event proof.
- `d_idx_scores` 48 MiB could alias `d_moe_inter` at prefill, but the decode
  T=1 `d_moe_inter` is only 80 KiB versus 128 KiB score tile; would require
  capacity=max(...) and careful phase rebinding for a 48 MiB gain. Deferred
  rather than risking stale aliases (historical Phase6/7 faults).
- Host-backed KV/paged paths remain opt-in; they trade persistent GPU KV for
  pinned host staging and were not promoted in Phase10.

## 6. Peak host memory and safety

Phase10 Krater probe (fresh CLI per task, `/usr/bin/time` inside probe)
measured max RSS **6.045 GiB** and VRAM peak **23.957 GiB**. Phase-mode runs
additionally hold pinned host expert spill and mapped scratch; available host
RAM remained ~117 GiB (125 GiB total) and no OOM occurred. All Phase10 runs
keep the 256 MiB decode VMM headroom policy and verify the tracked net scratch
release before mapping extension slots.
