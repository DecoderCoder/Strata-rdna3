# NemoChonk TP=2 for RDNA3

This subtree is the standalone gfx1100 NemoChonk tensor-parallel engine ported from the
`perf/nemochonk-tp2-hip` prototype, which started from the original Strata NemoChonk work
(`nemochonk-sm75-tp4-s8k`, snapshot `419a37cf`). It lives beside the main Strata build and
does not change the existing server, Qwen, or DeepSeek targets. Hardware telemetry and the
shared Strata web UI are supplied by a separate branch so GUI integration and the engine
port can be reviewed and merged independently.

For the current TP2 fork, see [Phase residency and benchmark results](PHASE.md).
Phase 4 prefill performance, validation and bottlenecks are in
[PHASE4.md](PHASE4.md), [PREFILL_BOTTLENECK_ANALYSIS.md](PREFILL_BOTTLENECK_ANALYSIS.md)
and [KRATER_OPTIMIZATION_MATRIX.md](KRATER_OPTIMIZATION_MATRIX.md).
For a short request that fits entirely in VRAM, use the [resident settings](#run).

## Performance progression

All decode numbers are pure base decode with MTP disabled and no suffix lookup, on
2x Radeon RX 7900 XTX (gfx1100), ROCm 7.17, NemoChonk-Nano-95B-A7B MXFP4_MOE:
`raw64` is `[1,21424]` x64 greedy; chat decode is a 1032-token prompt generating 256
greedy tokens. Baseline figures are from the session records; final figures are the
median of repeated runs.

| Stage | Raw decode | Chat decode | What changed |
|---|---:|---:|---|
| Original Strata NemoChonk reference | ~30 tok/s | ~30 tok/s | Starting point from the original Strata implementation (user-reported baseline). |
| First correct HIP TP=2 | 70.86 tok/s | 71.4 tok/s | Ported the prototype to HIP/gfx1100, replaced broken direct P2P all-reduce with a coherent mapped-host bridge, added explicit expert spill/staging, kept shared FFN overlapped with staging. |
| Async routing (`8c21144`) | 92.53 tok/s | 94.74 tok/s | Removed per-MoE-layer full stream synchronization; router top-k IDs are copied asynchronously on the copy stream after a router event, letting shared FFN work overlap expert preparation. |
| INT4 dense + producer all-reduce (`709bb87`) | 118.79 tok/s | 118 tok/s | Packed INT4 dense weights (per-128 BF16 scales, SWAR sign extension, dp4a GEMV), INT4 router gate, skipped unused BF16 scratch. Freed enough VRAM (~1.15 GiB/GPU) to keep all 14,336 routed experts resident with `STRATA_NC_TP_SPILL=0`. Fused mapped-host all-reduce into the last CTA of the Q4 producer. |
| Aux-stream routed experts (`2bcd3ef`) | 140.62 tok/s | 139 tok/s | For T=1 decode, shortcut RMSNorm, router gate/top-k, latent down projection and routed MXFP4 experts run on a dedicated aux stream alongside attention/mixer; separate aux activation scratch and event ordering; shared `w2` combines latent+shared partials and fuses the all-reduce. |
| Wide-ILP Q4 GEMV (`8447005`) | 150.62 tok/s | 148 tok/s | Q4 GEMV processes 32 weights per lane per iteration (uint4 weight load, two activation uint4 loads, one scale per 32 weights, eight dp4a ops). |
| Fused activation prep (`1e4bdbe`) | 156.45 tok/s | 154 tok/s | RMSNorm wide-read and clamped-ReLU write the S8_K/Q4 activation image directly; Q4 linear consumes the prepared image and skips separate activation-prep launches (~100 fewer launches/token/GPU). |
| Short-K 16-warp dispatch (`b0af7f8`) | **157.3 tok/s** | **155.4 tok/s** | 16-warp Q4 GEMV for short-K large-N projections (`up_proj`, GDP `wo`). |
| gfx1100 INT8 WMMA dense prefill (`c26e11a`) | 157.3 tok/s | 155.8 tok/s | Packed Q4 dense projections use AMD gfx1100 INT8 WMMA at M=2/32x32 tiles; activations are quantized once per linear instead of per 6-row GEMV slice. 1032p prefill 835 -> 1451 tok/s (+74%). |
| Overlapped shared-FFN all-reduce (`0b0a8b0`) | 157.3 tok/s | 155.8 tok/s | TP=2 chunked prefill runs shared-FFN BF16 all-reduce on each rank's copy stream while routed experts compute, then all-reduces FP32 latent only. Same-session A/B prefill median 1454 -> 1488 tok/s (+2.3%). |
| gfx1100 WMMA MXFP4 experts + dense Q4 LDS tiles (`f686b994`, `915da6b4`) | 159.2 tok/s | 156.0 tok/s | Routed MXFP4 expert prefill uses coalesced XOR-8 LDS staging and native BF16 WMMA with 16/64/128-token tiles; dense Q4 projection uses signed-INT4 x INT8 WMMA in a 64x64 LDS-staged tile. Phase 16K/28.65K prefill reaches ~2,637/2,521 tok/s; resident chunk256 reaches ~2,075 tok/s at 1K. |
| Exact GDP WY reuse + cuBLAS shape warmup (`84bc3cbe`, `329a550e`) | 159.2 tok/s | 156.0 tok/s | For quantized dense configs, alias the exact FP32 GDP WY workspace onto routed-expert intermediate scratch and warm both WY SGEMM shape instantiations during load. Phase 16K/28.65K prefill reaches ~2,972/2,820 tok/s; 28,650-token AMBER retrieval still answers correctly. |
| Phase 4: warp-private W2 + deterministic combine + Q4 MT=2 ([PHASE4.md](PHASE4.md)) | 173.03 tok/s raw256 (kept: candidate 172.49, noise) | 168.87 tok/s chat256 | Three alternating resident chunk256 A/B pairs vs frozen `2744be6a`: prefill 1K **2,077.17 → 2,506.21 tok/s (+20.65%)**, 4K **2,032.09 → 2,468.81 (+21.49%)**, 8K **1,983.22 → 2,398.65 (+20.95%)**. W2 1,600 → 926 us/call; 890-position numerical parity bit-identical; `ctest` 5/5. Phase-mode 16K/28.65K/32.7K medians 3,014.65 / 2,944.37 / 2,930.07 tok/s (candidate two runs vs reference one). Experimental `STRATA_NC_W2_SLICED=1` reaches 2,654.64 tok/s single 1K run but is not bit-exact and is not default. |
| Phase 2: Q4 decode NW32 + bounded load staging + chunk fallback | 165.97 tok/s raw256 | 163.35 tok/s chat256 | Q4 GEMV M=1 now runs 32 warps/CTA (1024 threads) for every projection. Three alternating A/B raw256 pairs: reference 158.82/159.43/159.47 -> candidate 166.01/165.97/165.50 (+4.1% median). Five clean raw64 loads: 165.12 tok/s median (164.69-165.48). Chat decode 155.97 -> 163.35; raw1024 158.78 -> 165.28. Teacher-forced numerical suite and full Phase 2 notes: [PHASE2.md](PHASE2.md); inventory: [OPTIMIZATION_INVENTORY.md](OPTIMIZATION_INVENTORY.md). |

Phase 2 decode is **165.97 tok/s** median on raw256, **165.12 tok/s** on raw64
(five clean loads) and **163.35 tok/s** on chat256 (MTP off). Phase 1 prefill is **2,097 tok/s** median at 1K,
**2,029** at 4K and **1,971** at 8K with resident chunk 256 (from
1,448/1,413/1,380 tok/s at chunk 128), and **2,972 / 2,820 / 2,798 tok/s** at
16K/28.65K/32.7K in phase mode (from 1,157/1,128 tok/s at 16K/28.65K).
On the current server state chunk256 can hit HIP OOM during expert loading; the
CLI now falls back to chunk128 automatically (see PHASE2.md).

### 2026-12-28 prefill optimization results

Measured on 2x RX 7900 XTX 24 GiB, ROCm 7.17, Release gfx1100, TP=2/EP=2, BF16 KV,
MTP off, CUDA graphs off, greedy. Prompt lengths use the built-in `--bench` prompt;
1K rows are the median of five runs (range 2,083-2,173 tok/s), the other rows are two
repeats each. Baseline figures are same-session runs of `8d2f7ba4` before these changes.

| Workload | Baseline | Final | Gain |
|---|---:|---:|---:|
| Resident 1,024 prompt, chunk 128 -> 256 | 1,448.14 tok/s | 2,096.85 tok/s | +44.8% |
| Resident 4,096 prompt, chunk 128 -> 256 | 1,413.07 tok/s | 2,028.52 tok/s | +43.5% |
| Resident 8,192 prompt, chunk 128 -> 256 | 1,380.31 tok/s | 1,970.87 tok/s | +42.8% |
| Phase 16,384 prompt, chunk 16384/spill72 | 1,156.79 tok/s | 2,972.07 tok/s | +156.9% |
| Phase 28,650 prompt, chunk 16384/spill72 | 1,127.99 tok/s | 2,820.23 tok/s | +150.0% |
| Phase 32,700 prompt, chunk 16384/spill72 | not measured | 2,797.55 tok/s | - |
| Chat 1,032 prefill, chunk 128 | 1,460.58 tok/s | 1,544.93 tok/s | +5.8% |
| Chat 1,032 prefill, chunk 256 | 1,654.97 tok/s (chunk256 baseline) | 2,093.11 tok/s | +26.5% |
| Raw64 decode | 158.68 tok/s | 159.16 tok/s | unchanged |
| Chat 256 decode (final chunk 256; baseline chunk 128) | 156.04 tok/s | 156.51 tok/s | unchanged |

Resident chunk 256 alone (same 8d2f7ba4 binary) measured 1,672.93 tok/s at 1K and
1,644.58 at 4K; the remaining gain is from WMMA expert/dense prefill and the dense LDS
tile. Chunk 256 leaves only ~80-90 MiB free per GPU at load. Three consecutive fresh
loads passed in final testing; one earlier rapid back-to-back load of the old binary
failed with OOM. Use chunk 128 if another GPU workload is present and loading fails.

Validation: `ctest` 3/3 pass; deterministic dense-WMMA logits and generated text are
byte-identical to baseline (`99ad6780...` for the 1,032-token chat capture); forced WY
versus recurrence deterministic gen-4 text is identical, top-1 4/4, KL max 0.0103,
top-5 mean 0.95; 28,650-token AMBER retrieval answers AMBER; final 12-step phase
deterministic serial/fast reverse-transition parity matches the original SHA-256
`020fdba84f2b73ff819a2a7df5b4515cf2927343642a9e8da0765e88d028f787`; phase fast reload
stays ~401 ms at equal 12,540,444,672 transferred bytes. Final benchmark telemetry showed
0 kernel faults, GPU junction max 77 C / 86 C, and peak used VRAM 24,548 / 24,539 MiB.
Warm-cache load took 26.3-27.0 s resident and 34.7 s phase; measured prefill/TTFT was
0.493 s for the 1,032-token chat at chunk 256 and 10.136 s for the 28,650-token phase
prompt; end-to-end chat generation (prefill + 256 decode tokens) took 2.12 s, raw64
took 0.412 s. Peak host RSS under `/usr/bin/time -v` was 6.04 GiB resident and
14.58 GiB phase (`--bench` with one prompt).
Not covered: 64K+ real prompts, WMMA sparse attention, column-major expert down
projection with zero-column skipping, conservative non-greedy sampling equivalence
for WY, and speculative decoding (still disabled, prior EAGLE-3 port was slower).

### Phase 8/9 native RDNA3 results (2026-12-29)

Measured on 2x RX 7900 XTX (gfx1100, 96 CU, 24 GiB), Threadripper 3970X
(no AVX-512), ROCm 10.2 / HIP 7.17, TP2/EP2, BF16 KV, MTP off, greedy.
Hamburg prompt 24,287 tokens, gen256, high reasoning, chunk8192/spill46/stage16,
3 alternating pairs on the final binary
`strata-nemochonk-pr` SHA-256 `aab05988…` (frozen Phase 8 reference
`70103cc0…`). All runs strict final `34236`, reasoning completed, 0 truncation.

| Config (final Phase 9 binary) | Prefill median tok/s | Prefill median s | Transition ms | vs Phase 8 |
|---|---:|---:|---:|---:|
| Phase 8 A scalar row W2 | 4000.13 | 6.072 | 260.5 | baseline |
| Phase 8 B WMMA hi+lo row W2 | 4250.46 | 5.714 | 260.9 | baseline |
| Phase 8 C WMMA hi+lo col W2 | 4386.17 | 5.537 | 259.9 | baseline |
| Phase 9 A exact scalar row W2 | 4338.90 | 5.598 | 212.5 | +8.47% |
| Phase 9 B WMMA hi+lo row W2 | 4640.20 | 5.234 | 213.1 | +9.17% |
| Phase 9 C WMMA hi+lo col W2 | 4794.59 | 5.066 | 212.8 | +9.31% |
| Phase 9 F experimental fastest (hi-only attention + FP16 tile128 W1) | 4938.50 | 4.918 | 212.2 | +12.6% vs C |

Phase 9 C crosses published Krater 4610 prompt tok/s on the internal timer and
improves transition from ~260 to ~213 ms (reload bytes 7.30→4.51 GB, −38%).
F crosses the 4800–5000 strong target on the internal timer (4.918 s). F is
approximate (890-pos top-1 99.4382%, mean KL0.003145, perplexity +0.00606) and
opt-in: `STRATA_NC_ATTN_WMMA=1 STRATA_NC_W2_COL=1 STRATA_NC_ATTN_HILO=0
STRATA_NC_PREFILL_KERNEL=fp16_tile128`. Default exact path A is bitwise
identical to Phase 8 A on the 890-position suite (all deltas 0); column layout
and exact BF16 column decode are bitwise identical to row-major on unit tests.
Raw decode and retrieval details: [PHASE9.md](PHASE9.md),
[PHASE9_BENCHMARKS.md](PHASE9_BENCHMARKS.md),
[TOPK_INDEXER_OPTIMIZATION.md](TOPK_INDEXER_OPTIMIZATION.md),
[W2_EXACT_DECODE.md](W2_EXACT_DECODE.md),
[PHASE_TRANSITION_PROFILE.md](PHASE_TRANSITION_PROFILE.md),
[KRATER_COMPARISON.md](KRATER_COMPARISON.md).

Final raw decode (resident chunk192, MTP off): C column W2 raw64 **180.23**,
raw256 **180.38**, raw1024 **179.31** tok/s (3 pairs; Phase 8 C179.86/178.79);
A raw256/1024 170.25/168.86; B 170.14/168.71. Raw decode target185+ was not
reached; full matrices and rejected experiments are in PHASE9_BENCHMARKS.md.

## What is in the port

- packed INT4 dense weights with per-128 BF16 scales and dp4a GEMV
- all routed experts resident in VRAM (EP=2, no host spill): `STRATA_NC_TP_SPILL=0`
- producer-fused mapped-host tensor-parallel all-reduce
- aux-stream overlap of router, latent projection and routed MXFP4 experts
- RMSNorm/ReLU activation prep fused into the following Q4 projection
- hybrid GDP fast path, 16-warp short-K dispatch and 32-weight/lane Q4 GEMV
- gfx1100 BF16 WMMA for grouped MXFP4 routed-expert prefill through XOR-8 LDS staging
- gfx1100 signed-INT4 x INT8 WMMA dense prefill through XOR-8 LDS staging (bit-exact)
- exact FP32 GDP WY prefill workspace reused from routed intermediates, with warm cuBLAS shapes
- OpenAI chat/completions plus health, props and models HTTP endpoints

The engine only speaks those HTTP endpoints. The GUI/telemetry bridge, including the live
AMD hardware sampler and request history, is deliberately a different branch.

### Krater optimization audit (2026-12-28)

Ported and measured: native gfx1100 BF16 WMMA for MXFP4 routed experts with fused
clamped-ReLU2 epilogue (the earlier MXFP4 WMMA attempt lost because its register kernel
was uncoalesced; XOR-8 LDS staging fixed that); signed-INT4 x INT8 WMMA dense prefill
with a 64x64 LDS tile; and the exact FP32 GDP WY prefill path, reusing routed scratch
and warming both cuBLAS shape instantiations. Fused activation prep and the producer
all-reduce are already in the port and stay unchanged.

Deferred because they need a layout change or only help cases outside the verified
configuration: column-major down matrices with zero-column skipping (requires repacking
GGUF expert weights and a dual prefill/decode layout), WMMA sparse attention for 64K+
contexts, Krater's register-only DeltaProduct scan (our zero-workspace B=8 scan and the
cuBLAS WY path were measured; WY is faster at 16K/28K), AVX-512 CPU experts (all experts
are resident or phase-staged on the GPUs), and Windows-only fixes. The EAGLE-3/MTP path
remains disabled: its prior port reached 94.85 tok/s with 18% draft acceptance.

## Test-only RAM preload (Linux page cache)

The MXFP4 GGUF pair is 53.38 GB and the test server has 125 GiB RAM, so it fits in Linux
page cache. Normal Linux already caches file reads after the first load; this helper makes
warming explicit for tests and can evict the files for a controlled cold run:

```bash
python3 rdna3/nemochonk-tp/tools/preload_model_ram.py /path/to/MXFP4_MOE
python3 rdna3/nemochonk-tp/tools/preload_model_ram.py --evict /path/to/MXFP4_MOE
```

It only reads the model files (no root, tmpfs copy, daemon, or engine change). The kernel
may reclaim the cache under memory pressure. It is for tests only and is not called by the
launcher or default engine path. Measured on 2x RX 7900 XTX with the engine stopped:

| Condition | Engine `Loaded` | Wall time |
|---|---:|---:|
| Cold after `--evict` | 117.30 s | 117.82 s |
| Explicit preload from SSD (53.38 GB) | â€” | 99.06 s (0.54 GB/s) |
| Warm from page cache run 1 | 25.66 s | 26.16 s |
| Warm from page cache run 2 | 26.10 s | 26.60 s |

A warm load is about 4.5x faster and saves about 91 s. The first-ever read still costs the
same SSD time (preload 99 s + warm load ~26 s); the saving applies to later loads while
the pages stay cached. Automatic page cache also warms from the first normal load.

## MTP draft head (experimental)

The MXFP4_MOE GGUF does not embed a NextN/MTP block. The engine accepts an external MTP
GGUF with `--mtp 1 --mtp-gguf <head.gguf> --mtp-depth 3`. The MTP layer's expert pool must
stay fully resident because its draft kernels have no staging path, so when base spill is
enabled (`STRATA_NC_TP_SPILL` > 0) the MTP layer is kept resident while only base trunk
layers spill. This fixes the illegal-memory-access crash and MTP=1 completes raw64, but
the original Uncensored MTP head tested here accepted 0/66 draft tokens, so it is not yet
a speed win. `STRATA_NC_TP_SPILL=0` with MTP currently needs more VRAM than the two
24 GB cards provide.

## Build (Linux, ROCm)

```bash
cmake -G Ninja -S rdna3/nemochonk-tp/engine/src/nemochonk/hip \
  -B build-nemochonk-tp -DCMAKE_BUILD_TYPE=Release -DNC_HIP_ARCH="gfx1100" \
  -DCMAKE_PREFIX_PATH=/opt/rocm -DBUILD_TESTING=ON
cmake --build build-nemochonk-tp -j 16
ctest --test-dir build-nemochonk-tp --output-on-failure
```

The executable is `build-nemochonk-tp/strata-nemochonk-pr`.

## Run

For two 24 GiB RX 7900 XTX cards and the MXFP4_MOE model, set the environment
before launching the engine. Run these commands from the repository root.

```bash
export HIP_VISIBLE_DEVICES=0,1 GPU_MAX_HW_QUEUES=8 STRATA_NO_ARENA_THP=1
export STRATA_NC_DENSE_Q8=1 STRATA_NC_DENSE_Q4=1
export STRATA_NC_TP_SPILL=0 STRATA_NC_TP_PHASE_RESIDENT=0
build-nemochonk-tp/strata-nemochonk-pr \
  --model /path/to/MXFP4_MOE --host 127.0.0.1 --port 8091 \
  --gpus 2 --tp 2 --ctx 8192 --chunk 128 --mtp 0 --cuda-graph 0 \
  --cpu-threads 32 --reasoning low
```

## Earlier validation

The final prototype binary produced coherent chat responses and continued the baseline
raw prompt correctly. The fork port was compiled from this tree on the server with ROCm:
`strata-nemochonk-pr` (4.4 MB) reports version `0.1.92`.

The rebuilt fork port binary was also executed on the same two RX 7900 XTX cards:
`raw64` (`--ids 1,21424 --gen 64 --chunk 128`, MTP off, Q4/Q8 dense, spill 0) exited 0
at **157.27 tok/s**, with 100% routed-expert VRAM hits and coherent continuation
("Ready to continue your informative journey with us?"). The two new commits above
were ported after that validation; the standalone CMake build was re-run successfully
from the fork branch after the port. Production remains on BF16 KV, chunk 128, MTP off.
The earlier pinned-host KV probe slowed prefill by about 16%. This fork now includes
optional paged host KV and a compact indexer. Both stay off in the resident example.

### Phase 10 native base-engine results (2026-12-29)

Final dedicated base-engine optimization phase; MTP/EAGLE-3 stayed off and
Phase 11 is the next development phase. Hardware/ROCm same as Phase 9. Two
supported profiles: `--profile A` (exact scalar BF16 attention, row-major W2,
BF16 W1/intermediate/KV, Dense Q4 WMMA v2) and `--profile C` (WMMA BF16
attention hi+lo, column-major W2, Q8 column decode, BF16 W1/KV, Dense Q4 v2).
B/F remain diagnostic env recipes only; see RUNTIME_PROFILES.md.

3 alternating pairs, Hamburg 24,287 high reasoning gen256, chunk8192/spill46/
stage16, strict final `34236` on all 12 runs:

| Phase10 config | Prefill tok/s | Prefill s | Transition ms | Steady decode tok/s | ITL p50 ms |
|---|---:|---:|---:|---:|---:|
| A BF16 | 4336.90 | 5.600 | **110.20** | 132.89 | 7.278 |
| A Q8_0 | 3670.71 | 6.616 | 114.13 | 132.98 | 7.272 |
| C BF16 | **4793.13** | **5.067** | **111.12** | 136.24 | 6.915 |
| C Q8_0 | 3759.81 | 6.460 | 113.29 | 138.77 | 6.988 |

Phase 9 frozen A/C prefill 4338.90/4794.59 (output hashes preserved); phase
transition improved ~213 -> ~111 ms by tracked scratch-release polling with
byte-identical reload/residency and 256 MiB safety. Raw decode C BF16 median
raw64 **179.19**, raw256 **180.07**, raw1024 **178.93** tok/s (target190 not
reached; A169.87/168.55, C Q8 179.0/179.56/178.70). 24K steady C BF16 ITL p50
6.915 ms (~145 tok/s instantaneous) / mean136.24; no ~4.5% Phase9 long decode
regression in matched tests (~0.3%, within noise). Exact T=1 indexer CTA
dispatch 64 keys/CTA is 2.69x faster isolated score kernel (zero bit mismatch)
and +0.55% full-model steady on 24K; prefill remains512 keys/CTA.

Memory: compact split-attention scratch recovers62.5 MiB/GPU prefill
(`kv+scratch`2.68->2.62GiB BF16); Q8_0 KV2.52GiB, saving120MiB at32K
(240MiB at64K, 480MiB at128K per GPU). Q8 prefill is slower (scalar attention;
opt-in Q8 WMMA prototype numerically close but measured slower) and decode is
~equal; BF16 preferred when memory fits. Q8_0 at ctx131072 completed a real
125,667-token retrieval with strict exact answer `83093`; BF16 at ctx65536
completed64,886 tokens exact (64K preferred practical config chunk4096/
spill40/stage12). Long-context teacher-forced 8K/16K/24K/32K checkpoints (89
positions): Phase10 A/C **bitwise identical** to frozen Phase9 A/C. Client
HTTP/SSE TTFT cold Hamburg: A BF16 5.678s, C BF16 5.146s (none) /5.290s low,
C Q8 6.535s; persistent retrieval matrix106/106 valid HTTP200 strict exact
(3 approximate-length prompts rejected by ctx32768), all10 families lengths
512–32K placements5–95%. Q8 quality vs BF16 C: top1 100% at89 long positions,
KL mean0.00284, ppl +0.00356. Full details: PHASE10.md,
PHASE10_BENCHMARKS.md, KV_CACHE_COMPARISON.md, MEMORY_ALLOCATION_AUDIT.md,
LONG_CONTEXT_DECODE.md, PHASE11_MTP_EAGLE3_READINESS.md.
