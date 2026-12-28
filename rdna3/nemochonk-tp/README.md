# NemoChonk TP=2 for RDNA3

This subtree is the standalone gfx1100 NemoChonk tensor-parallel engine ported from the
`perf/nemochonk-tp2-hip` prototype, which started from the original Strata NemoChonk work
(`nemochonk-sm75-tp4-s8k`, snapshot `419a37cf`). It lives beside the main Strata build and
does not change the existing server, Qwen, or DeepSeek targets. Hardware telemetry and the
shared Strata web UI are supplied by a separate branch so GUI integration and the engine
port can be reviewed and merged independently.

For the current TP2 fork, see [Phase residency and benchmark results](PHASE.md).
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

Final result is roughly **5.2x** the ~30 tok/s original reference, **+64%** over the
~95 tok/s pre-session TP baseline, and lands in the ~160 tok/s class as measured above.

Prefill is now about **1488 tok/s** median at chunk 128 (from ~835 tok/s at the start
of this optimization pass, +78%). The MXFP4 grouped rocWMMA path is still not a win on
gfx1100 (scalar grouped W1+W2 remains in production); further prefill work remains open.

## What is in the port

- packed INT4 dense weights with per-128 BF16 scales and dp4a GEMV
- all routed experts resident in VRAM (EP=2, no host spill): `STRATA_NC_TP_SPILL=0`
- producer-fused mapped-host tensor-parallel all-reduce
- aux-stream overlap of router, latent projection and routed MXFP4 experts
- RMSNorm/ReLU activation prep fused into the following Q4 projection
- hybrid GDP fast path, 16-warp short-K dispatch and 32-weight/lane Q4 GEMV
- OpenAI chat/completions plus health, props and models HTTP endpoints

The engine only speaks those HTTP endpoints. The GUI/telemetry bridge, including the live
AMD hardware sampler and request history, is deliberately a different branch.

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
