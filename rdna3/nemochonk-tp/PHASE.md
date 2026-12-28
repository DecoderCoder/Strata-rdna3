# NemoChonk TP2 phase residency

The default configuration keeps the full routed expert pool on the GPUs. Use it for
short chats that fit. Phase residency is an option for a larger prompt buffer. It
keeps some experts in pinned RAM while reading the prompt. When generation starts,
the engine releases prompt scratch space and uses the freed VRAM for experts.
Krater tracks how often the model selects each expert and adjusts placement during
generation. Switching phases has a one-time cost.

The engine changes are based on the Strata-tp range `0b0a8b0..317957a`, ported to
the RDNA3 TP tree at `43923d06`. The mixed profile in `tools/nemochonk.eprof.mixed`
is the corresponding NCEPROF1 table of 28 × 512 aggregate routing counts.

## Run a single request

Build as described in [README.md](README.md#build-linux-rocm). From the repository
root, run the following in a fresh shell with both GPUs available. Set `MODEL` to
the MXFP4_MOE directory.

```bash
export HIP_VISIBLE_DEVICES=0,1 GPU_MAX_HW_QUEUES=8 STRATA_NO_ARENA_THP=1
export STRATA_NC_DENSE_Q8=1 STRATA_NC_DENSE_Q4=1
export STRATA_NC_TP_SPILL=72 STRATA_NC_TP_SPILL_STAGE=16
export STRATA_NC_TP_PHASE_RESIDENT=1 STRATA_NC_TP_FAST_RELOAD=1
build-nemochonk-tp/strata-nemochonk-pr \
  --model "$MODEL" --expert-profile rdna3/nemochonk-tp/tools/nemochonk.eprof.mixed \
  --gpus 2 --tp 2 --ctx 32768 --chunk 16384 --kv bf16 --cpu-threads 32 \
  --mtp 0 --cuda-graph 0 --temp 0 --reasoning low --gen 1024 \
  --chat "Explain how a C++ thread pool shuts down safely."
```

- `STRATA_NC_TP_FAST_RELOAD=1` submits transfers on both ranks before waiting. It
  merges contiguous runs of experts up to the boundary between the two VRAM mappings.
  Set it to `0` for the serial reference.
- `STRATA_NC_TP_PHASE_POLICY=off` selects static placement. Leaving the variable
  unset uses Krater inside phase mode. `STRATA_NC_TP_PHASE_RESIDENT=0` disables the
  phase switch. To return to the resident setup, also set `STRATA_NC_TP_SPILL=0`
  and use the smaller context and chunk in the README.
- Stage capacity must be at least the router top-k and at most the spill count in
  phase mode. Leave MTP off in this mode. The tested run had about 0.16 GiB free
  on the tighter GPU before shrinking scratch. Close other GPU workloads first.

## Reproduce the comparison

```bash
python3 -B rdna3/nemochonk-tp/tools/test_bench_phase.py
python3 rdna3/nemochonk-tp/tools/bench_phase.py \
  build-nemochonk-tp/strata-nemochonk-pr "$MODEL" --pairs 2
```

The first command tests the log reader without GPUs. The second performs two
deterministic runs and checks the full logit captures
from both ranks, including positions and chunk sizes. It forces a return to
prefill after four decode steps. It then disables capture, runs the same prose
prompt with 1,024 generated tokens, alternates run order, and checks that every
run moved the same number of bytes. Use `--pairs 0` for the parity check alone.
The script does not start or stop servers.

## Results on 2026-12-28

Two RX 7900 XTX 24 GiB cards, Linux, ROCm HIP, Release gfx1100,
NemoChonk-Nano-95B-A7B-Preview-Uncensored MXFP4_MOE. The shape and profile are
those in the example. The held-out story prompt in the script had 62 tokens.
32,768 is the configured context capacity. These runs did not fill it.
The first two pairs used `0eb1944a`. The third used `b6fc89b8`.

| Run | Serial reload | Fast reload | Serial generation | Fast generation |
|---|---:|---:|---:|---:|
| Fast first | 641.20 ms | 394.11 ms | 141.82 tok/s | 147.30 tok/s |
| Serial first | 640.78 ms | 395.36 ms | 141.75 tok/s | 147.50 tok/s |
| Serial first, b6fc89b8 | 642.51 ms | 397.50 ms | 141.65 tok/s | 147.50 tok/s |

Each transition moved 12,540,444,672 bytes (11.68 GiB) across both cards.
Generation rates include that transition and exclude loading the model and
reading the prompt. Normal runs produced different continuations, including
between repeats of the same configuration. Treat the generation rates as
observations on this workload. The controlled comparison is the transfer time
at equal byte counts.

The serial and fast paths produced byte-identical captures for 12 deterministic
steps with two reverse transitions. The same capture also matched the original
server binary without forced transitions. SHA-256
`020fdba84f2b73ff819a2a7df5b4515cf2927343642a9e8da0765e88d028f787`.
A separate 80-step deterministic run without forced transitions also matched
across modes. Its SHA-256 was
`54c3bfe523a8a434cdba8edcbfe2506e77bef28f34c58d94064a9fe6571ffcb0`.
In the 12-step run the copy count dropped from 3,752 to 134 per transition.
The count depends on which experts occupy adjacent slots.

The final build repeated the 12-step check and matched the original hash.
Median transition times in that check were 598.85 ms and 352.51 ms.
These include two reloads after returning to prefill with a small token count.
Use the 1,024-token runs above to estimate latency on a fresh request.

With the same phase settings and fast reload, a synthetic 28,650-token prompt
spanned two chunks. It contained 1,650 numbered records and a final instruction
to return the highlighted word AMBER. The final answer was AMBER. Prefill took
25.413 seconds (1,127.37 tok/s), followed by a 402.20 ms transition and 36
generated tokens. This checks execution across a chunk boundary. The word
appeared at the end, so the test says little about retrieval from earlier text.

For two additional single runs on `b6fc89b8`, we kept the same 62-token story
prompt, 1,024 generated tokens, mixed profile, chunk size and spill settings.
With phase residency disabled, the GPU ring ran at 135.38 tok/s. With phase
residency enabled, static placement and serial reload ran at 135.59 tok/s
(632.43 ms transition). Krater with fast reload reached 147.50 tok/s. Only
the serial versus fast Krater pairs above isolate the reload change.

An earlier attempt to skip the 100 ms delay after freeing prompt scratch saw
stale VRAM figures on the second card. It copied fewer bytes. Those timings are
excluded and the delay is retained on both paths.

### WMMA expert/dense prefill and GDP WY pass (`329a550e`)

Same two cards, ROCm 7.17, Release gfx1100, TP=2/EP=2, mixed profile, chunk 16384,
spill72/stage16, phase mode, fast reload, greedy, CUDA graphs/MTP off. `--bench` was
run with two repeats per prompt length:

| Prompt tokens | Baseline `8d2f7ba4` | Final `329a550e` | Median final |
|---:|---:|---:|---:|
| 16,384 | 1,156.79 tok/s | 2,977.45 / 2,966.68 | 2,972.07 tok/s |
| 28,650 | 1,127.99 tok/s | 2,823.92 / 2,816.53 | 2,820.23 tok/s |
| 32,700 | not measured | 2,796.32 / 2,798.77 | 2,797.55 tok/s |

The 28,650-token mixed-profile AMBER retrieval prompt still answered AMBER:
prefill 10.136 s (2,826.63 tok/s), fast transition 401.30 ms, 43 generated tokens,
100% VRAM hits. The transition moved the same 12,540,444,672 bytes and fast reload
coalesced into 418 copies. The 100 ms settlement delay is retained.

The final build aliases the GDP WY workspace onto routed-expert intermediate scratch
only for quantized dense configs (no extra VRAM), and warms both WY cuBLAS SGEMM shapes
at load. Forced WY versus recurrence at deterministic 256-token chunks gave identical
greedy text, top-1 4/4, KL max 0.0103 and top-5 mean 0.95; existing 62-token phase
deterministic parity paths still use the recurrence and are unchanged. The final
12-step reverse-transition parity check on `329a550e` reproduced the original capture
SHA-256 `020fdba84f2b73ff819a2a7df5b4515cf2927343642a9e8da0765e88d028f787` for serial
and fast reload (reload medians 599 ms serial, 352 ms fast across the forced reverse
transitions); the 1,024-token held-out generation numbers in the earlier table predate
these prefill changes and are not re-claimed here. Warm-cache phase model load took
34.7 s and peak host RSS under `/usr/bin/time -v` was 14.58 GiB (43.66 s wall including
the 16K prefill run).

## Resident requests

With `--ctx 8192 --chunk 128 --mtp 0 --kv bf16` and spill disabled, one
earlier chat run on `0eb1944a` ran out of VRAM on GPU 1. A retry passed.
Engine `b6fc89b8` sizes TP2 staging to the larger of the BF16 hidden and
F32 latent payloads, bounded by 1 and 32 MiB. This reduced the allocation
from 32 to 1 MiB per card for this workload. Larger chunks still use up to
32 MiB and TP4 retains the original staging. The following are single runs.

| Resident workload | Original server | Fork b6fc89b8 |
|---|---:|---:|
| Raw IDs 1,21424 / 64 generated | 158.91 tok/s | 158.68 tok/s |
| Chat, 1,032 input / 256 generated | 155.01 tok/s | 156.04 tok/s |
| Same chat, prefill | 1,459.98 tok/s | 1,460.58 tok/s |

Raw output matched byte for byte. The chat continuations differed. These rates
are close enough that we recommend the resident setup for short requests
without claiming a throughput improvement. The staging change adds headroom
but does not guarantee a successful load with competing GPU workloads.

Final build `329a550e` with resident `--ctx 8192 --chunk 256 --kv bf16 --mtp 0
--cuda-graph 0`, spill disabled, quantized dense flags on:

| Workload | Result |
|---|---:|
| Raw IDs 1,21424 / 64 greedy | 159.16 tok/s (output starts "Ready to continue...") |
| Chat 1,032 input / 256 generated, chunk 128 | prefill 1,544.93 tok/s, decode 155.83 tok/s |
| Same chat, chunk 256 | prefill 2,093.11 tok/s, decode 156.51 tok/s |
| Bench prompt 1,024 / 4,096 / 8,192, chunk 256 | 2,096.85 / 2,028.52 / 1,970.87 tok/s |
| Bench prompt 1,024 / 4,096, chunk 128 baseline same session | 1,448.14 / 1,413.07 tok/s |

Chunk 256 leaves only about 80-90 MiB free VRAM per card at load. Three consecutive
fresh loads passed; one earlier rapid back-to-back load of the old binary failed with
OOM. Keep chunk 128 as the conservative fallback when other GPU workloads are present.
The 1,024-token chunk256 median is over five final-binary runs (range 2,083-2,173);
4K/8K are two-repeat medians. Deterministic dense-WMMA logits and text were
byte-identical to baseline. `ctest` passed 3/3; final benchmark telemetry recorded
0 kernel faults, GPU junction max 77 C / 86 C, and peak used VRAM 24,548 / 24,539 MiB.
Warm-cache resident load took 26.3 s and peak host RSS under `/usr/bin/time -v` was
6.04 GiB; end-to-end chat (prefill + 256 decode) took 2.12 s and raw64 took 0.412 s.

## Phase 2 decode, VRAM and numerical validation

Phase 2 work starts at `3f04ce37` and is documented in detail in
[PHASE2.md](PHASE2.md) with the Krater inventory in
[OPTIMIZATION_INVENTORY.md](OPTIMIZATION_INVENTORY.md).  Key results: Q4 GEMV
M=1 now uses 32 warps per CTA, lifting raw256 from 159.43 to 165.97 tok/s
(+4.1%, three alternating pairs) and chat256 decode from 155.97 to 163.35
tok/s. On-load quantization staging is bounded to 64 MiB per GPU (from 768
MiB temporary for the vocabulary shard) and released before expert pools.
Teacher-forced regression covers 890 positions on six prompts and quantifies
baseline atomic-add nondeterminism (top-1 ~98.5-99.1%, mean KL ~0.008-0.013).
Resident chunk256 hits OOM in today's free-VRAM state even on the unmodified
`3f04ce37` reference binary; `--chunk 256` now safely falls back to 128/64,
so chunk128 is the recommended resident configuration on this 24 GiB pair.

## Experimental features

- `STRATA_NC_Q4_WMMA_DECODE=1` selects the experimental sliced Q4 kernel ported
  from src-krater. In the first fork build (`e4a38b22`), raw64 ran at 127.54 tok/s
  versus 157.96 tok/s with the flag off, and the continuation differed. Leave it off.
- `STRATA_NC_EAGLE3=1` enables three-tap input fusion for a compatible external
  `--mtp-gguf` head on the 40-block model. It uses blocks 3 and 21 and the final
  hidden state. The draft experts stay in VRAM. With
  NemoChonk-MTP-EAGLE3-v10, depth 3, spill 40, stage 20, and phase mode off,
  `0eb1944a` accepted 11/61 drafts and ran raw64 at 94.85 tok/s. This mode
  has a different VRAM configuration from the resident baseline. Leave it off.
  The experimental host cache for draft experts and selective trunk spill from
  src-krater are outside this port. The draft path still needs validation of
  router and slot updates before a host cache can safely replace resident weights.
- The port includes experimental paged host KV and a compact int8 indexer.
  The GPU selection test and both CPU policy tests passed. No full long-context
  performance or quality claim follows from the kernel test.
