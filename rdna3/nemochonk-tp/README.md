# NemoChonk TP=2 for RDNA3

This subtree is the standalone gfx1100 NemoChonk engine ported from the
`perf/nemochonk-tp2-hip` prototype branch. It lives beside the main Strata
build and does not alter the existing server, Qwen, or DeepSeek targets.

Implemented in this port:

- packed INT4 dense weights with per-128 BF16 scales and dp4a GEMV
- all routed experts resident in VRAM (EP=2, no host spill)
- producer-fused mapped-host tensor-parallel all-reduce
- aux-stream overlap of router, latent projection and routed MXFP4 experts
- RMSNorm/ReLU activation prep fused into the following Q4 projection
- hybrid GDP fast path, 16-warp short-K dispatch and 32-weight/lane Q4 GEMV

The engine serves OpenAI chat/completions, health, props and model endpoints.
Hardware telemetry and the shared Strata web UI are supplied separately by the
telemetry bridge; keeping that bridge in its own branch lets the engine port
and GUI integration be reviewed independently.

## Build (Linux, ROCm)

```bash
cmake -G Ninja -S rdna3/nemochonk-tp/engine/src/nemochonk/hip \
  -B build-nemochonk-tp -DCMAKE_BUILD_TYPE=Release -DNC_HIP_ARCH="gfx1100"
ninja -C build-nemochonk-tp strata-nemochonk-pr
```

The executable is `build-nemochonk-tp/strata-nemochonk-pr`.

## Run

```bash
build-nemochonk-tp/strata-nemochonk-pr \
  --model /path/to/MXFP4_MOE --host 127.0.0.1 --port 8091 \
  --gpus 2 --tp 2 --ctx 8192 --chunk 128 --mtp 0 --cuda-graph 0 \
  --cpu-threads 32 --reasoning low
```

Runtime switches used for the measured configuration:

```bash
export HIP_VISIBLE_DEVICES=0,1 GPU_MAX_HW_QUEUES=8 STRATA_NO_ARENA_THP=1
export STRATA_NC_DENSE_Q8=1 STRATA_NC_DENSE_Q4=1
export STRATA_NC_TP_SPILL=0 STRATA_NC_TP_SPILL_STAGE=20
```

Measured on 2x RX 7900 XTX (gfx1100), MTP disabled: ~155 tok/s chat decode
(1032 prompt / 256 generated), ~157 tok/s raw64, ~835 tok/s prefill.
