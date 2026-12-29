# Phase 9 — Honest comparison with published Krater

## 1. Published reference (not a same-workload measurement)

From original Krater documentation inspected in `analysis/krater` and prior
Phase 4–8 audits:
- one RX 7900 XTX (gfx1100), CPU assistance;
- NemoChonk/Mistral-family packaging and runtime as shipped by Krater;
- ~4610 prompt tok/s, ~5.3 s client TTFT, ~160 tok/s reported decode;
- MTP / EAGLE-3 draft path enabled for the reported user-facing numbers.

These are **KRATER PUBLISHED** figures on a different hardware count, model
packaging/quantization pipeline, runtime and speculative-decoding setting.
They are not a direct apples-to-apples baseline for our native Strata TP2/EP2
GGUF MXFP4 engine with MTP disabled.

## 2. Our measurement conditions

- 2× RX 7900 XTX (each 96 CU, 24 GiB), Threadripper 3970X (no AVX-512),
  125 GiB RAM, Ubuntu kernel 7.0.0-48, ROCm/HIP 10.2/7.17, TP2/EP2.
- Native Strata C++/HIP engine (`rdna3/nemochonk-tp`), native GGUF loader,
  native Strata routing/planning/memory management; no llama.cpp/GGML.
- NemoChonk-Nano-95B-A7B-Preview-Uncensored GGUF MXFP4_MOE, BF16 KV,
  MTP/EAGLE-3/speculative decoding OFF throughout the primary work.
- Deterministic engineering benchmark: Hamburg 24,287-token prompt, greedy
  (`temp=0`), seed 42, high reasoning, gen 256, chunk 8192, spill 46, stage 16,
  strict required final answer `34236` after completed `[/THINK]`.
- Headline throughput is internal engine `[nc] pp` timer, **not client-observed
  TTFT**. A dedicated temporary OpenAI/CLI client TTFT harness with matching
  Krater settings was not completed in Phase 9; therefore no direct claim is
  made that our 5.3 s client TTFT or six-task user-facing timing beats Krater.

## 3. Phase 9 results vs published figures

Final 3-pair unprofiled medians are in PHASE9_BENCHMARKS.md. Summary of the
verified values obtained during Phase 9 on the final binary (unprofiled):

| Configuration | Internal prefill tok/s | Internal prefill s | Strict final |
|---|---:|---:|---|
| Phase 8 baseline C | 4386.17 | 5.537 | 3/3 `34236` |
| Phase 9 A exact default | 4338.90 | 5.598 | strict 3/3 `34236` |
| Phase 9 B WMMA hi+lo row W2 | 4640.20 | 5.234 | strict 3/3 `34236` |
| Phase 9 C (WMMA hi+lo + W2 col) | 4794.59 | 5.066 | strict 3/3 `34236` |
| Phase 9 F experimental fastest (hi-only attention + FP16 W1 tile128) | **4938.50** | **4.918** | strict 3/3 `34236` |

The Phase 9 experimental fastest configuration crossed the published 4610
prompt tok/s figure on the internal engine timer (by ~7%), and both C
(4795) and F (4939) exceeded 4610 in final 3-pair medians. This
is a meaningful native-engine milestone, but **not a claim of direct
superiority over Krater** because:
- two GPUs vs one;
- MTP/EAGLE-3 disabled for us vs enabled for Krater report;
- different model packaging/runtime;
- internal prefill timer vs client-observed TTFT;
- approximate opt-in kernels (WMMA hi-only, W2 Q8 column decode, FP16 W1)
  enabled only in the experimental fastest configuration.

## 4. Krater six-task and client benchmark status

The original Krater workload fixtures and chat-template/probe tooling are in
`tools/fixtures/krater` and `tools/krater_local_probe.py`, preserving prompt
hashes and deterministic prompt generation. Phase 9 did not complete a fresh
matched 6-task write/edit/greedy+sampling client run on the final binary; the
existing Phase 7/8 retrieval and Krater probe evidence remains the historical
reference. This is listed as Phase 10 work, not silently equated with the
Hamburg internal timer.

## 5. Correct comparison grouping for Phase 10

A. Deterministic engineering group: greedy, fixed seed, strict checker,
   correctness first.
B. Krater-compatible user-facing group: original prompt/sampling/reasoning
   settings, seed where supported, real client TTFT measured against a
   temporary isolated endpoint (production services kept stopped), MTP off
   for base-model comparison and separately labeled if enabled.

Only group A numbers are claimed in Phase 9 as directly measured; group B
remains to be reproduced end to end.
