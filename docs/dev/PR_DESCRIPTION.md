# Native BF16/F16 dense, fused Q8_0 TP-prefill experts, and full --kv-resident TP

Three independent features for the RDNA3 (gfx1100) engine, each in its own commit, validated on a dual
RX 7900 XTX server (Threadripper 3970X, 64 GB RAM, ROCm), geometry `q4_lite` (Qwen4-35B-A3B class).

## Commits

1. `prefill: fused Q8_0 routed experts (gate/up/down) on gfx11`
2. `dense: native BF16/F16 projections without Q8_0 requantization`
3. `kv: lower the streamed-KV VRAM floor to 4096 cells (was 20480)`

## What changed

### Fused Q8_0 routed experts (TP prefill)
UD-Q8_K_XL packs store all 40 layers' routed experts as Q8_0 gate/up + Q8_0 down. The fused expert kernels
covered Q4_K/Q5_K/IQ4_XS gate/up but not Q8_0 gate/up, so a Q8_0 pack fell back to MMQ (or TP prefill
declined the layer). Q8_0 reads 32-value blocks along K, not 256-value super-blocks; gate/up now uses the
down addressing in `native_w11_kernel`/`native_h11_kernel`/`native_h11p_kernel`/`native_f16_kernel`, with
`gu_covered`/`f16_gu`/`kq_pair_shape` coverage and dispatch cases. The parity test is geometry-aware and
dispatches as `prefill.cpp` (FP16 activations through `experts_native_f16`).

### Native BF16/F16 dense (no Q8_0 requantization)
The UD-Q8_K_XL trunk stores its dense projections (attention, ssm_out, shared-expert, indexer, PLE) as BF16.
The `--native` path required Q8_0, forcing a requantized trunk. They are now read directly via the existing
BF16 arena machinery (`bf16_gemv_fp32_mmvf`, new `f16_gemv_fp32_mmvf`, the BF16 prefill GEMM, and a BF16
speculative-verify path). Every new branch triggers only for 16-bit arena kinds (`native_data == nullptr`),
so the Q8_0 flow is bit-identical. Tools: `qwen4_split_gguf.py --no-experts` (dense-only trunk) and
`iq_pack.py --experts-gguf` (expert table from the original shard).

### Full --kv-resident with TP + DFlash2
Ported Jordan's `qsa_kv_resident_min()` fix: the streamed-KV VRAM floor is 4096 cells (was 20480),
`STRATA_KV_RESIDENT_MIN=N` overrides. The smaller floor leaves more VRAM for the expert cache, so a long
context's streamed K/V does not evict GPU experts. The bounded VRAM ring + pinned-host streaming and
`--resident-budget-gib` (bounded RAM expert copy, no mandatory full arena) are reused unchanged; TP and
DFlash2 are preserved; no new eviction policy.

## Validation (gfx1100)

- **Fused Q8_0 parity**: Q8_0/Q8_0 fused vs FP32 reference rel RMS 5.2e-4 (MMQ 1.6e-2); Q4_K/Q6_K,
  Q5_K/Q6_K, Q8_0/Q6_K, Q8_0/Q8_0 all pass. One-layer timing vs MMQ: 2.35x @2048, 2.05x @3584, 1.58x @8192.
- **Q8 TP2 + DFlash2 + --kv-resident 65536, 512K ctx**: chat decode 239.75 tok/s, TTFT 0.12 s; 262K-token
  prompt prefill 11691.7 tok/s, decode 205.4 tok/s; agent tool-calling + conversation-cache reuse; expert
  cache 100% hit, KV ring 100% VRAM hit, DP streamed TP prefill, coherent output.
- **1M ctx (945,102-token prompt), --resident-budget-gib 24**: TP2 + DFlash2, expert cache 100% hit
  (experts not evicted), KV ring 100% VRAM hit, 13.3 GiB bounded RAM expert copy, coherent output.
  Prefill 1202.5 tok/s / decode 46.3 tok/s (bounded budget reads experts from file — RAM/speed tradeoff).
- **BF16 dense single-GPU**: loads (250 BF16 arena matrices); chat 89 tok/s, 4K/16K/32K prefill
  2292/2770/2922 tok/s, agent tool-calling 118 tok/s; 105K and 262K-token prompts coherent (decode 102/85.6
  tok/s), conversation-cache reuse, expert cache 100% hit, KV ring ~93% VRAM hit; no non-finite logits.
  The long-context NaN was root-caused to the FP16 PF GEMM overflowing on BF16-precise activations and fixed
  (NativeDense sets STRATA_PF_GEMM=0 for BF16 dense; Gemm::bf16_f16x gives FP32 output). Q8 unchanged.
- **BF16 dense TP2 + DFlash2**: chat 151 tok/s, 4K/16K/32K prefill 3673/4565/5111 tok/s, agent tool-calling
  158.6 tok/s; 105K and 262K-token prompts coherent (decode 118/169.4 tok/s, 262K prefill 5494 tok/s
  DP-streamed TP), expert cache 100% hit, KV ring 100% VRAM hit, DFlash2 drafts accepted; no non-finite
  logits. TP weight loader + verifier/layer GEMVs extended to 16-bit slices; Q8_0 TP2 unchanged.

## Notes

- BF16/F16 dense works out of the box (single-GPU and TP2): NativeDense auto-sets `STRATA_HC_Q8=1` (the
  pure-BF16 head GR read is not fused on gfx1100; the Q8 hc/head mixer serves it) and `STRATA_PF_GEMM=0`
  (BF16-precise activations exceed the FP16 PF GEMM input range at long context); the `arena16` code guards
  skip the Q8_0 verify fusions. The Q8_0 path keeps the PF GEMM and is bit-identical. The BF16 dense
  projections themselves are not requantized.
- 1M context uses `--resident-budget-gib` to bound the RAM expert copy (no mandatory full arena); a full
  arena needs more free RAM (pause other services).