# Strata-rdna3 — KV-resident TP, native BF16/F16 dense, fused Q8_0 experts

Branch: `feat/kv-resident-fp16-q8-experts` (fork `DecoderCoder/Strata-rdna3`, upstream `nicejunjie/Strata-rdna3`).
Reference: `jordan01236/strata-qwen4` (Strata engine patch overlay) and the local Strata engine
(`strata-jordan/strata-qwen4/engine`). Dev workspace: `/home/decode/AI/strata-rdna3-dev` (build, scripts,
configs, logs, bench all here; model weights reused by symlink, no GGUF duplicated).

Target: dual RX 7900 XTX (gfx1100), Threadripper 3970X, 64 GB RAM, ROCm. Geometry `q4_lite`
(Qwen4-35B-A3B class: hidden 2048, 40 layers, 256 experts top-8, ff 512). Build: `scripts/build.sh`
(HIP gfx1100, Release, Ninja, ccache, `STRATA_PREFILL_MMQ=ON STRATA_MMQ_KQUANTS=ON STRATA_BUILD_TESTS=ON`).

## Feature 3 — fused TP-prefill Q8_0 routed experts (commit b3d17a66)

UD-Q8_K_XL packs store all 40 layers' routed experts as Q8_0 gate/up + Q8_0 down. The fused expert
kernels covered Q4_K/Q5_K/IQ4_XS gate/up and Q5_K/Q6_K/Q8_0 down, but **not Q8_0 gate/up**, so a Q8_0
pack left the fused path (MMQ fallback, or TP prefill declined the layer).

Q8_0 reads 32-value blocks along K, not 256-value super-blocks. The gate/up kernels assumed super-blocks
(`unit(s)=wrow+(s>>2)*BS`, `sub(s)=2*(s&3)+uj`). Fix: give Q8_0 gate/up the down addressing
(`wrow+(2*s+uj)*BS`, `sub=uj`) in `native_w11_kernel`, `native_h11_kernel`, `native_h11p_kernel`,
`native_f16_kernel`; cover Q8_0 gate/up in `gu_covered`/`f16_gu`/`kq_pair_shape`; add dispatch cases.
`src/prefill/moe_fused_iq.cu`.

Test (`tests/cuda/prefill_fused_iq_test.cpp`): widths from the compiled geometry (was Flash-Next-only
2560x640); dispatch as `prefill.cpp` (`f16_on()` -> `experts_native_f16`, FP16 activations); FP16
activation/H rounding modelled in the reference; Q6_K `fill_matrix` fixed (d at block end, int8 scales);
added Q4_K/Q6_K, Q5_K/Q6_K, Q8_0/Q8_0, Q8_0/Q6_K pairs.

Parity (gfx1100, q4_lite, STRATA_PF_F16=2): Q8_0/Q8_0 fused vs FP32 reference rel RMS **5.2e-4**
(MMQ 1.6e-2); all four pairs pass. One-layer timing vs MMQ: **2.35x @2048, 2.05x @3584, 1.58x @8192** tokens.

## Feature 2 — native BF16/F16 dense without Q8_0 requantization (commit 1d01aed0)

The UD-Q8_K_XL trunk stores dense projections (attn_q/k/v/output, attn_qkv/gate, ssm_out, ffn_*_shexp,
indexer.k/q_proj, ple_key/value) as BF16. The `--native` path required Q8_0, forcing a requantized trunk.
Now they are read directly via the existing BF16 arena machinery; the Q8_0 flow is bit-identical (every
new branch triggers only for 16-bit arena kinds, `native_data==nullptr`).

- `native_dense.cpp`: `load()` succeeds with zero native Q8_0 tensors when the canonical table holds the
  eligible dense matrices as `Bf16InF32`/`F16InF32` arena weights (`dense_name` helper).
- `layer.cpp`: `gemv_quantized` reads a 16-bit arena weight with the FP32-activation MMVF
  (`bf16_gemv_fp32_mmvf` / new `f16_gemv_fp32_mmvf`); `sform_of`/`plane_ptrs` tolerate them; attn_output
  and shared-expert wiring take the 16-bit path.
- `native_bf16.cu`: `f16_gemv_fp32_mmvf` (F16-weight twin, same reduction order).
- `shared_expert.cu`: 16-bit arena gate/up/down branch (FP32 SwiGLU), single + multi-token.
- `prefill.cpp`: `native_proj`/`native_rows` fall back to the BF16 arena GEMM for 16-bit weights.
- `verify.cpp`: the speculative window reads 16-bit arena projections with `bf16_gemv_fp32_mmvf_multi`
  (`mm` tracks the FP32 source via `quant_in`); Q8_0 fusions skipped for them (`arena16`); pure-BF16 head
  mixer takes the per-token path. The Q8_0 hc/head mixer (`STRATA_HC_Q8=1`) serves the hyper-connections;
  the BF16 dense projections themselves are **not** requantized.
- tools: `qwen4_split_gguf.py --no-experts` (dense-only trunk, ~4.6 GB vs ~39 GB); `iq_pack.py
  --experts-gguf` (expert table from the original shard beside a dense-only trunk).

BF16/F16 dense works **out of the box** (single-GPU and TP2, default env): `NativeDense::load` detects a
16-bit arena trunk and auto-sets `STRATA_HC_Q8=1` (the pure-BF16 head GR read is not fused on gfx1100; the
Q8_0 hc/head mixer serves it) and `STRATA_PF_GEMM=0`; the `arena16` code guards skip the Q8_0 verify fusions
(QFUSE/FUSE_CONVAB/SIDE_MIXER/DF_BRANCH/MEGAKERNEL/RDNA_PAIR/LFUSE). The Q8_0 hc/head mixer serves the
hyper-connections; the BF16 dense projections themselves are **not** requantized. (The `qwen4-bf16-*` serve
configs also set these explicitly; the `*-auto` configs rely on the code defaults.)

**BF16 long-context NaN — FIXED.** Three bugs found and fixed:
1. The BF16 prefill fallback passed the FP16 activation image (`mixed_h` = `hf(s)`) to the BF16 GEMM as BF16
   (misread every activation). Fixed: `Gemm::bf16_f16x` converts X FP16->BF16 (`gemm.cu`, `prefill.cpp`).
2. The `f16_io` GEMM path stores its product as FP16 (overflow past 65504). `bf16_f16x` uses FP32 output.
3. **Root cause of the long-context NaN:** the prompt's FP16 PF GEMM (`strata_pf_gemm_f16`,
   `STRATA_PF_GEMM=1` default on gfx1100) reads FP16 activations; BF16-precise activations exceed the FP16
   range at long context -> non-finite logits. Random-token prompts stayed finite (small activations),
   masking it. Fix: `NativeDense`, when serving 16-bit arena projections, sets `STRATA_PF_GEMM=0` before the
   first prompt GEMM reads the switch (`native_dense.cpp`); the prompt GEMMs run FP32-output (WMMA BF16 /
   hipBLASLt). The Q8_0 path keeps the PF GEMM.

Validated gfx1100 single-GPU, default env (`logs/bench-bf16-clean3.log`): chat 89 tok/s; 4K/16K/32K prefill
2292/2770/2922 tok/s; agent tool-calling 118 tok/s; 105,195- and 262,562-token prompts coherent (decode
102/85.6 tok/s), conversation-cache reuse (262,557 tokens reused), expert cache 100% hit, KV ring ~93% VRAM
hit; **no non-finite logits**. Fused Q8_0 expert parity unchanged.

**BF16 + TP2 — DONE (commit 7cf960c3).** The TP weight loader accepts F16/BF16 projections (the generic
copy-slice path uploads the 16-bit row/column slice; `native_mmvq_weight_bytes` gains a 16-bit case; the
Q8_0 map alias stays Q8_0-only). The verifier's `mm` and `gemv_quantized` read a 16-bit native TP slice with
the FP32-activation BF16/F16 GEMV; `arena16` (skip the Q8_0 fusions) covers a 16-bit native slice; the
shared-expert wiring takes the 16-bit path for a TP slice.

Validated gfx1100 TP2 + DFlash2, BF16 trunk (`logs/bench-bf16-tp2.log`, `bench-bf16-tp-long.log`): chat
151 tok/s; 4K/16K/32K prefill **3673/4565/5111 tok/s**; agent tool-calling 158.6 tok/s; 105,195- and
262,562-token prompts coherent (decode 118/169.4 tok/s, 262K prefill 5494 tok/s DP-streamed TP), expert
cache 100% hit, KV ring 100% VRAM hit, DFlash2 drafts accepted; **no non-finite logits**. Q8_0 TP2 unchanged.

## Feature 1 — full --kv-resident with TP + DFlash2 (512K-1M)

Goal: bounded VRAM KV ring + RAM streaming for 512K-1M contexts **without evicting GPU experts** and
without a mandatory full resident expert arena in RAM; preserve TP + DFlash2; reuse the existing
expert-cache / adaptive-swap mechanisms (no new eviction policy).

- `layer.cpp` `qsa_kv_resident_min()`: ported Jordan's fix — floor **4096** cells (was 20480),
  `STRATA_KV_RESIDENT_MIN=N` override (Metal keeps 20480). A smaller VRAM KV floor leaves more VRAM for
  the expert cache, so a long context's streamed K/V does not push experts out. The bounded ring
  (`--kv-resident N`) already keeps VRAM KV constant as context grows; the rest streams from the pinned
  host copy. `--resident-budget-gib` bounds the RAM expert copy (no full arena required).

Validation: TP2 + DFlash2 + `--kv-resident 65536` at 512K and 1M, `--resident-budget-gib` variant;
decode/prefill tok/s, VRAM/RAM, expert residency, tool calling, numerics vs Q8. (Benchmarks below.)

## Benchmarks

gfx1100 TP2 (dual RX 7900 XTX), DFlash2, `--kv-resident 65536`, int8 KV, q4_lite. `scripts/bench_tp.sh`
(strata_bench chat/4K/16K/32K/agent + long-context probes), medians.

### Q8 pack, 512K context (`qwen4-q8-tp`, `logs/bench-q8-tp.log`)

- chat decode **239.75 tok/s**, TTFT 0.12 s
- prompt prefill: 4K **5993 tok/s**, 16K ~9590, 32K **10234 tok/s**
- 262,562-token prompt (250K words): prefill **11691.7 tok/s**, decode **205.4 tok/s**, coherent summary
- agent: 6 turns, four tools, conversation-cache reuse (turn 5: 11478/14196 tokens reused), TTFT 0.5-1.0 s
- TP2 confirmed: "every expert is on one of the two cards", DP streamed TP prefill ("ran dp"),
  decode expert-cache hit **100%**, KV ring **100% VRAM hit** (0 MiB from RAM at the ring), DFlash2 drafts accepted.

### 1M context (`qwen4-q8-tp-1m-budget`, `logs/bench-q8-1m-budget.log`)

Dify paused for RAM (restored after). `--resident-budget-gib 24` bounds the RAM expert copy (13.3 GiB
resident, rest from file) — no full 37 GiB arena. 945,102-token prompt (900K words):

- prefill **1202.5 tok/s** (785 s), decode **46.3 tok/s**, coherent summary; DFlash2 drafts accepted 30/36.
- TP2 + DFlash2 confirmed; decode expert-cache hit **100%** (9429/9430) — experts **not evicted** by KV growth.
- KV ring **100% VRAM hit** at 1M (0 MiB from RAM); VRAM 95-97% both cards.
- Tradeoff: bounded budget reads experts from file (410 GB storage reads over the prompt), so prefill/decode
  are slower than the full-arena 512K run. A full arena (more RAM) keeps prefill ~11K tok/s; the budget mode
  trades speed for bounded RAM. The min-floor fix keeps the VRAM KV ring small so experts stay resident.
- The full-arena 1M config (`qwen4-q8-tp-1m`) OOMs during load with Dify running (37 GiB arena + KV host);
  use `--resident-budget-gib` or pause other services for 1M.

## Scope / remaining gaps

- **BF16/F16 dense + TP2**: BF16 dense is fully validated **single-GPU** (load, decode, prefill, DFlash2
  verify). TP2 with BF16 dense additionally needs the TP weight loader (`tp.cpp`, "format not native")
  and the TP mapped Q8_0 decode GEMV extended to 16-bit arena weights — not completed here. The **Q8_0
  TP2 path is fully preserved and validated** (features 1+3); BF16 single-GPU does not fall back to layer
  split. BF16+TP is the remaining extension.
- BF16 serve config disables the Q8_0-specific verify fusions and uses `STRATA_HC_Q8=1` for the hc/head
  mixer (the pure-BF16 head GR read is not fused on gfx1100); the BF16 dense projections are not requantized.