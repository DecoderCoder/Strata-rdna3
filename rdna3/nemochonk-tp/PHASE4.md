# NemoChonk RDNA3 — Phase 4: Krater gap, measurable wins and next bottlenecks

Base/reference: `2744be6a` on `perf/nemochonk-phase`, frozen server binary
`results-opt/phase4/ref-2744be6a` (SHA-256 `e44604d8…`). Final code before this
document: `07580f0a` (test), `27ade982` (production defaults/cleanup). All commits
on this branch; final validation binary SHA-256 is recorded in
`results-opt/phase4/final_ab_resident/meta.txt`.

## 1. Result first

On the same two RX 7900 XTX cards, same model, same prompts, TP=2/EP=2, resident
chunk 256, three alternating A/B pairs against the frozen reference:

| Prompt tokens | Reference median (range), tok/s | Candidate median (range), tok/s | Absolute | Relative |
|---:|---:|---:|---:|---:|
| 1,024 | **2,077.17** (2,072.50–2,101.47) | **2,506.21** (2,501.84–2,508.17) | +429.04 | **+20.65%** |
| 4,096 | **2,032.09** (2,018.25–2,041.74) | **2,468.81** (2,466.57–2,469.66) | +436.72 | **+21.49%** |
| 8,192 | **1,983.22** (1,981.57–1,995.87) | **2,398.65** (2,395.15–2,400.60) | +415.43 | **+20.95%** |

Resident prefill target 2,500+ tok/s is met at 1K (median 2,506.21). Decode is
preserved within run-to-run noise (details §5). Long phase-mode 16K–32K improved
modestly, to about 2.93–3.01K tok/s; the 3,500+ long-prompt, 4,610 parity and
5 s TTFT targets were **not** reached in this phase. No production service was
started or restarted.

## 2. Measured cause of the Krater gap

### 2.1 What is actually comparable

Krater's published 160 gen / 4,610 prompt tok/s / 5.3 s TTFT are author-reported
client-streamed numbers for one Windows RX 7900 XTX plus CPU, Mistral 5 Nano
MXFP4 Basalt, at ~25K context, with MTP/EAGLE-3 for generation. Our baseline
numbers are Linux ROCm, two GPUs, NemoChonk GGUF and no accepted drafter. They are
not an equal-hardware A/B and do not by themselves identify a kernel. The local
`tools/krater_local_probe.py` reproduction (same six write fixtures and
Hamburg read construction, different tokenizer/engine) measured Phase3 baseline
read 24,287 tokens at 10.218 s = 2,376.80 tok/s internal CLI prefill and six-write
average 160.36 tok/s with MTP off. Phase4 reran the same frozen probe seed on the
final candidate (`results-opt/phase4/krater_probe/phase4_results_all.json`):
six write fixtures decoded 400 tokens each at 159.02–162.30 tok/s, average
**161.46 tok/s** (+0.68%); prefill was 3.9–5.8% faster on the five short writes,
while the 1,273-token edit fixture rose 1,782.43 →**2,183.31 tok/s (+22.49%)**.
The 24,287-token read fixture returned the correct Hamburg code and improved
2,376.80 →**2,444.38 tok/s (+2.84%)**, internal prefill 10.218 →**9.936 s
(−2.76%)**, generation 121.85 →**127.15 tok/s (+4.35%)**, 100% expert hits.
These are end-to-end on our own GGUF/TP2 engine, not original Krater; the gap to
the published 4,610 tok/s and 5.3 s remains large on the long read fixture.
Source audit of original Krater (`1058033`) confirmed
its prompt path is already native WMMA: BF16 tile128/tile16, fused ReLU2 plus
quantised intermediate, non-atomic down output with separate combine, device-side
expert plan, register-held-key GDP scan and WGMMA-style attention where heads
match. A complete row-by-row source matrix and corrections to stale prior claims
are in [KRATER_OPTIMIZATION_MATRIX.md](KRATER_OPTIMIZATION_MATRIX.md).

### 2.2 Our baseline profile, not a guess

rocprofv3 kernel+copy trace of our frozen binary, 1K prompt resident chunk256:
503.25 ms profiled window, raw kernel sum 418.05 ms on GPU0 and 416.36 ms on
GPU1; same-agent kernel overlap only 1.8 ms. Both-GPU kernel categories:

| Category | Sum ms (both GPUs) | Share of raw kernel sum |
|---|---:|---:|
| Routed-expert W2, generic `k_mxfp4_wmma_grouped<1,false>` | 352.76 | **42.3%** |
| Dense Q4 WMMA BF16 + FP32 | 151.51 | 18.2% |
| GDP recurrence / conv / norm | 131.84 | 15.8% |
| Routed-expert W1, generic WMMA | 110.88 | 13.3% |
| Norm/wide/all-reduce/attention/router/prep/runtime copies | 55.99 | 6.7% |

Full per-GPU/tool tables are in [PREFILL_BOTTLENECK_ANALYSIS.md](PREFILL_BOTTLENECK_ANALYSIS.md).
The largest bucket was the routed down projection: W1 and W2 have identical MACs
per expert, but baseline W2 averaged ~1.6 ms/call versus ~0.495 ms for W1. It had
only 12 output CTAs per expert group and looped over K/64=64 blocks, synchronising
all 128 threads twice per block and streaming a deep row-strided tile. W1 had 64
short CTAs and only 12 K-blocks.

Measured causes/rejections:

- **Not atomics alone.** A private per-task FP32 W2 output plus fixed-order reduce
  with the generic W2 kernel kept W2 at ~1.55 ms/call and was slightly slower
  end-to-end. The optimisation credited below removes the generic kernel's
  per-K-block CTA barrier/staging bottleneck while preserving exact arithmetic.
- **Dense Q4 is real but smaller:** 18–20% of kernel time; fixed MT=4 used 200
  VGPRs. MT=2 lowers register/LDS pressure (152 VGPRs) and gains ~1.3–1.6%.
  A larger 256-thread, 128-token prototype was ~0.5–1% slower and removed.
- **GDP threshold is not a free win:** forcing the existing WY/scan path at chunk
  256 measured 1,738–1,751 tok/s versus 2,078–2,091 default recurrence. A one-row
  per-warp higher-occupancy recurrence was neutral (2499 vs 2487 at 1K, equal at
  8K) and removed. Recurrence is unchanged at ~20% of final kernel time.
- **Attention is not the 1K bottleneck:** BF16 sparse attention with 8 local
  heads is 18.14 ms both GPUs / 2.2% at 1K (indexer does not trigger below 2048).
- **Inter-GPU traffic is material:** 576 D2D peer copies (288 each direction, 72
  per forward per rank), median ~186 us, ~56 ms per direction across the 1K
  prompt. Shared-FFN output reduction is already overlapped with experts. The
  residual non-kernel gap is ~20%, not all CPU launch cost. We did not merge a new
  communication protocol in Phase 4.
- **Weight/layout and memory methodology:** both engines use gfx1100 WMMA already;
  Krater's FP16/unrounded path and weight packing are further tiles/layout work,
  not a missing scalar-to-tensor upgrade. Our token counts are actual Tekken v15
  counts from the CLI; prefix cache is not used. Larger Krater chunks amortise
  weight reads over more tokens, whereas chunk256 reloads tiles per chunk.

## 3. Implemented changes

1. **Warp-private, order-preserving W2 prefill kernel** — commits `2067d782` and
   fence fix `afa811e3`. `k_mxfp4_w2_wmma_warp_private<MT>` gives each of four
   warps its own 16 output rows and private XOR-8 LDS staging for weights and
   routed-token activations. `__threadfence_block()` + `__syncwarp()` ensure LDS
   visibility; the fence was required for correctness (without it the kernel was
   close but not bit-exact). Each row performs the same K64 block order, WMMA and
   FP32 scale FMA as the generic W2 reference. No GGUF/model change, no second
   weight copy, no accuracy reduction.
2. **Deterministic private FP32 task rows + fixed-order combine** — infrastructure
   started in `f7c07a2b`, completed for W2 default in `27ade982`. The buffered
   per-task rows are stored in the unused tail of `d_moe_inter`; no extra
   full-expert or activation-sized VRAM allocation. Only small inverse task-slot
   arrays are added. `k_mxfp4_w2_partial_reduce` sums local tasks in fixed order
   per token. `STRATA_NC_PREFILL_W2_PARTIALS=0` restores default atomic output.
3. **Default W2 selection** — `27ade982`: warp-private is default on gfx1100 with
   a 64-multiple latent/inter shape; generic remains opt-out and for other
   architectures. `STRATA_NC_W2_WARP_PRIVATE=0` restores old generic kernel.
4. **Dense Q4 MT selection tuned to MT=2** — selector `272056d9`, default and
   rejected prototype cleanup `27ade982`. Existing exact int4×int8 WMMA math and
   K order untouched; only 32-token tiles instead of 64. Opt-in
   `STRATA_NC_Q4_MT=1|2|4`.
5. **Selectable K-sliced experimental W2** — `b5a0df8f`; opt-in
   `STRATA_NC_W2_SLICED=1`. It is faster (≈2,640 tok/s at 1K; a final-selector
   smoke after cleanup measured **2,654.64 tok/s**, single run) but changes FP32
   summation order and fails the bit-parity gate; retained independently
   selectable, **not** default. The smoke confirms the final branch priority
   selects this kernel when explicitly requested with deterministic combine
   still active (`results-opt/phase4/w2_sliced/final_selector.out`).
6. **Regression test and profiling tooling** — `07580f0a` adds analytic GPU test
   `nc_w2_prefill_test`; `tools/analyze_prefill_profile.py` summarises per-agent
   kernel mix, union busy/idle gaps and copy categories. Rejected W1/GDP
   experiments were reverted in `da956c31`; failed Q4 128-token prototype removed
   in `27ade982`, with its experiment commit `9424ae06` retained in history only.

## 4. Final critical-path profile

Same 1K prompt/chunk256, final settings (`prof-prefill-1k-c256-w2wp`): window
423.44 ms (down from 503.25 ms). Raw kernel sum per GPU 338.83 / 345.97 ms;
union busy 337.10 / 344.20 ms; same-agent overlap 1.73 / 1.77 ms; non-kernel gap
86.34 / 79.24 ms. W2 itself fell **179.19 →103.74 ms per GPU** and average
**1,600 →926 us/call**, a 1.73x isolated speedup. Both-GPU final shares:

| Category | Sum ms both | Share | Change |
|---|---:|---:|---|
| Routed W2 warp-private + private reduce | 207.93 (+2.29 reduce) | 30.3% +0.3% | W2 alone −144.8 ms |
| Dense Q4 BF16+FP32 MT2 | 139.91 | 20.4% | ~−8 ms combined vs MT4 trace |
| GDP recurrence/conv/norm | 134.70 | 19.7% | unchanged |
| Routed W1 generic | 109.95 | 16.1% | unchanged |
| Runtime copy/fill + all-reduce add kernels | 37.38 | 5.5% | similar; DMA gap still visible |
| Wide norm/write, attention, S8K prep, router, ReLU2, misc | ~66.8 | ~9.7% | attention 2.6%, others small |

Unprofiled candidate wall at 1K ≈1024/2506=0.4086 s. Raw kernel sum per GPU is
already ~0.338 s; under perfect overlap/removal of all gaps, that measured kernel
mix alone bounds this build near ~3.0K tok/s for this workload. 3.5K requires
wall ≤292.6 ms, below the current kernel busy time, so it needs additional kernel
work plus communication overlap, not scheduling tweaks alone.

## 5. Benchmarks and runtime configuration

Common flags: two GPUs, TP2, ctx8192 resident, BF16 KV, MTP off, CUDA graphs off,
32 CPU threads, temp0, `STRATA_NC_DENSE_Q8=1 STRATA_NC_DENSE_Q4=1`,
`STRATA_NC_TP_SPILL=0`. Resident chunk is explicit 256 for prefill runs; auto
chunk policy and reliable fallback remain unchanged. Logs:
`results-opt/phase4/final_ab_resident/`.

### Decode preserved

- Three alternating raw256 resident chunk192 pairs against frozen reference
  (`final_ab_decode/`): reference 173.03 / 173.45 / 172.90, **median 173.03**
  (range 172.90–173.45); candidate 172.19 / 172.49 / 172.57, **median 172.49**
  (range 172.19–172.57). Delta −0.54 tok/s = **−0.31%**, inside the reference's
  own 0.55 tok/s range; decode is preserved within noise, 100% VRAM hits on all
  six runs. Initial baseline raw256 was also 173.03 (256 tok / 1.474 s).
- Candidate raw1024: 1024 tokens / 5.996 s = **170.62 tok/s**, 100% hits.
- Candidate chat1032+256, chunk192: prefill 1032 tokens / 0.461 s =
  **2,240.01 tok/s**, decode 256 / 1.510 s = **168.87 tok/s**, 100% hits.
  Baseline Phase3 same fixture/chunk192: prefill 1,825.16–1,825.77 tok/s, decode
  170.15–167.41 depending round. Prefill improved ~22.7%; chat decode within ~1%.
- These changes touch only multi-token prefill W2 / Q4 dispatch; decode M=1 uses
  the existing Q4 GEMV and direct-T1 expert kernels with defaults preserved.

### Long phase-mode prefill

Same-session frozen reference once vs candidate twice (`final_phase_ref/`,
`final_phase/`), mixed expert profile, chunk16384, ctx32768, spill72/stage16,
phase residency and fast reload. Candidate reported two values per length:

| Prompt tokens | Ref tok/s | Candidate runs tok/s | Candidate median | Gain |
|---:|---:|---:|---:|---:|
| 16,384 | 2,978.66 | 3,003.04 / 3,026.26 | **3,014.65** | +1.21% |
| 28,650 | 2,856.26 | 2,939.26 / 2,949.47 | **2,944.37** | +3.08% |
| 32,700 | 2,826.77 | 2,927.54 / 2,932.59 | **2,930.07** | +3.65% |

These gains are smaller than resident; this is a scouting comparison (reference
one run, candidate two), not three alternating pairs. Phase mode spends much time
on staged experts/H2D and higher-MT W2; priority order from the resident trace
does not transfer unchanged. Candidate still did not reach 3,500+ long-prompt
throughput or 5 s ~25K TTFT. No spill/phase policy default was changed.

### VRAM and host

Resident final load: dense accounted **1.23 GiB/GPU**, KV+scratch reported
**0.17 GiB/GPU**, EP resident expert pool **22.31 GiB/GPU**, 100% expert hits.
Reference same slot had KV+scratch 0.14 GiB; inverse-slot arrays/launch-stack
variance is small; no second expert copy or reduced context. Phase run:
dense 1.23 GiB, KV+scratch 4.94 GiB, EP 17.43 GiB, loaded in 34.03 s vs ref
34.31 s. Host remains Threadripper 3970X/125 GiB; no CPU experts are active in
the resident default. Per-GPU VRAM/power telemetry is in each final output
directory. Original GGUF files were never written.

## 6. Numerical correctness

- `ctest --output-on-failure`: **5/5 passed** — `nc_tier_policy_test`,
  `nc_tp_phase_policy_test`, `nc_idx8_test`, `nc_tp_ar_stress`,
  new `nc_w2_prefill_test`. The new GPU test uses all-unit E2M1 weights with
  E8M0=127, five token constants spanning clamped-ReLU2 values, checks every one
  of 768 latent columns against analytic CPU values, and repeats bit-identically.
- Teacher-forced suite, 890 positions, six prompt families, chunk256,
  `STRATA_NC_DET_W2=1`, no WY override. Comparison of **default warp-private W2
  + private deterministic combine vs generic W2 + generic private combine**
  (both this binary; only W2 kernel selector differs):
  **top-1 / top-5 / top-10 agreement 1.0, KL both directions 0.0, abs error mean
  and max 0.0, cross-entropy delta 0.0** (`w2_warp_private/numerics_256_private.json`,
  final binary SHA `f652a242…` at that gate). First un-fenced attempt differed
  (~99.66% top-1) and motivated the explicit LDS fence; never enabled unfenced.
- K-sliced experimental path (atomic generic ref vs K-sliced): top-1 0.997753,
  top-5 overlap 0.89079, KL A→B mean 0.001728, B→A 0.001814, symmetric max
  0.25465, abs max 8.47. Not bit-parity; remains opt-in and is not the validated
  reference. This is a precision/ordering tradeoff even though throughput is
  higher. Private combine makes repeats deterministic but does not restore old
  summation order.
- Q4 MT=2 changes scheduling only. Final binary SHA `32121776502c…`, same
  890-position suite, reference MT=4 vs candidate MT=2: **top-1/5/10 =1.0,
  KL=0 both directions, abs mean/max=0, CE delta=0**
  (`final_numerics/q4_mt4_vs_mt2.json`). Both gates used the final defaults for
  W2 and its deterministic combine; only the selector under test varied.

## 7. Column-major W2 integration status

Not migrated to production. All routed experts remain in the original row-major
GGUF-derived pool used by seven consumers, decode, upload, spill/phase reload and
CPU-compatible copies. Phase3's striped 128×32 column prototype and real T=1
91.333% zero fraction remain valid isolated evidence (1.65–1.84x at 75–90%
zeros) but Q8 activation cells change numerics and full consumer migration risks
decode regression for a small busy share. The Phase4 prefill win is independent
of that layout: it speeds the existing MXFP4 row format and preserves bytes.
No second permanent expert pool was allocated; original GGUF unchanged.

## 8. Rejected experiments (measured)

| Experiment | Result | Decision |
|---|---|---|
| Atomic-free generic W2 only (`W2_PARTIALS=1`, old kernel) | W2 1,552 us unchanged; 1K 2055 vs 2083 tok/s (-1.3%) | Hypothesis rejected; private combine kept only as deterministic infrastructure |
| K-sliced W2 | 2637–2642 tok/s at1K, +26–27% vs baseline; quality changed vs exact path | Experimental opt-in, not default |
| 256-thread 128-token Q4 tile W8 | 2619–2624 vs 2637–2640 sliced-control at1K; 4096/8192 also ~0.5–1% slower | Removed from final tree |
| Q4 `__launch_bounds__(128,4)` forced occupancy | Two runs 2499–2502 / 2469–2474 / 2401–2403 vs final baseline medians 2506 / 2469 / 2399 tok/s: 1K slightly worse, other lengths within noise | Reverted `bb53f635`; no claimed gain |
| W1 warp-private | 2410 vs 2487 base at1K (-3.1%); all lengths slower | Reverted `da956c31`, removed |
| GDP one-row/warp 256 threads | 2498.5 vs2487.3 at1K neutral, equal 4K/8K | Removed; latency hiding didn't beat extra normalization work |
| Force WY/scan at chunk256 (`WY_MIN_T=0/128`) | 1738–1751 vs2078–2091 tok/s | Keep default recurrence threshold for small chunks |
| Larger resident spill trade from Phase3 | chunk384/512 spill improves prefill but decode ~153 vs166+ | Not enabled by default; phase mode explicit only |
| Prior Phase3 rejects unchanged | Q4 NW variants, fused norm+GEMV, graphs, MTP/EAGLE, row-Q8, direct peer ring | Not retried without new hypothesis |

## 9. Remaining bottlenecks and realistic ceilings

1. **W2 still ~30%** after 1.73x isolated gain. Krater-style 128-row tile/pre-scaled
   BF16/FP16 operands/register double-buffer could raise absolute TFLOPS further,
   but changes rounding and layout; K-sliced is the fast experimental option.
2. **GDP recurrence ~20%** is sequential over T and one 128-thread CTA per CU.
   Porting Krater's full register-held-key wide scan (with its required
   preprocessing/decay layout) is the main unported matrix-unit-free compute
   opportunity; a naive extra-occupancy clone was neutral.
3. **Dense Q4 ~20%**: MT2 occupancy win only ~1.5%; next step is a genuinely
   different tile with register prefetch/double buffering or a validated FP16
   unrounded path, not another fixed-M tweak.
4. **W1 ~16%** already streams at high effective bandwidth; private copy was
   slower. Larger/shared tile or pre-scaled operands would need bit-quality work.
5. **Communication/gaps**: ~87 ms non-kernel in profiled 1K, dominated in part by
   ~186 us peer DMA copies. Mixer-AR overlap with independent routed-expert work,
   fewer synchronisations or Krater-like replicated compute could recover part of
   this. No unmeasured speedup is claimed.
6. **Long context:** attention/indexer at 8K–128K, phase transition ~400 ms and
   spill bandwidth were not re-traced end-to-end in this phase. Real 64K/128K
   runs were not demonstrated; configured context capacity was not changed.
   Krater's 4,610 is an author figure on a different model/runtime. Reaching it
   plausibly needs Krater-native tiles/layouts/FP16 plus overlap work well beyond
   the two kernels changed here. A conservative near-term ceiling for this exact
   code path is ~3.0K resident from measured busy time; long-prompt ceiling needs
   a new ceiling trace after kernel changes, not extrapolation.

## 10. Recommended runtime configuration

- Default build on gfx1100: warp-private W2 + deterministic private combine + Q4
  MT=2 are active automatically. Recommended resident flags:
  `STRATA_NC_DENSE_Q8=1 STRATA_NC_DENSE_Q4=1 STRATA_NC_TP_SPILL=0
  STRATA_NC_TP_PHASE_RESIDENT=0`, explicit `--chunk 256` for prefill-heavy work
  when the load fits (auto remains conservative 192/fallback), MTP/graphs off.
- For decode-only, keep reliable chunk/auto; new code does not enter M=1 paths.
- Speed research option: `STRATA_NC_W2_SLICED=1` selects the K-sliced kernel
  (~+5% prefill over default, ~2.64K at1K) with the stated numerical difference;
  do not describe it as bit-exact or enable it where strict reference parity is
  required. `STRATA_NC_W2_WARP_PRIVATE=0` restores the original generic kernel;
  `STRATA_NC_PREFILL_W2_PARTIALS=0` restores atomic output (not deterministic).
- Long prompts: existing phase spill72/stage16/chunk16384 mixed profile works;
  do not enable spill for short decode because of its decode cost.

## 11. Reproduction pointers

Scripts used are mirrored in `rdna3/nemochonk-tp/tools/phase4/` with server paths.
Key server artifacts: `results-opt/phase4/baseline/`, `gdp_toggle/`, `w2_partials/`,
`w2_sliced/`, `w2_warp_private/`, `q4_mt/`, `final_ab_resident/`,
`final_ab_decode/`, `final_phase/`, `final_phase_ref/`, `final_decode/`,
`prof-prefill-1k-c256/`, `prof-prefill-1k-c256-w2wp/`. Trace CSVs are server-side;
docs quote immutable measured values. No original Krater source was modified;
Windows-only Krater was not executed natively on Linux (source audit and our
standalone kernels only). Client-observed independent TTFT was not measured in
this phase: reported prefill times are engine-internal `pp` timers, not a
substitute claim for client TTFT.
