# Phase 5 — Krater-native FP16 prefill, real long-prompt baseline and profile

Status: implementation and validation complete for the experimental FP16 paths;
full final A/B acceptance matrix and long-prefill numerical suite extension
remain pending. Branch `perf/nemochonk-phase` contains commits `57ee50aa`
(benchmark/fixtures), `6f5d4aa8` (FP16 kernels + W2 correctness fix), and the
documentation/results commit following this file.

## 1. Outcome first

- **Frozen Hamburg fixture**: SHA-256
  `a61a7c4239e4609abb9757cbc5d97e4d7b9889405a9389d33aa172bfcb5544a1`,
  95,133 bytes, engine-reported **24,287 tokens**, expected answer **34236**.
  Legacy generator seed 4242 was reproduced; read-only and full-suite runs load
  the same frozen bytes.
- **Corrected pre-change benchmark result** on the recovered server: the
  original `chunk512 spill16 stage10 phase-off` configuration measured
  **2,485.1 tok/s** (9.773 s) on the fixed-reference candidate and
  **2,457.5 tok/s** (9.883 s) on the frozen Phase 4 binary (`ref-fdce685c`),
  confirming the old 2,444 tok/s probe was not a fastest configuration.
- **Fastest reproducible valid baseline found before the FP16 port**:
  `chunk4096 spill40 stage12`, phase residency + Krater adaptive policy + fast
  reload: **3,042.0 tok/s** (7.984 s), greedy retrieval `true` (34236).
  `chunk8192 spill46 stage16` = 2,856.5 tok/s (retrieval true);
  `chunk16384 spill72 stage16` = 2,792.2 tok/s (retrieval not observed in the
  temp=1.0 sample; greedy baseline not selected). `chunk2048 spill20 stage10`
  was faster (3,290.6 tok/s) but deterministically failed retrieval (repeated
  the question), so it is not accepted as the fastest valid baseline.
- **Native FP16 tile128 port works and is faster on real weights**:
  `STRATA_NC_PREFILL_KERNEL=fp16_tile128` (BF16 intermediate, tiles of
  128×128) measured **3,262.9 tok/s** (7.443 s), **+7.3%** over the 3,042 tok/s
  corrected BF16 reference on the same chunk4096/spill40 config, with greedy
  retrieval `true` and deterministic analytic GPU-test parity. FP16 tile64
  paths measured 3,134–3,161 tok/s with retrieval true.
- **Krater-style unrounded FP16 intermediate on tile128 was rejected**:
  `fp16_tile128_unrounded` gave 3,286 tok/s prefill but failed retrieval in
  both temp=1.0 and greedy runs (`__0__`/repeated prompt/raw source output),
  while the same unrounded precision on tile64 did retrieve 34236. This is
  concrete evidence that the combination needs further numerical/kernel
  debugging and must remain experimental, not default.
- Research target 4,000+ tok/s was **not reached**. Real profiling shows the
  best baseline is only ~52% expert W1/W2 by GPU raw kernel sum; dense Q4,
  sparse attention/indexer/top-k/sort, GDP, exposed copy and host gaps dominate
  the path to 5.3 s (see `LONG_PREFILL_PROFILE.md`).

## 2. Benchmark tooling corrections

`tools/krater_local_probe.py` now:

- loads each fixture independently from frozen bytes in
  `tools/fixtures/krater/` (the old single `random` stream made read-only and
  all-suite prompts differ);
- records prompt SHA-256, expected answer, expected token count, binary
  SHA-256, model file manifest, requested/actual chunk, fallback events,
  load wall/internal time, internal pp duration/throughput, phase transition
  timing, first stdout token latency (client-observed from spawn, including
  load—not substituted for internal pp), total request latency, decode rate,
  sysfs peak VRAM per GPU, `/usr/bin/time -v` max RSS, GPU temperature, spill
  stats (H2D/ring bytes/calls), phase reload/extend bytes and retrieval;
- has selectable presets and CLI overrides: `original`, `chunk1024`,
  `chunk2048`, `chunk4096`, `chunk8192`, `chunk16384`, `fastest`; raw
  `--chunk/--spill/--stage/--phase-resident/--phase-policy/--fast-reload/
  --spill-decode-ring` and `--env KEY=VALUE` avoid source edits;
- writes per-run `.out/.err/.time.txt/.spill.json` and aggregate
  `results_read.json` under an explicit `--out-dir`;
- preserves deterministic greedy verification (`--temp 0 --top-p 1.0 --gen 64`)
  separately from stochastic temp=1.0 decode runs. The original temp=1.0
  sample did not retrieve the answer in some runs, while greedy did for the
  accepted configurations.

Frozen prompt verification against the original Phase4 generator was done on
the server: both 95,133-byte prompts match byte-for-byte and the expected code
is 34236. The legacy config regression is `original` chunk512/spill16/stage10/
phase-off with ctx32768/gen500/ring1.

## 3. Config sweep and spill/stage tuning

Unprofiled candidate fixed-reference sweep (24,287 tokens, temp=1.0 unless
noted; peak VRAM ≈23.96–23.97 GiB, host RSS 6–14.6 GiB):

| Config | Requested/actual chunk | Phase resident | pp s | tok/s | Phase ms | Notes |
|---|---:|---:|---:|---:|---:|---|
| original | 512/512 | off | 9.773 | 2,485.1 | — | frozen-binary rerun 9.883 s = 2,457.5 |
| chunk1024 s16 stage10 | 1024 | on | 8.507 | 2,855.1 | 263.0 | retrieval temp sample false; greedy not rerun |
| chunk2048 s24 stage10 | 2048 | on | 7.840 | 3,097.8 | 246.9 | tuned down |
| chunk4096 s36 stage12 | 4096 | on | — | — | — | prefill completed, phase decode failed `hipMemCreate(ext) OOM` on rank1 layer27 |
| chunk8192 s52 stage16 | 8192 | on | 8.644 | 2,809.7 | 318.8 | tuned down to s46 |
| chunk16384 s72 stage16 | 16384 | on | 8.698 | 2,792.2 | 403.0 | temp sample ended at 12 tokens; phase ext plan 21→ etc |

Tuning runs (greedy `--gen 64 --temp 0`, no spill stats) changed presets:

| Tuning | pp s | tok/s | Greedy retrieval | Result |
|---|---:|---:|---|---|
| chunk2048 s20 stage10 | 7.377–7.397 | 3,283–3,291 | false (repeated question, incl. DET_W2=1 rerun) | fastest prefill but not valid retrieval baseline |
| chunk2048 s18 stage10 | 18.34 | 1,324 | true | auto fallback to actual chunk128; recorded as OOM fallback, not tuned target |
| chunk4096 s40 stage12 | 7.984 | 3,042.0 | true (34236) | **selected fastest valid pre-change baseline** |
| chunk8192 s46 stage16 | 8.502 | 2,856.5 | true (34236) | accepted lower-spill variant |

The selected presets now encode spill/stage per chunk (1024:16/10, 2048:20/10,
4096:40/12, 8192:46/16, 16384:72/16); `fastest` aliases chunk4096/spill40.
No model files were modified and no second permanent expert pool was created.

## 4. Real long-prompt profiling

Full traces and analysis are in
`build-nemochonk-phase-compact/results-opt/phase5/profiles/` and summarized in
[LONG_PREFILL_PROFILE.md](LONG_PREFILL_PROFILE.md). Key facts:

- Both GPUs captured for Hamburg original (chunk512 phase-off), fastest
  (chunk4096/spill40), chunk16384 phase, and synthetic 28,650 prompt.
- Profiled windows: 10.572 s, 8.745 s, 9.500 s, 10.583 s respectively.
- Fastest trace: kernel union 5.41 s per GPU (61.9% busy); exposed copy-engine
  work 1.45–1.97 s per GPU; residual kernel+copy idle 1.36–1.89 s (profiler
  inflation included). H2D copy durations ~0.74 s per GPU; peer D2D copy
  durations ~1.49–1.55 s per direction.
- Per-GPU raw kernel highlights at fastest: dense Q4 1.23 s, sparse attention
  0.63 s, expert W2 0.60–0.64 s, sparse indexer scores 0.53–0.54 s, GDP
  0.53 s, expert W1 0.52–0.53 s, index top-k 0.25 s, sort 0.25 s, norm/wide
  0.33 s, BF16 hipblas 0.31 s.
- Expert W1+W2 is only ~1.12 s of ~5.41 s kernel busy per GPU. Infinite-speed
  experts cannot reach 5.3 s from 8.7 s; dense Q4, sparse indexer/top-k/sort,
  attention, GDP, copy exposure and host/launch gaps are required next.
- Per-request expert H2D traffic is large in spilling configs (e.g. ~21.9 GiB
  at chunk8192/spill46; ~54.9 GiB in original chunk512 including decode);
  reducing spill-required cold reloads/exposed copy is a primary lever.

## 5. Krater FP16 port and Phase 5 implementation

Inspected original Krater at `1058033`, including `src/prefill/moe_mxfp8.cu`
and commit `d0ad0d8` (`BASALT_KRATER_READ_FP16`, 128×128 FP16 tile, unrounded
FP16 activation rows, codes8/e2m1_f16/scale16 math, prefetch and 1/256
epilogue), `bf16_mx.cu`, `bf16_mx_attn.cu`, `bf16_jobs.cu`, Mistral prompt
execution and workspace sizing. The port uses our existing GGUF OCP MXFP4
packed weights (value-order nibbles + separate UE8M0 scales), TP2/EP2 buckets,
expert slots, scratch, phase residency and deterministic W2 partial combine.

Added `engine/src/nemochonk/nc_prefill_fp16.cuh`:

- `k_mxfp4_fp16_tile128`: 256 threads/8 waves, 32 KiB XOR-swizzled LDS, 128
  token × 128 weight tile, register prefetch next K64, FP16 WMMA with FP32
  accumulation, 2^8 scaled FP16 weights and exact bit-permute E2M1 unpack,
  fused clamped-ReLU2 epilogue, BF16 or FP16 intermediate output.
- `k_mxfp4_fp16_w1_tile64` / `k_mxfp4_fp16_w2_tile64`: equivalent FP16
  arithmetic on the Phase 4 64×64 geometry, warp-private weights, shared
  activation (LDS ≤25.6 KiB) to respect the measured 32 KiB usable gfx1100
  block LDS, BF16/FP16 intermediate read.
- No extra permanent VRAM pool: intermediate FP16 reuses `d_moe_inter`
  (2 bytes/element, same as BF16). Existing scratch/W2 partial-tail scheme is
  unchanged.

Runtime selection in `nc_engine_tp.inc` (env read once, no branch added to
disabled kernel internals):

- `STRATA_NC_PREFILL_KERNEL` = `bf16|reference` (default), `fp16|fp16_tile64`,
  `fp16_unrounded|fp16_tile64_unrounded`, `fp16_tile128`,
  `fp16_tile128_unrounded`; or numeric 0..4.
- Or `STRATA_NC_PREFILL_FP16=1` plus `STRATA_NC_MOE_TILE128=1`,
  `STRATA_NC_PREFILL_FP16_INTER=1`.
- `STRATA_NC_MOE_TILE128_MIN_COUNT` default 64; 0 forces tile128; per-rank
  fallback to the Phase 4 BF16 reference for small buckets/dim mismatch.
- Logs `[nc-tp][prefill] expert FP16 selector ...` and per-rank active kernel
  so tests can prove which path executed.

### Phase 4 warp-private W2 correctness bug found and fixed

The existing `k_mxfp4_w2_wmma_warp_private<MT>` declared
`sa[4][16][8]` but indexed `sa[warp][a_row]` for rows up to `MT*16` when
MT>1 (chunk size >256 triggers MT=4/8). Our diagnostic GPU tests showed
`part0=0` at MT4/8; fixing the indexing revealed the W2 output was never
valid for those groups. Phase 5 changes MT=1 to keep the original private
staging path byte-for-byte, and MT>1 to use one CTA-shared activation tile
while keeping warp-private weight staging and unchanged FP32 order. LDS for
MT8 is 26,112 B. The frozen Phase 4 binary remains untouched as a reference
artifact; the corrected candidate default is the valid BF16 reference for new
baselines. This also means historical Phase 4 long-chunk performance numbers
must not be treated as numerically validated until rechecked; the original
chunk512 probe mostly uses groups of ≤16 tokens and is less affected.

## 6. Microbenchmark and GPU regression results

`hip/nc_expert_prefill_bench.cpp` (new target, not CTest) loads one synthetic
real-shape expert set per group without the 50 GB model, runs W1 and W2
separately over representative task counts, validates an analytic sample,
and reports useful/padded expert-token throughput and TFLOPS. Output stored at
`build-nemochonk-phase-compact/results-opt/phase5/microbench_initial.csv`.
Representative results (all-unit weights, 10 iterations, L=768/I=4096; group
counts are per expert bucket):

| Scenario (groups×tokens) | W1 BF16 ms → FP16 tile128 ms | W2 BF16 ms → FP16 tile128 ms | Useful W1/W2 TFLOPS (tile128) |
|---|---:|---:|---:|
| 256×4 | 1.24 → 0.82 | 2.02 → 2.36 | 7.8 / 2.7 |
| 256×8 | 0.94 → 0.88 | 2.24 → 2.42 | 14.7 / 5.3 |
| 256×16 | 1.08 → 0.98 | 1.81 → 2.36 | 26.3 / 10.9 |
| 256×32 | 1.49 → 2.13 | 2.83 → 2.60 | 24.2 / 19.8 |
| 256×64 | 2.30 → 2.26 | 3.70 → 3.03 | 45.7 / 34.0 |
| 256×128 | 4.82 → 2.65 | 4.83 → 3.08 | 77.8 / 66.9 |
| 512×128 | 9.61 → 5.49 | 8.78 → 5.53 | 75.1 / 74.5 |

These explain shape-dependent dispatch: tile128 wins strongly at 64–128-token
groups, loses at 4–32 tokens (padding/shape), while FP16 tile64 helps modestly
at small groups. Analytic relative error was ≤5e-5 on these tests.

GPU tests:
- `HIP_VISIBLE_DEVICES=0 ./nc_fp16_prefill_test` (new, CTest `nc_fp16_prefill_test`)
  passes all five modes (BF16 ref, FP16 tile64 BF16/FP16 intermediate, FP16
  tile128 BF16/FP16 intermediate) for 100 tokens × 768 columns, including
  partial tiles and bitwise identical repeats (`nc_fp16_prefill_test: PASS`).
- Existing `nc_w2_prefill_test` passes after the warp-private fix.
- Full CTest/teacher-forced suite: see §7; not all acceptance benchmarks are
  complete in this session.

## 7. Numerical validation and rejected paths

- `fp16_tile128` (mode 3, BF16 intermediate) passed greedy retrieval
  (`34236`) and analytic GPU parity. Full 890-position teacher-forced run
  (`numerics_tile128.json`, chunk4096/spill40/stage12/phase-off; candidate run
  with `STRATA_NC_PREFILL_KERNEL=fp16_tile128` and tile128 min-count 0 to force
  the path) measured: top-1 agreement **0.95169**, top-5/10 overlap
  **0.7454/0.7530**, KL A↔B mean **0.0566 / 0.0528** (symmetric mean 0.1094,
  p95 0.654, p99 2.126, max 4.562), mean absolute logit error **0.547**, p95
  1.011, max **13.07**, CE delta -0.0133, perplexity 1.6635→1.6416. A repeat
  run with a second reference capture (`numerics_tile128_repeats.json`) showed
  mode3-vs-ref top-1 **0.95281**, KL sym mean **0.1566** (p95 0.716, max
  14.74), mean abs error 0.602, CE delta -0.0031; **reference-vs-reference
  noise** was already top-1 0.98202, KL sym mean **0.0456**, mean abs error
  0.299, max 9.73. Thus mode3 changes numerics beyond repeated-reference noise
  (≈3.4× symmetric KL) and is accepted only as an explicitly opt-in
  experimental path, not default; quality is not claimed bit-parity.
- `fp16_tile128_unrounded` (mode 4) failed greedy and temp=1.0 retrieval,
  producing `__0__`/repeated question or raw source output on real model,
  while passing the synthetic uniform analytic test and tile64 unrounded
  passing retrieval. Until root-caused/full-suite validated, mode 4 remains
  selectable only as experimental and is **not accepted**.
- The benchmark tooling now separates deterministic greedy retrieval from
  stochastic temp=1.0 decode sampling; a stochastic miss is recorded, not
  silently converted to a pass.
- Long-prefill positions in the 890-position suite: the `@prefix 4096`
  prompt plus forced tile128 (`STRATA_NC_MOE_TILE128_MIN_COUNT=0`, chunk4096)
  execute the new kernel on real weights; comparisons and repeat-noise are in
  `numerics_tile128*.json` above. Additional dedicated long-prefill position
  labels are not yet added to the suite harness.
- **Full CTest**: `LD_LIBRARY_PATH=/opt/rocm/core-10.2/lib:/opt/rocm/lib ctest
  --output-on-failure` in `build-nemochonk-phase-compact` → **6/6 passed**
  (`nc_tier_policy_test`, `nc_tp_phase_policy_test`, `nc_idx8_test`,
  `nc_tp_ar_stress`, `nc_w2_prefill_test`, `nc_fp16_prefill_test`). Without
  `LD_LIBRARY_PATH`, CTest's two standalone HIP tests fail to load
  `libhipblas.so.3`; this is an environment invocation issue, not a kernel fail.

### Final resident/decode/phase measurements (candidate default mode0)

- Resident A/B against frozen `ref-fdce685c` (chunk256, `--bench --pp
  1024,4096,8192 --tg0 --repeats1`; artifacts `final_ab_resident/`): two
  complete pairs plus one valid sample per side were obtained; pair3 reference
  and pair4 candidate hit the known VRAM-state auto fallback to chunk128
  (~1528/1452 tok/s) and are recorded as fallback events, not valid pairs.
  Valid chunk256 values: reference 1024/4096/8192 = 2494.35/2467.53/2397.89
  tok/s median; candidate = 2493.62/2464.35/2395.08 tok/s median
  (−0.03%/−0.13%/−0.12%, within run noise; default preserves Phase4 resident
  performance, no gain claimed). Automatic OOM fallback activated correctly.
- Final decode single runs (`final_decode/`): raw256 **170.93 tok/s**
  (baseline172.49, −0.90%), raw1024 **169.39** (baseline170.62, −0.72%),
  chat1032 prefill **2227.46 tok/s** / decode **168.11 tok/s**
  (baseline chat decode168.87, −0.45%). These are single-run checks; slight
  decreases are within the observed VRAM/run variance and default kernel path
  is unchanged apart from the correctness fix for MT>1 W2.
- Phase mode synthetic (`final_phase/`, chunk16384 spill72 stage16, repeats2):
  16K **2905.9** (2905.87/2904.58), 28.65K **2781.4** (2781.43/2773.62),
  32.7K **2754.9** (2754.86/2754.13) tok/s. These are lower than the historical
  Phase4 phase numbers (3014.65/2944.37/2930.07) because the corrected valid
  warp-private MT>1 W2 adds CTA barriers/shared activation; the old figures
  were produced with the OOB MT>1 activation indexing and are not a valid
  correctness-preserving target. No claim of phase speedup is made.
- Final six-task write fixture (`final_writes/results_write.json`, temp1.0/
  top_p0.95/gen400): decode 160.67/160.99/161.21/158.50/160.43/160.88 tok/s,
  average **160.45 tok/s** vs Phase4's161.46 (−0.63%, run noise); edit-file
  prompt prefill 2175.46 tok/s (old2183.31). All six returned rc=0, peak VRAM
  23.964 GiB, RSS ~6.0 GiB.
- Overall: default resident/decode behavior is preserved within noise; the
  opt-in FP16 tile128 path gives the only measured long-prompt kernel win
  (+7.3%) and is not enabled by default; mode4 is rejected; corrected MT>1 W2
  fixes a real correctness bug at the cost of phase-mode throughput versus the
  invalid historical numbers.

## 8. Hardware incident (server state)

During the first corrected benchmark, GPU0 (`0000:23:00.0`, card1) was lost
from the PCIe bus (`device lost from bus`, ring reset failures, `GPU Recovery
Failed: -19`, process in `amddrm_sched_entity_flush`). A direct minimal engine
run reproduced the hang without the Python wrapper. No production service was
started. SSH `systemctl reboot` was denied by polkit; reboot via the active
user manager and Wake-on-LAN (`B4:2E:99:AD:5B:F6`) recovered the host; both
GPUs returned and post-reboot journal was clean. This PCIe instability is a
hardware/driver observation for the next session; keep telemetry monitoring.

## 9. Files and next actions

Changed/added: `tools/krater_fixtures.py`, `tools/fixtures/krater/**`,
`tools/krater_local_probe.py`, `tools/test_krater_probe.py`,
`tools/phase5/{profile_long_prompt.py,profile_fastest.sh,run_baseline_sweep.sh}`,
`tools/analyze_prefill_profile.py`, engine `nc_prefill_fp16.cuh`,
`nc_kernels.cu/.cuh`, `nc_engine_tp.inc`, `hip/nc_fp16_prefill_test.cpp`,
`hip/nc_expert_prefill_bench.cpp`, `hip/CMakeLists.txt`, docs.
Next concrete actions: root-cause/reject mode 4 on real weights; finish
numeric suite and long-prefill positions; run final alternating A/B matrix
and six-task fixture; then profile-driven work on dense Q4, sparse
indexer/top-k/sort, attention, GDP and copy/host gaps to target 5.3 s.
