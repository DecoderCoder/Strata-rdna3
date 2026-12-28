# Phase 5 progress checkpoint

Updated: 2026-12-28 (late)

## Git / artifacts

- Branch `perf/nemochonk-phase`; frozen Phase 4 reference binary on server
  `build-nemochonk-phase-compact/results-opt/phase5/ref-fdce685c`, SHA-256
  `32121776502c8ed1dfe6395f0e53a16d5f744054f032fd515c1195184932f72a`.
- Commits pushed to fork: `57ee50aa` (selectable benchmark/frozen fixtures),
  `6f5d4aa8` (native FP16 kernels + W2 correctness fix + tests/microbench).
  Docs/tuned presets commit follows.
- Production engine/UI services stayed stopped; original GGUF files untouched.
- Server GPU0 PCIe loss incident (`0000:23:00.0`) recovered by active-user
  manager reboot + Wake-on-LAN; both GPUs present, post-reboot journal clean.

## Frozen Hamburg fixture

- Prompt SHA-256 `a61a7c4239e4609abb9757cbc5d97e4d7b9889405a9389d33aa172bfcb5544a1`
  (95,133 bytes), expected engine token count 24,287, expected answer `34236`.
- Legacy seed 4242 reproduction verified byte-identical to frozen prompt and
  against original Phase4 probe sources on the server; read-only uses the
  same frozen bytes as full suite.

## Measurements

- Frozen ref binary original chunk512/spill16/stage10/phase-off: 9.883 s =
  2,457.5 tok/s, peak VRAM23.862 GiB, RSS6.038 GiB; warm greedy rerun 9.924 s =
  2,447.3 tok/s, retrieval34236 true.
- Corrected candidate BF16 reference sweep: original 2,485.1; chunk1024
  2,855.1; chunk2048 spill24 3,097.8; chunk8192 spill52 2,809.7; chunk16384
  spill72 2,792.2 tok/s; chunk4096 spill36 failed phase `hipMemCreate(ext) OOM`.
- Tuning (greedy gen64): chunk2048 spill20 3,290.6 but retrieval false
  (repeated question), rejected as valid baseline; chunk2048 spill18 auto
  fallback actual chunk128 1,324 tok/s (recorded); chunk4096 spill40/stage12
  **3,042.0 tok/s, retrieval34236 true = fastest valid baseline**; chunk8192
  spill46/stage16 2,856.5 retrieval true. Presets updated accordingly; `fastest`
  aliases chunk4096 spill40/stage12.
- FP16 real-prompt variants on chunk4096/spill40 (greedy gen64):
  - `fp16_tile128` (mode3, BF16 inter): 7.443 s = 3,262.9 tok/s, retrieval true.
  - `fp16_tile64` (mode1, BF16 inter): 7.749 s = 3,134.4 tok/s, retrieval true.
  - `fp16_tile64_unrounded` (mode2): 7.684 s = 3,160.6 tok/s, retrieval true.
  - `fp16_tile128_unrounded` (mode4): 7.391 s = 3,286 tok/s but retrieval false
    (garbage/repeated output; temp1 also bad) -> rejected/experimental only.
- Microbenchmark `results-opt/phase5/microbench_initial.csv`: tile128 at
  128-token groups ~75-77 TFLOPS useful vs BF16 ~43-47; loses at 4-32 token
  groups; analytic sample rel err <=5e-5. See PHASE5.md table.
- Real profiles under `results-opt/phase5/profiles/` (both GPUs):
  Hamburg original window10.572 s; fastest chunk4096 8.745 s; chunk16384
  9.500 s; synthetic28650 10.583 s. Fastest: kernel union5.41 s/GPU (61.9%),
  copy exposed1.45-1.97 s/GPU, residual idle1.36-1.89 s/GPU. Raw kernel
  categories per GPU: denseQ4~1.23 s, attention0.63, W1+W2~1.12, sparse
  indexer+topk+sort~1.04, GDP0.53, norm0.33, hipblas0.31. Full tables in
  LONG_PREFILL_PROFILE.md.
- GPU tests: `nc_fp16_prefill_test` PASS all five modes (100 tokens x768,
  deterministic, partial tile); `nc_w2_prefill_test` PASS after W2 fix.

## Accepted / rejected

- Accepted experimental: FP16 tile64 (modes1/2) and FP16 tile128 with BF16
  intermediate (mode3); default remains corrected BF16 reference mode0.
- Rejected: tile128 + unrounded FP16 intermediate (mode4) on real-prompt
  retrieval failure; chunk2048 spill20 as fastest baseline due deterministic
  retrieval failure despite highest prefill rate; chunk4096 spill36 due phase
  OOM; tile64 MT8 four private activation copies/old warp-private MT>1 OOB
  layout replaced with shared activation (LDS <=26 KiB).
- Existing Phase4 warp-private W2 OOB for MT>1 fixed; MT1 path preserved.

## Pending validation / next actions

- 890-position teacher-forced mode3 completed (`numerics_tile128.json`):
  top1 0.95169, KL sym mean0.1094, mean abs logit error0.547, max13.07, CE
  delta -0.0133; repeat (`numerics_tile128_repeats.json`) mode3/ref top1
  0.95281, KL sym0.1566, CE delta -0.0031 while ref self-repeat noise top1
  0.98202, KL sym0.0456. Mode3 therefore changes numerics beyond noise and
  remains opt-in experimental only. Long-prefill positions still pending.
- Final validation recorded: CTest 6/6 with LD_LIBRARY_PATH; resident A/B
  valid medians ref 2494.35/2467.53/2397.89 vs cand 2493.62/2464.35/2395.08
  tok/s (two complete pairs + valid samples; one ref and one cand OOM-fallback
  pairs recorded); decode raw256 170.93, raw1024 169.39, chat prefill2227.46/
  decode168.11; phase 16K/28.65K/32.7K 2905.9/2781.4/2754.9 tok/s corrected;
  six-task average160.45 tok/s and edit prefill2175.46; all artifacts under
  results-opt/phase5/final_*.
- Still pending: dedicated long-prefill position labels beyond the 890-position
  prefix4096 run, root-cause mode4, hardware telemetry/monitoring, next-phase
  denseQ4/sparse-indexer/attention/GDP/copy optimizations.
- Root-cause/reject mode4 real-weight failure; next phase optimization targets
  dense Q4, DSA indexer/top-k/sort, attention, GDP, copy/host gaps (expert
  kernels alone cannot reach 4K/5.3s).
- Sync local commit to server working tree (`git fetch contribution` + reset
  or fast-forward after clean), keep src-krater/src-next untouched, push docs.
