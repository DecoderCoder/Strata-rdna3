# Phase 11.7 — Native T=2–6 speculative verification

Engine commit `c7ec2b39` on top of `c1e58dfe`. Server HIP release build, two RX 7900 XTX (gfx1100), TP2/EP2. The primary target was Uncensored MXFP4_MOE with the shared stock EAGLE-3 v9 overlay. BF16 KV, profile C, context 8192, chunk 192, spill 46, stage 16, ring enabled, mixed expert profile, graphs disabled. No model changes.

## How to use it

Keep `--mtp 0` for the unloaded default. Existing users of `STRATA_NC_VERIFY_DIRECT=1` get the faster batched kernels on eligible verify windows. To use the measured auto configuration, use the environment below and supply the existing stock sidecar. Its sibling Basalt pack must remain next to it.

```bash
export STRATA_NC_EAGLE3=1 STRATA_NC_VERIFY_DIRECT=1 STRATA_NC_VERIFY_COST=1
export STRATA_NC_TP_SPILL=46 STRATA_NC_TP_SPILL_STAGE=16 STRATA_NC_SPILL_DECODE_RING=1
# Append to the usual profile C launch, with the path to the v9 sidecar in STOCK_MTP
# --mtp 1 --mtp-gguf "$STOCK_MTP" --mtp-depth 5 --mtp-adaptive 0 --mtp-policy auto
```

Leave lookup and deferred catch-up off for this comparison. Unset `STRATA_NC_VERIFY_COST` to restore the previous auto cost estimates. The new prior is optional and applies to neural drafts in short greedy contexts (<4096 positions), with TP2 and the direct verify flag. Each depth's measured times replace the prior after three visits. Sampling and long-context priors stay unchanged.

## Correctness fix

A prompt followed by 50 forced verification windows could leave invalid prefill cache tags. The first 201-token response matched the saved trajectory. The second started rejecting the exact proposals at its third window (T=4). The device ring overwrote shared spill slots while the host still marked the previous prefill experts as present. This path can complete without a single T=1 decode round. The existing T=1 invalidation never ran.

Disabling the prefill stage cache on the reference removed the failure. Direct verification now invalidates the corresponding host tags before ring reuse. The release passed five consecutive 201-token requests with the cache enabled, every ID checked. Each request uses RESET and fresh=1 with no prompt reuse. Do not compare the failing reference run `ref1` as a speed sample.

## Kernel changes

- Prepare Q4 inputs during RMSNorm and clamped ReLU. Fuse the residual update and following FFN norm per row. Keep the T=1 producer all-reduce separate from multi-row verification.
- Reuse the gate's activation image for the matching down projection. Run the Q4 router on the auxiliary stream after the shortcut is available, using its own scratch. Wait for routed work before combining expert results.
- Assign an independent lane to each top-k assignment. Preserve stable group and task order, pin hits before eviction, keep LRU decisions ordered, and retain the mapped-host overflow path.
- Clear partials during W1, including remote slots. The ordered final reduction overwrites all latent rows. Column W2 processes independent sparse masks with the existing T=1 integer dot product, swizzled LDS and a wave reduction preserving the original FP32 tree.
- Specialize packed Q4 compute to the dispatched row count. The prepared multi-row path uses 16 waves per CTA. In screening, forcing 32 waves everywhere was slower than forcing 16 on all five window sizes.

## Target-only verification

Each round checks T rows including the anchor. A forced d1,d2,d3,d4,d5 cycle uses an existing English continuation for proposals. It skips actual draft and refresh work. Round timing includes target submission and waiting. These are diagnostic timings. User-visible speed is measured separately below.

Each build used two independent loads. Each load ran one excluded warmup followed by four requests, each with ten cycles. Median milliseconds per round over 80 observations per T. Both sides used `STRATA_NC_PREFILL_STAGE_CACHE=0` for matched comparisons. All 800 measured windows accepted the complete proposed prefix.

| T | Reference | Optimized kernels | Time saved | Release recheck, cache on |
|---:|---:|---:|---:|---:|
| 2 | 8.981 | 7.791 | 13.25% | 7.793 |
| 3 | 9.814 | 8.408 | 14.32% | 8.393 |
| 4 | 11.113 | 9.521 | 14.33% | 9.513 |
| 5 | 11.845 | 10.130 | 14.48% | 10.113 |
| 6 | 12.898 | 10.609 | 17.75% | 10.621 |

Reference `61f1b46195d3f8c8383c0db2e917f144e748480b7c7ee9a838f79c9183966bb9` in `refnocache` and `ref2`. Kernel build `f210fdbaac6250ae9b868969b2656afe8bdaebf4e6c11ce142ed2c9112cf31a7` in `final1` and `final2`. Release including the optional policy prior `0db7083adc1356b3be28b4d8fa0312e95919e4d11c00d6a056566a78091b336a` in `verify_release` with 40 additional observations per T. The forced schedule bypasses policy selection.

## Real EAGLE-3 performance

Six Phase 11.6 validation requests, greedy, reasoning none, seed 42, 616 generated IDs per suite, no suffix. Measure the sum of consumer request times including prefill until DONE over stdin/stdout, excluding process startup. One warmup suite, median of four repeats per configuration. Matched stage cache disabled. No cached timings.

| Configuration | Artifact | Suite ms |
|---|---|---:|
| Previous direct verify, auto5 | real_ref | 3866.31 |
| Faster kernels, original prior | real2 | 3819.22 |
| Faster kernels, direct cost prior | cost1 | 3564.76 |
| Unloaded off, same placement | real_off | 4615.05 |

The new kernels alone saved 1.2% on this set. On the reasoning case, the controller backed off after four failed single-draft rounds and the request took about 1191 ms instead of 948 ms. The revised initial cost estimate models the incremental cost of each extra row. With this estimate enabled, the suite saved 7.8% over the previous auto and 22.8% over matched off. These prompts informed the policy experiment, so they are not an independent holdout. The timing controller can choose different depths between runs.

With the regular stage cache enabled, the release took 3561.11 ms (`cost2`). All six output ID hashes matched unloaded off on both profiles, within each profile. Profile A smoke with one measured suite after warmup took 5182 ms off and 3907 ms with the direct prior. This is a correctness check with limited timing evidence.

## Independent chat requests

We froze the release and the cost estimate before running six new prompts with `--holdout` (768 generated IDs total). Same target, profile C, greedy, no suffix, stage cache disabled, one load per configuration. One excluded warmup suite, then three measured repeats. All 72 responses including warmups matched their corresponding unloaded output token hashes. Three tasks reached the 160-token cap. This checks output identity over the emitted prefix without assessing completeness or answer quality.

| Request | IDs | Off ms | Previous auto5 ms | New auto5 + cost prior ms |
|---|---:|---:|---:|---:|
| Russian science explanation | 129 | 884.46 | 915.38 | 853.94 |
| Python merge iterator | 160 | 1126.17 | 795.87 | 794.11 |
| CSV generation | 98 | 704.26 | 512.17 | 438.61 |
| Scanner scheduling problem | 160 | 1143.34 | 954.59 | 809.98 |
| Short fiction | 61 | 458.77 | 480.65 | 432.80 |
| JavaScript bug fix | 160 | 1156.97 | 929.36 | 771.48 |
| Median of full suite totals | 768 | 5472.10 | 4590.03 | 4089.81 |

The full suite saved 10.9% relative to the old auto5 and 25.3% relative to unloaded off with identical spill settings. Python was essentially tied with the old auto5. Per-request medians need not sum to the median suite time. Full suite ranges in milliseconds were 5470.75–5475.30 (`hold_off`), 4585.04–4596.54 (`hold_ref`), and 4071.96–4116.66 (`hold_opt`). The configurations ran sequentially, so the ranges describe within-load variation only. This set compares the combined change and does not isolate the cost prior.

## Tests and reproduction

Release CTest passed 16/16, including 11 GPU tests. The verify test compares finite FP32 partials and final outputs bit for bit with deterministic single-token kernels after poisoning the workspace. It checks a 60-assignment plan spanning both waves, pinning and overflow, plus the fused residual update, normalized BF16 output, packed activation and final Q4 result against separate kernels at every T. Policy tests check the scope of the new prior and its replacement by measured data.

Benchmark artifacts are under `Z:\AI\strata-rdna3\build-nemochonk-phase-compact\results-opt\phase11_7`. From the matching native Linux build directory, use new output directories for each command. The target-only diagnostic uses the existing Phase 11.3 English ID file or a compatible `--trajectory`. The real tests require the Phase 11.6 fixtures, renderer and model manifest. Each command runs one process and excludes the first repetition from timings.

```bash
runner=../src-nemochonk/rdna3/nemochonk-tp/tools/phase11/phase11_7_verify.py
ref=results-opt/phase11_7/ref-c1e58dfe
cache=STRATA_NC_PREFILL_STAGE_CACHE=0
cost=STRATA_NC_VERIFY_COST=1
python3 "$runner" verify_old --binary "$ref" --env "$cache"
python3 "$runner" verify_new --env "$cache" --env "$cost"
python3 "$runner" reset_regression --env "$cost"
python3 "$runner" off --mode off --env "$cache"
python3 "$runner" old --mode real --binary "$ref" --env "$cache" --compare off
python3 "$runner" new --mode real --env "$cost" --env "$cache" --compare off
# For independent prompts, add --holdout --repeats 3 to each real/off invocation.
```

No sampling throughput, long-context performance, HTTP latency or general greedy parity claim is made. The direct prior is experimental. The unmeasured paths retain their existing policy settings. No changes were made to production services, models or system configuration.
