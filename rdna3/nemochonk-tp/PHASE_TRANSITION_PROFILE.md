# Phase 9 — Phase-transition and long-context decode profile

Hardware: 2× RX 7900 XTX, gfx1100, ROCm 10.2, TP2/EP2, BF16 KV, MTP off.
Hamburg 24,287 tokens, chunk 8192, spill 46, stage 16, phase resident /
Krater policy / fast reload / spill decode ring. Production services stopped.

## 1. Fresh Phase 8 baseline

Profiles captured with frozen `ref-phase8-38515dc2`:
- `results-opt/phase9/profiles/phase8_hamburg_c4096/`
- `results-opt/phase9/profiles/phase8_hamburg_c8192/`
- `results-opt/phase9/profiles/phase8_resident_1k/`
- `results-opt/phase9/profiles/phase8_resident_4k/`
- `results-opt/phase9/profiles/phase8_raw_decode/`
- `results-opt/phase9/profiles/phase8_longctx_decode/`

Chunk8192 profile: window 6006.8 ms, GPU union busy 4293.3/4307.1 ms
(71.5/71.7%), raw kernel sum 4479.1/4510.7 ms, max idle gap 161.9/151.9 ms.
Full category table and per-kernel resource data are in
`PHASE9_PROFILE_SUMMARY.txt` and `PHASE9_BENCHMARKS.md`.

Prefill→decode switch log at chunk8192 baseline:
`total_ms=260.4–260.9`, `shrink_ms≈8.0`, `extend_bytes=4,492,099,584`,
`reload_bytes=7,299,661,824` (6.798 GiB), `ranks=2`,
`resident_cold=38/46`, `missing_tail=8`, `mapped_host_fallback=8`,
`fast_reload copies=534`, ext slots per layer 24 (plan min 20, max 28).
The 7.3 GB H2D in ~252 ms (after shrink/other overhead) is ≈28 GB/s aggregate,
i.e. essentially one PCIe 4.0×16 DMA stream ceiling.

Fresh long-context profile was with gen=16 and reasoning=low: internal prefill
5.713 s (profiled), phase transition 279.3 ms profiled, `tg:16 tok in0.417s`
(35.98 tok/s CLI includes transition/first-token overhead); steady-state decode
must be computed after subtracting phase transition and startup, and CLI `tg`
is not a clean steady-state metric.

## 2. Implemented: reuse prefill ring-stage experts at phase entry

During prefill, each MoE layer keeps a tracked ring of 16 staging slots
(`tp_prefill_stage_expert`), updated on every H2D miss and preserved across
chunks. At prefill→decode entry the decode slot planner normally reloads 38 of
46 cold experts per layer; the first 16 cold destinations are exactly the ring
slots. Phase 9 now:

1. keeps the same resident-cold set selected by the Krater online policy;
2. remaps destination cold slots so any stage-cached expert that is in the
   resident set stays at its current physical slot (verified against
   `tp_host_expert[hs] == cached_local_idx`);
3. fills remaining destination slots with the remaining host-spill indices
   sorted ascending, maximizing contiguous DMA runs in the VMM extension;
4. skips the H2D copy for verified cached slots and counts only copied bytes;
5. builds `d_tp_slot_map` from the physical custom slot mapping
   (`tp_online_slot_hs`), not the policy's internal slot numbering. If a later
   online policy checkpoint performs swaps, the existing policy step copies
   changed slots and rebuilds the map from canonical policy slots.

No expert weights/slots/pointers outside the base pool are changed; the
256 MiB extension headroom, `max_ext_slots`, safety policy, mapped-host tail
fallback and VMM unextend/reverse transition logic are unchanged.

## 3. Measured result (final binary, chunk8192)

| Metric | Phase 8 | Phase 9 | Delta |
|---|---:|---:|---:|
| Transition total | 259.85–260.9 ms | 212.3–213.4 ms | **−47 ms (−18%)** |
| Reload bytes copied | 7,299,661,824 B | 4,512,153,600 B | **−2.787 GB (−38.2%)** |
| Cold H2D | 6.798 GiB | 4.202 GiB | −2.596 GiB |
| Fast-reload copies | 534 | 656–954 (remap-dependent) | more, smaller runs |
| Strict Hamburg final answer | 34236 | 34236 | identical |

The load itself, resident-cold set (38/46), 8 mapped-host fallback experts,
extension bytes (4,492,099,584) and 256 MiB safety headroom are unchanged.
The remaining ~213 ms is dominated by ~160 ms of mandatory H2D at ~28 GB/s
plus ~8 ms scratch shrink and VMM extend mapping overhead.

## 4. Targets and remaining gap

Target was <200 ms (stretch <150). Achieved ~213 ms, i.e. 13 ms above target;
cannot reach <200 ms by stage-cache reuse alone because all 16 ring slots are
already considered and about 26 cold experts/layer still must be loaded from
pinned host. Candidate Phase 10 steps:
- overlap VMM extension mapping of later layers with DMA for earlier layers;
- split H2D across independent SDMA queues/streams if hardware allows >28 GB/s
  aggregate (requires standalone copy benchmark first);
- choose the resident-cold set to include all 16 cached stage experts (currently
  some cached experts fall outside the policy's top-38 set) to remove ~3 more
  copies/layer (~0.36 GiB ≈13 ms), then test if <200 ms is reachable;
- persistent decode residency for more hot experts without exceeding the
  256 MiB safety policy.

## 5. Long-context decode baseline / final measurement protocol

CLI `tg` includes first-token transition and startup. Phase 9 reports:
- internal prefill from `[nc] pp:`;
- phase transition from `[nc-tp][phase] prefill->decode resident: total_ms=`;
- steady decode computed as `(tg_seconds - transition_seconds) / tg_tokens`
  only as an approximation; a dedicated engine timer around decode steps is a
  Phase 10 instrumentation item.
Profile of final binary: `results-opt/phase9/profiles/phase9_opt_c_c8192/`
and final long-context run in `results-opt/phase9/longctx_decode_final/`.
