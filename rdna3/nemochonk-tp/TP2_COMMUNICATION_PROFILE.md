# Phase 10 TP2 communication and GPU balance profile

Hardware: 2x RX 7900 XTX gfx1100, TP2/EP2, ROCm 10.2. Measurements below are
from the native Phase 8 raw-decode rocprofv3 capture
(`results-opt/phase9/profiles/phase8_raw_decode/`, raw ids, gen128) unless
noted; Phase 10 full-model runs used the same mapped-host communication path.
Tracing inflates wall time; per-agent kernel intervals are still useful for
imbalance.

## 1. Measured per-rank work and idle time (profiled raw decode)

| Metric | Agent/rank 0 | Agent/rank 1 |
|---|---:|---:|
| Profiler window | 1046.748 ms | 1046.748 ms |
| GPU union busy | 795.044 ms (75.95%) | 650.085 ms (62.11%) |
| Raw kernel sum | 953.175 ms | 761.191 ms |
| Idle gaps | 251.704 ms | 396.663 ms |
| Max idle gap | 0.146 ms | 0.248 ms |
| GPU DMA copy trace rows in window | 0 | 0 |

Both ranks are active, but rank 1 is idle ~145 ms more over the captured
window. The critical-path asymmetry is concentrated in producer-fused Q4
kernels:

- `k_q4_gemv_256_prep<32, bf16, true>`: rank0 280-281 ms (5080 calls, avg
  55.37 us) vs rank1 76.95 ms (same calls, avg 15.15 us) — ~204 ms extra on
  rank0 in the profiled window.
- `k_q4_gemv_256<1,bf16,32,true>`: rank0 78.9 ms vs rank1 70.3 ms.
- Plain non-fused prep kernels are comparable between ranks (58.7 vs 63.7 ms).
- Separate `allreduce_kernel` rows are only 3.81 ms total; the main TP cost is
  already fused into producers, so it appears as longer producer kernel
  duration while waiting for the peer.

The `true` template argument is `FusedAr`; `nc_tp_producer_epilogue` publishes
the producer output, increments a per-kernel completion counter, lets the last
CTA copy to the mapped-host slot, fences system scope, signals the peer and
spin-waits for the peer flag before adding. The 55 us vs 15 us producer
duration difference is therefore consistent with one rank arriving earlier and
spinning for the peer or absorbing the mapped-host exchange while the other
rank already proceeds. It also consumes rank0 critical-path time and leaves
rank1 slack. Exact per-call wait fraction cannot be separated from useful
producer work inside the same kernel without a new timing build; do not claim
the whole ~204 ms is avoidable.

## 2. Existing protocol properties and safety

- Mapped-host coherent 2-GPU all-reduce is retained. GPU-peer direct
  VRAM stores are not reliable on gfx1100 through this port (Phase 3 probes:
  direct-peer producer ~17.9-20 us vs mapped-host ~13.45 us); no new direct
  P2P path was enabled.
- Producer fused path requires `packed_fast_bytes <= 256 KiB` and aligned
  f32/bf16 counts; otherwise callers use standalone fast or large DMA paths.
- Memory ordering in `nc_tp_producer_epilogue` is unchanged: `__threadfence`
  after producer writes, device-scope atomic completion counter, mapped-host
  copy, `__threadfence_system`, release-store flag, acquire load peer flag,
  then sum. The spin has a watchdog error counter.
- Phase 9 reload/stage mapping and reverse transitions still use the same
  mapped-host spill/pinned storage; Phase10 changed only the wait for scratch
  release (polled tracked bytes) and recovered scratch memory, not fences or
  ownership.

## 3. Phase 10 experiments / decision

No communication kernel change was promoted in Phase 10 because isolating the
fused-epilogue wait requires a dedicated diagnostic build and alternating
microbenchmarks. A safe next experiment for Phase 11 preparation (or a later
base-engine maintenance change) is:

1. Add a diagnostic-only clock around the wait loop in a separate build;
   measure wait time per producer call on both ranks.
2. Try role-balanced producer scheduling: for large projections alternate
   which rank owns the fused epilogue, or split the epilogue into a lightweight
   consumer-fused wait so independent mixer work can overlap.
3. Combine compatible messages (e.g. dense residual outputs) only after
   proving no extra sync or arithmetic reorder; keep the system-scope fences.
4. Stress repeated mixed T=1/T>1 calls and phase transitions with
   `nc_tp_ar_stress` and long-context retrieval.

Existing `nc_tp_ar_stress` and CTest all-pass in Phase10; no communication
race or timeout was observed. The raw decode balance issue is documented as
an unresolved performance limitation rather than silently changing the
protocol.
