# Phase 4 benchmark scripts

These scripts reproduce the measurements in [../../PHASE4.md](../../PHASE4.md).
They assume the Linux server paths `/home/decode/AI/strata-rdna3`, the existing
`build-nemochonk-phase-compact` tree, the read-only GGUF directory and the frozen
reference binary `results-opt/phase4/ref-2744be6a` (made before the first Phase 4
commit). They are exploratory CLI processes and never start or stop servers.

- `ab_final.sh`: three alternating reference/candidate resident pairs at
  1K/4K/8K, chunk256; writes `results-opt/phase4/final_ab_resident`.
- `decode_ab.sh`: three alternating raw256 chunk192 decode pairs; writes
  `results-opt/phase4/final_ab_decode`.
- `decode_final.sh`: raw256, raw1024 and chat1032+256 candidate measurements.
- `phase_ref.sh`, `phase_final.sh`: chunk16384 phase-mode 16K/28.65K/32.7K
  comparison; the final script keeps GPU power/temperature telemetry alongside.
- `bench_gdp.sh`, `bench_w2slice.sh`, `bench_w2wp.sh`, `bench_q4mt.sh`:
  experiments behind the decision tables (some early scripts still name the
  temporary `W2_SLICED` selector; the final binary keeps that opt-in).
- `krater_probe_p4.py` is the Phase4 copy of the six-write + 25K Hamburg read
  probe, redirected to `results-opt/phase4/krater_probe` so Phase3 evidence is
  not overwritten. Copy the prompt fixtures `dflash2_vocab_map.hpp`,
  `session_engine.cpp`, `batch_round.cpp`, `protocol.cpp` there and run it with
  the server `.venv` Python; it takes roughly 3.5 minutes including model loads.
- `profile_prefill.sh`, `profile_w2wp.sh`: rocprofv3 kernel/copy traces for the
  frozen baseline and final default. Analyze with
  `../analyze_prefill_profile.py --kernel-csv ... --copy-csv ...`.

Only explicit final-configuration scripts are release gates. Results are written
outside this repository on the server build share; the documentation contains
the immutable values and exact run configuration.
