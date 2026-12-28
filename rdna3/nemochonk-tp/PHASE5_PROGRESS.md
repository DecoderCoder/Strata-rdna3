# Phase 5 progress checkpoint

Updated: 2026-12-28

## Current state

- Branch: `perf/nemochonk-phase`, starting commit `fdce685cf01e6a008fc42af986a33a58352691e3`.
- Frozen Phase 4 reference binary on server:
  `build-nemochonk-phase-compact/results-opt/phase5/ref-fdce685c`, SHA-256
  `32121776502c8ed1dfe6395f0e53a16d5f744054f032fd515c1195184932f72a`.
- Production engine/UI services remain stopped; no service was started or restarted.
- Original GGUF files were not modified.

## Frozen Hamburg fixture

- Frozen prompt: `rdna3/nemochonk-tp/tools/fixtures/krater/prompts/hamburg_prompt.txt`
- SHA-256: `a61a7c4239e4609abb9757cbc5d97e4d7b9889405a9389d33aa172bfcb5544a1`
- Bytes/chars: 95,133
- Expected token count (engine Tekken v15 chat template): 24,287
- Expected answer: `34236`
- Legacy seed 4242, single shared Python RNG stream reproduced by
  `tools/krater_fixtures.py --verify`; read prompt loads independently from frozen
  bytes so `read` alone equals `all`.

## Completed experiments

- Benchmark tooling rewritten: `tools/krater_local_probe.py` now has selectable
  presets (`original`, `chunk1024`, ..., `chunk16384`, `fastest`), CLI overrides,
  per-request isolated CLI processes, `/usr/bin/time -v` host RSS, sysfs VRAM/temp
  polling, stdout first-byte timing, spill statistics parsing and per-config JSON
  artifacts.
- Original `chunk512 spill16 stage10 phase-off` reference rerun underway.

## Current performance

Pending first corrected baseline results.

## Accepted / rejected implementations

None yet; kernel work starts after pre-change baseline and profile.

## Pending validation

- Original-config regression vs Phase 4 2,444.38 tok/s and 24,287 tokens.
- Sweep chunk1024/2048/4096/8192/16384 with tuned spill/stage.
- Real long-prompt profiles (Hamburg original, fastest, 16384 phase; 28,650 synthetic).
- Krater FP16 port, microbenchmark, numerical validation, final A/B.

## Next concrete engineering action

Finish original regression, tune phase-mode spill/stage per chunk from free VRAM,
freeze fastest pre-change configuration, then capture both-GPU long-prompt trace.
