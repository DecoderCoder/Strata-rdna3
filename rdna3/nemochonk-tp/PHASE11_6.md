# Phase 11.6 — Faster experiments, shared stock-v9 EAGLE-3 control, end-to-end inference

Status: implemented, CPU/unit-tested, GPU-verified and committed on `perf/nemochonk-phase`
(2 × RX 7900 XTX, gfx1100, TP2/EP2, BF16 KV, profiles A and C). Production services
were not started, no monitoring or device/JOURNAL/process surveys were run, all GPU
work was serial, and weights were read-only. Results are under
`build-nemochonk-phase-compact/results-opt/phase11_6/` (not committed).

## 1. Deliverable 1 — persistent compatible-load experiment runner

### 1.1 What changed

- `--serve` protocol (`nc_main.cpp`):
  - `RESET` calls the new `NcEngine::reset_request_state()` (sequence state +
    prefix checkpoints + physical KV tracker) and resets stats.
  - `GEN ... fresh=1 stats=1` performs the same hard request reset before every
    independent case, never reuses or saves prefix checkpoints, and mirrors the
    CLI's single-prefill chunking (no hidden-turn checkpoint split), then emits
    `STATS` with actual engine counters (MTP/lookup accepted and drafted, steps,
    `mtp_loaded`, depth/policy, `fresh`, `reused`, expert hits/lookups, sample
    call counters, positions).
- Request isolation fix (`nc_engine_tp.inc`): `tp_reset_state()` now invalidates the
  persistent decode spill-ring residency metadata (`d_tp_ring_expert`, last-use,
  sequence, stats) on every rank. Without this, an unrelated second request in
  the same process inherited expert-ring state and produced different greedy
  tokens from token 4 onward. Fixing this made same-process repeats identical.
- `reset_state()`/`reset_request_state()` clear GDP conv/SSM state, draft position,
  policy/suffix/controller state, counters, prefix tracker/checkpoints; RNG is
  re-seeded per `GEN`; noisy tracing is never enabled by the runner.
- New `tools/phase11/phase11_6_experiment.py` runner:
  - Groups cases by immutable load identity: binary SHA-256, model identity,
    draft source identity, profile, KV, ctx/chunk, spill/stage/ring, launch args,
    allowlisted effective environment (`STRATA_NC_*`, ROCm libs, GPU list).
  - Starts ONE engine process per compatible group; six write tasks × off/auto5s
    are therefore **12 independent requests over 2 model loads**, not 12 processes.
  - True `off` groups have no `--mtp-gguf`, `--mtp 0`, lookup disabled, no
    `STRATA_NC_EAGLE3`; all draft paths are omitted.
  - Emits per-case `cases.jsonl`, short `summary.json`, effective manifest,
    allowlisted command/env per group, engine stderr logs, and cached validated
    records under `cache/`.
  - Resume/cache key includes harness version + harness SHA-256, binary SHA-256,
    full load identity, input IDs SHA-256/count, seed, sampling settings, and
    repeat index. Cached records are emitted with `cached=true`, are counted as
    `cached_records`, never as new runs/repetitions; invalid/silent-downgraded
    runs are excluded from comparisons.
  - Validates real counters before accepting a case: off must have zero MTP/lookup
    steps; spec configs must have MTP/lookup steps; sampled runs must show initial
    and decode/MTP sample call counters; greedy must show zero sample calls; MTP
    config must report `mtp_loaded=1`; `fresh=1` and `reused=0` are required.
  - Pre-renders request IDs with CPU-only `phase11_6_render` using the CLI's own
    BOS/chat-v15/turns/plain tokenizer paths, and reuses trusted model SHA-256
    manifests (`results-opt/phase11_6/trusted_models.json`).
  - Consumer TTFT is timestamped at first `T <id>` arrival on stdout; internal
    prefill (`pp_ms`), engine decode (`tg_ms`), total request wall, and decode
    throughput are recorded separately from process load/teardown wall.
- Focused CPU tests: `tools/phase11/test_phase11_6_runner.py` (6 tests: quick
  grouping, finalist frozen grouping/prompts, off omits draft paths, env allowlist
  excludes trace, cached/invalid summary accounting, STATS parsing) — **6/6 pass**.

### 1.2 Measured testing speedup (same six-write workload)

Old Phase 11.5 runner: 12 fresh processes, 12 loads; six writes × off/auto5s took
**773.55 s** process wall with **707.56 s** of loading. New quick suite (exact six
tasks, seed42, profile C, two groups):

Final measured run (`results-opt/phase11_6/quick_final/`, final binary, fresh
`--no-resume`): **163.478 s suite wall including startup and teardown**, **2 loads**
(off and auto5s), internal load total **122.17 s**, process wall **161.931 s**,
12/12 valid requests, 400 generated tokens each. Speedup over the old 773.55 s
suite is **4.73×** (wall); load time fell **5.79×** (707.56 → 122.17 s) and load
count **6×** (12 → 2 processes). Resuming the same `--out-dir` reported
`new_runs=0`, `cached_records=12`, `load_count=0`, 0.014 s, proving cached records
are not counted as new repetitions. Per-case JSONL and summary are under
`results-opt/phase11_6/quick_final/`.

Isolation/fresh-CLI verification (`verify` subcommand, stored in
`results-opt/phase11_6/verify_isolation2/verify.json`): **all checks pass**:
- X → unrelated Y → X identical tokens for all three prompts on greedy stock v9
  auto5s and fixed-seed sampled off;
- actual multi-token MTP burst present (auto5s English accepted > 0 and generated
  more tokens than rounds);
- EOS case (`multi_eos`) finishes `stop` at 31 tokens;
- serve token IDs == fresh CLI token IDs for greedy auto5s English, JSON, EOS and
  sampled off English (`equal=true` for all four fresh CLI checks).
Before the spill-ring reset fix these checks failed; the fix is committed engine
code, not a harness workaround.

## 2. Deliverable 2 — shared stock-v9 EAGLE-3 on both targets

### 2.1 Loader path and proof of identity

No converter or loader fix was required: passing the stock sidecar
`Mistral-5-Nano-Preview-MXFP4.basalt.mtp` as `--mtp-gguf` with the Uncensored
GGUF target works through the existing path. `NcGgufDir::open_basalt` opens the
sidecar overlay view (source_kind 2) and resolves its missing entries against its
sibling stock pack; `nc_engine.cu` sets `has_mtp_gguf`/`mtp_gguf_bpref=blk.40`,
and `nc_engine_tp.inc` selects `msrc = mtp_gguf` for every draft weight read on
both ranks. The target stays `impl_->gguf` (Uncensored or stock): tokenizer,
embeddings `token_embd.weight`, LM head `output.weight`, target `output_norm` and
trunk taps come from the target model. Draft logits use the target-owned output
head; draft tokens embed with target-owned `token_embd.weight`; the three-tap
inputs are target trunk activations. Good draft weights cannot remove target
embedding/LM-head arithmetic differences.

Prepared-byte audit (`strata-shared-v9-audit`, CPU-only, outputs
`results-opt/phase11_6/shared_v9/audit.jsonl`; full source ranges and SHA-256 in
the artifact):
- Overlay shard 1 (`...basalt.mtp`) supplies 16 tensors: `mtp.fuse` (MXFP8
  `9216×3072`, offset 85,655,552, 29,196,288 B, prepared SHA-256
  `990fc3ff…`), `nextn.eh_proj` MXFP8 (offset 40,960, 19,464,192 B, `06daa364…`),
  both L2 norms, draft projection/attention/shared-expert/norm tensors, and the
  draft router weight `ffn_gate_inp` (offset 47,116,288, 3,145,728 B, prepared
  `9beda12b…`). The v9 overlay changes the embedded plain router weight
  (`7a389667…` in pack vs `9beda12b…` in v9).
- Pack shard 0 (stock pack) resolves draft router bias `exp_probs_b.bias`
  (offset 55,827,980,288, SHA-256 `d31279ce…`), indexer Q/K/proj/norms (e.g.
  `indexer.attn_k.weight` offset 55,823,892,480, `674ddff6…`), and **draft expert
  bank 28** (`experts.layout[28]`, offset 47,934,603,264, 512 experts ×
  3,342,336 B). Composite prepared fingerprints over all 512 experts:
  up `35f07342…`, down `4eedbdf7…`; identical to the stock pack's embedded
  `blk.40` expert bank. Router bias and indexer prepared bytes also equal the
  stock pack's embedded plain block; the v9 overlay is not blended again.
- Target-owned tensors differ: `token_embd.weight` (stock BF16 1,610,612,736 B
  prefix SHA `49fb6902…` vs Uncensored Q4 855,638,016 B prefix `55b27d91…`) and
  `output.weight` (stock MXFP8 830,472,192 B prefix `fdbd66d8…` vs Uncensored
  Q4 `9cad4d16…`). Tested target normalizations (`output_norm`,
  `blk.0.attn_norm`, `blk.39.ffn_norm`) happen to be byte-identical between the
  two targets, but each is still read from that target's own file.

### 2.2 Teacher-forced comparison (profile C, matched placement, BF16 KV)

Same teacher text and same 28-ID prefix/continuation (`shared_v9/teacher.txt`,
`logits_stock.bin`, `logits_unc.bin`, `compare_shared.py`):
- Target-vs-target logits (22 forced rows, rank-concatenated full vocab):
  **21/22 top-1 match**, mean KL(stock→Uncensored) **0.0841 nats**, mean
  KL(Uncensored→stock) **0.0807 nats**, logit RMSE **0.669**, correlation
  **0.9507**, mean top-1 margin stock **1.547** vs Uncensored **1.503**.
- `mtp_probe_sequence` with the same shared v9 draft (depth 1..3, 72 rows):
  draft top-1 agreement with the target by depth: stock **0.720 / 0.417 / 0.261**,
  Uncensored **0.720 / 0.500 / 0.261**; target top-1 equals actual next token
  0.972 vs 0.889; mean draft-vs-target KL (target→draft) 3.107 vs 3.058 nats.
  These are teacher-forced predictions, separate from free-generation accepted
  tokens below.
- Free-generation MTP trace (`STRATA_NC_MTP_TRACE=1`, diagnostic only, stock v9
  fixed d3, English gen128, same prompts): stock 61 rounds, 183 drafted,
  66 accepted, emitted/round 2.082, conditional acceptance by position
  **0.607 / 0.344 / 0.131**, mean round 13.117 ms; Uncensored 61 rounds, 183
  drafted, 67 accepted, 2.098 tokens/round, conditional **0.557 / 0.361 / 0.180**,
  round 13.110 ms. Conditional position rates use reached positions only.

### 2.3 Free generation controls (profile C, greedy, one persistent process/group)

Full task table in `results-opt/phase11_6/control_compare/table.md`; hashes are
SHA-256 prefixes of generated token IDs (off reference per target):

| config (profile C) | English gen128 req ms / tok/s (hash) | JSON gen128 req ms / tok/s (hash) | multi EOS req ms / tokens (hash) | accept n/draft |
|---|---:|---:|---:|---:|
| stock off | 903.9 / 149.95 (aee49252) | 894.9 / 149.72 (36288636) | 269.2 / 31 (fbb461ed) | — |
| stock v9 d3 | 859.6 / 158.72 (aee49252) | 711.8 / 191.06 (**cb213cf6**) | 215.1 / 26 (**298db3c5**) | 66/183, 80/150, 14/33 |
| stock v9 auto5 | **879.2 / 155.07** (aee49252) | 713.8 / 190.71 (36288636) | 248.7 / 31 (fbb461ed) | 46/106, 75/137, 15/26 |
| stock v9 auto5s | 899.8 / 151.21 (aee49252) | 727.9 / 186.78 (36288636) | 247.9 / 31 (fbb461ed) | 41/100, 56/116, 15/26 |
| stock plain d3 | 846.7 / 161.22 (aee49252) | 762.2 / 177.34 (**671bf57d**) | 203.8 / 22 (**fd8d7f13**) | 67/180, 73/162, 11/30 |
| Uncensored off | 908.0 / 149.23 (fc1f7a58) | 894.1 / 149.92 (984e80bb) | 273.2 / 31 (5a74789c) | — |
| Unc v9 d3 | 858.1 / 158.80 (fc1f7a58) | 681.8 / 199.93 (**13cc4efa**) | 208.6 / 30 (**f4072dc2**) | 67/183, 80/141, 19/30 |
| Unc v9 auto5 | 892.5 / 152.39 (fc1f7a58) | 702.1 / 194.16 (984e80bb) | 238.4 / 31 (5a74789c) | 44/105, 76/132, 16/24 |
| Unc v9 auto5s | 900.5 / 150.89 (fc1f7a58) | 698.2 / 195.37 (984e80bb) | 238.9 / 31 (5a74789c) | 43/103, 73/129, 16/24 |
| Unc v10 auto5s | **833.4 / 164.38** (fc1f7a58) | 723.1 / 188.14 (984e80bb) | 238.4 / 31 (5a74789c) | 56/109, 60/98, 16/24 |

Key findings:
- Shared stock v9 improves JSON on both targets strongly (stock +27.6% decode
  and −20.5% request time for fixed d3; Unc +33.4% / −23.8%) and helps EOS
  multi-turn; on short English prose it gives +5.8% decode / −4.9% request time
  fixed d3, while auto5 timing is mixed and stock plain d3 is the fastest English
  control (161.2 tok/s, −6.3% request). Unc v10 auto5s is fastest on English
  (164.4 tok/s, −8.2% request) while shared v9 auto is close on JSON/multi.
- Fixed d3 on both targets (and stock plain d3 on two prompts) changed a few
  near-tie greedy token IDs versus off (bold hashes), while auto5/auto5s on both
  targets and Unc v10 auto5s matched the target off hash on all three prompts.
  Likely cause is T=4 batched verify arithmetic vs T=1, not shared draft identity
  (plain d3 shows it too); treat fixed d3's apparent gain on JSON/multi as
  requiring lossless-quality follow-up. Auto policy matched off on this screen.
- Uncensored v10 auto5s is a target-specific draft control, not a silent fallback:
  shared v9 was loaded explicitly in every shared-v9 group. Suffix lookup
  (`auto5s`) was cost-neutral to slightly slower than `auto5` on these three
  prompts (e.g. stock JSON −2.0% tok/s, English −2.5%; Unc JSON +0.6% but
  English −1.0%), so suffix remains opt-in only.

## 3. Deliverable 3 — engine improvement and alternatives

### 3.1 Independent approaches and estimates

1. **Deferred loaded-zero MTP catch-up** (execution cost; implemented, opt-in
   `STRATA_NC_MTP_DEFER_OFF=1`, default off). Loaded-zero already measured ~4.6%
   decode cost in Phase 11.4 (~0.31 ms/token at ~6.7 ms/token); the draft-layer
   KV catch-up is the repeated per-token work on off rounds. Batching it up to
   `STRATA_NC_MTP_DEFER_OFF_LIMIT=16` (replayed in batches bounded by the
   phase-resize row cap, ≤6 rows) saves ~17–18 ms per 128-token request on
   loaded-zero (~2% request time), with lower potential on mixed auto because
   isolated off rounds are followed immediately by a speculative round.
2. **Avoid hidden tap/fuse maintenance on off rounds** (not implemented; static
   estimate ~0.05–0.1 ms/token extra recoverable only with a larger host/device
   history redesign; rejected for this phase because it duplicates risk of the
   catch-up change and Phase 11.4 already showed loaded-zero requires taps/MTP
   KV for safe re-entry).
3. **Challenge speculation / choose the right residency and draft**: plain MTP,
   unloaded off, shared v9 auto, and target-specific v10/plain are independent
   alternatives. Dev control totals over English+JSON+multi: stock off 2067.9 ms,
   stock v9 auto5 1841.7 ms (−10.9%), stock plain d3 1812.7 ms (−12.3%, but
   near-tie greedy divergence on JSON/multi); Unc off 2075.3 ms, Unc v9 auto5
   1833.0 ms (−11.7%), Unc v10 auto5s 1794.9 ms (−13.5%). Suffix-only/lookup
   added overhead without acceptance gains on these prompts.

### 3.2 Deferred catch-up implementation and dev screen

`tp_forward_off_deferred` captures the previous `d_saved_last_h` before an
ordinary loaded target token, skips the draft-layer catch-up for that token
(`mtp_defer_capture`), and stores token + hidden rows on the host. Before any
neural/suffix speculative round, checkpoint, prefix reuse or at the queue limit,
`tp_flush_deferred_mtp` uploads up to the current scratch row cap and replays
`tp_run_mtp_batch` in batches; `d_saved_last_h` still advances on every target
forward. No target arithmetic, rollback, sampling, taps or output budgets change;
all dev greedy hashes matched baseline/off.

Dev screen (stock v9, greedy, single paired pass; `results-opt/phase11_6/defer_test/`):

| request | baseline req_ms / tok/s | defer16 req_ms / tok/s | delta | hashes |
|---|---:|---:|---:|---|
| Russian auto5s gen128 | 913.6 / 149.68 | 904.6 / 151.19 | −9.9 ms, +1.0% | equal |
| English auto5s gen128 | 889.3 / 150.68 | 899.2 / 148.93 | +10.0 ms, −1.2% | equal |
| JSON auto5s gen128 | 733.7 / 185.24 | 729.2 / 186.37 | −4.4 ms, +0.6% | equal |
| multi EOS auto5s | 249.2 / 157.61 | 248.8 / 158.10 | −0.4 ms, +0.3% | equal |
| Russian loaded-zero gen128 | 943.3 / 144.44 | 927.8 / 147.31 | −15.5 ms, +2.0% | equal |
| English loaded-zero gen128 | 934.9 / 142.98 | 917.0 / 145.92 | −17.9 ms, +2.1% | equal |
| JSON loaded-zero gen128 | 937.9 / 142.70 | 917.9 / 146.00 | −20.1 ms, +2.3% | equal |
| multi loaded-zero EOS | 280.9 / 135.14 | 275.2 / 138.70 | −5.7 ms, +2.6% | equal |

The gain is real on loaded-zero and off-heavy auto, mixed on English auto5s due
to isolated off rounds/controller trajectory; it stays opt-in, never default,
and the default `--mtp 0` path is untouched.

## 4. Finalist validation (frozen unseen prompts, seed 43)

Manifest frozen before results: 7 load groups (stock off, stock v9 auto5, stock
v9 auto5+defer, Unc off, Unc v9 auto5, Unc v9 auto5+defer, Unc v10 auto5s) × 12
tasks (6 unseen validation prompts + 6 original writes sampled with matched
seed 43 and temp 1.0/top_p 0.95/min_p 0.005/reasoning low). Full run: **84/84
valid, 491.732 s suite wall, 7 loads, load_s total 320.69 s, 0 invalid, 0 silent
downgrades**. Consumer TTFT equals internal prefill + IPC (about 47–92 ms on
mixed prompts; e.g. stock auto5 val_prose 71.4 ms vs off 66.9 ms; Unc v9 auto5
val_code 67.5 ms vs off 65.9 ms); MTP changes decode/total, not prefill work.
All 6 validation prompts have identical greedy token hashes between off and on
within each target; sampled write hashes differ between stochastic trajectories
as expected and are not treated as greedy parity.

Request-time aggregates (sum over the stated tasks; negative delta is faster;
losses are per-task request-time losses vs that target's off):

| target / config | val6 ms (delta) | writes6 ms (delta) | writes5 no-edit ms (delta) | all12 ms (delta) | per-task losses vs off |
|---|---:|---:|---:|---:|---|
| stock off | 4487.3 | 17551.2 | 13964.7 | 22038.5 | — |
| stock v9 auto5 | 3908.0 (−12.91%) | 17934.4 (+2.18%) | 14285.3 (+2.30%) | 21842.4 (−0.89%) | writes r1 +99, new_code +68, edit +63, json +63, prose +113 ms; r2 −23 ms |
| stock v9 auto5+defer | 4021.5 (−10.38%) | 17485.8 (−0.37%) | 14115.4 (+1.08%) | 21507.3 (−2.41%) | val_prose +20, val_sustained +15, writes r1 +69, r2 +42, new_code +1, prose +57 ms |
| Unc off | 4618.1 | 17570.3 | 13984.1 | 22188.4 | — |
| Unc v9 auto5 | 3893.6 (−15.69%) | 16768.4 (−4.56%) | 13675.9 (−2.20%) | 20662.0 (−6.88%) | writes reasoning1 +100, new_code +87, prose +112 ms; edit −494, json −571 ms |
| Unc v9 auto5+defer | 4011.0 (−13.15%) | 16490.7 (−6.14%) | 13616.0 (−2.63%) | 20501.7 (−7.60%) | val_prose +8, writes reasoning1 +41, new_code +81 ms |
| Unc v10 auto5s | 4146.9 (−10.20%) | 17026.8 (−3.09%) | 14043.2 (+0.42%) | 21173.7 (−4.57%) | val_prose +9, writes r1 +84, r2 +24, new_code +167, prose +72 ms |

Per-task numbers and the consumer TTFT/prefill/decode split are in
`results-opt/phase11_6/finalist/report.md`; token outputs decoded to
`results-opt/phase11_6/finalist/decoded/`. Quality checks:
- `val_code`: all configs produced a fenced Python block containing
  `def merge_intervals`; `val_structured`: valid JSON object with the exact four
  requested keys; `val_multiturn`: both shelves 15 mentioned.
- `val_hard` (parity of green counters after 9 turns): mathematically **even**.
  All four Uncensored configs (including off) ended with **even**; all three stock
  configs (including off) ended with **odd**. That is a target-model quality
  difference independent of MTP/deferral, not a speed-only trade-off.
- All 400-token sampled writes completed with `finished=length` and valid
  decoded text; JSON/code writes decode cleanly. Sampled trajectories are
  independent random draws, so per-write timing is not paired on identical text;
  the greedy val6 tasks are identical tokens and dominate the clean speed
  comparison.
- Best practical configs from the frozen finalists: **Uncensored primary** —
  shared stock v9 `auto5` (no suffix), profile C BF16 KV, −6.88% total request
  time over 12 tasks and −15.69% on unseen validation, all validation tokens
  equal off; it beats the target-specific v10 auto5s control here
  (20662.0 vs 21173.7 ms). **Stock** — shared stock v9 `auto5` no suffix for
  greedy/mixed validation (−12.91%) but sampled writes were +2.18% on seed43;
  total across all 12 tasks is only −0.89%, so keep it opt-in and keep off for
  write-heavy sampling; stock plain d3 was fastest on the short English dev
  control but showed near-tie hash divergence on JSON/multi. Deferred catch-up
  remains opt-in (`STRATA_NC_MTP_DEFER_OFF=1`), never default: it helps
  loaded-zero (~2%) and some auto tasks, but on unseen validation it lost 3.0%
  (Unc v9 defer 4011 vs 3893.6 ms) and 2.5% (stock defer 4021.5 vs 3908.0 ms),
  with mixed per-task wins/losses; no universal default is justified.

## 5. Regression, long context, CTest

- **Profile A/C regression, both targets, off/on:** `profileA_validate` 12/12
  valid, all A off vs v9 auto5 greedy hashes equal per target/task (English
  `c04743ba`, JSON `b7419c0f`, multi `fbb461ed` on stock; Unc English `aeab3e8d`,
  JSON `b86ee4f4`, multi `5a74789c`); Profile C off/on hashes equal for auto
  policy/v10 on all three dev tasks and all six finalist validation tasks.
  Profile A/C hashes differ on English/JSON as expected from documented
  arithmetic/layout differences; multi EOS matches on stock. Actual partial
  accept/reject rounds exercise rollback/catch-up (e.g. Unc v9 auto5 validation
  accepts 25/59, 70/88, 27/34, 50/61, 62/128, 77/119; no 100%-only shortcut).
  Exact sampling math is covered by `nc_spec_sampling_test` in CTest.
- **Mixed-order state isolation:** `verify` checks X→Y→X equal tokens on greedy
  v9 auto5s and fixed-seed sampled off, EOS stop, actual MTP burst, and fresh CLI
  parity; all 12 checks true (artifact `verify_isolation2/verify.json`).
- **Hamburg 24,287, ctx 32768, chunk 8192, spill64/stage16/ring1, phase-resident
  config (`TP_PHASE_RESIDENT=1`, `TP_PHASE_POLICY=krater`, `TP_FAST_RELOAD=1`,
  `GPU_PLAN=1`), profile C BF16 KV:** all 3 runs completed with `finished=stop`
  and strict final answer `34236` after `[/THINK]` (prompt tokens 24287 exact):

| run | load_s / ready wall s | internal prefill ms | prefill→decode transition ms | consumer TTFT ms | decode ms / tok/s | total request ms | gen/EOS tokens | final |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| stock off | 64.37 / 64.46 | 6201.3 | phase-fast reload (see log) | 6208.5 | 722.4 / 92.75 | 6930.8 | 68 stop | `34236` |
| stock v9 auto5 | 70.63 / 70.72 | 6575.8 | 156.9 (log) | 6583.0 | 625.1 / 107.19 | 7208.0 | 68 stop | `34236` |
| Unc v10 auto5s | 36.45 / 36.54 | 5463.8 | 156.9 (log) | 5471.1 | 678.9 / 101.63 | 6150.0 | 70 stop | `34236` |

  Stock off/auto5 produced identical greedy token hash `e6b39211…`; Unc v10
  produced its own token hash but the same strict final answer. The single-pair
  stock prefill delta is page-cache/order noise; decode improved +15.6% with
  auto5, total request was not faster in this one pair. 64K was not rerun; no
  64K claim is made beyond Phase 11.5 artifacts.
- **CTest final build:** `16/16 passed`, 0 failed, 5.34 s real (GPU label
  4.82 sec*proc), log `results-opt/phase11_6/ctest_final.log`; includes
  `nc_basalt_test`, `nc_spec_sampling_test`, `nc_mtp_policy_test`, verify/W2/
  plan/adaptive and remaining GPU tests. Unit tests for the new runner: 6/6 pass.
- **Production services stayed stopped; no postflight health/journal/device
  polling or process surveys were performed.** All benchmark children exited;
  results are under `results-opt/phase11_6/` (not in Git).

## 6. Limitations and remaining uncertainties

- Fixed-depth batched verify showed near-tie greedy differences from off on a
  subset of prompts (fixed d3/plain control); auto policy matched off on the
  tested screen. No arithmetic change to verify/prefill was made in this phase;
  qualifing fixed-d3 as lossless needs a wider near-tie audit.
- Shared v9 draft weights are identical by audit, but target-owned embeddings,
  LM head, target norm/trunk taps and target tokenizers remain different
  (stock BF16/MXFP8 vs Uncensored Q4 representation); any acceptance/TTFT
  difference on a prompt is target arithmetic/inputs, not a v9 weight blend.
- The deferred-catchup gain is modest (~2% loaded-zero, mixed auto) and remains
  opt-in; no speed claim is made for suffix or for a universal single depth.
- Validation results are greedy mixed prompts plus one matched sampled
  six-write seed per finalist; larger matched-seed spreads, semantic grading of
  every write, and 64K workload claims were not added in this phase.

## 7. Reproduce (server paths)

```bash
R=/home/decode/AI/strata-rdna3
B=$R/build-nemochonk-phase-compact
T=$R/src-nemochonk/rdna3/nemochonk-tp/tools/phase11
python3 $T/test_phase11_6_runner.py -v

# 1) quick: Phase 11.5 six writes x off/auto5s, 2 loads (use --no-resume for a fresh timed run)
python3 $T/phase11_6_experiment.py quick --out-dir $B/results-opt/phase11_6/quick_final --no-resume
python3 $T/phase11_6_experiment.py quick --out-dir $B/results-opt/phase11_6/quick_final   # resume: cached, 0 new runs

# 2) isolation + fresh CLI parity (X->Y->X, EOS, actual MTP burst, fixed-seed sample)
python3 $T/phase11_6_experiment.py verify --out-dir $B/results-opt/phase11_6/verify_latest

# 3) finalist frozen validation (unseen prompts + original writes seed43, both targets)
python3 $T/phase11_6_experiment.py finalist --out-dir $B/results-opt/phase11_6/finalist --no-resume

# 4) shared v9 audit and teacher-forced probe
g++ -O2 -std=c++17 -I $R/src-nemochonk/rdna3/nemochonk-tp/engine/src/nemochonk \
  $R/src-nemochonk/rdna3/nemochonk-tp/engine/src/nemochonk/hip/nc_shared_v9_audit.cpp \
  -o $B/strata-shared-v9-audit
bash $T/phase11_6_shared_probe.sh
python3 $T/phase11_6_compare_shared.py --dir $B/results-opt/phase11_6/shared_v9

# 5) build and CTest
cd $B && LD_LIBRARY_PATH=/opt/rocm/core-10.2/lib:/opt/rocm/lib ctest --output-on-failure -j1
```
