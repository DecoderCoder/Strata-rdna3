# Original Krater on Strata hardware — working evidence log

Primary Phase 11 steering: run the real original Krater engine (not donor tree
`Z:\AI\strata-rdna3\src-krater`) with the exact published model and original EAGLE-3 v9
drafter, measure MTP off/on/suffix/windows, compare kernels/verification with Strata, build an
oracle diagnostic, and use the findings to improve native Strata. All model files are read-only
preserved under `Z:\AI\models\Krater-Mistral-5-Nano-Basalt\`.

## Reference source and isolated port

- Original upstream: `https://github.com/syntstar/krater`.
- Local untouched inspection checkout: `D:\LLM\Strata\analysis\krater`.
- Isolated server clone: `/home/decode/AI/krater-original/src` (`Z:\AI\krater-original\src`).
- Published reference commit checked out: **`105803397292b65faa9b7009f50f4d400f2e7598`**
  (`docs: update the Mistral 5 Nano numbers, list the image crash fix`, 2026-12-27).
- Upstream inspected separately: `origin/main` = `1bcadfda726445abd4623c01a90ae4c75628b8ca`.
  `origin/HEAD` is still the pinned 10580339. No source was pushed to the original repo.
- Isolated local branch `linux-port` at **`cecbb2273a`** (working tree on server; patch exported to
  `Z:\AI\krater-original\patches\0001-linux-port-and-cli-flags.patch`). Two modifications:
  1. `include/basalt/core/code_unit.hpp`: Linux ELF lld cannot resolve the COFF-style
     `__executable_start` / `etext` absolute symbols in `BASALT_CODE_RANGE`; on non-Windows the
     range is left unset, and existing `CodeCheck::load()` logs "the card does not tell where its
     code lies" and skips the diagnostic code-checksum units. This affects only diagnostic
     code-page checksums, not kernels, model packing or inference math.
  2. `src/models/mistral5/adapter.cpp`: backported upstream commit
     `c65207fa752fdd4a559d2df203a278a169332e5f` (`mistral5: wire native KV and spec flags (#27)`,
     original pinned tree lacked the override), plus exposed `--suffix-draft`, `--mtp-max-t`,
     `--spec-oracle`, `--diag-teacher`, `--draft-log` in the Mistral adapter so original
     `basalt-bench` and the suffix/oracle experiments can run. No kernel/model changes.
- Configured natively with system CMake/Ninja and ROCm HIP compiler `/opt/rocm/lib/llvm/bin/clang++`,
  `-DBASALT_BACKEND=HIP -DBASALT_HIP_ARCHES=gfx1100`, `BASALT_MODELS=all`.
- Built binaries on server: `/home/decode/AI/krater-original/src/bin/{basalt,basalt-bench,basalt-device}`
  (`basalt --version` = `v0.7.3`). Must run with
  `LD_LIBRARY_PATH=/opt/rocm/core-10.2/lib:/opt/rocm/lib`.
- Isolated Python environment `/home/decode/AI/krater-original/.venv` (Python 3.14,
  numpy 2.5.3, jinja2 3.1.6, regex, yaml, pillow, pypdf, psutil, tqdm from original
  `requirements.txt`).

## Exact model/drafter verification

- Downloaded pinned Basalt pack via resumable curl, no Hugging Face cache duplication:
  `https://huggingface.co/jesdga/Mistral-5-Nano-Basalt/resolve/3a5683425369909fd2b9cb48fb8793567c6e156b/Mistral-5-Nano-Preview-MXFP4.basalt`
  into `Z:\AI\models\Krater-Mistral-5-Nano-Basalt\`.
- Size = **59,214,119,810 bytes**; SHA-256 =
  **`a4112e8130f4ac34979a4e3b41ef93327786e5cb85a8ccc64d8a25a653fcc200`** — matches expected.
  Evidence `Z:\AI\krater-original\results\basalt_{stat,sha256}.txt`.
- Reused existing original donor `Z:\AI\models\Mistral-5-Nano-EAGLE3-3Tap\eagle3_v9_stock_20k.safetensors`
  (219,652,592 bytes, SHA-256 `832b1e550724982006aa0948703ab527f526ca9f4460af170e388ee103422bff`,
  matches pinned Krater `MISTRAL_DRAFTER` and steering).
- Ran original `krater/mistral_drafter.py PACK OUT.mtp WEIGHTS.safetensors 0.5` unchanged:
  output `Mistral-5-Nano-Preview-MXFP4.basalt.mtp` = 114,851,840 bytes, SHA-256
  **`3b78b1a8bc861c356971cd98f3c1fed3f95a49c9c3f6a32bc77ba27ac2e19fd0`** — matches expected.
  Evidence `Z:\AI\krater-original\results\mtp_sha256.txt`, build log
  `Z:\AI\krater-original\logs\build_mtp.log`. Original `.mtp` preserved beside the pack.

## First real original Krater measurement

- Smoke run at context 8192, one visible GPU (`HIP_VISIBLE_DEVICES=0`, `--gpu 0`):
  `basalt-bench --model PACK --gpu 0 --spec 0 -t conv -r 1 -o json --logs ...`.
  Only card0 active (rocm-smi card0 ~96% VRAM; card1 0%/0%). Engine load **132 s** for
  50.3 GiB; RAM experts copy 45,785 MiB, 379 experts/layer off card, warning prompt path short
  331 MiB (this was default expert placement; the pack's shipped placement profile may change it).
  K0 MTP off `tg conv`: **99.9068 tok/s**, 1200 tokens, decode 12.011 s, 10.009 ms/window,
  `verify_ms_by_t[1]=9.973 ms`, 1200 windows. Full JSON `results/smoke_conv_off.json`.
  This is a smoke (context 8192); official 128K-context runs and MTP/suffix variants follow.
- Note: the pinned Mistral adapter defaults `--spec = 4` (window 4 = anchor + 3 drafts) when the
  flag is absent; `--spec N` is verify window tokens, so Krater window N corresponds to Strata
  `mtp-depth = N-1`. Runtime `engine_info.spec`, `spec`, `mtp_max`, `lookup` and draft-log are
  recorded in every JSON.

## K2 — original EAGLE-3 v9 sidecar, explicit window 4, no suffix, context 131072

Command: `basalt-bench --model PACK --gpu 0 -t conv,struct,prose -r 1 -o json --logs
results/logs/k2_eagle_spec4_suffix0 --spec 4 --suffix-draft 0 -- --max-context 131072`.
Load 52.0 GiB in 133 s, engine ready136 s; `engine_info`: kv=fp8, spec=4, lookup=0, mtp_max=0,
expert_slots=5452, ram_experts_mib=47420, gpus=0000:23:00.0 (one card only). Warning: prompt path
1026 MiB short after 8 lends (384 experts/layer off card); no room for prompt buffers/staging,
reading in decode windows. Result JSON `results/k2_eagle_spec4_suffix0.json`, draft log
`results/logs/k2_eagle_spec4_suffix0/draft.log`.

| fixture | tokens | decode ms | tok/s | drafted | accepted | acceptance | tok/window | windows | mean T | ms/window | mix verify ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| conv (temp0.6) | 1200 | 9476.7 | 126.626 | 614 | 398 | 64.82% | 1.4956 | 803 | 1.7646 | 11.802 | 10.5885 |
| struct | 8192 | 45364.2 | 180.583 | 4096 | 4095 | 99.976% | 1.9995 | 4097 | 1.9998 | 11.0725 | 9.9517 |
| prose | 830 | 5585.6 | 148.596 | 584 | 382 | 65.411% | 1.8527 | 448 | 2.3036 | 12.4679 | 11.1236 |
| token-weighted all three | 10222 | 60426.5 | **169.16** | | | | | | | | |

Median verify time in ms by window T (from engine draft log; T=1 means no drafts): conv T1 9.902,
T2 10.83, T3 11.505, T4 13.886; struct T1 10.396, T2 9.95, T3 10.042; prose T1 10.071, T2 11.075,
T3 11.7, T4 12.277. Window shares: conv T1 33.50%, T2 56.66%, T3 9.71%, T4 0.12%; struct T2
99.83%; prose T1 34.15%, T2 25.67%, T3 15.85%, T4 24.33%. Original adaptive policy usually picks
short windows on conv/prose despite spec=4; on struct it sticks to T2 because draft1 accepts
99.98% (4092/4093; draft2 3/3). Conv per-draft-position conditional acceptance: draft1 398/534 =
74.53%, draft2 0/79, draft3 0/1. Prose: draft1 200/295 = 67.80%, draft2 114/180 = 63.33%, draft3
68/109 = 62.39%. Parsed by native `tools/phase11/parse_krater_draftlog.py`.
This is real original Krater + verified original stock Basalt pack + original rebuilt blended v9
sidecar on one RX 7900 XTX; it is already much higher acceptance than Strata's EAGLE-3 v9/v10
over Uncensored (raw64 teacher-forced d1 20.6%, English d1 55.3%, JSON d1 69.1%, but natural
generation acceptance at d1 only ~46–75%, and native default MTP still slower than default off).
Compare on identical prompt families only with caveat: fixture sampling/prompt differs from Strata
chat tests, so the controlled stock-vs-Uncensored conclusion also uses the validated independent
NumPy math and Strata's own measurements, not this row alone.

## K4 published default (actual runtime: spec=4, lookup=3; same runtime configuration as K3 explicit EAGLE-3 + suffix3)

Command: `basalt-bench --model PACK --gpu 0 -t conv,struct,prose -r 1 -o json --logs
results/logs/k4_default_published -- --max-context 131072` (no --spec, no --suffix-draft).
Runtime `engine_args` has no explicit spec/suffix; `engine_info`: spec=4, lookup=3, mtp_max=0,
context=131072, kv=fp8, single GPU. JSON `results/k4_default_published.json`, draft log
`results/logs/k4_default_published/draft.log`.

| fixture | tokens | decode ms | tok/s | drafted | accepted | acceptance | tok/window | windows | mean T | mean draft len | ms/window |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| conv temp0.6 | 1200 | 5115.5 | 234.581 | 1036 | 838 | 80.888% | 3.3085 | 363 | 3.8540 | 2.8540 | 14.092 |
| struct temp0 | 8192 | 46541.7 | 176.014 | 4113 | 4092 | 99.489% | 1.9978 | 4101 | 2.0029 | 1.0029 | 11.349 |
| prose temp0.6 | 1200 | 3546.8 | 338.333 | 1166 | 1003 | 86.021% | 5.9167 | 204 | 6.7157 | 5.7157 | 17.386 |
| token-weighted | 10592 | 55204.0 | **191.87** | | | | | | | | |

Draft log window distribution and suffix share (column 3 `from-suffix`): conv T4=299, T3=49,
T2=7, T1=2, plus suffix windows T8=3,T5=2,T6=1 (38 suffix windows); prose suffix windows 151/204
(T8=150,T7=1), T4=26,T3=7,T2=18,T1=2; struct 4092 T2 windows all marked from-suffix plus 7 T4
and2 T1. `lookups/hits` counters in JSON are 0 because these are suffix-drafter windows chosen by
DraftPolicy, not counted by MTP draft counters. This is why the published default with suffix3
is dramatically faster than EAGLE-only spec4 suffix0 on these fixtures: suffix lookup extends
beyond MTP's 4-token limit to 8 and raises accepted tokens/window. It is fixture-dependent
(struct/prose repeat); natural six write tasks in `bench.py` are the official comparison.

## K0 and K1 at context 131072 (original Krater, one GPU)

K0: `--spec 0 --suffix-draft 0`, JSON `results/k0_off_128k.json`, runtime info spec=0 lookup=0,
expert_slots=5572, same 50.3 GiB load ≈125–133 s. Per fixture: conv 100.066 tok/s (1200 tok,
11992.1 ms, 9.994 ms/win, verify T1 9.944 ms); struct 106.569 tok/s (8192 tok, 76870.6 ms,
9.384 ms/win, verify9.432); prose 99.5421 tok/s (1200 tok,12055.2 ms,10.046 ms/win, verify10.011).
Weighted all3: 10592 tokens /100917.9 ms = **104.957 tok/s**. This is the real original
MTP-off reference on this machine (not llama.cpp 34 tok/s from published table).

K1: env `BASALT_KRATER_MTP=0`, `--spec 4 --suffix-draft 0`, so the pack's own built-in MTP
weights draft instead of the external `.mtp` sidecar. JSON `results/k1_builtin_mtp_spec4.json`.
Info spec=4 lookup=0 expert_slots=5452. Per fixture: conv 125.245 tok/s (drafted699 accepted395
=56.51%, mean T1.868, 1.491 tok/win, 11.902 ms/win); struct 95.4098 tok/s (drafted only14,
accepted0, mean T1.0017, 99.853% windows T1; adaptive policy mostly stopped drafting built-in
MTP because it did not match this fixture), 85.861 s; prose 299.82 tok/s (drafted917 accepted887
=96.73%, mean T3.93, 3.834 tok/win,12.787 ms/win). Weighted all3: 10592 tokens /99444.8 ms =
**106.511 tok/s** (+1.48% over K0 overall: conv +25.2%, struct −10.5%, prose +201%; struct's
8192 tokens dominate the weighted mean). Verify medians ms: conv T1 9.9,T2 10.799,T3 11.834,T4
12.84; struct T1 9.353,T2 10.104,T3 18.684; prose T1 10.334,T2 11.285,T3 20.745,T4 11.275.

## Strata round timing and oracle (native diagnostics, env-gated)

`STRATA_NC_MTP_ROUND_TIMING=1` on strict-parity English d3 (61 rounds, vlen4, mean accepted
1.082): draft 1.916 ms, target_submit 18.302 ms, verify_wait 1.100 ms, rollback_refresh 0.306 ms,
round 21.624 ms. Target verification is ~90% of round; draft/refresh are cheap. Oracle file
`results-opt/phase11/oracle/english_parity_320.ids` (strict parity MTP-off English gen320;
232 generated tokens before EOS). All oracle outputs below are byte-identical to off SHA
`fa168e7455eee4a55925a59064381c08e4c7f651a0b22db1d07db913dbc5bc78` (673 B).

Final clean O1 target_only (skip draft/refresh; cost floor): T2 d1 120.02 tok/s (64 rounds,
submit15.60/wait.92/round16.52 ms), T3 d2 162.43 (43,17.13/1.03/18.16), T4 d3 203.30 (32,
18.38/1.12/19.50), T5 d4 233.95 (26,19.61/1.25/20.86), T6 d5 258.17 (22,20.95/1.39/22.34).
Final clean O2 full (real draft chain + refresh, oracle proposals, 100% accepted): T2 113.19
tok/s (round17.52: draft.61/submit15.60/wait.93/rollback.39), T3 148.21 (19.90:1.25/17.16/
1.04/.45), T4 180.79 (21.93:1.88/18.46/1.11/.48), T5 203.74 (23.95:2.53/19.66/1.24/.53),
T6 221.09 (26.08:3.15/20.99/1.38/.56). Earliest preliminary O1/O2 numbers were contaminated
by background SHA/build/CTest activity (e.g. anomalous T5 O2 97.82); questionable points were
rerun clean (`*_r2`), final values above are monotonic and use only clean runs. T4/T5/T6 exceed
fastest default MTP-off (~150 tok/s); T2/T3 do not even at 100%. Diagnostic upper bounds only,
not actual model throughput; no claim of achieved production speedup.

O3 controlled acceptance, target_only, T4 d3 gen128, seed4242 (`oracle_O3_q*_d3`):
q=0 → observed 0/381=0%, 127 rounds,54.51 tok/s; q45 →55/222=24.8%,74 rounds,90.63 tok/s,
1.74 tok/round; q69 →73/162=45.1%,54 rounds,122.69 tok/s,2.35; q86 →87/123=70.7%,41
rounds,160.17 tok/s,3.12; q95 →95/99=96.0%,33 rounds,197.66 tok/s,3.88; q100(O1 d3)
→96/96=100%,32 rounds,203.30 tok/s,4.00. All outputs identical to baseline. Round timing
target_only: submit17.17–18.32, wait1.08–1.12, rollback/refresh0.009–0.075 (refresh skipped),
round18.325(q0)→19.451(q95) ms. Controlled q is per-position correctness probability; observed
accepted/offered follows (q+q²+q³)/3 approximately. Synthetic diagnostic, not real inference.

`ctest` after instrumentation: 13/13 passed (`results-opt/phase11/ctest_after_oracle.log`).

## Original Krater pure-MTP window sweep 2..8 (EAGLE v9, suffix0)

Fresh process per N, `-t conv,prose`, context131072, no `--seed` passed so each sampled fixture
run has a different trajectory. JSON `results/k2_eagle_spec{2,3,5,6,7,8}_suffix0.json`.
N=2: conv 88.71 tok/s accept0.00% meanT1.639; prose153.64 accept85.93 meanT1.887.
N=3: conv189.60 acc68.19 meanT2.971; prose91.34 acc3.90 meanT1.064.
N=4 (earlier K2 full run): conv126.626 acc64.82 meanT1.7646; prose148.596 acc65.41 meanT2.3036.
N=5: conv191.42 acc63.40 meanT3.342; prose90.12 acc0.00 meanT1.157.
N=6: conv126.83 acc68.33 meanT1.723; prose265.73 acc92.13 meanT3.671.
N=7: conv162.35 acc38.17 meanT3.852; prose271.72 acc90.54 meanT3.915.
N=8: conv120.34 acc41.30 meanT2.184; prose199.06 acc88.27 meanT2.667.
Sampling variance/adaptive policy dominate width trend; these are actual original-engine runs,
not a controlled same-text sweep. Controlled width/cost evidence is O2/O3.

## Original bench.py (six tasks400 tokens + read Hamburg, K4/K2/K0)

Original `krater/bench.py` against localhost `basalt serve`, one visible GPU, max-context
131072, temp1 top_p0.95; files `results/benchpy_*_benchpy.txt`, server logs
`results/server_*_benchpy.log`; servers killed after each run.
K4 default (spec4 lookup3): reasoning1/2/new code/edit file/json/prose =124.9/140.6/146.4/
166.2/163.7/120.2 tok/s, AVERAGE **141.5** (2394 tokens), read prefill4927 tok/s, TTFT4.93 s,
prompt24287 tokens, Hamburg number **found**.
K2 EAGLE-only spec4 suffix0: 128.9/143.8/146.5/155.9/152.5/125.5, AVERAGE **141.3**, read
prefill4910 tok/s, TTFT4.95 s, prompt24287 found.
K0 MTP off spec0 suffix0:97.6/98.3/97.6/97.4/97.0/97.1, AVERAGE **97.5**, read prefill5000
tok/s, TTFT4.86 s, prompt24287 found. Natural write +44.9% (K2)/+45.1% (K4) over off; suffix
gain on natural tasks within run variance; published160 vs our141.5 is different machine.

## Final state / remaining limits

All planned original Krater measurements (K0/K1/K2/K3≡K4 runtime, windows2..8, fixture
acceptance/verify timing, original write/read) and clean O1/O2/O3 runs are complete. Detailed
Russian report: `PHASE11_KRATER_REPORT.md`; final CTest 13/13. Still not done: loading the
Uncensored GGUF into original Krater or stock Basalt into Strata (no production-conversion
attempted), so stock-vs-Uncensored is an evidence-based diagnosis rather than one-engine A/B;
production multi-token GPU ring/direct_small port was not attempted after measuring its
break-even would still require much higher real acceptance; no custom EAGLE training was run.
