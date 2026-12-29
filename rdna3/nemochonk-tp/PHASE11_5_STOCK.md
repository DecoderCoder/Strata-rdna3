# Phase 11.5 — original stock Mistral 5 Nano Basalt pack on native Strata

Status: implementation, real-stack correctness gate including per-step logits/KL vs
Krater, MTP plain/v9 load checks, Uncensored A/C regression, CTest (16/16), stock
benchmark matrix (prose/JSON/multi-turn/sustained 256/six write tasks/Hamburg 32K)
and manifest/hash/health checks completed on the original
`D:\LLM\Strata\Strata-rdna3` checkout (branch `perf/nemochonk-phase`, implementation
commit `3effc7a8`, base `c0b1314c`).  Production services were not started; the existing
Uncensored deployment files were only read.  Measurements are kept on the server under
`build-nemochonk-phase-compact/results-opt/phase11_5_stock/` (not committed to Git).

## 1. Frozen inputs and server state

- Target pack (read-only, never modified):
  `Z:\AI\models\Krater-Mistral-5-Nano-Basalt\Mistral-5-Nano-Preview-MXFP4.basalt`,
  59,214,119,810 bytes, SHA-256
  `a4112e8130f4ac34979a4e3b41ef93327786e5cb85a8ccc64d8a25a653fcc200`.
- Stock v9 sidecar (already blended at 0.5, not blended again):
  same name plus `.mtp`, 114,851,840 bytes, SHA-256
  `3b78b1a8bc861c356971cd98f3c1fed3f95a49c9c3f6a32bc77ba27ac2e19fd0`.
- Pre-change executable frozen before any build:
  `results-opt/phase11_5_stock/baseline/strata-nemochonk-pr.baseline-07ccd9ab`,
  SHA-256 `07ccd9ab95803c60ff9466030fce8c438afa91c45301eca5ee836e7d2826db10`
  (matches Phase 11.4 final).
- New build (Release, `-O3 -DNDEBUG`, HIP clang, gfx1100) is
  `build-nemochonk-phase-compact/strata-nemochonk-pr`.  Manifest:
  `results-opt/phase11_5_stock/manifest.txt` (source/binary/model hashes and exact
  server build state).
- No checkpoint downloads, training, fine-tuning, dataset creation, Russian-specific
  adaptation or driver/firmware/power/reboot changes were performed.

## 2. Native read-only Basalt v2 adapter

Files added/changed:

- `engine/src/nemochonk/nc_basalt.hpp` — strict Basalt v2 header/section/meta/tensor/
  `experts.layout` parser, bounded JSON reader, explicit stock→NemoChonk mapping and
  draft overlay parser.
- `engine/src/nemochonk/nc_gguf.hpp` — `open_basalt()` target/sidecar source kinds;
  virtual tensor table over existing `NcGgufDir`; exact MXFP8→FP8_B32 byte shuffle and
  decode; prebake/rank-preserving readers; expert up/down readers; no second pack.
- `engine/src/nemochonk/nc_config.hpp` — Basalt uses the consolidated GGUF
  householder-outer GDP path (adapter permutes the stored GDP tensors, see §3).
- `engine/src/nemochonk/nc_tekken.hpp` — token type 4 (`[THINK]`, `[/THINK]` ids 34/35)
  is treated as special/control like type 3, preserving the 1000-entry special prefix.
  Uncensored GGUF uses type 3 for those ids and is unchanged.
- `hip/nc_basalt_test.cpp` — CPU regression: JSON strictness, E4M3FN/UE8M0 special
  values, independent MXFP8 block decode and FP8_B32 round trip, malformed header and
  sidecar fail-closed cases.
- `hip/nc_basalt_inspect.cpp` (`strata-basalt-inspect`) — inspection mode; reads only
  headers/table and small probes, no GPU.

### 2.1 Fail-closed checks in inspection mode

`strata-basalt-inspect PACK.basalt [PACK.basalt.mtp]` validates:

1. `BASALTMF` magic, version 2, exact file size, section names/count, 64-bit bounds,
   section non-overlap; rejects unknown/duplicate sections.
2. Meta JSON format/version/architecture and the complete stock geometry: 72-sublayer
   pattern, width 3072, vocab 262144, 16 DSA heads × 256, 1 KV head, indexer 4 × 128
   top-k 2048, GDP 24 heads/3 Householder steps/K128/V64/conv4, residual 3 streams
   max_forget 0.1, 512 experts top-10 scale 3.16 latent 768 intermediate 4096,
   clamp 16, 1 NextN layer depth 3. Any other value/type fails.
3. All 1048 tensor metadata entries: F32 id 0 / BF16 id 30 / MXFP8 id 46 consistency;
   positive integer shapes; 64-bit product byte checks (MXFP8 requires rank 2,
   K%128=0, rows%16=0, bytes=rows*(K/128)*132); all ranges inside the `gguf` section
   (section-relative offsets) and pairwise non-overlapping, including vision tensors.
4. `experts.layout`: exactly 29 unique banks × 512 experts of 3,342,336 bytes,
   type 39 for both up and down, bank ranges inside `experts` and non-overlapping.
5. Every non-vision pack tensor is consumed exactly once by the explicit mapping;
   missing/unknown text tensors fail.  Exactly 186 vision tensors are deliberately
   skipped and printed: `v.patch_embd`, `v.ln_pre`, `v.merger`, `v.pre_proj_norm`,
   `v.adapter_in`, `v.adapter_out`, and for 30 `v.blk.N` blocks: `attn_norm`,
   `attn_out`, `attn_qkv`, `ffn_down`, `ffn_gate_up`, `ffn_norm`.
6. Sidecar: 8-byte little-endian header length ≤1 MiB, JSON object of
   `name→[offset,bytes]`, all ranges inside the sidecar and non-overlapping, supplied
   names restricted to the 15 plain MTP dense tensors plus `mtp.fuse`, byte sizes equal
   to the pack's own MTP tensors; every supplied entry must be consumed; no double blend.

Actual stock inspection (saved under `results-opt/phase11_5_stock/inspection/`):
1075 virtual tensors for the target view including the embedded plain MTP block
(`blk.40.*`), 40 mixer blocks (32 GDP, 8 DSA, 28 MoE, 4 dense), 186 skipped vision
tensors; sidecar view 28 virtual tensors with `mtp.fuse` (MXFP8 3072 rows × 9216 K,
29,196,288 bytes) and missing router-bias/indexer/experts resolved from the pack.

### 2.2 Explicit block mapping and layout hazards

The 72-letter stock pattern is parsed as 40 mixers (`M` GDP, `*` DSA); a following `E`
is the MoE for that block and a following `-` is its dense FFN.  The resulting 40
consolidated blocks match the existing Uncensored GGUF names and dimensions one-to-one
(all 1048 name/shape pairs checked; zero missing/mismatched).  The parser is in
`nc_basalt.hpp`; first/last mappings: block 0 = mixer sublayer 0 GDP + dense FFN
sublayer 1; block 3 = DSA sublayer 5 + MoE bank 0; block 39 = GDP sublayer 70 + dense
FFN sublayer 71; MTP bank 28 = pack `mtp.*`.

Layouts verified both by Krater source and by comparing mapped values with the
existing Uncensored GGUF (the Uncensored experts are byte-identical for the first
expert of all 28 banks; dense tensors/correlations >0.999 where the checkpoints
differ):

- Embedding: BF16 `[vocab][3072]` rows, read directly; BOS once in the tokenizer.
- GDP `gdp_in` rows: `[Q 3072 | K 9216 (head-outer, step-inner) | V 4608 (head-outer)
  | gate 1536]`; `gdp_ab` rows: `[alpha 24 | beta 72 (head-outer)]`; `gdp_conv` is
  channel-major `[16896][4]` (Q, K, V order); `gdp_out` is `[K=1536][rows=3072]`.
- DSA `attn_qkv` rows: `[Q 4096 | K 256 | V 256]`; `idx_kw` BF16 rows 0..127 are
  `indexer.attn_k.weight`, rows 128..131 are `indexer.proj.weight`, rows 132..143 are
  padding (not consumed); `idx_q` is `[K=3072][rows=512]`.
- MoE: router/latent/shared projections mapped directly; routed expert blob is
  `[up 1,671,168 | down 1,671,168]` (type 39, scale then 16 low/high nibble bytes) and
  is read slice-by-slice from the read-only `experts` section; bank 28 stays unloaded
  for MTP-off runs.
- GDP `K/V` rows, `beta` rows and `conv` K/V channels are stored head-outer in Basalt
  and householder-outer in the established NemoChonk GGUF loaders.  The adapter
  performs this lossless permutation (`Mxfp8GdpK`, `Mxfp8GdpV`, `Bf16GdpBeta`,
  `F32GdpConv`) and uses the proven GGUF `gdp_hh_outer=true` path.  Without this
  permutation the first run produced finite but wrong repetitive tokens
  (`" Paris, Paris, the Paris, the"`); with it the output matches Krater.
- GGUF prebaked parameter conventions are reproduced by the adapter: hyper-connection
  read logits → `sigmoid(x)`, write logits → `2*sigmoid(x)`, retain logits → diagonal
  3×3 `1 - 0.1*sigmoid(-x)`, head/MoE read → sigmoid; `ssm_a` → `-exp(A_log)`.
  All other small tensors are passed through bit-exactly (F32) or BF16.

### 2.3 Exact MXFP8 unpack and runtime quantization

Basalt MXFP8 type 46 blocks are four UE8M0 scales followed by 128 E4M3FN codes per
132 bytes.  `basalt::e4m3fn_to_f32` decodes E4M3FN (NaN at 0x7F/0xFF, subnormals
`m*2^-9`); `basalt::ue8m0_to_f32` uses Krater's scale convention
(`2^(e-127)`, `0 → 2^-127`, `0xFF → 0`).  The adapter shuffles each 132-byte block
losslessly into four 33-byte `[32 codes | 1 scale]` FP8_B32 blocks of equal total size,
then decodes rows exactly to F32 on the host.  `nc_basalt_test` checks this against an
independent decoder and special values.

Runtime quantization remains Strata's profile behavior and is documented, not hidden:
profile A and C set `STRATA_NC_DENSE_Q8=1` and `STRATA_NC_DENSE_Q4=1`; the TP loader
uses Dense Q4 for dense linears (including `output.weight` and MTP dense projections)
and BF16 for router/latent/activations; the routed experts stay MXFP4 type 39 and are
repacked with the existing row/column repackers.  Profile A/C differ in attention/W2
layout as before.  Therefore stock Strata is not expected to be byte-identical to
Krater's MXFP8/BF16 arithmetic, even with identical stored values.

## 3. Correctness evidence (MTP off)

Reference: original Krater working port, stock pack, `--gpu 0 --kv fp8 --spec 0
--suffix-draft 0` (the Mistral5 adapter accepts fp8/int8 KV; Strata uses BF16 KV), raw
token IDs `1,2599,9056,1398,10188,1460` ("The capital of France is"):

```
Krater stock off greedy: 13125 1046 3339 1460 1327 24996 11205 1320
                         " Paris. It is the largest city in"
Strata stock A  off:     13125 1046 3339 1460 1327 24996 11205 1320 10188 1413 1460 10540 1476 3644 11256 11463
                         " Paris. It is the largest city in France and is known for its rich history"
Strata stock C  off:     identical token IDs to A (same SHA-256 of ids file: 05e100df311d600a…)
```

The first eight greedy IDs agree exactly with Krater; Strata continues coherently.
All mapped tensor values were checked against the existing Uncensored GGUF (same base
geometry): norms/convolution/normalization F32 values exact, experts byte-identical,
dense MXFP8 vs Q8 correlations 0.9993–0.99999, router exact.

### 3.1 Per-step logit / KL parity against Krater

Krater `--diag-logits PATH` (Mistral5 already had this diagnostic; no Krater code was
modified) wrote 8 × 262,144 F32 rows for the same prompt/gen (`--max-new 8 --spec 0
--suffix-draft 0 --kv fp8`, one GPU).  Strata `STRATA_NC_ENABLE_LOGIT_CAPTURE=1
STRATA_NC_LOGIT_CAPTURE_PATH=...` wrote `NCLOGIT1` records (rank-major halves
reassembled to full vocab); both runs emitted identical eight token IDs.  Metrics are
in `results-opt/phase11_5_stock/logits/compare_{A,C}_vs_krater.json`; script
`tools/phase11/phase11_5_compare_logits.py`.

| run (8 rows: prompt pos 5, then decoded pos 6–12) | top-1 match | mean KL(Krater→Strata) nats | mean KL(Strata→Krater) nats | mean logit RMSE | mean logit correlation | top-5 / top-10 / top-32 / top-100 overlap |
|---|---:|---:|---:|---:|---:|---|
| Strata profile A (Dense Q4, BF16 KV) | 8/8 | 0.04183 | 0.04470 | 0.5294 | 0.96805 | 36/40, 70/80, 220/256, 690/800 |
| Strata profile C (Dense Q4, col W2, BF16 KV) | 8/8 | 0.04303 | 0.04759 | 0.5366 | 0.96809 | 36/40, 70/80, 220/256, 690/800 |

Per-row top-1 is the same token at every position; the residual distribution shift
(≈0.04 nats, logit RMSE ≈0.5) is consistent with profile A/C's documented Dense Q4
weight quantization (and Krater's FP8 KV) rather than a wrong tensor mapping.  A
diagnostic-only BF16-dense prefill run (not one of the supported A/C profiles) gave
row 0 KL(Krater→Strata)=0.0004 nats, RMSE=0.0409, corr=0.99981, top-32 30/32,
top-100 100/100, confirming the mapped weights/prefill math are very close to Krater.
That out-of-profile run then decoded incoherently after the first token (the direct
BF16 dense decode path is not validated here and is not used by profiles A/C); this is
recorded as an observation, not a claimed supported mode.

### 3.2 Tokenizer parity (plain encoder, type-4 and Unicode/code cases)

`tools/phase11/phase11_5_tok_dump.cpp` compiles CPU-only against `nc_tekken.hpp` and
loads `TekkenTokenizer::load_auto` directly from the Basalt pack (no GPU/engine load);
`tools/phase11/phase11_5_tok_krater.py` runs Krater's reference
`tools/tokenizer.py:Tokenizer.from_metadata` on the same pack metadata.  Corpus
`phase11_5_tok_corpus.txt` (18 lines) covers plain English, leading/trailing/multiple
spaces and tabs, code with punctuation/comments, Russian, Chinese, Arabic, emoji,
combining marks, digit runs, mixed case, large/decimal/hex numbers, JSON, accented
text, and literal type-4 `[THINK]` / `[/THINK]` tokens.  **All 18 lines produced
byte-identical ID sequences** (`logits/tok_strata_ids.txt` vs
`logits/tok_krater_ids.txt`; `diff` empty, exit 0).  CLI prompts add BOS once in
Strata exactly as the six-ID Krater parity prompt demonstrates.  Chat-template
rendering/system/reasoning prompts were not separately diffed in this pass.

## 4. Existing Uncensored regression and MTP

Uncensored baseline executable vs new build, same command each (`--chat` raw greedy,
profile A/C, BF16 KV, gen 16): all four A/C runs produced identical token IDs
(SHA-256 `bc69ee9684b55e64…`), output
`" Paris. The city is located in the north of the country, on the river"`.  No
GGUF/Safetensors behavior changed.

Stock MTP checks on the same prompt (BF16 KV, profile A, greedy, `gen 16`):

- plain pack MTP (`--mtp 1 --mtp-depth 3 --mtp-adaptive 0 --mtp-sample 1`, pack
  `blk.40.*`, draft bank 28): log `draft_kind=plain-mtp draft_kv=bf16 draft_layers=1`;
  `[verify] dispatch=verify_direct T=4`; output identical to MTP-off; accepted 10/21
  (47.6%, 2.43 tok/step).
- verified v9 sidecar (`--mtp-gguf PACK.basalt.mtp`, `STRATA_NC_EAGLE3=1`,
  `STRATA_NC_VERIFY_DIRECT=1`): log `draft_kind=eagle3-3tap`; `mtp.fuse` present;
  output identical to MTP-off; accepted 10/21 on this short prompt.

The sidecar is loaded only as an overlay: 15 supplied dense MTP tensors replace the
pack's plain tensors, `mtp.fuse` is added, and router bias/indexer tensors/experts are
resolved from the stock pack (no v10 substitution, no double blending).

## 5. Measurements

One fresh process per measurement (weights cold in process; page cache warm across
runs).  2× RX 7900 XTX, TP2/EP2, BF16 KV, `STRATA_NC_TP_SPILL=46
STRATA_NC_TP_SPILL_STAGE=16 STRATA_NC_SPILL_DECODE_RING=1`, profile A or C as noted,
chunk 192, ctx 8192, 32 CPU threads, expert profile `nemochonk.eprof.mixed`
(the harness's standard file).  Allocation is identical for all configs:
per rank dense=1.23 GiB, kv+scratch=0.15 GiB, EP=[0..256)/[256..512) 19.70 GiB.
`load_s` is the engine's internal load/placement time; `req_ms` is the engine request
time (prefill+decode), `wall_s` includes process start/teardown.  `decode_tps` is
engine-reported target decode throughput; `ITL p50/p95` include speculative rounds.
Every config's generated token IDs hashed identically within each workload (output
SHA-256 prefix shown), i.e. MTP is lossless for these greedy runs.

### 5.1 Short natural chat, profile C, english prompt, 31 prompt tokens, gen 128

| config | load_s | internal prefill s | decode tok/s | tg_s | req_ms | ITL p50/p95 ms | accept % (n/draft) | tok/step | wall_s | output sha |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| off | 58.40 | 0.0565 | 149.68 | 0.848 | 904.99 | 6.55 / 7.63 | — | — | 61.90 | c8dcd17ffe |
| plain MTP d3 | 59.61 | 0.0573 | **161.27** | 0.788 | 844.81 | 4.30 / 13.05 | 37.2 (67/180) | 2.12 | 63.09 | c8dcd17ffe |
| v9 fixed d2 | 59.25 | 0.0574 | 159.15 | 0.798 | 855.44 | 5.47 / 12.05 | 43.4 (59/136) | 1.87 | 62.75 | c8dcd17ffe |
| v9 fixed d3 | 59.49 | 0.0577 | 158.55 | 0.801 | 858.72 | 4.46 / 13.64 | 36.1 (66/183) | 2.08 | 62.89 | c8dcd17ffe |
| v9 auto5 (no suffix) | 59.76 | 0.0574 | 154.08 | 0.824 | 881.60 | 5.80 / 11.83 | 43.4 (46/106) | 1.85 | 63.17 | c8dcd17ffe |
| v9 auto5s (+lookup 3, max 5) | 59.51 | 0.0581 | 151.00 | 0.841 | 899.20 | 5.89 / 11.79 | 41.0 (41/100) | 1.80 | 63.06 | c8dcd17ffe |

Plain MTP is the fastest here (+7.7% decode vs off); v9 fixed/adaptive does not beat
plain on this short prose prompt, although its acceptance percentage is higher at
small depth.  Policy rounds: auto5 81/127 emitted; auto5s 84/127.

Three alternating fresh-process rounds (orders off→plain→auto5s, reversed, then
off→plain→auto5s again; `bench_C_english128_finalists3/results.json`) confirm the
finalist ordering with very low spread:

| finalist (3 runs) | decode mean tok/s (min–max) | accept mean % | request ms mean | load_s mean | ITL p50/p95 mean ms | output sha |
|---|---:|---:|---:|---:|---:|---|
| off | 149.59 (149.33–149.82) | — | 909.41 | 59.10 | 6.55 / 7.65 | c8dcd17f (all 3) |
| plain MTP d3 | **161.24 (161.07–161.32)** | 37.2 | **847.79** | 61.08 | 4.34 / 13.08 | c8dcd17f (all 3) |
| v9 auto5s | 151.21 (151.04–151.37) | 41.3 | 917.68 | 59.76 | 5.87 / 11.71 | c8dcd17f (all 3) |

Plain MTP wins this short-prose final: +7.8% decode and −6.8% request time vs off;
v9 auto5s is +1.1% decode but its policy overhead makes request time slightly worse
than off on this workload.  Auto5s/MTP outputs were token-identical across all rounds.

### 5.2 JSON response, profile C, json prompt, 36 prompt tokens, gen 128

| config | load_s | internal prefill s | decode tok/s | tg_s | req_ms | ITL p50/p95 ms | accept % (n/draft) | tok/step | wall_s | output sha |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| off | 58.54 | 0.0575 | 149.81 | 0.848 | 905.28 | 6.58 / 7.53 | — | — | 62.07 | 5956fef40a |
| v9 fixed d3 | 59.33 | 0.0587 | **193.75** | 0.655 | 714.20 | 3.68 / 13.12 | 55.1 (81/147) | 2.65 | 62.69 | 5956fef40a |
| v9 auto5 | 60.22 | 0.0588 | 190.92 | 0.665 | 724.03 | 4.21 / 13.03 | 54.7 (75/137) | 2.53 | 63.58 | 5956fef40a |
| v9 auto5s (+lookup 3, max 5) | 59.98 | 0.0576 | 185.15 | 0.686 | 743.51 | 4.50 / 13.01 | 48.3 (56/116) | 2.33 | 63.36 | 5956fef40a |

v9 clearly helps structured JSON: +29.3% decode for fixed d3 vs off, +27.5% auto5,
+23.6% auto5s.  Suffix lookup slightly dilutes the strong neural acceptance here.
Policy rounds auto5 52/127, auto5s 55/127.

### 5.3 Multi-turn, profile C, multi.tsv, 53 prompt tokens, gen 128 (EOS at 31 tokens)

| config | load_s | internal prefill s | decode tok/s | tg_s | req_ms | ITL p50/p95 ms | accept % (n/draft) | tok/step | wall_s | output sha |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| off | 58.46 | 0.0677 | 140.85 | 0.213 | 280.68 | 6.78 / 8.39 | — | — | 61.35 | c9f4f326e6 |
| plain MTP d3 | 59.58 | 0.0689 | 172.21 | 0.174 | 243.13 | 4.71 / 10.65 | 52.8 (19/36) | 2.58 | 62.44 | c9f4f326e6 |
| v9 fixed d3 | 59.64 | 0.0689 | 172.09 | 0.174 | 243.18 | 4.74 / 10.70 | 52.8 (19/36) | 2.58 | 62.45 | c9f4f326e6 |
| v9 auto5s | 59.73 | 0.0688 | 157.26 | 0.191 | 259.56 | 5.90 / 11.82 | 57.7 (15/26) | 2.07 | 62.64 | c9f4f326e6 |

Short 31-token multi-turn response: plain and v9 d3 tie (~+22% vs off); auto5s highest
acceptance percentage but slower due to adaptive overhead.  Policy rounds 16, emitted 29.

### 5.4 Sustained 256-token answer, profile A, english prompt, 31 prompt tokens, gen 256

| config | load_s | internal prefill s | decode tok/s | tg_s | req_ms | ITL p50/p95 ms | accept % (n/draft) | tok/step | wall_s | output sha |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| off | 56.18 | 0.0587 | 145.16 | 1.757 | 1815.46 | 6.79 / 7.61 | — | — | 60.63 | 820ab981e9 |
| plain MTP d3 | 57.35 | 0.0591 | 160.71 | 1.587 | 1645.74 | 4.46 / 13.23 | 38.1 (137/360) | 2.14 | 61.60 | 820ab981e9 |
| v9 fixed d3 | 57.09 | 0.0598 | 160.43 | 1.589 | 1649.33 | 4.61 / 13.15 | 37.5 (135/360) | 2.12 | 61.38 | 820ab981e9 |
| v9 auto5 | 57.48 | 0.0592 | **161.65** | 1.577 | 1636.69 | 5.77 / 11.74 | 48.5 (112/231) | 1.96 | 61.68 | 820ab981e9 |
| v9 auto5s | 56.75 | 0.0588 | 161.00 | 1.584 | 1642.63 | 5.71 / 11.77 | 48.9 (107/219) | 1.96 | 61.02 | 820ab981e9 |

Profile A sustains ~161 tok/s with MTP vs 145 off (+11.4% for auto5); plain/v9 fixed
d3 ~160.4–160.7; all beat off, v9 adaptive edges plain on the 256-token run.  Note the
short process wall time is dominated by ~57 s weight load; throughput is engine decode.
Policy rounds auto5 143/255 emitted.

### 5.5 Original Krater six 400-token write tasks and Hamburg 24,287 (profile C)

Runs are launched sequentially in the same harness with the exact original prompt
files (sampling: temp 1.0, top_p 0.95, min_p 0.005, seed 42, reasoning low, gen 400;
configs off and v9 auto5s) and Hamburg prompt (gen 256, reasoning high, greedy, ctx
32768 chunk 8192 spill 64 stage 16 with `STRATA_NC_TP_PHASE_RESIDENT=1
STRATA_NC_TP_PHASE_POLICY=krater STRATA_NC_TP_FAST_RELOAD=1 STRATA_NC_GPU_PLAN=1`,
configs off and auto5s).  Results are saved under
`results-opt/phase11_5_stock/writes/*/results.json` and
`hamburg_32k_C/results.json`.  Sampled auto5s text hashes differ from off (sampling
trajectory/RNG differs); no semantic quality grading was done, so these are throughput
and acceptance measurements, not a claim of identical sampled text.  Greedy runs in
§5.1–5.4 and Hamburg are token-identical.

| task (profile C) | prompt tok | off load_s / decode tok/s | auto5s load_s / decode tok/s | delta decode | auto5s accept % (n/draft) | off req_ms | auto5s req_ms |
|---|---:|---|---|---:|---:|---:|---:|
| write_reasoning_1 | 60 | 58.54 / 145.78 | 59.20 / 148.93 | +2.16% | 49.5 (49/99) | 2813.53 | 2757.16 |
| write_reasoning_2 | 55 | 58.65 / 144.99 | 59.27 / 149.01 | +2.77% | 36.7 (66/180) | 2823.23 | 2749.58 |
| write_new_code | 46 | 59.09 / 144.50 | 59.23 / 147.06 | +1.77% | 41.2 (129/313) | 2822.84 | 2775.54 |
| write_edit_a_file | 1273 | 58.79 / 146.25 | 60.04 / 175.39 | +19.93% | 45.3 (92/203) | 3600.99 | 3168.83 |
| write_json | 60 | 58.61 / 145.20 | 58.82 / 144.66 | -0.37% | 56.0 (93/166) | 2822.75 | 2833.95 |
| write_prose | 38 | 58.40 / 145.74 | 58.92 / 145.77 | +0.02% | 54.7 (98/179) | 2799.28 | 2799.23 |

Auto5s gives its clear write-task win on the long code-edit prompt (+19.9%, decode
ITL p50 6.74→4.46 ms) and small wins on reasoning/code; sampled JSON/prose are
throughput-neutral in this single seed.  All twelve generated 400 tokens (rc=0).

Hamburg long-context, 24,287 prompt tokens, profile C, BF16 KV, ctx 32768:

| config | load_s | internal prefill s (tok/s) | first token ready ms | decode tok/s (gen 68) | tg_s | accept (n/draft) | request ms | wall_s | answer |
|---|---:|---|---:|---|---:|---:|---:|---:|---|
| off | 61.34 | 6.551 (3707.64) | 6550.53 | 93.07 | 0.720 | — | 7270.43 | 72.19 | `34236` |
| auto5s | 62.72 | 5.434 (4469.60) | 5433.82 | 117.11 | 0.572 | 100% (9/9) | 6005.93 | 72.04 | `34236` |

Both Hamburg runs emitted EOS after 68 generated tokens; output SHA-256 prefix
`64f7d88094` is identical and the final answer is the strict code `34236` (reasoning
tags present; final numeric answer exact).  Auto5s acceptance on this easy extraction
is 100% (9/9), +25.8% decode and −17.0% request time vs off; the second run's faster
prefill is also affected by page cache/order, so treat prefill delta as warm-cache.

#### Hamburg 24,287 at ctx 65536 (BF16 KV, chunk 8192)

Two spill settings were tried.  With the 32K settings (`spill=64 stage=16`) the off
run fit and passed (load 61.45 s, prefill 5.217 s = 4655.37 tok/s, decode 92.61 tok/s,
request 5940.48 ms, wall 70.70 s, output SHA `64f7d88094…`, final `34236`), but
**auto5s hit `cudaMalloc(816 MiB) failed ... out of memory` during load**; the engine
auto-retried with chunk 128 (dense 1.39 GiB, kv+scratch 0.78, EP 18.93 GiB/rank) and
the degraded run took prefill 29.908 s / request 30463.9 ms / wall 167.86 s (decode
120.56 tok/s, accept 10/11, final still `34236`, output SHA `ef6388de2f…`, different
greedy wording).  That is a fallback result, not a clean 64K auto5s comparison.

Re-run with `spill=80 stage=16` at the same ctx/chunk (clean 64K fit, no OOM/retry):

| config (64K, spill80) | load_s | internal prefill s (tok/s) | decode tok/s (gen 68) | accept (n/draft) | request ms | wall_s | allocations per rank | output |
|---|---:|---|---:|---:|---:|---:|---|---|
| off | 62.91 | 5.340 (4548.04) | 96.48 | — | 6158.94 | 73.12 | dense 1.23 GiB, kv+scratch 2.97 GiB, EP=[0..256)/[256..512) 16.73 GiB | SHA `17241de60d…`, final `34236` |
| auto5s | 63.38 | 5.561 (4367.46) | 113.25 | 8/9 (88.9%) | 6258.46 | 73.72 | dense 1.76 GiB, kv+scratch 3.08 GiB, EP=[0..256)/[256..512) 17.53 GiB | same SHA/answer as off |

At 64K clean fit, both runs emit EOS at 68 generated tokens, produce token-identical
greedy output and the strict final number `34236`.  Auto5s improves decode throughput
by +17.4% (113.25 vs 96.48) but its longer prefill/overhead makes request time +1.6%
(6258 vs 6159 ms) in this single pair; wall is effectively tied (+0.8%).  Note the
64K greedy reasoning wording differs from the 32K runs (different context/spill
allocation changes near-tie picks); each off/auto5s pair inside a fixed setting is
token-identical.

### 5.7 Host peak RSS (representative finalists)

`/usr/bin/time -v` captured the whole engine process (both ranks share one host
process) on the profile-C english128 workload with the same settings as §5.1
(`results-opt/phase11_5_stock/rss/`):

| config | wall clock (s) | max RSS (KiB) | ≈ GiB | delta vs off | decode tok/s |
|---|---:|---:|---:|---:|---:|
| off | 61.94 | 11,165,400 | 10.648 | — | 149.51 |
| plain MTP d3 | 63.47 | 11,184,248 | 10.666 | +0.018 GiB | 160.79 |
| v9 auto5s | 63.68 | 11,286,224 | 10.763 | +0.115 GiB | 151.22 |

All exit 0; MTP acceptance matches §5.1 (plain 67/180, auto5s 41/99).  This is the
full process peak RSS for one pair of GPUs; it is not a per-rank figure.

### 5.8 CTest and build checks

`ctest --output-on-failure -j1` in the server build: **16/16 passed**, 0 failed,
5.19 s test time; includes new `nc_basalt_test` and the existing GPU tests
(`gpu = 4.67 sec*proc (11 tests)`).  Saved: `results-opt/phase11_5_stock/ctest.log`.
`nc_basalt_test`, target `strata-basalt-inspect PACK`, and sidecar inspection all
exited 0 (`inspection/*.log`).  Post-run and post-finalists kernel fault scan:
`-- No entries --`; no leftover `strata-nemochonk`/`basalt` processes (`health/`).
Model hashes in
`manifest.txt` match §1 exactly (pack 59,214,119,810 bytes SHA `a4112e…`, sidecar
114,851,840 bytes SHA `3b78b1…`), confirming model files were not modified.

### 5.6 Krater reference (one GPU, stock pack)

Re-run during this phase: `basalt --model PACK --expert-profile
data/profiles/mistral5-72x512.prof --tokens 1,2599,9056,1398,10188,1460 --max-new 8
--gpu 0 --kv fp8 --spec 0 --suffix-draft 0 --max-context 32768` (load/copy ~190 s,
one GPU, FP8 KV).  Output token IDs exactly match Strata's first eight greedy tokens
(§3); absolute t/s from this one-GPU FP8-KV reference are not an apples-to-apples
throughput comparison with 2-GPU BF16-KV Strata and are therefore not mixed into the
Strata A/B tables.  Prior Krater server/v9 published results remain in
`Z:\AI\krater-original\results\` and the Phase 11 report.

## 6. Limitations and next steps

- Krater logits/KL parity is now measured on one deterministic prompt (8 rows per
  profile, §3.1: top-1 8/8, mean KL ≈0.042–0.048 nats, RMSE ≈0.53).  Broader prompt
  parity is still untested.  A diagnostic BF16-dense direct run matched Krater on
  prefill row 0 but decoded incoherently; supported profile A/C runs use Dense Q4 and
  pass; no claim is made for a non-quantized dense profile.
- Three alternating fresh-process rounds were run for the profile-C english128
  finalists (off, plain MTP d3, v9 auto5s; §5.1).  All other configs/workloads were a
  single fresh-process pair (`--pairs 1`); decode differences of a few percent there
  (especially writes and short runs) are within run-to-run/page-cache noise.  Treat the
  larger effects (JSON v9 +24–29%, writes edit +20%, Hamburg +26%) as directional
  evidence and repeat those finalists with alternating rounds before claiming precise
  gains.  No warm/cold-prefix matrix beyond Hamburg's warm second run was measured.
  Total: 14 result files, 46 completed fresh-process runs in
  `results-opt/phase11_5_stock/` (plus the RSS, logits and tokenizer artifacts).
- Uncensored was not run with the exact same v9 draft weights.  This was verified,
  not assumed: the existing `NemoChonk-MTP-EAGLE3-rawbf16.gguf` export differs from
  the stock v9 sidecar on every 16 dense tensors (correlations 0.998–0.9996, but
  maxdiff up to 0.02–0.19; `mtp.fuse` corr 0.99964 vs v10's 0.8546) and its
  router-bias/indexer/expert tensors differ from the stock pack's missing entries
  resolved from bank 28 (first expert raw bytes not equal; indexer/router maxdiff up
  to 0.4–1.2).  Building the exact stock v9 draft over Uncensored would therefore
  require target-specific missing router/indexer/experts, which are not available
  without export/training; the v10 reference remains a draft-weight confound.  Its
  off/A/C regression was checked, but no new Uncensored draft A/B was run.
- All measured runs use 2× RX 7900 XTX TP2/EP2, BF16 KV; Krater reference is one GPU
  with fp8/int8 KV, so absolute tokens/s are different hardware/configuration and only
  matched Strata targets are compared as A/B.
- Host peak RSS was measured for the three profile-C english128 finalists (§5.7:
  10.65–10.76 GiB whole process); other workloads/spill settings, including 64K, were
  not RSS-instrumented.  Sampled six-write outputs differ in hash from off and were
  not semantically graded or compared token-by-token to Krater.
- 64K context was tested: clean fit/pass with spill80 (table in §5.5); spill64 OOMs
  auto5s and falls back to chunk128, documented above.  HTTP/OpenAI-compatible
  localhost endpoint, full chat-template/render cross-check against Krater (only
  plain encoder parity is reported below), and MTP per-tap/draft-recursion numeric
  tests were not completed.
- Implementation source is clean: temporary Basalt debug instrumentation in
  `nc_engine.cu`/`nc_engine_tp.inc` was removed before the final build; only the new
  adapter/tests/inspection tool and the documented small edits remain.

## 7. Reproduce

```bash
# CPU loader tests + inspection (server)
cd /home/decode/AI/strata-rdna3/build-nemochonk-phase-compact
./nc_basalt_test
./strata-basalt-inspect /home/decode/AI/models/Krater-Mistral-5-Nano-Basalt/Mistral-5-Nano-Preview-MXFP4.basalt
./strata-basalt-inspect .../Mistral-5-Nano-Preview-MXFP4.basalt .../Mistral-5-Nano-Preview-MXFP4.basalt.mtp

# Stock A/C MTP-off
LD_LIBRARY_PATH=/opt/rocm/core-10.2/lib:/opt/rocm/lib HIP_VISIBLE_DEVICES=0,1 \
STRATA_NC_TP_SPILL=46 STRATA_NC_TP_SPILL_STAGE=16 STRATA_NC_SPILL_DECODE_RING=1 \
./strata-nemochonk-pr --model /home/decode/AI/models/Krater-Mistral-5-Nano-Basalt/Mistral-5-Nano-Preview-MXFP4.basalt \
  --gpus 2 --tp 2 --ctx 8192 --chunk 192 --kv bf16 --profile A --reasoning none \
  --temp 0 --top-p 1.0 --min-p 0.005 --top-k 0 --seed 42 --cuda-graph 0 --cpu-threads 32 \
  --expert-profile off --gen 16 --chat "Explain speculative decoding …"

# v9 sidecar fixed depth 3
STRATA_NC_EAGLE3=1 STRATA_NC_VERIFY_DIRECT=1 ... ./strata-nemochonk-pr <same args> \
  --mtp 1 --mtp-gguf .../Mistral-5-Nano-Preview-MXFP4.basalt.mtp \
  --mtp-depth 3 --mtp-adaptive 0 --mtp-sample 1

# adaptive v9 + suffix lookup
STRATA_NC_EAGLE3=1 STRATA_NC_VERIFY_DIRECT=1 ... ./strata-nemochonk-pr <same args> \
  --mtp 1 --mtp-gguf .../Mistral-5-Nano-Preview-MXFP4.basalt.mtp \
  --mtp-depth 5 --mtp-policy auto --lookup 3 --lookup-max-t 5 --mtp-sample 1
```

Benchmark harness: `tools/phase11/phase11_5_stock_bench.py` (adapted from the Phase
11.4 runner; variants `off`, `plain`, `d2/d3`, `auto5`, `auto5s`; one fresh process per
measurement).  Reproducible manifest: `tools/phase11/phase11_5_stock_manifest.sh`.

```bash
# Numeric logits vs Krater (Krater already supports --diag-logits)
# Krater: ... --tokens 1,2599,9056,1398,10188,1460 --max-new 8 --spec 0 --suffix-draft 0 \
#          --kv fp8 --diag-logits krater_stock_logits.bin
STRATA_NC_ENABLE_LOGIT_CAPTURE=1 STRATA_NC_LOGIT_CAPTURE_PATH=strata_A_8rows.bin \
  .../strata-nemochonk-pr <profile A off args> --gen 8
python3 tools/phase11/phase11_5_compare_logits.py \
  --krater krater_stock_logits.bin --strata strata_A_8rows.bin

# CPU tokenizer parity (no GPU)
g++ -O2 -std=c++17 -Iengine/src/nemochonk tools/phase11/phase11_5_tok_dump.cpp -o nc_tok_dump
./nc_tok_dump PACK tools/phase11/phase11_5_tok_corpus.txt > tok_strata_ids.txt
/home/decode/AI/.venv-strata/bin/python tools/phase11/phase11_5_tok_krater.py \
  --pack PACK --corpus tools/phase11/phase11_5_tok_corpus.txt > tok_krater_ids.txt
diff -u tok_krater_ids.txt tok_strata_ids.txt

# 64K Hamburg clean fit: add --ctx 65536 --spill 80 --stage 16 with phase-resident config
# (spill64 fits off but auto5s falls back to chunk128 after the documented OOM retry).
```
