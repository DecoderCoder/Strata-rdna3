# Supported runtime profiles (Phase 10)

Phase 10 keeps two maintained user-facing profiles. Select one with
`--profile A` or `--profile C`; no environment variables are required for
either profile.

| Setting | Profile A — Quality | Profile C — Performance |
|---|---|---|
| Attention | scalar BF16 WMMA off | gfx1100 BF16 WMMA, hi+lo residual |
| Routed W2 layout | row-major lossless copy | column-cell lossless copy |
| Expert W1 prefill | BF16 W1 | BF16 W1 |
| Expert intermediate / decode W2 activation | exact BF16 | Q8 column decode / W1 BF16 prefill |
| Dense projections | Dense Q4 WMMA v2 | Dense Q4 WMMA v2 |
| KV baseline | BF16 | BF16 |
| Arithmetic | deterministic exact reference | measured approximate decode path in C; W2 layout itself is lossless |

`--profile A|C` sets the engine flags (`DENSE_Q8=1`, `DENSE_Q4=1`,
`ATTN_HILO=1`, `PREFILL_KERNEL=bf16`, `Q4_WMMA_DECODE=0`, `PROGRESS=0`, plus
attention/W2 selectors per profile). The CLI still accepts `--kv bf16|q8_0`
and the residency/phase options. Old experimental profiles B and F are not
separate recommended configurations anymore: their useful kernels remain
selectable through the advanced `STRATA_NC_*` switches without `--profile`.

```bash
# Profile A (exact quality reference)
./strata-nemochonk-pr --model "$MODEL" --chat "$PROMPT" --gen 256 \
  --gpus 2 --tp 2 --ctx 32768 --chunk 8192 --kv bf16 --profile A \
  --reasoning high --temp 0 --seed 42 --expert-profile "$EPROF"

# Profile C (performance, BF16 KV baseline)
./strata-nemochonk-pr --model "$MODEL" --chat "$PROMPT" --gen 256 \
  --gpus 2 --tp 2 --ctx 32768 --chunk 8192 --kv bf16 --profile C \
  --reasoning high --temp 0 --seed 42 --expert-profile "$EPROF"

# Profile C with Q8_0 KV (memory saving; see KV_CACHE_COMPARISON.md)
./strata-nemochonk-pr ... --kv q8_0 --profile C
```

For phase-resident long-context use (`chunk8192`, 32K) add the established
safe phase options through the environment:
`STRATA_NC_TP_SPILL=46 STRATA_NC_TP_SPILL_STAGE=16
STRATA_NC_SPILL_DECODE_RING=1 STRATA_NC_TP_PHASE_RESIDENT=1
STRATA_NC_TP_PHASE_POLICY=krater STRATA_NC_TP_FAST_RELOAD=1
STRATA_NC_GPU_PLAN=1`. The engine's automatic chunk fallback remains active.

## Advanced overrides

`STRATA_NC_*` switches remain available for development and diagnostics
without `--profile`. Useful Phase 10 additions:

- `STRATA_NC_IDX_KPG=2|4|8|16|32` — force H4 indexer keys/group (32..512
  keys/CTA); exact scores for every shape. Default T=1 long-context decode
  uses 64 keys/CTA, prefill 512.
- `STRATA_NC_TIMING_STEPS=1` — emit per-step `[nc][step]` latencies in addition
  to the always-on `[nc][timing]` summary.
- `STRATA_NC_ATTN_WMMA_Q8=1` — opt-in experimental Q8_0 WMMA attention
  prototype (numerically close to scalar Q8 but slower on current RDNA3;
  scalar Q8 remains default for `--kv q8_0`).
- `STRATA_NC_W2_COL_EXACT=1` — exact BF16 column W2 T=1 decode (bitwise
  identical to row-major deterministic, slower; use with profile C flags or
  without `--profile`). Profile A already uses exact row-major W2.

Historical B/F behavior remains reproducible with the Phase 9 env recipes in
`PHASE9_BENCHMARKS.md`; they are diagnostics, not supported defaults.
