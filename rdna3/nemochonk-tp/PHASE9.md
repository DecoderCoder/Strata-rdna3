# Phase 9 — Breaking the Krater Prefill Barrier (Strata RDNA3 NemoChonk)

Итоговый отчёт фазы 9. Все ускорения реализованы в нативном C++/HIP движке
`rdna3/nemochonk-tp`, нативная Strata-архитектура (GGUF-загрузка, TP2/EP2,
планирование MoE, управление памятью, ядра) сохранена; llama.cpp/GGML и другие
движки не встраивались. MTP/EAGLE-3/speculative decoding на протяжении основной
работы выключены. Production-сервисы оставались остановленными.

## 1. Коммиты и синхронизация

- Стартовый коммит: `38515dc21bb8215df4eb430a13efb37960817ffd` (ветка
  `perf/nemochonk-phase`, чистый worktree; серверные исходники совпадали с
  локальными побайтно).
- Реализационный коммит: `2474965b` — `perf(nemochonk-tp): optimize Phase 9
  prefill indexer, GDP and transition` (движок, тесты, инструменты phase9,
  прогресс-документ).
- Документационный коммит: см. `git log -1` в конце работы (обновления
  PHASE9*.md, README, OPTIMIZATION_INVENTORY, KRATER_OPTIMIZATION_MATRIX,
  LONG_CONTEXT_CORRECTNESS, KRATER_COMPARISON, инструменты phase9).
  Итог: старт `38515dc2`, код `2474965b`, документация — следующий коммит
  в `fork/perf/nemochonk-phase`.
- Финальная сборка сервера: `/home/decode/AI/strata-rdna3/build-nemochonk-phase-compact/strata-nemochonk-pr`.
- Локальный репозиторий `D:\LLM\Strata\Strata-rdna3` и рабочее дерево сервера
  `src-nemochonk` синхронизированы; push в `fork/perf/nemochonk-phase`
  выполнен (см. финальную проверку).

## 2. Финальный бинарник и окружение

- SHA-256 финального бинарника:
  `aab05988a3d515044200864a8b581a916f81afa0513fdaefcc542f85fbd3d615`.
- Phase 8 reference: `results-opt/phase9/reference/ref-phase8-38515dc2`,
  SHA-256 `70103cc003efddd835f1fff74fa84273d7bf98bd4b9c16dedd38be7f62d8f99e`.
- Hardware: 2× RX 7900 XTX gfx1100 (96 CU, 24 GiB), Threadripper 3970X
  (AVX-512 отсутствует), 125 GiB RAM. Ubuntu, kernel 7.0.0-48-generic,
  ROCm/HIP 10.2 (clang/HIP 7.17.26434), gfx1100, Release `-O3 -DNDEBUG`.
- Диск сервера: 242 GiB свободно (46% занято) на старте; артефакты
  `results-opt/phase9/` на серверном build-каталоге. GGUF и системные
  настройки не изменялись.

## 3. Что реализовано

1. **IDX_TILE 32 → 384** (`GpuCtx::IDX_TILE`): один запуск indexer/top-k
   обрабатывает до 384 запросов, Top-K сетка 384 CTA заполняет 4 резидента на
   каждой из 96 CU (было 32 CTA на 96 CU). Scratch score-матрицы 48 MiB при
   ctx 32768; в decode фазе scratch сжимается по Tmax как раньше. Алиасинг
   GDP WY теперь предпочитает большой `d_moe_inter`, а не увеличенный
   индексный tile.
2. **Точный H4/KPG32 indexer** (`k_dsa_indexer_scores_vec_h4`): Q BF16
   загружается в shared один раз на CTA и конвертируется в FP32-регистры один
   раз, затем 32 ключа на 16-lane группу. Порядок dot/shfl-xor/ReLU/fmaf
   сохранён побитно. `STRATA_NC_IDX_REF=1` оставляет старый reference.
3. **GDP WY factor CTA 1024 потока** (`k_gdp_wy_factor<1024>`):
   latency-bound инверсия 96×96 в 41 KiB LDS получает 32 warps/CTA вместо 8;
   порядок арифметики не изменён (890-позиционная exact-проверка — 0
   отличий). Env fallback 512/256.
4. **Переиспользование stage-слотов при переходе prefill→decode**
   (`nc_engine_tp.inc`): проверенные эксперты из prefill ring сохраняются в
   своих физических слотах, остальные spill ID сортируются для непрерывных
   DMA-серий в VMM extension; H2D для кэш-хитов пропускается, карта слотов
   строится по физическому размещению. Resident-cold набор, 256 MiB запас,
   fallback mapped-host и reverse transition не изменены.
5. **Точный BF16 column-major W2 decode T=1**
   (`k_mxfp4_w2_col_exact_t1_bf16`, `STRATA_NC_W2_COL_EXACT=1`): без второй
   копии весов, без Q8-квантизации; побитно совпадает с row-major
   deterministic (768/768 outputs в `nc_w2_col_test`). Медленнее Q8 column
   (52.3 против 30.3 µs microbench) поэтому opt-in.
6. **Opt-in приближённые ускорители**: hi-only WMMA attention
   (`STRATA_NC_ATTN_HILO=0`, по умолчанию hi+lo) и FP16 tile128 expert W1
   (`STRATA_NC_PREFILL_KERNEL=fp16_tile128`, по умолчанию BF16). Они
   используются только в экспериментальной быстрой конфигурации F, не в
   точном default A/B и не в C с hi+lo.

## 4. Отклонённые эксперименты и причины

- **Adaptive-range hierarchical Top-K** (`STRATA_NC_TOPK_ADAPTIVE=1`):
  реализован (min/max, адаптивные гистограммы, warp-иерархическая выдача),
  точен на 13 CPU-reference кейсах, но медленнее legacy: 12K 125–126 против
  85–93 µs, 24K 159–161 против 108–113 µs, 32K 182 против 112 µs. Оставлен
  opt-in, default — legacy.
- **Q2 indexer (2 запроса на CTA)** (`STRATA_NC_IDX_Q2=1`): побитно точен,
  но давление регистров/occupancy дало 4707.6 против 4717.0 tok/s на том же
  бинарнике; default off.
- **GDP WY sequence JW=4** (`STRATA_NC_GDP_SEQ_JW=4`): bitwise тот же выход,
  4709.7 против 4717.0 tok/s (в пределах шума, чуть хуже); default JW=8.
- **W2 column split-K** (`STRATA_NC_W2_COL_SPLITS=2/4`): raw256 180.46/178.41
  против 180.95 tok/s split=1; дополнительный reduce перекрыл параллелизм;
  default split=1.
- **Dense Q4 dispatch для W2/gate 128×64**: суммарное время dense_q4 в
  профиле не изменилось (2005.5→2006.0 ms), откатан к Phase 8 таблице.
- **W2 prefill LDS/barrier redesign**: не реализован в этой сессии;
  профильная гипотеза (снижение 38.4 KiB LDS/двух барьеров) осталась в
  Phase 10 из-за ограничения времени; текущий `k_mxfp4_w2_wmma_col<8>`
  даёт 907 ms raw при chunk8192.

## 5. Phase 8 vs Phase 9 производительность

Phase 8 базовые A/B/C воспроизведены на замороженном бинарнике `70103c`
(3 чередующихся пары, chunk8192/spill46/stage16, strict Hamburg):
- A scalar row W2: медиана **4000.13 tok/s** (6.072 s), диапазон 3985.1–4001.4.
- B WMMA hi+lo row W2: медиана **4250.46 tok/s** (5.714 s), 4244.62–4255.65.
- C WMMA hi+lo column W2: медиана **4386.17 tok/s** (5.537 s), 4382.14–4387.21.
Все 9 прогонов strict `34236`, reasoning завершён.

Финальные A/B/C на бинарнике `aab05988`, 3 чередующиеся пары (chunk8192):
| Конфигурация | Prefill median tok/s | Range | Prefill s | Transition ms | Strict |
|---|---:|---|---:|---:|---:|
| A scalar row W2 | **4338.90** | 4337.34–4343.14 | 5.598 | 212.47 | 3/3 |
| B WMMA hi+lo row W2 | **4640.20** | 4635.69–4642.08 | 5.234 | 213.07 | 3/3 |
| C WMMA hi+lo col W2 | **4794.59** | 4791.75–4797.19 | 5.066 | 212.81 | 3/3 |

Все 9 запусков strict `34236`, reasoning завершён; output SHA-256 побайтно
совпадают с Phase8 A/B/C (`e4d94893…`, `dd0a9f8c…`, `a7aa15e4…`).
Прирост к Phase8: A +8.47%, B +9.17%, C +9.31% (5.537→5.066 s, −471 ms).

Финальная C vs экспериментальная F (3 пары, F = C + hi-only attention +
FP16 tile128 W1):
| Конфигурация | Prefill median tok/s | Range | Prefill s | Transition ms | Strict |
|---|---:|---|---:|---:|---:|
| C hi+lo, BF16 W1 | 4791.24 | 4791.17–4794.62 | 5.069 | 213.64 | 3/3 |
| **F hi-only, FP16 W1** | **4938.50** | 4936.90–4938.96 | **4.918** | 212.18 | 3/3 |

F преодолевает primary4610 и strong4800–5000 по внутреннему таймеру
(+4.9% к C), latency4.918 s (<5.0 strong, stretch<4.5 не достигнут).
Output F на Hamburg совпал с C (`a7aa15e4…`, strict `34236`), но путь
приближённый (top-1 99.4382%, mean KL0.003145), не exact default.

Ключевые промежуточные single-run доказательства (финальный бинарник):
- C с IDX128/factor1024/transition: 4705.9→4755.5 tok/s по мере роста IDX_TILE;
- C с hi-only attention и IDX384: 4800.9 tok/s (5.059 s);
- C с hi-only + FP16 W1: **4917.7 tok/s** (4.939 s) и повторно 4915.25/4921.34.
Переход 4610 tok/s уверенно пройден; 4800–5000 (strong target) достигнут с
экспериментальными opt-in опциями, 5500 stretch не достигнут.

## 6. Exact vs experimental конфигурации

- **A (exact default reference)**: scalar attention, row-major W2, BF16 W1,
  hi+lo не применяется; все изменения Phase 9 для этого пути
  арифметически-сохраняющие. Выход побайтно совпадает с Phase 8 A (hash
  `e4d94893…`), 890-позиционный numerical suite — 0 отличий.
- **B**: WMMA hi+lo attention, row-major W2; выход побайтно совпадает с
  Phase 8 B (SHA-256 `dd0a9f8c7318df05001d43087ddd839036faeaafa6bcf6406772821f1894d5b7`).
- **C**: WMMA hi+lo attention + lossless column W2 (иначе как Phase 8 C);
  prefill арифметика точная, T=1 decode использует приближённый Q8 column
  (как в Phase 8); финальный строгий Hamburg и прежние 890-позиционные
  W2COL данные сохранены.
- **F (fast experimental)**: C + hi-only attention + FP16 tile128 W1;
  приближённый, требует независимой численной валидации (см. §13).
  Рекомендация: production/exact — A или B; C — быстрый experimental;
  F — только если приемлемы задокументированные численные отличия.

## 7. Изолированные ядра

- Top-K microbench T=32 (`nc_topk_test`): legacy 12K 84.8–92.7 µs, 24K
  107.5–112.9 µs, 32K 111.4–111.8 µs; adaptive exact медленнее (125/160/182).
- Indexer microbench `nc_sparse_attention_test`: H4/Q2 bitwise 0 отличий,
  max ошибка vs FP64 1.069e-07.
- W2 T=1 microbench (W1+W2+reduce, K=1): row-major exact BF16 31.24 µs,
  column exact BF16 52.31 µs, column Q8 approximate 30.31 µs.
- `k_mxfp4_w2_wmma_col<8>`: VGPR224, LDS38400 B, 291 calls avg540–542 µs
  (chunk8192 profile); `<4>`: VGPR176, LDS29696 B, avg208–214 µs.
- `k_gdp_wy_factor<512>`: VGPR104, LDS41472 B, avg969 µs, 192 calls;
  переход на `<1024>` снизил raw GDP на ~44 ms (chunk8192).
- Fresh profile intermediate final: window 5578.1 ms vs6006.8 baseline
  (−428.7 ms, −7.1%); GPU union busy3907/3925 vs4293/4307 ms.
  Категории raw both: dense_q4 2006, expert_w1 997, gdp963, expert_w2 907,
  norm661, hipblas584, indexer583, attention559, routing294, topk159.
  Финальный профиль F (`phase9_final_fast_c8192`): окно **5341.8 ms** vs6006.8
  baseline (−665.0 ms, −11.1%), GPU union busy3686.1/3703.2 ms vs4293.3/4307.1;
  raw categories: dense_q4 2013.1, expert_w2 947.2, gdp945.9, expert_w1 705.3
  (FP16 tile128 293.9 ms/Agent1 VGPR176 LDS32768), norm660.9, hipblas587.5,
  indexer542.1, attention495.5 (hi-only VGPR248), topk **75.4 ms** (было498.1,
  −84.9%), routing294.6. `k_gdp_wy_factor<1024>` VGPR32 avg944.5 µs vs
  baseline1086 µs.

## 8. Сквозной prefill

Внутренний prefill Hamburg24,287 (unprofiled, финальный бинарник):
- C hi+lo W2col: **4794.59 tok/s / 5.066 s** median (primary ≤5.268 s и
  4610+ выполнены; strong <5.0 не выполнен для C — 5.066 s).
- F hi-only+FP16 W1: **4938.50 tok/s / 4.918 s** median (strong 4800–5000
  и <5.0 s выполнены; stretch5500/<4.5 s не выполнены).
- A exact4338.90 tok/s, B WMMA4640.20 tok/s; все strict34236, reasoning
  completed, truncation0, timeout0.
- Phase8 baseline C4386.17→4794.59 (+9.31%), latency5.537→5.066 s (−471 ms).

## 9. Raw и chat decode

Raw decode финального бинарника (resident chunk192, MTP off, greedy ids 1,21424):
| Конфигурация | raw64 tok/s | raw256 tok/s | raw1024 tok/s |
|---|---:|---:|---:|
| A scalar row W2 | не измерялся | 170.25 | 168.86 |
| B WMMA hi+lo row W2 | не измерялся | 170.14 | 168.71 |
| C WMMA + column W2 (Q8) | **180.23** (179.96–180.27) | **180.38** (180.34–180.85) | **179.31** (179.23–179.34) |
| Phase8 frozen C | — | 179.86 | 178.79 |

Прирост C на raw decode лишь +0.2–0.5 tok/s (в пределах дрейфа/шума);
цель 185+ не достигнута, strong190/stretch200 открыты. Exact BF16 column
W2 bitwise-точен, но медленнее (52.3 vs30.3 µs) и opt-in. Все decode-прогоны
rc=0, VRAM expert hits100%, текст связный; chat CLI 98–100 tok/s включает
transition ~212 ms, steady-state на24K оценён ~130–135 tok/s (цель160–175
не достигнута).

Chat decode из Hamburg CLI включает ~213 ms transition и первый токен:
`tg` ~95–100 tok/s в логах; raw steady-state экспериментального C — в таблице
выше. Цель 185+ tok/s raw не достигнута без дополнительного decode-ядра
(dominant category dense Q4 GEMV ~58.5% raw, norm/wide14%, expert12.6%);
phase-transition экономия подняла CLI chat метрику с95.2 до99.8 tok/s.

## 10. Long-context steady-state decode

Hamburg24,287 low reasoning gen96 на финальном F
(`results-opt/phase9/longctx_decode_final/single.json`): rc0, strict `34236`,
reasoning завершён, prefill4.917 s (4939.77 tok/s), transition212.945 ms,
CLI `tg` с переходом 42 токена за ~0.511 s (82.26 tok/s). Вычитание transition
даёт ~0.298 s на остаток генерации ≈**141 tok/s** steady-state (короткая
выборка42 токена, CLI-таймер и startup включены). Цель160–175 tok/s не
доказана; нужен отдельный per-step таймер p50/p95/p99 и >128 токенов — Phase10.
Baseline Phase8 longctx gen16: profiled prefill5.713 s, transition279 ms.

## 11. Client-observed TTFT

Не измерялся отдельным клиентским HTTPS/SSE harness в Phase 9; все
headline tok/s — внутренний `[nc] pp` таймер. Прокси TTFT ≈ load+prefill+phase
transition, но это не замена клиентского измерения. Временный изолированный
endpoint и Krater-совместимые настройки — Phase 10.

## 12. Phase transition

Phase 8: 259.9–260.9 ms; Phase 9: **212.3–213.4 ms** (−47 ms, −18%).
Reload bytes: 7,299,661,824 → 4,512,153,600 B (−38.2%); cold H2D 6.798 → 4.202
GiB. Цель <200 ms не достигнута (не хватает ~13 ms), stretch <150 ms нет.
Причины: ~160 ms обязательного H2D на ~28 GB/s PCIe/SDMA aggregate + 8 ms
shrink + VMM extend mapping. Подробно: PHASE_TRANSITION_PROFILE.md.
Strict Hamburg и 890-позиционный exact suite подтверждают отсутствие регрессий.

## 13. Численная валидация

- Exact default на финальном бинарнике vs frozen Phase 8 (`numerics_exact.json`,
  890 teacher-forced позиций, chunk4096/spill40/stage12): top-1/5/10 **100%**,
  mean/p95/p99/max KL **0.0**, max abs **0.0**, CE/perplexity delta **0.0**.
- Combined experimental F (`ATTN_WMMA=1 ATTN_HILO=0 W2_COL=1
  PREFILL_KERNEL=fp16_tile128`, те же 890 позиций):
  top-1 **99.4382%** (5 несовпадений), top-5 overlap 0.8854, top-10 0.8807,
  KL A→B mean0.003145 p95 0.01513 p99 0.06117 max0.40718,
  KL B→A mean0.003179 max0.39064, symmetric mean0.006324 max0.79782,
  mean abs0.2615 max9.993, CE delta+0.004241, perplexity1.42624→1.43231
  (+0.00606). First top-1 divergence: structured prompt pos349.
- W2 exact BF16 column bitwise identical; W2 column layout lossless.
- 8K/16K/24K/32K teacher-forced checkpoint sweep не выполнен полностью;
  имеющийся 890-позиционный suite и staged retrieval до24K — см. §14 и
  LONG_CONTEXT_CORRECTNESS.md.

## 14. Retrieval correctness

Финальная staged retrieval suite на экспериментальной F (12 кейсов, gen256,
chunk8192/spill46/stage16, high reasoning, greedy, fixed seeds:
`results-opt/phase9/retrieval_staged_fast/`): **12/12 strict final exact**,
completed_final=1.0, reasoning_completed=1.0, truncated=0, invalid=0,
empty=0, timeouts=0, prompt_echo 1/12 (russian; final всё равно точен).
Семейства: numeric_id (512/2048/4096), key_value, json, source_code, english,
russian, sensor, multi_fact, distractor, hamburg24K (4940.93 tok/s internal).
Phase8 baseline staged также12/12. Полная матрица 10 семейств × длины 512–32K
× позиции5–95% (сотни запусков) и длинные teacher-forced 8K/16K/24K/32K
checkpoints в этой сессии не прогонялись — отмечено как незавершённое,
не выдаётся за выполненное.

## 15. Память

- Загрузка финального chunk8192: GPU Rank0/Rank1 dense1.23 GiB,
  kv+scratch2.68 GiB (с IDX384), EP19.70 GiB, свободно ~0.37 GiB/GPU в
  prefill; decode shrink освобождает2.244 GiB, свободно2.344–2.357 GiB/GPU
  (256 MiB safety margin сохранён).
- Увеличение IDX_TILE до384 добавило +48 MiB score scratch относительно
  Phase8 (IDX32) в phase prefill режиме (48 vs4 MiB при Tmax8192; +32 MiB
  относительно промежуточного IDX128). Resident/raw decode Tmax192 использует
  min(192,384)*131072=24 MiB вместо4 MiB (+20 MiB/GPU); все raw decode
  прогоны прошли с 100% VRAM expert hits. Нет второй копии весов.
- Load ~33.8 s (Phase8 ~31–33 s), CPU repack W2 column ~+1.8 s сохранён.
- RSS/pinned host memory не переснят отдельным `/usr/bin/time -v` замером в
  этой сессии; host RAM125 GiB, доступно~117 GiB на старте, OOM/фолтов не
  было.

## 16. GPU температура и статус ошибок

Мониторинг во время raw-валидаций (раз в секунду, `hw_monitor.log`): GPU use
до99/98%, package power до246/261 W, VRAM allocated99%, edge max36/55°C,
junction max50/71°C, memory max54/70°C. Финальное idle-состояние
(`final_hardware_state.txt`, 01:50:36Z): GPU0 edge30/junction35/memory44°C,
GPU1 edge48/junction55/memory66°C; compute processes нет, production
сервисы не слушают порты. `journalctl -k` с начала Phase9 (00:15Z) **не
содержит** строк GPUVM/permission/ring timeout/device lost/AER; найденные
ранее записи Dec28 20:19 относятся к периоду до Phase8 завершения. Диск
242 GiB free; RAM 125GiB, available117GiB. PCIe/GPU fault инцидентов в
Phase9 не было.

## 17. Оставшиеся узкие места

На chunk8192 raw both GPUs: dense Q4 ~2006 ms (24%), expert W1 ~997,
GDP ~963(+hipblas584 WY), expert W2 col ~907, norm/wide ~661, indexer ~583,
attention ~559, routing294. Для 5500+ tok/s нужны: оптимизация EX2 W2 W1/
колоночного prefill, GDP WY GEMM/recurrence occupancy, снижение регистров
attention, дальнейшая оптимизация indexer (WMMA/FP16 с exact refinement)
и decoded Q4 GEMV/фьюжны. Phase target <200 ms transition требует overlap
VMM/DMA или больше кэш-хитов.

## 18. Обновлённый Krater optimization inventory

См. OPTIMIZATION_INVENTORY.md и KRATER_OPTIMIZATION_MATRIX.md (секция Phase 9).
Реализовано/валидировано: H4/KPG32 indexer, IDX_TILE384, GDP factor1024,
phase stage reuse, exact BF16 column W2. Отклонено/opt-in: adaptive top-k,
Q2 indexer, JW4 GDP, W2 split-K, Dense Q4 dispatch tweak. Opt-in приближения:
hi-only attention, FP16 tile128 W1. Осталось: W2 LDS/block-tile redesign,
WMMA indexer с exact refinement, GDP WY GEMM, attention register pressure,
decode fusion, phase overlap, полный Krater client benchmark.

## 19. Сравнение с опубликованным Krater

Опубликовано Krater: ~4610 prompt tok/s, ~5.3 s client TTFT, ~160 decode
tok/s, 1×7900XTX, CPU assistance, MTP/EAGLE-3 включён, другая упаковка/рантайм.
Наш финальный экспериментальный F на внутреннем prefill-таймере: ~4.94 s /
~4918 tok/s (single-run) — превышает 4610 по внутреннему счётчику на ~7%, но
это **не прямое превосходство**: 2 GPU vs1, MTP off, другая модель/упаковка,
внутренний prefill vs client TTFT. Честное сравнение: см. KRATER_COMPARISON.md.
Шесть оригинальных write/edit задач и client-side TTFT на финальном бинарнике
не перепройдены в этой сессии — Phase 10.

## 20. Рекомендуемые конфигурации

- **Production exact default**: config A (scalar attention, row-major W2),
  chunk8192/spill46/stage16; 890-позиционная численная проверка == Phase 8
  (0 отличий). Phase 9 ускоряет prefill без изменения arithmetic.
- **Production WMMA opt-in**: config B (WMMA hi+lo, row-major W2) — быстрее,
  остаётся opt-in из-за измеримых численных отличий WMMA attention.
- **Experimental fastest**: config C или F:
  `STRATA_NC_ATTN_WMMA=1 STRATA_NC_W2_COL=1`, для F дополнительно
  `STRATA_NC_ATTN_HILO=0 STRATA_NC_PREFILL_KERNEL=fp16_tile128`.
  F даёт 4800–5000+ tok/s (4918 single), но приближён; использовать только
  после оценки KL/retrieval (см. §13).
- Exact column W2 decode: `STRATA_NC_W2_COL=1 STRATA_NC_W2_COL_EXACT=1`
  (bitwise identical, медленнее).

## 21. Приоритеты Phase 10

1. Добить transition <200 ms: overlap VMM extend с DMA / выбор resident-cold
   набора с учётом всех stage-слотов; проверить отдельный multi-stream H2D
   microbench (не ломая 256 MiB safety).
2. Decode 185–200 tok/s: fused small projections/RMSNorm+prep, Q4 GEMV
   shape dispatch, LM-head, TP communication overlap; проверить exact BF16
   sparse column W2 gather (снизить 52→<30 µs) и статистику zero blocks по
   слоям/экспертам.
3. W2 column prefill redesign (LDS footprint/barriers/occupancy), W1 FP16
   independent validation and maybe default opt-in if numerically acceptable.
4. WMMA/FP16 indexer + exact boundary refinement, multi-query tiling.
5. Полный 8K/16K/24K/32K teacher-forced sweep, 10-family × lengths × placements
   retrieval matrix, повторные 5 загрузок/переходов, client-observed TTFT,
   Krater 6-task/user-facing comparison and final matrix chunk4096/8192/16384.
