# Phase 8 — Dense Q4, Column-Major W2, exact zero-column skipping

Реализационные коммиты ветки `perf/nemochonk-phase`:

- `d913176d` — строгая проверка завершённого финального ответа в benchmark/retrieval инструментах, фиксация Phase 7 reference, конфигурации сборки и железа.
- `ebb24234` — Dense Q4 v2 (256-потоковые прямоугольные тайлы с регистровым prefetch и офлайн shape dispatch), lossless Column-Major W2 layout, column-aware prefill WMMA, T=1 exact-zero-column-skip ядро, standalone Dense Q4 benchmark и W2 regression test, Phase 8 скрипты.
- Документационный коммит этой главы содержит отчёты `PHASE8.md`, `PHASE8_PROGRESS.md`, `DENSE_Q4_PROFILE.md`, `W2_LAYOUT_DESIGN.md` и обновлённые `KRATER_OPTIMIZATION_MATRIX.md` / `OPTIMIZATION_INVENTORY.md`.

Финальный бинарник сервера (Release, ROCm 10.2, HIP/clang 7.17.26434, gfx1100):
`strata-nemochonk-pr`, SHA-256 `70103cc003efddd835f1fff74fa84273d7bf98bd4b9c16dedd38be7f62d8f99e`.

Сервер: 2× RX 7900 XTX gfx1100 (по 24 GiB VRAM, 96 CU), Threadripper 3970X, 125 GiB RAM, Ubuntu 26.04.1, kernel 7.0.0-48-generic, amdgpu 7.2.3.31700000. Обе карты присутствовали через ROCm на всём протяжении работы; неисправимых PCIe/GPUVM/device-lost событий за Phase 8 не было. Корневой диск 99% занят (4.5 GiB свободно), поэтому все логи и артефакты лежат в `/tmp/phase8` и `build-nemochonk-phase-compact/results-opt/phase8/`. Production-сервисы оставались остановлены, GGUF не изменялись.

## 1. Скорректированная опорная база Phase 7

Заморожены два performance-reference на одном финальном бинарнике Phase 7
`results-opt/phase8/reference/ref-phase7-c259-8ea57eb9`
(SHA-256 `8ea57eb976407dda012ef2cc4f69c47d0f5a9e44012585f697bd5fc7f5da11aa`,
исходный коммит `c259ae43`, эквивалентные ядра финальной opt-in сборки):

- **Reference A** — default scalar attention, `STRATA_NC_ATTN_WMMA=0`.
- **Reference B** — оптимизированный WMMA attention, `STRATA_NC_ATTN_WMMA=1`.

Исторический corrected reference Phase 7 `ref-phase7-3ef7b6a5` (SHA-256
`f0d6610a8f44a455e43263dff699cce2c7b993eb2e62653cf32a58d000e78412`) сохранён в `results-opt/phase7/`.

Найден и исправлен дефект верификации `tools/phase7/bench_phase7.py`: старый
критерий `"34236" in stdout` принимал число внутри незакрытого `[THINK]` за
успех. Теперь отдельно записываются:

- `answer_present_anywhere`, `answer_present_in_reasoning`;
- `completed_final_answer`, `strict_final_exact_match`;
- `reasoning_completed`, `output_truncated_by_generation_limit`;
- `prompt_echo`, `invalid_output`, `timed_out`.

Strict-совпадение допускается только для завершённого финального ответа после
`[/THINK]` (или ответа без блока размышлений). Default `--gen` увеличен до 256.
Явно конфигурируются chunk, spill, stage, reasoning, WMMA attention, ref/cand env;
каждый прогон пишет `command.json` с эффективным окружением. 5 CPU unit-тестов
парсера проходят; аварийный случай `[THINK]...34236` без закрывающего тега
теперь отклоняется. Strict smoke (chunk8192/spill46/stage16, gen256):
Reference A 3736.25 tok/s, Reference B 3983.85 tok/s, оба strict `34236`,
reasoning завершён, truncation=0.

## 2. Dense Q4: профиль и реализация

Phase 7 профиль (`results-opt/phase7/profiles/phase7_combined`, chunk4096):
Dense Q4 WMMA — 2 497.3 ms суммарно по двум GPU (2 832 вызова, 23.2% суммы
ядер), 128 потоков, 152 VGPR, 128 SGPR, 12 800 B LDS, по одному буферу LDS,
два барьера на K128 и повторное чтение весов на каждый M-тайл 32 строки.
Наибольшая доля — GDP fused input N=9264/K=3072 (~1 272 ms), затем N=3072
проекции (~612 ms).

Реализовано ядро `k_q4_prefill_wmma_v2<OutT,N_TILE,M_WARPS,MTW,MINB>`:

- 256 потоков / 8 волн, прямоугольные тайлы 64x32, 64x64, 128x32, 128x64,
  128x128, 64x128;
- prefetch следующего K128 блока в регистры во время WMMA текущего блока;
- тот же XOR-8 swizzled LDS, та же SWAR распаковка signed INT4 nibble;
- сохранён точный порядок арифметики: `wmma_i32_16x16x16_iu8` на каждый
  K128 и один FP32 scale `fmaf` на элемент;
- оригинальное ядро Phase 7 сохранено как вариант 0 / `STRATA_NC_Q4_TILE=old`;
- статический офлайн shape dispatch по умолчанию: 64x128 для длинного M,
  64x64/64x32 для малых resident M; без startup бенчмарка.

Standalone `nc_dense_q4_bench` использует реальные per-rank размеры NemoChonk.
Все варианты 1..6 проверены bitwise на частичных и полных формах (CTest
`nc_dense_q4_test` PASS). M=4096, GPU0, микросекунды и полезные TFLOPS:

| Проекция | Phase 7 us | v2 best us | Speedup | Tile | TFLOPS |
|---|---:|---:|---:|---|---:|
| GDP fused N9264 K3072 | 3857.3 | 2639.0 | 1.462x | 64x128 | 88.3 |
| DSA fused N2692 K3072 | 1328.1 | 858.5 | 1.547x | 64x128 | 78.9 |
| Dense W1 N6144 K3072 | 2566.5 | 1766.6 | 1.453x | 64x128 | 87.5 |
| Dense W2 N3072 K6144 | 2797.4 | 1813.0 | 1.543x | 64x128 | 85.3 |
| Shared W1 N2048 K3072 | 1099.6 | 674.0 | 1.631x | 64x128 | 76.5 |
| Shared W2 N3072 K2048 | 997.2 | 644.6 | 1.547x | 64x128 | 80.0 |
| down_proj N768 K3072 | 601.9 | 277.7 | 2.167x | 64x128 | 69.6 |
| up_proj N3072 K768 | 311.0 | 258.4 | 1.203x | 64x128 | 74.8 |
| gate N512 K3072 | 474.6 | 205.5 | 2.309x | 128x128 | 62.7 |

M=8192: 1.26–2.54x; M=1024: 1.09–2.75x; M=256: 1.04–2.99x. На малых M
(256) «маленькие» формы down_proj/gate с 64x128 регрессировали на ~50 us,
поэтому auto dispatch оставляет там 64x32/64x64. Подробности — в
`DENSE_Q4_PROFILE.md`.

## 3. Внутренний layout весов

Добавлен явный `ExpertW2Layout { RowMajorOcp, ColumnCell128x32 }` в
`MoeLayerWeights`; Dense Q4 по умолчанию остаётся в существующем внутреннем
packed INT4 [N,K/2] + BF16 scale per128 K, а для W2 добавлен lossless
column-cell layout (подробно в `W2_LAYOUT_DESIGN.md`).

Column-cell: 6 полос по 128 строк × 128 блоков по 32 столбца = 768 ячеек по
2 176 байт (128 scale bytes + 32 столбца × 64 packed bytes, в байте j
low-nibble строка j, high-nibble строка j+64). Размер
`6*128*2176 = 1 671 168 B` точно равен `w2_packed + w2_scale` исходного
row-major OCP MXFP4. Это чистая перестановка тех же nibble и scale bytes,
без повторного квантования и без второй копии весов. `nc_w2_col_test`
проверил сохранность всех 3 145 728 nibble и 98 304 scale bytes, включая
крайние значения 0 и 255.

## 4. Column-Major W2: статус полной интеграции

Опциональный путь включается `STRATA_NC_W2_COL=1` (только для точной формы
768x4096; иначе loader безопасно оставляет row-major):

- перепаковка выполняется в ограниченном staging буфере при загрузке эксперта
  (`gguf_read_one_expert`), до копирования в GPU pool/host spill;
- resident pool, pinned host spill, stage slots, phase VMM extension/reload,
  expert replacement, unload/reload копируют целые expert slots, поэтому
  layout автоматически согласован по всем фазам;
- **T=1 decode**: `k_mxfp4_w2_accum_col_t1` — 1024 потока/CTA, 32 волны,
  одна 128-строчная полоса и один routed task на CTA; отдельное ядро
  квантует BF16 ReLU2 выход W1 в 36-байтные Q8 ячейки; каждая волна
  обрабатывает 4 из 128 32-столбцовых блоков, строит 128-битную карту
  ненулевых столбцов, пропускает полностью нулевые блоки, упаковывает
  активные столбцы по 8 и считает через `sudot4` + `ldexpf`; частичные суммы
  32 волн сворачиваются в фиксированном порядке, затем существующий
  детерминированный reduce по task order;
- **T=2..6**: `nc_mxfp4_experts_gpu_direct_small` при column layout вызывает тот
  же T=1 column path по каждому токену (atomic семантика как у старого
  small-batch пути);
- **prefill**: `k_mxfp4_w2_wmma_col<MT>` (256 потоков, 128 строк на CTA)
  векторно загружает две соседние 32-столбцовые ячейки в LDS, собирает
  nibble в тот же XOR-8 BF16 staging, что row-major warp-private, и выполняет
  идентичный K64/half порядок WMMA + scale FMA. Проверено bitwise равенство
  row-major и column-major на 28 416 выходах (T=37, MT=8); нулевой вход даёт
  точный ноль;
- W1 остаётся row-major, его opt-in FP16 tile128 селектор может работать
  одновременно с column W2 (отдельно проверено: выигрыша нет);
- явный флаг layout передаётся из `MoeLayerWeights` во все direct/grouped
  вызовы; неявное определение layout по указателю отсутствует;
- не-TP loader и slow deterministic-validation scalar путь не переведены на
  column layout; при `STRATA_NC_W2_COL=1` их следует избегать.

## 5. Exact zero-column skipping

Zero-skip реализован только для математически точных нулей: после clamped
ReLU2 значения равны нулю, карта `nonzero_bytes` строится по байтам Q8
активации, и пропускаются только целые 32-столбцовые блоки, где все 32 кода
нулевые. Никакого приблизительного pruning в default path нет. Column W2
layout включается отдельно и использует Q8 активацию в T=1 (это
приблизительная арифметика, поэтому весь путь opt-in).

Изолированный Phase 3 prototype измерял 91.333% точных нулей в T=1 routed W2
входе; Phase 8 сохранила диагностический `STRATA_NC_MOE_ZERO_STATS` и
добавила exact-zero regression в `nc_w2_col_test` (all-zero activation ->
все 28 416 выходов точно 0). Полный замер распределения нулей по слоям/
экспертам/промптам и full-model счётчик пропущенных байт остаётся отдельным
диагностическим долгом (kernel сам статистику пропусков не экспортирует).

## 6. Численная корректность и retrieval

- CTest: **11/11 pass** (`nc_tier_policy_test`, `nc_tp_phase_policy_test`,
  `nc_idx8_test`, `nc_sparse_attention_test`, `nc_tp_ar_stress`,
  `nc_w2_col_test`, `nc_w2_prefill_test`, `nc_fp16_prefill_test`,
  `nc_moe_plan_test`, `nc_adaptive_dispatch_test`, `nc_dense_q4_test`).
- 890-position teacher-forced suite (chunk4096/spill40/stage12, phase
  resident/policy/fast reload, GPU plan), reference frozen Phase 7 c259:
  - **Dense v2 default, row-major W2, scalar attention**: 100% top-1/5/10,
    все KL/abs/CE/perplexity ошибки равны **0.0** (битовая идентичность);
  - **W2 column opt-in**: top-1 99.8876%, top-5/10 overlap score
    0.9097/0.8992, mean KL 0.001928, p95 0.007763, p99 0.03041, max KL_AB
    0.1915, max symmetric KL 0.2954, mean abs 0.2278, max abs 8.652,
    CE 0.35504 -> 0.35699 (+0.00195), perplexity 1.42624 -> 1.42903
    (+0.00278). Единственное расхождение top-1: structured prompt,
    позиция 354, target token 1044 (ref_top1 2424, cand_top1 1044,
    symmetric KL 0.02113); worst symmetric KL — позиция 527 того же
    prompt (0.2954). Инструмент сравнивает финальные логиты и не
    локализует первый расходящийся слой; это остаётся отдельной задачей.
    Для сравнения Phase 7 WMMA hi+lo: top1 99.7753%, mean KL 0.00279,
    max sym KL 0.324. W2 column путь остаётся opt-in.
- Retrieval Hamburg 24 287 токенов (prompt SHA-256
  `a61a7c4239e4609abb9757cbc5d97e4d7b9889405a9389d33aa172bfcb5544a1`):
  все Phase 8 strict-прогоны вернули завершённый финальный `34236`;
  default Dense v2 выдаёт побайтно тот же ответ, что Reference B; W2 column
  даёт другой текст рассуждения/длину (76 против 86 токенов), но strict
  финальный ответ `34236`. Staged 12-case retrieval Phase 7 остаётся
  сохранённым (`results-opt/phase7/retrieval_staged_wmma`, 12/12 exact).
- Phase 6 phase-reentry regression на финальном бинарнике: **PASS** —
  2 перехода prefill->decode, 1 restore decode->prefill, 0 ошибок в stderr;
  890-position teacher-forced прогон с phase residency дал 100% top-1/5/10
  и нулевые KL/abs/CE/perplexity ошибки; journal GPUVM/fault check чист.
- Staged 12-case strict retrieval suite (gen256, WMMA+W2_COL, chunk4096,
  reasoning high, greedy) на финальном бинарнике: **12/12 strict final exact**
  (`exact_match_rate=1.0`, `completed_final_answer_rate=1.0`,
  `reasoning_completed_rate=1.0`, truncation=0, timeouts=0, invalid=0).
  Все финальные ответы совпали ожидаемым (включая Hamburg 24 287 -> `34236`,
  numeric_id L512/2048/4096 -> `34409`, key_value -> `83093`, json -> `85816`,
  source_code -> `29344`, english -> `48966`, russian -> `22766`,
  sensor -> `66028`, multi_fact -> `17592`, distractor -> `99891`).
  Метрика `prompt_echo` сработала в 1/12 (russian), ответ при этом strict
  корректен; эхо учитывается отдельно от correctness.

## 7. Полное сравнение производительности

Hamburg 24 287, chunk8192/spill46/stage16, phase-krater, GPU plan, fast
reload, MTP off, graphs off, BF16 KV, reasoning high, greedy, gen256.
Strict final `34236` во всех строках.

| Конфигурация | Prefill s | tok/s | Относительно B |
|---|---:|---:|---:|
| Reference A (scalar attention, frozen c259) | 6.365 | 3815.7 | -5.7% |
| Reference B (WMMA attention, frozen c259) | 6.003 | 4045.7 | 1.0x |
| Phase 8 Dense v2 + WMMA + Column-Major W2 | 5.547 | **4378.3** | **+8.2%** vs B, +14.7% vs A |

Строки — медианы финальной серии из 3 чередующихся пар A/B/C
(`results-opt/phase8/bench_final_3pairs/results.json`): все 9 прогонов
завершили reasoning, strict exact `34236`, 0 truncation/timeout. Отдельный
single-run Dense v2 only: 4185.0 tok/s / 5.803 s против B 3980.0; отдельный
single-run W2 column + Dense v2: 4387.7 tok/s / 5.535 s; W2 column + FP16
tile128 W1 — 5.554 s / 4372.8 tok/s (без выигрыша); W2 column
chunk16384/spill72/stage16 — 5.682 s / 4274.7 tok/s (хуже); Phase 7 baseline
chunk4096 corrected 3470.6 -> optimized Phase 7 3827.2 tok/s. Относительно
Phase 7 optimized chunk8192 B финальный прирост +8.2%.

Raw decode resident chunk192/spill0, 100% VRAM hits:

| Config | raw256 tok/s | raw1024 tok/s |
|---|---:|---:|
| Reference A (scalar) | 169.86 | 168.52 |
| Reference B (WMMA) | 169.77 | 168.11 |
| Phase 8 row-major Dense v2 | 169.66 | 168.89 |
| Phase 8 + Column-Major W2 | **179.86** | **178.79** |
| Delta vs row-major candidate | +6.0% | +5.9% |

Декодирование ускоряется на ~6%, но цель 185–200 tok/s не достигнута.
Standalone память: read-only microbenchmark 901.9 GB/s; T=1 Q4 GEMV
достигает 739.2 GB/s (82% пика) на GDP fused N9264 и только 63.7–177.9 GB/s
на малых N/K формах — они ограничены launch/row overhead, не DRAM.

Профиль Phase 8 (`results-opt/phase8/profiles/phase8_dense_w2col`, chunk4096,
spill40/stage12) подтверждает механизм: окно профайлера 7078.8 -> 6364.7 ms
(-10.1%), GPU union busy 5078.6/4947.4 -> 4484.5/4450.8 ms. Raw суммы по
двум GPU:

| Категория | Phase 7 ms | Phase 8 ms | Delta |
|---|---:|---:|---:|
| Dense Q4 WMMA | 2497.3 | 1995.7 | -20.1% |
| Expert W2 WMMA | 1675.9 | 1241.5 | -25.9% |
| GDP | 1116.4 | 1043.3 | -6.5% |
| Expert W1 WMMA | 988.6 | 1003.0 | +1.5% |
| Sparse indexer scoring | 979.1 | 967.1 | -1.2% |
| Norm/wide | 656.8 | 656.8 | 0% |
| Dense BF16 hipBLAS | 705.7 | 632.3 | -10.4% |
| WMMA attention | 528.8 | 524.1 | -0.9% |
| Radix top-k | 492.5 | 485.2 | -1.5% |
| Routing plan | 580.8 | 347.5 | -40.2% |

Dense Q4 v2: 256 потоков, 144 VGPR, 25 600 B LDS (64x128). W2 col MT8:
256 потоков, 224 VGPR, 38 400 B LDS; MT4 — 176 VGPR, 29 696 B LDS.

## 8. VRAM и host memory

- Dense Q4 v2: +0 байт постоянной VRAM; веса остаются в прежнем Q4 формате.
- Column-Major W2: **+0 байт VRAM** и **+0 байт host spill** — тот же
  `eb_total` и тот же VMM mapping.
- Временная host память при загрузке: один bounded buffer 1 671 168 B на
  каждый из 32 loader-потоков (~51 MiB пиково), освобождается до аллокации
  resident pool. Measured load: 33.26 s vs 31.44 s (+1.8 s, +5.8%) в strict
  паре; отдельный прогон 35.26 s (шум/CPU repack). Phase transition ~261 ms
  (без регрессии). Peak VRAM по логам прежний (~22.3 GiB на GPU, 100% EP
  с квотами), model unload/reload не меняет формат.
- Default Phase 7 path без `STRATA_NC_W2_COL` грузится как раньше; все
  исходные GGUF файлы неизменны.

## 9. Сравнение с Krater

Опубликованный Krater результат: 4610 prompt tok/s, ~5.3 s client TTFT,
~25K токенов, одна RX 7900 XTX + CPU assistance. Наш лучший строгий
Hamburg 24 287: **4378.3 tok/s / 5.547 s internal prefill** медиана
(2× RX 7900 XTX, TP2/EP2), что на **5.0%** ниже 4610 по throughput (internal
prefill 5.547 s против ~5.3 s client TTFT — разные точки измерения). Phase 7
было 4048.3; Phase 8 дал +8.2% к нему. Цель 4610 не достигнута; разрыв
сокращён с ~13.9% до 5.0%. Krater decode ~160 tok/s включает MTP/EAGLE-3;
наш base decode 179.86 tok/s (MTP off) без ускорения спекулятивного
декодирования.

## 10. Отклонённые эксперименты и технические объяснения

- `minBlocksPerMultiprocessor=2` варианты Dense Q4 (7/8/9): bitwise верны,
  но на больших формах хуже minBlocks=1 (GDP 2849 vs 2728 us, dense W1
  slight win, остальные хуже): компилятор снижает VGPR до ~128 с ростом
  давления/спиллов, выигрыш occupancy не компенсирует. В production dispatch
  не включены; доступны только как benchmark-варианты.
- 64x128 на M=256 для down_proj/gate: регрессия ~50 us против Phase 7 из-за
  padding/низкой заполненности; отвергнут статическим офлайн shape dispatch.
- FP16 tile128 W1 вместе с column W2: 4372.8 vs 4387.7 tok/s, без выигрыша;
  остаётся opt-in экспериментальным путём, не рекомендуется для best config.
- chunk16384/spill72/stage16: 4274.7 tok/s хуже chunk8192.
- Ранее отклонённые sliced Q4 WMMA decode, NW4/NW8, простой prefetch и
  необоснованные launch bounds не повторялись; причиной малых N/K decode
  является overhead, подтверждено bandwidth microbench.

## 11. Оставшиеся возможности

- Hierarchical/register merge top-k (485 ms raw) и WMMA BF16 indexer
  (967 ms raw) — главные оставшиеся крупные категории; реализации Phase 8
  не завершены, оставлены Phase 9.
- W2 column decode использует Q8 активацию (approximate); точный BF16/Q8.1
  путь или fused W1->ReLU2->zero-map без потери точности позволит включить
  layout по умолчанию.
- W2 column prefill kernel можно ускорить транзисторным unpack/двойной
  буферизацией LDS (сейчас 38.4 KB LDS, два __syncthreads на K64);
  текущий результат уже на 25.8% быстрее row-major raw.
- 4610 tok/s требует ещё ~279 ms на chunk8192 (5.547 s -> <=5.268 s);
  профиль указывает на top-k/indexer/GDP как следующие цели.
- Полные teacher-forced checkpoints на 8k/16k/24k/32k и zero-statistics по
  слоям/экспертам/промптам остаются незавершённой валидацией.

## 12. Рекомендуемые runtime-конфигурации

Точный production-reference (bitwise к Phase 7, кроме ускорения Dense v2):
```
STRATA_NC_ATTN_WMMA=1 (или 0 для Reference A)
STRATA_NC_DENSE_Q8=1 STRATA_NC_DENSE_Q4=1
STRATA_NC_GPU_PLAN=1
STRATA_NC_TP_SPILL=46 STRATA_NC_TP_SPILL_STAGE=16
STRATA_NC_SPILL_DECODE_RING=1 STRATA_NC_TP_PHASE_RESIDENT=1
STRATA_NC_TP_PHASE_POLICY=krater STRATA_NC_TP_FAST_RELOAD=1
--chunk 8192 --ctx 32768 --kv bf16 --mtp 0 --cuda-graph 0 --reasoning high --temp 0
```
Dense Q4 auto dispatch включён по умолчанию; `STRATA_NC_Q4_TILE=old` откатывает
Dense к Phase 7, `64x128`/`64x64`/`64x32`/`128x64`/`128x128`/`128x32` — ручной
выбор. Для максимального experimental decode/prefill добавьте
`STRATA_NC_W2_COL=1` (медиана 4378.3 tok/s prefill, 179.9 tok/s raw256), понимая
приблизительность Q8 активации в decode. НЕ включайте `STRATA_NC_W2_COL=1`
одновременно с `STRATA_NC_DETERMINISTIC_VALIDATE=1` или не-TP загрузчиком.
Референсные скрипты: `tools/phase8/run_dense_q4_bench.sh`,
`run_phase8_strict_bench.sh`, `run_decode_bench.sh`, `run_phase8_validation.sh`.

## 13. Рекомендации Phase 9

1. Завершить hierarchical top-k / WMMA indexer и снизить VGPR attention
   (256 -> меньше) с сохранением hi+lo точности; это путь к 4610+.
2. Сделать column W2 decode точным (BF16 или Q8.1 с проверенной семантикой),
   затем включить column layout по умолчанию и измерить zero-skip статистику
   по слоям/экспертам/промптам.
3. Оптимизировать unpack column W2 prefill (двойной буфер LDS / warp-level
   transform) и CPU repack latency; проверить chunk4096/8192/16384 матрицу.
4. Дозапустить длинные teacher-forced checkpoints 8k/16k/24k/32k и полный
   10-family retrieval suite на финальном бинарнике, закрепить в CTest/CI.
