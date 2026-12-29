# Phase 10 — финальная оптимизация нативной базы, памяти и long-context KV

Итоговый отчёт Phase 10. Все изменения сделаны в нативном C++/HIP движке
`rdna3/nemochonk-tp`: HIP-ядра, Strata scheduling, GGUF loader, TP2/EP2,
управление памятью и экспертной резидентностью сохранены; llama.cpp/GGML не
встраивались. MTP/EAGLE-3 и speculative decoding во всех бенчмарках Phase 10
выключены (`--mtp 0`). Production-сервисы оставались остановленными, GGUF и
системная конфигурация не изменялись. Phase 11 (MTP/EAGLE-3) — следующая фаза.

## 1. Коммиты, бинарники и синхронизация

- Ветка `perf/nemochonk-phase`, старт `65048b239a8ef606510db499c2b978d504a8bfcd`
  (worktree чистый, серверные файлы совпадали).
- Замороженный Phase 9 reference:
  `results-opt/phase10/reference/ref-phase9-aab05988`, SHA-256
  `aab05988a3d515044200864a8b581a916f81afa0513fdaefcc542f85fbd3d615`.
- Замороженный Phase 8 reference:
  `results-opt/phase9/reference/ref-phase8-38515dc2`, SHA-256
  `70103cc003efddd835f1fff74fa84273d7bf98bd4b9c16dedd38be7f62d8f99e`.
- Финальный бинарник Phase 10: `build-nemochonk-phase-compact/strata-nemochonk-pr`,
  SHA-256 `456c935ccdfbd662b5868f03a132ba711504e4ff4ddf9d50c0bb93a8e015f0cc`.
  Коммиты: `0509346a` (`perf(nemochonk-tp): cut phase transition and
  instrument decode`) и `ce5d8c5b` (`docs(nemochonk-tp): record Phase 10
  benchmarks and Phase 11 readiness`) поверх `65048b23`.
- Сервер: 2x RX 7900 XTX, Threadripper 3970X, 125 GiB RAM, Ubuntu kernel
  7.0.0-48-generic, ROCm/HIP 10.2/7.17, gfx1100, TP2/EP2, Release.
- Исходники и инструменты Phase10 синхронизированы между локальным
  репозиторием и `Z:\AI\strata-rdna3\src-nemochonk`; push в
  `fork/perf/nemochonk-phase`.

## 2. Что реализовано и проверено

1. **Профили A/C** (`--profile A|C`, `RUNTIME_PROFILES.md`). A — exact:
   scalar BF16 attention, row-major W2, BF16 W1/intermediate, Dense Q4 WMMA v2,
   BF16 KV, детерминированная арифметика. C — performance: WMMA BF16 attention
   hi+lo, column-major W2, Q8 decode column W2, BF16 W1 prefill, Dense Q4
   WMMA v2, BF16 KV. B/F больше не рекомендуемые отдельные конфигурации;
   их ядра/экспериментальные переключатели `STRATA_NC_*` сохранены.
2. **Независимое инструментирование** (`nc_main.cpp`, `nc_engine.hpp`):
   всегда включённая строка `[nc][timing]` с internal prefill, first-token
   ready/delivery, phase transition внутри decode, первый decode step,
   steady steps/seconds/tok/s, ITL p50/p95/p99/min/max, request/process wall,
   load/tokenizer/tokenization ms; `STRATA_NC_TIMING_STEPS=1` — per-step строки.
   Фаза перехода исключена из steady ITL; первый токен prefill не считается
   decode-шагом. GPU-синхронизации в таймер не добавлено. HTTP/SSE
   client-observed TTFT измеряется `tools/phase10/bench_client_ttft.py`.
3. **Phase transition** (`nc_engine.cu`, `nc_engine_tp.inc`): учёт байтов
   alloc/free и опрос обоих ранков до фактического освобождения scratch
   (1 ms шаг, потолок 100 ms, допуск 16 MiB) вместо фиксированной паузы 100 ms.
   Итог: переход **110–114 ms** (медиана 110.2–114.1 ms по финальной матрице),
   было 212–213 ms. Resident cold 38/46, cold_H2D 4.202 GiB, reload
   4,512,153,600 B, VMM extend 4,492,099,584 B, safety 256 MiB — без
   ухудшения. Первая попытка (+4 MiB poll) отклонена: rank1 видел только
   0.664 GiB, resident cold падал до19/46, steady decode ~134 tok/s.
4. **Независимый indexer dispatch T=1** (`nc_kernels.cu`): шаблон точного
   H4/KPG scorer на 32/64/128/256/512 ключей/CTA; per-key порядок вычислений
   сохранён (0 битовых отличий на всех формах). Изолированно N=9001 T=1:
   26.10 µs (512 ключей) → **9.68 µs** (64 ключа), 2.69x. В полной модели на
   24K steady: 142.26→143.04 tok/s (+0.55%), p50 ITL 6.967→6.938 ms.
   T=1 sparse decode по умолчанию 64 ключа/CTA; prefill 512; verify 128.
   Исправлен env-тумблер Q2 (был `static`, тест Q2 теперь реально его
   исполняет, 0 несовпадений).
5. **Память** (`nc_engine_tp.inc`, `MEMORY_ALLOCATION_AUDIT.md`):
   `d_attn_split_o/ml` сжимаются до 256 split-слотов для production-геометрии
   (T<=8:32 splits, T<=16:4, T>16 direct без partials); host-backed paged KV
   сохраняет старый размер. Освобождено **62.48 MiB/GPU** в prefill:
   `kv+scratch` 2.68→**2.62 GiB** BF16 chunk8192. Decode scratch не увеличен,
   256 MiB headroom сохранён.
6. **Q8_0 KV** (`KV_CACHE_COMPARISON.md`): проверена формула аллокаций
   (256/512/1024 MiB BF16 vs136/272/544 MiB Q8_0 на GPU для32K/64K/128K).
   Реализован opt-in Q8_0 WMMA (`STRATA_NC_ATTN_WMMA_Q8=1`) с локальной
   деквантизацией Q8→BF16 без второй BF16 KV; численно близок scalar Q8
   (maxabs4.88e-4, nondet0), но медленнее (T64/topk2048: scalar Q8 1.101 ms
   vs WMMA Q8 1.507 ms), поэтому default Q8 остаётся на scalar-пути.
7. **Документация/инструменты**: `PHASE10_PROGRESS.md`,
   `PHASE10_BENCHMARKS.md`, `RUNTIME_PROFILES.md`, `KV_CACHE_COMPARISON.md`,
   `MEMORY_ALLOCATION_AUDIT.md`, `LONG_CONTEXT_DECODE.md`,
   `LONG_CONTEXT_CORRECTNESS.md`, `TP2_COMMUNICATION_PROFILE.md`,
   `PHASE_TRANSITION_PROFILE.md`, `KRATER_COMPARISON.md`,
   `KRATER_OPTIMIZATION_MATRIX.md`, `OPTIMIZATION_INVENTORY.md`,
   `PHASE11_MTP_EAGLE3_READINESS.md`, `README.md`; инструменты в
   `tools/phase10/`.

## 3. Phase 9 vs Phase 10: результаты

Финальная матрица Hamburg 24,287, high reasoning, gen256, chunk8192/spill46/
stage16, 3 чередующиеся пары на конфигурацию, unprofiled, все 12 запусков
strict final `34236`, reasoning completed, truncation0:

| Конфигурация | Prefill tok/s median | Prefill s | Transition ms | Steady decode tok/s median | ITL p50/p95/p99 ms |
|---|---:|---:|---:|---:|---|
| Phase 9 A BF16 (frozen) | 4338.90 | 5.598 | 212.47 | не измерялось per-step | CLI est. |
| **Phase10 A BF16** | **4336.90** | 5.600 | **110.20** | 132.89 | 7.278/7.762/10.961 |
| **Phase10 A Q8_0** | 3670.71 | 6.616 | 114.13 | 132.98 | 7.272/7.666/11.958 |
| Phase 9 C BF16 (frozen) | 4794.59 | 5.066 | 212.81 | не измерялось per-step | CLI est. |
| **Phase10 C BF16** | **4793.13** | 5.067 | **111.12** | 136.24 | 6.915/7.362/14.759 |
| **Phase10 C Q8_0** | 3759.81 | 6.460 | 113.29 | 138.77 | 6.988/7.263/11.636 |

A BF16 output SHA-256 `e4d94893…` и C BF16 `a7aa15e4…` совпадают с frozen
Phase9. Prefill A/C остался в пределах шума (±2 tok/s), transition улучшен
примерно на 101–102 ms. *Старые CLI-оценки steady некорректно смешивали
transition/токены; сопоставимое per-step измерение см. §4.

## 4. Long-context decode и проверка гипотезы регрессии

Сопоставимый Hamburg low-reasoning gen96, C, chunk8192/spill46/stage16:
frozen Phase8 prefill5.548 s, transition259.474 ms, decode span без перехода
~396.5 ms (57 шагов) ≈143.8 tok/s; frozen Phase9 prefill5.063 s,
transition213.242 ms, span~397.8 ms ≈143.3 tok/s; Phase10 prefill5.078 s,
transition **111.647 ms**, span398.6 ms, steady **143.04 tok/s** (p50 ITL
6.938 ms, p95 7.384, p99 7.496). Разница Phase8→9 ~0.3%, а не 4.5%;
прежняя оценка была артефактом агрегатных CLI-таймеров. Гипотеза
недоиспользования GPU в H4 подтверждена изолированно (48 CTA vs 96 CU,
score 2.69x быстрее на64 ключах/CTA), но в полной модели даёт лишь +0.55%
поворота, т.к. остальные decode-ядра скрывают выигрыш. Остаточный разрыв
24K steady ~143 против raw ~180 tok/s сохраняется (цель160–175 не достигнута),
как и raw-цели190/200.

## 5. Нативный raw decode

Resident chunk192, ctx8192, spill0/stage20, raw ids `1,21424`, greedy, MTP off.
C BF16 — 3 чередующиеся пары; A/Q8 — по одному прогону (raw256/1024):

| Config | raw64 tok/s | raw256 tok/s | raw1024 tok/s | ITL p50 raw256 ms |
|---|---:|---:|---:|---:|
| A BF16 | не измерялся | 169.87 | 168.55 | 5.886 |
| A Q8_0 | не измерялся | 169.30 | не измерялся | 5.901 |
| **C BF16** | **179.19** (179.10–179.81) | **180.07** (179.77–180.44) | **178.93** (178.91–178.96) | 5.547 |
| C Q8_0 | 179.00 | 179.56 | 178.70 | 5.565 |

Phase9 C ранее: 180.23/180.38/179.31; разница ≤0.6% (в пределах дрейфа,
никакого ускорения decode Phase10 не заявляется). Цели raw190/200 не
достигнуты; потолок определяется dense Q4 GEMV/norm/expert/TP bottleneck.
raw p95/p99 C BF16 256: 5.589/5.615 ms; 100% expert VRAM hits, rc0.

## 6. Client-observed TTFT

Изолированный HTTP/SSE native сервер на 127.0.0.1 (временный, остановлен
после теста), Hamburg 24,287, chunk8192/spill46/stage16, измерения с клиента
от отправки POST (`results-opt/phase10/client_ttft/`):

| Config / request | HTTP headers ms | TTFT первого token ms | Total ms | ITL p50/p95/p99 ms |
|---|---:|---:|---:|---|
| A BF16 reasoning none, cold | 5678.0 | **5678.1** | 5850.7 | 2 токена `34236` |
| C BF16 none, cold | 5145.6 | **5145.7** | 5464.8 | 6.997/7.233/100.43* |
| C BF16 none, повтор того же prompt (prefix cache) | 119.8 | 119.8 | 496.1 | 7.022/7.197/153.08* |
| C BF16 low, cold (user-facing) | 5130.2 | **5290.4** | 5604.4 | 6.998/7.313/11.636 |
| C Q8_0 none, cold | 6535.4 | **6535.4** | 6885.5 | 7.004/7.227/124.00* |

*первый интервал включает первый фактический decode шаг/phase transition
(~111–160 ms); далее steady p50 ~7 ms. Low reasoning завершил ответ `34236`
(40 token events), но первый контент задержан скрытыми `[THINK]` токенами и
переходом. Холодный TTFT следует prefill (C быстрее A на ~532 ms; Q8 медленнее
C BF16 на ~1.39 s). Повторный идентичный prompt показывает prefix-cache, это
не cold TTFT. HTTP/client overhead сверх internal prefill ~70–100 ms.

## 7. BF16 vs Q8_0 KV, качество и память

- Формат/аллокация подтверждены: 32K BF16 256 MiB vs Q8_0 136 MiB на GPU;
  64K 512/272 MiB; 128K 1024/544 MiB. Фактический load `kv+scratch`:
  2.62 GiB BF16 vs2.52 GiB Q8_0 (32K chunk8192) — экономия120 MiB KV
  (0.10 GiB округлённо); indexer BF16 key cache64 MiB отдельный.
- Prefill Q8 медленнее: A 4336.90→3670.71 tok/s (−15.4%), C
  4793.13→3759.81 (−21.6%) из-за scalar Q8 attention вместо BF16 WMMA.
- Decode Q8 примерно равен: raw256 C 179.56 vs180.07; Hamburg steady median
  138.77 vs136.24 (mean), ITL p50 6.988 vs6.915 ms (~1% медленнее), p99
  лучше из-за отсутствия выброса. Q8 — memory option, не headline perf default.
- Q8 WMMA прототип (opt-in) численно близок scalar Q8 (maxabs4.88e-4,
  mean1.86e-5, nondet0), но медленнее (T64 topk2048 1.507 vs1.101 ms); не
  включён по умолчанию, сохранён для будущей оптимизации конверсии.
- Качество Q8 vs BF16 C на 89 long-context positions (8K–32K): top-1 100%,
  KL BF16→Q8 mean0.002842/p95 0.005910/p99 0.072455/max0.130713; Q8→BF16
  mean0.002548/max0.089550; sym mean0.005390/max0.220264; abs mean0.3047/
  max7.745; CE +0.001604; ppl 2.21684→2.22039 (+0.00356). A/C KL приведён
  в §9. Рекомендация: BF16 для 32K и меньше при достаточной VRAM; Q8_0 для
  дефицита памяти/64K+ с принятием небольшого качества и prefill penalty.

## 8. Контекст, ёмкость и рекомендуемая конфигурация

Проверено реальными retrieval-запросами через постоянный HTTP сервер (не
только загрузкой), profile C, phase-resident, chunk4096/spill40/stage12:

| Конфигурация | KV | Фактический prompt tokens | Ответ | Client TTFT ms | Prefill s/tok/s | kv+scratch GiB/GPU | EP GiB/GPU |
|---|---:|---:|---|---:|---|---:|---:|
| 64K BF16 | bf16 | 51,910 | strict `83093` | 12,206.8 | 12.07 / 4300.9 | 1.85 | 19.87 |
| 64K BF16 near-limit | bf16 | **64,886** | strict `83093` | 15,717.6 | 15.57 / 4168.4 | 1.85 | 19.87 |
| 64K Q8_0 | q8_0 | 51,910 | strict `83093` | 15,238.2 | 15.10 / 3437.3 | 1.63 | 19.87 |
| 128K Q8_0 | q8_0 | 97,329 | strict `83093` | 31,325.6 | 31.17 / 3122.7 | 2.10 | 19.87 |
| 128K Q8_0 near-limit | q8_0 | **125,667** | strict `83093` | 42,739.8 | 42.57 / 2951.8 | 2.10 | 19.87 |

**64K BF16 практически подтверждён** (prompt64,886 токенов, сгенерировано55,
итого65k < ctx65536). **128K Q8_0** поддерживается: реальный prompt125,667
токенов, сгенерировано70, точный финальный ответ `83093`, prefill42.57s
(2951.8 tok/s), TTFT42.74s; загрузка/phase работают. Максимальная практически
проверенная длина по итогам Phase10 — **125,667 токенов (Q8_0, ctx131072)** и
**64,886 токенов (BF16, ctx65536)**, то есть близко к настроенным лимитам с
остатком под генерацию (~5.4k и ~650 токенов).
Рекомендация everyday: **64K BF16, chunk4096/spill40/stage12** — точный
BF16 KV, приемлемая скорость (~4.1–4.3k tok/s на long prompt), помещается в
24GiB; для 128K или большего запаса VRAM — **Q8_0 KV, ctx131072, chunk4096,
spill40/stage12** с документированным качеством/prefill penalty. 32K и меньше:
chunk8192/spill46/stage16, BF16 по умолчанию, Q8_0 при дефиците памяти.

## 9. Numerical validation и retrieval

**Numerical:** CTest12/12; long-context teacher-forced 8K/16K/24K/32K
(89 позиций): Phase10 A == frozen Phase9 A битв точности (top1/5/10 100%, KL/
abs/CE/perplexity delta0.0); Phase10 C == frozen Phase9 C также0.0; A vsC
KL sym mean0.004998/p99 0.123705/max0.177884, abs mean0.2817/max9.221,
CE -0.008594, ppl2.235968→2.216835; Q8 vs BF16 C: top1 100%, KL sym mean
0.005390/max0.220264, плюс к ppl +0.00356. W2 exact column bitwise; indexer
все формы0 bit; Q2 после исправления теста0 bit. Дополнительно H=89
long-context checkpoints покрывают границы8K/16K/24K/32K и phase entry;
существующий 890-позиционный suite перепройден на финальном бинарнике против
frozen Phase9: **A: 890/890, top1/5/10 100%, KL/abs/CE/perplexity delta 0.0**
и **C: 890/890, top1/5/10 100%, delta 0.0** (`numerics_A.json`,
`numerics_C.json`, chunk4096, phase-resident spill40/stage12).
64K/128K real retrieval Q8 и BF16 также strict exact (`83093`).
Пофайловая локализация первого слоя для малых KL отличий C/Q8 не
реализована; top-1 расхождений на89 позициях нет.

**Retrieval:** постоянный native HTTP сервер, profile C BF16, high reasoning,
gen256, greedy, fixed seeds/families; 109 запросов (10 семейств × длины
512/1024/2048/4096/8192/16384/24000/32000 с циклическими placements5–95,
плюс все5 placements на4096). **106/106 валидных HTTP200 strict completed-
final exact** (invalid0, empty0, prompt_echo0, truncated0, reasoning присутствует
во всех); финальный ответ принимался только в completed final content, не в
reasoning. 3 запроса HTTP400 `Prompt exceeds configured max_ctx` из-за
приблизительной character-budget генерации (sensor L24000 P95,
source_code L32000 P75, sensor L32000 P25) — не ошибки модели, но не
засчитаны как пройденные. Hamburg24287 P50 strict`34236`. Все1–5 placements
и все10 семейств охвачены; семейства numeric_id,key_value,json,english,
russian,multi_fact,distractor по12 кейсов exact, sensor10/10, source_code
11/11, hamburg1/1. Client TTFT/median по длинам в `PHASE10_BENCHMARKS.md`.
64K/128K real retrieval — §8 (Q8 и BF16 strict exact).

## 10. TP2 коммуникации, phase transition и GPU stability

**TP2 профиль** (`TP2_COMMUNICATION_PROFILE.md`, raw decode rocprofv3):
rank0 union busy795.044ms (75.95%), rank1 650.085ms (62.11%) на окне
1046.748ms; idle251.704 vs396.663ms. Критическая асимметрия — producer-fused
`k_q4_gemv_256_prep<32,bf16,true>`: rank0 281.3ms (5080 calls avg55.37us) vs
rank1 76.95ms (avg15.15us), ~204ms разницы за счёт epilogue ожидания/обмена;
отдельный allreduce kernel всего3.812ms. Fused protocol сохраняет
`__threadfence`, atomic completion, system-scope fence/flag wait watchdog.
Готового безопасного ускорения в Phase10 не продвинуто; нужен отдельный
diagnostic build для точного разделения wait/work. CTest stress AR проходит.
**Phase transition** улучшен до ~110–114ms (§3), 256MiB margin сохранён,
cold_H2D4.202GiB/38 resident experts сохранены. Повторные load/phase и
long-context real prompts (64K/128K) прошли без OOM/fault.

**Memory/GPU stability:** финальный снимок `final_hardware_state.txt`:
диск241GiB свободно, RAM125GiB total/117GiB available/8.1GiB used; обе
RX7900XTX видны; idle температуры GPU0 31/37/47°C, GPU1 47/55/68°C (edge/
junction/memory), power16/36W, use0%; production/listening сервисов нет;
journal с02:09Z без amdgpu fault/reset/GPUVM/ring timeout/device lost/AER;
GPU инцидентов не было. Resident Krater probe: max RSS **6.045 GiB**,
VRAM peak **23.957 GiB**. Phase load: dense1.23GiB/GPU, kv+scratch2.62
(32K BF16)/2.52 (Q8) или1.85/1.63/2.10GiB для64K BF16/64K Q8/128K Q8 при
chunk4096, EP19.70GiB (chunk8192 spill46) или19.87GiB (chunk4096 spill40);
decode освобождает~2.24GiB scratch при сохранённом safety256MiB. Финальная
сборка: CTest **12/12 passed**, SHA-256
`456c935ccdfbd662b5868f03a132ba711504e4ff4ddf9d50c0bb93a8e015f0cc`.

## 11. Krater comparison

Локальный Krater-совместимый six-write probe (`krater_local_probe.py write`)
на финальном Phase10 C, original-compatible sampling temp1.0/top_p0.95/seed42,
MTP off, resident chunk192/spill0, reasoning low (отличие от Krater high
зафиксировано), свежий CLI процесс на задачу: все6 задач rc0; decode
165.81–168.37 tok/s (median~167.4) для reasoning1/2, new code (11tok/EOS),
edit a file (prompt1273, prefill2456.3 tok/s), json, prose; wall29.3–31.8s
включает ~28.4s загрузки; max RSS6.045GiB, VRAM peak23.957GiB. Это timing
editing-нагрузки, не строгий semantic checker. Публикованные Krater ~4610
prompt tok/s / ~5.3s client TTFT / ~160 decode tok/s — другой конфиг
(1 GPU, MTP/EAGLE-3 on, client TTFT, другая упаковка), поэтому прямое
превосходство не заявляется. Наш C на Hamburg: ~4793 tok/s internal prefill,
cold client TTFT5.146s (BF16 none), decode~145 tok/s p50 (~136 mean), MTP off;
при включённом MTP/EAGLE3 в Phase3 было хуже (~96–99 tok/s), поэтому
сравнение с Krater 160 включающим MTP некорректно без учёта этих условий.
Read-side Hamburg и C matrix — в `PHASE10_BENCHMARKS.md`;
шесть write-задач и клиентский TTFT теперь измерены, прежний дефицит
устранён частично (не перепройден read-side набор всех шести задач отдельно).

## 12. Ограничения и следующий шаг: Phase 11 MTP/EAGLE-3

- Достигнуто: transition <150 ms (stretch), профили A/C, инструментирование,
  точный indexer dispatch, -62.5 MiB/GPU scratch, BF16/Q8 KV audit и
  long-context 8K–32K checkpoints (A/C побитно против Phase9).
- Не достигнуто (stretch, не блокирует Phase11): raw ≥190/200, long-context
  steady160–175, prefill5500, полноценный быстрый Q8 WMMA (прототип медленнее
  scalar) и единый exact-warm профиль с производительностью C. Accuracy A и
  скорость C полностью не объединены: C быстрее prefill (~10.5%) и decode по
  p50 (~+5%), но имеет измеримый KL ~0.00247; exact BF16 column W2 медленнее
  Q8 column; A остаётся точным эталоном.
- TP2: rank0 producer-fused Q4 kernel содержит ~204 ms (profiled raw) spin/
  exchange against rank1 idling (union busy795 vs650 ms). Изменения протокола
  не продвигались без изолированного diagnostic build; fences/ownership
  сохранены.
- Phase11 — строго следующий этап: MTP/EAGLE-3, детальный план в
  `PHASE11_MTP_EAGLE3_READINESS.md`. Базовый движок заморожен после Phase10;
  дополнительных prerequisite-фаз оптимизации не создавать.
