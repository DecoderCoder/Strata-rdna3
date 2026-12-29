# Phase 11 — оригинальный Krater, MTP/EAGLE-3, оракул и границы ускорения

Отчёт по состоянию на 2026-12-29 (UTC). Все измерения сделаны на одном сервере:
2× AMD Radeon RX 7900 XTX (gfx1100, 24 GiB), Threadripper 32 ядра, 125 GiB RAM,
ROCm 10.2/core-10.2, HIP clang 24. Оригинальный Krater запускался **ровно на одной карте**
(`HIP_VISIBLE_DEVICES=0`, `--gpu 0`, `gpu="0"`); по rocm-smi вторая карта всё время была
0 % / 0 %. Strata-rdna3 по умолчанию измерялась на двух картах с TP=2. Поэтому абсолютные
tok/s Krater и Strata — разные конфигурации железа; для решений использованы внутренние
сравнения Krater off→on на одной карте и Strata off→MTP на двух.

## 1. Короткий итог

1. Настоящий оригинальный Krater (`syntstar/krater`, pinned `10580339…`) собран и запущен на
   Linux/ROCm с точным опубликованным Basalt-паком и оригинальным пересобранным v9 `.mtp`.
   Хеши модели, донора и `.mtp` совпали с эталонными до бита.
2. Krater на нашей карте: MTP off fixture weighted **104.96 tok/s**; встроенный MTP пака
   **106.51 tok/s** (+1.5 % в среднем, но −10.5 % на struct); EAGLE-3 v9 только (spec4,
   suffix0) **169.16 tok/s** (+61.2 %); опубликованный дефолт (spec4 + suffix3) **191.87 tok/s**
   (+82.8 % к off). Prose с suffix-окнами достиг 338 tok/s; структурированный struct — 176 tok/s.
   На **оригинальном `bench.py`** (шесть естественных write-задач по400 токенов temp1/top_p0.95):
   MTP off **97.5 tok/s**, EAGLE-only **141.3**, published default **141.5** tok/s (+44.9 %/+45.1 %
   к off); read24287 токенов: prefill4910–5000 tok/s, TTFT4.86–4.95 s, код Гамбурга найден
   во всех трёх режимах. Natural write +45 % — главный реальный итог Krater на нашей карте.
3. Причина успеха Krater — не только более точный drafter на своем stock-таргете, но и
   адаптивная политика окон по ожидаемым токенам/мс и suffix-drafter, продлевающий окно до
   T=8 при повторах. Наши измерения draft-log: conv/prose обычно выбирают T2–T4; suffix-окна
   T8 дают 151/204 окон на prose и 38 окон на conv.
4. Приёмистость EAGLE-3 v9 на родном stock target (оригинальный движок, оригинальный пайп):
   conv 64.82 % (draft1 74.53 %, draft2 0/79), prose 65.41 % (по позициям 67.8/63.3/62.4 %),
   struct 99.98 % на draft1 (адаптив держит T2). Это резко контрастирует с Strata на
   Uncensored, где тот же v9/v10 даёт существенно меньшую приёмистость на натуральной
   генерации; математика v9/v10 проверена независимым NumPy-эталоном.
5. В Strata стоимость верификации T=2..6 — главный тормоз: при строгом parity замер
   `STRATA_NC_MTP_ROUND_TIMING=1` для English d3 дал **draft 1.916 мс**, **target
   submit 18.302 мс**, **verify wait 1.100 мс**, **rollback+refresh 0.306 мс**, всего
   21.624 мс/раунд; target съедает ~90 %. Draft/commit дёшевы, подтверждение таргета дорого.
6. Оракул (диагностика, не реальное ускорение): при 100 % принятых заранее записанных
   токенах и полном реальном вычислении drafter+refresh (O2) нативный путь Strata даёт
   **113.19 tok/s (T2), 148.21 (T3), 180.79 (T4), 203.74 (T5), 221.09 (T6)** (чистые повторы;
   T3/T5 ранее были загрязнены фоновой SHA/CTest нагрузкой). T4/T5/T6 уже выше самого
   быстрого реального MTP off (~150 tok/s), значит ядро верификации в принципе способно
   окупиться при почти идеальном drafter; T2 не может обогнать 150 даже при 100 % принятии.
   O1 target_only после чистых повторов: T2 120.02, T3 162.43, T4 203.30, T5 233.95, T6 258.17.
7. Реальная приёмистость v9/v10 на Uncensored ниже точки окупаемости: T4 нужно в среднем
   >3.29 принятых токена за раунд из максимума 4 (при 21.93 мс/раунд и 6.67 мс/токен off);
   фактически ~1.5–2.08 токена/раунд. Поэтому native default MTP (English 94–98, JSON
   104–136 tok/s) всё ещё медленнее быстрого MTP-off (149.9/149.4 tok/s), и «ускорить» MTP
   можно было бы только замедлением базы — так делать нельзя.
8. В исходный pinned Mistral5 adapter потребовались два класса правок: (а) чисто
   Linux-совместимость code-checksum (COFF-символы `__executable_start`/`etext`), (б) бэкпорт
   уже существующего upstream-фикса `c65207f` для `--spec/--kv` и добавление недостающих
   Mistral adapter флагов `--suffix-draft/--mtp-max-t/--spec-oracle/--diag-teacher/--draft-log`,
   иначе оригинальный `basalt-bench` не мог даже стартовать. Ядра/модель/математика не менялись.
9. В Strata нативно добавлены и проверены: `STRATA_NC_MTP_ROUND_TIMING`, oracle-режимы
   `target_only`/`full`, управляемая мутация оракульных предложений, парсер draft-log Krater.
   Коммиты `4b251b50`, `e63f0e6e` (и предыдущие Phase11 `8ba27dd5`, `0c4df358`) отправлены в
   `fork/perf/nemochonk-phase`. Быстрый MTP-off, strict parity и frozen Phase10 не затронуты.
10. Пока не найдено новой production-оптимизации Strata, которую можно честно объявить
    ускорением: измеренная стоимость подтверждает, что перед портированием мелкобатчевых
    ядер Krater (graph-window, GPU-driven ring, fused verify) нужно сначала поднять реальную
    приёмистость drafter либо принять, что MTP на Uncensored остаётся медленнее T1. Оракульная
    верхняя граница T4/T6 показывает, где есть запас, но выдавать её за достигнутый tok/s нельзя.

## 2. Сборка и ревизия настоящего Krater

- Upstream: `https://github.com/syntstar/krater`.
- Локальный анализ: `D:\LLM\Strata\analysis\krater` (не изменялся).
- Изолированный серверный клон: `/home/decode/AI/krater-original/src`
  (`Z:\AI\krater-original\src`); исходный pinned commit
  **`105803397292b65faa9b7009f50f4d400f2e7598`** (2026-12-27, "update Mistral 5 Nano numbers").
- Отдельно просмотрен upstream `origin/main = 1bcadfda726445abd4623c01a90ae4c75628b8ca`;
  изменения не смешивались с pinned, кроме точечного бэкпорта `c65207fa…`.
- Рабочая ветка порта на сервере: `linux-port`, HEAD **`cecbb2273a`**; патч экспортирован в
  `Z:\AI\krater-original\patches\0001-linux-port-and-cli-flags.patch`. В upstream ничего не push.
- Конфигурация CMake (системные cmake4.2.3, ninja, clang24 из ROCm):
  `-DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF -DBASALT_BACKEND=HIP -DBASALT_MODELS=all
  -DBASALT_HIP_ARCHES=gfx1100 -DCMAKE_HIP_ARCHITECTURES=gfx1100 -DHIP_PLATFORM=amd
  -DCMAKE_HIP_PLATFORM=amd -DCMAKE_C_COMPILER=/opt/rocm/lib/llvm/bin/clang
  -DCMAKE_CXX_COMPILER=/opt/rocm/lib/llvm/bin/clang++
  -DCMAKE_HIP_COMPILER=/opt/rocm/lib/llvm/bin/clang++ -DCMAKE_PREFIX_PATH=/opt/rocm`.
- Собраны цели `basalt`, `basalt-bench`, `basalt-device`; бинарники в
  `/home/decode/AI/krater-original/src/bin/` (93 MiB basalt, 756 KiB bench). `basalt --version`
  = `v0.7.3`. Запуск требует
  `LD_LIBRARY_PATH=/opt/rocm/core-10.2/lib:/opt/rocm/lib` (иначе `libhipblaslt.so.1` не найден).
- Python-окружение `/home/decode/AI/krater-original/.venv` (Python3.14; оригинальные
  requirements: numpy2.5.3, jinja2 3.1.6, regex, pyyaml, pillow, pypdf, psutil, tqdm).
- Логи сборки/загрузки: `Z:\AI\krater-original\logs\configure1.log`,
  `build_basalt2.log`, `build_bench.log`, `build_after_specfix.log`, `build_after_flags.log`.

## 3. Точные модель и drafter: размеры и SHA-256

| объект | путь | размер | SHA-256 |
|---|---|---:|---|
| stock Mistral-5-Nano Basalt MXFP4 | `Z:\AI\models\Krater-Mistral-5-Nano-Basalt\Mistral-5-Nano-Preview-MXFP4.basalt` | 59 214 119 810 B | `a4112e8130f4ac34979a4e3b41ef93327786e5cb85a8ccc64d8a25a653fcc200` |
| донор EAGLE-3 v9 stock 20k | `Z:\AI\models\Mistral-5-Nano-EAGLE3-3Tap\eagle3_v9_stock_20k.safetensors` | 219 652 592 B | `832b1e550724982006aa0948703ab527f526ca9f4460af170e388ee103422bff` |
| оригинальный blended `.mtp` (0.5) | `Z:\AI\models\Krater-Mistral-5-Nano-Basalt\Mistral-5-Nano-Preview-MXFP4.basalt.mtp` | 114 851 840 B | `3b78b1a8bc861c356971cd98f3c1fed3f95a49c9c3f6a32bc77ba27ac2e19fd0` |

Пак скачан с pin-ревизии Hugging Face
`jesdga/Mistral-5-Nano-Basalt@3a5683425369909fd2b9cb48fb8793567c6e156b`
resumable curl без дубля HF-кеша; проверены и размер, и SHA (`results/basalt_*.txt`).
Драфтер создан **неизменённым оригинальным** `krater/mistral_drafter.py PACK OUT DONOR 0.5`;
SHA `.mtp` совпал с ожидаемым. Оригинальный sidecar сохранён рядом с паком; конфигурации
K0..K4 переключались флагами/env, не перезаписывая его.

## 4. Linux-портируемость: что именно пришлось исправить

1. `include/basalt/core/code_unit.hpp`, строка ~141. В `BASALT_CODE_RANGE` для AMDGPU
   использовались COFF-like абсолютные символы `__executable_start`/`etext`; ELF lld на Linux
   не может их разрешить при device link (`undefined hidden symbol __executable_start`).
   Исправлено условием `#if defined(__AMDGCN__) && defined(_WIN32)`. На Linux диапазон
   остаётся пустым; существующий `CodeCheck::load()` уже пропускает пустой диапазон, поэтому
   движок пишет предупреждения «the card does not tell where its code lies» и не считает
   диагностические checksums кода. На инференс, ядра, упаковку и числа это не влияет;
   это единственная Linux-specific правка.
2. Mistral5 CLI. На pinned `10580339` adapter Mistral не реализовал `parse_flag` для своих
   флагов; `basalt --list-flags` их перечислял, но реальный запуск `basalt-bench --spec 0`
   падал с `unknown argument: --spec`, затем `--draft-log`. Upstream уже исправил часть
   (`c65207fa…`, 2026-12-25, `mistral5: wire native KV and spec flags (#27)`): бэкпортирован в
   `7a5e15c`. Но этот фикс покрывает только `--kv`/`--spec`; для бенчмарка, suffix и оракула
   добавлен `cecbb22` — обработка `--suffix-draft`, `--mtp-max-t`, `--spec-oracle`,
   `--diag-teacher`, `--draft-log` в том же `src/models/mistral5/adapter.cpp` (+ include
   `basalt/core/diag.hpp`). Это CLI-совместимость, не изменение ядер.
3. После этих правок оригинальный `basalt-bench` работает без обходных патчей пользовательского
   кода; `engine_info` показывает реальные `spec`, `lookup`, `mtp_max`, `context`, `kv`, GPU.

## 5. Оригинальный Krater на одной карте: MTP off vs on

Методика: `basalt-bench --model PACK --gpu 0 -t conv,struct,prose -r 1 -o json --logs … --
--max-context 131072`; один свежий процесс на конфигурацию; загрузка 50.3–52.0 GiB занимает
~125–136 с. JSON и draft.log каждой конфигурации лежат в `Z:\AI\krater-original\results\`.
`weighted` = сумма токенов / сумма decode_ms (не среднее процентов). Prompt prefill в tok/s
ниже не входит; TTFT/read измерены отдельно оригинальным `bench.py` (см. раздел 6).

| конфиг | runtime | conv tok/s | struct tok/s | prose tok/s | weighted tok/s | к off |
|---|---|---:|---:|---:|---:|---:|
| K0 MTP off | spec0 lookup0 | 100.07 | 106.57 | 99.54 | **104.96** | — |
| K1 встроенный MTP пака | spec4 lookup0, env `BASALT_KRATER_MTP=0` | 125.25 | 95.41 | 299.82 | **106.51** | +1.5 % |
| K2 EAGLE-3 v9 sidecar | spec4 lookup0 (`--suffix-draft 0`) | 126.63 | 180.58 | 148.60 | **169.16** | **+61.2 %** |
| K4 опубликованный дефолт | без флагов: runtime spec4 lookup3 (тот же режим, что K3 явно EAGLE+suffix3) | 234.58 | 176.01 | 338.33 | **191.87** | **+82.8 %** |

Дополнительно для K2: conv +26.6 %, struct +69.4 %, prose +49.3 % к K0. K4 default:
conv +134.4 %, struct +65.2 %, prose +239.9 % к K0. Это настоящие числа настоящего Krater,
не donor-дерева `src-krater` и не эмуляции. Наша карта/CPU дают Krater off ~100–107 tok/s,
а не 34 tok/s llama.cpp из опубликованной таблицы; абсолютные значения нельзя переносить
на другую машину, но относительные сравнения внутри одной машины валидны.

`engine_info` K4: `spec=4`, `lookup=3`, `mtp_max=0`, `context=131072`, `kv=fp8`,
`gpus=0000:23:00.0`. При `spec=4` без суффикса MTP-окно ограничено 4 токенами (anchor+3);
в K4 suffix-drafter может выдавать окна до T=8. Это видно в draft.log: prose 151/204 окон
помечены `from-suffix=1` (T8=150,T7=1), conv 38 окон from-suffix (T8=3,T5=2,T6=1),
struct 4092 T2-окна from-suffix. JSON-счётчики `lookups/hits` при этом нулевые: это окна
DraftPolicy/suffix, а не MTP-счётчик. Adaptive policy для K4: conv 89.85 % окон T4, 7.38 % T3,
2.15 % T2, 0.62 % T1; prose T4 49.06 %, T2 33.96 %, T3 13.21 %, T1 3.77 % (плюс suffix T7/T8);
struct 99.83 % T2. `mtp_max=0` означает «не ограничивать отдельно от spec», а не отключение.

K1 plain встроенный MTP: conv 56.51 % принятых draft (699 предложено/395 принято), mean T1.868,
1.491 tok/win, 11.902 ms/win; prose 917/887 = 96.73 %, mean T3.930, 3.834 tok/win, 12.787 ms/win;
struct adapter почти перестал чернить (drafted14, accepted0, 99.85 % окон T1) и оказался
**медленнее off** на struct (95.41 vs 106.57 tok/s) из-за накладных расходов drafter/policy.
Итого plain MTP пака даёт лишь +1.5 % по взвешенной сумме, тогда как внешний EAGLE-3 v9 даёт
+61.2 %, а suffix-политика добавляет ещё +13.4 % к EAGLE-only на этих фикстурах.

### Оригинальный Krater: чистый MTP window sweep 2..8 (EAGLE-3 v9, `--suffix-draft 0`)

Шесть отдельных запусков `basalt-bench --spec N --suffix-draft 0 -t conv,prose --max-context
131072` (N=2,3,5,6,7,8; N=4 — строка K2 выше). Каждый запуск — свежий процесс, загрузка
52 GiB ~133–136 с. Флаги `--seed` не передавались, поэтому temp0.6 фикстуры conv/prose в
каждом запуске получили новую случайную траекторию (как в оригинальной методике); это
**не** контролируемый A/B по одному тексту, а фактические оригинальные измерения окон.
Mean T — средний размер фактически выбранного adaptive policy окна (включая T1).

| `--spec` | conv tok/s | conv accept % | conv mean T | prose tok/s | prose accept % | prose mean T |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 88.71 | 0.00 (0/767) | 1.639 | 153.64 | 85.93 | 1.887 |
| 3 | 189.60 | 68.19 | 2.971 | 91.34 | 3.90 | 1.064 |
| 4 (K2, отдельный запуск) | 126.63 | 64.82 | 1.765 | 148.60 | 65.41 | 2.303 |
| 5 | 191.42 | 63.40 | 3.342 | 90.12 | 0.00 | 1.157 |
| 6 | 126.83 | 68.33 | 1.723 | 265.73 | 92.13 | 3.671 |
| 7 | 162.35 | 38.17 | 3.852 | 271.72 | 90.54 | 3.915 |
| 8 | 120.34 | 41.30 | 2.184 | 199.06 | 88.27 | 2.667 |

JSON/draft.log: `results/k2_eagle_spec{2,3,5,6,7,8}_suffix0.json`. Наблюдения: (1) большее
`--spec` не гарантирует роста tok/s — adaptive policy сама выбирает mean T (1.06–3.9) и платит
за пробные черновики; (2) даже на родном stock target при неудачной случайной траектории
MTP может быть медленнее off (conv spec2 88.7 vs off100.1; prose spec3/5 90–91 vs off99.5),
что подчёркивает важность suffix/adaptive policy и честного baseline; (3) K4 default с suffix3
был стабильно быстрым на этих фикстурах, потому что suffix-окна T8 дают высокий accept;
(4) для строгого сравнения ширин нужен фиксированный seed и один текст, либо оракульный
контроль (O2/O3 ниже) — иначе temp0.6 шум перекрывает тренд. Наши числа не выдаются за
воспроизводимую таблицу ширин; они фиксируют поведение оригинального движка как есть.

## 6. Оригинальные write/read бенчмарки Krater (шесть задач + Hamburg read)

Оригинальный неизменённый `krater/bench.py mistral5-nano-128k --url http://127.0.0.1:18085
--what write,read --tokens 400 --read 25000` против локального `basalt serve` на одной карте
(`HIP_VISIBLE_DEVICES=0`, config из `results/server_*_benchpy.json`, max-context131072).
Клиентское время считается по streamed SSE; temp1.0 top_p0.95; два прогревочных запроса
внутри bench.py; шесть задач400 токенов; read генерирует случайный код Гамбурга (~24.3K
токенов) и спрашивает код; конфиг K4 default: runtime spec4 lookup3 (suffix3).

| задача temp1 top_p0.95 | K4 default tok/s | K2 EAGLE-only suffix0 tok/s | K0 MTP off tok/s |
|---|---:|---:|---:|
| reasoning 1 | 124.9 | 128.9 | 97.6 |
| reasoning 2 | 140.6 | 143.8 | 98.3 |
| new code | 146.4 | 146.5 | 97.6 |
| edit a file | 166.2 | 155.9 | 97.4 |
| json | 163.7 | 152.5 | 97.0 |
| prose | 120.2 | 125.5 | 97.1 |
| **AVERAGE (2394 tokens)** | **141.5** | **141.3** | **97.5** |
| read prefill tok/s / TTFT | 4927 tok/s / 4.93 s | 4910 tok/s / 4.95 s | 5000 tok/s / 4.86 s |
| read prompt tokens / found | 24287 / **found** | 24287 / **found** | 24287 / **found** |

K4: read сгенерировал148 токенов со скоростью121.4 tok/s, stop по EOS; серверный лог
`results/server_k4_default_benchpy.log` даёт по задачам reasoning1/2/new code/edit file/json/prose:
accept 43/52/59/95/79/44 %, drafted len2.2/2.0/2.2/2.9/2.8/1.7, server tg125.3/141.1/146.9/
166.3/164.4/120.6 tok/s; read acc60 %, dl2.1, pp24287=4.9s=4976 tok/s, ttft4.9s. Файл
`results/benchpy_k4_default_benchpy.txt`. Опубликованная таблица Krater ~160 tok/s avg;
на нашем CPU/карте124–166 tok/s по задачам, avg141.5 — правдоподобно для другой машины.
K2 EAGLE-only suffix0: AVERAGE 141.3 tok/s (128.9/143.8/146.5/155.9/152.5/125.5), read
4910 tok/s TTFT4.95 s, prompt24287 found, generated88 tokens @115.2 tok/s acc65 % dl2.4.
Серверный лог K2 (`server_k2_eagle_spec4_suffix0_benchpy.log`): acceptance/dlen по задачам
reasoning1/2/new code/edit file/json/prose = 50 %/2.2, 63 %/2.1, 52 %/2.3, 95 %/2.9,
72 %/2.5, 43 %/1.8; read65 %/2.4. Серверные tg tok/s:129.3,144.3,147.0,156.1,153.1,125.9.
K0 MTP off: AVERAGE 97.5 tok/s (97.6/98.3/97.6/97.4/97.0/97.1 — очень ровно), read5000 tok/s
TTFT4.86 s prompt24287 found, generated88 tokens@90.2 tok/s stop. K2/K4 к K0:
**+44.9 % / +45.1 %** на естественных шести задачах; read prefill примерно одинаков ~4910–5000
tok/s (4.86–4.95 s TTFT), MTP не ускоряет prompt prefill (и не должен).
Официальные шесть задач заметно менее suffix-зависимы, чем fixture prose338/struct176:
K4 default141.5 vs K2 EAGLE-only141.3 — разница +0.1 %, в пределах случайной выборки
temp1/prompt; suffix3 не даёт магического ускорения на естественных задачах, но и не вредит.
Именно эта таблица — корректная оценка published default; fixture-веса не выдавать за шесть
задач. Наш сервер на natural write даёт141 tok/s, не опубликованные160 (другая машина/CPU:
у нас T1 off ~97–100 tok/s, у авторов таблицы llama.cpp34, Krater160; наши относительные
+45 % к собственному off согласуются с пользой MTP на родном stock target).

## 7. Приёмистость (acceptance) подробно

### Krater K2 (EAGLE v9 spec4 suffix0, draft.log)

| fixture | окон | mean T | drafted | accepted | acceptance | tok/win | ms/win | mix verify ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| conv temp0.6 | 803 | 1.7646 | 614 | 398 | 64.82 % | 1.4956 | 11.802 | 10.5885 |
| struct temp0 | 4097 | 1.9998 | 4096 | 4095 | 99.976 % | 1.9995 | 11.0725 | 9.9517 |
| prose temp0.6 | 448 | 2.3036 | 584 | 382 | 65.411 % | 1.8527 | 12.4679 | 11.1236 |

По позициям draft (условная вероятность принять k-й draft, если он предлагался):
conv draft1 398/534=74.53 %, draft2 0/79=0 %, draft3 0/1; prose draft1 200/295=67.80 %,
draft2 114/180=63.33 %, draft3 68/109=62.39 %; struct draft1 4092/4093=99.98 %, draft2 3/3.
Распределение принятых draft в окне conv: {0:405,1:398} (все отказы/успехи только первый draft);
prose {0:248,1:86,2:46,3:68} — много полных окон; struct {0:5,1:4089,2:3}.
Адаптив K2 (suffix0): conv T1 33.50 %, T2 56.66 %, T3 9.71 %, T4 0.12 %; prose T1 34.15 %,
T2 25.67 %, T3 15.85 %, T4 24.33 %; struct T2 99.83 %. Это иллюстрирует, почему Krater на
conv/prose редко платит за полное окно T4 без suffix: он измеряет стоимость/выход по окнам.

### Krater K4 default (EAGLE + suffix3)

conv: drafted1036, accepted838 = 80.888 %, mean draft len 2.854, tok/win3.3085, ms/win14.092;
prose: drafted1166, accepted1003 = 86.021 %, mean draft len5.716, tok/win5.9167, ms/win17.386;
struct: drafted4113, accepted4092 = 99.489 %, mean draft len1.003, tok/win1.9978, ms/win11.349.
Suffix-окна поднимают не только длину окна, но и фактическую приёмистость conv/prose.

### Strata: v9/v10/plain на Uncensored

- Независимый NumPy эталон MTP подтвердил корректность конвертации/математики: на raw64
  позиция2 plain final hidden cosine 0.9999866, mean abs0.0093, max0.25; EAGLE final hidden
  cosine 0.9999766, mean abs0.0104,max0.5; top-k expert ids/weights совпадают, fused путь
  совпадает. Нормировка routed weights: sigmoid top10 × `routed_scale=3.16`.
- Teacher-forced top1 agreement v9/v10 с target Uncensored: raw64 EAGLE d1 20.6 %, d2 4.8 %,
  d3 1.6 %; plain d1 15.9 %, d2/3 0 %; English d1 55.3/d2 21.3/d3 6.8 %; Russian 34.4/16.8/6.4 %;
  JSON 69.1/40.0/26.6 %; multi-turn 64.2/32.5/19.0 %.
- Native strict parity T1_CONSISTENT даёт одинаковый байтовый выход, но реальная
  приёмистость на натуральной генерации English gen128: EAGLE d1 62.8 % (1.63 tok/step),
  d2 46.2 % (1.92), d3 36.1 % (2.08), adaptive47.2 % (1.87); JSON d1 74.0 % (1.74), d2 72.1 %
  (2.44), d3 58.7 % (2.76), adaptive65.6 % (2.70). Это much ниже стабильных 63–99 % Krater на
  stock Basalt target и особенно ниже того, что нужно для окупаемости T4/T6 (см. раздел 8–9).

## 8. Стоимость верификации по ширине окна T

### Krater (оригинальный draft.log, median verify_ms_by_t; один GPU)

| T (всего токенов) | K0 off | K1 builtin MTP | K2 EAGLE v9 | K4 default |
|---:|---:|---:|---:|---:|
| T1 (нет черновиков) | 9.944 conv / 9.432 struct / 10.011 prose | 9.900 / 9.353 / 10.334 | 9.902 / 10.396 / 10.071 | 20.501(2 окна) /33.659(2) /10.442 |
| T2 | — | 10.799 / 10.104 / 11.285 | 10.830 / 9.950 / 11.075 | 11.433 / — /11.305 |
| T3 | — | 11.834 / 18.684 /20.745 | 11.505 /10.042 /11.700 | 11.979 / — /12.341 |
| T4 | — | 12.840 / — /11.275 | 13.886 / — /12.277 | 12.447 /12.046 /12.200 |

Ключевое: у Krater T2 стоит почти столько же, сколько T1 (≈10–11 мс), T4 ≈12–14 мс;
дополнительный post/commit overhead в ms/window ≈1.1–1.5 мс. Это единый window graph/планировщик
и дешёвая верификация малого числа строк.

### Strata (round timing env, English gen128 strict parity, C spill40/stage10/ring1 BF16)

Строгий parity fixed depth3: 61 раунд, vlen=4, среднее accepted=1.082. Средние по раундам
(мс): draft 1.916; target_submit 18.302; verify_wait 1.100; rollback_refresh 0.306; round
21.624. Разбивка по accepted: draft ~1.90–1.93; target_submit ~17.95–18.59; wait ~1.08–1.18;
rollback ~0.075 при 0 принятых, ~0.399–0.481 при принятых; round ~21.35–22.10 при любом
исходе. T1 default off на том же BF16 raw64/natural — 6.67 мс/токен (149.9 tok/s English),
тогда как target verify T4 ≈19.5 мс/раунд; T2/T3/T5/T6 в оракуле см.ниже.
Для сравнения, в native default (не strict) MTP English d1 94.01 tok/s /1.351 s, d2
98.35/1.291, d3 97.30/1.305; JSON d1 104.19/1.219, d2 128.81/0.986, d3 133.31/0.953,
adaptive135.58/0.937. JSON d3 round≈? из 128 токенов/2.76≈46 раундов →≈20.7 мс; draft/verify
пропорции те же. Strict parity English off70.09 → d1 93.79/d2 97.95/d3 96.65/adaptive97.45
(+39 % к своему off), JSON off72.02→d3 132.82/adaptive134.63 (+87 % к своему off), но это
ускорение относительно **замедленного** parity off; против быстрого off150% всё равно <100 %.

## 9. Оракул и управляемая приёмистость (Strata, обязательная диагностика)

Записана траектория strict-parity MTP-off (English gen320, `english_parity_320.ids`,
232 фактически сгенерированных токена до EOS; prompt31). Оракул (`STRATA_NC_SPEC_ORACLE_FILE`)
подставляет заранее записанные target-токены как draft-предложения. Режимы:
- **O0**: реальный MTP off (English strict parity 70.09 tok/s gen128; default off150 tok/s).
- **O1 target_only**: draft-вычисление и refresh MTP-кэша пропускаются, выполняется только
  target verify + commit/rollback. Это нижняя граница стоимости verify, не реальный inference.
- **O2 full**: реальный MTP draft chain и refresh выполняются, но предложения заменяются
  оракульными (идеальная приёмистость). Это реалистичная верхняя граница для идеального drafter.
- **O3 controlled**: тот же target_only, но каждая draft-позиция намеренно портится с
  вероятностью 1−q; после reject target выдаёт правильный следующий токен, траектория
  остаётся оракульной. Управляем условной вероятностью корректности позиции q; наблюдаемая
  acceptance = принятые draft / предложенные draft.

Все O-прогоны: strict parity env, C spill40/stage10/ring1 BF16, EAGLE v9 head загружен,
gen128, adaptive0, timing env; выход с q=100 побайтно совпадает с MTP-off (`fa168e…`, 673 B).
Первые прогоны O1/O2 были загрязнены фоновой загрузкой модели/SHA256/сборкой: T5 O2 дал
аномальные 45.45 мс submit/49.91 мс round, T2 O1 86.46, T3 O2 114.55. Все сомнительные
точки перемерены на чистой GPU (`*_r2`); в таблице — только чистые финальные значения.
После повторов обе серии строго монотонны по round_ms и tok/s:

| окно T / depth | O1 target_only tok/s | O1 submit/wait/round мс | O2 full tok/s | O2 draft/submit/wait/rollback/round мс | O2 принято |
|---:|---:|---|---:|---|---:|
| T2 d1 | 120.02 | 15.60 / 0.92 / 16.52 | 113.19 | 0.61 / 15.60 / 0.93 / 0.39 / 17.52 | 64/64=100 % |
| T3 d2 | 162.43 | 17.13 / 1.03 / 18.16 | 148.21 | 1.25 / 17.16 / 1.04 / 0.45 / 19.90 | 86/86=100 % |
| T4 d3 | 203.30 | 18.38 / 1.12 / 19.50 | 180.79 | 1.88 / 18.46 / 1.11 / 0.48 / 21.93 | 96/96=100 % |
| T5 d4 | 233.95 | 19.61 / 1.25 / 20.86 | 203.74 | 2.53 / 19.66 / 1.24 / 0.53 / 23.95 | 104/104=100 % |
| T6 d5 | 258.17 | 20.95 / 1.39 / 22.34 | 221.09 | 3.15 / 20.99 / 1.38 / 0.56 / 26.08 | 110/110=100 % |

Файлы: O1 d1/d2/d4 — `oracle_O1_d*_targetonly_r2`, d3/d5 — `oracle_O1_d3_targetonly`/
`oracle_O1_d5_targetonly`; O2 d1/d2/d4 — `*_full_r2`, d3/d5 — `*_full`. Все прогоны дают
байт-идентичный baseline выход и 100 % принятых. Видно, что O1→O2 разница (стоимость
реального draft+refresh) растёт с глубиной: +1.00,+1.74,+2.43,+3.09,+3.74 мс на раунд для
d1..d5; сам target_submit почти одинаков O1/O2 (15.60→20.99 мс при росте T). T4/T5/T6 O2
выше 150 tok/s, T2 даже при идеальном оракуле113 <150; T3 148.2 чуть ниже150.

### O3 controlled acceptance (T4, depth3, target_only)

Все прогоны T4/depth3, `target_only`, gen128, один seed4242, файлы
`results-opt/phase11/oracle/oracle_O3_q*_d3.{out,err}`. q — заданная вероятность того, что
конкретная draft-позиция останется правильной; наблюдаемая acceptance — доля принятых draft
от предложенных (включая частичные откаты). Все шесть выходов побайтно совпали с эталоном
(`fa168e7455eee4a5…`,673 B), несмотря на мутации и rollback.

| q задания | наблюдаемая acceptance | принято/предложено | раундов | токенов/раунд | tok/s | примечание |
|---:|---:|---:|---:|---:|---:|---|
| 0 % (q0) | 0.0 % | 0/381 | 127 | 1.00 | 54.51 | каждый draft отвергнут, target replacement |
| 45 % | 24.8 % | 55/222 | 74 | 1.74 | 90.63 | ≈цель25 % |
| 69 % | 45.1 % | 73/162 | 54 | 2.35 | 122.69 | цель50 %, выборка41–54 раунда даёт отклонение |
| 86 % | 70.7 % | 87/123 | 41 | 3.12 | 160.17 | цель75 %, конечная выборка даёт70.7 % |
| 95 % | 96.0 % | 95/99 | 33 | 3.88 | 197.66 | ≈цель90–100 % |
| 100 % (O1 d3) | 100 % | 96/96 | 32 | 4.00 | 203.30 | идеальный оракул |

Теоретическая геометрическая модель при независимых позициях q даёт
accepted/offered=(q+q²+q³)/3 и tok/round=1+q+q²+q³; для q45,q69,q86,q95,100 это
24.8/49.8/74.5/90.3/100 % и 1.744/2.494/3.236/3.710/4.0 токена/раунд — совпадает с измеренным
в пределах малой выборки на q100/45 и отклонения~2–4 п.п. на средних q. Разбивка round-timing
target_only: submit 17.17–18.32 мс, wait 1.08–1.12 мс, rollback/refresh 0.009–0.075 мс
(refresh MTP пропущен), round 18.325 мс при q0 →19.451 мс при q95; рост стоимости с
acceptance мал, потому что draft/refresh в O3 отключены. Практический вывод O3:
уже при падении acceptance до ~70 % T4 target_only даёт160 tok/s (ещё выше off150), при
45 % —123 tok/s, при24.8 % —90.6; это чувствительно, но O3 без draft/refresh — оптимистичная
верхняя граница, O2 с реальным draft при100 % давал180.8, а не203.3.

### Break-even

При fastest off English 149.9 tok/s (6.67 мс/токен) и O2 round_ms:
T2 (17.52 мс) требует >2.63 токена/раунд из максимума 2 — невозможно даже при 100 %;
T3 (19.90 мс) >2.98 из3 — практически невозможно (нужно почти100 %); T4 (21.93 мс) >3.29 из4 (нужно
в среднем >2.29 принятых draft из трёх, т.е. ~76 % от всех предложенных draft, или
~86–87 % условной вероятности каждой позиции при геометрической модели); T6 (26.08 мс)
>3.91 из6 (в среднем >2.91 принятых draft из пяти, ~>82–85 % условной вероятности).
Реальные Strata v9 d3: accepted/offered ~36–59 % и 2.08 tok/round при d3 → 97.3 tok/s <150.
Реальный d1 111 tok/s O2 max <150. Следовательно без повышения точности drafter MTP не
может выиграть у быстрого T1 на Uncensored; O3 покажет, как скорость падает с rejections.

## 10. Krater vs Strata: различия ядра/архитектуры (подтверждено кодом и цифрами)

- **Krater Mistral5 Session** (`src/models/mistral5/session_decode.cpp`, `session_forward.cpp`,
  `session_mtp.cpp`, `prompt_mix.cpp`, `src/kernels/cuda/…`): окно декода собирается как
  единый граф по форме (rows,pos-shape), `Session::mx8` использует MXFP4 Tensor Core/MMA
  пути, `moe_start/moe_finish`, `shared_expert`, fused taps слоёв 3/21, SDSA и отдельные
  small-batch MXFP4 W1/W2 kernels; граф захватывает все слои окна и replay стоит дёшево;
  draft-цепочка идёт на боковом потоке (`stream_forks_pay`, `D between/D input/D experts/D head`).
- **Krater DraftPolicy** (`include/basalt/spec/draft_policy.hpp`, `src/spec/draft_policy.cpp`):
  онлайн EMA окупаемости по размерам окна; для MTP E=средние закоммиченные токены окна,
  стоимость — измеренные round times; suffix lookup E(k)=1+q+q²+… по bucket'ам длины match;
  выбирает окно/лукaп только если E/cost лучше с margin; при stated confidence drafter
  выбирает t после драфтов (но до draw, чтобы не менять распределение). Отсюда K4 conv
  выбирает T4, struct T2, prose смесь T4/T2/suffix T8; L2-политика учитывает реальную
  стоимость и не платит за длинное окно впустую. Suffix drafter даёт бесплатный прирост на
  повторяющемся коде/JSON/фикстурах.
- **Krater MTP history/rollback**: `session_mtp.cpp` хранит h/anchor, draft_rows/draft_chain,
  mtp_history пишет K/V только для MTP-блока по следующим токенам, коммит/откат клеток KV
  позиционный; verify идёт fused graph, а acceptance/rollback встроены в окно; host получает
  только picks/logprob. В Strata `tp_step_mtp_impl` сохраняет hidden/KV/GDP state, принимает
  target argmax построчно, откатывает GDP/DSA/MTP prefix и догоняет MTP refresh через
  `tp_run_mtp_batch`; всё корректно, но target verify T2..6 идёт eager non-direct MoE путём.
- **Strata путь T=1** (default): fused Q4 prep, fused GDP, producer-fused fast AR, wide residual
  fuse, direct_t1 MXFP4 эксперты на resident/спиллованных слотах, copy_stream overlap — 6.67 мс
  на токен, быстрее Krater T1 ~9.4–10 мс. При `STRATA_NC_T1_CONSISTENT=1` эти оптимизации
  отключаются/меняются на общий путь ради бит-в-бит соответствия verify, из-за чего parity
  baseline падает до ~70 tok/s English (~14 мс/токен).
- **Strata verify T2..6**: `direct_moe = !det && chunk<=6 && ... && (!spill_on || (chunk==1 && K<=spill_stage))`;
  при включённом spill (нужен для VRAM) верификация T>1 принудительно идёт non-direct MoE
  grouped prefill с маршрутизацией/спилом, хотя direct_small kernel умеет T2..6 только для
  resident expert pool. Отсюда target_submit 18–22 мс и слабая зависимость от T. Расширение
  direct_small на спилл требует многотокенного GPU ring (текущий `k_tp_spill_ring_plan`
  планирует ровно K выборов одного токена; stage10 не вместит T×K экспертов), это отдельная
  крупная работа, не безопасный тоггл. Ранее сломанный producer-AR-only auxiliary toggle удалён;
  Phase11 fixed column-W2 deterministic path etc.
- **Практический вывод**: Krater выигрывает не одним секретным ядром, а сочетанием
  (1) stock target, согласованного с v9, (2) adaptive/suffix policy, (3) графа окна,
  (4) дешёвого verify T2–T4. Strata T1 быстрее Krater T1, но её verify T4 дороже;
  без (1) и (3)/(4) MTP не окупается.

## 11. Stock Basalt vs Uncensored: изоляция причины низкой приёмистости

Доказательства:
1. Тот же v9-донор, тот же оригинальный `mistral_drafter.py`, оригинальные веса и
   оригинальный Krater на **stock** Basalt дают EAGLE d1 74.5 % на conv, 67.8 % на prose,
   99.98 % на struct (K2); published default с suffix — 80.9–99.5 % (K4). Это не наш
   переконвертированный drafter, а эталонный путь.
2. В Strata на **Uncensored** v9/v10 дают существенно меньшую teacher-forced и натуральную
   acceptance; при этом независимый NumPy-эталон воспроизводит BF16 MTP dense/экспертные
   id/веса с cosine ~0.99998 и совпадающими top-k, а strict parity выходы байт-в-байт равны
   off. Значит это не баг конвертации, не потеря масштабов routed weights, не ошибка
   sampling/rollback.
3. Один и тот же v9 draft-голова/веса даёт высокую приёмистость на stock target и низкую
   на Uncensored target. Наиболее вероятная причина — distribution shift дообученного/
   изменённого Uncensored target относительно родного Mistral-5-Nano, на котором обучался
   v9 stock20k. v10 drafter на Uncensored не радикально меняет картину (d1/d2/d3 в целом
   близки к v9 на natural JSON/English; raw64 teacher-forced low), т.е. простая замена
   v9→v10 не решает проблему.
Ограничение доказательства: мы не запускали оригинальный Krater на весах Uncensored (Krater
потребляет формат `.basalt`, у нас нет штатного конвертера GGUF→Basalt, и это не входило в
задачу), а Strata не загружала stock `.basalt` target. Поэтому это строгая совокупность
свидетельств (одинаковый drafter + валидированная математика + контраст целей), а не
формальный A/B одной и той же Strata на двух target. Для окончательного закрытия вопроса
потребовалось бы контролируемо загрузить оба target в один движок/одинаковый prompt set.

## 12. Подтверждённые причины, почему MTP в Strata медленнее T1

1. **Дорогая верификация T>1**: target_submit ~18.3 мс + wait ~1.1 мс за раунд против
   6.67 мс/токен у default T1; накладные draft/refresh лишь ~2.2 мс. Основные причины:
   non-direct MoE/router sync/spill путь, eager запуск многих kernel'ов без window graph,
   не используются лёгкие small-M direct пути для T2..6 при spill. Krater T2–T4 стоит
   ~10–14 мс, Strata T4 ~19.5–21.9 мс.
2. **Низкая реальная acceptance v9/v10 на Uncensored**: English d3 overall ~36 % /2.08
   tok/step, JSON d3 ~59 % /2.76; на T4 нужно >76 % accepted/offered (или ~86–87 %
   условной по позициям) только чтобы догнать off150; T2 невозможно обогнать даже при100 %.
3. **Strict parity режим намеренно замедляет T1** (отключает Q4 prep/GDP/producer AR,
   прямой MoE) ради равенства выходов: он показывает реальный +39 % English/+87 % JSON
   относительно parity off (~70 tok/s), но абсолютно всё равно ниже быстрого off150.
   Это не reason ускорять production MTP; это корректный контрольный baseline.
4. **Оракульная верхняя граница**: при идеальном drafter и реальном draft вычислении
   T4=180.8, T5=203.7, T6=221.1 > off150; T2=113.2 и T3=148.2 <off. То есть окупаемость
   возможна только на окнах ≥4 токенов при почти идеальной acceptance, и targeting T4–T6
   важнее, чем T2/T3.
5. **Suffix/adaptive policy Krater** на повторах даёт дополнительный большой выигрыш,
   но у Strata сейчас нет развитого online cost-based suffix/MTP селектора; простое
   увеличение fixed depth усугубляет стоимость без acceptance.

## 13. Что реализовано в Strata (инкрементально, fork)

- Ранее (до Krater-работы, уже в `fork/perf/nemochonk-phase`):
  - `8ba27dd5`: native MTP diagnostics, column-W2 short-prefill fix, plain MTP refresh,
    phase scratch sizing, probe CLI, CPU sampling test, initial docs.
  - `0c4df358`: durable MTP scratch presence, T1-consistent strict parity mode,
    verify_cap/durable condition, docs. Phase-resident scratch fixes сохранены.
- В этой итерации:
  - `4b251b50`: `STRATA_NC_MTP_ROUND_TIMING=1` — пер-раунд draft/submit/wait/rollback/round;
    oracle env `STRATA_NC_SPEC_ORACLE_FILE`, `STRATA_NC_SPEC_ORACLE_MODE=target_only|full`,
    `STRATA_NC_SPEC_ORACLE_ACCEPT_PCT`, `STRATA_NC_SPEC_ORACLE_SEED`; trace поле oracle;
    O1/O2/O3 без изменения default поведения.
  - `e63f0e6e`: `PHASE11_KRATER_PROGRESS.md`, `tools/phase11/parse_krater_draftlog.py`.
  - Этот отчёт и обновление документации/финальные коммиты — далее в той же ветке.
- Не сделано/не заявлено: production-ускорение native Strata от новых Krater-идей пока
  отсутствует; перенос multi-token GPU ring/direct_small потребовал бы существенно больше
  времени и строгой проверки parity; опасные полу-рабочие тогглы не возвращались.
- Проверки: сборка `strata-nemochonk-pr` успешна; oracle q100 O1/O2 выходы совпали с
  baseline SHA; финальный CTest после oracle-кода: **13/13 passed** (`ctest_after_oracle.log`,
  финальный повтор после всех GPU-прогонов, реальное время4.42 с). Q8/экспериментальные KV и
  frozen Phase10 reference не трогались.

## 14. До/после: таблицы скоростей

### Krater одна карта (наши измерения, контекст 131072, fixture weighted)

| режим | tok/s | к off |
|---|---:|---:|
| K0 MTP off | 104.96 | 1.00× |
| K1 встроенный MTP пака spec4 | 106.51 | 1.015× |
| K2 EAGLE-3 v9 spec4 suffix0 | 169.16 | 1.612× |
| K4 default EAGLE+suffix3 | 191.87 | 1.828× |

### Strata две карты, native default (BF16 KV, C spill40/stage10/ring1)

| workload | MTP off | EAGLE v9 d1 | d2 | d3 | adaptive |
|---|---:|---:|---:|---:|---:|
| English gen128 | 149.89 | 94.01 | 98.35 | 97.30 | 97.69 |
| JSON gen128 | 149.44 | 104.19 | 128.81 | 133.31 | 135.58 |

До оптимизаций прошлых фаз MTP был ещё медленнее; после phase-resident scratch исправлений
32K chunk8192 BF16 MTP off: spill64/stage16 помещается (dense1.76 + KV/scratch2.68 + EP18.93
GiB/GPU), transition194.891 мс, gen32 60.44 tok/s, accepted9/22=40.9 %,1.41 tok/step
(спилл46/stage16 OOM; MTP_BF16 off). Полный 8K–32K MTP бенч не запускался.

### Strata strict parity T1-consistent (не production скорость, контроль выхода)

| workload | off | d1 | d2 | d3 | adaptive | SHA выхода |
|---|---:|---:|---:|---:|---:|---|
| English gen128 | 70.09 | 93.79 | 97.95 | 96.65 | 97.45 | `fa168e7455eee4a5…` 673 B |
| JSON gen128 | 72.02 | 103.74 | 127.78 | 132.82 | 134.63 | `8d37640413a44465…` 550 B |

Все пять выходов каждого workload побайтно совпадают; raw64 strict off/MTP 84.60/83.63
(239 B SHA `d45d03daf117f84a…`), профиль A off/MTP100.79/96.77 (234 B `044d35ee052d9dec…`).
Относительный прирост к **parity off** +39 % English/+87 % JSON не перекрывает быстрый
default off150; выдавать его за абсолютное ускорение нельзя.

### Оракульные границы (диагностика, не реальные tok/s модели)

См. таблицу раздела 9: O2 full T2 113.19 / T3 148.21 / T4 180.79 / T5 203.74 / T6 221.09 tok/s при 100 % acceptance;
O1 target_only T4 203.30 / T6 258.17. O3 controlled — см. заполнение ниже.

## 15. Ограничения, что не проверено

- Оригинальный Krater запускался на одной карте; его опубликованные числа 160 tok/s на
  Windows/RX7900 с 64GB и наши Linux/125GB не обязаны совпадать; сравнивать нужно относительные
  режимы на одной машине. Оригинальный Krater на Uncensored не запускался; Strata на stock
  Basalt target не загружалась — вывод stock-vs-Uncensored основан на совокупности
  свидетельств, не на полном перекрёстном A/B.
- В оригинальном Krater при загрузке были предупреждения prompt path short 331–1026 MiB,
  379–384 эксперта/слой вне карты, prompt buffers/staging читаются в decode windows; это может
  влиять на prefill/read, но не на корректность и не на вывод о MTP decode. Наш основной
  decode-бенч не включает prompt prefill.
- Первые O1/O2 имели шум/выбросы из-за фоновой SHA/сборки/CTest; сомнительные точки (T2 O1,
  T3/T5 O2) перемерены чисто (`*_r2`), в отчёте финальные чистые значения. O3 — synthetic
  upper/lower bound, не реальная скорость на естественном тексте; acceptance контролируется
  детерминированной мутацией, а не обученным drafter.
- Не проверялись EOS/stop/context/HTTP boundaries для оракула и rollback tensor snapshot replay;
  ранее функциональный rollback depth5 English дал histogram accepted {0:19,1:21,2:7,3:6,4:3,5:1},
  57 раундов, total127 токенов, побайтно равен baseline; явного snapshot/replay нет.
- Полный MTP 8K–32K не прогнан; Q8 KV/новые KV не трогались; custom EAGLE training не
  запускался; stock→Strata conversion не делался.
- Оракульные env/CLI — диагностические, по умолчанию выключены; production default не
  изменялся; никаких параллельных production-сервисов не осталось (временные localhost
  серверы Krater для bench.py будут остановлены после измерений).

## 16. Оправдано ли обучение собственного EAGLE drafter?

На текущих данных — **не как первый шаг ради «ускорения MTP» и не для того, чтобы скрыть
дорогой verify**. Факты: (а) оригинальный v9 на родном stock Basalt уже даёт 65–99 % accept,
значит архитектура/веса v9 работоспособны; (б) на Uncensored тот же v9/v10 даёт низкую
натуральную acceptance, и именно это, а не математика drafter, главный ограничитель;
(в) даже при 100 % принятии (O2) T2/T3 не обгоняют быстрый off, а T4/T6 обгоняют умеренно
(180.8/221.1 против 149.9), т.е. обучение имеет смысл только если нацелено на очень высокую
acceptance на T4/T6 и сопровождается проверкой качества/выходов strict parity; (г) Krater
показывает, что adaptive/suffix policy и graph/small-batch verify дают большой выигрыш без
переобучения drafter, но у Strata verify T2–6 ещё дорогой.
Практичная рекомендация: сначала (1) провести контролируемый stock-vs-Uncensored тест на
одинаковом движке/prompt set, (2) доработать native verify T4/T6 (multi-token spill ring/
direct_small или fused window graph) и измерить break-even после этого, (3) если после этого
acceptance v9/v10 на Uncensored всё ещё <~80 % на T4 — обучить/дообучить EAGLE drafter именно
на Uncensored данных (с валидацией acceptance по позициям и сохранением strict parity
выходов); замена v9→v10 без обучения уже не помогает. Обучение drafter не заменяет
оптимизацию verify и не должно замедлять/ломать быстрый MTP-off.
