# Final private contracts: metric guards, forecast direction, Accuracy

Дата: 25.10.2026 (вечер). Ветка `feat/final-private-contracts`, база — потомок
`21bb76c5f77b394b7ba0dad5a7ce2077b4f8e376` (HEAD ветки на момент работы:
`df161f2`, содержит merge `dd45178` v11-fast). Исполнитель: агент
private-контрактов по PROMPT_2_COPILOT. Искусственные данные — только в
tests fixtures; живой API, новые зависимости и внешние данные не использовались;
requirements.txt не менялся.

## P1. Metric guards в двух местах — СДЕЛАНО

**До (фактическое поведение):** `tabular._worker` и `blending.
blend_published_experiments` подбирали per-class мультипликаторы оптимизацией
Macro F1 для ЛЮБОЙ label-метрики: legacy-калибровка, выбранная по Macro F1,
применялась и к Weighted F1 (и применялась бы к Accuracy). Для вероятностных
метрик путь уже был отключён (raw P), регрессия блок не достигал.

**После:** блок калибровки в обоих местах выполняется только при
`metric == "Macro F1"`:

- Macro F1 — нынешняя legacy-политика сохранена без изменений (мультипликаторы,
  а при `--postprocess-f1-bias` — f1_bias-политика, гейт тот же);
- Weighted F1 / Accuracy — plain argmax labels, калибровка не фитится;
- ROC-AUC / LogLoss — публикуются сырые вероятности (без изменений);
- regression — классификационная политика не вызывается (без изменений).

**Тесты (spy/contract, не только конечный CSV):**
- `tests/test_blending.py::MetricGuardBlendTests` — прямой spy на
  `calibration.optimize_class_multipliers`: Weighted F1 — 0 вызовов, ensemble
  публикует корректные argmax-метки; Macro F1 — вызов есть (политика жива).
- `tests/test_blending.py::MetricGuardWorkerTests::test_worker_applies_calibration_only_under_macro_f1`
  — worker исполняется в spawn-подпроцессе, родительский spy его не видит,
  поэтому контрактом служит собственная запись политики воркера
  `diagnostics["calibration"]`: Macro F1 → не None (политика отработала и дала
  строгий прирост на зашумлённом фикстурном балансе), Weighted F1 / Accuracy →
  None. Это проверка применённой политики, а не только финального CSV.
- `...::test_regression_never_calls_the_classification_policy` — регрессия:
  `diagnostics["calibration"] is None`.

**Правка общих файлов (согласованный небольшой guard):** `qwen_research/tabular.py`,
одно условие блока калибровки `_worker` (+`metric_name == "Macro F1"` и
расширенный комментарий). `blending.py` — файл владельца этой зоны.

## P2. Forecast R² — СДЕЛАНО (минимальный безопасный вариант)

**До:** `temporal_ensemble` сортировал кандидатов по возрастанию score, веса —
обратная ошибка, отрицательные оценки обрезались. Для R² (maximize) обе
операции неверны: модель с R²=0.6 обгоняла бы R²=0.9 и получала бы больший вес.

**После:** направление проверяется первым — для maximize-метрик схема целиком
отказывается с явной причиной, уже проверенный чемпион остаётся опубликованным,
ни один member не обучается. Reverse-sort сознательно НЕ делал: inverse-error
веса для R² также бессмысленны (1/R² не является осмысленной ошибкой; R²≤0
вообще даёт деление на неположительное).

**Тесты (`tests/test_temporal_ensemble.py::DirectionGuardTests`):**
- обязательный контрпример A(R²=0.9) vs B(R²=0.6): status=skipped, причина
  содержит «maximize», `runner.calls == []`, публикаций нет;
- RMSE-поведение не изменилось: та же улучшающая фикстура публикует ансамбль.

Полноценная поддержка maximize (преобразование качество→ошибка, проверка
положительных/нулевых/отрицательных R²) до дедлайна не реализована — это
записано как ограничение, а не сделано наспех.

## P3. Accuracy — СДЕЛАНО

Добавлена как полностью поддерживаемая основная метрика:

- registry: `register_metric("Accuracy", "classification", "maximize", _accuracy)`;
- parser: паттерн `\baccuracy\b`, при этом «balanced accuracy» остаётся
  неподдерживаемым (lookbehind) и падает явно — это другая метрика;
- task_type classification, direction maximize, label output
  (`requires_probabilities=False` → argmax-метки, output_format kind=label);
- scorer: закрытая форма проверена тестом (0.75 на фикстуре);
- E2E: `discover_task` принимает Accuracy как primary при соседних справочных
  Macro F1/Weighted F1 (`test_accuracy_is_primary_despite_supplementary_f1`);
  выбор модели и публикация — worker-тест с метрикой Accuracy (успешное
  обучение, метрика считается, сабмит валидируется контрактом label);
- отказ для действительно неизвестных метрик сохранён: тест заменён с
  «accuracy only» на «cohen kappa only» (`test_metrics.py`,
  `test_platform.py`); «balanced accuracy» тоже отказывает явно.

Группу гипотетических метрик не добавлял. Метрика не угадывается по типу
target — только из описания задачи.

## P4. single_model_kept — ПОЛИТИКА ПРОВЕРЕНА, НЕ МЕНЯЛАСЬ

Единая действующая политика сформулирована и зафиксирована тестами:
выбор одиночной модели происходит на development (фиксированные OOF-строки);
аудит-период используется ТОЛЬКО как гейт ансамбля и никогда не пересматривает
выбор одиночной модели. При `single_model_kept` на диске остаётся CSV
чемпиона development-стадии — он может быть хуже другого члена на аудите; это
известное и задокументированное следствие правила.

**Обязательный тест** (`ChampionPolicyTests.test_single_model_kept_preserves_
the_published_dev_champion`): на development A лучше B (A — опубликованный
чемпион), на следующем периоде B лучше A (RMSE 1 против 2), blend (веса 1/3, 2/3)
хуже B → проверен фактически опубликованный CSV: байт-в-байт прогноз A,
публикаций нет, status=single_model_kept. Статус не переименован.

Переход на «audit winner» — изменение политики качества, требующее временной
абляции; до дедлайна НЕ делал. Аудит, использованный для гейта ансамбля, не
называется независимым финальным тестом (см. ограничения).

При ошибке/таймауте публикации прежний валидный `submission.csv` сохраняется:
`test_publication_failure_keeps_previous_valid_submission` — публикация
ансамбля падает, файл остаётся байт-в-байт прежним; статус failed с причиной.

## P5. Пул forecast-моделей — ОЦЕНКА, РЕАЛИЗАЦИЯ ПЕРЕДАНА ИНТЕГРАТОРУ

Оценка стоимости (по коду `temporal_ensemble.py`, `tabular.forecast_member`,
`train.py`): сейчас схема обучает `MAX_MEMBERS=3` последовательных чемпионов
(`runner.forecast_member` — полный refit на development с записанными
iterations, ~десятки секунд на члена на наших данных). Расширение пула
runner-up'ами другой семьи требует:

1. передачи раннеров в `publications` (proposal/algorithm/parameters уже есть
   в artifacts/metadata, но сбор «top-K по development среди ВСЕХ успешных, а
   не только чемпионов» — новая логика в `train.py`, зоне интегратора);
2. полного full-history refit каждого финалиста — подстановка OOF-test
   усреднений моделей с разной длиной истории запрещена (смешивает неравные
   истории — тот же дефект, из-за которого legacy-бленд отключён в forecast);
3. учёта финальных refit в бюджете (каждый member уже таймаутится долей
   остатка; лимит финалистов нужен жёстче — предлагаю `MAX_FINALISTS=4`).

**Проект интерфейса для интегратора** (не реализовано):
`runner.forecast_member(publication, timeout_s)` уже принимает любую публикацию
с artifacts; нужен `train.py`: собрать `selection_ranked = all_succeeded_ranked_by_
development_score[:MAX_FINALISTS]` вместо `sequential_champions[:3]` и передать
в `blend_forecast_champions` (сигнатура не меняется). Ожидаемый runtime:
+1 refit на финалиста (≈ 40–90 с на наших задачах), гейт публикации ансамбля
не меняется (строгое улучшение на аудите против лучшего одиночного члена).
Новый «крупный режим тренера» не начинал — измеренного резерва времени до
дедлайна нет.

## P6. Редкие классы — РЕПРОДУЦИРОВАН, НЕ ИСПРАВЛЕН (сознательно)

Репродукция fixture-тестом: `test_platform.py::
test_rare_class_fails_loudly_before_baseline_and_fallback` — класс с 2 строками
останавливает `prepare_data` DataError'ом «Rare class has fewer than 3 rows»
до любого baseline-обучения и fallback-публикации; классы молча не удаляются.
Безопасное исправление (адаптивный сплит с сохранением редких примеров только
в fit, глобальный порядок классов, отключение невозможных OOF) требует
переделки разбиения и доказательства групповой изоляции — до дедлайнового
окна не делается: небезопасная переделка разбиения хуже известного ограничения.
Пункт остаётся ОТКРЫТЫМ.

## Проверки (фактически выполненные)

- Целевые файлы: `pytest tests/test_blending.py tests/test_temporal_ensemble.py
  tests/test_metrics.py tests/test_platform.py -q` → **60 passed, 23 subtests**
  (пиновое `.venv312`, Windows-хост; catboost/lightgbm пинов присутствуют).
- Полный сьют `pytest tests/ -q` — результат в REPORT-записи этой сессии.
- Покрытые контракты из чек-листа: RMSE/MAE/R2 (registry/direction, закрытые
  формы), Macro F1 / Weighted F1 / Accuracy (полный путь парсера, E2E discovery,
  worker, бленд), бинарные вероятности с positive class (существующие тесты
  не менялись), multiclass LogLoss с колонкой на класс (существующие),
  «balanced accuracy»/«cohen kappa» — явный отказ, timeout/ошибка публикации —
  сохранение прежнего submission.csv (новый тест).
- НЕ проверялось здесь (нет фикстур/времени): новые target/id names в
  приватных задачах покрываются существующими тестами discovery; отсутствие
  панели и недоступность API — существующими тестами платформы.

## Ограничения

1. Все новые ML-прогоны — синтетические fixtures; метрики фикстур не являются
   улучшением на настоящих задачах (правило AGENTS.md).
2. Гейт ансамбля на аудите: аудит уже расходован как selection-набор для
   решения о blend; он не независимый финальный тест (как и раньше).
3. P2 реализован минимально: maximize-метрики получают отказ схемы, а не
   корректный ансамбль; полноценная поддержка R²-ансамбля — будущая работа.
4. P5/P6 не реализованы (оценка/репродукция переданы выше).
5. Тесты запускались на Windows/`.venv312`; Linux-смоук этой ветки не
   выполнялся (зона интегратора).

## Пересекающиеся hunks общих файлов (для интегратора)

- `qwen_research/tabular.py`: единственная правка — условие блока калибровки в
  `_worker` (строки ~529–545: `+metric_name == "Macro F1"` в условии и
  комментарий). Гипотезы об остальных зонах файла не менялись.
- `train.py`, `platform_entry.py`, `build_solution.py` — НЕ тронуты.
- `postprocessing.py`, `panel_history.py`, `algorithms.py` — НЕ тронуты
  (вне зоны).

## Коммиты ветки

1. `guard: fit Macro F1 multipliers only under Macro F1 (P1)` — tabular.py,
   blending.py, test_blending.py (spy + worker контракты).
2. `guard: refuse forecast ensemble for maximize metrics (P2)` —
   temporal_ensemble.py, test_temporal_ensemble.py (направление).
3. `feat: Accuracy as a fully supported primary metric (P3)` — metrics.py,
   test_metrics.py, test_platform.py (частично пересекается с P1-тестами
   файла — см. commit diff).
4. `tests+docs: champion policy, rare-class repro, final private results
   (P4–P6)` — test_temporal_ensemble.py (политика чемпиона), test_platform.py
   (P6-репродукция), research/FINAL_PRIVATE_RESULTS.md, REPORT.md.
