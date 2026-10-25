# NIGHT_LOG_B — ночь 25.10.2026, агент B

Worktree: ../LLM-night-B, ветка feat/night-b (base origin/main = 9b1553c).
Задачи: B1 (T26 predict для feature-моделей), B3 (T18 mas_graph за флагом),
B4 (скрипты entity-matching, вердикт В3), B2 (паритет-контейнер v10env-b).

## Хронология

- 00:xx — setup: worktree создан, origin/main проверен (9b1553c).

## B3 (T18) — mas_graph за opt-in флагом ORCHESTRATOR=graph — ВЫПОЛНЕНО

- train.py: env `ORCHESTRATOR=graph` включает `mas_graph.run_research` вместо
  ResearchController. Тот же planner (CurriculumPlanner), runner, accept-хук;
  summary собирается в ResearchSummary через wrapper, фиксирующий best_spec/
  best_result при публикации.
- Известное отличие от контроллера: у графа нет хука on_baseline_failed,
  поэтому константный fallback публикуется после прогона (train.py и так
  публикует fallback при отсутствии чемпиона); controller дополнительно
  публикует его сразу при неудачном baseline (краш-устойчивость внутри прогона).
  Задокументировано в паритет-тесте.
- tests/test_orchestrator_parity.py: 3 сценария (happy path, гейт улучшения,
  repair после неудачного baseline) — последовательность событий журнала,
  чемпион и reason совпадают с контроллером; в repair-сценарии единственное
  отличие — событие baseline_fallback_published.
- Проверено локально: py_compile train/predict/tabular OK;
  pytest tests/test_mas_graph.py tests/test_orchestrator_parity.py =
  17 passed, 3 skipped (локальное окружение, stdlib-only тесты).

## B4 (В3) — fuzzy entity-matching скрипт — ВЫПОЛНЕНО (скрипт), замер на реальных CSV отложен

- tools/entity_match_fuzzy.py: квантиль-бакеты floor_area (пул train+test) +
  окно year_built ±w + точные категорие-колонки; юнион-поиск с граничным
  проходом по соседним ячейкам (квантильный край/край окна не режет сущность).
  Допуск по площади = медианный шаг между соседними различающимися значениями
  (один шаг перемера), по году = окно. Только измерения: distinct ключи
  до/после, merges, строки в смешанных кластерах, panel-signature score;
  без таргета, без обучения, детерминированно. Ядро (qwen_research) не тронуто.
- tests/test_entity_match.py: 2 passed локально (синтетика 180 строк: 60
  exact-ключей → 30 fuzzy; детерминизм двух прогонов).
- Отловленные при тестировании ловушки: _key_column_values неприменим к
  строковым колонкам (NaN), pd.cut без include_lowest теряет минимум,
  ширина квантильного бакета как допуск слипает редкие соседние кластеры —
  заменён на медианный шаг.
- ВЕРДИКТ В3: instrumentation готова; измеримый вердикт (соотношение
  panel-signature exact vs fuzzy и объём merges на реальных данных) —
  после запуска на официальных CSV, которых на этой машине нет. Блокер
  известен из HANDOFF (официальные CSV отсутствуют локально).

## B1 (T26) — block-aware predict: feature-pipeline в бандле + roundtrip — ВЫПОЛНЕНО

- tabular.py: при сохранении чемпиона с feature_blocks пишется
  feature-pipeline.json (блоки, data_directory, таргет/тип/seed,
  exclude_features, panel_research_v2, forecast_period_column,
  panel_key_policy, oof_folds и ТОЧНЫЙ пул статистики сохранённого рефита);
  в model-metadata.json добавлен ключ feature_pipeline.
- predict.py: _load_feature_pipeline + _rebuild_block_features —
  воспроизводит генерацию признаков для новых строк через load_frames +
  build_feature_frame с сохранённым пулом; расхождение колонок = громкий
  DataError. CLI: --data-dir для переопределения каталога данных.
- tests/test_predict_blockaware.py (4): catboost-roundtrip (прогнозы
  predict_saved == candidate.csv побитово на том же test.csv),
  hist_gradient_boosting-roundtrip (joblib-путь), отсутствие
  feature-pipeline.json -> DataError, недоступный data dir -> DataError с
  подсказкой --data-dir.
- Ограничение (честно): жадный поиск панельного ключа имеет wall-clock
  бюджет 30 c (_PANEL_GREEDY_TIME_S) — на очень больших данных теоретически
  возможен недетерминизм между обучением и predict; на тестовых и средних
  данных воспроизведение точное. Персистентность решений жадного поиска —
  кандидат в следующий шаг.
- Полный прогон в контейнере v10env-b (пины §0): 237 passed, 2 skipped,
  95 subtests + test_mas_graph 14 passed/3 skipped. Регрессий нет.

## B2 — окружение v10env-b — обрезанный набор §0 ВСТАЛ, полный (torch/autogluon) отложен

- Прямой pip install больших колёс в контейнере падает по сети
  (ReadTimeoutError files.pythonhosted.org; первый фоновый запуск погиб при
  распаковке, dry-run тоже словил таймаут) — воспроизведён рецепт §0.
- Рабочий рецепт: cross-platform resolve на хосте (pip install --dry-run
  --report с --platform manylinux_2_17/2_28/2014 --python-version 3.12
  --only-binary=:all:) -> curl на хосте (77 колёс, 553 MB) -> docker cp ->
  pip install --no-index --find-links /wheels. Плюс apt-get libgomp1
  (python:3.12-slim его не несёт; известная тема openmp.py).
- Стек проверен импортом: numpy 1.26.4 / scipy 1.12.0 / pandas 2.2.3 /
  sklearn 1.5.2 / catboost 1.2.8 / lightgbm 4.6.0 / xgboost 2.1.4 / optuna /
  openai / psutil / pytest. mlp_torch-импорт проверю при попытке torch.
- torch/autogluon/lightautoml НЕ ставлены: 2+ GB колёса по текущей сети;
  попытка после основных задач либо честный блокер в лог.

## Инцидент: удаление feat/night-b с remote

Ветка была запушена (3a3d95f), затем исчезла с remote (обнаружено при пуше
e4f331b: "couldn't find remote ref"). main не тронут; feat/night-C и
feat/night-D существуют. Ветка пересоздана теми же тремя коммитами
(3a3d95f..e4f331b, push без force — remote ref отсутствовал).
Для агента A: C/D тоже правят qwen_research/tabular.py (two-stage),
у меня — только блок сериализации чемпиона (feature-pipeline.json) и импорт
Joblib/метаданных; конфликтные зоны при интеграции: конец _worker.

## B2 — окружение v10env-b — ВЫПОЛНЕНО (с одним задокументированным отклонением)

- Прямой pip install больших колёс в контейнере падает по сети
  (ReadTimeoutError files.pythonhosted.org; фоновый запуск погиб при
  распаковке, dry-run тоже ловит таймаут) — воспроизведён рецепт §0.
- Рабочий рецепт: cross-platform resolve на хосте (pip install --dry-run
  --report с --platform manylinux_2_17/2_28/2014 --python-version 3.12
  --only-binary=:all:) -> curl на хосте (86 колёс, ~1.6 GB) -> docker cp ->
  pip install --no-index --find-links /wheels. Плюс apt-get libgomp1.
- Стек: numpy 1.26.4 / scipy 1.12.0 / pandas 2.2.3 / sklearn 1.5.2 /
  catboost 1.2.8 / lightgbm 4.6.0 / xgboost 2.1.4 (+ nvidia-nccl-cu12 2.32.3,
  пришедший зависимостью xgboost) / optuna / openai / psutil / statsmodels /
  category-encoders / feature-engine / imbalanced-learn.
- torch 2.5.1: pypi-CUDA сборка требует nvidia-библиотеки при самом импорте
  (libcudart). Для CPU-контейнера поставлена официальная torch 2.5.1+cpu
  (download.pytorch.org/whl/cpu, 167 MB) — ОТКЛОНЕНИЕ ОТ ПИНА ПО СБОРКЕ,
  версия совпадает. Для точного паритета с платформой (CUDA-сборка) список
  из 13 nvidia/triton колёс резолвится тем же рецептом (~2.4 GB) — оставлено
  на утро, ссылки воспроизводимы командой из журнала.
- Проверено: import torch + CPU-операции; mlp_torch зарегистрирован в
  available_algorithms(); РЕАЛЬНОЕ ОБУЧЕНИЕ mlp_torch — тест
  test_mlp_torch проходит (14/14 test_algorithms.py).
- autogluon/lightautoml НЕ установлены: lightautoml тянет json2html
  (не резолвится под cross-platform constraint), стек autogluon ~10 пакетов;
  в curriculum v2 пресеты не используют. Не блокирует T26/T18/бенчи.
- Финальный полный прогон в контейнере: 252 passed, 4 skipped,
  96 subtests (с torch активных тестов больше, чем в обрезанном окружении).

## Блокировки

(пока нет)
