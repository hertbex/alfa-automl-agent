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

## Блокировки

(пока нет)
