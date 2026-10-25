# ТЗ: код-ревью и мердж ночных веток (сессия 030) → main

**Для:** GitHub Copilot coding agent
**Репозиторий:** https://github.com/n1kktar/alfa-automl-agent
**База:** `origin/main` @ `9b1553c` («feat(ml): hierarchical EB panel + exact keys + temporal lags»)
**Дата:** 25.10.2026, утро. Составлено по отчётам агентов A/B/C/D и фактической проверке git (merge-tree, ancestry, diffstat).

---

## 0. Контекст

Ночью 24→25.10 четыре агента работали параллельно в отдельных ветках. Задача — провалидировать код-ревью каждую фичу, смёржить все ночные ветки в main одним интеграционным PR и прогнать приёмочные гейты. **Мердж не должен менять дефолтное поведение платформы**: все новые ML-опции — строго opt-in, пресеты не трогаем (все ночные вердикты по включению в пресеты — отрицательные, см. §5).

Жёсткое правило проекта (AGENTS.md): никакого «продуктового демо», заранее заданных ответов и fallback-подстановок. Всё, что не измерено — не включается.

## 1. Входное состояние (проверено git-командами, доверяй но проверяй)

| Ветка | Tip | Содержимое | Статус относительно main |
|---|---|---|---|
| `feat/night-D` | `de48633` | D: robust loss (D4), стабилизация тестов (D2), HANDOFF/ANALYSIS (D3), curriculum за флагом (D1); **плюс merge C two-stage (6b5e4a7) и merge B T18+V3+T26 (48dbcbc)** | 13 коммитов, база = main. 23 файла, +2457/−61 |
| `feat/night-C` | `e0887f8` | C: two_stage (panel/classification), вердикты C1–C4 | Код уже в night-D; в D не хватает **3 docs-коммитов** (NIGHT_LOG_C.md, REPORT.md сессия 030 C) |
| `feat/night-b` | `ba14348` | B: T18 ORCHESTRATOR=graph, T26 predict-bundle, V3 entity-match | Код уже в night-D (48dbcbc); в D не хватает **1 docs-коммита** (ba14348, NIGHT_LOG_B.md +28) |
| `feat/residual-prior` (агент A) | `7a81596` | A: opt-in residual_prior (L1→L2 панельный prior), REPORT сессии 030 A | 2 коммита, база = main. Конфликтует с night-D: `algorithms.py`, `tabular.py` (+ `REPORT.md`, если C уже влит) |
| `feat/t30-research`, `feat/t30-panel-fixes` | — | T30 | **Уже в main** (t30-research — предок main; t30-panel-fixes переapplication'ом — diff показывает только добор контента в main). Мерджить нечего; после закрытия PR ветки можно удалить |

Проверено через `git merge-tree --write-tree`:
- `night-D + night-C` — **чисто** (дельта только docs).
- `night-D + night-b` — **чисто** (дельта только docs).
- `night-D + residual-prior` — **конфликты**: `qwen_research/algorithms.py`, `qwen_research/tabular.py`; `qwen_research/features.py` автомёржится.
- После влития C (docs) финальный мердж A даёт **3 конфликта**: `REPORT.md`, `algorithms.py`, `tabular.py`.

Внимание: локальная ветка `feat/night-b` на общей машине отстаёт (3a3d95f) — использовать только `origin/feat/night-b`.

## 2. Порядок работы

1. **Работать в отдельном worktree** (`git worktree add`), не в общей папке — ночной инцидент: чужой `git stash` унёс некоммитные правки (восстановлено, см. отчёт A).
2. Создать интеграционную ветку: `git switch -c merge/night-030 origin/main`.
3. `git merge origin/feat/night-D` — ожидаемо чисто (main — база D).
4. `git merge origin/feat/night-C` — docs-дельта, чисто.
5. `git merge origin/feat/night-b` — docs-дельта, чисто.
6. `git merge origin/feat/residual-prior` — разрешить конфликты по правилам §3.
7. Прогнать гейты §4, открыть PR `merge/night-030` → `main`. **Merge commit, без squash** — сохранить авторство и пошаговую историю веток.

Запреты: без force-push (ночью кто-то удалил `feat/night-b` на remote — ветка пересоздана); не удалять исходные ветки до подтверждения владельца; не коммитить в `dist/` (в git уже лежит только `dist/alfa-automl-v9.zip`; v10/v11 ZIP — сборочные артефакты слотов, живут вне git).

## 3. Разрешение конфликтов A × D (единственное нетривиальное место)

Контекст: обе стороны правят один реестр опций (`algorithms.py`) и воркер тренера (`tabular.py`). D добавил `robust_loss/robust_delta/quantile_alpha` + `panel_two_stage`/`classification_two_stage`; A добавил `residual_prior` (тренер вычитает из таргета fold-excluded EB-prior `entity__oof_target_mean`, прибавляет обратно в predict; маркер передаётся через `x.attrs["panel_prior_column"]` из `features.py`).

### 3.1 `qwen_research/algorithms.py` — объединение (union), ничего не удалять
- `_OPTIONS`: оставить записи D (`robust_loss`, `robust_delta`, `quantile_alpha`, `panel_two_stage`, `classification_two_stage`) **и** добавить запись A `"residual_prior": {"task_types": ("regression",), "type": _BOOL}`.
- `GENERIC_OPTIONS`: объединить — `(..., "target_winsor_q", "panel_two_stage", "classification_two_stage", "residual_prior")`.
- `FAMILIES[*]["options"]`: у каждого семейства сохранить его robust-опции D; `residual_prior` — generic-опция (работает с любым семейством), в `options` семейств не дублируется (по образцу `feature_blocks`/`target_winsor_q`).

### 3.2 `qwen_research/tabular.py` — вживить residual_mode в структуру D
Основа — версия D (там two_stage-блок, мутация `labels` через f0, pop-дисциплина robust-ключей до конструкторов). Поверх:
- Сохранить блок A: `residual_mode` (regression + `parameters.get("residual_prior")` + `prior_column` из `x.attrs`), `parameters.pop("residual_prior", None)`, вычитание prior из таргета для fit/refit, `residual_info = {"prior_column": ...}`.
- Прибавление prior обратно обязано остаться на **всех** путях предсказания A: валидационный predict, full-refit test-prediction, и метаданные эксперимента `"residual_prior": residual_info`.
- **Политика совместных опций** (добавить гварды по образцу существующего `DataError` для `panel_two_stage` + target-transforms):
  - `residual_prior` + `panel_two_stage` → **запретить** (оба вычитают один и тот же панельный prior — двойное вычитание);
  - `residual_prior` + `log_target`/`target_winsor_q` → порядок применения должен быть явным и покрыт тестом (у A winsor применяется до вычитания prior — сохранить как есть и зафиксировать тестом);
  - `residual_prior` + `robust_loss` — допустимо (независимые механизмы), добавить smoke-тест на композицию.
- Добавить тест-гвард: без `feature_blocks`/`panel_prior_column` флаг `residual_prior` — no-op с честной записью в метаданные (не тихое «улучшение»).

### 3.3 `qwen_research/predict.py` (B T26) × residual_prior — точка интеграции, проверь руками
`predict.py` воспроизводит признаковую матрицу для новых строк из `feature-pipeline.json`. Для моделей, обученных с `residual_prior`, predict-путь должен воспроизвести колонку `entity__oof_target_mean` из бандла и прибавить её к прогнозу. Если в бандле этой колонки/метки нет — это честное ограничение: задокументировать в PR и (вариант дешевле) кидать понятную ошибку для residual-моделей в block-aware predict. Не оставлять молча неправильный прогноз. Покрыть тестом хотя бы один путь.

### 3.4 `REPORT.md` — сохранить обе записи сессии 030
A и C дописали свои записи «Сессия 030» в один и тот же контекст. Разрешение: **обе записи подряд** (хронологически), ни одну не удалять, дубли заголовков не схлопывать.

## 4. Приёмочные гейты (обязательные, логи приложить в PR)

1. **Полный тест-суит в пиновом окружении** (py3.13-контейнер с пинами; py3.12/.venv312 — вторая точка). Базлайн D: **278 passed / 2 skipped / 95 subtests, ~687 s**. После мерджа: не хуже базлайна (нет новых failed/skipped; новые тесты из A-ветки добавить). Условия прогона: рестарт контейнера между прогонами (spawn-воркер lightgbm переживает таймаут эксперимента и держит CPU) и машина без параллельной нагрузки (ночные замеры под контеншном невоспроизводимы).
2. **Бит-экзакт гард среды**: e000 (regression) = `46.361132182435476`; классификация e001 = `0.6745211`. Совпадение до последнего знака, до и после мерджа.
3. **Инвариант «пресеты не меняются»**: `git diff origin/main...merge/night-030 -- qwen_research/planner.py qwen_research/train.py` содержит только D-изменения curriculum-за-флагом; curriculum **выключен по умолчанию** (`--curriculum` / `AUTOML_CURRICULUM=off`), гард-тест запрета ретрейна повторного пресета на месте; `robust_loss`, `two_stage`, `residual_prior`, v2 `feature_blocks` — нигде не включены по умолчанию.
4. **Гварды v2-панели**: коммит 59b84d5 (гибрид требует v2-панель; bench-mode regression_bayes) выжил после мерджа; v2-блоки не активируются на дефолтном сплите (у C зафиксирован минус −3.4 RMSE на дефолте — включение только в forecast-режиме).
5. **pytest.ini**: таймаут 900 c + `pytest-timeout` в `requirements.local.txt` — связка согласована, инструкции запуска (README/HANDOFF) упоминают dev-зависимость.
6. Смоук пинового бенча после мерджа (по желанию, если машина свободна): e000/e001/e002 и blend OOF в пределах шумов от 46.3611 / 37.5022 / 36.8268 / 35.645.

## 5. Чек-лист код-ревью по фичам

Правило чтения: «вердикт» — результат ночных измерений, его не пересматривать ревью; ревью проверяет корректность кода, гварды и отсутствие утечки опций в дефолт.

| # | Фича (ветка-автор) | Файлы | На что смотреть при ревью | Ночной вердикт |
|---|---|---|---|---|
| 1 | T26 block-aware predict (B) | `tabular.py`, `predict.py`, `tests/test_predict_blockaware.py` | `feature-pipeline.json` рядом с моделью (блоки + точный пул статистик рефита + oof_folds); roundtrip побитово равен candidate.csv; caveat: жадный панельный ключ имеет wall-clock бюджет 30 с — недетерминизм на огромных данных должен быть зафиксирован в логе, а не молчать | Готово, протестировано |
| 2 | T18 ORCHESTRATOR=graph (B) | `mas_graph`-адаптер, `tests/test_orchestrator_parity.py` | opt-in; паритет 3 сценариев с контроллером; задокументированное отличие (fallback публикуется после, а не в середине) | Готово |
| 3 | V3 entity-match fuzzy (B) | `tools/entity_match_fuzzy.py`, `tests/test_entity_match.py` | Только измерительный инструмент: не должен импортироваться из ядра `qwen_research`; union-find + квантиль-бакеты + окно года | Инструмент готов, замер на официальных CSV отложен (данных нет на машине) |
| 4 | two-stage (C) | `qwen_research/two_stage.py` (новый, 454 строки), `tabular.py`, `tests/test_two_stage.py`, `tools/bench_two_stage.py` | Гард «гибрид требует v2-панель»; честная валидация (inner-fold); гварды несовместимых комбинаций с target-transforms | C1 бит-экзакт гард пройден; C2 смешанный (±1 RMSE); C3 минус (−1.74 п.п. F1) — **в пресеты не включать** |
| 5 | robust loss (D4) | `algorithms.py`, `tabular.py`, `tests/test_algorithms.py` | pop-дисциплина: опции никогда не доходят до конструкторов catboost/lgbm/xgb; refit и OOF сохраняют `loss_function`/objective; только regression | C4: huber минус, quantile α=0.5 +0.37 невоспроизводимо по фолдам — **в пресеты не включать** |
| 6 | Стабилизация тестов (D2) | `features.py`, tests, `pytest.ini`, `requirements.local.txt` | pandas-3 copy-on-write записи; тест больше не копирует `.venv312`; per-test timeout 900 c выше самого тяжёлого легитимного чейна (3×240 c); WinError 32 tempdir-рейс | 250→273 passed, 896→600 c; финал 278/2/95 |
| 7 | Curriculum за флагом (D1) | `planner.py`, `train.py`, `tests/test_planner_curriculum.py` | Дефолт = платформа не меняется; гвард-тесты, включая запрет ретрейна повторного пресета | Готово |
| 8 | residual_prior (A, этап D) | `algorithms.py`, `features.py`, `tabular.py` | См. §3.2–3.3: честность валидации (fold-excluded prior), add-back на всех predict-путях, гварды комбинаций, интеграция с predict-bundle | e001 37.5512 vs 37.5022 без residual (+0.05 RMSE) — **минус, в пресеты не идёт**; опция остаётся как универсальный оператор |
| 9 | Этап C lightgbm-классификация (A) | пресеты | **Нечего ревьюить — не реализовано в ветках.** Зафиксировано: пресет 10×2500 деревьев не влезает в кап 900 с (721/655 с); 300 деревьев×10 классов = 35 с → 2500 ~293 с только трейн; на Windows 139 с. Перемер на спокойной машине — утренняя задача человека, не Copilot | Не измерен, в пресеты не включён |

Дополнительно проверить: `HANDOFF_NIGHT.md`, `ANALYSIS.md` §9, `NIGHT_LOG_{B,C}.md` — согласованность заявленных чисел с тестами; в PR приложить таблицу ревью с пометками «ок/замечание».

## 6. Операционные правила

- Не форсить, не ребейзить опубликованные ветки; PR — merge commit.
- По правилам проекта после сессии мерджа — запись в `REPORT.md` (кто делал, что проверено фактически, что осталось непроверенным).
- На общей машине есть незакоммиченный `NIGHT_LOG_D.md` (финальный лог D, 278 passed / 2 skipped / 95 subtests, 687 c) — перед закрытием PR убедиться, что он закоммичен в `feat/night-D` (или перенесён в PR), иначе логи сертификации потеряются.
- Отделять проверенное поведение от предположений: все «не измерено/отложено» — явно в PR.

## 7. Ожидаемые результаты

1. PR `merge/night-030` → `main`: все 4 ветки влиты, конфликты A×D разрешены по §3, история merge-commit'ами сохранена.
2. Заполненный чек-лист §5 в описании PR + логи гейтов §4 (полный суит, бит-экзакт гард, диффы инвариантов пресетов).
3. Запись в `REPORT.md` о сессии мерджа.
4. Явный список непроверенного (перемер этапа C, замеры v10/v11, entity-match на официальных CSV).

## 8. НЕ для Copilot (утренние задачи человека — не выполнять в этом PR)

- Загрузка слотов: v10 (`dist/alfa-automl-v10.zip`, SHA c0871eb2…a495), при.score ≥ 2050 — v11 (`dist/alfa-automl-v11.zip`, SHA 23b3559c…c0e0). Прогноз v11: 2020–2160.
- Перемер этапа C (lightgbm-классификация) на спокойной машине.
- Отзыв Gmail app password, использовавшегося в ночных сессиях.
- Решение по слоту 3 (после скоров v10/v11).
