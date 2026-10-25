# v14 — исполнение R1–R5, 25.10.2026

Задание ограничено регрессией. Новых платформенных скоров нет; отправляет владелец.

## Исходники и среда

- Remote feat/t30-research отсутствовала: git clone -b завершился ошибкой branch not found.
- Использован main 92e29a4 (полный SHA ниже), содержащий 4f756bb и two_stage.py; рабочая ветка feat/v14-regression.
- Фактический base SHA: `92e29a4822293bca66187f44011b7370bedab985`.
- Python 3.12.15, macOS ARM, 8 потоков; существующее пиновое окружение переиспользовано, новые зависимости не устанавливались.
- Версии: numpy 1.26.4, scipy 1.12.0, pandas 2.2.3, scikit-learn 1.5.2, catboost 1.2.8, lightgbm 4.6.0, xgboost 2.1.4, psutil 6.1.1.
- Для всех замеров seed=42; train=53308, test=22449; временной фактор обнаружен кодом. Оба семейства/варианта используют одинаковые строки.
- train.csv SHA256: `096dac951cf44fade5417ddd0465c41beee3009663dbea34e8d464a4d3c7f775`.
- Все этапы обучения выполнялись последовательно. Локальный libomp вне ZIP; Linux в этой сессии не проверялся.

## Исправления, необходимые для R1/R2

1. LOO: group code ошибочно использовался как индекс строки y. Теперь отдельно вычисляются позиция query в statistics pool и код её группы; own y, prior и EB variance исключают именно эту строку. Добавлен численный mutation-test для нескольких строк за пределами первой группы и неплотного пула.
2. Two-stage: рассчитанный l1_pool OOF затирался in-sample прогнозом полной L1-модели. Теперь cold fit rows используют сохранённый OOF; тест различает OOF и full-fit прогнозы. Это исправление не означает принятие two-stage в пресеты.

## R1 — post-LOO: legacy keys + smoothing=10 против точных ключей + LOO/EB

Контроль использует panel_key_policy=legacy_ablation, adaptive=False; обе стороны используют исправленное исключение собственного y. Это сравнение оператора панели, не сравнение с полным v8-пайплайном.

LightGBM: 2000/127/lr0.03; CatBoost: 2000/d8/lr0.05/l2=3. Early stopping — штатный _fit_any. Во всех вариантах одинаковый missing-count; без дополнительных legacy group/pair блоков.

| Семейство | Период | Вариант | RMSE | Итерации | Время, с |
|---|---:|---|---:|---:|---:|
| lightgbm | 4 | control | 47.337207 | 27 | 7.00 |
| lightgbm | 4 | loo_eb | 40.174526 | 88 | 8.86 |
| lightgbm | 5 | control | 47.570165 | 27 | 7.64 |
| lightgbm | 5 | loo_eb | 41.789299 | 82 | 8.88 |
| catboost | 4 | control | 50.932981 | 16 | 5.33 |
| catboost | 4 | loo_eb | 42.886498 | 49 | 5.61 |
| catboost | 5 | control | 50.590751 | 20 | 5.81 |
| catboost | 5 | loo_eb | 42.514609 | 57 | 6.52 |

Средние:
- lightgbm: 47.453686 → 40.981912; улучшение 6.471774 RMSE.
- catboost: 50.761866 → 42.700553; улучшение 8.061313 RMSE.

Гейт ≥0.5 в среднем у обоих семейств ПРОЙДЕН. Включён --panel-research-v2 в сборке v14. Это инженерный гейт на двух периодах/одном seed, не гарантия скрытого качества.

## R2 / R3 — отдельные A/B на тех же split ids

| Этап | Период | Вариант | RMSE | Итерации | Время, с |
|---|---:|---|---:|---:|---:|
| R2 | 4 | loo_eb | 40.174526 | 88 | 12.25 |
| R2 | 4 | two_stage | 35.391941 | 21 | 41.08 |
| R2 | 5 | loo_eb | 41.789299 | 82 | 13.54 |
| R2 | 5 | two_stage | 53.520396 | 2 | 91.62 |
| R3 | 4 | loo_eb | 40.174526 | 88 | 13.50 |
| R3 | 4 | capacity | 40.262976 | 108 | 21.45 |
| R3 | 5 | loo_eb | 41.789299 | 82 | 13.35 |
| R3 | 5 | capacity | 41.815721 | 83 | 19.22 |

- R2: улучшение на периоде4, сильное ухудшение на периоде5. Гейт ≥0.5 на ОБОИХ периодах не пройден: panel_two_stage НЕ включён.
- R3: 2000/127 против 3000/255. Оба периода хуже; среднее 40.981912 → 41.039348. Гейт ≥0.3 не пройден: ёмкость не повышена. R2 не прошёл, поэтому R3 измерен поверх R1-победителя без two-stage.
- Пресеты planner.py, blending.py, predict.py и классификационная политика не изменялись. Новых параметров поиска/LLM-зависимостей нет.

## Воспроизведение

```sh
PYTHONPATH=. .venv312/bin/python tools/bench_t30_temporal.py --phase R1
PYTHONPATH=. .venv312/bin/python tools/bench_t30_temporal.py --phase R2
PYTHONPATH=. .venv312/bin/python tools/bench_t30_temporal.py --phase R3
python build_solution.py --requirements requirements.txt --output dist/alfa-automl-v14.zip --panel-research-v2
# Из распакованного ZIP рядом с официальными CSV и task.md:
python solution.py task.md --seconds 480 --max-experiments 2
python -m pytest tests/ -q
```

У инструмента есть --data/--output/--seed/--threads; одна команда = один последовательный процесс. R2/R3 читают результаты R1 из того же output. На macOS runtime OpenMP должен быть доступен локально. Для smoke OPENAI_API_KEY/BASE_URL/MODEL удалены из окружения; RUN_LIVE_QWEN=0.

## R4 — точный ZIP и smoke

- SHA256: `227f28302a7eed6a8d53a07bcefa32a1ae99fb6d205b1593d5d96a39cfea8906`.
- Размер: 114072 байт; 28 корневых .py/requirements файлов, без папок и бинарников. Хеш каждого member проверен по manifest.
- Build defaults: 10740 с, максимум 20 экспериментов; forecast flag=true, активируется только по существующему статистическому триггеру. Smoke overrides: 480 с / 2 эксперимента.
- Smoke: exit 0, wall time 80.733 с; CSV 22449 строк, схема и id сохранены, target конечный.
- API usage: {"completion_tokens": 0, "prompt_tokens": 0, "requests": 0, "usage_responses": 0}.
- Development: baseline 44.504115 → CatBoost + существующие feature blocks 41.685926. Не смешивать это с operator-only R1-оценкой.
- Штатный forecast ensemble опубликован: audit selection RMSE 42.873967 против лучшего одиночного 45.976890; веса 0.502089/0.497911. Этот audit использован для решения о blend, это НЕ независимый новый test-score.
- Полный pytest tests/ -q: 277 passed, 5 skipped, 95 subtests passed, 80.83 с. Два предупреждения: в переиспользованном окружении нет dev pytest-timeout, поэтому параметры timeout/timeout_method из pytest.ini не активны. Новые зависимости ради этого не ставились.

## R5 — решение и остаток

- v14 готов как кандидат для владельца, отправка не выполнялась.
- Включено: исправленный LOO + forecast (--panel-research-v2). Выключено: panel_two_stage; не принято увеличение ёмкости 3000/255. Классификация без изменений.
- Не выполнены и не обещаются: новый leaderboard-score, 2750/top10, живой Qwen, трёхчасовой production прогон и Linux-parity для этой сборки. Эти проверки не подменяются локальными результатами.
- CSV/модели/официальные данные не добавляются в git. Агрегированные результаты и split/data hashes — research/v14_regression_evidence.json. Локальные подробные логи — work/R1.log, R2.log, R3.log, v14-pytest.log, v14-smoke.log.
- Отправлять именно dist/alfa-automl-v14.zip с указанным SHA; MANIFEST — dist/alfa-automl-v14.manifest.json.
