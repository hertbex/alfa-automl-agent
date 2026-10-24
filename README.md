> T30 (24.10): проверенные результаты и кандидат за флагом — [T30_RESULTS.md](T30_RESULTS.md).
> Бинарный libgomp не переносится платформой; новые ZIP содержат только .py и requirements.txt.
> Старые утверждения о переносе libgomp ниже относятся к исторической v10, не к кандидату T30.

# alfa-automl-agent · мультиагентный AutoML для платформы Альфа-Банка

Локальный цикл: Qwen3.8-27B (через прокси организаторов) предлагает гипотезы,
7 семейств моделей (catboost, lightgbm, xgboost, hist_gradient_boosting,
random_forest, linear, mlp_torch) обучаются с нуля на фиксированных фолдах,
лучшие эксперименты блендируются на OOF, победитель публикуется как
`submission.csv`. Подставных ответов и метрик нет.

**Скор-лестница сабмитов:** v3 761.9 → v4 1490.5 → v8 2004.8 → v9/v10 (см.
REPORT.md, сессии 019-024).

## Живые документы

| Док | Что внутри |
|---|---|
| [LOCAL_RUN.md](LOCAL_RUN.md) | Запуск обучения и predict локально |
| [PLATFORM.md](PLATFORM.md) | Платформенный вход, сборка ZIP, окружение (паритет доказан) |
| [TASKS.md](TASKS.md) | Активные задачи, ожидания по скорам, анти-паттерны |
| [ANALYSIS.md](ANALYSIS.md) | Восстановленная формула скора платформы |
| [REPORT.md](REPORT.md) | История сессий с замерами (главный журнал) |

Исторические доки этапов (API, VALIDATION, SUBMISSION, PREFLIGHT,
DASHBOARD, OFFLINE, METRICS_AND_PROFILER, DATA_SOURCES, обзоры ревью и
хендоффов) — в [archive/](archive/); меняйте ссылки при возврате к ним.

## Быстрый старт после клонирования

```bash
git clone https://github.com/n1kktar/alfa-automl-agent.git
cd alfa-automl-agent
python3.12 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt   # пины = платформенное окружение
```

Задайте `OPENAI_API_KEY` и `OPENAI_BASE_URL` (прокси кейса; контракт — в
[archive/API.md](archive/API.md)). Ключа в репозитории нет. Официальные
train/test/sample скачайте по [archive/DATA_SOURCES.md](archive/DATA_SOURCES.md)
в `work/data/{regression,classification}`.

```bash
python run_local.py train --data work/data/regression --target site_eui \
  --task-type regression --seconds 1800 --max-experiments 10 --threads 8
```

Важное: локальные бенчи качества — только в пиновом окружении
(`requirements.txt`, Python 3.12); непиновые сборки библиотек дают регрессию
на 2-3 RMSE хуже платформенной (доказано Docker-валидацией, PLATFORM.md).
Для минимальных образов lightgbm/xgboost нужен libgomp — он лежит в
`assets/` и подгружается автоматически из ZIP.

## Правила команды

Распределение ролей, ветки `feat/tNN-*`, ревью перед слиянием, бюджет API —
в [TASKS.md](TASKS.md). Изолированные фикстуры — только в tests/; их успех
не считается подтверждением качества. Отчёт каждой сессии — в REPORT.md.
