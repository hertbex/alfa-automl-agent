# Новое: метрики и профайлер

Поддержка MAE/R2/Weighted F1/ROC-AUC/LogLoss, вероятностных CSV,
словаря признаков и краткого отчёта запуска: [METRICS_AND_PROFILER.md](METRICS_AND_PROFILER.md).

# alfa-automl-agent · Qwen + CatBoost

Локальный цикл уже работает: настоящий Qwen3.8-27B предлагает гипотезы,
CatBoost обучается с нуля, реальные метрики возвращаются модели, лучшие прогнозы
и обученная модель сохраняются. Подставных ответов и метрик в запуске нет.

**Состояние проекта: [DONE.md](DONE.md). План команды: [TASKS.md](TASKS.md).**

**Начать с [LOCAL_RUN.md](LOCAL_RUN.md)** — запуск обучения и сохранённой модели.
[API.md](API.md) — подключение предоставленного прокси.

Проверено на настоящих открытых данных из кейса: регрессия и классификация.
Результаты и границы проверки: [VALIDATION.md](VALIDATION.md).
Добавлены платформенный вход `solution.py task.md`, сборщик плоского ZIP
и `build_submission.sh` для исходного архива без .git, кэшей и локальных
логов. Порядок сборки и ограничения: [PLATFORM.md](PLATFORM.md).
Агент обучает не только CatBoost: зарегистрированы lightgbm, xgboost,
hist_gradient_boosting, random_forest, linear и mlp_torch со строгими
контрактами параметров; Qwen выбирает семейство по реальным диагностикам.
Метрика (RMSE, MAE, R2, Macro F1, Weighted F1, ROC-AUC, LogLoss) определяется
из task.md через единый реестр qwen_research/metrics.py; фолды фиксируются
один раз, лучшие эксперименты сохраняют OOF-предсказания для блендинга.
Успешную оценку Boosters подтверждаем отдельно от локальных метрик.

- [ROLE4.md](ROLE4.md) — контракты для интеграции с командой.
- [DASHBOARD.md](DASHBOARD.md) — просмотр журнала фактического запуска.
- [REPORT.md](REPORT.md) — история сессий.
- [SUBMISSION.md](SUBMISSION.md), [PREFLIGHT.md](PREFLIGHT.md) — ранее созданные проверки CSV.

Изолированные фикстуры находятся только в tests/. Их успех не считается
подтверждением API или качества обучения.

## Начать работу после клонирования GitHub

```bash
git clone https://github.com/n1kktar/alfa-automl-agent.git
cd alfa-automl-agent
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.local.txt
```

Задайте OPENAI_API_KEY и OPENAI_BASE_URL в своём окружении по [API.md](API.md).
Ключа в репозитории нет. Скачайте официальные train/test/sample по
[DATA_SOURCES.md](DATA_SOURCES.md) в work/data/regression или work/data/classification.

```bash
python run_local.py train --data work/data/regression --target site_eui \
  --task-type regression --seconds 1800 --max-experiments 10 --threads 8
```

В GitHub qwen_research, tests и requirements.local.txt лежат в корне репозитория.
Локальные пути предыдущей машины в историческом отчёте не требуется создавать.
Обученные бинарные модели и исходные CSV остаются локальными артефактами;
каждый участник может воспроизвести обучение. Сдача на платформу отдельно.
