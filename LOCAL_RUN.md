# Локальное обучение и проверка

Команды ниже выполняются из корня рабочего каталога, где лежит `run_local.py`.
Окружение `.venv` (py3.13) удалено при чистке 25.10 для экономии места — при
необходимости пересоздайте установкой из README.md; критичные для качества
бенчи всегда гоняются только в `.venv312` (пины платформы). Для нового клона
выполните установку из README.md; локальные work/data и прошлые модели
автоматически не появляются. В `work/data/regression/` и `work/data/classification/`
скачаны настоящие открытые датасеты по ссылкам из PDF кейса. Источники и SHA256
записаны в `work/official/data-provenance.json`. Датасеты не включаются в исходники.

## Алгоритмы обучения

Агент больше не привязан к CatBoost. Зарегистрированные семейства
(`qwen_research/algorithms.py`), все обучаются с нуля:

| Семейство | Библиотека | Особенности |
|---|---|---|
| catboost | catboost | нативные категории, зарезервированный baseline |
| lightgbm | lightgbm | category-dtype, early stopping на development |
| xgboost | xgboost | enable_categorical, числовое кодирование меток |
| hist_gradient_boosting | scikit-learn | NaN без импутации, без внешних зависимостей |
| random_forest | scikit-learn | импутация медианами fit-строк |
| linear | scikit-learn | one-hot (min_frequency=25) + стандартизация; Ridge/LogisticRegression |
| mlp_torch | torch | MLP с dropout, AdamW, ручной early stopping по valid-loss |

Список для Qwen формируется по фактическому импорту библиотеки: если импорт
падает (например, LightGBM без libomp на macOS), семейство не предлагается.
Каждое семейство имеет свой строгий контракт параметров (обязательные ключи,
границы, опции) — схема передаётся Qwen в `constraints.algorithm_schemas`.
Сравнение всех семейств идёт на одном и том же development split той же
метрикой; общие трансформации `add_missing_count`/`log_target` доступны всем,
`class_weighting` — семействам с поддержкой весов классов.

Не-catboost модели сохраняются как единый бандл `model.joblib`
(предобработка + обученная модель); `predict` перезагружает его без
обучения и API так же, как `model.cbm` для CatBoost.

## Обучение с настоящим Qwen

```bash
.venv/bin/python run_local.py --data work/data/regression --target site_eui \
  --task-type regression --seconds 1800 --max-experiments 10 --threads 8 \
  --output work/real-runs

.venv/bin/python run_local.py --data work/data/classification --target attack_cat \
  --task-type classification --seconds 1800 --max-experiments 6 --threads 8 \
  --output work/real-runs
```

Запускайте последовательно, чтобы задачи не делили процессор. `--seconds` — общий
бюджет с резервом на завершающую проверку, максимум 10800 секунд.
Для классификации резерв составляет 30% (до 900 с), для регрессии — 15%
(до 180 с); классификационный audit оказался заметно дороже. Одно обучение
ограничено 900 секундами и оставшимся бюджетом. Не все дорогие конфигурации успеют.

`run_local.py` читает локальный приватный `.secrets/automl-api.json`, если он есть
(те же переменные подставляет и для `run_local.py live ...`); уже заданные
переменные окружения имеют приоритет. Этот файл находится вне папки
исходников. Переносимый вход без приватного загрузчика:

```bash
export PYTHONPATH="$PWD:$PWD/outputs/alfa-automl-agent-role4"
.venv/bin/python -m qwen_research.train --data work/data/regression \
  --target site_eui --task-type regression --seconds 1800 --max-experiments 10
```

В таком запуске задайте `OPENAI_API_KEY`, `OPENAI_BASE_URL`; `OPENAI_MODEL`
необязателен, по умолчанию `qwen/qwen3.8-27b`. Ключ не пишите в код или Git.
Новая среда: `python3 -m venv .venv`, затем установка
`requirements.local.txt` из корня клона (или
`outputs/alfa-automl-agent-role4/requirements.local.txt` в исходном workspace) до запуска. В коде обучения
нет pip, загрузки весов или сторонних сетевых вызовов.

## Что происходит

1. Проверяются train/test/sample, целевая колонка, ID и порядок строк.
2. Данные делятся на fit, development validation и отдельный audit holdout.
   Полностью одинаковые строки признаков остаются в одной части.
   Для временных/групповых задач явно задайте `--time-column` / `--group-column`;
   автоматическая защита от одинаковых строк не заменяет знание структуры задачи.
3. Обучается исходный CatBoost. Затем Qwen получает сводку данных и реальные
   метрики; предлагает полную конфигурацию из разрешённых параметров.
4. Каждая конфигурация обучается заново; метрика вычисляется на одном и том же
   development split. Полное переобучение для прогнозов выполняется только при
   улучшении: проигравшие варианты возвращают настоящую метрику без лишнего refit. Повторы эффективных настроек отклоняются. Генерируемый
   Python-код не выполняется.
5. Каждый улучшивший результат CatBoost переобучается на полном train и сохраняется
   вместе с прогнозами. Audit-оценки до завершения выбора настроек не вычисляются
   и Qwen не передаются. В конце отдельная модель обучается только на development
   и один раз оценивается на audit, без early stopping по audit.

Папка запуска печатается как `REAL RUN ...`:

- `result.json` — итог, лучший эксперимент, audit и использование API.
- `submission.csv` — реальные прогнозы лучшей модели; название внутреннее,
  загрузка на платформу не выполняется.
- `experiments/<id>/model.cbm`, `model-metadata.json` — обученная модель и обработка.
- `experiments/<id>/progress.json` — текущая стадия, `worker-result.json` — оценка.
- `journals/` — гипотезы Qwen, ошибки, метрики, принятые/отклонённые эксперименты.

Метрика берётся из task.md платформенным входом или задаётся `--metric`;
поддержаны RMSE, MAE, R2 и Macro F1, Weighted F1, ROC-AUC, LogLoss (для
ROC-AUC/LogLoss считаются вероятности). Разбиение на development/audit и
OOF-фолды фиксируется один раз в `data-config.json`; улучшившие эксперименты
сохраняют OOF- и тестовые предсказания (`oof.npz`, `oof-test.npz`), в конце
лучшие блендятся на тех же фолдах, при полном провале публикуется константный
fallback. Шаблон сабмита связывается с метрикой до обучения
(`output_contract`): многоколоночные вероятностные шаблоны (колонка на класс
или `prob_<класс>`, бинарная колонка с явным положительным классом)
поддержаны; несовместимый шаблон — явная ошибка, а не смена смысла ответа.
Пока не реализованы: несколько целей, стекинг, изображения/аудио/текстовые
нейросети. Это рабочий табличный тренер.

## Получить прогнозы сохранённой модели

Самый короткий вариант из рабочего корня — автоматически взять сохранённого лидера:

```bash
.venv/bin/python run_local.py predict --run work/real-runs/regression-804c9aea2f44 \
  --output work/real-runs/regression-predictions.csv
.venv/bin/python run_local.py predict --run work/real-runs/classification-cd1af3ac0fb2 \
  --output work/real-runs/classification-predictions.csv
```

Для нового test/sample добавьте `--test` и `--sample`. Команда работает и во время
продолжающегося исследования, если первая модель уже сохранена.

Ограничение: predict воспроизводит одиночную модель-чемпиона. Если итоговый
submission.csv опубликован блендингом, состав и веса ансамбля зафиксированы в
`result.json` (`blend.members`, `blend.weights`), но predict их не применяет —
воспроизведение блендинга требует сохранённых fold-моделей и пока не реализовано.


Возьмите путь `research.best_result.artifacts.model` из `result.json` и его папку:

```bash
export PYTHONPATH="$PWD:$PWD/outputs/alfa-automl-agent-role4"
.venv/bin/python -m qwen_research.predict \
  --model-directory work/real-runs/regression-804c9aea2f44/experiments/e008-52cd71ab \
  --test work/data/regression/test.csv \
  --sample work/data/regression/sample_submission.csv \
  --output work/real-runs/predictions.csv
```

Нет обучения и обращений к Qwen. Проверяются признаки, ID, метки/конечность чисел,
потом CSV заменяется атомарно. Для старых моделей без полей target/task_type в
метаданных явно передайте `--target` и `--task-type`.

`--baseline-from` — необязательный локальный кэш исходного эксперимента.
Принимается только реальное обучение с совпадающими хешами train/test/template,
разбиением и полными исходными параметрами. Старые артефакты без этих доказательств
отклоняются. По умолчанию кэш не используется, между разными задачами не переносится.

## Лимиты и наблюдаемость

До 8 потоков CatBoost; контроль времени выполняет родительский процесс.
RSS контролируется через psutil, если ОС разрешает чтение памяти процесса.
Это дополнительная проверка, не замена контейнерному ограничению 32 ГБ на платформе.
При ошибке/лимите эксперимента предыдущая модель сохраняется; ошибка дневного
бюджета API останавливает запросы. В usage.cost валюта прокси не указана — код
не называет её рублями и не считает из неё оставшиеся 600 рублей.

## Посмотреть состояние запуска

```bash
.venv/bin/python run_local.py status --run work/real-runs/regression-804c9aea2f44
```

Альтернативный модульный вход:

```bash
export PYTHONPATH="$PWD:$PWD/outputs/alfa-automl-agent-role4"
.venv/bin/python -m qwen_research.status --run work/real-runs/regression-804c9aea2f44
```

Читает только реальные файлы, не расходует API. Если result.json ещё нет, статус
`unfinished_or_interrupted`: журнал сам по себе не доказывает, что процесс жив.
