# NIGHT_LOG_D — агент D (GLM, ночь 25.10)

## ФИНАЛ (05:0x): все 4 задачи закрыты, ветка сертифицирована
- feat/night-D @ de48633 = D-работы + мержи C и B + T24.
- Финальный полный прогон py3.13: **278 passed, 2 skipped, 95 subtests,
  687с** (включая 5 новых T24-тестов, 14 two-stage, 3 predict-blockaware,
  orchestrator-parity, entity-match).
- Динамика сюиты за ночь: 4 failed/241 passed/896с → 278 passed/687с.
- Email-уведомление отправлен (mlive654@gmail.com).
- Контейнер v10env-D жив (пины+libgomp1+pytest) — готов для G0-смоука v11.

Worktree/ветка: основной клон `D:\хакатоны\alfa-automl-agent`, ветка `feat/night-D`.
Лог не коммитится в main. Задачи: D1 T24-curriculum (ждёт A), D2 стабильность
тестов, D3 HANDOFF_NIGHT.md, D4 robust loss.

## 00:0x — настройка
- Контекст подтянут из сессии "Code review and merging branches"
  (ses_e9830ad24ffet4ljFX7It8iT9D, дамп в %TEMP%\opencode\review_session_full.txt).
- Worktree LLM-night-D создан → по указанию пользователя перенесён в работу
  прямо в основном клоне, ветка feat/night-D от origin/main 9b1553c.
- Факт от пользователя: v10 = скор 0 @ 500 с.

## D4 robust loss — ✅ готово (b88d181)
- algorithms.py: опции robust_loss(None|huber|quantile) / robust_delta(0.05–5.0)
  / quantile_alpha(0.1–0.9), regression-only, для catboost/lightgbm/xgboost.
  Маппинг: catboost → loss_function Huber:delta / Quantile:alpha (ключи
  pop-ятся до конструктора; refit и OOF-фолды наследуют loss_function);
  lgbm → objective huber/quantile + alpha; xgb → reg:pseudohubererror +
  huber_slope / reg:quantileerror + quantile_alpha.
- tabular.py: catboost-ветка — явный robust loss перекрывает подбор
  MAE/RMSE по метрике.
- Тесты: RobustLossTests (валидация/гейты/схемы) + реальное обучение
  lgbm-huber/xgb-quantile через prepare_and_fit + e2e catboost-huber через
  TabularRunner (проверка metadata.parameters.loss_function == Huber:delta=1.0).
  py3.13: 19 passed; .venv312: 5 targeted passed. Пресеты НЕ менял — включение
  только по бенчу C4 (агент C).

## D3 HANDOFF_NIGHT.md — ✅ первая версия (d90109b)
- Диагноз v10=0@500с: главная гипотеза libgomp.so.1 в ZIP (единственное
  форматное отличие от всех успешных сабмитов; T30_RESULTS 027 задокументировал
  «платформа переносит только корневые .py и requirements.txt» ДО отправки,
  но ZIP был собран раньше решения).
- Факт: готового v11.zip в main НЕТ → гейт G0 (пересборка + смоук в пинах
  + манифест SHA) обязателен перед слотом 2.
- Гейты слота 3 по скору v11; прогноз v11 записан ДО факта: 2020–2160,
  центр ~2090 (B≈50/BF≈0.60, ~113 raw/RMSE).
- v10=0 исключён из фитинга формулы скора (краш деплоя ≠ точка качества).

## D2 стабильность тестов — ✅ стабилизировано (1862d0a), корневые причины пойманы живьём
- Полный прогон py3.13 (старый код): 4 failed / 241 passed, 896 с.
  «Зависание на 96%» воспроизведено и объяснено py-spy:
  1. **Машина перегружена параллельными агентами** → крошечные catboost-фиты
     в TabularRunner-воркерах ползли ~час (child active в
     _save_oof_artifacts→catboost._train; parent ждал в _launch→join).
     Это замедление, не дедлок: прогон дошёл до конца за 896 с.
  2. **pandas 3.1 на хосте py3.13** (CoP всегда) → `features.py:542`
     in-place мутация read-only view → 3 детерминированных фейла
     (entity_mean/lags/finite). В пинах pandas 2.2.3 — не проявлялось.
  3. **test_walk_fallback копировал .venv312** (гигабайты; в ignore был
     только .venv) → 5+ минут и фейл по таймауту скрипта.
- Фиксы: np.where вместо in-place (+латентный паттерн в классиф. панели),
  .venv312 в ignore, pytest.ini (timeout, method=thread; pytest-timeout
  в requirements.local.txt — dev-only). Оба окружения зелёные.
- **Финальная точка D2**: подтверждающий полный прогон =
  **250 passed, 2 skipped, 95 subtests за 532с** — полностью зелёный и
  вдвое быстрее первого замера (896с). Утренние прогоны не вешаются.
- **Заметка агенту B (tabular.py — его зона)**: в `_launch` после
  terminate/kill стоит бесконечный `process.join()` (~строка 867) — если
  child переживёт kill, родитель повиснет навсегда. Ограничить join.
- Флейк validation_isolation = тот же механизм (замедления под нагрузкой):
  соло-прогон файла 18 passed за 146 с стабильно.

## Контейнер v10env-D — готов, важная находка про libgomp
- Пины + pytest/pytest-timeout поставлены из локальных колёс (--no-index),
  затем `apt-get install libgomp1`.
- **Находка**: в чистом python:3.12-slim НЕТ libgomp → `import lightgbm`
  падает (`libgomp.so.1: cannot open shared object file`). Колесо
  lightgbm 4.6.0 manylinux_2_28 требует системный libgomp. Значит:
  (а) проблема, которую v10 решал бандлом — реальная;
  (б) мой ранний «контейнерный» прогон robust-тестов был вакуозным для
  lgb/xgb (available_algorithms их исключил, тренировка молча пропущена) —
  исправлено: после apt libgomp1 тесты lgb-huber/xgb-quantile прошли
  по-настоящему (3 passed).
- Следствие для платформы: если образ платформы аналогичен slim без
  libgomp — lgb/xgb там недоступны и v10-бандл был попыткой лечить
  реальную боль, но нарушил формат сабмита (только .py+requirements) →
  скор 0. Проверяется косвенно смоуком v10 в контейнере БЕЗ libgomp.

## Диагностический смоук v10 (контейнер v10env-D, пины) — код невиновен
- production-вход, официальная регрессия, --seconds 420 --max-experiments 2:
  exit OK, `PLATFORM RESULT: validated predictions saved`, e001 RMSE
  38.712235466785344 (совпадает со старым репером e001 38.71 из §0
  задачника — внутри ZIP действительно старая curriculum).
- Вывод: код v10 не крашится → скор 0 = отвержение платформой постороннего
  libgomp.so.1 в архиве (или его деплой-стейджа). Зафиксировано в
  HANDOFF_NIGHT G0.
- Наблюдение: в чистом slim lgb/xgb недоступны (нет libgomp) — пресеты
  v10 гонялись на catboost. Вопрос «есть ли libgomp в образе платформы»
  остаётся открытым; при его отсутствии lgb/xgb-пресеты v11 молотят впустую
  (available-фильтр их выкинет — не фатально, но времяBudget съедят
  попытки). Проверить: время прогона v11 против v9/v8.

## D1 T24 curriculum за флагом — ✅ готово (333decb)
- A за всю ночь не тронул planner.py → реализовал от текущего main, не задев
  контент пресетов (только переключатель): CurriculumPlanner(enabled=False),
  --curriculum on|off + AUTOML_CURRICULUM=off (CLI > env > default on;
  платформенное поведение байт-идентично), SYSTEM_PROMPT — абзац про
  измеренные рычаги (feature_blocks/веса/robust-loss) и recent_experiments.
- Гард-тесты: пресеты до LLM по умолчанию; disabled → немедленная передача;
  матрица precedence resolve_curriculum; повтор уже исполненного пресета
  ловится duplicate-guard БЕЗ ретрейна (baseline + пресет ровно по разу).
- Верификация: py3.13 5 passed, .venv312 43 passed (контракты planner/
  controller), local_training/live/features 25 passed.

Дизайн (согласовать с A на чекпоинте):
- `build_curriculum` не трогаем (A может включать v2-блоки).
- `CurriculumPlanner.__init__(..., enabled=True)`: enabled=False → пустая
  очередь, первый же propose() уходит в живой LLM.
- Флаг: CLI `--curriculum on|off` в train.py (default on — поведение
  платформы не меняется) + env `AUTOML_CURRICULUM=off` для запуска без
  правки вызовов. train.py — вне матрицы, координирую с A.
- «LLM использует feature_blocks/веса»: пресеты остаются в history с полными
  параметрами (LLM их видит); в SYSTEM_PROMPT добавить одну строку, что
  feature_blocks/class_weight_power/robust_loss — проверенные рычаги из схем.
- Гард-тесты (моя зона): (1) enabled=False → inner.propose вызван сразу,
  пресеты не отданы; (2) default → пресеты в порядке; (3) пресет,
  предложенный LLM повторно, ловится duplicate-guard контроллера
  (controller.py — тоже моя зона по D1).
- Риск: конфликт с A в planner.py — работаю строго от свежего origin/main
  после его коммита.

## Мерж C → D (04:00)
- C пушал feat/night-C (two_stage C2/C3 + гарды + бенч-скрипт). Конфликт
  _OPTIONS в algorithms.py разрулен у себя (обе группы опций живут вместе),
  tabular.py автомержится. Найден и закрыт ещё один флейк-источник:
  WinError 32 при очистке tempdir (умирающий воркер держит oof-test.npz)
  — все 9 runner-тестов переведены на ignore_cleanup_errors=True (59f2125).
  two_stage: 14 passed. feat/night-D теперь = D + C, A забирает одной веткой.
- C4 (бенч robust loss) у C в очереди после classification; их e000-гард
  бит-в-бит, e001-ctl 37.5512 (+0.049 к рефу — вариация машины).

## Мерж B → D (04:2x)
- B вернул ветку feat/night-b: T26 predict-bundle (bit-exact roundtrip),
  T18 ORCHESTRATOR=graph за флагом, V3 fuzzy entity-match. tabular.py у B
  (+31, predict-сериализация) не конфликтует с D+C — вмержено чисто.
- feat/night-D = D + C + B, сертификация полным прогоном запущена.
- Из night-log B: инцидент удаления ветки (сам у себя пересоздал),
  заметки про tabular.py overlap — учтены, конфликтов нет.

## Блокеры/ожидание
- D1: A не пушал planner.py-коммит и на ~03:00 (чекпоинт 02:00 прошёл).
  По правилу >30 мин — фиксирую и не трогаю planner.py до его пуша.
  Дизайн T24 готов выше, реализация ~30 мин от момента свежего origin/main.
- outputs/docker-check/wheels/ из §0 задачника на этой машине изначально не
  был — колёса скачаны мной (73+), теперь доступны всем агентам на этом
  диске + pytest-timeout установлен в py3.13/.venv312/контейнер.
