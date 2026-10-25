# Финальный регрессионный спринт — 25.10.2026

База: df161f2; отправленный v15: SHA256 c8704be3532bc12f3c435ad0ac6ef69c949a240ab74116fdafcd2f0d0919ffd8.
Официальный train53308/test22449. Python3.12.15 и предоставленные пины.
Все замеры локальные, API0; нового leaderboard score они не доказывают.
Периоды4/5 использовались ранее: это replay/selection, не untouched test.
Точные версии, seed, split/data/code hashes, параметры, время и RSS — в final_r/*.json.

## Результаты и решения

1. Иерархический LOO действительно отличался от физического исключения строки.
   Два property-test сначала упали. Исправление согласует parent estimate и
   scalar/vector EB fallback. Покрыты разреженный pool, singleton, перестановка,
   adaptive/fixed smoothing, собственный/holdout y. Новая формула доступна только
   через config panel_hierarchical_loo=true; default OFF: у LightGBM она хуже
   на всех четырёх сравнениях. У CatBoost плюс, но family policy не включена
   без конечного pipeline gate.
2. Диагностика exact/coarse-only/unseen отделена от признаков. Старая count
   семантика сохранена. Явные exact count/fallback level доступны только при
   panel_history_diagnostics, без новых модельных колонок.
3. LightGBM regression best_iteration_ уже является количеством деревьев.
   Off-by-one исправлен; classification stopping/bookkeeping сохранены.
   Добавлен target_metric для sole L2(RMSE/R2) и L1(MAE), но production на
   sole metric не переключён: выигрыш практически нулевой/малый.
4. Найден target-free ключ, уменьшающий внутрипериодные коллизии7316→1477.
   Политика выбирает один дополнительный numeric компонент при сокращении
   коллизий минимум50% и сохранении98% multi-period coverage. Имена public
   колонок не зашиты. На этих данных выбирается year_built после floor_area.
   Ранний строгий вариант100% coverage не активировался на4-периодном replay;
   это обнаружено по feature_info и явно исправлено до повторного replay.
   Хорошие operator результаты НЕ перенеслись на полный pipeline:
   --panel-final-r в рекомендованной сборке OFF.

## Главный гейт: конечный CSV

Из official train полностью убран период5 (18308 строк). Его y доступен только
внешнему scorer, вне директории задачи. Агенту переданы train35000/test18308,
baseline+5 curriculum, full refit и штатный forecast blend. Seed42,900с/6эксп.
Внутренний audit — период4; внешний replay — период5. Forecast активен.

| Вариант | RMSE конечного CSV | Решение |
|---|---:|---|
| Отправленный v15 |42.352776|Контроль|
| Новый ключ + восстановленный member recipe |44.912663|Отклонён|
| Восстановленный recipe без нового ключа |42.277556|Малый плюс0.075221|

Это один ранее использованный период, не независимое доказательство переноса.
Никаких обещаний2750/top10 и прямого перевода operator gains в raw.

## Исправления production, обнаруженные полным replay

- Generic forecast_member читал audit_parameters после удаления feature_blocks,
  add_missing_count/log_target и других трансформов. Он оценивал другую модель,
  чем сохранённый full-history forecast. Восстановлен тот же recipe.
- XGBoost с9 деревьями после early stopping падал на proposal min20 при повторной
  оценке. Поиск остаётся строгим; доверенное число деревьев теперь передаётся
  через fixed_iterations после валидации constructor proposal. Контракт и
  реальный worker на9 деревьях покрыты тестами.
- Recipe новых panel flags сохраняется и воспроизводится predict_saved.
- Из feat/final-private-contracts объединены Macro-F1 guards, безопасный отказ
  inverse-error forecast для R2, поддержка Accuracy. Дополнительно исправлены
  balanced-accuracy с дефисами/повторными пробелами: это не plain Accuracy.

## Проверки

Полный pytest после всех production правок:327 passed,5 skipped,106 subtests,
52.32с. Два предупреждения: dev pytest-timeout отсутствует, его config не действует.
Официальные smoke и SHA финального ZIP добавляются ниже по завершении.

## Не сделано

Linux parity и полный3ч прогон; доказательство hidden/private качества;
расширение forecast pool runner-up моделями; смена dev champion fallback по audit;
адаптивный split для классов<3. f1_bias остаётся OFF до независимого гейта GLM.
Общий generic audit вне forecast не переделывался; платформа использует skip-audit.

Воспроизведение: PYTHONPATH=. python tools/bench_final_r.py --phase panel|earlystop|key
--base-ref df161f2 --data <official regression> --output <отдельный каталог> --seed42|7.
Одна команда — один последовательный процесс. Прогнозы/модели/CSV остаются в work,
в Git передаются только код и агрегированные evidence.

## Таблица операторных абляций

| Абляция | Seed | Семейство | Период | До RMSE | После RMSE | Выигрыш |
|---|---:|---|---:|---:|---:|---:|
| panel | 42 | lightgbm | 4 | 40.174526 | 41.018882 | -0.844356 |
| panel | 42 | lightgbm | 5 | 41.789299 | 41.994273 | -0.204974 |
| panel | 42 | catboost | 4 | 42.886498 | 41.902668 | +0.983830 |
| panel | 42 | catboost | 5 | 42.514609 | 42.466343 | +0.048266 |
| panel | 7 | lightgbm | 4 | 40.714369 | 41.134419 | -0.420050 |
| panel | 7 | lightgbm | 5 | 41.793612 | 42.088900 | -0.295289 |
| panel | 7 | catboost | 4 | 43.828136 | 42.402755 | +1.425380 |
| panel | 7 | catboost | 5 | 42.315404 | 41.966838 | +0.348566 |
| earlystop | 42 | lightgbm | 4 | 40.174526 | 40.169427 | +0.005099 |
| earlystop | 42 | lightgbm | 5 | 41.789299 | 41.789299 | +0.000000 |
| earlystop | 7 | lightgbm | 4 | 40.714369 | 40.583950 | +0.130419 |
| earlystop | 7 | lightgbm | 5 | 41.793612 | 41.778449 | +0.015163 |
| key | 42 | lightgbm | 4 | 40.174526 | 38.729408 | +1.445118 |
| key | 42 | lightgbm | 5 | 41.789299 | 41.486068 | +0.303231 |
| key | 42 | catboost | 4 | 42.886498 | 42.091511 | +0.794987 |
| key | 42 | catboost | 5 | 42.514609 | 42.529823 | -0.015214 |
| key | 7 | lightgbm | 4 | 40.714369 | 38.764312 | +1.950057 |
| key | 7 | lightgbm | 5 | 41.793612 | 40.816690 | +0.976921 |
| key | 7 | catboost | 4 | 43.828136 | 41.878326 | +1.949809 |
| key | 7 | catboost | 5 | 42.315404 | 42.995627 | -0.680222 |


## Завершение QA и релиз 25.10, около22:00 МСК

- Source commit:42653d267c4de709f1d9050621d9803ff5bd36a4. ZIP alfa-automl-v16-42653d2.zip, SHA256 7fab3e779563ec0c8fdedac59da45f3dc4d8cf6c543c7af845bf8d20d1464299,29 корневых файлов,CRC и каждый hash manifest проверены. panel_research_v2=true; panel_final_r=false; postprocess_f1_bias=false; hierarchical LOO default OFF. Пресеты/requirements не менялись.
- Финальный pytest328passed,5skipped,106subtests,57.96с. Официальный regression smoke6exp:exit0,22449,API0,126.47с. Точный финальный ZIP после последней правки predict:regression2exp,exit0,22449,trained=true,API0,50.33с. Все flags ON:46.98с; все OFF:21.47с; оба обучили модель и дали22449 строк.
- Официальная classification:900s/1exp,exit0,41166,API0,trained=true. Реальный wall766.33с: модель и CSV полностью сохранены до OOF; OOF остановлен worker timeout, штатный guard сохранил trained result и опубликовал модель. Это не полный пятифолдовый OOF-прогон. Короткий300s smoke ранее дал constant fallback, его НЕ засчитываем как успех ML.
- Проверка predict_saved дополнительно выявила старое игнорирование legacy calibration:4.34% меток расходились. Исправлено воспроизведение legacy multipliers/f1-policy только для Macro F1; unit tests и фактическое совпадение всех41166 меток с опубликованным CSV подтверждены. Regression восстановлен с max_abs_difference0.0. Последняя правка ZIP затронула только automl_predict.py: все training members побайтно совпадают с прошедшим обе официальные задачи архивом.
- Никаких новых API-запросов, Linux/3ч прогон не проводились. Нового платформенного скора нет; v16 не отправлялся. Нет доказательства2750/top10. Отклонённый полный key replay44.912663 хуже v15 42.352776; безопасный recipe-only replay42.277556. Исследовательские варианты не включены ради красивых operator метрик.
- Copilot/private ветка включена; новой опубликованной GLM classification ветки при последней проверке нет, f1_bias OFF. Открыты runner-up pool, audit-vs-dev champion policy, rare classes<3 и общий generic audit recipe вне forecast.
