# Материалы для проверки

В [README](../README.md) я описал, что делал на каждом этапе. Здесь оставил ссылки на результаты и скриншоты, чтобы их было проще найти. Отчёты хранятся в репозитории; локальную базу MLflow я не загружал.

## Данные и оценка

- [Версии данных и контрольные суммы](../data/manifest.json), [20 контрольных случаев](../eval/cases.jsonl), [порог качества](../eval/gate_v1.json).
- [Выбор модели по validation](../reports/validation_metrics.json), [оценка на eval](../reports/eval_metrics.json), [все предсказания](../reports/eval_predictions.csv), [две ошибки](../reports/error_analysis.md).

## MLflow

- [Базовая модель](<evidence/03_mlflow/01_Базовая модель.jpg>), [логистическая регрессия](<evidence/03_mlflow/02_Логистическая регрессия.jpg>), [регистрация](<evidence/03_mlflow/03_Регистрация модели.jpg>), [выпуск в production](<evidence/03_mlflow/04_Выпуск модели.jpg>).
- [Запуски и Model Registry](../reports/mlflow_stage3.json), [сведения о выпуске](../reports/releases/production.json).

## Airflow

- [Схема конвейера](<evidence/04_airflow/02_Конвейер в Airflow.jpg>), [успешный запуск](<evidence/04_airflow/04_Успешный запуск.jpg>), [блокировка базовой модели](<evidence/04_airflow/05_Блокировка базовой модели.jpg>), [повторный запуск](<evidence/04_airflow/06_Повторный запуск.jpg>).
- [JSON-отчёты задач](../reports/pipeline/). Повторяемость также проверяет `scripts/verify_stage4.py`.

## FastAPI и Docker

- [Корректный запрос](<evidence/05_fastapi/04_Предсказание модели.jpg>), [HTTP 422 для отрицательного значения](<evidence/05_fastapi/08_Проверка отрицательного значения.jpg>), [HTTP 422 для отсутствующего поля](<evidence/05_fastapi/11_Проверка отсутствующего поля.jpg>).
- [Проверка API по 20 случаям](../reports/api_gate_stage5.json), [предсказание в Docker](<evidence/06_docker/04_Предсказание в Docker.png>), [журнал контейнера](<evidence/06_docker/05_Журнал запросов Docker.png>).

## Мониторинг, откат, тесты

- [Обычный сценарий](../reports/monitoring_stage6_normal.json) и [искусственный стрессовый](../reports/monitoring_stage6_stress.json).
- [Скриншот отката конфигурации](<evidence/08_monitoring/01_Успешный откат.jpg>), [JSON-отчёт](../reports/rollback_stage6.json), [локальная итоговая проверка](<evidence/08_monitoring/02_Итоговая проверка.jpg>).
- [Результаты проверок GitHub Actions](https://github.com/SashaGiller/iris-ml-lifecycle/actions).

В мониторинге я специально изменил состав выборки, а в сценарии отката восстанавливал конфигурацию Docker. Это не наблюдение реального дрейфа и не переключение версий весов модели. Финальный скрипт `scripts/verify_stage7.py` сверяет сохранённые результаты, но не запускает контейнеры заново.
