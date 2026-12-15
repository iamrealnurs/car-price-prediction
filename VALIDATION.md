# Протокол проверки проекта

## Проверка ноутбука

Ноутбук необходимо выполнить заново через `Runtime → Restart session and run all` и сохранить все outputs перед загрузкой в GitHub.

## Проверки Python

```bash
python -m py_compile inference.py app.py tests/test_inference.py
python -m pytest -q
python -m pip check
```

## Проверки Streamlit

```bash
streamlit run app.py
```

После запуска вручную убедиться, что:

- EDA отображает гистограммы, диаграмму топлива и scatter по году выпуска.
- Форма позволяет получить цену хотя бы для одного автомобиля.
- Пример CSV выдаёт 10 прогнозов.
- Выгрузка CSV содержит `predicted_price`.
- Отображаются коэффициенты Ridge.
- Публичная ссылка Community Cloud доступна без входа в аккаунт разработчика.

## Эталонный прогноз

`reference_predictions.csv` хранит сохранённые 10 прогнозов исходного ноутбука.
Тест `test_saved_model_matches_notebook_predictions` проверяет, что приложение использует точно такую же предобработку и те же параметры модели.
