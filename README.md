# Car Price Prediction

**[Открыть интерактивное Streamlit-приложение](https://car-price-prediction-wjnow7sznpzhcs4udtsnzd.streamlit.app/)**

**[GitHub-репозиторий](https://github.com/iamrealnurs/car-price-prediction)**


Учебный проект по предсказанию стоимости подержанных автомобилей на основе домашнего задания HSE AI.

## Возможности

- EDA: распределение цен, логарифмическая шкала, типы топлива и связь цены с годом выпуска.
- Инференс: CSV с исходными признаками или форма для одного автомобиля.
- Интерпретация: коэффициенты обученной Ridge-регрессии.

## Обучение

Все эксперименты и выводы сохранены в `AI_HW1_Regression_with_inference_pro_done.ipynb`.
Используется `Ridge_log_target`: `TransformedTargetRegressor` с `log1p`/`expm1`, обученным `ColumnTransformer` и `Ridge`.

## Запуск

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run app.py
```

Для проверки:

```bash
python -m pytest -q
```

## Файлы

| Файл | Назначение |
|---|---|
| `app.py` | Streamlit-интерфейс |
| `inference.py` | Предобработка и прогноз |
| `model.pickle` | Обученная модель, статистики train, схема признаков |
| `eda_data.csv` | Данные для EDA |
| `sample_input.csv` | Пример CSV для инференса |
| `REPORT.md` | Итоги, ограничения и оценка сервиса |
| `tests/test_inference.py` | Автоматические тесты |

## Ограничения

Данные исторические, обучение использует опорный год 2020. Прогноз не является текущей рыночной оценкой автомобиля. Не загружайте `.pickle` из неизвестных источников.
