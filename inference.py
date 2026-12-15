"""Предобработка новых автомобилей для модели из домашнего задания.

Этот модуль повторяет преобразования частей 1 и 4 ноутбука.
Его используют Streamlit, тесты и проверка в самом ноутбуке.
"""

import pickle
import re
from pathlib import Path

import numpy as np
import pandas as pd


# Список технических полей, из которых первоначально извлекаем числа.
TECHNICAL_FIELDS = ("mileage", "engine", "max_power")

# Именно для этих пяти полей ноутбук строит индикаторы пропусков.
MISSING_FLAG_FIELDS = ("mileage", "engine", "max_power", "torque", "max_torque_rpm")

# Текстовые категории должны быть заполнены: мы не выдумываем марку и тип коробки.
REQUIRED_TEXT_FIELDS = ("name", "fuel", "seller_type", "transmission", "owner")


def extract_number(value):
    """Извлекает первое положительное число из строки или возвращает NaN."""
    # Оригинальная функция ноутбука использует ровно этот способ обработки.
    if pd.isna(value):
        return np.nan
    match = re.search(r"\d+(?:\.\d+)?", str(value).strip())
    return float(match.group()) if match else np.nan


def parse_torque(value):
    """Возвращает момент в Н·м и максимальные обороты в минуту."""
    # Пропуск в torque превращается в два пропущенных числовых значения.
    if pd.isna(value):
        return np.nan, np.nan
    text = str(value).lower().replace(",", "")
    numbers = re.findall(r"\d+(?:\.\d+)?", text)
    if not numbers:
        return np.nan, np.nan

    # Первое число — крутящий момент. При kgm переводим в Н·м.
    torque = float(numbers[0])
    if re.search(r"kg\s*f?\s*m", text):
        torque *= 9.80665

    # Для диапазона оборотов, как и в ноутбуке, выбираем верхнюю границу.
    rpm_values = [float(number) for number in numbers[1:]]
    return torque, max(rpm_values) if rpm_values else np.nan


def create_features(df, reference_year):
    """Дословно воспроизводит Feature Engineering лучшей модели."""
    # Не меняем DataFrame, переданный в функцию извне.
    df = df.copy()

    # Два первых слова названия дают укрупнённое название модели автомобиля.
    df["model_name"] = (
        df["name"].str.strip().str.lower().str.split().str[:2].str.join(" ")
    )

    # Первое слово — марка; по ней затем работает OneHotEncoder.
    df["name"] = df["name"].str.strip().str.lower().str.split().str[0]

    # В ноутбуке опорный год равен максимуму year в train (2020).
    df["car_age"] = (reference_year - df["year"]).clip(lower=0)
    df["car_age_squared"] = df["car_age"] ** 2

    # Смещение объёма двигателя не позволяет разделить на нуль.
    engine_liters = (df["engine"] / 1000).clip(lower=0.001)
    df["power_per_liter"] = df["max_power"] / engine_liters
    df["torque_per_liter"] = df["torque"] / engine_liters

    # Пробег за условный год эксплуатации и логарифмы положительных величин.
    df["km_per_year"] = df["km_driven"] / (df["car_age"] + 1)
    df["log_km_driven"] = np.log1p(df["km_driven"].clip(lower=0))
    df["log_power"] = np.log1p(df["max_power"].clip(lower=0))

    # Указание на третьего или последующего владельца.
    df["third_owner_or_more"] = df["owner"].isin(
        ["Third Owner", "Fourth & Above Owner"]
    ).astype(int)
    return df


def load_bundle(path="model.pickle"):
    """Загружает сохранённые модель и параметры обучающей предобработки."""
    # ВНИМАНИЕ: pickle способен выполнять код при загрузке.
    # Загружать нужно только файл, который ты создал сам в Colab.
    with Path(path).open("rb") as file:
        bundle = pickle.load(file)

    # Проверяем обязательные компоненты, чтобы ошибки были понятными.
    required = {"model", "raw_columns", "feature_columns", "train_medians", "reference_year"}
    missing = required - set(bundle)
    if missing:
        raise ValueError(f"В model.pickle отсутствуют ключи: {sorted(missing)}")
    return bundle


def prepare_features(raw, bundle):
    """Преобразует исходный CSV в те же 27 признаков, что и ноутбук."""
    if not isinstance(raw, pd.DataFrame) or raw.empty:
        raise ValueError("Ожидалась непустая таблица pandas.DataFrame.")

    # Разрешаем дополнительный selling_price, но никогда не используем его.
    required = list(bundle["raw_columns"])
    absent = sorted(set(required) - set(raw.columns))
    if absent:
        raise ValueError(f"В CSV отсутствуют признаки: {', '.join(absent)}")

    # Сохраняем исходный порядок 12 колонок, в котором обучали модель.
    df = raw.loc[:, required].copy(deep=True)

    # Нельзя допускать пустые названия и категориальные значения.
    for column in REQUIRED_TEXT_FIELDS:
        if df[column].isna().any() or df[column].astype(str).str.strip().eq("").any():
            raise ValueError(f"Столбец {column} содержит пустые категории.")
        df[column] = df[column].astype(str)

    # Год и пробег — обязательные числа, количество мест может быть пропущено.
    for column in ("year", "km_driven", "seats"):
        df[column] = pd.to_numeric(df[column], errors="coerce")
    if df[["year", "km_driven"]].isna().any().any():
        raise ValueError("year и km_driven должны содержать числа.")
    if (df["km_driven"] < 0).any():
        raise ValueError("Пробег km_driven не может быть отрицательным.")

    # Парсим числа из исходных строк технических характеристик.
    for column in TECHNICAL_FIELDS:
        df[column] = df[column].apply(extract_number).astype(float)

    # Делаем два числовых столбца из исходного torque.
    parsed_torque = pd.DataFrame(
        df["torque"].apply(parse_torque).tolist(),
        index=df.index,
        columns=["torque", "max_torque_rpm"],
    )
    df["torque"] = parsed_torque["torque"]
    df["max_torque_rpm"] = parsed_torque["max_torque_rpm"]

    # Индикаторы пропусков создаём ДО заполнения медианами.
    # Иначе информация о пропуске будет безвозвратно потеряна.
    missing_flags = {
        f"{column}_missing": df[column].isna().astype(int)
        for column in MISSING_FLAG_FIELDS
    }

    # Нельзя вычислять медианы на данных посетителя: это утечка.
    for column, median in bundle["train_medians"].items():
        df[column] = df[column].fillna(float(median))

    # В ноутбуке engine и seats явно приводились к int.
    df["engine"] = df["engine"].astype(int)
    df["seats"] = df["seats"].astype(int)

    # Создаём все девять производных признаков в том же порядке.
    df = create_features(df, int(bundle["reference_year"]))

    # В конце добавляем пять индикаторов пропусков, как в ноутбуке.
    for column, values in missing_flags.items():
        df[column] = values

    # Явно проверяем и восстанавливаем порядок колонок обучения.
    wanted = list(bundle["feature_columns"])
    absent_prepared = sorted(set(wanted) - set(df.columns))
    if absent_prepared:
        raise ValueError(f"Не удалось построить признаки: {absent_prepared}")
    prepared = df.loc[:, wanted]

    # NaN и бесконечность нельзя передавать в Ridge-пайплайн.
    numeric = prepared.select_dtypes(include="number")
    if prepared.isna().any().any() or not np.isfinite(numeric.to_numpy()).all():
        raise ValueError("После обработки остались пропуски или бесконечные числа.")
    return prepared


def predict_prices(raw, bundle):
    """Предсказывает цены в исходной валюте CSV, а не в логарифмах."""
    features = prepare_features(raw, bundle)
    # TransformedTargetRegressor уже самостоятельно вызывает np.expm1.
    prediction = np.asarray(bundle["model"].predict(features), dtype=float)
    if not np.isfinite(prediction).all():
        raise ValueError("Модель вернула неконечное предсказание.")
    return prediction


def get_coefficients(bundle):
    """Возвращает коэффициенты Ridge в шкале логарифма цены."""
    # Сначала получаем обученный Pipeline из TransformedTargetRegressor.
    pipeline = bundle["model"].regressor_
    names = pipeline.named_steps["preprocessor"].get_feature_names_out()
    values = pipeline.named_steps["model"].coef_.ravel()
    if len(names) != len(values):
        raise ValueError("Число имён признаков не совпадает с числом весов.")
    return pd.Series(values, index=names, name="coefficient")

