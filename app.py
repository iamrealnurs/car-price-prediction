"""Интерактивное приложение для оценки стоимости подержанных автомобилей.

Запуск из корня репозитория: streamlit run app.py
Вычисления производятся тем же пайплайном, что в домашнем задании.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from inference import get_coefficients, load_bundle, predict_prices


# Streamlit должен получить конфигурацию до остальных элементов страницы.
st.set_page_config(page_title="Car Price Prediction", page_icon="🚗", layout="wide")

# Все локальные пути вычисляем относительно app.py, а не текущей папки терминала.
ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "model.pickle"
EDA_PATH = ROOT / "eda_data.csv"
SAMPLE_PATH = ROOT / "sample_input.csv"


@st.cache_resource(show_spinner="Загружаем обученную модель...")
def get_model():
    """Считывает крупный pickle один раз на процесс Streamlit."""
    return load_bundle(MODEL_PATH)


@st.cache_data(show_spinner="Читаем данные для EDA...")
def get_eda_data():
    """Загружает сохранённый набор для исследовательских графиков."""
    return pd.read_csv(EDA_PATH)


def show_eda():
    """Отображает несколько графиков, которые помогают понять исходные данные."""
    st.header("1. Исследовательский анализ данных (EDA)")
    data = get_eda_data()
    st.write(f"В EDA-наборе {len(data):,} автомобилей и {len(data.columns)} столбцов.")

    # Пользователю полезно увидеть, почему логарифмирование цены помогло модели.
    left, right = st.columns(2)
    fig1, ax1 = plt.subplots(figsize=(7, 4))
    ax1.hist(data["selling_price"].dropna(), bins=45)
    ax1.set_title("Распределение стоимости")
    ax1.set_xlabel("Цена в валюте датасета")
    ax1.set_ylabel("Количество автомобилей")
    left.pyplot(fig1)
    plt.close(fig1)

    fig2, ax2 = plt.subplots(figsize=(7, 4))
    ax2.hist(np.log1p(data["selling_price"].dropna()), bins=45)
    ax2.set_title("Распределение log(1 + цена)")
    ax2.set_xlabel("Логарифм цены")
    ax2.set_ylabel("Количество автомобилей")
    right.pyplot(fig2)
    plt.close(fig2)

    # Столбчатая диаграмма показывает распространённость видов топлива.
    st.subheader("Количество автомобилей по типу топлива")
    st.bar_chart(data["fuel"].value_counts().rename("Автомобилей"))

    # Точечный график показывает связь цены с годом выпуска.
    st.subheader("Год выпуска и стоимость автомобиля")
    fig3, ax3 = plt.subplots(figsize=(10, 4))
    ax3.scatter(data["year"], data["selling_price"], alpha=0.22, s=10)
    ax3.set_xlabel("Год выпуска")
    ax3.set_ylabel("Стоимость")
    st.pyplot(fig3)
    plt.close(fig3)

    # Ещё одна практически полезная таблица: пропуски исходных характеристик.
    st.subheader("Пропуски в исходных данных")
    missing = data.isna().sum().rename("Число пропусков")
    st.dataframe(missing[missing > 0].to_frame(), use_container_width=True)
    st.caption("Это исходный срез после удаления дублей, до заполнения медианами.")


def show_csv_prediction(bundle):
    """Принимает CSV с исходными 12 признаками и показывает таблицу цен."""
    st.subheader("Вариант A — загрузить CSV")
    st.write("CSV должен содержать все 12 исходных признаков. selling_price необязателен.")
    if SAMPLE_PATH.exists():
        st.download_button(
            "Скачать пример входного CSV",
            data=SAMPLE_PATH.read_bytes(),
            file_name="sample_input.csv",
            mime="text/csv",
        )

    uploaded = st.file_uploader("Выберите CSV-файл", type=["csv"])
    if uploaded is None:
        return

    try:
        # Принудительно читаем CSV в DataFrame и сохраняем исходные строки.
        data = pd.read_csv(uploaded)
        if len(data) > 10_000:
            st.error("Для демонстрации загрузите не более 10 000 строк.")
            return
        predictions = predict_prices(data, bundle)

        # Добавляем результат в копию таблицы, не изменяя присланные данные.
        result = data.copy(deep=True)
        result["predicted_price"] = predictions
        st.success(f"Получены прогнозы для {len(result)} автомобилей.")
        st.dataframe(result, use_container_width=True)
        st.download_button(
            "Скачать CSV с прогнозами",
            data=result.to_csv(index=False).encode("utf-8-sig"),
            file_name="predicted_car_prices.csv",
            mime="text/csv",
        )
    except (ValueError, TypeError, KeyError, pd.errors.ParserError) as error:
        st.error(f"Не удалось обработать CSV: {error}")


def show_form_prediction(bundle):
    """Позволяет вычислить стоимость одного автомобиля вручную."""
    st.subheader("Вариант B — заполнить форму")
    st.caption("Форматы строк соответствуют исходному учебному CSV; опорный год модели — 2020.")
    with st.form("car_form"):
        # Первый столбец содержит общие характеристики автомобиля.
        col1, col2 = st.columns(2)
        with col1:
            name = st.text_input("Марка и модель", value="Maruti Swift Dzire VDI")
            year = st.number_input("Год выпуска", min_value=1980, max_value=2020, value=2015)
            km_driven = st.number_input("Пробег, км", min_value=0, value=60_000, step=1000)
            fuel = st.selectbox("Топливо", ["Diesel", "Petrol", "CNG", "LPG"])
            seller_type = st.selectbox("Продавец", ["Individual", "Dealer", "Trustmark Dealer"])
            transmission = st.selectbox("Коробка передач", ["Manual", "Automatic"])

        # Второй столбец повторяет исходные поля engine, torque и т. д.
        with col2:
            owner = st.selectbox(
                "Владельцы",
                ["First Owner", "Second Owner", "Third Owner", "Fourth & Above Owner", "Test Drive Car"],
            )
            mileage = st.text_input("Расход / экономичность", value="20 kmpl")
            engine = st.text_input("Объём двигателя", value="1248 CC")
            max_power = st.text_input("Мощность", value="74 bhp")
            torque = st.text_input("Крутящий момент", value="190Nm@2000rpm")
            seats = st.number_input("Количество мест", min_value=1, max_value=20, value=5)

        submitted = st.form_submit_button("Рассчитать стоимость", type="primary")

    if submitted:
        # Создаём ровно те 12 столбцов, с которыми работал исходный датасет.
        one_car = pd.DataFrame([{
            "name": name, "year": year, "km_driven": km_driven,
            "fuel": fuel, "seller_type": seller_type,
            "transmission": transmission, "owner": owner,
            "mileage": mileage, "engine": engine,
            "max_power": max_power, "torque": torque, "seats": seats,
        }])
        try:
            price = float(predict_prices(one_car, bundle)[0])
            st.metric("Прогнозируемая стоимость", f"{price:,.0f}")
            st.info("Валюта — та же, что в исходном учебном датасете (индийские рупии).")
            st.caption("Это статистическая оценка, а не официальная рыночная экспертиза.")
        except (ValueError, TypeError, KeyError) as error:
            st.error(f"Не удалось рассчитать цену: {error}")


def show_coefficients(bundle):
    """Визуализирует веса обученной Ridge-регрессии после кодирования."""
    st.header("3. Коэффициенты модели")
    coefficients = get_coefficients(bundle)
    count = st.slider("Сколько самых сильных коэффициентов показать?", 5, 40, 20)

    # Сначала отбираем признаки с наибольшим абсолютным коэффициентом.
    largest = coefficients.loc[coefficients.abs().nlargest(count).index]
    plot_data = largest.sort_values().rename("Вес Ridge")
    st.bar_chart(plot_data)

    # Положительный вес повышает логарифм прогнозируемой цены, отрицательный снижает.
    st.info(
        "Модель обучена на log(1 + цена). Поэтому коэффициенты относятся "
        "к логарифмической шкале, а не напрямую к суммам в рупиях. "
        "Числовые признаки масштабированы, категориальные закодированы One-Hot. "
        "Сравнение коэффициентов не доказывает причинно-следственную связь."
    )
    with st.expander("Посмотреть все коэффициенты"):
        st.dataframe(
            coefficients.sort_values(key=lambda s: s.abs(), ascending=False).to_frame(),
            use_container_width=True,
        )


def main():
    """Создаёт меню и открывает выбранную пользователем страницу."""
    st.title("🚗 Car Price Prediction")
    st.write("EDA, прогноз стоимости автомобиля и объяснение Ridge-модели.")

    # Явная проверка отсутствующих файлов облегчает диагностику деплоя.
    if not MODEL_PATH.exists():
        st.error("Не найден model.pickle. Выполните экспорт из ноутбука.")
        st.stop()

    bundle = get_model()
    page = st.sidebar.radio(
        "Раздел",
        ["EDA", "Прогноз цены", "Коэффициенты модели"],
    )

    if page == "EDA":
        if EDA_PATH.exists():
            show_eda()
        else:
            st.error("Не найден eda_data.csv. Экспортируйте данные из ноутбука.")
    elif page == "Прогноз цены":
        st.header("2. Предсказание стоимости")
        show_csv_prediction(bundle)
        st.divider()
        show_form_prediction(bundle)
    else:
        show_coefficients(bundle)


# При прямом запуске Streamlit вызывается единственная точка входа.
if __name__ == "__main__":
    main()