"""Проверки всего пути от исходного CSV до прогноза Ridge."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from inference import (
    extract_number,
    get_coefficients,
    load_bundle,
    parse_torque,
    predict_prices,
    prepare_features,
)


# Корень проекта определяется относительно расположения тестового файла.
ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def bundle():
    """Не перечитываем тяжёлый pickle перед каждым тестом."""
    return load_bundle(ROOT / "model.pickle")


@pytest.fixture(scope="module")
def sample():
    """Читаем пример, экспортированный из настоящего test-датасета."""
    return pd.read_csv(ROOT / "sample_input.csv")


def test_extract_number():
    """Проверяем строки с числами и отсутствие чисел."""
    assert extract_number("23.4 kmpl") == 23.4
    assert extract_number("1248 CC") == 1248.0
    assert np.isnan(extract_number(None))
    assert np.isnan(extract_number("unknown"))


def test_parse_torque():
    """Проверяем Nm, диапазон оборотов и перевод kgm."""
    assert parse_torque("190Nm@2000rpm") == (190.0, 2000.0)
    assert parse_torque("250Nm@1500-2500rpm") == (250.0, 2500.0)
    assert np.isclose(parse_torque("22.4 kgm at 1750 rpm")[0], 22.4 * 9.80665)


def test_features_match_training_schema(sample, bundle):
    """Прогноз не должен падать из-за другого порядка / набора колонок."""
    features = prepare_features(sample, bundle)
    assert features.columns.tolist() == bundle["feature_columns"]
    assert features.shape == (len(sample), 27)
    assert features.notna().all().all()


def test_predict_all_rows_and_no_mutation(sample, bundle):
    """Проверяем длину и конечность прогноза и неизменность входа."""
    before = sample.copy(deep=True)
    predicted = predict_prices(sample, bundle)
    assert len(predicted) == len(sample)
    assert np.isfinite(predicted).all()
    pd.testing.assert_frame_equal(sample, before)


def test_target_never_used(sample, bundle):
    """Наличие selling_price в CSV не должно менять прогноз."""
    original = predict_prices(sample, bundle)
    with_target = sample.copy()
    with_target["selling_price"] = 99999999
    np.testing.assert_allclose(original, predict_prices(with_target, bundle))


def test_missing_column_produces_clear_error(sample, bundle):
    """Отсутствие обязательного поля выявляется ДО вызова sklearn."""
    with pytest.raises(ValueError, match="отсутствуют признаки"):
        predict_prices(sample.drop(columns="name"), bundle)


def test_coefficients_match_encoded_features(bundle):
    """Модель должна отдавать один вес на один кодированный признак."""
    weights = get_coefficients(bundle)
    assert len(weights) > 0
    assert weights.index.is_unique
    assert np.isfinite(weights.to_numpy()).all()


def test_saved_model_matches_notebook_predictions(sample, bundle):
    """Главный контракт: сохранённая модель воспроизводит output ноутбука."""
    # Эталон экспортируется из predictions['Ridge_log_target']['test'].
    expected = pd.read_csv(ROOT / "reference_predictions.csv")["predicted_price"].to_numpy()
    actual = predict_prices(sample, bundle)
    np.testing.assert_allclose(actual, expected, rtol=1e-8, atol=1e-4)

