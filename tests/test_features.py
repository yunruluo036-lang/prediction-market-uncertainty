import pandas as pd
import pytest

from src.features.engineering import (
    build_features,
    FEATURE_COLUMNS
)

from src.models.baselines import (
    HistoricalFrequencyModel
)

from src.evaluation.metrics import (
    evaluate_model
)


def sample_data():

    return pd.DataFrame({
        "market_id": ["1"],

        "observation_time": [
            "2026-09-23 14:03:00+00:00"
        ],

        "end_time": [
            "2026-09-23 14:05:00+00:00"
        ],

        "up_source_ts": [
            "2026-09-23 14:02:00+00:00"
        ],

        "down_source_ts": [
            "2026-09-23 14:02:00+00:00"
        ],

        "up_price": [0.6],
        "down_price": [0.4],
        "up_age_seconds": [0],
        "down_age_seconds": [0],
        "outcome_up": [1]
    })


def test_feature_columns():

    result = build_features(sample_data())

    assert set(FEATURE_COLUMNS).issubset(
        result.columns
    )


def test_market_probability():

    result = build_features(sample_data())

    assert result[
        "market_probability"
    ].iloc[0] == pytest.approx(0.6)


def test_entropy():

    df = sample_data()

    df["up_price"] = 0.5
    df["down_price"] = 0.5

    result = build_features(df)

    assert result[
        "market_entropy"
    ].iloc[0] == pytest.approx(1.0)


def test_future_price_rejected():

    df = sample_data()

    df["up_source_ts"] = (
        "2026-09-23 14:04:00+00:00"
    )

    with pytest.raises(ValueError):

        build_features(df)


def test_duplicate_market_rejected():

    df = sample_data()

    df = pd.concat(
        [df, df],
        ignore_index=True
    )

    with pytest.raises(ValueError):

        build_features(df)


def test_invalid_price():

    df = sample_data()

    df["up_price"] = 1.5

    with pytest.raises(ValueError):

        build_features(df)


def test_historical_frequency():

    model = HistoricalFrequencyModel()

    model.fit([1, 0, 1, 0])

    result = model.predict_proba(
        [[0], [1]]
    )

    assert result[0, 1] == pytest.approx(0.5)


def test_perfect_brier_score():

    result = evaluate_model(
        [0, 1],
        [0.0, 1.0]
    )

    assert result[
        "brier_score"
    ] == pytest.approx(0)


def test_constant_probability_brier():

    result = evaluate_model(
        [0, 1],
        [0.5, 0.5]
    )

    assert result[
        "brier_score"
    ] == pytest.approx(0.25)
