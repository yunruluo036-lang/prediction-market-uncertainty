import pytest

from src.models.gaussian import estimate_probability


def test_equal_prices():
    result = estimate_probability(
        90000, 90000, 5, 120
    )

    assert result["up"] == pytest.approx(0.5)
    assert result["down"] == pytest.approx(0.5)


def test_positive_difference():
    result = estimate_probability(
        90000, 90010, 5, 120
    )

    assert result["up"] > 0.5


def test_negative_difference():
    result = estimate_probability(
        90000, 89990, 5, 120
    )

    assert result["up"] < 0.5


def test_probabilities_sum_to_one():
    result = estimate_probability(
        90000, 90010, 5, 120
    )

    assert result["up"] + result["down"] == pytest.approx(1)


def test_invalid_volatility():
    with pytest.raises(ValueError):
        estimate_probability(
            90000, 90010, 0, 120
        )


def test_invalid_remaining_time():
    with pytest.raises(ValueError):
        estimate_probability(
            90000, 90010, 5, 0
        )


def test_invalid_price():
    with pytest.raises(ValueError):
        estimate_probability(
            -90000, 90010, 5, 120
        )


def test_nonfinite_input():
    with pytest.raises(ValueError):
        estimate_probability(
            90000, float("nan"), 5, 120
        )
