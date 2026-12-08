from src.data.alignment import align_price


def test_no_future_data():

    history = {
        "history": [
            {"t": 100, "p": 0.4},
            {"t": 130, "p": 0.8}
        ]
    }

    result = align_price(
        history,
        observation_ts=120,
        availability_lag_seconds=0
    )

    assert result["price"] == 0.4
    assert result["source_ts"] == 100


def test_stale_data():

    history = {
        "history": [
            {"t": 100, "p": 0.5}
        ]
    }

    result = align_price(
        history,
        observation_ts=200,
        max_age_seconds=60,
        availability_lag_seconds=0
    )

    assert result is None


def test_empty_history():

    result = align_price(
        {"history": []},
        observation_ts=120
    )

    assert result is None


def test_invalid_price():

    history = {
        "history": [
            {"t": 100, "p": 1.5}
        ]
    }

    result = align_price(
        history,
        observation_ts=120,
        availability_lag_seconds=0
    )

    assert result is None


def test_availability_lag():

    history = {
        "history": [
            {"t": 100, "p": 0.4},
            {"t": 150, "p": 0.8}
        ]
    }

    result = align_price(
        history,
        observation_ts=180,
        availability_lag_seconds=60
    )

    assert result["price"] == 0.4


def test_conflicting_duplicates():

    history = {
        "history": [
            {"t": 100, "p": 0.4},
            {"t": 100, "p": 0.8}
        ]
    }

    result = align_price(
        history,
        observation_ts=120,
        availability_lag_seconds=0
    )

    assert result is None
