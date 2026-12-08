import numpy as np
import pandas as pd


FEATURE_COLUMNS = [
    "up_price",
    "down_price",
    "market_probability",
    "price_difference",
    "price_sum_gap",
    "market_confidence",
    "market_entropy",
    "up_age_seconds",
    "down_age_seconds",
    "hour_sin",
    "hour_cos"
]


def build_features(df):

    df = df.copy()

    required = [
        "market_id",
        "observation_time",
        "end_time",
        "up_source_ts",
        "down_source_ts",
        "up_price",
        "down_price",
        "up_age_seconds",
        "down_age_seconds",
        "outcome_up"
    ]

    missing = set(required) - set(df.columns)

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    for column in [
        "observation_time",
        "end_time",
        "up_source_ts",
        "down_source_ts"
    ]:
        df[column] = pd.to_datetime(
            df[column], utc=True, errors="raise"
        )

    if df[required].isna().any().any():
        raise ValueError("Missing required values.")

    df = df.sort_values(
        "observation_time"
    ).reset_index(drop=True)

    if df["market_id"].duplicated().any():
        raise ValueError("Duplicate market IDs.")

    if df["observation_time"].duplicated().any():
        raise ValueError("Duplicate observation times.")

    if (
        df["end_time"] <= df["observation_time"]
    ).any():
        raise ValueError("Invalid market time.")

    for column in ["up_source_ts", "down_source_ts"]:
        if (
            df[column] > df["observation_time"]
        ).any():
            raise ValueError("Future price data detected.")

    for column in ["up_price", "down_price"]:
        df[column] = pd.to_numeric(
            df[column], errors="raise"
        )

        if not df[column].between(0, 1).all():
            raise ValueError("Invalid contract price.")

    if not df["outcome_up"].isin([0, 1]).all():
        raise ValueError("Invalid binary target.")

    for column in [
        "up_age_seconds", "down_age_seconds"
    ]:
        df[column] = pd.to_numeric(
            df[column], errors="raise"
        )

        if (df[column] < 0).any():
            raise ValueError("Negative data age.")

    price_sum = df["up_price"] + df["down_price"]

    if (price_sum <= 0).any():
        raise ValueError("Invalid total price.")

    df["market_probability"] = (
        df["up_price"] / price_sum
    )

    df["price_difference"] = (
        df["up_price"] - df["down_price"]
    )

    df["price_sum_gap"] = price_sum - 1

    df["market_confidence"] = (
        df["market_probability"] - 0.5
    ).abs()

    p = df["market_probability"].clip(
        1e-8, 1 - 1e-8
    )

    df["market_entropy"] = -(
        p * np.log2(p)
        + (1 - p) * np.log2(1 - p)
    )

    hour = (
        df["observation_time"].dt.hour
        + df["observation_time"].dt.minute / 60
    )

    df["hour_sin"] = np.sin(
        2 * np.pi * hour / 24
    )

    df["hour_cos"] = np.cos(
        2 * np.pi * hour / 24
    )

    if not np.isfinite(
        df[FEATURE_COLUMNS].to_numpy(dtype=float)
    ).all():
        raise ValueError("Non-finite features.")

    return df
