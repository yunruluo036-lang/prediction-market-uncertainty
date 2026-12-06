import pandas as pd


def align_price(
    history,
    observation_ts,
    max_age_seconds=60,
    availability_lag_seconds=60
):
    """
    Return the most recent eligible historical price.

    A conservative availability lag is applied
    because historical aggregation semantics
    have not yet been independently verified.
    """

    rows = history.get("history", [])

    if not rows:
        return None

    df = pd.DataFrame(rows)

    df["t"] = pd.to_numeric(
        df["t"], errors="coerce"
    )

    df["p"] = pd.to_numeric(
        df["p"], errors="coerce"
    )

    df = df.dropna(subset=["t", "p"])

    df = df[df["p"].between(0, 1)]

    # Remove timestamps with conflicting prices.
    counts = df.groupby("t")["p"].transform(
        "nunique"
    )
    df = df[counts == 1]

    df = df.drop_duplicates(
        subset=["t", "p"]
    ).sort_values("t")

    df["available_ts"] = (
        df["t"] + availability_lag_seconds
    )

    eligible = df[
        df["available_ts"] <= observation_ts
    ]

    if eligible.empty:
        return None

    row = eligible.iloc[-1]

    age = observation_ts - row["available_ts"]

    if age > max_age_seconds:
        return None

    return {
        "price": float(row["p"]),
        "source_ts": int(row["t"]),
        "available_ts": int(row["available_ts"]),
        "age_seconds": int(age)
    }
