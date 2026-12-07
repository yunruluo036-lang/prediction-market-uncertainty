import json
from pathlib import Path

import pandas as pd

from src.data.alignment import align_price
from src.data.storage import load_raw, save_dataset


def parse_list(value):
    if isinstance(value, str):
        return json.loads(value)
    return value or []


def utc_timestamp(value):
    return pd.to_datetime(
        value, unit="s", utc=True
    )


def extract_label(market, resolution):

    if market.get("closed") is not True:
        return None

    outcomes = [
        str(x).lower()
        for x in parse_list(market.get("outcomes"))
    ]

    if len(outcomes) != 2:
        return None

    if set(outcomes) != {"up", "down"}:
        return None

    prices = [
        float(x)
        for x in parse_list(market.get("outcomePrices"))
    ]

    if sorted(prices) != [0.0, 1.0]:
        return None

    rows = resolution.get("data", [])

    condition = str(
        market.get("conditionId", "")
    ).lower()

    matches = [
        row for row in rows
        if str(
            row.get("condition_id", "")
        ).lower() == condition
    ]

    if len(matches) != 1:
        return None

    row = matches[0]

    if not row.get("resolved_at"):
        return None

    payouts = row.get("payouts") or []

    if len(payouts) != 2:
        return None

    payouts = [float(x) for x in payouts]

    if min(payouts) != 0 or max(payouts) <= 0:
        return None

    winner_index = payouts.index(max(payouts))

    if prices[winner_index] != 1.0:
        return None

    return int(outcomes[winner_index] == "up")


def main():

    records = []
    skipped = []

    for path in sorted(
        Path("data/raw/markets").glob("*.json")
    ):

        slug = path.stem

        try:
            market = load_raw("markets", slug)

            start_ts = int(slug.rsplit("-", 1)[1])
            end_ts = start_ts + 300
            observation_ts = end_ts - 120

            reported_end = pd.to_datetime(
                market["endDate"],
                utc=True
            )

            if reported_end != utc_timestamp(end_ts):
                raise ValueError("Market end mismatch.")

            up_history = load_raw(
                "prices", f"{slug}_up"
            )

            down_history = load_raw(
                "prices", f"{slug}_down"
            )

            resolution = load_raw(
                "resolutions", slug
            )

            up = align_price(
                up_history, observation_ts
            )

            down = align_price(
                down_history, observation_ts
            )

            label = extract_label(
                market, resolution
            )

            if up is None or down is None:
                raise ValueError(
                    "Missing eligible market prices."
                )

            if label is None:
                raise ValueError(
                    "Outcome not independently verified."
                )

            if min(
                up["source_ts"], down["source_ts"]
            ) < start_ts:
                raise ValueError(
                    "Price precedes market opening."
                )

            description = market.get(
                "description", ""
            ) or ""

            records.append({
                "market_id": market["id"],
                "slug": slug,
                "protocol_version": market.get("version"),
                "start_time": utc_timestamp(start_ts),
                "end_time": utc_timestamp(end_ts),
                "observation_time": utc_timestamp(
                    observation_ts
                ),
                "up_price": up["price"],
                "down_price": down["price"],
                "up_source_ts": utc_timestamp(
                    up["source_ts"]
                ),
                "down_source_ts": utc_timestamp(
                    down["source_ts"]
                ),
                "up_age_seconds": up["age_seconds"],
                "down_age_seconds": down["age_seconds"],
                "seconds_remaining": 120,
                "settlement_description": description,
                "btc_open": None,
                "btc_current": None,
                "btc_data_source": "unavailable",
                "outcome_up": label
            })

        except Exception as error:
            skipped.append({
                "slug": slug,
                "reason": str(error)
            })

    Path("reports").mkdir(exist_ok=True)

    pd.DataFrame(
        skipped,
        columns=["slug", "reason"]
    ).to_csv(
        "reports/skipped_markets.csv",
        index=False
    )

    print("Valid samples:", len(records))
    print("Skipped markets:", len(skipped))

    if not records:
        print("No validated dataset generated.")
        return

    df = pd.DataFrame(records)

    df = df.drop_duplicates(
        subset=["market_id", "observation_time"]
    ).sort_values("observation_time")

    save_dataset(df, "market_observations")

    print(df.head().to_string())


if __name__ == "__main__":
    main()
