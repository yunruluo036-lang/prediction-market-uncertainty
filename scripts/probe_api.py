import json

from src.data.client import PolymarketClient
from src.data.storage import save_raw


SLUG = "btc-updown-5m-1790138100"


def parse_list(value):
    if isinstance(value, str):
        return json.loads(value)
    return value or []


def main():
    client = PolymarketClient()

    try:
        market = client.get_market(SLUG)
        save_raw(market, "markets", SLUG)

        print("\n--- MARKET METADATA ---")

        fields = [
            "id", "slug", "question",
            "conditionId", "version",
            "outcomes", "outcomePrices",
            "startDate", "endDate",
            "closed", "umaResolutionStatus",
            "description"
        ]

        for field in fields:
            print(f"{field}: {market.get(field)}")

        outcomes = parse_list(
            market.get("outcomes")
        )

        assets = (
            parse_list(market.get("positionIds"))
            or parse_list(market.get("clobTokenIds"))
        )

        if len(outcomes) != len(assets):
            raise ValueError(
                "Outcome and asset counts differ."
            )

        start_ts = int(SLUG.rsplit("-", 1)[1])
        end_ts = start_ts + 300

        print("\n--- PRICE HISTORY ---")

        for outcome, asset in zip(outcomes, assets):
            try:
                history = client.get_price_history(
                    asset, start_ts, end_ts
                )

                save_raw(
                    history,
                    "prices",
                    f"{SLUG}_{outcome.lower()}"
                )

                rows = history.get("history", [])

                print(f"{outcome}: {len(rows)} records")
                print(rows[:3])

            except Exception as error:
                print(f"{outcome}: FAILED - {error}")

        print("\n--- RESOLUTION ---")

        try:
            resolution = client.get_resolution(
                market["conditionId"]
            )

            save_raw(
                resolution,
                "resolutions",
                SLUG
            )

            print(json.dumps(resolution, indent=2))

        except Exception as error:
            print(f"Resolution FAILED: {error}")

    finally:
        client.close()


if __name__ == "__main__":
    main()
