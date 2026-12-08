import json
import time

from src.data.client import PolymarketClient
from src.data.storage import save_raw


def parse_list(value):
    if isinstance(value, str):
        return json.loads(value)
    return value or []


def collect_market(client, start_ts):

    slug = f"btc-updown-5m-{start_ts}"
    end_ts = start_ts + 300

    market = client.get_market(slug)

    save_raw(market, "markets", slug)

    outcomes = parse_list(market.get("outcomes"))

    assets = (
        parse_list(market.get("positionIds"))
        or parse_list(market.get("clobTokenIds"))
    )

    if len(assets) != len(outcomes):
        raise ValueError("Invalid asset mapping.")

    report = {
        "slug": slug,
        "metadata": True,
        "up_records": 0,
        "down_records": 0,
        "resolution_records": 0,
        "errors": []
    }

    for outcome, asset in zip(outcomes, assets):

        try:
            history = client.get_price_history(
                asset,
                start_ts,
                end_ts,
                fidelity=1
            )

            save_raw(
                history,
                "prices",
                f"{slug}_{outcome.lower()}"
            )

            report[f"{outcome.lower()}_records"] = len(
                history.get("history", [])
            )

        except Exception as error:
            report["errors"].append(str(error))

        time.sleep(0.5)

    try:
        resolution = client.get_resolution(
            market["conditionId"]
        )

        save_raw(
            resolution,
            "resolutions",
            slug
        )

        report["resolution_records"] = len(
            resolution.get("data", [])
        )

    except Exception as error:
        report["errors"].append(str(error))

    return report
