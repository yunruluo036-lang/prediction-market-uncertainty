import argparse
import time
from pathlib import Path

import pandas as pd

from src.data.client import PolymarketClient
from src.data.collector import collect_market


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--start",
        type=int,
        default=1790138100
    )

    parser.add_argument(
        "--count",
        type=int,
        default=12
    )

    args = parser.parse_args()

    if args.start % 300 != 0:
        parser.error("Start must align with 5 minutes.")

    if args.count < 1:
        parser.error("Count must be positive.")

    client = PolymarketClient()
    reports = []

    try:
        for i in range(args.count):

            start_ts = args.start + i * 300

            try:
                report = collect_market(
                    client, start_ts
                )

                reports.append(report)

                print(
                    f"[{i + 1}/{args.count}]",
                    report
                )

            except Exception as error:
                reports.append({
                    "slug": f"btc-updown-5m-{start_ts}",
                    "metadata": False,
                    "errors": str(error)
                })

                print(f"FAILED: {error}")

            time.sleep(1)

    finally:
        client.close()

        Path("reports").mkdir(exist_ok=True)

        pd.DataFrame(reports).to_csv(
            "reports/collection_report.csv",
            index=False
        )


if __name__ == "__main__":
    main()
