import json
from pathlib import Path
from datetime import datetime, timezone


RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")


def save_raw(data, category, filename):
    folder = RAW_DIR / category
    folder.mkdir(parents=True, exist_ok=True)

    path = folder / f"{filename}.json"

    payload = {
        "retrieved_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "data": data
    }

    temporary_path = path.with_suffix(".tmp")

    with temporary_path.open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(
            payload,
            file,
            ensure_ascii=False,
            indent=2
        )

    temporary_path.replace(path)

    return path


def load_raw(category, filename):
    path = RAW_DIR / category / f"{filename}.json"

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)["data"]


def save_dataset(df, filename):
    PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    csv_path = PROCESSED_DIR / f"{filename}.csv"
    parquet_path = (
        PROCESSED_DIR / f"{filename}.parquet"
    )

    df.to_csv(csv_path, index=False)
    df.to_parquet(parquet_path, index=False)

    return csv_path, parquet_path
