from pathlib import Path
import json
import hashlib

import joblib
import numpy as np
import pandas as pd
import sklearn

from src.features.engineering import (
    build_features,
    FEATURE_COLUMNS
)

from src.models.baselines import (
    HistoricalFrequencyModel,
    market_baseline,
    raw_market_baseline,
    random_baseline
)

from src.models.ml_models import get_models

from src.evaluation.metrics import evaluate_model


DATA_PATH = Path(
    "data/processed/market_observations.parquet"
)

REPORT_DIR = Path("reports/phase4")
MODEL_DIR = Path("models/phase4")


def chronological_split(df):

    n = len(df)

    if n < 100:
        raise ValueError(
            "At least 100 rows required "
            "for this engineering prototype."
        )

    train_end = int(n * 0.6)
    val_end = int(n * 0.8)

    train = df.iloc[:train_end].copy()
    validation = df.iloc[
        train_end:val_end
    ].copy()

    test = df.iloc[val_end:].copy()

    # Purge overlapping market intervals
    train = train[
        train["end_time"]
        < validation["observation_time"].min()
    ]

    validation = validation[
        validation["end_time"]
        < test["observation_time"].min()
    ]

    for name, split in [
        ("train", train),
        ("validation", validation),
        ("test", test)
    ]:
        if split.empty:
            raise ValueError(f"Empty {name} set.")

    return train, validation, test


def main():

    REPORT_DIR.mkdir(
        parents=True, exist_ok=True
    )

    MODEL_DIR.mkdir(
        parents=True, exist_ok=True
    )

    raw_df = pd.read_parquet(DATA_PATH)

    df = build_features(raw_df)

    train, validation, test = (
        chronological_split(df)
    )

    X_train = train[FEATURE_COLUMNS]
    y_train = train["outcome_up"].astype(int)

    if y_train.nunique() != 2:
        raise ValueError(
            "Training set needs both classes."
        )

    print("\n--- DATASET SPLIT ---")

    for name, split in [
        ("Train", train),
        ("Validation", validation),
        ("Test", test)
    ]:
        print(
            name,
            len(split),
            split["observation_time"].min(),
            split["observation_time"].max()
        )

    historical = (
        HistoricalFrequencyModel()
        .fit(y_train)
    )

    trained_models = get_models()

    for name, model in trained_models.items():

        print(f"\nTraining {name}...")

        model.fit(X_train, y_train)

        filename = (
            name.lower().replace(" ", "_")
            + ".joblib"
        )

        joblib.dump(
            model,
            MODEL_DIR / filename
        )

    joblib.dump(
        historical,
        MODEL_DIR / "historical_frequency.joblib"
    )

    metrics_records = []
    prediction_records = []

    for split_name, split in [
        ("validation", validation),
        ("test", test)
    ]:

        X = split[FEATURE_COLUMNS]
        y = split["outcome_up"].astype(int)

        predictions = {
            "Constant 50%":
                random_baseline(split),

            "Raw Market Price":
                raw_market_baseline(split),

            "Normalized Market":
                market_baseline(split),

            "Historical Frequency":
                historical.predict_proba(X)[:, 1]
        }

        for name, model in trained_models.items():

            predictions[name] = (
                model.predict_proba(X)[:, 1]
            )

        for name, p in predictions.items():

            result = evaluate_model(y, p)

            result["model"] = name
            result["split"] = split_name

            metrics_records.append(result)

            for i, row in enumerate(
                split.itertuples(index=False)
            ):

                prediction_records.append({
                    "market_id": row.market_id,
                    "slug": row.slug,

                    "observation_time":
                        row.observation_time,

                    "end_time": row.end_time,
                    "split": split_name,
                    "model": name,

                    "probability_up":
                        float(p[i]),

                    "actual_outcome":
                        int(row.outcome_up),

                    "up_price": row.up_price,
                    "down_price": row.down_price
                })

    metrics = pd.DataFrame(metrics_records)

    prediction_df = pd.DataFrame(
        prediction_records
    )

    metrics.to_csv(
        REPORT_DIR / "model_metrics.csv",
        index=False
    )

    prediction_df.to_csv(
        REPORT_DIR / "predictions.csv",
        index=False
    )

    prediction_df.to_parquet(
        REPORT_DIR / "predictions.parquet",
        index=False
    )

    # Save experiment metadata
    metadata = {
        "dataset_rows": len(df),
        "train_rows": len(train),
        "validation_rows": len(validation),
        "test_rows": len(test),

        "dataset_sha256": hashlib.sha256(
            DATA_PATH.read_bytes()
        ).hexdigest(),

        "features": FEATURE_COLUMNS,
        "sklearn_version": sklearn.__version__,

        "train_start": str(
            train["observation_time"].min()
        ),

        "train_end": str(
            train["observation_time"].max()
        ),

        "test_start": str(
            test["observation_time"].min()
        ),

        "test_end": str(
            test["observation_time"].max()
        ),

        "btc_data_used": False,

        "limitations": [
            "Market-based features only",
            "Actual label availability time not verified",
            "Historical price timestamps require audit",
            "Exploratory results, not trading performance"
        ]
    }

    with (
        REPORT_DIR / "experiment_metadata.json"
    ).open("w") as file:

        json.dump(
            metadata,
            file,
            indent=2
        )

    print("\n--- VALIDATION RESULTS ---")

    print(
        metrics[
            metrics["split"] == "validation"
        ].to_string(index=False)
    )

    print("\n--- TEST RESULTS ---")

    test_metrics = metrics[
        metrics["split"] == "test"
    ].sort_values("brier_score")

    print(
        test_metrics[
            [
                "model",
                "samples",
                "accuracy",
                "brier_score",
                "log_loss",
                "roc_auc"
            ]
        ].to_string(index=False)
    )

    print("\nResults saved to:", REPORT_DIR)


if __name__ == "__main__":
    main()
