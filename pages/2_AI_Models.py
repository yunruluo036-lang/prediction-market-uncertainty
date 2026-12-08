from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from sklearn.calibration import calibration_curve


st.set_page_config(
    page_title="AI Models | MarketLens AI",
    layout="wide"
)

st.title("MarketLens AI")
st.subheader("Machine Learning Probability Models")

st.caption(
    "Historical out-of-sample analysis · "
    "Research only · No live trading"
)


REPORT_DIR = Path("reports/phase4")

metrics_path = REPORT_DIR / "model_metrics.csv"

predictions_path = (
    REPORT_DIR / "predictions.parquet"
)

if not (
    metrics_path.exists()
    and predictions_path.exists()
):

    st.warning(
        "Train the models first: "
        "python -m scripts.train_models"
    )

    st.stop()


metrics = pd.read_csv(metrics_path)

predictions = pd.read_parquet(
    predictions_path
)

predictions["observation_time"] = (
    pd.to_datetime(
        predictions["observation_time"],
        utc=True
    )
)


split = st.sidebar.selectbox(
    "Evaluation dataset",
    ["test", "validation"]
)

selected_metrics = metrics[
    metrics["split"] == split
].copy()

selected_predictions = predictions[
    predictions["split"] == split
].copy()

selected_metrics = (
    selected_metrics.sort_values(
        "brier_score"
    )
)


st.header("Model Performance Overview")

best = selected_metrics.iloc[0]

market = selected_metrics[
    selected_metrics["model"]
    == "Normalized Market"
].iloc[0]

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Evaluated Markets",
    int(best["samples"])
)

col2.metric(
    "Lowest Brier Score",
    f"{best['brier_score']:.4f}"
)

col3.metric(
    "Lowest-Brier Model",
    best["model"]
)

skill = (
    1 - best["brier_score"]
    / market["brier_score"]
    if market["brier_score"] > 0
    else np.nan
)

col4.metric(
    "Brier Skill vs Market",
    f"{skill:.2%}"
)


st.dataframe(
    selected_metrics[
        [
            "model",
            "samples",
            "accuracy",
            "brier_score",
            "log_loss",
            "roc_auc",
            "calibration_bias"
        ]
    ],
    use_container_width=True
)


st.header("Brier Score Comparison")

st.bar_chart(
    selected_metrics.set_index("model")[
        "brier_score"
    ]
)


st.header("Probability Calibration")

st.caption(
    "A calibration curve compares predicted "
    "probabilities with observed frequencies."
)

available_models = (
    selected_predictions["model"]
    .unique()
    .tolist()
)

chosen_models = st.multiselect(
    "Choose models",
    options=available_models,
    default=[
        name for name in [
            "Normalized Market",
            "Logistic Regression",
            "Gradient Boosting"
        ]
        if name in available_models
    ]
)

fig, ax = plt.subplots(figsize=(4, 3))

ax.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Perfect calibration"
)

for name in chosen_models:

    subset = selected_predictions[
        selected_predictions["model"] == name
    ]

    actual, predicted = calibration_curve(
        subset["actual_outcome"],
        subset["probability_up"],
        n_bins=5,
        strategy="quantile"
    )

    ax.plot(
        predicted,
        actual,
        marker="o",
        label=name
    )

ax.set_xlabel("Mean predicted probability")
ax.set_ylabel("Observed frequency")
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.legend()
ax.grid(alpha=0.2)

st.pyplot(fig)
plt.close(fig)


st.header("Probability Predictions Over Time")

timeline = selected_predictions.pivot(
    index="observation_time",
    columns="model",
    values="probability_up"
)

if chosen_models:
    st.line_chart(
        timeline[chosen_models]
    )


st.header("Individual Market Analysis")

market_ids = (
    selected_predictions["market_id"]
    .unique()
    .tolist()
)

selected_id = st.selectbox(
    "Select historical market",
    market_ids
)

market_data = selected_predictions[
    selected_predictions["market_id"]
    == selected_id
].copy()

st.write(
    "Observation:",
    market_data["observation_time"].iloc[0]
)

actual_outcome = (
    market_data["actual_outcome"].iloc[0]
)

st.write(
    "Historical outcome:",
    "Up" if actual_outcome == 1 else "Down"
)

st.bar_chart(
    market_data.set_index("model")[
        "probability_up"
    ]
)

st.dataframe(
    market_data[
        ["model", "probability_up"]
    ],
    use_container_width=True
)


st.warning(
    "These are historical model estimates, "
    "not verified true probabilities. "
    "Model rankings are descriptive and "
    "may not generalize to future markets."
)

st.info(
    "Independent BTC price data is not used "
    "in this version. All ML models use "
    "prediction-market-derived features."
)
