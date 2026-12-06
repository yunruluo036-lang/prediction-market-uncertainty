import numpy as np

from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    log_loss,
    roc_auc_score
)


def evaluate_model(y_true, probabilities):

    y_true = np.asarray(y_true)
    probabilities = np.asarray(probabilities)

    if len(y_true) != len(probabilities):
        raise ValueError("Length mismatch.")

    if not np.isfinite(probabilities).all():
        raise ValueError("Invalid probabilities.")

    if not (
        (probabilities >= 0)
        & (probabilities <= 1)
    ).all():
        raise ValueError("Probability outside [0, 1].")

    p_safe = np.clip(
        probabilities, 1e-8, 1 - 1e-8
    )

    predictions = (
        probabilities >= 0.5
    ).astype(int)

    auc = (
        roc_auc_score(y_true, probabilities)
        if len(np.unique(y_true)) == 2
        else np.nan
    )

    return {
        "samples": len(y_true),

        "accuracy":
            accuracy_score(
                y_true, predictions
            ),

        "brier_score":
            brier_score_loss(
                y_true, probabilities
            ),

        "log_loss":
            log_loss(
                y_true,
                p_safe,
                labels=[0, 1]
            ),

        "roc_auc": auc,

        "mean_probability":
            float(probabilities.mean()),

        "actual_frequency":
            float(y_true.mean()),

        "calibration_bias":
            float(
                probabilities.mean()
                - y_true.mean()
            )
    }
