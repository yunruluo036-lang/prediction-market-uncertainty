import numpy as np


class HistoricalFrequencyModel:

    def __init__(self):
        self.probability_ = None

    def fit(self, y):

        y = np.asarray(y)

        if len(y) == 0:
            raise ValueError("Empty training labels.")

        if not np.isin(y, [0, 1]).all():
            raise ValueError("Invalid labels.")

        # Laplace smoothing
        self.probability_ = (
            y.sum() + 1
        ) / (
            len(y) + 2
        )

        return self

    def predict_proba(self, X):

        if self.probability_ is None:
            raise ValueError("Model is not fitted.")

        p = np.full(
            len(X),
            self.probability_
        )

        return np.column_stack(
            [1 - p, p]
        )


def market_baseline(df):

    return df["market_probability"].to_numpy()


def raw_market_baseline(df):

    return df["up_price"].to_numpy()


def random_baseline(df):

    return np.full(len(df), 0.5)
