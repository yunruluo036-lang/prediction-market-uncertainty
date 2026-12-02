import math

from scipy.stats import norm


def estimate_probability(
    opening_price: float,
    current_price: float,
    volatility: float,
    seconds_remaining: float
) -> dict[str, float]:
    """
    Estimate binary outcome probabilities under a simplified
    Gaussian price-change model.

    volatility:
        Standard deviation of one-second price changes in USD.

    Assumptions:
        Zero drift, independent Gaussian increments,
        and constant volatility.
    """

    inputs = [
        opening_price,
        current_price,
        volatility,
        seconds_remaining
    ]

    if not all(math.isfinite(x) for x in inputs):
        raise ValueError("Inputs must be finite.")

    if opening_price <= 0 or current_price <= 0:
        raise ValueError("Prices must be positive.")

    if volatility <= 0:
        raise ValueError("Volatility must be positive.")

    if seconds_remaining <= 0:
        raise ValueError("Remaining time must be positive.")

    price_difference = current_price - opening_price

    future_std = volatility * math.sqrt(seconds_remaining)

    z_score = price_difference / future_std

    probability_up = float(norm.cdf(z_score))

    return {
        "up": probability_up,
        "down": 1.0 - probability_up
    }


if __name__ == "__main__":
    result = estimate_probability(
        opening_price=90000,
        current_price=90010,
        volatility=5,
        seconds_remaining=120
    )

    print(result)
