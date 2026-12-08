"""Offline evaluation only. Payoffs are hypothetical dollars per fixed share."""
import numpy as np
import pandas as pd


def risk_metrics(payoffs):
    x = np.asarray(payoffs, dtype=float)
    if x.ndim != 1 or not len(x) or not np.isfinite(x).all():
        raise ValueError('Invalid payoff series')
    path = np.r_[0., np.cumsum(x)]
    drawdown = np.maximum.accumulate(path) - path
    return dict(max_drawdown=float(drawdown.max()), payoff_std=float(x.std()),
                downside_deviation=float(np.sqrt(np.mean(np.minimum(x, 0)**2))),
                loss_market_rate=float(np.mean(x < 0)))


def paired_block_ci(delta, times, block=12, draws=2000, seed=42):
    """Paired difference; blocks never cross missing five-minute observations."""
    x = np.asarray(delta, dtype=float)
    t = pd.DatetimeIndex(pd.to_datetime(times, utc=True))
    if len(x) != len(t) or x.ndim != 1 or not np.isfinite(x).all() or t.hasnans or not t.is_monotonic_increasing or t.has_duplicates or not 1 <= block <= len(x) or draws < 2:
        raise ValueError('Invalid bootstrap inputs')
    gaps = np.r_[0, np.cumsum(np.diff(t.to_numpy(dtype="datetime64[ns]")) != np.timedelta64(300, "s"))]
    starts = np.arange(len(x)-block+1)
    starts = starts[gaps[starts] == gaps[starts+block-1]]
    # Do not silently drop observations from the resampling population.
    covered = np.zeros(len(x)+1, dtype=int)
    np.add.at(covered, starts, 1); np.add.at(covered, starts+block, -1)
    if not len(starts) or np.any(np.cumsum(covered)[:-1] == 0):
        return dict(mean=float(x.mean()), lower=np.nan, upper=np.nan, status='insufficient contiguous coverage')
    rng = np.random.default_rng(seed)
    means = []
    for _ in range(draws):
        s = rng.choice(starts, size=int(np.ceil(len(x)/block)))
        idx = (s[:,None]+np.arange(block)).ravel()[:len(x)]
        means.append(x[idx].mean())
    lo, hi = np.quantile(means,[.025,.975])
    return dict(mean=float(x.mean()), lower=float(lo), upper=float(hi), status='ok')


def rule_signature(version, description):
    """Conservative matching: ignore explicit clock/calendar labels, not rule numbers."""
    import re, hashlib
    text = str(description).casefold()
    text = re.sub(r'\b(?:january|february|march|april|may|june|july|august|september|october|november|december)\s+\d{1,2}(?:,\s*20\d{2})?\b', '<date>', text)
    text = re.sub(r'\b20\d{2}-\d{2}-\d{2}\b', '<date>', text)
    text = re.sub(r'\b\d{1,2}:\d{2}(?:\s*[ap]m)?\b', '<clock>', text)
    text = ' '.join(text.split())
    return hashlib.sha256((str(version)+'|'+text).encode()).hexdigest()


def audit_overlap(development, holdout, start, end):
    a = pd.to_datetime(development.end_time, utc=True)
    t = pd.to_datetime(holdout.observation_time, utc=True)
    if holdout.empty or t.hasnans or a.hasnans or t.duplicated().any() or holdout.market_id.astype(str).duplicated().any():
        raise ValueError('Missing or duplicate holdout observations')
    if set(development.market_id.astype(str)) & set(holdout.market_id.astype(str)) or a.max() >= t.min():
        raise ValueError('Development/holdout overlap')
    if (t < start).any() or (t >= end).any():
        raise ValueError('Outside frozen window')
