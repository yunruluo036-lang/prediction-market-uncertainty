import numpy as np
import pandas as pd

POOL = ['Normalized Market', 'Logistic Regression', 'Gradient Boosting']
KEY = ['market_id', 'observation_time']


def prepare(df, split):
    d = df.loc[(df['split'] == split) & df['model'].isin(POOL)].copy()
    if d.empty: raise ValueError(f'Empty {split}')
    d['observation_time'] = pd.to_datetime(d['observation_time'], utc=True, errors='raise')
    d['end_time'] = pd.to_datetime(d['end_time'], utc=True, errors='raise')
    cols = KEY + ['end_time','actual_outcome','up_price','down_price','model','probability_up']
    if d[cols].isna().any().any(): raise ValueError('Missing data')
    if d.duplicated(KEY + ['model']).any(): raise ValueError('Duplicate forecasts')
    for col in ['up_price','down_price','probability_up']:
        d[col] = pd.to_numeric(d[col], errors='raise')
        if not d[col].between(0,1).all(): raise ValueError(f'Invalid {col}')
    if not d.actual_outcome.isin([0,1]).all(): raise ValueError('Invalid outcome')
    if (d.end_time <= d.observation_time).any(): raise ValueError('Invalid timing')
    meta = ['end_time','actual_outcome','up_price','down_price']
    g = d.groupby(KEY)
    if (g[meta].nunique() != 1).any().any(): raise ValueError('Inconsistent metadata')
    w = d.pivot(index=KEY, columns='model', values='probability_up').reindex(columns=POOL)
    if w.isna().any().any(): raise ValueError('Incomplete model panel')
    w = w.join(g[meta].first()).reset_index().sort_values('observation_time').reset_index(drop=True)
    if w.market_id.duplicated().any() or w.observation_time.duplicated().any(): raise ValueError('Duplicate market or time')
    return w


def eligibility(val, tolerance=0.01):
    # Absolute Brier tolerance, fixed before running; exploratory, not a significance test.
    if not np.isfinite(tolerance) or tolerance < 0: raise ValueError('Invalid tolerance')
    y = val.actual_outcome.to_numpy()
    rows = []
    for m in POOL:
        p = val[m].to_numpy(); q = np.clip(p,1e-8,1-1e-8)
        rows.append({'model':m,'brier':np.mean((p-y)**2), 'log_loss':-np.mean(y*np.log(q)+(1-y)*np.log1p(-q))})
    r = pd.DataFrame(rows)
    r['gap_vs_market'] = r.brier-r.loc[r.model==POOL[0],'brier'].iloc[0]
    r['eligible'] = r.gap_vs_market <= tolerance
    return r


def entropy(p):
    p = np.asarray(p,dtype=float)
    q = np.clip(p,1e-15,1-1e-15)
    return -p*np.log2(q)-(1-p)*np.log2(1-q)


def summarize(w, models):
    if not models or len(set(models)) != len(models) or not set(models)<=set(POOL): raise ValueError('Invalid model set')
    p = w[models].to_numpy(dtype=float)
    if not np.isfinite(p).all() or ((p<0)|(p>1)).any(): raise ValueError('Invalid probability')
    out = w.copy()
    out['candidate_count'] = len(models)
    out['p_lower'] = p.min(axis=1); out['p_upper'] = p.max(axis=1)
    out['p_mean'] = p.mean(axis=1)
    out['range_width'] = out.p_upper-out.p_lower
    out['direction_disagreement'] = (out.p_lower<.5)&(out.p_upper>=.5)
    out['within_entropy'] = entropy(p).mean(axis=1)
    out['total_entropy'] = entropy(out.p_mean)
    out['between_entropy'] = np.maximum(0,out.total_entropy-out.within_entropy)
    return out


def block_mean_ci(values, block=12, draws=2000, seed=42):
    x=np.asarray(values,dtype=float)
    if x.ndim != 1 or not np.isfinite(x).all() or not 1<=block<=len(x) or draws<2: raise ValueError('Invalid bootstrap inputs')
    rng=np.random.default_rng(seed)
    starts=rng.integers(0,len(x)-block+1,size=(draws,int(np.ceil(len(x)/block))))
    indices=(starts[:,:,None]+np.arange(block)).reshape(draws,-1)[:,:len(x)]
    means=x[indices].mean(axis=1)
    lo,hi=np.quantile(means,[.025,.975])
    return float(x.mean()),float(lo),float(hi)
