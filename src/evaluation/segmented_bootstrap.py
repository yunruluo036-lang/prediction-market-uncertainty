"""Post-hoc, paired moving-block bootstrap on eligible contiguous segments."""
import numpy as np
import pandas as pd

STEP = pd.Timedelta(minutes=5)


def segments(times):
    t = pd.DatetimeIndex(pd.to_datetime(times, utc=True))
    if not len(t) or t.hasnans or t.has_duplicates or not t.is_monotonic_increasing:
        raise ValueError('Times must be nonempty, unique and sorted')
    gaps = np.diff(t.asi8)
    # Use explicit nanosecond conversion, independent of pandas timestamp resolution.
    gaps = np.diff(t.to_numpy(dtype='datetime64[ns]').astype('int64'))
    if np.any(gaps % STEP.value):
        raise ValueError('Times not on a common five-minute grid')
    return np.split(np.arange(len(t)), np.flatnonzero(gaps != STEP.value)+1)


def diagnose(times, start, end):
    t = pd.DatetimeIndex(pd.to_datetime(times, utc=True))
    seg = segments(t)
    expected = pd.date_range(pd.Timestamp(start)+pd.Timedelta(minutes=3), pd.Timestamp(end), freq='5min', inclusive='left')
    if not t.isin(expected).all():
        raise ValueError('Observation outside frozen grid')
    missing = expected.difference(t)
    gaps = [dict(first_missing=missing[s[0]],last_missing=missing[s[-1]],missing_markets=len(s)) for s in segments(missing)] if len(missing) else []
    runs = [dict(segment=i+1,first=t[s[0]],last=t[s[-1]],markets=len(s)) for i,s in enumerate(seg)]
    return missing, pd.DataFrame(gaps,columns=['first_missing','last_missing','missing_markets']),pd.DataFrame(runs)


def coverage(times, block):
    if not isinstance(block,int) or block<1: raise ValueError('Invalid block')
    runs=segments(times)
    eligible=[s for s in runs if len(s)>=block]
    n=sum(map(len,eligible))
    return dict(block=block, observed=len(times), eligible_markets=n, excluded_short_segments=len(times)-n, eligible_segments=len(eligible), total_segments=len(runs), coverage_observed=n/len(times), possible_blocks=sum(len(s)-block+1 for s in eligible)),eligible


def segmented_ci(delta,times,block=12,draws=2000,seed=42):
    """Resample within each retained segment; preserve segment sample sizes.
    Target is the retained subset, conditional on observed segments; short runs excluded.
    No cross-gap or wrap-around blocks. Percentile CI is exploratory.
    """
    x=np.asarray(delta,dtype=float)
    if x.ndim!=1 or len(x)!=len(times) or not np.isfinite(x).all() or draws<2: raise ValueError('Invalid inputs')
    c,runs=coverage(times,block)
    n=c['eligible_markets']; full=float(x.mean())
    base=dict(**c,full_mean=full,mean=np.nan,lower=np.nan,upper=np.nan,status='insufficient eligible blocks')
    if not n: return base
    base['mean']=float(np.concatenate([x[s] for s in runs]).mean())
    # Segments exactly one block long have no within-segment resampling variation.
    if n<2*block or not any(len(s)>block for s in runs): return base
    rng=np.random.default_rng(seed); sums=np.zeros(draws)
    for s in runs:
        v=x[s]; k=len(v); q,r=divmod(k,block)
        starts=rng.integers(0,k-block+1,size=(draws,q+(r>0)))
        # Prefix sums avoid materializing all resampled observations.
        prefix=np.r_[0.,np.cumsum(v)]
        sums+=(prefix[starts[:,:q]+block]-prefix[starts[:,:q]]).sum(axis=1)
        if r: sums+=prefix[starts[:,-1]+r]-prefix[starts[:,-1]]
    lo,hi=np.quantile(sums/n,[.025,.975])
    base.update(lower=float(lo),upper=float(hi),status='ok' if c['coverage_observed']>=.90 else 'low coverage; exploratory')
    return base
