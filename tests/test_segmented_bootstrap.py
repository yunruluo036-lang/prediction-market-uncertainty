import numpy as np
import pandas as pd
import pytest
from src.evaluation.segmented_bootstrap import segments,diagnose,coverage,segmented_ci
from scripts.phase71 import check_panel,harmonize,RULES


def times(offsets):
    return pd.Timestamp('2026-10-01 00:03',tz='UTC')+pd.to_timedelta(np.array(offsets)*5,unit='min')


def test_segments():
    assert [len(x) for x in segments(times([0,1,2,5,6,9]))]==[3,2,1]


def test_gap_diagnostics_edges():
    missing,gaps,runs=diagnose(times([1,2,4]),'2026-10-01T00:00Z','2026-10-01T00:30Z')
    assert list(missing)==list(times([0,3,5]))
    assert gaps.missing_markets.tolist()==[1,1,1]
    assert runs.markets.tolist()==[2,1]


def test_short_segments_explicit():
    c,_=coverage(times([0,1,2,3,4,5,6,7,10,11]),3)
    assert c['eligible_markets']==8 and c['excluded_short_segments']==2
    r=segmented_ci([1]*8+[100]*2,times([0,1,2,3,4,5,6,7,10,11]),3)
    assert r['mean']==1 and r['full_mean']==20.8 and r['lower']==1 and r['upper']==1


def test_no_cross_gap():
    t=times(list(range(10))+list(range(20,30)))
    r=segmented_ci([0]*10+[10]*10,t,3)
    assert r['mean']==r['lower']==r['upper']==5


def test_reproducibility():
    t=times(range(50)); x=np.sin(np.arange(50))
    assert segmented_ci(x,t,6)==segmented_ci(x,t,6)


def test_insufficient():
    r=segmented_ci([1,2,3],times([0,2,4]),6)
    assert r['eligible_markets']==0 and np.isnan(r['lower'])


def test_invalid_grid():
    with pytest.raises(ValueError): segments(times([0,0]))
    with pytest.raises(ValueError): segments(times([0,.5]))


def test_sign_and_panel():
    h=pd.DataFrame({'market_id':['a','b'],'observation_time':times([0,1])})
    d=pd.concat([h.assign(rule=r,fee=.02,payoff=-1. if r=='Ensemble EU' else 0.) for r in RULES],ignore_index=True)
    d=check_panel(d,h,fees=[.02]); s=d.groupby(['fee','rule']).payoff.agg(['mean','sum','size']).reset_index().rename(columns={'mean':'mean_payoff_per_market','sum':'total_simulated_payoff','size':'markets'})
    s['mean_gap_vs_ensemble']=-1-s.mean_payoff_per_market
    out=harmonize(s,d)
    assert out.loc[out.rule=='Maxmin EU','policy_minus_ensemble'].iloc[0]==1
    with pytest.raises(ValueError): check_panel(d.iloc[:-1],h,fees=[.02])
    s['mean_gap_vs_ensemble']=42
    with pytest.raises(ValueError): harmonize(s,d)
