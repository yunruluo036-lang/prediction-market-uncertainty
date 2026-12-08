import numpy as np
import pandas as pd
import pytest
from src.evaluation.backtest import risk_metrics,paired_block_ci,rule_signature,audit_overlap

def times(n): return pd.date_range('2026-10-01',periods=n,freq='5min',tz='UTC')

def test_drawdown_initial_zero(): assert risk_metrics([-2,1,-3,5])['max_drawdown']==4

def test_zero_risk(): assert all(v==0 for v in risk_metrics([0,0]).values())

def test_downside(): assert risk_metrics([-2,2])['downside_deviation']==pytest.approx(np.sqrt(2))

def test_constant_bootstrap():
    r=paired_block_ci(np.ones(48),times(48),6,100)
    assert r['mean']==r['lower']==r['upper']==1

def test_paired_reproducibility():
    x=np.arange(48.)
    assert paired_block_ci(x,times(48),6,100)==paired_block_ci(x,times(48),6,100)

def test_gap_refusal():
    t=times(48).delete([1,2]); assert paired_block_ci(np.ones(len(t)),t,6,100)['status']!='ok'

def test_rule_numbers_preserved():
    assert rule_signature(1,'TWAP 30 seconds October 1 at 12:00 PM')==rule_signature(1,'TWAP 30 seconds October 2 at 12:05 PM')
    assert rule_signature(1,'TWAP 30 seconds')!=rule_signature(1,'TWAP 60 seconds')
    assert rule_signature(1,'same')!=rule_signature(2,'same')

def test_overlap_rejected():
    d=pd.DataFrame({'market_id':['a'],'end_time':[times(1)[0]-pd.Timedelta(days=1)]}); h=pd.DataFrame({'market_id':['a'],'observation_time':times(1)})
    with pytest.raises(ValueError): audit_overlap(d,h,times(1)[0],times(1)[0]+pd.Timedelta(days=30))

def test_valid_holdout():
    d=pd.DataFrame({'market_id':['a'],'end_time':[times(1)[0]-pd.Timedelta(days=1)]}); h=pd.DataFrame({'market_id':['b'],'observation_time':times(1)})
    audit_overlap(d,h,times(1)[0],times(1)[0]+pd.Timedelta(days=30))
