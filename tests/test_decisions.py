import numpy as np
import pandas as pd
import pytest
from src.decision.engine import POOL, decide, utility_matrix, choose, validate_panel, policy_rows, evaluate, summary, pairwise, sensitivity
from scripts.analyze_decisions import run


def fixture_panel():
    p=np.array([[.32,.40,.47],[.85,.80,.75],[.50,.50,.50],[.10,.20,.25]])
    w=pd.DataFrame(p,columns=POOL)
    w['market_id']=['a','b','c','d']
    w['observation_time']=pd.date_range('2026-09-28',periods=4,freq='5min',tz='UTC')
    w['end_time']=w.observation_time+pd.Timedelta(minutes=2)
    w['actual_outcome']=[1,0,1,0]
    w['up_price']=[.35,.65,.5,.3]
    w['down_price']=[.66,.35,.5,.7]
    w['p_lower']=p.min(1); w['p_upper']=p.max(1); w['p_mean']=p.mean(1)
    w['range_width']=np.ptp(p,axis=1); w['candidate_count']=3
    return w


def test_utility():
    np.testing.assert_allclose(utility_matrix([.4],.35,.66,.02),[[0,.03,-.08]])


def test_eu_maxmin_diverge():
    d=decide([.32,.40,.47],.35,.66,.02)
    assert d['Ensemble EU'][0]=='Up'
    assert d['Maxmin EU'][0]=='Abstain'


def test_minimax_regret():
    d=decide([.32,.40,.47],.35,.66,.02)
    np.testing.assert_allclose(d['Minimax Regret'][1],[.10,.05,.25],atol=1e-12)
    assert d['Minimax Regret'][0]=='Up'


def test_single_model():
    d=decide([.8],.5,.5,.02)
    assert {v[0] for v in d.values()}=={'Up'}


def test_tie_abstain():
    assert choose([0,0,0])=='Abstain'
    assert choose([0,0,0],True)=='Abstain'


def test_invalid_inputs():
    with pytest.raises(ValueError): decide([1.2],.5,.5,.02)
    with pytest.raises(ValueError): decide([.5],.5,.5,-.02)


def test_candidate_consistency():
    w=fixture_panel(); w.loc[0,'p_mean']=.99
    with pytest.raises(ValueError): validate_panel(w,list(POOL))


def test_no_label_in_decisions():
    w=fixture_panel()
    a=policy_rows(w.drop(columns='actual_outcome'),list(POOL))
    w.actual_outcome=1-w.actual_outcome
    b=policy_rows(w.drop(columns='actual_outcome'),list(POOL))
    pd.testing.assert_frame_equal(a,b)


def test_payoff_and_oracle():
    w=fixture_panel(); c=policy_rows(w.drop(columns='actual_outcome'),list(POOL))
    r=evaluate(c,w)
    z=r[(r.market_id=='a')&(r.fee==.02)].set_index('rule')
    assert z.loc['Ensemble EU','payoff']==pytest.approx(.63)
    assert z.loc['Maxmin EU','payoff']==0
    assert z.loc['Maxmin EU','abstain_forgone_ensemble']==pytest.approx(.63)
    assert (r.oracle_gap>=-1e-12).all()


def test_integration():
    w=fixture_panel(); cfg={'models':list(POOL),'pool':list(POOL),'brier_tolerance':.01}
    e=pd.DataFrame({'model':POOL,'eligible':[True]*3})
    c,r,s,p,t=run(w,cfg,e)
    assert len(c)==len(r)==4*3*6
    assert len(s)==18 and len(p)==108 and len(t)==9
    assert ((s.up+s.down+s.abstain)==s.markets).all()
    for fee in s.fee.unique():
        x=s[s.fee==fee].set_index('rule')
        assert x.loc['Maxmin EU','participation']<=x.loc['Ensemble EU','participation']


def test_config_mismatch():
    e=pd.DataFrame({'model':POOL,'eligible':[True,False,True]})
    with pytest.raises(ValueError): run(fixture_panel(),{'models':list(POOL),'pool':list(POOL),'brier_tolerance':.01},e)
