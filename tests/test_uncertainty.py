import numpy as np
import pandas as pd
import pytest
from src.uncertainty.engine import POOL, entropy, summarize, eligibility, block_mean_ci

def test_entropy():
    assert entropy([0,.5,1]) == pytest.approx([0,1,0])

def test_equal_models():
    w=pd.DataFrame({m:[.5] for m in POOL})
    r=summarize(w,POOL).iloc[0]
    assert r.range_width==0 and r.between_entropy==0 and r.within_entropy==1

def test_disagreement():
    r=summarize(pd.DataFrame(dict(zip(POOL,[[.2],[.4],[.8]]))),POOL).iloc[0]
    assert r.range_width==pytest.approx(.6)
    assert r.direction_disagreement
    assert r.total_entropy==pytest.approx(r.within_entropy+r.between_entropy)

def test_single_model():
    r=summarize(pd.DataFrame({POOL[0]:[.3]}),POOL[:1]).iloc[0]
    assert r.range_width==0 and r.between_entropy==pytest.approx(0)

def test_eligibility():
    w=pd.DataFrame({'actual_outcome':[0,1],POOL[0]:[.2,.8],POOL[1]:[.2,.8],POOL[2]:[.9,.1]})
    assert eligibility(w).eligible.tolist()==[True,True,False]

def test_bootstrap_constant():
    assert block_mean_ci(np.ones(30),6,100)==pytest.approx((1,1,1))
