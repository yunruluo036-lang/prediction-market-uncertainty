"""Offline, one-contract decision experiments. No execution interfaces."""
import numpy as np
import pandas as pd

POOL = ('Normalized Market', 'Logistic Regression', 'Gradient Boosting')
ACTIONS = ('Abstain', 'Up', 'Down')  # deterministic tie priority
COSTS = (0.0, 0.02, 0.05)
BASE_COST = 0.02
RULES = ('Market EU', 'Logistic EU', 'Gradient Boosting EU', 'Ensemble EU', 'Maxmin EU', 'Minimax Regret')


def _prob(x):
    a = np.asarray(x, dtype=float)
    if not a.size or not np.isfinite(a).all() or ((a < 0) | (a > 1)).any():
        raise ValueError('Invalid probability or price')
    return a


def utility_matrix(probabilities, up_price, down_price, fee):
    p = _prob(probabilities)
    if p.ndim != 1: raise ValueError('Expected one-dimensional candidate probabilities')
    u, d = float(_prob(up_price)), float(_prob(down_price))
    if not np.isfinite(fee) or fee < 0: raise ValueError('Invalid cost')
    return np.column_stack((np.zeros(len(p)), p-u-fee, 1-p-d-fee))


def choose(scores, minimize=False):
    s = np.asarray(scores, dtype=float)
    if s.shape != (3,) or not np.isfinite(s).all(): raise ValueError('Invalid action scores')
    best = s.min() if minimize else s.max()
    return ACTIONS[int(np.flatnonzero(np.isclose(s, best, atol=1e-12, rtol=0))[0])]


def decide(probabilities, up_price, down_price, fee):
    """No realized label accepted. Returns (action, objective scores)."""
    u = utility_matrix(probabilities, up_price, down_price, fee)
    mean, worst = u.mean(axis=0), u.min(axis=0)
    regret = (u.max(axis=1, keepdims=True)-u).max(axis=0)
    return {'Ensemble EU': (choose(mean), mean), 'Maxmin EU': (choose(worst), worst),
            'Minimax Regret': (choose(regret, True), regret)}


def validate_panel(df, models):
    if not models or len(set(models)) != len(models) or not set(models) <= set(POOL) or POOL[0] not in models:
        raise ValueError('Invalid frozen model pool')
    required = ['market_id','observation_time','end_time','actual_outcome','up_price','down_price','p_lower','p_upper','p_mean','range_width','candidate_count',*POOL]
    missing = set(required)-set(df.columns)
    if missing: raise ValueError(f'Missing columns: {sorted(missing)}')
    w = df.copy()
    if w.empty or w[required].isna().any().any(): raise ValueError('Empty or missing data')
    for c in ('observation_time','end_time'): w[c] = pd.to_datetime(w[c], utc=True, errors='raise')
    if w.market_id.duplicated().any() or w.observation_time.duplicated().any(): raise ValueError('Duplicate market or time')
    if (w.end_time <= w.observation_time).any(): raise ValueError('Invalid market times')
    if not w.actual_outcome.isin([0,1]).all(): raise ValueError('Invalid outcome')
    for c in ['up_price','down_price',*POOL]: w[c] = _prob(w[c])
    p = w[list(models)].to_numpy()
    for c,v in [('p_lower',p.min(1)),('p_upper',p.max(1)),('p_mean',p.mean(1)),('range_width',np.ptp(p,axis=1)),('candidate_count',np.full(len(w),len(models)))]:
        if not np.allclose(w[c].to_numpy(dtype=float),v,rtol=0,atol=1e-9): raise ValueError(f'Frozen candidate mismatch: {c}')
    return w.sort_values('observation_time').reset_index(drop=True)


def policy_rows(w, models, fees=COSTS):
    """Construct choices from forecasts and reference prices ONLY."""
    rows = []
    for _, r in w.iterrows():
        p = r[list(models)].to_numpy(dtype=float)
        for fee in fees:
            u = utility_matrix(p,r.up_price,r.down_price,fee)
            result = decide(p,r.up_price,r.down_price,fee)
            for name,m in zip(RULES[:3],POOL):
                s = utility_matrix([r[m]],r.up_price,r.down_price,fee)[0]
                result[name] = (choose(s),s)
            individual = [choose(s) for s in u]
            for rule,(action,scores) in result.items():
                j = ACTIONS.index(action)
                rows.append(dict(market_id=r.market_id, observation_time=r.observation_time, fee=fee, rule=rule, action=action,
                    score_abstain=scores[0], score_up=scores[1], score_down=scores[2],
                    mean_eu=u[:,j].mean(), worst_eu=u[:,j].min(), max_regret=(u.max(1)-u[:,j]).max(),
                    individual_eu_disagree=len(set(individual))>1, individual_eu_agreement=np.mean(np.array(individual)==action),
                    range_width=np.ptp(p)))
    return pd.DataFrame(rows)


def evaluate(choices, outcomes):
    """Join realized outcomes only after choices are frozen."""
    w = choices.merge(outcomes[['market_id','actual_outcome','up_price','down_price']],on='market_id',validate='many_to_one')
    if len(w)!=len(choices): raise ValueError('Missing outcome')
    up = w.actual_outcome-w.up_price-w.fee
    down = 1-w.actual_outcome-w.down_price-w.fee
    w['payoff'] = np.select([w.action=='Up',w.action=='Down'],[up,down],default=0.)
    oracle = np.maximum(0,np.maximum(up,down))
    w['oracle_gap'] = oracle-w.payoff
    w['abstain_forgone'] = np.where(w.action=='Abstain',oracle,0.)
    # Opportunity cost relative to a feasible prespecified policy, not clairvoyance.
    ref = w.loc[w.rule=='Ensemble EU',['market_id','fee','payoff','action']].rename(columns={'payoff':'ensemble_payoff','action':'ensemble_action'})
    w = w.merge(ref,on=['market_id','fee'],validate='many_to_one')
    w['gap_vs_ensemble'] = w.ensemble_payoff-w.payoff
    w['abstain_forgone_ensemble'] = np.where(w.action=='Abstain',np.maximum(w.ensemble_payoff,0),0.)
    w['abstain_avoided_ensemble_loss'] = np.where(w.action=='Abstain',np.maximum(-w.ensemble_payoff,0),0.)
    return w


def summary(w):
    rows=[]
    for (fee,rule),g in w.groupby(['fee','rule'],sort=False):
        active=g.action!='Abstain'
        rows.append(dict(fee=fee,rule=rule,markets=len(g),up=int((g.action=='Up').sum()),down=int((g.action=='Down').sum()),abstain=int((~active).sum()),
          participation=active.mean(), action_disagreement_vs_ensemble=(g.action!=g.ensemble_action).mean(),
          mean_worst_eu=g.worst_eu.mean(),mean_max_regret=g.max_regret.mean(),
          mean_candidate_agreement=g.individual_eu_agreement.mean(),individual_eu_disagreement_rate=g.individual_eu_disagree.mean(),
          total_simulated_payoff=g.payoff.sum(),mean_payoff_per_market=g.payoff.mean(),mean_payoff_per_active=g.loc[active,'payoff'].mean(),
          mean_oracle_gap=g.oracle_gap.mean(),abstain_forgone_oracle=g.abstain_forgone.sum(),
          abstain_forgone_ensemble=g.abstain_forgone_ensemble.sum(),abstain_avoided_ensemble_loss=g.abstain_avoided_ensemble_loss.sum(),
          mean_gap_vs_ensemble=g.gap_vs_ensemble.mean()))
    return pd.DataFrame(rows)


def pairwise(w):
    rows=[]
    for fee,g in w.groupby('fee'):
        p=g.pivot(index='market_id',columns='rule',values='action')
        for a in RULES:
            for b in RULES:
                rows.append(dict(fee=fee,rule_a=a,rule_b=b,disagreement_count=int((p[a]!=p[b]).sum()),disagreement_rate=(p[a]!=p[b]).mean()))
    return pd.DataFrame(rows)


def sensitivity(w, models):
    """Leave-one-out, descriptive only; never select a winning subset."""
    base=policy_rows(w,models,[BASE_COST])
    base=base[base.rule.isin(RULES[3:])][['market_id','rule','action']].rename(columns={'action':'full_action'})
    rows=[]
    for removed in models:
        subset=[m for m in models if m!=removed]
        if not subset: continue
        alt=policy_rows(w,subset,[BASE_COST])
        alt=alt[alt.rule.isin(RULES[3:])].merge(base,on=['market_id','rule'],validate='one_to_one')
        for rule,g in alt.groupby('rule'):
            rows.append(dict(removed=removed,remaining=' | '.join(subset),rule=rule,markets=len(g),changed=int((g.action!=g.full_action).sum()),change_rate=(g.action!=g.full_action).mean(),participation=(g.action!='Abstain').mean()))
    return pd.DataFrame(rows,columns=['removed','remaining','rule','markets','changed','change_rate','participation'])
