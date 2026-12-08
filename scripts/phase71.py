"""Read frozen Phase 7 outputs; write only new supplementary reports."""
import hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd
from src.evaluation.segmented_bootstrap import diagnose,coverage,segmented_ci

SOURCE=Path('reports/phase7'); OUT=Path('reports/phase7_1')
RULES={'Ensemble EU','Maxmin EU','Minimax Regret','Market EU','Logistic EU','Gradient Boosting EU','Always Abstain'}
FEES=[0.,.02,.05]; BLOCKS=[6,12,24]

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def check_panel(df,holdout,fees=FEES):
    df=df.copy(); df['market_id']=df.market_id.astype(str); df['observation_time']=pd.to_datetime(df.observation_time,utc=True)
    h=holdout[['market_id','observation_time']].copy(); h.market_id=h.market_id.astype(str); h.observation_time=pd.to_datetime(h.observation_time,utc=True)
    if h.market_id.duplicated().any() or h.observation_time.duplicated().any() or h.isna().any().any(): raise ValueError('Invalid holdout identities')
    if set(df.fee)!=set(fees) or set(df.rule)!=RULES or df.duplicated(['fee','rule','market_id']).any() or not np.isfinite(df.payoff).all(): raise ValueError('Invalid decision panel')
    for (fee,rule),g in df.groupby(['fee','rule']):
        if len(g)!=len(h) or set(zip(g.market_id,g.observation_time))!=set(zip(h.market_id,h.observation_time)): raise ValueError('Panel identities mismatch')
    if len(df)!=len(h)*len(fees)*len(RULES) or not np.allclose(df.loc[df.rule=='Always Abstain','payoff'],0,atol=1e-12,rtol=0): raise ValueError('Incomplete panel or invalid abstain')
    return df

def harmonize(summary,df):
    s=summary.copy()
    if s.duplicated(['fee','rule']).any(): raise ValueError('Duplicate summary')
    actual=df.groupby(['fee','rule']).payoff.agg(['mean','sum','size']).reset_index()
    s=s.merge(actual,on=['fee','rule'],validate='one_to_one',how='outer',indicator=True)
    if not s['_merge'].eq('both').all() or not np.allclose(s['mean'],s.mean_payoff_per_market,atol=1e-10,rtol=0) or not np.allclose(s['sum'],s.total_simulated_payoff,atol=1e-8,rtol=0) or not (s['size']==s.markets).all(): raise ValueError('Original summary does not match payoffs')
    refs=actual[actual.rule=='Ensemble EU'].set_index('fee')['mean']
    s['policy_minus_ensemble']=s['mean']-s.fee.map(refs)
    s=s.rename(columns={'mean_gap_vs_ensemble':'original_ensemble_minus_policy'})
    if not np.allclose(s.policy_minus_ensemble,-s.original_ensemble_minus_policy,atol=1e-10,rtol=0): raise ValueError('Unexpected original gap convention')
    return s.drop(columns=['mean','sum','size','_merge'])

def main():
    paths={n:SOURCE/n for n in ['protocol.json','evaluation_manifest.json','audit_manifest.json','holdout.parquet','backtest_results.parquet','backtest_summary.csv','paired_bootstrap.csv','audit_rejected.csv']}
    if OUT.exists(): raise ValueError('Supplementary output already exists; preserve or archive it first')
    hashes={n:sha(p) for n,p in paths.items()}
    p=json.loads(paths['protocol.json'].read_text()); a=json.loads(paths['audit_manifest.json'].read_text()); e=json.loads(paths['evaluation_manifest.json'].read_text())
    if any(v['protocol_sha256']!=hashes['protocol.json'] or v['dataset_sha256']!=hashes['holdout.parquet'] for v in [a,e]): raise ValueError('Original provenance mismatch')
    if p['expected']!=8640 or p['costs']!=FEES or p['blocks']!=BLOCKS or p['draws']!=2000 or p['seed']!=42 or p['base_cost']!=.02: raise ValueError('Unexpected protocol')
    h=pd.read_parquet(paths['holdout.parquet']); df=check_panel(pd.read_parquet(paths['backtest_results.parquet']),h)
    if len(h)!=8077 or a['valid']!=len(h) or e['markets']!=len(h): raise ValueError('Unexpected holdout size')
    t=pd.DatetimeIndex(pd.to_datetime(h.observation_time,utc=True)).sort_values()
    missing,gaps,runs=diagnose(t,p['start'],p['end'])
    if len(missing)!=563: raise ValueError('Unexpected missing grid size')
    rej=pd.read_csv(paths['audit_rejected.csv']); expected_slugs=['btc-updown-5m-'+str(int((v-pd.Timedelta(minutes=3)).timestamp())) for v in missing]
    if rej.slug.duplicated().any() or set(rej.slug)!=set(expected_slugs): raise ValueError('Rejected market list does not match missing grid')
    missing_rows=pd.DataFrame({'observation_time':missing,'slug':expected_slugs}).merge(rej,on='slug',validate='one_to_one')
    cov=pd.DataFrame([coverage(t,b)[0] for b in BLOCKS]); cov['coverage_expected']=cov.eligible_markets/p['expected']
    s=harmonize(pd.read_csv(paths['backtest_summary.csv']),df)
    original=pd.read_csv(paths['paired_bootstrap.csv']); rows=[]
    for fee,g in df.groupby('fee'):
        w=g.pivot(index='observation_time',columns='rule',values='payoff').sort_index()
        for rule in w:
            for ref in ['Ensemble EU','Always Abstain']:
                if rule==ref: continue
                for b in BLOCKS:
                    r=segmented_ci(w[rule]-w[ref],w.index,b,p['draws'],p['seed'])
                    rows.append(dict(fee=fee,rule=rule,reference=ref,**r))
    result=pd.DataFrame(rows); keys=['fee','rule','reference','block']
    result=result.merge(original[keys+['mean','status']].rename(columns={'mean':'original_full_mean','status':'original_status'}),on=keys,validate='one_to_one',how='outer',indicator=True)
    if len(result)!=108 or not result['_merge'].eq('both').all() or not np.allclose(result.full_mean,result.original_full_mean,atol=1e-10,rtol=0): raise ValueError('Original paired comparisons mismatch')
    result=result.drop(columns='_merge'); result['analysis']='post-hoc supplementary'; result['coverage_expected']=result.eligible_markets/p['expected']
    if hashes!={n:sha(v) for n,v in paths.items()}: raise ValueError('Source changed during analysis')
    OUT.mkdir(parents=True,exist_ok=False)
    for name,obj in [('missing_markets',missing_rows),('missing_intervals',gaps),('continuous_segments',runs),('coverage',cov),('paired_bootstrap_segmented',result),('backtest_summary_harmonized',s),('rejection_reasons',rej.groupby('reason',dropna=False).size().rename('markets').reset_index())]: obj.to_csv(OUT/(name+'.csv'),index=False)
    manifest=dict(analysis='post-hoc supplementary',source_sha256=hashes,observed=len(h),expected=p['expected'],missing=len(missing),method='segment-stratified nonwrapping moving block percentile bootstrap; short segments excluded; fixed segment sample sizes',limitations=['Conditional on retained segments; no correction for missingness','No inference about excluded observations','Within-segment resampling assumes local stationarity; between-segment variation not resampled','No multiple comparison correction','90% coverage flag is descriptive, not statistical validity'])
    (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2))
    print('--- COVERAGE ---\n'+cov.to_string(index=False)); print('\n--- MAIN COMPARISONS ---\n'+result[(result.fee==.02)&(result.rule=='Maxmin EU')][['reference','block','full_mean','mean','lower','upper','status']].to_string(index=False)); print('\n--- REJECTION REASONS ---\n'+rej.reason.value_counts().to_string()); print('Reports:',OUT)

if __name__=='__main__': main()
