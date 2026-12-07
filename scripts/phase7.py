"""Run from repo root. Freeze -> collect -> audit -> evaluate; no fitting or order calls."""
import argparse, hashlib, json, time
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import sklearn
from src.evaluation.backtest import risk_metrics, paired_block_ci, rule_signature, audit_overlap

ROOT=Path('.')
OUT=Path('reports/phase7')
RAW=Path('data/holdout/raw')
DEV=Path('data/processed/market_observations.parquet')
PRED=Path('reports/phase4/predictions.parquet')
START=pd.Timestamp('2026-10-01',tz='UTC')
END=pd.Timestamp('2026-10-31',tz='UTC')
POOL=['Normalized Market','Logistic Regression','Gradient Boosting']
MODEL_PATHS=['models/phase4/logistic_regression.joblib','models/phase4/gradient_boosting.joblib']
COSTS=[0.,.02,.05]
BLOCKS=[6,12,24]
N=8640
FILES=[str(DEV),str(PRED),'reports/phase4/experiment_metadata.json','reports/phase5/config.json','reports/phase5/eligibility.csv','reports/phase6/config.json',*MODEL_PATHS,'src/features/engineering.py','src/decision/engine.py','src/uncertainty/engine.py','src/data/client.py','src/data/alignment.py','scripts/build_dataset.py','src/evaluation/backtest.py','src/evaluation/metrics.py','scripts/phase7.py']


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p): return json.loads(Path(p).read_text())
def write(p,obj):
    p=Path(p); p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(p.suffix+'.tmp'); tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False)); tmp.replace(p)


def resolved_at(row):
    value=row['resolved_at']
    if isinstance(value,(int,float)) or (isinstance(value,str) and value.isdigit()):
        v=float(value); return pd.to_datetime(v,unit='ms' if v>1e11 else 's',utc=True)
    t=pd.Timestamp(value)
    if t.tzinfo is None: raise ValueError('Resolution timestamp missing timezone')
    return t.tz_convert('UTC')


def resolution_time(market,resolution):
    rows=[r for r in resolution['data'] if str(r.get('condition_id','')).lower()==str(market['conditionId']).lower()]
    if len(rows)!=1: raise ValueError('Resolution match not unique')
    t=resolved_at(rows[0])
    if pd.isna(t): raise ValueError('Invalid resolution timestamp')
    return t


def freeze():
    from src.features.engineering import build_features,FEATURE_COLUMNS
    from scripts.build_dataset import extract_label
    if (OUT/'protocol.json').exists() or RAW.exists(): raise ValueError('Freeze already exists or raw holdout present; do not overwrite')
    meta=read('reports/phase4/experiment_metadata.json'); cfg=read('reports/phase5/config.json'); c6=read('reports/phase6/config.json')
    if meta['dataset_sha256']!=sha(DEV) or cfg['source_sha256']!=sha(PRED): raise ValueError('Development provenance mismatch')
    if cfg['models']!=POOL or cfg['brier_tolerance']!=.01 or c6['models']!=POOL or c6['costs']!=COSTS or c6['base_cost']!=.02: raise ValueError('Unexpected frozen settings')
    for path,digest in c6['sha256'].items():
        if sha(path)!=digest: raise ValueError('Phase 6 input changed: '+path)
    e=pd.read_csv('reports/phase5/eligibility.csv')
    if e.loc[e.eligible.astype(str).str.lower()=='true','model'].tolist()!=POOL: raise ValueError('Eligibility mismatch')
    if meta['features']!=FEATURE_COLUMNS or meta['sklearn_version']!=sklearn.__version__: raise ValueError('Feature or sklearn version mismatch')
    dev=build_features(pd.read_parquet(DEV)); old=pd.read_parquet(PRED)
    for side in ['up','down']:
        age=(dev.observation_time-dev[f'{side}_source_ts']).dt.total_seconds()
        if not age.between(60,120).all() or not np.allclose(age-60,dev[f'{side}_age_seconds']): raise ValueError('Development price lag mismatch')
    if len(dev)!=2016 or meta['train_rows']!=1209 or meta['validation_rows']!=403 or meta['test_rows']!=404: raise ValueError('Unexpected development experiment size')
    # Check that the saved estimators reproduce previously recorded forecasts.
    for name,path in zip(POOL[1:],MODEL_PATHS):
        m=joblib.load(path); q=old[old.model==name].merge(dev,on='market_id',validate='one_to_one',suffixes=('_old',''))
        if len(q)!=807 or not np.allclose(m.predict_proba(q[FEATURE_COLUMNS])[:,1],q.probability_up,atol=1e-10,rtol=0): raise ValueError('Saved estimator does not reproduce Phase 4: '+name)
    # All development labels (including validation) must be available before new holdout.
    for r in dev.itertuples():
        market=read(Path('data/raw/markets')/(r.slug+'.json'))['data']; res=read(Path('data/raw/resolutions')/(r.slug+'.json'))['data']
        t=resolution_time(market,res)
        if extract_label(market,res)!=r.outcome_up or t < r.end_time or t>=START: raise ValueError('Development label audit failed: '+r.slug)
    if dev.end_time.max()>=START: raise ValueError('Holdout overlaps development')
    rules=sorted(set(rule_signature(r.protocol_version,r.settlement_description) for r in dev.itertuples()))
    protocol=dict(start=str(START),end=str(END),expected=N,models=POOL,costs=COSTS,base_cost=.02,blocks=BLOCKS,draws=2000,seed=42,minimum_coverage=.90,rule_signatures=rules,sklearn=sklearn.__version__,hashes={p:sha(p) for p in FILES},limitations=['Historical price availability assumed 60s lag, not independently verified','Historical references not executable quotes','No real fee or bankroll model','Historical holdout not prospective','Model provenance checked by prediction reproduction, not proof of original training'])
    write(OUT/'protocol.json',protocol); print('Frozen protocol:',sha(OUT/'protocol.json'))


def protocol():
    p=read(OUT/'protocol.json')
    if p['start']!=str(START) or p['end']!=str(END) or p['models']!=POOL or p['costs']!=COSTS or p['blocks']!=BLOCKS or p['expected']!=N or p['base_cost']!=.02 or p['draws']!=2000 or p['seed']!=42 or p['minimum_coverage']!=.90 or p['sklearn']!=sklearn.__version__ or set(p['hashes'])!=set(FILES): raise ValueError('Protocol mismatch')
    for f,h in p['hashes'].items():
        if sha(f)!=h: raise ValueError('Frozen file changed: '+f)
    return p


def collect(offset,count):
    from src.data.client import PolymarketClient
    from requests import HTTPError
    from requests.exceptions import RetryError
    p=protocol()
    if (OUT/'evaluation_manifest.json').exists(): raise ValueError('Evaluation already completed; preserve raw files')
    if offset<0 or count<1 or offset+count>N: raise ValueError('Outside holdout')
    c=PolymarketClient(); failures=[]
    try:
        for i in range(offset,offset+count):
            ts=int(START.timestamp())+300*i; slug=f'btc-updown-5m-{ts}'; dest=RAW/(slug+'.json')
            if dest.exists(): continue
            try:
                m=c.get_market(slug)
                def seq(v): return json.loads(v) if isinstance(v,str) else v or []
                names=[str(v).lower() for v in seq(m.get('outcomes'))]; assets=seq(m.get('positionIds')) or seq(m.get('clobTokenIds'))
                if len(names)!=2 or set(names)!={'up','down'} or len(assets)!=2: raise ValueError('Invalid asset mapping')
                prices={}
                for name,asset in zip(names,assets):
                    prices[name]=c.get_price_history(asset,ts,ts+300,fidelity=1); time.sleep(.5)
                res=c.get_resolution(m['conditionId'])
                write(dest,dict(retrieved_at=pd.Timestamp.now(tz='UTC').isoformat(),market=m,prices=prices,resolution=res))
            except Exception as exc:
                failures.append(dict(slug=slug,error=str(exc)))
                write(OUT/f'collection_errors_{offset}.json',failures)
                if isinstance(exc,RetryError) or (isinstance(exc,HTTPError) and exc.response is not None and exc.response.status_code in (401,403,429)): raise
            if (i-offset+1)%12==0: print(f'{i+1}/{N}',flush=True)
            time.sleep(1)
    finally: c.close()


def audit():
    from src.data.alignment import align_price
    from scripts.build_dataset import extract_label
    p=protocol(); rows=[]; rejects=[]; rule_rows={}
    if (OUT/'evaluation_manifest.json').exists(): raise ValueError('Evaluation already completed; preserve the original audit')
    for i in range(N):
        ts=int(START.timestamp())+300*i; slug=f'btc-updown-5m-{ts}'; path=RAW/(slug+'.json')
        try:
            raw=read(path); m=raw['market']; desc=m['description']; version=m['version']; sig=rule_signature(version,desc)
            rule_rows.setdefault(sig,dict(signature=sig,version=version,description=desc,matched=sig in p['rule_signatures'],count=0))['count']+=1
            if not isinstance(desc,str) or not desc.strip() or sig not in p['rule_signatures']: raise ValueError('Unmatched settlement rule/protocol')
            end=pd.Timestamp(ts+300,unit='s',tz='UTC'); obs=ts+180
            if m['slug']!=slug or pd.to_datetime(m['endDate'],utc=True)!=end: raise ValueError('Market identity/time mismatch')
            up=align_price(raw['prices']['up'],obs,max_age_seconds=60,availability_lag_seconds=60); down=align_price(raw['prices']['down'],obs,max_age_seconds=60,availability_lag_seconds=60)
            if any(v is None or v['source_ts']<ts or v['available_ts']>obs for v in (up,down)): raise ValueError('Missing or invalid aligned price')
            y=extract_label(m,raw['resolution']); rt=resolution_time(m,raw['resolution'])
            if y is None or rt<end: raise ValueError('Unverified settlement')
            rows.append(dict(market_id=str(m['id']),slug=slug,protocol_version=version,settlement_description=desc,start_time=pd.Timestamp(ts,unit='s',tz='UTC'),end_time=end,observation_time=pd.Timestamp(obs,unit='s',tz='UTC'),up_price=up['price'],down_price=down['price'],up_source_ts=pd.Timestamp(up['source_ts'],unit='s',tz='UTC'),down_source_ts=pd.Timestamp(down['source_ts'],unit='s',tz='UTC'),up_age_seconds=up['age_seconds'],down_age_seconds=down['age_seconds'],resolved_at=rt,outcome_up=y))
        except Exception as exc: rejects.append(dict(slug=slug,reason='Missing raw response' if not path.exists() else str(exc)))
    pd.DataFrame(rejects,columns=['slug','reason']).to_csv(OUT/'audit_rejected.csv',index=False)
    pd.DataFrame(list(rule_rows.values())).to_csv(OUT/'rule_audit.csv',index=False)
    print(f'Valid {len(rows)}/{N}; coverage {len(rows)/N:.2%}')
    if len(rows)<N*p['minimum_coverage']: raise ValueError('Coverage below frozen 90% gate; no evaluation')
    df=pd.DataFrame(rows).sort_values('observation_time'); audit_overlap(pd.read_parquet(DEV),df,START,END)
    path=OUT/'holdout.parquet'; df.to_parquet(path,index=False)
    write(OUT/'audit_manifest.json',dict(protocol_sha256=sha(OUT/'protocol.json'),dataset_sha256=sha(path),valid=len(df),expected=N,raw_hashes={str(f):sha(f) for f in sorted(RAW.glob('*.json'))}))


def evaluate_holdout():
    from src.features.engineering import build_features,FEATURE_COLUMNS
    from src.decision.engine import policy_rows,evaluate,summary,sensitivity
    from src.uncertainty.engine import summarize
    p=protocol(); a=read(OUT/'audit_manifest.json'); path=OUT/'holdout.parquet'
    if (OUT/'evaluation_manifest.json').exists(): raise ValueError('Evaluation already completed; preserve the original results')
    if a['protocol_sha256']!=sha(OUT/'protocol.json') or a['dataset_sha256']!=sha(path): raise ValueError('Audit mismatch')
    if a['raw_hashes']!={str(f):sha(f) for f in sorted(RAW.glob('*.json'))}: raise ValueError('Raw files changed after audit')
    df=pd.read_parquet(path); audit_overlap(pd.read_parquet(DEV),df,START,END)
    if len(df)<N*p['minimum_coverage']: raise ValueError('Coverage too low')
    # Existing feature builder requires a label for validation; use a dummy constant,
    # then remove it before prediction. Actual labels are joined only after choices.
    labels=df[['market_id','outcome_up','up_price','down_price']].rename(columns={'outcome_up':'actual_outcome'})
    features=build_features(df.drop(columns=['outcome_up','resolved_at']).assign(outcome_up=0)).drop(columns=['outcome_up'])
    features[POOL[0]]=features.market_probability
    for name,mp in zip(POOL[1:],MODEL_PATHS): features[name]=joblib.load(mp).predict_proba(features[FEATURE_COLUMNS])[:,1]
    panel=summarize(features,POOL)
    choices=policy_rows(panel,POOL,COSTS)
    sensitivity(panel,POOL).to_csv(OUT/'model_sensitivity.csv',index=False)
    abstain=choices[choices.rule=='Ensemble EU'].copy(); abstain['rule']='Always Abstain'; abstain['action']='Abstain'; abstain['mean_eu']=0.; abstain['worst_eu']=0.; abstain['max_regret']=0. # replaced below with true worst regret
    lookup=panel.set_index('market_id')
    from src.decision.engine import utility_matrix,choose
    for idx,r in abstain.iterrows():
        v=lookup.loc[r.market_id]; u=utility_matrix(v[POOL].to_numpy(dtype=float),v.up_price,v.down_price,r.fee)
        abstain.loc[idx,'max_regret']=u.max(); abstain.loc[idx,'individual_eu_agreement']=np.mean([choose(s)=='Abstain' for s in u]); abstain.loc[idx,['score_abstain','score_up','score_down']]=[0.,np.nan,np.nan]
    choices=pd.concat([choices,abstain],ignore_index=True); choices.to_parquet(OUT/'frozen_choices.parquet',index=False)
    results=evaluate(choices,labels).sort_values('observation_time')
    stats=summary(results); risks=[]
    for (fee,rule),g in results.groupby(['fee','rule']): risks.append(dict(fee=fee,rule=rule,**risk_metrics(g.payoff)))
    stats=stats.merge(pd.DataFrame(risks),on=['fee','rule']); stats.to_csv(OUT/'backtest_summary.csv',index=False)
    results['cumulative_payoff']=results.groupby(['fee','rule']).payoff.cumsum(); results.to_parquet(OUT/'backtest_results.parquet',index=False)
    boot=[]; pairs=[]
    for fee,g in results.groupby('fee'):
        w=g.pivot(index='observation_time',columns='rule',values='payoff').sort_index(); actions=g.pivot(index='observation_time',columns='rule',values='action')
        for rule in w:
            for ref in ['Ensemble EU','Always Abstain']:
                if rule==ref: continue
                for b in BLOCKS: boot.append(dict(fee=fee,rule=rule,reference=ref,block=b,**paired_block_ci(w[rule]-w[ref],w.index,b)))
            for other in actions: pairs.append(dict(fee=fee,rule=rule,reference=other,disagreement=(actions[rule]!=actions[other]).mean()))
    pd.DataFrame(boot).to_csv(OUT/'paired_bootstrap.csv',index=False); pd.DataFrame(pairs).to_csv(OUT/'pairwise_disagreement.csv',index=False)
    # Fixed, ex ante market-price regimes, not BTC volatility regimes.
    reg=panel[['market_id','market_probability','range_width']].copy(); reg['confidence_regime']=pd.cut(abs(reg.market_probability-.5),[-1,.1,.25,1],labels=['near_even','moderate','strong']); reg['disagreement_regime']=pd.cut(reg.range_width,[-1,.05,.10,1],labels=['low','medium','high'])
    z=results.merge(reg,on='market_id',suffixes=('','_panel')); reports=[]
    for col in ['confidence_regime','disagreement_regime']:
        for (fee,rule,bucket),g in z.groupby(['fee','rule',col],observed=True): reports.append(dict(regime_type=col,regime=bucket,fee=fee,rule=rule,markets=len(g),participation=(g.action!='Abstain').mean(),mean_payoff=g.payoff.mean(),total_payoff=g.payoff.sum()))
    pd.DataFrame(reports).to_csv(OUT/'regimes.csv',index=False)
    pred=panel.merge(labels[['market_id','actual_outcome']],on='market_id'); from src.evaluation.metrics import evaluate_model
    pd.DataFrame([dict(model=m,**evaluate_model(pred.actual_outcome,pred[m])) for m in POOL]+[dict(model='Ensemble',**evaluate_model(pred.actual_outcome,pred.p_mean))]).to_csv(OUT/'prediction_metrics.csv',index=False)
    write(OUT/'evaluation_manifest.json',dict(protocol_sha256=sha(OUT/'protocol.json'),dataset_sha256=sha(path),markets=len(df),evaluated_at=pd.Timestamp.now(tz='UTC').isoformat()))
    print(stats[stats.fee==.02][['rule','markets','participation','total_simulated_payoff','max_drawdown','downside_deviation']].to_string(index=False))
    print('Reports:',OUT)


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('stage',choices=['freeze','collect','audit','evaluate']); parser.add_argument('--offset',type=int,default=0); parser.add_argument('--count',type=int,default=288); args=parser.parse_args()
    if args.stage=='collect': collect(args.offset,args.count)
    else: {'freeze':freeze,'audit':audit,'evaluate':evaluate_holdout}[args.stage]()
if __name__=='__main__': main()
