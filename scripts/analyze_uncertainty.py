from pathlib import Path
import hashlib
import json
import pandas as pd
from src.uncertainty.engine import POOL, prepare, eligibility, summarize, block_mean_ci

SOURCE=Path('reports/phase4/predictions.parquet')
OUT=Path('reports/phase5')
TOLERANCE=.01
BLOCKS=[6,12,24]


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    df=pd.read_parquet(SOURCE)
    val=prepare(df,'validation')
    selection=eligibility(val,TOLERANCE)
    models=selection.loc[selection.eligible,'model'].tolist()
    selection.to_csv(OUT/'eligibility.csv',index=False)
    config={'models':models,'pool':POOL,'brier_tolerance':TOLERANCE,'blocks':BLOCKS,'draws':2000,'seed':42,'source_sha256':hashlib.sha256(SOURCE.read_bytes()).hexdigest(),'validation_rows':len(val),'selection':'validation only; market reference; exploratory rule','limitations':['Test previously inspected in Phase 4','No verified label availability timestamps','Shared market information','Not a confidence interval for true event probability']}
    (OUT/'config.json').write_text(json.dumps(config,indent=2))
    test=prepare(df,'test')
    if val.end_time.max()>=test.observation_time.min() or set(val.market_id)&set(test.market_id): raise ValueError('Overlapping splits')
    result=summarize(test,models)
    full=summarize(test,POOL)
    result.to_parquet(OUT/'candidate_sets.parquet',index=False)
    full.to_parquet(OUT/'all_model_disagreement.parquet',index=False)
    # Paired losses and range summaries, not per-event probability confidence intervals.
    y=test.actual_outcome
    series={'eligible_range':result.range_width,'full_range':full.range_width,'eligible_direction_disagreement':result.direction_disagreement.astype(float)}
    for m in POOL[1:]: series[m+' Brier gap']=(test[m]-y)**2-(test[POOL[0]]-y)**2
    rows=[]
    # A block is a number of consecutive observations, not a duration if gaps exist.
    for name,x in series.items():
        for b in BLOCKS:
            mean,lo,hi=block_mean_ci(x,b)
            rows.append(dict(metric=name,block=b,mean=mean,lower=lo,upper=hi))
    pd.DataFrame(rows).to_csv(OUT/'bootstrap.csv',index=False)
    print(selection.to_string(index=False))
    print('\nEligible models:',models,'\nTest rows:',len(test))
    print(result[['range_width','within_entropy','between_entropy']].describe().to_string())
    print('\nDirection disagreements:',result.direction_disagreement.sum())
    print(pd.DataFrame(rows).to_string(index=False))

if __name__=='__main__': main()
