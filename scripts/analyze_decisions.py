"""Run from repository root: python -m scripts.analyze_decisions"""
from pathlib import Path
import hashlib
import json
import pandas as pd
from src.decision.engine import (POOL,COSTS,BASE_COST,validate_panel,policy_rows,evaluate,summary,pairwise,sensitivity)

SOURCE=Path('reports/phase5/candidate_sets.parquet')
CONFIG=Path('reports/phase5/config.json')
ELIGIBILITY=Path('reports/phase5/eligibility.csv')
OUT=Path('reports/phase6')


def run(panel, config, eligibility):
    models=config['models']
    if config.get('brier_tolerance')!=.01 or config.get('pool')!=list(POOL): raise ValueError('Unexpected Phase 5 protocol')
    if eligibility.model.duplicated().any() or set(eligibility.model)!=set(POOL): raise ValueError('Invalid eligibility table')
    flags=eligibility.eligible.astype(str).str.lower()
    if not flags.isin(['true','false']).all(): raise ValueError('Invalid eligibility flags')
    expected=eligibility.loc[flags=='true','model'].tolist()
    if expected!=models: raise ValueError('Phase 5 config and eligibility disagree')
    w=validate_panel(panel,models)
    features=w.drop(columns=['actual_outcome'])
    choices=policy_rows(features,models)
    sens=sensitivity(features,models)
    evaluated=evaluate(choices,w)
    return choices,evaluated,summary(evaluated),pairwise(evaluated),sens


def main():
    config=json.loads(CONFIG.read_text())
    panel=pd.read_parquet(SOURCE)
    eligibility=pd.read_csv(ELIGIBILITY)
    choices,results,stats,pairs,sens=run(panel,config,eligibility)
    OUT.mkdir(parents=True,exist_ok=True)
    choices.to_parquet(OUT/'frozen_choices.parquet',index=False)
    results.to_parquet(OUT/'decision_results.parquet',index=False)
    stats.to_csv(OUT/'decision_summary.csv',index=False)
    pairs.to_csv(OUT/'pairwise_disagreement.csv',index=False)
    sens.to_csv(OUT/'model_sensitivity.csv',index=False)
    metadata={'models':config['models'],'costs':list(COSTS),'base_cost':BASE_COST,'markets':len(panel),
      'start':str(panel.observation_time.min()),'end':str(panel.observation_time.max()),
      'sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (SOURCE,CONFIG,ELIGIBILITY)},
      'protocol':'Exploratory; no selection on test outcomes; fixed one-share actions, linear utility; ties Abstain then Up then Down',
      'limitations':['Previously inspected test set; fresh holdout required','Historical reference prices not executable quotes','Costs hypothetical per-share constants, not actual fees','No bankroll, liquidity, slippage or execution model','Candidate set not epistemically justified ambiguity','Actual label availability not fully audited']}
    (OUT/'config.json').write_text(json.dumps(metadata,indent=2))
    print('--- PHASE 6 BASE COST RESULTS ---')
    cols=['rule','markets','participation','action_disagreement_vs_ensemble','total_simulated_payoff','mean_oracle_gap','abstain_forgone_ensemble','abstain_avoided_ensemble_loss']
    print(stats.loc[stats.fee==BASE_COST,cols].to_string(index=False))
    print('\n--- MODEL SENSITIVITY ---\n',sens.to_string(index=False))
    print('\n--- COST SENSITIVITY ---\n',stats[['fee','rule','participation','total_simulated_payoff']].to_string(index=False))
    print('\nReports:',OUT)

if __name__=='__main__': main()
