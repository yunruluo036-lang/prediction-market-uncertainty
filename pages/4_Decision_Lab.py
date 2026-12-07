"""Streamlit offline research dashboard."""
from pathlib import Path
import json
import pandas as pd
import streamlit as st
from src.decision.engine import ACTIONS, decide, utility_matrix, BASE_COST

st.set_page_config(page_title='Decision Lab | MarketLens AI',layout='wide')
st.title('MarketLens AI — Decision Lab')
st.caption('Offline historical research | No orders or wallet connections')
st.warning('Reference prices are not verified executable quotes. Costs are hypothetical; results are not actual returns. The test period was previously inspected.')
root=Path('reports/phase6')
paths=['config.json','decision_summary.csv','decision_results.parquet','pairwise_disagreement.csv','model_sensitivity.csv']
if not all((root/p).exists() for p in paths):
    st.info('First run: python -m scripts.analyze_decisions')
    st.stop()
config=json.loads((root/'config.json').read_text())
stats=pd.read_csv(root/'decision_summary.csv')
results=pd.read_parquet(root/'decision_results.parquet')
pairs=pd.read_csv(root/'pairwise_disagreement.csv')
sens=pd.read_csv(root/'model_sensitivity.csv')
st.caption(f"Frozen candidates: {', '.join(config['models'])} | Markets: {config['markets']}")
fee=st.selectbox('Prespecified extra cost per share (USD)',config['costs'],index=config['costs'].index(BASE_COST),format_func=lambda x:f'${x:.2f}')
s=stats[stats.fee==fee].set_index('rule')
r=results[results.fee==fee].copy()
a,b,c=st.columns(3)
a.metric('Markets',int(s.markets.iloc[0]))
b.metric('Ensemble EU participation',f"{s.loc['Ensemble EU','participation']:.1%}")
c.metric('Maxmin EU participation',f"{s.loc['Maxmin EU','participation']:.1%}")
st.subheader('Decision and participation comparison')
st.dataframe(s[['up','down','abstain','participation','action_disagreement_vs_ensemble','mean_worst_eu','mean_max_regret','total_simulated_payoff']])
st.bar_chart(s[['up','down','abstain']])
st.subheader('Pairwise decision disagreement (fraction)')
st.dataframe(pairs[pairs.fee==fee].pivot(index='rule_a',columns='rule_b',values='disagreement_rate'))
st.subheader('Opportunity cost and hindsight evaluation (USD)')
st.dataframe(s[['mean_oracle_gap','abstain_forgone_oracle','abstain_forgone_ensemble','abstain_avoided_ensemble_loss','mean_gap_vs_ensemble']])
st.caption('Oracle sees the actual outcome; it is an unattainable hindsight benchmark. Ensemble comparison uses a fixed feasible-in-the-model decision rule, not a verified executable strategy.')
st.subheader('Cumulative hypothetical payoff (not an account return)')
r['observation_time']=pd.to_datetime(r.observation_time,utc=True)
w=r.pivot(index='observation_time',columns='rule',values='payoff').sort_index()
st.line_chart(w.cumsum())
st.subheader('Cost sensitivity — all fixed scenarios')
st.dataframe(stats[['fee','rule','participation','total_simulated_payoff']])
st.subheader('Leave-one-model-out sensitivity — base cost only')
st.dataframe(sens)
st.caption('Exploratory; not used to select models or change the main protocol.')
st.subheader('Individual historical market')
mid=st.selectbox('Market ID',r.market_id.unique())
st.dataframe(r[r.market_id==mid][['rule','action','mean_eu','worst_eu','max_regret','payoff','oracle_gap']])
st.subheader('Hypothetical theory sandbox (does not change reports)')
p=[st.slider(f'Candidate {i+1}: P(Up)',0.,1.,v) for i,v in enumerate([.32,.40,.47])]
u=st.slider('Hypothetical Up price',0.,1.,.35)
d=st.slider('Hypothetical Down price',0.,1.,.66)
f=st.slider('Hypothetical extra cost',0.,.10,.02)
choices=decide(p,u,d,f)
st.dataframe(pd.DataFrame([{'rule':k,'action':v[0],**dict(zip(ACTIONS,v[1]))} for k,v in choices.items()]))
st.caption('EU and Maxmin scores are maximized; regret scores are minimized. Ties prefer Abstain, then Up, then Down.')
with st.expander('Protocol and limitations'):
    st.json(config)
