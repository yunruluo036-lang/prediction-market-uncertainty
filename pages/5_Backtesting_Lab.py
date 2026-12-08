from pathlib import Path
import json
import pandas as pd
import streamlit as st

st.set_page_config(page_title='Backtesting Lab | MarketLens AI',layout='wide')
st.title('MarketLens AI — Backtesting Lab')
st.warning('Historical offline simulation. Reference prices are not verified executable quotes; costs are hypothetical. No bankroll or live orders.')
p=Path('reports/phase7')
if not (p/'evaluation_manifest.json').exists():
    st.info('Freeze, collect, audit and evaluate using python -m scripts.phase7. No completed evaluation yet.')
    st.stop()
manifest=json.loads((p/'evaluation_manifest.json').read_text())
protocol=json.loads((p/'protocol.json').read_text())
s=pd.read_csv(p/'backtest_summary.csv'); r=pd.read_parquet(p/'backtest_results.parquet')
b=pd.read_csv(p/'paired_bootstrap.csv'); g=pd.read_csv(p/'regimes.csv'); d=pd.read_csv(p/'pairwise_disagreement.csv')
st.caption(f"Frozen historical holdout: {protocol['start']} to {protocol['end']} (exclusive)")
cols=st.columns(3); cols[0].metric('Valid markets',manifest['markets']); cols[1].metric('Coverage',f"{manifest['markets']/protocol['expected']:.1%}"); cols[2].metric('Decision policies',7)
fee=st.sidebar.selectbox('Hypothetical cost per share',protocol['costs'],index=1,format_func=lambda x:f'${x:.2f}')
a=s[s.fee==fee].copy(); z=r[r.fee==fee].copy()
st.header('Performance and downside risk')
st.dataframe(a[['rule','markets','participation','total_simulated_payoff','max_drawdown','downside_deviation','mean_payoff_per_active','mean_worst_eu']])
st.bar_chart(a.set_index('rule')['participation'])
st.header('Cumulative simulated payoff ($)')
w=z.pivot(index='observation_time',columns='rule',values='cumulative_payoff').sort_index(); st.line_chart(w)
# Include starting balance of zero in the running peak.
st.header('Absolute drawdown ($)'); st.line_chart(w.cummax().clip(lower=0)-w)
st.header('Paired block bootstrap (dollars per market)')
st.caption('Positive difference favors the named rule; intervals are exploratory and conditional on historical sampling assumptions.')
st.dataframe(b[b.fee==fee]); st.header('Pairwise action disagreement'); st.dataframe(d[d.fee==fee].pivot(index='rule',columns='reference',values='disagreement'))
st.header('Opportunity costs relative to Ensemble EU'); st.dataframe(a[['rule','abstain_forgone_ensemble','abstain_avoided_ensemble_loss','mean_oracle_gap']])
st.header('Cost sensitivity (all fixed scenarios)'); st.dataframe(s[['fee','rule','participation','total_simulated_payoff']]); st.line_chart(s.pivot(index='fee',columns='rule',values='total_simulated_payoff'))
st.header('Leave-one-model-out sensitivity (base cost; descriptive only)'); st.dataframe(pd.read_csv(p/'model_sensitivity.csv'))
st.header('Market regimes'); kind=st.selectbox('Regime proxy',g.regime_type.unique()); st.dataframe(g[(g.fee==fee)&(g.regime_type==kind)]); st.caption('Market-price confidence and model disagreement, not BTC volatility regimes.')
st.header('Frozen probability model quality'); st.dataframe(pd.read_csv(p/'prediction_metrics.csv'))
with st.expander('Protocol and limitations'): st.json(protocol)
