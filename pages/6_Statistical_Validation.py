from pathlib import Path
import pandas as pd
import streamlit as st
st.set_page_config(page_title='Statistical Validation | MarketLens AI',layout='wide')
st.title('Statistical Validation — Phase 7.1')
st.warning('Post-hoc supplementary analysis; original frozen experiment remains unchanged. Historical reference prices and hypothetical payoffs only.')
p=Path('reports/phase7_1')
if not (p/'manifest.json').exists():
    st.info('Run python -m scripts.phase71 first.'); st.stop()
c=pd.read_csv(p/'coverage.csv'); b=pd.read_csv(p/'paired_bootstrap_segmented.csv'); s=pd.read_csv(p/'backtest_summary_harmonized.csv')
st.subheader('Coverage by block length'); st.dataframe(c); st.bar_chart(c.set_index('block')[['coverage_observed','coverage_expected']])
st.caption('Short segments are excluded. Intervals target retained observations, not the full holdout or missing markets.')
st.subheader('Paired payoff differences'); fee=st.selectbox('Hypothetical cost',[.02,0.,.05]); ref=st.selectbox('Reference',['Ensemble EU','Always Abstain']); block=st.selectbox('Block length',[12,6,24]); z=b[(b.fee==fee)&(b.reference==ref)&(b.block==block)]
st.dataframe(z[['rule','full_mean','mean','lower','upper','eligible_markets','coverage_observed','status']]); st.caption('Positive = policy minus reference. Mean and interval use retained subset; full_mean uses all observed markets. No multiple-comparison correction.')
st.subheader('Harmonized full-sample differences'); st.dataframe(s[s.fee==fee][['rule','total_simulated_payoff','policy_minus_ensemble','original_ensemble_minus_policy']])
st.subheader('Missingness diagnostics'); st.dataframe(pd.read_csv(p/'rejection_reasons.csv')); st.dataframe(pd.read_csv(p/'missing_intervals.csv')); st.dataframe(pd.read_csv(p/'continuous_segments.csv'))
