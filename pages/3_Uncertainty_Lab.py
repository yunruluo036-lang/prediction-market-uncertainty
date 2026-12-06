from pathlib import Path
import json
import pandas as pd
import streamlit as st

st.set_page_config(page_title='Uncertainty Lab',layout='wide')
st.title('MarketLens AI — Uncertainty Lab')
st.caption('Historical research · no live trading')
root=Path('reports/phase5')
if not all((root/f).exists() for f in ['config.json','eligibility.csv','candidate_sets.parquet','all_model_disagreement.parquet','bootstrap.csv']):
    st.warning('Run python -m scripts.analyze_uncertainty first.'); st.stop()
c=json.loads((root/'config.json').read_text())
st.subheader('Validation-only model eligibility')
st.write('Absolute Brier tolerance:',c['brier_tolerance'])
st.dataframe(pd.read_csv(root/'eligibility.csv'))
mode=st.radio('Model pool',['Validation-eligible','All core models (sensitivity only)'])
models=c['models'] if mode=='Validation-eligible' else c['pool']
d=pd.read_parquet(root/('candidate_sets.parquet' if mode=='Validation-eligible' else 'all_model_disagreement.parquet'))
a,b,e=st.columns(3)
a.metric('Test markets',len(d)); b.metric('Mean range',f'{d.range_width.mean()*100:.2f} pp'); e.metric('Direction disagreements',int(d.direction_disagreement.sum()))
if len(models)==1: st.info('Only one model qualifies. A zero range does not imply absence of epistemic uncertainty.')
st.line_chart(d.set_index('observation_time')[['p_lower','p_mean','p_upper']])
i=st.selectbox('Historical market',list(range(len(d))),format_func=lambda i:str(d.iloc[i].observation_time))
r=d.iloc[i]
st.bar_chart(pd.DataFrame({'P(Up)':r[models].astype(float)}))
a,b,e=st.columns(3)
a.metric('Candidate range',f'{r.p_lower:.1%} – {r.p_upper:.1%}')
b.metric('Within entropy',f'{r.within_entropy:.4f} bits'); e.metric('Between entropy',f'{r.between_entropy:.4f} bits')
st.write('Candidate probabilities:',[float(r[m]) for m in models])
st.subheader('Moving-block bootstrap (95% approximate intervals)')
st.dataframe(pd.read_csv(root/'bootstrap.csv'))
st.warning('Model ranges are not confidence intervals or justified ambiguity sets. Entropy is an equal-weight mixture proxy. Bootstrap intervals describe aggregate statistics, not individual probabilities. Test outcomes were already inspected in Phase 4.')
