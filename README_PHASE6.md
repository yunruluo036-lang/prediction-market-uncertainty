# Phase 6 — Decision Theory Engine

Run from the existing repository root in its activated virtual environment.
Requires numpy, pandas, pyarrow, pytest, streamlit (already used in earlier phases).

Inputs: reports/phase5/candidate_sets.parquet, config.json, eligibility.csv.
The model list and tolerance are read from the frozen Phase 5 configuration.

```
python -m pytest tests/test_decisions.py -v
python -m scripts.analyze_decisions
python -m streamlit run app.py --server.address 127.0.0.1
```

Main hypothetical extra cost: $0.02 per share. Sensitivity scenarios: $0 and $0.05.
One share per market, linear net payoff, no capital constraints, no real orders.
Ties prefer Abstain, then Up, then Down (absolute numerical tolerance 1e-12).
The single-model EU baselines are compared with equal-weight ensemble EU, Maxmin EU,
and Minimax Regret. Model removal experiments are descriptive only.
Choices are computed without outcome labels; outcomes enter only in evaluation.
The oracle is an unattainable hindsight benchmark, not a practical policy.
Historical prices are reference values, not verified executable prices.

Outputs: reports/phase6/{frozen_choices.parquet,decision_results.parquet,decision_summary.csv,pairwise_disagreement.csv,model_sensitivity.csv,config.json}.
Rerunning overwrites these outputs. Archive them before changing the protocol.
The current dataset is previously inspected; use a fresh, later holdout with frozen models and decision rules for Phase 7. Candidate disagreement is not proof of ambiguity.

Validation: 11 tests using synthetic inputs; real parquet I/O and Streamlit rendering must be verified locally.
