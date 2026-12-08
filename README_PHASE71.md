# Phase 7.1 — Statistical Validation Fix

Post-hoc supplementary analysis only. Run from repository root with the existing virtual environment. No network, training, model changes, decision changes or writes to Phase 7 files. Requires numpy, pandas, pyarrow, pytest; Streamlit for optional page.

```bash
python -m pytest tests/test_segmented_bootstrap.py -q
python -m scripts.phase71
python -m streamlit run app.py --server.address 127.0.0.1
```

Inputs under reports/phase7: protocol.json, audit_manifest.json, evaluation_manifest.json, holdout.parquet, backtest_results.parquet, backtest_summary.csv, paired_bootstrap.csv, audit_rejected.csv. The aggregate CSVs alone are insufficient. Checks manifest hashes for holdout and protocol, complete matched panel, original means and sign convention, missing slugs against frozen five-minute grid (observation at start + 180s). Original result parquet has no original manifest hash; consistency checks are not proof of authenticity.

Outputs under reports/phase7_1 (refuses overwrite): missing_markets.csv, missing_intervals.csv, continuous_segments.csv, rejection_reasons.csv, coverage.csv, paired_bootstrap_segmented.csv, backtest_summary_harmonized.csv, manifest.json. Archive output directory before a repeat. Source hashes are recorded and rechecked.

For block lengths 6, 12, 24, retain contiguous segments of at least that length. Sample nonwrapping blocks independently within each retained segment, with replacement, preserving segment sizes by truncating the last block. Pair payoff differences on the same market. 2000 draws, seed 42, percentile 95% intervals. Segments exactly one block long have no resampling variability; report insufficient when fewer than two block lengths of observations or no segment has multiple starting positions. Low coverage (<90% of observed markets) is flagged, not treated as a statistical validity threshold. `mean` and CI refer to retained subset, `full_mean` to all 8077 observations. Coverage relative to 8640 expected markets also reported. Edge weighting can bias moving-block percentile estimates; local stationarity and conditional segment sampling assumptions matter. Between-segment variation and missingness bias are not captured. No multiple-comparison correction. Do not select strategies or block lengths using results. New untouched data needed for confirmatory inference.

Positive difference = policy minus reference. Original summary field retained as `original_ensemble_minus_policy`, corrected field `policy_minus_ensemble`. No claim of executable prices or real profits.
