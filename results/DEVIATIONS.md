# Deviations from ANALYSIS_PLAN.md

1. **E4 feed-in level 0.10 replaced by 0.08 c.u./kWh** (2 Dec 2026, before any forecast run was completed).
   The first execution stopped in the baseline stage with an unbounded LP for the case feed-in = 0.10.
   The off-peak import price is 0.08, so an export price of 0.10 makes simultaneous import and export
   profitable without limit, because the model has no grid-capacity limits. Physically, a single meter
   cannot import and export at the same time, so the case is meaningless rather than informative.
   0.08 (export valued at the off-peak price) is the highest feed-in price that keeps the export price at or
   below the import price in every hour. A guard (`sell <= buy`) was added to `solve_lp`.
   No results had been produced when this change was made.

2. **Stricter statistics after internal review** (2 Dec 2026, after all results had been produced).
   A reviewer of the draft pointed out that (a) neighbouring days are not independent because weather persists, and
   (b) an odd/even-day split leaks information between tuning and test days. Two analysis steps were therefore changed:
   - Confidence intervals: day-level bootstrap → **moving-block bootstrap with 7-day blocks** (`analysis.py`, `boot_idx`).
     The original day-level results are kept in `tables/T3b_pairwise_differences_iid_bootstrap.csv`.
   - E5 calibration: odd/even split → **chronological split** (tune on 1 Jan–30 Jun, test on 1 Jul–31 Dec).
     The original odd/even results are kept in `tables/T6_calibration_odd_even.csv`.
   No simulation was re-run; only the analysis changed. Outcome: 14 of 15 significant family pairs under both
   bootstraps; MPC better than day-ahead for every family under both; calibration gain 13% / 38% (chronological)
   vs 13% / 40% (odd/even) for day-ahead / MPC. Conclusions unchanged. Both versions are reported in Supplementary Table S7.

3. **New experiment E6 (trained machine-learning forecasters), added after internal review** (2 Dec 2026).
   Not part of the original analysis plan. A reviewer noted that no real AI forecasting model was evaluated. E6 trains
   gradient-boosted tree forecasters (scikit-learn) with squared, absolute and quantile loss on PVGIS 2015–2018,
   chooses the quantile on 2019 by value lost, retrains on 2015–2019 and tests on 2020 (`src/ai_forecasters.py`).
   Because E6 was designed after the other results were known, it should be read as a confirmatory check with real
   models, not as a pre-registered test. All E6 results are reported, including the non-significant ones
   (`results/ai/`, Supplementary Tables S8–S10).

4. **Final quality-assurance revision** (3 Dec 2026).
   - Multiple comparisons: Holm–Bonferroni correction added (`analysis.holm`, bootstrap p-values `analysis.boot_p`).
     Simulated forecasts: 14 of 15 pairs remain significant for each controller. Trained forecasters: the comparison
     "absolute loss vs quantile q = 0.45 (MPC)" was significant before correction (p = 0.022) but not after (p_Holm = 0.11);
     the paper now reports it as not significant.
   - The paired comparisons of the trained forecasters, previously computed by a one-off command, are now part of
     `ai_forecasters.py` (reproducible).
   - Full re-run of the pipeline (`run_all.sh`): every raw result, table and figure was identical to the earlier results
     (`results/rerun_verification.json`). One confidence-interval bound changed in the last digit (3.5 → 3.6) because it
     is now computed from percentage values per resample rather than from summed differences.
   - The rule-based controller's daily cost can be slightly below the perfect-information cost on single days
     (its end-of-day energy is valued at the night price and it ignores the end-of-day rule), so it is described as an
     approximate reference only.
