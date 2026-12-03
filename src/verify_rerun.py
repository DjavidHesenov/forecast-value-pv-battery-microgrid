"""Compares a fresh re-run of the pipeline with a saved copy of earlier results.

Usage: python verify_rerun.py <old_results_dir>
Checks: every raw simulation cost (runs, daily costs, baselines), every analysis table, the trained-forecaster
results and every number used in the manuscript (paper_numbers.json). Prints a short report and writes
results/rerun_verification.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

NEW = Path(__file__).resolve().parents[1] / "results"
OLD = Path(sys.argv[1])
report = {}


def cmp_csv(rel, key_cols=None, tol=1e-9):
    a, b = pd.read_csv(OLD / rel), pd.read_csv(NEW / rel)
    common = [c for c in a.columns if c in b.columns]
    a, b = a[common], b[common]
    if a.shape != b.shape:
        return f"shape differs {a.shape} vs {b.shape}"
    num = a.select_dtypes("number").columns
    diff = float(np.nanmax(np.abs(a[num].to_numpy(float) - b[num].to_numpy(float)))) if len(num) else 0.0
    other = [c for c in common if c not in num]
    same_other = all((a[c].astype(str) == b[c].astype(str)).all() for c in other)
    return "identical" if diff <= tol and same_other else f"max numeric difference {diff:.3g}, text equal: {same_other}"


for rel in ["runs.csv", "daily_runs.csv.gz", "daily_baselines.csv.gz",
            "tables/T3_main_8pct.csv", "tables/T_sweep_levels.csv", "tables/T4_rank_correlations.csv",
            "tables/T5_sensitivity.csv", "tables/T6_calibration.csv", "tables/T6_calibration_odd_even.csv",
            "ai/validation_2019.csv"]:
    report[rel] = cmp_csv(rel)
# trained-forecaster test table: CI columns are stored as text lists
a, b = pd.read_csv(OLD / "ai/test_2020.csv"), pd.read_csv(NEW / "ai/test_2020.csv")
cols = ["nMAE_pct", "nRMSE_pct", "nME_pct", "DA_value_lost_pct", "MPC_value_lost_pct"]
report["ai/test_2020.csv"] = "identical" if np.allclose(a[cols], b[cols], atol=1e-9) else "differs"

old_num = json.load(open(OLD / "paper_numbers.json"))
new_num = json.load(open(NEW / "paper_numbers.json"))
changed = {k: (old_num[k], new_num[k]) for k in old_num if k in new_num and str(old_num[k]) != str(new_num[k])}
added = sorted(set(new_num) - set(old_num))
report["paper_numbers"] = {"compared": len(set(old_num) & set(new_num)), "changed": changed, "new_keys": added}

json.dump(report, open(NEW / "rerun_verification.json", "w"), indent=1, ensure_ascii=False)
for k, v in report.items():
    print(f"{k}: {v}")
