"""Runs experiments E1-E5 (see ANALYSIS_PLAN.md) and writes raw results to ../results/.

Outputs
  results/daily_baselines.csv.gz  per configuration and day: PI, RB, NB costs
  results/runs.csv                one row per forecast run: settings, error metrics, annual costs
  results/daily_runs.csv.gz       per run and day: DA and MPC realised costs
  results/run_info.json           software versions, run time, configuration dump
"""
import json
import os
import platform
import sys
import time
from dataclasses import asdict
from multiprocessing import Pool

import numpy as np
import pandas as pd
import scipy

import config as C
from data import get_inputs
from forecasts import make_forecast, error_metrics
from microgrid import perfect_information, day_ahead, mpc, rule_based, no_battery

CONFIGS = {"base": C.BASE, **C.SENSITIVITY}
_X = None


def _init():
    global _X
    _X = get_inputs()


def build_tasks():
    tasks = []

    def seeds_for(fam):
        return [1] if fam in C.DETERMINISTIC else C.SEEDS

    # E1/E2: base configuration, all levels
    for lvl in C.NMAE_LEVELS:
        for fam in C.FAMILIES:
            for s in seeds_for(fam):
                tasks.append(dict(exp="E2", config="base", family=fam, level=lvl, seed=s, theta=0.0))
    # E3: random forecasts
    rng = np.random.default_rng(12345)
    fams = C.FAMILIES + ["mix"]
    for i in range(C.N_RANDOM_FORECASTS):
        fam = fams[rng.integers(len(fams))]
        lvl = float(np.round(rng.uniform(2.0, 18.0), 3))
        w = rng.dirichlet(np.ones(4)).tolist()
        sign = float(rng.choice([-1.0, 1.0]))
        tasks.append(dict(exp="E3", config="base", family=fam, level=lvl, seed=1000 + i,
                          theta=0.0, mix_w=w, mix_sign=sign))
    # E4: sensitivity, main level
    for cname in C.SENSITIVITY:
        for fam in C.FAMILIES:
            for s in seeds_for(fam):
                tasks.append(dict(exp="E4", config=cname, family=fam, level=C.MAIN_LEVEL,
                                  seed=s, theta=0.0))
    # E5: calibration of unbiased stochastic families
    for fam in ["white", "ar1", "daily"]:
        for s in C.SEEDS:
            for th in C.CALIB_THETAS:
                tasks.append(dict(exp="E5", config="base", family=fam, level=C.MAIN_LEVEL,
                                  seed=s, theta=th))
    for i, t in enumerate(tasks):
        t["run_id"] = i
    return tasks


def run_task(task):
    x = _X
    scen = CONFIGS[task["config"]]
    bat, buy, sell = scen.battery, scen.tariff.buy(), scen.tariff.sell()
    fc, k = make_forecast(task["family"], task["level"], task["seed"], x,
                          mix_weights=task.get("mix_w"), mix_sign=task.get("mix_sign", 1.0))
    if task["theta"] != 0.0:
        fc = np.clip((1.0 - task["theta"]) * fc, 0.0, x["pv_cap"])
    metrics = error_metrics(fc, x, C.BASE.tariff.buy())
    pv, load = x["pv"], x["load"]
    n = pv.shape[0]
    da = np.array([day_ahead(pv[d], load[d], fc[d], buy, sell, bat) for d in range(n)])
    mp = np.array([mpc(pv[d], load[d], fc[d], buy, sell, bat) for d in range(n)])
    row = {k_: v for k_, v in task.items() if k_ not in ("mix_w", "mix_sign")}
    row.update(magnitude_k=k, **metrics, DA_cost=da.sum(), MPC_cost=mp.sum())
    if task.get("mix_w") is not None:
        row.update({f"mix_w{i}": w for i, w in enumerate(task["mix_w"])}, mix_sign=task["mix_sign"])
    return row, da, mp


def baselines(x):
    rows = []
    pv, load = x["pv"], x["load"]
    for cname, scen in CONFIGS.items():
        bat, buy, sell = scen.battery, scen.tariff.buy(), scen.tariff.sell()
        for d in range(pv.shape[0]):
            rows.append(dict(config=cname, day=d,
                             PI=perfect_information(pv[d], load[d], buy, sell, bat),
                             RB=rule_based(pv[d], load[d], buy, sell, bat),
                             NB=no_battery(pv[d], load[d], buy, sell)))
    return pd.DataFrame(rows)


def main():
    C.RESULTS_DIR.mkdir(exist_ok=True)
    t0 = time.time()
    x = get_inputs()
    base_df = baselines(x)
    base_df.to_csv(C.RESULTS_DIR / "daily_baselines.csv.gz", index=False)
    print(f"baselines done in {time.time() - t0:.1f}s", flush=True)

    tasks = build_tasks()
    print(f"{len(tasks)} forecast runs", flush=True)
    rows, daily = [], []
    with Pool(processes=os.cpu_count(), initializer=_init) as pool:
        for i, (row, da, mp) in enumerate(pool.imap_unordered(run_task, tasks, chunksize=2)):
            rows.append(row)
            daily.append(pd.DataFrame({"run_id": row["run_id"], "day": np.arange(len(da)),
                                       "DA": da, "MPC": mp}))
            if (i + 1) % 25 == 0:
                print(f"  {i + 1}/{len(tasks)}  {time.time() - t0:.0f}s", flush=True)
    runs = pd.DataFrame(rows).sort_values("run_id")
    runs.to_csv(C.RESULTS_DIR / "runs.csv", index=False)
    pd.concat(daily).sort_values(["run_id", "day"]).to_csv(
        C.RESULTS_DIR / "daily_runs.csv.gz", index=False)

    info = {
        "runtime_s": round(time.time() - t0, 1),
        "python": sys.version, "platform": platform.platform(),
        "numpy": np.__version__, "scipy": scipy.__version__, "pandas": pd.__version__,
        "n_runs": len(tasks), "pvgis_inputs": x["meta"],
        "configs": {k: asdict(v) for k, v in CONFIGS.items()},
    }
    with open(C.RESULTS_DIR / "run_info.json", "w") as fh:
        json.dump(info, fh, indent=2, default=str)
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
