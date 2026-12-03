"""Experiment E6: real machine-learning PV forecasters, evaluated by accuracy AND by operational value.

Design (chronological, no look-ahead):
  * Forecasts for day d are issued at midnight and use only information up to the end of day d-1
    (lagged PV, recent clearness, sun height, season, yesterday's temperature). No weather forecast (NWP)
    is used, so these are "statistical day-ahead" forecasters.
  * Models: persistence, smart persistence (yesterday's clearness x clear-sky), and gradient-boosted trees
    (scikit-learn HistGradientBoostingRegressor, identical features and hyper-parameters) trained with
    three loss functions: squared error (mean forecast), absolute error (median forecast, minimises MAE),
    and quantile loss (q < 0.5 gives a deliberately cautious forecast).
  * Validation: train on 2015-2018, evaluate on 2019; the quantile q is chosen on 2019 by the value lost
    in the battery simulation (separately for the day-ahead plan and for MPC).
  * Test: retrain on 2015-2019, evaluate on 2020 (the year used in all other experiments, same load,
    tariff and battery).
Outputs: results/ai/*.csv, results/ai/summary.json
"""
import datetime as dt
import json
from multiprocessing import Pool

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

import config as C
from data import synthetic_load
from microgrid import perfect_information, day_ahead, mpc, no_battery

RAW = C.DATA_DIR / "raw"
OUT = C.RESULTS_DIR / "ai"
Q_GRID = [0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]
GBM = dict(max_iter=400, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=40, random_state=0)


# ----------------------------------------------------------------------------- data
def load_all_years():
    hourly = []
    for f in ["pvgis_baku_2015-2019_PVGIS-SARAH3.json", "pvgis_baku_2020_PVGIS-SARAH3.json"]:
        hourly += json.load(open(RAW / f))["outputs"]["hourly"]
    p = np.array([h["P"] for h in hourly]) / 1000.0
    sun = np.array([h["H_sun"] for h in hourly])
    temp = np.array([h["T2m"] for h in hourly])
    p, sun, temp = (np.roll(x, C.UTC_OFFSET_H) for x in (p, sun, temp))      # UTC -> local time
    n = len(p) // 24
    dates = [dt.date(2015, 1, 1) + dt.timedelta(days=i) for i in range(n)]
    return dates, p.reshape(n, 24), sun.reshape(n, 24), temp.reshape(n, 24)


def clearsky_climatology(pv, dates, years, half_window=7):
    """Upper envelope of PV by day-of-year and hour, from the given (training) years only."""
    doy = np.array([min(d.timetuple().tm_yday, 365) - 1 for d in dates])
    yrs = np.array([d.year for d in dates])
    train = np.isin(yrs, years)
    env = np.zeros((365, 24))
    for k in range(365):
        dist = np.minimum(np.abs(doy - k), 365 - np.abs(doy - k))
        sel = train & (dist <= half_window)
        env[k] = pv[sel].max(axis=0)
    return env[doy]          # clear-sky proxy for every day in the record


def features(pv, sun, temp, cs, dates):
    """One row per (day, hour) with d >= 7. Only information up to day d-1 is used."""
    n = pv.shape[0]
    doy = np.array([d.timetuple().tm_yday for d in dates])
    energy = pv.sum(axis=1)
    cs_energy = np.maximum(cs.sum(axis=1), 1e-6)
    clearness = energy / cs_energy
    rows = []
    for d in range(7, n):
        k1 = clearness[d - 1]
        k3 = clearness[d - 3:d].mean()
        t1 = temp[d - 1][sun[d - 1] > 0].mean() if (sun[d - 1] > 0).any() else temp[d - 1].mean()
        for h in range(24):
            rows.append((d, h, h, np.sin(2 * np.pi * doy[d] / 365.25), np.cos(2 * np.pi * doy[d] / 365.25),
                         sun[d, h], cs[d, h], pv[d - 1, h], pv[d - 2, h], pv[d - 7:d, h].mean(),
                         energy[d - 1], k1, k3, t1, pv[d, h]))
    cols = ["day", "hour", "f_hour", "f_sin", "f_cos", "f_sun", "f_cs", "f_pv1", "f_pv2", "f_pv7",
            "f_e1", "f_k1", "f_k3", "f_t1", "y"]
    return pd.DataFrame(rows, columns=cols)


# ----------------------------------------------------------------------------- models
def fit_predict(train_df, test_df, loss, q=None):
    X = [c for c in train_df.columns if c.startswith("f_")]
    tr = train_df[train_df.f_sun > 0]
    kw = dict(GBM, loss=loss)
    if loss == "quantile":
        kw["quantile"] = q
    m = HistGradientBoostingRegressor(**kw).fit(tr[X], tr.y)
    pred = np.where(test_df.f_sun > 0, m.predict(test_df[X]), 0.0)
    return np.clip(pred, 0.0, C.PV_RATED_KW)


def to_grid(df, values, n_days):
    out = np.zeros((n_days, 24))
    out[df.day.to_numpy() - df.day.min(), df.hour.to_numpy()] = values
    return out


# ----------------------------------------------------------------------------- simulation
_SIM = {}


def _init(pv, load):
    _SIM["pv"], _SIM["load"] = pv, load


def _simulate(args):
    name, fc = args
    pv, load = _SIM["pv"], _SIM["load"]
    bat, buy, sell = C.BASE.battery, C.BASE.tariff.buy(), C.BASE.tariff.sell()
    da = np.array([day_ahead(pv[d], load[d], fc[d], buy, sell, bat) for d in range(len(pv))])
    mp = np.array([mpc(pv[d], load[d], fc[d], buy, sell, bat) for d in range(len(pv))])
    return name, da, mp


def evaluate(year, pv, sun, load, forecasts):
    bat, buy, sell = C.BASE.battery, C.BASE.tariff.buy(), C.BASE.tariff.sell()
    pi = np.array([perfect_information(pv[d], load[d], buy, sell, bat) for d in range(len(pv))])
    nb = np.array([no_battery(pv[d], load[d], buy, sell) for d in range(len(pv))])
    vos = (nb - pi).sum()
    with Pool(initializer=_init, initargs=(pv, load)) as pool:
        sims = pool.map(_simulate, list(forecasts.items()))
    rows, daily = [], []
    day_mask = sun > 0
    for name, da, mp in sims:
        e = (forecasts[name] - pv)[day_mask]
        rows.append(dict(year=year, model=name,
                         nMAE_pct=100 * np.abs(e).mean() / C.PV_RATED_KW,
                         nRMSE_pct=100 * np.sqrt((e ** 2).mean()) / C.PV_RATED_KW,
                         nME_pct=100 * e.mean() / C.PV_RATED_KW,
                         DA_value_lost_pct=100 * (da - pi).sum() / vos,
                         MPC_value_lost_pct=100 * (mp - pi).sum() / vos))
        daily.append(pd.DataFrame({"year": year, "model": name, "day": np.arange(len(pv)),
                                   "DA": da - pi, "MPC": mp - pi, "vos_day": nb - pi}))
    return pd.DataFrame(rows), pd.concat(daily)


def year_slice(dates, year):
    idx = [i for i, d in enumerate(dates) if d.year == year]
    return slice(idx[0], idx[-1] + 1)


def forecasts_for(year, dates, pv, sun, temp, q_list):
    train_years = list(range(2015, year))
    cs = clearsky_climatology(pv, dates, train_years)
    df = features(pv, sun, temp, cs, dates)
    yrs = np.array([dates[d].year for d in df.day])
    tr, te = df[np.isin(yrs, train_years)], df[yrs == year]
    ys = year_slice(dates, year)
    n = ys.stop - ys.start
    fc = {}
    persist = np.vstack([pv[ys.start - 1:ys.start], pv[ys][:-1]])
    fc["Persistence"] = persist
    k1 = te.groupby("day").f_k1.first().to_numpy()
    fc["Smart persistence"] = np.clip(cs[ys] * k1[:, None], 0, C.PV_RATED_KW) * (sun[ys] > 0)
    fc["ML, squared loss"] = to_grid(te, fit_predict(tr, te, "squared_error"), n)
    fc["ML, absolute loss"] = to_grid(te, fit_predict(tr, te, "absolute_error"), n)
    for q in q_list:
        fc[f"ML, quantile q={q:.2f}"] = to_grid(te, fit_predict(tr, te, "quantile", q), n)
    return fc, ys


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    dates, pv, sun, temp = load_all_years()

    # ---- validation year 2019: choose the quantile by value lost
    fc19, ys19 = forecasts_for(2019, dates, pv, sun, temp, Q_GRID)
    load19 = synthetic_load(temp[ys19], year=2019)
    val, val_daily = evaluate(2019, pv[ys19], sun[ys19], load19, fc19)
    val.to_csv(OUT / "validation_2019.csv", index=False)
    qrows = val[val.model.str.startswith("ML, quantile")].copy()
    qrows["q"] = qrows.model.str.extract(r"q=([0-9.]+)").astype(float)
    q_da = float(qrows.loc[qrows.DA_value_lost_pct.idxmin(), "q"])
    q_mpc = float(qrows.loc[qrows.MPC_value_lost_pct.idxmin(), "q"])
    print(val.round(2).to_string())
    print("chosen q (2019):", q_da, q_mpc)

    # ---- test year 2020
    from data import get_inputs
    x20 = get_inputs()                                    # identical PV/load to all other experiments
    fc20, ys20 = forecasts_for(2020, dates, pv, sun, temp, sorted({q_da, q_mpc}))
    assert np.allclose(pv[ys20][:, 4:], x20["pv"][:, 4:])  # same PV (hours 0-3 of 1 Jan are night)
    test, test_daily = evaluate(2020, x20["pv"], x20["daylight"].astype(float), x20["load"], fc20)
    test.to_csv(OUT / "test_2020.csv", index=False)
    pd.concat([val_daily, test_daily]).to_csv(OUT / "daily_regret.csv.gz", index=False)
    print(test.round(2).to_string())

    # ---- block-bootstrap CIs (2020) and paired comparison: best-nMAE model vs value-tuned quantile model
    from analysis import boot_idx
    idx = boot_idx(366)
    td = test_daily.set_index(["model", "day"])
    vos = test_daily[test_daily.model == "Persistence"].vos_day.to_numpy()
    ci = {}
    for mdl in test.model:
        for pol in ["DA", "MPC"]:
            r = td.loc[mdl][pol].to_numpy()
            b = 100 * r[idx].sum(1) / vos[idx].sum(1)
            ci[(mdl, pol)] = np.percentile(b, [2.5, 97.5]).tolist()
    test["DA_ci"] = [ci[(m, "DA")] for m in test.model]
    test["MPC_ci"] = [ci[(m, "MPC")] for m in test.model]
    best_mae = test.loc[test.nMAE_pct.idxmin(), "model"]
    comps = {}
    for pol, q in [("DA", q_da), ("MPC", q_mpc)]:
        qm = f"ML, quantile q={q:.2f}"
        diff = td.loc[best_mae][pol].to_numpy() - td.loc[qm][pol].to_numpy()
        b = 100 * diff[idx].sum(1) / vos[idx].sum(1)
        comps[pol] = dict(best_nMAE_model=best_mae, value_tuned_model=qm,
                          diff_value_lost_pct=100 * diff.sum() / vos.sum(),
                          ci=np.percentile(b, [2.5, 97.5]).tolist())
    # paired comparisons reported in the paper (bootstrap p-values, Holm correction over all 10 tests)
    from analysis import boot_p, holm
    plan = [("Persistence", "Smart persistence"), ("Persistence", "ML, absolute loss"),
            ("ML, absolute loss", "ML, squared loss"), ("ML, absolute loss", f"ML, quantile q={q_mpc:.2f}"),
            ("ML, absolute loss", f"ML, quantile q={q_da:.2f}")]
    pw = []
    for pol in ["DA", "MPC"]:
        for a_, b_ in plan:
            diff = td.loc[a_][pol].to_numpy() - td.loc[b_][pol].to_numpy()
            bs = 100 * diff[idx].sum(1) / vos[idx].sum(1)
            lo, hi = np.percentile(bs, [2.5, 97.5])
            pw.append(dict(a=a_, b=b_, policy=pol, diff_pct=float(100 * diff.sum() / vos.sum()), ci=[float(lo), float(hi)],
                           p=boot_p(bs), significant=bool(lo > 0 or hi < 0)))
    for c, ph in zip(pw, holm([c["p"] for c in pw])):
        c["p_holm"] = float(ph)
        c["significant_holm"] = bool(ph < 0.05)
    json.dump(pw, open(OUT / "pairwise_2020.json", "w"), indent=1)
    summary = dict(q_chosen_2019={"DA": q_da, "MPC": q_mpc}, best_nMAE_model_2020=best_mae,
                   best_DA_model_2020=test.loc[test.DA_value_lost_pct.idxmin(), "model"],
                   best_MPC_model_2020=test.loc[test.MPC_value_lost_pct.idxmin(), "model"],
                   comparison=comps, gbm_params=GBM, q_grid=Q_GRID,
                   nMAE_exact=test.set_index("model").nMAE_pct.to_dict())
    test.to_csv(OUT / "test_2020.csv", index=False)
    json.dump(summary, open(OUT / "summary.json", "w"), indent=2, default=float)
    print(json.dumps(summary, indent=2, default=float))


if __name__ == "__main__":
    main()
