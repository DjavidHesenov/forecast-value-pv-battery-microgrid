"""Generates results/paper_tables.json and results/paper_numbers.json for the manuscript builder,
and editable CSV copies of every manuscript table in results/tables/manuscript/.
Every number printed in the paper comes from this script, so it can be traced to the raw results.
"""
import json

import numpy as np
import pandas as pd

import config as C
from data import get_inputs

R = C.RESULTS_DIR
TAB = R / "tables"
FAM = {"white": "Random noise", "ar1": "Persistent noise", "daily": "Whole-day error", "over": "Over-forecast bias", "under": "Under-forecast bias", "timing": "Timing error"}


def f1(x):
    return f"{x:.1f}"


def ci(lo, hi):
    return f"[{lo:.1f}, {hi:.1f}]"


def t1():
    return {
        "caption": "Decision-layer approaches for PV–battery EMS and the way forecast uncertainty enters them.",
        "widths_cm": [2.9, 3.1, 2.5, 3.7], "align": ["l", "l", "l", "l"], "font_size": 8,
        "header": [["Approach", "Use of forecasts", "Constraints", "Main limitation"]],
        "rows": [
            ["Deterministic MPC [@hu2024empc]", "point forecast, re-planned at each step",
             "explicit, hard", "no risk model; follows forecast bias"],
            ["Stochastic / robust MPC [@mesbah2016]", "scenarios, chance constraints, uncertainty sets",
             "explicit, probabilistic or worst case", "needs calibrated uncertainty; cost grows with scenarios"],
            ["Deep RL [@perera2021]", "implicit, learned from data or a simulator", "soft (penalties)",
             "safety, sample efficiency, simulation-to-reality gap"],
            ["Safe / constrained RL [@ye2023,su2025]", "implicit", "constrained MDP, safety layer",
             "guarantees mostly shown in simulation"],
            ["Decision-focused forecasting [@mandi2024,zhang2026dfl]", "trained on downstream decision cost",
             "through the embedded optimizer", "bilevel or differentiable training; tied to one decision model"],
        ],
    }


def t2(x):
    b, t = C.BASE.battery, C.BASE.tariff
    return {
        "caption": "Case-study parameters (base case; sensitivity values in brackets; c.u. = currency units).",
        "widths_cm": [2.4, 3.9, 2.3, 3.6], "align": ["l", "l", "l", "l"], "font_size": 8,
        "header": [["Parameter", "Value", "Parameter", "Value"]],
        "rows": [
            ["PV system", f"{C.PV_RATED_KW:.0f} kWp, 30°, south; PVGIS 2020", "Battery",
             f"{b.capacity_kwh:.0f} kWh, {b.p_ch_max_kw:.0f} kW [75, 300 kWh]"],
            ["Annual PV / load", f"{x['pv'].sum() / 1e3:.1f} / {x['load'].sum() / 1e3:.1f} MWh",
             "Efficiencies", f"$η^{{c}}$ = $η^{{d}}$ = {b.eta_ch:.2f}"],
            ["Import price", f"{t.offpeak:.2f} / {t.midpeak:.2f} / {t.peak:.2f} c.u./kWh (23–7 / 7–17 / 17–23 h)",
             "State of charge", f"{100 * b.soc_min:.0f}–{100 * b.soc_max:.0f}%; start, end ≥ {100 * b.soc_init:.0f}%"],
            ["Tariff variants", "flat 0.15; high-spread 0.05 / 0.13 / 0.32", "Throughput cost",
             f"{b.deg_cost:.3f} c.u./kWh"],
            ["Export price", f"{t.feed_in:.2f} c.u./kWh [0.00, 0.08]", "Horizon", "366 days, 1 h steps"],
        ],
    }


def t_types():
    return {
        "caption": "The six kinds of forecast error.",
        "widths_cm": [2.8, 4.7, 4.7], "align": ["l", "l", "l"], "font_size": 8,
        "header": [["Type of error", "Pattern of error", "Common cause"]],
        "rows": [
            ["Random noise", "independent hourly errors", "small passing clouds"],
            ["Persistent noise", "errors lasting several hours", "errors in weather models"],
            ["Whole-day error", "entire day over- or underestimated", "misforecast daily cloudiness"],
            ["Over-forecast bias", "PV consistently overestimated", "model bias, e.g. unmodelled soiling"],
            ["Under-forecast bias", "PV systematically underestimated", "overly conservative modelling"],
            ["Timing error", "right energy, shifted in time", "early or late cloud fronts"],
        ],
    }


def main():
    x = get_inputs()
    summ = json.load(open(R / "summary.json"))
    tm = pd.read_csv(TAB / "T3_main_8pct.csv")
    rc = pd.read_csv(TAB / "T4_rank_correlations.csv")
    sens = pd.read_csv(TAB / "T5_sensitivity.csv")
    cal = pd.read_csv(TAB / "T6_calibration.csv")
    h3 = pd.read_csv(TAB / "T3c_mpc_vs_da.csv")
    refs = summ["references"]

    tables = {"T1": t1(), "T2": t2(x), "TT": t_types()}

    # T3: main results at 8 % nMAE
    rows = []
    for r in tm.itertuples():
        rows.append([FAM[r.family], f"{r.nME_pct:+.1f}".replace("-", "−"),
                     f"{r.DA_norm_pct:.1f} {ci(r.DA_norm_lo, r.DA_norm_hi)}",
                     f"{r.MPC_norm_pct:.1f} {ci(r.MPC_norm_lo, r.MPC_norm_hi)}"])
    tables["T3"] = {
        "caption": f"Value loss (% of the attainable storage benefit, 95% confidence interval) at an equal "
                   f"daylight nMAE of {C.MAIN_LEVEL:.0f}%.",
        "widths_cm": [3.2, 1.9, 3.5, 3.5], "align": ["l", "c", "c", "c"], "font_size": 8,
        "header": [["Type of error", "Bias (%)", "Day-ahead schedule", "MPC"]],
        "rows": rows,
        "note": "Bias: mean daylight forecast error (% of rated PV power); positive values mean over-forecasting.",
    }

    # T4: rank correlations (E3)
    names = {"nMAE_pct": "nMAE", "nRMSE_pct": "nRMSE", "abs_nME_pct": "|nME| (bias)",
             "price_wMAE_pct": "price-weighted MAE", "daily_energy_err_kwh": "daily energy error"}
    rows = []
    for m, lab in names.items():
        da = rc[(rc.metric == m) & (rc.policy == "DA")].iloc[0]
        mp = rc[(rc.metric == m) & (rc.policy == "MPC")].iloc[0]
        rows.append([lab, f"{da.spearman:.2f}", f"{da.discordant_pairs_pct:.0f}",
                     f"{mp.spearman:.2f}", f"{mp.discordant_pairs_pct:.0f}"])
    tables["T4"] = {
        "caption": f"Rank agreement between error metrics and normalized regret over "
                   f"{C.N_RANDOM_FORECASTS} random forecasts (E3).",
        "widths_cm": [3.6, 1.9, 2.2, 1.9, 2.2], "align": ["l", "c", "c", "c", "c"], "font_size": 8,
        "header": [["Error metric", "Spearman (DA)", "Discordant pairs, DA (%)", "Spearman (MPC)",
                    "Discordant pairs, MPC (%)"]],
        "rows": rows,
        "note": "Discordant pairs: share of forecast pairs ranked in opposite order by the metric and by regret.",
    }

    # T5: sensitivity
    cfg_lab = {"base": "Base (TOU, 150 kWh, export 0.05)", "tariff=flat": "Flat tariff",
               "tariff=TOU-high": "High-spread TOU", "battery=75kWh": "Battery 75 kWh",
               "battery=300kWh": "Battery 300 kWh", "feedin=0.00": "Export price 0.00",
               "feedin=0.08": "Export price 0.08"}
    rows = []
    for r in sens.itertuples():
        da = {f: getattr(r, f"DA_{f}") for f in C.FAMILIES}
        mp = {f: getattr(r, f"MPC_{f}") for f in C.FAMILIES}
        best_da, worst_da = min(da, key=da.get), max(da, key=da.get)
        rows.append([cfg_lab[r.config], f"{r.value_of_storage:.0f}", f"{r.RB_norm_pct:.1f}",
                     f"{min(da.values()):.1f}–{max(da.values()):.1f}",
                     f"{min(mp.values()):.1f}–{max(mp.values()):.1f}",
                     f"{FAM[worst_da]}"])
    tables["T5"] = {
        "caption": f"Sensitivity of normalized regret (%) to the operating context, nMAE = {C.MAIN_LEVEL:.0f}% "
                   "(range over the six error families).",
        "widths_cm": [3.6, 1.5, 1.4, 1.7, 1.7, 2.3], "align": ["l", "c", "c", "c", "c", "l"], "font_size": 8,
        "header": [["Configuration", "Storage value (c.u.)", "RB", "DA range", "MPC range", "Worst family (DA)"]],
        "rows": rows,
    }

    # numbers for text
    tmi = tm.set_index("family")
    num = {
        "pv_mwh": f"{x['pv'].sum() / 1e3:.1f}", "load_mwh": f"{x['load'].sum() / 1e3:.1f}",
        "vos": f"{refs['value_of_storage']:.0f}", "nb_cost": f"{refs['NB_cost']:.0f}",
        "pi_cost": f"{refs['PI_cost']:.0f}", "rb_norm": f"{refs['RB_norm_pct']:.1f}",
        "pi_saving_pct": f"{100 * refs['value_of_storage'] / refs['NB_cost']:.1f}",
        "pairs_sig_da": summ["H1_pairs_significant"]["DA"], "pairs_sig_mpc": summ["H1_pairs_significant"]["MPC"],
        "pairs_total": summ["H1_pairs_total"],
        "pairs_sig_holm_da": summ.get("H1_pairs_significant_holm", {}).get("DA", ""),
        "pairs_sig_holm_mpc": summ.get("H1_pairs_significant_holm", {}).get("MPC", ""),
    }
    for fam in C.FAMILIES:
        num[f"da_{fam}"] = f"{tmi.loc[fam, 'DA_norm_pct']:.1f}"
        num[f"mpc_{fam}"] = f"{tmi.loc[fam, 'MPC_norm_pct']:.1f}"
        num[f"red_{fam}"] = f"{h3.set_index('family').loc[fam, 'reduction_pct']:.0f}"
    for m in ["nMAE_pct", "nRMSE_pct", "abs_nME_pct", "price_wMAE_pct", "daily_energy_err_kwh"]:
        for pol in ["DA", "MPC"]:
            r = rc[(rc.metric == m) & (rc.policy == pol)].iloc[0]
            num[f"rho_{m}_{pol}"] = f"{r.spearman:.2f}"
            num[f"disc_{m}_{pol}"] = f"{r.discordant_pairs_pct:.0f}"
    ex = summ.get("E3_rank_reversal_example")
    if ex:
        num.update(ex_lo_fam=FAM.get(ex["low_mae"]["family"], "mixture"),
                   ex_lo_mae=f"{ex['low_mae']['nMAE_pct']:.1f}", ex_lo_reg=f"{ex['low_mae']['DA_norm_pct']:.1f}",
                   ex_hi_fam=FAM.get(ex["high_mae"]["family"], "mixture"),
                   ex_hi_mae=f"{ex['high_mae']['nMAE_pct']:.1f}", ex_hi_reg=f"{ex['high_mae']['DA_norm_pct']:.1f}")
    for pol in ["DA", "MPC"]:
        c = cal[cal.policy == pol]
        num[f"cal_{pol}_change"] = f"{c.regret_change_pct.mean():.0f}"
        num[f"cal_{pol}_change_min"] = f"{c.regret_change_pct.min():.0f}"
        num[f"cal_{pol}_change_max"] = f"{c.regret_change_pct.max():.0f}"
        num[f"cal_{pol}_theta"] = ", ".join(sorted({f"{t:+.2f}" for t in c.theta_star}))
        num[f"cal_{pol}_theta_range"] = f"{100 * c.theta_star.min():.0f}–{100 * c.theta_star.max():.0f}"
        num[f"cal_{pol}_red"] = f"{-c.regret_change_pct.mean():.0f}"
        num[f"cal_{pol}_red_lo"] = f"{-c.regret_change_pct.max():.0f}"
        num[f"cal_{pol}_red_hi"] = f"{-c.regret_change_pct.min():.0f}"
        num[f"cal_{pol}_mae0"] = f"{c.test_nMAE_theta0.mean():.1f}"
        num[f"cal_{pol}_maestar"] = f"{c.test_nMAE_star.mean():.1f}"
    # ranges at the main level and white-noise equivalents (linear interpolation of the white-noise curve)
    sw = pd.read_csv(TAB / "T_sweep_levels.csv")
    for pol in ["DA", "MPC"]:
        num[f"{pol.lower()}_min"] = f"{tm[f'{pol}_norm_pct'].min():.1f}"
        num[f"{pol.lower()}_max"] = f"{tm[f'{pol}_norm_pct'].max():.1f}"
        num[f"{pol.lower()}_ratio"] = f"{tm[f'{pol}_norm_pct'].max() / tm[f'{pol}_norm_pct'].min():.1f}"
        w = sw[sw.family == "white"].sort_values("level")
        lv, rv = w.level.to_numpy(), w[f"{pol}_norm_pct_mean"].to_numpy()
        num[f"eqw_{pol}_lo"] = f"{np.interp(tm[f'{pol}_norm_pct'].min(), rv, lv):.0f}"
        num[f"eqw_{pol}_hi"] = f"{np.interp(tm[f'{pol}_norm_pct'].max(), rv, lv):.0f}"
        for fam in C.FAMILIES:
            for lvl in C.NMAE_LEVELS:
                v = sw[(sw.family == fam) & np.isclose(sw.level, lvl)][f"{pol}_norm_pct_mean"].iloc[0]
                num[f"sw_{pol}_{fam}_{int(lvl)}"] = f"{v:.1f}"
    num["rb_ci_lo"], num["rb_ci_hi"] = (f"{v:.1f}" for v in refs["RB_norm_ci"])
    key = {"base": "base", "tariff=flat": "flat", "tariff=TOU-high": "touhigh", "battery=75kWh": "b75",
           "battery=300kWh": "b300", "feedin=0.00": "fi0", "feedin=0.08": "fi8"}
    for r in sens.itertuples():
        k = key[r.config]
        da = [getattr(r, f"DA_{f}") for f in C.FAMILIES]
        mp = [getattr(r, f"MPC_{f}") for f in C.FAMILIES]
        num.update({f"s_{k}_vos": f"{r.value_of_storage:.0f}", f"s_{k}_rb": f"{r.RB_norm_pct:.1f}",
                    f"s_{k}_da_min": f"{min(da):.1f}", f"s_{k}_da_max": f"{max(da):.1f}",
                    f"s_{k}_mpc_min": f"{min(mp):.1f}", f"s_{k}_mpc_max": f"{max(mp):.1f}",
                    f"s_{k}_tau_da": f"{r.DA_kendall_vs_base:.1f}", f"s_{k}_tau_mpc": f"{r.MPC_kendall_vs_base:.1f}"})
        for f in C.FAMILIES:
            num[f"s_{k}_da_{f}"] = f"{getattr(r, f'DA_{f}'):.1f}"
            num[f"s_{k}_mpc_{f}"] = f"{getattr(r, f'MPC_{f}'):.1f}"
    num["n_random"] = C.N_RANDOM_FORECASTS
    # ---- E6: trained ML forecasters (test year 2020)
    AI = R / "ai"
    if (AI / "test_2020.csv").exists():
        from scipy import stats
        t = pd.read_csv(AI / "test_2020.csv").set_index("model")
        pw = json.load(open(AI / "pairwise_2020.json"))
        summ_ai = json.load(open(AI / "summary.json"))
        qd, qm = summ_ai["q_chosen_2019"]["DA"], summ_ai["q_chosen_2019"]["MPC"]
        mq_d, mq_m = f"ML, quantile q={qd:.2f}", f"ML, quantile q={qm:.2f}"

        def pair(a_, b_, pol):
            return next(c for c in pw if c["a"] == a_ and c["b"] == b_ and c["policy"] == pol)
        for key, m in [("pers", "Persistence"), ("smart", "Smart persistence"), ("mlsq", "ML, squared loss"),
                       ("mlabs", "ML, absolute loss"), ("qda", mq_d), ("qmpc", mq_m)]:
            num[f"ai_{key}_nmae"] = f"{t.loc[m, 'nMAE_pct']:.1f}"
            num[f"ai_{key}_da"] = f"{t.loc[m, 'DA_value_lost_pct']:.1f}"
            num[f"ai_{key}_mpc"] = f"{t.loc[m, 'MPC_value_lost_pct']:.1f}"
        num["ai_q_da"], num["ai_q_mpc"] = f"{qd:.2f}", f"{qm:.2f}"
        ml = t[t.index.str.startswith("ML")]
        num["ai_ml_da_range"] = f"{ml.DA_value_lost_pct.min():.1f}–{ml.DA_value_lost_pct.max():.1f}"
        num["ai_ml_mpc_range"] = f"{ml.MPC_value_lost_pct.min():.1f}–{ml.MPC_value_lost_pct.max():.1f}"
        for pol in ["DA", "MPC"]:
            c = pair("Persistence", "Smart persistence", pol)
            num[f"ai_ps_{pol}"] = f"{c['diff_pct']:.1f}"
            num[f"ai_ps_{pol}_ci"] = f"{c['ci'][0]:.1f}–{c['ci'][1]:.1f}"
            num[f"ai_rho_{pol}"] = f"{stats.spearmanr(t.nMAE_pct, t[f'{pol}_value_lost_pct']).statistic:.2f}"
        c45, c35 = pair("ML, absolute loss", mq_d, "MPC"), pair("ML, absolute loss", mq_m, "MPC")
        num["ai_abs_vs_qda_mpc"], num["ai_abs_vs_qda_mpc_ci"] = f"{c45['diff_pct']:.1f}", f"{c45['ci'][0]:.2f} to {c45['ci'][1]:.2f}".replace("-", "−")
        num["ai_abs_vs_qmpc_mpc"], num["ai_abs_vs_qmpc_mpc_ci"] = f"{c35['diff_pct']:.1f}", f"{c35['ci'][0]:.2f} to {c35['ci'][1]:.2f}".replace("-", "−")
        sig = lambda c: "significant" if c.get("significant_holm", c["significant"]) else "not significant"
        num["ai_abs_vs_qmpc_mpc_sig"] = sig(c35)
        num["ai_abs_vs_qda_mpc_sig"] = sig(c45)
        for pol in ["DA", "MPC"]:
            num[f"ai_ps_{pol}_sig"] = sig(pair("Persistence", "Smart persistence", pol))
            num[f"ai_ml_vs_pers_{pol}_sig"] = sig(pair("Persistence", "ML, absolute loss", pol))
        num["ai_pers_nmae_exact"] = f"{t.loc['Persistence', 'nMAE_pct']:.5f}"
        num["ai_smart_nmae_exact"] = f"{t.loc['Smart persistence', 'nMAE_pct']:.5f}"
        cda = pair("ML, absolute loss", mq_m, "DA")
        num["ai_qmpc_da_worse"] = f"{-cda['diff_pct']:.1f}"
        names = {"Persistence": "Persistence", "Smart persistence": "Smart persistence",
                 "ML, squared loss": "GBT, squared error loss", "ML, absolute loss": "GBT, absolute loss",
                 mq_m: f"GBT, quantile loss, q = {qm:.2f}", mq_d: f"GBT, quantile loss, q = {qd:.2f}"}
        best = {col: round(t[col].min(), 1) for col in ["nMAE_pct", "DA_value_lost_pct", "MPC_value_lost_pct"]}
        fmt = lambda m, col, v: f"**{v}**" if round(t.loc[m, col], 1) == best[col] else v   # ties at shown precision
        sgn = lambda v: "0.0" if abs(v) < 0.05 else f"{v:+.1f}".replace("-", "−")
        rows = [[names[m], fmt(m, "nMAE_pct", f"{r.nMAE_pct:.1f}"), sgn(r.nME_pct),
                 fmt(m, "DA_value_lost_pct", f"{r.DA_value_lost_pct:.1f}"), fmt(m, "MPC_value_lost_pct", f"{r.MPC_value_lost_pct:.1f}")]
                for m, r in t.iterrows()]
        tables["TAI"] = {
            "caption": "Trained forecasters, test year 2020: nMAE, bias and value loss (all in %). Best values are in bold.",
            "widths_cm": [4.4, 1.8, 1.6, 2.5, 1.9], "align": ["l", "c", "c", "c", "c"], "font_size": 8,
            "header": [["Forecaster", "nMAE", "Bias", "Day-ahead", "MPC"]],
            "rows": rows,
        }
    out = TAB / "manuscript"
    out.mkdir(exist_ok=True)
    for k, t in tables.items():
        pd.DataFrame(t["rows"], columns=t["header"][-1]).to_csv(out / f"{k}.csv", index=False)
    json.dump(tables, open(R / "paper_tables.json", "w"), indent=1, ensure_ascii=False)
    json.dump(num, open(R / "paper_numbers.json", "w"), indent=1, ensure_ascii=False)
    print(json.dumps(num, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
