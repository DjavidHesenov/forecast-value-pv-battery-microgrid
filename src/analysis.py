"""Statistical analysis of the raw results (tables T1-T5, summary.json).

Normalised regret = (C_policy - C_PI) / (C_NB - C_PI) * 100, i.e. the percentage of the
attainable storage value (perfect-information saving over no battery) that is lost.
Confidence intervals: day-level bootstrap (2000 resamples, same resample indices for every run,
so that differences between runs are paired).
"""
import itertools
import json

import numpy as np
import pandas as pd
from scipy import stats

import config as C

R = C.RESULTS_DIR
FAM_LABEL = {"white": "White noise", "ar1": "Correlated (AR1)", "daily": "Day-level",
             "over": "Over-forecast bias", "under": "Under-forecast bias", "timing": "Timing shift",
             "mix": "Mixture"}


def load():
    runs = pd.read_csv(R / "runs.csv")
    daily = pd.read_csv(R / "daily_runs.csv.gz")
    base = pd.read_csv(R / "daily_baselines.csv.gz")
    return runs, daily, base


def value_of_storage(base, cfg):
    b = base[base.config == cfg].sort_values("day")
    return b, (b.NB - b.PI).sum()


def boot_idx_iid(n_days, n_boot=C.N_BOOT, seed=7):
    """Day-level bootstrap (original analysis plan; assumes independent days)."""
    return np.random.default_rng(seed).integers(0, n_days, size=(n_boot, n_days))


def boot_idx(n_days, n_boot=C.N_BOOT, seed=7, block=C.BOOT_BLOCK_DAYS):
    """Moving-block bootstrap with blocks of consecutive days, so that the dependence between
    neighbouring days (weather persistence) is kept inside each resample."""
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n_days / block))
    starts = rng.integers(0, n_days - block + 1, size=(n_boot, n_blocks))
    return (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(n_boot, -1)[:, :n_days]


def boot_p(boot_sums):
    """Two-sided bootstrap p-value for H0: difference = 0 (percentile method)."""
    b = np.asarray(boot_sums)
    p = 2 * min((b <= 0).mean(), (b >= 0).mean())
    return float(max(p, 1.0 / (len(b) + 1)))


def holm(pvals):
    """Holm-Bonferroni adjusted p-values (controls the family-wise error rate)."""
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = running
    return adj


def family_daily_regret(runs, daily, base, exp, cfg, level, policy, theta=0.0):
    """Daily regret per family, averaged over seeds. Returns dict family -> array(days)."""
    b, _ = value_of_storage(base, cfg)
    pi = b.PI.to_numpy()
    sel = runs[(runs.exp == exp) & (runs.config == cfg) & np.isclose(runs.level, level)
               & np.isclose(runs.theta, theta)]
    out = {}
    for fam, g in sel.groupby("family"):
        d = daily[daily.run_id.isin(g.run_id)].pivot(index="day", columns="run_id", values=policy)
        out[fam] = d.mean(axis=1).to_numpy() - pi
    return out


def table_main(runs, daily, base, idx):
    """T3: base case, nMAE = 8 %, both policies, with bootstrap CIs."""
    b, vos = value_of_storage(base, "base")
    rows = []
    sel = runs[(runs.exp == "E2") & np.isclose(runs.level, C.MAIN_LEVEL)]
    metric_cols = ["nMAE_pct", "nRMSE_pct", "nME_pct", "daily_energy_err_kwh"]
    regrets = {}
    for pol in ["DA", "MPC"]:
        regrets[pol] = family_daily_regret(runs, daily, base, "E2", "base", C.MAIN_LEVEL, pol)
    for fam in C.FAMILIES:
        m = sel[sel.family == fam][metric_cols].mean()
        row = {"family": fam, "label": FAM_LABEL[fam], **m.to_dict()}
        for pol in ["DA", "MPC"]:
            r = regrets[pol][fam]
            boot = r[idx].sum(axis=1)
            row[f"{pol}_regret"] = r.sum()
            row[f"{pol}_regret_lo"], row[f"{pol}_regret_hi"] = np.percentile(boot, [2.5, 97.5])
            row[f"{pol}_norm_pct"] = 100 * r.sum() / vos
            row[f"{pol}_norm_lo"], row[f"{pol}_norm_hi"] = 100 * np.percentile(boot, [2.5, 97.5]) / vos
        rows.append(row)
    t = pd.DataFrame(rows)
    rb_reg = (b.RB - b.PI).to_numpy()
    rb_boot = rb_reg[idx].sum(axis=1)
    refs = {"NB_cost": b.NB.sum(), "PI_cost": b.PI.sum(), "RB_cost": b.RB.sum(),
            "value_of_storage": vos, "RB_regret": rb_reg.sum(),
            "RB_norm_pct": 100 * rb_reg.sum() / vos,
            "RB_norm_ci": (100 * np.percentile(rb_boot, [2.5, 97.5]) / vos).tolist()}
    # paired pairwise differences between families (H1)
    pair = []
    for pol in ["DA", "MPC"]:
        for f1, f2 in itertools.combinations(C.FAMILIES, 2):
            diff = regrets[pol][f1] - regrets[pol][f2]
            bs = diff[idx].sum(axis=1)
            lo, hi = np.percentile(bs, [2.5, 97.5])
            pair.append(dict(policy=pol, f1=f1, f2=f2, diff=diff.sum(), lo=lo, hi=hi, p=boot_p(bs),
                             significant=bool(lo > 0 or hi < 0)))
    # H3: MPC vs DA per family (paired)
    h3 = []
    for fam in C.FAMILIES:
        diff = regrets["DA"][fam] - regrets["MPC"][fam]
        lo, hi = np.percentile(diff[idx].sum(axis=1), [2.5, 97.5])
        h3.append(dict(family=fam, DA_minus_MPC=diff.sum(), lo=lo, hi=hi, p=boot_p(diff[idx].sum(axis=1)),
                       reduction_pct=100 * diff.sum() / regrets["DA"][fam].sum()))
    pair, h3 = pd.DataFrame(pair), pd.DataFrame(h3)
    for pol in ["DA", "MPC"]:                       # Holm correction within each family of 15 comparisons
        m = pair.policy == pol
        pair.loc[m, "p_holm"] = holm(pair.loc[m, "p"])
    pair["significant_holm"] = pair.p_holm < 0.05
    h3["p_holm"] = holm(h3.p)
    h3["significant_holm"] = h3.p_holm < 0.05
    return t, refs, pair, h3


def table_sweep(runs, base):
    """E2: normalised regret per family and level (mean over seeds)."""
    _, vos = value_of_storage(base, "base")
    b, _ = value_of_storage(base, "base")
    pi = b.PI.sum()
    sel = runs[runs.exp == "E2"].copy()
    sel["DA_norm_pct"] = 100 * (sel.DA_cost - pi) / vos
    sel["MPC_norm_pct"] = 100 * (sel.MPC_cost - pi) / vos
    g = sel.groupby(["family", "level"])[["DA_norm_pct", "MPC_norm_pct", "nRMSE_pct", "nME_pct"]]
    agg = g.agg(["mean", "std", "count"])
    agg.columns = ["_".join(c) for c in agg.columns]
    return agg.reset_index()


def claims_check(sweep, sens):
    """General statements of the paper, checked in all 20 settings (4 accuracy levels x 2 policies in the
    base case, and 6 sensitivity variants x 2 policies at 8% nMAE)."""
    F = C.FAMILIES
    cases = []
    for lvl in C.NMAE_LEVELS:
        for pol in ["DA", "MPC"]:
            v = {f: sweep[(sweep.family == f) & np.isclose(sweep.level, lvl)][f"{pol}_norm_pct_mean"].iloc[0] for f in F}
            cases.append((f"base nMAE {lvl:g}%", pol, v))
    for r in sens.itertuples():
        if r.config == "base":
            continue
        for pol in ["DA", "MPC"]:
            cases.append((r.config, pol, {f: getattr(r, f"{pol}_{f}") for f in F}))
    da = {c: v for c, p, v in cases if p == "DA"}
    mp = {c: v for c, p, v in cases if p == "MPC"}
    return {"n_cases": len(cases),
            "over_costlier_than_under": int(sum(v["over"] > v["under"] for _, _, v in cases)),
            "under_is_cheapest": int(sum(min(v, key=v.get) == "under" for _, _, v in cases)),
            "timing_worst_for_DA": int(sum(max(v, key=v.get) == "timing" for v in da.values())),
            "n_DA_cases": len(da),
            "MPC_below_DA_all_families_all_cases": bool(all(mp[c][f] < da[c][f] for c in mp for f in F))}


def table_random(runs, base):
    """E3: rank correlations between error metrics and regret."""
    b, vos = value_of_storage(base, "base")
    pi = b.PI.sum()
    sel = runs[runs.exp == "E3"].copy()
    sel["DA_norm_pct"] = 100 * (sel.DA_cost - pi) / vos
    sel["MPC_norm_pct"] = 100 * (sel.MPC_cost - pi) / vos
    sel["abs_nME_pct"] = sel.nME_pct.abs()
    metrics = ["nMAE_pct", "nRMSE_pct", "abs_nME_pct", "price_wMAE_pct", "daily_energy_err_kwh"]
    rows = []
    for m in metrics:
        for pol in ["DA", "MPC"]:
            rho, p = stats.spearmanr(sel[m], sel[f"{pol}_norm_pct"])
            tau, _ = stats.kendalltau(sel[m], sel[f"{pol}_norm_pct"])
            rows.append(dict(metric=m, policy=pol, spearman=rho, p_value=p, kendall=tau,
                             discordant_pairs_pct=100 * (1 - tau) / 2))
    # explicit example of a rank reversal: lower MAE but higher regret (largest regret gap)
    ex = None
    s = sel.sort_values("nMAE_pct").reset_index(drop=True)
    best = 0.0
    for i in range(len(s)):
        for j in range(i + 1, len(s)):
            gap = s.DA_norm_pct[i] - s.DA_norm_pct[j]
            if s.nMAE_pct[j] - s.nMAE_pct[i] > 2.0 and gap > best:
                best = gap
                ex = dict(low_mae=s.loc[i, ["family", "nMAE_pct", "DA_norm_pct"]].to_dict(),
                          high_mae=s.loc[j, ["family", "nMAE_pct", "DA_norm_pct"]].to_dict())
    return pd.DataFrame(rows), sel, ex


def table_sensitivity(runs, base):
    """E4 (+ base slice of E2): normalised regret per configuration and family."""
    rows = []
    for cfg in ["base", *C.SENSITIVITY]:
        b, vos = value_of_storage(base, cfg)
        pi = b.PI.sum()
        exp = "E2" if cfg == "base" else "E4"
        sel = runs[(runs.exp == exp) & (runs.config == cfg) & np.isclose(runs.level, C.MAIN_LEVEL)]
        g = sel.groupby("family")[["DA_cost", "MPC_cost"]].mean()
        row = {"config": cfg, "value_of_storage": vos,
               "RB_norm_pct": 100 * (b.RB.sum() - pi) / vos}
        for fam in C.FAMILIES:
            row[f"DA_{fam}"] = 100 * (g.loc[fam, "DA_cost"] - pi) / vos
            row[f"MPC_{fam}"] = 100 * (g.loc[fam, "MPC_cost"] - pi) / vos
        rows.append(row)
    t = pd.DataFrame(rows)
    # rank agreement of the family ordering with the base case (Kendall tau)
    for pol in ["DA", "MPC"]:
        base_rank = t.loc[t.config == "base", [f"{pol}_{f}" for f in C.FAMILIES]].to_numpy().ravel()
        t[f"{pol}_kendall_vs_base"] = [
            stats.kendalltau(base_rank, t.loc[i, [f"{pol}_{f}" for f in C.FAMILIES]]
                             .to_numpy(dtype=float))[0] for i in t.index]
    return t


def _test_nmae(fam, seed, theta, test_days, x):
    from forecasts import make_forecast, nmae
    fc, _ = make_forecast(fam, C.MAIN_LEVEL, seed, x)
    if theta != 0.0:
        fc = np.clip((1.0 - theta) * fc, 0.0, x["pv_cap"])
    mask = x["daylight"].copy()
    mask[~np.isin(np.arange(mask.shape[0]), test_days)] = False
    return nmae(fc, x["pv"], mask, x["pv_cap"])


def table_calibration(runs, daily, base, split="chronological"):
    """E5: theta* chosen on tuning days, evaluated on held-out test days.
    split='chronological': tune on Jan-Jun, test on Jul-Dec (primary, stricter).
    split='odd_even': tune on odd days, test on even days (original analysis plan)."""
    from data import get_inputs
    x = get_inputs()
    b, _ = value_of_storage(base, "base")
    pi = b.set_index("day").PI
    nb = b.set_index("day").NB
    days = pi.index.to_numpy()
    if split == "chronological":
        tune, test = days[days < C.SPLIT_DAY], days[days >= C.SPLIT_DAY]
    else:
        tune, test = days[days % 2 == 1], days[days % 2 == 0]
    vos_test = (nb - pi).loc[test].sum()
    rows = []
    sel = runs[runs.exp == "E5"]
    for (fam, seed), g in sel.groupby(["family", "seed"]):
        for pol in ["DA", "MPC"]:
            reg = {}
            for _, r in g.iterrows():
                d = daily[daily.run_id == r.run_id].set_index("day")[pol]
                reg[r.theta] = (d - pi)
            th_star = min(reg, key=lambda th: reg[th].loc[tune].sum())
            rows.append(dict(split=split, family=fam, seed=seed, policy=pol, theta_star=th_star,
                             test_regret_theta0=reg[0.0].loc[test].sum(),
                             test_regret_star=reg[th_star].loc[test].sum(),
                             test_norm_theta0=100 * reg[0.0].loc[test].sum() / vos_test,
                             test_norm_star=100 * reg[th_star].loc[test].sum() / vos_test,
                             test_nMAE_theta0=_test_nmae(fam, seed, 0.0, test, x),
                             test_nMAE_star=_test_nmae(fam, seed, th_star, test, x)))
    t = pd.DataFrame(rows)
    t["regret_change_pct"] = 100 * (t.test_regret_star / t.test_regret_theta0 - 1)
    curve = sel.copy()
    curve["DA_norm_pct"] = 100 * (curve.DA_cost - pi.sum()) / (nb - pi).sum()
    curve["MPC_norm_pct"] = 100 * (curve.MPC_cost - pi.sum()) / (nb - pi).sum()
    curve = curve.groupby(["family", "theta"])[["nMAE_pct", "DA_norm_pct", "MPC_norm_pct"]].mean()
    return t, curve.reset_index()


def main():
    runs, daily, base = load()
    n_days = base.day.nunique()
    idx = boot_idx(n_days)
    t_main, refs, pairs, h3 = table_main(runs, daily, base, idx)
    t_sweep = table_sweep(runs, base)
    t_rand, rand_runs, example = table_random(runs, base)
    t_sens = table_sensitivity(runs, base)
    t_cal, cal_curve = table_calibration(runs, daily, base, "chronological")
    t_cal_oe, _ = table_calibration(runs, daily, base, "odd_even")
    # robustness record: the original day-level (iid) bootstrap
    _, _, pairs_iid, _ = table_main(runs, daily, base, boot_idx_iid(n_days))

    out = R / "tables"
    out.mkdir(exist_ok=True)
    t_main.to_csv(out / "T3_main_8pct.csv", index=False)
    pairs.to_csv(out / "T3b_pairwise_differences.csv", index=False)
    h3.to_csv(out / "T3c_mpc_vs_da.csv", index=False)
    t_sweep.to_csv(out / "T_sweep_levels.csv", index=False)
    t_rand.to_csv(out / "T4_rank_correlations.csv", index=False)
    rand_runs.to_csv(out / "E3_random_forecasts.csv", index=False)
    t_sens.to_csv(out / "T5_sensitivity.csv", index=False)
    t_cal.to_csv(out / "T6_calibration.csv", index=False)
    t_cal_oe.to_csv(out / "T6_calibration_odd_even.csv", index=False)
    pairs_iid.to_csv(out / "T3b_pairwise_differences_iid_bootstrap.csv", index=False)
    cal_curve.to_csv(out / "T6b_calibration_curve.csv", index=False)

    summary = {
        "references": refs,
        "H1_pairs_significant": {pol: int(pairs[pairs.policy == pol].significant.sum())
                                 for pol in ["DA", "MPC"]},
        "H1_pairs_total": int(len(pairs) / 2),
        "H1_pairs_significant_holm": {pol: int(pairs[pairs.policy == pol].significant_holm.sum())
                                      for pol in ["DA", "MPC"]},
        "H3_all_significant_holm": bool(h3.significant_holm.all()),
        "claims_check_20_settings": claims_check(t_sweep, t_sens),
        "H1_regret_range_DA_pct": [t_main.DA_norm_pct.min(), t_main.DA_norm_pct.max()],
        "H1_regret_range_MPC_pct": [t_main.MPC_norm_pct.min(), t_main.MPC_norm_pct.max()],
        "H3_all_families_MPC_better": bool((h3.lo > 0).all()),
        "H3_reduction_pct": h3.set_index("family").reduction_pct.round(1).to_dict(),
        "E3_rank_reversal_example": example,
        "bootstrap": f"moving-block, {C.BOOT_BLOCK_DAYS}-day blocks, {C.N_BOOT} resamples",
        "H1_pairs_significant_iid_bootstrap": {pol: int(pairs_iid[pairs_iid.policy == pol].significant.sum())
                                               for pol in ["DA", "MPC"]},
        "E5_split": "chronological: tune Jan-Jun, test Jul-Dec",
        "E5_theta_star": t_cal.groupby("policy").theta_star.apply(list).to_dict(),
        "E5_mean_regret_change_pct": t_cal.groupby("policy").regret_change_pct.mean().to_dict(),
        "E5_mean_regret_change_pct_odd_even": t_cal_oe.groupby("policy").regret_change_pct.mean().to_dict(),
    }
    with open(R / "summary.json", "w") as fh:
        json.dump(summary, fh, indent=2, default=float)
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 30)
    print(json.dumps(summary, indent=2, default=float))
    print(t_main.round(2).to_string())
    print(t_rand.round(3).to_string())
    print(t_sens.round(1).to_string())
    print(t_cal.round(2).to_string())


if __name__ == "__main__":
    main()
