"""Figures for the paper. Each figure is written as PNG (600 dpi), PDF and SVG (editable vector)."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
import pandas as pd

import config as C

FIG = C.FIG_DIR
TAB = C.RESULTS_DIR / "tables"
plt.rcParams.update({
    "font.family": "Arial", "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6.8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "grid.color": "#e3e3e3",
    "grid.linewidth": 0.5, "svg.fonttype": "none", "pdf.fonttype": 42,
})
INK, INK2 = "#191919", "#666666"
# validated categorical order (dataviz reference palette, slots 1-6), plus marker shapes
COLORS = {"white": "#257de0", "ar1": "#f47230", "daily": "#00b894",
          "over": "#f2a600", "under": "#ee7fac", "timing": "#008a17"}
MARKERS = {"white": "o", "ar1": "s", "daily": "D", "over": "^", "under": "v", "timing": "P"}
LABELS = {"white": "Random noise", "ar1": "Persistent noise", "daily": "Whole-day error", "over": "Over-forecast bias", "under": "Under-forecast bias", "timing": "Timing error"}
CM = 1 / 2.54


def save(fig, name):
    FIG.mkdir(exist_ok=True)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(FIG / f"{name}.{ext}", dpi=600, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


# --------------------------------------------------------------------------- Fig. 1
def fig_fcvc():
    """Drawn at the printed size (12.2 cm wide) so that the smallest text is >= 6 pt."""
    W, H = 12.2, 3.5
    fig, ax = plt.subplots(figsize=(W * CM, H * CM))
    fig.subplots_adjust(0, 0, 1, 1)
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    accent, accent_fill = "#1b64be", "#e6f0fc"
    grey_fill, edge = "#f4f4f4", "#8a8a8a"

    def box(x, y, w, h, title, lines, fill=grey_fill, ec=edge, lw=0.7):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                    fc=fill, ec=ec, lw=lw))
        ax.text(x + w / 2, y + h - 0.16, title, ha="center", va="top", fontsize=7.0,
                fontweight="bold", color=INK, linespacing=1.1)
        ax.text(x + w / 2, y + h - 0.55, "\n".join(lines), ha="center", va="top", fontsize=6.5,
                color=INK, linespacing=1.25)

    def arrow(p, q, color=INK2):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=6, lw=0.7, color=color))

    w, h, y = 1.86, 1.5, 1.25
    gap = (W - 0.06 - 6 * w) / 5
    xs = [0.03 + i * (w + gap) for i in range(6)]
    spec = [("1 Data", ["measurements", "weather", "prices"]),
            ("2 Forecast", ["PV and demand", "(AI models)"]),
            ("3 Translation", ["fix bias", "weigh costly", "errors"]),
            ("4 Controller", ["optimization", "(MPC) or RL"]),
            ("5 Safety", ["check limits", "fallback rule"]),
            ("6 Microgrid", ["PV, battery", "load, grid"])]
    for i, (t, l) in enumerate(spec):
        if i == 2:
            box(xs[i], y, w, h, t, l, fill=accent_fill, ec=accent, lw=1.1)
        else:
            box(xs[i], y, w, h, t, l)
    for i in range(5):
        arrow((xs[i] + w + 0.02, y + h / 2), (xs[i + 1] - 0.02, y + h / 2))

    # feedback box
    fx, fy, fw, fh = xs[1], 0.05, xs[5] + w - xs[1], 0.6
    ax.add_patch(FancyBboxPatch((fx, fy), fw, fh, boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc="#ffffff", ec=accent, lw=1.1, ls=(0, (3, 2))))
    ax.text(fx + 0.15, fy + fh / 2, "7 Feedback:", ha="left", va="center", fontsize=7.0,
            fontweight="bold", color=INK)
    ax.text(fx + 1.65, fy + fh / 2, "track value loss  ·  detect drift  ·  recalibrate  ·  retrain",
            ha="left", va="center", fontsize=6.5, color=INK)
    arrow((xs[5] + w / 2, y - 0.04), (xs[5] + w / 2, fy + fh + 0.04))
    for xi in (xs[1], xs[2], xs[3]):
        arrow((xi + w / 2, fy + fh + 0.04), (xi + w / 2, y - 0.04), color=accent)

    # what each evaluation looks at
    def bracket(x0, x1, yb, text, color):
        ax.plot([x0, x0, x1, x1], [yb - 0.12, yb, yb, yb - 0.12], color=color, lw=0.7)
        ax.text((x0 + x1) / 2, yb + 0.07, text, ha="center", va="bottom", fontsize=6.5, color=color)
    bracket(xs[1] + 0.1, xs[1] + w - 0.1, y + h + 0.22, "conventional evaluation: accuracy", INK2)
    bracket(xs[2] + 0.1, xs[5] + w - 0.1, y + h + 0.22, "proposed evaluation: operational value", accent)
    save(fig, "Fig1_FCVC_framework")


# --------------------------------------------------------------------------- Fig. 2
def fig_sweep():
    sw = pd.read_csv(TAB / "T_sweep_levels.csv")
    t_main = pd.read_csv(TAB / "T3_main_8pct.csv")
    summ = json.load(open(C.RESULTS_DIR / "summary.json"))
    rb = summ["references"]["RB_norm_pct"]
    fig, axes = plt.subplots(1, 2, figsize=(12.2 * CM, 4.6 * CM), sharey=True)
    for ax, pol, title in zip(axes, ["DA", "MPC"],
                              ["(a) Day-ahead schedule", "(b) Model predictive control (MPC)"]):
        for fam in C.FAMILIES:
            d = sw[sw.family == fam].sort_values("level")
            ax.errorbar(d.level, d[f"{pol}_norm_pct_mean"], yerr=d[f"{pol}_norm_pct_std"].fillna(0),
                        color=COLORS[fam], marker=MARKERS[fam], ms=4.2, lw=1.4, capsize=1.8,
                        elinewidth=0.7, mec="white", mew=0.5, label=LABELS[fam])
        ax.axhline(rb, color=INK2, lw=0.9, ls=(0, (4, 2)))
        if pol == "DA":
            ax.text(3.2, rb + 0.8, "rule-based, no forecast", fontsize=6.5, color=INK2, va="bottom", ha="left")
        ax.set_title(title, loc="left", color=INK)
        ax.set_xlabel("PV forecast nMAE, daylight hours (%)")
        ax.set_xticks(C.NMAE_LEVELS)
        ax.set_xlim(3, 16.5)
        ax.grid(axis="y")
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Value loss (% of storage benefit)")
    axes[0].set_ylim(bottom=0)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=COLORS[f], marker=MARKERS[f], ms=4.2, lw=1.4, mec="white", mew=0.5) for f in C.FAMILIES]
    l = [LABELS[f] for f in C.FAMILIES]
    axes[1].legend(h, l, loc="upper left", ncol=2, frameon=False, bbox_to_anchor=(0.0, 1.0),
                   handletextpad=0.4, columnspacing=0.8, borderaxespad=0.3, fontsize=6.6)
    fig.subplots_adjust(wspace=0.32)
    save(fig, "Fig2_regret_vs_nMAE")


# --------------------------------------------------------------------------- Fig. 3
def fig_random_and_calibration():
    rr = pd.read_csv(TAB / "E3_random_forecasts.csv")
    cal = pd.read_csv(TAB / "T6b_calibration_curve.csv")
    rc = pd.read_csv(TAB / "T4_rank_correlations.csv")
    rho = rc[(rc.metric == "nMAE_pct") & (rc.policy == "DA")].spearman.iloc[0]
    fig, axes = plt.subplots(1, 2, figsize=(12.2 * CM, 4.6 * CM), gridspec_kw={"width_ratios": [1.15, 1]})
    ax = axes[0]
    # groups: folded to three hues plus a neutral "other" (validated all-pairs palette, slots 1-3)
    groups = [
        ("Other (no clear bias)", (rr.nME_pct.abs() <= 1.0) & (rr.family != "timing"), "#9a9a9a", "o"),
        ("Timing error", rr.family == "timing", "#00b894", "D"),
        ("Over-forecast bias", (rr.nME_pct > 1.0) & (rr.family != "timing"), "#f47230", "^"),
        ("Under-forecast bias", (rr.nME_pct < -1.0) & (rr.family != "timing"), "#257de0", "v"),
    ]
    for lab, m, col, mk in groups:
        d = rr[m]
        ax.scatter(d.nMAE_pct, d.DA_norm_pct, s=13, c=col, marker=mk, edgecolors="white", linewidths=0.4,
                   label=f"{lab} (n={len(d)})", zorder=3)
    ax.set_xlabel("PV forecast nMAE, daylight hours (%)")
    ax.set_ylabel("Value loss (%)")
    ax.set_title("(a) 240 random forecasts, day-ahead", loc="left", color=INK)
    ax.grid(True)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", frameon=False, handletextpad=0.2, borderaxespad=0.2, fontsize=6.2)
    ax.set_xlim(0, 19)
    ax.set_ylim(bottom=0)

    ax = axes[1]
    g = cal.groupby("theta")
    for pol, col, mk, lab in [("DA", "#257de0", "o", "Day-ahead"), ("MPC", "#f47230", "s", "MPC")]:
        mean = g[f"{pol}_norm_pct"].mean()
        lo, hi = g[f"{pol}_norm_pct"].min(), g[f"{pol}_norm_pct"].max()
        ax.fill_between(mean.index, lo, hi, color=col, alpha=0.15, lw=0)
        ax.plot(mean.index, mean.values, color=col, marker=mk, ms=3.8, lw=1.4, mec="white", mew=0.5, label=lab)
        k = mean.idxmin()
        ax.annotate(f"min at θ = {k:.2f}", (k, mean[k]), textcoords="offset points", xytext=(0, -10),
                    ha="center", fontsize=6, color=INK2)
    mae = g.nMAE_pct.mean()
    ax.set_xlabel("Forecast reduction θ")
    ax.set_ylabel("Value loss (%)")
    ax.set_title("(b) Conservative adjustment", loc="left", color=INK)
    ax.axvline(0, color=INK2, lw=0.6, ls=(0, (2, 2)))
    ax.grid(axis="y")
    ax.set_axisbelow(True)
    ax.set_ylim(bottom=0)
    ax.legend(loc="upper right", frameon=False, fontsize=6.4)
    fig.subplots_adjust(wspace=0.3)
    save(fig, "Fig3_rank_reversals_and_calibration")


if __name__ == "__main__":
    fig_fcvc()
    fig_sweep()
    fig_random_and_calibration()

