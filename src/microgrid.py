"""PV-battery-grid microgrid: LP scheduling model and operating policies.

Decision variables per hour t of a horizon of length H (all >= 0):
    pc_t  battery charging power [kW]          pd_t  battery discharging power [kW]
    gp_t  grid import [kW]                     gm_t  grid export [kW]
    e_t   stored energy at the end of hour t [kWh]

    min  sum_t [ pi_buy_t * gp_t - pi_sell_t * gm_t + c_deg * (pc_t + pd_t) ] * dt          (1)
    s.t. gp_t - gm_t - pc_t + pd_t = L_t - PV_t                       (power balance)        (2)
         e_t = e_{t-1} + (eta_c * pc_t - pd_t / eta_d) * dt            (storage dynamics)     (3)
         e_min <= e_t <= e_max,  0 <= pc_t <= Pc_max,  0 <= pd_t <= Pd_max                   (4)
         e_{H-1} >= e_init                                             (terminal energy)     (5)

Policies (one day = one episode, e(0) = e_init):
    PI   perfect information: (1)-(5) solved with the actual PV.
    DA   day-ahead open loop: (1)-(5) solved once with the forecast; battery set-points executed
         as planned; the grid absorbs every deviation.
    MPC  shrinking-horizon MPC: at each hour t the current hour's net load is measured, hours
         t+1..23 use the day-ahead forecast; only the first set-point is applied.
    RB   rule-based self-consumption, no forecast: charge from PV surplus, discharge to cover
         deficit. Its end-of-day energy difference is settled at the off-peak refill cost.
    NB   no battery.
Realised cost always uses the actual PV and load.
"""
from functools import lru_cache

import numpy as np
import scipy.sparse as sp
from scipy.optimize import linprog

from config import DT_H


@lru_cache(maxsize=None)
def _a_eq(H, eta_c, eta_d):
    I = sp.identity(H, format="csr")
    Z = sp.csr_matrix((H, H))
    # balance rows: -pc + pd + gp - gm = net load
    bal = sp.hstack([-I, I, I, -I, Z])
    # storage rows: -eta_c*dt*pc + dt/eta_d*pd + e_t - e_{t-1} = (e_init on row 0)
    D = sp.identity(H, format="csr") - sp.eye(H, k=-1, format="csr")
    sto = sp.hstack([-eta_c * DT_H * I, (DT_H / eta_d) * I, Z, Z, D])
    return sp.vstack([bal, sto]).tocsc()


def solve_lp(net, buy, sell, e_start, bat):
    """Solve (1)-(5) on a horizon of len(net) hours. Returns (pc, pd, e)."""
    H = len(net)
    if np.any(sell > buy + 1e-12):
        raise ValueError("export price above import price: LP would be unbounded (no grid limits)")
    A = _a_eq(H, bat.eta_ch, bat.eta_dis)
    b = np.concatenate([net, np.zeros(H)])
    b[H] = e_start
    deg = np.full(H, bat.deg_cost * DT_H)
    c = np.concatenate([deg, deg, buy * DT_H, -sell * DT_H, np.zeros(H)])
    lb = np.zeros(5 * H)
    ub = np.concatenate([np.full(H, bat.p_ch_max_kw), np.full(H, bat.p_dis_max_kw),
                         np.full(H, np.inf), np.full(H, np.inf), np.full(H, bat.e_max)])
    lb[4 * H:] = bat.e_min
    lb[5 * H - 1] = max(bat.e_min, bat.e_init)        # terminal constraint (5)
    res = linprog(c, A_eq=A, b_eq=b, bounds=np.column_stack([lb, ub]), method="highs")
    if res.status != 0:
        raise RuntimeError(f"LP failed: {res.message}")
    x = res.x
    return x[:H], x[H:2 * H], x[4 * H:]


def realised_cost(pc, pd, net_actual, buy, sell, bat):
    g = net_actual + pc - pd
    return float((buy * np.maximum(g, 0) - sell * np.maximum(-g, 0)
                  + bat.deg_cost * (pc + pd)).sum() * DT_H)


def perfect_information(pv, load, buy, sell, bat):
    pc, pd, _ = solve_lp(load - pv, buy, sell, bat.e_init, bat)
    return realised_cost(pc, pd, load - pv, buy, sell, bat)


def day_ahead(pv, load, fc, buy, sell, bat):
    pc, pd, _ = solve_lp(load - fc, buy, sell, bat.e_init, bat)
    return realised_cost(pc, pd, load - pv, buy, sell, bat)


def mpc(pv, load, fc, buy, sell, bat):
    e = bat.e_init
    pc_all, pd_all = np.zeros(24), np.zeros(24)
    net_act = load - pv
    for t in range(24):
        net = load[t:] - fc[t:]
        net[0] = net_act[t]                       # current hour is measured
        pc, pd, ee = solve_lp(net, buy[t:], sell[t:], e, bat)
        pc_all[t], pd_all[t] = pc[0], pd[0]
        e = ee[0]
    return realised_cost(pc_all, pd_all, net_act, buy, sell, bat)


def rule_based(pv, load, buy, sell, bat):
    e = bat.e_init
    pc, pd = np.zeros(24), np.zeros(24)
    for t in range(24):
        s = pv[t] - load[t]
        if s > 0:
            pc[t] = min(s, bat.p_ch_max_kw, (bat.e_max - e) / (bat.eta_ch * DT_H))
            e += bat.eta_ch * pc[t] * DT_H
        else:
            pd[t] = min(-s, bat.p_dis_max_kw, (e - bat.e_min) * bat.eta_dis / DT_H)
            e -= pd[t] / bat.eta_dis * DT_H
    cost = realised_cost(pc, pd, load - pv, buy, sell, bat)
    refill = buy.min() / bat.eta_ch + bat.deg_cost      # cost of 1 kWh of stored energy
    return cost + refill * (bat.e_init - e)


def no_battery(pv, load, buy, sell):
    g = load - pv
    return float((buy * np.maximum(g, 0) - sell * np.maximum(-g, 0)).sum() * DT_H)
