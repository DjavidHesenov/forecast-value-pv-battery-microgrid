"""Input data: PVGIS PV series for Baku and a synthetic community load.

PV   : PVGIS-SARAH3 hourly output (UTC) shifted to local time (UTC+4). The last four UTC hours
       of 31 Dec 2020 are wrapped to 00:00-03:59 local time of 1 Jan; these are night hours with
       zero PV, so the wrap has no effect on PV energy.
Load : synthetic. Deterministic daily shapes (weekday/weekend), a mild winter factor, a cooling
       term driven by the PVGIS 2-m air temperature, and multiplicative AR(1) noise. The result is
       rescaled to an annual mean of LOAD_MEAN_KW.
"""
import datetime as dt
import json

import numpy as np

from config import (RAW_PVGIS, UTC_OFFSET_H, LOAD_MEAN_KW, LOAD_SEED, PV_RATED_KW)

WEEKDAY_SHAPE = np.array([0.62, 0.56, 0.53, 0.52, 0.53, 0.60, 0.78, 0.98, 1.05, 1.02, 1.00, 1.00,
                          1.02, 1.00, 0.97, 0.97, 1.03, 1.18, 1.38, 1.52, 1.55, 1.45, 1.15, 0.85])
WEEKEND_SHAPE = np.array([0.68, 0.60, 0.56, 0.54, 0.54, 0.56, 0.62, 0.75, 0.92, 1.05, 1.10, 1.10,
                          1.10, 1.07, 1.02, 1.00, 1.05, 1.18, 1.35, 1.48, 1.50, 1.40, 1.15, 0.88])
COOLING_KW_PER_K = 1.2      # before rescaling
COOLING_BASE_C = 24.0


def load_pvgis():
    with open(RAW_PVGIS) as fh:
        raw = json.load(fh)
    hourly = raw["outputs"]["hourly"]
    p_kw = np.array([h["P"] for h in hourly]) / 1000.0
    sun = np.array([h["H_sun"] for h in hourly])
    temp = np.array([h["T2m"] for h in hourly])
    # UTC -> local time: value at UTC hour k belongs to local hour k + 4
    p_kw, sun, temp = (np.roll(x, UTC_OFFSET_H) for x in (p_kw, sun, temp))
    n_days = len(p_kw) // 24
    shape = (n_days, 24)
    return p_kw.reshape(shape), sun.reshape(shape) > 0.0, temp.reshape(shape), raw["inputs"]


def synthetic_load(temp_c, year=2020):
    n_days = temp_c.shape[0]
    rng = np.random.default_rng(LOAD_SEED)
    first = dt.date(year, 1, 1)
    load = np.zeros((n_days, 24))
    doy = np.arange(n_days)
    winter = 1.0 + 0.10 * np.cos(2 * np.pi * (doy - 15) / n_days)
    for d in range(n_days):
        weekday = (first + dt.timedelta(days=int(d))).weekday()
        shape = WEEKEND_SHAPE if weekday >= 5 else WEEKDAY_SHAPE
        load[d] = shape / shape.mean() * winter[d]
    occupancy = np.clip(WEEKDAY_SHAPE / WEEKDAY_SHAPE.max(), 0.4, 1.0)
    cooling = COOLING_KW_PER_K * np.maximum(0.0, temp_c - COOLING_BASE_C) * occupancy / LOAD_MEAN_KW
    load = load + cooling
    # multiplicative AR(1) noise, phi = 0.8, stationary std = 0.06
    eps = rng.normal(0.0, 0.06 * np.sqrt(1 - 0.8 ** 2), size=load.size)
    noise = np.zeros(load.size)
    noise[0] = rng.normal(0.0, 0.06)
    for k in range(1, load.size):
        noise[k] = 0.8 * noise[k - 1] + eps[k]
    load = load * (1.0 + noise.reshape(load.shape))
    load = np.maximum(load, 0.05)
    return load / load.mean() * LOAD_MEAN_KW


def clear_sky_proxy(pv, half_window=7):
    """Upper envelope of PV at each hour over +/- half_window days (clear-sky proxy)."""
    n = pv.shape[0]
    cs = np.zeros_like(pv)
    for d in range(n):
        lo, hi = max(0, d - half_window), min(n, d + half_window + 1)
        cs[d] = pv[lo:hi].max(axis=0)
    return cs


def get_inputs():
    pv, daylight, temp, meta = load_pvgis()
    load = synthetic_load(temp)
    cs = clear_sky_proxy(pv)
    return {"pv": pv, "daylight": daylight, "temp": temp, "load": load, "cs": cs,
            "pv_cap": PV_RATED_KW, "meta": meta}


if __name__ == "__main__":
    x = get_inputs()
    print("days", x["pv"].shape[0])
    print("PV energy  [MWh]", x["pv"].sum() / 1e3)
    print("Load energy[MWh]", x["load"].sum() / 1e3)
    net = x["load"] - x["pv"]
    print("surplus energy [MWh]", np.maximum(-net, 0).sum() / 1e3)
    print("deficit energy [MWh]", np.maximum(net, 0).sum() / 1e3)
    print("daylight hours", x["daylight"].sum())
    print("load min/max", x["load"].min(), x["load"].max())
    print("mean PV profile", np.round(x["pv"].mean(0), 1))
    print("mean load profile", np.round(x["load"].mean(0), 1))
