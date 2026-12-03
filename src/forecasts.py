"""Synthetic PV forecasts with controlled error structure and matched accuracy.

Every family defines a perturbation pattern u (days x 24) or, for the timing family, a shift.
A single magnitude parameter k is found by bisection so that the daylight nMAE of the clipped
forecast equals the target exactly (to 1e-6 percentage points). Forecasts are clipped to
[0, rated power] and set to zero at night (sun below the horizon).

Families
  white  : u = cs * z,            z ~ iid N(0,1)                 unbiased, no autocorrelation
  ar1    : u = cs * x,            x ~ AR(1), phi = 0.9, per day  unbiased, persistent within a day
  daily  : u = cs * delta_d,      delta_d ~ N(0,1) per day       unbiased, whole-day level error
  over   : u = +pv                (forecast = (1 + k) pv)        systematic over-forecast
  under  : u = -pv                (forecast = (1 - k) pv)        systematic under-forecast
  timing : forecast_d(t) = pv_d(t - s_d * k), s_d = +/-1        whole profile shifted by k hours
  mix    : random convex mixture of white/ar1/daily plus a signed bias term (used in E3 only)
cs is a clear-sky proxy (upper envelope of PV at the same hour over +/- 7 days).
"""
import numpy as np

from config import AR1_PHI


def nmae(fc, pv, daylight, cap):
    return 100.0 * np.abs(fc - pv)[daylight].mean() / cap


def _ar1(rng, n_days, phi=AR1_PHI):
    x = np.zeros((n_days, 24))
    x[:, 0] = rng.normal(size=n_days)
    s = np.sqrt(1 - phi ** 2)
    for h in range(1, 24):
        x[:, h] = phi * x[:, h - 1] + s * rng.normal(size=n_days)
    return x


def _pattern(family, rng, pv, cs, mix_weights=None, mix_sign=1.0):
    n = pv.shape[0]
    if family == "white":
        return cs * rng.normal(size=pv.shape)
    if family == "ar1":
        return cs * _ar1(rng, n)
    if family == "daily":
        return cs * rng.normal(size=(n, 1))
    if family == "over":
        return pv.copy()
    if family == "under":
        return -pv
    if family == "mix":
        w = mix_weights
        return (cs * (w[0] * rng.normal(size=pv.shape) + w[1] * _ar1(rng, n)
                      + w[2] * rng.normal(size=(n, 1))) + w[3] * mix_sign * pv)
    raise ValueError(family)


def _shift(pv, k, signs):
    hours = np.arange(24, dtype=float)
    out = np.empty_like(pv)
    for d in range(pv.shape[0]):
        out[d] = np.interp(hours - signs[d] * k, hours, pv[d], left=0.0, right=0.0)
    return out


def make_forecast(family, target_nmae, seed, inputs, mix_weights=None, mix_sign=1.0):
    """Return (forecast, magnitude k). Forecast has daylight nMAE == target_nmae."""
    pv, cs, daylight, cap = inputs["pv"], inputs["cs"], inputs["daylight"], inputs["pv_cap"]
    rng = np.random.default_rng(seed)

    if family == "timing":
        signs = rng.choice([-1.0, 1.0], size=pv.shape[0])

        def build(k):
            return np.where(daylight, np.clip(_shift(pv, k, signs), 0.0, cap), 0.0)
        hi = 6.0
    else:
        u = _pattern(family, rng, pv, cs, mix_weights, mix_sign)

        def build(k):
            return np.where(daylight, np.clip(pv + k * u, 0.0, cap), 0.0)
        hi = 1.0
        while nmae(build(hi), pv, daylight, cap) < target_nmae:
            hi *= 2.0
            if hi > 1e3:
                raise RuntimeError(f"target nMAE {target_nmae} unreachable for {family}")

    lo = 0.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if nmae(build(mid), pv, daylight, cap) < target_nmae:
            lo = mid
        else:
            hi = mid
    k = 0.5 * (lo + hi)
    fc = build(k)
    if abs(nmae(fc, pv, daylight, cap) - target_nmae) > 1e-6:
        raise RuntimeError(f"nMAE matching failed for {family} at {target_nmae}")
    return fc, k


def error_metrics(fc, inputs, buy_price):
    """Statistical and decision-oriented error metrics, all computed on daylight hours."""
    pv, daylight, cap = inputs["pv"], inputs["daylight"], inputs["pv_cap"]
    e = fc - pv
    ed = e[daylight]
    w = np.broadcast_to(buy_price, pv.shape)[daylight]
    daily_sum = e.sum(axis=1)                      # kWh per day (dt = 1 h)
    return {
        "nMAE_pct": 100 * np.abs(ed).mean() / cap,
        "nRMSE_pct": 100 * np.sqrt((ed ** 2).mean()) / cap,
        "nME_pct": 100 * ed.mean() / cap,
        "price_wMAE_pct": 100 * (w * np.abs(ed)).sum() / w.sum() / cap,
        "daily_energy_err_kwh": np.abs(daily_sum).mean(),
        "over_share": float((ed > 0).mean()),
    }
