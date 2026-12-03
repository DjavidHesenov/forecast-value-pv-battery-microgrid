"""Central configuration of the case study.

Every number used by the experiments is defined here, so that Table 2 of the paper
can be checked line by line against this file.
"""
from dataclasses import dataclass, asdict, replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_PVGIS = DATA_DIR / "raw" / "pvgis_baku_2020_PVGIS-SARAH3.json"
RESULTS_DIR = ROOT / "results"
FIG_DIR = ROOT / "figures"

UTC_OFFSET_H = 4          # Azerbaijan time (AZT), no daylight saving since 2016
PV_RATED_KW = 100.0       # DC peak power used in the PVGIS request
LOAD_MEAN_KW = 20.0       # annual mean of the synthetic community load
LOAD_SEED = 2020
DT_H = 1.0                # time step [h]


@dataclass(frozen=True)
class Battery:
    capacity_kwh: float = 150.0
    p_ch_max_kw: float = 50.0
    p_dis_max_kw: float = 50.0
    eta_ch: float = 0.95
    eta_dis: float = 0.95
    soc_min: float = 0.10
    soc_max: float = 0.90
    soc_init: float = 0.50
    deg_cost: float = 0.015   # c.u. per kWh of charge and of discharge throughput

    @property
    def e_min(self):
        return self.soc_min * self.capacity_kwh

    @property
    def e_max(self):
        return self.soc_max * self.capacity_kwh

    @property
    def e_init(self):
        return self.soc_init * self.capacity_kwh


@dataclass(frozen=True)
class Tariff:
    name: str = "TOU"
    offpeak: float = 0.08     # 23:00-07:00
    midpeak: float = 0.14     # 07:00-17:00
    peak: float = 0.26        # 17:00-23:00
    feed_in: float = 0.05     # flat export price

    def buy(self):
        p = np.full(24, self.midpeak)
        p[0:7] = self.offpeak
        p[23] = self.offpeak
        p[17:23] = self.peak
        return p

    def sell(self):
        return np.full(24, self.feed_in)


@dataclass(frozen=True)
class Scenario:
    """Operational context: tariff + battery."""
    name: str = "base"
    tariff: Tariff = Tariff()
    battery: Battery = Battery()

    def as_dict(self):
        return asdict(self)


BASE = Scenario()

# Tariffs with (almost) the same 24-h average buy price (0.15 c.u./kWh).
TARIFF_FLAT = Tariff(name="flat", offpeak=0.15, midpeak=0.15, peak=0.15)
TARIFF_HIGH = Tariff(name="TOU-high", offpeak=0.05, midpeak=0.13, peak=0.32)


def battery_sized(capacity_kwh):
    return Battery(capacity_kwh=capacity_kwh,
                   p_ch_max_kw=capacity_kwh / 3.0,
                   p_dis_max_kw=capacity_kwh / 3.0)


SENSITIVITY = {
    "tariff=flat": replace(BASE, name="tariff=flat", tariff=TARIFF_FLAT),
    "tariff=TOU-high": replace(BASE, name="tariff=TOU-high", tariff=TARIFF_HIGH),
    "battery=75kWh": replace(BASE, name="battery=75kWh", battery=battery_sized(75.0)),
    "battery=300kWh": replace(BASE, name="battery=300kWh", battery=battery_sized(300.0)),
    "feedin=0.00": replace(BASE, name="feedin=0.00", tariff=replace(Tariff(), feed_in=0.0)),
    "feedin=0.08": replace(BASE, name="feedin=0.08", tariff=replace(Tariff(), feed_in=0.08)),
}

FAMILIES = ["white", "ar1", "daily", "over", "under", "timing"]
DETERMINISTIC = {"over", "under"}          # no random component -> one seed
NMAE_LEVELS = [4.0, 8.0, 12.0, 16.0]        # daylight nMAE, % of rated PV power
MAIN_LEVEL = 8.0
SEEDS = [1, 2, 3]
AR1_PHI = 0.9
N_RANDOM_FORECASTS = 240
CALIB_THETAS = [round(x, 2) for x in np.arange(-0.15, 0.2501, 0.05)]
N_BOOT = 2000
BOOT_BLOCK_DAYS = 7          # moving-block bootstrap: resample whole weeks (weather persistence)
SPLIT_DAY = 182              # chronological validation: tune on days 0-181 (Jan-Jun), test on 182-365 (Jul-Dec)
