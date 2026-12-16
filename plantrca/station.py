"""The PT-101 booster station as a one-sample-a-minute simulator, with six injectable faults.

Same tags as plant-debate's hard scenario. P-101 is a fixed-speed centrifugal pump;
flow controller FIC-101 holds discharge flow at its setpoint by moving FCV-101,
which sits downstream of PT-101 and upstream of the header transmitter PT-102.
Manual isolation valve XV-101 sits between PT-101 and FCV-101 and is normally
fully open.

The operating regime is the FIC-101 setpoint: 1200 gpm, dropped to 1100 gpm from
April through September (plant-memory's history).

Physics, kept simple on purpose so every fault signature can be traced:
  pump head      H = H0 - KH*Q^2 (ft), 0.433 psi per ft
  suction        PT-100 = supply - strainer loss, loss = 2 psi * (Q/1200)^2
  header         PT-102 = 60 + 0.433*LT-200 + 4.7*(Q/1200)^2
  FCV-101        equal-percentage trim: Q = CV * R^(x-1) * sqrt(dP)
  motor current  JT-101 = 8 + 0.727 * shaft hp, shaft hp = Q*H/3960/eta(Q)

Nothing in this file is shown to the agent. The agent sees tag data and tool output only.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

TAGS = ("PT-100", "PT-101", "PT-102", "FT-101", "FCV-101", "JT-101", "VT-101", "LT-200", "TT-AMB")
IDX = {t: i for i, t in enumerate(TAGS)}
UNITS = {
    "PT-100": "psi",
    "PT-101": "psi",
    "PT-102": "psi",
    "FT-101": "gpm",
    "FCV-101": "%",
    "JT-101": "A",
    "VT-101": "mm/s",
    "LT-200": "ft",
    "TT-AMB": "degC",
}

STATES = (
    "normal",
    "pt101_drift",
    "impeller_wear",
    "cavitation",
    "clogged_strainer",
    "xv101_throttled",
    "motor_bearing_fault",
)

WINDOW = 60  # minutes, one sample a minute (PRONTO used 60 samples too)
G = 0.433  # psi per ft of water
H0 = 180.0
KH = 34.5 / 1200**2  # 145.5 ft at 1200 gpm
CV = 1291.0
RANGEABILITY = 30.0


def setpoint_for(minute: int) -> float:
    """FIC-101 setpoint: 1100 gpm from April through September, else 1200 (plant-memory)."""
    doy = (minute // 1440) % 365
    return 1100.0 if 90 <= doy < 273 else 1200.0


def head_ft(q, h0=H0):
    return h0 - KH * q**2


def efficiency(q):
    return 0.80 - 0.5 * ((q - 1250.0) / 1250.0) ** 2


def motor_current(q, head, eta):
    return 8.0 + 0.727 * (q * head / 3960.0) / eta


def fcv_position(q, dp):
    """Percent open needed to pass q at valve differential dp (equal-percentage trim)."""
    dp = np.maximum(dp, 0.5)
    x = 1.0 + np.log(q / (CV * np.sqrt(dp))) / math.log(RANGEABILITY)
    return 100.0 * np.clip(x, 0.0, 1.0)


def _ar1(rng, n, phi, sigma):
    """AR(1) noise started from its stationary distribution, so independent windows look continuous."""
    out = np.empty(n)
    out[0] = rng.normal(0, sigma)
    innov = sigma * math.sqrt(1 - phi**2)
    for i in range(1, n):
        out[i] = phi * out[i - 1] + rng.normal(0, innov)
    return out


def _cloud(day: int) -> float:
    """Per-day sunshine on rack R-3, 0.2 (overcast) to 1 (clear), the same for every window of a day."""
    return float(np.random.default_rng(10_000 + day).uniform(0.2, 1.0))


@dataclass(frozen=True)
class Fault:
    state: str = "normal"
    severity: float = 0.0  # 0..1


def simulate(start_minute: int, rng: np.random.Generator, fault: Fault = Fault(), n: int = WINDOW, sp: float | None = None) -> np.ndarray:
    """One window, shape (n, len(TAGS)). start_minute counts from 2026-01-01 00:00."""
    s = fault.severity if fault.state != "normal" else 0.0
    t = start_minute + np.arange(n)
    day = t // 1440
    hour = (t % 1440) / 60.0
    doy = day % 365
    sp = setpoint_for(start_minute) if sp is None else sp

    # Environment
    solar = np.array([_cloud(int(d)) for d in day]) * np.maximum(0.0, np.sin(np.pi * (hour - 8.0) / 9.0))
    tt = 12.0 + 9.0 * np.sin(2 * np.pi * (doy - 110) / 365) + 5.0 * np.sin(2 * np.pi * (hour - 9.0) / 24) + 10.0 * solar
    tt = tt + _ar1(rng, n, 0.95, 0.2)
    level = 12.0 + 3.0 * np.sin(2 * np.pi * (t / 1440.0 - 0.3)) + np.random.default_rng(20_000 + int(day[0])).normal(0, 0.8)
    level = level + _ar1(rng, n, 0.99, 0.05)

    # Flow held at setpoint by FIC-101
    q_noise = 4.0 * (1 + 3 * s) if fault.state == "cavitation" else 4.0
    q = sp + _ar1(rng, n, 0.9, q_noise)

    # Suction side
    supply = 24.0 + 0.4 * np.sin(2 * np.pi * hour / 24) + _ar1(rng, n, 0.98, 0.25)
    k_strainer = 1.0
    if fault.state == "cavitation":
        supply = supply - (3.0 + 5.0 * s)
    if fault.state == "clogged_strainer":
        k_strainer = 1.0 + 3.0 * s
    pt100 = supply - 2.0 * k_strainer * (q / 1200.0) ** 2

    # Pump
    h0 = H0 * (1 - 0.10 * s) if fault.state == "impeller_wear" else H0
    eta = efficiency(q) - (0.06 * s if fault.state == "impeller_wear" else 0.0)
    head = head_ft(q, h0)
    if fault.state == "cavitation":
        bursts = (rng.random(n) < 0.3 * s) * np.abs(rng.normal(0, 3.0 * s, n))
        head = head - (2.0 * s + bursts) / G
        q = q - 15.0 * bursts
    pt101_true = pt100 + G * head

    # Discharge path: XV-101, FCV-101, header
    pt102 = 60.0 + G * level + 4.7 * (q / 1200.0) ** 2
    xv_loss = 8.0 * s * (q / 1200.0) ** 2 if fault.state == "xv101_throttled" else 0.0
    fcv = fcv_position(q, pt101_true - pt102 - xv_loss)

    # Motor and vibration
    jt = motor_current(q, head, eta)
    vt = 2.1 + 0.3 * ((q - 1250.0) / 400.0) ** 2 + _ar1(rng, n, 0.7, 0.08)
    if fault.state == "impeller_wear":
        vt = vt + 0.4 * s
    if fault.state == "cavitation":
        vt = vt + 2.5 * s + rng.normal(0, 0.5 * s, n) + 0.6 * bursts
        jt = jt + rng.normal(0, 0.8 * s, n)
    if fault.state == "motor_bearing_fault":
        jt = jt + 3.0 * s + rng.normal(0, 0.4 * s, n)
        vt = vt + 2.5 * s + rng.normal(0, 0.3 * s, n)

    # Transmitters
    pt101 = pt101_true + rng.normal(0, 0.3, n)
    if fault.state == "pt101_drift":
        # Drift that grows with rack temperature, as in plant-debate's ground truth
        pt101 = pt101 - s * (3.0 + 0.5 * np.maximum(0.0, tt - 15.0))

    out = np.empty((n, len(TAGS)))
    out[:, IDX["PT-100"]] = pt100 + rng.normal(0, 0.15, n)
    out[:, IDX["PT-101"]] = pt101
    out[:, IDX["PT-102"]] = pt102 + rng.normal(0, 0.3, n)
    out[:, IDX["FT-101"]] = q + rng.normal(0, 3.0, n)
    out[:, IDX["FCV-101"]] = fcv + rng.normal(0, 0.3, n)
    out[:, IDX["JT-101"]] = jt + rng.normal(0, 0.3, n)
    out[:, IDX["VT-101"]] = vt
    out[:, IDX["LT-200"]] = level + rng.normal(0, 0.02, n)
    out[:, IDX["TT-AMB"]] = tt
    return out
