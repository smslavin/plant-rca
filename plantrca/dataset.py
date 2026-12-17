"""Windows for the experiment, all deterministic from fixed seeds.

* normal year: 2026, one 60-minute window every hour (8,760). The twin is fit on it;
  every fourth week is held out to calibrate thresholds.
* test set: 2027, a balanced 15 windows per state (105, the size of PRONTO's test set),
  at random times, so season, time of day and setpoint vary. Fault severity is uniform
  on [0.05, 0.5], so mild faults sit near the edge of normal noise.
* dev set: 5 per state from another seed, for tuning prompts and rules.
* labeled pool: a separate 2027 draw, 60 windows per state, used only by the
  supervised baseline's k-shot sweep.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from plantrca.station import STATES, WINDOW, Fault, setpoint_for, simulate
from plantrca.twin import Twin

DATA = Path(__file__).resolve().parent.parent / "data"
YEAR = 365 * 1440


@dataclass
class Case:
    id: str
    state: str
    severity: float
    start_minute: int
    setpoint: float
    window: np.ndarray


def normal_year(seed: int = 1) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    path = DATA / f"normal_year_{seed}.npz"
    if path.exists():
        z = np.load(path)
        return z["w"], z["sp"], z["calib"]
    rng = np.random.default_rng(seed)
    starts = np.arange(0, YEAR, 60)
    w = np.stack([simulate(int(s), rng) for s in starts])
    sp = np.array([setpoint_for(int(s)) for s in starts])
    calib = (starts // (7 * 1440)) % 4 == 3
    DATA.mkdir(exist_ok=True)
    np.savez_compressed(path, w=w, sp=sp, calib=calib)
    return w, sp, calib


def twin(seed: int = 1) -> Twin:
    w, sp, calib = normal_year(seed)
    return Twin.fit(w, sp, calib)


SEVERITY = (0.05, 0.5)  # lowered from (0.25, 1.0) on 2026-12-16: at that range every condition scored 7/7 on dev


def draw_cases(per_state: int, seed: int, prefix: str, sev_range=SEVERITY) -> list[Case]:
    rng = np.random.default_rng(seed)
    cases = []
    for state in STATES:
        for k in range(per_state):
            start = YEAR + int(rng.integers(0, YEAR - WINDOW))
            sev = 0.0 if state == "normal" else float(rng.uniform(*sev_range))
            w = simulate(start, rng, Fault(state, sev))
            cases.append(Case(f"{prefix}-{state}-{k:02d}", state, sev, start, setpoint_for(start), w))
    return cases


def test_set() -> list[Case]:
    return draw_cases(15, seed=2027, prefix="T")


def dev_set() -> list[Case]:
    """For tuning prompts and rules. Never tune on test_set()."""
    return draw_cases(5, seed=2028, prefix="D")


def fresh_set() -> list[Case]:
    """A second test set, drawn after the error-guided fixes, to check them on unseen windows.
    Same size and severity range as test_set(); its windows were not looked at before the runs."""
    return draw_cases(15, seed=2029, prefix="F")


def labeled_pool() -> list[Case]:
    return draw_cases(60, seed=4242, prefix="L")
