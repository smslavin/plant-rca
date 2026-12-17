"""The real-data check: the stats agent on PRONTO, the dataset AgentRCA reports 90.8% top-1 on.

PRONTO (Stief et al., Cranfield multiphase flow facility, CC BY 4.0) mixes air and water,
sends the mixture up a riser and separates it again. Process data are logged at 1 Hz on
three test days with four seeded faults. The recordings are the merged, labeled CSVs
redistributed with the AgentRCA code (data/PRONTO/Testday{2,3,4}_merged.csv there);
put them in data/pronto/.

What follows the paper, so the numbers can be compared:
* the steady-state segments (SEGMENTS), the 11 signals, 60 s windows without overlap,
  operating regimes keyed on the air and water inlet flows, regime matching within
  5 Sm3/h air and 0.1 kg/s water, and a test set of 20% of the normal windows in each
  regime plus the same number of windows of each fault;
* the statistical tools (setpoints, statistics, correlations, temporal), computed
  against normal training windows at matching setpoints.

What is independent of the paper: all code, the random splits (own seed, so the
windows differ from the paper's though the pool is the same), and the facility and
state descriptions in the prompt, written from the dataset's technical report.
There is no autoencoder (the paper's ablation: 90.8 -> 89.5 without it) and no
physics tool: PRONTO has no simple first-principles model at 1 Hz.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from plantrca import llm
from plantrca.agent import Result, run_loop
from plantrca.prompt import _COMMON_GUIDANCE, GUIDE_SEVERITY
from plantrca.tools import TOP, _tool, _z_tag
from plantrca.twin import _corr, temporal_features

DATA = Path(__file__).resolve().parent.parent / "data" / "pronto"
WINDOW = 60  # seconds at 1 Hz
STRIDE = 60  # no overlap, as in the paper's evaluation
AIR_TOL, WATER_TOL = 5.0, 0.1  # regime matching, as in the paper
TEST_FRACTION = 0.2

# (tag, CSV column, unit, description). Tags are the facility's DeltaV tags (technical report, Table 2).
SIGNALS = (
    ("FT-AIR", "AirIn", "Sm3/h", "inlet air flow (FT305/FT302 combined), a setpoint"),
    ("FT-WATER", "WaterIn", "kg/s", "inlet water flow (FT102/FT104 combined), a setpoint"),
    ("PT312", "Air.P", "barg", "air delivery pressure"),
    ("PT417", "Mixture.zone.P", "barg", "pressure in the mixing zone"),
    ("PT408", "riser.outlet.P", "barg", "pressure at the riser top"),
    ("PT403", "P.topsep", "barg", "pressure in the top separator"),
    ("PT501", "P_3phase", "barg", "pressure in the three-phase separator"),
    ("FT404", "FR.topsep.gas", "m3/h", "top separator gas outlet flow"),
    ("FT406", "FR.topsep.liquid", "kg/s", "top separator liquid outlet flow"),
    ("PIC501", "Air.Valve", "%", "three-phase separator air outlet valve, actuated by the separator pressure controller"),
    ("LI502", "Water.level", "%", "three-phase separator water level"),
)
TAGS = tuple(s[0] for s in SIGNALS)
UNITS = {s[0]: s[2] for s in SIGNALS}
AIR, WATER = TAGS.index("FT-AIR"), TAGS.index("FT-WATER")

STATES = ("normal", "air_blockage", "air_leakage", "diverted_flow", "slugging")
LABELS = {"Normal": "normal", "Air blockage": "air_blockage", "Air leakage": "air_leakage", "Diverted flow": "diverted_flow", "Slugging": "slugging"}

# Steady-state segments (first and last second, inclusive) per test day, taken from the
# AgentRCA reference code (github.com/AmauryWEI/agentrca, agentic_rca/data/pronto.py) as
# data annotations, so the window pool matches the paper's. Outside them the facility is
# settling after a setpoint change, or the fault valve has not yet changed anything.
SEGMENTS = {
    2: [(0, 360), (2500, 3850), (6500, 8650), (9300, 9600), (9700, 12500)],
    3: [(0, 900), (1630, 3700), (4400, 5350), (5850, 7900), (8550, 9250), (10900, 16550), (16923, 17103), (17750, 20460)],
    4: [(0, 900), (1150, 1420), (1650, 1800), (2000, 2300), (2500, 2850), (3200, 3500), (3800, 4350), (4700, 5450),
        (5800, 6750), (7000, 7270), (7550, 7900), (8050, 8350), (8650, 8950), (9180, 9470), (9650, 9950),
        (10200, 10650), (10900, 11200), (11400, 11650)],
}


@dataclass
class Case:
    id: str
    state: str
    window: np.ndarray  # (WINDOW, len(TAGS))
    severity: float = 0.0  # unknown on real data; kept for Result

    @property
    def air(self) -> float:
        return float(self.window[:, AIR].mean())

    @property
    def water(self) -> float:
        return float(self.window[:, WATER].mean())


def _regime(air: float, water: float) -> tuple[float, float]:
    return round(air, -1), round(water, 1)


def load_windows(data: Path = DATA) -> list[Case]:
    cases = []
    for day, segs in SEGMENTS.items():
        path = data / f"Testday{day}_merged.csv"
        if not path.exists():
            raise FileNotFoundError(f"{path}: download the PRONTO CSVs into {data} (see the module docstring).")
        rows = list(csv.DictReader(path.open()))
        steady = np.zeros(len(rows), bool)
        for a, b in segs:
            steady[a : b + 1] = True
        x = np.array([[float(r[col]) if r[col] not in ("", "NA") else np.nan for _, col, _, _ in SIGNALS] for r in rows])
        labels = [r["Fault"] for r in rows]
        i = 0
        while i < len(rows):  # blocks of constant (steady, label)
            j = i
            while j < len(rows) and steady[j] == steady[i] and labels[j] == labels[i]:
                j += 1
            if steady[i]:
                for s in range(i, j - WINDOW + 1, STRIDE):
                    w = x[s : s + WINDOW]
                    if not np.isnan(w).any():
                        cases.append(Case(f"P{day}-{s:05d}", LABELS[labels[i]], w))
            i = j
    return cases


def split(cases: list[Case], seed: int = 2027) -> tuple[list[Case], list[Case]]:
    """(normal training windows for the reference, balanced test set)."""
    rng = np.random.default_rng(seed)
    by_regime = defaultdict(list)
    for c in cases:
        if c.state == "normal":
            by_regime[_regime(c.air, c.water)].append(c)
    train, test = [], []
    for key in sorted(by_regime):
        grp = by_regime[key]
        order = rng.permutation(len(grp))
        k = int(len(grp) * TEST_FRACTION)
        test += [grp[i] for i in order[:k]]
        train += [grp[i] for i in order[k:]]
    n = len(test)
    for state in STATES[1:]:
        pool = [c for c in cases if c.state == state]
        pick = rng.choice(len(pool), size=min(n, len(pool)), replace=False)
        test += [pool[i] for i in sorted(pick)]
    return train, test


@dataclass
class Ref:
    n: int
    air: float
    water: float
    mean_mu: np.ndarray
    mean_sd: np.ndarray
    std_mu: np.ndarray
    std_sd: np.ndarray
    corr: np.ndarray
    corr_q99: np.ndarray  # per (i, j)
    temp_med: np.ndarray
    temp_iqr: np.ndarray


class Reference:
    """Normal behavior at the window's setpoints, from the normal training windows within tolerance."""

    def __init__(self, normal: list[Case]):
        self.normal = normal
        self.setpoints = np.array([[c.air, c.water] for c in normal])

    def match(self, air: float, water: float) -> Ref | None:
        ok = (np.abs(self.setpoints[:, 0] - air) <= AIR_TOL) & (np.abs(self.setpoints[:, 1] - water) <= WATER_TOL)
        ws = np.stack([c.window for c, m in zip(self.normal, ok) if m]) if ok.sum() >= 2 else None
        if ws is None:
            return None
        means, stds = ws.mean(1), ws.std(1)
        corrs = np.stack([_corr(w) for w in ws])
        cm = corrs.mean(0)
        tf = np.stack([temporal_features(w) for w in ws])
        q75, q25 = np.percentile(tf, [75, 25], axis=0)
        return Ref(
            n=len(ws),
            air=float(self.setpoints[ok, 0].mean()),
            water=float(self.setpoints[ok, 1].mean()),
            mean_mu=means.mean(0),
            mean_sd=np.maximum(means.std(0), 1e-6),
            std_mu=stds.mean(0),
            std_sd=np.maximum(stds.std(0), 1e-6),
            corr=cm,
            corr_q99=np.maximum(np.quantile(np.abs(corrs - cm), 0.99, axis=0), 1e-3),
            temp_med=np.median(tf, axis=0),
            temp_iqr=np.maximum(q75 - q25, 1e-6),
        )


class Toolbox:
    """The paper's statistical tools over the PRONTO reference. Same tags and thresholds as plantrca.tools."""

    def __init__(self, reference: Reference, case: Case):
        self.w = case.window
        self.air, self.water = case.air, case.water
        self.ref = reference.match(self.air, self.water)
        self.where = f"FT-AIR = {self.air:.0f} Sm3/h, FT-WATER = {self.water:.2f} kg/s"

    def get_system_setpoints(self) -> str:
        lines = ["### System setpoints (window means)", f"Inlet air flow FT-AIR: {self.air:.1f} Sm3/h", f"Inlet water flow FT-WATER: {self.water:.2f} kg/s"]
        if self.ref is None:
            lines.append("[WARNING] No normal reference exists for these setpoints. Statistics, correlations and temporal z-scores are unavailable.")
        else:
            lines.append(f"Matched normal regime: FT-AIR {self.ref.air:.0f} Sm3/h, FT-WATER {self.ref.water:.2f} kg/s ({self.ref.n} normal 60 s windows).")
        return "\n".join(lines)

    def get_sensor_statistics(self, tags: list[str] | None = None) -> str:
        if self.ref is None:
            return "### Sensor statistics\n[WARNING] No normal reference for these setpoints; z-scores unavailable."
        m, s = self.w.mean(0), self.w.std(0)
        z = (m - self.ref.mean_mu) / self.ref.mean_sd
        nz = (s - self.ref.std_mu) / self.ref.std_sd
        idx = [i for i, t in enumerate(TAGS) if not tags or t in tags]
        idx.sort(key=lambda i: -max(abs(z[i]), nz[i]))
        lines = [
            f"### Sensor statistics vs normal at {self.where}",
            "z = (window mean - normal mean) / spread of normal window means; noise z compares the window's standard deviation the same way.",
        ]
        for i in idx if tags else idx[:TOP]:
            u = UNITS[TAGS[i]]
            noise = "[EXTREME NOISE]" if nz[i] > 3 else "[NORMAL NOISE]"
            lines.append(
                f"- {TAGS[i]}: mean {m[i]:.3f} {u} (normal {self.ref.mean_mu[i]:.3f}), z {z[i]:+.1f} {_z_tag(z[i])}; "
                f"std {s[i]:.3f} (normal {self.ref.std_mu[i]:.3f}), noise z {nz[i]:+.1f} {noise}"
            )
        return "\n".join(lines)

    def get_sensor_correlations(self) -> str:
        if self.ref is None:
            return "### Sensor correlations\n[WARNING] No normal reference for these setpoints."
        c = _corr(self.w)
        rows = []
        for i in range(len(TAGS)):
            for j in range(i + 1, len(TAGS)):
                rows.append((abs(c[i, j] - self.ref.corr[i, j]) / self.ref.corr_q99[i, j], i, j))
        rows.sort(reverse=True)
        lines = [
            f"### Correlation changes vs normal at {self.where} (top {TOP})",
            "score = |r_window - r_normal| / normal 99th percentile for that pair (score > 1 is outside normal).",
        ]
        for sc, i, j in rows[:TOP]:
            tag = "[ABNORMAL]" if sc > 1 else "[NORMAL]"
            lines.append(f"- {TAGS[i]} / {TAGS[j]}: r = {c[i, j]:+.2f} (normal {self.ref.corr[i, j]:+.2f}), score {sc:.1f} {tag}")
        return "\n".join(lines)

    def get_temporal_signatures(self, tags: list[str] | None = None) -> str:
        if self.ref is None:
            return "### Temporal signatures\n[WARNING] No normal reference for these setpoints."
        tf = temporal_features(self.w)  # range, slope per 60 samples (= per minute), lag-1
        z = (tf - self.ref.temp_med) / self.ref.temp_iqr
        idx = [i for i, t in enumerate(TAGS) if not tags or t in tags]
        idx.sort(key=lambda i: -np.abs(z[:, i]).max())
        lines = [
            "### Temporal signatures within the window",
            "Each feature is compared with normal windows at these setpoints: z = (value - normal median) / normal IQR.",
        ]
        for i in idx if tags else idx[:TOP]:
            u = UNITS[TAGS[i]]
            lines.append(
                f"- {TAGS[i]}: range {tf[0, i]:.3f} {u} (z {z[0, i]:+.1f}), slope {tf[1, i]:+.3f} {u}/min (z {z[1, i]:+.1f}), "
                f"lag-1 autocorrelation {tf[2, i]:+.2f} (z {z[2, i]:+.1f})"
            )
        return "\n".join(lines)

    def call(self, name: str, args: dict) -> str:
        if name == "get_system_setpoints":
            return self.get_system_setpoints()
        if name == "get_sensor_statistics":
            return self.get_sensor_statistics(args.get("tags"))
        if name == "get_sensor_correlations":
            return self.get_sensor_correlations()
        if name == "get_temporal_signatures":
            return self.get_temporal_signatures(args.get("tags"))
        raise KeyError(name)


_TAGS = {"type": "array", "items": {"type": "string", "enum": list(TAGS)}, "description": "Tags to report; an empty list reports the top 10."}

EVIDENCE_TOOLS = {
    "get_system_setpoints": _tool("get_system_setpoints", "The inlet air and water flows for this window and the matched normal regime. Informational."),
    "get_sensor_statistics": _tool(
        "get_sensor_statistics",
        "Window mean and standard deviation per tag compared with normal windows at the same setpoints, as z-scores with [SEVERE INCREASE]/[SEVERE DECREASE] and [EXTREME NOISE] tags. Use it for direction and size of a change.",
        {"tags": _TAGS},
    ),
    "get_sensor_correlations": _tool(
        "get_sensor_correlations",
        "Pairs of tags whose correlation in this window departs most from normal at the same setpoints. Secondary evidence.",
    ),
    "get_temporal_signatures": _tool(
        "get_temporal_signatures",
        "Within-window range, slope and lag-1 autocorrelation per tag vs normal windows at the same setpoints. Use it for trends, intermittency and erratic behavior.",
        {"tags": _TAGS},
    ),
}
CONDITION_TOOLS = {"raw": [], "stats": list(EVIDENCE_TOOLS), "stats+guide": list(EVIDENCE_TOOLS)}

SUBMIT = {
    "name": "submit_diagnosis",
    "description": "Submit the three most likely states, most likely first. This ends the analysis.",
    "strict": True,
    "input_schema": {
        "type": "object",
        "properties": {
            "ranking": {"type": "array", "items": {"type": "string", "enum": list(STATES)}, "description": "Exactly three distinct states, most likely first."},
            "confidence": {"type": "number", "description": "Probability, 0 to 1, that the first-ranked state is correct."},
            "justification": {"type": "string", "description": "The evidence for the first-ranked state and against the runners-up, citing tool values."},
        },
        "required": ["ranking", "confidence", "justification"],
        "additionalProperties": False,
    },
}

# ---- prompt: written from the dataset's technical report, not from the paper's prompt ----
# On 2026-12-17, after one test window had been printed, two expected behaviors that went
# beyond the report (air blockage raising PT312; air leakage lowering riser pressures), and
# a guess about where diverted flow shows, were cut back to what the report states.
# Nothing else was changed after seeing test data.

FACILITY = "## 1. Facility\n" + """\
A multiphase flow test rig. Air from a compressor and water from a storage tank are each flow-controlled, then mixed in the mixing zone. The mixture flows along a horizontal pipeline into a 2-inch vertical riser (with an S-shaped section part way up), then into a top separator, where gas and liquid leave by separate outlets, and on to a three-phase separator. Water returns to the tank; air is vented to atmosphere.
Signals (1 Hz):
""" + "\n".join(f"* {t} ({u}): {d}." for t, _, u, d in SIGNALS) + """

## 2. Control and variable types
* Setpoints: the inlet air flow and inlet water flow. Flow controllers hold FT-AIR and FT-WATER at their setpoints, so these show the operating point rather than a fault.
* Actuated: PIC501, the three-phase separator air outlet valve, which the separator pressure controller moves to hold PT501.
* Process variables: all other pressures, flows and levels. They are the main evidence.
Normal behavior depends strongly on the operating point: pressures and outlet flows differ between setpoint combinations, so compare against normal operation at the same setpoints.
"""

STATES_TEXT = """\
## 3. Candidate states
Each state is described by its physical mechanism, expected process behavior, and controller reaction. Exactly one state is true for each window.

### normal - Normal operation
* Physics: continuous, stable two-phase flow at the current setpoints.
* Expected: pressures, outlet flows and separator level close to normal for these setpoints, without sustained shifts or unusual swings.
* Controller: PIC501 near its usual position.

### air_blockage - Partial blockage in the air inlet line
* Physics: a valve in the air inlet line is partly closed, adding a restriction on the air path into the mixing zone.
* Expected: unlike a leak, no air is lost, so the flow stays continuous, though mild slugging may appear as somewhat larger pressure and outlet-flow fluctuations.
* Controller: the inlet air flow controller holds FT-AIR at its setpoint, so the measured inlet air flow stays normal.

### air_leakage - Air leaking from the air inlet line
* Physics: a valve in the air inlet line is opened, venting part of the inlet air to atmosphere, so less air reaches the mixing zone and riser.
* Expected: as the leak grows, the riser flow turns intermittent and cyclic, much like severe slugging: normal flow, then no flow, then water with large air bubbles, then again. Once all the air has leaked out, the pressure drops and the flow is liquid only.
* Controller: FT-AIR stays at its setpoint; PIC501 may move to hold the separator pressure with less gas arriving.

### diverted_flow - Mixture partly bypassing the horizontal pipeline
* Physics: a bypass valve is opened, so part of the air-water mixture goes straight to the riser base instead of along the horizontal pipeline.
* Expected: the flow regime in the riser and at the riser top is unchanged; the change is visible only near the riser base, where fast pressure sensors detect it. Riser-top and separator readings stay near normal, so the signature in 1 Hz data is small.
* Controller: none expected.

### slugging - Severe slugging
* Physics: at low gas flow, liquid collects at the riser base and blocks the gas. Pressure builds behind it until the liquid slug is pushed up the riser, then the cycle repeats. It is caused by the operating point, not by a failed component.
* Expected: large cyclic swings in the mixing-zone and riser pressures and alternating surges of gas and liquid at the top separator outlets. It occurs at low inlet air flows, which may lie outside the setpoints where normal operation was recorded.
* Controller: PIC501 swings as gas arrives in surges.
"""

GUIDANCE = """\
## 4. Reading the tools
* Statistics are your main evidence: they give the direction and size of each tag's change against normal windows at the same setpoints.
""" + _COMMON_GUIDANCE

WORKFLOW = """\
## 5. Recommended workflow
Do not jump to conclusions. Recommended order:
1. get_system_setpoints (informational).
2. get_sensor_statistics: which tags moved, in which direction, and by how much.
3. get_sensor_correlations: which physically connected tags stopped moving together.
4. get_temporal_signatures as needed to separate close candidates.
5. submit_diagnosis.

## 6. Execution rules
1. Trust the tags in tool output: thresholds come from normal windows at the same setpoints (|z| > 3, or above the normal 99th percentile).
2. Call one tool at a time. You have at most 10 tool calls.
3. Finish by calling submit_diagnosis with your three most likely states, most likely first, the probability that the first is correct, and a justification that cites the tool values supporting the first state and ruling out the runners-up.
"""

RAW_TASK = """\
## 4. Task
You have no tools and no record of normal operation beyond the descriptions above.
Reason from the table, then call submit_diagnosis with your three most likely states, most likely first, the probability that the first is correct, and a justification.
"""

ROLE = "You are a root cause analysis assistant for a multiphase flow facility. Diagnose one 60-second window of one-second data"


def system_prompt(condition: str) -> str:
    if condition == "raw":
        return ROLE + ", given as a table.\n\n" + FACILITY + "\n" + STATES_TEXT + "\n" + RAW_TASK
    if condition == "stats":
        return ROLE + " using your tools.\n\n" + FACILITY + "\n" + STATES_TEXT + "\n" + GUIDANCE + "\n" + WORKFLOW
    if condition == "stats+guide":
        # Transfer test: the station's error-guided severity line, unchanged, never tuned on PRONTO.
        return ROLE + " using your tools.\n\n" + FACILITY + "\n" + STATES_TEXT + "\n" + GUIDANCE + GUIDE_SEVERITY + "\n" + WORKFLOW
    raise ValueError(condition)


def raw_table(w: np.ndarray) -> str:
    lines = ["second," + ",".join(f"{t} ({UNITS[t]})" for t in TAGS)]
    for i in range(w.shape[0]):
        lines.append(f"{i}," + ",".join(f"{v:.3f}" for v in w[i]))
    return "\n".join(lines)


def diagnose(case: Case, reference: Reference, condition: str, usage: llm.Usage, model: str = llm.AGENT_MODEL, repeat: int = 0, effort: str = "medium") -> Result:
    res = Result(case.id, case.state, case.severity, condition, model, repeat)
    box = Toolbox(reference, case)
    if condition == "raw":
        tools = [SUBMIT]
        user = f"Window {case.id}.\n\n{raw_table(case.window)}"
    else:
        tools = [EVIDENCE_TOOLS[n] for n in CONDITION_TOOLS[condition]] + [SUBMIT]
        user = f"Diagnose window {case.id}: 60 seconds of one-second data from the multiphase flow facility. Use your tools."
    return run_loop(res, system_prompt(condition), user, tools, CONDITION_TOOLS[condition], box, STATES, usage, model, effort)
