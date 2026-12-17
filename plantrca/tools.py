"""The agent's tools: text renderers over the twin, plus their JSON schemas.

Mirrors the paper's tool set (Sec. 3.2) with the physics tool in place of the
autoencoder: get_system_setpoints, get_physics_residuals, get_sensor_statistics,
get_sensor_correlations, get_temporal_signatures, then submit_diagnosis.
Tags in square brackets follow the paper's convention ([SEVERE DECREASE] etc.),
with the paper's thresholds: |z| > 3 for statistics, score > 1 (above the normal
99th percentile) for residuals and correlation changes.
"""

from __future__ import annotations

import numpy as np

from plantrca.station import STATES, TAGS, UNITS
from plantrca.twin import Twin

TOP = 10


def _z_tag(z: float, up: str = "INCREASE", down: str = "DECREASE") -> str:
    if z > 3:
        return f"[SEVERE {up}]"
    if z < -3:
        return f"[SEVERE {down}]"
    return "[NORMAL]"


class Toolbox:
    def __init__(self, twin: Twin, window: np.ndarray, setpoint: float):
        self.twin = twin
        self.w = window
        self.sp = setpoint
        self.regime_sp, self.ref = twin.regime_for(setpoint)

    # ---- tools ----
    def get_system_setpoints(self) -> str:
        lines = ["### System setpoints", f"FIC-101 flow setpoint: {self.sp:.0f} gpm (P-101 running, fixed speed)"]
        if self.ref is None:
            lines.append("[WARNING] No normal reference exists for this setpoint. Statistics, correlations and temporal z-scores are unavailable.")
        else:
            lines.append(f"Matched normal regime: FIC-101 = {self.regime_sp:.0f} gpm ({self.ref.n} normal one-hour windows).")
        return "\n".join(lines)

    def get_physics_residuals(self) -> str:
        rows = sorted(self.twin.physics(self.w), key=lambda r: -max(r["score"], r["noise_score"]))
        lines = [
            "### Physics residuals (healthy-equipment relations fit on one year of normal data)",
            "residual = measured - expected; score = |mean residual| / normal 99th percentile (score > 1 is outside normal).",
            "noise score = within-window spread of the residual / normal 99th percentile.",
        ]
        for r in rows:
            if r["score"] > 1:
                tag = "[ABNORMAL HIGH]" if r["residual"] > 0 else "[ABNORMAL LOW]"
            else:
                tag = "[NORMAL]"
            ntag = " [ERRATIC]" if r["noise_score"] > 1.5 else ""
            lines.append(
                f"- {r['label']}: measured {r['measured']:.2f} {r['unit']}, expected {r['expected']:.2f} {r['unit']}, "
                f"residual {r['residual']:+.2f} {r['unit']}, score {r['score']:.1f} {tag}; noise score {r['noise_score']:.1f}{ntag}"
            )
        return "\n".join(lines)

    def get_sensor_statistics(self, tags: list[str] | None = None) -> str:
        if self.ref is None:
            return "### Sensor statistics\n[WARNING] No normal reference for this setpoint; mean z-scores unavailable."
        rows = self.twin.stats(self.w, self.ref)
        if tags:
            rows = [r for r in rows if r["tag"] in tags]
        rows.sort(key=lambda r: -max(abs(r["z"]), r["noise_z"]))
        lines = [
            f"### Sensor statistics vs normal at FIC-101 = {self.regime_sp:.0f} gpm",
            "z = (window mean - normal mean) / spread of normal window means; noise z compares the window's standard deviation the same way.",
        ]
        for r in rows[:TOP] if not tags else rows:
            u = UNITS[r["tag"]]
            noise = "[EXTREME NOISE]" if r["noise_z"] > 3 else "[NORMAL NOISE]"
            lines.append(
                f"- {r['tag']}: mean {r['mean']:.2f} {u} (normal {r['normal_mean']:.2f}), z {r['z']:+.1f} {_z_tag(r['z'])}; "
                f"std {r['std']:.2f} (normal {r['normal_std']:.2f}), noise z {r['noise_z']:+.1f} {noise}"
            )
        return "\n".join(lines)

    def get_sensor_correlations(self) -> str:
        if self.ref is None:
            return "### Sensor correlations\n[WARNING] No normal reference for this setpoint."
        rows = self.twin.correlations(self.w, self.ref)[:TOP]
        lines = [
            f"### Correlation changes vs normal at FIC-101 = {self.regime_sp:.0f} gpm (top {TOP})",
            "score = |r_window - r_normal| / normal 99th percentile for that pair (score > 1 is outside normal).",
        ]
        for r in rows:
            tag = "[ABNORMAL]" if r["score"] > 1 else "[NORMAL]"
            lines.append(f"- {r['a']} / {r['b']}: r = {r['r']:+.2f} (normal {r['normal_r']:+.2f}), score {r['score']:.1f} {tag}")
        return "\n".join(lines)

    def get_temporal_signatures(self, tags: list[str] | None = None) -> str:
        if self.ref is None:
            return "### Temporal signatures\n[WARNING] No normal reference for this setpoint."
        rows = self.twin.temporal(self.w, self.ref)
        if tags:
            rows = [r for r in rows if r["tag"] in tags]
        rows.sort(key=lambda r: -max(abs(r["z_range"]), abs(r["z_slope"]), abs(r["z_lag1"])))
        lines = [
            "### Temporal signatures within the window",
            "Each feature is compared with normal windows at this setpoint: z = (value - normal median) / normal IQR.",
        ]
        for r in rows[:TOP] if not tags else rows:
            u = UNITS[r["tag"]]
            lines.append(
                f"- {r['tag']}: range {r['range']:.2f} {u} (z {r['z_range']:+.1f}), slope {r['slope_per_h']:+.2f} {u}/h (z {r['z_slope']:+.1f}), "
                f"lag-1 autocorrelation {r['lag1']:+.2f} (z {r['z_lag1']:+.1f})"
            )
        return "\n".join(lines)

    def call(self, name: str, args: dict) -> str:
        if name == "get_system_setpoints":
            return self.get_system_setpoints()
        if name == "get_physics_residuals":
            return self.get_physics_residuals()
        if name == "get_sensor_statistics":
            return self.get_sensor_statistics(args.get("tags"))
        if name == "get_sensor_correlations":
            return self.get_sensor_correlations()
        if name == "get_temporal_signatures":
            return self.get_temporal_signatures(args.get("tags"))
        raise KeyError(name)


def raw_trend(window: np.ndarray, every: int = 1) -> str:
    """Condition (1): the window as a table, no twin. The paper's no-tool baseline serialized the raw window too."""
    lines = ["minute," + ",".join(f"{t} ({UNITS[t]})" for t in TAGS)]
    for i in range(0, window.shape[0], every):
        lines.append(f"{i}," + ",".join(f"{v:.2f}" for v in window[i]))
    return "\n".join(lines)


# ---- schemas ----

def _tool(name: str, description: str, extra: dict | None = None) -> dict:
    props = dict(extra or {})
    return {
        "name": name,
        "description": description,
        "strict": True,
        "input_schema": {"type": "object", "properties": props, "required": list(props), "additionalProperties": False},
    }


_TAGS = {"type": "array", "items": {"type": "string", "enum": list(TAGS)}, "description": "Tags to report; an empty list reports the top 10."}

EVIDENCE_TOOLS = {
    "get_system_setpoints": _tool("get_system_setpoints", "The FIC-101 flow setpoint for this window and the matched normal regime. Informational."),
    "get_physics_residuals": _tool(
        "get_physics_residuals",
        "Checks five healthy-equipment relations (pump curve, suction line, motor load, FCV-101 valve characteristic, vibration vs operating point) fit on a year of normal data, and reports where the window departs from them.",
    ),
    "get_sensor_statistics": _tool(
        "get_sensor_statistics",
        "Window mean and standard deviation per tag compared with normal windows at the same setpoint, as z-scores with [SEVERE INCREASE]/[SEVERE DECREASE] and [EXTREME NOISE] tags. Use it for direction and size of a change.",
        {"tags": _TAGS},
    ),
    "get_sensor_correlations": _tool(
        "get_sensor_correlations",
        "Pairs of tags whose correlation in this window departs most from normal at the same setpoint. Secondary evidence.",
    ),
    "get_temporal_signatures": _tool(
        "get_temporal_signatures",
        "Within-window range, slope and lag-1 autocorrelation per tag vs normal windows at the same setpoint. Use it for trends, intermittency and erratic behavior.",
        {"tags": _TAGS},
    ),
}

CONDITION_TOOLS = {
    "raw": [],
    "stats": ["get_system_setpoints", "get_sensor_statistics", "get_sensor_correlations", "get_temporal_signatures"],
    "twin": list(EVIDENCE_TOOLS),
    "twin+rules": list(EVIDENCE_TOOLS),
    "twin+guide": list(EVIDENCE_TOOLS),
    "twin+desc": list(EVIDENCE_TOOLS),
    "twin+both": list(EVIDENCE_TOOLS),
}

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
