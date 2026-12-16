"""Conditions (4) and (5): no LLM.

(4) rules: the signature table in prompt.SIGNATURES turned into scores over the
    twin's physics residuals. Same evidence as the agent, no language model.
(5) supervised: gradient-boosted trees on plain window features, trained on k
    labeled windows per state, swept over k. The paper used LightGBM; this uses
    scikit-learn's HistGradientBoostingClassifier, the same algorithm family,
    to avoid a native dependency.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from plantrca.dataset import Case
from plantrca.station import STATES
from plantrca.twin import Twin


def rule_scores(twin: Twin, w: np.ndarray) -> dict[str, float]:
    ph = {r["relation"]: r["residual"] / twin.res_q99[r["relation"]] for r in twin.physics(w)}
    head, suct, motor, fcv, vib = (ph[k] for k in ("pump_head", "suction", "motor_power", "fcv_valve", "vibration"))
    worst = max(abs(v) for v in ph.values())
    return {
        "normal": 1.0 - worst,
        # The FCV-101 valve-characteristic residual's sign separates these two (signature table).
        "pt101_drift": -head if fcv < -1 else -head - 10.0,
        "impeller_wear": (-head if fcv >= -1 else -head - 10.0) - max(0.0, -suct),
        "cavitation": min(vib, -suct),
        "clogged_strainer": -suct - max(0.0, vib),
        "xv101_throttled": fcv - max(0.0, -head),
        "motor_bearing_fault": min(vib, motor) - max(0.0, -head),
    }


def rules_rank(twin: Twin, w: np.ndarray) -> list[str]:
    s = rule_scores(twin, w)
    return sorted(s, key=lambda k: -s[k])[:3]


def features(w: np.ndarray) -> np.ndarray:
    x = np.arange(w.shape[0]) - (w.shape[0] - 1) / 2
    slope = (x @ (w - w.mean(0))) / (x @ x)
    return np.concatenate([w.mean(0), w.std(0), w.min(0), w.max(0), slope])


def supervised_sweep(pool: list[Case], test: list[Case], ks=(1, 2, 3, 5, 10, 20, 40, 60), seeds=range(5)) -> list[dict]:
    Xt = np.stack([features(c.window) for c in test])
    yt = np.array([STATES.index(c.state) for c in test])
    by_state = {s: [c for c in pool if c.state == s] for s in STATES}
    rows = []
    for k in ks:
        for seed in seeds:
            rng = np.random.default_rng(seed)
            train = [c for s in STATES for c in rng.choice(by_state[s], size=min(k, len(by_state[s])), replace=False)]
            X = np.stack([features(c.window) for c in train])
            y = np.array([STATES.index(c.state) for c in train])
            clf = HistGradientBoostingClassifier(min_samples_leaf=max(1, min(20, k // 2)), random_state=seed).fit(X, y)
            proba = clf.predict_proba(Xt)
            order = np.argsort(-proba, axis=1)
            classes = clf.classes_
            top1 = classes[order[:, 0]] == yt
            top2 = (classes[order[:, 0]] == yt) | (classes[order[:, 1]] == yt)
            rows.append(dict(k=k, seed=seed, top1=float(_balanced(top1, yt)), top2=float(_balanced(top2, yt))))
    return rows


def _balanced(hit: np.ndarray, y: np.ndarray) -> float:
    """Balanced accuracy, as in the paper (Sec. 4.5): the mean of per-class hit rates."""
    return float(np.mean([hit[y == c].mean() for c in np.unique(y)]))
