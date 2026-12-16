"""The normal-behavior twin: fit on normal windows only, never on a fault.

Two halves, following AgentRCA (arXiv 2607.22385, Sec. 3.2) except where noted:

* Regime references, as in the paper: for each FIC-101 setpoint, the mean and spread
  of window means and window standard deviations per tag, the normal correlation
  matrix, and median/IQR of temporal features (range, slope, lag-1 autocorrelation).
* Physics relations, in place of the paper's Conv1D autoencoder (whose removal cost
  the paper 1.3 points on PRONTO): five least-squares fits that encode how the
  station's tags must relate if the equipment is healthy. Each window gets a mean
  residual per relation, scored against the 99th percentile on normal windows.

Calibration differs from the paper in one respect: every threshold (q99, z-score
spreads) comes from held-out normal weeks the fits never saw. The paper does not say
whether its autoencoder's 99th percentile is in-sample.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from plantrca.station import IDX, TAGS

PAIRS = [(i, j) for i in range(len(TAGS)) for j in range(i + 1, len(TAGS))]


def _corr(w: np.ndarray) -> np.ndarray:
    with np.errstate(invalid="ignore", divide="ignore"):
        c = np.corrcoef(w, rowvar=False)
    return np.nan_to_num(c)


def temporal_features(w: np.ndarray) -> np.ndarray:
    """(3, M): within-window range, linear slope per hour, lag-1 autocorrelation."""
    n = w.shape[0]
    x = np.arange(n) - (n - 1) / 2
    rng_ = w.max(0) - w.min(0)
    slope = (x @ (w - w.mean(0))) / (x @ x) * 60.0
    d = w - w.mean(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        lag1 = (d[1:] * d[:-1]).sum(0) / (d * d).sum(0)
    return np.vstack([rng_, slope, np.nan_to_num(lag1)])


# ---- physics relations --------------------------------------------------------

def _design(name: str, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(X, y) for one relation at minute resolution."""
    q = w[:, IDX["FT-101"]]
    dp = w[:, IDX["PT-101"]] - w[:, IDX["PT-100"]]
    one = np.ones_like(q)
    if name == "pump_head":
        return np.column_stack([one, (q / 1000) ** 2]), dp
    if name == "suction":
        return np.column_stack([one, (q / 1000) ** 2]), w[:, IDX["PT-100"]]
    if name == "motor_power":
        return np.column_stack([one, q / 1000, q / 1000 * dp / 100]), w[:, IDX["JT-101"]]
    if name == "fcv_valve":
        dv = np.maximum(w[:, IDX["PT-101"]] - w[:, IDX["PT-102"]], 0.5)
        return np.column_stack([one, np.log(q), np.log(dv)]), w[:, IDX["FCV-101"]]
    if name == "vibration":
        return np.column_stack([one, ((q - 1250) / 400) ** 2]), w[:, IDX["VT-101"]]
    raise KeyError(name)


RELATIONS = {
    "pump_head": ("PT-101 - PT-100 vs FT-101 (pump curve)", "psi"),
    "suction": ("PT-100 vs FT-101 (suction line + strainer loss)", "psi"),
    "motor_power": ("JT-101 vs FT-101 x pump differential (motor load)", "A"),
    "fcv_valve": ("FCV-101 position vs FT-101 and PT-101 - PT-102 (valve characteristic)", "%"),
    "vibration": ("VT-101 vs FT-101 (vibration vs operating point)", "mm/s"),
}


@dataclass
class RegimeRef:
    n: int
    mean_mu: np.ndarray  # mean of window means
    mean_sd: np.ndarray  # spread of window means
    std_mu: np.ndarray  # mean of window stds
    std_sd: np.ndarray
    corr: np.ndarray  # mean correlation matrix
    corr_q99: np.ndarray  # per pair, 99th pct of |window corr - mean corr|
    temp_med: np.ndarray  # (3, M)
    temp_iqr: np.ndarray


@dataclass
class Twin:
    regimes: dict[float, RegimeRef] = field(default_factory=dict)
    coef: dict[str, np.ndarray] = field(default_factory=dict)
    res_q99: dict[str, float] = field(default_factory=dict)  # |window mean residual|
    noise_q99: dict[str, float] = field(default_factory=dict)  # window std of residual

    # -- fitting --
    @classmethod
    def fit(cls, windows: np.ndarray, setpoints: np.ndarray, calib: np.ndarray) -> "Twin":
        """windows (N, T, M) of normal data; calib is a boolean mask of held-out windows."""
        tw = cls()
        fit_w = windows[~calib]
        cal_w = windows[calib]
        stack = fit_w.reshape(-1, fit_w.shape[-1])
        for name in RELATIONS:
            X, y = _design(name, stack)
            tw.coef[name], *_ = np.linalg.lstsq(X, y, rcond=None)
        res = np.array([[tw.residual(name, w) for name in RELATIONS] for w in cal_w])  # (Nc, R, T)
        for k, name in enumerate(RELATIONS):
            tw.res_q99[name] = float(np.quantile(np.abs(res[:, k].mean(1)), 0.99))
            tw.noise_q99[name] = float(np.quantile(res[:, k].std(1), 0.99))

        for sp in np.unique(setpoints):
            f = fit_w[setpoints[~calib] == sp]
            c = cal_w[setpoints[calib] == sp]
            means, stds = c.mean(1), c.std(1)
            corr_mean = np.mean([_corr(w) for w in f], axis=0)
            dev = np.array([[abs(_corr(w)[i, j] - corr_mean[i, j]) for i, j in PAIRS] for w in c])
            tf = np.array([temporal_features(w) for w in c])
            q75, q25 = np.percentile(tf, [75, 25], axis=0)
            tw.regimes[float(sp)] = RegimeRef(
                n=len(f) + len(c),
                mean_mu=f.mean(1).mean(0),
                mean_sd=np.maximum(means.std(0), 1e-6),
                std_mu=f.std(1).mean(0),
                std_sd=np.maximum(stds.std(0), 1e-6),
                corr=corr_mean,
                corr_q99=np.maximum(np.quantile(dev, 0.99, axis=0), 1e-3),
                temp_med=np.median(tf, axis=0),
                temp_iqr=np.maximum(q75 - q25, 1e-6),
            )
        return tw

    # -- evidence --
    def residual(self, name: str, w: np.ndarray) -> np.ndarray:
        X, y = _design(name, w)
        return y - X @ self.coef[name]

    def regime_for(self, sp: float) -> tuple[float, RegimeRef | None]:
        """Nearest known setpoint; None if more than 25 gpm away (no normal reference)."""
        known = np.array(sorted(self.regimes))
        k = float(known[np.argmin(np.abs(known - sp))])
        return k, (self.regimes[k] if abs(k - sp) <= 25 else None)

    def physics(self, w: np.ndarray) -> list[dict]:
        out = []
        for name, (label, unit) in RELATIONS.items():
            r = self.residual(name, w)
            X, y = _design(name, w)
            out.append(
                dict(
                    relation=name,
                    label=label,
                    unit=unit,
                    measured=float(y.mean()),
                    expected=float((X @ self.coef[name]).mean()),
                    residual=float(r.mean()),
                    score=float(abs(r.mean()) / self.res_q99[name]),
                    noise_score=float(r.std() / self.noise_q99[name]),
                )
            )
        return out

    def stats(self, w: np.ndarray, ref: RegimeRef) -> list[dict]:
        m, s = w.mean(0), w.std(0)
        z = (m - ref.mean_mu) / ref.mean_sd
        nz = (s - ref.std_mu) / ref.std_sd
        return [
            dict(tag=t, mean=float(m[i]), normal_mean=float(ref.mean_mu[i]), z=float(z[i]), std=float(s[i]), normal_std=float(ref.std_mu[i]), noise_z=float(nz[i]))
            for i, t in enumerate(TAGS)
        ]

    def correlations(self, w: np.ndarray, ref: RegimeRef) -> list[dict]:
        c = _corr(w)
        out = []
        for k, (i, j) in enumerate(PAIRS):
            d = c[i, j] - ref.corr[i, j]
            out.append(dict(a=TAGS[i], b=TAGS[j], r=float(c[i, j]), normal_r=float(ref.corr[i, j]), score=float(abs(d) / ref.corr_q99[k])))
        return sorted(out, key=lambda x: -x["score"])

    def temporal(self, w: np.ndarray, ref: RegimeRef) -> list[dict]:
        tf = temporal_features(w)
        z = (tf - ref.temp_med) / ref.temp_iqr
        return [
            dict(tag=t, range=float(tf[0, i]), slope_per_h=float(tf[1, i]), lag1=float(tf[2, i]), z_range=float(z[0, i]), z_slope=float(z[1, i]), z_lag1=float(z[2, i]))
            for i, t in enumerate(TAGS)
        ]
