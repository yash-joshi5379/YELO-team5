"""Pendulum angle -> wind speed.

The calibration is a list of steps recorded in the tunnel: a reference wind
speed and the pendulum angle measured at it (scripts/steps_from_logger.py). From those,
scripts.combine_runs builds a SpeedModel (scripts.fit_calibration for a single session) and saves it
to calibration/calibration.json;
scripts/wind_serial.py loads it and converts the Kalman-filtered angle (windcam/kalman.py)
to speed in real time.

Deflection = how far the pendulum has swung from where it hangs with no wind,
in degrees, positive in the direction the wind pushes it:
    deflection = direction * (angle - rest_angle)

Two kinds of model are fitted and compared:
  pchip  - smooth monotone curve through the calibration points (no physics
           assumed; follows the data exactly; needs a good number of points)
  power  - speed = a * tan(deflection)^p. Drag on the window is proportional
           to speed^2 and tan(deflection) = drag / weight, so p is about 0.5
           in theory; a and p are fitted. Smoother, extrapolates sensibly.
Leave-one-out cross-validation picks the one that predicts unseen points better.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

CAL_DIR = Path(__file__).resolve().parent.parent / "calibration"
MODEL_PATH = CAL_DIR / "calibration.json"


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
@dataclass
class SpeedModel:
    kind: str                         # "pchip" or "power"
    rest_angle: float                 # tracker angle (deg) with no wind
    direction: int                    # +1 if the wind swings the angle positive, else -1
    points: list = field(default_factory=list)     # [[deflection_deg, speed], ...] increasing (pchip)
    a: float = 0.0                    # power model: speed = a * tan(deflection)^p
    p: float = 0.5
    info: dict = field(default_factory=dict)       # fit report: errors, ranges, sources, Kalman tau

    def deflection(self, angle_deg):
        return self.direction * (np.asarray(angle_deg, dtype=float) - self.rest_angle)

    def speed_from_deflection(self, d):
        d = np.asarray(d, dtype=float)
        if self.kind == "power":
            t = np.tan(np.radians(np.clip(d, 0.0, 85.0)))
            return self.a * np.power(t, self.p)
        pts = np.asarray(self.points, dtype=float)
        x, y = pts[:, 0], pts[:, 1]
        out = _pchip(x, y, np.clip(d, x[0], x[-1]))
        lo, hi = d < x[0], d > x[-1]                          # outside the calibrated range: extend in a straight line
        if hi.any():
            s = (y[-1] - y[-2]) / (x[-1] - x[-2])
            out = np.where(hi, y[-1] + s * (d - x[-1]), out)
        if lo.any():
            s = (y[1] - y[0]) / (x[1] - x[0])
            out = np.where(lo, y[0] + s * (d - x[0]), out)
        return out

    def speed(self, angle_deg):
        """Wind speed (m/s) for tracker angle(s); never negative."""
        return np.maximum(self.speed_from_deflection(self.deflection(angle_deg)), 0.0)

    def std(self, speed, default=0.4):
        """Uncertainty (1 standard deviation, m/s) of a speed estimate.

        From info["uncertainty"], interpolated by speed. The calibration in use was written by
        scripts.combine_runs: the RMS error of the averaged curve over every reading of all sessions,
        binned by output speed. (scripts.tunnel_calibration, for a single session, writes the held-out
        error of each step instead.) Falls back to the overall value, then default."""
        u = self.info.get("uncertainty") or {}
        sp, sd = u.get("speed_ms"), u.get("std_ms")
        if sp and sd and len(sp) == len(sd):
            return float(np.interp(speed, sp, sd))
        return float(u.get("overall_std_ms", default))

    def to_dict(self):
        return {"kind": self.kind, "rest_angle_deg": self.rest_angle, "direction": self.direction,
                "points": self.points, "power": {"a": self.a, "p": self.p}, "info": self.info}

    @staticmethod
    def from_dict(d):
        return SpeedModel(d["kind"], float(d["rest_angle_deg"]), int(d["direction"]), d.get("points", []),
                          float(d["power"]["a"]), float(d["power"]["p"]), d.get("info", {}))


def save_model(m: SpeedModel, path=MODEL_PATH):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(m.to_dict(), f, indent=2)


def load_model(path=MODEL_PATH) -> SpeedModel:
    if not Path(path).exists():
        raise SystemExit(f"No calibration at {path}: record a tunnel session (docs/calibration_procedure.md), "
                         f"then run scripts.combine_runs.")
    with open(path) as f:
        return SpeedModel.from_dict(json.load(f))


def _pchip(x, y, xi):
    """Monotone cubic interpolation (Fritsch-Carlson), numpy only, so it's fast for single values."""
    x, y, xi = np.asarray(x, float), np.asarray(y, float), np.atleast_1d(np.asarray(xi, float))
    if len(x) == 2:
        return np.interp(xi, x, y)
    h = np.diff(x)
    dl = np.diff(y) / h
    m = np.zeros_like(y)
    for k in range(1, len(x) - 1):
        if dl[k - 1] * dl[k] > 0:
            w1, w2 = 2 * h[k] + h[k - 1], h[k] + 2 * h[k - 1]
            m[k] = (w1 + w2) / (w1 / dl[k - 1] + w2 / dl[k])
    m[0], m[-1] = dl[0], dl[-1]
    i = np.clip(np.searchsorted(x, xi) - 1, 0, len(x) - 2)
    t = (xi - x[i]) / h[i]
    h00, h10, h01, h11 = 2 * t**3 - 3 * t**2 + 1, t**3 - 2 * t**2 + t, -2 * t**3 + 3 * t**2, t**3 - t**2
    return h00 * y[i] + h10 * h[i] * m[i] + h01 * y[i + 1] + h11 * h[i] * m[i + 1]


# --------------------------------------------------------------------------- #
# Fitting
# --------------------------------------------------------------------------- #
def _isotonic(x):
    """Pool-adjacent-violators: closest non-decreasing sequence (equal weights)."""
    blocks = []
    for v in x:
        blocks.append([v, 1])
        while len(blocks) > 1 and blocks[-2][0] > blocks[-1][0]:
            v2, n2 = blocks.pop()
            v1, n1 = blocks.pop()
            blocks.append([(v1 * n1 + v2 * n2) / (n1 + n2), n1 + n2])
    out = []
    for v, n in blocks:
        out += [v] * n
    return np.array(out)


def _pchip_points(defl, speed):
    """Calibration points for the pchip curve: one per speed, deflection forced to rise with speed,
    and points whose deflection is the same merged (below some speed the pendulum may not move)."""
    order = np.argsort(speed, kind="stable")
    s, d = np.asarray(speed, float)[order], np.asarray(defl, float)[order]
    us = np.unique(s)
    d_mean = np.array([d[s == v].mean() for v in us])
    d_iso = _isotonic(d_mean)
    pts = []
    for dv, sv in zip(d_iso, us):
        if pts and abs(dv - pts[-1][0]) < 1e-6:
            pts[-1][1] = (pts[-1][1] + sv) / 2      # pendulum didn't move between these speeds
        else:
            pts.append([float(dv), float(sv)])
    return pts


def _fit_power(defl, speed):
    from scipy.optimize import curve_fit
    d, s = np.asarray(defl, float), np.asarray(speed, float)
    use = (d > 0.3) & (s > 0)
    if use.sum() < 2:
        raise ValueError("need at least two steps with wind where the pendulum moved")
    t = np.tan(np.radians(np.clip(d[use], 0, 85)))
    p0 = np.polyfit(np.log(t), np.log(s[use]), 1)              # straight line in log-log as a start
    f = lambda tt, a, p: a * np.power(tt, p)
    (a, p), _ = curve_fit(f, t, s[use], p0=(math.exp(p0[1]), p0[0]), maxfev=20000)
    return float(a), float(p)


LOW_END_DEAD_DEG = 0.3      # below this deflection the pchip curve reads 0 (pendulum wobble at rest is ~0.07 deg)
LOW_END_POWER = 0.5         # speed ~ deflection^POWER below the first step: 0.5 = drag physics, 1.0 = straight line


def _sqrt_low_end(pts, dead=LOW_END_DEAD_DEG, n=8, power=LOW_END_POWER):
    """Shape the pchip curve between the fan-off point (0, 0) and the first step with wind, where
    no steady data exist: speed = v1 * f**power, f = fraction of the first step's deflection beyond
    the dead zone. Below `dead` degrees it reads 0, so a pendulum that wobbles or settles slightly
    off rest doesn't report wind.
    power 0.5 follows drag physics (deflection ~ speed^2, so speed ~ sqrt(deflection) at small
    angles); 1.0 would be a straight line."""
    if len(pts) < 2 or abs(pts[0][1]) > 1e-9 or abs(pts[0][0]) > 1e-6 or pts[1][0] <= 2 * dead:
        return pts
    d1, v1 = pts[1]
    low = [[0.0, 0.0]] + ([[dead, 0.0]] if dead > 0 else [])
    for f in np.linspace(0, 1, n + 2)[1:-1]:
        low.append([float(dead + f * (d1 - dead)), float(v1 * f ** power)])
    return low + [list(p) for p in pts[1:]]


def build(kind, rest, direction, defl, speed) -> SpeedModel:
    if kind == "pchip":
        pts = _sqrt_low_end(_pchip_points(defl, speed))
        if len(pts) < 2:
            raise ValueError("not enough distinct points")
        return SpeedModel("pchip", rest, direction, pts)
    a, p = _fit_power(defl, speed)
    return SpeedModel("power", rest, direction, [], a, p)


def fit_steps(speed, angle, kind="auto"):
    """speed, angle: one entry per calibration step (mean angle at that speed).
    Returns (model, report) where report has the leave-one-out errors of each kind."""
    speed, angle = np.asarray(speed, float), np.asarray(angle, float)
    zero = speed <= 1e-9
    if zero.any():
        rest = float(angle[zero].mean())
    else:
        rest = float(angle[np.argmin(speed)])                    # best guess; a 0 m/s step is much better
    far = np.argmax(speed)
    direction = 1 if angle[far] >= rest else -1
    defl = direction * (angle - rest)

    report = {"rest_angle_deg": rest, "direction": direction, "has_zero_step": bool(zero.any()), "loo": {}}
    kinds = ["pchip", "power"] if kind == "auto" else [kind]
    for k in kinds:
        errs = []
        for i in range(len(speed)):
            keep = np.arange(len(speed)) != i
            try:
                m = build(k, rest, direction, defl[keep], speed[keep])
            except (ValueError, RuntimeError):
                continue
            errs.append(float(m.speed_from_deflection(defl[i]).item() - speed[i]))
        if errs:
            report["loo"][k] = {"rmse": float(np.sqrt(np.mean(np.square(errs)))), "errors": errs}
    if kind == "auto":
        ok = {k: v["rmse"] for k, v in report["loo"].items()}
        if not ok:
            raise ValueError("could not fit either model: record more steps")
        kind = min(ok, key=ok.get)
    model = build(kind, rest, direction, defl, speed)
    fitted = model.speed_from_deflection(defl)
    report["fit_rmse"] = float(np.sqrt(np.mean((fitted - speed) ** 2)))
    report["chosen"] = kind
    return model, report
