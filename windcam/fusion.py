"""Hue map for the Kalman filter's second measurement, the angle read from the hue.

The window in the pendulum shows the colour wheel behind it, so the hue seen through the window
also says how far the pendulum has swung. HueMap turns that hue into a deflection angle, which
KalmanSpeedFilter (windcam/kalman.py) uses as a second angle measurement next to the tilt.

The map is built from the calibration sessions' per-frame logs (scripts/build_fusion.py): the
deflection is binned, the median hue in each bin taken, and the result forced to be monotone
(hue falls as the pendulum swings further). It is saved in calibration/fusion.json.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

FUSION_PATH = Path(__file__).resolve().parent.parent / "calibration" / "fusion.json"


@dataclass
class HueMap:
    hue: list            # increasing hue (deg)
    defl: list           # deflection (deg) at each hue: decreasing

    def deflection(self, hue):
        return float(np.interp(hue, self.hue, self.defl))

    def slope(self, hue):
        """|d deflection / d hue| at this hue (deg of angle per deg of hue)."""
        h, d = np.asarray(self.hue), np.asarray(self.defl)
        i = int(np.clip(np.searchsorted(h, hue) - 1, 0, len(h) - 2))
        return abs((d[i + 1] - d[i]) / max(h[i + 1] - h[i], 1e-6))

    @property
    def rest_hue(self):
        """Hue with the pendulum at rest (deflection 0)."""
        h, d = np.asarray(self.hue), np.asarray(self.defl)
        return float(h[np.argmin(np.abs(d))])


def build_hue_map(defl, hue, bin_deg=1.5, min_frames=30):
    """Monotone hue map from per-frame (deflection, hue) pairs of one or more sessions."""
    defl, hue = np.asarray(defl, float), np.asarray(hue, float)
    ok = np.isfinite(defl) & np.isfinite(hue)
    defl, hue = defl[ok], hue[ok]
    edges = np.arange(-1.0, defl.max() + bin_deg, bin_deg)
    centres, meds = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        k = (defl >= a) & (defl < b)
        if k.sum() >= min_frames:
            centres.append(float(np.median(defl[k])))
            meds.append(float(np.median(hue[k])))
    meds = np.minimum.accumulate(np.array(meds))            # hue never rises with deflection
    keep = np.r_[True, np.diff(meds) < -1e-6]               # drop flat stretches: hue -> deflection is a function
    h, d = meds[keep][::-1], np.array(centres)[keep][::-1]
    return HueMap([float(x) for x in h], [float(x) for x in d])


@dataclass
class FusionConfig:
    hue_map: HueMap
    sigma_hue: float = 1.0               # deg of hue: hue noise used until the start-up re-zero measures it
    info: dict = field(default_factory=dict)

    def to_dict(self):
        return {"hue_map": {"hue": self.hue_map.hue, "deflection": self.hue_map.defl},
                "sigma_hue": self.sigma_hue, "info": self.info}

    @staticmethod
    def from_dict(d):
        return FusionConfig(HueMap(d["hue_map"]["hue"], d["hue_map"]["deflection"]), d.get("sigma_hue", 1.0),
                            d.get("info", {}))


def save_fusion(cfg: FusionConfig, path=FUSION_PATH):
    with open(path, "w") as f:
        json.dump(cfg.to_dict(), f, indent=1)


def load_fusion(path=FUSION_PATH) -> FusionConfig:
    if not Path(path).exists():
        raise SystemExit(f"No hue map at {path}: run python -m scripts.build_fusion")
    with open(path) as f:
        return FusionConfig.from_dict(json.load(f))
