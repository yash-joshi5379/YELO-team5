"""Build calibration/fusion.json: the hue map for the Kalman filter's hue measurement.

  python -m scripts.build_fusion

Per-frame (deflection, hue) pairs from both calibration sessions, each session's hue shifted so its
no-wind hue matches the first session's, are binned and made monotone (windcam/fusion.py). It also
prints how far the two sessions' own maps disagree, in degrees of pendulum angle.
"""
import csv
from pathlib import Path

import numpy as np

from scripts.steps_from_logger import read_arc
from windcam.fusion import FUSION_PATH, FusionConfig, build_hue_map, save_fusion

SESSIONS = [  # Pi log stamp, steps file
    ("20261216_164358", "calibration/tunnel_20261216_164418_steps.csv"),
    ("20261217_092141_cut77", "calibration/tunnel_20261217_092213_cut77_steps.csv"),
]


def load_session(stamp, steps):
    rows = list(csv.DictReader(open(steps)))
    spd = np.array([float(r["speed_ms"]) for r in rows])
    ang = np.array([float(r["angle_mean_deg"]) for r in rows])
    hue = np.array([float(r["hue_mean_deg"]) for r in rows])
    ta, a, h, _ = read_arc(Path(f"logs/arc_{stamp}.csv"))
    o = np.argsort(ta)
    return dict(rest=float(ang[spd == 0].mean()), rest_hue=float(hue[spd == 0].mean()), ang=a[o], hue=h[o])


def main():
    runs = [load_session(*s) for s in SESSIONS]
    ref_hue = runs[0]["rest_hue"]
    maps, d_all, h_all = [], [], []
    for r in runs:
        d = r["ang"] - r["rest"]
        h = r["hue"] - (r["rest_hue"] - ref_hue)
        maps.append(build_hue_map(d, h))
        d_all.append(d)
        h_all.append(h)
    hmap = build_hue_map(np.concatenate(d_all), np.concatenate(h_all))
    grid = np.linspace(max(min(m.hue) for m in maps), min(max(m.hue) for m in maps), 100)
    diff = np.array([maps[0].deflection(x) - maps[1].deflection(x) for x in grid])
    print(f"Hue map: {len(hmap.hue)} points, hue {min(hmap.hue):.0f}..{max(hmap.hue):.0f} deg, "
          f"deflection {min(hmap.defl):.1f}..{max(hmap.defl):.1f} deg; the two sessions' maps "
          f"disagree by {np.sqrt(np.mean(diff ** 2)):.1f} deg RMS")
    save_fusion(FusionConfig(hmap, info={"sources": [s[0] for s in SESSIONS], "built_by": "scripts.build_fusion"}))
    print(f"Saved {FUSION_PATH}")


if __name__ == "__main__":
    main()
