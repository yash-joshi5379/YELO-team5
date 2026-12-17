"""Score a run the way the marking does: MSE and RMSE of our speeds against the tunnel.

  python -m scripts.score path/to/teamX_..._aligned.csv
  python -m scripts.score path/to/..._aligned.csv --wind logs/wind_X.csv   # std from the Pi's log

Uses the rows of WindTunnelLogger's _aligned.csv that have both a ground-truth and a student value.
Also checks the uncertainty: how often the error is within 1 and 2 standard deviations (ideal
about 68% and 95%). The std of each value is taken from the Pi's wind log if given (nearest
row in time; assumes the Pi's and laptop's clocks agree to well under a second), otherwise
from calibration/calibration.json at that speed (same thing if the calibration hasn't changed).
"""
import argparse
import csv
from pathlib import Path

import numpy as np

from windcam.calibration import MODEL_PATH, load_model


def main():
    ap = argparse.ArgumentParser(description="MSE / RMSE of a run from WindTunnelLogger's _aligned.csv")
    ap.add_argument("aligned", type=Path)
    ap.add_argument("--wind", type=Path, default=None, help="Pi log logs/wind_<time>.csv (for the std)")
    ap.add_argument("--calibration", type=Path, default=MODEL_PATH)
    args = ap.parse_args()

    t, g, s = [], [], []
    with open(args.aligned, newline="") as f:
        for r in csv.DictReader(f):
            gv, sv = (r.get("ground_truth_mps") or "").strip(), (r.get("student_mps") or "").strip()
            if gv and sv:
                t.append(float(r["timestamp_epoch"]))
                g.append(float(gv))
                s.append(float(sv))
    if not g:
        raise SystemExit("No rows with both ground truth and student values: was the Pi sending during logging?")
    t, g, s = map(np.array, (t, g, s))
    e = s - g
    mse = float(np.mean(e ** 2))
    print(f"{args.aligned.name}: {len(g)} rows over {t.max() - t.min():.0f} s")
    print(f"  MSE  {mse:.3f} (m/s)^2")
    print(f"  RMSE {np.sqrt(mse):.3f} m/s")
    print(f"  bias {e.mean():+.3f} m/s (positive = we read high)")
    print(f"  ground truth {g.min():.1f} - {g.max():.1f} m/s")

    if args.wind:
        wt, wsd = [], []
        with open(args.wind, newline="") as f:
            for r in csv.DictReader(f):
                if r.get("std_ms"):
                    wt.append(float(r["t_unix"]))
                    wsd.append(float(r["std_ms"]))
        if not wt:
            raise SystemExit(f"{args.wind} has no std_ms column")
        wt, wsd = np.array(wt), np.array(wsd)
        idx = np.clip(np.searchsorted(wt, t), 0, len(wt) - 1)
        sd, src = wsd[idx], args.wind.name
    else:
        m = load_model(args.calibration)
        sd, src = np.array([m.std(v) for v in s]), args.calibration.name
    z = np.abs(e) / np.maximum(sd, 1e-6)
    print(f"Uncertainty (std from {src}): mean {sd.mean():.2f} m/s; error within 1 std {np.mean(z < 1):.0%} "
          f"(ideal ~68%), within 2 std {np.mean(z < 2):.0%} (ideal ~95%)")

    print("\nBy speed:")
    for lo, hi in ((0, 3), (3, 6), (6, 9), (9, 20)):
        k = (g >= lo) & (g < hi)
        if k.sum() > 5:
            print(f"  {lo:2d}-{hi:<2d} m/s  n {k.sum():6d}  MSE {np.mean(e[k] ** 2):6.3f}  bias {e[k].mean():+.3f}  "
                  f"mean std {sd[k].mean():.2f}")


if __name__ == "__main__":
    main()
