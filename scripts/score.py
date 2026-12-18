"""Score a run: MSE and RMSE of our speeds against the tunnel, for ground truth 0-10 m/s and 2-10 m/s.

The marking scores only 2-10 m/s (with the fan off the tunnel reads 0.3-2.4 m/s instead of 0, so
readings below 2 m/s are unreliable); 0-10 m/s is printed alongside for comparison.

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
    keep = (g >= 0) & (g <= 10)                       # everything outside 0-10 m/s is left out of every number
    t, g, s = t[keep], g[keep], s[keep]
    if not len(g):
        raise SystemExit("No rows with ground truth between 0 and 10 m/s.")
    e = s - g
    print(f"{args.aligned.name}: {len(g)} rows with ground truth 0-10 m/s over {t.max() - t.min():.0f} s")
    for lo in (0, 2):
        k = g >= lo
        if not k.any():
            print(f"  {lo}-10 m/s: no rows")
            continue
        mse = float(np.mean(e[k] ** 2))
        print(f"  {lo}-10 m/s  n {k.sum():5d}  MSE {mse:.3f} (m/s)^2  RMSE {np.sqrt(mse):.3f} m/s  "
              f"bias {e[k].mean():+.3f} m/s (positive = we read high)")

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
    scored = g >= 2
    if scored.any():
        print(f"Uncertainty, 2-10 m/s (std from {src}): mean {sd[scored].mean():.2f} m/s; "
              f"error within 1 std {np.mean(z[scored] < 1):.0%} (ideal ~68%), "
              f"within 2 std {np.mean(z[scored] < 2):.0%} (ideal ~95%)")

    print("\nBy speed:")
    for lo, hi in ((0, 2), (2, 4), (4, 6), (6, 8), (8, 10)):
        k = (g >= lo) & ((g < hi) if hi < 10 else (g <= hi))
        if k.sum() > 5:
            print(f"  {lo:2d}-{hi:<2d} m/s  n {k.sum():6d}  MSE {np.mean(e[k] ** 2):6.3f}  bias {e[k].mean():+.3f}  "
                  f"mean std {sd[k].mean():.2f}")


if __name__ == "__main__":
    main()
