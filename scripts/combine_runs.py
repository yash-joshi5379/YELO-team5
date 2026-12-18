"""Final calibration from several tunnel sessions: the average of each session's curve.

  python -m scripts.combine_runs \
      --run calibration/tunnel_runs/team5_20261216_164418 20261216_164358 calibration/tunnel_20261216_164418_steps.csv \
      --run calibration/tunnel_runs/team5_20261217_092213_cut77 20261217_092141_cut77 calibration/tunnel_20261217_092213_cut77_steps.csv

The calibration in use is built from these two sessions (2026-12-16 16:44 and 2026-12-17 09:22); both
mountings deflect 17.8-18.0 deg at 3 m/s.
(The 2026-12-17 run is cut at 77 s - the _cut77 copies - because the pendulum then started turning in
the tunnel through a mechanical fault outside our rig.)

Each --run is: the logger's file prefix (…_vdas.csv and …_student.csv), the Pi's log stamp
(logs/arc_<stamp>.csv and logs/wind_<stamp>.csv), and that session's steps file
(scripts.steps_from_logger, with --zero-speed 0).

Why: the pendulum's response changes a little every time the rig is mounted (2026-12-16: up to
5 deg more swing at 3 m/s in the second mounting, most likely different friction at the pivot).
A curve fitted to one mounting scored MSE ~0.34 on the other; the average of the two curves scores
~0.13-0.17 on both, so it is the safest choice for a new mounting (the demo).

Each session's curve is built from its own steps (pchip, physics-shaped low end) in deflection
from that session's no-wind angle; the curves are averaged with equal weight, at each deflection over
the sessions whose steps reach it. An earlier leave-one-session-out test, over three sessions (each
predicted from the others' average; the third session is not in this repo), scored MSE 0.249 / 0.273 /
0.307: the honest estimate for a new mounting. The calibration in use averages the two sessions above. The uncertainty
(1 std) is the RMS error of the averaged curve over every ground-truth reading of all sessions
(each replayed exactly as the logger scored it, using the Pi/laptop clock offset measured from
the values sent vs received), binned by the speed we output, so it includes the mounting-to-mounting
difference. Writes calibration/calibration.json (old one backed up).
"""
import argparse
import csv
import shutil
from datetime import datetime
from pathlib import Path

import numpy as np

from scripts.steps_from_logger import read_arc, read_vdas
from windcam.calibration import CAL_DIR, MODEL_PATH, SpeedModel, build, save_model
from windcam.kalman import replay as replay_frames

TAU = 0.2   # Kalman filter time constant saved in the calibration: best on the demo protocol (0.1 s: MSE +0.01-0.02)
SPEED_BINS = [0, 1, 3, 5, 7, 9, 11, 20]


def clock_offset(student_csv, wind_csv):
    """Seconds to add to laptop time to get Pi time: match the values sent (Pi) to those received."""
    s = list(csv.DictReader(open(student_csv)))
    st = np.array([float(r["timestamp_epoch"]) for r in s])
    sv = np.array([float(r["value_raw_mps"]) for r in s])
    raw = open(wind_csv, "rb").read().split(b"\x00")[0].decode()     # ignore a tail lost in a power cut
    w = [l.split(",") for l in raw.splitlines()[1:] if l.count(",") == 3]
    wt = np.array([float(r[0]) for r in w])
    wv = np.array([float(r[1]) for r in w])
    best = min((np.mean(np.abs(np.interp(st + o, wt, wv) - sv)), o) for o in np.arange(-5, 5, 0.005))
    return float(best[1])


def replay(model, ta, ang, hue, tq):
    """Speed wind_serial would have been sending at each tq: tilt + hue through the Kalman filter,
    after the same 3 s fan-off re-zero it does at start-up."""
    v = replay_frames(model, TAU, ta, ang, hue)
    idx = np.searchsorted(ta, tq, side="right") - 1
    return np.nan_to_num(np.where(idx >= 0, v[np.clip(idx, 0, None)], np.nan))   # 0 before the first detection


def main():
    ap = argparse.ArgumentParser(description="Average the calibration curves of several tunnel sessions.")
    ap.add_argument("--run", nargs=3, action="append", required=True, metavar=("LOGGER_PREFIX", "PI_STAMP", "STEPS"))
    args = ap.parse_args()

    runs = []
    for prefix, stamp, steps in args.run:
        rows = list(csv.DictReader(open(steps)))
        spd = np.array([float(r["speed_ms"]) for r in rows])
        ang_steps = np.array([float(r["angle_mean_deg"]) for r in rows])
        if not (spd == 0).any():
            raise SystemExit(f"{steps} has no 0 m/s step: make it with steps_from_logger --zero-speed 0")
        rest = float(ang_steps[spd == 0].mean())
        curve = build("pchip", 0.0, 1, ang_steps - rest, spd)
        tv, gt, _ = read_vdas(Path(prefix + "_vdas.csv"))
        ta, ang, hue, _ = read_arc(Path(f"logs/arc_{stamp}.csv"))
        o = np.argsort(ta)
        clk = clock_offset(prefix + "_student.csv", f"logs/wind_{stamp}.csv")
        runs.append(dict(name=Path(prefix).name, rest=rest, curve=curve, tv=tv, gt=gt, ta=ta[o], ang=ang[o],
                         hue=hue[o], clk=clk))
        print(f"{Path(prefix).name}: {len(rows)} steps, no-wind angle {rest:+.2f} deg, clock offset {clk:+.3f} s")

    # at each deflection, average only the sessions whose steps reach that far (a session with no fast
    # steps would otherwise pull the top of the curve with a straight-line extrapolation)
    tops = [float(np.asarray(r["curve"].points)[-1, 0]) for r in runs]
    xs = np.unique(np.concatenate([[0.0], np.linspace(0.3, max(tops), 160)]))
    curves = np.array([r["curve"].speed_from_deflection(xs) for r in runs])
    covered = np.array([xs <= t + 1e-9 for t in tops])
    ys = (curves * covered).sum(axis=0) / covered.sum(axis=0)
    ys = np.maximum.accumulate(ys)
    pts = [[float(x), float(y)] for x, y in zip(xs, ys)]

    # score on every reading of every session, as the logger did
    print(f"\n{'session':32s} {'MSE':>6} {'RMSE':>6} {'bias':>6}   MSE with that session's own curve")
    pred, true = [], []
    for r in runs:
        tq = r["tv"] + r["clk"]
        ins = (tq >= r["ta"][0] + 5) & (tq <= r["ta"][-1])
        m = SpeedModel("pchip", r["rest"], 1, pts)
        p = replay(m, r["ta"], r["ang"], r["hue"], tq[ins])
        own = replay(SpeedModel("pchip", r["rest"], 1, r["curve"].points), r["ta"], r["ang"], r["hue"], tq[ins])
        e = p - r["gt"][ins]
        pred.append(p)
        true.append(r["gt"][ins])
        print(f"{r['name']:32s} {np.mean(e ** 2):6.3f} {np.sqrt(np.mean(e ** 2)):6.3f} {e.mean():+6.2f}   "
              f"{np.mean((own - r['gt'][ins]) ** 2):.3f}")
    p, g = np.concatenate(pred), np.concatenate(true)

    centres, sds = [], []
    for lo, hi_ in zip(SPEED_BINS[:-1], SPEED_BINS[1:]):
        k = (p >= lo) & (p < hi_)
        if k.sum() >= 20:
            centres.append(round(float(np.mean(p[k])), 2))
            sds.append(round(max(float(np.sqrt(np.mean((p[k] - g[k]) ** 2))), 0.1), 4))
    unc = {"speed_ms": centres, "std_ms": sds, "overall_std_ms": round(float(np.sqrt(np.mean((p - g) ** 2))), 4),
           "method": "RMS error of the averaged curve over all readings of all sessions, binned by output speed"}
    model = SpeedModel("pchip", runs[-1]["rest"], 1, pts)
    sd = np.array([model.std(v) for v in p])
    z = np.abs(p - g) / sd
    print(f"\nUncertainty (1 std): " + "  ".join(f"{c:.1f} m/s: {s:.2f}" for c, s in zip(centres, sds)))
    print(f"  error within 1 std {np.mean(z < 1):.0%} (ideal ~68%), within 2 std {np.mean(z < 2):.0%} (ideal ~95%)")

    model.info = {"method": "equal-weight average of per-session pchip curves (scripts.combine_runs)",
                  "sources": [r["name"] for r in runs], "speed_range": [0.0, float(ys[-1])],
                  "deflection_range": [0.0, float(xs[-1])], "kalman_tau_s": TAU, "uncertainty": unc}
    if MODEL_PATH.exists():
        backup = CAL_DIR / f"calibration_before_{datetime.now():%Y%m%d_%H%M%S}.json"
        shutil.copy2(MODEL_PATH, backup)
        print(f"\nPrevious calibration saved as {backup}")
    save_model(model)
    print(f"Saved {MODEL_PATH}: wind_serial uses it from its next start (its re-zero sets the no-wind angle).")


if __name__ == "__main__":
    main()
