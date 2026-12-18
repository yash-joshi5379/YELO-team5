"""Fit wind speed against pendulum angle from a calibration recording.

  python -m scripts.fit_calibration                                 # newest calibration/*_steps.csv
  python -m scripts.fit_calibration calibration/cal_X_steps.csv     # specific file(s); several are combined
  python -m scripts.fit_calibration --model power --exclude 4 7     # force a model, drop steps 4 and 7

Writes calibration/calibration.json (used by scripts.wind_serial) and a plot
next to the steps file. Prints:
  - leave-one-out error of each model: each step predicted by a fit made
    without it. This is the honest estimate of the error on new speeds.
  - the error per camera frame for several Kalman filter time constants, from the raw
    file, and the time constant it recommends (saved in calibration.json).
"""
import argparse
import csv
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from windcam.calibration import CAL_DIR, MODEL_PATH, fit_steps, build, save_model  # noqa: E402
from windcam.kalman import KalmanSpeedFilter, rezero_from_log  # noqa: E402

TAUS = [0.0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0]


def read_steps(paths, exclude):
    rows = []
    for p in paths:
        for r in csv.DictReader(open(p)):
            if r.get("angle_mean_deg") in ("", None):
                continue
            r["_file"] = p
            if int(r["step"]) in exclude and len(paths) == 1:
                continue
            rows.append(r)
    return rows


def read_raw(steps_path):
    raw = Path(str(steps_path).replace("_steps.csv", "_raw.csv"))
    if not raw.exists():
        return {}
    by_step = {}
    for r in csv.DictReader(open(raw)):
        by_step.setdefault((str(steps_path), int(r["step"])), []).append(
            (float(r["t_unix"]), float(r["angle_deg"]) if r["angle_deg"] else None,
             float(r["hue_deg"]) if r.get("hue_deg") else None, float(r["speed_ms"])))
    return by_step


def zero_frames(raws):
    """Per steps file: (t, angle, hue) of its fan-off (0 m/s) step, for the filter's start-up re-zero.
    A file with no 0 m/s step is left out: its filter keeps the default noise levels and no-wind hue,
    as wind_serial does when its start-up re-zero is not accepted."""
    out = {}
    for f in {k[0] for k in raws}:
        zero = [k for k in raws if k[0] == f and raws[k][0][3] == 0.0]
        if zero:
            fr = sorted(raws[zero[0]])
            out[f] = tuple(np.array([np.nan if x[i] is None else x[i] for x in fr], float) for i in range(3))
    return out


def main():
    ap = argparse.ArgumentParser(description="Fit wind speed against pendulum angle.")
    ap.add_argument("steps", nargs="*", type=Path, help="calibration *_steps.csv file(s)")
    ap.add_argument("--model", choices=["auto", "pchip", "power"], default="auto")
    ap.add_argument("--exclude", type=int, nargs="*", default=[], help="step numbers to leave out (single file)")
    ap.add_argument("--tau", type=float, default=None, help="Kalman filter time constant to save (default: recommended)")
    ap.add_argument("--out", type=Path, default=MODEL_PATH)
    args = ap.parse_args()

    paths = args.steps or [max(CAL_DIR.glob("*_steps.csv"), key=lambda p: p.stat().st_mtime)]
    rows = read_steps(paths, set(args.exclude))
    if len(rows) < 3:
        raise SystemExit(f"Only {len(rows)} usable steps in {', '.join(map(str, paths))}: record at least 3 "
                         f"(including 0 m/s), ideally 8 or more.")
    speed = np.array([float(r["speed_ms"]) for r in rows])
    angle = np.array([float(r["angle_mean_deg"]) for r in rows])
    astd = np.array([float(r["angle_std_deg"]) for r in rows])

    model, rep = fit_steps(speed, angle, args.model)
    defl = model.deflection(angle)
    print(f"{len(rows)} steps from {', '.join(map(str, paths))}")
    if not rep["has_zero_step"]:
        print("!! no 0 m/s step: the no-wind angle is guessed from the slowest step, and the Kalman filter "
              "check below runs without the start-up re-zero. Record one if you can.")
    print(f"no-wind angle {rep['rest_angle_deg']:+.3f} deg; wind swings the angle "
          f"{'positive' if rep['direction'] > 0 else 'negative'}\n")
    print(f"{'step':>4} {'speed':>8} {'angle':>9} {'+-':>6} {'deflect':>8} {'fitted':>8} {'error':>7}")
    fitted = model.speed_from_deflection(defl)
    for r, s, a, sd, d, fv in zip(rows, speed, angle, astd, defl, fitted):
        print(f"{r['step']:>4} {s:8.3f} {a:+9.3f} {sd:6.3f} {d:+8.3f} {fv:8.3f} {fv - s:+7.3f}")

    print("\nLeave-one-out error (each step predicted without it):")
    for k, v in rep["loo"].items():
        print(f"  {k:6s} RMSE {v['rmse']:.3f} m/s" + ("   <- chosen" if k == rep["chosen"] else ""))
    if model.kind == "power":
        print(f"  power model: speed = {model.a:.4f} * tan(deflection)^{model.p:.3f}   (theory: p ~ 0.5)")
    moved = defl > 0.5
    if moved.any() and (~moved & (speed > 0)).any():
        print(f"!! the pendulum barely moved below {speed[moved].min():g} m/s: speeds below that can't be told apart")

    # Kalman filter: per-frame error on the raw recordings for each time constant
    raws = {}
    for p in paths:
        raws.update(read_raw(p))
    keep = {(str(r["_file"]), int(r["step"])) for r in rows}
    series = [(k[0], v) for k, v in raws.items() if k in keep]
    zeros = zero_frames(raws)
    rec_tau = args.tau
    info = {"sources": [str(p) for p in paths], "n_steps": len(rows), "loo": rep["loo"], "fit_rmse": rep["fit_rmse"],
            "speed_range": [float(speed.min()), float(speed.max())],
            "deflection_range": [float(defl.min()), float(defl.max())]}
    if series:
        print("\nError per frame against the reference speed, by Kalman filter time constant (steady speeds):")
        res = {}
        for tau in TAUS:
            err = []
            for src, frames in series:
                f = KalmanSpeedFilter(model, tau_s=tau)
                if src in zeros:
                    rezero_from_log(f, *zeros[src])              # as wind_serial does at start-up, fan off
                t0 = frames[0][0]
                warmup = min(3 * tau, 0.5 * (frames[-1][0] - t0))   # the filter starts from one noisy frame
                for t, a, h, s in frames:
                    v = f.update(t, a, h)
                    if v is not None and t - t0 >= warmup:
                        err.append(v - s)
            res[tau] = float(np.sqrt(np.mean(np.square(err))))
            print(f"  tau {tau:4.2f} s   RMSE {res[tau]:.4f} m/s")
        best = min(res.values())
        if rec_tau is None:   # quickest time constant within 5 % of the best: follows speed changes better
            rec_tau = min(t for t, e in res.items() if e <= best * 1.05)
            print(f"  recommended tau = {rec_tau:g} s (shortest within 5% of the best; steady-speed data "
                  f"rewards a long time constant, but in a real test the speed changes: keep tau well below how fast it changes)")
        info["kalman_tau_rmse"] = {str(k): v for k, v in res.items()}
    info["kalman_tau_s"] = 0.1 if rec_tau is None else rec_tau
    model.info = info
    save_model(model, args.out)
    print(f"\nSaved {args.out}  (model: {model.kind}, Kalman filter tau {info['kalman_tau_s']:g} s)")

    # plot
    other = [k for k in ("pchip", "power") if k != model.kind]
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    xs = np.linspace(min(0, defl.min()), defl.max() * 1.1 + 0.5, 300)
    ax[0].errorbar(defl, speed, xerr=astd, fmt="o", color="#333", ms=4, label="calibration steps")
    ax[0].plot(xs, model.speed_from_deflection(xs), color="#c0504d", label=f"{model.kind} (chosen)")
    for k in other:
        try:
            ax[0].plot(xs, build(k, model.rest_angle, model.direction, defl, speed).speed_from_deflection(xs),
                       "--", color="#4a6fa5", label=k)
        except (ValueError, RuntimeError):
            pass
    ax[0].set_xlabel("deflection from no-wind angle (deg)")
    ax[0].set_ylabel("wind speed (m/s)")
    ax[0].legend()
    ax[1].axhline(0, color="#999", lw=0.8)
    ax[1].plot(speed, fitted - speed, "o", color="#c0504d", label="fit error")
    loo = rep["loo"].get(model.kind, {}).get("errors")
    if loo and len(loo) == len(speed):
        ax[1].plot(speed, loo, "x", color="#4a6fa5", label="leave-one-out error")
    ax[1].set_xlabel("reference speed (m/s)")
    ax[1].set_ylabel("predicted - reference (m/s)")
    ax[1].legend()
    for a in ax:
        a.grid(alpha=0.3)
    plt.tight_layout()
    png = Path(str(paths[0]).replace("_steps.csv", "_fit.png"))
    plt.savefig(png, dpi=80)
    print(f"Plot: {png}")


if __name__ == "__main__":
    main()
