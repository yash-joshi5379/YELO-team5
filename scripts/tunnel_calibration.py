"""One command for a tunnel calibration run: steps -> fit -> check.

  python -m scripts.tunnel_calibration path/to/teamX_..._vdas.csv                  # newest logs/arc_*.csv
  python -m scripts.tunnel_calibration path/to/..._vdas.csv logs/arc_X.csv

It runs, in order, the two scripts you could also run by hand (they are unchanged):
  1. scripts.steps_from_logger  - pairs the tunnel's speed with the Pi's angle on each steady step
  2. scripts.fit_calibration    - fits the curve, writes calibration/calibration.json
and then
  3. a check of the new calibration against the WHOLE run, as the marking would score it:
     the Pi's angles are fed through the same real-time filter wind_serial uses, sampled at
     each ground-truth time, and the squared error is averaged (MSE). It also refits without
     each step in turn and predicts that step (held-out error: the honest number), and shows
     the MSE for a few Kalman filter time constants.

The previous calibration.json is copied to calibration/calibration_before_<time>.json first,
so going back is just copying it over again.

Options passed through: --offset, --zero-speed, --min-plateau, --steady-std (step finding),
--model (fit). --tau sets the Kalman filter time constant saved in the calibration (default 0.1 s; the fit
script's own recommendation comes from steady speeds only and tends to be too slow). The calibration in
use was built by scripts.combine_runs instead, with a time constant of 0.2 s.
"""
import argparse
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

from scripts.steps_from_logger import find_offset, read_arc, read_vdas
from windcam.calibration import CAL_DIR, MODEL_PATH, build, load_model, save_model
from windcam.kalman import KalmanSpeedFilter

TAUS = [0.0, 0.05, 0.1, 0.2, 0.5]


def run(module, args):
    cmd = [sys.executable, "-m", module] + [str(a) for a in args]
    print(f"\n$ python -m {module} {' '.join(str(a) for a in args)}\n", flush=True)
    r = subprocess.run(cmd)
    if r.returncode != 0:
        raise SystemExit(f"{module} failed (exit {r.returncode}): see above. calibration.json was not changed"
                         if module.endswith("steps_from_logger") else f"{module} failed (exit {r.returncode})")


def filtered_at(model, tau, ta, ang, t_query):
    """Speed wind_serial would be sending at each t_query (Pi clock)."""
    f = KalmanSpeedFilter(model, tau_s=tau)
    vals = np.full(len(ta), np.nan)
    for i, (t, a) in enumerate(zip(ta, ang)):
        v = f.update(t, None if not np.isfinite(a) else float(a))
        if v is not None:
            vals[i] = v
    idx = np.searchsorted(ta, t_query, side="right") - 1
    out = np.where(idx >= 0, vals[np.clip(idx, 0, None)], np.nan)
    return np.where(np.isnan(out), 0.0, out)        # wind_serial sends 0 before the first detection


def uncertainty(step_sd, heldout_mse, whole_mse, floor=0.1):
    """Speed-dependent 1-std uncertainty from each step's held-out RMSE (floored at `floor`),
    scaled up if the whole run (which includes the changes between steps) scored worse."""
    groups = []                                   # steps within 0.5 m/s of each other (up and down passes) pooled
    for s, d in sorted(step_sd):
        if groups and s - groups[-1][-1][0] < 0.5:
            groups[-1].append((s, d))
        else:
            groups.append([(s, d)])
    by = {round(float(np.mean([s for s, _ in g])), 2): [d * d for _, d in g] for g in groups}
    sp = sorted(by)
    k = max(1.0, float(np.sqrt(whole_mse / heldout_mse))) if heldout_mse > 0 else 1.0
    sd = [round(max(float(np.sqrt(np.mean(by[s]))), floor) * k, 4) for s in sp]
    return {"speed_ms": [float(s) for s in sp], "std_ms": sd,
            "overall_std_ms": round(float(np.sqrt(max(heldout_mse, whole_mse))), 4),
            "method": "held-out RMSE per calibration step vs tunnel, interpolated by speed"}


def main():
    ap = argparse.ArgumentParser(description="Tunnel calibration in one go: steps, fit, check.")
    ap.add_argument("vdas", type=Path, help="WindTunnelLogger *_vdas.csv (ground truth)")
    ap.add_argument("arc", type=Path, nargs="?", help="Pi angle log (default: newest logs/arc_*.csv)")
    ap.add_argument("--name", default=None, help="name for the step files (default: tunnel_<vdas date_time>)")
    ap.add_argument("--offset", type=float, default=None, help="seconds to add to tunnel timestamps (default: auto)")
    ap.add_argument("--zero-speed", type=float, default=None, help="speed for the fan-off step (default: measured)")
    ap.add_argument("--min-plateau", type=float, default=None)
    ap.add_argument("--steady-std", type=float, default=None)
    ap.add_argument("--model", choices=["auto", "pchip", "power"], default="auto")
    ap.add_argument("--tau", type=float, default=0.1, help="Kalman filter time constant to save (default 0.1 s)")
    args = ap.parse_args()

    if not args.vdas.exists():
        raise SystemExit(f"No such file: {args.vdas}")
    arc = args.arc or max(Path("logs").glob("arc_*.csv"), key=lambda p: p.stat().st_mtime)
    if args.name:
        name = args.name
    else:
        parts = args.vdas.stem.split("_")             # teamX_YYYYMMDD_HHMMSS[_simulated]_vdas
        digits = [p for p in parts if p.isdigit()]
        name = "tunnel_" + "_".join(digits[:2]) if len(digits) >= 2 else f"tunnel_{datetime.now():%Y%m%d_%H%M%S}"
    steps_csv = CAL_DIR / f"{name}_steps.csv"

    # 1. steps
    sargs = [args.vdas, arc, "--name", name]
    for flag, v in (("--offset", args.offset), ("--zero-speed", args.zero_speed),
                    ("--min-plateau", args.min_plateau), ("--steady-std", args.steady_std)):
        if v is not None:
            sargs += [flag, v]
    run("scripts.steps_from_logger", sargs)

    # 2. fit (keep a copy of the old calibration first)
    old = None
    if MODEL_PATH.exists():
        backup = CAL_DIR / f"calibration_before_{datetime.now():%Y%m%d_%H%M%S}.json"
        shutil.copy2(MODEL_PATH, backup)
        old = load_model(backup)
        print(f"\nPrevious calibration saved as {backup}")
    run("scripts.fit_calibration", [steps_csv, "--model", args.model, "--tau", args.tau])

    # 3. check against the whole run
    print("\n" + "=" * 70 + "\nCHECK: new calibration against the whole run (as the marking scores it)\n" + "=" * 70)
    model = load_model()
    tv, gt, _ = read_vdas(args.vdas)
    ta, ang, _, _ = read_arc(arc)
    order = np.argsort(ta)
    ta, ang = ta[order], ang[order]
    if args.offset is None:
        off, _ = find_offset(tv, gt, ta, ang, 5.0)
    else:
        off = args.offset
    tq = tv + off
    inside = (tq >= ta[0]) & (tq <= ta[-1])
    tq, g = tq[inside], gt[inside]
    print(f"{inside.sum()} ground-truth readings inside the Pi log, time offset {off:+.2f} s")

    print("\nWhole-run MSE by Kalman filter time constant (lower is better):")
    res = {}
    for tau in TAUS:
        e = filtered_at(model, tau, ta, ang, tq) - g
        res[tau] = float(np.mean(e ** 2))
        print(f"  tau {tau:4.2f} s   MSE {res[tau]:.3f}" + ("   <- saved" if abs(tau - args.tau) < 1e-9 else ""))
    best = min(res, key=res.get)
    if best != args.tau and res[best] < 0.9 * res.get(args.tau, np.inf):
        print(f"  (tau {best:g} scored clearly better on this run; rerun with --tau {best:g} to use it)")

    if old is not None:
        e_old = filtered_at(old, args.tau, ta, ang, tq) - g
        print(f"\nPrevious calibration on the same run: MSE {np.mean(e_old ** 2):.3f}"
              f"   (only comparable if the camera/pendulum didn't move between runs)")

    # held-out: refit without each step, score that step's stretch
    import csv
    rows = list(csv.DictReader(open(steps_csv)))
    spd = np.array([float(r["speed_ms"]) for r in rows])
    defl = model.deflection(np.array([float(r["angle_mean_deg"]) for r in rows]))
    angle_at = np.interp(tq, ta[np.isfinite(ang)], ang[np.isfinite(ang)])
    print("\nHeld-out check (each step predicted by a curve fitted without it):")
    print(f"{'step':>4} {'speed':>7} {'MSE':>7} {'bias':>7}   tunnel's own noise (variance)")
    errs, step_sd = [], []
    for i, r in enumerate(rows):
        a, b = float(r["t_start"]), float(r["t_end"])
        w = (tq >= a) & (tq <= b)
        if not w.any():
            continue
        keep = np.arange(len(rows)) != i
        try:
            m = build(model.kind, model.rest_angle, model.direction, defl[keep], spd[keep]) \
                if i != int(np.argmin(spd)) else model     # the fan-off point anchors the curve: can't drop it
        except (ValueError, RuntimeError):
            continue
        p = np.maximum(m.speed_from_deflection(model.deflection(angle_at[w])), 0)
        e = p - g[w]
        errs += list(e)
        step_sd.append((float(spd[i]), float(np.sqrt(np.mean(e ** 2)))))
        print(f"{r['step']:>4} {spd[i]:7.3f} {np.mean(e ** 2):7.3f} {e.mean():+7.3f}   {g[w].var():.3f}"
              + ("   (fan off: kept, anchors the curve)" if i == int(np.argmin(spd)) else ""))
    if errs:
        print(f"  held-out MSE over all steady time: {np.mean(np.square(errs)):.3f}")
        whole = res.get(args.tau, res[best])
        unc = uncertainty(step_sd, float(np.mean(np.square(errs))), whole)
        model.info["uncertainty"] = unc
        save_model(model)
        print("\nUncertainty saved in calibration.json (1 std, m/s; wind_serial logs it with every value):")
        print("  " + "  ".join(f"{s:.1f} m/s: {d:.2f}" for s, d in zip(unc["speed_ms"], unc["std_ms"])))
        print(f"  overall {unc['overall_std_ms']:.2f} m/s")

    lo, hi = model.info.get("deflection_range", [0, 0])
    d_run = model.deflection(ang[np.isfinite(ang)])
    above = float(np.mean(d_run > hi + 1))
    if above > 0.01:
        print(f"\n!! {100 * above:.0f}% of frames swung past the highest calibrated step "
              f"({hi:.1f} deg): speeds there are extrapolated. Add a faster step next time.")
    gaps = np.diff(np.sort(spd))
    if len(gaps) and gaps.max() > 2.0:
        print(f"!! biggest gap between calibrated speeds is {gaps.max():.1f} m/s: add steps in between next time.")
    print(f"\nDone. wind_serial will use {MODEL_PATH} the next time it starts.")


if __name__ == "__main__":
    main()
