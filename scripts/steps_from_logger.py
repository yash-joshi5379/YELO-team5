"""Turn a tunnel run into calibration steps: WindTunnelLogger ground truth + the Pi's angle log.

  python -m scripts.steps_from_logger path/to/teamX_..._vdas.csv                # newest logs/arc_*.csv
  python -m scripts.steps_from_logger path/to/..._vdas.csv logs/arc_X.csv --name tunnel1
  then:  python -m scripts.fit_calibration calibration/tunnel1_steps.csv

During the run the laptop logs the true speed (vdas.csv, laptop clock) and the Pi logs the
pendulum angle (scripts.arc_stream --log, Pi clock). This script:
  1. finds the time offset between the two logs (clocks differ, and the pendulum and the
     tunnel's pressure sensor both lag a little) by cross-correlating their changes;
  2. finds the stretches where the pendulum was steady (the plateaus between speed steps);
  3. pairs each plateau's mean angle with the mean true speed over the same time;
  4. writes calibration/<name>_steps.csv (one row per steady step) and _raw.csv (every frame),
     which scripts.fit_calibration and scripts.combine_runs fit.

Fan off: the tunnel never reads 0. Its speed comes from a pressure that wobbles by a pascal
or so around zero, so with the fan off it reports about 0.9-2 m/s. Because the score is
against what the tunnel reports, the fan-off step keeps that measured value (--zero-speed
overrides it).
"""
import argparse
import csv
from datetime import datetime
from pathlib import Path

import numpy as np

from windcam.calibration import CAL_DIR

GRID = 0.05     # s, resampling step for the offset search


def read_vdas(path):
    t, s, pa = [], [], []
    for r in csv.DictReader(open(path)):
        t.append(float(r["timestamp_epoch"]))
        s.append(float(r["value_raw_mps"]))
        pa.append(float(r.get("pa_corrected") or "nan"))
    return np.array(t), np.array(s), np.array(pa)


def read_arc(path):
    t, a, h, n = [], [], [], []
    for r in csv.DictReader(open(path)):
        t.append(float(r["t_unix"]))
        a.append(float(r["angle_deg"]) if r["angle_deg"] else np.nan)
        h.append(float(r["hue_deg"]) if r.get("hue_deg") else np.nan)
        n.append(int(r.get("n_arcs") or 0))
    return np.array(t), np.array(a), np.array(h), np.array(n)


def binned_median(t, x, edges):
    idx = np.digitize(t, edges) - 1
    out = np.full(len(edges) - 1, np.nan)
    for i in np.unique(idx):
        if 0 <= i < len(out):
            v = x[idx == i]
            v = v[np.isfinite(v)]
            if len(v):
                out[i] = np.median(v)
    return out


def fill_nan(x):
    ok = np.isfinite(x)
    if not ok.any():
        return x
    return np.interp(np.arange(len(x)), np.flatnonzero(ok), x[ok])


def smooth(x, n):
    return np.convolve(x, np.ones(n) / n, mode="same") if n > 1 else x


def find_offset(tv, sv, ta, ang, max_lag):
    """Seconds to ADD to the tunnel's timestamps to put them on the Pi's time axis
    (positive: the pendulum's response shows up later than the tunnel's)."""
    t0, t1 = max(tv[0], ta[0]) + 1, min(tv[-1], ta[-1]) - 1
    edges = np.arange(t0, t1, GRID)
    tc = edges[:-1] + GRID / 2
    a = fill_nan(binned_median(ta, ang, edges))
    rest = np.nanpercentile(a, 5)
    sign = 1 if np.nanpercentile(a, 95) - rest >= rest - np.nanpercentile(a, 1) else -1
    pi = np.tan(np.radians(np.clip(sign * (a - rest), 0, 85)))          # ~ drag ~ pressure
    gt = np.interp(tc, tv, sv) ** 2                                     # ~ pressure
    n = int(1.0 / GRID)
    dp, dg = np.diff(smooth(pi, n)), np.diff(smooth(gt, n))
    dp, dg = (dp - dp.mean()) / (dp.std() + 1e-12), (dg - dg.mean()) / (dg.std() + 1e-12)
    lags = np.arange(-int(max_lag / GRID), int(max_lag / GRID) + 1)
    cc = []
    for k in lags:
        if k >= 0:
            cc.append(np.mean(dp[k:] * dg[:len(dg) - k]))
        else:
            cc.append(np.mean(dp[:k] * dg[-k:]))
    cc = np.array(cc)
    best = int(np.argmax(cc))
    return float(lags[best] * GRID), float(cc[best])


def find_plateaus(ta, ang, bin_s, win_s, std_max, min_s, trim_s, slope_max=0.25):
    """Stretches where the angle is steady: small scatter AND no trend (a slow ramp between
    two speeds has small scatter too, so the slope test is what keeps the steps apart)."""
    edges = np.arange(ta[0], ta[-1], bin_s)
    med = binned_median(ta, ang, edges)
    n = max(2, int(round(win_s / bin_s)))
    x = np.arange(n) * bin_s
    steady = np.zeros(len(med), bool)
    for i in range(len(med) - n + 1):
        w = med[i:i + n]
        if np.isfinite(w).all() and w.std() < std_max and abs(np.polyfit(x, w, 1)[0]) < slope_max:
            steady[i:i + n] = True
    runs, i = [], 0
    while i < len(steady):
        if steady[i]:
            j = i
            while j < len(steady) and steady[j]:
                j += 1
            a, b = edges[i] + trim_s, edges[j]
            if b - a >= min_s:
                runs.append((a, b))
            i = j
        else:
            i += 1
    return runs


def main():
    ap = argparse.ArgumentParser(description="Calibration steps from a WindTunnelLogger vdas.csv and a Pi angle log.")
    ap.add_argument("vdas", type=Path, help="WindTunnelLogger *_vdas.csv (ground truth)")
    ap.add_argument("arc", type=Path, nargs="?", help="Pi angle log (default: newest logs/arc_*.csv)")
    ap.add_argument("--name", default=None, help="output name (default: tunnel_<date>_<time>)")
    ap.add_argument("--offset", type=float, default=None,
                    help="seconds to add to the tunnel timestamps (default: found automatically)")
    ap.add_argument("--max-lag", type=float, default=5.0, help="largest offset searched, s")
    ap.add_argument("--min-plateau", type=float, default=4.0, help="shortest steady stretch used, s")
    ap.add_argument("--steady-std", type=float, default=0.4, help="max angle std (deg) over 2 s to count as steady")
    ap.add_argument("--trim", type=float, default=1.0, help="s dropped from the start of each plateau")
    ap.add_argument("--zero-speed", type=float, default=None,
                    help="speed to use for the fan-off step (default: what the tunnel reported)")
    args = ap.parse_args()

    arc = args.arc or max(Path("logs").glob("arc_*.csv"), key=lambda p: p.stat().st_mtime)
    tv, sv, pa = read_vdas(args.vdas)
    ta, ang, hue, narcs = read_arc(arc)
    print(f"tunnel: {args.vdas}  {len(tv)} readings over {tv[-1] - tv[0]:.0f} s")
    print(f"pi:     {arc}  {len(ta)} frames over {ta[-1] - ta[0]:.0f} s, "
          f"pendulum found in {100 * np.isfinite(ang).mean():.1f}%")
    ov = min(tv[-1], ta[-1]) - max(tv[0], ta[0])
    if ov < 20:
        raise SystemExit(f"The logs overlap by only {ov:.0f} s: wrong files, or one clock is far off "
                         f"(Pi starts {ta[0] - tv[0]:+.0f} s from the tunnel log). Use --offset.")

    if args.offset is None:
        off, score = find_offset(tv, sv, ta, ang, args.max_lag)
        print(f"time offset: tunnel + {off:+.2f} s = pi   (match score {score:.2f}; "
              f"{'good' if score > 0.5 else 'weak: check with --offset'})")
    else:
        off = args.offset
        print(f"time offset: {off:+.2f} s (given)")
    tvs = tv + off

    runs = find_plateaus(ta, ang, 0.25, 2.0, args.steady_std, args.min_plateau, args.trim)
    steps = []
    for a, b in runs:
        a, b = max(a, tvs[0]), min(b, tvs[-1])        # only the part the tunnel log covers
        if b - a < args.min_plateau:
            continue
        mv = (tvs >= a) & (tvs < b)
        if mv.sum() < 0.6 * (b - a) * len(tv) / (tv[-1] - tv[0]):
            continue                                   # no ground truth for (most of) this stretch
        m = (ta >= a) & (ta < b)
        A = ang[m]
        ok = np.isfinite(A)
        if ok.mean() < 0.8:
            continue
        steps.append(dict(t_start=a, t_end=b, speed=float(sv[mv].mean()), speed_std=float(sv[mv].std()),
                          pa=float(np.nanmean(pa[mv])), angle=float(np.mean(A[ok])), angle_std=float(np.std(A[ok])),
                          angle_med=float(np.median(A[ok])),
                          drift=float(np.polyfit(ta[m][ok] - a, A[ok], 1)[0] * (b - a)) if ok.sum() > 2 else 0.0,
                          hue=float(np.nanmean(hue[m])), hue_std=float(np.nanstd(hue[m])),
                          found=float(ok.mean()), n=int(m.sum()), mask=m))
    if not steps:
        raise SystemExit("No steady stretches with ground truth found: try --min-plateau 3 or --steady-std 0.6.")

    # the slowest step is fan-off; give it the measured (or requested) speed
    zero_i = int(np.argmin([s["speed"] for s in steps]))
    if args.zero_speed is not None:
        steps[zero_i]["speed"] = args.zero_speed

    name = args.name or "tunnel_" + datetime.fromtimestamp(ta[0]).strftime("%Y%m%d_%H%M%S")
    CAL_DIR.mkdir(exist_ok=True)
    sp, rp = CAL_DIR / f"{name}_steps.csv", CAL_DIR / f"{name}_raw.csv"
    with open(sp, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["step", "speed_ms", "angle_mean_deg", "angle_std_deg", "angle_median_deg", "drift_deg",
                    "hue_mean_deg", "hue_std_deg", "found_frac", "n_frames", "t_start", "t_end",
                    "speed_std_ms", "pa_mean"])
        for i, s in enumerate(steps, 1):
            w.writerow([i, f"{s['speed']:.4f}", f"{s['angle']:.4f}", f"{s['angle_std']:.4f}", f"{s['angle_med']:.4f}",
                        f"{s['drift']:.4f}", f"{s['hue']:.2f}", f"{s['hue_std']:.2f}", f"{s['found']:.3f}", s["n"],
                        f"{s['t_start']:.3f}", f"{s['t_end']:.3f}", f"{s['speed_std']:.4f}", f"{s['pa']:.2f}"])
    with open(rp, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t_unix", "step", "speed_ms", "angle_deg", "hue_deg", "n_arcs"])
        for i, s in enumerate(steps, 1):
            for k in np.flatnonzero(s["mask"]):
                w.writerow([f"{ta[k]:.4f}", i, f"{s['speed']:.4f}",
                            "" if not np.isfinite(ang[k]) else f"{ang[k]:.3f}",
                            "" if not np.isfinite(hue[k]) else f"{hue[k]:.2f}", narcs[k]])

    print(f"\n{'step':>4} {'from':>7} {'len':>5} {'speed':>7} {'+-':>5} {'Pa':>6} {'angle':>8} {'+-':>5} {'drift':>6} {'hue':>6}")
    for i, s in enumerate(steps, 1):
        print(f"{i:>4} {s['t_start'] - ta[0]:7.1f} {s['t_end'] - s['t_start']:5.1f} {s['speed']:7.3f} "
              f"{s['speed_std']:5.2f} {s['pa']:6.1f} {s['angle']:+8.3f} {s['angle_std']:5.2f} {s['drift']:+6.2f} {s['hue']:6.1f}"
              + ("   <- fan off" if i - 1 == zero_i else ""))
    big = [i for i, s in enumerate(steps, 1) if abs(s["drift"]) > 0.5]
    if big:
        print(f"!! angle drifted more than 0.5 deg during step(s) {big}: speed may not have settled")
    print(f"\nWrote {sp} and {rp}\nNext: python -m scripts.fit_calibration {sp}")


if __name__ == "__main__":
    main()
