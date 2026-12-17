"""Plot an arc_stream CSV log: angle and hue over time, and hue against angle.

  python -m scripts.plot_log                    # newest logs/arc_*.csv
  python -m scripts.plot_log logs/arc_X.csv     # a specific log

Saves <log name>.png next to the CSV and prints a summary.
"""
import argparse
import csv
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("log", nargs="?", type=Path)
    args = ap.parse_args()
    path = args.log or max(Path("logs").glob("arc_*.csv"), key=lambda p: p.stat().st_mtime)

    rows = list(csv.DictReader(open(path)))
    col = lambda k: np.array([float(r[k]) if r[k] else np.nan for r in rows])
    t = col("t_unix")
    t -= t[0]
    a, h, sp = col("angle_deg"), col("hue_deg"), col("hue_spread_deg")
    n = np.array([int(r["n_arcs"]) for r in rows])
    found = np.isfinite(a)
    dur = max(t[-1], 1e-9)

    print(f"{path}: {len(t)} frames over {dur:.1f} s = {len(t) / dur:.1f} frames/s")
    print(f"pendulum found in {found.mean():.1%} of frames; largest gap between frames {np.diff(t).max() * 1000:.0f} ms")
    if found.any():
        print(f"angle {np.nanmin(a):+.1f} .. {np.nanmax(a):+.1f} deg, hue {np.nanmin(h):.0f} .. {np.nanmax(h):.0f} deg, "
              f"median hue spread {np.nanmedian(sp):.1f} deg")

    fig, ax = plt.subplots(3, 1, figsize=(13, 11), gridspec_kw=dict(height_ratios=[1, 1, 1.6]))
    ax[0].plot(t, a, lw=0.5, color="#4a6fa5")
    ax[0].set_ylabel("angle (deg)")
    ax[0].set_title(f"{path.name}: {len(t)} frames, {len(t) / dur:.0f}/s, found {found.mean():.0%}")
    ax[1].plot(t, h, lw=0.5, color="#c0504d")
    ax[1].set_ylabel("hue (deg)")
    ax[1].set_xlabel("time (s)")
    full = n == n.max() if found.any() else n > 0
    ax[2].scatter(a[~full], h[~full], s=2, alpha=0.25, color="#bbbbbb", label="fewer arcs found")
    sc = ax[2].scatter(a[full], h[full], s=2, alpha=0.4, c=np.clip(sp[full], 0, 60), cmap="viridis",
                       label="all arcs found (colour = hue spread)")
    plt.colorbar(sc, ax=ax[2], label="hue spread (deg)")
    ax[2].set_xlabel("angle (deg), + = swung right in image")
    ax[2].set_ylabel("hue (deg)")
    ax[2].legend(markerscale=5)
    for x in ax:
        x.grid(alpha=0.3)
    plt.tight_layout()
    out = path.with_suffix(".png")
    plt.savefig(out, dpi=80)
    print(f"plot saved to {out}")


if __name__ == "__main__":
    main()
