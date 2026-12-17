"""Measure the pendulum angle and the colour in its window by sampling arcs
around the pivot.

The rainbow is a half-disc centred on the pivot, and the pendulum frame has
two white legs. On a circle around the pivot, inside the rainbow, every pixel
is strongly coloured except where the circle crosses the two legs. So for a
few circles (arcs) we:
  1. read the pixels along the arc (a few thousand pixels in total, not the
     whole image, so this takes well under a millisecond),
  2. find the two white runs = the legs,
  3. take the midpoint between them and the colour in the gap between them.
The midpoints from all arcs lie on the pendulum's centre line. A straight line
fitted through them gives the angle, and does not depend on the pivot being
marked exactly.

Setup (once, or whenever the camera moves): the pivot position and the radius
of the rainbow in the image, both in full-resolution pixels. Saved in
config/arc.yaml. scripts/arc_stream.py lets you set them by clicking.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import yaml

ARC_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config" / "arc.yaml"


@dataclass
class ArcConfig:
    pivot: tuple | None = None                # (x, y) px in the full-resolution frame
    wheel_radius: float | None = None         # px from the pivot to the rainbow's outer edge
    radii_frac: tuple = (0.40, 0.50, 0.60, 0.70, 0.80)   # arcs, as a fraction of wheel_radius
    max_angle: float = 80.0                   # arcs span +-this many degrees from straight down
    white_s_max: int = 100                    # "white" = saturation below this (0-255) ...
    white_v_min: int = 100                    # ... and brightness above this (keeps the black wedge out)
    min_leg_px: int = 2                       # a white run shorter than this is noise
    merge_frac: float = 0.06                  # white runs closer than this (x arc radius) are one leg: wrinkled
                                              # tape can make a leg look like two strips with a cream middle
    gap_frac: tuple = (0.08, 0.40)            # allowed gap between the legs, as a fraction of the arc radius
    min_gap_colourful: float = 0.5            # window (colourful stretch) must be at least this x the smallest gap
    hue_margin: float = 0.2                   # ignore this fraction of the gap next to each leg (edge blur)
    colour_s_min: int = 90                    # pixels used for the colour must be at least this saturated

    @property
    def ready(self) -> bool:
        return self.pivot is not None and self.wheel_radius is not None and self.wheel_radius > 10


def load_arc_config(path=ARC_CONFIG_PATH) -> ArcConfig:
    cfg = ArcConfig()
    if Path(path).exists():
        with open(path) as f:
            data = yaml.safe_load(f) or {}
        for k, v in data.items():
            if hasattr(cfg, k):
                setattr(cfg, k, tuple(v) if isinstance(v, list) else v)
    return cfg


def save_arc_config(cfg: ArcConfig, path=ARC_CONFIG_PATH):
    data = {"pivot": [round(float(cfg.pivot[0]), 1), round(float(cfg.pivot[1]), 1)] if cfg.pivot else None,
            "wheel_radius": round(float(cfg.wheel_radius), 1) if cfg.wheel_radius else None,
            "radii_frac": list(cfg.radii_frac), "max_angle": cfg.max_angle,
            "white_s_max": cfg.white_s_max, "white_v_min": cfg.white_v_min}
    with open(path, "w") as f:
        yaml.safe_dump(data, f, sort_keys=False)


@dataclass
class ArcHit:
    radius: float
    legs: tuple               # ((x, y) of left leg centre, (x, y) of right leg centre)
    mid: np.ndarray           # (x, y) midpoint between the legs
    gap_px: float             # width of the window (colourful stretch between the legs) along the arc


@dataclass
class Measurement:
    angle_deg: float          # pendulum tilt from straight down in the image; + = bottom swung right
    hue_deg: float            # circular mean hue between the legs (0 red, 60 yellow, 120 green, 240 blue;
                              # >= 300 shifted down by 360 so the scale is continuous blue -> red)
    hue_spread_deg: float
    sat: float
    val: float
    n_arcs: int               # arcs where both legs were found
    n_pixels: int             # pixels used for the colour
    hits: list = field(default_factory=list)


class ArcSampler:
    """Precomputed sample positions for each arc. Rebuild if the config changes."""

    def __init__(self, cfg: ArcConfig, frame_shape):
        self.cfg = cfg
        H, W = frame_shape[:2]
        px, py = cfg.pivot
        self.arcs = []
        for f in cfg.radii_frac:
            r = f * cfg.wheel_radius
            n = max(50, int(2 * math.radians(cfg.max_angle) * r))     # about one sample per pixel of arc
            th = np.radians(np.linspace(-cfg.max_angle, cfg.max_angle, n))
            x = (px + r * np.sin(th)).astype(np.float32)
            y = (py + r * np.cos(th)).astype(np.float32)
            inside = (x >= 0) & (x <= W - 1) & (y >= 0) & (y <= H - 1)
            if inside.sum() < 50:
                continue
            self.arcs.append((r, x[inside], y[inside]))
        # one strip with every arc's samples, so the image is read and converted once per frame
        self.map_x = np.concatenate([a[1] for a in self.arcs])[None, :] if self.arcs else None
        self.map_y = np.concatenate([a[2] for a in self.arcs])[None, :] if self.arcs else None
        self.splits = np.cumsum([len(a[1]) for a in self.arcs])[:-1]


def _runs(mask: np.ndarray):
    """(start, end) index pairs of True runs, end exclusive."""
    d = np.diff(np.concatenate(([0], mask.astype(np.int8), [0])))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def measure(frame_bgr: np.ndarray, sampler: ArcSampler, prev: Measurement | None = None) -> Measurement | None:
    cfg = sampler.cfg
    if sampler.map_x is None:
        return None
    strip = cv2.remap(frame_bgr, sampler.map_x, sampler.map_y, cv2.INTER_LINEAR)      # 1 x N x 3
    hsv_all = cv2.cvtColor(strip, cv2.COLOR_BGR2HSV)[0]
    hits, hue_px = [], []
    prev_angle = math.radians(prev.angle_deg) if prev is not None else None

    for (r, xs, ys), hsv in zip(sampler.arcs, np.split(hsv_all, sampler.splits)):
        white = (hsv[:, 1] < cfg.white_s_max) & (hsv[:, 2] > cfg.white_v_min)
        step = 2 * math.radians(cfg.max_angle) * r / max(len(xs) - 1, 1)              # px per sample
        runs = []
        for a, b in _runs(white):                                                    # join strips of one leg
            if runs and (a - runs[-1][1]) * step < cfg.merge_frac * r:
                runs[-1] = (runs[-1][0], b)
            else:
                runs.append((a, b))
        runs = [(a, b) for a, b in runs if b - a >= cfg.min_leg_px]
        if len(runs) < 2:
            continue
        # candidate leg pairs: neighbouring white runs with a sensible gap between them. Inside the gap
        # the window is the longest stretch of strong colour: next to each leg there can be tape that
        # looks cream rather than white, separated from the window by a dip in saturation.
        best = None
        for (a0, b0), (a1, b1) in zip(runs[:-1], runs[1:]):
            gap = (a1 - b0) * step
            if not cfg.gap_frac[0] * r <= gap <= cfg.gap_frac[1] * r:
                continue
            colourful = [(b0 + c, b0 + d) for c, d in _runs(hsv[b0:a1, 1] >= cfg.colour_s_min)]
            if not colourful:
                continue
            w0, w1 = max(colourful, key=lambda q: q[1] - q[0])
            if (w1 - w0) * step < cfg.min_gap_colourful * cfg.gap_frac[0] * r:
                continue
            centre = (w0 + w1 - 1) / 2
            score = (w1 - w0) - abs((b0 - a0) - (b1 - a1))                           # wide window, similar legs
            if prev_angle is not None:                                               # stay near the last angle
                th_c = -cfg.max_angle + 2 * cfg.max_angle * centre / max(len(xs) - 1, 1)
                score -= 5 * abs(math.radians(th_c) - prev_angle) * r / step
            if best is None or score > best[0]:
                best = (score, a0, b0, a1, b1, w0, w1)
        if best is None:
            continue
        _, a0, b0, a1, b1, w0, w1 = best
        legs = tuple(np.array([xs[(a + b - 1) // 2], ys[(a + b - 1) // 2]]) for a, b in ((a0, b0), (a1, b1)))
        c = (w0 + w1 - 1) / 2                                                        # window centre, sub-sample
        i, fr = int(c), c - int(c)
        j = min(i + 1, len(xs) - 1)
        mid = np.array([xs[i] * (1 - fr) + xs[j] * fr, ys[i] * (1 - fr) + ys[j] * fr], dtype=np.float64)
        hits.append(ArcHit(r, legs, mid, (w1 - w0) * step))
        m = int(round(cfg.hue_margin * (w1 - w0)))
        g = hsv[w0 + m:w1 - m]
        if len(g):
            hue_px.append(g)

    if len(hits) < 2 or not hue_px:
        return None

    # centre line through the midpoints -> angle (independent of small pivot errors)
    pts = np.array([h.mid for h in hits], dtype=np.float64)
    _, _, vt = np.linalg.svd(pts - pts.mean(axis=0))
    d = vt[0] if vt[0][1] >= 0 else -vt[0]                       # point it downwards
    angle = math.degrees(math.atan2(d[0], d[1]))
    hsv = np.concatenate(hue_px)
    ang = hsv[:, 0].astype(np.float64) * (2 * np.pi / 180.0)
    cs, sn = np.cos(ang).mean(), np.sin(ang).mean()
    R = max(math.hypot(cs, sn), 1e-12)
    hue = math.degrees(math.atan2(sn, cs)) % 360.0
    if hue >= 300.0:
        hue -= 360.0
    return Measurement(angle, hue, math.degrees(math.sqrt(max(-2 * math.log(R), 0.0))),
                       float(hsv[:, 1].mean()), float(hsv[:, 2].mean()), len(hits), len(hsv), hits)


def draw(frame_bgr: np.ndarray, sampler: ArcSampler | None, m: Measurement | None, note: str = "") -> np.ndarray:
    out = frame_bgr.copy()
    H, W = out.shape[:2]
    lw = max(1, W // 600)
    fs = max(0.5, W / 1400)
    lines = []
    if sampler is None or not sampler.cfg.ready:
        lines.append("Not set up: click 'Set pivot', then 'Set rainbow edge'")
    else:
        px, py = sampler.cfg.pivot
        cv2.drawMarker(out, (int(px), int(py)), (0, 0, 255), cv2.MARKER_CROSS, 20 * lw, 2 * lw)
        for r, xs, ys in sampler.arcs:
            pts = np.stack([xs, ys], axis=1)[::4].astype(np.int32)
            cv2.polylines(out, [pts], False, (40, 40, 40), lw)
        if m is None:
            lines.append("pendulum not found")
        else:
            for h in m.hits:
                for leg in h.legs:
                    cv2.circle(out, (int(leg[0]), int(leg[1])), 4 * lw, (255, 255, 255), -1)
                cv2.circle(out, (int(h.mid[0]), int(h.mid[1])), 4 * lw, (0, 0, 255), -1)
            t = math.radians(m.angle_deg)
            d = np.array([math.sin(t), math.cos(t)])
            p0 = np.array([px, py]) + d * 0.2 * sampler.cfg.wheel_radius
            p1 = np.array([px, py]) + d * 1.0 * sampler.cfg.wheel_radius
            cv2.line(out, tuple(p0.astype(int)), tuple(p1.astype(int)), (255, 0, 255), 2 * lw)
            lines.append(f"angle {m.angle_deg:+6.2f} deg  hue {m.hue_deg:6.1f} deg  ({m.n_arcs} arcs)")
    if note:
        lines.append(note)
    for i, t in enumerate(lines):
        org = (15, int((35 + 35 * i) * fs))
        cv2.putText(out, t, org, cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), lw + 3)
        cv2.putText(out, t, org, cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), lw)
    return out
