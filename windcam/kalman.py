"""Kalman filter on the pendulum angle: the real-time estimator (camera frames -> wind speed).

        tilt of the window (arc tracker) ----------------> angle from tilt  \\
                                                                              > Kalman -> fused angle -> speed
        hue inside the window --(hue map, fusion.json)---> angle from hue   /

Each camera frame gives two measurements of the pendulum's angle (windcam/arc_tracker.py): the tilt
of its window, and the hue seen through the window, read as an angle through the hue map
(windcam/fusion.py). KalmanSpeedFilter fuses the two into one estimate of the deflection and its
variance, and the calibration curve (windcam/calibration.py) turns the estimate into a speed.

Model: the deflection is a random walk (it can change, but with no preferred direction). Each frame:
  predict   P += Q(dt),   Q = R_tilt a^2 / (1 - a),   a = 1 - exp(-dt / tau)
  update    with the tilt angle, variance R_tilt
  update    with the hue angle, variance R_hue, skipped if it is more than `gate` (3) standard
            deviations from the prediction
  (each update: K = P / (P + R),  x += K (z - x),  P = (1 - K) P)
tau (0.2 s, saved in the calibration) sets how quickly the estimate follows a change: with this Q the
steady-state gain of the tilt update is a. Only the ratio Q / R_tilt matters for how fast it follows.

Each measurement is trusted according to its noise at rest: rezero() takes the fan-off frames at
start-up and sets R_tilt = (std of the tilt angle)^2 and R_hue = (std of the hue x slope of the hue
map at rest)^2, i.e. the hue noise in degrees of pendulum angle. The hue map is flat near rest
(about 6.8 deg of angle per deg of hue), so R_hue is much larger than R_tilt: the hue gets a small
weight and corrects the tilt only when the two disagree for a long time.

Filtering the angle rather than the speed matters near zero wind: speed rises steeply with a small
angle, so converting first would turn angle noise into a speed that is always too high.

Around the filter:
  - glitch gate on the tilt: an angle more than max_jump_deg from the last accepted one is ignored
    (a hand in view, a mis-detection), unless it persists for relock_frames frames in a row, which
    means the pendulum really is there;
  - missed frames (pendulum not found): no update; the prediction carries the angle.
"""
from __future__ import annotations

import math

import numpy as np


class KalmanSpeedFilter:
    """Stream of camera measurements (tilt angle, hue) -> filtered wind speed.

    update(t, angle, hue) -> speed (m/s), or None before the first frame. Attributes read by the
    caller: value (latest speed), angle (filtered tracker angle), defl (filtered deflection),
    last_angle (last accepted raw tilt angle), p (variance of the estimate, deg^2), gain and
    hue_gain (last Kalman gains), rejected (tilt glitches ignored), hue_rejected (hue readings gated).

    fusion: the hue map config (windcam.fusion.FusionConfig). By default calibration/fusion.json is
    loaded if it exists; frames without a hue, or with no hue map, get the tilt update only.
    """

    def __init__(self, model, fusion=None, tau_s=0.1, r_deg2=0.15 ** 2, gate=3.0,
                 max_jump_deg=10.0, relock_frames=3):
        from windcam.fusion import FUSION_PATH, load_fusion
        if fusion is None and FUSION_PATH.exists():
            fusion = load_fusion()
        self.model, self.tau, self.gate = model, tau_s, gate
        self.max_jump, self.relock = max_jump_deg, relock_frames
        self.fusion = fusion
        self.hue_map = fusion.hue_map if fusion is not None else None
        self.hue_slope = self.hue_map.slope(self.hue_map.rest_hue) if self.hue_map else None  # deg angle / deg hue
        self.r = r_deg2                                                # R_tilt (deg^2) until rezero()
        self.r_hue = (fusion.sigma_hue * self.hue_slope) ** 2 if fusion is not None else None   # R_hue (deg^2)
        self.hue_offset = 0.0
        self.defl = None              # filtered deflection (deg)
        self.angle = None             # the same, as a tracker angle
        self.p = None                 # posterior variance (deg^2)
        self.gain = None              # last gain of the tilt update
        self.hue_gain = None          # last gain of the hue update
        self.value = None             # latest speed (m/s)
        self.t = None                 # time of the last update (s)
        self.last_angle = None        # last accepted raw tilt angle
        self._pending = []
        self.rejected = 0
        self.hue_rejected = 0

    def rezero(self, angles, hues, min_tilt_sd=0.005, min_hue_sd=0.05):
        """Fan off, pendulum at rest: measurement noise of each measurement, and the no-wind hue (which
        lines the hue map up with today's lighting). The floors stop a perfectly still log from
        giving zero noise (the tracker resolves about 0.005 deg of tilt and 0.05 deg of hue)."""
        a = np.asarray([x for x in angles if x is not None and np.isfinite(x)], float)
        h = np.asarray([x for x in hues if x is not None and np.isfinite(x)], float)
        if len(a) >= 30:
            self.r = max(float(np.std(a)), min_tilt_sd) ** 2
        if len(h) >= 30 and self.hue_map is not None:
            self.hue_offset = float(np.median(h)) - self.hue_map.rest_hue
            self.r_hue = (max(float(np.std(h)), min_hue_sd) * self.hue_slope) ** 2

    @property
    def noise_at_rest(self):
        """(tilt, hue) measurement standard deviations in degrees of pendulum angle."""
        return math.sqrt(self.r), (math.sqrt(self.r_hue) if self.r_hue is not None else float("nan"))

    def accept(self, angle):
        """Glitch gate. True if this raw tilt angle is used for an update."""
        if angle is None or not math.isfinite(angle):
            return False                                        # pendulum not found: hold
        if self.last_angle is not None and abs(angle - self.last_angle) > self.max_jump:
            if self._pending and abs(angle - self._pending[-1]) > self.max_jump:
                self._pending = []
            self._pending.append(angle)
            if len(self._pending) < self.relock:
                self.rejected += 1
                return False
        self._pending = []
        self.last_angle = angle
        return True

    def hue_measurement(self, hue):
        """(deflection from hue, variance) for one frame, or None."""
        if self.hue_map is None or hue is None or not np.isfinite(hue):
            return None
        return self.hue_map.deflection(hue - self.hue_offset), self.r_hue

    def update(self, t, angle, hue=None):
        if not self.accept(angle):
            return self.value
        z_tilt = float(self.model.deflection(angle))

        if self.defl is None or self.tau <= 0 or self.t is None:
            self.defl, self.p, self.gain = z_tilt, self.r, 1.0  # initialise on the first measurement
        else:
            # predict
            a = 1.0 - math.exp(-max(t - self.t, 0.0) / self.tau)
            self.p = math.inf if a >= 1.0 else self.p + self.r * a * a / (1.0 - a)
            # update: tilt
            k = 1.0 if math.isinf(self.p) else self.p / (self.p + self.r)
            self.defl += k * (z_tilt - self.defl)
            self.p = self.r if k >= 1.0 else (1.0 - k) * self.p
            self.gain = k
            # update: hue
            zh = self.hue_measurement(hue)
            if zh is not None:
                y, s = zh[0] - self.defl, self.p + zh[1]
                if y * y <= self.gate ** 2 * s:
                    k = self.p / s
                    self.defl += k * y
                    self.p *= 1.0 - k
                    self.hue_gain = k
                else:
                    self.hue_rejected += 1
        self.t = t
        self.angle = self.model.rest_angle + self.model.direction * self.defl
        self.value = float(max(self.model.speed_from_deflection(self.defl).item(), 0.0))
        return self.value


def _opt(x):
    """A logged value as the filter takes it: None when missing (NaN)."""
    return float(x) if x is not None and np.isfinite(x) else None


def rezero_from_log(filt, t, angle, hue, seconds=3.0, max_spread=0.5, min_found=0.8):
    """Replay of wind_serial's start-up re-zero on logged frames (fan off at the start of the log):
    the first `seconds` of frames set the filter's noise levels and no-wind hue (KalmanSpeedFilter.rezero).
    Skipped, as in wind_serial, if the pendulum was found in under min_found of the frames or its angle
    spread is over max_spread deg. t must be sorted. Returns True if the re-zero was applied."""
    t, a, h = (np.asarray(x, float) for x in (t, angle, hue))
    if not len(t):
        return False
    k = t <= t[0] + seconds
    a, h = a[k], h[k]
    found = np.isfinite(a)
    if found.mean() < min_found or np.std(a[found]) > max_spread:
        return False
    filt.rezero(a[found].tolist(), h[found & np.isfinite(h)].tolist())
    return True


def replay(model, tau, t, angle, hue, zero_from=None):
    """Feed logged frames (tilt angle and hue) through a new filter exactly as wind_serial does live.
    zero_from: (t, angle, hue) frames for the start-up re-zero; default the first 3 s of these frames.
    Returns the speed after each frame (NaN before the first detection)."""
    f = KalmanSpeedFilter(model, tau_s=tau)
    rezero_from_log(f, *(zero_from if zero_from is not None else (t, angle, hue)))
    out = np.full(len(t), np.nan)
    for i, (ti, ai, hi) in enumerate(zip(t, angle, hue)):
        v = f.update(float(ti), _opt(ai), _opt(hi))
        if v is not None:
            out[i] = v
    return out
