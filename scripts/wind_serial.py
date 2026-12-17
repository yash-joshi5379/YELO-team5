"""Real-time wind speed: pendulum angle -> calibration -> serial port, 200 times a second.

  python -m scripts.wind_serial --port /dev/ttyUSB0          # send to the logger
  python -m scripts.wind_serial --port - --print             # no serial: print every value (testing)
  python -m scripts.wind_serial --port /dev/ttyUSB0 --log    # also save every value sent to logs/
  python -m scripts.wind_serial --port /dev/ttyAMA0 --no-zero  # skip the start-up re-zero
  python -m scripts.wind_serial --port /dev/ttyAMA0 --send-std # lines "speed,std" instead of "speed"

--log writes two files with the same time stamp:
  logs/wind_<time>.csv  every value sent (200/s): t_unix, speed_ms, std_ms, angle_deg
  logs/arc_<time>.csv   every camera frame, same format as arc_stream --log, so the same run
                        can be used to calibrate: python -m scripts.tunnel_calibration <vdas.csv>

Uncertainty: std_ms is the 1-standard-deviation uncertainty of each value, from the calibration
(held-out error against the tunnel at each calibrated speed, interpolated; see
SpeedModel.std). It is always logged; --send-std also sends it on the serial line.

How it works:
  - The camera thread measures every frame (~120/s): the tilt of the pendulum's
    window and the hue seen through it. A Kalman filter fuses the two angle
    measurements (KalmanSpeedFilter in windcam/kalman.py: each trusted
    according to its noise at rest, glitch rejection, prediction held over missed
    frames; --tau sets the process noise), and the calibration curve turns the
    fused angle into a speed.
  - The main thread sends the latest value on a fixed 5 ms clock (200 Hz), so
    the output rate doesn't depend on the camera's frame rate.
  - Each value is one line, by default "12.345\\n" (3 decimals, m/s). Change
    with --format, e.g. --format "{:.3f}\\r\\n" if the logger wants CR LF.

Re-zero (on by default; start it with the fan OFF): before sending anything, it
watches the pendulum for 3 s (--zero SECONDS to change) and uses where it hangs as
the no-wind angle instead of the one saved in the calibration. That cancels a small
tilt of the camera and the pendulum settling a little differently between runs.
The calibration file is not changed. If the reading can't be trusted - pendulum
moving or not found, or more than --zero-max degrees from the calibration (e.g. it
was started with the fan already on) - the saved angle is kept and it carries on.

Needs calibration/calibration.json (scripts.fit_calibration) and the arc
tracker set up (config/arc.yaml, via scripts.arc_stream).
"""
import argparse
import csv
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

from windcam.calibration import MODEL_PATH, load_model
from windcam.fusion import load_fusion
from windcam.kalman import KalmanSpeedFilter
from windcam.live import LiveTracker


def open_output(port, baud):
    if port == "-":
        return None
    import serial
    try:
        return serial.Serial(port, baud, timeout=0)
    except serial.SerialException as e:
        raise SystemExit(f"Could not open {port}: {e}")


def rezero(model, tracker, lock, angles, seconds, max_change=8.0, also_clear=()):
    """Fan off: set model.rest_angle to the pendulum's median angle over `seconds`. Returns None
    (so on_frame stops collecting). If the reading is unusable the saved angle is kept."""
    import statistics
    old = model.rest_angle
    print(f"Zeroing: keep the fan OFF and the pendulum still for {seconds:g} s ...", flush=True)
    t_end = time.perf_counter() + 15.0                      # the camera may take a moment to start
    while time.perf_counter() < t_end and tracker.fps == 0 and not tracker.error:
        time.sleep(0.1)
    with lock:
        angles.clear()                                       # drop frames from before the camera settled
        for extra in also_clear:
            extra.clear()
    time.sleep(seconds)
    with lock:
        got = list(angles)
    if tracker.error:
        raise SystemExit(f"camera stopped: {tracker.error}")
    keep = f"keeping the calibration's no-wind angle {old:+.2f} deg"
    found = [a for a in got if a is not None]
    if len(got) == 0:
        print(f"!! Zeroing skipped: no camera frames yet; {keep}. Check the camera if this persists.")
        return None
    if len(found) < 0.8 * len(got):
        print(f"!! Zeroing skipped: pendulum found in only {100 * len(found) / len(got):.0f}% of frames; {keep}.")
        return None
    med = statistics.median(found)
    spread = statistics.pstdev(found)
    if spread > 0.5:
        print(f"!! Zeroing skipped: pendulum moving (angle spread {spread:.2f} deg); {keep}.")
        return None
    if abs(med - old) > max_change:
        print(f"!! Zeroing skipped: pendulum hangs at {med:+.2f} deg, {med - old:+.2f} from the calibration "
              f"(limit {max_change:g}). Fan on? Pivot moved? {keep}.\n"
              f"   If the fan really is off and the setup changed, recalibrate (or raise --zero-max).")
        return None
    model.rest_angle = med
    print(f"No-wind angle {med:+.2f} deg (calibration had {old:+.2f}, change {med - old:+.2f}; "
          f"{len(found)} frames, spread {spread:.2f} deg)")
    return None


def main():
    ap = argparse.ArgumentParser(description="Send wind speed over serial at a fixed rate.")
    ap.add_argument("--port", required=True, help="serial device, e.g. /dev/ttyUSB0, or - for none")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--rate", type=float, default=200.0, help="values per second (default 200)")
    ap.add_argument("--format", default=None,
                    help='line format; {0} = speed, {1} = std (default "{:.3f}\\n", or "{:.3f},{:.3f}\\n" with --send-std)')
    ap.add_argument("--send-std", action="store_true", help="send the uncertainty too: one line per value, speed,std")
    ap.add_argument("--tau", type=float, default=None, help="Kalman filter time constant in s (default: from calibration)")
    ap.add_argument("--calibration", type=Path, default=MODEL_PATH)
    ap.add_argument("--print", action="store_true", help="also print every value (slow terminals may lag)")
    ap.add_argument("--log", nargs="?", const="auto", default=None, help="save every value sent to a CSV")
    ap.add_argument("--seconds", type=float, default=None, help="stop after this long (default: run until Ctrl+C)")
    ap.add_argument("--zero", type=float, default=3.0, metavar="SECONDS",
                    help="re-measure the no-wind angle over SECONDS at start-up, fan OFF (default 3)")
    ap.add_argument("--no-zero", dest="zero", action="store_const", const=0.0,
                    help="don't re-zero: use the no-wind angle saved in the calibration")
    ap.add_argument("--min-speed", type=float, default=0.0,
                    help="never send less than this (m/s). The demo is scored only while the tunnel reads 2-10 m/s, "
                         "and with the fan off the tunnel itself drifts between 0 and ~2.4 m/s, so --min-speed 2 "
                         "can only bring the output closer to every scored reading (default 0: off)")
    ap.add_argument("--zero-max", type=float, default=8.0,
                    help="ignore a re-zero that moves the no-wind angle more than this many degrees (default 8: re-mounting the rig shifts it by up to ~5)")
    args = ap.parse_args()
    if args.format is None:
        args.format = "{:.3f},{:.3f}\\n" if args.send_std else "{:.3f}\\n"
    fmt = args.format.encode().decode("unicode_escape")   # allow \n, \r\n typed on the command line

    model = load_model(args.calibration)
    tau = args.tau if args.tau is not None else float(model.info.get("kalman_tau_s", 0.1))
    filt = KalmanSpeedFilter(model, fusion=load_fusion(), tau_s=tau)
    lock = threading.Lock()
    zero_angles = [] if args.zero else None
    zero_frames = []                                   # (angle, hue) while re-zeroing, for the Kalman noise
    arc = {"w": None, "f": None, "flush": 0.0}

    def on_frame(t, m):
        if arc["w"] is not None:                     # per-frame angle log (same columns as arc_stream --log)
            arc["w"].writerow([f"{t:.4f}"] + ([f"{m.angle_deg:.3f}", f"{m.hue_deg:.2f}", f"{m.hue_spread_deg:.2f}",
                                                f"{m.sat:.0f}", f"{m.val:.0f}", m.n_arcs] if m else ["", "", "", "", "", 0]))
            if t - arc["flush"] > 1.0:
                arc["f"].flush()
                arc["flush"] = t
        with lock:
            filt.update(t, m.angle_deg if m is not None else None, m.hue_deg if m is not None else None)
            if zero_angles is not None:
                zero_angles.append(m.angle_deg if m is not None else None)
                zero_frames.append((m.angle_deg, m.hue_deg) if m is not None else (None, None))

    ser = open_output(args.port, args.baud)
    log_f = log_w = None
    if args.log:
        stamp = f"{datetime.now():%Y%m%d_%H%M%S}"
        path = Path(f"logs/wind_{stamp}.csv") if args.log == "auto" else Path(args.log)
        path.parent.mkdir(parents=True, exist_ok=True)
        log_f = open(path, "w", newline="")
        log_w = csv.writer(log_f)
        log_w.writerow(["t_unix", "speed_ms", "std_ms", "angle_deg"])
        arc_path = path.parent / f"arc_{stamp if args.log == 'auto' else path.stem}.csv"
        arc["f"] = open(arc_path, "w", newline="")
        aw = csv.writer(arc["f"])
        aw.writerow(["t_unix", "angle_deg", "hue_deg", "hue_spread_deg", "sat", "val", "n_arcs"])
        arc["w"] = aw
        print(f"Logging values to {path} and camera frames to {arc_path}")

    tracker = LiveTracker(on_frame=on_frame).start()
    lo, hi = model.info.get("speed_range", [None, None])
    print(f"Calibration {args.calibration} ({model.kind}, {lo}-{hi} m/s), "
          f"Kalman filter fusing tilt and hue, tau {tau:g} s")
    if not model.info.get("uncertainty"):
        print(f"!! No uncertainty in the calibration: using a fixed {model.std(0):.2f} m/s "
              f"(run scripts.tunnel_calibration to measure it)")
    else:
        print(f"Uncertainty (1 std): {model.std(lo or 0):.2f} m/s at {lo} m/s ... {model.std(hi or 0):.2f} m/s "
              f"at {hi} m/s, overall {model.info['uncertainty'].get('overall_std_ms', 0):.2f} m/s")
    if args.zero:
        try:
            rest_before = model.rest_angle
            zero_angles = rezero(model, tracker, lock, zero_angles, args.zero, args.zero_max, (zero_frames,))
            if model.rest_angle != rest_before:       # only if the angle re-zero was accepted (fan off)
                with lock:
                    filt.rezero([a for a, _ in zero_frames], [h for _, h in zero_frames])
                    zero_frames.clear()
                sd_t, sd_h = filt.noise_at_rest
                print(f"Kalman noise at rest: tilt {sd_t:.3f} deg, hue {sd_h:.2f} deg of angle; "
                      f"no-wind hue offset {filt.hue_offset:+.1f} deg")
        except BaseException:
            tracker.stop()
            raise
    print(f"Sending {args.rate:g} values/s to {args.port if ser else '(nowhere)'} as {fmt!r}. Ctrl+C to stop.")

    if args.min_speed > 0:
        print(f"Minimum output {args.min_speed:g} m/s (the demo scores only 2-10 m/s)")
    period = 1.0 / args.rate
    start = time.perf_counter()
    nxt = start
    sent, sent_sec, late_max, t_stat = 0, 0, 0.0, start
    try:
        while args.seconds is None or time.perf_counter() - start < args.seconds:
            now = time.perf_counter()
            if nxt > now:
                time.sleep(nxt - now)
            late = time.perf_counter() - nxt
            late_max = max(late_max, late)
            with lock:
                v = filt.value
                ang = filt.last_angle
            v = 0.0 if v is None else v
            v = max(v, args.min_speed)
            sd = model.std(v)
            line = fmt.format(v, sd)
            if ser is not None:
                ser.write(line.encode("ascii"))
            if args.print:
                sys.stdout.write(line)
            if log_w is not None:
                log_w.writerow([f"{time.time():.4f}", f"{v:.3f}", f"{sd:.3f}", "" if ang is None else f"{ang:.3f}"])
            sent += 1
            sent_sec += 1
            if log_f is not None and sent % 200 == 0:   # write to disk every ~1 s, so a power cut loses little
                log_f.flush()
            nxt += period
            if time.perf_counter() - nxt > 0.1:          # fell far behind (system busy): restart the clock
                nxt = time.perf_counter()
            if time.perf_counter() - t_stat >= 1.0 and not args.print:
                el = time.perf_counter() - t_stat
                t_, m_ = tracker.latest
                ang_txt = f"{m_.angle_deg:+7.2f} deg" if m_ is not None else "  not found"
                print(f"speed {v:7.3f} +- {sd:4.2f} m/s  angle {ang_txt}  camera {tracker.fps:5.1f} fps  "
                      f"out {sent_sec / el:6.1f} Hz (max late {late_max * 1000:4.1f} ms)  glitches {filt.rejected}",
                      flush=True)
                sent_sec, late_max, t_stat = 0, 0.0, time.perf_counter()
            if tracker.error:
                raise SystemExit(f"camera stopped: {tracker.error}")
    except KeyboardInterrupt:
        print()
    finally:
        tracker.stop()
        if ser is not None:
            ser.close()
        if log_f is not None:
            log_f.close()
        if arc["f"] is not None:
            f_, arc["w"] = arc["f"], None
            f_.close()
        el = time.perf_counter() - start
        print(f"Sent {sent} values in {el:.1f} s = {sent / max(el, 1e-9):.2f} per second")


if __name__ == "__main__":
    main()
