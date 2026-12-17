# Calibration procedure: one wind tunnel session

**Pi** = terminal on the Pi over SSH (README). **Laptop** = WindTunnelLogger. The logger's numbers are the
ground truth; the tunnel's dial is only a guide: **steer by the logger's Pa reading**.

One `wind_serial --log` run while the tunnel steps through its speeds records everything a session
needs: the Pi logs every camera frame (tilt angle, hue, saturation, value) and the logger records the
tunnel's reference speed. The calibration curve and the hue map are then built from those logs.

## Before the session (outside the tunnel)
1. Pi on, connected over SSH (README), serial cable plugged in (black pin 6, white pin 8).
2. Pi:
   ```
   cd ~/YELO-team5
   source .venv/bin/activate
   rpicam-hello --list-cameras
   ```
   Must list `imx477`.
3. Laptop: WindTunnelLogger open. Your board = **COM13**, Ground truth = **Wind tunnel**. Don't start yet.

## In the tunnel
### 0:00 - 1:30  Set up (fan OFF)
1. Mount the rig exactly as you will at the demo. Pi:
   ```
   python -m scripts.arc_stream
   ```
2. Browser **http://localhost:8000**: **Set pivot**, **Set rainbow edge**.
3. Swing the pendulum by hand: never "not found".
4. **Friction check**: let it hang still, **write down the angle**. Push it to ~30 deg, let go, wait until
   it stops, write down the angle. 3 times, both sides. Each must be within ~0.5 deg of the first.
   If not, re-seat the pivot and repeat. **Keep the numbers** (they tell us which mounting this resembles).
5. Tap the rig frame once, wait ~5 s until completely still. **Ctrl+C**. Nobody touches the rig from now on.

### 1:30 - 7:30  The run
6. Pi (fan OFF):
   ```
   python -m scripts.wind_serial --port /dev/ttyAMA0 --log
   ```
   Must print **`No-wind angle ...`**, then `Sending 200 values/s`.
7. Laptop: **Start Logging**. "Your sensor" ~199 Hz. Wait 15 s with the fan off.
8. Steps, steering by the logger's **Pa**. Hold each **15 s after the reading settles**
   (the first two, the low ones, **25 s**: they are noisy and the most important):

   | Order | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
   |---|---|---|---|---|---|---|---|---|---|---|
   | Target Pa | **2** | **4** | 7 | 11 | 16 | 24 | 36 | 50 | 65 | 80 |
   | ~ m/s | 1.8 | 2.6 | 3.4 | 4.3 | 5.2 | 6.3 | 7.7 | 9.1 | 10.4 | 11.5 |

   Then **down**, 15 s each: **58 -> 30 -> 13 -> 5 Pa -> 0**, hold 0 for 20 s.
   Within ~1 Pa of the target is fine (the exact value doesn't matter, the logger records it).
   Don't go above 80 Pa / dial 60. Stay out of the camera view.
   Running late: skip 65 and 13 (never skip 2, 4 or the final 0).
9. Stop, in this order: Laptop **Stop & Save**, then Pi **Ctrl+C**.

### 7:30 - 8:30  Pack up
9. Take the rig out. Copy the logger's `_vdas.csv`, `_aligned.csv`, `_student.csv` off the laptop.

## After the session (anywhere)
10. Put the three logger files in `calibration/tunnel_runs/`.
11. Score the calibration in use on this session, exactly as the logger pairs readings:
    ```
    python -m scripts.score calibration/tunnel_runs/team5_<date>_<time>_aligned.csv --wind logs/wind_<time>.csv
    ```
12. Steady steps from this session (pairs each steady stretch of the pendulum with the tunnel's speed):
    ```
    python -m scripts.steps_from_logger calibration/tunnel_runs/team5_<date>_<time>_vdas.csv logs/arc_<time>.csv --zero-speed 0
    ```
13. Calibration curve: average this session with the others in `combine_runs` (one `--run` line per
    session, see its docstring). Running `tunnel_calibration` instead fits this session alone.
14. Hue map: add the session to `SESSIONS` in `scripts/build_fusion.py`, then
    `python -m scripts.build_fusion`.

## Calibration in use
`calibration/calibration.json` = equal-weight average of two tunnel sessions: 2026-12-16 16:44 and
2026-12-17 09:22 (first 77 s only: the pendulum then started turning through a tunnel fault). Both
mountings deflect 17.8-18.0 deg at 3 m/s.
Below the first step, where there is no steady data, the curve follows drag physics: speed ~
sqrt(deflection) (`LOW_END_POWER = 0.5`, 0.3 deg dead zone). Kalman filter time constant 0.2 s (`TAU` in
combine_runs). Against the tunnel on its own sessions: 16:44 MSE 0.100 (RMSE 0.32), 09:22 MSE 0.259
(RMSE 0.51).
`calibration/fusion.json` (the hue map) is built from the same two sessions: `python -m scripts.build_fusion`.
Rebuild: `scripts.combine_runs` with the 16:44 and 09:22 `--run` lines from its docstring.

## Rules
- One camera script at a time: Ctrl+C `arc_stream` before starting `wind_serial`.
- Start `wind_serial` with the fan off. Start it before the logger; stop the logger first.
- Every new terminal: `cd ~/YELO-team5 && source .venv/bin/activate`.

## Quick fixes
| Problem | Fix |
|---|---|
| "Remote I/O error" / camera 0 fps | Shut down, reseat the ribbon in CAM0 |
| "Could not open the camera" | Another script is still running: Ctrl+C it |
| Logger shows 0 Hz from your board | COM13 selected? black pin 6, white pin 8? `wind_serial` running? |
| Speed reads 0.000 | Pendulum not found: check the angle on the status line |
| Calibration: "No steady stretches" | Add `--min-plateau 3` or `--steady-std 0.6` |
| Calibration looks wrong | Copy `calibration/calibration_before_<time>.json` over `calibration/calibration.json` |
