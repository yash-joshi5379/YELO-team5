# Demo procedure (10 min slot, 2 runs of up to 3 min)

**Pi** = terminal on the Pi over SSH (phone hotspot, see README). **Logger** = WindTunnelLogger
on the examiner's laptop. It reads our speeds through the USB-serial cable, so eduroam doesn't matter.

Only readings while the tunnel shows 2-10 m/s are scored (with the fan off it drifts between 0 and ~2.4 m/s).
`--min-speed 2` keeps the output at 2.0 m/s or more, which can only bring it closer to every scored reading.
Both runs use the same command and `calibration/calibration.json`: the average of the two runs that worked
best (12-16 16:44 and 12-17 09:22), with the Kalman filter time constant 0.2 s.

## Before the slot (outside the tunnel)
1. Phone hotspot on, Pi on, connected to the Pi over SSH (README).
2. Pi:
   ```
   cd ~/YELO-team5
   source .venv/bin/activate
   git pull
   rpicam-hello --list-cameras
   ```
   Must list `imx477`.

## In the slot
### Set up (fan OFF)
3. Mount the camera outside the tunnel and the pendulum inside. Plug the serial cable into the examiner's
   laptop (black pin 6, white pin 8). **Lighting:** close the blinds; keep sunlight and reflections off the
   rainbow and the camera (shade with card if needed).
4. **Align.** Pi:
   ```
   python -m scripts.arc_stream
   ```
   Browser **http://localhost:8000**. Move the camera until the whole rainbow and the pendulum sit in the
   middle of the picture, with the pendulum hanging straight under the hub. Then **Ctrl+C**.
5. **Lock the exposure** (camera and lighting final, nobody in view). Pi:
   ```
   python -m scripts.lock_colour
   ```
   `Clipped pixels` must be **under 1 %**. If not, shade more and run it again.
6. **Set pivot and rainbow edge.** Pi:
   ```
   python -m scripts.arc_stream
   ```
   The picture is darker now (exposure locked): that's expected.
   - **Set pivot**: click the **centre of the black axle**.
   - **Set rainbow edge**: click the **outer curved edge of the rainbow**.
   - Check: all 5 black arcs inside the coloured area, the pendulum at rest reads **close to 0 deg**,
     and the pink line runs straight down the pendulum.
   - Swing the pendulum by hand: it should never show "not found".
7. **Friction check**: note the resting angle. Push it to ~30 deg, let go: it must come back within ~0.5 deg.
   3 times, both sides. If not, re-seat the pivot.
8. Wait until the pendulum is completely still. **Ctrl+C**. Nobody touches the rig or stands in view from now on.

### Run 1
9. Fan OFF, pendulum still (it re-zeroes in its first 3 s). Pi:
   ```
   python -m scripts.wind_serial --port /dev/ttyAMA0 --log --min-speed 2
   ```
   Wait for **`No-wind angle ...`**, then `Sending 200 values/s`. At rest it shows **`speed 2.000`**
   (because of `--min-speed 2`): that's correct.
10. Examiner: in the Logger, pick our COM port and **Start Logging** ("Your sensor" ~199 Hz), zero the
    tunnel, then run the protocol. The fan stays off until `Sending 200 values/s` has appeared.
11. Stop, in this order: Logger **Stop & Save**, then Pi **Ctrl+C**.

### Run 2 (repeat steps 9-11 only)
12. Fan OFF, pendulum completely still. Pi:
    ```
    python -m scripts.wind_serial --port /dev/ttyAMA0 --log --min-speed 2
    ```
    Wait for `No-wind angle ...` and `Sending 200 values/s`.
13. Examiner: **Start Logging**, zero the tunnel, run the protocol.
14. Stop, in this order: Logger **Stop & Save**, then Pi **Ctrl+C**.
    Don't re-run `lock_colour` or re-set the pivot unless the camera or rig moved (then redo step 6).

### Pack up
15. Take the rig out. If allowed, copy the Logger's `_vdas.csv`, `_aligned.csv`, `_student.csv`.

## Uncertainty (std)
Printed when `wind_serial` starts, and saved at 200 Hz in `logs/wind_<time>.csv` (`std_ms` column) on both runs.

## If something goes wrong
| Problem | Fix |
|---|---|
| Logger shows 0 Hz from our board | Right COM port? Black pin 6, white pin 8? `wind_serial` running? |
| `wind_serial` says the camera is busy | `arc_stream` still running: Ctrl+C it first |
| SSH drops | Move the phone closer and reconnect, or plug a keyboard and monitor into the Pi |
