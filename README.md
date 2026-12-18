# YELO-team5 – Camera-based wind speed sensor (COMP0219 Part 2)

A pendulum with white legs and an open window hangs in the wind tunnel. Behind it is a colour wheel.
As the wind speed changes, the pendulum swings and the window shows a different part of the wheel.
A Raspberry Pi 5 with an HQ camera, outside the tunnel, measures two things in every frame
(`windcam/arc_tracker.py`): the tilt of the pendulum's window, and the hue seen through it, which a
hue map turns into a second angle. A Kalman filter (`windcam/kalman.py`) fuses the two angles,
trusting each according to its noise, and rejects glitches. The calibration curve
(`windcam/calibration.py`) converts the fused angle to wind speed, which is sent at 200 Hz over serial
(115200 baud) to the Wind Tunnel Logger (`scripts/wind_serial.py`).

## Hardware
- Raspberry Pi 5, Raspberry Pi OS Bookworm (64-bit)
- Raspberry Pi HQ Camera v1.0 (IMX477)
- Lab lighting, with sunlight and reflections kept off the colour wheel (blinds closed, shaded with card)

### Camera mode: why 1332×990 at 120 fps and not 4K
The HQ camera's (IMX477) sensor modes, from `rpicam-hello --list-cameras` on our Pi.
Frame rates are the most the sensor can deliver in its 10-bit mode, which is the mode we use:

| Resolution | Max frame rate | Notes |
|---|---|---|
| **1332×990** | **120 fps** | **what we use**: 2×2 pixel binning, centre of the sensor |
| 2028×1080 (~1080p) | 75 fps | |
| 2028×1520 | 54 fps | |
| 4056×2160 (4K) | 19.6 fps | |
| 4056×3040 (full 12 MP) | 14 fps | |

Why we chose the lowest resolution:
- **Speed.** We output 200 values/s. At 120 fps a new angle measurement arrives every 8 ms. At 4K one
  arrives every 51 ms, so each value would be repeated about 10 times and the output would follow
  changes in wind speed about 6 times more slowly.
- **Processing.** 4K has about 6 times more pixels per frame for the Pi to process, so the real
  frame rate would be below the 19.6 fps the sensor allows.
- **Resolution isn't what limits accuracy.** At 1332×990 the measured angle is steady to about
  ±0.1° at a fixed wind speed. In the assessed runs most of the remaining error came from low speeds
  (2-4 m/s), where the pendulum barely moves and the tunnel's pressure-based reference is least reliable
  (with the fan off it reads 0.3-2.4 m/s instead of 0), and from a steady low bias of about 0.25-0.3 m/s,
  not from the camera's resolution.

---

## Connecting to the Pi over SSH

The laptop and the Pi join the same network (a phone hotspot works anywhere; eduroam blocks
connections between devices), and the laptop connects with SSH as user `comp0219`.

### Every time
1. Phone hotspot on. Power the Pi on and wait ~30 s for it to join the hotspot.
2. Find the Pi's address: the hotspot's list of connected devices, or `hostname -I` on the Pi.
3. On the laptop:
   ```bash
   ssh comp0219@<pi-address>
   cd ~/YELO-team5
   source .venv/bin/activate
   ```
   In VS Code: install the **Remote - SSH** extension, `Ctrl+Shift+P` → **Remote-SSH: Connect to Host**,
   enter `comp0219@<pi-address>`, then **File → Open Folder** → `/home/comp0219/YELO-team5`, and select
   `.venv/bin/python` via **Python: Select Interpreter**.

### If SSH won't connect
- `Connection timed out`: the laptop and the Pi aren't on the same network, or the address changed
  (check it again).
- `Connection refused`: SSH is off on the Pi. With a keyboard and monitor on the Pi:
  `sudo systemctl enable --now ssh`.
- `REMOTE HOST IDENTIFICATION HAS CHANGED` after re-imaging the Pi: `ssh-keygen -R <pi-address>`.

### Optional: log in without a password
```bash
ssh-keygen -t ed25519            # on the laptop, once
ssh-copy-id comp0219@<pi-address>
```

---

## Environment setup (one-time, on the Pi)
```bash
git clone <repo-url> ~/YELO-team5
cd ~/YELO-team5
bash setup_pi.sh
```
`setup_pi.sh` installs the camera library, OpenCV and numpy from apt, creates `.venv` with access
to them, and installs the pinned pip packages listed at the top of the script.
To add a dependency, add it (with a version) to `PIP_PACKAGES` in the script and re-run it.
Don't `pip install numpy` or `opencv-python` into `.venv`: they break `picamera2`.

## Running
Run every script from the repo root with `-m`. Only one script can use the camera at a time.

| Command | What it does |
|---|---|
| `python -m scripts.preview_file` | Keeps overwriting `captures/preview.jpg` (open it in VS Code) for aiming and focus |
| `python -m scripts.lock_colour` | Lets auto exposure and white balance settle once, then saves them to `config/camera.yaml` |
| `python -m scripts.snapshot` | Saves one frame to `captures/snapshots/` and prints the centre colour |
| `python -m scripts.arc_stream [--log]` | Live pendulum angle + colour with a browser view at http://localhost:8000; set the pivot and rainbow edge there once (`config/arc.yaml`) |
| `python -m scripts.plot_log` | Plots the newest `logs/arc_*.csv` |
| `python -m scripts.serial_test` | Sends a test ramp at 200 Hz to check the serial link to the logger |
| `python -m scripts.wind_serial --port <device> [--log]` | Real time: Kalman filter on tilt + hue -> wind speed, sent at 200 Hz as `12.345` lines (`--port -` to test without serial) |
| `python -m scripts.steps_from_logger <vdas.csv> <arc log>` | Pairs the tunnel's speed with the pendulum's steady angle on each step of a session |
| `python -m scripts.combine_runs --run ...` | Calibration curve: average of the sessions' curves, saved to `calibration/calibration.json` |
| `python -m scripts.build_fusion` | Hue map for the Kalman filter's hue measurement, saved to `calibration/fusion.json` |
| `python -m scripts.score <aligned.csv>` | MSE / RMSE of a logged run against the tunnel, for 0-10 m/s and for 2-10 m/s (the scored range) |

`fit_calibration` and `tunnel_calibration` fit a single session (used by the scripts above).

Step-by-step guides: [docs/calibration_procedure.md](docs/calibration_procedure.md) (a tunnel session)
and [docs/demo_procedure.md](docs/demo_procedure.md) (a demo run).

## Repo layout
```
windcam/       sensor code: camera, arc tracker, Kalman filter, hue map, calibration curve
scripts/       runnable tools (live output, calibration, scoring)
config/        camera settings (locked exposure / white balance) and tracker setup (pivot, rainbow edge)
calibration/   calibration.json (angle -> speed), fusion.json (hue map), the two tunnel sessions
               they are built from (steps, per-frame data, logger files in tunnel_runs/)
logs/          Pi logs: arc_<time>.csv every camera frame (angle, hue, saturation, value),
               wind_<time>.csv every value sent
Group5/        WindTunnelLogger files of assessed runs 3, 4 and 5
docs/          calibration and demo procedures
captures/      images and video (not committed)
```
