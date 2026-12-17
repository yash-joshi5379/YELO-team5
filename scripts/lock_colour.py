"""Let auto exposure + auto white balance settle once, then freeze the values
into config/camera.yaml so colours stay constant from run to run.

Run with the final lighting on. For the best white balance, hold a white or
light-grey card where the pendulum window will be while this runs.
"""
import time

import numpy as np

from windcam.camera import load_config, open_camera, save_config

SETTLE_S = 3.0


def main():
    cfg = load_config()
    cam = open_camera(cfg, auto=True)
    time.sleep(SETTLE_S)
    md = cam.capture_metadata()
    frame = cam.capture_array("main")
    cam.stop()
    cam.close()

    cfg["exposure_us"] = int(md["ExposureTime"])
    cfg["analogue_gain"] = round(float(md["AnalogueGain"]), 3)
    r_gain, b_gain = md["ColourGains"]
    cfg["colour_gains"] = [round(float(r_gain), 4), round(float(b_gain), 4)]
    save_config(cfg)

    clipped = np.mean(frame.max(axis=2) >= 250) * 100
    print(f"Locked: exposure {cfg['exposure_us']} us, gain {cfg['analogue_gain']}, "
          f"colour gains (R, B) {cfg['colour_gains']}")
    print(f"Clipped pixels: {clipped:.2f} %")
    if clipped > 1.0:
        print("  -> too bright: close the lens aperture a bit or lower exposure_us, then re-run snapshot.py")
    if cfg["analogue_gain"] > 4.0:
        print("  -> high gain = noisy colour: add more light or open the aperture")


if __name__ == "__main__":
    main()