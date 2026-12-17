"""Grab one frame with the locked settings, save it, and print the colour of
a 50x50 px patch in the centre of the image."""
import time
from datetime import datetime
from pathlib import Path

import cv2

from windcam.camera import open_camera

OUT_DIR = Path("captures/snapshots")
HALF = 25  # half-size of the centre patch in px


def main():
    cam = open_camera()
    time.sleep(1.0)  # let the locked controls take effect
    frame = cam.capture_array("main")  # BGR
    md = cam.capture_metadata()
    cam.stop()
    cam.close()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"snap_{datetime.now():%Y%m%d_%H%M%S}.png"
    cv2.imwrite(str(path), frame)

    h, w = frame.shape[:2]
    patch = frame[h // 2 - HALF:h // 2 + HALF, w // 2 - HALF:w // 2 + HALF]
    b, g, r = patch.reshape(-1, 3).mean(axis=0)
    hh, s, v = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV).reshape(-1, 3).mean(axis=0)

    print(f"Saved {path}  ({w}x{h})")
    print(f"Camera applied: exposure {md['ExposureTime']} us, gain {md['AnalogueGain']:.2f}, "
          f"colour gains {tuple(round(x, 3) for x in md['ColourGains'])}")
    print(f"Centre patch RGB = ({r:.1f}, {g:.1f}, {b:.1f})")
    print(f"Centre patch HSV = (H {hh * 2:.1f} deg, S {s:.1f}, V {v:.1f})  [S, V out of 255]")


if __name__ == "__main__":
    main()