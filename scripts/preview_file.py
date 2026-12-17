"""Tunnel-free preview: keeps overwriting captures/preview.jpg. Open that file in
VS Code - the image viewer reloads whenever it changes. Ctrl+C to stop."""
import os
import time
from pathlib import Path

import cv2

from windcam.camera import open_camera

OUT = Path("captures/preview.jpg")
FPS = 5


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUT.with_name("preview_tmp.jpg")
    cam = open_camera()
    print(f"Writing {OUT} at ~{FPS} fps - open it in VS Code. Ctrl+C to stop.")
    last_print = 0.0
    try:
        while True:
            frame = cam.capture_array("main")
            cv2.imwrite(str(tmp), frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
            os.replace(tmp, OUT)  # swap in the new file in one step so VS Code never shows a half-written image
            if time.time() - last_print > 1.0:
                print(f"mean brightness {frame.mean():5.1f} / 255", end="\r")
                last_print = time.time()
            time.sleep(1 / FPS)
    except KeyboardInterrupt:
        pass
    finally:
        cam.stop()
        cam.close()


if __name__ == "__main__":
    main()