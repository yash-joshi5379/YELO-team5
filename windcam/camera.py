"""Open the HQ camera with fixed (locked) exposure and white balance."""
from pathlib import Path

import yaml
from picamera2 import Picamera2

CONFIG_PATH = Path(__file__).resolve().parent.parent / "config" / "camera.yaml"


def load_config(path=CONFIG_PATH):
    with open(path) as f:
        return yaml.safe_load(f)


def save_config(cfg, path=CONFIG_PATH):
    with open(path, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)


def open_camera(cfg=None, auto=False):
    """Start the camera. auto=True leaves auto exposure / white balance on
    (only used by lock_colour.py to find starting values)."""
    cfg = cfg or load_config()
    w, h = cfg["size"]
    frame_us = int(1e6 / cfg["frame_rate"])

    controls = {"FrameDurationLimits": (frame_us, frame_us)}
    if not auto:
        controls.update({
            "AeEnable": False,
            "AwbEnable": False,
            "ExposureTime": int(cfg["exposure_us"]),
            "AnalogueGain": float(cfg["analogue_gain"]),
            "ColourGains": tuple(cfg["colour_gains"]),
        })

    cam = Picamera2()
    video_cfg = cam.create_video_configuration(
        main={"size": (w, h), "format": "RGB888"},   # numpy array comes out in BGR order = OpenCV order
        sensor={"output_size": (w, h), "bit_depth": 10},
        controls=controls,
        buffer_count=4,
    )
    cam.configure(video_cfg)
    cam.start()
    return cam