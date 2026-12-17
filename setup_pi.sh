#!/usr/bin/env bash
# One-time environment setup on a Raspberry Pi 5 (Raspberry Pi OS Bookworm, 64-bit).
# Usage (from the repo root): bash setup_pi.sh
#
# Two sources of packages:
#   apt  -> picamera2, OpenCV, numpy. picamera2 can't be pip-installed on the Pi, and
#           OpenCV/numpy must be the system builds that match it.
#           Do NOT pip install numpy or opencv-python into .venv - it breaks picamera2.
#   pip  -> pure-Python packages, pinned below, installed into .venv.
set -euo pipefail

APT_PACKAGES=(python3-picamera2 python3-opencv python3-numpy python3-scipy python3-matplotlib python3-venv)
PIP_PACKAGES=(
  "pyyaml==6.0.2"
  "pyserial==3.5"
)

sudo apt update
sudo apt install -y "${APT_PACKAGES[@]}"

# --system-site-packages lets .venv see the apt-installed camera library and OpenCV
python3 -m venv --system-site-packages .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install "${PIP_PACKAGES[@]}"

.venv/bin/python -c "import cv2, numpy, scipy, matplotlib, picamera2, yaml, serial; print('OK  opencv', cv2.__version__, ' numpy', numpy.__version__)"
rpicam-hello --list-cameras