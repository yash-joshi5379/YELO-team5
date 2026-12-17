"""Send a test value over the Pi's GPIO UART so you can check the USB-TTL link.

Run:  python -m scripts.serial_test               (sends a slow ramp 0.000-9.999 at 200 Hz)
      python -m scripts.serial_test --port /dev/ttyAMA0 --baud 115200

On the laptop the values should appear in PuTTY / the WindTunnelLogger as the
student reading. Needs no camera or calibration. Ctrl+C to stop.
"""
import argparse
import time

import serial

ap = argparse.ArgumentParser()
ap.add_argument("--port", default="/dev/ttyAMA0")
ap.add_argument("--baud", type=int, default=115200)
ap.add_argument("--rate", type=float, default=200.0)
args = ap.parse_args()

ser = serial.Serial(args.port, args.baud, timeout=0)
period = 1.0 / args.rate
print(f"Sending to {args.port} at {args.baud} baud, {args.rate:g} lines/s. Ctrl+C to stop.")
t0 = next_t = time.perf_counter()
n = 0
try:
    while True:
        value = ((time.perf_counter() - t0) * 0.5) % 10.0   # ramps 0 -> 10 m/s every 20 s
        ser.write(f"{value:.3f}\n".encode())
        n += 1
        if n % int(args.rate) == 0:
            print(f"\rsent {n} lines, last {value:.3f}", end="", flush=True)
        next_t += period
        delay = next_t - time.perf_counter()
        if delay > 0:
            time.sleep(delay)
        elif delay < -0.1:
            next_t = time.perf_counter()
except KeyboardInterrupt:
    print()
finally:
    ser.close()
