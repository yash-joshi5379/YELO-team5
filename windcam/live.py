"""Run the camera and the arc tracker in a background thread.

    tracker = LiveTracker(on_frame=my_callback)   # my_callback(t, measurement_or_None)
    tracker.start()
    ...
    tracker.stop()

Every camera frame (~120/s) is measured and handed to on_frame, called from
the camera thread, so keep it quick. tracker.latest is the newest
(time, measurement) and tracker.fps the measured frame rate.
"""
from __future__ import annotations

import threading
import time

from windcam.arc_tracker import ArcSampler, load_arc_config, measure


class LiveTracker:
    def __init__(self, on_frame=None, camera=None):
        self.on_frame = on_frame
        self._camera = camera            # for testing: any object with capture_array/stop/close
        self.latest = (None, None)
        self.fps = 0.0
        self._stop = threading.Event()
        self._thread = None
        self.error = None

    def start(self):
        cfg = load_arc_config()
        if not cfg.ready:
            raise SystemExit("config/arc.yaml has no pivot / rainbow edge yet: run `python -m scripts.arc_stream`, "
                             "click Set pivot and Set rainbow edge, then try again.")
        if self._camera is None:
            from windcam.camera import open_camera
            try:
                self._camera = open_camera()
            except RuntimeError as e:
                raise SystemExit(f"Could not open the camera ({e}). Is another script using it? Stop it first.")
        self._cfg = cfg
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def _run(self):
        sampler, prev = None, None
        n, t0 = 0, time.perf_counter()
        try:
            while not self._stop.is_set():
                frame = self._camera.capture_array("main")
                t = time.time()
                if sampler is None or sampler.shape != frame.shape:
                    sampler = ArcSampler(self._cfg, frame.shape)
                    sampler.shape = frame.shape
                m = measure(frame, sampler, prev)
                prev = m
                self.latest = (t, m)
                if self.on_frame is not None:
                    self.on_frame(t, m)
                n += 1
                if time.perf_counter() - t0 >= 1.0:
                    self.fps, n, t0 = n / (time.perf_counter() - t0), 0, time.perf_counter()
        except Exception as e:          # surface camera errors to the main thread
            self.error = e
            raise

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3)
        if self._camera is not None:
            try:
                self._camera.stop()
                self._camera.close()
            except Exception:
                pass
