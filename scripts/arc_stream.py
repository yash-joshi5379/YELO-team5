"""Live pendulum angle + window colour from the arc tracker (windcam/arc_tracker.py),
with a browser view you can also use to set it up.

  python -m scripts.arc_stream                  # live view at http://localhost:8000
  python -m scripts.arc_stream --log            # also save every frame to logs/arc_<time>.csv
  python -m scripts.arc_stream --image a.png    # run on saved image(s) instead of the camera

First time (or after the camera moves): in the browser click "Set pivot" and
click the pivot centre, then "Set rainbow edge" and click the rainbow's outer
edge. Saved to config/arc.yaml.

Every camera frame is measured (the tracker takes ~1 ms). The browser only gets
a few small frames a second, pulled one at a time so it never falls behind.
The CSV has one row per camera frame with its time, for lining up with the
tunnel's reference speed.
"""
import argparse
import csv
import json
import math
import socketserver
import threading
import time
from datetime import datetime
from http import server
from pathlib import Path
from urllib.parse import parse_qs, quote, urlparse

import cv2

from windcam.arc_tracker import ArcSampler, draw, load_arc_config, measure, save_arc_config

PAGE = """<!doctype html>
<html><head><title>Pendulum arc tracker</title></head>
<body style="margin:0;background:#111;color:#eee;font-family:monospace">
<div style="padding:6px 10px">
  <button onclick="setMode('pivot')">Set pivot</button>
  <button onclick="setMode('edge')">Set rainbow edge</button>
  <span id="m" style="color:#ff0"></span>
</div>
<div id="s" style="padding:0 10px 6px">...</div>
<img id="v" style="display:block;max-width:100%;max-height:calc(100vh - 70px);margin:auto;cursor:crosshair">
<script>
const img = document.getElementById('v'), st = document.getElementById('s'), md = document.getElementById('m');
let mode = null;
function setMode(m) {
  mode = m;
  md.textContent = m === 'pivot' ? 'click the centre of the pivot' : 'click the outer edge of the rainbow';
}
img.addEventListener('click', async (e) => {
  if (!mode) return;
  const r = img.getBoundingClientRect();
  const fx = (e.clientX - r.left) / r.width, fy = (e.clientY - r.top) / r.height;
  const res = await fetch(`/click?mode=${mode}&fx=${fx}&fy=${fy}`);
  md.textContent = await res.text();
  mode = null;
});
// Pull one frame at a time, so the view can't fall behind on a slow connection.
let n = 0, t0 = performance.now(), fps = 0;
async function next() {
  try {
    const r = await fetch('/frame.jpg?' + Date.now(), {cache: 'no-store'});
    const status = decodeURIComponent(r.headers.get('X-Status') || '');
    const url = URL.createObjectURL(await r.blob());
    img.onload = () => URL.revokeObjectURL(url);
    img.src = url;
    n++;
    const t = performance.now();
    if (t - t0 > 1000) { fps = n * 1000 / (t - t0); n = 0; t0 = t; }
    st.textContent = status + '   [view ' + fps.toFixed(1) + ' fps]';
  } catch (e) {
    st.textContent = 'no connection to the Pi, retrying...';
    await new Promise(res => setTimeout(res, 1000));
  }
  next();
}
next();
</script>
</body></html>
"""


class State:
    """Shared between the camera loop, the preview encoder and the web server."""

    def __init__(self, cfg, frame_shape):
        self.lock = threading.Lock()
        self.cfg = cfg
        self.shape = frame_shape
        self.sampler = ArcSampler(cfg, frame_shape) if cfg.ready else None
        self.frame = None          # newest camera frame and its measurement
        self.meas = None
        self.status = "starting..."
        self.jpeg = None
        self.jpeg_cond = threading.Condition()

    def click(self, mode, fx, fy):
        H, W = self.shape[:2]
        x, y = fx * W, fy * H
        with self.lock:
            if mode == "pivot":
                self.cfg.pivot = (x, y)
                msg = f"pivot set to ({x:.0f}, {y:.0f})"
                if not self.cfg.wheel_radius:
                    msg += " - now set the rainbow edge"
            elif mode == "edge":
                if self.cfg.pivot is None:
                    return "set the pivot first"
                self.cfg.wheel_radius = math.hypot(x - self.cfg.pivot[0], y - self.cfg.pivot[1])
                msg = f"rainbow radius set to {self.cfg.wheel_radius:.0f} px"
            else:
                return "unknown mode"
            self.sampler = ArcSampler(self.cfg, self.shape) if self.cfg.ready else None
            if self.cfg.ready:
                save_arc_config(self.cfg)
                msg += " (saved to config/arc.yaml)"
        return msg


def status_line(m, fps, t):
    stamp = f"Pi time {time.strftime('%H:%M:%S', time.localtime(t))}.{int(t * 10) % 10}"
    if m is None:
        return f"pendulum not found  [{fps:.0f} fps, {stamp}]"
    return (f"angle {m.angle_deg:+7.2f} deg  hue {m.hue_deg:6.1f} deg (spread {m.hue_spread_deg:4.1f})  "
            f"S {m.sat:3.0f} V {m.val:3.0f}  arcs {m.n_arcs}  [{fps:.0f} fps, {stamp}]")


def camera_loop(cam, st: State, stop: threading.Event, log_path):
    writer = f = None
    if log_path:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        f = open(log_path, "w", newline="")
        writer = csv.writer(f)
        writer.writerow(["t_unix", "angle_deg", "hue_deg", "hue_spread_deg", "sat", "val", "n_arcs"])
    prev, n, t0, fps, last_print, last_flush = None, 0, time.perf_counter(), 0.0, 0.0, time.time()
    try:
        while not stop.is_set():
            frame = cam.capture_array("main")                 # BGR, newest frame
            t = time.time()
            with st.lock:
                sampler = st.sampler
            m = measure(frame, sampler, prev) if sampler else None
            prev = m
            if writer:
                writer.writerow([f"{t:.4f}"] + ([f"{m.angle_deg:.3f}", f"{m.hue_deg:.2f}", f"{m.hue_spread_deg:.2f}",
                                                  f"{m.sat:.0f}", f"{m.val:.0f}", m.n_arcs] if m else ["", "", "", "", "", 0]))
                if t - last_flush > 1.0:
                    f.flush()
                    last_flush = t
            n += 1
            if time.perf_counter() - t0 >= 1.0:
                fps, n, t0 = n / (time.perf_counter() - t0), 0, time.perf_counter()
            line = status_line(m, fps, t) if sampler else "not set up: open the browser view and set the pivot and rainbow edge"
            with st.lock:
                st.frame, st.meas, st.status = frame, m, line
            if time.perf_counter() - last_print >= 0.25:
                last_print = time.perf_counter()
                print(f"{line:<130}", end="\r", flush=True)
    finally:
        if f:
            f.close()


def preview_loop(st: State, stop: threading.Event, width, fps, quality):
    """Draws and encodes the browser preview in its own thread, so it never slows the measurement."""
    while not stop.is_set():
        time.sleep(1.0 / fps)
        with st.lock:
            frame, m, sampler, status = st.frame, st.meas, st.sampler, st.status
        if frame is None:
            continue
        img = draw(frame, sampler, m)
        if width and img.shape[1] > width:
            img = cv2.resize(img, (width, round(img.shape[0] * width / img.shape[1])), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if ok:
            with st.jpeg_cond:
                st.jpeg = (buf.tobytes(), status)
                st.jpeg_cond.notify_all()


def make_handler(st: State):
    class Handler(server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, body: bytes, ctype: str, extra=None):
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            u = urlparse(self.path)
            if u.path in ("/", "/index.html"):
                self._send(PAGE.encode(), "text/html")
            elif u.path == "/frame.jpg":
                with st.jpeg_cond:
                    st.jpeg_cond.wait(timeout=1.0)            # next new frame
                    item = st.jpeg
                if item is None:
                    self.send_error(503, "camera starting")
                    return
                self._send(item[0], "image/jpeg", {"X-Status": quote(item[1])})
            elif u.path == "/click":
                q = parse_qs(u.query)
                try:
                    msg = st.click(q["mode"][0], float(q["fx"][0]), float(q["fy"][0]))
                except (KeyError, ValueError):
                    msg = "bad request"
                self._send(msg.encode(), "text/plain; charset=utf-8")
            elif u.path == "/config":
                c = st.cfg
                self._send(json.dumps({"pivot": c.pivot, "wheel_radius": c.wheel_radius}).encode(), "application/json")
            else:
                self.send_error(404)

    return Handler


class Server(socketserver.ThreadingMixIn, server.HTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def run_images(paths, out_dir: Path):
    cfg = load_arc_config()
    if not cfg.ready:
        raise SystemExit("config/arc.yaml has no pivot / rainbow radius yet: set them in the live view first.")
    out_dir.mkdir(parents=True, exist_ok=True)
    for p in paths:
        frame = cv2.imread(str(p))
        if frame is None:
            print(f"{p}: could not read")
            continue
        m = measure(frame, ArcSampler(cfg, frame.shape))
        cv2.imwrite(str(out_dir / f"{p.stem}_arc.jpg"), draw(frame, ArcSampler(cfg, frame.shape), m))
        print(f"{p.name}: {status_line(m, 0, time.time())}")
    print(f"Annotated images in {out_dir}/")


def main():
    ap = argparse.ArgumentParser(description="Live pendulum angle and colour from the arc tracker.")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--log", nargs="?", const="auto", default=None,
                    help="save every frame to a CSV (default name logs/arc_<date>_<time>.csv)")
    ap.add_argument("--image", nargs="+", type=Path, help="process saved image(s) instead of the camera")
    ap.add_argument("--stream-width", type=int, default=640)
    ap.add_argument("--stream-fps", type=float, default=8)
    ap.add_argument("--quality", type=int, default=60)
    args = ap.parse_args()

    if args.image:
        run_images(args.image, Path("captures/arc_detect"))
        return

    from windcam.camera import load_config, open_camera
    try:
        cam = open_camera()
    except RuntimeError as e:
        raise SystemExit(f"Could not open the camera ({e}).\n"
                         "Is another script using it (preview_file, wind_serial)? Stop it with Ctrl+C first.")
    w, h = load_config()["size"]
    st = State(load_arc_config(), (h, w, 3))
    log_path = None
    if args.log:
        log_path = Path(f"logs/arc_{datetime.now():%Y%m%d_%H%M%S}.csv") if args.log == "auto" else Path(args.log)
        print(f"Logging every frame to {log_path}")

    stop = threading.Event()
    threads = [threading.Thread(target=camera_loop, args=(cam, st, stop, log_path), daemon=True),
               threading.Thread(target=preview_loop, args=(st, stop, args.stream_width, args.stream_fps, args.quality),
                                daemon=True)]
    for t in threads:
        t.start()
    httpd = Server(("", args.port), make_handler(st))
    print(f"Open http://localhost:{args.port} in a browser on the laptop (VS Code Remote-SSH forwards the port; "
          f"with plain ssh, connect with -L {args.port}:localhost:{args.port}). Ctrl+C to stop.")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print()
    finally:
        stop.set()
        httpd.server_close()
        threads[0].join(timeout=3)
        cam.stop()
        cam.close()


if __name__ == "__main__":
    main()
