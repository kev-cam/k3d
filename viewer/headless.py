#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Drive the viewer in a headless Chromium: for the test, and to take pictures of a scene.

    python3 viewer/headless.py SCENE_FOLDER [MORE_FOLDERS ...] -o OUT_FOLDER [--times 10 600] [--seats a b | --seats all]
                               [--turn -60 0 60]
    python3 viewer/headless.py SCENE_FOLDER -o OUT_FOLDER --speed 100000 300000 0 [--gpu] [--browser PATH]

Starts viewer/serve.py on a free local port, opens the scene in a headless
browser (drawn in software, so no graphics card is needed), and saves one
picture per seat and time as OUT_FOLDER/<seat>-<seconds>.png, plus shots.json
with what the page reported for each picture. --turn turns the visitor's head by
that many degrees to the left (the name then ends in, for example, -turn60).

With --speed it takes no pictures: it plays the scene for five seconds at each
splat budget given (0 = everything loaded) and prints the frames a second, how
far video and sound were from the clock, and what drew the picture. Add --gpu
to let the browser use the graphics card; only then do the numbers say anything
about a real screen. (On Windows, run it with Cygwin's Python and give the
installed browser with --browser.)

The browser is looked for in this order: the K3D_CHROMIUM variable, a chromium or
chrome on the PATH, a copy under /opt/k3d, Playwright's cache. `--install` fetches
Chrome for Testing (headless shell) into /opt/k3d/chrome when none is found.

Uses only the standard library, apart from the pictures (Pillow, numpy) in the
helpers the test uses. Talks to the browser over its DevTools socket directly.
"""
import argparse
import base64
import glob
import io
import json
import os
import shutil
import socket
import ssl
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
INSTALL_DIR = "/opt/k3d/chrome"


def find_browser():
    """Path of a Chromium that can run headless, or None."""
    cands = []
    env = os.environ.get("K3D_CHROMIUM")
    if env:
        cands.append(env)
    for name in ("chromium", "chromium-browser", "google-chrome", "google-chrome-stable", "chrome", "chrome-headless-shell"):
        p = shutil.which(name)
        if p:
            cands.append(p)
    cands += sorted(glob.glob(os.path.join(INSTALL_DIR, "*", "chrome-headless-shell")), reverse=True)
    cands += sorted(glob.glob(os.path.join(INSTALL_DIR, "*", "chrome")), reverse=True)
    home = os.path.expanduser("~")
    cands += sorted(glob.glob(os.path.join(home, ".cache", "ms-playwright", "chromium-*", "chrome-linux*", "chrome")), reverse=True)
    cands += sorted(glob.glob(os.path.join(home, ".cache", "ms-playwright", "chromium_headless_shell-*", "*", "chrome-headless-shell")), reverse=True)
    for c in cands:
        if os.path.isfile(c) and os.access(c, os.X_OK):
            return c
    return None


def install_browser(dest=INSTALL_DIR):
    """Fetch the current stable headless shell of Chrome for Testing into dest. Returns its path."""
    index = "https://googlechromelabs.github.io/chrome-for-testing/last-known-good-versions-with-downloads.json"
    with urllib.request.urlopen(index, timeout=60) as r:
        info = json.load(r)
    stable = info["channels"]["Stable"]
    url = next(d["url"] for d in stable["downloads"]["chrome-headless-shell"] if d["platform"] == "linux64")
    os.makedirs(dest, exist_ok=True)
    with urllib.request.urlopen(url, timeout=600) as r:
        blob = r.read()
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        z.extractall(dest)
    path = os.path.join(dest, "chrome-headless-shell-linux64", "chrome-headless-shell")
    os.chmod(path, 0o755)
    return path


class WebSocket:
    """Just enough of RFC 6455 to talk to the browser on this machine."""

    def __init__(self, host, port, path, timeout=120):
        self.sock = socket.create_connection((host, port), timeout=timeout)
        key = base64.b64encode(os.urandom(16)).decode()
        self.sock.sendall(("GET %s HTTP/1.1\r\nHost: %s:%d\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
                           "Sec-WebSocket-Key: %s\r\nSec-WebSocket-Version: 13\r\n\r\n" % (path, host, port, key)).encode())
        self.buf = b""
        while b"\r\n\r\n" not in self.buf:
            chunk = self.sock.recv(4096)
            if not chunk:
                raise ConnectionError("the browser closed the connection")
            self.buf += chunk
        head, self.buf = self.buf.split(b"\r\n\r\n", 1)
        if b" 101 " not in head.split(b"\r\n")[0]:
            raise ConnectionError("the browser refused the connection: %r" % head[:80])

    def _read(self, n):
        while len(self.buf) < n:
            chunk = self.sock.recv(max(65536, n - len(self.buf)))
            if not chunk:
                raise ConnectionError("the browser closed the connection")
            self.buf += chunk
        out, self.buf = self.buf[:n], self.buf[n:]
        return out

    def send(self, text):
        data = text.encode("utf-8")
        head = bytearray([0x81])
        n = len(data)
        if n < 126:
            head.append(0x80 | n)
        elif n < 65536:
            head.append(0x80 | 126)
            head += struct.pack(">H", n)
        else:
            head.append(0x80 | 127)
            head += struct.pack(">Q", n)
        mask = os.urandom(4)
        head += mask
        self.sock.sendall(bytes(head) + (_mask(data, mask) if n else b""))

    def recv(self):
        parts = []
        while True:
            b0, b1 = self._read(2)
            op, n = b0 & 0x0F, b1 & 0x7F
            if n == 126:
                n = struct.unpack(">H", self._read(2))[0]
            elif n == 127:
                n = struct.unpack(">Q", self._read(8))[0]
            mask = self._read(4) if b1 & 0x80 else None
            data = self._read(n)
            if mask:
                data = _mask(data, mask)
            if op == 0x9:                     # ping
                self.sock.sendall(bytes([0x8A, 0x80]) + os.urandom(4))
                continue
            if op == 0xA:
                continue
            if op == 0x8:
                raise ConnectionError("the browser closed the connection")
            parts.append(data)
            if b0 & 0x80:
                return b"".join(parts).decode("utf-8")

    def close(self):
        try:
            self.sock.close()
        except OSError:
            pass


def _mask(data, mask):
    n = len(data)
    key = (mask * (n // 4 + 1))[:n]
    return (int.from_bytes(data, "big") ^ int.from_bytes(key, "big")).to_bytes(n, "big")


class Browser:
    """One headless browser with one page."""

    def __init__(self, path=None, size=(960, 540), extra_args=(), quiet=True, gpu=False):
        self.path = path or find_browser()
        if not self.path:
            raise RuntimeError("no Chromium found; set K3D_CHROMIUM or run viewer/headless.py --install")
        self.profile = tempfile.mkdtemp(prefix="k3d-browser-")
        self.console = []          # text of console messages and page errors
        self.requests = []         # every address the page asked for
        self._id = 0
        self._events = []
        profile = self.profile
        if sys.platform == "cygwin":       # a Windows browser started from Cygwin wants a Windows path
            profile = subprocess.check_output(["cygpath", "-w", self.profile]).decode().strip()
        if gpu:
            # the machine's graphics card, and frames as fast as they can be made (no 60 a second limit)
            draw = ["--ignore-gpu-blocklist", "--disable-gpu-vsync", "--disable-frame-rate-limit"]
        else:
            draw = ["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"]
        args = [self.path, "--headless=new", "--remote-debugging-port=0", "--user-data-dir=" + profile,
                "--no-first-run", "--no-default-browser-check", "--disable-extensions", "--disable-background-networking",
                "--disable-component-update", "--disable-sync", "--metrics-recording-only", "--no-service-autorun",
                "--ignore-certificate-errors", "--autoplay-policy=no-user-gesture-required"] + draw + [
                "--disable-audio-output", "--hide-scrollbars", "--window-size=%d,%d" % size,
                "--disable-dev-shm-usage", "--no-sandbox"] + list(extra_args) + ["about:blank"]
        if "headless-shell" in os.path.basename(self.path):
            args.remove("--headless=new")
        # It draws to no screen, so it need not know of one. In WSL, asking the desktop first made the
        # start of its drawing process take 40 to 100 seconds on a busy machine, against 2 without.
        env = {k: v for k, v in os.environ.items() if k not in ("DISPLAY", "WAYLAND_DISPLAY")}
        self.proc = subprocess.Popen(args, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL if quiet else None)
        port_file = os.path.join(self.profile, "DevToolsActivePort")
        t0 = time.time()
        while not os.path.exists(port_file) or os.path.getsize(port_file) == 0:
            if self.proc.poll() is not None:
                raise RuntimeError("the browser exited at once (code %s)" % self.proc.returncode)
            if time.time() - t0 > 60:
                self.close()
                raise RuntimeError("the browser did not start within 60 s")
            time.sleep(0.05)
        with open(port_file) as f:
            lines = f.read().split("\n")
        self.ws = WebSocket("127.0.0.1", int(lines[0]), lines[1].strip())
        target = self.call("Target.createTarget", {"url": "about:blank"}, session=None)["targetId"]
        self.session = self.call("Target.attachToTarget", {"targetId": target, "flatten": True}, session=None)["sessionId"]
        for domain in ("Page", "Runtime", "Network", "Log"):
            self.call(domain + ".enable")
        self.call("Emulation.setDeviceMetricsOverride",
                  {"width": size[0], "height": size[1], "deviceScaleFactor": 1, "mobile": False})

    def call(self, method, params=None, session="page", timeout=180):
        self._id += 1
        msg = {"id": self._id, "method": method, "params": params or {}}
        if session == "page":
            msg["sessionId"] = self.session
        self.ws.send(json.dumps(msg))
        self.ws.sock.settimeout(timeout)
        while True:
            reply = json.loads(self.ws.recv())
            if reply.get("id") == self._id:
                if "error" in reply:
                    raise RuntimeError("%s: %s" % (method, reply["error"].get("message")))
                return reply.get("result", {})
            self._event(reply)

    def _event(self, ev):
        m, p = ev.get("method"), ev.get("params", {})
        if m == "Runtime.consoleAPICalled":
            text = " ".join(str(a.get("value", a.get("description", ""))) for a in p.get("args", []))
            self.console.append("%s: %s" % (p.get("type"), text))
        elif m == "Runtime.exceptionThrown":
            d = p.get("exceptionDetails", {})
            self.console.append("page error: %s %s" % (d.get("text", ""), (d.get("exception") or {}).get("description", "")))
        elif m == "Log.entryAdded":
            e = p.get("entry", {})
            self.console.append("%s: %s %s" % (e.get("level"), e.get("text"), e.get("url", "")))
        elif m == "Network.requestWillBeSent":
            self.requests.append(p.get("request", {}).get("url", ""))

    def open(self, url):
        self.call("Page.navigate", {"url": url})

    def eval(self, expression, timeout=180):
        """Run JavaScript in the page; a promise is waited for. Returns the value."""
        r = self.call("Runtime.evaluate", {"expression": expression, "awaitPromise": True, "returnByValue": True,
                                           "userGesture": True}, timeout=timeout)
        if "exceptionDetails" in r:
            d = r["exceptionDetails"]
            raise RuntimeError("in the page: %s %s" % (d.get("text", ""), (d.get("exception") or {}).get("description", "")))
        return r.get("result", {}).get("value")

    def add_script(self, source):
        """Run this JavaScript before anything else in every page opened from now on."""
        self.call("Page.addScriptToEvaluateOnNewDocument", {"source": source})

    def screenshot(self):
        """PNG bytes of the whole page, as a visitor would see it."""
        return base64.b64decode(self.call("Page.captureScreenshot", {"format": "png"})["data"])

    def close(self):
        try:
            self.ws.close()
        except Exception:
            pass
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        shutil.rmtree(self.profile, ignore_errors=True)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class LocalServer:
    """viewer/serve.py on a free port of this machine, in a thread."""

    def __init__(self, folders, use_tls=True, cert_dir=None):
        sys.path.insert(0, HERE)
        import serve
        self.cert_dir = cert_dir
        self.server = serve.make_server(folders, port=0, bind="127.0.0.1", use_tls=use_tls, cert_dir=cert_dir, quiet=True)
        self.port = self.server.server_address[1]
        self.base = "%s://127.0.0.1:%d" % ("https" if use_tls else "http", self.port)
        self.mounts = list(self.server.mounts)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def picture(data_url):
    """A PNG data URL from the page as a height x width x 3 numpy array."""
    import numpy as np
    from PIL import Image
    raw = base64.b64decode(data_url.split(",", 1)[1])
    return np.asarray(Image.open(io.BytesIO(raw)).convert("RGB")).copy()


def save_picture(data_url, path):
    with open(path, "wb") as f:
        f.write(base64.b64decode(data_url.split(",", 1)[1]))


def take(browser, seat=None, t=None, look=None, wait=True):
    """Set seat, time and view direction, wait until the page shows them, and return the page's snapshot."""
    js = []
    if seat is not None:
        js.append("k3d.setSeat(%s)" % json.dumps(seat))
    if look is not None:
        js.append("k3d.look(%f, %f)" % (look[0], look[1]))
    if t is not None:
        js.append("k3d.seek(%f)" % t)
    js.append("const settled = %s" % ("await k3d.settle(120000)" if wait else "null"))
    js.append("const snap = await k3d.snapshot(); snap.settled = settled; return snap")
    snap = browser.eval("(async () => { %s })()" % "; ".join(j for j in js if j), timeout=300)
    if snap.get("settled") is False:
        # the page gave up waiting for a file or for the room's drawing order: say so, with what it was waiting for
        print("      [picture at t=%s from %s taken before the page was ready: layers %s, displays %s]" % (
            t, seat, json.dumps({k: {x: v.get(x) for x in ("visible", "ready", "seeking", "fileTime", "frameTime")}
                                 for k, v in snap.get("layers", {}).items()}),
            json.dumps({k: {x: v.get(x) for x in ("index", "pending")} for k, v in snap.get("displays", {}).items()})))
        sys.stdout.flush()
    return snap


SPEED_JS = """
(async () => {
  const budgets = %s, seconds = %f, from = %s;       // from: event time to play from, or null for the scene's start
  const gl = k3d.parts.renderer.getContext();
  const ext = gl.getExtension('WEBGL_debug_renderer_info');
  const card = ext ? gl.getParameter(ext.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER);
  const wait = (ms) => new Promise((r) => setTimeout(r, ms));
  const jumps = () => {
    const s = k3d.state();
    return Object.values(s.layers).reduce((a, l) => a + l.jumps, 0) + (s.sound ? s.sound.files.reduce((a, f) => a + f.jumps, 0) : 0);
  };
  const rows = [];
  for (const budget of budgets) {
    k3d.pause();
    const s0 = k3d.state();
    k3d.seek(from === null ? s0.start + Math.min(0.5, (s0.end - s0.start) / 10) : from);
    const shown = k3d.setBudget(budget > 0 ? budget : 1e12);
    await k3d.settle(60000);
    k3d.play();
    await wait(2000);                                   // starting up is not counted
    const j0 = jumps(), f0 = k3d.app.frames, t0 = performance.now(), c0 = k3d.state().t;
    let video = 0, sound = 0, order = 0, ended = false;
    while (performance.now() - t0 < seconds * 1000) {
      await wait(100);
      const s = k3d.state();
      if (!s.playing) { ended = true; break; }
      for (const l of Object.values(s.layers)) if (l.visible) video = Math.max(video, Math.abs(l.drift));
      if (s.sound) for (const f of s.sound.files) if (!f.paused) sound = Math.max(sound, Math.abs(f.drift));
      order = Math.max(order, s.splats ? s.splats.sortMs : 0);
    }
    const f1 = k3d.app.frames, t1 = performance.now(), c1 = k3d.state().t;
    rows.push({ budget, shown, seconds: (t1 - t0) / 1000, frames_per_second: (f1 - f0) / ((t1 - t0) / 1000),
      clock_rate: (c1 - c0) / ((t1 - t0) / 1000), video_off_ms: video * 1000, sound_off_ms: sound * 1000,
      jumps: jumps() - j0, order_ms: order, ended, from: c0, people: Object.values(k3d.state().layers).filter((l) => l.visible).length });
  }
  k3d.pause();
  const s = k3d.state();
  return { card, width: s.width, height: s.height, splats: s.splats, rows };
})()
"""


def speed(browser, budgets, seconds=5.0, start=None):
    """Play for a while from `start` (event time) at each splat budget (0: all that is loaded). Returns what the page measured."""
    return browser.eval(SPEED_JS % (json.dumps(list(budgets)), seconds, json.dumps(start)), timeout=120 + len(budgets) * (90 + seconds))


def main():
    ap = argparse.ArgumentParser(description="Take pictures of a scene with a headless browser.")
    ap.add_argument("folders", nargs="*", help="data folders, as for serve.py; the first scene found is shown")
    ap.add_argument("-o", "--out", help="folder for the pictures")
    ap.add_argument("--scene", help="address of the scene file below /data/ (default: the first one found)")
    ap.add_argument("--times", type=float, nargs="*", default=None, help="event times in seconds (default: two, a third and two thirds in)")
    ap.add_argument("--seats", nargs="*", default=None, help="seat ids, or all (default: the first two)")
    ap.add_argument("--turn", type=float, nargs="*", default=[0.0], help="degrees to turn the head to the left; one picture for each (default: 0)")
    ap.add_argument("--size", default="1280x720")
    ap.add_argument("--budget", type=int, default=0, help="draw at most this many splats")
    ap.add_argument("--browser", help="path of the Chromium to use")
    ap.add_argument("--gpu", action="store_true", help="draw with the machine's graphics card, not in software")
    ap.add_argument("--speed", type=int, nargs="*", default=None, metavar="SPLATS",
                    help="no pictures: play at each of these splat budgets (0 = all loaded) and print frames a second")
    ap.add_argument("--load", type=int, default=0, help="load at most this many splats (the page's own limit otherwise)")
    ap.add_argument("--install", action="store_true", help="fetch a headless Chromium into %s and stop" % INSTALL_DIR)
    args = ap.parse_args()
    if args.install:
        print("installed", install_browser())
        return 0
    if not args.folders or not args.out:
        ap.error("give the data folder(s) and -o OUT_FOLDER")
    w, h = (int(x) for x in args.size.lower().split("x"))
    os.makedirs(args.out, exist_ok=True)
    with LocalServer(args.folders) as server, Browser(args.browser, (w, h), gpu=args.gpu) as browser:
        scene = args.scene
        if not scene:
            with urllib.request.urlopen(server.base + "/scenes.json", context=ssl._create_unverified_context()) as r:
                scenes = json.load(r)["scenes"]
            if not scenes:
                print("no scene file in these folders", file=sys.stderr)
                return 1
            scene = scenes[0]["url"]
        url = "%s/?scene=%s&autostart=1&auto=0&debug=1" % (server.base, scene)
        if args.budget:
            url += "&budget=%d" % args.budget
        if args.load:
            url += "&load=%d" % args.load
        browser.open(url)
        t0 = time.time()
        while not browser.eval("!!(window.k3d && k3d.app && (k3d.app.loaded || k3d.app.errors.length))"):
            if time.time() - t0 > 600:
                print("the scene did not load within 10 minutes", file=sys.stderr)
                return 1
            time.sleep(0.5)
        state = browser.eval("k3d.state()")
        if state["errors"] and not browser.eval("k3d.app.loaded"):
            print("the viewer reported: %s" % "; ".join(state["errors"]), file=sys.stderr)
            return 1
        if args.speed is not None:
            if args.seats:
                browser.eval("k3d.setSeat(%s)" % json.dumps(args.seats[0]))
            result = speed(browser, args.speed or [0], start=args.times[0] if args.times else None)
            print("drawn by: %s, %d x %d pixels, %d splats loaded of %d in the file" % (
                result["card"], result["width"], result["height"],
                result["splats"]["loaded"] if result["splats"] else 0, result["splats"]["whole"] if result["splats"] else 0))
            for r in result["rows"]:
                if r["ended"] and r["seconds"] < 1.0:
                    print("%9d splats: not measured, the scene ended first (it must run for more than three seconds)" % r["shown"])
                    continue
                print("%9d splats: %6.1f frames a second, clock %.3f x real time, video off by at most %.0f ms, "
                      "sound %.0f ms, %d jumps, drawing order took up to %.0f ms, %d cut-out(s) on show%s" % (
                          r["shown"], r["frames_per_second"], r["clock_rate"], r["video_off_ms"], r["sound_off_ms"],
                          r["jumps"], r["order_ms"], r["people"], "  (the scene ended early)" if r["ended"] else ""))
            with open(os.path.join(args.out, "speed.json"), "w") as f:
                json.dump({"url": url.replace(server.base, ""), "speed": result, "console": browser.console[-50:]}, f, indent=1)
            with open(os.path.join(args.out, "speed.png"), "wb") as f:
                f.write(browser.screenshot())
            return 0
        everyone = browser.eval("k3d.app.scene.seats.map((s) => s.id)")
        seats = everyone if args.seats == ["all"] else (args.seats or everyone[:2])
        times = args.times
        if not times:
            a, b = state["start"], state["end"]
            times = [a + (b - a) / 3, a + 2 * (b - a) / 3]
        report = []
        for seat in seats:
            for t, turn in ((t, turn) for t in times for turn in args.turn):
                snap = take(browser, seat, t, (turn, 0.0))
                name = "%s-%07.1f%s.png" % (seat, t, "-turn%g" % turn if turn else "")
                save_picture(snap.pop("png"), os.path.join(args.out, name))
                snap["file"] = name
                report.append(snap)
                print("%s  t=%.1f  %d splats shown  layers %s  slide %s" % (
                    name, snap["t"], snap["splats"]["shown"] if snap["splats"] else 0,
                    {k: bool(v.get("visible")) for k, v in snap["layers"].items()},
                    {k: v["index"] for k, v in snap["displays"].items()}))
        with open(os.path.join(args.out, "page.png"), "wb") as f:
            f.write(browser.screenshot())
        with open(os.path.join(args.out, "shots.json"), "w") as f:
            json.dump({"url": url.replace(server.base, ""), "shots": report, "console": browser.console[-50:]}, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
