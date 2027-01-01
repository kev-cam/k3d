#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Test the viewer with a made-up scene in a headless browser.

    python3 tests/test_viewer.py [--shots FOLDER] [--keep] [--browser PATH] [--no-vr]

What it does:

1. Makes a scene with viewer/make_demo.py in a temporary folder: a box room of
   splats, a flat "speaker" video with a matte whose squares spell the frame
   number, two placed tones and unplaced noise, three slides, captions, two seats.
2. Serves it with viewer/serve.py over HTTPS (self-signed certificate made for the
   test) and checks the server: ranges, and that nothing outside the folders is served.
3. Opens the page in a headless Chromium (software drawing) and checks the
   pictures: not blank, the two seats differ, the right slide at the right time,
   the video layer in step with the page clock (standing still and playing),
   the lectern drawn in front of the speaker, hardly-seen parts faded, thinning,
   both room formats, sound placed left and right, captions, and that the page
   asked for nothing outside this machine.
   Two more scenes are made from the same parts with viewer/mkscene.py: one with no
   room (its made-up layout), and one from parts in the other tools' formats (camera
   file, cut-out window, display corners in camera pixels, sync file), where the
   speaker and the display must come out standing where they were.
4. Enters VR against an emulated headset (IWER, fetched by
   `viewer/get_vendor.sh --dev`): two eyes drawn, the head put at the seat,
   controller buttons and the pointer. This is an emulation in a desktop
   browser. It says nothing about speed, comfort or sound on a real headset.

Needs numpy, Pillow, ffmpeg and a Chromium (see viewer/headless.py for where it
is looked for; `python3 viewer/headless.py --install` fetches one to /opt/k3d/chrome).
Prints PASS/FAIL lines and exits non-zero when anything failed. Most of the time goes
into software drawing, so the parts that need a browser run side by side, each in a
browser of its own, and only the part that measures time runs alone. `--no-vr` leaves part 4 out; `--parts` runs only the parts named.
"""
import argparse
import http.client
import json
import os
import shutil
import ssl
import stat
import subprocess
import sys
import tempfile
import threading
import time
import traceback

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VIEWER = os.path.join(ROOT, "viewer")
sys.path.insert(0, VIEWER)
import headless  # noqa: E402
import make_demo  # noqa: E402
import mkscene  # noqa: E402
import serve  # noqa: E402

results = []


_mine = threading.local()                     # what the part running on this thread has said so far, and its stop watch
_mouth = threading.Lock()


def say(text):
    """Print a line; from a part that runs beside others, keep it until that part is done."""
    lines = getattr(_mine, "lines", None)
    if lines is not None:
        lines.append(text)
    else:
        print(text)
        sys.stdout.flush()


def check(name, ok, detail=""):
    say("%s  %s%s" % ("PASS" if ok else "FAIL", name, ("  (%s)" % detail) if detail else ""))
    results.append(bool(ok))
    return ok


def skip(name, why):
    say("SKIP  %s  (%s)" % (name, why))


def lap(name):
    """Say how long the step just finished took."""
    now = time.time()
    say("      [%s: %.0f s]" % (name, now - getattr(_mine, "since", now)))
    _mine.since = now


def run_part(name, work):
    """Run one part of the test; its lines come out together at its end. A part that breaks is a failed check."""
    _mine.lines, _mine.since = [], time.time()
    t0 = time.time()
    try:
        work()
    except Exception as e:
        check("%s: this part ran to its end" % name, False, "%s: %s" % (type(e).__name__, str(e)[:300]))
        say(traceback.format_exc())
    with _mouth:
        print("--- %s: %.0f s\n%s" % (name, time.time() - t0, "\n".join(_mine.lines)))
        sys.stdout.flush()


# --- pictures -----------------------------------------------------------------

def sample(img, corners, fx, fy, half=2):
    """Mean colour around the point at fractions (fx from the left, fy from the top) of a four-corner patch."""
    tl, tr, br, bl = (np.array(c, float) for c in corners)
    top = tl + (tr - tl) * fx
    bottom = bl + (br - bl) * fx
    x, y = top + (bottom - top) * fy
    xi, yi = int(round(x)), int(round(y))
    h, w = img.shape[:2]
    if not (half <= xi < w - half and half <= yi < h - half):
        return None
    return img[yi - half:yi + half + 1, xi - half:xi + half + 1].reshape(-1, 3).mean(0)


def nearest(colour, palette):
    d = [float(np.linalg.norm(np.array(colour, float) - np.array(p, float))) for p in palette]
    return int(np.argmin(d))


def read_frame_number(img, corners, code):
    """The frame number spelt by the squares on the speaker layer, or None if it cannot be read."""
    vals = []
    for i in range(code["cols"] * code["rows"]):
        row, col = divmod(i, code["cols"])
        c = sample(img, corners, code["x0"] + (col + 0.5) * code["cell_x"], code["y0"] + (row + 0.5) * code["cell_y"], 1)
        if c is None:
            return None
        vals.append(float(c.mean()))
    white, black = vals[0], vals[1]
    if white - black < 60:
        return None
    mid = (white + black) / 2
    k = 0
    for v in vals[2:]:
        k = (k << 1) | (1 if v > mid else 0)
    return k


def slide_shown(img, corners, colours):
    """Which slide colour fills the display in the picture (sampled near its corners, away from the numeral)."""
    votes = []
    for fx, fy in ((0.12, 0.15), (0.88, 0.15), (0.12, 0.85), (0.88, 0.85)):
        c = sample(img, corners, fx, fy, 3)
        if c is not None:
            votes.append(nearest(c, colours))
    if not votes:
        return None
    return max(set(votes), key=votes.count)


def not_blank(img):
    return float(img.std()) > 18 and len(np.unique(img.reshape(-1, 3)[::37], axis=0)) > 50


def difference(a, b):
    return float(np.abs(a.astype(np.int16) - b.astype(np.int16)).mean())


# --- the server, without a browser ---------------------------------------------------

def fetch(port, path, method="GET", headers=None):
    conn = http.client.HTTPSConnection("127.0.0.1", port, context=ssl._create_unverified_context(), timeout=20)
    try:
        conn.putrequest(method, path, skip_accept_encoding=True)
        for k, v in (headers or {}).items():
            conn.putheader(k, v)
        conn.endheaders()
        r = conn.getresponse()
        return r.status, dict((k.lower(), v) for k, v in r.getheaders()), r.read()
    finally:
        conn.close()


def server_checks(server, demo, outside_secret):
    port = server.port
    status, head, body = fetch(port, "/")
    check("server: the page is served over HTTPS", status == 200 and b"k3d" in body and head.get("content-type", "").startswith("text/html"))
    csp = head.get("content-security-policy", "")
    check("server: the page may only load from its own address", "default-src 'self'" in csp and "connect-src 'self'" in csp)

    status, head, body = fetch(port, "/scenes.json")
    scenes = json.loads(body)["scenes"] if status == 200 else []
    check("server: the scene is listed", len(scenes) == 1 and scenes[0]["url"].endswith("/scene.json"), str(scenes)[:100])

    with open(os.path.join(demo, "room.ply"), "rb") as f:
        whole = f.read()
    status, head, body = fetch(port, "/data/demo/room.ply", headers={"Range": "bytes=1000-1999"})
    check("server: a byte range", status == 206 and body == whole[1000:2000]
          and head.get("content-range") == "bytes 1000-1999/%d" % len(whole), "status %d, %d bytes" % (status, len(body)))
    status, head, body = fetch(port, "/data/demo/room.ply", headers={"Range": "bytes=-300"})
    check("server: the last bytes of a file", status == 206 and body == whole[-300:])
    status, head, body = fetch(port, "/data/demo/room.ply", headers={"Range": "bytes=%d-" % (len(whole) - 77)})
    check("server: a range to the end", status == 206 and body == whole[-77:])
    status, head, body = fetch(port, "/data/demo/room.ply", headers={"Range": "bytes=%d-" % (len(whole) + 5)})
    check("server: a range past the end is refused", status == 416 and head.get("content-range") == "bytes */%d" % len(whole), "status %d" % status)
    status, head, body = fetch(port, "/data/demo/room.ply", method="HEAD")
    check("server: HEAD gives the size and no body", status == 200 and head.get("content-length") == str(len(whole)) and body == b"")
    status, head, body = fetch(port, "/data/demo/scene.json", method="POST")
    check("server: only GET and HEAD", status == 405, "status %d" % status)

    bad = [
        "/data/demo/../../../../etc/passwd", "/data/demo/%2e%2e/%2e%2e/%2e%2e/etc/passwd",
        "/data/demo/..%2f..%2f..%2fetc%2fpasswd", "/../../etc/passwd", "/data/demo/%5c..%5c..%5cetc%5cpasswd",
        "//etc/passwd", "/data/demo//etc/passwd", "/data//etc/passwd", "/data/demo/link-out.txt", "/data/demo/linkdir/secret.txt",
        "/data/demo/.hidden.json", "/data/nothere/scene.json", "/serve.py", "/headless.py", "/.gitignore",
        "/data/demo/notes.exe", "/data/demo/..", "/data/demo/%00", "/data/demo/slides/../../outside/secret.txt",
        "/data/demo/..%5coutside%5csecret.txt", "/data/outside/secret.txt",
    ]
    leaks = []
    for path in bad:
        try:
            status, head, body = fetch(port, path)
        except (http.client.HTTPException, OSError) as e:      # the server may simply hang up
            status, body = 0, b""
        if status == 200 or outside_secret in body or b"root:" in body:
            leaks.append("%s -> %d" % (path, status))
    check("server: nothing outside the given folders is served (%d tries)" % len(bad), not leaks, "; ".join(leaks))

    local = {"127.0.0.1": True, "192.168.1.20": True, "10.1.2.3": True, "172.20.0.9": True, "169.254.3.4": True,
             "fe80::1": True, "fd00::5": True, "::1": True, "8.8.8.8": False, "2001:4860:4860::8888": False,
             "::ffff:8.8.8.8": False, "::ffff:192.168.0.2": True, "100.64.0.1": False, "nonsense": False}
    wrong = [a for a, want in local.items() if serve.is_local(a) != want]
    check("server: answers only local network addresses", not wrong, "wrong for %s" % wrong if wrong else "")

    key = os.path.join(server.cert_dir, "key.pem")
    mode = stat.S_IMODE(os.stat(key).st_mode)
    with tempfile.TemporaryDirectory() as home:
        here, gone = os.path.join(home, "event"), os.path.join(home, "gone")
        os.mkdir(here)
        os.mkdir(gone)
        nothing = serve.last_folders(home)
        serve.remember_folders(home, serve.mount_folders(["talk=" + here, gone]))
        both = serve.last_folders(home)
        os.rmdir(gone)
        check("server: started without folders, it serves those of the last time that are still there",
              nothing == [] and len(both) == 2 and serve.last_folders(home) == ["talk=" + os.path.realpath(here)], str(both))
    check("server: made its own certificate on first run", os.path.exists(os.path.join(server.cert_dir, "cert.pem")),
          "key file mode %o" % mode)
    try:
        import cryptography  # noqa: F401
        alt = tempfile.mkdtemp(prefix="k3d-cert-")
        path = os.environ.get("PATH", "")
        os.environ["PATH"] = alt                 # no openssl to be found: the fallback must work
        try:
            made = serve.make_certificate(os.path.join(alt, "c.pem"), os.path.join(alt, "k.pem"), ["192.168.1.20"])
        finally:
            os.environ["PATH"] = path
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.load_cert_chain(os.path.join(alt, "c.pem"), os.path.join(alt, "k.pem"))
        check("server: certificate without the openssl program", "cryptography" in made)
        shutil.rmtree(alt, ignore_errors=True)
    except ImportError:
        skip("server: certificate without the openssl program", "the cryptography package is not installed")


# --- the page ------------------------------------------------------------------------

def wait_loaded(b, seconds=120):
    t0 = time.time()
    while time.time() - t0 < seconds:
        if b.eval("!!(window.k3d && k3d.app && (k3d.app.loaded || k3d.app.errors.length))"):
            return b.eval("k3d.app.loaded === true")
        time.sleep(0.2)
    return False


def make_stage_scene(demo, facts):
    """The made-up scene's video, slides and sound put together by mkscene.py with --stage: no cameras, no room.

    Written to demo/stage. Returns the speaker layer of the scene file."""
    fps, frames = facts["fps"], int(facts["seconds"] * facts["fps"])
    w, h = make_demo.VIDEO_W, make_demo.VIDEO_H
    # the figure in the made-up video: head top at y = 20, body down to the picture's lower edge, 160 wide around x = 128
    box = [(128 - 80) / w, 20 / h, (128 + 80) / w, 1.0]
    layer = {"video": facts["videos"]["h264"], "source": "made-up.MTS", "source_size": [w, h], "crop": [0, 0, w, h],
             "fps": "%d/1" % fps, "frames": frames, "t_cam0": 0.0, "t0": 0.0, "rate": 1.0,
             "box": [box] * frames, "state": [1] * frames}
    with open(os.path.join(demo, "speaker.json"), "w") as f:      # beside speaker.mp4, as evpeople.py would leave it
        json.dump(layer, f)
    st = facts["slide_times"] + [facts["seconds"]]
    slides = {"timeline": [{"kind": "deck", "image": "slide-%02d.png" % (i + 1), "start": st[i], "end": st[i + 1],
                            "image_path": os.path.join(demo, "slides", "slide-%02d.png" % (i + 1))} for i in range(3)],
              "recordings": []}
    with open(os.path.join(demo, "slides-event.json"), "w") as f:
        json.dump(slides, f)
    args = mkscene.parser().parse_args(["-o", os.path.join(demo, "stage"), "--title", "Made-up scene without a room", "--stage",
                                        "--layer", os.path.join(demo, "speaker.json"), "--slides", os.path.join(demo, "slides-event.json"),
                                        "--speech", os.path.join(demo, "tone-left.wav"), "--speech-start", "0"])
    scene = mkscene.build(args)
    return scene["layers"][0]


def made_up_camera(pos, target, hfov, width=1920):
    """A camera as `evcam.py export` describes one: position, rotation (room to camera), focal length in pixels."""
    pos = np.array(pos, float)
    z = np.array(target, float) - pos
    z /= np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    rot = np.stack([x, np.cross(z, x), z])
    return {"position": pos.tolist(), "R_room_to_camera": rot.tolist(), "direction": z.tolist(), "hfov_deg": hfov, "k1": 0.0,
            "f_px": width / 2 / np.tan(np.radians(hfov) / 2), "placed": True}


def camera_pixel(view, point, size=(1920, 1080)):
    """Where a room point falls in that camera's picture, and how far in front of the camera it is."""
    c = np.array(view["R_room_to_camera"]) @ (np.array(point, float) - view["position"])
    return (view["f_px"] * c[:2] / c[2] + [(size[0] - 1) / 2, (size[1] - 1) / 2]).tolist(), float(c[2])


FRAME_WIDTH = 0.12          # metres: the dark frame round the display in the scene below


def make_full_scene(demo, facts):
    """The made-up scene once more, this time handed to mkscene.py the way the other tools hand over a real event:
    a camera file with two tripod cameras, the room's PLY, a cut-out described by the window of the camera picture
    it came from, the display's corners in the pixels of both cameras, a sync file, sound and captions.

    Written to demo/full. Returns what the scene must come out as: the speaker's foot and height and the display's
    corners, in room units."""
    u = make_demo.UNIT
    fps, frames = facts["fps"], int(facts["seconds"] * facts["fps"])
    w, h = make_demo.VIDEO_W, make_demo.VIDEO_H
    foot = np.array((-1.6, 6.6, 0.0)) / u                    # where make_demo.py stands the speaker at the start
    tall = make_demo.LAYER_HEIGHT / u
    display = np.array([(-0.6, 7.95, 2.375), (1.8, 7.95, 2.375), (1.8, 7.95, 1.025), (-0.6, 7.95, 1.025)]) / u
    wide = made_up_camera(np.array((0.0, 2.0, 1.5)) / u, np.array((0.4, 7.95, 1.6)) / u, 70)
    close = made_up_camera(np.array((-0.8, 4.2, 1.2)) / u, np.array((-0.4, 7.0, 0.8)) / u, 90)   # at the demo's front seat
    recs, sync = [], {"cameras": []}
    for i, (name, cam) in enumerate((("wide", wide), ("close", close))):
        path = "/made-up/%s.MTS" % name
        view = dict(cam, id="%s_1" % name, file=path, t0=90.0, t1=130.0, station="s%d" % i)
        recs.append({"id": name, "tripod": True, "files": [path], "views": [view]})
        sync["cameras"].append({"file": path, "sync": {"rate": 1.0, "offset": -100.0, "ok": True}})
    cameras = {"scale_note": "made up", "recordings": recs}
    # the cut-out: the window of the close camera's picture that holds the figure, its lower edge at the feet
    (fx, fy), depth = camera_pixel(close, foot)
    ch = tall / depth * close["f_px"]
    cw = ch * w / h
    crop = [fx - cw / 2, fy - ch, cw, ch]
    box = [(crop[0] + 48 / w * cw) / 1920, (crop[1] + 20 / h * ch) / 1080, (crop[0] + 208 / w * cw) / 1920, fy / 1080]
    layer = {"video": facts["videos"]["h264"], "source": "/made-up/close.MTS", "source_size": [1920, 1080], "crop": crop,
             "fps": "%d/1" % fps, "frames": frames, "t_cam0": 100.0, "t0": 0.0, "rate": 1.0, "time": "event",
             "box": [box] * frames, "state": [1] * frames}
    work = os.path.join(demo, "handed-over")
    os.makedirs(work, exist_ok=True)
    shutil.copyfile(os.path.join(demo, facts["videos"]["h264"]), os.path.join(work, "cut.mp4"))
    st = facts["slide_times"] + [facts["seconds"]]
    slides = {"timeline": [{"kind": "deck", "image": "slide-%02d.png" % (i + 1), "start": st[i], "end": st[i + 1],
                            "image_path": os.path.join(demo, "slides", "slide-%02d.png" % (i + 1))} for i in range(3)],
              "recordings": [{"kind": "camera", "files": ["/made-up/%s.MTS" % name], "size": [1920, 1080], "time": "event",
                              "clock": {"rate": 1.0, "offset": -100.0},
                              "corner_stretches": [{"start": 0.0, "end": facts["seconds"], "samples": 24, "how": "fs",
                                                    "quad": [camera_pixel(cam, c)[0] for c in display]}]}
                             for name, cam in (("wide", wide), ("close", close))]}
    for name, doc in (("cameras.json", cameras), ("sync.json", sync), ("cut.json", layer), ("slides.json", slides)):
        with open(os.path.join(work, name), "w") as f:
            json.dump(doc, f)
    args = mkscene.parser().parse_args([
        "-o", os.path.join(demo, "full"), "--title", "Made-up scene, put together from handed-over parts",
        "--cameras", os.path.join(work, "cameras.json"), "--timeline", os.path.join(work, "sync.json"),
        "--room", os.path.join(demo, "room.ply"), "--layer", os.path.join(work, "cut.json"),
        "--slides", os.path.join(work, "slides.json"), "--speech", os.path.join(demo, "tone-left.wav"), "--speech-start", "0",
        "--captions", os.path.join(demo, "captions.vtt"), "--open-at", "1.5"])
    scene = mkscene.build(args)
    scene["displays"][0]["frame_width"] = FRAME_WIDTH / u
    with open(os.path.join(demo, "full", "scene.json"), "w") as f:
        json.dump(scene, f)
    return {"foot": foot.tolist(), "height": tall, "display": display.tolist(), "left_out": scene["left_out"],
            "seats": [s["id"] for s in scene["seats"]], "eye": close["position"]}


def frame_check(img, corners, fx, fy):
    """Just outside the display's picture there must be its dark frame, and beyond that the room again.

    fx, fy: how wide the frame is, as a share of the picture's width and height."""
    sides = [(0.5, -0.5 * fy), (0.5, 1 + 0.5 * fy), (-0.5 * fx, 0.5), (1 + 0.5 * fx, 0.5)]
    far = [(0.5, 1 + 2.5 * fy), (1 + 2.5 * fx, 0.5)]
    dark = [sample(img, corners, x, y, 1) for x, y in sides]
    beyond = [sample(img, corners, x, y, 1) for x, y in far]
    ok = all(c is not None and c.max() < 24 for c in dark) and all(c is not None and c.max() > 50 for c in beyond)
    check("display: its dark frame is drawn round the picture", ok, "brightest channel in the frame %s, beyond it %s" % (
        [None if c is None else int(c.max()) for c in dark], [None if c is None else int(c.max()) for c in beyond]))


def moments(facts):
    """Two times for pictures, in the middle of a video frame: one during the first slide, one during the second."""
    times = [facts["slide_times"][1] / 2, (facts["slide_times"][1] + facts["slide_times"][2]) / 2]
    return [(int(t * facts["fps"]) + 0.5) / facts["fps"] for t in times]


def scene_address(base):
    return "%s/?scene=/data/demo/scene.json&autostart=1&auto=0&debug=1" % base


def clean_page(b, base, part):
    """At the end of a part: nothing was fetched from outside this machine, and the page had no errors."""
    outside = [u for u in b.requests if not (u.startswith(base + "/") or u.startswith("data:") or u.startswith("blob:") or u.startswith("about:"))]
    check("privacy (%s): the page asked for nothing outside this machine (%d requests)" % (part, len(b.requests)), not outside, "; ".join(outside[:3]))
    bad = [c for c in b.console if (c.startswith("error") or c.startswith("page error")) and "favicon" not in c]
    check("page (%s): no errors in the browser console" % part, not bad, "; ".join(bad[:3])[:300])


def picture_checks(b, base, facts, shots):
    """Pictures of the standing scene: seats, times, video frame, slides, lectern, captions."""
    fps, code, colours = facts["fps"], facts["code"], facts["slide_colours"]
    times, st = moments(facts), facts["slide_times"]
    b.open(scene_address(base))
    ok = wait_loaded(b)
    state = b.eval("k3d.state()") if ok else {}
    check("page: the scene loads", ok and not state.get("errors"), "; ".join(state.get("errors", [])) or "; ".join(b.console[-3:]) if not ok else "")
    if not ok:
        return
    check("page: the whole room is loaded from the compact file",
          state["splats"]["loaded"] == facts["packed"] and state["splats"]["seenName"] == "side file",
          "%d splats" % state["splats"]["loaded"])
    check("page: the wall's own splats are taken out where the slide goes", state["splats"]["hidden"] > 50,
          "%d hidden" % state["splats"]["hidden"])
    lap("loading the page")

    # pictures: two seats, two times
    pics = {}
    for seat in facts["seats"]:
        for t in times:
            snap = headless.take(b, seat, t)
            img = headless.picture(snap["png"])
            pics[(seat, t)] = (img, snap)
            if shots:
                headless.save_picture(snap["png"], os.path.join(shots, "%s-t%04.1f.png" % (seat, t)))
    check("pictures: not blank (2 seats x 2 times)", all(not_blank(p[0]) for p in pics.values()),
          "spread of pixel values %s" % ", ".join("%.0f" % p[0].std() for p in pics.values()))
    d_seats = difference(pics[("front", times[0])][0], pics[("back", times[0])][0])
    check("pictures: the two seats differ", d_seats > 12, "mean difference %.1f of 255" % d_seats)
    d_times = difference(pics[("front", times[0])][0], pics[("front", times[1])][0])
    check("pictures: the two times differ", d_times > 0.5, "mean difference %.2f of 255" % d_times)

    # video layer, standing still: the squares on the figure spell the number of the frame
    read, want = [], []
    for (seat, t), (img, snap) in pics.items():
        read.append(read_frame_number(img, snap["layers"]["speaker"]["corners"], code))
        want.append(int(t * fps))
    for k in (3, int(facts["seconds"] * fps) - 4):
        snap = headless.take(b, "back", (k + 0.5) / fps)
        read.append(read_frame_number(headless.picture(snap["png"]), snap["layers"]["speaker"]["corners"], code))
        want.append(k)
    check("video layer: standing still, the picture shows exactly the frame of the clock (%d pictures)" % len(want),
          read == want, "read %s, expected %s" % (read, want))
    lap("pictures")

    # slides
    got, want, pagesays, between = [], [], [], None
    probe = [st[1] - 0.1, st[1] + 0.1, st[2] - 0.1, st[2] + 0.1]
    for t in probe:
        snap = headless.take(b, "front", t)
        img = headless.picture(snap["png"])
        got.append(slide_shown(img, snap["displays"]["screen"]["corners"], colours))
        pagesays.append(snap["displays"]["screen"]["index"])
        want.append(sum(1 for s in st if s <= t) - 1)
        if facts["cues"][0][1] < t < facts["cues"][1][0]:
            between = snap["caption"]
    check("slides: the picture shows the right slide just before and after each change", got == want,
          "at %s s the display shows slides %s, expected %s" % (probe, [g + 1 if g is not None else None for g in got], [w + 1 for w in want]))
    check("slides: the page reports the same", pagesays == want)
    lap("slides")

    # the lectern stands in front of the speaker; the layer must be drawn behind it but in front of the wall
    img, snap = pics[("front", times[0])]
    corners = snap["layers"]["speaker"]["corners"]
    palette = [facts["body_colour"], facts["lectern_colour"]]
    low = sample(img, corners, 0.5, 0.82, 2)
    high = sample(img, corners, 0.5, 0.52, 2)
    check("video layer: drawn behind the lectern and in front of the wall",
          low is not None and high is not None and nearest(low, palette) == 1 and nearest(high, palette) == 0,
          "low %s, high %s" % (np.round(low).tolist() if low is not None else None, np.round(high).tolist() if high is not None else None))
    check("video layer: the page says how far the seat is from the recording camera",
          snap["layers"]["speaker"]["angleFromCamera"] is not None and 0 <= snap["layers"]["speaker"]["angleFromCamera"] < 30,
          "%.1f degrees" % snap["layers"]["speaker"]["angleFromCamera"])
    check("captions: the cue of the moment is shown", snap["caption"] == facts["cues"][0][2], repr(snap["caption"]))
    check("captions: nothing between cues", between == "", repr(between))
    if shots:
        with open(os.path.join(shots, "page.png"), "wb") as f:
            f.write(b.screenshot())
    clean_page(b, base, "pictures")


def playing_checks(b, base, facts, shots):
    """The scene while it plays: video, slides and sound in step with the clock; then where the sound comes from."""
    fps, code, colours, st = facts["fps"], facts["code"], facts["slide_colours"], facts["slide_times"]
    b.open(scene_address(base))
    if not check("playing: the scene loads", wait_loaded(b), "; ".join(b.console[-3:])):
        return

    def play_from(t, run=0.5, patience=30, sound=False):
        """Start playing at t and wait until the clock has really run for `run` seconds
        (with sound=True: and every sound file has really moved on too)."""
        b.eval("k3d.seek(%f); k3d.play()" % t)
        t0 = time.time()
        while time.time() - t0 < patience:
            s = b.eval("k3d.state()")
            if s["playing"] and not s["holding"] and s["t"] > t + run and (
                    not sound or all(not f["paused"] and f["ready"] >= 3 and f["eventTime"] > t + 0.3 for f in s["sound"]["files"])):
                return True
            time.sleep(0.1)
        return False

    # Playing. The room is left out here so that frames come quickly and nothing stands in front
    # of the squares: this part is about time. Software drawing is slow, and a browser hands a
    # page the video picture it fetched when the page last asked, so the picture can be up to one
    # drawn frame old. The limit allows for that.
    full = b.eval("k3d.state()")["splats"]["shown"]
    b.eval("k3d.setSeat('front'); k3d.look(0, 0); k3d.app.room.setBudget(0)")
    # The visitor has seen the scene before pressing Play. The very first drawing with the video takes a second
    # or so in software, and in that one frame the picture is fetched long after the clock was read.
    headless.take(b, "front", 1.0)
    started = play_from(st[1] - 2.0)
    errs, limits, slide_ok, seen_slides, audio_errs, rows, speeds, unread = [], [], True, set(), [], [], [], []
    # Six pictures, and more (up to 16) when drawing is so slow that the six do not reach across a
    # slide change: then the pictures go on to the next change.
    for i in range(16):
        if i >= 6 and len(seen_slides) >= 2:
            break
        snap = b.eval("k3d.snapshot()")
        t = snap["t"]
        if not snap["playing"] or t > facts["seconds"] - 0.3:
            break
        img = headless.picture(snap["png"])
        if shots and i == 1:
            headless.save_picture(snap["png"], os.path.join(shots, "playing.png"))
        k = read_frame_number(img, snap["layers"]["speaker"]["corners"], code)
        errs.append(None if k is None else (k + 0.5) / fps - t)
        speeds.append(snap["framesPerSecond"])
        limits.append(0.1 + min(0.3, 1.0 / max(snap["framesPerSecond"], 0.1)))
        shown = slide_shown(img, snap["displays"]["screen"]["corners"], colours)
        expect = sum(1 for s in st if s <= t) - 1
        if not any(abs(t - s) < 0.15 for s in st):
            seen_slides.add(shown)
            if shown != expect:
                slide_ok = False
        for f in snap["sound"]["files"]:
            audio_errs.append(f["eventTime"] - t)
        rows.append("t=%.2f frame=%s slide=%s" % (t, k, None if shown is None else shown + 1))
        if k is None:                                   # say what the page knew about the video at that frame
            lay = snap["layers"]["speaker"]
            unread.append("t=%.2f: layer shown %s, video ready %s, seeking %s, file time %.2f" % (
                t, lay["visible"], lay["ready"], lay["seeking"], lay["fileTime"]))
            if shots:
                headless.save_picture(snap["png"], os.path.join(shots, "playing-unread-%d.png" % i))
        time.sleep(0.25)
    # The clock against the page's own time, both read from the same drawn frame. The clock follows the
    # first sound file. On a machine too busy to play sound without gaps that file itself runs slow, and
    # the clock with it, as it should: then measure again. A clock that does not go with the sound is a
    # fault of the page, and so is one that never reaches real time.
    laps = []
    for again in range(3):
        first = b.eval("k3d.state()")
        if facts["seconds"] - 0.5 - first["t"] < 2.5:       # slow drawing used up the scene: start again for this
            b.eval("k3d.pause()")
            play_from(1.0)
            first = b.eval("k3d.state()")
        window = min(2.5, facts["seconds"] - 0.5 - first["t"])
        time.sleep(max(0.0, window))
        state = b.eval("k3d.state()")
        took = max(1e-6, state["frameAt"] - first["frameAt"])
        rate = (state["t"] - first["t"]) / took
        sound_rate = (state["sound"]["files"][0]["eventTime"] - first["sound"]["files"][0]["eventTime"]) / took
        laps.append("clock %.3f, sound file %.3f" % (rate, sound_rate))
        if 0.97 < rate < 1.03 or abs(rate - sound_rate) > 0.03:
            break
    # A skip while playing (the visitor presses "forward"): every file has to jump to the new time,
    # and be in step again a second and a half later. (When frames come slowly a file must not
    # overshoot and jump again at every frame.)
    b.eval("k3d.pause()")
    play_from(1.0)
    counts = lambda s: [s["layers"]["speaker"]["jumps"]] + [f["jumps"] for f in s["sound"]["files"]]
    drifts = lambda s: [s["layers"]["speaker"]["drift"]] + [f["drift"] for f in s["sound"]["files"]]
    jumps0, skipped = counts(b.eval("k3d.state()")), None
    b.eval("k3d.seek(6.0)")
    t0 = time.time()
    while time.time() - t0 < 30:
        s = b.eval("k3d.state()")
        if s["playing"] and s["t"] > 7.5:
            skipped = s
            break
        time.sleep(0.1)
    if skipped:
        jumped = [a - c for a, c in zip(counts(skipped), jumps0)]
        off = drifts(skipped)
        check("a skip while playing: every file jumps to the new time and is in step again",
              max(jumped) <= 2 and abs(off[0]) < 0.3 and max(abs(d) for d in off[1:]) < 0.1 and not skipped["layers"]["speaker"]["seeking"],
              "jumps %s; %.1f s later the video is off by %.0f ms, the sound files by %s ms, at %.1f frames a second" % (
                  jumped, skipped["t"] - 6.0, off[0] * 1000, ", ".join("%.0f" % (d * 1000) for d in off[1:]), skipped["framesPerSecond"]))
    else:
        check("a skip while playing: every file jumps to the new time and is in step again", False, "the clock did not get to 7.5 s within 30 s")
    b.eval("k3d.pause(); k3d.setBudget(%d)" % full)
    in_step = bool(errs) and all(e is not None and abs(e) < lim for e, lim in zip(errs, limits))
    check("video layer: playing, the picture stays in step with the clock", started and in_step,
          "video minus clock: %s ms, allowed %s ms at %s frames a second; the file's own time is off by %.0f ms, %d jumps%s" % (
              ", ".join("%.0f" % (e * 1000) if e is not None else "?" for e in errs),
              ", ".join("%.0f" % (lim * 1000) for lim in limits), ", ".join("%.0f" % s for s in speeds),
              state["layers"]["speaker"]["drift"] * 1000, state["layers"]["speaker"]["jumps"],
              "; frame number not readable at " + "; ".join(unread) if unread else ""))
    check("slides: playing, the slide changes when the clock passes the change", slide_ok and len(seen_slides) >= 2, "; ".join(rows))
    check("clock: runs at the speed of real time while playing", window > 1.0 and state["playing"] and 0.97 < rate < 1.03,
          "event seconds a second over %.1f s: %s; at %.1f frames a second" % (window, "; then ".join(laps), state["framesPerSecond"]))
    worst_audio = max(abs(e) for e in audio_errs) if audio_errs else 9
    check("sound: the files stay in step with the clock", worst_audio < 0.1 and state["sound"]["state"] == "running",
          "worst %.0f ms; jumps %s" % (worst_audio * 1000, [f["jumps"] for f in state["sound"]["files"]]))
    lap("playing")

    # sound placed in the room (levels at the two ears, measured inside the page's sound graph)
    not_going = []

    def levels(seat, yaw):
        """The level of each sound file at each ear, read once every file is really playing."""
        b.eval("k3d.setSeat(%s); k3d.look(%f, 0)" % (json.dumps(seat), yaw))
        for attempt in range(3):
            going = play_from(2, run=0.5, sound=True)
            # The ears turn with the drawn frames, and the browser then blends from the old direction to the
            # new: with slow frames half a second can be two of them. So let some frames go by, then a moment.
            # One reading is 0.04 s of sound and can fall into a gap when the machine is starved: take ten.
            s = b.eval("""(async () => {
              const wait = (ms) => new Promise((done) => setTimeout(done, ms));
              for (let i = 0; i < 4; i++) await k3d.nextFrame();
              await wait(300);
              const all = [];
              for (let i = 0; i < 10; i++) { all.push(k3d.app.audio.levels()); await wait(50); }
              const s = k3d.state(), middle = (v) => v.sort((x, y) => x - y)[5];
              s.silent = [];
              for (const id of Object.keys(all[0])) {
                s.sound.levels[id] = { left: middle(all.map((a) => a[id].left)), right: middle(all.map((a) => a[id].right)) };
                const none = all.filter((a) => a[id].left + a[id].right < 1e-4).length;
                if (none) s.silent.push(`${id} from ${k3d.app.seat.id}: ${none} of 10`);
              }
              return s;
            })()""")
            silent.extend(s["silent"])
            b.eval("k3d.pause()")
            if going:
                break
            not_going.append("seat %s, try %d: after 30 s t=%.2f playing=%s holding=%s, files at %s, paused %s, ready %s, failed %s" % (
                seat, attempt + 1, s["t"], s["playing"], s["holding"], ["%.2f" % f["eventTime"] for f in s["sound"]["files"]],
                [f["paused"] for f in s["sound"]["files"]], [f["ready"] for f in s["sound"]["files"]],
                [f["failed"] for f in s["sound"]["files"]]))
        return s["sound"]["levels"]
    silent = []
    ahead = levels("front", 0)
    behind = levels("front", 180)
    far = levels("back", 0)
    lt, rt = ahead["tone-left"], ahead["tone-right"]
    check("sound: the left tone is louder in the left ear, the right tone in the right ear",
          lt["left"] > 1.1 * lt["right"] > 0 and rt["right"] > 1.1 * rt["left"] > 0,
          "left tone L/R %.4f/%.4f, right tone L/R %.4f/%.4f" % (lt["left"], lt["right"], rt["left"], rt["right"]))
    lb, rb = behind["tone-left"], behind["tone-right"]
    check("sound: turning round swaps the ears", lb["right"] > 1.1 * lb["left"] > 0 and rb["left"] > 1.1 * rb["right"] > 0,
          "left tone L/R %.4f/%.4f, right tone L/R %.4f/%.4f" % (lb["left"], lb["right"], rb["left"], rb["right"]))
    near_level = lt["left"] + lt["right"]
    far_level = far["tone-left"]["left"] + far["tone-left"]["right"]
    check("sound: quieter from the seat further away", 0.2 * near_level < far_level < 0.8 * near_level,
          "far/near %.2f" % (far_level / near_level if near_level else 0))
    check("sound: every file got going each time play was pressed", not not_going, "; ".join(not_going))
    if silent:
        say("      [readings without sound: %s]" % "; ".join(silent))
    row = headless.speed(b, [3000], seconds=1.0, start=4.0)["rows"][0]
    check("headless.py --speed: plays from the time it is given, with the speaker on show",
          5.0 < row["from"] < 9.0 and row["people"] == 1 and row["seconds"] >= 1.0,
          "measured from t = %.2f (asked to start at 4, two seconds of warming up), %d cut-out(s), %.1f frames a second" % (
              row["from"], row["people"], row["frames_per_second"]))
    rn = ahead["room"]
    check("sound: the unplaced track is the same in both ears", rn["left"] > 0 and abs(rn["left"] - rn["right"]) < 0.1 * rn["left"],
          "L/R %.4f/%.4f" % (rn["left"], rn["right"]))

    lap("sound")
    clean_page(b, base, "playing")


def unseen_checks(b, base, facts, shots):
    """Hardly seen parts, the grid, thinning, and the room and the speaker in their other file formats."""
    fps, code, times = facts["fps"], facts["code"], moments(facts)
    palette = [facts["body_colour"], facts["lectern_colour"]]
    b.open(scene_address(base))
    if not check("unseen parts: the scene loads", wait_loaded(b), "; ".join(b.console[-3:])):
        return
    full_snap = headless.take(b, "front", times[0])
    full_img = headless.picture(full_snap["png"])

    # parts the cameras hardly saw: look at the weak corner from the front seat
    b.eval("k3d.setMarks('off')")
    plain = headless.picture(headless.take(b, "front", times[0], look=(158, -10))["png"])
    modes = {}
    cover = {}
    for mode in ("fade", "mark", "hide"):
        b.eval("k3d.setMarks(%s)" % json.dumps(mode))
        snap = headless.take(b, "front", times[0], look=(158, -10))
        modes[mode] = headless.picture(snap["png"])
        cover[mode] = [b.eval("k3d.cover(158, -10)"), b.eval("k3d.cover(0, 0)")]
        if shots:
            headless.save_picture(snap["png"], os.path.join(shots, "unseen-%s.png" % mode))
    b.eval("k3d.setMarks('fade'); k3d.look(0, 0)")
    state = b.eval("k3d.state()")
    d = {m: difference(plain, modes[m]) for m in modes}
    pink = float((modes["mark"][..., 0].astype(int) - modes["mark"][..., 1]).mean() - (plain[..., 0].astype(int) - plain[..., 1]).mean())
    check("unseen parts: the page knows which splats the cameras hardly saw",
          state["splats"]["hasSeen"] and abs(state["splats"]["faintShare"] - facts["weak_share"]) < 0.02,
          "%.1f%% of the room" % (100 * state["splats"]["faintShare"]))
    check("unseen parts: faded, marked and hidden each change the picture of the weak corner",
          d["fade"] > 1.5 and d["hide"] > d["fade"] and d["mark"] > 1.5 and pink > 3,
          "difference from as-is: fade %.1f, mark %.1f, hide %.1f; pink shift %.1f" % (d["fade"], d["mark"], d["hide"], pink))
    # The grid that means "nothing recorded here" goes only where the room is not. With the weak corner
    # left out, its lines must be in the picture there; with the corner shown, they must not be.
    def lines(img):
        """Share of the picture in the grid's line colour (bluish, dim, the same everywhere)."""
        i = img.astype(int)
        return float(((np.abs(i[..., 2] - i[..., 1] - 13) <= 4) & (np.abs(i[..., 1] - i[..., 0] - 10) <= 4) & (i[..., 2] > 40) & (i[..., 2] < 60)).mean())
    check("grid: drawn where the room has nothing, and not through the room",
          cover["hide"][0] < 0.3 and cover["mark"][0] > 0.9 and cover["hide"][1] > 0.9 and lines(modes["hide"]) > 0.01 and lines(plain) < 0.002,
          "room fills %.2f of the view at the weak corner when left out, %.2f when shown, %.2f at the display wall; "
          "grid lines in %.1f%% and %.2f%% of the picture" % (cover["hide"][0], cover["mark"][0], cover["hide"][1],
                                                            100 * lines(modes["hide"]), 100 * lines(plain)))

    # thinning
    n = full_snap["splats"]["shown"]
    shown = b.eval("k3d.setBudget(%d)" % (n // 4))
    snap = headless.take(b, "front", times[0])
    thin = headless.picture(snap["png"])
    if shots:
        headless.save_picture(snap["png"], os.path.join(shots, "thinned.png"))
    b.eval("k3d.setBudget(%d)" % n)
    back = headless.picture(headless.take(b, "front", times[0])["png"])
    check("thinning: a quarter of the splats still gives a picture, and the full room comes back",
          shown == n // 4 and not_blank(thin) and difference(thin, full_img) > 1 and difference(back, full_img) < 0.5,
          "%d of %d splats; differs from full by %.1f; restored within %.2f" % (shown, n, difference(thin, full_img), difference(back, full_img)))
    # What the page leaves out by itself when frames are slow, on two made-up machines
    ran = b.eval("""(async () => {
      const { Governor } = await import('/js/governor.js');
      const run = (cost) => {
        const g = new Governor();
        let shown = 300000, faintest = 1 / 400, lowest = shown, steps = 0;
        for (let i = 0; i < 40; i++) {
          const todo = g.step(cost(shown, faintest), 14, shown, 40000);
          if (!todo) continue;
          steps++;
          if (todo.faintest) faintest = todo.faintest;
          if (todo.budget) shown = todo.budget;
          lowest = Math.min(lowest, shown);
        }
        return { shown, lowest, faintest, steps, useless: g.useless, ms: cost(shown, faintest) };
      };
      return { pixels: run(() => 60), splats: run((n) => n / 5000), quick: run(() => 12) };
    })()""")
    px, sp, qu = ran["pixels"], ran["splats"], ran["quick"]
    check("slow frames: the page thins the room where that helps, and puts it back where it does not",
          px["shown"] == 300000 and px["useless"] and px["lowest"] < 300000 and sp["ms"] <= 1.35 * 14 and not sp["useless"]
          and sp["shown"] > 40000 and qu["steps"] == 0,
          "pixels are what costs: tried %d, went back to %d; splats are what costs: %d, %.0f ms a frame (wanted 14); quick machine: %d changes" % (
              px["lowest"], px["shown"], sp["shown"], sp["ms"], qu["steps"]))
    lap("unseen parts, thinning")

    # The other forms of the same scene: the room as a PLY instead of the compact file, the speaker
    # as a WebM with its own transparency, placed from the data of the camera that recorded it.
    b.open(scene_address(base).replace("scene.json", "scene-alpha.json") + "&compact=0")
    ok = wait_loaded(b)
    state = b.eval("k3d.state()") if ok else {}
    snap = headless.take(b, "front", times[0]) if ok else None
    ply = headless.picture(snap["png"]) if ok else None
    if ok and shots:
        headless.save_picture(snap["png"], os.path.join(shots, "other-forms.png"))
    d = difference(ply, full_img) if ok else 999
    check("room formats: the PLY gives the same picture as the compact file",
          ok and state["splats"]["seenName"] == "seen" and state["splats"]["loaded"] == facts["splats"] and d < 3,
          "mean difference %.2f of 255" % d)
    if ok:
        corners = snap["layers"]["speaker"]["corners"]
        before = full_snap["layers"]["speaker"]["corners"]
        off = float(np.abs(np.array(corners) - np.array(before)).max())
        check("video layer: placed from the recording camera's data, it stands in the same spot",
              off < 1.0, "corners within %.2f pixels" % off)
        k = read_frame_number(ply, corners, code)
        clear = sample(ply, corners, 0.06, 0.3, 2)          # inside the picture, beside the figure
        same = sample(full_img, before, 0.06, 0.3, 2)
        body = sample(ply, corners, 0.5, 0.52, 2)
        see_through = clear is not None and same is not None and float(np.abs(clear - same).max()) < 12
        check("video layer: a WebM with its own transparency shows the right frame, clear around the figure",
              k == int(times[0] * fps) and see_through and body is not None and nearest(body, palette) == 0,
              "frame %s, expected %d; beside the figure %s against %s" % (
                  k, int(times[0] * fps), None if clear is None else np.round(clear).tolist(), None if same is None else np.round(same).tolist()))

    lap("other file formats")
    clean_page(b, base, "unseen parts")


def made_scene_checks(b, base, facts, shots, demo):
    """Two scenes that mkscene.py makes: one without a room, one from parts handed over by the other tools."""
    fps, code, colours, st = facts["fps"], facts["code"], facts["slide_colours"], facts["slide_times"]
    times, palette = moments(facts), [facts["body_colour"], facts["lectern_colour"]]
    url = scene_address(base)

    # A scene with no room at all: what `mkscene.py --stage` makes when the cameras could not be
    # solved (an event filmed by one camera). Display, speaker and seats stand in a made-up layout.
    stage = make_stage_scene(demo, facts)
    b.open(url.replace("/data/demo/scene.json", "/data/demo/stage/scene.json"))
    ok = wait_loaded(b)
    state = b.eval("k3d.state()") if ok else {}
    check("no room: a scene made with --stage loads", ok and not state.get("errors") and state["splats"]["loaded"] == 0,
          "; ".join(state.get("errors", [])) or "; ".join(b.console[-3:]) if not ok else "")
    if ok:
        got, want, frames, wanted, imgs = [], [], [], [], {}
        for seat, t in (("middle", times[0]), ("middle", times[1]), ("back", times[0])):
            snap = headless.take(b, seat, t)
            img = headless.picture(snap["png"])
            imgs[(seat, t)] = img
            if shots and seat == "middle" and t == times[0]:
                headless.save_picture(snap["png"], os.path.join(shots, "no-room.png"))
            got.append(slide_shown(img, snap["displays"]["screen"]["corners"], colours))
            want.append(sum(1 for s in st if s <= t) - 1)
            frames.append(read_frame_number(img, snap["layers"]["speaker"]["corners"], code))
            wanted.append(int(t * fps))
        corners = np.array(snap["layers"]["speaker"]["corners"])
        check("no room: the right slide and the right video frame are shown from both seats",
              got == want and frames == wanted, "slides %s (expected %s), frames %s (expected %s)" % (
                  [g + 1 if g is not None else None for g in got], [w + 1 for w in want], frames, wanted))
        d = difference(imgs[("middle", times[0])], imgs[("back", times[0])])
        check("no room: the two made-up seats differ", d > 3, "mean difference %.1f of 255" % d)
        said = b.eval("[k3d.app.scene.note, k3d.app.scene.layers[0].note, k3d.app.scene.displays[0].note].join(' | ')")
        told = b.eval("k3d.notes().join(' ')").replace("made-up", "made up")
        check("no room: the scene file and the page say the layout is made up",
              said.replace("made-up", "made up").count("made up") >= 3 and "made up layout" in told
              and "place and size are made up" in told and "no model of the room" in told and stage["height"] > 1.5
              and "no splat model given" in told,
              "the page tells the visitor: %s" % told[:420])

    # The whole way a real event takes: parts in the other tools' formats (camera file, room PLY, cut-out
    # with its window in the camera picture, display corners in camera pixels, sync file) go through
    # mkscene.py, and the page must stand the speaker and the display where they were.
    want = make_full_scene(demo, facts)
    sys.path.insert(0, VIEWER)
    import splatpack
    ply, out = os.path.join(demo, "room.ply"), os.path.join(demo, "cut.splat")
    x = np.asarray(splatpack.read_ply(ply)["x"], float)
    edge = round(float(np.median(x)), 2) + 0.0037         # not on a plane of splats, where rounding would decide
    n = splatpack.pack(ply, out, cuts=["x<%g" % edge])[0]
    left = np.fromfile(out, dtype=[("pos", "<f4", 3), ("rest", "u1", 20)])["pos"][:, 0]
    try:
        splatpack.pack(ply, out, cuts=["sideways<3"])
        refused = False
    except ValueError:
        refused = True
    check("room cut: what lies there is left out, the rest stays, and nonsense is refused",
          n == int((x >= edge).sum()) == len(left) and left.min() >= edge - 1e-4 and 0 < n < len(x) and refused,
          "x<%g: %d of %d splats stay, the lowest at %.3f" % (edge, n, len(x), left.min()))
    b.open(url.replace("/data/demo/scene.json", "/data/demo/full/scene.json"))
    ok = wait_loaded(b)
    state = b.eval("k3d.state()") if ok else {}
    check("handed-over parts: the scene that mkscene.py makes of them loads, room and all",
          ok and not state.get("errors") and state["splats"]["loaded"] == facts["packed"] and state["splats"]["hasSeen"]
          and len(want["seats"]) == 2 and abs(state["t"] - 1.5) < 1e-6, "; ".join(state.get("errors", []) + want["left_out"]) or "%d splats, opened at %.1f s" % (
              (state["splats"]["loaded"], state["t"]) if ok else (0, -1)))
    if ok:
        # From the seat where the close camera stood. The seat faces the display; turn the head to the speaker
        # (by the angle between the two, whichever way brings the speaker to the middle of the picture).
        ahead = headless.take(b, want["seats"][1], times[0], look=(0, 0))
        shown = slide_shown(headless.picture(ahead["png"]), ahead["displays"]["screen"]["corners"], colours)
        frame_check(headless.picture(ahead["png"]), ahead["displays"]["screen"]["corners"], FRAME_WIDTH / 2.4, FRAME_WIDTH / 1.35)
        eye = np.array(want["eye"])
        to_speaker, to_display = np.array(want["foot"]) - eye, np.mean(want["display"], 0) - eye
        turn = float(np.degrees(np.arctan2(to_speaker[0], to_speaker[1]) - np.arctan2(to_display[0], to_display[1])))
        snap, miss = None, 1e9
        for yaw in (turn, -turn):
            s = headless.take(b, want["seats"][1], times[0], look=(yaw, 0))
            d = abs(float(np.mean([c[0] for c in s["layers"]["speaker"]["corners"]])) - s["width"] / 2)
            if d < miss:
                snap, miss = s, d
        img = headless.picture(snap["png"])
        if shots:
            headless.save_picture(snap["png"], os.path.join(shots, "handed-over.png"))
        off = b.eval("""(() => {
          const V = k3d.parts.THREE.Vector3, M = k3d.app.scene.toWorld, want = %s;
          const l = k3d.app.layers[0], d = k3d.app.displays[0];
          const at = (p) => new V(p[0], p[1], p[2]).applyMatrix4(M);
          return { foot: l.foot.distanceTo(at(want.foot)), height: l.height,
                   corners: Math.max(...d.def.corners.map((c, i) => c.distanceTo(at(want.display[i])))) };
        })()""" % json.dumps(want))
        check("handed-over parts: speaker and display stand where they were",
              off["foot"] < 0.03 and abs(off["height"] / want["height"] - 1) < 0.01 and off["corners"] < 0.03,
              "speaker %.3f room units from its place, %.2f tall (expected %.2f); display corners within %.3f" % (
                  off["foot"], off["height"], want["height"], off["corners"]))
        corners = snap["layers"]["speaker"]["corners"]
        k = read_frame_number(img, corners, code)
        low, high = sample(img, corners, 0.5, 0.82, 2), sample(img, corners, 0.5, 0.52, 2)
        check("handed-over parts: the picture has the right video frame and slide, the lectern in front of the speaker, "
              "and the wall's own display taken out",
              k == int(times[0] * fps) and shown == 0 and low is not None and high is not None
              and nearest(low, palette) == 1 and nearest(high, palette) == 0 and state["splats"]["hidden"] > 50,
              "frame %s (expected %d), slide %s, %d wall splats taken out" % (
                  k, int(times[0] * fps), None if shown is None else shown + 1, state["splats"]["hidden"]))

    # A wide window with the person near its edge, walking: the picture must turn about the person, not about the
    # window's middle, or the speaker stands somewhere else for every seat.
    with open(os.path.join(demo, "full", "scene.json"), encoding="utf-8") as f:
        doc = json.load(f)
    view = doc["layers"][0]["view"]
    left, top, wide, high = view["crop"]
    view["path"] = [{"t": times[0], "x": left + 0.9 * wide, "distance": view["distance"]},
                    {"t": times[0] + 2, "x": left + 0.1 * wide, "distance": 1.3 * view["distance"]}]
    with open(os.path.join(demo, "full", "walk.json"), "w", encoding="utf-8") as f:
        json.dump(doc, f)
    b.open(url.replace("/data/demo/scene.json", "/data/demo/full/walk.json"))
    if check("a walking cut-out: the scene loads", wait_loaded(b), "; ".join(b.console[-3:])):
        r, worst, aside = np.array(view["rotation"], float), 0.0, 0.0
        for share in (0.0, 0.5, 1.0):
            ends = []
            for k in view["path"]:
                z = k["distance"]
                ends.append(np.array(view["position"]) + r.T @ np.array([(k["x"] - view["centre"][0]) / view["focal"] * z,
                                                                         (top + high - view["centre"][1]) / view["focal"] * z, z]))
            true = (ends[0] + share * (ends[1] - ends[0])).tolist()
            for seat in want["seats"]:
                off = b.eval("""(async () => {
                  k3d.setSeat(%s); k3d.seek(%f); await k3d.nextFrame(); await k3d.nextFrame();
                  const V = k3d.parts.THREE.Vector3, l = k3d.app.layers[0], c = l.corners(), p = %s;
                  const true_ = new V(p[0], p[1], p[2]).applyMatrix4(k3d.app.scene.toWorld);
                  return [c[3].clone().lerp(c[2], %f).distanceTo(true_), c[3].clone().lerp(c[2], 0.5).distanceTo(true_)];
                })()""" % (json.dumps(seat), times[0] + 2 * share, json.dumps(true), 0.9 - 0.8 * share))
                worst, aside = max(worst, off[0]), max(aside, off[1])
        check("a walking cut-out: from both seats the person stands where the camera's geometry says",
              worst < 0.005 and aside > 0.1, "at most %.4f off; the window's middle is up to %.2f from there" % (worst, aside))

    lap("scenes made by mkscene.py")
    clean_page(b, base, "scenes made by mkscene.py")


AIM_JS = """
(async () => {
  const { THREE, panel, camera, pointers } = k3d.parts;
  panel.draw(true);
  const b = panel.buttons.find((x) => x.id === %s);
  const size = panel.mesh.geometry.parameters;
  const target = new THREE.Vector3(((b.x + b.w / 2) / panel.canvas.width - 0.5) * size.width,
                                   (0.5 - (b.y + b.h / 2) / panel.canvas.height) * size.height, 0);
  panel.mesh.updateMatrixWorld(true);
  target.applyMatrix4(panel.mesh.matrixWorld);
  const one = new THREE.Vector3(1, 1, 1);
  const pose = (p, q) => new THREE.Matrix4().compose(new THREE.Vector3(p.x, p.y, p.z), new THREE.Quaternion(q.x, q.y, q.z, q.w), one);
  const xr = window.__xr, c = xr.controllers.right;
  // The page's room coordinates from the emulator's own, worked out from the head, which is known in both.
  const headWorld = new THREE.Vector3(...k3d.state().head);
  const world = pose(headWorld, camera.getWorldQuaternion(new THREE.Quaternion())).multiply(pose(xr.position, xr.quaternion).invert());
  // where the hand should be, and which way it should point
  const from = headWorld.clone().add(new THREE.Vector3(0.1, -0.25, 0));
  const q = new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 0, -1), target.clone().sub(from).normalize());
  const wanted = pose(from, q);
  const put = (m) => {
    const p = new THREE.Vector3(), r = new THREE.Quaternion(), s = new THREE.Vector3();
    m.decompose(p, r, s);
    c.position.set(p.x, p.y, p.z);
    c.quaternion.set(r.x, r.y, r.z, r.w);
    return m;
  };
  let given = put(world.clone().invert().multiply(wanted));
  for (let i = 0; i < 3; i++) await k3d.nextFrame();
  // The emulator may hold the controller by its grip, a fixed step away from the pointing ray:
  // measure that step on the pointer nearest the hand, and allow for it.
  const near = pointers.filter((p) => p.connected).sort((a, b) =>
    new THREE.Vector3().setFromMatrixPosition(a.controller.matrixWorld).distanceTo(from) -
    new THREE.Vector3().setFromMatrixPosition(b.controller.matrixWorld).distanceTo(from))[0];
  if (near) {
    const step = world.clone().multiply(given).invert().multiply(near.controller.matrixWorld);
    given = put(world.clone().invert().multiply(wanted).multiply(step.invert()));
    for (let i = 0; i < 3; i++) await k3d.nextFrame();
  }
  const ray = near ? near.aim().ray : null;
  const r3 = (v) => v.toArray().map((x) => Math.round(x * 1000) / 1000);
  return { hover: k3d.state().panel.hover, pointers: pointers.filter((p) => p.connected).length,
           target: r3(target), origin: ray ? r3(ray.origin) : null, direction: ray ? r3(ray.direction) : null,
           wanted: r3(target.clone().sub(from).normalize()), hand: r3(from) };
})()
"""


def vr_checks(browser_path, base, facts, shots):
    """Enter VR against an emulated headset. Checks our code paths, not a real device."""
    iwer = os.path.join(VIEWER, "vendor", "iwer", "iwer.min.js")
    if not os.path.exists(iwer):
        skip("headset (emulated)", "the emulator is missing; run `sh viewer/get_vendor.sh --dev`")
        return
    with open(iwer, encoding="utf-8") as f:
        source = f.read()
    source += ("\n;window.__xr = new IWER.XRDevice(IWER.metaQuest3, { stereoEnabled: true });"
               " window.__xr.installRuntime({ forceInstall: true });")
    frames = lambda n: "(async () => { for (let i = 0; i < %d; i++) await k3d.nextFrame(); return k3d.state(); })()" % n
    dist = lambda a, b: float(np.linalg.norm(np.array(a) - np.array(b)))
    with headless.Browser(browser_path, (800, 400)) as b:
        b.add_script(source)
        # a thinned room: this part is about what the page does in a headset, not about the picture
        b.open("%s/?scene=/data/demo/scene.json&autostart=1&auto=0&debug=1&budget=6000&xrbudget=5000" % base)
        if not check("headset (emulated): the scene loads with a headset present", wait_loaded(b), "; ".join(b.console[-3:])):
            return
        t0 = time.time()
        while time.time() - t0 < 10 and b.eval("document.getElementById('vr').disabled"):
            time.sleep(0.2)
        check("headset (emulated): the page offers VR", b.eval("document.getElementById('vr').textContent") == "Enter VR")

        # the visitor stands somewhere in their own room, turned some way, when VR starts
        b.eval("__xr.position.set(0.4, 1.55, -0.3); __xr.quaternion.set(0, Math.sin(0.35), 0, Math.cos(0.35)); k3d.seek(0.5)")
        # The visitor chooses a smaller picture for the headset ("VR picture" on the page). Note what
        # the headset is then asked for when the session starts.
        offered = b.eval("""(() => {
          window.__asked = [];
          const L = window.XRWebGLLayer;
          if (L) {
            window.XRWebGLLayer = class extends L {
              constructor(session, gl, init) { super(session, gl, init); window.__asked.push(init ? init.framebufferScaleFactor : null); }
            };
          }
          const B = window.XRWebGLBinding;
          if (B && B.prototype.createProjectionLayer) {
            const make = B.prototype.createProjectionLayer;
            B.prototype.createProjectionLayer = function (init) { window.__asked.push(init ? init.scaleFactor : null); return make.call(this, init); };
          }
          const box = document.getElementById('xrscale');
          box.value = '0.7';
          box.dispatchEvent(new Event('change'));
          return !document.getElementById('xrscale-label').hidden;
        })()""")
        b.eval("k3d.enterVR()")
        s = b.eval(frames(6))
        check("headset (emulated): the session starts", s["xr"] is True, "; ".join(b.console[-3:]) if not s["xr"] else "")
        if not s["xr"]:
            return
        asked = b.eval("window.__asked")
        check("headset (emulated): the picture size chosen on the page is what the headset is asked for",
              offered and bool(asked) and asked[-1] is not None and abs(asked[-1] - 0.7) < 1e-6 and s["xrScale"] == 0.7,
              "chose 0.7, the headset was asked for %s" % asked)
        facing = float(np.dot(s["looking"], s["seatFacing"]))
        check("headset (emulated): the head is put at the seat, looking the seat's way",
              dist(s["head"], s["seatEye"]) < 0.02 and facing > 0.995,
              "%.3f m from the seat's eye point, %.1f degrees off its direction" % (dist(s["head"], s["seatEye"]), np.degrees(np.arccos(min(1, facing)))))
        check("headset (emulated): the controls are shown on entering", s["panel"]["visible"] is True)

        snap = b.eval("k3d.snapshot()")
        img = headless.picture(snap["png"])
        if shots:
            headless.save_picture(snap["png"], os.path.join(shots, "vr-two-eyes.png"))
        half = img.shape[1] // 2
        left, right = img[:, :half], img[:, half:half * 2]
        d = difference(left, right)
        check("headset (emulated): both eyes are drawn, slightly different", not_blank(left) and not_blank(right) and 0.3 < d < 40,
              "%dx%d, eyes differ by %.1f of 255" % (img.shape[1], img.shape[0], d))

        # moving the head
        b.eval("__xr.position.x += 0.3")
        s = b.eval(frames(3))
        moved = dist(s["head"], s["seatEye"])
        check("headset (emulated): the head moves freely around the seat", abs(moved - 0.3) < 0.02 and s["dark"] == 0, "moved %.3f m, view darkened %.2f" % (moved, s["dark"]))
        b.eval("__xr.position.x += 1.6")
        s = b.eval(frames(3))
        check("headset (emulated): the view darkens when the head leaves the seat's surroundings", s["dark"] > 0.3, "darkened %.2f at %.1f m" % (s["dark"], dist(s["head"], s["seatEye"])))
        b.eval("__xr.position.x -= 1.9")
        b.eval(frames(2))

        # buttons on the controller
        right = "__xr.controllers.right"

        def pulse(on, off):
            """Hold a control for one drawn frame, let go, and return the page's state two frames later."""
            return b.eval("(async () => { const c = %s; %s; await k3d.nextFrame(); %s; await k3d.nextFrame();"
                          " await k3d.nextFrame(); const s = k3d.state(); k3d.pause(); return s; })()" % (right, on, off))

        press = lambda name: pulse("c.updateButtonValue('%s', 1)" % name, "c.updateButtonValue('%s', 0)" % name)
        # Each of these presses begins with the clock standing at 0.5 s. At several seconds a frame the made-up
        # scene can be over before the page is asked, and then it has stopped again: so look at the clock too.
        begun = lambda s: s["playing"] is True or s["t"] > 1.0
        how = lambda s: "playing %s, the clock went from 0.50 to %.2f s, at %.1f frames a second" % (s["playing"], s["t"], s["framesPerSecond"])
        b.eval("k3d.seek(0.5)")
        s = press("a-button")
        check("headset (emulated): the A button starts playing", begun(s), how(s))
        b.eval("k3d.seek(0.5)")             # playing moved the clock on; start from a known time
        before = b.eval(frames(1))["t"]
        s = pulse("c.updateAxis('thumbstick', 'x-axis', 1)", "c.updateAxis('thumbstick', 'x-axis', 0)")
        check("headset (emulated): the thumbstick moves 10 seconds on", abs(s["t"] - before - 10) < 0.01, "from %.2f to %.2f" % (before, s["t"]))
        b.eval("k3d.seek(0.5)")

        # pointing at the panel
        aim = b.eval(AIM_JS % json.dumps("play"))
        check("headset (emulated): the pointer finds a button on the panel", aim["hover"] == "play",
              "" if aim["hover"] == "play" else json.dumps(aim))
        s = press("trigger")
        check("headset (emulated): pulling the trigger on Play starts playing", begun(s), how(s))
        hover = b.eval(AIM_JS % json.dumps("seatNext"))["hover"]
        press("trigger")
        t0 = time.time()
        s = b.eval(frames(2))
        while time.time() - t0 < 20 and (s["seat"] != "back" or s["dark"] > 0 or dist(s["head"], s["seatEye"]) > 0.02):
            s = b.eval(frames(2))
        check("headset (emulated): choosing the next seat on the panel moves the visitor there",
              hover == "seatNext" and s["seat"] == "back" and dist(s["head"], s["seatEye"]) < 0.02,
              "seat %s, %.3f m from its eye point" % (s["seat"], dist(s["head"], s["seatEye"])))
        if shots:
            headless.save_picture(b.eval("k3d.snapshot()")["png"], os.path.join(shots, "vr-panel.png"))

        # a trigger pull at nothing hides the controls
        b.eval("%s.quaternion.set(0.7071, 0, 0, 0.7071)" % right)       # pointing straight up
        b.eval(frames(2))
        s = press("trigger")
        check("headset (emulated): a trigger pull at nothing hides the controls", s["panel"]["visible"] is False)

        in_vr = b.eval("k3d.state()")["splats"]["shown"]
        b.eval("k3d.command('exit')")
        time.sleep(1.0)
        s = b.eval("k3d.state()")
        snap = headless.take(b, "front", 2.02) if not s["xr"] else None
        check("headset (emulated): fewer splats are drawn in the headset, and the old number again after it",
              in_vr == 5000 and s["splats"]["shown"] == 6000, "%d in the headset, %d after" % (in_vr, s["splats"]["shown"]))
        check("headset (emulated): leaving VR brings the ordinary view back",
              s["xr"] is False and snap is not None and not_blank(headless.picture(snap["png"])))
        bad = [c for c in b.console if (c.startswith("error") or c.startswith("page error")) and "favicon" not in c]
        check("headset (emulated): no errors in the browser console", not bad, "; ".join(bad[:3])[:300])
        lap("emulated headset")


def main():
    ap = argparse.ArgumentParser(description="Test the viewer in a headless browser.")
    ap.add_argument("--shots", help="save the pictures taken in this folder")
    ap.add_argument("--keep", action="store_true", help="keep the made-up scene (its folder is printed)")
    ap.add_argument("--browser", help="path of the Chromium to use")
    ap.add_argument("--no-vr", action="store_true", help="skip the emulated headset")
    ap.add_argument("--only-vr", action="store_true", help="only the emulated headset")
    ap.add_argument("--parts", nargs="+", choices=["pictures", "playing", "unseen", "made", "headset"],
                    help="only these parts (while working on them)")
    args = ap.parse_args()

    if not os.path.exists(os.path.join(VIEWER, "vendor", "three", "three.module.js")):
        r = subprocess.run(["sh", os.path.join(VIEWER, "get_vendor.sh"), "--dev"])
        if r.returncode != 0:
            print("FAIL  the 3D engine could not be fetched (viewer/get_vendor.sh)")
            return 1
    browser_path = args.browser or headless.find_browser()
    if not browser_path:
        print("no Chromium found; fetching one to %s" % headless.INSTALL_DIR)
        browser_path = headless.install_browser()
    if args.shots:
        os.makedirs(args.shots, exist_ok=True)

    tmp = tempfile.mkdtemp(prefix="k3d-viewer-test-")
    demo = os.path.join(tmp, "demo")
    outside = os.path.join(tmp, "outside")
    os.makedirs(outside)
    secret = b"k3d-secret-that-must-not-be-served"
    with open(os.path.join(outside, "secret.txt"), "wb") as f:
        f.write(secret)
    t0 = time.time()
    try:
        facts = make_demo.build(demo, spacing=0.1, codecs=("h264", "vp9-alpha"))
        # things a careless server would hand out
        with open(os.path.join(demo, ".hidden.json"), "w") as f:
            f.write('{"k3d_scene": 1}')
        with open(os.path.join(demo, "notes.exe"), "wb") as f:
            f.write(secret)
        try:
            os.symlink(os.path.join(outside, "secret.txt"), os.path.join(demo, "link-out.txt"))
            os.symlink(outside, os.path.join(demo, "linkdir"))
        except OSError:
            pass
        print("made the scene in %.0f s: %d splats" % (time.time() - t0, facts["splats"]))

        with headless.LocalServer([demo], cert_dir=os.path.join(tmp, "cert")) as server:
            def on_page(work, *more):
                def go():
                    with headless.Browser(browser_path, (800, 450)) as b:
                        work(b, server.base, facts, args.shots, *more)
                return go
            parts = {"pictures": on_page(picture_checks), "playing": on_page(playing_checks), "unseen": on_page(unseen_checks),
                     "made": on_page(made_scene_checks, demo), "headset": lambda: vr_checks(browser_path, server.base, facts, args.shots)}
            if args.only_vr:
                args.parts = ["headset"]
            wanted = [p for p in (args.parts or parts) if not (p == "headset" and args.no_vr)]
            if not args.parts:
                check("scene builder: display, cut-out and seats put back from made-up camera data (lines above)", mkscene.selftest())
                server_checks(server, demo, secret)
            if args.no_vr:
                skip("headset", "--no-vr given")
            print("browser: %s; parts: %s" % (browser_path, ", ".join(wanted)))
            sys.stdout.flush()
            threads = [threading.Thread(target=run_part, args=(p, parts[p])) for p in wanted if p != "playing"]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            if "playing" in wanted:         # this one is about time: it does not share the machine with the others
                run_part("playing", parts["playing"])
    finally:
        if args.keep:
            print("kept: %s" % tmp)
        else:
            shutil.rmtree(tmp, ignore_errors=True)

    failed = results.count(False)
    print("%d checks, %d failed, %.0f s" % (len(results), failed, time.time() - t0))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
