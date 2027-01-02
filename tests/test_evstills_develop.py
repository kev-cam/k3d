#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Test of "evstills.py develop" on made-up raw files whose true light is known. Needs rawpy and OpenCV (else: SKIP)."""
import json, os, shutil, struct, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
TOOL = os.path.join(HERE, "..", "evstills.py")
PY = next((p for p in (sys.executable, os.environ.get("K3D_PYTHON"), "/opt/k3d/venv/bin/python")
           if p and os.path.exists(p) and subprocess.run([p, "-c", "import rawpy, cv2, numpy"], capture_output=True).returncode == 0), None)
if PY is None:
    print("SKIP  no Python with rawpy and OpenCV found (set K3D_PYTHON)")
    sys.exit(0)
if os.path.realpath(PY) != os.path.realpath(sys.executable) or PY != sys.executable:
    sys.exit(subprocess.run([PY, os.path.abspath(__file__)]).returncode)
import cv2
import numpy as np

FAILS = []
W, H, WHITE, BLACK = 480, 320, 15488, 2048


def check(ok, what, detail=""):
    print(("PASS  " if ok else "FAIL  ") + what + (f"  [{detail}]" if detail else ""), flush=True)
    if not ok:
        FAILS.append(what)


def srgb(x):
    x = np.asarray(x, float)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.maximum(x, 1e-9) ** (1 / 2.4) - 0.055)


def dng(path, light, neutral, turn=1, noise=0):
    """A Bayer raw file (DNG) of a picture given as linear sRGB light, as a camera whose grey is `neutral` records it."""
    cam = np.clip(light * np.array(neutral), 0, 1) * (WHITE - BLACK) + BLACK
    if noise:
        cam = np.clip(cam + np.random.default_rng(5).normal(0, noise, cam.shape), 0, WHITE)
    bayer = np.zeros(light.shape[:2], "<u2")
    for y, x, c in ((0, 0, 0), (0, 1, 1), (1, 0, 1), (1, 1, 2)):
        bayer[y::2, x::2] = np.rint(cam[y::2, x::2, c])
    to_xyz = np.array([[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750], [0.0193339, 0.1191920, 0.9503041]])
    m = np.linalg.inv(to_xyz)
    srat = b"".join(struct.pack("<ii", int(round(v * 10000)), 10000) for v in m.ravel())
    rat = b"".join(struct.pack("<II", int(round(v * 10000)), 10000) for v in neutral)
    h, w = bayer.shape
    tags = [(254, 4, 1, 0), (256, 4, 1, w), (257, 4, 1, h), (258, 3, 1, 16), (259, 3, 1, 1), (262, 3, 1, 32803), (271, 2, 7, b"TestCo\0"), (272, 2, 6, b"Raw 1\0"),
            (273, 4, 1, "data"), (274, 3, 1, turn), (277, 3, 1, 1), (278, 4, 1, h), (279, 4, 1, 2 * w * h), (284, 3, 1, 1), (33421, 3, 2, struct.pack("<HH", 2, 2)),
            (33422, 1, 4, bytes([0, 1, 1, 2])), (50706, 1, 4, bytes([1, 4, 0, 0])), (50708, 2, 13, b"TestCo Raw 1\0"), (50714, 3, 1, BLACK), (50717, 4, 1, WHITE),
            (50721, 10, 9, srat), (50728, 5, 3, rat), (50778, 3, 1, 21)]
    at = 8 + 2 + 12 * len(tags) + 4
    extra = b""
    ifd = struct.pack("<H", len(tags))
    for t, ty, n, v in tags:
        if isinstance(v, bytes) and len(v) > 4:
            ifd += struct.pack("<HHII", t, ty, n, at + len(extra))
            extra += v + b"\0" * (len(v) % 2)
        elif isinstance(v, bytes):
            ifd += struct.pack("<HHI", t, ty, n) + v.ljust(4, b"\0")
        else:
            ifd += struct.pack("<HHI", t, ty, n) + (b"DATA" if v == "data" else struct.pack("<HH", v, 0) if ty == 3 else struct.pack("<I", v))
    data = at + len(extra)
    ifd = ifd.replace(b"DATA", struct.pack("<I", data))
    with open(path, "wb") as f:
        f.write(struct.pack("<2sHI", b"II", 42, 8) + ifd + struct.pack("<I", 0) + extra + bayer.tobytes())


def main():
    D = tempfile.mkdtemp(prefix="evdevelop_test_")
    try:
        # patches of known light: a bright display beside a dark wall with steps far finer than a JPEG can hold
        light = np.zeros((H, W, 3))
        dark = 0.0016 + 0.0001 * np.arange(8)                        # the wall: eight steps of one to two sensor levels each
        for k, v in enumerate(dark):
            light[160:, k * 60:(k + 1) * 60] = v
        light[:160, :240] = 0.9                                      # the display
        light[:160, 240:360] = (0.30, 0.12, 0.05)                    # something coloured
        light[:160, 360:] = 0.18
        p = lambda n: os.path.join(D, n)
        dng(p("A_1.dng"), light, (0.50, 1.0, 0.70))
        dng(p("A_2.dng"), light, (0.50, 1.0, 0.70), turn=6)          # the camera was held upright
        dng(p("A_3.dng"), light, (0.50, 1.0, 0.70))
        eight = np.rint(srgb(light) * 255).astype(np.uint8)[:, :, ::-1]
        cv2.imwrite(p("A_1.JPG"), eight)
        cv2.imwrite(p("B_1.JPG"), eight)                             # a camera that keeps no raw files
        with open(p("A_4.dng"), "wb") as f:
            f.write(b"II*\0 cut short")
        base = dict(kind="still", focal35_mm=36.0, fnumber=2.8, exposure_s=0.01, iso=800.0, time="2021-03-04T19:00:10", pm_s=2.0, flash=False)
        ev = {"event": "Club/2021-03-04", "stills": [dict(base, file=p("A_1.JPG"), copies=[p("A_1.dng")]), dict(base, file=p("A_2.dng")), dict(base, file=p("A_3.dng"), t_event=12.5),
                                                     dict(base, file=p("B_1.JPG")), dict(base, file=p("gone.dng"))]}
        with open(p("ev.json"), "w") as f:
            json.dump(ev, f)
        before = {n: os.path.getmtime(p(n)) for n in os.listdir(D)}
        r = subprocess.run([PY, TOOL, "develop", p("ev.json"), "-o", p("out")], capture_output=True, text=True)
        check(r.returncode == 0, "develop runs", (r.stdout + r.stderr).strip()[-300:])
        if r.returncode:
            return
        J = json.load(open(p("out/photos.json")))
        q = {x["name"]: x for x in J["photos"]}
        check(set(q) == {"A_1", "A_2", "A_3", "B_1"} and q["A_1"]["raw"] and q["A_1"]["source"].endswith(".dng") and not q["B_1"]["raw"]
              and J["not_there"] == [p("gone.dng")], "the raw file is used although the list names the JPEG; a still that is gone is reported", str({k: v["source"][-7:] for k, v in q.items()}))
        im = cv2.imread(p("out/A_1.tif"), cv2.IMREAD_UNCHANGED)
        check(im.dtype == np.uint16 and abs(im.shape[0] - H) <= 8 and abs(im.shape[1] - W) <= 8, "sixteen bits, full size", f"{im.dtype} {im.shape}")
        mid = lambda x0, x1, y0, y1: np.median(im[y0:y1, x0:x1].reshape(-1, 3), axis=0)[::-1] / 65535
        grey, col = mid(390, 450, 40, 120), mid(270, 330, 40, 120)
        check(np.abs(grey - srgb(0.18)).max() < 0.01, "a grey card comes out grey and as bright as it was", f"{grey.round(3)}, true {srgb(0.18):.3f}")
        check(np.abs(col - srgb((0.30, 0.12, 0.05))).max() < 0.02, "a colour comes out right", f"{col.round(3)}, true {srgb((0.30, 0.12, 0.05)).round(3)}")
        steps = np.array([mid(k * 60 + 15, k * 60 + 45, 200, 280).mean() for k in range(8)]) * 65535
        true = srgb(dark) * 65535
        jpeg = len(set(np.rint(srgb(dark) * 255)))
        check((np.diff(steps) > 0).all() and np.abs(steps - true).max() < 60, "steps in the shadows that a JPEG cannot hold are all there",
              f"8 steps kept, off by at most {np.abs(steps - true).max():.0f} of 65535; 8 bits keep {jpeg}")
        up = cv2.imread(p("out/A_2.tif"), cv2.IMREAD_UNCHANGED)
        turned = cv2.rotate(im, cv2.ROTATE_90_CLOCKWISE)
        same = up.shape == turned.shape and np.median(np.abs(up.astype(int) - turned.astype(int))) < 40
        check(same and q["A_2"]["width"] < q["A_2"]["height"], "a photo taken with the camera on its side is turned upright", f"{up.shape}")
        view = cv2.imread(p("out/A_1.view.jpg"))
        check(view.dtype == np.uint8 and view.shape == im.shape and np.median(view[200:280]) > 2.5 * np.median(im[200:280] / 257), "the view for matching has its shadows lifted",
              f"wall at {np.median(view[200:280]):.0f} of 255, {np.median(im[200:280] / 257):.1f} in the picture")
        x = q["A_3"]
        check(abs(x["focal_px"] - 36 / np.hypot(36, 24) * np.hypot(x["width"], x["height"])) < 0.2 and abs(x["ev100"] - (np.log2(2.8 ** 2 / 0.01) - 3)) < 0.01 and x["t_event"] == 12.5
              and x["levels"] > 12000 and q["B_1"]["levels"] == 255, "focal length in pixels, exposure, time and depth are listed", f"{x['focal_px']} px, {x['ev100']} EV, {x['levels']} levels")

        # the same wall in a photo with a dimmer display: as bright as before (a raw reader likes to scale by the brightest pixel)
        dimmer = light.copy()
        dimmer[:160, :240] = 0.76
        dng(p("D_1.dng"), dimmer, (0.50, 1.0, 0.70))
        with open(p("ev3.json"), "w") as f:
            json.dump({"event": "x", "stills": [dict(base, file=p("D_1.dng"))]}, f)
        subprocess.run([PY, TOOL, "develop", p("ev3.json"), "-o", p("out3")], capture_output=True, text=True)
        d_ = cv2.imread(p("out3/D_1.tif"), cv2.IMREAD_UNCHANGED)
        far = np.abs(d_[40:120, 390:450].astype(int) - im[40:120, 390:450].astype(int)).max() if d_ is not None else 99999
        check(far == 0, "brightness does not depend on what else is in the picture", f"grey card differs by {far} of 65535")

        # a dark wall in a noisy photo (high ISO): averaged, it has its true colour. Its red is 27 sensor levels above black in noise
        # of 40; cut off at black before averaging, red would come out 1.22 times too bright and green hardly changed.
        dim = np.full((H, W, 3), 0.004)
        dng(p("E_1.dng"), dim, (0.50, 1.0, 0.70), noise=40)
        with open(p("ev4.json"), "w") as f:
            json.dump({"event": "x", "stills": [dict(base, file=p("E_1.dng"))]}, f)
        subprocess.run([PY, TOOL, "develop", p("ev4.json"), "-o", p("out4"), "--size", str(W // 8)], capture_output=True, text=True)
        e_ = cv2.imread(p("out4/E_1.tif"), cv2.IMREAD_UNCHANGED)
        got = (((e_ / 65535 + 0.055) / 1.055) ** 2.4).reshape(-1, 3).mean(axis=0)[::-1] if e_ is not None else np.zeros(3)
        check(e_ is not None and max(e_.shape) == W // 8 and np.abs(got / 0.004 - 1).max() < 0.05, "a dark wall in a noisy photo keeps its brightness and colour when averaged",
              f"red, green, blue at {(got / 0.004).round(3)} of the truth")

        # one white balance for all: the camera guessed differently from shot to shot, the light in the room did not
        dng(p("C_1.dng"), light, (0.50, 1.0, 0.70))
        dng(p("C_2.dng"), light, (0.50, 1.0, 0.70))
        raw = bytearray(open(p("C_2.dng"), "rb").read())
        old = b"".join(struct.pack("<II", int(round(v * 10000)), 10000) for v in (0.50, 1.0, 0.70))
        new = b"".join(struct.pack("<II", int(round(v * 10000)), 10000) for v in (0.60, 1.0, 0.55))
        i = raw.find(old)
        raw[i:i + len(old)] = new                                    # the same light, labelled with another white balance
        open(p("C_2.dng"), "wb").write(raw)
        with open(p("ev2.json"), "w") as f:
            json.dump({"event": "x", "stills": [dict(base, file=p(n)) for n in ("C_1.dng", "C_2.dng", "A_4.dng")]}, f)
        r = subprocess.run([PY, TOOL, "develop", p("ev2.json"), "-o", p("out2")], capture_output=True, text=True)
        a_, b_ = (cv2.imread(p(f"out2/{n}.tif"), cv2.IMREAD_UNCHANGED) for n in ("C_1", "C_2"))
        check(a_ is not None and b_ is not None and np.abs(a_.astype(int) - b_.astype(int)).max() == 0, "photos of one event get one white balance, whatever the camera guessed")
        check(r.returncode == 1 and "A_4" in r.stdout and len(json.load(open(p("out2/photos.json")))["failed"]) == 1, "a damaged file is reported and the others are still developed")
        check({n: os.path.getmtime(p(n)) for n in before} == before, "the originals are not touched")
    finally:
        shutil.rmtree(D, ignore_errors=True)


main()
print("ALL PASS" if not FAILS else f"{len(FAILS)} FAILED")
sys.exit(bool(FAILS))
