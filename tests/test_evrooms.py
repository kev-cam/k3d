#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Test evrooms.py on made-up rooms. No real footage.

Four box rooms are drawn by ray casting: faintly mottled walls with posters at fixed places and a
display that shows a different slide in every frame. Each event is filmed by two cameras standing
somewhere else each time, with the same "people" (moving blobs) in front in every event.

    room A    events a1, a2, a3
    room B    events b1, b2, and x1, of which only a finished export survives
    room L    events l1, l2: the same posters and wall colour as room A, hung elsewhere (a look-alike)
    room C    event c1, which shares nothing; its display starts with the same holding slide as b1's
    s1        a screen recording only: not a room

    python3 tests/test_evrooms.py        # one to two minutes; needs OpenCV and ffmpeg
"""
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TOOL = os.path.join(HERE, "..", "evrooms.py")
try:
    import cv2
except ImportError:
    sys.exit("test_evrooms.py needs OpenCV: pip install opencv-python-headless")

W, D, Hh, PPM = 8.0, 7.0, 3.0, 120          # room size in metres, texture pixels per metre
SIZE = (800, 450)
FPS, NFRAMES = 4, 24
failed = []


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + (f": {detail}" if detail else ""), flush=True)
    if not ok:
        failed.append(name)


def mottled(rng, w, h, base):
    img = np.empty((h, w, 3), np.float32)
    img[:] = base
    for s, amp in ((96, 9), (24, 7), (6, 6)):
        n = rng.normal(0, 1, (h // s + 2, w // s + 2)).astype(np.float32)
        img += amp * cv2.resize(n, (w, h), interpolation=cv2.INTER_CUBIC)[..., None]
    for _ in range(w * h // 5000):               # scuffs and specks
        c = float(rng.normal(0, 22))
        cv2.circle(img, (int(rng.integers(w)), int(rng.integers(h))), int(rng.integers(2, 7)),
                   tuple(float(b + c) for b in base), -1, cv2.LINE_AA)
    return np.clip(img, 0, 255).astype(np.uint8)


def poster(rng, w, h):
    img = np.full((h, w, 3), [int(v) for v in rng.integers(150, 256, 3)], np.uint8)
    for _ in range(14):
        c = tuple(int(v) for v in rng.integers(0, 256, 3))
        x, y = int(rng.integers(w)), int(rng.integers(h))
        if rng.random() < 0.5:
            cv2.rectangle(img, (x, y), (x + int(rng.integers(8, w // 2)), y + int(rng.integers(8, h // 2))), c, -1)
        else:
            cv2.circle(img, (x, y), int(rng.integers(5, h // 3)), c, -1, cv2.LINE_AA)
    for k in range(3):
        word = "".join(chr(int(v)) for v in rng.integers(65, 91, 5))
        cv2.putText(img, word, (4, int((k + 1) * h / 3.5)), cv2.FONT_HERSHEY_SIMPLEX, h / 110, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.rectangle(img, (0, 0), (w - 1, h - 1), (20, 20, 20), 3)
    return img


def slide(rng, fixed=None):
    r = np.random.default_rng(fixed) if fixed is not None else rng
    img = np.full((270, 480, 3), 245, np.uint8)
    for k in range(6):
        word = "".join(chr(int(v)) for v in r.integers(97, 123, int(r.integers(8, 22))))
        cv2.putText(img, word, (14, 40 + 38 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (30, 30, 30), 2, cv2.LINE_AA)
    cv2.rectangle(img, (int(r.integers(250, 380)), int(r.integers(120, 180))), (460, 250),
                  tuple(int(v) for v in r.integers(0, 200, 3)), -1)
    return img


WALLS = {"front": (W, Hh), "back": (W, Hh), "left": (D, Hh), "right": (D, Hh), "floor": (W, D), "ceil": (W, D)}
DISPLAY = (3.0, 0.75, 2.0, 1.125)             # on the front wall: left, top (from the ceiling), width, height in metres


def make_room(seed, base, posters, places):
    """posters: list of images. places: for each, (wall, metres from the left, metres from the top)."""
    rng = np.random.default_rng(seed)
    tex = {}
    for name, (w, h) in WALLS.items():
        b = base if name not in ("floor", "ceil") else tuple(rng.integers(70, 200, 3).tolist())
        tex[name] = mottled(rng, int(w * PPM), int(h * PPM), b)
    for img, (wall, x, y) in zip(posters, places):
        h, w = img.shape[:2]
        x0, y0 = int(x * PPM), int(y * PPM)
        tex[wall][y0:y0 + h, x0:x0 + w] = img
    x, y, w, h = (int(v * PPM) for v in DISPLAY)
    cv2.rectangle(tex["front"], (x - 6, y - 6), (x + w + 6, y + h + 6), (25, 25, 25), -1)      # the display's frame
    return tex


def render(tex, cam):
    """Background picture of the room from cam, and the map from picture to slide for the display."""
    w, h = SIZE
    f = (w / 2) / np.tan(np.radians(cam["hfov"]) / 2)
    u, v = np.meshgrid(np.arange(w) - w / 2 + 0.5, np.arange(h) - h / 2 + 0.5)
    yaw, pitch = np.radians(cam["yaw"]), np.radians(cam["pitch"])
    fwd = np.array([np.sin(yaw) * np.cos(pitch), np.cos(yaw) * np.cos(pitch), np.sin(pitch)])
    right = np.array([np.cos(yaw), -np.sin(yaw), 0.0])
    up = np.cross(right, fwd)
    d = u[..., None] * right - v[..., None] * up + f * fwd
    o = np.array(cam["pos"], float)
    planes = [("front", 1, D), ("back", 1, 0.0), ("left", 0, 0.0), ("right", 0, W), ("floor", 2, 0.0), ("ceil", 2, Hh)]
    best = np.full((h, w), np.inf)
    which = np.zeros((h, w), int)
    for k, (_, ax, val) in enumerate(planes):
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (val - o[ax]) / d[..., ax]
        t[~(t > 1e-6)] = np.inf
        sel = t < best
        best[sel], which[sel] = t[sel], k
    p = o + best[..., None] * d
    X, Y, Z = p[..., 0], p[..., 1], p[..., 2]
    coords = {"front": (X, Hh - Z), "back": (W - X, Hh - Z), "left": (Y, Hh - Z), "right": (D - Y, Hh - Z),
              "floor": (X, D - Y), "ceil": (X, Y)}
    img = np.zeros((h, w, 3), np.uint8)
    for k, (name, _, _) in enumerate(planes):
        m = which == k
        if m.any():
            tx, ty = coords[name]
            r = cv2.remap(tex[name], (tx * PPM).astype(np.float32), (ty * PPM).astype(np.float32),
                          cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            img[m] = r[m]
    dx, dy, dw, dh = DISPLAY
    tx, ty = coords["front"]
    on = (which == 0) & (tx >= dx) & (tx < dx + dw) & (ty >= dy) & (ty < dy + dh)
    sx = ((tx - dx) / dw * 480).astype(np.float32)
    sy = ((ty - dy) / dh * 270).astype(np.float32)
    return img, (on, sx, sy)


def people(rng, n=5):
    out = []
    for _ in range(n):
        w, h = int(rng.integers(60, 100)), int(rng.integers(140, 215))
        tex = mottled(rng, w, h, tuple(rng.integers(20, 120, 3).tolist()))
        for _ in range(6):
            cv2.circle(tex, (int(rng.integers(w)), int(rng.integers(h))), int(rng.integers(4, 14)),
                       tuple(int(v) for v in rng.integers(0, 256, 3)), -1)
        mask = np.zeros((h, w), np.uint8)
        cv2.ellipse(mask, (w // 2, h // 2), (w // 2 - 1, h // 2 - 1), 0, 0, 360, 255, -1)
        out.append((tex, mask))
    return out


def write_video(path, frames):
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{SIZE[0]}x{SIZE[1]}",
                          "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "ultrafast", "-crf", "17",
                          "-g", "2", "-pix_fmt", "yuv420p", path], stdin=subprocess.PIPE)
    for f in frames:
        p.stdin.write(f.tobytes())
    p.stdin.close()
    if p.wait():
        sys.exit("ffmpeg could not write " + path)


def film(rng, tex, cam, crowd, fixed_slide=None, pan=0):
    """Frames of one camera. pan: the camera turns during the first `pan` frames."""
    bg, (on, sx, sy) = render(tex, cam)
    pos = [np.array([rng.uniform(50, SIZE[0] - 50), rng.uniform(210, SIZE[1] - 60)]) for _ in crowd]
    frames = []
    for i in range(NFRAMES):
        if i < pan:
            b, (on_i, sx_i, sy_i) = render(tex, dict(cam, yaw=cam["yaw"] + 1.5 * (pan - i)))
        else:
            b, on_i, sx_i, sy_i = bg, on, sx, sy
        img = b.copy()
        s = cv2.remap(slide(rng, fixed_slide if i < NFRAMES // 3 else None), sx_i, sy_i, cv2.INTER_LINEAR)
        img[on_i] = s[on_i]
        for (t, mask), q in zip(crowd, pos):
            q += rng.normal(0, 28, 2)               # people wander
            q[0], q[1] = np.clip(q[0], 40, SIZE[0] - 40), np.clip(q[1], 170, SIZE[1] - 40)
            h, w = mask.shape
            x0, y0 = int(q[0] - w / 2), int(q[1] - h / 2)
            xa, ya, xb, yb = max(0, x0), max(0, y0), min(SIZE[0], x0 + w), min(SIZE[1], y0 + h)
            m = mask[ya - y0:yb - y0, xa - x0:xb - x0] > 0
            img[ya:yb, xa:xb][m] = t[ya - y0:yb - y0, xa - x0:xb - x0][m]
        img = np.clip(img.astype(np.float32) + rng.normal(0, 2.0, img.shape), 0, 255).astype(np.uint8)
        frames.append(img)
    return frames


def camera(rng):
    x, y = rng.uniform(2.2, 5.8), rng.uniform(0.7, 2.2)
    aim = rng.uniform(3.0, 5.0)
    return {"pos": (x, y, rng.uniform(1.3, 1.8)), "yaw": float(np.degrees(np.arctan2(aim - x, D - y))),
            "pitch": rng.uniform(-3, 4), "hfov": rng.uniform(58, 76)}


def main():
    rng = np.random.default_rng(7)
    tmp = tempfile.mkdtemp(prefix="test_evrooms_")
    root, data = os.path.join(tmp, "video"), os.path.join(tmp, "data")
    pa = [poster(rng, int(rng.integers(70, 110)), int(rng.integers(60, 95))) for _ in range(8)]
    pb = [poster(rng, int(rng.integers(70, 110)), int(rng.integers(60, 95))) for _ in range(8)]
    pc = [poster(rng, int(rng.integers(70, 110)), int(rng.integers(60, 95))) for _ in range(8)]
    here = [("front", 0.5, 0.5), ("front", 1.7, 1.3), ("front", 5.4, 0.4), ("front", 6.6, 1.2),
            ("left", 4.4, 0.7), ("left", 5.7, 1.2), ("right", 0.5, 0.6), ("right", 1.8, 1.3)]
    there = [("right", 1.1, 0.4), ("front", 6.1, 0.3), ("left", 5.0, 1.4), ("front", 0.9, 1.5),
             ("front", 5.5, 1.6), ("right", 2.3, 1.0), ("front", 1.9, 0.3), ("left", 3.9, 0.5)]
    cream = (200, 208, 214)
    rooms = {"a": make_room(1, cream, pa, here), "b": make_room(2, (190, 170, 150), pb, here),
             "l": make_room(3, cream, pa, there), "c": make_room(4, (150, 190, 170), pc, there)}
    crowd = people(rng)
    events = {"org1/a1": "a", "org1/a2": "a", "org2/sub/a3": "a", "org1/b1": "b", "org2/sub/b2": "b",
              "org3/l1": "l", "org3/l2": "l", "org3/c1": "c"}
    kept = {}
    for ev, r in events.items():
        os.makedirs(os.path.join(root, ev))
        for n in range(2):
            fixed = 99 if ev.endswith(("b1", "c1")) else None      # the same holding slide in two rooms
            pan = 9 if (ev.endswith("a3") and n == 1) else 0
            fr = film(rng, rooms[r], camera(rng), crowd, fixed, pan)
            write_video(os.path.join(root, ev, f"{n:05d}.mts"), fr)
            kept[(ev, n)] = fr
    # not cameras: a screen recording and a finished export beside real cameras; an export alone; a screen alone
    screen = [cv2.resize(slide(rng), SIZE, interpolation=cv2.INTER_NEAREST) for _ in range(NFRAMES)]
    write_video(os.path.join(root, "org1/a1", "2020-01-02 10-00-00.mp4"), screen)
    write_video(os.path.join(root, "org1/b1", "b1.mp4"), kept[("org1/b1", 0)])
    open(os.path.join(root, "org1/b1", "b1.kdenlive"), "w").close()
    os.makedirs(os.path.join(root, "org1/a1/k3d"))               # this project's own results: no recordings
    write_video(os.path.join(root, "org1/a1/k3d", "talk.mp4"), kept[("org1/a1", 0)])
    os.makedirs(os.path.join(root, "org2/x1"))
    write_video(os.path.join(root, "org2/x1", "talk.mp4"), film(rng, rooms["b"], camera(rng), crowd))
    os.makedirs(os.path.join(root, "org2/s1"))
    write_video(os.path.join(root, "org2/s1", "talk.mp4"), screen)

    out = os.path.join(tmp, "rooms.json")
    r = subprocess.run([sys.executable, TOOL, "run", root, "--data", data, "-o", out, "--per-recording", "3",
                        "--candidates", "1", "--jobs", "4", "--max-features", "1500"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    check("run finishes", r.returncode == 0 and os.path.exists(out), r.stdout[-600:] if r.returncode else "")
    if r.returncode:
        sys.exit(1)

    rec = {e["event"]: e for e in json.load(open(os.path.join(data, "recordings.json")))["events"]}
    kinds = {ev: sorted(x["kind"] for x in e["recordings"]) for ev, e in rec.items()}
    check("events found by folder", set(rec) == set(events) | {"org2/x1", "org2/s1"}, str(sorted(rec)))
    check("screen recording beside cameras is not a camera", kinds["org1/a1"] == ["camera", "camera", "screen"], str(kinds["org1/a1"]))
    check("finished export beside cameras is not a camera", kinds["org1/b1"] == ["camera", "camera", "export"], str(kinds["org1/b1"]))
    fa1 = json.load(open(os.path.join(data, "frames", "org1__a1", "frames.json")))
    check("frames come from cameras only", {f["recording"] for f in fa1["frames"]} == {"r01", "r02"} and len(fa1["frames"]) == 6,
          f"{len(fa1['frames'])} frames")
    fa3 = json.load(open(os.path.join(data, "frames", "org2__sub__a3", "frames.json")))
    t_pan = [f["t"] for f in fa3["frames"] if f["recording"] == "r02"]
    check("frames avoid the moment the camera turns", bool(t_pan) and min(t_pan) > 9 / FPS, f"times {t_pan}, turn ends at {9 / FPS} s")

    rj = json.load(open(out))
    got = sorted(sorted(x["events"]) for x in rj["rooms"])
    want = sorted([["org1/a1", "org1/a2", "org2/sub/a3"], ["org1/b1", "org2/sub/b2", "org2/x1"],
                   ["org3/l1", "org3/l2"], ["org3/c1"]])
    for w in want:
        check("room " + " + ".join(w), w in got, "" if w in got else "got " + str(got))
    check("the look-alike room is not joined to the room it copies", not any("org1/a1" in g and "org3/l1" in g for g in got))
    check("the event that shares nothing is alone", ["org3/c1"] in got)
    check("the same slide on two displays joins nothing", not any("org1/b1" in g and "org3/c1" in g for g in got))
    check("screen-only event is not a room", [x["event"] for x in rj["no_room"]] == ["org2/s1"], str(rj["no_room"]))
    by = {tuple(sorted(x["events"])): x for x in rj["rooms"]}
    ra, rb = by.get(tuple(want[0])), by.get(("org1/b1", "org2/sub/b2", "org2/x1"))
    check("shared rooms carry confidence and evidence", bool(ra and rb) and ra["confidence"] in ("high", "medium")
          and len(ra["evidence"]) == 2 and all(e["level"] == "strong" for e in ra["evidence"]),
          (ra or {}).get("confidence", ""))
    check("the export-only event is marked as such", bool(rb) and any("not a camera original" in l["best"].get("note", "") for l in rb["links"] if "org2/x1" in l["events"]))
    wrong = [u for u in rj["uncertain"] if u.get("level") == "strong"]
    check("no strong evidence between different rooms", not wrong, str([u["events"] for u in wrong]))
    look = [u for u in rj["uncertain"] if "frames" in u and {e[:6] for e in u["events"]} == {"org1/a", "org3/l"}]
    print(f"     look-alike pairs listed for a person to check: {len(look)}"
          + (f" (best: {look[0]['why']})" if look else ""))

    pj = json.load(open(os.path.join(data, "pairs.json")))
    masked = [f["dropped"] for f in pj["frames"] if f["source"] == "camera"]
    check("features on moving things are dropped", np.median(masked) > 0.1, f"median share of features dropped {np.median(masked):.2f}")
    pics = os.path.join(tmp, "pics")
    r = subprocess.run([sys.executable, TOOL, "pictures", out, "--data", data, "-o", pics, "--all"],
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    check("evidence pictures written", r.returncode == 0 and len(os.listdir(pics)) >= 4, r.stdout[-300:] if r.returncode else "")

    # second run: nothing is read twice
    r = subprocess.run([sys.executable, TOOL, "frames", "--data", data], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    check("a second frames step reads nothing again", r.returncode == 0 and r.stdout.strip() == "", r.stdout[-200:])

    if os.environ.get("KEEP"):
        print("kept:", tmp)
    else:
        import shutil
        shutil.rmtree(tmp, ignore_errors=True)
    print("FAILED: " + ", ".join(failed) if failed else "ALL PASS")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
