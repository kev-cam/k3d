#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Test evpeople.py on synthetic moving shapes, with a stand-in detector that finds them by colour.

Covers what the tool itself does: mask widening and carried things, masks for a folder and for a
video (names, times, stop and continue), joining a track across a gap and across two files, the
choice of speaker, event time, and the transparent layer written and read back with the right
timing. The real detectors are tried only when PyTorch is there and a small public-domain picture
of people (NASA, the Apollo 11 crew portrait) can be fetched or is already in the cache
(K3D_TEST_CACHE, default ~/.cache/k3d-test); otherwise that part is skipped.
"""
import importlib.util, json, os, shutil, subprocess, sys, tempfile, time, urllib.request
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("evpeople", os.path.join(HERE, "..", "evpeople.py"))
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)

W, H = 320, 180
COL = {"red": (220, 40, 40), "blue": (40, 60, 220), "cyan": (30, 200, 220), "green": (40, 200, 60),
       "yellow": (230, 220, 40), "magenta": (220, 40, 220), "orange": (250, 140, 20)}
BACK = np.random.default_rng(1).integers(95, 125, (H, W, 1)).repeat(3, 2).astype(np.uint8)
YY, XX = np.mgrid[0:H, 0:W]
fails = []


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + (f"  ({detail})" if detail else ""), flush=True)
    if not ok:
        fails.append(name)


def shape(cx, cy, h):
    """A person-like shape: an ellipse with a head. h is its height in pixels."""
    body = ((XX - cx) / (0.19 * h)) ** 2 + ((YY - (cy + 0.1 * h)) / (0.4 * h)) ** 2 <= 1
    head = (XX - cx) ** 2 + (YY - (cy - 0.38 * h)) ** 2 <= (0.12 * h) ** 2
    return body | head


def picture(actors):
    """actors: [(colour name, cx, cy, h)], or (name, x0, y0, x1, y1) for a plain block."""
    img = BACK.copy()
    for a in actors:
        if len(a) == 4:
            img[shape(*a[1:])] = COL[a[0]]
        else:
            img[a[2]:a[4], a[1]:a[3]] = COL[a[0]]
    return img


class Standin:
    """Finds each colour as one thing. Orange is a bag; everything else is a person."""

    def __init__(self, delay=0.0):
        self.delay, self.calls = delay, 0

    def __call__(self, rgb):
        self.calls += 1
        if self.delay:
            time.sleep(self.delay)
        out = []
        for name, c in COL.items():
            m = np.abs(rgb.astype(int) - c).sum(2) < 110
            if m.sum() < 12:
                continue
            ys, xs = np.nonzero(m)
            x0, y0, x1, y1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
            kp = np.array([[x0 + (x1 - x0) * (0.3 + 0.4 * (i % 2)), y0 + (y1 - y0) * (i + 0.5) / 17, 0.9]
                           for i in range(17)])
            out.append({"label": "handbag" if name == "orange" else "person", "score": 0.9,
                        "box": [float(x0), float(y0), float(x1), float(y1)],
                        "mask": m.astype(np.uint8) * 255, "keypoints": kp})
        return out


class Jumpy(Standin):
    """A stand-in whose outlines are 8 pixels too wide in every seventh picture."""

    def __call__(self, rgb):
        out = Standin.__call__(self, rgb)
        if self.calls % 7 == 0:
            for d in out:
                d["mask"] = ev.widen(d["mask"] > 127, 8).astype(np.uint8) * 255
        return out


def until_done(run, budget, patience=40.0):
    """Call run(budget) until it says it is done; returns how often it stopped before that. Every
    stopped run gets at least one frame further. On a slow or busy machine that can be one frame a
    run, so after `patience` seconds the budget is dropped and the next run finishes."""
    began, stops = time.time(), 0
    while not run(budget if time.time() - began < patience else None):
        stops += 1
        if stops > 500:
            sys.exit("test: a run that should finish keeps stopping")
    return stops


def write_video(path, pictures, fps, offset=0.0):
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-nostdin", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                          "-s", f"{W}x{H}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset", "veryfast",
                          "-crf", "10", "-g", "10", "-pix_fmt", "yuv420p", "-output_ts_offset", str(offset), path],
                         stdin=subprocess.PIPE)
    for im in pictures:
        p.stdin.write(im.tobytes())
    p.stdin.close()
    if p.wait():
        sys.exit("test: ffmpeg could not write " + path)


# ------------------------------------------------------------------ parts

def test_widen():
    m = np.zeros((60, 80), bool)
    m[30, 40] = True
    g = ev.widen(m, 6)
    ys, xs = np.nonzero(g)
    check("widen: a point becomes a disc of that radius",
          (xs.min(), xs.max(), ys.min(), ys.max()) == (34, 46, 24, 36) and abs(g.sum() - np.pi * 36) < 12,
          f"extent {xs.min()}..{xs.max()}, area {g.sum()}")
    m[:] = False
    m[20:30, 10:50] = True
    g = ev.widen(m, 4)
    ys, xs = np.nonzero(g)
    check("widen: a block grows by the radius on every side, corners round",
          (xs.min(), xs.max(), ys.min(), ys.max()) == (6, 53, 16, 33) and not g[16, 6] and g[16, 10])
    check("widen: radius 0 and empty masks are left alone",
          (ev.widen(m, 0) == m).all() and not ev.widen(np.zeros((5, 5), bool), 3).any())

    person = shape(100, 90, 80)
    near = np.zeros((H, W), bool)
    near[95:110, 118:130] = True                      # 3 px beside the body: touches once widened
    far = np.zeros((H, W), bool)
    far[20:35, 250:265] = True

    def det(label, m, score=0.9):
        ys, xs = np.nonzero(m)
        return {"label": label, "score": score, "box": [xs.min(), ys.min(), xs.max() + 1, ys.max() + 1],
                "mask": m.astype(np.uint8) * 255}
    out, n = ev.people_mask([det("person", person), det("handbag", near), det("handbag", far)], (H, W), 5)
    check("mask: the person and the bag they hold are hidden, a bag nobody holds is not",
          n == 1 and out[person].all() and out[near].all() and not out[far].any())
    check("mask: the hidden area is the shapes widened, no more",
          not (out & ~ev.widen(person | near, 5)).any() and out[98, 100 - 15 - 5] and not out[98, 100 - 15 - 7])
    board = np.zeros((H, W), bool)
    board[10:150, 110:300] = True                     # touches the person, and is three times their size
    out, n = ev.people_mask([det("person", person), det("book", board)], (H, W), 5)
    check("mask: a 'book' bigger than the person it touches (a display behind them) is not hidden",
          n == 1 and out[person].all() and not out[20, 200] and out.sum() == ev.widen(person, 5).sum())
    out, n = ev.people_mask([det("person", person, 0.1)], (H, W), 5, score=0.25)
    check("mask: a detection under the score limit is ignored", n == 0 and not out.any())
    out, n = ev.people_mask([{"label": "person", "score": 0.9, "box": [10, 20, 30, 60]}], (H, W), 2)
    check("mask: a detection without an outline hides its box", out[20:60, 10:30].all() and out.sum() < 24 * 44)


def test_workers():
    def make():
        return os.getpid()

    def work(pid, x):
        time.sleep(0.01 * (x % 3))                                      # finish out of order
        return x * x, pid

    def bad(pid, x):
        raise ValueError("no good")
    got = list(ev.farm(make, work, ((i, i) for i in range(30)), 3))
    pids = {r[1] for _, r in got}
    check("workers: results come back in the order of the jobs, from several processes",
          [k for k, _ in got] == list(range(30)) and all(r[0] == k * k for k, r in got) and len(pids) > 1
          and os.getpid() not in pids, f"{len(pids)} processes")
    got = list(ev.farm(make, work, ((i, i) for i in range(5)), 1))
    check("workers: with one worker the work is done in this process", [r for _, r in got] == [(i * i, os.getpid()) for i in range(5)])
    try:
        list(ev.farm(make, bad, ((i, i) for i in range(5)), 2))
        stopped = False
    except SystemExit as e:
        stopped = "no good" in str(e)
    check("workers: a worker that fails stops the run with its message", stopped)


def test_mask_folder(tmp):
    from PIL import Image
    src, out, out2 = os.path.join(tmp, "frames"), os.path.join(tmp, "m1"), os.path.join(tmp, "m2")
    os.makedirs(src)
    truth = {}
    for i in range(4):
        actors = [("red", 60 + 40 * i, 80, 90), ("green", 250, 150, 50)]
        Image.fromarray(picture(actors)).save(os.path.join(src, "f%02d.png" % i))
        truth["f%02d" % i] = shape(60 + 40 * i, 80, 90) | shape(250, 150, 50)
    Image.fromarray(BACK).save(os.path.join(src, "empty.jpg"))
    ok = ev.run_mask(src, out, Standin(), widen_frac=0.02)           # 0.02 * 320 = 6 px
    names = sorted(os.listdir(out))
    check("mask folder: one PNG per frame, named after it",
          ok and names == ["empty.png"] + ["f%02d.png" % i for i in range(4)], str(names))
    good = True
    for k, t in truth.items():
        m = np.asarray(Image.open(os.path.join(out, k + ".png"))) > 127
        good &= m[t].all() and not (m & ~ev.widen(t, 7)).any() and m[ev.widen(t, 5)].all()
    check("mask folder: white covers every person, widened by 6 pixels", good)
    check("mask folder: a frame without people gives a black mask",
          not np.asarray(Image.open(os.path.join(out, "empty.png"))).any())
    ev.run_mask(src, out2, Standin(), widen_frac=0.02, colmap=True)
    a = np.asarray(Image.open(os.path.join(out, "f01.png")))
    b = np.asarray(Image.open(os.path.join(out2, "f01.png.png")))
    check("mask folder: --colmap writes black-on-white named <frame file>.png",
          sorted(os.listdir(out2))[0] == "empty.jpg.png" and (a == 255 - b).all())
    d = Standin()
    ev.run_mask(src, out, d, widen_frac=0.02)
    check("mask folder: masks that exist are not made again", d.calls == 0)


def actors_at(n, fps):
    """The cast of the long test scene at frame n."""
    t = n / fps
    a = [("green", 40, 162, 34), ("yellow", 150, 166, 30)]                    # audience heads, always there
    if t < 6:
        a.append(("blue", 250, 80, 90))                                       # host, then leaves
    if 8 <= t < 11:
        a.append(("cyan", 252, 80, 90))                                       # someone else where the host stood
    if not 12 <= t < 17:
        a.append(("red", red_x(t), 75, 100))                                  # speaker, hidden for 5 s
    if 25 <= t < 28:
        a.append(("magenta", 20 + 90 * (t - 25), 95, 160))                    # passer-by close to the camera
    return a


def red_x(t):
    return 110 + 50 * np.sin(t / 4.0)


def test_mask_video(tmp):
    fps, n = 10, 80
    vid = os.path.join(tmp, "cam.ts")
    write_video(vid, [picture(actors_at(i, fps)) for i in range(n)], fps, offset=300.0)
    start = ev.probe(vid)["video_start"]
    event = os.path.join(tmp, "event.json")
    with open(event, "w") as f:
        json.dump({"cameras": [{"file": "/x/cam.ts", "video": {}, "sync": {"ok": True, "rate": 1.0, "offset": -250.0}}]}, f)
    out = os.path.join(tmp, "mv")
    ok = ev.run_mask(vid, out, Standin(), fps=2.0, event=event, save_frames=True, video=os.path.join(tmp, "mv.mkv"))
    with open(os.path.join(out, "index.json")) as f:
        idx = json.load(f)
    ts = [fr["t_cam"] for fr in idx["frames"]]
    want = [start + 0.5 * k for k in range(16)]
    check("mask video: one mask every half second, stamped with the file's own time",
          ok and idx["complete"] and len(ts) == 16 and max(abs(a - b) for a, b in zip(ts, want)) < 1e-3 and start > 299,
          f"{len(ts)} masks, first {ts[0]:.3f}, file starts {start:.3f}")
    check("mask video: event time comes from the timeline",
          idx["time"] == "event" and all(abs(fr["t"] - (fr["t_cam"] - 250.0)) < 1e-6 for fr in idx["frames"]))
    from PIL import Image
    fr = idx["frames"][3]
    m = np.asarray(Image.open(os.path.join(out, fr["mask"]))) > 127
    truth = np.zeros((H, W), bool)
    for a in actors_at(15, fps):
        truth |= shape(*a[1:])
    check("mask video: the mask belongs to its frame (people of frame 15 covered, 4 persons counted)",
          fr["mask"] == "cam_%09d.png" % round(ts[3] * 1000) and m[truth].mean() > 0.995
          and not (m & ~ev.widen(truth, 7)).any() and fr["people"] == 4 and os.path.exists(os.path.join(out, fr["mask"][:-4] + ".jpg")),
          f"covered {m[truth].mean():.3f}, people {fr['people']}")
    got = list(ev.frames(os.path.join(tmp, "mv.mkv")))
    check("mask video: the mask video holds the same masks", len(got) == 16 and ((got[3][1][..., 0] > 127) == m).all())
    out2 = os.path.join(tmp, "mv2")
    runs = until_done(lambda bud: ev.run_mask(vid, out2, Standin(delay=0.05), fps=2.0, event=event, budget=bud), 0.45)
    with open(os.path.join(out2, "index.json")) as f:
        idx2 = json.load(f)
    same = [f["mask"] for f in idx2["frames"]] == [f["mask"] for f in idx["frames"]]
    check("mask video: stopped by the budget and continued, it gives the same masks",
          1 <= runs <= 15 and same and idx2["complete"], f"{runs} stops, {len(idx2['frames'])} masks")
    out3 = os.path.join(tmp, "mv3")
    first = ev.run_mask(vid, out3, None, fps=2.0, event=event, save_frames=True, frames_only=True)
    with open(os.path.join(out3, "index.json")) as f:
        idx3 = json.load(f)
    first = first and not idx3["complete"] and len(idx3["frames"]) == 16 and not [x for x in os.listdir(out3) if x.endswith(".png")]
    with open(os.path.join(out3, "busy.pid"), "w") as f:
        f.write(str(os.getppid()))                                   # a live process has the folder
    d = Standin()
    busy = ev.run_mask(vid, out3, d, fps=2.0, event=event, save_frames=True) is False and d.calls == 0
    with open(os.path.join(out3, "busy.pid"), "w") as f:
        f.write("999999999")                                         # a process that is gone
    runs = 0
    while not ev.run_mask(vid, out3, d, fps=2.0, event=event, save_frames=True, budget=0.01):
        runs += 1
        if runs > 30:
            break
    with open(os.path.join(out3, "index.json")) as f:
        idx3 = json.load(f)
    m3 = np.asarray(Image.open(os.path.join(out3, idx3["frames"][3]["mask"]))) > 127
    check("mask video: frames saved first without a detector, masks made from them later, give the same masks",
          first and idx3["complete"] and d.calls == 16 and runs == 15 and (m3 != m).mean() < 0.005
          and [f["people"] for f in idx3["frames"]] == [f["people"] for f in idx["frames"]]
          and not any("todo" in f for f in idx3["frames"]) and not os.path.exists(os.path.join(out3, "busy.pid")),
          f"{d.calls} detector calls, {runs} stops, {100 * (m3 != m).mean():.2f} % of a mask differs")
    check("mask video: a folder another run is writing is left alone", busy)
    out5 = os.path.join(tmp, "mv5")
    ev.run_mask(vid, out5, None, fps=2.0, event=event, save_frames=True, frames_only=True)
    ok5 = ev.run_mask(vid, out5, Standin(), fps=2.0, event=event, save_frames=True, workers=3)
    with open(os.path.join(out5, "index.json")) as f:
        idx5 = json.load(f)
    check("mask video: three worker processes give the same masks as one",
          ok5 and idx5["complete"] and [(f["mask"], f["people"], f["area"]) for f in idx5["frames"]]
          == [(f["mask"], f["people"], f["area"]) for f in idx3["frames"]]
          and all((np.asarray(Image.open(os.path.join(out5, f["mask"]))) == np.asarray(Image.open(os.path.join(out3, f["mask"])))).all()
                  for f in idx5["frames"]))
    out6 = os.path.join(tmp, "mv6")
    ev.run_mask(vid, out6, None, fps=2.0, event=event, save_frames=True, frames_only=True)
    early = ev.run_track([out6], os.path.join(tmp, "mv6.track.json"), Standin(), event=event)
    tr = ev.run_track([out], os.path.join(tmp, "mv.track.json"), Standin(), event=event)
    check("track from frames saved without a detector (no masks yet): the same track",
          early is not None and early["people"] == tr["people"] and early["speaker"] == tr["speaker"])
    sp = next((p for p in tr["people"] if p["speaker"]), None)
    worst = max(abs((b[0] + b[2]) / 2 * W - red_x(tc - start)) for tc, b in zip(sp["t_cam"], sp["box"])) if sp else 99
    check("track from the frames a mask run saved: same people, speaker found, times kept",
          sp is not None and len(tr["people"]) == 4 and len(sp["t"]) == 16 and worst < 2.5 and tr["fps"] == 2.0
          and abs(sp["t"][3] - (ts[3] - 250.0)) < 1e-3 and tr["files"][0]["file"].endswith("cam.ts"),
          f"{len(tr['people'])} people, worst {worst:.2f} px")


def still_scene(n, fps):
    """A tall statue that never moves, a head that sways, and a speaker who walks up to the statue,
    stands close beside it for a few seconds, and walks back."""
    t = n / fps
    x = 60 + 20 * t if t < 7.5 else 210 if t < 11 else 210 - 20 * (t - 11)
    return [("yellow", 250, 80, 110), ("green", 40 + 4 * np.sin(1.3 * t), 162, 34), ("red", x, 75, 80)]


def test_still(tmp):
    rng = np.random.default_rng(5)
    n = 3000                                              # 25 minutes at 2 samples a second
    fr = np.arange(n)

    def boxes(cx, cy, sway):
        c = np.array([cx, cy]) + sway
        return np.concatenate([c - [0.015, 0.03], c + [0.015, 0.03]], 1)
    statue = boxes(0.30, 0.80, rng.normal(0, 0.0005, (n, 2)))                 # half a pixel of jitter at 960 wide
    listener = boxes(0.60, 0.85, 0.01 * np.sin(fr / 40.0)[:, None] * [1, 0.3] + rng.normal(0, 0.002, (n, 2)))
    got = ev.still_places(np.concatenate([statue, listener]), np.concatenate([fr, fr]), 0.5, aspect=9 / 16)
    check("still: a box that never moves for ten minutes is a thing; a listener who sways a little is not",
          len(got) == 1 and abs(got[0]["box"][0] - 0.285) < 0.002 and got[0]["share"] > 0.95 and max(got[0]["members"]) < n,
          f"{len(got)} places" + (f", there in {got[0]['share']:.2f} of the samples" if got else ""))
    check("still: four minutes without moving is not enough", not ev.still_places(statue[:480], fr[:480], 0.5, aspect=9 / 16))
    half, most = rng.random(n) < 0.5, rng.random(n) < 0.85
    check("still: seen in half of the samples is not enough, in most of them is",
          not ev.still_places(statue[half], fr[half], 0.5, aspect=9 / 16)
          and len(ev.still_places(statue[most], fr[most], 0.5, aspect=9 / 16)) == 1)
    late = np.concatenate([[0, 100], np.arange(1500, n)])
    got = ev.still_places(statue[late], late, 0.5, aspect=9 / 16)
    check("still: lone sightings long before do not stretch the time it was there",
          len(got) == 1 and got[0]["first"] == 1500 and got[0]["last"] == n - 1, str([(g["first"], g["last"]) for g in got]))

    from PIL import Image
    fps, frames_n = 10, 150
    vid = os.path.join(tmp, "still.ts")
    write_video(vid, [picture(still_scene(i, fps)) for i in range(frames_n)], fps, offset=50.0)
    out, out2 = os.path.join(tmp, "sm"), os.path.join(tmp, "sm_spared")
    ev.run_mask(vid, out, Standin(), fps=2.0, save_frames=True)
    places = ev.spare_still(out, out2, min_seconds=8.0)
    with open(os.path.join(out2, "index.json")) as f:
        idx = json.load(f)
    start = ev.probe(vid)["video_start"]
    statue_px, ok, cleared, kept = shape(250, 80, 110), True, 0, 0
    wide = ev.widen(statue_px, 6)
    for fr_ in idx["frames"]:
        a = np.asarray(Image.open(os.path.join(out, fr_["mask"]))) > 127
        b = np.asarray(Image.open(os.path.join(out2, fr_["mask"]))) > 127
        cast = still_scene(round((fr_["t_cam"] - start) * fps), fps)
        ok &= a[statue_px].all() and b[shape(*cast[1][1:])].mean() > 0.99 and b[shape(*cast[2][1:])].mean() > 0.99
        ok &= not (b & ~a).any()
        if fr_.get("spared"):
            cleared += 1
            ok &= not b[wide].any() and not (a & ~b & ~wide).any()          # the statue's blob went, nothing else
        else:
            kept += 1
            ok &= (a == b).all() and 7.0 < fr_["t_cam"] - start < 11.5
    check("spare still: the statue is cleared from the masks while it stands alone, and stays hidden while "
          "the speaker stands close beside it; the speaker and the swaying head stay hidden",
          ok and len(places) == 1 and cleared >= 20 and 6 <= kept <= 10 and cleared + kept == 30
          and places[0]["masks_changed"] == cleared and idx["made_from"].endswith("sm"),
          f"{len(places)} place, cleared in {cleared} masks, kept in {kept}")
    tr = ev.run_track([out], os.path.join(tmp, "still.track.json"), Standin(), still_seconds=8.0)
    by = {round((p["box"][0][0] + p["box"][0][2]) / 2 * W / 10): p for p in tr["people"]}     # by first position
    sp = next((p for p in tr["people"] if p["speaker"]), None)
    check("track: the statue is marked as never moving and is not the speaker, though it is the tallest and always there",
          len(tr["people"]) == 3 and by[25]["still"] and not by[6]["still"] and sp is by[6]
          and sum(p["still"] for p in tr["people"]) == 1 and by[25]["score"] > by[6]["score"],
          ", ".join(f"{p['id']} still={p['still']} score={p['score']:.1f}" for p in tr["people"]))


def test_track(tmp):
    fps, n = 10, 400
    a, b = os.path.join(tmp, "a.ts"), os.path.join(tmp, "b.ts")
    write_video(a, [picture(actors_at(i, fps)) for i in range(200)], fps, offset=100.0)
    write_video(b, [picture(actors_at(i, fps)) for i in range(200, n)], fps, offset=120.0)
    start = ev.probe(a)["video_start"]
    rate, offset = 1.00001, 49.5
    event = os.path.join(tmp, "ev2.json")
    rec = {"index": 0, "rate": rate, "offset": offset}
    with open(event, "w") as f:
        json.dump({"cameras": [{"file": "/x/a.ts", "video": {}, "sync": {"ok": True, "rate": 1.0002, "offset": 48.0},
                                "in_recording": rec},
                               {"file": "/x/b.ts", "video": {}, "sync": {"ok": False}, "in_recording": rec}]}, f)
    out = os.path.join(tmp, "track.json")
    runs = until_done(lambda bud: ev.run_track([a, b], out, Standin(delay=0.02), event=event, fps=5.0, budget=bud) is not None, 1.5)
    with open(out) as f:
        tr = json.load(f)

    def who(colour_x, t_scene, y):
        """id of the person whose box centre is at (x, y) pixels at scene time t."""
        te = rate * (start + t_scene) + offset
        for p in tr["people"]:
            for t, bx in zip(p["t"], p["box"]):
                if abs(t - te) < 0.02 and abs((bx[0] + bx[2]) / 2 * W - colour_x) < 6 and abs((bx[1] + bx[3]) / 2 * H - y) < 25:
                    return p["id"]
        return None
    red = {who(red_x(t), t, 75) for t in (1, 5, 11, 18, 22, 30, 39)}
    check("track: stopped by the budget and continued", runs >= 1, f"{runs} stops")
    check("track: the speaker keeps one identity across a 5 s gap and across two files",
          len(red) == 1 and None not in red, str(red))
    sp = next((p for p in tr["people"] if p["speaker"]), None)
    check("track: the speaker is the person at the front who stays", sp is not None and {sp["id"]} == red == {tr["speaker"]},
          f"speaker {tr['speaker']}, scores " + ", ".join(f"{p['id']}={p['score']:.0f}" for p in tr["people"]))
    check("track: the speaker's track was joined from pieces (the gap, and the passer-by in front) and covers the time in view",
          sp is not None and sp["pieces"] in (2, 3) and 33.5 <= sp["seconds"] <= 35.2, f"{sp and sp['pieces']} pieces, {sp and sp['seconds']} s")
    ids = [who(250, 3, 80), who(252, 9.4, 80), who(40, 20, 162), who(150, 20, 166), who(20 + 90 * 1.4, 26.4, 95)]
    check("track: host, the person who stood there next, two audience heads and a passer-by are five other people",
          None not in ids and len(set(ids)) == 5 and not set(ids) & red, str(ids))
    heads = [p for p in tr["people"] if p["id"] in ids[2:4]]
    check("track: heads at the bottom of the picture score nothing, however long they stay",
          len(heads) == 2 and all(p["score"] == 0 and p["seconds"] > 38.5 for p in heads),
          ", ".join(f"{p['seconds']} s" for p in heads))
    ok, worst = sp is not None, 0.0
    if sp:
        for t, tc, fi, bx in zip(sp["t"], sp["t_cam"], sp["file"], sp["box"]):
            ok &= abs(t - (rate * tc + offset)) < 1e-3
            if not 25.4 < tc - start < 27.6:                            # half hidden by the passer-by then
                worst = max(worst, abs((bx[0] + bx[2]) / 2 * W - red_x(tc - start)))
        ok &= sp["file"][0] == 0 and sp["file"][-1] == 1 and abs(sp["t_cam"][1] - sp["t_cam"][0] - 0.2) < 1e-3
    check("track: times are event time and each box is where the shape was at that time", ok and worst < 2.5,
          f"worst {worst:.2f} px")
    k = np.array(sp["keypoints"]) if sp else np.zeros((1, 17, 3))
    bx = np.array(sp["box"]) if sp else np.zeros((1, 4))
    check("track: 17 body points per sample, inside the box, as fractions",
          k.shape[1:] == (17, 3) and (k[..., 0] >= bx[:, None, 0] - 1e-3).all() and (k[..., 0] <= bx[:, None, 2] + 1e-3).all()
          and (k[..., 1] >= bx[:, None, 1] - 1e-3).all() and (k[..., 1] <= bx[:, None, 3] + 1e-3).all() and k.max() <= 1)
    out_w = os.path.join(tmp, "track_w.json")
    runs = until_done(lambda bud: ev.run_track([a, b], out_w, Standin(delay=0.02), event=event, fps=5.0, budget=bud,
                                               workers=3) is not None, 1.5)
    with open(out_w) as f:
        tr_w = json.load(f)
    check("track: three worker processes, stopped by the budget and continued, give the same track",
          runs >= 1 and tr_w["people"] == tr["people"] and tr_w["speaker"] == tr["speaker"], f"{runs} stops")
    d = Standin()
    tr2 = ev.run_track([a, b], out, d, event=event, fps=5.0, stitch_gap=3.0)
    red2 = {p["id"] for p in tr2["people"] if p["score"] > 5}
    check("track: kept detections are used again; with a shorter joining limit the speaker becomes two people",
          d.calls == 0 and len(red2) == 2, f"{d.calls} detector calls, {len(red2)} people")

    # pieces that must not be joined, and the box between samples
    def piece(t0, t1, x, look, hgt=0.5):
        return [(k * 0.2, {"box": [x - 0.05, 0.2, x + 0.05, 0.2 + hgt], "score": 0.9, "look": look})
                for k in range(round(t0 / 0.2), round(t1 / 0.2))]
    la, lb = [1.0] + [0.0] * 63, [0.0, 1.0] + [0.0] * 62
    check("stitch: same look, near, 4 s later: one person", len(ev.stitch([piece(0, 5, 0.3, la), piece(9, 12, 0.35, la)])) == 1)
    check("stitch: a different look is another person", len(ev.stitch([piece(0, 5, 0.3, la), piece(9, 12, 0.35, lb)])) == 2)
    check("stitch: too far away for the time gone is another person",
          len(ev.stitch([piece(0, 5, 0.1, la), piece(5.6, 8, 0.9, la)])) == 2)
    check("stitch: half the size is another person", len(ev.stitch([piece(0, 5, 0.3, la), piece(6, 8, 0.3, la, 0.2)])) == 2)
    check("stitch: overlapping in time at another place is another person",
          len(ev.stitch([piece(0, 5, 0.3, la), piece(4, 8, 0.4, la)])) == 2)
    check("stitch: overlapping for a moment with the boxes on each other is one body found twice; for long it is not",
          len(ev.stitch([piece(0, 5, 0.3, la), piece(4, 8, 0.33, la)])) == 1
          and len(ev.stitch([piece(0, 9, 0.3, la), piece(4, 12, 0.33, la)])) == 2)
    # someone steps aside fast: for one sample the detector gives a weak box where they were and a sure one where they are
    step = [(k * 0.5, [{"box": [x - 0.08, 0.3, x + 0.08, 0.9], "score": 0.95, "look": la}]) for k, x in
            enumerate([0.5] * 10 + [0.44] + [0.38] * 10)]
    step[10][1].insert(0, {"box": [0.43, 0.35, 0.58, 0.9], "score": 0.3, "look": la})
    got, _ = ev.build_people(step, 0.5)
    check("link: a weak box left behind by a fast step does not split the person in two",
          len(got) == 1 and got[0]["pieces"] == 1 and len(got[0]["items"]) == 21 and got[0]["items"][10][1]["score"] == 0.95,
          f"{len(got)} people")
    twice = [(k * 0.5, [{"box": [0.4, 0.3, 0.56, 0.9], "score": 0.95, "look": la}] if k < 12 else []) for k in range(24)]
    for k in range(9, 24):
        twice[k][1].append({"box": [0.46, 0.25, 0.66, 0.92], "score": 0.97, "look": la})
    got, _ = ev.build_people(twice, 0.5)
    ts_ = [t for t, _ in got[0]["items"]]
    check("track: a body found twice for a second stays one person with one box a sample",
          len(got) == 1 and len(ts_) == 24 and len(set(ts_)) == 24, f"{len(got)} people")
    check("stitch: a gap longer than the limit is another person",
          len(ev.stitch([piece(0, 5, 0.3, la), piece(30, 33, 0.3, la)], max_gap=20)) == 2)
    check("stitch: of two candidates the closer one continues the track",
          sorted(len(c) for c in ev.stitch([piece(0, 5, 0.3, la), piece(7, 9, 0.8, la), piece(7, 9, 0.32, la)])) == [1, 2])
    # two people in nearly the same clothes walk through each other, and the boxes trade places there
    lc = [0.8, 0.2] + [0.0] * 62
    def crossing(k, swap):
        a, b = 0.2 + 0.015 * k, 0.8 - 0.015 * k                         # they meet at k = 20
        both = [{"box": [a - 0.06, 0.3, a + 0.06, 0.9], "score": 0.95, "look": la},
                {"box": [b - 0.06, 0.3, b + 0.06, 0.9], "score": 0.95, "look": lc}]
        return both[:1] if swap and k > 21 else both                    # the second one leaves, hidden by the first
    for swap, name in ((False, "both go on"), (True, "one is gone afterwards")):
        got, _ = ev.build_people([(k * 0.5, crossing(k, swap)) for k in range(40)], 0.5)
        clean = [len({d["look"][1] for _, d in p["items"] if not d.get("met")}) == 1 for p in got]
        check(f"meeting: two people who pass each other keep their identities ({name})", len(got) == 2 and all(clean),
              f"{len(got)} people")
    wrong = [[(k * 0.5, crossing(k, False)[0 if (k <= 20) == (n == 0) else 1]) for k in range(40)] for n in (0, 1)]
    cut_, origin = ev.part_at_meetings([list(p) for p in wrong])        # linked the wrong way round after the meeting
    got = ev.stitch(cut_, origin=origin)
    check("meeting: a link that went on with the wrong person is put right by the looks",
          len(cut_) == 4 and len(got) == 2 and all(len({d["look"][1] for p in c for _, d in p if not d.get("met")}) == 1 for c in got),
          f"{len(cut_)} parts, {len(got)} people")
    got, _ = ev.build_people([(k * 0.5, [{"box": [0.4, 0.3, 0.5, 0.9], "score": 0.95, "look": la}]) for k in range(40)], 0.5,
                             part=[10.0])
    check("track: --part ends a track at a time set by hand and starts a new one",
          [(p["items"][0][0], p["items"][-1][0]) for p in got] == [(0.0, 9.5), (10.0, 19.5)], f"{len(got)} people")
    ts, bs = [0.0, 1.0, 10.0], [[0, 0, 1, 1], [2, 2, 3, 3], [5, 5, 6, 6]]
    def stay(t0, t1, x, hgt, y0=0.2, still=False):
        return {"still": still, "items": [(float(t), {"box": [x - 0.05, y0, x + 0.05, y0 + hgt]}) for t in np.arange(t0, t1, 0.5)]}
    cast = [stay(0, 100, 0.3, 0.5), stay(95, 240, 0.35, 0.6),          # two speakers, one after the other
            stay(0, 240, 0.8, 0.25, y0=0.7),                            # a head low in the picture, always there
            stay(0, 240, 0.6, 0.7, still=True),                         # a statue
            stay(130, 140, 0.5, 0.75)]                                  # someone walks past
    got = ev.turns(cast, 0.5)
    check("turns: two people at the front one after the other are two turns; a low head, a statue and a passer-by take none",
          [g[0] for g in got] == [0, 1] and got[0][1] == 0 and 85 < got[0][2] < 100 and 95 <= got[1][1] < 125 and got[1][2] > 235,
          str([(g[0], g[1], g[2]) for g in got]))
    check("box between samples: interpolated, held near one sample, none in a long gap",
          ev.box_at(ts, bs, 0.5) == [1, 1, 2, 2] and ev.box_at(ts, bs, 1.6) == [2, 2, 3, 3]
          and ev.box_at(ts, bs, 5.0) is None and ev.box_at(ts, bs, 10.7) == [5, 5, 6, 6] and ev.box_at(ts, bs, 12) is None)


def test_edge():
    disc = (XX - 160) ** 2 + (YY - 90) ** 2 <= 50 ** 2
    img = np.where(disc[..., None], np.array(COL["red"]), np.array([240, 240, 240])).astype(np.uint8)
    rough = (XX - 163) ** 2 + (YY - 88) ** 2 <= 49 ** 2                  # outline a few pixels off
    a = ev.soft_edge(rough.astype(np.float32), img, 6)
    row = a[90, 160:260]
    check("soft edge: solid inside, clear outside, graded between",
          a[90, 160] == 1 and a[90, 240] == 0 and 2 <= ((row > 0.02) & (row < 0.98)).sum() <= 20
          and (np.diff(row) <= 1e-3).all(), f"{((row > 0.02) & (row < 0.98)).sum()} graded pixels")
    check("soft edge: it moves to the picture's own edge when the outline is a little off",
          abs(int((a > 0.5).sum()) - int(disc.sum())) < 0.02 * disc.sum() and ((a > 0.5) ^ disc).sum() < 0.03 * disc.sum(),
          f"{((a > 0.5) ^ disc).sum()} pixels differ of {disc.sum()}")
    check("soft edge: nothing in, nothing out", not ev.soft_edge(np.zeros((H, W), np.float32), img, 6).any())
    soft = np.clip((52 - np.hypot(XX - 160, YY - 90)) / 6, 0, 1).astype(np.float32)
    blur = (img * soft[..., None] + 240 * (1 - soft[..., None])).astype(np.uint8)       # what a camera records
    p = ev.pull_colour(blur, soft, 4)
    ring = (soft > 0.2) & (soft < 0.6)
    check("edge colour: pulled from inside the figure, not mixed with the background",
          blur[ring][:, 1].mean() > 120 and p[ring][:, 1].mean() < 75 and (p[soft > 0.95] == blur[soft > 0.95]).all(),
          f"green in the edge {blur[ring][:, 1].mean():.0f} -> {p[ring][:, 1].mean():.0f}")


def test_layer(tmp):
    fps, n = 30, 90

    def x_at(i):
        return 90 + 3.0 * i if i < 75 else None                         # 3 px a frame; gone after 2.5 s

    pics = [picture(([("red", x_at(i), 80, 110)] if x_at(i) else []) + [("green", 30, 165, 30)]) for i in range(n)]
    vid = os.path.join(tmp, "close.ts")
    write_video(vid, pics, fps, offset=500.0)
    start = ev.probe(vid)["video_start"]
    event = os.path.join(tmp, "ev3.json")
    with open(event, "w") as f:
        json.dump({"cameras": [{"file": "close.ts", "video": {}, "sync": {"ok": True, "rate": 1.0, "offset": -400.0}}]}, f)
    out = os.path.join(tmp, "speaker")
    d = Standin(delay=0.01)
    runs = until_done(lambda bud: ev.run_layer(vid, out, d, d, event=event, png=True, packed=True, band=0.012, budget=bud,
                                               track_fps=10), 1.0)
    with open(out + ".json") as f:
        meta = json.load(f)
    cx, cy, cw, ch = meta["crop"]
    got = list(ev.read_layer(out + ".webm"))
    check("layer: stopped by the budget and continued", runs >= 1, f"{runs} stops")
    check("layer: every frame is there, at the source's frame rate",
          len(got) == n == meta["frames"] and meta["fps"] == "30/1"
          and max(abs(t - i / fps) for i, (t, _) in enumerate(got)) < 2e-3, f"{len(got)} frames")
    check("layer: its start is given in event time", abs(meta["t_cam0"] - start) < 1e-3
          and abs(meta["t0"] - (start - 400.0)) < 1e-3 and meta["time"] == "event")
    worst, solid, clear, graded, colour = 0.0, True, True, 0, True
    for i, (t, rgba) in enumerate(got):
        al = rgba[..., 3].astype(float) / 255
        if x_at(i) is None:
            continue
        truth = shape(x_at(i), 80, 110)[cy:cy + ch, cx:cx + cw]
        ys, xs = np.nonzero(al > 0.5)
        worst = max(worst, abs(xs.mean() + cx - XX[shape(x_at(i), 80, 110)].mean()))
        core, far = ~ev.widen(~truth, 8), ~ev.widen(truth, 8)
        solid &= al[core].min() > 0.97
        clear &= al[far].max() < 0.03
        graded += int(((al > 0.1) & (al < 0.9)).sum() > 20)
        c = rgba[..., :3][core].mean(0)
        colour &= abs(c - COL["red"]).max() < 25
    check("layer: each frame shows the speaker where they were at that moment (no frame slip)", worst < 1.5,
          f"worst {worst:.2f} px at 3 px a frame")
    check("layer: solid inside the figure, clear outside, soft edge between", solid and clear and graded == 75,
          f"solid {solid}, clear {clear}, frames with a graded edge {graded}")
    check("layer: the colour inside is the recorded colour", colour)
    st = meta["state"]
    gone = [i for i, (t, rgba) in enumerate(got) if not rgba[..., 3].any()]
    check("layer: when the speaker leaves, the outline is held for 6 frames, then the layer is empty",
          st[:75] == [1] * 75 and st[75:81] == [2] * 6 and st[81:] == [0] * 9 and gone == list(range(81, 90))
          and all(b is None for b in meta["box"][81:]), f"states {st[70:]}")
    b = meta["box"][30]
    ys, xs = np.nonzero(shape(x_at(30), 80, 110))
    check("layer: the box of each frame places the cut-out in the source picture",
          abs(b[0] * W - xs.min()) < 2.5 and abs(b[2] * W - xs.max() - 1) < 2.5 and abs(b[1] * H - ys.min()) < 2.5
          and abs(b[3] * H - ys.max() - 1) < 2.5 and cx <= xs.min() and cx + cw >= xs.max(), str(b))
    check("layer: the green head at the bottom is not in the cut-out",
          all(abs(rgba[..., :3][rgba[..., 3] > 128].mean(0) - COL["red"]).max() < 40 for _, rgba in got[:75:10]))
    pk = ev.probe(out + ".mp4")
    frames_pk = list(ev.frames(out + ".mp4"))
    half = frames_pk[30][1]
    matte = half[:, cw:, 0] > 127
    check("layer: the packed copy has colour on the left and the matte on the right",
          (pk["width"], pk["height"]) == (2 * cw, ch) and len(frames_pk) == n
          and (matte ^ (got[30][1][..., 3] > 127)).sum() < 40 and abs(half[:, :cw][matte].mean(0) - COL["red"]).max() < 30)
    from PIL import Image
    im = np.asarray(Image.open(os.path.join(out + "_png", "000030.png")))
    check("layer: the PNG copy has the same frames", im.shape == (ch, cw, 4)
          and len(os.listdir(out + "_png")) == n and np.abs(im[..., 3].astype(int) - got[30][1][..., 3]).mean() < 3)

    def upper_half(rgb, prob, box):                                       # a stand-in for a sharper outline
        keep = prob.copy()
        keep[int((box[1] + box[3]) / 2):] = 0
        return keep
    upper_half.name = "a test refiner"
    out2 = os.path.join(tmp, "speaker2")
    ev.run_layer(vid, out2, d, d, duration=1.0, band=0.012, track_fps=10, refine=upper_half)
    with open(out2 + ".json") as f:
        meta2 = json.load(f)
    got2 = list(ev.read_layer(out2 + ".webm"))
    b1, b2 = meta["box"][10], meta2["box"][10]
    check("layer: --duration cuts a part, and an outline refiner is used when given",
          len(got2) == 30 == meta2["frames"] and "a test refiner" in meta2["outline"] and "sharpened" not in meta["outline"]
          and abs(b2[1] - b1[1]) < 0.02 and abs((b2[3] - b2[1]) - (b1[3] - b1[1]) / 2) < 0.03 and not os.path.exists(out2 + "_png"),
          f"box {b1} -> {b2}")

    rough = np.zeros((60, 80), np.float32)
    rough[20:50, 40:] = 1
    rough[25:31, 76:] = 0                                               # ragged at the right border
    rough[50:53, 60:70] = 1                                             # and a bit more at the bottom
    a = ev.to_border(rough, [120, 0, 80, 60], (200, 100), 5)            # the window touches right and top only
    b = ev.to_border(rough, [20, 40, 80, 60], (200, 100), 5)            # the window touches the bottom only
    check("layer: at the picture's own border the outline is cut straight, elsewhere it is left alone",
          (a[20:50, 40:] == 1).all() and a.sum() == 30 * 40 + 30 and (b[:55] == rough[:55]).all() and not b[55:].any())
    tries = []

    def busy():
        tries.append(1)
        if len(tries) < 3:
            raise OSError(12, "Cannot allocate memory")
        return "read"

    def gone():
        tries.append(1)
        raise FileNotFoundError(2, "no such file")
    was = ev.patient(busy) == "read" and len(tries) == 3
    try:
        ev.patient(gone)
    except FileNotFoundError:
        was = was and len(tries) == 4
    check("files: a read that fails for want of memory is tried again, a missing file is not", was, f"{len(tries)} tries")
    lost = os.path.join(tmp, "lost_work")
    os.makedirs(lost)
    def figure(i, arm):
        m = np.zeros((90, 120), np.uint8)
        m[20:90, 50 + i // 10:80 + i // 10] = 255
        if arm:
            m[30:40, 20 + i // 6:55] = 255                              # an arm, moving slowly
        return m
    gone_ = lambda i: 10 <= i < 15 or i == 30 or i >= 50                 # lost for 5 frames, for one, and really lowered at 50
    for i in range(80):
        ev.save_image(os.path.join(lost, "%06d.p.png" % i), figure(i, not gone_(i)))
    fixed = ev.mend_outlines(lost, [1] * 80)
    left = max((ev.load_grey(os.path.join(lost, "%06d.p.png" % i)) != figure(i, i < 50)).sum() for i in range(80))
    check("layer: an arm the outline loses for a few frames is put back, a lowered arm is not",
          fixed == [10, 11, 12, 13, 14, 30] and left <= 30, f"{fixed}, at most {left} of 300 pixels off")
    # the same with a refiner, which finds the figure's edge near the rough outline it is given
    vid8, work8 = os.path.join(tmp, "follow.ts"), os.path.join(tmp, "follow_work")
    os.makedirs(work8)
    def arm_at(i):
        m = shape(150, 80, 110)
        y = 100 - i                                                     # a raised arm, moving up
        m[y:y + 12, 100:150] = True
        return m
    write_video(vid8, [np.where(arm_at(i)[..., None], np.array(COL["red"], np.uint8), BACK) for i in range(50)], fps)
    i8 = ev.probe(vid8)
    part8 = {"state": [1] * 50, "t_cam": [round(t, 6) for t, _ in ev.frames(vid8, i8)]}
    for i in range(50):
        m = arm_at(i)
        if 20 <= i < 28:
            m[:, :128] = False                                          # the detector loses most of the arm
        ev.save_image(os.path.join(work8, "%06d.p.png" % i), m.astype(np.uint8) * 255)
    def edge(rgb, rough, box):
        red = np.abs(rgb.astype(int) - COL["red"]).max(2) < 60
        if box is not None:                                             # like the real one, nothing far outside the box
            inside_ = np.zeros(red.shape, bool)
            inside_[int(box[1]):int(box[3]), int(box[0]):int(box[2])] = True
            red &= inside_
        return (red & ev.widen(rough > 0.5, 6)).astype(np.float32)
    got8 = ev.follow_outlines(edge, vid8, i8, work8, part8, 3, [0, 0, W, H], (W, H))
    # measured against the same refiner started from the true outline: the encoded video has soft edges
    ideal = {i: edge(rgb, arm_at(i), None) > 0.5 for i, (_, rgb) in enumerate(ev.frames(vid8, i8)) if i in got8}
    off8 = max((((ev.load_grey(os.path.join(work8, "%06d.p.png" % i)) > 127) ^ ideal[i]).sum() for i in got8), default=-1)
    check("layer: an arm lost while it moves is followed from the frame before", got8 == list(range(20, 28)) and off8 <= 15,
          f"{got8}, at most {off8} pixels from what the true outline gives ({ideal[20].sum() if 20 in ideal else 0})")
    wall = np.full((80, 120, 3), 200, np.uint8)                         # a dark figure, dark slits behind it on one side
    for y_ in range(20, 70, 8):
        wall[y_:y_ + 3, 60:110] = 30
    wall[10:75, 20:60] = 30
    body_ = np.zeros((80, 120), np.float32)
    body_[10:75, 20:60] = 1
    loose, tight = ev.soft_edge(body_, wall, 6), ev.soft_edge(body_, wall, 6, 2.0)
    check("layer: thin dark things behind a dark figure do not stick to a sharp outline",
          (loose[:, 63:] > 0.5).sum() > 20 and not (tight[:, 63:] > 0.5).any() and (tight[14:71, 24:56] > 0.99).all(),
          f"{(loose[:, 63:] > 0.5).sum()} pixels without, {(tight[:, 63:] > 0.5).sum()} with")
    bits = np.zeros((60, 80), np.float32)
    bits[10:50, 10:40] = 0.9                                            # the figure, with a gap inside
    bits[25:30, 20:25] = 0.1
    bits[5:8, 60:63] = 0.8                                              # a speck
    bits[30:45, 55:65] = 0.9                                            # a hand on its own
    c = ev.tidy(bits)
    check("layer: loose specks of the outline are dropped; a hand on its own and a gap inside the figure stay",
          not c[5:8, 60:63].any() and (c[30:45, 55:65] == bits[30:45, 55:65]).all() and (c[10:50, 10:40] == bits[10:50, 10:40]).all())

    out3, out4, d3 = os.path.join(tmp, "speaker3"), os.path.join(tmp, "speaker4"), Standin()
    one = ev.run_layer(vid, out3, d3, d3, duration=1.0, band=0.012, track_fps=10, outlines_only=True)
    between = not os.path.exists(out3 + ".webm") and len(os.listdir(out3 + "_work")) == 30 and d3.calls >= 30
    two = ev.run_layer(vid, out3, None, None, duration=1.0, band=0.012, track_fps=10)          # no detector at all
    ev.run_layer(vid, out4, d, d, duration=1.0, band=0.012, track_fps=10)                       # in one go
    got3, got4 = list(ev.read_layer(out3 + ".webm")), list(ev.read_layer(out4 + ".webm"))
    with open(out3 + ".json") as f:
        meta3 = json.load(f)
    with open(out4 + ".json") as f:
        meta4 = json.load(f)
    check("layer: outlines first, finished later without a detector, gives the same layer as one go",
          one and two and between and len(got3) == len(got4) == 30 and meta3["box"] == meta4["box"]
          and all((a[1] == b[1]).all() for a, b in zip(got3, got4)) and not os.path.exists(out3 + "_work")
          and not os.path.exists(out3 + ".part.json"), f"{d3.calls} detector calls in the first pass")

    out5 = os.path.join(tmp, "speaker5")
    runs = until_done(lambda bud: ev.run_layer(vid, out5, Standin(delay=0.01), Standin(), event=event, band=0.012, budget=bud,
                                               track_fps=10, workers=3), 1.0)
    with open(out5 + ".json") as f:
        meta5 = json.load(f)
    got5 = list(ev.read_layer(out5 + ".webm"))
    check("layer: three worker processes, stopped by the budget and continued, give the same layer",
          runs >= 1 and meta5["state"] == meta["state"] and meta5["box"] == meta["box"] and len(got5) == len(got)
          and all((a[1] == b[1]).all() for a, b in zip(got5, got)), f"{runs} stops")

    # a long layer in two pieces: same window, a thing in front, a brightened copy, joined again
    lect = [0.55, 0.6, 0.65, 1.0]                                       # covers columns 176 .. 208 from row 108 down
    lect_px = [round(v * n) for v, n in zip(lect, (W, H, W, H))]
    post = np.zeros((H, W), bool)
    post[lect_px[1]:lect_px[3], lect_px[0]:lect_px[2]] = True
    brown = np.array([120, 90, 50], np.uint8)
    os.makedirs(os.path.join(tmp, "b6"), exist_ok=True)
    vid6, vid7 = os.path.join(tmp, "b6", "close.ts"), os.path.join(tmp, "close7.ts")    # "close.ts": the name the clock is for
    walk = [picture([("red", x_at(i), 80, 110)]) for i in range(70)]
    write_video(vid6, [np.where(post[..., None], brown, f) for f in walk], fps)
    t6 = ev.probe(vid6)["video_start"] - 400.0
    to = lambda i: 90.0 if i < 30 else min(90.0 + 4 * (i - 30), 190.0) + 3 * np.sin(i / 5)
    stand = [shape(to(i), 80, 110) for i in range(100)]                 # here the speaker walks up and stands in front of it
    write_video(vid7, [np.where((post & ~m)[..., None], brown, picture([("red", to(i), 80, 110)])) for i, m in enumerate(stand)], fps)
    pieces = []
    for k, (s0, d0) in enumerate(((0.0, 1.0), (1.0, 1.0))):
        o = os.path.join(tmp, "piece%d" % k)
        ev.run_layer(vid6, o, d, d, event=event, start=s0, duration=d0, band=0.012, track_fps=10, window_at=[40, 0, 240, 180],
                     front=[("lectern", ev.corners(lect))], packed=True, brighten=3.0)
        pieces.append(o + ".json")
    whole = ev.join_layers(pieces, os.path.join(tmp, "whole"))
    gotw = list(ev.read_layer(os.path.join(tmp, "whole.webm")))
    good, worst = True, 0.0
    for i, (t, rgba) in enumerate(gotw):
        al = rgba[..., 3] > 127
        inside_ = al[lect_px[1]:lect_px[3], lect_px[0] - 40:lect_px[2] - 40]
        good &= not inside_.any() and abs(t - i / fps) < 2e-3
        tr_ = shape(x_at(i), 80, 110)[:, 40:280].copy()
        tr_[lect_px[1]:lect_px[3], lect_px[0] - 40:lect_px[2] - 40] = False
        worst = max(worst, (al ^ tr_).sum() / tr_.sum())
    check("layer in pieces with --crop, joined: every frame once, in place and in time, nothing where the lectern stands",
          good and len(gotw) == 60 == whole["frames"] == len(whole["box"]) and whole["crop"] == [40, 0, 240, 180] and worst < 0.06
          and [x["first"] for x in whole["parts"]] == [0, 30] and abs(whole["t0"] - t6) < 1e-3, f"worst {100 * worst:.1f} % of the figure; {len(gotw)} frames, "
          f"t0 {whole['t0']:.4f}, due {t6:.4f}; clear at the lectern and in time: {bool(good)}")
    hid = {i for r in whole["hidden"] for i in range(r["first"], r["last"] + 1)}
    over = [i for i in range(60) if lect_px[0] + 8 < x_at(i) < lect_px[2] - 8]
    away = [i for i in range(60) if x_at(i) < lect_px[0] - 30]
    check("layer: the JSON says when the lectern hides the legs", set(over) <= hid and not hid & set(away) and len(over) > 2
          and whole["hidden"][0]["by"] == "lectern", f"hidden in {len(hid)} frames, {whole['hidden'][0]['points']}")
    met = {i for r in whole["meets"] for i in range(r["first"], r["last"] + 1)}
    beside = [i for i in range(60) if (shape(x_at(i), 80, 110) & post).sum() > 300]
    free = [i for i in range(60) if not (ev.widen(shape(x_at(i), 80, 110), 8) & post).any() and i + 10 < min(beside)]
    check("layer: the JSON says where the lectern cuts the figure", set(beside) <= met and not met & set(free) and len(free) > 5
          and len(beside) > 10 and all(r["by"] == "lectern" and abs(r["y"][0] - 0.6) < 0.05 for r in whole["meets"]),
          f"{whole['meets']}, due {beside[0]} to {beside[-1]}")
    o = os.path.join(tmp, "speaker7")
    ev.run_layer(vid7, o, d, d, band=0.012, track_fps=10, window_at=[40, 0, 240, 180], front=[("lectern", ev.corners(lect))])
    with open(o + ".json") as f:
        meta7 = json.load(f)
    off = max(((rgba[..., 3] > 127) ^ stand[i][:, 40:280]).sum() / stand[i].sum() for i, (_, rgba) in enumerate(ev.read_layer(o + ".webm")))
    there = [i for i in range(100) if (stand[i] & post).sum() > 0.1 * post.sum()]
    b7 = meta7["before"]
    check("layer: a speaker in front of the lectern is left whole, and the JSON says so",
          off < 0.06 and len(b7) == 1 and b7[0]["of"] == "lectern" and b7[0]["first"] <= there[0] + 2 and b7[0]["last"] >= 98
          and b7[0]["first"] > 25 and whole["before"] == [] and not any(r["last"] > b7[0]["first"] for r in meta7["hidden"]),
          f"{100 * off:.1f} % off; {b7}, at the lectern from frame {there[0]}")

    def spill(rgb, prob, box):                                           # an outline that runs over what stands in front
        keep = prob.copy()
        x0, y0, x1, y1 = (int(v) for v in box)
        keep[y0 + 30:y1, x0:x1] = 1
        return keep
    o = os.path.join(tmp, "speaker9")
    ev.run_layer(vid6, o, d, d, band=0.012, track_fps=10, window_at=[40, 0, 240, 180], refine=spill,
                 front=[("lectern", ev.corners(lect))])
    with open(o + ".json") as f:
        meta9 = json.load(f)
    on = max((rgba[lect_px[1]:lect_px[3], lect_px[0] - 40:lect_px[2] - 40, 3] > 127).sum() for _, rgba in ev.read_layer(o + ".webm"))
    check("layer: an outline that spills onto a lectern in front of the speaker is cut back", on == 0 and meta9["before"] == [],
          f"at most {on} pixels on it; {meta9['before']}")
    o = os.path.join(tmp, "speaker8")
    ev.run_layer(vid7, o, d, d, duration=1.0, band=0.012, track_fps=10, packed=True, webm=False)
    with open(o + ".json") as f:
        meta8 = json.load(f)
    check("layer: without the WebM the packed copy and the JSON are there", meta8["video"] is None and meta8["packed"] == "speaker8.mp4"
          and not os.path.exists(o + ".webm") and len(list(ev.frames(o + ".mp4"))) == 30 == meta8["frames"])
    tri = ev.front_mask([("lid", ev.corners([0.25, 0.25, 0.75, 0.25, 0.25, 0.75]))], [20, 10, 60, 80], (100, 100))
    check("layer: a thing in front can have any outline", tri[20, 10] and tri[25, 20] and not tri[50, 40] and not tri[10, 10]
          and abs(tri.sum() - 1250) < 60, f"{tri.sum()} pixels, due 1250")
    try:
        ev.join_layers([pieces[1], pieces[0]], os.path.join(tmp, "wrong"))
        refused = False
    except SystemExit:
        refused = True
    check("join: pieces that do not follow each other are refused", refused)
    dark, lit = list(ev.frames(os.path.join(tmp, "whole.mp4")))[20][1], list(ev.frames(os.path.join(tmp, "whole_bright.mp4")))[20][1]
    m = dark[:, 240:, 0] > 250
    m[lect_px[1] - 6:] = False                                          # away from the edges
    m = ~ev.widen(~m, 4)
    v = dark[:, :240][m].mean(0) / 255
    x = 3.0 * v ** 2.2
    want = 255 * (x * (1 + x / 9) / (1 + x)) ** (1 / 2.2)
    check("layer: the brightened copy has the gain the JSON gives, and the same matte",
          whole["bright"]["gain"] == 3.0 and abs(lit[:, :240][m].mean(0) - want).max() < 5
          and abs(lit[:, 240:].astype(int) - dark[:, 240:]).mean() < 1, f"{(255 * v).round()} -> {lit[:, :240][m].mean(0).round()}, due {want.round()}")
    check("layer: the sides where the picture cuts the figure",
          ev.cut_sides([0.2, 0.3, 0.5, 1.0], 1920, 1080) == ("bottom",) and ev.cut_sides([0.0, 0.3, 1.0, 0.9], 1920, 1080) == ("left", "right")
          and ev.cut_sides(None, 10, 10) == () and whole["cut_off"] == [] and whole["cut_off_share"]["bottom"] == 0)

    # two speakers one after the other: the layer takes the one at the front in its own part
    pair = os.path.join(tmp, "pair.ts")
    write_video(pair, [picture([("blue", 100, 80, 100)] if i < 60 else [("red", 220, 80, 110)]) for i in range(120)], fps)
    tr = ev.run_track([pair], os.path.join(tmp, "pair.json"), Standin(), fps=10.0)
    first, second = os.path.join(tmp, "speaker10"), os.path.join(tmp, "speaker11")
    ev.run_layer(pair, first, Standin(), None, track=os.path.join(tmp, "pair.json"), start=0.2, duration=1.0, band=0.012)
    ev.run_layer(pair, second, Standin(), None, track=os.path.join(tmp, "pair.json"), start=2.5, duration=1.0, band=0.012)
    tint = [np.mean([rgba[..., :3][rgba[..., 3] > 200].mean(0) for _, rgba in ev.read_layer(o + ".webm")], 0) for o in (first, second)]
    check("layer with a track: the person cut out is the one at the front in that part of the recording",
          tr["speaker"] == "p2" and abs(tint[0] - COL["blue"]).max() < 30 and abs(tint[1] - COL["red"]).max() < 30,
          f"speaker of the whole {tr['speaker']}; colours {tint[0].round()} and {tint[1].round()}")

    # an outline that jumps for single frames while the speaker stands still
    rng = np.random.default_rng(5)
    calm = np.clip(BACK.astype(int) + rng.integers(-4, 5, (3, H, W, 1)), 0, 255).astype(np.uint8)
    base = np.zeros((H, W), np.float32)
    base[40:140, 100:200] = 1
    jump = base.copy()
    jump[60:100, 200:215] = 1
    hand = calm[1].copy()
    hand[60:100, 200:215] = (230, 200, 180)                             # or something really comes out there
    a = ev.steady_outline(jump, base, base, calm[1], calm[0], calm[2])
    b = ev.steady_outline(jump, base, base, hand, calm[0], calm[2])
    check("steady: an outline that jumps for one frame in a still picture is put back; where the picture changed it stays",
          (a == base).all() and (b[60:100, 200:215] == 1).all() and (b[:, :185] == base[:, :185]).all())
    still = os.path.join(tmp, "still.ts")
    write_video(still, [picture([("red", 160, 80, 110), ("green", 30, 165, 30)])] * 40, fps)
    plain, calmed, again = (os.path.join(tmp, n) for n in ("speaker6", "speaker7", "speaker8"))
    ev.run_layer(still, plain, Jumpy(), Standin(), band=0.012, track_fps=10)
    ev.run_layer(still, calmed, Jumpy(), Standin(), band=0.012, track_fps=10, steady=True)
    jumpy = Jumpy()                                                     # one detector, so the same frames jump
    runs = until_done(lambda bud: ev.run_layer(still, again, jumpy, Standin(), band=0.012, track_fps=10, steady=True,
                                               budget=bud, threads=1), 0.4)
    area = [[int((rgba[..., 3] > 127).sum()) for _, rgba in ev.read_layer(o + ".webm")] for o in (plain, calmed, again)]
    spread = [max(x) - min(x) for x in area]
    with open(calmed + ".json") as f:
        note = json.load(f)["outline"]
    check("layer: --steady takes out an outline that jumps for single frames; stopped and continued it gives the same",
          len(area[0]) == 40 and spread[0] > 300 and spread[1] < 40 and area[2] == area[1] and runs >= 1 and "steadied" in note,
          f"area changes by {spread[0]} px without, {spread[1]} px with it; {runs} stops")
    moving = os.path.join(tmp, "speaker9")
    ev.run_layer(vid, moving, d, d, duration=1.0, band=0.012, track_fps=10, steady=True)
    slip = max(abs(np.nonzero(rgba[..., 3] > 127)[1].mean() + cx9 - XX[shape(x_at(i), 80, 110)].mean())
               for cx9 in [json.load(open(moving + ".json"))["crop"][0]]
               for i, (_, rgba) in enumerate(ev.read_layer(moving + ".webm")))
    check("layer: with --steady a moving speaker is still where they were in each frame", slip < 1.5, f"worst {slip:.2f} px")


def test_real(cache):
    try:
        import torch  # noqa: F401
        import torchvision  # noqa: F401
    except ImportError:
        print("SKIP real detectors: PyTorch is not in this Python", flush=True)
        return
    pic = os.path.join(cache, "S69-31740~small.jpg")
    if not os.path.exists(pic):
        try:
            os.makedirs(cache, exist_ok=True)
            req = urllib.request.Request("https://images-assets.nasa.gov/image/S69-31740/S69-31740~small.jpg",
                                         headers={"User-Agent": "k3d-test"})
            with urllib.request.urlopen(req, timeout=30) as r, open(pic + ".part", "wb") as f:
                f.write(r.read())
            os.replace(pic + ".part", pic)
        except Exception as e:
            print(f"SKIP real detectors: no test picture ({e})", flush=True)
            return
    from PIL import Image
    rgb = np.asarray(Image.open(pic).convert("RGB"))
    try:
        dets = ev.TorchDetector("mask")(rgb)
        pose = ev.TorchDetector("pose")(rgb)
    except Exception as e:
        print(f"SKIP real detectors: cannot load them ({e})", flush=True)
        return
    people = [d for d in dets if d["label"] == "person" and d["score"] > 0.8]
    cx = sorted((d["box"][0] + d["box"][2]) / 2 / rgb.shape[1] for d in people)
    check("real detector: finds the three people in the picture, left, middle and right",
          len(people) == 3 and cx[0] < 0.35 < cx[1] < 0.65 < cx[2], f"{len(people)} people at {[round(x, 2) for x in cx]}")
    m, n = ev.people_mask(dets, rgb.shape[:2], 8)
    check("real detector: their mask covers the faces and not the corners of the picture",
          n >= 3 and m[110, 300] and m[190, 145] and m[190, 490] and not m[5, 5] and not m[5, 630] and 0.4 < m.mean() < 0.9,
          f"{m.mean():.2f} of the picture")
    strong = [d for d in pose if d["score"] > 0.8]
    ok = len(strong) == 3
    for d in strong:
        k = d["keypoints"]
        ok &= k.shape == (17, 3) and k[0, 2] > 0.5 and k[0, 1] < k[5, 1] and k[0, 1] < k[6, 1]    # nose above shoulders
        ok &= d["box"][0] <= k[0, 0] <= d["box"][2]
    check("real detector: body points for three people, nose above the shoulders", ok, f"{len(strong)} people")
    weights = os.environ.get("K3D_WEIGHTS") or os.path.expanduser("~/.cache/k3d")
    try:
        import sam2  # noqa: F401
        if not os.path.exists(os.path.join(weights, "sam2", os.path.basename(ev.Sam2Refiner.URL))):
            raise ImportError("its weights are not in " + weights)
    except ImportError as e:
        print(f"SKIP SAM 2 outline: {e}", flush=True)
        return
    mid = min(people, key=lambda d: abs((d["box"][0] + d["box"][2]) / 2 - rgb.shape[1] / 2))
    rough = mid["mask"].astype(np.float32) / 255
    sharp = ev.Sam2Refiner()(rgb, rough, mid["box"]) > 0.5
    both = (sharp & (rough > 0.5)).sum() / max(1, (sharp | (rough > 0.5)).sum())
    from scipy.ndimage import label
    check("SAM 2 outline: one piece, close to the detector's outline, face inside, corner outside",
          label(sharp)[1] == 1 and both > 0.8 and sharp[110, 300] and not sharp[5, 5], f"overlap {both:.2f}")


def main():
    tmp = tempfile.mkdtemp(prefix="evpeople-test-")
    t0 = time.time()
    try:
        test_widen()
        test_workers()
        test_mask_folder(tmp)
        test_mask_video(tmp)
        test_still(tmp)
        test_track(tmp)
        test_edge()
        test_layer(tmp)
        test_real(os.environ.get("K3D_TEST_CACHE", os.path.expanduser("~/.cache/k3d-test")))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"{'FAILED: ' + ', '.join(fails) if fails else 'all passed'}  ({time.time() - t0:.0f} s)")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
