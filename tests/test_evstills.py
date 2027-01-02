#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Test evstills.py on made-up stills and a made-up video. Takes under a minute.

The scene: one recording of 100 seconds whose clock reads 19:00:00 at its first frame,
with ten flashes in it (one of them falling across two frames), a change of lighting
and a page on a display that comes up too bright for one frame (as real displays do). Three bodies took stills:
  A  stamps hundredths of a second; its clock is 3 h 0 min 7.25 s ahead (another time zone);
     four stills with flash, three without, one of them saved twice, one on another day.
  B  stamps whole seconds; clock right; no flash.
  C  stamps whole seconds; clock 125 s behind; six stills with flash.
Checked: what the index holds and that a rerun reads only what is new; that the stills are
matched to the event across the clock offsets; that flashes are found and time the stills;
that an event whose only clip is kept in the photo tree is dated by it once its project names it;
that two cameras with different clocks are read on one; that stills showing a page of the slides
are timed by the slide timeline (this last part needs OpenCV and is skipped without it).
Needs numpy, Pillow, exiftool and ffmpeg.
"""
import datetime, json, os, random, shutil, subprocess, sys, tempfile

import numpy as np
from PIL import Image, ImageDraw

TOOL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "evstills.py")
FPS, FRAMES, W, H = 30, 3000, 160, 90
FLASH_A = [150, 421, 777, 1203]                 # frame numbers; the last one falls across two frames
FLASH_C = [307, 941, 1513, 1988, 2411, 2797]
START = datetime.datetime(2021, 3, 4, 19, 0, 0)
A_AHEAD, C_AHEAD = 3 * 3600 + 7.25, -125.0
fails = 0


def check(name, ok, detail=""):
    global fails
    fails += not ok
    print("PASS" if ok else "FAIL", name, "" if ok else str(detail)[:2000])


def run(*args, zone=None):
    p = subprocess.run([sys.executable, TOOL, *args], capture_output=True, text=True,
                       env=dict(os.environ, TZ=zone) if zone else None)
    if p.returncode:
        print(p.stdout, p.stderr)
    return p


def still(path, clock, sub, model, flash, serial=None, lens=None, turn=1, old=True, start=START, picture=None, quality=85):
    """A small JPEG as a camera would write it. clock: seconds after start on that camera's clock."""
    (picture or Image.new("RGB", (640, 426), (90, 120, 150))).save(path, "JPEG", quality=60 if picture is None else quality)
    t = start + datetime.timedelta(seconds=int(clock // 1))
    tags = ["-Make=TestCo", "-Model=" + model, "-DateTimeOriginal=" + t.strftime("%Y:%m:%d %H:%M:%S"),
            "-FNumber=4", "-ExposureTime=1/125", "-ISO=800", "-FocalLength=50", f"-Flash#={9 if flash else 16}",
            f"-Orientation#={turn}"]
    if sub:
        tags.append("-SubSecTimeOriginal=%02d" % round(clock % 1 * 100))
    if serial:
        tags.append("-SerialNumber=" + serial)
    if lens:
        tags.append("-LensModel=" + lens)
    subprocess.run(["exiftool", "-q", "-overwrite_original", *tags, path], check=True)
    if old:                                     # files the index may take as finished
        os.utime(path, (1.6e9, 1.6e9))


def video(path):
    rng = np.random.default_rng(1)
    yy, xx = np.mgrid[0:H, 0:W]
    scene = (60 + 60 * xx / W + 30 * yy / H).astype(np.float32)
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "gray", "-s", f"{W}x{H}",
                          "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
                          "-pix_fmt", "yuv420p", path], stdin=subprocess.PIPE)
    for n in range(FRAMES):
        f = scene + rng.normal(0, 2, scene.shape)
        x = (n * 2) % W
        f[30:60, x:x + 6] += 80                 # something moving
        if n >= 1700:
            f += 25                             # the lights go up and stay up
        if 600 <= n < 1100:
            f[5:55, 5:85] = 230 if n == 600 else 200   # a page on a display: too bright for one frame, stays, then goes
        if n in FLASH_A[:3] or n in FLASH_C:
            f[20:] += 70
        if n == FLASH_A[3]:
            f[45:] += 70
        if n == FLASH_A[3] + 1:
            f[:45] += 70
        p.stdin.write(np.clip(f, 0, 255).astype(np.uint8).tobytes())
    p.stdin.close()
    if p.wait():
        sys.exit("ffmpeg could not make the test video")
    os.utime(path, (1.6e9, 1.6e9))


def clip(path, when, model):
    """A 20 second clip as a camera would write it, stamped with its start on the camera's clock."""
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"testsrc=size={W}x{H}:rate={FPS}:duration=20",
                    "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p", path], check=True)
    subprocess.run(["exiftool", "-q", "-overwrite_original", "-Make=TestCo", "-Model=" + model,
                    "-DateTimeOriginal=" + when.strftime("%Y:%m:%d %H:%M:%S"), path], check=True)
    os.utime(path, (1.6e9, 1.6e9))


def page_image(path, k):
    """A made-up slide: a header that every page shares, and shapes of its own."""
    rng = np.random.default_rng(100 + k)
    im = Image.new("RGB", (640, 360), (250, 250, 245))
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, 640, 40], fill=(20, 40, 120))
    d.ellipse([590, 5, 630, 35], fill=(240, 200, 40))
    for _ in range(60):
        x, y, w, h = int(rng.integers(10, 600)), int(rng.integers(50, 330)), int(rng.integers(6, 60)), int(rng.integers(4, 24))
        (d.rectangle if rng.random() < 0.7 else d.ellipse)([x, y, x + w, y + h], fill=tuple(int(v) for v in rng.integers(0, 200, 3)))
    im.save(path)


def photo_of(page, quad, size=(1800, 1200)):
    """A photograph of a cluttered room with the page on a display whose corners are quad
    (top-left, top-right, bottom-right, bottom-left). page None: the display is off."""
    rng = np.random.default_rng(7)
    room = Image.fromarray(rng.integers(60, 110, (size[1] // 8, size[0] // 8, 3), dtype=np.uint8)).resize(size, Image.BICUBIC)
    if page is None:
        return room
    src = Image.open(page).convert("RGB")
    w, h = src.size
    rows, rhs = [], []                          # the numbers that take a point of the photograph to its point on the page
    for (x, y), (u, v) in zip(quad, [(0, 0), (w, 0), (w, h), (0, h)]):
        rows += [[x, y, 1, 0, 0, 0, -u * x, -u * y], [0, 0, 0, x, y, 1, -v * x, -v * y]]
        rhs += [u, v]
    co = list(np.linalg.solve(np.array(rows, float), np.array(rhs, float)))
    mask = Image.new("L", src.size, 255).transform(size, Image.PERSPECTIVE, co, Image.NEAREST)
    room.paste(src.transform(size, Image.PERSPECTIVE, co, Image.BICUBIC), (0, 0), mask)
    return room


def main():
    for prog in ("exiftool", "ffmpeg", "ffprobe"):
        if not shutil.which(prog):
            sys.exit(prog + " is needed for this test")
    tmp = tempfile.mkdtemp(prefix="evstills_test_")
    photos, events, out = (os.path.join(tmp, d) for d in ("photos", "events", "out"))
    ev_dir = os.path.join(events, "Club", "2021-03-04")
    for d in (os.path.join(photos, "2021"), os.path.join(photos, "work"), ev_dir, os.path.join(tmp, "tl")):
        os.makedirs(d)
    rec = os.path.join(ev_dir, "2021-03-04 19-00-00.mp4")      # its name is the only clock it has
    video(rec)
    a = lambda name, t, flash: still(os.path.join(photos, "2021", name), t + A_AHEAD, True, "TestCo Alpha 7", flash,
                                     "00991234", "TL 24-70mm f/2.8", turn=6 if name == "A_0002.JPG" else 1)
    for k, n in enumerate(FLASH_A):
        a(f"A_000{k + 1}.JPG", n / FPS, True)
    a("A_0005.JPG", 20.5, False)
    a("A_0006.JPG", 33.33, False)
    a("A_0007.JPG", -600 + 0.4, False)                         # ten minutes before the recording
    a("A_0008.JPG", 2 * 86400 + 30, False)                     # two days later: not this event
    shutil.copy2(os.path.join(photos, "2021", "A_0005.JPG"), os.path.join(photos, "work", "a_0005.jpg"))
    b = lambda name, t, old=True: still(os.path.join(photos, "2021", name), t, False, "TestCo Pocket", False, old=old)
    b("B_0001.JPG", 10.7)
    b("B_0002.JPG", 45.2)
    b("B_0003.JPG", 30.0, old=False)                           # just written: may still be growing
    for k, n in enumerate(FLASH_C):
        still(os.path.join(photos, "2021", f"C_000{k + 1}.JPG"), n / FPS + C_AHEAD, False, "TestCo Gamma", True, "5550001")
    with open(os.path.join(tmp, "tl", "Club__2021-03-04.json"), "w") as f:
        json.dump({"cameras": [{"file": rec, "sync": {"ok": True, "rate": 1.0, "offset": 100.0}}]}, f)
    os.makedirs(os.path.join(photos, "2021", "k3d"))            # this project's own results: no photographs of the event
    shutil.copy(os.path.join(photos, "2021", "A_0001.JPG"), os.path.join(photos, "2021", "k3d", "A_0001.JPG"))
    index = os.path.join(out, "index.jsonl")
    common = ["--index", index, "--events", events, "-o", out, "--timelines", os.path.join(tmp, "tl")]
    ev_json = os.path.join(out, "Club__2021-03-04.json")

    # 1. the index
    check("index runs", run("index", photos, events, "--index", index).returncode == 0)
    idx = {os.path.basename(json.loads(l)["path"]): json.loads(l) for l in open(index)}
    check("index: a folder named k3d is left alone", len(idx) == 19 and not any("/k3d/" in r["path"] for r in idx.values()), str(len(idx)))
    r = idx.get("A_0002.JPG", {})
    want = dict(kind="still", body="TestCo Alpha 7 #1234", lens="TL 24-70mm f/2.8", focal_mm=50.0, fnumber=4.0,
                exposure_s=0.008, iso=800.0, width=640.0, height=426.0, orientation=6.0, flash=True, subsec=True,
                time="2021-03-04T22:00:21.28", basis="camera")
    bad = {k: (r.get(k), v) for k, v in want.items() if r.get(k) != v}
    check("index: body, lens, focal length, aperture, exposure, ISO, size, orientation, flash, time", not bad, str(bad or ""))
    r = idx.get("B_0001.JPG", {})
    check("index: whole-second stamp, no serial, no lens, no flash",
          r.get("time") == "2021-03-04T19:00:10" and r.get("subsec") is False and r.get("body") == "TestCo Pocket"
          and "lens" not in r and r.get("flash") is False, str(r))
    r = idx.get(os.path.basename(rec), {})
    check("index: clip with its length, first timestamp and a time from its name",
          r.get("kind") == "clip" and abs(r.get("duration_s", 0) - FRAMES / FPS) < 0.1 and r.get("video_start") == 0
          and r.get("time") == "2021-03-04T19:00:00" and r.get("basis") == "name", str(r))
    runs = lambda: [json.loads(l) for l in open(index + ".runs")]
    check("index: first run read everything", [r["read_now"] for r in runs()] == [18, 1] and runs()[0]["not_settled"] == 1,
          str(runs()))
    run("index", photos, events, "--index", index)
    check("index: rerun reads only the file that was still fresh", [r["read_now"] for r in runs()[2:]] == [1, 0], str(runs()[2:]))
    os.utime(os.path.join(photos, "2021", "B_0003.JPG"), (1.6e9, 1.6e9))
    still(os.path.join(photos, "2021", "B_0004.JPG"), 86400 * 30, False, "TestCo Pocket", False)
    run("index", photos, events, "--index", index)
    check("index: a new file and a settled file are read, nothing else", [r["read_now"] for r in runs()[4:]] == [2, 0],
          str(runs()[4:]))
    check("index: one line per file", len(open(index).readlines()) == 20)
    run("index", photos, "--index", index, "--part", "work")
    check("index: reading one top folder leaves the rest alone",
          len(open(index).readlines()) == 20 and runs()[-1]["read_now"] == 0 and runs()[-1]["files"] == 19, str(runs()[-1]))
    both = os.path.join(out, "both.jsonl")      # two runs at once on one index must not lose each other's lines
    ps = [subprocess.Popen([sys.executable, TOOL, "index", t, "--index", both], stdout=subprocess.DEVNULL)
          for t in (photos, events)]
    check("index: two runs at once keep every line", [p.wait() for p in ps] == [0, 0]
          and sorted(json.loads(l)["path"] for l in open(both)) == sorted(json.loads(l)["path"] for l in open(index)))

    # 2. event match across the clock offsets, before any flash is known
    check("match runs", run("match", *common).returncode == 0)
    ev = json.load(open(ev_json))
    names = sorted(os.path.basename(s["file"]) for s in ev["stills"])
    check("match: the event's stills and no others",
          names == sorted([f"A_000{k}.JPG" for k in range(1, 8)] + [f"B_000{k}.JPG" for k in (1, 2, 3)]
                          + [f"C_000{k}.JPG" for k in range(1, 7)]), str(names))
    bod = {b["body"]: b for b in ev["bodies"]}
    A, B, C = (bod.get(k, {}) for k in ("TestCo Alpha 7 #1234", "TestCo Pocket", "TestCo Gamma #0001"))
    check("match: body A's clock found three hours ahead", A.get("clock_offset_s") == 10800 and A.get("how", "").startswith("hour step"),
          str(A))
    check("match: bodies B and C taken as they are", B.get("clock_offset_s") == 0 and C.get("clock_offset_s") == 0, str((B, C)))
    check("match: lenses counted", A.get("lenses") == {"TL 24-70mm f/2.8": 7} and B.get("lenses") == {"not recorded": 3}, str(A))
    st = {os.path.basename(s["file"]): s for s in ev["stills"]}
    s = st.get("A_0005.JPG", {})
    check("match: a copy of the same exposure is listed once", len(s.get("copies", [])) == 1, str(s.get("copies")))
    truth = {f"A_000{k + 1}.JPG": n / FPS for k, n in enumerate(FLASH_A)} | {"A_0005.JPG": 20.5, "A_0006.JPG": 33.33,
             "A_0007.JPG": -599.6, "B_0001.JPG": 10.7, "B_0002.JPG": 45.2, "B_0003.JPG": 30.0} \
        | {f"C_000{k + 1}.JPG": n / FPS for k, n in enumerate(FLASH_C)}
    honest = all(abs(st[n]["at"]["t_file"] - t) <= st[n]["pm_s"] for n, t in truth.items())
    check("match: every moment is inside its own plus-or-minus", honest and all(st[n]["pm_s"] >= 600 for n in truth),
          str({n: (st[n]["at"]["t_file"], st[n]["pm_s"]) for n in truth}))
    check("match: table written", "| Club/2021-03-04 | 2021-03-04 |" in open(os.path.join(out, "events.md")).read())

    # 3. flashes
    p = run("flash", rec, "--only", "Club/2021-03-04", *common)
    check("flash runs", p.returncode == 0)
    fl = json.load(open(os.path.join(out, "Club__2021-03-04.flashes.json")))["videos"][0]["flashes"]
    want = sorted(n / FPS for n in FLASH_A + FLASH_C)
    got = [f["t"] for f in fl]
    check("flash: ten flashes found, each within a frame, nothing else",
          len(got) == len(want) and all(abs(g - w) <= 1 / FPS + 1e-3 for g, w in zip(got, want)), str(got))
    check("flash: the flash across two frames is one flash", [f["frames"] for f in fl if abs(f["t"] - FLASH_A[3] / FPS) < 0.1] == [2])
    ev = json.load(open(ev_json))
    bod = {b["body"]: b for b in ev["bodies"]}
    A, B, C = (bod.get(k, {}) for k in ("TestCo Alpha 7 #1234", "TestCo Pocket", "TestCo Gamma #0001"))
    check("flash: body A's clock measured", A.get("how", "").startswith("flash") and abs(A.get("clock_offset_s", 0) - A_AHEAD) <= 0.05,
          str(A))
    check("flash: body C's clock measured (whole-second stamps)",
          C.get("how", "").startswith("flash") and abs(C.get("clock_offset_s", 0) - C_AHEAD) <= 0.6, str(C))
    check("flash: body B left as it was", B.get("how", "").startswith("hour step") and B.get("offset_pm_s") >= 600, str(B))
    st = {os.path.basename(s["file"]): s for s in ev["stills"]}
    fs = [f"A_000{k}.JPG" for k in range(1, 5)] + [f"C_000{k}.JPG" for k in range(1, 7)]
    check("flash: stills with flash timed to one frame",
          all(abs(st[n]["at"]["t_file"] - truth[n]) <= 1 / FPS + 1e-3 and st[n]["pm_s"] <= 0.04
              and "flash seen in the video for one frame" in st[n]["evidence"] for n in fs),
          str({n: (st[n]["at"]["t_file"], st[n]["pm_s"]) for n in fs}))
    rest = ["A_0005.JPG", "A_0006.JPG", "A_0007.JPG"]
    check("flash: body A's other stills within a tenth of a second",
          all(abs(st[n]["at"]["t_file"] - truth[n]) <= 0.1 and st[n]["pm_s"] <= 0.6 for n in rest),
          str({n: (st[n]["at"]["t_file"], st[n]["pm_s"]) for n in rest}))
    check("flash: a still taken before the recording says so", st["A_0007.JPG"]["at"]["during"] is False
          and st["A_0005.JPG"]["at"]["during"] is True)
    check("flash: event time from the timeline", abs(st["A_0005.JPG"].get("t_event", 0) - 120.5) <= 0.1, str(st["A_0005.JPG"]))
    check("flash: body B still honest", all(abs(st[n]["at"]["t_file"] - truth[n]) <= st[n]["pm_s"] for n in truth if n[0] == "B"))
    p = run("flash", rec, "--only", "Club/2021-03-04", *common)
    check("flash: a rerun does not read the video again", "read earlier" in p.stdout, p.stdout[:200])

    # 4. an event whose recordings are kept in the photo tree: its editing project names them
    may = datetime.datetime(2021, 5, 6, 19, 0, 0)
    os.makedirs(os.path.join(events, "Club", "2021-05"))
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "anullsrc=r=8000:cl=mono", "-t", "1",
                    os.path.join(events, "Club", "2021-05", "notes.wav")], check=True)
    mov = os.path.join(photos, "2021", "MOV_0001.mp4")
    clip(mov, may, "TestCo Delta")
    d_at = {"D_0001.JPG": 5.0, "D_0002.JPG": 12.0}
    for n, t in d_at.items():
        still(os.path.join(photos, "2021", n), t, False, "TestCo Delta", False, start=may)
    ses = os.path.join(tmp, "sessions.json")
    with open(ses, "w") as f:
        json.dump({"projects": [{"event": "Club/2021-05", "sources": [
            {"file": "/old/place/MOV_0001.mp4", "kind": "video", "state": "moved", "now": mov}]},
            {"event": "Club/2021-03-04", "sources": [{"file": rec, "kind": "video", "state": "present", "now": rec}]}]}, f)
    run("index", photos, events, "--index", index)
    run("match", *common, "--only", "Club/2021-05")
    ev = json.load(open(os.path.join(out, "Club__2021-05.json")))
    check("sessions: without the project, an event with no recordings of its own gets no stills",
          ev["sittings"] == [] and ev["stills"] == [], str((ev["sittings"], ev["stills"])))
    run("match", *common, "--only", "Club/2021-05", "--sessions", ses)
    ev = json.load(open(os.path.join(out, "Club__2021-05.json")))
    st = {os.path.basename(s["file"]): s for s in ev["stills"]}
    b = (ev["bodies"] or [{}])[0]
    check("sessions: the clip that the project uses dates the event",
          len(ev["sittings"]) == 1 and ev["sittings"][0]["start"] == "2021-05-06T19:00:00" and ev["clips"] == []
          and [r["files"] for r in ev["recordings"]] == [["MOV_0001.mp4"]], str((ev["sittings"], ev["recordings"], ev["clips"])))
    check("sessions: the same body's stills are timed against that clip",
          sorted(st) == sorted(d_at) and b.get("how", "").startswith("same camera")
          and all(st[n]["at"]["recording"] == "MOV_0001.mp4" and abs(st[n]["at"]["t_file"] - t) <= st[n]["pm_s"] <= 3
                  for n, t in d_at.items()), str((b, st)))

    p = run("flash", rec, "--only", "Club/2021-03-04", *common, "--sessions", ses)
    check("sessions: a recording that a project names inside the event folder is still one recording",
          "read earlier" in p.stdout and "more than one" not in p.stdout, p.stdout[:300])

    # 5. two cameras whose clocks are 25 minutes apart, put on one timeline by their sound
    june = datetime.datetime(2021, 6, 7, 20, 0, 0)
    ev_dir = os.path.join(events, "Club", "2021-06-07")
    os.makedirs(ev_dir)
    e_clip, f_clip = os.path.join(ev_dir, "E_0001.mp4"), os.path.join(ev_dir, "F_0001.mp4")
    clip(e_clip, june, "TestCo Echo")                                      # runs 0 to 20 s of the event
    clip(f_clip, june + datetime.timedelta(seconds=1510), "TestCo Foxtrot")   # runs 10 to 30 s; its clock is 1500 s ahead
    with open(os.path.join(tmp, "tl", "Club__2021-06-07.json"), "w") as f:
        json.dump({"cameras": [{"file": e_clip, "sync": {"ok": True, "rate": 1.0, "offset": 0.0}},
                               {"file": f_clip, "sync": {"ok": True, "rate": 1.0, "offset": 10.0}}]}, f)
    h_at = {"H_0001.JPG": 15.0, "H_0002.JPG": 25.0}                       # event time; body H's clock agrees with camera E
    for n, t in h_at.items():
        still(os.path.join(photos, "2021", n), t, False, "TestCo Hotel", False, start=june)
    run("index", photos, events, "--index", index)
    run("match", *common, "--only", "Club/2021-06-07")
    ev = json.load(open(os.path.join(out, "Club__2021-06-07.json")))
    ahead = {r["files"][0]: r["clock_ahead_s"] for r in ev["recordings"]}
    check("timeline: the recording cameras' clocks are compared", ev.get("reference_clock") == "E_0001.mp4"
          and ahead == {"E_0001.mp4": 0.0, "F_0001.mp4": 1500.0}, str((ev.get("reference_clock"), ahead)))
    st = {os.path.basename(s["file"]): s for s in ev["stills"]}
    got = {n: (st[n]["at"]["recording"], st[n]["at"]["during"], st[n].get("t_event")) for n in h_at if n in st}
    check("timeline: a still is put on the recording that was running, whatever that camera's clock says",
          got == {"H_0001.JPG": ("E_0001.mp4", True, 15.5), "H_0002.JPG": ("F_0001.mp4", True, 25.5)}, str(got))

    # a camera that starts a new file now and then: flashes seen in its first file time the stills of its second
    july = datetime.datetime(2021, 7, 15, 20, 0, 0)
    ev_dir = os.path.join(events, "Club", "2021-07-15")
    os.makedirs(ev_dir)
    for n, t, model in (("L_0001.mp4", 0, "TestCo Lima"), ("L_0002.mp4", 600, "TestCo Lima"), ("M_0001.mp4", 1200, "TestCo Mike")):
        clip(os.path.join(ev_dir, n), july + datetime.timedelta(seconds=t), model)
    seen = [0.72, 2.31, 5.54, 7.13, 9.38, 12.67, 16.12, 18.85]
    for k, t in enumerate(seen + [608.25, 1210.25]):                         # body N is 125 s behind camera L
        still(os.path.join(photos, "2021", f"N_{k + 1:04d}.JPG"), t - 125, True, "TestCo November", k < len(seen), start=july)
    with open(os.path.join(out, "Club__2021-07-15.flashes.json"), "w") as f:
        json.dump({"version": 1, "event": "Club/2021-07-15", "videos": [
            {"video": os.path.join(ev_dir, "L_0001.mp4"), "recording": "Club/2021-07-15/L_0001.mp4", "frame_s": 1 / FPS,
             "frames": 20 * FPS, "first": 0.0, "flashes": [{"t": t, "frames": 1, "lit": 0.9, "rise": 60} for t in seen]}]}, f)
    run("index", photos, events, "--index", index)
    run("match", *common, "--only", "Club/2021-07-15")
    ev = json.load(open(os.path.join(out, "Club__2021-07-15.json")))
    st = {os.path.basename(s["file"]): s for s in ev["stills"]}
    at = st.get("N_0009.JPG", {}).get("at", {})
    check("flash: a still of the same camera's next file is put on that file, a little less surely",
          at.get("recording") == "L_0002.mp4" and at.get("during") is True and abs(at["t_file"] - 8.25) <= 0.1
          and 2 <= st["N_0009.JPG"]["pm_s"] <= 3, str((ev["bodies"], st.get("N_0009.JPG"))))
    at = st.get("N_0010.JPG", {}).get("at", {})
    check("flash: another camera's file, whose clock nobody measured, is not claimed",
          at.get("recording", "")[:2] == "L_" and at.get("during") is False, str(st.get("N_0010.JPG")))

    # a folder dated 05-03-21: the recordings say that it is the fifth of March 2021, not the 21st of March 2005
    ev_dir = os.path.join(events, "Club", "Talk-05-03-21")
    os.makedirs(ev_dir)
    day = datetime.datetime(2021, 3, 5, 20, 0, 0)
    clip(os.path.join(ev_dir, "P_0001.mp4"), day, "TestCo Papa")
    still(os.path.join(photos, "2021", "Q_0001.JPG"), 7, False, "TestCo Quebec", False, start=day)
    run("index", photos, events, "--index", index)
    run("match", *common, "--only", "Club/Talk-05-03-21")
    ev = json.load(open(os.path.join(out, "Club__Talk-05-03-21.json")))
    check("a folder date with a two-digit year is read the way that the recordings fit",
          ev["folder_date"][0] == "2021-03-05" and [os.path.basename(s["file"]) for s in ev["stills"]] == ["Q_0001.JPG"]
          and "day-month-year" in " ".join(ev["notes"]), str({k: ev[k] for k in ("folder_date", "sittings", "notes")}))

    # 8. flash pairing refuses what real recordings showed to be chance (made-up times)
    sys.path.insert(0, os.path.dirname(TOOL))
    import evstills
    fl = [30, 35, 60, 63, 90, 110, 114, 260, 263, 267, 318, 320, 322, 325, 348, 352, 357, 406, 414, 418, 430, 432, 438,
          446, 459, 463, 468, 470]                                  # other people's flashes in 500 s of video
    mine = [60.02, 90.01, 150, 200, 263.03, 300, 318.02, 380, 432.04]      # nine flash stills; five happen to fit
    est = [(t - 1000, True) for t in mine]
    check("flash: five chance pairs are not an answer when four more stills of that stretch have no flash",
          evstills.pair_flashes(est, fl, search=3000) is not None
          and evstills.pair_flashes(est, fl, search=3000, looked=[(0, 500)]) is None)
    three = [(0.0, True), (10.0, True), (25.0, True)]
    check("flash: three pairs are not an answer when another correction pairs two of them",
          evstills.pair_flashes(three, [100, 110, 125, 300], looked=[(0, 400)]) is not None
          and evstills.pair_flashes(three, [100, 110, 125, 300, 310], looked=[(0, 400)]) is None)

    rnd = random.Random(5)                                  # a long video with 26 flashes; 14 flash stills, 8 of them seen in it
    mine = sorted(rnd.uniform(1400, 2200) for _ in range(14))
    fl = sorted([t + rnd.uniform(-0.3, 0.3) for t in mine[::2] + mine[1:2]] + [rnd.uniform(0, 2230) for _ in range(18)])
    est = [(float(int(t)) + 0.5 - 553.3, False) for t in mine]
    got = evstills.pair_flashes(est, fl, search=6000, looked=[(0, 2234)])
    check("flash: eight pairs of fourteen are an answer when chance is less than one in a million",
          got is not None and abs(got[0] - 553.3) < 0.7 and len(got[2]) >= 8 and got[4] < 1e-6)
    wrong = 0
    for _ in range(200):                                    # the same stills at moments that have nothing to do with the flashes
        est = sorted((float(int(rnd.uniform(800, 1700))) + 0.5, False) for _ in range(14))
        wrong += evstills.pair_flashes(est, fl, search=6000, looked=[(0, 2234)]) is not None
    check(f"flash: stills taken at other moments are not paired ({wrong} of 200 tries)", wrong == 0)

    # 7. which folder is an event; and an event with no timed recording
    wav = lambda path: subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "anullsrc=r=8000:cl=mono", "-t", "1",
                                       path], check=True)
    for d in (os.path.join(events, "Fair", "extra 2021-08-11"), os.path.join(events, "Studio", "Keep"),
              os.path.join(events, "Club", "2021-09-09")):
        os.makedirs(d)
    clip(os.path.join(events, "Fair", "G_0001.mp4"), datetime.datetime(2021, 8, 10, 15, 0, 0), "TestCo Golf")
    clip(os.path.join(events, "Fair", "G_0002.mp4"), datetime.datetime(2021, 8, 10, 15, 10, 0), "TestCo Golf")
    clip(os.path.join(events, "Fair", "H_0001.mp4"), datetime.datetime(2009, 1, 1, 0, 5, 0), "TestCo Hotel")    # a clock never set
    wav(os.path.join(events, "Fair", "extra 2021-08-11", "room.wav"))
    clip(os.path.join(events, "Studio", "Keep", "K_0001.mp4"), datetime.datetime(2021, 8, 20, 15, 0, 0), "TestCo Kilo")
    wav(os.path.join(events, "Club", "2021-09-09", "room.wav"))
    sept = datetime.datetime(2021, 9, 9, 0, 0, 0)
    for k, t in enumerate([10 * 3600] + [-4 * 3600 + 600 * j for j in range(12)]):     # one on the day, twelve the evening before
        still(os.path.join(photos, "2021", f"S_{k:04d}.JPG"), t, False, "TestCo Sierra", False, start=sept)
    aug = datetime.datetime(2021, 8, 10, 0, 0, 0)          # stills kept in an event folder: one of the hour, two stamped 200 days on
    still(os.path.join(events, "Fair", "W_0001.JPG"), 15 * 3600 + 300, False, "TestCo Whisky", False, start=aug)
    still(os.path.join(events, "Fair", "W_0002.JPG"), 200 * 86400, False, "TestCo Whisky", False, start=aug)
    still(os.path.join(events, "Fair", "X_0001.JPG"), 200 * 86400, False, "TestCo Xray", False, start=aug)
    os.makedirs(os.path.join(events, "Club", "2021-10-10"))     # a meeting held online: its recording is stamped in UTC
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"testsrc=size={W}x{H}:rate={FPS}:duration=20",
                    "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-metadata",
                    "creation_time=2021-10-10T18:00:00Z", os.path.join(events, "Club", "2021-10-10", "meeting.mp4")], check=True)
    os.utime(os.path.join(events, "Club", "2021-10-10", "meeting.mp4"), (1.6e9, 1.6e9))
    still(os.path.join(photos, "2021", "U_0001.JPG"), 10 * 3600 + 10, False, "TestCo Uniform", False,
          start=datetime.datetime(2021, 10, 10, 0, 0, 0))               # 10:00:10 where the meeting was watched, 8 h west
    ses2, out2 = os.path.join(tmp, "sessions2.json"), os.path.join(tmp, "out2")
    with open(ses2, "w") as f:
        json.dump({"events": [{"event": "Studio"}], "projects": []}, f)
    run("index", photos, events, "--index", index)
    run("match", "--index", index, "--events", events, "-o", out2, "--sessions", ses2, zone="XST8")
    names = sorted(os.listdir(out2))
    ev = json.load(open(os.path.join(out2, "Club__2021-10-10.json"))) if "Club__2021-10-10.json" in names else {"stills": [], "sittings": [{}]}
    got = [(os.path.basename(s["file"]), s["at"]["recording"], s["at"]["during"], s["at"]["t_file"]) for s in ev["stills"]]
    check("events: a recording stamped in UTC is read in the local time zone, and a still of that hour is found",
          ev["sittings"][0].get("start") == "2021-10-10T10:00:00" and got == [("U_0001.JPG", "meeting.mp4", True, 10.5)]
          and any("UTC" in n for n in ev.get("notes", [])), str((ev["sittings"], got)))
    check("events: a top folder that holds recordings is one event, and so is one that the projects name",
          "Fair.json" in names and "Studio.json" in names and not any(n.startswith(("Fair__", "Studio__")) for n in names), str(names))
    ev = json.load(open(os.path.join(out2, "Fair.json"))) if "Fair.json" in names else {"stills": [], "bodies": []}
    got = {os.path.basename(s["file"]): ("time" in s, "at" in s, any("not used" in e for e in s["evidence"])) for s in ev["stills"]}
    how = {b["body"]: (b["how"].split(":")[0], b["offset_pm_s"] is None, "1 of the 1 " in b["how"]) for b in ev["bodies"]}
    check("events: a still kept in the event folder but stamped months away is listed without a moment",
          got == {"W_0001.JPG": (True, True, False), "W_0002.JPG": (False, False, True), "X_0001.JPG": (False, False, True)}
          and how == {"TestCo Whisky": ("hour step", False, True), "TestCo Xray": ("folder only", True, False)}, str((got, how)))
    check("events: in a folder without a date, a recording stamped years from the rest does not make a second sitting",
          [s["start"] for s in ev.get("sittings", [])] == ["2021-08-10T15:00:00"] and any("2009-01-01" in n for n in ev.get("notes", [])),
          str((ev.get("sittings"), ev.get("notes"))))
    ev = json.load(open(os.path.join(out2, "Club__2021-09-09.json"))) if "Club__2021-09-09.json" in names else {"stills": [], "bodies": []}
    b = (ev["bodies"] or [{}])[0]
    check("events: with no timed recording the event is its day, and no clock is moved to fill that day",
          [os.path.basename(s["file"]) for s in ev["stills"]] == ["S_0000.JPG"] and b.get("how", "").startswith("day:")
          and b.get("clock_offset_s") == 0, str((b, [s["file"] for s in ev["stills"]])))

    # 6. the page on the display. Body P's clock is 400 s behind; four of its five stills show a page.
    try:
        import cv2  # noqa: F401
    except ImportError:
        cv2 = None
        print("SKIP page: this Python has no OpenCV; run the test with one that has it to check that part")
    if cv2:
        july = datetime.datetime(2021, 7, 8, 20, 0, 0)
        ev_dir, deck = os.path.join(events, "Club", "2021-07-08"), os.path.join(tmp, "deck")
        os.makedirs(ev_dir), os.makedirs(deck)
        cams = []                                   # one camera, six short clips through the evening, all on the timeline
        for n, at in enumerate((0, 2120, 2290, 2395, 2490, 2690), 1):
            talk = os.path.join(ev_dir, f"T_{n:04d}.mp4")
            clip(talk, july + datetime.timedelta(seconds=at), "TestCo Tango")
            cams.append({"file": talk, "sync": {"ok": True, "rate": 1.0, "offset": float(at)}})
        with open(os.path.join(tmp, "tl", "Club__2021-07-08.json"), "w") as f:
            json.dump({"cameras": cams}, f)
        for k in range(1, 6):
            page_image(os.path.join(deck, f"page{k}.png"), k)
        # page 2 comes back. The stills are further from both ends of the slide timeline than a clock set by hand can be out.
        up = [(1, 0, 2500), (2, 2500, 2560), (3, 2560, 2800), (4, 2800, 2810), (2, 2810, 3000), (5, 3000, 5000)]
        slides = os.path.join(tmp, "slides.json")
        with open(slides, "w") as f:
            json.dump({"time": "event", "deck": {"folder": deck}, "timeline": [
                {"page": k, "image": f"page{k}.png", "image_path": os.path.join(deck, f"page{k}.png"), "kind": "deck",
                 "start": s, "end": e} for k, s, e in up]}, f)
        quad = [(700, 300), (1250, 330), (1240, 640), (690, 620)]
        behind = 400.0
        p_at = {"P_0001.JPG": (2530.0, 2), "P_0002.JPG": (2700.0, 3), "P_0003.JPG": (2805.0, 4), "P_0004.JPG": (3100.0, 5),
                "P_0005.JPG": (2900.0, None)}                      # event time, page shown
        # another body, its clock right, photographs the first page 100 s BEFORE the recording starts
        still(os.path.join(photos, "2021", "Q_0001.JPG"), -100.0, False, "TestCo Quebec", False, start=july,
              picture=photo_of(os.path.join(deck, "page1.png"), quad))
        for n, (t, k) in p_at.items():
            still(os.path.join(photos, "2021", n), t - behind, False, "TestCo Papa", False, start=july,
                  picture=photo_of(os.path.join(deck, f"page{k}.png") if k else None, quad))
        # the fourth exposure also exists as a raw file, which no picture reader opens (here: a bigger file with
        # another picture in it); the page must be found through the JPEG copy
        raw = os.path.join(photos, "2021", "P_0004.tmp.jpg")
        still(raw, 3100.0 - behind, False, "TestCo Papa", False, start=july, picture=photo_of(None, quad), quality=99)
        os.rename(raw, os.path.join(photos, "2021", "P_0004.CR2"))
        p_at["P_0004.CR2"] = p_at.pop("P_0004.JPG")
        run("index", photos, events, "--index", index)
        p = run("page", *common, "--only", "Club/2021-07-08", "--slides", slides)
        check("page runs", p.returncode == 0, p.stderr[-300:])
        found = json.load(open(os.path.join(out, "Club__2021-07-08.pages.json")))["stills"]
        got = {os.path.basename(k): [os.path.basename(x) for x in v["pages"]] for k, v in found.items()}
        check("page: the right page is found in each still, and none where the display is off",
              got == dict({n: ([f"page{k}.png"] if k else []) for n, (t, k) in p_at.items()}, **{"Q_0001.JPG": ["page1.png"]}),
              str(found))
        ev = json.load(open(os.path.join(out, "Club__2021-07-08.json")))
        b = next((b for b in ev["bodies"] if b["body"] == "TestCo Papa"), {})
        check("page: the slide timeline holds the body's clock", "page:" in b.get("how", "")
              and abs(b.get("clock_offset_s", 0) + behind) <= 6 and b.get("offset_pm_s", 99) <= 6, str(b))
        st = {os.path.basename(s["file"]): s for s in ev["stills"]}
        times = {n: (st[n].get("t_event"), st[n]["pm_s"]) for n in p_at if n in st}
        check("page: a raw still is looked at through its JPEG copy",
              os.path.basename(found.get(os.path.join(photos, "2021", "P_0004.CR2"), {}).get("looked_at") or "") == "P_0004.JPG", str(found))
        check("page: every still is inside its own plus-or-minus, also the one that shows no page",
              len(times) == 5 and all(abs(times[n][0] - t) <= times[n][1] <= 7 for n, (t, k) in p_at.items()), str(times))
        s = st.get("P_0003.JPG", {})
        check("page: a still of a page that was up for ten seconds is timed to those ten seconds",
              abs(s.get("t_event", 0) - 2805) <= 0.01 and s.get("pm_s", 99) <= 5.01
              and any(e.startswith("page on the display") for e in s.get("evidence", [])), str(s))
        s = st.get("Q_0001.JPG", {})
        check("page: a page seen before the slide timeline starts does not pull the still into it",
              abs(s.get("t_event", 9e9) + 99.5) <= s.get("pm_s", 0) and any("page on the display" in e for e in s.get("evidence", [])),
              str(s))

    shutil.rmtree(tmp, ignore_errors=True)
    print("FAILED" if fails else "ALL PASS", f"({fails} failed)" if fails else "")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
