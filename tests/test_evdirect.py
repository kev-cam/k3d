#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Test evdirect.py on a made-up event: three cameras with a counter burned into every frame,
a display whose slide changes at known moments, planted camera moves, speech-like sound with
known pauses, and a beep with a flash in the picture every ten seconds.

  python3 tests/test_evdirect.py [--keep DIR] [--part NAME]

Checks: the plan keeps off a camera while it moves or is not recording, cuts in pauses, shows each
new slide for the reading time; the render cuts on the planned frame and shows the right source
frame; picture and sound stay in step at the end of a long take from a camera whose clock runs
0.1% fast; a virtual camera, a mix with its own start, captions and slide pictures are used as
given; the tool's own "check" finds a planted fault; the MLT project gives the same picture (only
if melt is installed). In a second made-up event, a dim room seen by two cameras that differ in
exposure and colour: the room comes out alike in both, the display stays as it was filmed, "check"
finds a wrong grade, and the start, the end and a break of the talk are found. Picture offsets of
the timeline move the pictures and not the sound.
The parts run side by side. Needs numpy, scipy, Pillow, ffmpeg.
"""
import glob, json, os, re, shutil, subprocess, sys, tempfile, wave
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TOOL = os.path.join(os.path.dirname(HERE), "evdirect.py")
sys.path.insert(0, os.path.dirname(HERE))

W, H = 320, 180
FPS = 30000 / 1001
LENGTH = 170.0                       # seconds of event
SLIDES = [20.0, 47.0, 75.0, 84.0, 120.0, 150.0]
BEEPS = [5.0 + 10 * i for i in range(17)]
CELL = 16                            # barcode cell, pixels
DISPLAY = {"W": (200, 50, 100, 56), "C": (110, 40, 192, 108)}      # x, y, w, h of the display in each camera
MOVES = {"W": [("pan", 60.0, 68.0)], "C": [("zoom", 130.0, 135.0)], "R2": [("pan", 98.0, 104.0)]}
CAM_ID = {"W": 1, "C": 2, "R": 3}
failures = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))
    if not ok:
        failures.append(name)


def sh(cmd, **kw):
    r = subprocess.run(cmd, capture_output=True, **kw)
    if r.returncode:
        sys.exit(f"command failed: {' '.join(map(str, cmd))}\n{r.stderr.decode(errors='replace')[-2000:]}")
    return r


def blocks(rng, h, w, size, lo, hi):
    """A random blocky pattern."""
    small = rng.integers(lo, hi, (h // size + 1, w // size + 1), dtype=np.uint8)
    return np.kron(small, np.ones((size, size), np.uint8))[:h, :w]


def write_camera(path, cam, tag, fps, n, e_first, rate, ts):
    """Encode n frames; frame k shows event time e_first + rate * k / fps. Returns nothing."""
    rng = np.random.default_rng(CAM_ID[cam] * 7)
    wide = blocks(rng, H, W * 3, 12, 50, 190)            # background, wider than the frame so it can pan
    slide = [blocks(np.random.default_rng(100 + i), 180, 320, 10, 30, 230) for i in range(len(SLIDES) + 1)]
    dx, dy, dw, dh = DISPLAY.get(cam, (0, 0, 0, 0))
    yy, xx = np.mgrid[0:H, 0:W]
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "gray", "-s", f"{W}x{H}",
                          "-r", f"{fps}", "-itsoffset", "0.07", "-i", "-",
                          "-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo",
                          "-vf", "format=yuv420p,lutyuv=u=96:v=176",       # a colour cast, so a colour fault shows in the levels
                          "-c:v", "libx264", "-preset", "ultrafast", "-crf", "18", "-pix_fmt", "yuv420p", "-g", "15", "-bf", "2",
                          "-c:a", "ac3", "-shortest", "-muxdelay", "0", "-muxpreload", "0",
                          "-output_ts_offset", f"{ts}", "-f", "mpegts", path], stdin=subprocess.PIPE)
    num = FPS * (2 if fps.startswith("60000") else 1)
    for k in range(n):
        e = e_first + rate * k / num
        shift, zoom = 0.0, 1.0
        for kind, a, b in MOVES.get(tag, []):
            u = min(max((e - a) / (b - a), 0.0), 1.0)
            if kind == "pan":
                shift = u * (b - a) * 0.04 * W              # 4% of the width a second
            else:
                zoom = 1 + 0.5 * u
        room = wide
        if dw:                                             # the display is part of the room: it moves with it
            room = wide.copy()
            room[dy:dy + dh, dx:dx + dw] = slide[sum(e >= s for s in SLIDES)][:dh, :dw]
        if zoom == 1.0:
            img = room[:, int(shift):int(shift) + W].copy()
        else:
            sy = np.clip(((yy - H / 2) / zoom + H / 2).astype(int), 0, H - 1)
            sx = np.clip(((xx - W / 2) / zoom + W / 2).astype(int), 0, W - 1)
            img = room[sy, sx]
        lit = any(0 <= e - b < 0.1 for b in BEEPS)
        img[H - 36:H, 0:36] = 255 if lit else 16
        bits = [(CAM_ID[cam] >> i) & 1 for i in range(3)] + [(k >> i) & 1 for i in range(16)]
        bits.append(sum(bits) & 1)
        for i, bit in enumerate(bits):
            img[0:CELL, i * CELL:(i + 1) * CELL] = 235 if bit else 16
        p.stdin.write(img.tobytes())
    p.stdin.close()
    if p.wait():
        sys.exit("ffmpeg could not encode a test camera")


def read_codes(path, size=(W, H)):
    """Per frame of a video: (camera id, frame counter, flash lit) or None where the code is not clean
    (in a dissolve, on the title)."""
    r = sh(["ffmpeg", "-v", "error", "-i", path, "-vf", f"scale={W}:{H},format=gray", "-f", "rawvideo", "-"])
    x = np.frombuffer(r.stdout, np.uint8).reshape(-1, H, W)
    out = []
    for f in x:
        v = [float(f[4:CELL - 4, i * CELL + 4:(i + 1) * CELL - 4].mean()) for i in range(20)]
        flash = float(f[H - 30:H - 6, 6:30].mean())
        if any(70 < q < 180 for q in v) or 70 < flash < 180:
            out.append(None)
            continue
        bits = [int(q > 128) for q in v]
        if sum(bits[:19]) & 1 != bits[19]:
            out.append(None)
            continue
        out.append((sum(b << i for i, b in enumerate(bits[:3])), sum(b << i for i, b in enumerate(bits[3:19])), flash > 128))
    return out


def frames_of(plan):
    """First output frame of each shot of a shot list, and the number of frames in all."""
    first, f = [], 0
    for s in plan["shots"]:
        first.append(f)
        f += round((s["hold"] if "hold" in s else s["t1"] - s["t0"]) * FPS)
    return first, f


def expected(plan, clocks, i, k, first):
    """What output frame k, in shot i, should show: (camera id, source frame counter, source frames a second)."""
    s = plan["shots"][i]
    te = s["t0"] + (k - first[i]) / FPS
    cam = clocks[os.path.basename(plan["sources"][s["layers"][0]["source"]]["files"][0]["file"])]["cam"]
    files = [c for c in clocks.values() if c["cam"] == cam]
    c = min(files, key=lambda c: 0 if c["e0"] <= te < c["e0"] + c["rate"] * c["n"] / c["fps"] else abs(te - c["e0"]))
    return CAM_ID[cam], ((te - c["offset"]) / c["rate"] - c["vs"]) * c["fps"], c["fps"]


def frame_report(plan, clocks, codes):
    """Hold a render's frames against its shot list: (frames from the wrong camera, worst error of the
    source frame in output frames, unreadable frames, frames compared). Dissolves and shots framed
    tighter than the whole picture (their code is cropped away) are not compared."""
    first, total = frames_of(plan)
    shots = plan["shots"]
    half = [round(s["into"].get("seconds", 0) * FPS / 2) + 1 if s["into"]["type"] == "dissolve" else 0 for s in shots] + [0]
    wrong, worst, unread, seen = 0, 0.0, 0, 0
    for i, s in enumerate(shots):
        if (s["layers"][0].get("crop") or [0, 0, 1, 1])[2:] != [1, 1]:
            continue
        for k in range(first[i] + half[i], min((first + [total])[i + 1] - half[i + 1], len(codes))):
            seen += 1
            if codes[k] is None:
                unread += 1
            elif "hold" in s:
                wrong += codes[k][0] != 0
            else:
                cam, idx, rate = expected(plan, clocks, i, k, first)
                wrong += codes[k][0] != cam
                if codes[k][0] == cam:
                    worst = max(worst, abs(codes[k][1] - idx) * FPS / rate)
    return wrong, worst, unread, seen


def beeps_in(path):
    """Times of the beeps in a file's sound."""
    r = sh(["ffmpeg", "-v", "error", "-i", path, "-ac", "1", "-ar", "48000", "-f", "f32le", "-"])
    x = np.frombuffer(r.stdout, np.float32)
    t = np.arange(len(x)) / 48000
    env = np.abs(np.convolve(x * np.exp(-2j * np.pi * 2000 * t), np.ones(240) / 240, "same"))
    on = env > 0.5 * env.max()
    starts = np.nonzero(on[1:] & ~on[:-1])[0]
    return [s / 48000 + 0.0025 for i, s in enumerate(starts) if i == 0 or s - starts[i - 1] > 4800]


def beep_errors(path, plan):
    """For each beep a shot list keeps: how far (seconds) the nearest beep in the file is from its planned place."""
    got, errs = beeps_in(path), []
    first = frames_of(plan)[0]
    for i, s in enumerate(plan["shots"]):
        if "hold" in s:
            continue
        for b in BEEPS:
            if s["t0"] + 0.1 <= b < s["t1"] - 0.1:
                want = first[i] / FPS + b - s["t0"]
                errs.append(min(abs(g - want) for g in got) if got else 9.0)
    return errs


def make_sound(path):
    """Speech-like noise in phrases with pauses between them, and a loud beep every ten seconds.
    Returns the pauses [(start, end)]."""
    sr = 48000
    rng = np.random.default_rng(3)
    x = rng.normal(0, 0.002, int(LENGTH * sr))
    pauses, t = [], 0.3
    while t < LENGTH - 4:
        end = t + rng.uniform(1.0, 2.2)
        while t < end:                                    # syllables
            d = rng.uniform(0.2, 0.45)
            i, j = int(t * sr), int((t + d) * sr)
            x[i:j] += rng.normal(0, 0.12, j - i) * np.hanning(j - i)
            t += d + 0.06
        pauses.append((t, t + 0.5))
        t += 0.5
    tt = np.arange(int(0.06 * sr)) / sr
    for b in BEEPS:
        i = int(b * sr)
        x[i:i + len(tt)] = 0.8 * np.sin(2 * np.pi * 2000 * tt)
    with wave.open(path, "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(sr)
        f.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())
    return pauses


def make_event(d):
    """The made-up event. Returns (timeline path for all cameras, timeline path for camera C alone, pauses, clocks)."""
    import evdirect
    ref = os.path.join(d, "ref.wav")
    pauses = make_sound(ref)
    # name, camera, tag, fps, first event time, last event time, clock rate, own timestamp of the first frame
    plan = [("00001.MTS", "W", "W", "30000/1001", 2.5, 88.0, 1 + 40e-6, 10.5),
            ("00002.MTS", "W", "W", "30000/1001", None, 169.5, 1 + 40e-6, None),     # carries on from 00001
            ("00010.MTS", "C", "C", "60000/1001", 1.0, 169.8, 1.001, 3.25),
            ("00020.MTS", "R", "R1", "30000/1001", 30.0, 52.0, 1 - 30e-6, 0.5),
            ("00021.MTS", "R", "R2", "30000/1001", 95.0, 125.0, 1 - 30e-6, 40.0)]
    rate_of = lambda fps: 30000 / 1001 * (2 if fps.startswith("60000") else 1)
    with Pool(4) as pool:                                 # all but the one that carries on from another
        pool.starmap(write_camera, [(os.path.join(d, name), cam, tag, fps, int(round((e1 - e0) / rate * rate_of(fps))), e0, rate, ts)
                                    for name, cam, tag, fps, e0, e1, rate, ts in plan if e0 is not None], 1)
    cams, clocks, prev = [], {}, None
    for name, cam, tag, fps, e0, e1, rate, ts in plan:
        num, follows = rate_of(fps), e0 is None
        if e0 is None:                                    # next file of the same recording: timestamps run on
            ts = prev["ts"] + prev["n"] / num
            e0 = rate * (prev["vs"] + prev["n"] / num) + prev["offset"]
        n = int(round((e1 - e0) / rate * num))
        path = os.path.join(d, name)
        if follows:
            write_camera(path, cam, tag, fps, n, e0, rate, ts)
        p = evdirect.probe(path)
        vs = float(p["video"]["start_time"])
        offset = e0 - rate * vs
        if prev and name == "00002.MTS":
            assert abs(vs - (prev["vs"] + prev["n"] / num)) < 0.002, "test setup: the second file does not carry on"
            offset = prev["offset"]
        prev = {"ts": ts, "n": n, "vs": vs, "offset": offset}
        clocks[name] = {"rate": rate, "offset": offset, "vs": vs, "fps": num, "n": n, "cam": cam, "e0": e0}
        cams.append({"file": path, "duration": p["duration"], "start": p["start"],
                     "video": {"codec_type": "video", "width": W, "height": H, "field_order": "progressive",
                               "avg_frame_rate": fps, "start_time": p["video"]["start_time"]},
                     "video_start": vs, "audio_start": p["start"],
                     "sync": {"ok": True, "offset": offset, "rate": rate},
                     **({"in_recording": {"index": 0, "rate": rate, "offset": offset}} if cam == "W" else {})})
    head = {"version": 2, "reference": ref,
            "cameras": [{"file": ref, "duration": LENGTH, "start": None, "video": None, "video_start": None,
                         "audio_start": None, "sync": {"ok": True, "offset": 0.0, "rate": 1.0}}]}
    both = os.path.join(d, "event.json")
    with open(both, "w") as f:
        json.dump({**head, "cameras": head["cameras"] + cams}, f, indent=1)
    only = os.path.join(d, "event_c.json")
    with open(only, "w") as f:
        json.dump({**head, "cameras": head["cameras"] + [c for c in cams if c["file"].endswith("00010.MTS")]}, f, indent=1)
    return both, only, pauses, clocks


def tool(*args):
    r = subprocess.run([sys.executable, TOOL, *args], capture_output=True, text=True)
    if r.returncode:
        print(r.stdout[-3000:], r.stderr[-3000:])
        sys.exit(f"evdirect.py {args[0]} failed")
    return r.stdout


def main():
    keep = sys.argv[sys.argv.index("--keep") + 1] if "--keep" in sys.argv else None
    only = sys.argv[sys.argv.index("--part") + 1] if "--part" in sys.argv else None
    d = keep or tempfile.mkdtemp(prefix="evdirect-test-")
    os.makedirs(d, exist_ok=True)
    made = os.path.join(d, "made.json")
    if only and os.path.isfile(made):              # one part, in the folder the others share
        with open(made) as f:
            event, event_c, pauses, clocks = json.load(f)
        own = os.path.join(d, only)
        os.makedirs(own, exist_ok=True)
        PARTS[only](d, own, event, event_c, pauses, clocks)
        return 1 if failures else 0
    try:
        with open(made + ".part", "w") as f:
            json.dump(make_event(d), f)
        os.replace(made + ".part", made)
        names = [only] if only else list(PARTS)
        with ThreadPoolExecutor(len(names)) as pool:
            done = list(pool.map(lambda n: subprocess.run([sys.executable, os.path.abspath(__file__), "--keep", d, "--part", n],
                                                          capture_output=True, text=True), names))
        for n, r in zip(names, done):
            print(f"---- {n}\n{r.stdout}{r.stderr if r.returncode else ''}")
            failures.extend(re.findall(r"^FAIL  (.*)", r.stdout, re.M) or ([f"part {n} stopped"] if r.returncode else []))
        passed = sum(len(re.findall(r"^PASS ", r.stdout, re.M)) for r in done)
    finally:
        if not keep:
            shutil.rmtree(d, ignore_errors=True)
    print(f"\n{f'ALL PASS, {passed} checks' if not failures else str(len(failures)) + ' FAILED: ' + ', '.join(failures)}")
    return 1 if failures else 0


def short_shots(d):
    return ["--min-shot", "6", "--usual-shot", "12", "--max-shot", "30", "--slide-hold", "8", "--insert-len", "8",
            "--insert-gap", "20", "--size", f"{W}x{H}", "--title", "A made-up talk|Nobody, Nowhere", "--title-hold", "2",
            "--cache", os.path.join(d, "cache")]


def melt(project, to, frames=None):
    sh(["melt", project] + ([f"out={frames - 1}"] if frames else []) +
       ["-silent", "-consumer", f"avformat:{to}", "vcodec=libx264", "preset=veryfast", "crf=18", "acodec=aac", "real_time=-1"],
       env={**os.environ, "QT_QPA_PLATFORM": "offscreen"})


def part_cuts(shared, d, event, event_c, pauses, clocks):
    """The plan's rules, exact cuts, sound, the tool's own check, the same edit in MLT."""
    short = short_shots(d)

    # ---- plan ------------------------------------------------------------------------------
    shots_path = os.path.join(d, "shots.json")
    print(tool("plan", event, "-o", shots_path, "--dissolve", "0", "--max-zoom", "1", "--no-grade", *short))
    with open(shots_path) as f:
        plan = json.load(f)
    shots = [s for s in plan["shots"] if "hold" not in s]
    for s in shots:
        print(f"   {s['t0']:7.2f} {s['t1']:7.2f}  {s['layers'][0]['source']}  {s['into']['type']:8} {s['why']}")
    cam_of = {name: clocks[os.path.basename(src["files"][0]["file"])]["cam"]
              for name, src in plan["sources"].items() if src["kind"] == "camera"}
    name_of = {v: k for k, v in cam_of.items()}

    # never a camera while it moves or is not recording (planted moves, with the half second the tool may need to see them)
    bad = []
    for s in shots:
        cam = cam_of.get(s["layers"][0]["source"])
        for tag, moves in MOVES.items():
            for _, m0, m1 in moves:
                if tag[0] == cam and s["t0"] < m1 - 0.3 and s["t1"] > m0 + 0.3:
                    bad.append((cam, s["t0"], s["t1"]))
        rec = [(c["e0"], c["e0"] + c["rate"] * c["n"] / c["fps"]) for c in clocks.values() if c["cam"] == cam]
        if not any(r0 - 0.05 <= s["t0"] and s["t1"] <= r1 + 0.05 for r0, r1 in rec) and cam != "W":
            bad.append((cam, "not recording", s["t0"], s["t1"]))
    check("no shot from a camera while it is panned or zoomed, or not recording", not bad, str(bad) if bad else f"{len(shots)} shots")
    check("no rule was broken for lack of a steady camera", not any("RULE BROKEN" in s["why"] for s in shots))

    # the slide rule: after each change the camera that sees the display best is on, for the reading time
    late = []
    for ts in SLIDES:
        on = [s for s in shots if cam_of.get(s["layers"][0]["source"]) == "C" and s["t0"] <= ts + 1.6 and s["t1"] >= ts + 7.5]
        if not on:
            late.append(ts)
    check("each new slide is shown within 1.6 s and stays for the reading time", not late, f"missed {late}" if late else f"{len(SLIDES)} slides")

    # cuts fall in pauses
    cuts = [s["t0"] for s in shots[1:]]
    inside = [any(p0 - 0.05 <= c <= p1 + 0.05 for p0, p1 in pauses) for c in cuts]
    check("cuts fall in pauses of the speech", sum(inside) >= 0.85 * len(cuts), f"{sum(inside)} of {len(cuts)}; not: "
          + str([(round(c, 2), round(min(abs(c - (p0 + p1) / 2) for p0, p1 in pauses), 2)) for c, i in zip(cuts, inside) if not i]))
    lens = [s["t1"] - s["t0"] for s in shots]
    check("shot lengths stay within the limits given", min(lens) >= 5.0 and sum(x < 6 for x in lens) <= 1,
          f"shortest {min(lens):.1f} s, longest {max(lens):.1f} s")
    check("the roaming camera's steady stretches are used", sum(cam_of.get(s["layers"][0]["source"]) == "R" for s in shots) >= 2)

    # ---- render ----------------------------------------------------------------------------
    out = os.path.join(d, "talk.mp4")
    print(tool("render", shots_path, "-o", out, "--jobs", "4", "--piece", "8", "--preset", "veryfast"))
    fps = FPS
    codes = read_codes(out)
    check("the render has the planned number of frames", len(codes) == frames_of(plan)[1], f"{len(codes)} against {frames_of(plan)[1]}")
    wrong_cam, worst, unread, seen = frame_report(plan, clocks, codes)
    check("every frame comes from the planned camera: cuts are exact to the frame", wrong_cam == 0 and unread < 5 and seen > 5000,
          f"{wrong_cam} wrong, {unread} unreadable of {len(codes)}")
    check("every frame shows the source frame its clock says, within one frame", worst <= 1.0, f"worst {worst:.2f} frames")

    # brightness and colour: a frame of the render against the same moment in its camera file
    import evdirect

    def levels(path, at):
        r = sh(["ffmpeg", "-v", "error", "-ss", f"{at:.3f}", "-i", path, "-frames:v", "1", "-pix_fmt", "yuv420p", "-f", "rawvideo", "-"])
        x = np.frombuffer(r.stdout, np.uint8).astype(float)
        return np.array([x[:W * H].mean(), x[W * H:W * H * 5 // 4].mean(), x[W * H * 5 // 4:W * H * 3 // 2].mean()])
    first = frames_of(plan)[0]
    i = next(i for i, s in enumerate(plan["shots"]) if "hold" not in s and s["t1"] - s["t0"] > 4)
    te = plan["shots"][i]["t0"] + 2.0
    f = evdirect.file_at(plan["sources"][plan["shots"][i]["layers"][0]["source"]], te)[0]
    a, b = levels(out, (first[i] + round(2.0 * FPS)) / FPS), levels(f["file"], (te - f["offset"]) / f["rate"] - f["start"])
    check("the render keeps the brightness and colour of the camera file", float(np.abs(a - b).max()) < 1.5,
          f"mean Y, U, V {np.round(a, 1).tolist()} against {np.round(b, 1).tolist()}")

    # the tool's own checker: passes this render, and notices when the cameras are placed three frames off
    good = subprocess.run([sys.executable, TOOL, "check", shots_path, out, "--frames", "12"], capture_output=True, text=True)
    off = json.loads(json.dumps(plan))
    for src in off["sources"].values():
        for f in src.get("files", []):
            f["offset"] += 3 / FPS
    off_path = os.path.join(d, "shots_off.json")
    with open(off_path, "w") as fh:
        json.dump(off, fh)
    poor = subprocess.run([sys.executable, TOOL, "check", off_path, out, "--frames", "12"], capture_output=True, text=True)
    told = [l for l in good.stdout.splitlines() if l.startswith("source frames")]
    check("'check' passes the render and fails a shot list with the cameras three frames off",
          good.returncode == 0 and "CHECK passed" in good.stdout and poor.returncode == 1 and "source frames" in poor.stdout.splitlines()[-1],
          (told[0][:110] if told else good.stdout[-300:] + good.stderr[-300:]) + " | planted: " + (poor.stdout.splitlines() or ["nothing"])[-1])

    # cut points from a speech-to-text file: the pause itself is used, and the end of a sentence
    # wins over a nearer pause inside a phrase
    cuts_path = os.path.join(d, "cuts.json")
    with open(cuts_path, "w") as fh:
        json.dump({"cuts": [{"t": 9.1, "pause_start": 9.0, "pause_end": 9.2, "score": 0.16, "kind": "pause"},
                            {"t": 11.0, "pause_start": 10.8, "pause_end": 11.2, "score": 0.8, "kind": "sentence"},
                            {"t": 30.0, "pause": 0, "score": 0.0, "kind": "sentence"}, [40.0, 40.5], 50.0]}, fh)
    cuts = evdirect.load_cuts(cuts_path)
    at, found = evdirect.snap(10.0, 8.0, 12.0, cuts, [(c[0] + c[1]) / 2 for c in cuts])
    check("a cut goes to the end of a sentence rather than to a nearer pause inside a phrase",
          len(cuts) == 5 and cuts[0][:2] == (9.0, 9.2) and cuts[2][:2] == (30.0, 30.0) and found and 10.8 < at < 11.2,
          f"{len(cuts)} places read; a cut wanted at 10.0 went to {at:.2f}")

    # sound: each beep where the plan puts it
    errs = beep_errors(out, plan)
    check("the sound is where the plan puts it", bool(errs) and max(errs) < 0.010, f"{len(errs)} beeps, worst {max(errs) * 1000:.1f} ms")
    flash = [k for k in range(1, len(codes)) if codes[k] and codes[k - 1] and codes[k][2] and not codes[k - 1][2]]
    gaps = [min(abs(k / fps - g) for g in beeps_in(out)) * fps for k in flash]
    check("flash and beep meet in the finished file", bool(gaps) and max(gaps) <= 1.5,
          f"{len(gaps)} flashes, worst {max(gaps):.2f} frames apart" if gaps else "no flash found")

    # ---- the same edit as an MLT project, played by melt --------------------------------------------
    if not shutil.which("melt"):
        print("SKIP  MLT project: melt is not installed")
        return
    project = os.path.join(d, "talk.mlt")
    tool("mlt", shots_path, "-o", project)
    part = 1500
    melted = os.path.join(d, "melt.mp4")
    melt(project, melted, part)
    got = read_codes(melted)
    other = sum(1 for k in range(min(part, len(got))) if codes[k] and got[k] and codes[k][0] != got[k][0])
    apart = [abs(got[k][1] - codes[k][1]) / (2 if got[k][0] == CAM_ID["C"] else 1)
             for k in range(min(part, len(got))) if codes[k] and got[k] and codes[k][0] == got[k][0]]
    check("melt plays the MLT project with the same cuts, to the frame", len(got) == part and other == 0 and len(apart) > 0.9 * part,
          f"{len(got)} frames, {other} from another camera")
    check("and the same source frames, within one frame", bool(apart) and max(apart) <= 1.0, f"worst {max(apart):.1f} frames" if apart else "")
    mine, theirs = [b for b in beeps_in(out) if b < part / fps - 1], beeps_in(melted)
    late = [min(abs(b - g) for g in theirs) for b in mine] if theirs else [9.0]
    check("and the sound within a frame (MLT places clips by whole frames)", bool(mine) and max(late) < 1.0 / fps,
          f"{len(mine)} beeps, worst {max(late) * 1000:.0f} ms")


def pictures(path):
    r = sh(["ffmpeg", "-v", "error", "-i", path, "-vf", "format=gray", "-f", "rawvideo", "-"])
    return np.frombuffer(r.stdout, np.uint8).reshape(-1, H, W)[:, CELL + 4:H - 40, :].astype(np.int16)   # without code and flash


def out_time(p, e):
    first = frames_of(p)[0]
    return next((first[i] / FPS + e - s["t0"] for i, s in enumerate(p["shots"]) if "hold" not in s and s["t0"] <= e < s["t1"]), -1.0)


def part_long(shared, d, event, event_c, pauses, clocks):
    """A long take from a camera with a fast clock."""
    # ---- a long take from the camera whose clock runs 0.1% fast ---------------------------------
    one = os.path.join(d, "shots_c.json")
    tool("plan", event_c, "-o", one, "--dissolve", "0", "--max-zoom", "1", "--no-grade", "--no-title", "--size", f"{W}x{H}",
         "--cache", os.path.join(d, "cache"))
    with open(one) as f:
        plan_c = json.load(f)
    long_take = max(s["t1"] - s["t0"] for s in plan_c["shots"])
    out_c = os.path.join(d, "talk_c.mp4")
    tool("render", one, "-o", out_c, "--jobs", "4", "--piece", "8", "--preset", "veryfast")
    codes_c = read_codes(out_c)
    first_c = frames_of(plan_c)[0]
    last = plan_c["shots"][-1]
    tail = range(len(codes_c) - 300, len(codes_c))
    drift = [abs(codes_c[k][1] - expected(plan_c, clocks, len(first_c) - 1, k, first_c)[1]) / 2 for k in tail if codes_c[k]]
    fixed = abs((last["t1"] - last["t0"]) * 0.001 * FPS)
    check("after a long take with drift the picture is still on its clock", long_take > 100 and bool(drift) and max(drift) <= 1.0,
          f"take of {long_take:.0f} s, worst {max(drift):.2f} frames; a fixed offset would be {fixed:.1f} frames out")
    errs = beep_errors(out_c, plan_c)
    check("and the sound with it", bool(errs) and max(errs[-3:]) < 0.010, f"last beeps within {max(errs[-3:]) * 1000:.1f} ms")


def part_soft(shared, d, event, event_c, pauses, clocks):
    """Dissolves, framing, --drop, and the same in MLT."""
    short = short_shots(d)
    # ---- dissolves, framing, and a stretch of the event left out -----------------------------------
    soft = os.path.join(d, "shots_soft.json")
    tool("plan", event, "-o", soft, "--dissolve", "1.0", "--max-zoom", "1.6", "--end", "72", "--drop", "27-41", "--no-grade", *short)
    with open(soft) as f:
        plan_s = json.load(f)
    out_s = os.path.join(d, "talk_soft.mp4")
    tool("render", soft, "-o", out_s, "--jobs", "4", "--piece", "8", "--preset", "veryfast")
    n_diss = sum(s["into"]["type"] == "dissolve" for s in plan_s["shots"])
    codes_s = read_codes(out_s)
    want = frames_of(plan_s)[1]
    check("a plan with dissolves and framing renders to the planned length", n_diss >= 2 and len(codes_s) == want,
          f"{n_diss} dissolves, {len(codes_s)} frames against {want}")
    real = [s for s in plan_s["shots"] if "hold" not in s]
    gaps = [(round(p["t1"], 2), round(s["t0"], 2)) for p, s in zip(real, real[1:]) if s["t0"] - p["t1"] > 0.01]
    wrong_cam, worst, unread, seen = frame_report(plan_s, clocks, codes_s)
    errs = beep_errors(out_s, plan_s)
    heard = len(beeps_in(out_s))
    kept = sum(any(s["t0"] <= b < s["t1"] for s in real) for b in BEEPS)
    check("a stretch left out with --drop is gone, picture and sound carry on in step after it",
          len(gaps) == 1 and abs(gaps[0][0] - 27) < 1.6 and abs(gaps[0][1] - 41) < 1.6 and wrong_cam == 0 and worst <= 1.0
          and seen > 600 and bool(errs) and max(errs) < 0.010 and heard == kept,
          f"left out {gaps}; {seen} frames read, {wrong_cam} wrong, worst {worst:.2f} frames; "
          f"{heard} beeps heard, {kept} kept by the plan, worst {max(errs) * 1000:.1f} ms")
    crops = [s["layers"][0]["crop"] for s in plan_s["shots"] if "slide changed" in s["why"]]
    x, y, w, h = [v / q for v, q in zip(DISPLAY["C"], (W, H, W, H))]
    check("slide shots are framed on the display", bool(crops) and all(
        c[2] < 1 and c[0] <= x + 0.02 and c[1] <= y + 0.02 and c[0] + c[2] >= x + w - 0.02 and c[1] + c[3] >= y + h - 0.02
        for c in crops), f"{crops[0] if crops else None} holds {[round(v, 3) for v in (x, y, w, h)]}")

    if not shutil.which("melt"):
        print("SKIP  MLT project: melt is not installed")
        return
    project = os.path.join(d, "soft.mlt")
    tool("mlt", soft, "-o", project)
    melted = os.path.join(d, "melt_soft.mp4")
    melt(project, melted)
    a, b = pictures(out_s), pictures(melted)
    n = min(len(a), len(b))
    unlike = np.abs(a[:n] - b[:n]).mean(axis=(1, 2))
    hh = a.shape[1]
    for k in np.nonzero(unlike > 5)[0]:            # a framed shot may sit a pixel or two off at this small size
        unlike[k] = min(float(np.abs(a[k][3 + dy:hh - 3 + dy, 3 + dx:W - 3 + dx] - b[k][3:hh - 3, 3:W - 3]).mean())
                        for dy in (-2, -1, 0, 1, 2) for dx in (-3, -2, -1, 0, 1, 2, 3))
    check("melt plays dissolves and framed shots like the render", len(b) == len(a) and float(np.median(unlike)) < 5 and float(unlike.max()) < 12,
          f"{len(b)} frames against {len(a)}; grey levels apart: median {np.median(unlike):.1f}, worst {unlike.max():.1f} "
          f"(another camera would be {np.abs(a[100] - a[n - 100]).mean():.0f})")


def part_inputs(shared, d, event, event_c, pauses, clocks):
    """A virtual camera, a mix, captions."""
    short = short_shots(d)
    import evdirect
    # ---- inputs from other tools: a virtual camera, a mix with its own start, captions ----------------
    # the one real camera here is zoomed from 130 to 135 s: the virtual camera has to take over
    virt = os.path.join(d, "virtual.MTS")
    v_e0, v_ts = 122.0, 100.0
    n_v = int(round((144.0 - v_e0) * FPS))
    write_camera(virt, "R", "V", "30000/1001", n_v, v_e0, 1.0, v_ts)       # a view rendered afterwards, on event time
    v_vs = float(evdirect.probe(virt)["video"]["start_time"])
    clocks_v = {"00010.MTS": clocks["00010.MTS"],
                "virtual.MTS": {"rate": 1.0, "offset": v_e0 - v_vs, "vs": v_vs, "fps": FPS, "n": n_v, "cam": "R", "e0": v_e0}}
    mix = os.path.join(d, "mix.wav")                                       # its first sample is event time 10 s
    sh(["ffmpeg", "-v", "error", "-y", "-ss", "10", "-i", os.path.join(shared, "ref.wav"), "-c:a", "pcm_s16le", mix])
    srt = os.path.join(d, "words.srt")
    with open(srt, "w") as fh:
        fh.write("1\n00:02:06,000 --> 00:02:08,000\nfirst words\n\n2\n00:02:18,500 --> 00:02:20,000\nlater words\n\n"
                 "3\n00:02:40,000 --> 00:02:41,000\noutside what is shown\n\n")
    extra = os.path.join(d, "shots_extra.json")
    tool("plan", event_c, "-o", extra, "--dissolve", "0", "--max-zoom", "1", "--start", "124", "--end", "142",
         "--virtual", f"V={virt},offset={v_e0 - v_vs:.6f}", "--audio", f"{mix},offset=10", "--captions", srt, "--no-grade", *short)
    with open(extra) as f:
        plan_x = json.load(f)
    out_x = os.path.join(d, "talk_extra.mp4")
    tool("render", extra, "-o", out_x, "--jobs", "4", "--piece", "8", "--preset", "veryfast")
    on = {s["layers"][0]["source"] for s in plan_x["shots"] if "hold" not in s and s["t0"] < 134.7 and s["t1"] > 130.3}
    v_time = sum(s["t1"] - s["t0"] for s in plan_x["shots"] if s["layers"][0]["source"] == "V")
    wrong_cam, worst, unread, seen = frame_report(plan_x, clocks_v, read_codes(out_x))
    check("a virtual camera is a source like any other: it is on while the real camera is zoomed, its frames on its clock",
          plan_x["sources"].get("V", {}).get("kind") == "virtual" and on == {"V"} and wrong_cam == 0 and worst <= 1.0 and seen > 400,
          f"on during the zoom: {sorted(on)}; {v_time:.1f} s from the virtual camera; {seen} frames read, {wrong_cam} wrong, worst {worst:.2f} frames")
    errs = beep_errors(out_x, plan_x)
    check("a mix that starts at its own event time is cut in step", bool(errs) and max(errs) < 0.010,
          f"{len(errs)} beeps, worst {max(errs) * 1000:.1f} ms" if errs else "no beep kept")

    moved = os.path.splitext(out_x)[0] + ".srt"
    got = []
    if os.path.isfile(moved):
        with open(moved) as fh:
            got = [int(a) * 3600 + int(b) * 60 + int(c) + int(m) / 1000
                   for a, b, c, m in re.findall(r"(\d+):(\d+):(\d+),(\d+) -->", fh.read())]
    want = [out_time(plan_x, 126.0), out_time(plan_x, 138.5)]
    kinds = sh(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type", "-of", "csv=p=0", out_x]).stdout.decode().split()
    check("captions move with the shots and are in the finished file",
          len(got) == 2 and all(abs(g - w) < 0.003 for g, w in zip(got, want)) and "subtitle" in kinds,
          f"captions at {[round(g, 2) for g in got]} s, wanted {[round(w, 2) for w in want]}; streams {kinds}")


def part_slides(shared, d, event, event_c, pauses, clocks):
    """Slide pictures with the camera inset."""
    short = short_shots(d)
    # ---- slide pictures from a slide timeline (plain colours, so a frame can be told by its colour) ----
    tl = []
    for i, (t, colour) in enumerate([(0.0, "red"), (75.0, "lime"), (84.0, "blue")]):
        sh(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"color={colour}:s=640x360", "-frames:v", "1", os.path.join(d, f"page{i}.png")])
        tl.append({"page": i + 1, "image": f"page{i}.png", "kind": "deck", "start": t, "end": 999.0})
    tl.insert(2, {"page": None, "image": None, "kind": "brief", "start": 80.0, "end": 80.2})     # half a fade: not a slide
    slides_path = os.path.join(d, "slides.json")
    with open(slides_path, "w") as fh:
        json.dump({"deck": {"folder": d}, "timeline": tl}, fh)
    pics = os.path.join(d, "shots_pics.json")
    tool("plan", event_c, "-o", pics, "--dissolve", "0", "--start", "70", "--end", "91", "--slides", slides_path,
         "--slide-layout", "speaker-inset", "--no-grade", *short)
    with open(pics) as f:
        plan_p = json.load(f)
    out_p = os.path.join(d, "talk_pics.mp4")
    tool("render", pics, "-o", out_p, "--jobs", "4", "--piece", "8", "--preset", "veryfast")
    rgb = np.frombuffer(sh(["ffmpeg", "-v", "error", "-i", out_p, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]).stdout, np.uint8).reshape(-1, H, W, 3)
    told = []
    for e, ch in ((77.0, 1), (86.5, 2)):
        k = int(round(out_time(plan_p, e) * FPS))
        s = next((s for s in plan_p["shots"] if "hold" not in s and s["t0"] <= e < s["t1"]), None)
        if s is None or not 0 <= k < len(rgb):
            told.append((e, "no frame"))
            continue
        page = rgb[k][H // 4:H // 2, W // 4:W // 2].reshape(-1, 3).mean(axis=0)
        inset = rgb[k][int(0.78 * H):int(0.93 * H), int(0.79 * W):int(0.94 * W)].astype(float)
        ok = (s["layout"] == "pip" and [l["source"] for l in s["layers"]][0] == "slides" and int(np.argmax(page)) == ch
              and page[ch] > 150 and page.sum() - page[ch] < 120 and inset.std() > 10)
        told.append((e, s["layout"], [int(v) for v in page], round(float(inset.std()), 1), "ok" if ok else "WRONG"))
    both = os.path.join(d, "shots_both.json")
    tool("plan", event, "-o", both, "--dissolve", "0", "--start", "70", "--end", "91", "--slides", slides_path, "--slide-layout", "side",
         "--no-grade", *short)
    with open(both) as f:
        plan_b = json.load(f)
    set_in = [s["layers"][1] for s in plan_b["shots"] if s["layout"] == "side"]
    x0, y0, w0, h0 = [v / q for v, q in zip(DISPLAY["W"], (W, H, W, H))]
    x0 -= sum((b - a) * 0.04 for _, a, b in MOVES["W"])                  # where the display is after that camera's pan
    check("with two cameras the one that is not framed on the display is set in, without the display in its picture", len(set_in) >= 2 and all(
        clocks[os.path.basename(plan_b["sources"][l["source"]]["files"][0]["file"])]["cam"] == "W" and l["crop"][2] > 0.35
        and (l["crop"][0] + l["crop"][2] <= x0 + 0.03 or l["crop"][0] >= x0 + w0 - 0.03 or l["crop"][1] + l["crop"][3] <= y0 + 0.03
             or l["crop"][1] >= y0 + h0 - 0.03) for l in set_in), str([l["crop"] for l in set_in]))
    check("slide pictures are shown at their times with the camera inset, and half a fade is not a slide",
          len(rgb) == frames_of(plan_p)[1] and all(x[-1] == "ok" for x in told), f"{len(rgb)} frames; {told}")


def part_picture(shared, d, event, event_c, pauses, clocks):
    """Picture offsets of the timeline: they move the pictures of a camera, and nothing else."""
    late = 0.1
    with open(event_c) as f:
        ev = json.load(f)
    ev["cameras"][1]["picture"] = {"measured": True, "offset": late}
    moved = os.path.join(d, "event_moved.json")
    with open(moved, "w") as f:
        json.dump(ev, f)
    common = ["--dissolve", "0", "--max-zoom", "1", "--no-grade", "--start", "10", "--end", "26", *short_shots(d)]
    plans = {}
    for name, extra in (("used", []), ("off", ["--no-picture-offsets"])):
        path = os.path.join(d, f"{name}.json")
        told = tool("plan", moved, "-o", path, *common, *extra)
        with open(path) as f:
            plans[name] = json.load(f)
        plans[name + " told"] = "pictures against sound: 1 files have a measured offset" in told
    offset = lambda p: next(src["files"][0]["offset"] for src in p["sources"].values() if src["kind"] == "camera")
    check("a camera's picture offset is added to its clock, the sound keeps its own, and it can be switched off",
          abs(offset(plans["used"]) - clocks["00010.MTS"]["offset"] - late) < 1e-6
          and abs(offset(plans["off"]) - clocks["00010.MTS"]["offset"]) < 1e-6
          and plans["used"]["audio"] == plans["off"]["audio"] and plans["used told"] and not plans["off told"])
    out = os.path.join(d, "used.mp4")
    tool("render", os.path.join(d, "used.json"), "-o", out, "--jobs", "4", "--preset", "veryfast")
    clock = {**clocks["00010.MTS"]}
    _, as_filmed, _, _ = frame_report(plans["used"], {"00010.MTS": clock}, read_codes(out))
    clock = {**clock, "offset": clock["offset"] + late, "e0": clock["e0"] + late}
    wrong, worst, _, seen = frame_report(plans["used"], {"00010.MTS": clock}, read_codes(out))
    errs = beep_errors(out, plans["used"])
    check("the render shows its pictures that much later, and the sound where it was",
          wrong == 0 and seen > 300 and worst <= 1.0 and as_filmed > 2.0 and bool(errs) and max(errs) < 0.010,
          f"{seen} frames, worst {worst:.2f} frames from the moved clock, {as_filmed:.2f} from the clock of the sound; beeps within {max(errs) * 1000:.1f} ms")


def part_reading(shared, d, event, event_c, pauses, clocks):
    """A camera file that cannot be read for a moment: ffmpeg stops early and still reports success, and
    the piece ends in a still picture. The tool must make such a piece again, or give up loudly."""
    path = os.path.join(d, "shots.json")
    tool("plan", event_c, "-o", path, "--dissolve", "0", "--max-zoom", "1", "--no-grade", "--start", "10", "--end", "26", *short_shots(d))
    with open(path) as f:
        plan = json.load(f)
    bin_ = os.path.join(d, "bin")
    os.makedirs(bin_, exist_ok=True)
    with open(os.path.join(bin_, "ffmpeg"), "w") as f:     # the first $BAD_READS pieces from camera files come out short
        f.write(f"""#!/bin/bash
case "$*" in *.MTS*" -f h264 "*)
  for i in $(seq "$BAD_READS"); do
    if mkdir "$BAD_COUNT/$i" 2>/dev/null; then
      "{shutil.which('ffmpeg')}" "$@"
      out="${{@: -1}}"; head -c 2000 "$out" > "$out.cut"; mv "$out.cut" "$out"
      echo "[in#0/mpegts @ 0x1] Error during demuxing: Cannot allocate memory" >&2
      exit 0
    fi
  done;;
esac
exec "{shutil.which('ffmpeg')}" "$@"
""")
    os.chmod(os.path.join(bin_, "ffmpeg"), 0o755)

    def render(name, bad_reads):
        count = os.path.join(d, name + ".count")
        os.makedirs(count, exist_ok=True)
        out = os.path.join(d, name + ".mp4")
        r = subprocess.run([sys.executable, TOOL, "render", path, "-o", out, "--jobs", "4", "--preset", "veryfast", "--retry-wait", "0.1"],
                           capture_output=True, text=True,
                           env={**os.environ, "PATH": bin_ + os.pathsep + os.environ["PATH"], "BAD_READS": str(bad_reads), "BAD_COUNT": count})
        return r, out, len(os.listdir(count))
    r, out, hit = render("moment", 2)
    wrong, worst, _, seen = frame_report(plan, {"00010.MTS": clocks["00010.MTS"]}, read_codes(out)) if r.returncode == 0 else (-1, 99, 0, 0)
    check("pieces cut short by a read error are made again, though ffmpeg reported success",
          r.returncode == 0 and hit == 2 and wrong == 0 and seen > 300 and worst <= 1.0,
          f"{hit} pieces cut short, then {seen} frames right, worst {worst:.2f} frames from the clock" if r.returncode == 0 else r.stderr[-300:])
    r, out, hit = render("lasting", 1000)
    left = glob.glob(os.path.join(d, "lasting.work", "piece-*"))
    check("a read error that stays stops the render with its message, and no damaged piece is kept",
          r.returncode != 0 and "Cannot allocate memory" in r.stdout + r.stderr and not os.path.isfile(out) and hit >= 3 and len(left) <= 1,
          f"exit {r.returncode}, {hit} tries, {len(left)} pieces kept (the title needs no camera)")


# the dim room: wall level (red, green, blue), and what the camera makes of the display's white
ROOMS = {"near": ((44, 38, 27), (236, 242, 250), (30, 24, 176, 99)),          # display x, y, w, h
         "wide": ((84, 80, 82), (160, 214, 250), (22, 30, 104, 58))}
TALK = (6.0, 40.0, 47.0, 62.0)               # speech from 6 to 40 and from 47 to 62 s; nobody speaks in between
PAGES = [12.0, 22.0, 33.0, 52.0]             # the display shows another page


def write_room(path, name, seconds):
    """A wall with a display in a black frame, a darker block for a person, noise."""
    wall, white, (x, y, w, h) = ROOMS[name]
    rng = np.random.default_rng(5)
    base = np.zeros((H, W, 3))
    base[:] = np.array(wall) * (0.9 + 0.2 * np.linspace(0, 1, W))[None, :, None]
    base[110:180, 250:290] = np.array(wall) * 0.3                       # the person
    base[y - 4:y + h + 4, x - 4:x + w + 4] = 6                            # the display's frame
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", "30000/1001", "-i", "-",
                          "-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo", "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
                          "-colorspace", "bt709", "-color_range", "tv", "-c:v", "libx264", "-preset", "ultrafast", "-crf", "14", "-g", "15",
                          "-c:a", "ac3", "-shortest", "-f", "mpegts", path], stdin=subprocess.PIPE)
    for k in range(int(seconds * FPS)):
        img = base.copy()
        n = sum(k >= t * FPS for t in PAGES)
        page = np.ones((h, w, 3)) * np.array(white)                      # a page: white, with a dark drawing in one of four places
        px, py = (0.08, 0.5)[n % 2], (0.2, 0.58)[n // 2 % 2]
        page[int(py * h):int((py + 0.34) * h), int(px * w):int((px + 0.4) * w)] = (60, 40, 90)
        img[y:y + h, x:x + w] = page
        img = img + rng.normal(0, 1.5, (H, W, 1))
        p.stdin.write(np.clip(img + 0.5, 0, 255).astype(np.uint8).tobytes())
    p.stdin.close()
    if p.wait():
        sys.exit("ffmpeg could not encode a test camera")


def part_light(shared, d, *_):
    """A dim room in two cameras: exposure and colour matched, the display kept; where the talk starts, ends and breaks."""
    import evdirect
    seconds, sr = 70.0, 48000
    rng = np.random.default_rng(2)
    x = rng.normal(0, 0.001, int(seconds * sr))
    words, t = [], TALK[0]
    while t < TALK[3] - 0.5:
        if TALK[1] - 0.5 < t < TALK[2]:
            t = TALK[2]
        i = int(t * sr)
        x[i:i + int(0.4 * sr)] += rng.normal(0, 0.15, int(0.4 * sr)) * np.hanning(int(0.4 * sr))
        words.append({"word": "word", "start": round(t, 3), "end": round(t + 0.4, 3)})
        t += 0.5
    words[1]["word"] = "hello"
    words[6]["word"] = "everyone."
    words[-1]["word"] = "thanks."
    words = [{"word": "testing.", "start": 2.0, "end": 2.4}] + words + [{"word": "right", "start": 66.0, "end": 66.3}]
    x[int(66 * sr):int(66.3 * sr)] += rng.normal(0, 0.15, int(0.3 * sr))
    ref = os.path.join(d, "room.wav")
    with wave.open(ref, "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(sr)
        f.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())
    with open(os.path.join(d, "words.json"), "w") as f:
        json.dump({"words": words}, f)
    cams = [{"file": ref, "duration": seconds, "start": None, "video": None, "video_start": None, "audio_start": None,
             "sync": {"ok": True, "offset": 0.0, "rate": 1.0}}]
    for i, name in enumerate(ROOMS):
        path = os.path.join(d, f"{i}0001.MTS")
        write_room(path, name, seconds)
        p = evdirect.probe(path)
        vs = float(p["video"]["start_time"])
        cams.append({"file": path, "duration": p["duration"], "start": p["start"], "video_start": vs, "audio_start": p["start"],
                     "video": {"codec_type": "video", "width": W, "height": H, "field_order": "progressive", "avg_frame_rate": "30000/1001"},
                     "sync": {"ok": True, "offset": -vs, "rate": 1.0}})
    event = os.path.join(d, "room.json")
    with open(event, "w") as f:
        json.dump({"version": 2, "reference": ref, "cameras": cams}, f)
    shots, tight = os.path.join(d, "shots.json"), os.path.join(d, "tight.json")
    print(tool("plan", event, "-o", shots, "--tight", tight, "--words", os.path.join(d, "words.json"), "--dissolve", "0", "--no-title",
               "--min-shot", "5", "--usual-shot", "7", "--max-shot", "9", "--spread", "0.2", "--slide-hold", "5", "--size", f"{W}x{H}",
               "--start", "0.5", "--end", "69", "--cache", os.path.join(d, "cache")))
    with open(shots) as f:
        plan = json.load(f)
    with open(tight) as f:
        lean = json.load(f)

    # which camera is which, and whether the outline found is the display
    at = {"00001.MTS": "near", "10001.MTS": "wide"}
    name_of = {n: at[os.path.basename(src["files"][0]["file"])] for n, src in plan["sources"].items() if src["kind"] == "camera"}
    out_by = {}
    for n, room in name_of.items():
        g = plan["sources"][n]["grade"][0]
        x0, y0, w, h = ROOMS[room][2]
        o = np.array(g["outline"]) * [W, H] if g["outline"] else np.zeros((1, 2))
        out_by[room] = float(np.abs(np.concatenate([o.min(0) - [x0, y0], o.max(0) - [x0 + w, y0 + h]])).max())
    check("the display is found in both cameras", set(name_of.values()) == set(ROOMS) and max(out_by.values()) <= 5, f"edges off by at most {out_by} pixels")

    def frames(path, at_s):
        r = sh(["ffmpeg", "-v", "error", "-ss", f"{at_s:.3f}", "-i", path, "-frames:v", "5", "-vf", "scale=in_color_matrix=bt709:in_range=tv,format=rgb24",
                "-f", "rawvideo", "-"])
        return np.frombuffer(r.stdout, np.uint8).reshape(-1, H, W, 3).astype(float).mean(0)

    def levels(img, room):
        x0, y0, w, h = ROOMS[room][2]
        return img[140:175, 60:200].reshape(-1, 3).mean(0), img[y0 + 2:y0 + 8, x0 + 10:x0 + w - 10].reshape(-1, 3).mean(0), img[120:170, 255:285].mean()
    got = {}
    for how, extra in (("graded", []), ("plain", ["--no-grade"])):
        out = os.path.join(d, how + ".mp4")
        tool("render", shots, "-o", out, "--work", os.path.join(d, "work"), "--jobs", "4", "--preset", "veryfast", "--crf", "14", *extra)
        first = frames_of(plan)[0]
        for i, s in enumerate(plan["shots"]):
            room = name_of[s["layers"][0]["source"]]
            if s["t1"] - s["t0"] > 3 and (how, room) not in got:
                got[how, room] = levels(frames(out, first[i] / FPS + 1.5), room)
    wall = {k: v[0] for k, v in got.items()}
    say = lambda v: [int(round(q)) for q in v]
    before, after = (float(np.abs(wall[how, "near"] - wall[how, "wide"]).max()) for how in ("plain", "graded"))
    check("the room is as bright and of the same colour in both cameras after matching", before > 35 and after < 12 and wall["graded", "near"].mean() > 90,
          f"wall near {say(wall['plain', 'near'])} to {say(wall['graded', 'near'])}, wide {say(wall['plain', 'wide'])} to {say(wall['graded', 'wide'])}")
    check("dark parts of the room come up with it", got["graded", "near"][2] > 2 * got["plain", "near"][2],
          f"the person in the near camera {got['plain', 'near'][2]:.0f} to {got['graded', 'near'][2]:.0f}")
    white = {k: v[1] for k, v in got.items()}
    check("the display stays as the camera that sees it best filmed it, and the other camera's white is brought to it",
          float(np.abs(white["graded", "near"] - white["plain", "near"]).max()) < 2.5
          and float(np.abs(white["graded", "wide"] - white["plain", "near"]).max()) < 14
          and float(np.abs(white["plain", "wide"] - white["plain", "near"]).max()) > 50,
          f"near {say(white['plain', 'near'])} to {say(white['graded', 'near'])}, wide {say(white['plain', 'wide'])} to {say(white['graded', 'wide'])}")
    check("--no-grade shows the cameras as filmed", float(np.abs(wall["plain", "near"] - np.array(ROOMS["near"][0])).max()) < 5)

    # the tool's own check: the grade is worked out again, and a wrong one is noticed
    video = os.path.join(d, "graded.mp4")
    good = subprocess.run([sys.executable, TOOL, "check", shots, video, "--frames", "10"], capture_output=True, text=True)
    off = json.loads(json.dumps(plan))
    for src in off["sources"].values():
        for g in src.get("grade", []):
            g["room"]["raise"] = [1 + 0.6 * (r - 1) for r in g["room"]["raise"]]
    with open(os.path.join(d, "off.json"), "w") as f:
        json.dump(off, f)
    poor = subprocess.run([sys.executable, TOOL, "check", os.path.join(d, "off.json"), video, "--frames", "10"], capture_output=True, text=True)
    check("'check' passes a graded render and fails one with another grade", good.returncode == 0 and poor.returncode == 1,
          (good.stdout.strip().splitlines() or [good.stderr[-300:]])[-1] + " | planted: " + (poor.stdout.strip().splitlines() or [poor.stderr[-300:]])[-1])

    # before, after, and the break
    left = [(r["why"].split(":")[0], r["t0"], r["t1"]) for r in lean["left_out"]]
    want = [("before the talk", 0.5, TALK[0]), ("a break", TALK[1] + 1, TALK[2] - 1), ("after the talk", TALK[3], 69.0)]
    check("the shorter list leaves out what is before the greeting, the break, and what follows the thanks; the full one points them out",
          [l[0] for l in left] == [w[0] for w in want] and all(abs(l[1] - w[1]) < 1.0 and abs(l[2] - w[2]) < 1.0 for l, w in zip(left, want))
          and not plan["left_out"] and len(plan["could_go"]) == 3, str(left))
    spans = [(s["t0"], s["t1"]) for s in lean["shots"]]
    inside = [r for r in left for a, b in spans if min(b, r[2]) - max(a, r[1]) > 0.05]
    full = sum(s["t1"] - s["t0"] for s in plan["shots"])
    check("none of it is in its shots, and everything else still is", not inside and min(b - a for a, b in spans) > 1.0
          and abs(full - sum(b - a for a, b in spans) - sum(r[2] - r[1] for r in left)) < 0.2, f"{full:.1f} s and {sum(b - a for a, b in spans):.1f} s")


def part_questions(shared, d, *_):
    """Questions after the talk, told from a cluster of questions in the middle of it."""
    import evdirect
    path = os.path.join(d, "segments.json")

    def found(turns, t1=3600.0, words=()):
        with open(path, "w") as f:
            json.dump({"segments": [{"who": "audience", "start": a, "end": a + n} for a, n in turns]}, f)
        return evdirect.question_time(path, list(words), 0.0, t1)
    talk = [(900.0, 9.0), (930.0, 8.0), (1005.0, 7.0), (2000.0, 2.0)]                       # 24 s within two minutes, in mid-talk
    after = [(2700.0 + 70 * k, 8.0) for k in range(10)]
    got = found(talk + after)
    check("question time starts after the talk, not at a cluster of questions in the middle of it",
          got is not None and abs(got[0] - 2700) < 1 and abs(got[1] - after[-1][0] - 8) < 1, str(got))
    words = [(2690.0, 2694.0, "listening."), (2700.6, 2703.0, "Hello,"), (2703.0, 2708.0, "why?")]
    got = found(talk + after, words=words)
    check("it starts where speech starts again after the pause", got is not None and abs(got[0] - (2700.6 - 0.3)) < 0.01, str(got))
    check("no question time where the audience talks as much all the way, or hardly at all",
          found([(100.0 + 200 * k, 6.0) for k in range(17)]) is None and found([(3000.0, 4.0), (3100.0, 5.0)]) is None and found([]) is None)


PARTS = {"questions": part_questions, "cuts": part_cuts,"long": part_long, "soft": part_soft, "inputs": part_inputs, "slides": part_slides, "picture": part_picture, "reading": part_reading,
         "light": part_light}


if __name__ == "__main__":
    sys.exit(main())
