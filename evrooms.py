#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Group recorded events by the room they were held in, from the pictures alone.

    python3 evrooms.py run ROOT --data DIR -o rooms.json     # the four steps below, in order
    python3 evrooms.py list ROOT --data DIR [--inventory DIR] # 1. events, recordings, which files are cameras
    python3 evrooms.py frames --data DIR                      # 2. a few steady, wide frames per camera recording
    python3 evrooms.py match --data DIR                       # 3. features on what stays put, matches, geometry
    python3 evrooms.py cluster --data DIR -o rooms.json       # 4. rooms, confidence, what needs a person's eye
    python3 evrooms.py pictures rooms.json --data DIR -o OUT  # side-by-side pictures of the doubtful pairs

Needs Python 3, numpy, ffmpeg/ffprobe 5.1 or later, and OpenCV 4.5 or later (`pip install opencv-python-headless`).
Read-only on ROOT. Everything it makes goes under DIR, and each step picks up where it stopped.

An event is the highest folder below ROOT that holds video files; folders under it belong to it.
Files of one recording that a camera split (timestamps run on, or a 4 GB file followed by the next
number) count as one recording.

What counts as evidence
  Only things that stay put may say "same room": walls, signs, fittings.
  - Frames of one recording are laid over each other (a camera on a tripod that pans or zooms still
    maps onto itself). A feature counts only if it is found again at its own place in other frames of
    the recording; people and slides on a display are not. A frame with nothing to compare it with
    keeps all its features, and evidence from it is marked and never rated "high" on its own.
  - A match between two events must fit one geometry. Two kinds are measured:
      plane  one flat surface seen in both pictures (one homography); each match must also have
             the size and the turn that the surface's map gives it, which letters, leaves and
             other repeated detail do not unless it is the same detail;
      rigid  separate places that fit one camera move (one fundamental matrix).
  - Where the matches lie matters as much as how many there are. Matches packed into one small patch
    are one object, which could have been carried in (a banner, a lectern, the same slide).
    They never join two events on their own.
  - Only a plane seen widely is strong. Rigid evidence is medium at best: things that were moved
    sideways by different amounts fit a camera move too.
  Each frame pair is rated strong, medium or weak; each pair of events high, medium or low.
  Events are joined into a room on high and medium, which both need a strong frame pair
  with a camera original on at least one side.
  Joins rated medium, and pairs left apart on medium evidence, are listed for a person to check.

Limits
  - Two rooms built and furnished alike cannot be told apart by geometry.
  - No match is not proof of different rooms: two cameras may have seen different walls.
  - Close-ups with no background and dark rooms give nothing to match; such events are listed.
  - A large backdrop carried from venue to venue looks like a wall.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")          # parallel work is done with processes (--jobs)

import argparse
import glob
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np

VIDEO_EXT = {".mts", ".m2ts", ".ts", ".mp4", ".mov", ".mkv", ".m4v", ".avi", ".mpg", ".mxf", ".webm"}
PROJECT_EXT = {".kdenlive", ".mlt", ".prproj", ".fcpxml", ".drp"}
SPLIT_SIZE = int(3.8 * 2**30)       # a file this big, followed by the next number, was split by the camera
FRAME_WIDTH = 1280
GRID = (8, 6)                       # cells used to say how widely matches are spread over a picture

# Thresholds for rating a frame pair (see rate_pair) and an event pair (see rate_events).
T = {
    "contrast": 0.02,        # SIFT contrast threshold: lower finds more, fainter features
    "ratio": 0.85,           # nearest / second nearest descriptor distance
    "min_tentative": 10,     # fewer matches than this are not examined
    "keep_plane": 10,        # a pair is recorded when it has this many matches on one plane ...
    "keep_rigid": 18,        # ... or this many in one rigid geometry
    "strong_plane": (24, 6, 0.08),   # matches, cells, share of the picture: one surface seen widely
    "medium_plane": (16, 3, 0.01),
    "medium_rigid": (30, 8),         # matches, cells: separate places that fit one geometry, not one surface
    "persist": 0.33,         # a feature must be found again in this share of the recording's other frames
    "usable_features": 150,  # a frame with fewer features on static things cannot decide anything
    "dark_level": 28,        # mean brightness (0-255) below which a frame counts as dark
}


def cv():
    try:
        import cv2
    except ImportError:
        sys.exit("evrooms.py needs OpenCV: pip install opencv-python-headless")
    cv2.setNumThreads(1)
    return cv2


def say(*a):
    print(*a, flush=True)


def natural(s):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]


def safe_id(rel):
    return re.sub(r"[^A-Za-z0-9._+-]", "_", rel.replace(os.sep, "__").replace("/", "__"))


def load(path, default=None):
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return default


def save(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


# ---------------------------------------------------------------- 1. list

def probe(path):
    """Container facts for one file, from ffprobe."""
    r = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries",
         "format=format_name,start_time,duration:format_tags:"
         "stream=codec_type,codec_name,width,height,avg_frame_rate,field_order:stream_tags=encoder,handler_name",
         "-of", "json", path], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if r.returncode:
        return {"error": r.stderr.decode(errors="replace").strip()[-200:] or "ffprobe failed"}
    j = json.loads(r.stdout or b"{}")
    fm = j.get("format", {})
    out = {"format": fm.get("format_name", ""), "start": float(fm.get("start_time") or 0),
           "duration": float(fm.get("duration") or 0),
           "tags": {k.lower(): str(v) for k, v in (fm.get("tags") or {}).items()}, "encoders": []}
    for s in j.get("streams", []):
        enc = (s.get("tags") or {}).get("encoder", "")
        if enc:
            out["encoders"].append(enc)
        if s.get("codec_type") == "video" and s.get("width") and "video" not in out:
            num, _, den = (s.get("avg_frame_rate") or "0/1").partition("/")
            fps = float(num) / float(den or 1) if float(den or 1) else 0.0
            out["video"] = {"codec": s.get("codec_name"), "w": s["width"], "h": s["height"], "fps": round(fps, 3),
                            "interlaced": s.get("field_order") in ("tt", "bb", "tb", "bt")}
    return out


def what_is(name, p, projects, stems):
    """camera, export, screen, copy or unknown, and why. Decided from the file's properties;
    'unknown' and the export/screen split are settled later from the pictures."""
    if "video" not in p:
        return "none", p.get("error", "no video stream")
    tags, stem = p["tags"], os.path.splitext(name)[0]
    maker = tags.get("com.apple.quicktime.make") or tags.get("make") or tags.get("com.android.manufacturer")
    other = None
    if "mpegts" in p["format"]:
        return "camera", "transport stream, as camcorders write"
    if maker:
        return "camera", "maker tag: " + maker
    if any(k.startswith("com.android.") for k in tags):
        return "camera", "phone tags"
    if re.search(r"CAEP|MSNV|XAVC", tags.get("compatible_brands", "")):
        return "camera", "camera maker's brand in the file header"
    enc = tags.get("encoder", "")
    if re.match(r"(?i)lavf|handbrake|obs", enc):
        other = "written by " + enc
    elif any(e.startswith("Lavc") for e in p["encoders"]):
        other = "encoded by ffmpeg"
    elif tags.get("major_brand", "").strip() == "isom" or "matroska" in p["format"]:
        other = "generic writer, no camera tags"
    if re.match(r"\d{4}-\d\d-\d\d[ _]\d\d-\d\d-\d\d", name) or re.search(r"(?i)recording|screen", stem):
        return "screen", "named like a screen or meeting recording"
    if stem.lower() in projects:
        return "export", "same name as an editing project"
    if other and stem.lower() in stems:
        return "copy", "re-encoded copy of a camera file of the same name"
    return ("export", other) if other else ("unknown", "no sign either way")


def chain(files):
    """Join the files one recording was split into. files: [(name, size, probe)] in name order."""
    recs = []
    for name, size, p in files:
        v = p["video"]
        last = recs[-1] if recs else None
        if last:
            pn, ps, pp = last[-1]
            same = pp["video"] == v and os.path.splitext(pn)[1].lower() == os.path.splitext(name)[1].lower()
            if "mpegts" in p["format"]:
                runs_on = abs(p["start"] - (pp["start"] + pp["duration"])) < 1.0
            else:
                a, b = re.findall(r"\d+", pn), re.findall(r"\d+", name)
                runs_on = bool(a and b and int(b[-1]) == int(a[-1]) + 1 and ps >= SPLIT_SIZE)
            if same and runs_on:
                last.append((name, size, p))
                continue
        recs.append([(name, size, p)])
    return recs


def inventory_roles(folder, ev):
    """What an inventory of the event folder (evfolder.py) says each file is, if there is one."""
    if not folder:
        return {}
    for name in (safe_id(ev), ev.replace(os.sep, "__")):
        j = load(os.path.join(folder, name + ".json"))
        if j:
            kind = {"camera": "camera", "screen": "screen", "derived": "export"}
            return {f: (kind[r["role"]], "inventory: " + "; ".join(r.get("why") or [r["role"]])[:120])
                    for r in j.get("recordings", []) if r.get("role") in kind for f in r.get("files", [])}
    return {}


def cmd_list(root, data, mirror=None, inventory=None):
    root = os.path.abspath(root)
    os.makedirs(data, exist_ok=True)
    cache_path = os.path.join(data, "probe.json")
    cache = load(cache_path, {})
    folders = {}
    for d, subs, names in os.walk(root):
        subs[:] = sorted((x for x in subs if x.lower() != "k3d"), key=natural)      # k3d: this project's own results
        vids = sorted((n for n in names if os.path.splitext(n)[1].lower() in VIDEO_EXT), key=natural)
        if vids:
            proj = {os.path.splitext(n)[0].lower() for n in names if os.path.splitext(n)[1].lower() in PROJECT_EXT}
            folders[os.path.relpath(d, root)] = (vids, proj)
    events = {}
    for rel in sorted(folders, key=natural):
        parts, ev = rel.split(os.sep), rel
        for k in range(1, len(parts)):
            if os.sep.join(parts[:k]) in folders:
                ev = os.sep.join(parts[:k])
                break
        events.setdefault(ev, []).append(rel)
    out, fresh = [], 0
    for ev in sorted(events, key=natural):
        recs, skipped = [], []
        known = inventory_roles(inventory, ev)
        for rel in events[ev]:
            vids, proj = folders[rel]
            probed = []
            for n in vids:
                path = os.path.join(root, rel, n)
                try:
                    st = os.stat(path)
                except OSError as e:
                    skipped.append({"file": os.path.join(rel, n), "why": str(e)})
                    continue
                key = f"{os.path.join(rel, n)}|{st.st_size}|{int(st.st_mtime)}"
                if key not in cache:
                    cache[key] = probe(path)
                    fresh += 1
                    if fresh % 50 == 0:
                        save(cache_path, cache)
                        say(f"  probed {fresh} files")
                probed.append((n, st.st_size, cache[key]))
            cam_stems = set()
            kinds = {}
            for n, size, p in probed:          # cameras first, so copies of them can be told
                k, why = what_is(n, p, proj, set())
                if k == "camera":
                    cam_stems.add(os.path.splitext(n)[0].lower())
            for n, size, p in probed:
                kinds[n] = what_is(n, p, proj, cam_stems)
                said = known.get(os.path.relpath(os.path.join(rel, n), ev).replace(os.sep, "/"))
                if said and "video" in p and kinds[n][0] != "copy":
                    kinds[n] = said
            for kind in ("camera", "unknown", "export", "screen"):
                group = [(n, s, p) for n, s, p in probed if kinds[n][0] == kind]
                for files in (chain(group) if kind == "camera" else [[f] for f in group]):
                    v = files[0][2]["video"]
                    fl = []
                    for n, size, p in files:
                        path = os.path.join(root, rel, n)
                        if mirror:
                            alt = os.path.join(mirror, rel, n)
                            if os.path.isfile(alt) and os.path.getsize(alt) == size:
                                path = alt
                        fl.append({"name": n, "path": path, "duration": round(p["duration"], 3)})
                    recs.append({"kind": kind, "why": kinds[files[0][0]][1], "folder": rel, "files": fl,
                                 "duration": round(sum(f["duration"] for f in fl), 3),
                                 "w": v["w"], "h": v["h"], "fps": v["fps"], "interlaced": v["interlaced"]})
            for n, size, p in probed:
                if kinds[n][0] in ("none", "copy"):
                    skipped.append({"file": os.path.join(rel, n), "why": kinds[n][1]})
        for i, r in enumerate(recs):
            r["id"] = f"r{i + 1:02d}"
        out.append({"event": ev.replace(os.sep, "/"), "id": safe_id(ev), "recordings": recs, "skipped": skipped})
    save(cache_path, cache)
    save(os.path.join(data, "recordings.json"), {"root": root, "events": out})
    for e in out:
        n = {}
        for r in e["recordings"]:
            n[r["kind"]] = n.get(r["kind"], 0) + 1
        say(f"{e['event']:<50} " + ", ".join(f"{v} {k}" for k, v in sorted(n.items())))
    say(f"{len(out)} events, {sum(len(e['recordings']) for e in out)} recordings -> {data}/recordings.json")


# ---------------------------------------------------------------- 2. frames

def grab(path, t, tmp, interlaced):
    """Three frames half a second apart starting at t. Seeking reads only a few megabytes."""
    for f in glob.glob(os.path.join(tmp, "c*.jpg")):
        os.remove(f)
    vf = (("yadif=0:-1:1," if interlaced else "") + f"scale='min({FRAME_WIDTH},iw)':-2:flags=area,"
          "select='isnan(prev_selected_t)+gte(t-prev_selected_t\\,0.45)',format=yuvj420p")
    try:
        # a small probe: camcorder files carry an empty subtitle stream that otherwise costs 5 MB of reading
        subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-y", "-probesize", "1000000", "-analyzeduration", "1000000",
                        "-ss", f"{max(0.0, t):.3f}", "-i", path,
                        "-map", "0:v:0", "-an", "-sn", "-dn", "-vf", vf, "-fps_mode", "vfr", "-frames:v", "3",
                        "-q:v", "2", "-threads", "2", os.path.join(tmp, "c%d.jpg")],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=180)
    except subprocess.TimeoutExpired:
        return []
    return sorted(glob.glob(os.path.join(tmp, "c*.jpg")))


def look(imgs):
    """Measures of one candidate moment: is the view steady, how much of it has detail, is it a screen."""
    cv2 = cv()
    g = []
    for im in imgs:
        h = max(2, round(im.shape[0] * 640 / im.shape[1]))
        g.append(cv2.cvtColor(cv2.resize(im, (640, h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY))
    mid = g[len(g) // 2]
    H, W = mid.shape
    kp = cv2.FastFeatureDetector_create(threshold=10).detect(mid)
    cells = np.zeros(GRID[::-1], int)
    for k in kp:
        cells[min(GRID[1] - 1, int(k.pt[1] * GRID[1] / H)), min(GRID[0] - 1, int(k.pt[0] * GRID[0] / W))] += 1
    b = mid[:H // 16 * 16, :W // 16 * 16].astype(np.float32).reshape(H // 16, 16, W // 16, 16)
    m = {"level": round(float(mid.mean()), 1), "sharp": round(float(cv2.Laplacian(mid, cv2.CV_32F).var()), 1),
         "cells": int((cells >= 3).sum()), "flat": round(float((b.std(axis=(1, 3)) < 1.0).mean()), 3),
         "steady": None, "moving": 0.0}
    move = None
    if len(g) >= 2:
        a, c = g[0], g[-1]
        d = cv2.absdiff(cv2.GaussianBlur(a, (0, 0), 2), cv2.GaussianBlur(c, (0, 0), 2)) > 10
        m["moving"] = round(float(d.mean()), 3)
        move = d
        p0 = cv2.goodFeaturesToTrack(a, 400, 0.01, 7)
        if p0 is not None and len(p0) >= 20:
            p1, st, _ = cv2.calcOpticalFlowPyrLK(a, c, p0, None, winSize=(21, 21), maxLevel=3)
            back, st2, _ = cv2.calcOpticalFlowPyrLK(c, a, p1, None, winSize=(21, 21), maxLevel=3)
            ok = (st.ravel() == 1) & (st2.ravel() == 1) & (np.linalg.norm((back - p0).reshape(-1, 2), axis=1) < 0.5)
            if ok.sum() >= 15:                      # steady: many corners did not move, nor did the picture as a whole
                step = np.linalg.norm((p1 - p0).reshape(-1, 2)[ok], axis=1)
                (dx, dy), _ = cv2.phaseCorrelate(np.float32(a), np.float32(c), cv2.createHanningWindow((W, H), cv2.CV_32F))
                m["steady"] = bool((step < 0.7).mean() >= 0.35 and np.hypot(dx, dy) < 1.0)
    s = m["cells"] / (GRID[0] * GRID[1]) * (1 - min(0.5, m["moving"]))
    s *= {True: 1.0, False: 0.25, None: 0.6}[m["steady"]] * (0.3 if m["level"] < T["dark_level"] else 1.0)
    m["score"] = round(s, 3)
    return m, mid, move


def budget(recs, cap, per):
    """How many frames each recording gets: more for long ones, at most cap for the event."""
    n = []
    for r in recs:
        d = r["duration"]
        n.append(per or (1 if d < 20 else 2 if d < 180 else 3 if d < 900 else 4 if d < 2400 else 6))
    while sum(n) > cap and max(n) > 1:
        i = max(range(len(n)), key=lambda i: (n[i], -recs[i]["duration"]))
        n[i] -= 1
    if sum(n) > cap:                               # more recordings than the cap: keep an even spread
        keep = set(np.linspace(0, len(n) - 1, cap).round().astype(int).tolist())
        n = [1 if i in keep else 0 for i in range(len(n))]
    return n


def locate(rec, t):
    for f in rec["files"]:
        if t < f["duration"] or f is rec["files"][-1]:
            return f, min(t, max(0.0, f["duration"] - 1.5))
        t -= f["duration"]


def cmd_frames(data, cap=36, per=0, cands=3, pause=0.0, redo=False, only=None):
    cv2 = cv()
    rj = load(os.path.join(data, "recordings.json"))
    if not rj:
        sys.exit("run the list step first")
    tmp = tempfile.mkdtemp(prefix="evrooms_")
    try:
        for e in rj["events"]:
            if only and not any(o in e["event"] for o in only):
                continue
            edir = os.path.join(data, "frames", e["id"])
            done = os.path.join(edir, "frames.json")
            if os.path.exists(done) and not redo:
                continue
            os.makedirs(edir, exist_ok=True)
            cams = [r for r in e["recordings"] if r["kind"] == "camera"]
            source = "camera"
            if not cams:                           # no camera file at all: fall back, and say so
                cams = [r for r in e["recordings"] if r["kind"] in ("unknown", "export")]
                source = "not a camera original"
            counts = budget(cams, cap, per)
            frames, checks, notes = [], [], {}
            t0 = time.time()
            for r, n in zip(cams, counts):
                if not n:
                    continue
                D = r["duration"]
                found = []                         # (slot, measures, picture path, motion mask)
                for slot in range(n if D >= 6 else 1):
                    for c in range(cands if D >= 6 else 1):
                        frac = (slot + (c + 0.5) / cands) / n if D >= 6 else 0.3
                        t = 0.04 * D + 0.92 * D * frac
                        f, tl = locate(r, t)
                        files = grab(f["path"], tl, tmp, r["interlaced"])
                        if pause:
                            time.sleep(pause)
                        imgs = [im for im in (cv2.imread(x) for x in files) if im is not None]
                        if not imgs:
                            notes.setdefault(r["id"], []).append(f"nothing read at {t:.0f} s")
                            continue
                        m, mid, move = look(imgs)
                        m.update(t=round(t, 1), file=f["name"], t_file=round(tl, 1))
                        keep = os.path.join(tmp, f"k{len(found)}.jpg")
                        shutil.copyfile(files[len(files) // 2], keep)
                        found.append((slot, m, keep, move))
                flat = [m["flat"] >= 0.3 for _, m, _, _ in found]
                if r["kind"] != "camera" and found:
                    if sum(flat) > 0.75 * len(found):
                        r["kind"] = "screen"
                        notes.setdefault(r["id"], []).append("pictures are flat like a screen: left out")
                        found = []
                    else:                          # an export: keep the moments that show a camera view
                        found = [x for x, fl in zip(found, flat) if not fl]
                steady = [x for x in found if x[1]["steady"]]
                pool = steady if steady else found
                if found and not steady:
                    notes.setdefault(r["id"], []).append("no steady moment found")
                for slot in sorted({x[0] for x in pool}):
                    best = max((x for x in pool if x[0] == slot), key=lambda x: x[1]["score"])
                    m = best[1]
                    name = f"{r['id']}_{int(round(m['t'] * 10)):07d}.jpg"        # time in tenths of a second
                    shutil.copyfile(best[2], os.path.join(edir, name))
                    if best[3] is not None and m["steady"]:
                        mv = cv2.resize(best[3].astype(np.uint8) * 255, (160, 90), interpolation=cv2.INTER_AREA)
                        cv2.imwrite(os.path.join(edir, name[:-4] + ".move.png"), (mv > 40).astype(np.uint8) * 255)
                    frames.append(dict(m, frame=name, recording=r["id"], source=source))
                    best[1]["kept"] = True
                # a recording with few frames: keep spare moments too, only to tell what stays put
                kept = sum(1 for x in pool if x[1].get("kept"))
                spare = sorted((x for x in pool if not x[1].get("kept")), key=lambda x: -x[1]["score"])
                for x in spare[:max(0, 3 - kept)] if kept else []:
                    name = f"{r['id']}_{int(round(x[1]['t'] * 10)):07d}.chk.jpg"
                    shutil.copyfile(x[2], os.path.join(edir, name))
                    checks.append({"frame": name, "recording": r["id"], "t": x[1]["t"]})
                for x in found:
                    os.remove(x[2])
            save(done, {"event": e["event"], "id": e["id"], "source": source if cams else "none",
                        "recordings": {r["id"]: {"kind": r["kind"], "duration": r["duration"], "folder": r["folder"],
                                                 "first_file": r["files"][0]["name"], "files": len(r["files"])}
                                       for r in e["recordings"]},
                        "notes": notes, "frames": frames, "checks": checks})
            say(f"{e['event']:<50} {len(frames):3d} frames from {sum(1 for c in counts if c)} recordings"
                f" ({source}) in {time.time() - t0:.0f} s")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ---------------------------------------------------------------- 3. match

def sift(gray):
    cv2 = cv()
    kp, d = cv2.SIFT_create(contrastThreshold=T["contrast"]).detectAndCompute(gray, None)
    if d is None or not len(kp):
        return np.zeros((0, 2), np.float32), np.zeros((0, 128), np.float32), np.zeros(0, np.float32), np.zeros((0, 2), np.float32)
    d = np.sqrt(d / np.maximum(d.sum(1, keepdims=True), 1e-9))       # RootSIFT
    return (np.array([k.pt for k in kp], np.float32), d.astype(np.float32),
            np.array([k.response for k in kp], np.float32),
            np.array([(k.size, k.angle) for k in kp], np.float32))      # size in pixels, turn in degrees


def mutual(A, B, ratio):
    """Matches that are each other's nearest, and clearly better than the second nearest. A, B: unit rows."""
    if len(A) < 2 or len(B) < 2:
        return np.zeros((0, 2), int)
    S = A @ B.T
    rows = np.arange(len(A))
    j = S.argmax(1)
    s1 = S[rows, j]
    ok = S.argmax(0)[j] == rows
    S[rows, j] = -2
    s2 = S.max(1)
    ok &= np.sqrt(np.maximum(0, 2 - 2 * s1)) < ratio * np.sqrt(np.maximum(0, 2 - 2 * s2))
    return np.stack([rows[ok], j[ok]], 1)


def spread(p, wh):
    """Share of the picture inside the hull of the points, and how many grid cells hold one."""
    cv2 = cv()
    area = cv2.contourArea(cv2.convexHull(p.astype(np.float32))) / float(wh[0] * wh[1]) if len(p) >= 3 else 0.0
    cx = np.minimum(GRID[0] - 1, (p[:, 0] * GRID[0] / wh[0]).astype(int))
    cy = np.minimum(GRID[1] - 1, (p[:, 1] * GRID[1] / wh[1]).astype(int))
    return area, len(set(zip(cx.tolist(), cy.tolist())))


def sane(H, p):
    """A homography a real surface could give: no mirror image, no collapse, at the matched points."""
    w = H[2, 0] * p[:, 0] + H[2, 1] * p[:, 1] + H[2, 2]
    if np.any(np.abs(w) < 1e-9) or np.any(w > 0) and np.any(w < 0):
        return False
    d = np.linalg.det(H) / w**3                     # local change of area
    return bool(np.all(d > 0.01) and np.all(d < 100))


def one_per_place(q):
    """Keep one match per place (3 pixels) in each picture. q: rows of xa, ya, xb, yb."""
    keep, seen_a, seen_b = [], set(), set()
    for i, r in enumerate((q / 3).astype(int).tolist()):
        a, b = (r[0], r[1]), (r[2], r[3])
        if a not in seen_a and b not in seen_b:
            seen_a.add(a), seen_b.add(b), keep.append(i)
    return q[keep]


def pair_rows(xa, sa, xb, sb):
    """Rows of xa, ya, xb, yb, log2 of the size ratio, turn in degrees for matched features."""
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.nan_to_num(np.log2(sb[:, 0] / sa[:, 0]), nan=0.0, posinf=0.0, neginf=0.0)
    return np.hstack([xa, xb, ratio[:, None], (sb[:, 1] - sa[:, 1])[:, None]]).astype(np.float32)


def fits(H, q, size=1.0, turn=30.0):
    """Which matches agree with the surface's map H in size and turn as well as in place.
    A feature that H shrinks to half must be half as big in the other picture, and turned as H
    turns it. Letters, leaves and other repeated detail fail this unless it is the same detail."""
    x, y = q[:, 0].astype(np.float64), q[:, 1].astype(np.float64)
    w = H[2, 0] * x + H[2, 1] * y + H[2, 2]
    u, v = (H[0, 0] * x + H[0, 1] * y + H[0, 2]) / w, (H[1, 0] * x + H[1, 1] * y + H[1, 2]) / w
    ux, uy = (H[0, 0] - H[2, 0] * u) / w, (H[0, 1] - H[2, 1] * u) / w
    vx, vy = (H[1, 0] - H[2, 0] * v) / w, (H[1, 1] - H[2, 1] * v) / w
    scale = 0.5 * np.log2(np.maximum(np.abs(ux * vy - uy * vx), 1e-12))
    away = (q[:, 5] - np.degrees(np.arctan2(vx, ux)) + 180.0) % 360.0 - 180.0
    return (np.abs(q[:, 4] - scale) < size) & (np.abs(away) < turn)


def grow(H, fa, fb, tol=3.0, like=0.85):
    """More matches for a surface once its homography is known: every feature of picture a that H
    sends onto a feature of picture b that looks the same. The place is fixed by H, so matches the
    nearest-neighbour test threw out (plain or repeated detail) can be taken."""
    cv2 = cv()
    (XA, DA, SA), (XB, DB, SB) = fa, fb
    if not len(XA) or not len(XB):
        return np.zeros((0, 6), np.float32)
    p = np.nan_to_num(cv2.perspectiveTransform(XA[None].astype(np.float32), H.astype(np.float64))[0], nan=1e9, posinf=1e9, neginf=-1e9)
    ia, ib, sc = [], [], []
    for k in range(0, len(XA), 400):
        rows, cols = np.nonzero(((p[k:k + 400, None, :] - XB[None]) ** 2).sum(-1) < tol * tol)
        if len(rows):
            sim = np.einsum("ij,ij->i", DA[k + rows], DB[cols])
            ok = sim > like
            ia += (k + rows[ok]).tolist()
            ib += cols[ok].tolist()
            sc += sim[ok].tolist()
    used_a, used_b, ka, kb = set(), set(), [], []
    for k in np.argsort(-np.array(sc)):
        if ia[k] not in used_a and ib[k] not in used_b:
            used_a.add(ia[k]), used_b.add(ib[k]), ka.append(ia[k]), kb.append(ib[k])
    return pair_rows(XA[ka], SA[ka], XB[kb], SB[kb]) if ka else np.zeros((0, 6), np.float32)


def geometry(q, wha, whb, overlay=False, fa=None, fb=None):
    """Evidence that the matches q (rows as pair_rows makes them) show the same fixed things.
    None if there is none. fa, fb: all features (places, descriptors, size and turn) of the two
    pictures, to grow each surface found."""
    cv2 = cv()
    same_place = 0
    if overlay and tuple(wha) == tuple(whb):        # burnt-in titles and logos sit at the same pixels
        still = np.abs(q[:, :2] - q[:, 2:4]).max(1) < 2.5
        same_place = int(still.sum())
        q = q[~still]
    q = one_per_place(q) if len(q) else np.zeros((0, 6), np.float32)
    n = len(q)
    if n < T["min_tentative"]:
        return None
    left, planes = np.ones(n, bool), []
    sized = fa is not None and bool(fa[2][:, 0].any()) and bool(fb[2][:, 0].any())     # features made with their size
    for _ in range(4):
        idx = np.flatnonzero(left)
        if len(idx) < 8:
            break
        H, m = cv2.findHomography(q[idx, :2], q[idx, 2:4], cv2.USAC_MAGSAC, 3.0, maxIters=2000, confidence=0.999)
        if H is None:
            break
        P = q[idx[m.ravel() > 0]]
        if len(P) < 8 or not sane(H, P[:, :2]):
            break
        if fa is not None:
            G = grow(H, fa, fb)
            if overlay and len(G) and tuple(wha) == tuple(whb):
                G = G[np.abs(G[:, :2] - G[:, 2:4]).max(1) >= 2.5]
            if len(G):
                Q = one_per_place(np.vstack([P, G]))
                H2, m2 = cv2.findHomography(Q[:, :2], Q[:, 2:4], cv2.USAC_MAGSAC, 3.0, maxIters=2000, confidence=0.999)
                if H2 is not None and m2.sum() >= len(P) and sane(H2, Q[m2.ravel() > 0][:, :2]):
                    H, P = H2, Q[m2.ravel() > 0]
        if sized:
            P = P[fits(H, P)]
        if len(P) >= 8:
            planes.append(P)
        proj = cv2.perspectiveTransform(q[None, :, :2], H.astype(np.float64))[0]
        left &= ~(np.abs(np.nan_to_num(proj, nan=1e9) - q[:, 2:4]).max(1) < 4.0)
    U = one_per_place(np.vstack([q] + planes))
    rigid, F = np.zeros((0, 6), np.float32), None
    if len(U) >= 16:
        F, m = cv2.findFundamentalMat(U[:, :2], U[:, 2:4], cv2.USAC_MAGSAC, 1.5, 0.999, 5000)
        if F is not None and m is not None and F.shape == (3, 3):
            rigid = U[m.ravel() > 0]
        else:
            F = None

    def on_f(P):                                    # share of a surface's matches that fit the rigid geometry
        a = np.hstack([P[:, :2], np.ones((len(P), 1))]).astype(np.float64)
        b = np.hstack([P[:, 2:4], np.ones((len(P), 1))]).astype(np.float64)
        la, lb = a @ F.T, b @ F                     # epipolar lines in b and in a
        e = np.abs((b * la).sum(1))
        d = np.maximum(e / np.maximum(np.hypot(la[:, 0], la[:, 1]), 1e-12), e / np.maximum(np.hypot(lb[:, 0], lb[:, 1]), 1e-12))
        return float((d < 2.5).mean())

    def measure(P):
        if not len(P):
            return {"n": 0, "cells": 0, "area": 0.0}
        (aa, ca), (ab, cb) = spread(P[:, :2], wha), spread(P[:, 2:4], whb)
        return {"n": int(len(P)), "cells": int(min(ca, cb)), "area": round(float(min(aa, ab)), 4)}

    best = max(planes, key=len) if planes else np.zeros((0, 6), np.float32)
    ev = {"tentative": int(n), "same_place": same_place, "plane": measure(best), "rigid": measure(rigid)}
    ev["rigid"]["planes"] = sum(1 for P in planes if on_f(P) >= 0.7) if F is not None else 0
    if ev["rigid"]["n"] < max(T["keep_rigid"], 0.25 * len(U)):
        ev["rigid"] = {"n": 0, "cells": 0, "area": 0.0, "planes": 0}      # no more than chance gives
    if ev["plane"]["n"] < T["keep_plane"] and not ev["rigid"]["n"]:
        return None
    show = rigid if ev["rigid"]["n"] > ev["plane"]["n"] else best
    if len(show) > 60:
        show = show[np.linspace(0, len(show) - 1, 60).astype(int)]
    ev["points"] = show[:, :4].round().astype(int).tolist()
    return ev


def confirm(xa, da, xb, db, H):
    """Which features of picture a are found again in picture b at the place H sends them to."""
    cv2 = cv()
    out = np.zeros(len(xa), bool)
    if not len(xa) or not len(xb):
        return out
    p = cv2.perspectiveTransform(xa[None].astype(np.float32), H)[0]
    for s in range(0, len(xa), 400):
        d2 = ((p[s:s + 400, None, :] - xb[None]) ** 2).sum(-1)
        rows, cols = np.nonzero(d2 < 9.0)
        if len(rows):
            like = np.einsum("ij,ij->i", da[s + rows], db[cols]) > 0.8
            out[s + np.unique(rows[like])] = True
    return out


def in_view(x, H, wh, edge=8):
    """Which points of one picture fall inside the other picture when H lays them over it."""
    if not len(x):
        return np.zeros(0, bool)
    p = np.nan_to_num(cv().perspectiveTransform(x[None].astype(np.float32), H)[0], nan=-1e9)
    return (p[:, 0] >= edge) & (p[:, 0] < wh[0] - edge) & (p[:, 1] >= edge) & (p[:, 1] < wh[1] - edge)


def persistent(feats, shapes):
    """For the frames of one recording: which features stay put through the recording.
    A tripod camera that pans or zooms still maps onto itself, so its frames can be laid over each
    other; a feature counts as fixed when it is found again, at its own place, in enough of the
    other frames that show its place. People and slides are not. Two frames are laid over each other
    only on a wide match: one object that both show (a banner, a lectern) does not tie two views.
    Returns one array per frame: 1 fixed, 0 not fixed, -1 nothing known (no other frame shows the
    place); None for a frame that could not be laid over any other."""
    cv2 = cv()
    n = len(feats)
    votes = [np.zeros(len(f[0]), int) for f in feats]
    seen = [np.zeros(len(f[0]), int) for f in feats]
    for i in range(n):
        for j in range(i + 1, n):
            if shapes[i] != shapes[j]:
                continue
            (xi, di), (xj, dj) = feats[i][:2], feats[j][:2]
            m = mutual(di, dj, 0.8)
            if len(m) < 25:
                continue
            pi, pj = xi[m[:, 0]], xj[m[:, 1]]
            H, inl = cv2.findHomography(pi, pj, cv2.USAC_MAGSAC, 2.5, maxIters=2000, confidence=0.999)
            if H is None or inl.sum() < 25:
                continue                            # the camera was moved, or too little to go on
            k, wh = inl.ravel() > 0, shapes[i][::-1]
            (ai, ci), (aj, cj) = spread(pi[k], wh), spread(pj[k], wh)
            if min(ci, cj) < 5 or min(ai, aj) < 0.04 or not sane(H, pi[k]):
                continue                            # another view with one object in common
            Hi = np.linalg.inv(H)
            votes[i] += confirm(xi, di, xj, dj, H)
            votes[j] += confirm(xj, dj, xi, di, Hi)
            seen[i] += in_view(xi, H, wh)
            seen[j] += in_view(xj, Hi, wh)
    out = []
    for v, k in zip(votes, seen):
        if not k.any():
            out.append(None)
        else:
            out.append(np.where(k > 0, (v >= np.maximum(1, np.ceil(T["persist"] * k))).astype(int), -1))
    return out


def features_of_event(args):
    """Features on fixed things for every frame of one event. Cached per frame."""
    data, eid, max_features = args
    cv2 = cv()
    fj = load(os.path.join(data, "frames", eid, "frames.json"))
    odir = os.path.join(data, "feat", eid)
    os.makedirs(odir, exist_ok=True)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    made = 0
    for rid in sorted({f["recording"] for f in fj["frames"]}):
        fr = [f for f in fj["frames"] if f["recording"] == rid]
        if all(os.path.exists(os.path.join(odir, f["frame"][:-4] + ".npz")) for f in fr):
            continue                                # kept from an earlier run
        extra = [c for c in fj.get("checks", []) if c["recording"] == rid]
        imgs = [cv2.imread(os.path.join(data, "frames", eid, f["frame"]), cv2.IMREAD_GRAYSCALE) for f in fr + extra]
        feats = [sift(clahe.apply(g)) for g in imgs]
        fixed = persistent(feats, [g.shape for g in imgs])
        for f, g, (xy, d, resp, st), fx in zip(fr, imgs, feats, fixed):
            h, w = g.shape
            n_all = len(xy)
            ok = (xy[:, 0] >= 6) & (xy[:, 0] < w - 6) & (xy[:, 1] >= 6) & (xy[:, 1] < h - 6)
            stay = fx > 0 if fx is not None else np.zeros(n_all, bool)
            unknown = fx < 0 if fx is not None else np.ones(n_all, bool)
            if unknown.any():                       # nothing to compare with: all there is is what moved within a second
                p = os.path.join(data, "frames", eid, f["frame"][:-4] + ".move.png")
                if os.path.exists(p):
                    mv = cv2.resize(cv2.imread(p, cv2.IMREAD_GRAYSCALE), (w, h), interpolation=cv2.INTER_NEAREST)
                    mv = cv2.dilate(mv, np.ones((15, 15), np.uint8))
                    unknown &= mv[np.minimum(h - 1, xy[:, 1].astype(int)), np.minimum(w - 1, xy[:, 0].astype(int))] == 0
            checked = bool((stay & ok).sum() >= 0.5 * max(1, ((stay | unknown) & ok).sum())) and fx is not None
            ok &= stay | unknown
            xy, d, resp, st = xy[ok], d[ok], resp[ok], st[ok]
            top = np.argsort(-resp)[:max_features]
            np.savez(os.path.join(odir, f["frame"][:-4] + ".npz"), xy=xy[top], st=st[top],
                     d=np.clip(d[top] * 512, 0, 255).astype(np.uint8), wh=np.array([w, h]), n_all=n_all,
                     masked=1.0 - float(ok.mean()) if n_all else 0.0, checked=checked)
            made += 1
    return eid, made


_FEAT, _TODO = None, None


def _match_row(i):
    fi, out = _FEAT[i], []
    for j in _TODO[i]:
        fj = _FEAT[j]
        m = mutual(fi["d"], fj["d"], T["ratio"])
        if len(m) < T["min_tentative"]:
            continue
        ev = geometry(pair_rows(fi["xy"][m[:, 0]], fi["st"][m[:, 0]], fj["xy"][m[:, 1]], fj["st"][m[:, 1]]),
                      fi["wh"], fj["wh"], overlay=fi["source"] != "camera" or fj["source"] != "camera",
                      fa=(fi["xy"], fi["d"], fi["st"]), fb=(fj["xy"], fj["d"], fj["st"]))
        if ev:
            ev["a"], ev["b"] = fi["key"], fj["key"]
            out.append(ev)
    return out


def cmd_match(data, jobs=8, max_features=3000):
    import multiprocessing as mp
    global _FEAT, _TODO
    ctx = mp.get_context("fork")
    eids = sorted(os.path.basename(os.path.dirname(p)) for p in glob.glob(os.path.join(data, "frames", "*", "frames.json")))
    t0 = time.time()
    with ctx.Pool(jobs) as pool:
        for eid, made in pool.imap_unordered(features_of_event, [(data, e, max_features) for e in eids]):
            if made:
                say(f"  features: {eid} ({made} frames)")
    feats = []
    for eid in eids:
        fj = load(os.path.join(data, "frames", eid, "frames.json"))
        for f in fj["frames"]:
            z = np.load(os.path.join(data, "feat", eid, f["frame"][:-4] + ".npz"))
            d = z["d"].astype(np.float32)
            d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
            feats.append({"key": eid + "/" + f["frame"], "event": eid, "recording": f["recording"],
                          "source": f.get("source", "camera"), "xy": z["xy"], "d": d, "wh": z["wh"].tolist(),
                          "st": z["st"] if "st" in z.files else np.zeros((len(d), 2), np.float32),
                          "n_all": int(z["n_all"]), "masked": float(z["masked"]), "checked": bool(z["checked"])})
    _FEAT = feats
    _TODO = [[j for j in range(i + 1, len(feats))
              if (feats[j]["event"], feats[j]["recording"]) != (feats[i]["event"], feats[i]["recording"])]
             for i in range(len(feats))]
    n_pairs = sum(len(t) for t in _TODO)
    say(f"features ready in {time.time() - t0:.0f} s: {len(feats)} frames, {n_pairs} frame pairs to compare")
    pairs, t0, done = [], time.time(), 0
    with ctx.Pool(jobs) as pool:
        for out in pool.imap_unordered(_match_row, range(len(feats)), chunksize=1):
            pairs.extend(out)
            done += 1
            if done % 100 == 0:
                say(f"  {done}/{len(feats)} frames compared, {len(pairs)} pairs with evidence, {time.time() - t0:.0f} s")
    save(os.path.join(data, "pairs.json"),
         {"frames": [{"key": f["key"], "event": f["event"], "recording": f["recording"], "source": f["source"],
                      "features": int(len(f["xy"])), "features_before_mask": f["n_all"],
                      "dropped": round(f["masked"], 3), "checked_over_time": f["checked"], "wh": f["wh"]} for f in feats],
          "pairs": sorted(pairs, key=lambda e: (e["a"], e["b"]))})
    say(f"{len(pairs)} frame pairs with evidence, {time.time() - t0:.0f} s -> {data}/pairs.json")


# ---------------------------------------------------------------- 4. cluster

def rate_pair(e):
    """strong, medium or weak, a number from 0 to 1, and the reason in words.
    Only one surface seen widely is strong. Separate places that fit one geometry are medium at
    best: things moved sideways by different amounts fit a geometry too."""
    p, r = e["plane"], e["rigid"]
    sp, mp_, mr = T["strong_plane"], T["medium_plane"], T["medium_rigid"]
    wide = r["n"] >= mr[0] and r["cells"] >= mr[1]
    if p["n"] >= sp[0] and p["cells"] >= sp[1] and p["area"] >= sp[2]:
        level = "strong"
    elif wide or p["n"] >= mp_[0] and p["cells"] >= mp_[1] and p["area"] >= mp_[2]:
        level = "medium"
    else:
        level = "weak"
    score = round(max(min(1.0, p["n"] / 40) * min(1.0, p["cells"] / 8),
                      0.5 * min(1.0, r["n"] / 60) * min(1.0, r["cells"] / 12)), 2)
    why = (f"{p['n']} matches on one surface, over {p['cells']} of {GRID[0] * GRID[1]} cells "
           f"and {100 * p['area']:.0f}% of the picture")
    if r["n"] > p["n"] and (r["planes"] >= 2 or wide):
        why += (f"; {r['n']} " + (f"on {r['planes']} surfaces " if r["planes"] >= 2 else "") +
                f"in one geometry, over {r['cells']} cells")
    if level != "strong":
        if wide and r["n"] > p["n"]:
            why += ": separate places agree, but things that were moved can do that too"
        else:
            why += ": could be one object" if p["cells"] < 3 else ": too little to be sure"
    return level, score, why


def rate_events(prs):
    """prs: rated frame pairs between two events -> high, medium, low.
    Joining needs at least one strong frame pair; high needs the evidence to repeat in other frames.
    Two finished videos or screen recordings never join on their own: a title card, a slide or a
    program's window fills the picture like a wall."""
    good = [p for p in prs if p["level"] in ("strong", "medium")]
    strong = [p for p in prs if p["level"] == "strong" and "neither side is a camera" not in p.get("note", "")]
    sure = [p for p in strong if "could not be checked" not in p.get("note", "")]
    fa, fb = {p["a"] for p in good}, {p["b"] for p in good}
    if sure and len(good) >= 3 and len(fa) >= 2 and len(fb) >= 2:
        return "high"
    if strong:
        return "medium"
    return "low" if prs else None


def cmd_cluster(data, out_path):
    pj = load(os.path.join(data, "pairs.json"))
    if not pj:
        sys.exit("run the match step first")
    frames = {f["key"]: f for f in pj["frames"]}
    names, info = {}, {}
    for p in sorted(glob.glob(os.path.join(data, "frames", "*", "frames.json"))):
        fj = load(p)
        names[fj["id"]] = fj["event"]
        info[fj["id"]] = fj
    between, inside = {}, []
    for e in pj["pairs"]:
        level, score, why = rate_pair(e)
        a, b = frames[e["a"]], frames[e["b"]]
        rec = {"a": e["a"], "b": e["b"], "level": level, "score": score, "why": why, "plane": e["plane"],
               "rigid": e["rigid"], "points": e["points"]}
        notes = []
        if a["source"] != "camera" and b["source"] != "camera":
            notes.append("neither side is a camera original")
        elif a["source"] != "camera" or b["source"] != "camera":
            notes.append("one side is not a camera original")
        if not (a["checked_over_time"] and b["checked_over_time"]):
            notes.append("one side could not be checked for things that move")
        if notes:
            rec["note"] = "; ".join(notes)
        if a["event"] == b["event"]:
            inside.append(rec)
        else:
            between.setdefault((a["event"], b["event"]), []).append(rec)
    order = {"strong": 0, "medium": 1, "weak": 2}
    links = {}

    def part(eid, recs):
        """Share of an event's filmed time (of the recordings frames were taken from) that recs hold."""
        rec = info[eid]["recordings"]
        have = {f["recording"] for f in info[eid]["frames"]}
        total = sum(rec[r]["duration"] for r in have)
        return round(sum(rec[r]["duration"] for r in recs if r in have) / total, 2) if total else 0.0
    for k, prs in between.items():
        prs.sort(key=lambda p: (order[p["level"]], -p["score"]))
        recs = [sorted({frames[p[side]]["recording"] for p in prs if p["level"] != "weak"}) for side in ("a", "b")]
        links[k] = {"level": rate_events(prs), "pairs": prs, "recs": recs, "part": [part(k[0], recs[0]), part(k[1], recs[1])]}

    # rooms: join on high and medium
    parent = {e: e for e in names}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for (a, b), l in sorted(links.items(), key=lambda kv: kv[1]["level"] != "high"):
        if l["level"] in ("high", "medium"):
            parent[find(a)] = find(b)

    # views: recordings tied together by pictures alone, to see what an event's own unity is carrying
    rp = {}

    def rfind(x):
        rp.setdefault(x, x)
        while rp[x] != x:
            rp[x] = rp[rp[x]]
            x = rp[x]
        return x
    for rec in inside + [p for l in links.values() if l["level"] in ("high", "medium") for p in l["pairs"]]:
        if rec["level"] != "weak":
            a, b = frames[rec["a"]], frames[rec["b"]]
            rp[rfind((a["event"], a["recording"]))] = rfind((b["event"], b["recording"]))

    def brief(p, with_points=True):
        d = {"frames": [p["a"], p["b"]], "level": p["level"], "score": p["score"], "why": p["why"]}
        if "note" in p:
            d["note"] = p["note"]
        if with_points:
            d["points"] = p["points"]
        return d

    usable = {}
    for eid, fj in info.items():
        fs = [frames[eid + "/" + f["frame"]] for f in fj["frames"] if eid + "/" + f["frame"] in frames]
        good = [f for f in fs if f["features"] >= T["usable_features"]]
        dark = [f for f in fj["frames"] if f["level"] < T["dark_level"]]
        usable[eid] = {"frames": len(fs), "usable_frames": len(good), "dark_frames": len(dark),
                       "source": fj.get("source", "camera"),
                       "features_median": int(np.median([f["features"] for f in fs])) if fs else 0}

    groups = {}
    for e in names:
        groups.setdefault(find(e), []).append(e)
    rooms, no_room, uncertain = [], [], []
    for members in sorted(groups.values(), key=lambda m: (-len(m), natural(names[min(m, key=lambda e: natural(names[e]))]))):
        members.sort(key=lambda e: natural(names[e]))
        if len(members) == 1 and not usable[members[0]]["frames"]:
            kinds = sorted({r["kind"] for r in info[members[0]]["recordings"].values()})
            no_room.append({"event": names[members[0]],
                            "why": "no camera pictures (" + (", ".join(kinds) or "nothing readable") + " only)"})
            continue
        inl = sorted(((k, l) for k, l in links.items() if k[0] in members and k[1] in members
                      and l["level"] in ("high", "medium")), key=lambda kv: (kv[1]["level"] != "high", -kv[1]["pairs"][0]["score"]))
        tp = {e: e for e in members}

        def tfind(x):
            while tp[x] != x:
                x = tp[x]
            return x
        tree = []
        for (a, b), l in inl:                       # strongest links first: the tree's weakest link is the room's
            if tfind(a) != tfind(b):
                tp[tfind(a)] = tfind(b)
                tree.append(((a, b), l))
        conf = "one event" if len(members) == 1 else ("high" if all(l["level"] == "high" for _, l in tree) else "medium")
        views = {}
        for (ev, rec), _ in list(rp.items()):
            if ev in members:
                views.setdefault(rfind((ev, rec)), set()).add(ev)
        shared = [v for v in views.values() if len(v) >= 2]
        through = sorted(names[e] for e in members if sum(1 for v in shared if e in v) >= 2) if len(shared) >= 2 else []
        room = {"room": f"room-{len(rooms) + 1:02d}", "events": [names[e] for e in members], "confidence": conf,
                "links": [{"events": [names[a], names[b]], "level": l["level"],
                           "frame_pairs": {lv: sum(1 for p in l["pairs"] if p["level"] == lv) for lv in order},
                           "recordings": {names[a]: l["recs"][0], names[b]: l["recs"][1]},
                           "share_of_filmed_time": {names[a]: l["part"][0], names[b]: l["part"][1]},
                           "best": brief(l["pairs"][0], False)} for (a, b), l in inl],
                "evidence": [dict(brief(l["pairs"][0]), events=[names[a], names[b]]) for (a, b), l in tree],
                "pictures": {names[e]: usable[e] for e in members}}
        if through:
            room["joined_through"] = through
            uncertain.append({"events": room["events"], "why": "this room is held together by " + ", ".join(through) +
                              ": its cameras match different events. If that event used two rooms, this is two rooms.",
                              "room": room["room"]})
        for (a, b), l in tree:
            small = [f"{names[e]} (recordings {', '.join(l['recs'][i])}: {100 * l['part'][i]:.0f}% of its filmed time)"
                     for i, e in enumerate((a, b)) if l["part"][i] < 0.34]
            if small:
                uncertain.append(dict(brief(l["pairs"][0]), events=[names[a], names[b]], room=room["room"],
                                      why="joined, but only a part shows it: " + "; ".join(small) +
                                          ". A folder may hold two rooms, or a recording may be filed in the wrong one"))
            if l["level"] == "medium":
                uncertain.append(dict(brief(l["pairs"][0]), events=[names[a], names[b]], room=room["room"],
                                      why="joined on few pictures (" + l["pairs"][0]["why"] + "): please confirm"))
        if len(members) == 1:
            u = usable[members[0]]
            if u["usable_frames"] < 2:
                uncertain.append({"events": [names[members[0]]], "room": room["room"],
                                  "why": f"the pictures cannot decide: {u['usable_frames']} of {u['frames']} frames show enough "
                                         f"fixed detail ({u['dark_frames']} dark)"})
        rooms.append(room)
    room_of = {e: r["room"] for r in rooms for e in r["events"]}
    for (a, b), l in sorted(links.items(), key=lambda kv: -kv[1]["pairs"][0]["score"]):
        p = l["pairs"][0]
        if find(a) != find(b) and l["level"] == "low" and (p["level"] == "medium" or p["plane"]["n"] >= T["medium_plane"][0]):
            both = "neither is a camera original, so this could be a title, a slide or a window; " if p["level"] == "strong" else ""
            uncertain.append(dict(brief(p), events=[names[a], names[b]],
                                  rooms=[room_of.get(names[a]), room_of.get(names[b])],
                                  why="not joined; " + both + p["why"] + f" ({len(l['pairs'])} frame pairs)"))
    save(out_path, {"made_by": "evrooms.py", "thresholds": T, "rooms": rooms, "uncertain": uncertain, "no_room": no_room})
    for r in rooms:
        say(f"{r['room']}  {r['confidence']:<9} {', '.join(r['events'])}")
    say(f"{len(rooms)} rooms, {len(uncertain)} items to check, {len(no_room)} events without camera pictures -> {out_path}")


# ---------------------------------------------------------------- pictures

def side_by_side(data, item, path, width=480):
    cv2 = cv()
    ims, scale = [], []
    for k in item["frames"]:
        im = cv2.imread(os.path.join(data, "frames", k))
        s = width / im.shape[1]
        ims.append(cv2.resize(im, (width, round(im.shape[0] * s)), interpolation=cv2.INTER_AREA))
        scale.append(s)
    h = max(i.shape[0] for i in ims)
    canvas = np.zeros((h + 34, 2 * width + 4, 3), np.uint8)
    for n, im in enumerate(ims):
        canvas[34:34 + im.shape[0], n * (width + 4):n * (width + 4) + width] = im
    rng = np.random.default_rng(1)
    for xa, ya, xb, yb in item.get("points", [])[:40]:
        c = tuple(int(v) for v in rng.integers(80, 256, 3))
        a = (round(xa * scale[0]), 34 + round(ya * scale[0]))
        b = (width + 4 + round(xb * scale[1]), 34 + round(yb * scale[1]))
        cv2.line(canvas, a, b, c, 1, cv2.LINE_AA)
        cv2.circle(canvas, a, 3, c, 1, cv2.LINE_AA), cv2.circle(canvas, b, 3, c, 1, cv2.LINE_AA)
    for n, text in enumerate([" | ".join(item["events"]), f"{item['level']} {item['score']}: {item['why']}"[:150]]):
        cv2.putText(canvas, text, (4, 13 + 15 * n), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(path, canvas, [cv2.IMWRITE_JPEG_QUALITY, 72])


def cmd_pictures(rooms_path, data, out, all_rooms=False, limit=40):
    rj = load(rooms_path)
    os.makedirs(out, exist_ok=True)
    items = [u for u in rj["uncertain"] if "frames" in u]
    if all_rooms:
        items += [e for r in rj["rooms"] for e in r["evidence"]]
    done = 0
    for it in items[:limit]:
        name = "__vs__".join(safe_id(e) for e in it["events"]) + ".jpg"
        side_by_side(data, it, os.path.join(out, name))
        done += 1
    say(f"{done} pictures -> {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "list", "frames", "match", "cluster", "pictures"):
        s = sub.add_parser(name)
        if name in ("run", "list"):
            s.add_argument("root", help="folder of events: <organization>[/<sub org>]/<event>/")
            s.add_argument("--mirror", help="a faster copy of part of ROOT (same layout); read from it where sizes agree")
            s.add_argument("--inventory", help="folder of evfolder.py results (<org>__<event>.json); its word on what is a camera wins")
        if name == "pictures":
            s.add_argument("rooms", help="rooms.json from the cluster step")
            s.add_argument("--all", action="store_true", help="also the evidence for each room, not only the doubts")
            s.add_argument("--limit", type=int, default=40)
        s.add_argument("--data", required=True, help="working folder: frames, features and matches are kept here")
        s.add_argument("--set", action="append", default=[], metavar="NAME=VALUE",
                       help="change a threshold (see T at the top of the file), e.g. --set persist=0.34")
        if name in ("run", "frames"):
            s.add_argument("--per-event", type=int, default=36, help="most frames kept for one event")
            s.add_argument("--per-recording", type=int, default=0, help="frames per recording (default: by its length)")
            s.add_argument("--candidates", type=int, default=3, help="moments tried for each frame kept")
            s.add_argument("--pause", type=float, default=0.0, help="seconds to wait between reads, to go easy on a slow disk")
            s.add_argument("--redo", action="store_true")
            s.add_argument("--only", action="append", help="only events whose name contains this")
        if name in ("run", "match"):
            s.add_argument("--jobs", type=int, default=8)
            s.add_argument("--max-features", type=int, default=3000)
        if name in ("run", "cluster", "pictures"):
            s.add_argument("-o", "--out", required=name != "run", help="rooms.json" if name != "pictures" else "folder for the pictures")
    a = ap.parse_args()
    for kv in a.set:
        k, _, v = kv.partition("=")
        if k not in T:
            sys.exit(f"no threshold called {k}; there are: " + ", ".join(T))
        T[k] = json.loads(v)
    if a.cmd in ("run", "list"):
        cmd_list(a.root, a.data, a.mirror, a.inventory)
    if a.cmd in ("run", "frames"):
        cmd_frames(a.data, a.per_event, a.per_recording, a.candidates, a.pause, a.redo, a.only)
    if a.cmd in ("run", "match"):
        cmd_match(a.data, a.jobs, a.max_features)
    if a.cmd in ("run", "cluster"):
        cmd_cluster(a.data, a.out or os.path.join(a.data, "rooms.json"))
    if a.cmd == "pictures":
        cmd_pictures(a.rooms, a.data, a.out, a.all, a.limit)


if __name__ == "__main__":
    main()
