#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""evcam.py: where each camera stood, where it looked and how far it was zoomed,
and a sparse 3D model of the room, from tripod recordings of one or more events.

A camera on a tripod keeps one position for a whole recording while the operator
pans, tilts and zooms. All its views share one centre, so they say nothing about
depth among themselves; depth comes from the other tripod positions. The solver
keeps that structure: one position per tripod position ("station"), and one
direction and focal length per view.

Most of a recording is the camera standing still. Each still period gives one
clean image (the median over time), so noise drops and people who move vanish.
What changed during the period (people, a wall display) is marked in a mask.

    python3 evcam.py scan    RECS.json DIR    find the still periods of every recording
    python3 evcam.py stack   DIR              one clean image and one mask per still period
    python3 evcam.py photos  DIR PHOTOS.json  add photographs (from evstills.py develop) as views
    python3 evcam.py match   DIR [--learned]  features and matches between the clean images
    python3 evcam.py display DIR --pages DECK optional: the wall display as a target, found by its slides
    python3 evcam.py solve   DIR              positions, directions, focal lengths, points
    python3 evcam.py export  DIR [--scale M --scale-note TEXT --timeline EVENT.json]
                                              COLMAP model, cameras.json, top-view plot
    python3 evcam.py check   DIR              hold views out, solve, register them, compare
    python3 evcam.py speaker DIR A.json B.json   the speaker from two cameras: one place?
    python3 evcam.py measure DIR --point NAME=ID:X,Y/ID:X,Y ...   sizes, to set the scale

Every step skips what is already done, so recordings can be added to RECS.json later.
`scan` looks at one picture every --step seconds. From MP4 and MOV files it reads the key frames
only (12 times faster from a hard disk); AVCHD files have no index and are read in full.
A camera that is never still (hand-held) gives single frames, each with its own position.
Optional: DIR/ignore/<id>.png, white where something in the clean image <id> is to be
ignored (people who sat still, from a person detector). `solve` drops the features there
and `export` blacks those places out in its masks.

Photographs: `photos` takes what `evstills.py develop` wrote. Each photograph is a view of its own,
from its own place. The focal length that the camera wrote down is good to a few percent, and the
solve leans on it: a distant view of a flat wall fits as well from twice as far with twice the zoom.
`export` says how far the solve ended from it. `export` also puts the 16-bit picture beside the
8-bit one, where evsplat.py finds it. Run it before `match`, with or without recordings.

RECS.json lists the recordings (a recording is a chain of camera files):

    {"recordings": [{"id": "ev1_wide", "event": "ev1", "files": ["a.MTS", "b.MTS"],
                     "tripod": true, "camera": "camcorder 1"}, ...]}

"tripod": true means the tripod was not moved during the recording. Without it,
two still periods share a position only if their images show no parallax. "camera"
(optional) names the physical camera: recordings of one camera share its lens bending.

Times are the files' own timestamps, as in evsync.py; `export --timeline` adds
event times. The geometry (class Solver) needs numpy and scipy only. `scan` and
`stack` need ffmpeg and OpenCV (cv2); `match` needs COLMAP; `solve` uses COLMAP's
mapper for a first model when hand-held frames exist, then puts the tripod
structure back and refines everything itself.

Model: pixel = f * (1 + k r^2) * (x/z, y/z) + image centre, with (x, y, z) =
R (X - C). X is a room point, C the station position, R the view's rotation
(camera looks along +z, x right, y down), f the focal length in pixels.

Test (synthetic room, no footage): python3 tests/test_evcam.py
"""
import argparse
import json
import math
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

# ----------------------------------------------------------------------------
# small helpers


def need_cv2():
    try:
        import cv2
        return cv2
    except ImportError:
        sys.exit("evcam.py: this step needs OpenCV (pip install opencv-python-headless)")


def load_json(path):
    with open(path) as fh:
        return json.load(fh)


def save_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=1)
    os.replace(tmp, path)


def probe(path):
    """Start time, duration and frame size of the first video stream."""
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                        "stream=start_time,duration,width,height,field_order", "-of", "json", path],
                       capture_output=True, text=True)
    s = json.loads(r.stdout)["streams"][0]
    return {"start": float(s["start_time"]), "duration": float(s["duration"]),
            "width": int(s["width"]), "height": int(s["height"]),
            "interlaced": s.get("field_order", "progressive") not in ("progressive", "unknown")}


def grab_frame(path, t_rel, width, height):
    """One full-size deinterlaced frame near t_rel seconds after the file's first frame (BGR)."""
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-threads", "1", "-ss", "%.3f" % max(0.0, t_rel - 0.1),
           "-i", path, "-an", "-vf", "bwdif=mode=send_frame:deint=interlaced,select='gte(n,3)'",
           "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    r = subprocess.run(cmd, capture_output=True)
    if len(r.stdout) != width * height * 3:
        return None
    return np.frombuffer(r.stdout, np.uint8).reshape(height, width, 3)


# ----------------------------------------------------------------------------
# scan: still periods


SCAN_W, SCAN_H = 480, 270


def key_gap(path, seconds=12.0):
    """Longest time between two key frames in the first seconds of a file, or None when that cannot be told."""
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=pts_time,flags",
                        "-read_intervals", "%%+%g" % seconds, "-of", "csv=p=0", path], capture_output=True, text=True)
    keys = []
    for line in r.stdout.splitlines():
        t, _, flags = line.partition(",")
        if flags.startswith("K") and t not in ("", "N/A"):
            keys.append(float(t))
    return max(np.diff(sorted(keys))) if len(keys) > 2 else None


def by_keys(path, step):
    """Whether sampling every `step` seconds can do with the key frames alone.

    MP4 and MOV files have an index, so the frames between are not even read from the disk:
    12 times faster on a hard disk. AVCHD (.MTS) has no index and is read in full.
    """
    if os.path.splitext(path)[1].lower() not in (".mp4", ".mov", ".m4v"):
        return False
    gap = key_gap(path)
    return gap is not None and gap <= step / 2


def scan_segment(path, t_rel, length, step, keys=False):
    """Small grey frames every `step` seconds from t_rel, as an array (n, 270, 480)."""
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-threads", "2"] + (
           ["-discard", "nokey", "-skip_frame", "nokey"] if keys else []) + [
           "-ss", "%.3f" % t_rel, "-t", "%.3f" % length,
           "-i", path, "-an", "-vf", "fps=1/%g,scale=%d:%d" % (step, SCAN_W, SCAN_H),
           "-f", "rawvideo", "-pix_fmt", "gray", "-"]
    r = subprocess.run(cmd, capture_output=True)
    n = len(r.stdout) // (SCAN_W * SCAN_H)
    return np.frombuffer(r.stdout[:n * SCAN_W * SCAN_H], np.uint8).reshape(n, SCAN_H, SCAN_W)


def scan_file(path, step, workers=4):
    """Samples of one file: times (seconds after the first frame) and small grey frames."""
    info = probe(path)
    nseg = max(1, min(16, int(info["duration"] // 120)))
    per = math.ceil(info["duration"] / nseg / step) * step
    keys = by_keys(path, step)
    jobs = [(path, i * per, per, step, keys) for i in range(nseg)]
    with ThreadPoolExecutor(workers) as ex:
        parts = list(ex.map(lambda a: scan_segment(*a), jobs))
    times, frames = [], []
    for i, p in enumerate(parts):
        times += [i * per + k * step for k in range(len(p))]
        frames.append(p)
    return info, np.array(times), np.concatenate(frames)


def split_still(shift_fn, n, tol, min_len):
    """Cut samples 0..n-1 into still periods.

    shift_fn(i, j) is how far the view moved between samples i and j in pixels,
    or None when it cannot tell (too dark, or the picture changed). A period
    ends when the view moved, or when a sample can be compared with neither the
    period's first sample nor its latest good one. Returns [(first, last)].
    """
    out = []
    a = last = 0
    for i in range(1, n + 1):
        ok = False
        if i < n:
            for ref in (last, a):
                d = shift_fn(ref, i)
                if d is not None:
                    ok = d <= tol
                    break
        if ok:
            last = i
            continue
        if last - a + 1 >= min_len:
            out.append((a, last))
        a = last = i
    return out


def pick_shots(shift_fn, n, move, max_gap):
    """Samples to keep from a camera that never stands still (hand-held).

    A sample is kept when the view has moved by `move` pixels since the last kept one,
    when the two cannot be compared, or after max_gap samples.
    """
    keep = [0]
    for i in range(1, n):
        d = shift_fn(keep[-1], i)
        if d is None or d > move or i - keep[-1] >= max_gap:
            keep.append(i)
    return keep


class Shifter:
    """How far the view moved between two small grey frames (ORB matches, similarity fit)."""

    def __init__(self, frames):
        cv2 = need_cv2()
        self.cv2 = cv2
        self.frames = frames
        self.orb = cv2.ORB_create(nfeatures=1200, fastThreshold=8)
        self.clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(6, 8))
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        self.cache = {}
        self.log = {}

    def feat(self, i):
        if i not in self.cache:
            if len(self.cache) > 64:
                for k in sorted(self.cache)[:32]:
                    del self.cache[k]
            kp, des = self.orb.detectAndCompute(self.clahe.apply(self.frames[i]), None)
            self.cache[i] = (np.float32([k.pt for k in kp]).reshape(-1, 2), des)
        return self.cache[i]

    def __call__(self, i, j):
        cv2 = self.cv2
        pa, da = self.feat(i)
        pb, db = self.feat(j)
        if da is None or db is None or len(pa) < 12 or len(pb) < 12:
            return None
        m = self.bf.match(da, db)
        if len(m) < 12:
            return None
        a = np.float32([pa[x.queryIdx] for x in m])
        b = np.float32([pb[x.trainIdx] for x in m])
        M, inl = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC, ransacReprojThreshold=1.5)
        if M is None or inl.sum() < 12:
            return None
        c = np.float32([[0, 0], [SCAN_W, 0], [0, SCAN_H], [SCAN_W, SCAN_H]])
        d = float(np.abs(c @ M[:, :2].T + M[:, 2] - c).max())
        self.log[j] = d
        return d


def cmd_scan(args):
    recs = load_json(args.recs)["recordings"]
    os.makedirs(args.dir, exist_ok=True)
    out_path = os.path.join(args.dir, "periods.json")
    done = load_json(out_path) if os.path.exists(out_path) else {"recordings": [], "periods": []}
    have = {r["id"] for r in done["recordings"]}
    for rec in recs:
        if rec["id"] in have:
            continue
        n_before = len(done["periods"])
        for path in rec["files"]:
            info, times, frames = scan_file(path, args.step)
            sh = Shifter(frames)
            spans = split_still(sh, len(frames), args.tol, max(2, int(round(args.min / args.step))))
            still = sum(times[b] - times[a] for a, b in spans)
            if not rec.get("tripod") and still < 0.5 * info["duration"]:
                # never still: a hand-held camera. Keep single frames; each has its own position.
                spans = [(i, i) for i in pick_shots(sh, len(frames), args.move * SCAN_W, int(args.gap / args.step))]
            for a, b in spans:
                k = sum(1 for p in done["periods"] if p["rec"] == rec["id"])
                done["periods"].append({
                    "id": "%s_%03d" % (rec["id"], k), "rec": rec["id"], "event": rec.get("event", ""),
                    "file": path, "t0": round(info["start"] + float(times[a]), 3),
                    "t1": round(info["start"] + float(times[b]), 3), "file_start": info["start"],
                    "width": info["width"], "height": info["height"], "shot": a == b})
            print("%s %s: %d samples, %d %s, %.0f s still of %.0f s" % (
                rec["id"], os.path.basename(path), len(frames), len(spans),
                "single frames (camera never still)" if spans and spans[0][0] == spans[0][1] else "still periods",
                still, info["duration"]), flush=True)
        done["recordings"].append({"id": rec["id"], "event": rec.get("event", ""), "files": rec["files"],
                                   "tripod": bool(rec.get("tripod", False)),
                                   "periods": len(done["periods"]) - n_before})
        save_json(out_path, done)


# ----------------------------------------------------------------------------
# stack: one clean image per still period


def stack_images(frames):
    """Median image, change mask and a float brightness image from frames (n, h, w, 3) uint8.

    Returns (median uint8 BGR, keep uint8 255/0, luma float32). `keep` is 0 where the
    picture changed during the period (someone moved, a display changed).
    """
    n = len(frames)
    luma = frames.astype(np.float32) @ np.float32([0.114, 0.587, 0.299])
    srt = np.sort(luma, axis=0)
    spread = srt[min(n - 1, int(round(0.9 * (n - 1))))] - srt[int(round(0.1 * (n - 1)))]
    q = n // 4
    clean = srt[q:n - q].mean(axis=0)
    med = np.sort(frames, axis=0)[n // 2]
    return med, spread, clean


def change_mask(spread, grow=9):
    """255 where the spread over time is at the noise level, 0 where the picture changed."""
    from scipy import ndimage
    s = ndimage.uniform_filter(spread, 7)
    thr = 3.0 * float(np.median(s)) + 6.0
    moving = ndimage.binary_opening(s > thr, iterations=2)
    moving = ndimage.binary_fill_holes(ndimage.binary_dilation(moving, iterations=grow))
    return np.where(moving, 0, 255).astype(np.uint8)


def enhance(clean):
    """Lift the dark parts of a float brightness image for feature finding (uint8)."""
    cv2 = need_cv2()
    top = max(1.0, float(np.percentile(clean, 99.7)))
    g = np.sqrt(np.clip(clean / top, 0, 1))
    g16 = (g * 65535).astype(np.uint16)
    g16 = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 12)).apply(g16)
    return (g16 >> 8).astype(np.uint8)


def cmd_stack(args):
    cv2 = need_cv2()
    path = os.path.join(args.dir, "periods.json")
    data = load_json(path)
    for sub in ("stacks", "enh", "masks", "frames"):
        os.makedirs(os.path.join(args.dir, sub), exist_ok=True)
    for p in data["periods"]:
        out = os.path.join(args.dir, "stacks", p["id"] + ".jpg")
        if os.path.exists(out) or p.get("failed"):
            continue
        length = p["t1"] - p["t0"]
        n = int(min(args.n, max(5, length * 4))) | 1
        ts = [p["t0"] + length * (i + 0.5) / n for i in range(n)]
        if p.get("shot"):
            ts = [p["t0"] + d for d in (-0.4, -0.2, 0.0, 0.2, 0.4)]
        with ThreadPoolExecutor(args.workers) as ex:
            got = list(ex.map(lambda t: grab_frame(p["file"], t - p["file_start"], p["width"], p["height"]), ts))
        keep = [(t, g) for t, g in zip(ts, got) if g is not None]
        if p.get("shot") and keep:
            # the sharpest of a few neighbouring frames; nothing to average, so no change mask
            sharp = [cv2.Laplacian(cv2.cvtColor(g, cv2.COLOR_BGR2GRAY), cv2.CV_32F).var() for _, g in keep]
            t, g = keep[int(np.argmax(sharp))]
            cv2.imwrite(out, g, [cv2.IMWRITE_JPEG_QUALITY, 95])
            cv2.imwrite(os.path.join(args.dir, "frames", p["id"] + ".jpg"), g, [cv2.IMWRITE_JPEG_QUALITY, 95])
            cv2.imwrite(os.path.join(args.dir, "masks", p["id"] + ".png"), np.full(g.shape[:2], 255, np.uint8))
            cv2.imwrite(os.path.join(args.dir, "enh", p["id"] + ".png"),
                        enhance(g.astype(np.float32) @ np.float32([0.114, 0.587, 0.299])))
            p["stack_times"], p["frame_time"], p["changed"] = [round(t, 3)], round(t, 3), 0.0
            print("%s single frame" % p["id"], flush=True)
            save_json(path, data)
            continue
        if len(keep) < 3:
            p["failed"] = True
            print(p["id"], "could not read frames", flush=True)
            continue
        if len(keep) % 2 == 0:
            keep = keep[:-1]
        frames = np.stack([g for _, g in keep])
        med, spread, clean = stack_images(frames)
        mask = change_mask(spread)
        mid = len(keep) // 2
        cv2.imwrite(out, med, [cv2.IMWRITE_JPEG_QUALITY, 95])
        cv2.imwrite(os.path.join(args.dir, "frames", p["id"] + ".jpg"), frames[mid], [cv2.IMWRITE_JPEG_QUALITY, 95])
        cv2.imwrite(os.path.join(args.dir, "masks", p["id"] + ".png"), mask)
        cv2.imwrite(os.path.join(args.dir, "enh", p["id"] + ".png"), enhance(clean))
        p["stack_times"] = [round(t, 3) for t, _ in keep]
        p["frame_time"] = round(keep[mid][0], 3)
        p["changed"] = round(float((mask == 0).mean()), 4)
        print("%s %.0f s, %d frames, %.0f%% changed" % (p["id"], length, len(keep), 100 * p["changed"]), flush=True)
        save_json(path, data)
    save_json(path, data)


# ----------------------------------------------------------------------------
# photos: photographs as views


def cmd_photos(args):
    import fnmatch
    import re
    cv2 = need_cv2()
    path = os.path.join(args.dir, "periods.json")
    data = load_json(path) if os.path.exists(path) else {"recordings": [], "periods": []}
    for sub in ("stacks", "enh", "masks", "frames"):
        os.makedirs(os.path.join(args.dir, sub), exist_ok=True)
    have = {p["id"] for p in data["periods"]}
    recs = {r["id"]: r for r in data["recordings"]}
    safe = lambda s: re.sub(r"[^A-Za-z0-9-]+", "-", str(s)).strip("-")
    added = 0
    for src in args.photos:
        folder = os.path.dirname(os.path.abspath(src))
        for q in load_json(src)["photos"]:
            if args.only and not any(fnmatch.fnmatch(q["name"], g) for g in args.only):
                continue
            if args.widest and not (q.get("focal_px") and q["focal_px"] <= args.widest * max(q["width"], q["height"])):
                continue
            ev = q.get("event") or ""
            pid = "%s_photo_%s" % (safe(ev) or "event", safe(q["name"]))
            if pid in have:
                continue
            img = cv2.imread(os.path.join(folder, q["view"]))
            if img is None:
                print("%s: cannot read %s" % (pid, q["view"]), flush=True)
                continue
            h0, w0 = img.shape[:2]
            s = min(1.0, args.size / max(h0, w0))
            if s < 1:
                img = cv2.resize(img, (round(w0 * s), round(h0 * s)), interpolation=cv2.INTER_AREA)
            h, w = img.shape[:2]
            # one body, lens and zoom setting bends straight lines in one way: these photographs share that
            zoom = "%g mm" % q["focal_mm"] if q.get("focal_mm") else q["name"]
            rid = "%s_photos_%s" % (safe(ev) or "event", safe("%s %s" % (q.get("body") or "", zoom)))
            if rid not in recs:
                recs[rid] = {"id": rid, "event": ev, "files": [], "tripod": False, "periods": 0,
                             "camera": "%s, %s, %s" % (q.get("body"), q.get("lens"), zoom)}
                data["recordings"].append(recs[rid])
            recs[rid]["files"].append(q["source"])
            recs[rid]["periods"] += 1
            t = q.get("t_event")
            p = {"id": pid, "rec": rid, "event": ev, "file": q["source"], "t0": t or 0.0, "t1": t or 0.0, "file_start": 0.0,
                 "width": w, "height": h, "shot": True, "photo": os.path.join(folder, q["file"]),
                 "stack_times": [t or 0.0], "frame_time": t or 0.0, "changed": 0.0}
            if t is not None:
                p["t_event"] = t
            if q.get("focal_px"):
                p["focal_px"] = round(q["focal_px"] * w / q["width"], 2)
            for sub in ("stacks", "frames"):
                cv2.imwrite(os.path.join(args.dir, sub, pid + ".jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            cv2.imwrite(os.path.join(args.dir, "masks", pid + ".png"), np.full((h, w), 255, np.uint8))
            cv2.imwrite(os.path.join(args.dir, "enh", pid + ".png"), enhance(img.astype(np.float32) @ np.float32([0.114, 0.587, 0.299])))
            data["periods"].append(p)
            have.add(pid)
            added += 1
            save_json(path, data)
    print("%d photographs added, %d views in all" % (added, len(data["periods"])))


def start_focal(p):
    """(starting focal length in pixels, 1 when the camera wrote it down)"""
    return (p["focal_px"], 1) if p.get("focal_px") else (1.2 * max(p["width"], p["height"]), 0)


def tell_focals(db, periods):
    """Write the focal lengths that are known into a COLMAP database made by COLMAP itself."""
    import sqlite3
    con = sqlite3.connect(db)
    for p in periods:
        f, known = start_focal(p)
        if known:
            par = np.array([f, p["width"] / 2.0, p["height"] / 2.0, 0.0]).tobytes()
            con.execute("UPDATE cameras SET params=?, prior_focal_length=1 WHERE camera_id="
                        "(SELECT camera_id FROM images WHERE name=?)", (par, p["id"] + ".png"))
    con.commit()
    con.close()


# ----------------------------------------------------------------------------
# match: features and matches between the clean images (COLMAP does this part)


def colmap(cmd, log_path):
    with open(log_path, "a") as lg:
        try:
            r = subprocess.run(["colmap"] + cmd, stdout=lg, stderr=subprocess.STDOUT)
        except FileNotFoundError:
            sys.exit("evcam.py: this step needs COLMAP (apt install colmap)")
    if r.returncode:
        sys.exit("evcam.py: colmap %s failed, see %s" % (cmd[0], log_path))


def good_periods(dirpath):
    data = load_json(os.path.join(dirpath, "periods.json"))
    return data, [p for p in data["periods"] if os.path.exists(os.path.join(dirpath, "enh", p["id"] + ".png"))]


def ignore_mask(dirpath, pid, width, height):
    """The optional mask DIR/ignore/<id>.png as a picture of True (ignore) and False, or None."""
    path = os.path.join(dirpath, "ignore", pid + ".png")
    if not os.path.exists(path):
        return None
    cv2 = need_cv2()
    m = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if m is None:
        return None
    if m.shape != (height, width):
        m = cv2.resize(m, (width, height), interpolation=cv2.INTER_NEAREST)
    return m > 127


def cmd_match(args):
    import shutil
    if args.learned:
        return cmd_match_learned(args)
    d = args.dir
    cm = os.path.join(d, "colmap")
    mk = os.path.join(cm, "masks")
    os.makedirs(mk, exist_ok=True)
    _, periods = good_periods(d)
    for p in periods:                      # COLMAP wants a mask called <image name>.png
        dst = os.path.join(mk, p["id"] + ".png.png")
        if not os.path.exists(dst):
            shutil.copyfile(os.path.join(d, "masks", p["id"] + ".png"), dst)
    db, log, th = os.path.join(cm, "database.db"), os.path.join(cm, "colmap.log"), str(args.threads)
    colmap(["feature_extractor", "--database_path", db, "--image_path", os.path.join(d, "enh"),
            "--ImageReader.mask_path", mk, "--ImageReader.camera_model", "SIMPLE_RADIAL",
            "--SiftExtraction.use_gpu", "0", "--SiftExtraction.num_threads", th,
            "--SiftExtraction.max_num_features", str(args.features),
            "--SiftExtraction.peak_threshold", str(args.peak)], log)
    tell_focals(db, periods)
    n, same = mark_same_pose(d, db)
    print("%d still periods repeat an earlier view of their tripod camera (%d marked in all)" % (n, len(same)), flush=True)
    with open(os.path.join(cm, "skip.txt"), "w") as fh:
        fh.write("".join(x + "\n" for x in same))
    if args.search == "fast":
        # own nearest-neighbour search, then COLMAP checks each pair's geometry
        import shlex
        lst = os.path.join(cm, "raw_matches.txt")
        r = subprocess.run(shlex.split(args.run) + [sys.executable, os.path.abspath(__file__), "rawmatch", db, lst,
                                                    "--top", str(args.top), "--skip", os.path.join(cm, "skip.txt")])
        if r.returncode:
            sys.exit("evcam.py: the match search failed")
        if os.path.getsize(lst):
            colmap(["matches_importer", "--database_path", db, "--match_list_path", lst, "--match_type", "raw",
                    "--SiftMatching.use_gpu", "0", "--SiftMatching.num_threads", th], log)
    else:
        colmap(["exhaustive_matcher", "--database_path", db, "--SiftMatching.use_gpu", "0",
                "--SiftMatching.num_threads", th, "--SiftMatching.guided_matching", "1"], log)
    ids, kps, pairs = read_database(db)
    print("%d images, %d features, %d image pairs with matches, %d matches" % (
        len(ids), sum(len(k) for k in kps.values()), len(pairs), sum(len(m) for m in pairs.values())))


def mark_same_pose(dirpath, db, tol=2.0, least=25):
    """Keep one still period per view of a tripod camera.

    A tripod camera often comes back to a view it had before, or the scan cut one view in
    pieces (a slide change hid everything else). A period whose features sit where an earlier
    period's do, within `tol` pixels, is marked "same_as" that period: it is left out of the
    matching and the solve and takes the other's direction and focal length in the results.
    """
    import sqlite3
    cv2 = need_cv2()
    data, periods = good_periods(dirpath)
    tripod = {r["id"] for r in data["recordings"] if r["tripod"]}
    con = sqlite3.connect(db)
    ids = {name: iid for iid, name in con.execute("SELECT image_id, name FROM images")}

    def feats(p):
        iid = ids.get(p["id"] + ".png")
        if iid is None:
            return None
        rows, cols, blob = con.execute("SELECT rows, cols, data FROM keypoints WHERE image_id=?", (iid,)).fetchone()
        k = np.frombuffer(blob, np.float32).reshape(rows, cols)
        d = np.frombuffer(con.execute("SELECT data FROM descriptors WHERE image_id=?", (iid,)).fetchone()[0],
                          np.uint8).reshape(rows, -1)
        size = np.abs(k[:, 2] * k[:, 5] - k[:, 3] * k[:, 4]) if cols == 6 else np.ones(rows)
        top = np.argsort(-size)[:3000]
        return k[top, :2], d[top].astype(np.float32)
    bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=True)
    reps, cache, n = {}, {}, 0
    for p in periods:
        if p["rec"] not in tripod or p.get("shot"):
            continue
        mine = reps.setdefault(p["rec"], [])
        if "same_checked" in p:
            if not p.get("same_as"):
                mine.append(p)
            continue
        f = feats(p)
        if f is None:
            continue
        p["same_checked"] = True
        for r in reversed(mine):
            if r["id"] not in cache:
                cache[r["id"]] = feats(r)
            g = cache[r["id"]]
            m = bf.match(f[1], g[1])
            if len(m) < least:
                continue
            d = np.array([g[0][x.trainIdx] - f[0][x.queryIdx] for x in m])
            near = np.linalg.norm(d, axis=1) < tol
            if near.sum() >= least and near.mean() > 0.4:
                p["same_as"] = r["id"]
                n += 1
                break
        else:
            mine.append(p)
            cache[p["id"]] = f
    con.close()
    save_json(os.path.join(dirpath, "periods.json"), data)
    return n, [p["id"] + ".png" for p in data["periods"] if p.get("same_as")]


_DESC = {}


def _flann_pair(pair, ratio=0.8):
    """Mutual nearest neighbours with a ratio test for one image pair (OpenCV's approximate search)."""
    import cv2
    cv2.setNumThreads(1)
    a, b = pair
    (da, ka), (db_, kb) = _DESC[a], _DESC[b]
    fl = cv2.FlannBasedMatcher({"algorithm": 1, "trees": 4}, {"checks": 48})
    fwd = fl.knnMatch(da, db_, k=2)
    back = fl.knnMatch(db_, da, k=1)
    nearest = np.array([m[0].trainIdx if m else -1 for m in back])
    out = [(ka[m[0].queryIdx], kb[m[0].trainIdx]) for m in fwd
           if len(m) == 2 and m[0].distance < ratio * m[1].distance and nearest[m[0].trainIdx] == m[0].queryIdx]
    return a, b, out


def raw_matches(db, out_path, top=5000, ratio=0.8, least=15, workers=8, skip=()):
    """Mutual nearest neighbours with a ratio test for every image pair not yet in the database.

    Only the `top` largest features of each image take part: they are the steadiest, and the
    cost goes with the square of the number. Uses PyTorch when it finds a GPU, otherwise
    OpenCV's approximate search in several processes. Writes COLMAP's raw match list and
    returns the number of pairs written.
    """
    import sqlite3
    try:
        import torch
        gpu = torch.cuda.is_available()
    except ImportError:
        gpu = False
    con = sqlite3.connect(db)
    names = dict(con.execute("SELECT image_id, name FROM images"))
    done = {pid for (pid,) in con.execute("SELECT pair_id FROM two_view_geometries")}
    pick = {}
    for iid, rows, cols, blob in con.execute("SELECT image_id, rows, cols, data FROM keypoints"):
        if rows > top and cols >= 4:
            k = np.frombuffer(blob, np.float32).reshape(rows, cols)
            size = np.abs(k[:, 2] * k[:, 5] - k[:, 3] * k[:, 4]) if cols == 6 else k[:, 2]
            pick[iid] = np.sort(np.argsort(-size)[:top])
    _DESC.clear()
    for iid, rows, cols, blob in con.execute("SELECT image_id, rows, cols, data FROM descriptors"):
        if rows >= least:
            keep = pick.get(iid, np.arange(rows))
            d = np.frombuffer(blob, np.uint8).reshape(rows, cols)[keep].astype(np.float32)
            _DESC[iid] = (d / np.maximum(1e-9, np.linalg.norm(d, axis=1, keepdims=True)), keep)
    con.close()
    ids = sorted(i for i in _DESC if names[i] not in skip)
    pairs = [(a, b) for x, a in enumerate(ids) for b in ids[x + 1:] if a * 2147483647 + b not in done]
    print("%d image pairs to search (%s)" % (len(pairs), "GPU" if gpu else "CPU"), flush=True)

    def on_gpu():
        dev = {i: torch.from_numpy(d).cuda() for i, (d, _) in _DESC.items()}
        for a, b in pairs:
            sim = dev[a] @ dev[b].T
            v, i = sim.topk(2, dim=1)
            ang = torch.acos(v.clamp(-1, 1))
            j = i[:, 0]
            ok = (sim.argmax(dim=0)[j] == torch.arange(len(j), device="cuda")) & (ang[:, 0] < ratio * ang[:, 1])
            k = ok.nonzero()[:, 0].cpu().numpy()
            yield a, b, list(zip(_DESC[a][1][k], _DESC[b][1][j.cpu().numpy()[k]]))
    n = 0
    with open(out_path, "w") as fh:
        if gpu:
            results = on_gpu()
        else:
            import multiprocessing
            need_cv2()
            pool = multiprocessing.get_context("fork").Pool(workers)
            results = pool.imap_unordered(_flann_pair, pairs, chunksize=8)
        for a, b, m in results:
            if len(m) >= least:
                fh.write("%s %s\n" % (names[a], names[b]))
                fh.write("".join("%d %d\n" % (p, q) for p, q in m) + "\n")
                n += 1
    return n


# ----------------------------------------------------------------------------
# match --learned: features and matches from trained networks (ALIKED + LightGlue)
#
# SIFT finds next to nothing between a dark telephoto view from a tripod and a wide hand-held
# frame from across the room. These networks do. Only candidates come from them: COLMAP still
# checks the geometry of every pair, and the solver checks every point.

_NET = {}


def need_kornia():
    try:
        import kornia.feature as kf
        import torch
        return kf, torch
    except ImportError:
        sys.exit("evcam.py: match --learned needs PyTorch and kornia (pip install kornia)")


def learned_net(kind, features=3000):
    """The feature network or the matcher on the GPU when there is one (loaded once per process)."""
    if kind not in _NET:
        kf, torch = need_kornia()
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        net = (kf.ALIKED.from_pretrained("aliked-n16", max_num_keypoints=features) if kind == "features"
               else kf.LightGlue("aliked"))
        _NET[kind] = (net.to(dev).eval(), torch, dev)
    return _NET[kind]


def learned_features(img, features=3000):
    """Feature positions (n, 2) in pixels (0.5 = centre of the first pixel) and descriptors of a grey or BGR image."""
    net, torch, dev = learned_net("features", features)
    if img.ndim == 2:
        img = np.repeat(img[:, :, None], 3, 2)
    t = torch.from_numpy(img[:, :, ::-1].copy()).permute(2, 0, 1)[None].float().to(dev) / 255
    with torch.inference_mode():
        f = net(t)
    f = f[0] if isinstance(f, (list, tuple)) else f
    return f.keypoints.float().cpu().numpy() + 0.5, f.descriptors.float().cpu().numpy()


def learned_match(a, b):
    """Matches (m, 2) between two sets (positions, descriptors, (width, height))."""
    net, torch, dev = learned_net("matcher")
    if len(a[0]) < 8 or len(b[0]) < 8:
        return np.zeros((0, 2), int)

    def side(s):
        return {"keypoints": torch.from_numpy(s[0]).float().to(dev)[None],
                "descriptors": torch.from_numpy(s[1]).float().to(dev)[None],
                "image_size": torch.tensor([s[2]], dtype=torch.float32).to(dev)}
    with torch.inference_mode():
        return net({"image0": side(a), "image1": side(b)})["matches"][0].cpu().numpy().astype(int)


def _learned_worker(job):
    """One process's share of the work: ("features", [(image path, out path)]) or ("pairs", folder, [(a, b)], out)."""
    threads = job[0]
    try:
        import torch
        torch.set_num_threads(threads)
    except ImportError:
        pass
    cv2 = need_cv2()
    if job[1] == "features":
        for src, dst, n in job[2]:
            xy, desc = learned_features(cv2.imread(src), n)
            np.savez(dst + ".part.npz", xy=xy, desc=desc)
            os.replace(dst + ".part.npz", dst)
        return len(job[2])
    _, _, folder, pairs, out = job
    sets, got, t0 = {}, {}, None
    import time
    t0 = time.time()

    def get(i):
        if i not in sets:
            z = np.load(os.path.join(folder, "features", i + ".npz"))
            sets[i] = (z["xy"][z["keep"]] if "keep" in z else z["xy"], z["desc"][z["keep"]] if "keep" in z else z["desc"],
                       tuple(z["size"]) if "size" in z else (1920, 1080), z["keep"] if "keep" in z else None)
        return sets[i]

    def flush():
        if got:
            np.savez(out + ".part.npz", **got)
            os.replace(out + ".part.npz", out)
    for a, b in pairs:
        got[a + "|" + b] = learned_match(get(a)[:3], get(b)[:3]).astype(np.uint16)
        if time.time() - t0 > 30:
            flush()
            t0 = time.time()
    flush()
    return len(pairs)


def run_learned(jobs, workers):
    """Run the jobs one after another on a GPU, or side by side on the processor."""
    kf, torch = need_kornia()
    if torch.cuda.is_available() or workers < 2:
        return sum(_learned_worker(j) for j in jobs)
    import multiprocessing
    with multiprocessing.get_context("spawn").Pool(workers) as pool:
        return sum(pool.imap_unordered(_learned_worker, jobs))


def learned_matches(dirpath, periods, threads=8, features=3000, log=print, new=True):
    """Features of every image and matches of every pair of images, kept in DIR/learned/ and never done twice.

    Features on masked places (DIR/masks, DIR/ignore) are left out before matching.
    With new=False only what was matched before is used. Returns ({id: positions}, {(id, id): index pairs}).
    """
    import glob
    import time
    cv2 = need_cv2()
    folder = os.path.join(dirpath, "learned")
    os.makedirs(os.path.join(folder, "features"), exist_ok=True)
    os.makedirs(os.path.join(folder, "matches"), exist_ok=True)
    workers = max(1, threads // 2)

    def fpath(i):
        return os.path.join(folder, "features", i + ".npz")
    todo = [(os.path.join(dirpath, "enh", p["id"] + ".png"), fpath(p["id"]), features) for p in periods
            if not os.path.exists(fpath(p["id"]))]
    if not new:
        periods, todo = [p for p in periods if os.path.exists(fpath(p["id"]))], []
    if todo:
        t0 = time.time()
        run_learned([(2, "features", todo[i::workers * 4]) for i in range(workers * 4) if todo[i::workers * 4]], workers)
        log("features of %d images: %.0f s" % (len(todo), time.time() - t0))
    xy, count = {}, {}
    for p in periods:                      # masks may be added later, so which features count is worked out each time
        z = np.load(fpath(p["id"]))
        pos = xy[p["id"]] = z["xy"]
        q = np.clip(pos.astype(int), 0, [p["width"] - 1, p["height"] - 1])
        keep = cv2.imread(os.path.join(dirpath, "masks", p["id"] + ".png"), cv2.IMREAD_GRAYSCALE)[q[:, 1], q[:, 0]] > 0
        ig = ignore_mask(dirpath, p["id"], p["width"], p["height"])
        if ig is not None:
            keep &= ~ig[q[:, 1], q[:, 0]]
        keep = np.where(keep)[0]
        if "keep" not in z or not new:
            count[p["id"]] = z["keep"] if "keep" in z else keep
        if "keep" not in z or (new and not np.array_equal(z["keep"], keep)):
            z = dict(z)
            z.update(keep=keep, size=np.array([p["width"], p["height"]]))
            np.savez(fpath(p["id"]), **z)
        count.setdefault(p["id"], keep)

    def load():
        out = {}
        for f in glob.glob(os.path.join(folder, "matches", "*.npz")):
            if f.endswith(".part.npz"):
                continue
            z = np.load(f)
            for key in z.files:
                out[tuple(key.split("|"))] = z[key].astype(int)
        return out
    have = load()
    ids = [p["id"] for p in periods]
    todo = [(a, b) for i, a in enumerate(ids) for b in ids[i + 1:] if (a, b) not in have and (b, a) not in have]
    if todo and new:
        t0 = time.time()
        log("%d pairs of images to match" % len(todo))
        size = max(1, min(400, len(todo) // (workers * 3) + 1))
        stamp = "%d_%d" % (int(t0), os.getpid())
        run_learned([(2, "pairs", folder, todo[i:i + size], os.path.join(folder, "matches", "%s_%05d.npz" % (stamp, i)))
                     for i in range(0, len(todo), size)], workers)
        log("matched: %.0f s" % (time.time() - t0))
        have = load()
    keep, pairs = count, {}
    known = set(ids)
    for (a, b), m in have.items():
        if a in known and b in known and len(m):
            pairs[(a, b)] = np.c_[keep[a][m[:, 0]], keep[b][m[:, 1]]]
    return xy, pairs


def quick_folder():
    """A temporary folder in memory where there is one: COLMAP's database is slow on network and shared disks."""
    import tempfile
    return tempfile.TemporaryDirectory(dir="/dev/shm" if os.access("/dev/shm", os.W_OK) else None)


def write_database(db, periods, xy, log_path):
    """A COLMAP database with the given images and feature positions (one camera per image)."""
    import sqlite3
    if os.path.exists(db):
        os.remove(db)
    colmap(["database_creator", "--database_path", db], log_path)
    con = sqlite3.connect(db)
    for i, p in enumerate(periods, 1):
        w, h = p["width"], p["height"]
        f, known = start_focal(p)
        par = np.array([f, w / 2.0, h / 2.0, 0.0])
        con.execute("INSERT INTO cameras (camera_id, model, width, height, params, prior_focal_length) "
                    "VALUES (?, 2, ?, ?, ?, ?)", (i, w, h, par.tobytes(), known))
        con.execute("INSERT INTO images (image_id, name, camera_id) VALUES (?, ?, ?)", (i, p["id"] + ".png", i))
        k = np.ascontiguousarray(xy[p["id"]], np.float32)
        con.execute("INSERT INTO keypoints (image_id, rows, cols, data) VALUES (?, ?, 2, ?)", (i, len(k), k.tobytes()))
    con.commit()
    con.close()


def cmd_match_learned(args):
    import shutil
    d = args.dir
    cm = os.path.join(d, "colmap")
    os.makedirs(cm, exist_ok=True)
    data, periods = good_periods(d)
    shots = {}
    use = []
    for p in periods:
        if p.get("same_as") or (args.only and not any(p["rec"].startswith(x) for x in args.only)):
            continue
        if p.get("shot"):
            n = shots[p["rec"]] = shots.get(p["rec"], -1) + 1
            if n % args.stride:
                continue
        use.append(p)
    print("%d images" % len(use), flush=True)
    xy, pairs = learned_matches(d, use, args.threads, args.features if args.features < 8000 else 3000, new=not args.cached)
    use = [p for p in use if p["id"] in xy]
    links = [(a, b, m) for (a, b), m in pairs.items()]
    for path in args.also or []:               # matches of an earlier run: its features go behind the learned ones
        ids, kps, good = read_database(path)
        name = {i: n[:-4] for n, i in ids.items()}
        off = {}
        for i, n in name.items():
            if n in xy:
                off[i] = len(xy[n])
                xy[n] = np.r_[xy[n], kps[i]]
        for (a, b), m in good.items():
            if a in off and b in off:
                links.append((name[a], name[b], m + [off[a], off[b]]))
    both = {}
    for a, b, m in links:
        if (b, a) in both:
            a, b, m = b, a, m[:, ::-1]
        both.setdefault((a, b), []).append(m)
    db, log, tmp = os.path.join(cm, "database.db"), os.path.join(cm, "colmap.log"), quick_folder()
    final, db, lst = db, os.path.join(tmp.name, "database.db"), os.path.join(tmp.name, "raw_matches.txt")
    write_database(db, use, xy, log)
    with open(lst, "w") as fh:
        for (a, b), m in both.items():
            m = np.concatenate(m)
            if len(m) >= 15:
                fh.write("%s.png %s.png\n" % (a, b) + "".join("%d %d\n" % (i, j) for i, j in m) + "\n")
    colmap(["matches_importer", "--database_path", db, "--match_list_path", lst, "--match_type", "raw",
            "--SiftMatching.use_gpu", "0", "--SiftMatching.num_threads", str(args.threads)], log)
    for f in (final, final + "-wal", final + "-shm"):
        if os.path.exists(f):
            os.remove(f)
    shutil.copyfile(db, final)
    ids, kps, good = read_database(db)
    print("%d images, %d features, %d image pairs with matches, %d matches" % (
        len(ids), sum(len(k) for k in kps.values()), len(good), sum(len(m) for m in good.values())))


def read_database(db):
    """Image ids by name, feature positions by image id, verified matches by image id pair."""
    import sqlite3
    if not os.path.exists(db):             # sqlite3 would make an empty one
        sys.exit("evcam.py: no matches yet (%s): run the match step first" % db)
    con = sqlite3.connect(db)
    ids = {name: iid for iid, name in con.execute("SELECT image_id, name FROM images")}
    kps = {}
    for iid, rows, cols, blob in con.execute("SELECT image_id, rows, cols, data FROM keypoints"):
        kps[iid] = np.frombuffer(blob, np.float32).reshape(rows, cols)[:, :2].astype(float) if rows else np.zeros((0, 2))
    pairs = {}
    for pid, rows, cols, blob in con.execute("SELECT pair_id, rows, cols, data FROM two_view_geometries WHERE rows > 0"):
        b = pid % 2147483647
        pairs[((pid - b) // 2147483647, b)] = np.frombuffer(blob, np.uint32).reshape(rows, cols).astype(np.int64)
    con.close()
    return ids, kps, pairs


def make_tracks(ea, eb, weight, view):
    """Chains of matches that show one thing: (feature numbers, track number of each, tracks that had to be split).

    Matches join feature ea[i] to feature eb[i]; view[f] is the image of feature f. One wrong match
    joins two things, and then one image holds two features of the chain. Dropping such chains would
    lose the best ones: with hundreds of images nearly every long chain has a wrong match somewhere.
    So they are put together again, the most trusted matches first, and a match that would put two
    features of one image into one chain is refused. A match is trusted when many other features
    match both its ends; between equals weight[i] decides (the number of matches of its image pair).
    """
    from scipy.sparse import coo_matrix, csr_matrix
    from scipy.sparse.csgraph import connected_components
    _, lab = connected_components(coo_matrix((np.ones(len(ea)), (ea, eb)), shape=(len(view), len(view))), directed=False)
    node = np.unique(np.concatenate([ea, eb]))
    lv, count = np.unique(np.c_[lab[node], view[node]], axis=0, return_counts=True)
    clash = np.unique(lv[count > 1, 0])
    lab = lab.astype(np.int64)
    if len(clash):
        up = {f: f for f in node[np.isin(lab[node], clash)].tolist()}
        has = {f: {v} for f, v in zip(up, view[list(up)].tolist())}

        def top(f):
            while up[f] != f:
                up[f] = up[up[f]]
                f = up[f]
            return f
        e = np.where(np.isin(lab[ea], clash))[0]
        num = np.zeros(len(view), np.int64)
        part = np.array(list(up))
        num[part] = np.arange(len(part))
        a, b = num[ea[e]], num[eb[e]]
        A = csr_matrix((np.ones(2 * len(e), np.int32), (np.r_[a, b], np.r_[b, a])), shape=(len(part), len(part)))
        A.data[:] = 1
        both = np.concatenate([np.asarray(A[a[i:i + 200000]].multiply(A[b[i:i + 200000]]).sum(1)).ravel()
                               for i in range(0, len(e), 200000)])       # features that match both ends
        e = e[np.lexsort((-np.asarray(weight)[e], -both))]
        for a, b in zip(ea[e].tolist(), eb[e].tolist()):
            a, b = top(a), top(b)
            if a == b:
                continue
            if len(has[a]) < len(has[b]):
                a, b = b, a
            if has[a].isdisjoint(has[b]):
                up[b] = a
                has[a] |= has.pop(b)
        lab[part] = len(view) + np.array([top(f) for f in up])
    _, track, size = np.unique(lab[node], return_inverse=True, return_counts=True)
    keep = size[track] > 1
    return node[keep], np.unique(track[keep], return_inverse=True)[1], len(clash)


def build_problem(dirpath, log=print):
    """Views, stations and feature tracks from periods.json and the match database."""
    data, periods = good_periods(dirpath)
    ids, kps, pairs = read_database(os.path.join(dirpath, "colmap", "database.db"))
    periods = [p for p in periods if p["id"] + ".png" in ids and not p.get("same_as")]
    view_of = {ids[p["id"] + ".png"]: i for i, p in enumerate(periods)}
    n = [len(kps[ids[p["id"] + ".png"]]) for p in periods]
    off = np.concatenate([[0], np.cumsum(n)])
    ea, eb, weight, pm = [], [], [], {}
    for (a, b), m in pairs.items():
        if a in view_of and b in view_of:
            ea.append(off[view_of[a]] + m[:, 0])
            eb.append(off[view_of[b]] + m[:, 1])
            weight.append(np.full(len(m), len(m)))
            pm[(view_of[a], view_of[b])] = m
    view = np.repeat(np.arange(len(periods)), n)
    node, track, split = make_tracks(np.concatenate(ea), np.concatenate(eb), np.concatenate(weight), view)
    view = view[node]
    xy = np.concatenate([kps[ids[p["id"] + ".png"]] for p in periods])[node]
    gone = np.zeros(len(node), bool)       # features on something to ignore (people, as a rule)
    for i, p in enumerate(periods):
        m = ignore_mask(dirpath, p["id"], p["width"], p["height"])
        if m is not None:
            o = np.where(view == i)[0]
            q = np.clip(xy[o].astype(int), 0, [p["width"] - 1, p["height"] - 1])
            gone[o] = m[q[:, 1], q[:, 0]]
    if gone.any():
        log("%d of %d observations are on ignored places (DIR/ignore) and are dropped" % (gone.sum(), len(gone)))
        node, view, xy = node[~gone], view[~gone], xy[~gone]
        track = np.unique(track[~gone], return_inverse=True)[1]
    view, track, xy, kpi, disp = add_display(dirpath, periods, view, track, xy, node - off[view], log)
    # stations: a tripod recording is one; a single frame is its own; otherwise test for parallax
    tripod = {r["id"]: r["tripod"] for r in data["recordings"]}
    device = {r["id"]: r.get("camera", r["id"]) for r in data["recordings"]}
    views, last = [], {}
    for i, p in enumerate(periods):
        if p.get("shot"):
            st = p["id"]
        elif tripod.get(p["rec"]):
            st = p["rec"]
        else:
            j, st = last.get(p["rec"], (None, p["id"]))
            m = pm.get((j, i)) if j is not None else None
            if m is not None:
                ka, kb = kps[ids[periods[j]["id"] + ".png"]], kps[ids[p["id"] + ".png"]]
                if same_centre(ka[m[:, 0]], kb[m[:, 1]]) < 0.9:
                    st = p["id"]
            elif j is not None:
                st = p["id"]
            last[p["rec"]] = (i, st)
        views.append({"station": st, "width": p["width"], "height": p["height"], "camera": device.get(p["rec"]),
                      "event": p.get("event")})
        if p.get("focal_px"):
            views[-1]["focal"] = p["focal_px"]
        if p.get("shot"):                      # one frame of a take by hand: the next frame is from nearly the same place
            views[-1].update(take="%s %s" % (p["rec"], p.get("file", "")), time=float(p["t0"]))
    log("%d views, %d stations, %d tracks, %d observations (%d chains of matches had to be split)" % (
        len(views), len({v["station"] for v in views}), track.max() + 1, len(view), split))
    return periods, views, view, track, xy, kpi, disp



# ----------------------------------------------------------------------------
# geometry (numpy and scipy only)


def rotmat(rv):
    from scipy.spatial.transform import Rotation
    return Rotation.from_rotvec(rv).as_matrix()


def rotvec(R):
    from scipy.spatial.transform import Rotation
    return Rotation.from_matrix(R).as_rotvec()


def nearest_rotation(M):
    U, _, Vt = np.linalg.svd(M)
    if np.linalg.det(U @ Vt) < 0:
        U = U @ np.diag([1.0, 1.0, -1.0])
    return U @ Vt


def unit(v):
    return v / np.maximum(1e-12, np.linalg.norm(v, axis=-1, keepdims=True))


def pixel_rays(xy, f, k=0.0):
    """Unit rays in the camera frame for centred pixels xy (n, 2), focal f and radial term k."""
    ud = xy / np.reshape(f, (-1, 1))
    u = ud
    kk = np.reshape(k, (-1, 1))
    if np.any(kk != 0):
        for _ in range(5):
            u = ud / (1.0 + kk * (u ** 2).sum(1, keepdims=True))
    return unit(np.c_[u, np.ones(len(u))])


def fit_homography(a, b):
    """Homography taking points a to points b (n, 2), n >= 4."""
    def norm(p):
        m = p.mean(0)
        s = math.sqrt(2) / max(1e-9, np.sqrt(((p - m) ** 2).sum(1)).mean())
        return (p - m) * s, np.array([[s, 0, -s * m[0]], [0, s, -s * m[1]], [0, 0, 1]])
    an, Ta = norm(a)
    bn, Tb = norm(b)
    x, y, u, v = an[:, 0], an[:, 1], bn[:, 0], bn[:, 1]
    z, o = np.zeros_like(x), np.ones_like(x)
    A = np.concatenate([np.stack([-x, -y, -o, z, z, z, u * x, u * y, u], 1),
                        np.stack([z, z, z, -x, -y, -o, v * x, v * y, v], 1)])
    H = np.linalg.svd(A)[2][-1].reshape(3, 3)
    H = np.linalg.inv(Tb) @ H @ Ta
    return H / np.linalg.norm(H)


def apply_h(H, p):
    q = np.c_[p, np.ones(len(p))] @ H.T
    with np.errstate(all="ignore"):
        return q[:, :2] / q[:, 2:3]


def ransac_homography(a, b, thr=2.0, iters=200, rng=None):
    """Homography a -> b and its inliers, or (None, mask) when there is no support."""
    rng = rng or np.random.default_rng(0)
    n = len(a)
    best = np.zeros(n, bool)
    if n < 8:
        return None, best
    for _ in range(iters):
        idx = rng.choice(n, 4, replace=False)
        try:
            H = fit_homography(a[idx], b[idx])
        except np.linalg.LinAlgError:
            continue
        inl = np.nan_to_num(np.linalg.norm(apply_h(H, a) - b, axis=1), nan=1e9) < thr
        if inl.sum() > best.sum():
            best = inl
            if best.sum() > 0.9 * n:
                break
    if best.sum() < 8:
        return None, best
    H = None
    for _ in range(3):
        try:
            H = fit_homography(a[best], b[best])
        except np.linalg.LinAlgError:
            return None, best
        best = np.nan_to_num(np.linalg.norm(apply_h(H, a) - b, axis=1), nan=1e9) < thr
        if best.sum() < 8:
            return None, best
    return H, best


_CUB = [(3, 0, 0), (2, 1, 0), (2, 0, 1), (1, 2, 0), (1, 1, 1), (1, 0, 2), (0, 3, 0), (0, 2, 1), (0, 1, 2), (0, 0, 3)]
_BAS = [(2, 0, 0), (1, 1, 0), (1, 0, 1), (0, 2, 0), (0, 1, 1), (0, 0, 2), (1, 0, 0), (0, 1, 0), (0, 0, 1), (0, 0, 0)]
_MON = tuple(np.array(_CUB + _BAS).T)


def _pmul(P, Q):
    """Product of polynomials in x, y, z stored as (..., 4, 4, 4) coefficient arrays; Q has degree 1."""
    def c(i, j, k):
        return Q[..., i, j, k][..., None, None, None]
    out = P * c(0, 0, 0)
    out[..., 1:, :, :] += P[..., :-1, :, :] * c(1, 0, 0)
    out[..., :, 1:, :] += P[..., :, :-1, :] * c(0, 1, 0)
    out[..., :, :, 1:] += P[..., :, :, :-1] * c(0, 0, 1)
    return out


def five_point(ra, rb):
    """Essential matrices E with rb' E ra = 0 for five pairs of unit rays (up to ten)."""
    A = np.einsum("ni,nj->nij", rb, ra).reshape(5, 9)
    B = np.linalg.svd(A)[2][5:].reshape(4, 3, 3)
    T = np.zeros((3, 3, 4, 4, 4))
    T[:, :, 1, 0, 0], T[:, :, 0, 1, 0], T[:, :, 0, 0, 1], T[:, :, 0, 0, 0] = B
    EEt = _pmul(T[:, None, :], T[None, :, :]).sum(2)
    tr = EEt[0, 0] + EEt[1, 1] + EEt[2, 2]
    M = 2 * _pmul(EEt[:, :, None], T[None, :, :]).sum(1) - _pmul(tr[None, None], T)
    det = (_pmul(_pmul(T[1, 1], T[2, 2]) - _pmul(T[1, 2], T[2, 1]), T[0, 0])
           - _pmul(_pmul(T[1, 0], T[2, 2]) - _pmul(T[1, 2], T[2, 0]), T[0, 1])
           + _pmul(_pmul(T[1, 0], T[2, 1]) - _pmul(T[1, 1], T[2, 0]), T[0, 2]))
    polys = np.concatenate([M.reshape(9, 4, 4, 4), det[None]])
    co = polys[:, _MON[0], _MON[1], _MON[2]]
    try:
        G = -np.linalg.solve(co[:, :10], co[:, 10:])
    except np.linalg.LinAlgError:
        return []
    Mx = np.zeros((10, 10))
    Mx[:6] = G[:6]
    Mx[6, 0] = Mx[7, 1] = Mx[8, 2] = Mx[9, 6] = 1.0
    try:
        w, v = np.linalg.eig(Mx)
    except np.linalg.LinAlgError:
        return []
    out = []
    for i in np.where(np.abs(w.imag) < 1e-8)[0]:
        b = v[:, i].real
        if abs(b[9]) < 1e-12:
            continue
        x, y, z = b[6] / b[9], b[7] / b[9], b[8] / b[9]
        E = x * B[0] + y * B[1] + z * B[2] + B[3]
        out.append(E / np.linalg.norm(E))
    return out


def epipolar_error(E, ra, rb):
    """Sine of the angle by which each ray pair misses the epipolar plane (larger of the two sides)."""
    nb = ra @ E.T
    na = rb @ E
    e1 = np.abs((rb * nb).sum(1)) / np.maximum(1e-12, np.linalg.norm(nb, axis=1))
    e2 = np.abs((ra * na).sum(1)) / np.maximum(1e-12, np.linalg.norm(na, axis=1))
    return np.maximum(e1, e2)


def skew(t):
    return np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]])


def ray_depths(R, t, ra, rb):
    """Depths along ra and rb where they meet, for x_b = R x_a + t, and the angle between them."""
    u = ra @ R.T
    c = (u * rb).sum(1)
    den = np.maximum(1e-12, 1 - c * c)
    ut, vt = u @ t, rb @ t
    return (c * vt - ut) / den, (vt - c * ut) / den, np.arccos(np.clip(c, -1, 1))


def relative_pose(ra, rb, scale, thr=2.5, iters=300, rng=None, min_angle=1.5):
    """Rotation and unit translation with x_b = R x_a + t from matched unit rays, by RANSAC.

    scale turns a ray angle into pixels (the focal length behind each pair). Returns None or
    a dict: R, t, inl (mask), good (inliers in front of both cameras with enough parallax).
    """
    from scipy.optimize import least_squares
    rng = rng or np.random.default_rng(0)
    n = len(ra)
    if n < 8:
        return None
    best, bestE = 0, None
    for _ in range(iters):
        idx = rng.choice(n, 5, replace=False)
        for E in five_point(ra[idx], rb[idx]):
            c = int((epipolar_error(E, ra, rb) * scale < thr).sum())
            if c > best:
                best, bestE = c, E
        if best > 0.9 * n:
            break
    if bestE is None or best < 8:
        return None
    inl = epipolar_error(bestE, ra, rb) * scale < thr
    U, _, Vt = np.linalg.svd(bestE)
    W = np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]])
    cands = []
    for Rm in (U @ W @ Vt, U @ W.T @ Vt):
        if np.linalg.det(Rm) < 0:
            Rm = -Rm
        for t in (U[:, 2], -U[:, 2]):
            la, lb, _ = ray_depths(Rm, t, ra[inl], rb[inl])
            cands.append((int(((la > 0) & (lb > 0)).sum()), Rm, t))
    _, R, t = max(cands, key=lambda c: c[0])

    def res(p, m):
        E = skew(unit(p[3:])) @ rotmat(p[:3])
        nb = ra[m] @ E.T
        na = rb[m] @ E
        e1 = (rb[m] * nb).sum(1) / np.maximum(1e-12, np.linalg.norm(nb, axis=1))
        e2 = (ra[m] * na).sum(1) / np.maximum(1e-12, np.linalg.norm(na, axis=1))
        return np.concatenate([e1, e2]) * np.tile(scale[m], 2)
    p = np.r_[rotvec(R), t]
    for _ in range(2):
        p = least_squares(res, p, args=(inl,), loss="soft_l1", f_scale=1.0).x
        R, t = rotmat(p[:3]), unit(p[3:])
        inl = epipolar_error(skew(t) @ R, ra, rb) * scale < thr
        if inl.sum() < 8:
            return None
    la, lb, ang = ray_depths(R, t, ra, rb)
    good = inl & (la > 0) & (lb > 0) & (ang > math.radians(min_angle))
    return {"R": R, "t": t, "inl": inl, "good": good}


def rotation_from_directions(d, r, scale, thr=3.0, iters=60, rng=None):
    """Rotation R with r ~ R d for unit vectors d, r (n, 3), robust. Returns (R, inlier mask)."""
    rng = rng or np.random.default_rng(0)
    n = len(d)

    def kabsch(m):
        return nearest_rotation((r[m].T * 1.0) @ d[m])
    best = np.zeros(n, bool)
    for _ in range(iters):
        idx = rng.choice(n, 2, replace=False)
        a = np.c_[d[idx].T, np.cross(d[idx[0]], d[idx[1]])]
        b = np.c_[r[idx].T, np.cross(r[idx[0]], r[idx[1]])]
        if abs(np.linalg.det(a)) < 1e-9:
            continue
        R = nearest_rotation(b @ np.linalg.inv(a))
        inl = np.linalg.norm(d @ R.T - r, axis=1) * scale < thr
        if inl.sum() > best.sum():
            best = inl
    if best.sum() < 3:
        return None, best
    for _ in range(3):
        R = kabsch(best)
        best = np.linalg.norm(d @ R.T - r, axis=1) * scale < thr
        if best.sum() < 3:
            return None, best
    return R, best


def similarity(a, b):
    """Scale s, rotation R, shift t with b ~ s R a + t (Umeyama), for points (n, 3)."""
    ma, mb = a.mean(0), b.mean(0)
    A, B = a - ma, b - mb
    U, S, Vt = np.linalg.svd(B.T @ A / len(a))
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])
    R = U @ D @ Vt
    s = (S * np.diag(D)).sum() / max(1e-18, (A ** 2).sum() / len(a))
    return s, R, mb - s * R @ ma


def same_centre(xa, xb, thr=3.0, rng=None):
    """Share of matched points (n, 2) that one homography explains.

    Two views from one position differ by a homography whatever the room looks like,
    so nearly all true matches fit. From two positions, points at different depths do not.
    """
    H, inl = ransac_homography(np.asarray(xa, float), np.asarray(xb, float), thr, 300, rng)
    return 0.0 if H is None else float(inl.mean())


def rotation_focal(d, xy, width, thr=6.0, iters=400, rng=None):
    """Rotation and focal length of a view at a known position: (inliers, R, f) or None.

    d: unit vectors from the position to the points (n, 3); xy: centred pixels (n, 2).
    The angle between two points fixes the focal length, and the two then fix the rotation.
    """
    rng = rng or np.random.default_rng(0)
    n = len(d)
    if n < 6:
        return None
    i, j = rng.integers(0, n, iters), rng.integers(0, n, iters)
    m = np.linalg.norm(xy[i] - xy[j], axis=1) > 0.05 * width
    i, j = i[m], j[m]
    if len(i) == 0:
        return None
    want = (d[i] * d[j]).sum(1)
    lo, hi = np.full(len(i), math.log(0.4 * width)), np.full(len(i), math.log(40 * width))
    for _ in range(40):                        # the angle between two pixels shrinks as the focal length grows
        mid = (lo + hi) / 2
        f = np.exp(mid)[:, None]
        c = (unit(np.c_[xy[i], f]) * unit(np.c_[xy[j], f])).sum(1)
        lo, hi = np.where(c < want, mid, lo), np.where(c < want, hi, mid)
    f = np.exp((lo + hi) / 2)
    best = (0, None, None)
    for a, b, g in zip(i, j, f):
        r = pixel_rays(xy[[a, b]], g)
        A = np.c_[d[a], d[b], np.cross(d[a], d[b])]
        B = np.c_[r[0], r[1], np.cross(r[0], r[1])]
        if abs(np.linalg.det(A)) < 1e-9:
            continue
        R = nearest_rotation(B @ np.linalg.inv(A))
        c = d @ R.T
        with np.errstate(all="ignore"):
            e = np.linalg.norm(g * c[:, :2] / c[:, 2:3] - xy, axis=1)
        k = int(((e < thr) & (c[:, 2] > 0)).sum())
        if k > best[0]:
            best = (k, R, g)
    return best if best[1] is not None else None


def dlt_poses(X, xy, width, thr, iters=600, rng=None):
    """First guesses for `resect` without OpenCV: a full 3 x 4 camera from six points, by RANSAC.

    Six points on one plane do not fix a camera, so this needs a room with some depth in view.
    Returns [(inliers, rotation vector, translation, focal, inlier indices)], best first.
    """
    rng = rng or np.random.default_rng(0)
    n = len(X)
    if n < 8:
        return []
    c, sc = X.mean(0), max(1e-9, X.std())
    P = np.c_[(X - c) / sc, np.ones(n)]
    u = xy / width
    idx = np.array([rng.choice(n, 6, replace=False) for _ in range(iters)])
    A = np.zeros((iters, 12, 12))
    A[:, 0::2, 0:4] = A[:, 1::2, 4:8] = P[idx]
    A[:, 0::2, 8:] = -u[idx][:, :, 0, None] * P[idx]
    A[:, 1::2, 8:] = -u[idx][:, :, 1, None] * P[idx]
    M = np.linalg.svd(A)[2][:, -1].reshape(iters, 3, 4)
    out = []
    for m in M:
        K3 = m[2, :3]
        m = m / max(1e-12, np.linalg.norm(K3))
        if (P @ m[2] > 0).mean() < 0.5:
            m = -m
        r3 = m[2, :3]
        fx = [m[i, :3] - (m[i, :3] @ r3) * r3 for i in (0, 1)]         # picture centre taken as known
        f = float(np.sqrt(np.linalg.norm(fx[0]) * np.linalg.norm(fx[1])))
        if not 0.3 < f < 30:
            continue
        R = nearest_rotation(np.stack([fx[0] / f, fx[1] / f, r3]))
        t = np.array([m[0, 3] / f, m[1, 3] / f, m[2, 3]])
        q = P[:, :3] @ R.T + t
        with np.errstate(all="ignore"):
            e = np.linalg.norm(f * q[:, :2] / q[:, 2:3] - u, axis=1) * width
        inl = np.where((e < thr) & (q[:, 2] > 0))[0]
        if len(inl) >= 6:
            out.append((len(inl), rotvec(R), sc * t - R @ c, f * width, inl))
    return sorted(out, key=lambda r: -r[0])[:5]


FOCAL_NOTE_SD = 0.05       # a photo camera's note of its focal length is this good (natural log): zoom lenses report coarse steps
FOCAL_NOTE_WORST = 0.15    # further off than this, a start is not believed


def resect(X, xy, width, thr=8.0, rng=None, noted=None):
    """Position, rotation and focal length of a view from room points: (inliers, R, f, C) or None.

    Tries a row of focal lengths; each with RANSAC (three points and a check), then refines.
    With `noted`, the focal length in pixels that the camera wrote down, only lengths near it.
    """
    span = (0.45 * width, 30 * width) if noted is None else (noted * math.exp(-FOCAL_NOTE_WORST), noted * math.exp(FOCAL_NOTE_WORST))
    row = [g * width for g in (0.8, 0.95, 1.15, 1.4, 1.7, 2.1, 2.6, 3.2, 4.0)] if noted is None else [noted * g for g in (0.95, 1.0, 1.05)]
    from scipy.optimize import least_squares
    try:
        import cv2
    except ImportError:
        cv2 = None
    best = (0, None, None, None)

    def one(f, t, iters):
        K = np.array([[f, 0, 0], [0, f, 0], [0, 0, 1.0]])
        try:
            ok, rv, tv, inl = cv2.solvePnPRansac(X.astype(np.float64), xy.astype(np.float64), K, None, iterationsCount=iters,
                                                 reprojectionError=t, confidence=0.9999, flags=cv2.SOLVEPNP_AP3P)
        except cv2.error:
            return None
        if not ok or inl is None or len(inl) < 6:
            return None
        return len(inl), rv.ravel(), tv.ravel(), f, inl.ravel()
    if cv2 is None:
        tries = dlt_poses(X, xy, width, 4 * thr, rng=rng)
    else:
        tries = [r for r in (one(f, 2 * thr, 300) for f in row) if r]
    for r in sorted(tries, key=lambda r: -r[0])[:3]:
        p, inl = np.r_[r[1], r[2], math.log(min(max(r[3], span[0] * 1.001), span[1] / 1.001))], r[4]

        def res(p, m):
            c = X[m] @ rotmat(p[:3]).T + p[3:6]
            return (math.exp(p[6]) * c[:, :2] / np.maximum(1e-6, c[:, 2:3]) - xy[m]).ravel()
        for t in (2 * thr, thr, thr):
            if len(inl) < 6:
                break
            p = least_squares(res, p, args=(inl,), loss="soft_l1", f_scale=2.0, x_scale="jac", max_nfev=60,
                              bounds=(np.r_[np.full(6, -np.inf), math.log(span[0])],
                                      np.r_[np.full(6, np.inf), math.log(span[1])])).x
            e = np.linalg.norm(res(p, np.arange(len(X))).reshape(-1, 2), axis=1)
            front = (X @ rotmat(p[:3]).T + p[3:6])[:, 2] > 0
            inl = np.where((e < t) & front)[0]
        if len(inl) > best[0]:
            R = rotmat(p[:3])
            best = (len(inl), R, math.exp(p[6]), -R.T @ p[3:6])
    return best if best[1] is not None else None


def pose_from_plane(P, xy, width, H=None):
    """View of a flat target: points P (n, 2) on the plane z = 0 and centred pixels xy.

    Returns (R, centre, focal, error in pixels, relative uncertainty of the focal length).
    A target seen head-on says little about the focal length: look at the last number.
    """
    from scipy.optimize import least_squares
    X = np.c_[P, np.zeros(len(P))]
    H = fit_homography(P, xy) if H is None else H
    best = None

    def res(p):
        c = X @ rotmat(p[:3]).T + p[3:6]
        return (math.exp(p[6]) * c[:, :2] / np.maximum(1e-6, c[:, 2:3]) - xy).ravel()
    for g in (0.8, 1.3, 2.2, 4.0):
        M = np.diag([1 / (g * width), 1 / (g * width), 1.0]) @ H
        M = M if (P.mean(0) @ M[2, :2] + M[2, 2]) > 0 else -M
        s = 2 / (np.linalg.norm(M[:, 0]) + np.linalg.norm(M[:, 1]))
        R = nearest_rotation(np.c_[M[:, 0] * s, M[:, 1] * s, np.cross(M[:, 0], M[:, 1]) * s * s])
        r = least_squares(res, np.r_[rotvec(R), M[:, 2] * s, math.log(g * width)], x_scale="jac", max_nfev=100,
                          bounds=(np.r_[np.full(6, -np.inf), math.log(0.45 * width)],
                                  np.r_[np.full(6, np.inf), math.log(60 * width)]))
        if best is None or r.cost < best.cost:
            best = r
    p, err = best.x, math.sqrt(2 * best.cost / len(P))
    var = np.linalg.pinv(best.jac.T @ best.jac)[6, 6] * max(err, 0.5) ** 2
    R = rotmat(p[:3])
    return R, -R.T @ p[3:6], math.exp(p[6]), err, math.sqrt(var)


FOCAL_GRID = (0.75, 1.1, 1.6, 2.4, 3.5, 5.2, 7.7, 11.5)   # focal guesses, in image widths


class Solver:
    """Stations, views and points from matched image features.

    views: list of {"station": key, "width": w, "height": h}. Views of one station share
    one position. obs: view index, track index and pixel position of every feature; a
    track is one room point seen in several views. A single frame of a continuous take by hand may
    carry "take" and "time" (seconds): whoever holds the camera walks, but does not jump. "focal" is a
    focal length in pixels that the camera itself wrote down.
    """

    def __init__(self, views, ov, ot, oxy, seed=0, log=print):
        self.log = log
        self.rng = np.random.default_rng(seed)
        self.keys = sorted({v["station"] for v in views}, key=str)
        self.st = np.array([self.keys.index(v["station"]) for v in views])
        self.width = np.array([float(v["width"]) for v in views])
        dev = [str(v.get("camera") or v["station"]) for v in views]        # the physical camera, for its lens
        self.device = np.unique(dev, return_inverse=True)[1].ravel()
        ctr = np.array([[v["width"] / 2.0, v["height"] / 2.0] for v in views])
        self.V, self.S = len(views), len(self.keys)
        self.ov, self.ot = np.asarray(ov), np.asarray(ot)
        self.xy = np.asarray(oxy, float) - ctr[self.ov]
        self.T = int(self.ot.max()) + 1
        self.R = np.tile(np.eye(3), (self.V, 1, 1))
        self.f = np.full(self.V, np.nan)
        self.k = np.zeros(self.V)
        self.C = np.full((self.S, 3), np.nan)
        self.X = np.full((self.T, 3), np.nan)
        self.vplaced = np.zeros(self.V, bool)
        self.ok = np.ones(len(self.ov), bool)
        self.by_view = [np.where(self.ov == v)[0] for v in range(self.V)]
        self.clusters = []
        self.hold = np.zeros(self.V, bool)          # views left out until register()
        self.always = np.zeros(0, int)              # tracks that take part in every refinement
        self.level = None                           # weak knowledge of the cameras' height: (up, height, spread)
        self.take = [v.get("take") for v in views]
        self.time = np.array([float(v.get("time") or 0.0) for v in views])
        self.noted = np.array([float(v.get("focal") or np.nan) for v in views])      # focal lengths the cameras wrote down
        self.event = np.unique([str(v.get("event")) for v in views], return_inverse=True)[1].ravel()
        self.home = self.ot                         # the tracks as matched; part_evenings() may split them by event
        self.home_T = self.T
        self.torn = np.zeros(self.T, bool)          # tracks without a majority for any one place
        self.anchor = None                          # (track indices, their true places): keeps the frame where it is

    # ---- within one station: views differ by a rotation and a zoom

    def calibrate(self, only=None):
        """Group each station's views into clusters linked by overlap, with focal and rotation guesses."""
        mask = ~self.hold if only is None else (np.asarray(only) & ~self.hold)
        for s in range(self.S):
            vs = [v for v in range(self.V) if self.st[v] == s and mask[v]]
            if not vs:
                continue
            links = {}
            for a in range(len(vs)):
                for b in range(a + 1, len(vs)):
                    ia, ib = self.by_view[vs[a]], self.by_view[vs[b]]
                    _, ja, jb = np.intersect1d(self.ot[ia], self.ot[ib], return_indices=True)
                    if len(ja) < 15:
                        continue
                    xa, xb = self.xy[ia[ja]], self.xy[ib[jb]]
                    H, inl = ransac_homography(xa, xb, 3.0, 200, self.rng)
                    if H is not None and inl.sum() >= 12:
                        links[(a, b)] = (H, xa[inl], xb[inl])
            comp = list(range(len(vs)))
            for a, b in links:
                ca, cb = comp[a], comp[b]
                comp = [ca if c == cb else c for c in comp]
            for c in sorted(set(comp)):
                loc = [i for i in range(len(vs)) if comp[i] == c]
                sub = {(loc.index(a), loc.index(b)): v for (a, b), v in links.items() if comp[a] == c}
                cl = {"station": s, "views": [vs[i] for i in loc], "placed": False}
                cl["cands"] = self.pano_candidates(cl["views"], sub)
                self.clusters.append(cl)
                if len(loc) > 1:
                    self.log("station %s: cluster of %d views, %d focal candidate(s), first %s" % (
                        self.keys[s], len(loc), len(cl["cands"]),
                        np.round(cl["cands"][0]["f"] / self.width[cl["views"]], 2)[:6]))

    def pano_candidates(self, vs, links):
        w = self.width[vs[0]]
        if len(vs) == 1:
            return [{"f": np.array([g * w]), "R": np.eye(3)[None], "cost": 0.0} for g in FOCAL_GRID]
        fits = [self.pano_fit(vs, links, g * w, False) for g in (0.9, 2.2, 5.5)]
        best = min(fits, key=lambda c: c["cost"])
        fr = best["f"][best["ref"]]
        alt = [self.pano_fit(vs, links, fr * m, True) for m in (0.6, 1.6)]
        if all(c["cost"] > 1.15 * best["cost"] + 0.05 for c in alt):
            return [best]                  # the pans pin the focal length down
        # too little pan to tell: keep the whole range open, the other stations decide
        return [best] + [self.pano_fit(vs, links, g * w, True) for g in FOCAL_GRID]

    def pano_fit(self, vs, links, g, fix_ref):
        """Rotations and focal lengths of one cluster from its homographies, reference focal near g."""
        from scipy.optimize import least_squares
        from scipy.sparse import coo_matrix
        n = len(vs)
        wt = np.zeros(n)
        for (a, b), (_, xa, _) in links.items():
            wt[a] += len(xa)
            wt[b] += len(xa)
        ref = int(np.argmax(wt))
        Hto = {ref: np.eye(3)}
        grew = True
        while grew:
            grew = False
            for (a, b), (H, _, _) in links.items():
                if a in Hto and b not in Hto:
                    Hto[b] = H @ Hto[a]
                    grew = True
                elif b in Hto and a not in Hto:
                    Hto[a] = np.linalg.inv(H) @ Hto[b]
                    grew = True
        rv, lf = np.zeros((n, 3)), np.full(n, math.log(g))
        for v, H in Hto.items():
            A = H @ np.diag([g, g, 1.0])
            if np.linalg.det(A) < 0:
                A = -A
            s = np.linalg.norm(A[2])
            fv = math.sqrt((A[0] @ A[0] + A[1] @ A[1]) / 2) / s
            fv = min(max(fv, 0.3 * self.width[vs[v]]), 60 * self.width[vs[v]])
            lf[v] = math.log(fv)
            rv[v] = rotvec(nearest_rotation(np.diag([1 / fv, 1 / fv, 1.0]) @ A / s))
        ia, ib, xa, xb = [], [], [], []
        for (a, b), (_, pa, pb) in links.items():
            if len(pa) > 300:
                sel = self.rng.choice(len(pa), 300, replace=False)
                pa, pb = pa[sel], pb[sel]
            for i, j, p, q in ((a, b, pa, pb), (b, a, pb, pa)):
                ia.append(np.full(len(p), i))
                ib.append(np.full(len(p), j))
                xa.append(p)
                xb.append(q)
        ia, ib, xa, xb = np.concatenate(ia), np.concatenate(ib), np.concatenate(xa), np.concatenate(xb)
        free = np.ones(4 * n, bool)
        free[3 * ref:3 * ref + 3] = False
        if fix_ref:
            free[3 * n + ref] = False
        p0 = np.r_[rv.ravel(), lf]

        def res(x):
            p = p0.copy()
            p[free] = x
            R = rotmat(p[:3 * n].reshape(n, 3))
            f = np.exp(np.clip(p[3 * n:], 4.0, 13.0))
            ray = np.einsum("nji,nj->ni", R[ia], np.c_[xa / f[ia, None], np.ones(len(xa))])
            q = np.einsum("nij,nj->ni", R[ib], ray)
            return (f[ib, None] * q[:, :2] / np.maximum(1e-6, q[:, 2:3]) - xb).ravel()
        rows = np.repeat(np.arange(2 * len(ia)), 8)
        cols = np.repeat(np.c_[3 * ia[:, None] + np.arange(3), 3 * n + ia[:, None],
                               3 * ib[:, None] + np.arange(3), 3 * n + ib[:, None]], 2, axis=0).ravel()
        S = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(2 * len(ia), 4 * n)).tocsr()[:, free]
        r = least_squares(res, p0[free], jac_sparsity=S, loss="soft_l1", f_scale=1.5, x_scale="jac", max_nfev=40)
        p = p0.copy()
        p[free] = r.x
        cost = float(np.sqrt(np.minimum(res(r.x) ** 2, 25.0).mean()))
        return {"f": np.exp(p[3 * n:]), "R": rotmat(p[:3 * n].reshape(n, 3)), "cost": cost, "ref": ref}

    # ---- rays

    def cluster_rays(self, cl, cand):
        """Tracks seen by a cluster with their mean ray in the cluster frame and pixel scale."""
        tr, ray, sc = [], [], []
        for i, v in enumerate(cl["views"]):
            o = self.by_view[v][self.ok[self.by_view[v]]]
            tr.append(self.ot[o])
            ray.append(pixel_rays(self.xy[o], cand["f"][i], self.k[v]) @ cand["R"][i])
            sc.append(np.full(len(o), cand["f"][i]))
        return self.group(np.concatenate(tr), np.concatenate(ray), np.concatenate(sc))

    def station_rays(self, s):
        """Tracks seen by the placed views of a station, with mean world ray and pixel scale."""
        o = np.where(self.ok & self.vplaced[self.ov] & (self.st[self.ov] == s))[0]
        return self.group(self.ot[o], self.world_rays(o), self.f[self.ov[o]])

    def world_rays(self, o):
        v = self.ov[o]
        return np.einsum("nji,nj->ni", self.R[v], pixel_rays(self.xy[o], self.f[v], self.k[v]))

    @staticmethod
    def group(tr, ray, sc):
        u, inv = np.unique(tr, return_inverse=True)
        acc = np.zeros((len(u), 3))
        np.add.at(acc, inv, ray)
        s = np.zeros(len(u))
        np.add.at(s, inv, sc)
        return u, unit(acc), s / np.bincount(inv, minlength=len(u))

    @staticmethod
    def common(A, B):
        _, ia, ib = np.intersect1d(A[0], B[0], return_indices=True)
        sc = 1.0 / np.sqrt(1.0 / A[2][ia] ** 2 + 1.0 / B[2][ib] ** 2)
        return A[0][ia], A[1][ia], B[1][ib], sc

    # ---- placing clusters

    def set_cluster(self, cl, cand, Rw):
        """Place a cluster: Rw turns world directions into the cluster frame."""
        for i, v in enumerate(cl["views"]):
            self.R[v] = cand["R"][i] @ Rw
            self.f[v] = cand["f"][i]
            self.vplaced[v] = True
        cl["placed"] = True

    def start(self):
        """Pick the pair of clusters with the best two-view geometry and place it."""
        pairs = []
        for a in range(len(self.clusters)):
            for b in range(a + 1, len(self.clusters)):
                ca, cb = self.clusters[a], self.clusters[b]
                if ca["station"] == cb["station"]:
                    continue
                n = len(np.intersect1d(self.cluster_rays(ca, ca["cands"][0])[0],
                                       self.cluster_rays(cb, cb["cands"][0])[0]))
                if n >= 20:
                    pairs.append((n, a, b))
        pairs.sort(reverse=True)
        best = None
        for n, a, b in pairs[:6]:
            ca, cb = self.clusters[a], self.clusters[b]
            for xa in ca["cands"]:
                A = self.cluster_rays(ca, xa)
                for xb in cb["cands"]:
                    _, ra, rb, sc = self.common(A, self.cluster_rays(cb, xb))
                    rp = relative_pose(ra, rb, sc, rng=self.rng)
                    if rp is not None and (best is None or rp["good"].sum() > best[0]):
                        best = (int(rp["good"].sum()), ca, cb, xa, xb, rp)
        if best is None or best[0] < 12:
            return False
        n, ca, cb, xa, xb, rp = best
        self.set_cluster(ca, xa, np.eye(3))
        self.set_cluster(cb, xb, rp["R"])
        self.C[ca["station"]] = 0.0
        self.C[cb["station"]] = -rp["R"].T @ rp["t"]
        self.log("start: stations %s and %s, %d points with parallax" % (
            self.keys[ca["station"]], self.keys[cb["station"]], n))
        return True

    def try_place(self, cl):
        """Best placement of an unplaced cluster against the current model: (score, apply)."""
        s = cl["station"]
        have = np.isfinite(self.X[:, 0])
        best = (0, None)
        if np.isfinite(self.C[s, 0]):               # position known: only the rotation is needed
            for cand in cl["cands"]:
                tr, ray, sc = self.cluster_rays(cl, cand)
                m = have[tr]
                if m.sum() < 6:
                    continue
                d = unit(self.X[tr[m]] - self.C[s])
                Rw, inl = rotation_from_directions(d, ray[m], sc[m], rng=self.rng)
                if Rw is not None and inl.sum() > best[0]:
                    best = (int(inl.sum()), (cand, Rw, None))
            return best
        if self.support(cl) < 8:
            return best
        # the two placed stations that share the most tracks with this cluster
        mine = np.unique(np.concatenate([self.ot[self.by_view[v]] for v in cl["views"]]))
        o = np.where(self.ok & self.vplaced[self.ov] & np.isin(self.ot, mine))[0]
        cnt = np.bincount(self.st[self.ov[o]], minlength=self.S)
        order = [p for p in np.argsort(-cnt)[:2] if cnt[p] >= 8]
        base = {p: self.station_rays(p) for p in order}
        for cand in cl["cands"]:
            B = self.cluster_rays(cl, cand)
            m = have[B[0]]
            if m.sum() < 8:
                continue
            for p in order:
                _, ra, rb, sc = self.common(base[p], B)
                rp = relative_pose(ra, rb, sc, rng=self.rng, iters=200)
                if rp is None:
                    continue
                Rw = rp["R"]
                X, w, f = self.X[B[0][m]], B[1][m] @ Rw, B[2][m]
                wgt = np.ones(len(X))
                for _ in range(6):
                    A = wgt[:, None, None] * (np.eye(3) - w[:, :, None] * w[:, None, :])
                    try:
                        C = np.linalg.solve(A.sum(0), np.einsum("nij,nj->i", A, X))
                    except np.linalg.LinAlgError:
                        break
                    e = np.linalg.norm(unit(X - C) - w, axis=1) * f
                    wgt = 1.0 / (1.0 + (e / 2.0) ** 2)
                else:
                    score = int((e < 4.0).sum())
                    if score > best[0]:
                        best = (score, (cand, Rw, C))
        return best

    def support(self, cl):
        """How many of a cluster's tracks already have a room point."""
        o = np.concatenate([self.by_view[v] for v in cl["views"]])
        return int(np.isfinite(self.X[np.unique(self.ot[o[self.ok[o]]]), 0]).sum())

    def grow(self):
        """Place the remaining clusters one at a time, best supported first."""
        while True:
            self.triangulate()
            self.bundle()
            self.triangulate()
            todo = [c for c in self.clusters if not c["placed"]]
            if not todo:
                return
            todo = sorted(todo, key=lambda c: -self.support(c))[:6]
            tries = [(self.try_place(c), c) for c in todo]
            (score, how), cl = max(tries, key=lambda t: t[0][0])
            if score < 8:
                self.log("%d cluster(s) could not be placed" % len(todo))
                return
            self.place(cl, how)
            self.log("placed station %s (%d views) on %d points" % (self.keys[cl["station"]], len(cl["views"]), score))

    def place(self, cl, how):
        """Put a cluster into the model and settle it against the points that exist."""
        cand, Rw, C = how
        self.set_cluster(cl, cand, Rw)
        if C is not None:
            self.C[cl["station"]] = C
        for fs in (10.0, 4.0, 2.0):
            self.bundle(fix_model=True, only_views=cl["views"], f_scale=fs)

    # ---- points

    def active(self):
        return np.where(self.ok & self.vplaced[self.ov])[0]

    def triangulate(self, min_angle=1.0, thr=4.0, rounds=2):
        """Room points for all tracks seen from two or more placed stations.

        A track may hold views that do not belong to it or that stand wrong. The point is fitted so that
        views far off count for little, then all views more than `thr` pixels off are dropped together;
        the point stays when at least half of its views (and at least two) agree on it, from directions
        at least `min_angle` degrees apart. Dropping one view at a time would lose the points that a
        hundred views see, and those are the best ones.
        """
        o = self.active()
        t, d, c = self.ot[o], self.world_rays(o), self.C[self.st[self.ov[o]]]
        outer = d[:, :, None] * d[:, None, :]
        A = (np.eye(3) - outer).reshape(-1, 9)
        b = c - d * (d * c).sum(1, keepdims=True)
        self.X = np.full((self.T, 3), np.nan)

        def fit(w, todo):
            """Weighted least squares for the tracks in todo."""
            q = np.where(todo[t])[0]
            M = np.stack([np.bincount(t[q], w[q] * A[q, k], self.T) for k in range(9)], 1).reshape(-1, 3, 3)
            r = np.stack([np.bincount(t[q], w[q] * b[q, k], self.T) for k in range(3)], 1)
            total = np.bincount(t[q], w[q], self.T)
            good = todo & (np.abs(np.linalg.det(M)) > 1e-12 * np.maximum(total, 1e-9) ** 3)
            self.X[todo] = np.nan
            self.X[good] = np.linalg.solve(M[good], r[good][:, :, None])[:, :, 0]
            e, depth = self.residual(o)
            return np.where(np.isfinite(e) & (depth > 0), e, 1e9)
        count = np.bincount(t, minlength=self.T)
        todo = count >= 2
        e = fit(np.ones(len(o)), todo)
        worst = np.zeros(self.T)
        np.maximum.at(worst, t, e)
        hard = todo & (worst > thr) & (count >= 3)         # only these have anything to sort out
        for _ in range(8 if hard.any() else 0):
            q = np.where(hard[t])[0]
            q = q[np.lexsort((e[q], t[q]))]                # the middle error of every track sets how far off is far
            first = np.r_[0, np.where(np.diff(t[q]))[0] + 1]
            size = np.diff(np.r_[first, len(q)])
            middle = np.zeros(self.T)
            middle[t[q][first]] = e[q][first + (size - 1) // 2]
            scale = np.clip(1.5 * middle, thr, 1e6)[t]
            e = fit(1.0 / (1.0 + (e / scale) ** 2) ** 2, hard)
        for _ in range(rounds):                            # a plain fit to the views that agree
            fits = e <= thr
            if not (hard[t] & ~fits).any():
                break
            e = fit(np.where(hard[t], fits, True).astype(float), hard)
        fits = e <= thr
        n = np.bincount(t, fits, self.T)
        msum = np.stack([np.bincount(t, fits * d[:, k], self.T) for k in range(3)], 1)
        dev = np.where(fits, np.arccos(np.clip((d * unit(msum)[t]).sum(1), -1, 1)), 0.0)
        spread = np.zeros(self.T)
        np.maximum.at(spread, t, dev)
        keep = (n >= 2) & (n >= 0.5 * count) & ((count >= 3) | (n == count)) & (2 * spread >= math.radians(min_angle))
        self.X[~keep] = np.nan
        self.ok[o[~fits & keep[t]]] = False
        self.torn = (count >= 3) & (n < 0.5 * count)
        return int(np.isfinite(self.X[:, 0]).sum())

    def part_evenings(self, thr=8.0):
        """Split the tracks of things that were moved between events (a lectern, plants, chairs).

        The same thing is matched in the pictures of every evening, but it stands still for one evening
        only. An evening whose views mostly disagree with a track's point gets a track of its own, and
        comes back when it agrees after all. What is fixed to the building keeps the evenings together.
        Call it after triangulate(). Returns how many evenings of tracks changed sides.
        """
        E = int(self.event.max()) + 1
        if E < 2:
            return 0
        if self.T == self.home_T:
            self.T = self.home_T * (1 + E)
            self.X = np.concatenate([self.X, np.full((self.T - self.home_T, 3), np.nan)])
            self.torn = np.concatenate([self.torn, np.zeros(self.T - self.home_T, bool)])
        pair, P = self.home * E + self.event[self.ov], self.home_T * E
        o = np.where(self.vplaced[self.ov])[0]
        e, depth = self.residual(o, self.home[o])
        have = np.isfinite(self.X[self.home[o], 0])
        fits = have & (depth > 0) & (np.nan_to_num(e, nan=1e9) < thr)
        n, good = np.bincount(pair[o], have, P), np.bincount(pair[o], fits, P)
        apart = np.zeros(P, bool)
        apart[pair[self.ot != self.home]] = True
        want = np.where(n > 0, np.where(apart, good < 0.6 * n, good < 0.5 * n), apart)
        # no place suits the majority: the evening that saw it most keeps the track, the others leave
        size = np.bincount(pair[o], self.ot[o] == self.home[o], P).reshape(-1, E)
        t = np.where(self.torn[:self.home_T])[0]
        out = np.ones((len(t), E), bool)
        out[np.arange(len(t)), size[t].argmax(1)] = False
        want = want.reshape(-1, E)
        want[t] |= out & (size[t] > 0)
        if len(self.always):
            want[self.always] = False
        want = want.ravel()
        seen = np.zeros(P, bool)
        seen[pair] = True
        changed = int((seen & (want != apart)).sum())
        if changed:                            # the points are made again by the next triangulate()
            self.ot = np.where(want[pair], self.home_T + pair, self.home)
            self.X[self.home_T:] = np.nan
        return changed

    def residual(self, o, track=None):
        """Reprojection error in pixels and depth for observations o (nan where there is no point)."""
        v = self.ov[o]
        xc = np.einsum("nij,nj->ni", self.R[v], self.X[self.ot[o] if track is None else track] - self.C[self.st[v]])
        with np.errstate(all="ignore"):
            u = xc[:, :2] / xc[:, 2:3]
            pred = self.f[v, None] * (1 + self.k[v, None] * (u ** 2).sum(1, keepdims=True)) * u
            return np.linalg.norm(pred - self.xy[o], axis=1), xc[:, 2]

    # ---- bundle adjustment

    def walk(self, dt):
        """How far somebody who films by hand may have moved after dt seconds (one sigma, in display heights).

        A random walk: 0.16 after ten seconds, 0.5 after a hundred; whoever really walks is allowed
        for by testing at four sigma, and measurements outweigh it wherever they fix the position.
        """
        return 0.05 * np.sqrt(np.maximum(np.abs(dt), 1.0))

    def steps(self):
        """Neighbouring placed frames of every take: [(view before, view after, sigma of the distance)]."""
        if not self.level:                          # the size of the model is not known: no opinion
            return []
        out, takes = [], {}
        for v in np.where(self.vplaced)[0]:
            if self.take[v] is not None:
                takes.setdefault(self.take[v], []).append(v)
        for vs in takes.values():
            vs = sorted(vs, key=lambda v: self.time[v])
            out += [(a, b, float(self.walk(self.time[b] - self.time[a]))) for a, b in zip(vs, vs[1:])]
        return out

    def drop_jumps(self):
        """Take out frames of a take that stand further from the frame before or after than anybody walks.

        Of the two the more zoomed-in one goes: its distance is the less certain. Returns how many went.
        """
        n = 0
        while True:
            bad = [(np.linalg.norm(self.C[self.st[a]] - self.C[self.st[b]]) / sd, a, b) for a, b, sd in self.steps()]
            bad = max(bad, default=(0.0, 0, 0))
            if bad[0] <= 4.0:
                return n
            v = max(bad[1:], key=lambda q: self.f[q])
            self.vplaced[v] = False
            self.C[self.st[v]] = np.nan
            n += 1

    def expected_place(self, v):
        """Where a frame of a take should be from the placed frames before and after it: (position, sigma) or None."""
        if not self.level or self.take[v] is None:
            return None
        near = [q for q in np.where(self.vplaced)[0] if self.take[q] == self.take[v] and q != v]
        if not near:
            return None
        before = max((q for q in near if self.time[q] <= self.time[v]), key=lambda q: self.time[q], default=None)
        after = min((q for q in near if self.time[q] > self.time[v]), key=lambda q: self.time[q], default=None)
        if before is None or after is None:
            q = before if after is None else after
            return self.C[self.st[q]], float(self.walk(self.time[q] - self.time[v]))
        a, b = self.time[v] - self.time[before], self.time[after] - self.time[v]
        return (b * self.C[self.st[before]] + a * self.C[self.st[after]]) / (a + b), float(self.walk(min(a, b)))

    def places(self, near=0.05):
        """Number of the place of every station: stations closer together than `near` of their distance
        to what they see are one place.

        Fifty frames from a camera in the hand of somebody who stands still are not fifty opinions.
        """
        o = self.active()
        o = o[np.isfinite(self.X[self.ot[o], 0])]
        out = np.full(self.S, -1)
        if len(o) == 0:
            return np.arange(self.S)
        st = self.st[self.ov[o]]
        d = np.linalg.norm(self.X[self.ot[o]] - self.C[st], axis=1)
        here = np.where(np.isfinite(self.C[:, 0]))[0]
        reach = np.full(self.S, np.median(d))
        order = np.argsort(st, kind="stable")
        for q, part in zip(*(lambda u, i: (u, np.split(d[order], i[1:])))(*np.unique(st[order], return_index=True))):
            reach[q] = np.median(part)
        n = 0
        for q in here[np.argsort(-np.bincount(st, minlength=self.S)[here], kind="stable")]:
            if out[q] < 0:
                m = here[(out[here] < 0) & (np.linalg.norm(self.C[here] - self.C[q], axis=1) < near * reach[q])]
                out[m], out[q] = n, n
                n += 1
        out[out < 0] = n + np.arange((out < 0).sum())
        return out

    def crowd(self):
        """For every view: how many placed views share its place."""
        pl = self.places()[self.st]
        return np.maximum(1, np.bincount(pl[self.vplaced], minlength=pl.max() + 1)[pl])

    def pick_tracks(self, o, quota):
        """Enough tracks for a refinement: the longest first, until every view has `quota` of them.

        Within a view the picks are spread over the picture: each of 8 x 5 fields has its own quota.
        Many views from one place share the quota of four.
        """
        t = self.ot[o]
        cell = np.clip(((self.xy[o] / self.width[self.ov[o], None] + [0.5, 0.28125]) * [8, 8 * 1.1111]).astype(int), 0, [7, 4])
        key = self.ov[o] * 40 + cell[:, 0] * 5 + cell[:, 1]
        mine = np.clip(4.0 * quota / self.crowd(), min(60, quota), quota)
        want = np.repeat(np.maximum(1, mine / 20).astype(int), 40)
        u, inv, n = np.unique(t, return_inverse=True, return_counts=True)
        by = np.argsort(inv, kind="stable")
        at = np.concatenate([[0], np.cumsum(n)])
        order = np.lexsort((self.rng.random(len(u)), -np.minimum(n, 12)))
        take = np.isin(u, self.always)
        key = key[by]
        for i in order:
            k = key[at[i]:at[i + 1]]
            if (want[k] > 0).any():
                take[i] = True
                want[k] -= 1
        return o[take[inv]]

    def bundle(self, free_k=False, fix_model=False, only_views=None, max_nfev=40, f_scale=2.0, quota=400):
        """Refine stations, views and points together. Views of one station keep one position.

        fix_model holds every point, and every station and view not in only_views.
        Of many tracks only about `quota` per view take part (0 = all); the other points keep
        their place until the next triangulate().
        Levenberg-Marquardt with a soft loss; the points are eliminated in every step (Schur
        complement), so the time goes with the number of observations.
        """
        from scipy.sparse import bsr_matrix, coo_matrix
        o = self.active()
        o = o[np.isfinite(self.X[self.ot[o], 0])]
        # a wrong match can put a room point behind a view that was just placed: its error has no bound, and
        # shrinking the focal length to nothing would be the cheapest answer to it
        o = o[self.residual(o)[1] > 0]
        if only_views is not None and fix_model:
            o = o[np.isin(self.ov[o], only_views)]
        elif quota and len(o) > quota * self.vplaced.sum():
            o = self.pick_tracks(o, quota)
        if len(o) < 10:
            return None
        v, s = self.ov[o], self.st[self.ov[o]]
        pt, pi = np.unique(self.ot[o], return_inverse=True)
        S, V, P = self.S, self.V, len(pt)
        # lenses: views of one camera at nearly one zoom share the distortion term
        lens = np.unique(np.c_[self.device, np.round(np.log(np.where(self.vplaced, self.f, 1.0)) / 0.08)], axis=0,
                         return_inverse=True)[1].ravel()
        L = int(lens.max()) + 1
        oW, oF, oK, n = 3 * S, 3 * S + 3 * V, 3 * S + 4 * V, 3 * S + 4 * V + L
        free = np.zeros(n, bool)
        vs = np.unique(v) if only_views is None else np.asarray(only_views)
        free[(oW + 3 * vs[:, None] + np.arange(3)).ravel()] = True
        free[oF + vs] = True
        ss = np.unique(self.st[vs])
        if fix_model:
            ss = np.array([x for x in ss if set(np.where((self.st == x) & self.vplaced)[0]) <= set(vs)], int)
        if len(ss):
            free[(3 * ss[:, None] + np.arange(3)).ravel()] = True
        if free_k:
            free[oK + np.unique(lens[vs])] = True
        col = np.cumsum(free) - 1
        nc = int(free.sum())
        kl, kmax = np.zeros(L), np.zeros(L)
        np.maximum.at(kmax, lens, np.nan_to_num(self.f, nan=0.0) ** 2 / (0.3 * self.width ** 2))
        for q in range(L):                     # a camera's views may come with different values
            m = (lens == q) & self.vplaced
            kl[q] = np.median(self.k[m]) if m.any() else 0.0
        ksd = 0.03 * np.maximum(kmax, 1e-9)    # a lens moves the picture's corners by a few percent at most
        cur = [np.nan_to_num(self.C).copy(), self.R.copy(), np.log(np.where(self.vplaced, self.f, 1.0)), kl, self.X[pt].copy()]
        lo, hi = np.log(0.4 * self.width), np.log(60 * self.width)
        xy, N = self.xy[o], len(o)
        # a noted focal length weighs as much as ten features. One is enough in a made-up room, where errors are
        # independent; in real photographs they are not, and views ran 20% off at no gain in picture error
        fv, fsd = vs[np.isfinite(self.noted[vs])], FOCAL_NOTE_SD / math.sqrt(10)
        f0 = np.log(self.noted[fv])
        # the anchor's points are in every refinement: many views of it from one place weigh as much as four
        W = np.where(np.isin(self.ot[o], self.always), np.minimum(1.0, 4.0 / self.crowd()[v]), 1.0) if len(self.always) else np.ones(N)

        steps = [(int(self.st[a]), int(self.st[b]), sd) for a, b, sd in self.steps()]
        if steps:
            fs = np.zeros(S, bool)
            fs[ss] = True
            steps = [q for q in steps if fs[q[0]] or fs[q[1]]]
        sa, sb, ssd = (np.array([q[i] for q in steps]) for i in range(3)) if steps else (None, None, None)

        def project(q):
            C, R, lf, k, X = q
            xc = np.einsum("nij,nj->ni", R[v], X[pi] - C[s])
            z = np.maximum(1e-6, xc[:, 2])
            u = xc[:, :2] / z[:, None]
            r2 = (u ** 2).sum(1)
            g = np.exp(lf[v]) * (1 + k[lens[v]] * r2)
            return xc, z, u, r2, g, g[:, None] * u - xy

        def cost(r, q):
            c = float((W * (np.sqrt(1 + (r ** 2).sum(1) / f_scale ** 2) - 1)).sum())
            if self.level:                     # a camera far above or below the others costs like a few pixels
                c += 0.25 * float((((q[0][tall] @ self.level[0] - self.level[1]) / self.level[2]) ** 2).sum()) / f_scale ** 2
            if steps:
                c += 0.5 * float((((q[0][sa] - q[0][sb]) / ssd[:, None]) ** 2).sum()) / f_scale ** 2
            if free_k:
                c += 0.25 * float(((q[3] / ksd) ** 2)[free[oK:]].sum()) / f_scale ** 2
            if len(fv):
                c += 0.5 * float((((q[2][fv] - f0) / fsd) ** 2).sum()) / f_scale ** 2
            return c

        def step_to(q, dc, dx):
            full = np.zeros(n)
            full[free] = dc
            return [q[0] + full[:oW].reshape(S, 3), np.einsum("nij,njk->nik", rotmat(full[oW:oF].reshape(V, 3)), q[1]),
                    np.clip(q[2] + full[oF:oK], lo, hi), np.clip(q[3] + full[oK:], -0.08 * kmax, 0.08 * kmax), q[4] + dx]
        tall = ss[np.isfinite(self.C[ss, 0])] if len(ss) else ss
        cols = np.c_[3 * s[:, None] + np.arange(3), oW + 3 * v[:, None] + np.arange(3), oF + v[:, None], oK + lens[v][:, None]]
        rows = np.repeat(np.arange(2 * N).reshape(N, 2, 1), 8, 2)
        cc = np.repeat(cols[:, None, :], 2, 1)
        use = free[cc]
        lam, state = 1e-4, project(cur)
        now = cost(state[5], cur)
        ridge = 1e-9
        for _ in range(max_nfev):
            xc, z, u, r2, g, r = state
            w = np.sqrt(W) * (1 + (r ** 2).sum(1) / f_scale ** 2) ** -0.25
            f, k = np.exp(cur[2][v]), cur[3][lens[v]]
            dpu = g[:, None, None] * np.eye(2) + (2 * f * k)[:, None, None] * u[:, :, None] * u[:, None, :]
            dux = np.zeros((N, 2, 3))
            dux[:, 0, 0] = dux[:, 1, 1] = 1 / z
            dux[:, :, 2] = -u / z[:, None]
            D = np.einsum("nij,njk->nik", dpu, dux) * w[:, None, None]
            DX = np.einsum("nij,njk->nik", D, cur[1][v])
            Jc = np.empty((N, 2, 8))
            Jc[:, :, 0:3] = -DX
            # a small turn w of the view moves the point by w x xc
            Jc[:, :, 3] = D[:, :, 2] * xc[:, 1, None] - D[:, :, 1] * xc[:, 2, None]
            Jc[:, :, 4] = D[:, :, 0] * xc[:, 2, None] - D[:, :, 2] * xc[:, 0, None]
            Jc[:, :, 5] = D[:, :, 1] * xc[:, 0, None] - D[:, :, 0] * xc[:, 1, None]
            Jc[:, :, 6] = g[:, None] * u * w[:, None]
            Jc[:, :, 7] = (f * r2)[:, None] * u * w[:, None]
            rw = (r * w[:, None]).ravel()
            J = coo_matrix((Jc[use], (rows[use], col[cc[use]])), shape=(2 * N, nc)).tocsr()
            H = (J.T @ J).toarray()
            b = -(J.T @ rw)
            if free_k:
                i = np.where(free[oK:])[0]
                H[col[oK + i], col[oK + i]] += 1 / ksd[i] ** 2
                b[col[oK + i]] -= cur[3][i] / ksd[i] ** 2
            if len(fv):
                H[col[oF + fv], col[oF + fv]] += 1 / fsd ** 2
                b[col[oF + fv]] -= (cur[2][fv] - f0) / fsd ** 2
            if self.level:
                up, h0, sd = self.level
                for q in tall:
                    i = col[3 * q:3 * q + 3]
                    H[np.ix_(i, i)] += np.outer(up, up) / sd ** 2
                    b[i] -= up * (cur[0][q] @ up - h0) / sd ** 2
            for i, j, sd in steps:
                gap = (cur[0][i] - cur[0][j]) / sd ** 2
                ci, cj = col[3 * i:3 * i + 3], col[3 * j:3 * j + 3]
                if fs[i]:
                    H[ci, ci] += 1 / sd ** 2
                    b[ci] -= gap
                if fs[j]:
                    H[cj, cj] += 1 / sd ** 2
                    b[cj] += gap
                if fs[i] and fs[j]:
                    H[ci, cj] -= 1 / sd ** 2
                    H[cj, ci] -= 1 / sd ** 2
            if not fix_model:
                Hp = np.zeros((P, 3, 3))
                np.add.at(Hp, pi, np.einsum("nki,nkj->nij", DX, DX))
                bp = np.zeros((P, 3))
                np.add.at(bp, pi, -np.einsum("nki,nk->ni", DX, rw.reshape(N, 2)))
                Jp = coo_matrix((DX.ravel(), (np.repeat(np.arange(2 * N), 3),
                                              np.repeat(3 * pi[:, None] + np.arange(3), 2, axis=0).ravel())), shape=(2 * N, 3 * P)).tocsr()
                E = (J.T @ Jp).tocsr()
            better = False
            for _ in range(8):
                dg = np.diag(H) * lam + ridge
                if fix_model:
                    dc, dx = np.linalg.solve(H + np.diag(dg), b), 0.0
                else:
                    Vi = np.linalg.inv(Hp + (np.einsum("nii->ni", Hp) * lam + ridge)[:, :, None] * np.eye(3))
                    EV = (E @ bsr_matrix((Vi, np.arange(P), np.arange(P + 1)), shape=(3 * P, 3 * P))).tocsr()
                    A = H + np.diag(dg) - (EV @ E.T).toarray()
                    dc = np.linalg.solve(A, b - EV @ bp.ravel())
                    dx = np.einsum("nij,nj->ni", Vi, bp - (E.T @ dc).reshape(P, 3))
                new = step_to(cur, dc, dx)
                st2 = project(new)
                c2 = cost(st2[5], new)
                if c2 < now:
                    better = True
                    break
                lam = min(1e6, lam * 8)
            if not better:
                break
            gain = (now - c2) / max(1e-12, now)
            cur, state, now = new, st2, c2
            lam = max(1e-9, lam / 6)
            if gain < 1e-5:
                break
        self.C = np.where(np.isfinite(self.C), cur[0], np.nan)
        self.R = cur[1]
        self.f = np.where(self.vplaced, np.exp(cur[2]), np.nan)
        self.k = cur[3][lens]
        if not fix_model:
            self.X[pt] = cur[4]
        return float(np.sqrt((state[5] ** 2).sum(1)).mean())

    def run(self, free_k=False, hold=None):
        """The whole solve. Views in `hold` are left out (see register). False when nothing starts."""
        if hold is not None:
            self.hold = np.asarray(hold).copy()
        self.calibrate()
        if not self.start():
            return False
        self.grow()
        self.finish(free_k)
        return True

    # ---- start from views whose place is known (a flat target of known shape), then one view after another

    def run_from(self, poses, free_k=True, rounds=30, fresh=()):
        """Solve from a few placed views: {view: (R, centre, focal)}, all in one frame.

        Every other view is placed against the room points that exist (its own focal length is
        found too), as many as possible per round, then everything is refined together.
        Views in `fresh` are less sure than the other starting views.
        """
        for s in sorted({int(self.st[v]) for v in poses if not self.hold[v]}):
            vs = [v for v in poses if self.st[v] == s and not self.hold[v]]
            self.C[s] = np.median([poses[v][1] for v in vs], axis=0)
            for v in vs:
                self.R[v], self.f[v], self.vplaced[v] = poses[v][0], poses[v][2], True
        n = self.drop_jumps()
        if n:
            self.log("%d starting view(s) jump away from the rest of their take, left out for now" % n)
        for thr in (20.0, 10.0, 6.0, 4.0):
            self.ok[:] = True
            self.triangulate(thr=thr)
            if thr < 20 and self.part_evenings(2 * thr):
                self.ok[:] = True
                self.triangulate(thr=thr)
            self.bundle(f_scale=thr / 3, free_k=free_k)
            self.pin()
        self.log("start: %d views at %d stations, %d points" % (
            int(self.vplaced.sum()), int(np.isfinite(self.C[:, 0]).sum()), int(np.isfinite(self.X[:, 0]).sum())))
        tries, born = np.zeros(self.V, int), np.full(self.V, -99)
        born[list(fresh)] = 0
        for n in range(rounds):
            before = self.vplaced.copy()
            added = 0
            for least, share in ((60, 0.6), (30, 0.5), (20, 0.35)):
                added = self.place_views(least, share, views=np.where(tries < 2)[0])
                if added:
                    break
            if not added and not (n < 2 and len(fresh)):
                break
            tries[self.vplaced & ~before] += 1
            born[self.vplaced & ~before] = n
            self.ok[:] = True
            self.triangulate(thr=6.0)
            if self.part_evenings():
                self.ok[:] = True
                self.triangulate(thr=6.0)
            self.bundle(f_scale=2.0, max_nfev=15, free_k=free_k)
            self.ok[:] = True
            self.triangulate(thr=4.0)
            self.bundle(f_scale=1.5, max_nfev=15, free_k=free_k)
            self.pin()
            self.drop_weak(young=n - born < 3)
            self.log("round %d: %d views added, %d placed, %d points" % (
                n + 1, added, int(self.vplaced.sum()), int(np.isfinite(self.X[:, 0]).sum())))
        while self.drop_weak():                # now everybody has to stand on their own
            self.bundle(f_scale=1.5, max_nfev=15, free_k=free_k)
            self.pin()
        self.finish(free_k)
        self.pin()
        self.drop_weak()
        failed = np.zeros(self.V, bool)
        for _ in range(3):                     # the finished model takes views that the rough one could not hold
            before = self.vplaced.copy()
            if not self.place_views(20, 0.35, views=np.where(~failed)[0]):
                break
            self.ok[:] = True
            self.triangulate(thr=4.0)
            new = self.vplaced & ~before
            self.drop_weak()
            failed |= new & ~self.vplaced
            if not (self.vplaced & ~before).any():
                break
            self.log("the finished model holds %d more views" % (self.vplaced & ~before).sum())
            self.finish(free_k)
            self.pin()
            self.drop_weak()
        return True

    def place_views(self, least=15, share=0.25, views=None):
        """Place every view not placed yet that sees enough room points. Returns how many were placed."""
        have = np.isfinite(self.X[:, 0])
        got = []
        for v in range(self.V) if views is None else views:
            if self.vplaced[v] or self.hold[v]:
                continue
            o = self.by_view[v]
            o = o[have[self.ot[o]]]
            if len(o) < least:
                continue
            X, xy, s = self.X[self.ot[o]], self.xy[o], self.st[v]
            if np.isfinite(self.C[s, 0]):
                r = rotation_focal(unit(X - self.C[s]), xy, self.width[v], rng=self.rng)
                r = r and r + (None,)
            else:
                r = resect(X, xy, self.width[v], rng=self.rng, noted=self.noted[v] if np.isfinite(self.noted[v]) else None)
                near = self.expected_place(v)
                if near is not None and (r is None or np.linalg.norm(r[3] - near[0]) > 4 * near[1]):
                    r = rotation_focal(unit(X - near[0]), xy, self.width[v], rng=self.rng)
                    r = r and r + (near[0],)
            if r is None or r[0] < least or r[0] < share * len(o):
                continue
            got.append((v, r))
        new = {}
        for v, (n, R, f, C) in sorted(got, key=lambda g: -g[1][0]):
            s = int(self.st[v])
            if C is not None:                  # the view of a station that fits most points sets its position
                if s in new:
                    continue
                new[s] = v
                self.C[s] = C
            self.R[v], self.f[v], self.vplaced[v] = R, f, True
        done = [v for v, r in got if self.vplaced[v]]
        old = np.setdiff1d(np.where(self.vplaced)[0], done)
        for v in done:
            near = old[(self.device[old] == self.device[v]) & (np.abs(np.log(self.f[old] / self.f[v])) < 0.15)]
            self.k[v] = np.median(self.k[near]) if len(near) else 0.0
        if done:                               # only matches that roughly agree with the pose just found refine it: a wrong
            o = np.where(np.isin(self.ov, done) & np.isfinite(self.X[self.ot, 0]))[0]      # one can be thousands of pixels off
            e, z = self.residual(o)
            self.ok[o] = (z > 0) & (np.nan_to_num(e, nan=1e9) < 0.02 * self.width[self.ov[o]])
        for fs in (8.0, 3.0):
            if done:
                self.bundle(fix_model=True, only_views=done, f_scale=fs, max_nfev=20)
        return len(done)

    def looseness(self, v, pixel=1.0):
        """How badly a view's distance is known: uncertainty of its position over its distance to what it sees.

        A zoomed-in view of a flat wall fits nearly as well from twice as far with twice the zoom;
        its error in pixels does not show that, this number does. `pixel` is the assumed error.
        """
        o = self.by_view[v]
        o = o[self.ok[o] & np.isfinite(self.X[self.ot[o], 0])]
        if len(o) < 7:
            return np.inf
        R, f = self.R[v], self.f[v]
        xc = (self.X[self.ot[o]] - self.C[self.st[v]]) @ R.T
        z = np.maximum(1e-6, xc[:, 2])
        u = xc[:, :2] / z[:, None]
        D = np.zeros((len(o), 2, 3))
        D[:, 0, 0] = D[:, 1, 1] = f / z
        D[:, :, 2] = -f * u / z[:, None]
        J = np.zeros((len(o), 2, 7))
        J[:, :, :3] = -np.einsum("nij,jk->nik", D, R)
        J[:, :, 3] = D[:, :, 2] * xc[:, 1, None] - D[:, :, 1] * xc[:, 2, None]
        J[:, :, 4] = D[:, :, 0] * xc[:, 2, None] - D[:, :, 2] * xc[:, 0, None]
        J[:, :, 5] = D[:, :, 1] * xc[:, 0, None] - D[:, :, 0] * xc[:, 1, None]
        J[:, :, 6] = f * u
        d = float(np.median(z))
        J[:, :, :3] *= d                       # position in distances, so that the numbers are alike
        J = J.reshape(-1, 7)
        cov = np.linalg.pinv(J.T @ J) * pixel ** 2
        # neighbouring matches err together: a thousand points are not a thousand times better than one
        return float(math.sqrt(max(0.0, np.trace(cov[:3, :3])) * max(1.0, len(o) / 40.0)))

    def far_off(self, v):
        """Whether a view stands far above or below all others (only when the level is known)."""
        if not self.level:
            return False
        up, h, sd = self.level
        return bool(abs(self.C[self.st[v]] @ up - h) > 4 * sd)

    def pin(self):
        """Move the whole model back so that the anchor points lie where they belong (shape unchanged)."""
        if self.anchor is None:
            return
        t, P = self.anchor
        ok = np.isfinite(self.X[t, 0])
        if ok.sum() < 8:
            return
        k, R, q = similarity(self.X[t][ok], P[ok])
        self.X = k * self.X @ R.T + q
        self.C = k * self.C @ R.T + q
        self.R = self.R @ R.T

    def drop_weak(self, least=12, loose=0.06, share=0.4, young=None):
        """Take views out again that the points do not hold: too few that fit, or a position that could be anywhere.

        Views in `young` need no support from two other places yet: the first views of a new part
        of the room can only support each other once several of them are in.
        """
        o = np.where(self.vplaced[self.ov] & np.isfinite(self.X[self.ot, 0]))[0]
        e, _ = self.residual(o)
        fits = np.nan_to_num(e, nan=1e9) < 4.0
        n = np.bincount(self.ov[o][fits], minlength=self.V)
        jumps = self.drop_jumps()
        weak = self.vplaced & (n < least)
        alone = np.bincount(self.st[self.vplaced], minlength=self.S) == 1
        # a single view must fit points that the other views agree on from at least two places: two
        # views alone, or many from one place, can always be made to agree with each other
        pl = self.places()
        key = self.ot[o].astype(np.int64) * (pl.max() + 1) + pl[self.st[self.ov[o]]]
        seen, n_here = np.unique(key[fits], return_counts=True)
        at = np.minimum(np.searchsorted(seen, key), len(seen) - 1)
        alone_here = fits & (seen[at] == key) & (n_here[at] == 1)
        others = np.bincount(seen // (pl.max() + 1), minlength=self.T)[self.ot[o]] - alone_here
        firm = others >= 2
        good = np.bincount(self.ov[o][firm & fits], minlength=self.V)
        have = np.bincount(self.ov[o][firm], minlength=self.V)
        old = np.ones(self.V, bool) if young is None else ~np.asarray(young)
        weak |= self.vplaced & old & alone[self.st] & ((good < least) | (good < share * have))
        where = np.where(self.vplaced & ~weak & alone[self.st])[0]
        far = [v for v in where if self.looseness(v) > loose or self.far_off(v)]
        weak[far] = True
        self.vplaced[weak] = False
        for s in range(self.S):
            if not self.vplaced[self.st == s].any():
                self.C[s] = np.nan
        if weak.any() or jumps:
            self.log("taken out again: %d view(s) with too few points that fit, %d whose distance the points do not fix, "
                     "%d that jump away from the rest of their take" % (weak.sum() - len(far), len(far), jumps))
            self.ok[:] = True
            self.triangulate()
        return int(weak.sum()) + jumps

    def finish(self, free_k=False):
        """Last rounds: every observation gets another chance, then the worst are dropped."""
        self.ok[:] = True
        for thr in (4.0, 3.0):
            self.triangulate(thr=thr, rounds=4)
            if self.part_evenings():
                self.ok[:] = True
                self.triangulate(thr=thr, rounds=4)
            self.bundle(free_k=free_k, max_nfev=60, quota=1000)
        self.triangulate(thr=3.0)

    def register(self, views):
        """Place views that were left out, against the finished model, without changing it."""
        n0 = len(self.clusters)
        views = np.asarray(views)
        self.hold = self.hold & ~views
        self.calibrate(views)
        for cl in self.clusters[n0:]:
            score, how = self.try_place(cl)
            if score < 8:
                continue
            self.place(cl, how)

    def split_views(self):
        """A copy of the solved model in which every view has its own position (for comparison)."""
        s = Solver.__new__(Solver)
        s.__dict__.update(self.__dict__)
        s.keys = list(range(self.V))
        s.st = np.arange(self.V)
        s.S = self.V
        s.C = self.C[self.st].copy()
        s.R, s.f, s.k, s.X, s.ok = self.R.copy(), self.f.copy(), self.k.copy(), self.X.copy(), self.ok.copy()
        return s

    def stats(self):
        o = self.active()
        e, _ = self.residual(o)
        m = np.isfinite(e)
        return {"views": int(self.vplaced.sum()), "of_views": self.V,
                "stations": int(np.isfinite(self.C[:, 0]).sum()), "of_stations": self.S,
                "points": int(np.isfinite(self.X[:, 0]).sum()), "observations": int(m.sum()),
                "mean_error_px": float(e[m].mean()) if m.any() else None,
                "median_error_px": float(np.median(e[m])) if m.any() else None}

# ----------------------------------------------------------------------------
# display: a wall display as a target. The deck's page found in a picture gives points on the
# display, and they are the same points of the room in every view, whatever slide is showing.

GRID = (9, 7)            # points across and down the page that stand for the display


def page_grid(aspect):
    """Positions of the grid points on the page, in page heights from its top left corner."""
    x, y = np.meshgrid(np.linspace(0, aspect, GRID[0]), np.linspace(0, 1, GRID[1]))
    return np.c_[x.ravel(), y.ravel()]


def inside_hull(pts, q, grow=1.15):
    """Which points q lie inside the convex hull of pts, grown about its centre."""
    from scipy.spatial import ConvexHull, QhullError
    if len(pts) < 4:
        return np.zeros(len(q), bool)
    try:
        h = ConvexHull(pts)
    except QhullError:
        return np.zeros(len(q), bool)
    c = pts[h.vertices].mean(0)
    return (((q - c) / grow + c) @ h.equations[:, :2].T + h.equations[:, 2] <= 1e-9).all(1)


def place_page(xy_page, xy_img, width, height, aspect, thr=3.0, least=25, rng=None):
    """The display in a picture from matches between a page (page heights) and the picture (pixels).

    Returns None, or the homography, the grid points that the matches support, and the numbers
    to judge it by. The matches must spread over the page: a few on one line of text do not do.
    """
    H, inl = ransac_homography(xy_page, xy_img, thr, 800, rng or np.random.default_rng(0))
    if H is None or inl.sum() < least:
        return None
    from scipy.spatial import ConvexHull
    hull = ConvexHull(xy_page[inl])
    cover = hull.volume / aspect
    quad = apply_h(H, np.array([[0, 0], [aspect, 0], [aspect, 1], [0, 1.0]]))
    a, b = np.roll(quad, -1, 0) - quad, np.roll(quad, -2, 0) - np.roll(quad, -1, 0)
    turn = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]           # the four corners must go round one way
    w = np.c_[xy_page[inl], np.ones(inl.sum())] @ H[2]
    if cover < 0.08 or not (turn > 0).all() or not (np.all(w > 0) or np.all(w < 0)):
        return None
    g = page_grid(aspect)
    p = apply_h(H, g)
    ok = inside_hull(xy_page[inl], g) & (p > 2).all(1) & (p[:, 0] < width - 2) & (p[:, 1] < height - 2)
    e = np.linalg.norm(apply_h(H, xy_page[inl]) - xy_img[inl], axis=1)
    return {"H": H.tolist(), "quad": np.round(quad, 2).tolist(), "matches": int(len(xy_page)), "inliers": int(inl.sum()),
            "error_px": round(float(e.mean()), 3), "cover": round(float(cover), 3),
            "points": [[int(i), round(float(p[i, 0]), 2), round(float(p[i, 1]), 2)] for i in np.where(ok)[0]]}


def event_clock(paths):
    """File name -> (rate, offset) to event time, from evsync.py's event files."""
    out = {}
    for path in paths or []:
        for f in load_json(path).get("cameras", []):
            c = f.get("in_recording") or f.get("sync") or {}
            if "rate" in c and "offset" in c and c.get("ok", True):
                out[os.path.basename(f["file"])] = (c["rate"], c["offset"])
    return out


def cmd_display(args):
    """Find the deck's page in every view; write DIR/display.json for `solve`."""
    import glob
    cv2 = need_cv2()
    d = args.dir
    _, periods = good_periods(d)
    clock = event_clock(args.timeline)
    if args.outline:                           # no deck to compare with: the picture's four corners have to do
        path = os.path.join(d, "display.json")
        out = load_json(path) if os.path.exists(path) else {"views": {}, "tried": []}
        size = {p["id"]: (p["width"], p["height"]) for p in periods}
        n = 0
        for f in args.outline:
            sl = load_json(f)
            out.setdefault("aspect", sl["aspect"])
            for pid, q in outline_views(periods, sl).items():
                r = outline_view(q, *size[pid], out["aspect"])
                if r is None:
                    print("%s: %d outlines that do not agree, left out" % (pid, len(q)))
                elif pid not in out["views"] and len(r["points"]) >= 12:
                    out["views"][pid] = r
                    n += 1
        save_json(path, out)
        return print("the display's outline taken over in %d views" % n)
    if not args.pages:
        sys.exit("evcam.py: display needs --pages or --outline")
    shown = [load_json(p) for p in args.shown or []]
    pages = {os.path.basename(f): f for f in sorted(glob.glob(os.path.join(args.pages, "*.jpg")) +
                                                    glob.glob(os.path.join(args.pages, "*.png")))}
    path = os.path.join(d, "display.json")
    out = load_json(path) if os.path.exists(path) else {"views": {}, "tried": []}
    first = cv2.imread(next(iter(pages.values())))
    aspect = out["aspect"] = first.shape[1] / first.shape[0]
    feats = {}
    sift = cv2.SIFT_create(6000, contrastThreshold=0.01)
    clahe = cv2.createCLAHE(3.0, (8, 8))

    def features(img):
        if args.learned:
            return learned_features(img, 3000) + ((img.shape[1], img.shape[0]),)
        k, desc = sift.detectAndCompute(clahe.apply(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)), None)
        return np.array([q.pt for q in k], float).reshape(-1, 2) + 0.5, desc

    def match(a, b):
        if args.learned:
            return learned_match(a, b)
        if a[1] is None or b[1] is None or len(a[1]) < 8 or len(b[1]) < 8:
            return np.zeros((0, 2), int)
        m = [q for q in cv2.BFMatcher(cv2.NORM_L2).knnMatch(b[1], a[1], k=2) if len(q) == 2 and q[0].distance < 0.8 * q[1].distance]
        return np.array([(q[0].trainIdx, q[0].queryIdx) for q in m], int).reshape(-1, 2)

    def page(name):                            # at two sizes: the display may be small in the picture
        if name not in feats:
            img = cv2.imread(pages[name])
            feats[name] = []
            for h in (1080, 360):
                small = cv2.resize(img, (int(round(h * aspect)), h), interpolation=cv2.INTER_AREA)
                feats[name].append((h, features(small)))
        return feats[name]
    for p in periods:
        if (args.only and not any(p["id"].startswith(x) for x in args.only)) or p["id"] in out["tried"]:
            continue
        names = list(pages)
        if shown:
            c = clock.get(os.path.basename(p["file"]))
            if not c:
                continue
            t = c[0] * p["frame_time"] + c[1]
            names = sorted({e["image"] for s in shown for e in s["timeline"]
                            if e["kind"] == "deck" and e["image"] in pages and e["start"] - args.within <= t <= e["end"] + args.within})
        best = None
        if names:
            img = cv2.imread(os.path.join(d, "frames", p["id"] + ".jpg"))
            mine = features(img)
            for n in names:
                a, b = [], []
                for h, pg in page(n):
                    m = match(pg, mine)
                    a.append(pg[0][m[:, 0]] / h)
                    b.append(mine[0][m[:, 1]])
                a, b = np.concatenate(a), np.concatenate(b)
                if len(a) < 25:
                    continue
                r = place_page(a, b, p["width"], p["height"], aspect)
                if r is not None and (best is None or r["inliers"] > best["inliers"]):
                    best = dict(r, page=n)
        out["tried"].append(p["id"])
        if best:
            out["views"][p["id"]] = best
            print("%s %s: %d of %d matches, %.2f px, covers %.0f%% of the page, %d points" % (
                p["id"], best["page"], best["inliers"], best["matches"], best["error_px"], 100 * best["cover"], len(best["points"])), flush=True)
        save_json(path, out)
    print("the display was found in %d of %d views" % (len(out["views"]), len(out["tried"])))


def outline_view(quads, width, height, aspect, spread=4.0):
    """The display in a picture from its outline alone: the four corners, found several times by evslides.py.

    quads: n x 4 x 2 pixels, from top left clockwise as the audience sees it. None when they do not agree.
    """
    q = np.median(np.asarray(quads, float), axis=0)
    off = np.linalg.norm(np.asarray(quads, float) - q, axis=2).max(1)
    if np.median(off) > spread:
        return None
    g, page = page_grid(aspect), np.array([[0, 0], [aspect, 0], [aspect, 1], [0, 1.0]])
    A = []
    for (x, y), (u, v) in zip(page, q):
        A += [[x, y, 1, 0, 0, 0, -u * x, -u * y, -u], [0, 0, 0, x, y, 1, -v * x, -v * y, -v]]
    H = np.linalg.svd(np.array(A))[2][-1].reshape(3, 3)
    p = apply_h(H, g)
    ok = (p > 2).all(1) & (p[:, 0] < width - 2) & (p[:, 1] < height - 2)
    return {"H": (H / np.linalg.norm(H)).tolist(), "quad": np.round(q, 2).tolist(), "outlines": len(quads),
            "error_px": round(float(np.median(off)), 3), "cover": round(float(ok.mean()), 3),
            "points": [[int(i), round(float(p[i, 0]), 2), round(float(p[i, 1]), 2)] for i in np.where(ok)[0]]}


def outline_views(periods, slides):
    """Display outlines per still period from a camera's slide file: {id: quads}. Times are the file's own.

    A file that lists the corners at every moment ("corners" with "sure") is believed where it is sure;
    an older one gives the corners only where a page was recognised ("matches").
    """
    files = {os.path.basename(f["file"]) for f in slides["files"]}
    out = {}
    c = slides.get("corners") or {}
    if "sure" in c and "quad" in c:
        own = np.array(c["t_own"], float)
        sure = np.array([int(float(x)) == 1 for x in c["sure"]])
        for p in periods:
            if os.path.basename(p["file"]) in files:
                m = np.where(sure & (own >= p["t0"]) & (own <= p["t1"]))[0]
                m = [i for i in m if c["quad"][i]]
                if len(m) >= 3:                # counted from the first pixel's centre there, from its corner here
                    out[p["id"]] = [np.array(c["quad"][i], float) + 0.5 for i in m[:: max(1, len(m) // 50)]]
        return out
    for p in periods:
        if os.path.basename(p["file"]) in files:
            q = [m["quad"] for m in slides.get("matches", [])
                 if p["t0"] <= m["t_own"] <= p["t1"] and not m.get("doubtful") and m.get("confidence", 1.0) >= 0.7]
            if q:
                out[p["id"]] = q
    return out


def display_pose(r, period, aspect, worst=2.5):
    """Where the camera was, from the display alone, in display heights from its top left corner.

    x runs along its top edge, y down, z into the wall. Returns (R, centre, focal, error, focal
    uncertainty), or None when no camera could see a flat display of this shape that way.
    """
    if len(r["points"]) < 8:
        return None
    k = np.array([q[0] for q in r["points"]])
    xy = np.array([q[1:] for q in r["points"]], float) - [period["width"] / 2.0, period["height"] / 2.0]
    try:
        pose = pose_from_plane(page_grid(aspect)[k], xy, period["width"])
    except (np.linalg.LinAlgError, ValueError):
        return None
    if "outlines" in r:                        # four corners fit almost any view: what is left over must be small
        worst = min(worst, 1.0)
    return pose if pose[3] < worst and pose[4] < 0.5 and pose[1][2] < 0 else None


def add_display(dirpath, periods, view, track, xy, kp, log=print):
    """Give `build_problem`'s tracks the display's grid points, and drop features on the picture itself."""
    path = os.path.join(dirpath, "display.json")
    if not os.path.exists(path):
        return view, track, xy, kp, None
    from matplotlib.path import Path
    data = load_json(path)
    index = {p["id"]: i for i, p in enumerate(periods)}
    drop = np.zeros(len(view), bool)
    nv, nt, nx = [], [], []
    base = int(track.max()) + 1
    n, poses = 0, {}
    for pid, r in data["views"].items():
        if pid not in index:
            continue
        i = index[pid]
        pose = display_pose(r, periods[i], data["aspect"])
        if pose is None:
            log("%s: the page found there is not a possible view of a flat display, left out" % pid)
            continue
        n += 1
        poses[i] = pose
        o = np.where(view == i)[0]             # what the display shows changes; only the page's own points count
        q = np.array(r["quad"])
        c = q.mean(0)
        drop[o] = Path((q - c) * 1.02 + c).contains_points(xy[o])
        for g, x, y in r["points"]:
            nv.append(i)
            nt.append(base + g)
            nx.append((x, y))
    if not n:
        return view, track, xy, kp, None
    log("display found in %d views: %d points on it, %d features on its picture dropped" % (n, len(nv), drop.sum()))
    view = np.r_[view[~drop], np.array(nv, int)]
    track = np.r_[track[~drop], np.array(nt, int)]
    xy = np.r_[xy[~drop], np.array(nx, float).reshape(-1, 2)]
    kp = np.r_[kp[~drop], np.full(len(nv), -1)]
    return view, track, xy, kp, (base, data["aspect"], poses)


# ----------------------------------------------------------------------------
# solve on real recordings


def colmap_start(dirpath, periods, threads=8, skip=None, reuse=False):
    """First models from COLMAP's mapper, largest first: [{view index: (R, centre, f, k, points seen)}].

    COLMAP treats every image as a free camera. It is good at the hand-held frames; the
    tripod structure is put back afterwards. It often ends with several separate models,
    each in its own frame. Images in `skip` (view indices) are left out. With `reuse`, models
    already on disk are read instead of running the mapper again.
    """
    import glob
    import shutil
    from scipy.spatial.transform import Rotation
    cm = os.path.join(dirpath, "colmap")
    out = os.path.join(cm, "sparse" if skip is None else "sparse_hold")
    reuse = reuse and bool(glob.glob(os.path.join(out, "[0-9]*", "images.*")))
    if not reuse:
        shutil.rmtree(out, ignore_errors=True)
    os.makedirs(out, exist_ok=True)
    cmd = ["mapper", "--database_path", os.path.join(cm, "database.db"), "--image_path", os.path.join(dirpath, "enh"),
           "--output_path", out, "--Mapper.num_threads", str(threads), "--Mapper.min_focal_length_ratio", "0.5",
           "--Mapper.max_focal_length_ratio", "25", "--Mapper.min_model_size", "5",
           "--Mapper.abs_pose_min_num_inliers", "20", "--Mapper.init_min_tri_angle", "8",
           "--Mapper.max_num_models", "8", "--Mapper.extract_colors", "0",
           # it is a first model only: fewer of the global refinements that take most of the time
           "--Mapper.ba_global_frames_ratio", "1.3", "--Mapper.ba_global_points_ratio", "1.3",
           "--Mapper.ba_global_max_refinements", "2"]
    if all(p.get("focal_px") for p in periods):       # photographs only: every focal length is known well enough for a start
        cmd += ["--Mapper.ba_refine_focal_length", "0"]
    if skip is not None:
        lst = os.path.join(out, "images.txt")
        with open(lst, "w") as fh:
            fh.write("".join(p["id"] + ".png\n" for i, p in enumerate(periods) if i not in skip))
        cmd += ["--image_list_path", lst]
    if not reuse:
        colmap(cmd, os.path.join(cm, "colmap.log"))
    index = {p["id"] + ".png": i for i, p in enumerate(periods)}
    models = []
    for m in sorted(glob.glob(os.path.join(out, "[0-9]*"))):
        if not os.path.exists(os.path.join(m, "images.txt")):
            colmap(["model_converter", "--input_path", m, "--output_path", m, "--output_type", "TXT"],
                   os.path.join(cm, "colmap.log"))
        cams = {}
        for ln in open(os.path.join(m, "cameras.txt")):
            t = ln.split()
            if t and t[0] != "#":
                cams[t[0]] = (float(t[4]), float(t[7]) if len(t) > 7 else 0.0)
        got = {}
        lines = [ln for ln in open(os.path.join(m, "images.txt")) if not ln.startswith("#")]
        for head, pts in zip(lines[0::2], lines[1::2]):
            t = head.split()
            q, tv = [float(x) for x in t[1:5]], np.array([float(x) for x in t[5:8]])
            R = Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()
            f, k = cams[t[8]]
            seen = sum(1 for x in pts.split()[2::3] if x != "-1")
            if t[9] in index:
                got[index[t[9]]] = (R, -R.T @ tv, f, k, seen)
        if skip is not None:
            got = {v: x for v, x in got.items() if v not in skip}
        if got:
            models.append(got)
    return sorted(models, key=len, reverse=True)


def join_model(sol, mdl, log=print, least=12, share=0.5):
    """Bring a second COLMAP model into the frame of the solve, if enough room points tie them.

    The model's own cameras triangulate the tracks they see; tracks that already have a point
    in the solve give pairs of positions, and a similarity (scale, rotation, shift) is fitted
    to them with RANSAC. Returns the model in the solve's frame, or None.
    """
    tmp = sol.split_views()
    tmp.C = np.full((sol.V, 3), np.nan)
    tmp.vplaced = np.zeros(sol.V, bool)
    tmp.ok = np.ones(len(sol.ov), bool)
    for v, (R, c, f, k, _) in mdl.items():
        tmp.R[v], tmp.f[v], tmp.k[v], tmp.vplaced[v], tmp.C[v] = R, f, k, True, c
    tmp.triangulate(thr=6.0)
    both = np.where(np.isfinite(sol.X[:, 0]) & np.isfinite(tmp.X[:, 0]))[0]
    if len(both) < least:
        return None
    a, b = tmp.X[both], sol.X[both]
    tol = 0.03 * float(np.median(np.linalg.norm(b - np.median(b, axis=0), axis=1)))
    best = np.zeros(len(both), bool)
    for _ in range(500):
        i = sol.rng.choice(len(both), 3, replace=False)
        try:
            sc, R, t = similarity(a[i], b[i])
        except np.linalg.LinAlgError:
            continue
        inl = np.linalg.norm(sc * a @ R.T + t - b, axis=1) < tol
        if inl.sum() > best.sum():
            best = inl
    for _ in range(3):
        if best.sum() < least:
            break
        sc, R, t = similarity(a[best], b[best])
        best = np.linalg.norm(sc * a @ R.T + t - b, axis=1) < tol
    if best.sum() < least or best.mean() < share:       # a true fit takes most shared points with it
        log("a model of %d views does not fit: %d of %d shared points agree" % (len(mdl), best.sum(), len(both)))
        return None
    log("joined a model of %d views on %d shared points (of %d)" % (len(mdl), best.sum(), len(both)))
    return {v: (Rv @ R.T, sc * R @ c + t, f, k, n) for v, (Rv, c, f, k, n) in mdl.items()}


def tripods_agree(sol, mdl, log=print):
    """The views of a COLMAP model to start from, {view: (R, centre, focal)}, or None.

    COLMAP is not told which pictures were taken from one tripod. When it puts most of them together
    all the same, it has the room right, and its model is worth more than a new start. Narrow views
    with little parallax it gets wrong, each picture somewhere else along the line of sight. A tripod
    whose pictures do not agree is left out, and so is a single picture away from the others of its
    tripod: they are placed later, against the room. When too few agree, the answer is None.
    """
    mdl = {v: x for v, x in mdl.items() if not sol.hold[v]}
    if len(mdl) < 0.5 * (~sol.hold).sum():
        return None
    C = np.array([x[1] for x in mdl.values()])
    size = float(np.median(np.linalg.norm(C - np.median(C, axis=0), axis=1)))
    poses, good, shared = {}, 0, 0
    for s in sorted({int(sol.st[v]) for v in mdl}):
        vs = [v for v in mdl if sol.st[v] == s]
        c = np.array([mdl[v][1] for v in vs])
        gap = np.linalg.norm(c[:, None] - c[None], axis=2) < 0.05 * size
        near = gap[int(np.argmax(gap.sum(1)))]
        if len(vs) > 1:
            shared += 1
            if near.sum() < max(2, 0.5 * len(vs)):
                continue
            good += 1
        poses.update({v: mdl[v][:3] for v, n in zip(vs, near) if n})
    log("first model: %d views; %d of its %d tripods with several views are in one place" % (len(mdl), good, shared))
    if good < 3 or good < 0.5 * shared:
        return None
    log("start from %d views of it" % len(poses))
    return poses


def solve_from(sol, models, log=print):
    """Finish a solve from COLMAP's first models (or from nothing)."""
    multi = {s for s in range(sol.S) if (sol.st == s).sum() > 1}

    def single(mdl):
        return [v for v in mdl if sol.st[v] not in multi and not sol.hold[v]]

    def sane(v, x):                        # a start that is far from what the camera wrote down is a runaway
        return not np.isfinite(sol.noted[v]) or abs(math.log(x[2] / sol.noted[v])) < FOCAL_NOTE_WORST
    n = sum(len(m) for m in models or [])
    models = [{v: x for v, x in m.items() if sane(v, x)} for m in models or []]
    if n > sum(len(m) for m in models):
        log("first model: %d views left out, their focal lengths are not what the camera wrote down" % (n - sum(len(m) for m in models)))
    poses = tripods_agree(sol, models[0], log) if models else None
    if poses:
        for v in poses:
            sol.k[v] = models[0][v][3]
        return sol.run_from(poses)
    models = [m for m in models if len(single(m)) >= 3]
    if not models or len(single(models[0])) < 5:
        log("own start (no usable first model)")
        return sol.run()

    def add(mdl):
        for v in single(mdl):
            R, c, f, k, _ = mdl[v]
            sol.R[v], sol.f[v], sol.k[v], sol.vplaced[v], sol.C[sol.st[v]] = R, f, k, True, c
        for s in multi:                    # a tripod station starts where its best-supported wide view was put
            c = [(mdl[v][4] / mdl[v][2], mdl[v][1]) for v in mdl if sol.st[v] == s and not sol.hold[v]]
            if c and not np.isfinite(sol.C[s, 0]):
                sol.C[s] = max(c, key=lambda x: x[0])[1]
        sol.triangulate(thr=6.0)
        sol.bundle()
        sol.triangulate(thr=6.0)
    add(models[0])
    log("first model: %d single frames placed" % int(sol.vplaced.sum()))
    rest, grew = models[1:], True
    while rest and grew:                   # a model may only tie in after another one has
        grew = False
        for mdl in list(rest):
            j = join_model(sol, mdl, log)
            if j is not None:
                add(j)
                rest.remove(mdl)
                grew = True
    log("%d single frames placed, %d tripod stations with a first position, %d model(s) not joined" % (
        int(sol.vplaced.sum()), int(sum(np.isfinite(sol.C[s, 0]) for s in multi)), len(rest)))
    sol.calibrate(~sol.vplaced)
    sol.grow()
    sol.finish()
    return True


def lay_over(known, other, log=print):
    """Bring the views of a second solve into the frame of the first, through the views both have placed.

    known, other: {view: (R, centre, focal)}. Returns the views only `other` has, moved; {} when fewer
    than four views are shared or the two disagree about how those stand to each other.
    """
    both = [v for v in other if v in known]
    if len(both) < 4:
        log("the second solve shares only %d views with the first, left out" % len(both))
        return {}
    a, b = np.array([known[v][1] for v in both]), np.array([other[v][1] for v in both])
    # world of the second -> world of the first: the mean turn of the shared views, then size and place
    u, _, vt = np.linalg.svd(sum(known[v][0].T @ other[v][0] for v in both))
    T = u @ np.diag([1, 1, np.sign(np.linalg.det(u @ vt))]) @ vt
    use = np.ones(len(both), bool)
    for _ in range(4):                         # shared views that one of the two has wrong do not count
        ca, cb = a[use].mean(0), b[use].mean(0)
        size = float(((a - ca) * ((b - cb) @ T.T))[use].sum() / max(1e-12, ((b - cb)[use] ** 2).sum()))
        gap = np.linalg.norm(size * (b - cb) @ T.T + ca - a, axis=1)
        keep = gap < 3 * np.median(gap) + 1e-9
        if keep.sum() < 4:
            break
        use = keep
    spread = np.linalg.norm(a - ca, axis=1).max()
    turn = max(math.degrees(np.linalg.norm(rotvec(other[v][0] @ T.T @ known[v][0].T))) for v in both)
    log("second solve laid over the first through %d shared views: size x %.3f, off by %.3f at most (they spread over "
        "%.2f), turned by %.2f degrees at most" % (len(both), size, gap.max(), spread, turn))
    if not 0.5 < size < 2 or gap.max() > 0.3 * spread or turn > 5:
        log("the two solves do not agree, the second is left out")
        return {}
    return {v: (R @ T.T, size * T @ (C - cb) + ca, f) for v, (R, C, f) in other.items() if v not in known}


def start_display(sol, disp, log=print, known=None, fresh=()):
    """Solve starting from the views that saw the display. Their poses come from its known shape."""
    poses = {v: p for v, p in disp[2].items() if p[4] < 0.05}
    grid = page_grid(disp[1])
    sol.always = disp[0] + np.arange(len(grid))
    sol.anchor = (sol.always, np.c_[grid, np.zeros(len(grid))])
    # people hold a camera, and set a tripod, level and at much the same height (the display itself may lean)
    ax = np.array([p[0][0] for p in poses.values()])
    up = np.linalg.eigh(ax.T @ ax)[1][:, 0]
    up = up if up[1] < 0 else -up
    up = unit(up * [0, 1, 1])
    sol.level = (up, float(np.median([p[1] @ up for p in poses.values()])), 0.35)
    log("level cameras: the display leans %.1f degrees" % math.degrees(math.acos(-up[1])))
    log("start from the display: %d views, focal length known to 5%% or better in %d" % (len(disp[2]), len(poses)))
    if known:                                  # an earlier solve in the same frame knows better than the display alone
        have = {int(sol.st[i]) for i in known}
        poses = {**{i: p for i, p in poses.items() if int(sol.st[i]) not in have}, **known}
        log("start from an earlier solve: %d views, and %d more from the display" % (len(known), len(poses) - len(known)))
    return sol.run_from(poses, fresh=fresh)


def display_shape(sol, disp):
    """How well the solved points on the display form a flat rectangle of the page's shape.

    The solve is not told that they do, so this is a check on it.
    """
    base, aspect = disp[0], disp[1]
    X = sol.X[base:base + GRID[0] * GRID[1]]
    ok = np.isfinite(X[:, 0])
    if ok.sum() < 8:
        return {"points": int(ok.sum())}
    g, X = page_grid(aspect)[ok], X[ok]
    c = X.mean(0)
    n = np.linalg.svd(X - c)[2][2]
    A = np.linalg.lstsq(np.c_[g, np.ones(len(g))], X, rcond=None)[0]       # X = x A0 + y A1 + A2
    w, h = np.linalg.norm(A[0]), np.linalg.norm(A[1])
    return {"points": int(ok.sum()), "height": float(h), "width": float(w * aspect),
            "aspect_found": float(w * aspect / h), "aspect_page": float(aspect),
            "corner_deg": float(math.degrees(math.acos(A[0] @ A[1] / w / h))),
            "flat_within": float(np.abs((X - c) @ n).max() / h),
            "fit_within": float(np.linalg.norm(np.c_[g, np.ones(len(g))] @ A - X, axis=1).max() / h)}


def save_model(dirpath, periods, views, sol, kp, disp=None, name="model"):
    o = sol.active()
    e, _ = sol.residual(o)
    err = np.full(len(sol.ov), np.nan)
    err[o] = e
    out = {"stats": sol.stats(), "stations": {}, "views": []}
    for s, key in enumerate(sol.keys):
        if np.isfinite(sol.C[s, 0]):
            out["stations"][key] = sol.C[s].tolist()
    for i, p in enumerate(periods):
        m = np.isfinite(err) & (sol.ov == i)
        out["views"].append({"id": p["id"], "station": views[i]["station"], "placed": bool(sol.vplaced[i]),
                             "R": sol.R[i].tolist(), "f": float(sol.f[i]) if sol.vplaced[i] else None,
                             "k": float(sol.k[i]), "points": int(m.sum()),
                             "error_px": float(err[m].mean()) if m.any() else None})
    save_json(os.path.join(dirpath, name + ".json"), out)
    np.savez_compressed(os.path.join(dirpath, name + ".npz"), X=sol.X, ov=sol.ov, ot=sol.ot, xy=sol.xy,
                        err=err, kp=kp, display=np.array(disp[:2] if disp else (-1, 0.0), float))
    return out


def add_to(sol, known, poses, log=print):
    """Place the views that are not in `known` (a finished solve) without moving anything in it.

    poses: where the display alone puts some of them. New room points are measured as views come in.
    """
    for i, (R, C, f) in known.items():
        sol.R[i], sol.f[i], sol.vplaced[i], sol.C[sol.st[i]] = R, f, True, C
    old = np.zeros(sol.V, bool)
    old[list(known)] = True
    have = set(sol.st[old])
    first = {}
    for v, q in poses.items():                 # the surest view of a station gives the starting place
        if int(sol.st[v]) not in have and q[4] < 0.1 and (int(sol.st[v]) not in first or q[4] < poses[first[int(sol.st[v])]][4]):
            first[int(sol.st[v])] = v
    for s, v in first.items():
        sol.R[v], sol.C[s], sol.f[v], sol.vplaced[v] = poses[v][0], poses[v][1], poses[v][2], True
    for n in range(8):
        sol.ok[:] = True
        sol.triangulate(thr=8.0 if n < 3 else 4.0, rounds=4)
        added = sol.place_views(20, 0.35)
        new = np.where(sol.vplaced & ~old)[0]
        if len(new):
            sol.bundle(fix_model=True, only_views=new, f_scale=3.0 if n < 3 else 1.5)
        # new views stand the same test as in a full solve; the finished ones are not up for discussion
        kept = [a.copy() for a in (sol.vplaced, sol.C)]
        sol.drop_weak(young=np.ones(sol.V, bool) if n < 2 else None)
        sol.vplaced[old] = True
        sol.C[sol.st[old]] = kept[1][sol.st[old]]
        new = np.where(sol.vplaced & ~old)[0]
        log("round %d: %d views added, %d new ones placed, %d points" % (n + 1, added, len(new), int(np.isfinite(sol.X[:, 0]).sum())))
        if not added and n >= 4:
            break
    sol.ok[:] = True
    sol.triangulate(thr=3.0, rounds=4)
    o = np.where(np.isfinite(sol.X[sol.ot, 0]) & sol.vplaced[sol.ov] & np.isfinite(sol.C[sol.st[sol.ov], 0]))[0]
    e, _ = sol.residual(o)
    fits = np.bincount(sol.ov[o][np.nan_to_num(e, nan=1e9) < 3.0], minlength=sol.V)
    weak = sol.vplaced & ~old & (fits < 20)
    sol.vplaced[weak] = False
    if weak.any():
        log("%d new views with fewer than 20 points that fit taken out again" % weak.sum())


def cmd_solve(args):
    periods, views, ov, ot, oxy, kp, disp = build_problem(args.dir)
    sol = Solver(views, ov, ot, oxy, seed=args.seed)
    if disp and not args.own_start:
        known, fresh = {}, []
        at = {p["id"]: i for i, p in enumerate(periods)}
        for path in args.start_model:
            m = load_json(path)
            more = {at[v["id"]]: (np.array(v["R"]), np.array(m["stations"][v["station"]]), v["f"])
                    for v in m["views"] if v["placed"] and v["id"] in at}
            lens = {at[v["id"]]: v["k"] for v in m["views"] if v["placed"] and v["id"] in at}
            if known:
                more = lay_over(known, more)
                fresh += list(more)
            known.update(more)
            for i in more:
                sol.k[i] = lens[i]
        if args.keep:
            if not known:
                sys.exit("evcam.py: --keep needs --from")
            grid = page_grid(disp[1])
            sol.always = disp[0] + np.arange(len(grid))
            add_to(sol, known, disp[2])
            out = save_model(args.dir, periods, views, sol, kp, disp)
            print(json.dumps({"display_shape": display_shape(sol, disp)}))
            return print(json.dumps(out["stats"]))
        start_display(sol, disp, known=known, fresh=fresh)
    else:
        start = None if args.own_start else colmap_start(args.dir, periods, args.threads, reuse=args.reuse_start)
        if not solve_from(sol, start):
            sys.exit("evcam.py: no two stations see enough of the same things to start")
    sol.bundle(free_k=True, max_nfev=60, quota=1000)
    sol.pin()
    sol.triangulate(thr=3.0)
    if disp:
        print(json.dumps({"display_shape": display_shape(sol, disp)}))
    out = save_model(args.dir, periods, views, sol, kp, disp)
    print(json.dumps(out["stats"]))
    for v in out["views"]:
        if not v["placed"]:
            print("not placed:", v["id"])


# ----------------------------------------------------------------------------
# export: room frame, COLMAP model, cameras.json, top-view plot


def load_model(dirpath, name="model"):
    m = load_json(os.path.join(dirpath, name + ".json"))
    z = np.load(os.path.join(dirpath, name + ".npz"))
    _, periods = good_periods(dirpath)
    by_id = {p["id"]: p for p in periods}
    return m, z, [by_id[v["id"]] for v in m["views"]]


def repeats(dirpath):
    """Still periods that repeat an earlier view: {id of the view they repeat: [period, ...]}."""
    out = {}
    for p in good_periods(dirpath)[1]:
        if p.get("same_as"):
            out.setdefault(p["same_as"], []).append(p)
    return out


def solved_display(z):
    """The display in model units: (top left corner, vector along its top edge, vector down its side), or None."""
    if "display" not in z or z["display"][0] < 0:
        return None
    base, aspect = int(z["display"][0]), float(z["display"][1])
    X = z["X"][base:base + GRID[0] * GRID[1]]
    ok = np.isfinite(X[:, 0])
    if ok.sum() < 8:
        return None
    g = page_grid(aspect)[ok]
    A = np.linalg.lstsq(np.c_[g, np.ones(len(g))], X[ok], rcond=None)[0]
    return A[2], A[0] * aspect, A[1]


def floor_level(h):
    """Height of the floor from the heights of all room points: the lowest level where many points lie."""
    span = np.percentile(h, [1, 99])
    step = (span[1] - span[0]) / 200
    n, e = np.histogram(h, np.arange(span[0] - 3 * step, span[1] + 3 * step, step))
    n = np.convolve(n, [0.5, 1, 0.5], "same")
    peak = [i for i in range(1, len(n) - 1) if n[i] >= n[i - 1] and n[i] > n[i + 1] and n[i] > 0.25 * n.max()]
    c = e[peak[0]] + step / 2
    return float(np.median(h[np.abs(h - c) < 1.5 * step]))


def find_up(X, x, guess, unit_length, spread=12.0):
    """The vertical from room points: at right angles to the level direction x, near `guess`.

    Floor, seats and table tops are level, so seen along the true vertical the heights of the
    points pile up at a few values. The direction with the sharpest piles wins. Returns
    (up, how much sharper than the average direction).
    """
    g = unit(guess - (guess @ x) * x)
    side = np.cross(x, g)
    X = X - np.median(X, axis=0)
    X = X[np.linalg.norm(X, axis=1) < 4 * np.median(np.linalg.norm(X, axis=1))]
    ang = np.radians(np.arange(-spread, spread + 0.01, 0.1))
    score = []
    for a in ang:
        h = X @ (math.cos(a) * g + math.sin(a) * side)
        n = np.histogram(h, np.arange(h.min(), h.max() + 0.03 * unit_length, 0.015 * unit_length))[0].astype(float)
        score.append((np.convolve(n, [0.5, 1, 0.5], "same") ** 2).sum())
    score = np.array(score)
    i = int(np.argmax(score))
    # the middle of the peak: the topmost single value jumps about with the noise
    w = np.where(np.abs(ang - ang[i]) < math.radians(1.5), np.maximum(0, score - 0.5 * (score[i] + np.median(score))), 0)
    a = float((w * ang).sum() / w.sum())
    return math.cos(a) * g + math.sin(a) * side, float(score[i] / np.mean(score))


def room_frame(m, z, log=print):
    """Axes and origin of the room: z up, y the way the tripod cameras look, floor near z = 0.

    With a display in the model (it hangs level, though often tilted a little towards the
    audience): x along its top edge, up from the level surfaces in the room, y into the wall, origin
    on the floor below the display's middle. Otherwise up is the direction most at right angles
    to the cameras' horizontal image axes (tripod and hand-held cameras are held level).
    Returns (Q, origin): room = Q (X - origin).
    """
    d = solved_display(z)
    if d is not None:
        x, side = unit(d[1]), -unit(d[2])
        X = z["X"][np.isfinite(z["X"][:, 0])]
        R = np.array([v["R"] for v in m["views"] if v["placed"]])
        cam = np.linalg.eigh(R[:, 0].T @ R[:, 0])[1][:, 0]
        cam = cam if cam @ side > 0 else -cam
        up, sharp = find_up(X, x, cam, np.linalg.norm(d[2]))
        Q = np.stack([x, np.cross(up, x), up])
        mid = d[0] + d[1] / 2

        def deg(a, b):
            return math.degrees(math.acos(max(-1, min(1, a @ b))))
        log("up from the level surfaces (%.1f times sharper than the average direction): %.1f degrees from what level "
            "cameras say; the display leans %.1f degrees from it" % (sharp, deg(up, unit(cam - (cam @ x) * x)), deg(up, side)))
        return Q, mid + up * (floor_level((X - mid) @ up))
    placed = [v for v in m["views"] if v["placed"]]
    R = np.array([v["R"] for v in placed])
    up = np.linalg.eigh(R[:, 0].T @ R[:, 0])[1][:, 0]
    if up @ R[:, 1].mean(0) > 0:
        up = -up
    n = {}
    for v in placed:
        n[v["station"]] = n.get(v["station"], 0) + 1
    fw = np.array([v["R"][2] for v in placed if n[v["station"]] > 1] or R[:, 2]).mean(0)
    y = unit(fw - (fw @ up) * up)
    Q = np.stack([np.cross(y, up), y, up])
    X = z["X"][np.isfinite(z["X"][:, 0])]
    origin = np.median(X, axis=0)
    origin = origin + up * (np.percentile((X - origin) @ up, 2.0))
    return Q, origin


def view_outline(corners, R, C, f, k, width, height):
    """Outline in a picture of a flat thing with these corners, cut at the picture's near plane, or None."""
    n = 24                                     # points along the edges, because the lens bends them
    P = np.concatenate([a + (b - a) * np.linspace(0, 1, n, endpoint=False)[:, None]
                        for a, b in zip(corners, np.roll(corners, -1, 0))])
    x = (P - C) @ R.T
    x = x[x[:, 2] > 0.05 * np.abs(x).max()]
    if len(x) < 3:
        return None
    u = x[:, :2] / x[:, 2:3]
    u = u[(u ** 2).sum(1) < (2.5 * width / f) ** 2]
    if len(u) < 3:
        return None
    return f * (1 + k * (u ** 2).sum(1, keepdims=True)) * u + [width / 2.0, height / 2.0]


def group_places(C, near):
    """Number of the place of every position in C: positions closer than `near` to the first one of a place belong to it."""
    out, n = np.full(len(C), -1), 0
    for i in range(len(C)):
        if out[i] < 0:
            out[(out < 0) & (np.linalg.norm(C - C[i], axis=1) < near)] = n
            n += 1
    return out


def floor_coverage(views, place, height, x, y):
    """How many places look at each square of the floor plan, at `height` (walls and people in between are not looked at).

    views: [(R room to camera, position, focal, width, height in pixels)], place: number of each view's place.
    """
    gx, gy = np.meshgrid((x[:-1] + x[1:]) / 2, (y[:-1] + y[1:]) / 2)
    P = np.stack([gx.ravel(), gy.ravel(), np.full(gx.size, height)], 1)
    sees = np.zeros((int(max(place)) + 1, len(P)), bool)
    for (R, c, f, w, h), q in zip(views, place):
        xc = (P - c) @ R.T
        with np.errstate(all="ignore"):
            u = np.abs(f * xc[:, :2] / xc[:, 2:3])
        sees[q] |= (xc[:, 2] > 0) & (u[:, 0] < w / 2) & (u[:, 1] < h / 2)
    return sees.sum(0).reshape(gx.shape)


def binary_model(folder):
    """Write the binary files of a COLMAP text model beside it, when COLMAP is installed.

    Binary files of an earlier export go first: COLMAP and the trainers read them in preference to the
    text, so that a new solve would silently keep the old cameras.
    """
    for name in ("cameras", "images", "points3D", "frames", "rigs"):
        try:
            os.remove(os.path.join(folder, name + ".bin"))
        except FileNotFoundError:
            pass
    try:
        subprocess.run(["colmap", "model_converter", "--input_path", folder, "--output_path", folder, "--output_type", "BIN"],
                       capture_output=True)
    except FileNotFoundError:
        pass


def cmd_export(args):
    import shutil
    d = args.dir
    m, z, periods = load_model(d)
    Q, origin = room_frame(m, z)
    s = args.scale
    disp = solved_display(z)
    room = {"scale_m_per_unit": s, "scale_note": args.scale_note, "Q": Q.tolist(), "origin": origin.tolist()}
    save_json(os.path.join(d, "room.json"), room)
    X = s * (z["X"] - origin) @ Q.T
    okp = np.isfinite(X[:, 0])
    stations = {k: s * Q @ (np.array(c) - origin) for k, c in m["stations"].items()}
    data, _ = good_periods(d)
    recs = {r["id"]: r for r in data["recordings"]}
    timeline = {}
    for path in args.timeline or []:
        for f in load_json(path).get("cameras", []):
            c = f.get("in_recording") or f.get("sync") or {}
            if "rate" in c and "offset" in c and c.get("ok", True):
                timeline[os.path.basename(f["file"])] = (c["rate"], c["offset"])
    out = {"units": "metres" if args.scale_note else "model units (no scale set)", "scale_note": args.scale_note,
           "frame": "z up (estimated from the cameras being level), y the way the tripod cameras look, "
                    "x to their right, floor near z = 0 (estimated)",
           "direction": "unit vector the camera looks along; pan is clockwise from +y seen from above, "
                        "tilt is up from level, both in degrees", "recordings": []}
    if disp is not None:
        c = [disp[0], disp[0] + disp[1], disp[0] + disp[1] + disp[2], disp[0] + disp[2]]
        disp = np.array([s * Q @ (q - origin) for q in c])
        out["frame"] = ("z up, x along the display's top edge to the right, y into the display's wall; "
                        "origin on the floor (estimated) below the middle of the display")
        out["display"] = {"corners": np.round(disp, 4).tolist(),
                          "order": "top left, top right, bottom right, bottom left of the lit picture, as the audience sees it",
                          "width": round(float(np.linalg.norm(disp[1] - disp[0])), 4),
                          "height": round(float(np.linalg.norm(disp[3] - disp[0])), 4)}
    by_rec, again = {}, repeats(d)
    for i, (v, p) in enumerate(zip(m["views"], periods)):
        e = {"id": p["id"], "file": p["file"], "t0": p["t0"], "t1": p["t1"], "single_frame": bool(p.get("shot")),
             "stack_times": p.get("stack_times"), "frame_time": p.get("frame_time"), "placed": v["placed"]}
        tl = timeline.get(os.path.basename(p["file"]))
        if tl:
            e["t0_event"], e["t1_event"] = round(tl[0] * p["t0"] + tl[1], 3), round(tl[0] * p["t1"] + tl[1], 3)
        if p.get("photo"):
            e["photo"] = True
            if p.get("t_event") is not None:
                e["t0_event"] = e["t1_event"] = p["t_event"]
            if p.get("focal_px"):
                e["f_px_camera"] = p["focal_px"]
        if v["placed"]:
            Rr = np.array(v["R"]) @ Q.T
            e.update({"position": np.round(stations[v["station"]], 4).tolist(), "station": v["station"],
                      "direction": np.round(Rr[2], 5).tolist(),
                      "pan_deg": round(math.degrees(math.atan2(Rr[2, 0], Rr[2, 1])), 3),
                      "tilt_deg": round(math.degrees(math.asin(max(-1, min(1, Rr[2, 2])))), 3),
                      "roll_deg": round(math.degrees(math.asin(max(-1, min(1, Rr[0, 2])))), 3),
                      "R_room_to_camera": np.round(Rr, 6).tolist(),
                      "f_px": round(v["f"], 2), "k1": round(v["k"], 5),
                      "hfov_deg": round(2 * math.degrees(math.atan(p["width"] / 2 / v["f"])), 3),
                      "points": v["points"], "error_px": v["error_px"]})
        by_rec.setdefault(p["rec"], []).append(e)
        for q in again.get(p["id"], []):       # later periods with this same view
            e2 = dict(e, id=q["id"], file=q["file"], t0=q["t0"], t1=q["t1"], stack_times=q.get("stack_times"),
                      frame_time=q.get("frame_time"), same_view_as=p["id"])
            tl = timeline.get(os.path.basename(q["file"]))
            if tl:
                e2["t0_event"], e2["t1_event"] = round(tl[0] * q["t0"] + tl[1], 3), round(tl[0] * q["t1"] + tl[1], 3)
            by_rec[p["rec"]].append(e2)
    for rid, views in by_rec.items():
        r = recs.get(rid, {})
        views.sort(key=lambda v: (v["file"], v["t0"]))
        pos = [v["position"] for v in views if v["placed"]]
        out["recordings"].append({"id": rid, "event": r.get("event", ""), "files": r.get("files", []),
                                  "tripod": bool(r.get("tripod")),
                                  "position": pos[0] if pos and r.get("tripod") else None, "views": views})
    out["stats"] = m["stats"]
    save_json(args.json or os.path.join(d, "cameras.json"), out)

    # COLMAP text model with the images and masks it refers to
    cm = os.path.join(d, "export")
    sp = os.path.join(cm, "sparse", "0")
    for sub in (sp, os.path.join(cm, "images"), os.path.join(cm, "masks")):
        os.makedirs(sub, exist_ok=True)
    from scipy.spatial.transform import Rotation
    try:
        import cv2
    except ImportError:
        cv2 = None
    ov, ot, xy, err = z["ov"], z["ot"], z["xy"], z["err"]
    use = np.isfinite(err) & okp[ot]
    col = np.full((len(X), 3), 128, int)
    tracks = {}
    with open(os.path.join(sp, "cameras.txt"), "w") as fc, open(os.path.join(sp, "images.txt"), "w") as fi:
        fc.write("# Camera list with one line of data per camera:\n#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n")
        fi.write("# Image list with two lines of data per image:\n#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME\n"
                 "#   POINTS2D[] as (X, Y, POINT3D_ID)\n")
        for i, (v, p) in enumerate(zip(m["views"], periods)):
            if not v["placed"]:
                continue
            w, h = p["width"], p["height"]
            fc.write("%d SIMPLE_RADIAL %d %d %.4f %.1f %.1f %.6f\n" % (i + 1, w, h, v["f"], w / 2, h / 2, v["k"]))
            Rr = np.array(v["R"]) @ Q.T
            q = Rotation.from_matrix(Rr).as_quat()
            t = -Rr @ stations[v["station"]]
            fi.write("%d %.9f %.9f %.9f %.9f %.6f %.6f %.6f %d %s.jpg\n" % (i + 1, q[3], q[0], q[1], q[2], *t, i + 1, p["id"]))
            o = np.where(use & (ov == i))[0]
            px = xy[o] + [w / 2, h / 2]
            fi.write(" ".join("%.2f %.2f %d" % (a, b, c + 1) for (a, b), c in zip(px, ot[o])) + "\n")
            for j, c in enumerate(ot[o]):
                tracks.setdefault(int(c), []).append((i + 1, j, float(err[o[j]])))
            src = os.path.join(d, "stacks", p["id"] + ".jpg")
            if cv2 is not None and len(o):
                img = cv2.imread(src)
                pi = np.clip(px.astype(int), 0, [w - 1, h - 1])
                col[ot[o]] = img[pi[:, 1], pi[:, 0], ::-1]
            dst = os.path.join(cm, "images", p["id"] + ".jpg")
            if not os.path.exists(dst):
                shutil.copyfile(src, dst)
            if p.get("photo") and os.path.exists(p["photo"]):        # the 16-bit picture, for the training
                deep = os.path.join(cm, "images", p["id"] + ".tif")
                if not os.path.exists(deep):
                    shutil.copyfile(p["photo"], deep + ".part")
                    os.replace(deep + ".part", deep)
            mine, dst = os.path.join(d, "masks", p["id"] + ".png"), os.path.join(cm, "masks", p["id"] + ".jpg.png")
            ig = ignore_mask(d, p["id"], w, h) if cv2 is not None else None
            if ig is None and (disp is None or cv2 is None):
                shutil.copyfile(mine, dst)
            else:
                mk = cv2.imread(mine, cv2.IMREAD_GRAYSCALE)
                if ig is not None:
                    mk[ig] = 0
                q = None if disp is None else view_outline(disp, Rr, stations[v["station"]], v["f"], v["k"], w, h)
                if q is not None:              # what the display shows is not part of the room
                    cv2.fillPoly(mk, [np.round(q).astype(np.int32)], 0)
                    cv2.polylines(mk, [np.round(q).astype(np.int32)], True, 0, 8)
                cv2.imwrite(dst, mk)
    with open(os.path.join(sp, "points3D.txt"), "w") as fp:
        fp.write("# 3D point list with one line of data per point:\n"
                 "#   POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[] as (IMAGE_ID, POINT2D_IDX)\n")
        for c, tr in tracks.items():
            fp.write("%d %.6f %.6f %.6f %d %d %d %.3f %s\n" % (
                c + 1, *X[c], *col[c], float(np.mean([e for _, _, e in tr])), " ".join("%d %d" % (a, b) for a, b, _ in tr)))
    binary_model(sp)
    # how many places saw each point: two is the least that gives depth, more is better. Frames by hand
    # from one standing place are one place (within half a metre, or 1/20 of the cameras' spread without a scale)
    ids = np.array(list(tracks))
    at = np.array(list(stations.values()))
    near = 0.5 if args.scale_note else 0.05 * float(np.linalg.norm(np.ptp(at, axis=0)))
    place = group_places(at, near)
    st_of = dict(zip(stations, place))
    vst = np.array([st_of.get(v["station"], -1) for v in m["views"]])
    pair = np.unique(np.c_[ot[use], vst[ov[use]]], axis=0)
    seen = np.bincount(pair[:, 0], minlength=len(X))[ids]
    P = X[ids]
    ray = unit(at[[list(stations).index(m["views"][i]["station"]) for i in ov[use]]] - X[ot[use]])
    mid = np.zeros((len(X), 3))
    np.add.at(mid, ot[use], ray)
    wide = np.zeros(len(X))
    np.maximum.at(wide, ot[use], np.degrees(np.arccos(np.clip((ray * unit(mid)[ot[use]]).sum(1), -1, 1))))
    wide = 2 * wide[ids]
    edges = np.percentile(P[:, 1], [0, 100 / 3, 200 / 3, 100])
    out["coverage"] = {"note": "room points by the number of places that saw them, in thirds of the room along y (the way "
                               "the tripod cameras look); frames from one standing place count once; angle = between the "
                               "outermost sight lines of a point (a few degrees means poor depth)",
                       "places": int(place.max()) + 1, "thirds": []}
    for a, b in zip(edges[:-1], edges[1:]):
        k = (P[:, 1] >= a) & (P[:, 1] <= b)
        k, ang = seen[k], wide[k]
        out["coverage"]["thirds"].append({"y_from": round(float(a), 2), "y_to": round(float(b), 2), "points": int(len(k)),
                                          "seen_from_1": int((k == 1).sum()),
                                          "seen_from_2": int((k == 2).sum()), "seen_from_3_or_4": int(((k > 2) & (k < 5)).sum()),
                                          "seen_from_5_or_more": int((k >= 5).sum()), "angle_median_deg": round(float(np.median(ang)), 1)})
    step = 1.0 if args.scale_note else near * 2
    lo, hi = np.percentile(np.r_[P[:, :2], at[:, :2]], [2, 98], axis=0)
    gx, gy = (np.arange(math.floor(lo[i] / step), math.ceil(hi[i] / step) + 1) * step for i in (0, 1))
    placed = [(np.array(v["R"]) @ Q.T, stations[v["station"]], v["f"], p["width"], p["height"])
              for v, p in zip(m["views"], periods) if v["placed"]]
    cells = floor_coverage(placed, [st_of[v["station"]] for v in m["views"] if v["placed"]], step, gx, gy)
    out["coverage"]["floor"] = {"note": "how many places look at each square of the floor plan, at height %g; rows from the "
                                        "display's wall backwards; what stands in between is not looked at" % step,
                                "x_edges": np.round(gx, 2).tolist(), "y_edges": np.round(gy[::-1], 2).tolist(),
                                "places": cells[::-1].tolist()}
    save_json(args.json or os.path.join(d, "cameras.json"), out)
    plot_top(os.path.join(d, "top.png") if not args.plot else args.plot, out, P, seen, args.title)
    print("wrote %s, %s and the plot: %d views, %d points" % (
        args.json or os.path.join(d, "cameras.json"), cm, sum(v["placed"] for v in m["views"]), len(tracks)))
    ph = [(v, p) for v, p in zip(m["views"], periods) if p.get("photo")]
    if ph:
        r = [v["f"] / p["focal_px"] - 1 for v, p in ph if v["placed"] and p.get("focal_px")]
        print("photographs: %d of %d placed%s" % (sum(v["placed"] for v, _ in ph), len(ph), "; solved focal length against the "
              "camera's own note: median %+.1f%%, most %.1f%%" % (100 * np.median(r), 100 * np.abs(r).max()) if r else ""))


def plot_top(path, cams, X, seen, title):
    """Top view and side view of the room points (darker = seen from more positions) and the cameras."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, ink2, hues = "#191919", "#666666", ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
    events = sorted({r["event"] for r in cams["recordings"]})
    lo, hi = np.percentile(X, 1, axis=0), np.percentile(X, 99, axis=0)
    ctr = [v["position"] for r in cams["recordings"] for v in r["views"] if v["placed"]]
    lo, hi = np.minimum(lo, np.min(ctr, axis=0)) - 0.5, np.maximum(hi, np.max(ctr, axis=0)) + 0.5
    span = hi - lo
    wide = 7.0
    fig, axes = plt.subplots(2, 1, figsize=(wide + 2.6, wide * (span[1] + span[2]) / span[0] + 1.9),
                             gridspec_kw={"height_ratios": [span[1], span[2]], "hspace": 0.18, "left": 0.08,
                                          "right": wide / (wide + 2.6), "top": 0.93, "bottom": 0.07}, dpi=130)
    unit_name = "m" if cams["units"].startswith("metres") else "model units"
    greys = [("#c9c9c9", seen <= 2, "room point seen from 1 or 2 places"),
             ("#8f8f8f", (seen > 2) & (seen < 5), "seen from 3 or 4"), ("#3b3b3b", seen >= 5, "seen from 5 or more")]
    for ax, (a, b), name in ((axes[0], (0, 1), "Top view"), (axes[1], (0, 2), "Side view (from behind the tripod cameras)")):
        for g, sel, _ in greys:
            ax.scatter(X[sel, a], X[sel, b], s=2, c=g, linewidths=0, rasterized=True)
        for r in cams["recordings"]:
            c = hues[events.index(r["event"]) % len(hues)]
            vs = [v for v in r["views"] if v["placed"]]
            if not vs:
                continue
            if r["tripod"]:
                p = vs[0]["position"]
                for v in vs:                       # one line per view, as long as 1.5 m, along its direction
                    dx = 1.5 * np.array(v["direction"])
                    ax.plot([p[a], p[a] + dx[a]], [p[b], p[b] + dx[b]], color=c, lw=0.8, alpha=0.5)
                ax.scatter([p[a]], [p[b]], s=90, c=c, edgecolors="white", linewidths=2, zorder=5)
                ax.annotate(r["id"], (p[a], p[b]), xytext=(7, 7), textcoords="offset points", color=ink, fontsize=9,
                            zorder=6)
            else:
                ax.scatter([v["position"][a] for v in vs], [v["position"][b] for v in vs], s=16, c=c, marker="^",
                           edgecolors="white", linewidths=0.5, zorder=4)
        ax.set_aspect("equal")
        ax.set_xlim(lo[a], hi[a])
        ax.set_ylim(lo[b], hi[b])
        ax.set_title(name, loc="left", color=ink, fontsize=11)
        ax.set_xlabel("x (%s)" % unit_name, color=ink2)
        ax.set_ylabel("%s (%s)" % ("y" if b == 1 else "z, up", unit_name), color=ink2)
        ax.grid(True, color="#e6e6e6", lw=0.6)
        ax.tick_params(colors=ink2, labelsize=8)
        for sp in ax.spines.values():
            sp.set_visible(False)
    from matplotlib.lines import Line2D
    hand = [Line2D([], [], marker="o", ls="", color=hues[i % len(hues)], markersize=8, label=e or "event")
            for i, e in enumerate(events)]
    hand += [Line2D([], [], marker="o", ls="", color=ink2, markersize=9, markeredgecolor="white", label="tripod position, lines = views"),
             Line2D([], [], marker="^", ls="", color=ink2, markersize=5, label="hand-held frame")]
    hand += [Line2D([], [], marker="o", ls="", color=g, markersize=4, label=lab) for g, _, lab in greys]
    axes[0].legend(handles=hand, loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False, fontsize=8, labelcolor=ink2)
    fig.suptitle(title or "Room points and camera positions", x=0.02, ha="left", color=ink, fontsize=13)
    fig.text(0.02, 0.005, "Scale: %s" % (cams["scale_note"] or "not set"), color=ink2, fontsize=8)
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ----------------------------------------------------------------------------
# check: hold views out, solve without them, register them, compare; and measure


def cmd_check(args):
    """Hold-out test. Every `--every`-th view is left out of the solve, registered afterwards against the
    finished model, and compared with the full solve.

    With a display in the model the solve without them starts from the full solve's other views and is
    refined without the held-out views' measurements: this tests how well single views are placed, not
    whether the whole model is right. `--hold NAME` leaves out all views of one station or recording,
    which tests how well a whole camera is found from what the others measured.
    """
    d = args.dir
    m, z, _ = load_model(d)
    periods, views, ov, ot, oxy, kp, disp = build_problem(d, log=lambda *a: None)
    placed = np.array([v["placed"] for v in m["views"]])
    st = np.array([v["station"] for v in views])
    rng = np.random.default_rng(args.seed)
    hold = np.zeros(len(views), bool)
    cand = rng.permutation(np.where(placed)[0])
    if args.hold:
        hold = placed & np.array([any(v["id"].startswith(h) for h in args.hold) for v in m["views"]])
        cand = []
    for i in cand[:max(1, len(cand) // args.every)]:
        hold[i] = True
    sol = Solver(views, ov, ot, oxy, seed=args.seed + 1, log=lambda *a: None)
    sol.hold = hold.copy()
    if disp and not args.own_start:
        known = {i: (np.array(v["R"]), np.array(m["stations"][v["station"]]), v["f"])
                 for i, v in enumerate(m["views"]) if v["placed"] and not hold[i]}
        for i in known:
            sol.k[i] = m["views"][i]["k"]
        start_display(sol, disp, log=lambda *a: None, known=known)
        sol.bundle(free_k=True, max_nfev=60, quota=1000)
    else:
        start = None if args.own_start else colmap_start(d, periods, args.threads, skip=set(np.where(hold)[0]))
        if not solve_from(sol, start, log=lambda *a: None):
            sys.exit("evcam.py: the solve without the held-out views did not start")
        sol.bundle(free_k=True, max_nfev=60)
    sol.triangulate(thr=3.0)
    sol.hold[:] = False
    for _ in range(3):                         # as the solve does it: the first view of a station finds its position, the others use it
        sol.place_views(20, 0.35, views=np.where(hold)[0])
    ours = np.where(hold & sol.vplaced)[0]
    if len(ours):                              # together: the position all held-out views of a station share
        sol.bundle(fix_model=True, only_views=ours, max_nfev=60)
        sol.ok[:] = True
        sol.triangulate(thr=3.0)
        sol.drop_weak()                        # the same demands as in the solve
    # bring the hold-out model into the frame of the full model, using the points both have
    Xf = z["X"]
    both = np.isfinite(Xf[:, 0]) & np.isfinite(sol.X[:, 0])
    s, R, t = similarity(sol.X[both], Xf[both])
    for _ in range(2):
        e = np.linalg.norm(s * sol.X[both] @ R.T + t - Xf[both], axis=1)
        keep = e < 3 * np.median(e)
        s, R, t = similarity(sol.X[both][keep], Xf[both][keep])
    room = load_json(os.path.join(d, "room.json")) if os.path.exists(os.path.join(d, "room.json")) else {}
    metres = room.get("scale_m_per_unit", 1.0)
    rows = []
    for i in np.where(hold)[0]:
        v = m["views"][i]
        row = {"id": v["id"], "tripod": int((st == st[i]).sum()) > 1, "registered": bool(sol.vplaced[i])}
        if sol.vplaced[i]:
            Rv = sol.R[i] @ R.T
            row["direction_deg"] = math.degrees(math.acos(max(-1, min(1, (np.trace(Rv @ np.array(v["R"]).T) - 1) / 2))))
            row["focal_pct"] = 100 * abs(sol.f[i] / v["f"] - 1)
            c = s * R @ sol.C[sol.st[i]] + t
            row["position_m"] = metres * float(np.linalg.norm(c - np.array(m["stations"][v["station"]])))
        rows.append(row)
    reg = [r for r in rows if r["registered"]]
    out = {"held_out": len(rows), "registered": len(reg), "held": args.hold or "every %d" % args.every, "views_left_in": int(placed.sum()) - len(rows),
           "points_compared": int(both.sum()), "rows": rows}
    for key in ("direction_deg", "focal_pct", "position_m"):
        for kind in (True, False):
            val = [r[key] for r in reg if r["tripod"] == kind]
            if val:
                out["%s_%s" % (key, "tripod" if kind else "single")] = {
                    "median": float(np.median(val)), "worst": float(np.max(val)), "n": len(val)}
    save_json(os.path.join(d, "check_holdout%s.json" % ("_" + "_".join(args.hold) if args.hold else "")), out)
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=1))


def cmd_speaker(args):
    """The speaker seen by two cameras at the same event time should be in one place.

    Takes two track files from evpeople.py (one per camera). For every moment both cameras
    see the speaker's head while standing still, the two rays are intersected: the gap between
    them is the error, the meeting point is where the speaker stood.
    """
    d = args.dir
    m, z, periods = load_model(d)
    room = load_json(os.path.join(d, "room.json"))
    Q, origin, sc = np.array(room["Q"]), np.array(room["origin"]), room["scale_m_per_unit"]
    again = repeats(d)                         # still periods that repeat a solved view count as well
    spans = [(v, per) for v, p in zip(m["views"], periods) if v["placed"] and not p.get("shot") for per in [p] + again.get(p["id"], [])]
    rays = []
    for path in args.tracks:
        tr = load_json(path)
        who = [p for p in tr["people"] if p.get("speaker")]
        if not who:
            sys.exit("evcam.py: no speaker marked in %s" % path)
        p, got = who[0], []
        w, h = tr["source_size"]
        for t, tc, fi, kp in zip(p["t"], p["t_cam"], p["file"], p["keypoints"]):
            head = np.array([k[:2] for k in kp[:5] if k[2] > 0.3])
            if len(head) < 2:
                continue
            name = os.path.basename(tr["files"][fi]["file"]).split(".")[0]
            for v, per in spans:
                if os.path.basename(per["file"]).split(".")[0] == name and per["t0"] <= tc <= per["t1"]:
                    px = head.mean(0) * [w, h] - [w / 2, h / 2]
                    dirc = pixel_rays(px[None], v["f"], v["k"])[0] @ np.array(v["R"])
                    got.append((t, np.array(m["stations"][v["station"]]), dirc))
                    break
        rays.append(got)
        print("%s: speaker head in %d samples inside solved still periods" % (os.path.basename(path), len(got)))
    if len(rays) != 2 or not rays[0] or not rays[1]:
        sys.exit("evcam.py: need two cameras that both see the speaker")
    tb = np.array([r[0] for r in rays[1]])
    gaps, pos, when = [], [], []
    for t, ca, da in rays[0]:
        j = int(np.argmin(np.abs(tb - t)))
        if abs(tb[j] - t) > args.within:
            continue
        _, cb, db = rays[1][j]
        A = np.stack([da, -db], 1)
        la, lb = np.linalg.lstsq(A, cb - ca, rcond=None)[0]
        pa, pb = ca + la * da, cb + lb * db
        if la > 0 and lb > 0:
            gaps.append(sc * np.linalg.norm(pa - pb))
            pos.append(sc * Q @ ((pa + pb) / 2 - origin))
            when.append(t)
    if not gaps:
        sys.exit("evcam.py: the two cameras never see the speaker at the same time")
    gaps, pos = np.array(gaps), np.array(pos)
    ang = math.degrees(math.acos(abs(float(np.clip(rays[0][0][2] @ rays[1][0][2], -1, 1)))))
    out = {"moments": len(gaps), "ray_gap_m": {"median": float(np.median(gaps)), "p90": float(np.percentile(gaps, 90))},
           "angle_between_cameras_deg": ang, "head_position_median_m": np.median(pos, axis=0).round(3).tolist(),
           "head_position_spread_m": pos.std(axis=0).round(3).tolist(),
           "head_height_m": {"median": float(np.median(pos[:, 2])), "p10": float(np.percentile(pos[:, 2], 10)),
                             "p90": float(np.percentile(pos[:, 2], 90))}}
    save_json(os.path.join(d, "check_speaker.json"), out)
    save_json(os.path.join(d, "speaker_place.json"), {
        "what": "middle of the speaker's face in the room, from two cameras at the same event time",
        "units": "metres" if room.get("scale_note") else "model units", "scale_note": room.get("scale_note", ""),
        "columns": ["event_time", "x", "y", "z", "gap between the two sight lines"],
        "rows": [[round(t, 3)] + [round(float(c), 3) for c in q] + [round(float(g), 3)] for t, q, g in zip(when, pos, gaps)]})
    print(json.dumps(out, indent=1))


def cmd_measure(args):
    """Room position of things picked by hand in two or more images, and distances between them.

    Each --point is NAME=ID:X,Y/ID:X,Y/... (pixels in the full-size image of view ID).
    """
    d = args.dir
    m, z, periods = load_model(d)
    room = load_json(os.path.join(d, "room.json")) if os.path.exists(os.path.join(d, "room.json")) else None
    idx = {v["id"]: i for i, v in enumerate(m["views"])}
    pts = {}
    for spec in args.point:
        name, picks = spec.split("=")
        A, b, rays = np.zeros((3, 3)), np.zeros(3), []
        for pick in picks.split("/"):
            vid, xy = pick.split(":")
            v, p = m["views"][idx[vid]], periods[idx[vid]]
            x, y = [float(t) for t in xy.split(",")]
            dirc = pixel_rays(np.array([[x - p["width"] / 2, y - p["height"] / 2]]), v["f"], v["k"])[0] @ np.array(v["R"])
            c = np.array(m["stations"][v["station"]])
            P = np.eye(3) - np.outer(dirc, dirc)
            A += P
            b += P @ c
            rays.append((c, dirc))
        X = np.linalg.solve(A, b)
        miss = max(np.linalg.norm(np.cross(X - c, dirc)) for c, dirc in rays)
        pts[name] = X
        shown = X if room is None else room["scale_m_per_unit"] * np.array(room["Q"]) @ (X - np.array(room["origin"]))
        print("%s: %s  rays miss by %.4f model units" % (name, np.round(shown, 3), miss))
    names = list(pts)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            dist = float(np.linalg.norm(pts[names[i]] - pts[names[j]]))
            print("%s - %s: %.4f model units%s" % (names[i], names[j], dist,
                  "" if room is None else ", %.3f m" % (dist * room["scale_m_per_unit"])))


def main():
    try:
        sys.stdout.reconfigure(line_buffering=True)        # so that a log file shows how far a long step is
    except AttributeError:
        pass
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("scan", help="find the still periods of every recording")
    s.add_argument("recs")
    s.add_argument("dir")
    s.add_argument("--step", type=float, default=2.0, help="seconds between samples (default 2)")
    s.add_argument("--tol", type=float, default=0.75,
                   help="movement that still counts as still, in pixels of a 480-wide frame (default 0.75)")
    s.add_argument("--min", type=float, default=6.0, help="shortest still period in seconds (default 6)")
    s.add_argument("--move", type=float, default=0.12,
                   help="hand-held camera: keep a frame when the view moved this share of the width (default 0.12)")
    s.add_argument("--gap", type=float, default=10.0,
                   help="hand-held camera: keep a frame at least this often, in seconds (default 10)")
    s.set_defaults(fn=cmd_scan)
    s = sub.add_parser("stack", help="one clean image and one mask per still period")
    s.add_argument("dir")
    s.add_argument("-n", type=int, default=31, help="frames per still period (default 31)")
    s.add_argument("--workers", type=int, default=8)
    s.set_defaults(fn=cmd_stack)
    s = sub.add_parser("photos", help="add photographs as views")
    s.add_argument("dir")
    s.add_argument("photos", nargs="+", metavar="PHOTOS.json", help="written by evstills.py develop")
    s.add_argument("--size", type=int, default=2880, help="longer side used for finding features (default 2880)")
    s.add_argument("--only", action="append", default=[], help="only photographs of this name (a pattern; may be repeated)")
    s.add_argument("--widest", type=float, default=0.0, metavar="F",
                   help="only views at least this wide: focal length at most F times the longer side (1.0 is 36 mm on a full-frame camera)")
    s.set_defaults(fn=cmd_photos)
    s = sub.add_parser("match", help="features and matches between the clean images")
    s.add_argument("dir")
    s.add_argument("--threads", type=int, default=8)
    s.add_argument("--features", type=int, default=8000, help="most features per image (default 8000)")
    s.add_argument("--peak", type=float, default=0.004, help="feature contrast threshold (default 0.004)")
    s.add_argument("--search", choices=("colmap", "fast"), default="colmap",
                   help="who searches for matches: COLMAP on the CPU (thorough, slow), or fast: PyTorch on a "
                        "GPU when there is one, else OpenCV's approximate search")
    s.add_argument("--top", type=int, default=5000, help="fast search: features per image that take part (default 5000)")
    s.add_argument("--learned", action="store_true",
                   help="features and matches from trained networks (ALIKED and LightGlue; needs PyTorch and kornia). "
                        "Far better between wide and close views, and in dark pictures. Starts the database afresh")
    s.add_argument("--also", action="append", help="learned: take in the matches of this COLMAP database too (repeatable)")
    s.add_argument("--cached", action="store_true", help="learned: only use the pairs that were matched before")
    s.add_argument("--stride", type=int, default=1, help="learned: take every n-th single frame only (default 1)")
    s.add_argument("--only", action="append", help="learned: only recordings whose id starts with this (repeatable)")
    s.add_argument("--run", default="", help="fast search: command to run it under (a GPU queue, or env to hide the GPU)")
    s.set_defaults(fn=cmd_match)
    s = sub.add_parser("rawmatch", help="(used by match --gpu) raw matches for all new image pairs")
    s.add_argument("db")
    s.add_argument("out")
    s.add_argument("--top", type=int, default=5000)
    s.add_argument("--skip", help="file with image names to leave out")
    s.set_defaults(fn=lambda a: print("%d image pairs with raw matches" % raw_matches(
        a.db, a.out, a.top, skip=set(open(a.skip).read().split()) if a.skip else ()), flush=True))
    s = sub.add_parser("display", help="find the slide deck's page in every view: points on the wall display (optional)")
    s.add_argument("dir")
    s.add_argument("--pages", help="folder with the deck's pages as pictures")
    s.add_argument("--outline", action="append", metavar="SLIDES.json",
                   help="without a deck: take the display's outline from a camera's slide file of evslides.py (repeatable)")
    s.add_argument("--shown", action="append", help="slide timeline of a camera from evslides.py: try only the pages "
                                                    "showing at a view's time (repeatable; needs --timeline)")
    s.add_argument("--timeline", action="append", help="event JSON from evsync.py (repeatable)")
    s.add_argument("--within", type=float, default=3.0, help="--shown: also pages shown this many seconds earlier or later")
    s.add_argument("--only", action="append", help="only recordings whose id starts with this (repeatable)")
    s.add_argument("--learned", action="store_true", help="use the trained networks (see match) instead of SIFT")
    s.set_defaults(fn=cmd_display)
    s = sub.add_parser("solve", help="positions, directions, focal lengths, points")
    s.add_argument("dir")
    s.add_argument("--threads", type=int, default=8)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--keep", action="store_true", help="with --from: that solve stays exactly as it is, other views are added to it")
    s.add_argument("--from", dest="start_model", metavar="MODEL.json", action="append", default=[],
                   help="start from the views placed in an earlier solve (and the display); a second --from adds "
                        "the views only that one has, moved into the first's frame by the views they share")
    s.add_argument("--own-start", action="store_true", help="do not use COLMAP's mapper for the first model")
    s.add_argument("--reuse-start", action="store_true", help="read COLMAP's models from the last run, do not rerun it")
    s.set_defaults(fn=cmd_solve)
    s = sub.add_parser("export", help="COLMAP model, cameras.json and a top-view plot")
    s.add_argument("dir")
    s.add_argument("--scale", type=float, default=1.0, help="metres per model unit")
    s.add_argument("--scale-note", default="", help="how the scale was set (goes into the outputs)")
    s.add_argument("--timeline", action="append", help="event JSON from evsync.py, for event times (repeatable)")
    s.add_argument("--json", help="where to write cameras.json (default DIR/cameras.json)")
    s.add_argument("--plot", help="where to write the plot (default DIR/top.png)")
    s.add_argument("--title", default="")
    s.set_defaults(fn=cmd_export)
    s = sub.add_parser("check", help="hold views out, solve without them, register them, compare")
    s.add_argument("dir")
    s.add_argument("--every", type=int, default=5, help="hold out one view in this many (default 5)")
    s.add_argument("--threads", type=int, default=8)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--own-start", action="store_true")
    s.add_argument("--hold", action="append", metavar="NAME", help="hold out all views whose id starts with this (repeatable)")
    s.set_defaults(fn=cmd_check)
    s = sub.add_parser("speaker", help="the speaker seen by two cameras at one time should be in one place")
    s.add_argument("dir")
    s.add_argument("tracks", nargs=2, help="two track files from evpeople.py, one per camera")
    s.add_argument("--within", type=float, default=0.2, help="largest time difference between samples (default 0.2 s)")
    s.set_defaults(fn=cmd_speaker)
    s = sub.add_parser("measure", help="room position of things picked by hand in two or more images")
    s.add_argument("dir")
    s.add_argument("--point", action="append", required=True, help="NAME=ID:X,Y/ID:X,Y (repeatable)")
    s.set_defaults(fn=cmd_measure)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
