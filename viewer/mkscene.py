#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Put the results of the other tools together as one scene for the viewer.

    python3 viewer/mkscene.py -o OUTDIR --title "Talk" [--cameras cameras.json [--timeline SYNC.json]]
        [--room room.ply [--support room.support.u8] [--max-splats N]]
        [--layer LAYER.json ... [--layer-distance D]]
        [--slides SLIDES.json]
        [--speech mix.wav --speech-start T] [--sound FILE ...]
        [--captions words.vtt] [--start S] [--end E]
        [--stage [--stage-person 1.7] [--stage-lift 0]]
        [--place PLACE.json]
    python3 viewer/mkscene.py --selftest

Every part is optional; what is missing is left out of the scene and said so.
OUTDIR gets scene.json and the files it names, ready for viewer/serve.py.

  --cameras   what `evcam.py export` writes: the room frame (z up), and for every
              still period of every camera its position, rotation and lens.
              Seats are put where the tripods stood.
  --timeline  the event's sync file from `evsync.py`. With it each camera view
              gets its span in event time, which is how a cut-out or a slide
              measurement finds the view it was filmed in. (Not needed when
              `evcam.py export` was itself given the timeline.)
  --room     the splat PLY (`evsplat.py train` writes room.ply and
              room.support.u8). It is packed into the viewer's compact form.
  --layer     the .json `evpeople.py layer` writes beside its video. The cut-out
              is stood in the room by the camera that filmed it: along that
              camera's line of sight, where the person's feet meet the floor,
              or at --layer-distance (room units from the camera) when the feet
              are hidden. Give --layer once for each cut-out.
  --slides    what `evslides.py event` writes. The slide timeline is copied; the
              display's corners, which that tool gives in camera pixels, are
              turned into room coordinates with the solved cameras: each corner
              is where the sight lines from two or more tripod positions meet.
  --speech    one sound file of the talk; it is made to come from the speaker
              layer (or the display, or nowhere, in that order of what exists).
              --speech-start is the event time of its first sample.
  --sound     further sound files, played unplaced ("FILE" or "FILE@START").
  --stage     for an event whose cameras could not be solved (one camera, say):
              what cannot be placed from cameras goes into a made-up layout, a
              display 3.2 m wide five metres ahead of the seat and the speaker
              to its left, and the scene says so in its notes. The cut-out is
              scaled so that the person's outline is --stage-person metres
              tall (1.7), with its lower edge --stage-lift metres above the
              floor (0; give the height of the table or lectern that hides
              the legs).
  --place     for a room that has no cameras file (a room trained from another
              camera solve, say): a file that gives, in the room's own
              coordinates, what the cameras file would have given:
                {"frame":   {"up": [x, y, z], "metres_per_unit": 0.15, "note": "..."},
                 "seats":   [{"id": "s1", "label": "...", "eye": [x, y, z],
                              "look_at": [x, y, z], "note": "..."}],
                 "display": {"corners": [[top left], [top right], [bottom right],
                                         [bottom left]], "frame_width": 0.3, "clear": 1.5,
                             "note": "..."},
                 "speaker": {"foot": [x, y, z], "person": 11.3, "lift": 0, "note": "..."}}
              Every part is optional. "foot" is the point of the floor the
              speaker stands on; "person" is how long the person's outline is
              from top to bottom as the camera saw it, in room units, and
              "lift" how far above the floor that outline ends (or give
              "height", the height of the whole picture, whose bottom centre
              is then put at "foot"). When the camera that filmed the cut-out
              is known, give it instead of "person": "camera": {"position",
              "rotation" (rows; room to camera, x right, y down), "focal"
              (pixels), "size", "centre"}; the cut-out is then as large as that
              camera saw it, at the distance of "foot". If "files" in it names
              the camera's recordings, a cut-out from another file goes by
              "person" instead; it can have its own "note". "frame_width" is the
              dark frame round the display's picture and "clear" how far in
              front of it and behind it the room is emptied. The notes go into
              the scene, so that it says how each thing was placed. Not to be
              mixed with --stage. With --cameras it may only choose the "seats"
              (instead of one at each tripod) and give the display's
              "frame_width" and "clear": the rest is for the cameras to say.
              A "note" beside the other keys is passed on to the page.

The scene runs from the start of the first cut-out to the end of the last
(else as long as the speech), or from --start to --end. Sound is converted to
AAC (ffmpeg), and only the part within the scene's time is kept, because long
WAV files are too big to send to a headset. Nothing else is changed: video and
slide images are copied.

Needs numpy; ffmpeg for sound.
"""
import argparse
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import wave

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def say(text):
    print(text)
    sys.stdout.flush()


# --- geometry ------------------------------------------------------------------

def view_focal(view, width):
    """Focal length in pixels for a picture `width` pixels wide (the solve may have used another size)."""
    return width / 2.0 / math.tan(math.radians(view["hfov_deg"]) / 2.0)


def sight_line(view, pixel, size):
    """Unit direction, in room coordinates, of the sight line through a pixel of a camera view.

    The lens model is evcam.py's: pixel = f (1 + k r^2) (x/z, y/z) + centre of the picture.
    Pixel (0, 0) is the centre of the first pixel."""
    w, h = size
    f = view_focal(view, w)
    d = np.array([(pixel[0] - (w - 1) / 2.0) / f, (pixel[1] - (h - 1) / 2.0) / f])
    n = d.copy()
    k = float(view.get("k1") or 0.0)
    for _ in range(12):                              # take the lens distortion out
        n = d / (1.0 + k * float(n @ n))
    cam = np.array([n[0], n[1], 1.0])
    out = np.array(view["R_room_to_camera"]).T @ cam
    return out / np.linalg.norm(out)


def meet(origins, directions):
    """The point nearest to a set of lines (least squares), and its distance from each line."""
    a, b = np.zeros((3, 3)), np.zeros(3)
    for o, d in zip(origins, directions):
        m = np.eye(3) - np.outer(d, d)
        a += m
        b += m @ np.asarray(o, float)
    x = np.linalg.solve(a, b)
    miss = [float(np.linalg.norm((np.eye(3) - np.outer(d, d)) @ (x - np.asarray(o, float)))) for o, d in zip(origins, directions)]
    return x, miss


def placed_views(cameras):
    """Every placed view of the camera file, with its recording's id and whether it stood on a tripod."""
    out = []
    for r in cameras.get("recordings", []):
        for v in r.get("views", []):
            if v.get("placed"):
                out.append(dict(v, rec=r["id"], tripod=bool(r.get("tripod")), rec_files=[os.path.basename(f) for f in r.get("files", [])]))
    return out


def same_file(a, b):
    """Two names of one recording file: compared without folder and extension (a viewing copy matches its original)."""
    stem = lambda p: os.path.splitext(os.path.basename(p))[0].lower()
    return stem(a) == stem(b)


def overlap(a0, a1, b0, b1):
    return min(a1, b1) - max(a0, b0)


def add_event_times(cameras, timeline):
    """Give each camera view its span in event time (t0_event, t1_event) from the sync file, where it has none.

    Returns how many views still have none."""
    stem = lambda p: os.path.splitext(os.path.basename(p))[0].lower()
    clock = {}
    for f in timeline.get("cameras", []):
        c = f.get("in_recording") or f.get("sync") or {}
        if "rate" in c and "offset" in c and c.get("ok", True):
            clock[stem(f["file"])] = (c["rate"], c["offset"])
    without = 0
    for r in cameras.get("recordings", []):
        for v in r.get("views", []):
            c = clock.get(stem(v["file"]))
            if "t0_event" not in v and c:
                v["t0_event"], v["t1_event"] = c[0] * v["t0"] + c[1], c[0] * v["t1"] + c[1]
            without += "t0_event" not in v
    return without


# --- the parts of a scene ---------------------------------------------------------

def make_seats(cameras, look_at):
    """One seat where each tripod stood (and one per placed hand-held view if there is no tripod)."""
    seats = []
    for r in cameras.get("recordings", []):
        views = [v for v in r.get("views", []) if v.get("placed")]
        if not views or not r.get("tripod"):
            continue
        pos = np.array(views[0]["position"], float)
        weight = np.array([max(1e-3, v["t1"] - v["t0"]) for v in views])
        way = (np.array([v["direction"] for v in views]) * weight[:, None]).sum(0)
        seat = {"id": "seat%d" % (len(seats) + 1), "label": "Camera position %d" % (len(seats) + 1),
                "eye": np.round(pos, 4).tolist(), "note": "where a camera stood (%s)" % r["id"]}
        if look_at is not None:
            seat["look_at"] = np.round(look_at, 4).tolist()
        else:
            seat["facing"] = np.round([way[0], way[1], 0.0], 4).tolist()
        seats.append(seat)
    return seats


def display_corners(slides, cameras, notes):
    """The display's four corners in room coordinates, or None. Also returns a report of how well the lines met."""
    views = [v for v in placed_views(cameras) if v["tripod"]]
    lines = [[] for _ in range(4)]                 # per corner: (station, origin, direction)
    used = []
    for rec in slides.get("recordings", []):
        if rec.get("kind") == "screen":
            continue
        clock = rec.get("clock") or {}
        rate, offset = clock.get("rate", 1.0), clock.get("offset", 0.0)
        on_event = rec.get("time") == "event"
        for st in rec.get("corner_stretches", []):
            how = set(st.get("how", ""))
            if not how & set("fsqr") or "c" in how:
                continue                               # corners not measured, or cut by the edge of the picture
            # A single measurement has no length: give it a little, so that it can fall inside a view.
            pad = 0.0 if st["end"] > st["start"] else 0.1
            a0, a1 = st["start"] - pad, st["end"] + pad
            best, best_ov = None, 0.0
            for v in views:
                if not any(same_file(f, g) for f in rec["files"] for g in v["rec_files"] + [v["file"]]):
                    continue
                if on_event and "t0_event" in v:
                    ov = overlap(a0, a1, v["t0_event"], v["t1_event"])
                else:
                    s0, s1 = ((a0 - offset) / rate, (a1 - offset) / rate) if on_event else (a0, a1)
                    ov = overlap(s0, s1, v["t0"], v["t1"])
                if ov > best_ov:
                    best, best_ov = v, ov
            if best is None or best_ov < 0.5 * (a1 - a0):     # the camera must have stood still in that view
                continue
            for c in range(4):
                lines[c].append((best["station"], np.array(best["position"], float), sight_line(best, st["quad"][c], rec["size"])))
            used.append((best["station"], best["id"]))
    stations = sorted(set(s for s, _ in used))
    if len(stations) < 2:
        notes.append("display: its corners were seen from %d solved tripod position(s); two are needed to place it. Left out."
                     % len(stations))
        return None, None
    corners, worst = [], 0.0
    for c in range(4):
        x, miss = meet([l[1] for l in lines[c]], [l[2] for l in lines[c]])
        keep = [l for l, m in zip(lines[c], miss) if m <= max(3 * float(np.median(miss)), 1e-6)]
        if len(set(l[0] for l in keep)) >= 2 and len(keep) < len(lines[c]):
            x, miss = meet([l[1] for l in keep], [l[2] for l in keep])
        corners.append(x)
        worst = max(worst, float(np.median(miss)))
    corners = np.array(corners)
    width = (np.linalg.norm(corners[1] - corners[0]) + np.linalg.norm(corners[2] - corners[3])) / 2
    height = (np.linalg.norm(corners[3] - corners[0]) + np.linalg.norm(corners[2] - corners[1])) / 2
    normal = np.cross(corners[1] - corners[0], corners[3] - corners[0])
    flat = abs(float((corners[2] - corners[0]) @ normal / (np.linalg.norm(normal) + 1e-12)))
    report = {"views_used": len(used), "tripod_positions": len(stations), "sight_lines_miss_by": round(worst, 4),
              "width": round(float(width), 4), "height": round(float(height), 4), "aspect": round(float(width / height), 4),
              "out_of_flat": round(flat, 4)}
    return corners, report


def slide_list(slides, out, notes):
    """Copy the slide images and return the viewer's timeline."""
    os.makedirs(os.path.join(out, "slides"), exist_ok=True)
    tl, copied, last, unseen, missing = [], {}, None, 0.0, []
    for e in slides.get("timeline", []):
        if e["kind"] == "unseen":
            unseen += e["end"] - e["start"]
            continue                                   # nobody saw the display: the slide before stays up
        if e["kind"] == "brief" and not e.get("image_path"):
            continue                                   # a flicker between two slides, with no picture of it
        src = e.get("image_path")
        image = None
        if e["kind"] != "blank" and src and os.path.exists(src):
            if src not in copied:
                name = "%03d%s" % (len(copied) + 1, os.path.splitext(src)[1].lower())
                shutil.copyfile(src, os.path.join(out, "slides", name))
                copied[src] = "slides/" + name
            image = copied[src]
        elif e["kind"] != "blank":
            missing.append(e["start"])
        if image != last or not tl:
            tl.append({"t": round(e["start"], 3), "image": image})
            last = image
    if missing:
        notes.append("slides: %d entries have no picture, and the display is dark for them: at %s s%s" % (
            len(missing), ", ".join("%.1f" % t for t in missing[:5]), " ..." if len(missing) > 5 else ""))
    if unseen > 0:
        notes.append("slides: for %.0f s no camera saw the display; the slide seen before stays up there." % unseen)
    return tl, len(copied)


def face_distance(faces, view, start, end):
    """How far in front of a camera the speaker stood from start to end (event time), from the face's place in the room."""
    at = np.array([r[1:4] for r in faces.get("rows", []) if start <= r[0] <= end], float).reshape(-1, 3)
    if len(at) < 3:
        return None
    deep = (at - np.array(view["position"], float)) @ np.array(view["R_room_to_camera"], float)[2]
    return float(np.median(deep)), float(np.percentile(deep, 5)), float(np.percentile(deep, 95)), len(at)


def person_path(layer, view, fps, start, rate, distance, faces=None):
    """Where the person is in the camera's picture over time: [{"t", "x": pixel column, "distance"}], about two a second.

    The cut-out's window can be much wider than the person, and the viewer turns the picture towards each seat: it has
    to turn about the person, not about the window's middle. With the face's place in the room the distance follows too.
    """
    end = start + rate * layer["frames"] / fps
    width = layer["source_size"][0]
    rows = np.array([r[:4] for r in (faces or {}).get("rows", []) if start - 1 <= r[0] <= end + 1], float).reshape(-1, 4)
    if len(rows) >= 3:
        cam = (rows[:, 1:4] - np.array(view["position"], float)) @ np.array(view["R_room_to_camera"], float).T
        t, deep = rows[:, 0], cam[:, 2]
        x = view_focal(view, width) * cam[:, 0] / deep + (width - 1) / 2.0
    else:
        box, step, found = layer.get("box") or [], max(1, int(round(fps / 2))), []
        for k in range(0, len(box), step):
            mids = [(b[0] + b[2]) / 2 * width for b in box[k:k + step] if b]
            if mids:
                found.append((start + rate * (k + len(box[k:k + step]) / 2.0) / fps, float(np.median(mids))))
        if not found:
            return []
        t, x = np.array(found).T
        deep = np.full(len(t), float(distance))

    def calm(v):
        """Without single bad measurements (median of three) and without jitter (mean of three)."""
        p = np.pad(v, 1, mode="edge")
        p = np.pad(np.median([p[:-2], p[1:-1], p[2:]], axis=0), 1, mode="edge")
        return (p[:-2] + p[1:-1] + p[2:]) / 3

    x, deep = np.clip(calm(x), layer["crop"][0], layer["crop"][0] + layer["crop"][2]), calm(deep)
    return [{"t": round(float(a), 2), "x": round(float(b), 1), "distance": round(float(c), 3)} for a, b, c in zip(t, x, deep)]


def place_layer(layer, cameras, distance, floor, notes, faces=None):
    """The `view` of a cut-out layer: the camera that filmed it, the crop window, and how far away the person stood."""
    fps = layer["fps"]
    if isinstance(fps, str):
        num, _, den = fps.partition("/")
        fps = float(num) / float(den or 1)
    t_a, t_b = layer["t_cam0"], layer["t_cam0"] + layer["frames"] / fps
    e_a, e_b = layer["t0"], layer["t0"] + layer.get("rate", 1.0) * layer["frames"] / fps
    on_event = layer.get("time", "event") == "event"
    best, best_ov = None, 0.0
    for v in placed_views(cameras):
        if on_event and "t0_event" in v and any(same_file(layer["source"], g) for g in v["rec_files"] + [v["file"]]):
            ov = overlap(e_a, e_b, v["t0_event"], v["t1_event"])      # event time: right across a recording's files
        elif same_file(layer["source"], v["file"]):
            ov = overlap(t_a, t_b, v["t0"], v["t1"])                  # the file's own time
        else:
            continue
        if ov > best_ov:
            best, best_ov = v, ov
    if best is None:
        notes.append("layer: no solved camera view covers the cut-out's time; it cannot be stood in the room. Left out.")
        return None
    share = best_ov / max(1e-9, t_b - t_a)
    w, h = layer["source_size"]
    crop = layer["crop"]
    how, follow = "given", None
    if distance is None and faces:
        found = face_distance(faces, best, e_a, e_b)
        if found:
            distance = found[0]
            how = "measured at the face by two cameras, %d times; between %.2f and %.2f, and the cut-out follows" % (found[3], found[1], found[2])
            follow = faces
    if distance is None:
        # where the feet meet the floor: the bottom of the person's outline, when it is clear of the picture's edge
        lows = [b for b, s in zip(layer.get("box", []), layer.get("state", [])) if b and s == 1 and b[3] < 0.97]
        if lows:
            lows = np.array(lows)
            px = [float(np.median((lows[:, 0] + lows[:, 2]) / 2) * w), float(np.median(lows[:, 3]) * h)]
            d = sight_line(best, px, (w, h))
            c = np.array(best["position"], float)
            if d[2] < -1e-3:
                hit = c + d * ((floor - c[2]) / d[2])
                distance = float((hit - c) @ np.array(best["R_room_to_camera"])[2])
                how = "where the feet meet the floor"
    if distance is None or not distance > 0:
        notes.append("layer: the feet are not in the picture and no --layer-distance was given; it cannot be stood in the room. Left out.")
        return None
    view = {"position": best["position"], "rotation": best["R_room_to_camera"], "focal": round(view_focal(best, w), 3),
            "size": [w, h], "centre": [(w - 1) / 2.0, (h - 1) / 2.0], "crop": crop, "distance": round(distance, 4)}
    path = person_path(layer, best, fps, e_a if on_event else t_a, layer.get("rate", 1.0), distance, follow)
    if path:
        view["path"] = path
    text = "stood %.2f room units from the camera (%s)" % (distance, how)
    if share < 0.98:
        text += "; the camera held this view for %.0f%% of the cut-out's time, so the place is wrong for the rest" % (100 * share)
        notes.append("layer: " + text)
    return view, text


def to_aac(src, dst, start=None, end=None, mono=False):
    """A sound file as AAC in M4A; only the seconds from start to end of it when given.

    mono: mix the channels into one (for a sound that is given a place in the room)."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg is needed to convert sound")
    cut = []
    if start:
        cut += ["-ss", "%.6f" % start]
    if end is not None:
        cut += ["-t", "%.6f" % (end - (start or 0.0))]
    if mono:
        cut += ["-ac", "1"]
    cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-i", src] + cut + ["-vn", "-c:a", "aac", "-b:a", "128k",
                                                                                 "-movflags", "+faststart", dst]
    if subprocess.run(cmd).returncode != 0:
        raise RuntimeError("ffmpeg failed on %s" % src)


def sound_span(path):
    """Length of a sound file in seconds (ffprobe), or None."""
    probe = shutil.which("ffprobe")
    if not probe:
        return None
    r = subprocess.run([probe, "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path],
                       stdout=subprocess.PIPE, universal_newlines=True)
    try:
        return float(r.stdout.strip())
    except ValueError:
        return None


# --- a made-up layout, for when the room was not rebuilt -------------------------------

STAGE = {"seats": [("middle", "Middle", (0.0, 0.0, 1.2)), ("back", "Back, to the right", (1.2, -3.0, 1.25))],
         "display_centre": (0.5, 5.0, 1.9), "display_width": 3.2, "speaker": (-2.1, 4.6, 0.0)}
STAGE_NOTE = "placed in a made-up layout: the room was not rebuilt"


def image_size(path):
    """Width and height of a PNG or JPEG picture, read from the start of the file; None if it cannot be told."""
    try:
        with open(path, "rb") as f:
            head = f.read(24)
            if head[:8] == b"\x89PNG\r\n\x1a\n":
                return struct.unpack(">II", head[16:24])
            if head[:2] != b"\xff\xd8":
                return None
            f.seek(2)
            while True:
                mark = f.read(4)
                if len(mark) < 4 or mark[0] != 0xFF:
                    return None
                size = struct.unpack(">H", mark[2:4])[0]
                if 0xC0 <= mark[1] <= 0xCF and mark[1] not in (0xC4, 0xC8, 0xCC):
                    h, w = struct.unpack(">HH", f.read(5)[1:5])
                    return w, h
                f.seek(size - 2, 1)
    except (OSError, struct.error):
        return None


def stage_display(aspect):
    """Corners of the made-up display: top left, top right, bottom right, bottom left."""
    cx, cy, cz = STAGE["display_centre"]
    w = STAGE["display_width"]
    h = w / aspect
    return np.array([[cx - w / 2, cy, cz + h / 2], [cx + w / 2, cy, cz + h / 2], [cx + w / 2, cy, cz - h / 2], [cx - w / 2, cy, cz - h / 2]])


def outline_fit(layer, person):
    """How tall a cut-out's picture is, and how much of it lies below the person's outline, when the outline,
    as far as the camera saw it, is `person` long from top to bottom (the answer is in the same unit)."""
    w, h = layer["source_size"]
    crop = layer["crop"]
    boxes = np.array([b for b, s in zip(layer.get("box", []), layer.get("state", [])) if b and s == 1], float)
    if len(boxes):
        top, bottom = float(np.median(boxes[:, 1]) * h), float(np.median(boxes[:, 3]) * h)
        scale = person / max(1.0, bottom - top)               # length of a pixel of the recording
        below = (crop[1] + crop[3] - bottom) * scale          # picture below the outline's lowest point
    else:
        scale, below = person / max(1.0, 0.8 * crop[3]), 0.0
    return crop[3] * scale, below


def stage_layer(layer, person, lift, number):
    """Where a cut-out stands in the made-up layout: the bottom centre of its picture, and the picture's height.

    person: metres from the top to the bottom of the person's outline, as far as the camera saw it.
    lift: how far above the floor the bottom of that outline is (0 when the feet are seen)."""
    height, below = outline_fit(layer, person)
    x, y, z = STAGE["speaker"]
    return [round(x - 1.2 * number, 4), y, round(z + lift - below, 4)], round(height, 4)


# --- putting it together -------------------------------------------------------

def build(args):
    out = args.out
    os.makedirs(out, exist_ok=True)
    notes = []
    load = lambda p: json.load(open(p, encoding="utf-8"))
    cameras = load(args.cameras) if args.cameras else None
    place = load(args.place) if args.place else None
    if place is not None and args.stage:
        raise ValueError("--place gives the room's own frame; it cannot be mixed with --stage")
    if place is not None and cameras:
        # the cameras file says where everything is; the placement file may only choose the seats and dress the display
        extra = sorted(set(place) - {"seats", "display", "note"}) + sorted(set(place.get("display") or {}) - {"frame_width", "clear", "note"})
        if extra:
            raise ValueError("--place with --cameras may give seats, and the display's frame_width and clear; not: %s" % ", ".join(extra))
    scene = {"k3d_scene": 1, "title": args.title, "note": args.note or "",
             "frame": {"up": [0, 0, 1], "metres_per_unit": 1}, "seats": []}
    if place is not None and not cameras:
        frame = place.get("frame") or {}
        scene["frame"] = {"up": [float(v) for v in frame.get("up", [0, 0, 1])],
                          "metres_per_unit": float(frame.get("metres_per_unit", 1))}
        if frame.get("note"):
            notes.append("room: " + frame["note"])
    if cameras and not cameras.get("scale_note"):
        notes.append("room: the camera solve has no scale set, so sizes and distances are in its own units, not metres.")
    elif cameras:
        notes.append("room: its scale: " + cameras["scale_note"])
    if (place or {}).get("note"):
        notes.append("room: " + str(place["note"]))
    if cameras:
        without = add_event_times(cameras, load(args.timeline) if args.timeline else {})
        if without:
            notes.append("cameras: %d camera views have no event time (give --timeline); they are matched to the cut-out "
                         "and the slides by their files' own times, which is only right within one file." % without)

    if args.room:
        import splatpack
        n, total, has_seen = splatpack.pack(args.room, os.path.join(out, "room.splat"), os.path.join(out, "room.seen"),
                                            args.max_splats, None, 0.0, args.support, args.room_cut)
        if args.room_cut:
            notes.append("room: what was rebuilt at %s was left out of the scene." % " and at ".join(c.replace(" ", "") for c in args.room_cut))
        scene["room"] = {"compact": "room.splat"}
        if has_seen:
            scene["room"]["compact_seen"] = "room.seen"
        else:
            notes.append("room: no per-splat camera count; the viewer cannot fade what was hardly seen.")
        if cameras:
            scene["room"]["camera_positions"] = len(set(v["station"] for v in placed_views(cameras)))
        say("room: %d of %d splats packed" % (n, total))
    else:
        notes.append("room: no splat model given; only the layers and the display are shown.")

    corners = None
    if args.slides:
        slides = load(args.slides)
        tl, pictures = slide_list(slides, out, notes)
        report = None
        note = "It stands where the display was: each corner is where the sight lines from the camera positions meet."
        solved = (cameras or {}).get("display") or {}
        if len(solved.get("corners") or []) == 4:
            corners = np.array(solved["corners"], float)
            report = {"solved": True, "width": solved.get("width"), "height": solved.get("height")}
            if not (report["width"] and report["height"]):
                report["width"] = round(float(np.linalg.norm(corners[1] - corners[0])), 4)
                report["height"] = round(float(np.linalg.norm(corners[3] - corners[0])), 4)
            note = "It stands where the display was: its corners come from the same solve as the cameras."
        elif cameras:
            corners, report = display_corners(slides, cameras, notes)
        elif place is not None and place.get("display"):
            given = place["display"]
            corners = np.array(given["corners"], float)
            if corners.shape != (4, 3):
                raise ValueError("--place: display.corners must be four points of three numbers")
            report = dict(given.get("placement") or {}, given=True,
                          width=round(float(np.linalg.norm(corners[1] - corners[0]) + np.linalg.norm(corners[2] - corners[3])) / 2, 4),
                          height=round(float(np.linalg.norm(corners[3] - corners[0]) + np.linalg.norm(corners[2] - corners[1])) / 2, 4))
            note = given.get("note") or "Its corners were given in a placement file, not worked out by this tool."
        elif place is not None:
            notes.append("display: the placement file gives no corners for it. Left out.")
        elif not args.stage:
            notes.append("display: no cameras given, so it cannot be placed. Left out.")
        if corners is None and args.stage:
            sizes = [image_size(os.path.join(out, e["image"])) for e in tl if e["image"]]
            sizes = [s for s in sizes if s and s[1] > 0]
            corners = stage_display(sizes[0][0] / sizes[0][1] if sizes else 16.0 / 9.0)
            report = {"made_up": True, "width": STAGE["display_width"],
                      "height": round(float(corners[0][2] - corners[3][2]), 4)}
            note = "Its place and size are made up: the room was not rebuilt."
            notes.append("display: " + STAGE_NOTE + ".")
        if corners is not None:
            scene["displays"] = [{"id": "screen", "label": "Wall display", "corners": np.round(corners, 4).tolist(),
                                  "slides": tl, "clear": round(0.04 * report["height"], 4), "placement": report, "note": note}]
            for key in ("clear", "frame_width"):
                if key in ((place or {}).get("display") or {}):
                    scene["displays"][0][key] = float(place["display"][key])
            say("display: %s" % json.dumps(report))
        say("slides: %d changes, %d pictures" % (len(tl), pictures))

    if cameras and not (place or {}).get("seats"):
        scene["seats"] = make_seats(cameras, corners.mean(0) if corners is not None else None)
        if not scene["seats"] and not args.stage:
            notes.append("seats: no solved tripod position; the viewer will put one seat at the origin.")
    if not scene["seats"] and args.stage:
        look = corners.mean(0) if corners is not None else np.array(STAGE["display_centre"])
        scene["seats"] = [{"id": sid, "label": label, "eye": list(eye), "look_at": np.round(look, 4).tolist(),
                           "note": "a made-up seat: the room was not rebuilt"} for sid, label, eye in STAGE["seats"]]
    for i, given in enumerate((place or {}).get("seats") or []):
        seat = {"id": str(given.get("id") or "seat%d" % (i + 1)), "label": given.get("label") or "Seat %d" % (i + 1),
                "eye": [float(v) for v in given["eye"]]}
        if "look_at" in given or "facing" in given:
            key = "look_at" if "look_at" in given else "facing"
            seat[key] = [float(v) for v in given[key]]
        elif corners is not None:
            seat["look_at"] = np.round(corners.mean(0), 4).tolist()
        if given.get("note"):
            seat["note"] = given["note"]
        scene["seats"].append(seat)
    if place is not None and not scene["seats"]:
        notes.append("seats: the placement file gives none; the viewer will put one seat at the origin.")

    span = None
    stand = (place or {}).get("speaker")
    if args.layer and place is not None and not cameras and not stand:
        notes.append("layer: the placement file gives no place for the speaker, so a cut-out cannot be stood in the room. Left out.")
    elif args.layer and not cameras and not args.stage and place is None:
        notes.append("layer: no cameras given, so a cut-out cannot be stood in the room. Left out.")
    for path in (args.layer or []) if (cameras or args.stage or stand) else []:
        layer = load(path)
        mark = len(notes)
        placed = place_layer(layer, cameras, args.layer_distance, args.floor, notes, load(args.speaker_place) if args.speaker_place else None) if cameras else None
        if not placed and not args.stage and not stand:
            continue
        count = len(scene.get("layers", []))
        lid = "speaker" if count == 0 else "speaker%d" % (count + 1)
        folder = os.path.dirname(os.path.abspath(path))
        stem = os.path.splitext(os.path.basename(path))[0]
        # the packed copy (H.264, colour left, matte right) when there is one: headsets decode it in hardware
        packed = layer.get("packed")
        packed = os.path.join(folder, packed if isinstance(packed, str) and packed else stem + ".mp4")
        video = packed if os.path.exists(packed) else os.path.join(folder, layer.get("video") or stem + ".webm")
        words = []                                     # what else a visitor should know about this picture
        bright = layer.get("bright") or {}
        if args.bright and bright.get("file") and os.path.exists(os.path.join(folder, bright["file"])):
            video = os.path.join(folder, bright["file"])
            words.append("The picture is brightened%s; as recorded it is darker" % (
                " (dark parts up to %g times)" % bright["gain"] if bright.get("gain") else ""))
        elif args.bright:
            notes.append("layer %s: there is no brightened copy of this cut-out; it is shown as recorded." % lid)
        missing = [side for side, share in (layer.get("cut_off_share") or {}).items() if share > 0.5]
        if missing:
            words.append("The camera's picture ended at the speaker's %s, so what was beyond it is missing" % " and ".join(
                {"bottom": "legs", "top": "head"}.get(side, side + " side") for side in missing))
        name = lid + os.path.splitext(video)[1].lower()
        shutil.copyfile(video, os.path.join(out, name))
        fps = layer["fps"]
        if isinstance(fps, str):
            fps = float(fps.split("/")[0]) / float((fps.split("/") + ["1"])[1])
        entry = {"id": lid, "label": "Speaker", "video": name, "matte": "right" if name.endswith(".mp4") else "alpha",
                 "offset": layer["t0"], "rate": layer.get("rate", 1.0), "turn": "seat"}
        if placed:
            entry["view"], text = placed
        elif stand:
            up = np.array(scene["frame"]["up"], float)
            up /= np.linalg.norm(up)
            foot = np.array(stand["foot"], float)
            cam = stand.get("camera")
            if cam and cam.get("files") and not any(same_file(layer["source"], f) for f in cam["files"]):
                notes.append("layer %s: filmed by another camera than the one the placement file gives; placed by its height instead." % lid)
                cam = None
            if cam:                                    # as large as the camera that filmed it saw it
                distance = float((foot - np.array(cam["position"], float)) @ np.array(cam["rotation"], float)[2])
                if list(cam["size"]) != list(layer["source_size"]):
                    raise ValueError("--place: speaker.camera is for pictures of %s pixels, the cut-out is from %s" % (
                        cam["size"], layer["source_size"]))
                if not distance > 0:
                    raise ValueError("--place: speaker.foot is behind speaker.camera")
                entry["view"] = dict({k: cam[k] for k in ("position", "rotation", "focal", "size", "centre")},
                                     crop=layer["crop"], distance=round(distance, 4))
                height = layer["crop"][3] / cam["focal"] * distance
            elif "person" in stand:                      # the person's outline is that long; the picture is larger
                height, below = outline_fit(layer, float(stand["person"]))
                foot = foot + up * (float(stand.get("lift", 0.0)) - below)
            else:
                height = float(stand["height"])
            if count:                                  # a second cut-out stands beside the first, not inside it
                level = np.cross(up, [1.0, 0.0, 0.0])
                if np.linalg.norm(level) < 0.3:
                    level = np.cross(up, [0.0, 1.0, 0.0])
                foot = foot + level / np.linalg.norm(level) * count * height * 0.5
                notes.append("layer %s: the placement file has one place for a speaker; this cut-out is stood beside it." % lid)
            if "view" not in entry:
                entry["foot"], entry["height"] = np.round(foot, 4).tolist(), round(height, 4)
            text = (cam or stand).get("note") or "stands where the placement file says; the picture is %.2f room units tall" % height
        else:
            del notes[mark:]                           # why the cameras could not place it no longer matters
            entry["foot"], entry["height"] = stage_layer(layer, args.stage_person, args.stage_lift, count)
            text = "%s; the picture is %.2f m tall" % (STAGE_NOTE, entry["height"])
            notes.append("layer %s: %s." % (lid, STAGE_NOTE))
        if layer.get("time") == "file":
            notes.append("layer %s: its times are the recording's own, not event time (evpeople.py was given no sync file), "
                         "so it will not be in step with the slides and the sound." % lid)
        ends = (layer["t0"], layer["t0"] + layer.get("rate", 1.0) * layer["frames"] / fps)
        if (args.start is not None and ends[0] > args.start + 1) or (args.end is not None and ends[1] < args.end - 1):
            text = text.rstrip(". ") + ". The cut-out covers %s to %s of the event; at other times the speaker is heard but not shown" % (clock(ends[0]), clock(ends[1]))
        entry["note"] = text = ". ".join([text.rstrip(". ")] + words) + "." if words else text
        scene.setdefault("layers", []).append(entry)
        span = ends if span is None else (min(span[0], ends[0]), max(span[1], ends[1]))
        say("layer %s: %s, %s" % (lid, name, text))

    if span is None and args.speech:
        length = sound_span(args.speech)
        if length:
            span = (args.speech_start, args.speech_start + length)
    start = args.start if args.start is not None else (span[0] if span else None)
    end = args.end if args.end is not None else (span[1] if span else None)
    if start is not None or end is not None:
        scene["time"] = {k: round(v, 3) for k, v in (("start", start), ("end", end), ("open_at", args.open_at)) if v is not None}

    def sound(src, name, offset, mono=False):
        """Convert one sound file, keeping only what the scene's time span needs. Returns its event-time offset."""
        a = max(0.0, start - offset - 1.0) if start is not None else None
        b = end - offset + 1.0 if end is not None else None
        if b is not None and b <= (a or 0.0):
            notes.append("sound: %s has nothing within the scene's time. Left out." % os.path.basename(src))
            return None
        to_aac(src, os.path.join(out, name), a, b, mono)
        return round(offset + (a or 0.0), 6)

    stems = []
    if args.speech:
        offset = sound(args.speech, "speech.m4a", args.speech_start, mono=True)
        stem = {"id": "speech", "label": "Speech", "src": "speech.m4a", "offset": offset}
        if scene.get("layers"):
            stem["follow"] = "speaker"
        elif corners is not None:
            stem["pos"] = np.round(corners.mean(0), 4).tolist()
            stem["note"] = "placed at the display: the speaker's place is not known"
        else:
            stem["pos"] = None
        if offset is not None:
            stems.append(stem)
    for i, item in enumerate(args.sound or []):
        path, at = item, ""
        head, sep, tail = item.rpartition("@")
        try:
            if sep and float(tail) is not None:
                path, at = head, tail
        except ValueError:
            pass                                       # an "@" that belongs to the file's name
        name = "sound%d.m4a" % (i + 1)
        offset = sound(path, name, float(at or 0))
        if offset is not None:
            stems.append({"id": "sound%d" % (i + 1), "label": "Sound %d" % (i + 1), "src": name, "offset": offset, "pos": None})
    if stems:
        scene["audio"] = {"stems": stems}
    if args.captions:
        shutil.copyfile(args.captions, os.path.join(out, "captions.vtt"))
        scene["captions"] = {"src": "captions.vtt", "note": "made by speech recognition on this machine; it can be wrong"}
    scene["made_from"] = {k: os.path.abspath(v) for k, v in (("cameras", args.cameras), ("place", args.place), ("room", args.room),
                                                             ("slides", args.slides), ("speech", args.speech),
                                                             ("captions", args.captions)) if v}
    if args.layer:
        scene["made_from"]["layers"] = [os.path.abspath(p) for p in args.layer]
    scene["left_out"] = notes
    words = []
    if any(STAGE_NOTE in n for n in notes):
        words.append("The room was not rebuilt: what you see stands in a made-up layout.")
    if any(STAGE_NOTE not in n for n in notes):
        words.append("Not everything could be placed exactly: see \"What am I seeing?\".")
    scene["note"] = " ".join(([scene["note"]] if scene["note"] else []) + words)
    with open(os.path.join(out, "scene.json"), "w", encoding="utf-8") as f:
        json.dump(scene, f, indent=1)
    for n in notes:
        say("NOTE  " + n)
    say("wrote %s" % os.path.join(out, "scene.json"))
    return scene


# --- a check of the geometry on made-up numbers -------------------------------------

def clock(seconds):
    """Event time as people read it: 15:55, or 1:02:03."""
    s = int(round(seconds))
    return "%d:%02d:%02d" % (s // 3600, s // 60 % 60, s % 60) if s >= 3600 else "%d:%02d" % (s // 60, s % 60)


def selftest():
    """Made-up cameras looking at a made-up display and person; the scene must put both back. Returns True if so."""
    rng = np.random.default_rng(3)
    ok = True

    def check(name, good, detail=""):
        nonlocal ok
        print("%s  mkscene: %s%s" % ("PASS" if good else "FAIL", name, "  (%s)" % detail if detail else ""))
        ok = ok and bool(good)

    def camera(pos, target, hfov, width, height, k1=0.0):
        z = np.array(target, float) - pos
        z /= np.linalg.norm(z)
        x = np.cross(z, [0, 0, 1.0])
        x /= np.linalg.norm(x)
        y = np.cross(z, x)
        rot = np.stack([x, y, z])
        return {"position": list(pos), "R_room_to_camera": rot.tolist(), "direction": z.tolist(), "hfov_deg": hfov, "k1": k1,
                "f_px": width / 2 / math.tan(math.radians(hfov) / 2), "placed": True, "_size": (width, height)}

    def project(view, point):
        w, h = view["_size"]
        f = view["f_px"]
        c = np.array(view["R_room_to_camera"]) @ (np.array(point, float) - view["position"])
        n = c[:2] / c[2]
        return (f * (1 + view["k1"] * float(n @ n)) * n + [(w - 1) / 2, (h - 1) / 2]).tolist()

    display = np.array([[-1.0, 8.0, 2.6], [1.4, 8.0, 2.6], [1.4, 8.0, 1.25], [-1.0, 8.0, 1.25]])
    foot, tall = np.array([-2.2, 6.9, 0.0]), 1.75
    wide = camera(np.array([0.5, 0.4, 1.5]), [0.0, 8.0, 1.6], 62, 1920, 1080, k1=-0.04)
    close = camera(np.array([-2.5, 1.0, 1.4]), [-1.0, 8.0, 0.9], 40, 1920, 1080, k1=0.01)
    recs = []
    for i, (name, v) in enumerate((("wide", wide), ("close", close))):
        view = dict(v, id="%s_1" % name, file="/x/%s.MTS" % name, t0=100.0, t1=400.0, station="s%d" % i)
        view.pop("_size")
        recs.append({"id": name, "tripod": True, "files": ["/x/%s.MTS" % name], "views": [view]})
    cameras = {"scale_note": "made up", "recordings": recs}
    slides = {"timeline": [{"kind": "deck", "image": "p1.jpg", "image_path": None, "start": 0.0, "end": 50.0},
                           {"kind": "unseen", "image": None, "image_path": None, "start": 50.0, "end": 60.0},
                           {"kind": "blank", "image": None, "image_path": None, "start": 60.0, "end": 70.0}],
              "recordings": [{"kind": "camera", "files": ["/y/%s.mp4" % n], "size": [960, 540], "time": "event",
                              "clock": {"rate": 1.0, "offset": 1000.0},
                              "corner_stretches": [{"start": 1150.0, "end": 1300.0, "samples": 40, "how": "f",
                                                    "quad": [(np.array(project(v, c)) * 0.5 - 0.25
                                                              + rng.normal(0, 0.15, 2)).tolist() for c in display]}]}
                             for n, v in (("wide", wide), ("close", close))]}
    tmp = tempfile.mkdtemp(prefix="k3d-mkscene-")
    try:
        with open(os.path.join(tmp, "p1.jpg"), "wb") as f:
            f.write(b"not a real picture")
        slides["timeline"][0]["image_path"] = os.path.join(tmp, "p1.jpg")
        head = project(close, foot + [0, 0, tall])
        feet = project(close, foot)
        crop = [feet[0] - 260, head[1] - 60, 520, feet[1] - head[1] + 90]
        box = [(feet[0] - 90) / 1920, head[1] / 1080, (feet[0] + 90) / 1920, feet[1] / 1080]
        layer = {"video": "cut.webm", "source": "/x/close.MTS", "source_size": [1920, 1080], "crop": crop, "fps": "30000/1001",
                 "frames": 900, "t_cam0": 200.0, "t0": 1200.0, "rate": 1.0, "box": [box] * 900, "state": [1] * 900}
        sync = {"cameras": [{"file": "/x/%s.MTS" % n, "sync": {"rate": 1.0, "offset": 1000.0, "ok": True}} for n in ("wide", "close")]}
        for name, doc in (("cameras.json", cameras), ("slides.json", slides), ("cut.json", layer), ("sync.json", sync)):
            with open(os.path.join(tmp, name), "w") as f:
                json.dump(doc, f)
        with open(os.path.join(tmp, "cut.webm"), "wb") as f:
            f.write(b"not a real video")
        args = parser().parse_args(["-o", os.path.join(tmp, "scene"), "--title", "made up", "--cameras", os.path.join(tmp, "cameras.json"),
                                    "--timeline", os.path.join(tmp, "sync.json"),
                                    "--slides", os.path.join(tmp, "slides.json"), "--layer", os.path.join(tmp, "cut.json")])
        scene = build(args)
        check("every camera view is given its event time from the sync file",
              not any("no event time" in n for n in scene["left_out"]), "; ".join(scene["left_out"]))
        got = np.array(scene["displays"][0]["corners"]) if scene.get("displays") else np.full((4, 3), 99.0)
        err = float(np.abs(got - display).max())
        check("the display is put back from two cameras' pixels", err < 0.03, "corners within %.3f m" % err)
        tl = scene["displays"][0]["slides"] if scene.get("displays") else []
        check("the slide list keeps the slide up while nobody saw the display, then goes dark",
              [e["image"] for e in tl] == ["slides/001.jpg", None] and [e["t"] for e in tl] == [0.0, 60.0], str(tl))
        view = scene["layers"][0]["view"] if scene.get("layers") else None
        if view:
            r = np.array(view["rotation"])
            cx = (view["crop"][0] + view["crop"][2] / 2 - view["centre"][0]) / view["focal"] * view["distance"]
            cy = (view["crop"][1] + view["crop"][3] - view["centre"][1]) / view["focal"] * view["distance"]
            stand = np.array(view["position"]) + r.T @ [cx, cy, view["distance"]]
            height = view["crop"][3] / view["focal"] * view["distance"]
            want = tall * (crop[3] / (feet[1] - head[1]))
            off = float(np.linalg.norm((stand - foot)[:2]))
            check("the cut-out stands where the feet met the floor", off < 0.12 and abs(height - want) < 0.06,
                  "%.3f m from the spot, picture %.2f m tall (expected %.2f)" % (off, height, want))
            check("the cut-out's clock is passed on", scene["layers"][0]["offset"] == 1200.0 and abs(scene["time"]["end"] - 1230.03) < 0.01)
        else:
            check("the cut-out stands where the feet met the floor", False, "no layer in the scene")
        seats = scene.get("seats", [])
        check("one seat where each tripod stood, looking at the display",
              len(seats) == 2 and np.allclose(seats[0]["eye"], wide["position"], atol=1e-3) and "look_at" in seats[0])

        # The same with the solve's own display, seats of our choice, and the speaker's distance from the face's place
        mid = np.array(foot, float) + [0, 0, 1.5]
        for name, doc in (("solved.json", dict(cameras, display={"corners": np.asarray(display, float).tolist()}, scale_note="made up")),
                          ("choice.json", {"note": "a word about it", "seats": [{"id": "mine", "eye": [1, 2, 1.2]}], "display": {"frame_width": 0.04, "clear": 0.3}}),
                          ("bad.json", {"seats": [], "speaker": {"foot": [0, 0, 0]}}),
                          ("face.json", {"rows": [[1200.0 + k, mid[0], mid[1], mid[2], 0.01] for k in range(-5, 30)]}),
                          ("cut2.json", dict(layer, box=[box[:3] + [1.0]] * 900))):       # the feet are not in this picture
            with open(os.path.join(tmp, name), "w") as f:
                json.dump(doc, f)
        words = ["-o", os.path.join(tmp, "scene2"), "--title", "made up", "--cameras", os.path.join(tmp, "solved.json"),
                 "--timeline", os.path.join(tmp, "sync.json"), "--slides", os.path.join(tmp, "slides.json"),
                 "--layer", os.path.join(tmp, "cut2.json"), "--speaker-place", os.path.join(tmp, "face.json"), "--place"]
        two = build(parser().parse_args(words + [os.path.join(tmp, "choice.json")]))
        try:
            build(parser().parse_args(words + [os.path.join(tmp, "bad.json")]))
            refused = False
        except ValueError:
            refused = True
        d, v2 = two["displays"][0], (two.get("layers") or [{}])[0].get("view") or {}
        true = float((mid - np.array(close["position"])) @ np.array(close["R_room_to_camera"])[2])
        check("--cameras with chosen seats, the solve's own display, and the distance from the face when the feet are out of the picture",
              [q["id"] for q in two["seats"]] == ["mine"] and np.allclose(d["corners"], display, atol=1e-3) and d["frame_width"] == 0.04
              and d["clear"] == 0.3 and abs(v2.get("distance", 0) - true) < 1e-3 and refused
              and not any("Left out" in n for n in two["left_out"]) and "room: a word about it" in two["left_out"],
              "seats %s; speaker %.3f m from the camera (true %.3f); a speaker's place in --place refused: %s" % (
                  [q["id"] for q in two["seats"]], v2.get("distance", 0), true, refused))

        # Sound: the converted file must start at the same moment as the one it was made from.
        rate = 48000
        t = np.arange(3 * rate) / rate
        burst = np.convolve(rng.normal(0, 0.25, t.size), np.ones(8) / 8, "same") * ((t >= 1.0) & (t < 1.6))
        with wave.open(os.path.join(tmp, "burst.wav"), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(rate)
            w.writeframes((np.clip(burst, -1, 1) * 32767).astype("<i2").tobytes())

        def shift(path):
            """By how many samples the sound of a converted file comes later than in burst.wav, and its length."""
            back = subprocess.run([shutil.which("ffmpeg"), "-hide_banner", "-loglevel", "error", "-i", path,
                                   "-f", "s16le", "-ac", "1", "-ar", str(rate), "-"], stdout=subprocess.PIPE).stdout
            got = np.frombuffer(back, "<i2").astype(float)
            size = 1 << 19
            cross = np.fft.irfft(np.fft.rfft(got, size) * np.conj(np.fft.rfft(burst, size)), size)
            lag = int(np.argmax(cross))
            return (lag - size if lag > size // 2 else lag), got.size

        to_aac(os.path.join(tmp, "burst.wav"), os.path.join(tmp, "burst.m4a"))
        lag, length = shift(os.path.join(tmp, "burst.m4a"))
        check("sound converted to AAC is not shifted in time", length > rate and abs(lag) <= 48,
              "shift %.2f ms, %d of %d samples back" % (1000.0 * lag / rate, length, t.size))

        # No solved cameras: with --stage everything goes into the made-up layout, and the scene says so.
        args = parser().parse_args(["-o", os.path.join(tmp, "stage"), "--title", "made up", "--stage",
                                    "--slides", os.path.join(tmp, "slides.json"), "--layer", os.path.join(tmp, "cut.json"),
                                    "--speech", os.path.join(tmp, "burst.wav"), "--speech-start", "1198.0"])
        scene = build(args)
        lay = (scene.get("layers") or [{}])[0]
        outline = feet[1] - head[1]
        want_h, want_z = 1.7 * crop[3] / outline, -1.7 * 30 / outline       # the crop ends 30 pixels below the feet
        c = np.array((scene.get("displays") or [{}])[0].get("corners", np.zeros((4, 3))))
        shape = (c[1][0] - c[0][0]) / max(1e-9, c[0][2] - c[3][2])
        check("without cameras, --stage puts display, speaker and seats in a made-up layout and says so",
              len(scene["seats"]) == 2 and abs(lay.get("height", 0) - want_h) < 0.01
              and abs(lay.get("foot", [0, 0, 9])[2] - want_z) < 0.01 and abs(shape - 16 / 9) < 0.01
              and "made-up" in lay.get("note", "") and sum("made-up" in n for n in scene["left_out"]) >= 2,
              "picture %.2f m tall (expected %.2f), its lower edge %.3f m from the floor (expected %.3f), display %.2f : 1" % (
                  lay.get("height", 0), want_h, lay.get("foot", [0, 0, 9])[2], want_z, shape))
        # the packed copy, when the cut-out's file names one, is the video that is used
        with open(os.path.join(tmp, "cut-packed.mp4"), "wb") as f:
            f.write(b"not a real video either")
        with open(os.path.join(tmp, "cut2.json"), "w") as f:
            json.dump(dict(layer, packed="cut-packed.mp4", bright={"file": "cut-bright.mp4", "gain": 5.0},
                           cut_off_share={"left": 0.0, "bottom": 0.99}), f)
        with open(os.path.join(tmp, "cut-bright.mp4"), "wb") as f:
            f.write(b"a third one, brightened")
        args = parser().parse_args(["-o", os.path.join(tmp, "stage2"), "--title", "made up", "--stage", "--layer", os.path.join(tmp, "cut2.json")])
        lay2 = (build(args).get("layers") or [{}])[0]
        args.bright = True
        lay3 = (build(args).get("layers") or [{}])[0]
        with open(os.path.join(tmp, "stage2", "speaker.mp4"), "rb") as f:
            used = f.read()
        check("--bright: the brightened copy is used and the note says so; missing legs are named either way",
              used == b"a third one, brightened" and "brightened (dark parts up to 5 times)" in lay3["note"]
              and "brightened" not in lay2["note"] and all("speaker's legs" in q["note"] for q in (lay2, lay3)), lay3["note"][-170:])
        check("the cut-out's packed copy is used when there is one", lay2.get("video") == "speaker.mp4" and lay2.get("matte") == "right"
              and lay.get("video") == "speaker.webm" and lay.get("matte") == "alpha",
              "with: %s (%s); without: %s (%s)" % (lay2.get("video"), lay2.get("matte"), lay.get("video"), lay.get("matte")))
        stem = ((scene.get("audio") or {}).get("stems") or [{}])[0]
        lag, length = shift(os.path.join(tmp, "stage", "speech.m4a"))
        check("sound is cut to the scene's time, and its start time moved to match",
              stem.get("offset") == 1199.0 and abs(lag + rate) <= 48 and length < 2.1 * rate,
              "starts at %s (expected 1199.0), sound %.2f ms off, %.2f s kept of 3" % (
                  stem.get("offset"), 1000.0 * (lag + rate) / rate, length / rate))

        # A room without a cameras file: frame, seat, display and speaker come from a placement file.
        given = {"frame": {"up": [0, -1, 0], "metres_per_unit": 0.15, "note": "the length of a unit is a guess"},
                 "seats": [{"id": "a", "label": "Camera place", "eye": [1, -2, 3], "note": "where a camera stood"}],
                 "display": {"corners": [[0, -4, 10], [3.2, -4, 10], [3.2, -2.2, 10], [0, -2.2, 10]], "note": "found in two pictures"},
                 "speaker": {"foot": [-1, 0, 9], "height": 11.0, "note": "marked by hand"}}
        with open(os.path.join(tmp, "place.json"), "w") as f:
            json.dump(given, f)
        common = ["--title", "made up", "--place", os.path.join(tmp, "place.json"), "--slides", os.path.join(tmp, "slides.json"),
                  "--layer", os.path.join(tmp, "cut.json")]
        scene = build(parser().parse_args(["-o", os.path.join(tmp, "placed")] + common))
        given["speaker"] = {"foot": foot.tolist(), "camera": {
            "position": close["position"], "rotation": close["R_room_to_camera"], "focal": close["f_px"],
            "size": [1920, 1080], "centre": [959.5, 539.5]}}
        given["display"].update(frame_width=0.3, clear=1.5)
        with open(os.path.join(tmp, "place2.json"), "w") as f:
            json.dump(given, f)
        seen = build(parser().parse_args(["-o", os.path.join(tmp, "placed3")] + common + ["--place", os.path.join(tmp, "place2.json")]))
        v = (seen.get("layers") or [{}])[0].get("view")
        d = (seen.get("displays") or [{}])[0]
        if v:
            r = np.array(v["rotation"])
            at = [((crop[0] + crop[2] / 2) - v["centre"][0]) / v["focal"] * v["distance"],
                  ((crop[1] + crop[3]) - v["centre"][1]) / v["focal"] * v["distance"], v["distance"]]
            off = float(np.linalg.norm((np.array(v["position"]) + r.T @ at - foot)[:2]))
            size = crop[3] / v["focal"] * v["distance"]
        check("--place with the camera that filmed the cut-out: it stands at the foot point, as large as that camera saw it",
              v is not None and off < 0.12 and abs(size - tall * crop[3] / (feet[1] - head[1])) < 0.06
              and d.get("frame_width") == 0.3 and d.get("clear") == 1.5,
              "%.3f m from the spot, picture %.2f m tall" % (off, size) if v else "no view in the scene")
        d = (scene.get("displays") or [{}])[0]
        lay = (scene.get("layers") or [{}])[0]
        seat = (scene.get("seats") or [{}])[0]
        try:
            build(parser().parse_args(["-o", os.path.join(tmp, "placed2"), "--stage"] + common))
            refused = False
        except ValueError:
            refused = True
        near = lambda a, b: a is not None and np.allclose(np.array(a, float), np.array(b, float), atol=1e-6)
        check("--place: frame, seat, display and speaker are taken from the placement file, with its notes",
              near(scene["frame"]["up"], [0, -1, 0]) and scene["frame"]["metres_per_unit"] == 0.15
              and near(d.get("corners"), given["display"]["corners"]) and d.get("note") == "found in two pictures"
              and abs(d.get("placement", {}).get("width", 0) - 3.2) < 1e-6
              and near(lay.get("foot"), [-1, 0, 9]) and lay.get("height") == 11.0 and lay.get("note") == "marked by hand"
              and near(seat.get("eye"), [1, -2, 3]) and near(seat.get("look_at"), [1.6, -3.1, 10])
              and any("a guess" in n for n in scene["left_out"]) and refused,
              "frame %s; display %s wide; speaker at %s, %s tall; seat looks at %s; mixing with --stage refused: %s" % (
                  json.dumps(scene["frame"]), d.get("placement", {}).get("width"), lay.get("foot"), lay.get("height"),
                  seat.get("look_at"), refused))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return ok


def parser():
    ap = argparse.ArgumentParser(description="Put the results of the other tools together as one scene for the viewer.")
    ap.add_argument("-o", "--out", help="folder to write")
    ap.add_argument("--title", default="Untitled event")
    ap.add_argument("--note", help="one line shown on the start page")
    ap.add_argument("--cameras", help="cameras.json from `evcam.py export`")
    ap.add_argument("--timeline", help="the event's sync file (`evsync.py`), for the event time of each camera view")
    ap.add_argument("--room", help="splat PLY of the room")
    ap.add_argument("--support", help="camera count per splat, one byte each, in the PLY's order")
    ap.add_argument("--max-splats", type=int, default=None)
    ap.add_argument("--layer", action="append",
                    help="the .json beside a cut-out video from `evpeople.py layer`; may be given more than once")
    ap.add_argument("--layer-distance", type=float, default=None, help="how far from the camera the person stood, room units")
    ap.add_argument("--bright", action="store_true", help="show the brightened copy of a cut-out, if evpeople.py made one; the page says so")
    ap.add_argument("--room-cut", action="append", default=[], metavar="WHERE", help='leave out the part of the room that lies there, in room coordinates, '
                                                                                  'e.g. "x<-5.5" for reflections behind a glass wall (may be repeated)')
    ap.add_argument("--speaker-place", help="where the speaker's face was over event time (speaker_place.json of evcam.py): gives the "
                                            "cut-out's distance from the camera when the feet are not in the picture")
    ap.add_argument("--floor", type=float, default=0.0, help="height of the floor in room coordinates (default 0)")
    ap.add_argument("--stage", action="store_true",
                    help="what the cameras cannot place goes into a made-up layout (display ahead, speaker beside it), and the scene says so")
    ap.add_argument("--stage-person", type=float, default=1.7,
                    help="with --stage: metres from top to bottom of the person's outline as the camera saw it (default 1.7)")
    ap.add_argument("--stage-lift", type=float, default=0.0,
                    help="with --stage: metres from the floor to the bottom of that outline (0 when the feet are seen)")
    ap.add_argument("--place", help="frame, seats, display corners and speaker's place in the room's own coordinates, "
                                    "for a room without a cameras file (see the top of this file)")
    ap.add_argument("--slides", help="the file `evslides.py event` writes")
    ap.add_argument("--speech", help="one sound file of the talk")
    ap.add_argument("--speech-start", type=float, default=0.0, help="event time of its first sample")
    ap.add_argument("--sound", action="append", help="another sound file, unplaced: FILE or FILE@START")
    ap.add_argument("--captions", help="WebVTT captions on event time")
    ap.add_argument("--start", type=float, default=None, help="event time the scene starts at")
    ap.add_argument("--end", type=float, default=None)
    ap.add_argument("--open-at", type=float, default=None, help="event time the page opens at (default: the start)")
    ap.add_argument("--selftest", action="store_true", help="check the geometry on made-up numbers and exit")
    return ap


def main():
    args = parser().parse_args()
    if args.selftest:
        return 0 if selftest() else 1
    if not args.out:
        parser().error("-o OUTDIR is needed")
    try:
        build(args)
    except (OSError, ValueError, KeyError, RuntimeError) as e:
        print("mkscene: %s: %s" % (type(e).__name__, e), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
