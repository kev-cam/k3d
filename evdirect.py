#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""evdirect - choose the shots for a recorded talk and render the finished video, with no hand editing.

  evdirect.py style  DIR_OR_PROJECT [...] -o style.json      measure how finished Kdenlive projects were cut
  evdirect.py plan   EVENT.json -o shots.json [options]      make the shot list
  evdirect.py render shots.json -o talk.mp4 [--jobs N]       render it with ffmpeg, in pieces
  evdirect.py check  shots.json talk.mp4                     hold the render against the camera files
  evdirect.py mlt    shots.json -o talk.mlt                  the same edit as an MLT project, to adjust by hand

EVENT.json is the timeline written by evsync.py: every file on the clock of the reference
recording,  t_ref = rate * t_cam + offset  (both in the files' own timestamps). "Event time"
below always means that clock.

Typical run
  evdirect.py plan event.json -o shots.json --style style.json --proxy DIR_OF_VIEWING_COPIES
  evdirect.py render shots.json -o talk.mp4 --jobs 4       (run again after a stop: finished pieces are kept)
  evdirect.py check shots.json talk.mp4                    (right source frames, levels, nothing black or frozen)
  evdirect.py mlt shots.json -o talk.mlt                   (open in an MLT editor, or: melt talk.mlt)
Better inputs when other tools have made them: --cuts (pauses from speech-to-text), --slides
(slide timeline with images), --audio (the mixed sound), --captions, --virtual (a camera rendered
from the 3D rebuild), --words (the talk starts with its first words), --segments (who speaks when),
--drop A-B (leave a stretch of the event out), --tight FILE (a second list without what is not the talk).

The shot list (shots.json)
--------------------------
  version   1
  fps, width, height       the finished picture (fps as "30000/1001")
  sources   name -> one thing a shot can show. "kind" is one of
      camera   a real camera. "files": the files of its recordings, each with "file", "rate",
               "offset" (the evsync model; "picture_offset", how much later the pictures are shown than
               the clock set by sound says, is in it already), "video_start", "duration",
               "interlaced", "width", "height". "grade": how its light and colour are matched to the
               other cameras, per steady stretch of event time "t0".."t1": "outline" (corners of the
               display, fractions of the picture), "room" and "screen" (curves outside and inside it).
      slides   still images. "images": paths; a layer names one with "image".
      virtual  a camera placed in the 3D rebuild afterwards. "render": how to get its picture
               (free text or a command); the plan treats it like any camera, render needs "files".
      title    text on a plain background. "lines": [text, ...].
  audio     where the sound comes from: "file", "rate", "offset" (the same model; the reference
            recording has rate 1, offset 0), "mix": "mono" (the sum of all channels on both sides)
            or "keep" (channels as they are).
  captions  optional path of a subtitle file (SRT or VTT) in event time, or null.
  shots     in the order they are shown. Each:
      t0, t1       the stretch of event time shown (seconds). Shots need not touch: leaving a
                   gap drops that part of the event. A title shot has t0 = t1 and a "hold".
      hold         seconds on screen when the shot does not move through event time (title).
      layout       "full", "pip" (second layer inset in a corner) or "side" (two layers side by side)
      layers       bottom first. Each: "source"; "crop": [x, y, w, h] as fractions of the
                   source picture (zoom = 1 / w); "place": [x, y, w, h] as fractions of the
                   finished picture; for slides "image": path.
      sound        "event" (the audio source, in step with t0..t1) or "silent"
      into         how the shot starts: {"type": "cut"} or {"type": "dissolve", "seconds": s}.
                   A dissolve is centred on t0 and needs both shots to run on through it.
      why          one line: the rule that chose it.
  slide_changes  the slide changes the chooser acted on: "from" (a file, or the camera that saw them), "times"
  left_out       stretches of event time not shown, each with "t0", "t1", "why" and the number of "words" in it
  could_go       stretches that are shown but could be left out: breaks, questions, what follows the talk

Rules the plan follows (defaults come from "style"; see each option's help)
  - never show a camera while it is panned or zoomed, or when it was not recording
    (movement is measured from small viewing copies of the footage, see --proxy);
  - cut in pauses of the speech, not in a word;
  - show a slide when it changes and leave it up long enough to read: without slide images
    that means the camera in whose picture the display is largest;
  - that camera then runs its own shot length, and no short trip is made away from it when
    the next slide is near; other cameras are cut away from when a slide changes;
  - steady stretches of a camera that was moved about (a roaming camera) come in as short inserts;
  - keep shot lengths within what the measured projects use;
  - map every frame through the drifting clock, so a long take stays in step;
  - one exposure and colour for the room in all cameras, the display left as filmed (--no-grade to
    switch off): the wall round the display is measured in each camera and brought to one level;
  - leave nothing out unless told to (--drop); what could go is listed, and --tight FILE writes a second
    shot list without what is before and after the talk and without breaks.

The MLT project has the same cuts, dissolves, framing and insets on two alternating video tracks
(plus one per inset) and one sound track. Clips play at their own speed there, so a long take is
laid down as clips of at most five minutes, each placed by the clock. Sound is placed by whole
frames. Checked by playing it with melt; opening it in Kdenlive itself has not been tried.
The matched light and colour are not in it: there the cameras show as filmed.

Needs Python 3, numpy, scipy, ffmpeg/ffprobe; Pillow for the title card and the display's mask; pdftotext (optional) to
read a title from a PDF in the event folder; melt (optional) to play the MLT project.
"""
import argparse, bisect, glob, hashlib, json, math, os, re, shutil, subprocess, sys, tempfile, time
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict


def die(msg):
    sys.exit("evdirect: " + msg)


def run(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, **kw)


def pct(xs, q):
    """q-th percentile (0..100) of a list, linear between points; None for an empty list."""
    xs = sorted(xs)
    if not xs:
        return None
    k = (len(xs) - 1) * q / 100
    i = int(k)
    return xs[i] + (xs[min(i + 1, len(xs) - 1)] - xs[i]) * (k - i)


# ----------------------------------------------------------------------------------------------
# style: what do finished projects look like?
# ----------------------------------------------------------------------------------------------

NUM = re.compile(r"-?\d+(?:\.\d+)?%?")


def geometry(text, width, height, unit_opacity):
    """Keyframes of an MLT rectangle ("x y w h opacity", "x/y:wxh:opacity", with or without
    "time=" in front, percent or pixels) as [(x, y, w, h, opacity)] in fractions of the frame."""
    out = []
    for key in (text or "").split(";"):
        val = key.split("=", 1)[-1]
        n = NUM.findall(val)
        if len(n) < 4:
            continue
        f = [float(v.rstrip("%")) / 100 if v.endswith("%") else float(v) / d
             for v, d in zip(n[:4], (width, height, width, height))]
        op = 1.0
        if len(n) > 4:
            op = float(n[4].rstrip("%"))
            op = op if unit_opacity and not n[4].endswith("%") else op / 100
        out.append((*f, op))
    return out


def scaled(keys):
    """Does this rectangle leave part of the frame uncovered (a picture inside the picture)?"""
    return bool(keys) and all(k[2] < 0.9 or k[3] < 0.9 for k in keys)


def kd_project(path):
    """One Kdenlive project as the viewer sees it: the topmost visible video track wins.
    Returns {"fps", "length", "spans": [(t0, t1, source, kind, layout, src_in)], "fades": [(t0, t1, kind)]}."""
    import kdsession as kd
    tree = ET.parse(path).getroot()
    mlt = tree if tree.tag == "mlt" else tree.find(".//mlt")
    if mlt is None:
        raise ValueError("no MLT data")
    prof = mlt.find("profile")
    fps, width, height = 25.0, 1920, 1080
    if prof is not None:
        fps = float(prof.get("frame_rate_num", 25)) / float(prof.get("frame_rate_den", 1))
        width, height = int(prof.get("width", 1920)), int(prof.get("height", 1080))
    root = mlt.get("root") or os.path.dirname(os.path.abspath(path))

    prod = {}
    for el in [*mlt.iter("producer"), *mlt.iter("chain")]:
        pr = kd.props(el)
        s = kd.source_of(pr, root)
        svc = pr.get("mlt_service", "")
        if svc in ("color", "colour"):
            prod[el.get("id")] = (pr.get("resource", "colour"), "colour")
        elif svc == "kdenlivetitle":
            prod[el.get("id")] = (pr.get("kdenlive:clipname") or "title", "title")
        elif s:
            prod[el.get("id")] = (s[0], kd.kind(s[0]))

    def clip_filters(el):
        """(has its own rectangle, zoomed or reframed, fades) for a timeline clip."""
        inset = zoom = False
        fades = []
        for f in el.findall("filter"):
            pr = kd.props(f)
            kid = pr.get("kdenlive_id") or pr.get("tag") or pr.get("mlt_service")
            if pr.get("disable") == "1":
                continue
            g = pr.get("rect") or pr.get("transition.rect") or pr.get("transition.geometry")
            if g and pr.get("mlt_service") in ("qtblend", "affine"):
                k = geometry(g, width, height, pr.get("mlt_service") == "qtblend")
                if scaled(k):
                    inset = True
                elif k and any(q[2] > 1.05 or q[3] > 1.05 for q in k):
                    zoom = True
            if kid in ("frei0r.scale0tilt", "frei0r.c0rners"):
                zoom = True
            if kid in ("fade_from_black", "fade_to_black", "fadein", "fadeout"):
                fades.append(kid)
        return inset, zoom, fades

    lists = {}
    for pl in mlt.iter("playlist"):
        pos, items = 0.0, []
        for el in pl:
            if el.tag == "blank":
                pos += kd.secs(el.get("length"), fps) or 0.0
            elif el.tag == "entry":
                i, o = kd.secs(el.get("in"), fps) or 0.0, kd.secs(el.get("out"), fps)
                if o is None:
                    continue
                n = o - i + 1 / fps
                if el.get("producer") in prod:
                    items.append((pos, pos + n, i, *prod[el.get("producer")], *clip_filters(el)))
                pos += n
        lists[pl.get("id")] = (items, kd.props(pl).get("kdenlive:audio_track") == "1")

    tractors = {t.get("id"): t for t in mlt.iter("tractor")}
    seen_video = lambda hide: hide not in ("video", "both")

    def track_items(tr):
        """Clips of one timeline track if its picture is shown, else None."""
        pid = tr.get("producer")
        if not seen_video(tr.get("hide")):
            return None
        if pid in lists:
            return None if lists[pid][1] else lists[pid][0]
        if pid in tractors:                       # a track kept as two playlists (for same-track mixes)
            got = []
            for sub in tractors[pid].findall("track"):
                if sub.get("producer") in lists and seen_video(sub.get("hide")) and not lists[sub.get("producer")][1]:
                    got += lists[sub.get("producer")][0]
            return sorted(got) if got else None
        return None

    best = None
    for t in tractors.values():                   # the timeline: the tractor showing the most clips
        tracks = [track_items(tr) for tr in t.findall("track")]
        if not any(tr.get("producer") in lists or tr.get("producer") in tractors for tr in t.findall("track")):
            continue
        n = (sum(len(x) for x in tracks if x), len(tracks))
        if best is None or n > best[0]:
            best = (n, t, tracks)
    if best is None or not best[0][0]:
        raise ValueError("no timeline with video clips")
    _, main, tracks = best

    # transitions the editor added by hand between tracks
    fades, insets = [], []
    for tr in main.findall("transition"):
        pr = kd.props(tr)
        if pr.get("internal_added") or pr.get("disable") == "1":
            continue
        a, b = kd.secs(tr.get("in"), fps) or 0.0, (kd.secs(tr.get("out"), fps) or 0.0) + 1 / fps
        svc, kid = pr.get("mlt_service", ""), pr.get("kdenlive_id", "")
        upper = max(int(pr.get("a_track", 0)), int(pr.get("b_track", 0)))
        g = geometry(pr.get("geometry") or pr.get("rect") or "", width, height, svc == "qtblend")
        if svc == "luma":
            fades.append((a, b, "wipe" if (pr.get("resource") or "").strip() else "dissolve"))
        elif svc in ("composite", "affine", "qtblend", "region"):
            if scaled(g):
                insets.append((a, b, upper, g[0]))
            elif len(g) > 1 and (g[0][4] != g[-1][4] or kid == "wipe"):
                moving = any(abs(g[0][i] - g[-1][i]) > 0.02 for i in range(4))
                fades.append((a, b, "slide" if moving else "wipe" if (pr.get("luma") or "").strip() else "dissolve"))
            elif kid in ("wipe", "slide"):
                fades.append((a, b, kid))
    for t in tractors.values():                   # mixes between two clips on one track
        if t is main:
            continue
        for tr in t.findall("transition"):
            pr = kd.props(tr)
            if "kdenlive:mixcut" in pr and pr.get("mlt_service") != "mix":
                a, b = kd.secs(tr.get("in"), fps) or 0.0, (kd.secs(tr.get("out"), fps) or 0.0) + 1 / fps
                fades.append((a, b, "dissolve" if pr.get("mlt_service") in ("luma", "qtblend", "frei0r.cairoblend") and
                              not (pr.get("resource") or "").strip() else "wipe"))

    # sweep: what is on top in each stretch between clip edges
    edges = sorted({e for x in tracks if x for it in x for e in it[:2]})
    spans = []
    for a, b in zip(edges, edges[1:]):
        if b - a < 1e-6:
            continue
        mid = (a + b) / 2
        stack = []                                # top first
        for z in range(len(tracks) - 1, -1, -1):
            for it in tracks[z] or ():
                if it[0] <= mid < it[1]:
                    boxed = it[5] or any(i[0] <= mid < i[1] and i[2] == z for i in insets)
                    stack.append((it, boxed))
                    break
        if not stack:
            spans.append((a, b, None, "nothing", "full", 0.0, False))
            continue
        (top, boxed), layout = stack[0], "full"
        under = next((s for s in stack[1:] if s[0][4] != "colour"), None)
        if boxed and under:
            box = next((i[3] for i in insets if i[0] <= mid < i[1]), None)
            layout = "side" if under[1] or (box and box[2] * box[3] > 0.2) else "pip"
            layout += ":" + top[4] + " over " + under[0][4]
        spans.append((a, b, top[3], top[4], layout, top[2] + (a - top[0]), top[6]))
    return {"fps": fps, "length": edges[-1] if edges else 0.0, "spans": spans, "fades": fades,
            "size": [width, height]}


NUMBERED = re.compile(r"^(.*?)(\d+)(\.[^.]+)$")


def follows(a, b):
    """Is file b the next file of the same recording as a (camera file numbers run on)?"""
    ma, mb = NUMBERED.match(os.path.basename(a or "")), NUMBERED.match(os.path.basename(b or ""))
    return bool(ma and mb and os.path.dirname(a) == os.path.dirname(b) and ma[1] == mb[1]
                and ma[3].lower() == mb[3].lower() and int(mb[2]) == int(ma[2]) + 1)


def kd_shots(p, shortest=0.3):
    """Turn the spans of kd_project into shots: a new shot starts when the picture jumps."""
    shots = []
    for a, b, src, kind, layout, i, zoom in p["spans"]:
        last = shots[-1] if shots else None
        if last and last["layout"] == layout and last["kind"] == kind and (
                (src == last["source"] and (kind in ("still", "colour", "nothing", "title")
                                            or abs(i - last["src_out"]) < 0.12))
                or (kind == "video" and follows(last["source"], src) and i < 0.12)):
            last["t1"], last["src_out"], last["source"] = b, i + (b - a), src
            continue
        if last and b - a < shortest:             # a sliver left by an untidy edge: not a shot
            last["t1"] = b
            last["src_out"] += b - a
            continue
        shots.append({"t0": a, "t1": b, "source": src, "first": src, "kind": kind, "layout": layout,
                      "src_out": i + (b - a), "zoom": zoom})
    while shots and shots[0]["kind"] == "nothing":
        shots.pop(0)
    while shots and shots[-1]["kind"] == "nothing":
        shots.pop()
    for n, s in enumerate(shots):                 # how was each shot entered?
        s["into"], s["into_s"] = "cut", 0.0
        for a, b, k in p["fades"]:
            if n and a - 0.2 <= s["t0"] <= b + 0.2:
                s["into"], s["into_s"] = k, b - a
    return shots


SLIDE_NAME = re.compile(r"(slide|page|folie|deck|pdf|ppt|screen|title|logo)", re.I)
PHOTO_NAME = re.compile(r"^(1P4A|IMG_|DSC|_MG_|P\d{6}|MVI_)", re.I)


def probe(path):
    """Picture, sound and container of a media file, as ffprobe reports them."""
    r = run(["ffprobe", "-v", "error", "-show_format", "-show_streams", "-of", "json", path])
    if r.returncode:
        return None
    j = json.loads(r.stdout)
    out = {"file": path, "format": j["format"].get("format_name"), "duration": float(j["format"].get("duration", 0) or 0),
           "size": int(j["format"].get("size", 0) or 0), "start": float(j["format"].get("start_time", 0) or 0)}
    for s in j["streams"]:
        if s["codec_type"] == "video" and "video" not in out and s.get("disposition", {}).get("attached_pic") != 1:
            out["video"] = {k: s.get(k) for k in ("codec_name", "profile", "pix_fmt", "width", "height", "avg_frame_rate",
                                                  "r_frame_rate", "field_order", "bit_rate", "level", "color_space",
                                                  "start_time", "nb_frames", "sample_aspect_ratio")}
        if s["codec_type"] == "audio" and "audio" not in out:
            out["audio"] = {k: s.get(k) for k in ("codec_name", "profile", "sample_rate", "channels", "bit_rate", "start_time")}
    return out


def cameras_of(files):
    """Group video files by camera: numbered files of one folder whose numbers run on (a gap of
    one is allowed) are one camera; anything else is its own. Returns file -> camera name."""
    out, runs = {}, defaultdict(list)
    for f in set(files):
        m = NUMBERED.match(os.path.basename(f))
        if m:
            runs[(os.path.dirname(f), m[1], m[3].lower())].append((int(m[2]), f))
        else:
            out[f] = f
    for r in runs.values():
        r.sort()
        first = r[0][1]
        for (n0, _), (n1, f) in zip([(None, None)] + r, r):
            if n0 is not None and n1 - n0 > 2:
                first = f
            out[f] = first
    return out


def style_of(path):
    """Numbers for one project."""
    p = kd_project(path)
    shots = kd_shots(p)
    if not shots:
        raise ValueError("nothing on the timeline")
    total = shots[-1]["t1"] - shots[0]["t0"]
    seen = [s for s in shots if s["kind"] != "nothing"]
    cam = cameras_of(s["first"] for s in seen if s["kind"] == "video")
    share, layouts, by_src = Counter(), Counter(), Counter()
    for s in seen:
        d = s["t1"] - s["t0"]
        k = s["kind"]
        if k == "still":
            k = "photo" if PHOTO_NAME.search(os.path.basename(s["source"])) else "slide image"
        share[k] += d
        layouts[s["layout"].split(":")[0]] += d
        if s["kind"] == "video":
            by_src[cam[s["first"]]] += d
    first = seen[0]
    return {
        "project": path, "fps": round(p["fps"], 3), "size": p["size"], "length": round(total, 2),
        "shots": len(seen), "shot_lengths": [round(s["t1"] - s["t0"], 2) for s in seen],
        "video_shot_lengths": [round(s["t1"] - s["t0"], 2) for s in seen if s["kind"] == "video"],
        "still_shot_lengths": [round(s["t1"] - s["t0"], 2) for s in seen if s["kind"] == "still"],
        "share": {k: round(v / total, 4) for k, v in share.items()},
        "layout_share": {k: round(v / total, 4) for k, v in layouts.items()},
        "layouts": dict(Counter(s["layout"] for s in seen)),
        "video_sources": len(by_src),
        "top_source_share": round(max(by_src.values()) / total, 4) if by_src else 0.0,
        "source_shares": sorted((round(v / total, 4) for v in by_src.values()), reverse=True)[:6],
        "into": dict(Counter(s["into"] for s in seen[1:])),
        "dissolve_lengths": [round(s["into_s"], 2) for s in seen[1:] if s["into"] != "cut"],
        "zoomed_shots": sum(bool(s["zoom"]) for s in seen),
        "opens_with": first["kind"] if first["kind"] != "still" else
                      ("photo" if PHOTO_NAME.search(os.path.basename(first["source"])) else "slide image"),
        "opening_length": round(first["t1"] - first["t0"], 2),
    }


def find_export(project):
    """The finished file rendered from a project: named in the project, else the same name beside it."""
    here = os.path.dirname(os.path.abspath(project))
    names = []
    try:
        for el in ET.parse(project).getroot().iter("property"):
            if el.get("name") == "kdenlive:docproperties.renderurl" and el.text:
                names.append(os.path.basename(el.text.replace("\\", "/")))
    except ET.ParseError:
        pass
    stem = os.path.splitext(os.path.basename(project))[0]
    names += [stem + e for e in (".mp4", ".mkv", ".mov", ".webm", ".m4v", ".avi")]
    for n in names:
        if os.path.isfile(os.path.join(here, n)):
            return os.path.join(here, n)
    return None


def summarise(rows, exports):
    """Pool the per-project numbers into the defaults the plan uses."""
    allv = [x for r in rows for x in r["video_shot_lengths"]]
    alls = [x for r in rows for x in r["still_shot_lengths"]]
    fades = [x for r in rows for x in r["dissolve_lengths"] if 0.1 < x < 30]
    into = Counter()
    for r in rows:
        into.update(r["into"])
    length = sum(r["length"] for r in rows)
    lay, share = Counter(), Counter()
    for r in rows:
        for k, v in r["layout_share"].items():
            lay[k] += v * r["length"]
        for k, v in r["share"].items():
            share[k] += v * r["length"]
    q = lambda xs: {k: (round(pct(xs, p), 2) if xs else None) for k, p in
                    (("p5", 5), ("p10", 10), ("p25", 25), ("median", 50), ("p75", 75), ("p90", 90), ("p95", 95))}
    fmt = Counter()
    for e in exports:
        v, a = e.get("video") or {}, e.get("audio") or {}
        fmt[(e["format"].split(",")[0] if e.get("format") else None, v.get("codec_name"), v.get("width"), v.get("height"),
             v.get("avg_frame_rate"), v.get("pix_fmt"), a.get("codec_name"), a.get("sample_rate"), a.get("channels"))] += 1
    return {
        "projects": len(rows), "hours": round(length / 3600, 2), "shots": sum(r["shots"] for r in rows),
        "picture_changes_per_minute": round(60 * sum(r["shots"] - 1 for r in rows) / max(length, 1), 3),
        "video_shot_s": q(allv), "still_shot_s": q(alls),
        "shots_per_project": q([r["shots"] for r in rows]),
        "median_shot_per_project_s": q([pct(r["shot_lengths"], 50) for r in rows]),
        "into": dict(into), "dissolve_s": q(fades),
        "layout_share": {k: round(v / max(length, 1), 4) for k, v in lay.items()},
        "share": {k: round(v / max(length, 1), 4) for k, v in share.items()},
        "projects_with_slide_images": sum(1 for r in rows if r["share"].get("slide image", 0) > 0.01),
        "projects_with_inset_or_split": sum(1 for r in rows if any(k != "full" for k in r["layout_share"])),
        "projects_one_source": sum(1 for r in rows if r["video_sources"] <= 1),
        "video_sources_per_project": q([r["video_sources"] for r in rows]),
        "top_source_share": q([r["top_source_share"] for r in rows if r["video_sources"] > 1]),
        "opens_with": dict(Counter(r["opens_with"] for r in rows)),
        "zoomed_shots": sum(r["zoomed_shots"] for r in rows),
        "export_formats": [{"count": n, "container": k[0], "video": k[1], "width": k[2], "height": k[3], "fps": k[4],
                            "pix_fmt": k[5], "audio": k[6], "sample_rate": k[7], "channels": k[8]}
                           for k, n in fmt.most_common()],
        "export_video_kbps": q([int(e["video"]["bit_rate"]) / 1000 for e in exports
                                if (e.get("video") or {}).get("bit_rate")]),
        "export_audio_kbps": q([int(e["audio"]["bit_rate"]) / 1000 for e in exports
                                if (e.get("audio") or {}).get("bit_rate")]),
    }


def cmd_style(a):
    found = []
    for p in a.paths:
        if os.path.isfile(p):
            found.append(p)
        elif os.path.isdir(p):
            for d, _, fs in os.walk(p):
                if "/.backup" in d.replace(os.sep, "/") or os.path.basename(d) == ".backup":
                    continue
                found += [os.path.join(d, f) for f in fs
                          if f.endswith(".kdenlive") and not re.search(r"_backup\d+\.kdenlive$", f)]
        else:
            die(f"no such path: {p}")
    rows, exports, failed = [], [], []
    for p in sorted(found):
        try:
            r = style_of(p)
        except (ET.ParseError, ValueError, OSError) as e:
            failed.append({"project": p, "error": str(e)})
            print(f"skipped {p}: {e}")
            continue
        e = find_export(p) if not a.no_exports else None
        if e:
            r["export"] = probe(e)
            if r["export"]:
                exports.append(r["export"])
        rows.append(r)
        print(f"{os.path.basename(p):<40}{r['length'] / 60:7.1f} min {r['shots']:4d} shots  "
              f"median {pct(r['shot_lengths'], 50):7.1f} s  {r['video_sources']} cameras  "
              + " ".join(f"{k} {v:.0%}" for k, v in r["layout_share"].items() if k != "full"))
    # "edited": projects that were really cut (work copies with the same cut counted once)
    edited, seen = [], set()
    for r in rows:
        sig = tuple(r["shot_lengths"][:40])
        if r["shots"] >= a.min_shots and (r["video_sources"] > 1 or r["share"].get("slide image", 0) > 0.01) and sig not in seen:
            seen.add(sig)
            edited.append(r)
    ex = lambda rs: [r["export"] for r in rs if r.get("export")]
    out = {"version": 1, "all": summarise(rows, exports), "edited": summarise(edited, ex(edited)),
           "edited_projects": [r["project"] for r in edited], "projects": rows, "skipped": failed}
    with open(a.output, "w") as f:
        json.dump(out, f, indent=1)
    s = out["edited"]
    print(f"\n{len(rows)} projects read, {len(failed)} skipped; {len(edited)} cut from more than one source "
          f"with at least {a.min_shots} shots")
    if edited:
        print(f"in those: camera shot median {s['video_shot_s']['median']} s (10% under {s['video_shot_s']['p10']}, "
              f"10% over {s['video_shot_s']['p90']}); {s['picture_changes_per_minute']} picture changes a minute; "
              f"dissolve median {s['dissolve_s']['median']} s")
    print(f"wrote {a.output}")
    return 0


# ----------------------------------------------------------------------------------------------
# looking at the footage: camera movement, slide changes, pauses in the speech
# ----------------------------------------------------------------------------------------------

AW, AH = 160, 90          # size of the pictures the analysis looks at
SURE = 8.0                # how far a match must stand out of the noise to be believed


def read_gray(path, want_fps, skip="default", duration=None, every=1):
    """Small grey pictures of a video at a steady rate near want_fps: (frames uint8 [n, AH, AW],
    timestamp of the first, pictures a second). Picture k was taken at  first + k / fps  in the
    file's own timestamps. skip="noref" leaves undecoded the frames no other frame is built on
    (two in three in camera files), which saves most of the time; a stream that gives too few
    pictures that way is read again in full. (Reading key frames only is no use: camera
    transport streams mark just their first picture as one.) `every` takes only each n-th
    decoded frame, for files where every frame is decoded."""
    import numpy as np
    thin = f"select='not(mod(n\\,{every}))'," if every > 1 else ""
    for mode in (("noref", "default") if skip == "noref" else ("default",)):
        r = run(["ffmpeg", "-v", "info", "-nostdin", "-nostats", "-copyts", "-threads", "2", "-skip_frame", mode, "-i", path,
                 "-an", "-sn", "-vf", f"{thin}scale={AW}:{AH}:flags=area,format=gray,showinfo",
                 "-fps_mode", "passthrough", "-f", "rawvideo", "-"])
        pts = np.array([float(v) for v in re.findall(r"Parsed_showinfo[^\n]*? pts_time:\s*(-?[\d.]+)", r.stderr.decode(errors="replace"))])
        x = np.frombuffer(r.stdout, np.uint8)
        n = min(len(x) // (AW * AH), len(pts))
        if n >= 4 and (duration is None or n >= 2 * duration):         # at least two pictures a second
            break
    if n < 4:
        raise RuntimeError(f"no pictures could be decoded from {path}")
    frames, pts = x[:n * AW * AH].reshape(n, AH, AW), pts[:n]
    if np.any(np.diff(pts) < 0):
        order = np.argsort(pts, kind="stable")
        frames, pts = frames[order], pts[order]
    step = float(np.median(np.diff(pts)))
    k = max(1, round(1 / (want_fps * step)))       # every k-th picture: an even rhythm without resampling
    fps = 1 / (k * step)
    even = np.arange(0, n, k)
    if np.abs(pts[even] - (pts[0] + np.arange(len(even)) / fps)).max() > 0.5 / fps:
        # pictures are not evenly spaced (frames lost, odd stream): take the nearest to an even grid
        fps = want_fps
        grid = pts[0] + np.arange(int((pts[-1] - pts[0]) * fps) + 1) / fps
        even = np.clip(np.searchsorted(pts, grid), 1, n - 1)
        even = np.where(grid - pts[even - 1] < pts[even] - grid, even - 1, even)
    return frames[even], float(pts[0]), float(fps)


def phase_shifts(a, b):
    """How far picture b is shifted against picture a, for stacks [n, h, w]: (dy, dx, sureness).
    Phase correlation; a fraction of a pixel is read off a parabola through the peak."""
    import numpy as np
    n, h, w = a.shape
    win = np.outer(np.hanning(h), np.hanning(w)).astype(np.float32)
    fa = np.fft.rfft2((a - a.mean((1, 2), keepdims=True)) * win)
    fb = np.fft.rfft2((b - b.mean((1, 2), keepdims=True)) * win)
    r = fa * np.conj(fb)
    r = np.fft.irfft2(r / (np.abs(r) + 1e-6), s=(h, w))
    flat = r.reshape(n, -1)
    k = flat.argmax(1)
    i = np.arange(n)
    peak = flat[i, k]
    sure = (peak - flat.mean(1)) / (flat.std(1) + 1e-9)
    y, x = np.divmod(k, w)

    def part(vm, vp):
        den = vm - 2 * peak + vp
        return np.where(np.abs(den) > 1e-9, 0.5 * (vm - vp) / np.where(den == 0, 1, den), 0.0).clip(-0.5, 0.5)
    dy = y + part(r[i, (y - 1) % h, x], r[i, (y + 1) % h, x])
    dx = x + part(r[i, y, (x - 1) % w], r[i, y, (x + 1) % w])
    return np.where(dy > h / 2, dy - h, dy), np.where(dx > w / 2, dx - w, dx), sure


def picture_speed(frames, fps):
    """How fast the whole picture moves at each sample, in picture widths a second (nan: cannot tell).
    Measured on the whole picture and on its four quarters; the middle value counts, so a person
    moving in one part of a still picture does not look like a camera move, and a zoom does."""
    import numpy as np
    n, h, w = frames.shape
    parts = [(slice(None), slice(None))] + [(slice(y, y + h // 2), slice(x, x + w // 2))
                                            for y in (0, h // 2) for x in (0, w // 2)]
    mags = np.full((n, len(parts)), np.nan)
    for s in range(0, n - 1, 400):
        a = frames[s:s + 401].astype(np.float32)
        for j, (ys, xs) in enumerate(parts):
            dy, dx, sure = phase_shifts(a[:-1, ys, xs], a[1:, ys, xs])
            m = np.hypot(dy, dx) / w * fps
            m[sure < SURE] = np.nan
            mags[s + 1:s + 1 + len(m), j] = m
    ok = np.isfinite(mags).sum(1) >= 3
    out = np.full(n, np.nan)
    out[ok] = np.nanmedian(mags[ok], 1)
    out[0] = 0.0
    return out


def runs(flags):
    """[(first, past last)] for each run of true values."""
    out, start = [], None
    for i, f in enumerate(list(flags) + [False]):
        if f and start is None:
            start = i
        elif not f and start is not None:
            out.append((start, i))
            start = None
    return out


def moving_spans(speed, fps, first, pan=0.015, hold=0.5, blind=1.6, pad=0.6):
    """Stretches (file's own time) in which the camera was panned or zoomed: the picture moved
    faster than `pan` widths a second for `hold` seconds, or could not be followed for `blind` seconds.
    One odd sample alone is not a move: a new slide or a flash also changes the picture once."""
    import numpy as np
    fast = np.nan_to_num(speed, nan=0.0) >= pan
    lost = ~np.isfinite(speed)
    need = max(2, round(hold * fps))
    spans = [(a, b) for a, b in runs(fast | lost) if fast[a:b].sum() >= need]
    spans += [(a, b) for a, b in runs(lost) if (b - a) / fps >= blind]
    out = []
    for a, b in sorted(spans):
        t0, t1 = first + (a - 1) / fps - pad, first + b / fps + pad
        if out and t0 - out[-1][1] < 2.0:
            out[-1][1] = max(out[-1][1], t1)
        else:
            out.append([t0, t1])
    return out


def slide_steps(frames, fps, first, moving):
    """Moments when a large block of the picture changes at once and then stays: a new slide on a
    display. Returns (times in the file's own time, [x, y, w, h] of the display as fractions,
    share of the picture the display fills) or ([], None, 0). "Stays" means for 2.5 seconds: a
    person who shifts and stands does not hold that still, a slide does."""
    import numpy as np
    from scipy import ndimage
    n = len(frames)
    k1, stay = max(1, round(0.5 * fps)), max(2, round(2.5 * fps))
    f = frames.astype(np.int16)
    area = (np.abs(f[1:] - f[:-1]) > 18).mean((1, 2))
    busy = np.zeros(n, bool)
    for a, b in moving:
        busy[max(0, int((a - first) * fps)):int((b - first) * fps) + 2] = True
    found = []
    for k in np.nonzero(area >= 0.015)[0] + 1:
        if k - 1 - k1 < 0 or k + max(2 * k1, stay) >= n or busy[k]:
            continue
        before, after = f[k - 1 - k1], f[k + k1]
        mask = np.abs(after - before) > 18
        if mask.mean() < 0.015 or area[k - 1] < 0.4 * mask.mean():     # the change must happen here, at once
            continue
        calm = ((np.abs(f[k - 1] - before)[mask] < 12) & (np.abs(f[k + 2 * k1] - after)[mask] < 12)
                & (np.abs(f[k + stay] - after)[mask] < 12)).mean()
        if calm >= 0.7 and (not found or k - found[-1][0] > 1.5 * fps):
            found.append((int(k), mask))
    if len(found) < 3:
        return [], None, 0.0
    count = np.sum([m for _, m in found], axis=0)
    lab, nlab = ndimage.label(ndimage.binary_closing(count >= max(2, 0.25 * len(found)), iterations=2))
    if not nlab:
        return [], None, 0.0
    sizes = ndimage.sum(np.ones_like(lab), lab, range(1, nlab + 1))
    big = 1 + int(np.argmax(sizes))
    ys, xs = np.nonzero(lab == big)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    if (y1 - y0) * (x1 - x0) < 0.02 * AW * AH:
        return [], None, 0.0
    times = [first + k / fps for k, m in found if m[y0:y1, x0:x1].mean() >= 0.08]
    return times, [x0 / AW, y0 / AH, (x1 - x0) / AW, (y1 - y0) / AH], float(sizes.max()) / (AW * AH)


def analyse(f, proxy_dir, cache_dir, pan):
    """Movement and slide changes of one camera file, from its viewing copy if there is one.
    Cached. Returns {"moving": [[a, b]], "steps": [t], "box": [x, y, w, h] or None, "area": share of the
    picture the display fills, "from": path, "fps": n}. Four pictures a second are looked at: with
    two, a person moving about passes for slide changes."""
    ways = [(f["file"], "noref", 4, 1)]
    copy = viewing_copy(f, proxy_dir)
    if copy:
        num, den = (float(v) for v in ((copy[1]["video"].get("avg_frame_rate") or "30/1").split("/") + ["1"])[:2])
        ways.insert(0, (copy[0], "default", 4, max(1, round(num / (den or 1) / 4))))
    memos = []
    for path, skip, want, every in ways:           # looked at before, either way: that will do
        st = os.stat(path)
        key = hashlib.sha1(f"{path}|{st.st_size}|{int(st.st_mtime)}|{skip}|{want}|{pan}|v5".encode()).hexdigest()[:16]
        memos.append(os.path.join(cache_dir, f"look-{key}.json") if cache_dir else None)
        if memos[-1] and os.path.isfile(memos[-1]):
            with open(memos[-1]) as fh:
                return json.load(fh)
    (path, skip, want, every), memo = ways[0], memos[0]
    frames, first, fps = read_gray(path, want, skip, f["duration"], every)
    speed = picture_speed(frames, fps)
    moving = moving_spans(speed, fps, first, pan=pan, pad=0.6 if fps >= 4 else 1.0)
    steps, box, area = slide_steps(frames, fps, first, moving)
    out = {"moving": [[round(a, 3), round(b, 3)] for a, b in moving], "steps": [round(t, 3) for t in steps],
           "box": box, "area": round(area, 4), "from": path, "fps": round(fps, 4), "samples": len(frames), "first": round(first, 4),
           "unsteady": round(float((speed[speed == speed] >= pan / 3).mean()), 4)}
    if memo:
        os.makedirs(cache_dir, exist_ok=True)
        with open(memo, "w") as fh:
            json.dump(out, fh)
    return out


def speech_pauses(path, a, b, rate=1.0, offset=0.0, shortest=0.2):
    """Pauses in the sound between event times a and b, as [(start, end)] in event time.
    A pause is a stretch at least `shortest` seconds long that is nearer the room's quiet than its speech."""
    import numpy as np
    from scipy.signal import butter, sosfilt
    sr, hop = 8000, 80
    r = run(["ffmpeg", "-v", "error", "-nostdin", "-ss", f"{max(0.0, (a - offset) / rate):.3f}", "-t", f"{(b - a) / rate:.3f}",
             "-i", path, "-map", "0:a:0", "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"])
    x = np.frombuffer(r.stdout, np.float32).astype(np.float64)
    if len(x) < sr:
        return []
    x = sosfilt(butter(2, 150, "highpass", fs=sr, output="sos"), x)
    n = len(x) // hop
    db = 10 * np.log10((x[:n * hop].reshape(n, hop) ** 2).mean(1) + 1e-12)
    db = np.convolve(db, np.ones(3) / 3, "same")
    lo, hi = np.percentile(db, 10), np.percentile(db, 90)
    if hi - lo < 6:
        return []
    quiet = db < lo + 0.3 * (hi - lo)
    t0 = max(a, offset)                            # event time of the first sample read
    return [(t0 + i * hop / sr * rate, t0 + j * hop / sr * rate) for i, j in runs(quiet)
            if (j - i) * hop / sr >= shortest]


def load_cuts(path):
    """Places where a cut may fall, from a file of another tool: a list (or {"cuts"|"pauses": list})
    of times or of [start, end] / {"t0", "t1"} / {"start", "end"} / {"pause_start", "pause_end"} /
    {"t"} entries, in event time. An entry's "score" (0 to 1: how good a place it is, as the end of a
    sentence is) is kept as a third value. Returns [(start, end, score)] in time order."""
    with open(path) as f:
        j = json.load(f)
    if isinstance(j, dict):
        j = next((j[k] for k in ("pauses", "cuts", "gaps", "segments") if k in j), [])
    out = []
    for e in j:
        if isinstance(e, (int, float)):
            out.append((float(e), float(e), 0.0))
        elif isinstance(e, (list, tuple)) and len(e) >= 2:
            out.append((float(e[0]), float(e[1]), 0.0))
        elif isinstance(e, dict):
            a = next((e[k] for k in ("pause_start", "t0", "start", "t", "time") if e.get(k) is not None), None)
            b = next((e[k] for k in ("pause_end", "t1", "end") if e.get(k) is not None), a)
            if a is not None:
                out.append((float(a), max(float(a), float(b)), float(e.get("score") or 0.0)))
    return sorted(out)


def snap(t, lo, hi, pauses, centres):
    """The pause nearest to t inside [lo, hi]; t itself if none. A longer pause pulls a little harder,
    and so does one with a score (up to a second further for the end of a sentence)."""
    if hi < lo:
        return t, False
    i = max(0, bisect.bisect_left(centres, lo - 5.0))
    best = None
    while i < len(centres) and pauses[i][0] <= hi:
        p, q, *score = pauses[i]
        edge = min(0.05, (q - p) / 2)              # stay a little inside the pause
        a, b = max(p + edge, lo), min(q - edge, hi)
        if a <= b:
            at = min(max(t, a), b)
            cost = abs(at - t) - 0.5 * min(q - p, 1.0) - (score[0] if score else 0.0)
            if best is None or cost < best[0]:
                best = (cost, at)
        i += 1
    return (best[1], True) if best else (min(max(t, lo), hi), False)


# ----------------------------------------------------------------------------------------------
# light: one exposure and colour for all cameras
# ----------------------------------------------------------------------------------------------
#
# A camera that films a bright display leaves the room, and the speaker in it, dark. The room is
# raised and the display is not: a soft-edged mask, its edge hidden in the display's dark frame, keeps
# them apart. Everything is measured: the wall round the display is seen by every camera that sees
# the display, so it is brought to one level and one colour in all of them. The curve for a value x is
#     y = (1 - (1 - x') ^ raise) ^ gamma      x' = (x - black) / (1 - black)
# Near black it multiplies by `raise`, like more exposure; towards white it bends over, so nothing is clipped.

LW, LH = 480, 270         # size of the pictures the light is measured on
RAISE_MOST = (8.0, 8.0, 11.0)   # most the red, green and blue of a dark room are raised: beyond this, noise
SCREEN_MOST = 3.0         # most a display's colour is raised to match the camera that sees it best
ROOM_GAMMA = 0.85         # a little more for the darkest parts (faces against a bright wall)
DENOISE = "hqdn3d=1.5:2.5:1:1.5"      # before raising: weak in time, or moving hands leave a trail
LUMA = (0.2126, 0.7152, 0.0722)


def matrix_of(f):
    """The colour matrix a camera file of this size uses (camera files are often not labelled)."""
    return "bt709" if f["height"] >= 720 else "bt601"


def viewing_copy(f, proxy_dir):
    """(path, what ffprobe says) of the small viewing copy of a camera file, or None. A copy that is
    shorter than its original (a conversion that was stopped) is not used."""
    for name in (os.path.basename(f["file"]), os.path.splitext(os.path.basename(f["file"]))[0]) if proxy_dir else ():
        cand = os.path.join(proxy_dir, name + ".mp4")
        p = probe(cand) if os.path.isfile(cand) else None
        if p and "video" in p and abs(p["duration"] - f["duration"]) < 2.0:
            return cand, p
    return None


def small_picture(f, own, copy, w=LW, h=LH):
    """One small RGB picture [h, w, 3] (0 to 1) of a camera file at its own time `own`, or None."""
    import numpy as np
    if copy:
        head, pick_ = ["-ss", f"{max(own - f['start'], 0.0):.3f}", "-i", copy], ""
    else:
        head, pick_ = ["-copyts"] + seek_input(f, own, 0.2), f"select='gte(t,{own - 0.01:.4f})',"
    r = run(["ffmpeg", "-v", "quiet", "-nostdin", "-threads", "2"] + head + ["-frames:v", "1", "-an", "-vf",
             f"{pick_}scale={w}:{h}:flags=area:in_color_matrix={matrix_of(f)}:in_range=tv,format=rgb24", "-f", "rawvideo", "-"])
    x = np.frombuffer(r.stdout, np.uint8)
    return x.reshape(h, w, 3).astype(np.float32) / 255 if len(x) == w * h * 3 else None


def display_outline(pics, box):
    """Where the display is in a steady stretch of a camera: the corners [[x, y], ...] of a convex
    outline, as fractions of the picture, or None. It is the largest bright patch that stays bright
    (slides are; an arm in front of them passes), it lies where this camera saw slides change
    (`box`), and it is a solid shape."""
    import numpy as np
    from scipy import ndimage
    from scipy.spatial import ConvexHull
    n, h, w, _ = pics.shape
    v = np.percentile(pics.max(3), 80, axis=0)
    top = float(np.percentile(v, 99))
    if top < 0.43:
        return None
    lab, count = ndimage.label(ndimage.binary_opening(v > 0.55 * top))
    if not count:
        return None
    blob = lab == 1 + int(np.argmax(ndimage.sum(np.ones_like(lab), lab, range(1, count + 1))))
    blob = ndimage.binary_fill_holes(blob)
    if blob.mean() < 0.02:
        return None
    x0, y0, x1, y1 = box[0] * w, box[1] * h, (box[0] + box[2]) * w, (box[1] + box[3]) * h
    ys, xs = np.nonzero(blob)
    if ((xs >= x0) & (xs < x1) & (ys >= y0) & (ys < y1)).mean() < 0.3:
        return None
    pts = np.concatenate([np.stack([xs + dx, ys + dy], 1) for dx in (0, 1) for dy in (0, 1)])
    hull = ConvexHull(pts)
    if blob.sum() < 0.85 * hull.volume:            # (in two dimensions scipy calls the area "volume")
        return None
    return [[round(float(x) / w, 5), round(float(y) / h, 5)] for x, y in pts[hull.vertices]]


def outline_mask(outline, w, h, grow=0.0045, soft=0.002):
    """A soft-edged picture of an outline: 1 inside, 0 outside [h, w]. It is grown by `grow` of the
    picture's width, into the display's frame, and blurred there over about `soft`."""
    import numpy as np
    try:
        from PIL import Image, ImageDraw, ImageFilter
    except ImportError:
        die("matching the cameras' light needs the Pillow package (python3 -m pip install pillow), or use --no-grade")
    p = np.array(outline) * [w, h]
    out = p - p.mean(0)
    p = p + out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9) * grow * w
    big = Image.new("L", (2 * w, 2 * h), 0)
    ImageDraw.Draw(big).polygon([(2 * float(x), 2 * float(y)) for x, y in p], fill=255)
    return np.asarray(big.filter(ImageFilter.GaussianBlur(2 * soft * w)).resize((w, h), Image.LANCZOS), np.float32) / 255


def measure_light(cam, stretch, a):
    """What one steady stretch of a camera looks like: {"outline", "wall" (the wall round the display),
    "white" (of the display), "black", "middle", "bright", "pictures"}, colours as [r, g, b] 0 to 1. Cached."""
    import numpy as np
    from scipy import ndimage
    t0, t1 = stretch
    files = [f for f in cam["files"] if f["e1"] > t0 and f["e0"] < t1]
    key = hashlib.sha1(json.dumps(["light1", t0, t1, cam.get("box"), [[f["file"], f["offset"], f["rate"]] for f in files]]).encode()).hexdigest()[:16]
    memo = os.path.join(a.cache, f"light-{key}.json")
    if os.path.isfile(memo):
        with open(memo) as fh:
            return json.load(fh)
    n = int(min(max((t1 - t0) / 20, 4), 12))
    pics = []
    for k in range(n):
        te = t0 + (t1 - t0) * (k + 0.5) / n
        f = next((f for f in files if f["e0"] <= te < f["e1"]), None)
        if f:
            if "copy" not in f:
                f["copy"] = (viewing_copy(f, a.proxy) or (None,))[0]
            p = small_picture(f, (te - f["offset"]) / f["rate"], f["copy"])
            if p is not None:
                pics.append(p)
    if len(pics) < 2:
        return None
    x = np.array(pics)
    flat = x.reshape(-1, 3)
    out = {"outline": display_outline(x, cam["box"]) if cam.get("box") else None, "pictures": len(x),
           "middle": np.median(flat, axis=0).tolist(), "bright": np.percentile(flat, 95, axis=0).tolist()}
    room = np.ones((LH, LW), bool)
    if out["outline"]:
        inside = outline_mask(out["outline"], LW, LH, 0, 0.001) > 0.5
        near = ndimage.binary_dilation(inside, iterations=round(0.019 * LW))         # the display's own dark frame
        room = ~near
        ring = ndimage.binary_dilation(near, iterations=round(0.065 * LW)) & room
        walls = np.array([np.median(p[ring], axis=0) for p in x])
        out["wall"] = np.median(walls, axis=0).tolist()
        level = walls @ np.array(LUMA)
        out["wall_range"] = [float(level.min()), float(level.max())]
        out["white"] = np.percentile(x[:, inside].reshape(-1, 3), 90, axis=0).tolist()
    out["black"] = np.minimum(np.percentile(x[:, room].reshape(-1, 3), 1, axis=0), 0.03).tolist()
    os.makedirs(a.cache, exist_ok=True)
    with open(memo, "w") as fh:
        json.dump(out, fh)
    return out


def raise_to(level, black, want, gamma=1.0, most=RAISE_MOST):
    """The three exponents that bring a colour `level` to `want`. When that would raise a colour more than
    `most`, all aim lower together, so the colour stays right; a camera that is brighter already is not darkened."""
    import numpy as np
    level, black, want, most = (np.array(v, float) for v in (level, black, want, most))
    q = np.clip((level - black) / (1 - black), 1e-3, 0.98)
    k = lambda s: np.log(1 - np.clip(want * s, 1e-3, 0.98) ** (1 / gamma)) / np.log(1 - q)
    s = 1.0
    while (k(s) > most).any() and s > 0.05:
        s *= 0.98
    while (k(s) < 1).any() and s * want.max() < 0.97 and not (k(s * 1.02) > most).any():
        s *= 1.02
    return [round(float(v), 3) for v in np.clip(k(s), 1.0, most)]


def match_light(cams, shots, a, notes):
    """Measure every steady stretch that is shown and give each camera its "grade": a list of
    {"t0", "t1", "outline", "room": {"black", "raise", "gamma"}, "screen": {"raise"} or None, "measured"}."""
    import numpy as np
    from concurrent.futures import ThreadPoolExecutor
    real = [c for c in cams if c["kind"] == "camera"]
    jobs = []
    for c in real:
        on = [(s["t0"], s["t1"]) for s in shots if "hold" not in s and any(l["source"] == c["name"] for l in s["layers"])]
        jobs += [(c, st) for st in c["steady"] if any(x < st[1] and y > st[0] for x, y in on)]
    with ThreadPoolExecutor(max_workers=max(1, a.jobs)) as pool:
        seen = list(pool.map(lambda j: measure_light(*j, a), jobs))
    lum = lambda v: float(np.dot(v, LUMA))
    found = [(c, st, m) for (c, st), m in zip(jobs, seen) if m]
    walls = defaultdict(list)
    for c, st, m in found:
        if m.get("wall"):
            walls[c["name"]].append((st[1] - st[0], m))
    typical = lambda name, k: np.array(max(walls[name], key=lambda w: w[0])[1][k])          # its longest stretch
    # the wall's colour: as the best lit camera sees it. The display's: as the camera sees it that it fills most
    best = max(walls, key=lambda n: lum(typical(n, "wall")), default=None)
    area = {c["name"]: c.get("display_area") or 0 for c in real}
    clear = max(walls, key=lambda n: area[n], default=None)
    wall = typical(best, "wall") / lum(typical(best, "wall")) * a.grade_level if best else None
    white = np.minimum(typical(clear, "white"), 0.97) if clear else None
    for c in real:
        grade = []
        for cc, st, m in found:
            if cc is not c:
                continue
            g = {"t0": round(st[0], 3), "t1": round(st[1], 3), "outline": m["outline"], "screen": None, "measured": m}
            if m.get("wall"):
                room = raise_to(m["wall"], m["black"], wall, ROOM_GAMMA)
                own = np.minimum(m["white"], 0.97)
                if c["name"] != clear and np.abs(own / own.max() - white / white.max()).max() > 0.05:
                    g["screen"] = {"raise": [round(float(v), 3) for v in np.clip(np.log(1 - white) / np.log(1 - own), 1, SCREEN_MOST)]}
                lo, hi = m["wall_range"]
                if hi > 1.35 * lo:
                    notes.append(f"camera {c['name']}: the light on the wall changes from {lo:.2f} to {hi:.2f} during "
                                 f"{mmss(st[0])} to {mmss(st[1])}; it gets one setting, so the change stays visible")
            else:
                # no display to go by: bring the middle of the picture up, less when much of it is bright already.
                # A stretch of a camera that has one elsewhere (display switched off) keeps that setting, below
                mid, bright = lum(m["middle"]), lum(m["bright"])
                aim = a.grade_level * (0.6 if bright < 0.9 else 0.5)
                room = [round(float(v), 3) for v in [min(raise_to([mid] * 3, m["black"], [aim] * 3, ROOM_GAMMA)[0], 3.0)] * 3]
                if c["name"] in walls:
                    room = None
            g["room"] = room and {"black": [round(float(v), 4) for v in m["black"]], "raise": room, "gamma": ROOM_GAMMA}
            g["measured"] = {k: ([round(float(x), 4) for x in v] if isinstance(v, list) else v) for k, v in m.items() if k != "outline"}
            grade.append(g)
        for g in grade:
            if g["room"] is None:                  # as in the nearest stretch that could be measured
                g["room"] = min((o for o in grade if o["room"]), key=lambda o: abs(o["t0"] - g["t0"]))["room"]
        c["grade"] = grade
    for c in real:
        if c.get("grade"):
            r = [g["room"]["raise"][1] for g in c["grade"]]
            notes.append(f"light: camera {c['name']}: room raised {min(r):.1f} to {max(r):.1f} times in {len(r)} stretches"
                         + (", display kept as filmed" if c["name"] == clear else
                            f", display colour matched to camera {clear}" if any(g["screen"] for g in c["grade"]) else ""))


def grade_at(src, te):
    """The grade of a camera at an event time: that of its steady stretch. Where the camera moves, the
    display's outline would not fit, so there the nearest stretch's room setting is used without one."""
    grade = src.get("grade")
    if not grade:
        return None
    g = min(grade, key=lambda g: max(g["t0"] - te, te - g["t1"], 0.0))
    return g if g["t0"] - 1 <= te <= g["t1"] + 1 else {**g, "outline": None, "screen": None}


def apply_grade(rgb, g, mask):
    """The grade worked out with numpy, for a picture [h, w, 3] of 0 to 1 (what the render does in ffmpeg)."""
    import numpy as np
    b, k = np.array(g["room"]["black"]), np.array(g["room"]["raise"])
    room = (1 - (1 - np.clip((rgb - b) / (1 - b), 0, 1)) ** k) ** g["room"]["gamma"]
    if mask is None:
        return room
    screen = 1 - (1 - rgb) ** np.array(g["screen"]["raise"]) if g["screen"] else rgb
    return room + (screen - room) * mask[..., None]


def grade_chains(g, f, given, made, mask):
    """Filter text that grades the frames [given] of camera file f into [made]; `mask` is the input
    number of the display's mask picture, or None. Worked at 12 bits, so the lifted shadows stay smooth."""
    m = matrix_of(f)
    rgb = f"scale=in_color_matrix={m}:in_range=tv,format=gbrp12le"
    back = f"scale=out_color_matrix={m}:out_range=tv,format=yuv420p"
    r = g["room"]
    room = "lutrgb=" + ":".join(f"{c}='maxval*pow(1-pow(1-clip((val/maxval-{b:.4f})/{1 - b:.4f},0,1),{k:.3f}),{r['gamma']:.3f})'"
                                for c, b, k in zip("rgb", r["black"], r["raise"]))
    if mask is None:
        return [f"[{given}]format=yuv420p10le,{DENOISE},{rgb},{room},{back}[{made}]"]
    screen = "" if not g["screen"] else ",lutrgb=" + ":".join(f"{c}='maxval*(1-pow(1-clip(val/maxval,0,1),{k:.3f}))'"
                                                              for c, k in zip("rgb", g["screen"]["raise"]))
    return [f"[{given}]split[{made}a][{made}b]", f"[{made}a]{rgb}{screen}[{made}s]",
            f"[{made}b]format=yuv420p10le,{DENOISE},{rgb},{room}[{made}r]", f"[{mask}:v:0]format=gray,format=gbrp12le[{made}m]",
            f"[{made}r][{made}s][{made}m]maskedmerge,{back}[{made}]"]


def mask_file(g, f, folder):
    """The display's mask as a picture file, made once. Returns its path, or None for a grade without an outline."""
    if not g["outline"]:
        return None
    from PIL import Image
    key = hashlib.sha1(json.dumps([g["outline"], f["width"], f["height"], "m1"]).encode()).hexdigest()[:12]
    path = os.path.join(folder, f"mask-{key}.png")
    if not os.path.isfile(path):
        Image.fromarray((outline_mask(g["outline"], f["width"], f["height"]) * 255).round().astype("uint8")).save(path + ".part.png")
        os.replace(path + ".part.png", path)
    return path


# ----------------------------------------------------------------------------------------------
# edges: where the talk begins and ends, and breaks in it
# ----------------------------------------------------------------------------------------------

HELLO = re.compile(r"\b(hello|hi|welcome|good (morning|afternoon|evening))\b", re.I)
THANKS = re.compile(r"\b(thank you|thanks|good ?bye|good night)\b", re.I)


def load_words(path):
    """[(start, end, word)] in event time from speech-to-text ({"words": [...]} or {"segments": [{"words": [...]}]})."""
    with open(path) as f:
        j = json.load(f)
    ws = j.get("words") or [w for s in j.get("segments", []) for w in s.get("words", [])]
    return sorted((float(w["start"]), float(w["end"]), str(w.get("word", w.get("text", ""))).strip()) for w in ws)


def sentences(words, gap=1.0):
    """Words joined into sentences: [(start, end, text)]. A full stop or a pause of `gap` seconds ends one."""
    out = []
    for a, b, w in words:
        if out and not re.search(r"[.?!]$", out[-1][2]) and a - out[-1][1] < gap:
            out[-1] = (out[-1][0], max(b, out[-1][1]), out[-1][2] + " " + w)
        else:
            out.append((a, b, w))
    return out


def talk_start(words):
    """(event time, why) at which the talk begins, or None. The first stretch of speech that goes on for
    30 seconds without a 2 second break; in its first 30 seconds, the sentence that greets the audience."""
    spans = []
    for a, b, _ in words:
        if spans and a - spans[-1][1] < 2.0:
            spans[-1][1] = max(b, spans[-1][1])
        else:
            spans.append([a, b])
    first = next((s for s in spans if s[1] - s[0] >= 30), None)
    if not first:
        return None
    for a, b, text in sentences([w for w in words if first[0] - 0.01 <= w[0] < first[0] + 30]):
        if HELLO.search(text):
            return a - 0.2, "the greeting"
    return first[0] - 0.2, "speech that goes on begins"


def display_dark(cam, a):
    """Event time at which the display this camera sees goes dark for good near the end of its recording, or None."""
    import numpy as np
    from concurrent.futures import ThreadPoolExecutor
    last = cam["recorded"][-1]
    x, y, w, h = cam["box"]

    def lit(te):
        f = next((f for f in cam["files"] if f["e0"] <= te < f["e1"]), None)
        if not f:
            return None
        if "copy" not in f:
            f["copy"] = (viewing_copy(f, a.proxy) or (None,))[0]
        p = small_picture(f, (te - f["offset"]) / f["rate"], f["copy"], 160, 90)
        if p is None:
            return None
        return float(np.percentile(p[int(y * 90):int((y + h) * 90) + 1, int(x * 160):int((x + w) * 160) + 1].max(2), 60))
    t1 = last[1] - 0.3
    with ThreadPoolExecutor(max_workers=max(1, a.jobs)) as pool:
        usual = [v for v in pool.map(lit, np.linspace(last[0] + 0.2 * (t1 - last[0]), last[0] + 0.8 * (t1 - last[0]), 9)) if v is not None]
    if len(usual) < 3:
        return None
    half = 0.5 * float(np.median(usual))
    times = np.arange(max(last[0], t1 - 600), t1, 10.0)[::-1]             # back from the end, to the last moment it was lit
    with ThreadPoolExecutor(max_workers=max(1, a.jobs)) as pool:
        seen = [(t, v) for t, v in zip(times, pool.map(lit, times)) if v is not None]
    k = next((i for i, (_, v) in enumerate(seen) if v >= half), None)
    if not k:
        return None
    on, off = float(seen[k][0]), float(seen[k - 1][0])
    while off - on > 0.2:
        mid = (on + off) / 2
        v = lit(mid)
        if v is not None and v >= half:
            on = mid
        else:
            off = mid
    return off


def talk_end(words, dark, t1):
    """(event time, why) at which the talk is over, or None: the last thanks said before the display goes
    dark (or the recording ends), if that is within ten minutes of it; else when the display goes dark."""
    limit = dark if dark is not None else t1
    said = [(a, b) for a, b, text in sentences(words) if THANKS.search(text) and limit - 600 < b <= limit]
    if said:
        return said[-1][1] + 0.6, "the last thanks" + (" before the display goes dark" if dark is not None else "")
    return (dark, "the display goes dark") if dark is not None else None


def silent_breaks(words, quiet, t0, t1, least=6.0, leave=1.0):
    """Stretches of about `least` seconds or more in which nobody speaks: no words, and the sound is down for
    nine tenths of it (so a film being played, or applause, is not one). `leave` seconds stay at either end."""
    out = []
    for (_, b, _), (a, _, _) in zip(words, words[1:]):
        if a - b < least:
            continue
        parts = [(max(p, b), min(q, a)) for p, q, *_ in quiet if q > b and p < a]
        share = lambda ps: sum(q - p for p, q in ps) / max(ps[-1][1] - ps[0][0], 1e-9)
        while len(parts) > 1 and share(parts) < 0.9:          # applause or a knock at either end is kept
            parts = max(parts[1:], parts[:-1], key=share)
        if not parts:
            continue
        x, y = parts[0][0] + leave, parts[-1][1] - leave
        if y - x >= least - 2 * leave and t0 < x and y < t1:
            out.append((x, y))
    return out


def question_time(path, words, t0, t1):
    """(start, end) of the questions after the talk, or None, from the speaker/audience marks of evmix.py
    (segments.json). People also ask during a talk, so the start is not the first question: it is the
    audience turn that best splits the event into a part where the audience talks little and a part where it
    talks much (the most likely single change of rate), if the audience then talks at least three times as
    much as before and 15 seconds in all, and if the change explains the turns clearly better than one rate
    all the way does (by a factor of e^3). The end is the audience's last words."""
    with open(path) as f:
        j = json.load(f)
    who = [(s["start"], s["end"]) for s in (j["segments"] if isinstance(j, dict) else j)
           if s.get("who") == "audience" and t0 < s["start"] < t1]
    gaps = [(p[1], q[0]) for p, q in zip(words, words[1:]) if q[0] - p[1] >= 2.0]
    if not who:
        return None
    last, best = who[-1][1], None
    for a, _ in who:
        before, after = sum(y - x for x, y in who if x < a), sum(y - x for x, y in who if x >= a)
        r0, r1 = (before + 1.0) / max(a - t0, 1.0), after / max(last - a, 30.0)
        if after >= 15 and r1 >= 3 * r0:
            n = before + 1.0 + after               # how much better than one rate all the way, per turn of mean length
            fit = ((before + 1.0) * math.log(r0) + after * math.log(r1) - n * math.log(n / max(last - t0, 1.0))) * len(who) / n
            if fit > 3.0 and (best is None or fit > best[0]):
                best = (fit, a)
    if best is None:
        return None
    a = best[1]                                    # both edges go to where speech starts again after a pause
    return (next((q for p, q in gaps if p - 1 <= a < q), a) - 0.3,
            max((q for p, q in gaps if last - 15 < q <= last), default=last + 0.6) - 0.3)


# ----------------------------------------------------------------------------------------------
# plan: the shot list
# ----------------------------------------------------------------------------------------------

def clock_time(text):
    """Seconds from "83.5", "1:23.5" or "1:02:03"."""
    t = 0.0
    for part in str(text).split(":"):
        t = t * 60 + float(part)
    return t


def mmss(t):
    return f"{int(t // 60)}:{t % 60:05.2f}"


def load_event(path, notes, use_picture=True):
    """Camera files of an evsync timeline, each with its clock and the event time it covers. The clock is set
    by sound, which takes time to reach a camera's microphone; where the timeline says how much later
    a camera's pictures are to be shown for that ("picture": {"offset"}), it is added to the clock here."""
    with open(path) as f:
        ev = json.load(f)
    files = []
    for c in ev["cameras"]:
        v = c.get("video")
        if not v or c["file"] == ev.get("reference"):
            continue
        clock = c.get("in_recording") or (c["sync"] if c.get("sync", {}).get("ok") else None)
        if not clock:
            notes.append(f"{os.path.basename(c['file'])}: not on the event clock, left out")
            continue
        vs = c["video_start"] if c.get("video_start") is not None else (c.get("start") or 0.0)
        st = c["start"] if c.get("start") is not None else vs
        vd = c["duration"] - (vs - st)
        r, o = clock["rate"], clock["offset"]
        shift = float((c.get("picture") or {}).get("offset") or 0.0) if use_picture else 0.0
        o += shift
        files.append({"file": c["file"], "rate": r, "offset": o, "picture_offset": shift, "start": st, "video_start": vs, "duration": c["duration"],
                      "video_duration": vd, "interlaced": v.get("field_order") in ("tt", "bb", "tb", "bt"),
                      "fps": v.get("avg_frame_rate"), "width": v["width"], "height": v["height"],
                      "e0": r * vs + o, "e1": r * (vs + vd) + o})
    if use_picture:
        known = sum(bool((c.get("picture") or {}).get("measured")) for c in ev["cameras"])
        said = sorted({round(f["picture_offset"] * 1000, 1) for f in files})
        notes.append(f"pictures against sound: {known} files have a measured offset, {said[0]:+.1f} to {said[-1]:+.1f} ms; used" if known and files else
                     "pictures against sound: the timeline has no picture offsets, cameras are placed by sound alone")
    return ev, files


def group_cameras(files):
    """Files -> cameras. Numbered files of one folder with the same picture format are one camera,
    unless they overlap in time. Named A, B, C... by how much each recorded."""
    cam = cameras_of(f["file"] for f in files)
    groups = defaultdict(list)
    for f in files:
        groups[(cam[f["file"]], f["width"], f["height"], f["fps"], f["interlaced"])].append(f)
    cams = []
    for g in groups.values():
        g.sort(key=lambda f: f["e0"])
        lanes = []
        for f in g:
            lane = next((l for l in lanes if l[-1]["e1"] <= f["e0"] + 1.0), None)
            if lane is None:
                lanes.append([f])
            else:
                lane.append(f)
        cams += lanes
    cams.sort(key=lambda g: -sum(f["e1"] - f["e0"] for f in g))
    return [{"name": chr(65 + i) if i < 26 else f"CAM{i}", "kind": "camera", "files": g} for i, g in enumerate(cams)]


def cut_out(spans, holes):
    """Spans with the holes removed."""
    out = []
    for a, b in spans:
        parts = [(a, b)]
        for h0, h1 in holes:
            parts = [q for p0, p1 in parts for q in ((p0, min(p1, h0)), (max(p0, h1), p1)) if q[1] - q[0] > 1e-6]
        out += parts
    return sorted(out)


def look_at_cameras(cams, a, notes):
    """Fill in, per camera: recorded, moving and steady stretches (event time), slide changes, display box."""
    from concurrent.futures import ThreadPoolExecutor
    files = [f for c in cams for f in c["files"]]

    def look(f):
        try:
            return analyse(f, a.proxy, a.cache, a.pan_speed)
        except Exception as e:                     # keep what the other files gave; say so at the end
            return e
    with ThreadPoolExecutor(max_workers=max(1, a.jobs)) as pool:       # ffmpeg does the decoding
        looks = dict(zip((f["file"] for f in files), pool.map(look, files)))
    bad = [f"{os.path.basename(k)}: {v}" for k, v in looks.items() if isinstance(v, Exception)]
    if bad:
        die("could not look at " + "; ".join(bad))
    for c in cams:
        rec, moving, steps, boxes = [], [], [], []
        for f in c["files"]:
            look = looks[f["file"]]
            ev = lambda t, f=f: f["rate"] * t + f["offset"]
            if rec and abs(rec[-1][1] - f["e0"]) < 0.5:          # the recording runs on in the next file
                rec[-1][1] = f["e1"]
            else:
                rec.append([f["e0"], f["e1"]])
            moving += [(ev(x), ev(y)) for x, y in look["moving"]]
            steps += [ev(t) for t in look["steps"]]
            if look["box"]:
                boxes.append((len(look["steps"]), look["box"], look.get("area", 0.0)))
            f["looked_at"] = look["from"]
        c["recorded"] = [tuple(r) for r in rec]
        c["moving"] = sorted(moving)
        c["steady"] = cut_out(c["recorded"], c["moving"])
        c["steps"] = sorted(steps)
        c["box"] = [round(float(v), 4) for v in max(boxes)[1]] if boxes else None
        c["display_area"] = max(boxes)[2] if boxes else 0.0
        took = sum(b - x for x, b in c["recorded"])
        notes.append(f"camera {c['name']}: {len(c['files'])} files, recorded {took / 60:.1f} min, "
                     f"moving {sum(b - x for x, b in c['moving']) / 60:.1f} min in {len(c['moving'])} stretches, "
                     f"{len(c['steps'])} slide changes seen"
                     + (f", display at {[round(v, 2) for v in c['box']]} filling {c['display_area']:.0%} of the picture"
                        if c["box"] else ""))


def load_slides(path, notes):
    """Slide timeline from another tool: a list (or {"slides"|"timeline"|"segments": list}) of entries
    with a start time ("t0", "start" or "t", event seconds) and an image ("image_path", "image", "file"
    or "path"; a bare name is looked for in the timeline's "deck" folder and beside the file).
    An entry whose "kind" says that nothing was on show ("blank", "unseen") or that it was seen for a
    moment only ("brief") is not a slide change. Returns [{"t": seconds, "image": path or None}] in
    time order."""
    with open(path) as f:
        j = json.load(f)
    base = os.path.dirname(os.path.abspath(path))
    top = j if isinstance(j, dict) else {}
    if isinstance(j, dict):
        j = next((j[k] for k in ("slides", "timeline", "segments", "shown") if k in j), [])
    folder = top.get("deck") or top.get("images") or top.get("folder")
    more = None                                    # where slides that are not pages of the deck were saved
    if isinstance(folder, dict):
        folder, more = folder.get("folder"), folder.get("extra_folder")
    out, empty = [], 0
    for e in j:
        if not isinstance(e, dict):
            continue
        if e.get("kind") in ("blank", "unseen", "brief"):
            empty += 1
            continue
        t = next((e[k] for k in ("t0", "start", "t", "time") if k in e), None)
        img = next((e[k] for k in ("image_path", "image", "file", "path") if e.get(k)), None)
        if t is None:
            continue
        if img and not os.path.isabs(img):
            img = next((p for p in (os.path.join(d, img) for d in (folder, more, base) if isinstance(d, str))
                        if os.path.isfile(p)), img)
        out.append({"t": float(t), "image": img})
    out.sort(key=lambda s: s["t"])
    keep = [s for i, s in enumerate(out) if i == 0 or s["image"] != out[i - 1]["image"] or s["image"] is None]
    notes.append(f"slides: {len(keep)} changes from {os.path.basename(path)}"
                 + (f", {empty} entries with nothing on show left out" if empty else "")
                 + ("" if all(s["image"] for s in keep) else " (some without an image)"))
    return keep


DATE = re.compile(r"\b(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.? +\d{1,2},? +\d{4}\b")


def title_lines(folder):
    """Opening title from text lying in the event folder: the heading on the first page of a PDF
    (needs pdftotext), the first line of a text file as the by-line, and a line carrying a date."""
    byline, head, date = None, None, None
    for p in sorted(glob.glob(os.path.join(folder, "*.txt")) + glob.glob(os.path.join(folder, "*.md"))):
        try:
            with open(p, errors="replace") as f:
                first = next((l.strip() for l in f if l.strip()), "")
        except OSError:
            continue
        if first and len(first) <= 100 and not first.lower().startswith("abstract"):
            byline = first
            break
    words = {w.lower() for w in re.findall(r"[A-Za-z]{4,}", byline or "")}
    if shutil.which("pdftotext"):
        for p in sorted(glob.glob(os.path.join(folder, "*.pdf")), key=os.path.getsize):
            r = run(["pdftotext", "-l", "1", p, "-"])
            lines = [l.strip() for l in r.stdout.decode(errors="replace").splitlines()]
            if r.returncode or not any(lines):
                continue
            para = []
            for l in lines:
                if not l and para:
                    break
                if l:
                    if words & {w.lower() for w in re.findall(r"[A-Za-z]{4,}", l)} and para:
                        break                      # the author line: the heading ends here
                    para.append(l)
                    if len(para) == (3 if words else 2):
                        break
            if para and head is None:
                head = " ".join(para)[:200]
            date = date or next((l for l in lines if DATE.search(l) and len(l) <= 80), None)
            if head:
                break
    return [x for x in (head, byline, date) if x]


def draw_length(rng, a):
    """A shot length like the measured ones: log-normal around the usual length, as unequal above it
    as `spread` says and below it so that one in ten would fall under the shortest; within the
    limits. The very short lengths are left to inserts: a drawn shot is at least a third of the usual."""
    z = rng.gauss(0, 1)
    low = math.log(a.usual_shot / a.min_shot) / 1.2816 if a.usual_shot > a.min_shot else a.spread
    length = a.usual_shot * math.exp(z * (a.spread if z > 0 else min(low, a.spread)))
    return min(max(length, a.min_shot, a.usual_shot / 3), a.max_shot)


def framing(box, max_zoom):
    """Crop [x, y, w, h] (fractions of the source) that shows a display box with a margin, zoomed
    in by no more than max_zoom. The same fraction both ways keeps the source's shape."""
    x, y, w, h = box
    cx, cy = x + w / 2, y + h / 2
    side = min(max(w * 1.12, h * 1.12, 1.0 / max_zoom), 1.0)
    return [round(min(max(cx - side / 2, 0.0), 1 - side), 4), round(min(max(cy - side / 2, 0.0), 1 - side), 4),
            round(side, 4), round(side, 4)]


def beside(box):
    """Crop [x, y, w, h] that shows the largest part of a picture with nothing of the display in it: where the
    speaker is. Beside the display it starts no lower than half way down the display, or a standing speaker
    loses the head. None if too little is left."""
    x, y, w, h = box
    side = round(max(x, 1 - x - w, y, 1 - y - h) - 0.01, 4)
    if side < 0.35:
        return None
    if side < max(x, 1 - x - w):
        return [round(1 - side, 4) if 1 - x - w >= x else 0.0, round(min(1 - side, y + h / 2), 4), side, side]
    return [round(min(max(x + w / 2 - side / 2, 0), 1 - side), 4), 0.0 if y > 1 - y - h else round(1 - side, 4), side, side]


def choose_shots(cams, slides, pauses, a, t0, t1, notes):
    """The director. Walk through the event; at each point pick what to show and for how long.
    Returns shots without transitions: {"t0", "t1", "layers", "layout", "why"}."""
    import random
    rng = random.Random(a.seed)
    centres = [(p[0] + p[1]) / 2 for p in pauses]
    half = a.dissolve / 2 + 0.25
    total = t1 - t0
    by_name = {c["name"]: c for c in cams}

    def steady_until(c, t):
        for x, y in c["steady"]:
            if x + half <= t < y - half:
                return y - half
        return None

    def recording_until(c, t):
        return next((y for x, y in c["recorded"] if x <= t < y), None)

    for c in cams:
        if "weight" not in c:                      # the caller may have set these over the whole video
            c["share"] = sum(min(y, t1) - max(x, t0) for x, y in c["steady"] if y > t0 and x < t1) / total
            c["weight"] = 1.0 if c["share"] >= 0.5 else 0.5
    mains = [c for c in cams if c["weight"] >= 1] or cams[:1]
    with_display = [c for c in mains if c.get("box")]
    # the display seen head-on fills more of the picture than its frame seen from the side
    slide_cam = max(with_display, key=lambda c: c.get("display_area") or c["box"][2] * c["box"][3]) if with_display else None
    have_images = bool(slides) and all(s["image"] for s in slides) and a.slide_layout != "camera"
    if not slides and slide_cam:                   # nothing from the slides tool: what the camera saw change
        slides = [{"t": t, "image": None} for t in slide_cam["steps"]]
        notes.append(f"slide changes: none supplied, using the {len(slides)} seen by camera {slide_cam['name']}")
    slides = [s for s in slides if t0 <= s["t"] < t1]
    # stretches in which the slide is to be on screen: from each change for the reading time
    blocks = []
    for s in slides:
        if blocks and s["t"] - blocks[-1][1] < a.min_shot:
            blocks[-1][1] = s["t"] + a.slide_hold
            blocks[-1][2].append(s)
        else:
            blocks.append([s["t"], s["t"] + a.slide_hold, [s]])
    for b in blocks:
        b[1] = min(b[1], t1)
    shown = Counter()
    # a camera that was moved about was pointed at something on purpose: each of its steady
    # stretches is wanted once as an insert [opens, closes, camera]
    edge = 0.4                                     # an insert may be cut in: it needs little room either side
    inserts = sorted(((x + edge, y - edge, c) for c in cams if c["weight"] < 1 for x, y in c["steady"]
                      if y - x - 2 * edge >= a.insert_min and x < t1 and y > t0), key=lambda i: i[:2])
    last_insert = -1e9
    shots, last, t = [], None, t0
    cam_layer = lambda c, crop=None: {"source": c["name"], "crop": crop or [0, 0, 1, 1], "place": [0, 0, 1, 1]}

    def pick(t, avoid):
        """Camera for a speaker shot at t: (camera, steady until, why) or None."""
        cands = [(c, steady_until(c, t)) for c in cams]
        cands = [(c, u) for c, u in cands if u is not None and u - t >= min(a.min_shot, t1 - t)]
        if not cands:
            return None
        pool = [cu for cu in cands if cu[0]["name"] != avoid] or cands
        if t1 - t < 2 * a.min_shot:                # no room for two shots: one that can run to the end
            pool = [cu for cu in cands if cu[1] >= t1 - 1e-6] or pool
        elapsed = max(t - t0, 1.0)
        wsum = sum(c["weight"] for c, _ in pool)
        c, u = max(pool, key=lambda cu: cu[0]["weight"] / wsum * elapsed - shown[cu[0]["name"]])
        return c, u, ("speaker: the camera least seen so far" if len(pool) > 1 else
                      "speaker: the other steady camera" if len(cands) > 1 else "speaker: the only steady camera")

    def speaker_with_slide(t):
        """(layer, steady until) of the camera to set in beside a slide image: not the one that is framed on the
        display, and of its picture the part without the display."""
        cands = [(c, steady_until(c, t)) for c in mains if c is not slide_cam]
        cands = [(c, u) for c, u in cands if u is not None and u - t >= min(a.min_shot, t1 - t)]
        if cands:
            c, u = max(cands, key=lambda cu: cu[1])
            return cam_layer(c, beside(c["box"]) if c.get("box") else None), u
        got = pick(t, None)
        return (cam_layer(got[0]), got[1]) if got else None

    def framing_kept(c, t):
        """A camera that is on screen keeps the framing it has: two framings of one camera never meet."""
        if shots and abs(shots[-1]["t1"] - t) < 1e-6 and shots[-1]["layout"] == "full" \
                and shots[-1]["layers"][0]["source"] == c["name"]:
            return shots[-1]["layers"][0]["crop"]
        return None

    lead = 0.0 if have_images else a.cut_window    # a filmed display may come on a moment early
    turns, stay = 0, 0.0
    while t < t1 - 1e-6:
        turns += 1
        if turns > 200000:
            die(f"the shot chooser is going round in circles at {mmss(t)}: this is a fault in evdirect")
        blk = next((b for b in blocks if b[0] - lead - 1e-6 <= t < b[1] - 1.0), None)
        nxt = min((b[0] for b in blocks if b[0] - lead > t + 1e-6), default=t1)
        layers = layout = why = None
        slide_next = False                         # True: what comes next is a slide change, not an insert
        limit, fixed = t1, False                   # latest end the sources allow; True: the end may not be moved
        inserts = [i for i in inserts if i[1] - t >= a.insert_min]
        ins = next((i for i in inserts if i[0] <= t + 1e-6), None)
        if ins and not blk and t - last_insert >= a.insert_gap and nxt - t >= a.insert_min:
            inserts.remove(ins)
            last_insert, limit = t, ins[1]
            end = min(t + a.insert_len, limit, nxt if nxt - t < a.insert_len + a.min_shot else t1)
            layers, layout = [cam_layer(ins[2])], "full"
            why = "insert: a steady stretch of a camera that was moved about"
        else:                                      # the next insert is a reason to end a shot, like the next slide
            opens = min([t1] + [i[0] for i in inserts if i[0] > t + 1e-6 and i[0] - last_insert >= a.insert_gap])
            early = lead if nxt <= opens else 0.0  # a slide may come on a moment early, an insert may not
            slide_next = nxt <= opens
            nxt = min(nxt, opens)
            if shots and not blk and nxt < t1 and nxt - t < a.min_shot:
                # too little room for a shot before the next slide or insert: stay on the last picture
                prev = shots[-1]
                lim = min([steady_until(by_name[l["source"]], t - 1e-3) or t for l in prev["layers"]
                           if l["source"] in by_name] or [t1])
                if lim >= nxt:
                    end, _ = snap(nxt, max(nxt - early, t + 0.01), min(lim, nxt + a.cut_window), pauses, centres)
                    end = max(end, nxt - early, t + 0.01)
                    for l in prev["layers"]:
                        if l["source"] in by_name:
                            shown[l["source"]] += end - t
                    prev["t1"] = t = end
                    continue
        if layers:
            pass
        elif blk and have_images:
            # one shot per slide, so the image changes when the slide does
            s = max((s for s in blk[2] if s["t"] <= t + 1e-6), key=lambda s: s["t"], default=blk[2][0])
            later = [x["t"] for x in blk[2] if x["t"] > t + 1e-6]
            end, fixed = min(later[0] if later else blk[1], t1), bool(later)
            img = {"source": "slides", "image": s["image"], "place": [0, 0, 1, 1]}
            got = speaker_with_slide(t) if a.slide_layout in ("inset", "side", "speaker-inset") else None
            if got:
                limit = got[1]
                fixed = fixed and end <= limit
                end = min(end, limit)
            if got and a.slide_layout == "inset":
                layers, layout = [{**got[0], "crop": [0, 0, 1, 1]}, {**img, "place": INSET}], "pip"
            elif got and a.slide_layout == "speaker-inset":
                layers, layout = [img, {**got[0], "place": [0.74, 0.73, 0.25, 0.25]}], "pip"
            elif got and a.slide_layout == "side":
                layers, layout = [{**img, "place": [0.005, 0.14, 0.72, 0.72]},
                                  {**got[0], "place": [0.735, 0.36, 0.26, 0.26]}], "side"
            else:
                layers, layout = [img], "full"
            why = "slide changed: the slide itself, for the reading time"
        elif blk and slide_cam and (steady_until(slide_cam, t) or t) - t >= min(a.min_shot, blk[1] - t):
            limit = steady_until(slide_cam, t)
            if not (shots and abs(shots[-1]["t1"] - t) < 1e-6 and shots[-1]["layers"][0]["source"] == slide_cam["name"]):
                stay = t + draw_length(rng, a)     # a new shot: it runs its own length, and at least the reading time
            end = min(max(blk[1], stay), limit, t1)
            crop = framing_kept(slide_cam, t) or (framing(slide_cam["box"], a.max_zoom) if a.max_zoom > 1.001 else None)
            layers, layout = [cam_layer(slide_cam, crop)], "full"
            why = "slide changed: the camera that sees the display best" + (", framed on it" if crop else "")
        if layers is None and slide_cam and not have_images and nxt < t1 and (steady_until(slide_cam, t) or t) >= nxt \
                and (nxt - t < max(a.min_shot, a.usual_shot / 2) if last == slide_cam["name"] else
                     slide_next and nxt - t < a.min_shot):
            # the next slide (or insert) is near: no short trip to another camera and back; and no
            # sliver of another camera just before a slide: the camera that shows it comes on at once
            end, limit = nxt, steady_until(slide_cam, t)
            layers, layout = [cam_layer(slide_cam, framing_kept(slide_cam, t))], "full"
            why = "speaker: the next slide is near, the camera that sees the display " + \
                  ("stays on" if last == slide_cam["name"] else "comes on now")
        if layers is None:
            got = pick(t, last)
            if got is None:
                # nothing steady: the least bad picture, until something steady turns up
                rec = [(c, recording_until(c, t)) for c in cams]
                rec = [(c, u) for c, u in rec if u is not None]
                step = t + 1.0
                while step < t1 and pick(step, None) is None:
                    step += 1.0
                if rec:
                    c, u = max(rec, key=lambda cu: cu[1])
                    end, layers, layout = min(u, step, t1), [cam_layer(c)], "full"
                    why = "RULE BROKEN: no steady camera here, this one was at least recording"
                else:
                    end, layers, layout = min(step, t1), [{"source": "title", "place": [0, 0, 1, 1]}], "full"
                    why = "no camera was recording: the title card stands in"
                fixed = True
                notes.append(f"{mmss(t)} to {mmss(end)}: {why}")
            else:
                c, limit, why = got
                end = min(t + draw_length(rng, a), limit, t1)
                if nxt - end < a.min_shot:         # do not leave a sliver before the next slide or insert
                    end = min(nxt, limit)
                if t1 - end < a.min_shot:          # nor at the very end
                    end = t1 if limit >= t1 else max(min(end, t1 - a.min_shot), min(t + a.min_shot, end))
                layers, layout = [cam_layer(c, framing_kept(c, t))], "full"
        # cut in a pause, but never past what the sources allow
        if end < t1 - 1e-6 and not fixed:
            early = a.cut_window if not (have_images and abs(end - nxt) < 1e-6) else 0.0
            end, _ = snap(end, max(t + min(a.min_shot, end - t), end - early), min(limit, t1, end + a.cut_window),
                          pauses, centres)
        end = max(end, t + 0.5)
        for l in layers:
            if l["source"] in by_name:
                shown[l["source"]] += end - t
        key = json.dumps(layers, sort_keys=True)
        if shots and shots[-1]["key"] == key and abs(shots[-1]["t1"] - t) < 1e-6:
            shots[-1]["t1"] = end                  # the same picture carries on
        else:
            shots.append({"t0": t, "t1": end, "layout": layout, "layers": layers, "why": why, "key": key})
        last = layers[0]["source"] if layers[0]["source"] in by_name else None
        t = end
    return shots, slide_cam, half


INSET = [0.0089, 0.0713, 0.5297, 0.5296]         # where the measured projects put an inset


def cmd_plan(a):
    notes = []
    if a.style:                                    # defaults from the measured projects
        with open(a.style) as f:
            st = json.load(f).get("edited") or {}
        pick = lambda cur, d, k: (st.get(d) or {}).get(k) if cur is None and (st.get(d) or {}).get(k) else cur
        a.min_shot = pick(a.min_shot, "video_shot_s", "p10")
        a.usual_shot = pick(a.usual_shot, "video_shot_s", "median")
        a.max_shot = pick(a.max_shot, "video_shot_s", "p90")
        q = st.get("video_shot_s") or {}
        if a.spread is None and q.get("p90") and q.get("median"):      # how unequal the measured shots are
            a.spread = round(min(max(math.log(q["p90"] / q["median"]) / 1.2816, 0.5), 1.5), 2)
        a.slide_hold = pick(a.slide_hold, "still_shot_s", "median")
        into = st.get("into") or {}
        if a.dissolve is None:
            a.dissolve = (st.get("dissolve_s") or {}).get("median") if into.get("dissolve", 0) >= into.get("cut", 0) else 0.0
        notes.append(f"defaults measured from {st.get('projects')} edited projects ({os.path.basename(a.style)})")
    for k, v in (("min_shot", 8.0), ("usual_shot", 32.0), ("max_shot", 200.0), ("slide_hold", 17.0), ("dissolve", 1.5),
                 ("spread", 0.9)):
        if getattr(a, k) is None:
            setattr(a, k, v)
    w, h = (int(x) for x in a.size.lower().split("x"))
    num, den = (int(x) for x in (a.fps.split("/") + ["1"])[:2])
    fps = num / den
    a.cache = a.cache or os.path.splitext(os.path.abspath(a.output))[0] + ".cache"

    ev, files = load_event(a.event, notes, a.picture_offsets)
    if not files:
        die("no camera file in the timeline is on the event clock")
    cams = group_cameras(files)
    for spec in a.virtual or []:                   # NAME=FILE[,offset=S][,rate=R]: a camera rendered from the 3D rebuild
        name, rest = spec.split("=", 1)
        path, *kv = rest.split(",")
        opt = dict(x.split("=", 1) for x in kv)
        p = probe(path)
        if not p or "video" not in p:
            die(f"--virtual: cannot read {path}")
        r, o, vs = float(opt.get("rate", 1)), float(opt.get("offset", 0)), float(p["video"].get("start_time") or 0)
        cams.append({"name": name, "kind": "virtual", "render": opt.get("render", "rendered from the 3D rebuild"),
                     "files": [{"file": os.path.abspath(path), "rate": r, "offset": o, "start": p["start"], "video_start": vs,
                                "duration": p["duration"], "video_duration": p["duration"] - (vs - p["start"]),
                                "interlaced": p["video"].get("field_order") in ("tt", "bb", "tb", "bt"),
                                "fps": p["video"]["avg_frame_rate"], "width": p["video"]["width"], "height": p["video"]["height"],
                                "e0": r * vs + o, "e1": r * (vs + p["duration"] - (vs - p["start"])) + o}]})
    look_at_cameras(cams, a, notes)

    # sound: the mix if given, else the reference recording
    # the reference recorder's channels are unlabelled microphones: play their sum on both sides
    audio = {"file": ev["reference"], "rate": 1.0, "offset": 0.0, "mix": "mono"}
    if a.audio:
        path, *kv = a.audio.split(",")
        opt = dict(x.split("=", 1) for x in kv)
        audio = {"file": os.path.abspath(path), "rate": float(opt.get("rate", 1)), "offset": float(opt.get("offset", 0)),
                 "mix": opt.get("mix", "keep")}
    ap = probe(audio["file"])
    if not ap or "audio" not in ap:
        die(f"cannot read sound from {audio['file']}")
    a_end = audio["rate"] * ap["duration"] + audio["offset"]

    # from when the last of the main cameras was rolling to when the first of them stopped
    half = a.dissolve / 2 + 0.25
    rec0 = min(x for c in cams for x, _ in c["recorded"])
    rec1 = max(y for c in cams for _, y in c["recorded"])
    mains = [c for c in cams if sum(y - x for x, y in c["recorded"]) >= 0.5 * (rec1 - rec0)] or cams
    span = lambda cs, first, last: (first(min(x for x, _ in c["steady"] or c["recorded"]) for c in cs),
                                    last(max(y for _, y in c["steady"] or c["recorded"]) for c in cs))
    t0, t1 = span(mains, max, min)
    if t1 - t0 < 0.5 * (rec1 - rec0):              # the main cameras hardly overlap: anything recorded
        t0, t1 = span(cams, min, max)
    elif len(mains) > 1:
        notes.append(f"shown: {mmss(t0)} to {mmss(t1)} of the event, while all of cameras "
                     f"{', '.join(c['name'] for c in mains)} were recording (--start and --end change this)")
    t0, t1 = max(audio["offset"], t0 + half), min(a_end, t1 - half)
    words = load_words(a.words) if a.words else []
    edges, left_out, could_go = {}, [], []
    if words:                                      # the talk may begin before the last main camera was rolling
        first = min(x for c in mains for x, _ in c["steady"] or c["recorded"]) + half
        begin = talk_start([w for w in words if w[0] >= first - 10])
        if begin:
            edges["start"] = begin
            if first <= begin[0] < t0:
                t0 = max(begin[0], audio["offset"])
                notes.append(f"start moved back to {mmss(t0)}: {begin[1]}, and a main camera was steady by then")
        dark = [d for d in (display_dark(c, a) for c in mains if c.get("box")) if d is not None]
        finish = talk_end(words, min(dark) if dark else None, t1)
        if dark:
            notes.append(f"the display goes dark for good at {mmss(min(dark))}")
        if finish:
            edges["end"] = finish
    if a.tight and not words:
        die("--tight needs --words (words with times, from evwords.py)")
    if a.start is not None:
        t0 = max(t0, clock_time(a.start))
    if a.end is not None:
        t1 = min(t1, clock_time(a.end))
    if t1 - t0 < 1:
        die("nothing to show between the chosen start and end")

    if a.cuts:
        pauses = [p for p in load_cuts(a.cuts) if t0 <= p[0] <= t1]
        notes.append(f"cut points: {len(pauses)} from {os.path.basename(a.cuts)}"
                     + (f", {sum(p[2] >= 0.99 for p in pauses)} of them full stops with a pause" if any(p[2] for p in pauses) else ""))
    else:
        pauses = speech_pauses(ev["reference"], t0, t1)
        notes.append(f"cut points: {len(pauses)} pauses found from the sound level of the reference recording")
    slides = load_slides(a.slides, notes) if a.slides else []

    # stretches to leave out (--drop), their edges moved into pauses
    keep = [(t0, t1)]
    centres = [(p[0] + p[1]) / 2 for p in pauses]
    if words:
        quiet = speech_pauses(audio["file"], t0, t1, audio["rate"], audio["offset"])
        for x, y in silent_breaks(words, quiet, t0, t1):
            could_go.append([x, y, "a break: nobody speaks"])
    if "start" in edges and edges["start"][0] > t0 + 1:
        could_go.append([t0, edges["start"][0], "before the talk: " + edges["start"][1]])
    if "end" in edges and t0 < edges["end"][0] < t1 - 1:
        could_go.append([edges["end"][0], t1, "after the talk: " + edges["end"][1]])
    if a.segments and words:
        q = question_time(a.segments, words, t0, min(t1, edges["end"][0] if "end" in edges else t1))
        if q:
            could_go.append([*q, "questions from the audience"])
    for spec in a.drop or []:
        x, y = (clock_time(v) for v in spec.split("-", 1))
        x, y = (snap(v, v - a.cut_window, v + a.cut_window, pauses, centres)[0] for v in (x, y))
        keep = cut_out(keep, [(x, y)])
    keep = [(x, y) for x, y in keep if y - x >= a.min_shot]
    if not keep:
        die("--drop leaves nothing to show")
    if a.drop:
        notes.append(f"left out with --drop: {len(a.drop)} stretches")
        left_out += [[*(clock_time(v) for v in d.split("-", 1)), "asked for with --drop"] for d in a.drop]
    listed = lambda rows: [{"t0": round(x, 2), "t1": round(y, 2), "seconds": round(y - x, 1), "why": why,
                            "words": sum(x <= w[0] < y for w in words) if words else None} for x, y, why in sorted(rows)]
    left_out, could_go = listed(left_out), listed(could_go)
    for head, rows in (("left out", left_out), ("kept, but could go (--drop A-B)", could_go)):
        for r in rows:
            notes.append(f"{head}: {mmss(r['t0'])} to {mmss(r['t1'])} ({r['seconds']:.0f} s"
                         + (f", {r['words']} words" if r["words"] is not None else "") + f"): {r['why']}")
    for c in cams:                                 # who is a main camera is judged over everything shown
        c["share"] = sum(min(y, q) - max(x, p) for x, y in c["steady"] for p, q in keep if min(y, q) > max(x, p)) \
            / sum(q - p for p, q in keep)
        c["weight"] = 1.0 if c["share"] >= 0.5 else 0.5
    shots = []
    for k, (x, y) in enumerate(keep):
        part, slide_cam, half = choose_shots(cams, slides, pauses, a, x, y, notes)
        if k and part:
            part[0]["why"] += "; follows a stretch that was left out"
        shots += part
    notes[:] = list(dict.fromkeys(notes))
    # the slide changes the chooser acted on, for whoever reads the shot list
    changes = {"from": os.path.basename(a.slides), "times": [round(s["t"], 3) for s in slides]} if slides else \
        {"from": "camera " + slide_cam["name"], "times": [round(t, 3) for t in slide_cam["steps"]]} if slide_cam else \
        {"from": None, "times": []}
    changes["times"] = [t for t in changes["times"] if any(x <= t < y for x, y in keep)]

    # onto the frame grid, then decide how each shot is entered
    grid = lambda t: t0 + round((t - t0) * fps) / fps
    by_name = {c["name"]: c for c in cams}

    def steady_over(layer, x, y):
        c = by_name.get(layer["source"])
        return c is None or any(p <= x and y <= q for p, q in c["steady"])
    out = []
    for i, s in enumerate(shots):
        s = {"t0": round(grid(s["t0"]), 6), "t1": round(grid(s["t1"]), 6), "layout": s["layout"], "layers": s["layers"],
             "sound": "event", "into": {"type": "cut"}, "why": s["why"]}
        if s["t1"] - s["t0"] < 0.5 / fps:
            continue
        if out and a.dissolve > 0:
            p = out[-1]
            # one slide after another in the same layout: the picture just changes, as it did in the room
            names = lambda x: [l["source"] for l in x["layers"]]
            both_slides = "slides" in names(p) and names(p) == names(s) and p["layout"] == s["layout"]
            for want in (a.dissolve, 1.0, 0.6):    # the longest dissolve both pictures hold still for; else a cut
                d = min(want, a.dissolve, (p["t1"] - p["t0"]) / 2, (s["t1"] - s["t0"]) / 2)
                if (d >= 4 / fps and not both_slides
                        and all(steady_over(l, p["t0"], p["t1"] + d / 2 + 0.05) for l in p["layers"])
                        and all(steady_over(l, s["t0"] - d / 2 - 0.05, s["t1"]) for l in s["layers"])):
                    s["into"] = {"type": "dissolve", "seconds": round(round(d * fps / 2) * 2 / fps, 6)}
                    break
        out.append(s)

    if a.grade:
        match_light(cams, out, a, notes)
    sources = {c["name"]: {"kind": c["kind"], **({"render": c["render"]} if c["kind"] == "virtual" else {}),
                           **({"grade": c["grade"]} if c.get("grade") else {}),
                           "files": [{k: f[k] for k in ("file", "rate", "offset", "picture_offset", "start", "video_start", "duration",
                                                        "video_duration", "interlaced", "fps", "width", "height") if k in f}
                                     for f in c["files"]],
                           "steady": [[round(x, 3), round(y, 3)] for x, y in c["steady"]],
                           "display": c["box"]} for c in cams}
    if any(l["source"] == "slides" for s in out for l in s["layers"]):
        sources["slides"] = {"kind": "slides", "images": sorted({l["image"] for s in out for l in s["layers"]
                                                                  if l["source"] == "slides"})}
    lines = None
    if not a.no_title:
        lines = [x.strip() for x in a.title.split("|")] if a.title else \
            title_lines(a.title_from or os.path.dirname(ev["reference"]))
        if not lines:
            notes.append("no text for an opening title was found; none made")
    if lines or any(l["source"] == "title" for s in out for l in s["layers"]):
        sources["title"] = {"kind": "title", "lines": lines or ["(no picture)"]}
    if lines:
        hold = round(round(a.title_hold * fps) / fps, 6)
        first = out[0]
        out.insert(0, {"t0": first["t0"], "t1": first["t0"], "hold": hold, "layout": "full",
                       "layers": [{"source": "title", "place": [0, 0, 1, 1]}], "sound": "silent",
                       "into": {"type": "cut"}, "why": "opening title from text in the event folder"})
        d = min(a.dissolve, 1.0)
        if d > 0 and all(steady_over(l, first["t0"] - d / 2 - 0.05, first["t1"]) for l in first["layers"]):
            first["into"] = {"type": "dissolve", "seconds": round(round(d * fps / 2) * 2 / fps, 6)}
    plan = {"version": 1, "event": os.path.abspath(a.event), "fps": f"{num}/{den}", "width": w, "height": h,
            "sources": sources, "audio": audio, "captions": os.path.abspath(a.captions) if a.captions else None,
            "shots": out, "notes": notes, "slide_changes": changes, "left_out": left_out, "could_go": could_go,
            "settings": {k: getattr(a, k) for k in ("min_shot", "usual_shot", "max_shot", "spread", "dissolve", "slide_hold",
                                                    "slide_layout", "max_zoom", "insert_len", "insert_min", "insert_gap",
                                                    "pan_speed", "cut_window", "seed", "grade", "grade_level")}}
    with open(a.output, "w") as f:
        json.dump(plan, f, indent=1)
    tight = None
    if a.tight:
        # the same shots without the breaks and what is not the talk; questions are the editor's to decide
        sure = [r for r in could_go if not r["why"].startswith("questions")]
        tight = {**plan, "shots": tighten(out, [(r["t0"], r["t1"]) for r in sure], grid, steady_over, min(a.dissolve, 1.0), fps),
                 "left_out": sorted(left_out + sure, key=lambda r: r["t0"]), "could_go": [r for r in could_go if r not in sure]}
        with open(a.tight, "w") as f:
            json.dump(tight, f, indent=1)

    real = [s for s in out if "hold" not in s]
    lens = [s["t1"] - s["t0"] for s in real]
    time = Counter()
    for s in real:
        time[s["layers"][0]["source"] if s["layout"] == "full" else s["layout"]] += s["t1"] - s["t0"]
    for n in notes:
        print("  " + n)
    print(f"{len(real)} shots over {sum(lens) / 60:.1f} min ({mmss(t0)} to {mmss(t1)} of the event): "
          f"median {pct(lens, 50):.1f} s, shortest {min(lens):.1f} s, longest {max(lens):.1f} s; "
          f"{sum(s['into']['type'] == 'dissolve' for s in real)} dissolves, "
          f"{sum(s['into']['type'] == 'cut' for s in real[1:])} cuts")
    print("share of time: " + ", ".join(f"{k} {v / sum(lens):.0%}" for k, v in time.most_common()))
    print(f"wrote {a.output}")
    if tight:
        n = [s["t1"] - s["t0"] for s in tight["shots"] if "hold" not in s]
        print(f"wrote {a.tight}: {sum(n) / 60:.1f} min in {len(n)} shots, {(sum(lens) - sum(n)):.0f} s shorter; left out there: "
              + ("; ".join(f"{mmss(r['t0'])} to {mmss(r['t1'])} {r['why']}" for r in tight["left_out"]) or "nothing"))
    return 0


def tighten(shots, holes, grid, steady_over, dissolve, fps, least=3.0):
    """The shot list with stretches of event time cut out. The shots stay as they were, so a render of both
    lists makes most pieces once. What is left of a shot beside a cut is not shorter than `least` if the
    shot on that side can take the time over."""
    holes = [(grid(x), grid(y)) for x, y in holes]
    out = []
    for s in shots:
        parts = [(s["t0"], s["t1"])] if "hold" in s else \
            [(round(x, 6), round(y, 6)) for x, y in cut_out([(s["t0"], s["t1"])], holes) if y - x > 0.5 / fps]
        for k, (x, y) in enumerate(parts):
            p = {**s, "t0": x, "t1": y}
            if x > s["t0"] + 1e-6:
                p["why"] += "; follows a stretch that was left out"
            out.append(p)
    meets = lambda p, q: abs(p["t1"] - q["t0"]) < 1e-3
    i = 1
    while i < len(out):                            # slivers: the neighbour that meets them takes over
        p, q = out[i - 1], out[i]
        if "hold" not in p and "hold" not in q and meets(p, q):
            if p["t1"] - p["t0"] < least and any(abs(p["t0"] - y) < 1e-3 for _, y in holes) \
                    and all(steady_over(l, p["t0"] - 0.05, q["t1"]) for l in q["layers"]):
                q["t0"] = p["t0"]
                q["why"] += "; follows a stretch that was left out"
                del out[i - 1]
                continue
            if q["t1"] - q["t0"] < least and any(abs(q["t1"] - x) < 1e-3 for x, _ in holes) \
                    and all(steady_over(l, p["t0"], q["t1"] + 0.05) for l in p["layers"]):
                p["t1"] = q["t1"]
                del out[i]
                continue
        i += 1
    for p, q in zip(out, out[1:]):                 # over a gap: a short dissolve if both pictures hold still for it
        if "hold" not in p and not meets(p, q):
            d = min(dissolve, (p["t1"] - p["t0"]) / 2, (q["t1"] - q["t0"]) / 2)
            soft = d >= 4 / fps and all(steady_over(l, p["t0"], p["t1"] + d / 2 + 0.05) for l in p["layers"]) \
                and all(steady_over(l, q["t0"] - d / 2 - 0.05, q["t1"]) for l in q["layers"])
            q["into"] = {"type": "dissolve", "seconds": round(round(d * fps / 2) * 2 / fps, 6)} if soft else {"type": "cut"}
    return out


# ----------------------------------------------------------------------------------------------
# render: the shot list as a finished file
# ----------------------------------------------------------------------------------------------

BACK = "0x101418"          # behind insets, slides that do not fill the frame, and the title


def load_plan(path):
    with open(path) as f:
        plan = json.load(f)
    if plan.get("version") != 1 or not plan.get("shots"):
        die(f"{path} is not a shot list this version understands")
    num, den = (int(x) for x in (plan["fps"].split("/") + ["1"])[:2])
    plan["num"], plan["den"] = num, den
    f = 0
    for s in plan["shots"]:                        # output frames of each shot
        n = round((s["hold"] if "hold" in s else s["t1"] - s["t0"]) * num / den)
        s["f0"], s["f1"] = f, f + n
        f += n
    plan["frames"] = f
    for i, s in enumerate(plan["shots"]):          # half a dissolve, in frames, at the start of each shot
        d = s["into"].get("seconds", 0) if i and s["into"]["type"] == "dissolve" else 0
        s["half"] = min(round(d * num / den / 2), (s["f1"] - s["f0"]) // 2,
                        (plan["shots"][i - 1]["f1"] - plan["shots"][i - 1]["f0"]) // 2 if i else 0)
    return plan


def event_time(shot, frame, plan):
    """Event time shown by output frame `frame` of a shot (frames before or after it carry on evenly)."""
    return shot["t0"] + (0 if "hold" in shot else (frame - shot["f0"]) * plan["den"] / plan["num"])


def file_at(src, t):
    """The file of a camera that holds event time t (the nearest one if none does)."""
    best = None
    for f in src["files"]:
        e0 = f["rate"] * f["video_start"] + f["offset"]
        e1 = e0 + f["rate"] * f["video_duration"]
        gap = 0 if e0 <= t < e1 else min(abs(t - e0), abs(t - e1))
        if best is None or gap < best[0]:
            best = (gap, f, e0, e1)
    return best[1:]


def make_pieces(plan, piece_frames):
    """Cut the output into pieces that one ffmpeg run can make: a stretch of one shot read from one
    file per layer, or one dissolve. Each is {"f0", "f1", "shots": [index] or [index before, index after]}."""
    pieces, shots = [], plan["shots"]
    for i, s in enumerate(shots):
        if s["half"]:
            pieces.append({"f0": s["f0"] - s["half"], "f1": s["f0"] + s["half"], "shots": [i - 1, i]})
        a = s["f0"] + s["half"]
        b = s["f1"] - (shots[i + 1]["half"] if i + 1 < len(shots) else 0)
        edges = {a, b}
        for l in s["layers"]:                      # a camera's recording runs on in its next file: cut there
            src = plan["sources"].get(l["source"], {})
            for f in src.get("files", [])[1:]:
                e0 = f["rate"] * f["video_start"] + f["offset"]
                k = s["f0"] + math.ceil((e0 - s["t0"]) * plan["num"] / plan["den"] - 1e-6)
                if a < k < b and "hold" not in s:
                    edges.add(k)
        edges = sorted(edges)
        for x, y in zip(edges, edges[1:]):
            n = max(1, math.ceil((y - x) / piece_frames))
            cuts = [x + round(j * (y - x) / n) for j in range(n + 1)]
            pieces += [{"f0": p, "f1": q, "shots": [i]} for p, q in zip(cuts, cuts[1:]) if q > p]
    pieces.sort(key=lambda p: p["f0"])
    return pieces


def title_card(lines, width, height, path):
    """Draw the opening title as a picture (Pillow)."""
    try:
        from PIL import Image, ImageDraw, ImageFont
    except ImportError:
        die("the title needs the Pillow package (python3 -m pip install pillow), or plan with --no-title")

    def font(size, bold):
        for name in (("DejaVuSans-Bold.ttf", "LiberationSans-Bold.ttf") if bold else ("DejaVuSans.ttf", "LiberationSans-Regular.ttf")):
            for d in ("/usr/share/fonts/truetype/dejavu", "/usr/share/fonts/truetype/liberation", "/usr/share/fonts/TTF", ""):
                try:
                    return ImageFont.truetype(os.path.join(d, name), size)
                except OSError:
                    pass
        return ImageFont.load_default(size)
    img = Image.new("RGB", (width, height), (16, 20, 24))
    draw = ImageDraw.Draw(img)
    blocks = []
    for i, text in enumerate(lines):
        f = font(round(height * (0.062 if i == 0 else 0.036)), i == 0)
        rows, row = [], ""
        for word in text.split():                  # wrap to 84% of the width
            if row and draw.textlength(row + " " + word, font=f) > 0.84 * width:
                rows.append(row)
                row = word
            else:
                row = (row + " " + word).strip()
        rows.append(row)
        blocks.append((f, rows, (235, 235, 235) if i == 0 else (170, 178, 186)))
    line_h = lambda f: round(f.size * 1.32)
    total = sum(line_h(f) * len(rows) for f, rows, _ in blocks) + round(height * 0.04) * (len(blocks) - 1)
    y = (height - total) // 2
    for f, rows, colour in blocks:
        for row in rows:
            draw.text(((width - draw.textlength(row, font=f)) / 2, y), row, font=f, fill=colour)
            y += line_h(f)
        y += round(height * 0.04)
    img.save(path)


RUN_UP = 3.0               # seconds read before the first frame wanted


def seek_input(f, own, seconds, run_up=RUN_UP):
    """ffmpeg input arguments that give the frames of a camera file from its own time `own` on, for
    `seconds`, each carrying its true presentation time (use with -copyts).
    - Reading starts `run_up` early: a transport stream is entered at the next key frame after the
      point asked for, and the decoder needs a moment to settle.
    - igndts: left to itself ffmpeg, after some seeks in camera streams, stamps frames from their
      decoding times, a frame or more out. Without decoding times it has only the right ones.
    - In the first seconds of a file there is no seek at all: with igndts a seek to the very start
      lands on the second key frame."""
    seek = own - run_up - f["start"]
    if seek <= 0.1:
        return ["-fflags", "+igndts", "-t", f"{max(own - f['start'], 0.0) + seconds + 2.0:.4f}", "-an", "-sn", "-dn", "-i", f["file"]]
    return ["-fflags", "+igndts", "-ss", f"{seek:.4f}", "-t", f"{run_up + seconds + 2.0:.4f}", "-an", "-sn", "-dn", "-i", f["file"]]


def shot_stream(plan, shot, frame, n, inputs, tag, card):
    """Filter text giving n frames of a shot from output frame `frame` on, labelled [tag]. Adds its
    inputs (ffmpeg arguments) to `inputs`. Camera frames are placed by the drifting clock:
    a frame stamped t in its file belongs at event time rate * t + offset."""
    W, H, num, den = plan["width"], plan["height"], plan["num"], plan["den"]
    te = event_time(shot, frame, plan)
    dur = n * den / num
    chains, labels = [], []
    for j, l in enumerate(shot["layers"]):
        src = plan["sources"][l["source"]]
        px, py, pw, ph = l.get("place", [0, 0, 1, 1])
        bw, bh = round(pw * W / 2) * 2, round(ph * H / 2) * 2
        k = len(inputs)
        fit = (f"scale={bw}:{bh}:force_original_aspect_ratio=decrease:flags=lanczos,"
               f"pad={bw}:{bh}:(ow-iw)/2:(oh-ih)/2:color={BACK},setsar=1")
        if src["kind"] in ("camera", "virtual"):
            if not src.get("files"):
                die(f"source {l['source']} has no files to read; a virtual camera must be rendered first")
            f, _, _ = file_at(src, te + dur / 2)
            g = grade_at(src, te + dur / 2) if plan.get("work") else None
            lead = round(0.4 * num / den) if g else 0              # frames for the noise filter to settle in, then dropped
            t_in = te - lead * den / num
            own = (t_in - f["offset"]) / f["rate"]                 # the file's own timestamp of the first frame
            inputs.append(seek_input(f, own, (n + lead) * den / num / f["rate"]))
            cx, cy, cw, ch = l.get("crop") or [0, 0, 1, 1]
            crop = f"crop=iw*{cw:.5f}:ih*{ch:.5f}:iw*{cx:.5f}:ih*{cy:.5f}," if (cw, ch) != (1, 1) else ""
            chain = (f"[{k}:v:0]{'bwdif=mode=send_frame:deint=all,' if f.get('interlaced') else ''}"
                     f"setpts=(PTS*{f['rate']:.9f})+({f['offset'] - t_in:.6f}/TB),"
                     f"fps={num}/{den}:start_time=0:round=near,tpad=stop=-1:stop_mode=clone,trim=end_frame={n + lead},")
            if g:
                mask = mask_file(g, f, plan["work"])
                if mask:
                    inputs.append(["-i", mask])
                chains.append(f"{chain}settb={den}/{num},setpts=N[{tag}g{j}]")
                chains += grade_chains(g, f, f"{tag}g{j}", f"{tag}h{j}", k + 1 if mask else None)
                chain = f"[{tag}h{j}]trim=start_frame={lead},"
            chains.append(f"{chain}{crop}{fit},settb={den}/{num},setpts=N[{tag}l{j}]")
        else:
            image = card if src["kind"] == "title" else l["image"]
            inputs.append(["-loop", "1", "-framerate", f"{num}/{den}", "-t", f"{dur + 1:.4f}", "-i", image])
            if H >= 720:                           # a drawn picture becomes video in the colours HD video is labelled with
                fit = fit.replace("flags=lanczos,", "flags=lanczos:out_color_matrix=bt709:out_range=tv,format=yuv420p,")
            chains.append(f"[{k}:v:0]{fit},fps={num}/{den},trim=end_frame={n},settb={den}/{num},setpts=N[{tag}l{j}]")
        labels.append((f"{tag}l{j}", round(px * W / 2) * 2, round(py * H / 2) * 2, bw, bh))
    if len(labels) == 1 and labels[0][3:] == (W, H):
        chains.append(f"[{labels[0][0]}]format=yuv420p[{tag}]")
    else:
        chains.append(f"color=c={BACK}:s={W}x{H}:r={num}/{den},trim=end_frame={n},settb={den}/{num},setpts=N[{tag}b]")
        cur = f"{tag}b"
        for j, (lab, x, y, bw, bh) in enumerate(labels):
            edge = f",drawbox=x={x - 2}:y={y - 2}:w={bw + 4}:h={bh + 4}:color=white@0.85:t=2" if j and shot["layout"] == "pip" else ""
            chains.append(f"[{cur}][{lab}]overlay={x}:{y}:eof_action=repeat{edge}[{tag}o{j}]")
            cur = f"{tag}o{j}"
        chains.append(f"[{cur}]format=yuv420p[{tag}]")
    return chains


def piece_command(plan, piece, card, a):
    """The ffmpeg arguments that make one piece (without the output file)."""
    n = piece["f1"] - piece["f0"]
    inputs, graph = [], []
    if len(piece["shots"]) == 1:
        graph += shot_stream(plan, plan["shots"][piece["shots"][0]], piece["f0"], n, inputs, "v", card)
    else:
        before, after = (plan["shots"][i] for i in piece["shots"])
        graph += shot_stream(plan, before, piece["f0"], n, inputs, "a", card)
        graph += shot_stream(plan, after, piece["f0"], n, inputs, "b", card)
        graph.append(f"[a][b]xfade=transition=fade:duration={n * plan['den'] / plan['num']:.6f}:offset=0,"
                     f"trim=end_frame={n},format=yuv420p[v]")
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-y", "-copyts", "-threads", str(a.threads)]
    for i in inputs:
        cmd += i
    cmd += ["-filter_complex", ";".join(graph), "-filter_complex_threads", "2", "-map", "[v]",
            "-frames:v", str(n), "-fps_mode", "passthrough",
            "-c:v", "libx264", "-preset", a.preset, "-crf", str(a.crf), "-profile:v", "high", "-pix_fmt", "yuv420p",
            "-bf", "0", "-g", str(round(2 * plan["num"] / plan["den"])), "-threads", str(a.threads)]
    if plan["height"] >= 720:
        # Pixel values go through untouched; this only labels them the way HD cameras mean them.
        # (ffmpeg's -colorspace would convert from what it guesses the unlabelled camera file to be.)
        cmd += ["-x264-params", "colorprim=bt709:transfer=bt709:colormatrix=bt709"]
    return cmd + ["-f", "h264"]


def sound_runs(plan):
    """The sound as runs of output samples: [(event time or None for silence, samples)], at 48 kHz."""
    rate, out, pos = 48000, [], 0
    for s in plan["shots"]:
        end = round(s["f1"] * rate * plan["den"] / plan["num"])
        t = None if s.get("sound") == "silent" or "hold" in s else s["t0"]
        if out and t is not None and out[-1][0] is not None and abs(out[-1][0] + out[-1][1] / rate - t) < 1e-4:
            out[-1][1] += end - pos
        elif end > pos:
            out.append([t, end - pos])
        pos = end
    return out


def make_sound(plan, path, a):
    """Cut the sound to the shots (exact to the sample), as 48 kHz stereo WAV. Returns its loudness (LUFS) or None."""
    au = plan["audio"]
    runs_, graph, names = sound_runs(plan), [], []
    live = [r for r in runs_ if r[0] is not None]
    mono = au.get("mix", "mono") == "mono"
    pre = "aresample=48000," + ("pan=mono|c0=" + "+".join(f"{1 / max(ch, 1):.4f}*c{i}" for i in range(ch)) + ","
                                if mono and (ch := (probe(au["file"]).get("audio") or {}).get("channels") or 1) else "")
    pre += "aformat=channel_layouts=stereo"
    if live:
        graph.append(f"[0:a:0]{pre},asplit={len(live)}" + "".join(f"[s{i}]" for i in range(len(live))))
    k = 0
    for i, (t, n) in enumerate(runs_):
        if t is None:
            graph.append(f"anullsrc=r=48000:cl=stereo,atrim=end_sample={n}[r{i}]")
        else:
            own = (t - au["offset"]) / au["rate"]
            speed = f"asetrate={48000 / au['rate']:.4f},aresample=48000," if abs(au["rate"] - 1) > 1e-7 else ""
            jump = "afade=t=in:d=0.02," if i and runs_[i - 1][0] is not None else ""
            graph.append(f"[s{k}]atrim=start={own:.6f}:end={own + n / 48000 / au['rate'] + 0.5:.6f},asetpts=N/SR/TB,{speed}{jump}"
                         f"apad=whole_len={n},atrim=end_sample={n},asetpts=N/SR/TB[r{i}]")
            k += 1
        names.append(f"[r{i}]")
    graph.append("".join(names) + f"concat=n={len(names)}:v=0:a=1,ebur128=peak=true[out]")
    cmd = ["ffmpeg", "-v", "info", "-nostdin", "-y", "-i", au["file"], "-filter_complex", ";".join(graph),
           "-map", "[out]", "-c:a", "pcm_s16le", "-ar", "48000", path]
    r = run(cmd)
    if r.returncode:
        die("ffmpeg could not cut the sound:\n" + r.stderr.decode(errors="replace")[-1500:])
    m = re.findall(r"I:\s+(-?\d+(?:\.\d+)?) LUFS", r.stderr.decode(errors="replace"))
    return float(m[-1]) if m else None


def captions_for(plan, path, out):
    """Move SRT or VTT captions from event time onto the finished video's time. Returns how many were kept."""
    with open(path, encoding="utf-8", errors="replace") as f:
        text = f.read()
    stamp = re.compile(r"(\d+:)?(\d+):(\d+)[.,](\d+)\s*-->\s*(\d+:)?(\d+):(\d+)[.,](\d+)")
    secs_ = lambda h, m, s, ms: int((h or "0:")[:-1]) * 3600 + int(m) * 60 + int(s) + int(ms) / 10 ** len(ms)
    cues = []
    for block in re.split(r"\n\s*\n", text.replace("\r", "")):
        lines = block.strip().split("\n")
        at = next((i for i, l in enumerate(lines) if stamp.search(l)), None)
        if at is not None and lines[at + 1:]:
            g = stamp.search(lines[at]).groups()
            cues.append((secs_(*g[:4]), secs_(*g[4:]), "\n".join(lines[at + 1:])))
    fps = plan["num"] / plan["den"]
    moved = []
    for c0, c1, words in cues:
        for s in plan["shots"]:
            if "hold" in s or c1 <= s["t0"] or c0 >= s["t1"]:
                continue
            o0 = s["f0"] / fps + max(c0, s["t0"]) - s["t0"]
            o1 = s["f0"] / fps + min(c1, s["t1"]) - s["t0"]
            if moved and moved[-1][2] == words and abs(moved[-1][1] - o0) < 0.05:
                moved[-1][1] = o1                  # a caption that runs across a cut stays one caption
            elif o1 - o0 > 0.05:
                moved.append([o0, o1, words])
    tc = lambda t: f"{int(t // 3600):02d}:{int(t % 3600 // 60):02d}:{int(t % 60):02d},{int(round(t % 1 * 1000)) % 1000:03d}"
    with open(out, "w", encoding="utf-8") as f:
        for i, (o0, o1, words) in enumerate(moved, 1):
            f.write(f"{i}\n{tc(o0)} --> {tc(o1)}\n{words}\n\n")
    return len(moved)


# ffmpeg ends with "success" when a camera file cannot be read to the end, and the piece is then filled
# up with its last picture. Only its messages tell.
READ_TROUBLE = re.compile(r"Error during demuxing|Error while reading|Cannot allocate memory|Input/output error|"
                          r"Resource temporarily unavailable|Stale file handle|No such device", re.I)


def cmd_render(a):
    from concurrent.futures import ThreadPoolExecutor
    plan = load_plan(a.shots)
    work = a.work or os.path.splitext(os.path.abspath(a.output))[0] + ".work"
    os.makedirs(work, exist_ok=True)
    num, den = plan["num"], plan["den"]
    plan["work"] = work if a.grade else None       # where the masks go; None: cameras as filmed
    card = None
    if "title" in plan["sources"]:
        card = os.path.join(work, "title.png")
        title_card(plan["sources"]["title"]["lines"], plan["width"], plan["height"], card)
    pieces = make_pieces(plan, round(a.piece * num / den))
    if sum(p["f1"] - p["f0"] for p in pieces) != plan["frames"]:
        die("internal: the pieces do not add up to the whole")
    jobs = []
    for i, p in enumerate(pieces):
        cmd = piece_command(plan, p, card, a)
        sig = hashlib.sha1(json.dumps([cmd, [os.path.getsize(x) for x in cmd if os.path.isfile(x)]]).encode()).hexdigest()[:12]
        jobs.append((i, p, cmd, os.path.join(work, f"piece-{sig}.h264")))
    todo = list({j[3]: j for j in jobs if not os.path.isfile(j[3])}.values())
    print(f"{plan['frames']} frames ({plan['frames'] * den / num / 60:.1f} min) in {len(pieces)} pieces; "
          f"{len(jobs) - len(todo)} already made, {len(todo)} to make with {a.jobs} at a time")

    def make(job):
        i, p, cmd, path = job
        for tries_left in (2, 1, 0):
            r = run(cmd + [path + ".part"])
            said = r.stderr.decode(errors="replace")
            short = READ_TROUBLE.search(said)
            if not (r.returncode or short or not os.path.isfile(path + ".part") or not os.path.getsize(path + ".part")):
                os.replace(path + ".part", path)
                return i, None
            if short and tries_left:               # a busy disk or a full memory: often over in a moment
                time.sleep(a.retry_wait)
        if os.path.isfile(path + ".part"):
            os.remove(path + ".part")
        return i, said[-1200:] or "no output"
    failed = 0
    with ThreadPoolExecutor(max_workers=a.jobs) as pool:
        for done, (i, err) in enumerate(pool.map(make, todo), 1):
            if err:
                failed += 1
                print(f"piece {i} (frames {pieces[i]['f0']} to {pieces[i]['f1']}) FAILED:\n{err}")
            elif done % 20 == 0 or done == len(todo):
                print(f"  {done}/{len(todo)} pieces", flush=True)
    if failed:
        die(f"{failed} pieces failed; fix the cause and run the same command again (finished pieces are kept)")

    video = os.path.join(work, "video.h264")       # H.264 streams can simply be joined end to end
    with open(video, "wb") as out:
        for _, _, _, path in jobs:
            with open(path, "rb") as f:
                shutil.copyfileobj(f, out, 1 << 20)
    wav = os.path.join(work, "sound.wav")
    loud = make_sound(plan, wav, a)
    gain = 0.0 if loud is None or a.loudness is None else a.loudness - loud
    af = f"volume={gain:.2f}dB,alimiter=limit=0.89:level=disabled:attack=5:release=80" if a.loudness is not None else "anull"
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-y", "-r", f"{num}/{den}", "-i", video, "-i", wav]
    subs = 0
    if plan.get("captions") and os.path.isfile(plan["captions"]):
        srt = os.path.splitext(os.path.abspath(a.output))[0] + ".srt"
        subs = captions_for(plan, plan["captions"], srt)
        if subs:
            cmd += ["-i", srt]
    cmd += ["-map", "0:v:0", "-map", "1:a:0"] + (["-map", "2:s:0", "-c:s", "mov_text", "-metadata:s:s:0", "language=eng"] if subs else [])
    # the joined stream carries no times: number the frames, one every den/num seconds
    cmd += ["-c:v", "copy", "-bsf:v", f"setts=ts=N*{den}:duration={den}:time_base=1/{num}",
            "-af", af, "-c:a", "aac", "-b:a", a.audio_rate, "-ar", "48000", "-ac", "2",
            "-video_track_timescale", str(num), "-movflags", "+faststart", a.output]
    r = run(cmd)
    if r.returncode:
        die("ffmpeg could not put picture and sound together:\n" + r.stderr.decode(errors="replace")[-1500:])
    p = probe(a.output)
    got = run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets", "-show_entries", "stream=nb_read_packets",
               "-of", "csv=p=0", a.output]).stdout.decode().strip().strip(",")
    print(f"wrote {a.output}: {p['duration'] / 60:.2f} min, {got} frames (planned {plan['frames']}), "
          f"{p['size'] / 1e6:.0f} MB, sound {'left as it was' if a.loudness is None else f'{loud} LUFS moved to {a.loudness}'}"
          + (f", {subs} captions" if subs else ""))
    if not a.keep_work:
        for path in {j[3] for j in jobs}:
            os.remove(path)
        for x in (video, wav):
            os.remove(x)
    return 0 if got == str(plan["frames"]) else 1


# ----------------------------------------------------------------------------------------------
# mlt: the same edit as a project for melt and MLT-based editors
# ----------------------------------------------------------------------------------------------

def cmd_check(a):
    """Hold a finished render against its shot list and the camera files: does each frame show the
    source frame its clock says, are brightness and colour those of the camera file, is anything
    black or frozen. Works on real footage: frames are told apart where the picture moves."""
    import random
    import numpy as np
    plan = load_plan(a.shots)
    num, den, shots = plan["num"], plan["den"], plan["shots"]
    fps = num / den
    p = probe(a.video)
    if not p or "video" not in p:
        die(f"cannot read {a.video}")
    rng = random.Random(a.seed)
    w, h = 480, 270
    bad = []

    def grab(cmd, fw, fh):
        r = run(cmd)
        x = np.frombuffer(r.stdout, np.uint8)
        size = fw * fh * 3
        return x[:len(x) // size * size].reshape(-1, fh, fw, 3).astype(np.float32) / 255, r.stderr.decode(errors="replace")

    def rgb(fw, fh, hd):
        return f"scale={fw}:{fh}:flags=area:in_color_matrix={'bt709' if hd else 'bt601'}:in_range=tv,format=rgb24"

    def exact(cmd, fw, fh, hd):
        """One picture as RGB, worked out here from its YUV. ffmpeg's quick 8 bit conversion rounds down by
        half a level, which a curve that raises the dark seven times turns into several."""
        x = np.frombuffer(run(cmd + ["-pix_fmt", "yuv420p", "-f", "rawvideo", "-"]).stdout, np.uint8)
        if len(x) < fw * fh * 3 // 2:
            return None
        n, q = fw * fh, fw * fh // 4
        y = (x[:n].reshape(fh, fw).astype(np.float32) - 16) / 219
        u, v = ((x[i:i + q].reshape(fh // 2, fw // 2).repeat(2, 0).repeat(2, 1).astype(np.float32) - 128) / 224 for i in (n, n + q))
        kr, kb = (0.2126, 0.0722) if hd else (0.299, 0.114)
        r, b = y + 2 * (1 - kr) * v, y + 2 * (1 - kb) * u
        return np.clip(np.stack([r, (y - kr * r - kb * b) / (1 - kr - kb), b], 2), 0, 1)

    def source(s, k):
        te = event_time(s, k, plan)
        src = plan["sources"][s["layers"][0]["source"]]
        f = file_at(src, te)[0]
        own = (te - f["offset"]) / f["rate"]
        g = grade_at(src, te) if a.grade else None
        # entered at another point of the file than the render entered it: a fault that depends on
        # where the decoder starts then shows as a difference
        return f, own, g, ["ffmpeg", "-v", "info", "-nostdin", "-copyts"] + seek_input(f, own - 0.5, 1.0, 2 * RUN_UP + 1.3)

    def as_shown(pics, g, fw, fh):
        """Source pictures with the grade worked out here, apart from the render's filters."""
        if not g:
            return pics
        mask = outline_mask(g["outline"], fw, fh) if g["outline"] else None
        return np.array([apply_grade(p, g, mask) for p in pics], np.float32)

    frames = int(p["video"].get("nb_frames") or 0)
    print(f"{os.path.basename(a.video)}: {frames} frames, the shot list says {plan['frames']}")
    if frames != plan["frames"]:
        bad.append("number of frames")
    plain = [s for i, s in enumerate(shots) if "hold" not in s and len(s["layers"]) == 1
             and plan["sources"][s["layers"][0]["source"]]["kind"] in ("camera", "virtual")
             and (s["layers"][0].get("crop") or [0, 0, 1, 1])[2:] == [1, 1]
             and s["f1"] - (shots[i + 1]["half"] if i + 1 < len(shots) else 0) - (s["f0"] + s["half"]) > 8]
    if not plain:
        print("no plain camera shot to check")
        return 1
    hd = plan["height"] >= 720
    from concurrent.futures import ThreadPoolExecutor

    # 1. the source frame shown, on up to a.frames output frames spread over the shots
    def which_frame(job):
        s, k = job
        f, own, g, head = source(s, k)
        mine, _ = grab(["ffmpeg", "-v", "error", "-nostdin", "-ss", f"{k / fps:.6f}", "-i", a.video, "-frames:v", "1",
                        "-vf", rgb(w, h, hd), "-f", "rawvideo", "-"], w, h)
        vf = ("bwdif=mode=send_frame:deint=all," if f.get("interlaced") else "") + \
            f"select='between(t,{own - 0.21:.4f},{own + 0.21:.4f})',showinfo,{rgb(w, h, f['height'] >= 720)}"
        cand, log = grab(head + ["-vf", vf, "-fps_mode", "passthrough", "-f", "rawvideo", "-"], w, h)
        pts = [float(x) for x in re.findall(r"Parsed_showinfo[^\n]*? pts_time:\s*(-?[\d.]+)", log)]
        if not len(mine) or len(cand) < 5 or len(pts) != len(cand):
            return None
        cand, mine = as_shown(cand, g, w, h).mean(3) * 255, mine[0].mean(2) * 255
        var = cand.std(axis=0)                     # where the source moves: only there can frames be told apart
        sel = var >= max(float(np.quantile(var, 0.97)), 3.0)
        if sel.sum() < 100:
            return None
        mad = np.abs(cand - mine)[:, sel].mean(axis=1)
        order = np.argsort(mad)
        if mad[order[1]] < 1.3 * mad[order[0]]:
            return None                            # nothing moves enough at this moment
        return (pts[order[0]] - own) * fps, os.path.basename(f["file"]), k
    picks = []
    for _ in range(a.frames):
        s = rng.choice(plain)
        i = shots.index(s)
        picks.append((s, rng.randrange(s["f0"] + s["half"] + 2, s["f1"] - (shots[i + 1]["half"] if i + 1 < len(shots) else 0) - 2)))
    with ThreadPoolExecutor(max_workers=a.jobs) as pool:
        got = list(pool.map(which_frame, picks))
    diffs, unclear = [d for d in got if d], sum(d is None for d in got)
    if diffs:
        worst = max(diffs, key=lambda x: abs(x[0]))
        print(f"source frames: {len(diffs)} output frames held against the camera files ({unclear} more could not be told apart): "
              f"worst {worst[0]:+.2f} frames from the clock (frame {worst[2]}, {worst[1]})")
        for name in sorted({d[1] for d in diffs}):
            v = [d[0] for d in diffs if d[1] == name]
            print(f"   {name}: {len(v)} frames, {min(v):+.2f} to {max(v):+.2f}")
        if abs(worst[0]) > 1.0:
            bad.append("source frames")
    else:
        print(f"source frames: none could be told apart ({unclear} tried)")

    # 2. brightness and colour: mean red, green, blue against the camera file with the grade worked out again
    def levels(s):
        k = (s["f0"] + s["f1"]) // 2
        f, own, g, head = source(s, k)
        fw, fh = f["width"], f["height"]
        if (fw, fh) != (plan["width"], plan["height"]):
            return None
        x = exact(["ffmpeg", "-v", "error", "-nostdin", "-ss", f"{k / fps:.6f}", "-i", a.video, "-frames:v", "1"], fw, fh, hd)
        y = exact(head + ["-vf", f"select='gte(t,{own - 0.01:.4f})'", "-fps_mode", "passthrough", "-frames:v", "1"], fw, fh, fh >= 720)
        if x is None or y is None:
            return None
        want = as_shown([y], g, fw, fh)[0]
        out = {"whole": float(np.abs(x.mean((0, 1)) - want.mean((0, 1))).max() * 255)}
        if g and g["outline"]:
            inside = outline_mask(g["outline"], fw, fh, -0.01, 0.001) > 0.9
            if not g["screen"]:                    # a display that is to stay as filmed: against the camera file itself
                out["display"] = float(np.abs(x[inside].mean(0) - y[inside].mean(0)).max() * 255)
            out["white"] = (float((y[inside].min(1) >= 0.99).mean()), float((x[inside].min(1) >= 0.99).mean()))
        return out
    with ThreadPoolExecutor(max_workers=a.jobs) as pool:
        got = [x for x in pool.map(levels, rng.sample(plain, min(8, len(plain)))) if x]
    worst_level = max((x["whole"] for x in got), default=0.0)
    graded = any(src.get("grade") for src in plan["sources"].values()) and a.grade
    print(f"brightness and colour: {len(got)} frames against the camera files{' with the grade worked out again' if graded else ''}, "
          f"mean levels differ by at most {worst_level:.2f} of 255")
    if worst_level > 3.0:
        bad.append("brightness or colour")
    held = [x["display"] for x in got if "display" in x]
    if held:
        print(f"displays kept as filmed: {len(held)} frames, mean levels inside the display differ by at most {max(held):.2f} of 255")
        if max(held) > 3.0:
            bad.append("the display's levels")
    white = [x["white"] for x in got if "white" in x]
    if white:
        made, was = max(white, key=lambda x: x[1] - x[0])[::-1]
        print(f"burnt-out white inside the display: at most {max(x[1] for x in white):.1%} of it; most gained by the grade: {was:.1%} to {made:.1%}")
    # 3. black and frozen stretches (the title may stand still)
    title = sum(s["f1"] - s["f0"] for s in shots if "hold" in s) / fps
    log = run(["ffmpeg", "-v", "info", "-nostdin", "-i", a.video, "-vf", "blackdetect=d=0.5:pix_th=0.06,freezedetect=n=0.001:d=3",
               "-an", "-f", "null", "-"]).stderr.decode(errors="replace")
    black = re.findall(r"black_start:([\d.]+)", log)
    frozen = [t for t in re.findall(r"freeze_start: ([\d.]+)", log) if float(t) > title]
    print(f"black stretches over 0.5 s: {len(black)} {black[:8]};  frozen stretches over 3 s after the title: {len(frozen)} {frozen[:8]}")
    if black or frozen:
        bad.append("black or frozen picture")
    print("CHECK " + ("FAILED: " + ", ".join(bad) if bad else "passed"))
    return 1 if bad else 0


DRIFT_CHUNK = 300.0        # seconds: a long take is laid down in stretches this long, each placed by the clock


def drift_chunk(rate, fps):
    """Seconds a clip may play at its own speed before it is half a frame off the event clock."""
    return min(DRIFT_CHUNK, max(2.0, 0.5 / fps / max(abs(rate - 1.0), 1e-9)))


def cmd_mlt(a):
    """Tracks, bottom to top: black, V1 and V2 (shots alternate between them, so two shots can overlap
    for a dissolve; the upper clip's alpha is faded, the way the measured projects do it), V3 and up
    (insets), then one sound track. Every video track is composited onto the black one."""
    plan = load_plan(a.shots)
    num, den, W, H, total = plan["num"], plan["den"], plan["width"], plan["height"], plan["frames"]
    fps = num / den
    here = os.path.dirname(os.path.abspath(a.output))
    stem = os.path.splitext(os.path.basename(a.output))[0]
    root = ET.Element("mlt", {"LC_NUMERIC": "C", "version": "7.0.0", "title": stem, "producer": "main"})
    ET.SubElement(root, "profile", {
        "description": f"{W}x{H} {fps:.2f} fps", "width": str(W), "height": str(H), "progressive": "1",
        "sample_aspect_num": "1", "sample_aspect_den": "1", "display_aspect_num": str(W), "display_aspect_den": str(H),
        "frame_rate_num": str(num), "frame_rate_den": str(den), "colorspace": "709" if H >= 720 else "601"})

    def prop(el, name, value):
        ET.SubElement(el, "property", {"name": name}).text = str(value)
    made = {}

    def producer(path, length=None, service=None):
        if path not in made:
            el = ET.SubElement(root, "producer", {"id": f"clip{len(made)}", "in": "0",
                                                  **({"out": str(length - 1)} if length else {})})
            if length:
                prop(el, "length", length)
            prop(el, "resource", path)
            if service:
                prop(el, "mlt_service", service)
            made[path] = el.get("id")
        return made[path]

    card = None
    if "title" in plan["sources"]:
        card = os.path.join(here, stem + "-title.png")
        title_card(plan["sources"]["title"]["lines"], W, H, card)
    tracks = defaultdict(list)                     # name -> [(first frame, frames, producer, in, [filters])]
    shots = plan["shots"]
    notes = []
    for i, s in enumerate(shots):
        h_in = s["half"]
        h_out = shots[i + 1]["half"] if i + 1 < len(shots) else 0
        for j, l in enumerate(s["layers"]):
            src = plan["sources"][l["source"]]
            track = ("V1", "V2")[i % 2] if j == 0 else f"V{2 + j}"
            g0, g1 = s["f0"] - h_in, s["f1"] + h_out
            if j and any(len(x["layers"]) > j for x in shots[max(i - 1, 0):i + 2] if x is not s):
                g0, g1 = s["f0"], s["f1"]          # the neighbour uses this inset track too: no overlap
            fade_in = 2 * h_in if (track != "V1" and h_in and g0 < s["f0"]) else 0
            fade_out = 2 * h_out if (track != "V1" and h_out and g1 > s["f1"]) else 0
            px, py, pw, ph = l.get("place", [0, 0, 1, 1])
            cx, cy, cw, ch = l.get("crop") or [0, 0, 1, 1]
            rect = None
            if (px, py, pw, ph) != (0, 0, 1, 1) or (cw, ch) != (1, 1):
                sx, sy = pw / cw, ph / ch          # where the whole source picture goes, so its crop lands on its place
                rect = f"{(px - cx * sx) * W:.1f} {(py - cy * sy) * H:.1f} {sx * W:.1f} {sy * H:.1f} 1"
                if (cw, ch) != (1, 1) and (pw, ph) != (1, 1):
                    notes.append(f"shot at frame {s['f0']}: a cropped picture in an inset is not masked in the MLT project")
            # lay the stretch down in parts: at each new file of the recording, and every DRIFT_CHUNK seconds
            edges = {g0, g1}
            if src["kind"] in ("camera", "virtual") and "hold" not in s:
                for f in src["files"][1:]:
                    k = s["f0"] + math.ceil((f["rate"] * f["video_start"] + f["offset"] - s["t0"]) * fps - 1e-6)
                    if g0 < k < g1:
                        edges.add(k)
            edges = sorted(edges)
            parts = []
            for x, y in zip(edges, edges[1:]):
                chunk = DRIFT_CHUNK
                if src["kind"] in ("camera", "virtual") and "hold" not in s:
                    chunk = drift_chunk(file_at(src, event_time(s, (x + y) / 2, plan))[0]["rate"], fps)
                n = max(1, math.ceil((y - x) / (chunk * fps)))
                cuts = [x + round(q * (y - x) / n) for q in range(n + 1)]
                parts += [(p, q) for p, q in zip(cuts, cuts[1:]) if q > p]
            for k, (p, q) in enumerate(parts):
                if src["kind"] in ("camera", "virtual"):
                    f, _, _ = file_at(src, event_time(s, (p + q) / 2, plan))
                    own = (event_time(s, p, plan) - f["offset"]) / f["rate"]
                    start = max(0, round((own - f["video_start"]) * fps))      # counted from the clip's first video frame
                    pid = producer(f["file"])
                else:
                    start = 0
                    pid = producer(card if src["kind"] == "title" else l["image"], length=total)
                filters = []
                if rect:
                    filters.append(("affine", {"transition.rect": rect, "transition.fill": 1, "transition.distort": 1,
                                               "transition.halign": "left", "transition.valign": "top",
                                               "background": "colour:0", "kdenlive_id": "pan_zoom"}))
                keys = []                          # alpha keyframes, in the clip's own frame numbers
                if fade_in and k == 0:
                    keys += [f"{start}=0", f"{start + fade_in - 1}=1"]
                if fade_out and k == len(parts) - 1:
                    last = start + (q - p) - 1
                    keys += ([] if keys and fade_in + fade_out >= q - p else [f"{last - fade_out + 1}=1"]) + [f"{last}=0"]
                if keys:
                    filters.append(("brightness", {"level": 1, "alpha": ";".join(keys), "kdenlive_id": "fade_from_black"}))
                tracks[track].append((p, q - p, pid, start, filters))
    # sound: the event's sound under each shot, in the same parts
    au = plan["audio"]
    apid = producer(au["file"])
    for s in shots:
        if "hold" in s or s.get("sound") == "silent":
            continue
        n = max(1, math.ceil((s["f1"] - s["f0"]) / (drift_chunk(au["rate"], fps) * fps)))
        cuts = [s["f0"] + round(q * (s["f1"] - s["f0"]) / n) for q in range(n + 1)]
        for p, q in zip(cuts, cuts[1:]):
            own = (event_time(s, p, plan) - au["offset"]) / au["rate"]
            tracks["A1"].append((p, q - p, apid, max(0, round(own * fps)), []))

    black = ET.SubElement(root, "producer", {"id": "black", "in": "0", "out": str(total - 1)})
    prop(black, "length", total)
    prop(black, "resource", "black")
    prop(black, "mlt_service", "color")
    names = ["V1", "V2"] + sorted(k for k in tracks if k.startswith("V") and k not in ("V1", "V2")) + ["A1"]
    for name in names:
        pl = ET.SubElement(root, "playlist", {"id": name})
        pos = 0
        for p, n, pid, start, filters in sorted(tracks[name]):
            if p < pos:                            # should not happen; keep the track valid
                start, n, p = start + (pos - p), n - (pos - p), pos
                if n <= 0:
                    continue
            if p > pos:
                ET.SubElement(pl, "blank", {"length": str(p - pos)})
            e = ET.SubElement(pl, "entry", {"producer": pid, "in": str(start), "out": str(start + n - 1)})
            for service, props in filters:
                fl = ET.SubElement(e, "filter")
                prop(fl, "mlt_service", service)
                for k, v in props.items():
                    prop(fl, k, v)
            pos = p + n
    bgl = ET.SubElement(root, "playlist", {"id": "background"})
    ET.SubElement(bgl, "entry", {"producer": "black", "in": "0", "out": str(total - 1)})
    main_ = ET.SubElement(root, "tractor", {"id": "main", "in": "0", "out": str(total - 1)})
    ET.SubElement(main_, "track", {"producer": "background"})
    for name in names:
        ET.SubElement(main_, "track", {"producer": name, "hide": "audio" if name.startswith("V") else "video"})
    for k, name in enumerate(names, 1):
        tr = ET.SubElement(main_, "transition", {"in": "0", "out": str(total - 1)})
        prop(tr, "a_track", 0)
        prop(tr, "b_track", k)
        if name.startswith("V"):
            prop(tr, "mlt_service", a.blend)
            if a.blend == "composite":
                prop(tr, "progressive", 1)
                prop(tr, "fill", 1)
            elif a.blend == "qtblend":
                prop(tr, "compositing", 0)
            else:
                prop(tr, "1", "normal")
        else:
            prop(tr, "mlt_service", "mix")
            prop(tr, "sum", 1)
        prop(tr, "always_active", 1)
        prop(tr, "internal_added", 237)
    if au.get("mix", "mono") == "mono":            # the recorder's channels are unlabelled microphones: play their sum on both sides
        fl = ET.SubElement(main_, "filter")
        prop(fl, "mlt_service", "mono")
        prop(fl, "channels", 2)
    ET.indent(root, " ")
    with open(a.output, "wb") as f:
        f.write(b"<?xml version='1.0' encoding='utf-8'?>\n")
        f.write(ET.tostring(root, encoding="utf-8"))
        f.write(b"\n")
    if any(src.get("grade") for src in plan["sources"].values()):
        notes.append("the matched exposure and colour of the cameras are not in the MLT project: it shows them as filmed")
    for n in sorted(set(notes)):
        print("  note: " + n)
    print(f"wrote {a.output}: {total} frames, {len(shots)} shots on {len(names) - 1} video tracks and 1 sound track, "
          f"{len(made)} source files" + (f", title picture {card}" if card else ""))
    print("check it with:  melt " + a.output + " -consumer avformat:check.mp4 vcodec=libx264 acodec=aac")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("style", help="measure how finished Kdenlive projects were cut")
    s.add_argument("paths", nargs="+")
    s.add_argument("-o", "--output", default="style.json")
    s.add_argument("--no-exports", action="store_true", help="do not look for and probe the finished files")
    s.add_argument("--min-shots", type=int, default=20, help="a project counts as edited from this many shots (20)")
    s.set_defaults(fn=cmd_style)

    s = sub.add_parser("plan", help="make the shot list from an event timeline")
    s.add_argument("event", help="timeline written by evsync.py scan")
    s.add_argument("-o", "--output", default="shots.json")
    s.add_argument("--style", help="style.json from 'style': take the shot lengths and dissolve from it")
    s.add_argument("--proxy", help="folder of small viewing copies named <original name>.mp4 (faster to look at)")
    s.add_argument("--cache", help="folder for what was learned from looking at the footage (default: beside the output)")
    s.add_argument("--jobs", type=int, default=4, help="files to look at at once (4)")
    s.add_argument("--cuts", help="JSON of pauses or cut points in event time (from speech-to-text); default: sound level")
    s.add_argument("--slides", help="JSON slide timeline (start time and image per slide); default: what a camera saw change")
    s.add_argument("--audio", help="FILE[,offset=S][,rate=R][,mix=mono]: the mixed sound and its clock "
                                   "(offset = event time of its first sample); default: the reference recording")
    s.add_argument("--drop", action="append", metavar="A-B",
                   help="leave this stretch of event time out (seconds or m:ss; may be given several times)")
    s.add_argument("--captions", help="subtitle file (SRT or VTT) in event time")
    s.add_argument("--words", help="JSON of spoken words with times (evwords.py): the talk then starts with its first words, "
                                   "and breaks are found")
    s.add_argument("--segments", help="JSON of who speaks when (segments.json of evmix.py): question time is then pointed out")
    s.add_argument("--tight", metavar="FILE", help="write a second shot list as well, without what is before and after the talk and "
                                                   "without breaks in which nobody speaks (needs --words); its left_out says what and why")
    s.add_argument("--no-grade", dest="grade", action="store_false", help="show the cameras as filmed: no matching of light and colour")
    s.add_argument("--no-picture-offsets", dest="picture_offsets", action="store_false",
                   help="place the cameras by sound alone, even if the timeline says how far their pictures are from it")
    s.add_argument("--grade-level", type=float, default=0.5, help="brightness the wall round the display is brought to, 0 to 1 (0.5)")
    s.add_argument("--virtual", action="append", metavar="NAME=FILE[,offset=S][,rate=R]",
                   help="a camera rendered from the 3D rebuild; used like any other camera")
    s.add_argument("--start", help="event time to start at (seconds or m:ss); default: when the last main camera was rolling")
    s.add_argument("--end", help="event time to stop at")
    s.add_argument("--min-shot", type=float, help="shortest shot, seconds (8)")
    s.add_argument("--usual-shot", type=float, help="usual shot, seconds (32)")
    s.add_argument("--max-shot", type=float, help="longest shot while another camera could be used, seconds (200)")
    s.add_argument("--spread", type=float, help="how unequal shot lengths are: sigma of the log-normal they are drawn from (0.9)")
    s.add_argument("--dissolve", type=float, help="seconds of dissolve between shots, 0 for cuts (1.5)")
    s.add_argument("--slide-hold", type=float, help="seconds a new slide stays on screen (17)")
    s.add_argument("--slide-layout", default="full", choices=["full", "inset", "side", "speaker-inset", "camera"],
                   help="with slide images: full screen (default), inset over the camera, side by side, "
                        "camera inset on the slide, or 'camera' to show only the filmed display")
    s.add_argument("--max-zoom", type=float, default=1.0,
                   help="most a camera picture may be enlarged to frame the display in a slide shot "
                        "(1 = cameras are shown as filmed, as in the measured projects; try 1.4)")
    s.add_argument("--insert-len", type=float, default=15.0, help="most seconds an insert from a roaming camera lasts (15)")
    s.add_argument("--insert-min", type=float, default=5.0, help="least seconds such an insert lasts (5)")
    s.add_argument("--insert-gap", type=float, default=20.0, help="least seconds from the start of one insert to the next (20)")
    s.add_argument("--pan-speed", type=float, default=0.015,
                   help="picture widths a second above which a camera counts as being moved (0.015)")
    s.add_argument("--cut-window", type=float, default=1.5, help="how far a cut may move to land in a pause, seconds (1.5)")
    s.add_argument("--title", help="opening title lines separated by |; default: found in the event folder")
    s.add_argument("--title-from", help="folder to look in for title text (default: the reference recording's folder)")
    s.add_argument("--title-hold", type=float, default=5.0, help="seconds the title stays (5)")
    s.add_argument("--no-title", action="store_true")
    s.add_argument("--size", default="1920x1080")
    s.add_argument("--fps", default="30000/1001")
    s.add_argument("--seed", type=int, default=1, help="same seed, same shot lengths")
    s.set_defaults(fn=cmd_plan)

    s = sub.add_parser("render", help="render a shot list with ffmpeg")
    s.add_argument("shots")
    s.add_argument("-o", "--output", default="talk.mp4")
    s.add_argument("--work", help="folder for the pieces (default: beside the output); a rerun picks up finished pieces")
    s.add_argument("--jobs", type=int, default=4, help="pieces made at the same time (4)")
    s.add_argument("--threads", type=int, default=2, help="threads for each piece (2)")
    s.add_argument("--piece", type=float, default=20.0, help="longest piece, seconds (20)")
    s.add_argument("--crf", type=float, default=21, help="x264 quality, lower is better (21)")
    s.add_argument("--preset", default="medium", help="x264 speed preset (medium)")
    s.add_argument("--audio-rate", default="192k", help="AAC bit rate (192k)")
    s.add_argument("--loudness", type=float, default=-16.0, help="loudness to bring the sound to, LUFS (-16)")
    s.add_argument("--no-loudness", dest="loudness", action="store_const", const=None, help="leave the level as it is")
    s.add_argument("--keep-work", action="store_true", help="keep the pieces after the file is written")
    s.add_argument("--retry-wait", type=float, default=10.0, help="seconds to wait before a piece is tried again after a read error (10)")
    s.add_argument("--no-grade", dest="grade", action="store_false", help="leave the cameras as filmed even if the shot list has a grade")
    s.set_defaults(fn=cmd_render)

    s = sub.add_parser("check", help="hold a finished render against its shot list and the camera files")
    s.add_argument("shots")
    s.add_argument("video")
    s.add_argument("--frames", type=int, default=40, help="output frames to hold against their source (40)")
    s.add_argument("--jobs", type=int, default=4, help="frames looked at side by side (4)")
    s.add_argument("--no-grade", dest="grade", action="store_false", help="for a file made with render --no-grade")
    s.add_argument("--seed", type=int, default=1)
    s.set_defaults(fn=cmd_check)

    s = sub.add_parser("mlt", help="write a shot list as an MLT project")
    s.add_argument("shots")
    s.add_argument("-o", "--output", default="talk.mlt")
    s.add_argument("--blend", default="composite", choices=["composite", "qtblend", "frei0r.cairoblend"],
                   help="how tracks are laid over each other (composite is in every MLT; Kdenlive uses qtblend)")
    s.set_defaults(fn=cmd_mlt)
    a = ap.parse_args()
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
