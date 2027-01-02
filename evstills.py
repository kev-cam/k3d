#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""evstills - which stills (and loose clips) belong to which event, and when each was taken.

  evstills.py index TREE [TREE ...] --index INDEX.jsonl [--part FOLDER ...] [--exclude GLOB ...]
  evstills.py match --index INDEX.jsonl --events ROOT [--events ROOT ...] -o OUTDIR
                    [--only ORG/EVENT ...] [--timelines DIR] [--sessions FILE] [--slides SLIDES]
                    [--before MIN] [--after MIN]
  evstills.py flash VIDEO [VIDEO ...] --only ORG/EVENT  (plus the arguments of match)
  evstills.py page --only ORG/EVENT --slides SLIDES [--previews DIR]  (plus the arguments of match)
  evstills.py develop EVENT.json [EVENT.json ...] -o DIR [--size PIXELS] [--only-files GLOB ...] [--jobs N]

index   Read the capture data of every still, clip and sound file below each TREE into
        INDEX.jsonl (one line per file): capture time, camera body, lens, focal length,
        aperture, exposure time, ISO, picture size, orientation, flash; for clips also the
        length and the first video timestamp. Nothing is written to TREE. A rerun reads only
        files that are new or changed, so it is safe on a tree that is still being copied:
        a file modified in the last two minutes is read again next time. --part reads one
        folder of TREE at a time, which keeps each run on a slow disk short.
match   An event is a folder ROOT/<organization>/<event> of recordings, or ROOT/<event> when
        that folder holds recordings itself or the editing projects name it as an event.
        Its date comes from the folder name and from the times embedded in its recordings
        (a time that the file format defines as UTC is read in this machine's time zone).
        Every still and clip in the index whose camera was in use during the event is listed
        in OUTDIR/<ORG>__<EVENT>.json; OUTDIR/events.md is a table of all events.
        With several ROOTs (a fast copy first, then the originals) the first copy of a file wins.
        Some events keep their recordings elsewhere (a camera's clips left in the photo tree):
        --sessions names a kdsession result, and the recordings that an event's editing
        projects use then count as recordings of that event wherever they are.
flash   Find the flashes in the event's VIDEOs (a frame or two much brighter than the frames
        around it), pair them with the stills taken with flash, and run match again for that
        event. A still paired with a flash is timed to one frame; the pairs also measure the
        camera's clock, which tightens every other still from that body. Other people's
        flashes are common, so a pairing is taken only when chance cannot explain it (the
        rule is in pair_flashes); often there is none, and then nothing changes. The flashes
        found are kept in OUTDIR/<ORG>__<EVENT>.flashes.json, so match uses them from then on.
        A VIDEO may be a small copy named <recording name>.mp4 if it keeps the timestamps.
page    Look in each of the event's stills for a page of the slides (SLIDES is the result of
        "evslides.py event" for this event, or a folder of such results named <ORG>__<EVENT>.json;
        the event needs a timeline too). A still that shows a page was taken while the slide
        timeline has that page up, or before that timeline starts or after it ends, where
        nobody knows what the display showed. One correction of the body's clock must satisfy
        all such stills of that body; when that leaves one short stretch it tightens the body's
        other stills as well, and when it leaves several a still lists them (`t_event_options`).
        What was found is kept in OUTDIR/<ORG>__<EVENT>.pages.json; match uses it when it is
        given --slides. Needs OpenCV.
        A raw still is looked at through a JPEG copy of the same exposure, or through the JPEG
        that the camera put inside the raw file (taken out into --previews DIR).
develop Turn the stills of an event (EVENT.json as written by match) into pictures for the 3D rebuild, always
        from the raw file when there is one: the JPEG beside it is a preview with 8 bits, the raw has 12 to 14,
        which is what holds the dark half of a room next to a lit display. Writes, for each still, DIR/<name>.tif
        (16 bits, sRGB curve, full size or --size, upright, nothing brightened,
        sharpened or cleaned of noise) and DIR/<name>.view.jpg
        (8 bits, shadows lifted, for looking and for matching), and DIR/photos.json with where each came from,
        its size, focal length in pixels, exposure and time. All raw stills of one run get ONE white
        balance, the middle of what the camera chose, so that a wall keeps its colour from photo to photo.
        A still without a raw file is taken from its JPEG and says so. Needs rawpy and OpenCV.

Camera clocks. Each recording carries the clock of the camera that made it. Each body that
took stills is compared with those clocks, and the result says how:
  same camera   the body also made recordings of this event: its stills are timed against them;
  flash         measured from flashes seen in the video (exact);
  hour step     the embedded times fit as they are, or fit only when moved by whole hours
                (a clock left in another time zone); the minutes are then unchecked;
  page          (after hour step) narrowed by the pages of the slides seen in the stills;
  day           no recording of the event carries a time: stills of the folder's day are listed;
  folder only   the stills are kept in the event folder but stamped days away: no moment is given.
Every still carries `pm_s`, the honest plus-or-minus of its moment in seconds, and `evidence`.

Times in the output: `camera_time` is what the camera wrote; `at` names a recording and the
moment in that file's own timestamps (`t_file`; `during` says whether the recording was
running then); `time` is the same moment on that recording's clock; `t_event` is event time,
when --timelines has <ORG>__<EVENT>.json (as written by evsync.py scan). With a timeline the
recordings are also compared with each other: `reference_clock` names the one the event is
read on, and each recording's `clock_ahead_s` says how far its own clock is from that one.

Needs Python 3, exiftool and ffmpeg; numpy for flash; OpenCV (cv2) for page; rawpy and OpenCV for develop.
"""
import argparse, calendar, contextlib, datetime, fnmatch, hashlib, json, math, os, re, shutil, subprocess, sys, tempfile, time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

STILL = {".jpg", ".jpeg", ".tif", ".tiff", ".png", ".heic", ".heif", ".cr2", ".cr3", ".crw", ".nef",
         ".arw", ".dng", ".raf", ".orf", ".rw2"}
CLIP = {".mp4", ".mov", ".mts", ".m2ts", ".avi", ".mkv", ".m4v", ".mpg", ".mpeg", ".3gp", ".mod",
        ".mxf", ".wmv", ".m2t", ".webm", ".vob"}
SOUND = {".wav", ".mp3", ".m4a", ".flac", ".aac", ".ogg"}
QUICKTIME = {"MP4", "MOV", "M4V", "3GP", "3G2", "M4A", "HEIC"}       # their CreateDate is UTC by the format
DERIVED = {"proxy", "thumbs", "titles", ".backup", "tmp", ".thumbnails"}   # folders that hold no originals
TAGS = ["-DateTimeOriginal", "-SubSecTimeOriginal", "-CreateDate", "-MediaCreateDate", "-CreationDate",
        "-OffsetTimeOriginal", "-TimeZone#", "-Make", "-Model", "-SerialNumber", "-InternalSerialNumber",
        "-LensModel", "-LensID", "-LensSerialNumber", "-FocalLength#", "-FocalLength35efl#", "-FNumber#",
        "-ExposureTime#", "-ISO#", "-ImageWidth", "-ImageHeight", "-Orientation#", "-Rotation#", "-Flash#",
        "-FileNumber", "-Duration#", "-VideoFrameRate#", "-FileType", "-Error"]
SETTLE = 120            # seconds a file must have been left alone before its reading is final
BATCH = 200             # files per exiftool run
DAY = 86400.0
GAP = 3 * 3600.0        # recordings further apart than this are separate sittings
STEP_PM = 1800.0        # plus-or-minus for two clocks that were each set by hand, never compared
#                         (measured at real events: a compact 8 minutes from a camcorder, two camcorders 30 minutes apart)
SAME_PM = 2.0           # plus-or-minus for a still against a clip from the same body
# flash detection, on a 32 x 18 grey copy of each frame (each field, for interlaced video)
FW, FH = 32, 18
RISE, RISE_REL = 4.0, 0.03      # a cell is lit when it beats the frames two before and two after by this
LIT_FRAME, LIT_FLASH = 0.10, 0.15   # share of the picture lit: to look at a frame, to call it a flash
FLASH_FRAMES = 3                # a flash lasts at most this many frames (fields); longer is lighting
SEARCH = 4500.0                 # how far from the first estimate a flash match may lie when nothing says otherwise, seconds
# the page on the display
PAGE_WIDTH = 2400               # stills are searched at this width
VIEWABLE = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}      # what picture readers open; raw files need their embedded JPEG
PAGE_POINTS = 15                # matched points that one plane must explain before a page counts as seen
PAGE_SAME = 0.6                 # pages with this share of the best page's points look the same (a build of one slide)
FAR = 1e9                       # seconds: further than any event lasts
TOL = 0.8                       # stills stamped in whole seconds scatter this much around the flashes
FINE = 0.15                     # stills stamped in hundredths of a second scatter this much


def die(msg):
    print("evstills: " + msg, file=sys.stderr)
    sys.exit(1)


def need(prog):
    if not shutil.which(prog):
        die(f"{prog} not found; install it (exiftool is package libimage-exiftool-perl)")


# ---------------------------------------------------------------- times

DT = re.compile(r"(\d{4})[:-](\d\d)[:-](\d\d)[ T](\d\d):(\d\d):(\d\d)(\.\d+)?\s*(Z|[+-]\d\d:?\d\d)?")
NAME_T = [re.compile(r"(?<!\d)(20\d\d)-(\d\d)-(\d\d)[ _T](\d\d)[-.:h](\d\d)[-.:m](\d\d)(?!\d)"),
          re.compile(r"(?<!\d)(20\d\d)(\d\d)(\d\d)[_-](\d\d)(\d\d)(\d\d)(?!\d)")]


def parse_dt(s):
    """(datetime, fraction of a second, time zone in minutes or None) from a date tag, or None."""
    m = DT.match(str(s or "").strip())
    if not m:
        return None
    try:
        t = datetime.datetime(*map(int, m.groups()[:6]))
    except ValueError:
        return None
    if not 1995 <= t.year <= 2100:
        return None
    tz = None
    if m[8]:
        z = m[8].replace(":", "")
        tz = 0 if z == "Z" else (1 if z[0] == "+" else -1) * (int(z[1:3]) * 60 + int(z[3:5]))
    return t, float(m[7] or 0), tz


def iso(t, places=0):
    """Seconds on a camera clock (as secs() gives them) back to text."""
    whole, part = divmod(math.floor(t * 10 ** places + 0.5 - 1e-6), 10 ** places)    # a half goes down, always
    out = (datetime.datetime(1970, 1, 1) + datetime.timedelta(seconds=whole)).strftime("%Y-%m-%dT%H:%M:%S")
    return out + ("." + str(part).zfill(places) if places else "")


def secs(text):
    """Clock text to seconds. Clock readings are compared with each other, never with UTC."""
    t, frac, _ = parse_dt(text)
    return calendar.timegm(t.timetuple()) + frac


def clock(r):
    """An index record's time as seconds on a local clock. A time that the file format defines
    as UTC (recordings of online meetings, phones, capture boxes) is read in this machine's
    time zone, summer time included: the events are taken to have happened where it is."""
    t = secs(r["time"])
    return t if r.get("basis") != "utc" else calendar.timegm(time.localtime(int(t))) + t % 1


def capture_time(x, path):
    """When the file says it was made: dict(time, time_src, basis, tz_min, subsec), or {}.
    basis: 'camera' (the camera's own local clock), 'utc' (the format says UTC), 'name'."""
    kind = str(x.get("FileType") or "")
    for tag in ("DateTimeOriginal", "CreationDate", "CreateDate", "MediaCreateDate"):
        d = parse_dt(x.get(tag))
        if not d:
            continue
        t, frac, tz = d
        basis = "utc" if tag in ("CreateDate", "MediaCreateDate") and kind in QUICKTIME else "camera"
        sub = str(x.get("SubSecTimeOriginal", "")).strip()
        if tag == "DateTimeOriginal" and not frac and sub.isdigit():
            frac = float("0." + sub)
        if tz is None:
            o = parse_dt("2000:01:01 00:00:00" + str(x.get("OffsetTimeOriginal") or ""))
            tz = o[2] if o and o[2] is not None else x.get("TimeZone")
            tz = tz if isinstance(tz, (int, float)) else None
        out = {"time": t.strftime("%Y-%m-%dT%H:%M:%S") + (f"{frac:.2f}"[1:] if frac else ""),
               "time_src": tag, "basis": basis, "subsec": bool(frac)}
        if tz is not None:
            out["tz_min"] = int(tz)
        return out
    for rx in NAME_T:
        m = rx.search(os.path.basename(path))
        d = parse_dt("%s:%s:%s %s:%s:%s" % m.groups()) if m else None
        if d:
            return {"time": d[0].strftime("%Y-%m-%dT%H:%M:%S"), "time_src": "file name", "basis": "name",
                    "subsec": False}
    return {}


# ---------------------------------------------------------------- index

def num(v, places=None):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f):
        return None
    return round(f, places) if places is not None else f


def run_exiftool(paths):
    """Capture data for many files in one exiftool run: {path: tags}. Read-only."""
    if not paths:
        return {}
    with tempfile.NamedTemporaryFile("w", suffix=".args", delete=False, encoding="utf-8") as f:
        f.write("\n".join(paths) + "\n")
    try:
        p = subprocess.run(["exiftool", "-json", "-fast", "-q", "-q", "-charset", "filename=utf8",
                            "-api", "largefilesupport=1", *TAGS, "-@", f.name],
                           capture_output=True, text=True, errors="replace")
        out = json.loads(p.stdout) if p.stdout.strip() else []
    except ValueError:
        out = None
    finally:
        os.unlink(f.name)
    if out is None:                     # one file spoiled the answer: ask again, one at a time
        if len(paths) == 1:
            return {paths[0]: {"Error": "exiftool gave no usable answer"}}
        res = {}
        for q in paths:
            res.update(run_exiftool([q]))
        return res
    return {o.get("SourceFile"): o for o in out}


def run_ffprobe(path):
    """Length, first video timestamp, frame rate and size of a clip or sound file."""
    try:
        p = subprocess.run(["ffprobe", "-v", "error", "-probesize", "1000000", "-show_entries",   # 1 MB is enough
                            "format=start_time,duration:stream=codec_type,start_time,avg_frame_rate,"
                            "field_order,width,height", "-of", "json", path],
                           capture_output=True, text=True, errors="replace", timeout=300)
        d = json.loads(p.stdout or "{}")
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return {}
    out = {"duration_s": num(d.get("format", {}).get("duration"), 3)}
    for s in d.get("streams", []):
        if s.get("codec_type") == "video":
            n, _, q = str(s.get("avg_frame_rate") or "0/1").partition("/")
            out.update(video_start=num(s.get("start_time"), 6), width=s.get("width"), height=s.get("height"),
                       fps=round(float(n) / float(q), 4) if num(n) and num(q) else None,
                       field_order=s.get("field_order"))
            break
    return {k: v for k, v in out.items() if v is not None}


def record(path, tree, rel, st, x, probe, now):
    """One index line from what exiftool (x) and ffprobe (probe) said about a file."""
    ext = os.path.splitext(path)[1].lower()
    kind = "still" if ext in STILL else "clip" if ext in CLIP else "sound"
    r = {"path": path, "tree": tree, "rel": rel, "size": st.st_size, "mtime": int(st.st_mtime),
         "settled": now - st.st_mtime > SETTLE, "kind": kind,
         "read": "ok" if x and not x.get("Error") else "failed: " + str(x.get("Error") or "no answer")}
    r.update(capture_time(x, path))
    make, model = str(x.get("Make") or "").strip(), str(x.get("Model") or "").strip()
    serial = str(x.get("SerialNumber") or x.get("InternalSerialNumber") or "").strip()
    body = model if make and model.lower().startswith(make.lower().split()[0]) else (make + " " + model).strip()
    if body and serial:
        body += " #" + serial[-4:]
    lens = str(x.get("LensModel") or "").strip()
    if not lens:
        lid = str(x.get("LensID") or "").strip()
        if lid.lower().startswith("unknown "):          # a compact camera's own zoom
            lens = "built-in " + lid[8:]
        elif lid and not lid.isdigit() and not lid.lower().startswith("unknown"):
            lens = lid
    fl = x.get("Flash")
    r.update(type=x.get("FileType"), body=body or None, serial=serial or None, lens=lens or None,
             lens_serial=str(x.get("LensSerialNumber") or "").strip() or None,
             focal_mm=num(x.get("FocalLength"), 1), focal35_mm=num(x.get("FocalLength35efl"), 1),
             fnumber=num(x.get("FNumber"), 1), exposure_s=num(x.get("ExposureTime"), 6), iso=num(x.get("ISO"), 0),
             width=num(x.get("ImageWidth"), 0), height=num(x.get("ImageHeight"), 0),
             orientation=num(x.get("Orientation"), 0), rotation=num(x.get("Rotation"), 0),
             file_number=str(x.get("FileNumber")) if x.get("FileNumber") else None,
             duration_s=num(x.get("Duration"), 3), fps=num(x.get("VideoFrameRate"), 4))
    if kind == "still":
        r["flash"] = bool(int(fl) & 1) if isinstance(fl, (int, float)) else None
        r.pop("duration_s"), r.pop("fps")
    else:
        r.pop("focal35_mm")             # exiftool has no sensor size to work it out for a clip
        r.update(probe)
    return {k: v for k, v in r.items() if v is not None}


def load_index(path):
    """{path: record}; a later line for the same file replaces an earlier one."""
    out = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                    out[r["path"]] = r
                except (ValueError, KeyError):           # a line cut short by an interrupted run
                    pass
    return out


def walk(tree, exclude, parts=()):
    """Media files below tree, or only below the folders named in parts (paths below tree;
    '.' or 'X/.' = only the files directly at the top or directly in X)."""
    for part in parts or [""]:
        flat = part == "." or part.endswith("/.")
        for d, dirs, files in os.walk(os.path.normpath(os.path.join(tree, part))):
            dirs[:] = [] if flat else sorted(x for x in dirs if x.lower() != "k3d")      # k3d: this project's own results
            for f in sorted(files):
                if os.path.splitext(f)[1].lower() in STILL | CLIP | SOUND:
                    path = os.path.join(d, f)
                    rel = os.path.relpath(path, tree).replace(os.sep, "/")
                    if not any(fnmatch.fnmatch(rel, g) for g in exclude):
                        yield path, rel


def in_parts(rel, parts):
    """Is the file rel (a path below the tree) inside one of the parts that walk() was given?"""
    d = os.path.dirname(rel)
    return not parts or any(d == p[:-2].rstrip("/") if p == "." or p.endswith("/.") else rel.startswith(p.rstrip("/") + "/")
                            for p in parts)


@contextlib.contextmanager
def writing(index):
    """Only one run at a time writes to an index. Runs that read different folders may overlap."""
    try:
        import fcntl, hashlib
    except ImportError:                       # no such lock on this system: do not overlap runs there
        yield
        return
    name = "evstills-" + hashlib.md5(os.path.abspath(index).encode()).hexdigest()[:12] + ".lock"
    with open(os.path.join(tempfile.gettempdir(), name), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def cmd_index(a):
    need("exiftool"), need("ffprobe")
    idx = load_index(a.index)
    os.makedirs(os.path.dirname(os.path.abspath(a.index)), exist_ok=True)
    top_of = lambda rel: rel.split("/")[0] if "/" in rel else "."
    done = []
    with ThreadPoolExecutor(4) as pool:
        for tree in a.trees:
            tree = os.path.abspath(tree)
            if not os.path.isdir(tree):
                print(f"{tree}: not there, skipped")
                continue
            now, seen, todo, top = time.time(), set(), [], Counter()
            for path, rel in walk(tree, a.exclude, a.part):
                try:
                    st = os.stat(path)
                except OSError:
                    continue
                seen.add(path)
                top[top_of(rel)] += 1
                r = idx.get(path)
                if not (r and r["size"] == st.st_size and r["mtime"] == int(st.st_mtime) and r.get("settled")
                        and (r["read"] == "ok" or not a.retry)):
                    todo.append((path, rel, st))
            print(f"{tree}: {len(seen)} files, {len(todo)} to read; top folders: "
                  + ", ".join(f"{k} ({v})" for k, v in sorted(top.items())), flush=True)
            for i in range(0, len(todo), BATCH):
                chunk = todo[i:i + BATCH]
                tags = run_exiftool([p for p, _, _ in chunk])
                clips = [p for p, _, _ in chunk if os.path.splitext(p)[1].lower() not in STILL]
                probes = dict(zip(clips, pool.map(run_ffprobe, clips)))
                lines = [json.dumps(record(path, tree, rel, st, tags.get(path, {}), probes.get(path, {}), now)) + "\n"
                         for path, rel, st in chunk]
                with writing(a.index), open(a.index, "a", encoding="utf-8") as log:
                    log.writelines(lines)     # kept even if the run is stopped before the end
                print(f"  read {min(i + BATCH, len(todo))}/{len(todo)}", flush=True)
            # an empty tree is more likely unmounted than emptied
            gone = [p for p, r in idx.items() if r["tree"] == tree and p not in seen and in_parts(r["rel"], a.part)] if seen else []
            done.append((tree, len(todo), gone))
    with writing(a.index):
        idx = load_index(a.index)             # with the lines that overlapping runs added meanwhile
        runs = []
        for tree, n, gone in done:
            for p in gone:
                idx.pop(p, None)
            mine = [r for r in idx.values() if r["tree"] == tree]
            top = Counter(top_of(r["rel"]) for r in mine)
            runs.append({"when": time.strftime("%Y-%m-%dT%H:%M:%S"), "tree": tree, "files": len(mine),
                         "read_now": n, "no_longer_there": len(gone),
                         "not_settled": sum(not r["settled"] for r in mine),
                         "failed": sum(r["read"] != "ok" for r in mine),
                         "without_time": sum("time" not in r for r in mine), "top_folders": dict(sorted(top.items()))})
        tmp = a.index + ".tmp"                # rewrite without the replaced lines
        with open(tmp, "w", encoding="utf-8") as f:
            for p in sorted(idx):
                f.write(json.dumps(idx[p]) + "\n")
        os.replace(tmp, a.index)
        with open(a.index + ".runs", "a", encoding="utf-8") as f:
            for r in runs:
                f.write(json.dumps(r) + "\n")
    for r in runs:
        print(f"{r['tree']}: {r['files']} files in the index, {r['read_now']} read now, "
              f"{r['not_settled']} still being written, {r['failed']} unreadable, {r['without_time']} without a time")


# ---------------------------------------------------------------- events

FOLDER_DATE = [(re.compile(r"(?<!\d)(20\d\d)[-_. ]?(\d\d)[-_. ]?(\d\d)(?!\d)"), "day"),
               (re.compile(r"(?<!\d)()(\d\d)[-_.](\d\d)[-_.](\d\d)(?!\d)"), "day"),
               (re.compile(r"(?<!\d)(20\d\d)[-_. ](\d\d)(?!\d)"), "month"),
               (re.compile(r"(?<!\d)(20\d\d)(?!\d)"), "year")]


def folder_date(event, order=(0, 1, 2)):
    """(first second, last second + 1, 'day' | 'month' | 'year') named by an event folder, or None.
    order: where year, month and day stand in a name like 05-03-21; only such names can be read another way."""
    for rx, prec in FOLDER_DATE if order == (0, 1, 2) else FOLDER_DATE[1:2]:
        for part in reversed(event.split("/")):
            m = rx.search(part)
            if not m:
                continue
            g = [int(v) for v in m.groups() if v]
            g = [g[k] for k in order] if len(g) == 3 else g
            y = g[0] if g[0] > 99 else 2000 + g[0]
            mo, d = (g[1] if len(g) > 1 else 1), (g[2] if len(g) > 2 else 1)
            try:
                t0 = datetime.datetime(y, mo, d)
            except ValueError:
                continue
            t1 = (t0 + datetime.timedelta(days=1) if prec == "day" else
                  datetime.datetime(y + mo // 12, mo % 12 + 1, 1) if prec == "month" else datetime.datetime(y + 1, 1, 1))
            return calendar.timegm(t0.timetuple()), calendar.timegm(t1.timetuple()), prec
    return None


def event_name(rel, known=(), tops=()):
    """Event of a file from its path below an events root: <org>/<event>, or <event> when the
    top folder is itself an event: it is one of the known events, or it holds recordings
    directly (tops). Folders inside an event belong to it."""
    parts = rel.split("/")
    if len(parts) < 2 or any(p.lower() in DERIVED for p in parts[:-1]):
        return None
    if len(parts) > 2 and "/".join(parts[:2]) in known:
        return "/".join(parts[:2])
    if parts[0] in known or parts[0] in tops:
        return parts[0]
    return parts[0] if len(parts) == 2 else "/".join(parts[:2])


def sittings(files, fdate):
    """When the event was recorded: [[start, end, [records]]] on the recording cameras' clocks."""
    timed = [r for r in files if r["kind"] != "still" and "time" in r]
    if any(r["basis"] != "utc" for r in timed):          # local clocks (cameras, file names), when there are any
        timed = [r for r in timed if r["basis"] != "utc"]
    out = []
    for r in sorted(timed, key=clock):
        s = clock(r)
        e = s + r.get("duration_s", 0)
        if out and s <= out[-1][1] + GAP:
            out[-1][1] = max(out[-1][1], e)
            out[-1][2].append(r)
        else:
            out.append([s, e, [r]])
    dur = lambda c: sum(r.get("duration_s", 0) for r in c[2])
    if fdate:                                 # a sitting must agree with the folder name, give or take a day
        keep = [c for c in out if c[0] < fdate[1] + DAY and c[1] > fdate[0] - DAY]
    else:                                     # no date in the name: drop the odd short file from another day
        longest = max(map(dur, out), default=0)
        keep = [c for c in out if dur(c) >= 0.1 * longest]
    if keep and not fdate:                    # no date to go by: a clock that was never set reads years early
        last = max(c[0] for c in keep)
        keep = [c for c in keep if last - c[0] <= 366 * DAY]
    return keep, [c for c in out if c not in keep]


def chains(files):
    """The event's video recordings. A camera splits a long recording into files whose
    timestamps run on, so a recording is a chain: zero = camera clock at timestamp 0."""
    out = []
    vids = [r for r in files if r["kind"] == "clip" and "time" in r and "video_start" in r]
    for r in sorted(vids, key=lambda r: (os.path.dirname(r["path"]), clock(r), r["path"])):
        zero, p1 = clock(r) - r["video_start"], r["video_start"] + r.get("duration_s", 0)
        c = out[-1] if out else None
        if (c and c["dir"] == os.path.dirname(r["path"]) and c["basis"] == r["basis"]
                and abs(r["video_start"] - c["p1"]) < 1.0 and abs(zero - c["zero"]) < 3.0):
            c["files"].append(r)
            c["p1"] = p1
        else:
            out.append({"dir": os.path.dirname(r["path"]), "basis": r["basis"], "zero": zero,
                        "p0": r["video_start"], "p1": p1, "files": [r], "body": r.get("body")})
    return out


def place(t, cands):
    """Put a still on a recording. t: the still's own clock; cands: [(chain, what the still's
    clock read at the chain's timestamp 0, plus-or-minus of that)]. A recording that was
    running at that moment is preferred, then the better known one, then the longer one.
    Returns (chain, file record, timestamp in the file, running then?, plus-or-minus) or None."""
    best = None
    for c, zero, pm in cands:
        p = t - zero
        d = 0.0 if c["p0"] <= p <= c["p1"] else min(abs(p - c["p0"]), abs(p - c["p1"]))
        key = (d > 0, pm, d, c["p0"] - c["p1"])
        if best is None or key < best[0]:
            best = (key, c, p, pm)
    if not best:
        return None
    key, c, p, pm = best
    return c, file_at(c, p), p, not key[0], pm


def file_at(c, p):
    """The file of a recording that holds timestamp p (the nearest one if none does)."""
    return min(c["files"], key=lambda r: 0.0 if r["video_start"] <= p <= r["video_start"] + r.get("duration_s", 0)
               else min(abs(p - r["video_start"]), abs(p - r["video_start"] - r.get("duration_s", 0))))


def merge(ivs):
    """Intervals sorted, with those that touch or overlap made one."""
    out = []
    for a, b in sorted(ivs):
        if out and a <= out[-1][1] + 1e-6:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def cut(sets):
    """What several sets of intervals have in common: [[(a, b), ...], ...] -> [(a, b), ...]."""
    out = None
    for ivs in sets:
        out = sorted(ivs) if out is None else [(max(a, c), min(b, d)) for a, b in out for c, d in sorted(ivs)
                                               if max(a, c) <= min(b, d)]
    return out or []


def load_slides(where, event):
    """({page image: [(start, end)]}, (start, end) of the whole slide timeline) in event time,
    from the result of "evslides.py event" (a file, or a folder of files named <ORG>__<EVENT>.json)."""
    path = os.path.join(where, event.replace("/", "__") + ".json") if where and os.path.isdir(where) else where
    if not path or not os.path.exists(path):
        return {}, None
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    if d.get("time") != "event":              # each recording's own times: no use here without the sync
        return {}, None
    shown, ends = defaultdict(list), []
    for e in d.get("timeline", []):
        if e.get("end", 0) > e.get("start", 0):
            ends += [e["start"], e["end"]]
        img = e.get("image_path") or (e.get("image") and os.path.join((d.get("deck") or {}).get("folder") or "", e["image"]))
        if img and e.get("kind") in ("deck", "captured") and e["end"] > e["start"]:
            shown[img].append((e["start"], e["end"]))
    return dict(shown), ((min(ends), max(ends)) if ends else None)


def hour_step(times, wins, before, after):
    """Does a body's clock fit the event as it is, or only when moved by whole hours?
    Returns (shift in seconds, other shifts that fit about as well, {shift: (stills inside
    the event, of them while a camera was recording)}). A still taken while recording counts
    twice. The clock is left alone unless a shift fits clearly better and explains nearly
    everything the body took around that day."""
    def fit(k):
        ins = sum(any(w0 - before <= t - k <= w1 + after for w0, w1 in wins) for t in times)
        rec = sum(any(w0 <= t - k <= w1 for w0, w1 in wins) for t in times)
        return ins, rec
    fits = {h * 3600: fit(h * 3600) for h in range(-14, 15)}
    best = max(fits, key=lambda k: (sum(fits[k]), -abs(k)))
    take = 0
    if fits[best][0] >= 3 and sum(fits[best]) >= 1.5 * sum(fits[0]) + 1 and fits[best][0] >= 0.8 * len(times):
        take = best
    also = sorted((k for k in fits if k != take and fits[k][0] and sum(fits[k]) >= 0.9 * sum(fits[take])),
                  key=lambda k: (-sum(fits[k]), abs(k)))[:3]
    return take, also, fits


def load_timeline(folder, event):
    """{recording file name: (rate, offset)} from an evsync result for this event, if there is one."""
    path = os.path.join(folder or "", event.replace("/", "__") + ".json")
    if not folder or not os.path.exists(path):
        return {}
    out = {}
    with open(path, encoding="utf-8") as f:
        for c in json.load(f).get("cameras", []):
            s = c.get("in_recording") or (c.get("sync") if (c.get("sync") or {}).get("ok") else None)
            if s and s.get("rate") is not None and s.get("offset") is not None:
                out[os.path.basename(c["file"]).lower()] = (s["rate"], s["offset"])
    return out


def pair_flashes(stills, flashes, search=SEARCH, tol=TOL, fine=FINE, looked=None):
    """Pair stills taken with flash with flashes seen in a video.
    stills: [(first estimate of the moment in video time, stamped to a fraction of a second?)];
    flashes: [video time]; looked: [(start, end)] the stretches of video time that were
    searched for flashes. Finds the one correction that puts the most stills on a flash:
    first from the finely stamped stills alone, then from all of them. Other people's
    flashes make chance pairs common (a real recording of 8 minutes held 28 flashes, none of
    them this camera's), so an answer is taken only if
      - it pairs three stills or more and would turn up by chance less than once in a hundred tries;
      - four in five of the flash stills that it puts inside the searched video have their
        flash there (a camera that sees this body's flash usually sees nearly every one). Half is
        enough when the answer would turn up by chance less than once in a million tries and the
        next best pairs at least three stills fewer: a photographer who turns round, or points
        the flash at a wall, leaves some flashes unseen;
      - the next best answer pairs at least two stills fewer, or, when the answer pairs four
        or more, every answer that comes within one of it fails the four-in-five rule.
    Returns (correction to add to the estimates, spread, {still: flash}, stills on the next
    best answer, chance) or None."""
    def best(which, width):
        diffs = sorted((p - stills[i][0], i) for i in which for p in flashes if abs(p - stills[i][0]) <= search)
        if not diffs:
            return None
        found, lo = [], 0
        for hi in range(len(diffs)):
            while diffs[hi][0] - diffs[lo][0] > width:
                lo += 1
            found.append((len({i for _, i in diffs[lo:hi + 1]}), lo, hi))
        n, lo, hi = max(found, key=lambda v: v[0])
        centre = diffs[(lo + hi) // 2][0]
        others = [(m, diffs[(x + y) // 2][0]) for m, x, y in found
                  if diffs[x][0] > centre + width or diffs[y][0] < centre - width]
        second = max((m for m, _ in others), default=0)
        span = diffs[-1][0] - diffs[0][0] + width
        lam = len(diffs) * width / span               # differences a window of this width holds on average
        tail = 1.0 - sum(math.exp(-lam) * lam ** k / math.factorial(k) for k in range(n))
        chance = tail * span / width
        if n < 3 or chance >= 0.01 or (n < second + 2 and n < 4):
            return None
        rivals = sorted({round(c, 1) for m, c in others if m >= n - 1}) if n < second + 2 else []
        return centre, second, chance, rivals

    def settle(delta):
        """Pair each still with the nearest flash after the correction, centre on the pairs, pair again."""
        pairs = {}
        for _ in range(2):
            pairs = {}
            for i, (t, sub) in enumerate(stills):
                j = min(range(len(flashes)), key=lambda j: abs(flashes[j] - t - delta))
                if abs(flashes[j] - t - delta) <= (fine if sub else tol):
                    pairs[i] = j
            use = [flashes[j] - stills[i][0] for i, j in pairs.items() if stills[i][1]] or \
                  [flashes[j] - stills[i][0] for i, j in pairs.items()]
            if not use:
                return delta, {}
            delta = sorted(use)[len(use) // 2]
        return delta, pairs

    def holds(delta, pairs, share=0.8):
        due = [i for i, (t, sub) in enumerate(stills) if any(a + tol <= t + delta <= b - tol for a, b in looked)]
        return sum(1 for i in due if i in pairs) >= share * len(due)

    if not flashes:
        return None
    sharp = [i for i, s in enumerate(stills) if s[1]]
    got = (best(sharp, 2 * fine) if len(sharp) >= 3 else None) or best(range(len(stills)), 2 * tol)
    if not got:
        return None
    delta, second, chance, rivals = got
    delta, pairs = settle(delta)
    sure = chance < 1e-6 and len(pairs) >= second + 3
    if not pairs or (looked is not None and not holds(delta, pairs, 0.5 if sure else 0.8)):
        return None
    if rivals and (looked is None or any(holds(*settle(c)) for c in rivals)):
        return None                                   # another answer is as good: no answer
    dev = sorted(abs(flashes[j] - stills[i][0] - delta) for i, j in pairs.items() if stills[i][1])
    spread = dev[-1] if dev else sorted(abs(flashes[j] - stills[i][0] - delta) for i, j in pairs.items())[len(pairs) // 2]
    return delta, spread, pairs, second, chance


def load_sessions(path, idx):
    """{event: [index records]}: the recordings that each event's editing projects use and that
    are kept somewhere else than the event folder (a kdsession result: projects[].event and
    .sources[].now, for the sources that were found)."""
    out = defaultdict(dict)
    if path:
        with open(path, encoding="utf-8") as f:
            for p in json.load(f).get("projects", []):
                for s in p.get("sources", []):
                    r = idx.get(s.get("now") or "")
                    if r and r["kind"] != "still" and s.get("state") in ("present", "moved"):
                        out[p.get("event")][r["path"]] = r
    return {ev: list(rs.values()) for ev, rs in out.items()}


def match_event(event, files, photos, a, trees, linked=()):
    """Everything known about one event's stills, as the dict that is written to its file.
    linked: recordings of the event that are kept outside its folder."""
    fdate = folder_date(event)
    linked = [r for r in linked if r["path"] not in {f["path"] for f in files}]
    sits, odd = sittings(files + linked, fdate)
    how_read = []
    for order, name in (((2, 1, 0), "day-month-year"), ((2, 0, 1), "month-day-year")):
        alt = None if sits or not odd else folder_date(event, order)      # 05-03-21 says which day only to who wrote it:
        if alt and sittings(files + linked, alt)[0]:                      # the recordings' own stamps decide
            fdate, (sits, odd) = alt, sittings(files + linked, alt)
            how_read = [f"The date in the folder name is read as {name}: read as year-month-day, no recording fits it."]
    notes = how_read + [f"{len(rs)} recordings are stamped {iso(s)[:10]}, which does not fit the folder name or the rest of the event: "
             f"a camera clock was wrong, or they belong elsewhere ({', '.join(sorted(os.path.basename(r['path']) for r in rs)[:6])})."
             for s, e, rs in odd]
    wins = [(s, e) for s, e, _ in sits]
    before, after = a.before * 60.0, a.after * 60.0
    if not wins and fdate and fdate[2] == "day":
        wins, before, after = [(fdate[0], fdate[1])], 0.0, 0.0
        notes.append("No recording in the folder carries a usable time: the event is taken as the whole day in the folder name.")
    elif not wins:
        notes.append("No recording carries a time that agrees with the folder name, and the name gives no day: "
                     "nothing to match stills against.")
    zulu = [r for _, _, rs in sits for r in rs if r["basis"] == "utc"]
    if zulu:
        notes.append(f"{len(zulu)} recordings that date this event are stamped in UTC (online meetings, phones, capture boxes): "
                     f"read in this machine's time zone, {(clock(zulu[0]) - secs(zulu[0]['time'])) / 3600:+g} h that day.")
    untimed = sum(1 for r in files if r["kind"] != "still" and "time" not in r)
    if untimed:
        notes.append(f"{untimed} recordings in the folder carry no time (sound recorders, edits, screen recordings).")
    chs = chains([r for _, _, rs in sits for r in rs])
    tl = load_timeline(a.timelines, event)
    inside = {r["path"] for r in files}
    used = inside | {r["path"] for r in linked}           # not to be listed again as loose clips

    # With an event timeline every synced recording can be read on one clock, the reference:
    # a recording named by a computer's clock if there is one, else the longest. Cameras set by
    # hand differ by minutes (30 minutes between two camcorders at one real event), so this
    # both measures the recording cameras' clocks and gives the event one consistent time.
    base = lambda r: os.path.basename(r["path"]).lower()
    synced = {i: next(tl[base(r)] for r in c["files"] if base(r) in tl)
              for i, c in enumerate(chs) if any(base(r) in tl for r in c["files"])}
    ref = min(synced, key=lambda i: (chs[i]["basis"] != "name", chs[i]["p0"] - chs[i]["p1"]), default=None)
    for c in chs:
        c["on_ref"] = c["zero"]               # what the reference clock read at this recording's timestamp 0
    if ref is not None:
        r0, o0 = synced[ref]
        for i, (rate, off) in synced.items():
            chs[i]["on_ref"] = chs[ref]["zero"] + (off - o0) / r0
            chs[i]["ahead"] = chs[i]["zero"] - chs[i]["on_ref"]
        ends = []                             # the event's extent: everything on the timeline, whatever its own clock says
        for r in files + linked:
            if base(r) in tl and r.get("duration_s"):
                rate, off = tl[base(r)]
                p = r.get("video_start", 0.0)
                ends += [rate * p + off, rate * (p + r["duration_s"]) + off]
        span = (chs[ref]["zero"] + (min(ends) - o0) / r0, chs[ref]["zero"] + (max(ends) - o0) / r0)
        merged = []
        for s, e in sorted(wins + [span]):
            if merged and s <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], e)
            else:
                merged.append([s, e])
        wins = [tuple(w) for w in merged]
        off_clock = [f"{os.path.basename(chs[i]['files'][0]['path'])} {chs[i]['ahead']:+.0f} s" for i in sorted(synced)
                     if abs(chs[i]["ahead"]) >= 5]
        notes.append(f"Reference clock: {os.path.basename(chs[ref]['files'][0]['path'])} "
                     f"({'named by a computer clock' if chs[ref]['basis'] == 'name' else 'the longest synced recording'}). "
                     f"On it the event timeline runs {iso(span[0])} to {iso(span[1])[11:]}."
                     + (" Recording clocks that differ from it: " + ", ".join(off_clock) + "." if off_clock else ""))
    if linked:
        n = sum(1 for _, _, rs in sits for r in rs if r["path"] not in inside)
        notes.append(f"{len(linked)} recordings that this event's editing projects use are kept outside the event folder "
                     f"(named by {a.sessions}); {n} of them fit the folder date and count as recordings of the event.")

    looked = defaultdict(list)                # the stretches of each recording that were searched for flashes
    seen = defaultdict(list)                  # flashes found earlier in this event's video, by recording
    fpath = os.path.join(a.output, event.replace("/", "__") + ".flashes.json")
    if os.path.exists(fpath):
        with open(fpath, encoding="utf-8") as f:
            for v in json.load(f)["videos"]:
                for ci, c in enumerate(chs):
                    if any(r["rel"] == v["recording"] for r in c["files"]):
                        seen[ci] += [(x["t"], v["frame_s"]) for x in v["flashes"]]
                        if v.get("first") is not None:
                            looked[ci].append((v["first"], v["first"] + v["frames"] * v["frame_s"]))

    shown, slide_span = load_slides(getattr(a, "slides", None), event)
    pages = {}                                # the page of the slides that each still shows, found earlier by "page"
    ppath = os.path.join(a.output, event.replace("/", "__") + ".pages.json")
    if shown and os.path.exists(ppath):
        with open(ppath, encoding="utf-8") as f:
            pages = {k: v["pages"] for k, v in json.load(f)["stills"].items() if v.get("pages")}

    # every still or clip whose camera clock reads within 14 hours of the event, by body and kind of clock
    groups = defaultdict(list)
    lo = hi = 0.0
    if wins:
        lo, hi = min(w[0] for w in wins) - 14 * 3600 - before, max(w[1] for w in wins) + 14 * 3600 + after
        for r in photos:
            if "time" in r and r["path"] not in used and lo <= clock(r) <= hi:
                groups[(r.get("body") or "unknown camera", r["basis"])].append(r)
    for r in files:                           # photographs kept in the event folder itself
        if r["kind"] == "still" and r.get("body"):
            groups[(r["body"], r.get("basis", "camera"))].append(r)

    mid = lambda r: clock(r) + (0.0 if r.get("subsec") else 0.5)            # whole seconds are cut, not rounded
    near = lambda r: "time" in r and (not wins or lo <= clock(r) <= hi)     # a file kept in the event folder can be far off
    bodies, stills, clips = [], [], []
    for (body, basis), rs in sorted(groups.items()):
        shots = defaultdict(list)             # copies of one exposure (same body, moment and name) are one still
        for r in sorted(rs, key=lambda r: (-r["size"], len(r["path"]))):
            shots[(r.get("time", ""), os.path.splitext(os.path.basename(r["path"]))[0].lower())].append(r)
        timed = [v[0] for k, v in shots.items() if near(v[0])]
        shift, also, fits = hour_step([mid(r) for r in timed], wins, before, after) if sits else (0, [], {0: (0, 0)})
        mine = [c for c in chs if c["body"] == body and c["basis"] == basis]
        pm = STEP_PM
        if not wins:
            how = ("folder only: no recording carries a time and the folder name gives no day; the stills kept in the "
                   "folder are listed with their embedded times as they are")
        elif not sits:
            how = ("day: no recording of this event carries a time, so the stills stamped on the day in the folder name "
                   "are listed; their moments cannot be compared with a recording")
        elif mine:
            shift, also, pm = 0, [], SAME_PM
            how = "same camera: this body also made recordings of the event, so its stills are timed against those"
        elif shift:
            how = (f"hour step: the embedded times fit the event only when moved by {-shift / 3600:+g} h "
                   f"({fits[shift][0]} of {len(timed)} inside, against {fits[0][0]} as they are); minutes unchecked")
        else:
            how = (f"hour step: the embedded times fit the event as they are ({fits[0][0]} of the {len(timed)} stills and clips "
                   f"this body made within 14 hours fall inside it); both clocks were set by hand, minutes unchecked")
        if also:
            how += "; would fit about as well moved by " + ", ".join(f"{-(k - shift) / 3600:+g} h" for k in also)
            pm += max(abs(k - shift) for k in also)
        if basis == "utc":
            how += " (these files are stamped in UTC, read here in this machine's time zone)"
        first = {k: v for k, v in shots.items()          # in the event's time, or kept in the event folder itself
                 if (k[0] and any(w0 - before <= mid(v[0]) - shift <= w1 + after for w0, w1 in wins))
                 or any(q["path"] in inside for q in v)}
        if not first:
            continue
        if not timed and wins:
            shift, pm = 0, None
            how = ("folder only: kept in the event folder, but the embedded times are days from the event (a camera clock "
                   "that was never set, or pictures made at another time); no moment is given")

        # flashes: pair this body's flash stills with the flashes of each recording
        zeros, paired = {}, {}
        fl = [v[0] for v in first.values() if v[0].get("flash") and near(v[0])]
        for ci, fs in seen.items():
            c = chs[ci]
            got = pair_flashes([(mid(r) - shift - c["zero"], bool(r.get("subsec"))) for r in fl], [t for t, _ in fs],
                               search=(pm or 0) + 600, looked=looked[ci])     # as far as the clock is unknown, and a bit
            if got:
                delta, spread, pairs, second, chance = got
                good = max(spread, max(f for _, f in fs)) + 0.02      # no better than a frame of the video
                zeros[ci] = (c["zero"] + shift - delta, good, len(pairs), second)
                for i, j in pairs.items():
                    paired.setdefault(fl[i]["path"], (ci, *fs[j]))
        if zeros:
            ci = max(zeros, key=lambda k: zeros[k][2])
            z, spread, n, second = zeros[ci]
            tie = (f"flash: {n} of {len(fl)} flash stills paired with flashes in the video "
                   f"(good to {spread:.2f} s; the next best answer pairs {second})")
            if mine:
                how += "; " + tie
            else:
                shift, pm, how = z - chs[ci]["zero"], spread + 0.5, tie
        # this body's own clips kept in the photo tree count too, once the sound sync has put them on the event timeline
        own = chains([v[0] for v in first.values() if v[0]["path"] not in inside])
        loose = [c for c in own if any(base(r) in tl for r in c["files"])]
        ties = []                             # the other recordings of the camera whose video showed the flashes: same clock
        if zeros and not mine:
            ties = [(c, c["zero"] + shift, pm + SAME_PM) for k, c in enumerate(chs) if k not in zeros
                    and (c["body"], c["basis"]) == (chs[ci]["body"], chs[ci]["basis"])]
        if pm is None:
            pass
        elif loose and not mine and not zeros:
            shift, pm = 0, SAME_PM
            how = "same camera: this body's own clips are on the event timeline, so its stills are timed against those"
        elif own and sits and not mine and not zeros:
            how += ("; this body also shot clips then: putting their sound on the event timeline would measure its clock "
                    "to the second")
        cands = ([(chs[k], z[0], z[1]) for k, z in zeros.items()] + ties
                 + [(c, c["zero"], SAME_PM) for c in mine if chs.index(c) not in zeros]
                 + [(c, c["zero"], SAME_PM) for c in loose]
                 or [(c, c["on_ref"] + shift, pm) for c in chs])

        # The page on the display: a still that shows a page was taken while the slide timeline has
        # that page up, or outside that timeline, where nobody knows what the display showed (a
        # title page is often up long before the recording starts). One correction of this body's
        # clock must put all such stills in such a stretch.
        on_page, by_page = {}, False          # still -> the stretches of event time when it can have been taken
        if pages and pm is not None and pm > 5:
            want = []
            for v in first.values():
                r = v[0]
                at = place(mid(r), cands) if r["path"] in pages and "time" in r else None
                k = tl.get(base(at[1])) if at else None
                ivs = sorted(iv for p in pages.get(r["path"], []) for iv in shown.get(p, []))
                if k and ivs:
                    ivs = merge([(-FAR, slide_span[0])] + ivs + [(slide_span[1], FAR)])
                    t, h = k[0] * at[2] + k[1], 0.0 if r.get("subsec") else 0.5
                    on_page[r["path"]] = ivs
                    want.append([(s0 - t - h, e0 - t + h) for s0, e0 in ivs])
            ok = merge(cut(want + [[(-pm, pm)]])) if want else []
            wide = max((ok[-1][1] - ok[0][0]) / 2, 0.05) if ok else None
            if ok and wide < 0.9 * pm:
                d, pm, by_page = (ok[0][0] + ok[-1][1]) / 2, wide, True
                shift -= d
                cands = [(c, z - d, pm) for c, z, _ in cands]
                how += (f"; page: {len(want)} stills show a page of the slides, and the slide timeline then holds "
                        f"this body's clock to +/- {pm:.0f} s"
                        + (f" ({len(ok)} separate possibilities inside that)" if len(ok) > 1 else ""))
            elif ok:
                how += (f"; page: {len(want)} stills show a page of the slides, but this body's clock is too loosely known "
                        "for that to narrow it: they may be from before the slide timeline starts or after it ends, "
                        "where the display is not known")
            elif want:
                how += (f"; page: {len(want)} stills show a page of the slides, but no one correction within "
                        f"+/- {pm:.0f} s puts them all where the slide timeline has those pages (clock left as it was)")
                on_page = {}

        b = {"body": body, "clock": basis, "stills": 0, "clips": 0, "flash_stills": len(fl),
             "clock_offset_s": round(shift, 2), "offset_pm_s": None if pm is None else round(pm, 2), "how": how,
             "lenses": Counter()}
        for _, same in sorted(first.items()):
            r = same[0]
            s = {"file": r["path"], "kind": r["kind"], "body": body}
            if len(same) > 1:
                s["copies"] = [q["path"] for q in same[1:]]
            for k in ("lens", "focal_mm", "focal35_mm", "fnumber", "exposure_s", "iso", "width", "height",
                      "orientation", "flash", "duration_s", "fps"):
                if k in r:
                    s[k] = r[k]
            ev = ["kept in the event folder"] if r["path"] in inside else []
            if "time" in r and not near(r):
                far = min(abs(clock(r) - w) for w01 in wins for w in w01) if wins else 0.0
                s["camera_time"] = r["time"]
                ev.append(f"embedded time ({r['time_src']}) is {far / DAY:.0f} days from the event: not used")
            elif "time" in r:
                half = 0.0 if r.get("subsec") else 0.5
                ev.append("embedded time (" + r["time_src"] + (", UTC read in this machine's time zone" if r["basis"] == "utc" else "")
                          + ("" if r.get("subsec") else ", whole seconds") + ")")
                s.update(camera_time=r["time"], time=iso(mid(r) - shift, 2 if pm < 5 else 0), pm_s=round(pm + half, 2))
                at = place(mid(r), cands)
                if r["path"] in paired:
                    ci, p, frame = paired[r["path"]]
                    at = (chs[ci], place(chs[ci]["zero"] + p, [(chs[ci], chs[ci]["zero"], 0)])[1], p, True, frame)
                    half = 0.0
                    ev.append("flash seen in the video for one frame")
                else:
                    ev.append("clock: " + how.split(":")[0] + (", then the pages of the slides" if by_page else ""))
                if at:
                    c, f, p, during, err = at
                    name = os.path.basename(f["path"])
                    s.update(time=iso(c["zero"] + p, 2 if err < 5 else 0), pm_s=round(err + half, 3),
                             at={"recording": name, "t_file": round(p, 3), "during": during})
                    if name.lower() in tl:
                        rate, off = tl[name.lower()]
                        te = rate * p + off
                        own = merge(cut([on_page.get(r["path"], []), [(te - err - half, te + err + half)]]))
                        if own:
                            names = ", ".join(sorted(os.path.basename(x) for x in pages[r["path"]]))
                            w = (own[-1][1] - own[0][0]) / 2
                            if w < err + half - 1e-6:                  # its own page says more than the body's clock
                                te = (own[0][0] + own[-1][1]) / 2
                                p = (te - off) / rate
                                s.update(time=iso(c["zero"] + p, 2 if w < 5 else 0), pm_s=round(w, 3),
                                         at={"recording": os.path.basename(file_at(c, p)["path"]), "t_file": round(p, 3),
                                             "during": c["p0"] <= p <= c["p1"]})
                            if len(own) > 1:
                                s["t_event_options"] = [[round(x, 1), round(y, 1)] for x, y in own[:12]]
                                ev.append(f"page on the display ({names}): taken in one of {len(own)} stretches of the event "
                                          "(t_event_options)" + ("; before the slide timeline starts and after it ends the "
                                          "display is not known" if own[0][0] < slide_span[0] or own[-1][1] > slide_span[1] else ""))
                            elif w < err + half - 1e-6:
                                ev.append(f"page on the display ({names}: up between {own[0][0]:.1f} and {own[-1][1]:.1f} s of the event)")
                            else:
                                ev.append(f"page on the display ({names}): fits, but says no more than the clock does")
                        s["t_event"] = round(te, 3)
            s["evidence"] = ev
            (clips if r["kind"] == "clip" else stills).append(s)
            b["clips" if r["kind"] == "clip" else "stills"] += 1
            if r["kind"] == "still":
                b["lenses"][r.get("lens") or "not recorded"] += 1
        b["lenses"] = dict(b["lenses"])
        bodies.append(b)

    key = lambda s: (s.get("time") or "", s["file"])
    return {"version": 1, "event": event, "made": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "folder_date": [iso(fdate[0])[:10], iso(fdate[1] - 1)[:10], fdate[2]] if fdate else None,
            "sittings": [{"start": iso(s), "end": iso(e), "recordings": len(rs),
                          "clocks": sorted({r.get("body") or r["time_src"] for r in rs})} for s, e, rs in sits],
            "recordings": [{"folder": c["dir"], "files": [os.path.basename(r["path"]) for r in c["files"]],
                            "start": iso(c["zero"] + c["p0"]),
                            "t_first": c["p0"], "seconds": round(c["p1"] - c["p0"], 1), "body": c["body"],
                            "clock_ahead_s": round(c["ahead"], 1) if "ahead" in c else None,
                            "flashes_seen": len(seen[i]) if i in seen else None} for i, c in enumerate(chs)],
            "reference_clock": os.path.basename(chs[ref]["files"][0]["path"]) if ref is not None else None,
            "event_time": "from " + os.path.join(a.timelines, event.replace("/", "__") + ".json") if tl else None,
            "margin_min": [a.before, a.after], "photo_trees": trees,
            "bodies": bodies, "stills": sorted(stills, key=key), "clips": sorted(clips, key=key), "notes": notes}


def split_index(a):
    """The index as ({event: [records]}, [stills and loose clips], event roots)."""
    idx = load_index(a.index)
    if not idx:
        die(f"{a.index} is empty or missing; run 'evstills.py index' first")
    roots = [os.path.abspath(r) for r in a.events]
    events, taken = defaultdict(list), set()
    known = set()                             # event names as the editing projects have them
    if getattr(a, "sessions", None):
        with open(a.sessions, encoding="utf-8") as f:
            d = json.load(f)
            known = {e["event"] for e in d.get("events", []) if e.get("event")} | {p["event"] for p in d.get("projects", []) if p.get("event")}
    tops = {r["rel"].split("/")[0] for r in idx.values() if r["tree"] in roots and r["kind"] != "still" and r["rel"].count("/") == 1}
    for root in roots:                        # first root wins when a file is in two copies of the events
        for r in idx.values():
            ev = event_name(r["rel"], known, tops) if r["tree"] == root else None
            if ev and (ev, r["rel"]) not in taken:
                taken.add((ev, r["rel"]))
                events[ev].append(r)
    photos = [r for r in idx.values() if r["kind"] != "sound" and (r["tree"] not in roots or r["kind"] == "still")]
    return events, photos, roots, load_sessions(getattr(a, "sessions", None), idx)


def run_match(a):
    events, photos, roots, linked = split_index(a)
    trees = []
    if os.path.exists(a.index + ".runs"):     # how far each tree had been copied when it was last read
        last = {}
        with open(a.index + ".runs", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                last[r["tree"]] = r
        trees = [{"tree": t, "read": r["when"], "files": r["files"], "top_folders": sorted("(loose files)" if k == "." else k for k in r["top_folders"])}
                 for t, r in sorted(last.items()) if t not in roots]
    os.makedirs(a.output, exist_ok=True)
    rows = []
    for ev in sorted(events):
        if a.only and ev not in a.only:
            continue
        res = match_event(ev, events[ev], photos, a, trees, linked.get(ev, []))
        with open(os.path.join(a.output, ev.replace("/", "__") + ".json"), "w", encoding="utf-8") as f:
            json.dump(res, f, indent=1)
        rows.append(res)
        print(f"{ev}: {len(res['stills'])} stills, {len(res['clips'])} clips"
              + "".join(f"\n    {b['body']}: {b['stills']} stills, clock {clock_text(b)} ({b['how'].split(':')[0]})"
                        for b in res["bodies"]))
    if not a.only:
        table(rows, os.path.join(a.output, "events.md"), trees)
    return rows


def clock_text(b):
    return "unknown" if b["offset_pm_s"] is None else f"{b['clock_offset_s']:+g} s +/- {b['offset_pm_s']:g}"


def table(rows, path, trees):
    out = ["# Stills by event", "",
           f"Made {time.strftime('%Y-%m-%d %H:%M')} by evstills.py. Photo trees as last read:"]
    out += [f"- `{t['tree']}` at {t['read']}: {t['files']} files; top folders {', '.join(t['top_folders'])}" for t in trees]
    out += ["", "Clock offset: what the body's clock read, less the clock of the recordings. Stills counts exposures, not copies.", "",
            "| Event | Folder date | Recorded (camera clocks) | Stills | With flash | Clips | Bodies: stills, clock offset, how | Lenses |",
            "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        fd = r["folder_date"]
        day = "-" if not fd else fd[0][:{"day": 10, "month": 7, "year": 4}[fd[2]]]
        when = "; ".join(f"{s['start'][:16].replace('T', ' ')} to {s['end'][11:16]}" for s in r["sittings"]) or "no times"
        bod = "<br>".join(f"{b['body']}: {b['stills']}, {clock_text(b)}, "
                          + " + ".join(k for k in ("same camera", "hour step", "day", "folder only", "flash", "page") if k + ":" in b["how"])
                          for b in r["bodies"]) or "-"
        lens = Counter()
        for b in r["bodies"]:
            lens.update(b["lenses"])
        out.append(f"| {r['event']} | {day} | {when} | {len(r['stills'])} | {sum(b['flash_stills'] for b in r['bodies'])} "
                   f"| {len(r['clips'])} | {bod} | {'<br>'.join(f'{k} ({v})' for k, v in lens.most_common()) or '-'} |")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(out) + "\n")
    print("table:", path)


# ---------------------------------------------------------------- the page on the display

def viewable(s, previews=None):
    """A file of this still (an entry of an event's "stills") that picture readers can open: the
    still itself, a copy of it, or for a raw file the JPEG that the camera put inside it, which
    is taken out once into the folder previews. None if there is none."""
    for f in [s["file"]] + s.get("copies", []):
        if os.path.splitext(f)[1].lower() in VIEWABLE and os.path.exists(f):
            return f
    if not previews or not os.path.exists(s["file"]):
        return None
    out = os.path.join(previews, hashlib.md5(s["file"].encode()).hexdigest()[:8] + "_"
                       + os.path.splitext(os.path.basename(s["file"]))[0] + ".jpg")
    if not os.path.exists(out):
        os.makedirs(previews, exist_ok=True)
        for tag in ("-PreviewImage", "-JpgFromRaw"):
            p = subprocess.run(["exiftool", "-b", tag, s["file"]], capture_output=True)
            if p.returncode == 0 and p.stdout[:2] == b"\xff\xd8" and len(p.stdout) > 20000:
                with open(out + ".tmp", "wb") as f:
                    f.write(p.stdout)
                os.replace(out + ".tmp", out)
                break
    return out if os.path.exists(out) else None


def page_finder(page_files):
    """A function still -> (pages, matched points, next best) that says which of the page images
    is on a display somewhere in a still. Pages that look alike (a build of one slide) are
    returned together. None when no page is found with confidence."""
    import cv2, numpy as np
    sift = cv2.SIFT_create(nfeatures=6000)

    def feats(path, width, reduce=False):
        img = cv2.imread(path, cv2.IMREAD_REDUCED_GRAYSCALE_2 if reduce else cv2.IMREAD_GRAYSCALE)
        if img is None:
            return None
        if img.shape[1] > width:
            img = cv2.resize(img, (width, round(img.shape[0] * width / img.shape[1])), interpolation=cv2.INTER_AREA)
        kp, des = sift.detectAndCompute(img, None)
        return (np.float32([k.pt for k in kp]), des) if des is not None and len(kp) >= 8 else None

    deck = {p: f for p in page_files for f in [feats(p, 640)] if f}
    bf = cv2.BFMatcher(cv2.NORM_L2)

    def find(still):
        f = feats(still, PAGE_WIDTH, reduce=True)
        if not f:
            return None
        score = {}
        for p, (pts, des) in deck.items():
            good = [m[0] for m in bf.knnMatch(des, f[1], k=2) if len(m) == 2 and m[0].distance < 0.75 * m[1].distance]
            score[p] = 0
            if len(good) >= 8:
                H, mask = cv2.findHomography(pts[[g.queryIdx for g in good]], f[0][[g.trainIdx for g in good]], cv2.RANSAC, 4.0)
                score[p] = int(mask.sum()) if H is not None else 0
        order = sorted(score, key=score.get, reverse=True)
        if not order or score[order[0]] < PAGE_POINTS:
            return None
        same = [p for p in order if score[p] >= PAGE_SAME * score[order[0]]]
        rest = max((score[p] for p in order if p not in same), default=0)
        return sorted(same), score[order[0]], rest
    return find


def cmd_page(a):
    try:
        import cv2  # noqa: F401
    except ImportError:
        die("page needs OpenCV (import cv2 failed); run it with a Python that has it")
    if not a.only or len(a.only) != 1:
        die("page needs exactly one --only ORG/EVENT")
    event = a.only[0]
    shown, _ = load_slides(a.slides, event)
    if not shown:
        die(f"no slide timeline in event time for {event} in {a.slides}")
    rows = run_match(a)
    if not rows:
        die(f"{event} is not in the index")
    if not rows[0]["event_time"]:
        die(f"{event} has no timeline in {a.timelines}: the slide times cannot be compared with the stills")
    path = os.path.join(a.output, event.replace("/", "__") + ".pages.json")
    old, deck = {}, sorted(shown)
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
            old = d["stills"] if d.get("deck") == deck else {}
    find, found = page_finder(deck), 0
    for s in rows[0]["stills"]:
        v = s["file"]
        try:
            st = os.stat(v)
        except OSError:                       # the tree it is in is not there just now
            continue
        if not (v in old and old[v]["size"] == st.st_size and old[v]["mtime"] == int(st.st_mtime)):
            look = viewable(s, a.previews)
            got = find(look) if look else None
            old[v] = {"size": st.st_size, "mtime": int(st.st_mtime), "looked_at": look, "pages": got[0] if got else [],
                      "points": got[1] if got else 0, "next_best": got[2] if got else 0}
        found += bool(old[v]["pages"])
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"version": 1, "event": event, "deck": deck, "stills": old}, f, indent=1)
    print(f"{found} of {len(rows[0]['stills'])} stills show a page of the slides")
    run_match(a)


# ---------------------------------------------------------------- flashes

def grey_frames(video, threads=8):
    """A video as small grey frames: (array frames x 18 x 32, timestamp of each frame in the
    file's own timestamps, seconds per frame). Interlaced video is read field by field, which
    halves the uncertainty of a flash."""
    import numpy as np
    info = run_ffprobe(video)
    if "video_start" not in info:
        die(f"{video}: no video stream")
    fields = info.get("field_order") in ("tt", "bb", "tb", "bt")
    vf = ("separatefields," if fields else "") + f"scale={FW}:{FH}:flags=area,format=gray,showinfo=checksum=0"
    with tempfile.TemporaryFile("w+") as err:
        p = subprocess.Popen(["ffmpeg", "-nostdin", "-hide_banner", "-nostats", "-loglevel", "info", "-threads", str(threads),
                              "-copyts", "-i", video, "-map", "0:v:0", "-an", "-vf", vf, "-fps_mode", "passthrough",
                              "-f", "rawvideo", "-"], stdout=subprocess.PIPE, stderr=err)
        raw = p.stdout.read()
        if p.wait():
            err.seek(0)
            die(f"ffmpeg failed on {video}: " + err.read()[-400:])
        err.seek(0)
        pts = [float(m[1]) for m in re.finditer(r"showinfo[^\n]*? pts_time:\s*(-?[\d.]+)", err.read())]
    n = len(raw) // (FW * FH)
    b = np.frombuffer(raw[:n * FW * FH], np.uint8).reshape(n, FH, FW)
    step = 1.0 / (info.get("fps") or 30.0) / (2 if fields else 1)
    if len(pts) != n:                               # timestamps not reported for every frame: count instead
        pts = [info["video_start"] + i * step for i in range(n)]
    return b, pts, step


def find_flashes(video, threads=8, frames=None):
    """Flashes in a video: {frame_s, frames, first, flashes: [{t, frames, lit, rise}]}, with t
    in the file's own timestamps. A flash lights part or all of one frame; with a rolling
    shutter or interlaced video it can fall across two. frames: what grey_frames() gave for
    the video, when that is at hand."""
    import numpy as np
    b, pts, step = frames or grey_frames(video, threads)
    n = len(b)
    out = {"video": video, "frame_s": round(step, 5), "frames": n, "first": pts[0] if pts else None, "flashes": []}

    def lit(i0, i1):
        """Cells of frames i0..i1-1 that beat the frames two before and two after, where those
        two agree: a page change on a display overshoots for a frame, but does not come back."""
        x = b[i0 - 2:i1 + 2].astype(np.float32)
        base = np.maximum(x[:-4], x[4:])
        rise = x[2:-2] - base
        return (rise > RISE + RISE_REL * base) & (np.abs(x[4:] - x[:-4]) < 0.5 * rise), rise

    share = np.zeros(n, np.float32)
    for i0 in range(2, n - 2, 20000):
        i1 = min(i0 + 20000, n - 2)
        share[i0:i1] = lit(i0, i1)[0].mean(axis=(1, 2))
    hot = share >= LIT_FRAME
    i = 2
    while i < n - 2:
        if not hot[i]:
            i += 1
            continue
        j = i
        while j + 1 < n - 2 and hot[j + 1]:
            j += 1
        if j - i + 1 <= FLASH_FRAMES:
            on, rise = lit(i, j + 1)
            both = on.any(axis=0).mean()
            if both >= LIT_FLASH:
                k = int(share[i:j + 1].argmax())
                out["flashes"].append({"t": round(pts[i + k], 4), "frames": j - i + 1, "lit": round(float(both), 2),
                                       "rise": round(float(rise[k][on[k]].mean()), 1)})
        i = j + 1
    return out


def cmd_flash(a):
    import numpy  # noqa: F401  (a clear message now, not halfway through)
    need("ffmpeg"), need("ffprobe")
    if not a.only or len(a.only) != 1:
        die("flash needs exactly one --only ORG/EVENT")
    event = a.only[0]
    events, _, _, linked = split_index(a)
    recs = list({r["path"]: r for r in events.get(event, []) + linked.get(event, []) if r["kind"] == "clip"}.values())
    if not recs:
        die(f"no recordings of {event} in the index")
    os.makedirs(a.output, exist_ok=True)
    path = os.path.join(a.output, event.replace("/", "__") + ".flashes.json")
    old = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            old = {v["video"]: v for v in json.load(f)["videos"]}
    for v in a.videos:
        v = os.path.abspath(v)
        st = os.stat(v)
        base = os.path.basename(v).lower()
        names = (base, os.path.splitext(base)[0])               # a small copy is named <recording>.mp4
        hits = [r for r in recs if os.path.basename(r["path"]).lower() in names]
        if len(hits) > 1:                                       # the same name in two camera folders
            hits = [r for r in hits if os.path.basename(os.path.dirname(r["path"])) == os.path.basename(os.path.dirname(v))]
        if len(hits) != 1:
            print(f"{v}: {'not' if not hits else 'more than one'} recording of {event} by that name, skipped")
            continue
        if v in old and old[v].get("size") == st.st_size and old[v].get("mtime") == int(st.st_mtime):
            print(f"{base}: {len(old[v]['flashes'])} flashes (read earlier)")
            continue
        t0 = time.time()
        res = find_flashes(v, a.threads)
        res.update(recording=hits[0]["rel"], size=st.st_size, mtime=int(st.st_mtime))
        old[v] = res
        print(f"{base}: {len(res['flashes'])} flashes in {res['frames']} frames ({time.time() - t0:.0f} s)", flush=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"version": 1, "event": event, "videos": list(old.values())}, f, indent=1)
    run_match(a)


RAW = {".cr2", ".cr3", ".crw", ".nef", ".arw", ".dng", ".orf", ".rw2", ".raf", ".pef"}


def sources(s):
    """A still's files, the raw ones first."""
    files = [s["file"]] + [c for c in s.get("copies") or [] if c != s["file"]]
    return sorted(files, key=lambda f: os.path.splitext(f)[1].lower() not in RAW)


def lifted(img16):
    """An 8-bit view of a 16-bit picture with its shadows lifted, judged by its darker third: a lit display must not decide it."""
    import numpy as np
    x = img16.astype(np.float32) / 65535
    low = float(np.percentile(x[::8, ::8].max(axis=2), 30))
    g = min(1.0, max(0.4, math.log(0.3) / math.log(min(max(low, 1e-4), 0.99))))
    return (np.power(x, g) * 255 + 0.5).astype(np.uint8)


def light(img16):
    """The linear light (0 to 1) of a picture with the sRGB curve."""
    import numpy as np
    x = img16.astype(np.float32) / 65535
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4).astype(np.float32)


def srgb16(x):
    """Linear light to 16 bits with the sRGB curve."""
    import numpy as np
    x = np.clip(x, 0, 1)
    return (np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(np.maximum(x, 1e-9), 1 / 2.4) - 0.055) * 65535 + 0.5).astype(np.uint16)


def shrunk(x, size):
    """Linear light averaged down so that the longer side is `size` (0: as it is)."""
    import cv2
    h, w = x.shape[:2]
    if not size or max(h, w) <= size:
        return x
    k = size / max(h, w)
    return cv2.resize(x, (round(w * k), round(h * k)), interpolation=cv2.INTER_AREA)


def raw_light(r, wb, rawpy, under=512):
    """The linear sRGB light of an open raw file, 1 = the sensor's white. Values below black are kept.

    In the dark, noise swings to both sides of black. A raw reader cuts the lower half off and then multiplies red and
    blue by their gains, which leaves a purple cast that no averaging removes. So the reader is told a black `under`
    levels too low, and the surplus is taken off here, where numbers may be negative. The file written in the end cannot
    hold them, so this helps only as far as --size averages: at full size the darkest parts keep some of the cast.
    """
    import numpy as np
    blacks = [int(b) for b in r.black_level_per_channel]
    base = min(blacks)
    under = min(under, base)
    gain = np.array(wb if wb else r.camera_whitebalance[:3], float)
    gain = gain / gain[gain > 0].min()                               # as the reader scales them: the smallest is 1
    span = int(r.white_level) - base
    x = r.postprocess(output_bps=16, no_auto_bright=True, adjust_maximum_thr=0.0, gamma=(1, 1), highlight_mode=rawpy.HighlightMode.Clip,
                      output_color=rawpy.ColorSpace.raw, user_wb=[gain[0], gain[1], gain[2], gain[1]],
                      user_black=base - under, user_cblack=[b - base for b in blacks])       # user_sat would change the scale
    full = (x == 65535)
    x = (x.astype(np.float32) * ((span + under) / 65535) - (under * gain).astype(np.float32)) / span
    x[full] = 1.0
    # camera colours to sRGB, each row scaled so that grey stays grey
    srgb_xyz = np.array([[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750], [0.0193339, 0.1191920, 0.9503041]])
    cam = np.array(r.rgb_xyz_matrix, float)[:3] @ srgb_xyz
    if abs(np.linalg.det(cam)) < 1e-6:                               # a camera the reader does not know
        return x
    return x @ np.linalg.inv(cam / cam.sum(axis=1, keepdims=True)).T.astype(np.float32)


def cmd_develop(a):
    import numpy as np
    try:
        import cv2, rawpy
    except ImportError as e:
        sys.exit(f"evstills: develop needs rawpy and OpenCV ({e}); use a Python that has them, for example /opt/k3d/venv/bin/python")
    todo, names, lost = [], {}, []
    for path in a.events:
        with open(path, encoding="utf-8") as f:
            j = json.load(f)
        for s in j.get("stills") or []:
            files = [f for f in sources(s) if os.path.isfile(f)]
            if a.only_files and not any(fnmatch.fnmatch(os.path.basename(f), g) for f in files for g in a.only_files):
                continue
            if not files:
                lost.append(s["file"])
                continue
            n = os.path.splitext(os.path.basename(files[0]))[0]
            if names.setdefault(n, files[0]) != files[0]:            # two cameras may use one name
                n = f"{n}-{hashlib.sha1(files[0].encode()).hexdigest()[:6]}"
                names[n] = files[0]
            if not any(t[0] == n for t in todo):
                todo.append((n, files[0], j.get("event"), s))
    if not todo:
        sys.exit("evstills: no still to develop" + (f"; {len(lost)} are listed but not there, e.g. {lost[0]}" if lost else ""))
    os.makedirs(a.output, exist_ok=True)
    raws = [t for t in todo if os.path.splitext(t[1])[1].lower() in RAW]

    def chosen(t):
        try:
            with rawpy.imread(t[1]) as r:
                w = np.array(r.camera_whitebalance[:3], float)
        except rawpy.LibRawError:                                    # reported when its turn comes
            return None
        return w / w[1] if w[1] > 0 and (w > 0).all() else None
    with ThreadPoolExecutor(a.jobs) as ex:
        wbs = [w for w in ex.map(chosen, raws) if w is not None]
    wb = [float(v) for v in np.median(wbs, axis=0)] if wbs else None

    def one(t):
        n, src, event, s = t
        raw = os.path.splitext(src)[1].lower() in RAW
        row = {"name": n, "file": n + ".tif", "view": n + ".view.jpg", "source": src, "event": event, "raw": raw}
        if raw:
            with rawpy.imread(src) as r:
                row["levels"] = int(r.white_level) - int(min(r.black_level_per_channel))
                img = srgb16(shrunk(raw_light(r, wb, rawpy), a.size))[:, :, ::-1]
        else:
            img = cv2.imread(src, cv2.IMREAD_COLOR)                  # turned upright by its orientation tag
            if img is None:
                raise ValueError("cannot be read")
            row["levels"] = 255
            img = img.astype(np.uint16) * 257
            if a.size and max(img.shape[:2]) > a.size:
                img = srgb16(shrunk(light(img), a.size))
        h, w = img.shape[:2]
        row.update(width=w, height=h)
        if s.get("focal35_mm"):                                      # 35 mm equivalent: by the picture's diagonal
            row["focal_px"] = round(s["focal35_mm"] / math.hypot(36, 24) * math.hypot(w, h), 1)
        if s.get("fnumber") and s.get("exposure_s") and s.get("iso"):     # the light that gives middle grey, in stops at ISO 100
            row["ev100"] = round(math.log2(s["fnumber"] ** 2 / s["exposure_s"]) - math.log2(s["iso"] / 100), 2)
        for k in ("body", "lens", "focal_mm", "flash", "time", "pm_s", "t_event"):
            if s.get(k) is not None:
                row[k] = s[k]
        # written beside and renamed, so a picture that is there is whole
        ok, tif = cv2.imencode(".tif", img, [cv2.IMWRITE_TIFF_COMPRESSION, 5])
        ok2, jpg = cv2.imencode(".jpg", lifted(img), [cv2.IMWRITE_JPEG_QUALITY, 93])
        for name, data, good in ((row["file"], tif, ok), (row["view"], jpg, ok2)):
            if not good:
                raise ValueError("cannot be written")
            part = os.path.join(a.output, name + ".part")
            data.tofile(part)
            os.replace(part, os.path.join(a.output, name))
        return row

    def safe(t):
        try:
            return one(t)
        except Exception as e:                                       # one bad file does not stop the rest
            return {"name": t[0], "source": t[1], "error": str(e) or type(e).__name__}
    with ThreadPoolExecutor(a.jobs) as ex:
        rows = list(ex.map(safe, todo))
    bad = [r for r in rows if "error" in r]
    out = {"version": 1, "white_balance": wb, "curve": "sRGB", "photos": [r for r in rows if "error" not in r], "failed": bad, "not_there": lost}
    with open(os.path.join(a.output, "photos.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    good = out["photos"]
    print(f"{len(good)} stills developed into {a.output}: {sum(r['raw'] for r in good)} from raw, {sum(not r['raw'] for r in good)} from a JPEG"
          + (f"; {len(lost)} listed but not there" if lost else ""))
    for r in bad:
        print(f"  failed: {r['source']}: {r['error']}")
    if bad:
        sys.exit(1)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=__doc__.split("\n\n", 1)[1])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("index")
    s.add_argument("trees", nargs="+")
    s.add_argument("--index", required=True)
    s.add_argument("--exclude", action="append", default=[], help="skip files whose path below TREE matches this pattern")
    s.add_argument("--part", action="append", default=[],
                   help="read only this folder below TREE ('.' or 'X/.': only the files directly at the top or in X); may be repeated")
    s.add_argument("--retry", action="store_true", help="read again the files that could not be read last time")
    s.set_defaults(fn=cmd_index)
    for name, fn in (("match", run_match), ("flash", cmd_flash), ("page", cmd_page)):
        s = sub.add_parser(name)
        if name == "flash":
            s.add_argument("videos", nargs="+")
            s.add_argument("--threads", type=int, default=8)
        s.add_argument("--index", required=True)
        s.add_argument("--events", action="append", required=True, help="folder of <organization>/<event> folders")
        s.add_argument("-o", "--output", required=True)
        s.add_argument("--only", action="append", help="just this event (ORG/EVENT)")
        s.add_argument("--timelines", help="folder of evsync results named <ORG>__<EVENT>.json")
        s.add_argument("--sessions", help="a kdsession result: recordings that an event's projects use count as the "
                                          "event's recordings, wherever they are kept")
        s.add_argument("--slides", help="the result of 'evslides.py event' for the event, or a folder of them named "
                                        "<ORG>__<EVENT>.json: used with what 'page' found")
        if name == "page":
            s.add_argument("--previews", help="folder for the JPEGs taken out of raw stills (without it raw stills "
                                              "that have no JPEG copy are not looked at)")
        s.add_argument("--before", type=float, default=60, help="minutes before the first recording that still count (60)")
        s.add_argument("--after", type=float, default=60, help="minutes after the last recording that still count (60)")
        s.set_defaults(fn=fn)
    s = sub.add_parser("develop")
    s.add_argument("events", nargs="+", metavar="EVENT.json", help="results of match")
    s.add_argument("-o", "--output", required=True)
    s.add_argument("--only-files", action="append", default=[], help="only stills with a file of this name (a pattern; may be repeated)")
    s.add_argument("--size", type=int, default=0, help="longer side of the result in pixels (0: full size); light is averaged before "
                                                       "anything below black is cut off, so shadows keep their colour")
    s.add_argument("--jobs", type=int, default=4, help="photographs at a time (4; each takes about 1 GB)")
    s.set_defaults(fn=cmd_develop)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
