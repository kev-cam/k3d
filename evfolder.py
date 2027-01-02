#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""evfolder - describe an event from its folder of recordings alone (no editing project needed).

  evfolder.py FOLDER [FOLDER ...] [--root DIR] [-o FILE | --outdir DIR] [--cache DIR] [--verify] [--stills]
  evfolder.py --all ROOT [--depth 2] [--outdir DIR] [--skip-done] [--skip EVENT] [--cache DIR] [--stills]

Read-only, and it reads file headers only: nothing is decoded, so a folder of many hours takes seconds
on a fast disk (a few megabytes are read from each file).
For each event it writes one JSON file and prints a table. The event is named by its folder below
--root (as kdsession.py names events), and the file is that name with "/" written as "__".

  --root DIR     folder the event names are counted from (default: the folder's parent)
  --all ROOT     describe every event folder below ROOT: a folder that itself holds recordings or an
                 editing project, or any folder --depth levels down that has recordings below it
  --skip-done    with --all: leave out events whose JSON file is already there
  --skip EVENT   with --all: leave this event out (may be given more than once)
  --verify       also read a few seconds of sound from uncompressed WAV files that look like copies
                 of each other, to confirm it (no decoder needed)
  --stills       also list the cameras, serial numbers and times found in still pictures
  --more FILE    recordings of an event that are kept somewhere else (a photo tree, another disk): a JSON
                 file {"<event>": ["/full/path", ...]}. They are described with the event, where they are
  --cache DIR    keep what was read from each file's headers in DIR, and read a file again only when its
                 size or date has changed: a second run does not touch the recordings
  --slack SEC    how far two hand-set clocks may disagree (default 900): used for "could overlap"
  --tz ZONE      time zone the event was in, for files that store UTC (default: this machine's)

What it works out:
  files       every video and sound file: length, streams, picture size, frame rate, interlacing,
              sound channels and rate, the file's own first timestamps, and the recording time and
              device written inside it (MP4/MOV creation time and make/model, the broadcast-wave
              header of a WAV, the date and time a camcorder writes into its video stream).
              File dates on disk are not used: a copy resets them.
  recordings  a camera writes one long recording as a chain of files, and a recorder can write
              several files side by side (one per pair of inputs). Those are joined. A sound file
              that belongs to one clip is attached to it.
  role        camera, sound (a sound recorder), screen (a screen or room recording), or derived
              (finished export, processed or joined copy, sound taken out of a clip, mono split):
              derived files are not source material. Each role comes with how sure it is and why.
  clocks      a clock that was never set, or that disagrees with the folder name or with the other
              recorders, is reported and its recordings are left off the timeline. When two recorders
              disagree and the folder name does not settle it, a clock set to a far-off time zone loses;
              failing that the larger part is kept and a warning says nothing settled it.
              A date can fit and the clock still be hours out: a recorder whose whole material lies
              more than six hours from the recorders that ran together gets a warning.
  timeline    from the trusted clocks: which recordings could overlap, how many cameras ran at
              once, and the hours recorded.

Helpers: ffprobe (needed) and exiftool (optional, but only exiftool reads a camcorder's recording
time, and a camera's serial number and lens). Python 3 standard library only.

The JSON file
  version, tool, event, folder, scanned, helpers, options
  projects      editing projects found in the folder (so the event has been worked on)
  other_files   counts: stills, documents, other, skipped (hidden and cache files)
  files[]       one per video or sound file, in name order
      file            path below the folder; the full path for a file kept somewhere else (--more),
                      which also has  elsewhere: true
      size            bytes
      kind            "video" or "audio"
      container       as ffprobe names it
      duration        seconds
      start           the file's first timestamp, seconds (not 0 in camcorder files; null if unknown)
      video_start     first video timestamp;  audio_start  first sound timestamp
                      (duration, start, video, video_start, audio_start mean what evsync.py's probe() reports)
      video           codec, width, height, avg_frame_rate, fps, field_order, interlaced, start_time, duration
      audio[]         codec, channels, rate, bits, start_time, duration (and samples for a WAV)
      time            start: local date and time the recording started, by the device's own clock
                      day: the date alone;  source: avchd | exif | quicktime | bext | riff | matroska | name
                      raw: as written;  zone: what the file says about its time zone;  notes
      device          make, model, serial, lens, lens_serial, firmware, mode (a camcorder's recording mode),
                      timecode (";" before the frames = drop-frame), originator (the recorder named in a
                      broadcast-wave header), software (what wrote the file, when it says), stream_encoder,
                      layout (chunk order of a WAV)
      optics          the lens as the clip started, where the file says: focal_mm, focal_35mm, focal_min_mm,
                      focal_max_mm, aperture, stabilizer, focus, gain, exposure
      wav             chunks, data_offset, samples, marks (cue points), info, bext{date, time, time_reference,
                      originator, ...}
      recording       id of the recording it belongs to;  at: seconds from that recording's start
      problems        e.g. "cannot be opened", "no length"
  recordings[]  source material first, in time order, then derived files
      id              "R1", ...
      files           its files in order;  tracks: the same files as lists, when several run side by side
      join            "timestamps" (they run on from file to file, as in evsync.py), "recording time"
                      (a camera file that stopped at the 2 or 4 GB limit and the next one, which starts
                      when it ended by the embedded times), "size limit" (the same for a sound recorder's
                      files), or absent for a single file
      role            camera | sound | screen | derived | unknown
      confidence      high | medium | low;   why: the reasons, in words
      derived         kind, from (files or a recording id), checked (result of --verify)
      sound_of        for a sound file recorded with one clip: that clip;  sidecars[] on the clip's recording
      device          id in devices[]
      duration        seconds (of one track)
      start, end      local time by the device clock, when it has one;  day when only the date is known
      clock           ok (fits the folder name or another recorder) | unchecked (nothing to compare with) |
                      another day (a second day in the folder, or an older recording left on the card) |
                      off | unset | future | converted (a meeting recorder's time of conversion, not of
                      recording) | none (no time in the file), and clock_note
  devices[]     recordings that look alike and never overlap are put down to one device (of several that
                could take a recording, the one whose timecode or folder name it follows on from):
                id, kind (camera, phone, recorder, screen), label, make, model, serial, lens, lens_serial,
                firmware, recordings, clock, clock_note, first_timecode, zone (the time zone its clock is
                set to), number_runs (runs of rising file numbers as [first, last], in time order: a second
                run means another memory card, or numbering that started again)
  timeline      day, start, end, span_hours (without recordings of another day: other_days lists those),
                recorded_hours{camera, sound, screen, source, derived},
                cameras_at_once (by the clocks as written), cameras_at_once_possible (clocks allowed
                to be --slack apart, plus one for each camera whose clock cannot be used),
                sound_at_once, blocks[] (stretches with no gap over half an hour: start, end,
                recordings, cameras_at_once), placed[], unplaced[] (id and why),
                could_overlap[] ([id, id, seconds together by the clocks; negative = that far apart]),
                apart[] (device, hours: a device that recorded a good part of the event but, by its
                clock, all of it more than six hours before (negative) or after the recorders that ran
                together: a sign of a wrong clock that the date does not show)
  stills        with --stills: count, cameras[] (make, model, serial, lens, count, first, last)
  clock_problems, warnings   lists of sentences
"""
import argparse, array, datetime as dt, hashlib, json, os, re, shutil, struct, subprocess, sys, tempfile
from collections import Counter, defaultdict

IMAGE = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".cr2", ".cr3", ".nef", ".arw", ".dng", ".bmp", ".webp", ".heic"}
AUDIO = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac", ".mka", ".opus", ".wma", ".aif", ".aiff"}
VIDEO = {".mp4", ".mov", ".mkv", ".avi", ".mts", ".m2ts", ".mpg", ".mpeg", ".mxf", ".dv", ".webm",
         ".wmv", ".ts", ".vob", ".mod", ".tod", ".m4v", ".3gp", ".ogv", ".flv", ".m2t"}
PROJECT = {".kdenlive", ".mlt", ".fcp", ".fcpxml", ".prproj", ".drp", ".aup", ".aup3"}
DOCS = {".pdf", ".txt", ".ppt", ".pptx", ".doc", ".docx", ".odt", ".odp", ".key", ".vtt", ".srt", ".md"}

SOURCE = ("camera", "sound", "screen")
PHONES = ("Android", "Apple", "Google", "samsung")
GOOD_CLOCK = ("ok", "unchecked", "another day")
BLOCK_GAP = 1800            # seconds with nothing recording that end a block of the timeline
APART_GAP = 6 * 3600        # a recorder this far from all the others, though its date fits, is worth a warning
SIZE_LIMITS = (1 << 31, 1 << 32)
CAMERA_SIZES = {(1920, 1080), (1280, 720), (3840, 2160), (4096, 2160), (1440, 1080), (2704, 1520),
                (720, 480), (720, 576), (640, 480), (1920, 1088), (2560, 1440)}
SOFTWARE = re.compile(r"lavf|lavc|libav|ffmpeg|handbrake|audacity|sox|libsndfile|adobe|premiere|final cut|imovie|"
                      r"core media|kdenlive|vlc|compressor|quicktime player|gstreamer|mkvmerge|shotcut|"
                      r"davinci|avidemux|lame|x264", re.I)
SCREEN_NAME = re.compile(r"^(20\d\d-\d\d-\d\d[ _]\d\d-\d\d-\d\d|GMT20\d{6}-\d{6}|zoom_\d+|(video|audio)\d{6,}|"
                         r"screen|simplescreenrecorder|kazam|vokoscreen|capture[-_ ]?\d)", re.I)
CAMERA_NAME = re.compile(r"^(MVI_|IMG_|VID_|PXL_|DSC|GOPR|GH\d\d|GX\d\d|MAH|C\d{4}$|CSV_|\d{8}_\d{6}|[0-9A-Z]{4}\d{4}$)", re.I)


def run(cmd, timeout=300):
    try:
        r = subprocess.run(cmd, capture_output=True, timeout=timeout)
        return r.returncode, r.stdout.decode("utf-8", "replace"), r.stderr.decode("utf-8", "replace")
    except subprocess.TimeoutExpired:
        return -1, "", "timed out"


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def clean(d):
    """Drop empty values, so the JSON only says what is known."""
    return {k: v for k, v in d.items() if v not in (None, "", [], {})}


# ---------------------------------------------------------------- reading one file

def ffprobe(path):
    rc, out, err = run(["ffprobe", "-v", "error", "-show_entries",
                        "format=format_name,duration,start_time:format_tags:"
                        "stream=index,codec_type,codec_name,codec_tag_string,width,height,avg_frame_rate,r_frame_rate,"
                        "field_order,start_time,duration,channels,sample_rate,bits_per_sample,bits_per_raw_sample:"
                        "stream_tags:stream_disposition=attached_pic", "-of", "json", path])
    try:
        j = json.loads(out or "{}")
    except ValueError:
        j = {}
    if not j.get("format"):
        raise OSError((err.strip().splitlines() or ["not a media file"])[-1].split(": ")[-1])
    return j


def text(b):
    return b.split(b"\0")[0].decode("latin-1").strip()


def wav_header(path):
    """Layout of a RIFF/WAVE file from its chunk headers; the sound itself is not read."""
    try:
        with open(path, "rb") as f:
            head = f.read(12)
            if len(head) < 12 or head[:4] not in (b"RIFF", b"RF64", b"BW64") or head[8:12] != b"WAVE":
                return None
            size, pos, big, w = os.path.getsize(path), 12, None, {"chunks": []}
            while pos + 8 <= size and len(w["chunks"]) < 64:
                f.seek(pos)
                h = f.read(8)
                cid, n = h[:4].decode("latin-1"), struct.unpack("<I", h[4:])[0]
                if cid == "data":
                    if n == 0xFFFFFFFF and big:
                        n = big
                    n = min(n, size - pos - 8)
                    w["data_offset"], w["data_bytes"] = pos + 8, n
                else:
                    body = f.read(min(n, 1 << 16))
                    if cid == "ds64" and len(body) >= 16:
                        big = struct.unpack("<Q", body[8:16])[0]
                    elif cid == "fmt " and len(body) >= 16:
                        w["format"], w["channels"], w["rate"], _, w["block"], w["bits"] = struct.unpack("<HHIIHH", body[:16])
                    elif cid == "bext" and len(body) >= 348:
                        lo, hi, ver = struct.unpack("<IIH", body[338:348])
                        w["bext"] = clean({"description": text(body[:256]), "originator": text(body[256:288]),
                                           "originator_reference": text(body[288:320]), "date": text(body[320:330]),
                                           "time": text(body[330:338]), "time_reference": hi << 32 | lo, "version": ver,
                                           "coding_history": text(body[602:])[:200]})
                    elif cid == "cue " and len(body) >= 4:
                        w["marks"] = struct.unpack("<I", body[:4])[0]
                    elif cid == "LIST" and body[:4] == b"INFO":
                        q, info = 4, {}
                        while q + 8 <= len(body):
                            k, m = body[q:q + 4].decode("latin-1"), struct.unpack("<I", body[q + 4:q + 8])[0]
                            info[k] = text(body[q + 8:q + 8 + m])
                            q += 8 + m + (m & 1)
                        w["info"] = clean(info)
                w["chunks"].append(cid.strip())
                pos += 8 + n + (n & 1)
            if w.get("block") and "data_bytes" in w:
                w["samples"] = w["data_bytes"] // w["block"]
            return w
    except (OSError, struct.error):
        return None


def exif_batch(paths, fast="-fast"):
    """exiftool's tags for many files in one call: {path: {"Group:Tag": value}}. None when it is not installed or
    did not finish."""
    if not shutil.which("exiftool"):
        return None
    out = {}
    if not paths:
        return out
    with tempfile.NamedTemporaryFile("w", suffix=".args", delete=False, encoding="utf-8") as a:
        a.write("\n".join(paths) + "\n")
    try:
        rc, txt, err = run(["exiftool", "-j", "-G1", "-u", fast, "-api", "LargeFileSupport=1", "-charset", "filename=utf8",
                            "-@", a.name], timeout=120 + 20 * len(paths))
        for d in json.loads(txt):
            out[d.get("SourceFile")] = d
    except ValueError:
        return None
    finally:
        os.unlink(a.name)
    return out


def pick(tags, *names, groups=None):
    """First filled-in value among the named tags, whatever group exiftool put them in."""
    for n in names:
        for k, v in tags.items():
            g, _, t = k.rpartition(":")
            if t == n and (groups is None or g in groups) and str(v).strip() not in ("", "0", "(not set)", "undef", "n/a"):
                return str(v).strip()
    return None


def optics(tags):
    """What the file says about the lens as the clip started. A lens calibration holds only for the same zoom
    setting, and a picture stabiliser moves the picture about, so both are worth knowing."""
    mm = lambda s: num(re.sub(r"\s*mm.*", "", s)) if s else None
    ap = num(pick(tags, "FNumber", "ApertureSetting", "ApertureValue"))
    return clean({"focal_mm": mm(pick(tags, "FocalLength", groups=("ExifIFD", "Canon", "Keys", "UserData", "H264", "Sony", "Panasonic"))),
                  "focal_35mm": mm(pick(tags, "FocalLengthIn35mmFormat")),
                  "focal_min_mm": mm(pick(tags, "MinFocalLength")), "focal_max_mm": mm(pick(tags, "MaxFocalLength")),
                  "aperture": ap if ap and 0.5 <= ap <= 64 else None,       # a closed iris reads as a huge number
                  "stabilizer": pick(tags, "ImageStabilization"), "focus": pick(tags, "Focus", "FocusMode"),
                  "gain": pick(tags, "Gain"), "exposure": pick(tags, "ExposureTime")})


def camcorder_timecode(tc):
    """exiftool prints a camcorder's timecode byte by byte, with the drop-frame mark still in the frame count:
    '14:44:09:47' is 14:44:09 frame 07, drop-frame, written here as '14:44:09;07'."""
    m = re.fullmatch(r"(\d\d:\d\d:\d\d):([0-9a-f])(\d)", tc or "")
    if not m:
        return tc
    tens = int(m[2], 16)
    return f"{m[1]}{';' if tens & 4 else ':'}{tens & 3}{m[3]}"


def parse_dt(s):
    """'2024:10:29 18:18:50-08:00 DST' or '2017-02-24T03:11:54.000000Z' -> (datetime, zone as written or None)."""
    m = re.match(r"\s*(\d{4})[:/-](\d\d)[:/-](\d\d)[ T](\d\d):(\d\d):(\d\d)(?:[.,]\d+)?\s*(Z|[+-]\d\d:?\d\d)?(\s*DST)?", str(s or ""))
    if not m:
        return None, None
    try:
        t = dt.datetime(*(int(x) for x in m.groups()[:6]))
    except ValueError:                  # all zeros: the writer left it blank
        return None, None
    if t.year < 1980:                   # 1904 and 1970 are what a blank field decodes to
        return None, None
    return t, ("UTC" if m[7] == "Z" else (m[7] or "") + (m[8] or "")) or None


def to_local(t, tz):
    """A UTC time as local wall-clock time in the event's zone."""
    zone = None
    if tz:
        import zoneinfo
        zone = zoneinfo.ZoneInfo(tz)
    return t.replace(tzinfo=dt.timezone.utc).astimezone(zone).replace(tzinfo=None)


def name_time(stem, tz):
    """Date, or date and time, that a recorder wrote into the file name."""
    for pat, utc in ((r"GMT(20\d\d)(\d\d)(\d\d)[-_](\d\d)(\d\d)(\d\d)", True),
                     (r"(?<!\d)(20\d\d)(\d\d)(\d\d)[-_T ](\d\d)(\d\d)(\d\d)Z", True),
                     (r"(?<!\d)(20\d\d)[-_.]?(\d\d)[-_.]?(\d\d)[-_T ]+(\d\d)[-_.:]?(\d\d)[-_.:]?(\d\d)(?!\d)", False),
                     (r"(?<!\d)(20\d\d)(\d\d)(\d\d)(\d\d)(\d\d)[-_]?(\d\d)(?!\d)", False)):
        m = re.search(pat, stem)
        if m:
            try:
                t = dt.datetime(*(int(x) for x in m.groups()))
            except ValueError:
                continue
            return {"t": to_local(t, tz) if utc else t, "source": "name", "raw": m[0], "zone": "UTC" if utc else None}
    for pat, century in ((r"^(\d\d)(\d\d)(\d\d)_\d{3,4}", 2000), (r"(?<!\d)(20\d\d)-(\d\d)-(\d\d)(?!\d)", 0)):
        m = re.search(pat, stem)
        if m:
            try:
                return {"day": dt.date(century + int(m[1]), int(m[2]), int(m[3])), "source": "name", "raw": m[0]}
            except ValueError:
                pass
    return None


def embedded_time(tags, ftags, wav, tz):
    """The recording time written inside the file, as local wall-clock time. Most trusted source first."""
    raw = pick(tags, "DateTimeOriginal", groups=("H264",))
    t, zone = parse_dt(raw)
    if t:
        return {"t": t, "source": "avchd", "raw": raw, "zone": zone}
    for g in (("ExifIFD", "IFD0", "Canon", "UserData"), ("Keys",)):
        raw = pick(tags, "DateTimeOriginal", "CreationDate", groups=g)
        t, zone = parse_dt(raw)
        if t:
            return {"t": t, "source": "exif" if g[0] == "ExifIFD" else "quicktime", "raw": raw,
                    "zone": zone or pick(tags, "TimeZone", "OffsetTimeOriginal")}
    b = (wav or {}).get("bext") or {}
    if b.get("date"):
        raw = f"{b['date']} {b.get('time') or '00:00:00'}"
        t, _ = parse_dt(raw.replace(".", ":"))
        if t:
            return {"t": t, "source": "bext", "raw": raw, "zone": None, "time_reference": b.get("time_reference")}
    raw = pick(tags, "DateCreated", groups=("RIFF",)) or (wav or {}).get("info", {}).get("ICRD")
    t, zone = parse_dt(raw)
    if t:
        return {"t": t, "source": "riff", "raw": raw, "zone": zone}
    mkv = pick(tags, "DateTimeOriginal", groups=("Matroska", "Info"))
    raw = pick(tags, "CreateDate", "MediaCreateDate", groups=("QuickTime", "Track1")) or mkv or ftags.get("creation_time")
    t, zone = parse_dt(raw)
    if t:            # the standard says UTC; cameras that write local time here also write the EXIF time above
        return {"t": to_local(t, tz), "source": "matroska" if mkv else "quicktime", "raw": raw, "zone": "UTC", "notes": ["read as UTC"]}
    return None


def file_time(emb, nm, duration, rate):
    """Start of the recording by the device's clock, from what the file and its name say."""
    notes = list((emb or {}).get("notes", []))
    src = emb or nm
    if not src:
        return None, None
    t = src.get("t")
    if emb and emb.get("time_reference") and rate and t:
        ref = emb["time_reference"] / rate                  # seconds after midnight of the first sample
        own = t.hour * 3600 + t.minute * 60 + t.second
        if ref < 86400 and duration > 2 and abs((own - ref) % 86400 - duration) < min(5, duration / 2):
            t -= dt.timedelta(seconds=round(duration))
            notes.append("the header time is when the file was closed; start taken from its time reference")
        elif ref < 86400 and min((own - ref) % 86400, (ref - own) % 86400) > 5:
            notes.append(f"header time and time reference disagree (reference says {int(ref // 3600):02d}:"
                         f"{int(ref % 3600 // 60):02d}:{int(ref % 60):02d})")
    if emb and nm and t:
        if nm.get("t") and duration > 2 and abs((t - nm["t"]).total_seconds() - duration) < min(5, duration / 2):
            t = nm["t"]
            notes.append("the embedded time is when the file was closed; start taken from the name")
        elif (nm.get("day") or nm["t"].date()) != t.date():
            notes.append(f"the name says {nm.get('day') or nm['t'].date()}")
    day = t.date() if t else src.get("day")
    return t, clean({"start": t.isoformat() if t else None, "day": day.isoformat() if day else None,
                     "source": src["source"], "raw": src.get("raw"), "zone": src.get("zone"), "notes": notes})


def read_headers(path):
    """What ffprobe and the WAV chunk list say about one file, as read: this is what --cache keeps."""
    raw = {}
    try:
        with open(path, "rb") as fh:
            fh.read(1)
        raw["ffprobe"] = ffprobe(path)
    except PermissionError as e:
        raw["error"], raw["retry"] = "cannot be opened: " + (e.strerror or str(e)), True      # not kept: it may be allowed later
        return raw
    except OSError as e:
        raw["error"] = "cannot be read: " + (e.strerror or str(e))
        return raw
    if "wav" in (raw["ffprobe"]["format"].get("format_name") or ""):
        raw["wav"] = wav_header(path)
    return raw


def describe(rel, size, raw, tz):
    """Everything known about one file from its headers."""
    f = {"file": rel, "size": size, "problems": [], "kind": "audio" if os.path.splitext(rel)[1].lower() in AUDIO else "video",
         "duration": 0.0, "audio": [], "device": {}, "time": None, "_t": None, "_day": None, "_avchd": False, "_raw": raw}
    if raw.get("error"):
        f["problems"].append(raw["error"])
        return f
    j, tags = raw["ffprobe"], raw.get("exif") or {}
    fmt, ftags = j["format"], {k.lower(): v for k, v in (j["format"].get("tags") or {}).items()}
    seen, uniq = set(), []
    for s in j.get("streams", []):         # programs repeat their streams in the listing
        if s.get("index") not in seen and not (s.get("disposition") or {}).get("attached_pic"):
            seen.add(s.get("index"))
            uniq.append(s)
    vs = [s for s in uniq if s.get("codec_type") == "video"]
    au = [s for s in uniq if s.get("codec_type") == "audio"]

    def sdur(s):
        d = num(s.get("duration"))
        if d is None:
            m = re.match(r"(\d+):(\d\d):(\d\d(?:\.\d+)?)", (s.get("tags") or {}).get("DURATION", ""))
            d = int(m[1]) * 3600 + int(m[2]) * 60 + float(m[3]) if m else None
        return d
    f["kind"] = "video" if vs else "audio"
    f["container"] = fmt.get("format_name")
    f["duration"] = num(fmt.get("duration")) or max([sdur(s) or 0 for s in uniq] or [0]) or 0.0
    f["start"] = num(fmt.get("start_time"))
    f["video_start"] = num(vs[0].get("start_time")) if vs else None
    f["audio_start"] = num(au[0].get("start_time")) if au else None
    if not vs and not au:
        f["duration"] = 0.0
        f["problems"].append("no picture or sound in it")
    elif not f["duration"]:
        f["problems"].append("no length: empty or never finished")
    elif "mpeg" == f["container"] and size * 8 / f["duration"] > 40e6:        # far more than a program stream can carry
        f["problems"].append(f"length in doubt: {size / 1e6:.0f} MB is too much for {f['duration']:.0f} s; the timestamps start again inside the file")
    if vs:
        v = vs[0]
        a, _, b = (v.get("avg_frame_rate") or "0/1").partition("/")
        fo = v.get("field_order")
        f["video"] = clean({"codec_type": "video", "codec": v.get("codec_name"), "width": v.get("width"), "height": v.get("height"),
                            "avg_frame_rate": v.get("avg_frame_rate"), "fps": round(float(a) / float(b), 3) if num(a) and num(b) else None,
                            "r_frame_rate": v.get("r_frame_rate"), "field_order": fo, "tag": v.get("codec_tag_string"),
                            "start_time": v.get("start_time"), "duration": sdur(v)})
        f["video"]["interlaced"] = {"tt": True, "bb": True, "tb": True, "bt": True, "progressive": False}.get(fo)
    wav = raw.get("wav")
    f["audio"] = [clean({"codec": s.get("codec_name"), "channels": s.get("channels"), "rate": int(num(s.get("sample_rate")) or 0) or None,
                         "bits": s.get("bits_per_sample") or num(s.get("bits_per_raw_sample")), "start_time": s.get("start_time"),
                         "duration": sdur(s), "samples": wav.get("samples") if wav else None}) for s in au]
    if wav:
        f["wav"] = clean({k: wav.get(k) for k in ("chunks", "data_offset", "samples", "marks", "bext", "info")})
        f["_wav"] = wav
    # who or what wrote it
    stags = [{k.lower(): v for k, v in (s.get("tags") or {}).items()} for s in uniq]
    handlers = " ".join(str(t.get("handler_name", "")) for t in stags)
    soft = (ftags.get("encoder") or ftags.get("software") or ftags.get("com.apple.quicktime.software")
            or pick(tags, "Encoder", "Software", "WritingApp", "MuxingApp", groups=("ItemList", "Matroska", "Info", "RIFF", "Keys", "QuickTime", "UserData"))
            or (wav or {}).get("info", {}).get("ISFT") or ("Apple Core Media" if "Core Media" in handlers else None))
    make = (pick(tags, "Make", groups=("IFD0", "H264", "UserData", "Keys", "QuickTime")) or ftags.get("com.apple.quicktime.make")
            or ftags.get("make") or ("Android" if ftags.get("com.android.version") else None))
    model = pick(tags, "Model", groups=("IFD0", "H264", "UserData", "Keys", "QuickTime")) or ftags.get("com.apple.quicktime.model") or ftags.get("model")
    if not model:                          # some camcorders spell the model in unnamed fields of the video stream
        try:
            s = bytes.fromhex("".join(str(tags.get(f"H264:MDPM_0x00e{i}", ""))[2:] for i in range(1, 7))).decode("ascii").strip("\0 ")
            model = s if len(s) > 3 and s.isprintable() else None
        except ValueError:
            pass
    f["device"] = clean({
        "make": make, "model": model,
        "serial": pick(tags, "SerialNumber", "InternalSerialNumber", "CameraSerialNumber", "BodySerialNumber"),
        "lens": pick(tags, "LensModel", "Lens"), "lens_serial": pick(tags, "LensSerialNumber"),
        "firmware": pick(tags, "CanonFirmwareVersion", "FirmwareVersion", "Firmware"),
        "mode": pick(tags, "RecordingMode", groups=("H264",)),
        "timecode": camcorder_timecode(pick(tags, "TimeCode", groups=("H264",))) or next((t["timecode"] for t in stags if t.get("timecode")), None) or ftags.get("timecode"),
        "originator": (wav or {}).get("bext", {}).get("originator"), "software": soft,
        "stream_encoder": next((t["encoder"] for t in stags if t.get("encoder")), None),
        "layout": ",".join(wav["chunks"][:wav["chunks"].index("data")]) + f"@{wav['data_offset']}" if wav and "data_offset" in wav else None})
    if f["kind"] == "video" and optics(tags):
        f["optics"] = optics(tags)
    emb, nm = embedded_time(tags, ftags, wav, tz), name_time(os.path.splitext(os.path.basename(rel))[0], tz)
    f["_t"], f["time"] = file_time(emb, nm, f["duration"], (wav or {}).get("rate"))
    f["_day"] = dt.date.fromisoformat(f["time"]["day"]) if f["time"] and f["time"].get("day") else None
    f["_avchd"] = bool(pick(tags, "DateTimeOriginal", "Make", groups=("H264",))) or (
        "mpegts" in (f["container"] or "") and bool(vs) and vs[0].get("codec_tag_string") == "HDMV")
    return f


# ---------------------------------------------------------------- names and likeness

def base(f):
    return os.path.basename(f["file"])


def stem_of(f):
    return os.path.splitext(base(f))[0]


def squash(s):
    return re.sub(r"[^a-z0-9]", "", s.lower())


def tokens(stem):
    return re.findall(r"\d+|\D+", stem)


def next_name(a, b):
    """b is named as a with its counter one higher (00012 then 00013). A counter has three digits or more:
    S3 and S4 are two tracks, not two takes."""
    ta, tb = tokens(a), tokens(b)
    d = [i for i in range(len(ta)) if ta[i] != tb[i]] if len(ta) == len(tb) else []
    return (len(d) == 1 and ta[d[0]].isdigit() and tb[d[0]].isdigit() and min(len(ta[d[0]]), len(tb[d[0]])) >= 3
            and int(tb[d[0]]) == int(ta[d[0]]) + 1)


def track_tags(a, b):
    """The parts in which two names differ, if that is one short part only (S12 and S34, TR1 and TR2)."""
    ta, tb = tokens(a), tokens(b)
    d = [i for i in range(len(ta)) if ta[i] != tb[i]] if len(ta) == len(tb) else []
    if len(d) == 1 and all(len(x) <= (2 if x.isdigit() else 3) for x in (ta[d[0]], tb[d[0]])):      # 009 and 010 are takes, not tracks
        return ta[d[0]], tb[d[0]]
    return None


def shape(f):
    """What the streams look like: the files of one recording, and of one device, share it."""
    v, a = f.get("video") or {}, (f.get("audio") or [{}])[0]
    return (f.get("container"), v.get("codec"), v.get("width"), v.get("height"), round(v.get("fps") or 0), v.get("interlaced"),
            a.get("codec"), a.get("rate"), a.get("channels"))


def software_written(f):
    return bool(SOFTWARE.search(f.get("device", {}).get("software") or ""))


def has_device(f):
    d = f.get("device", {})
    return bool(d.get("make") or d.get("model") or d.get("serial") or d.get("originator") or f.get("_avchd"))


def recorder_made(f):
    """A sound file that shows it came from a recorder: its header names one, or has marks or a layout software does not write."""
    w = f.get("_wav") or {}
    return bool(f.get("device", {}).get("originator") or w.get("marks") or (w.get("data_offset", 44) > 100 and not software_written(f)))


# ---------------------------------------------------------------- recordings

def run_on(a, b):
    """As follows() in evsync.py: b's timestamps carry straight on from a's."""
    if a.get("start") is None or b.get("start") is None or b["start"] <= a["start"]:
        return False
    return abs(b["start"] - a["start"] - a["duration"]) <= 0.1


def clock_run_on(a, b, tol):
    """The embedded times agree that b started when a ended. None when one of them has no time."""
    if not a.get("_t") or not b.get("_t"):
        return None
    return abs((b["_t"] - a["_t"]).total_seconds() - a["duration"]) <= tol


def at_limit(a, lst):
    """a, or a file the recorder wrote beside it, stopped at the 2 or 4 GB file size limit."""
    return any(0 <= lim - s["size"] < 4 << 20 for lim in SIZE_LIMITS for s in lst
               if abs(s["duration"] - a["duration"]) <= 0.05 and (s is a or track_tags(stem_of(s), stem_of(a))))


def near_limit(f):
    """The file is about as big as a 2 or 4 GB limit allows: the recording went on in the next file."""
    return any(0 <= lim - f["size"] < 0.07 * lim for lim in SIZE_LIMITS)


def strands(files):
    """Files in sequence: what one device wrote as one recording, cut into files."""
    out, by_dir = [], defaultdict(list)
    for f in files:
        by_dir[os.path.dirname(f["file"])].append(f)
    for lst in by_dir.values():
        lst.sort(key=lambda f: (f.get("start") is None, f.get("start") or 0, f["file"]))
        groups = []
        for f in lst:
            best = None
            for g in groups:
                a = g["files"][-1]
                if shape(a) != shape(f):
                    continue
                how = None
                if f["kind"] == "video" and run_on(a, f) and clock_run_on(a, f, 5) is not False:
                    how = "timestamps"
                elif (f["kind"] == "video" and (f.get("start") or 0) < 0.2 and (a.get("start") or 0) < 0.2
                      and clock_run_on(a, f, 1.5) and next_name(stem_of(a), stem_of(f)) and has_device(a) and near_limit(a)):
                    how = "recording time"
                elif (f["kind"] == "audio" and next_name(stem_of(a), stem_of(f)) and clock_run_on(a, f, 5) is not False
                      and at_limit(a, lst)):
                    how = "size limit"
                if how and g.get("join", how) == how:
                    score = (next_name(stem_of(a), stem_of(f)), -abs((f.get("start") or 0) - (a.get("start") or 0) - a["duration"]))
                    if best is None or score > best[0]:
                        best = (score, g, how)
            if best:
                best[1]["files"].append(f)
                best[1]["join"] = best[2]
            else:
                groups.append({"files": [f]})
        out += groups
    return out


def length(s):
    return sum(f["duration"] for f in s["files"])


def same_take(a, b):
    """Two files a multitrack recorder wrote together: the same number of samples to the sample (two takes started
    by hand never are), the same format and header layout, names that differ only in a number, one folder (or a
    folder and one inside it)."""
    wa, wb = a.get("_wav") or {}, b.get("_wav") or {}
    da, db = os.path.dirname(a["file"]), os.path.dirname(b["file"])
    return bool(wa.get("samples") and wa["samples"] == wb.get("samples") and wa["samples"] > 10 * (wa.get("rate") or 1)
                and all(wa.get(k) == wb.get(k) for k in ("rate", "bits", "channels", "data_offset"))
                and re.sub(r"\d+", "#", stem_of(a)) == re.sub(r"\d+", "#", stem_of(b)) and stem_of(a) != stem_of(b)
                and (da == db or not da or not db or da.startswith(db + "/") or db.startswith(da + "/"))
                and not software_written(a) and not software_written(b))


def side_by_side(st):
    """Sound files a recorder wrote at the same time (one per input or pair of inputs): same length and names
    differing in one short tag, or the same number of samples to the sample."""
    parent = list(range(len(st)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i in range(len(st)):
        for k in range(i + 1, len(st)):
            a, b = st[i]["files"][0], st[k]["files"][0]
            if a["kind"] != "audio" or b["kind"] != "audio" or len(st[i]["files"]) != len(st[k]["files"]) or not a["audio"] or not b["audio"]:
                continue
            codec = lambda x: re.sub(r"^pcm_.*", "pcm", x["audio"][0].get("codec") or "")
            if (os.path.dirname(a["file"]) == os.path.dirname(b["file"]) and a["audio"][0].get("rate") == b["audio"][0].get("rate")
                    and codec(a) == codec(b) and abs(length(st[i]) - length(st[k])) <= 0.05 and track_tags(stem_of(a), stem_of(b))):
                parent[find(k)] = find(i)
            elif all(same_take(x, y) for x, y in zip(st[i]["files"], st[k]["files"])):
                parent[find(k)] = find(i)
    groups = defaultdict(list)
    for i in range(len(st)):
        groups[find(i)].append(st[i])
    return list(groups.values())


def new_rec(strand_list):
    files = [f for s in strand_list for f in s["files"]]
    r = {"files": files, "_first": files[0], "duration": max(length(s) for s in strand_list)}
    join = next((s.get("join") for s in strand_list if s.get("join")), None)
    if join:
        r["join"] = join
    if len(strand_list) > 1:
        r["_tracks"] = list(strand_list)
    return r


def pcm(path, w, first, count):
    """Sample frames of an uncompressed WAV, one list per channel."""
    if w.get("format") not in (1, 0xFFFE) or w.get("bits") not in (16, 24) or "data_offset" not in w:
        return None
    with open(path, "rb") as f:
        f.seek(w["data_offset"] + first * w["block"])
        raw = f.read(count * w["block"])
    n = len(raw) // w["block"]
    if w["bits"] == 16:
        a = array.array("h")
        a.frombytes(raw[:n * w["block"]])
        if sys.byteorder == "big":
            a.byteswap()
    else:
        a = [int.from_bytes(raw[i:i + 3], "little", signed=True) for i in range(0, n * w["block"], 3)]
    return [list(a[c::w["channels"]]) for c in range(w["channels"])]


def same_sound(folder, a, b):
    """Compare a second of sound at three places in two uncompressed WAV files, channel against channel (so a mono
    file can be matched to one side of a stereo file). Returns "same samples", "same sound at another level",
    "different sound", or None when it cannot be checked."""
    wa, wb = a.get("_wav"), b.get("_wav")
    if not wa or not wb or wa.get("rate") != wb.get("rate") or not wa.get("samples") or not wb.get("samples"):
        return None
    n, verdicts = min(wa["samples"], wb["samples"]), []
    for frac in (0.2, 0.5, 0.8):
        x = pcm(os.path.join(folder, a["file"]), wa, int(n * frac), wa["rate"])
        y = pcm(os.path.join(folder, b["file"]), wb, int(n * frac), wb["rate"])
        if not x or not y:
            return None
        best = None
        for cx in x:
            for cy in y:
                m = min(len(cx), len(cy))
                sx, sy = sum(v * v for v in cx[:m]), sum(v * v for v in cy[:m])
                if not sx or not sy:
                    continue
                if cx[:m] == cy[:m]:
                    c = 2.0
                else:
                    c = sum(p * q for p, q in zip(cx, cy)) / (sx * sy) ** 0.5
                best = c if best is None else max(best, c)
        if best is not None:
            verdicts.append("same" if best == 2.0 else "level" if best > 0.98 else "different")
    if not verdicts:
        return None
    if all(v == "same" for v in verdicts):
        return "same samples"
    if all(v in ("same", "level") for v in verdicts):
        return "same sound at another level"
    return "different sound"


def head_hash(path):
    """A fingerprint of the first and last 64 KB and three places between (silence at both ends is common);
    of the whole file when it is small."""
    try:
        with open(path, "rb") as f:
            n = os.path.getsize(path)
            if n <= 5 * 65536:
                return hashlib.md5(f.read()).hexdigest()
            d = f.read(65536)
            for at in (n // 4, n // 2, 3 * (n // 4), n - 65536):
                f.seek(at)
                d += f.read(65536)
        return hashlib.md5(d).hexdigest()
    except OSError:
        return None


def render_targets(folder, projects):
    """File names the editing projects say they render to."""
    out = {}
    for p in projects:
        if not p.lower().endswith((".kdenlive", ".mlt")):
            continue
        try:
            with open(os.path.join(folder, p), "r", encoding="utf-8", errors="replace") as f:
                txt = f.read(8 << 20)
        except OSError:
            continue
        for m in re.finditer(r'name="kdenlive:docproperties\.renderurl">([^<]+)<', txt):
            out[os.path.basename(m[1].replace("\\", "/")).lower()] = p
    return out


def lossy(f):
    return f["kind"] == "audio" and (f["audio"] or [{}])[0].get("codec", "") in ("mp3", "aac", "vorbis", "opus")


def sourceness(f):
    """Higher = more likely written by a device than made from another file."""
    return 2 * has_device(f) + 2 * bool((f.get("_wav") or {}).get("marks")) - 2 * software_written(f) - lossy(f)


def mark_derived(r, kind, frm, confidence, why, checked=None):
    r["role"], r["confidence"], r["why"] = "derived", confidence, [why + (f"; checked: {checked}" if checked else "")]
    r["derived"] = clean({"kind": kind, "from": frm, "checked": checked})
    r.pop("sound_of", None)
    r.pop("_sound_of", None)


def relate(recs, folder, projects, event, verify):
    """Find the files that were made from other files and the sound files that belong to a clip, then give every
    recording a role."""
    targets = render_targets(folder, projects)
    pstems = {os.path.splitext(os.path.basename(p))[0].lower() for p in projects}
    ev_names = {squash(x) for x in event.split("/")} | {squash(os.path.basename(folder))}
    ev_words = [w for w in re.findall(r"[a-z]+|\d+", event.split("/")[-1].lower()) if len(w) >= 3]
    if len(ev_words) < 2:
        ev_words = [w for w in re.findall(r"[a-z]+|\d+", event.lower()) if len(w) >= 3]
    undecided = lambda r: "role" not in r

    # 1. the same bytes twice
    by_size = defaultdict(list)
    for r in recs:
        if len(r["files"]) == 1 and r["_first"]["size"] > 1024:
            by_size[r["_first"]["size"]].append(r)
    for lst in by_size.values():
        by_hash = defaultdict(list)
        for r in lst if len(lst) > 1 else []:
            raw = r["_first"]["_raw"]
            if "hash5" not in raw:
                raw["hash5"] = head_hash(os.path.join(folder, r["_first"]["file"]))
            by_hash[raw["hash5"]].append(r)
        for h, same in by_hash.items():
            if h and len(same) > 1:
                same.sort(key=lambda r: (-sourceness(r["_first"]), len(r["_first"]["file"]), r["_first"]["file"]))
                for r in same[1:]:
                    mark_derived(r, "identical copy", [same[0]["_first"]["file"]], "high",
                                 f"same size as {same[0]['_first']['file']} and the same bytes at five places")

    # 2. named by a project as the file it renders
    for r in recs:
        p = targets.get(base(r["_first"]).lower())
        if p and undecided(r):
            mark_derived(r, "finished export", [p], "high", f"the project {p} renders to this file")

    # 3. same length and a related name: a copy, or the sound that goes with a clip. The copy is a file on its
    #    own; what it was made from may be one file of a longer recording.
    def related(x, y):             # y is named as x with something added, or the same with another ending,
        sx, sy = stem_of(x).lower(), stem_of(y).lower()        # or they are a meeting recorder's audio<n> and video<n>
        twin = re.fullmatch(r"(audio|video)\d{6,}", sx) and re.fullmatch(r"(audio|video)\d{6,}", sy) and sx[5:] == sy[5:]
        return bool(twin) or sy.startswith(sx) or base(y).lower().startswith(base(x).lower())

    every = [(f, r) for r in recs for f in r["files"]]
    for rb in recs:
        b = rb["_first"]
        if len(rb["files"]) != 1 or not rb["duration"]:
            continue
        for a, ra in every:
            if ra is rb or not a["duration"] or not (related(a, b) or related(b, a)):
                continue
            if ra.get("role") == "derived" and b["file"] in (ra["derived"].get("from") or []):
                continue                                       # a is already known to be a copy of b
            if abs(a["duration"] - b["duration"]) > max(0.25, 0.0001 * a["duration"]):
                continue
            if a["kind"] != b["kind"]:                         # a clip and a sound file
                if b["kind"] != "audio" or not undecided(rb) or rb.get("_sound_of"):
                    continue
                ca = (a.get("audio") or [{}])[0].get("duration")
                exact = ca is not None and abs(ca - b["duration"]) < 0.002
                if software_written(b) and not has_device(b):
                    mark_derived(rb, "sound taken from a clip", [a["file"]], "high" if exact else "medium",
                                 f"written by {b['device']['software']}, named after {a['file']}, "
                                 + ("and as long as its sound to the millisecond" if exact else "and the same length"))
                    ra.setdefault("sidecars", []).append({"file": b["file"], "of": a["file"], "kind": "sound taken from the clip"})
                else:
                    rb["sound_of"], rb["_sound_of"] = a["file"], ra
                    ra.setdefault("sidecars", []).append({"file": b["file"], "of": a["file"], "kind": "recorded with the clip"})
                continue
            if has_device(a) and has_device(b) and not software_written(a) and not software_written(b) and stem_of(a).lower() == stem_of(b).lower():
                continue                                       # two devices that happen to count their files alike
            if (sourceness(a), -len(stem_of(a))) < (sourceness(b), -len(stem_of(b))):
                continue                                       # b looks more like the original of the two
            if not undecided(rb) or (has_device(b) and not software_written(b)):
                continue
            chk = same_sound(folder, a, b) if verify else None
            if chk == "different sound":
                rb.setdefault("notes", []).append(f"as long as {a['file']} and named like it, but the sound differs")
                continue
            if b["kind"] == "video":
                kind = "transcoded copy"
            else:
                kind = "mono split" if b["audio"][0].get("channels") == 1 and (a["audio"][0].get("channels") or 0) > 1 else "processed copy"
            na, nb = (a.get("_wav") or {}).get("samples"), (b.get("_wav") or {}).get("samples")
            sure = "high" if chk or (na and na == nb) or (software_written(b) and abs(a["duration"] - b["duration"]) < 0.05) else "medium"
            mark_derived(rb, kind, [a["file"]], sure, f"as long as {a['file']}" + (" to the sample" if na and na == nb else "") + " and named after it"
                         + (f"; written by {b['device']['software']}" if software_written(b) else ""), chk)

    # 4. a recorder's tracks that hold the same sound twice: a stereo file and its two sides as mono files
    out = []
    for r in recs:
        tr = r.get("_tracks") or []
        tag = {}
        for s in tr:
            t = track_tags(stem_of(s["files"][0]), stem_of(next(o for o in tr if o is not s)["files"][0]))
            tag[id(s)] = t[0] if t else ""
        chans = lambda s: s["files"][0]["audio"][0].get("channels")
        samples = lambda s: (s["files"][0].get("_wav") or {}).get("samples")
        marks = lambda s: bool((s["files"][0].get("_wav") or {}).get("marks"))
        for st in [s for s in tr if chans(s) == 2 and len(tag[id(s)]) == 2] if undecided(r) else []:
            monos = [s for s in tr if chans(s) == 1 and len(tag[id(s)]) == 1 and tag[id(s)] in tag[id(st)]]
            if len(monos) != 2 or {tag[id(m)] for m in monos} != set(tag[id(st)]) or st not in r["_tracks"]:
                continue
            chk = None
            if verify:
                got = [same_sound(folder, st["files"][0], m["files"][0]) for m in monos]
                chk = got[0] if got[0] == got[1] else "different sound" if "different sound" in got else None
            if chk == "different sound":
                continue
            exact = all(samples(m) and samples(m) == samples(st) for m in monos)
            if all(marks(m) for m in monos) and not marks(st):          # the recorder's marks are in the mono files only
                dups, kind, src = [st], "joined from mono files", [f["file"] for m in monos for f in m["files"]]
                why = "holds the same sound as the two mono files, which carry the recorder's marks while this file does not"
            else:
                dups, kind, src = monos, "mono split", [f["file"] for f in st["files"]]
                why = ("as long as the stereo file" + (" to the sample" if exact else "") + " and named as one of its sides; "
                       "which of the two the recorder wrote is not certain")
            for s in dups:
                r["_tracks"].remove(s)
                n = new_rec([s])
                mark_derived(n, kind, src, "high" if chk else "medium", why, chk)
                out.append(n)
        if tr:
            r["files"] = [f for s in r["_tracks"] for f in s["files"]]
            r["_first"] = r["files"][0]
            if len(r["_tracks"]) < 2:
                del r["_tracks"]
        out.append(r)
    recs = out

    # 5. a file as long as a whole chain of camera files: the chain joined into one
    chains = [r for r in recs if r.get("join") and len(r["files"]) > 1 and undecided(r) and r["_first"]["kind"] == "video"]
    for rb in recs:
        b = rb["_first"]
        if not undecided(rb) or rb.get("join") or has_device(b) or not rb["duration"] or SCREEN_NAME.search(stem_of(b)):
            continue
        if b["kind"] == "audio" and not software_written(b) and b["audio"][0].get("codec", "").startswith("pcm"):
            continue                                           # a recorder that ran as long as the camera is not a copy
        for ra in chains:
            if abs(ra["duration"] - rb["duration"]) <= max(1.0, 0.0005 * ra["duration"]):
                sub = squash(os.path.basename(os.path.dirname(ra["_first"]["file"])))
                named = bool(sub) and squash(stem_of(b)).startswith(sub)
                mark_derived(rb, "joined copy" if b["kind"] == "video" else "sound of a joined copy", ra,
                             "high" if named or software_written(b) else "medium",
                             f"as long as the {len(ra['files'])} files from {ra['_first']['file']} on put together"
                             + (f"; written by {b['device']['software']}" if software_written(b) else ""))
                break

    # 6. sound with exactly as many samples as a recorder's file, and no sign of a recorder itself
    snd = [r for r in recs if r["_first"]["kind"] == "audio" and (r["_first"].get("_wav") or {}).get("samples")]
    for rb in snd:
        b = rb["_first"]
        if not undecided(rb) or recorder_made(b):
            continue
        for ra in snd:
            a = ra["_first"]
            if ra is rb or not recorder_made(a) or a["_wav"]["samples"] != b["_wav"]["samples"] or a["_wav"].get("rate") != b["_wav"].get("rate"):
                continue
            chk = same_sound(folder, a, b) if verify else None
            if chk == "different sound":
                continue
            mark_derived(rb, "made from other sound files", [f["file"] for f in ra["files"]], "high" if chk else "medium",
                         f"exactly as many samples as {a['file']}, which shows it came from a recorder while this file does not", chk)
            break

    # 6b. compressed sound named after a recorder's uncompressed file, whatever its length: a cut or a mix of it
    plain = [(f, r) for f, r in every if f["kind"] == "audio" and f["audio"] and (f["audio"][0].get("codec") or "").startswith("pcm")
             and not software_written(f) and r.get("role") != "derived"]
    for rb in recs:
        b = rb["_first"]
        if not undecided(rb) or rb.get("_sound_of") or len(rb["files"]) != 1 or not lossy(b) or has_device(b) or SCREEN_NAME.search(stem_of(b)):
            continue
        for a, ra in plain:
            sa, sb = stem_of(a).lower(), stem_of(b).lower()
            cp = os.path.commonprefix([sa, sb])
            if ra is not rb and len(cp) >= 6 and re.search(r"\d{3}", cp) and len(cp) >= len(sa) - 4 and os.path.dirname(a["file"]) == os.path.dirname(b["file"]):
                mark_derived(rb, "processed copy", [a["file"]], "medium",
                             f"compressed sound named after {a['file']}, which is uncompressed, but not of its length: a cut or a mix of it")
                break

    # 7. the rest: decide from the file itself
    for r in recs:
        f = r["_first"]
        if not undecided(r) or r.get("_sound_of"):
            continue
        stem, dev, v = stem_of(f), f.get("device", {}), f.get("video") or {}
        named = (stem.lower() in pstems or squash(stem) in ev_names or any(squash(stem).startswith(n) for n in ev_names if len(n) > 5)
                 or (len(ev_words) >= 2 and all(w in stem.lower() for w in ev_words)))
        if not f["duration"] and named and f["kind"] == "video" and "opened" not in "".join(f["problems"]):
            mark_derived(r, "export that was never finished", [], "medium", "named after the event or a project; " + (f["problems"] or ["no length"])[0])
        elif not f["duration"]:
            r["role"], r["confidence"], r["why"] = "unknown", "low", [(f["problems"] or ["no length"])[0]]
        elif f["kind"] == "video":
            if f.get("_avchd") or (dev.get("make") and dev.get("make") != "Android") or dev.get("serial"):
                r["role"], r["confidence"] = "camera", "high"
                r["why"] = ["a camcorder's file layout" + (" with its recording data" if dev.get("make") or f["time"] else "") if f.get("_avchd") else
                            f"written by a camera ({' '.join(x for x in (dev.get('make'), dev.get('model')) if x)})"]
            elif dev.get("make") == "Android":
                r["role"], r["confidence"], r["why"] = "camera", "high", ["written by a phone"]
            elif SCREEN_NAME.search(stem):
                r["role"], r["confidence"] = "screen", "high" if f["time"] else "medium"
                r["why"] = ["no camera data, and named the way screen and meeting recorders name their files"]
            elif software_written(f) or (f["container"] in ("mpeg", "matroska,webm") and not f["time"]):
                mark_derived(r, "finished export" if named else "export or processed copy", [],
                             "high" if stem.lower() in pstems and software_written(f) else "medium" if named or software_written(f) else "low",
                             (f"written by {dev['software']}, no camera data" if dev.get("software") else "no camera data, in a format cameras do not write")
                             + ("; named after the event or a project" if named else ""))
            elif named and not CAMERA_NAME.search(stem):
                mark_derived(r, "finished export", [], "low", "named after the event or a project, as a person names a file and no device does; "
                             "nothing in it says what made it: a finished or delivered copy, or a recording that was renamed")
            elif f["time"] and f["time"]["source"] != "name" and ((v.get("width"), v.get("height")) not in CAMERA_SIZES
                                                                  or re.search(r"\d{8}-\d{6}Z", stem)):
                r["role"], r["confidence"] = "screen", "medium"
                r["why"] = ["no camera data; the picture size or the name is a screen or room recorder's, not a camera's"]
            elif CAMERA_NAME.search(stem) and f["time"]:
                r["role"], r["confidence"], r["why"] = "camera", "medium", ["named and dated like a camera file, but says nothing about the camera"]
            elif f["time"] and f["time"].get("start") and f["time"]["source"] == "name":
                r["role"], r["confidence"] = "screen", "medium" if not f["audio"] else "low"
                r["why"] = ["no camera data; named by date and time as capture recorders name their files" + ("; no sound track" if not f["audio"] else "")]
            else:
                r["role"], r["confidence"], r["why"] = "unknown", "low", ["a video with nothing that says what made it"]
        elif recorder_made(f):
            r["role"], r["confidence"] = "sound", "high"
            r["why"] = [f"a sound recorder's file ({dev['originator']})" if dev.get("originator") else "a sound recorder's header or marks"]
        elif software_written(f):
            mark_derived(r, "made by software", [], "medium", f"written by {dev['software']}, not by a recorder")
        elif SCREEN_NAME.search(stem):
            r["role"], r["confidence"], r["why"] = "screen", "medium", ["sound named the way meeting recorders name their files"]
        elif f["audio"] and f["audio"][0].get("codec", "").startswith("pcm") and re.search(r"\d{3}", stem):
            r["role"], r["confidence"] = "sound", "medium"
            r["why"] = ["uncompressed sound with a take number in its name; the file does not say what recorded it"]
        else:
            r["role"], r["confidence"] = "sound", "low"
            r["why"] = ["sound with nothing that says what made it: it may be an edited copy"]
    seq = defaultdict(list)                 # a camera's file that lost its data: named in sequence with that camera's files
    place = lambda x: (os.path.dirname(x["file"]), re.sub(r"\d+", "#", base(x)), shape(x))
    for c in recs:
        for x in c["files"] if c.get("role") == "camera" and c["confidence"] == "high" else []:
            if file_number(x) is not None:
                seq[place(x)].append((file_number(x), c))
    for r in recs:
        f = r["_first"]
        if r.get("role") == "unknown" and f["kind"] == "video" and f["duration"] and file_number(f) is not None and seq.get(place(f)):
            n, near = file_number(f), seq[place(f)]
            if min(k for k, _ in near) - 3 <= n <= max(k for k, _ in near) + 3:
                like = min(near, key=lambda t: abs(t[0] - n))[1]
                r["role"], r["confidence"], r["_like"] = "camera", "medium", like
                r["why"] = [f"named in sequence with {base(like['_first'])} and in the same picture format, but with no camera data: "
                            "probably a file the camera did not close, repaired later"]
    for r in recs:                          # a sound file that goes with a clip is what the clip is
        c = r.get("_sound_of")
        if not c or not undecided(r):
            continue
        if c["role"] == "derived":
            mark_derived(r, "sound of a derived file", [c["_first"]["file"]], c["confidence"], f"goes with {c['_first']['file']}, which is derived")
        else:
            r["role"], r["confidence"] = "screen" if c["role"] == "screen" else "sound", "medium"
            r["why"] = [f"as long as {r['sound_of']} and named after it: the sound of that recording in a file of its own"]
    return recs


# ---------------------------------------------------------------- devices, clocks, timeline

def device_key(f, role):
    d = f.get("device", {})
    if d.get("serial"):
        return ("serial", d.get("make"), d.get("model"), d["serial"])
    look = shape(f)
    if role == "screen" and f.get("video"):         # a capture recorder's frame rate wanders, and it drops the sound track when nothing is plugged in
        look = look[:4]
    elif role == "camera" and not f.get("_avchd") and (d.get("model") or d.get("make") in PHONES):
        look = None                                 # a phone's frame rate wanders too; a camera that names itself can change its picture format
    return (role, d.get("make"), d.get("model"), d.get("mode"), d.get("originator"), d.get("layout"),
            bool(d.get("timecode")) if f.get("_avchd") else None, look,
            re.sub(r"\d+", "#", stem_of(f)) + os.path.splitext(f["file"])[1].lower())


def device_label(f, role):
    d, v, a = f.get("device", {}), f.get("video") or {}, (f.get("audio") or [{}])[0]
    make, model = d.get("make") or "", d.get("model") or ""
    who = (model if make and model.lower().startswith(make.lower()) else " ".join(x for x in (make, model) if x)) \
        or d.get("originator") or {"screen": "screen recorder", "sound": "sound recorder"}.get(role, "camera")
    if v:
        mode = d.get("mode") if d.get("mode") and not d["mode"].startswith("Unknown") else None
        what = f"{mode} " * bool(mode) + f"{v.get('height')}{'i' if v.get('interlaced') else 'p'}{v.get('fps') or ''}"
    else:
        what = f"{a.get('channels')} ch {a.get('rate')} Hz"
    return f"{who}, {what}, files like {re.sub(r'[0-9]+', '#', base(f))}"


def file_number(f):
    """The counter in a camera's file name: its first run of three or more digits."""
    m = re.search(r"\d{3,}", stem_of(f))
    return int(m[0]) if m else None


def number_runs(recs):
    """Runs of rising file numbers, in time order, as [first, last]. A second run means the memory card was
    changed or the numbering started again: a camcorder's numbering belongs to the card. Recordings with no
    time cannot be put in order and are left out."""
    runs = []
    for r in [r for r in recs if r["_first"].get("_t")] or recs:
        for f in r["files"]:
            n = file_number(f)
            if n is None:
                return []
            if runs and n > runs[-1][1]:
                runs[-1][1] = n
            else:
                runs.append([n, n])
    return runs


def follows_on(prev, r):
    """How well recording r follows recording prev on one device; smaller is better. Timecode that runs on from
    one to the other (or that kept step with the clock between them) counts first, then how alike the folder
    names end (".../hall A/cam 2" after ".../hall B/cam 2")."""
    a, b = prev["files"][-1], r["files"][0]
    tc = lambda f: re.match(r"(\d\d):(\d\d):(\d\d)", f.get("device", {}).get("timecode") or "")
    gap, ta, tb = 86400.0, tc(a), tc(b)
    if ta and tb:
        secs = lambda m: int(m[1]) * 3600 + int(m[2]) * 60 + int(m[3])
        g = (secs(tb) - secs(ta) - a["duration"]) % 86400
        gap = min(g, 86400 - g)
        if a.get("_t") and b.get("_t"):
            c = (g - ((b["_t"] - a["_t"]).total_seconds() - a["duration"])) % 86400
            gap = min(gap, c, 86400 - c)
    da, db = os.path.dirname(a["file"])[::-1], os.path.dirname(b["file"])[::-1]
    return (round(gap / 5), -len(os.path.commonprefix([da, db])))


def find_devices(recs):
    """Recordings that look alike and never overlap are taken to be one device. When several devices are free to
    take the next recording, the one it follows on from best gets it."""
    devs, by_key = [], defaultdict(list)
    for r in recs:
        if r["role"] in SOURCE and not r.get("_sound_of"):
            by_key[device_key((r.get("_like") or r)["_first"], r["role"])].append(r)
    for lst in by_key.values():
        lst.sort(key=lambda r: (r["_first"]["_t"] or dt.datetime.max, r["_first"]["file"]))
        lanes, serial = [], bool(lst[0]["_first"].get("device", {}).get("serial"))
        for r in lst:                              # two that ran at once cannot be the same device
            t0 = r["_first"]["_t"]
            free = [ln for ln in lanes if serial or not t0 or not ln[-1]["_first"]["_t"]
                    or ln[-1]["_first"]["_t"] + dt.timedelta(seconds=ln[-1]["duration"] - 2) <= t0]
            lane = min(free, key=lambda ln: follows_on(ln[-1], r), default=None)
            if lane is None:
                lanes.append([r])
            else:
                lane.append(r)
        for ln in lanes:
            f, role = ln[0]["_first"], ln[0]["role"]
            d = f.get("device", {})
            kind = {"sound": "recorder", "screen": "screen"}.get(role, "phone" if d.get("make") in PHONES else "camera")
            devs.append({"kind": kind, "label": device_label(f, role), "make": d.get("make"), "model": d.get("model"),
                         "serial": d.get("serial"), "lens": d.get("lens"), "lens_serial": d.get("lens_serial"), "firmware": d.get("firmware"),
                         "first_timecode": d.get("timecode"), "number_runs": number_runs(ln) if kind == "camera" else None,
                         "zone": (f.get("time") or {}).get("zone") if (f.get("time") or {}).get("source") in ("avchd", "exif") else None,
                         "_recs": ln})
    devs.sort(key=lambda d: (("camera", "phone", "screen", "recorder").index(d["kind"]), d["_recs"][0]["_first"]["file"]))
    for i, d in enumerate(devs):
        d["id"] = f"D{i + 1}"
        for r in d["_recs"]:
            r["device"] = d["id"]
    for r in recs:
        if r.get("_sound_of") and r["_sound_of"].get("device"):
            r["device"] = r["_sound_of"]["device"]
    return devs


def folder_dates(name):
    """What a folder name says about the date: tests a day must pass one of, and the part of the name they come from."""
    m = re.search(r"(?<!\d)(20\d\d)[-_.](\d\d)[-_.](\d\d)(?!\d)", name)
    if m:
        try:
            d0 = dt.date(int(m[1]), int(m[2]), int(m[3]))
            return [lambda d: abs((d - d0).days) <= 1], m[0]
        except ValueError:
            pass
    m = re.search(r"(?<!\d)(\d\d)[-_.](\d\d)[-_.](\d\d)(?!\d)", name)
    if m:
        a, b, c, tests = int(m[1]), int(m[2]), int(m[3]), []
        for y, mo, dd in ((a, b, c), (c, b, a), (c, a, b)):      # year first, day first, month first
            try:
                d0 = dt.date(2000 + y, mo, dd)
                tests.append(lambda d, d0=d0: abs((d - d0).days) <= 1)
            except ValueError:
                pass
        if tests:
            return tests, m[0]
    m = re.search(r"(?<!\d)(20\d\d)[-_.](\d\d)(?!\d)", name)
    if m and 1 <= int(m[2]) <= 12:
        first = dt.date(int(m[1]), int(m[2]), 1)
        last = (first + dt.timedelta(days=32)).replace(day=1) - dt.timedelta(days=1)
        return [lambda d: first <= d <= last], m[0]
    m = re.search(r"(?<!\d)(20\d\d)(?!\d)", name)
    if m:
        return [lambda d: d.year == int(m[1])], m[0]
    return [], None


def zone_hours(zone):
    """'+08:00', '-08:00 DST' -> hours from UTC (a summer-time mark adds one). None when the file does not say."""
    m = re.match(r"([+-])(\d\d):?(\d\d)", zone or "")
    return (1 if m[1] == "+" else -1) * (int(m[2]) + int(m[3]) / 60) + ("DST" in zone) if m else None


def local_hours(day, tz):
    """Hours from UTC in the event's time zone on that day."""
    noon = dt.datetime(day.year, day.month, day.day, 12)
    if tz:
        import zoneinfo
        return noon.replace(tzinfo=zoneinfo.ZoneInfo(tz)).utcoffset().total_seconds() / 3600
    return noon.astimezone().utcoffset().total_seconds() / 3600


def converted_later(f):
    """A meeting recorder that keeps its own format and converts it afterwards (files named video<number>.mp4 and
    audio<number>.m4a, or zoom_<n>.mp4) stamps the file when it converts it: after the meeting, sometimes hours after."""
    return bool(f["time"] and f["time"]["source"] == "quicktime" and re.match(r"(video|audio)\d{6,}$|zoom_\d+$", stem_of(f), re.I))


def check_clocks(devs, event, today, tz=None):
    """Decide which clocks can be used, by comparing the recorders with the folder name and with each other.
    What is judged is one recorder on one day: a card can also hold a recording from some earlier day.
    A clock set to a far-off time zone counts for less: nobody set it for this event."""
    problems, warnings, units = [], [], []
    for d in devs:
        d["_far"] = False
        day = next((r["_first"]["_day"] for r in d["_recs"] if r["_first"]["_day"] and r["_first"]["_day"].year >= 2005), None)
        if day and zone_hours(d.get("zone")) is not None:
            d["_far"] = abs(zone_hours(d["zone"]) - local_hours(day, tz)) > 2
        by_day = defaultdict(list)
        for r in d["_recs"]:
            by_day[r["_first"]["_day"]].append(r)
        d["_units"] = []
        for day, rs in by_day.items():
            u = {"dev": d, "day": day, "recs": rs, "clock": None, "note": None}
            if day is None:
                u["clock"] = "none"
            elif all(converted_later(r["_first"]) for r in rs):
                u["clock"], u["note"] = "converted", "the time in the file is when the meeting recorder converted it, which can be hours after the meeting"
            elif day.year < 2005:
                u["clock"], u["note"] = "unset", f"dated {day}: the clock was never set"
            elif day > today + dt.timedelta(days=1):
                u["clock"], u["note"] = "future", f"dated {day}, which has not happened yet"
            d["_units"].append(u)
            units.append(u)
    clusters = []
    for u in sorted((u for u in units if u["clock"] is None), key=lambda u: u["day"]):
        if clusters and (u["day"] - max(x["day"] for x in clusters[-1])).days <= 1:      # days next to each other are one stretch
            clusters[-1].append(u)
        else:
            clusters.append([u])
    tests, said = folder_dates(event.split("/")[-1])
    if not tests:
        tests, said = folder_dates(event)
    devices = lambda c: list({id(u["dev"]): u["dev"] for u in c}.values())
    weight = lambda c: sum({"screen": 3, "phone": 3, "camera": 2, "recorder": 1}[d["kind"]] - d["_far"] for d in devices(c))
    fits = [c for c in clusters if any(t(u["day"]) for u in c for t in tests)]
    if tests and clusters and not fits:
        warnings.append(f"no recorder's date fits the folder name ({said})")
    cands = fits or clusters
    top = max(map(weight, cands), default=0)
    good = [c for c in cands if weight(c) == top]
    tie = len(good) > 1
    if tie:                                     # go on with the part that has more material, and say so
        warnings.append("the recorders disagree about the date and nothing says which is right")
        good.sort(key=lambda c: -sum(r["duration"] for u in c for r in u["recs"]))
    ref = min((u["day"] for u in good[0]), default=None) if good else None
    home = {id(d) for d in devices(good[0])} if good else set()
    for c in clusters:
        for u in c:
            if c is good[0]:
                u["clock"] = "ok" if not tie and (fits or len(devices(c)) > 1) else "unchecked"
                if tie:
                    u["note"] = "the recorders disagree about the date; this is the larger part"
                    continue
                if u["clock"] == "unchecked":
                    u["note"] = "nothing to compare it with"
            elif id(u["dev"]) in home:
                u["clock"], u["note"] = "another day", f"dated {u['day']}: an earlier or later day than this recorder's other recordings"
            elif tie and c in good:
                u["clock"], u["note"] = "another day", f"dated {u['day']}: the recorders disagree about the date; this is the smaller part"
            elif len(devices(c)) > 1:
                u["clock"], u["note"] = "another day", f"dated {u['day']}, as another recorder is: a second day in this folder"
            else:
                n = (u["day"] - ref).days
                u["clock"] = "off"
                u["note"] = (f"dated {u['day']}, {abs(n)} day{'s' * (abs(n) != 1)} {'before' if n < 0 else 'after'} the other recorders ({ref})"
                             + (f", which fit the folder name ({said})" if fits and not any(t(u["day"]) for t in tests) else "")
                             + (f"; its clock is set to another time zone ({u['dev']['zone']})" if u["dev"]["_far"] else ""))
    rank = ("ok", "unchecked", "another day", "off", "converted", "unset", "future", "none")
    for d in devs:                              # a recorder is as good as its best day
        best = min(d["_units"], key=lambda u: (rank.index(u["clock"]), -sum(r["duration"] for r in u["recs"])))
        d["clock"] = best["clock"]
        if best["note"]:
            d["clock_note"] = best["note"]
        if d["clock"] in ("off", "unset", "future"):
            problems.append(f"{d['id']} ({d['label']}): {d['clock_note']}")
        for u in d["_units"]:
            for r in u["recs"]:
                r["clock"] = u["clock"]
                if u["note"]:
                    r["clock_note"] = u["note"]
    return problems, warnings


def iso(t):
    return t.isoformat(timespec="seconds")


def most_at_once(spans):
    best = live = 0
    for _, step in sorted((t, s) for a, b in spans for t, s in ((a, 1), (b, -1))):      # ends sort before starts
        live += step
        best = max(best, live)
    return best


def make_timeline(recs, devs, slack):
    src = [r for r in recs if r["role"] in SOURCE and not r.get("_sound_of")]
    hours = lambda role: round(sum(r["duration"] for r in recs if r["role"] == role and not r.get("_sound_of")) / 3600, 4)
    tl = {"recorded_hours": {k: hours(k) for k in SOURCE}}
    tl["recorded_hours"]["source"] = round(sum(tl["recorded_hours"][k] for k in SOURCE), 4)
    tl["recorded_hours"]["derived"] = hours("derived")
    placed, unplaced = [], []
    for r in src:
        t = r["_first"]["_t"]
        if t and r.get("clock") in GOOD_CLOCK:
            r["_span"] = (t, t + dt.timedelta(seconds=r["duration"]))
            placed.append(r)
        else:
            unplaced.append({"id": r["id"], "why": r.get("clock_note") if r.get("clock") not in GOOD_CLOCK and r.get("clock_note")
                             else "only the date is known" if r["_first"]["_day"] else "no recording time in the file"})
    placed.sort(key=lambda r: r["_span"])
    cams = [r["_span"] for r in placed if r["role"] == "camera"]
    half, wide = dt.timedelta(seconds=slack / 2), []
    for d in devs:                          # with clocks allowed to be off: each camera's clips widened and run together
        spans = sorted((r["_span"][0] - half, r["_span"][1] + half) for r in d["_recs"] if "_span" in r and r["role"] == "camera")
        for a, b in spans:
            if wide and wide[-1][2] is d and a <= wide[-1][1]:
                wide[-1][1] = max(wide[-1][1], b)
            else:
                wide.append([a, b, d])
    lost = sum(1 for d in devs if d["kind"] in ("camera", "phone") and d["clock"] not in GOOD_CLOCK)
    tl["cameras_at_once"] = most_at_once(cams)
    tl["cameras_at_once_possible"] = most_at_once([(a, b) for a, b, _ in wide]) + lost
    tl["sound_at_once"] = most_at_once([r["_span"] for r in placed if r["role"] == "sound"])
    main = [r for r in placed if r["clock"] != "another day"] or placed      # the event itself, not an older clip left on a card
    if main:
        a, b = min(r["_span"][0] for r in main), max(r["_span"][1] for r in main)
        tl.update(day=a.date().isoformat(), start=iso(a), end=iso(b), span_hours=round((b - a).total_seconds() / 3600, 2))
        tl["other_days"] = sorted({r["_span"][0].date().isoformat() for r in placed if r not in main})
    blocks = []
    for r in placed:
        if blocks and (r["_span"][0] - blocks[-1]["_end"]).total_seconds() <= BLOCK_GAP:
            blocks[-1]["_recs"].append(r)
            blocks[-1]["_end"] = max(blocks[-1]["_end"], r["_span"][1])
        else:
            blocks.append({"_start": r["_span"][0], "_end": r["_span"][1], "_recs": [r]})
    tl["blocks"] = [{"start": iso(b["_start"]), "end": iso(b["_end"]),
                     "hours": round((b["_end"] - b["_start"]).total_seconds() / 3600, 2),
                     "cameras_at_once": most_at_once([r["_span"] for r in b["_recs"] if r["role"] == "camera"]),
                     "recordings": [r["id"] for r in b["_recs"]]} for b in blocks]
    tl["placed"] = [r["id"] for r in placed]
    tl["unplaced"] = unplaced
    tl["could_overlap"] = []
    for i, a in enumerate(placed):
        for b in placed[i + 1:]:
            if a.get("device") != b.get("device"):
                ov = (min(a["_span"][1], b["_span"][1]) - max(a["_span"][0], b["_span"][0])).total_seconds()
                if ov > -slack:
                    tl["could_overlap"].append([a["id"], b["id"], round(ov)])
    group = {d["id"]: {d["id"]} for d in devs}             # devices that ran together, directly or through another
    dev_of = {r["id"]: r.get("device") for r in placed}
    for a, b, _ in tl["could_overlap"]:
        ga, gb = group[dev_of[a]], group[dev_of[b]]
        if ga is not gb:
            ga |= gb
            for x in gb:
                group[x] = ga
    total = {d["id"]: sum(r["duration"] for r in d["_recs"] if "_span" in r and r["clock"] != "another day") for d in devs}
    main = max(group.values(), key=lambda g: (len(g) > 1, sum(total[x] for x in g)), default=set())
    most = max((total[x] for x in main), default=0)
    spans = lambda d: [r["_span"] for r in d["_recs"] if "_span" in r and r["clock"] != "another day"]
    core = [sp for d in devs if d["id"] in main for sp in spans(d)]
    tl["apart"] = []
    for d in devs:
        if len(main) > 1 and d["id"] not in main and spans(d) and total[d["id"]] >= 0.25 * most:
            a, b = min(x for x, _ in core), max(y for _, y in core)
            after = min((x - b).total_seconds() for x, _ in spans(d))
            before = min((a - y).total_seconds() for _, y in spans(d))
            if max(after, before) > APART_GAP:
                tl["apart"].append({"device": d["id"], "hours": round((after if after > 0 else -before) / 3600, 1)})
    return tl


# ---------------------------------------------------------------- one event

def list_folder(folder):
    media, stills, projects, counts = [], [], [], Counter()
    for d, dirs, fs in os.walk(folder):
        aup = {os.path.splitext(f)[0] for f in fs if f.lower().endswith(".aup")}
        keep = []
        for x in sorted(dirs):
            if x.startswith(".") or x.lower() in ("proxy", "proxies", "k3d") or (x.endswith("_data") and x[:-5] in aup):
                counts["skipped"] += sum(len(fl) for _, _, fl in os.walk(os.path.join(d, x)))
            else:
                keep.append(x)
        dirs[:] = keep
        for f in sorted(fs):
            rel, e = os.path.relpath(os.path.join(d, f), folder).replace(os.sep, "/"), os.path.splitext(f)[1].lower()
            if f.startswith(".") or f.lower() in ("thumbs.db", "desktop.ini") or f.endswith("~"):
                counts["skipped"] += 1
            elif e in VIDEO | AUDIO:
                media.append(rel)
            elif e in IMAGE:
                stills.append(rel)
            elif e in PROJECT:
                projects.append(rel)
            else:
                counts["documents" if e in DOCS else "other"] += 1
    return media, stills, projects, counts


def still_cameras(folder, stills, cache, keep):
    """Cameras, serial numbers and times found in the still pictures."""
    want = {}
    for rel in stills:
        if os.path.splitext(rel)[1].lower() != ".png":
            try:
                st = os.stat(os.path.join(folder, rel))
            except OSError:
                continue
            want[f"{rel}|{st.st_size}|{st.st_mtime_ns}"] = os.path.join(folder, rel)
    new = [k for k in want if "still" not in cache.get(k, {})]
    tags = exif_batch([want[k] for k in new], "-fast2") or {}
    for k in new:
        t = tags.get(want[k])
        if t is not None:
            when, _ = parse_dt(pick(t, "DateTimeOriginal", "CreateDate"))
            cache[k] = {"still": clean({"make": pick(t, "Make"), "model": pick(t, "Model"), "lens": pick(t, "LensModel"),
                                        "serial": pick(t, "SerialNumber", "InternalSerialNumber", "BodySerialNumber"),
                                        "when": when.isoformat() if when else None})}
    cams = {}
    for k in want:
        if k in cache:
            keep[k] = cache[k]
            t = cache[k]["still"]
            if t:
                key = (t.get("make"), t.get("model"), t.get("serial"), t.get("lens"))
                c = cams.setdefault(key, {"make": key[0], "model": key[1], "serial": key[2], "lens": key[3], "count": 0, "_t": []})
                c["count"] += 1
                c["_t"] += [t["when"]] if t.get("when") else []
    out = []
    for c in cams.values():
        ts = c.pop("_t")
        out.append(clean({**c, "first": min(ts) if ts else None, "last": max(ts) if ts else None}))
    return {"count": len(stills), "cameras": sorted(out, key=lambda c: -c["count"])}


def scan(folder, event, opts):
    folder = os.path.abspath(folder)
    media, stills, projects, counts = list_folder(folder)
    more = [p for p in dict.fromkeys(map(os.path.abspath, opts.more.get(event, []))) if not p.startswith(folder + os.sep)]
    media += more                           # a full path stays what it is when joined to the folder
    cache_file = os.path.join(opts.cache, event.replace("/", "__") + ".headers.json") if opts.cache else None
    try:
        cache = json.load(open(cache_file)) if cache_file else {}
    except (OSError, ValueError):
        cache = {}
    keep, raws, sizes, warnings = {}, {}, {}, []      # keep: what goes back into the cache, for the files as they are now
    for m in media:
        try:
            st = os.stat(os.path.join(folder, m))
        except OSError as e:
            raws[m], sizes[m] = {"error": "cannot be read: " + (e.strerror or str(e))}, 0
            continue
        key, sizes[m] = f"{m}|{st.st_size}|{st.st_mtime_ns}", st.st_size
        raws[m] = cache.get(key) or read_headers(os.path.join(folder, m))
        if not raws[m].get("retry"):
            keep[key] = raws[m]
    todo = [m for m in media if "exif" not in raws[m] and "error" not in raws[m]]
    tags = exif_batch([os.path.join(folder, m) for m in todo])
    if tags is None and todo:
        warnings.append(("exiftool is not installed" if not shutil.which("exiftool") else "exiftool did not finish")
                        + ": camcorder recording times, serial numbers and lenses were not read")
    for m in todo if tags is not None else []:
        raws[m]["exif"] = {k: v for k, v in tags.get(os.path.join(folder, m), {}).items()
                           if not k.startswith(("System:", "ExifTool:")) and k != "SourceFile"}
    files = [describe(m, sizes[m], raws[m], opts.tz) for m in media]
    for f in files[len(files) - len(more):]:
        f["elsewhere"] = True

    recs = [new_rec(g) for g in side_by_side(strands([f for f in files if f["duration"] > 0]))]
    recs += [new_rec([{"files": [f]}]) for f in files if f["duration"] <= 0]
    recs = relate(recs, folder, projects, event, opts.verify)
    devs = find_devices(recs)
    recs.sort(key=lambda r: (r["role"] not in SOURCE, r["_first"]["_t"] or dt.datetime.max, r["_first"]["file"]))
    for i, r in enumerate(recs):
        r["id"] = f"R{i + 1}"
    problems, w2 = check_clocks(devs, event, dt.date.today(), opts.tz)
    for r in recs:
        if r.get("_sound_of"):
            r["clock"] = r["_sound_of"].get("clock")
    tl = make_timeline(recs, devs, opts.slack)
    for x in tl["apart"]:
        d = next(d for d in devs if d["id"] == x["device"])
        w2.append(f"{d['id']} ({d['label']}) recorded {sum(r['duration'] for r in d['_recs']) / 3600:.1f} h, by its clock all of it "
                  f"{abs(x['hours']):g} h {'after' if x['hours'] > 0 else 'before'} the other recorders: its clock may be wrong")

    for r in recs:                          # tidy up for writing
        t0 = r["_first"]["_t"]
        for s in r.get("_tracks") or [{"files": r["files"]}]:
            at = 0.0
            for f in s["files"]:
                f["recording"] = r["id"]
                f["at"] = round(f["start"] - s["files"][0]["start"], 3) if r.get("join") == "timestamps" else round(at, 3)
                at += f["duration"]
        if r["role"] == "derived" and isinstance(r["derived"].get("from"), dict):
            r["derived"]["from"] = r["derived"]["from"]["id"]
        if r.get("_tracks"):
            r["tracks"] = [[f["file"] for f in s["files"]] for s in r["_tracks"]]
        if t0:
            r["start"], r["end"] = iso(t0), iso(t0 + dt.timedelta(seconds=r["duration"]))
        elif r["_first"]["_day"]:
            r["day"] = r["_first"]["_day"].isoformat()
        if r["role"] in SOURCE:
            r.setdefault("clock", "none")
        r["duration"] = round(r["duration"], 3)
        r["files"] = [f["file"] for f in r["files"]]
    for d in devs:
        d["recordings"] = [r["id"] for r in d["_recs"]]
    strip = lambda d: clean({k: v for k, v in d.items() if not k.startswith("_")})
    still = still_cameras(folder, stills, cache, keep) if opts.stills and stills else None
    if cache_file:
        os.makedirs(opts.cache, exist_ok=True)
        with open(cache_file + ".part", "w") as fh:          # keyed by name, size and date, so a changed file is read again
            json.dump(keep, fh)
        os.replace(cache_file + ".part", cache_file)
    return {"version": 1, "tool": "evfolder", "event": event, "folder": folder,
            "scanned": dt.datetime.now().isoformat(timespec="seconds"),
            "helpers": {"ffprobe": True, "exiftool": shutil.which("exiftool") is not None},
            "options": {"slack": opts.slack, "verify": bool(opts.verify), "tz": opts.tz},
            "projects": projects,
            "other_files": {"stills": len(stills), "documents": counts["documents"], "other": counts["other"], "skipped": counts["skipped"]},
            "files": [{**strip(f), "duration": round(f["duration"], 6)} for f in files],
            "recordings": [strip(r) for r in recs],
            "devices": [strip(d) for d in devs],
            "timeline": tl,
            **({"stills": still} if still else {}),
            "clock_problems": problems, "warnings": warnings + w2}


# ---------------------------------------------------------------- printing

def hms(s):
    s = int(round(s))
    return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}"


def table(ev):
    tl, out = ev["timeline"], []
    src = [r for r in ev["recordings"] if r["role"] in SOURCE]
    out.append(f"{ev['event']}   ({ev['folder']})")
    out.append(f"  {len(ev['files'])} video and sound files, {sum(f['size'] for f in ev['files']) / 1e9:.1f} GB; "
               f"{len(src)} recordings of source material: {tl['recorded_hours']['camera']:.1f} h camera, "
               f"{tl['recorded_hours']['sound']:.1f} h sound, {tl['recorded_hours']['screen']:.1f} h screen; "
               + (f"{len(ev['projects'])} editing project{'s' * (len(ev['projects']) != 1)}" if ev["projects"] else "no editing project")
               + (f"; {n} of the files are kept somewhere else" if (n := sum(f.get("elsewhere", False) for f in ev["files"])) else ""))
    out.append(f"  {'id':<5}{'what':<9}{'sure':<8}{'files':<34}{'length':>9}  {'starts (device clock)':<21}{'clock':<12}device, or what it was made from")
    dev = {d["id"]: d for d in ev["devices"]}
    for r in ev["recordings"]:
        fs = r["files"]
        name = fs[0] if len(fs) == 1 else f"{fs[0]} .. {os.path.basename(fs[-1])} ({len(fs)})"
        if len(name) > 33:
            name = "…" + name[-32:]
        when = (r.get("start") or r.get("day") or "").replace("T", " ")
        if r["role"] == "derived":
            frm = r["derived"].get("from")
            tail = r["derived"]["kind"] + (f": {frm if isinstance(frm, str) else ', '.join(os.path.basename(x) for x in frm[:2])}" if frm else "")
        elif r.get("sound_of"):
            tail = f"sound of {os.path.basename(r['sound_of'])}"
        else:
            tail = f"{r['device']} {dev[r['device']]['label']}" if r.get("device") in dev else r["why"][0]
        out.append(f"  {r['id']:<5}{r['role']:<9}{r['confidence']:<8}{name:<34}{hms(r['duration']):>9}  {when:<21}{(r.get('clock') or ''):<12}{tail}")
    if tl.get("start"):
        n = len(tl["unplaced"])
        out.append(f"  timeline: {tl['start'].replace('T', ' ')} to {tl['end'].replace('T', ' ')} ({tl['span_hours']:.1f} h) in "
                   f"{len(tl['blocks'])} block{'s' * (len(tl['blocks']) != 1)}; cameras at once: {tl['cameras_at_once']}"
                   + (f" (possibly {tl['cameras_at_once_possible']})" if tl["cameras_at_once_possible"] != tl["cameras_at_once"] else "")
                   + f"; {n} recording{'s' * (n != 1)} without a usable time"
                   + (f"; also holds recordings dated {', '.join(tl['other_days'])}" if tl.get("other_days") else ""))
    else:
        out.append(f"  timeline: no recording has a usable time; cameras at once: unknown (possibly {tl['cameras_at_once_possible']})")
    for p in ev["clock_problems"]:
        out.append("  clock problem: " + p)
    for w in ev["warnings"]:
        out.append("  warning: " + w)
    for f in ev["files"]:
        if f.get("problems"):
            out.append(f"  {f['file']}: {'; '.join(f['problems'])}")
    return "\n".join(out)


def event_name(folder, root):
    """As event_of() in kdsession.py: the folder below the scanned one."""
    rel = os.path.relpath(os.path.abspath(folder), os.path.abspath(root)).replace(os.sep, "/")
    return os.path.basename(os.path.abspath(folder)) if rel in (".", "") or rel.startswith("..") else rel


def find_events(root, depth):
    """Event folders below root: one that itself holds a recording or a project, or any folder `depth` levels
    down with recordings below it."""
    found = []

    def holds(d):
        try:
            return any(os.path.splitext(f)[1].lower() in VIDEO | AUDIO | PROJECT and not f.startswith(".")
                       for f in os.listdir(d) if os.path.isfile(os.path.join(d, f)))
        except OSError:
            return False

    def below(d):
        return any(os.path.splitext(f)[1].lower() in VIDEO | AUDIO and not f.startswith(".") for _, _, fs in os.walk(d) for f in fs)

    def visit(d, level):
        if level > 0 and (holds(d) or (level >= depth and below(d))):
            found.append(d)
        elif level < depth:
            try:
                subs = sorted(x for x in os.listdir(d) if os.path.isdir(os.path.join(d, x)) and not x.startswith("."))
            except OSError:
                return
            for x in subs:
                visit(os.path.join(d, x), level + 1)
    visit(os.path.abspath(root), 0)
    return found


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folders", nargs="*")
    ap.add_argument("--all", metavar="ROOT")
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--root")
    ap.add_argument("-o", "--output")
    ap.add_argument("--outdir", default=".")
    ap.add_argument("--skip-done", action="store_true")
    ap.add_argument("--skip", metavar="EVENT", action="append", default=[])
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--stills", action="store_true")
    ap.add_argument("--more", metavar="FILE")
    ap.add_argument("--cache", metavar="DIR")
    ap.add_argument("--slack", type=float, default=900)
    ap.add_argument("--tz")
    a = ap.parse_args()
    try:
        a.more = json.load(open(a.more)) if a.more else {}
    except (OSError, ValueError) as e:
        sys.exit(f"evfolder: cannot read {a.more}: {e}")
    if not shutil.which("ffprobe"):
        sys.exit("evfolder: ffprobe (part of ffmpeg) is needed and was not found")
    if bool(a.all) == bool(a.folders):
        sys.exit("evfolder: give event folders, or --all ROOT")
    if a.all:
        if not os.path.isdir(a.all):
            sys.exit(f"evfolder: no such folder: {a.all}")
        folders, root = find_events(a.all, a.depth), a.all
    else:
        folders, root = a.folders, a.root
    if a.output and len(folders) != 1:
        sys.exit("evfolder: -o needs exactly one folder; use --outdir for several")
    rows, rc = [], 0
    for fo in folders:
        if not os.path.isdir(fo):
            print(f"evfolder: no such folder: {fo}", file=sys.stderr)
            rc = 1
            continue
        event = event_name(fo, root or os.path.dirname(os.path.abspath(fo)))
        out = a.output or os.path.join(a.outdir, event.replace("/", "__") + ".json")
        if a.skip_done and os.path.isfile(out):
            print(f"{event}: already described in {out}", flush=True)
            continue
        if event in a.skip:
            print(f"{event}: left out", flush=True)
            continue
        try:
            ev = scan(fo, event, a)
        except Exception:                   # one odd folder must not stop the rest
            import traceback
            print(f"evfolder: {event}: failed\n{traceback.format_exc()}", file=sys.stderr, flush=True)
            rc = 1
            continue
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        with open(out + ".part", "w") as f:
            json.dump(ev, f, indent=1)
        os.replace(out + ".part", out)
        print(table(ev))
        print(f"  wrote {out}\n", flush=True)
        rows.append(ev)
    if len(rows) > 1:
        print(f"{'event':<34}{'recordings':>11}{'cameras at once':>17}{'camera h':>10}{'sound h':>9}{'projects':>10}  clock problems")
        for ev in rows:
            tl = ev["timeline"]
            n = sum(r["role"] in SOURCE for r in ev["recordings"])
            c = f"{tl['cameras_at_once']}" + (f"-{tl['cameras_at_once_possible']}" if tl["cameras_at_once_possible"] != tl["cameras_at_once"] else "")
            print(f"{ev['event']:<34}{n:>11}{c:>17}{tl['recorded_hours']['camera']:>10.1f}{tl['recorded_hours']['sound']:>9.1f}"
                  f"{len(ev['projects']):>10}  {len(ev['clock_problems']) or ''}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
