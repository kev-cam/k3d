#!/usr/bin/env python3
"""kdsession - inventory old Kdenlive projects and recover their manual camera alignment.

  kdsession.py DIR_OR_FILE [...] [--media DIR ...] [-o sessions.json]

Read-only: projects and media are never changed. For each project it lists the
source files, whether they still exist, and how any two recordings used at the
same time were lined up, as   t_ref = t_cam + offset   (seconds, same sign as evsync).

--media DIR   also look here, by file name, for sources that have moved.
Needs only Python 3.
"""
import argparse, json, os, re, sys
import xml.etree.ElementTree as ET
from collections import defaultdict

IMAGE = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".cr2", ".cr3", ".nef", ".arw", ".dng", ".bmp", ".webp"}
AUDIO = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac", ".mka", ".opus", ".wma"}
VIDEO = {".mp4", ".mov", ".mkv", ".avi", ".mts", ".m2ts", ".mpg", ".mpeg", ".mxf", ".dv", ".webm",
         ".wmv", ".ts", ".vob", ".mod", ".tod", ".m4v", ".3gp", ".ogv", ".flv", ".m2t"}

MIN_OVERLAP = 5.0      # seconds two recordings must run together to count as aligned


def props(el):
    return {p.get("name"): (p.text or "") for p in el.findall("property")}


def secs(v, fps):
    """MLT times are frame numbers or [hh:]mm:ss.mmm clock values."""
    if v is None or v == "":
        return None
    if ":" not in v:
        return float(v.replace(",", ".")) / fps
    if v.count(":") == 3 or ";" in v:              # hh:mm:ss:ff
        h, m, s, f = re.split("[:;]", v)
        return int(h) * 3600 + int(m) * 60 + int(s) + int(f) / fps
    t = 0.0
    for part in v.replace(",", ".").split(":"):
        t = t * 60 + float(part)
    return t


def source_of(p, root):
    """(path, speed) of the original media behind a producer, or None."""
    speed = 1.0
    res = p.get("kdenlive:originalurl") or ""
    raw = p.get("resource", "")
    if p.get("mlt_service") == "timewarp" or re.match(r"^-?\d+([.,]\d+)?:", raw):
        m = re.match(r"^(-?\d+(?:[.,]\d+)?):(.*)$", raw)
        if m:
            speed, raw = float(m[1].replace(",", ".")), m[2]
        if p.get("warp_speed"):
            speed = float(p["warp_speed"].replace(",", "."))
        raw = p.get("warp_resource") or raw
    if p.get("mlt_service") == "framebuffer" and "?" in raw:      # speed effect, old versions
        raw, sp = raw.split("?", 1)
        try:
            speed = float(sp.split("&")[0].split("=")[-1])
        except ValueError:
            speed = 0.0
    if not res or res == "-":
        res = raw
    if os.path.splitext(res)[1].lower() not in IMAGE | AUDIO | VIDEO:
        return None
    return os.path.normpath(res if os.path.isabs(res) else os.path.join(root, res)), speed


def kind(path):
    e = os.path.splitext(path)[1].lower()
    return "still" if e in IMAGE else "audio" if e in AUDIO else "video"


def read(path):
    tree = ET.parse(path).getroot()
    mlt = tree if tree.tag == "mlt" else tree.find(".//mlt")
    if mlt is None:
        raise ValueError("no MLT data")
    here = os.path.dirname(os.path.abspath(path))
    root = mlt.get("root") or here
    if not os.path.isdir(root):                     # project folder was moved
        root = here
    prof = mlt.find("profile")
    fps = 25.0
    if prof is not None:
        fps = float(prof.get("frame_rate_num", 25)) / float(prof.get("frame_rate_den", 1))

    src = {}
    for el in [*mlt.iter("producer"), *mlt.iter("chain")]:
        s = source_of(props(el), root)
        if s:
            src[el.get("id")] = s

    # which timeline (sequence) does each playlist belong to?
    playlists = {p.get("id"): p for p in mlt.iter("playlist")}
    parent, seq = {}, set()
    for t in mlt.iter("tractor"):
        if "kdenlive:uuid" in props(t):
            seq.add(t.get("id"))
        for tr in t.iter("track"):
            parent.setdefault(tr.get("producer"), t.get("id"))

    def timeline(i):
        seen = set()
        while i in parent and i not in seen:
            seen.add(i)
            i = parent[i]
            if i in seq:
                break
        return i

    segs = defaultdict(list)          # timeline -> [(start, end, shift, file)]
    speeded = set()
    for pid, pl in playlists.items():
        if pid in ("main_bin", "main bin") or pid not in parent:
            continue
        pos = 0.0
        for el in pl:
            if el.tag == "blank":
                pos += secs(el.get("length"), fps)
            elif el.tag == "entry":
                i, o = secs(el.get("in"), fps) or 0.0, secs(el.get("out"), fps)
                if o is None:
                    raise ValueError("clip without an out point")
                n = o - i + 1 / fps               # out is inclusive
                s = src.get(el.get("producer"))
                if s and kind(s[0]) != "still":
                    if abs(s[1] - 1) > 1e-6:
                        speeded.add(s[0])
                    else:
                        segs[timeline(pid)].append((pos, pos + n, pos - i, s[0]))
                pos += n

    # overlapping use of two recordings gives their relative offset
    votes = defaultdict(lambda: defaultdict(float))
    for lst in segs.values():
        lst = sorted(set(lst))
        for a in range(len(lst)):
            for b in range(a + 1, len(lst)):
                if lst[b][0] >= lst[a][1]:
                    break
                A, B = lst[a], lst[b]
                if A[3] == B[3]:
                    continue
                if A[3] > B[3]:
                    A, B = B, A
                votes[A[3], B[3]][round((B[2] - A[2]) * fps)] += min(A[1], B[1]) - max(A[0], B[0])

    pairs = []
    for (r, c), v in votes.items():
        total = sum(v.values())
        if total < MIN_OVERLAP:                   # just a dissolve between clips
            continue
        # neighbouring frame counts are the same alignment, nudged
        k = max(v, key=lambda x: sum(v.get(x + d, 0) for d in (-1, 0, 1)) + 1e-3 * v[x])
        near = sum(v.get(k + d, 0) for d in (-1, 0, 1))
        pairs.append({"ref": r, "cam": c, "offset": round(k / fps, 4),
                      "overlap_s": round(total, 2), "agreement": round(near / total, 3)})
    pairs.sort(key=lambda p: -p["overlap_s"])

    files = sorted({s[0] for s in src.values()})
    used = {s[3] for lst in segs.values() for s in lst}
    ver = next((p.text for p in mlt.iter("property")
                if p.get("name") == "kdenlive:docproperties.kdenliveversion"), None)
    return {"project": os.path.abspath(path), "fps": round(fps, 4), "kdenlive": ver,
            "sources": [{"file": f, "kind": kind(f), "on_timeline": f in used} for f in files],
            "alignment": pairs, "speed_changed": sorted(speeded)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--media", action="append", default=[])
    ap.add_argument("-o", "--output", default="sessions.json")
    a = ap.parse_args()

    found = []
    for p in a.paths:
        if os.path.isfile(p):
            found.append(p)
        elif os.path.isdir(p):
            for d, _, fs in os.walk(p):
                found += [os.path.join(d, f) for f in fs if f.endswith(".kdenlive")]
        else:
            sys.exit(f"kdsession: no such path: {p}")
    index = defaultdict(list)
    for m in a.media:
        for d, _, fs in os.walk(m):
            for f in fs:
                index[f].append(os.path.join(d, f))

    out, failed = [], 0
    for p in sorted(set(found)):
        try:
            s = read(p)
        except (ET.ParseError, ValueError, OSError) as e:
            print(f"\n{p}\n  cannot read: {e}")
            failed += 1
            continue
        for f in s["sources"]:
            f["exists"] = os.path.isfile(f["file"])
            if not f["exists"] and index.get(os.path.basename(f["file"])):
                f["candidates"] = index[os.path.basename(f["file"])]
        out.append(s)
        n = lambda k: sum(x["kind"] == k for x in s["sources"])
        gone = [x for x in s["sources"] if not x["exists"]]
        moved = sum("candidates" in x for x in gone)
        print(f"\n{p}\n  {n('video')} video, {n('audio')} audio, {n('still')} stills; "
              f"{len(s['sources']) - len(gone)} present, {moved} moved, {len(gone) - moved} missing")
        for q in s["alignment"][:6]:
            print(f"  {os.path.basename(q['cam'])} -> {os.path.basename(q['ref'])}: {q['offset']:+.3f} s "
                  f"({q['overlap_s']:.0f} s together, {q['agreement']:.0%} consistent)")
    # footage used by several projects
    where = defaultdict(set)
    for s in out:
        for f in s["sources"]:
            where[f["file"]].add(s["project"])
    shared = {f: sorted(v) for f, v in where.items() if len(v) > 1}
    with open(a.output, "w") as f:
        json.dump({"version": 1, "model": "t_ref = t_cam + offset", "projects": out, "shared_sources": shared}, f, indent=2)
    multi = sum(bool(s["alignment"]) for s in out)
    print(f"\n{len(out)} projects read, {failed} unreadable, {multi} with aligned recordings, "
          f"{len(shared)} files shared between projects\nwrote {a.output}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
