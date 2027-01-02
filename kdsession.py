#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""kdsession - inventory old Kdenlive projects and recover their manual camera alignment.

  kdsession.py DIR_OR_FILE [...] [--media DIR ...] [-o sessions.json]

Read-only: projects and media are never changed. For each project it lists the
source files, where they are now, and how any two recordings used at the same
time were lined up, as   t_ref = t_cam + offset   (seconds, same sign as evsync).

--media DIR   also look here for sources that have moved. A file counts as found
              only if its size and Kdenlive hash match what the project recorded,
              whatever it is called now. Clips with nothing recorded are matched
              by name and reported as "same name only".
Needs only Python 3.
"""
import argparse, hashlib, json, os, re, sys
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict

IMAGE = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".cr2", ".cr3", ".nef", ".arw", ".dng", ".bmp", ".webp"}
AUDIO = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac", ".mka", ".opus", ".wma"}
VIDEO = {".mp4", ".mov", ".mkv", ".avi", ".mts", ".m2ts", ".mpg", ".mpeg", ".mxf", ".dv", ".webm",
         ".wmv", ".ts", ".vob", ".mod", ".tod", ".m4v", ".3gp", ".ogv", ".flv", ".m2t"}

MIN_OVERLAP = 5.0      # seconds two recordings must run together to count as aligned
DRIVE = re.compile(r"^[A-Za-z]:[\\/]")          # a Windows path: absolute, wherever we run
STATES = ("present", "moved", "changed", "unreadable", "same name only", "missing")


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
    if DRIVE.match(res):
        return os.path.normpath(res.replace("\\", "/")), speed
    return os.path.normpath(res if os.path.isabs(res) else os.path.join(root, res)), speed


def kind(path):
    e = os.path.splitext(path)[1].lower()
    return "still" if e in IMAGE else "audio" if e in AUDIO else "video"


def at_once(segs, k):
    """Most recordings of one kind running at the same moment on a timeline."""
    best = 0
    for lst in segs.values():
        live = Counter()
        # ends sort before starts, so clips that only touch are not counted together
        for _, d, f in sorted((t, d, f) for s, e, _, f in lst if kind(f) == k for t, d in ((s, 1), (e, -1))):
            live[f] += d
            if not live[f]:
                del live[f]
            best = max(best, len(live))
    return best


def read(path):
    tree = ET.parse(path).getroot()
    mlt = tree if tree.tag == "mlt" else tree.find(".//mlt")
    if mlt is None:
        raise ValueError("no MLT data")
    here = os.path.dirname(os.path.abspath(path))
    root = mlt.get("root") or here
    if not os.path.isdir(root):                     # project folder was moved; backups sit one level down
        root = os.path.dirname(here) if os.path.basename(here) == ".backup" else here
    prof = mlt.find("profile")
    fps = 25.0
    if prof is not None:
        fps = float(prof.get("frame_rate_num", 25)) / float(prof.get("frame_rate_den", 1))

    src, ident = {}, {}
    for el in [*mlt.iter("producer"), *mlt.iter("chain")]:
        pr = props(el)
        s = source_of(pr, root)
        if s:
            src[el.get("id")] = s
            if pr.get("kdenlive:file_size", "").isdigit():     # what Kdenlive saw when the clip was added
                ident[s[0]] = (int(pr["kdenlive:file_size"]), pr.get("kdenlive:file_hash") or None)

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

    used = {s[3] for lst in segs.values() for s in lst}
    sources = []
    for f in sorted({s[0] for s in src.values()}):
        s = {"file": f, "kind": kind(f), "on_timeline": f in used}
        if f in ident:
            s["size"], s["hash"] = ident[f]
        sources.append(s)
    ver = next((p.text for p in mlt.iter("property")
                if p.get("name") == "kdenlive:docproperties.kdenliveversion"), None)
    return {"project": os.path.abspath(path), "fps": round(fps, 4), "kdenlive": ver,
            "backup": "/.backup/" in os.path.abspath(path) or bool(re.search(r"_backup\d+\.kdenlive$", path)),
            "at_once": {"video": at_once(segs, "video"), "audio": at_once(segs, "audio")},
            "sources": sources, "alignment": pairs, "speed_changed": sorted(speeded)}


def event_of(project, root):
    """The folder an event's projects live in, below the scanned one: <organization>[/<sub org>]/<event date>.
    Kdenlive's own backup folders are not part of it."""
    parts = []
    for x in os.path.relpath(os.path.dirname(os.path.abspath(project)), os.path.abspath(root)).split(os.sep):
        if x.startswith(".") or x.lower() == "kdenlive":
            break
        parts.append(x)
    return "/".join(parts) or os.path.basename(os.path.abspath(root))


def khash(path, memo={}):
    """Kdenlive's clip hash: MD5 of the file, or of its first and last megabyte when over 2 MB."""
    if path not in memo:
        try:
            n = os.path.getsize(path)
            with open(path, "rb") as f:
                if n > 2000000:
                    d = f.read(1000000)
                    f.seek(n - 1000000)
                    d += f.read()
                else:
                    d = f.read()
            memo[path] = hashlib.md5(d).hexdigest()
        except OSError:
            memo[path] = None
    return memo[path]


def locate(s, byname, bysize):
    """Where is this source now? Sets exists (at the recorded path), state (one of STATES),
    and now (the file with the recorded size and hash) or candidates (same name, unchecked)."""
    f, size, h = s["file"], s.get("size"), s.get("hash")
    s["exists"] = os.path.isfile(f)
    if size is None:                                # nothing recorded to check against
        if s["exists"]:
            s["state"] = "present"
        elif byname.get(os.path.basename(f)):
            s["state"], s["candidates"] = "same name only", byname[os.path.basename(f)]
        else:
            s["state"] = "missing"
        return
    if s["exists"] and os.path.getsize(f) == size:
        if not h or khash(f) == h:
            s["state"], s["now"] = "present", f
            return
        if khash(f) is None:                        # there and the right size, but we may not open it
            s["state"] = "unreadable"
            return
    hits = sorted(p for p in bysize.get(size, []) if not h or khash(p) == h)
    if hits:
        # several copies: take the one whose folders look most like the recorded ones
        s["state"], s["now"] = "moved", max(hits, key=lambda p: len(os.path.commonprefix([p[::-1], f[::-1]])))
        if len(hits) > 1:
            s["copies"] = hits
    else:
        s["state"] = "changed" if s["exists"] else "missing"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--media", action="append", default=[])
    ap.add_argument("-o", "--output", default="sessions.json")
    a = ap.parse_args()

    found = {}                                      # project -> the folder it was found under
    for p in a.paths:
        if os.path.isfile(p):
            found.setdefault(p, os.path.dirname(os.path.abspath(p)))
        elif os.path.isdir(p):
            for d, dirs, fs in os.walk(p):
                dirs[:] = [x for x in dirs if x.lower() != "k3d"]      # this project's own results
                for f in fs:
                    if f.endswith(".kdenlive"):
                        found.setdefault(os.path.join(d, f), p)
        else:
            sys.exit(f"kdsession: no such path: {p}")
    byname, bysize = defaultdict(list), defaultdict(list)
    for m in a.media:
        for d, dirs, fs in os.walk(m):
            dirs[:] = [x for x in dirs if x.lower() != "k3d"]
            for f in fs:
                p = os.path.join(d, f)
                byname[f].append(p)
                try:
                    bysize[os.path.getsize(p)].append(p)
                except OSError:
                    pass

    out, failed = [], 0
    for p in sorted(found):
        try:
            s = read(p)
        except (ET.ParseError, ValueError, OSError) as e:
            print(f"\n{p}\n  cannot read: {e}")
            failed += 1
            continue
        s["event"] = event_of(p, found[p])
        for f in s["sources"]:
            locate(f, byname, bysize)
        out.append(s)
        n = lambda k: sum(x["kind"] == k for x in s["sources"])
        c = Counter(x["state"] for x in s["sources"])
        print(f"\n{p}\n  {n('video')} video, {n('audio')} audio, {n('still')} stills; "
              + ", ".join(f"{c[k]} {k}" for k in STATES if c[k] or k in ("present", "missing")))
        for q in s["alignment"][:6]:
            print(f"  {os.path.basename(q['cam'])} -> {os.path.basename(q['ref'])}: {q['offset']:+.3f} s "
                  f"({q['overlap_s']:.0f} s together, {q['agreement']:.0%} consistent)")
    # footage used by several projects: the same file even where projects recorded different paths
    key = lambda f: (f["size"], f["hash"]) if f.get("hash") else f.get("now") or f["file"]
    where, name = defaultdict(set), {}
    for s in out:
        for f in s["sources"]:
            where[key(f)].add(s["project"])
            name[key(f)] = f.get("now") or name.get(key(f)) or f["file"]
    shared = {name[k]: sorted(v) for k, v in where.items() if len(v) > 1}

    # one line per event: what was recorded, and how much of it is still here
    events = []
    for e in sorted({s["event"] for s in out}):
        ps = [s for s in out if s["event"] == e]
        alias = {f["file"]: key(f) for s in ps for f in s["sources"] if f.get("hash")}
        files = {}
        for s in ps:
            for f in s["sources"]:
                k = alias.get(f["file"], key(f))
                if k not in files or f["state"] in ("present", "moved"):
                    files[k] = f
        got = lambda still: [sum(f["state"] in ("present", "moved") for f in files.values() if (f["kind"] == "still") == still),
                             sum((f["kind"] == "still") == still for f in files.values())]
        events.append({"event": e, "projects": [s["project"] for s in ps if not s["backup"]],
                       "backups": sum(s["backup"] for s in ps),
                       "video_at_once": max(s["at_once"]["video"] for s in ps),
                       "audio_at_once": max(s["at_once"]["audio"] for s in ps),
                       "recordings_found": got(False), "stills_found": got(True)})
    print(f"\n{'event':<30}{'projects':>9}{'video':>7}{'audio':>7}{'recordings':>12}{'stills':>9}")
    for v in events:
        n = str(len(v["projects"])) + (f"+{v['backups']}" if v["backups"] else "")
        print(f"{v['event']:<30}{n:>9}{v['video_at_once']:>7}{v['audio_at_once']:>7}"
              f"{'{}/{}'.format(*v['recordings_found']):>12}{'{}/{}'.format(*v['stills_found']):>9}")
    print("projects: +backups. video, audio: most running at once. recordings, stills: found/used.")

    with open(a.output, "w") as f:
        json.dump({"version": 2, "model": "t_ref = t_cam + offset", "events": events, "projects": out,
                   "shared_sources": shared}, f, indent=2)
    multi = sum(bool(s["alignment"]) for s in out)
    print(f"\n{len(out)} projects read, {failed} unreadable, {multi} with aligned recordings, "
          f"{len(shared)} files shared between projects\nwrote {a.output}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
