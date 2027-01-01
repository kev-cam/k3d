#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""evslides - work out which slide is showing at each moment of a talk.

  evslides.py track VIDEO [VIDEO ...] --deck DIR -o REC.json        a camera that sees the display
  evslides.py track VIDEO [VIDEO ...] --save-deck DIR -o REC.json   the same with no deck: one is made
  evslides.py track SCREEN --screen [--deck DIR | --save-deck DIR] -o REC.json
                                                                    a screen recording of the slides
  evslides.py event REC.json [REC.json ...] [--sync EVENT.json] [--sheet SHEET.jpg] -o SLIDES.json
                                                                    join the recordings of one event
  evslides.py sheet REC.json -o SHEET.jpg      each page beside the view it was matched to

"track" takes the files of ONE recording (a camera splits a long recording into several files;
give them all). The deck is a folder of page images, in page order by name. It writes:

  timeline   page, start, end, confidence. A page can come back later. "kind" is "deck" (a page
             of the deck), "captured" (on the display but not in the deck: the sharpest
             straightened view is saved with --save-deck), "blank" (the display is dark, or
             the slide is empty), "brief" (something seen too shortly to say what it was, such as
             half a fade, or pages flipped past that are not in the deck) or "unseen" (display
             not in the picture). A change is timed to the frame: every frame (every field of
             interlaced video) around it is compared with the page before and the page after,
             and the time given is where the picture is half way from one to the other.
             "doubtful": nothing confirms that what was followed is the display (a camera that
             turned away can settle on a table or a poster).
  corners    the four corners of the display's picture area in the video, at each sampled time:
             top-left, top-right, bottom-right, bottom-left, in pixels of the recording
             (x right, y down, the centre of the first pixel is 0,0). They come from matching
             the page itself, so they are right even where the display runs out of the picture
             or someone stands in front of it.

Times are the files' own timestamps ("own"), and also event time when --sync names the file
written by "evsync.py scan" (t_event = rate * t_own + offset).

With a deck, a page that is flipped past between two samples is found too, if it was up for a
tenth of a second. People in front: give their masks with --people (see evpeople.py); then a
presenter who walks about is not taken for a new slide, and the saved pictures of slides that are
not in the deck are put together from moments when each part was free ("covered" in the timeline is
the share that never was).

A slide that is not in the deck is told from the deck's pages by its arrangement. One that has the
arrangement of a page and only other words can be reported as that page; its confidence is then
low (under about 0.8).

"event" puts the recordings on event time, joins them into one timeline and compares the change
times seen by each pair of recordings. Those differences are a check of the audio sync that does
not use sound: "compare" gives a - b, so a negative figure means that recording a shows the changes
earlier on event time than b. Each entry says which other recordings saw the change to it
("change_seen_by": true, false, or null where they had no view of the display). Doubtful stretches
are given as "unseen" in the joined timeline. Where the main recording shows nothing of the deck, or a
poor match, and another one clearly shows a page of it all that time, that page is taken. Use --until for a recording that never shows the
display again after some time. A recording with no clock in the sync file (a screen recording
without sound) is placed by its slide changes.

With no deck, the display is found as a bright four-sided shape, and changes are found by
comparing each view with the one before. A change that stays inside a region touching the bottom
or side of the display is taken to be a person, not a new slide. If the display runs out of the
picture, only the part that can be seen is followed and saved ("whole": false in the timeline),
and the corners given are those of that part (marked "c" and "t" in the corners' "how"). So with
several cameras and no deck: run the camera that sees the whole display first, then give the
slides it saved to the others as their deck.

Needs ffmpeg/ffprobe, numpy and OpenCV (cv2). CPU only.
"""
import argparse, json, multiprocessing, os, pickle, queue, re, subprocess, sys, threading
from concurrent.futures import ThreadPoolExecutor

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")      # the sums here are small: more threads only wait for each other
import numpy as np

try:
    import cv2
except ImportError:                                   # reported when a command needs it
    cv2 = None

THREADS = max(1, min(8, int(os.environ.get("OMP_NUM_THREADS", "4"))))
DECODE = THREADS     # threads for one run of the decoder
CW = 384            # width of the straightened view that pages are compared in
BLK = 12            # it is compared in blocks of this many pixels
EPS = 3.0           # block detail below this counts as blank
KAPPA = 0.44        # cost per block of detail for "not a page of the deck" (pages that are right: under 0.4, others: over 0.48)
KAPPA_BLIP = 0.6    # the same for up to BLIP seconds just before or after a page that is still the best match
BLIP = 6.0
C0 = 10.0
W_PLAIN = 0.3       # weight of a block that is plain in the page and in the view
OCC = 0.15          # cost of a block that something dark and plain stands in front of
Q_GOOD = 0.6        # share of the detail that must agree to accept a page without more checks
Q_FEAT = 0.5        # ... and to accept a new place for the display found by matching points
MIN_INL = 12        # matched points needed to place a page
T_NEXT, T_PREV, T_JUMP, T_OTHER = 4.0, 6.0, 10.0, 14.0   # cost of changing page, in blocks
GAP = 8.0           # display out of sight for longer than this is reported as "unseen"
FULL_EVERY = 2.0    # while lost, search the whole deck this often (seconds)
CHECK_EVERY = 2.0   # while a page is recognised in place, measure the display this often (seconds)
SEEN_MIN = 0.06     # less of the display than this in the picture: it counts as out of sight
LOOK_WIDE = 4       # a page recognised in place but not by its points this often running: search the whole picture
DEBUG = bool(os.environ.get("EVSLIDES_DEBUG"))


def die(msg):
    sys.exit("evslides: " + msg)


def need_cv():
    if cv2 is None:
        die("needs OpenCV (import cv2 failed); run with a Python that has it")
    cv2.setNumThreads(THREADS)


# ---------------------------------------------------------------- video in

def probe(path):
    if not os.path.isfile(path):
        die(f"no such file: {path}")
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                        "format=duration,start_time:stream=width,height,avg_frame_rate,r_frame_rate,"
                        "field_order,start_time,sample_aspect_ratio", "-of", "json", path],
                       capture_output=True, text=True)
    j = json.loads(r.stdout or "{}")
    if not j.get("streams"):
        die(f"no video in {path}")
    s, f = j["streams"][0], j.get("format", {})

    def num(d, k):
        try:
            return float(d[k])
        except (KeyError, TypeError, ValueError):
            return None

    def frac(v):
        try:
            a, b = v.split("/")
            return float(a) / float(b) if float(b) else None
        except (AttributeError, ValueError):
            return None
    sar = frac((s.get("sample_aspect_ratio") or "1:1").replace(":", "/")) or 1.0
    start = num(f, "start_time") or 0.0
    vs = num(s, "start_time")
    return {"file": os.path.abspath(path), "width": int(s["width"]), "height": int(s["height"]),
            "dar": s["width"] * sar / s["height"],
            "fps": frac(s.get("avg_frame_rate")) or frac(s.get("r_frame_rate")) or 30.0,
            "interlaced": s.get("field_order") in ("tt", "bb", "tb", "bt"),
            "start": start, "video_start": start if vs is None else vs,
            "duration": num(f, "duration") or 0.0}


def read_frames(info, t0, t1, aw, ah, every=0.0, fields=False, full=False):
    """Yield (timestamp, picture) for the frames of one file with t0 <= timestamp <= t1, in the
    file's own timestamps. Grey aw x ah pictures; with full, colour at the file's own size.
    every keeps frames at least that many seconds apart. fields gives each field of interlaced
    video as a picture. If the decoder stops before the end of the file, it is started again
    from where it stopped."""
    end = info["video_start"] + info["duration"] if info["duration"] > 0 else None
    last, tries = None, 0
    while True:
        st = {}
        for t, g in read_once(info, t0, t1, aw, ah, every, fields, full, st):
            last = t
            yield t, g
        at = last if last is not None else (t0 if t0 is not None else info["video_start"])
        if not st.get("ended") or end is None or at > end - 1.5 or (t1 is not None and at > t1 - 1.5) or tries >= 5:
            return
        tries += 1
        print(f"evslides: the decoder stopped at {at:.2f} s in {os.path.basename(info['file'])}, which runs to {end:.2f} s "
              f"(exit code {st.get('code')}); reading on from there" + "".join("\n    " + x for x in st.get("said", [])),
              file=sys.stderr, flush=True)
        t0 = at + max(every, 1e-3) if last is not None else at


def read_once(info, t0, t1, aw, ah, every, fields, full, st):
    """One run of the decoder for read_frames. st["ended"] is set when the decoder stopped by
    itself (end of file, or it died), with its exit code and last words."""
    vf = []
    if info["interlaced"]:
        vf.append("yadif=0" if full else "separatefields" if fields else "field=top")
    sel = []
    if t0 is not None:
        sel.append(f"gte(t,{t0:.4f})")
    if every > 0:
        sel.append(f"(isnan(prev_selected_t)+gte(t-prev_selected_t,{every:.4f}))")
    if sel:
        vf.append("select='" + "*".join(sel) + "'")
    if not full:
        vf.append(f"scale={aw}:{ah}:flags=area")
    vf.append("showinfo")
    w, h, ch, fmt = (info["width"], info["height"], 3, "bgr24") if full else (aw, ah, 1, "gray")
    cmd = ["ffmpeg", "-hide_banner", "-nostats", "-nostdin", "-loglevel", "info",
           "-threads", str(DECODE), "-copyts"]
    rel = 0.0 if t0 is None else t0 - info["start"] - 1.2       # the seek can land a keyframe late
    if rel > 3:         # near the start it reads from the start instead
        # igndts: after some seeks into camera streams ffmpeg stamps frames from their decoding times, 83 ms late
        cmd += ["-fflags", "+igndts", "-ss", f"{rel:.3f}"]
    cmd += ["-i", info["file"], "-map", "0:v:0", "-an", "-sn", "-vf", ",".join(vf),
            "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", fmt, "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    q = queue.Queue()
    said = []

    def stamps():
        for line in p.stderr:
            if b"showinfo" in line:
                m = re.search(rb"pts_time:\s*(-?[0-9.]+)", line)
                if m:
                    q.put(float(m.group(1)))
            elif line.strip():
                said.append(line.decode("utf-8", "replace").rstrip()[:200])
                del said[:-3]
        q.put(None)
    threading.Thread(target=stamps, daemon=True).start()
    n = w * h * ch
    ended = False
    try:
        while True:
            b = p.stdout.read(n)
            if len(b) < n:
                ended = True
                break
            t = q.get(timeout=120)
            if t is None:
                ended = True
                break
            if t1 is not None and t > t1:
                break
            if t0 is not None and t < t0:
                continue
            a = np.frombuffer(b, np.uint8)
            yield t, (a.reshape(h, w, 3) if full else a.reshape(h, w))
    finally:
        if ended:
            try:
                st["code"] = p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                st["code"] = None
            st["ended"], st["said"] = True, list(said)
        p.kill()
        p.stdout.close()
        p.wait()


def grab(infos, t):
    """The full-size colour frame at own time t (the first frame not before it)."""
    for info in infos:
        if info["video_start"] - 0.1 <= t <= info["video_start"] + info["duration"] + 0.1 or len(infos) == 1:
            for _, im in read_frames(info, t - 0.4 / info["fps"], t + 2.0, 0, 0, full=True):
                return im.copy()
    return None


# ---------------------------------------------------------------- geometry

class Geo:
    """The straightened view: cw x ch pixels, in blocks."""
    def __init__(self, aspect):
        self.aspect = aspect
        self.cw = CW
        self.ch = max(BLK, int(round(CW / aspect / BLK)) * BLK)
        self.nbx, self.nby = self.cw // BLK, self.ch // BLK
        self.nb = self.nbx * self.nby


def rect(w, h):
    return np.array([[-.5, -.5], [w - .5, -.5], [w - .5, h - .5], [-.5, h - .5]], np.float64)


def quad_of(H, geo):
    """Corners of the picture area in the frame: top-left, top-right, bottom-right, bottom-left."""
    return cv2.perspectiveTransform(rect(geo.cw, geo.ch)[None], H)[0]


def h_of(quad, w, h):
    """Map from a w x h straightened view to the frame, given the four corners in the frame."""
    return cv2.getPerspectiveTransform(rect(w, h).astype(np.float32),
                                       np.asarray(quad, np.float32)).astype(np.float64)


def sane(q, aw, ah):
    v = np.roll(q, -1, 0) - q
    n = np.roll(v, -1, 0)
    if not (v[:, 0] * n[:, 1] - v[:, 1] * n[:, 0] > 0).all():           # convex, right way round
        return False
    area = 0.5 * abs(np.dot(q[:, 0], np.roll(q[:, 1], -1)) - np.dot(q[:, 1], np.roll(q[:, 0], -1)))
    side = np.linalg.norm(v, axis=1)
    if area < 0.004 * aw * ah or area > 8 * aw * ah or side.min() < 12:
        return False
    return max(side[0] / side[2], side[2] / side[0], side[1] / side[3], side[3] / side[1]) < 3


def quad_dist(a, b):
    return float(np.linalg.norm(a - b, axis=1).max())


def like_shape(a, b):
    """The best move, turn and zoom that takes four-sided shape a to b: (zoom and turn as one
    complex number, how far the worst corner is then still off)."""
    za, zb = a[:, 0] + 1j * a[:, 1], b[:, 0] + 1j * b[:, 1]
    za, zb = za - za.mean(), zb - zb.mean()
    k = (np.conj(za) * zb).sum() / (np.abs(za) ** 2).sum()
    return k, float(np.abs(zb - k * za).max())


def cross_at(l1, l2):
    (x1, y1), (x2, y2) = l1
    (x3, y3), (x4, y4) = l2
    d = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(d) < 1e-9:
        return None
    a, b = x1 * y2 - y1 * x2, x3 * y4 - y3 * x4
    return np.array([(a * (x3 - x4) - (x1 - x2) * b) / d, (a * (y3 - y4) - (y1 - y2) * b) / d])


def in_order(c):
    """Four corners as top-left, top-right, bottom-right, bottom-left."""
    c = np.asarray(c, np.float64)
    m = c.mean(0)
    c = c[np.argsort(np.arctan2(c[:, 1] - m[1], c[:, 0] - m[0]))]       # clockwise on screen
    return np.roll(c, -int(np.argmin(c.sum(1))), 0)


def four_sides(hull, w, h):
    """A four-sided shape from the outline of a bright area: its four longest edges, extended."""
    hull = hull.astype(np.float32)
    per = cv2.arcLength(hull, True)
    ap = cv2.approxPolyDP(hull, 0.008 * per, True)[:, 0, :].astype(np.float64)
    n = len(ap)
    if n < 4:
        return None
    cand, cut = [], False
    for i in range(n):
        a, b = ap[i], ap[(i + 1) % n]
        L = float(np.linalg.norm(b - a))
        if on_edge(a, b, w, h) and L > 0.08 * per:
            cut = True                                    # the display runs out of the picture
        cand.append((L, i))
    keep = sorted(sorted(cand, reverse=True)[:4], key=lambda e: e[1])
    lines = [(ap[i], ap[(i + 1) % n]) for _, i in keep]
    c = [cross_at(lines[k - 1], lines[k]) for k in range(4)]
    if any(x is None for x in c) or not near_picture(np.array(c), w, h):
        return None
    return in_order(c), cut


def near_picture(q, w, h):
    return bool(np.isfinite(q).all() and (np.abs(q) < 4 * max(w, h)).all())


def on_edge(a, b, w, h):
    return (a[0] < 3 and b[0] < 3) or (a[0] > w - 4 and b[0] > w - 4) or \
           (a[1] < 3 and b[1] < 3) or (a[1] > h - 4 and b[1] > h - 4)


def refine_quad(img, q):
    """Move each side of q onto the nearest dark-to-bright edge of img (float32), to a fraction
    of a pixel. A side along the edge of the picture stays. Returns (corners, share of the
    weakest side that has such an edge) or None."""
    reach, sup = 5.0, []
    h, w = img.shape
    for _ in range(2):
        cen, lines, sup = q.mean(0), [], []
        for i in range(4):
            p0, p1 = q[i], q[(i + 1) % 4]
            L = float(np.linalg.norm(p1 - p0))
            if L < 20:
                return None
            if on_edge(p0, p1, w, h):
                lines.append((p0, p1))
                continue
            u = (p1 - p0) / L
            nrm = np.array([-u[1], u[0]])
            if np.dot(cen - p0, nrm) < 0:
                nrm = -nrm                                 # pointing into the display
            ts = np.arange(0.06 * L, 0.94 * L, 2.0)
            offs = np.arange(-reach, reach + 0.01, 0.5)
            P = p0[None, None, :] + ts[:, None, None] * u + offs[None, :, None] * nrm
            prof = cv2.remap(img, P[..., 0].astype(np.float32), P[..., 1].astype(np.float32),
                             cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            g = np.diff(prof, axis=1)
            k = np.clip(g.argmax(1), 1, g.shape[1] - 2)
            r = np.arange(len(ts))
            g0, g1, g2 = g[r, k - 1], g[r, k], g[r, k + 1]
            den = g0 - 2 * g1 + g2
            sub = np.where(np.abs(den) > 1e-6, 0.5 * (g0 - g2) / np.where(den == 0, 1, den), 0.0)
            pos = offs[k] + 0.25 + 0.5 * np.clip(sub, -1, 1)
            strong = g1 > max(1.0, 0.35 * float(np.percentile(g1, 80)))
            if strong.sum() < max(6, 0.25 * len(ts)):
                return None
            pts = p0[None, :] + ts[strong, None] * u + pos[strong, None] * nrm
            vx, vy, x0, y0 = cv2.fitLine(pts.astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
            d = np.abs((pts[:, 0] - x0) * vy - (pts[:, 1] - y0) * vx)
            sup.append(float((d < 1.0).sum()) / len(ts))
            lines.append(((x0, y0), (x0 + vx, y0 + vy)))
        c = [cross_at(lines[i - 1], lines[i]) for i in range(4)]
        if any(x is None for x in c) or not near_picture(np.array(c), w, h):
            return None
        q = np.array(c)
        reach = 2.5
    return q, min(sup) if sup else 0.0


def around(img, q):
    """Brightness inside a four-sided shape, and just outside each of its sides (None where that
    is not in the picture)."""
    h, w = img.shape
    cen = q.mean(0)
    M = cv2.getPerspectiveTransform(np.float32([[0, 0], [31, 0], [31, 17], [0, 17]]), q.astype(np.float32))
    inside = float(np.median(cv2.warpPerspective(img, M, (32, 18), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                                 borderMode=cv2.BORDER_REPLICATE)))
    out = []
    for i in range(4):
        p0, p1 = q[i], q[(i + 1) % 4]
        L = float(np.linalg.norm(p1 - p0))
        u = (p1 - p0) / max(L, 1e-6)
        n = np.array([-u[1], u[0]])
        if np.dot(cen - p0, n) > 0:
            n = -n                                         # pointing out of the shape
        deep = float(np.linalg.norm(q[(i + 2) % 4] - p1))  # the next side: how deep the shape is
        ts = np.linspace(0.1 * L, 0.9 * L, 24)
        offs = np.linspace(max(6.0, 0.06 * deep), max(12.0, 0.22 * deep), 6)   # beyond a frame round it
        P = p0[None, None, :] + ts[:, None, None] * u + offs[None, :, None] * n
        x, y = P[..., 0], P[..., 1]
        ok = (x >= 0) & (x <= w - 1) & (y >= 0) & (y <= h - 1)
        if ok.mean() < 0.3:
            out.append(None)
            continue
        v = img[np.clip(np.round(y).astype(int), 0, h - 1), np.clip(np.round(x).astype(int), 0, w - 1)]
        out.append(float(np.median(v[ok])))
    return inside, out


def holds(outer, inner, slack=3.0):
    """Are all corners of inner inside outer (two four-sided shapes)?"""
    c = np.asarray(outer, np.float32).reshape(-1, 1, 2)
    return all(cv2.pointPolygonTest(c, (float(x), float(y)), True) > -slack for x, y in inner)


def find_quad(g, near=None):
    """The display as a four-sided shape in a grey frame: (corners, support, cut) or None.
    cut: the shape runs out of the picture, so the corners are those of the part that is seen.
    Three ways are tried: a lit area inside a thin dark frame with lit wall round it (a display
    on a bright wall, near or far), a lit area inside a broad dark frame, and a bright area
    that stands out from what is round it (a display or projection in a dim room). Of shapes
    one inside the other the outer one is taken: a box drawn on a slide is not the display.
    near: where the display was; a shape close to that is preferred to a better one elsewhere
    (there may be two displays in the room)."""
    h, w = g.shape
    b = cv2.GaussianBlur(g, (0, 0), 1.5)
    thr, _ = cv2.threshold(b, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bf = b.astype(np.float32)
    cands = []

    def offer(c, weight, kind):
        area = cv2.contourArea(c)
        if area < 0.012 * w * h:
            return
        q = four_sides(cv2.convexHull(c)[:, 0, :], w, h)
        r = refine_quad(bf, q[0]) if q is not None else None
        if r is None or not sane(r[0], w, h) or r[1] < (0.6 if q[1] and kind == "frame" else 0.4):
            return
        if area < 0.8 * quad_area(r[0]):                   # the area must fill its four-sided shape
            return
        if q[1] and area < 0.03 * w * h:                   # a sliver at the edge of the picture
            return
        if kind != "hole":
            inside, out = around(bf, r[0])
            known = [v for v in out if v is not None]
            dark = sum(v < (0.3 if kind == "frame" else 0.6) * inside for v in known)
            if kind == "frame" and (len(known) < 3 or (dark > 1 and any(v > 0.7 * inside for v in known))):
                return                                     # dark on two sides, lit like itself on another: a part of a lit display
            if kind == "bright" and (len(known) < 2 or dark < max(2, len(known) - 1)):
                return                                     # as bright round it as in it: a wall, a table
        cands.append((r[0], r[1], q[1], weight * area * r[1]))

    def inner(mask):
        cs, hier = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        holes = [c for c, hh in zip(cs, hier[0] if hier is not None else []) if hh[3] >= 0]
        return sorted(holes, key=cv2.contourArea, reverse=True)[:6]

    # a lit area inside a thin dark frame: holes in what is dark and thin
    b1 = cv2.GaussianBlur(g, (0, 0), 0.8)
    k = max(7, int(round(w / 64)) | 1)
    clo = cv2.morphologyEx(b1, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))).astype(np.float32)
    bh = clo - b1.astype(np.float32)
    for rel, lo, dil in ((0.25, 10.0, 3), (0.15, 6.0, 5)):
        thin = cv2.dilate(((bh > lo) & (bh > rel * clo)).astype(np.uint8), np.ones((dil, dil), np.uint8))
        thin[0, :] = thin[-1, :] = thin[:, 0] = thin[:, -1] = 1     # a frame cut by the edge of the picture still closes
        for c in inner(thin):
            offer(c, 2.0, "frame")
    # a lit area inside a broad dark frame: holes in what is dark
    for c in inner(cv2.dilate((b < 0.6 * max(thr, 50)).astype(np.uint8), np.ones((3, 3), np.uint8))):
        offer(c, 2.0, "hole")
    # a bright area
    m = (b > max(thr, 50)).astype(np.uint8)
    k = max(3, int(round(w / 64)) | 1)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)))
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in sorted(cs, key=cv2.contourArea, reverse=True)[:4]:
        offer(c, 1.0, "bright")
    if not cands:
        return None
    whole = [c for c in cands if not c[2]]                 # a shape seen whole before one cut by the edge
    best = max(whole or cands, key=lambda c: c[3])
    if near is not None:
        d = [quad_dist(c[0], near) for c in cands]
        if min(d) < 0.35 * float(np.linalg.norm(near[2] - near[0])):
            best = cands[int(np.argmin(d))]
    outer = [c for c in cands if c is not best and quad_area(c[0]) > 1.1 * quad_area(best[0]) and holds(c[0], best[0])]
    if outer:
        best = max(outer, key=lambda c: quad_area(c[0]))
    return best[:3]


def quad_area(q):
    return 0.5 * abs(float(np.dot(q[:, 0], np.roll(q[:, 1], -1)) - np.dot(q[:, 1], np.roll(q[:, 0], -1))))


def small_edges(g):
    s = cv2.resize(g, (240, max(8, int(round(240 * g.shape[0] / g.shape[1])))), interpolation=cv2.INTER_AREA)
    s = cv2.GaussianBlur(s.astype(np.float32), (0, 0), 1.0)
    return cv2.GaussianBlur(cv2.magnitude(cv2.Sobel(s, cv2.CV_32F, 1, 0), cv2.Sobel(s, cv2.CV_32F, 0, 1)), (0, 0), 1.5)


# ---------------------------------------------------------------- comparing pictures

def feat(img, geo, ok=None):
    """What a straightened view (float32, 0..255) is compared by: its detail, block by block,
    scaled so that exposure does not matter; the strength of that detail; and the brightness."""
    if ok is not None:                                    # part of the display is outside the picture
        img = np.where(ok > 0, img, float(img[ok > 0].mean()) if (ok > 0).any() else 0.0).astype(np.float32)
    g1 = cv2.GaussianBlur(img, (0, 0), 1.6)
    g2 = cv2.GaussianBlur(img, (0, 0), 6.4)
    d = g1 - g2
    if ok is not None:
        d = d * ok
    a = np.abs(d[ok > 0]) if ok is not None else np.abs(d)
    d = d / max(float(np.percentile(a, 99)) if a.size else 0.0, 10.0)
    blk = lambda x: x.reshape(geo.nby, BLK, geo.nbx, BLK).transpose(0, 2, 1, 3).reshape(geo.nb, BLK * BLK)
    F = np.ascontiguousarray(blk(d), np.float32)
    return F, (F * F).sum(1), blk(g2).mean(1).astype(np.float32)


def tone_fit(MP, M):
    """Fit view brightness = a * page brightness + b for each page, leaving out blocks that do
    not fit (something stands in front). Returns what is left over, and how much is too much."""
    w = np.ones(MP.shape, np.float32)
    rng = float(np.percentile(M, 95) - np.percentile(M, 5))
    g = np.clip(float(np.median(M)) / np.maximum(np.median(MP, axis=1), 1.0), 0.2, 3.0)    # rough a, from the middle blocks
    r = s = None
    for _ in range(4):
        sw = np.maximum(w.sum(1), 1.0)
        mx, my = (w * MP).sum(1) / sw, (w * M[None]).sum(1) / sw
        dx, dy = MP - mx[:, None], M[None] - my[:, None]
        var = (w * dx * dx).sum(1)
        a = np.where(var > 4.0 * sw, (w * dx * dy).sum(1) / np.maximum(var, 1e-6), g)
        r = dy - np.clip(a, 0.5 * g, 1.5 * g)[:, None] * dx  # a large covered part must not turn the fit over,
        r = r - np.median(r, axis=1, keepdims=True)         # nor shift it: most blocks fit
        s = 1.4826 * np.median(np.abs(r), axis=1)
        w = (np.abs(r) < np.maximum(2.5 * s, 0.1 * rng + 4.0)[:, None]).astype(np.float32)
    return r, np.maximum(3.0 * s, 0.18 * rng + 6.0)[:, None]


def block_diff(FP, AP, MP, f):
    """For each of P pages (FP [P,nb,k], AP, MP [P,nb]) and each block: how badly the view f
    disagrees with the page, 0 (same) to 1 (different)."""
    F, A, M = f
    C = np.einsum("pbk,bk->pb", FP, F, optimize=True)
    d = np.clip((AP + A[None] - 2.0 * C) / (AP + A[None] + EPS), 0.0, 1.0)
    r, tol = tone_fit(MP, M)
    d[np.abs(r) > tol] = 1.0
    # darker than the page says, and plain: something stands in front of the display there. That
    # is neither for nor against the page. (A display gives light: what is in front is darker.)
    d[(r < -tol) & (A[None] < EPS)] = OCC
    return d


def in_front(ref, f):
    """Blocks of view f that are darker than ref says they should be: something is in front."""
    r, tol = tone_fit(ref[2][None], f[2])
    return r[0] < -tol[0]


def diff1(ref, f):
    return block_diff(ref[0][None], ref[1][None], ref[2][None], f)[0]


def in_front_of(pv, ins):
    """Of the people masked in a straightened view (pv), those in front of the display: they reach
    beyond its edge, or the edge of what is in the picture (ins, None: all of it). People in a
    photograph on the slide do not."""
    if not pv.any():
        return pv
    n, lab = cv2.connectedComponents(pv.astype(np.uint8), connectivity=8)
    edge = np.zeros(pv.shape, bool)
    edge[:3], edge[-3:], edge[:, :3], edge[:, -3:] = True, True, True, True
    if ins is not None and not np.all(ins):
        edge |= cv2.dilate((np.asarray(ins) == 0).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    keep = np.unique(lab[edge & pv])
    return np.isin(lab, keep[keep > 0])


def strips_off(q, old, tol):
    """Is the shape q the shape old with a strip missing at one side or at two opposite sides? Then it is
    the plain middle of a slide with a dark band for its title, not the display in another place:
    a camera that turns or zooms does not leave two opposite sides on the same lines."""
    q, old = np.asarray(q, np.float64), np.asarray(old, np.float64)
    if any(cv2.pointPolygonTest(old.astype(np.float32).reshape(-1, 1, 2), (float(x), float(y)), True) < -tol for x, y in q):
        return False

    def off(p, a, b):
        n = np.array([a[1] - b[1], b[0] - a[0]]) / np.linalg.norm(b - a)
        return abs(float((p - a) @ n))
    return any(max(off(q[k], old[i], old[j]) for i, j in pair for k in (i, j)) < tol for pair in (((0, 3), (1, 2)), ((0, 1), (3, 2))))


def new_slide(ch, geo):
    """Is this set of changed blocks a new slide, or could it be a person in front? A region
    that reaches the bottom or a side of the display is taken for a person unless it is large."""
    g = ch.reshape(geo.nby, geo.nbx)
    if g.sum() >= 0.25 * g.size:
        return True
    n, lab = cv2.connectedComponents(g.astype(np.uint8), connectivity=8)
    person = np.zeros(g.shape, np.uint8)
    for k in range(1, n):
        m = lab == k
        if m[-1, :].any() or m[:, 0].any() or m[:, -1].any():
            person[m] = 1
    # what changes right beside a person (hair, a hand, a shadow) belongs to the person
    near = cv2.dilate(person, np.ones((5, 5), np.uint8)) > 0
    return int((g & ~near).sum()) >= 3


# ---------------------------------------------------------------- the deck

def natural(s):
    return [int(x) if x.isdigit() else x.lower() for x in re.split(r"(\d+)", s)]


class Deck:
    def __init__(self, folder):
        ext = (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff")
        if not os.path.isdir(folder):
            die(f"no such deck folder: {folder}")
        self.folder = os.path.abspath(folder)
        self.names = sorted((f for f in os.listdir(folder) if f.lower().endswith(ext)), key=natural)
        if not self.names:
            die(f"no page images in {folder}")
        sift = cv2.SIFT_create(nfeatures=1500)
        self.geo = None
        F, A, M, self.pts, self.des = [], [], [], [], []
        for n in self.names:
            im = cv2.imread(os.path.join(folder, n), cv2.IMREAD_GRAYSCALE)
            if im is None:
                die(f"cannot read {os.path.join(folder, n)}")
            if self.geo is None:
                self.geo = Geo(im.shape[1] / im.shape[0])
            geo = self.geo
            f = feat(cv2.resize(im, (geo.cw, geo.ch), interpolation=cv2.INTER_AREA).astype(np.float32), geo)
            F.append(f[0]); A.append(f[1]); M.append(f[2])
            kw = 2 * geo.cw
            kp, des = sift.detectAndCompute(cv2.resize(im, (kw, 2 * geo.ch), interpolation=cv2.INTER_AREA), None)
            self.pts.append(((np.array([k.pt for k in kp], np.float32).reshape(-1, 2) + 0.5) * (geo.cw / kw) - 0.5))
            self.des.append(des)
        self.F, self.A, self.M = np.stack(F), np.stack(A), np.stack(M)
        self.a = self.A / (self.A + EPS)
        self.n = len(self.names)

    def ref(self, p):
        return self.F[p], self.A[p], self.M[p]


# ---------------------------------------------------------------- people in front

class People:
    """Masks of people made beforehand: a folder of pictures (white = a person) and an index.json with
    "sources" (the recording's files) and "frames" [{"mask", "file" (number in sources), "t_cam"}],
    as evpeople.py writes them."""
    def __init__(self, folder, infos):
        try:
            with open(os.path.join(folder, "index.json")) as f:
                j = json.load(f)
        except OSError as e:
            die(f"no masks in {folder}: {e}")
        stem = lambda p: os.path.basename(p).split(".")[0]
        src = [stem(p) for p in j["sources"]]
        self.folder, self.by, self.ahead = folder, {}, {}
        for fi, info in enumerate(infos):
            fr = sorted((x["t_cam"], x["mask"]) for x in j["frames"] if src[x["file"]] == stem(info["file"]))
            self.by[fi] = np.array([t for t, _ in fr]), [m for _, m in fr]
        if not any(len(t) for t, _ in self.by.values()):
            die(f"the masks in {folder} are not of this recording")

    def at(self, fi, t, w, h):
        """The mask nearest to time t (255 = person), or None if there is none within 0.3 s."""
        ts, names = self.by[fi]
        if not len(ts):
            return None
        k = int(np.argmin(np.abs(ts - t)))
        if abs(ts[k] - t) > 0.3:
            return None
        m = self.ahead.pop(names[k], None)                  # read already, with its picture
        if m is None:
            m = cv2.imread(os.path.join(self.folder, names[k]), cv2.IMREAD_GRAYSCALE)
        if m is None or not m.any():
            return None
        return cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST) if m.shape != (h, w) else m

    def frames(self, fi, t0, t1, w, h, every):
        """(time, grey picture) from the pictures the masks were made from (NAME.jpg beside NAME.png),
        as read_frames gives them, without decoding the video."""
        pick = []
        for t, name in zip(*self.by[fi]):
            if (t0 is None or t >= t0) and (t1 is None or t <= t1) and (not pick or t - pick[-1][0] >= every):
                pick.append((float(t), name))
        read = lambda name: cv2.imread(os.path.join(self.folder, name), cv2.IMREAD_GRAYSCALE)
        both = lambda name: (read(os.path.splitext(name)[0] + ".jpg"), read(name))
        with ThreadPoolExecutor(4) as pool:                 # read a little ahead: the disk may be slow to answer
            wait = []
            for n, (t, name) in enumerate(pick):
                while len(wait) < 8 and n + len(wait) < len(pick):
                    wait.append(pool.submit(both, pick[n + len(wait)][1]))
                g, m = wait.pop(0).result()
                if g is None:
                    continue
                self.ahead = {name: m}
                yield t, cv2.resize(g, (w, h), interpolation=cv2.INTER_AREA) if g.shape != (h, w) else g


# ---------------------------------------------------------------- following the display

class Tracker:
    NOTES = ("t", "fi", "valid", "how", "run", "chains", "used", "meas", "cost", "q", "okb", "clr", "pv", "top")    # one entry per sample

    STATE = ("H", "page", "ref_small", "pending", "last_full", "same", "last_check", "last_best", "last_q", "fail_f",
             "unfound", "prev_g", "partial")                # what the next sample is followed from

    def __init__(self, geo, deck, aw, ah, screen=False):
        self.geo, self.deck, self.aw, self.ah, self.screen = geo, deck, aw, ah, screen
        self.H, self.hid, self.page, self.ref_small, self.pending, self.last_full = None, 0, None, None, None, -1e9
        self.same, self.last_check, self.last_best, self.last_q, self.fail_f = [], -1e9, None, 0.0, None
        self.unfound = 0
        self.ones = np.full((ah, aw), 255, np.uint8)
        self.sift = cv2.SIFT_create(nfeatures=3000)
        self.bf = cv2.BFMatcher(cv2.NORM_L2)
        self.prev_g, self.hint, self.partial = None, False, False
        self.chain, self.chains, self.conf = 0, [], set()  # places tied to one another; those a page was matched in
        self.t, self.fi, self.valid, self.how, self.run = [], [], [], [], []
        self.used, self.meas, self.cost, self.q, self.okb, self.top = [], [], [], [], [], []
        self.clr, self.pv, self.pm = [], [], None           # blocks and pixels with people in front; the mask of this frame
        self.views = np.zeros((256, geo.ch, geo.cw), np.uint8)
        self.cache = {}

    # -- one straightened view and how it compares with every page
    def observe(self, g, H):
        geo = self.geo
        q = quad_of(H, geo)
        scale = (np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[3])) / 2 / geo.cw
        src = cv2.GaussianBlur(g, (0, 0), 0.45 * scale) if scale > 1.3 else g
        fl = cv2.WARP_INVERSE_MAP
        view = cv2.warpPerspective(src, H, (geo.cw, geo.ch), flags=cv2.INTER_LINEAR | fl, borderValue=0)
        ins = cv2.warpPerspective(self.ones, H, (geo.cw, geo.ch), flags=cv2.INTER_NEAREST | fl, borderValue=0)
        okb = ins.reshape(geo.nby, BLK, geo.nbx, BLK).min(axis=(1, 3)) > 0
        if not okb.all():                                   # also drop blocks beside the missing part
            okb = cv2.erode(okb.astype(np.uint8), np.ones((3, 3), np.uint8), borderValue=1) > 0
        okb = okb.ravel()
        o = {"view": view, "okb": okb, "H": H, "clr": None, "pv": None}
        vis = None if okb.all() else ins > 0
        if self.pm is not None:                             # people in front: what they cover is not compared
            pv = cv2.warpPerspective(self.pm, H, (geo.cw, geo.ch), flags=cv2.INTER_NEAREST | fl, borderValue=0) > 127
            pv = in_front_of(pv, ins > 0)
            if pv.any():
                pv = cv2.dilate(pv.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0     # they may have moved a little
                o["clr"] = ~pv.reshape(geo.nby, BLK, geo.nbx, BLK).any(axis=(1, 3)).ravel()
                o["pv"] = np.packbits(pv)
                vis = ~pv if vis is None else vis & ~pv
                okb = okb & o["clr"]
        f = o["f"] = feat(view.astype(np.float32), geo, None if vis is None else vis.astype(np.float32))
        if self.deck is not None:
            dk = self.deck
            o["cost"], o["q"] = self.judge(f, okb, o["okb"])
            o["best"] = int(np.argmin(o["cost"][:dk.n]))
            o["qbest"] = float(o["q"][o["best"]])
        return o

    def judge(self, f, okb, seen):
        """The cost of taking view f for each page of the deck, and last for none of them; and how
        well each page agrees (0 to 1). okb: blocks that can be compared; seen: blocks in the picture."""
        dk = self.deck
        d = block_diff(dk.F, dk.A, dk.M, f)
        d[:, ~okb] = 0
        a = f[1] / (f[1] + EPS)
        a[~okb] = 0
        w = np.maximum(a[None], dk.a)
        w[:, ~okb] = 0
        wc = np.maximum(w, W_PLAIN)                         # for the cost: noise in plain blocks counts for little,
        wc[d >= 0.999] = 1.0                                # a plain block of the wrong brightness in full
        wc[:, ~okb] = 0
        cost = np.append((wc * d).sum(1), KAPPA * a.sum() + C0).astype(np.float32)
        # with next to nothing to compare, nothing disagrees: that is not a page recognised
        q = ((1 - (w * d).sum(1) / (w.sum(1) + 1e-6)) * np.minimum(w.sum(1) / 3.0, 1.0)).astype(np.float32)
        if seen.mean() < SEEN_MIN:
            q[:] = 0
        return cost, q

    def judge_again(self):
        """Compare the kept views with the deck again: for a first pass that was done earlier."""
        geo = self.geo

        def one(i):
            if self.pv[i] is not None:
                pv = in_front_of(self.covered(i), self.ins_of(i, True))
                self.pv[i] = np.packbits(pv) if pv.any() else None
                self.clr[i] = ~pv.reshape(geo.nby, BLK, geo.nbx, BLK).any(axis=(1, 3)).ravel() if pv.any() else None
            if self.deck is not None:
                f = feat(self.views[i].astype(np.float32), geo, self.ins_of(i))
                self.cost[i], self.q[i] = self.judge(f, self.vis(i), self.okb[i])
        with ThreadPoolExecutor(THREADS) as pool:
            list(pool.map(one, np.flatnonzero(self.valid)))

    # -- placing a page of the deck in the frame by matching points
    def keys(self, g, roi):
        x0, y0, x1, y1 = roi if roi else (0, 0, self.aw, self.ah)
        kp, des = self.sift.detectAndCompute(np.ascontiguousarray(g[y0:y1, x0:x1]), None)
        pts = np.array([k.pt for k in kp], np.float32).reshape(-1, 2) + np.float32([x0, y0])
        return pts, des

    def match(self, pages, pts, des):
        """Place pages in the frame by matching points: [(H, page, points that agree)], best first."""
        out = []
        if des is None or len(des) < 8:
            return out
        for p in pages:
            dp, pp = self.deck.des[p], self.deck.pts[p]
            if dp is None or len(dp) < 8:
                continue
            good = sorted(((m[0].distance / (m[1].distance + 1e-6), m[0]) for m in self.bf.knnMatch(dp, des, k=2)
                           if len(m) == 2 and m[0].distance < 0.8 * m[1].distance), key=lambda x: x[0])
            if len(good) < MIN_INL:
                continue
            src = pp[[m.queryIdx for _, m in good]]             # most distinctive matches first: tried first
            dst = pts[[m.trainIdx for _, m in good]]
            H, mask = cv2.findHomography(src, dst, cv2.USAC_PROSAC, 2.0, maxIters=2000, confidence=0.999)
            if H is None:
                continue
            inl = mask.ravel() > 0
            n = int(inl.sum())
            if n < MIN_INL or not np.isfinite(H).all():
                continue
            spread = cv2.contourArea(cv2.convexHull(src[inl])) / (self.geo.cw * self.geo.ch)
            if spread < 0.08 or not sane(quad_of(H, self.geo), self.aw, self.ah):
                continue
            out.append((H, p, n))
        return sorted(out, key=lambda r: -r[2])

    def by_features(self, g, o0, t, wide=False):
        """Find the display by matching points with the pages: (map, view) or None. If a page is
        recognised where the display was, only that page is looked for, near there; with wide,
        every page, anywhere."""
        dk, P = self.deck, self.deck.n
        good0 = o0 is not None and o0["qbest"] >= Q_GOOD and not wide
        roi = None
        if good0:
            q = quad_of(o0["H"], self.geo)
            m = 0.12 * (q.max(0) - q.min(0)) + 16
            x0, y0 = np.maximum(np.floor(q.min(0) - m), 0).astype(int)
            x1, y1 = np.minimum(np.ceil(q.max(0) + m), [self.aw, self.ah]).astype(int)
            if x1 - x0 > 40 and y1 - y0 > 40:
                roi = (int(x0), int(y0), int(x1), int(y1))
        pts, des = self.keys(g, roi)
        if good0:
            cand = [o0["best"]]
        else:
            cand = []
            if self.page is not None:
                cand += [self.page, self.page + 1, self.page - 1, self.page + 2]
            if o0 is not None:
                cand += [int(x) for x in np.argsort(o0["cost"][:P])[:4]]
            if t - self.last_full >= FULL_EVERY:
                cand += list(range(P))
                self.last_full = t
            cand = [p for i, p in enumerate(cand) if 0 <= p < P and p not in cand[:i]]
        rs = self.match(cand, pts, des)
        if DEBUG and not good0:
            print(f"   search {len(cand)} pages, {0 if des is None else len(des)} points:",
                  " ".join(f"p{r[1] + 1}:{r[2]}" for r in rs[:6]) or "nothing", file=sys.stderr)
        best = None
        for r in rs[:3]:                             # many points can agree on a wrong place: look at the result
            o1 = self.observe(g, r[0])
            if o1["best"] != r[1]:                   # another page fits better there: place that one
                r2 = self.match([o1["best"]], pts, des)
                if r2 and r2[0][2] > r[2]:
                    r, o1 = r2[0], self.observe(g, r2[0][0])
            if best is None or o1["qbest"] > best[1]["qbest"]:
                best = (r[0], o1)
            if o1["qbest"] >= Q_GOOD:
                break
        if best is None or best[1]["qbest"] < Q_FEAT:
            return None
        if o0 is not None and best[1]["qbest"] < Q_GOOD:    # a weak match: only if the camera can have moved like that
            q0, q1 = quad_of(o0["H"], self.geo), quad_of(best[0], self.geo)
            a, off = like_shape(q0, q1)
            if off > 0.05 * np.linalg.norm(q0[2] - q0[0]) or not 0.4 < abs(a) < 2.5 or abs(np.angle(a)) > 0.2:
                return None
        return best

    def follow(self, g, H0):
        """The camera moved and no page is recognised: follow the display from the last frame it
        was seen in to this one, by what is on it and round it. Returns the new map, or None."""
        q = quad_of(H0, self.geo)
        m = 0.15 * (q.max(0) - q.min(0)) + 16
        x0, y0 = np.maximum(np.floor(q.min(0) - m), 0).astype(int)
        x1, y1 = np.minimum(np.ceil(q.max(0) + m), [self.aw, self.ah]).astype(int)
        if x1 - x0 < 40 or y1 - y0 < 40:
            return None
        pa, da = self.keys(self.prev_g, (int(x0), int(y0), int(x1), int(y1)))
        pb, db = self.keys(g, None)
        if da is None or db is None or len(da) < 20 or len(db) < 20:
            return None
        good = sorted(((m[0].distance / (m[1].distance + 1e-6), m[0]) for m in self.bf.knnMatch(da, db, k=2)
                       if len(m) == 2 and m[0].distance < 0.75 * m[1].distance), key=lambda x: x[0])
        if len(good) < 20:
            return None
        src, dst = pa[[m.queryIdx for _, m in good]], pb[[m.trainIdx for _, m in good]]
        G, mask = cv2.findHomography(src, dst, cv2.USAC_PROSAC, 1.5, maxIters=2000, confidence=0.999)
        if DEBUG:
            print(f"   follow: {len(good)} matches, {0 if G is None else int(mask.sum())} agree", file=sys.stderr)
        if G is None or int(mask.sum()) < 20 or not np.isfinite(G).all():
            return None
        H = G @ H0
        q0, q1 = quad_of(H0, self.geo), quad_of(H, self.geo)
        if not sane(q1, self.aw, self.ah) or self.observe(g, H)["okb"].mean() < SEEN_MIN:
            return None
        # a logo that is small on one slide and large on the next matches well, and is not a camera
        # move. A camera does not change the display's shape much from one sample to the next, and
        # the room round the display must fit the new place at least as well as the old one.
        a, off = like_shape(q0, q1)
        if off > 0.05 * np.linalg.norm(q0[2] - q0[0]) or not 0.55 < abs(a) < 1.8 or abs(np.angle(a)) > 0.2:
            if DEBUG:
                print(f"   follow: not a camera move (zoom {abs(a):.2f}, turn {np.angle(a):.2f}, shape off {off:.1f})", file=sys.stderr)
            return None
        one = np.full((self.ah, self.aw), 255, np.uint8)
        here = cv2.warpPerspective(one, G, (self.aw, self.ah), flags=cv2.INTER_NEAREST)
        there = small_edges(cv2.warpPerspective(self.prev_g, G, (self.aw, self.ah), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE))
        now = small_edges(g)
        new, old = self.tiles_same(there, now, [q0, q1], here), self.tiles_same(small_edges(self.prev_g), now, [q0, q1], here)
        if DEBUG:
            print(f"   follow: the room fits {-1 if new is None else new:.3f} moved, {-1 if old is None else old:.3f} not moved", file=sys.stderr)
        if new is not None and new < old - 0.02:
            return None
        return H

    def tiles_same(self, a, b, quads, here=None):
        """How alike two small edge pictures (small_edges) are outside the given four-sided shapes:
        compared tile by tile, so that a person walking past changes only a few of them. None if
        too little is left to compare. here: the part of the picture that may be used."""
        sc = a.shape[1] / self.aw
        mask = np.ones(a.shape, np.uint8)
        if here is not None:
            mask = (cv2.resize(here, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_AREA) > 254).astype(np.uint8)
        for q in quads:
            q = q * sc
            c = q.mean(0)
            cv2.fillConvexPoly(mask, np.round(c + (q - c) * 1.15).astype(np.int32), 0)
        n = 20
        ty, tx = a.shape[0] // n, a.shape[1] // n
        til = lambda x: x[:ty * n, :tx * n].reshape(ty, n, tx, n).transpose(0, 2, 1, 3).reshape(ty * tx, n * n)
        keep = til(mask).min(1) > 0
        if keep.sum() < 6:
            return None
        x, y = til(a)[keep], til(b)[keep]
        x, y = x - x.mean(1, keepdims=True), y - y.mean(1, keepdims=True)
        return float(np.median((x * y).sum(1) / np.sqrt((x * x).sum(1) * (y * y).sum(1) + 1e-9)))

    def room_change(self, small, H0):
        """Has the room outside the display changed since the display was last confirmed, against
        what is usual while the camera is still? Returns (sameness, clearly moved, a little)."""
        self.hint = False                                   # the room may have changed: worth a closer look
        if self.ref_small is None or H0 is None:
            return None, True, True
        same = self.tiles_same(self.ref_small, small, [quad_of(H0, self.geo)])
        if same is None:
            return None, False, False
        hist = self.same[-40:]
        hist = np.array(hist + [0.95] * (5 - len(hist)))    # until it is known what "still" looks like
        med = float(np.median(hist))
        mad = 1.4826 * float(np.median(np.abs(hist - med)))
        self.hint = med - same > max(0.012, 3 * mad)
        mad = max(mad, 0.01)
        return same, med - same > max(0.25, 5 * mad), med - same > max(0.05, 2.5 * mad)

    def new_place(self, q, H0, big, slight, tq):
        """The bright shape is not where the display was. Believe it if the camera moved (the room
        changed too, or the whole shape moved as one, or every corner moved twice running), or if
        the new shape holds the old one (the old one was only part of the display: a dark bar, a
        person at a corner). Otherwise something is in the way and the display is where it was."""
        old = quad_of(H0, self.geo)
        area = lambda c: 0.5 * abs(np.dot(c[:, 0], np.roll(c[:, 1], -1)) - np.dot(c[:, 1], np.roll(c[:, 0], -1)))
        nm = int((np.linalg.norm(q - old, axis=1) > tq).sum())
        ar = area(q) / area(old)
        again = self.pending is not None and quad_dist(self.pending, q) < 2 * tq
        self.pending = q
        cont = np.asarray(q, np.float32).reshape(-1, 1, 2)
        holds = all(cv2.pointPolygonTest(cont, (float(x), float(y)), True) > -2.0 for x, y in old)
        rigid = like_shape(old, q)[1] < tq                   # a person in the way does not do this
        tied = (nm >= 3 and ((slight and not big) or rigid or (again and 0.9 < ar < 1.1))) or (holds and again and ar > 1.03)
        return 2 if tied else 1 if big else 0              # 1: believed only because the camera moved a lot

    def add(self, t, fi, g, people=None):
        geo, deck, H0 = self.geo, self.deck, self.H
        self.pm = people
        small = small_edges(g)
        o0 = self.observe(g, H0) if H0 is not None else None
        if o0 is not None and o0["okb"].mean() < SEEN_MIN:  # the display has gone out of the picture
            H0 = self.H = o0 = None
        same, big, slight = self.room_change(small, H0)
        how, meas, H, obs, sure, fresh = "lost", None, H0, None, True, False
        tol = 1.5 + (0.004 * np.linalg.norm(quad_of(H0, geo)[2] - quad_of(H0, geo)[0]) if H0 is not None else 0)
        good0 = o0 is not None and deck is not None and o0["qbest"] >= Q_GOOD
        if self.screen and deck is None:
            H = H0 if H0 is not None else h_of(rect(self.aw, self.ah), geo.cw, geo.ch)
            how, meas, obs = "screen", quad_of(H, geo), o0 if o0 is not None else self.observe(g, H)
        else:
            found = None
            if deck is not None and (not good0 or t - self.last_check >= CHECK_EVERY or o0["best"] != self.last_best
                                     or o0["qbest"] < self.last_q - 0.04):
                if good0 or o0 is None or self.fail_f is None or slight or \
                        (diff1(self.fail_f, o0["f"]) > 0.5).mean() > 0.04:
                    found = self.by_features(g, o0, t, wide=good0 and self.unfound >= LOOK_WIDE)
                    self.unfound = 0 if found is not None or self.unfound >= LOOK_WIDE else self.unfound + good0
                    self.fail_f = None if found is not None or o0 is None else o0["f"]
                if good0 or found is not None:
                    self.last_check = t
            if found is not None:
                Hf, o1 = found
                qf = quad_of(Hf, geo)
                if H0 is not None and quad_dist(qf, quad_of(H0, geo)) < tol and o1["qbest"] < o0["qbest"] + 0.05:
                    how, meas, obs = "static", qf, o0
                elif H0 is None or not good0 or o1["qbest"] > o0["qbest"] + 0.01 or \
                        (slight and o1["qbest"] >= o0["qbest"] - 0.02):   # a better fit, or the camera moved
                    how, meas, obs, H = "features", qf, o1, Hf
                else:
                    how, obs = "held", o0
            elif good0:
                how, obs = "held", o0                      # the page is recognised where it was
            else:
                # people are made dark, like the room: the display's outline then has a bite in it, no bump
                gd = g if people is None else np.where(people > 127, np.uint8(np.percentile(g, 5)), g)
                qd = None if self.screen else find_quad(gd, quad_of(H0, geo) if H0 is not None else None)
                tq = 1.0 + 0.5 * tol
                whole = qd is not None and not qd[2]         # all four sides of the display are in the picture
                if whole and H0 is not None and quad_dist(qd[0], quad_of(H0, geo)) < tq:
                    how, meas, obs = "quad-static", qd[0], o0
                else:
                    # where the display went according to the picture as a whole, if the room changed
                    Ht = self.follow(g, H0) if H0 is not None and (self.hint or big) and self.prev_g is not None else None
                    moved = Ht is not None and quad_dist(quad_of(Ht, geo), quad_of(H0, geo)) >= 1.0
                    part = qd is not None and H0 is not None and not moved and self.chain in self.conf and \
                        strips_off(qd[0], quad_of(H0, geo), tq)
                    if part:                                # only the middle of the slide was found
                        use = False
                    elif whole and H0 is None:
                        use = fresh = True
                    elif whole and self.partial and not moved:
                        use = fresh = self.pending is not None and quad_dist(self.pending, qd[0]) < 2 * tq
                        self.pending = qd[0]
                    elif whole and moved:                   # a shape elsewhere: only if it is where the display went
                        use = quad_dist(qd[0], quad_of(Ht, geo)) < 3 * tq
                    else:                                   # the camera did not move, or that cannot be told
                        why = self.new_place(qd[0], H0, big and Ht is None, slight and Ht is None, tq) if whole else 0
                        use, fresh = why > 0, why == 1
                    if use:
                        H = h_of(qd[0], geo.cw, geo.ch)
                        how, meas, obs = "quad", qd[0], self.observe(g, H)
                    elif moved:
                        H = Ht
                        how, meas, obs = "followed", quad_of(Ht, geo), self.observe(g, Ht)
                    elif part:
                        how, obs, sure = "kept", o0, not slight
                    elif qd is not None and Ht is None and (H0 is None or big):
                        H = h_of(qd[0], geo.cw, geo.ch)     # only part of the display can be seen
                        how, obs, fresh = "cut", self.observe(g, H), True
                    elif H0 is not None and (Ht is not None or qd is not None or not big):
                        how, obs = "kept", o0               # the display is where it was
                        sure = Ht is not None or not slight
        # a shape taken for the display with nothing to tie it to where the display was starts a new
        # chain of places; so does a page matched elsewhere while the chain was never confirmed
        if fresh or (how == "features" and self.chain not in self.conf):
            self.chain += 1
        if how in ("features", "static", "screen"):
            self.conf.add(self.chain)
        self.chains.append(self.chain)
        if H is not H0:
            self.hid += 1
            if how != "followed":
                self.partial = how == "cut"                 # only a part of the display was seen when it was placed
        self.H = H
        n = len(self.t)
        if n == len(self.views):
            self.views = np.concatenate([self.views, np.zeros_like(self.views)])
        self.t.append(t); self.fi.append(fi); self.how.append(how); self.run.append(self.hid)
        self.valid.append(obs is not None)
        self.meas.append(meas)
        if DEBUG:
            print(f"{t:9.2f} {how:<11} best {obs['best'] + 1 if obs and deck else 0:3d} q {obs['qbest'] if obs and deck else 0:.2f} "
                  f"same {-1 if same is None else same:.3f} big {big:d} slight {slight:d} hint {self.hint:d}", file=sys.stderr)
        if obs is None:
            self.used.append(None); self.cost.append(None); self.q.append(None); self.okb.append(None)
            self.clr.append(None); self.pv.append(None)
            self.top.append(np.nan)
            return
        self.top.append(float(np.percentile(obs["view"], 99.5)))    # how bright the brightest parts are
        if same is not None and (not slight or how in ("held", "static")):
            self.same.append(same)                          # a page recognised where it was: this is what a still camera looks like
        if sure:                                            # the display is known to be where H says, in this frame
            self.ref_small, self.prev_g = small, g.copy()
        self.used.append(quad_of(H, geo))
        self.views[n] = obs["view"]
        self.okb.append(obs["okb"]); self.clr.append(obs["clr"]); self.pv.append(obs["pv"])
        self.cost.append(obs.get("cost")); self.q.append(obs.get("q"))
        if deck is not None:
            self.last_best, self.last_q = obs["best"], obs["qbest"]
            if obs["qbest"] >= Q_GOOD:
                self.page = obs["best"]

    # -- after the last frame
    def extend(self, part):
        """Add what follow_part noted for the next part of the recording."""
        n, r0, c0 = len(self.t), self.hid + 1, self.chain + 1
        part["run"], part["chains"] = [r + r0 for r in part["run"]], [c + c0 for c in part["chains"]]
        conf = {c + c0 for c in part["conf"]}
        if n and part["t"] and self.used[-1] is not None and part["used"][0] is not None and \
                quad_dist(self.used[-1], part["used"][0]) < 0.02 * np.linalg.norm(self.used[-1][2] - self.used[-1][0]):
            was, now = part["chains"][0], self.chains[-1]   # the same place on both sides of the cut
            part["chains"] = [now if c == was else c for c in part["chains"]]
            conf = {now if c == was else c for c in conf}
        for k in self.NOTES:
            getattr(self, k).extend(part[k])
        self.conf |= conf
        self.hid, self.chain = part["hid"] + r0, part["chain"] + c0
        self.views = np.concatenate([self.views[:n], part["views"]])

    def f_of(self, i):
        if i not in self.cache:
            if len(self.cache) > 4000:
                self.cache.clear()
            self.cache[i] = feat(self.views[i].astype(np.float32), self.geo, self.ins_of(i))
        return self.cache[i]

    def ins_of(self, i, everybody=False):
        """The part of sample i's straightened view that could be seen: in the picture, and nobody
        in front as far as is known (None: all of it). everybody: do not leave the people out."""
        geo, pv = self.geo, None if everybody else self.covered(i)
        if self.okb[i] is None or self.okb[i].all():
            return None if pv is None else (~pv).astype(np.float32)
        ins = cv2.warpPerspective(self.ones, h_of(self.used[i], geo.cw, geo.ch), (geo.cw, geo.ch),
                                  flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP, borderValue=0) > 0
        return (ins if pv is None else ins & ~pv).astype(np.float32)

    def covered(self, i):
        """The pixels of sample i's straightened view that have a person in front (None: none)."""
        if self.pv[i] is None:
            return None
        return np.unpackbits(self.pv[i])[:self.geo.cw * self.geo.ch].reshape(self.geo.ch, self.geo.cw) > 0

    def vis(self, i):
        """The blocks of sample i that were in the picture with no person in front."""
        return self.okb[i] if self.clr[i] is None else self.okb[i] & self.clr[i]

    def px(self, okb):
        """Blocks of the display that are in the picture, as a picture (None: all of them)."""
        if okb is None or okb.all():
            return None
        return np.kron(okb.reshape(self.geo.nby, self.geo.nbx), np.ones((BLK, BLK), np.float32)).astype(np.float32)

    def split_by_change(self, idx):
        """Cut a run of views (sample numbers idx) where the display changes and stays changed.
        Returns [(first, last)] as positions in idx."""
        geo, N = self.geo, 3
        segs, ref, prev, hist, start = [], None, None, [], 0
        for n, i in enumerate(idx):
            f, okb = self.f_of(i), self.vis(i)
            if ref is None:
                ref, prev, start, hist, known = [x.copy() for x in f], f, n, [], okb.copy()
                continue
            new = okb & ~known                              # seen for the first time: a person stood there until now
            for r, x in zip(ref, f):
                r[new] = x[new]
            known |= okb
            hist = (hist + [((diff1(ref, f) > 0.5) & okb, diff1(prev, f) < 0.35)])[-N:]
            prev = f
            if len(hist) < N:
                continue
            pc = hist[0][0].copy()
            for ch, st in hist[1:]:
                pc &= ch & st
            if not pc.any():
                continue
            if new_slide(pc, geo):
                cut = n - (N - 1)
                while cut - 1 > start and diff1(self.f_of(idx[cut - 1]), f)[pc].mean() < 0.4:
                    cut -= 1
                segs.append((start, cut - 1))
                ref, start, hist, known = [x.copy() for x in f], cut, [], okb.copy()
            else:                                           # someone moved: take the view as it is now
                for r, x in zip(ref, f):
                    r[pc] = x[pc]
        segs.append((start, len(idx) - 1))
        return [s for s in segs if s[1] >= s[0]]

    def label(self):
        """Give every sample a label: page number, -1 unseen, or P + number of a captured slide."""
        T, valid, t = len(self.t), np.array(self.valid), np.array(self.t)
        P = self.deck.n if self.deck is not None else 0
        if P:
            cost = np.zeros((T, P + 1), np.float32)
            for i in np.flatnonzero(valid):
                cost[i] = self.cost[i]
            i, j = np.indices((P + 1, P + 1))
            tr = np.where(j == i, 0.0, np.where(j == i + 1, T_NEXT, np.where(j == i - 1, T_PREV, T_JUMP)))
            tr[P, :] = tr[:, P] = T_OTHER
            tr[P, P] = 0
            acc, back = cost[0].copy(), np.zeros((T, P + 1), np.int32)
            for k in range(1, T):
                m = acc[:, None] + tr
                back[k] = m.argmin(0)
                acc = m.min(0) + cost[k]
            lab = np.empty(T, np.int64)
            lab[-1] = acc.argmin()
            for k in range(T - 1, 0, -1):
                lab[k - 1] = back[k, lab[k]]
            # a few seconds of "not a page" next to a page that is still the best match: someone stood in
            # front of it, or the camera's exposure was still settling after the change
            i = 0
            while i < T:
                j = i
                while j < T and lab[j] == lab[i]:
                    j += 1
                if lab[i] == P and t[j - 1] - t[i] <= BLIP:
                    c = cost[[x for x in range(i, j) if valid[x]]]
                    for p in {int(lab[x]) for x in (i - 1, j) if 0 <= x < T and lab[x] != P}:
                        near = (c[:, :P].argmin(1) == p) & (c[:, p] - C0 < (c[:, P] - C0) * (KAPPA_BLIP / KAPPA))
                        if len(c) and near.mean() > 0.7:
                            lab[i:j] = p
                i = j
        else:
            lab = np.zeros(T, np.int64)
        i = 0
        while i < T:
            if valid[i]:
                i += 1
                continue
            j = i
            while j < T and not valid[j]:
                j += 1
            if i == 0 or j == T or t[j] - t[i - 1] > GAP:
                lab[i:j] = -1
            i = j
        self.caps = []
        top = np.array(self.top)
        dark = np.zeros(T, bool)                            # the display is off, or shows black
        if valid.any():
            dark[valid] = top[valid] < 0.3 * float(np.median(top[valid]))
        off = None
        i = 0
        while i < T:
            if lab[i] != P:
                i += 1
                continue
            j = i
            while j < T and lab[j] == P:
                j += 1
            idx = [k for k in range(i, j) if valid[k]]
            if not idx:
                lab[i:j] = -1
            n0 = 0
            while n0 < len(idx):                            # stretches that are dark, and stretches that are not
                n1 = n0
                while n1 + 1 < len(idx) and dark[idx[n1 + 1]] == dark[idx[n0]]:
                    n1 += 1
                part = idx[n0:n1 + 1]
                end = idx[n1 + 1] if n1 + 1 < len(idx) else j
                if dark[part[0]]:
                    if off is None:
                        off = self.cap_of(part[:1])
                        self.caps[off].update(blank=True, brief=False, off=True, idx=[])
                    self.caps[off]["idx"] += part
                    lab[(i if n0 == 0 else part[0]):end] = P + 1 + off
                else:
                    for m0, m1 in self.split_by_change(part):
                        c = self.cap_of(part[m0:m1 + 1])
                        e2 = part[m1 + 1] if m1 + 1 < len(part) else end
                        lab[(i if n0 == 0 and m0 == 0 else part[m0]):e2] = P + 1 + c
                n0 = n1 + 1
            i = j
        self.lab, self.P = lab, P
        return lab

    def sure_places(self):
        """For every sample: is it known that what was followed there is the display? Yes where a
        page of the deck was matched by its points somewhere in the same chain of places, or was
        recognised there for ten seconds, or the chain is the longest that showed three or more
        different slides for two seconds each, or it shares a slide with a chain that is known
        (a slide with something on it, and seen clearly in both: a table looks like an empty slide).
        A wall, a table or a poster that was taken for the display after the camera swung away
        does none of these."""
        T = len(self.t)
        ok = set(self.conf)
        seen, pages = {}, {}
        for i in range(T):
            l = self.lab[i]
            if self.valid[i] and 0 <= l < self.P and self.q[i][l] >= Q_GOOD:
                pages[self.chains[i]] = pages.get(self.chains[i], 0) + 1
            if self.valid[i] and l > self.P and not self.caps[l - self.P - 1]["blank"] and not self.caps[l - self.P - 1]["brief"]:
                d = seen.setdefault(self.chains[i], {})
                d[l] = d.get(l, 0) + 1
        ok |= {c for c, n in pages.items() if n >= 20}
        most = [(sum(d.values()), c) for c, d in seen.items() if sum(n >= 4 for n in d.values()) >= 3]
        if most:
            ok.add(max(most)[1])
        clear = {}

        def shows(c, l):
            """Does chain c show captured slide l for two seconds, with the slide's details there?"""
            if (c, l) not in clear:
                cap, idx = self.caps[l - self.P - 1], [i for i in range(T) if self.chains[i] == c and self.lab[i] == l and self.valid[i]]
                b, al = cap["ref"][1] / (cap["ref"][1] + EPS), []
                for i in idx[:: max(1, len(idx) // 9)]:
                    f, v = self.f_of(i), self.vis(i) & cap["ok"]
                    w = np.maximum(f[1] / (f[1] + EPS), b) * v
                    al.append(1 - float((w * ((diff1(cap["ref"], f) > 0.5) | (diff1(f, cap["ref"]) > 0.5))).sum()) / (float(w.sum()) + 1e-6))
                clear[c, l] = len(idx) >= 4 and float(b[cap["ok"]].sum()) >= 15.0 and float(np.median(al)) >= 0.7
            return clear[c, l]
        while True:                                         # the same slide seen in a place that is known
            known = {l for c in ok for l in seen.get(c, {}) if shows(c, l)}
            more = {c for c, d in seen.items() if c not in ok and any(l in known and shows(c, l) for l in d)}
            if not more:
                break
            ok |= more
        return np.array([not self.valid[i] or self.chains[i] in ok for i in range(T)], bool)

    def cap_of(self, idx):
        """The captured slide these samples show: an earlier one if it is the same, else a new one."""
        geo = self.geo
        pick = [idx[k] for k in np.unique(np.linspace(0, len(idx) - 1, min(len(idx), 25)).astype(int))]
        med = np.median(self.views[pick], axis=0)
        ok = np.logical_and.reduce([self.okb[i] for i in pick])     # the part of the display that was in the picture
        ins, clear = None, None
        if any(self.pv[i] is not None for i in pick):       # leave the people out where the display was seen without them
            cov = np.stack([self.covered(i) if self.pv[i] is not None else np.zeros((geo.ch, geo.cw), bool) for i in pick])
            clear = ~cov.all(0)
            v = self.views[pick].astype(np.float32)
            v[cov] = np.nan
            v[:, ~clear] = 0
            med = np.where(clear, np.nanmedian(v, axis=0), med)
            ok &= clear.reshape(geo.nby, BLK, geo.nbx, BLK).all(axis=(1, 3)).ravel()
        med = med.astype(np.uint8)
        for i in pick:
            if not self.okb[i].all():
                m = cv2.warpPerspective(self.ones, h_of(self.used[i], geo.cw, geo.ch), (geo.cw, geo.ch),
                                        flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP, borderValue=0) > 0
                ins = m if ins is None else ins & m
        if clear is not None and not clear.all():
            ins = clear if ins is None else ins & clear
        if ins is not None:
            ins = ins.astype(np.float32)
        ref = feat(med.astype(np.float32), geo, ins)
        if len(idx) < 2:                                    # one sample: a flash, or half a fade
            self.caps.append({"ref": ref, "med": med, "ok": ok, "idx": list(idx), "blank": False, "brief": True})
            return len(self.caps) - 1
        for c, cap in enumerate(self.caps):
            both = ok & cap["ok"]
            if cap["brief"] or cap.get("off") or both.mean() < 0.5:
                continue
            same = self.same_cap(cap, med, ref, ins, both)
            if same:
                more = ok & ~cap["ok"]
                if same == 2:                               # this view is the clear one: compare by it from now on
                    cap.update(ref=ref, med=med, ok=ok)
                elif more.any():                            # it shows parts that could not be seen before
                    for r, x in zip(cap["ref"], ref):
                        r[more] = x[more]
                    px = np.kron(more.reshape(geo.nby, geo.nbx), np.ones((BLK, BLK), bool))
                    cap["med"] = np.where(px, med, cap["med"])
                    cap["ok"] = cap["ok"] | ok
                cap["idx"] += idx
                return c
        blank = float((ref[1] / (ref[1] + EPS))[ok].sum()) < 3.0
        self.caps.append({"ref": ref, "med": med, "ok": ok, "idx": list(idx), "blank": blank, "brief": False})
        return len(self.caps) - 1

    def same_cap(self, cap, med, ref, ins, both):
        """Is this view (med, compared by ref; ins: the part that was in the picture) the captured
        slide cap? both: blocks seen in both."""
        geo = self.geo
        d = (diff1(cap["ref"], ref) > 0.5) & both
        d2 = (diff1(ref, cap["ref"]) > 0.5) & both
        new = lambda r, d: new_slide(d, geo) or new_slide((diff1(r, cap["ref"]) > 0.5) & both, geo)
        if not new_slide(d, geo) and not new_slide(d2, geo):
            return True
        # the same slide with something dark in front of it in one of the two views: they differ
        # one way only (the covered part is "darker and plain" seen from the clear view)
        if not new_slide(d, geo) and (in_front(cap["ref"], ref) & both).mean() > 0.03:
            return True
        if not new_slide(d2, geo) and (in_front(ref, cap["ref"]) & both).mean() > 0.03:
            return 2                                        # the view kept for this slide was the covered one
        if d.sum() > 0.1 * both.sum():
            return False
        # nearly the same: the camera may have moved between the two showings, and the display
        # sits a pixel or two off in one of them. Line them up and look again.
        m = self.px(both)
        a, b = cap["med"].astype(np.float32), med.astype(np.float32)
        if m is not None:
            a, b = a * m, b * m
        (dx, dy), _ = cv2.phaseCorrelate(a, b, cv2.createHanningWindow((geo.cw, geo.ch), cv2.CV_32F))
        if DEBUG:
            print(f"   nearly a captured slide: {int(d.sum())} blocks differ, off by {dx:.2f}, {dy:.2f}", file=sys.stderr)
        if max(abs(dx), abs(dy)) > 4 or max(abs(dx), abs(dy)) < 0.2:
            return False
        for sg in (1, -1):
            M = np.float32([[1, 0, sg * dx], [0, 1, sg * dy]])
            r = feat(cv2.warpAffine(med, M, (geo.cw, geo.ch), flags=cv2.INTER_LINEAR,
                                    borderMode=cv2.BORDER_REPLICATE).astype(np.float32), geo, ins)
            d = (diff1(cap["ref"], r) > 0.5) & both
            if DEBUG:
                print(f"   moved by {sg * dx:.2f}, {sg * dy:.2f}: {int(d.sum())} blocks differ", file=sys.stderr)
            if not new(r, d):
                return True
        return False

    def best_sample(self, idx, ref):
        """The sharpest of the samples that show the slide with the least in front of it."""
        pick = [idx[k] for k in np.unique(np.linspace(0, len(idx) - 1, min(len(idx), 60)).astype(int))]
        occ = np.array([((diff1(ref, self.f_of(i)) > 0.5) | in_front(ref, self.f_of(i)) | ~self.vis(i)).mean() for i in pick])
        sharp = np.array([cv2.Laplacian(self.views[i], cv2.CV_32F).var() for i in pick])
        sharp[occ > occ.min() + 0.02] = -1
        return pick[int(np.argmax(sharp))]

    def ref_of(self, lab):
        return self.deck.ref(lab) if lab < self.P else self.caps[lab - self.P - 1]["ref"]

    def ok_of(self, lab):
        return True if lab < self.P else self.caps[lab - self.P - 1]["ok"]

    def refine(self, infos, a, b):
        """The moment the display goes from the page of sample a to the page of sample b: every
        frame between them is compared with both. Returns [(label, time, uncertainty, exact, None)],
        with more entries before that if other pages of the deck were shown between the two samples
        (a page that is flipped past): (label, time, uncertainty, exact, how well it agrees)."""
        ta, tb, la, lb = self.t[a], self.t[b], self.lab[a], self.lab[b]
        rough = [(lb, 0.5 * (ta + tb), 0.5 * (tb - ta), False, None)]
        D = self.differ(la, lb)
        if tb - ta > 30 or (D.sum() < 1 and not self.P):
            return rough
        Ha, Hb = h_of(self.used[a], self.geo.cw, self.geo.ch), h_of(self.used[b], self.geo.cw, self.geo.ch)
        lo, hi = ta, tb
        for n in range(3):
            ts, fs, best = [], [], []
            for info in infos:
                if info["video_start"] + info["duration"] < lo - 0.1 or info["video_start"] > hi + 0.1:
                    continue
                for t, g in read_frames(info, lo - 0.02, hi + 0.02, self.aw, self.ah, fields=True):
                    H = Ha if t - ta < tb - t else Hb
                    if self.P and n == 0 and tb - ta < 3:
                        o = self.observe(g, H)
                        fs.append(o["f"])
                        c = int(o["cost"].argmin())
                        sure = c < self.P and o["q"][c] >= Q_GOOD and all(
                            l >= self.P or o["cost"][l] > o["cost"][c] + T_NEXT for l in (la, lb) if l != c)
                        best.append((c, float(o["q"][c])) if sure else (-1, 0.0))
                    else:
                        fs.append(self.observe_plain(g, H))
                    ts.append(t)
            if len(ts) < 2:
                return rough
            ts = np.array(ts)
            mids, k = [], 0                                 # other pages seen for a tenth of a second or more
            while k < len(best):
                e = k
                while e + 1 < len(best) and best[e + 1][0] == best[k][0]:
                    e += 1
                if best[k][0] >= 0 and best[k][0] not in (la, lb) and ts[e] - ts[k] >= 0.09:
                    mids.append((best[k][0], k, e, float(np.median([q for _, q in best[k:e + 1]]))))
                k = e + 1
            if mids:
                stops = [(la, 0, 0, None)] + mids + [(lb, len(ts) - 1, len(ts) - 1, None)]
                out = []
                for (l0, _, e0, _), (l1, k1, _, q1) in zip(stops, stops[1:]):
                    x = self.crossing(ts[e0:k1 + 1], fs[e0:k1 + 1], l0, l1, self.vis(a) & self.vis(b))
                    out.append((l1, *x[1:], q1) if x and x[0] == "at" else
                               (l1, float(0.5 * (ts[e0] + ts[k1])), float(0.5 * (ts[k1] - ts[e0])), False, q1))
                return out
            if D.sum() < 1:
                return rough
            x = self.crossing(ts, fs, la, lb, self.vis(a) & self.vis(b))
            if x is None:
                return rough
            if x[0] == "before" and lo > ta - 5:            # already changed: look earlier
                lo -= 2.0
            elif x[0] == "after" and hi < tb + 5:           # not changed yet: look later
                hi += 2.0
            else:
                return [(lb, *x[1:], None)] if x[0] == "at" else rough
        return rough

    def differ(self, la, lb):
        """The blocks in which two labels differ, of those seen in both."""
        ra, rb = self.ref_of(la), self.ref_of(lb)
        return ((diff1(ra, rb) > 0.5) | (diff1(rb, ra) > 0.5)) & self.ok_of(la) & self.ok_of(lb)

    def crossing(self, ts, fs, la, lb, clear):
        """Where the frames at times ts go from showing la to showing lb: ("at", time, uncertainty,
        True), or ("before",) / ("after",) if all of them show one of the two, or None. clear: blocks
        with nobody in front."""
        D, ra, rb = self.differ(la, lb), self.ref_of(la), self.ref_of(lb)
        if (D & clear).sum() >= 3:
            D = D & clear
        if D.sum() < 1 or len(ts) < 2:
            return None
        al = []
        for f in fs:
            da, db = diff1(ra, f)[D].sum(), diff1(rb, f)[D].sum()
            al.append(da / (da + db + 1e-6))
        new = np.array(al) > 0.5
        miss = np.concatenate([[0], np.cumsum(new)]) + np.concatenate([np.cumsum((~new)[::-1])[::-1], [0]])
        k = int(np.argmin(miss))                            # frames before k show la, from k on show lb
        if k in (0, len(ts)):
            return ("before",) if k == 0 else ("after",)
        if miss[k] > 0.25 * len(ts):
            return None
        x = (0.5 - al[k - 1]) / max(al[k] - al[k - 1], 1e-6)
        return "at", float(ts[k - 1] + np.clip(x, 0, 1) * (ts[k] - ts[k - 1])), float(0.5 * (ts[k] - ts[k - 1])), True

    def observe_plain(self, g, H):
        geo = self.geo
        q = quad_of(H, geo)
        scale = (np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[3])) / 2 / geo.cw
        src = cv2.GaussianBlur(g, (0, 0), 0.45 * scale) if scale > 1.3 else g
        fl = cv2.WARP_INVERSE_MAP
        view = cv2.warpPerspective(src, H, (geo.cw, geo.ch), flags=cv2.INTER_LINEAR | fl, borderValue=0)
        ins = cv2.warpPerspective(self.ones, H, (geo.cw, geo.ch), flags=cv2.INTER_NEAREST | fl, borderValue=0)
        return feat(view.astype(np.float32), geo, None if ins.all() else (ins > 0).astype(np.float32))

    def corners(self):
        """Final corners for every sample: while the camera is still, the middle value of all the
        measurements of that stretch; while it moves, each sample's own."""
        T = len(self.t)
        out = [None] * T
        runs = {}
        for i in range(T):
            if self.valid[i]:
                runs.setdefault(self.run[i], []).append(i)
        for idx in runs.values():
            ms = [self.meas[i] for i in idx if self.meas[i] is not None]
            q = np.median(np.stack(ms), axis=0) if len(ms) >= 3 else None
            for i in idx:
                out[i] = q if q is not None else (self.meas[i] if self.meas[i] is not None else self.used[i])
        return out


# ---------------------------------------------------------------- track

def to_source(q, info, aw, ah):
    """Corners from the analysed size to pixels of the recording."""
    s = np.array([info["width"] / aw, info["height"] / ah])
    return (np.asarray(q) + 0.5) * s - 0.5


def straighten(im, quad, w, h):
    """The display as a flat picture. What was outside the recording's picture comes out grey."""
    return cv2.warpPerspective(im, h_of(quad, w, h), (w, h), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=(96, 96, 96))


def clean_picture(tr, cap, infos, aspect, pool_grab):
    """The captured slide as a flat picture from the recording's own frames: the best sample, and
    where a person stood in front, other samples in which that part was free. Returns (picture,
    share still covered) or (None, 1)."""
    best = cap["best"]
    im = pool_grab(tr.t[best])
    if im is None:
        return None, 1.0
    W, Hh, geo = infos[0]["width"], infos[0]["height"], tr.geo
    corners = lambda i: to_source(tr.used[i], infos[0], tr.aw, tr.ah)
    q = corners(best)
    ow = int(np.clip(round(max(np.linalg.norm(q[1] - q[0]), np.linalg.norm(q[2] - q[3]))), 320, 3840)) // 2 * 2
    oh = int(round(ow / aspect / 2)) * 2
    out = straighten(im, q, ow, oh).astype(np.float32)
    left = tr.covered(best)
    if left is None:
        return out.astype(np.uint8), 0.0
    left, wide = left.copy(), np.ones((5, 5), np.uint8)
    pick = [cap["idx"][k] for k in np.unique(np.linspace(0, len(cap["idx"]) - 1, min(len(cap["idx"]), 200)).astype(int))]
    pick = [i for i in pick if ((diff1(cap["ref"], tr.f_of(i)) > 0.5) & tr.vis(i) & cap["ok"]).sum() < 6]
    for _ in range(6 if pick else 0):
        free = [(left & ((tr.ins_of(i) > 0) if tr.ins_of(i) is not None else True)).sum() for i in pick]
        k = int(np.argmax(free))
        if free[k] < 0.002 * left.size:
            break
        im = pool_grab(tr.t[pick[k]])
        if im is None:
            break
        new = straighten(im, corners(pick[k]), ow, oh).astype(np.float32)
        ins = tr.ins_of(pick[k])
        seen = np.ones(left.shape, bool) if ins is None else ins > 0
        both = cv2.resize((seen & ~left).astype(np.uint8), (ow, oh), interpolation=cv2.INTER_NEAREST) > 0
        if both.mean() > 0.05:                              # the same exposure as the first
            new *= np.clip(np.median(out[both], axis=0) / np.maximum(np.median(new[both], axis=0), 1.0), 0.5, 2.0)
        m = cv2.dilate((left & seen).astype(np.uint8), wide) * seen
        a = cv2.GaussianBlur(cv2.resize(m.astype(np.float32), (ow, oh), interpolation=cv2.INTER_LINEAR), (0, 0), 0.003 * ow)[..., None]
        out = out * (1 - a) + new * a
        left &= ~seen
    return np.clip(out + 0.5, 0, 255).astype(np.uint8), round(float(left.mean()), 3)


def clock_for(sync_path, infos):
    """rate and offset of this recording in the file written by evsync.py scan, or None."""
    if not sync_path:
        return None
    with open(sync_path) as f:
        ev = json.load(f)
    by = {os.path.basename(c["file"]): c for c in ev.get("cameras", [])}
    for info in infos:
        b = os.path.basename(info["file"])
        c = by.get(b) or by.get(os.path.splitext(b)[0])     # a viewing copy is called <original name>.mp4
        if c is None:
            continue
        m = c.get("in_recording") or (c.get("sync") if c.get("sync", {}).get("ok") else None)
        if m and "rate" in m and "offset" in m:
            return {"rate": m["rate"], "offset": m["offset"], "from": os.path.abspath(sync_path)}
    return None


WARM = 15.0         # seconds a part of a recording starts early, to find the display before its own samples


def follow_part(job):
    """First pass over part of a recording, as a process of its own: what the tracker noted for the
    samples from t0 up to t1 (None: to the end)."""
    global THREADS, DECODE
    THREADS = DECODE = job["threads"]
    need_cv()
    deck = Deck(job["deck"]) if job["deck"] else None
    geo = deck.geo if deck else Geo(job["aspect"])
    tr = Tracker(geo, deck, job["aw"], job["ah"], job["screen"])
    for k, v in (job.get("state") or {}).items():
        setattr(tr, k, v)
    if job.get("sure"):                                     # a page had confirmed the place this starts from
        tr.conf.add(tr.chain)
    people = People(job["people"], job["infos"]) if job["people"] else None
    t0, t1 = job["t0"], job["t1"]
    said, skip = None, 0
    for fi, info in enumerate(job["infos"]):
        begin, every = None if t0 is None else t0 - job["warm"], 1.0 / job["rate"] - 0.4 / info["fps"]
        for t, g in people.frames(fi, begin, t1, job["aw"], job["ah"], every) if job["stills"] else \
                read_frames(info, begin, t1, job["aw"], job["ah"], every=every):
            if t1 is not None and t >= t1 and not job["last"]:
                break
            tr.add(t, fi, g, people.at(fi, t, job["aw"], job["ah"]) if people else None)
            if t0 is not None and t < t0 and job["warm"]:
                skip = len(tr.t)
            if said is None or t - said >= 300:
                said = t
                print(f"  {os.path.basename(info['file'])} {t:8.1f} s  {sum(tr.valid)}/{len(tr.t)} samples with the display",
                      file=sys.stderr, flush=True)
    return {"views": tr.views[skip:len(tr.t)].copy(), "conf": sorted(tr.conf), "hid": tr.hid, "chain": tr.chain,
            "state": {k: getattr(tr, k) for k in Tracker.STATE},
            **{k: getattr(tr, k)[skip:] for k in Tracker.NOTES}}


def first_pass(a, coarse, deck, geo, aw, ah):
    """Follow the display through the whole recording, in a.jobs parts side by side."""
    lo = a.start if a.start is not None else coarse[0]["video_start"]
    hi = a.end if a.end is not None else coarse[-1]["video_start"] + coarse[-1]["duration"]
    n = max(1, min(a.jobs, int((hi - lo) / 20.0)))           # no part shorter than twenty seconds
    job = {"infos": coarse, "deck": a.deck, "aspect": geo.aspect, "aw": aw, "ah": ah, "screen": a.screen, "rate": a.rate, "people": a.people, "stills": a.stills}
    cut = np.linspace(lo, hi, n + 1)
    jobs = [{**job, "t0": a.start if k == 0 else float(cut[k]), "t1": a.end if k == n - 1 else float(cut[k + 1]),
             "warm": WARM if k else 0.0, "last": k == n - 1, "threads": max(1, THREADS // n)} for k in range(n)]
    tr = Tracker(geo, deck, aw, ah, a.screen)
    if n == 1:
        tr.extend(follow_part(jobs[0]))
        return tr
    print(f"  {n} parts side by side", file=sys.stderr, flush=True)
    with multiprocessing.get_context("spawn").Pool(n) as pool:
        parts = pool.map(follow_part, jobs, chunksize=1)
        # a part that did not find the display at once, or that found it by its shape alone somewhere
        # else than where a page had confirmed it: follow it on from the end of the part before
        for k in range(1, n):
            part, state = parts[k], parts[k - 1]["state"]
            lost = next((i for i, v in enumerate(part["valid"]) if v), len(part["valid"]))
            if state["H"] is None:
                continue
            old = quad_of(state["H"], geo)
            known = bool(parts[k - 1]["chains"]) and parts[k - 1]["chains"][-1] in parts[k - 1]["conf"]
            if lost < len(part["valid"]) and known and part["chains"][lost] not in part["conf"] and \
                    quad_dist(part["used"][lost], old) > 0.01 * np.linalg.norm(old[2] - old[0]):
                lost = next((i for i, c in enumerate(part["chains"]) if c in part["conf"] and part["valid"][i]), len(part["valid"]))
            if not lost:
                continue
            t0 = part["t"][0] - 0.01
            t1 = part["t"][lost] - 0.01 if lost < len(part["t"]) else jobs[k]["t1"]
            print(f"  display not found for certain from {t0:.1f} to {t1 or part['t'][-1]:.1f} s: reading on from the part before",
                  file=sys.stderr, flush=True)
            fill = pool.apply(follow_part, ({**jobs[k], "t0": t0, "t1": t1, "warm": 0.0, "state": state, "sure": known,
                                             "last": jobs[k]["last"] and lost == len(part["t"])},))
            m = len(fill["t"])
            for i in range(m):                              # places and stretches of its own, after those of the part
                fill["run"][i] += part["hid"] + 1
                fill["chains"][i] += part["chain"] + 1
            for key in Tracker.NOTES:
                part[key] = fill[key] + part[key][lost:]
            part["views"] = np.concatenate([fill["views"], part["views"][lost:]])
            part["conf"] = part["conf"] + [c + part["chain"] + 1 for c in fill["conf"]]
            if m and fill["used"][-1] is not None and lost < len(part["valid"]) and m < len(part["used"]) and \
                    quad_dist(fill["used"][-1], part["used"][m]) < 0.02 * np.linalg.norm(part["used"][m][2] - part["used"][m][0]):
                was, now = part["chains"][m], fill["chains"][-1]    # both found the same place
                part["chains"] = [now if c == was else c for c in part["chains"]]
                part["conf"] = [now if c == was else c for c in part["conf"]]
            part["hid"], part["chain"] = part["hid"] + fill["hid"] + 1, part["chain"] + fill["chain"] + 1
            if lost == len(part["valid"]) or m == len(part["t"]):
                part["state"] = fill["state"]
    for part in parts:
        tr.extend(part)
    return tr


def cmd_track(a):
    global THREADS, DECODE
    need_cv()
    if a.stills and not a.people:
        die("--stills needs --people")
    coarse = sorted((probe(f) for f in a.videos), key=lambda i: i["video_start"])
    infos = coarse
    if a.originals:                                       # viewing copies given: find what they were made from
        infos = []
        for c in coarse:
            b = os.path.basename(c["file"])
            o = next((x for x in (os.path.join(a.originals, os.path.splitext(b)[0]), os.path.join(a.originals, b))
                      if os.path.isfile(x)), None)
            if o is None:
                die(f"no original for {b} in {a.originals}")
            infos.append(probe(o))
    W, Hh = infos[0]["width"], infos[0]["height"]
    aw = min(a.width, W) // 2 * 2
    ah = int(round(aw / infos[0]["dar"] / 2)) * 2
    deck = Deck(a.deck) if a.deck else None
    if deck is not None:
        geo = deck.geo
    elif a.screen:
        geo = Geo(infos[0]["dar"])
    else:
        x, y = (float(v) for v in a.aspect.split(":"))
        geo = Geo(x / y)
    all_threads = THREADS
    what = {k: str(getattr(a, k)) for k in ("videos", "deck", "screen", "rate", "width", "start", "end", "people", "stills", "aspect")}
    tr = None
    if a.keep and os.path.isfile(a.keep):
        with open(a.keep, "rb") as f:
            kept = pickle.load(f)
        if kept["what"] == what:
            tr = Tracker(geo, deck, aw, ah, a.screen)
            tr.extend(kept["notes"])
            tr.judge_again()
            print(f"first pass taken from {a.keep}", file=sys.stderr, flush=True)
    if tr is None:
        tr = first_pass(a, coarse, deck, geo, aw, ah)
        if a.keep:
            with open(a.keep + ".part", "wb") as f:
                pickle.dump({"what": what, "notes": {"views": tr.views[:len(tr.t)], "conf": sorted(tr.conf), "hid": tr.hid, "chain": tr.chain,
                                                     **{k: getattr(tr, k) for k in Tracker.NOTES}}}, f)
            os.replace(a.keep + ".part", a.keep)
    THREADS, DECODE = all_threads, max(1, min(4, all_threads // max(1, min(a.jobs, all_threads))))   # from here on several decoders at a time
    need_cv()
    T = len(tr.t)
    if not T:
        die("no frames read")
    if not any(tr.valid):
        die("the display was not found in any frame")
    lab, P = tr.label(), tr.P
    clock = clock_for(a.sync, infos)
    ev = (lambda t: clock["rate"] * t + clock["offset"]) if clock else (lambda t: t)
    quads, valid = tr.corners(), np.array(tr.valid)

    # runs of one label, then the exact moment of each change
    runs, i = [], 0
    while i < T:
        j = i
        while j < T and lab[j] == lab[i]:
            j += 1
        runs.append([int(lab[i]), i, j - 1])
        i = j
    half = 0.5 / a.rate
    timeline = []
    seen = [[i for i in range(i0, i1 + 1) if valid[i]] for _, i0, i1 in runs]
    pool = ThreadPoolExecutor(max(1, min(a.jobs, THREADS)))
    fine = {k: pool.submit(tr.refine, infos, seen[k - 1][-1], seen[k][0]) for k in range(1, len(runs))
            if runs[k][0] >= 0 and runs[k - 1][0] >= 0 and seen[k] and seen[k - 1]}
    for k, (l, i0, i1) in enumerate(runs):
        vi = seen[k]
        e = {"label": l, "i": (i0, i1), "vi": vi, "start_own": tr.t[i0] - (half if k else 0), "end_own": tr.t[i1] + half,
             "exact": False, "start_err": half}
        if k in fine:
            got = fine[k].result()
            for lm, tc, err, exact, q in got[:-1]:           # pages flipped past between two samples
                timeline[-1]["end_own"] = tc
                timeline.append({"label": lm, "i": (i0, i0), "vi": [], "start_own": tc, "end_own": tc, "exact": exact,
                                 "start_err": err, "between": q})
            _, tc, err, exact, _ = got[-1]
            e.update(start_own=tc, start_err=err, exact=exact)
            timeline[-1]["end_own"] = tc
        elif k:
            timeline[-1]["end_own"] = e["start_own"]
        timeline.append(e)
    timeline[-1]["end_own"] = tr.t[-1]
    # the fine timing looks a little beyond the two samples it was given; keep the entries in order,
    # drop what is left with no length, and join neighbours that show the same thing
    for k in range(1, len(timeline)):
        if timeline[k]["start_own"] < timeline[k - 1]["start_own"]:
            timeline[k].update(start_own=timeline[k - 1]["start_own"], exact=False)
        timeline[k - 1]["end_own"] = timeline[k]["start_own"]
    kept = []
    for e in timeline:
        if e["end_own"] - e["start_own"] <= 1e-6 and len(timeline) > 1:
            continue
        if kept and kept[-1]["label"] == e["label"]:
            kept[-1].update(end_own=e["end_own"], i=(kept[-1]["i"][0], e["i"][1]), vi=kept[-1]["vi"] + e["vi"])
            if kept[-1]["vi"]:
                kept[-1].pop("between", None)
        else:
            kept.append(e)
    timeline = kept

    sure = tr.sure_places()
    # pictures: the saved slides (no deck, or not in the deck) and the view matched to each page
    cap_name, matches = {}, []
    order = []
    for e in timeline:
        if e["label"] > P and e["label"] not in order and not tr.caps[e["label"] - P - 1]["blank"] \
                and not tr.caps[e["label"] - P - 1]["brief"]:
            order.append(e["label"])
    if a.save_deck:
        os.makedirs(a.save_deck, exist_ok=True)
    for n, l in enumerate(order):
        cap = tr.caps[l - P - 1]
        cap["best"] = tr.best_sample(cap["idx"], cap["ref"])
        cap_name[l] = ("extra-%03d.jpg" if P else "slide-%03d.jpg") % (n + 1)
    if a.save_deck:
        for l, (im, left) in zip(order, pool.map(lambda l: clean_picture(tr, tr.caps[l - P - 1], infos, geo.aspect,
                                                                         lambda t: grab(infos, t)), order)):
            tr.caps[l - P - 1]["covered"] = left
            if im is not None:
                cv2.imwrite(os.path.join(a.save_deck, cap_name[l]), im, [cv2.IMWRITE_JPEG_QUALITY, 93])
    out_tl = []
    for e in timeline:
        l, vi = e["label"], e["vi"]
        i0, i1 = e["i"]
        o = {"page": None, "image": None, "kind": "unseen", "start": round(ev(e["start_own"]), 4),
             "end": round(ev(e["end_own"]), 4), "start_own": round(e["start_own"], 4), "end_own": round(e["end_own"], 4),
             "confidence": 0.0, "seen": round(len(vi) / (i1 - i0 + 1), 3), "exact": e["exact"],
             "start_err": round(e["start_err"], 4)}
        if 0 <= l < P:
            qs = np.array([tr.q[i][l] for i in vi]) if vi else np.zeros(1)
            o.update(page=l + 1, image=deck.names[l], kind="deck", confidence=round(float(np.median(qs)), 3))
            if "between" in e:
                o.update(confidence=round(e["between"], 3), seen=1.0)
            best = vi[int(np.argmax(qs))] if vi else None
        elif l > P:
            cap = tr.caps[l - P - 1]
            same = np.mean([((diff1(cap["ref"], tr.f_of(i)) > 0.5) & tr.vis(i)).mean() < 0.25 for i in vi[:: max(1, len(vi) // 30)]])
            o.update(kind="blank" if cap["blank"] else "brief" if cap["brief"] else "captured", image=cap_name.get(l),
                     confidence=round(float(same), 3), whole=bool(np.logical_and.reduce([tr.okb[i] for i in vi[:: max(1, len(vi) // 30)]]).all())
                     if vi else False)
            if a.people and "covered" in cap:
                o["covered"] = cap["covered"]
            if not P and l in order:
                o["page"] = order.index(l) + 1
            best = cap.get("best")
        else:
            best = None
        if vi and np.mean([not sure[i] for i in vi]) > 0.5:  # nothing confirms that this is the display
            o.update(doubtful=True, confidence=round(0.5 * o["confidence"], 3))
        if best is not None and o["image"]:
            score = float(tr.q[best][l]) if 0 <= l < P else o["confidence"]
            m = {"label": l, "page": o["page"], "image": o["image"], "kind": o["kind"], "t_own": round(tr.t[best], 4),
                 "confidence": o["confidence"], "score": score, "doubtful": bool(o.get("doubtful")),
                 "quad": np.round(to_source(tr.used[best], infos[0], aw, ah), 2).tolist()}
            old = next((k for k, x in enumerate(matches) if x["label"] == l), None)
            if old is None:
                matches.append(m)
            elif score > matches[old]["score"]:
                matches[old] = m
        out_tl.append(o)
    unclear(out_tl)
    for m in matches:
        del m["label"], m["score"]

    vi = np.flatnonzero(valid)
    hows = {"features": "f", "static": "s", "held": "h", "kept": "k", "quad": "q", "quad-static": "r", "cut": "c",
            "followed": "t", "screen": "x"}
    rec = {
        "version": 1, "tool": "evslides", "kind": "screen" if a.screen else "camera",
        "name": os.path.splitext(os.path.basename(infos[0]["file"]))[0],
        "files": infos, "size": [W, Hh], "analysed_at": [aw, ah], "samples_per_second": a.rate,
        "frame_interval": 1.0 / (infos[0]["fps"] * (2 if infos[0]["interlaced"] else 1)),
        "deck": {"folder": os.path.abspath(deck.folder) if deck else (os.path.abspath(a.save_deck) if a.save_deck else None),
                 "pages": deck.names if deck else [cap_name[l] for l in order], "made_here": deck is None,
                 "extra_folder": os.path.abspath(a.save_deck) if a.save_deck and deck else None},
        "aspect": geo.aspect,
        "clock": clock or {"rate": 1.0, "offset": 0.0, "from": None},
        "time": "event" if clock else "own",
        "timeline": out_tl, "matches": matches,
        "corners": {
            "order": "top-left, top-right, bottom-right, bottom-left of the picture area; x right, y down, "
                     "pixels of 'size', centre of the first pixel at 0,0",
            "how_key": "f placed by matching the page; s measured again, same place; h page recognised where the "
                       "display was, not measured; k nothing measured, the camera had not moved; q found by its "
                       "shape (a lit area in a dark frame, or a bright area); r shape, same place; c shape cut by "
                       "the edge of the picture (these are not the display's true corners); t followed from the "
                       "frame before while the camera moved (less exact); x whole picture (screen recording)",
            "t": [round(ev(tr.t[i]), 4) for i in vi], "t_own": [round(tr.t[i], 4) for i in vi],
            "quad": [np.round(to_source(quads[i], infos[0], aw, ah), 2).tolist() for i in vi],
            "how": "".join(hows[tr.how[i]] for i in vi), "stretch": [int(tr.run[i]) for i in vi],
            "sure_key": "1: a page of the deck was matched at this place or one tied to it, or several slides were "
                        "shown there; 0: a shape that was taken for the display, with nothing to confirm it",
            "sure": "".join("1" if sure[i] else "0" for i in vi)},
        "seen": round(float(valid.mean()), 4),
    }
    with open(a.output, "w") as f:
        json.dump(rec, f)
    print(f"{rec['name']}: {len(out_tl)} entries, display seen in {100 * valid.mean():.1f}% of {T} samples; wrote {a.output}")
    for o in out_tl:
        what = o["image"] or o["kind"]
        print(f"  {o['start']:10.3f} {o['end']:10.3f}  {what:<16} conf {o['confidence']:.2f} seen {o['seen']:.2f}"
              + ("" if o["exact"] else "  (start not timed to the frame)")
              + ("  (doubtful: nothing confirms that this is the display)" if o.get("doubtful") else ""))
    if a.sheet:
        make_sheet(rec, a.sheet)
    return 0


def unclear(tl):
    """An entry of a few seconds given to a captured slide that most of its samples do not look like
    (pages flipped past, each too short to capture) is reported as "brief", with no picture."""
    for e in tl:
        if e["kind"] == "captured" and e["confidence"] < 0.5 and not e.get("doubtful") and e["end"] - e["start"] < 5.0:
            e.update(kind="brief", image=None, page=None)
            e.pop("same_as", None)


# ---------------------------------------------------------------- contact sheet

def make_sheet(rec, path, tw=256):
    need_cv()
    th = int(round(tw / rec["aspect"] / 2)) * 2
    tiles = []
    with ThreadPoolExecutor(THREADS) as pool:
        ims = list(pool.map(lambda m: grab(rec["files"], m["t_own"]), rec["matches"]))
    for m, im in zip(rec["matches"], ims):
        view = np.zeros((th, tw, 3), np.uint8)
        if im is not None:                                  # straightened large, then made small: no jagged text
            view = cv2.resize(straighten(im, np.array(m["quad"]), 4 * tw, 4 * th), (tw, th), interpolation=cv2.INTER_AREA)
        page = np.full((th, tw, 3), 40, np.uint8)
        folder = rec["deck"]["folder"] if m["kind"] == "deck" else (rec["deck"].get("extra_folder") or rec["deck"]["folder"])
        src = os.path.join(folder, m["image"]) if folder and m["image"] else None
        src = cv2.imread(src) if src and os.path.isfile(src) else None
        if src is not None:
            page = cv2.resize(src, (tw, th), interpolation=cv2.INTER_AREA)
        tile = np.full((th + 16, 2 * tw + 2, 3), 255, np.uint8)
        tile[16:, :tw], tile[16:, tw + 2:] = page, view
        s = int(m["t_own"])
        cv2.putText(tile, f"{m['image'] or m['kind']}   {s // 3600}:{s // 60 % 60:02d}:{s % 60:02d}   conf {m['confidence']:.2f}"
                    + ("   doubtful" if m.get("doubtful") else ""),
                    (3, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 0), 1, cv2.LINE_AA)
        tiles.append(tile)
    if not tiles:
        die("nothing to show")
    cols = 3
    gap = 6
    rows = -(-len(tiles) // cols)
    hh, ww = tiles[0].shape[:2]
    sheet = np.full((rows * (hh + gap) + gap, cols * (ww + gap) + gap, 3), 200, np.uint8)
    for k, tile in enumerate(tiles):
        y, x = gap + (k // cols) * (hh + gap), gap + (k % cols) * (ww + gap)
        sheet[y:y + hh, x:x + ww] = tile
    cv2.imwrite(path, sheet, [cv2.IMWRITE_JPEG_QUALITY, 80])
    print("wrote", path)


def event_sheet(recs, tl, path, tw=176, cols=2):
    """One tile per slide of the event, in the order they were first shown: the page (or the
    saved view of a slide that is not in the deck), then the view each recording matched to it."""
    need_cv()
    th = int(round(tw / recs[0]["aspect"] / 2)) * 2
    found = []
    for r in recs:                                          # slide -> this recording's best view of it
        alias = {e["image"]: e["same_as"] for e in r["timeline"] if e.get("same_as")}
        found.append({(alias.get(m["image"]) if m["kind"] != "deck" else None) or picture(r, m): m for m in r["matches"]})
    tiles = []
    first = [e for k, e in enumerate(tl) if e.get("slide") and e["slide"] not in [x.get("slide") for x in tl[:k]]]
    with ThreadPoolExecutor(THREADS) as pool:
        ims = {(e["slide"], k): pool.submit(grab, r["files"], found[k][e["slide"]]["t_own"])
               for e in first for k, r in enumerate(recs) if e["slide"] in found[k]}
    for e in first:
        key = e["slide"]
        tile = np.full((th + 16, (tw + 2) * (1 + len(recs)) - 2, 3), 255, np.uint8)
        src = cv2.imread(e["image_path"]) if os.path.isfile(e["image_path"]) else None
        tile[16:, :tw] = cv2.resize(src, (tw, th), interpolation=cv2.INTER_AREA) if src is not None else 40
        for k, r in enumerate(recs):
            m = found[k].get(key)
            im = ims[key, k].result() if m else None
            view = np.full((th, tw, 3), 40, np.uint8)
            if im is not None:
                view = cv2.resize(straighten(im, np.array(m["quad"]), 4 * tw, 4 * th), (tw, th), interpolation=cv2.INTER_AREA)
            x = (tw + 2) * (k + 1)
            tile[16:, x:x + tw] = view
        t = int(e["start"])
        cv2.putText(tile, f"{e['image']}   first at {t // 3600}:{t // 60 % 60:02d}:{t % 60:02d}", (3, 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 0), 1, cv2.LINE_AA)
        tiles.append(tile)
    if not tiles:
        return
    gap = 6
    rows = -(-len(tiles) // cols)
    hh, ww = tiles[0].shape[:2]
    sheet = np.full((rows * (hh + gap) + gap + 18, cols * (ww + gap) + gap, 3), 200, np.uint8)
    cv2.putText(sheet, "columns: the slide; then the view from " + ", ".join(r["name"] for r in recs), (gap, 13),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1, cv2.LINE_AA)
    for k, tile in enumerate(tiles):
        y, x = 18 + gap + (k // cols) * (hh + gap), gap + (k % cols) * (ww + gap)
        sheet[y:y + hh, x:x + ww] = tile
    cv2.imwrite(path, sheet, [cv2.IMWRITE_JPEG_QUALITY, 72])
    print("wrote", path)


def cmd_sheet(a):
    with open(a.rec) as f:
        make_sheet(json.load(f), a.output)
    return 0


# ---------------------------------------------------------------- event

def corners_at(rec, t, own=False):
    """The display's corners in a recording at time t (event time, or the file's own), or None
    where the display was not found within a second of t. For other tools to import."""
    c = rec["corners"]
    ts = np.array(c["t_own" if own else "t"])
    if not len(ts):
        return None
    k = int(np.searchsorted(ts, t))
    lo, hi = max(k - 1, 0), min(k, len(ts) - 1)
    if min(abs(ts[lo] - t), abs(ts[hi] - t)) > 1.0:
        return None
    if lo == hi or ts[hi] == ts[lo] or ts[hi] - ts[lo] > 2.0:
        return np.array(c["quad"][lo if abs(ts[lo] - t) <= abs(ts[hi] - t) else hi])
    w = (t - ts[lo]) / (ts[hi] - ts[lo])
    return (1 - w) * np.array(c["quad"][lo]) + w * np.array(c["quad"][hi])


def picture(rec, e):
    """The picture file of a timeline entry: a page of the deck, or a slide this recording saved.
    Two recordings show the same slide when this is the same file (one's saved slides can be the
    other's deck)."""
    d = rec["deck"]
    folder = d["folder"] if e["kind"] == "deck" or d["made_here"] else d.get("extra_folder")
    return os.path.abspath(os.path.join(folder, e["image"])) if folder and e["image"] else None


def changes(rec, key="start"):
    """[(slide before, slide after, time)] for the changes that were timed to the frame. A slide
    that is not in the deck goes by the name another recording gave it ("same_as"), if any."""
    def name(e):
        return e.get("same_as") or picture(rec, e) or rec["name"] + ":" + e["image"]
    tl = rec["timeline"]
    return [(name(tl[k - 1]), name(tl[k]), tl[k][key]) for k in range(1, len(tl))
            if tl[k]["exact"] and tl[k]["image"] and tl[k - 1]["image"]]


def same_slides(main, rec):
    """Slides that are not in the deck are saved by each recording under its own names. Where
    one of rec's is on the display at the same time as one of main's, they are the same slide."""
    over, dur = {}, {}
    for e in rec["timeline"]:
        if e["kind"] != "captured" or not e["image"]:
            continue
        dur[e["image"]] = dur.get(e["image"], 0.0) + e["end"] - e["start"]
        for m in main["timeline"]:
            ov = min(e["end"], m["end"]) - max(e["start"], m["start"])
            if m["kind"] == "captured" and m["image"] and ov > 0:
                d = over.setdefault(e["image"], {})
                d[m["image"]] = d.get(m["image"], 0.0) + ov
    alias = {}
    for img, d in over.items():
        best = max(d, key=d.get)
        if d[best] >= 0.5 * dur[img]:
            alias[img] = picture(main, {"kind": "captured", "image": best}) or main["name"] + ":" + best
    for e in rec["timeline"]:
        if e["kind"] == "captured" and e["image"] in alias:
            e["same_as"] = alias[e["image"]]


def compare(ra, rb, key="start"):
    """Match the changes of two recordings and give the differences in their times (a - b)."""
    ca, cb = changes(ra, key), changes(rb, key)
    pairs = [(x[2], y[2]) for x in ca for y in cb if x[:2] == y[:2]]
    if not pairs:
        return None
    d0 = np.array([p[0] - p[1] for p in pairs])
    off = float(np.median(d0))
    ta, d = [], []
    for x in ca:
        c = [y[2] for y in cb if y[:2] == x[:2] and abs(x[2] - y[2] - off) < 3.0]
        if c:
            y = min(c, key=lambda v: abs(x[2] - v - off))
            ta.append(x[2]); d.append(x[2] - y)
    if len(d) < 2:
        return None
    ta, d = np.array(ta), np.array(d)
    fr = max(ra["frame_interval"], rb["frame_interval"])
    med = float(np.median(d))
    out = {"a": ra["name"], "b": rb["name"], "changes_matched": len(d), "changes_a": len(ca), "changes_b": len(cb),
           "median_s": round(med, 4), "mean_s": round(float(d.mean()), 4), "std_s": round(float(d.std()), 4),
           "spread_s": round(float(1.4826 * np.median(np.abs(d - med))), 4),
           "min_s": round(float(d.min()), 4), "max_s": round(float(d.max()), 4),
           "frame_s": round(fr, 5), "median_frames": round(med / fr, 2), "std_frames": round(float(d.std()) / fr, 2),
           "spread_frames": round(float(1.4826 * np.median(np.abs(d - med))) / fr, 2),
           "within_one_frame": int((np.abs(d - med) <= fr).sum()),
           "differences_s": [round(float(x), 4) for x in d], "at_s": [round(float(x), 2) for x in ta]}
    good = np.abs(d - med) <= max(3 * fr, 3 * 1.4826 * float(np.median(np.abs(d - med))))
    out["left_out"] = int((~good).sum())                    # far from the rest: a change timed wrongly in one of them
    out["std_kept_s"] = round(float(d[good].std()), 4)
    out["std_kept_frames"] = round(float(d[good].std()) / fr, 2)
    if good.sum() >= 8 and np.ptp(ta[good]) > 600:
        p = np.polyfit(ta[good], d[good], 1)
        out["drift_ppm"] = round(float(p[0]) * 1e6, 1)
        out["std_after_drift_s"] = round(float((d[good] - np.polyval(p, ta[good])).std()), 4)
    return out


def left_at(rec, t):
    """Take away what a recording says about the display after its own time t."""
    tl = [e for e in rec["timeline"] if e["start_own"] < t]
    end = rec["timeline"][-1]
    if tl and end["end_own"] > t:
        ck = rec["clock"]
        cut = round(ck["rate"] * t + ck["offset"], 4)
        last = {**end, "page": None, "image": None, "kind": "unseen", "start": cut, "start_own": t, "confidence": 0.0,
                "seen": 0.0, "exact": False, "start_err": 0.5}
        for k in ("doubtful", "whole", "covered", "same_as"):
            last.pop(k, None)
        tl[-1] = {**tl[-1], "end": cut, "end_own": t}
        rec["timeline"] = tl + [last]
    used = {e["image"] for e in rec["timeline"]}
    rec["matches"] = [m for m in rec["matches"] if m["image"] in used]
    c = rec["corners"]
    n = sum(x < t for x in c["t_own"])
    for k in ("t", "t_own", "quad", "how", "stretch", "sure"):
        if k in c:
            c[k] = c[k][:n]


def retime(rec, clock):
    f = lambda t: clock["rate"] * t + clock["offset"]
    for e in rec["timeline"]:
        e["start"], e["end"] = round(f(e["start_own"]), 4), round(f(e["end_own"]), 4)
    rec["corners"]["t"] = [round(f(t), 4) for t in rec["corners"]["t_own"]]
    rec["clock"], rec["time"] = clock, "event"


def cmd_event(a):
    recs = []
    for p in a.recs:
        with open(p) as f:
            r = json.load(f)
        r["path"] = os.path.abspath(p)
        unclear(r["timeline"])
        for name, t in (x.rsplit("=", 1) for x in a.until):
            if name == r["name"]:                           # the camera was turned away for good at this time
                left_at(r, float(t))
        if a.sync:
            c = clock_for(a.sync, r["files"])
            if c:
                retime(r, c)
            elif r["time"] != "event":
                r["time"] = "own"
        recs.append(r)
    def rank(r):
        tl = [e for e in r["timeline"] if e["kind"] != "unseen"]
        dur = sum(e["end"] - e["start"] for e in tl) or 1e-9
        return (r["kind"] == "screen", sum((e["end"] - e["start"]) * e["confidence"] for e in tl) / dur * r["seen"])
    order = sorted(recs, key=rank, reverse=True)
    if a.main:
        if a.main not in [r["name"] for r in recs]:
            die(f"--main {a.main}: no such recording (there are {', '.join(r['name'] for r in recs)})")
        order.sort(key=lambda r: r["name"] != a.main)
    main = order[0]
    timed = [r for r in recs if r["time"] == "event"]
    base = timed[0] if timed else main                      # the clock the others are put on
    clock_name = "event" if timed else f"own time of {base['name']}"
    notes = []
    for r in recs:                                          # no clock: place it by its slide changes
        r["placed"] = r is base or r["time"] == "event"
        if r["placed"]:
            continue
        ca = compare_raw(r, base)
        if ca is None:
            notes.append(f"{r['name']}: no clock and no slide changes in common with {base['name']}; left on its own time")
            continue
        retime(r, {"rate": ca[0], "offset": ca[1], "from": f"slide changes shared with {base['name']}",
                   "changes_used": ca[2], "residual_s": ca[3]})
        r["placed"], r["time"] = True, base["time"]
    allt = all(r["placed"] for r in recs)
    for r in order[1:]:
        if r["placed"] and main["placed"]:
            same_slides(main, r)
    cmp = [c for i, x in enumerate(recs) for y in recs[i + 1:] for c in [compare(x, y)] if c]
    for c in cmp:                                           # a recording placed by its slide changes agrees by design
        c["independent"] = not any("slide changes" in str(r["clock"].get("from")) for r in recs if r["name"] in (c["a"], c["b"]))
    where = picture
    tl, outvoted = [], []
    for e in main["timeline"]:
        x, r = better_view(e, main, [r for r in order[1:] if r["placed"] and main["placed"]])
        if x is not None:
            outvoted.append(e)
            tl.append({"page": main["deck"]["pages"].index(x["image"]) + 1, "image": x["image"], "kind": "deck", "start": e["start"],
                       "end": e["end"], "confidence": x["confidence"], "exact": False, "start_err": e["start_err"],
                       "image_path": os.path.join(main["deck"]["folder"], x["image"]), "from": r["name"]})
            continue
        if e["kind"] != "unseen" and not e.get("doubtful"):
            tl.append({**{k: e[k] for k in ("page", "image", "kind", "start", "end", "confidence", "exact", "start_err")},
                       "image_path": where(main, e), "from": main["name"]})
            continue
        fill = []
        for r in order[1:]:
            if not (r["placed"] and main["placed"]):
                continue
            for x in r["timeline"]:
                s, en = max(x["start"], e["start"]), min(x["end"], e["end"])
                if x["kind"] != "unseen" and not x.get("doubtful") and en - s > 0.2:
                    fill.append({**{k: x[k] for k in ("page", "image", "kind", "confidence")}, "start": s, "end": en,
                                 "exact": x["exact"] and s == x["start"], "start_err": x["start_err"],
                                 "image_path": where(r, x), "from": r["name"]})
            if fill:
                break
        if fill:                                            # and the moments that the other one did not see either
            at = e["start"]
            for x in fill + [{"start": e["end"]}]:
                if x["start"] - at > 0.02:
                    tl.append({"page": None, "image": None, "kind": "unseen", "start": at, "end": x["start"],
                               "confidence": 0.0, "exact": False, "start_err": e["start_err"], "image_path": None,
                               "from": main["name"]})
                if "kind" in x:
                    tl.append(x)
                    at = x["end"]
        elif tl and tl[-1]["kind"] == "unseen":
            tl[-1]["end"] = e["end"]
        else:
            tl.append({"page": None, "image": None, "kind": "unseen", "start": e["start"], "end": e["end"],
                       "confidence": 0.0, "exact": False, "start_err": e["start_err"], "image_path": None,
                       "from": main["name"]})
        if e.get("doubtful") and not fill:                  # something was followed there that may not be the display
            tl[-1]["doubtful"] = True
    # what another recording filled in may be a page of this one's deck; and pieces of one slide are joined
    page_of = {os.path.join(main["deck"]["folder"], n): k + 1 for k, n in enumerate(main["deck"]["pages"])} if main["deck"]["folder"] else {}
    parts, tl = tl, []
    for e in parts:
        if e["from"] != main["name"] and e["kind"] == "captured" and e["image_path"] in page_of and main["kind"] != "screen" \
                and not main["deck"]["made_here"]:
            e.update(kind="deck", page=page_of[e["image_path"]])
        last = tl[-1] if tl else None
        if last and (last["kind"], last["image_path"]) == (e["kind"], e["image_path"]) and e["kind"] in ("deck", "captured", "unseen") \
                and abs(e["start"] - last["end"]) < 0.02:
            last.update(end=e["end"], confidence=max(last["confidence"], e["confidence"]))
            if e.get("doubtful"):
                last["doubtful"] = True
        else:
            tl.append(e)
    # a slide that is not in the deck: take the best of the pictures that the recordings saved of it
    for e in tl:
        e["slide"] = e["image_path"]
    size = {}
    for key in {e["slide"] for e in tl if e["kind"] == "captured" and e["slide"]}:
        cand = [(r, x) for r in recs for x in r["timeline"] if x["kind"] == "captured" and x["image"]
                and (x.get("same_as") or where(r, x)) == key and not x.get("doubtful")]
        for r, x in cand:
            f = where(r, x)
            if f and f not in size:
                im = cv2.imread(f) if cv2 is not None and os.path.isfile(f) else None
                size[f] = 0 if im is None else im.shape[1]
        cand = [(bool(x.get("whole")), -round(x.get("covered", 0.0), 1), size.get(where(r, x), 0), r is main, where(r, x), r["name"])
                for r, x in cand if size.get(where(r, x), 0) > 0]
        if cand:
            best = max(cand)
            for e in tl:
                if e["slide"] == key:
                    e.update(image_path=best[4], image_from=best[5], image=os.path.basename(best[4]))
    # was each change also seen by another recording, at the same moment (allowing for the usual
    # difference between the two)? A change only one camera saw may be a person or the camera moving
    for r in order[1:]:
        if not (r["placed"] and main["placed"]):
            continue
        c = next((c for c in cmp if {c["a"], c["b"]} == {main["name"], r["name"]}), None)
        off = 0.0 if c is None else c["median_s"] if c["a"] == main["name"] else -c["median_s"]
        at = np.array([e["start"] for e in r["timeline"][1:]])
        for e in tl:
            if e["from"] == main["name"]:
                near = at[np.abs(at - (e["start"] - off)) < 0.25] if len(at) else at
                sees = any(x["kind"] != "unseen" and x["start"] <= e["start"] - off - 0.3 and x["end"] >= e["start"] - off + 0.3
                           for x in r["timeline"]) or len(near) > 0
                e.setdefault("change_seen_by", {})[r["name"]] = bool(len(near)) if sees else None
    out = {"version": 1, "tool": "evslides", "time": clock_name if allt else clock_name + "; recordings that could not be placed keep their own",
           "sync": os.path.abspath(a.sync) if a.sync else None, "main_recording": main["name"],
           "deck": main["deck"], "timeline": tl, "compare": cmp, "notes": notes, "recordings": []}
    for r in recs:
        c = r["corners"]
        st = {}
        for k, s in enumerate(c["stretch"]):
            st.setdefault(s, []).append(k)
        runs = []
        for idx in st.values():
            still = len(idx) >= 3
            for part in ([idx] if still else [[k] for k in idx]):
                qq = np.array([c["quad"][k] for k in part])
                runs.append({"start": c["t"][part[0]], "end": c["t"][part[-1]], "quad": np.round(np.median(qq, 0), 2).tolist(),
                             "samples": len(part), "how": "".join(sorted(set(c["how"][k] for k in part)))})
        out["recordings"].append({"name": r["name"], "kind": r["kind"], "files": [f["file"] for f in r["files"]],
                                  "size": r["size"], "clock": r["clock"], "time": r["time"], "seen": r["seen"],
                                  "frame_interval": r["frame_interval"], "full_result": r["path"],
                                  "timeline": r["timeline"], "corner_order": c["order"], "corner_how_key": c["how_key"],
                                  "corner_stretches": sorted(runs, key=lambda x: x["start"])})
    with open(a.output, "w") as f:
        json.dump(out, f, indent=1)
    print(f"timeline from {main['name']}: {len(tl)} entries; wrote {a.output}")
    for c in cmp:
        print(f"  {c['a']} - {c['b']}: {c['changes_matched']} changes, median {c['median_s'] * 1e3:+.1f} ms "
              f"({c['median_frames']:+.2f} frames), spread {c['spread_s'] * 1e3:.1f} ms ({c['spread_frames']:.2f} frames), "
              f"range {c['min_s'] * 1e3:+.0f} to {c['max_s'] * 1e3:+.0f} ms, {c['left_out']} far off; without those std "
              f"{c['std_kept_s'] * 1e3:.1f} ms ({c['std_kept_frames']:.2f} frames)"
              + (f", drift {c['drift_ppm']:+.1f} ppm" if "drift_ppm" in c else "")
              + ("" if c["independent"] else "  (one was placed by these changes: not an independent check)"))
    for r in order[1:]:
        v = [e["change_seen_by"][r["name"]] for e in tl[1:] if r["name"] in e.get("change_seen_by", {})]
        if v:
            print(f"  of {len(v)} changes in {main['name']}, {r['name']} saw {sum(x is True for x in v)}, did not see "
                  f"{sum(x is False for x in v)}, and had no view of the display at {sum(x is None for x in v)}")
    if outvoted:
        print(f"  {len(outvoted)} entries of {main['name']} replaced, {sum(e['end'] - e['start'] for e in outvoted):.1f} s: another recording "
              "clearly showed a page of the deck all that time")
    for n in notes:
        print("  note:", n)
    if a.sheet:
        event_sheet([main] + [r for r in order[1:] if r["placed"]], tl, a.sheet)
    return 0


def better_view(e, main, others):
    """An entry of the main recording that is no page of the deck, or a poor match, while another
    recording clearly showed one page of the same deck before, during and after it: (that entry, recording)."""
    folder, names = main["deck"]["folder"], main["deck"]["pages"]
    if main["deck"]["made_here"] or not (e["kind"] in ("captured", "brief") or e["kind"] == "deck" and e["confidence"] < 0.75):
        return None, None
    for r in others:
        for x in r["timeline"]:
            if x["kind"] not in ("deck", "captured") or x.get("doubtful") or x["confidence"] < 0.8 or x["image"] not in names \
                    or x["image"] == e["image"] and e["kind"] == "deck" or r["deck"]["folder"] != folder \
                    or x["kind"] == "captured" and not r["deck"]["made_here"]:
                continue
            both = min(x["end"], e["end"]) - max(x["start"], e["start"])
            if both >= 0.9 * (e["end"] - e["start"]) and x["end"] - x["start"] >= e["end"] - e["start"] + 1.0:
                return x, r
    return None, None


def compare_raw(r, ref):
    """Clock for r (own time) from the slide changes it shares with ref (event time):
    (rate, offset, changes used, residual in seconds) or None."""
    ca, cb = changes(r, "start_own"), changes(ref, "start")
    pairs = [(x[2], y[2]) for x in ca for y in cb if x[:2] == y[:2]]
    if len(pairs) < 2:
        return None
    off = float(np.median([y - x for x, y in pairs]))
    pts = []
    for x in ca:
        c = [y[2] for y in cb if y[:2] == x[:2] and abs(y[2] - x[2] - off) < 3.0]
        if c:
            pts.append((x[2], min(c, key=lambda v: abs(v - x[2] - off))))
    if len(pts) < 2:
        return None
    x, y = np.array(pts).T
    rate, o = (np.polyfit(x, y, 1) if len(pts) >= 8 and np.ptp(x) > 600 else (1.0, float(np.median(y - x))))
    if abs(rate - 1) > 1e-3:
        rate, o = 1.0, float(np.median(y - x))
    return float(rate), float(o), len(pts), round(float((y - (rate * x + o)).std()), 4)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("track", help="one recording: which page when, and where the display is")
    s.add_argument("videos", nargs="+")
    s.add_argument("--deck", help="folder of page images")
    s.add_argument("--save-deck", help="folder for straightened views of slides that are not in the deck")
    s.add_argument("--screen", action="store_true", help="the video is a screen recording of the slides")
    s.add_argument("--sync", help="event file from evsync.py scan, to give times in event time")
    s.add_argument("--originals", help="the videos are small viewing copies (same timestamps) of files of the same "
                   "name in this folder: time the changes and cut the saved pictures from those")
    s.add_argument("--aspect", default="16:9", help="shape of the display when there is no deck (default 16:9)")
    s.add_argument("--rate", type=float, default=2.0, help="samples per second for the first pass (default 2)")
    s.add_argument("--width", type=int, default=960, help="width the video is analysed at (default 960)")
    s.add_argument("--people", help="folder of masks of the people in this recording (evpeople.py mask): what they cover is "
                   "not compared, and the saved pictures are put together from moments when it was free")
    s.add_argument("--stills", action="store_true", help="with --people: follow the display in the pictures the masks "
                   "were made from instead of decoding the video for that (the changes are still timed in the video)")
    s.add_argument("--keep", help="file to keep the first pass in. If it is there already, from the same arguments, the "
                   "first pass is not done again. (A Python pickle: use only files you made yourself)")
    s.add_argument("--jobs", type=int, default=1, help="follow the display in this many parts of the recording side by "
                   "side (default 1). OMP_NUM_THREADS is the number of threads for all of them together")
    s.add_argument("--start", type=float, help="only from this time (the file's own timestamps)")
    s.add_argument("--end", type=float, help="only up to this time")
    s.add_argument("--sheet", help="also write a contact sheet here")
    s.add_argument("-o", "--output", default="slides.json")
    s.set_defaults(fn=cmd_track)
    s = sub.add_parser("event", help="join the recordings of one event")
    s.add_argument("recs", nargs="+")
    s.add_argument("--sync", help="event file from evsync.py scan: the recordings' clocks are taken from it")
    s.add_argument("--until", action="append", default=[], metavar="NAME=T", help="recording NAME does not show the display "
                   "after its own time T (the camera was turned away or packed up): leave out what it says after that")
    s.add_argument("--main", help="name of the recording to take the timeline from (default: the one that saw the display best)")
    s.add_argument("--sheet", help="also write a contact sheet of the event here: each slide beside every recording's view of it")
    s.add_argument("-o", "--output", default="event-slides.json")
    s.set_defaults(fn=cmd_event)
    s = sub.add_parser("sheet", help="contact sheet from a track result")
    s.add_argument("rec")
    s.add_argument("-o", "--output", default="sheet.jpg")
    s.set_defaults(fn=cmd_sheet)
    a = p.parse_args()
    sys.exit(a.fn(a))


if __name__ == "__main__":
    main()
